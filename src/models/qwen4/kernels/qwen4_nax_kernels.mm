// src/models/qwen4/kernels/qwen4_nax_kernels.mm — Qwen4 M3.1 NAX prefill pipeline cache + monomorphic dispatchers.
//
// See qwen4_nax_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments with cheap
// integer checks (no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "qwen4_nax_kernels.hpp"

#include "kernels/dq_kernels.hpp"  // DqRotParams (dyn_dq_wht128_i8s_prefill: hc_read_nax A8 rollback)

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace dynamo::qwen4 {

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.gpu_addr != 0 && v.size >= bytes;
}

inline bool aligned16(const BufferView& v) noexcept {
    return (v.gpu_addr & 15u) == 0;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0 ? 0 : (uint64_t(rows - 1) * stride + width) * elem;
}

inline bool aligned8(const BufferView& v) noexcept {
    return (v.gpu_addr & 7u) == 0;
}

inline bool views_overlap(const BufferView& a, const BufferView& b) noexcept {
    return a.gpu_addr < b.gpu_addr + b.size && b.gpu_addr < a.gpu_addr + a.size;
}

inline uint64_t align256(uint64_t v) noexcept {
    return (v + 255u) & ~uint64_t(255u);
}

inline void barrier(MetalCommandStream& s) {
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

template <size_t N, typename P>
inline void encode(MetalCommandStream& s, const MetalPipeline& pso, uint32_t gx, uint32_t gy, uint32_t gz,
                   uint32_t tx, const std::array<BufferView, N>& bufs, const P& params) {
    s.dispatch_threadgroups(pso, gx, gy, gz, tx, 1, 1, bufs.data(), static_cast<uint32_t>(N), &params,
                            static_cast<uint32_t>(sizeof(P)), 0);
}

#define QW4N_REQUIRE(cond, msg) \
    do {                        \
        if (!(cond)) {          \
            return bad(msg);    \
        }                       \
    } while (0)

// ---------------------------------------------------------------------------------------------------------
// Workspace layouts (shared by the size queries and the dispatchers)
// ---------------------------------------------------------------------------------------------------------
inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// P6R paths engage only with every older QSA / GDN switch at its production default (see Qwen4NaxOpts).
inline bool p6r_qsa_on(const Qwen4NaxOpts& o, uint32_t gqa) noexcept {
    return o.p6r_qsa16k && gqa <= 8u && o.p6l_qsa_bq32 && o.p6l_qsa_bq2g8 && !o.p6l_qsa_force_bq32 &&
           !o.p6m_qsa_bq4g8;
}

// P6R wave 2: the 0-bit bq2g8 replacement, only while the opt-in bq8g8 path is off and every P6L / P6M QSA switch
// is at its production default (so any older rollback flag still gets exactly its old dispatch).
inline bool p6r_qsa_v2_on(const Qwen4NaxOpts& o, uint32_t gqa) noexcept {
    return o.p6r_qsa16k_v2 && !o.p6r_qsa16k && gqa <= 8u && o.p6l_qsa_bq32 && o.p6l_qsa_bq2g8 &&
           !o.p6l_qsa_force_bq32 && !o.p6m_qsa_bq4g8;
}

inline bool p6r_gdn_on(const Qwen4NaxOpts& o) noexcept {
    return o.p6r_gdn_mixed && o.p6p_gdn_prefill && !o.p6m_gdn_split;
}

using MoeWs = NaxMoeWorkspaceLayout;

MoeWs moe_ws(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model, uint32_t d_ff) {
    MoeWs w{};
    w.n_assign = tokens * top_k;
    w.rows_pad = w.n_assign + QW4_NAX_MOE_BM;
    w.max_tiles = ceil_div(w.n_assign, QW4_NAX_MOE_BM) + std::min(n_experts, w.n_assign);
    uint64_t o = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t at = o;
        o = align256(o + bytes);
        return at;
    };
    w.offsets     = take(uint64_t(n_experts + 1) * 4u);
    w.counts      = take(uint64_t(n_experts) * 4u);
    w.tile_expert = take(uint64_t(w.max_tiles) * 4u);
    w.tile_mt     = take(uint64_t(w.max_tiles) * 4u);
    w.n_tiles     = take(16u);
    w.sorted      = take(uint64_t(w.n_assign) * 4u);
    w.inv         = take(uint64_t(w.n_assign) * 4u);
    w.x_amax      = take(uint64_t(w.rows_pad) * 4u);
    w.h_amax      = take(uint64_t(w.rows_pad) * 4u);
    w.xs_bf16     = take(uint64_t(w.rows_pad) * d_model * 2u);
    w.xs_half     = take(uint64_t(w.rows_pad) * d_model * 2u);
    w.h_bf16      = take(uint64_t(w.rows_pad) * d_ff * 2u);
    w.h_half      = take(uint64_t(w.rows_pad) * d_ff * 2u);
    w.y_sorted    = take(uint64_t(w.n_assign) * d_model * 2u);
    w.total       = o;
    return w;
}

struct GdnWs {
    uint64_t planes, total;
    uint32_t n_chunks, t_pad;
};

GdnWs gdn_ws(uint32_t tokens, uint32_t hv, uint32_t hk) {
    GdnWs w{};
    w.n_chunks = ceil_div(tokens, QW4_NAX_GDN_C);
    w.t_pad = w.n_chunks * QW4_NAX_GDN_C;
    w.planes = align256(4ull * w.t_pad * hk * QW4_GDN_DK * 2u + uint64_t(w.t_pad) * hv * QW4_GDN_DV * 2u);
    w.total = w.planes + uint64_t(w.n_chunks) * hv * QW4_NAX_GDN_REC_BYTES;
    return w;
}

} // namespace

uint64_t nax_moe_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model,
                                 uint32_t d_ff) {
    return moe_ws(tokens, top_k, n_experts, d_model, d_ff).total;
}

NaxMoeWorkspaceLayout nax_moe_workspace_layout(uint32_t tokens, uint32_t top_k, uint32_t n_experts,
                                               uint32_t d_model, uint32_t d_ff) {
    return moe_ws(tokens, top_k, n_experts, d_model, d_ff);
}

uint64_t nax_gdn_workspace_bytes(uint32_t tokens, uint32_t hv, uint32_t hk) {
    return gdn_ws(tokens, hv, hk).total;
}

// =========================================================================================================
// Init
// =========================================================================================================
Status Qwen4NaxKernels::init(MetalDevice& dev) {
    ready_ = false;
    for (size_t i = 0; i < kNaxKernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kNaxKernelNames[i], &pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("Qwen4NaxKernels::init: ") + st.message);
        }
        if (!pipes_[i].valid()) {
            return Status::Err(ErrorCode::BackendError,
                               std::string("Qwen4NaxKernels::init: invalid pipeline ") + kNaxKernelNames[i]);
        }
    }
    // AGENTS.md §7 rollback flag, read once.
    opts_ = Qwen4NaxOpts{};
    if (env_flag("DYNAMO_NO_QW4_M5_NAX_OPT")) {
        opts_.m5_gather = false;
        opts_.m5_qsa = false;
    }
    opts_.p6l_qsa_bq32 = !env_flag("DYNAMO_NO_P6L_QSA_BQ32") && !env_flag("DYNAMO_NO_P6L_QSA_OPT");
    opts_.p6l_qsa_bq2g8 = !env_flag("DYNAMO_NO_P6L_QSA_BQ2G8") && !env_flag("DYNAMO_NO_P6L_QSA_OPT");
    opts_.p6l_qsa_force_bq32 = env_flag("DYNAMO_P6L_QSA_FORCE_BQ32");
    opts_.p6m_gdn_split = env_flag("DYNAMO_P6M_GDN_SPLIT");
    opts_.p6m_qsa_bq4g8 = env_flag("DYNAMO_P6M_QSA_BQ4G8");
    opts_.p6o_hc_nax = !env_flag("DYNAMO_NO_P6O_HC_NAX");
    opts_.p6o_hc_splitk = !env_flag("DYNAMO_NO_P6O_HC_SPLITK");
    opts_.p6p_gdn_prefill = !env_flag("DYNAMO_NO_P6P_GDN_PREFILL");
    opts_.p6q_hc_a8 = !env_flag("DYNAMO_NO_P6Q_HC_A8");
    opts_.p6q_a8_nax = !env_flag("DYNAMO_NO_P6Q_A8_NAX");
    opts_.p6q_hc_opt = !env_flag("DYNAMO_NO_P6Q_HC_OPT");
    // Opt-in DYNAMO_P6R_QSA16K=1: bq8g8_p6r regressed 16K Q4 prefill in cooled Stage 2 ABBA (4105/4019 vs 4205/4155).
    opts_.p6r_qsa16k = env_flag("DYNAMO_P6R_QSA16K") && !env_flag("DYNAMO_NO_P6R_QSA16K");
    // Default on (0-bit == bq2g8, faster at every measured overlap); rollback DYNAMO_NO_P6R_QSA16K_V2=1.
    opts_.p6r_qsa16k_v2 = !env_flag("DYNAMO_NO_P6R_QSA16K_V2");
    opts_.p6w_hc_d16 = !env_flag("DYNAMO_NO_P6W_HC_D16");
    // Opt-in DYNAMO_P6R_GDN_MIXED=1: FP16 intra-chunk NAX regressed tiny long330 max_abs (1.56e-2 > 1.398e-2); test live
    // before promoting.
    opts_.p6r_gdn_mixed = env_flag("DYNAMO_P6R_GDN_MIXED") && !env_flag("DYNAMO_NO_P6R_GDN_MIXED");
    if (const char* ev = std::getenv("DYNAMO_P6M_QSA_CUTOFF"); ev != nullptr && ev[0] != '\0') {
        const int v = std::atoi(ev);
        if (v >= 0 && v <= 1048576 && (v % 64) == 0) {
            opts_.p6m_qsa_bq32_cutoff = static_cast<uint32_t>(v);
            opts_.p6r_qsa_bq32_cutoff = static_cast<uint32_t>(v);
        }
    }
    ready_ = true;
    return Status::Ok();
}

// =========================================================================================================
// Dense BF16 prefill GEMM
// =========================================================================================================
Status Qwen4NaxKernels::dense_gemm(MetalCommandStream& s, const NaxDenseGemmArgs& a) const {
    QW4N_REQUIRE(ready_, "nax dense_gemm: kernels not initialised");
    QW4N_REQUIRE(a.m > 0 && a.n > 0 && a.k > 0, "nax dense_gemm: empty shape");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4N_REQUIRE((a.k % 8u) == 0 && (xs % 8u) == 0, "nax dense_gemm: k and x_stride must be multiples of 8");
    QW4N_REQUIRE(xs >= a.k && ys >= a.n, "nax dense_gemm: stride smaller than row");
    QW4N_REQUIRE(!(a.out_f32 && a.mode != NaxDenseMode::Store), "nax dense_gemm: out_f32 requires Store mode");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4N_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u) && aligned16(a.w), "nax dense_gemm: weight view too small / unaligned");
    QW4N_REQUIRE(has(a.x, span(a.m, xs, a.k, 2)) && aligned16(a.x), "nax dense_gemm: x view too small / unaligned");
    QW4N_REQUIRE(has(a.y, span(a.m, ys, a.n, yb)) && aligned16(a.y), "nax dense_gemm: y view too small / unaligned");
    if (a.mode == NaxDenseMode::HcWrite) {
        QW4N_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "nax dense_gemm: hc_count out of range");
        QW4N_REQUIRE(has(a.hc_x, span(a.m, hs, a.hc_count * a.n, 2)), "nax dense_gemm: hc_x view too small");
        QW4N_REQUIRE(has(a.hc_inj, span(a.m, is, a.hc_count, 2)), "nax dense_gemm: hc_inj view too small");
    }

    NaxDenseTile tile = a.tile;
    if (tile == NaxDenseTile::Auto) {
        tile = (a.m <= 32u) ? NaxDenseTile::T32x64 : NaxDenseTile::T64x64;
    }
    uint32_t bm = 64, nsg = 4;
    NaxKernel k = NaxKernel::Dense64x64;
    if (tile == NaxDenseTile::T32x64) {
        bm = 32; nsg = 2; k = NaxKernel::Dense32x64;
    } else if (tile == NaxDenseTile::T128x64) {
        bm = 128; nsg = 8; k = NaxKernel::Dense128x64;
    } else if (tile == NaxDenseTile::T16x64) {
        bm = 16; nsg = 4; k = NaxKernel::Dense16x64;
    }
    const uint32_t tiles_m = ceil_div(a.m, bm);
    const uint32_t tiles_n = ceil_div(a.n, 64u);
    uint32_t swz = a.swz_log;
    if (swz == UINT32_MAX) {
        swz = tiles_m >= 8u ? 3u : (tiles_m >= 4u ? 2u : 0u);
    }
    swz = std::min<uint32_t>(swz, 5u);

    Qw4NaxGemmParams p{};
    p.m = a.m;
    p.n = a.n;
    p.k = a.k;
    p.x_stride = xs;
    p.y_stride = ys;
    p.mode = static_cast<uint32_t>(a.mode);
    p.out_f32 = a.out_f32 ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    p.swz_log = swz;
    const bool hc = a.mode == NaxDenseMode::HcWrite;
    const std::array<BufferView, 5> bufs = {a.x, a.w, a.y, hc ? a.hc_x : BufferView{}, hc ? a.hc_inj : BufferView{}};
    encode(s, pipeline(k), tiles_n, tiles_m, 1, nsg * 32u, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// FP8_Block128 MoE prefill
// =========================================================================================================
Status Qwen4NaxKernels::moe(MetalCommandStream& s, const NaxMoeArgs& a) const {
    QW4N_REQUIRE(ready_, "nax moe: kernels not initialised");
    const MoeExpertWeights& ew = a.ew;
    const uint32_t E = ew.n_experts, D = ew.d_model, I = ew.d_ff;
    QW4N_REQUIRE(a.tokens > 0 && a.top_k > 0 && a.top_k <= 16, "nax moe: tokens > 0, top_k in 1..16");
    QW4N_REQUIRE(E > 0 && E <= 1024 && a.top_k <= E, "nax moe: n_experts must be 1..1024 and >= top_k");
    QW4N_REQUIRE(D > 0 && I > 0 && (D % 32u) == 0 && (I % 32u) == 0, "nax moe: d_model / d_ff must be multiples of 32");
    const uint32_t xs = or_default(a.x_stride, D);
    const uint32_t os = or_default(a.out_stride, D);
    const uint32_t ss = or_default(a.shared_stride, D);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * D);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4N_REQUIRE((xs % 8u) == 0 && aligned16(a.x), "nax moe: x must be 16-byte aligned with x_stride % 8 == 0");
    const uint64_t wb = uint64_t(E) * I * D;
    const uint64_t sb = uint64_t(E) * ceil_div(I, 128u) * ceil_div(D, 128u) * 4u;
    QW4N_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb), "nax moe: expert weight view too small");
    QW4N_REQUIRE(aligned16(ew.w_gate) && aligned16(ew.w_up) && aligned16(ew.w_down), "nax moe: expert weights unaligned");
    QW4N_REQUIRE(has(ew.s_gate, sb) && has(ew.s_up, sb) && has(ew.s_down, sb), "nax moe: expert scale view too small");
    QW4N_REQUIRE(has(a.x, span(a.tokens, xs, D, 2)), "nax moe: x view too small");
    QW4N_REQUIRE(has(a.ids, uint64_t(a.tokens) * a.top_k * 4u) && has(a.weights, uint64_t(a.tokens) * a.top_k * 2u),
                 "nax moe: routing views too small");
    QW4N_REQUIRE(has(a.out, span(a.tokens, os, D, 2)), "nax moe: out view too small");
    if (a.has_shared) {
        QW4N_REQUIRE(has(a.shared, span(a.tokens, ss, D, 2)) && has(a.shared_gate, span(a.tokens, gs, 1, 2)),
                     "nax moe: shared views too small");
    }
    if (a.hc_fuse) {
        QW4N_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "nax moe: hc_count out of range");
        QW4N_REQUIRE(has(a.hc_x, span(a.tokens, hs, a.hc_count * D, 2)) && has(a.hc_inj, span(a.tokens, is, a.hc_count, 2)),
                     "nax moe: hc views too small");
    }
    const MoeWs w = moe_ws(a.tokens, a.top_k, E, D, I);
    QW4N_REQUIRE(has(a.workspace, w.total) && aligned16(a.workspace), "nax moe: workspace too small (nax_moe_workspace_bytes)");
    const bool stats = a.path_stats.valid();
    if (stats) {
        QW4N_REQUIRE(has(a.path_stats, 16u), "nax moe: path_stats view too small");
    }

    Qw4NaxMoeParams p{};
    p.tokens = a.tokens;
    p.top_k = a.top_k;
    p.n_experts = E;
    p.d_model = D;
    p.d_ff = I;
    p.x_stride = xs;
    p.n_assign = w.n_assign;
    p.max_tiles = w.max_tiles;
    p.force_path = static_cast<uint32_t>(a.force_path);
    p.out_stride = os;
    p.has_shared = a.has_shared ? 1u : 0u;
    p.shared_stride = ss;
    p.gate_stride = gs;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    p.hf_bitwise = a.hf_bitwise ? 1u : 0u;
    p.write_stats = stats ? 1u : 0u;

    const BufferView& ws = a.workspace;
    const BufferView v_off = ws.slice(w.offsets, uint64_t(E + 1) * 4u);
    const BufferView v_cnt = ws.slice(w.counts, uint64_t(E) * 4u);
    const BufferView v_te = ws.slice(w.tile_expert, uint64_t(w.max_tiles) * 4u);
    const BufferView v_tm = ws.slice(w.tile_mt, uint64_t(w.max_tiles) * 4u);
    const BufferView v_nt = ws.slice(w.n_tiles, 16u);
    const BufferView v_sorted = ws.slice(w.sorted, uint64_t(w.n_assign) * 4u);
    const BufferView v_inv = ws.slice(w.inv, uint64_t(w.n_assign) * 4u);
    const BufferView v_xam = ws.slice(w.x_amax, uint64_t(w.rows_pad) * 4u);
    const BufferView v_ham = ws.slice(w.h_amax, uint64_t(w.rows_pad) * 4u);
    const BufferView v_xb = ws.slice(w.xs_bf16, uint64_t(w.rows_pad) * D * 2u);
    const BufferView v_xh = ws.slice(w.xs_half, uint64_t(w.rows_pad) * D * 2u);
    const BufferView v_hb = ws.slice(w.h_bf16, uint64_t(w.rows_pad) * I * 2u);
    const BufferView v_hh = ws.slice(w.h_half, uint64_t(w.rows_pad) * I * 2u);
    const BufferView v_y = ws.slice(w.y_sorted, uint64_t(w.n_assign) * D * 2u);
    const BufferView v_stats = stats ? a.path_stats : BufferView{};

    {
        const std::array<BufferView, 7> b = {a.ids, v_off, v_cnt, v_te, v_tm, v_nt, v_ham};
        encode(s, pipeline(NaxKernel::MoeScan), 1, 1, 1, 1024, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 5> b = {a.ids, v_off, v_cnt, v_sorted, v_inv};
        encode(s, pipeline(NaxKernel::MoeBucket), E, 1, 1, 256, b, p);
    }
    barrier(s);
    if (opts_.m5_gather) {
        // M5: per M tile; the BF16 copy is written only for tiles that will run Path B (a Path B tile reads all
        // of its rows, so the decision is per tile, with exactly qw4_moe_path_a's predicate).
        const std::array<BufferView, 10> b = {a.x, v_sorted, v_xb, v_xh, v_xam, v_off, v_cnt, v_te, v_tm, v_nt};
        encode(s, pipeline(NaxKernel::MoeGatherTile), w.max_tiles, 1, 1, 256, b, p);
    } else {
        const std::array<BufferView, 5> b = {a.x, v_sorted, v_xb, v_xh, v_xam};
        encode(s, pipeline(NaxKernel::MoeGather), w.n_assign, 1, 1, 64, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 16> b = {v_xb, v_xh, v_xam, v_off, v_cnt, v_te, v_tm, v_nt,
                                              ew.w_gate, ew.s_gate, ew.w_up, ew.s_up, v_hb, v_hh, v_ham, v_stats};
        encode(s, pipeline(NaxKernel::MoeGateUp), w.max_tiles, ceil_div(I, QW4_NAX_MOE_GU_BN), 1, 128, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 14> b = {v_hb, v_hh, v_ham, v_off, v_cnt, v_te, v_tm, v_nt,
                                              ew.w_down, ew.s_down, v_sorted, a.weights, v_y, v_stats};
        encode(s, pipeline(NaxKernel::MoeDown), w.max_tiles, ceil_div(D, QW4_NAX_MOE_DN_BN), 1, 128, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 8> b = {v_y, v_inv, a.ids,
                                             a.has_shared ? a.shared : BufferView{},
                                             a.has_shared ? a.shared_gate : BufferView{},
                                             a.out,
                                             a.hc_fuse ? a.hc_x : BufferView{},
                                             a.hc_fuse ? a.hc_inj : BufferView{}};
        encode(s, pipeline(NaxKernel::MoeCombine), ceil_div(D, 1024u), a.tokens, 1, 256, b, p);
    }
    return Status::Ok();
}

Status Qwen4NaxKernels::moe_combine_inv(MetalCommandStream& s, const NaxMoeCombineInvArgs& a) const {
    QW4N_REQUIRE(ready_, "nax moe_combine_inv: kernels not initialised");
    const uint32_t D = a.d_model;
    QW4N_REQUIRE(a.tokens > 0 && a.top_k > 0 && a.top_k <= 16, "nax moe_combine_inv: tokens > 0, top_k in 1..16");
    QW4N_REQUIRE(D > 0 && (D % 4u) == 0 && aligned16(a.y_sorted), "nax moe_combine_inv: d_model / alignment");
    const uint32_t os = or_default(a.out_stride, D);
    const uint32_t ss = or_default(a.shared_stride, D);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * D);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    const uint64_t n_assign = uint64_t(a.tokens) * a.top_k;
    QW4N_REQUIRE(has(a.inv, n_assign * 4u) && has(a.ids, n_assign * 4u) && has(a.out, span(a.tokens, os, D, 2)),
                 "nax moe_combine_inv: routing/out views too small");
    if (a.has_shared) {
        QW4N_REQUIRE(has(a.shared, span(a.tokens, ss, D, 2)) && has(a.shared_gate, span(a.tokens, gs, 1, 2)),
                     "nax moe_combine_inv: shared views too small");
    }
    if (a.hc_fuse) {
        QW4N_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "nax moe_combine_inv: hc_count out of range");
        QW4N_REQUIRE(has(a.hc_x, span(a.tokens, hs, a.hc_count * D, 2)) && has(a.hc_inj, span(a.tokens, is, a.hc_count, 2)),
                     "nax moe_combine_inv: hc views too small");
    }
    Qw4NaxMoeParams p{};
    p.tokens = a.tokens;
    p.top_k = a.top_k;
    p.d_model = D;
    p.out_stride = os;
    p.has_shared = a.has_shared ? 1u : 0u;
    p.shared_stride = ss;
    p.gate_stride = gs;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    p.hf_bitwise = a.hf_bitwise ? 1u : 0u;
    const std::array<BufferView, 8> b = {a.y_sorted, a.inv, a.ids,
                                         a.has_shared ? a.shared : BufferView{},
                                         a.has_shared ? a.shared_gate : BufferView{},
                                         a.out,
                                         a.hc_fuse ? a.hc_x : BufferView{},
                                         a.hc_fuse ? a.hc_inj : BufferView{}};
    encode(s, pipeline(NaxKernel::MoeCombine), ceil_div(D, 1024u), a.tokens, 1, 256, b, p);
    return Status::Ok();
}

// =========================================================================================================
// QSA indexer scoring (prefill)
// =========================================================================================================
Status Qwen4NaxKernels::qsa_score(MetalCommandStream& s, const NaxQsaScoreArgs& a) const {
    QW4N_REQUIRE(ready_, "nax qsa_score: kernels not initialised");
    QW4N_REQUIRE(a.rows > 0 && a.n_heads > 0, "nax qsa_score: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO; // cg of the last row
    if (ng == 0) {
        return Status::Ok();
    }
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * a.q_head_stride);
    const uint32_t ss = or_default(a.score_stride, ng);
    QW4N_REQUIRE(ss >= ng, "nax qsa_score: score_stride smaller than cg");
    QW4N_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)),
                 "nax qsa_score: q view too small");
    QW4N_REQUIRE(has(a.pool, uint64_t(ng) * QW4_QSA_DIM * 2u), "nax qsa_score: pool view too small");
    QW4N_REQUIRE(has(a.scores, span(a.rows, ss, ng, 4)), "nax qsa_score: scores view too small");
    const Qw4QsaScoreParams p{a.rows, a.pos0, a.n_heads, qrs, a.q_head_stride, ss, ng, 0};
    const std::array<BufferView, 3> bufs = {a.q, a.pool, a.scores};
    const bool nax_ok = opts_.m5_qsa && aligned16(a.q) && aligned16(a.pool) && (qrs % 8u) == 0 &&
                        (a.q_head_stride % 8u) == 0;
    if (!nax_ok) {
        // M2 qw4_qsa_score (rollback DYNAMO_NO_QW4_M5_NAX_OPT=1, or operands the NAX tensors cannot address).
        encode(s, pipeline(NaxKernel::QsaScoreM2), ceil_div(ng, 256u), a.rows, 1, 256, bufs, p);
        return Status::Ok();
    }
    NaxQsaTile t = a.tile;
    if (t == NaxQsaTile::Auto) {
        t = a.rows <= 32u ? NaxQsaTile::BM32 : NaxQsaTile::BM64;
    }
    const uint32_t bm = t == NaxQsaTile::BM32 ? 32u : 64u;
    encode(s, pipeline(t == NaxQsaTile::BM32 ? NaxKernel::QsaScoreNax32 : NaxKernel::QsaScoreNax64),
           ceil_div(ng, QW4_NAX_QSA_BN), ceil_div(a.rows, bm), 1, (bm / 16u) * 32u, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// GatedDeltaNet chunked prefill
// =========================================================================================================
Status Qwen4NaxKernels::gdn_chunk(MetalCommandStream& s, const NaxGdnArgs& a) const {
    QW4N_REQUIRE(ready_, "nax gdn_chunk: kernels not initialised");
    QW4N_REQUIRE(a.hv > 0 && a.hk > 0 && a.hv >= a.hk && (a.hv % a.hk) == 0, "nax gdn_chunk: hv must be a multiple of hk");
    QW4N_REQUIRE(a.tokens > 0, "nax gdn_chunk: tokens must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    if (!a.skip_norm) {
        QW4N_REQUIRE((qs % 4u) == 0 && (a.qkv.gpu_addr & 7u) == 0, "nax gdn_chunk: qkv rows must be 8-byte aligned");
        QW4N_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2)), "nax gdn_chunk: qkv view too small");
    }
    const GdnWs w = gdn_ws(a.tokens, a.hv, a.hk);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4N_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                 "nax gdn_chunk: gate views too small");
    QW4N_REQUIRE(has(a.workspace, w.total) && aligned16(a.workspace), "nax gdn_chunk: workspace too small (nax_gdn_workspace_bytes)");
    QW4N_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes) && aligned16(a.state_in) && aligned16(a.state_out),
                 "nax gdn_chunk: state views too small / unaligned");
    QW4N_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u) && aligned16(a.out),
                 "nax gdn_chunk: out view too small / unaligned");
    if (a.mid_tokens != 0) {
        QW4N_REQUIRE((a.mid_tokens % QW4_NAX_GDN_C) == 0 && a.mid_tokens < a.tokens,
                     "nax gdn_chunk: mid_tokens must be an interior multiple of 64");
        QW4N_REQUIRE(has(a.state_mid, sbytes) && aligned16(a.state_mid), "nax gdn_chunk: state_mid too small / unaligned");
    }
    Qw4NaxGdnParams p{a.tokens, w.n_chunks, a.hv, a.hk, qs, w.t_pad, 0, 0};
    if (!a.skip_norm) {
        const std::array<BufferView, 2> b = {a.qkv, a.workspace};
        encode(s, pipeline(NaxKernel::GdnNorm), ceil_div(w.t_pad * (2u * a.hk + a.hv), 4u), 1, 1, 128, b, p);
        barrier(s);
    }
    const bool mixed = p6r_gdn_on(opts_);
    {
        const std::array<BufferView, 3> b = {a.beta, a.g, a.workspace};
        const NaxKernel pk = mixed ? NaxKernel::GdnPrepP6r
                                   : (opts_.p6m_gdn_split ? NaxKernel::GdnPrepP6m : NaxKernel::GdnPrep);
        encode(s, pipeline(pk), w.n_chunks, a.hv, 1, QW4_NAX_GDN_PREP_THREADS, b, p);
    }
    barrier(s);
    {
        const NaxKernel sk = mixed ? NaxKernel::GdnScanP6r
                                   : (opts_.p6p_gdn_prefill ? NaxKernel::GdnScanP6p : NaxKernel::GdnScan);
        BufferView s_in = a.state_in;
        if (a.mid_tokens != 0) {
            Qw4NaxGdnParams head = p;
            head.n_chunks = a.mid_tokens / QW4_NAX_GDN_C;
            const std::array<BufferView, 4> hb = {a.workspace, a.state_in, a.state_mid, a.out};
            encode(s, pipeline(sk), QW4_GDN_DV / QW4_NAX_GDN_SW, a.hv, 1, QW4_NAX_GDN_SCAN_THREADS, hb, head);
            barrier(s);
            p.chunk0 = head.n_chunks;
            s_in = a.state_mid;
        }
        const std::array<BufferView, 4> b = {a.workspace, s_in, a.state_out, a.out};
        encode(s, pipeline(sk), QW4_GDN_DV / QW4_NAX_GDN_SW, a.hv, 1, QW4_NAX_GDN_SCAN_THREADS, b, p);
    }
    return Status::Ok();
}

Status Qwen4NaxKernels::gdn_prefill_conv_norm(MetalCommandStream& s, const NaxGdnConvNormArgs& a) const {
    QW4N_REQUIRE(ready_, "nax gdn_prefill_conv_norm: kernels not initialised");
    QW4N_REQUIRE(a.hv > 0 && a.hk > 0 && a.hv >= a.hk && (a.hv % a.hk) == 0,
                 "nax gdn_prefill_conv_norm: hv must be a multiple of hk");
    QW4N_REQUIRE(a.tokens > 0, "nax gdn_prefill_conv_norm: tokens must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t xs = or_default(a.x_stride, width);
    QW4N_REQUIRE(xs >= width && (xs % 4u) == 0, "nax gdn_prefill_conv_norm: x_stride must be >= width and % 4 == 0");
    QW4N_REQUIRE(aligned8(a.mixed) && aligned8(a.conv_state_in) && aligned8(a.conv_state_out) && aligned8(a.conv_w),
                 "nax gdn_prefill_conv_norm: inputs/state/w must be 8-byte aligned");
    QW4N_REQUIRE(!views_overlap(a.conv_state_in, a.conv_state_out),
                 "nax gdn_prefill_conv_norm: conv_state_out must not alias conv_state_in");
    const GdnWs w = gdn_ws(a.tokens, a.hv, a.hk);
    QW4N_REQUIRE(has(a.mixed, span(a.tokens, xs, width, 2)), "nax gdn_prefill_conv_norm: mixed view too small");
    QW4N_REQUIRE(has(a.conv_state_in, uint64_t(3) * width * 2u) && has(a.conv_state_out, uint64_t(3) * width * 2u),
                 "nax gdn_prefill_conv_norm: conv_state view too small");
    QW4N_REQUIRE(has(a.conv_w, uint64_t(width) * 4u * 2u), "nax gdn_prefill_conv_norm: conv_w view too small");
    QW4N_REQUIRE(has(a.workspace, w.total) && aligned16(a.workspace),
                 "nax gdn_prefill_conv_norm: workspace too small (nax_gdn_workspace_bytes)");
    const Qw4NaxGdnParams p{a.tokens, w.n_chunks, a.hv, a.hk, xs, w.t_pad, 0, 0};
    const uint32_t units = 2u * a.hk + a.hv;
    const std::array<BufferView, 5> b = {a.mixed, a.conv_state_in, a.conv_w, a.conv_state_out, a.workspace};
    encode(s, pipeline(NaxKernel::GdnConvNormP6p), units, w.t_pad / 32u, 1, 128, b, p);
    return Status::Ok();
}

// =========================================================================================================
// head_dim 256 attention prefill (dense causal + QSA sparse)
// =========================================================================================================
Status Qwen4NaxKernels::attention(MetalCommandStream& s, const AttnArgs& a, uint32_t budget_groups) const {
    QW4N_REQUIRE(ready_, "nax attention: kernels not initialised");
    QW4N_REQUIRE(a.rows > 0 && a.heads > 0 && a.hk > 0 && (a.heads % a.hk) == 0, "nax attention: bad head geometry");
    QW4N_REQUIRE(a.head_dim == QW4_NAX_ATTN_D, "nax attention: head_dim must be 256");
    QW4N_REQUIRE(a.page_tokens > 0 && (a.page_tokens % QW4_NAX_ATTN_BK) == 0, "nax attention: page_tokens % 32 != 0");
    const uint32_t D = a.head_dim;
    const uint32_t qhs = or_default(a.q_head_stride, D);
    const uint32_t ghs = or_default(a.g_head_stride, D);
    const uint32_t ohs = or_default(a.o_head_stride, D);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    QW4N_REQUIRE((qrs % 8u) == 0 && (qhs % 8u) == 0 && aligned16(a.q), "nax attention: q must be 16-byte aligned");
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4N_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.heads, qhs, D, 2)), "nax attention: q view too small");
    QW4N_REQUIRE(has(a.gate, span(a.rows, grs, 0, 2) + span(a.heads, ghs, D, 2)), "nax attention: gate too small");
    QW4N_REQUIRE(has(a.out, span(a.rows, ors, 0, 2) + span(a.heads, ohs, D, 2)), "nax attention: out too small");
    QW4N_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "nax attention: page_table too small");
    QW4N_REQUIRE(a.k_pool.valid() && a.v_pool.valid() && aligned16(a.k_pool) && aligned16(a.v_pool),
                 "nax attention: pools required (16-byte aligned)");

    // Dense regime rows: t = pos0 + r <= 4 * budget + 2 (cg(t) <= budget).
    uint32_t n_dense = a.rows;
    if (a.sparse) {
        QW4N_REQUIRE(budget_groups > 0, "nax attention: budget_groups must be > 0");
        const uint64_t t_max_dense = uint64_t(budget_groups) * QW4_QSA_RATIO + 2u;
        n_dense = (uint64_t(a.pos0) > t_max_dense)
                      ? 0u
                      : uint32_t(std::min<uint64_t>(a.rows, t_max_dense - a.pos0 + 1u));
        if (n_dense < a.rows) {
            const uint32_t gqa = a.heads / a.hk;
            const bool can_bq2g8 = opts_.p6l_qsa_bq2g8 && gqa <= 8u && !opts_.p6l_qsa_force_bq32;
            const bool can_bq32  = opts_.p6l_qsa_bq32 && (a.rows - n_dense) >= 16u;
            QW4N_REQUIRE(can_bq2g8 || can_bq32 || gqa <= 16u, "nax attention: sparse path supports H / Hk <= 16");
            QW4N_REQUIRE(has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                         "nax attention: sparse selection views too small");
        }
    }
    Qw4NaxAttnParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.heads = a.heads;
    p.hk = a.hk;
    p.page_tokens = a.page_tokens;
    p.q_row_stride = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride = grs;
    p.g_head_stride = ghs;
    p.o_row_stride = ors;
    p.o_head_stride = ohs;
    p.sel_stride = a.sel_stride;
    p.scale = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(D));
    const bool sp = a.sparse && n_dense < a.rows;
    const std::array<BufferView, 8> bufs = {a.q, a.gate, a.k_pool, a.v_pool, a.page_table,
                                            sp ? a.sel : BufferView{}, sp ? a.sel_count : BufferView{}, a.out};
    if (n_dense > 0) {
        p.row_lo = 0;
        p.row_hi = n_dense;
        encode(s, pipeline(NaxKernel::AttnDense), ceil_div(n_dense, QW4_NAX_ATTN_BQ), a.heads, 1, 256, bufs, p);
    }
    if (sp && p6r_qsa_on(opts_, a.heads / a.hk)) {
        // P6R: bq32 below the cutoff (needs >= 16 rows in its span, as in the P6L dispatch), bq8g8_p6r above.
        // Both kernels tile on the absolute position grid and the split point is an absolute multiple of 64, so
        // every 64-grid chunk decomposition gives the same bits as one call.
        const uint32_t cut = opts_.p6r_qsa_bq32_cutoff;
        auto enc_bq8 = [&](uint32_t r_lo, uint32_t r_hi) {
            p.row_lo = r_lo;
            p.row_hi = r_hi;
            const uint32_t t_lo = a.pos0 + r_lo, t_hi = a.pos0 + r_hi - 1u;
            const uint32_t n_tiles = t_hi / kP6rQsaBq - t_lo / kP6rQsaBq + 1u;
            encode(s, pipeline(NaxKernel::AttnSparseBq8G8P6r), n_tiles, a.hk, 1, 256, bufs, p);
        };
        auto enc_bq32 = [&](uint32_t r_lo, uint32_t r_hi) {
            p.row_lo = r_lo;
            p.row_hi = r_hi;
            const uint32_t t_lo = a.pos0 + r_lo, t_hi = a.pos0 + r_hi - 1u;
            const uint32_t n_tiles = (t_hi / QW4_NAX_ATTN_BQ) - (t_lo / QW4_NAX_ATTN_BQ) + 1u;
            encode(s, pipeline(NaxKernel::AttnSparseBq32), n_tiles, a.heads, 1, 256, bufs, p);
        };
        const uint32_t abs_lo = a.pos0 + n_dense;
        const uint32_t abs_hi = a.pos0 + a.rows;
        const uint32_t r_mid = abs_lo >= cut ? n_dense : (abs_hi <= cut ? a.rows : cut - a.pos0);
        if (r_mid > n_dense) {
            if (r_mid - n_dense >= 16u) {
                enc_bq32(n_dense, r_mid);
            } else {
                enc_bq8(n_dense, r_mid); // short span below the cutoff: bq32 needs >= 16 rows (P6L rule)
            }
        }
        if (r_mid < a.rows) {
            enc_bq8(r_mid, a.rows);
        }
    } else if (sp) {
        // Hybrid QSA sparse dispatch (64-grid invariant: split boundaries are multiples of 64).
        const uint32_t bq32_cutoff = opts_.p6m_qsa_bq32_cutoff;
        const uint32_t gqa = a.heads / a.hk;
        // P6R wave 2: bq2g8 spans -> qw4_attn_prefill_nax_sparse_bq2g8_p6r (0-bit equal) within its union limits.
        const bool use_v2 = p6r_qsa_v2_on(opts_, gqa) && budget_groups <= kP6rQsaV2MaxSel &&
                            (uint64_t(a.pos0) + a.rows) / QW4_QSA_RATIO <= kP6rQsaV2MaxGroups;
        auto encode_sparse_span = [&](uint32_t r_lo, uint32_t r_hi) {
            const uint32_t nr = r_hi - r_lo;
            const uint32_t t_lo = a.pos0 + r_lo;
            const uint32_t t_hi = a.pos0 + r_hi - 1u;
            p.row_lo = r_lo;
            p.row_hi = r_hi;
            const bool allow_bq4 = opts_.p6m_qsa_bq4g8 && gqa <= 8u && !opts_.p6l_qsa_force_bq32;
            const bool allow_bq2 = opts_.p6l_qsa_bq2g8 && gqa <= 8u && !opts_.p6l_qsa_force_bq32;
            const bool allow_bq32 = opts_.p6l_qsa_bq32 && nr >= 16u;
            const bool want_bq32 = allow_bq32 && (opts_.p6l_qsa_force_bq32 || t_hi < bq32_cutoff || (!allow_bq2 && !allow_bq4));
            const bool want_bq4  = !want_bq32 && allow_bq4 && (t_hi < 6144u || !allow_bq2);
            const bool want_bq2  = !want_bq32 && !want_bq4 && allow_bq2;
            if (want_bq32) {
                const uint32_t n_tiles = (t_hi / QW4_NAX_ATTN_BQ) - (t_lo / QW4_NAX_ATTN_BQ) + 1u;
                encode(s, pipeline(NaxKernel::AttnSparseBq32), n_tiles, a.heads, 1, 256, bufs, p);
            } else if (want_bq4) {
                const uint32_t n_tiles = (t_hi >> 2) - (t_lo >> 2) + 1u;
                encode(s, pipeline(NaxKernel::AttnSparseBq4G8), n_tiles, a.hk, 1, 256, bufs, p);
            } else if (want_bq2 && use_v2) {
                const uint32_t n_tiles = (t_hi >> 1) - (t_lo >> 1) + 1u;
                encode(s, pipeline(NaxKernel::AttnSparseBq2G8P6r), n_tiles, a.hk, 1, 256, bufs, p);
            } else if (want_bq2) {
                const uint32_t n_tiles = (t_hi >> 1) - (t_lo >> 1) + 1u;
                encode(s, pipeline(NaxKernel::AttnSparseBq2G8), n_tiles, a.hk, 1, 128, bufs, p);
            } else {
                encode(s, pipeline(NaxKernel::AttnSparse), nr, a.hk, 1, 128, bufs, p);
            }
        };
        const uint32_t abs_lo = a.pos0 + n_dense;
        const uint32_t abs_hi = a.pos0 + a.rows;
        uint32_t cur = n_dense;
        if (abs_lo < bq32_cutoff && abs_hi > bq32_cutoff && opts_.p6l_qsa_bq32 &&
            (opts_.p6l_qsa_bq2g8 || opts_.p6m_qsa_bq4g8) && !opts_.p6l_qsa_force_bq32) {
            const uint32_t r_mid = bq32_cutoff - a.pos0;
            encode_sparse_span(cur, r_mid);
            cur = r_mid;
        }
        constexpr uint32_t kBq4Cutoff = 6144u;
        const uint32_t cur_abs = a.pos0 + cur;
        if (cur_abs < kBq4Cutoff && abs_hi > kBq4Cutoff && opts_.p6m_qsa_bq4g8 && opts_.p6l_qsa_bq2g8 &&
            !opts_.p6l_qsa_force_bq32) {
            const uint32_t r_mid = kBq4Cutoff - a.pos0;
            encode_sparse_span(cur, r_mid);
            cur = r_mid;
        }
        encode_sparse_span(cur, a.rows);
    }
    return Status::Ok();
}

// =========================================================================================================
// P6o fused HcRead (contract §3.2): rmsnorm | barrier | down_act + inj_act | barrier | up_mix (+ tap, + WHT-128)
// =========================================================================================================
Status Qwen4NaxKernels::hc_read_nax(MetalCommandStream& s, const Qwen4Kernels& k, const NaxHcReadArgs& a) const {
    QW4N_REQUIRE(ready_, "nax hc_read: kernels not initialised");
    QW4N_REQUIRE(a.rows > 0 && a.hc_count > 0 && a.hc_count <= 8, "nax hc_read: rows > 0, hc_count in 1..8");
    QW4N_REQUIRE(a.rank > 0 && (a.rank % 8u) == 0, "nax hc_read: rank must be a positive multiple of 8");
    QW4N_REQUIRE(a.d_model > 0 && (a.d_model % 128u) == 0, "nax hc_read: d_model must be a multiple of 128");
    const uint32_t D = a.d_model, W = a.hc_count * D, R = a.rows;
    const uint32_t os = or_default(a.out_stride, D);
    const uint32_t ts = or_default(a.tap_stride, D);
    const bool tap = a.tap.valid();
    const NaxDenseTile tile = a.tile == NaxDenseTile::Auto ? NaxDenseTile::T64x64 : a.tile;
    QW4N_REQUIRE(tile == NaxDenseTile::T64x64 || tile == NaxDenseTile::T16x64, "nax hc_read: tile must be T16x64 | T64x64");
    QW4N_REQUIRE(os >= D && (!tap || ts >= D), "nax hc_read: stride smaller than row");
    QW4N_REQUIRE(has(a.x, uint64_t(R) * W * 2u) && has(a.w_norm, uint64_t(W) * 2u), "nax hc_read: x / w_norm view too small");
    QW4N_REQUIRE(has(a.w_down, uint64_t(a.rank) * W * 2u) && aligned16(a.w_down) &&
                     has(a.w_up, uint64_t(W) * a.rank * 2u) && aligned16(a.w_up),
                 "nax hc_read: w_down / w_up view too small / unaligned");
    QW4N_REQUIRE(has(a.normed, uint64_t(R) * W * 2u) && aligned16(a.normed), "nax hc_read: normed view too small / unaligned");
    QW4N_REQUIRE(has(a.a, uint64_t(R) * a.rank * 2u) && aligned16(a.a), "nax hc_read: a view too small / unaligned");
    QW4N_REQUIRE(!(a.wht && a.a8), "nax hc_read: wht and a8 are mutually exclusive");
    // P6Q: A8 quantizer fused into the up-mix epilogue (x_in optional there); else x_in + dyn_dq_wht128_i8s_prefill.
    const bool a8f = a.a8 && opts_.p6o_hc_nax && opts_.p6q_hc_a8;
    const bool has_x = a.x_in.valid();
    QW4N_REQUIRE(has_x || a8f, "nax hc_read: x_in required (optional only on the fused A8 path)");
    QW4N_REQUIRE(!has_x || (has(a.x_in, span(R, os, D, 2)) && aligned8(a.x_in)),
                 "nax hc_read: x_in view too small / unaligned");
    const uint32_t qs = or_default(a.q_stride, D);
    if (a.a8) {
        QW4N_REQUIRE(a.sign_mode <= 2u, "nax hc_read: sign_mode must be 0..2");
        QW4N_REQUIRE(qs >= D && (qs % 4u) == 0 && has(a.q, span(R, qs, D, 1)) && (a.q.gpu_addr & 3u) == 0,
                     "nax hc_read: a8 q view too small / unaligned (q_stride % 4 == 0)");
        QW4N_REQUIRE(has(a.s_x, uint64_t(R) * (D / 128u) * 4u) && (a.s_x.gpu_addr & 3u) == 0,
                     "nax hc_read: a8 s_x view too small / unaligned");
        QW4N_REQUIRE(a8f || (os % 4u) == 0, "nax hc_read: a8 rollback needs out_stride % 4 == 0");
        QW4N_REQUIRE((!has_x || !views_overlap(a.x_in, a.q)) && (!tap || !views_overlap(a.tap, a.q)),
                     "nax hc_read: a8 q must not alias x_in / tap");
        if (a.sign_mode == 1u) {
            QW4N_REQUIRE(has(a.sign_bits, uint64_t(D / 32u) * 4u) && (a.sign_bits.gpu_addr & 3u) == 0,
                         "nax hc_read: sign_mode 1 needs aligned sign_bits");
        }
    }
    // A8 rollback tail: x_in -> DqKernels::wht_i8s_prefill (IEEE-strict Wht128Q8Rows when p6q_a8_nax).
    auto enc_i8s = [&]() {
        barrier(s);
        DqRotParams rp{};
        rp.rows = R; rp.cols = D; rp.x_stride = os; rp.out_stride = qs; rp.sign_mode = a.sign_mode; rp.flags = 0u;
        rp.seed_lo = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
        rp.seed_hi = static_cast<uint32_t>(a.seed >> 32);
        const std::array<BufferView, 4> b = {a.x_in, a.sign_mode == 1u ? a.sign_bits : a.x_in, a.q, a.s_x};
        const NaxKernel wk = opts_.p6q_a8_nax ? NaxKernel::DqWht128Q8Rows : NaxKernel::DqWht128I8sPrefill;
        encode(s, pipeline(wk), ceil_div(R * (D / 128u), 8u), 1, 1, 256, b, rp);
    };
    if (a.has_inj) {
        QW4N_REQUIRE(has(a.w_inj, uint64_t(a.hc_count) * W * 2u) && aligned16(a.w_inj) &&
                         has(a.inj, uint64_t(R) * a.hc_count * 2u),
                     "nax hc_read: w_inj / inj view too small / unaligned");
    }
    if (tap) {
        QW4N_REQUIRE(has(a.tap, span(R, ts, D, 2)) && aligned8(a.tap), "nax hc_read: tap view too small / unaligned");
    }
    if (a.wht) {
        QW4N_REQUIRE(a.sign_mode <= 2u, "nax hc_read: sign_mode must be 0..2");
        QW4N_REQUIRE((os % 4u) == 0 && (!tap || (ts % 4u) == 0), "nax hc_read: wht needs out / tap strides % 4 == 0");
        QW4N_REQUIRE(has(a.xt, uint64_t(R) * D * (a.xt_bf16 ? 2u : 4u)) && (a.xt_bf16 ? aligned8(a.xt) : aligned16(a.xt)),
                     "nax hc_read: xt view too small / unaligned");
        QW4N_REQUIRE(!views_overlap(a.x_in, a.xt) && (!tap || !views_overlap(a.tap, a.xt)),
                     "nax hc_read: xt must not alias x_in / tap");
        if (a.sign_mode == 1u) {
            QW4N_REQUIRE(has(a.sign_bits, uint64_t(D / 32u) * 4u) && (a.sign_bits.gpu_addr & 3u) == 0,
                         "nax hc_read: sign_mode 1 needs aligned sign_bits");
        }
    }

    RmsNormArgs n{};
    n.x = a.x; n.w = a.w_norm; n.y = a.normed; n.rows = R; n.n_seg = a.hc_count; n.seg_len = D;
    n.w_len = W; n.add_one = true; n.eps = a.eps;
    {
        const Status st = k.rmsnorm(s, n);
        if (!st.ok()) return st;
    }
    barrier(s);

    const bool t16 = tile == NaxDenseTile::T16x64;
    const uint32_t bm = t16 ? 16u : 64u;
    const uint32_t tiles_m = ceil_div(R, bm);
    const uint32_t swz = tiles_m >= 8u ? 3u : (tiles_m >= 4u ? 2u : 0u);

    if (!opts_.p6o_hc_nax) {
        // Rollback: the 6-dispatch NAX chain of qwen4_graph.cpp (rmsnorm | dense down + GEMV inj | lowrank_act |
        // dense up | hc_mix(_tap) / hc_mix(_tap)_wht128).
        QW4N_REQUIRE(has(a.d, uint64_t(R) * a.rank * 2u) && aligned16(a.d) && has(a.u, uint64_t(R) * W * 2u) &&
                         aligned16(a.u) && (!a.has_inj || has(a.inj_raw, uint64_t(R) * a.hc_count * 2u)),
                     "nax hc_read (rollback): d / u / inj_raw scratch too small / unaligned");
        QW4N_REQUIRE(!a.wht || os == D, "nax hc_read (rollback): wht needs a contiguous x_in");
        NaxDenseGemmArgs g{};
        g.x = a.normed; g.w = a.w_down; g.y = a.d; g.m = R; g.n = a.rank; g.k = W; g.tile = tile;
        {
            const Status st = dense_gemm(s, g);
            if (!st.ok()) return st;
        }
        if (a.has_inj) {
            Bf16GemvArgs gi{};
            gi.x = a.normed; gi.w = a.w_inj; gi.y = a.inj_raw; gi.rows = R; gi.n = a.hc_count; gi.k = W;
            const Status st = k.bf16_gemv(s, gi);
            if (!st.ok()) return st;
        }
        barrier(s);
        HcLowrankActArgs la{};
        la.d = a.d; la.a = a.a; la.inj_raw = a.inj_raw; la.inj = a.inj;
        la.rows = R; la.rank = a.rank; la.hc_count = a.hc_count; la.has_inj = a.has_inj;
        {
            const Status st = k.hc_lowrank_act(s, la);
            if (!st.ok()) return st;
        }
        barrier(s);
        NaxDenseGemmArgs gu{};
        gu.x = a.a; gu.w = a.w_up; gu.y = a.u; gu.m = R; gu.n = W; gu.k = a.rank; gu.tile = tile;
        {
            const Status st = dense_gemm(s, gu);
            if (!st.ok()) return st;
        }
        barrier(s);
        if (a.wht) {
            HcMixWhtArgs wa{};
            wa.normed = a.normed; wa.u = a.u; wa.sign_bits = a.sign_bits; wa.x_in = a.x_in; wa.xt = a.xt;
            wa.rows = R; wa.d_model = D; wa.hc_count = a.hc_count; wa.sign_mode = a.sign_mode; wa.seed = a.seed;
            wa.out_bf16 = a.xt_bf16;
            if (tap) {
                wa.tap = a.tap;
                wa.tap_stride = ts;
            }
            return k.hc_mix_wht128(s, wa);
        }
        HcMixArgs mx{};
        mx.normed = a.normed; mx.u = a.u; mx.x_in = a.x_in; mx.rows = R; mx.d_model = D; mx.hc_count = a.hc_count;
        mx.out_stride = os;
        if (tap) {
            mx.tap = a.tap;
            mx.tap_stride = ts;
        }
        {
            const Status st = k.hc_mix(s, mx);
            if (!st.ok() || !a.a8) return st;
        }
        enc_i8s();
        return Status::Ok();
    }

    Qw4HcNaxParams p{};
    p.m = R;
    p.d_model = D;
    p.hc_count = a.hc_count;
    p.rank = a.rank;
    p.n_stride = W;
    p.a_stride = a.rank;
    p.out_stride = os;
    p.tap_stride = tap ? ts : 0u;
    p.inj_stride = a.hc_count;
    p.sign_mode = a.wht ? a.sign_mode : 0u;
    p.seed_lo = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(a.seed >> 32);
    p.xt_bf16 = a.xt_bf16 ? 1u : 0u;
    p.xt_stride = D;
    p.swz_log = swz;
    p.splitk = 1u;

    // T16x64 (<= 16-row passes): split-K down (64 threadgroups at M <= 16 instead of 4); the up-mix prologue reduces.
    const uint32_t S = kHcNaxDownSplitK16; // <= kQw4HcSplitKMax (16) in qw4_hc_prefill_nax.metal
    const bool splitk = t16 && opts_.p6o_hc_splitk && (W % (S * 8u)) == 0 && aligned16(a.ws) &&
                        has(a.ws, nax_hc_read_workspace_bytes(R, a.rank, tile));
    if (splitk) {
        p.splitk = S;
        const std::array<BufferView, 3> b = {a.normed, a.w_down, a.ws};
        encode(s, pipeline(NaxKernel::HcDownPart16x64), ceil_div(a.rank, 64u), tiles_m, S, 128, b, p);
    } else {
        // Single-pass down. Small passes use the 16-row tile even when T64x64 is pinned: 4x the threadgroups, same
        // per-row bits (G0: 0-bit vs the dense 64x64 down + row invariance across the threshold). P6W widens this to
        // R <= 512 so pf_128 (32 vs 8 TGs) / pf_256 (64 vs 16 TGs) / pf_512 (128 vs 32 TGs) saturate 40 cores.
        const uint32_t d16_max = opts_.p6w_hc_d16 ? 512u : kHcNaxSmallRows;
        const bool d16 = t16 || R <= d16_max;
        const uint32_t dtm = ceil_div(R, d16 ? 16u : 64u);
        p.swz_log = dtm >= 8u ? 3u : (dtm >= 4u ? 2u : 0u);
        const std::array<BufferView, 3> b = {a.normed, a.w_down, a.a};
        encode(s, pipeline(d16 ? NaxKernel::HcDownAct16x64 : NaxKernel::HcDownAct64x64), ceil_div(a.rank, 64u), dtm, 1,
               128, b, p);
    }
    if (a.has_inj) {
        // Same inputs as down_act, disjoint outputs: no barrier between the two.
        const std::array<BufferView, 3> b = {a.normed, a.w_inj, a.inj};
        const bool r1 = R <= (opts_.p6w_hc_d16 ? 256u : kHcNaxSmallRows);
        encode(s, pipeline(r1 ? NaxKernel::HcInjActR1 : NaxKernel::HcInjAct), r1 ? R : ceil_div(R, kHcNaxInjRows), 1, 1,
               a.hc_count * 32u, b, p);
    }
    barrier(s);
    // Up-mix variant by pass size (bit-identical either way): 16-row tiles for small passes, 32-row tiles otherwise.
    const bool u16 = R <= (opts_.p6w_hc_d16 ? 128u : kHcNaxSmallRows);
    // Producer / consumer up-mix: BM x 128 tiles (BM = 16 | 32), (producers + 4 consumers) simdgroups.
    const uint32_t ubm = u16 ? kHcNaxUpBm16 : kHcNaxUpBm64;
    const uint32_t utm = ceil_div(R, ubm);
    p.swz_log = utm >= 8u ? 3u : (utm >= 4u ? 2u : 0u);
    if (a8f) {
        // P6Q: x_in -> WHT-128 -> (int8 q, F32 s_x) in the consumer registers (no BF16 x_in round trip).
        const NaxKernel ak = tap ? (u16 ? NaxKernel::HcUpMix16x64TapWhtA8 : NaxKernel::HcUpMix64x64TapWhtA8)
                                 : (u16 ? NaxKernel::HcUpMix16x64WhtA8 : NaxKernel::HcUpMix64x64WhtA8);
        p.out_stride = has_x ? os : 0u;
        p.sign_mode = a.sign_mode;
        p.xt_bf16 = 0u;
        p.xt_stride = qs;
        const BufferView xv = has_x ? a.x_in : a.normed; // placeholder binding when no BF16 x_in store
        const std::array<BufferView, 9> b = {a.a, a.w_up, a.normed, xv, tap ? a.tap : xv,
                                             a.sign_mode == 1u ? a.sign_bits : a.normed, a.q,
                                             splitk ? a.ws : a.normed, a.s_x};
        encode(s, pipeline(ak), D / 128u, utm, 1, u16 ? kHcNaxUpThreads16 : kHcNaxUpThreads64, b, p);
        return Status::Ok();
    }
    NaxKernel uk;
    if (a.wht) {
        uk = tap ? (u16 ? NaxKernel::HcUpMix16x64TapWht : NaxKernel::HcUpMix64x64TapWht)
                 : (u16 ? NaxKernel::HcUpMix16x64Wht : NaxKernel::HcUpMix64x64Wht);
    } else {
        uk = tap ? (u16 ? NaxKernel::HcUpMix16x64Tap : NaxKernel::HcUpMix64x64Tap)
                 : (u16 ? NaxKernel::HcUpMix16x64 : NaxKernel::HcUpMix64x64);
    }
    const BufferView sb = (a.wht && a.sign_mode == 1u) ? a.sign_bits : a.normed;
    const std::array<BufferView, 8> b = {a.a, a.w_up, a.normed, a.x_in, tap ? a.tap : a.x_in, sb,
                                         a.wht ? a.xt : a.x_in, splitk ? a.ws : a.normed};
    uint32_t uthr = u16 ? kHcNaxUpThreads16 : kHcNaxUpThreads64;
    if (opts_.p6q_hc_opt && R <= kHcNaxSp2MaxRows) {
        // P6Q: SP = 2 small-pass up-mix (0-bit == the SP = 1 16-row kernel; see qw4_hc_prefill_nax.metal).
        uk = a.wht ? (tap ? NaxKernel::HcUpMix16x64Sp2TapWht : NaxKernel::HcUpMix16x64Sp2Wht)
                   : (tap ? NaxKernel::HcUpMix16x64Sp2Tap : NaxKernel::HcUpMix16x64Sp2);
        uthr = kHcNaxUpThreads16Sp2;
    }
    encode(s, pipeline(uk), D / 128u, utm, 1, uthr, b, p);
    if (a.a8) {
        enc_i8s(); // p6q_hc_a8 off: A8 activations from the stored x_in (rollback)
    }
    return Status::Ok();
}

} // namespace dynamo::qwen4

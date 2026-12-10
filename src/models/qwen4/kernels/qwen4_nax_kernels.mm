// src/models/qwen4/kernels/qwen4_nax_kernels.mm — Qwen4 M3.1 NAX prefill pipeline cache + monomorphic dispatchers.
//
// See qwen4_nax_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments with cheap
// integer checks (no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "qwen4_nax_kernels.hpp"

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
            return Status::Err(ErrorCode::MetalError,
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
    if (const char* ev = std::getenv("DYNAMO_P6M_QSA_CUTOFF"); ev != nullptr && ev[0] != '\0') {
        const int v = std::atoi(ev);
        if (v >= 0 && v <= 1048576 && (v % 64) == 0) opts_.p6m_qsa_bq32_cutoff = static_cast<uint32_t>(v);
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
    QW4N_REQUIRE((qs % 4u) == 0 && (a.qkv.gpu_addr & 7u) == 0, "nax gdn_chunk: qkv rows must be 8-byte aligned");
    const GdnWs w = gdn_ws(a.tokens, a.hv, a.hk);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4N_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2)), "nax gdn_chunk: qkv view too small");
    QW4N_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                 "nax gdn_chunk: gate views too small");
    QW4N_REQUIRE(has(a.workspace, w.total) && aligned16(a.workspace), "nax gdn_chunk: workspace too small (nax_gdn_workspace_bytes)");
    QW4N_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes) && aligned16(a.state_in) && aligned16(a.state_out),
                 "nax gdn_chunk: state views too small / unaligned");
    QW4N_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u) && aligned16(a.out),
                 "nax gdn_chunk: out view too small / unaligned");
    Qw4NaxGdnParams p{a.tokens, w.n_chunks, a.hv, a.hk, qs, w.t_pad, 0, 0};
    {
        const std::array<BufferView, 2> b = {a.qkv, a.workspace};
        encode(s, pipeline(NaxKernel::GdnNorm), ceil_div(w.t_pad * (2u * a.hk + a.hv), 4u), 1, 1, 128, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 3> b = {a.beta, a.g, a.workspace};
        encode(s, pipeline(opts_.p6m_gdn_split ? NaxKernel::GdnPrepP6m : NaxKernel::GdnPrep),
               w.n_chunks, a.hv, 1, QW4_NAX_GDN_PREP_THREADS, b, p);
    }
    barrier(s);
    {
        const std::array<BufferView, 4> b = {a.workspace, a.state_in, a.state_out, a.out};
        encode(s, pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, a.hv, 1, QW4_NAX_GDN_SCAN_THREADS, b, p);
    }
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
    if (sp) {
        // Hybrid QSA sparse dispatch (64-grid invariant: split boundaries are multiples of 64).
        const uint32_t bq32_cutoff = opts_.p6m_qsa_bq32_cutoff;
        const uint32_t gqa = a.heads / a.hk;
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

} // namespace dynamo::qwen4

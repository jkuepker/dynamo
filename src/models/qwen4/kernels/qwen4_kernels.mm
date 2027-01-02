// src/models/qwen4/kernels/qwen4_kernels.mm — Qwen4 Metal 4 pipeline cache + monomorphic dispatchers.
//
// See qwen4_kernels.hpp for the encoding / hazard rules. Every dispatcher validates its arguments (cheap
// integer checks, no allocation on success) and encodes with stack-resident buffer arrays + inline params.

#include "cache/serving_guards.hpp"
#include "qwen4_kernels.hpp"

#include "models/qwen4/qwen4_mtp_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.gpu_addr != 0 && v.size >= bytes;
}

// [a, a + na) and [b, b + nb) overlap in GPU VA space.
inline bool overlaps(const BufferView& a, const BufferView& b) noexcept {
    return a.gpu_addr < b.gpu_addr + b.size && b.gpu_addr < a.gpu_addr + a.size;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

// Bytes needed by a strided row-major tensor: (rows - 1) * stride + width elements.
inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0 ? 0 : (uint64_t(rows - 1) * stride + width) * elem;
}

inline void barrier(MetalCommandStream& s) {
    s.stage_barrier(StageBarrier::DispatchToDispatch);
}

// View of `v` from byte `off` to its end (invalid when off >= size).
inline BufferView from(const BufferView& v, uint64_t off) noexcept {
    return off < v.size ? v.slice(off, v.size - off) : BufferView{};
}

template <size_t N, typename P>
inline void encode(MetalCommandStream& s, const MetalPipeline& pso,
                   uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx,
                   const std::array<BufferView, N>& bufs, const P& params) {
    s.dispatch_threadgroups(pso, gx, gy, gz, tx, 1, 1, bufs.data(), static_cast<uint32_t>(N),
                            &params, static_cast<uint32_t>(sizeof(P)), 0);
}

#define QW4_REQUIRE(cond, msg) \
    do {                       \
        if (!(cond)) {         \
            return bad(msg);   \
        }                      \
    } while (0)

#define QW4_TRY(expr)                 \
    do {                              \
        const Status _st = (expr);    \
        if (!_st.ok()) {              \
            return _st;               \
        }                             \
    } while (0)

inline bool a16(const BufferView& v) noexcept {
    return (v.gpu_addr & 15u) == 0;
}

inline bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// Internal scratch ring sizes (see Qwen4Kernels::attn_part_ / qsa_cand_).
constexpr uint32_t kAttnPartRows   = 16;
constexpr uint32_t kAttnPartHeads  = 16;
constexpr uint64_t kAttnPartOBytes =
    uint64_t(kAttnPartRows) * kAttnPartHeads * kAttnMaxSplits * QW4_ATTN_MAX_HEAD_DIM * 4u;
constexpr uint64_t kAttnPartBytes = kAttnPartOBytes + uint64_t(kAttnPartRows) * kAttnPartHeads * kAttnMaxSplits * 8u;
constexpr uint64_t kQsaCandKeyBytes = uint64_t(QW4_MAX_ROWS) * kQsaMaxChunks * kQsaBudgetGroups * 4u;
constexpr uint64_t kQsaCandBytes    = 2u * kQsaCandKeyBytes + uint64_t(QW4_MAX_ROWS) * kQsaMaxChunks * 4u;

// ---- M4 dispatch thresholds (within-process paired-ABBA winners, tests/qwen4/test_qwen4_kernels.mm `m4_bench`,
// Qwen4-35B-A3B geometry; losers are NOT dispatched) ----
// R = 1, N <= kM4SmallNMax: qw4_bf16_gemv_rf_r1_s4 (4 outputs / 128-thread TG: N = 256 -> 64 TGs).
//   Won 1.16x..1.70x for N = 32 / 256 / 512 / 640 / 1024 (K = 2048) and N = 256, K = 8192.
constexpr uint32_t kM4SmallNMax = 1024;
// R = 1, kM4SmallNMax < N <= 2048 and K <= 512: qw4_bf16_gemv_rf_r1n2 (NR = 2, 16 outputs / TG) -- the
//   shared-expert down projection [512->2048]: won 1.076x / 1.087x in two runs (paired ranges > 1).
//   Not adopted (keep the M3 NR = 4 rf_r1): [2048->2048] 1.056x / 1.024x (range crossed 1.0), [4096->2048]
//   LOST 0.945x / 0.960x, N = 8192 and the 248320-row lm_head tie.
constexpr uint32_t kM4WideNr2MaxN = 2048;
constexpr uint32_t kM4WideNr2MaxK = 512;
// R = 1 routed down + combine: NR = 1 (qw4_moe_down_combine_rf_r1n1, 256 TGs at D = 2048) instead of the M3
// NR = 2 (128 TGs): won 1.16x.
constexpr bool kM4MoeR1Nr1 = true;
// Zero-spill tile-of-4 gate/up and 2D down + combine for rows >= kM4MoeMinRows, i.e. exactly where M3 selects
// its spilling RMAX = 8 / 16 variants. At rows <= 4 M3's RMAX = 4 kernels do not spill and won (t4 gate/up
// 0.92x, 2D down 0.79x..0.82x), so they keep the M3 kernels.
constexpr uint32_t kM4MoeMinRows = 5;

// ---- M5 dispatch choices (within-process paired-ABBA, tests/qwen4/test_qwen4_kernels.mm `m5_bench`) ----
// rows > 16 GEMV: ONE 2D grid (ceil(N / (SG * NR)), ceil(rows / RMAX)) instead of the M4 host loop of 16-row
// dispatches (DYNAMO_NO_QW4_M5_GEMV_2D=1 restores the loop). Tiny N (hc.inject N = 4, shared-expert scalar gate
// N = 1) uses one-simdgroup threadgroups so the row tiles spread over the cores.
//   2D grid of r16 tiles vs M4 16-row loop (B = 32 / 64; fleetq #16249): 1.002x..1.185x, ranges crossing 1.0 at
//   [2048->8192] and [2048->4096] B = 64, [8192->256] B = 64. Final M5 path (2D grid + r16_tgx tiles + tiny-N
//   r4_s1) vs M4 loop (fleetq #16252): [2048->8192] 1.055x / 1.048x, [2048->4096] 1.052x (range 0.988..1.085) /
//   1.042x, [4096->2048] 1.173x / 1.082x, [2048->256] 1.265x / 1.139x, [8192->256] 1.263x / 1.138x, [8192->4]
//   3.672x / 3.678x, [2048->1] 3.612x / 3.588x (every other paired range > 1) -> used for every rows > 16 GEMV.
//   Tiny N (<= 32): qw4_bf16_gemv_rf_r4_s1 (4-row tiles, one simdgroup / TG) won 3.46x..3.74x over r16_s1 at
//   [8192->4] and [2048->1], B = 32 / 64. LOSER (not dispatched, kept only as the bench comparator):
//   qw4_bf16_gemv_rf_r16_s1 (0.98x..1.03x vs the 8-simdgroup r16).
constexpr uint32_t kM5TinyNMax = 32;
constexpr Kernel   kM5TinyNKernel = Kernel::Bf16GemvRfR4S1;
// Threadgroup-staged x (qw4_bf16_gemv_rf_r16_tgx) replaces qw4_bf16_gemv_rf_r16 wherever r16 ran (9..16-row
// tiles and the rows > 16 2D tiles, N > 32; fleetq #16249 / #16250): B = 16 1.052x..1.473x, B = 12 1.053x..1.361x,
// 2D B = 32 / 64 1.035x..1.255x vs r16 on all five shapes [2048->8192] [2048->4096] [4096->2048] [2048->256]
// [8192->256], every paired range > 1. LOSER: TGX at B = 8 vs the M4 auto choice (r8 / r8n1): 0.754x..0.808x for
// N >= 2048 (1.056x / 1.083x at N = 256 only) -> rows <= 8 keep the M4 kernels.
// QSA multi-chunk (nch > 1) selection in 8-row slices of chunk | merge: R = 16 won 1.41x vs qw4_qsa_topk but
// LOST at R = 32 (0.72x) and R = 64 (0.45x) at t ~ 100K (the slices serialise) -> sliced only up to 16 rows,
// larger multi-chunk row counts keep qw4_qsa_topk. nch == 1 (one direct dispatch) won 3.4x..4.0x at R = 16 / 64.
constexpr uint32_t kM5QsaSliceMaxRows = 16;
// Fusions (fleetq #16249): rmsnorm_rope64 1.607x (R = 1) / 1.582x (R = 8) vs rmsnorm | rope64; qsa_compress_batch +
// qsa_tail_commit_batch 1.602x (B = 16) vs per-slot calls. MTP commit frame 3 (gdn_replay_all + ring_commit_all +
// qsa_tail_commit_all: 3 launches instead of 70) 1.041x, paired range 0.984..1.066 -> NOT a clean GPU-time winner
// (it is kept for the 67 fewer encodes / barriers per commit, CPU-side; DYNAMO_NO_QW4_M5_REPLAY_ALL=1 reverts).
// head_screen_argmax_batch (V = 248320, D = 2048; fleetq #16249; bench rows r % 4 == 3 have no planted winner and
// take the exact full-vocabulary fallback, so R >= 4 includes one fallback row per 4): batched screen vs BF16
// lm_head + argmax R=1 1.424x, R=2 1.274x, R=3 1.146x, R=4 0.505x, R=5 0.465x, R=8 0.405x, R=16 0.637x; vs R
// 1-row screens R=1 0.787x (LOSER), R=2 1.343x .. R=16 2.526x. Two separate costs (fleetq #16255):
//   (a) the batched screen is ALU-bound beyond R = 3: with EVERY row screened (no fallback) it still ties / loses
//       to BF16 at R=4 0.994x (0.949..1.018), R=8 0.653x, R=16 0.879x (~0.37 ms per extra row);
//   (b) any fallback row (at any R, including the 1-row screen) adds a full BF16 W pass on top of the screen.
// -> default routing (Qwen4KernelOpts::m5_batch_screen_lo / _hi = 2 / 3): R = 1 -> 1-row head_screen_argmax
// (1.986x vs BF16), R = 2..3 -> batched (1.326x / 1.137x), R >= 4 -> BF16 lm_head + argmax (= baseline). These
// wins assume all rows screen; a model with a high per-row fallback rate should lower _hi. All routes are 0-bit.

// ---- P6o p6o_hc_decode (DYNAMO_NO_P6O_HC_DECODE=1 reverts; also off under DYNAMO_NO_P6M_HC_OPT=1). Every kernel is
// 0-bit identical to the p6o-off dispatch it replaces (tests/qwen4/test_qwen4_kernels.mm `p6o_hc`); paired ABBA in
// `p6o_hc_bench` (Stage A per kernel, Stage B = the full HcRead chain on / off; numbers in qw4_norm_hc.metal). ----
// qw4_hc_down_inj_gemv_p6o_r<R>: exact-R, kP6oHcDnSg simdgroups x 1 output, U = 4 chunk loads in flight per lane.
constexpr uint32_t kP6oHcDnSg = 4;
// qw4_hc_up_mix_p6o_r<R>{,_tap}: kP6oHcUpSg simdgroups x 1 column (64-thread threadgroups), transposing-butterfly
// epilogue; Qwen4 geometry only (hc_count == 4, rank == 256).
constexpr uint32_t kP6oHcUpSg = 2;
// qw4_rmsnorm_gated_wht128_p6o: kP6oGnwHeads heads (simdgroups) per threadgroup.
constexpr uint32_t kP6oGnwHeads = 2;

// Roofline GEMV variant geometry: compile-time row bound, outputs per simdgroup, simdgroups per threadgroup.
struct GemvRfInfo {
    uint32_t rmax, nr, sg;
    bool     aligned;
};

inline bool gemv_rf_info(Kernel k, GemvRfInfo* out) noexcept {
    switch (k) {
    case Kernel::Bf16GemvRfR1:   *out = {1, 4, 8, true};   return true;
    case Kernel::Bf16GemvRfR2:   *out = {2, 4, 8, true};   return true;
    case Kernel::Bf16GemvRfR4:   *out = {4, 2, 8, true};   return true;
    case Kernel::Bf16GemvRfR8:   *out = {8, 2, 8, true};   return true;
    case Kernel::Bf16GemvRfR16:  *out = {16, 1, 8, true};  return true;
    case Kernel::Bf16GemvRfUa:   *out = {16, 1, 8, false}; return true;
    case Kernel::Bf16GemvRfR4N1: *out = {4, 1, 8, true};   return true;
    case Kernel::Bf16GemvRfR8N1: *out = {8, 1, 8, true};   return true;
    case Kernel::Bf16GemvRfR1S4: *out = {1, 1, 4, true};   return true;
    case Kernel::Bf16GemvRfR1N2: *out = {1, 2, 8, true};   return true;
    case Kernel::Bf16GemvRfR16S1:  *out = {16, 1, 1, true}; return true;
    case Kernel::Bf16GemvRfR4S1:   *out = {4, 1, 1, true};  return true;
    case Kernel::Bf16GemvRfR16Tgx: *out = {16, 1, 8, true}; return true;
    default: return false;
    }
}

// Roofline down + combine variant geometry: (row bound, outputs per simdgroup).
inline bool down_combine_info(Kernel k, uint32_t* rmax, uint32_t* nr) noexcept {
    switch (k) {
    case Kernel::MoeDownCombineRfR1:   *rmax = 1;  *nr = 2; return true;
    case Kernel::MoeDownCombineRfR1N1: *rmax = 1;  *nr = 1; return true;
    case Kernel::MoeDownCombineRfR4:   *rmax = 4;  *nr = 1; return true;
    case Kernel::MoeDownCombineRfR8:   *rmax = 8;  *nr = 1; return true;
    case Kernel::MoeDownCombineRfR16:  *rmax = 16; *nr = 1; return true;
    default: return false;
    }
}

} // namespace

// =========================================================================================================
// Host helpers
// =========================================================================================================
void rope_inv_freq_fp32(float theta, float* out32) {
    for (uint32_t i = 0; i < QW4_ROT_PAIRS; ++i) {
        const float e = static_cast<float>(2u * i) / static_cast<float>(QW4_ROT_DIM);
        out32[i] = 1.0f / std::pow(theta, e);
    }
}

void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const Qw4PleHashConsts& hc, uint32_t* out) {
    auto hist = [&](int64_t t) -> int32_t { return t == 0 ? ctx[0] : (t == 1 ? ctx[1] : ids[t - 2]); };
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t t = int64_t(r) + 2;
        const int32_t s0 = hist(t);
        const int32_t s1 = hist(t - 1);
        const int32_t s2 = (s1 == eos) ? eos : hist(t - 2);
        const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc.mult[0]) ^ (uint64_t(uint32_t(s1)) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc.mult[2]);
        for (uint32_t h = 0; h < QW4_PLE_HEADS; ++h) {
            const uint64_t mixed = h < 8 ? m2 : m3;
            out[size_t(r) * QW4_PLE_HEADS + h] = uint32_t(mixed % hc.prime[h]) + hc.off[h];
        }
    }
}

Status load_qwen4_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path) {
    std::string path;
    QW4_TRY(resolve_metallib_path(cfg, kQwen4MetallibName, &path));
    QW4_TRY(dev.load_metallib(path));
    if (out_path != nullptr) *out_path = path;
    return Status::Ok();
}

Status Qwen4Kernels::init(MetalDevice& dev) {
    ready_ = false;
    for (size_t i = 0; i < kKernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kKernelNames[i], &pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("Qwen4Kernels::init: ") + st.message);
        }
        if (!pipes_[i].valid()) {
            return Status::Err(ErrorCode::BackendError,
                               std::string("Qwen4Kernels::init: invalid pipeline ") + kKernelNames[i]);
        }
    }
    // AGENTS.md §7 rollback flags, read once.
    opts_ = Qwen4KernelOpts{};
    opts_.roofline_gemv = !env_flag("DYNAMO_NO_QW4_ROOFLINE_GEMV");
    opts_.roofline_moe  = !env_flag("DYNAMO_NO_QW4_ROOFLINE_MOE");
    opts_.split_kv      = !env_flag("DYNAMO_NO_QW4_SPLIT_KV");
    opts_.parallel_qsa  = opts_.split_kv && !env_flag("DYNAMO_NO_QW4_PARALLEL_QSA");
    opts_.head_screen   = !env_flag("DYNAMO_NO_QW4_HEAD_SCREEN");
    opts_.m4_small_n    = !env_flag("DYNAMO_NO_QW4_M4_SMALL_N");
    opts_.m4_moe_2d     = !env_flag("DYNAMO_NO_QW4_M4_MOE_2D");
    opts_.m4_hc_fuse    = !env_flag("DYNAMO_NO_QW4_M4_HC_FUSE");
    opts_.m5_gemv_2d        = !env_flag("DYNAMO_NO_QW4_M5_GEMV_2D");
    opts_.m5_batch_screen   = !env_flag("DYNAMO_NO_QW4_M5_BATCH_SCREEN");
    opts_.m5_q4_draft       = !env_flag("DYNAMO_NO_QW4_M5_Q4_DRAFT");
    opts_.m5_fuse_norm_rope = !env_flag("DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE");
    opts_.m5_replay_all     = !env_flag("DYNAMO_NO_QW4_M5_REPLAY_ALL");
    opts_.p6c_dq_moe_direct128 = !env_flag("DYNAMO_NO_P6C_DQ_MOE_DIRECT128");
    opts_.p6f_moe_dc_r1        = !env_flag("DYNAMO_NO_P6F_MOE_DC_R1");
    opts_.p6f_dq_head_screen   = !env_flag("DYNAMO_NO_P6F_DQ_HEAD_SCREEN");
    opts_.p6h_decode_fuse      = !env_flag("DYNAMO_NO_P6H_DECODE_FUSE");
    opts_.p6h_dq_nax_opt       = !env_flag("DYNAMO_NO_P6H_DQ_NAX_OPT");
    opts_.p6h_dq_moe_zcg       = env_flag("DYNAMO_P6H_DQ_MOE_ZCG");
    opts_.p6j_dq_moe_prefill   = !env_flag("DYNAMO_NO_P6J_DQ_MOE_PREFILL");
    opts_.p6k_decode_fuse      = !env_flag("DYNAMO_NO_P6K_DECODE_FUSE");
    opts_.p6k_dq_moe_zcg16     = !env_flag("DYNAMO_NO_P6K_DQ_MOE_ZCG16");
    opts_.p6m_hc_opt           = !env_flag("DYNAMO_NO_P6M_HC_OPT");
    opts_.p6m_lm_argmax_r8     = !env_flag("DYNAMO_NO_P6M_LM_ARGMAX_R8");
    opts_.p6m_moe_verify_opt   = !env_flag("DYNAMO_NO_P6M_MOE_VERIFY_OPT");
    opts_.p6m_moe_nax_down     = !env_flag("DYNAMO_NO_P6M_MOE_NAX_DOWN");
    opts_.p6o_moe_scan         = !env_flag("DYNAMO_NO_P6O_MOE_SCAN");
    opts_.p6o_lm_head_argmax   = !env_flag("DYNAMO_NO_P6O_LM_HEAD_ARGMAX") && !env_flag("DYNAMO_NO_P6O_LM_ARGMAX");
    opts_.p6o_moe_gu_wht       = env_flag("DYNAMO_P6O_MOE_GU_WHT") && !env_flag("DYNAMO_NO_P6O_MOE_GU_WHT");
    opts_.p6o_hc_decode        = !env_flag("DYNAMO_NO_P6O_HC_DECODE");
    opts_.p6p_attn_decode      = !env_flag("DYNAMO_NO_P6P_ATTN_DECODE");
    opts_.p6p_moe_nax          = !env_flag("DYNAMO_NO_P6P_MOE_NAX");
    opts_.p6q_a8_moe_nax       = !env_flag("DYNAMO_NO_P6Q_A8_MOE_NAX");
    opts_.p6r_a8_moe_v2        = !env_flag("DYNAMO_NO_P6R_A8_MOE_V2");
    opts_.p6r_sh_a8            = !env_flag("DYNAMO_NO_P6R_SH_A8");
    opts_.p6r_moe_i2_opt       = !env_flag("DYNAMO_NO_P6R_MOE_I2_OPT");
    opts_.p6r_fast_sampler     = !env_flag("DYNAMO_NO_P6R_FAST_SAMPLER");
    opts_.p6r_moe_nax_i2       = !env_flag("DYNAMO_NO_P6R_MOE_NAX_I2");
    opts_.p6u_moe_nax_1pass    = !env_flag("DYNAMO_NO_P6U_MOE_NAX_1PASS");
    // Measured loser (fleetq #19546 / #19550): opt-in only, like p6o_moe_gu_wht.
    opts_.p6t_gdn_tree_fuse    = env_flag("DYNAMO_P6T_GDN_TREE_FUSE") && !env_flag(kEnvNoP6tGdnTreeFuse);
    // P6o optional pipelines: resolved OUTSIDE the all-or-nothing kKernelNames table (a miss / undersized pipeline only
    // disables that route; the old dispatch is the exact fallback).
    {
        static constexpr std::array<const char*, 4> kLmP6o = {
            "qw4_dq_lm_head_argmax_i8_p6o_r5", "qw4_dq_lm_head_argmax_i8_p6o_r6",
            "qw4_dq_lm_head_argmax_i8_p6o_r7", "qw4_dq_lm_head_argmax_i8_p6o_r8"};
        for (size_t i = 0; i < kLmP6o.size(); ++i) {
            p6o_lm_ok_[i] = dev.get_pipeline(kLmP6o[i], &p6o_lm_pipes_[i]).ok() && p6o_lm_pipes_[i].valid() &&
                            p6o_lm_pipes_[i].max_threads_per_threadgroup >= 128u;
        }
        p6o_gu_wht_threads_ = 0;
        if (dev.get_pipeline("qw4_dq_moe_gu_wht128_p6o_i8", &p6o_gu_wht_i8_).ok() && p6o_gu_wht_i8_.valid()) {
            const uint32_t mt = p6o_gu_wht_i8_.max_threads_per_threadgroup;
            p6o_gu_wht_threads_ = mt >= 1024u ? 1024u : (mt >= 512u ? 512u : 0u);
        }
        // p6o_hc_decode: the 24 exact-R HcRead pipelines resolve all-or-nothing (a miss keeps the p6m / M4 routes).
        bool hc_ok = true;
        for (uint32_t r = 1; r <= 8u; ++r) {
            const std::string rs = std::to_string(r);
            auto get = [&](const std::string& nm, MetalPipeline* out, uint32_t threads) {
                return dev.get_pipeline(nm, out).ok() && out->valid() && out->max_threads_per_threadgroup >= threads;
            };
            hc_ok = hc_ok && get("qw4_hc_down_inj_gemv_p6o_r" + rs, &p6o_hc_dn_[r - 1u], 32u * kP6oHcDnSg) &&
                    get("qw4_hc_up_mix_p6o_r" + rs, &p6o_hc_up_[r - 1u], 32u * kP6oHcUpSg) &&
                    get("qw4_hc_up_mix_p6o_r" + rs + "_tap", &p6o_hc_up_tap_[r - 1u], 32u * kP6oHcUpSg);
        }
        p6o_hc_ok_ = hc_ok;
        p6o_gnw_ok_ = dev.get_pipeline("qw4_rmsnorm_gated_wht128_p6o", &p6o_gnw_).ok() && p6o_gnw_.valid() &&
                      p6o_gnw_.max_threads_per_threadgroup >= 32u * kP6oGnwHeads;
        bool p6p_ok = true;
        auto get_p6p = [&](const std::string& nm, MetalPipeline* out, uint32_t min_threads) {
            return dev.get_pipeline(nm, out).ok() && out->valid() && out->max_threads_per_threadgroup >= min_threads;
        };
        for (uint32_t r = 1u; r <= QW4_MAX_ROWS; ++r) {
            p6p_ok = p6p_ok && get_p6p("qw4_qsa_score_p6p_r" + std::to_string(r), &p6p_qsa_score_[r - 1u], 128u);
        }
        p6p_ok = p6p_ok && get_p6p("qw4_attn_split_mr_p6p", &p6p_attn_mr_, 256u) &&
                 get_p6p("qw4_attn_split_swz_p6p", &p6p_attn_swz_, 256u);
        p6p_attn_ok_ = p6p_ok;
        // P6R optional pipelines.
        p6r_sample_probs_ok_ = get_p6p("qw4_sample_and_probs", &p6r_sample_probs_, 1024u);
        p6r_mtg_ok_ = get_p6p("qw4_sp_chunk_stats", &p6r_mtg_[0], 256u) &&
                      get_p6p("qw4_sample_and_probs_mtg_q", &p6r_mtg_[1], 256u) &&
                      get_p6p("qw4_sample_and_probs_mtg_pick", &p6r_mtg_[2], 1024u) &&
                      get_p6p("qw4_spec_verify_mode_b_mtg_mass", &p6r_mtg_[3], 256u) &&
                      get_p6p("qw4_spec_verify_mode_b_mtg_pick", &p6r_mtg_[4], 1024u);
        static constexpr std::array<const char*, 6> kDcI2 = {
            "qw4_dq_moe_dc_p6r_i2",     "qw4_dq_moe_dc_p6r_i2_n2",     "qw4_dq_moe_dc_p6r_i2_sh4",
            "qw4_dq_moe_dc_p6r_i2_sh4_n2", "qw4_dq_moe_dc_p6r_i2_sh8", "qw4_dq_moe_dc_p6r_i2_sh8_n2"};
        bool i2_ok = get_p6p("qw4_dq_moe_gu_p6r_i2_n1", &p6r_gu_i2_[0], 64u) &&
                     get_p6p("qw4_dq_moe_gu_p6r_i2", &p6r_gu_i2_[1], 64u) &&
                     get_p6p("qw4_dq_moe_wht128", &p6r_wht128_, 32u);
        for (size_t i = 0; i < kDcI2.size(); ++i) {
            i2_ok = i2_ok && get_p6p(kDcI2[i], &p6r_dc_i2_[i], 64u);
        }
        p6r_i2_ok_ = i2_ok;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        QW4_TRY(dev.alloc_shared(kAttnPartBytes, 16384, &attn_part_[i]));
        QW4_TRY(dev.alloc_shared(kQsaCandBytes, 16384, &qsa_cand_[i]));
    }
    attn_ring_ = 0;
    qsa_ring_ = 0;
    ready_ = true;
    return Status::Ok();
}

// =========================================================================================================
// Dense BF16 GEMV / FP8_Block128 GEMV
// =========================================================================================================
namespace {

Status check_gemv(const Bf16GemvArgs& a, bool need_k8) {
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "bf16_gemv: empty shape");
    QW4_REQUIRE(!need_k8 || ((a.k % 8u) == 0 && (xs % 8u) == 0), "bf16_gemv: k and x_stride must be multiples of 8");
    QW4_REQUIRE(xs >= a.k && ys >= a.n, "bf16_gemv: stride smaller than row");
    QW4_REQUIRE(!(a.hc_fuse && a.out_f32), "bf16_gemv: hc_fuse requires BF16 output");
    QW4_REQUIRE(a.hc_act <= 2u, "bf16_gemv: hc_act must be 0, 1 or 2");
    if (a.hc_act != 0u) {
        QW4_REQUIRE(!a.out_f32 && !a.hc_fuse, "bf16_gemv: hc_act requires BF16 output without hc_fuse");
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "bf16_gemv: hc_act needs hc_count in 1..8");
    }
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u), "bf16_gemv: weight view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "bf16_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "bf16_gemv: y view too small");
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "bf16_gemv: hc_count out of range");
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2)), "bf16_gemv: hc_x view too small");
        QW4_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2)), "bf16_gemv: hc_inj view too small");
    }
    return Status::Ok();
}

} // namespace

// One roofline GEMV dispatch of rows [r0, r0 + rr) with variant `kk`: rr <= RMAX is the M3 / M4 1D dispatch
// (grid y = 1); M5 rr > RMAX is one 2D grid of ceil(rr / RMAX) row tiles (0-bit identical per row).
Status Qwen4Kernels::gemv_rf_dispatch(MetalCommandStream& s, const Bf16GemvArgs& a, uint32_t r0, uint32_t rr,
                                      Kernel kk) const {
    GemvRfInfo vi{};
    QW4_REQUIRE(gemv_rf_info(kk, &vi) && rr > 0, "bf16_gemv: bad roofline variant / row count");
    const uint32_t tiles = ceil_div(rr, vi.rmax);
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    Qw4GemvParams p{};
    p.n = a.n;
    p.k = a.k;
    p.rows = rr;
    p.x_stride = xs;
    p.y_stride = ys;
    p.out_f32 = a.out_f32 ? 1u : 0u;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    p.hc_act = a.hc_act;
    const std::array<BufferView, 5> bufs = {
        a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2)),
        a.w,
        a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)),
        a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2)) : BufferView{},
        a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2)) : BufferView{},
    };
    encode(s, pipeline(kk), ceil_div(a.n, vi.sg * vi.nr), tiles, 1, 32u * vi.sg, bufs, p);
    return Status::Ok();
}

// Roofline GEMV: <= 16-row dispatches of qw4_bf16_gemv_rf_* (bit-identical to qw4_bf16_gemv per row); M5: rows > 16
// as one 2D grid of 16-row tiles (tiny N: one-simdgroup threadgroups).
Status Qwen4Kernels::gemv_rf(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    const uint32_t xs = or_default(a.x_stride, a.k);
    const bool aligned = (a.k % 8u) == 0 && (xs % 8u) == 0 && a16(a.x) && a16(a.w);
    if (opts_.m5_gemv_2d && a.rows > QW4_MAX_BATCH) {
        Kernel kk = Kernel::Bf16GemvRfUa;
        if (aligned) {
            kk = a.n <= kM5TinyNMax ? kM5TinyNKernel : Kernel::Bf16GemvRfR16Tgx;
        }
        return gemv_rf_dispatch(s, a, 0, a.rows, kk);
    }
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_BATCH) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_BATCH, a.rows - r0);
        Kernel kk = Kernel::Bf16GemvRfUa;
        if (aligned) {
            if (rr == 1) {
                kk = Kernel::Bf16GemvRfR1;
                if (opts_.m4_small_n) {
                    // M4: 40-core occupancy for small N (hc.down / router N = 256, shared expert / attn k,v
                    // N = 512, idx_qk N = 640, G.a / G.b N = 32, scalar gates N = 1 / 4).
                    if (a.n <= kM4SmallNMax) {
                        kk = Kernel::Bf16GemvRfR1S4;
                    } else if (a.n <= kM4WideNr2MaxN && a.k <= kM4WideNr2MaxK) {
                        kk = Kernel::Bf16GemvRfR1N2;
                    }
                }
            } else if (rr == 2) {
                kk = Kernel::Bf16GemvRfR2;
            } else if (rr <= 8) {
                // Multi-row: activation reuse (NR = 2) only pays when it still leaves >= 512 threadgroups;
                // otherwise keep one output per simdgroup (M2's parallelism) with 16-byte lanes.
                const bool wide = ceil_div(a.n, 16u) >= 512u;
                if (rr <= 4) {
                    kk = wide ? Kernel::Bf16GemvRfR4 : Kernel::Bf16GemvRfR4N1;
                } else {
                    kk = wide ? Kernel::Bf16GemvRfR8 : Kernel::Bf16GemvRfR8N1;
                }
            } else {
                // M5: threadgroup-staged x for 9..16-row tiles (won 1.05x..1.47x vs r16; tiny N keeps r16).
                kk = (opts_.m5_gemv_2d && a.n > kM5TinyNMax) ? Kernel::Bf16GemvRfR16Tgx : Kernel::Bf16GemvRfR16;
            }
        }
        QW4_TRY(gemv_rf_dispatch(s, a, r0, rr, kk));
    }
    return Status::Ok();
}

Status Qwen4Kernels::bf16_gemv_pinned(MetalCommandStream& s, const Bf16GemvArgs& a, Kernel k) const {
    QW4_REQUIRE(ready_, "bf16_gemv_pinned: kernels not initialised");
    QW4_TRY(check_gemv(a, false));
    GemvRfInfo vi{};
    QW4_REQUIRE(gemv_rf_info(k, &vi), "bf16_gemv_pinned: not a roofline GEMV kernel");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const bool aligned = (a.k % 8u) == 0 && (xs % 8u) == 0 && a16(a.x) && a16(a.w);
    QW4_REQUIRE(aligned || !vi.aligned, "bf16_gemv_pinned: aligned variant needs K % 8 == 0 and 16-byte views");
    if (opts_.m5_gemv_2d) {
        return gemv_rf_dispatch(s, a, 0, a.rows, k); // M5: one 2D grid of RMAX-row tiles
    }
    for (uint32_t r0 = 0; r0 < a.rows; r0 += vi.rmax) {
        QW4_TRY(gemv_rf_dispatch(s, a, r0, std::min<uint32_t>(vi.rmax, a.rows - r0), k));
    }
    return Status::Ok();
}

Status Qwen4Kernels::bf16_gemv_batch(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    QW4_REQUIRE(ready_, "bf16_gemv_batch: kernels not initialised");
    QW4_TRY(check_gemv(a, false));
    return gemv_rf(s, a);
}

Status Qwen4Kernels::bf16_gemv(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    QW4_REQUIRE(ready_, "bf16_gemv: kernels not initialised");
    QW4_TRY(check_gemv(a, true));
    if (opts_.roofline_gemv) {
        return gemv_rf(s, a);
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    const MetalPipeline& pso = pipeline(Kernel::Bf16Gemv); // M2 baseline (DYNAMO_NO_QW4_ROOFLINE_GEMV=1)
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n = a.n;
        p.k = a.k;
        p.rows = rr;
        p.x_stride = xs;
        p.y_stride = ys;
        p.out_f32 = a.out_f32 ? 1u : 0u;
        p.hc_fuse = a.hc_fuse ? 1u : 0u;
        p.hc_count = a.hc_count;
        p.hc_row_stride = hs;
        p.inj_stride = is;
        p.hc_act = a.hc_act;
        const std::array<BufferView, 5> bufs = {
            a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2)),
            a.w,
            a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)),
            a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2)) : BufferView{},
            a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2)) : BufferView{},
        };
        encode(s, pso, ceil_div(a.n, 8u), 1, 1, 256, bufs, p);
    }
    return Status::Ok();
}

Status Qwen4Kernels::fp8b128_gemv(MetalCommandStream& s, const Fp8GemvArgs& a) const {
    QW4_REQUIRE(ready_, "fp8b128_gemv: kernels not initialised");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && a.k > 0, "fp8b128_gemv: empty shape");
    QW4_REQUIRE((a.n % 128u) == 0 && (a.k % 128u) == 0, "fp8b128_gemv: n and k must be multiples of 128");
    QW4_REQUIRE((xs % 4u) == 0 && xs >= a.k && ys >= a.n, "fp8b128_gemv: bad strides");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k), "fp8b128_gemv: weight view too small");
    QW4_REQUIRE(has(a.scale, uint64_t(a.n / 128u) * (a.k / 128u) * 4u), "fp8b128_gemv: scale view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2)), "fp8b128_gemv: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "fp8b128_gemv: y view too small");
    const MetalPipeline& pso = pipeline(Kernel::Fp8b128Gemv);
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, a.rows - r0);
        Qw4GemvParams p{};
        p.n = a.n;
        p.k = a.k;
        p.rows = rr;
        p.x_stride = xs;
        p.y_stride = ys;
        p.out_f32 = a.out_f32 ? 1u : 0u;
        const std::array<BufferView, 4> bufs = {
            a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2)),
            a.w,
            a.scale,
            a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)),
        };
        encode(s, pso, ceil_div(a.n, 8u), 1, 1, 256, bufs, p);
    }
    return Status::Ok();
}

// =========================================================================================================
// MoE
// =========================================================================================================
Status Qwen4Kernels::moe_route(MetalCommandStream& s, const MoeRouteArgs& a) const {
    QW4_REQUIRE(ready_, "moe_route: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.n_experts);
    QW4_REQUIRE(a.rows > 0 && a.n_experts > 0 && a.n_experts <= 1024, "moe_route: n_experts must be 1..1024");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.top_k <= a.n_experts, "moe_route: top_k must be 1..16");
    QW4_REQUIRE(has(a.logits, span(a.rows, ls, a.n_experts, 2)), "moe_route: logits view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_route: ids view too small");
    QW4_REQUIRE(has(a.weights, uint64_t(a.rows) * a.top_k * 2u), "moe_route: weights view too small");
    QW4_REQUIRE(has(a.probs, uint64_t(a.rows) * a.n_experts * 4u), "moe_route: probs view too small");
    Qw4RouteParams p{a.rows, a.n_experts, a.top_k, ls};
    const std::array<BufferView, 4> bufs = {a.logits, a.ids, a.weights, a.probs};
    encode(s, pipeline(Kernel::MoeRoute), a.rows, 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_union(MetalCommandStream& s, const MoeUnionArgs& a) const {
    QW4_REQUIRE(ready_, "moe_union: kernels not initialised");
    const bool rf = opts_.roofline_moe || a.rows > QW4_MAX_ROWS;
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_BATCH, "moe_union: rows must be 1..16");
    QW4_REQUIRE(a.top_k > 0 && a.top_k <= 16 && a.n_experts <= 1024, "moe_union: bad top_k / n_experts");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: ids view too small");
    QW4_REQUIRE(has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u), "moe_union: union_ids view too small");
    QW4_REQUIRE(has(a.union_count, 4u), "moe_union: union_count view too small");
    Qw4MoeUnionParams p{a.rows, a.top_k, a.n_experts, 0};
    const std::array<BufferView, 3> bufs = {a.ids, a.union_ids, a.union_count};
    encode(s, pipeline(rf ? Kernel::MoeUnionRf : Kernel::MoeUnion), 1, 1, 1, 32, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::e4m3_probe(MetalCommandStream& s, const BufferView& out_m2, const BufferView& out_m3) const {
    QW4_REQUIRE(ready_, "e4m3_probe: kernels not initialised");
    QW4_REQUIRE(has(out_m2, 1024u) && has(out_m3, 1024u), "e4m3_probe: views too small");
    const uint32_t dummy = 0;
    const std::array<BufferView, 2> bufs = {out_m2, out_m3};
    encode(s, pipeline(Kernel::E4m3Probe), 1, 1, 1, 256, bufs, dummy);
    return Status::Ok();
}

namespace {

Status check_experts(const MoeExpertWeights& ew) {
    QW4_REQUIRE(ew.n_experts > 0 && ew.d_model > 0 && ew.d_ff > 0, "moe: empty expert shape");
    QW4_REQUIRE((ew.d_model % 128u) == 0 && (ew.d_ff % 128u) == 0, "moe: d_model / d_ff must be multiples of 128");
    const uint64_t wb = uint64_t(ew.n_experts) * ew.d_ff * ew.d_model;
    const uint64_t sb = uint64_t(ew.n_experts) * (ew.d_ff / 128u) * (ew.d_model / 128u) * 4u;
    QW4_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb), "moe: expert weight view too small");
    QW4_REQUIRE(has(ew.s_gate, sb) && has(ew.s_up, sb) && has(ew.s_down, sb), "moe: expert scale view too small");
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::moe_gate_up(MetalCommandStream& s, const MoeGateUpArgs& a) const {
    QW4_REQUIRE(ready_, "moe_gate_up: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    const uint32_t xs = or_default(a.x_stride, a.ew.d_model);
    const bool rf = opts_.roofline_moe && (xs % 8u) == 0 && a16(a.x) && a16(a.h) && a16(a.ew.w_gate) &&
                    a16(a.ew.w_up);
    if (rf) {
        QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_BATCH && a.top_k > 0 && a.top_k <= 16,
                    "moe_gate_up: bad rows/top_k");
        QW4_REQUIRE(has(a.x, span(a.rows, xs, a.ew.d_model, 2)), "moe_gate_up: x view too small");
        QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) &&
                        has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_count, 4u),
                    "moe_gate_up: routing views too small");
        QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_gate_up: h view too small");
        Kernel kk = Kernel::MoeGateUpRfR16;
        uint32_t nr = 1;
        if (a.rows == 1) {
            kk = Kernel::MoeGateUpRfR1; nr = 2;
        } else if (opts_.m4_moe_2d && a.rows >= kM4MoeMinRows) {
            kk = Kernel::MoeGateUpRfT4; // M4 zero-spill tile-of-4 rows (bit-identical)
        } else if (a.rows <= 4) {
            kk = Kernel::MoeGateUpRfR4;
        } else if (a.rows <= 8) {
            kk = Kernel::MoeGateUpRfR8;
        }
        Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, xs, a.ew.n_experts, 0, 0};
        const std::array<BufferView, 9> bufs = {a.x,         a.ids,      a.union_ids, a.union_count, a.ew.w_gate,
                                                a.ew.s_gate, a.ew.w_up,  a.ew.s_up,   a.h};
        encode(s, pipeline(kk), ceil_div(a.ew.d_ff, 8u * nr), a.rows * a.top_k, 1, 256, bufs, p);
        return Status::Ok();
    }
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS && a.top_k > 0 && a.top_k <= 16, "moe_gate_up: bad rows/top_k");
    QW4_REQUIRE((xs % 4u) == 0, "moe_gate_up: x_stride must be a multiple of 4");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.ew.d_model, 2)), "moe_gate_up: x view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) &&
                    has(a.union_count, 4u),
                "moe_gate_up: routing views too small");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_gate_up: h view too small");
    Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, xs, a.ew.n_experts, 0, 0};
    const std::array<BufferView, 9> bufs = {a.x,          a.ids,       a.union_ids, a.union_count, a.ew.w_gate,
                                            a.ew.s_gate,  a.ew.w_up,   a.ew.s_up,   a.h};
    encode(s, pipeline(Kernel::MoeGateUp), ceil_div(a.ew.d_ff, 8u), a.rows * a.top_k, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_down(MetalCommandStream& s, const MoeDownArgs& a) const {
    QW4_REQUIRE(ready_, "moe_down: kernels not initialised");
    QW4_TRY(check_experts(a.ew));
    // M4: 2D-parallel zero-spill qw4_moe_down_rf (rows <= 16, bit-identical to qw4_moe_down).
    const bool d2 = opts_.roofline_moe && opts_.m4_moe_2d && a16(a.h) && a16(a.ew.w_down);
    QW4_REQUIRE(a.rows > 0 && a.rows <= (d2 ? QW4_MAX_BATCH : QW4_MAX_ROWS) && a.top_k > 0 && a.top_k <= 16,
                "moe_down: bad rows/top_k");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_down: h view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.weights, uint64_t(a.rows) * a.top_k * 2u) &&
                    has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_count, 4u),
                "moe_down: routing views too small");
    QW4_REQUIRE(has(a.y, uint64_t(a.rows) * a.top_k * a.ew.d_model * 2u), "moe_down: y view too small");
    Qw4MoeExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, a.ew.d_ff, a.ew.n_experts, 0, 0};
    const std::array<BufferView, 8> bufs = {a.h,         a.ids,         a.weights,   a.union_ids,
                                            a.union_count, a.ew.w_down, a.ew.s_down, a.y};
    encode(s, pipeline(d2 ? Kernel::MoeDownRf : Kernel::MoeDown), ceil_div(a.ew.d_model, 8u), a.rows * a.top_k, 1,
           256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::swiglu(MetalCommandStream& s, const SwigluArgs& a) const {
    QW4_REQUIRE(ready_, "swiglu: kernels not initialised");
    const uint32_t gs = or_default(a.g_stride, a.n), us = or_default(a.u_stride, a.n), hs = or_default(a.h_stride, a.n);
    QW4_REQUIRE(a.rows > 0 && a.n > 0, "swiglu: empty shape");
    QW4_REQUIRE(has(a.g, span(a.rows, gs, a.n, 2)) && has(a.u, span(a.rows, us, a.n, 2)) &&
                    has(a.h, span(a.rows, hs, a.n, 2)),
                "swiglu: view too small");
    Qw4SwigluParams p{a.rows, a.n, gs, us, hs, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.g, a.u, a.h};
    encode(s, pipeline(Kernel::Swiglu), ceil_div(a.n, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_combine(MetalCommandStream& s, const MoeCombineArgs& a) const {
    QW4_REQUIRE(ready_, "moe_combine: kernels not initialised");
    const uint32_t ss = or_default(a.shared_stride, a.d_model);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t os = or_default(a.out_stride, a.d_model);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.top_k > 0 && a.top_k <= 16 && a.d_model > 0, "moe_combine: bad shape");
    QW4_REQUIRE(has(a.y_experts, uint64_t(a.rows) * a.top_k * a.d_model * 2u), "moe_combine: y view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u), "moe_combine: ids view too small");
    QW4_REQUIRE(has(a.out, span(a.rows, os, a.d_model, 2)), "moe_combine: out view too small");
    if (a.has_shared) {
        QW4_REQUIRE(has(a.shared, span(a.rows, ss, a.d_model, 2)) && has(a.shared_gate, span(a.rows, gs, 1, 2)),
                    "moe_combine: shared views too small");
    }
    if (a.hc_fuse) {
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.d_model, 2)) &&
                        has(a.hc_inj, span(a.rows, is, a.hc_count, 2)),
                    "moe_combine: hc views too small");
    }
    Qw4MoeCombineParams p{};
    p.rows = a.rows;
    p.top_k = a.top_k;
    p.d_model = a.d_model;
    p.hf_bitwise = a.hf_bitwise ? 1u : 0u;
    p.has_shared = a.has_shared ? 1u : 0u;
    p.shared_stride = ss;
    p.gate_stride = gs;
    p.out_stride = os;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    const std::array<BufferView, 7> bufs = {
        a.y_experts, a.ids,
        a.has_shared ? a.shared : BufferView{}, a.has_shared ? a.shared_gate : BufferView{},
        a.out,
        a.hc_fuse ? a.hc_x : BufferView{}, a.hc_fuse ? a.hc_inj : BufferView{},
    };
    encode(s, pipeline(Kernel::MoeCombine), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

namespace {

Status check_down_combine(const MoeDownCombineArgs& a) {
    QW4_TRY(check_experts(a.ew));
    const uint32_t D = a.ew.d_model;
    const uint32_t ss = or_default(a.shared_stride, D);
    const uint32_t gs = or_default(a.gate_stride, 1);
    const uint32_t os = or_default(a.out_stride, D);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * D);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_BATCH && a.top_k > 0 && a.top_k <= 16,
                "moe_down_combine: bad rows/top_k");
    QW4_REQUIRE(a16(a.h) && a16(a.ew.w_down), "moe_down_combine: h / w_down must be 16-byte aligned");
    QW4_REQUIRE(has(a.h, uint64_t(a.rows) * a.top_k * a.ew.d_ff * 2u), "moe_down_combine: h view too small");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.weights, uint64_t(a.rows) * a.top_k * 2u) &&
                    has(a.union_ids, uint64_t(a.rows) * a.top_k * 4u) && has(a.union_count, 4u),
                "moe_down_combine: routing views too small");
    QW4_REQUIRE(has(a.out, span(a.rows, os, D, 2)), "moe_down_combine: out view too small");
    if (a.has_shared) {
        QW4_REQUIRE(has(a.shared, span(a.rows, ss, D, 2)) && has(a.shared_gate, span(a.rows, gs, 1, 2)),
                    "moe_down_combine: shared views too small");
    }
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8, "moe_down_combine: hc_count out of range");
        QW4_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * D, 2)) && has(a.hc_inj, span(a.rows, is, a.hc_count, 2)),
                    "moe_down_combine: hc views too small");
    }
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::down_combine_dispatch(MetalCommandStream& s, const MoeDownCombineArgs& a, Kernel kk) const {
    uint32_t rmax = 0, nr = 0;
    QW4_REQUIRE(down_combine_info(kk, &rmax, &nr) && a.rows <= rmax, "moe_down_combine: bad variant / row count");
    const uint32_t D = a.ew.d_model;
    Qw4MoeDownCombineParams p{};
    p.rows = a.rows;
    p.top_k = a.top_k;
    p.d_model = D;
    p.d_ff = a.ew.d_ff;
    p.n_experts = a.ew.n_experts;
    p.hf_bitwise = a.hf_bitwise ? 1u : 0u;
    p.has_shared = a.has_shared ? 1u : 0u;
    p.shared_stride = or_default(a.shared_stride, D);
    p.gate_stride = or_default(a.gate_stride, 1);
    p.out_stride = or_default(a.out_stride, D);
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = or_default(a.hc_row_stride, a.hc_count * D);
    p.inj_stride = or_default(a.inj_stride, a.hc_count);
    const std::array<BufferView, 12> bufs = {
        a.h,           a.ids,        a.weights,    a.union_ids, a.union_count, a.ew.w_down, a.ew.s_down,
        a.has_shared ? a.shared : BufferView{},  a.has_shared ? a.shared_gate : BufferView{},
        a.out,
        a.hc_fuse ? a.hc_x : BufferView{},       a.hc_fuse ? a.hc_inj : BufferView{},
    };
    encode(s, pipeline(kk), ceil_div(D, 8u * nr), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::moe_down_combine(MetalCommandStream& s, const MoeDownCombineArgs& a) const {
    QW4_REQUIRE(ready_, "moe_down_combine: kernels not initialised");
    QW4_TRY(check_down_combine(a));
    Kernel kk = Kernel::MoeDownCombineRfR16;
    if (a.rows == 1) {
        kk = (opts_.m4_moe_2d && kM4MoeR1Nr1) ? Kernel::MoeDownCombineRfR1N1 : Kernel::MoeDownCombineRfR1;
    } else if (a.rows <= 4) {
        kk = Kernel::MoeDownCombineRfR4;
    } else if (a.rows <= 8) {
        kk = Kernel::MoeDownCombineRfR8;
    }
    return down_combine_dispatch(s, a, kk);
}

Status Qwen4Kernels::moe_down_combine_pinned(MetalCommandStream& s, const MoeDownCombineArgs& a, Kernel k) const {
    QW4_REQUIRE(ready_, "moe_down_combine_pinned: kernels not initialised");
    QW4_TRY(check_down_combine(a));
    return down_combine_dispatch(s, a, k);
}

Status Qwen4Kernels::moe_layer(MetalCommandStream& s, const MoeLayerArgs& a) const {
    const bool rf = opts_.roofline_moe && a16(a.x) && a16(a.h) && a16(a.experts.w_down) &&
                    (a.experts.d_model % 8u) == 0;
    QW4_REQUIRE(a.rows > 0 && a.rows <= (rf ? QW4_MAX_BATCH : QW4_MAX_ROWS), "moe_layer: rows must be 1..8 (16)");
    const MoeExpertWeights& ew = a.experts;
    const uint32_t D = ew.d_model, E = ew.n_experts, Is = a.shared_ff;

    Bf16GemvArgs g{};
    g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = a.rows; g.n = E; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    // Shared expert gate/up and scalar gate are independent of routing.
    g.w = a.w_sh_gate; g.y = a.sh_g; g.n = Is;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_up; g.y = a.sh_u;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.n = 1;
    QW4_TRY(bf16_gemv(s, g));
    barrier(s);

    MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, a.rows, E, a.top_k, E};
    QW4_TRY(moe_route(s, ra));
    SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, a.rows, Is, 0, 0, 0};
    QW4_TRY(swiglu(s, sw));
    barrier(s);

    MoeUnionArgs ua{a.ids, a.union_ids, a.union_count, a.rows, a.top_k, E};
    QW4_TRY(moe_union(s, ua));
    Bf16GemvArgs gd{};
    gd.x = a.sh_h; gd.w = a.w_sh_down; gd.y = a.sh_out; gd.rows = a.rows; gd.n = D; gd.k = Is;
    QW4_TRY(bf16_gemv(s, gd));
    barrier(s);

    MoeGateUpArgs gu{};
    gu.x = a.x; gu.ids = a.ids; gu.union_ids = a.union_ids; gu.union_count = a.union_count; gu.h = a.h;
    gu.ew = ew; gu.rows = a.rows; gu.top_k = a.top_k;
    QW4_TRY(moe_gate_up(s, gu));
    barrier(s);

    // M4: R >= 5 -> 2D-parallel zero-spill routed down (y_experts) + barrier + ascending-id combine, bit-identical
    // to the fused 1D down_combine (which serialises the whole union inside every threadgroup).
    const bool two_d = rf && opts_.m4_moe_2d && a.rows >= kM4MoeMinRows &&
                       has(a.y_experts, uint64_t(a.rows) * a.top_k * D * 2u);
    if (two_d) {
        MoeDownArgs dn{};
        dn.h = a.h; dn.ids = a.ids; dn.weights = a.weights; dn.union_ids = a.union_ids;
        dn.union_count = a.union_count; dn.y = a.y_experts; dn.ew = ew; dn.rows = a.rows; dn.top_k = a.top_k;
        QW4_TRY(moe_down(s, dn));
        barrier(s);
        MoeCombineArgs cb{};
        cb.y_experts = a.y_experts; cb.ids = a.ids; cb.shared = a.sh_out; cb.shared_gate = a.sh_gate; cb.out = a.out;
        cb.hc_x = a.hc_x; cb.hc_inj = a.hc_inj; cb.rows = a.rows; cb.top_k = a.top_k; cb.d_model = D;
        cb.gate_stride = 1; cb.has_shared = true; cb.hf_bitwise = a.hf_bitwise; cb.hc_fuse = a.hc_fuse;
        cb.hc_count = a.hc_count;
        return moe_combine(s, cb);
    }
    if (rf) {
        MoeDownCombineArgs dc{};
        dc.h = a.h; dc.ids = a.ids; dc.weights = a.weights; dc.union_ids = a.union_ids;
        dc.union_count = a.union_count; dc.shared = a.sh_out; dc.shared_gate = a.sh_gate; dc.out = a.out;
        dc.hc_x = a.hc_x; dc.hc_inj = a.hc_inj; dc.ew = ew; dc.rows = a.rows; dc.top_k = a.top_k;
        dc.gate_stride = 1; dc.has_shared = true; dc.hf_bitwise = a.hf_bitwise; dc.hc_fuse = a.hc_fuse;
        dc.hc_count = a.hc_count;
        return moe_down_combine(s, dc);
    }

    MoeDownArgs dn{};
    dn.h = a.h; dn.ids = a.ids; dn.weights = a.weights; dn.union_ids = a.union_ids; dn.union_count = a.union_count;
    dn.y = a.y_experts; dn.ew = ew; dn.rows = a.rows; dn.top_k = a.top_k;
    QW4_TRY(moe_down(s, dn));
    barrier(s);

    MoeCombineArgs cb{};
    cb.y_experts = a.y_experts; cb.ids = a.ids; cb.shared = a.sh_out; cb.shared_gate = a.sh_gate; cb.out = a.out;
    cb.hc_x = a.hc_x; cb.hc_inj = a.hc_inj; cb.rows = a.rows; cb.top_k = a.top_k; cb.d_model = D;
    cb.gate_stride = 1; cb.has_shared = true; cb.hf_bitwise = a.hf_bitwise; cb.hc_fuse = a.hc_fuse;
    cb.hc_count = a.hc_count;
    return moe_combine(s, cb);
}

// =========================================================================================================
// Norms / HC / RoPE
// =========================================================================================================
Status Qwen4Kernels::rmsnorm(MetalCommandStream& s, const RmsNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_seg > 0 && a.seg_len > 0, "rmsnorm: empty shape");
    const uint32_t xss = or_default(a.x_seg_stride, a.seg_len);
    const uint32_t yss = or_default(a.y_seg_stride, a.seg_len);
    const uint32_t xrs = or_default(a.x_row_stride, a.n_seg * xss);
    const uint32_t yrs = or_default(a.y_row_stride, a.n_seg * yss);
    const uint32_t wl = or_default(a.w_len, a.seg_len);
    QW4_REQUIRE((wl % a.seg_len) == 0, "rmsnorm: w_len must be a multiple of seg_len");
    QW4_REQUIRE(has(a.w, uint64_t(wl) * 2u), "rmsnorm: w view too small");
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.n_seg, xss, a.seg_len, 2)), "rmsnorm: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.n_seg, yss, a.seg_len, 2)), "rmsnorm: y view too small");
    Qw4RmsNormParams p{a.rows, a.n_seg, a.seg_len, xrs, xss, yrs, yss, wl, a.add_one ? 1u : 0u, a.eps, 0, 0};
    const std::array<BufferView, 3> bufs = {a.x, a.w, a.y};
    // P6k: uint4 (8 x BF16) threadgroup-staged fast path, 0-bit identical to qw4_rmsnorm (same per-thread fma chain
    // and 256-thread tree). 1.44x-1.61x at the HcRead geometry (n_seg = 4, L = 2048, R = 1..16).
    if (opts_.p6k_decode_fuse && a.seg_len >= 1024u && a.seg_len <= 4096u && (a.seg_len % 8u) == 0 &&
        (xss % 8u) == 0 && (xrs % 8u) == 0 && (yss % 8u) == 0 && (yrs % 8u) == 0 && a16(a.x) && a16(a.w) &&
        a16(a.y)) {
        encode(s, pipeline(Kernel::RmsNormV8), a.n_seg, a.rows, 1, 256, bufs, p);
        return Status::Ok();
    }
    encode(s, pipeline(Kernel::RmsNorm), a.n_seg, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_gated(MetalCommandStream& s, const GatedNormArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_gated: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.dim > 0 && (a.dim % 32u) == 0, "rmsnorm_gated: bad shape");
    const uint32_t xs = or_default(a.x_row_stride, a.heads * a.dim);
    const uint32_t zs = or_default(a.z_row_stride, a.heads * a.dim);
    const uint32_t ys = or_default(a.y_row_stride, a.heads * a.dim);
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.heads * a.dim, 2)) && has(a.z, span(a.rows, zs, a.heads * a.dim, 2)) &&
                    has(a.y, span(a.rows, ys, a.heads * a.dim, 2)) && has(a.w, uint64_t(a.dim) * 2u),
                "rmsnorm_gated: view too small");
    Qw4GatedNormParams p{a.rows, a.heads, a.dim, xs, zs, ys, a.eps, 0};
    const std::array<BufferView, 4> bufs = {a.x, a.z, a.w, a.y};
    encode(s, pipeline(Kernel::RmsNormGated), a.heads, a.rows, 1, 32, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::hc_read(MetalCommandStream& s, const HcReadArgs& a) const {
    QW4_REQUIRE(ready_, "hc_read: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0 && a.hc_count <= 8 && a.rank > 0, "hc_read: bad shape");
    if (opts_.m4_hc_fuse && (a.rank % 8u) == 0) {
        return hc_read_fused(s, a);
    }
    const uint32_t W = a.hc_count * a.d_model;
    QW4_REQUIRE(has(a.x_in, uint64_t(a.rows) * a.d_model * 2u), "hc_read: x_in view too small");
    QW4_REQUIRE(has(a.a, uint64_t(a.rows) * a.rank * 2u) && has(a.d, uint64_t(a.rows) * a.rank * 2u) &&
                    has(a.u, uint64_t(a.rows) * W * 2u),
                "hc_read: scratch views too small");
    if (a.has_inj) {
        QW4_REQUIRE(has(a.inj, uint64_t(a.rows) * a.hc_count * 2u) &&
                        has(a.inj_raw, uint64_t(a.rows) * a.hc_count * 2u),
                    "hc_read: inj views too small");
    }

    RmsNormArgs n{};
    n.x = a.x; n.w = a.w_norm; n.y = a.normed; n.rows = a.rows; n.n_seg = a.hc_count; n.seg_len = a.d_model;
    n.w_len = W; n.add_one = true; n.eps = a.eps;
    QW4_TRY(rmsnorm(s, n));
    barrier(s);

    Bf16GemvArgs g{};
    g.x = a.normed; g.w = a.w_down; g.y = a.d; g.rows = a.rows; g.n = a.rank; g.k = W;
    QW4_TRY(bf16_gemv(s, g));
    if (a.has_inj) {
        g.w = a.w_inj; g.y = a.inj_raw; g.n = a.hc_count;
        QW4_TRY(bf16_gemv(s, g));
    }
    barrier(s);

    Qw4HcActParams p{a.rows, a.rank, a.hc_count, a.rank, a.rank, a.hc_count, a.hc_count, a.has_inj ? 1u : 0u};
    const std::array<BufferView, 4> bufs = {a.d, a.a, a.has_inj ? a.inj_raw : BufferView{},
                                            a.has_inj ? a.inj : BufferView{}};
    encode(s, pipeline(Kernel::HcLowrankAct), ceil_div(std::max(a.rank, a.hc_count), 256u), a.rows, 1, 256, bufs, p);
    barrier(s);

    Bf16GemvArgs gu{};
    gu.x = a.a; gu.w = a.w_up; gu.y = a.u; gu.rows = a.rows; gu.n = W; gu.k = a.rank;
    QW4_TRY(bf16_gemv(s, gu));
    barrier(s);

    HcMixArgs mx{};
    mx.normed = a.normed; mx.u = a.u; mx.x_in = a.x_in; mx.rows = a.rows; mx.d_model = a.d_model;
    mx.hc_count = a.hc_count; mx.n_row_stride = W; mx.u_row_stride = W; mx.out_stride = a.d_model;
    mx.tap = a.tap; mx.tap_stride = a.tap_stride;
    return hc_mix(s, mx);
}

// M4 fused HcRead (contract §3.2, bit-identical to the 5-dispatch M3 sequence above):
//   rmsnorm(X -> N) | barrier | a = GEMV(W_dn . N, hc_act = 1), inj = GEMV(W_inj . N, hc_act = 2) | barrier |
//   x_in = hc_up_mix(a, W_up, N)  (u never written; d / inj_raw / u scratch untouched)
Status Qwen4Kernels::hc_read_fused(MetalCommandStream& s, const HcReadArgs& a) const {
    const uint32_t W = a.hc_count * a.d_model;
    QW4_REQUIRE(has(a.x_in, uint64_t(a.rows) * a.d_model * 2u), "hc_read: x_in view too small");
    QW4_REQUIRE(has(a.a, uint64_t(a.rows) * a.rank * 2u), "hc_read: scratch views too small");
    if (a.has_inj) {
        QW4_REQUIRE(has(a.inj, uint64_t(a.rows) * a.hc_count * 2u), "hc_read: inj views too small");
    }

    RmsNormArgs n{};
    n.x = a.x; n.w = a.w_norm; n.y = a.normed; n.rows = a.rows; n.n_seg = a.hc_count; n.seg_len = a.d_model;
    n.w_len = W; n.add_one = true; n.eps = a.eps;
    QW4_TRY(rmsnorm(s, n));
    barrier(s);

    // P6o: exact-R, load-unrolled W_dn (+ W_inj) in ONE launch for R = 1..8 (R = 1 replaces the two bf16_gemv launches,
    // R = 2..8 the p6m row-tiled kernels that re-stream W_dn per row tile; without inject (final mixer) n_inj = 0 and
    // it replaces the plain W_dn bf16_gemv). 0-bit identical (same per-output chain and hc_act epilogue).
    if (hc_read_uses_p6o(a)) {
        const uint32_t n_inj = a.has_inj ? a.hc_count : 0u;
        struct P6oDownInjParams {
            uint32_t rows, k, n_dn, n_inj, x_stride, a_stride, inj_stride, hc_count;
        } dp{a.rows, W, a.rank, n_inj, W, a.rank, a.hc_count, a.hc_count};
        static_assert(sizeof(P6oDownInjParams) == 32, "P6oDownInjParams must match Qw4HcDownInjParams (qw4_norm_hc.metal)");
        // Without inject buffers 2 / 4 are never read / written (n_inj = 0): bind W_dn / a as placeholders.
        const std::array<BufferView, 5> db = {a.normed, a.w_down, a.has_inj ? a.w_inj : a.w_down, a.a,
                                              a.has_inj ? a.inj : a.a};
        encode(s, p6o_hc_dn_[a.rows - 1u], ceil_div(a.rank + n_inj, kP6oHcDnSg), 1, 1, 32u * kP6oHcDnSg, db, dp);
        barrier(s);
        HcUpMixArgs m{};
        m.a = a.a; m.w_up = a.w_up; m.normed = a.normed; m.x_in = a.x_in; m.rows = a.rows; m.d_model = a.d_model;
        m.hc_count = a.hc_count; m.rank = a.rank; m.tap = a.tap; m.tap_stride = a.tap_stride;
        return hc_up_mix(s, m);
    }

    if (opts_.p6m_hc_opt && a.has_inj && a.rows >= 2u && a.rows <= 8u && (W % 8u) == 0 &&
        a.rank + a.hc_count <= 4096u && a16(a.normed) && a16(a.w_down) && a16(a.w_inj) &&
        has(a.normed, uint64_t(a.rows) * W * 2u) && has(a.w_down, uint64_t(a.rank) * W * 2u) &&
        has(a.w_inj, uint64_t(a.hc_count) * W * 2u)) {
        struct P6mDownInjParams {
            uint32_t rows, k, n_dn, n_inj, x_stride, a_stride, inj_stride, hc_count;
        } dp{a.rows, W, a.rank, a.hc_count, W, a.rank, a.hc_count, a.hc_count};
        const std::array<BufferView, 5> db = {a.normed, a.w_down, a.w_inj, a.a, a.inj};
        Kernel dk = Kernel::HcDownInjGemvP6mR1S4;
        uint32_t rt = 1u, sg = 4u;
        if (a.rows == 2u) {
            dk = Kernel::HcDownInjGemvP6mR1S1; rt = 1u; sg = 1u;
        } else if (a.rows >= 5u) {
            dk = Kernel::HcDownInjGemvP6mR2S4; rt = 2u; sg = 4u;
        }
        encode(s, pipeline(dk), ceil_div(a.rank + a.hc_count, sg), ceil_div(a.rows, rt), 1, sg * 32u, db, dp);
        barrier(s);
        HcUpMixArgs m{};
        m.a = a.a; m.w_up = a.w_up; m.normed = a.normed; m.x_in = a.x_in; m.rows = a.rows; m.d_model = a.d_model;
        m.hc_count = a.hc_count; m.rank = a.rank; m.tap = a.tap; m.tap_stride = a.tap_stride;
        return hc_up_mix(s, m);
    }

    // P6k: W_dn (rank rows, hc_act 1) + W_inj (hc_count rows, hc_act 2) in ONE launch, 0-bit identical to the two
    // GEMVs below. Routed only where the paired ABBA beat the 2-launch baseline >= 1.03x (R = 2: 1.391x, R = 8:
    // 1.040x); R = 1 / 3..7 measured 0.984x..1.030x (kept 2 launches).
    if (opts_.p6k_decode_fuse && a.has_inj && (a.rows == 2u || a.rows == 8u) && (W % 8u) == 0 &&
        a.rank + a.hc_count <= 4096u && a16(a.normed) && a16(a.w_down) && a16(a.w_inj) &&
        has(a.normed, uint64_t(a.rows) * W * 2u) && has(a.w_down, uint64_t(a.rank) * W * 2u) &&
        has(a.w_inj, uint64_t(a.hc_count) * W * 2u)) {
        struct P6kDownInjParams {
            uint32_t rows, k, n_dn, n_inj, x_stride, a_stride, inj_stride, hc_count;
        } dp{a.rows, W, a.rank, a.hc_count, W, a.rank, a.hc_count, a.hc_count};
        static_assert(sizeof(P6kDownInjParams) == 32, "P6kDownInjParams must match Qw4HcDownInjParams (qw4_norm_hc.metal)");
        const std::array<BufferView, 5> db = {a.normed, a.w_down, a.w_inj, a.a, a.inj};
        const bool r8 = a.rows > 4u;
        const uint32_t tiles = r8 ? 1u : ceil_div(a.rows, 4u);
        encode(s, pipeline(r8 ? Kernel::HcDownInjGemvR8 : Kernel::HcDownInjGemvR4), ceil_div(a.rank + a.hc_count, 4u),
               tiles, 1, 128, db, dp);
        barrier(s);
        HcUpMixArgs m{};
        m.a = a.a; m.w_up = a.w_up; m.normed = a.normed; m.x_in = a.x_in; m.rows = a.rows; m.d_model = a.d_model;
        m.hc_count = a.hc_count; m.rank = a.rank; m.tap = a.tap; m.tap_stride = a.tap_stride;
        return hc_up_mix(s, m);
    }

    Bf16GemvArgs g{};
    g.x = a.normed; g.w = a.w_down; g.y = a.a; g.rows = a.rows; g.n = a.rank; g.k = W;
    g.hc_count = a.hc_count; g.hc_act = 1u;
    QW4_TRY(bf16_gemv(s, g));
    if (a.has_inj) {
        g.w = a.w_inj; g.y = a.inj; g.n = a.hc_count; g.hc_act = 2u;
        QW4_TRY(bf16_gemv(s, g));
    }
    barrier(s);

    HcUpMixArgs m{};
    m.a = a.a; m.w_up = a.w_up; m.normed = a.normed; m.x_in = a.x_in; m.rows = a.rows; m.d_model = a.d_model;
    m.hc_count = a.hc_count; m.rank = a.rank; m.tap = a.tap; m.tap_stride = a.tap_stride;
    return hc_up_mix(s, m);
}

Status Qwen4Kernels::hc_up_mix(MetalCommandStream& s, const HcUpMixArgs& a) const {
    QW4_REQUIRE(ready_, "hc_up_mix: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0 && a.hc_count <= 8, "hc_up_mix: bad shape");
    QW4_REQUIRE(a.rank > 0 && (a.rank % 8u) == 0, "hc_up_mix: rank must be a positive multiple of 8");
    const uint32_t W = a.hc_count * a.d_model;
    const uint32_t as = or_default(a.a_stride, a.rank);
    const uint32_t ns = or_default(a.n_row_stride, W);
    const uint32_t os = or_default(a.out_stride, a.d_model);
    QW4_REQUIRE(as >= a.rank && ns >= W && os >= a.d_model, "hc_up_mix: stride smaller than row");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.rank, 2)), "hc_up_mix: a view too small");
    QW4_REQUIRE(has(a.w_up, uint64_t(W) * a.rank * 2u), "hc_up_mix: w_up view too small");
    QW4_REQUIRE(has(a.normed, span(a.rows, ns, W, 2)), "hc_up_mix: normed view too small");
    QW4_REQUIRE(has(a.x_in, span(a.rows, os, a.d_model, 2)), "hc_up_mix: x_in view too small");
    const bool tap = a.tap.valid();
    if (tap) {
        QW4_REQUIRE(a.tap_stride >= a.d_model && has(a.tap, span(a.rows, a.tap_stride, a.d_model, 2)),
                    "hc_up_mix: tap view too small");
    }
    const bool aligned = (as % 8u) == 0 && a16(a.a) && a16(a.w_up);
    // P6o: exact-R butterfly-epilogue tail (rows 1..8, hc_count 4, rank 256), one 64-thread threadgroup per 2 columns.
    if (hc_up_mix_uses_p6o(a)) {
        Qw4HcUpMixParams p{a.rows, a.d_model, a.hc_count, a.rank, as, ns, os, tap ? a.tap_stride : 0u};
        const uint32_t gx = ceil_div(a.d_model, kP6oHcUpSg);
        const BufferView av = a.a.slice(0, span(a.rows, as, a.rank, 2));
        const BufferView nv = a.normed.slice(0, span(a.rows, ns, W, 2));
        const BufferView xv = a.x_in.slice(0, span(a.rows, os, a.d_model, 2));
        if (tap) {
            const std::array<BufferView, 5> bufs = {av, a.w_up, nv, xv, a.tap.slice(0, span(a.rows, a.tap_stride, a.d_model, 2))};
            encode(s, p6o_hc_up_tap_[a.rows - 1u], gx, 1, 1, 32u * kP6oHcUpSg, bufs, p);
        } else {
            const std::array<BufferView, 4> bufs = {av, a.w_up, nv, xv};
            encode(s, p6o_hc_up_[a.rows - 1u], gx, 1, 1, 32u * kP6oHcUpSg, bufs, p);
        }
        return Status::Ok();
    }
    for (uint32_t r0 = 0; r0 < a.rows; r0 += QW4_MAX_BATCH) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_BATCH, a.rows - r0);
        const bool use_p6m_r8 = opts_.p6m_hc_opt && aligned && rr >= 5u && rr <= 8u && a.rank <= 256u;
        Kernel kk = tap ? Kernel::HcUpMixUaTap : Kernel::HcUpMixUa;
        if (use_p6m_r8) {
            kk = tap ? Kernel::HcUpMixP6mR8Tap : Kernel::HcUpMixP6mR8;
        } else if (aligned) {
            if (tap) {
                kk = rr == 1 ? Kernel::HcUpMixR1Tap : rr <= 4 ? Kernel::HcUpMixR4Tap
                                                    : rr <= 8 ? Kernel::HcUpMixR8Tap : Kernel::HcUpMixR16Tap;
            } else {
                kk = rr == 1 ? Kernel::HcUpMixR1 : rr <= 4 ? Kernel::HcUpMixR4 : rr <= 8 ? Kernel::HcUpMixR8
                                                                                     : Kernel::HcUpMixR16;
            }
        }
        const uint32_t gx = ceil_div(a.d_model, 8u);
        const uint32_t tg = 256u;
        Qw4HcUpMixParams p{rr, a.d_model, a.hc_count, a.rank, as, ns, os, tap ? a.tap_stride : 0u};
        const BufferView av = a.a.slice(uint64_t(r0) * as * 2u, span(rr, as, a.rank, 2));
        const BufferView nv = a.normed.slice(uint64_t(r0) * ns * 2u, span(rr, ns, W, 2));
        const BufferView xv = a.x_in.slice(uint64_t(r0) * os * 2u, span(rr, os, a.d_model, 2));
        if (tap) {
            const std::array<BufferView, 5> bufs = {
                av, a.w_up, nv, xv, a.tap.slice(uint64_t(r0) * a.tap_stride * 2u, span(rr, a.tap_stride, a.d_model, 2))};
            encode(s, pipeline(kk), gx, 1, 1, tg, bufs, p);
        } else {
            const std::array<BufferView, 4> bufs = {av, a.w_up, nv, xv};
            encode(s, pipeline(kk), gx, 1, 1, tg, bufs, p);
        }
    }
    return Status::Ok();
}

Status Qwen4Kernels::hc_lowrank_act(MetalCommandStream& s, const HcLowrankActArgs& a) const {
    QW4_REQUIRE(ready_, "hc_lowrank_act: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.rank > 0 && a.hc_count > 0 && a.hc_count <= 8, "hc_lowrank_act: bad shape");
    const uint32_t ds = or_default(a.d_stride, a.rank), as = or_default(a.a_stride, a.rank);
    const uint32_t is = or_default(a.inj_in_stride, a.hc_count), os = or_default(a.inj_out_stride, a.hc_count);
    QW4_REQUIRE(has(a.d, span(a.rows, ds, a.rank, 2)) && has(a.a, span(a.rows, as, a.rank, 2)),
                "hc_lowrank_act: d / a view too small");
    if (a.has_inj) {
        QW4_REQUIRE(has(a.inj_raw, span(a.rows, is, a.hc_count, 2)) && has(a.inj, span(a.rows, os, a.hc_count, 2)),
                    "hc_lowrank_act: inj views too small");
    }
    Qw4HcActParams p{a.rows, a.rank, a.hc_count, ds, as, is, os, a.has_inj ? 1u : 0u};
    const std::array<BufferView, 4> bufs = {a.d, a.a, a.has_inj ? a.inj_raw : BufferView{},
                                            a.has_inj ? a.inj : BufferView{}};
    encode(s, pipeline(Kernel::HcLowrankAct), ceil_div(std::max(a.rank, a.hc_count), 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::hc_mix(MetalCommandStream& s, const HcMixArgs& a) const {
    QW4_REQUIRE(ready_, "hc_mix: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0, "hc_mix: bad shape");
    const uint32_t W = a.hc_count * a.d_model;
    const uint32_t ns = or_default(a.n_row_stride, W), us = or_default(a.u_row_stride, W);
    const uint32_t os = or_default(a.out_stride, a.d_model);
    QW4_REQUIRE(has(a.normed, span(a.rows, ns, W, 2)) && has(a.u, span(a.rows, us, W, 2)) &&
                    has(a.x_in, span(a.rows, os, a.d_model, 2)),
                "hc_mix: view too small");
    if (a.tap.valid()) {
        QW4_REQUIRE(a.tap_stride >= a.d_model && has(a.tap, span(a.rows, a.tap_stride, a.d_model, 2)),
                    "hc_mix: tap view too small");
        Qw4HcMixParams p{a.rows, a.d_model, a.hc_count, ns, us, os, a.tap_stride, 0};
        const std::array<BufferView, 4> bufs = {a.normed, a.u, a.x_in, a.tap};
        encode(s, pipeline(Kernel::HcMixTap), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
        return Status::Ok();
    }
    Qw4HcMixParams p{a.rows, a.d_model, a.hc_count, ns, us, os, 0, 0};
    const std::array<BufferView, 3> bufs = {a.normed, a.u, a.x_in};
    encode(s, pipeline(Kernel::HcMix), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::hc_mix_wht128(MetalCommandStream& s, const HcMixWhtArgs& a) const {
    QW4_REQUIRE(ready_, "hc_mix_wht128: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && (a.d_model % 128u) == 0 && a.hc_count > 0 && a.sign_mode <= 2u,
                "hc_mix_wht128: bad shape or sign_mode");
    const uint64_t w_elems = uint64_t(a.hc_count) * a.d_model;
    const uint64_t xt_bytes = uint64_t(a.rows) * a.d_model * (a.out_bf16 ? 2u : 4u);
    QW4_REQUIRE(has(a.normed, uint64_t(a.rows) * w_elems * 2u) && has(a.u, uint64_t(a.rows) * w_elems * 2u) &&
                    has(a.x_in, uint64_t(a.rows) * a.d_model * 2u) && has(a.xt, xt_bytes),
                "hc_mix_wht128: view too small");
    QW4_REQUIRE((a.normed.gpu_addr & 7u) == 0 && (a.u.gpu_addr & 7u) == 0 && (a.x_in.gpu_addr & 7u) == 0 &&
                    (a.out_bf16 ? (a.xt.gpu_addr & 7u) == 0 : a16(a.xt)),
                "hc_mix_wht128: misaligned views");
    QW4_REQUIRE(!overlaps(a.x_in, a.xt), "hc_mix_wht128: x_in and xt must not alias");
    if (a.sign_mode == 1u) {
        QW4_REQUIRE(has(a.sign_bits, uint64_t(a.d_model / 32u) * 4u) && (a.sign_bits.gpu_addr & 3u) == 0,
                    "hc_mix_wht128: sign_mode 1 needs aligned sign_bits");
    }
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.normed;
    if (a.tap.valid()) {
        const uint32_t ts = or_default(a.tap_stride, a.d_model);
        QW4_REQUIRE(ts >= a.d_model && (ts % 4u) == 0 && (a.tap.gpu_addr & 7u) == 0 &&
                        has(a.tap, span(a.rows, ts, a.d_model, 2)),
                    "hc_mix_wht128: bad tap view / stride");
        Qw4HcMixWhtParams p{a.rows,
                            a.d_model,
                            a.hc_count,
                            a.sign_mode,
                            static_cast<uint32_t>(a.seed & 0xFFFFFFFFull),
                            static_cast<uint32_t>(a.seed >> 32),
                            a.out_bf16 ? 1u : 0u,
                            ts};
        const std::array<BufferView, 6> bufs = {a.normed, a.u, sb, a.x_in, a.tap, a.xt};
        encode(s, pipeline(Kernel::HcMixTapWht128), a.d_model / 128u, a.rows, 1u, 32u, bufs, p);
        return Status::Ok();
    }
    Qw4HcMixWhtParams p{a.rows,
                        a.d_model,
                        a.hc_count,
                        a.sign_mode,
                        static_cast<uint32_t>(a.seed & 0xFFFFFFFFull),
                        static_cast<uint32_t>(a.seed >> 32),
                        a.out_bf16 ? 1u : 0u,
                        0u};
    const std::array<BufferView, 5> bufs = {a.normed, a.u, sb, a.x_in, a.xt};
    encode(s, pipeline(Kernel::HcMixWht128), a.d_model / 128u, a.rows, 1u, 32u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::hc_write(MetalCommandStream& s, const HcWriteArgs& a) const {
    QW4_REQUIRE(ready_, "hc_write: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    const uint32_t ys = or_default(a.y_stride, a.d_model);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.hc_count > 0, "hc_write: bad shape");
    QW4_REQUIRE(has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)) && has(a.y, span(a.rows, ys, a.d_model, 2)) &&
                    has(a.inj, span(a.rows, is, a.hc_count, 2)),
                "hc_write: view too small");
    Qw4HcWriteParams p{a.rows, a.d_model, a.hc_count, xs, ys, is, 0, 0};
    const std::array<BufferView, 3> bufs = {a.x, a.y, a.inj};
    encode(s, pipeline(Kernel::HcWrite), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::embed_hc_init(MetalCommandStream& s, const EmbedArgs& a) const {
    QW4_REQUIRE(ready_, "embed_hc_init: kernels not initialised");
    const uint32_t xs = or_default(a.x_row_stride, a.hc_count * a.d_model);
    QW4_REQUIRE(a.rows > 0 && a.d_model > 0 && a.vocab > 0, "embed_hc_init: bad shape");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.embed, uint64_t(a.vocab) * a.d_model * 2u) &&
                    has(a.x, span(a.rows, xs, a.hc_count * a.d_model, 2)),
                "embed_hc_init: view too small");
    Qw4EmbedParams p{a.rows, a.d_model, a.hc_count, a.vocab, xs, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.ids, a.embed, a.x};
    encode(s, pipeline(Kernel::EmbedHcInit), ceil_div(a.d_model, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::rope64(MetalCommandStream& s, const RopeArgs& a) const {
    QW4_REQUIRE(ready_, "rope64: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.head_dim >= QW4_ROT_DIM, "rope64: bad shape");
    const uint32_t xhs = or_default(a.x_head_stride, a.head_dim);
    const uint32_t yhs = or_default(a.y_head_stride, a.head_dim);
    const uint32_t xrs = or_default(a.x_row_stride, a.heads * xhs);
    const uint32_t yrs = or_default(a.y_row_stride, a.heads * yhs);
    const uint32_t ps = or_default(a.pos_stride, a.rows);
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.heads, xhs, a.head_dim, 2)), "rope64: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.heads, yhs, a.head_dim, 2)), "rope64: y view too small");
    QW4_REQUIRE(has(a.positions, uint64_t(2u * ps + a.rows) * 4u), "rope64: positions view too small");
    QW4_REQUIRE(has(a.inv_freq, QW4_ROT_PAIRS * 4u), "rope64: inv_freq view too small");
    Qw4RopeParams p{a.rows, a.heads, a.head_dim, xrs, xhs, yrs, yhs, ps, a.sec_h, a.sec_w, 0, 0};
    const std::array<BufferView, 4> bufs = {a.x, a.positions, a.inv_freq, a.y};
    encode(s, pipeline(Kernel::Rope64), a.heads, a.rows, 1, 64, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// Gated DeltaNet
// =========================================================================================================
Status Qwen4Kernels::gdn_conv(MetalCommandStream& s, const GdnConvArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "gdn_conv: empty shape");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, C, 2)) && has(a.y, span(a.rows, ys, C, 2)), "gdn_conv: x/y too small");
    QW4_REQUIRE(has(a.state_in, uint64_t(3) * C * 2u) && has(a.state_out, uint64_t(3) * C * 2u) &&
                    has(a.w, uint64_t(C) * 8u),
                "gdn_conv: state / weight view too small");
    QW4_REQUIRE(!overlaps(a.state_in, a.state_out), "gdn_conv: state_out must not alias state_in");
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_conv: tape requires rows <= 8");
        QW4_REQUIRE(a.tape_row_bytes >= a.tape_mixed_off + C * 2u, "gdn_conv: tape row too small");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * a.tape_row_bytes), "gdn_conv: tape too small");
    }
    Qw4GdnConvParams p{a.rows, C, xs, ys, a.write_tape ? 1u : 0u, a.tape_row_bytes, a.tape_mixed_off, 0};
    const std::array<BufferView, 6> bufs = {a.mixed, a.state_in, a.w, a.y, a.state_out,
                                            (a.write_tape && a.rows > 1) ? a.tape : BufferView{}};
    encode(s, pipeline(Kernel::GdnConv), ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ring_commit(MetalCommandStream& s, const RingCommitArgs& a) const {
    QW4_REQUIRE(ready_, "ring_commit: kernels not initialised");
    QW4_REQUIRE(a.lags > 0 && a.channels > 0 && a.accepted > 0, "ring_commit: bad shape");
    QW4_REQUIRE(has(a.old_state, uint64_t(a.lags) * a.channels * 2u) &&
                    has(a.new_state, uint64_t(a.lags) * a.channels * 2u),
                "ring_commit: state view too small");
    QW4_REQUIRE(!overlaps(a.old_state, a.new_state), "ring_commit: new_state must not alias old_state");
    QW4_REQUIRE(has(a.rows, uint64_t(a.accepted - 1) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u),
                "ring_commit: rows view too small");
    Qw4RingCommitParams p{a.lags, a.channels, a.accepted, a.src_row_bytes, a.src_off_bytes, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.old_state, a.rows, a.new_state};
    encode(s, pipeline(Kernel::RingCommit), ceil_div(a.channels, 256u), a.lags, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_gates(MetalCommandStream& s, const GdnGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_gates: kernels not initialised");
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(a.rows > 0 && a.hv > 0, "gdn_gates: empty shape");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u) &&
                    has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_gates: view too small");
    Qw4GdnGatesParams p{a.rows, a.hv, as, bs};
    const std::array<BufferView, 6> bufs = {a.a, a.b, a.a_log, a.dt_bias, a.beta, a.g};
    s.dispatch_threadgroups(pipeline(Kernel::GdnGates), ceil_div(a.hv, 32u), a.rows, 1, 32, 1, 1, bufs.data(), 6, &p,
                            sizeof(p), 0);
    return Status::Ok();
}

namespace {

Status check_gdn_heads(uint32_t hv, uint32_t hk) {
    QW4_REQUIRE(hv > 0 && hk > 0 && hv >= hk && (hv % hk) == 0, "gdn: hv must be a positive multiple of hk");
    return Status::Ok();
}

} // namespace

namespace {
struct Qw4GdnRecurrentGatesParams {
    uint32_t rows, hv, hk, qkv_stride, write_out, write_tape, tape_row_bytes;
    uint32_t a_stride, b_stride, a_row_step, b_row_step, pad0;
};
static_assert(sizeof(Qw4GdnRecurrentGatesParams) == 48, "Qw4GdnRecurrentGatesParams layout");

struct Qw4AttnWhtParams {
    Qw4AttnParams base;
    uint32_t      rot_stride, sign_mode, seed_lo, seed_hi;
};
static_assert(sizeof(Qw4AttnWhtParams) == sizeof(Qw4AttnParams) + 16, "Qw4AttnWhtParams layout");

struct Qw4AttnSplitWhtParams {
    Qw4AttnSplitParams base;
    uint32_t           rot_stride, sign_mode, seed_lo, seed_hi;
};
static_assert(sizeof(Qw4AttnSplitWhtParams) == sizeof(Qw4AttnSplitParams) + 16, "Qw4AttnSplitWhtParams layout");
} // namespace

Status Qwen4Kernels::gdn_recurrent(MetalCommandStream& s, const GdnRecurrentArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0, "gdn_recurrent: rows must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.rows, qs, width, 2)), "gdn_recurrent: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_recurrent: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_recurrent: state views too small");
    if (a.write_out) {
        QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_recurrent: out view too small");
    }
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_recurrent: tape requires rows <= 8");
        QW4_REQUIRE(trb >= gdn_tape_mixed_off(a.hk, a.hv), "gdn_recurrent: tape row too small");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * trb), "gdn_recurrent: tape view too small");
    }
    Qw4GdnParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u, (a.write_tape && a.rows > 1) ? 1u : 0u, trb, 0};
    const std::array<BufferView, 7> bufs = {a.qkv, a.beta, a.g, a.state_in, a.state_out,
                                            a.write_out ? a.out : BufferView{},
                                            p.write_tape ? a.tape : BufferView{}};
    encode(s, pipeline(Kernel::GdnRecurrent), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_recurrent_gates(MetalCommandStream& s, const GdnRecurrentGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent_gates: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0, "gdn_recurrent_gates: rows must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(has(a.qkv, span(a.rows, qs, width, 2)), "gdn_recurrent_gates: qkv view too small");
    QW4_REQUIRE(as >= a.hv && bs >= a.hv && has(a.a, span(a.rows, as, a.hv, 2)) &&
                    has(a.b, span(a.rows, bs, a.hv, 2)) && has(a.a_log, uint64_t(a.hv) * 2u) &&
                    has(a.dt_bias, uint64_t(a.hv) * 2u),
                "gdn_recurrent_gates: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_recurrent_gates: state views too small");
    if (a.write_out) {
        QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_recurrent_gates: out view too small");
    }
    if (a.write_tape) {
        QW4_REQUIRE(a.rows <= QW4_MAX_ROWS, "gdn_recurrent_gates: tape requires rows <= 8");
        QW4_REQUIRE(trb >= gdn_tape_mixed_off(a.hk, a.hv), "gdn_recurrent_gates: tape row too small");
        QW4_REQUIRE(a.rows < 2 || has(a.tape, uint64_t(a.rows - 1) * trb), "gdn_recurrent_gates: tape view too small");
    }
    Qw4GdnRecurrentGatesParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u,
                                 (a.write_tape && a.rows > 1) ? 1u : 0u, trb, as, bs, 0u, 0u, 0u};
    const BufferView outv = a.write_out ? a.out : a.qkv;
    const BufferView tv = p.write_tape ? a.tape : a.qkv;
    const std::array<BufferView, 9> bufs = {a.qkv, a.a, a.b, a.a_log, a.dt_bias, a.state_in, a.state_out, outv, tv};
    encode(s, pipeline(Kernel::GdnRecurrentGates), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_replay(MetalCommandStream& s, const GdnReplayArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_replay: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.accepted > 0, "gdn_replay: accepted must be > 0");
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.tape, uint64_t(a.accepted) * trb), "gdn_replay: tape view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_replay: state views too small");
    Qw4GdnParams p{a.accepted, a.hv, a.hk, 0, 0, 0, trb, 0};
    const std::array<BufferView, 3> bufs = {a.tape, a.state_in, a.state_out};
    encode(s, pipeline(Kernel::GdnReplay), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_chunk(MetalCommandStream& s, const GdnChunkArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_chunk: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.tokens > 0, "gdn_chunk: tokens must be > 0");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t nch = ceil_div(a.tokens, QW4_GDN_CHUNK);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2)), "gdn_chunk: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                "gdn_chunk: gate views too small");
    QW4_REQUIRE(has(a.work, gdn_chunk_work_bytes(a.tokens, a.hv)), "gdn_chunk: work view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_chunk: state views too small");
    QW4_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u), "gdn_chunk: out view too small");
    Qw4GdnChunkParams p{a.tokens, nch, a.hv, a.hk, qs, 0, 0, 0};
    const std::array<BufferView, 4> pb = {a.qkv, a.beta, a.g, a.work};
    encode(s, pipeline(Kernel::GdnChunkPrep), nch, a.hv, 1, 128, pb, p);
    barrier(s);
    const std::array<BufferView, 4> sb = {a.work, a.state_in, a.state_out, a.out};
    encode(s, pipeline(Kernel::GdnChunkScan), 4, a.hv, 1, 128, sb, p);
    return Status::Ok();
}

// =========================================================================================================
// QSA + attention
// =========================================================================================================
Status Qwen4Kernels::qsa_compress(MetalCommandStream& s, const QsaCompressArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_compress: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "qsa_compress: rows must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    const uint32_t lpos0 = a.pos0 + a.pos_offset;
    const uint32_t g_lo = lpos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (lpos0 + a.rows) / QW4_QSA_RATIO;
    if (g_hi <= g_lo) {
        return Status::Ok(); // no group completes in this step
    }
    QW4_REQUIRE(has(a.k_rows, span(a.rows, ks, QW4_QSA_DIM, 2)), "qsa_compress: k_rows view too small");
    QW4_REQUIRE(has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) && has(a.w_norm, QW4_QSA_DIM * 2u) &&
                    has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "qsa_compress: tail / weight view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(g_hi) * QW4_QSA_DIM * 2u), "qsa_compress: pool view too small");
    Qw4QsaCompressParams p{a.pos0, a.rows, g_lo, ks, a.eps, a.pos_offset, 0, 0};
    const std::array<BufferView, 5> bufs = {a.k_rows, a.tail, a.w_norm, a.inv_freq, a.pool};
    encode(s, pipeline(Kernel::QsaCompress), g_hi - g_lo, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::mtp_qsa_compress(MetalCommandStream& s, const QsaCompressArgs& a, uint32_t rope_offset) const {
    QW4_REQUIRE(ready_, "mtp_qsa_compress: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.pos_offset == 0, "mtp_qsa_compress: rows must be > 0 and pos_offset 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    const uint32_t g_lo = a.pos0 / QW4_QSA_RATIO;
    const uint32_t g_hi = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    if (g_hi <= g_lo) {
        return Status::Ok(); // no group completes in this step
    }
    QW4_REQUIRE(has(a.k_rows, span(a.rows, ks, QW4_QSA_DIM, 2)), "mtp_qsa_compress: k_rows view too small");
    QW4_REQUIRE(has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) && has(a.w_norm, QW4_QSA_DIM * 2u) &&
                    has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "mtp_qsa_compress: tail / weight view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(g_hi) * QW4_QSA_DIM * 2u), "mtp_qsa_compress: pool view too small");
    Qw4MtpQsaCompressParams p{a.pos0, a.rows, g_lo, ks, a.eps, rope_offset, 0, 0};
    const std::array<BufferView, 5> bufs = {a.k_rows, a.tail, a.w_norm, a.inv_freq, a.pool};
    encode(s, pipeline(Kernel::MtpQsaCompress), g_hi - g_lo, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_tail_commit(MetalCommandStream& s, const QsaTailCommitArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_tail_commit: kernels not initialised");
    QW4_REQUIRE(a.accepted > 0, "qsa_tail_commit: accepted must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(has(a.k_rows, span(a.accepted, ks, QW4_QSA_DIM, 2)) &&
                    has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u),
                "qsa_tail_commit: view too small");
    Qw4QsaTailParams p{a.pos0, a.accepted, ks, a.pos_offset};
    const std::array<BufferView, 2> bufs = {a.k_rows, a.tail};
    encode(s, pipeline(Kernel::QsaTailCommit), 1, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_score(MetalCommandStream& s, const QsaScoreArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_score: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n_heads > 0, "qsa_score: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO; // cg of the last row
    if (ng == 0) {
        return Status::Ok();
    }
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * a.q_head_stride);
    const uint32_t ss = or_default(a.score_stride, ng);
    QW4_REQUIRE(ss >= ng, "qsa_score: score_stride smaller than cg");
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2)),
                "qsa_score: q view too small");
    QW4_REQUIRE(has(a.pool, uint64_t(ng) * QW4_QSA_DIM * 2u), "qsa_score: pool view too small");
    QW4_REQUIRE(has(a.scores, span(a.rows, ss, ng, 4)), "qsa_score: scores view too small");
    Qw4QsaScoreParams p{a.rows, a.pos0, a.n_heads, qrs, a.q_head_stride, ss, ng, 0};
    const std::array<BufferView, 3> bufs = {a.q, a.pool, a.scores};
    if (opts_.p6p_attn_decode && opts_.parallel_qsa && p6p_attn_ok_ && a.rows <= QW4_MAX_ROWS && a.n_heads <= 4u &&
        a16(a.pool) && a16(a.q) && (qrs % 8u) == 0 && (a.q_head_stride % 8u) == 0) {
        encode(s, p6p_qsa_score_[a.rows - 1u], ceil_div(ng, 32u), 1, 1, 128, bufs, p);
        return Status::Ok();
    }
    if (opts_.parallel_qsa && a.rows <= QW4_MAX_ROWS && a.n_heads <= 4 && a16(a.pool)) {
        encode(s, pipeline(Kernel::QsaScoreRf), ceil_div(ng, 64u), 1, 1, 256, bufs, p);
        return Status::Ok();
    }
    encode(s, pipeline(Kernel::QsaScore), ceil_div(ng, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

// Parallel QSA selection (qw4_qsa_select_chunk [+ qw4_qsa_select_merge]) for `rows` rows starting at pos0.
//   nch == 1 (cg <= 4096 groups, <= 16K tokens): the chunk kernel writes the final selection directly, one
//     threadgroup per row => ONE dispatch for any row count (rows up to 64 in verify / batched prefill tails).
//   nch > 1: the candidate ring holds QW4_MAX_ROWS rows x kQsaMaxChunks chunks, so rows are processed in slices of
//     <= 8 (chunk | barrier | merge per slice, one ring slot, barrier between slices). Per-row selection depends
//     only on (t = pos0 + r, the row's scores), so slicing is bit-identical.
Status Qwen4Kernels::qsa_select_rows(MetalCommandStream& s, const BufferView& scores, const BufferView& sel,
                                     const BufferView& sel_count, uint32_t rows, uint32_t pos0, uint32_t budget,
                                     uint32_t ss, uint32_t sls, uint32_t nch) const {
    if (nch == 1) {
        Qw4QsaSelectParams q{rows, pos0, budget, ss, sls, kQsaChunkGroups, 1u, 1u};
        const std::array<BufferView, 6> bufs = {scores, BufferView{}, BufferView{}, BufferView{}, sel, sel_count};
        encode(s, pipeline(Kernel::QsaSelectChunk), 1, rows, 1, 1024, bufs, q);
        return Status::Ok();
    }
    const MetalBuffer& cb = qsa_cand_[qsa_ring_];
    qsa_ring_ ^= 1u;
    const BufferView ck = cb.view(0, kQsaCandKeyBytes);
    const BufferView cg = cb.view(kQsaCandKeyBytes, kQsaCandKeyBytes);
    const BufferView cc = cb.view(2u * kQsaCandKeyBytes, uint64_t(QW4_MAX_ROWS) * kQsaMaxChunks * 4u);
    for (uint32_t r0 = 0; r0 < rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = std::min<uint32_t>(QW4_MAX_ROWS, rows - r0);
        if (r0 != 0) {
            barrier(s); // the previous slice's merge has consumed the candidate ring
        }
        Qw4QsaSelectParams q{rr, pos0 + r0, budget, ss, sls, kQsaChunkGroups, nch, 0u};
        const BufferView sc = scores.valid() ? from(scores, uint64_t(r0) * ss * 4u) : BufferView{};
        const BufferView sl = from(sel, uint64_t(r0) * sls * 4u);
        const BufferView sn = from(sel_count, uint64_t(r0) * 4u);
        const std::array<BufferView, 6> cbufs = {sc, ck, cg, cc, sl, sn};
        encode(s, pipeline(Kernel::QsaSelectChunk), nch, rr, 1, 1024, cbufs, q);
        barrier(s);
        const std::array<BufferView, 5> mbufs = {ck, cg, cc, sl, sn};
        encode(s, pipeline(Kernel::QsaSelectMerge), rr, 1, 1, 1024, mbufs, q);
    }
    return Status::Ok();
}

Status Qwen4Kernels::qsa_topk(MetalCommandStream& s, const QsaTopkArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_topk: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.budget_groups > 0, "qsa_topk: bad shape");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    const uint32_t ss = or_default(a.score_stride, std::max(ng, 1u));
    const uint32_t sls = or_default(a.sel_stride, a.budget_groups);
    QW4_REQUIRE(sls >= std::min(a.budget_groups, std::max(ng, 1u)), "qsa_topk: sel_stride too small");
    QW4_REQUIRE(ng == 0 || has(a.scores, span(a.rows, ss, ng, 4)), "qsa_topk: scores view too small");
    QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * sls * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                "qsa_topk: sel views too small");
    const uint32_t nch = std::max(1u, ceil_div(ng, kQsaChunkGroups));
    if (opts_.parallel_qsa && a.budget_groups <= kQsaBudgetGroups && nch <= kQsaMaxChunks &&
        (nch == 1 || a.rows <= kM5QsaSliceMaxRows)) {
        // Exact chunked radix select (bit-identical selection to qw4_qsa_topk). M5: any row count when one chunk
        // suffices; multi-chunk 8-row slicing only up to kM5QsaSliceMaxRows rows (it loses beyond, see above).
        return qsa_select_rows(s, ng == 0 ? BufferView{} : a.scores, a.sel, a.sel_count, a.rows, a.pos0,
                               a.budget_groups, ss, sls, nch);
    }
    Qw4QsaTopkParams p{a.rows, a.pos0, a.budget_groups, ss, sls, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {ng == 0 ? BufferView{} : a.scores, a.sel, a.sel_count};
    encode(s, pipeline(Kernel::QsaTopk), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::kv_append(MetalCommandStream& s, const KvAppendArgs& a) const {
    QW4_REQUIRE(ready_, "kv_append: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.hk > 0 && a.head_dim > 0 && a.page_tokens > 0, "kv_append: bad shape");
    const uint32_t w = a.hk * a.head_dim;
    const uint32_t ks = or_default(a.k_row_stride, w), vs = or_default(a.v_row_stride, w);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.k, span(a.rows, ks, w, 2)) && has(a.v, span(a.rows, vs, w, 2)), "kv_append: k/v too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "kv_append: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "kv_append: pools required");
    Qw4KvAppendParams p{a.rows, a.pos0, a.hk, a.head_dim, a.page_tokens, ks, vs, 0};
    const std::array<BufferView, 5> bufs = {a.k, a.v, a.page_table, a.k_pool, a.v_pool};
    encode(s, pipeline(Kernel::KvAppend), ceil_div(w, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

namespace {

Status attn_check(const AttnArgs& a, uint32_t max_rows, Qw4AttnParams* out) {
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.hk > 0 && (a.heads % a.hk) == 0, "attn: bad head geometry");
    QW4_REQUIRE(a.head_dim >= 32 && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (a.head_dim % 32u) == 0,
                "attn: head_dim must be a multiple of 32 in [32, 256]");
    QW4_REQUIRE(a.page_tokens > 0, "attn: page_tokens must be > 0");
    QW4_REQUIRE(a.rows <= max_rows, "attn_decode: rows must be 1..8 (use attn_ref for prefill)");
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_default(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_default(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    const uint32_t last_page = (a.pos0 + a.rows - 1) / a.page_tokens;
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.heads, qhs, a.head_dim, 2)), "attn: q view too small");
    QW4_REQUIRE(has(a.gate, span(a.rows, grs, 0, 2) + span(a.heads, ghs, a.head_dim, 2)), "attn: gate too small");
    QW4_REQUIRE(has(a.out, span(a.rows, ors, 0, 2) + span(a.heads, ohs, a.head_dim, 2)), "attn: out too small");
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1) * 4u), "attn: page_table too small");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "attn: pools required");
    if (a.sparse) {
        QW4_REQUIRE(has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                    "attn: sparse selection views too small");
    }
    Qw4AttnParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.heads = a.heads;
    p.hk = a.hk;
    p.head_dim = a.head_dim;
    p.page_tokens = a.page_tokens;
    p.q_row_stride = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride = grs;
    p.g_head_stride = ghs;
    p.o_row_stride = ors;
    p.o_head_stride = ohs;
    p.sparse = a.sparse ? 1u : 0u;
    p.sel_stride = a.sel_stride;
    p.scale = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    *out = p;
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::attn_common(MetalCommandStream& s, const AttnArgs& a, Kernel k,
                                 const AttnWhtArgs* w) const {
    QW4_REQUIRE(ready_, "attn: kernels not initialised");
    Qw4AttnParams p{};
    QW4_TRY(attn_check(a, (k == Kernel::AttnDecode || k == Kernel::AttnDecodeWht128) ? QW4_MAX_ROWS : 0xFFFFFFFFu, &p));
    if (w != nullptr && k == Kernel::AttnDecode) {
        QW4_REQUIRE(w->x_rot.valid(), "attn_decode_wht128: x_rot must be valid");
        const uint32_t rs = or_default(w->rot_stride, a.heads * a.head_dim);
        QW4_REQUIRE((a.head_dim % 128u) == 0 && p.o_head_stride == a.head_dim &&
                        rs >= a.heads * a.head_dim && (rs % 4u) == 0 && w->sign_mode <= 2u &&
                        has(w->x_rot, span(a.rows, rs, a.heads * a.head_dim, 4)) && a16(w->x_rot),
                    "attn_decode_wht128: bad WHT geometry / views");
        QW4_REQUIRE(w->sign_mode != 1u || has(w->sign_bits, uint64_t(ceil_div(a.heads * a.head_dim, 32u)) * 4u),
                    "attn_decode_wht128: sign_mode 1 needs sign_bits");
        Qw4AttnWhtParams wp{p, rs, w->sign_mode, static_cast<uint32_t>(w->sign_seed),
                            static_cast<uint32_t>(w->sign_seed >> 32)};
        const std::array<BufferView, 10> bufs = {a.q,
                                                 a.gate,
                                                 a.k_pool,
                                                 a.v_pool,
                                                 a.page_table,
                                                 a.sparse ? a.sel : BufferView{},
                                                 a.sparse ? a.sel_count : BufferView{},
                                                 a.out,
                                                 w->x_rot,
                                                 w->sign_mode == 1u ? w->sign_bits : a.out};
        encode(s, pipeline(Kernel::AttnDecodeWht128), a.heads, a.rows, 1, 256, bufs, wp);
        return Status::Ok();
    }
    const std::array<BufferView, 8> bufs = {a.q,          a.gate, a.k_pool, a.v_pool, a.page_table,
                                            a.sparse ? a.sel : BufferView{},
                                            a.sparse ? a.sel_count : BufferView{}, a.out};
    encode(s, pipeline(k), a.heads, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

bool Qwen4Kernels::split_ok(const AttnArgs& a) const noexcept {
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    return opts_.split_kv && a.rows <= kAttnPartRows && a.heads <= kAttnPartHeads && (a.head_dim % 8u) == 0 &&
           (qhs % 8u) == 0 && (qrs % 8u) == 0 && a16(a.q) && a16(a.k_pool) && a16(a.v_pool);
}

// Split pass + barrier + fixed-order merge pass (internal 2-slot partial ring).
Status Qwen4Kernels::attn_split(MetalCommandStream& s, const AttnArgs* a, const AttnBatchArgs* b,
                                const AttnWhtArgs* w) const {
    Qw4AttnSplitParams p{};
    std::array<BufferView, 9> sb{};
    BufferView gate, sel_count, slots, out;
    uint32_t hk = 0;
    if (a != nullptr) {
        Qw4AttnParams m{};
        QW4_TRY(attn_check(*a, kAttnPartRows, &m));
        p.rows = m.rows; p.pos0 = m.pos0; p.heads = m.heads; p.hk = m.hk; p.head_dim = m.head_dim;
        p.page_tokens = m.page_tokens; p.q_row_stride = m.q_row_stride; p.q_head_stride = m.q_head_stride;
        p.g_row_stride = m.g_row_stride; p.g_head_stride = m.g_head_stride; p.o_row_stride = m.o_row_stride;
        p.o_head_stride = m.o_head_stride; p.sparse = m.sparse; p.sel_stride = m.sel_stride; p.scale = m.scale;
        p.batched = 0;
        sb = {a->q, a->k_pool, a->v_pool, a->page_table, a->sparse ? a->sel : BufferView{},
              a->sparse ? a->sel_count : BufferView{}, BufferView{}, BufferView{}, BufferView{}};
        gate = a->gate;
        sel_count = a->sparse ? a->sel_count : BufferView{};
        out = a->out;
        hk = a->hk;
    } else {
        const AttnBatchArgs& x = *b;
        QW4_REQUIRE(x.batch > 0 && x.batch <= kAttnPartRows, "attn_decode_batch: batch must be 1..16");
        QW4_REQUIRE(x.heads > 0 && x.heads <= kAttnPartHeads && x.hk > 0 && (x.heads % x.hk) == 0,
                    "attn_decode_batch: bad head geometry");
        QW4_REQUIRE(x.head_dim >= 32 && x.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (x.head_dim % 32u) == 0 &&
                        x.page_tokens > 0,
                    "attn_decode_batch: bad head_dim / page_tokens");
        const uint32_t qhs = or_default(x.q_head_stride, x.head_dim);
        const uint32_t ghs = or_default(x.g_head_stride, x.head_dim);
        const uint32_t ohs = or_default(x.o_head_stride, x.head_dim);
        const uint32_t qrs = or_default(x.q_row_stride, x.heads * qhs);
        const uint32_t grs = or_default(x.g_row_stride, x.heads * ghs);
        const uint32_t ors = or_default(x.o_row_stride, x.heads * ohs);
        QW4_REQUIRE((qhs % 8u) == 0 && (qrs % 8u) == 0 && a16(x.q) && a16(x.k_pool) && a16(x.v_pool),
                    "attn_decode_batch: q / pools must be 16-byte aligned");
        QW4_REQUIRE(has(x.q, span(x.batch, qrs, 0, 2) + span(x.heads, qhs, x.head_dim, 2)) &&
                        has(x.gate, span(x.batch, grs, 0, 2) + span(x.heads, ghs, x.head_dim, 2)) &&
                        has(x.out, span(x.batch, ors, 0, 2) + span(x.heads, ohs, x.head_dim, 2)),
                    "attn_decode_batch: q / gate / out view too small");
        QW4_REQUIRE(has(x.slots, uint64_t(x.batch) * sizeof(Qw4AttnSlot)) && x.k_pool.valid() && x.v_pool.valid(),
                    "attn_decode_batch: slots / pools required");
        p.rows = x.batch; p.pos0 = 0; p.heads = x.heads; p.hk = x.hk; p.head_dim = x.head_dim;
        p.page_tokens = x.page_tokens; p.q_row_stride = qrs; p.q_head_stride = qhs; p.g_row_stride = grs;
        p.g_head_stride = ghs; p.o_row_stride = ors; p.o_head_stride = ohs; p.sparse = 0; p.sel_stride = 0;
        p.scale = x.scale > 0.0f ? x.scale : 1.0f / std::sqrt(static_cast<float>(x.head_dim));
        p.batched = 1;
        sb = {x.q, x.k_pool, x.v_pool, BufferView{}, BufferView{}, BufferView{}, x.slots, BufferView{}, BufferView{}};
        gate = x.gate;
        slots = x.slots;
        out = x.out;
        hk = x.hk;
    }
    p.max_splits = kAttnMaxSplits;
    p.min_chunk = kAttnMinChunk;
    const MetalBuffer& pb = attn_part_[attn_ring_];
    attn_ring_ ^= 1u;
    const BufferView po = pb.view(0, kAttnPartOBytes);
    const BufferView pml = pb.view(kAttnPartOBytes, kAttnPartBytes - kAttnPartOBytes);
    sb[7] = po;
    sb[8] = pml;
    if (opts_.p6p_attn_decode && p6p_attn_ok_ && a != nullptr && p.rows <= QW4_MAX_ROWS) {
        auto split_chunk_host = [&](uint32_t nvis) {
            return std::max(std::max(p.min_chunk, 1u), ceil_div(nvis, p.max_splits));
        };
        if (p.sparse == 0u && p.rows >= 2u &&
            split_chunk_host(p.pos0 + 1u) == split_chunk_host(p.pos0 + p.rows)) {
            constexpr uint32_t kBr = 2u;
            encode(s, p6p_attn_mr_, ceil_div(p.rows, kBr), hk, p.max_splits, 256, sb, p);
        } else {
            encode(s, p6p_attn_swz_, p.rows, hk, p.max_splits, 256, sb, p);
        }
    } else {
        encode(s, pipeline(Kernel::AttnSplit), hk, kAttnMaxSplits, p.rows, 256, sb, p);
    }
    barrier(s);
    if (w != nullptr && w->x_rot.valid()) {
        const uint32_t rs = or_default(w->rot_stride, p.heads * p.head_dim);
        QW4_REQUIRE((p.head_dim % 128u) == 0 && p.o_head_stride == p.head_dim &&
                        rs >= p.heads * p.head_dim && (rs % 4u) == 0 && w->sign_mode <= 2u &&
                        has(w->x_rot, span(p.rows, rs, p.heads * p.head_dim, 4)) && a16(w->x_rot),
                    "attn_merge_wht128: bad WHT geometry / views");
        QW4_REQUIRE(w->sign_mode != 1u || has(w->sign_bits, uint64_t(ceil_div(p.heads * p.head_dim, 32u)) * 4u),
                    "attn_merge_wht128: sign_mode 1 needs sign_bits");
        Qw4AttnSplitWhtParams wp{p, rs, w->sign_mode, static_cast<uint32_t>(w->sign_seed),
                                 static_cast<uint32_t>(w->sign_seed >> 32)};
        const std::array<BufferView, 8> mb = {gate, sel_count, slots, po, pml, out, w->x_rot,
                                              w->sign_mode == 1u ? w->sign_bits : out};
        encode(s, pipeline(Kernel::AttnMergeWht128), p.heads, p.rows, 1, 256, mb, wp);
        return Status::Ok();
    }
    const std::array<BufferView, 6> mb = {gate, sel_count, slots, po, pml, out};
    encode(s, pipeline(Kernel::AttnMerge), p.heads, p.rows, 1, 256, mb, p);
    return Status::Ok();
}

Status Qwen4Kernels::attn_decode_wht128(MetalCommandStream& s, const AttnArgs& a, const AttnWhtArgs& w) const {
    QW4_REQUIRE(ready_, "attn_decode_wht128: kernels not initialised");
    if (split_ok(a)) {
        return attn_split(s, &a, nullptr, &w);
    }
    return attn_common(s, a, Kernel::AttnDecode, &w);
}

Status Qwen4Kernels::attn_decode_batch_wht128(MetalCommandStream& s, const AttnBatchArgs& a,
                                              const AttnWhtArgs& w) const {
    QW4_REQUIRE(ready_, "attn_decode_batch_wht128: kernels not initialised");
    return attn_split(s, nullptr, &a, &w);
}

Status Qwen4Kernels::attn_decode(MetalCommandStream& s, const AttnArgs& a) const {
    QW4_REQUIRE(ready_, "attn_decode: kernels not initialised");
    if (split_ok(a)) {
        return attn_split(s, &a, nullptr);
    }
    return attn_common(s, a, Kernel::AttnDecode);
}

Status Qwen4Kernels::attn_decode_batch(MetalCommandStream& s, const AttnBatchArgs& a) const {
    QW4_REQUIRE(ready_, "attn_decode_batch: kernels not initialised");
    return attn_split(s, nullptr, &a);
}

Status Qwen4Kernels::attn_ref(MetalCommandStream& s, const AttnArgs& a) const {
    return attn_common(s, a, Kernel::AttnRef);
}

// =========================================================================================================
// PLE
// =========================================================================================================
Status Qwen4Kernels::ple_ngram_ids(MetalCommandStream& s, const PleIdsArgs& a) const {
    QW4_REQUIRE(ready_, "ple_ngram_ids: kernels not initialised");
    QW4_REQUIRE(a.rows > 0, "ple_ngram_ids: rows must be > 0");
    QW4_REQUIRE(has(a.ids, uint64_t(a.rows) * 4u) && has(a.consts, sizeof(Qw4PleHashConsts)) &&
                    has(a.row_ids, uint64_t(a.rows) * QW4_PLE_HEADS * 4u),
                "ple_ngram_ids: view too small");
    Qw4PleIdsParams p{a.rows, a.eos, a.ctx0, a.ctx1};
    const std::array<BufferView, 3> bufs = {a.ids, a.consts, a.row_ids};
    encode(s, pipeline(Kernel::PleNgramIds), ceil_div(a.rows, 64u), 1, 1, 64, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_gather(MetalCommandStream& s, const PleGatherArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gather: kernels not initialised");
    const uint32_t w = a.n_heads * a.head_dim;
    const uint32_t os = or_default(a.out_stride, w);
    QW4_REQUIRE(a.rows > 0 && w > 0, "ple_gather: bad shape");
    QW4_REQUIRE(a.table.valid() && has(a.row_ids, uint64_t(a.rows) * a.n_heads * 4u) &&
                    has(a.e, span(a.rows, os, w, 2)),
                "ple_gather: view too small");
    Qw4PleGatherParams p{a.rows, a.n_heads, a.head_dim, os, a.scale, 0, 0, 0};
    const std::array<BufferView, 3> bufs = {a.table, a.row_ids, a.e};
    encode(s, pipeline(Kernel::PleGather), ceil_div(w, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_gate(MetalCommandStream& s, const PleGateArgs& a) const {
    QW4_REQUIRE(ready_, "ple_gate: kernels not initialised");
    const uint32_t W = a.hc_count * a.d_model;
    const uint32_t ks = or_default(a.k_stride, W), qs = or_default(a.q_stride, W);
    const uint32_t vs = or_default(a.v_stride, a.d_model), gs = or_default(a.g_stride, W);
    QW4_REQUIRE(a.rows > 0 && W > 0, "ple_gate: bad shape");
    QW4_REQUIRE(has(a.k, span(a.rows, ks, W, 2)) && has(a.q, span(a.rows, qs, W, 2)) &&
                    has(a.v, span(a.rows, vs, a.d_model, 2)) && has(a.g, span(a.rows, gs, W, 2)),
                "ple_gate: view too small");
    Qw4PleGateParams p{a.rows, a.hc_count, a.d_model, ks, qs, vs, gs, std::sqrt(static_cast<float>(a.d_model))};
    const std::array<BufferView, 4> bufs = {a.k, a.q, a.v, a.g};
    encode(s, pipeline(Kernel::PleGate), a.hc_count, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_conv(MetalCommandStream& s, const PleConvArgs& a) const {
    QW4_REQUIRE(ready_, "ple_conv: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t gns = or_default(a.gn_stride, C), gs = or_default(a.g_stride, C);
    const uint32_t xs = or_default(a.x_stride, C), ps = or_default(a.ple_stride, C);
    QW4_REQUIRE(a.rows > 0 && C > 0, "ple_conv: bad shape");
    QW4_REQUIRE(has(a.gn, span(a.rows, gns, C, 2)) && has(a.g, span(a.rows, gs, C, 2)) &&
                    has(a.x, span(a.rows, xs, C, 2)) && has(a.w, uint64_t(C) * 8u),
                "ple_conv: view too small");
    QW4_REQUIRE(has(a.ring_in, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u) &&
                    has(a.ring_out, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u),
                "ple_conv: ring view too small");
    QW4_REQUIRE(!overlaps(a.ring_in, a.ring_out), "ple_conv: ring_out must not alias ring_in");
    if (a.write_ple) {
        QW4_REQUIRE(has(a.ple_out, span(a.rows, ps, C, 2)), "ple_conv: ple_out view too small");
    }
    Qw4PleConvParams p{a.rows, C, gns, gs, xs, a.write_ple ? 1u : 0u, ps, 0};
    const std::array<BufferView, 7> bufs = {a.gn, a.ring_in, a.w, a.g, a.x,
                                            a.write_ple ? a.ple_out : BufferView{}, a.ring_out};
    encode(s, pipeline(Kernel::PleConv), ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_layer(MetalCommandStream& s, const PleLayerArgs& a) const {
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "ple_layer: rows must be 1..8");
    const uint32_t D = a.d_model, W = a.hc_count * a.d_model;

    Bf16GemvArgs g{};
    g.x = a.e; g.w = a.w_key; g.y = a.kp; g.rows = a.rows; g.n = W; g.k = D;
    QW4_TRY(bf16_gemv(s, g));
    g.w = a.w_value; g.y = a.v; g.n = D;
    QW4_TRY(bf16_gemv(s, g));
    RmsNormArgs nq{};
    nq.x = a.x; nq.w = a.w_norm_query; nq.y = a.qn; nq.rows = a.rows; nq.n_seg = a.hc_count; nq.seg_len = D;
    nq.w_len = W; nq.eps = a.eps;
    QW4_TRY(rmsnorm(s, nq));
    barrier(s);

    RmsNormArgs nk = nq;
    nk.x = a.kp; nk.w = a.w_norm_key; nk.y = a.kn;
    QW4_TRY(rmsnorm(s, nk));
    barrier(s);

    PleGateArgs ga{a.kn, a.qn, a.v, a.g, a.rows, a.hc_count, D, 0, 0, 0, 0};
    QW4_TRY(ple_gate(s, ga));
    barrier(s);

    RmsNormArgs nc = nq;
    nc.x = a.g; nc.w = a.w_norm_conv; nc.y = a.gn;
    QW4_TRY(rmsnorm(s, nc));
    barrier(s);

    PleConvArgs ca{};
    ca.gn = a.gn; ca.ring_in = a.ring_in; ca.w = a.w_conv; ca.g = a.g; ca.x = a.x; ca.ple_out = a.ple_out;
    ca.ring_out = a.ring_out; ca.rows = a.rows; ca.channels = W; ca.write_ple = a.ple_out.valid();
    return ple_conv(s, ca);
}

// =========================================================================================================
// Sampling
// =========================================================================================================
Status Qwen4Kernels::argmax(MetalCommandStream& s, const ArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "argmax: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0, "argmax: bad shape");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u) &&
                    has(a.vals, uint64_t(a.rows) * 4u),
                "argmax: view too small");
    Qw4ArgmaxParams p{a.rows, a.vocab, st, 0};
    const std::array<BufferView, 3> bufs = {a.logits, a.ids, a.vals};
    encode(s, pipeline(Kernel::Argmax), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

namespace {
struct Qw4DqHeadArgmaxParams {
    uint32_t N, K, G, R, x_stride, n_blocks, mode, pad0;
};
static_assert(sizeof(Qw4DqHeadArgmaxParams) == 32, "Qw4DqHeadArgmaxParams layout mismatch");
} // namespace

bool Qwen4Kernels::dq_lm_head_argmax_uses_p6o(uint32_t rows) const noexcept {
    return opts_.p6o_lm_head_argmax && opts_.p6m_lm_argmax_r8 && opts_.p6h_decode_fuse && rows >= 5u && rows <= 8u &&
           p6o_lm_ok_[rows - 5u];
}

const MetalPipeline* Qwen4Kernels::dq_moe_gu_wht_p6o_i8() const noexcept {
    return (opts_.p6o_moe_gu_wht && p6o_gu_wht_threads_ != 0u) ? &p6o_gu_wht_i8_ : nullptr;
}

Status Qwen4Kernels::dq_lm_head_argmax(MetalCommandStream& s, const DqLmHeadArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "dq_lm_head_argmax: kernels not initialised");
    const uint32_t max_r = opts_.p6m_lm_argmax_r8 ? 8u : 4u;
    QW4_REQUIRE(a.rows >= 1u && a.rows <= max_r && a.n > 0 && a.k >= 16u && (a.k % 16u) == 0 &&
                    (a.group_size == 64u || a.group_size == 128u) && (a.k % a.group_size) == 0,
                "dq_lm_head_argmax: bad shape");
    const uint32_t xs = or_default(a.x_stride, a.k);
    QW4_REQUIRE(xs >= a.k && (xs % 4u) == 0, "dq_lm_head_argmax: x_stride must be >= k and a multiple of 4");
    QW4_REQUIRE(a16(a.w) && a16(a.xt), "dq_lm_head_argmax: w / xt must be 16-byte aligned");
    QW4_REQUIRE(has(a.w, uint64_t(a.n) * a.k) &&
                    has(a.scales, uint64_t(a.n) * (a.k / a.group_size) * 2u) &&
                    has(a.xt, span(a.rows, xs, a.k, 4)) &&
                    has(a.out_id, uint64_t(a.rows) * 4u) &&
                    has(a.out_val, uint64_t(a.rows) * 4u) &&
                    has(a.scratch, dq_lm_head_argmax_scratch_bytes(a.rows, a.n)),
                "dq_lm_head_argmax: view too small");
    const uint32_t cpt = a.k / 16u;
    uint32_t lg = 8u;
    while (lg > cpt && lg > 1u) lg >>= 1;
    const bool use_p6m = opts_.p6m_lm_argmax_r8 && opts_.p6h_decode_fuse;
    const uint32_t nsg = use_p6m ? 4u : 8u;
    const uint32_t nr = use_p6m ? 2u : 1u;
    const uint32_t rows_tg = nsg * (32u / lg) * nr;
    const uint32_t n_blocks = ceil_div(a.n, rows_tg);
    const uint64_t bsz = (uint64_t(a.rows) * n_blocks * 4u + 255ull) & ~255ull;
    const BufferView bv = a.scratch.slice(0, bsz);
    const BufferView bi = a.scratch.slice(bsz, bsz);
    Qw4DqHeadArgmaxParams p{a.n, a.k, a.group_size, a.rows, xs, n_blocks, a.scale_bf16 ? 4u : 0u, 0u};
    const std::array<BufferView, 5> b1 = {a.w, a.scales, a.xt, bv, bi};
    Kernel kk = Kernel::DqLmHeadArgmaxI8;
    if (use_p6m) {
        if (a.rows == 1u) kk = Kernel::DqLmHeadArgmaxI8P6mR1;
        else if (a.rows == 2u) kk = Kernel::DqLmHeadArgmaxI8P6mR2;
        else if (a.rows <= 4u) kk = Kernel::DqLmHeadArgmaxI8P6mR4;
        else if (a.rows <= 6u) kk = Kernel::DqLmHeadArgmaxI8P6mR6;
        else kk = Kernel::DqLmHeadArgmaxI8P6mR8;
    }
    // P6o: R = 5..8 exact-R bodies (drop-in for p6m_r6 / r8: same NSG = 4 / NR = 2 geometry, n_blocks, 6-slot ABI and
    // scratch layout => the unchanged stage 2; 0-bit). Only inside use_p6m (n_blocks above assumes NSG 4 / NR 2).
    const MetalPipeline& p1 = dq_lm_head_argmax_uses_p6o(a.rows) ? p6o_lm_pipes_[a.rows - 5u] : pipeline(kk);
    encode(s, p1, n_blocks, 1, 1, nsg * 32u, b1, p);
    barrier(s);
    const std::array<BufferView, 4> b2 = {bv, bi, a.out_id, a.out_val};
    encode(s, pipeline(Kernel::DqLmHeadArgmaxStage2), a.rows, 1, 1, 1024, b2, p);
    return Status::Ok();
}

Status Qwen4Kernels::sample(MetalCommandStream& s, const SampleArgs& a) const {
    QW4_REQUIRE(ready_, "sample: kernels not initialised");
    const uint32_t st = or_default(a.stride, a.vocab);
    QW4_REQUIRE(a.rows > 0 && a.vocab > 0 && a.temperature > 0.0f, "sample: bad shape / temperature");
    QW4_REQUIRE(has(a.logits, span(a.rows, st, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u),
                "sample: view too small");
    Qw4SampleParams p{a.rows, a.vocab, st, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                      cache::safe_inv_temperature(a.temperature), a.softcap};
    const std::array<BufferView, 2> bufs = {a.logits, a.ids};
    encode(s, pipeline(Kernel::Sample), a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

// Wave 2 multi-TG sampler scratch layout for G = rows x n_seq: chunk stats U32x4 [G, 64] | Mode B residual chunk
// masses F32x4 [n_seq, 64] (block sized G x 64) | Mode B selection records U32x4 [n_seq] (block sized 2 G).
bool Qwen4Kernels::sampler_mtg_eligible(uint32_t rows, uint32_t vocab, uint32_t n_seq,
                                        const BufferView& scratch) const noexcept {
    return p6r_mtg_ok_ && opts_.p6r_fast_sampler && rows >= 1u && rows <= kSampleProbsMaxRows && n_seq >= 1u &&
           vocab >= kSampleMtgMinVocab && has(scratch, sample_scratch_bytes(rows, n_seq)) && a16(scratch);
}

namespace {
struct MtgScratch {
    BufferView stats, mass, rec;
};
MtgScratch mtg_scratch(const BufferView& sc, uint32_t rows, uint32_t n_seq) noexcept {
    const uint64_t g = uint64_t(rows) * n_seq;
    const uint64_t blk = g * kSampleMtgChunks * 16u;
    return MtgScratch{sc.slice(0, blk), sc.slice(blk, blk), sc.slice(2u * blk, g * 32u)};
}
} // namespace

Status Qwen4Kernels::sample_and_probs(MetalCommandStream& s, const SampleAndProbsArgs& a) const {
    QW4_REQUIRE(ready_, "sample_and_probs: kernels not initialised");
    const bool mtg = sampler_mtg_eligible(a.rows, a.vocab, 1u, a.scratch);
    QW4_REQUIRE(mtg || p6r_sample_probs_ok_, "sample_and_probs: qw4_sample_and_probs pipeline unavailable");
    const uint32_t ls = or_default(a.logit_stride, a.vocab), qs = or_default(a.q_stride, a.vocab);
    QW4_REQUIRE(a.rows >= 1u && a.rows <= kSampleProbsMaxRows && a.vocab > 0 && a.temperature > 0.0f,
                "sample_and_probs: rows must be 1..16, vocab > 0, temperature > 0");
    QW4_REQUIRE(ls >= a.vocab && qs >= a.vocab, "sample_and_probs: stride smaller than vocab");
    QW4_REQUIRE(has(a.logits, span(a.rows, ls, a.vocab, 4)) && has(a.ids, uint64_t(a.rows) * 4u) &&
                    has(a.q_probs, span(a.rows, qs, a.vocab, 4)),
                "sample_and_probs: view too small");
    QW4_REQUIRE((a.logits.gpu_addr & 3u) == 0 && (a.q_probs.gpu_addr & 3u) == 0 && (a.ids.gpu_addr & 3u) == 0,
                "sample_and_probs: misaligned views");
    QW4_REQUIRE(!overlaps(a.q_probs, a.logits) && !overlaps(a.q_probs, a.ids) && !overlaps(a.ids, a.logits),
                "sample_and_probs: outputs must not overlap the logits / each other");
    // inv_temp exactly as Qwen4Kernels::sample computes it (the ids must match qw4_sample bit for bit).
    Qw4ModeBParams p{a.rows, a.vocab, ls, qs, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                     cache::safe_inv_temperature(a.temperature), a.softcap, 1u, 0, 0};
    if (mtg) {
        QW4_REQUIRE(!overlaps(a.scratch, a.logits) && !overlaps(a.scratch, a.q_probs) && !overlaps(a.scratch, a.ids),
                    "sample_and_probs: scratch must not overlap the logits / outputs");
        const MtgScratch sc = mtg_scratch(a.scratch, a.rows, 1u);
        const std::array<BufferView, 2> b1 = {a.logits, sc.stats};
        encode(s, p6r_mtg_[0], kSampleMtgChunks, a.rows, 1, 256, b1, p);
        barrier(s);
        // q write and the draw only read pass 1's chunk statistics: no barrier between them.
        const std::array<BufferView, 3> b2 = {a.logits, a.q_probs, sc.stats};
        encode(s, p6r_mtg_[1], kSampleMtgChunks, a.rows, 1, 256, b2, p);
        const std::array<BufferView, 3> b3 = {a.logits, a.ids, sc.stats};
        encode(s, p6r_mtg_[2], a.rows, 1, 1, 1024, b3, p);
        return Status::Ok();
    }
    const std::array<BufferView, 3> bufs = {a.logits, a.ids, a.q_probs};
    encode(s, p6r_sample_probs_, a.rows, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::spec_verify_mode_b(MetalCommandStream& s, const ModeBArgs& a) const {
    QW4_REQUIRE(ready_, "spec_verify_mode_b: kernels not initialised");
    const uint32_t ls = or_default(a.logit_stride, a.vocab), qs = or_default(a.q_stride, a.vocab);
    QW4_REQUIRE(a.rows >= 1 && a.rows <= kSampleProbsMaxRows && a.vocab > 0 && a.n_seq > 0 && a.temperature > 0.0f,
                "spec_verify_mode_b: bad shape / temperature");
    const uint32_t K = a.rows - 1;
    QW4_REQUIRE(has(a.logits, uint64_t(a.n_seq) * a.rows * ls * 4u), "spec_verify_mode_b: logits too small");
    if (K > 0) {
        QW4_REQUIRE(has(a.q_probs, uint64_t(a.n_seq) * K * qs * 4u) && has(a.drafts, uint64_t(a.n_seq) * K * 4u),
                    "spec_verify_mode_b: draft views too small");
    }
    QW4_REQUIRE(has(a.tokens, uint64_t(a.n_seq) * a.rows * 4u) && has(a.count, uint64_t(a.n_seq) * 4u),
                "spec_verify_mode_b: output views too small");
    Qw4ModeBParams p{a.rows, a.vocab, ls, qs, uint32_t(a.seed), uint32_t(a.seed >> 32), a.pos0,
                     cache::safe_inv_temperature(a.temperature), a.softcap, a.n_seq, 0, 0};
    const BufferView qv = K > 0 ? a.q_probs : BufferView{}, dv = K > 0 ? a.drafts : BufferView{};
    if (sampler_mtg_eligible(a.rows, a.vocab, a.n_seq, a.scratch)) {
        QW4_REQUIRE(!overlaps(a.scratch, a.logits) && !overlaps(a.scratch, a.tokens) && !overlaps(a.scratch, a.count) &&
                        (K == 0 || (!overlaps(a.scratch, a.q_probs) && !overlaps(a.scratch, a.drafts))),
                    "spec_verify_mode_b: scratch must not overlap the inputs / outputs");
        const MtgScratch sc = mtg_scratch(a.scratch, a.rows, a.n_seq);
        const std::array<BufferView, 2> b1 = {a.logits, sc.stats};
        encode(s, p6r_mtg_[0], kSampleMtgChunks, a.rows * a.n_seq, 1, 256, b1, p);
        barrier(s);
        if (K > 0) { // rows == 1: no chain, no residual (the pick writes count = 1 and the bonus token)
            const std::array<BufferView, 8> b2 = {a.logits, qv, dv, a.tokens, a.count, sc.stats, sc.rec, sc.mass};
            encode(s, p6r_mtg_[3], kSampleMtgChunks, a.n_seq, 1, 256, b2, p);
            barrier(s);
        }
        const std::array<BufferView, 7> b3 = {a.logits, qv, a.tokens, a.count, sc.stats, sc.rec, sc.mass};
        encode(s, p6r_mtg_[4], a.n_seq, 1, 1, 1024, b3, p);
        return Status::Ok();
    }
    const std::array<BufferView, 5> bufs = {a.logits, qv, dv, a.tokens, a.count};
    encode(s, pipeline(Kernel::SpecVerifyModeB), a.n_seq, 1, 1, 1024, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::philox_fill(MetalCommandStream& s, const PhiloxArgs& a) const {
    QW4_REQUIRE(ready_, "philox_fill: kernels not initialised");
    QW4_REQUIRE(a.count > 0 && has(a.out, uint64_t(a.count) * 16u), "philox_fill: view too small");
    Qw4PhiloxParams p{a.count, uint32_t(a.key), uint32_t(a.key >> 32), a.ctr_x0, a.ctr_y, a.ctr_z, a.ctr_w, 0};
    const std::array<BufferView, 1> bufs = {a.out};
    encode(s, pipeline(Kernel::PhiloxFill), ceil_div(a.count, 256u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// M3: batched GDN, QSA index, FP8 HeadScreen
// =========================================================================================================
Status Qwen4Kernels::gdn_recurrent_batch(MetalCommandStream& s, const GdnRecurrentBatchArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent_batch: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH && a.rows > 0, "gdn_recurrent_batch: batch must be 1..16");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4GdnBatchSlot)), "gdn_recurrent_batch: slots too small");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    QW4_REQUIRE(qs >= width, "gdn_recurrent_batch: qkv_stride smaller than row");
    Qw4GdnParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u, 0, 0, 0};
    const std::array<BufferView, 1> bufs = {a.slots};
    encode(s, pipeline(Kernel::GdnRecurrentBatch), 4, a.hv, a.batch, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_recurrent_batch_gates(MetalCommandStream& s, const GdnRecurrentBatchGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_recurrent_batch_gates: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH && a.rows > 0,
                "gdn_recurrent_batch_gates: batch must be 1..16");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4GdnBatchSlot)),
                "gdn_recurrent_batch_gates: slots too small");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(qs >= width && as >= a.hv && bs >= a.hv, "gdn_recurrent_batch_gates: bad strides");
    QW4_REQUIRE(has(a.a, span(a.batch * a.rows, as, a.hv, 2)) &&
                    has(a.b, span(a.batch * a.rows, bs, a.hv, 2)) && has(a.a_log, uint64_t(a.hv) * 2u) &&
                    has(a.dt_bias, uint64_t(a.hv) * 2u),
                "gdn_recurrent_batch_gates: gate views too small");
    Qw4GdnRecurrentGatesParams p{a.rows, a.hv, a.hk, qs, a.write_out ? 1u : 0u, 0u, 0u,
                                 as, bs, a.rows * as, a.rows * bs, 0u};
    const std::array<BufferView, 5> bufs = {a.slots, a.a, a.b, a.a_log, a.dt_bias};
    encode(s, pipeline(Kernel::GdnRecurrentBatchGates), 4, a.hv, a.batch, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_index(MetalCommandStream& s, const QsaIndexArgs& a) const {
    QsaScoreArgs sc{a.q, a.pool, a.scores, a.rows, a.pos0, a.n_heads, a.q_row_stride, a.q_head_stride,
                    a.score_stride};
    QW4_TRY(qsa_score(s, sc));
    barrier(s);
    QsaTopkArgs tk{a.scores, a.sel, a.sel_count, a.rows, a.pos0, a.budget_groups, a.score_stride, a.sel_stride};
    return qsa_topk(s, tk);
}

Status Qwen4Kernels::head_quantize_fp8(MetalCommandStream& s, const HeadQuantArgs& a) const {
    QW4_REQUIRE(ready_, "head_quantize_fp8: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 16u) == 0, "head_quantize_fp8: d must be a multiple of 16");
    QW4_REQUIRE(a16(a.w) && a16(a.q), "head_quantize_fp8: w / q must be 16-byte aligned");
    QW4_REQUIRE(has(a.w, uint64_t(a.vocab) * a.d * 2u) && has(a.q, uint64_t(a.vocab) * a.d) &&
                    has(a.scale, uint64_t(a.vocab) * 4u) && has(a.err, uint64_t(a.vocab) * 4u),
                "head_quantize_fp8: view too small");
    // Rounding-error coefficients (u = 2^-24, gamma_n = n u / (1 - n u), with slack):
    //   exact GEMV: per-lane chain of d / 32 fma + 5 butterfly adds; screen: any order, depth <= d (+ a margin
    //   covering the FP32 evaluation of ||W_n - s_n q_n||).
    Qw4HeadQuantParams p{};
    p.vocab = a.vocab;
    p.d = a.d;
    p.gemv_gamma = static_cast<float>((double(a.d) / 32.0 + 8.0) * 0x1p-24 * 1.0625);
    p.screen_gamma = static_cast<float>((double(a.d) + 16.0) * 0x1p-24 * 1.0625);
    const std::array<BufferView, 4> bufs = {a.w, a.q, a.scale, a.err};
    encode(s, pipeline(Kernel::HeadQuantizeFp8), ceil_div(a.vocab, 8u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_screen_argmax(MetalCommandStream& s, const HeadScreenArgs& a) const {
    QW4_REQUIRE(ready_, "head_screen_argmax: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 8u) == 0, "head_screen_argmax: bad shape");
    QW4_REQUIRE(has(a.x, uint64_t(a.d) * 2u) && has(a.w, uint64_t(a.vocab) * a.d * 2u) &&
                    has(a.z, uint64_t(a.vocab) * 4u) && has(a.out_id, 4u) && has(a.out_val, 4u),
                "head_screen_argmax: x / w / z / outputs too small");
    Kernel ks = Kernel::Count;
    if (a.d == 512u) {
        ks = Kernel::HeadScreenFp8C1;
    } else if (a.d == 1024u) {
        ks = Kernel::HeadScreenFp8C2;
    } else if (a.d == 2048u) {
        ks = Kernel::HeadScreenFp8C4;
    }
    if (!opts_.head_screen || ks == Kernel::Count) {
        // Reference path: full BF16 lm_head (FP32 logits) + qw4_argmax.
        Bf16GemvArgs g{};
        g.x = a.x; g.w = a.w; g.y = a.z; g.rows = 1; g.n = a.vocab; g.k = a.d; g.out_f32 = true;
        QW4_TRY(bf16_gemv(s, g));
        barrier(s);
        ArgmaxArgs am{a.z, a.out_id, a.out_val, 1, a.vocab, a.vocab};
        return argmax(s, am);
    }
    const uint32_t nb = head_screen_blocks(a.vocab);
    QW4_REQUIRE(a16(a.x) && a16(a.w) && a16(a.q), "head_screen_argmax: x / w / q must be 16-byte aligned");
    QW4_REQUIRE(has(a.q, uint64_t(a.vocab) * a.d) && has(a.scale, uint64_t(a.vocab) * 4u) &&
                    has(a.err, uint64_t(a.vocab) * 4u) && has(a.hi, uint64_t(a.vocab) * 4u) &&
                    has(a.blk, uint64_t(nb) * 4u),
                "head_screen_argmax: screen views too small");
    QW4_REQUIRE(has(a.cand, uint64_t(kHeadScreenChunks) * kHeadScreenCap * 4u) &&
                    has(a.ccnt, kHeadScreenChunks * 4u) && has(a.list, kHeadScreenCap * 4u) && has(a.hdr, 16u) &&
                    has(a.indirect, 12u) && has(a.out_info, 8u),
                "head_screen_argmax: candidate views too small");
    Qw4HeadScreenParams p{a.vocab, a.d, kHeadScreenCap, nb, kHeadScreenChunks, a.force_fallback ? 1u : 0u, 0, 0};
    const std::array<BufferView, 6> sb = {a.x, a.q, a.scale, a.err, a.hi, a.blk};
    encode(s, pipeline(ks), nb, 1, 1, 256, sb, p);
    barrier(s);
    const std::array<BufferView, 4> cb = {a.hi, a.blk, a.cand, a.ccnt};
    encode(s, pipeline(Kernel::HeadScreenCollect), kHeadScreenChunks, 1, 1, 256, cb, p);
    barrier(s);
    const std::array<BufferView, 5> mb = {a.cand, a.ccnt, a.list, a.hdr, a.indirect};
    encode(s, pipeline(Kernel::HeadScreenCompact), 1, 1, 1, 64, mb, p);
    barrier(s);
    const std::array<BufferView, 5> gb = {a.x, a.w, a.list, a.hdr, a.z};
    s.dispatch_threadgroups_indirect(pipeline(Kernel::HeadGather), a.indirect.gpu_addr, 256, 1, 1, gb.data(),
                                     static_cast<uint32_t>(gb.size()), &p, static_cast<uint32_t>(sizeof(p)), 0);
    barrier(s);
    const std::array<BufferView, 6> ab = {a.z, a.list, a.hdr, a.out_id, a.out_val, a.out_info};
    encode(s, pipeline(Kernel::HeadArgmax), 1, 1, 1, 1024, ab, p);
    return Status::Ok();
}

// =========================================================================================================
// M4: batched conv / KV append (one launch for B <= 16 decode slots)
// =========================================================================================================
Status Qwen4Kernels::gdn_conv_batch(MetalCommandStream& s, const GdnConvBatchArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv_batch: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH, "gdn_conv_batch: batch must be 1..16");
    QW4_REQUIRE(a.rows > 0 && C > 0 && xs >= C && ys >= C, "gdn_conv_batch: bad shape");
    QW4_REQUIRE(has(a.w, uint64_t(C) * 8u), "gdn_conv_batch: weight view too small");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4GdnConvBatchSlot)), "gdn_conv_batch: slots too small");
    Qw4GdnConvParams p{a.rows, C, xs, ys, 0, 0, 0, 0};
    const std::array<BufferView, 2> bufs = {a.w, a.slots};
    encode(s, pipeline(Kernel::GdnConvBatch), ceil_div(C, 256u), a.rows, a.batch, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_conv_batch(MetalCommandStream& s, const PleConvBatchArgs& a) const {
    QW4_REQUIRE(ready_, "ple_conv_batch: kernels not initialised");
    const uint32_t C = a.channels;
    const uint32_t gns = or_default(a.gn_stride, C), gs = or_default(a.g_stride, C);
    const uint32_t xs = or_default(a.x_stride, C), ps = or_default(a.ple_stride, C);
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH, "ple_conv_batch: batch must be 1..16");
    QW4_REQUIRE(a.rows > 0 && C > 0 && gns >= C && gs >= C && xs >= C && (!a.write_ple || ps >= C),
                "ple_conv_batch: bad shape");
    QW4_REQUIRE(has(a.w, uint64_t(C) * 8u), "ple_conv_batch: weight view too small");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4PleConvBatchSlot)), "ple_conv_batch: slots too small");
    Qw4PleConvParams p{a.rows, C, gns, gs, xs, a.write_ple ? 1u : 0u, ps, 0};
    const std::array<BufferView, 2> bufs = {a.w, a.slots};
    encode(s, pipeline(Kernel::PleConvBatch), ceil_div(C, 256u), a.rows, a.batch, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::kv_append_batch(MetalCommandStream& s, const KvAppendBatchArgs& a) const {
    QW4_REQUIRE(ready_, "kv_append_batch: kernels not initialised");
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH, "kv_append_batch: batch must be 1..16");
    QW4_REQUIRE(a.rows > 0 && a.hk > 0 && a.head_dim > 0 && a.page_tokens > 0, "kv_append_batch: bad shape");
    const uint32_t w = a.hk * a.head_dim;
    const uint32_t ks = or_default(a.k_row_stride, w), vs = or_default(a.v_row_stride, w);
    QW4_REQUIRE(ks >= w && vs >= w, "kv_append_batch: stride smaller than row");
    QW4_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "kv_append_batch: pools required");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4KvAppendBatchSlot)), "kv_append_batch: slots too small");
    Qw4KvAppendParams p{a.rows, 0, a.hk, a.head_dim, a.page_tokens, ks, vs, 0};
    const std::array<BufferView, 3> bufs = {a.k_pool, a.v_pool, a.slots};
    encode(s, pipeline(Kernel::KvAppendBatch), ceil_div(w, 256u), a.rows, a.batch, 256, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// M5: batched exact HeadScreen, Q4-g64 draft head, fused norm + RoPE, batched QSA keys, multi-layer commit
// =========================================================================================================
Status Qwen4Kernels::head_screen_argmax_batch(MetalCommandStream& s, const HeadScreenBatchArgs& a) const {
    QW4_REQUIRE(ready_, "head_screen_argmax_batch: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_BATCH, "head_screen_argmax_batch: rows must be 1..16");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 8u) == 0, "head_screen_argmax_batch: bad shape");
    const uint32_t R = a.rows, V = a.vocab, D = a.d;
    const uint32_t xs = or_default(a.x_stride, D);
    QW4_REQUIRE(xs >= D && (xs % 8u) == 0, "head_screen_argmax_batch: x_stride must be >= d and a multiple of 8");
    QW4_REQUIRE(has(a.x, span(R, xs, D, 2)) && has(a.w, uint64_t(V) * D * 2u) && has(a.z, uint64_t(R) * V * 4u) &&
                    has(a.out_id, uint64_t(R) * 4u) && has(a.out_val, uint64_t(R) * 4u),
                "head_screen_argmax_batch: x / w / z / outputs too small");
    Kernel ks = Kernel::Count, kb = Kernel::Count;
    if (D == 512u) {
        ks = Kernel::HeadScreenFp8C1; kb = Kernel::HeadScreenFp8BatchC1;
    } else if (D == 1024u) {
        ks = Kernel::HeadScreenFp8C2; kb = Kernel::HeadScreenFp8BatchC2;
    } else if (D == 2048u) {
        ks = Kernel::HeadScreenFp8C4; kb = Kernel::HeadScreenFp8BatchC4;
    }
    // M5 routing (see kM5 HeadScreen batch table above): the batched screen only for lo <= R <= hi.
    const bool route_bf16 = opts_.m5_batch_screen && R > opts_.m5_batch_screen_hi;
    const bool route_rows = !opts_.m5_batch_screen || R < opts_.m5_batch_screen_lo;
    if (!opts_.head_screen || ks == Kernel::Count || route_bf16) {
        // Reference path: full BF16 lm_head over all rows (FP32 logits, rows-exact) + qw4_argmax.
        Bf16GemvArgs g{};
        g.x = a.x; g.w = a.w; g.y = a.z; g.rows = R; g.n = V; g.k = D; g.x_stride = xs; g.y_stride = V;
        g.out_f32 = true;
        QW4_TRY(bf16_gemv(s, g));
        barrier(s);
        ArgmaxArgs am{a.z, a.out_id, a.out_val, R, V, V};
        return argmax(s, am);
    }
    const uint32_t nb = head_screen_blocks(V);
    const uint64_t cap = kHeadScreenCap, nch = kHeadScreenChunks;
    QW4_REQUIRE(a16(a.x) && a16(a.w) && a16(a.q), "head_screen_argmax_batch: x / w / q must be 16-byte aligned");
    QW4_REQUIRE(has(a.q, uint64_t(V) * D) && has(a.scale, uint64_t(V) * 4u) && has(a.err, uint64_t(V) * 4u) &&
                    has(a.hi, uint64_t(R) * V * 4u) && has(a.blk, uint64_t(R) * nb * 4u),
                "head_screen_argmax_batch: screen views too small");
    QW4_REQUIRE(has(a.cand, uint64_t(R) * nch * cap * 4u) && has(a.ccnt, uint64_t(R) * nch * 4u) &&
                    has(a.list, uint64_t(R) * cap * 4u) && has(a.hdr, uint64_t(R) * 16u) && has(a.indirect, 12u) &&
                    has(a.out_info, uint64_t(R) * 8u),
                "head_screen_argmax_batch: candidate views too small");
    if (route_rows) {
        // DYNAMO_NO_QW4_M5_BATCH_SCREEN=1 (or R below the batch range): R independent 1-row screens on the per-row
        // scratch slices (the shared indirect buffer is rewritten only after the previous row's gather has
        // completed: >= 2 barriers apart).
        for (uint32_t r = 0; r < R; ++r) {
            HeadScreenArgs h{};
            h.x = a.x.slice(uint64_t(r) * xs * 2u, uint64_t(D) * 2u);
            h.w = a.w; h.q = a.q; h.scale = a.scale; h.err = a.err;
            h.hi = a.hi.slice(uint64_t(r) * V * 4u, uint64_t(V) * 4u);
            h.blk = a.blk.slice(uint64_t(r) * nb * 4u, uint64_t(nb) * 4u);
            h.cand = a.cand.slice(uint64_t(r) * nch * cap * 4u, nch * cap * 4u);
            h.ccnt = a.ccnt.slice(uint64_t(r) * nch * 4u, nch * 4u);
            h.list = a.list.slice(uint64_t(r) * cap * 4u, cap * 4u);
            h.hdr = a.hdr.slice(uint64_t(r) * 16u, 16u);
            h.indirect = a.indirect;
            h.z = a.z.slice(uint64_t(r) * V * 4u, uint64_t(V) * 4u);
            h.out_id = a.out_id.slice(uint64_t(r) * 4u, 4u);
            h.out_val = a.out_val.slice(uint64_t(r) * 4u, 4u);
            h.out_info = a.out_info.slice(uint64_t(r) * 8u, 8u);
            h.vocab = V; h.d = D; h.force_fallback = a.force_fallback;
            QW4_TRY(head_screen_argmax(s, h));
        }
        return Status::Ok();
    }
    Qw4HeadScreenBatchParams p{V, D, kHeadScreenCap, nb, kHeadScreenChunks, a.force_fallback ? 1u : 0u, R, xs};
    const std::array<BufferView, 6> sb = {a.x, a.q, a.scale, a.err, a.hi, a.blk};
    encode(s, pipeline(kb), nb, 1, 1, 256, sb, p);
    barrier(s);
    const std::array<BufferView, 5> cb = {a.hi, a.blk, a.cand, a.ccnt, a.indirect};
    encode(s, pipeline(Kernel::HeadScreenCollectBatch), kHeadScreenChunks, R, 1, 256, cb, p);
    barrier(s);
    const std::array<BufferView, 5> mb = {a.cand, a.ccnt, a.list, a.hdr, a.indirect};
    encode(s, pipeline(Kernel::HeadScreenCompactBatch), 1, R, 1, 64, mb, p);
    barrier(s);
    const std::array<BufferView, 5> gb = {a.x, a.w, a.list, a.hdr, a.z};
    s.dispatch_threadgroups_indirect(pipeline(Kernel::HeadGatherBatch), a.indirect.gpu_addr, 256, 1, 1, gb.data(),
                                     static_cast<uint32_t>(gb.size()), &p, static_cast<uint32_t>(sizeof(p)), 0);
    barrier(s);
    const std::array<BufferView, 6> ab = {a.z, a.list, a.hdr, a.out_id, a.out_val, a.out_info};
    encode(s, pipeline(Kernel::HeadArgmaxBatch), 1, R, 1, 1024, ab, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_quantize_q4_g64(MetalCommandStream& s, const HeadQ4QuantArgs& a) const {
    QW4_REQUIRE(ready_, "head_quantize_q4_g64: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 64u) == 0, "head_quantize_q4_g64: d must be a multiple of 64");
    QW4_REQUIRE(a16(a.w) && a16(a.q4) && (a.scales.gpu_addr & 1u) == 0,
                "head_quantize_q4_g64: w / q4 must be 16-byte aligned, scales 2-byte aligned");
    QW4_REQUIRE(has(a.w, uint64_t(a.vocab) * a.d * 2u) && has(a.q4, head_q4_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "head_quantize_q4_g64: view too small");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "head_quantize_q4_g64: too many groups for a 1D grid");
    Qw4HeadQ4Params p{a.vocab, a.d, a.d / 64u, 0};
    const std::array<BufferView, 3> bufs = {a.w, a.q4, a.scales};
    encode(s, pipeline(Kernel::HeadQuantizeQ4G64), static_cast<uint32_t>((groups + 255u) / 256u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q4_argmax(MetalCommandStream& s, const HeadQ4ArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "head_q4_argmax: kernels not initialised");
    Kernel k1 = Kernel::Count;
    if (a.d == 512u) {
        k1 = Kernel::HeadQ4ArgmaxStage1C1;
    } else if (a.d == 1024u) {
        k1 = Kernel::HeadQ4ArgmaxStage1C2;
    } else if (a.d == 2048u) {
        k1 = Kernel::HeadQ4ArgmaxStage1C4;
    }
    QW4_REQUIRE(a.vocab > 0 && k1 != Kernel::Count, "head_q4_argmax: d must be 512, 1024 or 2048");
    const uint32_t nb = head_q4_blocks(a.vocab);
    QW4_REQUIRE(a16(a.x) && a16(a.q4) && (a.scales.gpu_addr & 1u) == 0, "head_q4_argmax: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.d) * 2u) && has(a.q4, head_q4_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)) && has(a.blk_val, uint64_t(nb) * 4u) &&
                    has(a.blk_id, uint64_t(nb) * 4u) && has(a.out_id, 4u) && has(a.out_val, 4u),
                "head_q4_argmax: view too small");
    Qw4HeadQ4Params p{a.vocab, a.d, a.d / 64u, nb};
    const std::array<BufferView, 5> b1 = {a.x, a.q4, a.scales, a.blk_val, a.blk_id};
    encode(s, pipeline(k1), nb, 1, 1, 256, b1, p);
    barrier(s);
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.out_id, a.out_val};
    encode(s, pipeline(Kernel::HeadQ4ArgmaxStage2), 1, 1, 1, 1024, b2, p);
    return Status::Ok();
}

namespace {
struct Qw4HeadQ4ShortlistParams {
    uint32_t vocab, shortlist, d, n_blocks;
};
static_assert(sizeof(Qw4HeadQ4ShortlistParams) == 16, "Qw4HeadQ4ShortlistParams layout mismatch");
} // namespace

Status Qwen4Kernels::head_q4_shortlist_build(MetalCommandStream& s, const HeadQ4ShortlistBuildArgs& a) const {
    QW4_REQUIRE(ready_, "head_q4_shortlist_build: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.shortlist > 0 && a.shortlist <= a.vocab && (a.d % 64u) == 0,
                "head_q4_shortlist_build: bad geometry");
    QW4_REQUIRE(a16(a.q4_src) && a16(a.q4_dst) && (a.sc_src.gpu_addr & 1u) == 0 && (a.sc_dst.gpu_addr & 1u) == 0 &&
                    (a.ids.gpu_addr & 3u) == 0,
                "head_q4_shortlist_build: misaligned views");
    QW4_REQUIRE(has(a.q4_src, head_q4_bytes(a.vocab, a.d)) && has(a.sc_src, head_q4_scale_bytes(a.vocab, a.d)) &&
                    has(a.ids, uint64_t(a.shortlist) * 4u) && has(a.q4_dst, head_q4_bytes(a.shortlist, a.d)) &&
                    has(a.sc_dst, head_q4_scale_bytes(a.shortlist, a.d)),
                "head_q4_shortlist_build: view too small");
    Qw4HeadQ4ShortlistParams p{a.vocab, a.shortlist, a.d, 0u};
    const std::array<BufferView, 5> bufs = {a.q4_src, a.sc_src, a.ids, a.q4_dst, a.sc_dst};
    encode(s, pipeline(Kernel::HeadQ4ShortlistBuild), ceil_div(a.shortlist, 8u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q4_shortlist_argmax(MetalCommandStream& s, const HeadQ4ShortlistArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "head_q4_shortlist_argmax: kernels not initialised");
    Kernel k1 = Kernel::Count;
    if (a.d == 512u) k1 = Kernel::HeadQ4ShortlistArgmaxStage1C1;
    else if (a.d == 1024u) k1 = Kernel::HeadQ4ShortlistArgmaxStage1C2;
    else if (a.d == 2048u) k1 = Kernel::HeadQ4ShortlistArgmaxStage1C4;
    QW4_REQUIRE(a.vocab > 0 && a.shortlist > 0 && a.shortlist <= a.vocab && k1 != Kernel::Count,
                "head_q4_shortlist_argmax: bad d / shortlist");
    const uint32_t nb = head_q4_blocks(a.shortlist);
    QW4_REQUIRE(a16(a.x) && a16(a.q4) && (a.scales.gpu_addr & 1u) == 0 && (a.ids.gpu_addr & 3u) == 0,
                "head_q4_shortlist_argmax: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.d) * 2u) && has(a.q4, head_q4_bytes(a.shortlist, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.shortlist, a.d)) && has(a.ids, uint64_t(a.shortlist) * 4u) &&
                    has(a.blk_val, uint64_t(nb) * 4u) && has(a.blk_id, uint64_t(nb) * 4u) && has(a.out_id, 4u) &&
                    has(a.out_val, 4u),
                "head_q4_shortlist_argmax: view too small");
    Qw4HeadQ4ShortlistParams p1{a.vocab, a.shortlist, a.d, nb};
    const std::array<BufferView, 6> b1 = {a.x, a.q4, a.scales, a.ids, a.blk_val, a.blk_id};
    encode(s, pipeline(k1), nb, 1, 1, 256, b1, p1);
    barrier(s);
    Qw4HeadQ4Params p2{a.vocab, a.d, a.d / 64u, nb};
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.out_id, a.out_val};
    encode(s, pipeline(Kernel::HeadQ4ArgmaxStage2), 1, 1, 1, 1024, b2, p2);
    return Status::Ok();
}

Status Qwen4Kernels::head_quantize_q4_g64_plain8(MetalCommandStream& s, const HeadQ4Plain8QuantArgs& a) const {
    QW4_REQUIRE(ready_, "head_quantize_q4_g64_plain8: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 64u) == 0,
                "head_quantize_q4_g64_plain8: d must be a multiple of 64");
    QW4_REQUIRE(a16(a.w_u8) && a16(a.q4) && (a.s_row.gpu_addr & 1u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "head_quantize_q4_g64_plain8: misaligned views");
    QW4_REQUIRE(has(a.w_u8, uint64_t(a.vocab) * a.d) && has(a.s_row, uint64_t(a.vocab) * 2u) &&
                    has(a.q4, head_q4_bytes(a.vocab, a.d)) && has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "head_quantize_q4_g64_plain8: view too small");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "head_quantize_q4_g64_plain8: too many groups for a 1D grid");
    Qw4HeadQ4Plain8Params p{a.vocab, a.d, a.d / 64u, a.unit};
    const std::array<BufferView, 4> bufs = {a.w_u8, a.s_row, a.q4, a.scales};
    encode(s, pipeline(Kernel::HeadQuantizeQ4G64Plain8), static_cast<uint32_t>((groups + 255u) / 256u), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q4_gemv(MetalCommandStream& s, const HeadQ4GemvArgs& a) const {
    QW4_REQUIRE(ready_, "head_q4_gemv: kernels not initialised");
    Kernel kg = Kernel::Count;
    if (a.d == 512u) kg = Kernel::HeadQ4GemvC1;
    else if (a.d == 1024u) kg = Kernel::HeadQ4GemvC2;
    else if (a.d == 2048u) kg = Kernel::HeadQ4GemvC4;
    QW4_REQUIRE(a.vocab > 0 && a.rows >= 1u && a.rows <= 7u && kg != Kernel::Count,
                "head_q4_gemv: rows must be 1..7 and d in {512, 1024, 2048}");
    QW4_REQUIRE(a16(a.x) && a16(a.q4) && (a.scales.gpu_addr & 1u) == 0 && (a.logits.gpu_addr & 3u) == 0,
                "head_q4_gemv: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.rows) * a.d * 2u) && has(a.q4, head_q4_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)) &&
                    has(a.logits, uint64_t(a.rows) * a.vocab * 4u),
                "head_q4_gemv: view too small");
    Qw4HeadQ4Params p{a.vocab, a.d, a.d / 64u, a.rows};
    const std::array<BufferView, 4> bufs = {a.x, a.q4, a.scales, a.logits};
    encode(s, pipeline(kg), head_q4_blocks(a.vocab), 1, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::logits_top16(MetalCommandStream& s, const LogitsTop16Args& a) const {
    QW4_REQUIRE(ready_, "logits_top16: kernels not initialised");
    QW4_REQUIRE(a.rows >= 1u && a.vocab > 0, "logits_top16: bad rows / vocab");
    const uint32_t nb = top16_blocks(a.vocab);
    QW4_REQUIRE(has(a.logits, uint64_t(a.rows) * a.vocab * 4u) &&
                    has(a.blk_val, uint64_t(a.rows) * nb * 16u * 4u) &&
                    has(a.blk_id, uint64_t(a.rows) * nb * 16u * 4u) &&
                    has(a.out_val, uint64_t(a.rows) * 16u * 4u) &&
                    has(a.out_id, uint64_t(a.rows) * 16u * 4u),
                "logits_top16: view too small");
    Qw4Top16Params p{a.vocab, a.rows, nb, 0u};
    const std::array<BufferView, 3> b1 = {a.logits, a.blk_val, a.blk_id};
    encode(s, pipeline(Kernel::LogitsTop16Stage1), nb, a.rows, 1, 256, b1, p);
    barrier(s);
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.out_val, a.out_id};
    encode(s, pipeline(Kernel::LogitsTop16Stage2), 1, a.rows, 1, 256, b2, p);
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_rope64(MetalCommandStream& s, const RmsNormRopeArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_rope64: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.head_dim >= QW4_ROT_DIM && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM,
                "rmsnorm_rope64: head_dim must be in [64, 256]");
    const uint32_t L = a.head_dim;
    const uint32_t xss = or_default(a.x_seg_stride, L), yss = or_default(a.y_seg_stride, L);
    const uint32_t xrs = or_default(a.x_row_stride, a.heads * xss), yrs = or_default(a.y_row_stride, a.heads * yss);
    const uint32_t wl = or_default(a.w_len, L);
    const uint32_t ps = or_default(a.pos_stride, a.rows);
    QW4_REQUIRE((wl % L) == 0 && has(a.w, uint64_t(wl) * 2u), "rmsnorm_rope64: bad w / w_len");
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, 0, 2) + span(a.heads, xss, L, 2)), "rmsnorm_rope64: x view too small");
    QW4_REQUIRE(has(a.y, span(a.rows, yrs, 0, 2) + span(a.heads, yss, L, 2)), "rmsnorm_rope64: y view too small");
    QW4_REQUIRE(has(a.positions, uint64_t(2u * ps + a.rows) * 4u) && has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "rmsnorm_rope64: positions / inv_freq view too small");
    QW4_REQUIRE(!overlaps(a.x, a.y) || (a.x.gpu_addr == a.y.gpu_addr && xss == yss && xrs == yrs),
                "rmsnorm_rope64: y must not overlap x unless it is exactly x (same strides)");
    if (!opts_.m5_fuse_norm_rope) {
        // DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE=1: the M4 sequence.
        RmsNormArgs n{};
        n.x = a.x; n.w = a.w; n.y = a.y; n.rows = a.rows; n.n_seg = a.heads; n.seg_len = L; n.x_row_stride = xrs;
        n.x_seg_stride = xss; n.y_row_stride = yrs; n.y_seg_stride = yss; n.w_len = wl; n.add_one = a.add_one;
        n.eps = a.eps;
        QW4_TRY(rmsnorm(s, n));
        barrier(s);
        RopeArgs ro{};
        ro.x = a.y; ro.positions = a.positions; ro.inv_freq = a.inv_freq; ro.y = a.y; ro.rows = a.rows;
        ro.heads = a.heads; ro.head_dim = L; ro.x_row_stride = yrs; ro.x_head_stride = yss; ro.y_row_stride = yrs;
        ro.y_head_stride = yss; ro.pos_stride = ps; ro.sec_h = a.sec_h; ro.sec_w = a.sec_w;
        return rope64(s, ro);
    }
    Qw4RmsNormRopeParams p{a.rows, a.heads, L, xrs, xss, yrs, yss, wl, a.add_one ? 1u : 0u, a.eps, ps, a.sec_h,
                           a.sec_w, 0, 0, 0};
    const std::array<BufferView, 5> bufs = {a.x, a.w, a.positions, a.inv_freq, a.y};
    encode(s, pipeline(Kernel::RmsNormRope64), a.heads, a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_compress_batch(MetalCommandStream& s, const QsaCompressBatchArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_compress_batch: kernels not initialised");
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH && a.rows > 0, "qsa_compress_batch: batch must be 1..16");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4QsaBatchSlot)), "qsa_compress_batch: slots too small");
    QW4_REQUIRE(has(a.w_norm, QW4_QSA_DIM * 2u) && has(a.inv_freq, QW4_ROT_PAIRS * 4u),
                "qsa_compress_batch: w_norm / inv_freq view too small");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(ks >= QW4_QSA_DIM, "qsa_compress_batch: k_stride smaller than 128");
    Qw4QsaBatchParams p{a.batch, a.rows, ks, a.eps};
    const std::array<BufferView, 3> bufs = {a.slots, a.w_norm, a.inv_freq};
    // A slot completes at most floor((lpos0 % 4 + rows) / 4) <= (rows + 3) / 4 groups.
    encode(s, pipeline(Kernel::QsaCompressBatch), (a.rows + QW4_QSA_RATIO - 1u) / QW4_QSA_RATIO, a.batch, 1,
           QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_tail_commit_batch(MetalCommandStream& s, const QsaTailCommitBatchArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_tail_commit_batch: kernels not initialised");
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH && a.rows > 0, "qsa_tail_commit_batch: batch must be 1..16");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4QsaBatchSlot)), "qsa_tail_commit_batch: slots too small");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(ks >= QW4_QSA_DIM, "qsa_tail_commit_batch: k_stride smaller than 128");
    Qw4QsaBatchParams p{a.batch, a.rows, ks, 0.0f};
    const std::array<BufferView, 1> bufs = {a.slots};
    encode(s, pipeline(Kernel::QsaTailCommitBatch), a.batch, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

namespace {

// Layer-strided views: base + l * stride for layers 0..n-1 must fit the view; in/out either disjoint or the very
// same view (identical per-layer offsets).
inline bool layered_fits(const BufferView& v, uint32_t layers, uint64_t stride, uint64_t bytes) noexcept {
    return has(v, uint64_t(layers - 1u) * stride + bytes);
}

inline bool same_or_disjoint(const BufferView& a, const BufferView& b) noexcept {
    return !overlaps(a, b) || a.gpu_addr == b.gpu_addr;
}

} // namespace

Status Qwen4Kernels::gdn_replay_all(MetalCommandStream& s, const GdnReplayAllArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_replay_all: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.layers > 0 && a.accepted > 0, "gdn_replay_all: layers / accepted must be > 0");
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint64_t sls = a.state_layer_stride != 0u ? a.state_layer_stride : sbytes;
    const uint64_t tls = a.tape_layer_stride;
    QW4_REQUIRE((trb % 4u) == 0 && (sls % 4u) == 0 && sls >= sbytes && sls <= 0xFFFFFFFFull,
                "gdn_replay_all: bad strides");
    QW4_REQUIRE(a.layers == 1 || (tls >= uint64_t(a.accepted) * trb && (tls % 4u) == 0),
                "gdn_replay_all: bad tape_layer_stride");
    QW4_REQUIRE(layered_fits(a.tape, a.layers, tls, uint64_t(a.accepted) * trb), "gdn_replay_all: tape view too small");
    QW4_REQUIRE(layered_fits(a.state_in, a.layers, sls, sbytes) && layered_fits(a.state_out, a.layers, sls, sbytes),
                "gdn_replay_all: state views too small");
    QW4_REQUIRE(same_or_disjoint(a.state_in, a.state_out), "gdn_replay_all: state_out must be state_in or disjoint");
    if (!opts_.m5_replay_all) {
        for (uint32_t l = 0; l < a.layers; ++l) { // DYNAMO_NO_QW4_M5_REPLAY_ALL=1: per-layer M4 calls
            GdnReplayArgs r{};
            r.tape = a.tape.slice(uint64_t(l) * tls, uint64_t(a.accepted) * trb);
            r.state_in = a.state_in.slice(uint64_t(l) * sls, sbytes);
            r.state_out = a.state_out.slice(uint64_t(l) * sls, sbytes);
            r.accepted = a.accepted; r.hv = a.hv; r.hk = a.hk; r.tape_row_bytes = trb;
            QW4_TRY(gdn_replay(s, r));
        }
        return Status::Ok();
    }
    Qw4GdnReplayAllParams p{a.accepted, a.hv, a.hk, trb, a.layers, static_cast<uint32_t>(tls),
                            static_cast<uint32_t>(sls), 0};
    const std::array<BufferView, 3> bufs = {a.tape, a.state_in, a.state_out};
    encode(s, pipeline(Kernel::GdnReplayAll), 4, a.hv, a.layers, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ring_commit_all(MetalCommandStream& s, const RingCommitAllArgs& a) const {
    QW4_REQUIRE(ready_, "ring_commit_all: kernels not initialised");
    QW4_REQUIRE(a.layers > 0 && a.lags > 0 && a.channels > 0 && a.accepted > 0, "ring_commit_all: bad shape");
    QW4_REQUIRE((a.src_row_bytes % 2u) == 0 && (a.src_off_bytes % 2u) == 0 && (a.rows_layer_stride % 2u) == 0,
                "ring_commit_all: source rows must be 2-byte aligned");
    const uint64_t sbytes = uint64_t(a.lags) * a.channels * 2u;
    const uint64_t sls = a.state_layer_stride != 0u ? a.state_layer_stride : sbytes;
    QW4_REQUIRE(sls >= sbytes && (sls % 2u) == 0 && sls <= 0xFFFFFFFFull, "ring_commit_all: bad state_layer_stride");
    const uint64_t rbytes = uint64_t(a.accepted - 1u) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u;
    QW4_REQUIRE(layered_fits(a.old_state, a.layers, sls, sbytes) && layered_fits(a.new_state, a.layers, sls, sbytes),
                "ring_commit_all: state view too small");
    QW4_REQUIRE(layered_fits(a.rows, a.layers, a.rows_layer_stride, rbytes), "ring_commit_all: rows view too small");
    QW4_REQUIRE(!overlaps(a.old_state, a.new_state), "ring_commit_all: new_state must not alias old_state");
    if (!opts_.m5_replay_all) {
        for (uint32_t l = 0; l < a.layers; ++l) {
            RingCommitArgs r{};
            r.old_state = a.old_state.slice(uint64_t(l) * sls, sbytes);
            r.rows = a.rows.slice(uint64_t(l) * a.rows_layer_stride, rbytes);
            r.new_state = a.new_state.slice(uint64_t(l) * sls, sbytes);
            r.lags = a.lags; r.channels = a.channels; r.accepted = a.accepted; r.src_row_bytes = a.src_row_bytes;
            r.src_off_bytes = a.src_off_bytes;
            QW4_TRY(ring_commit(s, r));
        }
        return Status::Ok();
    }
    Qw4RingCommitAllParams p{a.lags, a.channels, a.accepted, a.src_row_bytes, a.src_off_bytes, a.layers,
                             static_cast<uint32_t>(sls), a.rows_layer_stride};
    const std::array<BufferView, 3> bufs = {a.old_state, a.rows, a.new_state};
    encode(s, pipeline(Kernel::RingCommitAll), ceil_div(a.channels, 256u), a.lags, a.layers, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_tail_commit_all(MetalCommandStream& s, const QsaTailCommitAllArgs& a) const {
    QW4_REQUIRE(ready_, "qsa_tail_commit_all: kernels not initialised");
    QW4_REQUIRE(a.layers > 0 && a.accepted > 0, "qsa_tail_commit_all: layers / accepted must be > 0");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    const uint64_t tbytes = uint64_t(QW4_QSA_RATIO) * QW4_QSA_DIM * 2u;
    const uint32_t tls = or_default(a.tail_layer_stride, static_cast<uint32_t>(tbytes));
    QW4_REQUIRE(ks >= QW4_QSA_DIM && tls >= tbytes && (tls % 2u) == 0 && (a.k_layer_stride % 2u) == 0,
                "qsa_tail_commit_all: bad strides");
    const uint64_t kbytes = span(a.accepted, ks, QW4_QSA_DIM, 2);
    QW4_REQUIRE(layered_fits(a.k_rows, a.layers, a.k_layer_stride, kbytes) &&
                    layered_fits(a.tail, a.layers, tls, tbytes),
                "qsa_tail_commit_all: view too small");
    if (!opts_.m5_replay_all) {
        for (uint32_t l = 0; l < a.layers; ++l) {
            QsaTailCommitArgs t{};
            t.k_rows = a.k_rows.slice(uint64_t(l) * a.k_layer_stride, kbytes);
            t.tail = a.tail.slice(uint64_t(l) * tls, tbytes);
            t.pos0 = a.pos0; t.accepted = a.accepted; t.k_stride = ks; t.pos_offset = a.pos_offset;
            QW4_TRY(qsa_tail_commit(s, t));
        }
        return Status::Ok();
    }
    Qw4QsaTailAllParams p{a.pos0, a.accepted, ks, a.pos_offset, a.layers, a.k_layer_stride, tls, 0};
    const std::array<BufferView, 2> bufs = {a.k_rows, a.tail};
    encode(s, pipeline(Kernel::QsaTailCommitAll), a.layers, 1, 1, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// P6 Phase C: DynamoQ rows-exact routed MoE
// ---------------------------------------------------------------------------------------------------------
namespace {

Qw4DqMoeParams dq_moe_params(const DqMoeArgs& a, bool direct128 = true) {
    Qw4DqMoeParams p{};
    p.rows = a.rows;
    p.top_k = a.top_k;
    p.d_model = a.d_model;
    p.d_ff = a.d_ff;
    p.x_stride = or_default(a.x_stride, a.d_model);
    p.n_pairs = a.rows * a.top_k;
    p.sign_mode = a.sign_mode;
    p.seed_lo = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(a.seed >> 32);
    p.n_experts = a.n_experts;
    // Work assignment (results identical either way): one threadgroup per pair (P <= 128 when direct128, else 64),
    // qw4_dq_moe_plan expert groups above.
    const uint32_t P = a.rows * a.top_k;
    const uint32_t max_direct = direct128 ? QW4_DQ_MOE_DIRECT_MAX_PAIRS : 64u;
    const bool force_direct = (a.flags & QW4_DQ_MOE_FLAG_FORCE_DIRECT) != 0u;
    const bool use_plan = !force_direct && ((a.flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u ||
                                            (P > max_direct && a.plan.valid()));
    p.flags = (a.flags & QW4_DQ_MOE_FLAG_NO_WHT) | (use_plan ? QW4_DQ_MOE_FLAG_USE_PLAN : 0u);
    return p;
}

// Mirrors qw4_dq_lg / qw4_dq_dn_rows_per_tg (qw4_dq_moe.metal): (threads / 32) x (32 / LG) rows, one per slot.
uint32_t dq_dn_rows_per_tg(uint32_t bits, uint32_t k, uint32_t threads) {
    const uint32_t cpr = k * bits / 8u / 16u;
    uint32_t lg = QW4_DQ_MOE_LG_MAX;
    while (lg > cpr && lg > 1u) lg >>= 1;
    return (threads / 32u) * (32u / lg);
}

// Threadgroup width: `want` (1024: one row per slot, one pass) unless the pipeline cannot run it -> 512 -> 256 -> 0.
uint32_t dq_pick_threads(const MetalPipeline& pso, uint32_t want) {
    const uint32_t mt = pso.max_threads_per_threadgroup;
    return mt >= want ? want : (mt >= 512u ? 512u : (mt >= 256u ? 256u : 0u));
}
uint32_t dq_gu_threads(const MetalPipeline& pso) { return dq_pick_threads(pso, QW4_DQ_MOE_GU_THREADS); }
uint32_t dq_dn_threads(const MetalPipeline& pso) { return dq_pick_threads(pso, QW4_DQ_MOE_DN_THREADS); }

} // namespace

Status Qwen4Kernels::dq_moe_check(const DqMoeArgs& a) const {
    QW4_REQUIRE(ready_, "dq_moe: kernels not initialised");
    const uint32_t P = a.rows * a.top_k;
    QW4_REQUIRE(a.rows >= 1u && a.top_k >= 1u && P <= QW4_DQ_MOE_MAX_PAIRS, "dq_moe: rows * top_k must be 1..128");
    QW4_REQUIRE(a.d_model > 0 && a.d_ff > 0 && (a.d_model % 128u) == 0 && (a.d_ff % 128u) == 0,
                "dq_moe: d_model and d_ff must be multiples of 128");
    const uint32_t xs = or_default(a.x_stride, a.d_model);
    QW4_REQUIRE(xs >= a.d_model && (xs % 4u) == 0, "dq_moe: x_stride must be >= d_model and a multiple of 4");
    QW4_REQUIRE(a.n_experts > 0 && a.n_experts <= (1u << 20) && a.sign_mode <= 2u, "dq_moe: bad n_experts / sign_mode");
    QW4_REQUIRE((a.flags & ~(QW4_DQ_MOE_FLAG_NO_WHT | QW4_DQ_MOE_FLAG_USE_PLAN | QW4_DQ_MOE_FLAG_FORCE_DIRECT)) == 0u &&
                    !((a.flags & QW4_DQ_MOE_FLAG_USE_PLAN) && (a.flags & QW4_DQ_MOE_FLAG_FORCE_DIRECT)),
                "dq_moe: bad flags");
    const uint32_t mgu = a.bucket_mask_gu != 0u ? a.bucket_mask_gu : a.bucket_mask;
    const uint32_t mdn = a.bucket_mask_dn != 0u ? a.bucket_mask_dn : a.bucket_mask;
    QW4_REQUIRE((mgu & ~7u) == 0 && mgu != 0u && (mdn & ~7u) == 0 && mdn != 0u, "dq_moe: bad bucket mask");
    QW4_REQUIRE(has(a.refs, uint64_t(a.n_experts) * sizeof(Qw4DqExpertRef)) && (a.refs.gpu_addr & 7u) == 0,
                "dq_moe: refs view too small / misaligned");
    QW4_REQUIRE(has(a.ids, uint64_t(P) * 4u) && has(a.weights, uint64_t(P) * 2u), "dq_moe: ids / weights view too small");
    QW4_REQUIRE(has(a.xt, span(a.rows, xs, a.d_model, 4)) && a16(a.xt), "dq_moe: x~ view too small / misaligned");
    const bool use_plan = (dq_moe_params(a, opts_.p6c_dq_moe_direct128).flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u;
    QW4_REQUIRE(!use_plan || (has(a.plan, QW4_DQ_PLAN_BYTES) && a16(a.plan)), "dq_moe: plan view too small / misaligned");
    QW4_REQUIRE(has(a.ht, uint64_t(P) * a.d_ff * 4u) && a16(a.ht), "dq_moe: h~ view too small / misaligned");
    QW4_REQUIRE(has(a.ye, uint64_t(P) * a.d_model * 2u), "dq_moe: y_e view too small");
    QW4_REQUIRE(a.sign_mode != 1u || has(a.sign_bits, a.d_ff / 8u), "dq_moe: sign_mode 1 needs sign_bits");
    QW4_REQUIRE(!overlaps(a.ht, a.xt) && !overlaps(a.ye, a.ht) && (!use_plan || !overlaps(a.plan, a.ht)),
                "dq_moe: workspaces must not overlap");
    return Status::Ok();
}

Status Qwen4Kernels::dq_moe_plan(MetalCommandStream& s, const DqMoeArgs& a) const {
    QW4_TRY(dq_moe_check(a));
    QW4_REQUIRE(has(a.plan, QW4_DQ_PLAN_BYTES) && a16(a.plan) && !overlaps(a.plan, a.ht),
                "dq_moe_plan: plan view too small / misaligned / overlaps h~");
    const Qw4DqMoeParams p = dq_moe_params(a, opts_.p6c_dq_moe_direct128);
    const std::array<BufferView, 3> bufs = {a.ids, a.refs, a.plan};
    encode(s, pipeline(Kernel::DqMoePlan), 1, 1, 1, 32, bufs, p);
    return Status::Ok();
}

// Direct dispatches: grid.y = P (P pairs, or at most P plan groups); threadgroups without work exit on entry.
Status Qwen4Kernels::dq_moe_gate_up(MetalCommandStream& s, const DqMoeArgs& a) const {
    QW4_TRY(dq_moe_check(a));
    const Qw4DqMoeParams p = dq_moe_params(a, opts_.p6c_dq_moe_direct128);
    const bool use_plan = (p.flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u;
    const Kernel ks[QW4_DQ_MOE_BUCKETS] = {Kernel::DqMoeGateUpI8, Kernel::DqMoeGateUpI4, Kernel::DqMoeGateUpI2};
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.refs;
    const std::array<BufferView, 6> bufs = {a.refs, a.xt, use_plan ? a.plan : a.refs, a.ht, sb, a.ids};
    const uint32_t P = a.rows * a.top_k;
    const uint32_t mgu = a.bucket_mask_gu != 0u ? a.bucket_mask_gu : a.bucket_mask;
    const uint32_t gx = a.d_ff / QW4_DQ_MOE_BLOCK;
    for (uint32_t b = 0; b < QW4_DQ_MOE_BUCKETS; ++b) {
        if ((mgu & (1u << b)) == 0u) continue;
        const MetalPipeline& pso = pipeline(ks[b]);
        const uint32_t threads = dq_gu_threads(pso);
        QW4_REQUIRE(threads >= QW4_DQ_MOE_GU_MIN_THREADS, "dq_moe_gate_up: pipeline < 256 threads");
        encode(s, pso, gx, P, 1, threads, bufs, p);
    }
    return Status::Ok();
}

uint32_t Qwen4Kernels::dq_moe_gate_up_threads() const noexcept {
    return ready_ ? dq_gu_threads(pipeline(Kernel::DqMoeGateUpI4)) : 0u;
}

Status Qwen4Kernels::dq_moe_down(MetalCommandStream& s, const DqMoeArgs& a) const {
    QW4_TRY(dq_moe_check(a));
    const Qw4DqMoeParams p = dq_moe_params(a, opts_.p6c_dq_moe_direct128);
    const bool use_plan = (p.flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u;
    const Kernel ks[QW4_DQ_MOE_BUCKETS] = {Kernel::DqMoeDownI8, Kernel::DqMoeDownI4, Kernel::DqMoeDownI2};
    const uint32_t bits_of[QW4_DQ_MOE_BUCKETS] = {8u, 4u, 2u};
    const std::array<BufferView, 6> bufs = {a.refs, a.ht, use_plan ? a.plan : a.refs, a.weights, a.ye, a.ids};
    const uint32_t P = a.rows * a.top_k;
    const uint32_t mdn = a.bucket_mask_dn != 0u ? a.bucket_mask_dn : a.bucket_mask;
    for (uint32_t b = 0; b < QW4_DQ_MOE_BUCKETS; ++b) {
        if ((mdn & (1u << b)) == 0u) continue;
        const MetalPipeline& pso = pipeline(ks[b]);
        const uint32_t threads = dq_dn_threads(pso);
        QW4_REQUIRE(threads >= QW4_DQ_MOE_DN_MIN_THREADS, "dq_moe_down: pipeline < 256 threads");
        const uint32_t rpt = dq_dn_rows_per_tg(bits_of[b], a.d_ff, threads);
        encode(s, pso, ceil_div(a.d_model, rpt), P, 1, threads, bufs, p);
    }
    return Status::Ok();
}

// Decode / verify (P <= 64): gate_up | barrier | down — two direct dispatches, one barrier.
// Batched decode (P > 64, plan view given): plan | barrier | gate_up | barrier | down.
Status Qwen4Kernels::dq_moe(MetalCommandStream& s, const DqMoeArgs& a) const {
    QW4_TRY(dq_moe_check(a));
    if ((dq_moe_params(a, opts_.p6c_dq_moe_direct128).flags & QW4_DQ_MOE_FLAG_USE_PLAN) != 0u) {
        QW4_TRY(dq_moe_plan(s, a));
        barrier(s);
    }
    QW4_TRY(dq_moe_gate_up(s, a));
    barrier(s);
    return dq_moe_down(s, a);
}

Status Qwen4Kernels::dq_head_quantize_q4_g64(MetalCommandStream& s, const DqHeadQ4QuantArgs& a) const {
    QW4_REQUIRE(ready_, "dq_head_quantize_q4_g64: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 128u) == 0 && (a.group_size == 64u || a.group_size == 128u),
                "dq_head_quantize_q4_g64: d % 128 == 0 and group_size in {64, 128} required");
    QW4_REQUIRE(a16(a.q) && a16(a.q4) && (a.s.gpu_addr & 1u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "dq_head_quantize_q4_g64: misaligned views");
    QW4_REQUIRE(has(a.q, uint64_t(a.vocab) * a.d) && has(a.s, uint64_t(a.vocab) * (a.d / a.group_size) * 2u) &&
                    has(a.q4, head_q4_bytes(a.vocab, a.d)) && has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "dq_head_quantize_q4_g64: view too small");
    if (a.err.valid()) {
        QW4_REQUIRE(has(a.err, uint64_t(a.vocab) * 4u), "dq_head_quantize_q4_g64: err view too small");
    }
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "dq_head_quantize_q4_g64: too many groups for a 1D grid");
    Qw4DqHeadQ4Params p{
        a.vocab,
        a.d,
        a.d / 64u,
        a.group_size,
        a.scale_bf16 ? 1u : 0u,
        static_cast<float>((double(a.d) / 128.0 + 16.0) * 0x1p-24 * 1.0625),
        static_cast<float>((double(a.d) + 32.0) * 0x1p-24 * 1.0625),
        0u,
    };
    const std::array<BufferView, 4> bufs = {a.q, a.s, a.q4, a.scales};
    encode(s, pipeline(Kernel::DqHeadQuantizeQ4G64I8), static_cast<uint32_t>((groups + 255u) / 256u), 1, 1, 256, bufs,
           p);
    if (a.err.valid()) {
        barrier(s);
        const std::array<BufferView, 5> ebufs = {a.q, a.s, a.q4, a.scales, a.err};
        encode(s, pipeline(Kernel::DqHeadQ4ErrI8), ceil_div(a.vocab, 8u), 1, 1, 256, ebufs, p);
    }
    return Status::Ok();
}

Status Qwen4Kernels::dq_head_screen_argmax(MetalCommandStream& s, const DqHeadScreenArgs& a) const {
    QW4_REQUIRE(ready_, "dq_head_screen_argmax: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && (a.group_size == 64u || a.group_size == 128u),
                "dq_head_screen_argmax: bad vocab / group_size");
    Kernel ks = Kernel::Count;
    if (a.d == 512u) {
        ks = Kernel::DqHeadScreenQ4C1;
    } else if (a.d == 1024u) {
        ks = Kernel::DqHeadScreenQ4C2;
    } else if (a.d == 2048u) {
        ks = Kernel::DqHeadScreenQ4C4;
    }
    QW4_REQUIRE(ks != Kernel::Count, "dq_head_screen_argmax: d must be 512, 1024 or 2048");
    const uint32_t nb = head_screen_blocks(a.vocab);
    QW4_REQUIRE(a16(a.xt) && a16(a.wq) && a16(a.q4) && (a.ws.gpu_addr & 1u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "dq_head_screen_argmax: misaligned views");
    QW4_REQUIRE(has(a.xt, uint64_t(a.d) * 4u) && has(a.wq, uint64_t(a.vocab) * a.d) &&
                    has(a.ws, uint64_t(a.vocab) * (a.d / a.group_size) * 2u) &&
                    has(a.q4, head_q4_bytes(a.vocab, a.d)) && has(a.scales, head_q4_scale_bytes(a.vocab, a.d)) &&
                    has(a.err, uint64_t(a.vocab) * 4u) && has(a.hi, uint64_t(a.vocab) * 4u) &&
                    has(a.blk, uint64_t(nb) * 4u),
                "dq_head_screen_argmax: screen views too small");
    QW4_REQUIRE(has(a.cand, uint64_t(kHeadScreenChunks) * kHeadScreenCap * 4u) &&
                    has(a.ccnt, kHeadScreenChunks * 4u) && has(a.list, kHeadScreenCap * 4u) && has(a.hdr, 16u) &&
                    has(a.indirect, 12u) && has(a.z, uint64_t(a.vocab) * 4u) && has(a.out_id, 4u) &&
                    has(a.out_val, 4u) && has(a.out_info, 8u),
                "dq_head_screen_argmax: candidate / output views too small");
    const bool ff = a.force_fallback || !opts_.p6f_dq_head_screen;
    Qw4HeadScreenParams p{a.vocab, a.d, kHeadScreenCap, nb, kHeadScreenChunks, ff ? 1u : 0u, 0, 0};
    const std::array<BufferView, 6> sb = {a.xt, a.q4, a.scales, a.err, a.hi, a.blk};
    encode(s, pipeline(ks), nb, 1, 1, 256, sb, p);
    barrier(s);
    const std::array<BufferView, 4> cb = {a.hi, a.blk, a.cand, a.ccnt};
    encode(s, pipeline(Kernel::HeadScreenCollect), kHeadScreenChunks, 1, 1, 256, cb, p);
    barrier(s);
    const std::array<BufferView, 5> mb = {a.cand, a.ccnt, a.list, a.hdr, a.indirect};
    encode(s, pipeline(Kernel::HeadScreenCompact), 1, 1, 1, 64, mb, p);
    barrier(s);
    Qw4DqHeadQ4Params gp{a.vocab, a.d, a.d / 64u, a.group_size, a.scale_bf16 ? 1u : 0u, 0.0f, 0.0f, 0u};
    const std::array<BufferView, 6> gb = {a.xt, a.wq, a.ws, a.list, a.hdr, a.z};
    s.dispatch_threadgroups_indirect(pipeline(Kernel::DqHeadGatherI8), a.indirect.gpu_addr, 64, 1, 1, gb.data(),
                                     static_cast<uint32_t>(gb.size()), &gp, static_cast<uint32_t>(sizeof(gp)), 0);
    barrier(s);
    const std::array<BufferView, 6> ab = {a.z, a.list, a.hdr, a.out_id, a.out_val, a.out_info};
    encode(s, pipeline(Kernel::HeadArgmax), 1, 1, 1, 1024, ab, p);
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_gated_wht128(MetalCommandStream& s, const RmsNormGatedWhtArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_gated_wht128: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.heads > 0 && a.sign_mode <= 2u, "rmsnorm_gated_wht128: bad rows / heads / sign_mode");
    const uint32_t w = a.heads * 128u;
    const uint32_t xrs = or_default(a.x_row_stride, w);
    const uint32_t zrs = or_default(a.z_row_stride, w);
    const uint32_t os = or_default(a.out_stride, w);
    const uint32_t osz = a.out_bf16 ? 2u : 4u;
    QW4_REQUIRE(xrs >= w && zrs >= w && os >= w && (os % 4u) == 0, "rmsnorm_gated_wht128: bad strides");
    QW4_REQUIRE(has(a.x, span(a.rows, xrs, w, 2)) && has(a.z, span(a.rows, zrs, w, 2)) &&
                    has(a.w, 128u * 2u) && has(a.out, span(a.rows, os, w, osz)),
                "rmsnorm_gated_wht128: view too small");
    QW4_REQUIRE(a.sign_mode != 1u || has(a.sign_bits, (w / 32u) * 4u), "rmsnorm_gated_wht128: sign_bits too small");
    Qw4GatedNormWhtParams p{};
    p.rows = a.rows; p.heads = a.heads; p.x_row_stride = xrs; p.z_row_stride = zrs; p.out_stride = os;
    p.sign_mode = a.sign_mode; p.seed_lo = static_cast<uint32_t>(a.seed);
    p.seed_hi = static_cast<uint32_t>(a.seed >> 32); p.flags = a.out_bf16 ? 1u : 0u; p.eps = a.eps;
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.w;
    const std::array<BufferView, 5> bufs = {a.x, a.z, a.w, sb, a.out};
    if (rmsnorm_gated_wht128_uses_p6o(a)) {  // P6o (rows <= 8): 2 heads / threadgroup + 8-byte vector loads (0-bit)
        encode(s, p6o_gnw_, ceil_div(a.heads, kP6oGnwHeads), a.rows, 1u, 32u * kP6oGnwHeads, bufs, p);
        return Status::Ok();
    }
    encode(s, pipeline(Kernel::RmsNormGatedWht128), a.heads, a.rows, 1u, 32u, bufs, p);
    return Status::Ok();
}

// ---- P6o p6o_hc_decode routing queries (mirror the dispatchers above; validation stays in the dispatchers) ----
bool Qwen4Kernels::hc_read_uses_p6o(const HcReadArgs& a) const noexcept {
    const uint64_t W = uint64_t(a.hc_count) * a.d_model;
    return ready_ && p6o_hc_ok_ && opts_.p6o_hc_decode && opts_.p6m_hc_opt && opts_.m4_hc_fuse && a.rows >= 1u &&
           a.rows <= 8u && a.hc_count >= 1u && a.hc_count <= 8u && a.rank > 0u && (a.rank % 8u) == 0 && (W % 8u) == 0 &&
           W <= 0xFFFFFFFFull && a16(a.normed) && a16(a.w_down) && has(a.normed, uint64_t(a.rows) * W * 2u) &&
           has(a.w_down, uint64_t(a.rank) * W * 2u) &&
           (!a.has_inj || (a16(a.w_inj) && has(a.w_inj, uint64_t(a.hc_count) * W * 2u)));
}

bool Qwen4Kernels::hc_up_mix_uses_p6o(const HcUpMixArgs& a) const noexcept {
    const uint32_t as = or_default(a.a_stride, a.rank);
    return ready_ && p6o_hc_ok_ && opts_.p6o_hc_decode && opts_.p6m_hc_opt && a.rows >= 1u && a.rows <= 8u &&
           a.hc_count == 4u && a.rank == 256u && a.d_model > 0u && (as % 8u) == 0 && a16(a.a) && a16(a.w_up);
}

bool Qwen4Kernels::rmsnorm_gated_wht128_uses_p6o(const RmsNormGatedWhtArgs& a) const noexcept {
    const uint32_t w = a.heads * 128u;
    const uint32_t xrs = or_default(a.x_row_stride, w);
    const uint32_t zrs = or_default(a.z_row_stride, w);
    return ready_ && p6o_gnw_ok_ && opts_.p6o_hc_decode && a.rows <= 8u && (xrs % 4u) == 0 && (zrs % 4u) == 0 &&
           (a.x.gpu_addr & 7u) == 0 && (a.z.gpu_addr & 7u) == 0 && (a.w.gpu_addr & 7u) == 0;
}

Status Qwen4Kernels::swiglu_wht128(MetalCommandStream& s, const SwigluWhtArgs& a) const {
    QW4_REQUIRE(ready_, "swiglu_wht128: kernels not initialised");
    QW4_REQUIRE(a.rows > 0 && a.n > 0 && (a.n % 128u) == 0 && a.sign_mode <= 2u,
                "swiglu_wht128: bad rows / n / sign_mode");
    const uint32_t gs = or_default(a.g_stride, a.n);
    const uint32_t us = or_default(a.u_stride, a.n);
    const uint32_t os = or_default(a.out_stride, a.n);
    const uint32_t osz = a.out_bf16 ? 2u : 4u;
    QW4_REQUIRE(gs >= a.n && us >= a.n && os >= a.n && (os % 4u) == 0, "swiglu_wht128: bad strides");
    QW4_REQUIRE(has(a.g, span(a.rows, gs, a.n, 2)) && has(a.u, span(a.rows, us, a.n, 2)) &&
                    has(a.out, span(a.rows, os, a.n, osz)),
                "swiglu_wht128: view too small");
    QW4_REQUIRE(a.sign_mode != 1u || has(a.sign_bits, (a.n / 32u) * 4u), "swiglu_wht128: sign_bits too small");
    Qw4SwigluWhtParams p{};
    p.rows = a.rows; p.n = a.n; p.g_stride = gs; p.u_stride = us; p.out_stride = os;
    p.sign_mode = a.sign_mode; p.seed_lo = static_cast<uint32_t>(a.seed);
    p.seed_hi = static_cast<uint32_t>(a.seed >> 32); p.flags = a.out_bf16 ? 1u : 0u;
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.g;
    const std::array<BufferView, 4> bufs = {a.g, a.u, sb, a.out};
    encode(s, pipeline(Kernel::SwigluWht128), a.n / 128u, a.rows, 1u, 32u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::dq_moe_down_combine(MetalCommandStream& s, const DqMoeDownCombineArgs& a) const {
    QW4_REQUIRE(ready_, "dq_moe_down_combine: kernels not initialised");
    QW4_REQUIRE(a.bits == 8u || a.bits == 4u || (a.bits == 2u && dq_moe_i2_uses_p6r()),
                "dq_moe_down_combine: bits must be 8 | 4 (2 needs the P6R route; DYNAMO_NO_P6R_MOE_I2_OPT unset)");
    const uint32_t sh_bits = a.sh_bits != 0u ? a.sh_bits : a.bits;
    QW4_REQUIRE(!a.has_shared_dq || sh_bits == a.bits ||
                    (a.bits == 2u && (sh_bits == 2u || sh_bits == 4u || sh_bits == 8u)),
                "dq_moe_down_combine: sh_bits may differ from bits only for INT2 (2 | 4 | 8)");
    const uint32_t P = a.rows * a.top_k;
    QW4_REQUIRE(a.rows >= 1u && a.top_k >= 1u && a.top_k <= 16u && P <= QW4_DQ_MOE_MAX_PAIRS,
                "dq_moe_down_combine: rows * top_k must be 1..128");
    QW4_REQUIRE(a.d_model > 0 && a.d_ff > 0 && (a.d_model % 8u) == 0 && (a.d_ff % 128u) == 0,
                "dq_moe_down_combine: bad d_model / d_ff");
    QW4_REQUIRE(a.n_experts > 0 && a.n_experts <= (1u << 20), "dq_moe_down_combine: bad n_experts");
    QW4_REQUIRE(!(a.has_shared_buf && a.has_shared_dq),
                "dq_moe_down_combine: has_shared_buf and has_shared_dq are mutually exclusive");
    const uint32_t os = or_default(a.out_stride, a.d_model);
    const uint32_t ss = or_default(a.shared_stride, a.d_model);
    const uint32_t gs = or_default(a.gate_stride, 1u);
    const uint32_t hcrs = or_default(a.hc_row_stride, a.hc_count * a.d_model);
    const uint32_t injs = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(os >= a.d_model && ss >= a.d_model && gs >= 1u, "dq_moe_down_combine: bad strides");
    QW4_REQUIRE(has(a.refs, uint64_t(a.n_experts) * sizeof(Qw4DqExpertRef)) && (a.refs.gpu_addr & 7u) == 0,
                "dq_moe_down_combine: refs view too small / misaligned");
    QW4_REQUIRE(has(a.ht, uint64_t(P) * a.d_ff * 4u) && a16(a.ht),
                "dq_moe_down_combine: ht view too small / misaligned");
    QW4_REQUIRE(has(a.ids, uint64_t(P) * 4u) && has(a.weights, uint64_t(P) * 2u),
                "dq_moe_down_combine: ids / weights view too small");
    QW4_REQUIRE(has(a.out, span(a.rows, os, a.d_model, 2)), "dq_moe_down_combine: out view too small");

    auto lg_of = [](uint32_t b, uint32_t k) {
        const uint32_t cpr = k * b / 8u / 16u;
        uint32_t l = QW4_DQ_MOE_LG_MAX;
        while (l > cpr && l > 1u) l >>= 1;
        return l;
    };
    const uint32_t lg = lg_of(a.bits, a.d_ff);
    if (a.has_shared_buf) {
        QW4_REQUIRE(has(a.shared, span(a.rows, ss, a.d_model, 2)) && has(a.shared_gate, span(a.rows, gs, 1u, 2)),
                    "dq_moe_down_combine: shared / gate view too small");
    } else if (a.has_shared_dq) {
        QW4_REQUIRE(a.sh_d_ff > 0 && (a.sh_d_ff % 128u) == 0 && (a.sh_group == 64u || a.sh_group == 128u),
                    "dq_moe_down_combine: bad shared_dq sh_d_ff / sh_group");
        QW4_REQUIRE(lg_of(sh_bits, a.sh_d_ff) == lg,
                    "dq_moe_down_combine: shared_dq LG must match routed LG");
        QW4_REQUIRE(has(a.sh_q, uint64_t(a.d_model) * a.sh_d_ff * sh_bits / 8u) &&
                        has(a.sh_s, uint64_t(a.d_model) * (a.sh_d_ff / a.sh_group) * 2u) &&
                        has(a.sh_ht, uint64_t(a.rows) * a.sh_d_ff * 4u) && a16(a.sh_ht) &&
                        has(a.shared_gate, span(a.rows, gs, 1u, 2)),
                    "dq_moe_down_combine: shared_dq buffers too small");
    }
    if (a.hc_fuse) {
        QW4_REQUIRE(a.hc_count > 0 && a.hc_count <= 8u &&
                        has(a.hc_x, span(a.rows, hcrs, a.hc_count * a.d_model, 2)) &&
                        has(a.hc_inj, span(a.rows, injs, a.hc_count, 2)),
                    "dq_moe_down_combine: hc_fuse views too small");
    }

    Qw4DqMoeDownCombineParams p{};
    p.rows = a.rows; p.top_k = a.top_k; p.d_model = a.d_model; p.d_ff = a.d_ff; p.n_experts = a.n_experts;
    p.out_stride = os; p.shared_stride = ss; p.gate_stride = gs;
    p.hc_count = a.hc_count; p.hc_row_stride = hcrs; p.inj_stride = injs;
    p.flags = (a.has_shared_buf ? QW4_DQ_DC_HAS_SHARED_BUF : 0u) |
              (a.has_shared_dq ? QW4_DQ_DC_HAS_SHARED_DQ : 0u) |
              (a.sh_bf16 ? QW4_DQ_DC_SH_BF16 : 0u) |
              (a.hc_fuse ? QW4_DQ_DC_HC_FUSE : 0u) |
              (a.hf_bitwise ? QW4_DQ_DC_HF_BITWISE : 0u);
    p.sh_d_ff = a.sh_d_ff;
    p.sh_group = a.sh_group;

    const BufferView ph = a.out;
    const BufferView b4 = a.has_shared_dq ? a.sh_q : (a.has_shared_buf ? a.shared : ph);
    const BufferView b5 = a.has_shared_dq ? a.sh_s : ph;
    const BufferView b6 = a.has_shared_dq ? a.sh_ht : ph;
    const BufferView b7 = (a.has_shared_dq || a.has_shared_buf) ? a.shared_gate : ph;
    const BufferView b9 = a.hc_fuse ? a.hc_x : ph;
    const BufferView b10 = a.hc_fuse ? a.hc_inj : ph;
    const std::array<BufferView, 11> bufs = {a.refs, a.ht, a.ids, a.weights, b4, b5, b6, b7, a.out, b9, b10};
    if (a.bits == 2u) {
        // P6r INT2: qw4_dq_moe_dc_p6r_i2{,_sh4,_sh8}{,_n2} (64 threads, y-inner swizzled (D / rows_tg, R) grid; the
        // shared-expert width only matters with SHARED_DQ).
        const uint32_t sh_idx = !a.has_shared_dq ? 0u : (sh_bits == 2u ? 0u : (sh_bits == 4u ? 1u : 2u));
        const uint32_t nrd = opts_.p6r_dc_i2_nrd == 2u ? 2u : 1u;
        const uint32_t rpt2 = 2u * (32u / lg) * nrd;
        encode(s, p6r_dc_i2_[sh_idx * 2u + (nrd - 1u)], ceil_div(a.d_model, rpt2), a.rows, 1u, 64u, bufs, p);
        return Status::Ok();
    }
    const bool use_p6m = opts_.p6m_moe_verify_opt && (a.rows >= 2u);
    const bool use_r1 = !use_p6m && (a.rows == 1u) && opts_.p6f_moe_dc_r1;
    const uint32_t sg = (use_p6m || use_r1) ? 2u : 4u;
    const uint32_t nr = (use_p6m || use_r1) ? 1u : 2u;
    const uint32_t rpt = sg * (32u / lg) * nr;
    const Kernel kk = use_p6m
                          ? ((a.bits == 8u) ? Kernel::DqMoeDownCombineP6mI8 : Kernel::DqMoeDownCombineP6mI4)
                          : (use_r1
                                 ? ((a.bits == 8u) ? Kernel::DqMoeDownCombineR1I8 : Kernel::DqMoeDownCombineR1I4)
                                 : ((a.bits == 8u) ? Kernel::DqMoeDownCombineI8 : Kernel::DqMoeDownCombineI4));
    encode(s, pipeline(kk), ceil_div(a.d_model, rpt), a.rows, 1u, sg * 32u, bufs, p);
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// P6 Phase C: DynamoQ FAST grouped NAX MoE prefill
// ---------------------------------------------------------------------------------------------------------
DqMoeNaxLayout dq_moe_nax_layout(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model,
                                 uint32_t d_ff) noexcept {
    DqMoeNaxLayout L{};
    const uint64_t n = uint64_t(tokens) * top_k;
    const uint64_t E = n_experts;
    L.max_tiles = static_cast<uint32_t>((n + QW4_DQ_NAX_GU_BM_16 - 1u) / QW4_DQ_NAX_GU_BM_16 + std::min<uint64_t>(E, n));
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = off;
        off = (off + bytes + 255u) & ~uint64_t(255u);
        return o;
    };
    L.offsets  = take((E + 1u) * 4u);
    L.counts   = take(E * 4u);
    L.tiles_gu = take(2u * uint64_t(L.max_tiles) * 16u);
    L.tiles_dn = take(2u * uint64_t(L.max_tiles) * 16u);
    L.ind_gu   = take(2u * 12u);
    L.ind_dn   = take(2u * 12u);
    L.inv      = take(n * 4u);
    L.sorted   = take(n * 4u);
    L.xs       = take(n * d_model * 2u);
    L.hs       = take(n * d_ff * 2u);
    L.ys       = take(n * d_model * 2u);
    L.total    = off;
    return L;
}

Status Qwen4Kernels::init_dq_nax(MetalDevice& dev) {
    dq_nax_ready_ = false;
    for (size_t i = 0; i < kDqMoeNaxKernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kDqMoeNaxKernelNames[i], &dq_nax_pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("Qwen4Kernels::init_dq_nax: ") + st.message);
        }
        if (!dq_nax_pipes_[i].valid()) {
            return Status::Err(ErrorCode::BackendError,
                               std::string("Qwen4Kernels::init_dq_nax: invalid pipeline ") + kDqMoeNaxKernelNames[i]);
        }
    }
    QW4_REQUIRE(dq_nax_pipes_[0].max_threads_per_threadgroup >= 1024u &&
                    dq_nax_pipes_[1].max_threads_per_threadgroup >= 256u &&
                    dq_nax_pipes_[2].max_threads_per_threadgroup >= 128u &&
                    dq_nax_pipes_[9].max_threads_per_threadgroup >= 1024u &&
                    dq_nax_pipes_[12].max_threads_per_threadgroup >= 1024u,
                "init_dq_nax: scan / bucket / gather pipelines below their threadgroup sizes");
    for (size_t i = 3; i < 9u; ++i) {
        QW4_REQUIRE(dq_nax_pipes_[i].max_threads_per_threadgroup >= 128u, "init_dq_nax: GEMM pipeline < 128 threads");
    }
    for (size_t i = 10u; i < 12u; ++i) {
        QW4_REQUIRE(dq_nax_pipes_[i].max_threads_per_threadgroup >= 128u, "init_dq_nax: p6j down pipeline < 128 threads");
    }
    for (size_t i = 13u; i < kDqMoeNaxKernelCount; ++i) {
        QW4_REQUIRE(dq_nax_pipes_[i].max_threads_per_threadgroup >= 128u, "init_dq_nax: p6k bm16 pipeline < 128 threads");
    }
    // P6o parallel scan / bucket: optional (a miss or an undersized pipeline keeps scan_p6k + bucket).
    dq_nax_p6o_ready_ = dev.get_pipeline("qw4_dq_moe_nax_scan_p6o", &dq_nax_p6o_scan_).ok() &&
                        dev.get_pipeline("qw4_dq_moe_nax_bucket_p6o", &dq_nax_p6o_bucket_).ok() &&
                        dq_nax_p6o_scan_.valid() && dq_nax_p6o_bucket_.valid() &&
                        dq_nax_p6o_scan_.max_threads_per_threadgroup >= 1024u &&
                        dq_nax_p6o_bucket_.max_threads_per_threadgroup >= 256u;
    // P6p gate_up / routed down: optional, each all-or-nothing over {i8, i4} (a miss keeps the P6K / P6M kernel).
    auto p6p_pair = [&](const char* i8, const char* i4, std::array<MetalPipeline, 2>* pp) {
        bool ok = true;
        for (uint32_t b = 0; b < 2u; ++b) {
            ok = ok && dev.get_pipeline(b == 0u ? i8 : i4, &(*pp)[b]).ok() && (*pp)[b].valid() &&
                 (*pp)[b].max_threads_per_threadgroup >= 128u;
        }
        return ok;
    };
    dq_nax_p6p_gu_ok_ = p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16_p6p_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_p6p_i4",
                                 &dq_nax_p6p_gu_);
    dq_nax_p6p_dn_ok_ = p6p_pair("qw4_dq_moe_nax_down_bm32_bn128_p6p_i8", "qw4_dq_moe_nax_down_bm32_bn128_p6p_i4",
                                 &dq_nax_p6p_dn_);
    // P6q A8 gate_up + down: optional, all-or-nothing (a miss keeps the BF16 route).
    dq_nax_p6q_a8_ok_ =
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16_a8_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_a8_i4",
                 &dq_nax_p6q_a8_gu_) &&
        p6p_pair("qw4_dq_moe_nax_down_bm32_bn128_a8_i8", "qw4_dq_moe_nax_down_bm32_bn128_a8_i4", &dq_nax_p6q_a8_dn_);
    // P6r A8 V2 gate_up (BM 16 + BM 32): optional, all-or-nothing (a miss keeps the P6Q gate_up).
    dq_nax_p6r_a8_ok_ =
        dq_nax_p6q_a8_ok_ &&
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16_a8v2_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_a8v2_i4",
                 &dq_nax_p6r_a8_gu16_) &&
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm32_a8v2_i8", "qw4_dq_moe_nax_gate_up_gather_bm32_a8v2_i4",
                 &dq_nax_p6r_a8_gu32_);
    // P6w A8 gate_up -> exact BF16 h~ (BM 16 + BM 32): optional, all-or-nothing (a miss keeps exact BF16 gate_up).
    dq_nax_p6w_a8bf_ok_ =
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16_a8bf_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_a8bf_i4",
                 &dq_nax_p6w_a8bf_gu16_) &&
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm32_a8bf_i8", "qw4_dq_moe_nax_gate_up_gather_bm32_a8bf_i4",
                 &dq_nax_p6w_a8bf_gu32_);
    // P6u single-K-pass exact-BF16 gate_up (BM 16 / BM 16 k1 / BM 32): optional, all-or-nothing (a miss keeps P6P).
    dq_nax_p6u_ok_ =
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16_p6u_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_p6u_i4",
                 &dq_nax_p6u_gu16_) &&
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm16k1_p6u_i8", "qw4_dq_moe_nax_gate_up_gather_bm16k1_p6u_i4",
                 &dq_nax_p6u_gu16k1_) &&
        p6p_pair("qw4_dq_moe_nax_gate_up_gather_bm32_p6u_i8", "qw4_dq_moe_nax_gate_up_gather_bm32_p6u_i4",
                 &dq_nax_p6u_gu32_);
    // P6r uniform-INT2 NAX prefill (metal4.1 int2b_format): optional, all-or-nothing (a miss keeps the STRICT path).
    dq_nax_p6r_i2_ok_ =
        dev.get_pipeline("qw4_dq_moe_nax_gate_up_gather_bm16_p6p_i2", &dq_nax_p6r_i2_gu_).ok() &&
        dev.get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_p6p_i2", &dq_nax_p6r_i2_dn_).ok() &&
        dq_nax_p6r_i2_gu_.valid() && dq_nax_p6r_i2_dn_.valid() &&
        dq_nax_p6r_i2_gu_.max_threads_per_threadgroup >= 128u &&
        dq_nax_p6r_i2_dn_.max_threads_per_threadgroup >= 128u;
    dq_nax_ready_ = true;
    return Status::Ok();
}

namespace {
// dq_moe_nax gate_up route: P6K BM=16 zero-copy gather (needs the P6J down + P6K scan tile lists).
inline bool dq_moe_nax_p6k_gu(const Qwen4KernelOpts& o) noexcept {
    return o.p6k_dq_moe_zcg16 && o.p6j_dq_moe_prefill && !(o.p6h_dq_nax_opt && o.p6h_dq_moe_zcg);
}
// Mirror of QW4_DQ_P6U_GU_BM32 (qw4_dq_moe_prefill_nax.metal): scan_p6o emits BM 32 gate_up tiles (scan-only flag).
constexpr uint32_t kQw4DqP6uGuBm32 = 1u << 25;
static_assert((kQw4DqP6uGuBm32 & (QW4_DQ_P6R_I2_BUCKET | DQ_MODE_NO_P6K_OPT | 0xFFu)) == 0u,
              "P6U scan flag must not collide with the bucket / mode / INT2 bits");
} // namespace

bool Qwen4Kernels::dq_moe_nax_uses_p6o_scan(uint32_t n_experts) const noexcept {
    // scan_p6o reproduces scan_p6k's outputs (tile lists + default ind grids), so it only replaces that scan.
    return dq_nax_ready_ && dq_nax_p6o_ready_ && opts_.p6o_moe_scan && dq_moe_nax_p6k_gu(opts_) && n_experts >= 1u &&
           n_experts <= 1024u;
}

bool Qwen4Kernels::dq_moe_nax_uses_p6p_gate_up() const noexcept {
    return dq_nax_ready_ && dq_nax_p6p_gu_ok_ && opts_.p6p_moe_nax && dq_moe_nax_p6k_gu(opts_);
}

bool Qwen4Kernels::dq_moe_nax_uses_p6p_down() const noexcept {
    return dq_nax_ready_ && dq_nax_p6p_dn_ok_ && opts_.p6p_moe_nax && opts_.p6j_dq_moe_prefill &&
           opts_.p6m_moe_nax_down;
}

bool Qwen4Kernels::dq_moe_nax_i2_ready() const noexcept {
    return dq_nax_ready_ && dq_nax_p6r_i2_ok_ && dq_nax_p6o_ready_ && opts_.p6r_moe_nax_i2 && opts_.p6p_moe_nax &&
           opts_.p6o_moe_scan;
}

bool Qwen4Kernels::dq_moe_nax_uses_a8(uint32_t d_model, uint32_t d_ff) const noexcept {
    // BM 16 gate_up tiles (P6K scan lists) + BM 32 down tiles (P6J lists); raw-table capacities KG <= 16 / <= 8.
    return dq_nax_ready_ && dq_nax_p6q_a8_ok_ && opts_.p6q_a8_moe_nax && dq_moe_nax_p6k_gu(opts_) &&
           d_model >= 128u && d_model <= 2048u && d_ff >= 128u && d_ff <= 1024u;
}

bool Qwen4Kernels::dq_moe_nax_uses_a8_gu_only(uint32_t d_model, uint32_t d_ff) const noexcept {
    // P6W A8 gate_up -> exact BF16 h~ -> exact BF16 down_proj (KG <= 16).
    return dq_nax_ready_ && dq_nax_p6w_a8bf_ok_ && opts_.p6q_a8_moe_nax && dq_moe_nax_p6k_gu(opts_) &&
           d_model >= 128u && d_model <= 2048u && d_ff >= 128u;
}

uint32_t Qwen4Kernels::dq_moe_nax_a8_v2_bm(uint32_t n_assign, uint32_t n_experts) const noexcept {
    if (!dq_nax_ready_ || !dq_nax_p6r_a8_ok_ || !opts_.p6r_a8_moe_v2) return 0u;
    if (opts_.p6r_a8_gu_bm == 16u || opts_.p6r_a8_gu_bm == 32u) return opts_.p6r_a8_gu_bm;
    // auto: BM 32 halves the per-row weight (B operand) traffic once experts average >= 32 rows.
    return uint64_t(n_assign) >= 32ull * std::max<uint64_t>(n_experts, 1u) ? 32u : 16u;
}

uint32_t Qwen4Kernels::dq_moe_nax_p6u_gu_bm(uint32_t n_assign, uint32_t n_experts, uint32_t d_model) const noexcept {
    // Successor of the P6P gate_up (same tiles / grid): needs that route, the raw-table capacity (KG <= 16).
    if (!dq_nax_p6u_ok_ || !opts_.p6u_moe_nax_1pass || !dq_moe_nax_uses_p6p_gate_up() || d_model < 128u ||
        d_model > 2048u) {
        return 0u;
    }
    if (opts_.p6u_gu_bm == 16u || opts_.p6u_gu_bm == 17u || opts_.p6u_gu_bm == 32u) return opts_.p6u_gu_bm;
    // auto: BM 16 at every routing size. Measured (test_qwen4_nax p6u_bf16_1pass_bench, E = 256 top-8 D = 2048 I = 512,
    // paired ABBA vs P6P): bm16_p6u gate_up 1.02x..1.08x at T >= 1024 (all gu i4 / i8, FP16 / BF16 scales), while
    // bm32_p6u is a CLEAN LOSS on gu i4 (0.78x..0.99x) and ~neutral on gu i8, and bm16k1_p6u < bm16_p6u everywhere.
    (void)n_assign;
    (void)n_experts;
    return 16u;
}

void dq_shared_nax_fill_consts(void* host_ptr, uint32_t tokens) noexcept {
    auto* b = static_cast<uint8_t*>(host_ptr);
    std::memset(b, 0, size_t(tokens) * 4u);  // expert id 0 for every token
    auto* w = reinterpret_cast<uint16_t*>(b + dq_shared_nax_weights_off(tokens));
    for (uint32_t t = 0; t < tokens; ++t) w[t] = 0x3F80u;  // BF16 1.0
}

bool Qwen4Kernels::dq_shared_nax_uses_a8(uint32_t d_model, uint32_t d_ff) const noexcept {
    return opts_.p6r_sh_a8 && dq_moe_nax_uses_a8(d_model, d_ff);
}

Status Qwen4Kernels::dq_shared_nax(MetalCommandStream& s, const DqSharedNaxArgs& a, BufferView* y) const {
    QW4_REQUIRE(y != nullptr, "dq_shared_nax: null output");
    QW4_REQUIRE(a.tokens >= 1u && has(a.consts, dq_shared_nax_consts_bytes(a.tokens)) && (a.consts.gpu_addr & 3u) == 0,
                "dq_shared_nax: consts view too small / misaligned");
    QW4_REQUIRE((a.bits_gu == 8u || a.bits_gu == 4u) && (a.bits_dn == 8u || a.bits_dn == 4u),
                "dq_shared_nax: shared gate/up/down bits must be 8 | 4");
    DqMoeNaxArgs m{};
    m.refs = a.ref;
    m.ids = a.consts.slice(0, uint64_t(a.tokens) * 4u);
    m.weights = a.consts.slice(dq_shared_nax_weights_off(a.tokens), uint64_t(a.tokens) * 2u);
    m.xt = a.xt;
    m.sign_bits = a.sign_bits;
    m.workspace = a.workspace;
    m.tokens = a.tokens;
    m.top_k = 1u;
    m.d_model = a.d_model;
    m.d_ff = a.d_ff;
    m.x_stride = a.x_stride;
    m.n_experts = 1u;
    m.sign_mode = a.sign_mode;
    m.seed = a.seed;
    m.bucket_mask_gu = a.bits_gu == 8u ? kDqBucketMaskI8 : kDqBucketMaskI4;
    m.bucket_mask_dn = a.bits_dn == 8u ? kDqBucketMaskI8 : kDqBucketMaskI4;
    m.bucket_mask = m.bucket_mask_gu | m.bucket_mask_dn;
    m.a8 = a.a8 && opts_.p6r_sh_a8;
    m.x_q = a.x_q;
    m.x_sx = a.x_sx;
    m.xq_stride = a.xq_stride;
    BufferView inv;
    // One expert, top_k 1: the stable (expert, assignment) sort is the identity => y_sorted rows are in token order.
    return dq_moe_nax(s, m, y, &inv);
}

// ---- P6r INT2 stream MoE ----
bool Qwen4Kernels::dq_moe_i2_uses_p6r() const noexcept {
    return ready_ && p6r_i2_ok_ && opts_.p6r_moe_i2_opt;
}

Status Qwen4Kernels::dq_moe_gate_up_p6r_i2(MetalCommandStream& s, const DqMoeArgs& a, const BufferView& h) const {
    QW4_TRY(dq_moe_check(a));
    QW4_REQUIRE(dq_moe_i2_uses_p6r(), "dq_moe_gate_up_p6r_i2: P6R INT2 route unavailable / DYNAMO_NO_P6R_MOE_I2_OPT=1");
    const uint32_t mgu = a.bucket_mask_gu != 0u ? a.bucket_mask_gu : a.bucket_mask;
    QW4_REQUIRE(mgu == kDqBucketMaskI2, "dq_moe_gate_up_p6r_i2: gate_up layer must be uniform INT2");
    const uint32_t P = a.rows * a.top_k;
    QW4_REQUIRE(has(h, uint64_t(P) * a.d_ff * 2u) && a16(h), "dq_moe_gate_up_p6r_i2: h view too small / misaligned");
    QW4_REQUIRE(!overlaps(h, a.ht) && !overlaps(h, a.xt) && !overlaps(h, a.ids),
                "dq_moe_gate_up_p6r_i2: h must not overlap x~ / h~ / ids");
    Qw4DqMoeParams p = dq_moe_params(a, opts_.p6c_dq_moe_direct128);
    p.flags &= QW4_DQ_MOE_FLAG_NO_WHT;  // pair-direct (the plan is never used by these kernels)
    const uint32_t nro = opts_.p6r_gu_i2_nro == 1u ? 1u : 2u;
    const uint32_t cpr = (a.d_model * 2u / 8u) / 16u;
    uint32_t lg = QW4_DQ_MOE_LG_MAX;
    while (lg > cpr && lg > 1u) lg >>= 1;
    const uint32_t rows_tg = 2u * (32u / lg) * nro;  // 64 threads = 2 simdgroups
    const std::array<BufferView, 4> gb = {a.refs, a.xt, a.ids, h};
    encode(s, p6r_gu_i2_[nro - 1u], ceil_div(a.d_ff, rows_tg), P, 1u, 64u, gb, p);
    barrier(s);
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.refs;
    const std::array<BufferView, 4> wb = {h, a.ids, sb, a.ht};
    encode(s, p6r_wht128_, a.d_ff / QW4_DQ_MOE_BLOCK, P, 1u, 32u, wb, p);
    return Status::Ok();
}

Status Qwen4Kernels::dq_moe_nax(MetalCommandStream& s, const DqMoeNaxArgs& a, BufferView* y_sorted,
                                BufferView* inv) const {
    QW4_REQUIRE(ready_ && dq_nax_ready_, "dq_moe_nax: kernels not initialised");
    QW4_REQUIRE(y_sorted != nullptr && inv != nullptr, "dq_moe_nax: null outputs");
    QW4_REQUIRE(a.tokens >= 1u && a.top_k >= 1u && a.top_k <= 16u, "dq_moe_nax: tokens >= 1, top_k in 1..16");
    QW4_REQUIRE(a.d_model > 0 && a.d_ff > 0 && (a.d_model % 128u) == 0 && (a.d_ff % 128u) == 0,
                "dq_moe_nax: d_model and d_ff must be multiples of 128");
    QW4_REQUIRE(a.n_experts > 0 && a.n_experts <= 1024u && a.sign_mode <= 2u, "dq_moe_nax: bad n_experts / sign_mode");
    const uint32_t mgu = a.bucket_mask_gu != 0u ? a.bucket_mask_gu : a.bucket_mask;
    const uint32_t mdn = a.bucket_mask_dn != 0u ? a.bucket_mask_dn : a.bucket_mask;
    const bool has_i2 = ((mgu | mdn) & kDqBucketMaskI2) != 0u;
    const bool uniform_i2 = (mgu == kDqBucketMaskI2 && mdn == kDqBucketMaskI2);
    if (has_i2) {
        QW4_REQUIRE(uniform_i2 && !a.a8 && dq_moe_nax_i2_ready(),
                    "dq_moe_nax: INT2 experts require uniform I2 layer, BF16 activation, and p6p_i2 ready");
    } else {
        QW4_REQUIRE((mgu & ~3u) == 0u && mgu != 0u && (mdn & ~3u) == 0u && mdn != 0u,
                    "dq_moe_nax: invalid bit-width bucket mask");
    }
    const uint32_t xs = or_default(a.x_stride, a.d_model);
    QW4_REQUIRE(xs >= a.d_model && (xs % 8u) == 0, "dq_moe_nax: x_stride must be >= d_model and a multiple of 8");
    const uint64_t n = uint64_t(a.tokens) * a.top_k;
    QW4_REQUIRE(n <= 0xFFFFFF00ull, "dq_moe_nax: too many assignments");
    const DqMoeNaxLayout L = dq_moe_nax_layout(a.tokens, a.top_k, a.n_experts, a.d_model, a.d_ff);
    QW4_REQUIRE(has(a.refs, uint64_t(a.n_experts) * sizeof(Qw4DqExpertRef)) && (a.refs.gpu_addr & 7u) == 0,
                "dq_moe_nax: refs view too small / misaligned");
    QW4_REQUIRE(has(a.ids, n * 4u) && has(a.weights, n * 2u), "dq_moe_nax: ids / weights view too small");
    QW4_REQUIRE(has(a.xt, span(a.tokens, xs, a.d_model, 2)) && a16(a.xt), "dq_moe_nax: x~ view too small / misaligned");
    QW4_REQUIRE(has(a.workspace, L.total) && a16(a.workspace), "dq_moe_nax: workspace too small / misaligned");
    QW4_REQUIRE(!overlaps(a.workspace, a.xt) && !overlaps(a.workspace, a.ids) && !overlaps(a.workspace, a.weights),
                "dq_moe_nax: workspace overlaps inputs");
    QW4_REQUIRE(a.sign_mode != 1u || has(a.sign_bits, a.d_ff / 8u), "dq_moe_nax: sign_mode 1 needs sign_bits");
    // P6q native A8 route (or P6w A8 gate_up-only -> exact BF16 h~ -> BF16 down_proj).
    const bool use_a8_gu_only = a.a8 && a.a8_gu_only && dq_moe_nax_uses_a8_gu_only(a.d_model, a.d_ff);
    const bool use_a8 = !use_a8_gu_only && a.a8 && dq_moe_nax_uses_a8(a.d_model, a.d_ff);
    const bool any_a8 = use_a8 || use_a8_gu_only;
    const uint32_t xqs = or_default(a.xq_stride, a.d_model);
    if (any_a8) {
        QW4_REQUIRE(xqs >= a.d_model && (xqs % 16u) == 0 && a16(a.x_q) && has(a.x_q, span(a.tokens, xqs, a.d_model, 1)),
                    "dq_moe_nax: a8 x_q view too small / misaligned (xq_stride % 16 == 0)");
        QW4_REQUIRE(has(a.x_sx, uint64_t(a.tokens) * (a.d_model / 128u) * 4u) && (a.x_sx.gpu_addr & 3u) == 0,
                    "dq_moe_nax: a8 x_sx view too small / misaligned");
        QW4_REQUIRE(!overlaps(a.workspace, a.x_q) && !overlaps(a.workspace, a.x_sx),
                    "dq_moe_nax: workspace overlaps a8 inputs");
    }

    const BufferView& W = a.workspace;
    auto v = [&](uint64_t off, uint64_t bytes) { return W.slice(off, bytes); };
    const BufferView offsets = v(L.offsets, (uint64_t(a.n_experts) + 1u) * 4u);
    const BufferView counts = v(L.counts, uint64_t(a.n_experts) * 4u);
    const BufferView tiles_gu = v(L.tiles_gu, 2u * uint64_t(L.max_tiles) * 16u);
    const BufferView tiles_dn = v(L.tiles_dn, 2u * uint64_t(L.max_tiles) * 16u);
    const BufferView ind_gu = v(L.ind_gu, 24u);
    const BufferView ind_dn = v(L.ind_dn, 24u);
    const BufferView invv = v(L.inv, n * 4u);
    const BufferView sorted = v(L.sorted, n * 4u);
    const BufferView xsv = v(L.xs, n * a.d_model * 2u);
    const BufferView hs = v(L.hs, n * a.d_ff * 2u);
    const BufferView ys = v(L.ys, n * a.d_model * 2u);

    Qw4DqMoeNaxParams p{};
    p.n_assign = static_cast<uint32_t>(n);
    p.top_k = a.top_k;
    p.d_model = a.d_model;
    p.d_ff = a.d_ff;
    p.tokens = a.tokens;
    p.n_experts = a.n_experts;
    p.max_tiles = L.max_tiles;
    p.x_stride = xs;
    p.sign_mode = a.sign_mode;
    p.seed_lo = static_cast<uint32_t>(a.seed & 0xFFFFFFFFull);
    p.seed_hi = static_cast<uint32_t>(a.seed >> 32);
    p.bucket = 0;

    const bool use_p6j_down = opts_.p6j_dq_moe_prefill;
    const bool use_p6k_gu = dq_moe_nax_p6k_gu(opts_);
    const uint32_t scan_idx = use_p6k_gu ? 12u : (use_p6j_down ? 9u : 0u);
    // P6o: one-thread-per-expert scan + TG prefix sums and the 8-ids/thread bucket (same ABIs; p.bucket == 0 => no
    // GRID_GROUPED / GU_DENSE32 flags => scan_p6k's ind grids; sorted / inv / tiles 0-bit).
    // P6r A8 V2: BM 32 gate_up tiles come from scan_p6k with DQ_MODE_NO_P6K_OPT (down tiles stay BM 32), so that
    // variant bypasses the p6o scan (which reproduces the BM 16 lists only).
    const uint32_t a8_v2_bm =
        use_a8 ? dq_moe_nax_a8_v2_bm(p.n_assign, a.n_experts)
               : (use_a8_gu_only
                      ? ((opts_.p6r_a8_gu_bm == 16u || opts_.p6r_a8_gu_bm == 32u)
                             ? opts_.p6r_a8_gu_bm
                             : (uint64_t(p.n_assign) >= 32ull * std::max<uint64_t>(a.n_experts, 1u) ? 32u : 16u))
                      : 0u);
    const bool scan_gu32 = a8_v2_bm == 32u;
    const bool use_p6o_scan = uniform_i2 || (use_p6k_gu && !scan_gu32 && dq_moe_nax_uses_p6o_scan(a.n_experts));
    // P6u single-K-pass BF16 gate_up (0-bit == P6P): BM 32 gate_up lists from scan_p6o | QW4_DQ_P6U_GU_BM32 (or
    // scan_p6k | DQ_MODE_NO_P6K_OPT when P6O is unavailable); down lists stay BM 32 either way.
    const uint32_t p6u_bm =
        (!any_a8 && !uniform_i2 && use_p6k_gu) ? dq_moe_nax_p6u_gu_bm(p.n_assign, a.n_experts, a.d_model) : 0u;
    const bool p6u_gu32 = p6u_bm == 32u;
    {
        const std::array<BufferView, 9> bufs = {a.ids, a.refs, offsets, counts, tiles_gu, tiles_dn, ind_gu, ind_dn, invv};
        Qw4DqMoeNaxParams ps = p;
        ps.bucket = ((scan_gu32 || (p6u_gu32 && !use_p6o_scan)) ? DQ_MODE_NO_P6K_OPT : 0u) |
                    ((p6u_gu32 && use_p6o_scan) ? kQw4DqP6uGuBm32 : 0u) | (uniform_i2 ? QW4_DQ_P6R_I2_BUCKET : 0u);
        encode(s, use_p6o_scan ? dq_nax_p6o_scan_ : dq_nax_pipes_[scan_idx], 1, 1, 1, 1024, bufs, ps);
    }
    barrier(s);
    {
        const std::array<BufferView, 5> bufs = {a.ids, offsets, counts, sorted, invv};
        encode(s, use_p6o_scan ? dq_nax_p6o_bucket_ : dq_nax_pipes_[1], a.n_experts, 1, 1, 256, bufs, p);
    }
    barrier(s);
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.refs;
    // P6q A8: hs_q INT8 [n, d_ff] aliases the (BF16-sized) hs region, hs_sx FP32 [n, d_ff / 128] the xs region (dead
    // on the P6K route); the workspace size is unchanged.
    const BufferView hq = v(L.hs, n * a.d_ff);
    const BufferView hsx = v(L.xs, n * (a.d_ff / 128u) * 4u);
    if (use_a8) {
        Qw4DqMoeNaxParams pa = p;
        pa.x_stride = xqs;
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mgu & 3u) & (1u << b)) == 0u) continue;
            pa.bucket = b;
            const std::array<BufferView, 8> bufs = {
                a.refs, a.x_q, tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                sorted, hq, sb, a.x_sx, hsx};
            // P6r V2 (single K pass; same ABI / tiles of its BM, 0-bit == P6Q) unless rolled back.
            const MetalPipeline& gu = a8_v2_bm == 16u   ? dq_nax_p6r_a8_gu16_[b]
                                      : a8_v2_bm == 32u ? dq_nax_p6r_a8_gu32_[b]
                                                        : dq_nax_p6q_a8_gu_[b];
            s.dispatch_threadgroups_indirect(gu, ind_gu.gpu_addr + uint64_t(b) * 12u, 128, 1, 1, bufs.data(), 8u, &pa,
                                             static_cast<uint32_t>(sizeof(pa)), 0);
        }
        barrier(s);
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mdn & 3u) & (1u << b)) == 0u) continue;
            pa.bucket = b;
            const std::array<BufferView, 7> bufs = {
                a.refs, hq, tiles_dn.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                sorted, a.weights, ys, hsx};
            s.dispatch_threadgroups_indirect(dq_nax_p6q_a8_dn_[b], ind_dn.gpu_addr + uint64_t(b) * 12u, 128, 1, 1,
                                             bufs.data(), 7u, &pa, static_cast<uint32_t>(sizeof(pa)), 0);
        }
        *y_sorted = ys;
        *inv = invv;
        return Status::Ok();
    }
    if (use_a8_gu_only) {
        Qw4DqMoeNaxParams pa = p;
        pa.x_stride = xqs;
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mgu & 3u) & (1u << b)) == 0u) continue;
            pa.bucket = b;
            const std::array<BufferView, 7> bufs = {
                a.refs, a.x_q, tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                sorted, hs, sb, a.x_sx};
            const MetalPipeline& gu = a8_v2_bm == 32u ? dq_nax_p6w_a8bf_gu32_[b] : dq_nax_p6w_a8bf_gu16_[b];
            s.dispatch_threadgroups_indirect(gu, ind_gu.gpu_addr + uint64_t(b) * 12u, 128, 1, 1, bufs.data(), 7u, &pa,
                                             static_cast<uint32_t>(sizeof(pa)), 0);
        }
        // Fall through to barrier + exact BF16 down_proj (dq_nax_p6p_dn_) reading BF16 `hs`!
    } else if (uniform_i2) {
        // Uniform INT2 P6R route: scan_p6o placed bits_{gu,dn} == 2 into bucket 1.
        p.bucket = 1u;
        const std::array<BufferView, 6> bufs = {
            a.refs, a.xt, tiles_gu.slice(uint64_t(L.max_tiles) * 16u, uint64_t(L.max_tiles) * 16u),
            sorted, hs, sb};
        s.dispatch_threadgroups_indirect(dq_nax_p6r_i2_gu_, ind_gu.gpu_addr + 12u, 128, 1, 1,
                                         bufs.data(), 6u, &p, static_cast<uint32_t>(sizeof(p)), 0);
    } else if (use_p6k_gu) {
        // P6p: same ABI / tiles / grid as the P6K BM 16 gate_up (0-bit), raw scale table + p0 + compile-time KG = 16.
        const bool use_p6p_gu = dq_moe_nax_uses_p6p_gate_up();
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mgu & 3u) & (1u << b)) == 0u) continue;
            p.bucket = b;
            const std::array<BufferView, 6> bufs = {
                a.refs, a.xt, tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                sorted, hs, sb};
            // P6u: same ABI / grid as the P6P gate_up (BM 32 on the BM 32 lists scanned above).
            const MetalPipeline& gu = p6u_bm == 32u   ? dq_nax_p6u_gu32_[b]
                                      : p6u_bm == 17u ? dq_nax_p6u_gu16k1_[b]
                                      : p6u_bm == 16u ? dq_nax_p6u_gu16_[b]
                                      : use_p6p_gu    ? dq_nax_p6p_gu_[b]
                                                      : dq_nax_pipes_[13u + b];
            s.dispatch_threadgroups_indirect(gu, ind_gu.gpu_addr + uint64_t(b) * 12u, 128, 1, 1,
                                             bufs.data(), 6u, &p, static_cast<uint32_t>(sizeof(p)), 0);
        }
    } else if (opts_.p6h_dq_nax_opt && opts_.p6h_dq_moe_zcg) {
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mgu & 3u) & (1u << b)) == 0u) continue;
            p.bucket = b;
            const std::array<BufferView, 6> bufs = {
                a.refs, a.xt, tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                sorted, hs, sb};
            s.dispatch_threadgroups_indirect(dq_nax_pipes_[7u + b], ind_gu.gpu_addr + uint64_t(b) * 12u, 128, 1, 1,
                                             bufs.data(), 6u, &p, static_cast<uint32_t>(sizeof(p)), 0);
        }
    } else {
        {
            const std::array<BufferView, 4> bufs = {a.xt, sorted, offsets, xsv};
            encode(s, dq_nax_pipes_[2], p.n_assign, 1, 1, 128, bufs, p);
        }
        barrier(s);
        for (uint32_t b = 0; b < 2u; ++b) {
            if (((mgu & 3u) & (1u << b)) == 0u) continue;
            p.bucket = b;
            const std::array<BufferView, 5> bufs = {
                a.refs, xsv, tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u), hs, sb};
            s.dispatch_threadgroups_indirect(dq_nax_pipes_[3u + b], ind_gu.gpu_addr + uint64_t(b) * 12u, 128, 1, 1,
                                             bufs.data(), 5u, &p, static_cast<uint32_t>(sizeof(p)), 0);
        }
    }
    barrier(s);
    // P6p: same ABI / tiles / grid as the P6M down (0-bit), raw scale table + compile-time KG = 4.
    const bool use_p6p_dn = dq_moe_nax_uses_p6p_down();
    if (uniform_i2) {
        p.bucket = 1u;
        const std::array<BufferView, 6> bufs = {
            a.refs, hs, tiles_dn.slice(uint64_t(L.max_tiles) * 16u, uint64_t(L.max_tiles) * 16u),
            sorted, a.weights, ys};
        s.dispatch_threadgroups_indirect(dq_nax_p6r_i2_dn_, ind_dn.gpu_addr + 12u, 128, 1, 1,
                                         bufs.data(), 6u, &p, static_cast<uint32_t>(sizeof(p)), 0);
    } else for (uint32_t b = 0; b < 2u; ++b) {
        if (((mdn & 3u) & (1u << b)) == 0u) continue;
        p.bucket = b;
        const std::array<BufferView, 6> bufs = {
            a.refs, hs, tiles_dn.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
            sorted, a.weights, ys};
        const uint32_t dn_base = (use_p6j_down && opts_.p6m_moe_nax_down) ? 15u : (use_p6j_down ? 10u : 5u);
        s.dispatch_threadgroups_indirect(use_p6p_dn ? dq_nax_p6p_dn_[b] : dq_nax_pipes_[dn_base + b],
                                         ind_dn.gpu_addr + uint64_t(b) * 12u, 128, 1, 1,
                                         bufs.data(), 6u, &p, static_cast<uint32_t>(sizeof(p)), 0);
    }
    *y_sorted = ys;
    *inv = invv;
    return Status::Ok();
}

// =========================================================================================================
// P6 Phase D: R <= 16 tree verify GDN / PLE / Ring host wrappers
// =========================================================================================================
namespace {

template <typename ByteT>
void pack_16_bytes(const std::array<ByteT, kMaxTreeRows>& src, qw4_u32 (&dst)[4]) noexcept {
    dst[0] = dst[1] = dst[2] = dst[3] = 0u;
    for (uint32_t i = 0; i < kMaxTreeRows; ++i) {
        dst[i >> 2u] |= uint32_t(static_cast<uint8_t>(src[i])) << ((i & 3u) * 8u);
    }
}

Status build_tree_routing(const std::array<int8_t, kMaxTreeRows>& parent, uint32_t rows, Qw4TreeRouting* out) {
    QW4_REQUIRE(rows > 0 && rows <= kMaxTreeRows, "tree_routing: rows must be 1..16");
    QW4_REQUIRE(parent[0] == -1, "tree_routing: root parent[0] must be -1");
    std::array<uint8_t, kMaxTreeRows> depth{};
    std::array<uint32_t, kMaxTreeRows> dp{};
    std::memset(out, 0, sizeof(*out));
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t rev[kMaxTreeRows] = {};
        uint32_t dlen = 0;
        int cur = int(r);
        while (cur >= 0) {
            QW4_REQUIRE(dlen < kMaxTreeRows, "tree_routing: cycle in parent[]");
            rev[dlen++] = uint8_t(cur);
            const int p = parent[cur];
            QW4_REQUIRE(p < cur, "tree_routing: parent must be < child (DFS preorder)");
            cur = p;
        }
        depth[r] = static_cast<uint8_t>(dlen - 1u);
        for (uint32_t j = 0; j < dlen; ++j) {
            const uint8_t node = rev[dlen - 1u - j];
            out->path_packed[(r << 2u) + (j >> 2u)] |= uint32_t(node) << ((j & 3u) * 8u);
        }
    }
    for (uint32_t i = 0; i < kMaxTreeRows; ++i) {
        dp[i >> 2u] |= uint32_t(depth[i]) << ((i & 3u) * 8u);
    }
    std::memcpy(out->depth_packed, dp.data(), sizeof(out->depth_packed));
    return Status::Ok();
}

} // namespace

Status Qwen4Kernels::init_tree16(MetalDevice& dev) {
    tree16_ready_ = false;
    for (size_t i = 0; i < kTree16KernelNames.size(); ++i) {
        Status st = dev.get_pipeline(kTree16KernelNames[i], &tree16_pipes_[i]);
        if (!st.ok()) {
            return Status::Err(st.code, std::string("Qwen4Kernels::init_tree16: ") + st.message);
        }
        if (!tree16_pipes_[i].valid()) {
            return Status::Err(ErrorCode::BackendError,
                               std::string("Qwen4Kernels::init_tree16: invalid pipeline ") + kTree16KernelNames[i]);
        }
    }
    QW4_REQUIRE(tree16_pipes_[1].max_threads_per_threadgroup >= 128u &&
                    tree16_pipes_[2].max_threads_per_threadgroup >= 128u,
                "init_tree16: GDN tree pipelines below 128 threads");
    // P6T fused tree GDN: optional (a miss only keeps the 4-dispatch chain).
    p6t_gdn_tree_fuse_ok_ = dev.get_pipeline("qw4_gdn_conv_recurrent_tree_p6t", &p6t_gdn_tree_fuse_).ok() &&
                            p6t_gdn_tree_fuse_.valid() && p6t_gdn_tree_fuse_.max_threads_per_threadgroup >= 128u;
    p6t_conv_gates_ok_ = dev.get_pipeline("qw4_gdn_conv_gates_tree_p6t", &p6t_conv_gates_).ok() &&
                         p6t_conv_gates_.valid() && p6t_conv_gates_.max_threads_per_threadgroup >= 256u;
    tree16_ready_ = true;
    return Status::Ok();
}

Status Qwen4Kernels::gdn_conv_gates_tree(MetalCommandStream& s, const GdnConvGatesTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_ && p6t_conv_gates_ok_,
                "gdn_conv_gates_tree: qw4_gdn_conv_gates_tree_p6t unavailable (call init_tree16)");
    const uint32_t C = a.channels;
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && C > 0 && a.hv > 0 && a.hv <= C,
                "gdn_conv_gates_tree: bad shape");
    QW4_REQUIRE(a.parent[0] == -1, "gdn_conv_gates_tree: parent[0] must be -1");
    for (uint32_t i = 1; i < a.rows; ++i) {
        QW4_REQUIRE(a.parent[i] >= 0 && uint32_t(a.parent[i]) < i,
                    "gdn_conv_gates_tree: parent[i] must satisfy 0 <= parent[i] < i");
    }
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(xs >= C && ys >= C && as >= a.hv && bs >= a.hv, "gdn_conv_gates_tree: bad strides");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, C, 2)) && has(a.y, span(a.rows, ys, C, 2)) &&
                    has(a.conv_state_in, uint64_t(3u) * C * 2u) && has(a.conv_w, uint64_t(C) * 4u * 2u),
                "gdn_conv_gates_tree: conv views too small");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u) &&
                    has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_conv_gates_tree: gate views too small");
    if (a.write_tape) {
        QW4_REQUIRE(a.tape_row_bytes > 0 && (a.tape_mixed_off % 2u) == 0 && (a.tape_row_bytes % 2u) == 0 &&
                        a.tape_row_bytes >= a.tape_mixed_off + C * 2u &&
                        has(a.tape, uint64_t(a.rows) * a.tape_row_bytes),
                    "gdn_conv_gates_tree: tape row / view too small");
    }
    Qw4GdnConvGatesTreeParams p{};
    p.rows = a.rows; p.channels = C; p.x_stride = xs; p.y_stride = ys; p.hv = a.hv; p.a_stride = as; p.b_stride = bs;
    p.write_tape = a.write_tape ? 1u : 0u; p.tape_row_bytes = a.tape_row_bytes; p.tape_mixed_off = a.tape_mixed_off;
    pack_16_bytes(a.parent, p.parent_packed);
    const std::array<BufferView, 11> bufs = {a.mixed, a.conv_state_in, a.conv_w, a.y,    a.a, a.b,
                                             a.a_log, a.dt_bias,       a.beta,   a.g,
                                             a.write_tape ? a.tape : a.mixed};
    encode(s, p6t_conv_gates_, ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_conv_recurrent_tree(MetalCommandStream& s, const GdnConvRecurrentTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_ && p6t_gdn_tree_fuse_ok_,
                "gdn_conv_recurrent_tree: qw4_gdn_conv_recurrent_tree_p6t unavailable (call init_tree16)");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && a.trunk_leaf < a.rows,
                "gdn_conv_recurrent_tree: rows must be 1..16 and trunk_leaf < rows");
    QW4_REQUIRE(a.parent[0] == -1, "gdn_conv_recurrent_tree: parent[0] must be -1");
    for (uint32_t i = 1; i < a.rows; ++i) {
        QW4_REQUIRE(a.parent[i] >= 0 && uint32_t(a.parent[i]) < i,
                    "gdn_conv_recurrent_tree: parent[i] must satisfy 0 <= parent[i] < i");
    }
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t xs = or_default(a.x_stride, width);
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint32_t tmo = or_default(a.tape_mixed_off, gdn_tape_mixed_off(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(xs >= width && as >= a.hv && bs >= a.hv, "gdn_conv_recurrent_tree: bad strides");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, width, 2)) && has(a.conv_state_in, uint64_t(3) * width * 2u) &&
                    has(a.conv_w, uint64_t(width) * QW4_GDN_CONV_K * 2u),
                "gdn_conv_recurrent_tree: conv views too small");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u),
                "gdn_conv_recurrent_tree: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_conv_recurrent_tree: state views too small");
    QW4_REQUIRE(!overlaps(a.state_in, a.state_out), "gdn_conv_recurrent_tree: state_out must not alias state_in");
    QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_conv_recurrent_tree: out view too small");
    if (a.write_tape) {
        QW4_REQUIRE(tmo >= gdn_tape_mixed_off(a.hk, a.hv) && (tmo % 2u) == 0 && trb >= tmo + width * 2u &&
                        (trb % 4u) == 0,
                    "gdn_conv_recurrent_tree: tape row too small / misaligned");
        QW4_REQUIRE(has(a.tape, uint64_t(a.rows) * trb), "gdn_conv_recurrent_tree: tape view too small");
    }
    Qw4GdnConvRecurrentTreeParams p{};
    p.rows = a.rows; p.hv = a.hv; p.hk = a.hk; p.x_stride = xs; p.a_stride = as; p.b_stride = bs;
    p.write_tape = a.write_tape ? 1u : 0u; p.tape_row_bytes = trb; p.tape_mixed_off = tmo; p.trunk_leaf = a.trunk_leaf;
    pack_16_bytes(a.parent, p.parent_packed);
    const std::array<BufferView, 11> bufs = {a.mixed, a.conv_state_in, a.conv_w,   a.a,         a.b,
                                             a.a_log, a.dt_bias,       a.state_in, a.state_out, a.out,
                                             a.write_tape ? a.tape : a.mixed};
    encode(s, p6t_gdn_tree_fuse_, 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_conv_tree(MetalCommandStream& s, const GdnConvTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "gdn_conv_tree: kernels not initialised (call init_tree16)");
    const uint32_t C = a.channels;
    const uint32_t xs = or_default(a.x_stride, C), ys = or_default(a.y_stride, C);
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && C > 0, "gdn_conv_tree: bad shape");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, C, 2)) && has(a.y, span(a.rows, ys, C, 2)),
                "gdn_conv_tree: x/y view too small");
    QW4_REQUIRE(has(a.state_in, uint64_t(3u) * C * 2u) && has(a.w, uint64_t(C) * 4u * 2u),
                "gdn_conv_tree: state_in/w view too small");
    Qw4GdnConvTreeParams p{};
    p.rows = a.rows; p.channels = C; p.x_stride = xs; p.y_stride = ys;
    pack_16_bytes(a.parent, p.parent_packed);
    const std::array<BufferView, 4> bufs = {a.mixed, a.state_in, a.w, a.y};
    encode(s, tree16_pipes_[0], ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_recurrent_tree(MetalCommandStream& s, const GdnRecurrentTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "gdn_recurrent_tree: kernels not initialised (call init_tree16)");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && a.trunk_leaf < a.rows, "gdn_recurrent_tree: bad shape");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs = or_default(a.qkv_stride, width);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4_REQUIRE(has(a.qkv, span(a.rows, qs, width, 2)), "gdn_recurrent_tree: qkv view too small");
    QW4_REQUIRE(has(a.beta, uint64_t(a.rows) * a.hv * 4u) && has(a.g, uint64_t(a.rows) * a.hv * 4u),
                "gdn_recurrent_tree: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_recurrent_tree: state views too small");
    QW4_REQUIRE(!overlaps(a.state_in, a.state_out), "gdn_recurrent_tree: state_out must not alias state_in");
    QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u), "gdn_recurrent_tree: out view too small");
    if (a.write_tape) {
        QW4_REQUIRE(trb >= gdn_tape_mixed_off(a.hk, a.hv), "gdn_recurrent_tree: tape row too small");
        QW4_REQUIRE(has(a.tape, uint64_t(a.rows) * trb), "gdn_recurrent_tree: tape view too small");
    }
    Qw4GdnTreeParams p{};
    p.rows = a.rows; p.hv = a.hv; p.hk = a.hk; p.qkv_stride = qs;
    p.tape_row_bytes = trb; p.trunk_leaf = a.trunk_leaf; p.write_tape = a.write_tape ? 1u : 0u;
    pack_16_bytes(a.parent, p.parent_packed);
    const std::array<BufferView, 7> bufs = {a.qkv, a.beta, a.g, a.state_in, a.out, a.state_out,
                                            a.write_tape ? a.tape : BufferView{}};
    encode(s, tree16_pipes_[1], 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_replay_tree(MetalCommandStream& s, const GdnReplayTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "gdn_replay_tree: kernels not initialised (call init_tree16)");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.chain_len > 0 && a.chain_len <= kMaxTreeRows, "gdn_replay_tree: chain_len out of range");
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    uint8_t max_node = 0;
    for (uint32_t i = 0; i < a.chain_len; ++i) {
        QW4_REQUIRE(a.chain[i] < kMaxTreeRows, "gdn_replay_tree: node index >= kMaxTreeRows");
        max_node = std::max(max_node, a.chain[i]);
    }
    QW4_REQUIRE(has(a.tape, uint64_t(max_node + 1u) * trb), "gdn_replay_tree: tape view too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "gdn_replay_tree: state views too small");
    Qw4GdnReplayTreeParams p{};
    p.rows = a.chain_len; p.hv = a.hv; p.hk = a.hk; p.tape_row_bytes = trb;
    pack_16_bytes(a.chain, p.chain_packed);
    const std::array<BufferView, 3> bufs = {a.tape, a.state_in, a.state_out};
    encode(s, tree16_pipes_[2], 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ring_commit_tree(MetalCommandStream& s, const RingCommitTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "ring_commit_tree: kernels not initialised (call init_tree16)");
    QW4_REQUIRE(a.lags > 0 && a.channels > 0 && a.accepted > 0 && a.accepted <= kMaxTreeRows,
                "ring_commit_tree: bad shape");
    QW4_REQUIRE(has(a.old_state, uint64_t(a.lags) * a.channels * 2u) &&
                    has(a.new_state, uint64_t(a.lags) * a.channels * 2u),
                "ring_commit_tree: state view too small");
    QW4_REQUIRE(!overlaps(a.old_state, a.new_state), "ring_commit_tree: new_state must not alias old_state");
    uint8_t max_node = 0;
    for (uint32_t i = 0; i < a.accepted; ++i) {
        QW4_REQUIRE(a.chain[i] < kMaxTreeRows, "ring_commit_tree: node index >= kMaxTreeRows");
        max_node = std::max(max_node, a.chain[i]);
    }
    QW4_REQUIRE(has(a.rows, uint64_t(max_node) * a.src_row_bytes + a.src_off_bytes + uint64_t(a.channels) * 2u),
                "ring_commit_tree: rows view too small");
    Qw4RingCommitTreeParams p{};
    p.lags = a.lags; p.channels = a.channels; p.accepted = a.accepted;
    p.src_row_bytes = a.src_row_bytes; p.src_off_bytes = a.src_off_bytes;
    pack_16_bytes(a.chain, p.chain_packed);
    const std::array<BufferView, 3> bufs = {a.old_state, a.rows, a.new_state};
    encode(s, tree16_pipes_[3], ceil_div(a.channels, 256u), a.lags, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::ple_conv_tree(MetalCommandStream& s, const PleConvTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "ple_conv_tree: kernels not initialised (call init_tree16)");
    const uint32_t C = a.channels;
    const uint32_t gns = or_default(a.gn_stride, C), gs = or_default(a.g_stride, C);
    const uint32_t xs = or_default(a.x_stride, C), ps = or_default(a.ple_stride, C);
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && C > 0, "ple_conv_tree: bad shape");
    QW4_REQUIRE(has(a.gn, span(a.rows, gns, C, 2)) && has(a.g, span(a.rows, gs, C, 2)) &&
                    has(a.x, span(a.rows, xs, C, 2)) && has(a.w, uint64_t(C) * 8u),
                "ple_conv_tree: view too small");
    QW4_REQUIRE(has(a.ring_in, uint64_t(QW4_PLE_CONV_LAGS) * C * 2u), "ple_conv_tree: ring_in view too small");
    if (a.write_ple) {
        QW4_REQUIRE(has(a.ple_out, span(a.rows, ps, C, 2)), "ple_conv_tree: ple_out view too small");
    }
    Qw4PleConvTreeParams p{};
    p.rows = a.rows; p.channels = C; p.gn_stride = gns; p.g_stride = gs;
    p.x_stride = xs; p.ple_stride = ps; p.write_ple = a.write_ple ? 1u : 0u;
    pack_16_bytes(a.parent, p.parent_packed);
    const std::array<BufferView, 6> bufs = {a.gn, a.ring_in, a.w, a.g, a.x,
                                            a.write_ple ? a.ple_out : BufferView{}};
    encode(s, tree16_pipes_[4], ceil_div(C, 256u), a.rows, 1, 256, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_compress_tree(MetalCommandStream& s, const QsaCompressTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "qsa_compress_tree: kernels not initialised (call init_tree16)");
    const uint32_t ks = or_default(a.k_stride, QW4_QSA_DIM);
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && ks >= QW4_QSA_DIM, "qsa_compress_tree: bad shape");
    QW4_REQUIRE(has(a.k_rows, span(a.rows, ks, QW4_QSA_DIM, 2)) &&
                    has(a.tail, QW4_QSA_RATIO * QW4_QSA_DIM * 2u) &&
                    has(a.w, QW4_QSA_DIM * 2u) && has(a.inv_freq, QW4_ROT_PAIRS * 4u) &&
                    has(a.virt_pool, uint64_t(a.rows) * 4u * QW4_QSA_DIM * 2u),
                "qsa_compress_tree: view too small");
    Qw4QsaCompressTreeParams p{};
    p.rows = a.rows; p.pos0 = a.pos0; p.k_stride = ks; p.eps = a.eps;
    QW4_TRY(build_tree_routing(a.parent, a.rows, &p.rt));
    const std::array<BufferView, 5> bufs = {a.k_rows, a.tail, a.w, a.inv_freq, a.virt_pool};
    encode(s, tree16_pipes_[5], 4u, a.rows, 1u, QW4_QSA_DIM, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::qsa_score_tree(MetalCommandStream& s, const QsaScoreTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "qsa_score_tree: kernels not initialised (call init_tree16)");
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && a.n_heads > 0, "qsa_score_tree: bad shape");
    const uint32_t qhs = or_default(a.q_head_stride, QW4_QSA_DIM);
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * qhs);
    const uint32_t cg_base = a.pos0 / QW4_QSA_RATIO;
    uint32_t max_depth = 0;
    for (uint32_t r = 0; r < a.rows; ++r) {
        int cur = int(r);
        uint32_t d = 0;
        while (cur > 0) {
            cur = a.parent[cur];
            ++d;
        }
        max_depth = std::max(max_depth, d);
    }
    const uint32_t ng = (a.pos0 + max_depth + 1u) / QW4_QSA_RATIO;
    if (ng == 0u) return Status::Ok();
    const uint32_t ss = or_default(a.score_stride, ng);
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.n_heads, qhs, QW4_QSA_DIM, 2)) &&
                    has(a.virt_pool, uint64_t(a.rows) * 4u * QW4_QSA_DIM * 2u) &&
                    has(a.scores, uint64_t(a.rows) * ss * 4u),
                "qsa_score_tree: view too small");
    QW4_REQUIRE(cg_base == 0u || has(a.pool, uint64_t(cg_base) * QW4_QSA_DIM * 2u),
                "qsa_score_tree: pool view too small");
    Qw4QsaScoreTreeParams p{};
    p.rows = a.rows; p.pos0 = a.pos0; p.n_groups = ng; p.n_heads = a.n_heads;
    p.q_row_stride = qrs; p.q_head_stride = qhs; p.score_stride = ss;
    QW4_TRY(build_tree_routing(a.parent, a.rows, &p.rt));
    const std::array<BufferView, 4> bufs = {a.q, a.pool, a.virt_pool, a.scores};
    encode(s, tree16_pipes_[6], ceil_div(ng, 256u), a.rows, 1u, 256u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::attn_decode_tree(MetalCommandStream& s, const AttnDecodeTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "attn_decode_tree: kernels not initialised (call init_tree16)");
    QW4_REQUIRE(a.rows > 0 && a.rows <= kMaxTreeRows && a.heads > 0 && a.hk > 0 && (a.heads % a.hk) == 0,
                "attn_decode_tree: bad head geometry");
    QW4_REQUIRE(a.head_dim >= 32u && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (a.head_dim % 32u) == 0 &&
                    a.page_tokens > 0,
                "attn_decode_tree: bad head_dim / page_tokens");
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_default(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_default(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    QW4_REQUIRE(has(a.q, span(a.rows, qrs, 0, 2) + span(a.heads, qhs, a.head_dim, 2)) &&
                    has(a.gate, span(a.rows, grs, 0, 2) + span(a.heads, ghs, a.head_dim, 2)) &&
                    has(a.out, span(a.rows, ors, 0, 2) + span(a.heads, ohs, a.head_dim, 2)) &&
                    has(a.tree_k, uint64_t(a.rows) * a.hk * a.head_dim * 2u) &&
                    has(a.tree_v, uint64_t(a.rows) * a.hk * a.head_dim * 2u) &&
                    a.k_pool.valid() && a.v_pool.valid(),
                "attn_decode_tree: view too small");
    const float sc = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));
    Qw4TreeRouting rt{};
    QW4_TRY(build_tree_routing(a.parent, a.rows, &rt));

    const bool use_split = opts_.split_kv && a.rows <= kAttnPartRows && a.heads <= kAttnPartHeads &&
                           (a.head_dim % 8u) == 0 && (qhs % 8u) == 0 && (qrs % 8u) == 0 &&
                           a16(a.q) && a16(a.k_pool) && a16(a.v_pool) &&
                           a16(a.tree_k) && a16(a.tree_v) && a.slots.valid() &&
                           has(a.slots, uint64_t(a.rows) * sizeof(Qw4AttnSlot));
    if (use_split) {
        Qw4AttnSplitTreeParams p{};
        p.base.rows = a.rows; p.base.pos0 = a.pos0; p.base.heads = a.heads; p.base.hk = a.hk;
        p.base.head_dim = a.head_dim; p.base.page_tokens = a.page_tokens;
        p.base.q_row_stride = qrs; p.base.q_head_stride = qhs;
        p.base.g_row_stride = grs; p.base.g_head_stride = ghs;
        p.base.o_row_stride = ors; p.base.o_head_stride = ohs;
        p.base.sparse = 0u; p.base.sel_stride = a.sel_stride; p.base.scale = sc;
        p.base.batched = 1u; p.base.max_splits = kAttnMaxSplits; p.base.min_chunk = kAttnMinChunk;
        p.rt = rt;

        const MetalBuffer& pb = attn_part_[attn_ring_];
        attn_ring_ ^= 1u;
        const BufferView po = pb.view(0, kAttnPartOBytes);
        const BufferView pml = pb.view(kAttnPartOBytes, kAttnPartBytes - kAttnPartOBytes);
        const std::array<BufferView, 8> sb = {a.q, a.k_pool, a.v_pool, a.tree_k, a.tree_v, a.slots, po, pml};
        encode(s, tree16_pipes_[7], a.hk, kAttnMaxSplits, a.rows, 256u, sb, p);
        barrier(s);
        const std::array<BufferView, 6> mb = {a.gate, a.sel_count, a.slots, po, pml, a.out};
        encode(s, pipeline(Kernel::AttnMerge), a.heads, a.rows, 1u, 256u, mb, p.base);
        return Status::Ok();
    }

    const uint32_t last_page = a.pos0 > 0 ? (a.pos0 - 1u) / a.page_tokens : 0u;
    QW4_REQUIRE(has(a.page_table, uint64_t(last_page + 1u) * 4u), "attn_decode_tree: page_table too small");
    Qw4AttnDecodeTreeParams p{};
    p.base.rows = a.rows; p.base.pos0 = a.pos0; p.base.heads = a.heads; p.base.hk = a.hk;
    p.base.head_dim = a.head_dim; p.base.page_tokens = a.page_tokens;
    p.base.q_row_stride = qrs; p.base.q_head_stride = qhs;
    p.base.g_row_stride = grs; p.base.g_head_stride = ghs;
    p.base.o_row_stride = ors; p.base.o_head_stride = ohs;
    p.base.sparse = 0u; p.base.sel_stride = a.sel_stride; p.base.scale = sc;
    p.budget_groups = a.budget_groups;
    p.rt = rt;
    const std::array<BufferView, 10> bufs = {a.q, a.gate, a.k_pool, a.v_pool, a.page_table,
                                             a.sel, a.sel_count, a.tree_k, a.tree_v, a.out};
    encode(s, tree16_pipes_[8], a.heads, a.rows, 1u, 256u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::kv_append_tree(MetalCommandStream& s, const KvAppendTreeArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "kv_append_tree: kernels not initialised (call init_tree16)");
    QW4_REQUIRE(a.accepted > 0 && a.accepted <= kMaxTreeRows && a.hk > 0 && a.head_dim > 0 && a.page_tokens > 0,
                "kv_append_tree: bad shape");
    const uint32_t width = a.hk * a.head_dim;
    const uint32_t krs = or_default(a.k_row_stride, width), vrs = or_default(a.v_row_stride, width);
    uint8_t max_node = 0;
    for (uint32_t i = 0; i < a.accepted; ++i) {
        QW4_REQUIRE(a.chain[i] < kMaxTreeRows, "kv_append_tree: chain node >= 16");
        max_node = std::max(max_node, a.chain[i]);
    }
    const uint32_t last_page = (a.pos0 + a.accepted - 1u) / a.page_tokens;
    QW4_REQUIRE(has(a.tree_k, span(max_node + 1u, krs, width, 2)) &&
                    has(a.tree_v, span(max_node + 1u, vrs, width, 2)) &&
                    has(a.page_table, uint64_t(last_page + 1u) * 4u) &&
                    a.k_pool.valid() && a.v_pool.valid(),
                "kv_append_tree: view too small");
    Qw4KvAppendTreeParams p{};
    p.accepted = a.accepted; p.pos0 = a.pos0; p.hk = a.hk; p.head_dim = a.head_dim;
    p.page_tokens = a.page_tokens; p.k_row_stride = krs; p.v_row_stride = vrs;
    pack_16_bytes(a.chain, p.chain_packed);
    const std::array<BufferView, 5> bufs = {a.tree_k, a.tree_v, a.page_table, a.k_pool, a.v_pool};
    encode(s, tree16_pipes_[9], ceil_div(width, 256u), a.accepted, 1u, 256u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gather_rows_bf16(MetalCommandStream& s, const GatherRowsArgs& a) const {
    QW4_REQUIRE(tree16_ready_, "gather_rows_bf16: kernels not initialised (call init_tree16)");
    QW4_REQUIRE(a.accepted > 0 && a.accepted <= kMaxTreeRows && a.cols > 0, "gather_rows_bf16: bad shape");
    const uint32_t ss = or_default(a.src_stride, a.cols), ds = or_default(a.dst_stride, a.cols);
    uint8_t max_node = 0;
    for (uint32_t i = 0; i < a.accepted; ++i) {
        QW4_REQUIRE(a.chain[i] < kMaxTreeRows, "gather_rows_bf16: chain node >= 16");
        max_node = std::max(max_node, a.chain[i]);
    }
    QW4_REQUIRE(!overlaps(a.src, a.dst), "gather_rows_bf16: dst must not alias src");
    QW4_REQUIRE(has(a.src, span(max_node + 1u, ss, a.cols, 2)) && has(a.dst, span(a.accepted, ds, a.cols, 2)),
                "gather_rows_bf16: view too small");
    Qw4GatherRowsParams p{};
    p.accepted = a.accepted; p.cols = a.cols; p.src_stride = ss; p.dst_stride = ds;
    pack_16_bytes(a.chain, p.chain_packed);
    const std::array<BufferView, 2> bufs = {a.src, a.dst};
    encode(s, tree16_pipes_[10], ceil_div(a.cols, 256u), a.accepted, 1u, 256u, bufs, p);
    return Status::Ok();
}

// =========================================================================================================
// Phase I: GDN conv4+recurrent+gates, rmsnorm+wht128, Q4 top-16, Q2-g64 MTP draft head
// =========================================================================================================
Status Qwen4Kernels::gdn_conv_recurrent_gates(MetalCommandStream& s, const GdnConvRecurrentGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv_recurrent_gates: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.rows > 0 && a.rows <= QW4_MAX_ROWS, "gdn_conv_recurrent_gates: rows must be 1..8");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t xs = or_default(a.x_stride, width);
    const uint32_t trb = or_default(a.tape_row_bytes, gdn_tape_row_bytes(a.hk, a.hv));
    const uint32_t tmo = or_default(a.tape_mixed_off, gdn_tape_mixed_off(a.hk, a.hv));
    const uint64_t cbytes = uint64_t(3) * width * 2u;
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(xs >= width && as >= a.hv && bs >= a.hv, "gdn_conv_recurrent_gates: bad strides");
    QW4_REQUIRE(!overlaps(a.conv_state_in, a.conv_state_out),
                "gdn_conv_recurrent_gates: conv_state_out must not alias conv_state_in");
    QW4_REQUIRE(has(a.mixed, span(a.rows, xs, width, 2)) && has(a.conv_state_in, cbytes) &&
                    has(a.conv_state_out, cbytes) && has(a.conv_w, uint64_t(width) * QW4_GDN_CONV_K * 2u),
                "gdn_conv_recurrent_gates: conv views too small");
    QW4_REQUIRE(has(a.a, span(a.rows, as, a.hv, 2)) && has(a.b, span(a.rows, bs, a.hv, 2)) &&
                    has(a.a_log, uint64_t(a.hv) * 2u) && has(a.dt_bias, uint64_t(a.hv) * 2u),
                "gdn_conv_recurrent_gates: gate views too small");
    QW4_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes),
                "gdn_conv_recurrent_gates: state views too small");
    if (a.write_out) {
        QW4_REQUIRE(has(a.out, uint64_t(a.rows) * a.hv * QW4_GDN_DV * 2u),
                    "gdn_conv_recurrent_gates: out view too small");
    }
    const bool wt = a.write_tape && a.rows > 1;
    if (a.write_tape) {
        QW4_REQUIRE(tmo >= gdn_tape_mixed_off(a.hk, a.hv) && trb >= tmo + width * 2u,
                    "gdn_conv_recurrent_gates: tape row too small");
        QW4_REQUIRE(!wt || has(a.tape, uint64_t(a.rows - 1) * trb), "gdn_conv_recurrent_gates: tape view too small");
    }
    Qw4GdnConvRecurrentGatesParams p{a.rows, a.hv, a.hk, xs, a.write_out ? 1u : 0u, wt ? 1u : 0u,
                                     trb,    tmo,  as,   bs, 0u,                    0u};
    const BufferView outv = a.write_out ? a.out : a.mixed;
    const BufferView tv = wt ? a.tape : a.mixed;
    const std::array<BufferView, 12> bufs = {a.mixed,  a.conv_state_in, a.conv_w, a.conv_state_out,
                                             a.a,      a.b,             a.a_log,  a.dt_bias,
                                             a.state_in, a.state_out,   outv,     tv};
    encode(s, pipeline(Kernel::GdnConvRecurrentGates), 4, a.hv, 1, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::gdn_conv_recurrent_batch_gates(MetalCommandStream& s,
                                                    const GdnConvRecurrentBatchGatesArgs& a) const {
    QW4_REQUIRE(ready_, "gdn_conv_recurrent_batch_gates: kernels not initialised");
    QW4_TRY(check_gdn_heads(a.hv, a.hk));
    QW4_REQUIRE(a.batch > 0 && a.batch <= QW4_MAX_BATCH && a.rows > 0 && a.rows <= QW4_MAX_ROWS,
                "gdn_conv_recurrent_batch_gates: batch 1..16 and rows 1..8 required");
    const uint32_t width = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t xs = or_default(a.x_stride, width);
    const uint32_t as = or_default(a.a_stride, a.hv), bs = or_default(a.b_stride, a.hv);
    QW4_REQUIRE(xs >= width && as >= a.hv && bs >= a.hv, "gdn_conv_recurrent_batch_gates: bad strides");
    QW4_REQUIRE(has(a.slots, uint64_t(a.batch) * sizeof(Qw4GdnConvBatchGatesSlot)) &&
                    has(a.conv_w, uint64_t(width) * QW4_GDN_CONV_K * 2u),
                "gdn_conv_recurrent_batch_gates: slots / conv_w view too small");
    QW4_REQUIRE(has(a.a, span(a.batch * a.rows, as, a.hv, 2)) &&
                    has(a.b, span(a.batch * a.rows, bs, a.hv, 2)) && has(a.a_log, uint64_t(a.hv) * 2u) &&
                    has(a.dt_bias, uint64_t(a.hv) * 2u),
                "gdn_conv_recurrent_batch_gates: gate views too small");
    Qw4GdnConvRecurrentGatesParams p{a.rows, a.hv, a.hk, xs, a.write_out ? 1u : 0u, 0u,
                                     0u,     0u,   as,   bs, a.rows * as,           a.rows * bs};
    const std::array<BufferView, 6> bufs = {a.slots, a.conv_w, a.a, a.b, a.a_log, a.dt_bias};
    encode(s, pipeline(Kernel::GdnConvRecurrentBatchGates), 4, a.hv, a.batch, 128, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::rmsnorm_wht128(MetalCommandStream& s, const RmsNormWhtArgs& a) const {
    QW4_REQUIRE(ready_, "rmsnorm_wht128: kernels not initialised");
    const uint32_t L = a.seg_len;
    QW4_REQUIRE(a.rows > 0 && a.n_seg > 0 && L >= 128u && (L % 128u) == 0,
                "rmsnorm_wht128: bad rows / n_seg / seg_len");
    const uint32_t xss = or_default(a.x_seg_stride, L);
    const uint32_t yss = or_default(a.y_seg_stride, L);
    const uint32_t xrs = or_default(a.x_row_stride, a.n_seg * xss);
    const uint32_t yrs = or_default(a.y_row_stride, a.n_seg * yss);
    const uint32_t wl = or_default(a.w_len, L);
    const uint32_t oe = a.out_bf16 ? 2u : 4u;
    QW4_REQUIRE(xss >= L && yss >= L && xrs >= a.n_seg * xss && yrs >= a.n_seg * yss && (wl % L) == 0,
                "rmsnorm_wht128: bad strides / w_len");
    QW4_REQUIRE((xss % 4u) == 0 && (xrs % 4u) == 0 && (yss % 4u) == 0 && (yrs % 4u) == 0,
                "rmsnorm_wht128: strides must be multiples of 4 elements");
    QW4_REQUIRE((a.x.gpu_addr & 7u) == 0 && (a.w.gpu_addr & 7u) == 0 &&
                    (a.out.gpu_addr & (a.out_bf16 ? 7u : 15u)) == 0,
                "rmsnorm_wht128: misaligned views");
    QW4_REQUIRE(a.sign_mode <= 2u && has(a.x, span(a.rows, xrs, 0, 2) + span(a.n_seg, xss, L, 2)) &&
                    has(a.w, uint64_t(wl) * 2u) &&
                    has(a.out, span(a.rows, yrs, 0, oe) + span(a.n_seg, yss, L, oe)),
                "rmsnorm_wht128: view too small");
    const uint32_t total_cols = a.n_seg * L;
    QW4_REQUIRE(a.sign_mode != 1u || has(a.sign_bits, uint64_t(total_cols / 32u) * 4u),
                "rmsnorm_wht128: sign_bits too small");
    Qw4RmsNormWhtParams p{};
    p.rows = a.rows; p.n_seg = a.n_seg; p.seg_len = L;
    p.x_row_stride = xrs; p.x_seg_stride = xss; p.y_row_stride = yrs; p.y_seg_stride = yss;
    p.w_len = wl; p.add_one = a.add_one ? 1u : 0u; p.eps = a.eps;
    p.sign_mode = a.sign_mode; p.flags = a.out_bf16 ? 1u : 0u;
    p.seed_lo = static_cast<uint32_t>(a.seed); p.seed_hi = static_cast<uint32_t>(a.seed >> 32);
    const BufferView sb = a.sign_mode == 1u ? a.sign_bits : a.x;
    const std::array<BufferView, 4> bufs = {a.x, a.w, sb, a.out};
    encode(s, pipeline(Kernel::RmsNormWht128), a.n_seg, a.rows, 1u, 256u, bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q4_top16(MetalCommandStream& s, const HeadQ4Top16Args& a) const {
    QW4_REQUIRE(ready_, "head_q4_top16: kernels not initialised");
    Kernel kt = Kernel::Count;
    if (a.d == 512u) kt = Kernel::HeadQ4Top16Stage1C1;
    else if (a.d == 1024u) kt = Kernel::HeadQ4Top16Stage1C2;
    else if (a.d == 2048u) kt = Kernel::HeadQ4Top16Stage1C4;
    QW4_REQUIRE(a.vocab > 0 && a.vocab <= 262144u && a.rows >= 1u && a.rows <= 7u && kt != Kernel::Count,
                "head_q4_top16: rows must be 1..7, vocab <= 262144, d in {512, 1024, 2048}");
    const uint32_t nb = top16_blocks(a.vocab);
    QW4_REQUIRE(a16(a.x) && a16(a.q4) && (a.scales.gpu_addr & 1u) == 0, "head_q4_top16: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.rows) * a.d * 2u) && has(a.q4, head_q4_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)) &&
                    has(a.blk_val, uint64_t(a.rows) * nb * 16u * 4u) &&
                    has(a.blk_id, uint64_t(a.rows) * nb * 16u * 4u) &&
                    has(a.out_val, uint64_t(a.rows) * 16u * 4u) &&
                    has(a.out_id, uint64_t(a.rows) * 16u * 4u),
                "head_q4_top16: view too small");
    Qw4HeadQ4Top16Params p{a.vocab, a.d, a.rows, nb};
    const std::array<BufferView, 5> b1 = {a.x, a.q4, a.scales, a.blk_val, a.blk_id};
    encode(s, pipeline(kt), nb, 1u, 1u, 256u, b1, p);
    barrier(s);
    Qw4Top16Params tp{a.vocab, a.rows, nb, 0u};
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.out_val, a.out_id};
    encode(s, pipeline(Kernel::LogitsTop16Stage2), 1u, a.rows, 1u, 256u, b2, tp);
    return Status::Ok();
}

Status Qwen4Kernels::head_quantize_q2_bf16(MetalCommandStream& s, const HeadQ2QuantArgs& a) const {
    QW4_REQUIRE(ready_, "head_quantize_q2_bf16: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 64u) == 0, "head_quantize_q2_bf16: d % 64 == 0 required");
    QW4_REQUIRE(a16(a.w) && a16(a.q2) && (a.scales.gpu_addr & 1u) == 0, "head_quantize_q2_bf16: misaligned views");
    QW4_REQUIRE(has(a.w, uint64_t(a.vocab) * a.d * 2u) && has(a.q2, head_q2_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "head_quantize_q2_bf16: view too small");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "head_quantize_q2_bf16: too many groups for a 1D grid");
    Qw4HeadQ2Params p{a.vocab, a.d, a.d / 64u, 0u};
    const std::array<BufferView, 3> bufs = {a.w, a.q2, a.scales};
    encode(s, pipeline(Kernel::HeadQuantizeQ2Bf16), static_cast<uint32_t>((groups + 255u) / 256u), 1u, 1u, 256u,
           bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::dq_head_quantize_q2(MetalCommandStream& s, const DqHeadQ2QuantArgs& a) const {
    QW4_REQUIRE(ready_, "dq_head_quantize_q2: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 128u) == 0 && (a.group_size == 64u || a.group_size == 128u),
                "dq_head_quantize_q2: d % 128 == 0 and group_size in {64, 128} required");
    QW4_REQUIRE(a16(a.q) && a16(a.q2) && (a.s.gpu_addr & 1u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "dq_head_quantize_q2: misaligned views");
    QW4_REQUIRE(has(a.q, uint64_t(a.vocab) * a.d) && has(a.s, uint64_t(a.vocab) * (a.d / a.group_size) * 2u) &&
                    has(a.q2, head_q2_bytes(a.vocab, a.d)) && has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "dq_head_quantize_q2: view too small");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "dq_head_quantize_q2: too many groups for a 1D grid");
    Qw4HeadQ2DqParams p{a.vocab, a.d, a.d / 64u, a.group_size, a.scale_bf16 ? 1u : 0u, 0u, 0u, 0u};
    const std::array<BufferView, 4> bufs = {a.q, a.s, a.q2, a.scales};
    encode(s, pipeline(Kernel::HeadQuantizeQ2DqI8), static_cast<uint32_t>((groups + 255u) / 256u), 1u, 1u, 256u,
           bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q2_argmax(MetalCommandStream& s, const HeadQ2ArgmaxArgs& a) const {
    QW4_REQUIRE(ready_, "head_q2_argmax: kernels not initialised");
    Kernel k1 = Kernel::Count;
    if (a.d == 512u) k1 = Kernel::HeadQ2ArgmaxStage1C1;
    else if (a.d == 1024u) k1 = Kernel::HeadQ2ArgmaxStage1C2;
    else if (a.d == 2048u) k1 = Kernel::HeadQ2ArgmaxStage1C4;
    QW4_REQUIRE(a.vocab > 0 && k1 != Kernel::Count, "head_q2_argmax: d must be 512, 1024 or 2048");
    const uint32_t nb = head_q4_blocks(a.vocab);
    QW4_REQUIRE(a16(a.x) && a16(a.q2) && (a.scales.gpu_addr & 1u) == 0, "head_q2_argmax: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.d) * 2u) && has(a.q2, head_q2_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)) && has(a.blk_val, uint64_t(nb) * 4u) &&
                    has(a.blk_id, uint64_t(nb) * 4u) && has(a.out_id, 4u) && has(a.out_val, 4u),
                "head_q2_argmax: view too small");
    Qw4HeadQ2Params p{a.vocab, a.d, a.d / 64u, nb};
    const std::array<BufferView, 5> b1 = {a.x, a.q2, a.scales, a.blk_val, a.blk_id};
    encode(s, pipeline(k1), nb, 1u, 1u, 256u, b1, p);
    barrier(s);
    Qw4HeadQ4Params sp{a.vocab, a.d, a.d / 64u, nb};
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.out_id, a.out_val};
    encode(s, pipeline(Kernel::HeadQ4ArgmaxStage2), 1u, 1u, 1u, 1024u, b2, sp);
    return Status::Ok();
}

// =========================================================================================================
// Phase N: Q1-g64 coarse-to-fine MTP draft head, fused MTP fc_hc_write, tiled BF16 router GEMM
// =========================================================================================================
namespace {
// Host mirrors of the `.metal`-local param structs (field order verified against qw4_head_screen.metal /
// qw4_norm_hc.metal; tests/qwen4/test_qwen4_kernels.mm `p6n_wrappers` pins each field through the wrappers).
struct Qw4HeadQ1Params {
    uint32_t vocab;
    uint32_t d;         // % 64 == 0 (quantize / prep), 512 / 1024 / 2048 (stage 1)
    uint32_t groups;    // d / 64
    uint32_t n_blocks;  // stage-1 threadgroups
};
static_assert(sizeof(Qw4HeadQ1Params) == 16 && offsetof(Qw4HeadQ1Params, vocab) == 0 &&
                  offsetof(Qw4HeadQ1Params, d) == 4 && offsetof(Qw4HeadQ1Params, groups) == 8 &&
                  offsetof(Qw4HeadQ1Params, n_blocks) == 12,
              "Qw4HeadQ1Params layout mismatch (qw4_head_screen.metal)");
struct Qw4MtpFcHcParams {
    uint32_t rows;          // n tokens
    uint32_t d;             // D (fc_e / fc_h are [D, D])
    uint32_t hc_count;      // streams (<= 4)
    uint32_t x_stride;      // elements between men rows and between mn rows
    uint32_t x_row_stride;  // elements between X rows
    uint32_t inj_stride;    // elements between inj rows
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(Qw4MtpFcHcParams) == 32 && offsetof(Qw4MtpFcHcParams, rows) == 0 &&
                  offsetof(Qw4MtpFcHcParams, d) == 4 && offsetof(Qw4MtpFcHcParams, hc_count) == 8 &&
                  offsetof(Qw4MtpFcHcParams, x_stride) == 12 && offsetof(Qw4MtpFcHcParams, x_row_stride) == 16 &&
                  offsetof(Qw4MtpFcHcParams, inj_stride) == 20,
              "Qw4MtpFcHcParams layout mismatch (qw4_norm_hc.metal)");
static_assert(sizeof(Qw4HeadQ4ShortlistParams) == 16 && offsetof(Qw4HeadQ4ShortlistParams, shortlist) == 4 &&
                  offsetof(Qw4HeadQ4ShortlistParams, d) == 8 && offsetof(Qw4HeadQ4ShortlistParams, n_blocks) == 12,
              "Qw4HeadQ4ShortlistParams (rerank: {vocab, n_cand, d, n_blocks}) layout mismatch");
static_assert(offsetof(Qw4GemvParams, rows) == 8 && offsetof(Qw4GemvParams, out_f32) == 20 &&
                  offsetof(Qw4GemvParams, hc_act) == 40,
              "Qw4GemvParams layout (router GEMM shares the qw4_bf16_gemv ABI)");

inline Kernel head_q1_stage1_kernel(uint32_t d, HeadQ1Mode m) noexcept {
    const bool t1 = m == HeadQ1Mode::Top1B256;
    switch (d) {
    case 512u:  return t1 ? Kernel::HeadQ1Top1Stage1C1 : Kernel::HeadQ1Top2Stage1C1;
    case 1024u: return t1 ? Kernel::HeadQ1Top1Stage1C2 : Kernel::HeadQ1Top2Stage1C2;
    case 2048u: return t1 ? Kernel::HeadQ1Top1Stage1C4 : Kernel::HeadQ1Top2Stage1C4;
    default:    return Kernel::Count;
    }
}

inline Kernel head_q4_rerank_kernel(uint32_t d) noexcept {
    switch (d) {
    case 512u:  return Kernel::HeadQ4RerankStage2C1S1;
    case 1024u: return Kernel::HeadQ4RerankStage2C2S1;
    case 2048u: return Kernel::HeadQ4RerankStage2C4S1;
    default:    return Kernel::Count;
    }
}
} // namespace

Status Qwen4Kernels::head_quantize_q1_g64(MetalCommandStream& s, const HeadQ1QuantArgs& a) const {
    QW4_REQUIRE(ready_, "head_quantize_q1_g64: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 64u) == 0, "head_quantize_q1_g64: d must be a multiple of 64");
    QW4_REQUIRE(a16(a.w) && (a.q1.gpu_addr & 7u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "head_quantize_q1_g64: w must be 16-byte aligned, q1 8-byte, scales 2-byte");
    QW4_REQUIRE(has(a.w, uint64_t(a.vocab) * a.d * 2u) && has(a.q1, head_q1_bytes(a.vocab, a.d)) &&
                    has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "head_quantize_q1_g64: view too small");
    QW4_REQUIRE(!overlaps(a.q1, a.scales) && !overlaps(a.w, a.q1) && !overlaps(a.w, a.scales),
                "head_quantize_q1_g64: outputs must not alias");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "head_quantize_q1_g64: too many groups for a 1D grid");
    const Qw4HeadQ1Params p{a.vocab, a.d, a.d / 64u, 0u};
    const std::array<BufferView, 3> bufs = {a.w, a.q1, a.scales};
    encode(s, pipeline(Kernel::HeadQuantizeQ1G64Bf16), static_cast<uint32_t>((groups + 255u) / 256u), 1u, 1u, 256u,
           bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::dq_head_quantize_q1_g64(MetalCommandStream& s, const DqHeadQ1QuantArgs& a) const {
    QW4_REQUIRE(ready_, "dq_head_quantize_q1_g64: kernels not initialised");
    QW4_REQUIRE(a.vocab > 0 && a.d > 0 && (a.d % 64u) == 0 && (a.group_size == 64u || a.group_size == 128u) &&
                    (a.d % a.group_size) == 0,
                "dq_head_quantize_q1_g64: d % 64 == 0, group_size in {64, 128} dividing d required");
    QW4_REQUIRE(a16(a.q) && (a.s.gpu_addr & 1u) == 0 && (a.q1.gpu_addr & 7u) == 0 && (a.scales.gpu_addr & 1u) == 0,
                "dq_head_quantize_q1_g64: misaligned views");
    QW4_REQUIRE(has(a.q, uint64_t(a.vocab) * a.d) && has(a.s, uint64_t(a.vocab) * (a.d / a.group_size) * 2u) &&
                    has(a.q1, head_q1_bytes(a.vocab, a.d)) && has(a.scales, head_q4_scale_bytes(a.vocab, a.d)),
                "dq_head_quantize_q1_g64: view too small");
    QW4_REQUIRE(!overlaps(a.q1, a.scales), "dq_head_quantize_q1_g64: outputs must not alias");
    const uint64_t groups = uint64_t(a.vocab) * (a.d / 64u);
    QW4_REQUIRE(groups <= 0xFFFFFF00ull, "dq_head_quantize_q1_g64: too many groups for a 1D grid");
    const Qw4HeadQ2DqParams p{a.vocab, a.d, a.d / 64u, a.group_size, a.scale_bf16 ? 1u : 0u, 0u, 0u, 0u};
    const std::array<BufferView, 4> bufs = {a.q, a.s, a.q1, a.scales};
    encode(s, pipeline(Kernel::DqHeadQuantizeQ1G64), static_cast<uint32_t>((groups + 255u) / 256u), 1u, 1u, 256u,
           bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::head_q1_rerank_argmax(MetalCommandStream& s, const HeadQ1RerankArgs& a) const {
    QW4_REQUIRE(ready_, "head_q1_rerank_argmax: kernels not initialised");
    QW4_REQUIRE(a.mode == HeadQ1Mode::Top2B128 || a.mode == HeadQ1Mode::Top1B256, "head_q1_rerank_argmax: bad mode");
    const Kernel k1 = head_q1_stage1_kernel(a.d, a.mode);
    const Kernel kr = head_q4_rerank_kernel(a.d);
    QW4_REQUIRE(a.vocab > 0 && k1 != Kernel::Count && kr != Kernel::Count,
                "head_q1_rerank_argmax: d must be 512, 1024 or 2048");
    const uint32_t G = a.d / 64u;
    const uint32_t nb1 = a.mode == HeadQ1Mode::Top1B256 ? ceil_div(a.vocab, 256u) : ceil_div(a.vocab, 128u);
    const uint32_t nc = head_q1_cands(a.vocab, a.mode);
    const uint32_t nb2 = head_q1_rerank_blocks(nc);
    QW4_REQUIRE(a16(a.x) && (a.q1.gpu_addr & 7u) == 0 && (a.q1_scales.gpu_addr & 1u) == 0 && a16(a.q4) &&
                    (a.q4_scales.gpu_addr & 1u) == 0 && (a.xq.gpu_addr & 3u) == 0 && (a.cand_id.gpu_addr & 3u) == 0 &&
                    (a.cand_val.gpu_addr & 3u) == 0 && (a.blk_val.gpu_addr & 3u) == 0 &&
                    (a.blk_id.gpu_addr & 3u) == 0 && (a.out_id.gpu_addr & 3u) == 0 && (a.out_val.gpu_addr & 3u) == 0,
                "head_q1_rerank_argmax: misaligned views");
    QW4_REQUIRE(has(a.x, uint64_t(a.d) * 2u) && has(a.q1, head_q1_bytes(a.vocab, a.d)) &&
                    has(a.q1_scales, head_q4_scale_bytes(a.vocab, a.d)) && has(a.q4, head_q4_bytes(a.vocab, a.d)) &&
                    has(a.q4_scales, head_q4_scale_bytes(a.vocab, a.d)) && has(a.xq, head_q1_xq_bytes(a.d)) &&
                    has(a.cand_id, uint64_t(nc) * 4u) && has(a.cand_val, uint64_t(nc) * 4u) &&
                    has(a.blk_val, uint64_t(nb2) * 4u) && has(a.blk_id, uint64_t(nb2) * 4u) && has(a.out_id, 4u) &&
                    has(a.out_val, 4u),
                "head_q1_rerank_argmax: view too small");
    QW4_REQUIRE(!overlaps(a.xq, a.x) && !overlaps(a.cand_id, a.cand_val) && !overlaps(a.blk_val, a.blk_id) &&
                    !overlaps(a.out_id, a.out_val),
                "head_q1_rerank_argmax: scratch views must not alias");
    const Qw4HeadQ1Params p1{a.vocab, a.d, G, nb1};
    const std::array<BufferView, 2> b0 = {a.x, a.xq};
    encode(s, pipeline(Kernel::HeadQ1PrepX), G, 1u, 1u, 32u, b0, p1);
    barrier(s);
    const std::array<BufferView, 5> b1 = {a.xq, a.q1, a.q1_scales, a.cand_id, a.cand_val};
    encode(s, pipeline(k1), nb1, 1u, 1u, 256u, b1, p1);
    barrier(s);
    const Qw4HeadQ4ShortlistParams pr{a.vocab, nc, a.d, nb2};
    const std::array<BufferView, 6> b2 = {a.x, a.q4, a.q4_scales, a.cand_id, a.blk_val, a.blk_id};
    encode(s, pipeline(kr), nb2, 1u, 1u, 256u, b2, pr);
    barrier(s);
    const Qw4HeadQ4Params p3{a.vocab, a.d, G, nb2};
    const std::array<BufferView, 4> b3 = {a.blk_val, a.blk_id, a.out_id, a.out_val};
    encode(s, pipeline(Kernel::HeadQ4ArgmaxStage2), 1u, 1u, 1u, 1024u, b3, p3);
    return Status::Ok();
}

Status Qwen4Kernels::mtp_fc_hc_write(MetalCommandStream& s, const MtpFcHcWriteArgs& a) const {
    QW4_REQUIRE(ready_, "mtp_fc_hc_write: kernels not initialised");
    const uint32_t D = a.d_model, HC = a.hc_count;
    const uint32_t xs = or_default(a.x_stride, D);
    const uint32_t xr = or_default(a.x_row_stride, HC * D);
    const uint32_t is = or_default(a.inj_stride, HC);
    QW4_REQUIRE(a.rows >= 1u && a.rows <= QW4_MAX_ROWS, "mtp_fc_hc_write: rows must be 1..8");
    QW4_REQUIRE(D > 0 && (D % 8u) == 0 && HC >= 1u && HC <= 4u, "mtp_fc_hc_write: d % 8 == 0 and hc_count 1..4");
    QW4_REQUIRE(xs >= D && (xs % 8u) == 0 && xr >= HC * D && is >= HC, "mtp_fc_hc_write: bad strides");
    QW4_REQUIRE(a16(a.men) && a16(a.mn) && a16(a.fc_e) && a16(a.fc_h),
                "mtp_fc_hc_write: men / mn / fc_e / fc_h must be 16-byte aligned");
    QW4_REQUIRE(has(a.men, span(a.rows, xs, D, 2)) && has(a.mn, span(a.rows * HC, xs, D, 2)) &&
                    has(a.fc_e, uint64_t(D) * D * 2u) && has(a.fc_h, uint64_t(D) * D * 2u) &&
                    has(a.x, span(a.rows, xr, HC * D, 2)) && has(a.mehat, uint64_t(a.rows) * D * 2u) &&
                    has(a.inj, span(a.rows, is, HC, 2)),
                "mtp_fc_hc_write: view too small");
    QW4_REQUIRE(!overlaps(a.x, a.men) && !overlaps(a.x, a.mn) && !overlaps(a.x, a.inj) && !overlaps(a.x, a.mehat) &&
                    !overlaps(a.mehat, a.men) && !overlaps(a.mehat, a.mn) && !overlaps(a.mehat, a.inj),
                "mtp_fc_hc_write: outputs must not alias inputs");
    // P6N paired ABBA (fleetq #17973, D = 2048, hc = 4): _r1n2 1.117x..1.123x at n = 1; _r1 wins n >= 2
    // (n = 2: 1.300x vs _r1n2 1.258x). Both are 0-bit identical.
    const bool n2 = a.rows == 1u;
    const uint32_t nr = n2 ? 2u : 1u;
    const Qw4MtpFcHcParams p{a.rows, D, HC, xs, xr, is, 0u, 0u};
    const std::array<BufferView, 7> bufs = {a.men, a.mn, a.fc_e, a.fc_h, a.x, a.mehat, a.inj};
    encode(s, pipeline(n2 ? Kernel::MtpFcHcWriteR1N2 : Kernel::MtpFcHcWriteR1), ceil_div(D, 8u * nr), a.rows, 1u, 256u,
           bufs, p);
    return Status::Ok();
}

Status Qwen4Kernels::router_gemm_bf16_p6n(MetalCommandStream& s, const Bf16GemvArgs& a) const {
    QW4_REQUIRE(ready_, "router_gemm_bf16_p6n: kernels not initialised");
    QW4_TRY(check_gemv(a, true));
    QW4_REQUIRE(a16(a.x) && a16(a.w), "router_gemm_bf16_p6n: x / w must be 16-byte aligned");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4_REQUIRE(a.rows <= 0xFFFFFFF0u, "router_gemm_bf16_p6n: too many rows");
    Qw4GemvParams p{};
    p.n = a.n;
    p.k = a.k;
    p.rows = a.rows;
    p.x_stride = xs;
    p.y_stride = ys;
    p.out_f32 = a.out_f32 ? 1u : 0u;
    p.hc_fuse = a.hc_fuse ? 1u : 0u;
    p.hc_count = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride = is;
    p.hc_act = a.hc_act;
    const std::array<BufferView, 5> bufs = {a.x, a.w, a.y, a.hc_fuse ? a.hc_x : BufferView{},
                                            a.hc_fuse ? a.hc_inj : BufferView{}};
    // 8 x 16 output tile per 128-thread threadgroup (4 simdgroups of 8 rows x 4 outputs).
    encode(s, pipeline(Kernel::RouterGemmBf16P6n), ceil_div(a.n, 16u), ceil_div(a.rows, 8u), 1u, 128u, bufs, p);
    return Status::Ok();
}

// ---- P6Q Tree-MTP fused top-B MTP draft head (glue over qwen4_mtp_tree.cpp's encode_mtp_topk) ---------------------
Status Qwen4Kernels::init_mtp_topk(MetalDevice& dev, uint32_t d_model, uint32_t topb) {
    mtp_topk_ready_ = false;
    MtpTopkPipelines p{};
    const Status st = p.init(dev, d_model, topb);
    if (!st.ok()) return st;
    mtp_topk_pipes_ = {p.prep, p.stage2, p.stage1[0], p.stage1[1]};
    mtp_topk_d_ = p.d;
    mtp_topk_b_ = p.B;
    mtp_topk_ready_ = p.ok;
    return Status::Ok();
}

Status Qwen4Kernels::head_q1_rr_topk_p6q(MetalCommandStream& s, const MtpTopkArgs& a) const {
    QW4_REQUIRE(mtp_topk_ready_, "head_q1_rr_topk_p6q: pipelines not initialised (call init_mtp_topk)");
    MtpTopkPipelines p{};
    p.prep = mtp_topk_pipes_[0];
    p.stage2 = mtp_topk_pipes_[1];
    p.stage1[0] = mtp_topk_pipes_[2];
    p.stage1[1] = mtp_topk_pipes_[3];
    p.d = mtp_topk_d_;
    p.B = mtp_topk_b_;
    p.ok = true;
    return encode_mtp_topk(s, p, a);
}

} // namespace dynamo::qwen4

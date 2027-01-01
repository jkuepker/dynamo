#pragma once

// src/models/qwen4/kernels/qwen4_nax_kernels.hpp — Qwen4 M3.1 Metal 4 NAX prefill pipeline cache + dispatchers.
//
// INTERNAL to `src/models/qwen4/` (+ `tests/qwen4/`). Shaders: `shaders/qwen4/qw4_*_prefill_nax.metal` (all
// `-ffast-math` by file name) linked into the same `qwen4.metallib` as the IEEE-strict M2 kernels.
// Math contract: docs/plans/2026-12-04-qwen4-math-contracts.md (§0.5 NAX operand rules, §4.5 chunked GDN,
// §6 attention + QSA, §7.3 FP8 Path A / Path B). G0: tests/qwen4/test_qwen4_nax.mm.
//
// Hot-path rules (AGENTS.md §2.1): `Qwen4NaxKernels` is `final`, no virtuals, no std::function, no heap
// allocation per dispatch (stack buffer arrays + inline params). All scratch comes from caller-owned,
// preallocated workspace views whose sizes are given by the `nax_*_workspace_bytes()` queries.
//
// Encoding rules (same as Qwen4Kernels): methods encode into the caller's open frame; composite ops insert
// their own `stage_barrier()`s between dependent dispatches; the CALLER inserts a barrier between two ops
// whenever the second consumes or overwrites a buffer touched by the first. Strides are in ELEMENTS
// (0 = dense). BF16 tensors are raw uint16 bit patterns.

#include "qwen4_kernels.hpp"

#include "../../../../shaders/qwen4/qw4_nax_common.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace dynamo::qwen4 {

enum class NaxKernel : uint32_t {
    Dense64x64 = 0,
    Dense32x64,
    Dense128x64,
    MoeScan,
    MoeBucket,
    MoeGather,
    MoeGateUp,
    MoeDown,
    MoeCombine,
    GdnNorm,
    GdnPrep,
    GdnScan,
    AttnDense,
    AttnSparse,
    MoeGatherTile,  // M5 per-tile gather (Path-A dead-write elimination)
    QsaScoreNax64,  // M5 QSA indexer scoring, BM = 64
    QsaScoreNax32,  // M5 QSA indexer scoring, BM = 32
    QsaScoreM2,     // M2 qw4_qsa_score (IEEE-strict) — rollback / unaligned fallback of qsa_score()
    Dense16x64,     // P6J small-M tile, BM = 16, NSG = 4
    AttnSparseBq32, // Phase L2: QSA sparse attention BQ=32 sorted-union NAX
    AttnSparseBq2G8, // Phase L2: QSA sparse attention BQ=2 x G<=8 NAX (128T)
    AttnSparseBq4G8, // Phase M: QSA sparse attention BQ=4 x G<=8 NAX (256T)
    GdnPrepP6m,      // Phase M: Split-precision GdnPrep (hi-only NAX, full FP32 T & GdnScan)
    // P6o fused HcRead (shaders/qwen4/qw4_hc_prefill_nax.metal)
    HcDownAct64x64,
    HcDownAct16x64,
    HcInjAct,
    HcUpMix64x64,
    HcUpMix16x64,
    HcUpMix64x64Tap,
    HcUpMix16x64Tap,
    HcUpMix64x64Wht,
    HcUpMix16x64Wht,
    HcUpMix64x64TapWht,
    HcUpMix16x64TapWht,
    HcDownPart16x64,
    HcInjActR1,
    GdnConvNormP6p,  // Phase P: fused conv4 + SiLU + conv_state_out + l2norm + split-precision planes
    GdnScanP6p,      // Phase P: static-K op_o128/op_o64 + ct_u.load + 16 KiB aliased TG scan
    DqWht128I8sPrefill,   // dyn_dq_wht128_i8s_prefill (shaders/common): hc_read_nax A8 rollback
    DqWht128Q8Rows,       // dyn_dq_wht128_q8_rows (shaders/common): IEEE-strict hc_read_nax A8 rollback
    HcUpMix64x64WhtA8,    // P6Q qw4_hc_up_mix_nax_*_wht128_a8 (qw4_bf16_dense_prefill_nax.metal)
    HcUpMix16x64WhtA8,
    HcUpMix64x64TapWhtA8,
    HcUpMix16x64TapWhtA8,
    HcUpMix16x64Sp2,      // P6Q p6q_hc_opt: small-pass up-mix, SP = 2 streams per stage (0-bit == HcUpMix16x64*)
    HcUpMix16x64Sp2Tap,
    HcUpMix16x64Sp2Wht,
    HcUpMix16x64Sp2TapWht,
    AttnSparseBq8G8P6r,   // P6R p6r_qsa16k: QSA sparse BQ = 8 x G <= 8, BK = 32, threadgroup bitmap union (256T)
    GdnPrepP6r,           // P6R p6r_gdn_mixed: guarded-FP16 single-pass prep (FP32 L / T / U / gamma)
    GdnScanP6r,           // P6R p6r_gdn_mixed: guarded-FP16 W S / Q' S / Aqk V_new + split-BF16 K'^T V_new scan
    AttnSparseBq2G8P6r,   // P6R p6r_qsa16k_v2: 0-bit bq2g8 with a parallel rank-merge union + prefetched gather (256T)
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(NaxKernel::Count)> kNaxKernelNames = {
    "qw4_bf16_dense_prefill_nax_64x64",
    "qw4_bf16_dense_prefill_nax_32x64",
    "qw4_bf16_dense_prefill_nax_128x64",
    "qw4_fp8b128_moe_prefill_nax_scan",
    "qw4_fp8b128_moe_prefill_nax_bucket",
    "qw4_fp8b128_moe_prefill_nax_gather",
    "qw4_fp8b128_moe_prefill_nax_gate_up",
    "qw4_fp8b128_moe_prefill_nax_down",
    "qw4_fp8b128_moe_prefill_nax_combine",
    "qw4_gdn_prefill_nax_norm",
    "qw4_gdn_prefill_nax_prep",
    "qw4_gdn_prefill_nax_scan",
    "qw4_attn_prefill_nax_dense",
    "qw4_attn_prefill_nax_sparse",
    "qw4_fp8b128_moe_prefill_nax_gather_tile",
    "qw4_qsa_score_nax",
    "qw4_qsa_score_nax_bm32",
    "qw4_qsa_score",
    "qw4_bf16_dense_prefill_nax_16x64",
    "qw4_attn_prefill_nax_sparse_bq32",
    "qw4_attn_prefill_nax_sparse_bq2g8",
    "qw4_attn_prefill_nax_sparse_bq4g8",
    "qw4_gdn_prefill_nax_prep_p6m",
    "qw4_hc_down_act_nax_64x64",
    "qw4_hc_down_act_nax_16x64",
    "qw4_hc_inj_act_nax_p6o",
    "qw4_hc_up_mix_nax_64x64",
    "qw4_hc_up_mix_nax_16x64",
    "qw4_hc_up_mix_nax_64x64_tap",
    "qw4_hc_up_mix_nax_16x64_tap",
    "qw4_hc_up_mix_nax_64x64_wht128",
    "qw4_hc_up_mix_nax_16x64_wht128",
    "qw4_hc_up_mix_nax_64x64_tap_wht128",
    "qw4_hc_up_mix_nax_16x64_tap_wht128",
    "qw4_hc_down_part_nax_16x64",
    "qw4_hc_inj_act_nax_p6o_r1",
    "qw4_gdn_prefill_conv_norm_p6p",
    "qw4_gdn_prefill_nax_scan_p6p",
    "dyn_dq_wht128_i8s_prefill",
    "dyn_dq_wht128_q8_rows",
    "qw4_hc_up_mix_nax_64x64_wht128_a8",
    "qw4_hc_up_mix_nax_16x64_wht128_a8",
    "qw4_hc_up_mix_nax_64x64_tap_wht128_a8",
    "qw4_hc_up_mix_nax_16x64_tap_wht128_a8",
    "qw4_hc_up_mix_nax_16x64_sp2",
    "qw4_hc_up_mix_nax_16x64_sp2_tap",
    "qw4_hc_up_mix_nax_16x64_sp2_wht128",
    "qw4_hc_up_mix_nax_16x64_sp2_tap_wht128",
    "qw4_attn_prefill_nax_sparse_bq8g8_p6r",
    "qw4_gdn_prefill_nax_prep_p6r",
    "qw4_gdn_prefill_nax_scan_p6r",
    "qw4_attn_prefill_nax_sparse_bq2g8_p6r",
};

// P6R QSA sparse dispatch: absolute positions t < kP6rQsaBq32Cutoff use bq32, later ones bq8g8_p6r (8-token
// tiles on the absolute pos / 8 grid). Multiple of 64 (64-grid chunk invariance). Paired GPU ABBA of
// `test_qwen4_nax p6r_qsa_bench` (M5 Max, H = 16, Hk = 2, D = 256, budget 512, rows = 2048), bq32 / bq8g8:
// pos0 2048: 1.10x correlated selections, 0.99x (tie) independent; 4096: 1.33x / 1.02x; 8192-14336: 1.53-1.62x /
// 1.17-1.48x. bq8g8 is never slower than bq32 for sparse rows, so every sparse row (t > 2050) takes bq8g8 and bq32
// keeps no range; the cutoff stays as a tunable (DYNAMO_P6M_QSA_CUTOFF). bq4g8 / bq2g8 are not used under P6R:
// bq8g8 beats bq2g8 by 1.20-1.54x on correlated selections at every measured pos0 (see the report for the
// independent-selection caveat at >= 8K).
inline constexpr uint32_t kP6rQsaBq32Cutoff = 2048u;
inline constexpr uint32_t kP6rQsaBq = 8u;
// P6R wave 2 (p6r_qsa16k_v2): qw4_attn_prefill_nax_sparse_bq2g8_p6r takes every row bq2g8 would take (0-bit equal
// outputs). It holds the tile union in a 1024-entry ushort list: sel_count <= 512 per row and group ids < 65536.
inline constexpr uint32_t kP6rQsaV2MaxSel = 512u;
inline constexpr uint32_t kP6rQsaV2MaxGroups = 65536u;

// M5 switches (AGENTS.md §7 rollback): DYNAMO_NO_QW4_M5_NAX_OPT=1 clears every field in init().
//   m5_gather : per-tile MoE gather, BF16 copy only for Path B tiles   (off: M4 per-row BF16 + half gather)
//   m5_qsa    : qsa_score() on the NAX (qw4_qsa_score_nax*)            (off: M2 qw4_qsa_score)
// MoE GEMM inputs / outputs are bit-identical either way; QSA scores differ only in FP32 dot order.
// (Not adopted: an O(n_assign) chunked-histogram bucketing — stage win, end-to-end paired range crossed 1.0.)
struct Qwen4NaxOpts {
    bool     m5_gather          = true;
    bool     m5_qsa             = true;
    bool     p6l_qsa_bq32       = true;  // !DYNAMO_NO_P6L_QSA_BQ32
    bool     p6l_qsa_bq2g8      = true;  // !DYNAMO_NO_P6L_QSA_BQ2G8
    bool     p6l_qsa_force_bq32 = false; // DYNAMO_P6L_QSA_FORCE_BQ32 (A/B compare bq32 vs bq2g8)
    bool     p6m_gdn_split      = false; // DYNAMO_P6M_GDN_SPLIT=1 (opt-in ABBA; state rel_l2 ~2.5e-4 > 1e-4 G0)
    bool     p6m_qsa_bq4g8      = false; // DYNAMO_P6M_QSA_BQ4G8=1 (opt-in ABBA)
    uint32_t p6m_qsa_bq32_cutoff = 4096u; // DYNAMO_P6M_QSA_CUTOFF
    bool     p6o_hc_nax         = true;  // !DYNAMO_NO_P6O_HC_NAX: hc_read_nax() fused 4-dispatch chain (off: 6-dispatch)
    bool     p6o_hc_splitk      = true;  // !DYNAMO_NO_P6O_HC_SPLITK: T16x64 split-K down (off: 0-bit single-pass down)
    bool     p6p_gdn_prefill    = true;  // !DYNAMO_NO_P6P_GDN_PREFILL: P6P GDN scan_p6p (gdn_chunk) + Stage-2 caller gate for gdn_prefill_conv_norm()
    bool     p6q_hc_a8          = true;  // !DYNAMO_NO_P6Q_HC_A8: hc_read_nax() a8 epilogue in the up-mix (off: + wht_i8s)
    bool     p6q_a8_nax         = true;  // !DYNAMO_NO_P6Q_A8_NAX: match DqKernels::wht_i8s_prefill IEEE-strict Wht128Q8Rows
    bool     p6q_hc_opt         = true;  // !DYNAMO_NO_P6Q_HC_OPT: hc_read_nax <= 16-row passes use the SP = 2 up-mix (0-bit)
    // P6R (AGENTS.md §7 rollback flags). Both new paths engage only while every older QSA / GDN switch is at its
    // production default, so any older rollback flag (or a test pinning one) still gets exactly its old dispatch.
    //   p6r_qsa16k: attention() sparse rows with t < p6r_qsa_bq32_cutoff -> bq32, the rest -> bq8g8_p6r
    //               (off: the P6L / P6M dispatch, bq32 < p6m_qsa_bq32_cutoff <= [bq4g8 < 6144 <=] bq2g8).
    //   p6r_gdn_mixed: gdn_chunk() prep_p6r + scan_p6r (off: prep / prep_p6m + scan_p6p / scan).
    bool     p6r_qsa16k         = false; // DYNAMO_P6R_QSA16K=1 (opt-in; bq8g8 regressed 16K prefill on live 35B)
    uint32_t p6r_qsa_bq32_cutoff = kP6rQsaBq32Cutoff; // DYNAMO_P6M_QSA_CUTOFF overrides it too (multiple of 64)
    bool     p6r_gdn_mixed      = true;  // !DYNAMO_NO_P6R_GDN_MIXED
    //   p6r_qsa16k_v2: (p6r_qsa16k off, every P6L / P6M QSA switch at its default) the rows the P6L dispatch sends
    //               to bq2g8 run qw4_attn_prefill_nax_sparse_bq2g8_p6r instead — bit-identical outputs, parallel
    //               union + prefetched gather (off: bq2g8).
    bool     p6r_qsa16k_v2      = true;  // !DYNAMO_NO_P6R_QSA16K_V2
    //   p6w_hc_d16: (0-bit == T64x64) widen 16-row HcDownAct16x64 to R <= 512, HcInjActR1 to R <= 256, and
    //               HcUpMix16x64 to R <= 128 so short prompt passes (pf_128 / pf_256) fill all 40 M5 Max cores.
    bool     p6w_hc_d16         = true;  // !DYNAMO_NO_P6W_HC_D16
};

// ---------------------------------------------------------------------------------------------------------
// Dense BF16 prefill GEMM: Y[m, n] = X[m, :] . W[n, :]   (bfloat x bfloat NAX, FP32 accumulate)
// ---------------------------------------------------------------------------------------------------------
enum class NaxDenseMode : uint32_t {
    Store = 0,    // Y = rA(acc) (or F32 acc when out_f32)
    Residual = 1, // Y = rA(float(Y) + rA(acc))
    HcWrite = 2,  // Y = rA(acc); X_s <- rA(X_s + rA(Y * inj_s))  (== Qwen4Kernels::bf16_gemv hc_fuse)
};

enum class NaxDenseTile : uint32_t { Auto = 0, T32x64, T64x64, T128x64, T16x64 };

struct NaxDenseGemmArgs {
    BufferView   x;                 // BF16 [m, x_stride]
    BufferView   w;                 // BF16 [n, k]
    BufferView   y;                 // BF16 | F32 [m, y_stride]
    BufferView   hc_x;              // BF16 [m, hc_row_stride] (HcWrite)
    BufferView   hc_inj;            // BF16 [m, inj_stride]    (HcWrite)
    uint32_t     m             = 0; // any >= 1
    uint32_t     n             = 0; // any >= 1
    uint32_t     k             = 0; // multiple of 8
    uint32_t     x_stride      = 0; // multiple of 8
    uint32_t     y_stride      = 0;
    NaxDenseMode mode          = NaxDenseMode::Store;
    bool         out_f32       = false;
    uint32_t     hc_count      = 4;
    uint32_t     hc_row_stride = 0; // 0 => hc_count * n
    uint32_t     inj_stride    = 0; // 0 => hc_count
    NaxDenseTile tile          = NaxDenseTile::Auto;
    uint32_t     swz_log       = UINT32_MAX; // UINT32_MAX => auto
};

// ---------------------------------------------------------------------------------------------------------
// P6o fused HcRead on the NAX (contract §3.2; shaders/qwen4/qw4_hc_prefill_nax.metal):
//   rmsnorm(X -> N) | barrier | a = act1(rA(N . W_dn^T)) [qw4_hc_down_act_nax_*] + inj = act2(rA(N . W_inj^T))
//   [qw4_hc_inj_act_nax_p6o] | barrier | x_in = mix(N, rA(a . W_up^T)) (+ tap, + WHT-128 xt) [qw4_hc_up_mix_nax_*]
//   (P6Q a8: + WHT-128 -> A8 q / s_x in the same epilogue [qw4_hc_up_mix_nax_*_wht128_a8, qw4_bf16_dense_prefill_nax])
// 4 dispatches / 2 barriers; d, inj_raw and u never touch memory.
//   T64x64 (prefill): 0-bit identical (a, inj, x_in, tap) to the 6-dispatch NAX chain rmsnorm | dense down + GEMV inj
//     | qw4_hc_lowrank_act | dense up | qw4_hc_mix(_tap) (/ qw4_hc_mix(_tap)_wht128) at the same tile.
//   T16x64 (<= 16-row decode / verify batches): split-K down (S = 16, F32 partials in `ws`, reduced + act1 in the
//     up-mix prologue) => tolerance-exact a / x_in (inj, normed still 0-bit); DYNAMO_NO_P6O_HC_SPLITK=1 (or no `ws`)
//     runs the single-pass 16x64 down and is 0-bit as well.
// The tile must be PINNED by the caller (never derived from the pass size) so a row never depends on M (cold ==
// resumed on the 64 grid). The up-mix / inj variants ARE chosen by pass size (rows <= 64: 16-row up-mix, 1-row inj),
// which is bit-neutral. Rollback (opts().p6o_hc_nax == false, DYNAMO_NO_P6O_HC_NAX=1): the 6-dispatch chain on the
// d / u / inj_raw scratch.
// ---------------------------------------------------------------------------------------------------------
struct Qw4HcNaxParams {          // == struct Qw4HcNaxParams in shaders/qwen4/qw4_hc_prefill_nax.metal
    uint32_t m;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t rank;
    uint32_t n_stride;
    uint32_t a_stride;
    uint32_t out_stride;
    uint32_t tap_stride;
    uint32_t inj_stride;
    uint32_t sign_mode;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t xt_bf16;
    uint32_t xt_stride;
    uint32_t swz_log;
    uint32_t splitk;
};
static_assert(sizeof(Qw4HcNaxParams) == 64, "Qw4HcNaxParams layout (qw4_hc_prefill_nax.metal)");
inline constexpr uint32_t kHcNaxInjRows = 8; // == kQw4HcInjRT (qw4_hc_inj_act_nax_p6o rows per threadgroup)
// qw4_hc_up_mix_nax_* producer / consumer geometry (BM x 128 output tiles): T64x64 => BM = 32, 1 stream per stage
// (4 producer + 4 consumer simdgroups); small passes => BM = 16, one 16 x 128 op of 2 simdgroups per stream
// (2 producer + 4 consumer simdgroups).
inline constexpr uint32_t kHcNaxUpBm64 = 32, kHcNaxUpThreads64 = 256;
inline constexpr uint32_t kHcNaxUpBm16 = 16, kHcNaxUpThreads16 = 192;
// P6Q p6q_hc_opt (!DYNAMO_NO_P6Q_HC_OPT) small-pass up-mix: SP = 2 streams per stage => 4 producer + 4 consumer
// simdgroups, routed for passes of <= kHcNaxSp2MaxRows rows (0-bit == the SP = 1 16-row up-mix; cold-weight ABBA of
// hc_read_nax 1.10..1.24x at M = 1..16; M = 64 measured only 1.02..1.03x, so 17..64-row passes keep SP = 1).
inline constexpr uint32_t kHcNaxUpThreads16Sp2 = 256;
inline constexpr uint32_t kHcNaxSp2MaxRows = 16;
// Passes of <= kHcNaxSmallRows rows use the 16-row up-mix and the 1-row inj variant regardless of the pinned tile
// (up-mix / inj bits are tile-independent: same NAX accumulation, same GEMV chain), only the down follows the tile.
inline constexpr uint32_t kHcNaxSmallRows = 64;
// T16x64 split-K of the down GEMM (qw4_hc_down_part_nax_16x64): K / 16 per threadgroup, F32 partials [16, rows, rank].
inline constexpr uint32_t kHcNaxDownSplitK16 = 16;

// Bytes of NaxHcReadArgs::ws for (rows, rank, tile): the T16x64 split-K partials, 0 for T64x64.
inline uint64_t nax_hc_read_workspace_bytes(uint32_t rows, uint32_t rank, NaxDenseTile tile) {
    return tile == NaxDenseTile::T16x64 ? uint64_t(kHcNaxDownSplitK16) * rows * rank * 4u : 0u;
}
static_assert(offsetof(Qw4HcNaxParams, n_stride) == 16 && offsetof(Qw4HcNaxParams, inj_stride) == 32 &&
                  offsetof(Qw4HcNaxParams, sign_mode) == 36 && offsetof(Qw4HcNaxParams, xt_bf16) == 48 &&
                  offsetof(Qw4HcNaxParams, swz_log) == 56 && offsetof(Qw4HcNaxParams, splitk) == 60,
              "Qw4HcNaxParams offsets (qw4_hc_prefill_nax.metal)");

struct NaxHcReadArgs {
    BufferView   x;                 // BF16 [rows, hc * D] HC streams (contiguous rows)
    BufferView   w_norm;            // BF16 [hc * D] (1 + w, grouped per stream)
    BufferView   w_down;            // BF16 [rank, hc * D]
    BufferView   w_up;              // BF16 [hc * D, rank]
    BufferView   w_inj;             // BF16 [hc, hc * D] (has_inj)
    BufferView   normed;            // scratch BF16 [rows, hc * D]
    BufferView   a;                 // scratch BF16 [rows, rank] (activated low-rank vector)
    BufferView   x_in;              // out BF16 [rows, out_stride]
    BufferView   inj;               // out BF16 [rows, hc] (has_inj)
    BufferView   tap;               // optional out BF16 [rows, tap_stride] (same bits as x_in)
    // DynamoQ WHT-128 epilogue (wht): xt = rotate(x_in) = H_128^⊕(sigma ⊙ x_in), unnormalized.
    BufferView   sign_bits;         // U32 [D / 32] (sign_mode 1)
    BufferView   xt;                // out BF16 | F32 [rows, D] (must not alias x_in)
    // T16x64 split-K partials F32 [16, rows, rank] (>= nax_hc_read_workspace_bytes; when absent or too small the
    // single-pass down runs). 16-byte aligned.
    BufferView   ws;
    // Rollback scratch (6-dispatch chain only): d [rows, rank], u [rows, hc * D], inj_raw [rows, hc].
    BufferView   d, u, inj_raw;
    // P6Q A8 epilogue (a8; mutually exclusive with wht; uses sign_mode / sign_bits / seed): the DynamoQ A8 prefill
    // activations of x_in, q = int8 [rows, q_stride] and s_x = F32 [rows, D / 128] == DqKernels::wht_i8s_prefill(x_in)
    // (s_x / x_in / tap 0-bit; q 0-bit except rare +-1 flips of elements sitting on a rounding tie, both TUs being
    // -ffast-math with identical IR: <= 4 of 2M at M = 1024). Fused into the up-mix (qw4_hc_up_mix_nax_*_wht128_a8)
    // when p6o_hc_nax && p6q_hc_a8; there x_in is OPTIONAL (no BF16 x_in store when invalid; tap still honoured).
    // Otherwise x_in is required and dyn_dq_wht128_i8s_prefill re-reads it (rollback DYNAMO_NO_P6Q_HC_A8=1).
    BufferView   q, s_x;
    uint32_t     q_stride   = 0;    // 0 => d_model; % 4 == 0
    uint32_t     rows       = 1;
    uint32_t     d_model    = 2048; // % 128 == 0
    uint32_t     hc_count   = 4;    // 1..8
    uint32_t     rank       = 256;  // % 8 == 0
    uint32_t     out_stride = 0;    // 0 => d_model
    uint32_t     tap_stride = 0;    // 0 => d_model
    float        eps        = kRmsEps;
    bool         has_inj    = true;
    bool         wht        = false;
    bool         a8         = false;
    bool         xt_bf16    = true;
    uint32_t     sign_mode  = 2;    // 0 none | 1 SIGN_BITS | 2 seeded
    uint64_t     seed       = 0;
    NaxDenseTile tile       = NaxDenseTile::T64x64; // T16x64 | T64x64 (Auto => T64x64)
};

// ---------------------------------------------------------------------------------------------------------
// FP8_Block128 routed-expert MoE prefill (grouped per-expert M-tiles, Path A half x fp8_e4m3 / Path B bf16)
//   bucketing: count -> scan (+ tile map) -> deterministic per-expert scatter (ascending assignment index)
//   gather x -> fused gate+up+SwiGLU (h = rA(rA(silu(rA(g))) * rA(u))) -> down (y_e = rA(rA(Wd h) * w_k))
//   -> combine out = rA(sum_{experts ascending id} y_e + rA(sigma_s * s)) (+ fused HcWrite)
// ---------------------------------------------------------------------------------------------------------
enum class NaxMoePath : uint32_t { Auto = 0, ForceA = 1, ForceB = 2 };

uint64_t nax_moe_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model,
                                 uint32_t d_ff);

// Byte offsets of every MoE workspace region (256-byte aligned; used by moe() and by the G0 M5-vs-M4 tests).
struct NaxMoeWorkspaceLayout {
    uint64_t offsets, counts, tile_expert, tile_mt, n_tiles, sorted, inv, x_amax, h_amax;
    uint64_t xs_bf16, xs_half, h_bf16, h_half, y_sorted, total;
    uint32_t n_assign, rows_pad, max_tiles;
};

NaxMoeWorkspaceLayout nax_moe_workspace_layout(uint32_t tokens, uint32_t top_k, uint32_t n_experts,
                                               uint32_t d_model, uint32_t d_ff);

struct NaxMoeArgs {
    BufferView       x;             // BF16 [tokens, x_stride]
    BufferView       ids;           // I32 [tokens, top_k] (qw4_moe_route output)
    BufferView       weights;       // BF16 [tokens, top_k]
    MoeExpertWeights ew;            // FP8 E4M3 [E, I, D] / [E, D, I] + F32 weight_scale_inv
    BufferView       shared;        // BF16 [tokens, shared_stride] (has_shared)
    BufferView       shared_gate;   // BF16 [tokens, gate_stride]   (has_shared) = rA(w_sgate . x)
    BufferView       out;           // BF16 [tokens, out_stride]
    BufferView       hc_x;          // BF16 [tokens, hc_row_stride] (hc_fuse)
    BufferView       hc_inj;        // BF16 [tokens, inj_stride]    (hc_fuse)
    BufferView       workspace;     // >= nax_moe_workspace_bytes(...)
    BufferView       path_stats;    // optional U32 [4]: {gate_up A, gate_up B, down A, down B} tiles (+=)
    uint32_t         tokens        = 0;
    uint32_t         top_k         = 8;
    uint32_t         x_stride      = 0;
    uint32_t         out_stride    = 0;
    uint32_t         shared_stride = 0;
    uint32_t         gate_stride   = 1;
    bool             has_shared    = false;
    bool             hf_bitwise    = false;
    bool             hc_fuse       = false;
    uint32_t         hc_count      = 4;
    uint32_t         hc_row_stride = 0;
    uint32_t         inj_stride    = 0;
    NaxMoePath       force_path    = NaxMoePath::Auto;
};

struct NaxMoeCombineInvArgs {
    BufferView y_sorted;     // BF16 [>= max_sorted, d_model]
    BufferView inv;          // U32  [tokens * top_k]
    BufferView ids;          // I32  [tokens, top_k]
    BufferView shared;       // BF16 [tokens, shared_stride] (has_shared)
    BufferView shared_gate;  // BF16 [tokens, gate_stride]   (has_shared)
    BufferView out;          // BF16 [tokens, out_stride]
    BufferView hc_x;         // BF16 [tokens, hc_row_stride] (hc_fuse)
    BufferView hc_inj;       // BF16 [tokens, inj_stride]    (hc_fuse)
    uint32_t   tokens        = 0;
    uint32_t   top_k         = 8;
    uint32_t   d_model       = 0;
    uint32_t   out_stride    = 0;
    uint32_t   shared_stride = 0;
    uint32_t   gate_stride   = 1;
    bool       has_shared    = false;
    bool       hf_bitwise    = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0;
    uint32_t   inj_stride    = 0;
};

// ---------------------------------------------------------------------------------------------------------
// Chunked (C = 64) Gated DeltaNet prefill with split-precision NAX products (contract §4.5).
// Same inputs/outputs as Qwen4Kernels::gdn_chunk (post-conv qkv, F32 beta/g, F32 state [Hv, 128, 128]).
// ---------------------------------------------------------------------------------------------------------
uint64_t nax_gdn_workspace_bytes(uint32_t tokens, uint32_t hv, uint32_t hk);

struct NaxGdnArgs {
    BufferView qkv;         // BF16 [tokens, qkv_stride] post-conv (q | k | v) (unused when skip_norm)
    BufferView beta, g;     // F32 [tokens, hv]
    BufferView workspace;   // >= nax_gdn_workspace_bytes(tokens, hv, hk)
    BufferView state_in;    // F32 [hv, 128, 128]  ([v head][d_k][d_v])
    BufferView state_out;   // F32 (may alias state_in)
    BufferView out;         // BF16 [tokens, hv, 128]
    uint32_t   tokens     = 0;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0;
    bool       skip_norm  = false; // true when gdn_prefill_conv_norm already populated workspace planes
    // R2 mid-pass checkpoint: with 0 < mid_tokens < tokens (multiple of 64) the scan runs as two dispatches,
    // state_in -> state_mid over [0, mid_tokens) and state_mid -> state_out over the rest. The recurrence state is FP32
    // at every chunk boundary, so the store / load is exact and the result is 0-bit == the unsplit scan.
    BufferView state_mid;          // F32 [hv, 128, 128]
    uint32_t   mid_tokens = 0;     // 0 => no checkpoint
};

struct NaxGdnConvNormArgs {
    BufferView mixed;          // BF16 [tokens, x_stride] pre-conv (q | k | v)
    BufferView conv_state_in;  // BF16 [3, C]
    BufferView conv_w;         // BF16 [C, 4]
    BufferView conv_state_out; // BF16 [3, C] (!= conv_state_in)
    BufferView workspace;      // >= nax_gdn_workspace_bytes(tokens, hv, hk)
    uint32_t   tokens   = 0;
    uint32_t   hv       = 32;
    uint32_t   hk       = 16;
    uint32_t   x_stride = 0;   // 0 => 2 * hk * 128 + hv * 128
};

// ---------------------------------------------------------------------------------------------------------
// QSA indexer scoring (prefill), contract §6 — same contract as Qwen4Kernels::qsa_score:
//   scores[r, g] = (sum_h max(0, q[r, h] . pool[g])) / sqrt(128)  for g < cg(pos0 + r) = (pos0 + r + 1) / 4,
//   -inf for cg(pos0 + r) <= g < n_groups = cg(pos0 + rows - 1). Columns >= n_groups are never written.
// NAX path: per head one bfloat x bfloat matmul2d [BM x 64] x K = 128 tile (FP32 accumulate), ReLU-sum over heads
// in FP32, fully masked tiles skip the NAX op. Requires 16-byte aligned q with q_row_stride / q_head_stride % 8
// == 0 and a 16-byte aligned pool; otherwise (or with m5_qsa off) the M2 qw4_qsa_score kernel runs.
// ---------------------------------------------------------------------------------------------------------
enum class NaxQsaTile : uint32_t { Auto = 0, BM32, BM64 };

struct NaxQsaScoreArgs {
    BufferView q;                      // BF16 [rows, q_row_stride] (heads at q_head_stride)
    BufferView pool;                   // BF16 [>= n_groups, 128]
    BufferView scores;                 // F32 [rows, score_stride]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   n_heads       = 4;
    uint32_t   q_row_stride  = 0;      // 0 => n_heads * q_head_stride
    uint32_t   q_head_stride = 128;
    uint32_t   score_stride  = 0;      // 0 => n_groups
    NaxQsaTile tile          = NaxQsaTile::Auto;  // Auto: BM = 32 for rows <= 32, else 64
};

// ---------------------------------------------------------------------------------------------------------
// Pipeline cache + dispatchers
// ---------------------------------------------------------------------------------------------------------
class Qwen4NaxKernels final {
public:
    Status init(MetalDevice& dev);
    bool   ready() const noexcept { return ready_; }
    const MetalPipeline& pipeline(NaxKernel k) const noexcept { return pipes_[static_cast<size_t>(k)]; }

    // Runtime switches (initialised from DYNAMO_NO_QW4_M5_NAX_OPT in init(); setter for in-process A/B tests).
    const Qwen4NaxOpts& opts() const noexcept { return opts_; }
    void set_opts(const Qwen4NaxOpts& o) noexcept { opts_ = o; }

    // QSA indexer scoring for prefill rows (see NaxQsaScoreArgs).
    Status qsa_score(MetalCommandStream& s, const NaxQsaScoreArgs& a) const;

    // Dense BF16 prefill GEMM (+ residual / fused HcWrite epilogues).
    Status dense_gemm(MetalCommandStream& s, const NaxDenseGemmArgs& a) const;

    // FP8_Block128 routed-expert MoE prefill: bucketing + grouped gate/up/SwiGLU + down + combine.
    Status moe(MetalCommandStream& s, const NaxMoeArgs& a) const;

    // Combine sorted expert outputs (via inv map) with optional shared expert + HcWrite epilogue.
    Status moe_combine_inv(MetalCommandStream& s, const NaxMoeCombineInvArgs& a) const;

    // GatedDeltaNet chunked prefill (absolute 64-grid; cold == resumed bitwise at every multiple of 64).
    // P6R (opts().p6r_gdn_mixed with p6p_gdn_prefill on and p6m_gdn_split off): prep_p6r + scan_p6r, guarded
    // single-pass FP16 NAX products with FP32 L / T / U / S and a split-BF16 state update (state vs FP64 oracle
    // <= 3e-4 rel_l2 contract); otherwise prep / prep_p6m + scan_p6p / scan (full split precision).
    Status gdn_chunk(MetalCommandStream& s, const NaxGdnArgs& a) const;

    // P6P fused pre-conv + SiLU + conv_state_out + l2norm + split-precision plane populate (0-bit == conv + norm).
    // Always executes qw4_gdn_prefill_conv_norm_p6p when called directly (since Qwen4Kernels::gdn_conv lives in
    // qwen4_kernels); Stage-2 graph callers gate fused conv_norm + gdn_chunk(skip_norm) vs conv + gdn_chunk on
    // opts().p6p_gdn_prefill (!DYNAMO_NO_P6P_GDN_PREFILL).
    Status gdn_prefill_conv_norm(MetalCommandStream& s, const NaxGdnConvNormArgs& a) const;

    // head_dim 256 gated attention prefill over the paged BF16 KV pool (64-bit addressing).
    //   a.sparse = false: dense causal for every row.
    //   a.sparse = true : rows with t <= 4 * budget_groups + 2 are dense causal (contract §6.5 dense regime),
    //                     later rows attend the QSA-selected groups + the incomplete-group tail (sel / sel_count
    //                     from Qwen4Kernels::qsa_topk). Requires head_dim == 256 and page_tokens % 32 == 0.
    //   Sparse kernel choice (by ABSOLUTE position, so 64-grid chunking is bit-neutral): P6R (opts().p6r_qsa16k,
    //   H / Hk <= 8) bq32 below p6r_qsa_bq32_cutoff and qw4_attn_prefill_nax_sparse_bq8g8_p6r above; otherwise
    //   the P6L / P6M bq32 / [bq4g8] / bq2g8 split, where opts().p6r_qsa16k_v2 (default) runs the bq2g8 spans on
    //   the 0-bit-equal qw4_attn_prefill_nax_sparse_bq2g8_p6r (budget_groups <= 512, groups < 65536).
    Status attention(MetalCommandStream& s, const AttnArgs& a, uint32_t budget_groups = kQsaBudgetGroups) const;

    // P6o fused HcRead (see NaxHcReadArgs). `k` encodes the shared qw4_rmsnorm (and the rollback chain's IEEE
    // stages). Composite op: inserts its own barriers; the caller barriers before reading x_in / inj / tap / xt.
    Status hc_read_nax(MetalCommandStream& s, const Qwen4Kernels& k, const NaxHcReadArgs& a) const;

private:
    std::array<MetalPipeline, static_cast<size_t>(NaxKernel::Count)> pipes_{};
    Qwen4NaxOpts opts_{};
    bool ready_ = false;
};

} // namespace dynamo::qwen4

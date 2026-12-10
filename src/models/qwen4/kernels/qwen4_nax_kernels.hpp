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
};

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
    BufferView qkv;         // BF16 [tokens, qkv_stride] post-conv (q | k | v)
    BufferView beta, g;     // F32 [tokens, hv]
    BufferView workspace;   // >= nax_gdn_workspace_bytes(tokens, hv, hk)
    BufferView state_in;    // F32 [hv, 128, 128]  ([v head][d_k][d_v])
    BufferView state_out;   // F32 (may alias state_in)
    BufferView out;         // BF16 [tokens, hv, 128]
    uint32_t   tokens     = 0;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0;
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
    Status gdn_chunk(MetalCommandStream& s, const NaxGdnArgs& a) const;

    // head_dim 256 gated attention prefill over the paged BF16 KV pool (64-bit addressing).
    //   a.sparse = false: dense causal for every row.
    //   a.sparse = true : rows with t <= 4 * budget_groups + 2 are dense causal (contract §6.5 dense regime),
    //                     later rows attend the QSA-selected groups + the incomplete-group tail (sel / sel_count
    //                     from Qwen4Kernels::qsa_topk). Requires head_dim == 256 and page_tokens % 32 == 0.
    Status attention(MetalCommandStream& s, const AttnArgs& a, uint32_t budget_groups = kQsaBudgetGroups) const;

private:
    std::array<MetalPipeline, static_cast<size_t>(NaxKernel::Count)> pipes_{};
    Qwen4NaxOpts opts_{};
    bool ready_ = false;
};

} // namespace dynamo::qwen4

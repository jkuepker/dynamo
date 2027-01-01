#pragma once
// shaders/qwen4/qw4_nax_common.h — Qwen4 M3.1 Metal 4 NAX prefill ABI + helpers (`qw4_*prefill_nax*`).
//
// Dual-use header (same rules as qw4_common.h, which it includes):
//   * Metal: included by shaders/qwen4/qw4_*_prefill_nax.metal (ALL compiled `-ffast-math` by file name).
//   * C++/ObjC++: included by src/models/qwen4/kernels/qwen4_nax_kernels.hpp (one definition of every inline
//     parameter struct; layouts pinned by static_assert).
//
// Fast-math rules for every NAX prefill kernel (AGENTS.md §1.4-1.5, contract §0.2):
//   * Never rely on isnan / isinf / isfinite or on float compares against NaN/Inf: under -ffast-math they may
//     fold. Range guards work on integer bit patterns (`qw4_nax_abs_bits`), masks use finite sentinels
//     (-1e30f) with explicit selects.
//   * Norms / sigmoid / silu / softplus / decays use `precise::`. BF16 rounding is always the integer RNE
//     `qw4_f2bf` (never an implicit `bfloat(float)` conversion).
//   * NAX operand pairs: bfloat x bfloat, half x metal_fp8_e4m3_format (Path A, range-guarded). Never
//     bfloat x fp8, never float x float (TF32). Accumulate in float.

#include "qw4_common.h"

QW4_NS_BEGIN

// ---------------------------------------------------------------------------------------------------------
// Geometry constants
// ---------------------------------------------------------------------------------------------------------
#define QW4_NAX_GDN_C          64u     // chunk (absolute 64-token grid)
#define QW4_NAX_GDN_SW         32u     // scan: d_v columns per threadgroup (grid.x = 128 / SW)
#define QW4_NAX_GDN_PREP_THREADS 256u  // prep: threads per threadgroup (128 or 256)
#define QW4_NAX_GDN_SCAN_THREADS 128u  // scan: threads per threadgroup (128 measured faster than 256)
#define QW4_NAX_ATTN_D         256u    // NAX attention head_dim (specialised)
#define QW4_NAX_ATTN_BQ        32u     // dense attention query rows per threadgroup
#define QW4_NAX_ATTN_BK        32u     // dense attention key block (page_tokens % 32 == 0)
#define QW4_NAX_ATTN_SBK       16u     // sparse attention gathered key block
#define QW4_NAX_MOE_BM         64u     // MoE grouped GEMM rows per tile (per expert)
#define QW4_NAX_MOE_GU_BN      32u     // gate/up output columns per tile (per matrix)
#define QW4_NAX_MOE_DN_BN      64u     // down output columns per tile
#define QW4_NAX_QSA_BN         64u     // M5 QSA scoring: groups per tile (rows per tile BM = 32 | 64)
#define QW4_NAX_FP16_MAX_BITS  0x477FE000u  // as_type<uint>(65504.0f): Path A iff amax bits <= this

// GDN per-(chunk, v head) work record (bytes). All NAX operands are split precision X = X_hi + X_lo (BF16).
//   W = T diag(beta e^gamma) Khat   [64 x 128]  hi | lo
//   Q' = diag(e^gamma) Qhat         [64 x 128]  hi | lo
//   K' = diag(e^(gamma_63 - gamma)) Khat [64 x 128] hi | lo
//   Aqk = (Qhat Khat^T) . Gamma     [64 x 64]   hi | lo  (lower triangle incl. diagonal)
//   U = T diag(beta) V              [64 x 128]  F32
//   gamma                           [64]        F32
#define QW4_NAX_GDN_W_HI    0u
#define QW4_NAX_GDN_W_LO    16384u
#define QW4_NAX_GDN_QP_HI   32768u
#define QW4_NAX_GDN_QP_LO   49152u
#define QW4_NAX_GDN_KP_HI   65536u
#define QW4_NAX_GDN_KP_LO   81920u
#define QW4_NAX_GDN_A_HI    98304u
#define QW4_NAX_GDN_A_LO    106496u
#define QW4_NAX_GDN_U       114688u
#define QW4_NAX_GDN_GAM     147456u
#define QW4_NAX_GDN_REC_BYTES 147712u

// ---------------------------------------------------------------------------------------------------------
// Inline parameter structs (32-bit fields only, sizes multiple of 16 B; land at [[buffer(num_buffers)]]).
// ---------------------------------------------------------------------------------------------------------

// qw4_bf16_dense_prefill_nax_*: Y[m, n] = X[m, :] . W[n, :]   (W row-major [N, K], FP32 accumulate)
//   mode 0: Y = rA(acc)              (out_f32 = 1: Y = acc, F32)
//   mode 1: Y = rA(float(Y) + rA(acc))                       (residual accumulate)
//   mode 2: Y = rA(acc); X_s <- rA(X_s + rA(Y * inj_s))       (fused HcWrite, == qw4_bf16_gemv hc_fuse)
struct Qw4NaxGemmParams {
    qw4_u32 m;
    qw4_u32 n;
    qw4_u32 k;
    qw4_u32 x_stride;       // elements between rows of X
    qw4_u32 y_stride;       // elements between rows of Y
    qw4_u32 mode;
    qw4_u32 out_f32;
    qw4_u32 hc_count;
    qw4_u32 hc_row_stride;  // elements between rows of the HC streams X [M, hc, N]
    qw4_u32 inj_stride;     // elements between rows of inj [M, hc]
    qw4_u32 swz_log;        // L2/SLC tile swizzle: 2^swz_log M-tiles per group
    qw4_u32 _pad0;
};

// qw4_fp8b128_moe_prefill_nax_*: grouped routed-expert MoE over T tokens x top_k assignments.
struct Qw4NaxMoeParams {
    qw4_u32 tokens;
    qw4_u32 top_k;
    qw4_u32 n_experts;
    qw4_u32 d_model;        // D
    qw4_u32 d_ff;           // I
    qw4_u32 x_stride;       // elements between rows of x
    qw4_u32 n_assign;       // tokens * top_k
    qw4_u32 max_tiles;      // upper bound of the per-expert M-tile count (grid.x)
    qw4_u32 force_path;     // 0 = range guard, 1 = force Path A (test only), 2 = force Path B
    qw4_u32 out_stride;
    qw4_u32 has_shared;
    qw4_u32 shared_stride;
    qw4_u32 gate_stride;
    qw4_u32 hc_fuse;
    qw4_u32 hc_count;
    qw4_u32 hc_row_stride;
    qw4_u32 inj_stride;
    qw4_u32 hf_bitwise;
    qw4_u32 write_stats;    // 1: count Path A / Path B tiles into stats[4] (gate_up A, gate_up B, down A, down B)
    qw4_u32 _pad0;
};

// qw4_gdn_prefill_nax_*: chunked WY/UT GatedDeltaNet prefill on the absolute 64-token grid.
struct Qw4NaxGdnParams {
    qw4_u32 tokens;         // valid tokens in this call (the call starts on the 64-grid)
    qw4_u32 n_chunks;       // ceil(tokens / 64)
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 qkv_stride;     // elements between rows of post-conv qkv
    qw4_u32 t_pad;          // n_chunks * 64 of the whole call (plane strides; == n_chunks * 64 unless a scan is split)
    qw4_u32 chunk0;         // scan only: first 64-token chunk of this dispatch (R2 mid-pass checkpoint; else 0)
    qw4_u32 _pad1;
};

// qw4_attn_prefill_nax_*: head_dim 256 paged-KV prefill attention with fused sigmoid gate.
struct Qw4NaxAttnParams {
    qw4_u32 rows;           // query rows of the whole call (row r sits at pos0 + r)
    qw4_u32 pos0;
    qw4_u32 heads;          // H
    qw4_u32 hk;             // KV heads; head h reads KV head h / (H / Hk)
    qw4_u32 page_tokens;    // % 32 == 0
    qw4_u32 q_row_stride;
    qw4_u32 q_head_stride;
    qw4_u32 g_row_stride;
    qw4_u32 g_head_stride;
    qw4_u32 o_row_stride;
    qw4_u32 o_head_stride;
    qw4_u32 sel_stride;
    qw4_u32 row_lo;         // first row handled by this dispatch
    qw4_u32 row_hi;         // one past the last row handled by this dispatch
    qw4_f32 scale;          // softmax scale (1/16)
    qw4_u32 _pad0;
};

static_assert(sizeof(Qw4NaxGemmParams) == 48, "Qw4NaxGemmParams layout");
static_assert(sizeof(Qw4NaxMoeParams) == 80, "Qw4NaxMoeParams layout");
static_assert(sizeof(Qw4NaxGdnParams) == 32, "Qw4NaxGdnParams layout");
static_assert(sizeof(Qw4NaxAttnParams) == 64, "Qw4NaxAttnParams layout");

QW4_NS_END

// =========================================================================================================
// Metal-only helpers
// =========================================================================================================
#ifdef __METAL_VERSION__

#include <metal_tensor>

// Expose the hardware FP8 NAX operand format (`metal_fp8_e4m3_format`) under `-std=metal4.0` on the macOS
// 27.2 SDK (same unlock as shaders/inkling2/ink_common.h; the type only tags tensor element storage).
#if !defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)
#define __HAVE_METAL_FP4_E2M1_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_E5M2_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_UE8M0_FORMAT_TYPE__ 1
namespace metal {
struct metal_fp4_e2m1_format {};
struct metal_fp8_e4m3_format {};
struct metal_fp8_e5m2_format {};
struct metal_fp8_ue8m0_format {};
namespace __packed_numeric_detail {
template <> struct _numeric_format_bits_impl<metal_fp4_e2m1_format> { static constexpr constant int value = 4; };
template <> struct _numeric_format_bits_impl<metal_fp8_e4m3_format> { static constexpr constant int value = 8; };
template <> struct _numeric_format_bits_impl<metal_fp8_e5m2_format> { static constexpr constant int value = 8; };
template <> struct _numeric_format_bits_impl<metal_fp8_ue8m0_format> { static constexpr constant int value = 8; };
} // namespace __packed_numeric_detail
} // namespace metal
#endif

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr float kQw4NaxLog2e = 1.4426950408889634f;
constant constexpr float kQw4NaxNegBig = -1.0e30f;

// |x| as ordered FP32 bits (NaN / Inf sort above every finite value): fast-math-safe range guard.
static inline uint qw4_nax_abs_bits(float x) {
    return as_type<uint>(x) & 0x7FFFFFFFu;
}
static inline uint qw4_nax_abs_bits_bf(ushort b) {
    return (uint(b) << 16) & 0x7FFFFFFFu;
}

// RNE FP32 -> bfloat (via the integer qw4_f2bf; bit-identical to the IEEE-strict kernels' rounding).
static inline bfloat qw4_nax_bf(float x) {
    return as_type<bfloat>(qw4_f2bf(x));
}

// Split x = hi + lo (both BF16, RNE): |x - hi - lo| <= 2^-17 |x|.
static inline void qw4_nax_split(float x, thread bfloat& hi, thread bfloat& lo) {
    const ushort hb = qw4_f2bf(x);
    hi = as_type<bfloat>(hb);
    lo = qw4_nax_bf(x - qw4_bf2f(hb));
}

// L2/SLC tile swizzle: groups of 2^swz_log M-tiles walk N together (row-major inside the group).
static inline uint2 qw4_nax_swizzle(uint2 tg, uint tiles_m, uint tiles_n, uint swz_log) {
    if (swz_log == 0u) {
        return tg;
    }
    const uint swz    = 1u << swz_log;
    const uint linear = tg.y * tiles_n + tg.x;
    const uint grp    = linear / (swz * tiles_n);
    const uint rem    = linear - grp * (swz * tiles_n);
    const uint y0     = grp * swz;
    const uint rows   = min(swz, tiles_m - y0);
    const uint tx     = rem / rows;
    const uint ty     = y0 + (rem - tx * rows);
    return uint2(tx, ty);
}

#endif // __METAL_VERSION__

#pragma once
// shaders/muse_glimmer/mg_common.h — Muse-Glimmer-1.5 (`mg_*`) shared kernel ABI + numerics helpers.
//
// Dual-use header:
//   * Metal (`__METAL_VERSION__`): included by every `shaders/muse_glimmer/mg_*.metal`. Files that define `MG_NAX`
//     before the include also get the Metal 4 NAX operand-format unlock + MetalPerformancePrimitives.
//   * C++/ObjC++: included by `src/models/muse_glimmer/kernels/mg_kernels.hpp` so the inline-constant parameter
//     structs below have ONE definition shared by host and GPU (layouts pinned by static_assert).
//
// Parameter-struct rules (`src/metal/command_stream.mm`: inline bytes land at `[[buffer(num_buffers)]]`): only
// 32-bit scalars, explicit padding, sizes multiple of 16 B.
//
// Numerics contract: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md §1–§4, §6.
//   * BF16 is carried as raw `ushort` bit patterns; `mg_f2bf` is IEEE round-to-nearest-even (`rb`).
//   * ModelOpt NVFP4_G16: packed byte (row n, k/2): low nibble = column k (even), high nibble = column k + 1;
//     E2M1 sign-magnitude {0, .5, 1, 1.5, 2, 3, 4, 6}; w = e2m1 * e4m3(weight_scale[n, k/16]) * weight_scale_2.
//   * Strict kernels accumulate in FP32 with fixed fma chains + fixed simd reductions, so every per-row result is
//     independent of the row count R (rows-exact, R = 1..32).

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint  mg_u32;
typedef int   mg_i32;
typedef float mg_f32;
#define MG_NS_BEGIN
#define MG_NS_END
#else
#include <cstddef>
#include <cstdint>
#define MG_NS_BEGIN namespace dynamo::muse_glimmer {
#define MG_NS_END }
#endif

MG_NS_BEGIN

#ifndef __METAL_VERSION__
typedef uint32_t mg_u32;
typedef int32_t  mg_i32;
typedef float    mg_f32;
#endif

// ---------------------------------------------------------------------------------------------------------
// Fixed geometry (contract §1 / §6). Everything else is a runtime parameter so G0 can use reduced shapes.
// ---------------------------------------------------------------------------------------------------------
#define MG_MAX_ROWS        32u    // rows-exact GEMV / norms / RoPE / attention decode (R = 1..32)
#define MG_MAX_TREE_ROWS   32u    // flat32 tree verify: one u32 visibility mask per row
#define MG_HEAD_DIM        128u   // Dh (target + DFlash-2)
#define MG_NVFP4_GROUP     16u    // NVFP4_G16 block size
#define MG_GEMV_MAX_MATS   4u     // fused Q+K+V+G / gate+up GEMV
#define MG_ATTN_SPLITS     8u     // attention decode: simdgroups per (row, head) (fixed key-index interleave)
#define MG_NAX_BN          64u    // NVFP4 NAX GEMM output columns per tile
#define MG_NAX_BK          64u    // NVFP4 NAX GEMM K chunk (decode-to-threadgroup paths; K % 64 == 0)
#define MG_NAX_ATTN_BQ     32u    // NAX attention prefill query rows per threadgroup
#define MG_NAX_ATTN_BK     32u    // NAX attention prefill key block (page_tokens % 32 == 0)
#define MG_TOPK            16u    // DFlash-2 candidate selector top-k
#define MG_SEL_MAX_RANK    256u   // selector_rank
#define MG_HALF_MAX_BITS   0x477FE000u  // as_type<uint>(65504.0f)

// ---------------------------------------------------------------------------------------------------------
// Inline-constant parameter structs.
// ---------------------------------------------------------------------------------------------------------

// mg_embed_nvfp4: h[r] = bf16(e2m1 * e4m3 * gscale) of table row ids[r]; normed = 1 -> rb(RMSNorm_noscale(rb(h)))
struct MgEmbedParams {
    mg_u32 rows;
    mg_u32 dim;
    mg_u32 normed;      // 0 = raw (DFlash-2), 1 = RMSNorm_noscale (target MuseGlimmerTextNormedEmbedding)
    mg_u32 out_stride;  // elements between output rows (0 = dim)
    mg_u32 vocab;       // ids outside [0, vocab) produce zeros
    mg_u32 _pad0;
    mg_f32 eps;
    mg_f32 gscale;      // weight_scale_2
};

// mg_rmsnorm: mode 0 centered  y = rb(x * inv * (1 + w))   (input / pre_ff 1e-5, post_attn / post_ff 1e-8)
//             mode 1 standard  y = rb(x * inv * w)         (final norm, DFlash-2 norms, 1e-5)
//             mode 2 noscale   y = rb(x * inv)             (embed norm / QK norm, 1e-5)
//   inv = 1 / sqrt(mean(x^2) + eps), all FP32.
struct MgNormParams {
    mg_u32 rows;
    mg_u32 dim;
    mg_u32 mode;
    mg_u32 x_stride;
    mg_u32 y_stride;
    mg_u32 _pad0;
    mg_u32 _pad1;
    mg_f32 eps;
};

// mg_add_rmsnorm (fused post-norm residual, contract §3.2):
//   h <- rb(h + rb(centered(x, w, eps)))                       (post_attn / post_ff, eps = 1e-8)
//   has_next: xn <- rb(centered(h_new, w_next, eps_next))      (pre_ff / next input_layernorm, eps = 1e-5)
struct MgAddNormParams {
    mg_u32 rows;
    mg_u32 dim;
    mg_u32 x_stride;
    mg_u32 h_stride;
    mg_u32 xn_stride;
    mg_u32 has_next;
    mg_f32 eps;
    mg_f32 eps_next;
};

// mg_act: op 0 swiglu   y = rb(silu(a) * b)       silu(a) = a / (1 + exp(-a))
//         op 1 attn_gate y = rb(a * sigmoid(b))   sigmoid(b) = 1 / (1 + exp(-b))      (FP32, one rounding)
struct MgActParams {
    mg_u32 rows;
    mg_u32 n;
    mg_u32 a_stride;
    mg_u32 b_stride;
    mg_u32 y_stride;
    mg_u32 op;
    mg_u32 _pad0;
    mg_u32 _pad1;
};

// mg_qk_norm_rope: per (row, head) of 128 dims, positions[r] (i32):
//   norm_mode 0 none | 1 RMSNorm_noscale | 2 RMSNorm with weight w[128]   (eps)
//   v = norm(x) * scale                  (target Q: 3.87, target K: 1, DFlash-2: 1)
//   rope = 1: NeoX rotate_half on pairs (d, d + 64) with angle = float(pos) * inv_freq[i] (FP32, HF order); the
//             host precomputes inv_freq[i] = 1 / theta^(2i / 128) in FP32 ONCE (mg_rope_inv_freq_fp32) so the GPU
//             and every oracle share the same bits (1 ULP of inv_freq is ~0.03 rad at pos 1e6); cos / sin run after
//             an exact Cody-Waite 2*pi reduction (accurate for |angle| up to ~1e7).
//   y = rb(v)                            (one rounding at the end)
struct MgQkNormRopeParams {
    mg_u32 rows;
    mg_u32 heads;
    mg_u32 x_stride;    // elements between rows (head h at + h * 128)
    mg_u32 y_stride;
    mg_u32 norm_mode;
    mg_u32 rope;
    mg_u32 _pad0;
    mg_u32 _pad1;
    mg_f32 eps;
    mg_f32 scale;
    mg_f32 _pad2;
    mg_f32 _pad3;
};

// mg_softcap: y = cap * tanh(x * mult / cap) (cap == 0 -> y = x * mult). FP32 in/out (may alias).
struct MgSoftcapParams {
    mg_u32 rows;
    mg_u32 n;
    mg_u32 x_stride;
    mg_u32 y_stride;
    mg_f32 mult;
    mg_f32 cap;
    mg_u32 _pad0;
    mg_u32 _pad1;
};

// mg_argmax: greedy over FP32 logits, lowest id on ties, NaN never wins (all-NaN row -> id 0, value NaN).
struct MgArgmaxParams {
    mg_u32 rows;
    mg_u32 n;
    mg_u32 x_stride;
    mg_u32 _pad0;
};

// mg_nvfp4_gemv: up to 4 NVFP4 matrices sharing X (fused Q+K+V+G / gate+up), R = 1..32 rows-exact.
//   y_m[r, n] = rb( (sum_g e4m3(s[n, g]) * (sum_{j<16} e2m1(w[n, 16g + j]) * x[r, 16g + j])) * gscale_m )
struct MgGemvParams {
    mg_u32 rows;
    mg_u32 k;
    mg_u32 x_stride;
    mg_u32 n_mats;
    mg_u32 n[4];
    mg_u32 y_stride[4];
    mg_f32 gscale[4];
    mg_u32 out_f32;     // 1: FP32 outputs (lm_head logits)
    mg_u32 n_max;
    mg_u32 _pad0;
    mg_u32 _pad1;
};

// mg_nvfp4_nax_act_half: FP4 NAX range guard. Per row r: amax = max|x| (integer bits);
//   amax <= 65504 -> e = 0, else e = floor(log2(amax)) - 14 (amax * 2^-e < 32768);
//   xh[r, k] = half(x[r, k] * 2^-e) (exact for every BF16 value that stays a normal half), rscale[r] = 2^e.
//   force_exp >= 0 overrides e (test hook).
struct MgNaxActParams {
    mg_u32 m;
    mg_u32 k;
    mg_u32 x_stride;
    mg_u32 h_stride;
    mg_i32 force_exp;
    mg_u32 _pad0;
    mg_u32 _pad1;
    mg_u32 _pad2;
};

// mg_nvfp4_nax_*: Y[m, n] = rb(acc[m, n] * gscale * rscale[m])   (out_f32: FP32 Y)
struct MgNaxGemmParams {
    mg_u32 m;
    mg_u32 n;
    mg_u32 k;
    mg_u32 x_stride;
    mg_u32 y_stride;
    mg_u32 out_f32;
    mg_u32 use_rscale;  // 1: multiply by rscale[m] (half paths)
    mg_u32 _pad0;
    mg_f32 gscale;
    mg_u32 _pad1;
    mg_u32 _pad2;
    mg_u32 _pad3;
};

// mg_nvfp4_nax_swiglu_reuse_bm128: Y[m, n] = rb(silu((X @ W_gate^T) * gscale_gate) * ((X @ W_up^T) * gscale_up))
struct MgNaxSwigluParams {
    mg_u32 m;
    mg_u32 n;
    mg_u32 k;
    mg_u32 x_stride;
    mg_u32 y_stride;
    mg_f32 gscale_gate;
    mg_f32 gscale_up;
    mg_u32 _pad0;
};

// KV pool element (page, slot, kvh, d) = ((page * page_tokens + slot) * hkv + kvh) * 128 + d  (ALL ulong);
//   page = page_table[pos / page_tokens], slot = pos % page_tokens. A linear cache is page_table = {0} with
//   page_tokens = capacity.
struct MgKvAppendParams {
    mg_u32 rows;
    mg_u32 hkv;
    mg_u32 page_tokens;
    mg_u32 src_stride;  // elements between rows of k_src / v_src (kvh at + kvh * 128)
};

// mg_attn_decode (strict, decode + flat32 tree verify + DFlash-2 non-causal block attention):
//   row r has logical position p_r = positions[r]; its ordered key list is
//     use_mask == 0:  slots [lo_r, p_r]
//     use_mask == 1:  slots [lo_r, pos0) ++ { pos0 + j : bit j of mask[r] set, ascending j }
//   lo_r = max(lo_min, (lo_mode == 0 ? p_r : pos0) - (window - 1)) when window > 0, else lo_min.
//   Key i of the list is processed by simdgroup i % MG_ATTN_SPLITS in ascending i (online FP32 softmax), and the
//   MG_ATTN_SPLITS partials merge in a fixed order, so the result depends only on the key list (rows-exact).
struct MgAttnParams {
    mg_u32 rows;
    mg_u32 hq;
    mg_u32 hkv;
    mg_u32 pos0;
    mg_u32 window;      // 0 = full causal
    mg_u32 page_tokens;
    mg_u32 q_stride;    // elements between rows of q (head h at + h * 128)
    mg_u32 o_stride;
    mg_u32 use_mask;
    mg_u32 lo_mode;     // 0: window from the row position (causal), 1: window from pos0 (DFlash-2 anchor)
    mg_u32 lo_min;      // valid_pos_lo
    mg_u32 _pad0;
    mg_f32 scale;       // 1 / sqrt(128)
    mg_u32 _pad1;
    mg_u32 _pad2;
    mg_u32 _pad3;
};

// mg_attn_prefill_nax_*: rows r = 0..rows-1 at t = pos0 + r. Visible keys of row r: [lo_r, hi_r] with
//   causal:     hi_r = t,          lo_r = max(lo_min, t - (window - 1))       (window 0 = full)
//   non-causal: hi_r = kv_end - 1, lo_r = max(lo_min, anchor - (window - 1))  (DFlash-2 block attention)
struct MgAttnPrefillParams {
    mg_u32 rows;
    mg_u32 pos0;
    mg_u32 hq;
    mg_u32 hkv;
    mg_u32 page_tokens; // % 32 == 0
    mg_u32 window;
    mg_u32 causal;
    mg_u32 kv_end;
    mg_u32 lo_min;
    mg_u32 anchor;
    mg_u32 q_stride;
    mg_u32 o_stride;
    mg_f32 scale;
    mg_u32 elide_pv_barrier;  // 1: skip the post-PV barrier unless this key block and the next both stage V
    mg_u32 _pad1;
    mg_u32 _pad2;
};

// mg_df_dyn_conv (DFlash-2 grouped dynamic conv, conv_kernel_size K <= 2, conv_group_size = 16):
//   G = dim / 16, dk(t, branch, tap, c) = dkp[t, branch * K * G + tap * G + c / 16]
//   acc(t, c) = sum_{tap < K, t - tap >= 0} (base[branch, tap, c] * x[t - tap, c] + dk * x[t - tap, c])
//   mode 0: y = rb(acc)                                        (branch 0, before q/k/v or gate/up)
//   mode 1: s = acc + resid;  y = rb(s);  n = rb(RMSNorm_w(s))   (branch 1 + residual + norm from the
//           UNROUNDED sum, w plain, eps)
struct MgDynConvParams {
    mg_u32 rows;
    mg_u32 dim;
    mg_u32 ktaps;
    mg_u32 branch;
    mg_u32 x_stride;
    mg_u32 dk_stride;
    mg_u32 y_stride;
    mg_u32 r_stride;
    mg_u32 n_stride;
    mg_u32 mode;
    mg_u32 _pad0;
    mg_f32 eps;
};

// mg_bf16_gemv: y[r, n] = sum_k x[r, k] * w[n, k] (BF16 W [N, K]); out_f32 ? FP32 : rb. Rows-exact R = 1..32.
struct MgBf16GemvParams {
    mg_u32 rows;
    mg_u32 n;
    mg_u32 k;
    mg_u32 x_stride;
    mg_u32 y_stride;
    mg_u32 out_f32;
    mg_u32 _pad0;
    mg_u32 _pad1;
};

// mg_df_tap_concat: dst[r, t * dim + d] = taps[t][r, d] (t < n_taps; taps[t] at t * tap_stride elements).
struct MgTapConcatParams {
    mg_u32 rows;
    mg_u32 dim;
    mg_u32 n_taps;
    mg_u32 src_stride;  // elements between rows inside one tap
    mg_u32 tap_stride;  // elements between taps
    mg_u32 dst_stride;
    mg_u32 _pad0;
    mg_u32 _pad1;
};

// mg_df_top16: per row the 16 largest logits * mult (descending, ties -> lowest id; non-finite -> -3e38).
struct MgTop16Params {
    mg_u32 rows;
    mg_u32 n;
    mg_u32 x_stride;
    mg_u32 _pad0;
    mg_f32 mult;
    mg_u32 _pad1;
    mg_u32 _pad2;
    mg_u32 _pad3;
};

// mg_df_candidate_selector: sequential greedy over k_rows draft rows (one threadgroup):
//   ph = pred[prev, :rank] * hproj[s, :rank] (FP32);  raw_j = cand_val[s, j] + dot(succ[id_j, :rank], ph)
//   softcap > 0: raw_j = softcap * tanh(raw_j / softcap);  pick = argmax_j raw_j (ties -> lowest id), prev = pick.
struct MgSelectorParams {
    mg_u32 k_rows;
    mg_u32 rank;
    mg_u32 vocab;
    mg_i32 anchor;
    mg_u32 hproj_stride;
    mg_u32 _pad0;
    mg_f32 softcap;
    mg_u32 _pad1;
};

static_assert(sizeof(MgEmbedParams) == 32, "MgEmbedParams layout");
static_assert(sizeof(MgNormParams) == 32, "MgNormParams layout");
static_assert(sizeof(MgAddNormParams) == 32, "MgAddNormParams layout");
static_assert(sizeof(MgActParams) == 32, "MgActParams layout");
static_assert(sizeof(MgQkNormRopeParams) == 48, "MgQkNormRopeParams layout");
static_assert(sizeof(MgSoftcapParams) == 32, "MgSoftcapParams layout");
static_assert(sizeof(MgArgmaxParams) == 16, "MgArgmaxParams layout");
static_assert(sizeof(MgGemvParams) == 80, "MgGemvParams layout");
static_assert(sizeof(MgNaxActParams) == 32, "MgNaxActParams layout");
static_assert(sizeof(MgNaxGemmParams) == 48, "MgNaxGemmParams layout");
static_assert(sizeof(MgNaxSwigluParams) == 32, "MgNaxSwigluParams layout");
static_assert(sizeof(MgKvAppendParams) == 16, "MgKvAppendParams layout");
static_assert(sizeof(MgAttnParams) == 64, "MgAttnParams layout");
static_assert(sizeof(MgAttnPrefillParams) == 64, "MgAttnPrefillParams layout");
static_assert(sizeof(MgDynConvParams) == 48, "MgDynConvParams layout");
static_assert(sizeof(MgBf16GemvParams) == 32, "MgBf16GemvParams layout");
static_assert(sizeof(MgTapConcatParams) == 32, "MgTapConcatParams layout");
static_assert(sizeof(MgTop16Params) == 32, "MgTop16Params layout");
static_assert(sizeof(MgSelectorParams) == 32, "MgSelectorParams layout");

MG_NS_END

// =========================================================================================================
// Metal-only helpers
// =========================================================================================================
#ifdef __METAL_VERSION__

#ifdef MG_NAX
#include <metal_tensor>
// Expose the hardware FP4 / FP8 NAX operand formats under `-std=metal4.0` on the macOS 27.2 SDK (same unlock as
// shaders/qwen4/qw4_nax_common.h; the types only tag tensor element storage).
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
#endif // MG_NAX

constant constexpr float kMgNegBig = -1.0e30f;
constant constexpr float kMgLog2e  = 1.4426950408889634f;

static inline float mg_bf2f(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// IEEE round-to-nearest-even FP32 -> BF16 on integer bits (NaN stays NaN, quietened). Fast-math safe.
static inline ushort mg_f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

static inline float mg_rb(float f) {
    return mg_bf2f(mg_f2bf(f));
}

// Exact E4M3FN byte -> FP32 (0x7F / 0xFF -> quiet NaN), integer bit construction (fast-math safe).
static inline float mg_e4m3_to_f32(uint b) {
    const uint e = (b >> 3) & 0xFu;
    const uint m = b & 7u;
    const uint sgn = (b & 0x80u) << 24;
    if (e == 0u) {
        // subnormal m * 2^-9 (exact); sign via bits so -0 stays -0
        return as_type<float>(as_type<uint>(float(m) * 0.001953125f) | sgn);
    }
    if (e == 15u && m == 7u) {
        return as_type<float>(0x7FC00000u | sgn);
    }
    return as_type<float>(sgn | ((e + 120u) << 23) | (m << 20));
}

// Exact E2M1 nibble -> FP32.
static inline float mg_e2m1_to_f32(uint n) {
    const uint e = (n >> 1) & 3u;
    const uint m = n & 1u;
    const uint sgn = (n & 8u) << 28;
    if (e == 0u) {
        return as_type<float>(sgn | (m != 0u ? 0x3F000000u : 0u));  // 0.5 or 0
    }
    return as_type<float>(sgn | ((e + 126u) << 23) | (m << 22));
}

// Byte-pair E2M1 table: kMgE2m1PairLut[b] = (e2m1(b & 0xF), e2m1(b >> 4)), i.e. one packed byte -> the weights of
// columns k (low nibble) and k + 1. Entry-for-entry identical to two mg_e2m1_to_f32 calls (nibble 8 is -0.0f).
#define MG_E2M1_ROW(hi)                                                                                        \
    float2(0.0f, hi), float2(0.5f, hi), float2(1.0f, hi), float2(1.5f, hi), float2(2.0f, hi), float2(3.0f, hi), \
    float2(4.0f, hi), float2(6.0f, hi), float2(-0.0f, hi), float2(-0.5f, hi), float2(-1.0f, hi),                \
    float2(-1.5f, hi), float2(-2.0f, hi), float2(-3.0f, hi), float2(-4.0f, hi), float2(-6.0f, hi)
constant float2 kMgE2m1PairLut[256] = {
    MG_E2M1_ROW(0.0f),  MG_E2M1_ROW(0.5f),  MG_E2M1_ROW(1.0f),  MG_E2M1_ROW(1.5f),
    MG_E2M1_ROW(2.0f),  MG_E2M1_ROW(3.0f),  MG_E2M1_ROW(4.0f),  MG_E2M1_ROW(6.0f),
    MG_E2M1_ROW(-0.0f), MG_E2M1_ROW(-0.5f), MG_E2M1_ROW(-1.0f), MG_E2M1_ROW(-1.5f),
    MG_E2M1_ROW(-2.0f), MG_E2M1_ROW(-3.0f), MG_E2M1_ROW(-4.0f), MG_E2M1_ROW(-6.0f),
};
#undef MG_E2M1_ROW

// 16 weights of one NVFP4 group (8 packed bytes) through the byte-pair table.
static inline void mg_decode_w16_lut(uint2 wv, thread float* wf) {
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 8u; ++j) {
        const uint  word = (j < 4u) ? wv.x : wv.y;
        const float2 pr  = kMgE2m1PairLut[(word >> ((j & 3u) * 8u)) & 0xFFu];
        wf[2u * j]      = pr.x;
        wf[2u * j + 1u] = pr.y;
    }
}

// KV pool address (elements) of (pos, kvh, d = 0).
static inline ulong mg_kv_addr(device const int* page_table, uint pos, uint page_tokens, uint hkv, uint kvh) {
    const ulong page = ulong(uint(page_table[pos / page_tokens]));
    const ulong slot = ulong(pos % page_tokens);
    return ((page * ulong(page_tokens) + slot) * ulong(hkv) + ulong(kvh)) * ulong(MG_HEAD_DIM);
}

#ifndef MG_NAX
// ---------------------------------------------------------------------------------------------------------
// IEEE-strict shared helpers (mg_ops_strict / mg_attn_decode / mg_dflash_ops).
// ---------------------------------------------------------------------------------------------------------

// Fixed-order sum over a 256-thread threadgroup (8 simdgroups): simd_sum, then partials 0..7 in order.
// `scratch` holds >= 8 floats; the trailing barrier makes it reusable immediately.
static inline float mg_tg_sum256(float v, threadgroup float* scratch, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = scratch[0];
    for (uint i = 1u; i < 8u; ++i) {
        t += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// 1 / sqrt(mean + eps) (correctly rounded sqrt + IEEE divide under -fno-fast-math).
static inline float mg_rms_inv(float sumsq, uint dim, float eps) {
    return 1.0f / precise::sqrt(sumsq / float(dim) + eps);
}

// Attention (row r, query head h) over the ordered key list of MgAttnParams. Threadgroup = MG_ATTN_SPLITS
// simdgroups (256 threads); lane l owns head dims 4l .. 4l + 3. Simdgroup s processes keys i = s, s + 8, ...
// ascending with an FP32 online softmax; the 8 partials merge in order 0..7. Threadgroup scratch:
//   t_slots[32] (uint), t_m[8], t_l[8], t_acc[8 * 128] (float).
static inline void mg_attn_row_head(device const ushort* q, device const ushort* k_pool, device const ushort* v_pool,
                                    device const int* page_table, device const int* positions,
                                    device const uint* masks, device ushort* out, constant MgAttnParams& p,
                                    uint r, uint h, uint tid, uint sg, uint lane, threadgroup uint* t_slots,
                                    threadgroup float* t_m, threadgroup float* t_l, threadgroup float* t_acc) {
    const uint G    = max(p.hq / max(p.hkv, 1u), 1u);
    const uint kvh  = h / G;
    const uint pr   = positions[r] > 0 ? uint(positions[r]) : 0u;
    const uint base = (p.lo_mode == 0u) ? pr : p.pos0;
    uint lo = p.lo_min;
    if (p.window > 0u && base + 1u > p.window) {
        lo = max(lo, base - (p.window - 1u));
    }
    uint n_ctx = 0u;
    uint n_tree = 0u;
    if (p.use_mask != 0u) {
        const uint mask = masks[r];
        n_ctx  = (p.pos0 > lo) ? (p.pos0 - lo) : 0u;
        n_tree = popcount(mask);
        if (tid < 32u && ((mask >> tid) & 1u) != 0u) {
            const uint below = (tid == 0u) ? 0u : (mask & ((1u << tid) - 1u));
            t_slots[popcount(below)] = p.pos0 + tid;
        }
    } else {
        n_ctx = (pr >= lo) ? (pr + 1u - lo) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_keys = n_ctx + n_tree;

    device const ushort* qr = q + ulong(r) * p.q_stride + ulong(h) * MG_HEAD_DIM + lane * 4u;
    const uint2 qb = *reinterpret_cast<device const uint2*>(qr);
    const float q0 = as_type<float>(qb.x << 16), q1 = as_type<float>(qb.x & 0xFFFF0000u);
    const float q2 = as_type<float>(qb.y << 16), q3 = as_type<float>(qb.y & 0xFFFF0000u);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = sg; i < n_keys; i += MG_ATTN_SPLITS) {
        const uint  slot = (i < n_ctx) ? (lo + i) : t_slots[i - n_ctx];
        const ulong ad   = mg_kv_addr(page_table, slot, p.page_tokens, p.hkv, kvh) + lane * 4u;
        const uint2 kb   = *reinterpret_cast<device const uint2*>(k_pool + ad);
        float d = q0 * as_type<float>(kb.x << 16);
        d = fma(q1, as_type<float>(kb.x & 0xFFFF0000u), d);
        d = fma(q2, as_type<float>(kb.y << 16), d);
        d = fma(q3, as_type<float>(kb.y & 0xFFFF0000u), d);
        const float s     = simd_sum(d) * p.scale;
        const float m_new = max(m, s);
        const float corr  = precise::exp(m - m_new);
        const float pe    = precise::exp(s - m_new);
        const uint2 vb    = *reinterpret_cast<device const uint2*>(v_pool + ad);
        l  = fma(l, corr, pe);
        a0 = fma(a0, corr, pe * as_type<float>(vb.x << 16));
        a1 = fma(a1, corr, pe * as_type<float>(vb.x & 0xFFFF0000u));
        a2 = fma(a2, corr, pe * as_type<float>(vb.y << 16));
        a3 = fma(a3, corr, pe * as_type<float>(vb.y & 0xFFFF0000u));
        m  = m_new;
    }
    if (lane == 0u) {
        t_m[sg] = m;
        t_l[sg] = l;
    }
    t_acc[sg * MG_HEAD_DIM + lane * 4u + 0u] = a0;
    t_acc[sg * MG_HEAD_DIM + lane * 4u + 1u] = a1;
    t_acc[sg * MG_HEAD_DIM + lane * 4u + 2u] = a2;
    t_acc[sg * MG_HEAD_DIM + lane * 4u + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MG_HEAD_DIM) {
        float M = t_m[0];
        for (uint s = 1u; s < MG_ATTN_SPLITS; ++s) {
            M = max(M, t_m[s]);
        }
        float L = 0.0f;
        float O = 0.0f;
        for (uint s = 0u; s < MG_ATTN_SPLITS; ++s) {
            const float f = (t_l[s] > 0.0f) ? precise::exp(t_m[s] - M) : 0.0f;
            L = fma(t_l[s], f, L);
            O = fma(t_acc[s * MG_HEAD_DIM + tid], f, O);
        }
        out[ulong(r) * p.o_stride + ulong(h) * MG_HEAD_DIM + tid] = mg_f2bf((L > 0.0f) ? (O / L) : 0.0f);
    }
}
#endif // !MG_NAX

#endif // __METAL_VERSION__

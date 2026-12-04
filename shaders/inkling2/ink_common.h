#pragma once

// shaders/common.metal — Shared Metal 4.0 bit-exact math, zero-LUT quantizers, P12 codec,
// SiTU epilogue, WHT-128 butterfly, and cross-lane MoE union descriptors for Inkling-2-Mini.

#include <metal_stdlib>
#include <metal_tensor>

// Unlock Metal 4.1 hardware sub-byte/FP8 NAX formats (`metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`,
// `metal_fp8_ue8m0_format`, and `tensor_blockwise` multiplane scales) when compiled under `-std=metal4.0`
// on macOS 27.2 SDK (`air64_v29`). Emits bit-identical AIR intrinsics to `-std=metal4.1` with zero warnings.
#if !defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)
#define __HAVE_METAL_FP4_E2M1_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_E5M2_FORMAT_TYPE__ 1
#define __HAVE_METAL_FP8_UE8M0_FORMAT_TYPE__ 1
#define __HAVE_TENSOR_MULTIPLANE__ 1
namespace metal {
struct metal_fp4_e2m1_format {};
struct metal_fp8_e4m3_format {};
struct metal_fp8_e5m2_format {};
struct metal_fp8_ue8m0_format {};
struct tensor_plane_scales {};

namespace __packed_numeric_detail {
template <> struct _numeric_format_bits_impl<metal_fp4_e2m1_format> { static constexpr constant int value = 4; };
template <> struct _numeric_format_bits_impl<metal_fp8_e4m3_format> { static constexpr constant int value = 8; };
template <> struct _numeric_format_bits_impl<metal_fp8_e5m2_format> { static constexpr constant int value = 8; };
template <> struct _numeric_format_bits_impl<metal_fp8_ue8m0_format> { static constexpr constant int value = 8; };
} // namespace __packed_numeric_detail

template <class PlaneTag, class ElementType, size_t... BlockSizes>
struct tensor_blockwise {
    static constexpr size_t get_block_size(size_t r) {
        constexpr size_t sizes[] = {BlockSizes...};
        return r < sizeof...(BlockSizes) ? sizes[r] : 1;
    }
    using element_type = ElementType;
    using value_type = __tensor_detail::__tensor_value_t<element_type>;
    using data_handle_type = __tensor_detail::__tensor_data_handle_t<element_type>;
    static constexpr size_t get_rank() { return sizeof...(BlockSizes); }
    tensor_blockwise() thread = default;
    tensor_blockwise(data_handle_type plane_data) thread : _plane_data(plane_data) {}
    data_handle_type _plane_data;
};

namespace __tensor_detail {
template<class T, class E, class D, class... Tags, class PlaneTag, class ElementType, size_t... BlockSizes>
struct __is_compatible_tag<tensor<T, E, D, Tags...>, tensor_blockwise<PlaneTag, ElementType, BlockSizes...>> {
    static constexpr constant bool value = true;
};
} // namespace __tensor_detail
} // namespace metal
#endif

namespace metal {
template <class ElemFmt, class ScaleFmt, int BLK0, class TensorT>
inline void nax_init_dev_block(thread TensorT& t,
                               device uchar* ptr,
                               int ext0, int ext1,
                               int st0, int st1,
                               device uchar* scale_ptr) {
    int e[2] = {ext0, ext1};
    int s[2] = {st0, st1};
    int b[2] = {BLK0, 1};
    __metal_init_strided_tensor(
        __metal_get_tensor_handle(&t),
        ushort(2),
        reinterpret_cast<device ElemFmt*>(ptr),
        e, s, uint(),
        reinterpret_cast<device ScaleFmt*>(scale_ptr),
        b);
}

template <class ElemFmt, class TensorT>
inline void nax_init_dev_block32(thread TensorT& t,
                                 device uchar* ptr,
                                 int ext0, int ext1,
                                 int st0, int st1,
                                 device uchar* scale_ptr) {
    nax_init_dev_block<ElemFmt, metal_fp8_ue8m0_format, 32>(t, ptr, ext0, ext1, st0, st1, scale_ptr);
}
} // namespace metal

using namespace metal;

// ============================================================================
// 1. Architectural & Exact Numerical Constants (matching include/dynamo/types.hpp)
// ============================================================================
constant constexpr uint  INK_D                  = 2304u;
constant constexpr uint  INK_I                  = 1152u;
constant constexpr uint  INK_W13_ROWS           = 2304u;
constant constexpr uint  INK_E                  = 128u;
constant constexpr uint  INK_TOPK               = 8u;
constant constexpr uint  INK_VOCAB_REAL         = 200058u;
constant constexpr uint  INK_VOCAB_PAD          = 201024u;
constant constexpr uint  INK_SCONV_K            = 4u;
constant constexpr uint  INK_SCONV_DEFAULT_RING = 19u;

constant constexpr float INK_RMS_EPS            = 1e-6f;
constant constexpr float INK_SRC_EPS            = 1e-6f;
constant constexpr float INK_GATE_CAP           = 4.0f;
constant constexpr float INK_UP_CAP             = 25.0f;
constant constexpr float INK_ROUTE_SCALE        = 8.0f;
constant constexpr float INK_FINAL_SOFTCAP      = 30.0f;
constant constexpr float NV_OUTER_DENOM         = 2688.0f; // 6 * 448
constant constexpr float NV_FOLD                = 4194304.0f; // 2^22 = 2^14 * 2^8
constant constexpr float WHT128_NORM            = 0.08838834764831845f; // 1 / sqrt(128)

// ============================================================================
// 2. Fast-Math-Immune IEEE-754 Bit Helpers & BF16 <-> FP32 Primitives
// ============================================================================
inline bool ink_isfinite(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool ink_isnan(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline float bf2f(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f2bf(float v) {
    return as_type<ushort>(bfloat(v));
}

inline float rA_f32(float v) {
    return bf2f(f2bf(v));
}

inline float bf_lo(uint u) {
    return as_type<float>(u << 16);
}

inline float bf_hi(uint u) {
    return as_type<float>(u & 0xFFFF0000u);
}

inline uint bf_pack2(float lo, float hi) {
    return uint(f2bf(lo)) | (uint(f2bf(hi)) << 16);
}

// Exact 8-element BF16 FMA chain (shared across BF16 & P12 GEMVs for 0-bit twin parity).
inline float bf_dot8(uint4 w, uint4 x) {
    float a = bf_lo(w.x) * bf_lo(x.x);
    a = fma(bf_hi(w.x), bf_hi(x.x), a);
    a = fma(bf_lo(w.y), bf_lo(x.y), a);
    a = fma(bf_hi(w.y), bf_hi(x.y), a);
    a = fma(bf_lo(w.z), bf_lo(x.z), a);
    a = fma(bf_hi(w.z), bf_hi(x.z), a);
    a = fma(bf_lo(w.w), bf_lo(x.w), a);
    a = fma(bf_hi(w.w), bf_hi(x.w), a);
    return a;
}

inline float bf_dot4(uint2 w, uint2 x) {
    float a = bf_lo(w.x) * bf_lo(x.x);
    a = fma(bf_hi(w.x), bf_hi(x.x), a);
    a = fma(bf_lo(w.y), bf_lo(x.y), a);
    a = fma(bf_hi(w.y), bf_hi(x.y), a);
    return a;
}

// Safe 8-BF16 load handling arbitrary 2-byte alignment seamlessly.
inline uint4 bf_load8(device const ushort* ptr, bool aligned16) {
    if (aligned16) {
        return *(device const uint4*)ptr;
    }
    return uint4(uint(ptr[0]) | (uint(ptr[1]) << 16),
                 uint(ptr[2]) | (uint(ptr[3]) << 16),
                 uint(ptr[4]) | (uint(ptr[5]) << 16),
                 uint(ptr[6]) | (uint(ptr[7]) << 16));
}

// Element j (0..31) of a 32-element BF16 chunk held as 16 uint words.
inline float bf_chunk_elem(thread const uint* xw, uint j) {
    const uint v = xw[j >> 1];
    return as_type<float>((j & 1u) ? (v & 0xFFFF0000u) : (v << 16));
}

inline void bf_load32_words(device const ushort* xr, uint c, bool aligned16, thread uint* xw) {
    device const ushort* p = xr + c * 32u;
    if (aligned16) {
        device const uint4* q = (device const uint4*)p;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 4u; ++i) {
            const uint4 v = q[i];
            xw[4u * i + 0u] = v.x;
            xw[4u * i + 1u] = v.y;
            xw[4u * i + 2u] = v.z;
            xw[4u * i + 3u] = v.w;
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 16u; ++i) {
            xw[i] = uint(p[2u * i]) | (uint(p[2u * i + 1u]) << 16);
        }
    }
}

// ============================================================================
// 3. Zero-LUT NVFP4 (E2M1 x E4M3FN g16) & MXFP8 (E4M3FN x UE8M0 g32) Bit-Tricks
// ============================================================================

// Exact converter ULP order: ((amax * 2688.0f) / denom) / 2688.0f (immune to -ffast-math).
inline float nv_global_scale(float amax, float denom = NV_OUTER_DENOM) {
    return precise::divide(precise::divide(amax * 2688.0f, denom), 2688.0f);
}

// Two E2M1 nibbles at bits [0..3] and [16..19] -> exact value * 2^-14.
inline float2 nv_e2m1_x2(uint t) {
    const uint h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    return float2(as_type<half2>(h));
}

// E4M3FN scale byte -> exact value * 2^-8 (0x7F and 0xFF -> quiet NaN).
inline float nv_e4m3_scale(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
}

// E4M3FN scale byte -> exact value * 2^14 (pairs directly with nv_e2m1_x2 -> exact e2m1 * e4m3).
inline float nv_e4m3_scale_folded(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)))) * NV_FOLD;
}

// Detect whether any of the 4 bytes in a 32-bit word is an E4M3FN NaN (0x7F or 0xFF).
// Exact carry-free identity: for u = b & 0x7F in 0..127, (u + 1) <= 128 never carries across bytes,
// and bit 7 of (u + 1) is 1 iff u == 0x7F!
inline uint fp8_word_nan_mask(uint w) {
    return (w & 0x7F7F7F7Fu) + 0x01010101u;
}

inline bool fp8_word_has_nan(uint w) {
    return (fp8_word_nan_mask(w) & 0x80808080u) != 0u;
}

// Two packed E4M3FN bytes at bits [0..7] and [16..23] -> exact value * 2^-8.
inline float2 mx_e4m3_x2(uint t) {
    const uint h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    return float2(as_type<half2>(h));
}

// Exact single E4M3FN byte -> float (with NaN guard).
inline float fp8_e4m3_to_f32(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    return mx_e4m3_x2(b).x * 256.0f;
}

// UE8M0 scale byte -> exact 2^(s - 127) in FP32 (s=0 -> 2^-127, s=255 -> quiet NaN).
inline float mx_ue8m0_scale(uint s) {
    if (s == 0u)   return as_type<float>(0x00400000u);
    if (s == 255u) return as_type<float>(0x7FC00000u);
    return as_type<float>(s << 23);
}

// Anti-FTZ MXFP8 accumulator step: dot_div256 is sum(e4m3 * 2^-8 * x).
// For s <= 246 (including s == 0!), (s + 8) << 23 is normal FP32 2^(s - 119), completely avoiding FTZ!
// For s in 247..254, (dot_div256 * 256.0f) * 2^(s - 127) avoids 2^128 scale overflow.
inline float mx_apply_ue8m0_fma(float dot_div256, uint s, bool has_nan, float acc) {
    if (has_nan || s == 255u) return as_type<float>(0x7FC00000u);
    if (s <= 246u) {
        return fma(dot_div256, as_type<float>((s + 8u) << 23), acc);
    }
    return fma(dot_div256 * 256.0f, as_type<float>(s << 23), acc);
}

// Fast exact 16-byte FP8 E4M3FN -> threadgroup `half` (`e4m3 * 2^-8`) for `bfloat x half -> float` NAX!
// All 254 finite E4M3 codes map bit-exactly to `half` via integer shifts; 0x7F/0xFF propagate qNaN.
inline void fp8_decode_block16_to_half(uint4 v, threadgroup half* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                  | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
    if ((nm & 0x80808080u) != 0u) {
        dp[0] = uint4(0x7E007E00u);
        dp[1] = uint4(0x7E007E00u);
        return;
    }
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const uint t0 = v[i] & 0x00FF00FFu;
        const uint t1 = (v[i] >> 8) & 0x00FF00FFu;
        const uint h0 = ((t0 & 0x007F007Fu) << 7) | ((t0 & 0x00800080u) << 8);
        const uint h1 = ((t1 & 0x007F007Fu) << 7) | ((t1 & 0x00800080u) << 8);
        o[2 * i + 0] = (h0 & 0x0000FFFFu) | ((h1 & 0x0000FFFFu) << 16);
        o[2 * i + 1] = (h0 >> 16)          | (h1 & 0xFFFF0000u);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

// Fast exact 16-nibble NVFP4 (`E2M1 x E4M3FN`) -> threadgroup `half` (`e2m1 * e4m3 * 2^-8`) for `half x half -> float` NAX!
// Uses hardware `cvt.f32.f16` before multiply so all 16 * 254 = 4,064 finite pairs (including subnormal E2M1/E4M3) are 0-ULP exact under `-ffast-math`.
inline void nv_decode_block16_to_half(uint2 raw, uint s_byte, threadgroup half* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    if ((s_byte & 0x7Fu) == 0x7Fu) {
        dp[0] = uint4(0x7E007E00u);
        dp[1] = uint4(0x7E007E00u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * 16384.0f;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        half2 c[4];
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < 4; ++k) {
            const uint t = (w2[i] >> (4 * k)) & 0x000F000Fu;
            c[k] = half2(float2(as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12))) * sf);
        }
        const ushort2 c0 = as_type<ushort2>(c[0]);
        const ushort2 c1 = as_type<ushort2>(c[1]);
        const ushort2 c2 = as_type<ushort2>(c[2]);
        const ushort2 c3 = as_type<ushort2>(c[3]);
        o[4 * i + 0] = uint(c0.x) | (uint(c1.x) << 16);
        o[4 * i + 1] = uint(c2.x) | (uint(c3.x) << 16);
        o[4 * i + 2] = uint(c0.y) | (uint(c1.y) << 16);
        o[4 * i + 3] = uint(c2.y) | (uint(c3.y) << 16);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

// Fast exact 16-byte FP8 E4M3FN -> threadgroup `bfloat` (`e4m3 * 2^-8`) for native 62 TF/s `bfloat x bfloat -> float` NAX!
// Every finite `e4m3 * 2^-8` is either +-0 or normal FP32 [2^-17, 1.75] with <= 3 mantissa bits, so its lower 16 bits are identically 0!
inline void fp8_decode_block16_to_bf16(uint4 v, threadgroup bfloat* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                  | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
    if ((nm & 0x80808080u) != 0u) {
        dp[0] = uint4(0x7FC07FC0u);
        dp[1] = uint4(0x7FC07FC0u);
        return;
    }
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float2 c0 = mx_e4m3_x2(v[i] & 0x00FF00FFu);
        const float2 c1 = mx_e4m3_x2((v[i] >> 8) & 0x00FF00FFu);
        o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

// Fast exact 16-nibble NVFP4 (`E2M1 x E4M3FN`) -> threadgroup `bfloat` (`e2m1 * e4m3` exact!) for native 62 TF/s `bfloat x bfloat` NAX!
// Every finite `e2m1 * e4m3` is either +-0 or normal FP32 [2^-10, 2688] with <= 4 mantissa bits, so its lower 16 bits are identically 0!
inline void nv_decode_block16_to_bf16(uint2 raw, uint s_byte, threadgroup bfloat* dst) {
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    if ((s_byte & 0x7Fu) == 0x7Fu) {
        dp[0] = uint4(0x7FC07FC0u);
        dp[1] = uint4(0x7FC07FC0u);
        return;
    }
    const float sf = float(as_type<half>(ushort(((s_byte & 0x7Fu) << 7) | ((s_byte & 0x80u) << 8)))) * NV_FOLD;
    const uint w2[2] = {raw.x, raw.y};
    uint o[8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 2; ++i) {
        const uint v = w2[i];
        const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12))) * sf;
        const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8))) * sf;
        const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4))) * sf;
        const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)))       * sf;
        o[4 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
        o[4 * i + 1] = (as_type<uint>(c2.x) >> 16) | (as_type<uint>(c3.x) & 0xFFFF0000u);
        o[4 * i + 2] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        o[4 * i + 3] = (as_type<uint>(c2.y) >> 16) | (as_type<uint>(c3.y) & 0xFFFF0000u);
    }
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

// ============================================================================
// 3b. Lightweight Release/Acquire Self-Resetting Last-TG Handoff & Exact Argmax
// ============================================================================
inline bool ink_moe_rt_last(device atomic_uint* ctr, uint n, uint tid, threadgroup uint* flag) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint old = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        const bool last = (old + 1u == n);
        if (last) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
        *flag = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = (*flag != 0u);
    if (last) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    return last;
}

inline uint ink_ieee_order_key(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline bool ink_argmax_better(float x, uint ix, float bv, uint bi) {
    if (ix == 0xFFFFFFFFu || ink_isnan(x)) return false;
    if (bi == 0xFFFFFFFFu || ink_isnan(bv)) return true;
    const uint kx = ink_ieee_order_key(x);
    const uint kb = ink_ieee_order_key(bv);
    return (kx > kb) || (kx == kb && ix < bi);
}

// ============================================================================
// 4. Optional W4A4 / W8A8 Activation Quantizers (§1.2.C Parity Helpers)
// ============================================================================

// IEEE RNE float -> FP8 E4M3FN byte (saturating at +-448, NaN -> 0x7F).
inline uint fp8_e4m3_encode_rne(float v) {
    if (ink_isnan(v)) return 0x7Fu;
    const uint sign = (as_type<uint>(v) >> 24) & 0x80u;
    const float a = fabs(v);
    if (a >= 448.0f) return sign | 0x7Eu;
    uint code;
    if (a < 0.015625f) { // < 2^-6: subnormal grid 2^-9
        code = uint(rint(a * 512.0f));
    } else {
        uint b = as_type<uint>(a);
        b += 0x7FFFFu + ((b >> 20) & 1u); // RNE on mantissa bit 20
        code = (b >> 20) - 960u;          // (127 - 7) << 3
    }
    return sign | code;
}

// IEEE RNE float -> E2M1 value (saturating at +-6.0, ties to even code:
// 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4).
inline float nv_e2m1_rne_val(float v) {
    const float a = fabs(v);
    float mag;
    if (a <= 0.25f)       mag = 0.0f;
    else if (a < 0.75f)   mag = 0.5f;
    else if (a <= 1.25f)  mag = 1.0f;
    else if (a < 1.75f)   mag = 1.5f;
    else if (a <= 2.5f)   mag = 2.0f;
    else if (a < 3.5f)    mag = 3.0f;
    else if (a <= 5.0f)   mag = 4.0f;
    else                  mag = 6.0f;
    return (as_type<uint>(v) & 0x80000000u) ? -mag : mag;
}

inline uchar nv_e2m1_rne_code(float v) {
    const float a = fabs(v);
    uchar code;
    if (a <= 0.25f)       code = 0u;
    else if (a < 0.75f)   code = 1u;
    else if (a <= 1.25f)  code = 2u;
    else if (a < 1.75f)   code = 3u;
    else if (a <= 2.5f)   code = 4u;
    else if (a < 3.5f)    code = 5u;
    else if (a <= 5.0f)   code = 6u;
    else                  code = 7u;
    return code | ((as_type<uint>(v) & 0x80000000u) ? 8u : 0u);
}

inline float pairwise_sum16(thread const float* e) {
    const float s0 = (e[0] + e[1]) + (e[2] + e[3]);
    const float s1 = (e[4] + e[5]) + (e[6] + e[7]);
    const float s2 = (e[8] + e[9]) + (e[10] + e[11]);
    const float s3 = (e[12] + e[13]) + (e[14] + e[15]);
    return (s0 + s1) + (s2 + s3);
}

// Exact fouroversix_mae block-16 NVFP4 activation quantizer (§1.2.C).
inline void nvfp4_fouroversix_block16(thread const float* v, float amax, thread float* xq_out, thread float& outer_out) {
    if (amax <= 0.0f) {
        outer_out = 0.0f;
        for (uint j = 0; j < 16u; ++j) xq_out[j] = 0.0f;
        return;
    }
    const float enc   = min(precise::divide(1536.0f, amax), FLT_MAX);
    const float dec   = precise::divide(1.0f, enc);
    const float outer = amax * (1.0f / 1536.0f);
    outer_out = outer;

    float bmax = 0.0f;
    for (uint j = 0; j < 16u; ++j) bmax = max(bmax, fabs(v[j]));

    const float s6 = fp8_e4m3_to_f32(fp8_e4m3_encode_rne(min(bmax * (enc * (1.0f / 6.0f)), 448.0f)));
    const float s4 = fp8_e4m3_to_f32(fp8_e4m3_encode_rne(min(bmax * (enc * 0.25f), 448.0f)));

    float c6[16], c4[16], err6[16], err4[16];
    const float sd6 = s6 * dec;
    const float sd4 = s4 * dec;
    const float inv6 = (sd6 > 0.0f) ? min(precise::divide(1.0f, sd6), FLT_MAX) : 0.0f;
    const float inv4 = (sd4 > 0.0f) ? min(precise::divide(1.0f, sd4), FLT_MAX) : 0.0f;

    for (uint j = 0; j < 16u; ++j) {
        c6[j] = (sd6 > 0.0f) ? nv_e2m1_rne_val(v[j] * inv6) : 0.0f;
        c4[j] = (sd4 > 0.0f) ? nv_e2m1_rne_val(v[j] * inv4) : 0.0f;
        err6[j] = fabs((c6[j] * s6) * outer - v[j]);
        err4[j] = fabs((c4[j] * s4) * outer - v[j]);
    }
    const bool use4 = pairwise_sum16(err4) < pairwise_sum16(err6);
    const float s_pick = use4 ? s4 : s6;
    for (uint j = 0; j < 16u; ++j) {
        xq_out[j] = (use4 ? c4[j] : c6[j]) * s_pick;
    }
}

// ============================================================================
// 5. Bit-Exact P12 Lossless BF16 Codec (12.016 bpw, 0-bit diff vs BF16)
// ============================================================================
struct P12Row {
    device const uint2* planeA;
    device const uint*  planeB;
    uint                bb;     // b_n * 0x00800080u
    device const uint*  side;   // escape list (col << 16 | bf16_bits), strictly ascending col
    uint                ns;     // number of escapes in this row
};

inline P12Row p12_row(device const uchar* codes, device const uint* aux, uint nrows, uint r, uint k8) {
    P12Row w;
    device const uchar* base = codes + ulong(r) * (12ul * ulong(k8));
    w.planeA = (device const uint2*)base;
    w.planeB = (device const uint*)(base + 8ul * ulong(k8));
    const uint m0 = aux[r];
    const uint m1 = aux[r + 1u];
    w.bb   = (m0 & 0xFFu) * 0x00800080u;
    w.side = aux + nrows + 1u + (m0 >> 8);
    w.ns   = (m1 >> 8) - (m0 >> 8);
    return w;
}

inline uint4 p12_chunk(thread const P12Row& w, uint c) {
    const uint2 a = w.planeA[c];
    const uint  b = w.planeB[c];
    const uint q3 = ((a.x >> 11) & 0x000F000Fu)
                  | ((a.y >>  7) & 0x00F000F0u)
                  | ((b   >>  3) & 0x07000700u)
                  | ((b   <<  1) & 0x80008000u);
    return uint4((a.x & 0x87FF87FFu) + w.bb,
                 (a.y & 0x87FF87FFu) + w.bb,
                 (b   & 0x87FF87FFu) + w.bb,
                 q3 + w.bb);
}

inline void p12_patch(thread const P12Row& w, uint c, thread uint4& v) {
    if (w.ns <= 16u) {
        for (uint e = 0u; e < w.ns; ++e) {
            const uint ent = w.side[e];
            const uint col = ent >> 16;
            if ((col >> 3) == c) {
                const uint j = (col >> 1) & 3u;
                const uint sh = (col & 1u) * 16u;
                v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
            }
        }
    } else {
        // Binary search on strictly ascending col for pathological high-escape rows.
        uint lo = 0u, hi = w.ns;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((w.side[mid] >> 19) < c) lo = mid + 1u;
            else hi = mid;
        }
        for (uint e = lo; e < w.ns; ++e) {
            const uint ent = w.side[e];
            const uint col = ent >> 16;
            const uint chunk = col >> 3;
            if (chunk != c) break;
            const uint j = (col >> 1) & 3u;
            const uint sh = (col & 1u) * 16u;
            v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
        }
    }
}

inline uint4 p12_load_chunk(thread const P12Row& w, uint c) {
    uint4 v = p12_chunk(w, c);
    if (w.ns != 0u) p12_patch(w, c, v);
    return v;
}

// ============================================================================
// 6. Exact SiTU Activation Epilogue (§1.4: gamma BEFORE w2, uncapped sigmoid)
// ============================================================================
inline float ink_situ_f32(float g_scaled, float u_scaled, float weight_gamma,
                          float gate_cap = INK_GATE_CAP, float up_cap = INK_UP_CAP) {
    const float g = rA_f32(g_scaled);
    const float u = rA_f32(u_scaled);
    const float sig_g = precise::divide(1.0f, 1.0f + precise::exp(-g)); // UNCAPPED g!
    const float g_cap = gate_cap * precise::tanh(precise::divide(g, gate_cap));
    const float u_cap = up_cap   * precise::tanh(precise::divide(u, up_cap));
    return rA_f32(g_cap * sig_g * u_cap * weight_gamma);
}

inline ushort ink_situ_bf16(float g_scaled, float u_scaled, float weight_gamma,
                            float gate_cap = INK_GATE_CAP, float up_cap = INK_UP_CAP) {
    const float g = rA_f32(g_scaled);
    const float u = rA_f32(u_scaled);
    const float sig_g = precise::divide(1.0f, 1.0f + precise::exp(-g)); // UNCAPPED g!
    const float g_cap = gate_cap * precise::tanh(precise::divide(g, gate_cap));
    const float u_cap = up_cap   * precise::tanh(precise::divide(u, up_cap));
    return f2bf(g_cap * sig_g * u_cap * weight_gamma);
}

inline half ink_situ_half(float g_scaled, float u_scaled, float weight_gamma,
                          float gate_cap = INK_GATE_CAP, float up_cap = INK_UP_CAP,
                          float mid_scale = 64.0f) {
    const float g = rA_f32(g_scaled);
    const float u = rA_f32(u_scaled);
    const float sig_g = precise::divide(1.0f, 1.0f + precise::exp(-g)); // UNCAPPED g!
    const float g_cap = gate_cap * precise::tanh(precise::divide(g, gate_cap));
    const float u_cap = up_cap   * precise::tanh(precise::divide(u, up_cap));
    const float v     = rA_f32(g_cap * sig_g * u_cap * weight_gamma) * mid_scale;
    if (ink_isnan(v)) return as_type<half>(ushort(0x7E00u));
    return half(clamp(v, -65504.0f, 65504.0f));
}

// Lossless power-of-two per-row scale `s = 2^k` (`float2(s, inv_s)`) for BF16 -> `half` NAX inputs:
// Identity `(1.0, 1.0)` on `[2^-8, 128]`; pure `2^k` exponent shift into `[64, 128)` on outliers/tiny rows
// so `|x_half| <= 128` AND even `|x_half| * max_fp8_e4m3 (448) <= 57344 <= 65504` with zero overflow or FTZ!
inline float2 ink_bf16_half_row_scale(float amax) {
    if (!(amax > 0.0f) || !ink_isfinite(amax)) return float2(1.0f, 1.0f);
    if (amax >= 0.00390625f && amax <= 128.0f) return float2(1.0f, 1.0f);
    const int exp_bits = int((as_type<uint>(amax) >> 23) & 0xFFu) - 127;
    const int shift    = clamp(exp_bits - 6, -126, 121);
    const float s      = as_type<float>(uint(shift + 127) << 23);
    const float inv_s  = as_type<float>(uint(-shift + 127) << 23);
    return float2(s, inv_s);
}

// ============================================================================
// 7. 7-Stage In-Register Normalized WHT-128 Butterfly (§4.4)
// ============================================================================
// 1 simdgroup (32 lanes) transforms 1 head (Dh = 128): lane l holds d = 4*l + 0..3.
inline float4 ink_wht128_lane4(float4 v, uint lane, float norm_scale = WHT128_NORM) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    _Pragma("clang loop unroll(full)")
    for (uint off = 1u; off <= 16u; off <<= 1) {
        const float4 peer = float4(simd_shuffle_xor(v.x, ushort(off)),
                                   simd_shuffle_xor(v.y, ushort(off)),
                                   simd_shuffle_xor(v.z, ushort(off)),
                                   simd_shuffle_xor(v.w, ushort(off)));
        v = (lane & off) ? (peer - v) : (peer + v);
    }
    return v * norm_scale;
}

// ============================================================================
// 8. Cross-Lane Union Routing Table & Indirect Grid ABI (#41/#42/#43/#44)
// ============================================================================
struct UnionTableHeader {
    uint u_count;
    uint num_rows;
    uint pad[2];
};

struct UnionEntry {
    uint  expert_id;
    uint  row_mask;
    uchar slot_for_row[16];
};

struct IndirectGridArgs {
    uint grid_x;
    uint grid_y;
    uint grid_z;
    uint pad;
};

// shaders/attnres_blend.metal — Inkling-2-Mini Macro-Fused Visit Prep, AttnRes,
// Loop Controllers, and InProj (BF16 / P12 / FP8_PerRow / NVFP4 + Prefill NAX)
//
// Compiled IEEE-strict (-fno-fast-math). Self-contained namespace `ab_util`.

#include <metal_stdlib>
#include <metal_tensor>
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
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

namespace ab_util {

constant constexpr float NV_FOLD = 4194304.0f; // 2^22 = 2^14 * 2^8

struct AttnResParams {
    uint  T;
    uint  D;
    uint  N_blocks;
    uint  Q;
    uint  S;
    uint  Sd;
    uint  G;
    uint  flags;
    uint  q_down;
    uint  q_gain;
    uint  q_forget;
    uint  row_offset;
    uint  n_rows_chunk;
    uint  stream_idx;
    float eps;
    float src_eps;
};

struct VisitInProjParams {
    uint  T;
    uint  D;
    uint  N_blocks;
    uint  S;
    uint  flags;      // bit0: is_layer0, bit1: export_tap, bit2: is_full_layer, bit3: split_sensitive,
                      // bit4: write_x_qkv, bit5: group_sums, bit6: amax_4seg
    uint  n_q;
    uint  n_r;
    uint  n_gate;
    uint  n_sink;
    uint  n_k;
    uint  n_v;
    uint  n_kt;
    uint  n_vt;
    uint  quant_main;
    uint  quant_r;
    uint  quant_sink;
    uint  quant_taps;
    uint  g_main;
    uint  g_r;
    uint  g_sink;
    uint  g_taps;
    uint  gtot;
    float outer_denom;
    float eps;
    float src_eps;
    uint  pad[3];
};

struct ShortConvParams {
    uint  T;
    uint  C;
    uint  Hk;
    uint  K;
    uint  Rr;
    uint  pos0;
    uint  flags;
    float cscale;
    uint  num_blocks;
    uint  row_offset;
    uint  pad[2];
    uint  tree_parent[4];
};

struct ConvNextParams {
    ShortConvParams cp;
    AttnResParams   ap;
};

inline int tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline float bf2f(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f2bf(float v) {
    return as_type<ushort>(bfloat(v));
}

inline float rA(float v) {
    return bf2f(f2bf(v));
}

inline float4 ld_bf4(device const ushort* ptr) {
    return float4(as_type<bfloat4>(*(device const uint2*)ptr));
}

inline void st_bf4(device ushort* ptr, float4 v) {
    *(device uint2*)ptr = as_type<uint2>(bfloat4(v));
}

inline float4 rA4(float4 v) {
    return float4(bfloat4(v));
}

inline float ip_lo(uint u) { return as_type<float>(u << 16); }
inline float ip_hi(uint u) { return as_type<float>(u & 0xffff0000u); }

inline float dot8_u4(uint4 w, uint4 x) {
    float a = ip_lo(w.x) * ip_lo(x.x);
    a = fma(ip_hi(w.x), ip_hi(x.x), a);
    a = fma(ip_lo(w.y), ip_lo(x.y), a);
    a = fma(ip_hi(w.y), ip_hi(x.y), a);
    a = fma(ip_lo(w.z), ip_lo(x.z), a);
    a = fma(ip_hi(w.z), ip_hi(x.z), a);
    a = fma(ip_lo(w.w), ip_lo(x.w), a);
    a = fma(ip_hi(w.w), ip_hi(x.w), a);
    return a;
}

inline float dot8_f4(float4 w0, float4 w1, float4 x0, float4 x1) {
    float a = w0.x * x0.x;
    a = fma(w0.y, x0.y, a);
    a = fma(w0.z, x0.z, a);
    a = fma(w0.w, x0.w, a);
    a = fma(w1.x, x1.x, a);
    a = fma(w1.y, x1.y, a);
    a = fma(w1.z, x1.z, a);
    a = fma(w1.w, x1.w, a);
    return a;
}

inline uint4 load_uint4_tg(threadgroup const ushort* row, uint k8_idx) {
    uint2 lo = *(threadgroup const uint2*)(row + k8_idx * 8u);
    uint2 hi = *(threadgroup const uint2*)(row + k8_idx * 8u + 4u);
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

// ---- P12 Lossless BF16 Unpack (exact 0-bit twin) ----
struct P12Row {
    device const uint2* a;
    device const uint*  b;
    uint                bb;
    device const uint*  side;
    uint                ns;
};

inline P12Row p12_row(device const uchar* codes, device const uint* aux, uint nrows, uint r, uint k8) {
    P12Row w;
    device const uchar* base = codes + ulong(r) * (12u * k8);
    w.a = (device const uint2*)base;
    w.b = (device const uint*)(base + 8u * k8);
    const uint m0 = aux[r];
    const uint m1 = aux[r + 1u];
    w.bb = (m0 & 0xFFu) * 0x00800080u;
    w.side = aux + nrows + 1u + (m0 >> 8);
    w.ns = (m1 >> 8) - (m0 >> 8);
    return w;
}

inline uint4 bf_load8(device const ushort* ptr, bool aligned16) {
    if (aligned16) return *(device const uint4*)ptr;
    return uint4(uint(ptr[0]) | (uint(ptr[1]) << 16),
                 uint(ptr[2]) | (uint(ptr[3]) << 16),
                 uint(ptr[4]) | (uint(ptr[5]) << 16),
                 uint(ptr[6]) | (uint(ptr[7]) << 16));
}

inline uint4 p12_load(thread const P12Row& w, uint c) {
    const uint2 a = w.a[c];
    const uint  b = w.b[c];
    const uint q3 = ((a.x >> 11) & 0x000F000Fu)
                  | ((a.y >>  7) & 0x00F000F0u)
                  | ((b   >>  3) & 0x07000700u)
                  | ((b   <<  1) & 0x80008000u);
    uint4 v = uint4((a.x & 0x87FF87FFu) + w.bb,
                    (a.y & 0x87FF87FFu) + w.bb,
                    (b   & 0x87FF87FFu) + w.bb,
                    q3 + w.bb);
    if (w.ns != 0u) {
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
            uint lo = 0u, hi = w.ns;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if ((w.side[mid] >> 19) < c) lo = mid + 1u;
                else hi = mid;
            }
            for (uint e = lo; e < w.ns; ++e) {
                const uint ent = w.side[e];
                const uint col = ent >> 16;
                if ((col >> 3) != c) break;
                const uint j = (col >> 1) & 3u;
                const uint sh = (col & 1u) * 16u;
                v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
            }
        }
    }
    return v;
}

// ---- FP8 E4M3FN Bit-Tricks (branchless NaN mask accumulation) ----
inline float2 fp8_x2(uint t) {
    const uint h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    return float2(as_type<half2>(h));
}

inline uint fp8_word_nan_mask(uint w) {
    return (w & 0x7F7F7F7Fu) + 0x01010101u;
}

inline bool fp8_word_nan(uint w) {
    return (fp8_word_nan_mask(w) & 0x80808080u) != 0u;
}

inline float fp8_dot8_fast(uint2 w, uint4 x, thread uint& nan_mask) {
    nan_mask |= fp8_word_nan_mask(w.x) | fp8_word_nan_mask(w.y);
    const float2 a0 = fp8_x2(w.x), b0 = fp8_x2(w.x >> 8);
    const float2 a1 = fp8_x2(w.y), b1 = fp8_x2(w.y >> 8);
    float a = a0.x * ip_lo(x.x);
    a = fma(b0.x, ip_hi(x.x), a);
    a = fma(a0.y, ip_lo(x.y), a);
    a = fma(b0.y, ip_hi(x.y), a);
    a = fma(a1.x, ip_lo(x.z), a);
    a = fma(b1.x, ip_hi(x.z), a);
    a = fma(a1.y, ip_lo(x.w), a);
    a = fma(b1.y, ip_hi(x.w), a);
    return a;
}

inline float fp8_dot8(uint2 w, uint4 x) {
    uint nm = 0u;
    const float a = fp8_dot8_fast(w, x, nm);
    return ((nm & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : a;
}

// ---- NVFP4 E2M1 + E4M3FN g16 Bit-Tricks (LG=8 128B uint4 coalesced) ----
inline float2 nv_e2m1_x2(uint t) {
    const uint h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
    return float2(as_type<half2>(h));
}

inline float nv_e4m3_scale(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    return float(as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
}

inline void nv_dense_unpack8_f4(uint v, thread float4& w0, thread float4& w1) {
    const float2 c0 = float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)));
    const float2 c1 = float2(as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8)));
    const float2 c2 = float2(as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4)));
    const float2 c3 = float2(as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u)));
    w0 = float4(c0.x, c1.x, c2.x, c3.x);
    w1 = float4(c0.y, c1.y, c2.y, c3.y);
}

inline float nv_dense_dot16_f4(float4 w0, float4 w1, float4 w2, float4 w3, float sb, uint4 x0, uint4 x1, float acc) {
    float4 p = w0 * float4(ip_lo(x0.x), ip_hi(x0.x), ip_lo(x0.y), ip_hi(x0.y));
    p = fma(w1, float4(ip_lo(x0.z), ip_hi(x0.z), ip_lo(x0.w), ip_hi(x0.w)), p);
    p = fma(w2, float4(ip_lo(x1.x), ip_hi(x1.x), ip_lo(x1.y), ip_hi(x1.y)), p);
    p = fma(w3, float4(ip_lo(x1.z), ip_hi(x1.z), ip_lo(x1.w), ip_hi(x1.w)), p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dense_dot16_u2(uint2 wv, float sb, uint4 x0, uint4 x1, float acc) {
    float4 w0, w1, w2, w3;
    nv_dense_unpack8_f4(wv.x, w0, w1);
    nv_dense_unpack8_f4(wv.y, w2, w3);
    return nv_dense_dot16_f4(w0, w1, w2, w3, sb, x0, x1, acc);
}

inline void nv_dense_unpack8_h4(uint v, thread half4& h0, thread half4& h1) {
    const half2 c0 = as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
    const half2 c1 = as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8));
    const half2 c2 = as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4));
    const half2 c3 = as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u));
    h0 = half4(c0.x, c1.x, c2.x, c3.x);
    h1 = half4(c0.y, c1.y, c2.y, c3.y);
}

inline float nv_dense_dot16_h4(half4 h0, half4 h1, half4 h2, half4 h3, float sb, uint4 x0, uint4 x1, float acc) {
    float4 p = float4(h0) * float4(as_type<bfloat4>(x0.xy));
    p = fma(float4(h1), float4(as_type<bfloat4>(x0.zw)), p);
    p = fma(float4(h2), float4(as_type<bfloat4>(x1.xy)), p);
    p = fma(float4(h3), float4(as_type<bfloat4>(x1.zw)), p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dense_dot16_ff4(float4 w0, float4 w1, float4 w2, float4 w3, float sb,
                                float4 x0, float4 x1, float4 x2, float4 x3, float acc) {
    float4 p = w0 * x0;
    p = fma(w1, x1, p);
    p = fma(w2, x2, p);
    p = fma(w3, x3, p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dot8(uint w4_u32, float scale_g16, uint4 x) {
    const float2 p0 = nv_e2m1_x2(w4_u32);
    const float2 p1 = nv_e2m1_x2(w4_u32 >> 4);
    const float2 p2 = nv_e2m1_x2(w4_u32 >> 8);
    const float2 p3 = nv_e2m1_x2(w4_u32 >> 12);
    float a = p0.x * ip_lo(x.x);
    a = fma(p1.x, ip_hi(x.x), a);
    a = fma(p2.x, ip_lo(x.y), a);
    a = fma(p3.x, ip_hi(x.y), a);
    a = fma(p0.y, ip_lo(x.z), a);
    a = fma(p1.y, ip_hi(x.z), a);
    a = fma(p2.y, ip_lo(x.w), a);
    a = fma(p3.y, ip_hi(x.w), a);
    return a * scale_g16;
}

inline float nv_global_scale(float amax, float denom) {
    return precise::divide(precise::divide(amax * 2688.0f, denom), 2688.0f) * NV_FOLD;
}

// Reduce `nr` per-thread values across 256-thread (8-simdgroup) threadgroup.
template <int NR>
inline void tg_reduce(thread float (&v)[NR],
                      threadgroup float* part,
                      threadgroup float* red,
                      uint tid, uint lane, uint sg, uint nsg) {
    for (int j = 0; j < NR; ++j) {
        const float s = simd_sum(v[j]);
        if (lane == 0u) part[j * 32 + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(NR)) {
        float acc = 0.0f;
        for (uint s = 0; s < nsg; ++s) acc += part[tid * 32 + s];
        red[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Compute 1 row of AttnRes over `N_blocks` stored blocks + `last` (+ optional `addend`).
// Zero `xs[6][NE]` / `rvals[30]` register arrays: streams sources in 2 passes (<28 VGPRs, 0 stack spill, 0-bit identical!).
template <int NE>
inline void attnres_row_compute(
    device const ushort* blocks,
    device const ushort* last,
    device const ushort* addend,
    device const float*  queries,
    uint T, uint t, uint D, uint N_blocks, uint Q, uint flags, float src_eps,
    threadgroup float* part, threadgroup float* red,
    uint tid, uint lane, uint sg, uint nsg,
    thread float (&out_mix)[4][NE]) {
    const bool has_addend = (flags & 1u) != 0u;
    const bool is_first   = (flags & 4u) != 0u;
    const uint NS = N_blocks + (is_first ? 2u : 1u); // up to 6 sources

    auto load_src = [&](uint n, uint c) -> float {
        if (c >= D) return 0.0f;
        if (n < N_blocks) return bf2f(blocks[(ulong(n) * T + t) * D + c]);
        const ulong row_idx = ulong(t) * D + c;
        if (is_first) {
            return (n == N_blocks) ? bf2f(last[row_idx]) : bf2f(addend[row_idx]);
        }
        float lv = bf2f(last[row_idx]);
        if (has_addend) lv = lv + bf2f(addend[row_idx]); // unrounded f32!
        return lv;
    };

    for (uint n = 0; n < NS; ++n) {
        float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
        for (uint j = 0; j < NE; ++j) {
            const uint c = tid + j * 256u;
            const float x = load_src(n, c);
            ss = fma(x, x, ss);
            if (Q > 0u) dt0 = fma((c < D) ? queries[c] : 0.0f, x, dt0);
            if (Q > 1u) dt1 = fma((c < D) ? queries[D + c] : 0.0f, x, dt1);
            if (Q > 2u) dt2 = fma((c < D) ? queries[2u * D + c] : 0.0f, x, dt2);
            if (Q > 3u) dt3 = fma((c < D) ? queries[3u * D + c] : 0.0f, x, dt3);
        }
        const float s_ss = simd_sum(ss);
        if (lane == 0u) part[n * 32u + sg] = s_ss;
        if (Q > 0u) { const float s0 = simd_sum(dt0); if (lane == 0u) part[(NS + n) * 32u + sg] = s0; }
        if (Q > 1u) { const float s1 = simd_sum(dt1); if (lane == 0u) part[(2u * NS + n) * 32u + sg] = s1; }
        if (Q > 2u) { const float s2 = simd_sum(dt2); if (lane == 0u) part[(3u * NS + n) * 32u + sg] = s2; }
        if (Q > 3u) { const float s3 = simd_sum(dt3); if (lane == 0u) part[(4u * NS + n) * 32u + sg] = s3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 lane `q * 8 + n` finishes softmax across NS sources.
    if (sg == 0u) {
        const uint q = lane / 8u;
        const uint n = lane % 8u;
        const bool ok = (q < Q) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0; s < nsg; ++s) sq += part[n * 32u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            for (uint s = 0; s < nsg; ++s) dt += part[jd * 32u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + src_eps);
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(logit - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0; q < Q; ++q) {
        for (uint j = 0; j < NE; ++j) out_mix[q][j] = 0.0f;
    }
    for (uint n = 0; n < NS; ++n) {
        const float c0 = red[n], c1 = red[8u + n], c2 = red[16u + n], c3 = red[24u + n];
        for (uint j = 0; j < NE; ++j) {
            const uint c = tid + j * 256u;
            const float x = load_src(n, c);
            if (Q > 0u) out_mix[0][j] = fma(c0, x, out_mix[0][j]);
            if (Q > 1u) out_mix[1][j] = fma(c1, x, out_mix[1][j]);
            if (Q > 2u) out_mix[2][j] = fma(c2, x, out_mix[2][j]);
            if (Q > 3u) out_mix[3][j] = fma(c3, x, out_mix[3][j]);
        }
    }
}

// Compute 1 row of `in_proj` (8600 / 8664 or split) reading `x_tg` from TG SRAM.
// `quant`: 0=None(BF16), 3=P12_Lossless, 4=FP8_PerRow, 1/6=NVFP4
inline float compute_dot_tg(
    uint quant,
    device const uchar* w_data,
    device const uchar* w_scales,
    float global_gs,
    uint nrows_total,
    uint row,
    threadgroup const ushort* x_tg_row,
    uint K,
    uint sg, uint lane,
    threadgroup float* part,
    uint part_off) {
    const uint k8 = K / 8u;
    const uint lanes = 256u; // 8 simdgroups
    float acc = 0.0f;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const uint4 wv = wr[i];
            const uint4 xv = load_uint4_tg(x_tg_row, i);
            acc += dot8_u4(wv, xv);
        }
    } else if (quant == 3u) {
        const P12Row pr = p12_row(w_data, (device const uint*)w_scales, nrows_total, row, k8);
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const uint4 wv = p12_load(pr, i);
            const uint4 xv = load_uint4_tg(x_tg_row, i);
            acc += dot8_u4(wv, xv);
        }
    } else if (quant == 4u) {
        device const uint2* wr = (device const uint2*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const uint2 wv = wr[i];
            const uint4 xv = load_uint4_tg(x_tg_row, i);
            acc += fp8_dot8(wv, xv);
        }
    } else {
        // NVFP4 (quant 1 or 6): 4 bytes (8 nibbles) per chunk, 1 E4M3 scale per 16 elems (k8/2)
        const uint k16 = K / 16u;
        device const uint* wr = (device const uint*)w_data + ulong(row) * k8;
        device const uchar* sr = w_scales + ulong(row) * k16;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const uint wv = wr[i];
            const float sc = nv_e4m3_scale(uint(sr[i >> 1]));
            const uint4 xv = load_uint4_tg(x_tg_row, i);
            acc += nv_dot8(wv, sc, xv);
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[part_off + sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = part[part_off];
    for (uint q = 1u; q < 8u; ++q) total += part[part_off + q];
    if (quant == 4u) {
        const float rscale = ((device const float*)w_scales)[row] * 256.0f;
        total *= rscale;
    } else if (quant == 1u || quant == 6u) {
        total *= global_gs;
    }
    return total;
}

// Same GEMV reading activation row from device memory (for Stage B / standalone R=1..16).
inline float compute_dot_dev(
    uint quant,
    device const uchar* w_data,
    device const uchar* w_scales,
    float global_gs,
    uint nrows_total,
    uint row,
    device const uint4* x_dev_row,
    uint K,
    uint sg, uint lane,
    threadgroup float* part,
    uint part_off) {
    const uint k8 = K / 8u;
    const uint lanes = 256u;
    float acc = 0.0f;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += dot8_u4(wr[i], x_dev_row[i]);
        }
    } else if (quant == 3u) {
        const P12Row pr = p12_row(w_data, (device const uint*)w_scales, nrows_total, row, k8);
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += dot8_u4(p12_load(pr, i), x_dev_row[i]);
        }
    } else if (quant == 4u) {
        device const uint2* wr = (device const uint2*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += fp8_dot8(wr[i], x_dev_row[i]);
        }
    } else {
        const uint k16 = K / 16u;
        device const uint* wr = (device const uint*)w_data + ulong(row) * k8;
        device const uchar* sr = w_scales + ulong(row) * k16;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const float sc = nv_e4m3_scale(uint(sr[i >> 1]));
            acc += nv_dot8(wr[i], sc, x_dev_row[i]);
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[part_off + sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = part[part_off];
    for (uint q = 1u; q < 8u; ++q) total += part[part_off + q];
    if (quant == 4u) {
        total *= ((device const float*)w_scales)[row] * 256.0f;
    } else if (quant == 1u || quant == 6u) {
        total *= global_gs;
    }
    return total;
}

// ---- Simdgroup-owned GEMV rows (no threadgroup barriers) ----
inline uint4 ldx8(threadgroup const ushort* row, uint i) { return load_uint4_tg(row, i); }
inline uint4 ldx8(device const ushort* row, uint i) { return ((device const uint4*)row)[i]; }

// One simdgroup computes one weight row against up to 4 activation rows: lane l accumulates the
// 8-element chunks i = l, l + 32, ... in order, then simd_sum. The weight chunk is loaded ONCE and
// reused for all rows; each row's arithmetic is independent of `nr` (rows-exact for any R).
template <typename XP>
inline void sg_dot_rows(uint quant,
                        device const uchar* w_data,
                        device const uchar* w_scales,
                        float global_gs,
                        uint nrows_total,
                        uint row,
                        XP x0, uint x_stride, uint nr,
                        uint K, uint lane,
                        thread float* out) {
    const uint k8 = K / 8u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const XP x1 = x0 + x_stride;
    const XP x2 = x1 + x_stride;
    const XP x3 = x2 + x_stride;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)w_data + ulong(row) * k8;
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 wv = wr[i];
            a0 += dot8_u4(wv, ldx8(x0, i));
            if (nr > 1u) a1 += dot8_u4(wv, ldx8(x1, i));
            if (nr > 2u) a2 += dot8_u4(wv, ldx8(x2, i));
            if (nr > 3u) a3 += dot8_u4(wv, ldx8(x3, i));
        }
    } else if (quant == 3u) {
        const P12Row pr = p12_row(w_data, (device const uint*)w_scales, nrows_total, row, k8);
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 wv = p12_load(pr, i);
            a0 += dot8_u4(wv, ldx8(x0, i));
            if (nr > 1u) a1 += dot8_u4(wv, ldx8(x1, i));
            if (nr > 2u) a2 += dot8_u4(wv, ldx8(x2, i));
            if (nr > 3u) a3 += dot8_u4(wv, ldx8(x3, i));
        }
    } else if (quant == 4u) {
        device const uint2* wr = (device const uint2*)w_data + ulong(row) * k8;
        for (uint i = lane; i < k8; i += 32u) {
            const uint2 wv = wr[i];
            a0 += fp8_dot8(wv, ldx8(x0, i));
            if (nr > 1u) a1 += fp8_dot8(wv, ldx8(x1, i));
            if (nr > 2u) a2 += fp8_dot8(wv, ldx8(x2, i));
            if (nr > 3u) a3 += fp8_dot8(wv, ldx8(x3, i));
        }
    } else {
        const uint k16 = K / 16u;
        device const uint* wr = (device const uint*)w_data + ulong(row) * k8;
        device const uchar* sr = w_scales + ulong(row) * k16;
        for (uint i = lane; i < k8; i += 32u) {
            const uint wv = wr[i];
            const float sc = nv_e4m3_scale(uint(sr[i >> 1]));
            a0 += nv_dot8(wv, sc, ldx8(x0, i));
            if (nr > 1u) a1 += nv_dot8(wv, sc, ldx8(x1, i));
            if (nr > 2u) a2 += nv_dot8(wv, sc, ldx8(x2, i));
            if (nr > 3u) a3 += nv_dot8(wv, sc, ldx8(x3, i));
        }
    }
    float mul = 1.0f;
    if (quant == 4u) {
        mul = ((device const float*)w_scales)[row] * 256.0f;
    } else if (quant == 1u || quant == 6u) {
        mul = global_gs;
    }
    const bool scaled = (quant == 4u || quant == 1u || quant == 6u);
    out[0] = simd_sum(a0);
    out[1] = simd_sum(a1);
    out[2] = simd_sum(a2);
    out[3] = simd_sum(a3);
    if (scaled) {
        for (uint r = 0u; r < 4u; ++r) out[r] *= mul;
    }
}

// ---- 500+ GB/s Barrier-Free 128-Thread (4 SGs, P=2 rows/SG = 8 rows/TG) Dense GEMV Cores ----
// Ported 1:1 from `shaders/dense_proj.metal` -> 0 TG SRAM (32/32 SGs/core = 100% occupancy)
// and 0-bit identical FP32 accumulation order across R=1..16 AND vs `dense_proj.metal`!
template <int MB, bool IS_P12, int P = 2>
inline void dense_rows32_bf16_p12(device const uchar*  w_bytes,
                                  device const uint*   p12_aux,
                                  uint total_nrows,
                                  uint wrow_base,
                                  uint seg_row0,
                                  uint seg_nrows,
                                  device const ushort* X,
                                  uint K,
                                  uint m_valid,
                                  uint lane,
                                  thread float* out_totals) {
    const uint k8 = K / 8u;
    const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool w_a16 = ((ulong(w_bytes) & 15ul) == 0ul) && ((K & 7u) == 0u);

    P12Row pr[P];
    device const ushort* wr_bf16[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        if constexpr (IS_P12) pr[q] = p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
        else                  wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(gr) * K;
    }

    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 4u;
        constexpr uint BLOCK = 32u * U;
        const uint nblk      = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) xv[u] = bf_load8(X + (c + 32u * u) * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint4 wv = IS_P12 ? p12_load(pr[q], c + 32u * u)
                                            : bf_load8(wr_bf16[q] + (c + 32u * u) * 8u, w_a16);
                    acc[q][0] += dot8_u4(wv, xv[u]);
                }
            }
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
            const uint4 xv = bf_load8(X + c * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load(pr[q], c)
                                        : bf_load8(wr_bf16[q] + c * 8u, w_a16);
                acc[q][0] += dot8_u4(wv, xv);
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            float4 w0[P], w1[P];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load(pr[q], c) : bf_load8(wr_bf16[q] + c * 8u, w_a16);
                w0[q] = float4(ip_lo(wv.x), ip_hi(wv.x), ip_lo(wv.y), ip_hi(wv.y));
                w1[q] = float4(ip_lo(wv.z), ip_hi(wv.z), ip_lo(wv.w), ip_hi(wv.w));
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = bf_load8(X + ulong(m) * K + c * 8u, x_a16);
                    const float4 x0 = float4(ip_lo(xv.x), ip_hi(xv.x), ip_lo(xv.y), ip_hi(xv.y));
                    const float4 x1 = float4(ip_lo(xv.z), ip_hi(xv.z), ip_lo(xv.w), ip_hi(xv.w));
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) acc[q][m] += dot8_f4(w0[q], w1[q], x0, x1);
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) out_totals[q * MB + m] = simd_sum(acc[q][m]);
        }
    }
}

template <int MB, int P = 2>
inline void dense_rows32_fp8(device const uchar*  w_fp8,
                             device const float*  row_scales,
                             uint wrow_base,
                             uint seg_row0,
                             uint seg_nrows,
                             device const ushort* X,
                             uint K,
                             uint m_valid,
                             uint lane,
                             thread float* out_totals) {
    const uint k8 = K / 8u;
    const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0ul);
    const bool w_a8  = ((ulong(w_fp8) & 7ul) == 0ul) && ((K & 7u) == 0ul);

    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        wr[q]    = w_fp8 + ulong(gr) * K;
        sc[q]    = row_scales[gr] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 3u;
        constexpr uint BLOCK = 32u * U; // 96 -> 288 = 3*96, 576 = 6*96 (0 tail iters!)
        const uint nblk      = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) xv[u] = bf_load8(X + (c + 32u * u) * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    device const uchar* wp = wr[q] + (c + 32u * u) * 8u;
                    const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                    acc[q][0] += fp8_dot8_fast(wv, xv[u], nan_m[q]);
                }
            }
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
            const uint4 xv = bf_load8(X + c * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + c * 8u;
                const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                acc[q][0] += fp8_dot8_fast(wv, xv, nan_m[q]);
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            float2 a0[P], b0[P], a1[P], b1[P];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + c * 8u;
                const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nan_m[q] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                a0[q] = fp8_x2(wv.x);
                b0[q] = fp8_x2(wv.x >> 8);
                a1[q] = fp8_x2(wv.y);
                b1[q] = fp8_x2(wv.y >> 8);
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = bf_load8(X + ulong(m) * K + c * 8u, x_a16);
                    const float x0 = ip_lo(xv.x), x1 = ip_hi(xv.x), x2 = ip_lo(xv.y), x3 = ip_hi(xv.y);
                    const float x4 = ip_lo(xv.z), x5 = ip_hi(xv.z), x6 = ip_lo(xv.w), x7 = ip_hi(xv.w);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        float d = a0[q].x * x0;
                        d = fma(b0[q].x, x1, d);
                        d = fma(a0[q].y, x2, d);
                        d = fma(b0[q].y, x3, d);
                        d = fma(a1[q].x, x4, d);
                        d = fma(b1[q].x, x5, d);
                        d = fma(a1[q].y, x6, d);
                        d = fma(b1[q].y, x7, d);
                        acc[q][m] += d;
                    }
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint any_nan = simd_max(nan_m[q] & 0x80808080u);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = simd_sum(acc[q][m]);
                out_totals[q * MB + m] = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * sc[q]);
            }
        }
    }
}

template <int MB, bool HOIST_H4 = false>
inline void dense_rows_nvfp4(device const uchar*  w_nv,
                             device const uchar*  s_e4m3,
                             float gs,
                             uint wrow_base,
                             uint seg_row0,
                             uint seg_nrows,
                             device const ushort* X,
                             device ushort*       Y,
                             uint K,
                             uint m0,
                             uint m_valid,
                             uint lane,
                             device const float*  row_amax = nullptr,
                             float outer_denom = 2688.0f) {
    constexpr uint LG = 8u;
    const uint li = lane % LG;
    if (seg_row0 >= seg_nrows) return;

    const uint gr = wrow_base + seg_row0;
    device const uchar* wr = w_nv   + ulong(gr) * (K / 2u);
    device const uchar* br = s_e4m3 + ulong(gr) * (K / 16u);
    const bool x_a16  = ((ulong(X)  & 15ul) == 0ul) && ((K & 7u)  == 0u);
    const bool w_a16  = ((ulong(wr) & 15ul) == 0ul) && ((K & 31u) == 0u);
    const bool s_even = ((ulong(br) & 1ul)  == 0ul) && ((K & 31u) == 0u);

    float acc[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    const uint nc32 = K / 32u;
    if constexpr (MB == 1) {
        for (uint c = li; c < nc32; c += LG) {
            device const uchar* wp = wr + ulong(c) * 16ul;
            const uint4 w4 = w_a16
                ? *(device const uint4*)wp
                : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
            const ushort s16 = s_even
                ? *(device const ushort*)(br + 2u * c)
                : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
            device const ushort* xm = X + c * 32u;
            const uint4 x0 = bf_load8(xm +  0u, x_a16);
            const uint4 x1 = bf_load8(xm +  8u, x_a16);
            const uint4 x2 = bf_load8(xm + 16u, x_a16);
            const uint4 x3 = bf_load8(xm + 24u, x_a16);
            acc[0] = nv_dense_dot16_u2(w4.xy, nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc[0]);
            acc[0] = nv_dense_dot16_u2(w4.zw, nv_e4m3_scale(s16 >> 8),    x2, x3, acc[0]);
        }
    } else if constexpr (HOIST_H4) {
        for (uint c = li; c < nc32; c += LG) {
            device const uchar* wp = wr + ulong(c) * 16ul;
            const uint4 w4 = w_a16
                ? *(device const uint4*)wp
                : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
            const ushort s16 = s_even
                ? *(device const ushort*)(br + 2u * c)
                : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
            const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
            const float sb1 = nv_e4m3_scale(s16 >> 8);
            float4 w0, w1, w2, w3;
            nv_dense_unpack8_f4(w4.x, w0, w1);
            nv_dense_unpack8_f4(w4.y, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    device const ushort* xm = X + ulong(m) * K + c * 32u;
                    const uint4 x0 = bf_load8(xm + 0u, x_a16);
                    const uint4 x1 = bf_load8(xm + 8u, x_a16);
                    acc[m] = nv_dense_dot16_ff4(w0, w1, w2, w3, sb0,
                                                float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                }
            }
            nv_dense_unpack8_f4(w4.z, w0, w1);
            nv_dense_unpack8_f4(w4.w, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    device const ushort* xm = X + ulong(m) * K + c * 32u + 16u;
                    const uint4 x2 = bf_load8(xm + 0u, x_a16);
                    const uint4 x3 = bf_load8(xm + 8u, x_a16);
                    acc[m] = nv_dense_dot16_ff4(w0, w1, w2, w3, sb1,
                                                float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                }
            }
        }
    } else {
        for (uint c = li; c < nc32; c += LG) {
            device const uchar* wp = wr + ulong(c) * 16ul;
            const uint4 w4 = w_a16
                ? *(device const uint4*)wp
                : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
            const ushort s16 = s_even
                ? *(device const ushort*)(br + 2u * c)
                : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
            const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
            const float sb1 = nv_e4m3_scale(s16 >> 8);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    device const ushort* xm = X + ulong(m) * K + c * 32u;
                    const uint4 x0 = bf_load8(xm +  0u, x_a16);
                    const uint4 x1 = bf_load8(xm +  8u, x_a16);
                    const uint4 x2 = bf_load8(xm + 16u, x_a16);
                    const uint4 x3 = bf_load8(xm + 24u, x_a16);
                    acc[m] = nv_dense_dot16_u2(w4.xy, sb0, x0, x1, acc[m]);
                    acc[m] = nv_dense_dot16_u2(w4.zw, sb1, x2, x3, acc[m]);
                }
            }
        }
    }

    const float r_gs = (row_amax != nullptr)
        ? nv_global_scale(row_amax[gr], outer_denom)
        : gs;
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            float s = acc[m];
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (li == 0u) Y[ulong(m0 + uint(m)) * seg_nrows + seg_row0] = f2bf(s * r_gs);
        }
    }
}

// Exact U=4/U=3 unrolled TG-SRAM single-row dot (0-bit twin of dense_rows32 for R=1 LoopPrepDown!)
inline float tg_row32_ctrl_down_m1(uint quant,
                                   device const uchar* w_data,
                                   device const uchar* w_scales,
                                   uint nrows_total,
                                   uint row,
                                   threadgroup const ushort* x_tg,
                                   uint K,
                                   uint lane) {
    const uint k8 = K / 8u;
    float acc = 0.0f;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)w_data + ulong(row) * k8;
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += dot8_u4(wr[c + 32u * u], load_uint4_tg(x_tg, c + 32u * u));
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += dot8_u4(wr[c], load_uint4_tg(x_tg, c));
        return simd_sum(acc);
    } else if (quant == 3u) {
        const P12Row pr = p12_row(w_data, (device const uint*)w_scales, nrows_total, row, k8);
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += dot8_u4(p12_load(pr, c + 32u * u), load_uint4_tg(x_tg, c + 32u * u));
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += dot8_u4(p12_load(pr, c), load_uint4_tg(x_tg, c));
        return simd_sum(acc);
    } else {
        device const uint2* wr = (device const uint2*)w_data + ulong(row) * k8;
        uint nan_m = 0u;
        constexpr uint U = 3u, BLOCK = 32u * U; // 576 = 6 * 96 -> 0 tail iters!
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += fp8_dot8_fast(wr[c + 32u * u], load_uint4_tg(x_tg, c + 32u * u), nan_m);
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += fp8_dot8_fast(wr[c], load_uint4_tg(x_tg, c), nan_m);
        const uint any_nan = simd_max(nan_m & 0x80808080u);
        const float s = simd_sum(acc);
        return (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * (((device const float*)w_scales)[row] * 256.0f));
    }
}

} // namespace ab_util

// ============================================================================
// 1. Standalone AttnResMix (for G0 testing & prefill Stage A)
// Grid: (T, 1, 1), 256 threads/TG
// ============================================================================
kernel void ink_attnres_mix(device const ushort* blocks   [[buffer(0)]],
                            device const ushort* last     [[buffer(1)]],
                            device const ushort* addend   [[buffer(2)]],
                            device const float*  queries  [[buffer(3)]],
                            device const ushort* norm_w   [[buffer(4)]],
                            device ushort*       out_bf16 [[buffer(5)]],
                            device float*        out_f32  [[buffer(6)]],
                            device ushort*       out_tap  [[buffer(7)]],
                            constant ab_util::AttnResParams& p [[buffer(8)]],
                            uint t    [[threadgroup_position_in_grid]],
                            uint tid  [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint nsg  [[simdgroups_per_threadgroup]]) {
    if (t >= p.T) return;
    threadgroup float part[32 * 32];
    threadgroup float red[32];
    constexpr int NE = 9; // handles D up to 2304 cleanly; loop if larger? D is <= 2304 on Inkling

    if ((p.flags & 8u) != 0u) {
        // Layer 0 skip AttnRes: norm partial (`last`) directly
        float ss = 0.0f;
        float xv[NE];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float v = (c < p.D) ? ab_util::bf2f(last[ulong(t) * p.D + c]) : 0.0f;
            xv[j] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0; s < nsg; ++s) tot += part[s];
        const float inv = precise::rsqrt(tot / float(p.D) + p.eps);
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < p.D) {
                const float nv = xv[j] * inv * ab_util::bf2f(norm_w[c]);
                out_bf16[ulong(t) * p.D + c] = ab_util::f2bf(nv);
                if ((p.flags & 16u) != 0u) out_tap[ulong(t) * p.D + c] = last[ulong(t) * p.D + c];
            }
        }
        return;
    }

    if ((p.flags & 16u) != 0u) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < p.D) out_tap[ulong(t) * p.D + c] = last[ulong(t) * p.D + c];
        }
    }

    float mix[4][NE];
    ab_util::attnres_row_compute<NE>(blocks, last, addend, queries, p.T, t, p.D, p.N_blocks, p.Q, p.flags, p.src_eps,
                                     part, red, tid, lane, sg, nsg, mix);

    const bool has_norm = (p.flags & 2u) != 0u;
    if (has_norm) {
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint q = 0; q < p.Q; ++q) {
            for (int j = 0; j < NE; ++j) ss[q] = fma(mix[q][j], mix[q][j], ss[q]);
        }
        ab_util::tg_reduce(ss, part, red, tid, lane, sg, nsg);
        for (uint q = 0; q < p.Q; ++q) {
            const float inv = precise::rsqrt(red[q] / float(p.D) + p.eps);
            const uint nw_q = ((p.flags & 256u) != 0u) ? 0u : q;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < p.D) {
                    const ushort outv = ab_util::f2bf(mix[q][j] * inv * ab_util::bf2f(norm_w[ulong(nw_q) * p.D + c]));
                    out_bf16[(ulong(q) * p.T + t) * p.D + c] = outv;
                }
            }
        }
    } else {
        for (uint q = 0; q < p.Q; ++q) {
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < p.D) {
                    out_f32[(ulong(q) * p.T + t) * p.D + c] = mix[q][j];
                }
            }
        }
    }
}

// Single-launch non-looped VisitPrep + multi-stream RMSNorm (handles is_layer0, S=1, AND S=3 + out_tap across R=1..16!)
// Grid: (T, 1, 1), 256 threads/TG
kernel void ink_visit_prep_norm(device const ushort* blocks   [[buffer(0)]],
                                device const ushort* partial  [[buffer(1)]],
                                device const float*  attn_q   [[buffer(2)]],
                                device const ushort* norm_w0  [[buffer(3)]],
                                device const ushort* norm_w1  [[buffer(4)]],
                                device const ushort* norm_w2  [[buffer(5)]],
                                device ushort*       out_xq   [[buffer(6)]],
                                device ushort*       out_xk   [[buffer(7)]],
                                device ushort*       out_xv   [[buffer(8)]],
                                device ushort*       out_tap  [[buffer(9)]],
                                constant ab_util::AttnResParams& p [[buffer(10)]],
                                uint t    [[threadgroup_position_in_grid]],
                                uint tid  [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint nsg  [[simdgroups_per_threadgroup]]) {
    if (t >= p.T) return;
    threadgroup float part[32 * 32];
    threadgroup float red[32];
    constexpr int NE = 9;
    const uint D = p.D;

    if ((p.flags & 8u) != 0u) {
        float ss = 0.0f;
        float xv[NE];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float v = (c < D) ? ab_util::bf2f(partial[ulong(t) * D + c]) : 0.0f;
            xv[j] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint s = 0u; s < nsg; ++s) tot += part[s];
        const float inv = precise::rsqrt(tot / float(D) + p.eps);
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) {
                out_xq[ulong(t) * D + c] = ab_util::f2bf(xv[j] * inv * ab_util::bf2f(norm_w0[c]));
                if ((p.flags & 16u) != 0u) out_tap[ulong(t) * D + c] = partial[ulong(t) * D + c];
            }
        }
        return;
    }

    if ((p.flags & 16u) != 0u) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) out_tap[ulong(t) * D + c] = partial[ulong(t) * D + c];
        }
    }

    float mix[4][NE];
    ab_util::attnres_row_compute<NE>(blocks, partial, partial, attn_q, p.T, t, D, p.N_blocks, p.Q, 0u, p.src_eps,
                                     part, red, tid, lane, sg, nsg, mix);

    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint q = 0u; q < p.Q; ++q) {
        for (int j = 0; j < NE; ++j) ss[q] = fma(mix[q][j], mix[q][j], ss[q]);
    }
    ab_util::tg_reduce(ss, part, red, tid, lane, sg, nsg);
    for (uint q = 0u; q < p.Q; ++q) {
        const float inv = precise::rsqrt(red[q] / float(D) + p.eps);
        device const ushort* nw = (q == 0u) ? norm_w0 : ((q == 1u) ? norm_w1 : norm_w2);
        device ushort* ox       = (q == 0u) ? out_xq  : ((q == 1u) ? out_xk  : out_xv);
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) ox[ulong(t) * D + c] = ab_util::f2bf(mix[q][j] * inv * ab_util::bf2f(nw[c]));
        }
    }
}

// ============================================================================
// 2. Pass-Level 48-Query Message Precompute (`LoopMsgPreDispatch`)
// Grid: (12, ceil(T / 8), 1), 256 threads/TG
// ============================================================================
kernel void ink_loop_msg_pre(device const ushort* bank0      [[buffer(0)]],
                             device const ushort* bank1      [[buffer(1)]],
                             device const float*  loop_msg_q [[buffer(2)]],
                             device float*        out_msgs   [[buffer(3)]],
                             constant ab_util::AttnResParams& p [[buffer(4)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint  lane [[thread_index_in_simdgroup]],
                             uint  sg   [[simdgroup_index_in_threadgroup]],
                             uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x;
    const uint core_idx = tg.x; // 0..11 (4 queries per core layer)
    const uint t_base = tg.y * 8u;
    if (core_idx >= 12u || t_base >= p.T) return;

    constexpr int NE = 9;
    const uint D = p.D;
    // Load the 4 queries for this core layer into registers ONCE across up to 8 tokens!
    float qv[4][NE];
    for (uint m = 0; m < 4u; ++m) {
        const uint q_idx = core_idx * 4u + m;
        device const float* qr = loop_msg_q + ulong(q_idx) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            qv[m][j] = (c < D) ? qr[c] : 0.0f;
        }
    }

    threadgroup float part[10 * 32];
    threadgroup float red[32];

    const uint t_end = min(t_base + 8u, p.T);
    for (uint t = t_base; t < t_end; ++t) {
        float x0[NE], x1[NE];
        float rvals[10]; // 2 source norms + 4*2 query dots
        for (int i = 0; i < 10; ++i) rvals[i] = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const bool on = c < D;
            x0[j] = on ? ab_util::bf2f(bank0[ulong(t) * D + c]) : 0.0f;
            x1[j] = on ? ab_util::bf2f(bank1[ulong(t) * D + c]) : 0.0f;
            rvals[0] = fma(x0[j], x0[j], rvals[0]);
            rvals[1] = fma(x1[j], x1[j], rvals[1]);
            for (uint m = 0; m < 4u; ++m) {
                rvals[2u + m * 2u]      = fma(qv[m][j], x0[j], rvals[2u + m * 2u]);
                rvals[2u + m * 2u + 1u] = fma(qv[m][j], x1[j], rvals[2u + m * 2u + 1u]);
            }
        }
        for (int i = 0; i < 10; ++i) {
            const float s = simd_sum(rvals[i]);
            if (lane == 0u) part[i * 32 + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint n = lane & 1u;
            const bool ok = (lane < 8u);
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint s = 0; s < nsg; ++s) {
                    sq += part[n * 32 + s];
                    dt += part[(2u + lane) * 32 + s];
                }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float l = ok ? (dt * wn) : -INFINITY;
            const float l_peer = simd_shuffle_xor(l, ushort(1));
            const float mx = max(l, l_peer);
            const float ex = ok ? precise::exp(l - mx) : 0.0f;
            const float se = ex + simd_shuffle_xor(ex, ushort(1));
            if (ok) red[lane] = precise::divide(ex, se) * wn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = 0; m < 4u; ++m) {
            const float c0 = red[m * 2u];
            const float c1 = red[m * 2u + 1u];
            const uint q_idx = core_idx * 4u + m;
            device float* dst = out_msgs + (ulong(q_idx) * p.T + t) * D;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) dst[c] = fma(c0, x0[j], c1 * x1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Vectorized 192-thread (6-warp, 3 x float4 = 12 elems/thr, 0 tail, 0 register spill) LoopMsgPre.
// Grid: (12, ceil(T / 8), 1), 192 threads/TG. Rows-exact across all T!
kernel void ink_loop_msg_pre_vec(device const ushort* bank0      [[buffer(0)]],
                                 device const ushort* bank1      [[buffer(1)]],
                                 device const float*  loop_msg_q [[buffer(2)]],
                                 device float*        out_msgs   [[buffer(3)]],
                                 constant ab_util::AttnResParams& p [[buffer(4)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint core_idx = tg.x;
    const uint t_base = tg.y * 8u;
    if (core_idx >= 12u || t_base >= p.T) return;

    const uint D = p.D;
    const uint D4 = D >> 2u; // 576 = 3 * 192
    threadgroup float part[10 * 8];
    threadgroup float red[8];

    device const float4* qr0 = (device const float4*)(loop_msg_q + ulong(core_idx * 4u + 0u) * D);
    device const float4* qr1 = (device const float4*)(loop_msg_q + ulong(core_idx * 4u + 1u) * D);
    device const float4* qr2 = (device const float4*)(loop_msg_q + ulong(core_idx * 4u + 2u) * D);
    device const float4* qr3 = (device const float4*)(loop_msg_q + ulong(core_idx * 4u + 3u) * D);

    const uint t_end = min(t_base + 8u, p.T);
    for (uint t = t_base; t < t_end; ++t) {
        device const ushort* b0_r = bank0 + ulong(t) * D;
        device const ushort* b1_r = bank1 + ulong(t) * D;
        float4 x0[3], x1[3];
        float ss0 = 0.0f, ss1 = 0.0f;
        float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
        float d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            const bool on = c4 < D4;
            const float4 v0 = on ? ab_util::ld_bf4(b0_r + c4 * 4u) : float4(0.0f);
            const float4 v1 = on ? ab_util::ld_bf4(b1_r + c4 * 4u) : float4(0.0f);
            x0[j] = v0;
            x1[j] = v1;
            ss0 += dot(v0, v0);
            ss1 += dot(v1, v1);
            if (on) {
                const float4 q0 = qr0[c4]; d00 += dot(q0, v0); d01 += dot(q0, v1);
                const float4 q1 = qr1[c4]; d10 += dot(q1, v0); d11 += dot(q1, v1);
                const float4 q2 = qr2[c4]; d20 += dot(q2, v0); d21 += dot(q2, v1);
                const float4 q3 = qr3[c4]; d30 += dot(q3, v0); d31 += dot(q3, v1);
            }
        }
        const float rvals[10] = { ss0, ss1, d00, d01, d10, d11, d20, d21, d30, d31 };
        #pragma unroll
        for (uint i = 0u; i < 10u; ++i) {
            const float s = simd_sum(rvals[i]);
            if (lane == 0u) part[i * 8u + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint n = lane & 1u;
            const bool ok = (lane < 8u);
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint s = 0u; s < nsg; ++s) {
                    sq += part[n * 8u + s];
                    dt += part[(2u + lane) * 8u + s];
                }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float l = ok ? (dt * wn) : -INFINITY;
            const float l_peer = simd_shuffle_xor(l, ushort(1));
            const float mx = max(l, l_peer);
            const float ex = ok ? precise::exp(l - mx) : 0.0f;
            const float se = ex + simd_shuffle_xor(ex, ushort(1));
            if (ok) red[lane] = precise::divide(ex, se) * wn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            const float4 c0 = float4(red[m * 2u]);
            const float4 c1 = float4(red[m * 2u + 1u]);
            const uint q_idx = core_idx * 4u + m;
            device float4* dst4 = (device float4*)(out_msgs + (ulong(q_idx) * p.T + t) * D);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) dst4[c4] = fma(c0, x0[j], c1 * x1[j]);
            }
        }
        if (t + 1u < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// v0.8.0 LoopMsgPre Fast: reads `bank0` & `bank1` ONCE across `cores_per_tg = 12 / gx` core layers
// (eliminates up to 12x redundant bank0/bank1 reads = -207 MB @ 2K & reduces strided write streams!).
// Grid: (gx, ceil(T / rows_tg), 1), 192 threads/TG (`p.G = gx` in {1,2,3,4,6,12}, `p.S = rows_tg`).
kernel void ink_loop_msg_pre_fast(device const ushort* bank0      [[buffer(0)]],
                                  device const ushort* bank1      [[buffer(1)]],
                                  device const float*  loop_msg_q [[buffer(2)]],
                                  device float*        out_msgs   [[buffer(3)]],
                                  constant ab_util::AttnResParams& p [[buffer(4)]],
                                  uint2 tg   [[threadgroup_position_in_grid]],
                                  uint  tid  [[thread_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint gx = (p.G > 0u) ? p.G : 1u;
    const uint rows_tg = (p.S > 0u) ? p.S : 1u;
    const uint cores_per_tg = 12u / gx;
    const uint core0 = tg.x * cores_per_tg;
    const uint t_base = tg.y * rows_tg;
    if (tg.x >= gx || t_base >= p.T) return;

    const uint D = p.D;
    const uint D4 = D >> 2u; // 576 = 3 * 192
    threadgroup float part[18 * 8];
    threadgroup float red[16];
    threadgroup float wn_tg[2];

    const uint t_end = min(t_base + rows_tg, p.T);
    for (uint t = t_base; t < t_end; ++t) {
        device const ushort* b0_r = bank0 + ulong(t) * D;
        device const ushort* b1_r = bank1 + ulong(t) * D;
        float4 x0[3], x1[3];
        float ss0 = 0.0f, ss1 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            const bool on = c4 < D4;
            const float4 v0 = on ? ab_util::ld_bf4(b0_r + c4 * 4u) : float4(0.0f);
            const float4 v1 = on ? ab_util::ld_bf4(b1_r + c4 * 4u) : float4(0.0f);
            x0[j] = v0;
            x1[j] = v1;
            ss0 += dot(v0, v0);
            ss1 += dot(v1, v1);
        }
        const float r_ss0 = simd_sum(ss0), r_ss1 = simd_sum(ss1);
        if (lane == 0u) {
            part[0u * 8u + sg] = r_ss0;
            part[1u * 8u + sg] = r_ss1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 2u) {
            float sq = 0.0f;
            for (uint s = 0u; s < nsg; ++s) sq += part[lane * 8u + s];
            wn_tg[lane] = precise::rsqrt(sq / float(D) + p.src_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float wn0 = wn_tg[0], wn1 = wn_tg[1];

        // Process 2 core layers (8 queries) at a time when possible -> 2x fewer barriers!
        const uint q_start = core0 * 4u;
        const uint q_end   = (core0 + cores_per_tg) * 4u;
        for (uint qb = q_start; qb < q_end; qb += 8u) {
            const uint nq = min(8u, q_end - qb);
            if (nq == 8u) {
                device const float4* qr0 = (device const float4*)(loop_msg_q + ulong(qb + 0u) * D);
                device const float4* qr1 = (device const float4*)(loop_msg_q + ulong(qb + 1u) * D);
                device const float4* qr2 = (device const float4*)(loop_msg_q + ulong(qb + 2u) * D);
                device const float4* qr3 = (device const float4*)(loop_msg_q + ulong(qb + 3u) * D);
                device const float4* qr4 = (device const float4*)(loop_msg_q + ulong(qb + 4u) * D);
                device const float4* qr5 = (device const float4*)(loop_msg_q + ulong(qb + 5u) * D);
                device const float4* qr6 = (device const float4*)(loop_msg_q + ulong(qb + 6u) * D);
                device const float4* qr7 = (device const float4*)(loop_msg_q + ulong(qb + 7u) * D);
                float dt[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        const float4 v0 = x0[j], v1 = x1[j];
                        float4 qv;
                        qv = qr0[c4]; dt[0]  += dot(qv, v0); dt[1]  += dot(qv, v1);
                        qv = qr1[c4]; dt[2]  += dot(qv, v0); dt[3]  += dot(qv, v1);
                        qv = qr2[c4]; dt[4]  += dot(qv, v0); dt[5]  += dot(qv, v1);
                        qv = qr3[c4]; dt[6]  += dot(qv, v0); dt[7]  += dot(qv, v1);
                        qv = qr4[c4]; dt[8]  += dot(qv, v0); dt[9]  += dot(qv, v1);
                        qv = qr5[c4]; dt[10] += dot(qv, v0); dt[11] += dot(qv, v1);
                        qv = qr6[c4]; dt[12] += dot(qv, v0); dt[13] += dot(qv, v1);
                        qv = qr7[c4]; dt[14] += dot(qv, v0); dt[15] += dot(qv, v1);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    const float s = simd_sum(dt[i]);
                    if (lane == 0u) part[i * 8u + sg] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u && lane < 16u) {
                    float dsum = 0.0f;
                    for (uint s = 0u; s < nsg; ++s) dsum += part[lane * 8u + s];
                    const float wn = ((lane & 1u) == 0u) ? wn0 : wn1;
                    const float l = dsum * wn;
                    const float l_peer = simd_shuffle_xor(l, ushort(1));
                    const float mx = max(l, l_peer);
                    const float ex = precise::exp(l - mx);
                    const float se = ex + simd_shuffle_xor(ex, ushort(1));
                    red[lane] = precise::divide(ex, se) * wn;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    const float4 c0 = float4(red[m * 2u]);
                    const float4 c1 = float4(red[m * 2u + 1u]);
                    device float4* dst4 = (device float4*)(out_msgs + (ulong(qb + m) * p.T + t) * D);
                    #pragma unroll
                    for (uint j = 0u; j < 3u; ++j) {
                        const uint c4 = tid + j * 192u;
                        if (c4 < D4) dst4[c4] = fma(c0, x0[j], c1 * x1[j]);
                    }
                }
            } else {
                device const float4* qr0 = (device const float4*)(loop_msg_q + ulong(qb + 0u) * D);
                device const float4* qr1 = (device const float4*)(loop_msg_q + ulong(qb + 1u) * D);
                device const float4* qr2 = (device const float4*)(loop_msg_q + ulong(qb + 2u) * D);
                device const float4* qr3 = (device const float4*)(loop_msg_q + ulong(qb + 3u) * D);
                float dt[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        const float4 v0 = x0[j], v1 = x1[j];
                        float4 qv;
                        qv = qr0[c4]; dt[0] += dot(qv, v0); dt[1] += dot(qv, v1);
                        qv = qr1[c4]; dt[2] += dot(qv, v0); dt[3] += dot(qv, v1);
                        qv = qr2[c4]; dt[4] += dot(qv, v0); dt[5] += dot(qv, v1);
                        qv = qr3[c4]; dt[6] += dot(qv, v0); dt[7] += dot(qv, v1);
                    }
                }
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const float s = simd_sum(dt[i]);
                    if (lane == 0u) part[i * 8u + sg] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u && lane < 8u) {
                    float dsum = 0.0f;
                    for (uint s = 0u; s < nsg; ++s) dsum += part[lane * 8u + s];
                    const float wn = ((lane & 1u) == 0u) ? wn0 : wn1;
                    const float l = dsum * wn;
                    const float l_peer = simd_shuffle_xor(l, ushort(1));
                    const float mx = max(l, l_peer);
                    const float ex = precise::exp(l - mx);
                    const float se = ex + simd_shuffle_xor(ex, ushort(1));
                    red[lane] = precise::divide(ex, se) * wn;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    const float4 c0 = float4(red[m * 2u]);
                    const float4 c1 = float4(red[m * 2u + 1u]);
                    device float4* dst4 = (device float4*)(out_msgs + (ulong(qb + m) * p.T + t) * D);
                    #pragma unroll
                    for (uint j = 0u; j < 3u; ++j) {
                        const uint c4 = tid + j * 192u;
                        if (c4 < D4) dst4[c4] = fma(c0, x0[j], c1 * x1[j]);
                    }
                }
            }
            if (qb + 8u < q_end) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t + 1u < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. Standalone LoopBlend Stages (Pair -> Down -> Gate+Norm / NAX)
// ============================================================================
// Grid: (T, S, 1), 256 threads/TG
kernel void ink_loop_blend_pair(device const float* dest [[buffer(0)]],
                                device const float* msg  [[buffer(1)]],
                                device ushort*      pair [[buffer(2)]],
                                constant ab_util::AttnResParams& p [[buffer(3)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint tid = tid2.x;
    const uint t = tg.x, s = tg.y;
    if (t >= p.T || s >= p.S) return;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const uint t_global = p.row_offset + t;
    const uint d_rows = (p.n_rows_chunk >= p.row_offset + p.T) ? p.n_rows_chunk : p.T;
    device const float* dr = dest + (ulong(ds) * d_rows + t_global) * p.D;
    device const float* mr = msg  + (ulong(s) * p.n_rows_chunk + t_global) * p.D;
    device ushort* pr = pair + (ulong(s) * p.T + t) * (2u * p.D);

    threadgroup float part[2 * 32];
    threadgroup float red[2];
    float ss[2] = {0.0f, 0.0f};
    for (uint c = tid; c < p.D; c += 256u) {
        const float dv = dr[c];
        const float mv = mr[c];
        ss[0] = fma(dv, dv, ss[0]);
        ss[1] = fma(mv, mv, ss[1]);
    }
    ab_util::tg_reduce(ss, part, red, tid, lane, sg, nsg);
    const float wd = precise::rsqrt(red[0] / float(p.D) + p.src_eps);
    const float wm = precise::rsqrt(red[1] / float(p.D) + p.src_eps);
    for (uint c = tid; c < p.D; c += 256u) {
        pr[c]        = ab_util::f2bf(dr[c] * wd); // dest half FIRST!
        pr[p.D + c]  = ab_util::f2bf(mr[c] * wm); // msg half SECOND!
    }
}

// Compute h = bfloat(pair @ ctrl_down^T) for 1 stream (dispatched per stream or grid (G, T, 1)).
// Grid: (G, T, 1), 256 threads/TG
kernel void ink_loop_blend_down(device const ushort* pair     [[buffer(0)]],
                                device const uchar*  w_data   [[buffer(1)]],
                                device const uchar*  w_scales [[buffer(2)]],
                                device ushort*       h_out    [[buffer(3)]],
                                constant ab_util::AttnResParams& p [[buffer(4)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]],
                                uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint tid = tid2.x;
    const uint g = tg.x, t = tg.y;
    if (g >= p.G || t >= p.T) return;
    threadgroup float part[8];
    const uint K = 2u * p.D;
    device const uint4* xr = (device const uint4*)(pair + (ulong(p.stream_idx) * p.T + t) * K);
    const float total = ab_util::compute_dot_dev(p.q_down, w_data, w_scales, 1.0f, p.G, g, xr, K, sg, lane, part, 0u);
    if (tid == 0u) {
        h_out[(ulong(p.stream_idx) * p.T + t) * p.G + g] = ab_util::f2bf(total);
    }
}

// Standalone controller gain/forget + unfused FP32 blend + trailing RMSNorm for 1 stream.
// Grid: (T, 1, 1), 256 threads/TG
kernel void ink_loop_blend_gate_norm(device const float*  dest    [[buffer(0)]],
                                     device const float*  msg     [[buffer(1)]],
                                     device const ushort* h_in    [[buffer(2)]],
                                     device const uchar*  g_data  [[buffer(3)]],
                                     device const uchar*  g_sc    [[buffer(4)]],
                                     device const uchar*  f_data  [[buffer(5)]],
                                     device const uchar*  f_sc    [[buffer(6)]],
                                     device const ushort* norm_w  [[buffer(7)]],
                                     device ushort*       out_x   [[buffer(8)]],
                                     constant ab_util::AttnResParams& p [[buffer(9)]],
                                     uint t    [[threadgroup_position_in_grid]],
                                     uint tid  [[thread_position_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint nsg  [[simdgroups_per_threadgroup]]) {
    if (t >= p.T) return;
    constexpr int NE = 9;
    const uint D = p.D;
    const uint G = p.G; // 64
    const uint s = p.stream_idx;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const uint t_global = p.row_offset + t;

    threadgroup ushort h_tg[64];
    for (uint i = tid; i < G; i += 256u) {
        h_tg[i] = h_in[(ulong(s) * p.T + t) * G + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float yv[NE];
    float ss = 0.0f;
    const uint k8 = G / 8u;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        yv[j] = 0.0f;
        if (c < D) {
            float gn = 0.0f, fg = 0.0f;
            if (p.q_gain == 0u) {
                device const uint4* gw = (device const uint4*)g_data + ulong(c) * k8;
                for (uint i = 0; i < k8; ++i) gn += ab_util::dot8_u4(gw[i], ab_util::load_uint4_tg(h_tg, i));
            } else if (p.q_gain == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(g_data, (device const uint*)g_sc, D, c, k8);
                for (uint i = 0; i < k8; ++i) gn += ab_util::dot8_u4(ab_util::p12_load(pr, i), ab_util::load_uint4_tg(h_tg, i));
            } else {
                device const uint2* gw = (device const uint2*)g_data + ulong(c) * k8;
                for (uint i = 0; i < k8; ++i) gn += ab_util::fp8_dot8(gw[i], ab_util::load_uint4_tg(h_tg, i));
                gn *= ((device const float*)g_sc)[c] * 256.0f;
            }
            if (p.q_forget == 0u) {
                device const uint4* fw = (device const uint4*)f_data + ulong(c) * k8;
                for (uint i = 0; i < k8; ++i) fg += ab_util::dot8_u4(fw[i], ab_util::load_uint4_tg(h_tg, i));
            } else if (p.q_forget == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(f_data, (device const uint*)f_sc, D, c, k8);
                for (uint i = 0; i < k8; ++i) fg += ab_util::dot8_u4(ab_util::p12_load(pr, i), ab_util::load_uint4_tg(h_tg, i));
            } else {
                device const uint2* fw = (device const uint2*)f_data + ulong(c) * k8;
                for (uint i = 0; i < k8; ++i) fg += ab_util::fp8_dot8(fw[i], ab_util::load_uint4_tg(h_tg, i));
                fg *= ((device const float*)f_sc)[c] * 256.0f;
            }
            const float dv = dest[(ulong(ds) * p.T + t) * D + c];
            const float mv = msg[(ulong(s) * p.n_rows_chunk + t_global) * D + c];
            yv[j] = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            ss = fma(yv[j], yv[j], ss);
        }
    }
    threadgroup float part[8];
    const float ssum = simd_sum(ss);
    if (lane == 0u) part[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; ++q) tot += part[q];
    const float inv = precise::rsqrt(tot / float(D) + p.eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            out_x[ulong(t_global) * D + c] = ab_util::f2bf(yv[j] * inv * ab_util::bf2f(norm_w[c]));
        }
    }
}

// ============================================================================
// 3b. Parallel decode LoopBlend (R = 1..16, all S streams per launch, 0-bit R=1..16 parity!)
// ============================================================================
// h[s][r][g] = bf16(pair[s][r] . ctrl_down[s][g]) (K = 2D), 64 threads/TG (2 SGs, P=2 rows/SG = 4 rows/TG, 0 B SRAM).
// Grid: (G / 4 = 16, S, 1) -> 48 TGs across all 40 M5 Max cores on S=3!
kernel void ink_loop_down_par(device const ushort* pair  [[buffer(0)]],
                              device const uchar*  d0    [[buffer(1)]],
                              device const uchar*  s0    [[buffer(2)]],
                              device const uchar*  d1    [[buffer(3)]],
                              device const uchar*  s1    [[buffer(4)]],
                              device const uchar*  d2    [[buffer(5)]],
                              device const uchar*  s2    [[buffer(6)]],
                              device ushort*       h_out [[buffer(7)]],
                              constant ab_util::AttnResParams& p [[buffer(8)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  lane [[thread_index_in_simdgroup]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint s = tg.y;
    const uint row0 = (tg.x * nsg + sg) * 2u;
    if (s >= p.S || row0 >= p.G) return;
    device const uchar* wd = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
    device const uchar* ws = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);
    const uint K = 2u * p.D;
    const uint R = p.T;
    if (R == 1u) {
        float totals[2];
        if (p.q_down == 0u) {
            ab_util::dense_rows32_bf16_p12<1, false>(wd, (device const uint*)ws, p.G, 0u, row0, p.G,
                                                     pair + ulong(s) * K, K, 1u, lane, totals);
        } else if (p.q_down == 3u) {
            ab_util::dense_rows32_bf16_p12<1, true>(wd, (device const uint*)ws, p.G, 0u, row0, p.G,
                                                    pair + ulong(s) * K, K, 1u, lane, totals);
        } else {
            ab_util::dense_rows32_fp8<1>(wd, (device const float*)ws, 0u, row0, p.G,
                                         pair + ulong(s) * K, K, 1u, lane, totals);
        }
        if (lane == 0u) {
            for (uint q = 0u; q < 2u; ++q) {
                if (row0 + q < p.G) h_out[ulong(s) * p.G + row0 + q] = ab_util::f2bf(totals[q]);
            }
        }
    } else {
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint nr = min(8u, R - r0);
            float totals[16];
            device const ushort* X = pair + (ulong(s) * R + r0) * K;
            if (p.q_down == 0u) {
                ab_util::dense_rows32_bf16_p12<8, false>(wd, (device const uint*)ws, p.G, 0u, row0, p.G,
                                                         X, K, nr, lane, totals);
            } else if (p.q_down == 3u) {
                ab_util::dense_rows32_bf16_p12<8, true>(wd, (device const uint*)ws, p.G, 0u, row0, p.G,
                                                        X, K, nr, lane, totals);
            } else {
                ab_util::dense_rows32_fp8<8>(wd, (device const float*)ws, 0u, row0, p.G,
                                             X, K, nr, lane, totals);
            }
            if (lane == 0u) {
                for (uint q = 0u; q < 2u; ++q) {
                    if (row0 + q < p.G) {
                        for (uint r = 0u; r < nr; ++r) {
                            h_out[(ulong(s) * R + r0 + r) * p.G + row0 + q] = ab_util::f2bf(totals[q * 8u + r]);
                        }
                    }
                }
            }
        }
    }
}

// 256-thread (`8` SGs, `NE = 9`, zero `xs[][]` / `rvals[]` GPR spill!) AttnRes row helper ->
// 0-bit identical across `R=1..16` (`ink_loop_prep_down_fused`, `ink_loop_attnres_pair`, `ink_conv_next_mix_fused`).
inline void attnres_row_compute_256(
    device const ushort* blocks,
    device const ushort* last,
    device const ushort* addend,
    device const float*  queries,
    uint T, uint t, uint D, uint N_blocks, uint Q, uint flags, float src_eps,
    threadgroup float* part, threadgroup float* red,
    uint tid, uint lane, uint sg, uint nsg,
    thread float (&out_mix)[4][9]) {
    constexpr uint NE = 9u;
    const bool has_addend = (flags & 1u) != 0u;
    const bool is_first   = (flags & 4u) != 0u;
    const uint NS = N_blocks + (is_first ? 2u : 1u);

    auto load_src = [&](uint n, uint c) -> float {
        if (c >= D) return 0.0f;
        if (n < N_blocks) return ab_util::bf2f(blocks[(ulong(n) * T + t) * D + c]);
        const ulong row_idx = ulong(t) * D + c;
        if (is_first) {
            return (n == N_blocks) ? ab_util::bf2f(last[row_idx]) : (has_addend ? ab_util::bf2f(addend[row_idx]) : 0.0f);
        }
        float lv = ab_util::bf2f(last[row_idx]);
        if (has_addend) lv = lv + ab_util::bf2f(addend[row_idx]);
        return lv;
    };

    for (uint n = 0u; n < NS; ++n) {
        float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
        for (uint j = 0u; j < NE; ++j) {
            const uint c = tid + j * 256u;
            const float x = load_src(n, c);
            ss = fma(x, x, ss);
            if (Q > 0u) dt0 = fma((c < D) ? queries[c] : 0.0f, x, dt0);
            if (Q > 1u) dt1 = fma((c < D) ? queries[D + c] : 0.0f, x, dt1);
            if (Q > 2u) dt2 = fma((c < D) ? queries[2u * D + c] : 0.0f, x, dt2);
            if (Q > 3u) dt3 = fma((c < D) ? queries[3u * D + c] : 0.0f, x, dt3);
        }
        const float s_ss = simd_sum(ss);
        if (lane == 0u) part[n * 8u + sg] = s_ss;
        if (Q > 0u) { const float s0 = simd_sum(dt0); if (lane == 0u) part[(NS + n) * 8u + sg] = s0; }
        if (Q > 1u) { const float s1 = simd_sum(dt1); if (lane == 0u) part[(2u * NS + n) * 8u + sg] = s1; }
        if (Q > 2u) { const float s2 = simd_sum(dt2); if (lane == 0u) part[(3u * NS + n) * 8u + sg] = s2; }
        if (Q > 3u) { const float s3 = simd_sum(dt3); if (lane == 0u) part[(4u * NS + n) * 8u + sg] = s3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q = lane / 8u;
        const uint n = lane % 8u;
        const bool ok = (q < Q) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0u; s < nsg; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            for (uint s = 0u; s < nsg; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + src_eps);
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(logit - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < Q; ++q) {
        for (uint j = 0u; j < NE; ++j) out_mix[q][j] = 0.0f;
    }
    for (uint n = 0u; n < NS; ++n) {
        const float c0 = red[n], c1 = red[8u + n], c2 = red[16u + n], c3 = red[24u + n];
        for (uint j = 0u; j < NE; ++j) {
            const uint c = tid + j * 256u;
            const float x = load_src(n, c);
            if (Q > 0u) out_mix[0][j] = fma(c0, x, out_mix[0][j]);
            if (Q > 1u) out_mix[1][j] = fma(c1, x, out_mix[1][j]);
            if (Q > 2u) out_mix[2][j] = fma(c2, x, out_mix[2][j]);
            if (Q > 3u) out_mix[3][j] = fma(c3, x, out_mix[3][j]);
        }
    }
}

// Single-launch AttnRes + RMS pair for R = 2..16 (256 threads/TG, NE=9, zero mv_reg[3][9] spill!).
// Grid: (R, 1, 1), 256 threads/TG.
kernel void ink_loop_attnres_pair(
    device const ushort* blocks   [[buffer(0)]],
    device const ushort* partial  [[buffer(1)]],
    device const ushort* addend   [[buffer(2)]],
    device const float*  queries  [[buffer(3)]],
    device const float*  msgs     [[buffer(4)]],
    device float*        dest_out [[buffer(5)]],
    device ushort*       pair_out [[buffer(6)]],
    device ushort*       out_tap  [[buffer(7)]],
    constant ab_util::AttnResParams& p [[buffer(8)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    const uint R = p.T, D = p.D, K = 2u * D;
    if (r >= R) return;
    threadgroup float part[30 * 8];
    threadgroup float red[32];
    constexpr int NE = 9;

    if ((p.flags & 16u) != 0u) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
        }
    }

    float mix[4][9];
    if ((p.flags & 8u) != 0u) {
        device const ushort* pr_s = partial + ulong(r) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float v = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
            for (uint ds = 0u; ds < p.Sd; ++ds) mix[ds][j] = v;
        }
    } else {
        attnres_row_compute_256(blocks, partial, addend, queries, R, r, D, p.N_blocks, p.Sd,
                                p.flags & 5u, p.src_eps, part, red, tid, lane, sg, nsg, mix);
    }
    for (uint ds = 0u; ds < p.Sd; ++ds) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) dest_out[(ulong(ds) * R + r) * D + c] = mix[ds][j];
        }
    }

    for (uint s = 0u; s < p.S; ++s) {
        const uint ds = (p.Sd == 1u) ? 0u : s;
        device const float* mr = msgs + (ulong(s) * R + r) * D;
        float ssd = 0.0f, ssm = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float dv = (c < D) ? mix[ds][j] : 0.0f;
            const float mv = (c < D) ? mr[c] : 0.0f;
            ssd = fma(dv, dv, ssd);
            ssm = fma(mv, mv, ssm);
        }
        const float sd_sg = simd_sum(ssd), sm_sg = simd_sum(ssm);
        if (lane == 0u) {
            part[(2u * s + 0u) * 8u + sg] = sd_sg;
            part[(2u * s + 1u) * 8u + sg] = sm_sg;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u * p.S) {
        float acc = 0.0f;
        for (uint s = 0u; s < nsg; ++s) acc += part[tid * 8u + s];
        red[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.S; ++s) {
        const uint ds = (p.Sd == 1u) ? 0u : s;
        const float wd = precise::rsqrt(red[2u * s + 0u] / float(D) + p.src_eps);
        const float wm = precise::rsqrt(red[2u * s + 1u] / float(D) + p.src_eps);
        device const float* mr = msgs + (ulong(s) * R + r) * D;
        device ushort* pr = pair_out + (ulong(s) * R + r) * K;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) {
                pr[c]     = ab_util::f2bf(mix[ds][j] * wd);
                pr[D + c] = ab_util::f2bf(mr[c] * wm);
            }
        }
    }
}

inline bool lb_last_tg(device atomic_uint* ctr, uint n, uint tid, threadgroup uint* flag) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint old = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        const bool last = (old == n - 1u);
        if (last) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
        *flag = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = (*flag != 0u);
    if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return last;
}

// Fused AttnRes + RMS pair + U=4/U=3 unrolled ctrl_down for R = 1..16!
// Grid: (16, S, 1), 128 threads/TG (4 warps/TG -> 100% of warps active on ctrl_down, 0 `xs[][]` spill, 9.6 KB SRAM = 3 TGs/core, 0-bit R=1..16 parity!).
kernel void ink_loop_prep_down_fused(
    device const ushort* blocks   [[buffer(0)]],
    device const ushort* partial  [[buffer(1)]],
    device const ushort* addend   [[buffer(2)]],
    device const float*  queries  [[buffer(3)]],
    device const float*  msgs     [[buffer(4)]],
    device const uchar*  d0       [[buffer(5)]],
    device const uchar*  s0       [[buffer(6)]],
    device const uchar*  d1       [[buffer(7)]],
    device const uchar*  s1       [[buffer(8)]],
    device const uchar*  d2       [[buffer(9)]],
    device const uchar*  s2       [[buffer(10)]],
    device float*        dest_out [[buffer(11)]],
    device ushort*       h_out    [[buffer(12)]],
    device ushort*       out_tap  [[buffer(13)]],
    constant ab_util::AttnResParams& p [[buffer(14)]],
    uint3 tg    [[threadgroup_position_in_grid]],
    uint3 ngrid [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]]) {
    const uint gx = tg.x, s = tg.y, r = tg.z;
    const uint R = p.T, D = p.D, K = 2u * D;
    if (s >= p.S || r >= R || R > 16u) return;

    threadgroup ushort pair_tg[4608]; // 9,216 B <= 10.6 KB -> 3 TGs/core = 24 warps/core!
    threadgroup float  part[12 * 8];
    threadgroup float  red[16];
    constexpr int NE = 9;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const bool has_addend = (p.flags & 1u) != 0u;
    const bool is_first   = (p.flags & 4u) != 0u;
    const bool is_layer0  = (p.flags & 8u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    const uint rows_per_tg = p.G / ngrid.x;
    const uint g_row = gx * rows_per_tg + sg;
    device const uchar* wd_p = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
    device const uchar* ws_p = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);

    if (gx == 0u && s == 0u && (p.flags & 16u) != 0u) {
        for (uint c = tid; c < D; c += 256u) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
    }

    if (!is_layer0) {
        device const float* qr = queries + ulong(ds) * D;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                ss = fma(x, x, ss);
                dt = fma((c < D) ? qr[c] : 0.0f, x, dt);
            }
            ss = simd_sum(ss);
            dt = simd_sum(dt);
            if (lane == 0u) {
                part[n * 8u + sg]        = ss;
                part[(NS + n) * 8u + sg] = dt;
            }
        }
        {
            device const ushort* pr_s = partial + ulong(r) * D;
            device const ushort* ad_s = addend  + ulong(r) * D;
            if (is_first) {
                float ss0_p = 0.0f, dt0_p = 0.0f, ss1_p = 0.0f, dt1_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float qv = (c < D) ? qr[c] : 0.0f;
                    const float x0 = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
                    const float x1 = (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f;
                    ss0_p = fma(x0, x0, ss0_p); dt0_p = fma(qv, x0, dt0_p);
                    ss1_p = fma(x1, x1, ss1_p); dt1_p = fma(qv, x1, dt1_p);
                }
                ss0_p = simd_sum(ss0_p); dt0_p = simd_sum(dt0_p);
                ss1_p = simd_sum(ss1_p); dt1_p = simd_sum(dt1_p);
                if (lane == 0u) {
                    const uint n0 = p.N_blocks, n1 = p.N_blocks + 1u;
                    part[n0 * 8u + sg]        = ss0_p;
                    part[(NS + n0) * 8u + sg] = dt0_p;
                    part[n1 * 8u + sg]        = ss1_p;
                    part[(NS + n1) * 8u + sg] = dt1_p;
                }
            } else {
                float ss_p = 0.0f, dt_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                    ss_p = fma(x, x, ss_p);
                    dt_p = fma((c < D) ? qr[c] : 0.0f, x, dt_p);
                }
                ss_p = simd_sum(ss_p); dt_p = simd_sum(dt_p);
                if (lane == 0u) {
                    const uint n0 = p.N_blocks;
                    part[n0 * 8u + sg]        = ss_p;
                    part[(NS + n0) * 8u + sg] = dt_p;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint q = 0u; q < 8u; ++q) {
                    sq += part[lane * 8u + q];
                    dt += part[(NS + lane) * 8u + q];
                }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float logit = ok ? (dt * wn) : -INFINITY;
            float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float ex = ok ? precise::exp(logit - mx) : 0.0f;
            float se = ex + simd_shuffle_xor(ex, ushort(1));
            se += simd_shuffle_xor(se, ushort(2));
            se += simd_shuffle_xor(se, ushort(4));
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* mr = msgs + (ulong(s) * R + r) * D;
    float dv_reg[9];
    if (is_layer0) {
        device const ushort* pr_s = partial + ulong(r) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            dv_reg[j] = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
        }
    } else {
        for (int j = 0; j < NE; ++j) dv_reg[j] = 0.0f;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            const float cn = red[n];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(cn, (c < D) ? ab_util::bf2f(src[c]) : 0.0f, dv_reg[j]);
            }
        }
        device const ushort* pr_s = partial + ulong(r) * D;
        device const ushort* ad_s = addend  + ulong(r) * D;
        if (is_first) {
            const float c0 = red[p.N_blocks], c1 = red[p.N_blocks + 1u];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(c0, (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f, dv_reg[j]);
                dv_reg[j] = fma(c1, (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f, dv_reg[j]);
            }
        } else {
            const float c0 = red[p.N_blocks];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                dv_reg[j] = fma(c0, x, dv_reg[j]);
            }
        }
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            const float dv = dv_reg[j];
            const float mv = mr[c];
            if (gx == 0u && (p.Sd > 1u || s == 0u)) dest_out[(ulong(ds) * R + r) * D + c] = dv;
            ss0 = fma(dv, dv, ss0);
            ss1 = fma(mv, mv, ss1);
        }
    }
    const float s0v = simd_sum(ss0), s1v = simd_sum(ss1);
    if (lane == 0u) { part[sg] = s0v; part[8u + sg] = s1v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = 0u; q < 8u; ++q) {
        acc0 += part[q];
        acc1 += part[8u + q];
    }
    const float wd = precise::rsqrt(acc0 / float(D) + p.src_eps);
    const float wm = precise::rsqrt(acc1 / float(D) + p.src_eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            pair_tg[c]     = ab_util::f2bf(dv_reg[j] * wd);
            pair_tg[D + c] = ab_util::f2bf(mr[c]     * wm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < rows_per_tg && g_row < p.G) {
        const float val = ab_util::tg_row32_ctrl_down_m1(p.q_down, wd_p, ws_p, p.G, g_row, pair_tg, K, lane);
        if (lane == 0u) h_out[(ulong(s) * R + r) * p.G + g_row] = ab_util::f2bf(val);
    }
}

// Coalesced gain/forget (8 lanes per 64-wide row, 1 channel/group -> 4 channels/SG, 32 channels per 256-thread TG = 100% 32/32 warp occupancy!)
// + FP32 blend + atomic last-TG RMSNorm -> bf16 x0/x1/x2. Zero h_tg barrier on R==1, zero register spill across R=1..16!
// Grid: (ceil(D / 32) = 72, S, 1), 256 threads/TG
kernel void ink_loop_gf_par(device const float*  dest   [[buffer(0)]],  // [Sd, R, D]
                            device const float*  msg    [[buffer(1)]],  // [S, R, D]
                            device const ushort* h_in   [[buffer(2)]],  // [S, R, 64]
                            device const uchar*  g0d    [[buffer(3)]],
                            device const uchar*  g0s    [[buffer(4)]],
                            device const uchar*  f0d    [[buffer(5)]],
                            device const uchar*  f0s    [[buffer(6)]],
                            device const uchar*  g1d    [[buffer(7)]],
                            device const uchar*  g1s    [[buffer(8)]],
                            device const uchar*  f1d    [[buffer(9)]],
                            device const uchar*  f1s    [[buffer(10)]],
                            device const uchar*  g2d    [[buffer(11)]],
                            device const uchar*  g2s    [[buffer(12)]],
                            device const uchar*  f2d    [[buffer(13)]],
                            device const uchar*  f2s    [[buffer(14)]],
                            device const ushort* nw0    [[buffer(15)]],
                            device const ushort* nw1    [[buffer(16)]],
                            device const ushort* nw2    [[buffer(17)]],
                            device ushort*       x0     [[buffer(18)]],
                            device ushort*       x1     [[buffer(19)]],
                            device ushort*       x2     [[buffer(20)]],
                            coherent(device) device float* y_ws  [[buffer(21)]], // [S, R, D]
                            coherent(device) device float* ss_ws [[buffer(22)]], // [S, R, ntx]
                            device atomic_uint*  ctr    [[buffer(23)]],
                            constant ab_util::AttnResParams& p [[buffer(24)]],
                            uint2 tg    [[threadgroup_position_in_grid]],
                            uint2 ngrid [[threadgroups_per_grid]],
                            uint  tid   [[thread_index_in_threadgroup]],
                            uint  lane  [[thread_index_in_simdgroup]],
                            uint  sg    [[simdgroup_index_in_threadgroup]],
                            uint  nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort h_tg[16 * 64];
    threadgroup float  part[16 * 8];
    threadgroup float  inv_tg[4];
    threadgroup uint   last_flag;
    const uint s = tg.y, tx = tg.x, ntx = ngrid.x;
    const uint D = p.D, R = min(p.T, 16u), G = p.G;
    const uint ds = (p.Sd == 1u) ? 0u : s;

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);

    const uint sub = lane & 7u;      // 0..7 -> chunk i of G=64 (k8 = 8)
    const uint grp = lane >> 3u;     // 0..3 -> 4 channels per simdgroup
    const uint c   = tx * 32u + sg * 4u + grp;
    const bool on  = c < D;
    const uint k8  = 8u;

    if (R == 1u) {
        // Fast R == 1 path: zero h_tg staging, zero initial barrier, <24 VGPRs -> 100% 32/32 warp occupancy!
        const uint4 xv = ((device const uint4*)(h_in + ulong(s) * G))[sub];
        uint nm_g = 0u, nm_f = 0u;
        float g_mul = 1.0f, f_mul = 1.0f;
        float gn = 0.0f, fg = 0.0f;
        if (on) {
            if (p.q_gain == 0u) {
                gn = ab_util::dot8_u4(((device const uint4*)gd)[ulong(c) * k8 + sub], xv);
            } else if (p.q_gain == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(gd, (device const uint*)gs, D, c, k8);
                gn = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
            } else {
                gn = ab_util::fp8_dot8_fast(((device const uint2*)gd)[ulong(c) * k8 + sub], xv, nm_g);
                g_mul = ((device const float*)gs)[c] * 256.0f;
            }
            if (p.q_forget == 0u) {
                fg = ab_util::dot8_u4(((device const uint4*)fd)[ulong(c) * k8 + sub], xv);
            } else if (p.q_forget == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(fd, (device const uint*)fs, D, c, k8);
                fg = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
            } else {
                fg = ab_util::fp8_dot8_fast(((device const uint2*)fd)[ulong(c) * k8 + sub], xv, nm_f);
                f_mul = ((device const float*)fs)[c] * 256.0f;
            }
        }
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        if (p.q_gain == 4u) {
            nm_g |= simd_shuffle_xor(nm_g, ushort(1));
            nm_g |= simd_shuffle_xor(nm_g, ushort(2));
            nm_g |= simd_shuffle_xor(nm_g, ushort(4));
        }
        if (p.q_forget == 4u) {
            nm_f |= simd_shuffle_xor(nm_f, ushort(1));
            nm_f |= simd_shuffle_xor(nm_f, ushort(2));
            nm_f |= simd_shuffle_xor(nm_f, ushort(4));
        }
        float y_sq = 0.0f;
        if (on && sub == 0u) {
            gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
            fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            const float dv = dest[ulong(ds) * D + c];
            const float mv = msg[ulong(s) * D + c];
            const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            y_ws[ulong(s) * D + c] = y;
            y_sq = y * y;
        }
        const float sq = simd_sum(y_sq);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint q = 0u; q < 8u; ++q) t += part[q];
            ss_ws[ulong(s) * ntx + tx] = t;
        }
    } else {
        for (uint i = tid; i < R * G; i += 256u) h_tg[i] = h_in[ulong(s) * R * G + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 wg4(0u), wf4(0u);
        uint2 wg2(0u), wf2(0u);
        float g_mul = 1.0f, f_mul = 1.0f;
        if (on) {
            if (p.q_gain == 0u) {
                wg4 = ((device const uint4*)gd)[ulong(c) * k8 + sub];
            } else if (p.q_gain == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(gd, (device const uint*)gs, D, c, k8);
                wg4 = ab_util::p12_load(pr, sub);
            } else {
                wg2   = ((device const uint2*)gd)[ulong(c) * k8 + sub];
                g_mul = ((device const float*)gs)[c] * 256.0f;
            }
            if (p.q_forget == 0u) {
                wf4 = ((device const uint4*)fd)[ulong(c) * k8 + sub];
            } else if (p.q_forget == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(fd, (device const uint*)fs, D, c, k8);
                wf4 = ab_util::p12_load(pr, sub);
            } else {
                wf2   = ((device const uint2*)fd)[ulong(c) * k8 + sub];
                f_mul = ((device const float*)fs)[c] * 256.0f;
            }
        }

        for (uint r = 0u; r < R; ++r) {
            const uint4 xv = ab_util::load_uint4_tg(h_tg + r * G, sub);
            uint nm_g = 0u, nm_f = 0u;
            float gn = on ? ((p.q_gain == 4u)   ? ab_util::fp8_dot8_fast(wg2, xv, nm_g) : ab_util::dot8_u4(wg4, xv)) : 0.0f;
            float fg = on ? ((p.q_forget == 4u) ? ab_util::fp8_dot8_fast(wf2, xv, nm_f) : ab_util::dot8_u4(wf4, xv)) : 0.0f;
            gn += simd_shuffle_xor(gn, ushort(1));
            gn += simd_shuffle_xor(gn, ushort(2));
            gn += simd_shuffle_xor(gn, ushort(4));
            fg += simd_shuffle_xor(fg, ushort(1));
            fg += simd_shuffle_xor(fg, ushort(2));
            fg += simd_shuffle_xor(fg, ushort(4));
            if (p.q_gain == 4u) {
                nm_g |= simd_shuffle_xor(nm_g, ushort(1));
                nm_g |= simd_shuffle_xor(nm_g, ushort(2));
                nm_g |= simd_shuffle_xor(nm_g, ushort(4));
            }
            if (p.q_forget == 4u) {
                nm_f |= simd_shuffle_xor(nm_f, ushort(1));
                nm_f |= simd_shuffle_xor(nm_f, ushort(2));
                nm_f |= simd_shuffle_xor(nm_f, ushort(4));
            }
            float y_sq = 0.0f;
            if (on && sub == 0u) {
                gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
                fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
                const float dv = dest[(ulong(ds) * R + r) * D + c];
                const float mv = msg[(ulong(s) * R + r) * D + c];
                const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
                y_ws[(ulong(s) * R + r) * D + c] = y;
                y_sq = y * y;
            }
            const float sq = simd_sum(y_sq);
            if (lane == 0u) part[r * 8u + sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < R) {
            float t = 0.0f;
            for (uint q = 0u; q < 8u; ++q) t += part[tid * 8u + q];
            ss_ws[(ulong(s) * R + tid) * ntx + tx] = t;
        }
    }
    if ((p.flags & 32u) != 0u) return; // skip_norm_tail -> caller fuses RMSNorm + router!
    // Per-stream self-resetting atomic counter `ctr + s`: S finisher TGs run in parallel across S GPU cores!
    if (!lb_last_tg(ctr + s, ntx, tid, &last_flag)) return;

    device const ushort* nw = (s == 0u) ? nw0 : ((s == 1u) ? nw1 : nw2);
    device ushort* xo = (s == 0u) ? x0 : ((s == 1u) ? x1 : x2);
    const uint nt_fin = nsg * 32u;
    if (R == 1u) {
        const uint n_ss_tot = (ntx == 36u) ? 72u : ntx;
        if (sg == 0u) {
            float t = 0.0f;
            for (uint q = lane; q < n_ss_tot; q += 32u) t += ss_ws[ulong(s) * n_ss_tot + q];
            t = simd_sum(t);
            if (lane == 0u) inv_tg[0] = precise::rsqrt(t / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_tg[0];
        coherent(device) device const float4* yr4 = (coherent(device) device const float4*)(y_ws + ulong(s) * D);
        device const ushort4* nw4 = (device const ushort4*)nw;
        device ushort4* xo4 = (device ushort4*)xo;
        for (uint c4 = tid; c4 < (D >> 2u); c4 += nt_fin) {
            const float4 y4 = yr4[c4];
            const ushort4 w4 = nw4[c4];
            xo4[c4] = ushort4(ab_util::f2bf(y4.x * inv * ab_util::bf2f(w4.x)),
                              ab_util::f2bf(y4.y * inv * ab_util::bf2f(w4.y)),
                              ab_util::f2bf(y4.z * inv * ab_util::bf2f(w4.z)),
                              ab_util::f2bf(y4.w * inv * ab_util::bf2f(w4.w)));
        }
        return;
    }
    for (uint r = sg; r < R; r += nsg) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[(ulong(s) * R + r) * ntx + q];
        t = simd_sum(t);
        const float inv = precise::rsqrt(t / float(D) + p.eps);
        coherent(device) device const float* yr = y_ws + (ulong(s) * R + r) * D;
        device ushort* xr = xo + ulong(r) * D;
        for (uint cc = lane; cc < D; cc += 32u) {
            xr[cc] = ab_util::f2bf(yr[cc] * inv * ab_util::bf2f(nw[cc]));
        }
    }
}

// 1-Launch LoopPrep (`R == 1`, `grid = (16, S, 1)` = 48 TGs of 512 threads across all 40 cores!):
// Fuses `AttnRes + pair + ctrl_down` across 48 TGs -> per-stream `lb_last_tg` (3 finisher cores in parallel!)
// running `ctrl_gain + ctrl_forget + blend + RMSNorm` inside TG SRAM (`y_tg` reuses `pair_tg`, 0 DRAM y_ws)!
kernel void ink_loop_prep_all_m1(
    device const ushort*           blocks    [[buffer(0)]],
    device const ushort*           partial   [[buffer(1)]],
    device const float*            queries   [[buffer(2)]],
    device const float*            msgs      [[buffer(3)]],
    device const uchar*            d0        [[buffer(4)]],
    device const uchar*            s0        [[buffer(5)]],
    device const uchar*            d1        [[buffer(6)]],
    device const uchar*            s1        [[buffer(7)]],
    device const uchar*            d2        [[buffer(8)]],
    device const uchar*            s2        [[buffer(9)]],
    device const uchar*            g0d       [[buffer(10)]],
    device const uchar*            g0s       [[buffer(11)]],
    device const uchar*            f0d       [[buffer(12)]],
    device const uchar*            f0s       [[buffer(13)]],
    device const uchar*            g1d       [[buffer(14)]],
    device const uchar*            g1s       [[buffer(15)]],
    device const uchar*            f1d       [[buffer(16)]],
    device const uchar*            f1s       [[buffer(17)]],
    device const uchar*            g2d       [[buffer(18)]],
    device const uchar*            g2s       [[buffer(19)]],
    device const uchar*            f2d       [[buffer(20)]],
    device const uchar*            f2s       [[buffer(21)]],
    device const ushort*           nw0       [[buffer(22)]],
    device const ushort*           nw1       [[buffer(23)]],
    device const ushort*           nw2       [[buffer(24)]],
    device ushort*                 x0        [[buffer(25)]],
    device ushort*                 x1        [[buffer(26)]],
    device ushort*                 x2        [[buffer(27)]],
    coherent(device) device float* dest_out  [[buffer(28)]],
    device atomic_uint*            ctr       [[buffer(29)]],
    constant ab_util::AttnResParams& p       [[buffer(30)]],
    uint2 tg    [[threadgroup_position_in_grid]],
    uint2 ngrid [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]]) {
    // Packed workspace layout in `dest_out` (`ws_f32`):
    //   - `[0 .. 3 * D)` floats: `dest_f32 [Sd, D]`
    //   - `[3 * D .. 3 * D + 96)` floats (`384 B`): `h_ws [S, 64]` shorts (`S <= 3`)
    // Per-stream self-resetting counters live in zero-initialized `ctr + s` (`attn_ctr_buf_`).
    const uint gx = tg.x, s = tg.y;
    const uint D = p.D, K = 2u * D;
    if (s >= p.S || p.T != 1u) return;

    coherent(device) device ushort* h_ws = (coherent(device) device ushort*)(dest_out + 3ul * D);
    device atomic_uint* ctr_s = ctr + s;

    threadgroup ushort pair_tg[4608]; // 9,216 B -> reused as `float y_tg[2304]`!
    threadgroup ushort h_tg[64];
    threadgroup float  part[16 * 8];  // 512 B
    threadgroup float  red[72];       // 288 B
    threadgroup uint   last_flag;
    constexpr int NE = 9;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const bool is_layer0 = (p.flags & 8u) != 0u;
    const uint NS = p.N_blocks + 1u;

    if (!is_layer0 && tid < 256u) {
        device const float* qr = queries + ulong(ds) * D;
        for (uint n = 0u; n < NS; ++n) {
            device const ushort* src = (n < p.N_blocks) ? (blocks + ulong(n) * D) : partial;
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                ss = fma(x, x, ss);
                dt = fma((c < D) ? qr[c] : 0.0f, x, dt);
            }
            const float s_ss = simd_sum(ss);
            const float s_dt = simd_sum(dt);
            if (lane == 0u) {
                part[n * 8u + sg]        = s_ss;
                part[(NS + n) * 8u + sg] = s_dt;
            }
        }
    }
    if (!is_layer0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint q = 0u; q < 8u; ++q) {
                    sq += part[lane * 8u + q];
                    dt += part[(NS + lane) * 8u + q];
                }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float logit = ok ? (dt * wn) : -INFINITY;
            float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float ex = ok ? precise::exp(logit - mx) : 0.0f;
            float se = ex + simd_shuffle_xor(ex, ushort(1));
            se += simd_shuffle_xor(se, ushort(2));
            se += simd_shuffle_xor(se, ushort(4));
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mix[NE];
    float ss0 = 0.0f, ss1 = 0.0f;
    device const float* mr = msgs + ulong(s) * D;
    if (tid < 256u) {
        if (is_layer0) {
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                mix[j] = (c < D) ? ab_util::bf2f(partial[c]) : 0.0f;
            }
        } else {
            for (int j = 0; j < NE; ++j) mix[j] = 0.0f;
            for (uint n = 0u; n < NS; ++n) {
                device const ushort* src = (n < p.N_blocks) ? (blocks + ulong(n) * D) : partial;
                const float cn = red[n];
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                    mix[j] = fma(cn, x, mix[j]);
                }
            }
        }
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float a = mix[j];
            const float mv = (c < D) ? mr[c] : 0.0f;
            if (c < D) {
                if (gx == 0u) dest_out[ulong(s) * D + c] = a;
                ss0 = fma(a, a, ss0);
                ss1 = fma(mv, mv, ss1);
            }
        }
        const float s0v = simd_sum(ss0), s1v = simd_sum(ss1);
        if (lane == 0u) { part[sg] = s0v; part[8u + sg] = s1v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint q = 0u; q < 8u; ++q) {
            acc0 += part[q];
            acc1 += part[8u + q];
        }
        const float wd = precise::rsqrt(acc0 / float(D) + p.src_eps);
        const float wm = precise::rsqrt(acc1 / float(D) + p.src_eps);
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) {
                pair_tg[c]     = ab_util::f2bf(mix[j] * wd);
                pair_tg[D + c] = ab_util::f2bf(mr[c] * wm);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows_per_tg = p.G / ngrid.x;
    if (sg < rows_per_tg) {
        const uint g = gx * rows_per_tg + sg;
        device const uchar* wd_p = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
        device const uchar* ws_p = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);
        const float val = ab_util::tg_row32_ctrl_down_m1(p.q_down, wd_p, ws_p, p.G, g, pair_tg, K, lane);
        if (lane == 0u) h_ws[ulong(s) * p.G + g] = ab_util::f2bf(val);
    }

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);
    device const ushort* nw = (s == 0u) ? nw0 : ((s == 1u) ? nw1 : nw2);
    device ushort* xo = (s == 0u) ? x0 : ((s == 1u) ? x1 : x2);

    // Collaborative all-TG SLC prefetch of `gd` and `fd` (`147..295 KB` each) so the per-stream finisher hits hot SLC!
    const ulong gf_u4 = ((p.q_gain == 0u) ? (ulong(D) * 128ul) : ((p.q_gain == 3u) ? (ulong(D) * 96ul) : (ulong(D) * 64ul))) >> 4u;
    const ulong ff_u4 = ((p.q_forget == 0u) ? (ulong(D) * 128ul) : ((p.q_forget == 3u) ? (ulong(D) * 96ul) : (ulong(D) * 64ul))) >> 4u;
    uint pf_acc = 0u;
    for (ulong u = ulong(gx) * 256ul + ulong(tid); u < gf_u4; u += ulong(ngrid.x) * 256ul) {
        if (tid < 256u) pf_acc |= ((device const uint4*)gd)[u].x;
    }
    for (ulong u = ulong(gx) * 256ul + ulong(tid); u < ff_u4; u += ulong(ngrid.x) * 256ul) {
        if (tid < 256u) pf_acc |= ((device const uint4*)fd)[u].x;
    }
    if (pf_acc == 0xFFFFFFFFu && p.D == 0u) xo[0] = 0;

    if (!lb_last_tg(ctr_s, ngrid.x, tid, &last_flag)) return;

    if (tid < 64u) h_tg[tid] = h_ws[ulong(s) * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 72-chunk (`tx = 0..71` of 32 channels) summation order matching `ink_loop_gf_par` 0-bit!
    // Supports 256 threads (`8` warps = 2 `tx` tiles/iter) or 512 threads (`16` warps = 4 `tx` tiles/iter)!
    threadgroup float* y_tg = (threadgroup float*)pair_tg;
    const uint sub = lane & 7u;
    const uint grp = lane >> 3u;
    const uint sg_in_tx = sg & 3u;
    const uint tx_sub   = sg >> 2u; // 0..1 (256 threads)
    const uint4 xv = ab_util::load_uint4_tg(h_tg, sub);

    for (uint base_tx = 0u; base_tx < 72u; base_tx += 2u) {
        const uint tx = base_tx + tx_sub;
        const uint c0 = tx * 32u + sg_in_tx * 8u + grp * 2u;
        float y_sq = 0.0f;
        if (tid < 256u) {
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < 2; ++q) {
                const uint c = c0 + uint(q);
                const bool on = (tx < 72u) && (c < D);
                uint nm_g = 0u, nm_f = 0u;
                float g_mul = 1.0f, f_mul = 1.0f;
                float gn = 0.0f, fg = 0.0f;
                if (on) {
                    if (p.q_gain == 0u) {
                        gn = ab_util::dot8_u4(((device const uint4*)gd)[ulong(c) * 8u + sub], xv);
                    } else if (p.q_gain == 3u) {
                        const ab_util::P12Row pr = ab_util::p12_row(gd, (device const uint*)gs, D, c, 8u);
                        gn = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
                    } else {
                        gn = ab_util::fp8_dot8_fast(((device const uint2*)gd)[ulong(c) * 8u + sub], xv, nm_g);
                        g_mul = ((device const float*)gs)[c] * 256.0f;
                    }
                    if (p.q_forget == 0u) {
                        fg = ab_util::dot8_u4(((device const uint4*)fd)[ulong(c) * 8u + sub], xv);
                    } else if (p.q_forget == 3u) {
                        const ab_util::P12Row pr = ab_util::p12_row(fd, (device const uint*)fs, D, c, 8u);
                        fg = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
                    } else {
                        fg = ab_util::fp8_dot8_fast(((device const uint2*)fd)[ulong(c) * 8u + sub], xv, nm_f);
                        f_mul = ((device const float*)fs)[c] * 256.0f;
                    }
                }
                gn += simd_shuffle_xor(gn, ushort(1));
                gn += simd_shuffle_xor(gn, ushort(2));
                gn += simd_shuffle_xor(gn, ushort(4));
                fg += simd_shuffle_xor(fg, ushort(1));
                fg += simd_shuffle_xor(fg, ushort(2));
                fg += simd_shuffle_xor(fg, ushort(4));
                if (p.q_gain == 4u) {
                    nm_g |= simd_shuffle_xor(nm_g, ushort(1));
                    nm_g |= simd_shuffle_xor(nm_g, ushort(2));
                    nm_g |= simd_shuffle_xor(nm_g, ushort(4));
                }
                if (p.q_forget == 4u) {
                    nm_f |= simd_shuffle_xor(nm_f, ushort(1));
                    nm_f |= simd_shuffle_xor(nm_f, ushort(2));
                    nm_f |= simd_shuffle_xor(nm_f, ushort(4));
                }
                if (on && sub == 0u) {
                    gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
                    fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
                    const float dv = dest_out[ulong(s) * D + c];
                    const float mv = mr[c];
                    const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
                    y_tg[c] = y;
                    y_sq = fma(y, y, y_sq);
                }
            }
            const float sq = simd_sum(y_sq);
            if (lane == 0u) part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u && base_tx + tid < 72u) {
            const uint b4 = tid * 4u;
            red[base_tx + tid] = part[b4 + 0u] + part[b4 + 1u] + part[b4 + 2u] + part[b4 + 3u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        float t = 0.0f;
        for (uint q = lane; q < 72u; q += 32u) t += red[q];
        t = simd_sum(t);
        if (lane == 0u) part[0] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    if (tid < 256u) {
        for (uint cc = tid; cc < D; cc += 256u) {
            xo[cc] = ab_util::f2bf(y_tg[cc] * inv * ab_util::bf2f(nw[cc]));
        }
    }
}

// ============================================================================
// 3c. NAX Prefill LoopBlend (T > 16, all S streams, BF16 / P12_Lossless / FP8_PerRow!)
// ============================================================================
inline uint4 lb_unpack_w8(uint quant, device const uchar* wd, thread const ab_util::P12Row& pr,
                          uint row, uint k8, uint chunk_idx) {
    if (quant == 0u) return ((device const uint4*)wd)[ulong(row) * k8 + chunk_idx];
    if (quant == 3u) return ab_util::p12_load(pr, chunk_idx);
    const uint2 w2 = ((device const uint2*)wd)[ulong(row) * k8 + chunk_idx];
    const float2 a0 = ab_util::fp8_x2(w2.x), b0 = ab_util::fp8_x2(w2.x >> 8);
    const float2 a1 = ab_util::fp8_x2(w2.y), b1 = ab_util::fp8_x2(w2.y >> 8);
    return uint4(uint(ab_util::f2bf(a0.x)) | (uint(ab_util::f2bf(b0.x)) << 16),
                 uint(ab_util::f2bf(a0.y)) | (uint(ab_util::f2bf(b0.y)) << 16),
                 uint(ab_util::f2bf(a1.x)) | (uint(ab_util::f2bf(b1.x)) << 16),
                 uint(ab_util::f2bf(a1.y)) | (uint(ab_util::f2bf(b1.y)) << 16));
}

// NAX ctrl_down: pair [S, bt, 2D] x ctrl_down[s] [64, 2D]^T -> h_out [S, bt, 64] bfloat.
template <int BM>
inline void loop_down_nax_impl(device bfloat*      pair,
                               device const uchar* d0,
                               device const uchar* s0,
                               device const uchar* d1,
                               device const uchar* s1,
                               device const uchar* d2,
                               device const uchar* s2,
                               device bfloat*      h_out,
                               constant ab_util::AttnResParams& p,
                               threadgroup bfloat* w_tile,
                               uint3 tg, uint tid, uint sg) {
    const uint s = tg.z;
    const int M = int(p.T), K = int(2u * p.D);
    constexpr int BN = 64, BK = 32;
    const int m0 = int(tg.y) * BM;
    if (s >= p.S || m0 >= M) return;

    device const uchar* wd = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
    device const uchar* ws = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);
    device bfloat* pa = pair + ulong(s) * ulong(M) * ulong(K);
    device bfloat* ho = h_out + ulong(s) * ulong(M) * 64ul;

    if (p.q_down == 0u) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(pa, dextents<int, 2>(K, M));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tW((device bfloat*)wd, dextents<int, 2>(K, 64));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(ho, dextents<int, 2>(64, M));
        if constexpr (BM == 64) {
            constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto sA = tA.slice(0, m0);
            auto sW = tW.slice(0, 0);
            auto sC = tC.slice(0, m0);
            op.run(sA, sW, sC);
        } else {
            const int sc = int(sg) * 16;
            constexpr auto desc = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroup> op;
            auto sA = tA.slice(0, m0);
            auto sW = tW.slice(0, sc);
            auto sC = tC.slice(sc, m0);
            op.run(sA, sW, sC);
        }
        return;
    }

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(pa, dextents<int, 2>(K, M));
    const uint k8 = uint(K) / 8u;
    const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, cin = tid & 3u;
    ab_util::P12Row pr0, pr1;
    if (p.q_down == 3u) {
        pr0 = ab_util::p12_row(wd, (device const uint*)ws, 64u, lr0, k8);
        pr1 = ab_util::p12_row(wd, (device const uint*)ws, 64u, lr1, k8);
    }

    if constexpr (BM == 64) {
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tW(w_tile, dextents<int, 2>(BK + 8, BN));
        constexpr auto desc_k = matmul2d_descriptor(64, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroups<4>> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, 64>(0, 0)), decltype(tW.template slice<BK, BN>(0, 0)), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (int k0 = 0; k0 < K; k0 += BK) {
            const uint cbase = uint(k0 / 8) + cin;
            *(threadgroup uint4*)(w_tile + lr0 * (BK + 8) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8, cbase);
            *(threadgroup uint4*)(w_tile + lr1 * (BK + 8) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8, cbase);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice(k0, m0);
            auto sW = tW.template slice<BK, BN>(0, 0);
            op.run(sA, sW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + idx[1], gn = idx[0];
                if (gm < M && gn < 64) {
                    float v = cT[i];
                    if (p.q_down == 4u) v *= ((device const float*)ws)[gn] * 256.0f;
                    ho[ulong(gm) * 64ul + ulong(gn)] = bfloat(v);
                }
            }
        }
    } else {
        const int sc = int(sg) * 16;
        using ext_b = extents<int, BK, 16>;
        using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
        constexpr auto desc_k = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroup> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), ten_b, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        array<int, 2> st = {1, BK + 8};
        ten_b tB(w_tile + uint(sc * (BK + 8)), ext_b(), st);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const uint cbase = uint(k0 / 8) + cin;
            *(threadgroup uint4*)(w_tile + lr0 * (BK + 8) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8, cbase);
            *(threadgroup uint4*)(w_tile + lr1 * (BK + 8) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8, cbase);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice(k0, m0);
            op.run(sA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + idx[1], gn = sc + idx[0];
                if (gm < M && gn < 64) {
                    float v = cT[i];
                    if (p.q_down == 4u) v *= ((device const float*)ws)[gn] * 256.0f;
                    ho[ulong(gm) * 64ul + ulong(gn)] = bfloat(v);
                }
            }
        }
    }
}

kernel void ink_loop_down_nax(device bfloat*      pair  [[buffer(0)]],
                              device const uchar* d0    [[buffer(1)]],
                              device const uchar* s0    [[buffer(2)]],
                              device const uchar* d1    [[buffer(3)]],
                              device const uchar* s1    [[buffer(4)]],
                              device const uchar* d2    [[buffer(5)]],
                              device const uchar* s2    [[buffer(6)]],
                              device bfloat*      h_out [[buffer(7)]],
                              constant ab_util::AttnResParams& p [[buffer(8)]],
                              uint3 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat w_tile[64 * 40];
    loop_down_nax_impl<64>(pair, d0, s0, d1, s1, d2, s2, h_out, p, w_tile, tg, tid, sg);
}

kernel void ink_loop_down_nax_bm16(device bfloat*      pair  [[buffer(0)]],
                                   device const uchar* d0    [[buffer(1)]],
                                   device const uchar* s0    [[buffer(2)]],
                                   device const uchar* d1    [[buffer(3)]],
                                   device const uchar* s1    [[buffer(4)]],
                                   device const uchar* d2    [[buffer(5)]],
                                   device const uchar* s2    [[buffer(6)]],
                                   device bfloat*      h_out [[buffer(7)]],
                                   constant ab_util::AttnResParams& p [[buffer(8)]],
                                   uint3 tg  [[threadgroup_position_in_grid]],
                                   uint  tid [[thread_index_in_threadgroup]],
                                   uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat w_tile[64 * 40];
    loop_down_nax_impl<16>(pair, d0, s0, d1, s1, d2, s2, h_out, p, w_tile, tg, tid, sg);
}

// NAX ctrl_gain + ctrl_forget + fused FP32 blend -> y_out [S, bt, D].
template <int BM>
inline void loop_gf_y_nax_impl(device const float* dest,
                               device const float* msg,
                               device bfloat*      h_in,
                               device const uchar* g0d,
                               device const uchar* g0s,
                               device const uchar* f0d,
                               device const uchar* f0s,
                               device const uchar* g1d,
                               device const uchar* g1s,
                               device const uchar* f1d,
                               device const uchar* f1s,
                               device const uchar* g2d,
                               device const uchar* g2s,
                               device const uchar* f2d,
                               device const uchar* f2s,
                               device float*       y_out,
                               constant ab_util::AttnResParams& p,
                               threadgroup bfloat* wg_tile,
                               threadgroup bfloat* wf_tile,
                               uint3 tg, uint tid, uint sg) {
    const uint s = tg.z;
    const int D = int(p.D), M = int(p.T);
    constexpr int BN = 64, BK = 32;
    const int n0 = int(tg.x) * BN;
    const int m0 = int(tg.y) * BM;
    if (s >= p.S || n0 >= D || m0 >= M) return;

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);
    device bfloat* ha = h_in + ulong(s) * ulong(M) * 64ul;

    const uint n_valid = min(uint(BN), uint(D - n0));
    for (uint idx = tid; idx < 512u; idx += 128u) {
        const uint lr = idx >> 3u;
        const uint cin = idx & 7u;
        uint4 vg = uint4(0u), vf = uint4(0u);
        if (lr < n_valid) {
            const uint r_gl = uint(n0) + lr;
            ab_util::P12Row prg, prf;
            if (p.q_gain == 3u)   prg = ab_util::p12_row(gd, (device const uint*)gs, uint(D), r_gl, 8u);
            if (p.q_forget == 3u) prf = ab_util::p12_row(fd, (device const uint*)fs, uint(D), r_gl, 8u);
            vg = lb_unpack_w8(p.q_gain, gd, prg, r_gl, 8u, cin);
            vf = lb_unpack_w8(p.q_forget, fd, prf, r_gl, 8u, cin);
        }
        *(threadgroup uint4*)(wg_tile + lr * 72u + cin * 8u) = vg;
        *(threadgroup uint4*)(wf_tile + lr * 72u + cin * 8u) = vf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tH(ha, dextents<int, 2>(64, M));
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const uint tot_rows = p.n_rows_chunk;

    if constexpr (BM == 64) {
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tWG(wg_tile, dextents<int, 2>(72, BN));
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tWF(wf_tile, dextents<int, 2>(72, BN));
        constexpr auto desc_k = matmul2d_descriptor(64, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroups<4>> op;
        auto cG = op.template get_destination_cooperative_tensor<decltype(tH.template slice<BK, 64>(0, 0)), decltype(tWG.template slice<BK, BN>(0, 0)), float>();
        auto cF = cG;
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cF[i] = 0.0f; }
        }
        for (int k0 = 0; k0 < 64; k0 += BK) {
            auto sH = tH.slice(k0, m0);
            auto sWG = tWG.template slice<BK, BN>(k0, 0);
            auto sWF = tWF.template slice<BK, BN>(k0, 0);
            op.run(sH, sWG, cG);
            op.run(sH, sWF, cF);
        }
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                const auto idx = cG.get_multidimensional_index(i);
                const int gm = m0 + idx[1], gn = n0 + idx[0];
                if (gm < M && gn < D) {
                    float gv = cG[i], fv = cF[i];
                    if (p.q_gain == 4u)   gv *= ((device const float*)gs)[gn] * 256.0f;
                    if (p.q_forget == 4u) fv *= ((device const float*)fs)[gn] * 256.0f;
                    const ulong t_gl = ulong(p.row_offset) + ulong(gm);
                    const float dv = dest[(ulong(ds) * tot_rows + t_gl) * ulong(D) + ulong(gn)];
                    const float mv = msg[(ulong(s) * tot_rows + t_gl) * ulong(D) + ulong(gn)];
                    y_out[(ulong(s) * ulong(M) + ulong(gm)) * ulong(D) + ulong(gn)] =
                        (1.0f - precise::tanh(fv)) * dv + precise::tanh(gv) * mv;
                }
            }
        }
    } else {
        const int sc = int(sg) * 16;
        using ext_b = extents<int, BK, 16>;
        using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
        constexpr auto desc_k = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroup> op;
        auto cG = op.template get_destination_cooperative_tensor<decltype(tH.slice(0, 0)), ten_b, float>();
        auto cF = cG;
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cF[i] = 0.0f; }
        }
        array<int, 2> st = {1, 72};
        for (int k0 = 0; k0 < 64; k0 += BK) {
            auto sH = tH.slice(k0, m0);
            ten_b sWG(wg_tile + uint(sc * 72 + k0), ext_b(), st);
            ten_b sWF(wf_tile + uint(sc * 72 + k0), ext_b(), st);
            op.run(sH, sWG, cG);
            op.run(sH, sWF, cF);
        }
        #pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                const auto idx = cG.get_multidimensional_index(i);
                const int gm = m0 + idx[1], gn = n0 + sc + idx[0];
                if (gm < M && gn < D) {
                    float gv = cG[i], fv = cF[i];
                    if (p.q_gain == 4u)   gv *= ((device const float*)gs)[gn] * 256.0f;
                    if (p.q_forget == 4u) fv *= ((device const float*)fs)[gn] * 256.0f;
                    const ulong t_gl = ulong(p.row_offset) + ulong(gm);
                    const float dv = dest[(ulong(ds) * tot_rows + t_gl) * ulong(D) + ulong(gn)];
                    const float mv = msg[(ulong(s) * tot_rows + t_gl) * ulong(D) + ulong(gn)];
                    y_out[(ulong(s) * ulong(M) + ulong(gm)) * ulong(D) + ulong(gn)] =
                        (1.0f - precise::tanh(fv)) * dv + precise::tanh(gv) * mv;
                }
            }
        }
    }
}

kernel void ink_loop_gf_y_nax(device const float* dest  [[buffer(0)]],
                              device const float* msg   [[buffer(1)]],
                              device bfloat*      h_in  [[buffer(2)]],
                              device const uchar* g0d   [[buffer(3)]],
                              device const uchar* g0s   [[buffer(4)]],
                              device const uchar* f0d   [[buffer(5)]],
                              device const uchar* f0s   [[buffer(6)]],
                              device const uchar* g1d   [[buffer(7)]],
                              device const uchar* g1s   [[buffer(8)]],
                              device const uchar* f1d   [[buffer(9)]],
                              device const uchar* f1s   [[buffer(10)]],
                              device const uchar* g2d   [[buffer(11)]],
                              device const uchar* g2s   [[buffer(12)]],
                              device const uchar* f2d   [[buffer(13)]],
                              device const uchar* f2s   [[buffer(14)]],
                              device float*       y_out [[buffer(15)]],
                              constant ab_util::AttnResParams& p [[buffer(16)]],
                              uint3 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]],
                              uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat wg_tile[64 * 72];
    threadgroup bfloat wf_tile[64 * 72];
    loop_gf_y_nax_impl<64>(dest, msg, h_in, g0d, g0s, f0d, f0s, g1d, g1s, f1d, f1s, g2d, g2s, f2d, f2s,
                           y_out, p, wg_tile, wf_tile, tg, tid, sg);
}

kernel void ink_loop_gf_y_nax_bm16(device const float* dest  [[buffer(0)]],
                                   device const float* msg   [[buffer(1)]],
                                   device bfloat*      h_in  [[buffer(2)]],
                                   device const uchar* g0d   [[buffer(3)]],
                                   device const uchar* g0s   [[buffer(4)]],
                                   device const uchar* f0d   [[buffer(5)]],
                                   device const uchar* f0s   [[buffer(6)]],
                                   device const uchar* g1d   [[buffer(7)]],
                                   device const uchar* g1s   [[buffer(8)]],
                                   device const uchar* f1d   [[buffer(9)]],
                                   device const uchar* f1s   [[buffer(10)]],
                                   device const uchar* g2d   [[buffer(11)]],
                                   device const uchar* g2s   [[buffer(12)]],
                                   device const uchar* f2d   [[buffer(13)]],
                                   device const uchar* f2s   [[buffer(14)]],
                                   device float*       y_out [[buffer(15)]],
                                   constant ab_util::AttnResParams& p [[buffer(16)]],
                                   uint3 tg  [[threadgroup_position_in_grid]],
                                   uint  tid [[thread_index_in_threadgroup]],
                                   uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat wg_tile[64 * 72];
    threadgroup bfloat wf_tile[64 * 72];
    loop_gf_y_nax_impl<16>(dest, msg, h_in, g0d, g0s, f0d, f0s, g1d, g1s, f1d, f1s, g2d, g2s, f2d, f2s,
                           y_out, p, wg_tile, wf_tile, tg, tid, sg);
}

// Multi-stream RMSNorm over y_out [S, bt, D] -> x0, x1, x2 [T_total, D].
// Grid: (bt, S, 1), 256 threads/TG.
kernel void ink_loop_norm_y(device const float*  y_in [[buffer(0)]],
                            device const ushort* nw0  [[buffer(1)]],
                            device const ushort* nw1  [[buffer(2)]],
                            device const ushort* nw2  [[buffer(3)]],
                            device ushort*       x0   [[buffer(4)]],
                            device ushort*       x1   [[buffer(5)]],
                            device ushort*       x2   [[buffer(6)]],
                            constant ab_util::AttnResParams& p [[buffer(7)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint  tid  [[thread_index_in_threadgroup]],
                            uint  lane [[thread_index_in_simdgroup]],
                            uint  sg   [[simdgroup_index_in_threadgroup]],
                            uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint t = tg.x, s = tg.y;
    if (t >= p.T || s >= p.S) return;
    constexpr int NE = 9;
    const uint D = p.D;
    device const float* yr = y_in + (ulong(s) * p.T + t) * D;
    threadgroup float red[8];
    float yv[NE];
    float ss = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        const float v = (c < D) ? yr[c] : 0.0f;
        yv[j] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0u; q < nsg; ++q) tot += red[q];
    const float inv = precise::rsqrt(tot / float(D) + p.eps);
    device const ushort* nw = (s == 0u) ? nw0 : ((s == 1u) ? nw1 : nw2);
    device ushort* xo = ((s == 0u) ? x0 : ((s == 1u) ? x1 : x2)) + ulong(p.row_offset + t) * D;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) xo[c] = ab_util::f2bf(yv[j] * inv * ab_util::bf2f(nw[c]));
    }
}

// Prefill NAX gain/forget GEMM (bfloat x bfloat -> float) + yn combine+norm.
// Grid: (ceil(D / 64), ceil(T / 64), 1), 128 threads (4 simdgroups).
kernel void ink_loop_blend_gf_nax(device bfloat*       h_in   [[buffer(0)]],
                                  device bfloat*       gain   [[buffer(1)]],
                                  device bfloat*       forget [[buffer(2)]],
                                  device float*        gn_out [[buffer(3)]],
                                  device float*        fg_out [[buffer(4)]],
                                  constant ab_util::AttnResParams& p [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint  sg [[simdgroup_index_in_threadgroup]]) {
    const int D = int(p.D), R = int(p.T), G = int(p.G);
    const int m0 = int(tg.y) * 64 + int(sg / 2u) * 32;
    const int n0 = int(tg.x) * 64 + int(sg % 2u) * 32;
    if (m0 >= R || n0 >= D) return;
    const ulong h_off = ulong(p.stream_idx) * ulong(R) * ulong(G);
    const ulong o_off = ulong(p.stream_idx) * ulong(R) * ulong(D);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tH(h_in + h_off, dextents<int, 2>(G, R));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tG(gain, dextents<int, 2>(G, D));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tF(forget, dextents<int, 2>(G, D));
    tensor<device float,  dextents<int, 2>, tensor_inline> tGN(gn_out + o_off, dextents<int, 2>(D, R));
    tensor<device float,  dextents<int, 2>, tensor_inline> tFG(fg_out + o_off, dextents<int, 2>(D, R));
    constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto sH = tH.slice(0, m0);
    auto sG = tG.slice(0, n0);
    auto sF = tF.slice(0, n0);
    auto oG = tGN.slice(n0, m0);
    auto oF = tFG.slice(n0, m0);
    op.run(sH, sG, oG);
    op.run(sH, sF, oF);
}

kernel void ink_loop_blend_yn(device const float*  dest   [[buffer(0)]],
                              device const float*  msg    [[buffer(1)]],
                              device const float*  gn     [[buffer(2)]],
                              device const float*  fg     [[buffer(3)]],
                              device const ushort* norm_w [[buffer(4)]],
                              device ushort*       out_x  [[buffer(5)]],
                              constant ab_util::AttnResParams& p [[buffer(6)]],
                              uint t    [[threadgroup_position_in_grid]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint nsg  [[simdgroups_per_threadgroup]]) {
    if (t >= p.T) return;
    constexpr int NE = 9;
    const uint s = p.stream_idx, D = p.D;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const uint t_global = p.row_offset + t;
    device const float* dr = dest + (ulong(ds) * p.T + t) * D;
    device const float* mr = msg  + (ulong(s) * p.n_rows_chunk + t_global) * D;
    device const float* gr = gn   + (ulong(s) * p.T + t) * D;
    device const float* fr = fg   + (ulong(s) * p.T + t) * D;

    threadgroup float red[8];
    float y[NE];
    float ss = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        y[j] = 0.0f;
        if (c < D) {
            y[j] = (1.0f - precise::tanh(fr[c])) * dr[c] + precise::tanh(gr[c]) * mr[c];
            ss = fma(y[j], y[j], ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0; k < nsg; ++k) tot += red[k];
    const float inv = precise::rsqrt(tot / float(D) + p.eps);
    device ushort* orow = out_x + ulong(t_global) * D;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) orow[c] = ab_util::f2bf(y[j] * inv * ab_util::bf2f(norm_w[c]));
    }
}

// ============================================================================
// 4. Launch 1 Macro-Fused Visit Prep + InProj (TG SRAM x_norm)
// Supports non-looped S=1 (R<=4) and S=3 (R<=2) in ONE dispatch!
// ============================================================================
kernel void ink_visit_prep_inproj_fused(
    device const ushort* blocks    [[buffer(0)]],
    device const ushort* partial   [[buffer(1)]],
    device const float*  attn_q    [[buffer(2)]],
    device const ushort* norm_w0   [[buffer(3)]],
    device const ushort* norm_w1   [[buffer(4)]],
    device const ushort* norm_w2   [[buffer(5)]],
    device const uchar*  w_data    [[buffer(6)]],
    device const uchar*  w_scales  [[buffer(7)]],
    device ushort*       out_q     [[buffer(8)]],
    device ushort*       out_r     [[buffer(9)]],
    device ushort*       out_gate  [[buffer(10)]],
    device ushort*       out_sink  [[buffer(11)]],
    device ushort*       out_k     [[buffer(12)]],
    device ushort*       out_v     [[buffer(13)]],
    device ushort*       out_kt    [[buffer(14)]],
    device ushort*       out_vt    [[buffer(15)]],
    device ushort*       out_tap   [[buffer(16)]],
    device ushort*       out_xq    [[buffer(17)]],
    device ushort*       out_xk    [[buffer(18)]],
    device ushort*       out_xv    [[buffer(19)]],
    constant ab_util::VisitInProjParams& p [[buffer(20)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    // Up to 6 * 2304 = 13824 BF16 shorts = 27648 B in TG SRAM
    threadgroup ushort x_tg[13824];
    threadgroup float part[32 * 32];
    threadgroup float red[32];
    constexpr int NE = 9;
    const uint R = p.T, D = p.D, S = p.S;

    // Stage A: compute AttnRes + RMSNorm into x_tg[s * R * D + r * D + c]
    for (uint r = 0; r < R; ++r) {
        if ((p.flags & 1u) != 0u) {
            // Layer 0 skip AttnRes
            float xv[NE];
            float ss = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float v = (c < D) ? ab_util::bf2f(partial[ulong(r) * D + c]) : 0.0f;
                xv[j] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) part[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint q = 0; q < nsg; ++q) tot += part[q];
            const float inv = precise::rsqrt(tot / float(D) + p.eps);
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    const ushort bv = ab_util::f2bf(xv[j] * inv * ab_util::bf2f(norm_w0[c]));
                    x_tg[r * D + c] = bv;
                    if (tgid == 0u && (p.flags & 16u) != 0u) out_xq[ulong(r) * D + c] = bv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tgid == 0u && (p.flags & 2u) != 0u) {
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    if (c < D) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
                }
            }
            float mix[4][NE];
            ab_util::attnres_row_compute<NE>(blocks, partial, partial, attn_q, R, r, D, p.N_blocks, S, 0u, p.src_eps,
                                             part, red, tid, lane, sg, nsg, mix);
            float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0; s < S; ++s) {
                for (int j = 0; j < NE; ++j) ss[s] = fma(mix[s][j], mix[s][j], ss[s]);
            }
            ab_util::tg_reduce(ss, part, red, tid, lane, sg, nsg);
            for (uint s = 0; s < S; ++s) {
                const float inv = precise::rsqrt(red[s] / float(D) + p.eps);
                device const ushort* nw = (s == 0u) ? norm_w0 : ((s == 1u) ? norm_w1 : norm_w2);
                device ushort* ox = (s == 0u) ? out_xq : ((s == 1u) ? out_xk : out_xv);
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    if (c < D) {
                        const ushort bv = ab_util::f2bf(mix[s][j] * inv * ab_util::bf2f(nw[c]));
                        x_tg[(s * R + r) * D + c] = bv;
                        if (tgid == 0u && (p.flags & 16u) != 0u) ox[ulong(r) * D + c] = bv;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Stage B: stacked in_proj reading directly from x_tg (0 DRAM reads of x_norm!)
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;
    const uint b_r    = p.n_q;
    const uint b_gate = b_r + p.n_r;
    const uint b_sink = b_gate + p.n_gate;
    const uint b_k    = b_sink + p.n_sink;
    const uint b_v    = b_k + p.n_k;
    const uint b_kt   = b_v + p.n_v;
    const uint b_vt   = b_kt + p.n_kt;

    for (uint row = tgid * nsg + sg; row < n_total; row += ngrid * nsg) {
        uint x_stream = 0u;
        device ushort* Y = out_q;
        uint local_row = row, seg_rows = p.n_q;
        if (row < b_r) {
            x_stream = 0u; Y = out_q; local_row = row; seg_rows = p.n_q;
        } else if (row < b_gate) {
            x_stream = 0u; Y = out_r; local_row = row - b_r; seg_rows = p.n_r;
        } else if (row < b_sink) {
            x_stream = 0u; Y = out_gate; local_row = row - b_gate; seg_rows = p.n_gate;
        } else if (row < b_k) {
            x_stream = 0u; Y = out_sink; local_row = row - b_sink; seg_rows = p.n_sink;
        } else if (row < b_v) {
            x_stream = (S == 3u) ? 1u : 0u; Y = out_k; local_row = row - b_k; seg_rows = p.n_k;
        } else if (row < b_kt) {
            x_stream = (S == 3u) ? 2u : 0u; Y = out_v; local_row = row - b_v; seg_rows = p.n_v;
        } else if (row < b_vt) {
            x_stream = (S == 3u) ? 1u : 0u; Y = out_kt; local_row = row - b_kt; seg_rows = p.n_kt;
        } else {
            x_stream = (S == 3u) ? 2u : 0u; Y = out_vt; local_row = row - b_vt; seg_rows = p.n_vt;
        }

        float vals[4];
        ab_util::sg_dot_rows(p.quant_main, w_data, w_scales, 1.0f, n_total, row,
                             (threadgroup const ushort*)(x_tg + (x_stream * R) * D), D, R, D, lane, vals);
        if (lane == 0u) {
            for (uint r = 0; r < R; ++r) Y[ulong(r) * seg_rows + local_row] = ab_util::f2bf(vals[r]);
        }
    }
}

// Launch 1 fast path for split_sensitive == true (FP8_PerRow / NVFP4)
kernel void ink_visit_prep_inproj_split_fused(
    device const ushort* blocks     [[buffer(0)]],
    device const ushort* partial    [[buffer(1)]],
    device const float*  attn_q     [[buffer(2)]],
    device const ushort* norm_w0    [[buffer(3)]],
    device const ushort* norm_w1    [[buffer(4)]],
    device const ushort* norm_w2    [[buffer(5)]],
    device const uchar*  wm_data    [[buffer(6)]],
    device const uchar*  wm_scales  [[buffer(7)]],
    device const float*  wm_amax    [[buffer(8)]],
    device const uchar*  wr_data    [[buffer(9)]],
    device const uchar*  wr_scales  [[buffer(10)]],
    device const uchar*  ws_data    [[buffer(11)]],
    device const uchar*  ws_scales  [[buffer(12)]],
    device const uchar*  wt_data    [[buffer(13)]],
    device const uchar*  wt_scales  [[buffer(14)]],
    device ushort*       out_q      [[buffer(15)]],
    device ushort*       out_r      [[buffer(16)]],
    device ushort*       out_gate   [[buffer(17)]],
    device ushort*       out_sink   [[buffer(18)]],
    device ushort*       out_k      [[buffer(19)]],
    device ushort*       out_v      [[buffer(20)]],
    device ushort*       out_kt     [[buffer(21)]],
    device ushort*       out_vt     [[buffer(22)]],
    device ushort*       out_tap    [[buffer(23)]],
    device ushort*       out_xq     [[buffer(24)]],
    device ushort*       out_xk     [[buffer(25)]],
    device ushort*       out_xv     [[buffer(26)]],
    constant ab_util::VisitInProjParams& p [[buffer(27)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort x_tg[13824];
    threadgroup float part[32 * 32];
    threadgroup float red[32];
    constexpr int NE = 9;
    const uint R = p.T, D = p.D, S = p.S;

    for (uint r = 0; r < R; ++r) {
        if ((p.flags & 1u) != 0u) {
            float xv[NE];
            float ss = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float v = (c < D) ? ab_util::bf2f(partial[ulong(r) * D + c]) : 0.0f;
                xv[j] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) part[sg] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint q = 0; q < nsg; ++q) tot += part[q];
            const float inv = precise::rsqrt(tot / float(D) + p.eps);
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    const ushort bv = ab_util::f2bf(xv[j] * inv * ab_util::bf2f(norm_w0[c]));
                    x_tg[r * D + c] = bv;
                    if (tgid == 0u && (p.flags & 16u) != 0u) out_xq[ulong(r) * D + c] = bv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tgid == 0u && (p.flags & 2u) != 0u) {
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    if (c < D) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
                }
            }
            float mix[4][NE];
            ab_util::attnres_row_compute<NE>(blocks, partial, partial, attn_q, R, r, D, p.N_blocks, S, 0u, p.src_eps,
                                             part, red, tid, lane, sg, nsg, mix);
            float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0; s < S; ++s) {
                for (int j = 0; j < NE; ++j) ss[s] = fma(mix[s][j], mix[s][j], ss[s]);
            }
            ab_util::tg_reduce(ss, part, red, tid, lane, sg, nsg);
            for (uint s = 0; s < S; ++s) {
                const float inv = precise::rsqrt(red[s] / float(D) + p.eps);
                device const ushort* nw = (s == 0u) ? norm_w0 : ((s == 1u) ? norm_w1 : norm_w2);
                device ushort* ox = (s == 0u) ? out_xq : ((s == 1u) ? out_xk : out_xv);
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    if (c < D) {
                        const ushort bv = ab_util::f2bf(mix[s][j] * inv * ab_util::bf2f(nw[c]));
                        x_tg[(s * R + r) * D + c] = bv;
                        if (tgid == 0u && (p.flags & 16u) != 0u) ox[ulong(r) * D + c] = bv;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;
    const uint n_taps = ((p.flags & 4u) != 0u) ? (p.n_kt + p.n_vt) : 0u;
    const uint n_all = n_main + p.n_r + p.n_sink + n_taps;

    for (uint row = tgid * nsg + sg; row < n_all; row += ngrid * nsg) {
        device const uchar* wd = wm_data;
        device const uchar* ws = wm_scales;
        uint qkind = p.quant_main, nrows_w = n_main, wrow = row, x_stream = 0u;
        uint local_row = row, seg_rows = p.n_q;
        float gs = 1.0f;
        device ushort* Y = out_q;

        if (row < p.n_q) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(wm_amax[0], p.outer_denom);
            Y = out_q; local_row = row; seg_rows = p.n_q; x_stream = 0u;
        } else if (row < p.n_q + p.n_gate) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(((p.flags & 64u) != 0u) ? wm_amax[1] : wm_amax[0], p.outer_denom);
            Y = out_gate; local_row = row - p.n_q; seg_rows = p.n_gate; x_stream = 0u;
        } else if (row < p.n_q + p.n_gate + p.n_k) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(((p.flags & 64u) != 0u) ? wm_amax[2] : wm_amax[0], p.outer_denom);
            Y = out_k; local_row = row - p.n_q - p.n_gate; seg_rows = p.n_k; x_stream = (S == 3u) ? 1u : 0u;
        } else if (row < n_main) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(((p.flags & 64u) != 0u) ? wm_amax[3] : wm_amax[0], p.outer_denom);
            Y = out_v; local_row = row - p.n_q - p.n_gate - p.n_k; seg_rows = p.n_v; x_stream = (S == 3u) ? 2u : 0u;
        } else if (row < n_main + p.n_r) {
            wd = wr_data; ws = wr_scales; qkind = p.quant_r; nrows_w = p.n_r;
            wrow = row - n_main; local_row = wrow; seg_rows = p.n_r; Y = out_r; x_stream = 0u;
        } else if (row < n_main + p.n_r + p.n_sink) {
            wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;
            wrow = row - n_main - p.n_r; local_row = wrow; seg_rows = p.n_sink; Y = out_sink; x_stream = 0u;
        } else {
            wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = n_taps;
            wrow = row - n_main - p.n_r - p.n_sink;
            if (wrow < p.n_kt) {
                local_row = wrow; seg_rows = p.n_kt; Y = out_kt; x_stream = (S == 3u) ? 1u : 0u;
            } else {
                local_row = wrow - p.n_kt; seg_rows = p.n_vt; Y = out_vt; x_stream = (S == 3u) ? 2u : 0u;
            }
        }

        float vals[4];
        ab_util::sg_dot_rows(qkind, wd, ws, gs, nrows_w, wrow,
                             (threadgroup const ushort*)(x_tg + (x_stream * R) * D), D, R, D, lane, vals);
        if (lane == 0u) {
            for (uint r = 0; r < R; ++r) Y[ulong(r) * seg_rows + local_row] = ab_util::f2bf(vals[r]);
        }
    }
}

// ============================================================================
// 5. Standalone Multi-Row InProj (Stage B for looped / R>4 / prefill)
// ============================================================================
kernel void ink_in_proj_simt(
    device const ushort* x_q      [[buffer(0)]],
    device const ushort* x_k      [[buffer(1)]],
    device const ushort* x_v      [[buffer(2)]],
    device const uchar*  w_data   [[buffer(3)]],
    device const uchar*  w_scales [[buffer(4)]],
    device ushort*       out_q    [[buffer(5)]],
    device ushort*       out_r    [[buffer(6)]],
    device ushort*       out_gate [[buffer(7)]],
    device ushort*       out_sink [[buffer(8)]],
    device ushort*       out_k    [[buffer(9)]],
    device ushort*       out_v    [[buffer(10)]],
    device ushort*       out_kt   [[buffer(11)]],
    device ushort*       out_vt   [[buffer(12)]],
    constant ab_util::VisitInProjParams& p [[buffer(13)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint R = p.T, D = p.D;
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;
    const uint b_r    = p.n_q;
    const uint b_gate = b_r + p.n_r;
    const uint b_sink = b_gate + p.n_gate;
    const uint b_k    = b_sink + p.n_sink;
    const uint b_v    = b_k + p.n_k;
    const uint b_kt   = b_v + p.n_v;
    const uint b_vt   = b_kt + p.n_kt;

    const uint nsg = 8u;
    for (uint row = tgid * nsg + sg; row < n_total; row += ngrid * nsg) {
        device const ushort* xs = x_q;
        device ushort* Y = out_q;
        uint local_row = row, seg_rows = p.n_q;
        if (row < b_r) {
            xs = x_q; Y = out_q; local_row = row; seg_rows = p.n_q;
        } else if (row < b_gate) {
            xs = x_q; Y = out_r; local_row = row - b_r; seg_rows = p.n_r;
        } else if (row < b_sink) {
            xs = x_q; Y = out_gate; local_row = row - b_gate; seg_rows = p.n_gate;
        } else if (row < b_k) {
            xs = x_q; Y = out_sink; local_row = row - b_sink; seg_rows = p.n_sink;
        } else if (row < b_v) {
            xs = x_k; Y = out_k; local_row = row - b_k; seg_rows = p.n_k;
        } else if (row < b_kt) {
            xs = x_v; Y = out_v; local_row = row - b_v; seg_rows = p.n_v;
        } else if (row < b_vt) {
            xs = x_k; Y = out_kt; local_row = row - b_kt; seg_rows = p.n_kt;
        } else {
            xs = x_v; Y = out_vt; local_row = row - b_vt; seg_rows = p.n_vt;
        }
        for (uint r0 = 0; r0 < R; r0 += 4u) {
            const uint nr = min(4u, R - r0);
            float vals[4];
            ab_util::sg_dot_rows(p.quant_main, w_data, w_scales, 1.0f, n_total, row,
                                 xs + ulong(r0) * D, D, nr, D, lane, vals);
            if (lane == 0u) {
                for (uint r = 0; r < nr; ++r) Y[ulong(r0 + r) * seg_rows + local_row] = ab_util::f2bf(vals[r]);
            }
        }
    }
    (void)tid;
    (void)part;
}

kernel void ink_in_proj_split_simt(
    device const ushort* x_q       [[buffer(0)]],
    device const ushort* x_k       [[buffer(1)]],
    device const ushort* x_v       [[buffer(2)]],
    device const uchar*  wm_data   [[buffer(3)]],
    device const uchar*  wm_scales [[buffer(4)]],
    device const float*  wm_amax   [[buffer(5)]],
    device const uchar*  wr_data   [[buffer(6)]],
    device const uchar*  wr_scales [[buffer(7)]],
    device const uchar*  ws_data   [[buffer(8)]],
    device const uchar*  ws_scales [[buffer(9)]],
    device const uchar*  wt_data   [[buffer(10)]],
    device const uchar*  wt_scales [[buffer(11)]],
    device ushort*       out_q     [[buffer(12)]],
    device ushort*       out_r     [[buffer(13)]],
    device ushort*       out_gate  [[buffer(14)]],
    device ushort*       out_sink  [[buffer(15)]],
    device ushort*       out_k     [[buffer(16)]],
    device ushort*       out_v     [[buffer(17)]],
    device ushort*       out_kt    [[buffer(18)]],
    device ushort*       out_vt    [[buffer(19)]],
    constant ab_util::VisitInProjParams& p [[buffer(20)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint R = p.T, D = p.D;
    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;
    const uint n_taps = ((p.flags & 4u) != 0u) ? (p.n_kt + p.n_vt) : 0u;
    const uint n_all = n_main + p.n_r + p.n_sink + n_taps;

    const uint nsg = 8u;
    for (uint row = tgid * nsg + sg; row < n_all; row += ngrid * nsg) {
        device const uchar* wd = wm_data;
        device const uchar* ws = wm_scales;
        device const ushort* xs = x_q;
        uint qkind = p.quant_main, nrows_w = n_main, wrow = row;
        uint local_row = row, seg_rows = p.n_q;
        float gs = 1.0f;
        device ushort* Y = out_q;

        if (row < p.n_q) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(wm_amax[((p.flags & 128u) != 0u) ? row : 0u], p.outer_denom);
            Y = out_q; local_row = row; seg_rows = p.n_q; xs = x_q;
        } else if (row < p.n_q + p.n_gate) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(wm_amax[((p.flags & 128u) != 0u) ? row : (((p.flags & 64u) != 0u) ? 1u : 0u)], p.outer_denom);
            Y = out_gate; local_row = row - p.n_q; seg_rows = p.n_gate; xs = x_q;
        } else if (row < p.n_q + p.n_gate + p.n_k) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(wm_amax[((p.flags & 128u) != 0u) ? row : (((p.flags & 64u) != 0u) ? 2u : 0u)], p.outer_denom);
            Y = out_k; local_row = row - p.n_q - p.n_gate; seg_rows = p.n_k; xs = x_k;
        } else if (row < n_main) {
            if (p.quant_main == 1u || p.quant_main == 6u) gs = ab_util::nv_global_scale(wm_amax[((p.flags & 128u) != 0u) ? row : (((p.flags & 64u) != 0u) ? 3u : 0u)], p.outer_denom);
            Y = out_v; local_row = row - p.n_q - p.n_gate - p.n_k; seg_rows = p.n_v; xs = x_v;
        } else if (row < n_main + p.n_r) {
            wd = wr_data; ws = wr_scales; qkind = p.quant_r; nrows_w = p.n_r;
            wrow = row - n_main; local_row = wrow; seg_rows = p.n_r; Y = out_r; xs = x_q;
        } else if (row < n_main + p.n_r + p.n_sink) {
            wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;
            wrow = row - n_main - p.n_r; local_row = wrow; seg_rows = p.n_sink; Y = out_sink; xs = x_q;
        } else {
            wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = n_taps;
            wrow = row - n_main - p.n_r - p.n_sink;
            if (wrow < p.n_kt) {
                local_row = wrow; seg_rows = p.n_kt; Y = out_kt; xs = x_k;
            } else {
                local_row = wrow - p.n_kt; seg_rows = p.n_vt; Y = out_vt; xs = x_v;
            }
        }
        for (uint r0 = 0; r0 < R; r0 += 4u) {
            const uint nr = min(4u, R - r0);
            float vals[4];
            ab_util::sg_dot_rows(qkind, wd, ws, gs, nrows_w, wrow,
                                 xs + ulong(r0) * D, D, nr, D, lane, vals);
            if (lane == 0u) {
                for (uint r = 0; r < nr; ++r) Y[ulong(r0 + r) * seg_rows + local_row] = ab_util::f2bf(vals[r]);
            }
        }
    }
    (void)tid;
    (void)part;
}

// ============================================================================
// 5b. 500+ GB/s Compile-Time Specialized Zero-TG-SRAM 128-Thread InProj Kernels
//     Eliminates multi-quant register union -> identical <44 GPR footprint and
//     32/32 SGs/core (100% occupancy) + 0-bit identical R=1..16 vs `dense_proj.metal`!
// ============================================================================
template <int MB, uint Q_MAIN, int P = 2>
inline void in_proj_unified_fast_impl(
    device const ushort* x_q,
    device const ushort* x_k,
    device const ushort* x_v,
    device const uchar*  w_data,
    device const uchar*  w_scales,
    device const float*  w_amax,
    device ushort*       out_q,
    device ushort*       out_r,
    device ushort*       out_gate,
    device ushort*       out_sink,
    device ushort*       out_k,
    device ushort*       out_v,
    device ushort*       out_kt,
    device ushort*       out_vt,
    constant ab_util::VisitInProjParams& p,
    uint2 tg, uint sg, uint lane) {
    const uint m0 = tg.y * uint(MB);
    if (m0 >= p.T) return;
    const uint m_valid = min(uint(MB), p.T - m0);
    const uint K = p.D;
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;
    const uint b_r    = p.n_q;
    const uint b_gate = b_r + p.n_r;
    const uint b_sink = b_gate + p.n_gate;
    const uint b_k    = b_sink + p.n_sink;
    const uint b_v    = b_k + p.n_k;
    const uint b_kt   = b_v + p.n_v;
    const uint b_vt   = b_kt + p.n_kt;

    constexpr bool IS_NV = (Q_MAIN == 1u || Q_MAIN == 6u);
    const uint row0 = IS_NV ? (tg.x * 16u + sg * 4u + (lane / 8u))
                            : ((tg.x * 4u + sg) * uint(P));
    if (row0 >= n_total) return;

    device const ushort* xs = x_q;
    device ushort* Y = out_q;
    uint wbase = 0u, srow = row0, snrows = p.n_q;
    if (row0 < b_r)         { xs = x_q; Y = out_q;    wbase = 0u;     srow = row0;          snrows = p.n_q; }
    else if (row0 < b_gate) { xs = x_q; Y = out_r;    wbase = b_r;    srow = row0 - b_r;    snrows = p.n_r; }
    else if (row0 < b_sink) { xs = x_q; Y = out_gate; wbase = b_gate; srow = row0 - b_gate; snrows = p.n_gate; }
    else if (row0 < b_k)    { xs = x_q; Y = out_sink; wbase = b_sink; srow = row0 - b_sink; snrows = p.n_sink; }
    else if (row0 < b_v)    { xs = x_k; Y = out_k;    wbase = b_k;    srow = row0 - b_k;    snrows = p.n_k; }
    else if (row0 < b_kt)   { xs = x_v; Y = out_v;    wbase = b_v;    srow = row0 - b_v;    snrows = p.n_v; }
    else if (row0 < b_vt)   { xs = x_k; Y = out_kt;   wbase = b_kt;   srow = row0 - b_kt;   snrows = p.n_kt; }
    else                    { xs = x_v; Y = out_vt;   wbase = b_vt;   srow = row0 - b_vt;   snrows = p.n_vt; }

    device const ushort* X_m0 = xs + ulong(m0) * K;
    if constexpr (IS_NV) {
        const float gs = ab_util::nv_global_scale(w_amax[0], p.outer_denom);
        ab_util::dense_rows_nvfp4<MB, (P == 1)>(w_data, w_scales, gs, wbase, srow, snrows, X_m0, Y, K, m0, m_valid, lane,
                                      ((p.flags & 128u) != 0u) ? w_amax : nullptr, p.outer_denom);
        return;
    } else {
        (void)w_amax;
        float totals[P * MB];
        if constexpr (Q_MAIN == 0u) {
            ab_util::dense_rows32_bf16_p12<MB, false, P>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows,
                                                         X_m0, K, m_valid, lane, totals);
        } else if constexpr (Q_MAIN == 3u) {
            ab_util::dense_rows32_bf16_p12<MB, true, P>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows,
                                                        X_m0, K, m_valid, lane, totals);
        } else {
            ab_util::dense_rows32_fp8<MB, P>(w_data, (device const float*)w_scales, wbase, srow, snrows,
                                             X_m0, K, m_valid, lane, totals);
        }
        if (lane == 0u) {
            for (uint q = 0u; q < uint(P); ++q) {
                if (srow + q < snrows) {
                    for (uint m = 0u; m < m_valid; ++m) {
                        Y[ulong(m0 + m) * snrows + srow + q] = ab_util::f2bf(totals[q * MB + m]);
                    }
                }
            }
        }
    }
}

// Forward declarations of TG-SRAM R=1 GEMV row helpers (`P=4` on 128-thr standalone InProj = 6 TGs/core = 24 warps/core;
// `P=2` on 256-thr fused VisitPrep+InProj = 24 warps/core; `NR=1` zero-spill NVFP4!)
template <bool IS_P12, int P>
inline void tg_rows_bf16_p12_m1(device const uchar* w_bytes, device const uint* p12_aux,
                                uint total_nrows, uint wrow_base, uint seg_row0, uint seg_nrows,
                                threadgroup const ushort* x_tg, uint K, uint lane, thread float* out_totals) {
    static_assert(P == 2, "P == 2 specialized");
    const uint k8 = K / 8u;
    const bool w_a16 = ((ulong(w_bytes) & 15ul) == 0ul) && ((K & 7u) == 0u);
    ab_util::P12Row pr0, pr1;
    device const ushort* wb0 = nullptr;
    device const ushort* wb1 = nullptr;
    const uint gr0 = wrow_base + min(seg_row0 + 0u, seg_nrows - 1u);
    const uint gr1 = wrow_base + min(seg_row0 + 1u, seg_nrows - 1u);
    if constexpr (IS_P12) {
        pr0 = ab_util::p12_row(w_bytes, p12_aux, total_nrows, gr0, k8);
        pr1 = ab_util::p12_row(w_bytes, p12_aux, total_nrows, gr1, k8);
    } else {
        wb0 = ((device const ushort*)w_bytes) + ulong(gr0) * K;
        wb1 = ((device const ushort*)w_bytes) + ulong(gr1) * K;
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    constexpr uint U = 4u, BLOCK = 32u * U;
    const uint nblk = k8 / BLOCK;
    uint c = lane;
    for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
        uint4 xv[U];
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) xv[u] = ab_util::load_uint4_tg(x_tg, c + 32u * u);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) {
            const uint4 w0 = IS_P12 ? ab_util::p12_load(pr0, c + 32u * u) : ab_util::bf_load8(wb0 + (c + 32u * u) * 8u, w_a16);
            const uint4 w1 = IS_P12 ? ab_util::p12_load(pr1, c + 32u * u) : ab_util::bf_load8(wb1 + (c + 32u * u) * 8u, w_a16);
            acc0 += ab_util::dot8_u4(w0, xv[u]);
            acc1 += ab_util::dot8_u4(w1, xv[u]);
        }
    }
    for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
        const uint4 xv = ab_util::load_uint4_tg(x_tg, c);
        const uint4 w0 = IS_P12 ? ab_util::p12_load(pr0, c) : ab_util::bf_load8(wb0 + c * 8u, w_a16);
        const uint4 w1 = IS_P12 ? ab_util::p12_load(pr1, c) : ab_util::bf_load8(wb1 + c * 8u, w_a16);
        acc0 += ab_util::dot8_u4(w0, xv);
        acc1 += ab_util::dot8_u4(w1, xv);
    }
    out_totals[0] = simd_sum(acc0);
    out_totals[1] = simd_sum(acc1);
}

template <int P>
inline void tg_rows_fp8_m1(device const uchar* w_fp8, device const float* row_scales,
                           uint wrow_base, uint seg_row0, uint seg_nrows,
                           threadgroup const ushort* x_tg, uint K, uint lane, thread float* out_totals) {
    static_assert(P == 2, "P == 2 specialized");
    const uint k8 = K / 8u;
    const bool w_a8 = ((ulong(w_fp8) & 7ul) == 0ul) && ((K & 7u) == 0ul);
    const uint gr0 = wrow_base + min(seg_row0 + 0u, seg_nrows - 1u);
    const uint gr1 = wrow_base + min(seg_row0 + 1u, seg_nrows - 1u);
    device const uchar* wr0 = w_fp8 + ulong(gr0) * K;
    device const uchar* wr1 = w_fp8 + ulong(gr1) * K;
    uint nm0 = 0u, nm1 = 0u;
    float acc0 = 0.0f, acc1 = 0.0f;
    constexpr uint U = 3u, BLOCK = 32u * U;
    const uint nblk = k8 / BLOCK;
    uint c = lane;
    for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
        uint4 xv[U];
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) xv[u] = ab_util::load_uint4_tg(x_tg, c + 32u * u);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) {
            device const uchar* p0 = wr0 + (c + 32u * u) * 8u;
            device const uchar* p1 = wr1 + (c + 32u * u) * 8u;
            const uint2 w0 = w_a8 ? *(device const uint2*)p0 : uint2(*(device const packed_uint2*)p0);
            const uint2 w1 = w_a8 ? *(device const uint2*)p1 : uint2(*(device const packed_uint2*)p1);
            acc0 += ab_util::fp8_dot8_fast(w0, xv[u], nm0);
            acc1 += ab_util::fp8_dot8_fast(w1, xv[u], nm1);
        }
    }
    for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
        const uint4 xv = ab_util::load_uint4_tg(x_tg, c);
        device const uchar* p0 = wr0 + c * 8u;
        device const uchar* p1 = wr1 + c * 8u;
        const uint2 w0 = w_a8 ? *(device const uint2*)p0 : uint2(*(device const packed_uint2*)p0);
        const uint2 w1 = w_a8 ? *(device const uint2*)p1 : uint2(*(device const packed_uint2*)p1);
        acc0 += ab_util::fp8_dot8_fast(w0, xv, nm0);
        acc1 += ab_util::fp8_dot8_fast(w1, xv, nm1);
    }
    out_totals[0] = (simd_max(nm0 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc0) * (row_scales[gr0] * 256.0f));
    out_totals[1] = (simd_max(nm1 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc1) * (row_scales[gr1] * 256.0f));
}

inline void tg_rows_nvfp4_m1(device const uchar* w_nv, device const uchar* s_e4m3, float gs,
                             uint wrow_base, uint seg_row0, uint seg_nrows,
                             threadgroup const ushort* x_tg, device ushort* Y, uint K, uint lane,
                             device const float* row_amax = nullptr, float outer_denom = 2688.0f);

inline void inproj_load_x_tg_m1(device ushort* x_q, device ushort* x_k, device ushort* x_v,
                                device const float* y_ws, device const float* ss_ws,
                                device const ushort* nw0, device const ushort* nw1, device const ushort* nw2,
                                threadgroup ushort* x_tg, threadgroup float& inv_s,
                                uint K, uint S, uint flags, float eps,
                                uint st_raw, bool first_raw, uint tgid,
                                uint tid, uint sg, uint lane) {
    const uint st = (S == 1u) ? 0u : st_raw;
    device ushort* xs = (st == 0u) ? x_q : ((st == 1u) ? x_k : x_v);
    if ((flags & 256u) == 0u) {
        const bool x_a16 = ((ulong(xs) & 15ul) == 0ul);
        for (uint i = tid; i < (K >> 3u); i += 256u) {
            *(threadgroup uint4*)(x_tg + i * 8u) = ab_util::bf_load8(xs + i * 8u, x_a16);
        }
        return;
    }
    const uint ntx = (K + 31u) / 32u;
    if (sg == 0u) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ulong(st) * ntx + q];
        t = simd_sum(t);
        if (lane == 0u) inv_s = precise::rsqrt(t / float(K) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_s;
    device const float4*  yr4 = (device const float4*)(y_ws + ulong(st) * K);
    device const ushort*  nw  = (st == 0u) ? nw0 : ((st == 1u) ? nw1 : nw2);
    device const ushort4* nw4 = (device const ushort4*)nw;
    threadgroup ushort4*  xt4 = (threadgroup ushort4*)x_tg;
    const bool wx = ((flags & 16u) != 0u) && ((S == 1u) ? (tgid == 0u) : first_raw);
    const bool xo_a8 = ((ulong(xs) & 7ul) == 0ul);
    device ushort4* xo4 = (device ushort4*)xs;
    for (uint c4 = tid; c4 < (K >> 2u); c4 += 256u) {
        const float4  y4 = yr4[c4];
        const ushort4 w4 = nw4[c4];
        const ushort4 bv = ushort4(ab_util::f2bf(y4.x * inv * ab_util::bf2f(w4.x)),
                                   ab_util::f2bf(y4.y * inv * ab_util::bf2f(w4.y)),
                                   ab_util::f2bf(y4.z * inv * ab_util::bf2f(w4.z)),
                                   ab_util::f2bf(y4.w * inv * ab_util::bf2f(w4.w)));
        xt4[c4] = bv;
        if (wx) {
            if (xo_a8) {
                xo4[c4] = bv;
            } else {
                const uint base = c4 * 4u;
                xs[base + 0u] = bv.x; xs[base + 1u] = bv.y;
                xs[base + 2u] = bv.z; xs[base + 3u] = bv.w;
            }
        }
    }
}

#define DEFINE_INPROJ_M1_TG(NAME, Q_MAIN)                                                        \
kernel void NAME(device ushort*       x_q      [[buffer(0)]],                                    \
                 device ushort*       x_k      [[buffer(1)]],                                    \
                 device ushort*       x_v      [[buffer(2)]],                                    \
                 device const uchar*  w_data   [[buffer(3)]],                                    \
                 device const uchar*  w_scales [[buffer(4)]],                                    \
                 device const float*  w_amax   [[buffer(5)]],                                    \
                 device ushort*       out_q    [[buffer(6)]],                                    \
                 device ushort*       out_r    [[buffer(7)]],                                    \
                 device ushort*       out_gate [[buffer(8)]],                                    \
                 device ushort*       out_sink [[buffer(9)]],                                    \
                 device ushort*       out_k    [[buffer(10)]],                                   \
                 device ushort*       out_v    [[buffer(11)]],                                   \
                 device ushort*       out_kt   [[buffer(12)]],                                   \
                 device ushort*       out_vt   [[buffer(13)]],                                   \
                 device const float*  y_ws     [[buffer(14)]],                                   \
                 device const float*  ss_ws    [[buffer(15)]],                                   \
                 device const ushort* norm_w0  [[buffer(16)]],                                   \
                 device const ushort* norm_w1  [[buffer(17)]],                                   \
                 device const ushort* norm_w2  [[buffer(18)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(19)]],                          \
                 uint  tgid [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_position_in_threadgroup]],                                  \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup ushort x_tg[2304];                                                               \
    threadgroup float  inv_s;                                                                    \
    const uint K = p.D;                                                                          \
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;  \
    constexpr bool IS_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                       \
    constexpr uint ROWS_TG = IS_NV ? 32u : 16u;                                                  \
    const uint b_r = p.n_q, b_gate = b_r + p.n_r, b_sink = b_gate + p.n_gate;                    \
    const uint b_k = b_sink + p.n_sink, b_v = b_k + p.n_k, b_kt = b_v + p.n_v, b_vt = b_kt + p.n_kt; \
    const uint t_qg_rs = (b_k + ROWS_TG - 1u) / ROWS_TG;                                         \
    const uint t_k     = (p.n_k + ROWS_TG - 1u) / ROWS_TG;                                       \
    const uint t_v     = (p.n_v + ROWS_TG - 1u) / ROWS_TG;                                       \
    const uint t_kt    = (p.n_kt + ROWS_TG - 1u) / ROWS_TG;                                      \
    const uint t_vt    = (p.n_vt + ROWS_TG - 1u) / ROWS_TG;                                      \
    uint tx = tgid, st_raw = 0u, row0 = 0u, row_lim = b_k;                                       \
    bool first_raw = (tgid == 0u);                                                               \
    const uint local_r0 = IS_NV ? (sg * 4u + (lane / 8u)) : (sg * 2u);                           \
    if (tx < t_qg_rs) {                                                                          \
        st_raw = 0u; first_raw = (tgid == 0u); row0 = tx * ROWS_TG + local_r0; row_lim = b_k;    \
    } else if ((tx -= t_qg_rs) < t_k) {                                                          \
        st_raw = 1u; first_raw = (tx == 0u); row0 = b_k + tx * ROWS_TG + local_r0; row_lim = b_v; \
    } else if ((tx -= t_k) < t_v) {                                                              \
        st_raw = 2u; first_raw = (tx == 0u); row0 = b_v + tx * ROWS_TG + local_r0; row_lim = b_kt; \
    } else if ((tx -= t_v) < t_kt) {                                                             \
        st_raw = 1u; first_raw = (t_k == 0u && tx == 0u); row0 = b_kt + tx * ROWS_TG + local_r0; row_lim = b_vt; \
    } else if ((tx -= t_kt) < t_vt) {                                                            \
        st_raw = 2u; first_raw = (t_v == 0u && tx == 0u); row0 = b_vt + tx * ROWS_TG + local_r0; row_lim = n_total; \
    } else {                                                                                     \
        return;                                                                                  \
    }                                                                                            \
    inproj_load_x_tg_m1(x_q, x_k, x_v, y_ws, ss_ws, norm_w0, norm_w1, norm_w2,                   \
                        x_tg, inv_s, K, p.S, p.flags, p.eps, st_raw, first_raw, tgid, tid, sg, lane); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
    if (row0 >= row_lim) return;                                                                 \
    uint wbase = 0u, srow = row0, snrows = p.n_q;                                                \
    device ushort* Y = out_q;                                                                    \
    if (row0 < b_r)         { Y = out_q;    wbase = 0u;     srow = row0;          snrows = p.n_q; }    \
    else if (row0 < b_gate) { Y = out_r;    wbase = b_r;    srow = row0 - b_r;    snrows = p.n_r; }    \
    else if (row0 < b_sink) { Y = out_gate; wbase = b_gate; srow = row0 - b_gate; snrows = p.n_gate; } \
    else if (row0 < b_k)    { Y = out_sink; wbase = b_sink; srow = row0 - b_sink; snrows = p.n_sink; } \
    else if (row0 < b_v)    { Y = out_k;    wbase = b_k;    srow = row0 - b_k;    snrows = p.n_k; }    \
    else if (row0 < b_kt)   { Y = out_v;    wbase = b_v;    srow = row0 - b_v;    snrows = p.n_v; }    \
    else if (row0 < b_vt)   { Y = out_kt;   wbase = b_kt;   srow = row0 - b_kt;   snrows = p.n_kt; }   \
    else                    { Y = out_vt;   wbase = b_vt;   srow = row0 - b_vt;   snrows = p.n_vt; }   \
    if constexpr (IS_NV) {                                                                       \
        const float gs = ab_util::nv_global_scale(w_amax[0], p.outer_denom);                     \
        tg_rows_nvfp4_m1(w_data, w_scales, gs, wbase, srow, snrows, x_tg, Y, K, lane,            \
                         ((p.flags & 128u) != 0u) ? w_amax : nullptr, p.outer_denom);            \
    } else {                                                                                     \
        (void)w_amax;                                                                            \
        float totals[2];                                                                         \
        if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_m1<false, 2>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, lane, totals); \
        else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_m1<true, 2>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, lane, totals); \
        else tg_rows_fp8_m1<2>(w_data, (device const float*)w_scales, wbase, srow, snrows, x_tg, K, lane, totals); \
        if (lane == 0u) {                                                                        \
            for (uint q = 0u; q < 2u; ++q) {                                                     \
                if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);                   \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

#define DEFINE_INPROJ_FAST_P(NAME, MB, Q_MAIN, P_V)                                              \
kernel void NAME(device const ushort* x_q      [[buffer(0)]],                                    \
                 device const ushort* x_k      [[buffer(1)]],                                    \
                 device const ushort* x_v      [[buffer(2)]],                                    \
                 device const uchar*  w_data   [[buffer(3)]],                                    \
                 device const uchar*  w_scales [[buffer(4)]],                                    \
                 device const float*  w_amax   [[buffer(5)]],                                    \
                 device ushort*       out_q    [[buffer(6)]],                                    \
                 device ushort*       out_r    [[buffer(7)]],                                    \
                 device ushort*       out_gate [[buffer(8)]],                                    \
                 device ushort*       out_sink [[buffer(9)]],                                    \
                 device ushort*       out_k    [[buffer(10)]],                                   \
                 device ushort*       out_v    [[buffer(11)]],                                   \
                 device ushort*       out_kt   [[buffer(12)]],                                   \
                 device ushort*       out_vt   [[buffer(13)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(14)]],                          \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    in_proj_unified_fast_impl<MB, Q_MAIN, P_V>(x_q, x_k, x_v, w_data, w_scales, w_amax,          \
                                               out_q, out_r, out_gate, out_sink, out_k, out_v,   \
                                               out_kt, out_vt, p, tg, sg, lane);                 \
}

DEFINE_INPROJ_M1_TG(ink_in_proj_bf16_m1,  0u)
DEFINE_INPROJ_M1_TG(ink_in_proj_p12_m1,   3u)
DEFINE_INPROJ_M1_TG(ink_in_proj_fp8_m1,   4u)
DEFINE_INPROJ_M1_TG(ink_in_proj_nvfp4_m1, 6u)

DEFINE_INPROJ_FAST_P(ink_in_proj_bf16_m4,  4, 0u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_p12_m4,   4, 3u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_fp8_m4,   4, 4u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_nvfp4_m4, 4, 6u, 2)

DEFINE_INPROJ_FAST_P(ink_in_proj_bf16_m8,  8, 0u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_p12_m8,   8, 3u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_fp8_m8,   8, 4u, 2)
DEFINE_INPROJ_FAST_P(ink_in_proj_nvfp4_m8, 8, 6u, 2)

DEFINE_INPROJ_FAST_P(ink_in_proj_bf16_m8_v12,  8, 0u, 1)
DEFINE_INPROJ_FAST_P(ink_in_proj_p12_m8_v12,   8, 3u, 1)
DEFINE_INPROJ_FAST_P(ink_in_proj_fp8_m8_v12,   8, 4u, 1)
DEFINE_INPROJ_FAST_P(ink_in_proj_nvfp4_m8_v12, 8, 6u, 1)

template <int MB, uint Q_MAIN, int P = 2>
inline void in_proj_split_fast_impl(
    device const ushort* x_q,
    device const ushort* x_k,
    device const ushort* x_v,
    device const uchar*  wm_data,
    device const uchar*  wm_scales,
    device const float*  wm_amax,
    device const uchar*  wr_data,
    device const uchar*  wr_scales,
    device const uchar*  ws_data,
    device const uchar*  ws_scales,
    device const uchar*  wt_data,
    device const uchar*  wt_scales,
    device ushort*       out_q,
    device ushort*       out_r,
    device ushort*       out_gate,
    device ushort*       out_sink,
    device ushort*       out_k,
    device ushort*       out_v,
    device ushort*       out_kt,
    device ushort*       out_vt,
    constant ab_util::VisitInProjParams& p,
    uint2 tg, uint sg, uint lane) {
    const uint m0 = tg.y * uint(MB);
    if (m0 >= p.T) return;
    const uint m_valid = min(uint(MB), p.T - m0);
    const uint K = p.D;
    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;
    const bool is_full = (p.flags & 4u) != 0u;
    constexpr bool MAIN_NV = (Q_MAIN == 1u || Q_MAIN == 6u);
    constexpr uint RTG_P = 4u * uint(P);
    const uint t_main = MAIN_NV ? ((n_main + 15u) / 16u) : ((n_main + RTG_P - 1u) / RTG_P);
    const uint t_r    = (p.n_r    + RTG_P - 1u) / RTG_P;
    const uint t_sink = (p.n_sink + RTG_P - 1u) / RTG_P;
    const uint t_taps = is_full ? ((p.n_kt + p.n_vt + RTG_P - 1u) / RTG_P) : 0u;

    uint tx = tg.x;
    if (tx < t_main) {
        if constexpr (MAIN_NV) {
            const uint gr = tx * 16u + sg * 4u + (lane / 8u);
            if (gr >= n_main) return;
            uint sub_idx = 0u, wbase = 0u, srow = gr, snrows = p.n_q;
            device const ushort* xs = x_q;
            device ushort* Y = out_q;
            if (gr < p.n_q) {
                sub_idx = 0u; wbase = 0u; srow = gr; snrows = p.n_q; xs = x_q; Y = out_q;
            } else if (gr < p.n_q + p.n_gate) {
                sub_idx = 1u; wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; xs = x_q; Y = out_gate;
            } else if (gr < p.n_q + p.n_gate + p.n_k) {
                sub_idx = 2u; wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; xs = x_k; Y = out_k;
            } else {
                sub_idx = 3u; wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; xs = x_v; Y = out_v;
            }
            const uint ai = ((p.flags & 64u) != 0u) ? sub_idx : 0u;
            const float gs = ab_util::nv_global_scale(wm_amax[ai], p.outer_denom);
            ab_util::dense_rows_nvfp4<MB, (P == 1)>(wm_data, wm_scales, gs, wbase, srow, snrows,
                                          xs + ulong(m0) * K, Y, K, m0, m_valid, lane,
                                          ((p.flags & 128u) != 0u) ? wm_amax : nullptr, p.outer_denom);
            return;
        } else {
            (void)wm_amax;
            const uint gr = (tx * 4u + sg) * uint(P);
            if (gr >= n_main) return;
            uint wbase = 0u, srow = gr, snrows = p.n_q;
            device const ushort* xs = x_q;
            device ushort* Y = out_q;
            if (gr < p.n_q) {
                wbase = 0u; srow = gr; snrows = p.n_q; xs = x_q; Y = out_q;
            } else if (gr < p.n_q + p.n_gate) {
                wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; xs = x_q; Y = out_gate;
            } else if (gr < p.n_q + p.n_gate + p.n_k) {
                wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; xs = x_k; Y = out_k;
            } else {
                wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; xs = x_v; Y = out_v;
            }
            float totals[P * MB];
            device const ushort* X_m0 = xs + ulong(m0) * K;
            if constexpr (Q_MAIN == 0u) {
                ab_util::dense_rows32_bf16_p12<MB, false, P>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows,
                                                             X_m0, K, m_valid, lane, totals);
            } else if constexpr (Q_MAIN == 3u) {
                ab_util::dense_rows32_bf16_p12<MB, true, P>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows,
                                                            X_m0, K, m_valid, lane, totals);
            } else {
                ab_util::dense_rows32_fp8<MB, P>(wm_data, (device const float*)wm_scales, wbase, srow, snrows,
                                                 X_m0, K, m_valid, lane, totals);
            }
            if (lane == 0u) {
                for (uint q = 0u; q < uint(P); ++q) {
                    if (srow + q < snrows) {
                        for (uint m = 0u; m < m_valid; ++m) Y[ulong(m0 + m) * snrows + srow + q] = ab_util::f2bf(totals[q * MB + m]);
                    }
                }
            }
            return;
        }
    }

    tx -= t_main;
    device const uchar* wd = wr_data;
    device const uchar* ws = wr_scales;
    device const ushort* xs = x_q;
    device ushort* Y = out_r;
    uint qkind = p.quant_r, nrows_w = p.n_r, wbase = 0u, srow = 0u, snrows = p.n_r;

    if (tx < t_r) {
        srow = (tx * 4u + sg) * uint(P);
        if (srow >= p.n_r) return;
    } else if ((tx -= t_r) < t_sink) {
        wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;
        srow = (tx * 4u + sg) * uint(P); snrows = p.n_sink; Y = out_sink; xs = x_q;
        if (srow >= p.n_sink) return;
    } else if ((tx -= t_sink) < t_taps) {
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;
        const uint gr = (tx * 4u + sg) * uint(P);
        if (gr >= nrows_w) return;
        if (gr < p.n_kt) {
            wbase = 0u; srow = gr; snrows = p.n_kt; xs = x_k; Y = out_kt;
        } else {
            wbase = p.n_kt; srow = gr - p.n_kt; snrows = p.n_vt; xs = x_v; Y = out_vt;
        }
    } else {
        return;
    }

    float totals[P * MB];
    device const ushort* X_m0 = xs + ulong(m0) * K;
    if (qkind == 3u) {
        ab_util::dense_rows32_bf16_p12<MB, true, P>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows,
                                                    X_m0, K, m_valid, lane, totals);
    } else if (qkind == 0u) {
        ab_util::dense_rows32_bf16_p12<MB, false, P>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows,
                                                     X_m0, K, m_valid, lane, totals);
    } else {
        ab_util::dense_rows32_fp8<MB, P>(wd, (device const float*)ws, wbase, srow, snrows,
                                         X_m0, K, m_valid, lane, totals);
    }
    if (lane == 0u) {
        for (uint q = 0u; q < uint(P); ++q) {
            if (srow + q < snrows) {
                for (uint m = 0u; m < m_valid; ++m) Y[ulong(m0 + m) * snrows + srow + q] = ab_util::f2bf(totals[q * MB + m]);
            }
        }
    }
}

#define DEFINE_INPROJ_SPLIT_M1_TG(NAME, Q_MAIN)                                                  \
kernel void NAME(device ushort*       x_q       [[buffer(0)]],                                   \
                 device ushort*       x_k       [[buffer(1)]],                                   \
                 device ushort*       x_v       [[buffer(2)]],                                   \
                 device const uchar*  wm_data   [[buffer(3)]],                                   \
                 device const uchar*  wm_scales [[buffer(4)]],                                   \
                 device const float*  wm_amax   [[buffer(5)]],                                   \
                 device const uchar*  wr_data   [[buffer(6)]],                                   \
                 device const uchar*  wr_scales [[buffer(7)]],                                   \
                 device const uchar*  ws_data   [[buffer(8)]],                                   \
                 device const uchar*  ws_scales [[buffer(9)]],                                   \
                 device const uchar*  wt_data   [[buffer(10)]],                                  \
                 device const uchar*  wt_scales [[buffer(11)]],                                  \
                 device ushort*       out_q     [[buffer(12)]],                                  \
                 device ushort*       out_r     [[buffer(13)]],                                  \
                 device ushort*       out_gate  [[buffer(14)]],                                  \
                 device ushort*       out_sink  [[buffer(15)]],                                  \
                 device ushort*       out_k     [[buffer(16)]],                                  \
                 device ushort*       out_v     [[buffer(17)]],                                  \
                 device ushort*       out_kt    [[buffer(18)]],                                  \
                 device ushort*       out_vt    [[buffer(19)]],                                  \
                 device const float*  y_ws      [[buffer(20)]],                                  \
                 device const float*  ss_ws     [[buffer(21)]],                                  \
                 device const ushort* norm_w0   [[buffer(22)]],                                  \
                 device const ushort* norm_w1   [[buffer(23)]],                                  \
                 device const ushort* norm_w2   [[buffer(24)]],                                  \
                 constant ab_util::VisitInProjParams& p [[buffer(25)]],                          \
                 uint  tgid [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_position_in_threadgroup]],                                  \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup ushort x_tg[2304];                                                               \
    threadgroup float  inv_s;                                                                    \
    const uint K = p.D;                                                                          \
    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;                                        \
    const bool is_full = (p.flags & 4u) != 0u;                                                   \
    constexpr bool MAIN_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                     \
    constexpr uint MAIN_RTG = MAIN_NV ? 32u : 16u;                                               \
    const uint t_q    = p.n_q    / MAIN_RTG;                                                     \
    const uint t_gate = p.n_gate / MAIN_RTG;                                                     \
    const uint t_k    = p.n_k    / MAIN_RTG;                                                     \
    const uint t_v    = p.n_v    / MAIN_RTG;                                                     \
    const uint t_main = (n_main + MAIN_RTG - 1u) / MAIN_RTG;                                     \
    const uint t_r    = (p.n_r    + 15u) / 16u;                                                  \
    const uint t_sink = (p.n_sink + 15u) / 16u;                                                  \
    const uint t_kt   = is_full ? ((p.n_kt + 15u) / 16u) : 0u;                                   \
    const uint t_vt   = is_full ? ((p.n_vt + 15u) / 16u) : 0u;                                   \
    if (tgid >= t_main + t_r + t_sink + t_kt + t_vt) return;                                     \
    uint st_raw = 0u;                                                                            \
    bool first_raw = (tgid == 0u);                                                               \
    if (tgid >= t_q + t_gate && tgid < t_q + t_gate + t_k) {                                     \
        st_raw = 1u; first_raw = (tgid == t_q + t_gate);                                         \
    } else if (tgid >= t_q + t_gate + t_k && tgid < t_main) {                                    \
        st_raw = 2u; first_raw = (tgid == t_q + t_gate + t_k);                                   \
    } else if (tgid >= t_main && tgid < t_main + t_r + t_sink) {                                 \
        st_raw = 0u; first_raw = ((t_q + t_gate) == 0u && tgid == t_main);                       \
    } else if (tgid >= t_main + t_r + t_sink) {                                                  \
        const uint off_t = tgid - (t_main + t_r + t_sink);                                       \
        if (off_t < t_kt) { st_raw = 1u; first_raw = (t_k == 0u && off_t == 0u); }               \
        else              { st_raw = 2u; first_raw = (t_v == 0u && off_t == t_kt); }             \
    }                                                                                            \
    inproj_load_x_tg_m1(x_q, x_k, x_v, y_ws, ss_ws, norm_w0, norm_w1, norm_w2,                   \
                        x_tg, inv_s, K, p.S, p.flags, p.eps, st_raw, first_raw, tgid, tid, sg, lane); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                             \
    uint tx = tgid;                                                                              \
    if (tx < t_main) {                                                                           \
        if constexpr (MAIN_NV) {                                                                 \
            const uint gr = tx * 32u + sg * 4u + (lane / 8u);                                    \
            if (gr >= n_main) return;                                                            \
            uint sub_idx = 0u, wbase = 0u, srow = gr, snrows = p.n_q;                            \
            device ushort* Y = out_q;                                                            \
            if (gr < p.n_q) { sub_idx = 0u; wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }  \
            else if (gr < p.n_q + p.n_gate) { sub_idx = 1u; wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { sub_idx = 2u; wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { sub_idx = 3u; wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            const uint ai = ((p.flags & 64u) != 0u) ? sub_idx : 0u;                              \
            const float gs = ab_util::nv_global_scale(wm_amax[ai], p.outer_denom);               \
            tg_rows_nvfp4_m1(wm_data, wm_scales, gs, wbase, srow, snrows, x_tg, Y, K, lane,      \
                             ((p.flags & 128u) != 0u) ? wm_amax : nullptr, p.outer_denom);       \
            return;                                                                              \
        } else {                                                                                 \
            (void)wm_amax;                                                                       \
            const uint gr = (tx * 8u + sg) * 2u;                                                 \
            if (gr >= n_main) return;                                                            \
            uint wbase = 0u, srow = gr, snrows = p.n_q;                                          \
            device ushort* Y = out_q;                                                            \
            if (gr < p.n_q) { wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }                \
            else if (gr < p.n_q + p.n_gate) { wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            float totals[2];                                                                     \
            if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_m1<false, 2>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, lane, totals); \
            else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_m1<true, 2>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, lane, totals); \
            else tg_rows_fp8_m1<2>(wm_data, (device const float*)wm_scales, wbase, srow, snrows, x_tg, K, lane, totals); \
            if (lane == 0u) {                                                                    \
                for (uint q = 0u; q < 2u; ++q) {                                                 \
                    if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);               \
                }                                                                                \
            }                                                                                    \
            return;                                                                              \
        }                                                                                        \
    }                                                                                            \
    tx -= t_main;                                                                                \
    device const uchar* wd = wr_data;                                                            \
    device const uchar* ws = wr_scales;                                                          \
    uint qkind = p.quant_r, nrows_w = p.n_r, wbase = 0u, srow = 0u, snrows = p.n_r;              \
    device ushort* Y = out_r;                                                                    \
    if (tx < t_r) {                                                                              \
        srow = (tx * 8u + sg) * 2u;                                                              \
        if (srow >= p.n_r) return;                                                               \
    } else if ((tx -= t_r) < t_sink) {                                                           \
        wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;                  \
        srow = (tx * 8u + sg) * 2u; snrows = p.n_sink; Y = out_sink;                             \
        if (srow >= p.n_sink) return;                                                            \
    } else if ((tx -= t_sink) < t_kt) {                                                          \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;           \
        wbase = 0u; srow = (tx * 8u + sg) * 2u; snrows = p.n_kt; Y = out_kt;                     \
        if (srow >= p.n_kt) return;                                                              \
    } else if ((tx -= t_kt) < t_vt) {                                                            \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;           \
        wbase = p.n_kt; srow = (tx * 8u + sg) * 2u; snrows = p.n_vt; Y = out_vt;                 \
        if (srow >= p.n_vt) return;                                                              \
    } else {                                                                                     \
        return;                                                                                  \
    }                                                                                            \
    float totals[2];                                                                             \
    if (qkind == 3u) tg_rows_bf16_p12_m1<true, 2>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, lane, totals); \
    else if (qkind == 0u) tg_rows_bf16_p12_m1<false, 2>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, lane, totals); \
    else tg_rows_fp8_m1<2>(wd, (device const float*)ws, wbase, srow, snrows, x_tg, K, lane, totals); \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);                       \
        }                                                                                        \
    }                                                                                            \
}

#define DEFINE_INPROJ_SPLIT_FAST_P(NAME, MB, Q_MAIN, P_V)                                        \
kernel void NAME(device const ushort* x_q       [[buffer(0)]],                                   \
                 device const ushort* x_k       [[buffer(1)]],                                   \
                 device const ushort* x_v       [[buffer(2)]],                                   \
                 device const uchar*  wm_data   [[buffer(3)]],                                   \
                 device const uchar*  wm_scales [[buffer(4)]],                                   \
                 device const float*  wm_amax   [[buffer(5)]],                                   \
                 device const uchar*  wr_data   [[buffer(6)]],                                   \
                 device const uchar*  wr_scales [[buffer(7)]],                                   \
                 device const uchar*  ws_data   [[buffer(8)]],                                   \
                 device const uchar*  ws_scales [[buffer(9)]],                                   \
                 device const uchar*  wt_data   [[buffer(10)]],                                  \
                 device const uchar*  wt_scales [[buffer(11)]],                                  \
                 device ushort*       out_q     [[buffer(12)]],                                  \
                 device ushort*       out_r     [[buffer(13)]],                                  \
                 device ushort*       out_gate  [[buffer(14)]],                                  \
                 device ushort*       out_sink  [[buffer(15)]],                                  \
                 device ushort*       out_k     [[buffer(16)]],                                  \
                 device ushort*       out_v     [[buffer(17)]],                                  \
                 device ushort*       out_kt    [[buffer(18)]],                                  \
                 device ushort*       out_vt    [[buffer(19)]],                                  \
                 constant ab_util::VisitInProjParams& p [[buffer(20)]],                          \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    in_proj_split_fast_impl<MB, Q_MAIN, P_V>(x_q, x_k, x_v, wm_data, wm_scales, wm_amax,         \
                                             wr_data, wr_scales, ws_data, ws_scales,             \
                                             wt_data, wt_scales, out_q, out_r, out_gate, out_sink, \
                                             out_k, out_v, out_kt, out_vt, p, tg, sg, lane);     \
}

DEFINE_INPROJ_SPLIT_M1_TG(ink_in_proj_split_bf16_m1,  0u)
DEFINE_INPROJ_SPLIT_M1_TG(ink_in_proj_split_p12_m1,   3u)
DEFINE_INPROJ_SPLIT_M1_TG(ink_in_proj_split_fp8_m1,   4u)
DEFINE_INPROJ_SPLIT_M1_TG(ink_in_proj_split_nvfp4_m1, 6u)

DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_bf16_m4,  4, 0u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_p12_m4,   4, 3u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_fp8_m4,   4, 4u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_nvfp4_m4, 4, 6u, 2)

DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_bf16_m8,  8, 0u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_p12_m8,   8, 3u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_fp8_m8,   8, 4u, 2)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_nvfp4_m8, 8, 6u, 2)

DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_bf16_m8_v12,  8, 0u, 1)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_p12_m8_v12,   8, 3u, 1)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_fp8_m8_v12,   8, 4u, 1)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_nvfp4_m8_v12, 8, 6u, 1)

// ============================================================================
// 5c. 1-LAUNCH MACRO-FUSED BASE `VisitPrep + InProj` (`R == 1`, `!looped_pass`, `512` threads = `16` warps/TG!)
//     14.9 KB TG SRAM (`x_tg[3*2304]` + `part[30*8]` + `red[32]`) <= 16 KB -> 2 TGs/core = 100% 32/32 SG occupancy!
//     0-bit identical FP32 accumulation order vs `ink_visit_prep_norm` + `ink_in_proj_*_m1/m4/m8`!
// ============================================================================
inline void visit_prep_norm_512_m1(
    device const ushort* blocks,
    device const ushort* partial,
    device const float*  attn_q,
    device const ushort* norm_w0,
    device const ushort* norm_w1,
    device const ushort* norm_w2,
    device ushort*       out_xq,
    device ushort*       out_xk,
    device ushort*       out_xv,
    device ushort*       out_tap,
    threadgroup ushort*  x_tg,
    threadgroup float*   part,
    threadgroup float*   red,
    constant ab_util::VisitInProjParams& p,
    uint tgid, uint tid, uint lane, uint sg,
    uint only_q = 3u, bool write_this_x = false) {
    constexpr int NE = 9;
    const uint D = p.D, S = p.S;
    const bool do_wx     = ((only_q < 3u) ? write_this_x : (tgid == 0u)) && ((p.flags & 16u) != 0u);
    const bool write_tap = (tgid == 0u) && ((p.flags & 2u) != 0u);

    if ((p.flags & 1u) != 0u) {
        float ss = 0.0f;
        if (tid < 256u) {
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float v = (c < D) ? ab_util::bf2f(partial[c]) : 0.0f;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) part[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) {
            float tot = 0.0f;
            for (uint q = 0u; q < 8u; ++q) tot += part[q];
            const float inv = precise::rsqrt(tot / float(D) + p.eps);
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    const float v = ab_util::bf2f(partial[c]);
                    const ushort bv = ab_util::f2bf(v * inv * ab_util::bf2f(norm_w0[c]));
                    x_tg[c] = bv;
                    if (do_wx)     out_xq[c]  = bv;
                    if (write_tap) out_tap[c] = partial[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    if (write_tap && tid < 256u) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) out_tap[c] = partial[c];
        }
    }

    const uint NS   = p.N_blocks + 1u;
    const uint q_lo = (only_q < 3u) ? only_q : 0u;
    const uint nq   = (only_q < 3u) ? 1u : S;

    if (tid < 256u) {
        if (nq == 1u) {
            device const float* qr = attn_q + ulong(q_lo) * D;
            for (uint n = 0u; n < NS; ++n) {
                device const ushort* src = (n < p.N_blocks) ? (blocks + ulong(n) * D) : partial;
                float ss_n = 0.0f, dt_n = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                    ss_n = fma(x, x, ss_n);
                    dt_n = fma((c < D) ? qr[c] : 0.0f, x, dt_n);
                }
                const float s_ss = simd_sum(ss_n);
                const float s_dt = simd_sum(dt_n);
                if (lane == 0u) {
                    part[n * 8u + sg]        = s_ss;
                    part[(NS + n) * 8u + sg] = s_dt;
                }
            }
        } else {
            for (uint n = 0u; n < NS; ++n) {
                device const ushort* src = (n < p.N_blocks) ? (blocks + ulong(n) * D) : partial;
                float ss_n = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                    ss_n = fma(x, x, ss_n);
                    dt0  = fma((c < D) ? attn_q[c] : 0.0f, x, dt0);
                    if (nq > 1u) dt1 = fma((c < D) ? attn_q[D + c] : 0.0f, x, dt1);
                    if (nq > 2u) dt2 = fma((c < D) ? attn_q[2u * D + c] : 0.0f, x, dt2);
                }
                const float s_ss = simd_sum(ss_n);
                const float s0   = simd_sum(dt0);
                if (lane == 0u) {
                    part[n * 8u + sg]        = s_ss;
                    part[(NS + n) * 8u + sg] = s0;
                }
                if (nq > 1u) {
                    const float s1 = simd_sum(dt1);
                    if (lane == 0u) part[(2u * NS + n) * 8u + sg] = s1;
                }
                if (nq > 2u) {
                    const float s2 = simd_sum(dt2);
                    if (lane == 0u) part[(3u * NS + n) * 8u + sg] = s2;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint qi = lane / 8u;
        const uint n  = lane % 8u;
        const bool ok = (qi < nq) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0u; s < 8u; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + qi * NS + n;
            for (uint s = 0u; s < 8u; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + p.src_eps);
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(logit - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0u; qi < nq; ++qi) {
        const uint q_real = q_lo + qi;
        float m_reg[9];
        if (tid < 256u) {
            float coef[6];
            for (uint n = 0u; n < NS; ++n) coef[n] = red[qi * 8u + n];
            for (int j = 0; j < NE; ++j) m_reg[j] = 0.0f;
            for (uint n = 0u; n < NS; ++n) {
                device const ushort* src = (n < p.N_blocks) ? (blocks + ulong(n) * D) : partial;
                const float cn = coef[n];
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                    m_reg[j] = fma(cn, x, m_reg[j]);
                }
            }
            float ssq = 0.0f;
            for (int j = 0; j < NE; ++j) ssq = fma(m_reg[j], m_reg[j], ssq);
            const float sv = simd_sum(ssq);
            if (lane == 0u) part[sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {
            float tot = 0.0f;
            for (uint s = 0u; s < 8u; ++s) tot += part[s];
            const float inv = precise::rsqrt(tot / float(D) + p.eps);
            device const ushort* nw = (q_real == 0u) ? norm_w0 : ((q_real == 1u) ? norm_w1 : norm_w2);
            device ushort* ox       = (q_real == 0u) ? out_xq  : ((q_real == 1u) ? out_xk  : out_xv);
            threadgroup ushort* xt  = x_tg + qi * D;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    const ushort bv = ab_util::f2bf(m_reg[j] * inv * ab_util::bf2f(nw[c]));
                    xt[c] = bv;
                    if (do_wx) ox[c] = bv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void tg_rows_nvfp4_m1(device const uchar* w_nv, device const uchar* s_e4m3, float gs,
                             uint wrow_base, uint seg_row0, uint seg_nrows,
                             threadgroup const ushort* x_tg, device ushort* Y, uint K, uint lane,
                             device const float* row_amax, float outer_denom) {
    constexpr uint LG = 8u;
    const uint li = lane % LG;
    if (seg_row0 >= seg_nrows) return;
    const uint gr = wrow_base + seg_row0;
    device const uchar* wr = w_nv   + ulong(gr) * (K / 2u);
    device const uchar* br = s_e4m3 + ulong(gr) * (K / 16u);
    const bool w_a16  = ((ulong(wr) & 15ul) == 0ul) && ((K & 31u) == 0u);
    const bool s_even = ((ulong(br) & 1ul)  == 0ul) && ((K & 31u) == 0u);
    float acc = 0.0f;
    const uint nc32 = K / 32u;
    for (uint c = li; c < nc32; c += LG) {
        device const uchar* wp = wr + ulong(c) * 16ul;
        const uint4 w4 = w_a16
            ? *(device const uint4*)wp
            : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
        const ushort s16 = s_even
            ? *(device const ushort*)(br + 2u * c)
            : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
        const uint4 x0 = ab_util::load_uint4_tg(x_tg, 4u * c + 0u);
        const uint4 x1 = ab_util::load_uint4_tg(x_tg, 4u * c + 1u);
        const uint4 x2 = ab_util::load_uint4_tg(x_tg, 4u * c + 2u);
        const uint4 x3 = ab_util::load_uint4_tg(x_tg, 4u * c + 3u);
        acc = ab_util::nv_dense_dot16_u2(w4.xy, ab_util::nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc);
        acc = ab_util::nv_dense_dot16_u2(w4.zw, ab_util::nv_e4m3_scale(s16 >> 8),     x2, x3, acc);
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    if (li == 0u) {
        const float r_gs = (row_amax != nullptr)
            ? ab_util::nv_global_scale(row_amax[gr], outer_denom)
            : gs;
        Y[seg_row0] = ab_util::f2bf(acc * r_gs);
    }
}

#define DEFINE_VISIT_INPROJ_1L(NAME, Q_MAIN)                                                      \
kernel void NAME(device const ushort* blocks    [[buffer(0)]],                                    \
                 device const ushort* partial   [[buffer(1)]],                                    \
                 device const float*  attn_q    [[buffer(2)]],                                    \
                 device const ushort* norm_w0   [[buffer(3)]],                                    \
                 device const ushort* norm_w1   [[buffer(4)]],                                    \
                 device const ushort* norm_w2   [[buffer(5)]],                                    \
                 device const uchar*  w_data    [[buffer(6)]],                                    \
                 device const uchar*  w_scales  [[buffer(7)]],                                    \
                 device const float*  w_amax    [[buffer(8)]],                                    \
                 device ushort*       out_q     [[buffer(9)]],                                    \
                 device ushort*       out_r     [[buffer(10)]],                                   \
                 device ushort*       out_gate  [[buffer(11)]],                                   \
                 device ushort*       out_sink  [[buffer(12)]],                                   \
                 device ushort*       out_k     [[buffer(13)]],                                   \
                 device ushort*       out_v     [[buffer(14)]],                                   \
                 device ushort*       out_kt    [[buffer(15)]],                                   \
                 device ushort*       out_vt    [[buffer(16)]],                                   \
                 device ushort*       out_tap   [[buffer(17)]],                                   \
                 device ushort*       out_xq    [[buffer(18)]],                                   \
                 device ushort*       out_xk    [[buffer(19)]],                                   \
                 device ushort*       out_xv    [[buffer(20)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(21)]],                           \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort x_tg[2304];                                                                \
    threadgroup float  part[12 * 8];                                                              \
    threadgroup float  red[32];                                                                   \
    const uint K = p.D, S = p.S;                                                                  \
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;   \
    const uint b_r = p.n_q, b_gate = b_r + p.n_r, b_sink = b_gate + p.n_gate;                     \
    const uint b_k = b_sink + p.n_sink, b_v = b_k + p.n_k, b_kt = b_v + p.n_v, b_vt = b_kt + p.n_kt; \
    constexpr bool IS_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                        \
    constexpr uint ROWS_TG = IS_NV ? 32u : 16u;                                                   \
    const uint t_qg_rs = (b_k + ROWS_TG - 1u) / ROWS_TG;                                          \
    const uint t_k     = (p.n_k + ROWS_TG - 1u) / ROWS_TG;                                        \
    const uint t_v     = (p.n_v + ROWS_TG - 1u) / ROWS_TG;                                        \
    const uint t_kt    = (p.n_kt + ROWS_TG - 1u) / ROWS_TG;                                       \
    const uint t_vt    = (p.n_vt + ROWS_TG - 1u) / ROWS_TG;                                       \
    uint tx = tgid, need_s = 0u, row0 = 0u, row_lim = b_k;                                        \
    bool wx_this = (tgid == 0u);                                                                  \
    const uint local_r0 = IS_NV ? (sg * 4u + (lane / 8u)) : (sg * 2u);                            \
    if (tx < t_qg_rs) {                                                                           \
        need_s = 0u; row0 = tx * ROWS_TG + local_r0; row_lim = b_k;                               \
    } else if ((tx -= t_qg_rs) < t_k) {                                                           \
        need_s = (S == 3u) ? 1u : 0u; wx_this = (S == 3u) && (tx == 0u);                          \
        row0 = b_k + tx * ROWS_TG + local_r0; row_lim = b_v;                                      \
    } else if ((tx -= t_k) < t_v) {                                                               \
        need_s = (S == 3u) ? 2u : 0u; wx_this = (S == 3u) && (tx == 0u);                          \
        row0 = b_v + tx * ROWS_TG + local_r0; row_lim = b_kt;                                     \
    } else if ((tx -= t_v) < t_kt) {                                                              \
        need_s = (S == 3u) ? 1u : 0u;                                                             \
        row0 = b_kt + tx * ROWS_TG + local_r0; row_lim = b_vt;                                    \
    } else if ((tx -= t_kt) < t_vt) {                                                             \
        need_s = (S == 3u) ? 2u : 0u;                                                             \
        row0 = b_vt + tx * ROWS_TG + local_r0; row_lim = n_total;                                 \
    } else {                                                                                      \
        return;                                                                                   \
    }                                                                                             \
    visit_prep_norm_512_m1(blocks, partial, attn_q, norm_w0, norm_w1, norm_w2,                    \
                           out_xq, out_xk, out_xv, out_tap, x_tg, part, red, p,                   \
                           tgid, tid, lane, sg, need_s, wx_this);                                 \
    if (row0 >= row_lim) return;                                                                  \
    uint wbase = 0u, srow = row0, snrows = p.n_q;                                                 \
    device ushort* Y = out_q;                                                                     \
    if (row0 < b_r)         { Y = out_q;    wbase = 0u;     srow = row0;          snrows = p.n_q; }    \
    else if (row0 < b_gate) { Y = out_r;    wbase = b_r;    srow = row0 - b_r;    snrows = p.n_r; }    \
    else if (row0 < b_sink) { Y = out_gate; wbase = b_gate; srow = row0 - b_gate; snrows = p.n_gate; } \
    else if (row0 < b_k)    { Y = out_sink; wbase = b_sink; srow = row0 - b_sink; snrows = p.n_sink; } \
    else if (row0 < b_v)    { Y = out_k;    wbase = b_k;    srow = row0 - b_k;    snrows = p.n_k; }    \
    else if (row0 < b_kt)   { Y = out_v;    wbase = b_v;    srow = row0 - b_v;    snrows = p.n_v; }    \
    else if (row0 < b_vt)   { Y = out_kt;   wbase = b_kt;   srow = row0 - b_kt;   snrows = p.n_kt; }   \
    else                    { Y = out_vt;   wbase = b_vt;   srow = row0 - b_vt;   snrows = p.n_vt; }   \
    if constexpr (IS_NV) {                                                                        \
        const float gs = ab_util::nv_global_scale(w_amax[0], p.outer_denom);                      \
        tg_rows_nvfp4_m1(w_data, w_scales, gs, wbase, srow, snrows, x_tg, Y, K, lane,             \
                         ((p.flags & 128u) != 0u) ? w_amax : nullptr, p.outer_denom);             \
    } else {                                                                                      \
        (void)w_amax;                                                                             \
        float totals[2];                                                                          \
        if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_m1<false, 2>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, lane, totals); \
        else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_m1<true, 2>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, lane, totals); \
        else tg_rows_fp8_m1<2>(w_data, (device const float*)w_scales, wbase, srow, snrows, x_tg, K, lane, totals); \
        if (lane == 0u) {                                                                         \
            for (uint q = 0u; q < 2u; ++q) {                                                      \
                if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);                    \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
}

DEFINE_VISIT_INPROJ_1L(ink_visit_inproj_bf16_m1,  0u)
DEFINE_VISIT_INPROJ_1L(ink_visit_inproj_p12_m1,   3u)
DEFINE_VISIT_INPROJ_1L(ink_visit_inproj_fp8_m1,   4u)
DEFINE_VISIT_INPROJ_1L(ink_visit_inproj_nvfp4_m1, 6u)

#define DEFINE_VISIT_INPROJ_SPLIT_1L(NAME, Q_MAIN)                                                \
kernel void NAME(device const ushort* blocks    [[buffer(0)]],                                    \
                 device const ushort* partial   [[buffer(1)]],                                    \
                 device const float*  attn_q    [[buffer(2)]],                                    \
                 device const ushort* norm_w0   [[buffer(3)]],                                    \
                 device const ushort* norm_w1   [[buffer(4)]],                                    \
                 device const ushort* norm_w2   [[buffer(5)]],                                    \
                 device const uchar*  wm_data   [[buffer(6)]],                                    \
                 device const uchar*  wm_scales [[buffer(7)]],                                    \
                 device const float*  wm_amax   [[buffer(8)]],                                    \
                 device const uchar*  wr_data   [[buffer(9)]],                                    \
                 device const uchar*  wr_scales [[buffer(10)]],                                   \
                 device const uchar*  ws_data   [[buffer(11)]],                                   \
                 device const uchar*  ws_scales [[buffer(12)]],                                   \
                 device const uchar*  wt_data   [[buffer(13)]],                                   \
                 device const uchar*  wt_scales [[buffer(14)]],                                   \
                 device ushort*       out_q     [[buffer(15)]],                                   \
                 device ushort*       out_r     [[buffer(16)]],                                   \
                 device ushort*       out_gate  [[buffer(17)]],                                   \
                 device ushort*       out_sink  [[buffer(18)]],                                   \
                 device ushort*       out_k     [[buffer(19)]],                                   \
                 device ushort*       out_v     [[buffer(20)]],                                   \
                 device ushort*       out_kt    [[buffer(21)]],                                   \
                 device ushort*       out_vt    [[buffer(22)]],                                   \
                 device ushort*       out_tap   [[buffer(23)]],                                   \
                 device ushort*       out_xq    [[buffer(24)]],                                   \
                 device ushort*       out_xk    [[buffer(25)]],                                   \
                 device ushort*       out_xv    [[buffer(26)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(27)]],                           \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort x_tg[2304];                                                                \
    threadgroup float  part[12 * 8];                                                              \
    threadgroup float  red[32];                                                                   \
    const uint K = p.D, S = p.S;                                                                  \
    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;                                         \
    const bool is_full = (p.flags & 4u) != 0u;                                                    \
    constexpr bool MAIN_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                      \
    constexpr uint MAIN_RTG = MAIN_NV ? 32u : 16u;                                                \
    const uint t_q    = p.n_q    / MAIN_RTG;                                                      \
    const uint t_gate = p.n_gate / MAIN_RTG;                                                      \
    const uint t_k    = p.n_k    / MAIN_RTG;                                                      \
    const uint t_main = (n_main + MAIN_RTG - 1u) / MAIN_RTG;                                      \
    const uint t_r    = (p.n_r    + 15u) / 16u;                                                   \
    const uint t_sink = (p.n_sink + 15u) / 16u;                                                   \
    const uint t_kt   = is_full ? ((p.n_kt + 15u) / 16u) : 0u;                                    \
    const uint t_vt   = is_full ? ((p.n_vt + 15u) / 16u) : 0u;                                    \
    if (tgid >= t_main + t_r + t_sink + t_kt + t_vt) return;                                      \
    uint need_s = 0u;                                                                             \
    bool wx_this = (tgid == 0u);                                                                  \
    if (S == 3u) {                                                                                \
        if (tgid >= t_q + t_gate && tgid < t_q + t_gate + t_k) { need_s = 1u; wx_this = (tgid == t_q + t_gate); } \
        else if (tgid >= t_q + t_gate + t_k && tgid < t_main)  { need_s = 2u; wx_this = (tgid == t_q + t_gate + t_k); } \
        else if (tgid >= t_main + t_r + t_sink) {                                                 \
            need_s = ((tgid - (t_main + t_r + t_sink)) < t_kt) ? 1u : 2u;                         \
        }                                                                                         \
    }                                                                                             \
    visit_prep_norm_512_m1(blocks, partial, attn_q, norm_w0, norm_w1, norm_w2,                    \
                           out_xq, out_xk, out_xv, out_tap, x_tg, part, red, p,                   \
                           tgid, tid, lane, sg, need_s, wx_this);                                 \
    uint tx = tgid;                                                                               \
    if (tx < t_main) {                                                                            \
        if constexpr (MAIN_NV) {                                                                  \
            const uint gr = tx * 32u + sg * 4u + (lane / 8u);                                     \
            if (gr >= n_main) return;                                                             \
            uint sub_idx = 0u, wbase = 0u, srow = gr, snrows = p.n_q;                             \
            device ushort* Y = out_q;                                                             \
            if (gr < p.n_q) { sub_idx = 0u; wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }   \
            else if (gr < p.n_q + p.n_gate) { sub_idx = 1u; wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { sub_idx = 2u; wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { sub_idx = 3u; wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            const uint ai = ((p.flags & 64u) != 0u) ? sub_idx : 0u;                               \
            const float gs = ab_util::nv_global_scale(wm_amax[ai], p.outer_denom);                \
            tg_rows_nvfp4_m1(wm_data, wm_scales, gs, wbase, srow, snrows, x_tg, Y, K, lane,       \
                             ((p.flags & 128u) != 0u) ? wm_amax : nullptr, p.outer_denom);        \
            return;                                                                               \
        } else {                                                                                  \
            (void)wm_amax;                                                                        \
            const uint gr = (tx * 8u + sg) * 2u;                                                  \
            if (gr >= n_main) return;                                                             \
            uint wbase = 0u, srow = gr, snrows = p.n_q;                                           \
            device ushort* Y = out_q;                                                             \
            if (gr < p.n_q) { wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }                 \
            else if (gr < p.n_q + p.n_gate) { wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            float totals[2];                                                                      \
            if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_m1<false, 2>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, lane, totals); \
            else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_m1<true, 2>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, lane, totals); \
            else tg_rows_fp8_m1<2>(wm_data, (device const float*)wm_scales, wbase, srow, snrows, x_tg, K, lane, totals); \
            if (lane == 0u) {                                                                     \
                for (uint q = 0u; q < 2u; ++q) {                                                  \
                    if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);                \
                }                                                                                 \
            }                                                                                     \
            return;                                                                               \
        }                                                                                         \
    }                                                                                             \
    tx -= t_main;                                                                                 \
    device const uchar* wd = wr_data;                                                             \
    device const uchar* ws = wr_scales;                                                           \
    uint qkind = p.quant_r, nrows_w = p.n_r, wbase = 0u, srow = 0u, snrows = p.n_r;               \
    device ushort* Y = out_r;                                                                     \
    if (tx < t_r) {                                                                               \
        srow = (tx * 8u + sg) * 2u;                                                               \
        if (srow >= p.n_r) return;                                                                \
    } else if ((tx -= t_r) < t_sink) {                                                            \
        wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;                   \
        srow = (tx * 8u + sg) * 2u; snrows = p.n_sink; Y = out_sink;                              \
        if (srow >= p.n_sink) return;                                                             \
    } else if ((tx -= t_sink) < t_kt) {                                                           \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;            \
        wbase = 0u; srow = (tx * 8u + sg) * 2u; snrows = p.n_kt; Y = out_kt;                      \
        if (srow >= p.n_kt) return;                                                               \
    } else if ((tx -= t_kt) < t_vt) {                                                             \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;            \
        wbase = p.n_kt; srow = (tx * 8u + sg) * 2u; snrows = p.n_vt; Y = out_vt;                  \
        if (srow >= p.n_vt) return;                                                               \
    } else {                                                                                      \
        return;                                                                                   \
    }                                                                                             \
    float totals[2];                                                                              \
    if (qkind == 3u) tg_rows_bf16_p12_m1<true, 2>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, lane, totals); \
    else if (qkind == 0u) tg_rows_bf16_p12_m1<false, 2>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, lane, totals); \
    else tg_rows_fp8_m1<2>(wd, (device const float*)ws, wbase, srow, snrows, x_tg, K, lane, totals); \
    if (lane == 0u) {                                                                             \
        for (uint q = 0u; q < 2u; ++q) {                                                          \
            if (srow + q < snrows) Y[srow + q] = ab_util::f2bf(totals[q]);                        \
        }                                                                                         \
    }                                                                                             \
}

DEFINE_VISIT_INPROJ_SPLIT_1L(ink_visit_inproj_split_bf16_m1,  0u)
DEFINE_VISIT_INPROJ_SPLIT_1L(ink_visit_inproj_split_p12_m1,   3u)
DEFINE_VISIT_INPROJ_SPLIT_1L(ink_visit_inproj_split_fp8_m1,   4u)
DEFINE_VISIT_INPROJ_SPLIT_1L(ink_visit_inproj_split_nvfp4_m1, 6u)

// Range-guarded BF16 -> FP16 (`half`) activation cast with per-row dynamic scale (`row_s = (amax > 32768) ? amax / 32768 : 1.0`).
// Guarantees lossless `half` for normal activations AND zero saturation/Inf/NaN even for huge (>65504) synthetic inputs!
// Grid: (M, S_streams, 1), 256 threads/TG.
kernel void ink_cast_bf16_to_half_guarded(
    device const ushort* x0_bf16 [[buffer(0)]],
    device const ushort* x1_bf16 [[buffer(1)]],
    device const ushort* x2_bf16 [[buffer(2)]],
    device half*         h0_out  [[buffer(3)]],
    device half*         h1_out  [[buffer(4)]],
    device half*         h2_out  [[buffer(5)]],
    device float*        row_sc  [[buffer(6)]], // [S_streams, M]
    constant ab_util::VisitInProjParams& p [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint m = tg.x, s = tg.y;
    const uint M = p.T, D = p.D;
    if (m >= M || s >= p.S) return;
    device const ushort* src = ((s == 0u) ? x0_bf16 : ((s == 1u) ? x1_bf16 : x2_bf16)) + ulong(m) * D;
    device half* dst         = ((s == 0u) ? h0_out  : ((s == 1u) ? h1_out  : h2_out))  + ulong(m) * D;

    threadgroup float smax[8];
    float amax = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        amax = max(amax, fabs(ab_util::bf2f(src[c])));
    }
    amax = simd_max(amax);
    if (lane == 0u) smax[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? smax[lane] : 0.0f;
        const float gm = simd_max(v);
        if (lane == 0u) {
            // Exact power-of-2 exponent normalization (`gm * inv_sc` in `[8192, 16384)`):
            // 0 ULP mantissa rounding AND preserves full 7-bit BF16 mantissa down to `gm * 2^-27` (no FP16 subnormal loss)!
            float sc = 1.0f, inv = 1.0f;
            if (gm > 1.0e-30f) {
                const float p2 = as_type<float>(as_type<uint>(gm) & 0x7F800000u);
                sc  = p2 * (1.0f / 8192.0f);
                inv = precise::divide(8192.0f, p2);
            }
            smax[0] = sc;
            smax[1] = inv;
            row_sc[ulong(s) * M + m] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smax[1];
    for (uint c = tid; c < D; c += 256u) {
        const float v = clamp(ab_util::bf2f(src[c]) * inv_sc, -65504.0f, 65504.0f);
        dst[c] = half(v);
    }
}

// NAX matmul2d unified InProj for BF16 or P12 (`BM = 64` prefill and `BM = 16` B=8..31 continuous batching!).
template <int BM>
inline void in_proj_nax_unified_impl(
    device bfloat*      x_q,
    device bfloat*      x_k,
    device bfloat*      x_v,
    device const uchar* w_data,
    device const uchar* w_scales,
    device bfloat*      out_q,
    device bfloat*      out_r,
    device bfloat*      out_gate,
    device bfloat*      out_sink,
    device bfloat*      out_k,
    device bfloat*      out_v,
    device bfloat*      out_kt,
    device bfloat*      out_vt,
    constant ab_util::VisitInProjParams& p,
    threadgroup bfloat* w_tile,
    uint2 tg, uint tid, uint sg) {
    const int M = int(p.T), K = int(p.D);
    constexpr int BN = 64, BK = 32;
    const uint m0 = tg.y * uint(BM);
    if (int(m0) >= M) return;

    const uint t_q    = (p.n_q    + 63u) / 64u;
    const uint t_r    = (p.n_r    + 63u) / 64u;
    const uint t_gate = (p.n_gate + 63u) / 64u;
    const uint t_sink = (p.n_sink + 63u) / 64u;
    const uint t_k    = (p.n_k    + 63u) / 64u;
    const uint t_v    = (p.n_v    + 63u) / 64u;
    const uint t_kt   = (p.n_kt   + 63u) / 64u;

    uint tx = tg.x;
    device bfloat* xs = x_q;
    device bfloat* Y = out_q;
    uint w_row0 = 0u, seg_rows = p.n_q, n0_seg = 0u;
    if (tx < t_q) {
        xs = x_q; Y = out_q; w_row0 = 0u; seg_rows = p.n_q; n0_seg = tx * 64u;
    } else if ((tx -= t_q) < t_r) {
        xs = x_q; Y = out_r; w_row0 = p.n_q; seg_rows = p.n_r; n0_seg = tx * 64u;
    } else if ((tx -= t_r) < t_gate) {
        xs = x_q; Y = out_gate; w_row0 = p.n_q + p.n_r; seg_rows = p.n_gate; n0_seg = tx * 64u;
    } else if ((tx -= t_gate) < t_sink) {
        xs = x_q; Y = out_sink; w_row0 = p.n_q + p.n_r + p.n_gate; seg_rows = p.n_sink; n0_seg = tx * 64u;
    } else if ((tx -= t_sink) < t_k) {
        xs = x_k; Y = out_k; w_row0 = p.n_q + p.n_r + p.n_gate + p.n_sink; seg_rows = p.n_k; n0_seg = tx * 64u;
    } else if ((tx -= t_k) < t_v) {
        xs = x_v; Y = out_v; w_row0 = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k; seg_rows = p.n_v; n0_seg = tx * 64u;
    } else if ((tx -= t_v) < t_kt) {
        xs = x_k; Y = out_kt; w_row0 = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v; seg_rows = p.n_kt; n0_seg = tx * 64u;
    } else {
        tx -= t_kt;
        xs = x_v; Y = out_vt; w_row0 = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt; seg_rows = p.n_vt; n0_seg = tx * 64u;
    }
    if (n0_seg >= seg_rows) return;

    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;
    if (p.quant_main == 0u) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(xs, dextents<int, 2>(K, M));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tW((device bfloat*)w_data + ulong(w_row0) * ulong(K), dextents<int, 2>(K, int(seg_rows)));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(Y, dextents<int, 2>(int(seg_rows), M));
        if constexpr (BM == 64) {
            constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;
            if (int(m0) + 64 <= M && int(n0_seg) + 64 <= int(seg_rows)) {
                auto sA = tA.template slice<dynamic_extent, 64>(0, int(m0));
                auto sW = tW.template slice<dynamic_extent, 64>(0, int(n0_seg));
                auto sC = tC.template slice<64, 64>(int(n0_seg), int(m0));
                op.run(sA, sW, sC);
            } else {
                auto sA = tA.slice(0, int(m0));
                auto sW = tW.slice(0, int(n0_seg));
                auto sC = tC.slice(int(n0_seg), int(m0));
                op.run(sA, sW, sC);
            }
        } else {
            const int sc = int(sg) * 16;
            if (int(n0_seg) + sc < int(seg_rows)) {
                constexpr auto desc = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
                matmul2d<desc, execution_simdgroup> op;
                auto sA = tA.slice(0, int(m0));
                auto sW = tW.slice(0, int(n0_seg) + sc);
                auto sC = tC.slice(int(n0_seg) + sc, int(m0));
                op.run(sA, sW, sC);
            }
        }
        return;
    }

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(xs, dextents<int, 2>(K, M));
    const uint k8 = uint(K) / 8u;
    const uint n_valid = min(uint(BN), seg_rows - n0_seg);
    const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, cin = tid & 3u;
    ab_util::P12Row pr0, pr1;
    if (lr0 < n_valid) pr0 = ab_util::p12_row(w_data, (device const uint*)w_scales, n_total, w_row0 + n0_seg + lr0, k8);
    if (lr1 < n_valid) pr1 = ab_util::p12_row(w_data, (device const uint*)w_scales, n_total, w_row0 + n0_seg + lr1, k8);

    if constexpr (BM == 64) {
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tW(w_tile, dextents<int, 2>(BK + 8, BN));
        constexpr auto desc_k = matmul2d_descriptor(64, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroups<4>> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, 64>(0, 0)), decltype(tW.template slice<BK, BN>(0, 0)), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        for (int k0 = 0; k0 < K; k0 += BK) {
            const uint cb = uint(k0 / 8) + cin;
            *(threadgroup uint4*)(w_tile + lr0 * (BK + 8) + cin * 8u) = (lr0 < n_valid) ? ab_util::p12_load(pr0, cb) : uint4(0u);
            *(threadgroup uint4*)(w_tile + lr1 * (BK + 8) + cin * 8u) = (lr1 < n_valid) ? ab_util::p12_load(pr1, cb) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice(k0, int(m0));
            auto sW = tW.template slice<BK, BN>(0, 0);
            op.run(sA, sW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const int gm = int(m0) + idx[1], gn = int(n0_seg) + idx[0];
                if (gm < M && gn < int(seg_rows)) Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i]);
            }
        }
    } else {
        const int sc = int(sg) * 16;
        using ext_b = extents<int, BK, 16>;
        using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
        constexpr auto desc_k = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroup> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), ten_b, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        array<int, 2> st = {1, BK + 8};
        ten_b tB(w_tile + uint(sc * (BK + 8)), ext_b(), st);
        for (int k0 = 0; k0 < K; k0 += BK) {
            const uint cb = uint(k0 / 8) + cin;
            *(threadgroup uint4*)(w_tile + lr0 * (BK + 8) + cin * 8u) = (lr0 < n_valid) ? ab_util::p12_load(pr0, cb) : uint4(0u);
            *(threadgroup uint4*)(w_tile + lr1 * (BK + 8) + cin * 8u) = (lr1 < n_valid) ? ab_util::p12_load(pr1, cb) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(n0_seg) + sc < int(seg_rows)) {
                auto sA = tA.slice(k0, int(m0));
                op.run(sA, tB, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(n0_seg) + sc < int(seg_rows)) {
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const int gm = int(m0) + idx[1], gn = int(n0_seg) + sc + idx[0];
                    if (gm < M && gn < int(seg_rows)) Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i]);
                }
            }
        }
    }
}

kernel void ink_in_proj_nax(
    device bfloat*      x_q      [[buffer(0)]],
    device bfloat*      x_k      [[buffer(1)]],
    device bfloat*      x_v      [[buffer(2)]],
    device const uchar* w_data   [[buffer(3)]],
    device const uchar* w_scales [[buffer(4)]],
    device bfloat*      out_q    [[buffer(5)]],
    device bfloat*      out_r    [[buffer(6)]],
    device bfloat*      out_gate [[buffer(7)]],
    device bfloat*      out_sink [[buffer(8)]],
    device bfloat*      out_k    [[buffer(9)]],
    device bfloat*      out_v    [[buffer(10)]],
    device bfloat*      out_kt   [[buffer(11)]],
    device bfloat*      out_vt   [[buffer(12)]],
    constant ab_util::VisitInProjParams& p [[buffer(13)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat w_tile[64 * 40];
    in_proj_nax_unified_impl<64>(x_q, x_k, x_v, w_data, w_scales, out_q, out_r, out_gate, out_sink,
                                 out_k, out_v, out_kt, out_vt, p, w_tile, tg, tid, sg);
}

kernel void ink_in_proj_nax_bm16(
    device bfloat*      x_q      [[buffer(0)]],
    device bfloat*      x_k      [[buffer(1)]],
    device bfloat*      x_v      [[buffer(2)]],
    device const uchar* w_data   [[buffer(3)]],
    device const uchar* w_scales [[buffer(4)]],
    device bfloat*      out_q    [[buffer(5)]],
    device bfloat*      out_r    [[buffer(6)]],
    device bfloat*      out_gate [[buffer(7)]],
    device bfloat*      out_sink [[buffer(8)]],
    device bfloat*      out_k    [[buffer(9)]],
    device bfloat*      out_v    [[buffer(10)]],
    device bfloat*      out_kt   [[buffer(11)]],
    device bfloat*      out_vt   [[buffer(12)]],
    constant ab_util::VisitInProjParams& p [[buffer(13)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat w_tile[64 * 40];
    in_proj_nax_unified_impl<16>(x_q, x_k, x_v, w_data, w_scales, out_q, out_r, out_gate, out_sink,
                                 out_k, out_v, out_kt, out_vt, p, w_tile, tg, tid, sg);
}

// Native Range-Guarded `half × fp8_e4m3` / `half × half (lossless NVFP4 e2m1*e4m3)` NAX Split InProj (`BM = 64` & `BM = 16`!).
inline half ab_nv_e4m3_h(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<half>(ushort(0x7E00u));
    return as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)));
}

inline half2 ab_nv_e2m1_h2(uint t) {
    return as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
}

template <int BM>
inline void in_proj_split_nax_half_impl(
    device bfloat*       x_q,
    device bfloat*       x_k,
    device bfloat*       x_v,
    device half*         h_q,
    device half*         h_k,
    device half*         h_v,
    device const float*  x_row_sc,
    device uchar*        wm_data,
    device const uchar*  wm_scales,
    device const float*  wm_amax,
    device uchar*        wr_data,
    device const uchar*  wr_scales,
    device uchar*        ws_data,
    device const uchar*  ws_scales,
    device uchar*        wt_data,
    device const uchar*  wt_scales,
    device bfloat*       out_q,
    device bfloat*       out_r,
    device bfloat*       out_gate,
    device bfloat*       out_sink,
    device bfloat*       out_k,
    device bfloat*       out_v,
    device bfloat*       out_kt,
    device bfloat*       out_vt,
    constant ab_util::VisitInProjParams& p,
    threadgroup ushort*  w_raw_tile, // 64 * 40 * 2 B = 5,120 B (aliased as half or bfloat!)
    uint2 tg, uint tid, uint sg) {
    const int M = int(p.T), K = int(p.D);
    constexpr int BN = 64, BK = 32, LD = 40;
    const uint m0 = tg.y * uint(BM);
    if (int(m0) >= M) return;

    const uint t_q    = (p.n_q    + 63u) / 64u;
    const uint t_gate = (p.n_gate + 63u) / 64u;
    const uint t_k    = (p.n_k    + 63u) / 64u;
    const uint t_v    = (p.n_v    + 63u) / 64u;
    const uint t_r    = (p.n_r    + 63u) / 64u;
    const uint t_sink = (p.n_sink + 63u) / 64u;
    const uint t_kt   = (p.n_kt   + 63u) / 64u;

    uint tx = tg.x;
    device bfloat* xs_bf = x_q;
    device half*   xs_hf = h_q;
    uint x_sidx = 0u;
    device bfloat* Y = out_q;
    device uchar*  wd = wm_data;
    device const uchar* ws = wm_scales;
    uint qkind = p.quant_main;
    uint w_row0 = 0u, seg_rows = p.n_q, n0_seg = 0u;
    uint nrows_w = p.n_q + p.n_gate + p.n_k + p.n_v;
    float amax_val = (p.quant_main == 1u || p.quant_main == 6u) ? wm_amax[0] : 1.0f;
    const bool s3 = (p.S == 3u);

    if (tx < t_q) {
        xs_bf = x_q; xs_hf = h_q; x_sidx = 0u; Y = out_q; w_row0 = 0u; seg_rows = p.n_q; n0_seg = tx * 64u;
    } else if ((tx -= t_q) < t_gate) {
        xs_bf = x_q; xs_hf = h_q; x_sidx = 0u; Y = out_gate; w_row0 = p.n_q; seg_rows = p.n_gate; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[1];
    } else if ((tx -= t_gate) < t_k) {
        xs_bf = x_k; xs_hf = h_k; x_sidx = s3 ? 1u : 0u; Y = out_k; w_row0 = p.n_q + p.n_gate; seg_rows = p.n_k; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[2];
    } else if ((tx -= t_k) < t_v) {
        xs_bf = x_v; xs_hf = h_v; x_sidx = s3 ? 2u : 0u; Y = out_v; w_row0 = p.n_q + p.n_gate + p.n_k; seg_rows = p.n_v; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[3];
    } else if ((tx -= t_v) < t_r) {
        xs_bf = x_q; xs_hf = h_q; x_sidx = 0u; Y = out_r; wd = wr_data; ws = wr_scales; qkind = p.quant_r;
        w_row0 = 0u; seg_rows = p.n_r; nrows_w = p.n_r; n0_seg = tx * 64u;
    } else if ((tx -= t_r) < t_sink) {
        xs_bf = x_q; xs_hf = h_q; x_sidx = 0u; Y = out_sink; wd = ws_data; ws = ws_scales; qkind = p.quant_sink;
        w_row0 = 0u; seg_rows = p.n_sink; nrows_w = p.n_sink; n0_seg = tx * 64u;
    } else if ((tx -= t_sink) < t_kt) {
        xs_bf = x_k; xs_hf = h_k; x_sidx = s3 ? 1u : 0u; Y = out_kt; wd = wt_data; ws = wt_scales; qkind = p.quant_taps;
        w_row0 = 0u; seg_rows = p.n_kt; nrows_w = p.n_kt + p.n_vt; n0_seg = tx * 64u;
    } else {
        tx -= t_kt;
        xs_bf = x_v; xs_hf = h_v; x_sidx = s3 ? 2u : 0u; Y = out_vt; wd = wt_data; ws = wt_scales; qkind = p.quant_taps;
        w_row0 = p.n_kt; seg_rows = p.n_vt; nrows_w = p.n_kt + p.n_vt; n0_seg = tx * 64u;
    }
    if (n0_seg >= seg_rows) return;
    device const float* rsc_x = x_row_sc + ulong(x_sidx) * uint(M);

    // 1. Lossless bit-shifted `FP8 -> half` + `device half × threadgroup half -> float` NAX for FP8_PerRow (`qkind == 4u`)!
    // Accumulates every `BK = 32` tile in IEEE FP32 `cT` registers (`execution_simdgroups<4>` `64x64` for `BM == 64`),
    // preserving G2 (`fp8attn <= 0.00397`) & G3 (`turbo-v3 <= 0.0160`) across all 48 softmax-sensitive `Q/K/V` visits!
    if (qkind == 4u) {
        device const float* w_rsc = (device const float*)ws + w_row0;
        threadgroup half* Bs_half = (threadgroup half*)w_raw_tile;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(xs_hf, dextents<int, 2>(K, M));
        const uint br = tid / 2u, bq = tid % 2u;
        const int gn_load = int(n0_seg + br);
        if constexpr (BM == 64) {
            tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(Bs_half, dextents<int, 2>(LD, BN));
            constexpr auto desc = matmul2d_descriptor(64, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, 64>(0, 0)), decltype(tB.template slice<BK, BN>(0, 0)), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            auto sB = tB.template slice<BK, BN>(0, 0);
            for (int k0 = 0; k0 < K; k0 += BK) {
                const int gk = k0 + int(bq) * 16;
                threadgroup uint4* dp = (threadgroup uint4*)(Bs_half + br * uint(LD) + bq * 16u);
                if (gn_load < int(seg_rows) && gk < K) {
                    device const uchar* wp = wd + ulong(w_row0 + uint(gn_load)) * uint(K) + uint(gk);
                    const uint4 v = uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
                    uint o[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint t0 = v[i] & 0x00FF00FFu, t1 = (v[i] >> 8) & 0x00FF00FFu;
                        const uint h0 = ((t0 & 0x007F007Fu) << 7) | ((t0 & 0x00800080u) << 8);
                        const uint h1 = ((t1 & 0x007F007Fu) << 7) | ((t1 & 0x00800080u) << 8);
                        o[2 * i + 0] = (h0 & 0x0000FFFFu) | ((h1 & 0x0000FFFFu) << 16);
                        o[2 * i + 1] = (h0 >> 16)          | (h1 & 0xFFFF0000u);
                    }
                    dp[0] = uint4(o[0], o[1], o[2], o[3]);
                    dp[1] = uint4(o[4], o[5], o[6], o[7]);
                } else {
                    dp[0] = uint4(0u); dp[1] = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA = tA.slice(k0, int(m0));
                op.run(sA, sB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const int gm = int(m0) + idx[1], gn = int(n0_seg) + idx[0];
                    if (gm < M && gn < int(seg_rows)) {
                        Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i] * (w_rsc[gn] * 256.0f) * rsc_x[gm]);
                    }
                }
            }
        } else {
            const int sc = int(sg) * 16;
            constexpr auto desc = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            using ext_b = extents<int, BK, 16>;
            using ten_b = tensor<threadgroup half, ext_b, tensor_inline>;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), ten_b, float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            array<int, 2> st = {1, LD};
            ten_b tB(Bs_half + uint(sc * LD), ext_b(), st);
            for (int k0 = 0; k0 < K; k0 += BK) {
                const int gk = k0 + int(bq) * 16;
                threadgroup uint4* dp = (threadgroup uint4*)(Bs_half + br * uint(LD) + bq * 16u);
                if (gn_load < int(seg_rows) && gk < K) {
                    device const uchar* wp = wd + ulong(w_row0 + uint(gn_load)) * uint(K) + uint(gk);
                    const uint4 v = uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
                    uint o[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint t0 = v[i] & 0x00FF00FFu, t1 = (v[i] >> 8) & 0x00FF00FFu;
                        const uint h0 = ((t0 & 0x007F007Fu) << 7) | ((t0 & 0x00800080u) << 8);
                        const uint h1 = ((t1 & 0x007F007Fu) << 7) | ((t1 & 0x00800080u) << 8);
                        o[2 * i + 0] = (h0 & 0x0000FFFFu) | ((h1 & 0x0000FFFFu) << 16);
                        o[2 * i + 1] = (h0 >> 16)          | (h1 & 0xFFFF0000u);
                    }
                    dp[0] = uint4(o[0], o[1], o[2], o[3]);
                    dp[1] = uint4(o[4], o[5], o[6], o[7]);
                } else {
                    dp[0] = uint4(0u); dp[1] = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(m0) < M && int(n0_seg) + sc < int(seg_rows)) {
                    auto sA = tA.slice(k0, int(m0));
                    op.run(sA, tB, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (int(m0) < M && int(n0_seg) + sc < int(seg_rows)) {
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto idx = cT.get_multidimensional_index(i);
                        const int gm = int(m0) + idx[1], gn = int(n0_seg) + sc + idx[0];
                        if (gm < M && gn < int(seg_rows)) {
                            Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i] * (w_rsc[gn] * 256.0f) * rsc_x[gm]);
                        }
                    }
                }
            }
        }
        return;
    }

    // 2. Lossless `half2` (e2m1 * e4m3_shifted in [0, 10.5]) + `device half × threadgroup half -> float` NAX for NVFP4!
    if (qkind == 1u || qkind == 6u) {
        threadgroup half* Bs_half = (threadgroup half*)w_raw_tile;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(xs_hf, dextents<int, 2>(K, M));
        const uint k8 = uint(K) / 8u, k16 = uint(K) / 16u;
        const float gs = ab_util::nv_global_scale(amax_val, p.outer_denom);
        const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, c8 = tid & 3u;
        if constexpr (BM == 64) {
            tensor<threadgroup half, dextents<int, 2>, tensor_inline> tB(Bs_half, dextents<int, 2>(LD, BN));
            constexpr auto desc = matmul2d_descriptor(64, 64, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, 64>(0, 0)), decltype(tB.template slice<BK, BN>(0, 0)), float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            auto sB = tB.template slice<BK, BN>(0, 0);
            for (int k0 = 0; k0 < K; k0 += BK) {
                const uint col = uint(k0) + c8 * 8u;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const uint lr = (pass == 0) ? lr0 : lr1;
                    threadgroup half* dst = Bs_half + lr * uint(LD) + c8 * 8u;
                    if (n0_seg + lr < seg_rows) {
                        const uint r = w_row0 + n0_seg + lr;
                        const uint wv = ((device const uint*)wd)[ulong(r) * k8 + col / 8u];
                        const float r_gs = ((p.flags & 128u) != 0u)
                            ? ab_util::nv_global_scale(wm_amax[r], p.outer_denom)
                            : gs;
                        const float sc = ab_util::nv_e4m3_scale(uint(ws[ulong(r) * k16 + col / 16u])) * r_gs;
                        const float2 p0 = ab_util::nv_e2m1_x2(wv);
                        const float2 p1 = ab_util::nv_e2m1_x2(wv >> 4);
                        const float2 p2 = ab_util::nv_e2m1_x2(wv >> 8);
                        const float2 p3 = ab_util::nv_e2m1_x2(wv >> 12);
                        *(threadgroup half4*)(dst + 0) = half4(p0.x * sc, p1.x * sc, p2.x * sc, p3.x * sc);
                        *(threadgroup half4*)(dst + 4) = half4(p0.y * sc, p1.y * sc, p2.y * sc, p3.y * sc);
                    } else {
                        *(threadgroup uint4*)dst = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA = tA.slice(k0, int(m0));
                op.run(sA, sB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const int gm = int(m0) + idx[1], gn = int(n0_seg) + idx[0];
                    if (gm < M && gn < int(seg_rows)) {
                        Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i] * rsc_x[gm]);
                    }
                }
            }
        } else {
            const int sc = int(sg) * 16;
            constexpr auto desc = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            using ext_b = extents<int, BK, 16>;
            using ten_b = tensor<threadgroup half, ext_b, tensor_inline>;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), ten_b, float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            array<int, 2> st = {1, LD};
            ten_b tB(Bs_half + uint(sc * LD), ext_b(), st);
            for (int k0 = 0; k0 < K; k0 += BK) {
                const uint col = uint(k0) + c8 * 8u;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const uint lr = (pass == 0) ? lr0 : lr1;
                    threadgroup half* dst = Bs_half + lr * uint(LD) + c8 * 8u;
                    if (n0_seg + lr < seg_rows) {
                        const uint r = w_row0 + n0_seg + lr;
                        const uint wv = ((device const uint*)wd)[ulong(r) * k8 + col / 8u];
                        const float r_gs = ((p.flags & 128u) != 0u)
                            ? ab_util::nv_global_scale(wm_amax[r], p.outer_denom)
                            : gs;
                        const float sc = ab_util::nv_e4m3_scale(uint(ws[ulong(r) * k16 + col / 16u])) * r_gs;
                        const float2 p0 = ab_util::nv_e2m1_x2(wv);
                        const float2 p1 = ab_util::nv_e2m1_x2(wv >> 4);
                        const float2 p2 = ab_util::nv_e2m1_x2(wv >> 8);
                        const float2 p3 = ab_util::nv_e2m1_x2(wv >> 12);
                        *(threadgroup half4*)(dst + 0) = half4(p0.x * sc, p1.x * sc, p2.x * sc, p3.x * sc);
                        *(threadgroup half4*)(dst + 4) = half4(p0.y * sc, p1.y * sc, p2.y * sc, p3.y * sc);
                    } else {
                        *(threadgroup uint4*)dst = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(m0) < M && int(n0_seg) + sc < int(seg_rows)) {
                    auto sA = tA.slice(k0, int(m0));
                    op.run(sA, tB, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (int(m0) < M && int(n0_seg) + sc < int(seg_rows)) {
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto idx = cT.get_multidimensional_index(i);
                        const int gm = int(m0) + idx[1], gn = int(n0_seg) + sc + idx[0];
                        if (gm < M && gn < int(seg_rows)) {
                            Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i] * rsc_x[gm]);
                        }
                    }
                }
            }
        }
        return;
    }

    // 3. BF16 / P12 aux slices (`device bfloat × threadgroup bfloat` NAX)
    threadgroup bfloat* w_tile = (threadgroup bfloat*)w_raw_tile;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(xs_bf, dextents<int, 2>(K, M));
    constexpr int SM = (BM == 64) ? 32 : 16;
    constexpr int SN = (BM == 64) ? 32 : 16;
    const int sr = (BM == 64) ? (int(sg / 2u) * 32) : 0;
    const int sc = (BM == 64) ? (int(sg % 2u) * 32) : (int(sg) * 16);
    constexpr auto desc = matmul2d_descriptor(SM, SN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, BK, SN>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), ten_b, float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    array<int, 2> st = {1, LD};
    ten_b tB(w_tile + uint(sc * LD), ext_b(), st);
    const uint k8 = uint(K) / 8u;
    const uint n_valid = min(uint(BN), seg_rows - n0_seg);
    const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, c8 = tid & 3u;
    ab_util::P12Row pr0, pr1;
    if (qkind == 3u) {
        if (lr0 < n_valid) pr0 = ab_util::p12_row(wd, (device const uint*)ws, nrows_w, w_row0 + n0_seg + lr0, k8);
        if (lr1 < n_valid) pr1 = ab_util::p12_row(wd, (device const uint*)ws, nrows_w, w_row0 + n0_seg + lr1, k8);
    }
    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint cb = uint(k0 / 8) + c8;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const uint lr = (pass == 0) ? lr0 : lr1;
            threadgroup uint4* dst = (threadgroup uint4*)(w_tile + lr * uint(LD) + c8 * 8u);
            if (lr >= n_valid) {
                *dst = uint4(0u);
            } else if (qkind == 3u) {
                *dst = ab_util::p12_load((pass == 0) ? pr0 : pr1, cb);
            } else {
                device const ushort* wr = (device const ushort*)wd + ulong(w_row0 + n0_seg + lr) * uint(K) + cb * 8u;
                *dst = ab_util::bf_load8(wr, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(m0) + sr < M && int(n0_seg) + sc < int(seg_rows)) {
            auto sA = tA.slice(k0, int(m0) + sr);
            op.run(sA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(m0) + sr < M && int(n0_seg) + sc < int(seg_rows)) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = int(m0) + sr + idx[1], gn = int(n0_seg) + sc + idx[0];
                if (gm < M && gn < int(seg_rows)) Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i]);
            }
        }
    }
}

kernel void ink_in_proj_split_nax_half(
    device bfloat*       x_q       [[buffer(0)]],
    device bfloat*       x_k       [[buffer(1)]],
    device bfloat*       x_v       [[buffer(2)]],
    device half*         h_q       [[buffer(3)]],
    device half*         h_k       [[buffer(4)]],
    device half*         h_v       [[buffer(5)]],
    device const float*  x_row_sc  [[buffer(6)]],
    device uchar*        wm_data   [[buffer(7)]],
    device const uchar*  wm_scales [[buffer(8)]],
    device const float*  wm_amax   [[buffer(9)]],
    device uchar*        wr_data   [[buffer(10)]],
    device const uchar*  wr_scales [[buffer(11)]],
    device uchar*        ws_data   [[buffer(12)]],
    device const uchar*  ws_scales [[buffer(13)]],
    device uchar*        wt_data   [[buffer(14)]],
    device const uchar*  wt_scales [[buffer(15)]],
    device bfloat*       out_q     [[buffer(16)]],
    device bfloat*       out_r     [[buffer(17)]],
    device bfloat*       out_gate  [[buffer(18)]],
    device bfloat*       out_sink  [[buffer(19)]],
    device bfloat*       out_k     [[buffer(20)]],
    device bfloat*       out_v     [[buffer(21)]],
    device bfloat*       out_kt    [[buffer(22)]],
    device bfloat*       out_vt    [[buffer(23)]],
    constant ab_util::VisitInProjParams& p [[buffer(24)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort w_raw_tile[64 * 40];
    in_proj_split_nax_half_impl<64>(x_q, x_k, x_v, h_q, h_k, h_v, x_row_sc,
                                    wm_data, wm_scales, wm_amax, wr_data, wr_scales,
                                    ws_data, ws_scales, wt_data, wt_scales,
                                    out_q, out_r, out_gate, out_sink, out_k, out_v, out_kt, out_vt,
                                    p, w_raw_tile, tg, tid, sg);
}

kernel void ink_in_proj_split_nax_half_bm16(
    device bfloat*       x_q       [[buffer(0)]],
    device bfloat*       x_k       [[buffer(1)]],
    device bfloat*       x_v       [[buffer(2)]],
    device half*         h_q       [[buffer(3)]],
    device half*         h_k       [[buffer(4)]],
    device half*         h_v       [[buffer(5)]],
    device const float*  x_row_sc  [[buffer(6)]],
    device uchar*        wm_data   [[buffer(7)]],
    device const uchar*  wm_scales [[buffer(8)]],
    device const float*  wm_amax   [[buffer(9)]],
    device uchar*        wr_data   [[buffer(10)]],
    device const uchar*  wr_scales [[buffer(11)]],
    device uchar*        ws_data   [[buffer(12)]],
    device const uchar*  ws_scales [[buffer(13)]],
    device uchar*        wt_data   [[buffer(14)]],
    device const uchar*  wt_scales [[buffer(15)]],
    device bfloat*       out_q     [[buffer(16)]],
    device bfloat*       out_r     [[buffer(17)]],
    device bfloat*       out_gate  [[buffer(18)]],
    device bfloat*       out_sink  [[buffer(19)]],
    device bfloat*       out_k     [[buffer(20)]],
    device bfloat*       out_v     [[buffer(21)]],
    device bfloat*       out_kt    [[buffer(22)]],
    device bfloat*       out_vt    [[buffer(23)]],
    constant ab_util::VisitInProjParams& p [[buffer(24)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort w_raw_tile[64 * 40];
    in_proj_split_nax_half_impl<16>(x_q, x_k, x_v, h_q, h_k, h_v, x_row_sc,
                                    wm_data, wm_scales, wm_amax, wr_data, wr_scales,
                                    ws_data, ws_scales, wt_data, wt_scales,
                                    out_q, out_r, out_gate, out_sink, out_k, out_v, out_kt, out_vt,
                                    p, w_raw_tile, tg, tid, sg);
}

// Legacy bfloat-input split NAX entrypoint kept for backwards compatibility
kernel void ink_in_proj_split_nax(
    device bfloat*       x_q       [[buffer(0)]],
    device bfloat*       x_k       [[buffer(1)]],
    device bfloat*       x_v       [[buffer(2)]],
    device const uchar*  wm_data   [[buffer(3)]],
    device const uchar*  wm_scales [[buffer(4)]],
    device const float*  wm_amax   [[buffer(5)]],
    device const uchar*  wr_data   [[buffer(6)]],
    device const uchar*  wr_scales [[buffer(7)]],
    device const uchar*  ws_data   [[buffer(8)]],
    device const uchar*  ws_scales [[buffer(9)]],
    device const uchar*  wt_data   [[buffer(10)]],
    device const uchar*  wt_scales [[buffer(11)]],
    device bfloat*       out_q     [[buffer(12)]],
    device bfloat*       out_r     [[buffer(13)]],
    device bfloat*       out_gate  [[buffer(14)]],
    device bfloat*       out_sink  [[buffer(15)]],
    device bfloat*       out_k     [[buffer(16)]],
    device bfloat*       out_v     [[buffer(17)]],
    device bfloat*       out_kt    [[buffer(18)]],
    device bfloat*       out_vt    [[buffer(19)]],
    constant ab_util::VisitInProjParams& p [[buffer(20)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    const int M = int(p.T), K = int(p.D);
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m0 = tg.y * uint(BM);
    if (int(m0) >= M) return;

    const uint t_q    = (p.n_q    + 63u) / 64u;
    const uint t_gate = (p.n_gate + 63u) / 64u;
    const uint t_k    = (p.n_k    + 63u) / 64u;
    const uint t_v    = (p.n_v    + 63u) / 64u;
    const uint t_r    = (p.n_r    + 63u) / 64u;
    const uint t_sink = (p.n_sink + 63u) / 64u;
    const uint t_kt   = (p.n_kt   + 63u) / 64u;

    uint tx = tg.x;
    device bfloat* xs = x_q;
    device bfloat* Y = out_q;
    device const uchar* wd = wm_data;
    device const uchar* ws = wm_scales;
    uint qkind = p.quant_main;
    uint w_row0 = 0u, seg_rows = p.n_q, n0_seg = 0u;
    uint nrows_w = p.n_q + p.n_gate + p.n_k + p.n_v;
    float amax_val = (p.quant_main == 1u || p.quant_main == 6u) ? wm_amax[0] : 1.0f;

    if (tx < t_q) {
        xs = x_q; Y = out_q; w_row0 = 0u; seg_rows = p.n_q; n0_seg = tx * 64u;
    } else if ((tx -= t_q) < t_gate) {
        xs = x_q; Y = out_gate; w_row0 = p.n_q; seg_rows = p.n_gate; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[1];
    } else if ((tx -= t_gate) < t_k) {
        xs = x_k; Y = out_k; w_row0 = p.n_q + p.n_gate; seg_rows = p.n_k; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[2];
    } else if ((tx -= t_k) < t_v) {
        xs = x_v; Y = out_v; w_row0 = p.n_q + p.n_gate + p.n_k; seg_rows = p.n_v; n0_seg = tx * 64u;
        if ((p.flags & 64u) != 0u && (p.quant_main == 1u || p.quant_main == 6u)) amax_val = wm_amax[3];
    } else if ((tx -= t_v) < t_r) {
        xs = x_q; Y = out_r; wd = wr_data; ws = wr_scales; qkind = p.quant_r;
        w_row0 = 0u; seg_rows = p.n_r; nrows_w = p.n_r; n0_seg = tx * 64u;
    } else if ((tx -= t_r) < t_sink) {
        xs = x_q; Y = out_sink; wd = ws_data; ws = ws_scales; qkind = p.quant_sink;
        w_row0 = 0u; seg_rows = p.n_sink; nrows_w = p.n_sink; n0_seg = tx * 64u;
    } else if ((tx -= t_sink) < t_kt) {
        xs = x_k; Y = out_kt; wd = wt_data; ws = wt_scales; qkind = p.quant_taps;
        w_row0 = 0u; seg_rows = p.n_kt; nrows_w = p.n_kt + p.n_vt; n0_seg = tx * 64u;
    } else {
        tx -= t_kt;
        xs = x_v; Y = out_vt; wd = wt_data; ws = wt_scales; qkind = p.quant_taps;
        w_row0 = p.n_kt; seg_rows = p.n_vt; nrows_w = p.n_kt + p.n_vt; n0_seg = tx * 64u;
    }
    if (n0_seg >= seg_rows) return;

    const uint n_valid = min(uint(BN), seg_rows - n0_seg);
    threadgroup bfloat w_tile[BN * (BK + 8)];
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(xs, dextents<int, 2>(K, M));
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tW(w_tile, dextents<int, 2>(BK + 8, BN));

    constexpr auto desc_k = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_k, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, BM>(0, 0)), decltype(tW.template slice<BK, BN>(0, 0)), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint k8 = uint(K) / 8u;
    const uint k16 = uint(K) / 16u;
    const float gs = (qkind == 1u || qkind == 6u) ? ab_util::nv_global_scale(amax_val, p.outer_denom) : 1.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (uint idx = tid; idx < uint(BN) * (uint(BK) / 8u); idx += 128u) {
            const uint lr = idx / (uint(BK) / 8u);
            const uint c8 = idx % (uint(BK) / 8u);
            const uint col = uint(k0) + c8 * 8u;
            threadgroup bfloat* dst = w_tile + lr * (BK + 8) + c8 * 8u;
            if (lr >= n_valid) {
                for (int e = 0; e < 8; ++e) dst[e] = bfloat(0.0f);
            } else if (qkind == 0u) {
                device const ushort* wr = (device const ushort*)wd + ulong(w_row0 + n0_seg + lr) * uint(K) + col;
                for (int e = 0; e < 8; ++e) dst[e] = bfloat(ab_util::bf2f(wr[e]));
            } else if (qkind == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(wd, (device const uint*)ws, nrows_w, w_row0 + n0_seg + lr, k8);
                const uint4 v = ab_util::p12_load(pr, col / 8u);
                threadgroup uint* dst_u = (threadgroup uint*)dst;
                dst_u[0] = v.x; dst_u[1] = v.y; dst_u[2] = v.z; dst_u[3] = v.w;
            } else if (qkind == 4u) {
                const uint r = w_row0 + n0_seg + lr;
                const float rscale = ((device const float*)ws)[r] * 256.0f;
                const uint2 wv = ((device const uint2*)wd)[ulong(r) * k8 + col / 8u];
                const float2 a0 = ab_util::fp8_x2(wv.x), b0 = ab_util::fp8_x2(wv.x >> 8);
                const float2 a1 = ab_util::fp8_x2(wv.y), b1 = ab_util::fp8_x2(wv.y >> 8);
                dst[0] = bfloat(a0.x * rscale); dst[1] = bfloat(b0.x * rscale);
                dst[2] = bfloat(a0.y * rscale); dst[3] = bfloat(b0.y * rscale);
                dst[4] = bfloat(a1.x * rscale); dst[5] = bfloat(b1.x * rscale);
                dst[6] = bfloat(a1.y * rscale); dst[7] = bfloat(b1.y * rscale);
            } else {
                const uint r = w_row0 + n0_seg + lr;
                const uint wv = ((device const uint*)wd)[ulong(r) * k8 + col / 8u];
                const float r_gs = ((p.flags & 128u) != 0u)
                    ? ab_util::nv_global_scale(wm_amax[r], p.outer_denom)
                    : gs;
                const float sc = ab_util::nv_e4m3_scale(uint(ws[ulong(r) * k16 + col / 16u])) * r_gs;
                const float2 p0 = ab_util::nv_e2m1_x2(wv);
                const float2 p1 = ab_util::nv_e2m1_x2(wv >> 4);
                const float2 p2 = ab_util::nv_e2m1_x2(wv >> 8);
                const float2 p3 = ab_util::nv_e2m1_x2(wv >> 12);
                dst[0] = bfloat(p0.x * sc); dst[1] = bfloat(p1.x * sc);
                dst[2] = bfloat(p2.x * sc); dst[3] = bfloat(p3.x * sc);
                dst[4] = bfloat(p0.y * sc); dst[5] = bfloat(p1.y * sc);
                dst[6] = bfloat(p2.y * sc); dst[7] = bfloat(p3.y * sc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice(k0, int(m0));
        auto sW = tW.template slice<BK, BN>(0, 0);
        op.run(sA, sW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int gm = int(m0) + idx[1];
            const int gn = int(n0_seg) + idx[0];
            if (gm < M && gn < int(seg_rows)) {
                Y[ulong(gm) * seg_rows + ulong(gn)] = bfloat(cT[i]);
            }
        }
    }
}

// ============================================================================
// 6. ConvNextMixFused: mlp_sconv + block partial update + tap + next AttnRes
// Grid: (T, 1, 1), 256 threads/TG
// ============================================================================
kernel void ink_conv_next_mix_fused(
    device const ushort* moe_out       [[buffer(0)]],
    device const ushort* mlp_sconv_w   [[buffer(1)]],
    device ushort*       mlp_conv_ring [[buffer(2)]],
    device const ushort* attn_out      [[buffer(3)]],
    device ushort*       blocks        [[buffer(4)]],
    device ushort*       partial       [[buffer(5)]],
    device const float*  next_attn_q   [[buffer(6)]],
    device const ushort* next_norm_w0  [[buffer(7)]],
    device const ushort* next_norm_w1  [[buffer(8)]],
    device const ushort* next_norm_w2  [[buffer(9)]],
    device ushort*       out_xq        [[buffer(10)]],
    device ushort*       out_xk        [[buffer(11)]],
    device ushort*       out_xv        [[buffer(12)]],
    device float*        out_dest_f32  [[buffer(13)]],
    device ushort*       out_tap       [[buffer(14)]],
    device const float*  next_msgs     [[buffer(15)]],
    device ushort*       out_pair      [[buffer(16)]],
    constant ab_util::ConvNextParams& cnp [[buffer(17)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    constant ab_util::ShortConvParams& cp = cnp.cp;
    constant ab_util::AttnResParams&   ap = cnp.ap;
    if (t >= cp.T) return;
    constexpr int NE = 9;
    const uint D = cp.C;
    const uint T = cp.T;
    const long pp = long(cp.pos0 + t);
    const bool is_first = (ap.flags & 4u) != 0u;

    // 1,024 B `part` + 128 B `red` = 1,152 B <= 8 KB SRAM (4 TGs/core = 32/32 warps 100% occupancy!)
    // Zero `xs[6][9]`, `rvals[30]`, `mix[4][9]`, `mv_reg[3][9]` stack spill (saves 134 GB spill traffic in 16K prefill!).
    threadgroup float part[32 * 8];
    threadgroup float red[32];

    float p_new[NE];
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        p_new[j] = 0.0f;
        if (c < D) {
            const bool has_tree = (cp.flags & 16u) != 0u;
            int tcur = int(t);
            float acc = 0.0f;
            for (uint l = 0; l < cp.K; ++l) {
                float xv = 0.0f;
                if (has_tree) {
                    if (tcur >= 0) {
                        xv = ab_util::bf2f(moe_out[ulong(uint(tcur)) * D + c]);
                    } else {
                        const int q = int(cp.pos0) + tcur;
                        if (q >= 0) xv = ab_util::bf2f(mlp_conv_ring[ulong(uint(q) % cp.Rr) * D + c]);
                    }
                    tcur = ab_util::tree_step_prev(cp.tree_parent, tcur);
                } else {
                    const long q = pp - long(l);
                    if (q >= 0) {
                        xv = (uint(q) >= cp.pos0) ? ab_util::bf2f(moe_out[ulong(uint(q) - cp.pos0) * D + c])
                                                  : ab_util::bf2f(mlp_conv_ring[ulong(uint(q) % cp.Rr) * D + c]);
                    }
                }
                acc = fma(ab_util::bf2f(mlp_sconv_w[ulong(l) * D + c]), xv, acc);
            }
            const float x_cur = ab_util::bf2f(moe_out[ulong(t) * D + c]);
            const float mc_v = ab_util::rA((acc + x_cur) * cp.cscale);
            const ulong idx = ulong(t) * D + c;
            const float a_val = ab_util::bf2f(attn_out[idx]);
            if (is_first) {
                blocks[(ulong(ap.N_blocks) * T + t) * D + c] = partial[idx];
                p_new[j] = ab_util::rA(a_val + mc_v);
            } else {
                const float p_old = ab_util::bf2f(partial[idx]);
                p_new[j] = ab_util::rA((p_old + a_val) + mc_v);
            }
            const ushort p_bf = ab_util::f2bf(p_new[j]);
            partial[idx] = p_bf;
            if ((ap.flags & 16u) != 0u && (ap.flags & 512u) == 0u) {
                out_tap[idx] = p_bf;
            }
        }
    }
    if ((cp.flags & 1u) != 0u && (t + cp.Rr >= T)) {
        const uint row = uint(pp) % cp.Rr;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) mlp_conv_ring[ulong(row) * D + c] = moe_out[ulong(t) * D + c];
        }
    }
    if (ap.Q == 0u) return;

    const uint next_nb = ap.N_blocks + (is_first ? 1u : 0u);
    const uint NS = next_nb + 1u;
    for (uint n = 0; n < NS; ++n) {
        float ss = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float x = (c < D) ? ((n < next_nb) ? ab_util::bf2f(blocks[(ulong(n) * T + t) * D + c]) : p_new[j]) : 0.0f;
            ss = fma(x, x, ss);
        }
        const float s = simd_sum(ss);
        if (lane == 0u) part[n * 8u + sg] = s;
    }
    for (uint q = 0; q < ap.Q; ++q) {
        device const float* qr = next_attn_q + ulong(q) * D;
        for (uint n = 0; n < NS; ++n) {
            float dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? ((n < next_nb) ? ab_util::bf2f(blocks[(ulong(n) * T + t) * D + c]) : p_new[j]) : 0.0f;
                dt = fma((c < D) ? qr[c] : 0.0f, x, dt);
            }
            const float s = simd_sum(dt);
            if (lane == 0u) part[(NS + q * NS + n) * 8u + sg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q = lane / 8u;
        const uint n = lane % 8u;
        const bool ok = (q < ap.Q) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0; s < nsg; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            for (uint s = 0; s < nsg; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + ap.src_eps);
        const float l = ok ? (dt * wn) : -INFINITY;
        float mx = max(l, simd_shuffle_xor(l, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(l - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((ap.flags & 128u) != 0u) {
        float ss_d_arr[3] = {0.0f, 0.0f, 0.0f};
        for (uint q = 0; q < ap.Q; ++q) {
            float coef[6];
            for (uint n = 0; n < NS; ++n) coef[n] = red[q * 8u + n];
            float ssd = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                float acc = 0.0f;
                if (c < D) {
                    for (uint n = 0; n < next_nb; ++n) {
                        acc = fma(coef[n], ab_util::bf2f(blocks[(ulong(n) * T + t) * D + c]), acc);
                    }
                    acc = fma(coef[next_nb], p_new[j], acc);
                    out_dest_f32[(ulong(q) * T + t) * D + c] = acc;
                    ssd = fma(acc, acc, ssd);
                }
            }
            ss_d_arr[q] = ssd;
        }
        if ((ap.flags & 32u) != 0u) {
            for (uint s = 0u; s < ap.S; ++s) {
                const uint ds = (ap.Q == 1u) ? 0u : s;
                device const float* mr = next_msgs + (ulong(s) * T + t) * D;
                float ssm = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float mv = (c < D) ? mr[c] : 0.0f;
                    ssm = fma(mv, mv, ssm);
                }
                const float sd_sg = simd_sum(ss_d_arr[ds]);
                const float sm_sg = simd_sum(ssm);
                if (lane == 0u) {
                    part[(2u * s + 0u) * 8u + sg] = sd_sg;
                    part[(2u * s + 1u) * 8u + sg] = sm_sg;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < 2u * ap.S) {
                float tot = 0.0f;
                for (uint q = 0; q < nsg; ++q) tot += part[lane * 8u + q];
                red[lane] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < ap.S; ++s) {
                const uint ds = (ap.Q == 1u) ? 0u : s;
                const float wd = precise::rsqrt(red[2u * s + 0u] / float(D) + ap.src_eps);
                const float wm = precise::rsqrt(red[2u * s + 1u] / float(D) + ap.src_eps);
                device const float* dr = out_dest_f32 + (ulong(ds) * T + t) * D;
                device const float* mr = next_msgs + (ulong(s) * T + t) * D;
                device ushort* pr = out_pair + (ulong(s) * T + t) * (2u * D);
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    if (c < D) {
                        pr[c]     = ab_util::f2bf(dr[c] * wd);
                        pr[D + c] = ab_util::f2bf(mr[c] * wm);
                    }
                }
            }
        }
    } else {
        for (uint q = 0; q < ap.Q; ++q) {
            float coef[6];
            for (uint n = 0; n < NS; ++n) coef[n] = red[q * 8u + n];
            float mq[NE];
            float ssq = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                float acc = 0.0f;
                if (c < D) {
                    for (uint n = 0; n < next_nb; ++n) {
                        acc = fma(coef[n], ab_util::bf2f(blocks[(ulong(n) * T + t) * D + c]), acc);
                    }
                    acc = fma(coef[next_nb], p_new[j], acc);
                }
                mq[j] = acc;
                ssq = fma(acc, acc, ssq);
            }
            const float s_sg = simd_sum(ssq);
            if (lane == 0u) part[sg] = s_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint s = 0; s < nsg; ++s) tot += part[s];
            const float inv = precise::rsqrt(tot / float(D) + ap.eps);
            device const ushort* nw = (q == 0u) ? next_norm_w0 : ((q == 1u) ? next_norm_w1 : next_norm_w2);
            device ushort* ox = (q == 0u) ? out_xq : ((q == 1u) ? out_xk : out_xv);
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    const ushort bv = ab_util::f2bf(mq[j] * inv * ab_util::bf2f(nw[c]));
                    ox[ulong(t) * D + c] = bv;
                    if (q == 0u && (ap.flags & 16u) != 0u && (ap.flags & 512u) != 0u) {
                        out_tap[ulong(t) * D + c] = bv;
                    }
                }
            }
            if (q + 1u < ap.Q) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 7. v0.6.0 Vectorized Prefill ConvNextMix, LoopAttnResPair, LoopBlend NAX v2,
//    LoopNormY Vec, and L2-Cached LoopGfPar (for R=2..4 / skip_norm_tail)
// ============================================================================

// Vectorized 192-thread (6-warp, 3 x float4 = 12 elems/thr) ConvNextMixFused for prefill (`T > 16`, `!exact_rows`).
// - Single-pass `blocks` reduction (4x fewer DRAM/L2 reads on Q=3) + single-pass `blocks` mix (3x fewer reads)
// - ZERO `out_dest_f32` / `next_msgs` re-read when building `out_pair` (held in registers!)
// - Supports chunked `ap.row_offset` / `ap.n_rows_chunk` so `out_dest_f32` & `out_pair` stay compact in 48 MB SLC!
// Grid: (bt, 1, 1), 192 threads/TG.
kernel void ink_conv_next_mix_vec(
    device const ushort* moe_out       [[buffer(0)]],
    device const ushort* mlp_sconv_w   [[buffer(1)]],
    device ushort*       mlp_conv_ring [[buffer(2)]],
    device const ushort* attn_out      [[buffer(3)]],
    device ushort*       blocks        [[buffer(4)]],
    device ushort*       partial       [[buffer(5)]],
    device const float*  next_attn_q   [[buffer(6)]],
    device const ushort* next_norm_w0  [[buffer(7)]],
    device const ushort* next_norm_w1  [[buffer(8)]],
    device const ushort* next_norm_w2  [[buffer(9)]],
    device ushort*       out_xq        [[buffer(10)]],
    device ushort*       out_xk        [[buffer(11)]],
    device ushort*       out_xv        [[buffer(12)]],
    device float*        out_dest_f32  [[buffer(13)]],
    device ushort*       out_tap       [[buffer(14)]],
    device const float*  next_msgs     [[buffer(15)]],
    device ushort*       out_pair      [[buffer(16)]],
    constant ab_util::ConvNextParams& cnp [[buffer(17)]],
    uint t_loc [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    constant ab_util::ShortConvParams& cp = cnp.cp;
    constant ab_util::AttnResParams&   ap = cnp.ap;
    const uint bt = ap.T;
    if (t_loc >= bt) return;
    const uint T_tot = (ap.n_rows_chunk != 0u) ? ap.n_rows_chunk : cp.T;
    const uint t_gl  = ap.row_offset + t_loc;
    if (t_gl >= T_tot) return;

    const uint D = cp.C;
    const uint D4 = D >> 2u; // 576 = 3 * 192
    const long pp = long(cp.pos0 + t_gl);
    const bool is_first = (ap.flags & 4u) != 0u;
    const bool all_in_buf = (t_gl >= 3u);
    const bool write_ring_k = ((cp.flags & 1u) != 0u) && (t_gl + cp.Rr >= T_tot);
    const ulong ring_dst_row = ulong(uint(pp) % cp.Rr) * D;

    threadgroup float part[24 * 8];
    threadgroup float red[32];

    // Step 1: Vectorized static K=4 short-conv + exact residual update (single read of moe_out[t_gl]!).
    float4 p_new[3];
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const uint c = c4 * 4u;
        p_new[j] = float4(0.0f);
        if (c4 < D4) {
            const uint2 x_cur_u2 = *(device const uint2*)(moe_out + ulong(t_gl) * D + c);
            const float4 x_cur = float4(as_type<bfloat4>(x_cur_u2));
            if (write_ring_k) {
                *(device uint2*)(mlp_conv_ring + ring_dst_row + c) = x_cur_u2;
            }
            float4 acc = ab_util::ld_bf4(mlp_sconv_w + c) * x_cur;
            if (all_in_buf) {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    const float4 xv = ab_util::ld_bf4(moe_out + ulong(t_gl - l) * D + c);
                    acc = fma(ab_util::ld_bf4(mlp_sconv_w + ulong(l) * D + c), xv, acc);
                }
            } else {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    float4 xv = float4(0.0f);
                    if (q >= 0) {
                        xv = (uint(q) >= cp.pos0)
                            ? ab_util::ld_bf4(moe_out + ulong(uint(q) - cp.pos0) * D + c)
                            : ab_util::ld_bf4(mlp_conv_ring + ulong(uint(q) % cp.Rr) * D + c);
                    }
                    acc = fma(ab_util::ld_bf4(mlp_sconv_w + ulong(l) * D + c), xv, acc);
                }
            }
            const float4 mc_v = ab_util::rA4((acc + x_cur) * cp.cscale);
            const ulong idx = ulong(t_gl) * D + c;
            const float4 a_val = ab_util::ld_bf4(attn_out + idx);
            const uint2 p_old_u2 = *(device const uint2*)(partial + idx);
            if (is_first) {
                *(device uint2*)(blocks + (ulong(ap.N_blocks) * T_tot + t_gl) * D + c) = p_old_u2;
                p_new[j] = ab_util::rA4(a_val + mc_v);
            } else {
                const float4 p_old = float4(as_type<bfloat4>(p_old_u2));
                p_new[j] = ab_util::rA4((p_old + a_val) + mc_v);
            }
            const uint2 p_bf_u2 = as_type<uint2>(bfloat4(p_new[j]));
            *(device uint2*)(partial + idx) = p_bf_u2;
            if ((ap.flags & 16u) != 0u && (ap.flags & 512u) == 0u) {
                *(device uint2*)(out_tap + idx) = p_bf_u2;
            }
        }
    }
    if (ap.Q == 0u) return;

    // Step 2: Single-pass AttnRes reduction over NS sources (reads each block ONCE across all Q queries!).
    const uint next_nb = ap.N_blocks + (is_first ? 1u : 0u);
    const uint NS = next_nb + 1u;
    device const float4* q0p = (device const float4*)(next_attn_q);
    device const float4* q1p = (device const float4*)(next_attn_q + D);
    device const float4* q2p = (device const float4*)(next_attn_q + 2u * D);

    for (uint n = 0u; n < NS; ++n) {
        device const ushort* src_b = (n < next_nb) ? (blocks + (ulong(n) * T_tot + t_gl) * D) : nullptr;
        float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const float4 x = (n < next_nb) ? ab_util::ld_bf4(src_b + c4 * 4u) : p_new[j];
                ss += dot(x, x);
                dt0 += dot(q0p[c4], x);
                if (ap.Q > 1u) {
                    dt1 += dot(q1p[c4], x);
                    dt2 += dot(q2p[c4], x);
                }
            }
        }
        const float s_ss = simd_sum(ss);
        const float s_d0 = simd_sum(dt0);
        if (lane == 0u) {
            part[n * 8u + sg]        = s_ss;
            part[(NS + n) * 8u + sg] = s_d0;
        }
        if (ap.Q > 1u) {
            const float s_d1 = simd_sum(dt1);
            const float s_d2 = simd_sum(dt2);
            if (lane == 0u) {
                part[(2u * NS + n) * 8u + sg] = s_d1;
                part[(3u * NS + n) * 8u + sg] = s_d2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q = lane >> 3u;
        const uint n = lane & 7u;
        const bool ok = (q < ap.Q) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0u; s < nsg; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            for (uint s = 0u; s < nsg; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + ap.src_eps);
        const float l = ok ? (dt * wn) : -INFINITY;
        float mx = max(l, simd_shuffle_xor(l, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(l - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Single-pass mix over `blocks` + optional direct register-to-pair write (ZERO dest/msg re-read!).
    if ((ap.flags & 128u) != 0u) {
        if (ap.Q == 1u) {
            float4 m0[3];
            const float c_last = red[next_nb];
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) m0[j] = p_new[j] * c_last;
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn = red[n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) m0[j] = fma(float4(cn), ab_util::ld_bf4(src_b + c4 * 4u), m0[j]);
                }
            }
            float ssd = 0.0f;
            if ((ap.flags & 2048u) != 0u) {
                // v0.8.0 compact unit-RMS half dest (`|dest*wd| <= sqrt(D) = 48.0`) + `inv_wd`!
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) ssd += dot(m0[j], m0[j]);
                const float sd_sg = simd_sum(ssd);
                if (lane == 0u) part[sg] = sd_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_d = 0.0f;
                for (uint s = 0u; s < nsg; ++s) tot_d += part[s];
                const float mean_sq = tot_d / float(D) + ap.src_eps;
                const float wd_s = precise::rsqrt(mean_sq);
                if (tid == 0u) ((device float*)out_pair)[t_loc] = precise::sqrt(mean_sq);
                device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + ulong(t_loc) * D);
                const float4 v_wd = float4(wd_s);
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) d0b[c4] = bfloat4(m0[j] * v_wd);
                }
                return;
            }
            device float4* d0 = (device float4*)(out_dest_f32 + ulong(t_loc) * D);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    d0[c4] = m0[j];
                    ssd += dot(m0[j], m0[j]);
                }
            }
            if ((ap.flags & (32u | 1024u)) != 0u) {
                const float sd_sg = simd_sum(ssd);
                if (lane == 0u) part[sg] = sd_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot_d = 0.0f;
                for (uint s = 0u; s < nsg; ++s) tot_d += part[s];
                const float wd_s = precise::rsqrt(tot_d / float(D) + ap.src_eps);
                if ((ap.flags & 1024u) != 0u && (ap.flags & 32u) == 0u) {
                    if (tid == 0u) ((device float*)out_pair)[t_loc] = wd_s;
                }
                if ((ap.flags & 32u) != 0u) {
                    const float4 wd = float4(wd_s);
                    for (uint s = 0u; s < ap.S; ++s) {
                        device const float4* mr = (device const float4*)(next_msgs + (ulong(s) * T_tot + t_gl) * D);
                        float4 mv[3];
                        float ssm = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j) {
                            const uint c4 = tid + j * 192u;
                            mv[j] = (c4 < D4) ? mr[c4] : float4(0.0f);
                            ssm += dot(mv[j], mv[j]);
                        }
                        const float sm_sg = simd_sum(ssm);
                        if (lane == 0u) part[8u + sg] = sm_sg;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float tot_m = 0.0f;
                        for (uint q = 0u; q < nsg; ++q) tot_m += part[8u + q];
                        const float4 wm = float4(precise::rsqrt(tot_m / float(D) + ap.src_eps));
                        device ushort* pr = out_pair + (ulong(s) * bt + t_loc) * (2u * D);
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j) {
                            const uint c4 = tid + j * 192u;
                            if (c4 < D4) {
                                ab_util::st_bf4(pr + c4 * 4u,     m0[j] * wd);
                                ab_util::st_bf4(pr + D + c4 * 4u, mv[j] * wm);
                            }
                        }
                        if (s + 1u < ap.S) threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        } else {
            // Q == 3: single pass over `blocks` computes all 3 dest streams simultaneously!
            float4 m0[3], m1[3], m2[3];
            const float c0l = red[next_nb], c1l = red[8u + next_nb], c2l = red[16u + next_nb];
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                m0[j] = p_new[j] * c0l;
                m1[j] = p_new[j] * c1l;
                m2[j] = p_new[j] * c2l;
            }
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn0 = red[n], cn1 = red[8u + n], cn2 = red[16u + n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        const float4 x = ab_util::ld_bf4(src_b + c4 * 4u);
                        m0[j] = fma(float4(cn0), x, m0[j]);
                        m1[j] = fma(float4(cn1), x, m1[j]);
                        m2[j] = fma(float4(cn2), x, m2[j]);
                    }
                }
            }
            float ssd0 = 0.0f, ssd1 = 0.0f, ssd2 = 0.0f;
            if ((ap.flags & 2048u) != 0u) {
                // v0.8.0 compact unit-RMS half dest (`|dest*wd| <= 48.0`) + `inv_wd` for Q=3!
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    ssd0 += dot(m0[j], m0[j]);
                    ssd1 += dot(m1[j], m1[j]);
                    ssd2 += dot(m2[j], m2[j]);
                }
                const float sd0 = simd_sum(ssd0), sd1 = simd_sum(ssd1), sd2 = simd_sum(ssd2);
                if (lane == 0u) {
                    part[0u * 8u + sg] = sd0;
                    part[1u * 8u + sg] = sd1;
                    part[2u * 8u + sg] = sd2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float wd_arr[3], inv_arr[3];
                for (uint q = 0u; q < 3u; ++q) {
                    float tot = 0.0f;
                    for (uint s = 0u; s < nsg; ++s) tot += part[q * 8u + s];
                    const float mean_sq = tot / float(D) + ap.src_eps;
                    wd_arr[q]  = precise::rsqrt(mean_sq);
                    inv_arr[q] = precise::sqrt(mean_sq);
                }
                if (tid < 3u) ((device float*)out_pair)[ulong(tid) * bt + t_loc] = inv_arr[tid];
                device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + (0ul * bt + t_loc) * D);
                device bfloat4* d1b = (device bfloat4*)((device bfloat*)out_dest_f32 + (1ul * bt + t_loc) * D);
                device bfloat4* d2b = (device bfloat4*)((device bfloat*)out_dest_f32 + (2ul * bt + t_loc) * D);
                const float4 w0 = float4(wd_arr[0]), w1 = float4(wd_arr[1]), w2 = float4(wd_arr[2]);
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        d0b[c4] = bfloat4(m0[j] * w0);
                        d1b[c4] = bfloat4(m1[j] * w1);
                        d2b[c4] = bfloat4(m2[j] * w2);
                    }
                }
                return;
            }
            device float4* d0 = (device float4*)(out_dest_f32 + (0ul * bt + t_loc) * D);
            device float4* d1 = (device float4*)(out_dest_f32 + (1ul * bt + t_loc) * D);
            device float4* d2 = (device float4*)(out_dest_f32 + (2ul * bt + t_loc) * D);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    d0[c4] = m0[j]; ssd0 += dot(m0[j], m0[j]);
                    d1[c4] = m1[j]; ssd1 += dot(m1[j], m1[j]);
                    d2[c4] = m2[j]; ssd2 += dot(m2[j], m2[j]);
                }
            }
            if ((ap.flags & (32u | 1024u)) != 0u) {
                const float sd0 = simd_sum(ssd0), sd1 = simd_sum(ssd1), sd2 = simd_sum(ssd2);
                if (lane == 0u) {
                    part[0u * 8u + sg] = sd0;
                    part[1u * 8u + sg] = sd1;
                    part[2u * 8u + sg] = sd2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float wd_arr[3];
                for (uint q = 0u; q < 3u; ++q) {
                    float tot = 0.0f;
                    for (uint s = 0u; s < nsg; ++s) tot += part[q * 8u + s];
                    wd_arr[q] = precise::rsqrt(tot / float(D) + ap.src_eps);
                }
                if ((ap.flags & 1024u) != 0u && (ap.flags & 32u) == 0u) {
                    if (tid < 3u) ((device float*)out_pair)[ulong(tid) * bt + t_loc] = wd_arr[tid];
                }
                if ((ap.flags & 32u) != 0u) {
                    for (uint s = 0u; s < ap.S; ++s) {
                        device const float4* mr = (device const float4*)(next_msgs + (ulong(s) * T_tot + t_gl) * D);
                        float4 mv[3];
                        float ssm = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j) {
                            const uint c4 = tid + j * 192u;
                            mv[j] = (c4 < D4) ? mr[c4] : float4(0.0f);
                            ssm += dot(mv[j], mv[j]);
                        }
                        const float sm_sg = simd_sum(ssm);
                        if (lane == 0u) part[3u * 8u + sg] = sm_sg;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float tot_m = 0.0f;
                        for (uint q = 0u; q < nsg; ++q) tot_m += part[3u * 8u + q];
                        const float4 wm = float4(precise::rsqrt(tot_m / float(D) + ap.src_eps));
                        const float4 wd = float4(wd_arr[s]);
                        device ushort* pr = out_pair + (ulong(s) * bt + t_loc) * (2u * D);
                        #pragma unroll
                        for (uint j = 0u; j < 3u; ++j) {
                            const uint c4 = tid + j * 192u;
                            if (c4 < D4) {
                                const float4 dv = (s == 0u) ? m0[j] : ((s == 1u) ? m1[j] : m2[j]);
                                ab_util::st_bf4(pr + c4 * 4u,     dv * wd);
                                ab_util::st_bf4(pr + D + c4 * 4u, mv[j] * wm);
                            }
                        }
                        if (s + 1u < ap.S) threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    } else {
        // Non-looped next visit: single-pass mix over blocks -> RMSNorm -> bf16 xq(/xk/xv)
        if (ap.Q == 1u) {
            float4 m0[3];
            const float c_last = red[next_nb];
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) m0[j] = p_new[j] * c_last;
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn = red[n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) m0[j] = fma(float4(cn), ab_util::ld_bf4(src_b + c4 * 4u), m0[j]);
                }
            }
            float ssq = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) ssq += dot(m0[j], m0[j]);
            const float s_sg = simd_sum(ssq);
            if (lane == 0u) part[sg] = s_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += part[s];
            const float4 inv = float4(precise::rsqrt(tot / float(D) + ap.eps));
            const bool write_final_tap = ((ap.flags & 16u) != 0u) && ((ap.flags & 512u) != 0u);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint c = c4 * 4u;
                    const uint2 bv = as_type<uint2>(bfloat4(m0[j] * inv * ab_util::ld_bf4(next_norm_w0 + c)));
                    *(device uint2*)(out_xq + ulong(t_gl) * D + c) = bv;
                    if (write_final_tap) *(device uint2*)(out_tap + ulong(t_gl) * D + c) = bv;
                }
            }
        } else {
            float4 m0[3], m1[3], m2[3];
            const float c0l = red[next_nb], c1l = red[8u + next_nb], c2l = red[16u + next_nb];
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                m0[j] = p_new[j] * c0l;
                m1[j] = p_new[j] * c1l;
                m2[j] = p_new[j] * c2l;
            }
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn0 = red[n], cn1 = red[8u + n], cn2 = red[16u + n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        const float4 x = ab_util::ld_bf4(src_b + c4 * 4u);
                        m0[j] = fma(float4(cn0), x, m0[j]);
                        m1[j] = fma(float4(cn1), x, m1[j]);
                        m2[j] = fma(float4(cn2), x, m2[j]);
                    }
                }
            }
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                s0 += dot(m0[j], m0[j]);
                s1 += dot(m1[j], m1[j]);
                s2 += dot(m2[j], m2[j]);
            }
            const float r0 = simd_sum(s0), r1 = simd_sum(s1), r2 = simd_sum(s2);
            if (lane == 0u) {
                part[0u * 8u + sg] = r0;
                part[1u * 8u + sg] = r1;
                part[2u * 8u + sg] = r2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                t0 += part[0u * 8u + s];
                t1 += part[1u * 8u + s];
                t2 += part[2u * 8u + s];
            }
            const float4 i0 = float4(precise::rsqrt(t0 / float(D) + ap.eps));
            const float4 i1 = float4(precise::rsqrt(t1 / float(D) + ap.eps));
            const float4 i2 = float4(precise::rsqrt(t2 / float(D) + ap.eps));
            const bool write_final_tap = ((ap.flags & 16u) != 0u) && ((ap.flags & 512u) != 0u);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint c = c4 * 4u;
                    const uint2 b0 = as_type<uint2>(bfloat4(m0[j] * i0 * ab_util::ld_bf4(next_norm_w0 + c)));
                    *(device uint2*)(out_xq + ulong(t_gl) * D + c) = b0;
                    if (write_final_tap) *(device uint2*)(out_tap + ulong(t_gl) * D + c) = b0;
                    ab_util::st_bf4(out_xk + ulong(t_gl) * D + c, m1[j] * i1 * ab_util::ld_bf4(next_norm_w1 + c));
                    ab_util::st_bf4(out_xv + ulong(t_gl) * D + c, m2[j] * i2 * ab_util::ld_bf4(next_norm_w2 + c));
                }
            }
        }
    }
}

// Vectorized 192-thread Fused AttnRes + RMS Pair for chunked prefill VisitPrep (`v18`/`v30` loop restarts).
// Grid: (bt, 1, 1), 192 threads/TG.
kernel void ink_loop_attnres_pair_vec(
    device const ushort* blocks   [[buffer(0)]],
    device const ushort* partial  [[buffer(1)]],
    device const float*  queries  [[buffer(2)]],
    device const float*  msgs     [[buffer(3)]],
    device float*        dest_out [[buffer(4)]],
    device ushort*       pair_out [[buffer(5)]],
    device ushort*       out_tap  [[buffer(6)]],
    constant ab_util::AttnResParams& p [[buffer(7)]],
    uint t_loc [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    const uint bt = p.T;
    if (t_loc >= bt) return;
    const uint T_tot = (p.n_rows_chunk != 0u) ? p.n_rows_chunk : bt;
    const uint t_gl = p.row_offset + t_loc;
    if (t_gl >= T_tot) return;

    const uint D = p.D;
    const uint D4 = D >> 2u;
    const uint NS = p.N_blocks + 1u;
    threadgroup float part[24 * 8];
    threadgroup float red[32];

    float4 p_cur[3];
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const uint c = c4 * 4u;
        if (c4 < D4) {
            const uint2 u2 = *(device const uint2*)(partial + ulong(t_gl) * D + c);
            p_cur[j] = float4(as_type<bfloat4>(u2));
            if ((p.flags & 16u) != 0u) *(device uint2*)(out_tap + ulong(t_gl) * D + c) = u2;
        } else {
            p_cur[j] = float4(0.0f);
        }
    }

    device const float4* q0p = (device const float4*)(queries);
    device const float4* q1p = (device const float4*)(queries + D);
    device const float4* q2p = (device const float4*)(queries + 2u * D);
    for (uint n = 0u; n < NS; ++n) {
        device const ushort* src_b = (n < p.N_blocks) ? (blocks + (ulong(n) * T_tot + t_gl) * D) : nullptr;
        float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const float4 x = (n < p.N_blocks) ? ab_util::ld_bf4(src_b + c4 * 4u) : p_cur[j];
                ss += dot(x, x);
                dt0 += dot(q0p[c4], x);
                if (p.Sd > 1u) {
                    dt1 += dot(q1p[c4], x);
                    dt2 += dot(q2p[c4], x);
                }
            }
        }
        const float s_ss = simd_sum(ss), s_d0 = simd_sum(dt0);
        if (lane == 0u) {
            part[n * 8u + sg] = s_ss;
            part[(NS + n) * 8u + sg] = s_d0;
        }
        if (p.Sd > 1u) {
            const float s_d1 = simd_sum(dt1), s_d2 = simd_sum(dt2);
            if (lane == 0u) {
                part[(2u * NS + n) * 8u + sg] = s_d1;
                part[(3u * NS + n) * 8u + sg] = s_d2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q = lane >> 3u, n = lane & 7u;
        const bool ok = (q < p.Sd) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            for (uint s = 0u; s < nsg; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            for (uint s = 0u; s < nsg; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + p.src_eps);
        const float l = ok ? (dt * wn) : -INFINITY;
        float mx = max(l, simd_shuffle_xor(l, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(l - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 m0[3], m1[3], m2[3];
    const float c0l = red[p.N_blocks], c1l = red[8u + p.N_blocks], c2l = red[16u + p.N_blocks];
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        m0[j] = p_cur[j] * c0l;
        if (p.Sd > 1u) {
            m1[j] = p_cur[j] * c1l;
            m2[j] = p_cur[j] * c2l;
        }
    }
    for (uint n = 0u; n < p.N_blocks; ++n) {
        const float cn0 = red[n], cn1 = red[8u + n], cn2 = red[16u + n];
        device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const float4 x = ab_util::ld_bf4(src_b + c4 * 4u);
                m0[j] = fma(float4(cn0), x, m0[j]);
                if (p.Sd > 1u) {
                    m1[j] = fma(float4(cn1), x, m1[j]);
                    m2[j] = fma(float4(cn2), x, m2[j]);
                }
            }
        }
    }
    float ssd0 = 0.0f, ssd1 = 0.0f, ssd2 = 0.0f;
    if ((p.flags & 2048u) != 0u) {
        // v0.8.0 compact unit-RMS half dest (`|dest*wd| <= 48.0`) + `inv_wd`!
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            ssd0 += dot(m0[j], m0[j]);
            if (p.Sd > 1u) {
                ssd1 += dot(m1[j], m1[j]);
                ssd2 += dot(m2[j], m2[j]);
            }
        }
        const float sd0 = simd_sum(ssd0);
        if (lane == 0u) part[0u * 8u + sg] = sd0;
        if (p.Sd > 1u) {
            const float sd1 = simd_sum(ssd1), sd2 = simd_sum(ssd2);
            if (lane == 0u) {
                part[1u * 8u + sg] = sd1;
                part[2u * 8u + sg] = sd2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wd_arr[3] = {1.0f, 1.0f, 1.0f};
        float inv_arr[3] = {1.0f, 1.0f, 1.0f};
        for (uint q = 0u; q < p.Sd; ++q) {
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += part[q * 8u + s];
            const float mean_sq = tot / float(D) + p.src_eps;
            wd_arr[q]  = precise::rsqrt(mean_sq);
            inv_arr[q] = precise::sqrt(mean_sq);
        }
        if (tid < p.Sd) ((device float*)pair_out)[ulong(tid) * bt + t_loc] = inv_arr[tid];
        device bfloat4* d0b = (device bfloat4*)((device bfloat*)dest_out + (0ul * bt + t_loc) * D);
        device bfloat4* d1b = (device bfloat4*)((device bfloat*)dest_out + (1ul * bt + t_loc) * D);
        device bfloat4* d2b = (device bfloat4*)((device bfloat*)dest_out + (2ul * bt + t_loc) * D);
        const float4 w0 = float4(wd_arr[0]), w1 = float4(wd_arr[1]), w2 = float4(wd_arr[2]);
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                d0b[c4] = bfloat4(m0[j] * w0);
                if (p.Sd > 1u) {
                    d1b[c4] = bfloat4(m1[j] * w1);
                    d2b[c4] = bfloat4(m2[j] * w2);
                }
            }
        }
        return;
    }
    device float4* d0 = (device float4*)(dest_out + (0ul * bt + t_loc) * D);
    device float4* d1 = (device float4*)(dest_out + (1ul * bt + t_loc) * D);
    device float4* d2 = (device float4*)(dest_out + (2ul * bt + t_loc) * D);
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        if (c4 < D4) {
            d0[c4] = m0[j]; ssd0 += dot(m0[j], m0[j]);
            if (p.Sd > 1u) {
                d1[c4] = m1[j]; ssd1 += dot(m1[j], m1[j]);
                d2[c4] = m2[j]; ssd2 += dot(m2[j], m2[j]);
            }
        }
    }
    const float sd0 = simd_sum(ssd0);
    if (lane == 0u) part[0u * 8u + sg] = sd0;
    if (p.Sd > 1u) {
        const float sd1 = simd_sum(ssd1), sd2 = simd_sum(ssd2);
        if (lane == 0u) {
            part[1u * 8u + sg] = sd1;
            part[2u * 8u + sg] = sd2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float wd_arr[3];
    for (uint q = 0u; q < p.Sd; ++q) {
        float tot = 0.0f;
        for (uint s = 0u; s < nsg; ++s) tot += part[q * 8u + s];
        wd_arr[q] = precise::rsqrt(tot / float(D) + p.src_eps);
    }
    if ((p.flags & 1024u) != 0u) {
        if (tid < p.Sd) ((device float*)pair_out)[ulong(tid) * bt + t_loc] = wd_arr[tid];
        return;
    }
    for (uint s = 0u; s < p.S; ++s) {
        const uint ds = (p.Sd == 1u) ? 0u : s;
        device const float4* mr = (device const float4*)(msgs + (ulong(s) * T_tot + t_gl) * D);
        float4 mv[3];
        float ssm = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            mv[j] = (c4 < D4) ? mr[c4] : float4(0.0f);
            ssm += dot(mv[j], mv[j]);
        }
        const float sm_sg = simd_sum(ssm);
        if (lane == 0u) part[3u * 8u + sg] = sm_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_m = 0.0f;
        for (uint q = 0u; q < nsg; ++q) tot_m += part[3u * 8u + q];
        const float4 wm = float4(precise::rsqrt(tot_m / float(D) + p.src_eps));
        const float4 wd = float4(wd_arr[ds]);
        device ushort* pr = pair_out + (ulong(s) * bt + t_loc) * (2u * D);
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const float4 dv = (ds == 0u) ? m0[j] : ((ds == 1u) ? m1[j] : m2[j]);
                ab_util::st_bf4(pr + c4 * 4u,     dv * wd);
                ab_util::st_bf4(pr + D + c4 * 4u, mv[j] * wm);
            }
        }
        if (s + 1u < p.S) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Vectorized 192-thread (6-warp, 3 x float4 reads + 3 x uint2 writes) Multi-Stream RMSNorm over y_in [S, bt, D].
// Grid: (bt, S, 1), 192 threads/TG.
kernel void ink_loop_norm_y_vec(device const float*  y_in [[buffer(0)]],
                                device const ushort* nw0  [[buffer(1)]],
                                device const ushort* nw1  [[buffer(2)]],
                                device const ushort* nw2  [[buffer(3)]],
                                device ushort*       x0   [[buffer(4)]],
                                device ushort*       x1   [[buffer(5)]],
                                device ushort*       x2   [[buffer(6)]],
                                constant ab_util::AttnResParams& p [[buffer(7)]],
                                uint2 tg   [[threadgroup_position_in_grid]],
                                uint  tid  [[thread_index_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  nsg  [[simdgroups_per_threadgroup]]) {
    const uint t = tg.x, s = tg.y;
    if (t >= p.T || s >= p.S) return;
    const uint D = p.D;
    const uint D4 = D >> 2u;
    device const float4* yr4 = (device const float4*)(y_in + (ulong(s) * p.T + t) * D);
    threadgroup float red[8];
    float4 yv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const float4 v = (c4 < D4) ? yr4[c4] : float4(0.0f);
        yv[j] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0u; q < nsg; ++q) tot += red[q];
    const float4 inv = float4(precise::rsqrt(tot / float(D) + p.eps));
    device const ushort* nw = (s == 0u) ? nw0 : ((s == 1u) ? nw1 : nw2);
    device ushort* xo = ((s == 0u) ? x0 : ((s == 1u) ? x1 : x2)) + ulong(p.row_offset + t) * D;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        if (c4 < D4) {
            ab_util::st_bf4(xo + c4 * 4u, yv[j] * inv * ab_util::ld_bf4(nw + c4 * 4u));
        }
    }
}

// L2-cached (non-`coherent(device)`) LoopGainForget for `skip_norm_tail` (wo_route_loop) & `R = 2..16` (inproj_loop).
// 0-bit identical FP32 arithmetic to `ink_loop_gf_par`, avoiding `coherent(device)` L2 bypass & single-TG epilogue!
// Grid: (ceil(D / 32) = 72, S, 1), 256 threads/TG.
kernel void ink_loop_gf_par_l2(device const float*  dest  [[buffer(0)]],
                               device const float*  msg   [[buffer(1)]],
                               device const ushort* h_in  [[buffer(2)]],
                               device const uchar*  g0d   [[buffer(3)]],
                               device const uchar*  g0s   [[buffer(4)]],
                               device const uchar*  f0d   [[buffer(5)]],
                               device const uchar*  f0s   [[buffer(6)]],
                               device const uchar*  g1d   [[buffer(7)]],
                               device const uchar*  g1s   [[buffer(8)]],
                               device const uchar*  f1d   [[buffer(9)]],
                               device const uchar*  f1s   [[buffer(10)]],
                               device const uchar*  g2d   [[buffer(11)]],
                               device const uchar*  g2s   [[buffer(12)]],
                               device const uchar*  f2d   [[buffer(13)]],
                               device const uchar*  f2s   [[buffer(14)]],
                               device float*        y_ws  [[buffer(15)]],
                               device float*        ss_ws [[buffer(16)]],
                               constant ab_util::AttnResParams& p [[buffer(17)]],
                               uint2 tg    [[threadgroup_position_in_grid]],
                               uint2 ngrid [[threadgroups_per_grid]],
                               uint  tid   [[thread_index_in_threadgroup]],
                               uint  lane  [[thread_index_in_simdgroup]],
                               uint  sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort h_tg[16 * 64];
    threadgroup float  part[16 * 8];
    const uint s = tg.y, tx = tg.x, ntx = ngrid.x;
    const uint D = p.D, R = min(p.T, 16u), G = p.G;
    const uint ds = (p.Sd == 1u) ? 0u : s;

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);

    const uint sub = lane & 7u;
    const uint grp = lane >> 3u;
    const uint c   = tx * 32u + sg * 4u + grp;
    const bool on  = c < D;
    const uint k8  = 8u;

    if (R == 1u) {
        const uint4 xv = ((device const uint4*)(h_in + ulong(s) * G))[sub];
        uint nm_g = 0u, nm_f = 0u;
        float g_mul = 1.0f, f_mul = 1.0f;
        float gn = 0.0f, fg = 0.0f;
        if (on) {
            if (p.q_gain == 0u) {
                gn = ab_util::dot8_u4(((device const uint4*)gd)[ulong(c) * k8 + sub], xv);
            } else if (p.q_gain == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(gd, (device const uint*)gs, D, c, k8);
                gn = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
            } else {
                gn = ab_util::fp8_dot8_fast(((device const uint2*)gd)[ulong(c) * k8 + sub], xv, nm_g);
                g_mul = ((device const float*)gs)[c] * 256.0f;
            }
            if (p.q_forget == 0u) {
                fg = ab_util::dot8_u4(((device const uint4*)fd)[ulong(c) * k8 + sub], xv);
            } else if (p.q_forget == 3u) {
                const ab_util::P12Row pr = ab_util::p12_row(fd, (device const uint*)fs, D, c, k8);
                fg = ab_util::dot8_u4(ab_util::p12_load(pr, sub), xv);
            } else {
                fg = ab_util::fp8_dot8_fast(((device const uint2*)fd)[ulong(c) * k8 + sub], xv, nm_f);
                f_mul = ((device const float*)fs)[c] * 256.0f;
            }
        }
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        if (p.q_gain == 4u) {
            nm_g |= simd_shuffle_xor(nm_g, ushort(1));
            nm_g |= simd_shuffle_xor(nm_g, ushort(2));
            nm_g |= simd_shuffle_xor(nm_g, ushort(4));
        }
        if (p.q_forget == 4u) {
            nm_f |= simd_shuffle_xor(nm_f, ushort(1));
            nm_f |= simd_shuffle_xor(nm_f, ushort(2));
            nm_f |= simd_shuffle_xor(nm_f, ushort(4));
        }
        float y_sq = 0.0f;
        if (on && sub == 0u) {
            gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
            fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            const float dv = dest[ulong(ds) * D + c];
            const float mv = msg[ulong(s) * D + c];
            const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            y_ws[ulong(s) * D + c] = y;
            y_sq = y * y;
        }
        const float sq = simd_sum(y_sq);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint q = 0u; q < 8u; ++q) t += part[q];
            ss_ws[ulong(s) * ntx + tx] = t;
        }
        return;
    }

    for (uint i = tid; i < R * G; i += 256u) h_tg[i] = h_in[ulong(s) * R * G + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 wg0(0.0f), wg1(0.0f), wf0(0.0f), wf1(0.0f);
    uint nm_g_row = 0u, nm_f_row = 0u;
    float g_mul = 1.0f, f_mul = 1.0f;
    if (on) {
        if (p.q_gain == 0u || p.q_gain == 3u) {
            const uint4 wg4 = (p.q_gain == 0u)
                ? ((device const uint4*)gd)[ulong(c) * k8 + sub]
                : ab_util::p12_load(ab_util::p12_row(gd, (device const uint*)gs, D, c, k8), sub);
            wg0 = float4(ab_util::ip_lo(wg4.x), ab_util::ip_hi(wg4.x), ab_util::ip_lo(wg4.y), ab_util::ip_hi(wg4.y));
            wg1 = float4(ab_util::ip_lo(wg4.z), ab_util::ip_hi(wg4.z), ab_util::ip_lo(wg4.w), ab_util::ip_hi(wg4.w));
        } else {
            const uint2 wg2 = ((device const uint2*)gd)[ulong(c) * k8 + sub];
            nm_g_row = ab_util::fp8_word_nan_mask(wg2.x) | ab_util::fp8_word_nan_mask(wg2.y);
            const float2 ga0 = ab_util::fp8_x2(wg2.x), gb0 = ab_util::fp8_x2(wg2.x >> 8);
            const float2 ga1 = ab_util::fp8_x2(wg2.y), gb1 = ab_util::fp8_x2(wg2.y >> 8);
            wg0 = float4(ga0.x, gb0.x, ga0.y, gb0.y);
            wg1 = float4(ga1.x, gb1.x, ga1.y, gb1.y);
            g_mul = ((device const float*)gs)[c] * 256.0f;
        }
        if (p.q_forget == 0u || p.q_forget == 3u) {
            const uint4 wf4 = (p.q_forget == 0u)
                ? ((device const uint4*)fd)[ulong(c) * k8 + sub]
                : ab_util::p12_load(ab_util::p12_row(fd, (device const uint*)fs, D, c, k8), sub);
            wf0 = float4(ab_util::ip_lo(wf4.x), ab_util::ip_hi(wf4.x), ab_util::ip_lo(wf4.y), ab_util::ip_hi(wf4.y));
            wf1 = float4(ab_util::ip_lo(wf4.z), ab_util::ip_hi(wf4.z), ab_util::ip_lo(wf4.w), ab_util::ip_hi(wf4.w));
        } else {
            const uint2 wf2 = ((device const uint2*)fd)[ulong(c) * k8 + sub];
            nm_f_row = ab_util::fp8_word_nan_mask(wf2.x) | ab_util::fp8_word_nan_mask(wf2.y);
            const float2 fa0 = ab_util::fp8_x2(wf2.x), fb0 = ab_util::fp8_x2(wf2.x >> 8);
            const float2 fa1 = ab_util::fp8_x2(wf2.y), fb1 = ab_util::fp8_x2(wf2.y >> 8);
            wf0 = float4(fa0.x, fb0.x, fa0.y, fb0.y);
            wf1 = float4(fa1.x, fb1.x, fa1.y, fb1.y);
            f_mul = ((device const float*)fs)[c] * 256.0f;
        }
    }
    if (p.q_gain == 4u) {
        nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(1));
        nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(2));
        nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(4));
    }
    if (p.q_forget == 4u) {
        nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(1));
        nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(2));
        nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(4));
    }
    const bool g_nan = (p.q_gain == 4u) && ((nm_g_row & 0x80808080u) != 0u);
    const bool f_nan = (p.q_forget == 4u) && ((nm_f_row & 0x80808080u) != 0u);

    for (uint r = 0u; r < R; ++r) {
        const uint4 xv = ab_util::load_uint4_tg(h_tg + r * G, sub);
        const float4 x0 = float4(ab_util::ip_lo(xv.x), ab_util::ip_hi(xv.x), ab_util::ip_lo(xv.y), ab_util::ip_hi(xv.y));
        const float4 x1 = float4(ab_util::ip_lo(xv.z), ab_util::ip_hi(xv.z), ab_util::ip_lo(xv.w), ab_util::ip_hi(xv.w));
        float gn = on ? ab_util::dot8_f4(wg0, wg1, x0, x1) : 0.0f;
        float fg = on ? ab_util::dot8_f4(wf0, wf1, x0, x1) : 0.0f;
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        float y_sq = 0.0f;
        if (on && sub == 0u) {
            gn = g_nan ? as_type<float>(0x7FC00000u) : (gn * g_mul);
            fg = f_nan ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            const float dv = dest[(ulong(ds) * R + r) * D + c];
            const float mv = msg[(ulong(s) * R + r) * D + c];
            const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            y_ws[(ulong(s) * R + r) * D + c] = y;
            y_sq = y * y;
        }
        const float sq = simd_sum(y_sq);
        if (lane == 0u) part[r * 8u + sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; ++q) t += part[tid * 8u + q];
        ss_ws[(ulong(s) * R + tid) * ntx + tx] = t;
    }
}

// L2-cached vectorized RMSNorm from (y_ws, ss_ws) for R=2..16 (0-bit identical to ink_loop_gf_par finisher!).
// Grid: (R, S, 1), 192 threads/TG (6 warps, 3 x float4/thr).
kernel void ink_loop_norm_from_y_ss(device const float*  y_ws  [[buffer(0)]],
                                    device const float*  ss_ws [[buffer(1)]],
                                    device const ushort* nw0   [[buffer(2)]],
                                    device const ushort* nw1   [[buffer(3)]],
                                    device const ushort* nw2   [[buffer(4)]],
                                    device ushort*       x0    [[buffer(5)]],
                                    device ushort*       x1    [[buffer(6)]],
                                    device ushort*       x2    [[buffer(7)]],
                                    constant ab_util::AttnResParams& p [[buffer(8)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  tid  [[thread_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg.x, s = tg.y;
    const uint R = p.T, D = p.D, D4 = D >> 2u;
    const uint ntx = (D + 31u) / 32u; // 72
    if (r >= R || s >= p.S) return;
    threadgroup float inv_tg[1];
    if (sg == 0u) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[(ulong(s) * R + r) * ntx + q];
        t = simd_sum(t);
        if (lane == 0u) inv_tg[0] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 inv = float4(inv_tg[0]);
    device const float4* yr4 = (device const float4*)(y_ws + (ulong(s) * R + r) * D);
    device const ushort* nw  = (s == 0u) ? nw0 : ((s == 1u) ? nw1 : nw2);
    device ushort* xo = ((s == 0u) ? x0 : ((s == 1u) ? x1 : x2)) + ulong(r) * D;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        if (c4 < D4) {
            ab_util::st_bf4(xo + c4 * 4u, yr4[c4] * inv * ab_util::ld_bf4(nw + c4 * 4u));
        }
    }
}

// ============================================================================
// 8. v0.6.0 Zero-Pair Direct NAX LoopDown (`dest` + `msg` -> `h_out`, 0 `pair` buffer!)
//    & BM=64 SLC-Tiled LoopGF v3 (`16 KB` = 2 TGs/core, 2x fewer weight unpacks!)
// ============================================================================
// Grid: (S, ceil(M / BM), 1), 128 threads/TG (tg.x = s shares `dest` in L2 across all S streams!).
template <int BM>
inline void loop_down_nax_direct_impl(device const float* dest,
                                      device const float* msg,
                                      device const float* wd_in,
                                      device const uchar* d0,
                                      device const uchar* s0,
                                      device const uchar* d1,
                                      device const uchar* s1,
                                      device const uchar* d2,
                                      device const uchar* s2,
                                      device bfloat*      h_out,
                                      constant ab_util::AttnResParams& p,
                                      threadgroup bfloat* a_tile,  // alignas(16), BM * 40 bfloat
                                      threadgroup bfloat* w_tile,  // alignas(16), 64 * 40 bfloat
                                      threadgroup float*  row_sc,  // 64 floats
                                      uint2 tg, uint tid, uint sg) {
    const uint s = tg.x;
    const int M = int(p.T), D = int(p.D);
    constexpr int BK = 32, LD = 40;
    const int m0 = int(tg.y) * BM;
    if (s >= p.S || m0 >= M) return;

    const uint ds = (p.Sd == 1u) ? 0u : s;
    device const uchar* wd = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
    device const uchar* ws = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);
    device bfloat* ho = h_out + ulong(s) * ulong(M) * 64ul;

    const uint k8_full = uint(2 * D) / 8u;
    const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, cin = tid & 3u;
    ab_util::P12Row pr0, pr1;
    if (p.q_down == 3u) {
        pr0 = ab_util::p12_row(wd, (device const uint*)ws, 64u, lr0, k8_full);
        pr1 = ab_util::p12_row(wd, (device const uint*)ws, 64u, lr1, k8_full);
    }

    array<int, 2> st = {1, LD};
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW_dev((device bfloat*)wd, dextents<int, 2>(2 * D, 64));

    if constexpr (BM == 64) {
        using ext_a = extents<int, BK, 64>;
        using ten_a = tensor<threadgroup bfloat, ext_a, tensor_inline>;
        using ext_b = extents<int, BK, 64>;
        using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
        constexpr auto desc_k = matmul2d_descriptor(64, 64, BK, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroups<4>> op;
        auto cT = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        ten_a tA_tg(a_tile, ext_a(), st);
        ten_b tB_tg(w_tile, ext_b(), st);

        const uint ar = tid >> 1u;         // 0..63
        const uint ak = (tid & 1u) * 16u;  // 0 or 16
        const bool a_valid = (m0 + int(ar)) < M;
        const ulong gm_safe = ulong(min(m0 + int(ar), M - 1));
        const ulong msg_row_off = (ulong(s) * ulong(M) + gm_safe) * ulong(D);
        const ulong dst_row_off = (ulong(ds) * ulong(M) + gm_safe) * ulong(D);

        // Pass 1: Right half (`msg @ W_R^T`), accumulating `ss_m` in 1 register for free!
        float ss_m = 0.0f;
        for (int k0 = 0; k0 < D; k0 += BK) {
            threadgroup uint2* da = (threadgroup uint2*)(a_tile + ar * uint(LD) + ak);
            if (a_valid) {
                device const float4* mr4 = (device const float4*)(msg + msg_row_off + uint(k0) + ak);
                const float4 v0 = mr4[0], v1 = mr4[1], v2 = mr4[2], v3 = mr4[3];
                ss_m += dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
                da[0] = as_type<uint2>(bfloat4(v0));
                da[1] = as_type<uint2>(bfloat4(v1));
                da[2] = as_type<uint2>(bfloat4(v2));
                da[3] = as_type<uint2>(bfloat4(v3));
            } else {
                da[0] = uint2(0u); da[1] = uint2(0u); da[2] = uint2(0u); da[3] = uint2(0u);
            }
            if (p.q_down != 0u) {
                const uint cb = uint((D + k0) >> 3) + cin;
                *(threadgroup uint4*)(w_tile + lr0 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8_full, cb);
                *(threadgroup uint4*)(w_tile + lr1 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8_full, cb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (p.q_down == 0u) {
                auto sW = tW_dev.slice(D + k0, 0);
                op.run(tA_tg, sW, cT);
            } else {
                op.run(tA_tg, tB_tg, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        ss_m += simd_shuffle_xor(ss_m, ushort(1));
        if ((tid & 1u) == 0u) row_sc[ar] = precise::rsqrt(ss_m / float(D) + p.src_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                cT[i] *= row_sc[idx[1]];
            }
        }

        // Pass 2: Left half (`bfloat(dest * wd) @ W_L^T`), accumulating directly into `cT`!
        const float4 v_wd = float4(a_valid ? wd_in[ulong(ds) * ulong(M) + gm_safe] : 0.0f);
        for (int k0 = 0; k0 < D; k0 += BK) {
            threadgroup uint2* da = (threadgroup uint2*)(a_tile + ar * uint(LD) + ak);
            if (a_valid) {
                device const float4* dr4 = (device const float4*)(dest + dst_row_off + uint(k0) + ak);
                da[0] = as_type<uint2>(bfloat4(dr4[0] * v_wd));
                da[1] = as_type<uint2>(bfloat4(dr4[1] * v_wd));
                da[2] = as_type<uint2>(bfloat4(dr4[2] * v_wd));
                da[3] = as_type<uint2>(bfloat4(dr4[3] * v_wd));
            } else {
                da[0] = uint2(0u); da[1] = uint2(0u); da[2] = uint2(0u); da[3] = uint2(0u);
            }
            if (p.q_down != 0u) {
                const uint cb = uint(k0 >> 3) + cin;
                *(threadgroup uint4*)(w_tile + lr0 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8_full, cb);
                *(threadgroup uint4*)(w_tile + lr1 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8_full, cb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (p.q_down == 0u) {
                auto sW = tW_dev.slice(k0, 0);
                op.run(tA_tg, sW, cT);
            } else {
                op.run(tA_tg, tB_tg, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.q_down == 4u) {
            if (tid < 64u) row_sc[tid] = ((device const float*)ws)[tid] * 256.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                float v = cT[i];
                if (p.q_down == 4u) {
                    const auto idx = cT.get_multidimensional_index(i);
                    v *= row_sc[idx[0]];
                }
                cb[i] = bfloat(v);
            }
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(ho, dextents<int, 2>(64, M));
        auto sC = tC.slice(0, m0);
        cb.store(sC);
        (void)sg;
    } else {
        const int sc = int(sg) * 16;
        using ext_a = extents<int, BK, 16>;
        using ten_a = tensor<threadgroup bfloat, ext_a, tensor_inline>;
        using ext_b = extents<int, BK, 16>;
        using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
        constexpr auto desc_k = matmul2d_descriptor(16, 16, BK, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_k, execution_simdgroup> op;
        auto cT = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        ten_a tA_tg(a_tile, ext_a(), st);
        ten_b tB_tg(w_tile + uint(sc * LD), ext_b(), st);

        const uint ar = tid >> 3u;         // 0..15
        const uint ak = (tid & 7u) * 4u;   // 0..28
        const bool a_valid = (m0 + int(ar)) < M;
        const ulong gm_safe = ulong(min(m0 + int(ar), M - 1));
        const ulong msg_row_off = (ulong(s) * ulong(M) + gm_safe) * ulong(D);
        const ulong dst_row_off = (ulong(ds) * ulong(M) + gm_safe) * ulong(D);

        float ss_m = 0.0f;
        for (int k0 = 0; k0 < D; k0 += BK) {
            threadgroup uint2* da = (threadgroup uint2*)(a_tile + ar * uint(LD) + ak);
            if (a_valid) {
                const float4 v0 = *(device const float4*)(msg + msg_row_off + uint(k0) + ak);
                ss_m += dot(v0, v0);
                *da = as_type<uint2>(bfloat4(v0));
            } else {
                *da = uint2(0u);
            }
            if (p.q_down != 0u) {
                const uint cb = uint((D + k0) >> 3) + cin;
                *(threadgroup uint4*)(w_tile + lr0 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8_full, cb);
                *(threadgroup uint4*)(w_tile + lr1 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8_full, cb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (p.q_down == 0u) {
                auto sW = tW_dev.slice(D + k0, sc);
                op.run(tA_tg, sW, cT);
            } else {
                op.run(tA_tg, tB_tg, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        ss_m += simd_shuffle_xor(ss_m, ushort(1));
        ss_m += simd_shuffle_xor(ss_m, ushort(2));
        ss_m += simd_shuffle_xor(ss_m, ushort(4));
        if ((tid & 7u) == 0u) row_sc[ar] = precise::rsqrt(ss_m / float(D) + p.src_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                cT[i] *= row_sc[idx[1]];
            }
        }

        const float4 v_wd = float4(a_valid ? wd_in[ulong(ds) * ulong(M) + gm_safe] : 0.0f);
        for (int k0 = 0; k0 < D; k0 += BK) {
            threadgroup uint2* da = (threadgroup uint2*)(a_tile + ar * uint(LD) + ak);
            if (a_valid) {
                const float4 v0 = *(device const float4*)(dest + dst_row_off + uint(k0) + ak);
                *da = as_type<uint2>(bfloat4(v0 * v_wd));
            } else {
                *da = uint2(0u);
            }
            if (p.q_down != 0u) {
                const uint cb = uint(k0 >> 3) + cin;
                *(threadgroup uint4*)(w_tile + lr0 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr0, lr0, k8_full, cb);
                *(threadgroup uint4*)(w_tile + lr1 * uint(LD) + cin * 8u) = lb_unpack_w8(p.q_down, wd, pr1, lr1, k8_full, cb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (p.q_down == 0u) {
                auto sW = tW_dev.slice(k0, sc);
                op.run(tA_tg, sW, cT);
            } else {
                op.run(tA_tg, tB_tg, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (p.q_down == 4u) {
            if (tid < 64u) row_sc[tid] = ((device const float*)ws)[tid] * 256.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                float v = cT[i];
                if (p.q_down == 4u) {
                    const auto idx = cT.get_multidimensional_index(i);
                    v *= row_sc[uint(sc) + idx[0]];
                }
                cb[i] = bfloat(v);
            }
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(ho, dextents<int, 2>(64, M));
        auto sC = tC.slice(sc, m0);
        cb.store(sC);
    }
}

kernel void ink_loop_down_nax_direct(device const float* dest  [[buffer(0)]],
                                     device const float* msg   [[buffer(1)]],
                                     device const float* wd_in [[buffer(2)]],
                                     device const uchar* d0    [[buffer(3)]],
                                     device const uchar* s0    [[buffer(4)]],
                                     device const uchar* d1    [[buffer(5)]],
                                     device const uchar* s1    [[buffer(6)]],
                                     device const uchar* d2    [[buffer(7)]],
                                     device const uchar* s2    [[buffer(8)]],
                                     device bfloat*      h_out [[buffer(9)]],
                                     constant ab_util::AttnResParams& p [[buffer(10)]],
                                     uint2 tg  [[threadgroup_position_in_grid]],
                                     uint  tid [[thread_index_in_threadgroup]],
                                     uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat a_tile[64 * 40];
    alignas(16) threadgroup bfloat w_tile[64 * 40];
    threadgroup float row_sc[64];
    loop_down_nax_direct_impl<64>(dest, msg, wd_in, d0, s0, d1, s1, d2, s2, h_out, p, a_tile, w_tile, row_sc, tg, tid, sg);
}

kernel void ink_loop_down_nax_direct_bm16(device const float* dest  [[buffer(0)]],
                                          device const float* msg   [[buffer(1)]],
                                          device const float* wd_in [[buffer(2)]],
                                          device const uchar* d0    [[buffer(3)]],
                                          device const uchar* s0    [[buffer(4)]],
                                          device const uchar* d1    [[buffer(5)]],
                                          device const uchar* s1    [[buffer(6)]],
                                          device const uchar* d2    [[buffer(7)]],
                                          device const uchar* s2    [[buffer(8)]],
                                          device bfloat*      h_out [[buffer(9)]],
                                          constant ab_util::AttnResParams& p [[buffer(10)]],
                                          uint2 tg  [[threadgroup_position_in_grid]],
                                          uint  tid [[thread_index_in_threadgroup]],
                                          uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat a_tile[16 * 40];
    alignas(16) threadgroup bfloat w_tile[64 * 40];
    threadgroup float row_sc[64];
    loop_down_nax_direct_impl<16>(dest, msg, wd_in, d0, s0, d1, s1, d2, s2, h_out, p, a_tile, w_tile, row_sc, tg, tid, sg);
}

// BM=64 SLC-Tiled LoopGF v3: 16KB shared smem (2 TGs/core, 2x fewer weight unpacks than BM=32!),
// direct BF16 NAX, hardware cG/cF.store -> coalesced float4 blend into SLC-local y_out [S, bt, D].
// Grid: (S, ceil(D / 64), ceil(bt / 64)), 128 threads/TG (tg.x = s shares dest in L2!).
kernel void ink_loop_gf_y_nax_v3(device const float* dest  [[buffer(0)]],
                                 device const float* msg   [[buffer(1)]],
                                 device bfloat*      h_in  [[buffer(2)]],
                                 device const uchar* g0d   [[buffer(3)]],
                                 device const uchar* g0s   [[buffer(4)]],
                                 device const uchar* f0d   [[buffer(5)]],
                                 device const uchar* f0s   [[buffer(6)]],
                                 device const uchar* g1d   [[buffer(7)]],
                                 device const uchar* g1s   [[buffer(8)]],
                                 device const uchar* f1d   [[buffer(9)]],
                                 device const uchar* f1s   [[buffer(10)]],
                                 device const uchar* g2d   [[buffer(11)]],
                                 device const uchar* g2s   [[buffer(12)]],
                                 device const uchar* f2d   [[buffer(13)]],
                                 device const uchar* f2s   [[buffer(14)]],
                                 device float*       y_out [[buffer(15)]],
                                 constant ab_util::AttnResParams& p [[buffer(16)]],
                                 uint3 tg  [[threadgroup_position_in_grid]],
                                 uint  tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[16384]; // 16 KB = 2 TGs/core (reused for w_tile 9.2KB & tg_f 16KB!)
    const uint s = tg.x;
    const int D = int(p.D), M = int(p.T);
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    const int n0 = int(tg.y) * BN;
    const int m0 = int(tg.z) * BM;
    if (s >= p.S || n0 >= D || m0 >= M) return;

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);
    const uint tot_rows = p.n_rows_chunk;
    // h_in is global [S, tot_rows, 64] when flags bit7 (128u) is set; else chunk-local [S, M, 64]
    const bool h_global = (p.flags & 128u) != 0u;
    device bfloat* ha = h_global
        ? (h_in + (ulong(s) * ulong(tot_rows) + ulong(p.row_offset)) * 64ul)
        : (h_in + ulong(s) * ulong(M) * 64ul);

    threadgroup bfloat* w_tile = (threadgroup bfloat*)smem;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tH(ha, dextents<int, 2>(64, M));
    using ext_b = extents<int, BK, BN>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    constexpr auto desc_k = matmul2d_descriptor(64, 64, BK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
    matmul2d<desc_k, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tH.slice(0, 0)), ten_b, float>();
    auto cF = cG;

    const uint n_valid = min(uint(BN), uint(D - n0));
    const uint lr_b = tid >> 3u;
    const uint cin  = tid & 7u;
    array<int, 2> st = {1, LD};
    ten_b tB(w_tile, ext_b(), st);

    if (p.q_gain == 0u) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tWG((device bfloat*)gd, dextents<int, 2>(64, D));
        auto sH = tH.slice(0, m0);
        auto sWG = tWG.slice(0, n0);
        op.run(sH, sWG, cG);
    } else {
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint lr = lr_b + p4 * 16u;
            uint4 vg = uint4(0u);
            if (lr < n_valid) {
                const uint r_gl = uint(n0) + lr;
                ab_util::P12Row prg;
                if (p.q_gain == 3u) prg = ab_util::p12_row(gd, (device const uint*)gs, uint(D), r_gl, 8u);
                vg = lb_unpack_w8(p.q_gain, gd, prg, r_gl, 8u, cin);
            }
            *(threadgroup uint4*)(w_tile + lr * uint(LD) + cin * 8u) = vg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sH = tH.slice(0, m0);
        op.run(sH, tB, cG);
        if (p.q_forget != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.q_forget == 0u) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tWF((device bfloat*)fd, dextents<int, 2>(64, D));
        auto sH = tH.slice(0, m0);
        auto sWF = tWF.slice(0, n0);
        op.run(sH, sWF, cF);
    } else {
        #pragma unroll
        for (uint p4 = 0u; p4 < 4u; ++p4) {
            const uint lr = lr_b + p4 * 16u;
            uint4 vf = uint4(0u);
            if (lr < n_valid) {
                const uint r_gl = uint(n0) + lr;
                ab_util::P12Row prf;
                if (p.q_forget == 3u) prf = ab_util::p12_row(fd, (device const uint*)fs, uint(D), r_gl, 8u);
                vf = lb_unpack_w8(p.q_forget, fd, prf, r_gl, 8u, cin);
            }
            *(threadgroup uint4*)(w_tile + lr * uint(LD) + cin * 8u) = vf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sH = tH.slice(0, m0);
        op.run(sH, tB, cF);
    }

    if (p.q_gain != 0u || p.q_forget != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tg_f = (threadgroup float*)smem;
    array<int, 2> st_c = {1, 64};
    tensor<threadgroup float, extents<int, 64, 64>, tensor_inline> tC_tg(tg_f, extents<int, 64, 64>(), st_c);
    cG.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col4 = (tid & 15u) * 4u;
    const uint r0   = tid >> 4u; // 0..7
    const int  gn   = n0 + int(col4);
    const bool full4 = (gn + 4 <= D);
    float4 gv_reg[8];
    #pragma unroll
    for (uint it = 0u; it < 8u; ++it) {
        gv_reg[it] = *(threadgroup const float4*)(tg_f + (r0 + it * 8u) * 64u + col4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cF.store(tC_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool dest_local = (p.flags & 64u) != 0u;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    float4 g_sc = float4(1.0f), f_sc = float4(1.0f);
    if (full4) {
        if (p.q_gain == 4u)   g_sc = *(device const float4*)((device const float*)gs + gn) * 256.0f;
        if (p.q_forget == 4u) f_sc = *(device const float4*)((device const float*)fs + gn) * 256.0f;
    }

    #pragma unroll
    for (uint it = 0u; it < 8u; ++it) {
        const uint r = r0 + it * 8u;
        const int gm = m0 + int(r);
        if (gm < M && gn < D) {
            const ulong t_gl  = ulong(p.row_offset) + ulong(gm);
            const ulong d_row = dest_local ? (ulong(ds) * ulong(M) + ulong(gm))
                                           : (ulong(ds) * ulong(tot_rows) + t_gl);
            const ulong m_row = ulong(s) * ulong(tot_rows) + t_gl;
            const ulong y_row = ulong(s) * ulong(M) + ulong(gm);
            if (full4) {
                const float4 gv = gv_reg[it] * g_sc;
                const float4 fv = *(threadgroup const float4*)(tg_f + r * 64u + col4) * f_sc;
                const float4 dv = *(device const float4*)(dest + d_row * ulong(D) + ulong(gn));
                const float4 mv = *(device const float4*)(msg  + m_row * ulong(D) + ulong(gn));
                *(device float4*)(y_out + y_row * ulong(D) + ulong(gn)) =
                    (float4(1.0f) - precise::tanh(fv)) * dv + precise::tanh(gv) * mv;
            } else {
                for (int k = 0; k < 4 && gn + k < D; ++k) {
                    float gvk = gv_reg[it][k];
                    float fvk = tg_f[r * 64u + col4 + uint(k)];
                    if (p.q_gain == 4u)   gvk *= ((device const float*)gs)[gn + k] * 256.0f;
                    if (p.q_forget == 4u) fvk *= ((device const float*)fs)[gn + k] * 256.0f;
                    const float dv = dest[d_row * ulong(D) + ulong(gn + k)];
                    const float mv = msg[m_row * ulong(D) + ulong(gn + k)];
                    y_out[y_row * ulong(D) + ulong(gn + k)] =
                        (1.0f - precise::tanh(fvk)) * dv + precise::tanh(gvk) * mv;
                }
            }
        }
    }
}

// ============================================================================
// 9. v0.9.0 Goldmine 2: Strict 0-Bit-Diff R=2..8 Zero-Occupancy-Loss Macro-Fusion
//    - 9a: `ink_visit_inproj_{split_,}{bf16,p12,fp8,nvfp4}_m2` (`9.2 KB <= 10.6 KB` -> 3 TGs/core, 1-launch base R==2!)
//    - 9b: `ink_in_proj_{split_,}{bf16,p12,fp8,nvfp4}_{m4,m8}_ofy` (`32 B` TG SRAM ONLY, 128 thr = MAX occupancy!
//          Fuses `norm_from_y_ss` (`flags & 256u`) on-the-fly from L2-hot `y_ws`, kills 24 dispatches + 24 barriers!)
// ============================================================================

template <int MB>
inline void tg_rows_nvfp4_mr(device const uchar* w_nv, device const uchar* s_e4m3, float gs,
                             uint wrow_base, uint seg_row0, uint seg_nrows,
                             threadgroup const ushort* x_tg, device ushort* Y,
                             uint K, uint m_valid, uint lane,
                             device const float* row_amax, float outer_denom) {
    constexpr uint LG = 8u;
    const uint li = lane % LG;
    if (seg_row0 >= seg_nrows) return;
    const uint gr = wrow_base + seg_row0;
    device const uchar* wr = w_nv   + ulong(gr) * (K / 2u);
    device const uchar* br = s_e4m3 + ulong(gr) * (K / 16u);
    const bool w_a16  = ((ulong(wr) & 15ul) == 0ul) && ((K & 31u) == 0u);
    const bool s_even = ((ulong(br) & 1ul)  == 0ul) && ((K & 31u) == 0u);

    float acc[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    const uint nc32 = K / 32u;
    for (uint c = li; c < nc32; c += LG) {
        device const uchar* wp = wr + ulong(c) * 16ul;
        const uint4 w4 = w_a16
            ? *(device const uint4*)wp
            : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
        const ushort s16 = s_even
            ? *(device const ushort*)(br + 2u * c)
            : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
        const float sb0 = ab_util::nv_e4m3_scale(s16 & 0xFFu);
        const float sb1 = ab_util::nv_e4m3_scale(s16 >> 8);
        if constexpr (MB > 1) {
            float4 w0, w1, w2, w3;
            ab_util::nv_dense_unpack8_f4(w4.x, w0, w1);
            ab_util::nv_dense_unpack8_f4(w4.y, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    threadgroup const ushort* xm = x_tg + uint(m) * K;
                    const uint4 x0 = ab_util::load_uint4_tg(xm, 4u * c + 0u);
                    const uint4 x1 = ab_util::load_uint4_tg(xm, 4u * c + 1u);
                    acc[m] = ab_util::nv_dense_dot16_ff4(w0, w1, w2, w3, sb0,
                                                         float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                         float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                }
            }
            ab_util::nv_dense_unpack8_f4(w4.z, w0, w1);
            ab_util::nv_dense_unpack8_f4(w4.w, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    threadgroup const ushort* xm = x_tg + uint(m) * K;
                    const uint4 x2 = ab_util::load_uint4_tg(xm, 4u * c + 2u);
                    const uint4 x3 = ab_util::load_uint4_tg(xm, 4u * c + 3u);
                    acc[m] = ab_util::nv_dense_dot16_ff4(w0, w1, w2, w3, sb1,
                                                         float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                         float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                }
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    threadgroup const ushort* xm = x_tg + uint(m) * K;
                    const uint4 x0 = ab_util::load_uint4_tg(xm, 4u * c + 0u);
                    const uint4 x1 = ab_util::load_uint4_tg(xm, 4u * c + 1u);
                    const uint4 x2 = ab_util::load_uint4_tg(xm, 4u * c + 2u);
                    const uint4 x3 = ab_util::load_uint4_tg(xm, 4u * c + 3u);
                    acc[m] = ab_util::nv_dense_dot16_u2(w4.xy, sb0, x0, x1, acc[m]);
                    acc[m] = ab_util::nv_dense_dot16_u2(w4.zw, sb1, x2, x3, acc[m]);
                }
            }
        }
    }
    const float r_gs = (row_amax != nullptr)
        ? ab_util::nv_global_scale(row_amax[gr], outer_denom)
        : gs;
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            float s = acc[m];
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (li == 0u) Y[ulong(m) * seg_nrows + seg_row0] = ab_util::f2bf(s * r_gs);
        }
    }
}

template <int MB, bool IS_P12>
inline void tg_rows_bf16_p12_mr(device const uchar* w_bytes, device const uint* p12_aux,
                                uint total_nrows, uint wrow_base, uint seg_row0, uint seg_nrows,
                                threadgroup const ushort* x_tg, uint K, uint m_valid, uint lane,
                                thread float* out_totals) {
    constexpr int P = 2;
    const uint k8 = K / 8u;
    const bool w_a16 = ((ulong(w_bytes) & 15ul) == 0ul) && ((K & 7u) == 0u);
    ab_util::P12Row pr[P];
    device const ushort* wr_bf16[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        if constexpr (IS_P12) pr[q] = ab_util::p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
        else                  wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(gr) * K;
    }
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }
    for (uint c = lane; c < k8; c += 32u) {
        float4 w0[P], w1[P];
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < P; ++q) {
            const uint4 wv = IS_P12 ? ab_util::p12_load(pr[q], c) : ab_util::bf_load8(wr_bf16[q] + c * 8u, w_a16);
            w0[q] = float4(ab_util::ip_lo(wv.x), ab_util::ip_hi(wv.x), ab_util::ip_lo(wv.y), ab_util::ip_hi(wv.y));
            w1[q] = float4(ab_util::ip_lo(wv.z), ab_util::ip_hi(wv.z), ab_util::ip_lo(wv.w), ab_util::ip_hi(wv.w));
        }
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const uint4 xv = ab_util::load_uint4_tg(x_tg + uint(m) * K, c);
                const float4 x0 = float4(ab_util::ip_lo(xv.x), ab_util::ip_hi(xv.x), ab_util::ip_lo(xv.y), ab_util::ip_hi(xv.y));
                const float4 x1 = float4(ab_util::ip_lo(xv.z), ab_util::ip_hi(xv.z), ab_util::ip_lo(xv.w), ab_util::ip_hi(xv.w));
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) acc[q][m] += ab_util::dot8_f4(w0[q], w1[q], x0, x1);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) out_totals[q * MB + m] = simd_sum(acc[q][m]);
        }
    }
}

template <int MB>
inline void tg_rows_fp8_mr(device const uchar* w_fp8, device const float* row_scales,
                           uint wrow_base, uint seg_row0, uint seg_nrows,
                           threadgroup const ushort* x_tg, uint K, uint m_valid, uint lane,
                           thread float* out_totals) {
    constexpr int P = 2;
    const uint k8 = K / 8u;
    const bool w_a8 = ((ulong(w_fp8) & 7ul) == 0ul) && ((K & 7u) == 0ul);
    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        wr[q] = w_fp8 + ulong(gr) * K;
        sc[q] = row_scales[gr] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }
    for (uint c = lane; c < k8; c += 32u) {
        float2 a0[P], b0[P], a1[P], b1[P];
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < P; ++q) {
            device const uchar* wp = wr[q] + c * 8u;
            const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nan_m[q] |= ab_util::fp8_word_nan_mask(wv.x) | ab_util::fp8_word_nan_mask(wv.y);
            a0[q] = ab_util::fp8_x2(wv.x);      b0[q] = ab_util::fp8_x2(wv.x >> 8);
            a1[q] = ab_util::fp8_x2(wv.y);      b1[q] = ab_util::fp8_x2(wv.y >> 8);
        }
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const uint4 xv = ab_util::load_uint4_tg(x_tg + uint(m) * K, c);
                const float x0 = ab_util::ip_lo(xv.x), x1 = ab_util::ip_hi(xv.x);
                const float x2 = ab_util::ip_lo(xv.y), x3 = ab_util::ip_hi(xv.y);
                const float x4 = ab_util::ip_lo(xv.z), x5 = ab_util::ip_hi(xv.z);
                const float x6 = ab_util::ip_lo(xv.w), x7 = ab_util::ip_hi(xv.w);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) {
                    float d = a0[q].x * x0;
                    d = fma(b0[q].x, x1, d);
                    d = fma(a0[q].y, x2, d);
                    d = fma(b0[q].y, x3, d);
                    d = fma(a1[q].x, x4, d);
                    d = fma(b1[q].x, x5, d);
                    d = fma(a1[q].y, x6, d);
                    d = fma(b1[q].y, x7, d);
                    acc[q][m] += d;
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint any_nan = simd_max(nan_m[q] & 0x80808080u);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = simd_sum(acc[q][m]);
                out_totals[q * MB + m] = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * sc[q]);
            }
        }
    }
}

// 9a. 512-thread (2 parallel 256-thread halves!) base VisitPrepNorm into `x_tg[2 * 2304]` (9.2 KB <= 10.6 KB -> 3 TGs/core!)
inline void visit_prep_norm_512_m2(
    device const ushort* blocks,
    device const ushort* partial,
    device const float*  attn_q,
    device const ushort* norm_w0,
    device const ushort* norm_w1,
    device const ushort* norm_w2,
    device ushort*       out_xq,
    device ushort*       out_xk,
    device ushort*       out_xv,
    device ushort*       out_tap,
    threadgroup ushort*  x_tg,     // [2 * 2304] = 9,216 B
    threadgroup float*   part,     // [2 * 12 * 8] = 768 B
    threadgroup float*   red,      // [2 * 32] = 256 B (Total = 10,240 B <= 10.6 KB!)
    constant ab_util::VisitInProjParams& p,
    uint tgid, uint tid, uint lane, uint sg,
    uint only_q, bool write_this_x) {
    constexpr int NE = 9;
    const uint R = p.T, D = p.D;
    const uint r    = tid >> 8u;     // 0 or 1
    const uint ltid = tid & 255u;    // 0..255
    const uint lsg  = sg  & 7u;      // 0..7
    const bool active = (r < R);
    threadgroup float* part_h = part + r * (12u * 8u);
    threadgroup float* red_h  = red  + r * 32u;
    const bool do_wx     = write_this_x && ((p.flags & 16u) != 0u);
    const bool write_tap = (tgid == 0u) && ((p.flags & 2u) != 0u);

    if ((p.flags & 1u) != 0u) {
        if (active) {
            device const ushort* pr = partial + ulong(r) * D;
            float ss = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = ltid + uint(j) * 256u;
                const float v = (c < D) ? ab_util::bf2f(pr[c]) : 0.0f;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) part_h[lsg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            float tot = 0.0f;
            for (uint q = 0u; q < 8u; ++q) tot += part_h[q];
            const float inv = precise::rsqrt(tot / float(D) + p.eps);
            device const ushort* pr = partial + ulong(r) * D;
            threadgroup ushort* xt  = x_tg + r * D;
            device ushort* ox       = out_xq + ulong(r) * D;
            device ushort* ot       = out_tap + ulong(r) * D;
            for (int j = 0; j < NE; ++j) {
                const uint c = ltid + uint(j) * 256u;
                if (c < D) {
                    const float v = ab_util::bf2f(pr[c]);
                    const ushort bv = ab_util::f2bf(v * inv * ab_util::bf2f(norm_w0[c]));
                    xt[c] = bv;
                    if (do_wx)     ox[c] = bv;
                    if (write_tap) ot[c] = pr[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    const uint NS = p.N_blocks + 1u;
    device const float*  qr = attn_q + ulong(only_q) * D;
    device const ushort* nw = (only_q == 0u) ? norm_w0 : ((only_q == 1u) ? norm_w1 : norm_w2);
    device ushort* ox_base  = (only_q == 0u) ? out_xq  : ((only_q == 1u) ? out_xk  : out_xv);

    if (active) {
        if (write_tap) {
            device const ushort* pr = partial + ulong(r) * D;
            device ushort* ot       = out_tap + ulong(r) * D;
            for (int j = 0; j < NE; ++j) {
                const uint c = ltid + uint(j) * 256u;
                if (c < D) ot[c] = pr[c];
            }
        }
        for (uint n = 0u; n < NS; ++n) {
            device const ushort* src = (n < p.N_blocks)
                ? (blocks + (ulong(n) * R + r) * D)
                : (partial + ulong(r) * D);
            float ss_n = 0.0f, dt_n = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = ltid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                ss_n = fma(x, x, ss_n);
                dt_n = fma((c < D) ? qr[c] : 0.0f, x, dt_n);
            }
            const float s_ss = simd_sum(ss_n);
            const float s_dt = simd_sum(dt_n);
            if (lane == 0u) {
                part_h[n * 8u + lsg]        = s_ss;
                part_h[(NS + n) * 8u + lsg] = s_dt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active && lsg == 0u) {
        const uint n = lane % 8u;
        const bool ok = (lane < 8u) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint q = 0u; q < 8u; ++q) {
                sq += part_h[n * 8u + q];
                dt += part_h[(NS + n) * 8u + q];
            }
        }
        const float wn = precise::rsqrt(sq / float(D) + p.src_eps);
        const float logit = ok ? (dt * wn) : -INFINITY;
        float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(logit - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        if (lane < 8u) red_h[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_reg[9];
    if (active) {
        float coef[6];
        for (uint n = 0u; n < NS; ++n) coef[n] = red_h[n];
        for (int j = 0; j < NE; ++j) m_reg[j] = 0.0f;
        for (uint n = 0u; n < NS; ++n) {
            device const ushort* src = (n < p.N_blocks)
                ? (blocks + (ulong(n) * R + r) * D)
                : (partial + ulong(r) * D);
            const float cn = coef[n];
            for (int j = 0; j < NE; ++j) {
                const uint c = ltid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                m_reg[j] = fma(cn, x, m_reg[j]);
            }
        }
        float ssq = 0.0f;
        for (int j = 0; j < NE; ++j) ssq = fma(m_reg[j], m_reg[j], ssq);
        const float sv = simd_sum(ssq);
        if (lane == 0u) part_h[lsg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        float tot = 0.0f;
        for (uint q = 0u; q < 8u; ++q) tot += part_h[q];
        const float inv = precise::rsqrt(tot / float(D) + p.eps);
        threadgroup ushort* xt = x_tg + r * D;
        device ushort* ox      = ox_base + ulong(r) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = ltid + uint(j) * 256u;
            if (c < D) {
                const ushort bv = ab_util::f2bf(m_reg[j] * inv * ab_util::bf2f(nw[c]));
                xt[c] = bv;
                if (do_wx) ox[c] = bv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#define DEFINE_VISIT_INPROJ_1L_M2(NAME, Q_MAIN)                                                   \
kernel void NAME(device const ushort* blocks    [[buffer(0)]],                                    \
                 device const ushort* partial   [[buffer(1)]],                                    \
                 device const float*  attn_q    [[buffer(2)]],                                    \
                 device const ushort* norm_w0   [[buffer(3)]],                                    \
                 device const ushort* norm_w1   [[buffer(4)]],                                    \
                 device const ushort* norm_w2   [[buffer(5)]],                                    \
                 device const uchar*  w_data    [[buffer(6)]],                                    \
                 device const uchar*  w_scales  [[buffer(7)]],                                    \
                 device const float*  w_amax    [[buffer(8)]],                                    \
                 device ushort*       out_q     [[buffer(9)]],                                    \
                 device ushort*       out_r     [[buffer(10)]],                                   \
                 device ushort*       out_gate  [[buffer(11)]],                                   \
                 device ushort*       out_sink  [[buffer(12)]],                                   \
                 device ushort*       out_k     [[buffer(13)]],                                   \
                 device ushort*       out_v     [[buffer(14)]],                                   \
                 device ushort*       out_kt    [[buffer(15)]],                                   \
                 device ushort*       out_vt    [[buffer(16)]],                                   \
                 device ushort*       out_tap   [[buffer(17)]],                                   \
                 device ushort*       out_xq    [[buffer(18)]],                                   \
                 device ushort*       out_xk    [[buffer(19)]],                                   \
                 device ushort*       out_xv    [[buffer(20)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(21)]],                           \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort x_tg[2 * 2304];                                                            \
    threadgroup float  part[2 * 12 * 8];                                                          \
    threadgroup float  red[2 * 32];                                                               \
    const uint R = p.T, K = p.D, S = p.S;                                                         \
    if (R == 0u || R > 2u) return;                                                                \
    const uint n_total = p.n_q + p.n_r + p.n_gate + p.n_sink + p.n_k + p.n_v + p.n_kt + p.n_vt;   \
    const uint b_r = p.n_q, b_gate = b_r + p.n_r, b_sink = b_gate + p.n_gate;                     \
    const uint b_k = b_sink + p.n_sink, b_v = b_k + p.n_k, b_kt = b_v + p.n_v, b_vt = b_kt + p.n_kt; \
    constexpr bool IS_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                        \
    constexpr uint ROWS_TG = IS_NV ? 64u : 32u;                                                   \
    const uint t_qg_rs = (b_k + ROWS_TG - 1u) / ROWS_TG;                                          \
    const uint t_k     = (p.n_k + ROWS_TG - 1u) / ROWS_TG;                                        \
    const uint t_v     = (p.n_v + ROWS_TG - 1u) / ROWS_TG;                                        \
    const uint t_kt    = (p.n_kt + ROWS_TG - 1u) / ROWS_TG;                                       \
    const uint t_vt    = (p.n_vt + ROWS_TG - 1u) / ROWS_TG;                                       \
    uint tx = tgid, need_s = 0u, row0 = 0u, row_lim = b_k;                                        \
    bool wx_this = (tgid == 0u);                                                                  \
    const uint local_r0 = IS_NV ? (sg * 4u + (lane / 8u)) : (sg * 2u);                            \
    if (tx < t_qg_rs) {                                                                           \
        need_s = 0u; row0 = tx * ROWS_TG + local_r0; row_lim = b_k;                               \
    } else if ((tx -= t_qg_rs) < t_k) {                                                           \
        need_s = (S == 3u) ? 1u : 0u; wx_this = (S == 3u) && (tx == 0u);                          \
        row0 = b_k + tx * ROWS_TG + local_r0; row_lim = b_v;                                      \
    } else if ((tx -= t_k) < t_v) {                                                               \
        need_s = (S == 3u) ? 2u : 0u; wx_this = (S == 3u) && (tx == 0u);                          \
        row0 = b_v + tx * ROWS_TG + local_r0; row_lim = b_kt;                                     \
    } else if ((tx -= t_v) < t_kt) {                                                              \
        need_s = (S == 3u) ? 1u : 0u; wx_this = (S == 3u) && (t_k == 0u) && (tx == 0u);           \
        row0 = b_kt + tx * ROWS_TG + local_r0; row_lim = b_vt;                                    \
    } else if ((tx -= t_kt) < t_vt) {                                                             \
        need_s = (S == 3u) ? 2u : 0u; wx_this = (S == 3u) && (t_v == 0u) && (tx == 0u);           \
        row0 = b_vt + tx * ROWS_TG + local_r0; row_lim = n_total;                                 \
    } else {                                                                                      \
        return;                                                                                   \
    }                                                                                             \
    visit_prep_norm_512_m2(blocks, partial, attn_q, norm_w0, norm_w1, norm_w2,                    \
                           out_xq, out_xk, out_xv, out_tap, x_tg, part, red, p,                   \
                           tgid, tid, lane, sg, need_s, wx_this);                                 \
    if (row0 >= row_lim) return;                                                                  \
    uint wbase = 0u, srow = row0, snrows = p.n_q;                                                 \
    device ushort* Y = out_q;                                                                     \
    if (row0 < b_r)         { Y = out_q;    wbase = 0u;     srow = row0;          snrows = p.n_q; }    \
    else if (row0 < b_gate) { Y = out_r;    wbase = b_r;    srow = row0 - b_r;    snrows = p.n_r; }    \
    else if (row0 < b_sink) { Y = out_gate; wbase = b_gate; srow = row0 - b_gate; snrows = p.n_gate; } \
    else if (row0 < b_k)    { Y = out_sink; wbase = b_sink; srow = row0 - b_sink; snrows = p.n_sink; } \
    else if (row0 < b_v)    { Y = out_k;    wbase = b_k;    srow = row0 - b_k;    snrows = p.n_k; }    \
    else if (row0 < b_kt)   { Y = out_v;    wbase = b_v;    srow = row0 - b_v;    snrows = p.n_v; }    \
    else if (row0 < b_vt)   { Y = out_kt;   wbase = b_kt;   srow = row0 - b_kt;   snrows = p.n_kt; }   \
    else                    { Y = out_vt;   wbase = b_vt;   srow = row0 - b_vt;   snrows = p.n_vt; }   \
    if constexpr (IS_NV) {                                                                        \
        const float gs = ab_util::nv_global_scale(w_amax[0], p.outer_denom);                      \
        tg_rows_nvfp4_mr<2>(w_data, w_scales, gs, wbase, srow, snrows, x_tg, Y, K, R, lane,       \
                            ((p.flags & 128u) != 0u) ? w_amax : nullptr, p.outer_denom);          \
    } else {                                                                                      \
        (void)w_amax;                                                                             \
        float totals[2 * 2];                                                                      \
        if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_mr<2, false>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, R, lane, totals); \
        else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_mr<2, true>(w_data, (device const uint*)w_scales, n_total, wbase, srow, snrows, x_tg, K, R, lane, totals); \
        else tg_rows_fp8_mr<2>(w_data, (device const float*)w_scales, wbase, srow, snrows, x_tg, K, R, lane, totals); \
        if (lane == 0u) {                                                                         \
            for (uint q = 0u; q < 2u; ++q) {                                                      \
                if (srow + q < snrows) {                                                          \
                    for (uint m = 0u; m < R; ++m) Y[ulong(m) * snrows + srow + q] = ab_util::f2bf(totals[q * 2u + m]); \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
}

DEFINE_VISIT_INPROJ_1L_M2(ink_visit_inproj_bf16_m2,  0u)
DEFINE_VISIT_INPROJ_1L_M2(ink_visit_inproj_p12_m2,   3u)
DEFINE_VISIT_INPROJ_1L_M2(ink_visit_inproj_fp8_m2,   4u)
DEFINE_VISIT_INPROJ_1L_M2(ink_visit_inproj_nvfp4_m2, 6u)

#define DEFINE_VISIT_INPROJ_SPLIT_1L_M2(NAME, Q_MAIN)                                             \
kernel void NAME(device const ushort* blocks    [[buffer(0)]],                                    \
                 device const ushort* partial   [[buffer(1)]],                                    \
                 device const float*  attn_q    [[buffer(2)]],                                    \
                 device const ushort* norm_w0   [[buffer(3)]],                                    \
                 device const ushort* norm_w1   [[buffer(4)]],                                    \
                 device const ushort* norm_w2   [[buffer(5)]],                                    \
                 device const uchar*  wm_data   [[buffer(6)]],                                    \
                 device const uchar*  wm_scales [[buffer(7)]],                                    \
                 device const float*  wm_amax   [[buffer(8)]],                                    \
                 device const uchar*  wr_data   [[buffer(9)]],                                    \
                 device const uchar*  wr_scales [[buffer(10)]],                                   \
                 device const uchar*  ws_data   [[buffer(11)]],                                   \
                 device const uchar*  ws_scales [[buffer(12)]],                                   \
                 device const uchar*  wt_data   [[buffer(13)]],                                   \
                 device const uchar*  wt_scales [[buffer(14)]],                                   \
                 device ushort*       out_q     [[buffer(15)]],                                   \
                 device ushort*       out_r     [[buffer(16)]],                                   \
                 device ushort*       out_gate  [[buffer(17)]],                                   \
                 device ushort*       out_sink  [[buffer(18)]],                                   \
                 device ushort*       out_k     [[buffer(19)]],                                   \
                 device ushort*       out_v     [[buffer(20)]],                                   \
                 device ushort*       out_kt    [[buffer(21)]],                                   \
                 device ushort*       out_vt    [[buffer(22)]],                                   \
                 device ushort*       out_tap   [[buffer(23)]],                                   \
                 device ushort*       out_xq    [[buffer(24)]],                                   \
                 device ushort*       out_xk    [[buffer(25)]],                                   \
                 device ushort*       out_xv    [[buffer(26)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(27)]],                           \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort x_tg[2 * 2304];                                                            \
    threadgroup float  part[2 * 12 * 8];                                                          \
    threadgroup float  red[2 * 32];                                                               \
    const uint R = p.T, K = p.D, S = p.S;                                                         \
    if (R == 0u || R > 2u) return;                                                                \
    const uint n_main = p.n_q + p.n_gate + p.n_k + p.n_v;                                         \
    const bool is_full = (p.flags & 4u) != 0u;                                                    \
    constexpr bool MAIN_NV = (Q_MAIN == 1u || Q_MAIN == 6u);                                      \
    constexpr uint MAIN_RTG = MAIN_NV ? 64u : 32u;                                                \
    const uint t_q    = p.n_q    / MAIN_RTG;                                                      \
    const uint t_gate = p.n_gate / MAIN_RTG;                                                      \
    const uint t_k    = p.n_k    / MAIN_RTG;                                                      \
    const uint t_v    = p.n_v    / MAIN_RTG;                                                      \
    const uint t_main = (n_main + MAIN_RTG - 1u) / MAIN_RTG;                                      \
    const uint t_r    = (p.n_r    + 31u) / 32u;                                                   \
    const uint t_sink = (p.n_sink + 31u) / 32u;                                                   \
    const uint t_kt   = is_full ? ((p.n_kt + 31u) / 32u) : 0u;                                    \
    const uint t_vt   = is_full ? ((p.n_vt + 31u) / 32u) : 0u;                                    \
    if (tgid >= t_main + t_r + t_sink + t_kt + t_vt) return;                                      \
    uint need_s = 0u;                                                                             \
    bool wx_this = (tgid == 0u);                                                                  \
    if (S == 3u) {                                                                                \
        if (tgid >= t_q + t_gate && tgid < t_q + t_gate + t_k) { need_s = 1u; wx_this = (tgid == t_q + t_gate); } \
        else if (tgid >= t_q + t_gate + t_k && tgid < t_main)  { need_s = 2u; wx_this = (tgid == t_q + t_gate + t_k); } \
        else if (tgid >= t_main + t_r + t_sink) {                                                 \
            const uint off_t = tgid - (t_main + t_r + t_sink);                                    \
            if (off_t < t_kt) { need_s = 1u; wx_this = (t_k == 0u && off_t == 0u); }              \
            else              { need_s = 2u; wx_this = (t_v == 0u && off_t == t_kt); }            \
        }                                                                                         \
    }                                                                                             \
    visit_prep_norm_512_m2(blocks, partial, attn_q, norm_w0, norm_w1, norm_w2,                    \
                           out_xq, out_xk, out_xv, out_tap, x_tg, part, red, p,                   \
                           tgid, tid, lane, sg, need_s, wx_this);                                 \
    uint tx = tgid;                                                                               \
    if (tx < t_main) {                                                                            \
        if constexpr (MAIN_NV) {                                                                  \
            const uint gr = tx * 64u + sg * 4u + (lane / 8u);                                     \
            if (gr >= n_main) return;                                                             \
            uint sub_idx = 0u, wbase = 0u, srow = gr, snrows = p.n_q;                             \
            device ushort* Y = out_q;                                                             \
            if (gr < p.n_q) { sub_idx = 0u; wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }   \
            else if (gr < p.n_q + p.n_gate) { sub_idx = 1u; wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { sub_idx = 2u; wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { sub_idx = 3u; wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            const uint ai = ((p.flags & 64u) != 0u) ? sub_idx : 0u;                               \
            const float gs = ab_util::nv_global_scale(wm_amax[ai], p.outer_denom);                \
            tg_rows_nvfp4_mr<2>(wm_data, wm_scales, gs, wbase, srow, snrows, x_tg, Y, K, R, lane, \
                                ((p.flags & 128u) != 0u) ? wm_amax : nullptr, p.outer_denom);     \
            return;                                                                               \
        } else {                                                                                  \
            (void)wm_amax;                                                                        \
            const uint gr = (tx * 16u + sg) * 2u;                                                 \
            if (gr >= n_main) return;                                                             \
            uint wbase = 0u, srow = gr, snrows = p.n_q;                                           \
            device ushort* Y = out_q;                                                             \
            if (gr < p.n_q) { wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }                 \
            else if (gr < p.n_q + p.n_gate) { wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; } \
            else if (gr < p.n_q + p.n_gate + p.n_k) { wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; } \
            else { wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; } \
            float totals[2 * 2];                                                                  \
            if constexpr (Q_MAIN == 0u) tg_rows_bf16_p12_mr<2, false>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, R, lane, totals); \
            else if constexpr (Q_MAIN == 3u) tg_rows_bf16_p12_mr<2, true>(wm_data, (device const uint*)wm_scales, n_main, wbase, srow, snrows, x_tg, K, R, lane, totals); \
            else tg_rows_fp8_mr<2>(wm_data, (device const float*)wm_scales, wbase, srow, snrows, x_tg, K, R, lane, totals); \
            if (lane == 0u) {                                                                     \
                for (uint q = 0u; q < 2u; ++q) {                                                  \
                    if (srow + q < snrows) {                                                      \
                        for (uint m = 0u; m < R; ++m) Y[ulong(m) * snrows + srow + q] = ab_util::f2bf(totals[q * 2u + m]); \
                    }                                                                             \
                }                                                                                 \
            }                                                                                     \
            return;                                                                               \
        }                                                                                         \
    }                                                                                             \
    tx -= t_main;                                                                                 \
    device const uchar* wd = wr_data;                                                             \
    device const uchar* ws = wr_scales;                                                           \
    uint qkind = p.quant_r, nrows_w = p.n_r, wbase = 0u, srow = 0u, snrows = p.n_r;               \
    device ushort* Y = out_r;                                                                     \
    if (tx < t_r) {                                                                               \
        srow = (tx * 16u + sg) * 2u;                                                              \
        if (srow >= p.n_r) return;                                                                \
    } else if ((tx -= t_r) < t_sink) {                                                            \
        wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;                   \
        srow = (tx * 16u + sg) * 2u; snrows = p.n_sink; Y = out_sink;                             \
        if (srow >= p.n_sink) return;                                                             \
    } else if ((tx -= t_sink) < t_kt) {                                                           \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;            \
        wbase = 0u; srow = (tx * 16u + sg) * 2u; snrows = p.n_kt; Y = out_kt;                     \
        if (srow >= p.n_kt) return;                                                               \
    } else if ((tx -= t_kt) < t_vt) {                                                             \
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;            \
        wbase = p.n_kt; srow = (tx * 16u + sg) * 2u; snrows = p.n_vt; Y = out_vt;                 \
        if (srow >= p.n_vt) return;                                                               \
    } else {                                                                                      \
        return;                                                                                   \
    }                                                                                             \
    float totals[2 * 2];                                                                          \
    if (qkind == 3u) tg_rows_bf16_p12_mr<2, true>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, R, lane, totals); \
    else if (qkind == 0u) tg_rows_bf16_p12_mr<2, false>(wd, (device const uint*)ws, nrows_w, wbase, srow, snrows, x_tg, K, R, lane, totals); \
    else tg_rows_fp8_mr<2>(wd, (device const float*)ws, wbase, srow, snrows, x_tg, K, R, lane, totals); \
    if (lane == 0u) {                                                                             \
        for (uint q = 0u; q < 2u; ++q) {                                                          \
            if (srow + q < snrows) {                                                              \
                for (uint m = 0u; m < R; ++m) Y[ulong(m) * snrows + srow + q] = ab_util::f2bf(totals[q * 2u + m]); \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
}

DEFINE_VISIT_INPROJ_SPLIT_1L_M2(ink_visit_inproj_split_bf16_m2,  0u)
DEFINE_VISIT_INPROJ_SPLIT_1L_M2(ink_visit_inproj_split_p12_m2,   3u)
DEFINE_VISIT_INPROJ_SPLIT_1L_M2(ink_visit_inproj_split_fp8_m2,   4u)
DEFINE_VISIT_INPROJ_SPLIT_1L_M2(ink_visit_inproj_split_nvfp4_m2, 6u)

// ============================================================================
// 11. v0.14.0 Target 1: Zero-Redundant-Read 100%-Active-Warp LoopPrepDown
//     & 8-Lane-Parallel LoopGF & K-Tiled Fused-Norm InProjSplit (STRICT 0-bit-diff!)
// ============================================================================

// Piece 1A: BF16-Specialized 3-TG/Core LoopPrepDown (`pair_tg[4608] = 9.2 KB`, zero quant branch, `U=3` `bfloat4`!).
// Grid: (down_tgs, S, R), 256 threads/TG. 0-bit identical to `ink_loop_prep_down_fused`!
kernel void ink_loop_prep_down_v14_bf16(
    device const ushort* blocks   [[buffer(0)]],
    device const ushort* partial  [[buffer(1)]],
    device const ushort* addend   [[buffer(2)]],
    device const float*  queries  [[buffer(3)]],
    device const float*  msgs     [[buffer(4)]],
    device const uchar*  d0       [[buffer(5)]],  device const uchar* s0 [[buffer(6)]],
    device const uchar*  d1       [[buffer(7)]],  device const uchar* s1 [[buffer(8)]],
    device const uchar*  d2       [[buffer(9)]],  device const uchar* s2 [[buffer(10)]],
    device float*        dest_out [[buffer(11)]],
    device ushort*       h_out    [[buffer(12)]],
    device ushort*       out_tap  [[buffer(13)]],
    constant ab_util::AttnResParams& p [[buffer(14)]],
    uint3 tg    [[threadgroup_position_in_grid]],
    uint3 ngrid [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]]) {
    (void)s0; (void)s1; (void)s2;
    const uint gx = tg.x, s = tg.y, r = tg.z;
    const uint R = p.T, D = p.D, K = 2u * D;
    if (s >= p.S || r >= R || R > 16u) return;

    alignas(16) threadgroup ushort pair_tg[4608]; // 9,216 B <= 10.6 KB -> 3 TGs/core = 24 warps/core!
    threadgroup float part[12 * 8];
    threadgroup float red[16];
    constexpr int NE = 9;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const bool has_addend = (p.flags & 1u) != 0u;
    const bool is_first   = (p.flags & 4u) != 0u;
    const bool is_layer0  = (p.flags & 8u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    const uint rows_per_tg = p.G / ngrid.x;
    const uint g_row = gx * rows_per_tg + sg;
    device const uchar* wd_p = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);

    if (gx == 0u && s == 0u && (p.flags & 16u) != 0u) {
        for (uint c = tid; c < D; c += 256u) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
    }

    if (!is_layer0) {
        device const float* qr = queries + ulong(ds) * D;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                ss = fma(x, x, ss);
                dt = fma((c < D) ? qr[c] : 0.0f, x, dt);
            }
            ss = simd_sum(ss);
            dt = simd_sum(dt);
            if (lane == 0u) {
                part[n * 8u + sg]        = ss;
                part[(NS + n) * 8u + sg] = dt;
            }
        }
        {
            device const ushort* pr_s = partial + ulong(r) * D;
            device const ushort* ad_s = addend  + ulong(r) * D;
            if (is_first) {
                float ss0_p = 0.0f, dt0_p = 0.0f, ss1_p = 0.0f, dt1_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float qv = (c < D) ? qr[c] : 0.0f;
                    const float x0 = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
                    const float x1 = (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f;
                    ss0_p = fma(x0, x0, ss0_p); dt0_p = fma(qv, x0, dt0_p);
                    ss1_p = fma(x1, x1, ss1_p); dt1_p = fma(qv, x1, dt1_p);
                }
                ss0_p = simd_sum(ss0_p); dt0_p = simd_sum(dt0_p);
                ss1_p = simd_sum(ss1_p); dt1_p = simd_sum(dt1_p);
                if (lane == 0u) {
                    const uint n0 = p.N_blocks, n1 = p.N_blocks + 1u;
                    part[n0 * 8u + sg]        = ss0_p;
                    part[(NS + n0) * 8u + sg] = dt0_p;
                    part[n1 * 8u + sg]        = ss1_p;
                    part[(NS + n1) * 8u + sg] = dt1_p;
                }
            } else {
                float ss_p = 0.0f, dt_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                    ss_p = fma(x, x, ss_p);
                    dt_p = fma((c < D) ? qr[c] : 0.0f, x, dt_p);
                }
                ss_p = simd_sum(ss_p); dt_p = simd_sum(dt_p);
                if (lane == 0u) {
                    const uint n0 = p.N_blocks;
                    part[n0 * 8u + sg]        = ss_p;
                    part[(NS + n0) * 8u + sg] = dt_p;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint q = 0u; q < 8u; ++q) {
                    sq += part[lane * 8u + q];
                    dt += part[(NS + lane) * 8u + q];
                }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float logit = ok ? (dt * wn) : -INFINITY;
            float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float ex = ok ? precise::exp(logit - mx) : 0.0f;
            float se = ex + simd_shuffle_xor(ex, ushort(1));
            se += simd_shuffle_xor(se, ushort(2));
            se += simd_shuffle_xor(se, ushort(4));
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* mr = msgs + (ulong(s) * R + r) * D;
    float dv_reg[9];
    if (is_layer0) {
        device const ushort* pr_s = partial + ulong(r) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            dv_reg[j] = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
        }
    } else {
        for (int j = 0; j < NE; ++j) dv_reg[j] = 0.0f;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            const float cn = red[n];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(cn, (c < D) ? ab_util::bf2f(src[c]) : 0.0f, dv_reg[j]);
            }
        }
        device const ushort* pr_s = partial + ulong(r) * D;
        device const ushort* ad_s = addend  + ulong(r) * D;
        if (is_first) {
            const float c0 = red[p.N_blocks], c1 = red[p.N_blocks + 1u];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(c0, (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f, dv_reg[j]);
                dv_reg[j] = fma(c1, (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f, dv_reg[j]);
            }
        } else {
            const float c0 = red[p.N_blocks];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                dv_reg[j] = fma(c0, x, dv_reg[j]);
            }
        }
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            const float dv = dv_reg[j];
            const float mv_x = mr[c];
            if (gx == 0u && (p.Sd > 1u || s == 0u)) dest_out[(ulong(ds) * R + r) * D + c] = dv;
            ss0 = fma(dv, dv, ss0);
            ss1 = fma(mv_x, mv_x, ss1);
        }
    }
    const float s0v = simd_sum(ss0), s1v = simd_sum(ss1);
    if (lane == 0u) { part[sg] = s0v; part[8u + sg] = s1v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = 0u; q < 8u; ++q) {
        acc0 += part[q];
        acc1 += part[8u + q];
    }
    const float wd = precise::rsqrt(acc0 / float(D) + p.src_eps);
    const float wm = precise::rsqrt(acc1 / float(D) + p.src_eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            pair_tg[c]     = ab_util::f2bf(dv_reg[j] * wd);
            pair_tg[D + c] = ab_util::f2bf(mr[c]     * wm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < rows_per_tg && g_row < p.G) {
        const uint k8 = K >> 3u; // 576 = 6 * 96
        device const uint4* wr_bf = (device const uint4*)wd_p + ulong(g_row) * k8;
        constexpr uint U = 3u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        float acc = 0.0f;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) {
                const uint ci = c + 32u * u;
                const uint4 wv = wr_bf[ci];
                const uint4 xv = ab_util::load_uint4_tg(pair_tg, ci);
                acc += ab_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)),
                                        float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(xv.zw)));
            }
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
            const uint4 wv = wr_bf[c];
            const uint4 xv = ab_util::load_uint4_tg(pair_tg, c);
            acc += ab_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)),
                                    float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(xv.zw)));
        }
        const float val = simd_sum(acc);
        if (lane == 0u) h_out[(ulong(s) * R + r) * p.G + g_row] = ab_util::f2bf(val);
    }
}

// v0.14.0 8-Lane-Parallel LoopGF (`sub == lr` executes tanh + dest/msg/y_ws across ALL R<=8 lanes simultaneously!):
// 0-bit identical to `ink_loop_gf_par_l2` & `ink_loop_gf_par` across R=1..16 and all quant kinds!
// Grid: (72, S, 1), 256 threads/TG.
template <bool BF16_ONLY>
inline void loop_gf_v14_impl(
    device const float*  dest,
    device const float*  msg,
    device const ushort* h_in,
    device const uchar*  g0d, device const uchar* g0s,
    device const uchar*  f0d, device const uchar* f0s,
    device const uchar*  g1d, device const uchar* g1s,
    device const uchar*  f1d, device const uchar* f1s,
    device const uchar*  g2d, device const uchar* g2s,
    device const uchar*  f2d, device const uchar* f2s,
    device float*        y_ws,
    device float*        ss_ws,
    constant ab_util::AttnResParams& p,
    threadgroup ushort*  h_tg,
    threadgroup float*   part,
    uint2 tg, uint2 ngrid, uint tid, uint lane, uint sg) {
    const uint s = tg.y, tx = tg.x, ntx = ngrid.x;
    const uint D = p.D, R = min(p.T, 16u), G = p.G;
    const uint ds = (p.Sd == 1u) ? 0u : s;

    device const uchar* gd = (s == 0u) ? g0d : ((s == 1u) ? g1d : g2d);
    device const uchar* gs = (s == 0u) ? g0s : ((s == 1u) ? g1s : g2s);
    device const uchar* fd = (s == 0u) ? f0d : ((s == 1u) ? f1d : f2d);
    device const uchar* fs = (s == 0u) ? f0s : ((s == 1u) ? f1s : f2s);

    const uint sub = lane & 7u;
    const uint grp = lane >> 3u;
    const uint c   = tx * 32u + sg * 4u + grp;
    const bool on  = c < D;
    const uint k8  = 8u;

    if (R == 1u) {
        const uint4 xv = ((device const uint4*)(h_in + ulong(s) * G))[sub];
        float gn = 0.0f, fg = 0.0f;
        uint nm_g = 0u, nm_f = 0u;
        float g_mul = 1.0f, f_mul = 1.0f;
        if (on) {
            if constexpr (BF16_ONLY) {
                const uint4 wg4 = ((device const uint4*)gd)[ulong(c) * k8 + sub];
                const uint4 wf4 = ((device const uint4*)fd)[ulong(c) * k8 + sub];
                const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                gn = ab_util::dot8_f4(float4(as_type<bfloat4>(wg4.xy)), float4(as_type<bfloat4>(wg4.zw)), x0, x1);
                fg = ab_util::dot8_f4(float4(as_type<bfloat4>(wf4.xy)), float4(as_type<bfloat4>(wf4.zw)), x0, x1);
            } else {
                if (p.q_gain == 0u) {
                    gn = ab_util::dot8_u4(((device const uint4*)gd)[ulong(c) * k8 + sub], xv);
                } else if (p.q_gain == 3u) {
                    gn = ab_util::dot8_u4(ab_util::p12_load(ab_util::p12_row(gd, (device const uint*)gs, D, c, k8), sub), xv);
                } else {
                    gn = ab_util::fp8_dot8_fast(((device const uint2*)gd)[ulong(c) * k8 + sub], xv, nm_g);
                    g_mul = ((device const float*)gs)[c] * 256.0f;
                }
                if (p.q_forget == 0u) {
                    fg = ab_util::dot8_u4(((device const uint4*)fd)[ulong(c) * k8 + sub], xv);
                } else if (p.q_forget == 3u) {
                    fg = ab_util::dot8_u4(ab_util::p12_load(ab_util::p12_row(fd, (device const uint*)fs, D, c, k8), sub), xv);
                } else {
                    fg = ab_util::fp8_dot8_fast(((device const uint2*)fd)[ulong(c) * k8 + sub], xv, nm_f);
                    f_mul = ((device const float*)fs)[c] * 256.0f;
                }
            }
        }
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        if constexpr (!BF16_ONLY) {
            if (p.q_gain == 4u) {
                nm_g |= simd_shuffle_xor(nm_g, ushort(1));
                nm_g |= simd_shuffle_xor(nm_g, ushort(2));
                nm_g |= simd_shuffle_xor(nm_g, ushort(4));
            }
            if (p.q_forget == 4u) {
                nm_f |= simd_shuffle_xor(nm_f, ushort(1));
                nm_f |= simd_shuffle_xor(nm_f, ushort(2));
                nm_f |= simd_shuffle_xor(nm_f, ushort(4));
            }
        }
        float y_sq = 0.0f;
        if (on && sub == 0u) {
            if constexpr (!BF16_ONLY) {
                gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
                fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            }
            const float dv = dest[ulong(ds) * D + c];
            const float mv = msg[ulong(s) * D + c];
            const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            y_ws[ulong(s) * D + c] = y;
            y_sq = y * y;
        }
        y_sq += simd_shuffle_xor(y_sq, ushort(8));
        y_sq += simd_shuffle_xor(y_sq, ushort(16));
        if (lane == 0u) part[sg] = y_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint q = 0u; q < 8u; ++q) t += part[q];
            ss_ws[ulong(s) * ntx + tx] = t;
        }
        return;
    }

    for (uint i = tid; i < R * G; i += 256u) h_tg[i] = h_in[ulong(s) * R * G + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 wg0(0.0f), wg1(0.0f), wf0(0.0f), wf1(0.0f);
    uint nm_g_row = 0u, nm_f_row = 0u;
    float g_mul = 1.0f, f_mul = 1.0f;
    if (on) {
        if constexpr (BF16_ONLY) {
            const uint4 wg4 = ((device const uint4*)gd)[ulong(c) * k8 + sub];
            const uint4 wf4 = ((device const uint4*)fd)[ulong(c) * k8 + sub];
            wg0 = float4(as_type<bfloat4>(wg4.xy));
            wg1 = float4(as_type<bfloat4>(wg4.zw));
            wf0 = float4(as_type<bfloat4>(wf4.xy));
            wf1 = float4(as_type<bfloat4>(wf4.zw));
        } else {
            if (p.q_gain == 0u || p.q_gain == 3u) {
                const uint4 wg4 = (p.q_gain == 0u)
                    ? ((device const uint4*)gd)[ulong(c) * k8 + sub]
                    : ab_util::p12_load(ab_util::p12_row(gd, (device const uint*)gs, D, c, k8), sub);
                wg0 = float4(as_type<bfloat4>(wg4.xy));
                wg1 = float4(as_type<bfloat4>(wg4.zw));
            } else {
                const uint2 wg2 = ((device const uint2*)gd)[ulong(c) * k8 + sub];
                nm_g_row = ab_util::fp8_word_nan_mask(wg2.x) | ab_util::fp8_word_nan_mask(wg2.y);
                const float2 ga0 = ab_util::fp8_x2(wg2.x), gb0 = ab_util::fp8_x2(wg2.x >> 8);
                const float2 ga1 = ab_util::fp8_x2(wg2.y), gb1 = ab_util::fp8_x2(wg2.y >> 8);
                wg0 = float4(ga0.x, gb0.x, ga0.y, gb0.y);
                wg1 = float4(ga1.x, gb1.x, ga1.y, gb1.y);
                g_mul = ((device const float*)gs)[c] * 256.0f;
            }
            if (p.q_forget == 0u || p.q_forget == 3u) {
                const uint4 wf4 = (p.q_forget == 0u)
                    ? ((device const uint4*)fd)[ulong(c) * k8 + sub]
                    : ab_util::p12_load(ab_util::p12_row(fd, (device const uint*)fs, D, c, k8), sub);
                wf0 = float4(as_type<bfloat4>(wf4.xy));
                wf1 = float4(as_type<bfloat4>(wf4.zw));
            } else {
                const uint2 wf2 = ((device const uint2*)fd)[ulong(c) * k8 + sub];
                nm_f_row = ab_util::fp8_word_nan_mask(wf2.x) | ab_util::fp8_word_nan_mask(wf2.y);
                const float2 fa0 = ab_util::fp8_x2(wf2.x), fb0 = ab_util::fp8_x2(wf2.x >> 8);
                const float2 fa1 = ab_util::fp8_x2(wf2.y), fb1 = ab_util::fp8_x2(wf2.y >> 8);
                wf0 = float4(fa0.x, fb0.x, fa0.y, fb0.y);
                wf1 = float4(fa1.x, fb1.x, fa1.y, fb1.y);
                f_mul = ((device const float*)fs)[c] * 256.0f;
            }
        }
    }
    bool g_nan = false, f_nan = false;
    if constexpr (!BF16_ONLY) {
        if (p.q_gain == 4u) {
            nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(1));
            nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(2));
            nm_g_row |= simd_shuffle_xor(nm_g_row, ushort(4));
            g_nan = ((nm_g_row & 0x80808080u) != 0u);
        }
        if (p.q_forget == 4u) {
            nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(1));
            nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(2));
            nm_f_row |= simd_shuffle_xor(nm_f_row, ushort(4));
            f_nan = ((nm_f_row & 0x80808080u) != 0u);
        }
    }

    for (uint r0 = 0u; r0 < R; r0 += 8u) {
        const uint nr = min(8u, R - r0);
        float gn_my = 0.0f, fg_my = 0.0f;
        for (uint lr = 0u; lr < nr; ++lr) {
            const uint4 xv = ab_util::load_uint4_tg(h_tg + (r0 + lr) * G, sub);
            const float4 x0 = float4(as_type<bfloat4>(xv.xy));
            const float4 x1 = float4(as_type<bfloat4>(xv.zw));
            float gn = on ? ab_util::dot8_f4(wg0, wg1, x0, x1) : 0.0f;
            float fg = on ? ab_util::dot8_f4(wf0, wf1, x0, x1) : 0.0f;
            gn += simd_shuffle_xor(gn, ushort(1));
            gn += simd_shuffle_xor(gn, ushort(2));
            gn += simd_shuffle_xor(gn, ushort(4));
            fg += simd_shuffle_xor(fg, ushort(1));
            fg += simd_shuffle_xor(fg, ushort(2));
            fg += simd_shuffle_xor(fg, ushort(4));
            if (sub == lr) { gn_my = gn; fg_my = fg; }
        }
        float y_sq = 0.0f;
        if (on && sub < nr) {
            if constexpr (!BF16_ONLY) {
                gn_my = g_nan ? as_type<float>(0x7FC00000u) : (gn_my * g_mul);
                fg_my = f_nan ? as_type<float>(0x7FC00000u) : (fg_my * f_mul);
            }
            const uint r = r0 + sub;
            const float dv = dest[(ulong(ds) * R + r) * D + c];
            const float mv = msg[(ulong(s) * R + r) * D + c];
            const float y  = (1.0f - precise::tanh(fg_my)) * dv + precise::tanh(gn_my) * mv;
            y_ws[(ulong(s) * R + r) * D + c] = y;
            y_sq = y * y;
        }
        y_sq += simd_shuffle_xor(y_sq, ushort(8));
        y_sq += simd_shuffle_xor(y_sq, ushort(16));
        if (grp == 0u && sub < nr) part[(r0 + sub) * 8u + sg] = y_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; ++q) t += part[tid * 8u + q];
        ss_ws[(ulong(s) * R + tid) * ntx + tx] = t;
    }
}

kernel void ink_loop_gf_v14_bf16(device const float*  dest  [[buffer(0)]],
                                 device const float*  msg   [[buffer(1)]],
                                 device const ushort* h_in  [[buffer(2)]],
                                 device const uchar*  g0d   [[buffer(3)]],  device const uchar* g0s [[buffer(4)]],
                                 device const uchar*  f0d   [[buffer(5)]],  device const uchar* f0s [[buffer(6)]],
                                 device const uchar*  g1d   [[buffer(7)]],  device const uchar* g1s [[buffer(8)]],
                                 device const uchar*  f1d   [[buffer(9)]],  device const uchar* f1s [[buffer(10)]],
                                 device const uchar*  g2d   [[buffer(11)]], device const uchar* g2s [[buffer(12)]],
                                 device const uchar*  f2d   [[buffer(13)]], device const uchar* f2s [[buffer(14)]],
                                 device float*        y_ws  [[buffer(15)]],
                                 device float*        ss_ws [[buffer(16)]],
                                 constant ab_util::AttnResParams& p [[buffer(17)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint2 ngrid [[threadgroups_per_grid]],
                                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort h_tg[16 * 64];
    threadgroup float  part[16 * 8];
    loop_gf_v14_impl<true>(dest, msg, h_in, g0d, g0s, f0d, f0s, g1d, g1s, f1d, f1s, g2d, g2s, f2d, f2s,
                           y_ws, ss_ws, p, h_tg, part, tg, ngrid, tid, lane, sg);
}

kernel void ink_loop_gf_v14_gen(device const float*  dest  [[buffer(0)]],
                                device const float*  msg   [[buffer(1)]],
                                device const ushort* h_in  [[buffer(2)]],
                                device const uchar*  g0d   [[buffer(3)]],  device const uchar* g0s [[buffer(4)]],
                                device const uchar*  f0d   [[buffer(5)]],  device const uchar* f0s [[buffer(6)]],
                                device const uchar*  g1d   [[buffer(7)]],  device const uchar* g1s [[buffer(8)]],
                                device const uchar*  f1d   [[buffer(9)]],  device const uchar* f1s [[buffer(10)]],
                                device const uchar*  g2d   [[buffer(11)]], device const uchar* g2s [[buffer(12)]],
                                device const uchar*  f2d   [[buffer(13)]], device const uchar* f2s [[buffer(14)]],
                                device float*        y_ws  [[buffer(15)]],
                                device float*        ss_ws [[buffer(16)]],
                                constant ab_util::AttnResParams& p [[buffer(17)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint2 ngrid [[threadgroups_per_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort h_tg[16 * 64];
    threadgroup float  part[16 * 8];
    loop_gf_v14_impl<false>(dest, msg, h_in, g0d, g0s, f0d, f0s, g1d, g1s, f1d, f1s, g2d, g2s, f2d, f2s,
                            y_ws, ss_ws, p, h_tg, part, tg, ngrid, tid, lane, sg);
}

// ============================================================================
// Piece 1D: v0.14.0 K-Tiled TG-SRAM Fused-Norm InProjSplit (R = 2..16, STRICT 0-bit-diff!)
//   - Fuses `flags & 256u` (`RMSNorm(y_ws, ss_ws)`) directly into `x_tg[MB * 768]` K-tile load ->
//     ELIMINATES `24` `ink_loop_norm_from_y_ss` dispatches + `24` barriers on `inproj_loop R=2..16`!
//   - Hoists `nv_dense_unpack8_h4` ONCE across ALL rows for BOTH `m4` (`R=2..4`) AND `m8` (`R=5..8`)!
//   - Only 3 K-tiles of `768` for `D=2304` (exact multiple of `32*8=256` -> 0-bit-diff vs R=1!).
//   - Native `float4(as_type<bfloat4>(...))` on all quant paths (NVFP4, FP8, BF16, P12).
// ============================================================================

template <int MB, uint Q_MAIN, int NSG_NV = 8, bool USE_F4W = false>
inline void in_proj_split_v14_impl(
    device ushort*       x_q,
    device ushort*       x_k,
    device ushort*       x_v,
    device const uchar*  wm_data,
    device const uchar*  wm_scales,
    device const float*  wm_amax,
    device const uchar*  wr_data,
    device const uchar*  wr_scales,
    device const uchar*  ws_data,
    device const uchar*  ws_scales,
    device const uchar*  wt_data,
    device const uchar*  wt_scales,
    device ushort*       out_q,
    device ushort*       out_r,
    device ushort*       out_gate,
    device ushort*       out_sink,
    device ushort*       out_k,
    device ushort*       out_v,
    device ushort*       out_kt,
    device ushort*       out_vt,
    device const float*  y_ws,
    device const float*  ss_ws,
    device const ushort* norm_w0,
    device const ushort* norm_w1,
    device const ushort* norm_w2,
    constant ab_util::VisitInProjParams& p,
    threadgroup ushort*  x_tg,   // [MB * 768] (6 KB @ MB=4, 12 KB @ MB=8)
    threadgroup float*   inv_s,  // [MB]
    uint2 tg, uint tid, uint sg, uint lane) {
    constexpr bool MAIN_NV  = (Q_MAIN == 1u || Q_MAIN == 6u);
    constexpr uint NSG      = uint(NSG_NV);
    constexpr uint NT       = NSG * 32u;
    constexpr uint P_MAIN   = 2u;
    constexpr uint MAIN_RTG = MAIN_NV ? (NSG * 4u) : (NSG * P_MAIN); // NV: 32 (256 TGs); FP8/BF16/P12: 16 (512 TGs, zero spill!)
    constexpr uint SUB_RTG  = NSG * 2u;                              // wr/ws/wt: 16 (w8)
    constexpr uint KT_ELEM  = 768u;

    const uint m0 = tg.y * uint(MB);
    const uint R  = p.T, K = p.D;
    if (m0 >= R) return;
    const uint mv      = min(uint(MB), R - m0);
    const uint n_main  = p.n_q + p.n_gate + p.n_k + p.n_v;
    const bool is_full = (p.flags & 4u) != 0u;

    const uint t_q    = p.n_q    / MAIN_RTG;
    const uint t_gate = p.n_gate / MAIN_RTG;
    const uint t_k    = p.n_k    / MAIN_RTG;
    const uint t_v    = p.n_v    / MAIN_RTG;
    const uint t_main = (n_main + MAIN_RTG - 1u) / MAIN_RTG;
    const uint t_r    = (p.n_r    + SUB_RTG - 1u) / SUB_RTG;
    const uint t_sink = (p.n_sink + SUB_RTG - 1u) / SUB_RTG;
    const uint t_kt   = is_full ? ((p.n_kt + SUB_RTG - 1u) / SUB_RTG) : 0u;
    const uint t_vt   = is_full ? ((p.n_vt + SUB_RTG - 1u) / SUB_RTG) : 0u;
    const uint tx0    = tg.x;
    if (tx0 >= t_main + t_r + t_sink + t_kt + t_vt) return;

    uint st_raw = 0u;
    bool first_raw = (tx0 == 0u);
    if (tx0 >= t_q + t_gate && tx0 < t_q + t_gate + t_k) {
        st_raw = 1u; first_raw = (tx0 == t_q + t_gate);
    } else if (tx0 >= t_q + t_gate + t_k && tx0 < t_main) {
        st_raw = 2u; first_raw = (tx0 == t_q + t_gate + t_k);
    } else if (tx0 >= t_main && tx0 < t_main + t_r + t_sink) {
        st_raw = 0u; first_raw = ((t_q + t_gate) == 0u && tx0 == t_main);
    } else if (tx0 >= t_main + t_r + t_sink) {
        const uint off_t = tx0 - (t_main + t_r + t_sink);
        if (off_t < t_kt) { st_raw = 1u; first_raw = (t_k == 0u && off_t == 0u); }
        else              { st_raw = 2u; first_raw = (t_v == 0u && off_t == t_kt); }
    }

    const uint st = (p.S == 1u) ? 0u : st_raw;
    const bool from_y = (p.flags & 256u) != 0u;
    device ushort*       xs = (st == 0u) ? x_q : ((st == 1u) ? x_k : x_v);
    device const ushort* nw = (st == 0u) ? norm_w0 : ((st == 1u) ? norm_w1 : norm_w2);
    const bool wx = from_y && ((p.flags & 16u) != 0u) && ((p.S == 1u) ? (tx0 == 0u) : first_raw);

    if (from_y) {
        const uint ntx = (K + 31u) / 32u;
        for (uint m = sg; m < mv; m += NSG) {
            float t = 0.0f;
            const ulong ss_off = (ulong(st) * R + m0 + m) * ntx;
            for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ss_off + q];
            t = simd_sum(t);
            if (lane == 0u) inv_s[m] = precise::rsqrt(t / float(K) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto load_tile = [&](uint t0_elem, uint tile_d4) {
        const uint tot4 = mv * tile_d4;
        const uint c4_base = t0_elem >> 2u;
        const bool is_full_t = (tile_d4 == (KT_ELEM >> 2u));
        if (!from_y) {
            for (uint idx = tid; idx < tot4; idx += NT) {
                const uint m  = is_full_t ? (idx / (KT_ELEM >> 2u)) : (idx / tile_d4);
                const uint l4 = is_full_t ? (idx - m * (KT_ELEM >> 2u)) : (idx - m * tile_d4);
                ((threadgroup uint2*)(x_tg + m * KT_ELEM))[l4] =
                    ((device const uint2*)(xs + ulong(m0 + m) * K))[c4_base + l4];
            }
        } else {
            for (uint idx = tid; idx < tot4; idx += NT) {
                const uint m  = is_full_t ? (idx / (KT_ELEM >> 2u)) : (idx / tile_d4);
                const uint l4 = is_full_t ? (idx - m * (KT_ELEM >> 2u)) : (idx - m * tile_d4);
                const uint c4 = c4_base + l4;
                const float4 y4 = ((device const float4*)(y_ws + (ulong(st) * R + m0 + m) * K))[c4];
                const float4 nf = ab_util::ld_bf4(nw + c4 * 4u);
                const uint2 bf4 = as_type<uint2>(bfloat4((y4 * inv_s[m]) * nf));
                ((threadgroup uint2*)(x_tg + m * KT_ELEM))[l4] = bf4;
                if (wx) ((device uint2*)(xs + ulong(m0 + m) * K))[c4] = bf4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    uint tx = tx0;
    if (tx < t_main && MAIN_NV) {
        constexpr uint LG = 8u;
        const uint li = lane % LG;
        const uint gr = tx * MAIN_RTG + sg * 4u + (lane / LG);
        const bool row_ok = (gr < n_main);
        uint sub_idx = 0u, wbase = 0u, srow = 0u, snrows = p.n_q;
        device ushort* Y = out_q;
        if (row_ok) {
            if (gr < p.n_q) { sub_idx = 0u; wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }
            else if (gr < p.n_q + p.n_gate) { sub_idx = 1u; wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; }
            else if (gr < p.n_q + p.n_gate + p.n_k) { sub_idx = 2u; wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; }
            else { sub_idx = 3u; wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; }
        }
        const uint gr_clamped = row_ok ? gr : 0u;
        device const uchar* wr = wm_data   + ulong(gr_clamped) * (K / 2u);
        device const uchar* br = wm_scales + ulong(gr_clamped) * (K / 16u);
        const bool w_a16  = ((ulong(wr) & 15ul) == 0ul) && ((K & 31u) == 0u);
        const bool s_even = ((ulong(br) & 1ul)  == 0ul) && ((K & 31u) == 0u);

        float acc[MB];
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

        for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
            const uint tile_e = min(KT_ELEM, K - t0);
            load_tile(t0, tile_e >> 2u);
            if (row_ok) {
                const uint c32_base = t0 >> 5u;
                const uint tile_c32 = tile_e >> 5u;
                for (uint u = li; u < tile_c32; u += LG) {
                    const uint c = c32_base + u;
                    device const uchar* wp = wr + ulong(c) * 16ul;
                    const uint4 w4 = w_a16
                        ? *(device const uint4*)wp
                        : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
                    const ushort s16 = s_even
                        ? *(device const ushort*)(br + 2u * c)
                        : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
                    const float sb0 = ab_util::nv_e4m3_scale(s16 & 0xFFu);
                    const float sb1 = ab_util::nv_e4m3_scale(s16 >> 8);
                    if constexpr (USE_F4W) {
                        float4 fw0, fw1, fw2, fw3;
                        ab_util::nv_dense_unpack8_f4(w4.x, fw0, fw1);
                        ab_util::nv_dense_unpack8_f4(w4.y, fw2, fw3);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                                const uint4 x0 = ab_util::load_uint4_tg(xm, 4u * u + 0u);
                                const uint4 x1 = ab_util::load_uint4_tg(xm, 4u * u + 1u);
                                acc[m] = ab_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb0,
                                                                     float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                                     float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                            }
                        }
                        ab_util::nv_dense_unpack8_f4(w4.z, fw0, fw1);
                        ab_util::nv_dense_unpack8_f4(w4.w, fw2, fw3);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                                const uint4 x2 = ab_util::load_uint4_tg(xm, 4u * u + 2u);
                                const uint4 x3 = ab_util::load_uint4_tg(xm, 4u * u + 3u);
                                acc[m] = ab_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb1,
                                                                     float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                                     float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                            }
                        }
                    } else {
                        half4 h0, h1, h2, h3;
                        ab_util::nv_dense_unpack8_h4(w4.x, h0, h1);
                        ab_util::nv_dense_unpack8_h4(w4.y, h2, h3);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                                const uint4 x0 = ab_util::load_uint4_tg(xm, 4u * u + 0u);
                                const uint4 x1 = ab_util::load_uint4_tg(xm, 4u * u + 1u);
                                acc[m] = ab_util::nv_dense_dot16_h4(h0, h1, h2, h3, sb0, x0, x1, acc[m]);
                            }
                        }
                        ab_util::nv_dense_unpack8_h4(w4.z, h0, h1);
                        ab_util::nv_dense_unpack8_h4(w4.w, h2, h3);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                                const uint4 x2 = ab_util::load_uint4_tg(xm, 4u * u + 2u);
                                const uint4 x3 = ab_util::load_uint4_tg(xm, 4u * u + 3u);
                                acc[m] = ab_util::nv_dense_dot16_h4(h0, h1, h2, h3, sb1, x2, x3, acc[m]);
                            }
                        }
                    }
                }
            }
            if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_ok) {
            const uint ai = ((p.flags & 64u) != 0u) ? sub_idx : 0u;
            const float r_gs = ((p.flags & 128u) != 0u)
                ? ab_util::nv_global_scale(wm_amax[wbase + srow], p.outer_denom)
                : ab_util::nv_global_scale(wm_amax[ai], p.outer_denom);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < mv) {
                    float s = acc[m];
                    s += simd_shuffle_xor(s, 1);
                    s += simd_shuffle_xor(s, 2);
                    s += simd_shuffle_xor(s, 4);
                    if (li == 0u) Y[ulong(m0 + uint(m)) * snrows + srow] = ab_util::f2bf(s * r_gs);
                }
            }
        }
        return;
    }

    // Non-NVFP4 main (`if constexpr (Q_MAIN)` -> ZERO dead P12Row/BF16 VGPRs on FP8!)
    if constexpr (!MAIN_NV) {
        if (tx < t_main) {
            constexpr uint P_R = P_MAIN;
            const uint gr = (tx * NSG + sg) * P_R;
            const bool row_ok = (gr < n_main);
            uint wbase = 0u, srow = 0u, snrows = p.n_q;
            device ushort* Y = out_q;
            if (row_ok) {
                if (gr < p.n_q) { wbase = 0u; srow = gr; snrows = p.n_q; Y = out_q; }
                else if (gr < p.n_q + p.n_gate) { wbase = p.n_q; srow = gr - p.n_q; snrows = p.n_gate; Y = out_gate; }
                else if (gr < p.n_q + p.n_gate + p.n_k) { wbase = p.n_q + p.n_gate; srow = gr - p.n_q - p.n_gate; snrows = p.n_k; Y = out_k; }
                else { wbase = p.n_q + p.n_gate + p.n_k; srow = gr - p.n_q - p.n_gate - p.n_k; snrows = p.n_v; Y = out_v; }
            }
            const uint k8 = K >> 3u;
            float acc[P_R][MB];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < P_R; ++q) {
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
            }
            if constexpr (Q_MAIN == 4u) {
                const bool w_a8 = ((ulong(wm_data) & 7ul) == 0ul) && ((K & 7u) == 0u);
                device const uchar* wf[P_R];
                float sc[P_R];
                uint  nm[P_R];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    const uint gq = row_ok ? (wbase + min(srow + q, snrows - 1u)) : 0u;
                    wf[q] = wm_data + ulong(gq) * K;
                    sc[q] = ((device const float*)wm_scales)[gq] * 256.0f;
                    nm[q] = 0u;
                }
                for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
                    const uint tile_e = min(KT_ELEM, K - t0);
                    load_tile(t0, tile_e >> 2u);
                    if (row_ok) {
                        const uint c0_k8 = t0 >> 3u, tile_k8 = tile_e >> 3u;
                        for (uint u = lane; u < tile_k8; u += 32u) {
                            const uint c = c0_k8 + u;
                            float4 w0[P_R], w1[P_R];
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < P_R; ++q) {
                                device const uchar* wp = wf[q] + c * 8u;
                                const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                                nm[q] |= ab_util::fp8_word_nan_mask(wv.x) | ab_util::fp8_word_nan_mask(wv.y);
                                const float2 a0 = ab_util::fp8_x2(wv.x), b0 = ab_util::fp8_x2(wv.x >> 8);
                                const float2 a1 = ab_util::fp8_x2(wv.y), b1 = ab_util::fp8_x2(wv.y >> 8);
                                w0[q] = float4(a0.x, b0.x, a0.y, b0.y);
                                w1[q] = float4(a1.x, b1.x, a1.y, b1.y);
                            }
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                                    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                                    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                                    _Pragma("clang loop unroll(full)")
                                    for (uint q = 0u; q < P_R; ++q) acc[q][m] += ab_util::dot8_f4(w0[q], w1[q], x0, x1);
                                }
                            }
                        }
                    }
                    if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (row_ok) {
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < P_R; ++q) {
                        const uint nan_q = simd_max(nm[q] & 0x80808080u);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const float sv = simd_sum(acc[q][m]);
                                const float v  = (nan_q != 0u) ? as_type<float>(0x7FC00000u) : (sv * sc[q]);
                                if (lane == 0u && srow + q < snrows) Y[ulong(m0 + uint(m)) * snrows + srow + q] = ab_util::f2bf(v);
                            }
                        }
                    }
                }
            } else {
                const bool w_a16 = ((ulong(wm_data) & 15ul) == 0ul) && ((K & 7u) == 0u);
                ab_util::P12Row pr[P_R];
                device const ushort* wb[P_R];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    const uint gq = row_ok ? (wbase + min(srow + q, snrows - 1u)) : 0u;
                    if constexpr (Q_MAIN == 3u) pr[q] = ab_util::p12_row(wm_data, (device const uint*)wm_scales, n_main, gq, k8);
                    else                        wb[q] = ((device const ushort*)wm_data) + ulong(gq) * K;
                }
                for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
                    const uint tile_e = min(KT_ELEM, K - t0);
                    load_tile(t0, tile_e >> 2u);
                    if (row_ok) {
                        const uint c0_k8 = t0 >> 3u, tile_k8 = tile_e >> 3u;
                        for (uint u = lane; u < tile_k8; u += 32u) {
                            const uint c = c0_k8 + u;
                            float4 w0[P_R], w1[P_R];
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < P_R; ++q) {
                                const uint4 wv = (Q_MAIN == 3u) ? ab_util::p12_load(pr[q], c) : ab_util::bf_load8(wb[q] + c * 8u, w_a16);
                                w0[q] = float4(as_type<bfloat4>(wv.xy));
                                w1[q] = float4(as_type<bfloat4>(wv.zw));
                            }
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                                    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                                    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                                    _Pragma("clang loop unroll(full)")
                                    for (uint q = 0u; q < P_R; ++q) acc[q][m] += ab_util::dot8_f4(w0[q], w1[q], x0, x1);
                                }
                            }
                        }
                    }
                    if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (row_ok) {
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < P_R; ++q) {
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const float v = simd_sum(acc[q][m]);
                                if (lane == 0u && srow + q < snrows) Y[ulong(m0 + uint(m)) * snrows + srow + q] = ab_util::f2bf(v);
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // wr/ws/wt tail (P = 2 rows/warp)
    tx -= t_main;
    device const uchar* wd = wr_data;
    device const uchar* ws = wr_scales;
    uint qkind = p.quant_r, nrows_w = p.n_r, wbase = 0u, srow = 0u, snrows = p.n_r;
    device ushort* Y = out_r;
    bool row_ok = false;
    if (tx < t_r) {
        srow = (tx * NSG + sg) * 2u; row_ok = (srow < p.n_r);
    } else if ((tx -= t_r) < t_sink) {
        wd = ws_data; ws = ws_scales; qkind = p.quant_sink; nrows_w = p.n_sink;
        srow = (tx * NSG + sg) * 2u; snrows = p.n_sink; Y = out_sink; row_ok = (srow < p.n_sink);
    } else if ((tx -= t_sink) < t_kt) {
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;
        srow = (tx * NSG + sg) * 2u; snrows = p.n_kt; Y = out_kt; row_ok = (srow < p.n_kt);
    } else {
        tx -= t_kt;
        wd = wt_data; ws = wt_scales; qkind = p.quant_taps; nrows_w = p.n_kt + p.n_vt;
        wbase = p.n_kt; srow = (tx * NSG + sg) * 2u; snrows = p.n_vt; Y = out_vt; row_ok = (srow < p.n_vt);
    }

    const uint k8 = K >> 3u;
    const uint gr0 = row_ok ? (wbase + min(srow + 0u, snrows - 1u)) : 0u;
    const uint gr1 = row_ok ? (wbase + min(srow + 1u, snrows - 1u)) : 0u;
    const bool is_f8  = (qkind == 4u);
    const bool is_p12 = (qkind == 3u);
    const bool w_a16  = ((ulong(wd) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool w_a8   = ((ulong(wd) & 7ul)  == 0ul) && ((K & 7u) == 0u);
    ab_util::P12Row pr0{}, pr1{};
    float sc0 = 1.0f, sc1 = 1.0f;
    if (row_ok) {
        if (is_p12) {
            pr0 = ab_util::p12_row(wd, (device const uint*)ws, nrows_w, gr0, k8);
            pr1 = ab_util::p12_row(wd, (device const uint*)ws, nrows_w, gr1, k8);
        } else if (is_f8) {
            sc0 = ((device const float*)ws)[gr0] * 256.0f;
            sc1 = ((device const float*)ws)[gr1] * 256.0f;
        }
    }
    device const uchar*  wf0 = wd + ulong(gr0) * K;
    device const uchar*  wf1 = wd + ulong(gr1) * K;
    device const ushort* wb0 = ((device const ushort*)wd) + ulong(gr0) * K;
    device const ushort* wb1 = ((device const ushort*)wd) + ulong(gr1) * K;

    uint nm0 = 0u, nm1 = 0u;
    float acc[2][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 2; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
        const uint tile_e = min(KT_ELEM, K - t0);
        load_tile(t0, tile_e >> 2u);
        if (row_ok) {
            const uint c0_k8 = t0 >> 3u, tile_k8 = tile_e >> 3u;
            if (is_f8) {
                for (uint u = lane; u < tile_k8; u += 32u) {
                    const uint c = c0_k8 + u;
                    device const uchar* p0 = wf0 + c * 8u;
                    device const uchar* p1 = wf1 + c * 8u;
                    const uint2 wv0 = w_a8 ? *(device const uint2*)p0 : uint2(*(device const packed_uint2*)p0);
                    const uint2 wv1 = w_a8 ? *(device const uint2*)p1 : uint2(*(device const packed_uint2*)p1);
                    nm0 |= ab_util::fp8_word_nan_mask(wv0.x) | ab_util::fp8_word_nan_mask(wv0.y);
                    nm1 |= ab_util::fp8_word_nan_mask(wv1.x) | ab_util::fp8_word_nan_mask(wv1.y);
                    const float2 a00 = ab_util::fp8_x2(wv0.x), b00 = ab_util::fp8_x2(wv0.x >> 8);
                    const float2 a01 = ab_util::fp8_x2(wv0.y), b01 = ab_util::fp8_x2(wv0.y >> 8);
                    const float2 a10 = ab_util::fp8_x2(wv1.x), b10 = ab_util::fp8_x2(wv1.x >> 8);
                    const float2 a11 = ab_util::fp8_x2(wv1.y), b11 = ab_util::fp8_x2(wv1.y >> 8);
                    const float4 w00 = float4(a00.x, b00.x, a00.y, b00.y), w01 = float4(a01.x, b01.x, a01.y, b01.y);
                    const float4 w10 = float4(a10.x, b10.x, a10.y, b10.y), w11 = float4(a11.x, b11.x, a11.y, b11.y);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                            const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                            const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                            acc[0][m] += ab_util::dot8_f4(w00, w01, x0, x1);
                            acc[1][m] += ab_util::dot8_f4(w10, w11, x0, x1);
                        }
                    }
                }
            } else {
                for (uint u = lane; u < tile_k8; u += 32u) {
                    const uint c = c0_k8 + u;
                    const uint4 wv0 = is_p12 ? ab_util::p12_load(pr0, c) : ab_util::bf_load8(wb0 + c * 8u, w_a16);
                    const uint4 wv1 = is_p12 ? ab_util::p12_load(pr1, c) : ab_util::bf_load8(wb1 + c * 8u, w_a16);
                    const float4 w00 = float4(as_type<bfloat4>(wv0.xy)), w01 = float4(as_type<bfloat4>(wv0.zw));
                    const float4 w10 = float4(as_type<bfloat4>(wv1.xy)), w11 = float4(as_type<bfloat4>(wv1.zw));
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                            const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                            const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                            acc[0][m] += ab_util::dot8_f4(w00, w01, x0, x1);
                            acc[1][m] += ab_util::dot8_f4(w10, w11, x0, x1);
                        }
                    }
                }
            }
        }
        if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_ok) {
        const uint nan0 = is_f8 ? simd_max(nm0 & 0x80808080u) : 0u;
        const uint nan1 = is_f8 ? simd_max(nm1 & 0x80808080u) : 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < mv) {
                float v0 = simd_sum(acc[0][m]);
                float v1 = simd_sum(acc[1][m]);
                if (is_f8) {
                    v0 = (nan0 != 0u) ? as_type<float>(0x7FC00000u) : (v0 * sc0);
                    v1 = (nan1 != 0u) ? as_type<float>(0x7FC00000u) : (v1 * sc1);
                }
                if (lane == 0u) {
                    Y[ulong(m0 + uint(m)) * snrows + srow] = ab_util::f2bf(v0);
                    if (srow + 1u < snrows) Y[ulong(m0 + uint(m)) * snrows + srow + 1u] = ab_util::f2bf(v1);
                }
            }
        }
    }
}

#define DEFINE_INPROJ_SPLIT_V14(NAME, MB_V, Q_MAIN_V, NSG_NV_V)                                   \
kernel void NAME(device ushort*       x_q       [[buffer(0)]],                                    \
                 device ushort*       x_k       [[buffer(1)]],                                    \
                 device ushort*       x_v       [[buffer(2)]],                                    \
                 device const uchar*  wm_data   [[buffer(3)]],                                    \
                 device const uchar*  wm_scales [[buffer(4)]],                                    \
                 device const float*  wm_amax   [[buffer(5)]],                                    \
                 device const uchar*  wr_data   [[buffer(6)]],                                    \
                 device const uchar*  wr_scales [[buffer(7)]],                                    \
                 device const uchar*  ws_data   [[buffer(8)]],                                    \
                 device const uchar*  ws_scales [[buffer(9)]],                                    \
                 device const uchar*  wt_data   [[buffer(10)]],                                   \
                 device const uchar*  wt_scales [[buffer(11)]],                                   \
                 device ushort*       out_q     [[buffer(12)]],                                   \
                 device ushort*       out_r     [[buffer(13)]],                                   \
                 device ushort*       out_gate  [[buffer(14)]],                                   \
                 device ushort*       out_sink  [[buffer(15)]],                                   \
                 device ushort*       out_k     [[buffer(16)]],                                   \
                 device ushort*       out_v     [[buffer(17)]],                                   \
                 device ushort*       out_kt    [[buffer(18)]],                                   \
                 device ushort*       out_vt    [[buffer(19)]],                                   \
                 device const float*  y_ws      [[buffer(20)]],                                   \
                 device const float*  ss_ws     [[buffer(21)]],                                   \
                 device const ushort* norm_w0   [[buffer(22)]],                                   \
                 device const ushort* norm_w1   [[buffer(23)]],                                   \
                 device const ushort* norm_w2   [[buffer(24)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(25)]],                           \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup ushort x_tg[MB_V * 768];                                              \
    threadgroup float inv_s[MB_V];                                                                \
    in_proj_split_v14_impl<MB_V, Q_MAIN_V, NSG_NV_V>(                                             \
        x_q, x_k, x_v, wm_data, wm_scales, wm_amax, wr_data, wr_scales, ws_data, ws_scales,       \
        wt_data, wt_scales, out_q, out_r, out_gate, out_sink, out_k, out_v, out_kt, out_vt,       \
        y_ws, ss_ws, norm_w0, norm_w1, norm_w2, p, x_tg, inv_s, tg, tid, sg, lane);               \
}

DEFINE_INPROJ_SPLIT_V14(ink_in_proj_split_v14_bf16_m8,     8, 0u, 8)
DEFINE_INPROJ_SPLIT_V14(ink_in_proj_split_v14_p12_m8,      8, 3u, 8)
DEFINE_INPROJ_SPLIT_V14(ink_in_proj_split_v14_fp8_m8,      8, 4u, 8)
DEFINE_INPROJ_SPLIT_V14(ink_in_proj_split_v14_nvfp4_w8_m8, 8, 6u, 8)

// v0.15.0 Target 1 proven winner: bfloat x_tg (3 K-tiles of 768) + float4-hoisted NVFP4 (`USE_F4W=true`, 0-bit-diff!)
#define DEFINE_INPROJ_SPLIT_V15(NAME, MB_V, Q_MAIN_V, NSG_NV_V)                                   \
kernel void NAME(device ushort*       x_q       [[buffer(0)]],                                    \
                 device ushort*       x_k       [[buffer(1)]],                                    \
                 device ushort*       x_v       [[buffer(2)]],                                    \
                 device const uchar*  wm_data   [[buffer(3)]],                                    \
                 device const uchar*  wm_scales [[buffer(4)]],                                    \
                 device const float*  wm_amax   [[buffer(5)]],                                    \
                 device const uchar*  wr_data   [[buffer(6)]],                                    \
                 device const uchar*  wr_scales [[buffer(7)]],                                    \
                 device const uchar*  ws_data   [[buffer(8)]],                                    \
                 device const uchar*  ws_scales [[buffer(9)]],                                    \
                 device const uchar*  wt_data   [[buffer(10)]],                                   \
                 device const uchar*  wt_scales [[buffer(11)]],                                   \
                 device ushort*       out_q     [[buffer(12)]],                                   \
                 device ushort*       out_r     [[buffer(13)]],                                   \
                 device ushort*       out_gate  [[buffer(14)]],                                   \
                 device ushort*       out_sink  [[buffer(15)]],                                   \
                 device ushort*       out_k     [[buffer(16)]],                                   \
                 device ushort*       out_v     [[buffer(17)]],                                   \
                 device ushort*       out_kt    [[buffer(18)]],                                   \
                 device ushort*       out_vt    [[buffer(19)]],                                   \
                 device const float*  y_ws      [[buffer(20)]],                                   \
                 device const float*  ss_ws     [[buffer(21)]],                                   \
                 device const ushort* norm_w0   [[buffer(22)]],                                   \
                 device const ushort* norm_w1   [[buffer(23)]],                                   \
                 device const ushort* norm_w2   [[buffer(24)]],                                   \
                 constant ab_util::VisitInProjParams& p [[buffer(25)]],                           \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup ushort x_tg[MB_V * 768];                                              \
    threadgroup float inv_s[MB_V];                                                                \
    in_proj_split_v14_impl<MB_V, Q_MAIN_V, NSG_NV_V, true>(                                       \
        x_q, x_k, x_v, wm_data, wm_scales, wm_amax, wr_data, wr_scales, ws_data, ws_scales,       \
        wt_data, wt_scales, out_q, out_r, out_gate, out_sink, out_k, out_v, out_kt, out_vt,       \
        y_ws, ss_ws, norm_w0, norm_w1, norm_w2, p, x_tg, inv_s, tg, tid, sg, lane);               \
}

DEFINE_INPROJ_SPLIT_V15(ink_in_proj_split_v15_nvfp4_w8_m8, 8, 6u, 8)

// ============================================================================
// v0.16.0 Target 1A: K-Tiled TG-SRAM Fused-Norm (`from_y`) Unified InProj (`!split`: P12/BF16/FP8/NVFP4, R=5..16)
//   - Collapses P12 `inproj_loop` `98d -> 74d` at `R=5..16` (strict 0-bit-diff vs R=1!)
//   - Stages `x_tg[8 * 768]` (12 KB) & hoists weight unpack -> beats `v15` `m8_v12` by 1.08x-1.09x (`-0.41 ms` P12 R=8)!
// ============================================================================
template <int MB, uint Q_MAIN, uint P_R_NONNV = 2u, uint NSG_V = 8u>
inline void in_proj_unified_v16_impl(
    device ushort*       x_q,
    device ushort*       x_k,
    device ushort*       x_v,
    device const uchar*  w_data,
    device const uchar*  w_scales,
    device const float*  w_amax,
    device ushort*       out_q,
    device ushort*       out_r,
    device ushort*       out_gate,
    device ushort*       out_sink,
    device ushort*       out_k,
    device ushort*       out_v,
    device ushort*       out_kt,
    device ushort*       out_vt,
    device const float*  y_ws,
    device const float*  ss_ws,
    device const ushort* norm_w0,
    device const ushort* norm_w1,
    device const ushort* norm_w2,
    constant ab_util::VisitInProjParams& p,
    threadgroup ushort*  x_tg,
    threadgroup float*   inv_s,
    uint2 tg, uint tid, uint sg, uint lane) {
    constexpr bool MAIN_NV = (Q_MAIN == 1u || Q_MAIN == 6u);
    constexpr uint NSG     = NSG_V;
    constexpr uint NT      = NSG * 32u;
    constexpr uint ROWS_TG = MAIN_NV ? (NSG * 4u) : (NSG * P_R_NONNV);
    constexpr uint KT_ELEM = 768u;

    const uint m0 = tg.y * uint(MB);
    const uint R  = p.T, K = p.D;
    if (m0 >= R) return;
    const uint mv = min(uint(MB), R - m0);

    const uint b_r    = p.n_q;
    const uint b_gate = b_r + p.n_r;
    const uint b_sink = b_gate + p.n_gate;
    const uint b_k    = b_sink + p.n_sink;
    const uint b_v    = b_k + p.n_k;
    const uint b_kt   = b_v + p.n_v;
    const uint b_vt   = b_kt + p.n_kt;
    const uint n_tot  = b_vt + p.n_vt;

    const uint t_qg_rs = (b_k   + ROWS_TG - 1u) / ROWS_TG;
    const uint t_k     = (p.n_k + ROWS_TG - 1u) / ROWS_TG;
    const uint t_v     = (p.n_v + ROWS_TG - 1u) / ROWS_TG;
    const uint t_kt    = (p.n_kt + ROWS_TG - 1u) / ROWS_TG;
    const uint t_vt    = (p.n_vt + ROWS_TG - 1u) / ROWS_TG;

    uint tx = tg.x, st_raw = 0u, row_tg0 = 0u, row_lim = b_k;
    bool first_raw = (tg.x == 0u);
    if (tx < t_qg_rs) {
        st_raw = 0u; first_raw = (tg.x == 0u); row_tg0 = tx * ROWS_TG; row_lim = b_k;
    } else if ((tx -= t_qg_rs) < t_k) {
        st_raw = 1u; first_raw = (tx == 0u); row_tg0 = b_k + tx * ROWS_TG; row_lim = b_v;
    } else if ((tx -= t_k) < t_v) {
        st_raw = 2u; first_raw = (tx == 0u); row_tg0 = b_v + tx * ROWS_TG; row_lim = b_kt;
    } else if ((tx -= t_v) < t_kt) {
        st_raw = 1u; first_raw = (t_k == 0u && tx == 0u); row_tg0 = b_kt + tx * ROWS_TG; row_lim = b_vt;
    } else if ((tx -= t_kt) < t_vt) {
        st_raw = 2u; first_raw = (t_v == 0u && tx == 0u); row_tg0 = b_vt + tx * ROWS_TG; row_lim = n_tot;
    } else {
        return;
    }

    const uint st     = (p.S == 1u) ? 0u : st_raw;
    const bool from_y = (p.flags & 256u) != 0u;
    device ushort*       xs = (st == 0u) ? x_q : ((st == 1u) ? x_k : x_v);
    device const ushort* nw = (st == 0u) ? norm_w0 : ((st == 1u) ? norm_w1 : norm_w2);
    const bool wx = from_y && ((p.flags & 16u) != 0u) && ((p.S == 1u) ? (tg.x == 0u) : first_raw);

    if (from_y) {
        const uint ntx = (K + 31u) / 32u;
        for (uint m = sg; m < mv; m += NSG) {
            float t = 0.0f;
            const ulong ss_off = (ulong(st) * R + m0 + m) * ntx;
            for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ss_off + q];
            t = simd_sum(t);
            if (lane == 0u) inv_s[m] = precise::rsqrt(t / float(K) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto load_tile = [&](uint t0_elem, uint tile_d4) {
        const uint tot4 = mv * tile_d4;
        const uint c4_base = t0_elem >> 2u;
        const bool is_full_t = (tile_d4 == (KT_ELEM >> 2u));
        if (!from_y) {
            for (uint idx = tid; idx < tot4; idx += NT) {
                const uint m  = is_full_t ? (idx / (KT_ELEM >> 2u)) : (idx / tile_d4);
                const uint l4 = is_full_t ? (idx - m * (KT_ELEM >> 2u)) : (idx - m * tile_d4);
                ((threadgroup uint2*)(x_tg + m * KT_ELEM))[l4] =
                    ((device const uint2*)(xs + ulong(m0 + m) * K))[c4_base + l4];
            }
        } else {
            for (uint idx = tid; idx < tot4; idx += NT) {
                const uint m  = is_full_t ? (idx / (KT_ELEM >> 2u)) : (idx / tile_d4);
                const uint l4 = is_full_t ? (idx - m * (KT_ELEM >> 2u)) : (idx - m * tile_d4);
                const uint c4 = c4_base + l4;
                const float4 y4 = ((device const float4*)(y_ws + (ulong(st) * R + m0 + m) * K))[c4];
                const float4 nf = ab_util::ld_bf4(nw + c4 * 4u);
                const uint2 bf4 = as_type<uint2>(bfloat4((y4 * inv_s[m]) * nf));
                ((threadgroup uint2*)(x_tg + m * KT_ELEM))[l4] = bf4;
                if (wx) ((device uint2*)(xs + ulong(m0 + m) * K))[c4] = bf4;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    auto resolve_row = [&](uint gr, thread device ushort*& Y, thread uint& srow, thread uint& snrows) {
        if (gr < b_r)         { Y = out_q;    srow = gr;          snrows = p.n_q; }
        else if (gr < b_gate) { Y = out_r;    srow = gr - b_r;    snrows = p.n_r; }
        else if (gr < b_sink) { Y = out_gate; srow = gr - b_gate; snrows = p.n_gate; }
        else if (gr < b_k)    { Y = out_sink; srow = gr - b_sink; snrows = p.n_sink; }
        else if (gr < b_v)    { Y = out_k;    srow = gr - b_k;    snrows = p.n_k; }
        else if (gr < b_kt)   { Y = out_v;    srow = gr - b_v;    snrows = p.n_v; }
        else if (gr < b_vt)   { Y = out_kt;   srow = gr - b_kt;   snrows = p.n_kt; }
        else                  { Y = out_vt;   srow = gr - b_vt;   snrows = p.n_vt; }
    };

    if constexpr (MAIN_NV) {
        constexpr uint LG = 8u;
        const uint li = lane % LG;
        const uint gr = row_tg0 + sg * 4u + (lane / LG);
        const bool row_ok = (gr < row_lim);
        const uint gr_clamped = row_ok ? gr : 0u;
        device const uchar* wr = w_data   + ulong(gr_clamped) * (K / 2u);
        device const uchar* br = w_scales + ulong(gr_clamped) * (K / 16u);
        const bool w_a16  = ((ulong(wr) & 15ul) == 0ul) && ((K & 31u) == 0u);
        const bool s_even = ((ulong(br) & 1ul)  == 0ul) && ((K & 31u) == 0u);

        float acc[MB];
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

        for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
            const uint tile_e = min(KT_ELEM, K - t0);
            load_tile(t0, tile_e >> 2u);
            if (row_ok) {
                const uint c32_base = t0 >> 5u;
                const uint tile_c32 = tile_e >> 5u;
                for (uint u = li; u < tile_c32; u += LG) {
                    const uint c = c32_base + u;
                    device const uchar* wp = wr + ulong(c) * 16ul;
                    const uint4 w4 = w_a16
                        ? *(device const uint4*)wp
                        : uint4(uint2(*(device const packed_uint2*)wp), uint2(*(device const packed_uint2*)(wp + 8u)));
                    const ushort s16 = s_even
                        ? *(device const ushort*)(br + 2u * c)
                        : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
                    const float sb0 = ab_util::nv_e4m3_scale(s16 & 0xFFu);
                    const float sb1 = ab_util::nv_e4m3_scale(s16 >> 8);
                    float4 fw0, fw1, fw2, fw3;
                    ab_util::nv_dense_unpack8_f4(w4.x, fw0, fw1);
                    ab_util::nv_dense_unpack8_f4(w4.y, fw2, fw3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                            const uint4 x0 = ab_util::load_uint4_tg(xm, 4u * u + 0u);
                            const uint4 x1 = ab_util::load_uint4_tg(xm, 4u * u + 1u);
                            acc[m] = ab_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb0,
                                                                 float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                                 float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                        }
                    }
                    ab_util::nv_dense_unpack8_f4(w4.z, fw0, fw1);
                    ab_util::nv_dense_unpack8_f4(w4.w, fw2, fw3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            threadgroup const ushort* xm = x_tg + uint(m) * KT_ELEM;
                            const uint4 x2 = ab_util::load_uint4_tg(xm, 4u * u + 2u);
                            const uint4 x3 = ab_util::load_uint4_tg(xm, 4u * u + 3u);
                            acc[m] = ab_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb1,
                                                                 float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                                 float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                        }
                    }
                }
            }
            if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_ok) {
            device ushort* Y = out_q; uint srow = 0u, snrows = p.n_q;
            resolve_row(gr, Y, srow, snrows);
            const float r_gs = ((p.flags & 128u) != 0u)
                ? ab_util::nv_global_scale(w_amax[gr], p.outer_denom)
                : ab_util::nv_global_scale(w_amax[0],  p.outer_denom);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < mv) {
                    float s = acc[m];
                    s += simd_shuffle_xor(s, 1);
                    s += simd_shuffle_xor(s, 2);
                    s += simd_shuffle_xor(s, 4);
                    if (li == 0u) Y[ulong(m0 + uint(m)) * snrows + srow] = ab_util::f2bf(s * r_gs);
                }
            }
        }
        return;
    } else {
        (void)w_amax;
        constexpr uint P_R = P_R_NONNV;
        const uint gr0 = row_tg0 + sg * P_R;
        const bool any_ok = (gr0 < row_lim);
        const uint k8 = K >> 3u;
        float acc[P_R][MB];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < P_R; ++q) {
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
        }
        if constexpr (Q_MAIN == 4u) {
            const bool w_a8 = ((ulong(w_data) & 7ul) == 0ul) && ((K & 7u) == 0u);
            device const uchar* wf[P_R];
            float sc[P_R];
            uint  nm[P_R];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < P_R; ++q) {
                const uint gq = (gr0 + q < row_lim) ? (gr0 + q) : 0u;
                wf[q] = w_data + ulong(gq) * K;
                sc[q] = ((device const float*)w_scales)[gq] * 256.0f;
                nm[q] = 0u;
            }
            for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
                const uint tile_e = min(KT_ELEM, K - t0);
                load_tile(t0, tile_e >> 2u);
                if (any_ok) {
                    const uint c0_k8 = t0 >> 3u, tile_k8 = tile_e >> 3u;
                    for (uint u = lane; u < tile_k8; u += 32u) {
                        const uint c = c0_k8 + u;
                        float4 w0[P_R], w1[P_R];
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < P_R; ++q) {
                            device const uchar* wp = wf[q] + c * 8u;
                            const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                            nm[q] |= ab_util::fp8_word_nan_mask(wv.x) | ab_util::fp8_word_nan_mask(wv.y);
                            const float2 a0 = ab_util::fp8_x2(wv.x), b0 = ab_util::fp8_x2(wv.x >> 8);
                            const float2 a1 = ab_util::fp8_x2(wv.y), b1 = ab_util::fp8_x2(wv.y >> 8);
                            w0[q] = float4(a0.x, b0.x, a0.y, b0.y);
                            w1[q] = float4(a1.x, b1.x, a1.y, b1.y);
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                                const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                                const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                                _Pragma("clang loop unroll(full)")
                                for (uint q = 0u; q < P_R; ++q) acc[q][m] += ab_util::dot8_f4(w0[q], w1[q], x0, x1);
                            }
                        }
                    }
                }
                if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (any_ok) {
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    const uint gq = gr0 + q;
                    if (gq < row_lim) {
                        device ushort* Y = out_q; uint srow = 0u, snrows = p.n_q;
                        resolve_row(gq, Y, srow, snrows);
                        const uint nan_q = simd_max(nm[q] & 0x80808080u);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const float sv = simd_sum(acc[q][m]);
                                const float v  = (nan_q != 0u) ? as_type<float>(0x7FC00000u) : (sv * sc[q]);
                                if (lane == 0u) Y[ulong(m0 + uint(m)) * snrows + srow] = ab_util::f2bf(v);
                            }
                        }
                    }
                }
            }
        } else {
            const bool w_a16 = ((ulong(w_data) & 15ul) == 0ul) && ((K & 7u) == 0u);
            ab_util::P12Row pr[P_R];
            device const ushort* wb[P_R];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < P_R; ++q) {
                const uint gq = (gr0 + q < row_lim) ? (gr0 + q) : 0u;
                if constexpr (Q_MAIN == 3u) pr[q] = ab_util::p12_row(w_data, (device const uint*)w_scales, n_tot, gq, k8);
                else                        wb[q] = ((device const ushort*)w_data) + ulong(gq) * K;
            }
            for (uint t0 = 0u; t0 < K; t0 += KT_ELEM) {
                const uint tile_e = min(KT_ELEM, K - t0);
                load_tile(t0, tile_e >> 2u);
                if (any_ok) {
                    const uint c0_k8 = t0 >> 3u, tile_k8 = tile_e >> 3u;
                    for (uint u = lane; u < tile_k8; u += 32u) {
                        const uint c = c0_k8 + u;
                        float4 w0[P_R], w1[P_R];
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < P_R; ++q) {
                            const uint4 wv = (Q_MAIN == 3u) ? ab_util::p12_load(pr[q], c) : ab_util::bf_load8(wb[q] + c * 8u, w_a16);
                            w0[q] = float4(as_type<bfloat4>(wv.xy));
                            w1[q] = float4(as_type<bfloat4>(wv.zw));
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const uint4  xv = ab_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, u);
                                const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                                const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                                _Pragma("clang loop unroll(full)")
                                for (uint q = 0u; q < P_R; ++q) acc[q][m] += ab_util::dot8_f4(w0[q], w1[q], x0, x1);
                            }
                        }
                    }
                }
                if (t0 + KT_ELEM < K) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (any_ok) {
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    const uint gq = gr0 + q;
                    if (gq < row_lim) {
                        device ushort* Y = out_q; uint srow = 0u, snrows = p.n_q;
                        resolve_row(gq, Y, srow, snrows);
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                const float v = simd_sum(acc[q][m]);
                                if (lane == 0u) Y[ulong(m0 + uint(m)) * snrows + srow] = ab_util::f2bf(v);
                            }
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_INPROJ_UNIFIED_V16(NAME, MB_V, Q_MAIN_V, PR_V, NSG_V)                              \
kernel void NAME(device ushort*       x_q      [[buffer(0)]],                                     \
                 device ushort*       x_k      [[buffer(1)]],                                     \
                 device ushort*       x_v      [[buffer(2)]],                                     \
                 device const uchar*  w_data   [[buffer(3)]],                                     \
                 device const uchar*  w_scales [[buffer(4)]],                                     \
                 device const float*  w_amax   [[buffer(5)]],                                     \
                 device ushort*       out_q    [[buffer(6)]],                                     \
                 device ushort*       out_r    [[buffer(7)]],                                     \
                 device ushort*       out_gate [[buffer(8)]],                                     \
                 device ushort*       out_sink [[buffer(9)]],                                     \
                 device ushort*       out_k    [[buffer(10)]],                                    \
                 device ushort*       out_v    [[buffer(11)]],                                    \
                 device ushort*       out_kt   [[buffer(12)]],                                    \
                 device ushort*       out_vt   [[buffer(13)]],                                    \
                 device const float*  y_ws     [[buffer(14)]],                                    \
                 device const float*  ss_ws    [[buffer(15)]],                                    \
                 device const ushort* norm_w0  [[buffer(16)]],                                    \
                 device const ushort* norm_w1  [[buffer(17)]],                                    \
                 device const ushort* norm_w2  [[buffer(18)]],                                    \
                 constant ab_util::VisitInProjParams& p [[buffer(19)]],                           \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup ushort x_tg[MB_V * 768];                                              \
    threadgroup float inv_s[MB_V];                                                                \
    in_proj_unified_v16_impl<MB_V, Q_MAIN_V, PR_V, NSG_V>(                                        \
        x_q, x_k, x_v, w_data, w_scales, w_amax, out_q, out_r, out_gate, out_sink,                \
        out_k, out_v, out_kt, out_vt, y_ws, ss_ws, norm_w0, norm_w1, norm_w2,                     \
        p, x_tg, inv_s, tg, tid, sg, lane);                                                       \
}

DEFINE_INPROJ_UNIFIED_V16(ink_in_proj_unified_v16_bf16_m8,   8, 0u, 2u, 8u)
DEFINE_INPROJ_UNIFIED_V16(ink_in_proj_unified_v16_p12_m8,    8, 3u, 2u, 8u)
DEFINE_INPROJ_UNIFIED_V16(ink_in_proj_unified_v16_fp8_m8,    8, 4u, 2u, 8u)
DEFINE_INPROJ_UNIFIED_V16(ink_in_proj_unified_v16_nvfp4_m8,  8, 6u, 2u, 8u)
// v0.17.0 Target 3A: R=2 4-warp (128-thr) fused-norm (`from_y`) Unified P12 InProj (`inproj_loop 96d -> 72d`, 0-bit-diff!)
DEFINE_INPROJ_UNIFIED_V16(ink_in_proj_unified_v17_p12_m2,    2, 3u, 2u, 4u)

// ============================================================================
// v0.16.0 Target 1B: Specialized Multi-Row-Per-Warp `LoopPrepDown` for P12/FP8 (`R >= 2`, 4 TGs, 0-switch!)
//   - Grid: `(4, S, R)` x `256` threads/TG (`R_WARP = 2`: 4x fewer TGs than generic 16-TG `loop_prep_down_fused`!)
//   - LITERAL 0-bit-diff vs `ink_loop_prep_down_fused`!
// ============================================================================
template <uint Q_DOWN, uint R_WARP>
inline void loop_prep_down_v16_rw_impl(
    device const ushort* blocks,
    device const ushort* partial,
    device const ushort* addend,
    device const float*  queries,
    device const float*  msgs,
    device const uchar*  d0, device const uchar* s0,
    device const uchar*  d1, device const uchar* s1,
    device const uchar*  d2, device const uchar* s2,
    device float*        dest_out,
    device ushort*       h_out,
    device ushort*       out_tap,
    constant ab_util::AttnResParams& p,
    threadgroup ushort*  pair_tg,
    threadgroup float*   part,
    threadgroup float*   red,
    uint3 tg, uint tid, uint lane, uint sg) {
    const uint gx = tg.x, s = tg.y, r = tg.z;
    const uint R = p.T, D = p.D, K = 2u * D;
    if (s >= p.S || r >= R || R > 16u) return;

    constexpr int NE = 9;
    const uint ds = (p.Sd == 1u) ? 0u : s;
    const bool has_addend = (p.flags & 1u) != 0u;
    const bool is_first   = (p.flags & 4u) != 0u;
    const bool is_layer0  = (p.flags & 8u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    const uint g_row0 = (gx * 8u + sg) * R_WARP;
    device const uchar* wd_p = (s == 0u) ? d0 : ((s == 1u) ? d1 : d2);
    device const uchar* ws_p = (s == 0u) ? s0 : ((s == 1u) ? s1 : s2);

    if (gx == 0u && s == 0u && (p.flags & 16u) != 0u) {
        for (uint c = tid; c < D; c += 256u) out_tap[ulong(r) * D + c] = partial[ulong(r) * D + c];
    }

    if (!is_layer0) {
        device const float* qr = queries + ulong(ds) * D;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? ab_util::bf2f(src[c]) : 0.0f;
                ss = fma(x, x, ss);
                dt = fma((c < D) ? qr[c] : 0.0f, x, dt);
            }
            ss = simd_sum(ss); dt = simd_sum(dt);
            if (lane == 0u) { part[n * 8u + sg] = ss; part[(NS + n) * 8u + sg] = dt; }
        }
        {
            device const ushort* pr_s = partial + ulong(r) * D;
            device const ushort* ad_s = addend  + ulong(r) * D;
            if (is_first) {
                float ss0_p = 0.0f, dt0_p = 0.0f, ss1_p = 0.0f, dt1_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float qv = (c < D) ? qr[c] : 0.0f;
                    const float x0 = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
                    const float x1 = (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f;
                    ss0_p = fma(x0, x0, ss0_p); dt0_p = fma(qv, x0, dt0_p);
                    ss1_p = fma(x1, x1, ss1_p); dt1_p = fma(qv, x1, dt1_p);
                }
                ss0_p = simd_sum(ss0_p); dt0_p = simd_sum(dt0_p);
                ss1_p = simd_sum(ss1_p); dt1_p = simd_sum(dt1_p);
                if (lane == 0u) {
                    const uint n0 = p.N_blocks, n1 = p.N_blocks + 1u;
                    part[n0 * 8u + sg] = ss0_p; part[(NS + n0) * 8u + sg] = dt0_p;
                    part[n1 * 8u + sg] = ss1_p; part[(NS + n1) * 8u + sg] = dt1_p;
                }
            } else {
                float ss_p = 0.0f, dt_p = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                    ss_p = fma(x, x, ss_p);
                    dt_p = fma((c < D) ? qr[c] : 0.0f, x, dt_p);
                }
                ss_p = simd_sum(ss_p); dt_p = simd_sum(dt_p);
                if (lane == 0u) { part[p.N_blocks * 8u + sg] = ss_p; part[(NS + p.N_blocks) * 8u + sg] = dt_p; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint q = 0u; q < 8u; ++q) { sq += part[lane * 8u + q]; dt += part[(NS + lane) * 8u + q]; }
            }
            const float wn = ok ? precise::rsqrt(sq / float(D) + p.src_eps) : 0.0f;
            const float logit = ok ? (dt * wn) : -INFINITY;
            float mx = max(logit, simd_shuffle_xor(logit, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float ex = ok ? precise::exp(logit - mx) : 0.0f;
            float se = ex + simd_shuffle_xor(ex, ushort(1));
            se += simd_shuffle_xor(se, ushort(2));
            se += simd_shuffle_xor(se, ushort(4));
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* mr = msgs + (ulong(s) * R + r) * D;
    float dv_reg[9];
    if (is_layer0) {
        device const ushort* pr_s = partial + ulong(r) * D;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            dv_reg[j] = (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f;
        }
    } else {
        for (int j = 0; j < NE; ++j) dv_reg[j] = 0.0f;
        for (uint n = 0u; n < p.N_blocks; ++n) {
            device const ushort* src = blocks + (ulong(n) * R + r) * D;
            const float cn = red[n];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(cn, (c < D) ? ab_util::bf2f(src[c]) : 0.0f, dv_reg[j]);
            }
        }
        device const ushort* pr_s = partial + ulong(r) * D;
        device const ushort* ad_s = addend  + ulong(r) * D;
        if (is_first) {
            const float c0 = red[p.N_blocks], c1 = red[p.N_blocks + 1u];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                dv_reg[j] = fma(c0, (c < D) ? ab_util::bf2f(pr_s[c]) : 0.0f, dv_reg[j]);
                dv_reg[j] = fma(c1, (c < D && has_addend) ? ab_util::bf2f(ad_s[c]) : 0.0f, dv_reg[j]);
            }
        } else {
            const float c0 = red[p.N_blocks];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? (ab_util::bf2f(pr_s[c]) + (has_addend ? ab_util::bf2f(ad_s[c]) : 0.0f)) : 0.0f;
                dv_reg[j] = fma(c0, x, dv_reg[j]);
            }
        }
    }
    float ss0 = 0.0f, ss1 = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            const float dv = dv_reg[j], mv_x = mr[c];
            if (gx == 0u && (p.Sd > 1u || s == 0u)) dest_out[(ulong(ds) * R + r) * D + c] = dv;
            ss0 = fma(dv, dv, ss0); ss1 = fma(mv_x, mv_x, ss1);
        }
    }
    const float s0v = simd_sum(ss0), s1v = simd_sum(ss1);
    if (lane == 0u) { part[sg] = s0v; part[8u + sg] = s1v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = 0u; q < 8u; ++q) { acc0 += part[q]; acc1 += part[8u + q]; }
    const float wd = precise::rsqrt(acc0 / float(D) + p.src_eps);
    const float wm = precise::rsqrt(acc1 / float(D) + p.src_eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            pair_tg[c]     = ab_util::f2bf(dv_reg[j] * wd);
            pair_tg[D + c] = ab_util::f2bf(mr[c]     * wm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (g_row0 < p.G) {
        const uint k8 = K >> 3u; // 576
        float acc[R_WARP];
        uint  nm[R_WARP];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < R_WARP; ++q) { acc[q] = 0.0f; nm[q] = 0u; }

        if constexpr (Q_DOWN == 0u) {
            (void)ws_p;
            device const uint4* wr[R_WARP];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < R_WARP; ++q) wr[q] = (device const uint4*)wd_p + ulong(min(g_row0 + q, p.G - 1u)) * k8;
            constexpr uint U = 3u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            uint c = lane;
            for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint ci = c + 32u * u;
                    const uint4 xv = ab_util::load_uint4_tg(pair_tg, ci);
                    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < R_WARP; ++q) {
                        const uint4 wv = wr[q][ci];
                        acc[q] += ab_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x0, x1);
                    }
                }
            }
            for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
                const uint4 xv = ab_util::load_uint4_tg(pair_tg, c);
                const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < R_WARP; ++q) {
                    const uint4 wv = wr[q][c];
                    acc[q] += ab_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x0, x1);
                }
            }
        } else if constexpr (Q_DOWN == 3u) {
            ab_util::P12Row pr[R_WARP];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < R_WARP; ++q) pr[q] = ab_util::p12_row(wd_p, (device const uint*)ws_p, p.G, min(g_row0 + q, p.G - 1u), k8);
            for (uint c = lane; c < k8; c += 32u) {
                const uint4 xv = ab_util::load_uint4_tg(pair_tg, c);
                const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < R_WARP; ++q) {
                    const uint4 wv = ab_util::p12_load(pr[q], c);
                    acc[q] += ab_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x0, x1);
                }
            }
        } else {
            const bool w_a8 = ((ulong(wd_p) & 7ul) == 0ul);
            device const uchar* wf[R_WARP];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < R_WARP; ++q) wf[q] = wd_p + ulong(min(g_row0 + q, p.G - 1u)) * K;
            for (uint c = lane; c < k8; c += 32u) {
                const uint4 xv = ab_util::load_uint4_tg(pair_tg, c);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < R_WARP; ++q) {
                    device const uchar* wp = wf[q] + c * 8u;
                    const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                    acc[q] += ab_util::fp8_dot8_fast(wv, xv, nm[q]);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < R_WARP; ++q) {
            if (g_row0 + q < p.G) {
                float val = simd_sum(acc[q]);
                if constexpr (Q_DOWN == 4u) {
                    const uint any_nan = simd_max(nm[q] & 0x80808080u);
                    const float sc = ((device const float*)ws_p)[g_row0 + q] * 256.0f;
                    val = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (val * sc);
                }
                if (lane == 0u) h_out[(ulong(s) * R + r) * p.G + g_row0 + q] = ab_util::f2bf(val);
            }
        }
    }
}

#define DEFINE_LOOP_PREP_DOWN_V16_RW(NAME, Q_DOWN_V, R_WARP_V)                                    \
kernel void NAME(device const ushort* blocks   [[buffer(0)]],                                     \
                 device const ushort* partial  [[buffer(1)]],                                     \
                 device const ushort* addend   [[buffer(2)]],                                     \
                 device const float*  queries  [[buffer(3)]],                                     \
                 device const float*  msgs     [[buffer(4)]],                                     \
                 device const uchar*  d0       [[buffer(5)]],  device const uchar* s0 [[buffer(6)]], \
                 device const uchar*  d1       [[buffer(7)]],  device const uchar* s1 [[buffer(8)]], \
                 device const uchar*  d2       [[buffer(9)]],  device const uchar* s2 [[buffer(10)]], \
                 device float*        dest_out [[buffer(11)]],                                    \
                 device ushort*       h_out    [[buffer(12)]],                                    \
                 device ushort*       out_tap  [[buffer(13)]],                                    \
                 constant ab_util::AttnResParams& p [[buffer(14)]],                               \
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { \
    alignas(16) threadgroup ushort pair_tg[4608];                                                 \
    threadgroup float part[12 * 8];                                                               \
    threadgroup float red[8];                                                                     \
    loop_prep_down_v16_rw_impl<Q_DOWN_V, R_WARP_V>(                                               \
        blocks, partial, addend, queries, msgs, d0, s0, d1, s1, d2, s2,                           \
        dest_out, h_out, out_tap, p, pair_tg, part, red, tg, tid, lane, sg);                      \
}

DEFINE_LOOP_PREP_DOWN_V16_RW(ink_loop_prep_down_v16_p12_r2,  3u, 2u)
DEFINE_LOOP_PREP_DOWN_V16_RW(ink_loop_prep_down_v16_fp8_r2,  4u, 2u)

// 0-Barrier HOIST_H4=true NVFP4 (`R=2..4` base/direct: float4-hoisted NVFP4 unpack!)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_v14_nvfp4_m4_h4, 4, 6u, 1)
DEFINE_INPROJ_SPLIT_FAST_P(ink_in_proj_split_v15_nvfp4_m2_h4, 2, 6u, 1)

// ============================================================================


// ============================================================================
// v0.14.0 Target 3 — Specialized Zero-Spill `ConvNextMix` (`Q=1`/`Q=3`, Base/Loop)
// Eliminates monolithic register pressure (`m0/m1/m2` + `mv` + dead legacy branches)
// while preserving strict 0-bit-diff parity with `ink_conv_next_mix_vec`!
// ============================================================================
template <bool IS_LOOP_V4, uint Q_VAL, bool CACHE_BLK = false>
inline void conv_next_mix_v14_impl(
    device const ushort* moe_out,
    device const ushort* mlp_sconv_w,
    device ushort*       mlp_conv_ring,
    device const ushort* attn_out,
    device ushort*       blocks,
    device ushort*       partial,
    device const float*  next_attn_q,
    device const ushort* next_norm_w0,
    device const ushort* next_norm_w1,
    device const ushort* next_norm_w2,
    device ushort*       out_xq,
    device ushort*       out_xk,
    device ushort*       out_xv,
    device float*        out_dest_f32,
    device ushort*       out_tap,
    device ushort*       out_pair,
    constant ab_util::ConvNextParams& cnp,
    threadgroup float*   part,
    threadgroup float*   red,
    uint t_loc, uint tid, uint lane, uint sg) {
    constant ab_util::ShortConvParams& cp = cnp.cp;
    constant ab_util::AttnResParams&   ap = cnp.ap;
    const uint bt = ap.T;
    if (t_loc >= bt) return;
    const uint T_tot = (ap.n_rows_chunk != 0u) ? ap.n_rows_chunk : cp.T;
    const uint t_gl  = ap.row_offset + t_loc;
    if (t_gl >= T_tot) return;

    const uint D = cp.C, D4 = D >> 2u;
    const long pp = long(cp.pos0 + t_gl);
    const bool is_first = (ap.flags & 4u) != 0u;
    const bool all_in_buf = (t_gl >= 3u);
    const bool write_ring_k = ((cp.flags & 1u) != 0u) && (t_gl + cp.Rr >= T_tot);
    const ulong ring_dst_row = ulong(uint(pp) % cp.Rr) * D;

    float4 p_new[3];
    uint2  p_old_sv[3];
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const uint c  = c4 * 4u;
        p_new[j] = float4(0.0f);
        p_old_sv[j] = uint2(0u);
        if (c4 < D4) {
            const uint2 x_cur_u2 = *(device const uint2*)(moe_out + ulong(t_gl) * D + c);
            const float4 x_cur = float4(as_type<bfloat4>(x_cur_u2));
            if (write_ring_k) *(device uint2*)(mlp_conv_ring + ring_dst_row + c) = x_cur_u2;
            float4 acc = ab_util::ld_bf4(mlp_sconv_w + c) * x_cur;
            if (all_in_buf) {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    acc = fma(ab_util::ld_bf4(mlp_sconv_w + ulong(l) * D + c),
                              ab_util::ld_bf4(moe_out + ulong(t_gl - l) * D + c), acc);
                }
            } else {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    float4 xv = float4(0.0f);
                    if (q >= 0) {
                        xv = (uint(q) >= cp.pos0)
                            ? ab_util::ld_bf4(moe_out + ulong(uint(q) - cp.pos0) * D + c)
                            : ab_util::ld_bf4(mlp_conv_ring + ulong(uint(q) % cp.Rr) * D + c);
                    }
                    acc = fma(ab_util::ld_bf4(mlp_sconv_w + ulong(l) * D + c), xv, acc);
                }
            }
            const float4 mc_v = ab_util::rA4((acc + x_cur) * cp.cscale);
            const ulong idx = ulong(t_gl) * D + c;
            const float4 a_val = ab_util::ld_bf4(attn_out + idx);
            const uint2 p_old_u2 = *(device const uint2*)(partial + idx);
            if (is_first) {
                *(device uint2*)(blocks + (ulong(ap.N_blocks) * T_tot + t_gl) * D + c) = p_old_u2;
                if constexpr (CACHE_BLK) p_old_sv[j] = p_old_u2;
                p_new[j] = ab_util::rA4(a_val + mc_v);
            } else {
                p_new[j] = ab_util::rA4((float4(as_type<bfloat4>(p_old_u2)) + a_val) + mc_v);
            }
            const uint2 p_bf_u2 = as_type<uint2>(bfloat4(p_new[j]));
            *(device uint2*)(partial + idx) = p_bf_u2;
            if ((ap.flags & 16u) != 0u && (ap.flags & 512u) == 0u) {
                *(device uint2*)(out_tap + idx) = p_bf_u2;
            }
        }
    }

    const uint next_nb = ap.N_blocks + (is_first ? 1u : 0u);
    const uint NS = next_nb + 1u;
    device const float4* q0p = (device const float4*)(next_attn_q);
    device const float4* q1p = (device const float4*)(next_attn_q + D);
    device const float4* q2p = (device const float4*)(next_attn_q + 2u * D);

    // Explicit scalar-register block caches (compile-time constant indices -> ZERO thread-local stack spill!)
    uint2 b0[3], b1[3], b2[3], b3[3];
    if constexpr (CACHE_BLK) {
        auto pass1_blk = [&](uint n, thread uint2 (&bn)[3]) {
            device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
            float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint2 u2 = (is_first && n == ap.N_blocks)
                                         ? p_old_sv[j]
                                         : *(device const uint2*)(src_b + c4 * 4u);
                    bn[j] = u2;
                    const float4 x = float4(as_type<bfloat4>(u2));
                    ss += dot(x, x);
                    dt0 += dot(q0p[c4], x);
                    if constexpr (Q_VAL > 1u) {
                        dt1 += dot(q1p[c4], x);
                        dt2 += dot(q2p[c4], x);
                    }
                }
            }
            const float s_ss = simd_sum(ss), s_d0 = simd_sum(dt0);
            if (lane == 0u) {
                part[n * 8u + sg]        = s_ss;
                part[(NS + n) * 8u + sg] = s_d0;
            }
            if constexpr (Q_VAL > 1u) {
                const float s_d1 = simd_sum(dt1), s_d2 = simd_sum(dt2);
                if (lane == 0u) {
                    part[(2u * NS + n) * 8u + sg] = s_d1;
                    part[(3u * NS + n) * 8u + sg] = s_d2;
                }
            }
        };
        if (0u < next_nb) pass1_blk(0u, b0);
        if (1u < next_nb) pass1_blk(1u, b1);
        if (2u < next_nb) pass1_blk(2u, b2);
        if (3u < next_nb) pass1_blk(3u, b3);
        {
            float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const float4 x = p_new[j];
                    ss += dot(x, x);
                    dt0 += dot(q0p[c4], x);
                    if constexpr (Q_VAL > 1u) {
                        dt1 += dot(q1p[c4], x);
                        dt2 += dot(q2p[c4], x);
                    }
                }
            }
            const float s_ss = simd_sum(ss), s_d0 = simd_sum(dt0);
            if (lane == 0u) {
                part[next_nb * 8u + sg]        = s_ss;
                part[(NS + next_nb) * 8u + sg] = s_d0;
            }
            if constexpr (Q_VAL > 1u) {
                const float s_d1 = simd_sum(dt1), s_d2 = simd_sum(dt2);
                if (lane == 0u) {
                    part[(2u * NS + next_nb) * 8u + sg] = s_d1;
                    part[(3u * NS + next_nb) * 8u + sg] = s_d2;
                }
            }
        }
    } else {
        for (uint n = 0u; n < NS; ++n) {
            device const ushort* src_b = (n < next_nb) ? (blocks + (ulong(n) * T_tot + t_gl) * D) : nullptr;
            float ss = 0.0f, dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const float4 x = (n < next_nb) ? ab_util::ld_bf4(src_b + c4 * 4u) : p_new[j];
                    ss += dot(x, x);
                    dt0 += dot(q0p[c4], x);
                    if constexpr (Q_VAL > 1u) {
                        dt1 += dot(q1p[c4], x);
                        dt2 += dot(q2p[c4], x);
                    }
                }
            }
            const float s_ss = simd_sum(ss), s_d0 = simd_sum(dt0);
            if (lane == 0u) {
                part[n * 8u + sg]        = s_ss;
                part[(NS + n) * 8u + sg] = s_d0;
            }
            if constexpr (Q_VAL > 1u) {
                const float s_d1 = simd_sum(dt1), s_d2 = simd_sum(dt2);
                if (lane == 0u) {
                    part[(2u * NS + n) * 8u + sg] = s_d1;
                    part[(3u * NS + n) * 8u + sg] = s_d2;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q = lane >> 3u;
        const uint n = lane & 7u;
        const bool ok = (q < Q_VAL) && (n < NS);
        float sq = 0.0f, dt = 0.0f;
        if (n < NS) {
            #pragma unroll
            for (uint s = 0u; s < 6u; ++s) sq += part[n * 8u + s];
        }
        if (ok) {
            const uint jd = NS + q * NS + n;
            #pragma unroll
            for (uint s = 0u; s < 6u; ++s) dt += part[jd * 8u + s];
        }
        const float wn = precise::rsqrt(sq / float(D) + ap.src_eps);
        const float l = ok ? (dt * wn) : -INFINITY;
        float mx = max(l, simd_shuffle_xor(l, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
        const float ex = ok ? precise::exp(l - mx) : 0.0f;
        float se = ex + simd_shuffle_xor(ex, ushort(1));
        se += simd_shuffle_xor(se, ushort(2));
        se += simd_shuffle_xor(se, ushort(4));
        if constexpr (Q_VAL == 1u) {
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        } else {
            red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (Q_VAL == 1u) {
        float4 m0[3];
        const float c_last = red[next_nb];
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) m0[j] = p_new[j] * c_last;
        if constexpr (CACHE_BLK) {
            auto mix_blk1 = [&](uint n, thread const uint2 (&bn)[3]) {
                const float cn = red[n];
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    if (tid + j * 192u < D4) m0[j] = fma(float4(cn), float4(as_type<bfloat4>(bn[j])), m0[j]);
                }
            };
            if (0u < next_nb) mix_blk1(0u, b0);
            if (1u < next_nb) mix_blk1(1u, b1);
            if (2u < next_nb) mix_blk1(2u, b2);
            if (3u < next_nb) mix_blk1(3u, b3);
        } else {
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn = red[n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) m0[j] = fma(float4(cn), ab_util::ld_bf4(src_b + c4 * 4u), m0[j]);
                }
            }
        }
        float ssd = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) ssd += dot(m0[j], m0[j]);
        const float sd_sg = simd_sum(ssd);
        if (lane == 0u) part[sg] = sd_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 6u; ++s) tot += part[s];
        if constexpr (IS_LOOP_V4) {
            const float mean_sq = tot / float(D) + ap.src_eps;
            const float wd_s = precise::rsqrt(mean_sq);
            if (tid == 0u) ((device float*)out_pair)[t_loc] = precise::sqrt(mean_sq);
            device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + ulong(t_loc) * D);
            const float4 v_wd = float4(wd_s);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) d0b[c4] = bfloat4(m0[j] * v_wd);
            }
        } else {
            const float4 inv = float4(precise::rsqrt(tot / float(D) + ap.eps));
            const bool write_final_tap = ((ap.flags & 16u) != 0u) && ((ap.flags & 512u) != 0u);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint c = c4 * 4u;
                    const uint2 bv = as_type<uint2>(bfloat4(m0[j] * inv * ab_util::ld_bf4(next_norm_w0 + c)));
                    *(device uint2*)(out_xq + ulong(t_gl) * D + c) = bv;
                    if (write_final_tap) *(device uint2*)(out_tap + ulong(t_gl) * D + c) = bv;
                }
            }
        }
    } else {
        float4 m0[3], m1[3], m2[3];
        const float c0l = red[next_nb], c1l = red[8u + next_nb], c2l = red[16u + next_nb];
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            m0[j] = p_new[j] * c0l; m1[j] = p_new[j] * c1l; m2[j] = p_new[j] * c2l;
        }
        if constexpr (CACHE_BLK) {
            auto mix_blk3 = [&](uint n, thread const uint2 (&bn)[3]) {
                const float cn0 = red[n], cn1 = red[8u + n], cn2 = red[16u + n];
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    if (tid + j * 192u < D4) {
                        const float4 x = float4(as_type<bfloat4>(bn[j]));
                        m0[j] = fma(float4(cn0), x, m0[j]);
                        m1[j] = fma(float4(cn1), x, m1[j]);
                        m2[j] = fma(float4(cn2), x, m2[j]);
                    }
                }
            };
            if (0u < next_nb) mix_blk3(0u, b0);
            if (1u < next_nb) mix_blk3(1u, b1);
            if (2u < next_nb) mix_blk3(2u, b2);
            if (3u < next_nb) mix_blk3(3u, b3);
        } else {
            for (uint n = 0u; n < next_nb; ++n) {
                const float cn0 = red[n], cn1 = red[8u + n], cn2 = red[16u + n];
                device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const uint c4 = tid + j * 192u;
                    if (c4 < D4) {
                        const float4 x = ab_util::ld_bf4(src_b + c4 * 4u);
                        m0[j] = fma(float4(cn0), x, m0[j]);
                        m1[j] = fma(float4(cn1), x, m1[j]);
                        m2[j] = fma(float4(cn2), x, m2[j]);
                    }
                }
            }
        }
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            s0 += dot(m0[j], m0[j]); s1 += dot(m1[j], m1[j]); s2 += dot(m2[j], m2[j]);
        }
        const float r0 = simd_sum(s0), r1 = simd_sum(s1), r2 = simd_sum(s2);
        if (lane == 0u) {
            part[0u * 8u + sg] = r0; part[1u * 8u + sg] = r1; part[2u * 8u + sg] = r2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 6u; ++s) {
            t0 += part[0u * 8u + s]; t1 += part[1u * 8u + s]; t2 += part[2u * 8u + s];
        }
        if constexpr (IS_LOOP_V4) {
            const float mq0 = t0 / float(D) + ap.src_eps;
            const float mq1 = t1 / float(D) + ap.src_eps;
            const float mq2 = t2 / float(D) + ap.src_eps;
            if (tid == 0u) ((device float*)out_pair)[0ul * bt + t_loc] = precise::sqrt(mq0);
            if (tid == 1u) ((device float*)out_pair)[1ul * bt + t_loc] = precise::sqrt(mq1);
            if (tid == 2u) ((device float*)out_pair)[2ul * bt + t_loc] = precise::sqrt(mq2);
            device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + (0ul * bt + t_loc) * D);
            device bfloat4* d1b = (device bfloat4*)((device bfloat*)out_dest_f32 + (1ul * bt + t_loc) * D);
            device bfloat4* d2b = (device bfloat4*)((device bfloat*)out_dest_f32 + (2ul * bt + t_loc) * D);
            const float4 w0 = float4(precise::rsqrt(mq0)), w1 = float4(precise::rsqrt(mq1)), w2 = float4(precise::rsqrt(mq2));
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    d0b[c4] = bfloat4(m0[j] * w0); d1b[c4] = bfloat4(m1[j] * w1); d2b[c4] = bfloat4(m2[j] * w2);
                }
            }
        } else {
            const float4 i0 = float4(precise::rsqrt(t0 / float(D) + ap.eps));
            const float4 i1 = float4(precise::rsqrt(t1 / float(D) + ap.eps));
            const float4 i2 = float4(precise::rsqrt(t2 / float(D) + ap.eps));
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint c = c4 * 4u;
                    *(device uint2*)(out_xq + ulong(t_gl) * D + c) = as_type<uint2>(bfloat4(m0[j] * i0 * ab_util::ld_bf4(next_norm_w0 + c)));
                    *(device uint2*)(out_xk + ulong(t_gl) * D + c) = as_type<uint2>(bfloat4(m1[j] * i1 * ab_util::ld_bf4(next_norm_w1 + c)));
                    *(device uint2*)(out_xv + ulong(t_gl) * D + c) = as_type<uint2>(bfloat4(m2[j] * i2 * ab_util::ld_bf4(next_norm_w2 + c)));
                }
            }
        }
    }
    (void)p_old_sv; (void)b0; (void)b1; (void)b2; (void)b3;
}

#define DEFINE_CONV_NEXT_MIX_V14_EX(NAME, IS_LOOP_V4, Q_VAL, CACHE_BLK)                              \
kernel void NAME(                                                                                    \
    device const ushort* moe_out       [[buffer(0)]],  device const ushort* mlp_sconv_w [[buffer(1)]], \
    device ushort*       mlp_conv_ring [[buffer(2)]],  device const ushort* attn_out    [[buffer(3)]], \
    device ushort*       blocks        [[buffer(4)]],  device ushort*       partial     [[buffer(5)]], \
    device const float*  next_attn_q   [[buffer(6)]],  device const ushort* next_nw0    [[buffer(7)]], \
    device const ushort* next_nw1      [[buffer(8)]],  device const ushort* next_nw2    [[buffer(9)]], \
    device ushort*       out_xq        [[buffer(10)]], device ushort*       out_xk      [[buffer(11)]], \
    device ushort*       out_xv        [[buffer(12)]], device float*        out_dest    [[buffer(13)]], \
    device ushort*       out_tap       [[buffer(14)]], device const float*  next_msgs   [[buffer(15)]], \
    device ushort*       out_pair      [[buffer(16)]], constant ab_util::ConvNextParams& cnp [[buffer(17)]], \
    uint t_loc [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
    uint lane  [[thread_index_in_simdgroup]],    uint sg  [[simdgroup_index_in_threadgroup]]) {      \
    (void)next_msgs;                                                                                 \
    threadgroup float part[(Q_VAL == 1u ? 16u : 32u) * 8u];                                          \
    threadgroup float red[Q_VAL == 1u ? 8u : 32u];                                                   \
    conv_next_mix_v14_impl<IS_LOOP_V4, Q_VAL, CACHE_BLK>(                                            \
        moe_out, mlp_sconv_w, mlp_conv_ring, attn_out, blocks, partial, next_attn_q,                 \
        next_nw0, next_nw1, next_nw2, out_xq, out_xk, out_xv, out_dest, out_tap, out_pair,           \
        cnp, part, red, t_loc, tid, lane, sg);                                                       \
}

DEFINE_CONV_NEXT_MIX_V14_EX(ink_conv_next_mix_v14_base_q1, false, 1u, false)
DEFINE_CONV_NEXT_MIX_V14_EX(ink_conv_next_mix_v14_base_q3, false, 3u, false)
// v0.15.0 Target 3C: Scalar-register `b0..b3[3]` cached `ConvNextMix Base Q1` eliminates Pass-2 `blocks` DRAM reads at NB=3..4 (strict 0-bit-diff!)
DEFINE_CONV_NEXT_MIX_V14_EX(ink_conv_next_mix_v15_base_q1, false, 1u, true)
// v0.16.0 Target 3C: Specialized Loop v4 `ConvNextMix` (`IS_LOOP_V4=true`, Q1 & Q3, strict 0-bit-diff!)
DEFINE_CONV_NEXT_MIX_V14_EX(ink_conv_next_mix_v16_loop_q1, true, 1u, false)
DEFINE_CONV_NEXT_MIX_V14_EX(ink_conv_next_mix_v16_loop_q3, true, 3u, false)

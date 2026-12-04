// shaders/router_norm.metal — Inkling-2-Mini Launch 3 Macro-Fused Wo + AttnSconv +
// PostNorm + FP32 Sigmoid Router + Unique Expert Union + IndirectGrid
//
// Compiled IEEE-strict (-fno-fast-math). Self-contained namespace `rn_util`.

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

namespace rn_util {

constant constexpr float NV_FOLD = 4194304.0f;

struct RouterNormParams {
    uint  T;
    uint  D;
    uint  E;
    uint  K_top;
    uint  N_blocks;
    uint  Rr;
    uint  pos0;
    uint  n_wo_tgs;
    uint  flags;          // bit0: fuse_gate, bit1: is_block_first, bit2: looped_pass, bit3: open_verify,
                          // bit4: write_ring_in_kernel, bit5: write_wo_raw, bit6: is_router_only
    uint  wo_quant;
    uint  ctrl_down_quant;
    uint  ctrl_gain_quant;
    uint  ctrl_forget_quant;
    uint  grid_y_w13;
    uint  grid_y_w2;
    uint  row_offset;
    float route_scale;
    float cscale;
    float eps;
    float src_eps;
    float wo_outer_denom;
    uint  pad[3];
    uint  tree_parent[4];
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

struct IndirectDispatchArgs {
    uint x;
    uint y;
    uint z;
};

inline float bf2f(ushort u) { return as_type<float>(uint(u) << 16); }
inline ushort f2bf(float v) { return as_type<ushort>(bfloat(v)); }
inline float rA(float v) { return bf2f(f2bf(v)); }
inline float4 ld_bf4(device const ushort* ptr) { return float4(as_type<bfloat4>(*(device const uint2*)ptr)); }
inline void   st_bf4(device ushort* ptr, float4 v) { *(device uint2*)ptr = as_type<uint2>(bfloat4(v)); }
inline float4 rA4(float4 v) { return float4(bfloat4(v)); }

inline int tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline float lo_f(uint u) { return as_type<float>(u << 16); }
inline float hi_f(uint u) { return as_type<float>(u & 0xffff0000u); }

inline float dot8_u4(uint4 w, uint4 x) {
    float a = lo_f(w.x) * lo_f(x.x);
    a = fma(hi_f(w.x), hi_f(x.x), a);
    a = fma(lo_f(w.y), lo_f(x.y), a);
    a = fma(hi_f(w.y), hi_f(x.y), a);
    a = fma(lo_f(w.z), lo_f(x.z), a);
    a = fma(hi_f(w.z), hi_f(x.z), a);
    a = fma(lo_f(w.w), lo_f(x.w), a);
    a = fma(hi_f(w.w), hi_f(x.w), a);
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

// ---- P12 ----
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

// ---- FP8 / NVFP4 (branchless FP8 NaN mask + LG=8 128B NVFP4) ----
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
    float a = a0.x * lo_f(x.x);
    a = fma(b0.x, hi_f(x.x), a);
    a = fma(a0.y, lo_f(x.y), a);
    a = fma(b0.y, hi_f(x.y), a);
    a = fma(a1.x, lo_f(x.z), a);
    a = fma(b1.x, hi_f(x.z), a);
    a = fma(a1.y, lo_f(x.w), a);
    a = fma(b1.y, hi_f(x.w), a);
    return a;
}

inline float fp8_dot8(uint2 w, uint4 x) {
    uint nm = 0u;
    const float a = fp8_dot8_fast(w, x, nm);
    return ((nm & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : a;
}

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
    float4 p = w0 * float4(lo_f(x0.x), hi_f(x0.x), lo_f(x0.y), hi_f(x0.y));
    p = fma(w1, float4(lo_f(x0.z), hi_f(x0.z), lo_f(x0.w), hi_f(x0.w)), p);
    p = fma(w2, float4(lo_f(x1.x), hi_f(x1.x), lo_f(x1.y), hi_f(x1.y)), p);
    p = fma(w3, float4(lo_f(x1.z), hi_f(x1.z), lo_f(x1.w), hi_f(x1.w)), p);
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
    float a = p0.x * lo_f(x.x);
    a = fma(p1.x, hi_f(x.x), a);
    a = fma(p2.x, lo_f(x.y), a);
    a = fma(p3.x, hi_f(x.y), a);
    a = fma(p0.y, lo_f(x.z), a);
    a = fma(p1.y, hi_f(x.z), a);
    a = fma(p2.y, lo_f(x.w), a);
    a = fma(p3.y, hi_f(x.w), a);
    return a * scale_g16;
}

inline float nv_global_scale(float amax, float denom) {
    return precise::divide(precise::divide(amax * 2688.0f, denom), 2688.0f) * NV_FOLD;
}

inline float compute_wo_dot_tg(
    uint quant,
    device const uchar* w_data,
    device const uchar* w_scales,
    float global_gs,
    uint nrows,
    uint row,
    threadgroup const ushort* x_tg_row,
    uint K,
    uint sg, uint lane,
    threadgroup float* part) {
    const uint k8 = K / 8u;
    const uint lanes = 256u;
    float acc = 0.0f;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += dot8_u4(wr[i], load_uint4_tg(x_tg_row, i));
        }
    } else if (quant == 3u) {
        const P12Row pr = p12_row(w_data, (device const uint*)w_scales, nrows, row, k8);
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += dot8_u4(p12_load(pr, i), load_uint4_tg(x_tg_row, i));
        }
    } else if (quant == 4u) {
        device const uint2* wr = (device const uint2*)w_data + ulong(row) * k8;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            acc += fp8_dot8(wr[i], load_uint4_tg(x_tg_row, i));
        }
    } else {
        const uint k16 = K / 16u;
        device const uint* wr = (device const uint*)w_data + ulong(row) * k8;
        device const uchar* sr = w_scales + ulong(row) * k16;
        for (uint i = sg * 32u + lane; i < k8; i += lanes) {
            const float sc = nv_e4m3_scale(uint(sr[i >> 1]));
            acc += nv_dot8(wr[i], sc, load_uint4_tg(x_tg_row, i));
        }
    }
    const float s = simd_sum(acc);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = part[0];
    for (uint q = 1u; q < 8u; ++q) tot += part[q];
    if (quant == 4u) {
        tot *= ((device const float*)w_scales)[row] * 256.0f;
    } else if (quant == 1u || quant == 6u) {
        tot *= global_gs;
    }
    return tot;
}

// ---- Exact Router Helpers ----
inline float log1p_p(float z) {
    const float u = 1.0f + z;
    return (u == 1.0f) ? z : (precise::log(u) * precise::divide(z, u - 1.0f));
}

inline float logsigmoid_p(float z) {
    if (z >= 0.0f) return -log1p_p(precise::exp(-z));
    return z - log1p_p(precise::exp(z));
}

inline float sigmoid_p(float z) {
    return precise::divide(1.0f, 1.0f + precise::exp(-z));
}

inline bool route_better(float v1, uint i1, float v2, uint i2) {
    if (i2 == 0xFFFFFFFFu) return (i1 != 0xFFFFFFFFu) && !isnan(v1);
    if (i1 == 0xFFFFFFFFu || isnan(v1)) return false;
    if (isnan(v2)) return true;
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Single-simdgroup top-8 selection & logsigmoid softmax renormalization (* route_scale = 8.0f).
// Input `logits[0..E-1]` (`E <= 128`), `bias[0..E-1]`.
inline void route_topk8_sg(thread const float* logits_4,
                           device const float* bias,
                           device int* out_ids,
                           device float* out_wts,
                           uint E, uint K_top, float route_scale, uint lane) {
    // Each of 32 lanes holds NJ = ceil(E / 32) <= 4 experts (E=128 -> NJ=4).
    const uint NJ = (E + 31u) / 32u;
    float raw_l[4];
    float sel[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        if (j < NJ && e < E) {
            raw_l[j] = logits_4[j];
            const float sig = sigmoid_p(raw_l[j]);
            sel[j] = sig + bias[e];
        } else {
            raw_l[j] = 0.0f;
            sel[j] = -INFINITY;
        }
    }

    uint taken_mask = 0u;
    float pick_logit = 0.0f;
    for (uint k = 0u; k < K_top; ++k) {
        float bv = -INFINITY;
        float bl = 0.0f;
        uint  bi = 0xFFFFFFFFu;
        for (uint j = 0u; j < NJ; ++j) {
            const uint e = lane + 32u * j;
            if (e < E && (taken_mask & (1u << j)) == 0u) {
                if (route_better(sel[j], e, bv, bi)) {
                    bv = sel[j];
                    bl = raw_l[j];
                    bi = e;
                }
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const float ol = simd_shuffle_xor(bl, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (route_better(ov, oi, bv, bi)) {
                bv = ov;
                bl = ol;
                bi = oi;
            }
        }
        if (bi != 0xFFFFFFFFu && (bi % 32u) == lane) {
            taken_mask |= (1u << (bi / 32u));
        }
        if (lane == k) {
            pick_logit = bl;
            out_ids[k] = (bi == 0xFFFFFFFFu) ? 0 : int(bi);
        }
    }

    // Renormalize weights via softmax(logsigmoid(raw_l[ids_k])) * route_scale
    // Avoids 0/0 underflow when all 8 logits are deeply negative (l < -88).
    const bool active = lane < K_top;
    const float ls = active ? logsigmoid_p(pick_logit) : -INFINITY;
    float mx = ls;
    for (ushort off = 4; off > 0; off >>= 1) {
        mx = max(mx, simd_shuffle_xor(mx, off));
    }
    const float ex = active ? precise::exp(ls - mx) : 0.0f;
    float se = ex;
    for (ushort off = 4; off > 0; off >>= 1) {
        se += simd_shuffle_xor(se, off);
    }
    if (active) {
        out_wts[lane] = route_scale * precise::divide(ex, se);
    }
}

// Build deduplicated unique expert union table & MTLDispatchThreadgroupsIndirectArguments.
// Executed by 1 simdgroup (32 threads) or thread 0 in ascending expert_id order.
inline void build_union_table_t0(device const int*  expert_ids,
                                 device uchar*      out_union_table,
                                 device uint*       out_indirect_grid,
                                 uint R, uint E, uint K_top,
                                 uint grid_y_w13, uint grid_y_w2) {
    if (R == 0u || R > 16u) return;
    device UnionTableHeader* hdr = (device UnionTableHeader*)out_union_table;
    device UnionEntry* entries   = (device UnionEntry*)(out_union_table + sizeof(UnionTableHeader));

    uint u_count = 0u;
    for (uint e = 0u; e < E; ++e) {
        uint mask = 0u;
        uchar slots[16];
        for (uint r = 0u; r < 16u; ++r) slots[r] = 0xFFu;
        for (uint r = 0u; r < R; ++r) {
            for (uint k = 0u; k < K_top; ++k) {
                if (uint(expert_ids[r * K_top + k]) == e) {
                    mask |= (1u << r);
                    slots[r] = uchar(k);
                    break;
                }
            }
        }
        if (mask != 0u) {
            entries[u_count].expert_id = e;
            entries[u_count].row_mask  = mask;
            for (uint r = 0u; r < 16u; ++r) entries[u_count].slot_for_row[r] = slots[r];
            u_count++;
        }
    }
    hdr->u_count  = u_count;
    hdr->num_rows = R;
    hdr->pad[0]   = 0u;
    hdr->pad[1]   = 0u;

    // Two 16 B-aligned MTLDispatchThreadgroupsIndirectArguments structs (#41-#44)
    device IndirectDispatchArgs* g13 = (device IndirectDispatchArgs*)(out_indirect_grid);
    device IndirectDispatchArgs* g2  = (device IndirectDispatchArgs*)(out_indirect_grid + 4u);
    g13->x = u_count; g13->y = grid_y_w13; g13->z = 1u;
    g2->x  = u_count; g2->y  = grid_y_w2;  g2->z  = 1u;
}

// Deadlock-free atomic last-TG hand-off (coherent device memory).
inline bool rt_last(device atomic_uint* ctr, uint n, uint tid, threadgroup uint* flag) {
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

// Collaborative all-40-core SLC warm-up before `rt_last` so the finisher TG hits 48 MB SLC instead of cold DRAM.
inline uint slc_prefetch_bytes(device const void* ptr, ulong byte_len,
                               uint tgid, uint ngrid, uint tid, uint nt) {
    const ulong n_u4 = byte_len >> 4u;
    if (n_u4 == 0ul || ptr == nullptr) return 0u;
    device const uint4* p4 = (device const uint4*)ptr;
    const ulong stride = ulong(ngrid) * ulong(nt);
    uint acc = 0u;
    for (ulong i = ulong(tgid) * ulong(nt) + ulong(tid); i < n_u4; i += stride) {
        acc |= p4[i].x;
    }
    return acc;
}

inline ulong ctrl_weight_bytes(uint quant, uint rows, uint cols) {
    if (quant == 0u) return ulong(rows) * ulong(cols) * 2ul;
    if (quant == 3u) return (ulong(rows) * ulong(cols) * 6ul) >> 2u;
    return ulong(rows) * ulong(cols);
}

// ---- Simdgroup-owned wo GEMV rows (no threadgroup barriers) ----
inline uint4 ldx8(threadgroup const ushort* row, uint i) { return load_uint4_tg(row, i); }
inline uint4 ldx8(device const ushort* row, uint i) { return ((device const uint4*)row)[i]; }

// Optional fused sigmoid(gate) on a device activation chunk (bitwise twin of the TG-staged gate).
inline uint4 gate_x8(uint4 xv, uint4 gv) {
    uint4 xg;
    for (int q = 0; q < 4; ++q) {
        const float x0 = bf2f(ushort(xv[q] & 0xFFFFu)) * sigmoid_p(bf2f(ushort(gv[q] & 0xFFFFu)));
        const float x1 = bf2f(ushort(xv[q] >> 16))    * sigmoid_p(bf2f(ushort(gv[q] >> 16)));
        xg[q] = uint(f2bf(x0)) | (uint(f2bf(x1)) << 16);
    }
    return xg;
}

inline float wo_dot8(uint quant, device const uchar* w_data, device const uchar* sr, uint i,
                     thread const uint4& wv4, thread const uint2& wv2, uint wv1, uint4 xv) {
    (void)w_data;
    if (quant == 0u || quant == 3u) return dot8_u4(wv4, xv);
    if (quant == 4u) return fp8_dot8(wv2, xv);
    return nv_dot8(wv1, nv_e4m3_scale(uint(sr[i >> 1])), xv);
}

// One simdgroup computes weight row `row` against up to 4 activation rows (lane-strided chunks in order,
// then simd_sum). Weights loaded once per chunk; per-row arithmetic independent of `nr` (rows-exact).
template <typename XP>
inline void sg_wo_rows(uint quant,
                       device const uchar* w_data,
                       device const uchar* w_scales,
                       float global_gs,
                       uint nrows,
                       uint row,
                       XP x0, XP g0, bool fuse_gate, uint x_stride, uint nr,
                       uint K, uint lane,
                       thread float* out) {
    const uint k8 = K / 8u;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    P12Row pr;
    if (quant == 3u) pr = p12_row(w_data, (device const uint*)w_scales, nrows, row, k8);
    device const uchar* sr = w_scales + ulong(row) * (K / 16u);
    for (uint i = lane; i < k8; i += 32u) {
        uint4 wv4 = uint4(0u);
        uint2 wv2 = uint2(0u);
        uint  wv1 = 0u;
        if (quant == 0u) {
            wv4 = ((device const uint4*)w_data)[ulong(row) * k8 + i];
        } else if (quant == 3u) {
            wv4 = p12_load(pr, i);
        } else if (quant == 4u) {
            wv2 = ((device const uint2*)w_data)[ulong(row) * k8 + i];
        } else {
            wv1 = ((device const uint*)w_data)[ulong(row) * k8 + i];
        }
        for (uint r = 0u; r < 4u; ++r) {
            if (r < nr) {
                uint4 xv = ldx8(x0 + r * x_stride, i);
                if (fuse_gate) xv = gate_x8(xv, ldx8(g0 + r * x_stride, i));
                a[r] += wo_dot8(quant, w_data, sr, i, wv4, wv2, wv1, xv);
            }
        }
    }
    float mul = 1.0f;
    const bool scaled = (quant == 4u || quant == 1u || quant == 6u);
    if (quant == 4u) mul = ((device const float*)w_scales)[row] * 256.0f;
    else if (quant == 1u || quant == 6u) mul = global_gs;
    for (uint r = 0u; r < 4u; ++r) {
        out[r] = simd_sum(a[r]);
        if (scaled) out[r] *= mul;
    }
}

// ---- 500+ GB/s 128-Thread (4 SGs, P=2 rows/SG or LG=8 NVFP4) Wo GEMV Cores ----
inline uint4 load_x_gated8(device const ushort* xr, device const ushort* gr, uint c,
                           bool x_a16, bool g_a16, bool fuse_gate) {
    const uint4 xv = bf_load8(xr + c * 8u, x_a16);
    if (!fuse_gate) return xv;
    const uint4 gv = bf_load8(gr + c * 8u, g_a16);
    uint4 out;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float a0 = lo_f(xv[i]), a1 = hi_f(xv[i]);
        const float g0 = lo_f(gv[i]), g1 = hi_f(gv[i]);
        const float s0 = sigmoid_p(g0);
        const float s1 = sigmoid_p(g1);
        out[i] = uint(f2bf(a0 * s0)) | (uint(f2bf(a1 * s1)) << 16);
    }
    return out;
}

template <int MB, bool IS_P12, int P = 2>
inline void dense_rows32_bf16_p12(device const uchar*  w_bytes,
                                  device const uint*   p12_aux,
                                  uint total_nrows,
                                  uint row0,
                                  device const ushort* X,
                                  device const ushort* G,
                                  uint K,
                                  bool fuse_gate,
                                  uint m_valid,
                                  uint lane,
                                  thread float* out_totals) {
    const uint k8 = K / 8u;
    const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = (!fuse_gate) || (((ulong(G) & 15ul) == 0ul) && ((K & 7u) == 0u));
    const bool w_a16 = ((ulong(w_bytes) & 15ul) == 0ul) && ((K & 7u) == 0u);

    P12Row pr[P];
    device const ushort* wr_bf16[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = min(row0 + uint(q), total_nrows - 1u);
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
            for (uint u = 0u; u < U; ++u) xv[u] = load_x_gated8(X, G, c + 32u * u, x_a16, g_a16, fuse_gate);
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
            const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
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
                w0[q] = float4(lo_f(wv.x), hi_f(wv.x), lo_f(wv.y), hi_f(wv.y));
                w1[q] = float4(lo_f(wv.z), hi_f(wv.z), lo_f(wv.w), hi_f(wv.w));
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = fuse_gate
                        ? load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr, c, x_a16, g_a16, true)
                        : bf_load8(X + ulong(m) * K + c * 8u, x_a16);
                    const float4 x0 = float4(lo_f(xv.x), hi_f(xv.x), lo_f(xv.y), hi_f(xv.y));
                    const float4 x1 = float4(lo_f(xv.z), hi_f(xv.z), lo_f(xv.w), hi_f(xv.w));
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
                             uint total_nrows,
                             uint row0,
                             device const ushort* X,
                             device const ushort* G,
                             uint K,
                             bool fuse_gate,
                             uint m_valid,
                             uint lane,
                             thread float* out_totals) {
    const uint k8 = K / 8u;
    const bool x_a16 = ((ulong(X) & 15ul) == 0ul) && ((K & 7u) == 0u);
    const bool g_a16 = (!fuse_gate) || (((ulong(G) & 15ul) == 0ul) && ((K & 7u) == 0u));
    const bool w_a8  = ((ulong(w_fp8) & 7ul) == 0ul) && ((K & 7u) == 0u);

    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = min(row0 + uint(q), total_nrows - 1u);
        wr[q]    = w_fp8 + ulong(gr) * K;
        sc[q]    = row_scales[gr] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 3u;
        constexpr uint BLOCK = 32u * U; // 96 -> 384 = 4*96 (0 tail iters!)
        const uint nblk      = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) xv[u] = load_x_gated8(X, G, c + 32u * u, x_a16, g_a16, fuse_gate);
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
            const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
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
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    const float x0 = lo_f(xv.x), x1 = hi_f(xv.x), x2 = lo_f(xv.y), x3 = hi_f(xv.y);
                    const float x4 = lo_f(xv.z), x5 = hi_f(xv.z), x6 = lo_f(xv.w), x7 = hi_f(xv.w);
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

// Parallel twin of build_union_table_t0 (identical table bytes): thread `tid` owns expert `tid`,
// ascending compaction via simdgroup prefix sums. Must be called by ALL threads of the TG.
inline void build_union_table_par(device const int*  expert_ids,
                                  device uchar*      out_union_table,
                                  device uint*       out_indirect_grid,
                                  uint R, uint E, uint K_top,
                                  uint grid_y_w13, uint grid_y_w2,
                                  uint tid, uint lane, uint sg, uint nsg,
                                  threadgroup uint* sg_cnt) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const bool valid = (R > 0u && R <= 16u);
    const uint e = tid;
    uint mask = 0u;
    uchar slots[16];
    for (uint r = 0u; r < 16u; ++r) slots[r] = 0xFFu;
    if (valid && e < E) {
        for (uint r = 0u; r < R; ++r) {
            for (uint k = 0u; k < K_top; ++k) {
                if (uint(expert_ids[r * K_top + k]) == e) {
                    mask |= (1u << r);
                    slots[r] = uchar(k);
                    break;
                }
            }
        }
    }
    const uint present = (mask != 0u) ? 1u : 0u;
    const uint pre = simd_prefix_exclusive_sum(present);
    const uint tot = simd_sum(present);
    if (lane == 0u) sg_cnt[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u, u_count = 0u;
    for (uint q = 0u; q < nsg; ++q) {
        const uint c = sg_cnt[q];
        if (q < sg) base += c;
        u_count += c;
    }
    if (!valid) return;
    device UnionTableHeader* hdr = (device UnionTableHeader*)out_union_table;
    device UnionEntry* entries   = (device UnionEntry*)(out_union_table + sizeof(UnionTableHeader));
    if (present != 0u) {
        const uint idx = base + pre;
        entries[idx].expert_id = e;
        entries[idx].row_mask  = mask;
        for (uint r = 0u; r < 16u; ++r) entries[idx].slot_for_row[r] = slots[r];
    }
    if (tid == 0u) {
        hdr->u_count  = u_count;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;
        device IndirectDispatchArgs* g13 = (device IndirectDispatchArgs*)(out_indirect_grid);
        device IndirectDispatchArgs* g2  = (device IndirectDispatchArgs*)(out_indirect_grid + 4u);
        g13->x = u_count; g13->y = grid_y_w13; g13->z = 1u;
        g2->x  = u_count; g2->y  = grid_y_w2;  g2->z  = 1u;
    }
}

} // namespace rn_util

// ============================================================================
// 1. Launch 3 Macro-Fused Single-Dispatch Kernel (`!looped_pass && R <= 4`)
//    Fuses: (optional sigmoid(gate)*attn_out) -> wo -> attn_sconv -> rt_last ->
//           mlp_AttnRes -> mlp_norm -> Router (128x8 + 8.0) -> UnionTable + IndirectGrid!
// Grid: (n_wo_tgs, 1, 1), 256 threads/TG
// ============================================================================
kernel void ink_wo_postnorm_route_fused(
    device const ushort*      attn_out          [[buffer(0)]],
    device const ushort*      gate              [[buffer(1)]],
    device const uchar*       wo_data           [[buffer(2)]],
    device const uchar*       wo_scales         [[buffer(3)]],
    device const float*       wo_amax           [[buffer(4)]],
    device const ushort*      attn_sconv_w      [[buffer(5)]],
    device ushort*            attn_conv_ring    [[buffer(6)]],
    device const ushort*      blocks            [[buffer(7)]],
    device const ushort*      partial           [[buffer(8)]],
    device const float*       mlp_query         [[buffer(9)]],
    device const ushort*      mlp_norm_w        [[buffer(10)]],
    device const ushort*      router_w          [[buffer(11)]],
    device const float*       router_bias       [[buffer(12)]],
    device ushort*            out_proj          [[buffer(13)]],
    coherent(device) device ushort* out_attn_conv [[buffer(14)]],
    device ushort*            out_mlp_in        [[buffer(15)]],
    device int*               out_expert_ids    [[buffer(16)]],
    device float*             out_expert_wts    [[buffer(17)]],
    device uchar*             out_union_table   [[buffer(18)]],
    device uint*              out_indirect_grid [[buffer(19)]],
    device atomic_uint*       scratch_tg_ctr    [[buffer(20)]],
    constant rn_util::RouterNormParams& p       [[buffer(21)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    // Up to 4 * 3072 = 12288 shorts = 24576 B TG SRAM
    threadgroup ushort x_tg[12288];
    threadgroup float  part[32 * 32];
    threadgroup float  red[32];
    threadgroup uint   last_flag;

    const uint R = p.T;
    const uint D = p.D;        // 2304
    const uint K_wo = 3072u;   // H * Dh = 24 * 128
    const bool fuse_gate = (p.flags & 1u) != 0u;
    const float wo_gs = (p.wo_quant == 1u || p.wo_quant == 6u)
                        ? rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom) : 1.0f;

    // Load (and optionally gate) attn_out into TG SRAM once per TG
    for (uint r = 0u; r < R; ++r) {
        for (uint i = tid; i < K_wo; i += 256u) {
            const ulong idx = ulong(r) * K_wo + i;
            ushort xv = attn_out[idx];
            if (fuse_gate) {
                const float g = rn_util::sigmoid_p(rn_util::bf2f(gate[idx]));
                xv = rn_util::f2bf(rn_util::bf2f(xv) * g);
            }
            x_tg[r * K_wo + i] = xv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each TG computes its subset of output channels `c` across all rows `r = 0..R-1`,
    // then immediately computes attn_sconv on those channels from registers!
    for (uint c = tgid * nsg + sg; c < D; c += p.n_wo_tgs * nsg) {
        float vals[4];
        const float r_gs = ((p.flags & 1024u) != 0u && (p.wo_quant == 1u || p.wo_quant == 6u))
            ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom)
            : wo_gs;
        rn_util::sg_wo_rows(p.wo_quant, wo_data, wo_scales, r_gs, D, c,
                            (threadgroup const ushort*)x_tg, (threadgroup const ushort*)x_tg, false,
                            K_wo, R, K_wo, lane, vals);
        if (lane == 0u) {
            const bool has_tree_conv = (p.flags & 2048u) != 0u;
            ushort wo_hist[4];
            for (uint r = 0u; r < R; ++r) {
                const ushort wo_bf = rn_util::f2bf(vals[r]);
                wo_hist[r] = wo_bf;
                if ((p.flags & 32u) != 0u) out_proj[ulong(r) * D + c] = wo_bf;
            }
            for (uint r = 0u; r < R; ++r) {
                const ushort wo_bf = wo_hist[r];
                const long pp = long(p.pos0 + r);
                int tcur = int(r);
                float acc = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    float xv = 0.0f;
                    if (has_tree_conv) {
                        if (tcur >= 0) {
                            xv = rn_util::bf2f(wo_hist[uint(tcur)]);
                        } else {
                            const int q = int(p.pos0) + tcur;
                            if (q >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                        }
                        tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                    } else {
                        const long q = pp - long(l);
                        if (q >= 0) {
                            xv = (uint(q) >= p.pos0) ? rn_util::bf2f(wo_hist[uint(q) - p.pos0])
                                                     : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                        }
                    }
                    acc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, acc);
                }
                const float conv_v = rn_util::rA((acc + rn_util::bf2f(wo_bf)) * p.cscale);
                out_attn_conv[ulong(r) * D + c] = rn_util::f2bf(conv_v);
            }
            // In-kernel conv ring write (safe when R <= Rr - 3 = 16)
            if ((p.flags & 16u) != 0u) {
                for (uint r = 0u; r < R; ++r) {
                    if (r + p.Rr >= R) {
                        const uint row = (p.pos0 + r) % p.Rr;
                        attn_conv_ring[ulong(row) * D + c] = wo_hist[r];
                    }
                }
            }
        }
    }

    if (!rn_util::rt_last(scratch_tg_ctr, p.n_wo_tgs, tid, &last_flag)) return;

    // ---- Last-TG Finisher: mlp_AttnRes -> mlp_norm -> Router -> UnionTable + IndirectGrid ----
    constexpr int NE = 9;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    for (uint r = 0u; r < R; ++r) {
        float xs[6][NE];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const bool on = c < D;
            for (uint n = 0u; n < p.N_blocks; ++n) {
                xs[n][j] = on ? rn_util::bf2f(blocks[(ulong(n) * R + r) * D + c]) : 0.0f;
            }
            const ulong idx = ulong(r) * D + c;
            if (is_first) {
                xs[p.N_blocks][j]      = on ? rn_util::bf2f(partial[idx]) : 0.0f;
                xs[p.N_blocks + 1u][j] = on ? rn_util::bf2f(out_attn_conv[idx]) : 0.0f;
            } else {
                xs[p.N_blocks][j] = on ? (rn_util::bf2f(partial[idx]) + rn_util::bf2f(out_attn_conv[idx])) : 0.0f;
            }
        }

        // AttnRes depth softmax (1 query: mlp_query)
        float rvals[12];
        for (int i = 0; i < 12; ++i) rvals[i] = 0.0f;
        for (uint n = 0u; n < NS; ++n) {
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                ss = fma(xs[n][j], xs[n][j], ss);
                dt = fma((c < D) ? mlp_query[c] : 0.0f, xs[n][j], dt);
            }
            rvals[n]      = ss;
            rvals[NS + n] = dt;
        }
        for (uint i = 0u; i < 2u * NS; ++i) {
            const float s = simd_sum(rvals[i]);
            if (lane == 0u) part[i * 32u + sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint s = 0u; s < nsg; ++s) {
                    sq += part[lane * 32u + s];
                    dt += part[(NS + lane) * 32u + s];
                }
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
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mix[NE];
        float ss_mix = 0.0f;
        for (int j = 0; j < NE; ++j) {
            float a = 0.0f;
            for (uint n = 0u; n < NS; ++n) a = fma(red[n], xs[n][j], a);
            mix[j] = a;
            ss_mix = fma(a, a, ss_mix);
        }
        const float s_mix = simd_sum(ss_mix);
        if (lane == 0u) part[sg] = s_mix;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_mix = 0.0f;
        for (uint s = 0u; s < nsg; ++s) tot_mix += part[s];
        const float inv_norm = precise::rsqrt(tot_mix / float(D) + p.eps);

        // Store normed mlp_in into TG SRAM x_tg[0..D-1] and global out_mlp_in[r, :]
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) {
                const ushort bv = rn_util::f2bf(mix[j] * inv_norm * rn_util::bf2f(mlp_norm_w[c]));
                x_tg[c] = bv;
                out_mlp_in[ulong(r) * D + c] = bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((p.flags & 256u) != 0u) continue; // router runs in the follow-up ink_route_par launch

        // Compute all 128 router logits in FP32: 8 simdgroups x 16 logits/sg = 128 logits!
        const uint k8 = D / 8u;
        for (uint e0 = 0u; e0 < 16u; e0 += 4u) {
            // 4 experts in flight per simdgroup (same per-expert summation order as 1-at-a-time).
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            device const uint4* wr0 = (device const uint4*)router_w + ulong(sg * 16u + e0) * k8;
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xv = rn_util::load_uint4_tg(x_tg, i);
                for (uint j = 0u; j < 4u; ++j) {
                    if (sg * 16u + e0 + j < p.E) acc[j] += rn_util::dot8_u4(wr0[ulong(j) * k8 + i], xv);
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = sg * 16u + e0 + j;
                const float lval = simd_sum(acc[j]);
                if (lane == 0u && e < p.E) part[e] = lval;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = lane + 32u * j;
                l4[j] = (e < p.E) ? part[e] : 0.0f;
            }
            rn_util::route_topk8_sg(l4, router_bias,
                                    out_expert_ids + ulong(r) * p.K_top,
                                    out_expert_wts + ulong(r) * p.K_top,
                                    p.E, p.K_top, p.route_scale, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((p.flags & 256u) != 0u) return;
    rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                   R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                   tid, lane, sg, nsg, (threadgroup uint*)red);
}

// ============================================================================
// 1a-fast. 500+ GB/s Compile-Time Quant-Specialized 128-Thread (`0 B` TG SRAM!)
//          Wo + AttnSconv + Ring (`ink_wo_postnorm_{bf16,p12,fp8,nvfp4}_{m1,m8}`)
// ============================================================================
template <int MB, uint Q_WO, bool ALLOW_GATE, typename OutConvPtr = coherent(device) device ushort*, int P = 2>
inline void wo_postnorm_fast_impl(
    device const ushort*            attn_out,
    device const ushort*            gate,
    device const uchar*             wo_data,
    device const uchar*             wo_scales,
    device const float*             wo_amax,
    device const ushort*            attn_sconv_w,
    device ushort*                  attn_conv_ring,
    device ushort*                  out_proj,
    OutConvPtr                      out_attn_conv,
    constant rn_util::RouterNormParams& p,
    threadgroup uint4*   s_xg,
    uint tgid, uint tid, uint lane, uint sg, uint nsg = 4u,
    threadgroup ushort (*wo_hist_tg)[16] = nullptr) {
    const uint R = p.T;
    const uint D = p.D;        // 2304
    const uint K_wo = 3072u;   // 24 * 128
    if (R == 0u || R > 16u) return;

    const bool fuse_gate = ALLOW_GATE && ((p.flags & 1u) != 0u);
    constexpr bool IS_NV = (Q_WO == 1u || Q_WO == 6u);
    const bool is_nv     = (Q_WO == 99u) ? (p.wo_quant == 1u || p.wo_quant == 6u) : IS_NV;
    const bool x_a16     = ((ulong(attn_out) & 15ul) == 0ul);
    const bool g_a16     = (!fuse_gate) || ((ulong(gate) & 15ul) == 0ul);

    if (is_nv) {
        constexpr uint LG = 8u;
        const uint li = lane % LG;
        const bool amax_per_row = (p.flags & 1024u) != 0u;
        const float gs = rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom);
        const uint nc32 = K_wo / 32u;
        const uint rows_per_tg = nsg * 4u;
        for (uint c_base = tgid * rows_per_tg; c_base < D; c_base += p.n_wo_tgs * rows_per_tg) {
            const uint c = c_base + sg * 4u + (lane / LG);
            const uint r_clamp = min(c, D - 1u);
            device const uchar* wr = wo_data   + ulong(r_clamp) * (K_wo / 2u);
            device const uchar* br = wo_scales + ulong(r_clamp) * (K_wo / 16u);
            const bool wa     = ((ulong(wr) & 15ul) == 0ul);
            const bool s_even = ((ulong(br) & 1ul) == 0ul);

            if constexpr (MB == 1) {
                float acc0 = 0.0f;
                if constexpr (ALLOW_GATE) {
                    if (fuse_gate) {
                        for (uint c0 = 0u; c0 < nc32; c0 += 16u) {
                            if (tid < 64u) {
                                const uint gq = c0 * 4u + tid;
                                s_xg[tid] = (gq * 8u < K_wo)
                                    ? rn_util::load_x_gated8(attn_out, gate, gq, x_a16, g_a16, true)
                                    : uint4(0u);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            _Pragma("clang loop unroll(full)")
                            for (uint step = 0u; step < 2u; ++step) {
                                const uint cl = step * 8u + li;
                                const uint cc = c0 + cl;
                                if (cc < nc32 && c < D) {
                                    device const uchar* wp = wr + ulong(cc) * 16ul;
                                    const uint4 w4 = wa ? *(device const uint4*)wp
                                                        : uint4(uint2(*(device const packed_uint2*)wp),
                                                                uint2(*(device const packed_uint2*)(wp + 8u)));
                                    const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                                              : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                                    acc0 = rn_util::nv_dense_dot16_u2(w4.xy, rn_util::nv_e4m3_scale(s16 & 0xFFu),
                                                                      s_xg[4u * cl + 0u], s_xg[4u * cl + 1u], acc0);
                                    acc0 = rn_util::nv_dense_dot16_u2(w4.zw, rn_util::nv_e4m3_scale(s16 >> 8),
                                                                      s_xg[4u * cl + 2u], s_xg[4u * cl + 3u], acc0);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
                if (!fuse_gate && c < D) {
                    for (uint cc = li; cc < nc32; cc += LG) {
                        device const uchar* wp = wr + ulong(cc) * 16ul;
                        const uint4 w4 = wa ? *(device const uint4*)wp
                                            : uint4(uint2(*(device const packed_uint2*)wp),
                                                    uint2(*(device const packed_uint2*)(wp + 8u)));
                        const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                                  : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                        const uint4 x0 = rn_util::bf_load8(attn_out + (4u * cc + 0u) * 8u, x_a16);
                        const uint4 x1 = rn_util::bf_load8(attn_out + (4u * cc + 1u) * 8u, x_a16);
                        const uint4 x2 = rn_util::bf_load8(attn_out + (4u * cc + 2u) * 8u, x_a16);
                        const uint4 x3 = rn_util::bf_load8(attn_out + (4u * cc + 3u) * 8u, x_a16);
                        acc0 = rn_util::nv_dense_dot16_u2(w4.xy, rn_util::nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc0);
                        acc0 = rn_util::nv_dense_dot16_u2(w4.zw, rn_util::nv_e4m3_scale(s16 >> 8),     x2, x3, acc0);
                    }
                }
                acc0 += simd_shuffle_xor(acc0, 1);
                acc0 += simd_shuffle_xor(acc0, 2);
                acc0 += simd_shuffle_xor(acc0, 4);
                if (li == 0u && c < D) {
                    const float r_gs = amax_per_row ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom) : gs;
                    const ushort wo_bf = rn_util::f2bf(acc0 * r_gs);
                    if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                    const long pp = long(p.pos0);
                    float cacc = 0.0f;
                    for (uint l = 0u; l < 4u; ++l) {
                        const long q = pp - long(l);
                        float xv = 0.0f;
                        if (q >= 0) {
                            xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                           : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                        }
                        cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                    }
                    out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                    if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
                }
            } else if (c < D) {
                const uint lrow = sg * 4u + (lane / LG);
                const float r_gs = amax_per_row ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom) : gs;
                for (uint m0 = 0u; m0 < R; m0 += uint(MB)) {
                    const uint mv = min(uint(MB), R - m0);
                    float acc[MB];
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
                    for (uint cc = li; cc < nc32; cc += LG) {
                        device const uchar* wp = wr + ulong(cc) * 16ul;
                        const uint4 w4 = wa ? *(device const uint4*)wp
                                            : uint4(uint2(*(device const packed_uint2*)wp),
                                                    uint2(*(device const packed_uint2*)(wp + 8u)));
                        const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                                  : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                        const float sb0 = rn_util::nv_e4m3_scale(s16 & 0xFFu);
                        const float sb1 = rn_util::nv_e4m3_scale(s16 >> 8);
                        if constexpr (!ALLOW_GATE) {
                            float4 w0, w1, w2, w3;
                            rn_util::nv_dense_unpack8_f4(w4.x, w0, w1);
                            rn_util::nv_dense_unpack8_f4(w4.y, w2, w3);
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    device const ushort* xm = attn_out + ulong(m0 + uint(m)) * K_wo;
                                    const uint4 x0 = rn_util::bf_load8(xm + (4u * cc + 0u) * 8u, x_a16);
                                    const uint4 x1 = rn_util::bf_load8(xm + (4u * cc + 1u) * 8u, x_a16);
                                    acc[m] = rn_util::nv_dense_dot16_ff4(w0, w1, w2, w3, sb0,
                                                                         float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                                         float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                                }
                            }
                            rn_util::nv_dense_unpack8_f4(w4.z, w0, w1);
                            rn_util::nv_dense_unpack8_f4(w4.w, w2, w3);
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    device const ushort* xm = attn_out + ulong(m0 + uint(m)) * K_wo;
                                    const uint4 x2 = rn_util::bf_load8(xm + (4u * cc + 2u) * 8u, x_a16);
                                    const uint4 x3 = rn_util::bf_load8(xm + (4u * cc + 3u) * 8u, x_a16);
                                    acc[m] = rn_util::nv_dense_dot16_ff4(w0, w1, w2, w3, sb1,
                                                                         float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                                         float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                                }
                            }
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    const ulong xoff = ulong(m0 + uint(m)) * K_wo;
                                    device const ushort* xm = attn_out + xoff;
                                    device const ushort* gm = gate ? (gate + xoff) : nullptr;
                                    const uint4 x0 = rn_util::load_x_gated8(xm, gm, 4u * cc + 0u, x_a16, g_a16, fuse_gate);
                                    const uint4 x1 = rn_util::load_x_gated8(xm, gm, 4u * cc + 1u, x_a16, g_a16, fuse_gate);
                                    const uint4 x2 = rn_util::load_x_gated8(xm, gm, 4u * cc + 2u, x_a16, g_a16, fuse_gate);
                                    const uint4 x3 = rn_util::load_x_gated8(xm, gm, 4u * cc + 3u, x_a16, g_a16, fuse_gate);
                                    acc[m] = rn_util::nv_dense_dot16_u2(w4.xy, sb0, x0, x1, acc[m]);
                                    acc[m] = rn_util::nv_dense_dot16_u2(w4.zw, sb1, x2, x3, acc[m]);
                                }
                            }
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            float s = acc[m];
                            s += simd_shuffle_xor(s, 1);
                            s += simd_shuffle_xor(s, 2);
                            s += simd_shuffle_xor(s, 4);
                            if (li == 0u) wo_hist_tg[lrow][m0 + uint(m)] = rn_util::f2bf(s * r_gs);
                        }
                    }
                }
                if (li == 0u) {
                    const bool has_tree_conv = (p.flags & 2048u) != 0u;
                    for (uint r = 0u; r < R; ++r) {
                        const ushort wo_bf = wo_hist_tg[lrow][r];
                        if ((p.flags & 32u) != 0u) out_proj[ulong(r) * D + c] = wo_bf;
                        const long pp = long(p.pos0 + r);
                        int tcur = int(r);
                        float cacc = 0.0f;
                        for (uint l = 0u; l < 4u; ++l) {
                            float xv = 0.0f;
                            if (has_tree_conv) {
                                if (tcur >= 0) {
                                    xv = rn_util::bf2f(wo_hist_tg[lrow][uint(tcur)]);
                                } else {
                                    const int qp = int(p.pos0) + tcur;
                                    if (qp >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                }
                                tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                            } else {
                                const long qp = pp - long(l);
                                if (qp >= 0) {
                                    xv = (uint(qp) >= p.pos0) ? rn_util::bf2f(wo_hist_tg[lrow][uint(qp) - p.pos0])
                                                              : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                }
                            }
                            cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                        }
                        out_attn_conv[ulong(r) * D + c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                    }
                    if ((p.flags & 16u) != 0u) {
                        for (uint r = 0u; r < R; ++r) {
                            if (r + p.Rr >= R) attn_conv_ring[ulong((p.pos0 + r) % p.Rr) * D + c] = wo_hist_tg[lrow][r];
                        }
                    }
                }
            }
        }
    } else {
        (void)wo_amax;
        const uint k8 = K_wo / 8u;
        const bool w_a16 = ((ulong(wo_data) & 15ul) == 0ul);
        const bool w_a8  = ((ulong(wo_data) & 7ul) == 0ul);
        const uint rows_per_tg = nsg * uint(P);
        for (uint c_base = tgid * rows_per_tg; c_base < D; c_base += p.n_wo_tgs * rows_per_tg) {
            const uint row0 = c_base + sg * uint(P);

            if constexpr (MB == 1) {
                float totals[2] = {0.0f, 0.0f};
                if constexpr (ALLOW_GATE) {
                    if (fuse_gate) {
                        rn_util::P12Row pr[2];
                        device const ushort* wr_bf[2];
                        device const uchar*  wr_f8[2];
                        uint nm0 = 0u, nm1 = 0u;
                        const uint gr0 = min(row0 + 0u, D - 1u), gr1 = min(row0 + 1u, D - 1u);
                        if (p.wo_quant == 3u) {
                            pr[0] = rn_util::p12_row(wo_data, (device const uint*)wo_scales, D, gr0, k8);
                            pr[1] = rn_util::p12_row(wo_data, (device const uint*)wo_scales, D, gr1, k8);
                        } else if (p.wo_quant == 0u) {
                            wr_bf[0] = ((device const ushort*)wo_data) + ulong(gr0) * K_wo;
                            wr_bf[1] = ((device const ushort*)wo_data) + ulong(gr1) * K_wo;
                        } else {
                            wr_f8[0] = wo_data + ulong(gr0) * K_wo;
                            wr_f8[1] = wo_data + ulong(gr1) * K_wo;
                        }
                        float a0 = 0.0f, a1 = 0.0f;
                        for (uint c0 = 0u; c0 < k8; c0 += 64u) {
                            if (tid < 64u) {
                                const uint cc = c0 + tid;
                                s_xg[tid] = (cc < k8) ? rn_util::load_x_gated8(attn_out, gate, cc, x_a16, g_a16, true) : uint4(0u);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint step = 0u; step < 2u; ++step) {
                                const uint cl = step * 32u + lane;
                                const uint cc = c0 + cl;
                                if (cc < k8 && row0 < D) {
                                    const uint4 xv = s_xg[cl];
                                    if (p.wo_quant == 4u) {
                                        const uint2 w0 = w_a8 ? *(device const uint2*)(wr_f8[0] + cc * 8u) : uint2(*(device const packed_uint2*)(wr_f8[0] + cc * 8u));
                                        const uint2 w1 = w_a8 ? *(device const uint2*)(wr_f8[1] + cc * 8u) : uint2(*(device const packed_uint2*)(wr_f8[1] + cc * 8u));
                                        a0 += rn_util::fp8_dot8_fast(w0, xv, nm0);
                                        a1 += rn_util::fp8_dot8_fast(w1, xv, nm1);
                                    } else {
                                        const uint4 w0 = (p.wo_quant == 3u) ? rn_util::p12_load(pr[0], cc) : rn_util::bf_load8(wr_bf[0] + cc * 8u, w_a16);
                                        const uint4 w1 = (p.wo_quant == 3u) ? rn_util::p12_load(pr[1], cc) : rn_util::bf_load8(wr_bf[1] + cc * 8u, w_a16);
                                        a0 += rn_util::dot8_u4(w0, xv);
                                        a1 += rn_util::dot8_u4(w1, xv);
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                        if (p.wo_quant == 4u) {
                            device const float* rsc = (device const float*)wo_scales;
                            totals[0] = (simd_max(nm0 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a0) * (rsc[gr0] * 256.0f));
                            totals[1] = (simd_max(nm1 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a1) * (rsc[gr1] * 256.0f));
                        } else {
                            totals[0] = simd_sum(a0);
                            totals[1] = simd_sum(a1);
                        }
                    }
                }
                if (!fuse_gate && row0 < D) {
                    if constexpr (Q_WO == 99u) {
                        if (p.wo_quant == 0u) {
                            rn_util::dense_rows32_bf16_p12<1, false>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                     attn_out, gate, K_wo, false, 1u, lane, totals);
                        } else if (p.wo_quant == 3u) {
                            rn_util::dense_rows32_bf16_p12<1, true>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                    attn_out, gate, K_wo, false, 1u, lane, totals);
                        } else {
                            rn_util::dense_rows32_fp8<1>(wo_data, (device const float*)wo_scales, D, row0,
                                                         attn_out, gate, K_wo, false, 1u, lane, totals);
                        }
                    } else if constexpr (Q_WO == 0u) {
                        rn_util::dense_rows32_bf16_p12<1, false>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                 attn_out, gate, K_wo, false, 1u, lane, totals);
                    } else if constexpr (Q_WO == 3u) {
                        rn_util::dense_rows32_bf16_p12<1, true>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                attn_out, gate, K_wo, false, 1u, lane, totals);
                    } else {
                        rn_util::dense_rows32_fp8<1>(wo_data, (device const float*)wo_scales, D, row0,
                                                     attn_out, gate, K_wo, false, 1u, lane, totals);
                    }
                }
                if (lane == 0u && row0 < D) {
                    for (uint q = 0u; q < 2u; ++q) {
                        const uint c = row0 + q;
                        if (c < D) {
                            const ushort wo_bf = rn_util::f2bf(totals[q]);
                            if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                            const long pp = long(p.pos0);
                            float cacc = 0.0f;
                            for (uint l = 0u; l < 4u; ++l) {
                                const long qp = pp - long(l);
                                float xv = 0.0f;
                                if (qp >= 0) {
                                    xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                                   : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                }
                                cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                            }
                            out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                            if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
                        }
                    }
                }
            } else if (row0 < D) {
                const uint lrow0 = sg * uint(P);
                for (uint m0 = 0u; m0 < R; m0 += uint(MB)) {
                    const uint mv = min(uint(MB), R - m0);
                    float totals[P * MB];
                    device const ushort* xm = attn_out + ulong(m0) * K_wo;
                    device const ushort* gm = gate ? (gate + ulong(m0) * K_wo) : nullptr;
                    if constexpr (Q_WO == 0u) {
                        rn_util::dense_rows32_bf16_p12<MB, false, P>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                     xm, gm, K_wo, fuse_gate, mv, lane, totals);
                    } else if constexpr (Q_WO == 3u) {
                        rn_util::dense_rows32_bf16_p12<MB, true, P>(wo_data, (device const uint*)wo_scales, D, row0,
                                                                    xm, gm, K_wo, fuse_gate, mv, lane, totals);
                    } else {
                        rn_util::dense_rows32_fp8<MB, P>(wo_data, (device const float*)wo_scales, D, row0,
                                                         xm, gm, K_wo, fuse_gate, mv, lane, totals);
                    }
                    if (lane == 0u) {
                        for (uint q = 0u; q < uint(P); ++q) {
                            for (uint m = 0u; m < mv; ++m) wo_hist_tg[lrow0 + q][m0 + m] = rn_util::f2bf(totals[q * uint(MB) + m]);
                        }
                    }
                }
                if (lane == 0u) {
                    const bool has_tree_conv = (p.flags & 2048u) != 0u;
                    for (uint q = 0u; q < uint(P); ++q) {
                        const uint c = row0 + q;
                        if (c < D) {
                            for (uint r = 0u; r < R; ++r) {
                                const ushort wo_bf = wo_hist_tg[lrow0 + q][r];
                                if ((p.flags & 32u) != 0u) out_proj[ulong(r) * D + c] = wo_bf;
                                const long pp = long(p.pos0 + r);
                                int tcur = int(r);
                                float cacc = 0.0f;
                                for (uint l = 0u; l < 4u; ++l) {
                                    float xv = 0.0f;
                                    if (has_tree_conv) {
                                        if (tcur >= 0) {
                                            xv = rn_util::bf2f(wo_hist_tg[lrow0 + q][uint(tcur)]);
                                        } else {
                                            const int qp = int(p.pos0) + tcur;
                                            if (qp >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                        }
                                        tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                                    } else {
                                        const long qp = pp - long(l);
                                        if (qp >= 0) {
                                            xv = (uint(qp) >= p.pos0) ? rn_util::bf2f(wo_hist_tg[lrow0 + q][uint(qp) - p.pos0])
                                                                      : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                        }
                                    }
                                    cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                                }
                                out_attn_conv[ulong(r) * D + c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                            }
                            if ((p.flags & 16u) != 0u) {
                                for (uint r = 0u; r < R; ++r) {
                                    if (r + p.Rr >= R) attn_conv_ring[ulong((p.pos0 + r) % p.Rr) * D + c] = wo_hist_tg[lrow0 + q][r];
                                }
                            }
                        }
                    }
                }
            }
        }
        (void)w_a16;
        (void)w_a8;
    }
    (void)tid;
    (void)s_xg;
}

template <uint Q_WO, uint NT>
inline void wo_postnorm_tg_m1_impl(
    device const ushort*            attn_out,
    device const uchar*             wo_data,
    device const uchar*             wo_scales,
    device const float*             wo_amax,
    device const ushort*            attn_sconv_w,
    device ushort*                  attn_conv_ring,
    device ushort*                  out_proj,
    coherent(device) device ushort* out_attn_conv,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*             x_tg,
    uint tgid, uint tid, uint lane, uint sg);

#define DEFINE_WO_POSTNORM_NOGATE(NAME, MB, Q_WO)                                                \
kernel void NAME(device const ushort* attn_out       [[buffer(0)]],                              \
                 device const ushort* gate           [[buffer(1)]],                              \
                 device const uchar*  wo_data        [[buffer(2)]],                              \
                 device const uchar*  wo_scales      [[buffer(3)]],                              \
                 device const float*  wo_amax        [[buffer(4)]],                              \
                 device const ushort* attn_sconv_w   [[buffer(5)]],                              \
                 device ushort*       attn_conv_ring [[buffer(6)]],                              \
                 device ushort*       out_proj       [[buffer(7)]],                              \
                 device ushort*       out_attn_conv  [[buffer(8)]],                              \
                 constant rn_util::RouterNormParams& p [[buffer(9)]],                            \
                 uint tgid [[threadgroup_position_in_grid]],                                     \
                 uint tid  [[thread_position_in_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                 \
    wo_postnorm_fast_impl<MB, Q_WO, false, device ushort*>(attn_out, gate, wo_data, wo_scales, wo_amax, \
                                                           attn_sconv_w, attn_conv_ring, out_proj, out_attn_conv, \
                                                           p, nullptr, tgid, tid, lane, sg, 4u); \
}

DEFINE_WO_POSTNORM_NOGATE(ink_wo_postnorm_bf16_m1,  1, 0u)
DEFINE_WO_POSTNORM_NOGATE(ink_wo_postnorm_p12_m1,   1, 3u)
DEFINE_WO_POSTNORM_NOGATE(ink_wo_postnorm_fp8_m1,   1, 4u)
DEFINE_WO_POSTNORM_NOGATE(ink_wo_postnorm_nvfp4_m1, 1, 6u)

#define DEFINE_WO_POSTNORM_MR(NAME, MB, Q_WO)                                                    \
kernel void NAME(device const ushort* attn_out       [[buffer(0)]],                              \
                 device const ushort* gate           [[buffer(1)]],                              \
                 device const uchar*  wo_data        [[buffer(2)]],                              \
                 device const uchar*  wo_scales      [[buffer(3)]],                              \
                 device const float*  wo_amax        [[buffer(4)]],                              \
                 device const ushort* attn_sconv_w   [[buffer(5)]],                              \
                 device ushort*       attn_conv_ring [[buffer(6)]],                              \
                 device ushort*       out_proj       [[buffer(7)]],                              \
                 device ushort*       out_attn_conv  [[buffer(8)]],                              \
                 constant rn_util::RouterNormParams& p [[buffer(9)]],                            \
                 uint tgid [[threadgroup_position_in_grid]],                                     \
                 uint tid  [[thread_position_in_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup ushort wo_hist_tg[16][16];                                                       \
    wo_postnorm_fast_impl<MB, Q_WO, true, device ushort*, 2>(attn_out, gate, wo_data, wo_scales, wo_amax, \
                                                             attn_sconv_w, attn_conv_ring, out_proj, out_attn_conv, \
                                                             p, nullptr, tgid, tid, lane, sg, 4u, wo_hist_tg); \
}

#define DEFINE_WO_POSTNORM_MR_NOGATE(NAME, MB, Q_WO, P_V)                                        \
kernel void NAME(device const ushort* attn_out       [[buffer(0)]],                              \
                 device const ushort* gate           [[buffer(1)]],                              \
                 device const uchar*  wo_data        [[buffer(2)]],                              \
                 device const uchar*  wo_scales      [[buffer(3)]],                              \
                 device const float*  wo_amax        [[buffer(4)]],                              \
                 device const ushort* attn_sconv_w   [[buffer(5)]],                              \
                 device ushort*       attn_conv_ring [[buffer(6)]],                              \
                 device ushort*       out_proj       [[buffer(7)]],                              \
                 device ushort*       out_attn_conv  [[buffer(8)]],                              \
                 constant rn_util::RouterNormParams& p [[buffer(9)]],                            \
                 uint tgid [[threadgroup_position_in_grid]],                                     \
                 uint tid  [[thread_position_in_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup ushort wo_hist_tg[16][16];                                                       \
    wo_postnorm_fast_impl<MB, Q_WO, false, device ushort*, P_V>(attn_out, gate, wo_data, wo_scales, wo_amax, \
                                                                attn_sconv_w, attn_conv_ring, out_proj, out_attn_conv, \
                                                                p, nullptr, tgid, tid, lane, sg, 4u, wo_hist_tg); \
}

DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_bf16_m4,  4, 0u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_p12_m4,   4, 3u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_fp8_m4,   4, 4u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_nvfp4_m4, 4, 6u)

DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_bf16_m8,  8, 0u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_p12_m8,   8, 3u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_fp8_m8,   8, 4u)
DEFINE_WO_POSTNORM_MR(ink_wo_postnorm_nvfp4_m8, 8, 6u)

DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_bf16_m4_nogate,  4, 0u, 2)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_p12_m4_nogate,   4, 3u, 2)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_fp8_m4_nogate,   4, 4u, 2)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_nvfp4_m4_nogate, 4, 6u, 2)

DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_bf16_m8_nogate,  8, 0u, 1)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_p12_m8_nogate,   8, 3u, 1)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_fp8_m8_nogate,   8, 4u, 1)
DEFINE_WO_POSTNORM_MR_NOGATE(ink_wo_postnorm_nvfp4_m8_nogate, 8, 6u, 1)

kernel void ink_wo_postnorm_m1_gated(device const ushort* attn_out       [[buffer(0)]],
                                     device const ushort* gate           [[buffer(1)]],
                                     device const uchar*  wo_data        [[buffer(2)]],
                                     device const uchar*  wo_scales      [[buffer(3)]],
                                     device const float*  wo_amax        [[buffer(4)]],
                                     device const ushort* attn_sconv_w   [[buffer(5)]],
                                     device ushort*       attn_conv_ring [[buffer(6)]],
                                     device ushort*       out_proj       [[buffer(7)]],
                                     coherent(device) device ushort* out_attn_conv [[buffer(8)]],
                                     constant rn_util::RouterNormParams& p [[buffer(9)]],
                                     uint tgid [[threadgroup_position_in_grid]],
                                     uint tid  [[thread_position_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4 s_xg[64];
    wo_postnorm_fast_impl<1, 99u, true>(attn_out, gate, wo_data, wo_scales, wo_amax,
                                        attn_sconv_w, attn_conv_ring, out_proj, out_attn_conv,
                                        p, s_xg, tgid, tid, lane, sg, 4u);
}

// Uniform-barrier 512-thread wrapper for `mlp_AttnRes + mlp_norm` (0-bit twin of 256-thread NE=9):
// ALL 512 threads hit every `threadgroup_barrier` cleanly while `tid < 256` (`sg < 8`) executes exact NE=9 math!
template <uint NT>
inline void mlp_attnres_norm_lowgpr(
    device const ushort* blocks,
    device const ushort* partial,
    coherent(device) device const ushort* out_attn_conv,
    device const float*  mlp_query,
    device const ushort* mlp_norm_w,
    device ushort*       out_mlp_in,
    threadgroup ushort*  x_tg,
    threadgroup float*   part,
    threadgroup float*   red,
    constant rn_util::RouterNormParams& p,
    uint r, uint R, bool write_global, bool write_tg,
    uint tid, uint lane, uint sg) {
    constexpr int  NE   = 9;
    constexpr uint NP   = (NT == 128u) ? 2u : 1u;
    constexpr uint NSG0 = (NT == 128u) ? 4u : 8u;
    const uint D = p.D;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);



    if (tid < 256u) {
        for (uint n = 0u; n < NS; ++n) {
            for (uint hp = 0u; hp < NP; ++hp) {
                const uint vtid = tid + hp * 128u;
                const uint vsg  = sg + hp * NSG0;
                float ss = 0.0f, dt = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = vtid + uint(j) * 256u;
                    const float xn = ((c >= D) ? 0.0f : ((n < p.N_blocks) ? rn_util::bf2f(blocks[(ulong(n) * R + r) * D + c]) : (is_first ? ((n == p.N_blocks) ? rn_util::bf2f(partial[ulong(r) * D + c]) : rn_util::bf2f(out_attn_conv[ulong(r) * D + c])) : (rn_util::bf2f(partial[ulong(r) * D + c]) + rn_util::bf2f(out_attn_conv[ulong(r) * D + c])))));
                    ss = fma(xn, xn, ss);
                    dt = fma((c < D) ? mlp_query[c] : 0.0f, xn, dt);
                }
                ss = simd_sum(ss);
                dt = simd_sum(dt);
                if (lane == 0u) {
                    part[n * 8u + vsg]        = ss;
                    part[(NS + n) * 8u + vsg] = dt;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint s = 0u; s < 8u; ++s) {
                sq += part[lane * 8u + s];
                dt += part[(NS + lane) * 8u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
        for (uint hp = 0u; hp < NP; ++hp) {
            const uint vtid = tid + hp * 128u;
            const uint vsg  = sg + hp * NSG0;
            float ss_mix = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = vtid + uint(j) * 256u;
                float a = 0.0f;
                for (uint n = 0u; n < NS; ++n) a = fma(red[n], ((c >= D) ? 0.0f : ((n < p.N_blocks) ? rn_util::bf2f(blocks[(ulong(n) * R + r) * D + c]) : (is_first ? ((n == p.N_blocks) ? rn_util::bf2f(partial[ulong(r) * D + c]) : rn_util::bf2f(out_attn_conv[ulong(r) * D + c])) : (rn_util::bf2f(partial[ulong(r) * D + c]) + rn_util::bf2f(out_attn_conv[ulong(r) * D + c]))))), a);
                ss_mix = fma(a, a, ss_mix);
            }
            const float s_mix = simd_sum(ss_mix);
            if (lane == 0u) part[vsg] = s_mix;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot_mix = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot_mix += part[s];
        red[8] = precise::rsqrt(tot_mix / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_norm = red[8];
    for (uint c = tid; c < D; c += NT) {
        float a = 0.0f;
        for (uint n = 0u; n < NS; ++n) a = fma(red[n], ((c >= D) ? 0.0f : ((n < p.N_blocks) ? rn_util::bf2f(blocks[(ulong(n) * R + r) * D + c]) : (is_first ? ((n == p.N_blocks) ? rn_util::bf2f(partial[ulong(r) * D + c]) : rn_util::bf2f(out_attn_conv[ulong(r) * D + c])) : (rn_util::bf2f(partial[ulong(r) * D + c]) + rn_util::bf2f(out_attn_conv[ulong(r) * D + c]))))), a);
        const ushort bv = rn_util::f2bf(a * inv_norm * rn_util::bf2f(mlp_norm_w[c]));
        if (write_tg)     x_tg[c] = bv;
        if (write_global) out_mlp_in[ulong(r) * D + c] = bv;
    }
}

inline void route_topk8_sg_ids_tg(thread const float* logits_4,
                                  device const float* bias,
                                  device int* out_ids,
                                  device float* out_wts,
                                  threadgroup int* ids_tg,
                                  uint E, uint K_top, float route_scale, uint lane) {
    const uint NJ = (E + 31u) / 32u;
    float raw_l[4];
    float sel[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        if (j < NJ && e < E) {
            raw_l[j] = logits_4[j];
            sel[j] = rn_util::sigmoid_p(raw_l[j]) + bias[e];
        } else {
            raw_l[j] = 0.0f;
            sel[j] = -INFINITY;
        }
    }
    uint taken_mask = 0u;
    float pick_logit = 0.0f;
    for (uint k = 0u; k < K_top; ++k) {
        float bv = -INFINITY, bl = 0.0f;
        uint  bi = 0xFFFFFFFFu;
        for (uint j = 0u; j < NJ; ++j) {
            const uint e = lane + 32u * j;
            if (e < E && (taken_mask & (1u << j)) == 0u) {
                if (rn_util::route_better(sel[j], e, bv, bi)) { bv = sel[j]; bl = raw_l[j]; bi = e; }
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const float ol = simd_shuffle_xor(bl, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (rn_util::route_better(ov, oi, bv, bi)) { bv = ov; bl = ol; bi = oi; }
        }
        if (bi != 0xFFFFFFFFu && (bi % 32u) == lane) taken_mask |= (1u << (bi / 32u));
        if (lane == k) {
            pick_logit = bl;
            const int chosen = (bi == 0xFFFFFFFFu) ? 0 : int(bi);
            out_ids[k] = chosen;
            ids_tg[k]  = chosen;
        }
    }
    const bool active = lane < K_top;
    const float ls = active ? rn_util::logsigmoid_p(pick_logit) : -INFINITY;
    float mx = ls;
    for (ushort off = 4; off > 0; off >>= 1) mx = max(mx, simd_shuffle_xor(mx, off));
    const float ex = active ? precise::exp(ls - mx) : 0.0f;
    float se = ex;
    for (ushort off = 4; off > 0; off >>= 1) se += simd_shuffle_xor(se, off);
    if (active) out_wts[lane] = route_scale * precise::divide(ex, se);
}

inline void build_union_table_par_tg(threadgroup const int* ids_tg,
                                     device uchar*          out_union_table,
                                     device uint*           out_indirect_grid,
                                     uint R, uint E, uint K_top,
                                     uint grid_y_w13, uint grid_y_w2,
                                     uint tid, uint lane, uint sg,
                                     threadgroup uint* sg_cnt) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool valid = (R > 0u && R <= 16u);
    const uint e = tid;
    uint mask = 0u;
    uchar slots[16];
    for (uint r = 0u; r < 16u; ++r) slots[r] = 0xFFu;
    if (valid && e < E) {
        for (uint r = 0u; r < R; ++r) {
            for (uint k = 0u; k < K_top; ++k) {
                if (uint(ids_tg[r * K_top + k]) == e) {
                    mask |= (1u << r);
                    slots[r] = uchar(k);
                    break;
                }
            }
        }
    }
    if (sg < 4u) {
        const uint present = (mask != 0u) ? 1u : 0u;
        const uint tot = simd_sum(present);
        if (lane == 0u) sg_cnt[sg] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid || sg >= 4u) return;
    const uint present = (mask != 0u) ? 1u : 0u;
    const uint pre = simd_prefix_exclusive_sum(present);
    uint base = 0u, u_count = 0u;
    for (uint q = 0u; q < 4u; ++q) {
        const uint c = sg_cnt[q];
        if (q < sg) base += c;
        u_count += c;
    }
    device rn_util::UnionTableHeader* hdr = (device rn_util::UnionTableHeader*)out_union_table;
    device rn_util::UnionEntry* entries   = (device rn_util::UnionEntry*)(out_union_table + sizeof(rn_util::UnionTableHeader));
    if (present != 0u) {
        const uint idx = base + pre;
        entries[idx].expert_id = e;
        entries[idx].row_mask  = mask;
        for (uint r = 0u; r < 16u; ++r) entries[idx].slot_for_row[r] = slots[r];
    }
    if (tid == 0u) {
        hdr->u_count  = u_count;
        hdr->num_rows = R;
        hdr->pad[0]   = 0u;
        hdr->pad[1]   = 0u;
        device rn_util::IndirectDispatchArgs* g13 = (device rn_util::IndirectDispatchArgs*)(out_indirect_grid);
        device rn_util::IndirectDispatchArgs* g2  = (device rn_util::IndirectDispatchArgs*)(out_indirect_grid + 4u);
        g13->x = u_count; g13->y = grid_y_w13; g13->z = 1u;
        g2->x  = u_count; g2->y  = grid_y_w2;  g2->z  = 1u;
    }
}

// 16-warp router + topk8 + UnionTable helper (0-bit identical across R = 1..16!):
// For R==1, reads `x_tg [D]` from TG SRAM; for R>1, reads `x_dev [R, D]` from L1/L2 with MB=8 weight reuse!
inline void router_16sg_epilogue(
    threadgroup ushort*            x_tg_or_logits, // >= 4608 B (2304 shorts or 1024 floats!)
    coherent(device) device const ushort* x_dev,
    device const ushort*           router_w,
    device const float*            router_bias,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    threadgroup float*             part,
    threadgroup uint*              sg_cnt,
    threadgroup int*               ids_tg,
    constant rn_util::RouterNormParams& p,
    uint R, uint tid, uint lane, uint sg) {
    const uint D  = p.D;
    const uint k8 = D / 8u;
    const bool w_a16 = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    if (R == 1u) {
        // 16 warps x 8 experts/warp = 128 experts; reuse `xv[4]` across 2 groups of 4 experts!
        for (uint g0 = 0u; g0 < 8u; g0 += 4u) {
            const uint e0 = sg * 8u + g0;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                uint4 xv[U];
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) xv[u] = rn_util::load_uint4_tg(x_tg_or_logits, i + 32u * u);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const uint e = min(e0 + j, p.E - 1u);
                    device const ushort* wr_s = router_w + ulong(e) * D;
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        acc[j] += rn_util::dot8_u4(rn_util::bf_load8(wr_s + (i + 32u * u) * 8u, w_a16), xv[u]);
                    }
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                const uint4 xv = rn_util::load_uint4_tg(x_tg_or_logits, i);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const uint e = min(e0 + j, p.E - 1u);
                    device const ushort* wr_s = router_w + ulong(e) * D;
                    acc[j] += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16), xv);
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const float lv = simd_sum(acc[j]);
                if (lane == 0u && e0 + j < p.E) part[e0 + j] = lv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint ee = lane + 32u * j;
                l4[j] = (ee < p.E) ? part[ee] : 0.0f;
            }
            route_topk8_sg_ids_tg(l4, router_bias, out_expert_ids, out_expert_wts, ids_tg,
                                  p.E, p.K_top, p.route_scale, lane);
        }
    } else {
        const bool x_a16 = ((ulong(x_dev) & 15ul) == 0ul) && ((D & 7u) == 0u);
        threadgroup float* logits_tg = (threadgroup float*)x_tg_or_logits; // [8, 128] = 4096 B <= 4608 B
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint nr = min(8u, R - r0);
            for (uint eq = 0u; eq < 8u; eq += 2u) {
                const uint e0 = sg * 8u + eq;
                const uint ea = min(e0 + 0u, p.E - 1u), eb = min(e0 + 1u, p.E - 1u);
                device const ushort* wa = router_w + ulong(ea) * D;
                device const ushort* wb = router_w + ulong(eb) * D;
                float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0};
                for (uint i = lane; i < k8; i += 32u) {
                    const uint4 wv0 = rn_util::bf_load8(wa + i * 8u, w_a16);
                    const uint4 wv1 = rn_util::bf_load8(wb + i * 8u, w_a16);
                    _Pragma("clang loop unroll(full)")
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < nr) {
                            const uint4 xv = rn_util::bf_load8((device const ushort*)(x_dev + ulong(r0 + m) * D + i * 8u), x_a16);
                            acc0[m] += rn_util::dot8_u4(wv0, xv);
                            acc1[m] += rn_util::dot8_u4(wv1, xv);
                        }
                    }
                }
                for (uint m = 0u; m < nr; ++m) {
                    const float l0 = simd_sum(acc0[m]);
                    const float l1 = simd_sum(acc1[m]);
                    if (lane == 0u) {
                        if (e0 + 0u < p.E) logits_tg[m * 128u + e0 + 0u] = l0;
                        if (e0 + 1u < p.E) logits_tg[m * 128u + e0 + 1u] = l1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nr) {
                const uint rr = r0 + sg;
                float l4[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint ee = lane + 32u * j;
                    l4[j] = (ee < p.E) ? logits_tg[sg * 128u + ee] : 0.0f;
                }
                route_topk8_sg_ids_tg(l4, router_bias,
                                      out_expert_ids + ulong(rr) * p.K_top,
                                      out_expert_wts + ulong(rr) * p.K_top,
                                      ids_tg + rr * p.K_top,
                                      p.E, p.K_top, p.route_scale, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if ((p.flags & 64u) == 0u) {
        build_union_table_par_tg(ids_tg, out_union_table, out_indirect_grid,
                                 R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                 tid, lane, sg, sg_cnt);
    }
}

// 8-warp (`256`-thread) router + topk8 + UnionTable finisher (0-bit identical across R = 1..16!).
// Enables 4 TGs/core = 32/32 warps (100% occupancy) on `wo` while reading SLC-hot `router_w`!
inline void router_8sg_epilogue(
    threadgroup ushort*            x_tg_or_logits, // >= 4608 B (2304 shorts or 1024 floats!)
    coherent(device) device const ushort* x_dev,
    device const ushort*           router_w,
    device const float*            router_bias,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    threadgroup float*             part,
    threadgroup uint*              sg_cnt,
    threadgroup int*               ids_tg,
    constant rn_util::RouterNormParams& p,
    uint R, uint tid, uint lane, uint sg) {
    const uint D  = p.D;
    const uint k8 = D / 8u;
    const bool w_a16 = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    if (R == 1u) {
        // 8 warps x 16 experts/warp = 128 experts; reuse `xv[4]` across 4 groups of 4 experts!
        for (uint g0 = 0u; g0 < 16u; g0 += 4u) {
            const uint e0 = sg * 16u + g0;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                uint4 xv[U];
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) xv[u] = rn_util::load_uint4_tg(x_tg_or_logits, i + 32u * u);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const uint e = min(e0 + j, p.E - 1u);
                    device const ushort* wr_s = router_w + ulong(e) * D;
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        acc[j] += rn_util::dot8_u4(rn_util::bf_load8(wr_s + (i + 32u * u) * 8u, w_a16), xv[u]);
                    }
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                const uint4 xv = rn_util::load_uint4_tg(x_tg_or_logits, i);
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const uint e = min(e0 + j, p.E - 1u);
                    device const ushort* wr_s = router_w + ulong(e) * D;
                    acc[j] += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16), xv);
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const float lv = simd_sum(acc[j]);
                if (lane == 0u && e0 + j < p.E) part[e0 + j] = lv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint ee = lane + 32u * j;
                l4[j] = (ee < p.E) ? part[ee] : 0.0f;
            }
            route_topk8_sg_ids_tg(l4, router_bias, out_expert_ids, out_expert_wts, ids_tg,
                                  p.E, p.K_top, p.route_scale, lane);
        }
    } else {
        const bool x_a16 = ((ulong(x_dev) & 15ul) == 0ul) && ((D & 7u) == 0u);
        threadgroup float* logits_tg = (threadgroup float*)x_tg_or_logits;
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint nr = min(8u, R - r0);
            for (uint eq = 0u; eq < 16u; eq += 2u) {
                const uint e0 = sg * 16u + eq;
                const uint ea = min(e0 + 0u, p.E - 1u), eb = min(e0 + 1u, p.E - 1u);
                device const ushort* wa = router_w + ulong(ea) * D;
                device const ushort* wb = router_w + ulong(eb) * D;
                float acc0[8] = {0,0,0,0,0,0,0,0}, acc1[8] = {0,0,0,0,0,0,0,0};
                for (uint i = lane; i < k8; i += 32u) {
                    const uint4 wv0 = rn_util::bf_load8(wa + i * 8u, w_a16);
                    const uint4 wv1 = rn_util::bf_load8(wb + i * 8u, w_a16);
                    _Pragma("clang loop unroll(full)")
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < nr) {
                            const uint4 xv = rn_util::bf_load8((device const ushort*)(x_dev + ulong(r0 + m) * D + i * 8u), x_a16);
                            acc0[m] += rn_util::dot8_u4(wv0, xv);
                            acc1[m] += rn_util::dot8_u4(wv1, xv);
                        }
                    }
                }
                for (uint m = 0u; m < nr; ++m) {
                    const float l0 = simd_sum(acc0[m]);
                    const float l1 = simd_sum(acc1[m]);
                    if (lane == 0u) {
                        if (e0 + 0u < p.E) logits_tg[m * 128u + e0 + 0u] = l0;
                        if (e0 + 1u < p.E) logits_tg[m * 128u + e0 + 1u] = l1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nr) {
                const uint rr = r0 + sg;
                float l4[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint ee = lane + 32u * j;
                    l4[j] = (ee < p.E) ? logits_tg[sg * 128u + ee] : 0.0f;
                }
                route_topk8_sg_ids_tg(l4, router_bias,
                                      out_expert_ids + ulong(rr) * p.K_top,
                                      out_expert_wts + ulong(rr) * p.K_top,
                                      ids_tg + rr * p.K_top,
                                      p.E, p.K_top, p.route_scale, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if ((p.flags & 64u) == 0u) {
        build_union_table_par_tg(ids_tg, out_union_table, out_indirect_grid,
                                 R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                 tid, lane, sg, sg_cnt);
    }
}

// TG-SRAM-staged `attn_out [3072]` R=1 `wo + attn_sconv + ring` helper (0-bit identical to `wo_postnorm_fast_impl`!):
// Dedicates 100% of L1D cache ports to streaming `wo_data`/`wo_scales` at >540 GB/s!
template <uint Q_WO, uint NT>
inline void wo_postnorm_tg_m1_impl(
    device const ushort*            attn_out,
    device const uchar*             wo_data,
    device const uchar*             wo_scales,
    device const float*             wo_amax,
    device const ushort*            attn_sconv_w,
    device ushort*                  attn_conv_ring,
    device ushort*                  out_proj,
    coherent(device) device ushort* out_attn_conv,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*             x_tg, // >= 3072 shorts (6,144 B)
    uint tgid, uint tid, uint lane, uint sg) {
    const uint D = p.D;      // 2304
    const uint K_wo = 3072u; // 384 uint4s
    constexpr uint NSG = NT / 32u;
    const bool x_a16 = ((ulong(attn_out) & 15ul) == 0ul);
    for (uint i = tid; i < (K_wo >> 3u); i += NT) {
        *(threadgroup uint4*)(x_tg + i * 8u) = rn_util::bf_load8(attn_out + i * 8u, x_a16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr bool IS_NV = (Q_WO == 1u || Q_WO == 6u);
    if constexpr (IS_NV) {
        constexpr uint LG = 8u;
        const uint li = lane % LG;
        const float gs = rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom);
        const uint nc32 = K_wo / 32u;
        constexpr uint rows_per_tg = NSG * 4u;
        for (uint c_base = tgid * rows_per_tg; c_base < D; c_base += p.n_wo_tgs * rows_per_tg) {
            const uint c = c_base + sg * 4u + (lane / LG);
            float acc0 = 0.0f;
            if (c < D) {
                device const uchar* wr = wo_data   + ulong(c) * (K_wo / 2u);
                device const uchar* br = wo_scales + ulong(c) * (K_wo / 16u);
                const bool wa     = ((ulong(wr) & 15ul) == 0ul);
                const bool s_even = ((ulong(br) & 1ul) == 0ul);
                for (uint cc = li; cc < nc32; cc += LG) {
                    device const uchar* wp = wr + ulong(cc) * 16ul;
                    const uint4 w4 = wa ? *(device const uint4*)wp
                                        : uint4(uint2(*(device const packed_uint2*)wp),
                                                uint2(*(device const packed_uint2*)(wp + 8u)));
                    const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                              : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                    const uint4 x0 = rn_util::load_uint4_tg(x_tg, 4u * cc + 0u);
                    const uint4 x1 = rn_util::load_uint4_tg(x_tg, 4u * cc + 1u);
                    const uint4 x2 = rn_util::load_uint4_tg(x_tg, 4u * cc + 2u);
                    const uint4 x3 = rn_util::load_uint4_tg(x_tg, 4u * cc + 3u);
                    acc0 = rn_util::nv_dense_dot16_u2(w4.xy, rn_util::nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc0);
                    acc0 = rn_util::nv_dense_dot16_u2(w4.zw, rn_util::nv_e4m3_scale(s16 >> 8),     x2, x3, acc0);
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1);
            acc0 += simd_shuffle_xor(acc0, 2);
            acc0 += simd_shuffle_xor(acc0, 4);
            if (li == 0u && c < D) {
                const float r_gs = ((p.flags & 1024u) != 0u)
                    ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom)
                    : gs;
                const ushort wo_bf = rn_util::f2bf(acc0 * r_gs);
                if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                const long pp = long(p.pos0);
                float cacc = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    float xv = 0.0f;
                    if (q >= 0) {
                        xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                       : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                    }
                    cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                }
                out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
            }
        }
    } else {
        (void)wo_amax;
        const uint k8 = K_wo / 8u;
        const bool w_a16 = ((ulong(wo_data) & 15ul) == 0ul);
        const bool w_a8  = ((ulong(wo_data) & 7ul) == 0ul);
        constexpr uint rows_per_tg = NSG * 2u;
        for (uint c_base = tgid * rows_per_tg; c_base < D; c_base += p.n_wo_tgs * rows_per_tg) {
            const uint row0 = c_base + sg * 2u;
            if (row0 >= D) continue;
            const uint gr0 = min(row0 + 0u, D - 1u), gr1 = min(row0 + 1u, D - 1u);
            float totals[2] = {0.0f, 0.0f};
            if constexpr (Q_WO == 4u) {
                device const uchar* wr0 = wo_data + ulong(gr0) * K_wo;
                device const uchar* wr1 = wo_data + ulong(gr1) * K_wo;
                uint nm0 = 0u, nm1 = 0u;
                float a0 = 0.0f, a1 = 0.0f;
                constexpr uint U = 3u, BLOCK = 32u * U;
                const uint nblk = k8 / BLOCK;
                uint c = lane;
                for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
                    uint4 xv[U];
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) xv[u] = rn_util::load_uint4_tg(x_tg, c + 32u * u);
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        device const uchar* p0 = wr0 + (c + 32u * u) * 8u;
                        device const uchar* p1 = wr1 + (c + 32u * u) * 8u;
                        const uint2 w0 = w_a8 ? *(device const uint2*)p0 : uint2(*(device const packed_uint2*)p0);
                        const uint2 w1 = w_a8 ? *(device const uint2*)p1 : uint2(*(device const packed_uint2*)p1);
                        a0 += rn_util::fp8_dot8_fast(w0, xv[u], nm0);
                        a1 += rn_util::fp8_dot8_fast(w1, xv[u], nm1);
                    }
                }
                for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
                    const uint4 xv = rn_util::load_uint4_tg(x_tg, c);
                    device const uchar* p0 = wr0 + c * 8u;
                    device const uchar* p1 = wr1 + c * 8u;
                    const uint2 w0 = w_a8 ? *(device const uint2*)p0 : uint2(*(device const packed_uint2*)p0);
                    const uint2 w1 = w_a8 ? *(device const uint2*)p1 : uint2(*(device const packed_uint2*)p1);
                    a0 += rn_util::fp8_dot8_fast(w0, xv, nm0);
                    a1 += rn_util::fp8_dot8_fast(w1, xv, nm1);
                }
                device const float* rsc = (device const float*)wo_scales;
                totals[0] = (simd_max(nm0 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a0) * (rsc[gr0] * 256.0f));
                totals[1] = (simd_max(nm1 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a1) * (rsc[gr1] * 256.0f));
            } else {
                rn_util::P12Row pr0, pr1;
                device const ushort* wb0 = nullptr;
                device const ushort* wb1 = nullptr;
                if constexpr (Q_WO == 3u) {
                    pr0 = rn_util::p12_row(wo_data, (device const uint*)wo_scales, D, gr0, k8);
                    pr1 = rn_util::p12_row(wo_data, (device const uint*)wo_scales, D, gr1, k8);
                } else {
                    wb0 = ((device const ushort*)wo_data) + ulong(gr0) * K_wo;
                    wb1 = ((device const ushort*)wo_data) + ulong(gr1) * K_wo;
                }
                float a0 = 0.0f, a1 = 0.0f;
                constexpr uint U = 4u, BLOCK = 32u * U;
                const uint nblk = k8 / BLOCK;
                uint c = lane;
                for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
                    uint4 xv[U];
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) xv[u] = rn_util::load_uint4_tg(x_tg, c + 32u * u);
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        const uint4 w0 = (Q_WO == 3u) ? rn_util::p12_load(pr0, c + 32u * u) : rn_util::bf_load8(wb0 + (c + 32u * u) * 8u, w_a16);
                        const uint4 w1 = (Q_WO == 3u) ? rn_util::p12_load(pr1, c + 32u * u) : rn_util::bf_load8(wb1 + (c + 32u * u) * 8u, w_a16);
                        a0 += rn_util::dot8_u4(w0, xv[u]);
                        a1 += rn_util::dot8_u4(w1, xv[u]);
                    }
                }
                for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
                    const uint4 xv = rn_util::load_uint4_tg(x_tg, c);
                    const uint4 w0 = (Q_WO == 3u) ? rn_util::p12_load(pr0, c) : rn_util::bf_load8(wb0 + c * 8u, w_a16);
                    const uint4 w1 = (Q_WO == 3u) ? rn_util::p12_load(pr1, c) : rn_util::bf_load8(wb1 + c * 8u, w_a16);
                    a0 += rn_util::dot8_u4(w0, xv);
                    a1 += rn_util::dot8_u4(w1, xv);
                }
                totals[0] = simd_sum(a0);
                totals[1] = simd_sum(a1);
            }
            if (lane == 0u) {
                for (uint q = 0u; q < 2u; ++q) {
                    const uint c = row0 + q;
                    if (c < D) {
                        const ushort wo_bf = rn_util::f2bf(totals[q]);
                        if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                        const long pp = long(p.pos0);
                        float cacc = 0.0f;
                        for (uint l = 0u; l < 4u; ++l) {
                            const long qp = pp - long(l);
                            float xv = 0.0f;
                            if (qp >= 0) {
                                xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                               : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                            }
                            cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                        }
                        out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                        if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
                    }
                }
            }
        }
        (void)w_a16;
        (void)w_a8;
    }
}

// 4-warp (`128`-thread) ultra-low-SRAM (`1.3 KB` on MB=1 -> 8 TGs/core = 100% 32/32 SG occupancy on `wo`!)
// router + topk8 + UnionTable finisher (0-bit identical across R = 1..16!).
template <int MB>
inline void router_4sg_epilogue(
    coherent(device) device const ushort* x_dev,
    device const ushort*           router_w,
    device const float*            router_bias,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    threadgroup float*             logits_tg, // [128] for MB==1, [8*128] for MB>1
    threadgroup uint*              sg_cnt,
    threadgroup int*               ids_tg,
    constant rn_util::RouterNormParams& p,
    uint R, uint tid, uint lane, uint sg) {
    const uint D  = p.D;
    const uint k8 = D / 8u;
    const bool w_a16 = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const bool x_a16 = ((ulong(x_dev) & 15ul) == 0ul) && ((D & 7u) == 0u);
    if constexpr (MB == 1) {
        // 4 warps x 32 experts/warp = 128 experts; process 2 experts per inner pass (low GPRs, L1-cached `x_dev`!)
        device const ushort* xr = (device const ushort*)x_dev;
        for (uint eq = 0u; eq < 32u; eq += 2u) {
            const uint e0 = sg * 32u + eq;
            const uint ea = min(e0 + 0u, p.E - 1u), eb = min(e0 + 1u, p.E - 1u);
            device const ushort* wa = router_w + ulong(ea) * D;
            device const ushort* wb = router_w + ulong(eb) * D;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xv = rn_util::bf_load8(xr + i * 8u, x_a16);
                a0 += rn_util::dot8_u4(rn_util::bf_load8(wa + i * 8u, w_a16), xv);
                a1 += rn_util::dot8_u4(rn_util::bf_load8(wb + i * 8u, w_a16), xv);
            }
            const float l0 = simd_sum(a0);
            const float l1 = simd_sum(a1);
            if (lane == 0u) {
                if (e0 + 0u < p.E) logits_tg[e0 + 0u] = l0;
                if (e0 + 1u < p.E) logits_tg[e0 + 1u] = l1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint ee = lane + 32u * j;
                l4[j] = (ee < p.E) ? logits_tg[ee] : 0.0f;
            }
            route_topk8_sg_ids_tg(l4, router_bias, out_expert_ids, out_expert_wts, ids_tg,
                                  p.E, p.K_top, p.route_scale, lane);
        }
    } else {
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint nr = min(8u, R - r0);
            for (uint eq = 0u; eq < 32u; ++eq) {
                const uint e = sg * 32u + eq;
                device const ushort* we = router_w + ulong(min(e, p.E - 1u)) * D;
                float acc[8] = {0,0,0,0,0,0,0,0};
                for (uint i = lane; i < k8; i += 32u) {
                    const uint4 wv = rn_util::bf_load8(we + i * 8u, w_a16);
                    _Pragma("clang loop unroll(full)")
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < nr) {
                            const uint4 xv = rn_util::bf_load8((device const ushort*)(x_dev + ulong(r0 + m) * D + i * 8u), x_a16);
                            acc[m] += rn_util::dot8_u4(wv, xv);
                        }
                    }
                }
                for (uint m = 0u; m < nr; ++m) {
                    const float lv = simd_sum(acc[m]);
                    if (lane == 0u && e < p.E) logits_tg[m * 128u + e] = lv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint m = sg; m < nr; m += 4u) {
                const uint rr = r0 + m;
                float l4[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint ee = lane + 32u * j;
                    l4[j] = (ee < p.E) ? logits_tg[m * 128u + ee] : 0.0f;
                }
                route_topk8_sg_ids_tg(l4, router_bias,
                                      out_expert_ids + ulong(rr) * p.K_top,
                                      out_expert_wts + ulong(rr) * p.K_top,
                                      ids_tg + rr * p.K_top,
                                      p.E, p.K_top, p.route_scale, lane);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if ((p.flags & 64u) == 0u) {
        build_union_table_par_tg(ids_tg, out_union_table, out_indirect_grid,
                                 R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                 tid, lane, sg, sg_cnt);
    }
}

template <int MB, uint Q_WO>
inline void wo_postnorm_route_1launch_base_impl(
    device const ushort*           attn_out,
    device const uchar*            wo_data,
    device const uchar*            wo_scales,
    device const float*            wo_amax,
    device const ushort*           attn_sconv_w,
    device ushort*                 attn_conv_ring,
    device const ushort*           blocks,
    device const ushort*           partial,
    device const float*            mlp_query,
    device const ushort*           mlp_norm_w,
    device const ushort*           router_w,
    device const float*            router_bias,
    device ushort*                 out_proj,
    coherent(device) device ushort* out_attn_conv,
    coherent(device) device ushort* out_mlp_in,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    device atomic_uint*            ctr,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*            x_tg,
    threadgroup float*             part,
    threadgroup float*             red,
    threadgroup int*               ids_tg,
    threadgroup uint*              last_flag,
    uint tgid, uint tid, uint lane, uint sg) {
    if constexpr (MB == 1) {
        // 256 threads (`8` SGs), `7.2 KB <= 8 KB` TG SRAM -> 4 TGs/core = 100% 32/32 SG occupancy across all 40 cores!
        // Stages `attn_out [3072]` in `x_tg`, collaboratively prefetches `router_w` (589 KB) into 48 MB SLC,
        // then `rt_last` runs `mlp_attnres_norm` + `router_8sg_epilogue` from hot SLC in 1 launch!
        wo_postnorm_tg_m1_impl<Q_WO, 256u>(attn_out, wo_data, wo_scales, wo_amax,
                                           attn_sconv_w, attn_conv_ring, out_proj,
                                           out_attn_conv, p, x_tg,
                                           tgid, tid, lane, sg);
        const bool skip_router = (p.flags & 512u) != 0u;
        if (!skip_router) {
            const uint pf = rn_util::slc_prefetch_bytes(router_w, ulong(p.E) * ulong(p.D) * 2ul,
                                                        tgid, p.n_wo_tgs, tid, 256u);
            if (pf == 0xFFFFFFFFu && p.D == 0u) out_expert_ids[0] = 0;
        }
        if (!rn_util::rt_last(ctr, p.n_wo_tgs, tid, last_flag)) return;

        mlp_attnres_norm_lowgpr<256u>(blocks, partial, out_attn_conv,
                                      mlp_query, mlp_norm_w, (device ushort*)out_mlp_in,
                                      x_tg, part, red, p, 0u, 1u, true, !skip_router, tid, lane, sg);
        if (skip_router) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        router_8sg_epilogue(x_tg, out_mlp_in, router_w, router_bias,
                            out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                            part, (threadgroup uint*)red, ids_tg, p, 1u, tid, lane, sg);
    } else {
        wo_postnorm_fast_impl<MB, Q_WO, false>(attn_out, nullptr, wo_data, wo_scales, wo_amax,
                                               attn_sconv_w, attn_conv_ring, out_proj,
                                               out_attn_conv, p, nullptr,
                                               tgid, tid, lane, sg, 16u);
        if (!rn_util::rt_last(ctr, p.n_wo_tgs, tid, last_flag)) return;

        const uint R = min(p.T, 16u);
        for (uint r = 0u; r < R; ++r) {
            mlp_attnres_norm_lowgpr<512u>(blocks, partial, out_attn_conv,
                                          mlp_query, mlp_norm_w, (device ushort*)out_mlp_in,
                                          x_tg, part, red, p, r, R, true, false, tid, lane, sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        router_16sg_epilogue(x_tg, out_mlp_in, router_w, router_bias,
                             out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                             part, (threadgroup uint*)red, ids_tg, p, R, tid, lane, sg);
    }
}

#define DEFINE_WO_ROUTE_BASE_1L(NAME, MB, Q_WO)                                                   \
kernel void NAME(device const ushort*           attn_out          [[buffer(0)]],                  \
                 device const uchar*            wo_data           [[buffer(1)]],                  \
                 device const uchar*            wo_scales         [[buffer(2)]],                  \
                 device const float*            wo_amax           [[buffer(3)]],                  \
                 device const ushort*           attn_sconv_w      [[buffer(4)]],                  \
                 device ushort*                 attn_conv_ring    [[buffer(5)]],                  \
                 device const ushort*           blocks            [[buffer(6)]],                  \
                 device const ushort*           partial           [[buffer(7)]],                  \
                 device const float*            mlp_query         [[buffer(8)]],                  \
                 device const ushort*           mlp_norm_w        [[buffer(9)]],                  \
                 device const ushort*           router_w          [[buffer(10)]],                 \
                 device const float*            router_bias       [[buffer(11)]],                 \
                 device ushort*                 out_proj          [[buffer(12)]],                 \
                 coherent(device) device ushort* out_attn_conv    [[buffer(13)]],                 \
                 coherent(device) device ushort* out_mlp_in       [[buffer(14)]],                 \
                 device int*                    out_expert_ids    [[buffer(15)]],                 \
                 device float*                  out_expert_wts    [[buffer(16)]],                 \
                 device uchar*                  out_union_table   [[buffer(17)]],                 \
                 device uint*                   out_indirect_grid [[buffer(18)]],                 \
                 device atomic_uint*            ctr               [[buffer(19)]],                 \
                 constant rn_util::RouterNormParams& p            [[buffer(20)]],                 \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort x_tg[(MB == 1) ? 3072 : 2304];                                             \
    threadgroup float  part[(MB == 1) ? 128 : 256];                                               \
    threadgroup float  red[16];                                                                   \
    threadgroup int    ids_tg[16 * 8];                                                            \
    threadgroup uint   last_flag;                                                                 \
    wo_postnorm_route_1launch_base_impl<MB, Q_WO>(                                                \
        attn_out, wo_data, wo_scales, wo_amax, attn_sconv_w, attn_conv_ring,                      \
        blocks, partial, mlp_query, mlp_norm_w, router_w, router_bias,                            \
        out_proj, out_attn_conv, out_mlp_in, out_expert_ids, out_expert_wts,                      \
        out_union_table, out_indirect_grid, ctr, p,                                               \
        x_tg, part, red, ids_tg, &last_flag, tgid, tid, lane, sg);                                \
}

DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_bf16_m1,  1, 0u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_p12_m1,   1, 3u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_fp8_m1,   1, 4u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_nvfp4_m1, 1, 6u)

DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_bf16_m4,  4, 0u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_p12_m4,   4, 3u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_fp8_m4,   4, 4u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_nvfp4_m4, 4, 6u)

DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_bf16_m8,  8, 0u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_p12_m8,   8, 3u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_fp8_m8,   8, 4u)
DEFINE_WO_ROUTE_BASE_1L(ink_wo_route_base_nvfp4_m8, 8, 6u)

inline float rn_tg_ctrl_down_m1(uint quant, device const uchar* wd, device const uchar* ws,
                                uint nrows, uint row, threadgroup const ushort* x_tg, uint K, uint lane) {
    const uint k8 = K / 8u;
    float acc = 0.0f;
    if (quant == 0u) {
        device const uint4* wr = (device const uint4*)wd + ulong(row) * k8;
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += rn_util::dot8_u4(wr[c + 32u * u], rn_util::load_uint4_tg(x_tg, c + 32u * u));
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += rn_util::dot8_u4(wr[c], rn_util::load_uint4_tg(x_tg, c));
        return simd_sum(acc);
    } else if (quant == 3u) {
        const rn_util::P12Row pr = rn_util::p12_row(wd, (device const uint*)ws, nrows, row, k8);
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += rn_util::dot8_u4(rn_util::p12_load(pr, c + 32u * u), rn_util::load_uint4_tg(x_tg, c + 32u * u));
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += rn_util::dot8_u4(rn_util::p12_load(pr, c), rn_util::load_uint4_tg(x_tg, c));
        return simd_sum(acc);
    } else {
        device const uint2* wr = (device const uint2*)wd + ulong(row) * k8;
        uint nan_m = 0u;
        constexpr uint U = 3u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) acc += rn_util::fp8_dot8_fast(wr[c + 32u * u], rn_util::load_uint4_tg(x_tg, c + 32u * u), nan_m);
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) acc += rn_util::fp8_dot8_fast(wr[c], rn_util::load_uint4_tg(x_tg, c), nan_m);
        const uint any_nan = simd_max(nan_m & 0x80808080u);
        const float s = simd_sum(acc);
        return (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * (((device const float*)ws)[row] * 256.0f));
    }
}

inline float rn_load_src_loop(device const ushort* blocks,
                              device const ushort* partial,
                              coherent(device) device const ushort* out_attn_conv,
                              uint N_blocks, bool is_first,
                              uint R, uint r, uint D, uint n, uint c) {
    if (c >= D) return 0.0f;
    const ulong idx = ulong(r) * D + c;
    if (n < N_blocks) return rn_util::bf2f(blocks[(ulong(n) * R + r) * D + c]);
    if (is_first) {
        return (n == N_blocks) ? rn_util::bf2f(partial[idx]) : rn_util::bf2f(out_attn_conv[idx]);
    }
    return rn_util::bf2f(partial[idx]) + rn_util::bf2f(out_attn_conv[idx]);
}

template <int MB, uint Q_WO>
inline void wo_loop_down_impl(
    device const ushort*           attn_out,
    device const uchar*            wo_data,
    device const uchar*            wo_scales,
    device const float*            wo_amax,
    device const ushort*           attn_sconv_w,
    device ushort*                 attn_conv_ring,
    device const ushort*           blocks,
    device const ushort*           partial,
    device const float*            mlp_query,
    device const float*            msg_mlp,
    device const uchar*            cd_data,
    device const uchar*            cd_scales,
    device ushort*                 out_proj,
    coherent(device) device ushort* out_attn_conv,
    device float*                  dest_out,
    coherent(device) device ushort* pair_ws,
    device ushort*                 h_out,
    device atomic_uint*            ctr,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*            pair_tg,
    threadgroup float*             part,
    threadgroup float*             red,
    threadgroup uint*              last_flag,
    uint tgid, uint tid, uint lane, uint sg) {
    const uint R = min(p.T, 16u);
    const uint D = p.D, K = 2u * D;
    if constexpr (MB == 1) {
        wo_postnorm_tg_m1_impl<Q_WO, 256u>(attn_out, wo_data, wo_scales, wo_amax,
                                           attn_sconv_w, attn_conv_ring, out_proj,
                                           out_attn_conv, p, pair_tg,
                                           tgid, tid, lane, sg);
        const uint pf = rn_util::slc_prefetch_bytes(cd_data, rn_util::ctrl_weight_bytes(p.ctrl_down_quant, 64u, K),
                                                    tgid, p.n_wo_tgs, tid, 256u);
        if (pf == 0xFFFFFFFFu && p.D == 0u) h_out[0] = 0;
    } else {
        wo_postnorm_fast_impl<MB, Q_WO, false>(attn_out, nullptr, wo_data, wo_scales, wo_amax,
                                               attn_sconv_w, attn_conv_ring, out_proj,
                                               out_attn_conv, p, nullptr,
                                               tgid, tid, lane, sg, 16u);
    }
    if (!rn_util::rt_last(ctr, p.n_wo_tgs, tid, last_flag)) return;

    constexpr int NE = 9;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);
    constexpr uint NT_DOWN = (MB == 1) ? 256u : 512u;

    for (uint r = 0u; r < R; ++r) {
        if (tid < 256u) {
            for (uint n = 0u; n < NS; ++n) {
                float ss = 0.0f, dt = 0.0f;
                for (int j = 0; j < NE; ++j) {
                    const uint c = tid + uint(j) * 256u;
                    const float xn = rn_load_src_loop(blocks, partial, out_attn_conv, p.N_blocks, is_first, R, r, D, n, c);
                    ss = fma(xn, xn, ss);
                    dt = fma((c < D) ? mlp_query[c] : 0.0f, xn, dt);
                }
                ss = simd_sum(ss);
                dt = simd_sum(dt);
                if (lane == 0u) {
                    part[n * 8u + sg]        = ss;
                    part[(NS + n) * 8u + sg] = dt;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const bool ok = lane < NS;
            float sq = 0.0f, dt = 0.0f;
            if (ok) {
                for (uint s = 0u; s < 8u; ++s) {
                    sq += part[lane * 8u + s];
                    dt += part[(NS + lane) * 8u + s];
                }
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
            if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* mr = msg_mlp + ulong(r) * D;
        if (tid < 256u) {
            float ss0 = 0.0f, ss1 = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    float a = 0.0f;
                    for (uint n = 0u; n < NS; ++n) a = fma(red[n], rn_load_src_loop(blocks, partial, out_attn_conv, p.N_blocks, is_first, R, r, D, n, c), a);
                    const float mv = mr[c];
                    dest_out[ulong(r) * D + c] = a;
                    ss0 = fma(a, a, ss0);
                    ss1 = fma(mv, mv, ss1);
                }
            }
            const float s0 = simd_sum(ss0), s1 = simd_sum(ss1);
            if (lane == 0u) { part[sg] = s0; part[8u + sg] = s1; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 2u) {
            float acc = 0.0f;
            for (uint s = 0u; s < 8u; ++s) acc += part[tid * 8u + s];
            red[8u + tid] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float wd = precise::rsqrt(red[8] / float(D) + p.src_eps);
        const float wm = precise::rsqrt(red[9] / float(D) + p.src_eps);
        for (uint c = tid; c < D; c += NT_DOWN) {
            float a = 0.0f;
            for (uint n = 0u; n < NS; ++n) a = fma(red[n], rn_load_src_loop(blocks, partial, out_attn_conv, p.N_blocks, is_first, R, r, D, n, c), a);
            const ushort p0 = rn_util::f2bf(a * wd);
            const ushort p1 = rn_util::f2bf(mr[c] * wm);
            if (R == 1u) {
                pair_tg[c]     = p0;
                pair_tg[D + c] = p1;
            } else {
                pair_ws[ulong(r) * K + c]     = p0;
                pair_ws[ulong(r) * K + D + c] = p1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (MB == 1) {
        // 8 warps x 8 rows/warp = 64 rows via `rn_tg_ctrl_down_m1` from hot SLC!
        for (uint q = 0u; q < 8u; ++q) {
            const uint g = sg * 8u + q;
            const float val = rn_tg_ctrl_down_m1(p.ctrl_down_quant, cd_data, cd_scales, 64u, g, pair_tg, K, lane);
            if (lane == 0u) h_out[g] = rn_util::f2bf(val);
        }
    } else if (R == 1u) {
        for (uint q = 0u; q < 4u; ++q) {
            const uint g = sg * 4u + q;
            const float val = rn_tg_ctrl_down_m1(p.ctrl_down_quant, cd_data, cd_scales, 64u, g, pair_tg, K, lane);
            if (lane == 0u) h_out[g] = rn_util::f2bf(val);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint nr = min(8u, R - r0);
            device const ushort* X = (device const ushort*)(pair_ws + ulong(r0) * K);
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint row0 = pass * 32u + sg * 2u;
                float totals[16];
                if (p.ctrl_down_quant == 0u) {
                    rn_util::dense_rows32_bf16_p12<8, false>(cd_data, (device const uint*)cd_scales, 64u, row0,
                                                             X, nullptr, K, false, nr, lane, totals);
                } else if (p.ctrl_down_quant == 3u) {
                    rn_util::dense_rows32_bf16_p12<8, true>(cd_data, (device const uint*)cd_scales, 64u, row0,
                                                            X, nullptr, K, false, nr, lane, totals);
                } else {
                    rn_util::dense_rows32_fp8<8>(cd_data, (device const float*)cd_scales, 64u, row0,
                                                 X, nullptr, K, false, nr, lane, totals);
                }
                if (lane == 0u) {
                    for (uint q = 0u; q < 2u; ++q) {
                        for (uint m = 0u; m < nr; ++m) {
                            h_out[ulong(r0 + m) * 64u + row0 + q] = rn_util::f2bf(totals[q * 8u + m]);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_WO_LOOP_DOWN(NAME, MB, Q_WO)                                                       \
kernel void NAME(device const ushort*           attn_out       [[buffer(0)]],                     \
                 device const uchar*            wo_data        [[buffer(1)]],                     \
                 device const uchar*            wo_scales      [[buffer(2)]],                     \
                 device const float*            wo_amax        [[buffer(3)]],                     \
                 device const ushort*           attn_sconv_w   [[buffer(4)]],                     \
                 device ushort*                 attn_conv_ring [[buffer(5)]],                     \
                 device const ushort*           blocks         [[buffer(6)]],                     \
                 device const ushort*           partial        [[buffer(7)]],                     \
                 device const float*            mlp_query      [[buffer(8)]],                     \
                 device const float*            msg_mlp        [[buffer(9)]],                     \
                 device const uchar*            cd_data        [[buffer(10)]],                    \
                 device const uchar*            cd_scales      [[buffer(11)]],                    \
                 device ushort*                 out_proj       [[buffer(12)]],                    \
                 coherent(device) device ushort* out_attn_conv [[buffer(13)]],                    \
                 device float*                  dest_out       [[buffer(14)]],                    \
                 coherent(device) device ushort* pair_ws       [[buffer(15)]],                    \
                 device ushort*                 h_out          [[buffer(16)]],                    \
                 device atomic_uint*            ctr            [[buffer(17)]],                    \
                 constant rn_util::RouterNormParams& p         [[buffer(18)]],                    \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort pair_tg[4608];                                                             \
    threadgroup float  part[12 * 8];                                                              \
    threadgroup float  red[16];                                                                   \
    threadgroup uint   last_flag;                                                                 \
    wo_loop_down_impl<MB, Q_WO>(                                                                  \
        attn_out, wo_data, wo_scales, wo_amax, attn_sconv_w, attn_conv_ring,                      \
        blocks, partial, mlp_query, msg_mlp, cd_data, cd_scales,                                  \
        out_proj, out_attn_conv, dest_out, pair_ws, h_out, ctr, p,                                \
        pair_tg, part, red, &last_flag, tgid, tid, lane, sg);                                     \
}

DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_bf16_m1,  1, 0u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_p12_m1,   1, 3u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_fp8_m1,   1, 4u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_nvfp4_m1, 1, 6u)

DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_bf16_m4,  4, 0u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_p12_m4,   4, 3u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_fp8_m4,   4, 4u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_nvfp4_m4, 4, 6u)

DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_bf16_m8,  8, 0u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_p12_m8,   8, 3u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_fp8_m8,   8, 4u)
DEFINE_WO_LOOP_DOWN(ink_wo_loop_down_nvfp4_m8, 8, 6u)

// Launch 2 of Loop `wo_route`: 72 TGs x 256 threads (8 warps, 32 channels/TG across ALL 40 GPU cores!) or 36 TGs x 512 threads.
// Phase A: `ctrl_gain + ctrl_forget + blend` -> `y_ws [R, D]` + `ss_ws [R, ngrid]` + collaborative 40-core SLC prefetch of `router_w`!
// Phase B (`rt_last`): `mlp_norm -> smem_hx / out_mlp_in -> router_8sg_epilogue / router_16sg_epilogue` from hot SLC!
kernel void ink_loop_gf_norm_route(
    device const float*            dest_in           [[buffer(0)]],
    device const float*            msg_mlp           [[buffer(1)]],
    device const ushort*           h_in              [[buffer(2)]],
    device const uchar*            cg_data           [[buffer(3)]],
    device const uchar*            cg_scales         [[buffer(4)]],
    device const uchar*            cf_data           [[buffer(5)]],
    device const uchar*            cf_scales         [[buffer(6)]],
    device const ushort*           mlp_norm_w        [[buffer(7)]],
    device const ushort*           router_w          [[buffer(8)]],
    device const float*            router_bias       [[buffer(9)]],
    coherent(device) device ushort* out_mlp_in       [[buffer(10)]],
    device int*                    out_expert_ids    [[buffer(11)]],
    device float*                  out_expert_wts    [[buffer(12)]],
    device uchar*                  out_union_table   [[buffer(13)]],
    device uint*                   out_indirect_grid [[buffer(14)]],
    coherent(device) device float* y_ws              [[buffer(15)]], // [R, D]
    coherent(device) device float* ss_ws             [[buffer(16)]], // [R, ngrid]
    device atomic_uint*            ctr               [[buffer(17)]],
    constant rn_util::RouterNormParams& p            [[buffer(18)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint nt    [[threads_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    // 4,608 B (x_tg[2304] / h_tg[16*64] / logits[8*128]) + 1,024 B part + 512 B ids + 64 B red = 6.2 KB <= 8 KB!
    threadgroup ushort smem_hx[2304];
    threadgroup float  part[16 * 16];
    threadgroup uint   sg_cnt[16];
    threadgroup int    ids_tg[16 * 8];
    threadgroup uint   last_flag;

    const uint D = p.D, R = min(p.T, 16u), G = 64u;
    for (uint i = tid; i < R * G; i += nt) smem_hx[i] = h_in[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sub = lane & 7u;      // 0..7 -> 8-elem chunk of G=64
    const uint grp = lane >> 3u;     // 0..3 -> 4 channels per warp
    const uint c_per_tg = nsg * 4u;  // 32 (nt=256) or 64 (nt=512)
    const uint c   = tgid * c_per_tg + sg * 4u + grp;
    const bool on  = c < D;
    const uint k8  = 8u;

    uint4 wg4 = uint4(0u), wf4 = uint4(0u);
    uint2 wg2 = uint2(0u), wf2 = uint2(0u);
    float g_mul = 1.0f, f_mul = 1.0f;
    if (on) {
        if (p.ctrl_gain_quant == 0u) {
            wg4 = ((device const uint4*)cg_data)[ulong(c) * k8 + sub];
        } else if (p.ctrl_gain_quant == 3u) {
            const rn_util::P12Row pr = rn_util::p12_row(cg_data, (device const uint*)cg_scales, D, c, k8);
            wg4 = rn_util::p12_load(pr, sub);
        } else {
            wg2   = ((device const uint2*)cg_data)[ulong(c) * k8 + sub];
            g_mul = ((device const float*)cg_scales)[c] * 256.0f;
        }
        if (p.ctrl_forget_quant == 0u) {
            wf4 = ((device const uint4*)cf_data)[ulong(c) * k8 + sub];
        } else if (p.ctrl_forget_quant == 3u) {
            const rn_util::P12Row pr = rn_util::p12_row(cf_data, (device const uint*)cf_scales, D, c, k8);
            wf4 = rn_util::p12_load(pr, sub);
        } else {
            wf2   = ((device const uint2*)cf_data)[ulong(c) * k8 + sub];
            f_mul = ((device const float*)cf_scales)[c] * 256.0f;
        }
    }

    for (uint r = 0u; r < R; ++r) {
        const uint4 xv = rn_util::load_uint4_tg(smem_hx + r * G, sub);
        uint nm_g = 0u, nm_f = 0u;
        float gn = on ? ((p.ctrl_gain_quant == 4u)   ? rn_util::fp8_dot8_fast(wg2, xv, nm_g) : rn_util::dot8_u4(wg4, xv)) : 0.0f;
        float fg = on ? ((p.ctrl_forget_quant == 4u) ? rn_util::fp8_dot8_fast(wf2, xv, nm_f) : rn_util::dot8_u4(wf4, xv)) : 0.0f;
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        if (p.ctrl_gain_quant == 4u) {
            nm_g |= simd_shuffle_xor(nm_g, ushort(1));
            nm_g |= simd_shuffle_xor(nm_g, ushort(2));
            nm_g |= simd_shuffle_xor(nm_g, ushort(4));
        }
        if (p.ctrl_forget_quant == 4u) {
            nm_f |= simd_shuffle_xor(nm_f, ushort(1));
            nm_f |= simd_shuffle_xor(nm_f, ushort(2));
            nm_f |= simd_shuffle_xor(nm_f, ushort(4));
        }
        float y_sq = 0.0f;
        if (on && sub == 0u) {
            gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
            fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            const float dv = dest_in[ulong(r) * D + c];
            const float mv = msg_mlp[ulong(r) * D + c];
            const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * mv;
            y_ws[ulong(r) * D + c] = y;
            y_sq = y * y;
        }
        const float sq = simd_sum(y_sq);
        if (lane == 0u) part[r * 16u + sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        float t = 0.0f;
        for (uint s = 0u; s < nsg; ++s) t += part[tid * 16u + s];
        ss_ws[ulong(tid) * ngrid + tgid] = t;
    }

    if ((p.flags & 512u) == 0u) {
        const uint pf = rn_util::slc_prefetch_bytes(router_w, ulong(p.E) * ulong(D) * 2ul,
                                                    tgid, ngrid, tid, nt);
        if (pf == 0xFFFFFFFFu && p.D == 0u) out_expert_ids[0] = 0;
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;

    if (R == 1u) {
        if (sg == 0u) {
            float t = 0.0f;
            for (uint q = lane; q < ngrid; q += 32u) t += ss_ws[q];
            t = simd_sum(t);
            if (lane == 0u) part[0] = precise::rsqrt(t / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = part[0];
        for (uint cc = tid; cc < D; cc += nt) {
            const ushort bv = rn_util::f2bf(y_ws[cc] * inv * rn_util::bf2f(mlp_norm_w[cc]));
            smem_hx[cc] = bv;
            out_mlp_in[cc] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint rr = sg; rr < R; rr += nsg) {
            float t = 0.0f;
            for (uint q = lane; q < ngrid; q += 32u) t += ss_ws[ulong(rr) * ngrid + q];
            t = simd_sum(t);
            const float inv = precise::rsqrt(t / float(D) + p.eps);
            coherent(device) device const float* yr = y_ws + ulong(rr) * D;
            coherent(device) device ushort* xr = out_mlp_in + ulong(rr) * D;
            for (uint cc = lane; cc < D; cc += 32u) {
                xr[cc] = rn_util::f2bf(yr[cc] * inv * rn_util::bf2f(mlp_norm_w[cc]));
            }
        }
        if ((p.flags & 512u) != 0u) return;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if ((p.flags & 512u) != 0u) return;
    if (nsg == 8u) {
        router_8sg_epilogue(smem_hx, out_mlp_in, router_w, router_bias,
                            out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                            part, sg_cnt, ids_tg, p, R, tid, lane, sg);
    } else {
        router_16sg_epilogue(smem_hx, out_mlp_in, router_w, router_bias,
                             out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                             part, sg_cnt, ids_tg, p, R, tid, lane, sg);
    }
}

// 1-Launch Loop `wo_route` (`R == 1`, `256` threads/TG = `8` warps, ZERO `xs[][]` / `ss_tile[]` GPR bloat!):
// Stages `attn_out [3072]` in `pair_tg`, collaboratively prefetches `cd + cg + cf + router_w` into 48 MB SLC across all 40 cores,
// then `rt_last` runs `mlp_AttnRes + pair + ctrl_down + ctrl_gf + norm + router_8sg + union` in ONE SINGLE KERNEL LAUNCH!
template <uint Q_WO>
inline void wo_loop_all_m1_impl(
    device const ushort*           attn_out,
    device const uchar*            wo_data,
    device const uchar*            wo_scales,
    device const float*            wo_amax,
    device const ushort*           attn_sconv_w,
    device ushort*                 attn_conv_ring,
    device const ushort*           blocks,
    device const ushort*           partial,
    device const float*            mlp_query,
    device const float*            msg_mlp,
    device const uchar*            cd_data,
    device const uchar*            cd_scales,
    device const uchar*            cg_data,
    device const uchar*            cg_scales,
    device const uchar*            cf_data,
    device const uchar*            cf_scales,
    device const ushort*           mlp_norm_w,
    device const ushort*           router_w,
    device const float*            router_bias,
    device ushort*                 out_proj,
    coherent(device) device ushort* out_attn_conv,
    coherent(device) device ushort* out_mlp_in,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    device float*                  dest_ws, // [D]
    device atomic_uint*            ctr,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*            pair_tg, // [4608] = 9,216 B (reused for x_wo[3072], y_f32[2304] AND x_tg[2304]!)
    threadgroup ushort*            h_tg,    // [64]
    threadgroup float*             part,    // [16 * 16]
    threadgroup float*             red,     // [72]
    threadgroup int*               ids_tg,  // [16 * 8]
    threadgroup uint*              last_flag,
    uint tgid, uint tid, uint lane, uint sg) {
    const uint D = p.D, K = 2u * D;
    wo_postnorm_tg_m1_impl<Q_WO, 256u>(attn_out, wo_data, wo_scales, wo_amax,
                                       attn_sconv_w, attn_conv_ring, out_proj,
                                       out_attn_conv, p, pair_tg,
                                       tgid, tid, lane, sg);
    uint pf = rn_util::slc_prefetch_bytes(cd_data, rn_util::ctrl_weight_bytes(p.ctrl_down_quant, 64u, K),
                                          tgid, p.n_wo_tgs, tid, 256u);
    pf |= rn_util::slc_prefetch_bytes(cg_data, rn_util::ctrl_weight_bytes(p.ctrl_gain_quant, D, 64u),
                                      tgid, p.n_wo_tgs, tid, 256u);
    pf |= rn_util::slc_prefetch_bytes(cf_data, rn_util::ctrl_weight_bytes(p.ctrl_forget_quant, D, 64u),
                                      tgid, p.n_wo_tgs, tid, 256u);
    pf |= rn_util::slc_prefetch_bytes(router_w, ulong(p.E) * ulong(D) * 2ul,
                                      tgid, p.n_wo_tgs, tid, 256u);
    if (pf == 0xFFFFFFFFu && p.D == 0u) out_expert_ids[0] = 0;

    if (!rn_util::rt_last(ctr, p.n_wo_tgs, tid, last_flag)) return;

    constexpr int NE = 9;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    for (uint n = 0u; n < NS; ++n) {
        float ss = 0.0f, dt = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float xn = rn_load_src_loop(blocks, partial, out_attn_conv, p.N_blocks, is_first, 1u, 0u, D, n, c);
            ss = fma(xn, xn, ss);
            dt = fma((c < D) ? mlp_query[c] : 0.0f, xn, dt);
        }
        ss = simd_sum(ss);
        dt = simd_sum(dt);
        if (lane == 0u) {
            part[n * 8u + sg]        = ss;
            part[(NS + n) * 8u + sg] = dt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint s = 0u; s < 8u; ++s) {
                sq += part[lane * 8u + s];
                dt += part[(NS + lane) * 8u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            float a = 0.0f;
            for (uint n = 0u; n < NS; ++n) {
                a = fma(red[n], rn_load_src_loop(blocks, partial, out_attn_conv, p.N_blocks, is_first, 1u, 0u, D, n, c), a);
            }
            const float mv = msg_mlp[c];
            dest_ws[c] = a;
            ss0 = fma(a, a, ss0);
            ss1 = fma(mv, mv, ss1);
        }
    }
    const float s0 = simd_sum(ss0), s1 = simd_sum(ss1);
    if (lane == 0u) { part[sg] = s0; part[8u + sg] = s1; }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid < 2u) {
        float acc = 0.0f;
        for (uint s = 0u; s < 8u; ++s) acc += part[tid * 8u + s];
        red[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = precise::rsqrt(red[0] / float(D) + p.src_eps);
    const float wm = precise::rsqrt(red[1] / float(D) + p.src_eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            pair_tg[c]     = rn_util::f2bf(dest_ws[c] * wd);
            pair_tg[D + c] = rn_util::f2bf(msg_mlp[c] * wm);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint q = 0u; q < 8u; ++q) {
        const uint g = sg * 8u + q;
        const float val = rn_tg_ctrl_down_m1(p.ctrl_down_quant, cd_data, cd_scales, 64u, g, pair_tg, K, lane);
        if (lane == 0u) h_tg[g] = rn_util::f2bf(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 72 tiles of 32 channels (matching `ink_loop_gf_norm_route` `72 x 256` 0-bit!):
    threadgroup float* y_tg = (threadgroup float*)pair_tg;
    const uint sub = lane & 7u;
    const uint grp = lane >> 3u;
    const uint4 h_vec = rn_util::load_uint4_tg(h_tg, sub);
    for (uint tx = 0u; tx < 72u; ++tx) {
        const uint c = tx * 32u + sg * 4u + grp;
        uint nm_g = 0u, nm_f = 0u;
        float g_mul = 1.0f, f_mul = 1.0f;
        float gn = 0.0f, fg = 0.0f;
        if (c < D) {
            if (p.ctrl_gain_quant == 0u) {
                gn = rn_util::dot8_u4(((device const uint4*)cg_data)[ulong(c) * 8u + sub], h_vec);
            } else if (p.ctrl_gain_quant == 3u) {
                const rn_util::P12Row pr = rn_util::p12_row(cg_data, (device const uint*)cg_scales, D, c, 8u);
                gn = rn_util::dot8_u4(rn_util::p12_load(pr, sub), h_vec);
            } else {
                gn = rn_util::fp8_dot8_fast(((device const uint2*)cg_data)[ulong(c) * 8u + sub], h_vec, nm_g);
                g_mul = ((device const float*)cg_scales)[c] * 256.0f;
            }
            if (p.ctrl_forget_quant == 0u) {
                fg = rn_util::dot8_u4(((device const uint4*)cf_data)[ulong(c) * 8u + sub], h_vec);
            } else if (p.ctrl_forget_quant == 3u) {
                const rn_util::P12Row pr = rn_util::p12_row(cf_data, (device const uint*)cf_scales, D, c, 8u);
                fg = rn_util::dot8_u4(rn_util::p12_load(pr, sub), h_vec);
            } else {
                fg = rn_util::fp8_dot8_fast(((device const uint2*)cf_data)[ulong(c) * 8u + sub], h_vec, nm_f);
                f_mul = ((device const float*)cf_scales)[c] * 256.0f;
            }
        }
        gn += simd_shuffle_xor(gn, ushort(1));
        gn += simd_shuffle_xor(gn, ushort(2));
        gn += simd_shuffle_xor(gn, ushort(4));
        fg += simd_shuffle_xor(fg, ushort(1));
        fg += simd_shuffle_xor(fg, ushort(2));
        fg += simd_shuffle_xor(fg, ushort(4));
        if (p.ctrl_gain_quant == 4u) {
            nm_g |= simd_shuffle_xor(nm_g, ushort(1));
            nm_g |= simd_shuffle_xor(nm_g, ushort(2));
            nm_g |= simd_shuffle_xor(nm_g, ushort(4));
        }
        if (p.ctrl_forget_quant == 4u) {
            nm_f |= simd_shuffle_xor(nm_f, ushort(1));
            nm_f |= simd_shuffle_xor(nm_f, ushort(2));
            nm_f |= simd_shuffle_xor(nm_f, ushort(4));
        }
        float y_sq = 0.0f;
        if (c < D && sub == 0u) {
            gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
            fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
            const float y = (1.0f - precise::tanh(fg)) * dest_ws[c] + precise::tanh(gn) * msg_mlp[c];
            y_tg[c] = y;
            y_sq = y * y;
        }
        const float sq = simd_sum(y_sq);
        if (lane == 0u) part[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint s = 0u; s < 8u; ++s) t += part[s];
            red[tx] = t;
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
    ushort bvals[NE];
    for (int j = 0; j < NE; ++j) {
        const uint cc = tid + uint(j) * 256u;
        if (cc < D) {
            bvals[j] = rn_util::f2bf(y_tg[cc] * inv * rn_util::bf2f(mlp_norm_w[cc]));
            out_mlp_in[cc] = bvals[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < NE; ++j) {
        const uint cc = tid + uint(j) * 256u;
        if (cc < D) pair_tg[cc] = bvals[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    router_8sg_epilogue(pair_tg, out_mlp_in, router_w, router_bias,
                        out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                        part, (threadgroup uint*)red, ids_tg, p, 1u, tid, lane, sg);
}

#define DEFINE_WO_LOOP_ALL_1L(NAME, Q_WO)                                                         \
kernel void NAME(device const ushort*           attn_out          [[buffer(0)]],                  \
                 device const uchar*            wo_data           [[buffer(1)]],                  \
                 device const uchar*            wo_scales         [[buffer(2)]],                  \
                 device const float*            wo_amax           [[buffer(3)]],                  \
                 device const ushort*           attn_sconv_w      [[buffer(4)]],                  \
                 device ushort*                 attn_conv_ring    [[buffer(5)]],                  \
                 device const ushort*           blocks            [[buffer(6)]],                  \
                 device const ushort*           partial           [[buffer(7)]],                  \
                 device const float*            mlp_query         [[buffer(8)]],                  \
                 device const float*            msg_mlp           [[buffer(9)]],                  \
                 device const uchar*            cd_data           [[buffer(10)]],                 \
                 device const uchar*            cd_scales         [[buffer(11)]],                 \
                 device const uchar*            cg_data           [[buffer(12)]],                 \
                 device const uchar*            cg_scales         [[buffer(13)]],                 \
                 device const uchar*            cf_data           [[buffer(14)]],                 \
                 device const uchar*            cf_scales         [[buffer(15)]],                 \
                 device const ushort*           mlp_norm_w        [[buffer(16)]],                 \
                 device const ushort*           router_w          [[buffer(17)]],                 \
                 device const float*            router_bias       [[buffer(18)]],                 \
                 device ushort*                 out_proj          [[buffer(19)]],                 \
                 coherent(device) device ushort* out_attn_conv    [[buffer(20)]],                 \
                 coherent(device) device ushort* out_mlp_in       [[buffer(21)]],                 \
                 device int*                    out_expert_ids    [[buffer(22)]],                 \
                 device float*                  out_expert_wts    [[buffer(23)]],                 \
                 device uchar*                  out_union_table   [[buffer(24)]],                 \
                 device uint*                   out_indirect_grid [[buffer(25)]],                 \
                 device float*                  dest_ws           [[buffer(26)]],                 \
                 device atomic_uint*            ctr               [[buffer(27)]],                 \
                 constant rn_util::RouterNormParams& p            [[buffer(28)]],                 \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup ushort pair_tg[4608];                                                             \
    threadgroup ushort h_tg[64];                                                                  \
    threadgroup float  part[16 * 16];                                                             \
    threadgroup float  red[72];                                                                   \
    threadgroup int    ids_tg[16 * 8];                                                            \
    threadgroup uint   last_flag;                                                                 \
    wo_loop_all_m1_impl<Q_WO>(                                                                    \
        attn_out, wo_data, wo_scales, wo_amax, attn_sconv_w, attn_conv_ring,                      \
        blocks, partial, mlp_query, msg_mlp, cd_data, cd_scales, cg_data, cg_scales,              \
        cf_data, cf_scales, mlp_norm_w, router_w, router_bias,                                    \
        out_proj, out_attn_conv, out_mlp_in, out_expert_ids, out_expert_wts,                      \
        out_union_table, out_indirect_grid, dest_ws, ctr, p,                                      \
        pair_tg, h_tg, part, red, ids_tg, &last_flag, tgid, tid, lane, sg);                       \
}

DEFINE_WO_LOOP_ALL_1L(ink_wo_loop_all_bf16_m1,  0u)
DEFINE_WO_LOOP_ALL_1L(ink_wo_loop_all_p12_m1,   3u)
DEFINE_WO_LOOP_ALL_1L(ink_wo_loop_all_fp8_m1,   4u)
DEFINE_WO_LOOP_ALL_1L(ink_wo_loop_all_nvfp4_m1, 6u)

// Shared 256-thread (`8` SGs, `NE = 9`, zero `xs[6][9]` GPR spill!) `mlp_AttnRes + mlp_norm` ->
// 0-bit identical across `R=1..16` (`ink_mlp_norm_route_m1`, `ink_mlp_attnres_norm_par`, AND `ink_mix_route_part`)!
inline void mlp_attnres_norm_256(
    device const ushort* blocks,
    device const ushort* partial,
    device const ushort* out_attn_conv,
    device const float*  mlp_query,
    device const ushort* mlp_norm_w,
    device ushort*       out_mlp_in,
    threadgroup ushort*  x_tg,
    threadgroup float*   part,
    threadgroup float*   red,
    constant rn_util::RouterNormParams& p,
    uint r, uint R, bool write_global, bool write_tg,
    uint tid, uint lane, uint sg, uint nsg) {
    constexpr int NE = 9;
    const uint D = p.D;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    for (uint n = 0u; n < p.N_blocks; ++n) {
        device const ushort* src = blocks + (ulong(n) * R + r) * D;
        float ss = 0.0f, dt = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float x = (c < D) ? rn_util::bf2f(src[c]) : 0.0f;
            ss = fma(x, x, ss);
            dt = fma((c < D) ? mlp_query[c] : 0.0f, x, dt);
        }
        const float s_ss = simd_sum(ss);
        const float s_dt = simd_sum(dt);
        if (lane == 0u) {
            part[n * 8u + sg]        = s_ss;
            part[(NS + n) * 8u + sg] = s_dt;
        }
    }
    {
        device const ushort* pr_s = partial + ulong(r) * D;
        device const ushort* ac_s = out_attn_conv + ulong(r) * D;
        if (is_first) {
            float ss0 = 0.0f, dt0 = 0.0f, ss1 = 0.0f, dt1 = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float qv = (c < D) ? mlp_query[c] : 0.0f;
                const float x0 = (c < D) ? rn_util::bf2f(pr_s[c]) : 0.0f;
                const float x1 = (c < D) ? rn_util::bf2f(ac_s[c]) : 0.0f;
                ss0 = fma(x0, x0, ss0); dt0 = fma(qv, x0, dt0);
                ss1 = fma(x1, x1, ss1); dt1 = fma(qv, x1, dt1);
            }
            ss0 = simd_sum(ss0); dt0 = simd_sum(dt0);
            ss1 = simd_sum(ss1); dt1 = simd_sum(dt1);
            if (lane == 0u) {
                const uint n0 = p.N_blocks, n1 = p.N_blocks + 1u;
                part[n0 * 8u + sg]        = ss0;
                part[(NS + n0) * 8u + sg] = dt0;
                part[n1 * 8u + sg]        = ss1;
                part[(NS + n1) * 8u + sg] = dt1;
            }
        } else {
            float ss = 0.0f, dt = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float x = (c < D) ? (rn_util::bf2f(pr_s[c]) + rn_util::bf2f(ac_s[c])) : 0.0f;
                ss = fma(x, x, ss);
                dt = fma((c < D) ? mlp_query[c] : 0.0f, x, dt);
            }
            ss = simd_sum(ss); dt = simd_sum(dt);
            if (lane == 0u) {
                const uint n0 = p.N_blocks;
                part[n0 * 8u + sg]        = ss;
                part[(NS + n0) * 8u + sg] = dt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint s = 0u; s < nsg; ++s) {
                sq += part[lane * 8u + s];
                dt += part[(NS + lane) * 8u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mix[NE];
    for (int j = 0; j < NE; ++j) mix[j] = 0.0f;
    for (uint n = 0u; n < p.N_blocks; ++n) {
        device const ushort* src = blocks + (ulong(n) * R + r) * D;
        const float cn = red[n];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            mix[j] = fma(cn, (c < D) ? rn_util::bf2f(src[c]) : 0.0f, mix[j]);
        }
    }
    {
        device const ushort* pr_s = partial + ulong(r) * D;
        device const ushort* ac_s = out_attn_conv + ulong(r) * D;
        if (is_first) {
            const float c0 = red[p.N_blocks], c1 = red[p.N_blocks + 1u];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                mix[j] = fma(c0, (c < D) ? rn_util::bf2f(pr_s[c]) : 0.0f, mix[j]);
                mix[j] = fma(c1, (c < D) ? rn_util::bf2f(ac_s[c]) : 0.0f, mix[j]);
            }
        } else {
            const float c0 = red[p.N_blocks];
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                mix[j] = fma(c0, (c < D) ? (rn_util::bf2f(pr_s[c]) + rn_util::bf2f(ac_s[c])) : 0.0f, mix[j]);
            }
        }
    }
    float ss_mix = 0.0f;
    for (int j = 0; j < NE; ++j) ss_mix = fma(mix[j], mix[j], ss_mix);
    const float s_mix = simd_sum(ss_mix);
    if (lane == 0u) part[sg] = s_mix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_mix = 0.0f;
    for (uint s = 0u; s < nsg; ++s) tot_mix += part[s];
    const float inv_norm = precise::rsqrt(tot_mix / float(D) + p.eps);

    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            const ushort bv = rn_util::f2bf(mix[j] * inv_norm * rn_util::bf2f(mlp_norm_w[c]));
            if (write_tg)     x_tg[c] = bv;
            if (write_global) out_mlp_in[ulong(r) * D + c] = bv;
        }
    }
}

// Single-launch R = 1..16 non-looped `mlp_AttnRes + mlp_norm + router + topk8 + UnionTable`!
kernel void ink_mlp_norm_route_m1(
    device const ushort*           blocks            [[buffer(0)]],
    device const ushort*           partial           [[buffer(1)]],
    device const ushort*           out_attn_conv     [[buffer(2)]],
    device const float*            mlp_query         [[buffer(3)]],
    device const ushort*           mlp_norm_w        [[buffer(4)]],
    device const ushort*           router_w          [[buffer(5)]],
    device const float*            router_bias       [[buffer(6)]],
    device ushort*                 out_mlp_in        [[buffer(7)]],
    device int*                    out_expert_ids    [[buffer(8)]],
    device float*                  out_expert_wts    [[buffer(9)]],
    device uchar*                  out_union_table   [[buffer(10)]],
    device uint*                   out_indirect_grid [[buffer(11)]],
    coherent(device) device float* logits            [[buffer(12)]],
    device atomic_uint*            ctr               [[buffer(13)]],
    constant rn_util::RouterNormParams& p            [[buffer(14)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort x_tg[2304];
    threadgroup float  part[12 * 8];
    threadgroup float  red[8];
    threadgroup uint   last_flag;
    threadgroup uint   sg_cnt[8];

    const uint R           = min(p.T, 16u);
    const uint D           = p.D;
    const uint k8          = D / 8u;
    const uint rows_per_tg = (p.E + ngrid - 1u) / ngrid; // 128 / 32 = 4
    const bool w_a16       = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const uint e           = tgid * rows_per_tg + sg;
    device const ushort* wr_s = (e < p.E) ? (router_w + ulong(e) * D) : router_w;

    if (R == 1u) {
        mlp_attnres_norm_256(blocks, partial, out_attn_conv, mlp_query, mlp_norm_w,
                             out_mlp_in, x_tg, part, red, p, 0u, 1u, (tgid == 0u), true,
                             tid, lane, sg, nsg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < rows_per_tg && e < p.E) {
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            float acc = 0.0f;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint c = i + 32u * u;
                    acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                            rn_util::load_uint4_tg(x_tg, c));
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                        rn_util::load_uint4_tg(x_tg, i));
            }
            const float lv = simd_sum(acc);
            if (lane == 0u) logits[e] = lv;
        }
        if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;
        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint ee = lane + 32u * j;
                l4[j] = (ee < p.E) ? logits[ee] : 0.0f;
            }
            rn_util::route_topk8_sg(l4, router_bias, out_expert_ids, out_expert_wts,
                                    p.E, p.K_top, p.route_scale, lane);
        }
        if ((p.flags & 64u) == 0u) {
            rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                           1u, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                           tid, lane, sg, nsg, sg_cnt);
        }
        return;
    }

    for (uint r = 0u; r < R; ++r) {
        mlp_attnres_norm_256(blocks, partial, out_attn_conv, mlp_query, mlp_norm_w,
                             out_mlp_in, x_tg, part, red, p, r, R, (tgid == 0u), true,
                             tid, lane, sg, nsg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < rows_per_tg && e < p.E) {
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            float acc = 0.0f;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint c = i + 32u * u;
                    acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                            rn_util::load_uint4_tg(x_tg, c));
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                        rn_util::load_uint4_tg(x_tg, i));
            }
            const float lv = simd_sum(acc);
            if (lane == 0u) logits[ulong(r) * p.E + e] = lv;
        }
        if (r + 1u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;

    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// Barrier-free inner-loop TG-local `ctrl_gain + ctrl_forget + blend + exact 72-tile RMSNorm + 32-core Router + UnionTable` (`R == 1`, `256` thr/TG)!
// Eliminates `ink_loop_gf_par` launch & cross-TG barrier AND `y_ws`/`ss_ws` DRAM round-trip while keeping 100% 0-bit parity!
inline void rn_gf_norm_route_32core_m1(
    device const float*            dest_in,
    device const float*            msg_mlp,
    device const uchar*            cg_data,
    device const uchar*            cg_scales,
    device const uchar*            cf_data,
    device const uchar*            cf_scales,
    device const ushort*           mlp_norm_w,
    device const ushort*           router_w,
    device const float*            router_bias,
    device ushort*                 out_mlp_in,
    device int*                    out_expert_ids,
    device float*                  out_expert_wts,
    device uchar*                  out_union_table,
    device uint*                   out_indirect_grid,
    coherent(device) device float* logits,
    device atomic_uint*            ctr,
    constant rn_util::RouterNormParams& p,
    threadgroup float*             y_tg,     // [2304] = 9,216 B (reused as `ushort x_tg[2304]`!)
    threadgroup const ushort*      h_tg,     // [64]
    threadgroup float*             part_72,  // [72 * 8] = 2,304 B
    threadgroup float*             red_72,   // [72] = 288 B
    threadgroup uint*              sg_cnt,   // [8]
    threadgroup uint*              last_flag,
    bool                           use_tg_dest,
    uint tgid, uint ngrid, uint tid, uint lane, uint sg, uint nsg) {
    const uint D  = p.D;
    const uint k8 = D / 8u;
    const uint sub      = lane & 7u;
    const uint grp      = lane >> 3u;
    const uint tx_sub   = sg >> 2u; // 0..1
    const uint sg_in_tx = sg & 3u;  // 0..3
    const uint4 h_vec   = rn_util::load_uint4_tg(h_tg, sub);

    for (uint base_tx = 0u; base_tx < 72u; base_tx += 2u) {
        const uint tx = base_tx + tx_sub;
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 2u; ++u) {
            const uint sg_orig = 2u * sg_in_tx + u;
            const uint c       = tx * 32u + sg_orig * 4u + grp;
            const bool on      = (tx < 72u) && (c < D);
            uint nm_g = 0u, nm_f = 0u;
            float g_mul = 1.0f, f_mul = 1.0f;
            float gn = 0.0f, fg = 0.0f;
            if (on) {
                if (p.ctrl_gain_quant == 0u) {
                    gn = rn_util::dot8_u4(((device const uint4*)cg_data)[ulong(c) * 8u + sub], h_vec);
                } else if (p.ctrl_gain_quant == 3u) {
                    const rn_util::P12Row pr = rn_util::p12_row(cg_data, (device const uint*)cg_scales, D, c, 8u);
                    gn = rn_util::dot8_u4(rn_util::p12_load(pr, sub), h_vec);
                } else {
                    gn = rn_util::fp8_dot8_fast(((device const uint2*)cg_data)[ulong(c) * 8u + sub], h_vec, nm_g);
                    g_mul = ((device const float*)cg_scales)[c] * 256.0f;
                }
                if (p.ctrl_forget_quant == 0u) {
                    fg = rn_util::dot8_u4(((device const uint4*)cf_data)[ulong(c) * 8u + sub], h_vec);
                } else if (p.ctrl_forget_quant == 3u) {
                    const rn_util::P12Row pr = rn_util::p12_row(cf_data, (device const uint*)cf_scales, D, c, 8u);
                    fg = rn_util::dot8_u4(rn_util::p12_load(pr, sub), h_vec);
                } else {
                    fg = rn_util::fp8_dot8_fast(((device const uint2*)cf_data)[ulong(c) * 8u + sub], h_vec, nm_f);
                    f_mul = ((device const float*)cf_scales)[c] * 256.0f;
                }
            }
            gn += simd_shuffle_xor(gn, ushort(1));
            gn += simd_shuffle_xor(gn, ushort(2));
            gn += simd_shuffle_xor(gn, ushort(4));
            fg += simd_shuffle_xor(fg, ushort(1));
            fg += simd_shuffle_xor(fg, ushort(2));
            fg += simd_shuffle_xor(fg, ushort(4));
            if (p.ctrl_gain_quant == 4u) {
                nm_g |= simd_shuffle_xor(nm_g, ushort(1));
                nm_g |= simd_shuffle_xor(nm_g, ushort(2));
                nm_g |= simd_shuffle_xor(nm_g, ushort(4));
            }
            if (p.ctrl_forget_quant == 4u) {
                nm_f |= simd_shuffle_xor(nm_f, ushort(1));
                nm_f |= simd_shuffle_xor(nm_f, ushort(2));
                nm_f |= simd_shuffle_xor(nm_f, ushort(4));
            }
            float y_sq = 0.0f;
            if (on && sub == 0u) {
                gn = ((nm_g & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (gn * g_mul);
                fg = ((nm_f & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (fg * f_mul);
                const float dv = use_tg_dest ? y_tg[c] : dest_in[c];
                const float y  = (1.0f - precise::tanh(fg)) * dv + precise::tanh(gn) * msg_mlp[c];
                y_tg[c] = y;
                y_sq = y * y;
            }
            const float sq = simd_sum(y_sq);
            if (lane == 0u && tx < 72u) part_72[tx * 8u + sg_orig] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 72u) {
        float t = 0.0f;
        for (uint q = 0u; q < 8u; ++q) t += part_72[tid * 8u + q];
        red_72[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float t = 0.0f;
        for (uint q = lane; q < 72u; q += 32u) t += red_72[q];
        t = simd_sum(t);
        if (lane == 0u) red_72[0] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = red_72[0];
    const bool write_gm = (tgid == 0u);
    ushort bvals[9];
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        const uint cc = tid + uint(j) * 256u;
        bvals[j] = 0u;
        if (cc < D) {
            const ushort bv = rn_util::f2bf(y_tg[cc] * inv * rn_util::bf2f(mlp_norm_w[cc]));
            bvals[j] = bv;
            if (write_gm) out_mlp_in[cc] = bv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup ushort* x_tg = (threadgroup ushort*)y_tg;
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        const uint cc = tid + uint(j) * 256u;
        if (cc < D) x_tg[cc] = bvals[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows_per_tg = (p.E + ngrid - 1u) / ngrid;
    const bool w_a16       = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const uint e           = tgid * rows_per_tg + sg;
    if (sg < rows_per_tg && e < p.E) {
        device const ushort* wr_s = router_w + ulong(e) * D;
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        float acc = 0.0f;
        uint i = lane;
        for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) {
                const uint c = i + 32u * u;
                acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                        rn_util::load_uint4_tg(x_tg, c));
            }
        }
        for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
            acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                    rn_util::load_uint4_tg(x_tg, i));
        }
        const float lv = simd_sum(acc);
        if (lane == 0u) logits[e] = lv;
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, last_flag)) return;
    if (sg == 0u) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias, out_expert_ids, out_expert_wts,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       1u, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// Mode 6 (3-launch `wo_route_loop`, -24 barriers/step): 32 TGs x 256 threads reading `h_in [64]` + `dest_in [D]`!
kernel void ink_norm_route_from_h_m1(
    device const float*            dest_in           [[buffer(0)]],
    device const float*            msg_mlp           [[buffer(1)]],
    device const ushort*           h_in              [[buffer(2)]],
    device const uchar*            cg_data           [[buffer(3)]],
    device const uchar*            cg_scales         [[buffer(4)]],
    device const uchar*            cf_data           [[buffer(5)]],
    device const uchar*            cf_scales         [[buffer(6)]],
    device const ushort*           mlp_norm_w        [[buffer(7)]],
    device const ushort*           router_w          [[buffer(8)]],
    device const float*            router_bias       [[buffer(9)]],
    device ushort*                 out_mlp_in        [[buffer(10)]],
    device int*                    out_expert_ids    [[buffer(11)]],
    device float*                  out_expert_wts    [[buffer(12)]],
    device uchar*                  out_union_table   [[buffer(13)]],
    device uint*                   out_indirect_grid [[buffer(14)]],
    coherent(device) device float* logits            [[buffer(15)]],
    device atomic_uint*            ctr               [[buffer(16)]],
    constant rn_util::RouterNormParams& p            [[buffer(17)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup float  y_tg[2304];
    threadgroup ushort h_tg[64];
    threadgroup float  part_72[72 * 8];
    threadgroup float  red_72[72];
    threadgroup uint   sg_cnt[8];
    threadgroup uint   last_flag;
    if (tid < 64u) h_tg[tid] = h_in[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rn_gf_norm_route_32core_m1(dest_in, msg_mlp, cg_data, cg_scales, cf_data, cf_scales,
                               mlp_norm_w, router_w, router_bias, out_mlp_in,
                               out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                               logits, ctr, p, y_tg, h_tg, part_72, red_72, sg_cnt, &last_flag,
                               /*use_tg_dest=*/false, tgid, ngrid, tid, lane, sg, nsg);
}

// Mode 5 (2-launch `wo_route_loop`, -48 barriers/step): 32 TGs x 256 threads fusing
// `mlp_AttnRes + pair + ctrl_down + ctrl_gain/forget + RMSNorm + 32-core Router + UnionTable`!
kernel void ink_mlp_loop_norm_route_m1(
    device const ushort*           blocks            [[buffer(0)]],
    device const ushort*           partial           [[buffer(1)]],
    device const ushort*           out_attn_conv     [[buffer(2)]],
    device const float*            mlp_query         [[buffer(3)]],
    device const float*            msg_mlp           [[buffer(4)]],
    device const uchar*            cd_data           [[buffer(5)]],
    device const uchar*            cd_scales         [[buffer(6)]],
    device const uchar*            cg_data           [[buffer(7)]],
    device const uchar*            cg_scales         [[buffer(8)]],
    device const uchar*            cf_data           [[buffer(9)]],
    device const uchar*            cf_scales         [[buffer(10)]],
    device const ushort*           mlp_norm_w        [[buffer(11)]],
    device const ushort*           router_w          [[buffer(12)]],
    device const float*            router_bias       [[buffer(13)]],
    device ushort*                 out_mlp_in        [[buffer(14)]],
    device int*                    out_expert_ids    [[buffer(15)]],
    device float*                  out_expert_wts    [[buffer(16)]],
    device uchar*                  out_union_table   [[buffer(17)]],
    device uint*                   out_indirect_grid [[buffer(18)]],
    coherent(device) device float* logits            [[buffer(19)]],
    device atomic_uint*            ctr               [[buffer(20)]],
    constant rn_util::RouterNormParams& p            [[buffer(21)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort pair_tg[4608]; // 9,216 B -> reused as `float y_tg[2304]` -> `ushort x_tg[2304]`!
    threadgroup ushort h_tg[64];
    threadgroup float  part_72[72 * 8];
    threadgroup float  red_72[72];
    threadgroup uint   sg_cnt[8];
    threadgroup uint   last_flag;

    constexpr int NE = 9;
    const uint D = p.D, K = 2u * D;
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    for (uint n = 0u; n < p.N_blocks; ++n) {
        device const ushort* src = blocks + ulong(n) * D;
        float ss = 0.0f, dt = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float x = (c < D) ? rn_util::bf2f(src[c]) : 0.0f;
            ss = fma(x, x, ss);
            dt = fma((c < D) ? mlp_query[c] : 0.0f, x, dt);
        }
        ss = simd_sum(ss); dt = simd_sum(dt);
        if (lane == 0u) {
            part_72[n * 8u + sg]        = ss;
            part_72[(NS + n) * 8u + sg] = dt;
        }
    }
    if (is_first) {
        float ss0 = 0.0f, dt0 = 0.0f, ss1 = 0.0f, dt1 = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float qv = (c < D) ? mlp_query[c] : 0.0f;
            const float x0 = (c < D) ? rn_util::bf2f(partial[c]) : 0.0f;
            const float x1 = (c < D) ? rn_util::bf2f(out_attn_conv[c]) : 0.0f;
            ss0 = fma(x0, x0, ss0); dt0 = fma(qv, x0, dt0);
            ss1 = fma(x1, x1, ss1); dt1 = fma(qv, x1, dt1);
        }
        ss0 = simd_sum(ss0); dt0 = simd_sum(dt0);
        ss1 = simd_sum(ss1); dt1 = simd_sum(dt1);
        if (lane == 0u) {
            const uint n0 = p.N_blocks, n1 = p.N_blocks + 1u;
            part_72[n0 * 8u + sg]        = ss0;
            part_72[(NS + n0) * 8u + sg] = dt0;
            part_72[n1 * 8u + sg]        = ss1;
            part_72[(NS + n1) * 8u + sg] = dt1;
        }
    } else {
        float ss = 0.0f, dt = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float x = (c < D) ? (rn_util::bf2f(partial[c]) + rn_util::bf2f(out_attn_conv[c])) : 0.0f;
            ss = fma(x, x, ss);
            dt = fma((c < D) ? mlp_query[c] : 0.0f, x, dt);
        }
        ss = simd_sum(ss); dt = simd_sum(dt);
        if (lane == 0u) {
            const uint n0 = p.N_blocks;
            part_72[n0 * 8u + sg]        = ss;
            part_72[(NS + n0) * 8u + sg] = dt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint q = 0u; q < 8u; ++q) {
                sq += part_72[lane * 8u + q];
                dt += part_72[(NS + lane) * 8u + q];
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
        if (lane < 8u) red_72[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dv_reg[NE];
    for (int j = 0; j < NE; ++j) dv_reg[j] = 0.0f;
    for (uint n = 0u; n < p.N_blocks; ++n) {
        device const ushort* src = blocks + ulong(n) * D;
        const float cn = red_72[n];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            dv_reg[j] = fma(cn, (c < D) ? rn_util::bf2f(src[c]) : 0.0f, dv_reg[j]);
        }
    }
    if (is_first) {
        const float c0 = red_72[p.N_blocks], c1 = red_72[p.N_blocks + 1u];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            dv_reg[j] = fma(c0, (c < D) ? rn_util::bf2f(partial[c]) : 0.0f, dv_reg[j]);
            dv_reg[j] = fma(c1, (c < D) ? rn_util::bf2f(out_attn_conv[c]) : 0.0f, dv_reg[j]);
        }
    } else {
        const float c0 = red_72[p.N_blocks];
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            const float x = (c < D) ? (rn_util::bf2f(partial[c]) + rn_util::bf2f(out_attn_conv[c])) : 0.0f;
            dv_reg[j] = fma(c0, x, dv_reg[j]);
        }
    }

    float ss0 = 0.0f, ss1 = 0.0f;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            ss0 = fma(dv_reg[j], dv_reg[j], ss0);
            ss1 = fma(msg_mlp[c], msg_mlp[c], ss1);
        }
    }
    const float s0v = simd_sum(ss0), s1v = simd_sum(ss1);
    if (lane == 0u) { part_72[sg] = s0v; part_72[8u + sg] = s1v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint q = 0u; q < 8u; ++q) {
        acc0 += part_72[q];
        acc1 += part_72[8u + q];
    }
    const float wd = precise::rsqrt(acc0 / float(D) + p.src_eps);
    const float wm = precise::rsqrt(acc1 / float(D) + p.src_eps);
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) {
            pair_tg[c]     = rn_util::f2bf(dv_reg[j] * wd);
            pair_tg[D + c] = rn_util::f2bf(msg_mlp[c] * wm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < 8u; ++q) {
        const uint g = sg * 8u + q;
        const float val = rn_tg_ctrl_down_m1(p.ctrl_down_quant, cd_data, cd_scales, 64u, g, pair_tg, K, lane);
        if (lane == 0u) h_tg[g] = rn_util::f2bf(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* y_tg = (threadgroup float*)pair_tg;
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        if (c < D) y_tg[c] = dv_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    rn_gf_norm_route_32core_m1(nullptr, msg_mlp, cg_data, cg_scales, cf_data, cf_scales,
                               mlp_norm_w, router_w, router_bias, out_mlp_in,
                               out_expert_ids, out_expert_wts, out_union_table, out_indirect_grid,
                               logits, ctr, p, y_tg, h_tg, part_72, red_72, sg_cnt, &last_flag,
                               /*use_tg_dest=*/true, tgid, ngrid, tid, lane, sg, nsg);
}

// Fused `RMSNorm(y_ws, ss_ws[0..71]) + 32-core Router + topk8 + UnionTable` for R = 1..16 looped `wo_route`!
kernel void ink_norm_route_from_y_m1(
    device const float*            y_ws              [[buffer(0)]],
    device const float*            ss_ws             [[buffer(1)]],
    device const ushort*           mlp_norm_w        [[buffer(2)]],
    device const ushort*           router_w          [[buffer(3)]],
    device const float*            router_bias       [[buffer(4)]],
    device ushort*                 out_mlp_in        [[buffer(5)]],
    device int*                    out_expert_ids    [[buffer(6)]],
    device float*                  out_expert_wts    [[buffer(7)]],
    device uchar*                  out_union_table   [[buffer(8)]],
    device uint*                   out_indirect_grid [[buffer(9)]],
    coherent(device) device float* logits            [[buffer(10)]],
    device atomic_uint*            ctr               [[buffer(11)]],
    constant rn_util::RouterNormParams& p            [[buffer(12)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort x_tg[2304];
    threadgroup float  inv_s[16];
    threadgroup uint   last_flag;
    threadgroup uint   sg_cnt[8];

    const uint R   = min(p.T, 16u);
    const uint D   = p.D;
    const uint ntx = (D + 31u) / 32u;
    const uint k8  = D / 8u;
    const uint rows_per_tg = (p.E + ngrid - 1u) / ngrid;
    const bool w_a16       = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const uint e           = tgid * rows_per_tg + sg;
    device const ushort* wr_s = (e < p.E) ? (router_w + ulong(e) * D) : router_w;
    device const ushort4* nw4 = (device const ushort4*)mlp_norm_w;
    threadgroup ushort4*  xt4 = (threadgroup ushort4*)x_tg;
    const bool write_gm       = (tgid == 0u);

    if (R == 1u) {
        if (sg == 0u) {
            float t = 0.0f;
            for (uint q = lane; q < ntx; q += 32u) t += ss_ws[q];
            t = simd_sum(t);
            if (lane == 0u) inv_s[0] = precise::rsqrt(t / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_s[0];
        device const float4* yr4 = (device const float4*)y_ws;
        device ushort4*      xm4 = (device ushort4*)out_mlp_in;
        for (uint c4 = tid; c4 < (D >> 2u); c4 += nsg * 32u) {
            const float4  y4 = yr4[c4];
            const ushort4 w4 = nw4[c4];
            const ushort4 bv = ushort4(rn_util::f2bf(y4.x * inv * rn_util::bf2f(w4.x)),
                                       rn_util::f2bf(y4.y * inv * rn_util::bf2f(w4.y)),
                                       rn_util::f2bf(y4.z * inv * rn_util::bf2f(w4.z)),
                                       rn_util::f2bf(y4.w * inv * rn_util::bf2f(w4.w)));
            xt4[c4] = bv;
            if (write_gm) xm4[c4] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < rows_per_tg && e < p.E) {
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            float acc = 0.0f;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint c = i + 32u * u;
                    acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                            rn_util::load_uint4_tg(x_tg, c));
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                        rn_util::load_uint4_tg(x_tg, i));
            }
            const float lv = simd_sum(acc);
            if (lane == 0u) logits[e] = lv;
        }
        if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;
        if (sg == 0u) {
            float l4[4];
            for (uint j = 0u; j < 4u; ++j) {
                const uint ee = lane + 32u * j;
                l4[j] = (ee < p.E) ? logits[ee] : 0.0f;
            }
            rn_util::route_topk8_sg(l4, router_bias, out_expert_ids, out_expert_wts,
                                    p.E, p.K_top, p.route_scale, lane);
        }
        if ((p.flags & 64u) == 0u) {
            rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                           1u, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                           tid, lane, sg, nsg, sg_cnt);
        }
        return;
    }

    if ((p.flags & 8192u) == 0u && (D & 7u) == 0u) {
        // v0.8.0 Goldmine 2: ZERO-barrier-loop, 1x `router_w` read across `rc <= 8` rows (EXACT 0-bit-diff vs R=1!)
        for (uint r = sg; r < R; r += nsg) {
            float t = 0.0f;
            for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ulong(r) * ntx + q];
            t = simd_sum(t);
            if (lane == 0u) inv_s[r] = precise::rsqrt(t / float(D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint d4 = D >> 2u;
            const uint tot_thr = ngrid * nsg * 32u;
            const uint gtid = tgid * (nsg * 32u) + tid;
            if (gtid < d4) {
                for (uint r = 0u; r < R; ++r) {
                    const float inv = inv_s[r];
                    device const float4* yr4 = (device const float4*)(y_ws + ulong(r) * D);
                    device ushort4*      xm4 = (device ushort4*)(out_mlp_in + ulong(r) * D);
                    for (uint c4 = gtid; c4 < d4; c4 += tot_thr) {
                        const float4  y4 = yr4[c4];
                        const ushort4 w4 = nw4[c4];
                        xm4[c4] = ushort4(rn_util::f2bf((y4.x * inv) * rn_util::bf2f(w4.x)),
                                          rn_util::f2bf((y4.y * inv) * rn_util::bf2f(w4.y)),
                                          rn_util::f2bf((y4.z * inv) * rn_util::bf2f(w4.z)),
                                          rn_util::f2bf((y4.w * inv) * rn_util::bf2f(w4.w)));
                    }
                }
            }
        }

        if (sg < rows_per_tg && e < p.E) {
            if (R <= 4u) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint c = lane; c < k8; c += 32u) {
                    const uint4 wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                    const float4 w0 = float4(rn_util::lo_f(wv.x), rn_util::hi_f(wv.x), rn_util::lo_f(wv.y), rn_util::hi_f(wv.y));
                    const float4 w1 = float4(rn_util::lo_f(wv.z), rn_util::hi_f(wv.z), rn_util::lo_f(wv.w), rn_util::hi_f(wv.w));
                    const float4 nfa = rn_util::ld_bf4(mlp_norm_w + c * 8u + 0u);
                    const float4 nfb = rn_util::ld_bf4(mlp_norm_w + c * 8u + 4u);
                    #pragma unroll
                    for (uint lr = 0u; lr < 4u; ++lr) {
                        if (lr < R) {
                            const float inv = inv_s[lr];
                            device const float4* yp = (device const float4*)(y_ws + ulong(lr) * D) + 2u * c;
                            const float4 x0 = rn_util::rA4((yp[0] * inv) * nfa);
                            const float4 x1 = rn_util::rA4((yp[1] * inv) * nfb);
                            acc[lr] += rn_util::dot8_f4(w0, w1, x0, x1);
                        }
                    }
                }
                for (uint lr = 0u; lr < R; ++lr) {
                    const float lv = simd_sum(acc[lr]);
                    if (lane == 0u) logits[ulong(lr) * p.E + e] = lv;
                }
            } else {
                for (uint r0 = 0u; r0 < R; r0 += 8u) {
                    const uint rc = min(8u, R - r0);
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    float inv_r[8];
                    #pragma unroll
                    for (uint lr = 0u; lr < 8u; ++lr) inv_r[lr] = (lr < rc) ? inv_s[r0 + lr] : 0.0f;
                    for (uint c = lane; c < k8; c += 32u) {
                        const uint4 wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                        const float4 w0 = float4(rn_util::lo_f(wv.x), rn_util::hi_f(wv.x), rn_util::lo_f(wv.y), rn_util::hi_f(wv.y));
                        const float4 w1 = float4(rn_util::lo_f(wv.z), rn_util::hi_f(wv.z), rn_util::lo_f(wv.w), rn_util::hi_f(wv.w));
                        const float4 nfa = rn_util::ld_bf4(mlp_norm_w + c * 8u + 0u);
                        const float4 nfb = rn_util::ld_bf4(mlp_norm_w + c * 8u + 4u);
                        #pragma unroll
                        for (uint lr = 0u; lr < 8u; ++lr) {
                            if (lr < rc) {
                                const float inv = inv_r[lr];
                                device const float4* yp = (device const float4*)(y_ws + ulong(r0 + lr) * D) + 2u * c;
                                const float4 x0 = rn_util::rA4((yp[0] * inv) * nfa);
                                const float4 x1 = rn_util::rA4((yp[1] * inv) * nfb);
                                acc[lr] += rn_util::dot8_f4(w0, w1, x0, x1);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint lr = 0u; lr < 8u; ++lr) {
                        if (lr < rc) {
                            const float lv = simd_sum(acc[lr]);
                            if (lane == 0u) logits[ulong(r0 + lr) * p.E + e] = lv;
                        }
                    }
                }
            }
        }
    } else {
        for (uint r = 0u; r < R; ++r) {
            if (sg == 0u) {
                float t = 0.0f;
                for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ulong(r) * ntx + q];
                t = simd_sum(t);
                if (lane == 0u) inv_s[0] = precise::rsqrt(t / float(D) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv = inv_s[0];
            device const float4* yr4 = (device const float4*)(y_ws + ulong(r) * D);
            device ushort4*      xm4 = (device ushort4*)(out_mlp_in + ulong(r) * D);
            for (uint c4 = tid; c4 < (D >> 2u); c4 += nsg * 32u) {
                const float4  y4 = yr4[c4];
                const ushort4 w4 = nw4[c4];
                const ushort4 bv = ushort4(rn_util::f2bf(y4.x * inv * rn_util::bf2f(w4.x)),
                                           rn_util::f2bf(y4.y * inv * rn_util::bf2f(w4.y)),
                                           rn_util::f2bf(y4.z * inv * rn_util::bf2f(w4.z)),
                                           rn_util::f2bf(y4.w * inv * rn_util::bf2f(w4.w)));
                xt4[c4] = bv;
                if (write_gm) xm4[c4] = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < rows_per_tg && e < p.E) {
                constexpr uint U = 4u, BLOCK = 32u * U;
                const uint nblk = k8 / BLOCK;
                float acc = 0.0f;
                uint i = lane;
                for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        const uint c = i + 32u * u;
                        acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                                rn_util::load_uint4_tg(x_tg, c));
                    }
                }
                for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                    acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                            rn_util::load_uint4_tg(x_tg, i));
                }
                const float lv = simd_sum(acc);
                if (lane == 0u) logits[ulong(r) * p.E + e] = lv;
            }
            if (r + 1u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;

    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// v0.12.0 K-tiled TG-SRAM multi-row (R=2..16) norm+route from (y_ws, ss_ws) (0-bit R=1 parity!).
// Grid: (ceil(E/8)=16, 1, 1), 256 threads/TG (8 experts/TG, 12 KiB K-tiled x_tg[8][768]: computes f2bf ONCE
// per TG instead of per warp, writes out_mlp_in cooperatively, single-pass 8-warp topk!).
kernel void ink_norm_route_from_y_mr(
    device const float*            y_ws              [[buffer(0)]],
    device const float*            ss_ws             [[buffer(1)]],
    device const ushort*           mlp_norm_w        [[buffer(2)]],
    device const ushort*           router_w          [[buffer(3)]],
    device const float*            router_bias       [[buffer(4)]],
    device ushort*                 out_mlp_in        [[buffer(5)]],
    device int*                    out_expert_ids    [[buffer(6)]],
    device float*                  out_expert_wts    [[buffer(7)]],
    device uchar*                  out_union_table   [[buffer(8)]],
    device uint*                   out_indirect_grid [[buffer(9)]],
    coherent(device) device float* logits            [[buffer(10)]],
    device atomic_uint*            ctr               [[buffer(11)]],
    constant rn_util::RouterNormParams& p            [[buffer(12)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup ushort x_tg[8 * 768];
    threadgroup float inv_s[16];
    threadgroup uint  last_flag;
    threadgroup uint  sg_cnt[8];

    const uint R   = min(p.T, 16u);
    const uint D   = p.D;
    const uint ntx = (D + 31u) / 32u;
    const uint k8  = D / 8u;
    const uint e   = tgid * nsg + sg;
    const bool e_valid = (e < p.E);
    const bool w_a16   = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    device const ushort* wr_s = e_valid ? (router_w + ulong(e) * D) : router_w;

    for (uint r = sg; r < R; r += nsg) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ulong(r) * ntx + q];
        t = simd_sum(t);
        if (lane == 0u) inv_s[r] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (R <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
            const uint blk_k8 = min(96u, k8 - c0_8);
            const uint blk_d4 = blk_k8 * 2u; // <= 192 <= 256
            if (tid < blk_d4) {
                const uint c4 = c0_8 * 2u + tid;
                const float4 nf = rn_util::ld_bf4(mlp_norm_w + c4 * 4u);
                for (uint lr = 0u; lr < R; ++lr) {
                    const float  inv = inv_s[lr];
                    const float4 y4  = ((device const float4*)(y_ws + ulong(lr) * D))[c4];
                    const ushort4 bf4 = ushort4(rn_util::f2bf((y4.x * inv) * nf.x),
                                                rn_util::f2bf((y4.y * inv) * nf.y),
                                                rn_util::f2bf((y4.z * inv) * nf.z),
                                                rn_util::f2bf((y4.w * inv) * nf.w));
                    ((threadgroup ushort4*)x_tg)[lr * 192u + tid] = bf4;
                    if (tgid == (lr % ngrid)) ((device ushort4*)(out_mlp_in + ulong(lr) * D))[c4] = bf4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e_valid) {
                for (uint u = lane; u < blk_k8; u += 32u) {
                    const uint c = c0_8 + u;
                    const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                    #pragma unroll
                    for (uint lr = 0u; lr < 4u; ++lr) {
                        if (lr < R) {
                            const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                            acc[lr] += rn_util::dot8_f4(w0, w1,
                                                        float4(as_type<bfloat4>(xv.xy)),
                                                        float4(as_type<bfloat4>(xv.zw)));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (e_valid) {
            #pragma unroll
            for (uint lr = 0u; lr < 4u; ++lr) {
                if (lr < R) {
                    const float lv = simd_sum(acc[lr]);
                    if (lane == 0u) logits[ulong(lr) * p.E + e] = lv;
                }
            }
        }
    } else {
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint rc = min(8u, R - r0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
                const uint blk_k8 = min(96u, k8 - c0_8);
                const uint blk_d4 = blk_k8 * 2u; // <= 192 <= 256
                if (tid < blk_d4) {
                    const uint c4 = c0_8 * 2u + tid;
                    const float4 nf = rn_util::ld_bf4(mlp_norm_w + c4 * 4u);
                    for (uint lr = 0u; lr < rc; ++lr) {
                        const float  inv = inv_s[r0 + lr];
                        const float4 y4  = ((device const float4*)(y_ws + ulong(r0 + lr) * D))[c4];
                        const ushort4 bf4 = ushort4(rn_util::f2bf((y4.x * inv) * nf.x),
                                                    rn_util::f2bf((y4.y * inv) * nf.y),
                                                    rn_util::f2bf((y4.z * inv) * nf.z),
                                                    rn_util::f2bf((y4.w * inv) * nf.w));
                        ((threadgroup ushort4*)x_tg)[lr * 192u + tid] = bf4;
                        if (tgid == (lr % ngrid)) ((device ushort4*)(out_mlp_in + ulong(r0 + lr) * D))[c4] = bf4;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (e_valid) {
                    for (uint u = lane; u < blk_k8; u += 32u) {
                        const uint c = c0_8 + u;
                        const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                        const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                        const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                        #pragma unroll
                        for (uint lr = 0u; lr < 8u; ++lr) {
                            if (lr < rc) {
                                const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                                acc[lr] += rn_util::dot8_f4(w0, w1,
                                                            float4(as_type<bfloat4>(xv.xy)),
                                                            float4(as_type<bfloat4>(xv.zw)));
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (e_valid) {
                #pragma unroll
                for (uint lr = 0u; lr < 8u; ++lr) {
                    if (lr < rc) {
                        const float lv = simd_sum(acc[lr]);
                        if (lane == 0u) logits[ulong(r0 + lr) * p.E + e] = lv;
                    }
                }
            }
        }
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;

    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// Multi-row parallel `mlp_AttnRes + mlp_norm` for R = 2..16 (0-bit twin of `ink_mlp_norm_route_m1` & `ink_mix_route_part`!).
// Grid: (R, 1, 1), 256 threads/TG
kernel void ink_mlp_attnres_norm_par(
    device const ushort* blocks        [[buffer(0)]],
    device const ushort* partial       [[buffer(1)]],
    device const ushort* out_attn_conv [[buffer(2)]],
    device const float*  mlp_query     [[buffer(3)]],
    device const ushort* mlp_norm_w    [[buffer(4)]],
    device ushort*       out_mlp_in    [[buffer(5)]],
    constant rn_util::RouterNormParams& p [[buffer(6)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    if (r >= p.T) return;
    threadgroup float part[12 * 8];
    threadgroup float red[8];
    mlp_attnres_norm_256(blocks, partial, out_attn_conv, mlp_query, mlp_norm_w,
                         out_mlp_in, nullptr, part, red, p, r, p.T, true, false,
                         tid, lane, sg, nsg);
}

// ============================================================================
// 1b. Parallel Router (R = 1..16): 128 threads/TG (4 SGs -> 32 TGs across 32 GPU cores!),
//     U=4 unrolled for R==1, single-pass MB=8 weight reuse for R=2..8, + rt_last top-8 & Union!
// Grid: (ceil(E / 4) = 32, 1, 1), 128 threads/TG
// ============================================================================
kernel void ink_route_par(
    device const ushort*  x                 [[buffer(0)]],
    device const ushort*  router_w          [[buffer(1)]],
    device const float*   router_bias       [[buffer(2)]],
    device int*           out_expert_ids    [[buffer(3)]],
    device float*         out_expert_wts    [[buffer(4)]],
    device uchar*         out_union_table   [[buffer(5)]],
    device uint*          out_indirect_grid [[buffer(6)]],
    coherent(device) device float* logits   [[buffer(7)]], // [R, E]
    device atomic_uint*   ctr               [[buffer(8)]],
    constant rn_util::RouterNormParams& p   [[buffer(9)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup ushort x_tg[2304];
    threadgroup uint last_flag;
    threadgroup uint sg_cnt[8];
    const uint R  = min(p.T, 16u);
    const uint D  = p.D;
    const uint k8 = D / 8u;
    const uint e  = tgid * nsg + sg;
    const bool x_a16 = ((ulong(x) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const bool w_a16 = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    if (R == 1u && (D & 7u) == 0u) {
        for (uint i = tid; i < k8; i += 128u) {
            *(threadgroup uint4*)(x_tg + i * 8u) = rn_util::bf_load8(x + i * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (e < p.E) {
        device const ushort* wr_s = router_w + ulong(e) * D;
        if (R == 1u && (D & 7u) == 0u) {
            constexpr uint U = 4u, BLOCK = 32u * U;
            const uint nblk = k8 / BLOCK;
            float acc = 0.0f;
            uint i = lane;
            for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint c = i + 32u * u;
                    acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + c * 8u, w_a16),
                                            rn_util::load_uint4_tg(x_tg, c));
                }
            }
            for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
                acc += rn_util::dot8_u4(rn_util::bf_load8(wr_s + i * 8u, w_a16),
                                        rn_util::load_uint4_tg(x_tg, i));
            }
            const float lv = simd_sum(acc);
            if (lane == 0u) logits[e] = lv;
        } else {
            for (uint r0 = 0u; r0 < R; r0 += 8u) {
                const uint nr = min(8u, R - r0);
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint i = lane; i < k8; i += 32u) {
                    const uint4 wv = rn_util::bf_load8(wr_s + i * 8u, w_a16);
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0u; j < 8u; ++j) {
                        if (j < nr) acc[j] += rn_util::dot8_u4(wv, rn_util::bf_load8(x + ulong(r0 + j) * D + i * 8u, x_a16));
                    }
                }
                for (uint j = 0u; j < nr; ++j) {
                    device const ushort* xr_s = x + ulong(r0 + j) * D;
                    for (uint i = k8 * 8u + lane; i < D; i += 32u) {
                        acc[j] = fma(rn_util::bf2f(wr_s[i]), rn_util::bf2f(xr_s[i]), acc[j]);
                    }
                    const float lv = simd_sum(acc[j]);
                    if (lane == 0u) logits[ulong(r0 + j) * p.E + e] = lv;
                }
            }
        }
    }
    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;

    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// ============================================================================
// 2. Standalone Wo + AttnSconv (when looped_pass or R > 4)
// Grid: (D, 1, 1) or (n_wo_tgs, 1, 1), 256 threads/TG
// ============================================================================
kernel void ink_wo_sconv(
    device const ushort* attn_out       [[buffer(0)]],
    device const ushort* gate           [[buffer(1)]],
    device const uchar*  wo_data        [[buffer(2)]],
    device const uchar*  wo_scales      [[buffer(3)]],
    device const float*  wo_amax        [[buffer(4)]],
    device const ushort* attn_sconv_w   [[buffer(5)]],
    device ushort*       attn_conv_ring [[buffer(6)]],
    device ushort*       out_proj       [[buffer(7)]],
    device ushort*       out_attn_conv  [[buffer(8)]],
    constant rn_util::RouterNormParams& p [[buffer(9)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]]) {
    // Supports R <= 16 fused sconv, or arbitrary T with (flags & 128u) proj-only!
    const uint R = p.T;
    const bool proj_only = (p.flags & 128u) != 0u;
    if (!proj_only && R > 16u) return;
    const uint D = p.D;
    const uint K_wo = 3072u;
    const bool fuse_gate = (p.flags & 1u) != 0u;
    const float wo_gs = (p.wo_quant == 1u || p.wo_quant == 6u)
                        ? rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom) : 1.0f;

    const uint nsg = 8u;
    for (uint c = tgid * nsg + sg; c < D; c += ngrid * nsg) {
        float wo_hist[16];
        float vals4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint r = 0u; r < R; ++r) {
            const uint rb = r & ~3u;
            if ((r & 3u) == 0u) {
                const float r_gs = ((p.flags & 1024u) != 0u && (p.wo_quant == 1u || p.wo_quant == 6u))
                    ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom)
                    : wo_gs;
                rn_util::sg_wo_rows(p.wo_quant, wo_data, wo_scales, r_gs, D, c,
                                    attn_out + ulong(rb) * K_wo, gate + ulong(rb) * K_wo, fuse_gate,
                                    K_wo, min(4u, R - rb), K_wo, lane, vals4);
            }
            const float tot = vals4[r & 3u];
            const ushort wo_bf = rn_util::f2bf(tot);
            if (!proj_only) {
                wo_hist[r] = rn_util::bf2f(wo_bf);
            }
            if (lane == 0u && (proj_only || (p.flags & 32u) != 0u)) {
                out_proj[ulong(r) * D + c] = wo_bf;
            }
        }
        if (!proj_only && lane == 0u) {
            const bool has_tree_conv = (p.flags & 2048u) != 0u;
            for (uint r = 0u; r < R; ++r) {
                const long pp = long(p.pos0 + r);
                int tcur = int(r);
                float cacc = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    float xv = 0.0f;
                    if (has_tree_conv) {
                        if (tcur >= 0) {
                            xv = wo_hist[uint(tcur)];
                        } else {
                            const int q = int(p.pos0) + tcur;
                            if (q >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                        }
                        tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                    } else {
                        const long q = pp - long(l);
                        if (q >= 0) {
                            xv = (uint(q) >= p.pos0) ? wo_hist[uint(q) - p.pos0]
                                                     : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                        }
                    }
                    cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                }
                out_attn_conv[ulong(r) * D + c] = rn_util::f2bf((cacc + wo_hist[r]) * p.cscale);
            }
        }
        if (!proj_only && lane == 0u && (p.flags & 16u) != 0u) {
            for (uint r = 0u; r < R; ++r) {
                const uint row = (p.pos0 + r) % p.Rr;
                attn_conv_ring[ulong(row) * D + c] = rn_util::f2bf(wo_hist[r]);
            }
        }
    }
    (void)tid;
}

// ============================================================================
// 3. MixRoute Part: attn_sconv + block-boundary AttnRes -> mlp_in (or dest_f32)
// Grid: (T, 1, 1), 256 threads/TG
// ============================================================================
kernel void ink_mix_route_part(
    device const ushort* attn_proj      [[buffer(0)]],
    device const ushort* attn_sconv_w   [[buffer(1)]],
    device ushort*       attn_conv_ring [[buffer(2)]],
    device const ushort* blocks         [[buffer(3)]],
    device const ushort* partial        [[buffer(4)]],
    device const float*  mlp_query      [[buffer(5)]],
    device const ushort* mlp_norm_w     [[buffer(6)]],
    device ushort*       out_attn_conv  [[buffer(7)]],
    device ushort*       out_mlp_in     [[buffer(8)]],
    device float*        out_dest_f32   [[buffer(9)]],
    device const float*  msg_mlp        [[buffer(10)]],
    device ushort*       out_pair       [[buffer(11)]],
    constant rn_util::RouterNormParams& p [[buffer(12)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    if (t >= p.T) return;
    constexpr int NE = 9;
    const uint D = p.D, T = p.T;
    const long pp = long(p.pos0 + t);
    const bool is_first = (p.flags & 2u) != 0u;
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    threadgroup float part[12 * 32];
    threadgroup float red[32];

    float xs[6][NE];
    for (int j = 0; j < NE; ++j) {
        const uint c = tid + uint(j) * 256u;
        const bool on = c < D;
        float conv_v = 0.0f;
        if (on) {
            const bool has_tree_conv = (p.flags & 2048u) != 0u;
            int tcur = int(t);
            float acc = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                float xv = 0.0f;
                if (has_tree_conv) {
                    if (tcur >= 0) {
                        xv = rn_util::bf2f(attn_proj[ulong(uint(tcur)) * D + c]);
                    } else {
                        const int q = int(p.pos0) + tcur;
                        if (q >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                    }
                    tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                } else {
                    const long q = pp - long(l);
                    if (q >= 0) {
                        xv = (uint(q) >= p.pos0) ? rn_util::bf2f(attn_proj[ulong(uint(q) - p.pos0) * D + c])
                                                 : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                    }
                }
                acc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, acc);
            }
            conv_v = rn_util::rA((acc + rn_util::bf2f(attn_proj[ulong(t) * D + c])) * p.cscale);
            out_attn_conv[ulong(t) * D + c] = rn_util::f2bf(conv_v);
            if ((p.flags & 16u) != 0u && (t + p.Rr >= T)) {
                attn_conv_ring[ulong(uint(pp) % p.Rr) * D + c] = attn_proj[ulong(t) * D + c];
            }
        }
        for (uint n = 0u; n < p.N_blocks; ++n) {
            xs[n][j] = on ? rn_util::bf2f(blocks[(ulong(n) * T + t) * D + c]) : 0.0f;
        }
        const ulong idx = ulong(t) * D + c;
        if (is_first) {
            xs[p.N_blocks][j]      = on ? rn_util::bf2f(partial[idx]) : 0.0f;
            xs[p.N_blocks + 1u][j] = conv_v;
        } else {
            xs[p.N_blocks][j] = on ? (rn_util::bf2f(partial[idx]) + conv_v) : 0.0f;
        }
    }

    float rvals[12];
    for (int i = 0; i < 12; ++i) rvals[i] = 0.0f;
    for (uint n = 0u; n < NS; ++n) {
        float ss = 0.0f, dt = 0.0f;
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            ss = fma(xs[n][j], xs[n][j], ss);
            dt = fma((c < D) ? mlp_query[c] : 0.0f, xs[n][j], dt);
        }
        rvals[n]      = ss;
        rvals[NS + n] = dt;
    }
    for (uint i = 0u; i < 2u * NS; ++i) {
        const float s = simd_sum(rvals[i]);
        if (lane == 0u) part[i * 32u + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint s = 0u; s < nsg; ++s) {
                sq += part[lane * 32u + s];
                dt += part[(NS + lane) * 32u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mix[NE];
    float ss_mix = 0.0f;
    for (int j = 0; j < NE; ++j) {
        float a = 0.0f;
        for (uint n = 0u; n < NS; ++n) a = fma(red[n], xs[n][j], a);
        mix[j] = a;
        ss_mix = fma(a, a, ss_mix);
    }

    if ((p.flags & 4u) != 0u) {
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) out_dest_f32[ulong(t) * D + c] = mix[j];
        }
        // Optional fused `pair` write (flags bit 8 = 256u): eliminates `pso_loop_blend_pair_` launch & dest_f32 re-read!
        if ((p.flags & 256u) != 0u) {
            device const float* mr = msg_mlp + ulong(t) * D;
            float mv_reg[NE];
            float ss_msg = 0.0f;
            float ss_d   = 0.0f;
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                const float mv = (c < D) ? mr[c] : 0.0f;
                mv_reg[j] = mv;
                if (c < D) {
                    ss_d   = fma(mix[j], mix[j], ss_d);
                    ss_msg = fma(mv, mv, ss_msg);
                }
            }
            const float s0 = simd_sum(ss_d), s1 = simd_sum(ss_msg);
            if (lane == 0u) { part[sg] = s0; part[32u + sg] = s1; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_d = 0.0f, tot_m = 0.0f;
            for (uint s = 0u; s < nsg; ++s) { tot_d += part[s]; tot_m += part[32u + s]; }
            const float wd = precise::rsqrt(tot_d / float(D) + p.src_eps);
            const float wm = precise::rsqrt(tot_m / float(D) + p.src_eps);
            device ushort* pr = out_pair + ulong(t) * (2u * D);
            for (int j = 0; j < NE; ++j) {
                const uint c = tid + uint(j) * 256u;
                if (c < D) {
                    pr[c]     = rn_util::f2bf(mix[j] * wd);
                    pr[D + c] = rn_util::f2bf(mv_reg[j] * wm);
                }
            }
        }
    } else {
        const float s_mix = simd_sum(ss_mix);
        if (lane == 0u) part[sg] = s_mix;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_mix = 0.0f;
        for (uint s = 0u; s < nsg; ++s) tot_mix += part[s];
        const float inv_norm = precise::rsqrt(tot_mix / float(D) + p.eps);
        for (int j = 0; j < NE; ++j) {
            const uint c = tid + uint(j) * 256u;
            if (c < D) {
                out_mlp_in[ulong(t) * D + c] = rn_util::f2bf(mix[j] * inv_norm * rn_util::bf2f(mlp_norm_w[c]));
            }
        }
    }
}

// ============================================================================
// 4. Standalone FP32 Sigmoid Router (`ink_route_f32`) + Union Builder
// Grid: (T, 1, 1), 256 threads/TG (8 simdgroups -> 16 experts/sg = 128)
// ============================================================================
kernel void ink_route_f32(
    device const ushort* x                 [[buffer(0)]],
    device const ushort* router_w          [[buffer(1)]],
    device const float*  router_bias       [[buffer(2)]],
    device int*          out_expert_ids    [[buffer(3)]],
    device float*        out_expert_wts    [[buffer(4)]],
    device uchar*        out_union_table   [[buffer(5)]],
    device uint*         out_indirect_grid [[buffer(6)]],
    constant rn_util::RouterNormParams& p  [[buffer(7)]],
    uint t    [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (t >= p.T) return;
    threadgroup float logits_tg[128];
    const uint k8 = p.D / 8u;
    device const uint4* xr = (device const uint4*)(x + ulong(t) * p.D);
    for (uint e0 = 0u; e0 < 16u; e0 += 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const uint4* wr0 = (device const uint4*)router_w + ulong(sg * 16u + e0) * k8;
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 xv = xr[i];
            for (uint j = 0u; j < 4u; ++j) {
                if (sg * 16u + e0 + j < p.E) acc[j] += rn_util::dot8_u4(wr0[ulong(j) * k8 + i], xv);
            }
        }
        for (uint j = 0u; j < 4u; ++j) {
            const uint e = sg * 16u + e0 + j;
            if (e < p.E) {
                device const ushort* wr_s = router_w + ulong(e) * p.D;
                device const ushort* xr_s = x + ulong(t) * p.D;
                for (uint i = k8 * 8u + lane; i < p.D; i += 32u) {
                    acc[j] = fma(rn_util::bf2f(wr_s[i]), rn_util::bf2f(xr_s[i]), acc[j]);
                }
            }
            const float lv = simd_sum(acc[j]);
            if (lane == 0u && e < p.E) logits_tg[e] = lv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint e = lane + 32u * j;
            l4[j] = (e < p.E) ? logits_tg[e] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(t) * p.K_top,
                                out_expert_wts + ulong(t) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    // Single-row union helper when T==1 and union requested (flags bit 6 == 0)
    if (p.T == 1u && (p.flags & 64u) == 0u) {
        threadgroup uint sg_cnt[8];
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       1u, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, 8u, sg_cnt);
    }
}

// Standalone union table builder from [R, 8] expert_ids (requires 1 TG with tg_size >= E=128 threads, e.g. 128 or 256)
kernel void ink_route_union_from_ids(
    device const int* expert_ids        [[buffer(0)]],
    device uchar*     out_union_table   [[buffer(1)]],
    device uint*      out_indirect_grid [[buffer(2)]],
    constant rn_util::RouterNormParams& p [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup uint sg_cnt[8];
    rn_util::build_union_table_par(expert_ids, out_union_table, out_indirect_grid,
                                   p.T, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                   tid, lane, sg, nsg, sg_cnt);
}

// Range-guarded BF16 (with optional fused sigmoid(gate)) -> FP16 (`half`) + BF16 cast for NAX `wo`!
// Grid: (M, 1, 1), 256 threads/TG.
kernel void ink_wo_cast_half_guarded(
    device const ushort* attn_out [[buffer(0)]],
    device const ushort* gate     [[buffer(1)]],
    device half*         out_half [[buffer(2)]],
    device ushort*       out_bf16 [[buffer(3)]],
    device float*        row_sc   [[buffer(4)]],
    constant rn_util::RouterNormParams& p [[buffer(5)]],
    uint m    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint M = p.T, K_wo = 3072u;
    if (m >= M) return;
    const bool fuse_gate = (p.flags & 1u) != 0u;
    device const ushort* xr = attn_out + ulong(m) * K_wo;
    device const ushort* gr = gate + ulong(m) * K_wo;
    device half*   hr       = out_half + ulong(m) * K_wo;
    device ushort* br       = out_bf16 + ulong(m) * K_wo;

    threadgroup float smax[8];
    float4 vals[3];
    float amax = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c = (tid + j * 256u) * 4u;
        float4 v = rn_util::ld_bf4(xr + c);
        if (fuse_gate) {
            const float4 g = rn_util::ld_bf4(gr + c);
            v = rn_util::rA4(float4(v.x * rn_util::sigmoid_p(g.x),
                                    v.y * rn_util::sigmoid_p(g.y),
                                    v.z * rn_util::sigmoid_p(g.z),
                                    v.w * rn_util::sigmoid_p(g.w)));
        }
        vals[j] = v;
        const float4 av = fabs(v);
        amax = max(amax, max(max(av.x, av.y), max(av.z, av.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) smax[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float gm = simd_max((lane < 8u) ? smax[lane] : 0.0f);
        if (lane == 0u) {
            float sc = 1.0f, inv = 1.0f;
            if (gm > 1.0e-30f) {
                const float p2 = as_type<float>(as_type<uint>(gm) & 0x7F800000u);
                sc  = p2 * (1.0f / 8192.0f);
                inv = precise::divide(8192.0f, p2);
            }
            smax[0] = sc;
            smax[1] = inv;
            row_sc[m] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 inv_sc = float4(smax[1]);
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c = (tid + j * 256u) * 4u;
        if (fuse_gate) rn_util::st_bf4(br + c, vals[j]);
        *(device half4*)(hr + c) = half4(clamp(vals[j] * inv_sc, float4(-65504.0f), float4(65504.0f)));
    }
}

inline half rn_nv_e4m3_h(uint b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<half>(ushort(0x7E00u));
    return as_type<half>(ushort(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8)));
}

inline half2 rn_nv_e2m1_h2(uint t) {
    return as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
}

template <int BM>
inline void wo_nax_half_impl(
    device bfloat*       x_bf16,
    device half*         x_half,
    device const float*  x_row_sc,
    device uchar*        wo_data,
    device const uchar*  wo_scales,
    device const float*  wo_amax,
    device bfloat*       out_proj,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*  w_raw_tile,
    uint2 tg, uint tid, uint sg) {
    const int M = int(p.T), N = int(p.D), K = 3072;
    constexpr int BN = 64, BK = 32, LD = 40;
    const int n0 = int(tg.x) * BN;
    const int m0 = int(tg.y) * BM;
    if (n0 >= N || m0 >= M) return;

    const uint qkind = p.wo_quant;
    if (qkind == 4u) {
        device const float* w_rsc = (device const float*)wo_scales;
        array<int, 2> stA = {1, K};
        array<int, 2> stW = {1, K};
        tensor<device half,                  dextents<int, 2>, tensor_inline> tA(x_half, dextents<int, 2>(K, min(M, 65536)), stA);
        tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tW(wo_data, dextents<int, 2>(K, N), stW);
        if constexpr (BM == 64) {
            constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false,
                                                      matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;
            using ten_a_stat = decltype(tA.template slice<dynamic_extent, 64>(0, 0));
            using ten_w_stat = decltype(tW.template slice<dynamic_extent, 64>(0, 0));
            auto cT = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, float>();
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0.0f;
            }
            const int rows_m = min(64, M - m0);
            const int cols_n = min(64, N - n0);
            if (rows_m == 64 && cols_n == 64 && m0 + 64 <= 65536) {
                auto sA = tA.template slice<dynamic_extent, 64>(0, m0);
                auto sW = tW.template slice<dynamic_extent, 64>(0, n0);
                op.run(sA, sW, cT);
            } else {
                tensor<device half,                  dextents<int, 2>, tensor_inline> tAt(x_half + ulong(uint(m0)) * uint(K), dextents<int, 2>(K, rows_m), stA);
                tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tWt(wo_data + ulong(uint(n0)) * uint(K), dextents<int, 2>(K, cols_n), stW);
                op.run(tAt, tWt, cT);
            }
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const int gm = m0 + idx[1], gn = n0 + idx[0];
                    if (gm < M && gn < N) out_proj[ulong(gm) * uint(N) + ulong(gn)] = bfloat(cT[i] * w_rsc[gn] * x_row_sc[gm]);
                }
            }
        } else {
            const int sc = int(sg) * 16;
            if (n0 + sc < N) {
                constexpr auto desc = matmul2d_descriptor(16, 16, dynamic_length_v<int>, false, true, false,
                                                          matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<desc, execution_simdgroup> op;
                using ten_a_stat = decltype(tA.template slice<dynamic_extent, 16>(0, 0));
                using ten_w_stat = decltype(tW.template slice<dynamic_extent, 16>(0, 0));
                auto cT = op.template get_destination_cooperative_tensor<ten_a_stat, ten_w_stat, float>();
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) cT[i] = 0.0f;
                }
                const int rows_m = min(16, M - m0);
                const int cols_n = min(16, N - (n0 + sc));
                if (rows_m == 16 && cols_n == 16 && m0 + 16 <= 65536) {
                    auto sA = tA.template slice<dynamic_extent, 16>(0, m0);
                    auto sW = tW.template slice<dynamic_extent, 16>(0, n0 + sc);
                    op.run(sA, sW, cT);
                } else {
                    tensor<device half,                  dextents<int, 2>, tensor_inline> tAt(x_half + ulong(uint(m0)) * uint(K), dextents<int, 2>(K, rows_m), stA);
                    tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline> tWt(wo_data + ulong(uint(n0 + sc)) * uint(K), dextents<int, 2>(K, cols_n), stW);
                    op.run(tAt, tWt, cT);
                }
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto idx = cT.get_multidimensional_index(i);
                        const int gm = m0 + idx[1], gn = n0 + sc + idx[0];
                        if (gm < M && gn < N) out_proj[ulong(gm) * uint(N) + ulong(gn)] = bfloat(cT[i] * w_rsc[gn] * x_row_sc[gm]);
                    }
                }
            }
        }
        (void)tid;
        (void)w_raw_tile;
        return;
    }

    if (qkind == 1u || qkind == 6u) {
        threadgroup half* Bs_half = (threadgroup half*)w_raw_tile;
        tensor<device half, dextents<int, 2>, tensor_inline> tA(x_half, dextents<int, 2>(K, M));
        const uint k8 = uint(K) / 8u, k16 = uint(K) / 16u;
        const float gs = rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom);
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
                    if (n0 + int(lr) < N) {
                        const uint r = uint(n0) + lr;
                        const uint wv = ((device const uint*)wo_data)[ulong(r) * k8 + col / 8u];
                        const float r_gs = ((p.flags & 1024u) != 0u)
                            ? rn_util::nv_global_scale(wo_amax[r], p.wo_outer_denom)
                            : gs;
                        const float sc = rn_util::nv_e4m3_scale(uint(wo_scales[ulong(r) * k16 + col / 16u])) * r_gs;
                        const float2 p0 = rn_util::nv_e2m1_x2(wv);
                        const float2 p1 = rn_util::nv_e2m1_x2(wv >> 4);
                        const float2 p2 = rn_util::nv_e2m1_x2(wv >> 8);
                        const float2 p3 = rn_util::nv_e2m1_x2(wv >> 12);
                        *(threadgroup half4*)(dst + 0) = half4(p0.x * sc, p1.x * sc, p2.x * sc, p3.x * sc);
                        *(threadgroup half4*)(dst + 4) = half4(p0.y * sc, p1.y * sc, p2.y * sc, p3.y * sc);
                    } else {
                        *(threadgroup uint4*)dst = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sA = tA.slice(k0, m0);
                op.run(sA, sB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    const auto idx = cT.get_multidimensional_index(i);
                    const int gm = m0 + idx[1], gn = n0 + idx[0];
                    if (gm < M && gn < N) out_proj[ulong(gm) * uint(N) + ulong(gn)] = bfloat(cT[i] * x_row_sc[gm]);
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
                    if (n0 + int(lr) < N) {
                        const uint r = uint(n0) + lr;
                        const uint wv = ((device const uint*)wo_data)[ulong(r) * k8 + col / 8u];
                        const float r_gs = ((p.flags & 1024u) != 0u)
                            ? rn_util::nv_global_scale(wo_amax[r], p.wo_outer_denom)
                            : gs;
                        const float sc = rn_util::nv_e4m3_scale(uint(wo_scales[ulong(r) * k16 + col / 16u])) * r_gs;
                        const float2 p0 = rn_util::nv_e2m1_x2(wv);
                        const float2 p1 = rn_util::nv_e2m1_x2(wv >> 4);
                        const float2 p2 = rn_util::nv_e2m1_x2(wv >> 8);
                        const float2 p3 = rn_util::nv_e2m1_x2(wv >> 12);
                        *(threadgroup half4*)(dst + 0) = half4(p0.x * sc, p1.x * sc, p2.x * sc, p3.x * sc);
                        *(threadgroup half4*)(dst + 4) = half4(p0.y * sc, p1.y * sc, p2.y * sc, p3.y * sc);
                    } else {
                        *(threadgroup uint4*)dst = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (m0 < M && n0 + sc < N) {
                    auto sA = tA.slice(k0, m0);
                    op.run(sA, tB, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (m0 < M && n0 + sc < N) {
                #pragma unroll
                for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto idx = cT.get_multidimensional_index(i);
                        const int gm = m0 + idx[1], gn = n0 + sc + idx[0];
                        if (gm < M && gn < N) out_proj[ulong(gm) * uint(N) + ulong(gn)] = bfloat(cT[i] * x_row_sc[gm]);
                    }
                }
            }
        }
        return;
    }

    if (qkind == 0u) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(x_bf16, dextents<int, 2>(K, M));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tW((device bfloat*)wo_data, dextents<int, 2>(K, N));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(out_proj, dextents<int, 2>(N, M));
        if constexpr (BM == 64) {
            constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto sA = tA.slice(0, m0); auto sW = tW.slice(0, n0); auto sC = tC.slice(n0, m0);
            op.run(sA, sW, sC);
        } else {
            const int sc = int(sg) * 16;
            if (n0 + sc < N) {
                constexpr auto desc = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
                matmul2d<desc, execution_simdgroup> op;
                auto sA = tA.slice(0, m0); auto sW = tW.slice(0, n0 + sc); auto sC = tC.slice(n0 + sc, m0);
                op.run(sA, sW, sC);
            }
        }
        return;
    }

    // P12 (`qkind == 3u`) -> TG bfloat tile NAX
    threadgroup bfloat* w_tile = (threadgroup bfloat*)w_raw_tile;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(x_bf16, dextents<int, 2>(K, M));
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
    const uint n_valid = min(uint(BN), uint(N - n0));
    const uint lr0 = tid >> 2u, lr1 = lr0 + 32u, c8 = tid & 3u;
    rn_util::P12Row pr0, pr1;
    if (lr0 < n_valid) pr0 = rn_util::p12_row(wo_data, (device const uint*)wo_scales, uint(N), uint(n0) + lr0, k8);
    if (lr1 < n_valid) pr1 = rn_util::p12_row(wo_data, (device const uint*)wo_scales, uint(N), uint(n0) + lr1, k8);
    for (int k0 = 0; k0 < K; k0 += BK) {
        const uint cb = uint(k0 / 8) + c8;
        *(threadgroup uint4*)(w_tile + lr0 * uint(LD) + c8 * 8u) = (lr0 < n_valid) ? rn_util::p12_load(pr0, cb) : uint4(0u);
        *(threadgroup uint4*)(w_tile + lr1 * uint(LD) + c8 * 8u) = (lr1 < n_valid) ? rn_util::p12_load(pr1, cb) : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m0 + sr < M && n0 + sc < N) {
            auto sA = tA.slice(k0, m0 + sr);
            op.run(sA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + sr < M && n0 + sc < N) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + sr + idx[1], gn = n0 + sc + idx[0];
                if (gm < M && gn < N) out_proj[ulong(gm) * uint(N) + ulong(gn)] = bfloat(cT[i]);
            }
        }
    }
}

kernel void ink_wo_nax_half_bm64(
    device bfloat*       x_bf16    [[buffer(0)]],
    device half*         x_half    [[buffer(1)]],
    device const float*  x_row_sc  [[buffer(2)]],
    device uchar*        wo_data   [[buffer(3)]],
    device const uchar*  wo_scales [[buffer(4)]],
    device const float*  wo_amax   [[buffer(5)]],
    device bfloat*       out_proj  [[buffer(6)]],
    constant rn_util::RouterNormParams& p [[buffer(7)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort w_raw_tile[64 * 40];
    wo_nax_half_impl<64>(x_bf16, x_half, x_row_sc, wo_data, wo_scales, wo_amax, out_proj, p, w_raw_tile, tg, tid, sg);
}

kernel void ink_wo_nax_half_bm16(
    device bfloat*       x_bf16    [[buffer(0)]],
    device half*         x_half    [[buffer(1)]],
    device const float*  x_row_sc  [[buffer(2)]],
    device uchar*        wo_data   [[buffer(3)]],
    device const uchar*  wo_scales [[buffer(4)]],
    device const float*  wo_amax   [[buffer(5)]],
    device bfloat*       out_proj  [[buffer(6)]],
    constant rn_util::RouterNormParams& p [[buffer(7)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup ushort w_raw_tile[64 * 40];
    wo_nax_half_impl<16>(x_bf16, x_half, x_row_sc, wo_data, wo_scales, wo_amax, out_proj, p, w_raw_tile, tg, tid, sg);
}

// Prefill NAX router logits (`bfloat x bfloat -> float`) + BM=16 B=8..31 variant + row top-8
// Grid: (ceil(E / 64), ceil(T / 64), 1), 128 threads
kernel void ink_route_nax_logits(
    device bfloat* x          [[buffer(0)]],
    device bfloat* router_w   [[buffer(1)]],
    device float*  out_logits [[buffer(2)]],
    constant rn_util::RouterNormParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint  sg [[simdgroup_index_in_threadgroup]]) {
    const int M = int(p.T), N = int(p.E), K = int(p.D);
    const int m0 = int(tg.y) * 64 + int(sg / 2u) * 32;
    const int n0 = int(tg.x) * 64 + int(sg % 2u) * 32;
    if (m0 >= M || n0 >= N) return;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(x, dextents<int, 2>(K, M));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(router_w, dextents<int, 2>(K, N));
    tensor<device float,  dextents<int, 2>, tensor_inline> tC(out_logits, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto sA = tA.slice(0, m0);
    auto sW = tW.slice(0, n0);
    auto sC = tC.slice(n0, m0);
    op.run(sA, sW, sC);
}

kernel void ink_route_nax_logits_bm16(
    device bfloat* x          [[buffer(0)]],
    device bfloat* router_w   [[buffer(1)]],
    device float*  out_logits [[buffer(2)]],
    constant rn_util::RouterNormParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint  sg [[simdgroup_index_in_threadgroup]]) {
    const int M = int(p.T), N = int(p.E), K = int(p.D);
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64 + int(sg) * 16;
    if (m0 >= M || n0 >= N) return;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(x, dextents<int, 2>(K, M));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(router_w, dextents<int, 2>(K, N));
    tensor<device float,  dextents<int, 2>, tensor_inline> tC(out_logits, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto sA = tA.slice(0, m0);
    auto sW = tW.slice(0, n0);
    auto sC = tC.slice(n0, m0);
    op.run(sA, sW, sC);
}

kernel void ink_route_topk_from_logits(
    device const float* logits         [[buffer(0)]],
    device const float* router_bias    [[buffer(1)]],
    device int*         out_expert_ids [[buffer(2)]],
    device float*       out_expert_wts [[buffer(3)]],
    constant rn_util::RouterNormParams& p [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (t >= p.T) return;
    device const float* lr = logits + ulong(t) * p.E;
    float l4[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        l4[j] = (e < p.E) ? lr[e] : 0.0f;
    }
    rn_util::route_topk8_sg(l4, router_bias,
                            out_expert_ids + ulong(t) * p.K_top,
                            out_expert_wts + ulong(t) * p.K_top,
                            p.E, p.K_top, p.route_scale, lane);
}

// ============================================================================
// v0.6.0 Vectorized 192-thread (6-warp, 3 x float4, 0-spill) MixRoute Part
// Supports chunked SLC-resident execution via `p.row_offset` and `T_tot = p.pad[0]`.
// Grid: (bt, 1, 1), 192 threads/TG.
// ============================================================================
kernel void ink_mix_route_part_vec(
    device const ushort* attn_proj      [[buffer(0)]],
    device const ushort* attn_sconv_w   [[buffer(1)]],
    device ushort*       attn_conv_ring [[buffer(2)]],
    device const ushort* blocks         [[buffer(3)]],
    device const ushort* partial        [[buffer(4)]],
    device const float*  mlp_query      [[buffer(5)]],
    device const ushort* mlp_norm_w     [[buffer(6)]],
    device ushort*       out_attn_conv  [[buffer(7)]],
    device ushort*       out_mlp_in     [[buffer(8)]],
    device float*        out_dest_f32   [[buffer(9)]],
    device const float*  msg_mlp        [[buffer(10)]],
    device ushort*       out_pair       [[buffer(11)]],
    constant rn_util::RouterNormParams& p [[buffer(12)]],
    uint t_loc [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    const uint bt = p.T;
    if (t_loc >= bt) return;
    const uint T_tot = (p.pad[0] != 0u) ? p.pad[0] : bt;
    const uint t_gl  = p.row_offset + t_loc;
    if (t_gl >= T_tot) return;

    const uint D = p.D;
    const uint D4 = D >> 2u;
    const long pp = long(p.pos0 + t_gl);
    const bool is_first      = (p.flags & 2u) != 0u;
    const bool has_tree_conv = (p.flags & 2048u) != 0u;
    const bool write_ring_k  = ((p.flags & 16u) != 0u) && (t_gl + p.Rr >= T_tot);
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    threadgroup float part[16 * 8];
    threadgroup float red[8];

    // Step 1: Vectorized 4-tap attn_sconv + load partial & mlp_query ONCE (zero stack spill!).
    float4 conv_v[3], src_a[3], qv[3];
    const float4 v_cscale = float4(p.cscale);
    const ulong ring_dst_row = ulong(uint(pp) % p.Rr) * D;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const uint c  = c4 * 4u;
        if (c4 < D4) {
            const uint2 x_cur_u2 = *(device const uint2*)(attn_proj + ulong(t_gl) * D + c);
            const float4 x_cur = float4(as_type<bfloat4>(x_cur_u2));
            float4 acc = rn_util::ld_bf4(attn_sconv_w + c) * x_cur;
            if (has_tree_conv) {
                int tcur = rn_util::tree_step_prev(p.tree_parent, int(t_gl));
                for (uint l = 1u; l < 4u; ++l) {
                    float4 xv = float4(0.0f);
                    if (tcur >= 0) {
                        xv = rn_util::ld_bf4(attn_proj + ulong(uint(tcur)) * D + c);
                    } else {
                        const int q = int(p.pos0) + tcur;
                        if (q >= 0) xv = rn_util::ld_bf4(attn_conv_ring + ulong(uint(q) % p.Rr) * D + c);
                    }
                    acc = fma(rn_util::ld_bf4(attn_sconv_w + ulong(l) * D + c), xv, acc);
                    tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                }
            } else {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    if (q >= 0) {
                        const float4 xv = (uint(q) >= p.pos0)
                            ? rn_util::ld_bf4(attn_proj + ulong(uint(q) - p.pos0) * D + c)
                            : rn_util::ld_bf4(attn_conv_ring + ulong(uint(q) % p.Rr) * D + c);
                        acc = fma(rn_util::ld_bf4(attn_sconv_w + ulong(l) * D + c), xv, acc);
                    }
                }
            }
            const float4 cv = rn_util::rA4((acc + x_cur) * v_cscale);
            conv_v[j] = cv;
            rn_util::st_bf4(out_attn_conv + ulong(t_gl) * D + c, cv);
            if (write_ring_k) {
                *(device uint2*)(attn_conv_ring + ring_dst_row + c) = x_cur_u2;
            }
            const float4 pv = rn_util::ld_bf4(partial + ulong(t_gl) * D + c);
            src_a[j] = is_first ? pv : (pv + cv);
            qv[j] = *(device const float4*)(mlp_query + c);
        } else {
            conv_v[j] = float4(0.0f);
            src_a[j]  = float4(0.0f);
            qv[j]     = float4(0.0f);
        }
    }

    // Step 2: Single-pass AttnRes reduction over `blocks[0..N_blocks-1]` + register `src_a` (+ `conv_v`).
    for (uint n = 0u; n < p.N_blocks; ++n) {
        device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const float4 x = rn_util::ld_bf4(src_b + c4 * 4u);
                ss += dot(x, x);
                dt += dot(qv[j], x);
            }
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            part[n * 8u + sg]        = s_ss;
            part[(NS + n) * 8u + sg] = s_dt;
        }
    }
    {
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            ss += dot(src_a[j], src_a[j]);
            dt += dot(qv[j], src_a[j]);
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            part[p.N_blocks * 8u + sg]        = s_ss;
            part[(NS + p.N_blocks) * 8u + sg] = s_dt;
        }
    }
    if (is_first) {
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            ss += dot(conv_v[j], conv_v[j]);
            dt += dot(qv[j], conv_v[j]);
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            const uint n1 = p.N_blocks + 1u;
            part[n1 * 8u + sg]        = s_ss;
            part[(NS + n1) * 8u + sg] = s_dt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Warp-uniform softmax across all 32 lanes of sg 0!
    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            for (uint s = 0u; s < nsg; ++s) {
                sq += part[lane * 8u + s];
                dt += part[(NS + lane) * 8u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Single-pass mix over `blocks` + register `src_a`/`conv_v`.
    float4 mix[3];
    const float ca = red[p.N_blocks];
    const float cb = is_first ? red[p.N_blocks + 1u] : 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        mix[j] = src_a[j] * ca;
        if (is_first) mix[j] = fma(float4(cb), conv_v[j], mix[j]);
    }
    for (uint n = 0u; n < p.N_blocks; ++n) {
        const float cn = red[n];
        device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) mix[j] = fma(float4(cn), rn_util::ld_bf4(src_b + c4 * 4u), mix[j]);
        }
    }

    if ((p.flags & 4u) != 0u) {
        if ((p.flags & 4096u) != 0u) {
            // v0.8.0 compact unit-RMS half dest (`|dest*wd| <= 48.0`) + `inv_wd`!
            float ssd = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) ssd += dot(mix[j], mix[j]);
            const float sd_sg = simd_sum(ssd);
            if (lane == 0u) part[sg] = sd_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_d = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot_d += part[s];
            const float mean_sq = tot_d / float(D) + p.src_eps;
            const float wd_s = precise::rsqrt(mean_sq);
            if (tid == 0u) ((device float*)out_pair)[t_loc] = precise::sqrt(mean_sq);
            device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + ulong(t_loc) * D);
            const float4 v_wd = float4(wd_s);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) d0b[c4] = bfloat4(mix[j] * v_wd);
            }
            return;
        }
        device float4* dst4 = (device float4*)(out_dest_f32 + ulong(t_loc) * D);
        float ssd = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                dst4[c4] = mix[j];
                ssd += dot(mix[j], mix[j]);
            }
        }
        if ((p.flags & 1024u) != 0u && (p.flags & 256u) == 0u) {
            const float sd_sg = simd_sum(ssd);
            if (lane == 0u) part[sg] = sd_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot_d = 0.0f;
                for (uint s = 0u; s < nsg; ++s) tot_d += part[s];
                ((device float*)out_pair)[t_loc] = precise::rsqrt(tot_d / float(D) + p.src_eps);
            }
        }
        if ((p.flags & 256u) != 0u) {
            device const float4* mr4 = (device const float4*)(msg_mlp + ulong(t_gl) * D);
            float4 mv[3];
            float ssm = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                mv[j] = (c4 < D4) ? mr4[c4] : float4(0.0f);
                ssm += dot(mv[j], mv[j]);
            }
            const float sd_sg = simd_sum(ssd), sm_sg = simd_sum(ssm);
            if (lane == 0u) {
                part[sg]      = sd_sg;
                part[8u + sg] = sm_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_d = 0.0f, tot_m = 0.0f;
            for (uint s = 0u; s < nsg; ++s) {
                tot_d += part[s];
                tot_m += part[8u + s];
            }
            const float4 wd = float4(precise::rsqrt(tot_d / float(D) + p.src_eps));
            const float4 wm = float4(precise::rsqrt(tot_m / float(D) + p.src_eps));
            device ushort* pr = out_pair + ulong(t_loc) * (2u * D);
            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                const uint c4 = tid + j * 192u;
                if (c4 < D4) {
                    const uint c = c4 * 4u;
                    rn_util::st_bf4(pr + c,     mix[j] * wd);
                    rn_util::st_bf4(pr + D + c, mv[j]  * wm);
                }
            }
        }
    } else {
        float ss_mix = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) ss_mix += dot(mix[j], mix[j]);
        const float s_mix = simd_sum(ss_mix);
        if (lane == 0u) part[sg] = s_mix;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_mix = 0.0f;
        for (uint s = 0u; s < nsg; ++s) tot_mix += part[s];
        const float4 inv_norm = float4(precise::rsqrt(tot_mix / float(D) + p.eps));
        device ushort* mo = out_mlp_in + ulong(t_gl) * D;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const uint c = c4 * 4u;
                rn_util::st_bf4(mo + c, mix[j] * inv_norm * rn_util::ld_bf4(mlp_norm_w + c));
            }
        }
    }
}

// ============================================================================
// v0.6.0 Fused Prefill NAX Router + Top-8 (single launch, 0 DRAM logits, reads x ONCE!)
// Grid: (1, ceil(bt / 16), 1), 128 threads/TG (4 simdgroups x 16x32 -> 16x128 in 8KB SRAM = 4 TGs/core!).
// ============================================================================
kernel void ink_route_nax_topk_fused(
    device bfloat*       x              [[buffer(0)]],
    device bfloat*       router_w       [[buffer(1)]],
    device const float*  router_bias    [[buffer(2)]],
    device int*          out_expert_ids [[buffer(3)]],
    device float*        out_expert_wts [[buffer(4)]],
    constant rn_util::RouterNormParams& p [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    const int M = int(p.T), N = int(p.E), K = int(p.D);
    const int m0 = int(tg.y) * 16;
    if (m0 >= M) return;
    const int rows_m = min(16, M - m0);
    const int n0 = int(sg) * 32;

    alignas(16) threadgroup float logits_tg[16 * 128]; // 8,192 B = 4 TGs/core!
    if (n0 < N) {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(
            x + ulong(p.row_offset) * ulong(K), dextents<int, 2>(K, M));
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(router_w, dextents<int, 2>(K, N));
        array<int, 2> st_c = {1, 128};
        tensor<threadgroup float, extents<int, 32, 16>, tensor_inline> tC(
            logits_tg + uint(n0), extents<int, 32, 16>(), st_c);
        constexpr auto desc = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false);
        matmul2d<desc, execution_simdgroup> op;
        auto sA = tA.slice(0, m0);
        auto sW = tW.slice(0, n0);
        op.run(sA, sW, tC);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = int(sg); r < rows_m; r += 4) {
        float l4[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint e = lane + 32u * j;
            l4[j] = (e < p.E) ? logits_tg[uint(r) * 128u + e] : 0.0f;
        }
        const ulong row_gl = ulong(p.row_offset) + ulong(m0 + r);
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + row_gl * p.K_top,
                                out_expert_wts + row_gl * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
}

// ============================================================================
// v0.14.0 Target 1: 100%-Active-Warp Norm+Route (Looped & Base), K-Tiled RoutePar,
//   & 768-Tiled TG-SRAM WoPostNorm (STRICT 0-bit-diff vs v0.13 & R=1 == R=2..16!)
// ============================================================================

// 1a. Looped `RMSNorm(y_ws, ss_ws) + Router + TopK8 + UnionTable` (`R = 1`):
//     100% active warps (`16` TGs x `256` thr OR `32` TGs x `128` thr via `nsg`!), `x_tg[2304]`, `U=4` `bfloat4`!
kernel void ink_norm_route_from_y_v14_m1(
    device const float*            y_ws              [[buffer(0)]],
    device const float*            ss_ws             [[buffer(1)]],
    device const ushort*           mlp_norm_w        [[buffer(2)]],
    device const ushort*           router_w          [[buffer(3)]],
    device const float*            router_bias       [[buffer(4)]],
    device ushort*                 out_mlp_in        [[buffer(5)]],
    device int*                    out_expert_ids    [[buffer(6)]],
    device float*                  out_expert_wts    [[buffer(7)]],
    device uchar*                  out_union_table   [[buffer(8)]],
    device uint*                   out_indirect_grid [[buffer(9)]],
    coherent(device) device float* logits            [[buffer(10)]],
    device atomic_uint*            ctr               [[buffer(11)]],
    constant rn_util::RouterNormParams& p            [[buffer(12)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup ushort x_tg[2304];
    threadgroup float inv_s[1];
    threadgroup uint  last_flag;
    threadgroup uint  sg_cnt[8];

    const uint D   = p.D;
    const uint ntx = (D + 31u) / 32u;
    const uint k8  = D / 8u;
    const uint NT  = nsg * 32u;
    const uint e   = tgid * nsg + sg;
    const bool e_valid = (e < p.E);
    const bool w_a16   = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    device const ushort* wr_s = e_valid ? (router_w + ulong(e) * D) : router_w;

    if (sg == 0u) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[q];
        t = simd_sum(t);
        if (lane == 0u) inv_s[0] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = inv_s[0];
    const bool write_gm = (tgid == 0u);
    device const float4* yr4 = (device const float4*)y_ws;
    threadgroup uint2*   xt4 = (threadgroup uint2*)x_tg;
    device uint2*        xm4 = (device uint2*)out_mlp_in;
    for (uint c4 = tid; c4 < (D >> 2u); c4 += NT) {
        const float4 y4 = yr4[c4];
        const float4 nf = rn_util::ld_bf4(mlp_norm_w + c4 * 4u);
        const uint2  bv = as_type<uint2>(bfloat4((y4 * inv) * nf));
        xt4[c4] = bv;
        if (write_gm) xm4[c4] = bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (e_valid) {
        constexpr uint U = 4u, BLOCK = 32u * U;
        const uint nblk = k8 / BLOCK;
        float acc = 0.0f;
        uint i = lane;
        for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) {
                const uint c  = i + 32u * u;
                const uint4 wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                const uint4 xv = rn_util::load_uint4_tg(x_tg, c);
                acc += rn_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)),
                                        float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(xv.zw)));
            }
        }
        for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
            const uint4 wv = rn_util::bf_load8(wr_s + i * 8u, w_a16);
            const uint4 xv = rn_util::load_uint4_tg(x_tg, i);
            acc += rn_util::dot8_f4(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)),
                                    float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(xv.zw)));
        }
        const float lv = simd_sum(acc);
        if (lane == 0u) logits[e] = lv;
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;
    if (sg == 0u) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias, out_expert_ids, out_expert_wts,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       1u, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// 1b. Looped `RMSNorm(y_ws, ss_ws) + Router + TopK8 + UnionTable` (`R = 2..16`):
//     3 K-tiles of `768` (`x_tg[8 * 768] = 12 KB`), 100%-active coalesced `(lr, c4)` load (zero idle threads!),
//     works at both `16` TGs x `256` thr AND `32` TGs x `128` thr via `nsg`!
kernel void ink_norm_route_from_y_v14_mr(
    device const float*            y_ws              [[buffer(0)]],
    device const float*            ss_ws             [[buffer(1)]],
    device const ushort*           mlp_norm_w        [[buffer(2)]],
    device const ushort*           router_w          [[buffer(3)]],
    device const float*            router_bias       [[buffer(4)]],
    device ushort*                 out_mlp_in        [[buffer(5)]],
    device int*                    out_expert_ids    [[buffer(6)]],
    device float*                  out_expert_wts    [[buffer(7)]],
    device uchar*                  out_union_table   [[buffer(8)]],
    device uint*                   out_indirect_grid [[buffer(9)]],
    coherent(device) device float* logits            [[buffer(10)]],
    device atomic_uint*            ctr               [[buffer(11)]],
    constant rn_util::RouterNormParams& p            [[buffer(12)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup ushort x_tg[8 * 768];
    threadgroup float inv_s[16];
    threadgroup uint  last_flag;
    threadgroup uint  sg_cnt[8];

    const uint R   = min(p.T, 16u);
    const uint D   = p.D;
    const uint ntx = (D + 31u) / 32u;
    const uint k8  = D / 8u;
    const uint NT  = nsg * 32u;
    const uint e   = tgid * nsg + sg;
    const bool e_valid = (e < p.E);
    const bool w_a16   = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    device const ushort* wr_s = e_valid ? (router_w + ulong(e) * D) : router_w;

    for (uint r = sg; r < R; r += nsg) {
        float t = 0.0f;
        for (uint q = lane; q < ntx; q += 32u) t += ss_ws[ulong(r) * ntx + q];
        t = simd_sum(t);
        if (lane == 0u) inv_s[r] = precise::rsqrt(t / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (R <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
            const uint blk_k8 = min(96u, k8 - c0_8);
            const uint blk_d4 = blk_k8 * 2u; // <= 192
            const uint tot4   = R * blk_d4;
            for (uint idx = tid; idx < tot4; idx += NT) {
                const uint lr = idx / blk_d4;
                const uint l4 = idx - lr * blk_d4;
                const uint c4 = c0_8 * 2u + l4;
                const float4 nf = rn_util::ld_bf4(mlp_norm_w + c4 * 4u);
                const float4 y4 = ((device const float4*)(y_ws + ulong(lr) * D))[c4];
                const uint2 bf4 = as_type<uint2>(bfloat4((y4 * inv_s[lr]) * nf));
                ((threadgroup uint2*)(x_tg + lr * 768u))[l4] = bf4;
                if (tgid == (lr % ngrid)) ((device uint2*)(out_mlp_in + ulong(lr) * D))[c4] = bf4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e_valid) {
                for (uint u = lane; u < blk_k8; u += 32u) {
                    const uint c = c0_8 + u;
                    const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                    #pragma unroll
                    for (uint lr = 0u; lr < 4u; ++lr) {
                        if (lr < R) {
                            const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                            acc[lr] += rn_util::dot8_f4(w0, w1,
                                                        float4(as_type<bfloat4>(xv.xy)),
                                                        float4(as_type<bfloat4>(xv.zw)));
                        }
                    }
                }
            }
            if (c0_8 + 96u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (e_valid) {
            #pragma unroll
            for (uint lr = 0u; lr < 4u; ++lr) {
                if (lr < R) {
                    const float lv = simd_sum(acc[lr]);
                    if (lane == 0u) logits[ulong(lr) * p.E + e] = lv;
                }
            }
        }
    } else {
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint rc = min(8u, R - r0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
                const uint blk_k8 = min(96u, k8 - c0_8);
                const uint blk_d4 = blk_k8 * 2u;
                const uint tot4   = rc * blk_d4;
                for (uint idx = tid; idx < tot4; idx += NT) {
                    const uint lr = idx / blk_d4;
                    const uint l4 = idx - lr * blk_d4;
                    const uint c4 = c0_8 * 2u + l4;
                    const uint r  = r0 + lr;
                    const float4 nf = rn_util::ld_bf4(mlp_norm_w + c4 * 4u);
                    const float4 y4 = ((device const float4*)(y_ws + ulong(r) * D))[c4];
                    const uint2 bf4 = as_type<uint2>(bfloat4((y4 * inv_s[r]) * nf));
                    ((threadgroup uint2*)(x_tg + lr * 768u))[l4] = bf4;
                    if (tgid == (r % ngrid)) ((device uint2*)(out_mlp_in + ulong(r) * D))[c4] = bf4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (e_valid) {
                    for (uint u = lane; u < blk_k8; u += 32u) {
                        const uint c = c0_8 + u;
                        const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                        const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                        const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                        #pragma unroll
                        for (uint lr = 0u; lr < 8u; ++lr) {
                            if (lr < rc) {
                                const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                                acc[lr] += rn_util::dot8_f4(w0, w1,
                                                            float4(as_type<bfloat4>(xv.xy)),
                                                            float4(as_type<bfloat4>(xv.zw)));
                            }
                        }
                    }
                }
                if (c0_8 + 96u < k8 || r0 + 8u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (e_valid) {
                #pragma unroll
                for (uint lr = 0u; lr < 8u; ++lr) {
                    if (lr < rc) {
                        const float lv = simd_sum(acc[lr]);
                        if (lane == 0u) logits[ulong(r0 + lr) * p.E + e] = lv;
                    }
                }
            }
        }
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;
    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// 2. Supercharged K-Tiled `ink_route_par_v14` (`R = 2..16`):
//     Hoists `float4(as_type<bfloat4>(wv))` ONCE across all R rows (fixes 8x redundant `dot8_u4` in `ink_route_par`!)
//     and stages `x_tg[8 * 768]` (3 K-tiles, 100%-active coalesced load!). Works at 16x256 OR 32x128 via `nsg`!
kernel void ink_route_par_v14(
    device const ushort*           x                 [[buffer(0)]],
    device const ushort*           router_w          [[buffer(1)]],
    device const float*            router_bias       [[buffer(2)]],
    device int*                    out_expert_ids    [[buffer(3)]],
    device float*                  out_expert_wts    [[buffer(4)]],
    device uchar*                  out_union_table   [[buffer(5)]],
    device uint*                   out_indirect_grid [[buffer(6)]],
    coherent(device) device float* logits            [[buffer(7)]],
    device atomic_uint*            ctr               [[buffer(8)]],
    constant rn_util::RouterNormParams& p            [[buffer(9)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint ngrid [[threadgroups_per_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint nsg   [[simdgroups_per_threadgroup]]) {
    alignas(16) threadgroup ushort x_tg[8 * 768];
    threadgroup uint last_flag;
    threadgroup uint sg_cnt[8];
    const uint R   = min(p.T, 16u);
    const uint D   = p.D;
    const uint k8  = D / 8u;
    const uint NT  = nsg * 32u;
    const uint e   = tgid * nsg + sg;
    const bool e_valid = (e < p.E);
    const bool x_a16   = ((ulong(x) & 15ul) == 0ul) && ((D & 7u) == 0u);
    const bool w_a16   = ((ulong(router_w) & 15ul) == 0ul) && ((D & 7u) == 0u);
    device const ushort* wr_s = e_valid ? (router_w + ulong(e) * D) : router_w;

    if (R <= 4u) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
            const uint blk_k8 = min(96u, k8 - c0_8);
            const uint tot8   = R * blk_k8;
            for (uint idx = tid; idx < tot8; idx += NT) {
                const uint lr = idx / blk_k8;
                const uint u  = idx - lr * blk_k8;
                ((threadgroup uint4*)(x_tg + lr * 768u))[u] =
                    rn_util::bf_load8(x + ulong(lr) * D + (c0_8 + u) * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e_valid) {
                for (uint u = lane; u < blk_k8; u += 32u) {
                    const uint c = c0_8 + u;
                    const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                    #pragma unroll
                    for (uint lr = 0u; lr < 4u; ++lr) {
                        if (lr < R) {
                            const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                            acc[lr] += rn_util::dot8_f4(w0, w1,
                                                        float4(as_type<bfloat4>(xv.xy)),
                                                        float4(as_type<bfloat4>(xv.zw)));
                        }
                    }
                }
            }
            if (c0_8 + 96u < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (e_valid) {
            #pragma unroll
            for (uint lr = 0u; lr < 4u; ++lr) {
                if (lr < R) {
                    const float lv = simd_sum(acc[lr]);
                    if (lane == 0u) logits[ulong(lr) * p.E + e] = lv;
                }
            }
        }
    } else {
        for (uint r0 = 0u; r0 < R; r0 += 8u) {
            const uint rc = min(8u, R - r0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c0_8 = 0u; c0_8 < k8; c0_8 += 96u) {
                const uint blk_k8 = min(96u, k8 - c0_8);
                const uint tot8   = rc * blk_k8;
                for (uint idx = tid; idx < tot8; idx += NT) {
                    const uint lr = idx / blk_k8;
                    const uint u  = idx - lr * blk_k8;
                    ((threadgroup uint4*)(x_tg + lr * 768u))[u] =
                        rn_util::bf_load8(x + ulong(r0 + lr) * D + (c0_8 + u) * 8u, x_a16);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (e_valid) {
                    for (uint u = lane; u < blk_k8; u += 32u) {
                        const uint c = c0_8 + u;
                        const uint4  wv = rn_util::bf_load8(wr_s + c * 8u, w_a16);
                        const float4 w0 = float4(as_type<bfloat4>(wv.xy));
                        const float4 w1 = float4(as_type<bfloat4>(wv.zw));
                        #pragma unroll
                        for (uint lr = 0u; lr < 8u; ++lr) {
                            if (lr < rc) {
                                const uint4 xv = rn_util::load_uint4_tg(x_tg + lr * 768u, u);
                                acc[lr] += rn_util::dot8_f4(w0, w1,
                                                            float4(as_type<bfloat4>(xv.xy)),
                                                            float4(as_type<bfloat4>(xv.zw)));
                            }
                        }
                    }
                }
                if (c0_8 + 96u < k8 || r0 + 8u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (e_valid) {
                #pragma unroll
                for (uint lr = 0u; lr < 8u; ++lr) {
                    if (lr < rc) {
                        const float lv = simd_sum(acc[lr]);
                        if (lane == 0u) logits[ulong(r0 + lr) * p.E + e] = lv;
                    }
                }
            }
        }
    }

    if (!rn_util::rt_last(ctr, ngrid, tid, &last_flag)) return;
    for (uint r = sg; r < R; r += nsg) {
        float l4[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint ee = lane + 32u * j;
            l4[j] = (ee < p.E) ? logits[ulong(r) * p.E + ee] : 0.0f;
        }
        rn_util::route_topk8_sg(l4, router_bias,
                                out_expert_ids + ulong(r) * p.K_top,
                                out_expert_wts + ulong(r) * p.K_top,
                                p.E, p.K_top, p.route_scale, lane);
    }
    if ((p.flags & 64u) == 0u) {
        rn_util::build_union_table_par(out_expert_ids, out_union_table, out_indirect_grid,
                                       R, p.E, p.K_top, p.grid_y_w13, p.grid_y_w2,
                                       tid, lane, sg, nsg, sg_cnt);
    }
}

// 3. K-Tiled TG-SRAM `WoPostNorm` (`!fuse_gate`, `R = 1..16`, `Q_WO` in {0, 3, 4, 6}, `NSG` = 8 -> 256 thr):
//    Stages `x_tg[MB][512]` (<= 8 KB -> 3-4 TGs/core!) once per TG (32x fewer global `attn_out` loads!)
//    and computes exact left-to-right `cc = li, li+8, ...` / `c = lane, lane+32, ...` -> 0-bit-diff!
template <int MB, uint Q_WO, int NSG = 8, bool USE_F4W = false, uint KT_C32_NV = 16u>
inline void wo_postnorm_tg_v14_impl(
    device const ushort* attn_out,
    device const uchar*  wo_data,
    device const uchar*  wo_scales,
    device const float*  wo_amax,
    device const ushort* attn_sconv_w,
    device ushort*       attn_conv_ring,
    device ushort*       out_proj,
    device ushort*       out_attn_conv,
    constant rn_util::RouterNormParams& p,
    threadgroup ushort*  x_tg,             // [MB * 512] (or [3072] for MB==1)
    threadgroup ushort (*wo_hist_tg)[16],  // [NSG * 4][16] (only used when MB > 1)
    uint tgid, uint tid, uint lane, uint sg) {
    constexpr uint NT   = uint(NSG) * 32u;
    constexpr uint K_wo = 3072u;
    const uint R = p.T, D = p.D;
    if (R == 0u || R > 16u) return;

    const bool x_a16 = ((ulong(attn_out) & 15ul) == 0ul);
    constexpr bool IS_NV = (Q_WO == 1u || Q_WO == 6u);

    if constexpr (IS_NV) {
        constexpr uint LG = 8u;
        const uint li = lane % LG;
        const uint lrow = sg * 4u + (lane / LG);
        const uint c = tgid * (uint(NSG) * 4u) + lrow;
        const bool amax_per_row = (p.flags & 1024u) != 0u;
        const float gs = rn_util::nv_global_scale(wo_amax[0], p.wo_outer_denom);
        const uint r_clamp = min(c, D - 1u);
        device const uchar* wr = wo_data   + ulong(r_clamp) * (K_wo / 2u);
        device const uchar* br = wo_scales + ulong(r_clamp) * (K_wo / 16u);
        const bool wa     = ((ulong(wr) & 15ul) == 0ul);
        const bool s_even = ((ulong(br) & 1ul) == 0ul);

        if constexpr (MB == 1) {
            constexpr uint k8_wo = K_wo / 8u; // 384
            for (uint i = tid; i < k8_wo; i += NT) {
                ((threadgroup uint4*)x_tg)[i] = rn_util::bf_load8(attn_out + i * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (c >= D) return;
            float acc0 = 0.0f;
            constexpr uint nc32 = K_wo / 32u; // 96
            for (uint cc = li; cc < nc32; cc += LG) {
                device const uchar* wp = wr + ulong(cc) * 16ul;
                const uint4 w4 = wa ? *(device const uint4*)wp
                                    : uint4(uint2(*(device const packed_uint2*)wp),
                                            uint2(*(device const packed_uint2*)(wp + 8u)));
                const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                          : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                const uint4 x0 = rn_util::load_uint4_tg(x_tg, 4u * cc + 0u);
                const uint4 x1 = rn_util::load_uint4_tg(x_tg, 4u * cc + 1u);
                const uint4 x2 = rn_util::load_uint4_tg(x_tg, 4u * cc + 2u);
                const uint4 x3 = rn_util::load_uint4_tg(x_tg, 4u * cc + 3u);
                acc0 = rn_util::nv_dense_dot16_u2(w4.xy, rn_util::nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc0);
                acc0 = rn_util::nv_dense_dot16_u2(w4.zw, rn_util::nv_e4m3_scale(s16 >> 8),     x2, x3, acc0);
            }
            acc0 += simd_shuffle_xor(acc0, 1);
            acc0 += simd_shuffle_xor(acc0, 2);
            acc0 += simd_shuffle_xor(acc0, 4);
            if (li == 0u) {
                const float r_gs = amax_per_row ? rn_util::nv_global_scale(wo_amax[c], p.wo_outer_denom) : gs;
                const ushort wo_bf = rn_util::f2bf(acc0 * r_gs);
                if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                const long pp = long(p.pos0);
                float cacc = 0.0f;
                for (uint l = 0u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    float xv = 0.0f;
                    if (q >= 0) {
                        xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                       : rn_util::bf2f(attn_conv_ring[ulong(uint(q) % p.Rr) * D + c]);
                    }
                    cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                }
                out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
            }
        } else {
            const float r_gs = amax_per_row ? rn_util::nv_global_scale(wo_amax[r_clamp], p.wo_outer_denom) : gs;
            constexpr uint KT_C32  = KT_C32_NV;          // 16 (512 elems, 6 tiles) or 24 (768 elems, 4 tiles)
            constexpr uint KT_ELEM = KT_C32 * 32u;
            constexpr uint KT_K8   = KT_C32 * 4u;
            constexpr uint nc32    = K_wo / 32u;         // 96
            for (uint m0 = 0u; m0 < R; m0 += uint(MB)) {
                const uint mv = min(uint(MB), R - m0);
                float acc[MB];
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
                for (uint c0 = 0u; c0 < nc32; c0 += KT_C32) {
                    const uint tot8 = mv * KT_K8;
                    for (uint i = tid; i < tot8; i += NT) {
                        const uint lm = i / KT_K8;
                        const uint u  = i - lm * KT_K8;
                        ((threadgroup uint4*)(x_tg + lm * KT_ELEM))[u] =
                            rn_util::bf_load8(attn_out + ulong(m0 + lm) * K_wo + (c0 * 4u + u) * 8u, x_a16);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (c < D) {
                        for (uint u32 = li; u32 < KT_C32; u32 += LG) {
                            const uint cc = c0 + u32;
                            device const uchar* wp = wr + ulong(cc) * 16ul;
                            const uint4 w4 = wa ? *(device const uint4*)wp
                                                : uint4(uint2(*(device const packed_uint2*)wp),
                                                        uint2(*(device const packed_uint2*)(wp + 8u)));
                            const ushort s16 = s_even ? *(device const ushort*)(br + 2u * cc)
                                                      : (ushort(br[2u * cc]) | (ushort(br[2u * cc + 1u]) << 8));
                            const float sb0 = rn_util::nv_e4m3_scale(s16 & 0xFFu);
                            const float sb1 = rn_util::nv_e4m3_scale(s16 >> 8);
                            if constexpr (USE_F4W) {
                                float4 fw0, fw1, fw2, fw3;
                                rn_util::nv_dense_unpack8_f4(w4.x, fw0, fw1);
                                rn_util::nv_dense_unpack8_f4(w4.y, fw2, fw3);
                                _Pragma("clang loop unroll(full)")
                                for (int m = 0; m < MB; ++m) {
                                    if (uint(m) < mv) {
                                        const uint4 x0 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 0u);
                                        const uint4 x1 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 1u);
                                        acc[m] = rn_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb0,
                                                                             float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                                                                             float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)), acc[m]);
                                    }
                                }
                                rn_util::nv_dense_unpack8_f4(w4.z, fw0, fw1);
                                rn_util::nv_dense_unpack8_f4(w4.w, fw2, fw3);
                                _Pragma("clang loop unroll(full)")
                                for (int m = 0; m < MB; ++m) {
                                    if (uint(m) < mv) {
                                        const uint4 x2 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 2u);
                                        const uint4 x3 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 3u);
                                        acc[m] = rn_util::nv_dense_dot16_ff4(fw0, fw1, fw2, fw3, sb1,
                                                                             float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                                                                             float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)), acc[m]);
                                    }
                                }
                            } else {
                                half4 h0, h1, h2, h3;
                                rn_util::nv_dense_unpack8_h4(w4.x, h0, h1);
                                rn_util::nv_dense_unpack8_h4(w4.y, h2, h3);
                                _Pragma("clang loop unroll(full)")
                                for (int m = 0; m < MB; ++m) {
                                    if (uint(m) < mv) {
                                        const uint4 x0 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 0u);
                                        const uint4 x1 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 1u);
                                        acc[m] = rn_util::nv_dense_dot16_h4(h0, h1, h2, h3, sb0, x0, x1, acc[m]);
                                    }
                                }
                                rn_util::nv_dense_unpack8_h4(w4.z, h0, h1);
                                rn_util::nv_dense_unpack8_h4(w4.w, h2, h3);
                                _Pragma("clang loop unroll(full)")
                                for (int m = 0; m < MB; ++m) {
                                    if (uint(m) < mv) {
                                        const uint4 x2 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 2u);
                                        const uint4 x3 = rn_util::load_uint4_tg(x_tg + uint(m) * KT_ELEM, 4u * u32 + 3u);
                                        acc[m] = rn_util::nv_dense_dot16_h4(h0, h1, h2, h3, sb1, x2, x3, acc[m]);
                                    }
                                }
                            }
                        }
                    }
                    if (c0 + KT_C32 < nc32 || m0 + uint(MB) < R) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (c < D) {
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < mv) {
                            float s = acc[m];
                            s += simd_shuffle_xor(s, 1);
                            s += simd_shuffle_xor(s, 2);
                            s += simd_shuffle_xor(s, 4);
                            if (li == 0u) wo_hist_tg[lrow][m0 + uint(m)] = rn_util::f2bf(s * r_gs);
                        }
                    }
                }
            }
            if (c < D && li == 0u) {
                const bool has_tree_conv = (p.flags & 2048u) != 0u;
                for (uint r = 0u; r < R; ++r) {
                    const ushort wo_bf = wo_hist_tg[lrow][r];
                    if ((p.flags & 32u) != 0u) out_proj[ulong(r) * D + c] = wo_bf;
                    const long pp = long(p.pos0 + r);
                    int tcur = int(r);
                    float cacc = 0.0f;
                    for (uint l = 0u; l < 4u; ++l) {
                        float xv = 0.0f;
                        if (has_tree_conv) {
                            if (tcur >= 0) xv = rn_util::bf2f(wo_hist_tg[lrow][uint(tcur)]);
                            else {
                                const int qp = int(p.pos0) + tcur;
                                if (qp >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                            }
                            tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                        } else {
                            const long qp = pp - long(l);
                            if (qp >= 0) {
                                xv = (uint(qp) >= p.pos0) ? rn_util::bf2f(wo_hist_tg[lrow][uint(qp) - p.pos0])
                                                          : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                            }
                        }
                        cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                    }
                    out_attn_conv[ulong(r) * D + c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                }
                if ((p.flags & 16u) != 0u) {
                    for (uint r = 0u; r < R; ++r) {
                        if (r + p.Rr >= R) attn_conv_ring[ulong((p.pos0 + r) % p.Rr) * D + c] = wo_hist_tg[lrow][r];
                    }
                }
            }
        }
    } else {
        (void)wo_amax;
        constexpr uint k8_wo = K_wo / 8u; // 384
        constexpr uint P_R   = (MB == 8) ? 1u : 2u;
        const bool w_a16 = ((ulong(wo_data) & 15ul) == 0ul);
        const bool w_a8  = ((ulong(wo_data) & 7ul) == 0ul);
        const uint lrow0 = sg * P_R;
        const uint row0  = tgid * (uint(NSG) * P_R) + lrow0;

        rn_util::P12Row pr[P_R];
        device const ushort* wr_bf[P_R];
        device const uchar*  wr_f8[P_R];
        float f8_sc[P_R];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < P_R; ++q) {
            const uint gr = min(row0 + q, D - 1u);
            if constexpr (Q_WO == 3u)      pr[q] = rn_util::p12_row(wo_data, (device const uint*)wo_scales, D, gr, k8_wo);
            else if constexpr (Q_WO == 0u) wr_bf[q] = ((device const ushort*)wo_data) + ulong(gr) * K_wo;
            else {
                wr_f8[q] = wo_data + ulong(gr) * K_wo;
                f8_sc[q] = ((device const float*)wo_scales)[gr] * 256.0f;
            }
        }

        if constexpr (MB == 1) {
            for (uint i = tid; i < k8_wo; i += NT) {
                ((threadgroup uint4*)x_tg)[i] = rn_util::bf_load8(attn_out + i * 8u, x_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row0 >= D) return;
            float acc[P_R];
            uint  nm[P_R];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < P_R; ++q) { acc[q] = 0.0f; nm[q] = 0u; }
            constexpr uint U = (Q_WO == 4u) ? 3u : 4u;
            constexpr uint BLOCK = 32u * U;
            const uint nblk = k8_wo / BLOCK;
            uint ci = lane;
            for (uint b = 0u; b < nblk; ++b, ci += BLOCK) {
                uint4 xv[U];
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) xv[u] = rn_util::load_uint4_tg(x_tg, ci + 32u * u);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < U; ++u) {
                        const uint cc = ci + 32u * u;
                        if constexpr (Q_WO == 4u) {
                            device const uchar* wp = wr_f8[q] + cc * 8u;
                            const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                            acc[q] += rn_util::fp8_dot8_fast(wv, xv[u], nm[q]);
                        } else if constexpr (Q_WO == 3u) {
                            acc[q] += rn_util::dot8_u4(rn_util::p12_load(pr[q], cc), xv[u]);
                        } else {
                            acc[q] += rn_util::dot8_u4(rn_util::bf_load8(wr_bf[q] + cc * 8u, w_a16), xv[u]);
                        }
                    }
                }
            }
            for (ci = nblk * BLOCK + lane; ci < k8_wo; ci += 32u) {
                const uint4 xv = rn_util::load_uint4_tg(x_tg, ci);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    if constexpr (Q_WO == 4u) {
                        device const uchar* wp = wr_f8[q] + ci * 8u;
                        const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                        acc[q] += rn_util::fp8_dot8_fast(wv, xv, nm[q]);
                    } else if constexpr (Q_WO == 3u) {
                        acc[q] += rn_util::dot8_u4(rn_util::p12_load(pr[q], ci), xv);
                    } else {
                        acc[q] += rn_util::dot8_u4(rn_util::bf_load8(wr_bf[q] + ci * 8u, w_a16), xv);
                    }
                }
            }
            float totals[P_R];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < P_R; ++q) {
                if constexpr (Q_WO == 4u) {
                    const uint any_nan = simd_max(nm[q] & 0x80808080u);
                    totals[q] = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc[q]) * f8_sc[q]);
                } else {
                    totals[q] = simd_sum(acc[q]);
                }
            }
            if (lane == 0u) {
                for (uint q = 0u; q < P_R; ++q) {
                    const uint c = row0 + q;
                    if (c < D) {
                        const ushort wo_bf = rn_util::f2bf(totals[q]);
                        if ((p.flags & 32u) != 0u) out_proj[c] = wo_bf;
                        const long pp = long(p.pos0);
                        float cacc = 0.0f;
                        for (uint l = 0u; l < 4u; ++l) {
                            const long qp = pp - long(l);
                            float xv = 0.0f;
                            if (qp >= 0) {
                                xv = (l == 0u) ? rn_util::bf2f(wo_bf)
                                               : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                            }
                            cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                        }
                        out_attn_conv[c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                        if ((p.flags & 16u) != 0u) attn_conv_ring[ulong(p.pos0 % p.Rr) * D + c] = wo_bf;
                    }
                }
            }
        } else {
            constexpr uint KT_K8 = 96u; // 768 elements = 3 * 32 uint4 chunks (4 tiles = 384!)
            for (uint m0 = 0u; m0 < R; m0 += uint(MB)) {
                const uint mv = min(uint(MB), R - m0);
                float acc[P_R][MB];
                uint  nm[P_R];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < P_R; ++q) {
                    nm[q] = 0u;
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
                }
                for (uint c0 = 0u; c0 < k8_wo; c0 += KT_K8) {
                    const uint tot8 = mv * KT_K8;
                    for (uint i = tid; i < tot8; i += NT) {
                        const uint lm = i / KT_K8;
                        const uint u  = i - lm * KT_K8;
                        ((threadgroup uint4*)(x_tg + lm * 768u))[u] =
                            rn_util::bf_load8(attn_out + ulong(m0 + lm) * K_wo + (c0 + u) * 8u, x_a16);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (row0 < D) {
                        for (uint u = lane; u < KT_K8; u += 32u) {
                            const uint cc = c0 + u;
                            float4 w0[P_R], w1[P_R];
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < P_R; ++q) {
                                if constexpr (Q_WO == 4u) {
                                    device const uchar* wp = wr_f8[q] + cc * 8u;
                                    const uint2 wv = w_a8 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                                    nm[q] |= rn_util::fp8_word_nan_mask(wv.x) | rn_util::fp8_word_nan_mask(wv.y);
                                    const float2 a0 = rn_util::fp8_x2(wv.x), b0 = rn_util::fp8_x2(wv.x >> 8);
                                    const float2 a1 = rn_util::fp8_x2(wv.y), b1 = rn_util::fp8_x2(wv.y >> 8);
                                    w0[q] = float4(a0.x, b0.x, a0.y, b0.y);
                                    w1[q] = float4(a1.x, b1.x, a1.y, b1.y);
                                } else {
                                    const uint4 wv = (Q_WO == 3u) ? rn_util::p12_load(pr[q], cc) : rn_util::bf_load8(wr_bf[q] + cc * 8u, w_a16);
                                    w0[q] = float4(as_type<bfloat4>(wv.xy));
                                    w1[q] = float4(as_type<bfloat4>(wv.zw));
                                }
                            }
                            _Pragma("clang loop unroll(full)")
                            for (int m = 0; m < MB; ++m) {
                                if (uint(m) < mv) {
                                    const uint4 xv = rn_util::load_uint4_tg(x_tg + uint(m) * 768u, u);
                                    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
                                    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
                                    _Pragma("clang loop unroll(full)")
                                    for (uint q = 0u; q < P_R; ++q) acc[q][m] += rn_util::dot8_f4(w0[q], w1[q], x0, x1);
                                }
                            }
                        }
                    }
                    if (c0 + KT_K8 < k8_wo || m0 + uint(MB) < R) threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (row0 < D) {
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < P_R; ++q) {
                        const uint any_nan = (Q_WO == 4u) ? simd_max(nm[q] & 0x80808080u) : 0u;
                        _Pragma("clang loop unroll(full)")
                        for (int m = 0; m < MB; ++m) {
                            if (uint(m) < mv) {
                                float s = simd_sum(acc[q][m]);
                                if constexpr (Q_WO == 4u) s = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * f8_sc[q]);
                                if (lane == 0u) wo_hist_tg[lrow0 + q][m0 + uint(m)] = rn_util::f2bf(s);
                            }
                        }
                    }
                }
            }
            if (row0 < D && lane == 0u) {
                const bool has_tree_conv = (p.flags & 2048u) != 0u;
                for (uint q = 0u; q < P_R; ++q) {
                    const uint c = row0 + q;
                    if (c < D) {
                        for (uint r = 0u; r < R; ++r) {
                            const ushort wo_bf = wo_hist_tg[lrow0 + q][r];
                            if ((p.flags & 32u) != 0u) out_proj[ulong(r) * D + c] = wo_bf;
                            const long pp = long(p.pos0 + r);
                            int tcur = int(r);
                            float cacc = 0.0f;
                            for (uint l = 0u; l < 4u; ++l) {
                                float xv = 0.0f;
                                if (has_tree_conv) {
                                    if (tcur >= 0) xv = rn_util::bf2f(wo_hist_tg[lrow0 + q][uint(tcur)]);
                                    else {
                                        const int qp = int(p.pos0) + tcur;
                                        if (qp >= 0) xv = rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                    }
                                    tcur = rn_util::tree_step_prev(p.tree_parent, tcur);
                                } else {
                                    const long qp = pp - long(l);
                                    if (qp >= 0) {
                                        xv = (uint(qp) >= p.pos0) ? rn_util::bf2f(wo_hist_tg[lrow0 + q][uint(qp) - p.pos0])
                                                                  : rn_util::bf2f(attn_conv_ring[ulong(uint(qp) % p.Rr) * D + c]);
                                    }
                                }
                                cacc = fma(rn_util::bf2f(attn_sconv_w[ulong(l) * D + c]), xv, cacc);
                            }
                            out_attn_conv[ulong(r) * D + c] = rn_util::f2bf(rn_util::rA((cacc + rn_util::bf2f(wo_bf)) * p.cscale));
                        }
                        if ((p.flags & 16u) != 0u) {
                            for (uint r = 0u; r < R; ++r) {
                                if (r + p.Rr >= R) attn_conv_ring[ulong((p.pos0 + r) % p.Rr) * D + c] = wo_hist_tg[lrow0 + q][r];
                            }
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_WO_POSTNORM_TG_V14(NAME, MB_V, Q_WO_V)                                             \
kernel void NAME(device const ushort* attn_out       [[buffer(0)]],                               \
                 device const ushort* gate           [[buffer(1)]],                               \
                 device const uchar*  wo_data        [[buffer(2)]],                               \
                 device const uchar*  wo_scales      [[buffer(3)]],                               \
                 device const float*  wo_amax        [[buffer(4)]],                               \
                 device const ushort* attn_sconv_w   [[buffer(5)]],                               \
                 device ushort*       attn_conv_ring [[buffer(6)]],                               \
                 device ushort*       out_proj       [[buffer(7)]],                               \
                 device ushort*       out_attn_conv  [[buffer(8)]],                               \
                 constant rn_util::RouterNormParams& p [[buffer(9)]],                             \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    (void)gate;                                                                                   \
    alignas(16) threadgroup ushort x_tg[(MB_V == 1) ? 3072 : (MB_V * 768)];                       \
    threadgroup ushort wo_hist_tg[32][16];                                                        \
    wo_postnorm_tg_v14_impl<MB_V, Q_WO_V, 8>(                                                     \
        attn_out, wo_data, wo_scales, wo_amax, attn_sconv_w, attn_conv_ring, out_proj,            \
        out_attn_conv, p, x_tg, wo_hist_tg, tgid, tid, lane, sg);                                 \
}

DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_bf16_m4,  4, 0u)
DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_p12_m4,   4, 3u)
DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_fp8_m4,   4, 4u)

DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_bf16_m8,  8, 0u)
DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_p12_m8,   8, 3u)
DEFINE_WO_POSTNORM_TG_V14(ink_wo_postnorm_v14_fp8_m8,   8, 4u)

// v0.15.0 Target 1 proven winners: 144-TG 4-warp (`w4`) bfloat x_tg + float4-hoisted NVFP4 `WoPostNorm` (0-bit-diff!)
//   - `m4` (KT_C32=24 -> 4 K-tiles of 768): beats `m4_nogate` on R=3..4 (`-0.07 ms` wo_base, `-0.03 ms` wo_loop)
//   - `m8` (KT_C32=16 -> 6 K-tiles of 512): beats `m8_nogate` on R=5..8 (`-0.13 ms` wo_base, `-0.18 ms` wo_loop = `-0.31 ms/step`!)
#define DEFINE_WO_POSTNORM_TG_V15(NAME, MB_V, Q_WO_V, NSG_V, KT_C32_V)                            \
kernel void NAME(device const ushort* attn_out       [[buffer(0)]],                               \
                 device const ushort* gate           [[buffer(1)]],                               \
                 device const uchar*  wo_data        [[buffer(2)]],                               \
                 device const uchar*  wo_scales      [[buffer(3)]],                               \
                 device const float*  wo_amax        [[buffer(4)]],                               \
                 device const ushort* attn_sconv_w   [[buffer(5)]],                               \
                 device ushort*       attn_conv_ring [[buffer(6)]],                               \
                 device ushort*       out_proj       [[buffer(7)]],                               \
                 device ushort*       out_attn_conv  [[buffer(8)]],                               \
                 constant rn_util::RouterNormParams& p [[buffer(9)]],                             \
                 uint tgid [[threadgroup_position_in_grid]],                                      \
                 uint tid  [[thread_position_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sg   [[simdgroup_index_in_threadgroup]]) {                                  \
    (void)gate;                                                                                   \
    alignas(16) threadgroup ushort x_tg[uint(MB_V) * KT_C32_V * 32u];                             \
    threadgroup ushort wo_hist_tg[NSG_V * 4][16];                                                 \
    wo_postnorm_tg_v14_impl<MB_V, Q_WO_V, NSG_V, true, KT_C32_V>(                                 \
        attn_out, wo_data, wo_scales, wo_amax, attn_sconv_w, attn_conv_ring, out_proj,            \
        out_attn_conv, p, x_tg, wo_hist_tg, tgid, tid, lane, sg);                                 \
}

DEFINE_WO_POSTNORM_TG_V15(ink_wo_postnorm_v15_nvfp4_w4_m4, 4, 6u, 4, 24u)
DEFINE_WO_POSTNORM_TG_V15(ink_wo_postnorm_v15_nvfp4_w4_m8, 8, 6u, 4, 16u)

// ============================================================================
// v0.15.0 Target 3C: Specialized Scalar-Register Block-Cached Prefill MixRoute Part (strict 0-bit-diff!)
//   - Eliminates 100% of Pass-2 DRAM reads of `blocks[0..N_blocks-1]` (`N_blocks <= 4`) via scalar `b0..b3[3]`
//   - Specializes `IS_LOOP_V4 = false` (Base) vs `true` (Loop) -> zero dead code / minimal VGPRs
// ============================================================================
template <bool IS_LOOP_V4>
inline void mix_route_part_v15_impl(
    device const ushort* attn_proj,
    device const ushort* attn_sconv_w,
    device ushort*       attn_conv_ring,
    device const ushort* blocks,
    device const ushort* partial,
    device const float*  mlp_query,
    device const ushort* mlp_norm_w,
    device ushort*       out_attn_conv,
    device ushort*       out_mlp_in,
    device float*        out_dest_f32,
    device ushort*       out_pair,
    constant rn_util::RouterNormParams& p,
    threadgroup float*   part,
    threadgroup float*   red,
    uint t_loc, uint tid, uint lane, uint sg) {
    const uint bt = p.T;
    if (t_loc >= bt) return;
    const uint T_tot = (p.pad[0] != 0u) ? p.pad[0] : bt;
    const uint t_gl  = p.row_offset + t_loc;
    if (t_gl >= T_tot) return;

    const uint D = p.D, D4 = D >> 2u;
    const long pp = long(p.pos0 + t_gl);
    const bool is_first     = (p.flags & 2u) != 0u;
    const bool all_in_buf   = (t_gl >= 3u);
    const bool write_ring_k = ((p.flags & 16u) != 0u) && (t_gl + p.Rr >= T_tot);
    const uint NS = p.N_blocks + (is_first ? 2u : 1u);

    float4 conv_v[3], src_a[3], qv[3];
    const float4 v_cscale = float4(p.cscale);
    const ulong ring_dst_row = ulong(uint(pp) % p.Rr) * D;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        const uint c4 = tid + j * 192u;
        const uint c  = c4 * 4u;
        if (c4 < D4) {
            const uint2 x_cur_u2 = *(device const uint2*)(attn_proj + ulong(t_gl) * D + c);
            const float4 x_cur = float4(as_type<bfloat4>(x_cur_u2));
            float4 acc = rn_util::ld_bf4(attn_sconv_w + c) * x_cur;
            if (all_in_buf) {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    acc = fma(rn_util::ld_bf4(attn_sconv_w + ulong(l) * D + c),
                              rn_util::ld_bf4(attn_proj + ulong(t_gl - l) * D + c), acc);
                }
            } else {
                #pragma unroll
                for (uint l = 1u; l < 4u; ++l) {
                    const long q = pp - long(l);
                    if (q >= 0) {
                        const float4 xv = (uint(q) >= p.pos0)
                            ? rn_util::ld_bf4(attn_proj + ulong(uint(q) - p.pos0) * D + c)
                            : rn_util::ld_bf4(attn_conv_ring + ulong(uint(q) % p.Rr) * D + c);
                        acc = fma(rn_util::ld_bf4(attn_sconv_w + ulong(l) * D + c), xv, acc);
                    }
                }
            }
            const float4 cv = rn_util::rA4((acc + x_cur) * v_cscale);
            conv_v[j] = cv;
            rn_util::st_bf4(out_attn_conv + ulong(t_gl) * D + c, cv);
            if (write_ring_k) {
                *(device uint2*)(attn_conv_ring + ring_dst_row + c) = x_cur_u2;
            }
            const float4 pv = rn_util::ld_bf4(partial + ulong(t_gl) * D + c);
            src_a[j] = is_first ? pv : (pv + cv);
            qv[j] = *(device const float4*)(mlp_query + c);
        } else {
            conv_v[j] = float4(0.0f);
            src_a[j]  = float4(0.0f);
            qv[j]     = float4(0.0f);
        }
    }

    uint2 b0[3], b1[3], b2[3], b3[3];
    auto pass1_blk = [&](uint n, thread uint2 (&bn)[3]) {
        device const ushort* src_b = blocks + (ulong(n) * T_tot + t_gl) * D;
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const uint2 u2 = *(device const uint2*)(src_b + c4 * 4u);
                bn[j] = u2;
                const float4 x = float4(as_type<bfloat4>(u2));
                ss += dot(x, x);
                dt += dot(qv[j], x);
            }
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            part[n * 8u + sg]        = s_ss;
            part[(NS + n) * 8u + sg] = s_dt;
        }
    };
    if (0u < p.N_blocks) pass1_blk(0u, b0);
    if (1u < p.N_blocks) pass1_blk(1u, b1);
    if (2u < p.N_blocks) pass1_blk(2u, b2);
    if (3u < p.N_blocks) pass1_blk(3u, b3);
    {
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            ss += dot(src_a[j], src_a[j]);
            dt += dot(qv[j], src_a[j]);
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            part[p.N_blocks * 8u + sg]        = s_ss;
            part[(NS + p.N_blocks) * 8u + sg] = s_dt;
        }
    }
    if (is_first) {
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            ss += dot(conv_v[j], conv_v[j]);
            dt += dot(qv[j], conv_v[j]);
        }
        const float s_ss = simd_sum(ss), s_dt = simd_sum(dt);
        if (lane == 0u) {
            const uint n1 = p.N_blocks + 1u;
            part[n1 * 8u + sg]        = s_ss;
            part[(NS + n1) * 8u + sg] = s_dt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const bool ok = lane < NS;
        float sq = 0.0f, dt = 0.0f;
        if (ok) {
            #pragma unroll
            for (uint s = 0u; s < 6u; ++s) {
                sq += part[lane * 8u + s];
                dt += part[(NS + lane) * 8u + s];
            }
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
        if (lane < 8u) red[lane] = ok ? (precise::divide(ex, se) * wn) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 mix[3];
    const float ca = red[p.N_blocks];
    const float cb = is_first ? red[p.N_blocks + 1u] : 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) {
        mix[j] = src_a[j] * ca;
        if (is_first) mix[j] = fma(float4(cb), conv_v[j], mix[j]);
    }
    auto mix_blk = [&](uint n, thread const uint2 (&bn)[3]) {
        const float cn = red[n];
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            if (tid + j * 192u < D4) mix[j] = fma(float4(cn), float4(as_type<bfloat4>(bn[j])), mix[j]);
        }
    };
    if (0u < p.N_blocks) mix_blk(0u, b0);
    if (1u < p.N_blocks) mix_blk(1u, b1);
    if (2u < p.N_blocks) mix_blk(2u, b2);
    if (3u < p.N_blocks) mix_blk(3u, b3);

    float ss_mix = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 3u; ++j) ss_mix += dot(mix[j], mix[j]);
    const float s_mix = simd_sum(ss_mix);
    if (lane == 0u) part[sg] = s_mix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_mix = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 6u; ++s) tot_mix += part[s];

    if constexpr (IS_LOOP_V4) {
        (void)mlp_norm_w; (void)out_mlp_in;
        const float mean_sq = tot_mix / float(D) + p.src_eps;
        const float wd_s = precise::rsqrt(mean_sq);
        if (tid == 0u) ((device float*)out_pair)[t_loc] = precise::sqrt(mean_sq);
        device bfloat4* d0b = (device bfloat4*)((device bfloat*)out_dest_f32 + ulong(t_loc) * D);
        const float4 v_wd = float4(wd_s);
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) d0b[c4] = bfloat4(mix[j] * v_wd);
        }
    } else {
        (void)out_dest_f32; (void)out_pair;
        const float4 inv_norm = float4(precise::rsqrt(tot_mix / float(D) + p.eps));
        device ushort* mo = out_mlp_in + ulong(t_gl) * D;
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            const uint c4 = tid + j * 192u;
            if (c4 < D4) {
                const uint c = c4 * 4u;
                rn_util::st_bf4(mo + c, mix[j] * inv_norm * rn_util::ld_bf4(mlp_norm_w + c));
            }
        }
    }
}

#define DEFINE_MIX_ROUTE_PART_V15(NAME, IS_LOOP_V4)                                                \
kernel void NAME(                                                                                  \
    device const ushort* attn_proj      [[buffer(0)]],  device const ushort* attn_sconv_w [[buffer(1)]], \
    device ushort*       attn_conv_ring [[buffer(2)]],  device const ushort* blocks       [[buffer(3)]], \
    device const ushort* partial        [[buffer(4)]],  device const float*  mlp_query    [[buffer(5)]], \
    device const ushort* mlp_norm_w     [[buffer(6)]],  device ushort*       out_attn_conv[[buffer(7)]], \
    device ushort*       out_mlp_in     [[buffer(8)]],  device float*        out_dest_f32 [[buffer(9)]], \
    device const float*  msg_mlp        [[buffer(10)]], device ushort*       out_pair     [[buffer(11)]],\
    constant rn_util::RouterNormParams& p [[buffer(12)]],                                          \
    uint t_loc [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],      \
    uint lane  [[thread_index_in_simdgroup]],    uint sg  [[simdgroup_index_in_threadgroup]]) {    \
    (void)msg_mlp;                                                                                 \
    threadgroup float part[16 * 8];                                                                \
    threadgroup float red[8];                                                                      \
    mix_route_part_v15_impl<IS_LOOP_V4>(                                                           \
        attn_proj, attn_sconv_w, attn_conv_ring, blocks, partial, mlp_query, mlp_norm_w,           \
        out_attn_conv, out_mlp_in, out_dest_f32, out_pair, p, part, red, t_loc, tid, lane, sg);    \
}

DEFINE_MIX_ROUTE_PART_V15(ink_mix_route_part_v15_base, false)
DEFINE_MIX_ROUTE_PART_V15(ink_mix_route_part_v15_loop, true)

// ============================================================================

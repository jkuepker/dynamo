// shaders/attn_decode.metal
// Inkling-2-Mini Attention Decode & Verify (BF16 + Asymmetric WHT-128 KV + Tree/Chain Verify).
// Target: Metal 4.0 on Apple Silicon (M5 Max), compiled with -std=metal4.0 -fno-fast-math.
// All internal helpers live inside `namespace ad_util` to prevent symbol collisions.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace ad_util {

constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float INV_SQRT_128 = 0.08838834764831845f;
constant constexpr uint  K_SPLIT_EXACT = 256u;

struct AttnDecodeParams {
    uint  R;
    uint  H;
    uint  Hk;
    uint  Dh;
    uint  d_rel;
    uint  E_rel;
    uint  window;
    uint  ring_cap;
    uint  page_tokens;
    uint  conv_rr;
    uint  pos0;
    uint  flags;     // bit0: is_full_visit, bit1: open_verify, bit2: exact_rows,
                     // bit3: has_tree_mask, bit4: kv_is_ring, bit5: unused,
                     // bit6: has_hot_slab
    uint  kv_dtype;  // 0=BF16, 1=Q8_B32, 2=WHT_KQ8B16_VQ8B32, 3=WHT_KQ8B16_VQ4B32
    uint  nq_stride;
    uint  pkv_stride;
    uint  num_splits;
    uint  max_vis;
    uint  tau_floor;
    float qk_clip;
    float rel_clip;
    float eps;
    float src_eps;
    float scale;
    float cscale;
    float tau_alpha;
    uint  split_keys;
    uint  pad[2];
    uint  ancestor_mask[16];
    uint  pos_lane[16];
    uint  tree_parent[4];
};

inline int tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline void build_anc_depth_map(uint r, constant AttnDecodeParams& p,
                                thread uint& anc_dmask, thread ulong& anc_map) {
    const uint rmask = (p.R >= 16u) ? 0xFFFFu : ((1u << p.R) - 1u);
    uint m = (p.ancestor_mask[r] | (1u << r)) & rmask;
    uint dm = 0u;
    ulong mp = 0ul;
    while (m != 0u) {
        const uint j = ctz(m);
        m &= (m - 1u);
        if (p.pos_lane[j] >= p.pos0) {
            const uint d = p.pos_lane[j] - p.pos0;
            if (d < 16u) {
                dm |= (1u << d);
                mp |= (ulong(j & 0xFu) << (d * 4u));
            }
        }
    }
    anc_dmask = dm;
    anc_map   = mp;
}

inline void rg_pos_bounds(uint r0, uint nr, constant AttnDecodeParams& p,
                          thread uint& min_p, thread uint& max_p) {
    uint mn = p.pos_lane[r0], mx = mn;
    for (uint i = 1u; i < nr; ++i) {
        const uint pv = p.pos_lane[r0 + i];
        mn = min(mn, pv);
        mx = max(mx, pv);
    }
    min_p = mn;
    max_p = mx;
}

inline float bf2f(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline bfloat f2bf_t(float x) {
    return bfloat(x);
}

inline ushort f2bf_u(float x) {
    return as_type<ushort>(bfloat(x));
}

inline float4 ld_bf4(device const ushort* ptr) {
    const uint2 packed = *(device const uint2*)ptr;
    const bfloat4 bv = as_type<bfloat4>(packed);
    return float4(bv);
}

inline void st_bf4(device ushort* ptr, float4 v) {
    const bfloat4 bv = bfloat4(v);
    *(device uint2*)ptr = as_type<uint2>(bv);
}

// Fast in-register orthogonal WHT-128 (`H_128 / sqrt(128)`):
// 1 simdgroup owns 128 elements (lane owns d = lane*4 + 0..3).
inline float4 wht128_sg(float4 v, uint lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    for (uint off = 1u; off <= 16u; off <<= 1u) {
        const float p0 = simd_shuffle_xor(v[0], ushort(off));
        const float p1 = simd_shuffle_xor(v[1], ushort(off));
        const float p2 = simd_shuffle_xor(v[2], ushort(off));
        const float p3 = simd_shuffle_xor(v[3], ushort(off));
        if ((lane & off) != 0u) {
            v[0] = p0 - v[0];
            v[1] = p1 - v[1];
            v[2] = p2 - v[2];
            v[3] = p3 - v[3];
        } else {
            v[0] = v[0] + p0;
            v[1] = v[1] + p1;
            v[2] = v[2] + p2;
            v[3] = v[3] + p3;
        }
    }
    return v * INV_SQRT_128;
}

inline bool kv_uses_wht(uint kv_dtype) {
    return kv_dtype == 2u || kv_dtype == 3u;
}

inline bool key_is_in_hot_slab(uint key_pos, uint pos0, uint flags, uint kv_dtype) {
    if (kv_dtype == 0u || (flags & 64u) == 0u) return false;
    // Reserve 16 slots (64 - 48 = kRingMargin) in [pos0..pos0+15] for rollback-safe open_verify!
    return (key_pos < 4u) || (key_pos + 48u >= pos0);
}

inline ulong kv_row_index(uint pos, uint kvh, constant AttnDecodeParams& p,
                          device const int* page_table) {
    if ((p.flags & 1u) != 0u) {
        const uint pg_i = (p.page_tokens == 256u) ? (pos >> 8u) : (pos / p.page_tokens);
        const uint tok  = (p.page_tokens == 256u) ? (pos & 255u) : (pos % p.page_tokens);
        const uint pg   = uint(page_table[pg_i]);
        return (ulong(pg) * p.Hk + kvh) * p.page_tokens + tok;
    }
    return ulong(kvh) * p.ring_cap + (pos % p.ring_cap);
}

inline ulong fast_pg_row0(uint t0, uint kvh, constant AttnDecodeParams& p,
                          device const int* page_table) {
    const uint pg_i = (p.page_tokens == 256u) ? (t0 >> 8u) : (t0 / p.page_tokens);
    const uint tok  = (p.page_tokens == 256u) ? (t0 & 255u) : (t0 % p.page_tokens);
    return (ulong(uint(page_table[pg_i])) * p.Hk + kvh) * p.page_tokens + tok;
}

inline bool split_z_range(uint tgz, uint ngrid_z, uint n_tot,
                          thread uint& zc_beg, thread uint& zc_end, thread uint& n_active_tgs) {
    const uint nz = min(max(ngrid_z, 1u), n_tot);
    n_active_tgs = nz;
    if (tgz >= nz) {
        zc_beg = 0u;
        zc_end = 0u;
        return false;
    }
    if (n_tot <= nz || nz < 4u) {
        zc_beg = tgz;
        zc_end = tgz + 1u;
        return true;
    }
    const uint n_hist_tgs    = nz - 2u;
    const uint n_hist_chunks = n_tot - 2u;
    if (tgz < n_hist_tgs) {
        zc_beg = (tgz * n_hist_chunks) / n_hist_tgs;
        zc_end = ((tgz + 1u) * n_hist_chunks) / n_hist_tgs;
    } else if (tgz == n_hist_tgs) {
        zc_beg = n_tot - 2u;
        zc_end = n_tot - 1u;
    } else {
        zc_beg = n_tot - 1u;
        zc_end = n_tot;
    }
    return true;
}

inline ulong hot_row_offset(uint slot, uint is_v, uint kvh, uint Hk, uint Dh) {
    return (((ulong(slot) * 2u + is_v) * Hk + kvh) * Dh);
}

// Quantize & store 128-dim K/V head into Q8 (B=16 or B=32) or Q4 (B=32).
inline void quant_store_q8(float4 v, uint block_sz, ulong row_idx, uint Dh, uint lane,
                           device char* q_out, device half* s_out) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    // 4 lanes per 16-elem block (off 1,2); 8 lanes per 32-elem block (off 1,2,4).
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    if (block_sz == 32u) {
        amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    }
    const half hs = half(amax / 127.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    char4 q4;
    q4[0] = char(clamp(rint(v[0] * inv), -127.0f, 127.0f));
    q4[1] = char(clamp(rint(v[1] * inv), -127.0f, 127.0f));
    q4[2] = char(clamp(rint(v[2] * inv), -127.0f, 127.0f));
    q4[3] = char(clamp(rint(v[3] * inv), -127.0f, 127.0f));
    *(device char4*)(q_out + row_idx * Dh + lane * 4u) = q4;
    const uint lanes_per_blk = block_sz >> 2u;
    if ((lane & (lanes_per_blk - 1u)) == 0u) {
        const uint b = (lane * 4u) / block_sz;
        const uint num_b = Dh / block_sz;
        s_out[row_idx * num_b + b] = hs;
    }
}

inline void quant_store_v_q4(float4 v, ulong row_idx, uint Dh, uint lane,
                             device uchar* q_out, device half* s_out) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    const half hs = half(amax / 7.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    const int n0 = int(clamp(rint(v[0] * inv), -8.0f, 7.0f)) + 8;
    const int n1 = int(clamp(rint(v[1] * inv), -8.0f, 7.0f)) + 8;
    const int n2 = int(clamp(rint(v[2] * inv), -8.0f, 7.0f)) + 8;
    const int n3 = int(clamp(rint(v[3] * inv), -8.0f, 7.0f)) + 8;
    uchar2 packed;
    packed[0] = uchar((n0 & 15) | ((n1 & 15) << 4));
    packed[1] = uchar((n2 & 15) | ((n3 & 15) << 4));
    *(device uchar2*)(q_out + row_idx * (Dh >> 1u) + lane * 2u) = packed;
    if ((lane & 7u) == 0u) {
        s_out[row_idx * (Dh >> 5u) + (lane >> 3u)] = hs;
    }
}

inline char4 quant_pack_q8(float4 v, uint block_sz, thread half& out_hs) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    if (block_sz == 32u) {
        amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    }
    const half hs = half(amax / 127.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    out_hs = hs;
    char4 q4;
    q4[0] = char(clamp(rint(v[0] * inv), -127.0f, 127.0f));
    q4[1] = char(clamp(rint(v[1] * inv), -127.0f, 127.0f));
    q4[2] = char(clamp(rint(v[2] * inv), -127.0f, 127.0f));
    q4[3] = char(clamp(rint(v[3] * inv), -127.0f, 127.0f));
    return q4;
}

inline ushort quant_pack_v_q4(float4 v, thread half& out_hs) {
    float amax = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(2)));
    amax = max(amax, simd_shuffle_xor(amax, ushort(4)));
    const half hs = half(amax / 7.0f);
    const float fs = float(hs);
    const float inv = (fs > 0.0f) ? (1.0f / fs) : 0.0f;
    out_hs = hs;
    const int n0 = int(clamp(rint(v[0] * inv), -8.0f, 7.0f)) + 8;
    const int n1 = int(clamp(rint(v[1] * inv), -8.0f, 7.0f)) + 8;
    const int n2 = int(clamp(rint(v[2] * inv), -8.0f, 7.0f)) + 8;
    const int n3 = int(clamp(rint(v[3] * inv), -8.0f, 7.0f)) + 8;
    uchar2 packed;
    packed[0] = uchar((n0 & 15) | ((n1 & 15) << 4));
    packed[1] = uchar((n2 & 15) | ((n3 & 15) << 4));
    return as_type<ushort>(packed);
}

// Load K and V vectors (4 dims/lane) for committed key position `pos`.
// Sets `out_is_wht` = true iff K came from a WHT-rotated quantized block.
inline void load_committed_kv(uint pos, uint kvh, uint lane,
                              constant AttnDecodeParams& p,
                              device const ushort* kv_cache_k,
                              device const ushort* kv_cache_v,
                              device const half*   kv_scales_k,
                              device const half*   kv_scales_v,
                              device const ushort* kv_hot_bf16,
                              device const int*    page_table,
                              thread float4& out_k,
                              thread float4& out_v,
                              thread bool& out_is_wht) {
    const uint d4 = lane * 4u;
    if (p.kv_dtype == 0u) {
        const ulong row = kv_row_index(pos, kvh, p, page_table);
        out_k = ld_bf4(kv_cache_k + row * p.Dh + d4);
        out_v = ld_bf4(kv_cache_v + row * p.Dh + d4);
        out_is_wht = false;
        return;
    }
    if (key_is_in_hot_slab(pos, p.pos0, p.flags, p.kv_dtype)) {
        const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
        out_k = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4);
        out_v = ld_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4);
        out_is_wht = false;
        return;
    }
    const ulong row = kv_row_index(pos, kvh, p, page_table);
    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb  = p.Dh / k_bsz;
    const float sk   = float(kv_scales_k[row * k_nb + d4 / k_bsz]);
    const char4 kq   = *(device const char4*)((device const char*)kv_cache_k + row * p.Dh + d4);
    out_k = float4(kq) * sk;
    out_is_wht = kv_uses_wht(p.kv_dtype);

    const uint v_nb  = p.Dh >> 5u;
    const float sv   = float(kv_scales_v[row * v_nb + (d4 >> 5u)]);
    if (p.kv_dtype == 3u) {
        const uchar2 vp = *(device const uchar2*)((device const uchar*)kv_cache_v + row * (p.Dh >> 1u) + lane * 2u);
        out_v[0] = float(int(vp[0] & 15u) - 8) * sv;
        out_v[1] = float(int(vp[0] >> 4u)  - 8) * sv;
        out_v[2] = float(int(vp[1] & 15u) - 8) * sv;
        out_v[3] = float(int(vp[1] >> 4u)  - 8) * sv;
    } else {
        const char4 vq = *(device const char4*)((device const char*)kv_cache_v + row * p.Dh + d4);
        out_v = float4(vq) * sv;
    }
}

// Find lane index in [0..R-1] for causal predecessor at `target_pos >= pos0` using `ancestor_mask[r]`.
inline int find_tree_lane(uint target_pos, uint amask, constant AttnDecodeParams& p) {
    if ((p.flags & 8u) == 0u) {
        const uint j = target_pos - p.pos0;
        return (j < p.R && ((amask >> j) & 1u) != 0u) ? int(j) : -1;
    }
    uint m = amask;
    while (m != 0u) {
        const uint j = ctz(m);
        m &= (m - 1u);
        if (j < p.R && p.pos_lane[j] == target_pos) return int(j);
    }
    return -1;
}

} // namespace ad_util

// Compute K/V conv, K L2 clip, V unit RMS, Q/R scale+clip+tau, optional WHT(Q), BIAS_PRE rel,
// and K/V/conv_ring stores for 1 row `r` and all heads `h`.
// Grid: (H, R, 1), TG: 32 threads (1 simdgroup).
kernel void ink_decode_prologue(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* k_raw        [[buffer(2)]],
    device const ushort* v_raw        [[buffer(3)]],
    device const ushort* k_taps       [[buffer(4)]],
    device const ushort* v_taps       [[buffer(5)]],
    device const ushort* q_l2_scale   [[buffer(6)]],
    device const ushort* rel_l2_scale [[buffer(7)]],
    device const ushort* rel_proj_t   [[buffer(8)]],
    device const ushort* k_sconv_w    [[buffer(9)]],
    device const ushort* v_sconv_w    [[buffer(10)]],
    device ushort*       conv_ring_k  [[buffer(11)]],
    device ushort*       conv_ring_v  [[buffer(12)]],
    device ushort*       kv_cache_k   [[buffer(13)]],
    device ushort*       kv_cache_v   [[buffer(14)]],
    device half*         kv_scales_k  [[buffer(15)]],
    device half*         kv_scales_v  [[buffer(16)]],
    device ushort*       kv_hot_bf16  [[buffer(17)]],
    device const int*    page_table   [[buffer(18)]],
    device ushort*       out_q        [[buffer(19)]],
    device float*        out_qwht     [[buffer(20)]],
    device ushort*       out_k_proc   [[buffer(21)]],
    device ushort*       out_v_proc   [[buffer(22)]],
    device ushort*       out_rel      [[buffer(23)]],
    constant ad_util::AttnDecodeParams& p [[buffer(24)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
    using namespace ad_util;
    const uint lane = tid2.x;
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.H || r >= p.R) return;

    const uint pos_r = p.pos_lane[r];
    const uint amask_r = p.ancestor_mask[r];
    const bool is_full = (p.flags & 1u) != 0u;
    const bool open_verify = (p.flags & 2u) != 0u;
    const bool has_tree = (p.flags & 8u) != 0u;
    const uint d4 = lane * 4u;

    // 1. CONV_PRE: If h < Hk, compute K/V conv, clip/norm, KV write, and ring write.
    if (h < p.Hk) {
        const uint kvh = h;
        const uint kv_c = p.Hk * p.Dh;
        const uint kvh_off = kvh * p.Dh + d4;
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(r) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        int tcur = int(r);
        for (uint l = 0u; l < 4u; ++l) {
            float4 xk = float4(0.0f);
            float4 xv = float4(0.0f);
            if (has_tree) {
                if (tcur >= 0) {
                    xk = ld_bf4(k_raw + ulong(uint(tcur)) * p.pkv_stride + kvh_off);
                    xv = ld_bf4(v_raw + ulong(uint(tcur)) * p.pkv_stride + kvh_off);
                } else {
                    const int qp = int(p.pos0) + tcur;
                    if (qp >= 0) {
                        const uint rp = uint(qp) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    }
                }
                tcur = tree_step_prev(p.tree_parent, tcur);
            } else {
                const int src_p = int(pos_r) - int(l);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const int j = find_tree_lane(uint(src_p), amask_r, p);
                        if (j >= 0) {
                            xk = ld_bf4(k_raw + ulong(j) * p.pkv_stride + kvh_off);
                            xv = ld_bf4(v_raw + ulong(j) * p.pkv_stride + kvh_off);
                        }
                    }
                }
            }
            if (l == 0u) {
                xk_cur = xk;
                xv_cur = xv;
                k_sum += xk;
                v_sum += xv;
            }
            const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
            const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
            k_sum = fma(wk, xk, k_sum);
            v_sum = fma(wv, xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));

        // K L2 clip (no learned gamma) -> round to BF16
        const float k_ss = simd_sum(dot(kc, kc));
        const float k_mul = min(p.qk_clip / (precise::sqrt(k_ss) + p.src_eps), 1.0f);
        const float4 k_fin = float4(bfloat4(kc * k_mul));

        // V unit RMS (no learned gamma) -> round to BF16
        const float v_ss = simd_sum(dot(vc, vc));
        const float v_inv = precise::rsqrt(v_ss * (1.0f / float(p.Dh)) + p.eps);
        const float4 v_fin = float4(bfloat4(vc * v_inv));

        // Candidate BF16 slab [R, Hk, Dh] for verify & fast decode
        const ulong cand_off = (ulong(r) * p.Hk + kvh) * p.Dh + d4;
        st_bf4(out_k_proc + cand_off, k_fin);
        st_bf4(out_v_proc + cand_off, v_fin);

        (void)open_verify;
        const uint pj = p.pos0 + r;
        {
            if (p.kv_dtype == 0u) {
                const ulong row = kv_row_index(pj, kvh, p, page_table);
                st_bf4(kv_cache_k + row * p.Dh + d4, k_fin);
                st_bf4(kv_cache_v + row * p.Dh + d4, v_fin);
            } else {
                const ulong row = kv_row_index(pj, kvh, p, page_table);
                if (kv_uses_wht(p.kv_dtype)) {
                    const float4 kw = wht128_sg(k_fin, lane);
                    quant_store_q8(kw, 16u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
                } else {
                    quant_store_q8(k_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
                }
                if (p.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, p.Dh, lane, (device uchar*)kv_cache_v, kv_scales_v);
                } else {
                    quant_store_q8(v_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_v, kv_scales_v);
                }
                if ((p.flags & 64u) != 0u) {
                    const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                    st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4, k_fin);
                    st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4, v_fin);
                }
            }
            {
                const uint rp = pj % p.conv_rr;
                st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
                st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
            }
        }
    }

    // 2. Q scale + L2 clip + log-pos tau
    const ulong q_in_off = ulong(r) * p.nq_stride + h * p.Dh + d4;
    const float4 q_raw4 = ld_bf4(q_raw + q_in_off);
    const float4 q_sc4  = ld_bf4(q_l2_scale + h * p.Dh + d4);
    const float4 qs4 = q_raw4 * q_sc4;
    const float q_ss = simd_sum(dot(qs4, qs4));
    const float q_mul = min(p.qk_clip / (precise::sqrt(q_ss) + p.src_eps), 1.0f);
    float4 q_fin = float4(bfloat4(qs4 * q_mul));

    // 3. R scale + L2 clip (lanes 0..15 hold d_rel=16)
    const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    const ulong r_in_off = ulong(r) * r_stride + h * p.d_rel;
    float r_el = 0.0f;
    if (lane < p.d_rel) {
        const float rr = bf2f(r_raw[r_in_off + lane]);
        const float rs = bf2f(rel_l2_scale[h * p.d_rel + lane]);
        r_el = rr * rs;
    }
    const float r_ss = simd_sum(r_el * r_el);
    const float r_mul = min(p.rel_clip / (precise::sqrt(r_ss) + p.src_eps), 1.0f);
    float r_fin = float(bfloat(r_el * r_mul));

    // Log-pos tau scaling (full visits only; rounded AFTER clip, then AFTER *tau!)
    float tau = 1.0f;
    if (is_full && p.tau_floor > 0u) {
        const float ratio = float(pos_r + 1u) / float(p.tau_floor);
        if (ratio > 1.0f) {
            tau = 1.0f + p.tau_alpha * precise::log(ratio);
            q_fin = float4(bfloat4(q_fin * tau));
            r_fin = float(bfloat(r_fin * tau));
        }
    }

    const ulong q_out_off = (ulong(r) * p.H + h) * p.Dh + d4;
    st_bf4(out_q + q_out_off, q_fin);

    if (kv_uses_wht(p.kv_dtype)) {
        const float4 qw = wht128_sg(q_fin, lane);
        *(device float4*)(out_qwht + q_out_off) = qw;
    }

    // 4. BIAS_PRE: precompute rel[r, h, 0..E_rel-1] = r @ rel_proj_t^T (`rel_proj_t` is [E_rel, 16])
    float rv[16];
    for (uint j = 0u; j < 16u; ++j) {
        rv[j] = simd_shuffle(r_fin, ushort(j));
    }
    device ushort* rel_dst = out_rel + (ulong(r) * p.H + h) * p.E_rel;
    for (uint d = lane; d < p.E_rel; d += 32u) {
        device const ushort* rp = rel_proj_t + ulong(d) * p.d_rel;
        float acc = 0.0f;
        for (uint j = 0u; j < p.d_rel; ++j) {
            acc = fma(rv[j], bf2f(rp[j]), acc);
        }
        rel_dst[d] = f2bf_u(acc);
    }
}

namespace ad_util {
// Helper: load transformed key & value vector for arbitrary key `j` (committed or candidate).
inline bool load_any_kv_row(uint key_id, uint key_pos, bool is_cand,
                            uint kvh, uint lane,
                            constant AttnDecodeParams& p,
                            device const ushort* kv_cache_k,
                            device const ushort* kv_cache_v,
                            device const half*   kv_scales_k,
                            device const half*   kv_scales_v,
                            device const ushort* kv_hot_bf16,
                            device const int*    page_table,
                            device const ushort* k_proc,
                            device const ushort* v_proc,
                            thread float4& out_k,
                            thread float4& out_v,
                            thread bool& out_is_wht) {
    if (is_cand) {
        const ulong off = (ulong(key_id) * p.Hk + kvh) * p.Dh + lane * 4u;
        out_k = ld_bf4(k_proc + off);
        out_v = ld_bf4(v_proc + off);
        out_is_wht = false;
        return true;
    }
    load_committed_kv(key_pos, kvh, lane, p, kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                      kv_hot_bf16, page_table, out_k, out_v, out_is_wht);
    return true;
}
} // namespace ad_util

// Strict G0 rows-exact attention split stage (`exact_rows = true`):
// Split assignment `(lo, hi, sp, sg, step)` depends ONLY on `(pos_lane[r], window)`,
// NEVER on `pos0` or `R`!
// Grid: (H, num_splits, R), TG: 128 threads (4 simdgroups).
kernel void ink_attn_exact_s1(
    device const ushort* q_proc      [[buffer(0)]],
    device const float*  q_wht       [[buffer(1)]],
    device const ushort* rel_buf     [[buffer(2)]],
    device const ushort* kv_cache_k  [[buffer(3)]],
    device const ushort* kv_cache_v  [[buffer(4)]],
    device const half*   kv_scales_k [[buffer(5)]],
    device const half*   kv_scales_v [[buffer(6)]],
    device const ushort* kv_hot_bf16 [[buffer(7)]],
    device const int*    page_table  [[buffer(8)]],
    device const ushort* k_proc      [[buffer(9)]],
    device const ushort* v_proc      [[buffer(10)]],
    device float2*       split_ml    [[buffer(11)]], // [R, H, num_splits] (m, l)
    device float*        split_acc   [[buffer(12)]], // [R, H, num_splits, Dh]
    constant ad_util::AttnDecodeParams& p [[buffer(13)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    const uint h = tg.x;
    const uint sp = tg.y;
    const uint r = tg.z;
    if (h >= p.H || r >= p.R || sp >= p.num_splits) return;

    const uint G = p.H / p.Hk;
    const uint kvh = h / G;
    const uint pos = p.pos_lane[r];
    const uint amask = p.ancestor_mask[r];
    const bool is_full = (p.flags & 1u) != 0u;
    const uint lo = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint hi = pos + 1u;
    const uint sp_lo = lo + sp * K_SPLIT_EXACT;
    const uint sp_hi = min(hi, sp_lo + K_SPLIT_EXACT);

    const ulong out_ml_idx = (ulong(r) * p.H + h) * p.num_splits + sp;
    const ulong out_acc_off = out_ml_idx * p.Dh + lane * 4u;

    threadgroup float  tg_m[4];
    threadgroup float  tg_l[4];
    threadgroup float  tg_acc[4][128];

    if (sp_lo >= hi) {
        if (tid3.x == 0u) split_ml[out_ml_idx] = float2(-INFINITY, 0.0f);
        return;
    }

    const ulong q_off = (ulong(r) * p.H + h) * p.Dh + lane * 4u;
    const float q_sc = p.scale * LOG2E;
    const float4 q_raw_s = ld_bf4(q_proc + q_off) * q_sc;
    const float4 q_wht_s = kv_uses_wht(p.kv_dtype) ? (*(device const float4*)(q_wht + q_off) * q_sc) : q_raw_s;
    device const ushort* rel_row = rel_buf + (ulong(r) * p.H + h) * p.E_rel;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 acc_sg = float4(0.0f);

    const uint sg_lo = sp_lo + sg * 64u;
    const uint sg_hi = min(sp_hi, sg_lo + 64u);

    for (uint j = sg_lo; j < sg_hi; ++j) {
        const bool is_cand = (j >= p.pos0);
        int cand_lane = 0;
        if (is_cand) {
            cand_lane = find_tree_lane(j, amask, p);
            if (cand_lane < 0) continue;
        }
        float4 k4, v4;
        bool use_wht = false;
        load_any_kv_row(uint(cand_lane), j, is_cand, kvh, lane, p,
                        kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                        kv_hot_bf16, page_table, k_proc, v_proc, k4, v4, use_wht);
        const float4 q4 = use_wht ? q_wht_s : q_raw_s;
        float score = simd_sum(dot(q4, k4));
        const uint dist = pos - j;
        if (dist < p.E_rel) {
            score += bf2f(rel_row[dist]) * LOG2E;
        }
        if (score > m_sg) {
            const float fac = (m_sg == -INFINITY) ? 0.0f : precise::exp2(m_sg - score);
            l_sg *= fac;
            acc_sg *= fac;
            m_sg = score;
        }
        const float w = precise::exp2(score - m_sg);
        l_sg += w;
        acc_sg = fma(float4(w), v4, acc_sg);
    }

    if (lane == 0u) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    *(threadgroup float4*)(&tg_acc[sg][lane * 4u]) = acc_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_tot = -INFINITY;
        float l_tot = 0.0f;
        float4 a_tot = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            const float ls = tg_l[s];
            if (ls <= 0.0f) continue;
            const float ms = tg_m[s];
            const float4 as4 = *(threadgroup float4*)(&tg_acc[s][lane * 4u]);
            if (l_tot <= 0.0f) {
                m_tot = ms;
                l_tot = ls;
                a_tot = as4;
            } else {
                const float mn = max(m_tot, ms);
                const float fa = precise::exp2(m_tot - mn);
                const float fb = precise::exp2(ms - mn);
                l_tot = l_tot * fa + ls * fb;
                a_tot = a_tot * fa + as4 * fb;
                m_tot = mn;
            }
        }
        if (lane == 0u) split_ml[out_ml_idx] = float2(m_tot, l_tot);
        *(device float4*)(split_acc + out_acc_off) = a_tot;
    }
}

// Merge splits strictly left-to-right (0..S-1), then apply sink & sigmoid(gate).
// Also serves as the combine stage for fast `ink_attn_gqa_splitk` & `ink_attn_gqa_nax`!
// Grid: (H, R, 1), TG: 32 threads (1 simdgroup).
kernel void ink_attn_exact_comb(
    device const float2* split_ml  [[buffer(0)]],
    device const float*  split_acc [[buffer(1)]],
    device const ushort* sink      [[buffer(2)]],
    device const ushort* gate      [[buffer(3)]],
    device ushort*       out_gated [[buffer(4)]],
    constant ad_util::AttnDecodeParams& p [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
    using namespace ad_util;
    const uint h = tg.x;
    const uint r = tg.y;
    const uint lane = tid2.x;
    if (h >= p.H || r >= p.R) return;

    uint num_sp = p.num_splits;
    if ((p.flags & 4u) != 0u) {
        const uint pos = p.pos_lane[r];
        const bool is_full = (p.flags & 1u) != 0u;
        const uint lo = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
        const uint n_vis = pos - lo + 1u;
        num_sp = min(p.num_splits, (n_vis + K_SPLIT_EXACT - 1u) / K_SPLIT_EXACT);
    }

    const ulong base_ml = (ulong(r) * p.H + h) * p.num_splits;
    float m_tot = -INFINITY;
    float l_tot = 0.0f;
    float4 a_tot = float4(0.0f);

    for (uint sp = 0u; sp < num_sp; ++sp) {
        const float2 ml = split_ml[base_ml + sp];
        if (ml.y <= 0.0f) continue;
        const float4 as4 = *(device const float4*)(split_acc + (base_ml + sp) * p.Dh + lane * 4u);
        if (l_tot <= 0.0f) {
            m_tot = ml.x;
            l_tot = ml.y;
            a_tot = as4;
        } else {
            const float mn = max(m_tot, ml.x);
            const float fa = precise::exp2(m_tot - mn);
            const float fb = precise::exp2(ml.x - mn);
            l_tot = l_tot * fa + ml.y * fb;
            a_tot = a_tot * fa + as4 * fb;
            m_tot = mn;
        }
    }

    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    const float sink_s = bf2f(sink[ulong(r) * sink_stride + h]) * LOG2E;
    float4 o4 = float4(0.0f);
    if (l_tot > 0.0f) {
        const float mn = max(m_tot, sink_s);
        const float s_kv = precise::exp2(m_tot - mn);
        const float s_sn = precise::exp2(sink_s - mn);
        o4 = (a_tot * s_kv) / (l_tot * s_kv + s_sn);
    }
    const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + h * p.Dh + lane * 4u);
    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
    st_bf4(out_gated + (ulong(r) * p.H + h) * p.Dh + lane * 4u, o4 * sig);
}

// Fast KV-Sharing GQA Split-K Decode / Verify (`exact_rows = false`):
// Shares each [BK=16, Dh=128] K/V tile ONCE across ALL `3 * R` queries of a KV head!
// Also processes candidate tokens `[0..R-1]` directly from `k_proc`/`v_proc` in split 0
// with full `ancestor_mask[16]` tree/chain causality and `pos_lane[16]` distances!
// Grid: (Hk, num_splits, 1), TG: 128 threads (4 simdgroups).
kernel void ink_attn_gqa_splitk(
    device const ushort* q_proc      [[buffer(0)]],
    device const float*  q_wht       [[buffer(1)]],
    device const ushort* rel_buf     [[buffer(2)]],
    device const ushort* kv_cache_k  [[buffer(3)]],
    device const ushort* kv_cache_v  [[buffer(4)]],
    device const half*   kv_scales_k [[buffer(5)]],
    device const half*   kv_scales_v [[buffer(6)]],
    device const ushort* kv_hot_bf16 [[buffer(7)]],
    device const int*    page_table  [[buffer(8)]],
    device const ushort* k_proc      [[buffer(9)]],
    device const ushort* v_proc      [[buffer(10)]],
    device float2*       split_ml    [[buffer(11)]],
    device float*        split_acc   [[buffer(12)]],
    constant ad_util::AttnDecodeParams& p [[buffer(13)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    const uint kvh = tg.x;
    const uint sp  = tg.y;
    const uint tid = tid2.x;
    if (kvh >= p.Hk || sp >= p.num_splits) return;

    const uint G = p.H / p.Hk;
    const uint Q_M = G * p.R; // <= 48
    const bool is_full = (p.flags & 1u) != 0u;
    const float q_sc = p.scale * LOG2E;

    // Global committed history range visible to at least one query row in [0..R-1].
    uint k_min = p.pos0;
    for (uint r = 0u; r < p.R; ++r) {
        const uint pr = p.pos_lane[r];
        const uint lor = (is_full || pr + 1u <= p.window) ? 0u : (pr + 1u - p.window);
        k_min = min(k_min, lor);
    }
    const uint n_comm = (p.pos0 > k_min) ? (p.pos0 - k_min) : 0u;
    const uint per_sp = (n_comm == 0u) ? 0u : (((n_comm + p.num_splits - 1u) / p.num_splits + 15u) & ~15u);
    const uint sp_lo = k_min + sp * per_sp;
    const uint sp_hi = min(p.pos0, sp_lo + per_sp);

    // Collaborative [BK=16, 128+4] K/V staging buffer + metadata in TG SRAM (~9 KB).
    threadgroup float tile_tg[16][132];
    threadgroup uint  wht_flag_tg[16];
    threadgroup uint  pos_tg[16];

    // Partition `Q_M` queries across 4 simdgroups (at most 12 queries/sg, <= 4 for R<=5).
    for (uint q_chunk = 0u; q_chunk < Q_M; q_chunk += 16u) {
        // Assign query index `q_idx = q_chunk + sg + 4u * m`
        uint  q_idx[4];
        uint  q_pos[4];
        uint  q_lo[4];
        uint  q_mask[4];
        bool  q_live[4];
        float4 q_raw[4];
        float4 q_wht_v[4];
        float m_st[4];
        float l_st[4];
        float4 a_st[4];

        for (uint m = 0u; m < 4u; ++m) {
            const uint idx = q_chunk + sg + 4u * m;
            q_idx[m] = idx;
            q_live[m] = (idx < Q_M) && (q_chunk + 4u * m + sg < min(q_chunk + 16u, Q_M));
            if (q_live[m]) {
                const uint r = idx / G;
                const uint g = idx % G;
                const uint h = kvh * G + g;
                q_pos[m] = p.pos_lane[r];
                q_mask[m] = p.ancestor_mask[r];
                q_lo[m] = (is_full || q_pos[m] + 1u <= p.window) ? 0u : (q_pos[m] + 1u - p.window);
                const ulong qoff = (ulong(r) * p.H + h) * p.Dh + lane * 4u;
                q_raw[m] = ld_bf4(q_proc + qoff) * q_sc;
                q_wht_v[m] = kv_uses_wht(p.kv_dtype) ? (*(device const float4*)(q_wht + qoff) * q_sc) : q_raw[m];
            } else {
                q_pos[m] = 0u; q_mask[m] = 0u; q_lo[m] = 0u;
                q_raw[m] = float4(0.0f); q_wht_v[m] = float4(0.0f);
            }
            m_st[m] = -INFINITY;
            l_st[m] = 0.0f;
            a_st[m] = float4(0.0f);
        }

        // Phase A: Stream committed prefix [sp_lo .. sp_hi) in tiles of BK = 16.
        for (uint base = sp_lo; base < sp_hi; base += 16u) {
            const uint n_valid = min(16u, sp_hi - base);
            // 128 threads load 16 keys x 32 vec4/key -> 4 threads? Even cleaner: 4 tiles of 4 keys each -> tid / 32 = k_row_in_chunk!
            // 128 threads = 4 warps, each warp loads `4` rows of [128] (4 elements/lane)!
            for (uint step = 0u; step < 4u; ++step) {
                const uint tk = sg + 4u * step;
                if (tk < n_valid) {
                    const uint kpos = base + tk;
                    float4 k4, v4;
                    bool is_w = false;
                    load_committed_kv(kpos, kvh, lane, p, kv_cache_k, kv_cache_v,
                                      kv_scales_k, kv_scales_v, kv_hot_bf16, page_table,
                                      k4, v4, is_w);
                    *(threadgroup float4*)(&tile_tg[tk][lane * 4u]) = k4;
                    if (lane == 0u) {
                        pos_tg[tk] = kpos;
                        wht_flag_tg[tk] = is_w ? 1u : 0u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute Q*K scores across the n_valid keys (4 elements/lane reduction!)
            float scores[4][16];
            for (uint tk = 0u; tk < n_valid; ++tk) {
                const float4 k4 = *(threadgroup float4*)(&tile_tg[tk][lane * 4u]);
                const bool use_w = (wht_flag_tg[tk] != 0u);
                const uint kpos = pos_tg[tk];
                for (uint m = 0u; m < 4u; ++m) {
                    if (!q_live[m]) { scores[m][tk] = -INFINITY; continue; }
                    const float4 q4 = use_w ? q_wht_v[m] : q_raw[m];
                    float sc = simd_sum(dot(q4, k4));
                    const bool vis = (kpos >= q_lo[m]) && (kpos <= q_pos[m]);
                    if (vis) {
                        const uint dist = q_pos[m] - kpos;
                        if (dist < p.E_rel) {
                            const uint r = q_idx[m] / G;
                            const uint h = kvh * G + (q_idx[m] % G);
                            sc += bf2f(rel_buf[(ulong(r) * p.H + h) * p.E_rel + dist]) * LOG2E;
                        }
                        scores[m][tk] = sc;
                    } else {
                        scores[m][tk] = -INFINITY;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Load V tile [n_valid, 128] into the SAME tile_tg SRAM!
            for (uint step = 0u; step < 4u; ++step) {
                const uint tk = sg + 4u * step;
                if (tk < n_valid) {
                    const uint kpos = base + tk;
                    float4 k4_unused, v4;
                    bool is_w = false;
                    load_committed_kv(kpos, kvh, lane, p, kv_cache_k, kv_cache_v,
                                      kv_scales_k, kv_scales_v, kv_hot_bf16, page_table,
                                      k4_unused, v4, is_w);
                    *(threadgroup float4*)(&tile_tg[tk][lane * 4u]) = v4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Online softmax update per query m=0..3
            for (uint m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                float mx = -INFINITY;
                for (uint tk = 0u; tk < n_valid; ++tk) mx = max(mx, scores[m][tk]);
                if (mx == -INFINITY) continue;
                const float mn = max(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m] *= fac;
                m_st[m] = mn;
                for (uint tk = 0u; tk < n_valid; ++tk) {
                    const float sc = scores[m][tk];
                    if (sc == -INFINITY) continue;
                    const float w = precise::exp2(sc - mn);
                    l_st[m] += w;
                    const float4 v4 = *(threadgroup float4*)(&tile_tg[tk][lane * 4u]);
                    a_st[m] = fma(float4(w), v4, a_st[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase B: Split 0 ALSO processes candidate rows [0..R-1] directly from k_proc/v_proc!
        if (sp == 0u && p.R > 0u) {
            for (uint step = 0u; step < 4u; ++step) {
                const uint cj = sg + 4u * step;
                if (cj < p.R) {
                    const float4 k4 = ld_bf4(k_proc + (ulong(cj) * p.Hk + kvh) * p.Dh + lane * 4u);
                    *(threadgroup float4*)(&tile_tg[cj][lane * 4u]) = k4;
                    if (lane == 0u) pos_tg[cj] = p.pos_lane[cj];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float scores[4][16];
            for (uint cj = 0u; cj < p.R; ++cj) {
                const float4 k4 = *(threadgroup float4*)(&tile_tg[cj][lane * 4u]);
                const uint kpos = pos_tg[cj];
                for (uint m = 0u; m < 4u; ++m) {
                    if (!q_live[m]) { scores[m][cj] = -INFINITY; continue; }
                    float sc = simd_sum(dot(q_raw[m], k4));
                    const bool is_anc = ((q_mask[m] >> cj) & 1u) != 0u;
                    const bool vis = is_anc && (kpos >= q_lo[m]) && (kpos <= q_pos[m]);
                    if (vis) {
                        const uint dist = q_pos[m] - kpos;
                        if (dist < p.E_rel) {
                            const uint r = q_idx[m] / G;
                            const uint h = kvh * G + (q_idx[m] % G);
                            sc += bf2f(rel_buf[(ulong(r) * p.H + h) * p.E_rel + dist]) * LOG2E;
                        }
                        scores[m][cj] = sc;
                    } else {
                        scores[m][cj] = -INFINITY;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint step = 0u; step < 4u; ++step) {
                const uint cj = sg + 4u * step;
                if (cj < p.R) {
                    const float4 v4 = ld_bf4(v_proc + (ulong(cj) * p.Hk + kvh) * p.Dh + lane * 4u);
                    *(threadgroup float4*)(&tile_tg[cj][lane * 4u]) = v4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint m = 0u; m < 4u; ++m) {
                if (!q_live[m]) continue;
                float mx = -INFINITY;
                for (uint cj = 0u; cj < p.R; ++cj) mx = max(mx, scores[m][cj]);
                if (mx == -INFINITY) continue;
                const float mn = max(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                l_st[m] *= fac;
                a_st[m] *= fac;
                m_st[m] = mn;
                for (uint cj = 0u; cj < p.R; ++cj) {
                    const float sc = scores[m][cj];
                    if (sc == -INFINITY) continue;
                    const float w = precise::exp2(sc - mn);
                    l_st[m] += w;
                    const float4 v4 = *(threadgroup float4*)(&tile_tg[cj][lane * 4u]);
                    a_st[m] = fma(float4(w), v4, a_st[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write partial (m, l, acc) to split_ml / split_acc
        for (uint m = 0u; m < 4u; ++m) {
            if (!q_live[m]) continue;
            const uint r = q_idx[m] / G;
            const uint h = kvh * G + (q_idx[m] % G);
            const ulong idx_ml = (ulong(r) * p.H + h) * p.num_splits + sp;
            if (lane == 0u) split_ml[idx_ml] = float2(m_st[m], l_st[m]);
            *(device float4*)(split_acc + idx_ml * p.Dh + lane * 4u) = a_st[m];
        }
    }
    (void)tid;
}

// NAX Verify / Batch Decode (`R >= 6`, `18..48` queries per KV head):
// Packs all `3 * R` queries per KV head into up to 3 simdgroups of 16x32x16 NAX matmul2d!
// Grid: (Hk, num_splits, 1), TG: 128 threads (4 simdgroups).
// sg 0..2 each own 16 query rows (`0..15`, `16..31`, `32..47`); all 4 sgs load [32, 128] K/V tiles!
kernel void ink_attn_gqa_nax(
    device const ushort* q_proc      [[buffer(0)]],
    device const float*  q_wht       [[buffer(1)]],
    device const ushort* rel_buf     [[buffer(2)]],
    device const ushort* kv_cache_k  [[buffer(3)]],
    device const ushort* kv_cache_v  [[buffer(4)]],
    device const half*   kv_scales_k [[buffer(5)]],
    device const half*   kv_scales_v [[buffer(6)]],
    device const ushort* kv_hot_bf16 [[buffer(7)]],
    device const int*    page_table  [[buffer(8)]],
    device const ushort* k_proc      [[buffer(9)]],
    device const ushort* v_proc      [[buffer(10)]],
    device float2*       split_ml    [[buffer(11)]],
    device float*        split_acc   [[buffer(12)]],
    constant ad_util::AttnDecodeParams& p [[buffer(13)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    const uint kvh = tg.x;
    const uint sp  = tg.y;
    const uint tid = tid2.x;
    if (kvh >= p.Hk || sp >= p.num_splits) return;

    const uint G = p.H / p.Hk;
    const uint Q_M = G * p.R;
    const bool is_full = (p.flags & 1u) != 0u;
    const float q_sc = p.scale * LOG2E;

    uint k_min = p.pos0;
    for (uint r = 0u; r < p.R; ++r) {
        const uint pr = p.pos_lane[r];
        const uint lor = (is_full || pr + 1u <= p.window) ? 0u : (pr + 1u - p.window);
        k_min = min(k_min, lor);
    }
    const uint n_comm = (p.pos0 > k_min) ? (p.pos0 - k_min) : 0u;
    const uint per_sp = (n_comm == 0u) ? 0u : (((n_comm + p.num_splits - 1u) / p.num_splits + 31u) & ~31u);
    const uint sp_lo = k_min + sp * per_sp;
    const uint sp_hi = min(p.pos0, sp_lo + per_sp);

    // Collaborative [BK=32, 128] K/V staging in TG SRAM (`32*128*2B = 8192 B`)
    // plus Q [48, 128] (`bfloat` = 12288 B) and optional Q_wht (`12288 B` only if uses_wht, else unused -> keep total <= 32KB!).
    // Wait: 8192 (K/V) + 12288 (Q) + 24*64 (scores/ml) < 22 KB! For WHT mode we can load Q_wht on-the-fly or fit Q[48,128] + K[32,128] <= 32KB.
    threadgroup bfloat q_tg[48][128];
    threadgroup bfloat kv_tg[32][128];
    threadgroup uint   pos_tg[32];
    threadgroup uint   wht_tg[32];
    threadgroup bfloat p_tg[48][32];

    // Load Q [Q_M, 128] into q_tg (128 threads * 4 dims/iter):
    for (uint q_row = tid; q_row < Q_M * 32u; q_row += 128u) {
        const uint qi = q_row >> 5u;
        const uint d4 = (q_row & 31u) * 4u;
        const uint r = qi / G;
        const uint h = kvh * G + (qi % G);
        const float4 qv = ld_bf4(q_proc + (ulong(r) * p.H + h) * p.Dh + d4) * q_sc;
        *(threadgroup bfloat4*)(&q_tg[qi][d4]) = bfloat4(qv);
    }
    for (uint qi = Q_M; qi < 48u; ++qi) {
        if (tid < 32u) *(threadgroup bfloat4*)(&q_tg[qi][tid * 4u]) = bfloat4(bfloat(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of sg 0,1,2 owns 16 rows [sg*16 .. sg*16+15]. Wait: we use `tensor<threadgroup bfloat>` + `matmul2d_descriptor(16, 32, 16)`
    // storing/accumulating into `o_ct`!
    const bool sg_live = (sg < 3u) && (sg * 16u < Q_M);
    const uint m_base = sg * 16u;

    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 32, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto o0 = pv_op.template get_destination_cooperative_tensor<
        tensor<threadgroup bfloat, extents<int, 32, 48>, tensor_inline>,
        tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>, float>();
    auto o1 = o0, o2 = o0, o3 = o0;
    for (int i = 0; i < int(o0.get_capacity()); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    }

    // Per-row softmax state stored in TG SRAM for this sg's 16 rows!
    threadgroup float row_m[48];
    threadgroup float row_l[48];
    threadgroup float row_fac[48];
    if (tid < 48u) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_fac[tid] = 1.0f;
    }
    threadgroup float scores_tg[48][32];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup bfloat, extents<int, 128, 48>, tensor_inline> tQ_tg(&q_tg[0][0], extents<int, 128, 48>());
    tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline> tKV_tg(&kv_tg[0][0], extents<int, 128, 32>());
    tensor<threadgroup bfloat, extents<int, 32, 48>, tensor_inline>  tP_tg(&p_tg[0][0], extents<int, 32, 48>());

    // Loop 1: Committed tiles [sp_lo .. sp_hi) in chunks of BK = 32
    // Plus Loop 2: Candidate tokens [0 .. R-1] in 1 tile of BK <= 16 at sp == 0!
    const uint n_comm_sp = (sp_hi > sp_lo) ? ((sp_hi - sp_lo + 31u) / 32u) : 0u;
    const uint n_cand_tiles = (sp == 0u && p.R > 0u) ? 1u : 0u;
    const uint n_total_tiles = n_comm_sp + n_cand_tiles;

    for (uint t_idx = 0u; t_idx < n_total_tiles; ++t_idx) {
        const bool is_cand_tile = (t_idx >= n_comm_sp);
        const uint n_valid = is_cand_tile ? p.R : min(32u, sp_hi - (sp_lo + t_idx * 32u));
        const uint k_start = is_cand_tile ? 0u : (sp_lo + t_idx * 32u);

        // Load K tile into kv_tg (check if any WHT keys exist!)
        for (uint step = 0u; step < 8u; ++step) {
            const uint tk = sg + 4u * step;
            if (tk < n_valid) {
                float4 k4, v4_unused;
                bool is_w = false;
                load_any_kv_row(tk, k_start + tk, is_cand_tile, kvh, lane, p,
                                kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                kv_hot_bf16, page_table, k_proc, v_proc, k4, v4_unused, is_w);
                *(threadgroup bfloat4*)(&kv_tg[tk][lane * 4u]) = bfloat4(k4);
                if (lane == 0u) {
                    pos_tg[tk] = is_cand_tile ? p.pos_lane[tk] : (k_start + tk);
                    wht_tg[tk] = is_w ? 1u : 0u;
                }
            } else if (tk < 32u) {
                *(threadgroup bfloat4*)(&kv_tg[tk][lane * 4u]) = bfloat4(bfloat(0.0f));
                if (lane == 0u) wht_tg[tk] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute Q * K^T: if no WHT keys in this tile (always true for BF16/Q8_B32/candidates/hot-64!), use NAX matmul2d!
        const bool any_wht_tile = kv_uses_wht(p.kv_dtype) && (!is_cand_tile);
        bool tile_all_raw = true;
        if (any_wht_tile) {
            for (uint k = 0u; k < n_valid; ++k) if (wht_tg[k] != 0u) tile_all_raw = false;
        }
        if (tile_all_raw) {
            if (sg_live) {
                auto s_ct = qk_op.template get_destination_cooperative_tensor<
                    tensor<threadgroup bfloat, extents<int, 128, 48>, tensor_inline>,
                    tensor<threadgroup bfloat, extents<int, 128, 32>, tensor_inline>, float>();
                auto sQ = tQ_tg.template slice<128, 16>(0, int(m_base));
                auto sK = tKV_tg.template slice<128, 32>(0, 0);
                qk_op.run(sQ, sK, s_ct);
                for (int i = 0; i < int(s_ct.get_capacity()); ++i) {
                    if (s_ct.is_valid_element(i)) {
                        const auto idx = s_ct.get_multidimensional_index(i);
                        const uint qi = m_base + uint(idx[1]);
                        const uint tk = uint(idx[0]);
                        if (qi < Q_M && tk < n_valid) scores_tg[qi][tk] = s_ct[i];
                    }
                }
            }
        } else {
            // WHT cold tile (or boundary tile): exact FP32 dot across 4 dims/lane (zero NAX operand loss on mixed tile!)
            for (uint qi = sg; qi < Q_M; qi += 4u) {
                const uint r = qi / G;
                const uint h = kvh * G + (qi % G);
                const ulong qoff = (ulong(r) * p.H + h) * p.Dh + lane * 4u;
                const float4 qr = float4(*(threadgroup bfloat4*)(&q_tg[qi][lane * 4u]));
                const float4 qw = *(device const float4*)(q_wht + qoff) * q_sc;
                for (uint tk = 0u; tk < n_valid; ++tk) {
                    const float4 kv4 = float4(*(threadgroup bfloat4*)(&kv_tg[tk][lane * 4u]));
                    const float4 qv = (wht_tg[tk] != 0u) ? qw : qr;
                    const float sc = simd_sum(dot(qv, kv4));
                    if (lane == 0u) scores_tg[qi][tk] = sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply visibility mask + rel_bias + row max/exp2 across all `Q_M` queries (1 warp per group of rows).
        // Also simultaneously load V tile into kv_tg? Wait: kv_tg isn't needed until PV! So load V after scoring OR compute mask first -> wait: scores_tg already holds Q*K!
        for (uint qi = tid; qi < Q_M; qi += 128u) {
            const uint r = qi / G;
            const uint h = kvh * G + (qi % G);
            const uint pos = p.pos_lane[r];
            const uint amask = p.ancestor_mask[r];
            const uint lo = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
            device const ushort* rel_row = rel_buf + (ulong(r) * p.H + h) * p.E_rel;

            float mx = -INFINITY;
            for (uint tk = 0u; tk < n_valid; ++tk) {
                const uint kpos = pos_tg[tk];
                bool vis = (kpos >= lo) && (kpos <= pos);
                if (is_cand_tile) vis = vis && (((amask >> tk) & 1u) != 0u);
                float sc = -INFINITY;
                if (vis) {
                    sc = scores_tg[qi][tk];
                    const uint dist = pos - kpos;
                    if (dist < p.E_rel) sc += bf2f(rel_row[dist]) * LOG2E;
                }
                scores_tg[qi][tk] = sc;
                mx = max(mx, sc);
            }
            const float m_old = row_m[qi];
            if (mx == -INFINITY) {
                row_fac[qi] = 1.0f;
                for (uint tk = 0u; tk < 32u; ++tk) p_tg[qi][tk] = bfloat(0.0f);
            } else {
                const float mn = max(m_old, mx);
                const float fac = (m_old == -INFINITY) ? 0.0f : precise::exp2(m_old - mn);
                row_fac[qi] = fac;
                row_m[qi] = mn;
                float ls = 0.0f;
                for (uint tk = 0u; tk < n_valid; ++tk) {
                    const float sc = scores_tg[qi][tk];
                    const float pr = (sc == -INFINITY) ? 0.0f : precise::exp2(sc - mn);
                    const bfloat bp = bfloat(pr);
                    p_tg[qi][tk] = bp;
                    ls += float(bp);
                }
                for (uint tk = n_valid; tk < 32u; ++tk) p_tg[qi][tk] = bfloat(0.0f);
                row_l[qi] = row_l[qi] * fac + ls;
            }
        }
        // Load V tile into kv_tg concurrently across all 128 threads?
        // Careful: no barrier between scores loop and load into kv_tg ONLY because scores loop did NOT touch kv_tg!
        for (uint step = 0u; step < 8u; ++step) {
            const uint tk = sg + 4u * step;
            if (tk < n_valid) {
                float4 k4_unused, v4;
                bool is_w = false;
                load_any_kv_row(tk, k_start + tk, is_cand_tile, kvh, lane, p,
                                kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v,
                                kv_hot_bf16, page_table, k_proc, v_proc, k4_unused, v4, is_w);
                *(threadgroup bfloat4*)(&kv_tg[tk][lane * 4u]) = bfloat4(v4);
            } else if (tk < 32u) {
                *(threadgroup bfloat4*)(&kv_tg[tk][lane * 4u]) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale o0..o3 accumulators + NAX PV accumulate (16x32x32 x 4 tiles of D = 128 dims!)
        if (sg_live) {
            for (int i = 0; i < int(o0.get_capacity()); ++i) {
                if (o0.is_valid_element(i)) {
                    const auto idx = o0.get_multidimensional_index(i);
                    const float fac = row_fac[m_base + uint(idx[1])];
                    o0[i] *= fac; o1[i] *= fac; o2[i] *= fac; o3[i] *= fac;
                }
            }
            auto sP = tP_tg.template slice<32, 16>(0, int(m_base));
            auto sV0 = tKV_tg.template slice<32, 32>(0, 0);
            auto sV1 = tKV_tg.template slice<32, 32>(32, 0);
            auto sV2 = tKV_tg.template slice<32, 32>(64, 0);
            auto sV3 = tKV_tg.template slice<32, 32>(96, 0);
            pv_op.run(sP, sV0, o0);
            pv_op.run(sP, sV1, o1);
            pv_op.run(sP, sV2, o2);
            pv_op.run(sP, sV3, o3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store (m, l, acc) out directly via cooperative_tensor indices!
    if (sg_live) {
        auto write_o = [&](thread decltype(o0)& o_ct, uint d_base) {
            for (int i = 0; i < int(o_ct.get_capacity()); ++i) {
                if (o_ct.is_valid_element(i)) {
                    const auto idx = o_ct.get_multidimensional_index(i);
                    const uint qi = m_base + uint(idx[1]);
                    const uint d  = d_base + uint(idx[0]);
                    if (qi < Q_M && d < p.Dh) {
                        const uint r = qi / G;
                        const uint h = kvh * G + (qi % G);
                        const ulong idx_ml = (ulong(r) * p.H + h) * p.num_splits + sp;
                        split_acc[idx_ml * p.Dh + d] = o_ct[i];
                    }
                }
            }
        };
        write_o(o0, 0u);
        write_o(o1, 32u);
        write_o(o2, 64u);
        write_o(o3, 96u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint qi = tid; qi < Q_M; qi += 128u) {
        const uint r = qi / G;
        const uint h = kvh * G + (qi % G);
        const ulong idx_ml = (ulong(r) * p.H + h) * p.num_splits + sp;
        split_ml[idx_ml] = float2(row_m[qi], row_l[qi]);
    }
}

// Single-launch fused R==1 decode (short context / single-split):
// Grid: (Hk, 1, 1), TG: 128 threads (4 simdgroups).
// sg 0..2 each handle 1 Q head (h = kvh*3 + sg) across 32 lanes (4 dims/lane);
// sg 0 handles K/V conv + clip/norm + KV/ring writes first, while all 3 sgs prep Q/R + BIAS_PRE!
kernel void ink_attn_decode_r1_fused(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint  kvh  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    if (kvh >= p.Hk) return;

    const uint G = p.H / p.Hk;
    const uint pos = p.pos_lane[0];
    const bool is_full = (p.flags & 1u) != 0u;
    const bool open_verify = (p.flags & 2u) != 0u;
    const uint d4 = lane * 4u;
    const uint kv_c = p.Hk * p.Dh;
    const uint kvh_off = kvh * p.Dh + d4;

    // TG SRAM: own k_fin / v_fin (`1 KB`) + BIAS_PRE rel[3][1024] (`6 KB`) + tile KV (`1 KB`).
    threadgroup float  k_self_tg[128];
    threadgroup float  v_self_tg[128];
    threadgroup ushort rel_tg[3][1024];

    // Step 1: sg 0 runs K/V sconv + clip/norm + KV/ring writes; sg 1..3 wait at barrier after Q/R BIAS_PRE!
    if (sg == 0u) {
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pos) - int(l);
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (src_p >= 0) {
                if (uint(src_p) < p.pos0) {
                    const uint rp = uint(src_p) % p.conv_rr;
                    xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                    xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                } else {
                    xk = ld_bf4(k_raw + kvh_off);
                    xv = ld_bf4(v_raw + kvh_off);
                }
            }
            if (l == 0u) { xk_cur = xk; xv_cur = xv; k_sum += xk; v_sum += xv; }
            k_sum = fma(ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]), xk, k_sum);
            v_sum = fma(ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]), xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float4 k_fin = float4(bfloat4(kc * min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f)));
        const float4 v_fin = float4(bfloat4(vc * precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(p.Dh)) + p.eps)));

        *(threadgroup float4*)(&k_self_tg[d4]) = k_fin;
        *(threadgroup float4*)(&v_self_tg[d4]) = v_fin;

        if (p.kv_dtype == 0u) {
            const ulong row = kv_row_index(pos, kvh, p, page_table);
            st_bf4(kv_cache_k + row * p.Dh + d4, k_fin);
            st_bf4(kv_cache_v + row * p.Dh + d4, v_fin);
        } else {
            const ulong row = kv_row_index(pos, kvh, p, page_table);
            if (kv_uses_wht(p.kv_dtype)) {
                quant_store_q8(wht128_sg(k_fin, lane), 16u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            } else {
                quant_store_q8(k_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v_fin, row, p.Dh, lane, (device uchar*)kv_cache_v, kv_scales_v);
            } else {
                quant_store_q8(v_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_v, kv_scales_v);
            }
            if ((p.flags & 64u) != 0u) {
                const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4, k_fin);
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4, v_fin);
            }
        }
        {
            const uint rp = pos % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
        }
        (void)open_verify;
    }

    // Step 2: Q/R clip + tau + BIAS_PRE in sg = 0..2
    const float q_sc = p.scale * LOG2E;
    float4 q_raw_s = float4(0.0f), q_wht_s = float4(0.0f);
    if (sg < G) {
        const uint h = kvh * G + sg;
        const float4 qs4 = ld_bf4(q_raw + h * p.Dh + d4) * ld_bf4(q_l2_scale + h * p.Dh + d4);
        float4 q_fin = float4(bfloat4(qs4 * min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f)));
        float r_el = (lane < p.d_rel) ? (bf2f(r_raw[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane])) : 0.0f;
        float r_fin = float(bfloat(r_el * min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f)));
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = float4(bfloat4(q_fin * tau));
                r_fin = float(bfloat(r_fin * tau));
            }
        }
        q_raw_s = q_fin * q_sc;
        q_wht_s = kv_uses_wht(p.kv_dtype) ? (wht128_sg(q_fin, lane) * q_sc) : q_raw_s;
        float rv[16];
        for (uint j = 0u; j < 16u; ++j) rv[j] = simd_shuffle(r_fin, ushort(j));
        for (uint d = lane; d < p.E_rel; d += 32u) {
            device const ushort* rp = rel_proj_t + ulong(d) * p.d_rel;
            float acc = 0.0f;
            for (uint j = 0u; j < p.d_rel; ++j) acc = fma(rv[j], bf2f(rp[j]), acc);
            rel_tg[sg][d] = f2bf_u(acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Shared KV scan across [lo .. pos] (1 key per iteration, shared via sg 0..2!)
    // Actually each sg loads/dequants cooperatively via TG tile_tg[4][132] (every key batch of 4)
    // to share DRAM bandwidth across all 3 heads!
    const uint lo = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    threadgroup float kv_k4[4][132];
    threadgroup float kv_v4[4][132];
    threadgroup uint  kv_is_w4[4];

    float m_st = (sg < G) ? (bf2f(sink[kvh * G + sg]) * LOG2E) : -INFINITY;
    float l_st = 1.0f;
    float4 a_st = float4(0.0f);

    for (uint base = lo; base <= pos; base += 4u) {
        const uint n_valid = min(4u, pos + 1u - base);
        if (sg < n_valid) {
            const uint kpos = base + sg;
            float4 k4, v4;
            bool is_w = false;
            if (kpos == pos) {
                k4 = *(threadgroup float4*)(&k_self_tg[d4]);
                v4 = *(threadgroup float4*)(&v_self_tg[d4]);
                is_w = false;
            } else {
                load_committed_kv(kpos, kvh, lane, p, kv_cache_k, kv_cache_v,
                                  kv_scales_k, kv_scales_v, kv_hot_bf16, page_table,
                                  k4, v4, is_w);
            }
            *(threadgroup float4*)(&kv_k4[sg][d4]) = k4;
            *(threadgroup float4*)(&kv_v4[sg][d4]) = v4;
            if (lane == 0u) kv_is_w4[sg] = is_w ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < G) {
            for (uint tk = 0u; tk < n_valid; ++tk) {
                const uint kpos = base + tk;
                const float4 k4 = *(threadgroup float4*)(&kv_k4[tk][d4]);
                const float4 v4 = *(threadgroup float4*)(&kv_v4[tk][d4]);
                const float4 q4 = (kv_is_w4[tk] != 0u) ? q_wht_s : q_raw_s;
                float sc = simd_sum(dot(q4, k4));
                const uint dist = pos - kpos;
                if (dist < p.E_rel) sc += bf2f(rel_tg[sg][dist]) * LOG2E;
                if (sc > m_st) {
                    const float fac = precise::exp2(m_st - sc);
                    l_st *= fac;
                    a_st *= fac;
                    m_st = sc;
                }
                const float w = precise::exp2(sc - m_st);
                l_st += w;
                a_st = fma(float4(w), v4, a_st);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < G) {
        const uint h = kvh * G + sg;
        const float4 o4 = a_st / l_st;
        const float4 g4 = ld_bf4(gate + h * p.Dh + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + h * p.Dh + d4, o4 * sig);
    }
    (void)tid;
}

// ============================================================================
// Single-dispatch chunked decode / linear-chain verify attention (BF16 KV, R = 1..16).
// ----------------------------------------------------------------------------
// Grid: (Hk, R, max_chunks), TG: CK_NSG simdgroups. One TG owns (kv head, row, chunk):
//   - fuses K/V short-conv + clip/RMS (CONV_PRE), Q/R clip + tau, on-the-fly rank-16 rel bias
//     (BIAS_PRE folded into the scan), KV-cache + conv-ring persistence (writer TG only),
//     the GQA scan for the 3 query heads sharing the KV head, sink merge and sigmoid(gate);
//   - chunk partials merge through a deterministic atomic last-TG hand-off (no combine launch).
// Rows-exact by construction: every row's arithmetic is a fixed function of (pos_lane[r], window)
// and absolute key positions (8-key tiles, CK_SUB-key sub-chunks, CK_CHUNK-key chunks, all aligned),
// independent of R, pos0 or which rows share the launch.
// ============================================================================
namespace ad_util {
constant constexpr uint CK_TILE  = 8u;

inline float4 u2_to_f4(uint2 u) {
    return float4(as_type<bfloat4>(u));
}

inline float dot4_fma(float4 a, float4 b) {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

// Reduce-scatter 8 per-lane partial sums across the 32 lanes of a simdgroup:
// returns the full 32-lane sum of entry (lane & 7) (identical in all lanes sharing lane & 7).
inline float rs8_sum(thread const float* v, uint lane) {
    const bool b2 = (lane & 4u) != 0u;
    float w4[4];
    for (uint i = 0u; i < 4u; ++i) {
        const float keep = b2 ? v[i + 4u] : v[i];
        const float send = b2 ? v[i] : v[i + 4u];
        w4[i] = keep + simd_shuffle_xor(send, ushort(4));
    }
    const bool b1 = (lane & 2u) != 0u;
    float w2[2];
    for (uint i = 0u; i < 2u; ++i) {
        const float keep = b1 ? w4[i + 2u] : w4[i];
        const float send = b1 ? w4[i] : w4[i + 2u];
        w2[i] = keep + simd_shuffle_xor(send, ushort(2));
    }
    const bool b0 = (lane & 1u) != 0u;
    float x = (b0 ? w2[1] : w2[0]) + simd_shuffle_xor(b0 ? w2[0] : w2[1], ushort(1));
    x += simd_shuffle_xor(x, ushort(8));
    x += simd_shuffle_xor(x, ushort(16));
    return x;
}

// Staged 0-bit-identical helpers for `rs8_sum`: allow unpacking each key ONCE across
// multiple GQA heads/rows while keeping peak partial-sum registers to 2 per query!
// All 3 helpers MUST be called unconditionally across all 32 lanes (warp-uniform).
inline float rs8_pair4(float v_lo, float v_hi, bool b2) {
    const float keep = b2 ? v_hi : v_lo;
    const float send = b2 ? v_lo : v_hi;
    return keep + simd_shuffle_xor(send, ushort(4));
}
inline float rs8_pair2(float w_lo, float w_hi, bool b1) {
    const float keep = b1 ? w_hi : w_lo;
    const float send = b1 ? w_lo : w_hi;
    return keep + simd_shuffle_xor(send, ushort(2));
}
inline float rs8_finish(float w2_0, float w2_1, bool b0) {
    float x = (b0 ? w2_1 : w2_0) + simd_shuffle_xor(b0 ? w2_0 : w2_1, ushort(1));
    x += simd_shuffle_xor(x, ushort(8));
    x += simd_shuffle_xor(x, ushort(16));
    return x;
}

inline void ck_merge(thread float& m_tot, thread float& l_tot, thread float4& a_tot,
                     float ms, float ls, float4 as4) {
    if (ls <= 0.0f) return;
    if (l_tot <= 0.0f) {
        m_tot = ms;
        l_tot = ls;
        a_tot = as4;
        return;
    }
    const float mn = max(m_tot, ms);
    const float fa = precise::exp2(m_tot - mn);
    const float fb = precise::exp2(ms - mn);
    l_tot = fma(l_tot, fa, ls * fb);
    a_tot = fma(a_tot, float4(fa), as4 * fb);
    m_tot = mn;
}

inline bool ck_last_tg(device atomic_uint* ctr, uint n, uint tid, threadgroup uint* flag) {
    // Release-side device-scope fence across ALL threads BEFORE threadgroup_barrier so every
    // simdgroup's coherent(device) split_ml/split_acc stores are globally visible before tid==0 bumps ctr!
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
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

// Deterministic rows-exact parallel 4-segment split combiner for R == 1 (or single-row chunked kernels).
// Partitioning depends ONLY on `n_ch_r = pos_r/128 - lo_r/128 + 1` (never on `pos0`, `R`, or `NSG`),
// preserving 0-bit identity across `R = 1..16` while parallelizing 32K-64K merges across up to 12 warps!
template <uint NSG>
inline void ck_combine_r1_par(
    coherent(device) device const float2* split_ml,
    coherent(device) device const float4* split_acc,
    uint r, uint kvh, uint n_ch_r, uint num_splits, uint H,
    uint sg, uint lane,
    threadgroup float4* smem4, // >= 13 * 32 float4s (all callers have >= 24 * 32!)
    thread float& m_tot, thread float& l_tot, thread float4& a_tot) {
    m_tot = -INFINITY;
    l_tot = 0.0f;
    a_tot = float4(0.0f);
    if (n_ch_r <= 16u) {
        if (sg < 3u) {
            const ulong ml_base = (ulong(r) * H + (kvh * 3u + sg)) * num_splits;
            for (uint z = 0u; z < n_ch_r; ++z) {
                const float2 ml = split_ml[ml_base + z];
                ck_merge(m_tot, l_tot, a_tot, ml.x, ml.y, split_acc[(ml_base + z) * 32u + lane]);
            }
        }
        return;
    }
    threadgroup float* seg_m_tg = (threadgroup float*)(smem4 + 12u * 32u);
    threadgroup float* seg_l_tg = seg_m_tg + 16u;
    const uint per_seg = (n_ch_r + 3u) >> 2u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint task = sg; task < 12u; task += NSG) {
        const uint m   = task % 3u;
        const uint seg = task / 3u;
        const ulong ml_base = (ulong(r) * H + (kvh * 3u + m)) * num_splits;
        const uint z0 = min(n_ch_r, seg * per_seg);
        const uint z1 = min(n_ch_r, z0 + per_seg);
        float ms = -INFINITY, ls = 0.0f;
        float4 as4 = float4(0.0f);
        for (uint z = z0; z < z1; ++z) {
            const float2 ml = split_ml[ml_base + z];
            ck_merge(ms, ls, as4, ml.x, ml.y, split_acc[(ml_base + z) * 32u + lane]);
        }
        if (lane == 0u) {
            seg_m_tg[task] = ms;
            seg_l_tg[task] = ls;
        }
        if (ls > 0.0f) smem4[task * 32u + lane] = as4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 3u) {
        for (uint seg = 0u; seg < 4u; ++seg) {
            const uint task = seg * 3u + sg;
            const float ls = seg_l_tg[task];
            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, seg_m_tg[task], ls, smem4[task * 32u + lane]);
        }
    }
}

// Deterministic rows-exact parallel 4-segment split combiner + sink/gate epilogue for multi-row (`mr` / `mr8`).
// Exact 0-bit twin of `ck_combine_r1_par`: each query `(r, hq)` merges its exact own `[c_lo_r .. c_hi_r]` chunks!
template <uint MR_NSG>
inline void ck_combine_mr_epilogue(
    coherent(device) device const float2* split_ml,
    coherent(device) device const float4* split_acc,
    device const ushort* sink,
    device const ushort* gate,
    device ushort*       out_gated,
    constant AttnDecodeParams& p,
    uint r0, uint kvh, uint nq, uint c_lo, uint n_ch_rg, uint sink_stride,
    uint sg, uint lane,
    threadgroup float4* smem4, // >= MR_NSG * 32 float4s (8 KB for MR_NSG=16, 4 KB for MR_NSG=8)
    threadgroup float*  seg_m_tg,
    threadgroup float*  seg_l_tg) {
    const uint G = 3u, D = 128u, d4 = lane * 4u;
    const bool is_full = (p.flags & 1u) != 0u;
    if (n_ch_rg <= 16u) {
        for (uint qi = sg; qi < nq; qi += MR_NSG) {
            const uint r = r0 + qi / G, hq = kvh * G + (qi % G);
            const uint pos_r  = p.pos_lane[r];
            const uint lo_r   = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
            const uint c_lo_r = lo_r / 128u;
            const uint n_ch_r = pos_r / 128u - c_lo_r + 1u;
            const uint z_off  = c_lo_r - c_lo;
            const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
            float m_tot = -INFINITY, l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            for (uint zr = 0u; zr < n_ch_r; ++zr) {
                const float2 ml = split_ml[ml_base + z_off + zr];
                ck_merge(m_tot, l_tot, a_tot, ml.x, ml.y, split_acc[(ml_base + z_off + zr) * 32u + lane]);
            }
            const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
            float4 o4 = float4(0.0f);
            if (l_tot > 0.0f) {
                const float mn = max(m_tot, sink_s);
                const float s_kv = precise::exp2(m_tot - mn);
                const float s_sn = precise::exp2(sink_s - mn);
                o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
            }
            const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
            st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
        }
        return;
    }

    constexpr uint Q_STEP = MR_NSG / 4u; // 2 queries/pass for NSG=8, 4 queries/pass for NSG=16
    for (uint q_base = 0u; q_base < nq; q_base += Q_STEP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nb  = min(Q_STEP, nq - q_base);
        const uint qb  = sg >> 2u;
        const uint seg = sg & 3u;
        if (qb < nb) {
            const uint qi     = q_base + qb;
            const uint r      = r0 + qi / G, hq = kvh * G + (qi % G);
            const uint pos_r  = p.pos_lane[r];
            const uint lo_r   = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
            const uint c_lo_r = lo_r / 128u;
            const uint n_ch_r = pos_r / 128u - c_lo_r + 1u;
            const uint z_off  = c_lo_r - c_lo;
            const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
            float ms = -INFINITY, ls = 0.0f;
            float4 as4 = float4(0.0f);
            if (n_ch_r <= 16u) {
                if (seg == 0u) {
                    for (uint zr = 0u; zr < n_ch_r; ++zr) {
                        const float2 ml = split_ml[ml_base + z_off + zr];
                        ck_merge(ms, ls, as4, ml.x, ml.y, split_acc[(ml_base + z_off + zr) * 32u + lane]);
                    }
                }
            } else {
                const uint per_seg = (n_ch_r + 3u) >> 2u;
                const uint zr0 = min(n_ch_r, seg * per_seg);
                const uint zr1 = min(n_ch_r, zr0 + per_seg);
                for (uint zr = zr0; zr < zr1; ++zr) {
                    const float2 ml = split_ml[ml_base + z_off + zr];
                    ck_merge(ms, ls, as4, ml.x, ml.y, split_acc[(ml_base + z_off + zr) * 32u + lane]);
                }
            }
            if (lane == 0u) {
                seg_m_tg[sg] = ms;
                seg_l_tg[sg] = ls;
            }
            if (ls > 0.0f) smem4[sg * 32u + lane] = as4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < nb) {
            const uint qi = q_base + sg;
            const uint r  = r0 + qi / G, hq = kvh * G + (qi % G);
            float m_tot = -INFINITY, l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                const uint idx = sg * 4u + s;
                const float ls = seg_l_tg[idx];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, seg_m_tg[idx], ls, smem4[idx * 32u + lane]);
            }
            const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
            float4 o4 = float4(0.0f);
            if (l_tot > 0.0f) {
                const float mn = max(m_tot, sink_s);
                const float s_kv = precise::exp2(m_tot - mn);
                const float s_sn = precise::exp2(sink_s - mn);
                o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
            }
            const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
            st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
        }
    }
}

inline float4 unpack_k_quant1(uint2 ku2, half sk_h, bool is_bf) {
    return is_bf ? u2_to_f4(ku2) : (float4(as_type<char4>(ku2.x)) * float(sk_h));
}

inline float4 unpack_v_quant1(uint2 vu2, half sv_h, bool is_bf, uint kv_dtype) {
    if (is_bf) return u2_to_f4(vu2);
    const float sv = float(sv_h);
    if (kv_dtype == 3u) {
        const uint vp = vu2.x;
        const float2 v02 = float2(as_type<half2>(0x64006400u | (vp & 0x000Fu) | ((vp & 0x0F00u) << 8u)) - half2(1032.0h));
        const float2 v13 = float2(as_type<half2>(0x64006400u | ((vp >> 4u) & 0x000Fu) | ((vp & 0xF000u) << 4u)) - half2(1032.0h));
        return float4(v02.x, v13.x, v02.y, v13.y) * sv;
    }
    return float4(as_type<char4>(vu2.x)) * sv;
}
} // namespace ad_util

template <uint CK_NSG, uint CK_SUB, bool TREE = false>
inline void ck_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint  tid,
    uint  sg,
    uint  lane,
    threadgroup uchar* smem,
    threadgroup float (*r_tg)[3][16],
    threadgroup float4 (*q_tg)[32],
    threadgroup float (*part_m)[3],
    threadgroup float (*part_l)[3],
    threadgroup uint* last_flag_p) {
    using namespace ad_util;
    constexpr uint CK_CHUNK = CK_NSG * CK_SUB;
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint zc  = tg.z;
    if (kvh >= p.Hk || r >= p.R) return;

    const uint G = p.H / p.Hk; // 3
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_tree = TREE;
    const uint pos = p.pos_lane[r];
    const uint lo  = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo = lo / CK_CHUNK;
    const uint n_ch = pos / CK_CHUNK - c_lo + 1u;
    if (zc >= n_ch) return;
    const uint c0    = (c_lo + zc) * CK_CHUNK;
    const uint ch_lo = max(lo, c0);
    const uint ch_hi = min(pos, c0 + CK_CHUNK - 1u); // inclusive
    const bool writer = (r == p.R - 1u) && (zc == n_ch - 1u);
    const uint d4 = lane * 4u;
    const uint kv_c = p.Hk * p.Dh;
    const uint kvh_off = kvh * p.Dh + d4;

    // TG SRAM: candidate K/V slab (scan phase) aliased with the sub-chunk partials (merge phase).
    threadgroup bfloat4 (*cand_k)[32] = (threadgroup bfloat4 (*)[32])(smem);
    threadgroup bfloat4 (*cand_v)[32] = (threadgroup bfloat4 (*)[32])(smem + 16u * 32u * 8u);
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])(smem);

    // ---- 1. CONV_PRE for the candidate rows this TG touches (writer TG: all R rows + persistence)
    uint cj_lo = 1u, cj_hi = 0u;
    if (ch_hi >= p.pos0) {
        if (has_tree) {
            cj_lo = 0u;
            cj_hi = p.R - 1u;
        } else {
            cj_lo = (ch_lo > p.pos0) ? (ch_lo - p.pos0) : 0u;
            cj_hi = ch_hi - p.pos0;
        }
    }
    if (writer) {
        cj_lo = 0u;
        cj_hi = p.R - 1u;
    }
    for (uint j = cj_lo + sg; j <= cj_hi; j += CK_NSG) {
        const uint pj = p.pos0 + j;
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        int tcur = int(j);
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (has_tree) {
                if (tcur >= 0) {
                    const ulong ro = ulong(uint(tcur)) * p.pkv_stride + kvh_off;
                    xk = ld_bf4(k_raw + ro);
                    xv = ld_bf4(v_raw + ro);
                } else {
                    const int qp = int(p.pos0) + tcur;
                    if (qp >= 0) {
                        const uint rp = uint(qp) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    }
                }
                tcur = tree_step_prev(p.tree_parent, tcur);
            } else {
                const int src_p = int(pj) - int(l);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                        xk = ld_bf4(k_raw + ro);
                        xv = ld_bf4(v_raw + ro);
                    }
                }
            }
            if (l == 0u) {
                xk_cur = xk;
                xv_cur = xv;
                k_sum += xk;
                v_sum += xv;
            }
            const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
            const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
            k_sum = fma(wk, xk, k_sum);
            v_sum = fma(wv, xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
        const float4 k_fin = float4(bfloat4(kc * k_mul));
        const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(p.Dh)) + p.eps);
        const float4 v_fin = float4(bfloat4(vc * v_inv));
        cand_k[j][lane] = bfloat4(k_fin);
        cand_v[j][lane] = bfloat4(v_fin);
        if (writer) {
            const ulong row = kv_row_index(pj, kvh, p, page_table);
            st_bf4(kv_cache_k + row * p.Dh + d4, k_fin);
            st_bf4(kv_cache_v + row * p.Dh + d4, v_fin);
            const uint rp = pj % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
        }
    }

    // ---- 2. Q scale/clip/tau + R scale/clip/tau for the 3 heads of this KV head (per simdgroup)
    const float q_sc = p.scale * LOG2E;
    const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    float tau = 1.0f;
    bool use_tau = false;
    if (is_full && p.tau_floor > 0u) {
        const float ratio = float(pos + 1u) / float(p.tau_floor);
        if (ratio > 1.0f) {
            tau = 1.0f + p.tau_alpha * precise::log(ratio);
            use_tau = true;
        }
    }
    // One simdgroup per head (the LAST simdgroups, so they overlap CONV_PRE on sg 0..), shared via TG SRAM.
    if (sg + 3u >= CK_NSG) {
        const uint m = CK_NSG - 1u - sg;
        const uint h = kvh * G + m;
        const float4 qs4 = ld_bf4(q_raw + ulong(r) * p.nq_stride + h * p.Dh + d4) *
                           ld_bf4(q_l2_scale + h * p.Dh + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        float4 q_fin = float4(bfloat4(qs4 * q_mul));
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[ulong(r) * r_stride + h * p.d_rel + lane]) *
                   bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        float r_fin = float(bfloat(r_el * r_mul));
        if (use_tau) {
            q_fin = float4(bfloat4(q_fin * tau));
            r_fin = float(bfloat(r_fin * tau));
        }
        q_tg[m][lane] = q_fin;
        if (lane < 16u) r_tg[0][m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 qv[3];
    for (uint m = 0u; m < 3u; ++m) qv[m] = q_tg[m][lane];

    // ---- 3. Sub-chunk scan: simdgroup sg owns keys [c0 + sg*32, c0 + sg*32 + 31] of the chunk
    float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
    float  l_st[3] = {0.0f, 0.0f, 0.0f};
    float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
    uint  anc_dmask = 0u;
    ulong anc_map   = 0ul;
    if (has_tree) build_anc_depth_map(r, p, anc_dmask, anc_map);

    const uint s_lo = max(ch_lo, c0 + sg * CK_SUB);
    const uint s_hi = min(ch_hi, c0 + sg * CK_SUB + CK_SUB - 1u);
    if (s_lo <= s_hi) {
        for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
            const ulong pg_row0 = (is_full && t0 < p.pos0)
                ? ((ulong(uint(page_table[t0 / p.page_tokens])) * p.Hk + kvh) * p.page_tokens + (t0 % p.page_tokens))
                : 0ul;
            uint2 ku[8], vu[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint kp = t0 + j;
                if (kp >= s_lo && kp <= s_hi) {
                    if (kp < p.pos0) {
                        const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                        ku[j] = *(device const uint2*)(kv_cache_k + row * p.Dh + d4);
                        vu[j] = *(device const uint2*)(kv_cache_v + row * p.Dh + d4);
                    } else if (has_tree) {
                        const uint d = kp - p.pos0;
                        if (d < 16u && ((anc_dmask >> d) & 1u) != 0u) {
                            const uint jc = uint((anc_map >> (d * 4u)) & 0xFu);
                            ku[j] = as_type<uint2>(cand_k[jc][lane]);
                            vu[j] = as_type<uint2>(cand_v[jc][lane]);
                        } else {
                            ku[j] = uint2(0u);
                            vu[j] = uint2(0u);
                        }
                    } else {
                        ku[j] = as_type<uint2>(cand_k[kp - p.pos0][lane]);
                        vu[j] = as_type<uint2>(cand_v[kp - p.pos0][lane]);
                    }
                } else {
                    ku[j] = uint2(0u);
                    vu[j] = uint2(0u);
                }
            }
            const uint kp_l = t0 + (lane & 7u);
            bool vis_l = (kp_l >= s_lo) && (kp_l <= s_hi);
            if (has_tree && vis_l && kp_l >= p.pos0) {
                const uint dl = kp_l - p.pos0;
                vis_l = (dl < 16u) && (((anc_dmask >> dl) & 1u) != 0u);
            }
            const uint dist = pos - kp_l;
            const bool has_rel = vis_l && (dist < p.E_rel);
            uint4 pr0 = uint4(0u), pr1 = uint4(0u);
            if (has_rel) {
                device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                pr0 = prow[0];
                pr1 = prow[1];
            }
            for (uint m = 0u; m < 3u; ++m) {
                float part[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv[m], u2_to_f4(ku[j]));
                float s = rs8_sum(part, lane);
                float relb = 0.0f;
                if (has_rel) {
                    threadgroup const float* rv = &r_tg[0][m][0];
                    float acc = 0.0f;
                    const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                    #pragma unroll
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        acc = fma(rv[2u * jj],      as_type<float>(pw[jj] << 16), acc);
                        acc = fma(rv[2u * jj + 1u], as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                    }
                    relb = float(bfloat(acc));
                }
                s = vis_l ? fma(s, q_sc, relb * LOG2E) : -INFINITY;
                const float mx = simd_max(s);
                if (mx != -INFINITY) {
                    const float mn = max(m_st[m], mx);
                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                    const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                    l_st[m] = fma(l_st[m], fac, lsum);
                    float4 a = a_st[m] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[m] = a;
                    m_st[m] = mn;
                }
            }
        }
    }

    // ---- 4. Deterministic in-order merge of the CK_NSG sub-chunks (part_a aliases cand_k/v)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < 3u; ++m) {
        if (lane == 0u) {
            part_m[sg][m] = m_st[m];
            part_l[sg][m] = l_st[m];
        }
        if (l_st[m] > 0.0f) part_a[sg][m][lane] = a_st[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);
    const uint hq = kvh * G + min(sg, G - 1u);
    if (sg < G) {
        for (uint s = 0u; s < CK_NSG; ++s) {
            const float ls = part_l[s][sg];
            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
        }
    }

    const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
    if (n_ch > 1u) {
        if (sg < G) {
            if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
            split_acc[(ml_base + zc) * 32u + lane] = a_tot;
        }
        const bool last = ck_last_tg(ctr + (ulong(r) * p.Hk + kvh), n_ch, tid, last_flag_p);
        if (!last) return;
        ck_combine_r1_par<CK_NSG>(split_ml, split_acc, r, kvh, n_ch, p.num_splits, p.H,
                                  sg, lane, (threadgroup float4*)smem, m_tot, l_tot, a_tot);
    }

    // ---- 5. Sink merge + sigmoid(gate) epilogue
    if (sg < G) {
        const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
        const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * p.Dh + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + (ulong(r) * p.H + hq) * p.Dh + d4, o4 * sig);
    }
}

kernel void ink_attn_decode_chunked(

    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]], // [R, H, num_splits]
    coherent(device) device float4* split_acc [[buffer(20)]], // [R, H, num_splits, 32]
    device atomic_uint*  ctr          [[buffer(21)]],         // [R, Hk] (self-resetting)
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    constexpr uint kCandBytes = 2u * 16u * 32u * 8u;
    constexpr uint kPartBytes = 8u * 3u * 32u * 16u;
    threadgroup float4 smem4[((kCandBytes > kPartBytes) ? kCandBytes : kPartBytes) / 16u];
    threadgroup float  r_tg[1][3][16];
    threadgroup float4 q_tg[3][32];
    threadgroup float  part_m[8][3];
    threadgroup float  part_l[8][3];
    threadgroup uint   last_flag;
    ck_body<8u, 16u, false>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps, q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w, conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table, out_gated, split_ml, split_acc, ctr, p, tg, tid, sg, lane,
                    (threadgroup uchar*)smem4, r_tg, q_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_chunked_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    constexpr uint kCandBytes = 2u * 16u * 32u * 8u;
    constexpr uint kPartBytes = 8u * 3u * 32u * 16u;
    threadgroup float4 smem4[((kCandBytes > kPartBytes) ? kCandBytes : kPartBytes) / 16u];
    threadgroup float  r_tg[1][3][16];
    threadgroup float4 q_tg[3][32];
    threadgroup float  part_m[8][3];
    threadgroup float  part_l[8][3];
    threadgroup uint   last_flag;
    ck_body<8u, 16u, true>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps, q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w, conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table, out_gated, split_ml, split_acc, ctr, p, tg, tid, sg, lane,
                           (threadgroup uchar*)smem4, r_tg, q_tg, part_m, part_l, &last_flag);
}

// Fast R==1 `8x16` (`256`-thread = 8 warps x 16 keys = 128-key chunk, 13.3 KB <= 16 KB SRAM = 2 TGs/core!)
// Used for `max_ch >= 3` (`pos0 >= 256`, e.g. `8 * 5 = 40` TGs across all 40 cores at `pos0 = 512`!):
// overlaps `CONV_PRE` (`sg == 0`) with `Q & R` (`sg == 5..7`), 1-phase `ku[8]+vu[8]`, 0-bit identical to `16x16` & `mr`!
kernel void ink_attn_decode_chunked_4x32(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    constexpr uint CK_NSG = 8u, CK_SUB = 16u, CK_CHUNK = 128u, D = 128u;
    const uint kvh = tg.x;
    const uint zc  = tg.z;
    if (kvh >= p.Hk || p.R == 0u) return;

    const uint G       = p.H / p.Hk; // 3
    const bool is_full = (p.flags & 1u) != 0u;
    const uint pos     = p.pos_lane[0];
    const uint lo      = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo    = lo / CK_CHUNK;
    const uint n_ch    = pos / CK_CHUNK - c_lo + 1u;
    if (zc >= n_ch) return;

    const uint c0      = (c_lo + zc) * CK_CHUNK;
    const uint ch_lo   = max(lo, c0);
    const uint ch_hi   = min(pos, c0 + CK_CHUNK - 1u);
    const bool writer  = (zc == n_ch - 1u);
    const uint d4      = lane * 4u;
    const uint kv_c    = p.Hk * D;
    const uint kvh_off = kvh * D + d4;

    threadgroup float4  smem4[8 * 3 * 32]; // 12,288 B
    threadgroup bfloat4 (*cand_kv)[32]   = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])smem4;
    threadgroup float4  q_tg[3][32];       // 1,536 B
    threadgroup float   r_tg[3][16];       // 192 B -> total 14,212 B <= 16,384 B (2 TGs/core!)
    threadgroup float   part_m[8][3];      // 96 B
    threadgroup float   part_l[8][3];      // 96 B
    threadgroup uint    last_flag;

    if (writer && sg < 2u) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? v_taps : k_taps;
        device const ushort* raw_p  = do_v ? v_raw  : k_raw;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? conv_ring_v : conv_ring_k;
        device ushort*       kvc_p  = do_v ? kv_cache_v  : kv_cache_k;
        const uint pj = p.pos0;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pj) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < p.pos0)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
        }
        cand_kv[sg][lane] = bfloat4(fin);
        const ulong row = kv_row_index(pj, kvh, p, page_table);
        st_bf4(kvc_p + row * D + d4, fin);
        st_bf4(ring_p + ulong(pj % p.conv_rr) * kv_c + kvh_off, x_cur);
    }

    const float q_sc = p.scale * LOG2E;
    if (sg >= 5u) {
        const uint m = 7u - sg;
        const uint h = kvh * G + m;
        const float4 qs4 = ld_bf4(q_raw + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[m][lane] = float4(q_fin);
        if (lane < 16u) r_tg[m][lane] = float(r_fin);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv[3];
    for (uint m = 0u; m < 3u; ++m) qv[m] = q_tg[m][lane];
    const uint2 cand_k_u2 = writer ? as_type<uint2>(cand_kv[0][lane]) : uint2(0u);
    const uint2 cand_v_u2 = writer ? as_type<uint2>(cand_kv[1][lane]) : uint2(0u);

    float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
    float  l_st[3] = {0.0f, 0.0f, 0.0f};
    float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
    const uint s_lo = max(ch_lo, c0 + sg * CK_SUB);
    const uint s_hi = min(ch_hi, c0 + sg * CK_SUB + CK_SUB - 1u);
    if (s_lo <= s_hi) {
        for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
            const ulong pg_row0 = (is_full && t0 < p.pos0)
                ? ((ulong(uint(page_table[t0 / p.page_tokens])) * p.Hk + kvh) * p.page_tokens + (t0 % p.page_tokens))
                : 0ul;
            uint2 ku[8], vu[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint kp = t0 + j;
                if (kp >= s_lo && kp <= s_hi) {
                    if (kp < p.pos0) {
                        const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                        ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                        vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                    } else {
                        ku[j] = cand_k_u2;
                        vu[j] = cand_v_u2;
                    }
                } else {
                    ku[j] = uint2(0u);
                    vu[j] = uint2(0u);
                }
            }
            const uint kp_l = t0 + (lane & 7u);
            const bool vis_l = (kp_l >= s_lo) && (kp_l <= s_hi);
            const uint dist = pos - kp_l;
            const bool has_rel = vis_l && (dist < p.E_rel);
            uint4 pr0 = uint4(0u), pr1 = uint4(0u);
            if (has_rel) {
                device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                pr0 = prow[0];
                pr1 = prow[1];
            }
            for (uint m = 0u; m < 3u; ++m) {
                float part[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv[m], u2_to_f4(ku[j]));
                float s = rs8_sum(part, lane);
                float relb = 0.0f;
                if (has_rel) {
                    threadgroup const float* rv = &r_tg[m][0];
                    float acc = 0.0f;
                    const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                    #pragma unroll
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        acc = fma(rv[2u * jj],      as_type<float>(pw[jj] << 16), acc);
                        acc = fma(rv[2u * jj + 1u], as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                    }
                    relb = float(bfloat(acc));
                }
                s = vis_l ? fma(s, q_sc, relb * LOG2E) : -INFINITY;
                const float mx = simd_max(s);
                if (mx != -INFINITY) {
                    const float mn = max(m_st[m], mx);
                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                    const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                    l_st[m] = fma(l_st[m], fac, lsum);
                    float4 a = a_st[m] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[m] = a;
                    m_st[m] = mn;
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < 3u; ++m) {
        if (lane == 0u) {
            part_m[sg][m] = m_st[m];
            part_l[sg][m] = l_st[m];
        }
        if (l_st[m] > 0.0f) part_a[sg][m][lane] = a_st[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);
    const uint hq = kvh * G + min(sg, G - 1u);
    if (sg < G) {
        for (uint s = 0u; s < CK_NSG; ++s) {
            const float ls = part_l[s][sg];
            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
        }
    }

    const ulong ml_base = ulong(hq) * p.num_splits;
    if (n_ch > 1u) {
        if (sg < G) {
            if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
            split_acc[(ml_base + zc) * 32u + lane] = a_tot;
        }
        if (!ck_last_tg(ctr + kvh, n_ch, tid, &last_flag)) return;
        ck_combine_r1_par<8u>(split_ml, split_acc, 0u, kvh, n_ch, p.num_splits, p.H,
                              sg, lane, smem4, m_tot, l_tot, a_tot);
    }

    if (sg < G) {
        const float sink_s = bf2f(sink[hq]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + hq * D + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + hq * D + d4, o4 * sig);
    }
}

// ============================================================================
// Ultra-Fast R=1 Decode Kernel (`ink_attn_decode_m1_4x32`, upgraded to `16x16` = 512 threads):
// - 512 threads (`16` warps x `16` keys = `256`-key chunk = TWO `8x16` chunks per TG!).
// - `13,540 B <= 16,384 B` TG SRAM -> 2 TGs/core = FULL 32/32 WARPS (100% GPU occupancy)!
// - Overlaps `CONV_PRE` (`sg == 0`) with `Q & R` (`sg == 13..15`), loads `ku[8] + vu[8]` in 1 memory phase
//   with only 2 loop iterations/warp (`CK_SUB = 16`), halves `n_ch` (`n_ch == 1` up to `pos0 = 255`,
//   `n_ch == 4` single-wave across 32 cores for all SWA visits!), and is 0-bit identical to `8x16` `mr`!
// ============================================================================
// ============================================================================
// Ultra-Low-Latency 24-Core 1-Head-Per-TG Short-Context R=1 Decode (`ink_attn_decode_m1_h24`):
// - Grid: `(H = 24, 1, 1)` across 24 GPU cores (3x more cores than `Hk = 8` for `pos < 256`!).
// - TG: `256` threads (`8` warps) for `n_ch_128 == 1`, `512` threads (`16` warps) for `n_ch_128 == 2`.
// - Overlaps `K` conv (`sg == 0`), `V` conv (`sg == 1`), and `Q & R` (`sg == 2`) in parallel before Barrier #1,
//   evaluates ONLY 1 query head (`< 36` VGPRs, 1/3 ALU, 9.1 KB TG SRAM), and is 0-bit identical to `mr` / `m1_4x32`!
// ============================================================================
kernel void ink_attn_decode_m1_h24(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    (void)split_ml; (void)split_acc; (void)ctr;
    constexpr uint CK_SUB = 16u, CH128 = 128u, D = 128u;
    const uint h = tg.x;
    if (h >= p.H || p.R == 0u) return;

    const uint G        = p.H / p.Hk; // 3
    const uint kvh      = h / G;
    const uint m_head   = h - kvh * G;
    const bool is_full  = (p.flags & 1u) != 0u;
    const uint pos      = p.pos_lane[0];
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo_128 = lo / CH128;
    const uint n_ch_128 = pos / CH128 - c_lo_128 + 1u;
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;

    // 4,096 B `part_a[8][32]` + 512 B `cand_kv` + 256 B `q_tg` + 32 B `r_tg` + 64 B `part_m/l` = 4,960 B <= 8 KB (4 TGs/core = 32/32 warps)!
    // Handles `n_ch_128 = 1..4` (`pos < 512`) on `24` Q-head TGs x `256` thr (`8` warps) with 0-bit parity vs `R=8`!
    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 cand_kv[2][32];
    threadgroup bfloat4 q_tg[32];
    threadgroup bfloat  r_tg[16];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];

    const float q_sc = p.scale * LOG2E;
    if (sg < 2u) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? v_taps : k_taps;
        device const ushort* raw_p  = do_v ? v_raw  : k_raw;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? conv_ring_v : conv_ring_k;
        device ushort*       kvc_p  = do_v ? kv_cache_v  : kv_cache_k;
        const uint pj = p.pos0;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pj) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < p.pos0)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
        }
        cand_kv[sg][lane] = bfloat4(fin);
        if (m_head == 0u) {
            const ulong row = kv_row_index(pj, kvh, p, page_table);
            st_bf4(kvc_p + row * D + d4, fin);
            st_bf4(ring_p + ulong(pj % p.conv_rr) * kv_c + kvh_off, x_cur);
        }
    } else if (sg == 2u) {
        const float4 qs4 = ld_bf4(q_raw + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[lane] = q_fin;
        if (lane < 16u) r_tg[lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qv        = float4(q_tg[lane]);
    const uint2  cand_k_u2 = as_type<uint2>(cand_kv[0][lane]);
    const uint2  cand_v_u2 = as_type<uint2>(cand_kv[1][lane]);
    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);

    for (uint z = 0u; z < n_ch_128; ++z) {
        if (z > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0_my = (c_lo_128 + z) * CH128;
        const uint ch_lo = max(lo, c0_my);
        const uint ch_hi = min(pos, c0_my + CH128 - 1u);
        const uint s_lo  = max(ch_lo, c0_my + sg * CK_SUB);
        const uint s_hi  = min(ch_hi, c0_my + sg * CK_SUB + CK_SUB - 1u);
        float  m_st = -INFINITY, l_st = 0.0f;
        float4 a_st = float4(0.0f);
        if (s_lo <= s_hi) {
            for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                uint2 ku[8], vu[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    if (kp >= s_lo && kp <= s_hi) {
                        if (kp < p.pos0) {
                            const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                            ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                            vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                        } else {
                            ku[j] = cand_k_u2;
                            vu[j] = cand_v_u2;
                        }
                    } else {
                        ku[j] = uint2(0u);
                        vu[j] = uint2(0u);
                    }
                }
                float part[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(ku[j]));
                float s = rs8_sum(part, lane);
                const uint kp_l = t0 + (lane & 7u);
                const bool vis_l = (kp_l >= s_lo) && (kp_l <= s_hi);
                const uint dist = pos - kp_l;
                float relb = 0.0f;
                if (vis_l && dist < p.E_rel) {
                    device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                    const uint4 pr0 = prow[0], pr1 = prow[1];
                    const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        acc = fma(float(r_tg[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                        acc = fma(float(r_tg[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                    }
                    relb = float(bfloat(acc));
                }
                s = vis_l ? fma(s, q_sc, relb * LOG2E) : -INFINITY;
                const float mx = simd_max(s);
                if (mx != -INFINITY) {
                    const float mn = max(m_st, mx);
                    const float fac = (m_st == -INFINITY) ? 0.0f : precise::exp2(m_st - mn);
                    const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                    const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                    l_st = fma(l_st, fac, lsum);
                    float4 a = a_st * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st = a;
                    m_st = mn;
                }
            }
        }
        if (lane == 0u) {
            part_m[sg] = m_st;
            part_l[sg] = l_st;
        }
        if (l_st > 0.0f) part_a[sg][lane] = a_st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_z = -INFINITY, l_z = 0.0f;
            float4 a_z = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s];
                if (ls > 0.0f) ck_merge(m_z, l_z, a_z, part_m[s], ls, part_a[s][lane]);
            }
            if (l_z > 0.0f) ck_merge(m_tot, l_tot, a_tot, m_z, l_z, a_z);
        }
    }
    if (sg == 0u) {
        const float sink_s = bf2f(sink[h]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + h * D + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + h * D + d4, o4 * sig);
    }
}

// Batched multi-stream R=1 BF16 decode attention (`grid = (H=24, 1, B), 256T`, 1 launch per visit vs B launches!).
// 0-bit-identical to `ink_attn_decode_m1_h24` across all context lengths (SWA & Full) with zero split-KV barriers.
struct BatchAttnStreamDesc {
    device ushort*    conv_ring_k; // 0
    device ushort*    conv_ring_v; // 8
    device ushort*    kv_cache_k;  // 16
    device ushort*    kv_cache_v;  // 24
    device const int* page_table;  // 32
    uint              pos0;        // 40
    uint              row_off;     // 44 (0..63 starting global row in q/r/gate/sink/k/v/out_gated)
    uint              rcnt;        // 48 (1..6 contiguous causal rows for stream b)
    uint              pad[3];      // 52..63
};

kernel void ink_attn_decode_m1_h24_batch(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    constexpr uint CK_SUB = 16u, CH128 = 128u, D = 128u;
    const uint h = tg.x;
    const uint b = tg.z;
    if (h >= p.H || b >= p.R) return;

    const device BatchAttnStreamDesc& bd = descs[b];
    const uint pos = bd.pos0;
    const uint G        = p.H / p.Hk;
    const uint kvh      = h / G;
    const uint m_head   = h - kvh * G;
    const bool is_full  = (p.flags & 1u) != 0u;
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo_128 = lo / CH128;
    const uint n_ch_128 = pos / CH128 - c_lo_128 + 1u;
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;

    device const ushort* q_b    = q_raw     + ulong(b) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(b) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(b) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(b) * p.H;
    device const ushort* k_b    = k_raw     + ulong(b) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(b) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(b) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(b) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(b) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device const int*    ptbl   = bd.page_table;

    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 cand_kv[2][32];
    threadgroup bfloat4 q_tg[32];
    threadgroup bfloat  r_tg[16];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];

    const float q_sc = p.scale * LOG2E;
    if (sg < 2u) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? vt_b   : kt_b;
        device const ushort* raw_p  = do_v ? v_b    : k_b;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? ring_v : ring_k;
        device ushort*       kvc_p  = do_v ? kvc_v  : kvc_k;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pos) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < pos)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
        }
        cand_kv[sg][lane] = bfloat4(fin);
        if (m_head == 0u) {
            const ulong row = kv_row_index(pos, kvh, p, ptbl);
            st_bf4(kvc_p + row * D + d4, fin);
            st_bf4(ring_p + ulong(pos % p.conv_rr) * kv_c + kvh_off, x_cur);
        }
    } else if (sg == 2u) {
        const float4 qs4 = ld_bf4(q_b + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_b[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[lane] = q_fin;
        if (lane < 16u) r_tg[lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 qv        = float4(q_tg[lane]);
    const uint2  cand_k_u2 = as_type<uint2>(cand_kv[0][lane]);
    const uint2  cand_v_u2 = as_type<uint2>(cand_kv[1][lane]);
    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);

    for (uint z = 0u; z < n_ch_128; ++z) {
        if (z > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0_my = (c_lo_128 + z) * CH128;
        const uint ch_lo = max(lo, c0_my);
        const uint ch_hi = min(pos, c0_my + CH128 - 1u);
        const uint s_lo  = max(ch_lo, c0_my + sg * CK_SUB);
        const uint s_hi  = min(ch_hi, c0_my + sg * CK_SUB + CK_SUB - 1u);
        float  m_st = -INFINITY, l_st = 0.0f;
        float4 a_st = float4(0.0f);
        if (s_lo <= s_hi) {
            for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                const ulong pg_row0 = (is_full && t0 < pos) ? fast_pg_row0(t0, kvh, p, ptbl) : 0ul;
                uint2 ku[8], vu[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    if (kp >= s_lo && kp <= s_hi) {
                        if (kp < pos) {
                            const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                            ku[j] = *(device const uint2*)(kvc_k + row * D + d4);
                            vu[j] = *(device const uint2*)(kvc_v + row * D + d4);
                        } else {
                            ku[j] = cand_k_u2;
                            vu[j] = cand_v_u2;
                        }
                    } else {
                        ku[j] = uint2(0u);
                        vu[j] = uint2(0u);
                    }
                }
                float part[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(ku[j]));
                float s = rs8_sum(part, lane);
                const uint kp_l = t0 + (lane & 7u);
                const bool vis_l = (kp_l >= s_lo) && (kp_l <= s_hi);
                const uint dist = pos - kp_l;
                float relb = 0.0f;
                if (vis_l && dist < p.E_rel) {
                    device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                    const uint4 pr0 = prow[0], pr1 = prow[1];
                    const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        acc = fma(float(r_tg[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                        acc = fma(float(r_tg[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                    }
                    relb = float(bfloat(acc));
                }
                s = vis_l ? fma(s, q_sc, relb * LOG2E) : -INFINITY;
                const float mx = simd_max(s);
                if (mx != -INFINITY) {
                    const float mn = max(m_st, mx);
                    const float fac = (m_st == -INFINITY) ? 0.0f : precise::exp2(m_st - mn);
                    const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                    const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                    l_st = fma(l_st, fac, lsum);
                    float4 a = a_st * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st = a;
                    m_st = mn;
                }
            }
        }
        if (lane == 0u) {
            part_m[sg] = m_st;
            part_l[sg] = l_st;
        }
        if (l_st > 0.0f) part_a[sg][lane] = a_st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float m_z = -INFINITY, l_z = 0.0f;
            float4 a_z = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s];
                if (ls > 0.0f) ck_merge(m_z, l_z, a_z, part_m[s], ls, part_a[s][lane]);
            }
            if (l_z > 0.0f) ck_merge(m_tot, l_tot, a_tot, m_z, l_z, a_z);
        }
    }
    if (sg == 0u) {
        const float sink_s = bf2f(snk_b[h]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(g_b + h * D + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_b + h * D + d4, o4 * sig);
    }
}

// ============================================================================
// GQA-3 Batched BF16 Decode Attention (`ink_attn_decode_m1_g3_batch`):
// - Grid: `(Hk=8, 1, B)`, TG: 256T (`8` warps), 5.6 KiB TG-SRAM (4 TGs/core!).
// - Shares every BF16 KV read across all G=3 Q-heads (3x less DRAM traffic than h24_batch),
//   reads `q_tg` from SRAM (~46 regs -> zero spill), issues `ku[8]+vu[8]` together to hide
//   V latency, gates `rel_proj_t` + `relb` + `exp2` to `lane < 8u`, and uses branchless
//   contiguous 8-key tiles (`contig_8`) for both Full and SWA visits!
// ============================================================================
template <bool HAS_SPLITK>
inline void m1_g3_batch_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device const BatchAttnStreamDesc* descs,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4  (*part_a)[32],
    threadgroup bfloat4 (*cand_kv)[32],
    threadgroup bfloat4 (*q_tg)[32],
    threadgroup bfloat  (*r_tg)[16],
    threadgroup float   (*part_m)[3],
    threadgroup float   (*part_l)[3],
    threadgroup uint*   last_flag_p) {
    using namespace ad_util;
    constexpr uint G = 3u, D = 128u;
    const uint kvh = tg.x;
    const uint b   = tg.z;
    if (kvh >= p.Hk || b >= p.R) return;

    const device BatchAttnStreamDesc& bd = descs[b];
    const uint pos      = bd.pos0;
    const bool is_full  = (p.flags & 1u) != 0u;
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint tile_beg = lo >> 3u;
    const uint tile_end = (pos >> 3u) + 1u;
    const uint n_tiles  = tile_end - tile_beg;
    uint sp = 0u, active_splits = 1u;
    uint t_beg = tile_beg, t_end = tile_end;
    if constexpr (HAS_SPLITK) {
        const uint k_min_t8 = max(8u, p.pos0 * 4u);
        const bool ring_ok  = is_full || (p.ring_cap >= p.window + 1u);
        active_splits = (ngrid.y > 1u && ring_ok && n_tiles >= 2u * k_min_t8)
                            ? min(ngrid.y, n_tiles / k_min_t8) : 1u;
        sp = tg.y;
        if (sp >= active_splits) return;
        if (active_splits > 1u) {
            t_beg = tile_beg + (sp * n_tiles) / active_splits;
            t_end = tile_beg + ((sp + 1u) * n_tiles) / active_splits;
        }
    }
    const bool writer   = (!HAS_SPLITK) || (sp == active_splits - 1u);
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint h0       = kvh * G;

    device const ushort* q_b    = q_raw     + ulong(b) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(b) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(b) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(b) * p.H;
    device const ushort* k_b    = k_raw     + ulong(b) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(b) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(b) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(b) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(b) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device const int*    ptbl   = bd.page_table;

    const float q_sc = p.scale * LOG2E;
    if (sg < 2u) {
        if (writer) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? vt_b   : kt_b;
        device const ushort* raw_p  = do_v ? v_b    : k_b;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? ring_v : ring_k;
        device ushort*       kvc_p  = do_v ? kvc_v  : kvc_k;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pos) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < pos)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
        }
        cand_kv[sg][lane] = bfloat4(fin);
        const ulong row = kv_row_index(pos, kvh, p, ptbl);
        st_bf4(kvc_p + row * D + d4, fin);
        st_bf4(ring_p + ulong(pos % p.conv_rr) * kv_c + kvh_off, x_cur);
        }
    } else if (sg < 2u + G) {
        const uint m = sg - 2u;
        const uint h = h0 + m;
        const float4 qs4 = ld_bf4(q_b + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_b[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[m][lane] = q_fin;
        if (lane < 16u) r_tg[m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint2  cand_k_u2 = as_type<uint2>(cand_kv[0][lane]);
    const uint2  cand_v_u2 = as_type<uint2>(cand_kv[1][lane]);
    float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
    float  l_st[3] = {0.0f, 0.0f, 0.0f};
    float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint tile = t_beg + sg; tile < t_end; tile += 8u) {
        const uint t0 = tile << 3u;
        const bool contig_8 = (t0 >= lo) && (t0 + 7u < pos) &&
                              (is_full || ((t0 % p.ring_cap) + 7u < p.ring_cap));
        if (contig_8) {
            const ulong row0 = is_full ? fast_pg_row0(t0, kvh, p, ptbl)
                                       : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
            uint2 ku[8], vu[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const ulong rj = (row0 + j) * D + d4;
                ku[j] = *(device const uint2*)(kvc_k + rj);
                vu[j] = *(device const uint2*)(kvc_v + rj);
            }
            const bool no_rel_8 = (pos - (t0 + 7u)) >= p.E_rel;
            if (no_rel_8) {
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float4 qm = float4(q_tg[m][lane]);
                    float part[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                    const float sr  = rs8_sum(part, lane);
                    const float s   = (lane < 8u) ? (sr * q_sc) : -INFINITY;
                    const float mx  = simd_max(s);
                    const float mn  = max(m_st[m], mx);
                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                    const float ls  = simd_sum(w);
                    l_st[m] = fma(l_st[m], fac, ls);
                    float4 a = a_st[m] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[m] = a;
                    m_st[m] = mn;
                }
            } else {
                const uint dist = pos - (t0 + lane);
                const bool has_rel = (lane < 8u) && (dist < p.E_rel);
                uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                if (has_rel) {
                    device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                    pr0 = prow[0];
                    pr1 = prow[1];
                }
                const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float4 qm = float4(q_tg[m][lane]);
                    float part[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                    float s = rs8_sum(part, lane);
                    if (lane < 8u) {
                        float relb = 0.0f;
                        if (has_rel) {
                            threadgroup const bfloat* rv = &r_tg[m][0];
                            float acc = 0.0f;
                            #pragma unroll
                            for (uint jj = 0u; jj < 8u; ++jj) {
                                acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                            }
                            relb = float(bfloat(acc));
                        }
                        s = fma(s, q_sc, relb * LOG2E);
                    } else {
                        s = -INFINITY;
                    }
                    const float mx  = simd_max(s);
                    const float mn  = max(m_st[m], mx);
                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                    const float ls  = simd_sum(w);
                    l_st[m] = fma(l_st[m], fac, ls);
                    float4 a = a_st[m] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[m] = a;
                    m_st[m] = mn;
                }
            }
            continue;
        }

        const ulong pg_row0 = (is_full && t0 < pos) ? fast_pg_row0(t0, kvh, p, ptbl) : 0ul;
        uint2 ku[8], vu[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint kp = t0 + j;
            if (kp >= lo && kp <= pos) {
                if (kp < pos) {
                    const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                    ku[j] = *(device const uint2*)(kvc_k + row * D + d4);
                    vu[j] = *(device const uint2*)(kvc_v + row * D + d4);
                } else {
                    ku[j] = cand_k_u2;
                    vu[j] = cand_v_u2;
                }
            } else {
                ku[j] = uint2(0u);
                vu[j] = uint2(0u);
            }
        }
        const uint kp_l    = t0 + lane;
        const bool vis_l   = (lane < 8u) && (kp_l >= lo) && (kp_l <= pos);
        const uint dist    = pos - kp_l;
        const bool has_rel = vis_l && (dist < p.E_rel);
        uint4 pr0 = uint4(0u), pr1 = uint4(0u);
        if (has_rel) {
            device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
            pr0 = prow[0];
            pr1 = prow[1];
        }
        const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
        #pragma unroll
        for (uint m = 0u; m < 3u; ++m) {
            const float4 qm = float4(q_tg[m][lane]);
            float part[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
            float s = rs8_sum(part, lane);
            if (vis_l) {
                float relb = 0.0f;
                if (has_rel) {
                    threadgroup const bfloat* rv = &r_tg[m][0];
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                        acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                    }
                    relb = float(bfloat(acc));
                }
                s = fma(s, q_sc, relb * LOG2E);
            } else {
                s = -INFINITY;
            }
            const float mx = simd_max(s);
            if (mx != -INFINITY) {
                const float mn  = max(m_st[m], mx);
                const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                const float w   = vis_l ? precise::exp2(s - mn) : 0.0f;
                const float ls  = simd_sum(w);
                l_st[m] = fma(l_st[m], fac, ls);
                float4 a = a_st[m] * fac;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float wj = simd_shuffle(w, ushort(j));
                    if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                }
                a_st[m] = a;
                m_st[m] = mn;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        if (lane == 0u) {
            part_m[sg][m] = m_st[m];
            part_l[sg][m] = l_st[m];
        }
    }
    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l_st[m] > 0.0f) part_a[sg][lane] = a_st[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint hq = h0 + m;
            float  m_tot = -INFINITY, l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s][m];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][m], ls, part_a[s][lane]);
            }
            if (!HAS_SPLITK || active_splits == 1u) {
                const float sink_s = bf2f(snk_b[hq]) * LOG2E;
                float4 o4 = float4(0.0f);
                if (l_tot > 0.0f) {
                    const float mn = max(m_tot, sink_s);
                    const float s_kv = precise::exp2(m_tot - mn);
                    const float s_sn = precise::exp2(sink_s - mn);
                    o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                }
                const float4 g4 = ld_bf4(g_b + hq * D + d4);
                const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                st_bf4(out_b + hq * D + d4, o4 * sig);
            } else {
                const ulong base = (ulong(b) * p.H + hq) * p.num_splits + sp;
                if (lane == 0u) split_ml[base] = float2(m_tot, l_tot);
                if (l_tot > 0.0f) split_acc[base * 32ul + lane] = a_tot;
            }
        }
    }
    if constexpr (HAS_SPLITK) {
        if (active_splits == 1u) return;
        if (!ck_last_tg(ctr + b * p.Hk + kvh, active_splits, tid_tg, last_flag_p)) return;
        if (sg < 3u) {
            const uint hq = h0 + sg;
            const ulong row_base = (ulong(b) * p.H + hq) * p.num_splits;
            float  mt = -INFINITY, lt = 0.0f;
            float4 at = float4(0.0f);
            for (uint s = 0u; s < active_splits; ++s) {
                const float2 ml = split_ml[row_base + s];
                if (ml.y > 0.0f) ck_merge(mt, lt, at, ml.x, ml.y, split_acc[(row_base + s) * 32ul + lane]);
            }
            const float sink_s = bf2f(snk_b[hq]) * LOG2E;
            float4 o4 = float4(0.0f);
            if (lt > 0.0f) {
                const float mn = max(mt, sink_s);
                const float s_kv = precise::exp2(mt - mn);
                const float s_sn = precise::exp2(sink_s - mn);
                o4 = (at * s_kv) / fma(lt, s_kv, s_sn);
            }
            const float4 g4 = ld_bf4(g_b + hq * D + d4);
            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
            st_bf4(out_b + hq * D + d4, o4 * sig);
        }
    }
}

kernel void ink_attn_decode_m1_g3_batch(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 cand_kv[2][32];
    threadgroup bfloat4 q_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    m1_g3_batch_body<false>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
        q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
        descs, out_gated, nullptr, nullptr, nullptr, p, tg, uint3(1u), 0u, sg, lane,
        part_a, cand_kv, q_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_m1_g3_batch_sk(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    coherent(device) device float2* split_ml  [[buffer(15)]],
    coherent(device) device float4* split_acc [[buffer(16)]],
    device atomic_uint*  ctr          [[buffer(17)]],
    constant ad_util::AttnDecodeParams& p [[buffer(18)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 cand_kv[2][32];
    threadgroup bfloat4 q_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    m1_g3_batch_body<true>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
        q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
        descs, out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
        part_a, cand_kv, q_tg, r_tg, part_m, part_l, &last_flag);
}

// ============================================================================
// v0.7.0 Win 4 — 1-Dispatch Batched GQA-3 WHT-128 (`m1`) Quantized Decode Attention:
//   Exact 15-buffer + `AttnDecodeParams` ABI (`(Hk, 1, B) x 256`), `BatchAttnWhtStreamDesc` (96 B)
//   Supports `kv_dtype == 1` (INT8-32), `2` (`WHT128_INT8`), `3` (`WHT128_INT4`) + hot slab (`flags & 64`)
//   + SWA ring wrap + Full paged KV, sharing every compressed KV load across all 3 GQA Q heads!
// ============================================================================
struct BatchAttnWhtStreamDesc {
    device ushort*    conv_ring_k; // 0
    device ushort*    conv_ring_v; // 8
    device ushort*    kv_cache_k;  // 16
    device ushort*    kv_cache_v;  // 24
    device half*      kv_scales_k; // 32
    device half*      kv_scales_v; // 40
    device ushort*    kv_hot_bf16; // 48
    device const int* page_table;  // 56
    uint              pos0;        // 64
    uint              row_off;     // 68
    uint              rcnt;        // 72
    uint              pad[5];      // 76..95
};

template <bool HAS_SPLITK>
inline void m1_wht_g3_batch_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device const BatchAttnWhtStreamDesc* descs,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4  (*part_a)[32],
    threadgroup bfloat4 (*q_tg)[32],
    threadgroup float4  (*qw_tg)[32],
    threadgroup bfloat  (*r_tg)[16],
    threadgroup float   (*part_m)[3],
    threadgroup float   (*part_l)[3],
    threadgroup uint*   last_flag_p) {
    using namespace ad_util;
    constexpr uint G = 3u, D = 128u;
    const uint kvh = tg.x;
    const uint b   = tg.z;
    if (kvh >= p.Hk || b >= p.R) return;

    const device BatchAttnWhtStreamDesc& bd = descs[b];
    const uint pos      = bd.pos0;
    const uint ro       = bd.row_off;
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint tile_beg = lo >> 3u;
    const uint tile_end = (pos >> 3u) + 1u;
    const uint n_tiles  = tile_end - tile_beg;
    uint sp = 0u, active_splits = 1u;
    uint t_beg = tile_beg, t_end = tile_end;
    if constexpr (HAS_SPLITK) {
        const uint k_min_t8 = max(8u, p.pos0 * 4u);
        const bool ring_ok  = is_full || (p.ring_cap >= p.window + 1u);
        active_splits = (ngrid.y > 1u && ring_ok && n_tiles >= 2u * k_min_t8)
                            ? min(ngrid.y, n_tiles / k_min_t8) : 1u;
        sp = tg.y;
        if (sp >= active_splits) return;
        if (active_splits > 1u) {
            t_beg = tile_beg + (sp * n_tiles) / active_splits;
            t_end = tile_beg + ((sp + 1u) * n_tiles) / active_splits;
        }
    }
    const bool writer   = (!HAS_SPLITK) || (sp == active_splits - 1u);
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint h0       = kvh * G;

    device const ushort* q_b    = q_raw     + ulong(ro) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(ro) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(ro) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(ro) * p.H;
    device const ushort* k_b    = k_raw     + ulong(ro) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(ro) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(ro) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(ro) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(ro) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device half*         sck    = bd.kv_scales_k;
    device half*         scv    = bd.kv_scales_v;
    device ushort*       hot_bf = bd.kv_hot_bf16;
    device const int*    ptbl   = bd.page_table;

    threadgroup bfloat4 (*cand_kv)[32] = (threadgroup bfloat4 (*)[32])part_a;

    const float q_sc = p.scale * LOG2E;
    if (sg < 2u) {
        if (writer) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? vt_b      : kt_b;
        device const ushort* raw_p  = do_v ? v_b       : k_b;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? ring_v    : ring_k;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pos) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < pos)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        const ulong row = kv_row_index(pos, kvh, p, ptbl);
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
            if (uses_wht) {
                quant_store_q8(wht128_sg(fin, lane), 16u, row, D, lane, (device char*)kvc_k, sck);
            } else {
                quant_store_q8(fin, 32u, row, D, lane, (device char*)kvc_k, sck);
            }
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(fin, row, D, lane, (device uchar*)kvc_v, scv);
            } else {
                quant_store_q8(fin, 32u, row, D, lane, (device char*)kvc_v, scv);
            }
        }
        cand_kv[sg][lane] = bfloat4(fin);
        if ((p.flags & 64u) != 0u) {
            const uint slot = (pos < 4u) ? pos : (4u + (pos & 63u));
            st_bf4(hot_bf + hot_row_offset(slot, sg, kvh, p.Hk, D) + d4, fin);
        }
        st_bf4(ring_p + ulong(pos % p.conv_rr) * kv_c + kvh_off, x_cur);
        }
    } else if (sg < 2u + G) {
        const uint m = sg - 2u;
        const uint h = h0 + m;
        const float4 qs4 = ld_bf4(q_b + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_b[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[m][lane]  = q_fin;
        qw_tg[m][lane] = uses_wht ? wht128_sg(float4(q_fin), lane) : float4(q_fin);
        if (lane < 16u) r_tg[m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint2 cand_k_u2 = as_type<uint2>(cand_kv[0][lane]);
    const uint2 cand_v_u2 = as_type<uint2>(cand_kv[1][lane]);
    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb  = D / k_bsz;
    const uint v_nb  = D >> 5u;
    const bool b2    = (lane & 4u) != 0u;
    const bool b1    = (lane & 2u) != 0u;
    const bool b0    = (lane & 1u) != 0u;
    const uint sk_hi = (lane >> 2u) & 1u;
    const uint sk_l  = lane >> 3u;

    float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
    float  l_st[3] = {0.0f, 0.0f, 0.0f};
    float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint tile = t_beg + sg; tile < t_end; tile += 8u) {
        const uint t0 = tile << 3u;
        const ulong pg_row0 = (is_full && t0 < pos) ? fast_pg_row0(t0, kvh, p, ptbl) : 0ul;
        const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
        const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
        const bool fast_wht = uses_wht && (t0 >= 4u) && (t0 >= lo) && (t0 + 7u < pos) &&
                              !key_is_in_hot_slab(t0 + 7u, pos, p.flags, p.kv_dtype) &&
                              (page_contig || ring_contig);
        if (fast_wht) {
            // Unified coalesced WHT-128 Q8-K + Q4/Q8-V fast path (hits ~95% of BOTH SWA & Full tiles!)
            const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
            const uint sk_bits = as_type<uint>(*((device const half2*)(sck + row0 * 8ul) + lane));
            const half sv_my   = scv[row0 * 4ul + lane];
            uint kx[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) kx[j] = *(device const uint*)((device const char*)kvc_k + (row0 + j) * D + d4);
            auto unpk_k = [&](uint j) -> float4 {
                const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                return float4(as_type<char4>(kx[j])) * sk;
            };
            const bool tile_has_rel = (pos - (t0 + 7u)) < p.E_rel;
            const uint dist = pos - (t0 + lane);
            const bool has_rel = tile_has_rel && (lane < 8u) && (dist < p.E_rel);
            uint4 pr0 = uint4(0u), pr1 = uint4(0u);
            if (has_rel) {
                device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                pr0 = prow[0]; pr1 = prow[1];
            }
            const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};

            float w2_0[3];
            {
                float w4_0[3];
                const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) w4_0[m] = rs8_pair4(dot4_fma(qw_tg[m][lane], kf0), dot4_fma(qw_tg[m][lane], kf4), b2);
                const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qw_tg[m][lane], kf2), dot4_fma(qw_tg[m][lane], kf6), b2), b1);
            }
            float w_m[3];
            {
                float w4_1[3];
                const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) w4_1[m] = rs8_pair4(dot4_fma(qw_tg[m][lane], kf1), dot4_fma(qw_tg[m][lane], kf5), b2);
                const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float sr = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qw_tg[m][lane], kf3), dot4_fma(qw_tg[m][lane], kf7), b2), b1), b0);
                    float s = -INFINITY;
                    if (lane < 8u) {
                        float relb = 0.0f;
                        if (has_rel) {
                            threadgroup const bfloat* rv = &r_tg[m][0];
                            float acc = 0.0f;
                            #pragma unroll
                            for (uint jj = 0u; jj < 8u; ++jj) {
                                acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                            }
                            relb = float(bfloat(acc));
                        }
                        s = fma(sr, q_sc, relb * LOG2E);
                    }
                    const float mx   = simd_max(s);
                    const float mn   = max(m_st[m], mx);
                    const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                    l_st[m]  = fma(l_st[m], fac, simd_sum(w));
                    a_st[m] *= fac;
                    m_st[m]  = mn;
                    w_m[m]   = w;
                }
            }
            if (p.kv_dtype == 3u) {
                device const uint* vp4 = (device const uint*)((device const uchar*)kvc_v + row0 * 64ul);
                const uint v_shift = (lane & 1u) * 16u;
                const ushort v_l0  = ushort(lane >> 1u);
                const ushort v_l1  = ushort(16u + (lane >> 1u));
                #pragma unroll
                for (uint pv = 0u; pv < 4u; ++pv) {
                    const uint vr = vp4[pv * 32u + lane];
                    const uint u0 = simd_shuffle(vr, v_l0) >> v_shift;
                    const uint u1 = simd_shuffle(vr, v_l1) >> v_shift;
                    const uint j0 = pv * 2u, j1 = j0 + 1u;
                    {
                        const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                        const float w0 = simd_shuffle(w_m[0], ushort(j0)), w1 = simd_shuffle(w_m[1], ushort(j0)), w2 = simd_shuffle(w_m[2], ushort(j0));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                            a_st[0] = fma(float4(w0), vfj, a_st[0]); a_st[1] = fma(float4(w1), vfj, a_st[1]); a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                    {
                        const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                        const float w0 = simd_shuffle(w_m[0], ushort(j1)), w1 = simd_shuffle(w_m[1], ushort(j1)), w2 = simd_shuffle(w_m[2], ushort(j1));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                            a_st[0] = fma(float4(w0), vfj, a_st[0]); a_st[1] = fma(float4(w1), vfj, a_st[1]); a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint vxj = *(device const uint*)((device const char*)kvc_v + (row0 + j) * D + d4);
                    const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                    const float w0 = simd_shuffle(w_m[0], ushort(j)), w1 = simd_shuffle(w_m[1], ushort(j)), w2 = simd_shuffle(w_m[2], ushort(j));
                    if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                        const float4 vfj = float4(as_type<char4>(vxj)) * float(sv_h);
                        a_st[0] = fma(float4(w0), vfj, a_st[0]); a_st[1] = fma(float4(w1), vfj, a_st[1]); a_st[2] = fma(float4(w2), vfj, a_st[2]);
                    }
                }
            }
            continue;
        }

        // General path: handles hot slab, rel bias, current token `pos`, ring wrap, and INT8-32 (`kv_dtype == 1`)!
        float s_m[3];
        uint  bf_mask = 0u;
        {
            uint2 ku2[8];
            half  sk_h[8];
            uint  wht_mask = 0u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint kp = t0 + j;
                ku2[j]  = uint2(0u);
                sk_h[j] = half(0.0f);
                if (kp >= lo && kp <= pos) {
                    if (kp == pos) {
                        ku2[j] = cand_k_u2;
                        bf_mask |= (1u << j);
                    } else if (key_is_in_hot_slab(kp, pos, p.flags, p.kv_dtype)) {
                        const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                        ku2[j] = *(device const uint2*)(hot_bf + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4);
                        bf_mask |= (1u << j);
                    } else {
                        const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                                  : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                        sk_h[j]  = sck[row * k_nb + d4 / k_bsz];
                        ku2[j].x = *(device const uint*)((device const char*)kvc_k + row * D + d4);
                        if (uses_wht) wht_mask |= (1u << j);
                    }
                }
            }
            const uint kp_l    = t0 + lane;
            const bool vis_l   = (lane < 8u) && (kp_l >= lo) && (kp_l <= pos);
            const uint dist    = pos - kp_l;
            const bool has_rel = vis_l && (dist < p.E_rel);
            uint4 pr0 = uint4(0u), pr1 = uint4(0u);
            if (has_rel) {
                device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                pr0 = prow[0]; pr1 = prow[1];
            }
            const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
            #pragma unroll
            for (uint m = 0u; m < 3u; ++m) {
                const float4 qm = float4(q_tg[m][lane]), qwm = qw_tg[m][lane];
                float pm[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float4 kfj = unpack_k_quant1(ku2[j], sk_h[j], ((bf_mask >> j) & 1u) != 0u);
                    pm[j] = dot4_fma(((wht_mask >> j) & 1u) != 0u ? qwm : qm, kfj);
                }
                const float s_raw = rs8_sum(pm, lane);
                if (vis_l) {
                    float relb = 0.0f;
                    if (has_rel) {
                        threadgroup const bfloat* rv = &r_tg[m][0];
                        float acc = 0.0f;
                        #pragma unroll
                        for (uint jj = 0u; jj < 8u; ++jj) {
                            acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                            acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                        }
                        relb = float(bfloat(acc));
                    }
                    s_m[m] = fma(s_raw, q_sc, relb * LOG2E);
                } else {
                    s_m[m] = -INFINITY;
                }
            }
        }
        const float mx0 = simd_max(s_m[0]), mx1 = simd_max(s_m[1]), mx2 = simd_max(s_m[2]);
        if (mx0 != -INFINITY || mx1 != -INFINITY || mx2 != -INFINITY) {
            uint2 vu2[8];
            half  sv_h[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint kp = t0 + j;
                vu2[j] = uint2(0u); sv_h[j] = half(0.0f);
                if (kp >= lo && kp <= pos) {
                    if (kp == pos) {
                        vu2[j] = cand_v_u2;
                    } else if (((bf_mask >> j) & 1u) != 0u) {
                        const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                        vu2[j] = *(device const uint2*)(hot_bf + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4);
                    } else {
                        const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                                  : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                        sv_h[j] = scv[row * v_nb + (d4 >> 5u)];
                        if (p.kv_dtype == 3u) {
                            vu2[j].x = uint(*(device const ushort*)((device const uchar*)kvc_v + row * (D >> 1u) + lane * 2u));
                        } else {
                            vu2[j].x = *(device const uint*)((device const char*)kvc_v + row * D + d4);
                        }
                    }
                }
            }
            const float mx_arr[3] = {mx0, mx1, mx2};
            float w_m[3] = {0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint m = 0u; m < 3u; ++m) {
                if (mx_arr[m] != -INFINITY) {
                    const float mn  = max(m_st[m], mx_arr[m]);
                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                    const float w   = (s_m[m] == -INFINITY) ? 0.0f : precise::exp2(s_m[m] - mn);
                    l_st[m]  = fma(l_st[m], fac, simd_sum(w));
                    a_st[m] *= fac;
                    m_st[m]  = mn;
                    w_m[m]   = w;
                }
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const float w0 = simd_shuffle(w_m[0], ushort(j)), w1 = simd_shuffle(w_m[1], ushort(j)), w2 = simd_shuffle(w_m[2], ushort(j));
                if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                    const float4 vfj = unpack_v_quant1(vu2[j], sv_h[j], ((bf_mask >> j) & 1u) != 0u, p.kv_dtype);
                    if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                    if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                    if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        if (lane == 0u) {
            part_m[sg][m] = m_st[m];
            part_l[sg][m] = l_st[m];
        }
    }
    #pragma unroll
    for (uint m = 0u; m < 3u; ++m) {
        if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l_st[m] > 0.0f) part_a[sg][lane] = a_st[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint hq = h0 + m;
            float  m_tot = -INFINITY, l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s][m];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][m], ls, part_a[s][lane]);
            }
            if (!HAS_SPLITK || active_splits == 1u) {
                const float sink_s = bf2f(snk_b[hq]) * LOG2E;
                float4 o4 = float4(0.0f);
                if (l_tot > 0.0f) {
                    const float mn = max(m_tot, sink_s);
                    const float s_kv = precise::exp2(m_tot - mn);
                    const float s_sn = precise::exp2(sink_s - mn);
                    o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                }
                const float4 g4 = ld_bf4(g_b + hq * D + d4);
                const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                st_bf4(out_b + hq * D + d4, o4 * sig);
            } else {
                const ulong base = (ulong(b) * p.H + hq) * p.num_splits + sp;
                if (lane == 0u) split_ml[base] = float2(m_tot, l_tot);
                if (l_tot > 0.0f) split_acc[base * 32ul + lane] = a_tot;
            }
        }
    }
    if constexpr (HAS_SPLITK) {
        if (active_splits == 1u) return;
        if (!ck_last_tg(ctr + b * p.Hk + kvh, active_splits, tid_tg, last_flag_p)) return;
        if (sg < 3u) {
            const uint hq = h0 + sg;
            const ulong row_base = (ulong(b) * p.H + hq) * p.num_splits;
            float  mt = -INFINITY, lt = 0.0f;
            float4 at = float4(0.0f);
            for (uint s = 0u; s < active_splits; ++s) {
                const float2 ml = split_ml[row_base + s];
                if (ml.y > 0.0f) ck_merge(mt, lt, at, ml.x, ml.y, split_acc[(row_base + s) * 32ul + lane]);
            }
            const float sink_s = bf2f(snk_b[hq]) * LOG2E;
            float4 o4 = float4(0.0f);
            if (lt > 0.0f) {
                const float mn = max(mt, sink_s);
                const float s_kv = precise::exp2(mt - mn);
                const float s_sn = precise::exp2(sink_s - mn);
                o4 = (at * s_kv) / fma(lt, s_kv, s_sn);
            }
            const float4 g4 = ld_bf4(g_b + hq * D + d4);
            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
            st_bf4(out_b + hq * D + d4, o4 * sig);
        }
    }
}

kernel void ink_attn_decode_m1_wht_g3_batch(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnWhtStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 q_tg[3][32];
    threadgroup float4  qw_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    m1_wht_g3_batch_body<false>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
        q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
        descs, out_gated, nullptr, nullptr, nullptr, p, tg, uint3(1u), 0u, sg, lane,
        part_a, q_tg, qw_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_m1_wht_g3_batch_sk(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnWhtStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    coherent(device) device float2* split_ml  [[buffer(15)]],
    coherent(device) device float4* split_acc [[buffer(16)]],
    device atomic_uint*  ctr          [[buffer(17)]],
    constant ad_util::AttnDecodeParams& p [[buffer(18)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  part_a[8][32];
    threadgroup bfloat4 q_tg[3][32];
    threadgroup float4  qw_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    m1_wht_g3_batch_body<true>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
        q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
        descs, out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
        part_a, q_tg, qw_tg, r_tg, part_m, part_l, &last_flag);
}

// ============================================================================
// 1-Dispatch Multi-Row GQA-3 Batched BF16 Decode/Verify Attention (`row_off in 0..63`, `rcnt in 1..6`):
// - `ink_attn_decode_mr2_g3_batch` (`MAX_NR = 2`, 5.75 KiB SRAM -> 4 TGs/core, zero spill)
// - `ink_attn_decode_mr3_g3_batch` (`MAX_NR = 3`, 6.59 KiB SRAM -> 4 TGs/core, MAX_QL=5, zero spill)
// - `ink_attn_decode_mr4_g3_batch` (`MAX_NR = 4`, 7.44 KiB SRAM -> 4 TGs/core, zero spill)
// - `ink_attn_decode_mr6_g3_batch` (`MAX_NR = 6`, 9.13 KiB SRAM -> 3 TGs/core, MAX_QL=5, zero spill)
// Grid: `(Hk=8, 1, B)`, TG: 256T (`8` warps), 15 buffers + `AttnDecodeParams` (`ap.R = B`).
// Causally updates `conv_ring_k/v` and `kv_cache_k/v` for `r = 0..rcnt-1` at `pos0 + r`, and
// shares every BF16 KV load across all 3 GQA Q-heads AND all `rcnt` causal rows in 1 KV pass!
// Uses 32-lane parallel rank-16 rel-bias reduction (100% SIMD utilization, -30 VGPRs) and
// 1/2/4-group warp partitioning (every group spans <= 2 rows, <= 5..6 queries/warp -> zero spill!).
// ============================================================================
template <uint MAX_NR>
inline void mr_g3_batch_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device const BatchAttnStreamDesc* descs,
    device ushort*       out_gated,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup bfloat4 (*q_tg)[32],
    threadgroup bfloat4 (*r_tg4)[4],
    threadgroup float*   part_m,
    threadgroup float*   part_l) {
    using namespace ad_util;
    constexpr uint G = 3u, D = 128u;
    constexpr uint MAX_QL = (MAX_NR == 3u || MAX_NR == 6u) ? 5u : 6u;
    const uint kvh = tg.x;
    const uint b   = tg.z;
    if (kvh >= p.Hk || b >= p.R) return;

    const device BatchAttnStreamDesc& bd = descs[b];
    const uint pos0    = bd.pos0;
    const uint row_off = bd.row_off;
    const uint nr      = min(bd.rcnt, MAX_NR);
    if (nr == 0u) return;

    const uint pos_hi   = pos0 + nr - 1u;
    const bool is_full  = (p.flags & 1u) != 0u;
    const uint lo0      = (is_full || pos0   + 1u <= p.window) ? 0u : (pos0   + 1u - p.window);
    const uint lo_hi    = (is_full || pos_hi + 1u <= p.window) ? 0u : (pos_hi + 1u - p.window);
    const uint tile_beg = lo0 >> 3u;
    const uint tile_end = (pos_hi >> 3u) + 1u;
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint h0       = kvh * G;
    const uint nq       = nr * G;

    device const ushort* q_b    = q_raw     + ulong(row_off) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(row_off) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(row_off) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(row_off) * p.H;
    device const ushort* k_b    = k_raw     + ulong(row_off) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(row_off) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(row_off) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(row_off) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(row_off) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device const int*    ptbl   = bd.page_table;

    threadgroup bfloat4 (*cand_k)[32] = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32] = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + MAX_NR * 32u * 8u);
    threadgroup float4  (*part_a)[32] = (threadgroup float4  (*)[32])smem4;

    const float q_sc = p.scale * LOG2E;
    float4 xk_cur_sv = float4(0.0f), xv_cur_sv = float4(0.0f);
    for (uint t = sg; t < nr + nq; t += 8u) {
        if (t < nr) {
            const uint j  = t;
            const uint pj = pos0 + j;
            float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
            float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_full) {
                const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    dt_k[l] = bf2f(kt_b[toff + l]);
                    dt_v[l] = bf2f(vt_b[toff + l]);
                }
            }
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                const int src_p = int(pj) - int(l);
                float4 xk = float4(0.0f), xv = float4(0.0f);
                if (src_p >= 0) {
                    if (uint(src_p) < pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - pos0) * kv_c + kvh_off;
                        xk = ld_bf4(k_b + ro);
                        xv = ld_bf4(v_b + ro);
                    }
                }
                if (l == 0u) {
                    xk_cur_sv = xk;
                    xv_cur_sv = xv;
                    k_sum += xk;
                    v_sum += xv;
                }
                const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
                const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
                k_sum = fma(wk, xk, k_sum);
                v_sum = fma(wv, xv, v_sum);
            }
            const float4 kc = float4(bfloat4(k_sum * p.cscale));
            const float4 vc = float4(bfloat4(v_sum * p.cscale));
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
            const float4 k_fin = float4(bfloat4(kc * k_mul));
            const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
            const float4 v_fin = float4(bfloat4(vc * v_inv));
            cand_k[j][lane] = bfloat4(k_fin);
            cand_v[j][lane] = bfloat4(v_fin);
            const ulong row = kv_row_index(pj, kvh, p, ptbl);
            st_bf4(kvc_k + row * D + d4, k_fin);
            st_bf4(kvc_v + row * D + d4, v_fin);
        } else {
            const uint qi    = t - nr;
            const uint rr    = qi / G;
            const uint m     = qi - rr * G;
            const uint h     = h0 + m;
            const uint pos_r = pos0 + rr;
            const float4 qs4 = ld_bf4(q_b + ulong(rr) * (p.H * D) + h * D + d4) *
                               ld_bf4(q_l2_scale + h * D + d4);
            const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
            bfloat4 q_fin = bfloat4(qs4 * q_mul);
            float r_el = 0.0f;
            if (lane < p.d_rel) {
                r_el = bf2f(r_b[ulong(rr) * (p.H * p.d_rel) + h * p.d_rel + lane]) *
                       bf2f(rel_l2_scale[h * p.d_rel + lane]);
            }
            const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
            bfloat r_fin = bfloat(r_el * r_mul);
            if (is_full && p.tau_floor > 0u) {
                const float ratio = float(pos_r + 1u) / float(p.tau_floor);
                if (ratio > 1.0f) {
                    const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                    q_fin = bfloat4(float4(q_fin) * tau);
                    r_fin = bfloat(float(r_fin) * tau);
                }
            }
            q_tg[qi][lane] = q_fin;
            if (lane < 16u) ((threadgroup bfloat*)&r_tg4[qi][0])[lane] = r_fin;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hazard-free deferred conv_ring writes after all warps finished reading historical conv taps:
    if (sg < nr) {
        const uint rp = (pos0 + sg) % p.conv_rr;
        st_bf4(ring_k + ulong(rp) * kv_c + kvh_off, xk_cur_sv);
        st_bf4(ring_v + ulong(rp) * kv_c + kvh_off, xv_cur_sv);
    }

    // Unified 1/2/4-group warp partitioning across the 8 warps:
    // - Every group covers a contiguous slice `[q_beg, q_beg + nq_sub)` spanning AT MOST 2 rows
    //   (`row_a` and `row_a + 1`) and AT MOST `MAX_QL` queries (`<= 5` for mr3/mr6, `<= 6` for mr2/mr4 -> zero spill!).
    uint n_grp = 1u;
    if (MAX_NR >= 6u && nr >= 4u) {
        n_grp = 4u;
    } else if ((MAX_NR >= 3u && nr >= 3u) || (MAX_QL < 6u && nr >= 2u)) {
        n_grp = 2u;
    }
    const uint grp_sz  = (n_grp == 4u) ? 2u : ((n_grp == 2u) ? 4u : 8u);
    const uint grp     = (n_grp == 4u) ? (sg >> 1u) : ((n_grp == 2u) ? (sg >> 2u) : 0u);
    const uint lsg     = sg & (grp_sz - 1u);
    const uint tile_st = grp_sz;

    uint q_beg = 0u, nq_sub = nq, n_ep = nq;
    if (n_grp == 2u) {
        if (nr == 2u) {        // [3, 3] -> rows {0}, {1}
            q_beg = grp * 3u;
            nq_sub = 3u;
            n_ep = 3u;
        } else if (nr == 3u) { // [5, 4] -> rows {0,1}, {1,2}
            q_beg = grp * 5u;
            nq_sub = (grp == 0u) ? 5u : 4u;
            n_ep = 5u;
        } else {               // nr == 4: [6, 6] -> rows {0,1}, {2,3}
            q_beg = grp * 6u;
            nq_sub = 6u;
            n_ep = 6u;
        }
    } else if (n_grp == 4u) {
        if (nr == 4u) {        // [3, 3, 3, 3] -> rows {0}, {1}, {2}, {3}
            q_beg = grp * 3u;
            nq_sub = 3u;
            n_ep = 3u;
        } else if (nr == 5u) { // [4, 4, 4, 3] -> rows {0,1}, {1,2}, {2,3}, {4}
            q_beg = grp * 4u;
            nq_sub = (grp < 3u) ? 4u : 3u;
            n_ep = 4u;
        } else {               // nr == 6: [5, 4, 5, 4] -> rows {0,1}, {1,2}, {3,4}, {4,5}
            q_beg = (grp >> 1u) * 9u + (grp & 1u) * 5u;
            nq_sub = ((grp & 1u) == 0u) ? 5u : 4u;
            n_ep = 5u;
        }
    }
    const uint row_a    = q_beg / G;
    const uint split_ql = (row_a + 1u) * G - q_beg;
    const uint lane_k   = lane & 7u;
    const uint lane_seg = lane >> 3u;

    float  m_st[MAX_QL];
    float  l_st[MAX_QL];
    float4 a_st[MAX_QL];
    #pragma unroll
    for (uint ql = 0u; ql < MAX_QL; ++ql) {
        m_st[ql] = -INFINITY;
        l_st[ql] = 0.0f;
        a_st[ql] = float4(0.0f);
    }

    for (uint tile = tile_beg + lsg; tile < tile_end; tile += tile_st) {
        const uint t0 = tile << 3u;
        const bool page_ok  = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 7u < p.page_tokens));
        const bool ring_ok  = (!is_full) && (((t0 % p.ring_cap) + 7u) < p.ring_cap);
        const bool contig_8 = (t0 >= lo_hi) && (t0 + 7u < pos0) && (page_ok || ring_ok);
        if (contig_8) {
            const ulong row0 = is_full ? fast_pg_row0(t0, kvh, p, ptbl)
                                       : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
            uint2 ku[8], vu[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const ulong rj = (row0 + j) * D + d4;
                ku[j] = *(device const uint2*)(kvc_k + rj);
                vu[j] = *(device const uint2*)(kvc_v + rj);
            }
            const bool no_rel_8 = (pos0 + row_a - (t0 + 7u)) >= p.E_rel;
            if (no_rel_8) {
                #pragma unroll
                for (uint ql = 0u; ql < MAX_QL; ++ql) {
                    if (ql >= nq_sub) break;
                    const float4 qm = float4(q_tg[q_beg + ql][lane]);
                    float part[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                    const float sr  = rs8_sum(part, lane);
                    const float s   = (lane < 8u) ? (sr * q_sc) : -INFINITY;
                    const float mx  = simd_max(s);
                    const float mn  = max(m_st[ql], mx);
                    const float fac = (m_st[ql] == -INFINITY) ? 0.0f : precise::exp2(m_st[ql] - mn);
                    const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                    const float ls  = simd_sum(w);
                    l_st[ql] = fma(l_st[ql], fac, ls);
                    float4 a = a_st[ql] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[ql] = a;
                    m_st[ql] = mn;
                }
            } else {
                float4 pv = float4(0.0f);
                #pragma unroll
                for (uint ql = 0u; ql < MAX_QL; ++ql) {
                    if (ql >= nq_sub) break;
                    if (ql == 0u || ql == split_ql) {
                        const uint rr = (ql < split_ql) ? row_a : (row_a + 1u);
                        const uint dist_k = (pos0 + rr) - (t0 + lane_k);
                        const uint2 pr_seg = (dist_k < p.E_rel)
                            ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                            : uint2(0u);
                        pv = float4(as_type<bfloat4>(pr_seg));
                    }
                    const uint qi = q_beg + ql;
                    const float4 qm = float4(q_tg[qi][lane]);
                    float part[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                    const float sr = rs8_sum(part, lane);
                    float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv);
                    rel_p += simd_shuffle_xor(rel_p, ushort(8));
                    rel_p += simd_shuffle_xor(rel_p, ushort(16));
                    const float s   = (lane < 8u) ? fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E) : -INFINITY;
                    const float mx  = simd_max(s);
                    const float mn  = max(m_st[ql], mx);
                    const float fac = (m_st[ql] == -INFINITY) ? 0.0f : precise::exp2(m_st[ql] - mn);
                    const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                    const float ls  = simd_sum(w);
                    l_st[ql] = fma(l_st[ql], fac, ls);
                    float4 a = a_st[ql] * fac;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float wj = simd_shuffle(w, ushort(j));
                        a = fma(float4(wj), u2_to_f4(vu[j]), a);
                    }
                    a_st[ql] = a;
                    m_st[ql] = mn;
                }
            }
            continue;
        }

        // General boundary / ring-wrap / candidate tile:
        uint2 ku[8], vu[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint kp = t0 + j;
            if (kp >= lo0 && kp <= pos_hi) {
                if (kp < pos0) {
                    const ulong row = kv_row_index(kp, kvh, p, ptbl);
                    ku[j] = *(device const uint2*)(kvc_k + row * D + d4);
                    vu[j] = *(device const uint2*)(kvc_v + row * D + d4);
                } else {
                    const uint cj = kp - pos0;
                    ku[j] = as_type<uint2>(cand_k[cj][lane]);
                    vu[j] = as_type<uint2>(cand_v[cj][lane]);
                }
            } else {
                ku[j] = uint2(0u);
                vu[j] = uint2(0u);
            }
        }
        const uint kp_k = t0 + lane_k;
        bool vis_k = false;
        float4 pv = float4(0.0f);
        #pragma unroll
        for (uint ql = 0u; ql < MAX_QL; ++ql) {
            if (ql >= nq_sub) break;
            if (ql == 0u || ql == split_ql) {
                const uint rr = (ql < split_ql) ? row_a : (row_a + 1u);
                const uint pos_r = pos0 + rr;
                const uint lo_r  = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
                vis_k = (kp_k >= lo_r) && (kp_k <= pos_r);
                const uint dist_k = pos_r - kp_k;
                const uint2 pr_seg = (vis_k && dist_k < p.E_rel)
                    ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                    : uint2(0u);
                pv = float4(as_type<bfloat4>(pr_seg));
            }
            const uint qi = q_beg + ql;
            const float4 qm = float4(q_tg[qi][lane]);
            float part[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
            const float sr = rs8_sum(part, lane);
            float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv);
            rel_p += simd_shuffle_xor(rel_p, ushort(8));
            rel_p += simd_shuffle_xor(rel_p, ushort(16));
            const bool vis_l = (lane < 8u) && vis_k;
            const float s  = vis_l ? fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E) : -INFINITY;
            const float mx = simd_max(s);
            if (mx != -INFINITY) {
                const float mn  = max(m_st[ql], mx);
                const float fac = (m_st[ql] == -INFINITY) ? 0.0f : precise::exp2(m_st[ql] - mn);
                const float w   = vis_l ? precise::exp2(s - mn) : 0.0f;
                const float ls  = simd_sum(w);
                l_st[ql] = fma(l_st[ql], fac, ls);
                float4 a = a_st[ql] * fac;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float wj = simd_shuffle(w, ushort(j));
                    if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                }
                a_st[ql] = a;
                m_st[ql] = mn;
            }
        }
    }

    // Epilogue: warp reduction + sink + sigmoid gate.
    // All `n_grp` group leaders (`lsg == 0`) merge & store in parallel!
    #pragma unroll
    for (uint ql = 0u; ql < MAX_QL; ++ql) {
        if (ql >= n_ep) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool active_ql = (ql < nq_sub);
        if (lane == 0u) {
            part_m[sg] = active_ql ? m_st[ql] : -INFINITY;
            part_l[sg] = active_ql ? l_st[ql] : 0.0f;
        }
        if (active_ql && l_st[ql] > 0.0f) part_a[sg][lane] = a_st[ql];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lsg == 0u && active_ql) {
            const uint qi = q_beg + ql;
            const uint rr = qi / G;
            const uint hq = h0 + (qi - rr * G);
            const uint s_beg = grp * grp_sz;
            const uint s_end = s_beg + grp_sz;
            float  m_tot = -INFINITY, l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            for (uint s = s_beg; s < s_end; ++s) {
                const float ls = part_l[s];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s], ls, part_a[s][lane]);
            }
            const float sink_s = bf2f(snk_b[ulong(rr) * p.H + hq]) * LOG2E;
            float4 o4 = float4(0.0f);
            if (l_tot > 0.0f) {
                const float mn = max(m_tot, sink_s);
                const float s_kv = precise::exp2(m_tot - mn);
                const float s_sn = precise::exp2(sink_s - mn);
                o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
            }
            const float4 g4 = ld_bf4(g_b + ulong(rr) * (p.H * D) + hq * D + d4);
            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
            st_bf4(out_b + ulong(rr) * (p.H * D) + hq * D + d4, o4 * sig);
        }
    }
}

kernel void ink_attn_decode_mr2_g3_batch_simt(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 4096 B smem4 + 1536 B q_tg + 192 B r_tg4 + 64 B part_m/l = 5888 B <= 8 KiB (4 TGs/core!)
    threadgroup float4  smem4[8 * 32];
    threadgroup bfloat4 q_tg[6][32];
    threadgroup bfloat4 r_tg4[6][4];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];
    mr_g3_batch_body<2u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                         q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                         descs, out_gated, p, tg, sg, lane,
                         smem4, q_tg, r_tg4, part_m, part_l);
}

kernel void ink_attn_decode_mr3_g3_batch_simt(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 4096 B smem4 + 2304 B q_tg + 288 B r_tg4 + 64 B part_m/l = 6752 B <= 8 KiB (4 TGs/core, MAX_QL=5!)
    threadgroup float4  smem4[8 * 32];
    threadgroup bfloat4 q_tg[9][32];
    threadgroup bfloat4 r_tg4[9][4];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];
    mr_g3_batch_body<3u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                         q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                         descs, out_gated, p, tg, sg, lane,
                         smem4, q_tg, r_tg4, part_m, part_l);
}

kernel void ink_attn_decode_mr4_g3_batch_simt(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 4096 B smem4 + 3072 B q_tg + 384 B r_tg4 + 64 B part_m/l = 7616 B <= 8 KiB (4 TGs/core!)
    threadgroup float4  smem4[8 * 32];
    threadgroup bfloat4 q_tg[12][32];
    threadgroup bfloat4 r_tg4[12][4];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];
    mr_g3_batch_body<4u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                         q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                         descs, out_gated, p, tg, sg, lane,
                         smem4, q_tg, r_tg4, part_m, part_l);
}

kernel void ink_attn_decode_mr6_g3_batch_simt(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device const BatchAttnStreamDesc* descs [[buffer(13)]],
    device ushort*       out_gated    [[buffer(14)]],
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 4096 B smem4 + 4608 B q_tg + 576 B r_tg4 + 64 B part_m/l = 9344 B <= 10.6 KiB (3 TGs/core, MAX_QL=5!)
    threadgroup float4  smem4[8 * 32];
    threadgroup bfloat4 q_tg[18][32];
    threadgroup bfloat4 r_tg4[18][4];
    threadgroup float   part_m[8];
    threadgroup float   part_l[8];
    mr_g3_batch_body<6u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                         q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                         descs, out_gated, p, tg, sg, lane,
                         smem4, q_tg, r_tg4, part_m, part_l);
}

// ============================================================================
// v0.8.0 Goldmine 3 — 1-Dispatch Multi-Row Batched WHT-128 GQA-3 Quantized Decode/Verify:
//   - `ink_attn_decode_mr2_wht_g3_batch` (`MAX_NR = 2`,  7.4 KiB SRAM -> 4 TGs/core, 0 spill)
//   - `ink_attn_decode_mr3_wht_g3_batch` (`MAX_NR = 3`,  9.0 KiB SRAM -> 3 TGs/core, 0 spill)
//   - `ink_attn_decode_mr4_wht_g3_batch` (`MAX_NR = 4`, 10.7 KiB SRAM -> 3 TGs/core, 0 spill)
//   - `ink_attn_decode_mr6_wht_g3_batch` (`MAX_NR = 6`, 13.9 KiB SRAM -> 2 TGs/core, 0 spill)
// Exact 15-buffer + `AttnDecodeParams` (`(Hk=8, 1, B) x 256`) + 96-byte `BatchAttnWhtStreamDesc` ABI
// matching `ink_attn_decode_m1_wht_g3_batch`. Every warp owns strictly 1 row (3 GQA Q-heads = 18 accum
// floats, zero register spill!) across power-of-2 warp groups (`1/2/4` groups -> 100% warp utilization,
// shared core L1 cache across all rows, 32-lane parallel rank-16 rel-bias, zero `float4 kf[8]` array!).
// ============================================================================
template <uint MAX_NR>
inline void mr_wht_g3_batch_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device const BatchAttnWhtStreamDesc* descs,
    device ushort*       out_gated,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup float4  (*qw_tg)[32],
    threadgroup bfloat4 (*r_tg4)[4],
    threadgroup float*   part_m,
    threadgroup float*   part_l) {
    using namespace ad_util;
    constexpr uint G = 3u, D = 128u;
    const uint kvh = tg.x;
    const uint b   = tg.z;
    if (kvh >= p.Hk || b >= p.R) return;

    const device BatchAttnWhtStreamDesc& bd = descs[b];
    const uint pos0    = bd.pos0;
    const uint row_off = bd.row_off;
    const uint nr      = min(bd.rcnt, MAX_NR);
    if (nr == 0u) return;

    const bool is_full  = (p.flags & 1u) != 0u;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint h0       = kvh * G;
    const uint nq       = nr * G;

    device const ushort* q_b    = q_raw     + ulong(row_off) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(row_off) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(row_off) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(row_off) * p.H;
    device const ushort* k_b    = k_raw     + ulong(row_off) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(row_off) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(row_off) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(row_off) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(row_off) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device half*         sck    = bd.kv_scales_k;
    device half*         scv    = bd.kv_scales_v;
    device ushort*       hot_bf = bd.kv_hot_bf16;
    device const int*    ptbl   = bd.page_table;

    // smem4 (4096 B) holds cand_k[MAX_NR][32] + cand_v[MAX_NR][32] (<= 3072 B), then part_a on final step!
    threadgroup bfloat4 (*cand_k)[32] = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32] = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + MAX_NR * 32u * 8u);

    const float q_sc = p.scale * LOG2E;
    float4 xk_cur_sv = float4(0.0f), xv_cur_sv = float4(0.0f);
    for (uint t = sg; t < nr + nq; t += 8u) {
        if (t < nr) {
            const uint j  = t;
            const uint pj = pos0 + j;
            float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
            float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_full) {
                const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    dt_k[l] = bf2f(kt_b[toff + l]);
                    dt_v[l] = bf2f(vt_b[toff + l]);
                }
            }
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                const int src_p = int(pj) - int(l);
                float4 xk = float4(0.0f), xv = float4(0.0f);
                if (src_p >= 0) {
                    if (uint(src_p) < pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - pos0) * kv_c + kvh_off;
                        xk = ld_bf4(k_b + ro);
                        xv = ld_bf4(v_b + ro);
                    }
                }
                if (l == 0u) {
                    xk_cur_sv = xk;
                    xv_cur_sv = xv;
                    k_sum += xk;
                    v_sum += xv;
                }
                const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
                const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
                k_sum = fma(wk, xk, k_sum);
                v_sum = fma(wv, xv, v_sum);
            }
            const float4 kc = float4(bfloat4(k_sum * p.cscale));
            const float4 vc = float4(bfloat4(v_sum * p.cscale));
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
            const float4 k_fin = float4(bfloat4(kc * k_mul));
            const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
            const float4 v_fin = float4(bfloat4(vc * v_inv));
            cand_k[j][lane] = bfloat4(k_fin);
            cand_v[j][lane] = bfloat4(v_fin);

            const ulong row = kv_row_index(pj, kvh, p, ptbl);
            if (uses_wht) {
                quant_store_q8(wht128_sg(k_fin, lane), 16u, row, D, lane, (device char*)kvc_k, sck);
            } else {
                quant_store_q8(k_fin, 32u, row, D, lane, (device char*)kvc_k, sck);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v_fin, row, D, lane, (device uchar*)kvc_v, scv);
            } else {
                quant_store_q8(v_fin, 32u, row, D, lane, (device char*)kvc_v, scv);
            }
        } else {
            const uint qi    = t - nr;
            const uint rr    = qi / G;
            const uint m     = qi - rr * G;
            const uint h     = h0 + m;
            const uint pos_r = pos0 + rr;
            const float4 qs4 = ld_bf4(q_b + ulong(rr) * (p.H * D) + h * D + d4) *
                               ld_bf4(q_l2_scale + h * D + d4);
            const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
            bfloat4 q_fin = bfloat4(qs4 * q_mul);
            float r_el = 0.0f;
            if (lane < p.d_rel) {
                r_el = bf2f(r_b[ulong(rr) * (p.H * p.d_rel) + h * p.d_rel + lane]) *
                       bf2f(rel_l2_scale[h * p.d_rel + lane]);
            }
            const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
            bfloat r_fin = bfloat(r_el * r_mul);
            if (is_full && p.tau_floor > 0u) {
                const float ratio = float(pos_r + 1u) / float(p.tau_floor);
                if (ratio > 1.0f) {
                    const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                    q_fin = bfloat4(float4(q_fin) * tau);
                    r_fin = bfloat(float(r_fin) * tau);
                }
            }
            qw_tg[qi][lane] = uses_wht ? wht128_sg(float4(q_fin), lane) : float4(q_fin);
            if (lane < 16u) ((threadgroup bfloat*)&r_tg4[qi][0])[lane] = r_fin;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hazard-free deferred conv_ring writes after all warps finished reading historical conv taps:
    if (sg < nr) {
        const uint rp = (pos0 + sg) % p.conv_rr;
        st_bf4(ring_k + ulong(rp) * kv_c + kvh_off, xk_cur_sv);
        st_bf4(ring_v + ulong(rp) * kv_c + kvh_off, xv_cur_sv);
    }

    const uint k_bsz    = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb     = D / k_bsz;
    const uint v_nb     = D >> 5u;
    const uint lane_k   = lane & 7u;
    const uint lane_seg = lane >> 3u;
    const bool b2       = (lane & 4u) != 0u;
    const bool b1       = (lane & 2u) != 0u;
    const bool b0       = (lane & 1u) != 0u;
    const uint sk_hi    = (lane >> 2u) & 1u;
    const uint sk_l     = lane >> 3u;

    // Power-of-2 row schedule (100% warp utilization, strictly 3 GQA Q-heads/warp -> <= 48 VGPRs, 0 spill!):
    //   nr=1: [1] | nr=2: [2] | nr=3: [2, 1] | nr=4: [4] | nr=5: [4, 1] | nr=6: [4, 2]
    const uint n_steps = (nr == 1u || nr == 2u || nr == 4u) ? 1u : 2u;
    for (uint step = 0u; step < n_steps; ++step) {
        uint r_base = 0u, r_cnt = nr;
        if (step == 0u) {
            r_base = 0u;
            r_cnt  = (nr >= 4u) ? 4u : ((nr >= 2u) ? 2u : 1u);
        } else {
            r_base = (nr >= 4u) ? 4u : 2u;
            r_cnt  = nr - r_base; // 1 or 2
        }
        const uint grp_sz  = (r_cnt == 4u) ? 2u : ((r_cnt == 2u) ? 4u : 8u);
        const uint grp     = (r_cnt == 4u) ? (sg >> 1u) : ((r_cnt == 2u) ? (sg >> 2u) : 0u);
        const uint lsg     = sg & (grp_sz - 1u);
        const uint rr      = r_base + grp;
        const uint q_base  = rr * G;
        const uint pos_r   = pos0 + rr;
        const uint lo_r    = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
        const uint tile_beg = lo_r >> 3u;
        const uint tile_end = (pos_r >> 3u) + 1u;

        float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l_st[3] = {0.0f, 0.0f, 0.0f};
        float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

        for (uint tile = tile_beg + lsg; tile < tile_end; tile += grp_sz) {
            const uint t0 = tile << 3u;
            const ulong pg_row0 = (is_full && t0 < pos0) ? fast_pg_row0(t0, kvh, p, ptbl) : 0ul;
            const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
            const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
            const bool fast_wht = uses_wht && (t0 >= 4u) && (t0 >= lo_r) && (t0 + 7u < pos0) &&
                                  !key_is_in_hot_slab(t0 + 7u, pos_r, p.flags, p.kv_dtype) &&
                                  (page_contig || ring_contig);
            if (fast_wht) {
                const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                const uint sk_bits = as_type<uint>(*((device const half2*)(sck + row0 * 8ul) + lane));
                const half sv_my   = scv[row0 * 4ul + lane];
                uint kx[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) kx[j] = *(device const uint*)((device const char*)kvc_k + (row0 + j) * D + d4);
                auto unpk_k = [&](uint j) -> float4 {
                    const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                    const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                    return float4(as_type<char4>(kx[j])) * sk;
                };
                const bool has_rel_tile = (pos_r - (t0 + 7u)) < p.E_rel;
                float4 pv = float4(0.0f);
                if (has_rel_tile) {
                    const uint dist_k = pos_r - (t0 + lane_k);
                    const uint2 pr_seg = (dist_k < p.E_rel)
                        ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                        : uint2(0u);
                    pv = float4(as_type<bfloat4>(pr_seg));
                }

                float w2_0[3];
                {
                    float w4_0[3];
                    const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                    }
                    const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                    }
                }
                float w_m[3];
                {
                    float w4_1[3];
                    const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                    }
                    const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const uint qi = q_base + m;
                        const float4 qwm = qw_tg[qi][lane];
                        const float sr = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                        float s = -INFINITY;
                        if (has_rel_tile) {
                            float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv);
                            rel_p += simd_shuffle_xor(rel_p, ushort(8));
                            rel_p += simd_shuffle_xor(rel_p, ushort(16));
                            if (lane < 8u) s = fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E);
                        } else {
                            if (lane < 8u) s = sr * q_sc;
                        }
                        const float mx  = simd_max(s);
                        const float mn  = max(m_st[m], mx);
                        const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                        const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                        l_st[m]  = fma(l_st[m], fac, simd_sum(w));
                        a_st[m] *= fac;
                        m_st[m]  = mn;
                        w_m[m]   = w;
                    }
                }
                if (p.kv_dtype == 3u) {
                    device const uint* vp4 = (device const uint*)((device const uchar*)kvc_v + row0 * 64ul);
                    const uint v_shift = (lane & 1u) * 16u;
                    const ushort v_l0  = ushort(lane >> 1u);
                    const ushort v_l1  = ushort(16u + (lane >> 1u));
                    #pragma unroll
                    for (uint pv_i = 0u; pv_i < 4u; ++pv_i) {
                        const uint vr = vp4[pv_i * 32u + lane];
                        const uint u0 = simd_shuffle(vr, v_l0) >> v_shift;
                        const uint u1 = simd_shuffle(vr, v_l1) >> v_shift;
                        const uint j0 = pv_i * 2u, j1 = j0 + 1u;
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                            const float w0 = simd_shuffle(w_m[0], ushort(j0));
                            const float w1 = simd_shuffle(w_m[1], ushort(j0));
                            const float w2 = simd_shuffle(w_m[2], ushort(j0));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                                a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                            const float w0 = simd_shuffle(w_m[0], ushort(j1));
                            const float w1 = simd_shuffle(w_m[1], ushort(j1));
                            const float w2 = simd_shuffle(w_m[2], ushort(j1));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                                a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint vxj = *(device const uint*)((device const char*)kvc_v + (row0 + j) * D + d4);
                        const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                        const float w0 = simd_shuffle(w_m[0], ushort(j));
                        const float w1 = simd_shuffle(w_m[1], ushort(j));
                        const float w2 = simd_shuffle(w_m[2], ushort(j));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            const float4 vfj = float4(as_type<char4>(vxj)) * float(sv_h);
                            a_st[0] = fma(float4(w0), vfj, a_st[0]);
                            a_st[1] = fma(float4(w1), vfj, a_st[1]);
                            a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                }
                continue;
            }

            // General tile (~1.5% of tiles): sinks, hot-48, candidates >= pos0, ring/page boundary, or Q8_B32.
            // Zero `float4 kf[8]` array -> keeps kernel VGPR footprint <= 48 across ALL paths!
            auto load_gen_k = [&](uint j) -> float4 {
                const uint kp = t0 + j;
                if (kp < lo_r || kp > pos_r) return float4(0.0f);
                if (kp >= pos0) {
                    const uint jc = kp - pos0;
                    const float4 kb = float4(cand_k[jc][lane]);
                    const float4 kw = uses_wht ? wht128_sg(kb, lane) : kb;
                    if (((p.flags & 64u) != 0u) || (jc == rr)) return kw;
                    half hsk;
                    const char4 kq = quant_pack_q8(kw, k_bsz, hsk);
                    return float4(kq) * float(hsk);
                }
                if (key_is_in_hot_slab(kp, pos_r, p.flags, p.kv_dtype)) {
                    const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                    const float4 kb = u2_to_f4(*(device const uint2*)(hot_bf + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4));
                    return uses_wht ? wht128_sg(kb, lane) : kb;
                }
                const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                          : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                const half skh  = sck[row * k_nb + d4 / k_bsz];
                const uint kxj  = *(device const uint*)((device const char*)kvc_k + row * D + d4);
                return float4(as_type<char4>(kxj)) * float(skh);
            };

            const uint kp_k   = t0 + lane_k;
            const bool vis_k  = (kp_k >= lo_r) && (kp_k <= pos_r);
            const uint dist_k = vis_k ? (pos_r - kp_k) : p.E_rel;
            const uint2 pr_seg = (vis_k && dist_k < p.E_rel)
                ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                : uint2(0u);
            const float4 pv  = float4(as_type<bfloat4>(pr_seg));
            const bool vis_l = (lane < 8u) && vis_k;

            float w2_0[3];
            {
                float w4_0[3];
                const float4 kf0 = load_gen_k(0u), kf4 = load_gen_k(4u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float4 qwm = qw_tg[q_base + m][lane];
                    w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                }
                const float4 kf2 = load_gen_k(2u), kf6 = load_gen_k(6u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float4 qwm = qw_tg[q_base + m][lane];
                    w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                }
            }
            float w_m[3] = {0.0f, 0.0f, 0.0f};
            bool any_vis = false;
            {
                float w4_1[3];
                const float4 kf1 = load_gen_k(1u), kf5 = load_gen_k(5u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float4 qwm = qw_tg[q_base + m][lane];
                    w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                }
                const float4 kf3 = load_gen_k(3u), kf7 = load_gen_k(7u);
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const uint qi = q_base + m;
                    const float4 qwm = qw_tg[qi][lane];
                    const float sr = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                    float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv);
                    rel_p += simd_shuffle_xor(rel_p, ushort(8));
                    rel_p += simd_shuffle_xor(rel_p, ushort(16));
                    const float s  = vis_l ? fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E) : -INFINITY;
                    const float mx = simd_max(s);
                    if (mx != -INFINITY) {
                        const float mn  = max(m_st[m], mx);
                        const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                        const float w   = vis_l ? precise::exp2(s - mn) : 0.0f;
                        l_st[m]  = fma(l_st[m], fac, simd_sum(w));
                        a_st[m] *= fac;
                        m_st[m]  = mn;
                        w_m[m]   = w;
                        any_vis  = true;
                    }
                }
            }
            if (any_vis) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    if (kp >= lo_r && kp <= pos_r) {
                        const float w0 = simd_shuffle(w_m[0], ushort(j));
                        const float w1 = simd_shuffle(w_m[1], ushort(j));
                        const float w2 = simd_shuffle(w_m[2], ushort(j));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            float4 vfj;
                            if (kp >= pos0) {
                                const uint jc = kp - pos0;
                                const float4 vb = float4(cand_v[jc][lane]);
                                if (((p.flags & 64u) != 0u) || (jc == rr)) {
                                    vfj = vb;
                                } else if (p.kv_dtype == 3u) {
                                    half hsv;
                                    const ushort vq = quant_pack_v_q4(vb, hsv);
                                    vfj = unpack_v_quant1(uint2(uint(vq), 0u), hsv, false, 3u);
                                } else {
                                    half hsv;
                                    const char4 vq = quant_pack_q8(vb, 32u, hsv);
                                    vfj = float4(vq) * float(hsv);
                                }
                            } else if (key_is_in_hot_slab(kp, pos_r, p.flags, p.kv_dtype)) {
                                const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                vfj = u2_to_f4(*(device const uint2*)(hot_bf + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4));
                            } else {
                                const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                                          : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                const half svh = scv[row * v_nb + (d4 >> 5u)];
                                const uint vx  = (p.kv_dtype == 3u)
                                    ? uint(*(device const ushort*)((device const uchar*)kvc_v + row * (D >> 1u) + lane * 2u))
                                    : *(device const uint*)((device const char*)kvc_v + row * D + d4);
                                vfj = unpack_v_quant1(uint2(vx, 0u), svh, false, p.kv_dtype);
                            }
                            if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                            if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                            if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                }
            }
        }

        // Epilogue for this step: merge across each row's `grp_sz` warps + sink + sigmoid gate.
        // On non-final steps (`step + 1 < n_steps`), preserve `smem4` (`cand_k/v`) by staging `part_a`
        // inside the dead `qw_tg[0..r_cnt*3-1]` region (`6 KiB` for r_cnt=4, `3 KiB` -> 2 turns of `2 KiB` for r_cnt=2)!
        const bool last_step = (step + 1u == n_steps);
        if (last_step && (p.flags & 64u) != 0u) {
            // Hazard-free deferred hot_bf write after all warps finish reading historical hot_bf (before smem4 reuse!):
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nr) {
                const uint pj = pos0 + sg;
                const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                st_bf4(hot_bf + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4, float4(cand_k[sg][lane]));
                st_bf4(hot_bf + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4, float4(cand_v[sg][lane]));
            }
        }
        const bool two_turn  = (!last_step) && (r_cnt == 2u);
        threadgroup float4 (*part_a)[32] = last_step
            ? (threadgroup float4 (*)[32])smem4
            : (threadgroup float4 (*)[32])&qw_tg[0][0];

        #pragma unroll
        for (uint m = 0u; m < 3u; ++m) {
            const uint hq = h0 + m;
            if (!two_turn) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    part_m[sg] = m_st[m];
                    part_l[sg] = l_st[m];
                }
                if (l_st[m] > 0.0f) part_a[sg][lane] = a_st[m];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lsg == 0u) {
                    const uint s_beg = grp * grp_sz;
                    const uint s_end = s_beg + grp_sz;
                    float  m_tot = -INFINITY, l_tot = 0.0f;
                    float4 a_tot = float4(0.0f);
                    for (uint s = s_beg; s < s_end; ++s) {
                        const float ls = part_l[s];
                        if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s], ls, part_a[s][lane]);
                    }
                    const float sink_s = bf2f(snk_b[ulong(rr) * p.H + hq]) * LOG2E;
                    float4 o4 = float4(0.0f);
                    if (l_tot > 0.0f) {
                        const float mn = max(m_tot, sink_s);
                        const float s_kv = precise::exp2(m_tot - mn);
                        const float s_sn = precise::exp2(sink_s - mn);
                        o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                    }
                    const float4 g4 = ld_bf4(g_b + ulong(rr) * (p.H * D) + hq * D + d4);
                    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                    st_bf4(out_b + ulong(rr) * (p.H * D) + hq * D + d4, o4 * sig);
                }
            } else {
                for (uint gt = 0u; gt < 2u; ++gt) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (grp == gt) {
                        if (lane == 0u) {
                            part_m[lsg] = m_st[m];
                            part_l[lsg] = l_st[m];
                        }
                        if (l_st[m] > 0.0f) part_a[lsg][lane] = a_st[m];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (grp == gt && lsg == 0u) {
                        float  m_tot = -INFINITY, l_tot = 0.0f;
                        float4 a_tot = float4(0.0f);
                        for (uint s = 0u; s < 4u; ++s) {
                            const float ls = part_l[s];
                            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s], ls, part_a[s][lane]);
                        }
                        const float sink_s = bf2f(snk_b[ulong(rr) * p.H + hq]) * LOG2E;
                        float4 o4 = float4(0.0f);
                        if (l_tot > 0.0f) {
                            const float mn = max(m_tot, sink_s);
                            const float s_kv = precise::exp2(m_tot - mn);
                            const float s_sn = precise::exp2(sink_s - mn);
                            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                        }
                        const float4 g4 = ld_bf4(g_b + ulong(rr) * (p.H * D) + hq * D + d4);
                        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                        st_bf4(out_b + ulong(rr) * (p.H * D) + hq * D + d4, o4 * sig);
                    }
                }
            }
        }
    }
}

#define DEFINE_MR_WHT_G3_BATCH(NAME, MAX_NR, NQ_MAX)                                               \
kernel void NAME(                                                                                  \
    device const ushort* q_raw        [[buffer(0)]],                                               \
    device const ushort* r_raw        [[buffer(1)]],                                               \
    device const ushort* gate         [[buffer(2)]],                                               \
    device const ushort* sink         [[buffer(3)]],                                               \
    device const ushort* k_raw        [[buffer(4)]],                                               \
    device const ushort* v_raw        [[buffer(5)]],                                               \
    device const ushort* k_taps       [[buffer(6)]],                                               \
    device const ushort* v_taps       [[buffer(7)]],                                               \
    device const ushort* q_l2_scale   [[buffer(8)]],                                               \
    device const ushort* rel_l2_scale [[buffer(9)]],                                               \
    device const ushort* rel_proj_t   [[buffer(10)]],                                              \
    device const ushort* k_sconv_w    [[buffer(11)]],                                              \
    device const ushort* v_sconv_w    [[buffer(12)]],                                              \
    device const BatchAttnWhtStreamDesc* descs [[buffer(13)]],                                     \
    device ushort*       out_gated    [[buffer(14)]],                                              \
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],                                          \
    uint3 tg     [[threadgroup_position_in_grid]],                                                 \
    uint  sg     [[simdgroup_index_in_threadgroup]],                                               \
    uint  lane   [[thread_index_in_simdgroup]]) {                                                  \
    threadgroup float4  smem4[8 * 32];                                                             \
    threadgroup float4  qw_tg[NQ_MAX][32];                                                         \
    threadgroup bfloat4 r_tg4[NQ_MAX][4];                                                          \
    threadgroup float   part_m[8];                                                                 \
    threadgroup float   part_l[8];                                                                 \
    mr_wht_g3_batch_body<MAX_NR>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,           \
                                 q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,       \
                                 descs, out_gated, p, tg, sg, lane,                                \
                                 smem4, qw_tg, r_tg4, part_m, part_l);                             \
}

DEFINE_MR_WHT_G3_BATCH(ink_attn_decode_mr2_wht_g3_batch_simt, 2u,  6)
DEFINE_MR_WHT_G3_BATCH(ink_attn_decode_mr3_wht_g3_batch_simt, 3u,  9)
DEFINE_MR_WHT_G3_BATCH(ink_attn_decode_mr4_wht_g3_batch_simt, 4u, 12)
DEFINE_MR_WHT_G3_BATCH(ink_attn_decode_mr6_wht_g3_batch_simt, 6u, 18)

// ============================================================================
// v0.9.0 Goldmine 3B — Lean <=56-VGPR 2-Row Warp-Shared WHT-128 Batch Attention (`mr{2,3,4,6}_wht_g3_batch_v090`):
// - Exact 15-buffer ABI + `(Hk=8, 1, B) x 256` launch grid!
// - Strictly `RC = 2` rows/warp (`6` Q heads/warp, streaming `4` keys at a time without `kx[8]` or `w4[2][3]`
//   arrays -> `<= 56` VGPRs, zero register spill!) -> 2x fewer KV DRAM loads, scale shuffles, & Q4/Q8 unpacks!
// - Schedule: mr2 [1 grp x 8w, 1 step], mr3 [2 grp x 4w ({0,1},{2}), 1 step],
//             mr4 [2 grp x 4w ({0,1},{2,3}), 1 step], mr6 [step0: 2 grp x 4w ({0,1},{2,3}), step1: 1 grp x 8w ({4,5})]!
// ============================================================================
template <uint MAX_NR>
inline void mr_wht_g3_batch_v090_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device const BatchAttnWhtStreamDesc* descs,
    device ushort*       out_gated,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup float4  (*qw_tg)[32],
    threadgroup bfloat4 (*r_tg4)[4],
    threadgroup float*   part_m,
    threadgroup float*   part_l) {
    using namespace ad_util;
    constexpr uint G = 3u, D = 128u;
    const uint kvh = tg.x;
    const uint b   = tg.z;
    if (kvh >= p.Hk || b >= p.R) return;

    const device BatchAttnWhtStreamDesc& bd = descs[b];
    const uint pos0    = bd.pos0;
    const uint row_off = bd.row_off;
    const uint nr      = min(bd.rcnt, MAX_NR);
    if (nr == 0u) return;

    const bool is_full  = (p.flags & 1u) != 0u;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint h0       = kvh * G;
    const uint nq       = nr * G;

    device const ushort* q_b    = q_raw     + ulong(row_off) * (p.H * D);
    device const ushort* r_b    = r_raw     + ulong(row_off) * (p.H * p.d_rel);
    device const ushort* g_b    = gate      + ulong(row_off) * (p.H * D);
    device const ushort* snk_b  = sink      + ulong(row_off) * p.H;
    device const ushort* k_b    = k_raw     + ulong(row_off) * kv_c;
    device const ushort* v_b    = v_raw     + ulong(row_off) * kv_c;
    device const ushort* kt_b   = k_taps    + ulong(row_off) * (p.Hk * 4u);
    device const ushort* vt_b   = v_taps    + ulong(row_off) * (p.Hk * 4u);
    device ushort*       out_b  = out_gated + ulong(row_off) * (p.H * D);
    device ushort*       ring_k = bd.conv_ring_k;
    device ushort*       ring_v = bd.conv_ring_v;
    device ushort*       kvc_k  = bd.kv_cache_k;
    device ushort*       kvc_v  = bd.kv_cache_v;
    device half*         sck    = bd.kv_scales_k;
    device half*         scv    = bd.kv_scales_v;
    device ushort*       hot_bf = bd.kv_hot_bf16;
    device const int*    ptbl   = bd.page_table;

    threadgroup bfloat4 (*cand_k)[32] = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32] = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + MAX_NR * 32u * 8u);

    const float q_sc = p.scale * LOG2E;
    float4 xk_cur_sv = float4(0.0f), xv_cur_sv = float4(0.0f);
    for (uint t = sg; t < nr + nq; t += 8u) {
        if (t < nr) {
            const uint j  = t;
            const uint pj = pos0 + j;
            float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
            float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_full) {
                const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
                #pragma unroll
                for (uint l = 0u; l < 4u; ++l) {
                    dt_k[l] = bf2f(kt_b[toff + l]);
                    dt_v[l] = bf2f(vt_b[toff + l]);
                }
            }
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                const int src_p = int(pj) - int(l);
                float4 xk = float4(0.0f), xv = float4(0.0f);
                if (src_p >= 0) {
                    if (uint(src_p) < pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - pos0) * kv_c + kvh_off;
                        xk = ld_bf4(k_b + ro);
                        xv = ld_bf4(v_b + ro);
                    }
                }
                if (l == 0u) {
                    xk_cur_sv = xk; xv_cur_sv = xv;
                    k_sum += xk; v_sum += xv;
                }
                const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
                const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
                k_sum = fma(wk, xk, k_sum);
                v_sum = fma(wv, xv, v_sum);
            }
            const float4 kc = float4(bfloat4(k_sum * p.cscale));
            const float4 vc = float4(bfloat4(v_sum * p.cscale));
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
            const float4 k_fin = float4(bfloat4(kc * k_mul));
            const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
            const float4 v_fin = float4(bfloat4(vc * v_inv));
            cand_k[j][lane] = bfloat4(k_fin);
            cand_v[j][lane] = bfloat4(v_fin);

            const ulong row = kv_row_index(pj, kvh, p, ptbl);
            if (uses_wht) {
                quant_store_q8(wht128_sg(k_fin, lane), 16u, row, D, lane, (device char*)kvc_k, sck);
            } else {
                quant_store_q8(k_fin, 32u, row, D, lane, (device char*)kvc_k, sck);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v_fin, row, D, lane, (device uchar*)kvc_v, scv);
            } else {
                quant_store_q8(v_fin, 32u, row, D, lane, (device char*)kvc_v, scv);
            }
        } else {
            const uint qi    = t - nr;
            const uint rr    = qi / G;
            const uint m     = qi - rr * G;
            const uint h     = h0 + m;
            const uint pos_r = pos0 + rr;
            const float4 qs4 = ld_bf4(q_b + ulong(rr) * (p.H * D) + h * D + d4) *
                               ld_bf4(q_l2_scale + h * D + d4);
            const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
            bfloat4 q_fin = bfloat4(qs4 * q_mul);
            float r_el = 0.0f;
            if (lane < p.d_rel) {
                r_el = bf2f(r_b[ulong(rr) * (p.H * p.d_rel) + h * p.d_rel + lane]) *
                       bf2f(rel_l2_scale[h * p.d_rel + lane]);
            }
            const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
            bfloat r_fin = bfloat(r_el * r_mul);
            if (is_full && p.tau_floor > 0u) {
                const float ratio = float(pos_r + 1u) / float(p.tau_floor);
                if (ratio > 1.0f) {
                    const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                    q_fin = bfloat4(float4(q_fin) * tau);
                    r_fin = bfloat(float(r_fin) * tau);
                }
            }
            qw_tg[qi][lane] = uses_wht ? wht128_sg(float4(q_fin), lane) : float4(q_fin);
            if (lane < 16u) ((threadgroup bfloat*)&r_tg4[qi][0])[lane] = r_fin;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nr) {
        const uint rp = (pos0 + sg) % p.conv_rr;
        st_bf4(ring_k + ulong(rp) * kv_c + kvh_off, xk_cur_sv);
        st_bf4(ring_v + ulong(rp) * kv_c + kvh_off, xv_cur_sv);
    }

    const uint k_bsz    = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb     = D / k_bsz;
    const uint v_nb     = D >> 5u;
    const uint lane_k   = lane & 7u;
    const uint lane_seg = lane >> 3u;
    const bool b2       = (lane & 4u) != 0u;
    const bool b1       = (lane & 2u) != 0u;
    const bool b0       = (lane & 1u) != 0u;
    const uint sk_hi    = (lane >> 2u) & 1u;
    const uint sk_l     = lane >> 3u;

    const uint n_steps = (MAX_NR > 4u && nr > 4u) ? 2u : 1u;
    for (uint step = 0u; step < n_steps; ++step) {
        const uint step_base = (step == 0u) ? 0u : 4u;
        const uint step_cnt  = (step == 0u) ? min(nr, 4u) : (nr - 4u);
        const bool two_grp   = (MAX_NR > 2u) && (step_cnt > 2u);
        const uint grp_sz    = two_grp ? 4u : 8u;
        const uint grp       = two_grp ? (sg >> 2u) : 0u;
        const uint lsg       = sg & (grp_sz - 1u);
        const uint r_start   = step_base + grp * 2u;
        const uint rc        = two_grp ? ((grp == 0u) ? 2u : (step_cnt - 2u)) : step_cnt;
        const bool pair_rows = (rc == 2u);
        const uint pos_lo    = pos0 + r_start;
        const uint pos_hi    = pos_lo + (pair_rows ? 1u : 0u);
        const uint lo_min    = (is_full || pos_lo + 1u <= p.window) ? 0u : (pos_lo + 1u - p.window);
        const uint lo_max    = (is_full || pos_hi + 1u <= p.window) ? 0u : (pos_hi + 1u - p.window);
        const uint tile_beg  = lo_min >> 3u;
        const uint tile_end  = (pos_hi >> 3u) + 1u;
        const uint qb0       = r_start * G;
        const uint qb1       = qb0 + G;

        float  m0[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l0[3] = {0.0f, 0.0f, 0.0f};
        float4 a0[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
        float  m1[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l1[3] = {0.0f, 0.0f, 0.0f};
        float4 a1[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

        for (uint tile = tile_beg + lsg; tile < tile_end; tile += grp_sz) {
            const uint t0 = tile << 3u;
            const ulong pg_row0 = (is_full && t0 < pos0) ? fast_pg_row0(t0, kvh, p, ptbl) : 0ul;
            const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
            const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
            const bool fast_wht = uses_wht && (t0 >= 4u) && (t0 >= lo_max) && (t0 + 7u < pos0) &&
                                  !key_is_in_hot_slab(t0 + 7u, pos_lo, p.flags, p.kv_dtype) &&
                                  (page_contig || ring_contig);
            if (fast_wht) {
                const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                const uint sk_bits = as_type<uint>(*((device const half2*)(sck + row0 * 8ul) + lane));
                const half sv_my   = scv[row0 * 4ul + lane];
                device const char* kk_base = (device const char*)kvc_k + row0 * D + d4;
                auto ld_unpk_k = [&](uint j) -> float4 {
                    const uint kxj = *(device const uint*)(kk_base + ulong(j) * D);
                    const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                    const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                    return float4(as_type<char4>(kxj)) * sk;
                };
                const bool has_rel_any = (pos_lo - (t0 + 7u)) < p.E_rel;

                // Stream K in two 4-key parallel halves (hides DRAM/L1 latency + zero `kx[8]`/`w4` arrays -> <=56 VGPRs!):
                float w2_0a[3], w2_0b[3];
                {
                    const float4 kf0 = ld_unpk_k(0u), kf4 = ld_unpk_k(4u);
                    const float4 kf2 = ld_unpk_k(2u), kf6 = ld_unpk_k(6u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[qb0 + m][lane];
                        w2_0a[m] = rs8_pair2(rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2),
                                             rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                    }
                    if (pair_rows) {
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[qb1 + m][lane];
                            w2_0b[m] = rs8_pair2(rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2),
                                                 rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                        }
                    }
                }
                float w_a[3], w_b[3] = {0.0f, 0.0f, 0.0f};
                {
                    const float4 kf1 = ld_unpk_k(1u), kf5 = ld_unpk_k(5u);
                    const float4 kf3 = ld_unpk_k(3u), kf7 = ld_unpk_k(7u);
                    {
                        float4 pv0 = float4(0.0f);
                        if (has_rel_any) {
                            const uint dist_k = pos_lo - (t0 + lane_k);
                            const uint2 pr_seg = (dist_k < p.E_rel)
                                ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                                : uint2(0u);
                            pv0 = float4(as_type<bfloat4>(pr_seg));
                        }
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const uint qi = qb0 + m;
                            const float4 qwm = qw_tg[qi][lane];
                            const float w2_1 = rs8_pair2(rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2),
                                                         rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1);
                            const float sr = rs8_finish(w2_0a[m], w2_1, b0);
                            float s = -INFINITY;
                            if (has_rel_any) {
                                float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv0);
                                rel_p += simd_shuffle_xor(rel_p, ushort(8));
                                rel_p += simd_shuffle_xor(rel_p, ushort(16));
                                if (lane < 8u) s = fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E);
                            } else {
                                if (lane < 8u) s = sr * q_sc;
                            }
                            const float mx  = simd_max(s);
                            const float mn  = max(m0[m], mx);
                            const float fac = (m0[m] == -INFINITY) ? 0.0f : precise::exp2(m0[m] - mn);
                            const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                            l0[m]  = fma(l0[m], fac, simd_sum(w));
                            a0[m] *= fac;
                            m0[m]  = mn;
                            w_a[m] = w;
                        }
                    }
                    if (pair_rows) {
                        const bool has_rel1 = has_rel_any && ((pos_hi - (t0 + 7u)) < p.E_rel);
                        float4 pv1 = float4(0.0f);
                        if (has_rel1) {
                            const uint dist_k = pos_hi - (t0 + lane_k);
                            const uint2 pr_seg = (dist_k < p.E_rel)
                                ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                                : uint2(0u);
                            pv1 = float4(as_type<bfloat4>(pr_seg));
                        }
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const uint qi = qb1 + m;
                            const float4 qwm = qw_tg[qi][lane];
                            const float w2_1 = rs8_pair2(rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2),
                                                         rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1);
                            const float sr = rs8_finish(w2_0b[m], w2_1, b0);
                            float s = -INFINITY;
                            if (has_rel1) {
                                float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv1);
                                rel_p += simd_shuffle_xor(rel_p, ushort(8));
                                rel_p += simd_shuffle_xor(rel_p, ushort(16));
                                if (lane < 8u) s = fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E);
                            } else {
                                if (lane < 8u) s = sr * q_sc;
                            }
                            const float mx  = simd_max(s);
                            const float mn  = max(m1[m], mx);
                            const float fac = (m1[m] == -INFINITY) ? 0.0f : precise::exp2(m1[m] - mn);
                            const float w   = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                            l1[m]  = fma(l1[m], fac, simd_sum(w));
                            a1[m] *= fac;
                            m1[m]  = mn;
                            w_b[m] = w;
                        }
                    }
                }
                if (p.kv_dtype == 3u) {
                    device const uint* vp4 = (device const uint*)((device const uchar*)kvc_v + row0 * 64ul);
                    const uint v_shift = (lane & 1u) * 16u;
                    const ushort v_l0  = ushort(lane >> 1u);
                    const ushort v_l1  = ushort(16u + (lane >> 1u));
                    #pragma unroll
                    for (uint pv_i = 0u; pv_i < 4u; ++pv_i) {
                        const uint vr = vp4[pv_i * 32u + lane];
                        const uint u0 = simd_shuffle(vr, v_l0) >> v_shift;
                        const uint u1 = simd_shuffle(vr, v_l1) >> v_shift;
                        const uint j0 = pv_i * 2u, j1 = j0 + 1u;
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                            const float wa0 = simd_shuffle(w_a[0], ushort(j0));
                            const float wa1 = simd_shuffle(w_a[1], ushort(j0));
                            const float wa2 = simd_shuffle(w_a[2], ushort(j0));
                            const float wb0 = pair_rows ? simd_shuffle(w_b[0], ushort(j0)) : 0.0f;
                            const float wb1 = pair_rows ? simd_shuffle(w_b[1], ushort(j0)) : 0.0f;
                            const float wb2 = pair_rows ? simd_shuffle(w_b[2], ushort(j0)) : 0.0f;
                            if (wa0 != 0.0f || wa1 != 0.0f || wa2 != 0.0f || wb0 != 0.0f || wb1 != 0.0f || wb2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                                a0[0] = fma(float4(wa0), vfj, a0[0]);
                                a0[1] = fma(float4(wa1), vfj, a0[1]);
                                a0[2] = fma(float4(wa2), vfj, a0[2]);
                                if (pair_rows) {
                                    a1[0] = fma(float4(wb0), vfj, a1[0]);
                                    a1[1] = fma(float4(wb1), vfj, a1[1]);
                                    a1[2] = fma(float4(wb2), vfj, a1[2]);
                                }
                            }
                        }
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                            const float wa0 = simd_shuffle(w_a[0], ushort(j1));
                            const float wa1 = simd_shuffle(w_a[1], ushort(j1));
                            const float wa2 = simd_shuffle(w_a[2], ushort(j1));
                            const float wb0 = pair_rows ? simd_shuffle(w_b[0], ushort(j1)) : 0.0f;
                            const float wb1 = pair_rows ? simd_shuffle(w_b[1], ushort(j1)) : 0.0f;
                            const float wb2 = pair_rows ? simd_shuffle(w_b[2], ushort(j1)) : 0.0f;
                            if (wa0 != 0.0f || wa1 != 0.0f || wa2 != 0.0f || wb0 != 0.0f || wb1 != 0.0f || wb2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                                a0[0] = fma(float4(wa0), vfj, a0[0]);
                                a0[1] = fma(float4(wa1), vfj, a0[1]);
                                a0[2] = fma(float4(wa2), vfj, a0[2]);
                                if (pair_rows) {
                                    a1[0] = fma(float4(wb0), vfj, a1[0]);
                                    a1[1] = fma(float4(wb1), vfj, a1[1]);
                                    a1[2] = fma(float4(wb2), vfj, a1[2]);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint vxj = *(device const uint*)((device const char*)kvc_v + (row0 + j) * D + d4);
                        const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                        const float wa0 = simd_shuffle(w_a[0], ushort(j));
                        const float wa1 = simd_shuffle(w_a[1], ushort(j));
                        const float wa2 = simd_shuffle(w_a[2], ushort(j));
                        const float wb0 = pair_rows ? simd_shuffle(w_b[0], ushort(j)) : 0.0f;
                        const float wb1 = pair_rows ? simd_shuffle(w_b[1], ushort(j)) : 0.0f;
                        const float wb2 = pair_rows ? simd_shuffle(w_b[2], ushort(j)) : 0.0f;
                        if (wa0 != 0.0f || wa1 != 0.0f || wa2 != 0.0f || wb0 != 0.0f || wb1 != 0.0f || wb2 != 0.0f) {
                            const float4 vfj = float4(as_type<char4>(vxj)) * float(sv_h);
                            a0[0] = fma(float4(wa0), vfj, a0[0]);
                            a0[1] = fma(float4(wa1), vfj, a0[1]);
                            a0[2] = fma(float4(wa2), vfj, a0[2]);
                            if (pair_rows) {
                                a1[0] = fma(float4(wb0), vfj, a1[0]);
                                a1[1] = fma(float4(wb1), vfj, a1[1]);
                                a1[2] = fma(float4(wb2), vfj, a1[2]);
                            }
                        }
                    }
                }
                continue;
            }

            // General tile (~1.5% of tiles): single non-duplicated loop over lr = 0..rc-1 (keeps I-cache & VGPRs lean!).
            for (uint lr = 0u; lr < rc; ++lr) {
                const uint rr     = r_start + lr;
                const uint q_base = rr * G;
                const uint pos_r  = pos0 + rr;
                const uint lo_r   = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
                if (t0 + 7u < lo_r || t0 > pos_r) continue;
                float  mr[3]   = {lr == 0u ? m0[0] : m1[0], lr == 0u ? m0[1] : m1[1], lr == 0u ? m0[2] : m1[2]};
                float  lr_s[3] = {lr == 0u ? l0[0] : l1[0], lr == 0u ? l0[1] : l1[1], lr == 0u ? l0[2] : l1[2]};
                float4 ar[3]   = {lr == 0u ? a0[0] : a1[0], lr == 0u ? a0[1] : a1[1], lr == 0u ? a0[2] : a1[2]};
                auto load_gen_k = [&](uint j) -> float4 {
                    const uint kp = t0 + j;
                    if (kp < lo_r || kp > pos_r) return float4(0.0f);
                    if (kp >= pos0) {
                        const uint jc = kp - pos0;
                        const float4 kb = float4(cand_k[jc][lane]);
                        const float4 kw = uses_wht ? wht128_sg(kb, lane) : kb;
                        if (((p.flags & 64u) != 0u) || (jc == rr)) return kw;
                        half hsk;
                        const char4 kq = quant_pack_q8(kw, k_bsz, hsk);
                        return float4(kq) * float(hsk);
                    }
                    if (key_is_in_hot_slab(kp, pos_r, p.flags, p.kv_dtype)) {
                        const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                        const float4 kb = u2_to_f4(*(device const uint2*)(hot_bf + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4));
                        return uses_wht ? wht128_sg(kb, lane) : kb;
                    }
                    const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                              : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                    const half skh  = sck[row * k_nb + d4 / k_bsz];
                    const uint kxj  = *(device const uint*)((device const char*)kvc_k + row * D + d4);
                    return float4(as_type<char4>(kxj)) * float(skh);
                };
                const uint kp_k   = t0 + lane_k;
                const bool vis_k  = (kp_k >= lo_r) && (kp_k <= pos_r);
                const uint dist_k = vis_k ? (pos_r - kp_k) : p.E_rel;
                const uint2 pr_seg = (vis_k && dist_k < p.E_rel)
                    ? *(device const uint2*)(rel_proj_t + ulong(dist_k) * 16u + lane_seg * 4u)
                    : uint2(0u);
                const float4 pv  = float4(as_type<bfloat4>(pr_seg));
                const bool vis_l = (lane < 8u) && vis_k;

                float w2_0[3];
                {
                    float w4_0[3];
                    const float4 kf0 = load_gen_k(0u), kf4 = load_gen_k(4u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                    }
                    const float4 kf2 = load_gen_k(2u), kf6 = load_gen_k(6u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                    }
                }
                float w_m[3] = {0.0f, 0.0f, 0.0f};
                bool any_vis = false;
                {
                    float w4_1[3];
                    const float4 kf1 = load_gen_k(1u), kf5 = load_gen_k(5u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qwm = qw_tg[q_base + m][lane];
                        w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                    }
                    const float4 kf3 = load_gen_k(3u), kf7 = load_gen_k(7u);
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const uint qi = q_base + m;
                        const float4 qwm = qw_tg[qi][lane];
                        const float w2_1 = rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1);
                        const float sr = rs8_finish(w2_0[m], w2_1, b0);
                        float rel_p = dot4_fma(float4(r_tg4[qi][lane_seg]), pv);
                        rel_p += simd_shuffle_xor(rel_p, ushort(8));
                        rel_p += simd_shuffle_xor(rel_p, ushort(16));
                        const float s  = vis_l ? fma(sr, q_sc, float(bfloat(rel_p)) * LOG2E) : -INFINITY;
                        const float mx = simd_max(s);
                        if (mx != -INFINITY) {
                            const float mn  = max(mr[m], mx);
                            const float fac = (mr[m] == -INFINITY) ? 0.0f : precise::exp2(mr[m] - mn);
                            const float w   = vis_l ? precise::exp2(s - mn) : 0.0f;
                            lr_s[m] = fma(lr_s[m], fac, simd_sum(w));
                            ar[m]  *= fac;
                            mr[m]   = mn;
                            w_m[m]  = w;
                            any_vis = true;
                        }
                    }
                }
                if (any_vis) {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint kp = t0 + j;
                        if (kp >= lo_r && kp <= pos_r) {
                            const float w0 = simd_shuffle(w_m[0], ushort(j));
                            const float w1 = simd_shuffle(w_m[1], ushort(j));
                            const float w2 = simd_shuffle(w_m[2], ushort(j));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                float4 vfj;
                                if (kp >= pos0) {
                                    const uint jc = kp - pos0;
                                    const float4 vb = float4(cand_v[jc][lane]);
                                    if (((p.flags & 64u) != 0u) || (jc == rr)) {
                                        vfj = vb;
                                    } else if (p.kv_dtype == 3u) {
                                        half hsv;
                                        const ushort vq = quant_pack_v_q4(vb, hsv);
                                        vfj = unpack_v_quant1(uint2(uint(vq), 0u), hsv, false, 3u);
                                    } else {
                                        half hsv;
                                        const char4 vq = quant_pack_q8(vb, 32u, hsv);
                                        vfj = float4(vq) * float(hsv);
                                    }
                                } else if (key_is_in_hot_slab(kp, pos_r, p.flags, p.kv_dtype)) {
                                    const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                    vfj = u2_to_f4(*(device const uint2*)(hot_bf + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4));
                                } else {
                                    const ulong row = is_full ? (page_contig ? (pg_row0 + j) : kv_row_index(kp, kvh, p, ptbl))
                                                              : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                    const half svh = scv[row * v_nb + (d4 >> 5u)];
                                    const uint vx  = (p.kv_dtype == 3u)
                                        ? uint(*(device const ushort*)((device const uchar*)kvc_v + row * (D >> 1u) + lane * 2u))
                                        : *(device const uint*)((device const char*)kvc_v + row * D + d4);
                                    vfj = unpack_v_quant1(uint2(vx, 0u), svh, false, p.kv_dtype);
                                }
                                if (w0 != 0.0f) ar[0] = fma(float4(w0), vfj, ar[0]);
                                if (w1 != 0.0f) ar[1] = fma(float4(w1), vfj, ar[1]);
                                if (w2 != 0.0f) ar[2] = fma(float4(w2), vfj, ar[2]);
                            }
                        }
                    }
                }
                if (lr == 0u) {
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) { m0[m] = mr[m]; l0[m] = lr_s[m]; a0[m] = ar[m]; }
                } else {
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) { m1[m] = mr[m]; l1[m] = lr_s[m]; a1[m] = ar[m]; }
                }
            }
        }

        const bool last_step = (step + 1u == n_steps);
        if (last_step && (p.flags & 64u) != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nr) {
                const uint pj = pos0 + sg;
                const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                st_bf4(hot_bf + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4, float4(cand_k[sg][lane]));
                st_bf4(hot_bf + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4, float4(cand_v[sg][lane]));
            }
        }
        threadgroup float4 (*part_a)[32] = last_step
            ? (threadgroup float4 (*)[32])smem4
            : (threadgroup float4 (*)[32])&qw_tg[0][0];

        auto emit_row = [&](uint rr, bool active, thread const float (&mr)[3],
                            thread const float (&lr_s)[3], thread const float4 (&ar)[3]) {
            #pragma unroll
            for (uint m = 0u; m < 3u; ++m) {
                const uint hq = h0 + m;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    if (lane == 0u) {
                        part_m[sg] = mr[m];
                        part_l[sg] = lr_s[m];
                    }
                    if (lr_s[m] > 0.0f) part_a[sg][lane] = ar[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && lsg == 0u) {
                    const uint s_beg = grp * grp_sz;
                    const uint s_end = s_beg + grp_sz;
                    float  m_tot = -INFINITY, l_tot = 0.0f;
                    float4 a_tot = float4(0.0f);
                    for (uint s = s_beg; s < s_end; ++s) {
                        const float ls = part_l[s];
                        if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s], ls, part_a[s][lane]);
                    }
                    const float sink_s = bf2f(snk_b[ulong(rr) * p.H + hq]) * LOG2E;
                    float4 o4 = float4(0.0f);
                    if (l_tot > 0.0f) {
                        const float mn = max(m_tot, sink_s);
                        const float s_kv = precise::exp2(m_tot - mn);
                        const float s_sn = precise::exp2(sink_s - mn);
                        o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                    }
                    const float4 g4 = ld_bf4(g_b + ulong(rr) * (p.H * D) + hq * D + d4);
                    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                    st_bf4(out_b + ulong(rr) * (p.H * D) + hq * D + d4, o4 * sig);
                }
            }
        };
        emit_row(r_start, true, m0, l0, a0);
        if (step_cnt >= 2u) emit_row(r_start + 1u, pair_rows, m1, l1, a1);
    }
}

#define DEFINE_MR_WHT_G3_BATCH_V090(NAME, MAX_NR, NQ_MAX)                                          \
kernel void NAME(                                                                                  \
    device const ushort* q_raw        [[buffer(0)]],                                               \
    device const ushort* r_raw        [[buffer(1)]],                                               \
    device const ushort* gate         [[buffer(2)]],                                               \
    device const ushort* sink         [[buffer(3)]],                                               \
    device const ushort* k_raw        [[buffer(4)]],                                               \
    device const ushort* v_raw        [[buffer(5)]],                                               \
    device const ushort* k_taps       [[buffer(6)]],                                               \
    device const ushort* v_taps       [[buffer(7)]],                                               \
    device const ushort* q_l2_scale   [[buffer(8)]],                                               \
    device const ushort* rel_l2_scale [[buffer(9)]],                                               \
    device const ushort* rel_proj_t   [[buffer(10)]],                                              \
    device const ushort* k_sconv_w    [[buffer(11)]],                                              \
    device const ushort* v_sconv_w    [[buffer(12)]],                                              \
    device const BatchAttnWhtStreamDesc* descs [[buffer(13)]],                                     \
    device ushort*       out_gated    [[buffer(14)]],                                              \
    constant ad_util::AttnDecodeParams& p [[buffer(15)]],                                          \
    uint3 tg     [[threadgroup_position_in_grid]],                                                 \
    uint  sg     [[simdgroup_index_in_threadgroup]],                                               \
    uint  lane   [[thread_index_in_simdgroup]]) {                                                  \
    threadgroup float4  smem4[8 * 32];                                                             \
    threadgroup float4  qw_tg[NQ_MAX][32];                                                         \
    threadgroup bfloat4 r_tg4[NQ_MAX][4];                                                          \
    threadgroup float   part_m[8];                                                                 \
    threadgroup float   part_l[8];                                                                 \
    mr_wht_g3_batch_v090_body<MAX_NR>(                                                             \
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,                                    \
        q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,                                \
        descs, out_gated, p, tg, sg, lane,                                                         \
        smem4, qw_tg, r_tg4, part_m, part_l);                                                      \
}

DEFINE_MR_WHT_G3_BATCH_V090(ink_attn_decode_mr2_wht_g3_batch_v090, 2u,  6)
DEFINE_MR_WHT_G3_BATCH_V090(ink_attn_decode_mr3_wht_g3_batch_v090, 3u,  9)
DEFINE_MR_WHT_G3_BATCH_V090(ink_attn_decode_mr4_wht_g3_batch_v090, 4u, 12)
DEFINE_MR_WHT_G3_BATCH_V090(ink_attn_decode_mr6_wht_g3_batch_v090, 6u, 18)

kernel void ink_attn_decode_m1_4x32(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg    [[threadgroup_position_in_grid]],
    uint3 ngrid [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    constexpr uint CK_SUB = 16u, CH128 = 128u, D = 128u;
    const uint kvh = tg.x;
    if (kvh >= p.Hk || p.R == 0u) return;

    const uint G        = p.H / p.Hk; // 3
    const bool is_full  = (p.flags & 1u) != 0u;
    const uint pos      = p.pos_lane[0];
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo_128 = lo / CH128;
    const uint n_ch_128 = pos / CH128 - c_lo_128 + 1u;
    const uint n_ch_256 = (n_ch_128 + 1u) >> 1u;
    uint zc_beg = 0u, zc_end = 0u, n_active_tgs = 0u;
    if (!split_z_range(tg.z, ngrid.z, n_ch_256, zc_beg, zc_end, n_active_tgs)) return;

    const uint hz      = sg >> 3u;
    const uint lsg     = sg & 7u;
    const uint d4      = lane * 4u;
    const uint kv_c    = p.Hk * D;
    const uint kvh_off = kvh * D + d4;
    const bool writer  = (zc_end == n_ch_256);

    threadgroup float4  smem4[8 * 3 * 32];
    threadgroup bfloat4 (*cand_kv)[32]   = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])smem4;
    threadgroup bfloat4 q_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[16][3];
    threadgroup float   part_l[16][3];
    threadgroup uint    last_flag;

    // 1. Parallel `CONV_PRE` on `sg == 0` (K) and `sg == 1` (V) overlapped with `Q & R` on `sg == 13..15`!
    if (writer && sg < 2u) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? v_taps : k_taps;
        device const ushort* raw_p  = do_v ? v_raw  : k_raw;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? conv_ring_v : conv_ring_k;
        device ushort*       kvc_p  = do_v ? kv_cache_v  : kv_cache_k;
        const uint pj = p.pos0;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pj) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < p.pos0)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
        }
        cand_kv[sg][lane] = bfloat4(fin);
        const ulong row = kv_row_index(pj, kvh, p, page_table);
        st_bf4(kvc_p + row * D + d4, fin);
        st_bf4(ring_p + ulong(pj % p.conv_rr) * kv_c + kvh_off, x_cur);
    }

    const float q_sc = p.scale * LOG2E;
    if (sg >= 13u) {
        const uint m = 15u - sg;
        const uint h = kvh * G + m;
        const float4 qs4 = ld_bf4(q_raw + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[m][lane] = q_fin;
        if (lane < 16u) r_tg[m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hq = kvh * G + min(sg, G - 1u);
    const ulong ml_base = ulong(hq) * p.num_splits;
    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);

    for (uint zc = zc_beg; zc < zc_end; ++zc) {
        if (zc > zc_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint z0          = zc * 2u;
        const uint z1          = z0 + 1u;
        const bool has_z1      = (z1 < n_ch_128);
        const bool active_half = (hz == 0u) || has_z1;
        const uint z_my        = z0 + hz;
        const uint c0_my       = (c_lo_128 + z_my) * CH128;
        const uint ch_lo       = max(lo, c0_my);
        const uint ch_hi       = min(pos, c0_my + CH128 - 1u);

        float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l_st[3] = {0.0f, 0.0f, 0.0f};
        float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
        if (active_half) {
            const uint s_lo = max(ch_lo, c0_my + lsg * CK_SUB);
            const uint s_hi = min(ch_hi, c0_my + lsg * CK_SUB + CK_SUB - 1u);
            if (s_lo <= s_hi) {
                for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                    const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                    const bool fast_bf16 = is_full && (t0 >= s_lo) && (t0 + 7u <= s_hi) &&
                                           (t0 + 7u < p.pos0) && (pos - (t0 + 7u) >= p.E_rel);
                    if (fast_bf16) {
                        uint2 ku[8], vu[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const ulong row = pg_row0 + j;
                            ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                            vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                        }
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qm = float4(q_tg[m][lane]);
                            float part[8];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                            const float s = fma(rs8_sum(part, lane), q_sc, 0.0f);
                            const float mx = simd_max(s);
                            const float mn = max(m_st[m], mx);
                            const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                            const float w = precise::exp2(s - mn);
                            const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                            l_st[m] = fma(l_st[m], fac, lsum);
                            float4 a = a_st[m] * fac;
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const float wj = simd_shuffle(w, ushort(j));
                                if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                            }
                            a_st[m] = a;
                            m_st[m] = mn;
                        }
                        continue;
                    }
                    const uint2 cand_k_u2 = (zc == n_ch_256 - 1u) ? as_type<uint2>(cand_kv[0][lane]) : uint2(0u);
                    const uint2 cand_v_u2 = (zc == n_ch_256 - 1u) ? as_type<uint2>(cand_kv[1][lane]) : uint2(0u);
                    uint2 ku[8], vu[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint kp = t0 + j;
                        if (kp >= s_lo && kp <= s_hi) {
                            if (kp < p.pos0) {
                                const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                                vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                            } else {
                                ku[j] = cand_k_u2;
                                vu[j] = cand_v_u2;
                            }
                        } else {
                            ku[j] = uint2(0u);
                            vu[j] = uint2(0u);
                        }
                    }
                    const uint kp_l = t0 + (lane & 7u);
                    const bool vis_l = (kp_l >= s_lo) && (kp_l <= s_hi);
                    const uint dist = pos - kp_l;
                    const bool has_rel = vis_l && (dist < p.E_rel);
                    uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                    if (has_rel) {
                        device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                        pr0 = prow[0];
                        pr1 = prow[1];
                    }
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qm = float4(q_tg[m][lane]);
                        float part[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qm, u2_to_f4(ku[j]));
                        float s = rs8_sum(part, lane);
                        float relb = 0.0f;
                        if (has_rel) {
                            threadgroup const bfloat* rv = &r_tg[m][0];
                            float acc = 0.0f;
                            const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                            #pragma unroll
                            for (uint jj = 0u; jj < 8u; ++jj) {
                                acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                            }
                            relb = float(bfloat(acc));
                        }
                        s = vis_l ? fma(s, q_sc, relb * LOG2E) : -INFINITY;
                        const float mx = simd_max(s);
                        if (mx != -INFINITY) {
                            const float mn = max(m_st[m], mx);
                            const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                            const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                            const float lsum = simd_sum((lane < 8u) ? w : 0.0f);
                            l_st[m] = fma(l_st[m], fac, lsum);
                            float4 a = a_st[m] * fac;
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const float wj = simd_shuffle(w, ushort(j));
                                if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                            }
                            a_st[m] = a;
                            m_st[m] = mn;
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_half) {
            for (uint m = 0u; m < 3u; ++m) {
                if (lane == 0u) {
                    part_m[sg][m] = m_st[m];
                    part_l[sg][m] = l_st[m];
                }
                if (hz == 0u && l_st[m] > 0.0f) part_a[lsg][m][lane] = a_st[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        m_tot = -INFINITY; l_tot = 0.0f; a_tot = float4(0.0f);
        if (sg < G) {
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s][sg];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
            }
        }

        float  m_h1 = -INFINITY, l_h1 = 0.0f;
        float4 a_h1 = float4(0.0f);
        if (has_z1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hz == 1u) {
                for (uint m = 0u; m < 3u; ++m) {
                    if (l_st[m] > 0.0f) part_a[lsg][m][lane] = a_st[m];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n_ch_256 == 1u) {
                if (sg < G) {
                    for (uint s = 0u; s < 8u; ++s) {
                        const float ls = part_l[8u + s][sg];
                        if (ls > 0.0f) ck_merge(m_h1, l_h1, a_h1, part_m[8u + s][sg], ls, part_a[s][sg][lane]);
                    }
                    if (l_h1 > 0.0f) ck_merge(m_tot, l_tot, a_tot, m_h1, l_h1, a_h1);
                }
            } else if (sg >= G && sg < 2u * G) {
                const uint m = sg - G;
                for (uint s = 0u; s < 8u; ++s) {
                    const float ls = part_l[8u + s][m];
                    if (ls > 0.0f) ck_merge(m_h1, l_h1, a_h1, part_m[8u + s][m], ls, part_a[s][m][lane]);
                }
            }
        }

        if (n_ch_256 > 1u) {
            if (sg < G) {
                if (lane == 0u) split_ml[ml_base + z0] = float2(m_tot, l_tot);
                split_acc[(ml_base + z0) * 32u + lane] = a_tot;
            } else if (has_z1 && sg < 2u * G) {
                const ulong ml_base1 = ulong(kvh * G + (sg - G)) * p.num_splits;
                if (lane == 0u) split_ml[ml_base1 + z1] = float2(m_h1, l_h1);
                split_acc[(ml_base1 + z1) * 32u + lane] = a_h1;
            }
        }
    }

    if (n_ch_256 > 1u) {
        if (!ck_last_tg(ctr + kvh, n_active_tgs, tid, &last_flag)) return;
        ck_combine_r1_par<16u>(split_ml, split_acc, 0u, kvh, n_ch_128, p.num_splits, p.H,
                               sg, lane, smem4, m_tot, l_tot, a_tot);
    }

    if (sg < G) {
        const float sink_s = bf2f(sink[hq]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + hq * D + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + hq * D + d4, o4 * sig);
    }
}

// ============================================================================
// Single-dispatch Multi-Row KV-Sharing Verify Attention (`R = 2..16`, 0-bit identical to R=1!).
// - Vectorized `uint4` `r_tg` loads (2 TG loads vs 16 scalar loads, 0-bit identical FMA order!).
// ============================================================================
template <bool TREE, uint MAX_NR>
inline void mr_bf16_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup bfloat4 (*q_tg)[32],
    threadgroup bfloat  (*r_tg)[16],
    threadgroup float   (*part_m)[3],
    threadgroup float   (*part_l)[3],
    threadgroup uint*   last_flag_p) {
    using namespace ad_util;
    constexpr uint MR_NSG = 8u, MR_SUB = 16u, MR_CHUNK = 128u, D = 128u, NQ_MAX = MAX_NR * 3u;
    const uint kvh = tg.x;
    const uint rg  = tg.y;
    const uint r0  = rg * 4u;
    if (kvh >= p.Hk || r0 >= p.R || p.R > 16u) return;

    const uint nr   = min(MAX_NR, p.R - r0);
    const uint r1   = r0 + nr - 1u;
    const uint n_rg = (p.R + 3u) >> 2u;
    const uint G    = p.H / p.Hk; // 3
    const uint nq   = nr * G;     // 3..NQ_MAX

    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_tree = TREE;
    uint min_rg = p.pos_lane[r0], hi_rg = p.pos_lane[r1];
    if (TREE) rg_pos_bounds(r0, nr, p, min_rg, hi_rg);
    const uint lo_rg = (is_full || min_rg + 1u <= p.window) ? 0u : (min_rg + 1u - p.window);
    const uint lo_hi = (is_full || hi_rg + 1u <= p.window)  ? 0u : (hi_rg + 1u - p.window);
    const uint c_lo  = lo_rg / MR_CHUNK;
    const uint n_ch  = hi_rg / MR_CHUNK - c_lo + 1u;
    uint zc_beg = 0u, zc_end = 0u, n_active_tgs = 0u;
    if (!split_z_range(tg.z, ngrid.z, n_ch, zc_beg, zc_end, n_active_tgs)) return;

    const uint d4 = lane * 4u;
    const uint kv_c = p.Hk * D;
    const uint kvh_off = kvh * D + d4;

    threadgroup bfloat4 (*cand_k)[32]    = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32]    = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + 16u * 32u * 8u);
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])smem4;

    const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    for (uint qi = sg; qi < nq; qi += MR_NSG) {
        const uint r = r0 + qi / G, m = qi % G;
        const uint h = kvh * G + m;
        const uint pos_r = p.pos_lane[r];
        const float4 qs4 = ld_bf4(q_raw + ulong(r) * p.nq_stride + h * D + d4) *
                           ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[ulong(r) * r_stride + h * p.d_rel + lane]) *
                   bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos_r + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[qi][lane] = q_fin;
        if (lane < 16u) r_tg[qi][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_sc = p.scale * LOG2E;
    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    uint  anc_dmask_r[MAX_NR];
    ulong anc_map_r[MAX_NR];
    #pragma unroll
    for (uint rr = 0u; rr < MAX_NR; ++rr) {
        anc_dmask_r[rr] = 0u;
        anc_map_r[rr]   = 0ul;
    }
    if (has_tree) {
        for (uint rr = 0u; rr < nr; ++rr) build_anc_depth_map(r0 + rr, p, anc_dmask_r[rr], anc_map_r[rr]);
    }

    for (uint zc = zc_beg; zc < zc_end; ++zc) {
        const uint c0     = (c_lo + zc) * MR_CHUNK;
        const uint ch_lo  = max(lo_rg, c0);
        const uint ch_hi  = min(hi_rg, c0 + MR_CHUNK - 1u);
        const bool writer = (rg == n_rg - 1u) && (zc == n_ch - 1u);

        uint cj_lo = 1u, cj_hi = 0u;
        if (ch_hi >= p.pos0) {
            if (has_tree) {
                cj_lo = 0u;
                cj_hi = p.R - 1u;
            } else {
                cj_lo = (ch_lo > p.pos0) ? (ch_lo - p.pos0) : 0u;
                cj_hi = ch_hi - p.pos0;
            }
        }
        if (writer) {
            cj_lo = 0u;
            cj_hi = p.R - 1u;
        }
        if (cj_lo <= cj_hi) {
            if (zc > zc_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = cj_lo + sg; j <= cj_hi; j += MR_NSG) {
                const uint pj = p.pos0 + j;
                float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
                float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
                float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (is_full) {
                    const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
                    for (uint l = 0u; l < 4u; ++l) {
                        dt_k[l] = bf2f(k_taps[toff + l]);
                        dt_v[l] = bf2f(v_taps[toff + l]);
                    }
                }
                int tcur = int(j);
                for (uint l = 0u; l < 4u; ++l) {
                    float4 xk = float4(0.0f), xv = float4(0.0f);
                    if (has_tree) {
                        if (tcur >= 0) {
                            const ulong ro = ulong(uint(tcur)) * p.pkv_stride + kvh_off;
                            xk = ld_bf4(k_raw + ro);
                            xv = ld_bf4(v_raw + ro);
                        } else {
                            const int qp = int(p.pos0) + tcur;
                            if (qp >= 0) {
                                const uint rp = uint(qp) % p.conv_rr;
                                xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                                xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                            }
                        }
                        tcur = tree_step_prev(p.tree_parent, tcur);
                    } else {
                        const int src_p = int(pj) - int(l);
                        if (src_p >= 0) {
                            if (uint(src_p) < p.pos0) {
                                const uint rp = uint(src_p) % p.conv_rr;
                                xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                                xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                            } else {
                                const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                                xk = ld_bf4(k_raw + ro);
                                xv = ld_bf4(v_raw + ro);
                            }
                        }
                    }
                    if (l == 0u) {
                        xk_cur = xk; xv_cur = xv;
                        k_sum += xk; v_sum += xv;
                    }
                    const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
                    const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
                    k_sum = fma(wk, xk, k_sum);
                    v_sum = fma(wv, xv, v_sum);
                }
                const float4 kc = float4(bfloat4(k_sum * p.cscale));
                const float4 vc = float4(bfloat4(v_sum * p.cscale));
                const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
                const float4 k_fin = float4(bfloat4(kc * k_mul));
                const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
                const float4 v_fin = float4(bfloat4(vc * v_inv));
                cand_k[j][lane] = bfloat4(k_fin);
                cand_v[j][lane] = bfloat4(v_fin);
                if (writer) {
                    const ulong row = kv_row_index(pj, kvh, p, page_table);
                    st_bf4(kv_cache_k + row * D + d4, k_fin);
                    st_bf4(kv_cache_v + row * D + d4, v_fin);
                    const uint rp = pj % p.conv_rr;
                    st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
                    st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float  m_st[NQ_MAX];
        float  l_st[NQ_MAX];
        float4 a_st[NQ_MAX];
        #pragma unroll
        for (uint qi = 0u; qi < NQ_MAX; ++qi) {
            m_st[qi] = -INFINITY;
            l_st[qi] = 0.0f;
            a_st[qi] = float4(0.0f);
        }

        const uint s_lo = max(ch_lo, c0 + sg * MR_SUB);
        const uint s_hi = min(ch_hi, c0 + sg * MR_SUB + MR_SUB - 1u);
        if (s_lo <= s_hi) {
            for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                const bool fast_bf16 = !TREE && (t0 >= s_lo) && (t0 >= lo_hi) &&
                                       (t0 + 7u <= s_hi) && (t0 + 7u < p.pos0) &&
                                       (min_rg >= (t0 + 7u) + p.E_rel) &&
                                       (is_full || ((t0 % p.ring_cap) + 7u < p.ring_cap));
                if (fast_bf16) {
                    const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                    uint2 kv[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        kv[j] = *(device const uint2*)(kv_cache_k + (row0 + j) * D + d4);
                    }
                    float w_q[NQ_MAX];
                    for (uint qi = 0u; qi < nq; ++qi) {
                        const float4 qv = float4(q_tg[qi][lane]);
                        float part[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(kv[j]));
                        const float sr   = rs8_sum(part, lane);
                        const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                        const float mx   = simd_max(s);
                        const float mn   = max(m_st[qi], mx);
                        const float fac  = (m_st[qi] == -INFINITY) ? 0.0f : precise::exp2(m_st[qi] - mn);
                        const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                        const float lsum = simd_sum(w);
                        l_st[qi] = fma(l_st[qi], fac, lsum);
                        a_st[qi] *= fac;
                        m_st[qi] = mn;
                        w_q[qi]  = w;
                    }
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        kv[j] = *(device const uint2*)(kv_cache_v + (row0 + j) * D + d4);
                    }
                    for (uint qi = 0u; qi < nq; ++qi) {
                        float4 a = a_st[qi];
                        const float w = w_q[qi];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const float wj = simd_shuffle(w, ushort(j));
                            if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(kv[j]), a);
                        }
                        a_st[qi] = a;
                    }
                    continue;
                }

                uint2 ku[8], vu[8];
                const bool contig_8 = !TREE && (t0 >= s_lo) && (t0 + 7u <= s_hi) && (t0 + 7u < p.pos0) &&
                                      (is_full || ((t0 % p.ring_cap) + 7u < p.ring_cap));
                if (contig_8) {
                    const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const ulong rj = (row0 + j) * D + d4;
                        ku[j] = *(device const uint2*)(kv_cache_k + rj);
                        vu[j] = *(device const uint2*)(kv_cache_v + rj);
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint kp = t0 + j;
                        if (kp >= s_lo && kp <= s_hi) {
                            if (kp < p.pos0) {
                                const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                                vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                            } else if (!has_tree) {
                                ku[j] = as_type<uint2>(cand_k[kp - p.pos0][lane]);
                                vu[j] = as_type<uint2>(cand_v[kp - p.pos0][lane]);
                            } else {
                                ku[j] = uint2(0u);
                                vu[j] = uint2(0u);
                            }
                        } else {
                            ku[j] = uint2(0u);
                            vu[j] = uint2(0u);
                        }
                    }
                }

                const uint kp_l = t0 + lane;
                const bool has_tree_cand = TREE && (t0 + 7u >= p.pos0);
                for (uint rr = 0u; rr < nr; ++rr) {
                    const uint pos_r = p.pos_lane[r0 + rr];
                    const uint lo_r  = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
                    bool vis_l = (lane < 8u) && (kp_l >= max(s_lo, lo_r)) && (kp_l <= min(s_hi, pos_r));
                    if (has_tree_cand && vis_l && kp_l >= p.pos0) {
                        const uint dl = kp_l - p.pos0;
                        vis_l = (dl < 16u) && (((anc_dmask_r[rr] >> dl) & 1u) != 0u);
                    }
                    const uint dist  = pos_r - kp_l;
                    const bool has_rel = vis_l && (dist < p.E_rel);
                    uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                    if (has_rel) {
                        device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                        pr0 = prow[0];
                        pr1 = prow[1];
                    }
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const uint qi = rr * 3u + m;
                        const float4 qv = float4(q_tg[qi][lane]);
                        float part[8];
                        if (!has_tree_cand) {
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(ku[j]));
                        } else {
                            const uint dm = anc_dmask_r[rr];
                            const ulong mp = anc_map_r[rr];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                uint2 kj = ku[j];
                                const uint kp = t0 + j;
                                if (kp >= max(s_lo, p.pos0) && kp <= s_hi) {
                                    const uint d = kp - p.pos0;
                                    if (d < 16u && ((dm >> d) & 1u) != 0u) {
                                        kj = as_type<uint2>(cand_k[uint((mp >> (d * 4u)) & 0xFu)][lane]);
                                    }
                                }
                                part[j] = dot4_fma(qv, u2_to_f4(kj));
                            }
                        }
                        float s = rs8_sum(part, lane);
                        if (vis_l) {
                            float relb = 0.0f;
                            if (has_rel) {
                                const uint4 rv0 = *(threadgroup const uint4*)(&r_tg[qi][0]);
                                const uint4 rv1 = *(threadgroup const uint4*)(&r_tg[qi][8]);
                                const uint rw[8] = {rv0.x, rv0.y, rv0.z, rv0.w, rv1.x, rv1.y, rv1.z, rv1.w};
                                const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                                float acc = 0.0f;
                                #pragma unroll
                                for (uint jj = 0u; jj < 8u; ++jj) {
                                    acc = fma(as_type<float>(rw[jj] << 16),         as_type<float>(pw[jj] << 16), acc);
                                    acc = fma(as_type<float>(rw[jj] & 0xFFFF0000u), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                                }
                                relb = float(bfloat(acc));
                            }
                            s = fma(s, q_sc, relb * LOG2E);
                        } else {
                            s = -INFINITY;
                        }
                        const float mx = simd_max(s);
                        if (mx != -INFINITY) {
                            const float mn = max(m_st[qi], mx);
                            const float fac = (m_st[qi] == -INFINITY) ? 0.0f : precise::exp2(m_st[qi] - mn);
                            const float w = vis_l ? precise::exp2(s - mn) : 0.0f;
                            const float lsum = simd_sum(w);
                            l_st[qi] = fma(l_st[qi], fac, lsum);
                            float4 a = a_st[qi] * fac;
                            if (!has_tree_cand) {
                                #pragma unroll
                                for (uint j = 0u; j < 8u; ++j) {
                                    const float wj = simd_shuffle(w, ushort(j));
                                    if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                                }
                            } else {
                                const uint dm = anc_dmask_r[rr];
                                const ulong mp = anc_map_r[rr];
                                #pragma unroll
                                for (uint j = 0u; j < 8u; ++j) {
                                    const float wj = simd_shuffle(w, ushort(j));
                                    if (wj != 0.0f) {
                                        uint2 vj = vu[j];
                                        const uint kp = t0 + j;
                                        if (kp >= max(s_lo, p.pos0) && kp <= s_hi) {
                                            const uint d = kp - p.pos0;
                                            if (d < 16u && ((dm >> d) & 1u) != 0u) {
                                                vj = as_type<uint2>(cand_v[uint((mp >> (d * 4u)) & 0xFu)][lane]);
                                            }
                                        }
                                        a = fma(float4(wj), u2_to_f4(vj), a);
                                    }
                                }
                            }
                            a_st[qi] = a;
                            m_st[qi] = mn;
                        }
                    }
                }
            }
        }

        for (uint q_base = 0u; q_base < nq; q_base += 3u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nb = min(3u, nq - q_base);
            for (uint b = 0u; b < nb; ++b) {
                const uint qi = q_base + b;
                if (lane == 0u) {
                    part_m[sg][b] = m_st[qi];
                    part_l[sg][b] = l_st[qi];
                }
                if (l_st[qi] > 0.0f) part_a[sg][b][lane] = a_st[qi];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nb) {
                const uint qi = q_base + sg;
                float m_tot = -INFINITY, l_tot = 0.0f;
                float4 a_tot = float4(0.0f);
                for (uint s = 0u; s < MR_NSG; ++s) {
                    const float ls = part_l[s][sg];
                    if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
                }
                const uint r = r0 + qi / G, hq = kvh * G + (qi % G);
                if (n_ch == 1u) {
                    const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
                    float4 o4 = float4(0.0f);
                    if (l_tot > 0.0f) {
                        const float mn = max(m_tot, sink_s);
                        const float s_kv = precise::exp2(m_tot - mn);
                        const float s_sn = precise::exp2(sink_s - mn);
                        o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                    }
                    const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
                    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                    st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
                } else {
                    const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
                    if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                    split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                }
            }
        }
    }
    if (n_ch == 1u) return;

    if (!ck_last_tg(ctr + (rg * p.Hk + kvh), n_active_tgs, tid_tg, last_flag_p)) return;

    ck_combine_mr_epilogue<8u>(split_ml, split_acc, sink, gate, out_gated, p,
                               r0, kvh, nq, c_lo, n_ch, sink_stride, sg, lane,
                               smem4, &part_m[0][0], &part_l[0][0]);
}

kernel void ink_attn_decode_mr2(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float4  smem4[8 * 3 * 32];
    alignas(16) threadgroup bfloat4 q_tg[6][32];
    alignas(16) threadgroup bfloat  r_tg[6][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    mr_bf16_body<false, 2u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                            q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                            conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table,
                            out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                            smem4, q_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_mr(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float4  smem4[8 * 3 * 32];
    alignas(16) threadgroup bfloat4 q_tg[12][32];
    alignas(16) threadgroup bfloat  r_tg[12][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    mr_bf16_body<false, 4u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                            q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                            conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table,
                            out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                            smem4, q_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_mr_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float4  smem4[8 * 3 * 32];
    alignas(16) threadgroup bfloat4 q_tg[12][32];
    alignas(16) threadgroup bfloat  r_tg[12][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup uint    last_flag;
    mr_bf16_body<true, 4u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                           q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                           conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table,
                           out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                           smem4, q_tg, r_tg, part_m, part_l, &last_flag);
}

// ============================================================================
// 512-Thread (`16`-Warp, <= 16 KiB = 2 TGs/core!) Dual-Row-Group (`8` Rows = `24` Queries/TG) BF16 Verify:
// - PART_B = 2 -> 15,364 B <= 16 KiB (2 TGs/core = FULL 32/32 warps!) + vectorized `uint4` `r_tg` loads,
//   1-pass barrier-free KV scan with 0-bit parity vs R=1!
// ============================================================================
template <bool TREE, uint MAX_NR_SUB, uint PART_B>
inline void mr8_bf16_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup bfloat4 (*q_tg)[32],
    threadgroup bfloat  (*r_tg)[16],
    threadgroup float   (*part_m)[PART_B],
    threadgroup float   (*part_l)[PART_B],
    threadgroup uint*   last_flag_p) {
    using namespace ad_util;
    constexpr uint MR_NSG = 16u, MR_SUB = 16u, MR_CHUNK = 128u, D = 128u;
    constexpr uint MAX_RG_ROWS = MAX_NR_SUB * 2u;
    constexpr uint NQ_SUB_MAX  = MAX_NR_SUB * 3u;
    const uint kvh = tg.x;
    const uint rg  = tg.y;
    const uint zc  = tg.z;
    const uint r0  = rg * MAX_RG_ROWS;
    (void)ngrid;
    if (kvh >= p.Hk || r0 >= p.R || p.R > 16u) return;

    const uint nr   = min(MAX_RG_ROWS, p.R - r0);
    const uint r1   = r0 + nr - 1u;
    const uint n_rg = (p.R + MAX_RG_ROWS - 1u) / MAX_RG_ROWS;
    const uint G    = p.H / p.Hk; // 3
    const uint nq   = nr * G;     // <= 24

    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_tree = TREE;
    uint min_rg = p.pos_lane[r0], hi_rg = p.pos_lane[r1];
    if (TREE) rg_pos_bounds(r0, nr, p, min_rg, hi_rg);
    const uint lo_rg = (is_full || min_rg + 1u <= p.window) ? 0u : (min_rg + 1u - p.window);
    const uint c_lo  = lo_rg / MR_CHUNK;
    const uint n_ch  = hi_rg / MR_CHUNK - c_lo + 1u;
    if (zc >= n_ch) return;

    const uint c0      = (c_lo + zc) * MR_CHUNK;
    const uint ch_lo   = max(lo_rg, c0);
    const uint ch_hi   = min(hi_rg, c0 + MR_CHUNK - 1u);
    const bool writer  = (rg == n_rg - 1u) && (zc == n_ch - 1u);
    const uint d4      = lane * 4u;
    const uint kv_c    = p.Hk * D;
    const uint kvh_off = kvh * D + d4;

    threadgroup bfloat4 (*cand_k)[32]        = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32]        = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + 16u * 32u * 8u);
    threadgroup float4  (*part_a)[PART_B][32] = (threadgroup float4 (*)[PART_B][32])smem4;

    uint cj_lo = 1u, cj_hi = 0u;
    if (ch_hi >= p.pos0) {
        if (has_tree) {
            cj_lo = 0u;
            cj_hi = p.R - 1u;
        } else {
            cj_lo = (ch_lo > p.pos0) ? (ch_lo - p.pos0) : 0u;
            cj_hi = ch_hi - p.pos0;
        }
    }
    if (writer) {
        cj_lo = 0u;
        cj_hi = p.R - 1u;
    }
    for (uint j = cj_lo + sg; j <= cj_hi; j += MR_NSG) {
        const uint pj = p.pos0 + j;
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        int tcur = int(j);
        for (uint l = 0u; l < 4u; ++l) {
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (has_tree) {
                if (tcur >= 0) {
                    const ulong ro = ulong(uint(tcur)) * p.pkv_stride + kvh_off;
                    xk = ld_bf4(k_raw + ro);
                    xv = ld_bf4(v_raw + ro);
                } else {
                    const int qp = int(p.pos0) + tcur;
                    if (qp >= 0) {
                        const uint rp = uint(qp) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    }
                }
                tcur = tree_step_prev(p.tree_parent, tcur);
            } else {
                const int src_p = int(pj) - int(l);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                        xk = ld_bf4(k_raw + ro);
                        xv = ld_bf4(v_raw + ro);
                    }
                }
            }
            if (l == 0u) {
                xk_cur = xk; xv_cur = xv;
                k_sum += xk; v_sum += xv;
            }
            k_sum = fma(ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]), xk, k_sum);
            v_sum = fma(ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]), xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
        const float4 k_fin = float4(bfloat4(kc * k_mul));
        const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
        const float4 v_fin = float4(bfloat4(vc * v_inv));
        cand_k[j][lane] = bfloat4(k_fin);
        cand_v[j][lane] = bfloat4(v_fin);
        if (writer) {
            const ulong row = kv_row_index(pj, kvh, p, page_table);
            st_bf4(kv_cache_k + row * D + d4, k_fin);
            st_bf4(kv_cache_v + row * D + d4, v_fin);
            const uint rp = pj % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
        }
    }

    const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    for (uint qi = sg; qi < nq; qi += MR_NSG) {
        const uint r = r0 + qi / G, m = qi % G;
        const uint h = kvh * G + m;
        const uint pos_r = p.pos_lane[r];
        const float4 qs4 = ld_bf4(q_raw + ulong(r) * p.nq_stride + h * D + d4) *
                           ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[ulong(r) * r_stride + h * p.d_rel + lane]) *
                   bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos_r + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[qi][lane] = q_fin;
        if (lane < 16u) r_tg[qi][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hz           = sg >> 3u;
    const uint lsg          = sg & 7u;
    const uint rows_per_hz  = (nr <= 4u) ? 2u : 4u;
    const uint r_sub0       = r0 + hz * rows_per_hz;
    const uint nr_sub       = (r_sub0 < r0 + nr) ? min(rows_per_hz, r0 + nr - r_sub0) : 0u;
    const uint nq_sub       = nr_sub * G;
    const uint sink_stride  = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    const float q_sc        = p.scale * LOG2E;

    float  m_st[NQ_SUB_MAX];
    float  l_st[NQ_SUB_MAX];
    float4 a_st[NQ_SUB_MAX];
    #pragma unroll
    for (uint q = 0u; q < NQ_SUB_MAX; ++q) {
        m_st[q] = -INFINITY;
        l_st[q] = 0.0f;
        a_st[q] = float4(0.0f);
    }

    if (nr_sub > 0u) {
        uint min_sub = p.pos_lane[r_sub0], hi_sub = p.pos_lane[r_sub0 + nr_sub - 1u];
        if (TREE) rg_pos_bounds(r_sub0, nr_sub, p, min_sub, hi_sub);
        const uint lo_sub    = (is_full || min_sub + 1u <= p.window) ? 0u : (min_sub + 1u - p.window);
        const uint lo_hi_sub = (is_full || hi_sub  + 1u <= p.window) ? 0u : (hi_sub  + 1u - p.window);
        const uint s_lo      = max(max(ch_lo, lo_sub), c0 + lsg * MR_SUB);
        const uint s_hi      = min(min(ch_hi, hi_sub), c0 + lsg * MR_SUB + MR_SUB - 1u);
        uint  anc_dmask_r[MAX_NR_SUB];
        ulong anc_map_r[MAX_NR_SUB];
        #pragma unroll
        for (uint rr = 0u; rr < MAX_NR_SUB; ++rr) {
            anc_dmask_r[rr] = 0u;
            anc_map_r[rr]   = 0ul;
        }
        if (TREE) {
            for (uint rr = 0u; rr < nr_sub; ++rr) build_anc_depth_map(r_sub0 + rr, p, anc_dmask_r[rr], anc_map_r[rr]);
        }
        if (s_lo <= s_hi) {
            for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                const bool fast_bf16 = !TREE && (t0 >= s_lo) && (t0 >= lo_hi_sub) &&
                                       (t0 + 7u <= s_hi) && (t0 + 7u < p.pos0) &&
                                       (min_sub >= (t0 + 7u) + p.E_rel) &&
                                       (is_full || ((t0 % p.ring_cap) + 7u < p.ring_cap));
                if (fast_bf16) {
                    const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                    uint2 ku[8], vu[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const ulong rj = (row0 + j) * D + d4;
                        ku[j] = *(device const uint2*)(kv_cache_k + rj);
                        vu[j] = *(device const uint2*)(kv_cache_v + rj);
                    }
                    const uint qg_base = hz * rows_per_hz * 3u;
                    for (uint ql = 0u; ql < nq_sub; ++ql) {
                        const float4 qv = float4(q_tg[qg_base + ql][lane]);
                        float part[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(ku[j]));
                        const float sr   = rs8_sum(part, lane);
                        const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                        const float mx   = simd_max(s);
                        const float mn   = max(m_st[ql], mx);
                        const float fac  = (m_st[ql] == -INFINITY) ? 0.0f : precise::exp2(m_st[ql] - mn);
                        const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                        const float lsum = simd_sum(w);
                        l_st[ql] = fma(l_st[ql], fac, lsum);
                        float4 a = a_st[ql] * fac;
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const float wj = simd_shuffle(w, ushort(j));
                            if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                        }
                        a_st[ql] = a;
                        m_st[ql] = mn;
                    }
                    continue;
                }
                uint2 ku[8], vu[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    if (kp >= s_lo && kp <= s_hi) {
                        if (kp < p.pos0) {
                            const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                            ku[j] = *(device const uint2*)(kv_cache_k + row * D + d4);
                            vu[j] = *(device const uint2*)(kv_cache_v + row * D + d4);
                        } else if (!TREE) {
                            ku[j] = as_type<uint2>(cand_k[kp - p.pos0][lane]);
                            vu[j] = as_type<uint2>(cand_v[kp - p.pos0][lane]);
                        } else {
                            ku[j] = uint2(0u);
                            vu[j] = uint2(0u);
                        }
                    } else {
                        ku[j] = uint2(0u);
                        vu[j] = uint2(0u);
                    }
                }

                const uint kp_l = t0 + lane;
                const bool has_tree_cand = TREE && (t0 + 7u >= p.pos0);
                for (uint rr = 0u; rr < nr_sub; ++rr) {
                    const uint pos_r = p.pos_lane[r_sub0 + rr];
                    const uint lo_r  = (is_full || pos_r + 1u <= p.window) ? 0u : (pos_r + 1u - p.window);
                    bool vis_l = (lane < 8u) && (kp_l >= max(s_lo, lo_r)) && (kp_l <= min(s_hi, pos_r));
                    if (has_tree_cand && vis_l && kp_l >= p.pos0) {
                        const uint dl = kp_l - p.pos0;
                        vis_l = (dl < 16u) && (((anc_dmask_r[rr] >> dl) & 1u) != 0u);
                    }
                    const uint dist  = pos_r - kp_l;
                    const bool has_rel = vis_l && (dist < p.E_rel);
                    uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                    if (has_rel) {
                        device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                        pr0 = prow[0];
                        pr1 = prow[1];
                    }
                    for (uint m = 0u; m < 3u; ++m) {
                        const uint ql = rr * 3u + m;
                        const uint qg = (hz * rows_per_hz + rr) * 3u + m;
                        const float4 qv = float4(q_tg[qg][lane]);
                        float part[8];
                        if (!has_tree_cand) {
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) part[j] = dot4_fma(qv, u2_to_f4(ku[j]));
                        } else {
                            const uint dm = anc_dmask_r[rr];
                            const ulong mp = anc_map_r[rr];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                uint2 kj = ku[j];
                                const uint kp = t0 + j;
                                if (kp >= max(s_lo, p.pos0) && kp <= s_hi) {
                                    const uint d = kp - p.pos0;
                                    if (d < 16u && ((dm >> d) & 1u) != 0u) {
                                        kj = as_type<uint2>(cand_k[uint((mp >> (d * 4u)) & 0xFu)][lane]);
                                    }
                                }
                                part[j] = dot4_fma(qv, u2_to_f4(kj));
                            }
                        }
                        float s = rs8_sum(part, lane);
                        if (vis_l) {
                            float relb = 0.0f;
                            if (has_rel) {
                                const uint4 rv0 = *(threadgroup const uint4*)(&r_tg[qg][0]);
                                const uint4 rv1 = *(threadgroup const uint4*)(&r_tg[qg][8]);
                                const uint rw[8] = {rv0.x, rv0.y, rv0.z, rv0.w, rv1.x, rv1.y, rv1.z, rv1.w};
                                const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                                float acc = 0.0f;
                                #pragma unroll
                                for (uint jj = 0u; jj < 8u; ++jj) {
                                    acc = fma(as_type<float>(rw[jj] << 16),         as_type<float>(pw[jj] << 16), acc);
                                    acc = fma(as_type<float>(rw[jj] & 0xFFFF0000u), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                                }
                                relb = float(bfloat(acc));
                            }
                            s = fma(s, q_sc, relb * LOG2E);
                        } else {
                            s = -INFINITY;
                        }
                        const float mx = simd_max(s);
                        if (mx != -INFINITY) {
                            const float mn = max(m_st[ql], mx);
                            const float fac = (m_st[ql] == -INFINITY) ? 0.0f : precise::exp2(m_st[ql] - mn);
                            const float w = vis_l ? precise::exp2(s - mn) : 0.0f;
                            const float lsum = simd_sum(w);
                            l_st[ql] = fma(l_st[ql], fac, lsum);
                            float4 a = a_st[ql] * fac;
                            if (!has_tree_cand) {
                                #pragma unroll
                                for (uint j = 0u; j < 8u; ++j) {
                                    const float wj = simd_shuffle(w, ushort(j));
                                    if (wj != 0.0f) a = fma(float4(wj), u2_to_f4(vu[j]), a);
                                }
                            } else {
                                const uint dm = anc_dmask_r[rr];
                                const ulong mp = anc_map_r[rr];
                                #pragma unroll
                                for (uint j = 0u; j < 8u; ++j) {
                                    const float wj = simd_shuffle(w, ushort(j));
                                    if (wj != 0.0f) {
                                        uint2 vj = vu[j];
                                        const uint kp = t0 + j;
                                        if (kp >= max(s_lo, p.pos0) && kp <= s_hi) {
                                            const uint d = kp - p.pos0;
                                            if (d < 16u && ((dm >> d) & 1u) != 0u) {
                                                vj = as_type<uint2>(cand_v[uint((mp >> (d * 4u)) & 0xFu)][lane]);
                                            }
                                        }
                                        a = fma(float4(wj), u2_to_f4(vj), a);
                                    }
                                }
                            }
                            a_st[ql] = a;
                            m_st[ql] = mn;
                        }
                    }
                }
            }
        }
    }

    for (uint hz_step = 0u; hz_step < 2u; ++hz_step) {
        const uint r_base_h = hz_step * rows_per_hz;
        if (r_base_h >= nr) break;
        const uint nq_h = min(rows_per_hz, nr - r_base_h) * G;
        for (uint ql_base = 0u; ql_base < nq_h; ql_base += PART_B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nb = min(PART_B, nq_h - ql_base);
            if (hz == hz_step) {
                for (uint b = 0u; b < nb; ++b) {
                    const uint ql = ql_base + b;
                    if (lane == 0u) {
                        part_m[lsg][b] = m_st[ql];
                        part_l[lsg][b] = l_st[ql];
                    }
                    if (l_st[ql] > 0.0f) part_a[lsg][b][lane] = a_st[ql];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < nb) {
                const uint qi = r_base_h * G + ql_base + sg;
                float m_tot = -INFINITY, l_tot = 0.0f;
                float4 a_tot = float4(0.0f);
                for (uint s = 0u; s < 8u; ++s) {
                    const float ls = part_l[s][sg];
                    if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
                }
                const uint r = r0 + qi / G, hq = kvh * G + (qi % G);
                if (n_ch == 1u) {
                    const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
                    float4 o4 = float4(0.0f);
                    if (l_tot > 0.0f) {
                        const float mn = max(m_tot, sink_s);
                        const float s_kv = precise::exp2(m_tot - mn);
                        const float s_sn = precise::exp2(sink_s - mn);
                        o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                    }
                    const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
                    const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                    st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
                } else {
                    const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
                    if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                    split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                }
            }
        }
    }
    if (n_ch == 1u) return;

    if (!ck_last_tg(ctr + (rg * p.Hk + kvh), n_ch, tid_tg, last_flag_p)) return;

    ck_combine_mr_epilogue<16u>(split_ml, split_acc, sink, gate, out_gated, p,
                                r0, kvh, nq, c_lo, n_ch, sink_stride, sg, lane,
                                smem4, &part_m[0][0], &part_l[0][0]);
}

kernel void ink_attn_decode_mr8(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 16384 B smem4 (PART_B=4 -> 2x fewer epilogue barriers!) + 6144 B q_tg + 768 B r_tg + 512 B part_m/l + 4 B = 23,812 B <= 32 KiB
    alignas(16) threadgroup float4  smem4[8 * 4 * 32];
    alignas(16) threadgroup bfloat4 q_tg[24][32];
    alignas(16) threadgroup bfloat  r_tg[24][16];
    threadgroup float   part_m[16][4];
    threadgroup float   part_l[16][4];
    threadgroup uint    last_flag;
    mr8_bf16_body<false, 4u, 4u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                                 q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                                 conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table,
                                 out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                                 smem4, q_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_mr8_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device const int*    page_table   [[buffer(17)]],
    device ushort*       out_gated    [[buffer(18)]],
    coherent(device) device float2* split_ml  [[buffer(19)]],
    coherent(device) device float4* split_acc [[buffer(20)]],
    device atomic_uint*  ctr          [[buffer(21)]],
    constant ad_util::AttnDecodeParams& p [[buffer(22)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float4  smem4[8 * 4 * 32];
    alignas(16) threadgroup bfloat4 q_tg[24][32];
    alignas(16) threadgroup bfloat  r_tg[24][16];
    threadgroup float   part_m[16][4];
    threadgroup float   part_l[16][4];
    threadgroup uint    last_flag;
    mr8_bf16_body<true, 4u, 4u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                                q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                                conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v, page_table,
                                out_gated, split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                                smem4, q_tg, r_tg, part_m, part_l, &last_flag);
}

// ============================================================================
// Single-dispatch chunked GQA decode / linear-chain verify for Quantized & WHT-128 KV
// (`kv_dtype` in {Q8_B32, WHT_KQ8B16_VQ8B32, WHT_KQ8B16_VQ4B32}, R = 1..16).
// Shares every quantized/hot-slab K/V row across all 3 GQA query heads, hoists
// page_table per 8-key tile, evaluates rank-16 rel_proj_t on-the-fly, and merges
// chunks in 1 single dispatch (16K-64K context at ~2x BF16 speed!).
// ============================================================================
template <bool TREE>
inline void chunked_quant_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device half*         kv_scales_k,
    device half*         kv_scales_v,
    device ushort*       kv_hot_bf16,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint  tid,
    uint  sg,
    uint  lane,
    threadgroup float4* smem4,
    threadgroup float4 (*q_tg)[32],
    threadgroup float4 (*qw_tg)[32],
    threadgroup float  (*r_tg)[16],
    threadgroup float  (*part_m)[3],
    threadgroup float  (*part_l)[3],
    threadgroup uint*  last_flag_p) {
    using namespace ad_util;
    constexpr uint CK_NSG = 8u, CK_SUB = 16u, CK_CHUNK = 128u;
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint zc  = tg.z;
    if (kvh >= p.Hk || r >= p.R) return;

    const uint G = p.H / p.Hk; // 3
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_tree = TREE;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint pos = p.pos_lane[r];
    const uint lo  = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo = lo / CK_CHUNK;
    const uint n_ch = pos / CK_CHUNK - c_lo + 1u;
    if (zc >= n_ch) return;
    const uint c0    = (c_lo + zc) * CK_CHUNK;
    const uint ch_lo = max(lo, c0);
    const uint ch_hi = min(pos, c0 + CK_CHUNK - 1u);
    const bool writer = (r == p.R - 1u) && (zc == n_ch - 1u);
    const uint d4 = lane * 4u;
    const uint kv_c = p.Hk * p.Dh;
    const uint kvh_off = kvh * p.Dh + d4;

    threadgroup bfloat4 (*cand_k)[32]   = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32]   = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + 16u * 32u * 8u);
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])smem4;

    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    uint cj_lo = 1u, cj_hi = 0u;
    if (ch_hi >= p.pos0) {
        if (has_tree) {
            cj_lo = 0u;
            cj_hi = p.R - 1u;
        } else {
            cj_lo = (ch_lo > p.pos0) ? (ch_lo - p.pos0) : 0u;
            cj_hi = ch_hi - p.pos0;
        }
    }
    if (writer) {
        cj_lo = 0u;
        cj_hi = p.R - 1u;
    }
    for (uint j = cj_lo + sg; j <= cj_hi; j += CK_NSG) {
        const uint pj = p.pos0 + j;
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        int tcur = int(j);
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (has_tree) {
                if (tcur >= 0) {
                    const ulong ro = ulong(uint(tcur)) * p.pkv_stride + kvh_off;
                    xk = ld_bf4(k_raw + ro);
                    xv = ld_bf4(v_raw + ro);
                } else {
                    const int qp = int(p.pos0) + tcur;
                    if (qp >= 0) {
                        const uint rp = uint(qp) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    }
                }
                tcur = tree_step_prev(p.tree_parent, tcur);
            } else {
                const int src_p = int(pj) - int(l);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                        xk = ld_bf4(k_raw + ro);
                        xv = ld_bf4(v_raw + ro);
                    }
                }
            }
            if (l == 0u) {
                xk_cur = xk; xv_cur = xv;
                k_sum += xk; v_sum += xv;
            }
            const float4 wk = ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]);
            const float4 wv = ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]);
            k_sum = fma(wk, xk, k_sum);
            v_sum = fma(wv, xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
        const float4 k_fin = float4(bfloat4(kc * k_mul));
        const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(p.Dh)) + p.eps);
        const float4 v_fin = float4(bfloat4(vc * v_inv));
        if ((p.flags & 64u) != 0u || j == r) {
            cand_k[j][lane] = bfloat4(k_fin);
            cand_v[j][lane] = bfloat4(v_fin);
        } else {
            half hs_k, hs_v;
            const char4 kq = quant_pack_q8(uses_wht ? wht128_sg(k_fin, lane) : k_fin, k_bsz, hs_k);
            const uint vq_u = (p.kv_dtype == 3u)
                ? uint(quant_pack_v_q4(v_fin, hs_v))
                : as_type<uint>(quant_pack_q8(v_fin, 32u, hs_v));
            cand_k[j][lane] = as_type<bfloat4>(uint2(as_type<uint>(kq), uint(as_type<ushort>(hs_k))));
            cand_v[j][lane] = as_type<bfloat4>(uint2(vq_u, uint(as_type<ushort>(hs_v))));
        }
        if (writer) {
            const ulong row = kv_row_index(pj, kvh, p, page_table);
            if (uses_wht) {
                quant_store_q8(wht128_sg(k_fin, lane), 16u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            } else {
                quant_store_q8(k_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_k, kv_scales_k);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v_fin, row, p.Dh, lane, (device uchar*)kv_cache_v, kv_scales_v);
            } else {
                quant_store_q8(v_fin, 32u, row, p.Dh, lane, (device char*)kv_cache_v, kv_scales_v);
            }
            if ((p.flags & 64u) != 0u) {
                const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4, k_fin);
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4, v_fin);
            }
            const uint rp = pj % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
        }
    }

    const float q_sc = p.scale * LOG2E;
    const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    float tau = 1.0f;
    bool use_tau = false;
    if (is_full && p.tau_floor > 0u) {
        const float ratio = float(pos + 1u) / float(p.tau_floor);
        if (ratio > 1.0f) {
            tau = 1.0f + p.tau_alpha * precise::log(ratio);
            use_tau = true;
        }
    }
    if (sg + 3u >= CK_NSG) {
        const uint m = CK_NSG - 1u - sg;
        const uint h = kvh * G + m;
        const float4 qs4 = ld_bf4(q_raw + ulong(r) * p.nq_stride + h * p.Dh + d4) *
                           ld_bf4(q_l2_scale + h * p.Dh + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        float4 q_fin = float4(bfloat4(qs4 * q_mul));
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[ulong(r) * r_stride + h * p.d_rel + lane]) *
                   bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        float r_fin = float(bfloat(r_el * r_mul));
        if (use_tau) {
            q_fin = float4(bfloat4(q_fin * tau));
            r_fin = float(bfloat(r_fin * tau));
        }
        q_tg[m][lane]  = q_fin;
        qw_tg[m][lane] = uses_wht ? wht128_sg(q_fin, lane) : q_fin;
        if (lane < 16u) r_tg[m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv[3], qwv[3];
    for (uint m = 0u; m < 3u; ++m) {
        qv[m]  = q_tg[m][lane];
        qwv[m] = qw_tg[m][lane];
    }

    float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
    float  l_st[3] = {0.0f, 0.0f, 0.0f};
    float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
    const uint k_nb  = p.Dh / k_bsz;
    const uint v_nb  = p.Dh >> 5u;

    uint  anc_dmask = 0u;
    ulong anc_map   = 0ul;
    if (has_tree) build_anc_depth_map(r, p, anc_dmask, anc_map);

    const uint s_lo = max(ch_lo, c0 + sg * CK_SUB);
    const uint s_hi = min(ch_hi, c0 + sg * CK_SUB + CK_SUB - 1u);
    if (s_lo <= s_hi) {
        for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
            const ulong pg_row0 = (is_full && t0 < p.pos0)
                ? ((ulong(uint(page_table[t0 / p.page_tokens])) * p.Hk + kvh) * p.page_tokens + (t0 % p.page_tokens))
                : 0ul;
            float s_m[3];
            uint  bf_mask = 0u;
            {
                uint2 ku2[8];
                half  sk_h[8];
                uint  wht_mask = 0u;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    ku2[j]  = uint2(0u);
                    sk_h[j] = half(0.0f);
                    if (kp >= s_lo && kp <= s_hi) {
                        if (kp >= p.pos0) {
                            const uint d = kp - p.pos0;
                            const bool cand_ok = (!has_tree) || ((d < 16u) && (((anc_dmask >> d) & 1u) != 0u));
                            if (cand_ok) {
                                const uint jc = has_tree ? uint((anc_map >> (d * 4u)) & 0xFu) : d;
                                const uint2 ck = as_type<uint2>(cand_k[jc][lane]);
                                if ((p.flags & 64u) != 0u || jc == r) {
                                    ku2[j] = ck;
                                    bf_mask |= (1u << j);
                                } else {
                                    ku2[j].x = ck.x;
                                    sk_h[j]  = as_type<half>(ushort(ck.y));
                                    if (uses_wht) wht_mask |= (1u << j);
                                }
                            }
                        } else if (key_is_in_hot_slab(kp, pos, p.flags, p.kv_dtype)) {
                            const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                            ku2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, p.Dh) + d4);
                            bf_mask |= (1u << j);
                        } else {
                            const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                            sk_h[j]  = kv_scales_k[row * k_nb + d4 / k_bsz];
                            ku2[j].x = *(device const uint*)((device const char*)kv_cache_k + row * p.Dh + d4);
                            if (uses_wht) wht_mask |= (1u << j);
                        }
                    }
                }
                const uint kp_l = t0 + lane;
                bool vis_l = (lane < 8u) && (kp_l >= s_lo) && (kp_l <= s_hi);
                if (has_tree && vis_l && kp_l >= p.pos0) {
                    const uint dl = kp_l - p.pos0;
                    vis_l = (dl < 16u) && (((anc_dmask >> dl) & 1u) != 0u);
                }
                const uint dist = pos - kp_l;
                const bool has_rel = vis_l && (dist < p.E_rel);
                uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                if (has_rel) {
                    device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                    pr0 = prow[0];
                    pr1 = prow[1];
                }
                float p0[8], p1[8], p2[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float4 kfj = unpack_k_quant1(ku2[j], sk_h[j], ((bf_mask >> j) & 1u) != 0u);
                    const bool uw = ((wht_mask >> j) & 1u) != 0u;
                    p0[j] = dot4_fma(uw ? qwv[0] : qv[0], kfj);
                    p1[j] = dot4_fma(uw ? qwv[1] : qv[1], kfj);
                    p2[j] = dot4_fma(uw ? qwv[2] : qv[2], kfj);
                }
                const float s_raw[3] = {rs8_sum(p0, lane), rs8_sum(p1, lane), rs8_sum(p2, lane)};
                const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                for (uint m = 0u; m < 3u; ++m) {
                    if (vis_l) {
                        float relb = 0.0f;
                        if (has_rel) {
                            threadgroup const float* rv = &r_tg[m][0];
                            float acc = 0.0f;
                            #pragma unroll
                            for (uint jj = 0u; jj < 8u; ++jj) {
                                acc = fma(rv[2u * jj],      as_type<float>(pw[jj] << 16), acc);
                                acc = fma(rv[2u * jj + 1u], as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                            }
                            relb = float(bfloat(acc));
                        }
                        s_m[m] = fma(s_raw[m], q_sc, relb * LOG2E);
                    } else {
                        s_m[m] = -INFINITY;
                    }
                }
            }
            const float mx0 = simd_max(s_m[0]);
            const float mx1 = simd_max(s_m[1]);
            const float mx2 = simd_max(s_m[2]);
            if (mx0 != -INFINITY || mx1 != -INFINITY || mx2 != -INFINITY) {
                uint2 vu2[8];
                half  sv_h[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kp = t0 + j;
                    vu2[j]  = uint2(0u);
                    sv_h[j] = half(0.0f);
                    if (kp >= s_lo && kp <= s_hi) {
                        if (kp >= p.pos0) {
                            const uint d = kp - p.pos0;
                            const bool cand_ok = (!has_tree) || ((d < 16u) && (((anc_dmask >> d) & 1u) != 0u));
                            if (cand_ok) {
                                const uint jc = has_tree ? uint((anc_map >> (d * 4u)) & 0xFu) : d;
                                const uint2 cv = as_type<uint2>(cand_v[jc][lane]);
                                if (((bf_mask >> j) & 1u) != 0u) {
                                    vu2[j] = cv;
                                } else {
                                    vu2[j].x = cv.x;
                                    sv_h[j]  = as_type<half>(ushort(cv.y));
                                }
                            }
                        } else if (((bf_mask >> j) & 1u) != 0u) {
                            const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                            vu2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, p.Dh) + d4);
                        } else {
                            const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                            sv_h[j] = kv_scales_v[row * v_nb + (d4 >> 5u)];
                            if (p.kv_dtype == 3u) {
                                vu2[j].x = uint(*(device const ushort*)((device const uchar*)kv_cache_v + row * (p.Dh >> 1u) + lane * 2u));
                            } else {
                                vu2[j].x = *(device const uint*)((device const char*)kv_cache_v + row * p.Dh + d4);
                            }
                        }
                    }
                }
                const float mx_arr[3] = {mx0, mx1, mx2};
                float w_m[3] = {0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint m = 0u; m < 3u; ++m) {
                    const float mx = mx_arr[m];
                    if (mx != -INFINITY) {
                        const float s = s_m[m];
                        const float mn = max(m_st[m], mx);
                        const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                        const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                        const float lsum = simd_sum(w);
                        l_st[m] = fma(l_st[m], fac, lsum);
                        a_st[m] *= fac;
                        m_st[m] = mn;
                        w_m[m]  = w;
                    }
                }
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float w0 = simd_shuffle(w_m[0], ushort(j));
                    const float w1 = simd_shuffle(w_m[1], ushort(j));
                    const float w2 = simd_shuffle(w_m[2], ushort(j));
                    if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                        const float4 vfj = unpack_v_quant1(vu2[j], sv_h[j], ((bf_mask >> j) & 1u) != 0u, p.kv_dtype);
                        if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                        if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                        if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < 3u; ++m) {
        if (lane == 0u) {
            part_m[sg][m] = m_st[m];
            part_l[sg][m] = l_st[m];
        }
        if (l_st[m] > 0.0f) part_a[sg][m][lane] = a_st[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);
    const uint hq = kvh * G + min(sg, G - 1u);
    if (sg < G) {
        for (uint s = 0u; s < CK_NSG; ++s) {
            const float ls = part_l[s][sg];
            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
        }
    }

    const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
    if (n_ch > 1u) {
        if (sg < G) {
            if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
            split_acc[(ml_base + zc) * 32u + lane] = a_tot;
        }
        const bool last = ck_last_tg(ctr + (ulong(r) * p.Hk + kvh), n_ch, tid, last_flag_p);
        if (!last) return;
        ck_combine_r1_par<8u>(split_ml, split_acc, r, kvh, n_ch, p.num_splits, p.H,
                              sg, lane, smem4, m_tot, l_tot, a_tot);
    }

    if (sg < G) {
        const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
        const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * p.Dh + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + (ulong(r) * p.H + hq) * p.Dh + d4, o4 * sig);
    }
}

kernel void ink_attn_decode_chunked_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 smem4[8 * 3 * 32];
    threadgroup float4 q_tg[3][32];
    threadgroup float4 qw_tg[3][32];
    threadgroup float  r_tg[3][16];
    threadgroup float  part_m[8][3];
    threadgroup float  part_l[8][3];
    threadgroup uint   last_flag;
    chunked_quant_body<false>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                              q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                              conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                              kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                              split_ml, split_acc, ctr, p, tg, tid, sg, lane,
                              smem4, q_tg, qw_tg, r_tg, part_m, part_l, &last_flag);
}

kernel void ink_attn_decode_chunked_quant_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 smem4[8 * 3 * 32];
    threadgroup float4 q_tg[3][32];
    threadgroup float4 qw_tg[3][32];
    threadgroup float  r_tg[3][16];
    threadgroup float  part_m[8][3];
    threadgroup float  part_l[8][3];
    threadgroup uint   last_flag;
    chunked_quant_body<true>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                             q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                             conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                             kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                             split_ml, split_acc, ctr, p, tg, tid, sg, lane,
                             smem4, q_tg, qw_tg, r_tg, part_m, part_l, &last_flag);
}

// ============================================================================
// Ultra-Fast 512-Thread (`16`-Warp, `256`-Key/TG) Quantized / WHT-128 R==1 Decode (`ink_attn_decode_m1_quant`):
// - `15,076 B <= 16,384 B` TG SRAM -> 2 TGs/core = FULL 32/32 WARPS (100% GPU occupancy)!
// - Halves `n_ch` (`2,052` TGs instead of `4,104` at 64K -> `2x` fewer `seq_cst` atomic fences!),
//   parallel `K`/`V` `CONV_PRE` overlapped with `Q/QW/R`, zero-spill `20`-VGPR packed `ku2`/`vu2` scan,
//   and 12-warp parallel 4-segment `split_ml/acc` combine (0-bit identical to `chunked_quant` & `mr_quant`!).
// ============================================================================
kernel void ink_attn_decode_m1_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg    [[threadgroup_position_in_grid]],
    uint3 ngrid [[threadgroups_per_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg    [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]]) {
    using namespace ad_util;
    constexpr uint CK_SUB = 16u, CH128 = 128u, D = 128u;
    const uint kvh = tg.x;
    if (kvh >= p.Hk || p.R == 0u) return;

    const uint G        = p.H / p.Hk; // 3
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint pos      = p.pos_lane[0];
    const uint lo       = (is_full || pos + 1u <= p.window) ? 0u : (pos + 1u - p.window);
    const uint c_lo_128 = lo / CH128;
    const uint n_ch_128 = pos / CH128 - c_lo_128 + 1u;
    const uint n_ch_256 = (n_ch_128 + 1u) >> 1u;
    uint zc_beg = 0u, zc_end = 0u, n_active_tgs = 0u;
    if (!split_z_range(tg.z, ngrid.z, n_ch_256, zc_beg, zc_end, n_active_tgs)) return;

    const uint hz      = sg >> 3u;
    const uint lsg     = sg & 7u;
    const uint d4      = lane * 4u;
    const uint kv_c    = p.Hk * D;
    const uint kvh_off = kvh * D + d4;
    const bool writer  = (zc_end == n_ch_256);

    // 12,288 B `smem4` + 768 B `q_tg` + 1,536 B `qw_tg` + 96 B `r_tg` + 384 B `part_m/l` + 4 B = 15,076 B <= 16 KB!
    threadgroup float4  smem4[8 * 3 * 32];
    threadgroup bfloat4 (*cand_kv)[32]   = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup float4  (*part_a)[3][32] = (threadgroup float4 (*)[3][32])smem4;
    threadgroup bfloat4 q_tg[3][32];
    threadgroup float4  qw_tg[3][32];
    threadgroup bfloat  r_tg[3][16];
    threadgroup float   part_m[16][3];
    threadgroup float   part_l[16][3];
    threadgroup uint    last_flag;

    if (writer && sg < 2u) {
        const bool do_v = (sg == 1u);
        device const ushort* taps_p = do_v ? v_taps : k_taps;
        device const ushort* raw_p  = do_v ? v_raw  : k_raw;
        device const ushort* sw_p   = do_v ? v_sconv_w : k_sconv_w;
        device ushort*       ring_p = do_v ? conv_ring_v : conv_ring_k;
        const uint pj = p.pos0;
        float4 x_cur = float4(0.0f), c_sum = float4(0.0f);
        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = ulong(kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) dt[l] = bf2f(taps_p[toff + l]);
        }
        #pragma unroll
        for (uint l = 0u; l < 4u; ++l) {
            const int src_p = int(pj) - int(l);
            float4 x = float4(0.0f);
            if (src_p >= 0) {
                x = (uint(src_p) < p.pos0)
                    ? ld_bf4(ring_p + ulong(uint(src_p) % p.conv_rr) * kv_c + kvh_off)
                    : ld_bf4(raw_p + kvh_off);
            }
            if (l == 0u) {
                x_cur = x;
                c_sum += x;
            }
            c_sum = fma(ld_bf4(sw_p + ulong(l) * kv_c + kvh_off) + float4(dt[l]), x, c_sum);
        }
        const float4 cc = float4(bfloat4(c_sum * p.cscale));
        float4 fin;
        const ulong row = kv_row_index(pj, kvh, p, page_table);
        if (!do_v) {
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(cc, cc))) + p.src_eps), 1.0f);
            fin = float4(bfloat4(cc * k_mul));
            if (uses_wht) {
                quant_store_q8(wht128_sg(fin, lane), 16u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
            } else {
                quant_store_q8(fin, 32u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
            }
        } else {
            const float v_inv = precise::rsqrt(simd_sum(dot(cc, cc)) * (1.0f / float(D)) + p.eps);
            fin = float4(bfloat4(cc * v_inv));
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(fin, row, D, lane, (device uchar*)kv_cache_v, kv_scales_v);
            } else {
                quant_store_q8(fin, 32u, row, D, lane, (device char*)kv_cache_v, kv_scales_v);
            }
        }
        cand_kv[sg][lane] = bfloat4(fin);
        if ((p.flags & 64u) != 0u) {
            const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
            st_bf4(kv_hot_bf16 + hot_row_offset(slot, sg, kvh, p.Hk, D) + d4, fin);
        }
        st_bf4(ring_p + ulong(pj % p.conv_rr) * kv_c + kvh_off, x_cur);
    }

    const float q_sc = p.scale * LOG2E;
    if (sg >= 13u) {
        const uint m = 15u - sg;
        const uint h = kvh * G + m;
        const float4 qs4 = ld_bf4(q_raw + h * D + d4) * ld_bf4(q_l2_scale + h * D + d4);
        const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
        bfloat4 q_fin = bfloat4(qs4 * q_mul);
        float r_el = 0.0f;
        if (lane < p.d_rel) {
            r_el = bf2f(r_raw[h * p.d_rel + lane]) * bf2f(rel_l2_scale[h * p.d_rel + lane]);
        }
        const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
        bfloat r_fin = bfloat(r_el * r_mul);
        if (is_full && p.tau_floor > 0u) {
            const float ratio = float(pos + 1u) / float(p.tau_floor);
            if (ratio > 1.0f) {
                const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                q_fin = bfloat4(float4(q_fin) * tau);
                r_fin = bfloat(float(r_fin) * tau);
            }
        }
        q_tg[m][lane]  = q_fin;
        qw_tg[m][lane] = uses_wht ? wht128_sg(float4(q_fin), lane) : float4(q_fin);
        if (lane < 16u) r_tg[m][lane] = r_fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_bsz = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb  = D / k_bsz;
    const uint v_nb  = D >> 5u;
    const uint hq = kvh * G + min(sg, G - 1u);
    const ulong ml_base = ulong(hq) * p.num_splits;
    float  m_tot = -INFINITY, l_tot = 0.0f;
    float4 a_tot = float4(0.0f);

    for (uint zc = zc_beg; zc < zc_end; ++zc) {
        if (zc > zc_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint z0          = zc * 2u;
        const uint z1          = z0 + 1u;
        const bool has_z1      = (z1 < n_ch_128);
        const bool active_half = (hz == 0u) || has_z1;
        const uint z_my        = z0 + hz;
        const uint c0_my       = (c_lo_128 + z_my) * CH128;
        const uint ch_lo       = max(lo, c0_my);
        const uint ch_hi       = min(pos, c0_my + CH128 - 1u);

        float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l_st[3] = {0.0f, 0.0f, 0.0f};
        float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

        if (active_half) {
            const uint s_lo = max(ch_lo, c0_my + lsg * CK_SUB);
            const uint s_hi = min(ch_hi, c0_my + lsg * CK_SUB + CK_SUB - 1u);
            if (s_lo <= s_hi) {
                const bool b2    = (lane & 4u) != 0u;
                const bool b1    = (lane & 2u) != 0u;
                const bool b0    = (lane & 1u) != 0u;
                const uint sk_hi = (lane >> 2u) & 1u;
                const uint sk_l  = lane >> 3u;
                for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                    const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                    const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
                    const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
                    const bool fast_wht = uses_wht && (t0 >= 4u) && (t0 >= s_lo) && (t0 + 7u <= s_hi) &&
                                          (t0 + 7u < p.pos0) && (pos - (t0 + 7u) >= p.E_rel) &&
                                          !key_is_in_hot_slab(t0 + 7u, pos, p.flags, p.kv_dtype);
                    if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 3u) {
                        // Tight Q4 scope (`qw_tg` in SRAM -> <= 46 VGPRs, 2-key staged rs8 1x K unpack, branchless V FMA!)
                        const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                        const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                        const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                        uint kx[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                        }
                        device const uint* vp4 = (device const uint*)((device const uchar*)kv_cache_v + row0 * 64ul);
                        uint vp_raw[4];
                        #pragma unroll
                        for (uint pv = 0u; pv < 4u; ++pv) {
                            vp_raw[pv] = vp4[pv * 32u + lane];
                        }
                        auto unpk_k = [&](uint j) -> float4 {
                            const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                            const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                            return float4(as_type<char4>(kx[j])) * sk;
                        };
                        float w2_0[3];
                        {
                            float w4_0[3];
                            const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                            }
                            const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                            }
                        }
                        float w_m[3];
                        {
                            float w4_1[3];
                            const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                            }
                            const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                                const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                                const float mx   = simd_max(s);
                                const float mn   = max(m_st[m], mx);
                                const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                                const float lsum = simd_sum(w);
                                l_st[m]  = fma(l_st[m], fac, lsum);
                                a_st[m] *= fac;
                                m_st[m]  = mn;
                                w_m[m]   = w;
                            }
                        }
                        const uint v_shift = (lane & 1u) * 16u;
                        const ushort v_l0  = ushort(lane >> 1u);
                        const ushort v_l1  = ushort(16u + (lane >> 1u));
                        #pragma unroll
                        for (uint pv = 0u; pv < 4u; ++pv) {
                            const uint u0 = simd_shuffle(vp_raw[pv], v_l0) >> v_shift;
                            const uint u1 = simd_shuffle(vp_raw[pv], v_l1) >> v_shift;
                            const uint j0 = pv * 2u;
                            const uint j1 = j0 + 1u;
                            {
                                const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                                const float w0 = simd_shuffle(w_m[0], ushort(j0));
                                const float w1 = simd_shuffle(w_m[1], ushort(j0));
                                const float w2 = simd_shuffle(w_m[2], ushort(j0));
                                if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                    const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                                    a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                    a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                    a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                }
                            }
                            {
                                const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                                const float w0 = simd_shuffle(w_m[0], ushort(j1));
                                const float w1 = simd_shuffle(w_m[1], ushort(j1));
                                const float w2 = simd_shuffle(w_m[2], ushort(j1));
                                if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                    const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                                    a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                    a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                    a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                }
                            }
                        }
                        continue;
                    }
                    if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 2u) {
                        const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                        const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                        const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                        uint kx[8], vx[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                            vx[j] = *(device const uint*)((device const char*)kv_cache_v + (row0 + j) * D + d4);
                        }
                        auto unpk_k = [&](uint j) -> float4 {
                            const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                            const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                            return float4(as_type<char4>(kx[j])) * sk;
                        };
                        float w2_0[3];
                        {
                            float w4_0[3];
                            const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                            }
                            const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                            }
                        }
                        float w_m[3];
                        {
                            float w4_1[3];
                            const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                            }
                            const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[m][lane];
                                const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                                const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                                const float mx   = simd_max(s);
                                const float mn   = max(m_st[m], mx);
                                const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                                const float lsum = simd_sum(w);
                                l_st[m]  = fma(l_st[m], fac, lsum);
                                a_st[m] *= fac;
                                m_st[m]  = mn;
                                w_m[m]   = w;
                            }
                        }
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                            const float w0 = simd_shuffle(w_m[0], ushort(j));
                            const float w1 = simd_shuffle(w_m[1], ushort(j));
                            const float w2 = simd_shuffle(w_m[2], ushort(j));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = float4(as_type<char4>(vx[j])) * float(sv_h);
                                a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                        continue;
                    }
                    const uint2 cand_k_u2 = (zc == n_ch_256 - 1u) ? as_type<uint2>(cand_kv[0][lane]) : uint2(0u);
                    const uint2 cand_v_u2 = (zc == n_ch_256 - 1u) ? as_type<uint2>(cand_kv[1][lane]) : uint2(0u);
                    float s_m[3];
                    uint  bf_mask = 0u;
                    {
                        uint2 ku2[8];
                        half  sk_h[8];
                        uint  wht_mask = 0u;
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const uint kp = t0 + j;
                            ku2[j]  = uint2(0u);
                            sk_h[j] = half(0.0f);
                            if (kp >= s_lo && kp <= s_hi) {
                                if (kp >= p.pos0) {
                                    ku2[j] = cand_k_u2;
                                    bf_mask |= (1u << j);
                                } else if (key_is_in_hot_slab(kp, pos, p.flags, p.kv_dtype)) {
                                    const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                    ku2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4);
                                    bf_mask |= (1u << j);
                                } else {
                                    const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                    sk_h[j]  = kv_scales_k[row * k_nb + d4 / k_bsz];
                                    ku2[j].x = *(device const uint*)((device const char*)kv_cache_k + row * D + d4);
                                    if (uses_wht) wht_mask |= (1u << j);
                                }
                            }
                        }
                        const uint kp_l = t0 + lane;
                        const bool vis_l = (lane < 8u) && (kp_l >= s_lo) && (kp_l <= s_hi);
                        const uint dist = pos - kp_l;
                        const bool has_rel = vis_l && (dist < p.E_rel);
                        uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                        if (has_rel) {
                            device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                            pr0 = prow[0];
                            pr1 = prow[1];
                        }
                        const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qm  = float4(q_tg[m][lane]);
                            const float4 qwm = qw_tg[m][lane];
                            float pm[8];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const float4 kfj = unpack_k_quant1(ku2[j], sk_h[j], ((bf_mask >> j) & 1u) != 0u);
                                const bool uw = ((wht_mask >> j) & 1u) != 0u;
                                pm[j] = dot4_fma(uw ? qwm : qm, kfj);
                            }
                            const float s_raw = rs8_sum(pm, lane);
                            if (vis_l) {
                                float relb = 0.0f;
                                if (has_rel) {
                                    threadgroup const bfloat* rv = &r_tg[m][0];
                                    float acc = 0.0f;
                                    #pragma unroll
                                    for (uint jj = 0u; jj < 8u; ++jj) {
                                        acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                        acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                                    }
                                    relb = float(bfloat(acc));
                                }
                                s_m[m] = fma(s_raw, q_sc, relb * LOG2E);
                            } else {
                                s_m[m] = -INFINITY;
                            }
                        }
                    }
                    const float mx0 = simd_max(s_m[0]);
                    const float mx1 = simd_max(s_m[1]);
                    const float mx2 = simd_max(s_m[2]);
                    if (mx0 != -INFINITY || mx1 != -INFINITY || mx2 != -INFINITY) {
                        uint2 vu2[8];
                        half  sv_h[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const uint kp = t0 + j;
                            vu2[j]  = uint2(0u);
                            sv_h[j] = half(0.0f);
                            if (kp >= s_lo && kp <= s_hi) {
                                if (kp >= p.pos0) {
                                    vu2[j] = cand_v_u2;
                                } else if (((bf_mask >> j) & 1u) != 0u) {
                                    const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                    vu2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4);
                                } else {
                                    const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                    sv_h[j] = kv_scales_v[row * v_nb + (d4 >> 5u)];
                                    if (p.kv_dtype == 3u) {
                                        vu2[j].x = uint(*(device const ushort*)((device const uchar*)kv_cache_v + row * (D >> 1u) + lane * 2u));
                                    } else {
                                        vu2[j].x = *(device const uint*)((device const char*)kv_cache_v + row * D + d4);
                                    }
                                }
                            }
                        }
                        const float mx_arr[3] = {mx0, mx1, mx2};
                        float w_m[3] = {0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float mx = mx_arr[m];
                            if (mx != -INFINITY) {
                                const float s = s_m[m];
                                const float mn = max(m_st[m], mx);
                                const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                                const float lsum = simd_sum(w);
                                l_st[m] = fma(l_st[m], fac, lsum);
                                a_st[m] *= fac;
                                m_st[m] = mn;
                                w_m[m]  = w;
                            }
                        }
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const float w0 = simd_shuffle(w_m[0], ushort(j));
                            const float w1 = simd_shuffle(w_m[1], ushort(j));
                            const float w2 = simd_shuffle(w_m[2], ushort(j));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(vu2[j], sv_h[j], ((bf_mask >> j) & 1u) != 0u, p.kv_dtype);
                                if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_half) {
            for (uint m = 0u; m < 3u; ++m) {
                if (lane == 0u) {
                    part_m[sg][m] = m_st[m];
                    part_l[sg][m] = l_st[m];
                }
                if (hz == 0u && l_st[m] > 0.0f) part_a[lsg][m][lane] = a_st[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        m_tot = -INFINITY; l_tot = 0.0f; a_tot = float4(0.0f);
        if (sg < G) {
            for (uint s = 0u; s < 8u; ++s) {
                const float ls = part_l[s][sg];
                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[s][sg], ls, part_a[s][sg][lane]);
            }
        }

        float  m_h1 = -INFINITY, l_h1 = 0.0f;
        float4 a_h1 = float4(0.0f);
        if (has_z1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hz == 1u) {
                for (uint m = 0u; m < 3u; ++m) {
                    if (l_st[m] > 0.0f) part_a[lsg][m][lane] = a_st[m];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n_ch_256 == 1u) {
                if (sg < G) {
                    for (uint s = 0u; s < 8u; ++s) {
                        const float ls = part_l[8u + s][sg];
                        if (ls > 0.0f) ck_merge(m_h1, l_h1, a_h1, part_m[8u + s][sg], ls, part_a[s][sg][lane]);
                    }
                    if (l_h1 > 0.0f) ck_merge(m_tot, l_tot, a_tot, m_h1, l_h1, a_h1);
                }
            } else if (sg >= G && sg < 2u * G) {
                const uint m = sg - G;
                for (uint s = 0u; s < 8u; ++s) {
                    const float ls = part_l[8u + s][m];
                    if (ls > 0.0f) ck_merge(m_h1, l_h1, a_h1, part_m[8u + s][m], ls, part_a[s][m][lane]);
                }
            }
        }

        if (n_ch_256 > 1u) {
            if (sg < G) {
                if (lane == 0u) split_ml[ml_base + z0] = float2(m_tot, l_tot);
                split_acc[(ml_base + z0) * 32u + lane] = a_tot;
            } else if (has_z1 && sg < 2u * G) {
                const ulong ml_base1 = ulong(kvh * G + (sg - G)) * p.num_splits;
                if (lane == 0u) split_ml[ml_base1 + z1] = float2(m_h1, l_h1);
                split_acc[(ml_base1 + z1) * 32u + lane] = a_h1;
            }
        }
    }

    if (n_ch_256 > 1u) {
        if (!ck_last_tg(ctr + kvh, n_active_tgs, tid, &last_flag)) return;
        ck_combine_r1_par<16u>(split_ml, split_acc, 0u, kvh, n_ch_128, p.num_splits, p.H,
                               sg, lane, smem4, m_tot, l_tot, a_tot);
    }

    if (sg < G) {
        const float sink_s = bf2f(sink[hq]) * LOG2E;
        float4 o4 = float4(0.0f);
        if (l_tot > 0.0f) {
            const float mn = max(m_tot, sink_s);
            const float s_kv = precise::exp2(m_tot - mn);
            const float s_sn = precise::exp2(sink_s - mn);
            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
        }
        const float4 g4 = ld_bf4(gate + hq * D + d4);
        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
        st_bf4(out_gated + hq * D + d4, o4 * sig);
    }
}

// ============================================================================
// High-Occupancy Dual-Half L1-Shared Quantized / WHT-128 Verify Attention (`R = 2..8`, `512` thr, `<= 46` VGPRs, `<= 16 KB` = `32/32` warps/core!):
// - `R2_ONLY = true`  (`ink_attn_decode_mr2_quant`,  `R = 2`,   `14,964 B` SRAM): compile-time `r0=0`, separate `cand[2]` + `part_a2[16]`.
// - `R2_ONLY = false` (`ink_attn_decode_mr2g_quant`, `R = 3..8`, `16,196 B` SRAM): Grid `(Hk, ceil_div(R, 2), min(n_ch, z_cap))`,
//   `lsg==0` keeps `s=0` in regs so `part_a2[14]` (7 KB) and `cand_buf[8]` (4 KB) are 100% disjoint with ZERO `hc`/`pass` branching!
// ============================================================================
template <bool R2_ONLY>
inline void mr2_quant_core(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device half*         kv_scales_k,
    device half*         kv_scales_v,
    device ushort*       kv_hot_bf16,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup float4  (*qw_tg)[3][32],
    threadgroup bfloat4 (*q_tg)[3][32],
    threadgroup bfloat  (*r_tg)[3][16],
    threadgroup float*   part_m,
    threadgroup float*   part_l,
    threadgroup bfloat4 (*cand_k)[32],
    threadgroup bfloat4 (*cand_v)[32],
    threadgroup bfloat4 (*cand_k_self)[32],
    threadgroup bfloat4 (*cand_v_self)[32],
    threadgroup uint2   (*cand_kv_q)[32],
    threadgroup half    (*cand_ks)[8],
    threadgroup half    (*cand_vs)[4],
    threadgroup uint*    last_flag) {
    using namespace ad_util;
    constexpr uint CH128 = 128u, MR_SUB = 16u, D = 128u;
    const uint kvh = tg.x;
    if (R2_ONLY) {
        if (kvh >= p.Hk || p.R != 2u) return;
    } else {
        if (kvh >= p.Hk || (tg.y * 2u) >= p.R || p.R > 8u) return;
    }

    const uint G        = p.H / p.Hk; // 3
    const bool is_full  = (p.flags & 1u) != 0u;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    const uint pos_a    = R2_ONLY ? p.pos_lane[0] : p.pos_lane[tg.y * 2u];
    const uint pos_b    = R2_ONLY ? p.pos_lane[1] : ((tg.y * 2u + 1u < p.R) ? p.pos_lane[tg.y * 2u + 1u] : pos_a);
    const uint lo_a     = (is_full || pos_a + 1u <= p.window) ? 0u : (pos_a + 1u - p.window);
    const uint lo_b     = (is_full || pos_b + 1u <= p.window) ? 0u : (pos_b + 1u - p.window);
    const uint lo_rg    = min(lo_a, lo_b);
    const uint hi_rg    = max(pos_a, pos_b);
    const uint c_lo_128 = lo_rg / CH128;
    const uint n_ch_128 = hi_rg / CH128 - c_lo_128 + 1u;
    uint zc_beg = 0u, zc_end = 0u, n_active_tgs = 0u;
    if (!split_z_range(tg.z, ngrid.z, n_ch_128, zc_beg, zc_end, n_active_tgs)) return;

    const uint hz      = sg >> 3u;  // 0 -> row r0, 1 -> row r0 + 1
    const uint lsg     = sg & 7u;
    const uint d4      = lane * 4u;
    const uint kv_c    = p.Hk * D;
    const uint kvh_off = kvh * D + d4;
    const uint k_bsz   = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb    = D / k_bsz;
    const uint v_nb    = D >> 5u;
    threadgroup float4 (*part_a2)[32] = (threadgroup float4 (*)[32])smem4;

    {
        const uint r0_p      = R2_ONLY ? 0u : (tg.y * 2u);
        const uint nr_p      = R2_ONLY ? 2u : min(2u, p.R - r0_p);
        const uint n_rg_p    = R2_ONLY ? 1u : ((p.R + 1u) >> 1u);
        const uint max_ch_hi = min(hi_rg, (c_lo_128 + zc_end - 1u) * CH128 + CH128 - 1u);
        const uint min_ch_lo = max(lo_rg, (c_lo_128 + zc_beg) * CH128);
        const bool writer    = (R2_ONLY ? true : (tg.y == n_rg_p - 1u)) && (zc_end == n_ch_128);
        const bool has_cand  = (max_ch_hi >= p.pos0);
        uint cj_lo = 1u, cj_hi = 0u;
        if (R2_ONLY) {
            if (has_cand || writer) { cj_lo = 0u; cj_hi = 1u; }
        } else {
            if (has_cand) {
                cj_lo = (min_ch_lo > p.pos0) ? (min_ch_lo - p.pos0) : 0u;
                cj_hi = max_ch_hi - p.pos0;
            }
            if (writer) { cj_lo = 0u; cj_hi = p.R - 1u; }
        }
        float4 deferred_xk = float4(0.0f), deferred_xv = float4(0.0f);
        uint deferred_pj = 0u;
        bool do_ring_write = false;
        if (cj_lo + sg <= cj_hi) {
            const uint j  = R2_ONLY ? sg : (cj_lo + sg);
            const uint pj = p.pos0 + j;
            float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
            float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
            float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (is_full) {
                const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
                for (uint l = 0u; l < 4u; ++l) {
                    dt_k[l] = bf2f(k_taps[toff + l]);
                    dt_v[l] = bf2f(v_taps[toff + l]);
                }
            }
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                const int src_p = int(pj) - int(l);
                float4 xk = float4(0.0f), xv = float4(0.0f);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                        xk = ld_bf4(k_raw + ro);
                        xv = ld_bf4(v_raw + ro);
                    }
                }
                if (l == 0u) {
                    xk_cur = xk; xv_cur = xv;
                    k_sum += xk; v_sum += xv;
                }
                k_sum = fma(ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]), xk, k_sum);
                v_sum = fma(ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]), xv, v_sum);
            }
            const float4 kc = float4(bfloat4(k_sum * p.cscale));
            const float4 vc = float4(bfloat4(v_sum * p.cscale));
            const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
            const float4 k_fin = float4(bfloat4(kc * k_mul));
            const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
            const float4 v_fin = float4(bfloat4(vc * v_inv));
            if (R2_ONLY) {
                cand_k[j][lane] = bfloat4(k_fin);
                cand_v[j][lane] = bfloat4(v_fin);
                if ((p.flags & 64u) == 0u) {
                    half hs_k, hs_v;
                    const char4 kq = quant_pack_q8(uses_wht ? wht128_sg(k_fin, lane) : k_fin, k_bsz, hs_k);
                    const uint vq_u = (p.kv_dtype == 3u)
                        ? uint(quant_pack_v_q4(v_fin, hs_v))
                        : as_type<uint>(quant_pack_q8(v_fin, 32u, hs_v));
                    cand_kv_q[j][lane] = uint2(as_type<uint>(kq), vq_u);
                    const uint lpb = k_bsz >> 2u;
                    if ((lane & (lpb - 1u)) == 0u) cand_ks[j][d4 / k_bsz] = hs_k;
                    if ((lane & 7u) == 0u)         cand_vs[j][d4 >> 5u]    = hs_v;
                }
            } else {
                if ((p.flags & 64u) != 0u) {
                    cand_k[j][lane] = bfloat4(k_fin);
                    cand_v[j][lane] = bfloat4(v_fin);
                } else {
                    if (j >= r0_p && j < r0_p + nr_p) {
                        cand_k_self[j - r0_p][lane] = bfloat4(k_fin);
                        cand_v_self[j - r0_p][lane] = bfloat4(v_fin);
                    }
                    half hs_k, hs_v;
                    const char4 kq = quant_pack_q8(uses_wht ? wht128_sg(k_fin, lane) : k_fin, k_bsz, hs_k);
                    const uint vq_u = (p.kv_dtype == 3u)
                        ? uint(quant_pack_v_q4(v_fin, hs_v))
                        : as_type<uint>(quant_pack_q8(v_fin, 32u, hs_v));
                    cand_kv_q[j][lane] = uint2(as_type<uint>(kq), vq_u);
                    const uint lpb = k_bsz >> 2u;
                    if ((lane & (lpb - 1u)) == 0u) cand_ks[j][d4 / k_bsz] = hs_k;
                    if ((lane & 7u) == 0u)         cand_vs[j][d4 >> 5u]    = hs_v;
                }
            }
            if (writer) {
                const ulong row = kv_row_index(pj, kvh, p, page_table);
                if (uses_wht) {
                    quant_store_q8(wht128_sg(k_fin, lane), 16u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
                } else {
                    quant_store_q8(k_fin, 32u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
                }
                if (p.kv_dtype == 3u) {
                    quant_store_v_q4(v_fin, row, D, lane, (device uchar*)kv_cache_v, kv_scales_v);
                } else {
                    quant_store_q8(v_fin, 32u, row, D, lane, (device char*)kv_cache_v, kv_scales_v);
                }
                if ((p.flags & 64u) != 0u) {
                    const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                    st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4, k_fin);
                    st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4, v_fin);
                }
                deferred_xk = xk_cur;
                deferred_xv = xv_cur;
                deferred_pj = pj;
                do_ring_write = true;
            }
        }

        const uint r_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
        if (sg >= 10u) {
            const uint qi  = sg - 10u;
            const uint p_i = qi / 3u;
            const uint m   = qi - p_i * 3u;
            if (R2_ONLY || p_i < nr_p) {
                const uint r_cur   = R2_ONLY ? p_i : (r0_p + p_i);
                const uint pos_cur = (p_i == 0u) ? pos_a : pos_b;
                const uint h = kvh * G + m;
                const float4 qs4 = ld_bf4(q_raw + ulong(r_cur) * p.nq_stride + h * D + d4) *
                                   ld_bf4(q_l2_scale + h * D + d4);
                const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
                bfloat4 q_b = bfloat4(qs4 * q_mul);
                float r_el = 0.0f;
                if (lane < p.d_rel) {
                    r_el = bf2f(r_raw[ulong(r_cur) * r_stride + h * p.d_rel + lane]) *
                           bf2f(rel_l2_scale[h * p.d_rel + lane]);
                }
                const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
                bfloat r_bf = bfloat(r_el * r_mul);
                if (is_full && p.tau_floor > 0u) {
                    const float ratio = float(pos_cur + 1u) / float(p.tau_floor);
                    if (ratio > 1.0f) {
                        const float tau = 1.0f + p.tau_alpha * precise::log(ratio);
                        q_b  = bfloat4(float4(q_b) * tau);
                        r_bf = bfloat(float(r_bf) * tau);
                    }
                }
                q_tg[p_i][m][lane]  = q_b;
                qw_tg[p_i][m][lane] = uses_wht ? wht128_sg(float4(q_b), lane) : float4(q_b);
                if (lane < 16u) r_tg[p_i][m][lane] = r_bf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (do_ring_write) {
            const uint rp = (R2_ONLY ? (p.pos0 + sg) : deferred_pj) % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, deferred_xk);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, deferred_xv);
        }
    }

    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    const float q_sc       = p.scale * LOG2E;
    const uint pos_my = (hz == 0u) ? pos_a : pos_b;
    const uint lo_my  = R2_ONLY
        ? ((hz == 0u) ? lo_a : lo_b)
        : ((hz == 0u) ? lo_a : ((tg.y * 2u + 1u < p.R) ? lo_b : (pos_b + 1u)));
    const bool b2     = (lane & 4u) != 0u;
    const bool b1     = (lane & 2u) != 0u;
    const bool b0     = (lane & 1u) != 0u;
    const uint sk_hi  = (lane >> 2u) & 1u;
    const uint sk_l   = lane >> 3u;

    for (uint zc = zc_beg; zc < zc_end; ++zc) {
        if (zc > zc_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0    = (c_lo_128 + zc) * CH128;
        const uint ch_lo = max(lo_my, c0);
        const uint ch_hi = min(pos_my, c0 + CH128 - 1u);

        float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
        float  l_st[3] = {0.0f, 0.0f, 0.0f};
        float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

        const uint s_lo = max(ch_lo, c0 + lsg * MR_SUB);
        const uint s_hi = min(ch_hi, c0 + lsg * MR_SUB + MR_SUB - 1u);
        if (s_lo <= s_hi) {
            for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
                const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
                const bool fast_wht = uses_wht && (t0 >= 4u) && (t0 >= s_lo) && (t0 + 7u <= s_hi) &&
                                      (t0 + 7u < p.pos0) && (pos_my - (t0 + 7u) >= p.E_rel) &&
                                      !key_is_in_hot_slab(t0 + 7u, pos_my, p.flags, p.kv_dtype);
                if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 3u) {
                    const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                    const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                    const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                    uint kx[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                    }
                    device const uint* vp4 = (device const uint*)((device const uchar*)kv_cache_v + row0 * 64ul);
                    uint vp_raw[4];
                    #pragma unroll
                    for (uint pv = 0u; pv < 4u; ++pv) vp_raw[pv] = vp4[pv * 32u + lane];
                    auto unpk_k = [&](uint j) -> float4 {
                        const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                        const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                        return float4(as_type<char4>(kx[j])) * sk;
                    };
                    float w2_0[3];
                    {
                        float w4_0[3];
                        const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                        }
                        const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                        }
                    }
                    float w_m[3];
                    {
                        float w4_1[3];
                        const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                        }
                        const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                            const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                            const float mx   = simd_max(s);
                            const float mn   = max(m_st[m], mx);
                            const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                            const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                            const float lsum = simd_sum(w);
                            l_st[m]  = fma(l_st[m], fac, lsum);
                            a_st[m] *= fac;
                            m_st[m]  = mn;
                            w_m[m]   = w;
                        }
                    }
                    const uint v_shift = (lane & 1u) * 16u;
                    const ushort v_l0  = ushort(lane >> 1u);
                    const ushort v_l1  = ushort(16u + (lane >> 1u));
                    #pragma unroll
                    for (uint pv = 0u; pv < 4u; ++pv) {
                        const uint u0 = simd_shuffle(vp_raw[pv], v_l0) >> v_shift;
                        const uint u1 = simd_shuffle(vp_raw[pv], v_l1) >> v_shift;
                        const uint j0 = pv * 2u;
                        const uint j1 = j0 + 1u;
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                            const float w0 = simd_shuffle(w_m[0], ushort(j0));
                            const float w1 = simd_shuffle(w_m[1], ushort(j0));
                            const float w2 = simd_shuffle(w_m[2], ushort(j0));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                                a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                        {
                            const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                            const float w0 = simd_shuffle(w_m[0], ushort(j1));
                            const float w1 = simd_shuffle(w_m[1], ushort(j1));
                            const float w2 = simd_shuffle(w_m[2], ushort(j1));
                            if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                                a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                a_st[2] = fma(float4(w2), vfj, a_st[2]);
                            }
                        }
                    }
                    continue;
                }
                if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 2u) {
                    const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                    const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                    const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                    uint kx[8], vx[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                        vx[j] = *(device const uint*)((device const char*)kv_cache_v + (row0 + j) * D + d4);
                    }
                    auto unpk_k = [&](uint j) -> float4 {
                        const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                        const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                        return float4(as_type<char4>(kx[j])) * sk;
                    };
                    float w2_0[3];
                    {
                        float w4_0[3];
                        const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                        }
                        const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                        }
                    }
                    float w_m[3];
                    {
                        float w4_1[3];
                        const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                        }
                        const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                        #pragma unroll
                        for (uint m = 0u; m < 3u; ++m) {
                            const float4 qwm = qw_tg[hz][m][lane];
                            const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                            const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                            const float mx   = simd_max(s);
                            const float mn   = max(m_st[m], mx);
                            const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                            const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                            const float lsum = simd_sum(w);
                            l_st[m]  = fma(l_st[m], fac, lsum);
                            a_st[m] *= fac;
                            m_st[m]  = mn;
                            w_m[m]   = w;
                        }
                    }
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                        const float w0 = simd_shuffle(w_m[0], ushort(j));
                        const float w1 = simd_shuffle(w_m[1], ushort(j));
                        const float w2 = simd_shuffle(w_m[2], ushort(j));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            const float4 vfj = float4(as_type<char4>(vx[j])) * float(sv_h);
                            a_st[0] = fma(float4(w0), vfj, a_st[0]);
                            a_st[1] = fma(float4(w1), vfj, a_st[1]);
                            a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                    continue;
                }
                // Exact boundary / rel / hot-slab / non-contig fallback:
                float s_m[3];
                uint  bf_mask = 0u;
                {
                    uint2 ku2[8];
                    half  sk_h[8];
                    uint  wht_mask = 0u;
                    const uint r_self = R2_ONLY ? hz : (tg.y * 2u + hz);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint kp = t0 + j;
                        ku2[j]  = uint2(0u);
                        sk_h[j] = half(0.0f);
                        if (kp >= s_lo && kp <= s_hi) {
                            if (kp >= p.pos0) {
                                const uint jc = kp - p.pos0;
                                if (R2_ONLY) {
                                    if ((p.flags & 64u) != 0u || jc == hz) {
                                        ku2[j] = as_type<uint2>(cand_k[jc][lane]);
                                        bf_mask |= (1u << j);
                                    } else {
                                        ku2[j].x = cand_kv_q[jc][lane].x;
                                        sk_h[j]  = cand_ks[jc][d4 / k_bsz];
                                        if (uses_wht) wht_mask |= (1u << j);
                                    }
                                } else {
                                    if ((p.flags & 64u) != 0u) {
                                        ku2[j] = as_type<uint2>(cand_k[jc][lane]);
                                        bf_mask |= (1u << j);
                                    } else if (jc == r_self) {
                                        ku2[j] = as_type<uint2>(cand_k_self[hz][lane]);
                                        bf_mask |= (1u << j);
                                    } else {
                                        ku2[j].x = cand_kv_q[jc][lane].x;
                                        sk_h[j]  = cand_ks[jc][d4 / k_bsz];
                                        if (uses_wht) wht_mask |= (1u << j);
                                    }
                                }
                            } else if (key_is_in_hot_slab(kp, pos_my, p.flags, p.kv_dtype)) {
                                const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                ku2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4);
                                bf_mask |= (1u << j);
                            } else {
                                const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                sk_h[j]  = kv_scales_k[row * k_nb + d4 / k_bsz];
                                ku2[j].x = *(device const uint*)((device const char*)kv_cache_k + row * D + d4);
                                if (uses_wht) wht_mask |= (1u << j);
                            }
                        }
                    }
                    const uint kp_l = t0 + lane;
                    const bool vis_l = (lane < 8u) && (kp_l >= s_lo) && (kp_l <= s_hi);
                    const uint dist = pos_my - kp_l;
                    const bool has_rel = vis_l && (dist < p.E_rel);
                    uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                    if (has_rel) {
                        device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                        pr0 = prow[0];
                        pr1 = prow[1];
                    }
                    const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                    for (uint m = 0u; m < 3u; ++m) {
                        const float4 qm  = float4(q_tg[hz][m][lane]);
                        const float4 qwm = qw_tg[hz][m][lane];
                        float pm[8];
                        #pragma unroll
                        for (uint j = 0u; j < 8u; ++j) {
                            const float4 kfj = unpack_k_quant1(ku2[j], sk_h[j], ((bf_mask >> j) & 1u) != 0u);
                            const bool uw = ((wht_mask >> j) & 1u) != 0u;
                            pm[j] = dot4_fma(uw ? qwm : qm, kfj);
                        }
                        const float s_raw = rs8_sum(pm, lane);
                        if (vis_l) {
                            float relb = 0.0f;
                            if (has_rel) {
                                threadgroup const bfloat* rv = &r_tg[hz][m][0];
                                float acc = 0.0f;
                                #pragma unroll
                                for (uint jj = 0u; jj < 8u; ++jj) {
                                    acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                    acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                                }
                                relb = float(bfloat(acc));
                            }
                            s_m[m] = fma(s_raw, q_sc, relb * LOG2E);
                        } else {
                            s_m[m] = -INFINITY;
                        }
                    }
                }
                const float mx0 = simd_max(s_m[0]);
                const float mx1 = simd_max(s_m[1]);
                const float mx2 = simd_max(s_m[2]);
                if (mx0 != -INFINITY || mx1 != -INFINITY || mx2 != -INFINITY) {
                    uint2 vu2[8];
                    half  sv_h[8];
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint kp = t0 + j;
                        vu2[j]  = uint2(0u);
                        sv_h[j] = half(0.0f);
                        if (kp >= s_lo && kp <= s_hi) {
                            if (kp >= p.pos0) {
                                const uint jc = kp - p.pos0;
                                if (((bf_mask >> j) & 1u) != 0u) {
                                    vu2[j] = (R2_ONLY || (p.flags & 64u) != 0u)
                                        ? as_type<uint2>(cand_v[jc][lane])
                                        : as_type<uint2>(cand_v_self[hz][lane]);
                                } else {
                                    vu2[j].x = cand_kv_q[jc][lane].y;
                                    sv_h[j]  = cand_vs[jc][d4 >> 5u];
                                }
                            } else if (((bf_mask >> j) & 1u) != 0u) {
                                const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                vu2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4);
                            } else {
                                const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                sv_h[j] = kv_scales_v[row * v_nb + (d4 >> 5u)];
                                if (p.kv_dtype == 3u) {
                                    vu2[j].x = uint(*(device const ushort*)((device const uchar*)kv_cache_v + row * (D >> 1u) + lane * 2u));
                                } else {
                                    vu2[j].x = *(device const uint*)((device const char*)kv_cache_v + row * D + d4);
                                }
                            }
                        }
                    }
                    const float mx_arr[3] = {mx0, mx1, mx2};
                    float w_m[3] = {0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (uint m = 0u; m < 3u; ++m) {
                        const float mx = mx_arr[m];
                        if (mx != -INFINITY) {
                            const float s = s_m[m];
                            const float mn = max(m_st[m], mx);
                            const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                            const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                            const float lsum = simd_sum(w);
                            l_st[m] = fma(l_st[m], fac, lsum);
                            a_st[m] *= fac;
                            m_st[m] = mn;
                            w_m[m]  = w;
                        }
                    }
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float w0 = simd_shuffle(w_m[0], ushort(j));
                        const float w1 = simd_shuffle(w_m[1], ushort(j));
                        const float w2 = simd_shuffle(w_m[2], ushort(j));
                        if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                            const float4 vfj = unpack_v_quant1(vu2[j], sv_h[j], ((bf_mask >> j) & 1u) != 0u, p.kv_dtype);
                            if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                            if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                            if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                        }
                    }
                }
            }
        }

        if (R2_ONLY) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint m = 0u; m < 3u; ++m) {
                    part_m[sg * 3u + m] = m_st[m];
                    part_l[sg * 3u + m] = l_st[m];
                }
            }
            for (uint m = 0u; m < 3u; ++m) {
                if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (l_st[m] > 0.0f) part_a2[sg][lane] = a_st[m];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg < 2u) {
                    const uint r_out = sg;
                    const uint hq    = kvh * G + m;
                    float m_tot = -INFINITY, l_tot = 0.0f;
                    float4 a_tot = float4(0.0f);
                    for (uint s = 0u; s < 8u; ++s) {
                        const float ls = part_l[(r_out * 8u + s) * 3u + m];
                        if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[(r_out * 8u + s) * 3u + m], ls, part_a2[r_out * 8u + s][lane]);
                    }
                    if (n_ch_128 == 1u) {
                        const float sink_s = bf2f(sink[ulong(r_out) * sink_stride + hq]) * LOG2E;
                        float4 o4 = float4(0.0f);
                        if (l_tot > 0.0f) {
                            const float mn = max(m_tot, sink_s);
                            const float s_kv = precise::exp2(m_tot - mn);
                            const float s_sn = precise::exp2(sink_s - mn);
                            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                        }
                        const float4 g4 = ld_bf4(gate + ulong(r_out) * p.nq_stride + hq * D + d4);
                        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                        st_bf4(out_gated + (ulong(r_out) * p.H + hq) * D + d4, o4 * sig);
                    } else {
                        const ulong ml_base = (ulong(r_out) * p.H + hq) * p.num_splits;
                        if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                        split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                    }
                }
            }
        } else {
            // Branchless parallel 2-half warp reduction using disjoint `part_a2[14][32]` (`lsg==0` keeps `s=0` in regs!):
            const uint r_out = tg.y * 2u + hz;
            for (uint m = 0u; m < 3u; ++m) {
                if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lsg > 0u) {
                    const uint slot = hz * 7u + (lsg - 1u);
                    if (lane == 0u) {
                        part_m[slot] = m_st[m];
                        part_l[slot] = l_st[m];
                    }
                    if (l_st[m] > 0.0f) part_a2[slot][lane] = a_st[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lsg == 0u && r_out < p.R) {
                    const uint hq   = kvh * G + m;
                    const uint base = hz * 7u;
                    float  m_tot = m_st[m];
                    float  l_tot = l_st[m];
                    float4 a_tot = a_st[m];
                    for (uint s = 0u; s < 7u; ++s) {
                        const float ls = part_l[base + s];
                        if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[base + s], ls, part_a2[base + s][lane]);
                    }
                    if (n_ch_128 == 1u) {
                        const float sink_s = bf2f(sink[ulong(r_out) * sink_stride + hq]) * LOG2E;
                        float4 o4 = float4(0.0f);
                        if (l_tot > 0.0f) {
                            const float mn = max(m_tot, sink_s);
                            const float s_kv = precise::exp2(m_tot - mn);
                            const float s_sn = precise::exp2(sink_s - mn);
                            o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                        }
                        const float4 g4 = ld_bf4(gate + ulong(r_out) * p.nq_stride + hq * D + d4);
                        const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                        st_bf4(out_gated + (ulong(r_out) * p.H + hq) * D + d4, o4 * sig);
                    } else {
                        const ulong ml_base = (ulong(r_out) * p.H + hq) * p.num_splits;
                        if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                        split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                    }
                }
            }
        }
    }
    if (n_ch_128 == 1u) return;

    if (!ck_last_tg(ctr + (R2_ONLY ? kvh : (tg.y * p.Hk + kvh)), n_active_tgs, tid_tg, last_flag)) return;

    const uint r0_ep = R2_ONLY ? 0u : (tg.y * 2u);
    const uint nq_ep = R2_ONLY ? 6u : (min(2u, p.R - r0_ep) * G);
    ck_combine_mr_epilogue<16u>(split_ml, split_acc, sink, gate, out_gated, p,
                                r0_ep, kvh, nq_ep, c_lo_128, n_ch_128, sink_stride, sg, lane,
                                smem4, part_m, part_l);
}

kernel void ink_attn_decode_mr2_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 8,192 smem4 + 3,072 qw_tg + 1,536 q_tg + 192 r_tg + 384 part_m/l + 1,584 cand + 4 = 14,964 B <= 16 KB
    threadgroup float4  smem4[16 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat4 q_tg[2][3][32];
    threadgroup bfloat  r_tg[2][3][16];
    threadgroup float   part_m[16 * 3];
    threadgroup float   part_l[16 * 3];
    threadgroup bfloat4 cand_k[2][32];
    threadgroup bfloat4 cand_v[2][32];
    threadgroup uint2   cand_kv_q[2][32];
    threadgroup half    cand_ks[2][8];
    threadgroup half    cand_vs[2][4];
    threadgroup uint    last_flag;
    mr2_quant_core<true>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps, q_l2_scale, rel_l2_scale,
        rel_proj_t, k_sconv_w, v_sconv_w, conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
        kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated, split_ml, split_acc,
        ctr, p, tg, ngrid, tid_tg, sg, lane,
        smem4, qw_tg, q_tg, r_tg, part_m, part_l,
        cand_k, cand_v, cand_k, cand_v, cand_kv_q, cand_ks, cand_vs, &last_flag);
}

kernel void ink_attn_decode_mr2g_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 11,264 smem4 (14x32 part_a2 + 8x32 disjoint cand_buf) + 3,072 qw_tg + 1,536 q_tg + 192 r_tg + 128 part_m/l + 4 = 16,196 B <= 16 KB
    threadgroup float4  smem4[22 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat4 q_tg[2][3][32];
    threadgroup bfloat  r_tg[2][3][16];
    threadgroup float   part_m[16];
    threadgroup float   part_l[16];
    threadgroup uint    last_flag;
    threadgroup uchar*  cand_base          = (threadgroup uchar*)(smem4 + 14u * 32u);
    threadgroup bfloat4 (*cand_k)[32]      = (threadgroup bfloat4 (*)[32])cand_base;
    threadgroup bfloat4 (*cand_v)[32]      = (threadgroup bfloat4 (*)[32])(cand_base + 8u * 32u * 8u);
    threadgroup bfloat4 (*cand_k_self)[32] = (threadgroup bfloat4 (*)[32])cand_base;
    threadgroup bfloat4 (*cand_v_self)[32] = (threadgroup bfloat4 (*)[32])(cand_base + 2u * 32u * 8u);
    threadgroup uint2   (*cand_kv_q)[32]   = (threadgroup uint2   (*)[32])(cand_base + 4u * 32u * 8u);
    threadgroup half    (*cand_ks)[8]      = (threadgroup half    (*)[8]) (cand_base + 12u * 32u * 8u);
    threadgroup half    (*cand_vs)[4]      = (threadgroup half    (*)[4]) (cand_base + 12u * 32u * 8u + 8u * 8u * 2u);
    mr2_quant_core<false>(
        q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps, q_l2_scale, rel_l2_scale,
        rel_proj_t, k_sconv_w, v_sconv_w, conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
        kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated, split_ml, split_acc,
        ctr, p, tg, ngrid, tid_tg, sg, lane,
        smem4, qw_tg, q_tg, r_tg, part_m, part_l,
        cand_k, cand_v, cand_k_self, cand_v_self, cand_kv_q, cand_ks, cand_vs, &last_flag);
}

// ============================================================================
// Multi-Row KV-Sharing Quantized / WHT-128 Verify Attention (`R = 2..16`, 0-bit identical to `R = 1`!):
// - `MR_NSG = 8`  (`ink_attn_decode_mr4_quant`): `256` thr (`8` warps), `4` rows = `12` queries/TG (`26.5 KB <= 32 KB`).
// - `MR_NSG = 16` (`ink_attn_decode_mr8_quant`): `512` thr (`16` warps), `8` rows = `24` queries/TG (`28.9 KB <= 32 KB`),
//   reading 32K/64K WHT-128 KV cache ONCE (`0.91 GB`) instead of 8 TIMES (`7.25 GB`!) on DFlash2 `R = 8` verify!
// ============================================================================
template <uint MR_NSG, bool TREE = false>
inline void mr_quant_body(
    device const ushort* q_raw,
    device const ushort* r_raw,
    device const ushort* gate,
    device const ushort* sink,
    device const ushort* k_raw,
    device const ushort* v_raw,
    device const ushort* k_taps,
    device const ushort* v_taps,
    device const ushort* q_l2_scale,
    device const ushort* rel_l2_scale,
    device const ushort* rel_proj_t,
    device const ushort* k_sconv_w,
    device const ushort* v_sconv_w,
    device ushort*       conv_ring_k,
    device ushort*       conv_ring_v,
    device ushort*       kv_cache_k,
    device ushort*       kv_cache_v,
    device half*         kv_scales_k,
    device half*         kv_scales_v,
    device ushort*       kv_hot_bf16,
    device const int*    page_table,
    device ushort*       out_gated,
    coherent(device) device float2* split_ml,
    coherent(device) device float4* split_acc,
    device atomic_uint*  ctr,
    constant ad_util::AttnDecodeParams& p,
    uint3 tg,
    uint3 ngrid,
    uint  tid_tg,
    uint  sg,
    uint  lane,
    threadgroup float4*  smem4,
    threadgroup float4  (*qw_tg)[3][32],
    threadgroup bfloat  (*r_hz)[3][16],
    threadgroup float   (*part_m)[3],
    threadgroup float   (*part_l)[3],
    threadgroup half    (*cand_ks)[8],
    threadgroup half    (*cand_vs)[4],
    threadgroup uint*   last_flag_p) {
    using namespace ad_util;
    constexpr uint ROWS_PER_TG = (MR_NSG / 8u) * 4u; // 4 for NSG=8, 8 for NSG=16
    constexpr uint HZ = MR_NSG / 8u;                 // 1 for NSG=8, 2 for NSG=16
    constexpr uint MR_SUB = 16u, MR_CHUNK = 128u, D = 128u;
    const uint kvh = tg.x;
    const uint rg  = tg.y;
    const uint r0  = rg * ROWS_PER_TG;
    if (kvh >= p.Hk || r0 >= p.R || p.R > 16u) return;

    const uint nr   = min(ROWS_PER_TG, p.R - r0);
    const uint r1   = r0 + nr - 1u;
    const uint n_rg = (p.R + ROWS_PER_TG - 1u) / ROWS_PER_TG;
    const uint G    = p.H / p.Hk; // 3
    const uint nq   = nr * G;

    const bool is_full  = (p.flags & 1u) != 0u;
    const bool has_tree = TREE;
    const bool uses_wht = kv_uses_wht(p.kv_dtype);
    uint min_rg = p.pos_lane[r0], hi_rg = p.pos_lane[r1];
    if (TREE) rg_pos_bounds(r0, nr, p, min_rg, hi_rg);
    const uint lo_rg = (is_full || min_rg + 1u <= p.window) ? 0u : (min_rg + 1u - p.window);
    const uint c_lo  = lo_rg / MR_CHUNK;
    const uint n_ch  = hi_rg / MR_CHUNK - c_lo + 1u;
    uint zc_beg = 0u, zc_end = 0u, n_active_tgs = 0u;
    if (!split_z_range(tg.z, ngrid.z, n_ch, zc_beg, zc_end, n_active_tgs)) return;

    const uint max_ch_hi = min(hi_rg, (c_lo + zc_end - 1u) * MR_CHUNK + MR_CHUNK - 1u);
    const uint min_ch_lo = max(lo_rg, (c_lo + zc_beg) * MR_CHUNK);
    const bool writer   = (rg == n_rg - 1u) && (zc_end == n_ch);
    const bool has_cand = (max_ch_hi >= p.pos0);
    const uint d4       = lane * 4u;
    const uint kv_c     = p.Hk * D;
    const uint kvh_off  = kvh * D + d4;
    const uint k_bsz    = (p.kv_dtype == 1u) ? 32u : 16u;
    const uint k_nb     = D / k_bsz;
    const uint v_nb     = D >> 5u;

    // Total TG SRAM (`MR_NSG=16`): 8,192 B `smem4` + 3,072 B `qw_tg` + 192 B `r_hz` + 384 B `part_m/l` + 384 B `cand_ks/vs` + 4 B = 12,228 B <= 16 KB -> 32/32 warps!
    threadgroup bfloat4 (*cand_k)[32]      = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v)[32]      = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + 16u * 32u * 8u);
    threadgroup bfloat4 (*cand_k_self)[32] = (threadgroup bfloat4 (*)[32])smem4;
    threadgroup bfloat4 (*cand_v_self)[32] = (threadgroup bfloat4 (*)[32])((threadgroup uchar*)smem4 + 8u * 32u * 8u);
    threadgroup uint2   (*cand_kv_q)[32]   = (threadgroup uint2   (*)[32])((threadgroup uchar*)smem4 + 16u * 32u * 8u);
    threadgroup float4  (*part_a2)[32]     = (threadgroup float4  (*)[32])smem4;
    // When `has_cand` (only the final TG), `smem4` holds `cand_k/v` (8 KB), so 4-warp `part_a4` (2 KB) aliases dead `qw_tg` (3 KB) during sub-chunk reduce!
    threadgroup float4  (*part_a4)[32]     = (threadgroup float4  (*)[32])(&qw_tg[0][0][0]);

    uint cj_lo = 1u, cj_hi = 0u;
    if (has_cand) {
        if (has_tree) {
            cj_lo = 0u;
            cj_hi = p.R - 1u;
        } else {
            cj_lo = (min_ch_lo > p.pos0) ? (min_ch_lo - p.pos0) : 0u;
            cj_hi = max_ch_hi - p.pos0;
        }
    }
    if (writer) {
        cj_lo = 0u;
        cj_hi = p.R - 1u;
    }
    for (uint j = cj_lo + sg; j <= cj_hi; j += MR_NSG) {
        const uint pj = p.pos0 + j;
        float4 xk_cur = float4(0.0f), xv_cur = float4(0.0f);
        float4 k_sum = float4(0.0f), v_sum = float4(0.0f);
        float dt_k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dt_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (is_full) {
            const ulong toff = (ulong(j) * p.Hk + kvh) * 4u;
            for (uint l = 0u; l < 4u; ++l) {
                dt_k[l] = bf2f(k_taps[toff + l]);
                dt_v[l] = bf2f(v_taps[toff + l]);
            }
        }
        int tcur = int(j);
        for (uint l = 0u; l < 4u; ++l) {
            float4 xk = float4(0.0f), xv = float4(0.0f);
            if (has_tree) {
                if (tcur >= 0) {
                    const ulong ro = ulong(uint(tcur)) * p.pkv_stride + kvh_off;
                    xk = ld_bf4(k_raw + ro);
                    xv = ld_bf4(v_raw + ro);
                } else {
                    const int qp = int(p.pos0) + tcur;
                    if (qp >= 0) {
                        const uint rp = uint(qp) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    }
                }
                tcur = tree_step_prev(p.tree_parent, tcur);
            } else {
                const int src_p = int(pj) - int(l);
                if (src_p >= 0) {
                    if (uint(src_p) < p.pos0) {
                        const uint rp = uint(src_p) % p.conv_rr;
                        xk = ld_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off);
                        xv = ld_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off);
                    } else {
                        const ulong ro = ulong(uint(src_p) - p.pos0) * p.pkv_stride + kvh_off;
                        xk = ld_bf4(k_raw + ro);
                        xv = ld_bf4(v_raw + ro);
                    }
                }
            }
            if (l == 0u) {
                xk_cur = xk; xv_cur = xv;
                k_sum += xk; v_sum += xv;
            }
            k_sum = fma(ld_bf4(k_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_k[l]), xk, k_sum);
            v_sum = fma(ld_bf4(v_sconv_w + ulong(l) * kv_c + kvh_off) + float4(dt_v[l]), xv, v_sum);
        }
        const float4 kc = float4(bfloat4(k_sum * p.cscale));
        const float4 vc = float4(bfloat4(v_sum * p.cscale));
        const float k_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(kc, kc))) + p.src_eps), 1.0f);
        const float4 k_fin = float4(bfloat4(kc * k_mul));
        const float v_inv = precise::rsqrt(simd_sum(dot(vc, vc)) * (1.0f / float(D)) + p.eps);
        const float4 v_fin = float4(bfloat4(vc * v_inv));
        if ((p.flags & 64u) != 0u) {
            cand_k[j][lane] = bfloat4(k_fin);
            cand_v[j][lane] = bfloat4(v_fin);
        } else {
            if (j >= r0 && j < r0 + nr) {
                cand_k_self[j - r0][lane] = bfloat4(k_fin);
                cand_v_self[j - r0][lane] = bfloat4(v_fin);
            }
            half hs_k, hs_v;
            const char4 kq = quant_pack_q8(uses_wht ? wht128_sg(k_fin, lane) : k_fin, k_bsz, hs_k);
            const uint vq_u = (p.kv_dtype == 3u)
                ? uint(quant_pack_v_q4(v_fin, hs_v))
                : as_type<uint>(quant_pack_q8(v_fin, 32u, hs_v));
            cand_kv_q[j][lane] = uint2(as_type<uint>(kq), vq_u);
            const uint lpb = k_bsz >> 2u;
            if ((lane & (lpb - 1u)) == 0u) cand_ks[j][d4 / k_bsz] = hs_k;
            if ((lane & 7u) == 0u)         cand_vs[j][d4 >> 5u]    = hs_v;
        }
        if (writer) {
            const ulong row = kv_row_index(pj, kvh, p, page_table);
            if (uses_wht) {
                quant_store_q8(wht128_sg(k_fin, lane), 16u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
            } else {
                quant_store_q8(k_fin, 32u, row, D, lane, (device char*)kv_cache_k, kv_scales_k);
            }
            if (p.kv_dtype == 3u) {
                quant_store_v_q4(v_fin, row, D, lane, (device uchar*)kv_cache_v, kv_scales_v);
            } else {
                quant_store_q8(v_fin, 32u, row, D, lane, (device char*)kv_cache_v, kv_scales_v);
            }
            if ((p.flags & 64u) != 0u) {
                const uint slot = (pj < 4u) ? pj : (4u + (pj & 63u));
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4, k_fin);
                st_bf4(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4, v_fin);
            }
            const uint rp = pj % p.conv_rr;
            st_bf4(conv_ring_k + ulong(rp) * kv_c + kvh_off, xk_cur);
            st_bf4(conv_ring_v + ulong(rp) * kv_c + kvh_off, xv_cur);
        }
    }
    if (has_cand) threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hz          = (MR_NSG == 16u) ? (sg >> 3u) : 0u;
    const uint lsg         = sg & 7u;
    const uint n_steps     = (nr + HZ - 1u) / HZ;
    const uint r_stride    = ((p.flags & 128u) != 0u) ? p.nq_stride : (p.H * p.d_rel);
    const uint sink_stride = ((p.flags & 128u) != 0u) ? p.nq_stride : p.H;
    const float q_sc       = p.scale * LOG2E;

    // Chunk-Outer (`zc`) / Row-Pair-Inner (`step`) L1-Shared Architecture (`<= 46` VGPRs, `12,228 B <= 16 KB` SRAM = `32/32` warps/core!):
    // Each 128-key chunk (`27.6 KB`) is read from DRAM ONCE on `step = 0` and stays hot in L1 cache across all `step = 1..3` (`R = 8`)!
    // Each half (`hz = 0, 1`) owns 1 row (`3` Q heads = half the accumulator registers -> 2x occupancy + 0-bit identical to `R = 1`!).
    const bool b2    = (lane & 4u) != 0u;
    const bool b1    = (lane & 2u) != 0u;
    const bool b0    = (lane & 1u) != 0u;
    const uint sk_hi = (lane >> 2u) & 1u;
    const uint sk_l  = lane >> 3u;
    for (uint zc = zc_beg; zc < zc_end; ++zc) {
        const uint c0    = (c_lo + zc) * MR_CHUNK;
        const uint ch_lo = max(lo_rg, c0);
        const uint ch_hi = min(hi_rg, c0 + MR_CHUNK - 1u);

        for (uint step = 0u; step < n_steps; ++step) {
            if (zc > zc_beg || step > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rr     = step * HZ + hz;
            const uint r_my   = r0 + rr;
            const bool has_my = (rr < nr);

            uint pos_my = 0u, lo_my = 0u;
            uint  anc_dm = 0u;
            ulong anc_mp = 0ul;
            if (has_my) {
                pos_my = p.pos_lane[r_my];
                lo_my  = (is_full || pos_my + 1u <= p.window) ? 0u : (pos_my + 1u - p.window);
                if (has_tree) build_anc_depth_map(r_my, p, anc_dm, anc_mp);
                if (lsg < 3u) {
                    const uint m = lsg;
                    const uint h = kvh * G + m;
                    float tau = 1.0f;
                    bool use_tau = false;
                    if (is_full && p.tau_floor > 0u) {
                        const float ratio = float(pos_my + 1u) / float(p.tau_floor);
                        if (ratio > 1.0f) {
                            tau = 1.0f + p.tau_alpha * precise::log(ratio);
                            use_tau = true;
                        }
                    }
                    const float4 qs4 = ld_bf4(q_raw + ulong(r_my) * p.nq_stride + h * D + d4) *
                                       ld_bf4(q_l2_scale + h * D + d4);
                    const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
                    bfloat4 q_b = bfloat4(qs4 * q_mul);
                    float r_el = 0.0f;
                    if (lane < p.d_rel) {
                        r_el = bf2f(r_raw[ulong(r_my) * r_stride + h * p.d_rel + lane]) *
                               bf2f(rel_l2_scale[h * p.d_rel + lane]);
                    }
                    const float r_mul = min(p.rel_clip / (precise::sqrt(simd_sum(r_el * r_el)) + p.src_eps), 1.0f);
                    bfloat r_bf = bfloat(r_el * r_mul);
                    if (use_tau) {
                        q_b  = bfloat4(float4(q_b) * tau);
                        r_bf = bfloat(float(r_bf) * tau);
                    }
                    const float4 qf = float4(q_b);
                    qw_tg[hz][m][lane] = uses_wht ? wht128_sg(qf, lane) : qf;
                    if (lane < 16u) r_hz[hz][m][lane] = r_bf;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float  m_st[3] = {-INFINITY, -INFINITY, -INFINITY};
            float  l_st[3] = {0.0f, 0.0f, 0.0f};
            float4 a_st[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};

            if (has_my) {
                const uint s_lo = max(max(ch_lo, lo_my), c0 + lsg * MR_SUB);
                const uint s_hi = min(min(ch_hi, pos_my), c0 + lsg * MR_SUB + MR_SUB - 1u);
                if (s_lo <= s_hi) {
                    for (uint t0 = s_lo & ~(CK_TILE - 1u); t0 <= s_hi; t0 += CK_TILE) {
                        const ulong pg_row0 = (is_full && t0 < p.pos0) ? fast_pg_row0(t0, kvh, p, page_table) : 0ul;
                        const bool page_contig = is_full && ((p.page_tokens == 256u) || ((t0 % p.page_tokens) + 8u <= p.page_tokens));
                        const bool ring_contig = (!is_full) && (((t0 % p.ring_cap) + 8u) <= p.ring_cap);
                        const bool fast_wht = uses_wht && (t0 >= s_lo) && (t0 + 7u <= s_hi) &&
                                              (t0 + 7u < p.pos0) && (pos_my - (t0 + 7u) >= p.E_rel) &&
                                              !key_is_in_hot_slab(t0, pos_my, p.flags, p.kv_dtype) &&
                                              !key_is_in_hot_slab(t0 + 7u, pos_my, p.flags, p.kv_dtype);
                        if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 3u) {
                            const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                            const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                            const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                            uint kx[8];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                            }
                            device const uint* vp4 = (device const uint*)((device const uchar*)kv_cache_v + row0 * 64ul);
                            uint vp_raw[4];
                            #pragma unroll
                            for (uint pv = 0u; pv < 4u; ++pv) vp_raw[pv] = vp4[pv * 32u + lane];
                            auto unpk_k = [&](uint j) -> float4 {
                                const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                                const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                                return float4(as_type<char4>(kx[j])) * sk;
                            };
                            float w2_0[3];
                            {
                                float w4_0[3];
                                const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                                }
                                const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                                }
                            }
                            float w_m[3];
                            {
                                float w4_1[3];
                                const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                                }
                                const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                                    const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                                    const float mx   = simd_max(s);
                                    const float mn   = max(m_st[m], mx);
                                    const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                    const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                                    const float lsum = simd_sum(w);
                                    l_st[m]  = fma(l_st[m], fac, lsum);
                                    a_st[m] *= fac;
                                    m_st[m]  = mn;
                                    w_m[m]   = w;
                                }
                            }
                            const uint v_shift = (lane & 1u) * 16u;
                            const ushort v_l0  = ushort(lane >> 1u);
                            const ushort v_l1  = ushort(16u + (lane >> 1u));
                            #pragma unroll
                            for (uint pv = 0u; pv < 4u; ++pv) {
                                const uint u0 = simd_shuffle(vp_raw[pv], v_l0) >> v_shift;
                                const uint u1 = simd_shuffle(vp_raw[pv], v_l1) >> v_shift;
                                const uint j0 = pv * 2u;
                                const uint j1 = j0 + 1u;
                                {
                                    const half sv_h = simd_shuffle(sv_my, ushort(j0 * 4u + sk_l));
                                    const float w0 = simd_shuffle(w_m[0], ushort(j0));
                                    const float w1 = simd_shuffle(w_m[1], ushort(j0));
                                    const float w2 = simd_shuffle(w_m[2], ushort(j0));
                                    if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                        const float4 vfj = unpack_v_quant1(uint2(u0, 0u), sv_h, false, 3u);
                                        a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                        a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                        a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                    }
                                }
                                {
                                    const half sv_h = simd_shuffle(sv_my, ushort(j1 * 4u + sk_l));
                                    const float w0 = simd_shuffle(w_m[0], ushort(j1));
                                    const float w1 = simd_shuffle(w_m[1], ushort(j1));
                                    const float w2 = simd_shuffle(w_m[2], ushort(j1));
                                    if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                        const float4 vfj = unpack_v_quant1(uint2(u1, 0u), sv_h, false, 3u);
                                        a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                        a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                        a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                    }
                                }
                            }
                            continue;
                        }
                        if (fast_wht && (page_contig || ring_contig) && p.kv_dtype == 2u) {
                            const ulong row0 = is_full ? pg_row0 : (ulong(kvh) * p.ring_cap + (t0 % p.ring_cap));
                            const uint sk_bits = as_type<uint>(*((device const half2*)(kv_scales_k + row0 * 8ul) + lane));
                            const half sv_my   = kv_scales_v[row0 * 4ul + lane];
                            uint kx[8], vx[8];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                kx[j] = *(device const uint*)((device const char*)kv_cache_k + (row0 + j) * D + d4);
                                vx[j] = *(device const uint*)((device const char*)kv_cache_v + (row0 + j) * D + d4);
                            }
                            auto unpk_k = [&](uint j) -> float4 {
                                const uint sb  = simd_shuffle(sk_bits, ushort(j * 4u + sk_l));
                                const float sk = float(as_type<half>(ushort(sk_hi ? (sb >> 16u) : (sb & 0xFFFFu))));
                                return float4(as_type<char4>(kx[j])) * sk;
                            };
                            float w2_0[3];
                            {
                                float w4_0[3];
                                const float4 kf0 = unpk_k(0u), kf4 = unpk_k(4u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w4_0[m] = rs8_pair4(dot4_fma(qwm, kf0), dot4_fma(qwm, kf4), b2);
                                }
                                const float4 kf2 = unpk_k(2u), kf6 = unpk_k(6u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w2_0[m] = rs8_pair2(w4_0[m], rs8_pair4(dot4_fma(qwm, kf2), dot4_fma(qwm, kf6), b2), b1);
                                }
                            }
                            float w_m[3];
                            {
                                float w4_1[3];
                                const float4 kf1 = unpk_k(1u), kf5 = unpk_k(5u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    w4_1[m] = rs8_pair4(dot4_fma(qwm, kf1), dot4_fma(qwm, kf5), b2);
                                }
                                const float4 kf3 = unpk_k(3u), kf7 = unpk_k(7u);
                                #pragma unroll
                                for (uint m = 0u; m < 3u; ++m) {
                                    const float4 qwm = qw_tg[hz][m][lane];
                                    const float sr   = rs8_finish(w2_0[m], rs8_pair2(w4_1[m], rs8_pair4(dot4_fma(qwm, kf3), dot4_fma(qwm, kf7), b2), b1), b0);
                                    const float s    = (lane < 8u) ? fma(sr, q_sc, 0.0f) : -INFINITY;
                                    const float mx   = simd_max(s);
                                    const float mn   = max(m_st[m], mx);
                                    const float fac  = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                    const float w    = (lane < 8u) ? precise::exp2(s - mn) : 0.0f;
                                    const float lsum = simd_sum(w);
                                    l_st[m]  = fma(l_st[m], fac, lsum);
                                    a_st[m] *= fac;
                                    m_st[m]  = mn;
                                    w_m[m]   = w;
                                }
                            }
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const half sv_h = simd_shuffle(sv_my, ushort(j * 4u + sk_l));
                                const float w0 = simd_shuffle(w_m[0], ushort(j));
                                const float w1 = simd_shuffle(w_m[1], ushort(j));
                                const float w2 = simd_shuffle(w_m[2], ushort(j));
                                if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                    const float4 vfj = float4(as_type<char4>(vx[j])) * float(sv_h);
                                    a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                    a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                    a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                }
                            }
                            continue;
                        }

                        // Exact boundary/rel/hot-slab/tree/non-contig fallback:
                        float s_m[3];
                        uint  bf_mask = 0u;
                        {
                            uint2 ku2[8];
                            half  sk_h[8];
                            uint  wht_mask = 0u;
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const uint kp = t0 + j;
                                ku2[j]  = uint2(0u);
                                sk_h[j] = half(0.0f);
                                if (kp >= s_lo && kp <= s_hi) {
                                    if (kp >= p.pos0) {
                                        const uint d = kp - p.pos0;
                                        const bool cand_ok = (!has_tree) || ((d < 16u) && (((anc_dm >> d) & 1u) != 0u));
                                        if (cand_ok) {
                                            const uint jc = has_tree ? uint((anc_mp >> (d * 4u)) & 0xFu) : d;
                                            if ((p.flags & 64u) != 0u) {
                                                ku2[j] = as_type<uint2>(cand_k[jc][lane]);
                                                bf_mask |= (1u << j);
                                            } else if (jc == r_my) {
                                                ku2[j] = as_type<uint2>(cand_k_self[r_my - r0][lane]);
                                                bf_mask |= (1u << j);
                                            } else {
                                                ku2[j].x = cand_kv_q[jc][lane].x;
                                                sk_h[j]  = cand_ks[jc][d4 / k_bsz];
                                                if (uses_wht) wht_mask |= (1u << j);
                                            }
                                        }
                                    } else if (key_is_in_hot_slab(kp, pos_my, p.flags, p.kv_dtype)) {
                                        const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                        ku2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 0u, kvh, p.Hk, D) + d4);
                                        bf_mask |= (1u << j);
                                    } else {
                                        const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                        sk_h[j]  = kv_scales_k[row * k_nb + d4 / k_bsz];
                                        ku2[j].x = *(device const uint*)((device const char*)kv_cache_k + row * D + d4);
                                        if (uses_wht) wht_mask |= (1u << j);
                                    }
                                }
                            }
                            const uint kp_l = t0 + lane;
                            bool vis_l = (lane < 8u) && (kp_l >= s_lo) && (kp_l <= s_hi);
                            if (has_tree && vis_l && kp_l >= p.pos0) {
                                const uint dl = kp_l - p.pos0;
                                vis_l = (dl < 16u) && (((anc_dm >> dl) & 1u) != 0u);
                            }
                            const uint dist = pos_my - kp_l;
                            const bool has_rel = vis_l && (dist < p.E_rel);
                            uint4 pr0 = uint4(0u), pr1 = uint4(0u);
                            if (has_rel) {
                                device const uint4* prow = (device const uint4*)(rel_proj_t + ulong(dist) * 16u);
                                pr0 = prow[0];
                                pr1 = prow[1];
                            }
                            const uint pw[8] = {pr0.x, pr0.y, pr0.z, pr0.w, pr1.x, pr1.y, pr1.z, pr1.w};
                            for (uint m = 0u; m < 3u; ++m) {
                                const float4 qwm = qw_tg[hz][m][lane];
                                float4 qm = qwm;
                                if (uses_wht && bf_mask != 0u) {
                                    const uint h = kvh * G + m;
                                    const float4 qs4 = ld_bf4(q_raw + ulong(r_my) * p.nq_stride + h * D + d4) *
                                                       ld_bf4(q_l2_scale + h * D + d4);
                                    const float q_mul = min(p.qk_clip / (precise::sqrt(simd_sum(dot(qs4, qs4))) + p.src_eps), 1.0f);
                                    bfloat4 q_b = bfloat4(qs4 * q_mul);
                                    if (is_full && p.tau_floor > 0u) {
                                        const float ratio = float(pos_my + 1u) / float(p.tau_floor);
                                        if (ratio > 1.0f) q_b = bfloat4(float4(q_b) * (1.0f + p.tau_alpha * precise::log(ratio)));
                                    }
                                    qm = float4(q_b);
                                }
                                float pm[8];
                                #pragma unroll
                                for (uint j = 0u; j < 8u; ++j) {
                                    const float4 kfj = unpack_k_quant1(ku2[j], sk_h[j], ((bf_mask >> j) & 1u) != 0u);
                                    const bool uw = ((wht_mask >> j) & 1u) != 0u;
                                    pm[j] = dot4_fma(uw ? qwm : qm, kfj);
                                }
                                const float s_raw = rs8_sum(pm, lane);
                                if (vis_l) {
                                    float relb = 0.0f;
                                    if (has_rel) {
                                        threadgroup const bfloat* rv = &r_hz[hz][m][0];
                                        float acc = 0.0f;
                                        #pragma unroll
                                        for (uint jj = 0u; jj < 8u; ++jj) {
                                            acc = fma(float(rv[2u * jj]),      as_type<float>(pw[jj] << 16), acc);
                                            acc = fma(float(rv[2u * jj + 1u]), as_type<float>(pw[jj] & 0xFFFF0000u), acc);
                                        }
                                        relb = float(bfloat(acc));
                                    }
                                    s_m[m] = fma(s_raw, q_sc, relb * LOG2E);
                                } else {
                                    s_m[m] = -INFINITY;
                                }
                            }
                        }

                        const float mx0 = simd_max(s_m[0]);
                        const float mx1 = simd_max(s_m[1]);
                        const float mx2 = simd_max(s_m[2]);
                        if (mx0 != -INFINITY || mx1 != -INFINITY || mx2 != -INFINITY) {
                            uint2 vu2[8];
                            half  sv_h[8];
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const uint kp = t0 + j;
                                vu2[j]  = uint2(0u);
                                sv_h[j] = half(0.0f);
                                if (kp >= s_lo && kp <= s_hi) {
                                    if (kp >= p.pos0) {
                                        const uint d = kp - p.pos0;
                                        const bool cand_ok = (!has_tree) || ((d < 16u) && (((anc_dm >> d) & 1u) != 0u));
                                        if (cand_ok) {
                                            const uint jc = has_tree ? uint((anc_mp >> (d * 4u)) & 0xFu) : d;
                                            if (((bf_mask >> j) & 1u) != 0u) {
                                                vu2[j] = ((p.flags & 64u) != 0u)
                                                    ? as_type<uint2>(cand_v[jc][lane])
                                                    : as_type<uint2>(cand_v_self[r_my - r0][lane]);
                                            } else {
                                                vu2[j].x = cand_kv_q[jc][lane].y;
                                                sv_h[j]  = cand_vs[jc][d4 >> 5u];
                                            }
                                        }
                                    } else if (((bf_mask >> j) & 1u) != 0u) {
                                        const uint slot = (kp < 4u) ? kp : (4u + (kp & 63u));
                                        vu2[j] = *(device const uint2*)(kv_hot_bf16 + hot_row_offset(slot, 1u, kvh, p.Hk, D) + d4);
                                    } else {
                                        const ulong row = is_full ? (pg_row0 + j) : (ulong(kvh) * p.ring_cap + (kp % p.ring_cap));
                                        sv_h[j] = kv_scales_v[row * v_nb + (d4 >> 5u)];
                                        if (p.kv_dtype == 3u) {
                                            vu2[j].x = uint(*(device const ushort*)((device const uchar*)kv_cache_v + row * (D >> 1u) + lane * 2u));
                                        } else {
                                            vu2[j].x = *(device const uint*)((device const char*)kv_cache_v + row * D + d4);
                                        }
                                    }
                                }
                            }
                            const float mx_arr[3] = {mx0, mx1, mx2};
                            float w_m[3] = {0.0f, 0.0f, 0.0f};
                            #pragma unroll
                            for (uint m = 0u; m < 3u; ++m) {
                                const float mx = mx_arr[m];
                                if (mx != -INFINITY) {
                                    const float s = s_m[m];
                                    const float mn = max(m_st[m], mx);
                                    const float fac = (m_st[m] == -INFINITY) ? 0.0f : precise::exp2(m_st[m] - mn);
                                    const float w = (s == -INFINITY) ? 0.0f : precise::exp2(s - mn);
                                    const float lsum = simd_sum(w);
                                    l_st[m] = fma(l_st[m], fac, lsum);
                                    a_st[m] *= fac;
                                    m_st[m] = mn;
                                    w_m[m]  = w;
                                }
                            }
                            #pragma unroll
                            for (uint j = 0u; j < 8u; ++j) {
                                const float w0 = simd_shuffle(w_m[0], ushort(j));
                                const float w1 = simd_shuffle(w_m[1], ushort(j));
                                const float w2 = simd_shuffle(w_m[2], ushort(j));
                                if (w0 != 0.0f || w1 != 0.0f || w2 != 0.0f) {
                                    const float4 vfj = unpack_v_quant1(vu2[j], sv_h[j], ((bf_mask >> j) & 1u) != 0u, p.kv_dtype);
                                    if (w0 != 0.0f) a_st[0] = fma(float4(w0), vfj, a_st[0]);
                                    if (w1 != 0.0f) a_st[1] = fma(float4(w1), vfj, a_st[1]);
                                    if (w2 != 0.0f) a_st[2] = fma(float4(w2), vfj, a_st[2]);
                                }
                            }
                        }
                    }
                }
            }

            // Sub-chunk warp reduction for `r0 + step * HZ + (0 .. n_hz_active - 1)`:
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint m = 0u; m < 3u; ++m) {
                    part_m[sg][m] = has_my ? m_st[m] : -INFINITY;
                    part_l[sg][m] = has_my ? l_st[m] : 0.0f;
                }
            }
            const uint n_hz_active = (MR_NSG == 16u && step * 2u + 1u < nr) ? 2u : 1u;
            if (!has_cand) {
                for (uint m = 0u; m < 3u; ++m) {
                    if (m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (hz < n_hz_active && l_st[m] > 0.0f) part_a2[sg][lane] = a_st[m];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg < n_hz_active) {
                        const uint hz_step = sg;
                        const uint r  = r0 + step * HZ + hz_step;
                        const uint hq = kvh * G + m;
                        float m_tot = -INFINITY, l_tot = 0.0f;
                        float4 a_tot = float4(0.0f);
                        for (uint s = 0u; s < 8u; ++s) {
                            const float ls = part_l[hz_step * 8u + s][m];
                            if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[hz_step * 8u + s][m], ls, part_a2[hz_step * 8u + s][lane]);
                        }
                        if (n_ch == 1u) {
                            const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
                            float4 o4 = float4(0.0f);
                            if (l_tot > 0.0f) {
                                const float mn = max(m_tot, sink_s);
                                const float s_kv = precise::exp2(m_tot - mn);
                                const float s_sn = precise::exp2(sink_s - mn);
                                o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                            }
                            const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
                            const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                            st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
                        } else {
                            const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
                            if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                            split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                        }
                    }
                }
            } else {
                for (uint hz_step = 0u; hz_step < n_hz_active; ++hz_step) {
                    for (uint m = 0u; m < 3u; ++m) {
                        if (hz_step > 0u || m > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (hz == hz_step && lsg < 4u && l_st[m] > 0.0f) part_a4[lsg][lane] = a_st[m];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float m_tot = -INFINITY, l_tot = 0.0f;
                        float4 a_tot = float4(0.0f);
                        if (sg == 0u) {
                            for (uint s = 0u; s < 4u; ++s) {
                                const float ls = part_l[hz_step * 8u + s][m];
                                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[hz_step * 8u + s][m], ls, part_a4[s][lane]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (hz == hz_step && lsg >= 4u && l_st[m] > 0.0f) part_a4[lsg - 4u][lane] = a_st[m];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            const uint r  = r0 + step * HZ + hz_step;
                            const uint hq = kvh * G + m;
                            for (uint s = 4u; s < 8u; ++s) {
                                const float ls = part_l[hz_step * 8u + s][m];
                                if (ls > 0.0f) ck_merge(m_tot, l_tot, a_tot, part_m[hz_step * 8u + s][m], ls, part_a4[s - 4u][lane]);
                            }
                            if (n_ch == 1u) {
                                const float sink_s = bf2f(sink[ulong(r) * sink_stride + hq]) * LOG2E;
                                float4 o4 = float4(0.0f);
                                if (l_tot > 0.0f) {
                                    const float mn = max(m_tot, sink_s);
                                    const float s_kv = precise::exp2(m_tot - mn);
                                    const float s_sn = precise::exp2(sink_s - mn);
                                    o4 = (a_tot * s_kv) / fma(l_tot, s_kv, s_sn);
                                }
                                const float4 g4 = ld_bf4(gate + ulong(r) * p.nq_stride + hq * D + d4);
                                const float4 sig = 1.0f / (1.0f + precise::exp(-g4));
                                st_bf4(out_gated + (ulong(r) * p.H + hq) * D + d4, o4 * sig);
                            } else {
                                const ulong ml_base = (ulong(r) * p.H + hq) * p.num_splits;
                                if (lane == 0u) split_ml[ml_base + zc] = float2(m_tot, l_tot);
                                split_acc[(ml_base + zc) * 32u + lane] = a_tot;
                            }
                        }
                    }
                }
            }
        }
    }
    if (n_ch == 1u) return;

    if (!ck_last_tg(ctr + (rg * p.Hk + kvh), n_active_tgs, tid_tg, last_flag_p)) return;

    ck_combine_mr_epilogue<MR_NSG>(split_ml, split_acc, sink, gate, out_gated, p,
                                   r0, kvh, nq, c_lo, n_ch, sink_stride, sg, lane,
                                   smem4, &part_m[0][0], &part_l[0][0]);
}

kernel void ink_attn_decode_mr4_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 8,192 B smem4 + 3,072 B qw_tg + 192 B r_hz + 192 B part_m/l + 384 B cand_ks/vs + 4 B = 12,036 B <= 16 KB!
    threadgroup float4  smem4[16 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat  r_hz[2][3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup half    cand_ks[16][8];
    threadgroup half    cand_vs[16][4];
    threadgroup uint    last_flag;
    mr_quant_body<8u>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                      q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                      conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                      kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                      split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                      smem4, qw_tg, r_hz, part_m, part_l, cand_ks, cand_vs, &last_flag);
}

kernel void ink_attn_decode_mr8_quant(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    // 8,192 B smem4 + 3,072 B qw_tg + 192 B r_hz + 384 B part_m/l + 384 B cand_ks/vs + 4 B = 12,228 B <= 16 KB -> 2 TGs/core = 32/32 warps!
    threadgroup float4  smem4[16 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat  r_hz[2][3][16];
    threadgroup float   part_m[16][3];
    threadgroup float   part_l[16][3];
    threadgroup half    cand_ks[16][8];
    threadgroup half    cand_vs[16][4];
    threadgroup uint    last_flag;
    mr_quant_body<16u, false>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                              q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                              conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                              kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                              split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                              smem4, qw_tg, r_hz, part_m, part_l, cand_ks, cand_vs, &last_flag);
}

kernel void ink_attn_decode_mr4_quant_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  smem4[16 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat  r_hz[2][3][16];
    threadgroup float   part_m[8][3];
    threadgroup float   part_l[8][3];
    threadgroup half    cand_ks[16][8];
    threadgroup half    cand_vs[16][4];
    threadgroup uint    last_flag;
    mr_quant_body<8u, true>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                            q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                            conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                            kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                            split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                            smem4, qw_tg, r_hz, part_m, part_l, cand_ks, cand_vs, &last_flag);
}

kernel void ink_attn_decode_mr8_quant_tree(
    device const ushort* q_raw        [[buffer(0)]],
    device const ushort* r_raw        [[buffer(1)]],
    device const ushort* gate         [[buffer(2)]],
    device const ushort* sink         [[buffer(3)]],
    device const ushort* k_raw        [[buffer(4)]],
    device const ushort* v_raw        [[buffer(5)]],
    device const ushort* k_taps       [[buffer(6)]],
    device const ushort* v_taps       [[buffer(7)]],
    device const ushort* q_l2_scale   [[buffer(8)]],
    device const ushort* rel_l2_scale [[buffer(9)]],
    device const ushort* rel_proj_t   [[buffer(10)]],
    device const ushort* k_sconv_w    [[buffer(11)]],
    device const ushort* v_sconv_w    [[buffer(12)]],
    device ushort*       conv_ring_k  [[buffer(13)]],
    device ushort*       conv_ring_v  [[buffer(14)]],
    device ushort*       kv_cache_k   [[buffer(15)]],
    device ushort*       kv_cache_v   [[buffer(16)]],
    device half*         kv_scales_k  [[buffer(17)]],
    device half*         kv_scales_v  [[buffer(18)]],
    device ushort*       kv_hot_bf16  [[buffer(19)]],
    device const int*    page_table   [[buffer(20)]],
    device ushort*       out_gated    [[buffer(21)]],
    coherent(device) device float2* split_ml  [[buffer(22)]],
    coherent(device) device float4* split_acc [[buffer(23)]],
    device atomic_uint*  ctr          [[buffer(24)]],
    constant ad_util::AttnDecodeParams& p [[buffer(25)]],
    uint3 tg     [[threadgroup_position_in_grid]],
    uint3 ngrid  [[threadgroups_per_grid]],
    uint  tid_tg [[thread_index_in_threadgroup]],
    uint  sg     [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]) {
    threadgroup float4  smem4[16 * 32];
    threadgroup float4  qw_tg[2][3][32];
    threadgroup bfloat  r_hz[2][3][16];
    threadgroup float   part_m[16][3];
    threadgroup float   part_l[16][3];
    threadgroup half    cand_ks[16][8];
    threadgroup half    cand_vs[16][4];
    threadgroup uint    last_flag;
    mr_quant_body<16u, true>(q_raw, r_raw, gate, sink, k_raw, v_raw, k_taps, v_taps,
                             q_l2_scale, rel_l2_scale, rel_proj_t, k_sconv_w, v_sconv_w,
                             conv_ring_k, conv_ring_v, kv_cache_k, kv_cache_v,
                             kv_scales_k, kv_scales_v, kv_hot_bf16, page_table, out_gated,
                             split_ml, split_acc, ctr, p, tg, ngrid, tid_tg, sg, lane,
                             smem4, qw_tg, r_hz, part_m, part_l, cand_ks, cand_vs, &last_flag);
}

// ============================================================================
// Single-Dispatch Hazard-Free GPU Winning-Path Compaction (`ink_tree_commit_compact`)
// ----------------------------------------------------------------------------
// Grid: (12, num_visits, 1), TG: 256 threads.
// Each thread owns one disjoint channel slice of one plane of one visit, loads ALL
// `n_move = win_len - i0` winning candidate values (`pos0 + win_lanes[i0 + idx]`)
// into registers FIRST, and then writes them to `[pos0 + i0 .. pos0 + win_len - 1]`.
// Zero RAW/WAR hazards across any permutation/branch win, all 48 visits in < 0.03 ms!
// ============================================================================
namespace ad_util {
constant constexpr uint kMaxTreeCompactBatch = 64u;

struct TreeCompactVisitGpu {
    device uchar*     kv_cache_k;
    device uchar*     kv_cache_v;
    device half*      kv_scales_k;
    device half*      kv_scales_v;
    device ushort*    kv_hot_bf16;
    device const int* page_table;
    device ushort*    conv_ring_k;
    device ushort*    conv_ring_v;
    device ushort*    conv_ring_attn;
    device ushort*    conv_ring_mlp;
    uint              flags; // bit0: is_full_visit, bit1: has_hot_bf16, bit2: has_kv,
                             // bit3: has_conv_k, bit4: has_conv_v, bit5: has_conv_attn, bit6: has_conv_mlp
    uint              conv_rr_kv;
    uint              conv_rr_attn;
    uint              conv_rr_mlp;
};

struct TreeCompactParams {
    uint num_visits;
    uint pos0;
    uint ring_cap;
    uint page_tokens;
    uint kv_dtype;
    uint i0;
    uint win_len;
    uint pad0;
    uint win_lanes[16];
    TreeCompactVisitGpu visits[kMaxTreeCompactBatch];
};

inline ulong compact_kv_row(uint pos, uint kvh, bool is_full, uint ring_cap, uint page_tokens,
                            device const int* page_table) {
    if (is_full) {
        const uint pg_i = (page_tokens == 256u) ? (pos >> 8u) : (pos / page_tokens);
        const uint tok  = (page_tokens == 256u) ? (pos & 255u) : (pos % page_tokens);
        return (ulong(uint(page_table[pg_i])) * 8ul + kvh) * page_tokens + tok;
    }
    return ulong(kvh) * ring_cap + (pos % ring_cap);
}
} // namespace ad_util

kernel void ink_tree_commit_compact(
    constant ad_util::TreeCompactParams& p [[buffer(0)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    using namespace ad_util;
    const uint gx = tg.x;
    const uint gy = tg.y;
    if (gy >= p.num_visits || p.win_len <= p.i0) return;

    const uint n_move = min(p.win_len - p.i0, 16u);
    constant TreeCompactVisitGpu& v = p.visits[gy];
    const bool is_full = (v.flags & 1u) != 0u;

    if (gx == 0u) {
        // Plane 0: kv_cache_k + kv_scales_k
        if ((v.flags & 4u) == 0u || v.kv_cache_k == nullptr) return;
        const uint kvh = tid >> 5u;
        const uint d4  = (tid & 31u) * 4u;
        if (p.kv_dtype == 0u) {
            device ushort* k_bf = (device ushort*)v.kv_cache_k;
            packed_ushort4 tmp[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp[idx] = *(device const packed_ushort4*)(k_bf + row * 128ul + d4);
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                *(device packed_ushort4*)(k_bf + row * 128ul + d4) = tmp[idx];
            }
        } else {
            packed_uchar4 tmp_q[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp_q[idx] = *(device const packed_uchar4*)(v.kv_cache_k + row * 128ul + d4);
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                *(device packed_uchar4*)(v.kv_cache_k + row * 128ul + d4) = tmp_q[idx];
            }
            const uint k_nb = (p.kv_dtype == 1u) ? 4u : 8u;
            if (tid < 8u * k_nb && v.kv_scales_k != nullptr) {
                const uint sk_kvh = tid / k_nb;
                const uint sk_b   = tid % k_nb;
                half tmp_s[16];
                for (uint idx = 0u; idx < n_move; ++idx) {
                    const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                    const ulong row = compact_kv_row(sp, sk_kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                    tmp_s[idx] = v.kv_scales_k[row * k_nb + sk_b];
                }
                for (uint idx = 0u; idx < n_move; ++idx) {
                    const uint dp = p.pos0 + p.i0 + idx;
                    const ulong row = compact_kv_row(dp, sk_kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                    v.kv_scales_k[row * k_nb + sk_b] = tmp_s[idx];
                }
            }
        }
        return;
    }

    if (gx == 1u) {
        // Plane 1: kv_cache_v + kv_scales_v
        if ((v.flags & 4u) == 0u || v.kv_cache_v == nullptr) return;
        const uint kvh    = tid >> 5u;
        const uint lane32 = tid & 31u;
        const uint d4     = lane32 * 4u;
        if (p.kv_dtype == 0u) {
            device ushort* v_bf = (device ushort*)v.kv_cache_v;
            packed_ushort4 tmp[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp[idx] = *(device const packed_ushort4*)(v_bf + row * 128ul + d4);
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                *(device packed_ushort4*)(v_bf + row * 128ul + d4) = tmp[idx];
            }
        } else if (p.kv_dtype == 3u) {
            packed_uchar2 tmp_q4[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp_q4[idx] = *(device const packed_uchar2*)(v.kv_cache_v + row * 64ul + lane32 * 2u);
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                *(device packed_uchar2*)(v.kv_cache_v + row * 64ul + lane32 * 2u) = tmp_q4[idx];
            }
        } else {
            packed_uchar4 tmp_q8[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp_q8[idx] = *(device const packed_uchar4*)(v.kv_cache_v + row * 128ul + d4);
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                *(device packed_uchar4*)(v.kv_cache_v + row * 128ul + d4) = tmp_q8[idx];
            }
        }
        if (p.kv_dtype != 0u && tid < 32u && v.kv_scales_v != nullptr) {
            const uint sv_kvh = tid >> 2u;
            const uint sv_b   = tid & 3u;
            half tmp_s[16];
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
                const ulong row = compact_kv_row(sp, sv_kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                tmp_s[idx] = v.kv_scales_v[row * 4ul + sv_b];
            }
            for (uint idx = 0u; idx < n_move; ++idx) {
                const uint dp = p.pos0 + p.i0 + idx;
                const ulong row = compact_kv_row(dp, sv_kvh, is_full, p.ring_cap, p.page_tokens, v.page_table);
                v.kv_scales_v[row * 4ul + sv_b] = tmp_s[idx];
            }
        }
        return;
    }

    if (gx == 2u || gx == 3u) {
        // Planes 2 & 3: kv_hot_bf16 K (is_v=0) and V (is_v=1)
        if (p.kv_dtype == 0u || (v.flags & 2u) == 0u || v.kv_hot_bf16 == nullptr) return;
        const uint is_v = gx - 2u;
        const uint kvh  = tid >> 5u;
        const uint d4   = (tid & 31u) * 4u;
        packed_ushort4 tmp[16];
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint sp   = p.pos0 + p.win_lanes[p.i0 + idx];
            const uint slot = (sp < 4u) ? sp : (4u + (sp & 63u));
            tmp[idx] = *(device const packed_ushort4*)(v.kv_hot_bf16 + hot_row_offset(slot, is_v, kvh, 8u, 128u) + d4);
        }
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint dp   = p.pos0 + p.i0 + idx;
            const uint slot = (dp < 4u) ? dp : (4u + (dp & 63u));
            *(device packed_ushort4*)(v.kv_hot_bf16 + hot_row_offset(slot, is_v, kvh, 8u, 128u) + d4) = tmp[idx];
        }
        return;
    }

    if (gx == 4u || gx == 5u) {
        // Planes 4 & 5: conv_ring_k & conv_ring_v ([conv_rr, 1024] BF16)
        const bool is_v = (gx == 5u);
        if ((v.flags & (is_v ? 16u : 8u)) == 0u) return;
        device ushort* ring = is_v ? v.conv_ring_v : v.conv_ring_k;
        if (ring == nullptr) return;
        const uint c4 = tid * 4u;
        const uint rr = max(v.conv_rr_kv, 1u);
        packed_ushort4 tmp[16];
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
            tmp[idx] = *(device const packed_ushort4*)(ring + ulong(sp % rr) * 1024ul + c4);
        }
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint dp = p.pos0 + p.i0 + idx;
            *(device packed_ushort4*)(ring + ulong(dp % rr) * 1024ul + c4) = tmp[idx];
        }
        return;
    }

    if (gx >= 6u && gx <= 11u) {
        // Planes 6..8: conv_ring_attn ([conv_rr, 2304]), Planes 9..11: conv_ring_mlp ([conv_rr, 2304])
        const bool is_mlp = (gx >= 9u);
        if ((v.flags & (is_mlp ? 64u : 32u)) == 0u) return;
        device ushort* ring = is_mlp ? v.conv_ring_mlp : v.conv_ring_attn;
        if (ring == nullptr) return;
        const uint vec_i = (gx - (is_mlp ? 9u : 6u)) * 256u + tid;
        if (vec_i >= 576u) return;
        const uint c4 = vec_i * 4u;
        const uint rr = max(is_mlp ? v.conv_rr_mlp : v.conv_rr_attn, 1u);
        packed_ushort4 tmp[16];
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint sp = p.pos0 + p.win_lanes[p.i0 + idx];
            tmp[idx] = *(device const packed_ushort4*)(ring + ulong(sp % rr) * 2304ul + c4);
        }
        for (uint idx = 0u; idx < n_move; ++idx) {
            const uint dp = p.pos0 + p.i0 + idx;
            *(device packed_ushort4*)(ring + ulong(dp % rr) * 2304ul + c4) = tmp[idx];
        }
    }
}

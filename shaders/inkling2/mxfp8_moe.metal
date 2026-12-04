// shaders/mxfp8_moe.metal — Inkling-2-Mini MXFP8 (L20..23 Coda) MoE Kernels
//
// Format: FP8 E4M3FN weights + UE8M0 1x32 block scales (bias 127).
// Implements:
//   1. `mx_moe_w13_situ_r1`      : Barrier-free 1-row SIMT uint4 bit-trick decode GEMV + exact SiTU
//   2. `mx_moe_w13_situ_union`   : Indirect union-grouped R=1..16 GEMV streaming each active expert ONCE
//   3. `mx_moe_w2_union`         : Indirect union-grouped R=1..16 w2 GEMV (4 lanes/row, BN=16, tg=64)
//   4. `mx_moe_w2_tail_mr`       : Zero-extra-scratch R=1..16 w2 + ascending k=0..7 combine + optional TAIL=1
//   5. `mx_moe_nax_gu` / `dn`    : Metal 4 mpp::tensor_ops::matmul2d grouped prefill MoE (TG bfloat)
//   6. `mx_moe_nax_half_*`       : Native hardware `half x metal_fp8_e4m3_format` w/ UE8M0 blockwise scales
//   7. `mx_w8a8_block32_quant`   : Optional MXFP8 block-32 activation quantizer (§1.2.C parity)

#include "ink_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

struct MxMoeSimtParams {
    uint  num_rows;       // R (1..16)
    uint  num_experts;    // 128
    uint  topk;           // 8
    uint  hidden_size;    // 2304
    uint  inter_size;     // 1152
    uint  pos0;           // Base token position for TAIL=1
    uint  ring_rows;      // Conv ring capacity (19 standard)
    uint  num_blocks;     // Current AttnRes block count
    uint  flags;          // bit0: fuse_tail, bit1: is_block_first, bit2: x_aligned16, bit3: w_aligned16, bit5: has_tree_conv
    float gate_cap;       // 4.0f
    float up_cap;         // 25.0f
    uint  pad;
    uint  tree_parent[4];
};

struct MxMoeNaxParams {
    uint  num_rows;       // T
    uint  num_experts;    // 128
    uint  topk;           // 8
    uint  hidden_size;    // 2304
    uint  inter_size;     // 1152
    uint  flags;          // bit0: use_half_fp8
    float gate_cap;       // 4.0f
    float up_cap;         // 25.0f
    uint  max_tiles;      // capacity of tile_map
    uint  pad[3];
};

// Local 32-row union entry matching `nvfp4_moe.metal::UnionEntry32` (40 B, `R <= 32`).
struct UnionEntry32 {
    uint  expert_id;
    uint  row_mask;
    uchar slot_for_row[32];
};

// ============================================================================
// 1. Zero-Spill MXFP8 32-Element Chunk Load & Anti-FTZ / NaN-Exact Dot Helpers
// ============================================================================
inline void mx_load_w32(device const uchar* wp, bool w_aligned16, thread uint4& w0, thread uint4& w1) {
    if (w_aligned16) {
        w0 = *(device const uint4*)wp;
        w1 = *(device const uint4*)(wp + 16u);
    } else {
        const uint2 a0 = uint2(*(device const packed_uint2*)wp);
        const uint2 b0 = uint2(*(device const packed_uint2*)(wp + 8u));
        const uint2 a1 = uint2(*(device const packed_uint2*)(wp + 16u));
        const uint2 b1 = uint2(*(device const packed_uint2*)(wp + 24u));
        w0 = uint4(a0.x, a0.y, b0.x, b0.y);
        w1 = uint4(a1.x, a1.y, b1.x, b1.y);
    }
}

inline void mx_load_x32_u4(device const ushort* xr, uint c, bool aligned16,
                           thread uint4& x0, thread uint4& x1, thread uint4& x2, thread uint4& x3) {
    device const ushort* p = xr + c * 32u;
    if (aligned16) {
        device const uint4* q = (device const uint4*)p;
        x0 = q[0]; x1 = q[1]; x2 = q[2]; x3 = q[3];
    } else {
        x0 = bf_load8(p +  0u, false);
        x1 = bf_load8(p +  8u, false);
        x2 = bf_load8(p + 16u, false);
        x3 = bf_load8(p + 24u, false);
    }
}

inline bool mx_has_nan32(uint4 w0, uint4 w1) {
    const uint m = fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y)
                 | fp8_word_nan_mask(w0.z) | fp8_word_nan_mask(w0.w)
                 | fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y)
                 | fp8_word_nan_mask(w1.z) | fp8_word_nan_mask(w1.w);
    return (m & 0x80808080u) != 0u;
}

// 4-way parallel `float4` MXFP8 unpack + dot (4x ILP, 0-bit-diff across R=1..16!).
inline void mx_unpack8_f4(uint2 vw, thread float4& w0, thread float4& w1) {
    const float2 a0 = mx_e4m3_x2(vw.x & 0x00FF00FFu);
    const float2 b0 = mx_e4m3_x2((vw.x >> 8) & 0x00FF00FFu);
    const float2 a1 = mx_e4m3_x2(vw.y & 0x00FF00FFu);
    const float2 b1 = mx_e4m3_x2((vw.y >> 8) & 0x00FF00FFu);
    w0 = float4(a0.x, b0.x, a0.y, b0.y);
    w1 = float4(a1.x, b1.x, a1.y, b1.y);
}

inline void mx_bf_unpack8_f4(uint4 xq, thread float4& a0, thread float4& a1) {
    const float2 p0 = float2(as_type<bfloat2>(xq.x));
    const float2 p1 = float2(as_type<bfloat2>(xq.y));
    const float2 p2 = float2(as_type<bfloat2>(xq.z));
    const float2 p3 = float2(as_type<bfloat2>(xq.w));
    a0 = float4(p0.x, p0.y, p1.x, p1.y);
    a1 = float4(p2.x, p2.y, p3.x, p3.y);
}

inline float mx_dot32_decoded(float4 w0, float4 w1, float4 w2, float4 w3,
                              float4 w4, float4 w5, float4 w6, float4 w7,
                              uint s_u8, bool has_nan,
                              float4 xa0, float4 xa1, float4 xb0, float4 xb1,
                              float4 xc0, float4 xc1, float4 xd0, float4 xd1,
                              float acc) {
    float4 p = w0 * xa0;
    p = fma(w1, xa1, p);
    p = fma(w2, xb0, p);
    p = fma(w3, xb1, p);
    p = fma(w4, xc0, p);
    p = fma(w5, xc1, p);
    p = fma(w6, xd0, p);
    p = fma(w7, xd1, p);
    const float t = (p.x + p.y) + (p.z + p.w);
    return mx_apply_ue8m0_fma(t, s_u8, has_nan, acc);
}

inline float mx_dot32_u4(uint4 v0, uint4 v1, uint s_u8, bool has_nan,
                         uint4 x0, uint4 x1, uint4 x2, uint4 x3, float acc) {
    float4 w0, w1, ha0, ha1;
    mx_unpack8_f4(v0.xy, w0, w1); mx_bf_unpack8_f4(x0, ha0, ha1);
    float4 pv = w0 * ha0; pv = fma(w1, ha1, pv);
    mx_unpack8_f4(v0.zw, w0, w1); mx_bf_unpack8_f4(x1, ha0, ha1);
    pv = fma(w0, ha0, pv); pv = fma(w1, ha1, pv);
    mx_unpack8_f4(v1.xy, w0, w1); mx_bf_unpack8_f4(x2, ha0, ha1);
    pv = fma(w0, ha0, pv); pv = fma(w1, ha1, pv);
    mx_unpack8_f4(v1.zw, w0, w1); mx_bf_unpack8_f4(x3, ha0, ha1);
    pv = fma(w0, ha0, pv); pv = fma(w1, ha1, pv);
    return mx_apply_ue8m0_fma((pv.x + pv.y) + (pv.z + pv.w), s_u8, has_nan, acc);
}

constant constexpr uint MX_MOE_SG = 4u;
constant constexpr uint MX_LG     = 8u;
constant constexpr uint MX_LD     = 4u;

// ============================================================================
// 2. TG-Cached 1-Row & Adaptive-Tiled Once-Decoded Union `w13 + SiTU` + `w2` Kernels
// ============================================================================
inline bool mx_moe_rt_last(device atomic_uint* ctr, uint n, uint tid, uint li, threadgroup uint* flag) {
    (void)li;
    return ink_moe_rt_last(ctr, n, tid, flag);
}

inline int mx_moe_tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline void mx_apply_moe_tail_channel(uint R, uint H, uint pos0, uint Rr, uint num_blocks,
                                      bool is_block_first, bool has_tree_conv,
                                      constant const uint* tree_parent, uint c,
                                      thread const ushort* moe_col,
                                      device const ushort* sconv_w,
                                      device ushort*       conv_ring,
                                      device const ushort* attn_out,
                                      device ushort*       blocks,
                                      device ushort*       partial) {
    float pre_ring[3];
    for (uint l = 1u; l <= 3u; ++l) {
        const int q = int(pos0) - int(l);
        pre_ring[l - 1u] = (q >= 0) ? bf2f(conv_ring[(uint(q) % Rr) * H + c]) : 0.0f;
    }

    const float tap0 = bf2f(sconv_w[0u * H + c]);
    const float tap1 = bf2f(sconv_w[1u * H + c]);
    const float tap2 = bf2f(sconv_w[2u * H + c]);
    const float tap3 = bf2f(sconv_w[3u * H + c]);
    const float inv_sqrt5 = precise::rsqrt(5.0f);

    for (uint r = 0u; r < R; ++r) {
        const float x0 = bf2f(moe_col[r]);
        float x1, x2, x3;
        if (has_tree_conv) {
            const int p1 = mx_moe_tree_step_prev(tree_parent, int(r));
            const int p2 = mx_moe_tree_step_prev(tree_parent, p1);
            const int p3 = mx_moe_tree_step_prev(tree_parent, p2);
            x1 = (p1 >= 0) ? bf2f(moe_col[uint(p1)]) : pre_ring[uint(-1 - p1)];
            x2 = (p2 >= 0) ? bf2f(moe_col[uint(p2)]) : pre_ring[uint(-1 - p2)];
            x3 = (p3 >= 0) ? bf2f(moe_col[uint(p3)]) : pre_ring[uint(-1 - p3)];
        } else {
            x1 = (r >= 1u) ? bf2f(moe_col[r - 1u]) : pre_ring[0];
            x2 = (r >= 2u) ? bf2f(moe_col[r - 2u]) : ((r == 1u) ? pre_ring[0] : pre_ring[1]);
            x3 = (r >= 3u) ? bf2f(moe_col[r - 3u]) : ((r == 2u) ? pre_ring[0] : ((r == 1u) ? pre_ring[1] : pre_ring[2]));
        }

        float conv_sum = fma(tap0, x0, x0);
        conv_sum = fma(tap1, x1, conv_sum);
        conv_sum = fma(tap2, x2, conv_sum);
        conv_sum = fma(tap3, x3, conv_sum);
        const ushort mc_bf = f2bf(conv_sum * inv_sqrt5);
        const float  mc_f  = bf2f(mc_bf);

        conv_ring[((pos0 + r) % Rr) * H + c] = moe_col[r];

        const ulong idx = ulong(r) * H + c;
        const float a_f = bf2f(attn_out[idx]);
        const ushort p_old = partial[idx];
        if (is_block_first) {
            blocks[(ulong(num_blocks) * R + r) * H + c] = p_old;
            partial[idx] = f2bf(a_f + mc_f);
        } else {
            partial[idx] = f2bf((bf2f(p_old) + a_f) + mc_f);
        }
    }
}

// 100%-Occupancy (`s_x[288]`, 4.5 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core!) 1-Row `w13 + SiTU`:
//   Grid = (8, 36, 1) = 288 TGs (`slot = tg.x` across all 8 DRAM channels, `tg.y` = i-tile 0..35), TG = (256, 1, 1) = 8 SGs (32 i-rows/TG, <= 34 VGPRs!).
kernel void mx_moe_w13_situ_r1(device const ushort*     x          [[buffer(0)]],
                               device const int*        expert_ids [[buffer(1)]],
                               device const float*      expert_wts [[buffer(2)]],
                               device const uchar*      w13        [[buffer(3)]],
                               device const uchar*      s13        [[buffer(4)]],
                               device ushort*           mid_out    [[buffer(5)]],
                               constant MxMoeSimtParams& p         [[buffer(6)]],
                               uint2 tg    [[threadgroup_position_in_grid]],
                               uint  tid   [[thread_index_in_threadgroup]],
                               uint  sg    [[simdgroup_index_in_threadgroup]],
                               uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_x[288]; // 4.5 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core!

    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int eid = expert_ids[slot];
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint r  = tg.y * 32u + sg * 4u + (lane / MX_LG);
    const uint li = lane % MX_LG;

    if (eid < 0 || uint(eid) >= p.num_experts) {
        if (li == 0u && r < I) mid_out[ulong(slot) * I + r] = 0u;
        return;
    }

    const bool x_a16 = (p.flags & 4u) != 0u;
    const bool w_a16 = (p.flags & 8u) != 0u;
    if (H <= 2304u) {
        const uint k8 = H / 8u;
        for (uint i = tid; i < k8; i += 256u) {
            s_x[i] = bf_load8(x + i * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (r >= I) return;

    const uint e     = uint(eid);
    const uint nc    = H / 32u;
    const ulong roww = nc * 32ul;
    const ulong rg   = ulong(e) * 2ul * I + r;
    device const uchar* wg  = w13 + rg * roww;
    device const uchar* wu  = w13 + (rg + I) * roww;
    device const uchar* sgp = s13 + rg * nc;
    device const uchar* sup = s13 + (rg + I) * nc;

    float ag = 0.0f, au = 0.0f;
    for (uint c = li; c < nc; c += MX_LG) {
        uint4 x0, x1, x2, x3, wb0, wb1;
        if (H <= 2304u) {
            x0 = s_x[4u * c + 0u]; x1 = s_x[4u * c + 1u];
            x2 = s_x[4u * c + 2u]; x3 = s_x[4u * c + 3u];
        } else {
            mx_load_x32_u4(x, c, x_a16, x0, x1, x2, x3);
        }
        mx_load_w32(wg + c * 32u, w_a16, wb0, wb1);
        ag = mx_dot32_u4(wb0, wb1, uint(sgp[c]), mx_has_nan32(wb0, wb1), x0, x1, x2, x3, ag);
        mx_load_w32(wu + c * 32u, w_a16, wb0, wb1);
        au = mx_dot32_u4(wb0, wb1, uint(sup[c]), mx_has_nan32(wb0, wb1), x0, x1, x2, x3, au);
    }

    ag += simd_shuffle_xor(ag, 1); au += simd_shuffle_xor(au, 1);
    ag += simd_shuffle_xor(ag, 2); au += simd_shuffle_xor(au, 2);
    ag += simd_shuffle_xor(ag, 4); au += simd_shuffle_xor(au, 4);
    if (li == 0u) {
        mid_out[ulong(slot) * I + r] = ink_situ_bf16(ag, au, expert_wts[slot], p.gate_cap, p.up_cap);
    }
}

// Single-Wave TG-Cached (`s_mid[144]`, 2.25 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core!) NR=2 1-Row `w2` (`grid = (8, 36, 1) = 288 TGs`):
kernel void mx_moe_w2_r1(device const ushort*           mid_in     [[buffer(0)]],
                         device const int*              expert_ids [[buffer(1)]],
                         device const uchar*            w2         [[buffer(2)]],
                         device const uchar*            s2         [[buffer(3)]],
                         coherent(device) device ushort* y_pair    [[buffer(4)]],
                         device atomic_uint*            tile_ctr   [[buffer(5)]],
                         device ushort*                 out_moe    [[buffer(6)]],
                         device const ushort*           sconv_w    [[buffer(7)]],
                         device ushort*                 conv_ring  [[buffer(8)]],
                         device const ushort*           attn_out   [[buffer(9)]],
                         device ushort*                 blocks     [[buffer(10)]],
                         device ushort*                 partial    [[buffer(11)]],
                         constant MxMoeSimtParams&      p          [[buffer(12)]],
                         uint2 tg   [[threadgroup_position_in_grid]],
                         uint  tid  [[thread_index_in_threadgroup]],
                         uint  sg   [[simdgroup_index_in_threadgroup]],
                         uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_mid[144]; // 2.25 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core!
    threadgroup uint  s_last;

    const uint slot = tg.x;
    if (slot >= p.topk) return;
    const int eid = expert_ids[slot];
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint g  = sg * 8u + (lane / MX_LD); // 0..31
    const uint li = lane % MX_LD;             // 0..3
    const uint n0 = tg.y * 64u + g * 2u;
    const uint n1 = n0 + 1u;

    if (eid >= 0 && uint(eid) < p.num_experts) {
        const bool m_a16 = (p.flags & 4u) != 0u;
        const bool w_a16 = (p.flags & 8u) != 0u;
        device const ushort* mr = mid_in + ulong(slot) * I;
        if (I <= 1152u) {
            const uint i8 = I / 8u;
            for (uint i = tid; i < i8; i += 128u) {
                s_mid[i] = bf_load8(mr + i * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n0 < H) {
            const bool has1  = (n1 < H);
            const uint e     = uint(eid);
            const uint nc    = I / 32u;
            const ulong roww = nc * 32ul;
            const ulong rn0  = ulong(e) * H + n0;
            device const uchar*  wr0 = w2 + rn0 * roww;
            device const uchar*  sr0 = s2 + rn0 * nc;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint c = li; c < nc; c += MX_LD) {
                uint4 wb0, wb1, h0, h1, h2, h3;
                if (I <= 1152u) {
                    h0 = s_mid[4u * c + 0u];
                    h1 = s_mid[4u * c + 1u];
                    h2 = s_mid[4u * c + 2u];
                    h3 = s_mid[4u * c + 3u];
                } else {
                    mx_load_x32_u4(mr, c, m_a16, h0, h1, h2, h3);
                }
                mx_load_w32(wr0 + c * 32u, w_a16, wb0, wb1);
                acc0 = mx_dot32_u4(wb0, wb1, uint(sr0[c]), mx_has_nan32(wb0, wb1), h0, h1, h2, h3, acc0);
                if (has1) {
                    mx_load_w32(wr0 + roww + c * 32u, w_a16, wb0, wb1);
                    acc1 = mx_dot32_u4(wb0, wb1, uint(sr0[nc + c]), mx_has_nan32(wb0, wb1), h0, h1, h2, h3, acc1);
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1); acc1 += simd_shuffle_xor(acc1, 1);
            acc0 += simd_shuffle_xor(acc0, 2); acc1 += simd_shuffle_xor(acc1, 2);
            if (li == 0u) {
                y_pair[ulong(slot) * H + n0] = f2bf(acc0);
                if (has1) y_pair[ulong(slot) * H + n1] = f2bf(acc1);
            }
        }
    } else if (li == 0u) {
        if (n0 < H) y_pair[ulong(slot) * H + n0] = 0u;
        if (n1 < H) y_pair[ulong(slot) * H + n1] = 0u;
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, p.topk, tid, &s_last)) return;
    const uint c = tg.y * 64u + tid;
    if (tid < 64u && c < H) {
        float sum_c = 0.0f;
        for (uint k = 0u; k < p.topk; ++k) {
            const int id = expert_ids[k];
            if (id < 0 || uint(id) >= p.num_experts) continue;
            sum_c += bf2f(y_pair[ulong(k) * H + c]);
        }
        const ushort m_bf = f2bf(sum_c);
        if ((p.flags & 1u) == 0u) {
            out_moe[c] = m_bf;
        } else {
            ushort moe_col[1] = {m_bf};
            mx_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                      (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                      sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

// ============================================================================
// 2b. 100%-Occupancy (`s_buf[256]`, 4.0 KiB -> 8 TGs/core * 4 SGs = 32/32 SGs/core, <= 42 VGPRs!)
//     Windowed (`MAX_W <= 8`) K-Tiled TG-SRAM Union `w13 + SiTU` & `w2`:
// ============================================================================
inline uint mx_unpack_m8(uint pk, int q)   { return (pk >> (4 * q)) & 0xFu; }
inline uint mx_unpack_p8(uint2 pk, int q)  { return ((q < 4 ? pk.x : pk.y) >> (8 * (q & 3))) & 0xFFu; }

template <uint MAX_W>
inline void mx_pop_union_window(device const UnionEntry& ent, thread uint& m_rem, uint topk,
                                thread uint& packed_m, thread uint2& packed_p, thread uint& win_cnt) {
    packed_m = 0u;
    packed_p = uint2(0u);
    win_cnt  = 0u;
    const uint m0  = uint(ctz(m_rem));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if (m_rem != 0u) {
            m = uint(ctz(m_rem));
            m_rem &= (m_rem - 1u);
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m |= (m & 0xFu) << (4u * q);
        if (q < 4u) packed_p.x |= (pr & 0xFFu) << (8u * q);
        else        packed_p.y |= (pr & 0xFFu) << (8u * (q - 4u));
    }
}

template <int Q, uint STEP_C, bool CLAMPED>
inline void mx_w13_union_tg_staged(device const ushort* x,
                                   device const float*  expert_wts,
                                   uint packed_m, uint2 packed_p, uint win_cnt,
                                   device const uchar*  wg,
                                   device const uchar*  wu,
                                   device const uchar*  sgp,
                                   device const uchar*  sup,
                                   device ushort*       mid_out,
                                   threadgroup uint4*   s_buf,
                                   uint H, uint I, uint nc, uint r, uint tid, uint li,
                                   bool r_ok, bool x_a16, bool w_a16, float gate_cap, float up_cap) {
    constexpr uint ROW_STRIDE = STEP_C * 4u;

    float ag[Q];
    float au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f;
        au[q] = 0.0f;
    }

    for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
        const uint blk_u4 = min(STEP_C, nc - c0) * 4u;
        const uint tot_u4 = win_cnt * blk_u4;
        for (uint idx = tid; idx < tot_u4; idx += 128u) {
            const uint q   = idx / blk_u4;
            const uint u4i = idx - q * blk_u4;
            const uint m   = mx_unpack_m8(packed_m, int(q));
            s_buf[q * ROW_STRIDE + u4i] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_ok) {
            const uint blk_c = min(STEP_C, nc - c0);
            for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LG) {
                const uint c   = c0 + c_loc;
                const uint col = c * 32u;
                uint4 wb0, wb1;

                mx_load_w32(wg + col, w_a16, wb0, wb1);
                const uint sg_u8 = uint(sgp[c]);
                const bool nan_g = mx_has_nan32(wb0, wb1);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                    threadgroup const uint4* xp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                    ag[q] = mx_dot32_u4(wb0, wb1, sg_u8, nan_g, xp4[0], xp4[1], xp4[2], xp4[3], ag[q]);
                }

                mx_load_w32(wu + col, w_a16, wb0, wb1);
                const uint su_u8 = uint(sup[c]);
                const bool nan_u = mx_has_nan32(wb0, wb1);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                    threadgroup const uint4* xp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                    au[q] = mx_dot32_u4(wb0, wb1, su_u8, nan_u, xp4[0], xp4[1], xp4[2], xp4[3], au[q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = ag[q], b = au[q];
        a += simd_shuffle_xor(a, 1); b += simd_shuffle_xor(b, 1);
        a += simd_shuffle_xor(a, 2); b += simd_shuffle_xor(b, 2);
        a += simd_shuffle_xor(a, 4); b += simd_shuffle_xor(b, 4);
        ag[q] = a;
        au[q] = b;
    }

    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(mx_unpack_p8(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q], au[q], expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W>
inline void mx_moe_w13_situ_union_impl(device const ushort*     x,
                                       device const float*      expert_wts,
                                       device const uchar*      union_buf,
                                       device const uchar*      w13,
                                       device const uchar*      s13,
                                       device ushort*           mid_out,
                                       threadgroup uint4*       s_buf,
                                       constant MxMoeSimtParams& p,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint r     = tg.y * 16u + sg * 4u + (lane / MX_LG);
    const uint li    = lane % MX_LG;
    const bool r_ok  = (r < I);
    const uint nc    = H / 32u;
    const bool x_a16 = (p.flags & 4u) != 0u;
    const bool w_a16 = (p.flags & 8u) != 0u;
    const ulong rg   = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * (nc * 32ul);
    device const uchar* wu  = w13 + (rg + I) * (nc * 32ul);
    device const uchar* sgp = s13 + rg * nc;
    device const uchar* sup = s13 + (rg + I) * nc;

    while (m_rem != 0u) {
        uint  packed_m;
        uint2 packed_p;
        uint  win_cnt;
        mx_pop_union_window<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            mx_w13_union_tg_staged<1, 72u, false>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if (win_cnt <= 2u) {
            mx_w13_union_tg_staged<2, 40u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            mx_w13_union_tg_staged<4, 24u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                mx_w13_union_tg_staged<4, 32u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            } else {
                mx_w13_union_tg_staged<8, 16u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void mx_moe_w13_situ_union_r4(device const ushort*     x          [[buffer(0)]],
                                     device const float*      expert_wts [[buffer(1)]],
                                     device const uchar*      union_buf  [[buffer(2)]],
                                     device const uchar*      w13        [[buffer(3)]],
                                     device const uchar*      s13        [[buffer(4)]],
                                     device ushort*           mid_out    [[buffer(5)]],
                                     constant MxMoeSimtParams& p         [[buffer(6)]],
                                     uint2 tg    [[threadgroup_position_in_grid]],
                                     uint  tid   [[thread_index_in_threadgroup]],
                                     uint  sg    [[simdgroup_index_in_threadgroup]],
                                     uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384];
    mx_moe_w13_situ_union_impl<4u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void mx_moe_w13_situ_union_r8(device const ushort*     x          [[buffer(0)]],
                                     device const float*      expert_wts [[buffer(1)]],
                                     device const uchar*      union_buf  [[buffer(2)]],
                                     device const uchar*      w13        [[buffer(3)]],
                                     device const uchar*      s13        [[buffer(4)]],
                                     device ushort*           mid_out    [[buffer(5)]],
                                     constant MxMoeSimtParams& p         [[buffer(6)]],
                                     uint2 tg    [[threadgroup_position_in_grid]],
                                     uint  tid   [[thread_index_in_threadgroup]],
                                     uint  sg    [[simdgroup_index_in_threadgroup]],
                                     uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w13_situ_union_impl<8u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void mx_moe_w13_situ_union(device const ushort*     x          [[buffer(0)]],
                                  device const float*      expert_wts [[buffer(1)]],
                                  device const uchar*      union_buf  [[buffer(2)]],
                                  device const uchar*      w13        [[buffer(3)]],
                                  device const uchar*      s13        [[buffer(4)]],
                                  device ushort*           mid_out    [[buffer(5)]],
                                  constant MxMoeSimtParams& p         [[buffer(6)]],
                                  uint2 tg    [[threadgroup_position_in_grid]],
                                  uint  tid   [[thread_index_in_threadgroup]],
                                  uint  sg    [[simdgroup_index_in_threadgroup]],
                                  uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w13_situ_union_impl<8u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// ============================================================================
// 2c. 32-Row Union `w13 + SiTU` (`R = 1..32`, 8-bit `m` + 16-bit `pr`, 0-bit-diff vs R=1):
// ============================================================================
inline uint mx_unpack_m32(uint2 pk, int q) { return (pk[q >> 2] >> (8 * (q & 3))) & 0xFFu; }
inline uint mx_unpack_p32(uint4 pk, int q) { return (pk[q >> 1] >> (16 * (q & 1))) & 0xFFFFu; }

template <uint MAX_W>
inline void mx_pop_union_window32(device const UnionEntry32& ent, thread uint& m_rem, uint topk,
                                  thread uint2& packed_m, thread uint4& packed_p, thread uint& win_cnt) {
    packed_m = uint2(0u);
    packed_p = uint4(0u);
    win_cnt  = 0u;
    const uint m0  = uint(ctz(m_rem));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if (m_rem != 0u) {
            m = uint(ctz(m_rem));
            m_rem &= (m_rem - 1u);
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m[q >> 2] |= (m  & 0xFFu)   << (8u  * (q & 3u));
        packed_p[q >> 1] |= (pr & 0xFFFFu) << (16u * (q & 1u));
    }
}

template <int Q, uint STEP_C, bool CLAMPED>
inline void mx_w13_union32_tg_staged(device const ushort* x,
                                     device const float*  expert_wts,
                                     uint2 packed_m, uint4 packed_p, uint win_cnt,
                                     device const uchar*  wg,
                                     device const uchar*  wu,
                                     device const uchar*  sgp,
                                     device const uchar*  sup,
                                     device ushort*       mid_out,
                                     threadgroup uint4*   s_buf,
                                     uint H, uint I, uint nc, uint r, uint tid, uint li,
                                     bool r_ok, bool x_a16, bool w_a16, float gate_cap, float up_cap) {
    constexpr uint ROW_STRIDE = STEP_C * 4u;

    float ag[Q];
    float au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        ag[q] = 0.0f;
        au[q] = 0.0f;
    }

    for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
        const uint blk_u4 = min(STEP_C, nc - c0) * 4u;
        const uint tot_u4 = win_cnt * blk_u4;
        for (uint idx = tid; idx < tot_u4; idx += 128u) {
            const uint q   = idx / blk_u4;
            const uint u4i = idx - q * blk_u4;
            const uint m   = mx_unpack_m32(packed_m, int(q));
            s_buf[q * ROW_STRIDE + u4i] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_ok) {
            const uint blk_c = min(STEP_C, nc - c0);
            for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LG) {
                const uint c   = c0 + c_loc;
                const uint col = c * 32u;
                uint4 wb0, wb1;

                mx_load_w32(wg + col, w_a16, wb0, wb1);
                const uint sg_u8 = uint(sgp[c]);
                const bool nan_g = mx_has_nan32(wb0, wb1);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                    threadgroup const uint4* xp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                    ag[q] = mx_dot32_u4(wb0, wb1, sg_u8, nan_g, xp4[0], xp4[1], xp4[2], xp4[3], ag[q]);
                }

                mx_load_w32(wu + col, w_a16, wb0, wb1);
                const uint su_u8 = uint(sup[c]);
                const bool nan_u = mx_has_nan32(wb0, wb1);
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < Q; ++q) {
                    const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                    threadgroup const uint4* xp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                    au[q] = mx_dot32_u4(wb0, wb1, su_u8, nan_u, xp4[0], xp4[1], xp4[2], xp4[3], au[q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = ag[q], b = au[q];
        a += simd_shuffle_xor(a, 1); b += simd_shuffle_xor(b, 1);
        a += simd_shuffle_xor(a, 2); b += simd_shuffle_xor(b, 2);
        a += simd_shuffle_xor(a, 4); b += simd_shuffle_xor(b, 4);
        ag[q] = a;
        au[q] = b;
    }

    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                const ulong pi = ulong(mx_unpack_p32(packed_p, q));
                mid_out[pi * I + r] = ink_situ_bf16(ag[q], au[q], expert_wts[pi], gate_cap, up_cap);
            }
        }
    }
}

template <uint MAX_W>
inline void mx_moe_w13_situ_union32_impl(device const ushort*     x,
                                         device const float*      expert_wts,
                                         device const uchar*      union_buf,
                                         device const uchar*      w13,
                                         device const uchar*      s13,
                                         device ushort*           mid_out,
                                         threadgroup uint4*       s_buf,
                                         constant MxMoeSimtParams& p,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry32* entries = (device const UnionEntry32*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry32& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_rem = ent.row_mask & ((p.num_rows >= 32u) ? 0xFFFFFFFFu : ((1u << p.num_rows) - 1u));
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint r     = tg.y * 16u + sg * 4u + (lane / MX_LG);
    const uint li    = lane % MX_LG;
    const bool r_ok  = (r < I);
    const uint nc    = H / 32u;
    const bool x_a16 = (p.flags & 4u) != 0u;
    const bool w_a16 = (p.flags & 8u) != 0u;
    const ulong rg   = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * (nc * 32ul);
    device const uchar* wu  = w13 + (rg + I) * (nc * 32ul);
    device const uchar* sgp = s13 + rg * nc;
    device const uchar* sup = s13 + (rg + I) * nc;

    while (m_rem != 0u) {
        uint2 packed_m;
        uint4 packed_p;
        uint  win_cnt;
        mx_pop_union_window32<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            mx_w13_union32_tg_staged<1, 72u, false>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if (win_cnt <= 2u) {
            mx_w13_union32_tg_staged<2, 40u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            mx_w13_union32_tg_staged<4, 24u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                mx_w13_union32_tg_staged<4, 32u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            } else {
                mx_w13_union32_tg_staged<8, 16u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void mx_moe_w13_situ_union32_r4(device const ushort*     x          [[buffer(0)]],
                                       device const float*      expert_wts [[buffer(1)]],
                                       device const uchar*      union_buf  [[buffer(2)]],
                                       device const uchar*      w13        [[buffer(3)]],
                                       device const uchar*      s13        [[buffer(4)]],
                                       device ushort*           mid_out    [[buffer(5)]],
                                       constant MxMoeSimtParams& p         [[buffer(6)]],
                                       uint2 tg    [[threadgroup_position_in_grid]],
                                       uint  tid   [[thread_index_in_threadgroup]],
                                       uint  sg    [[simdgroup_index_in_threadgroup]],
                                       uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384];
    mx_moe_w13_situ_union32_impl<4u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void mx_moe_w13_situ_union32_r8(device const ushort*     x          [[buffer(0)]],
                                       device const float*      expert_wts [[buffer(1)]],
                                       device const uchar*      union_buf  [[buffer(2)]],
                                       device const uchar*      w13        [[buffer(3)]],
                                       device const uchar*      s13        [[buffer(4)]],
                                       device ushort*           mid_out    [[buffer(5)]],
                                       constant MxMoeSimtParams& p         [[buffer(6)]],
                                       uint2 tg    [[threadgroup_position_in_grid]],
                                       uint  tid   [[thread_index_in_threadgroup]],
                                       uint  sg    [[simdgroup_index_in_threadgroup]],
                                       uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w13_situ_union32_impl<8u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// 2d. 64-Row Union `w13 + SiTU` (`R = 1..64`, 0-bit-diff vs R=1):
struct UnionEntry64 {
    uint  expert_id;
    uint  pad;
    uint  row_mask_lo;
    uint  row_mask_hi;
    uchar slot_for_row[64];
}; // exact 80 bytes (matches `ink_moe_build_union64`)

template <uint MAX_W>
inline void mx_pop_union_window64(device const UnionEntry64& ent, thread uint& m_lo, thread uint& m_hi, uint topk,
                                  thread uint2& packed_m, thread uint4& packed_p, thread uint& win_cnt) {
    packed_m = uint2(0u);
    packed_p = uint4(0u);
    win_cnt  = 0u;
    const uint m0  = (m_lo != 0u) ? uint(ctz(m_lo)) : (32u + uint(ctz(m_hi)));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < MAX_W; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if ((m_lo | m_hi) != 0u) {
            if (m_lo != 0u) { m = uint(ctz(m_lo));       m_lo &= (m_lo - 1u); }
            else            { m = 32u + uint(ctz(m_hi)); m_hi &= (m_hi - 1u); }
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m[q >> 2] |= (m  & 0xFFu)   << (8u  * (q & 3u));
        packed_p[q >> 1] |= (pr & 0xFFFFu) << (16u * (q & 1u));
    }
}

template <uint MAX_W>
inline void mx_moe_w13_situ_union64_impl(device const ushort*     x,
                                         device const float*      expert_wts,
                                         device const uchar*      union_buf,
                                         device const uchar*      w13,
                                         device const uchar*      s13,
                                         device ushort*           mid_out,
                                         threadgroup uint4*       s_buf,
                                         constant MxMoeSimtParams& p,
                                         uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry64* entries = (device const UnionEntry64*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry64& ent = entries[tg.x];
    const uint e  = ent.expert_id;
    const uint R  = min(p.num_rows, 64u);
    const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
    const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
    uint m_lo = ent.row_mask_lo & rmask_lo;
    uint m_hi = ent.row_mask_hi & rmask_hi;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    if ((m_lo | m_hi) == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint r     = tg.y * 16u + sg * 4u + (lane / MX_LG);
    const uint li    = lane % MX_LG;
    const bool r_ok  = (r < I);
    const uint nc    = H / 32u;
    const bool x_a16 = (p.flags & 4u) != 0u;
    const bool w_a16 = (p.flags & 8u) != 0u;
    const ulong rg   = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * (nc * 32ul);
    device const uchar* wu  = w13 + (rg + I) * (nc * 32ul);
    device const uchar* sgp = s13 + rg * nc;
    device const uchar* sup = s13 + (rg + I) * nc;

    while ((m_lo | m_hi) != 0u) {
        uint2 packed_m;
        uint4 packed_p;
        uint  win_cnt;
        mx_pop_union_window64<MAX_W>(ent, m_lo, m_hi, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            mx_w13_union32_tg_staged<1, 72u, false>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if (win_cnt <= 2u) {
            mx_w13_union32_tg_staged<2, 40u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if constexpr (MAX_W <= 4u) {
            mx_w13_union32_tg_staged<4, 24u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            if (win_cnt <= 4u) {
                mx_w13_union32_tg_staged<4, 32u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            } else {
                mx_w13_union32_tg_staged<8, 16u, true>(x, expert_wts, packed_m, packed_p, win_cnt, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
            }
        }
    }
}

kernel void mx_moe_w13_situ_union64_r4(device const ushort*     x          [[buffer(0)]],
                                       device const float*      expert_wts [[buffer(1)]],
                                       device const uchar*      union_buf  [[buffer(2)]],
                                       device const uchar*      w13        [[buffer(3)]],
                                       device const uchar*      s13        [[buffer(4)]],
                                       device ushort*           mid_out    [[buffer(5)]],
                                       constant MxMoeSimtParams& p         [[buffer(6)]],
                                       uint2 tg    [[threadgroup_position_in_grid]],
                                       uint  tid   [[thread_index_in_threadgroup]],
                                       uint  sg    [[simdgroup_index_in_threadgroup]],
                                       uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[384];
    mx_moe_w13_situ_union64_impl<4u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

kernel void mx_moe_w13_situ_union64_r8(device const ushort*     x          [[buffer(0)]],
                                       device const float*      expert_wts [[buffer(1)]],
                                       device const uchar*      union_buf  [[buffer(2)]],
                                       device const uchar*      w13        [[buffer(3)]],
                                       device const uchar*      s13        [[buffer(4)]],
                                       device ushort*           mid_out    [[buffer(5)]],
                                       constant MxMoeSimtParams& p         [[buffer(6)]],
                                       uint2 tg    [[threadgroup_position_in_grid]],
                                       uint  tid   [[thread_index_in_threadgroup]],
                                       uint  sg    [[simdgroup_index_in_threadgroup]],
                                       uint  lane  [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w13_situ_union64_impl<8u>(x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);
}

// ============================================================================
// 3. 100%-Occupancy (`s_buf[256]`, 4.0 KiB, `tg = 64`, <= 40 VGPRs!) Union `w2` + Atomic Combine!
// ============================================================================
template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void mx_w2_union_tg_staged(device const ushort*            mid_in,
                                  uint2                           packed_p,
                                  uint                            win_cnt,
                                  device const uchar*             wr,
                                  device const uchar*             sr,
                                  coherent(device) device ushort* y_pair,
                                  threadgroup uint4*              s_buf,
                                  uint H, uint I, uint nc, uint n, uint tid, uint li,
                                  bool n_ok, bool m_a16, bool w_a16) {
    constexpr uint ROW_STRIDE = STEP_C * 4u;

    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    if constexpr (FULL_ROW) {
        const uint pr0 = mx_unpack_p8(packed_p, 0);
        const uint i8  = nc * 4u;
        for (uint i = tid; i < i8; i += 64u) {
            s_buf[i] = bf_load8(mid_in + ulong(pr0) * I + i * 8u, m_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok) {
            for (uint c = li; c < nc; c += MX_LD) {
                uint4 v0, v1;
                mx_load_w32(wr + c * 32u, w_a16, v0, v1);
                threadgroup const uint4* mp4 = s_buf + 4u * c;
                acc[0] = mx_dot32_u4(v0, v1, uint(sr[c]), mx_has_nan32(v0, v1), mp4[0], mp4[1], mp4[2], mp4[3], acc[0]);
            }
        }
    } else {
        for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint blk_u4 = min(STEP_C, nc - c0) * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 64u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint pr  = mx_unpack_p8(packed_p, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                const uint blk_c = min(STEP_C, nc - c0);
                for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LD) {
                    const uint c = c0 + c_loc;
                    uint4 v0, v1;
                    mx_load_w32(wr + c * 32u, w_a16, v0, v1);
                    const uint s_u8    = uint(sr[c]);
                    const bool has_nan = mx_has_nan32(v0, v1);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* mp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        acc[q] = mx_dot32_u4(v0, v1, s_u8, has_nan, mp4[0], mp4[1], mp4[2], mp4[3], acc[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!n_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = acc[q];
        a += simd_shuffle_xor(a, 1);
        a += simd_shuffle_xor(a, 2);
        acc[q] = a;
    }

    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                y_pair[ulong(mx_unpack_p8(packed_p, q)) * H + n] = f2bf(acc[q]);
            }
        }
    }
}

template <uint MAX_W>
inline void mx_moe_w2_union_impl(device const ushort*            mid_in,
                                 device const uchar*             union_buf,
                                 device const uchar*             w2,
                                 device const uchar*             s2,
                                 coherent(device) device ushort* y_pair,
                                 device atomic_uint*             tile_ctr,
                                 device const int*               expert_ids,
                                 device ushort*                  out_moe,
                                 device const ushort*            sconv_w,
                                 device ushort*                  conv_ring,
                                 device const ushort*            attn_out,
                                 device ushort*                  blocks,
                                 device ushort*                  partial,
                                 constant MxMoeSimtParams&       p,
                                 threadgroup uint*               s_last,
                                 threadgroup uint4*              s_buf,
                                 uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint n     = tg.y * 16u + sg * 8u + (lane / MX_LD);
    const uint li    = lane % MX_LD;

    if (tg.x < u_cnt && tg.y * 16u < H) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 16u) ? 0xFFFFu : ((1u << p.num_rows) - 1u));

        if (m_rem != 0u && e < p.num_experts) {
            const bool n_ok  = (n < H);
            const uint nc    = I / 32u;
            const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool w_a16 = (p.flags & 8u) != 0u;
            const ulong rn   = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;

            while (m_rem != 0u) {
                uint  packed_m;
                uint2 packed_p;
                uint  win_cnt;
                mx_pop_union_window<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u && nc * 4u <= 256u) {
                    mx_w2_union_tg_staged<1, 64u, true, false>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (win_cnt <= 2u) {
                    mx_w2_union_tg_staged<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else if constexpr (MAX_W <= 4u) {
                    mx_w2_union_tg_staged<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else {
                    if (win_cnt <= 4u) {
                        mx_w2_union_tg_staged<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    } else {
                        mx_w2_union_tg_staged<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 512 B <= `s_buf`!
    const uint R     = min(p.num_rows, 16u);
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 4u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[16];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            mx_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                      (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                      sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void mx_moe_w2_union_r4(device const ushort*            mid_in     [[buffer(0)]],
                               device const uchar*             union_buf  [[buffer(1)]],
                               device const uchar*             w2         [[buffer(2)]],
                               device const uchar*             s2         [[buffer(3)]],
                               coherent(device) device ushort* y_pair     [[buffer(4)]],
                               device atomic_uint*             tile_ctr   [[buffer(5)]],
                               device const int*               expert_ids [[buffer(6)]],
                               device ushort*                  out_moe    [[buffer(7)]],
                               device const ushort*            sconv_w    [[buffer(8)]],
                               device ushort*                  conv_ring  [[buffer(9)]],
                               device const ushort*            attn_out   [[buffer(10)]],
                               device ushort*                  blocks     [[buffer(11)]],
                               device ushort*                  partial    [[buffer(12)]],
                               constant MxMoeSimtParams&       p          [[buffer(13)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint  tid  [[thread_index_in_threadgroup]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384];
    mx_moe_w2_union_impl<4u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             &s_last, s_buf, tg, tid, sg, lane);
}

kernel void mx_moe_w2_union_r8(device const ushort*            mid_in     [[buffer(0)]],
                               device const uchar*             union_buf  [[buffer(1)]],
                               device const uchar*             w2         [[buffer(2)]],
                               device const uchar*             s2         [[buffer(3)]],
                               coherent(device) device ushort* y_pair     [[buffer(4)]],
                               device atomic_uint*             tile_ctr   [[buffer(5)]],
                               device const int*               expert_ids [[buffer(6)]],
                               device ushort*                  out_moe    [[buffer(7)]],
                               device const ushort*            sconv_w    [[buffer(8)]],
                               device ushort*                  conv_ring  [[buffer(9)]],
                               device const ushort*            attn_out   [[buffer(10)]],
                               device ushort*                  blocks     [[buffer(11)]],
                               device ushort*                  partial    [[buffer(12)]],
                               constant MxMoeSimtParams&       p          [[buffer(13)]],
                               uint2 tg   [[threadgroup_position_in_grid]],
                               uint  tid  [[thread_index_in_threadgroup]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w2_union_impl<8u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

kernel void mx_moe_w2_union(device const ushort*            mid_in     [[buffer(0)]],
                            device const uchar*             union_buf  [[buffer(1)]],
                            device const uchar*             w2         [[buffer(2)]],
                            device const uchar*             s2         [[buffer(3)]],
                            coherent(device) device ushort* y_pair     [[buffer(4)]],
                            device atomic_uint*             tile_ctr   [[buffer(5)]],
                            device const int*               expert_ids [[buffer(6)]],
                            device ushort*                  out_moe    [[buffer(7)]],
                            device const ushort*            sconv_w    [[buffer(8)]],
                            device ushort*                  conv_ring  [[buffer(9)]],
                            device const ushort*            attn_out   [[buffer(10)]],
                            device ushort*                  blocks     [[buffer(11)]],
                            device ushort*                  partial    [[buffer(12)]],
                            constant MxMoeSimtParams&       p          [[buffer(13)]],
                            uint2 tg   [[threadgroup_position_in_grid]],
                            uint  tid  [[thread_index_in_threadgroup]],
                            uint  sg   [[simdgroup_index_in_threadgroup]],
                            uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w2_union_impl<8u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                             out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                             ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// ============================================================================
// 3b. 32-Row Union `w2` + Self-Resetting Last-TG Combine & Optional TAIL=1 (`R = 1..32`):
// ============================================================================
template <int Q, uint STEP_C, bool FULL_ROW, bool CLAMPED>
inline void mx_w2_union32_tg_staged(device const ushort*            mid_in,
                                    uint4                           packed_p,
                                    uint                            win_cnt,
                                    device const uchar*             wr,
                                    device const uchar*             sr,
                                    coherent(device) device ushort* y_pair,
                                    threadgroup uint4*              s_buf,
                                    uint H, uint I, uint nc, uint n, uint tid, uint li,
                                    bool n_ok, bool m_a16, bool w_a16) {
    constexpr uint ROW_STRIDE = STEP_C * 4u;

    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    if constexpr (FULL_ROW) {
        const uint pr0 = mx_unpack_p32(packed_p, 0);
        const uint i8  = nc * 4u;
        for (uint i = tid; i < i8; i += 64u) {
            s_buf[i] = bf_load8(mid_in + ulong(pr0) * I + i * 8u, m_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok) {
            for (uint c = li; c < nc; c += MX_LD) {
                uint4 v0, v1;
                mx_load_w32(wr + c * 32u, w_a16, v0, v1);
                threadgroup const uint4* mp4 = s_buf + 4u * c;
                acc[0] = mx_dot32_u4(v0, v1, uint(sr[c]), mx_has_nan32(v0, v1), mp4[0], mp4[1], mp4[2], mp4[3], acc[0]);
            }
        }
    } else {
        for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
            const uint blk_u4 = min(STEP_C, nc - c0) * 4u;
            const uint tot_u4 = win_cnt * blk_u4;
            for (uint idx = tid; idx < tot_u4; idx += 64u) {
                const uint q   = idx / blk_u4;
                const uint u4i = idx - q * blk_u4;
                const uint pr  = mx_unpack_p32(packed_p, int(q));
                s_buf[q * ROW_STRIDE + u4i] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                const uint blk_c = min(STEP_C, nc - c0);
                for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LD) {
                    const uint c = c0 + c_loc;
                    uint4 v0, v1;
                    mx_load_w32(wr + c * 32u, w_a16, v0, v1);
                    const uint s_u8    = uint(sr[c]);
                    const bool has_nan = mx_has_nan32(v0, v1);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < Q; ++q) {
                        const uint qs = CLAMPED ? min(uint(q), win_cnt - 1u) : uint(q);
                        threadgroup const uint4* mp4 = s_buf + qs * ROW_STRIDE + 4u * c_loc;
                        acc[q] = mx_dot32_u4(v0, v1, s_u8, has_nan, mp4[0], mp4[1], mp4[2], mp4[3], acc[q]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!n_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = acc[q];
        a += simd_shuffle_xor(a, 1);
        a += simd_shuffle_xor(a, 2);
        acc[q] = a;
    }

    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            if (!CLAMPED || uint(q) < win_cnt) {
                y_pair[ulong(mx_unpack_p32(packed_p, q)) * H + n] = f2bf(acc[q]);
            }
        }
    }
}

template <uint MAX_W>
inline void mx_moe_w2_union32_impl(device const ushort*            mid_in,
                                   device const uchar*             union_buf,
                                   device const uchar*             w2,
                                   device const uchar*             s2,
                                   coherent(device) device ushort* y_pair,
                                   device atomic_uint*             tile_ctr,
                                   device const int*               expert_ids,
                                   device ushort*                  out_moe,
                                   device const ushort*            sconv_w,
                                   device ushort*                  conv_ring,
                                   device const ushort*            attn_out,
                                   device ushort*                  blocks,
                                   device ushort*                  partial,
                                   constant MxMoeSimtParams&       p,
                                   threadgroup uint*               s_last,
                                   threadgroup uint4*              s_buf,
                                   uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint n     = tg.y * 16u + sg * 8u + (lane / MX_LD);
    const uint li    = lane % MX_LD;

    if (tg.x < u_cnt && tg.y * 16u < H) {
        device const UnionEntry32* entries = (device const UnionEntry32*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry32& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_rem = ent.row_mask & ((p.num_rows >= 32u) ? 0xFFFFFFFFu : ((1u << p.num_rows) - 1u));

        if (m_rem != 0u && e < p.num_experts) {
            const bool n_ok  = (n < H);
            const uint nc    = I / 32u;
            const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool w_a16 = (p.flags & 8u) != 0u;
            const ulong rn   = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;

            while (m_rem != 0u) {
                uint2 packed_m;
                uint4 packed_p;
                uint  win_cnt;
                mx_pop_union_window32<MAX_W>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u && nc * 4u <= 256u) {
                    mx_w2_union32_tg_staged<1, 64u, true, false>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (win_cnt <= 2u) {
                    mx_w2_union32_tg_staged<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else if constexpr (MAX_W <= 4u) {
                    mx_w2_union32_tg_staged<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else {
                    if (win_cnt <= 4u) {
                        mx_w2_union32_tg_staged<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    } else {
                        mx_w2_union32_tg_staged<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 1,024 B (R<=32) << s_buf!
    const uint R     = min(p.num_rows, 32u);
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 4u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[32];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            mx_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                      (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                      sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void mx_moe_w2_union32_r4(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 coherent(device) device ushort* y_pair     [[buffer(4)]],
                                 device atomic_uint*             tile_ctr   [[buffer(5)]],
                                 device const int*               expert_ids [[buffer(6)]],
                                 device ushort*                  out_moe    [[buffer(7)]],
                                 device const ushort*            sconv_w    [[buffer(8)]],
                                 device ushort*                  conv_ring  [[buffer(9)]],
                                 device const ushort*            attn_out   [[buffer(10)]],
                                 device ushort*                  blocks     [[buffer(11)]],
                                 device ushort*                  partial    [[buffer(12)]],
                                 constant MxMoeSimtParams&       p          [[buffer(13)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384];
    mx_moe_w2_union32_impl<4u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               &s_last, s_buf, tg, tid, sg, lane);
}

kernel void mx_moe_w2_union32_r8(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 coherent(device) device ushort* y_pair     [[buffer(4)]],
                                 device atomic_uint*             tile_ctr   [[buffer(5)]],
                                 device const int*               expert_ids [[buffer(6)]],
                                 device ushort*                  out_moe    [[buffer(7)]],
                                 device const ushort*            sconv_w    [[buffer(8)]],
                                 device ushort*                  conv_ring  [[buffer(9)]],
                                 device const ushort*            attn_out   [[buffer(10)]],
                                 device ushort*                  blocks     [[buffer(11)]],
                                 device ushort*                  partial    [[buffer(12)]],
                                 constant MxMoeSimtParams&       p          [[buffer(13)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w2_union32_impl<8u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// 3c. 64-Row Union `w2` + Self-Resetting Last-TG Combine & Optional TAIL=1 (`R = 1..64`):
template <uint MAX_W>
inline void mx_moe_w2_union64_impl(device const ushort*            mid_in,
                                   device const uchar*             union_buf,
                                   device const uchar*             w2,
                                   device const uchar*             s2,
                                   coherent(device) device ushort* y_pair,
                                   device atomic_uint*             tile_ctr,
                                   device const int*               expert_ids,
                                   device ushort*                  out_moe,
                                   device const ushort*            sconv_w,
                                   device ushort*                  conv_ring,
                                   device const ushort*            attn_out,
                                   device ushort*                  blocks,
                                   device ushort*                  partial,
                                   constant MxMoeSimtParams&       p,
                                   threadgroup uint*               s_last,
                                   threadgroup uint4*              s_buf,
                                   uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint R     = min(p.num_rows, 64u);
    const uint n     = tg.y * 16u + sg * 8u + (lane / MX_LD);
    const uint li    = lane % MX_LD;

    if (tg.x < u_cnt && tg.y * 16u < H) {
        device const UnionEntry64* entries = (device const UnionEntry64*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry64& ent = entries[tg.x];
        const uint e = ent.expert_id;
        const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
        const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
        uint m_lo = ent.row_mask_lo & rmask_lo;
        uint m_hi = ent.row_mask_hi & rmask_hi;

        if ((m_lo | m_hi) != 0u && e < p.num_experts) {
            const bool n_ok  = (n < H);
            const uint nc    = I / 32u;
            const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool w_a16 = (p.flags & 8u) != 0u;
            const ulong rn   = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;

            while ((m_lo | m_hi) != 0u) {
                uint2 packed_m;
                uint4 packed_p;
                uint  win_cnt;
                mx_pop_union_window64<MAX_W>(ent, m_lo, m_hi, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u && nc * 4u <= 256u) {
                    mx_w2_union32_tg_staged<1, 64u, true, false>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                } else if (win_cnt <= 2u) {
                    mx_w2_union32_tg_staged<2, 40u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else if constexpr (MAX_W <= 4u) {
                    mx_w2_union32_tg_staged<4, 24u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else {
                    if (win_cnt <= 4u) {
                        mx_w2_union32_tg_staged<4, 32u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    } else {
                        mx_w2_union32_tg_staged<8, 16u, false, true>(mid_in, packed_p, win_cnt, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                    }
                }
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // 2,048 B (R<=64) << s_buf!
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 4u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[64];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            mx_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                      (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                      sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void mx_moe_w2_union64_r4(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 coherent(device) device ushort* y_pair     [[buffer(4)]],
                                 device atomic_uint*             tile_ctr   [[buffer(5)]],
                                 device const int*               expert_ids [[buffer(6)]],
                                 device ushort*                  out_moe    [[buffer(7)]],
                                 device const ushort*            sconv_w    [[buffer(8)]],
                                 device ushort*                  conv_ring  [[buffer(9)]],
                                 device const ushort*            attn_out   [[buffer(10)]],
                                 device ushort*                  blocks     [[buffer(11)]],
                                 device ushort*                  partial    [[buffer(12)]],
                                 constant MxMoeSimtParams&       p          [[buffer(13)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup uint4 s_buf[384];
    mx_moe_w2_union64_impl<4u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               &s_last, s_buf, tg, tid, sg, lane);
}

kernel void mx_moe_w2_union64_r8(device const ushort*            mid_in     [[buffer(0)]],
                                 device const uchar*             union_buf  [[buffer(1)]],
                                 device const uchar*             w2         [[buffer(2)]],
                                 device const uchar*             s2         [[buffer(3)]],
                                 coherent(device) device ushort* y_pair     [[buffer(4)]],
                                 device atomic_uint*             tile_ctr   [[buffer(5)]],
                                 device const int*               expert_ids [[buffer(6)]],
                                 device ushort*                  out_moe    [[buffer(7)]],
                                 device const ushort*            sconv_w    [[buffer(8)]],
                                 device ushort*                  conv_ring  [[buffer(9)]],
                                 device const ushort*            attn_out   [[buffer(10)]],
                                 device ushort*                  blocks     [[buffer(11)]],
                                 device ushort*                  partial    [[buffer(12)]],
                                 constant MxMoeSimtParams&       p          [[buffer(13)]],
                                 uint2 tg   [[threadgroup_position_in_grid]],
                                 uint  tid  [[thread_index_in_threadgroup]],
                                 uint  sg   [[simdgroup_index_in_threadgroup]],
                                 uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_buf[512];
    mx_moe_w2_union64_impl<8u>(mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids,
                               out_moe, sconv_w, conv_ring, attn_out, blocks, partial, p,
                               ((threadgroup uint*)s_buf) + (512u * 4u - 1u), s_buf, tg, tid, sg, lane);
}

// ============================================================================
// 3d. v0.9.0 Goldmine 3b: Strict 0-Bit-Diff Hoisted-Unpack + 1-Step-Prefetch
//     4 KiB (`s_buf[256]`, 8 TGs/core!) MXFP8 Union `w13 + SiTU` & `w2` (`R = 2..32`):
//     - `win_cnt == 1`: ZERO barriers, ZERO TG SRAM, 1-step weight prefetch, single `x` unpack across `(wg, wu)`!
//     - `win_cnt == 2, 3, 4`: exact `Q` specialization (no wasted 4th row on `win_cnt == 3`!),
//       FP8 weights unpacked ONCE across all `Q` rows (-75% FP8 unpack at Q=4), `s_buf` read & BF16-unpacked
//       ONCE across BOTH `wg` and `wu` (-50% TG reads & BF16 unpacks!), power-of-2 shifts, 1-step weight prefetch!
//     - Identical `float4` FMA order to `mx_dot32_u4` -> GUARANTEED 0-bit-diff vs `R = 1`!
// ============================================================================
template <typename ENTRY_T>
inline void mx_pop_union_window_opt4(device const ENTRY_T& ent, thread uint& m_rem, uint topk,
                                     thread uint& packed_m, thread uint2& packed_p, thread uint& win_cnt) {
    packed_m = 0u;
    packed_p = uint2(0u);
    win_cnt  = 0u;
    const uint m0  = uint(ctz(m_rem));
    const uint pr0 = m0 * topk + uint(ent.slot_for_row[m0]);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < 4u; ++q) {
        uint m  = m0;
        uint pr = pr0;
        if (m_rem != 0u) {
            m = uint(ctz(m_rem));
            m_rem &= (m_rem - 1u);
            pr = m * topk + uint(ent.slot_for_row[m]);
            ++win_cnt;
        }
        packed_m |= (m & 0xFFu) << (8u * q);
        packed_p[q >> 1] |= (pr & 0xFFFFu) << (16u * (q & 1u));
    }
}

inline uint mx_opt_m4(uint pk, int q)  { return (pk >> (8 * q)) & 0xFFu; }
inline uint mx_opt_p4(uint2 pk, int q) { return (pk[q >> 1] >> (16 * (q & 1))) & 0xFFFFu; }

inline void mx_dot32_pair_u4_q1(uint4 wg0, uint4 wg1, uint sg_u8, bool nan_g,
                                uint4 wu0, uint4 wu1, uint su_u8, bool nan_u,
                                uint4 x0, uint4 x1, uint4 x2, uint4 x3,
                                thread float& ag, thread float& au) {
    float4 g0, g1, u0, u1, ha0, ha1;
    mx_bf_unpack8_f4(x0, ha0, ha1);
    mx_unpack8_f4(wg0.xy, g0, g1); float4 pg = fma(g1, ha1, g0 * ha0);
    mx_unpack8_f4(wu0.xy, u0, u1); float4 pu = fma(u1, ha1, u0 * ha0);

    mx_bf_unpack8_f4(x1, ha0, ha1);
    mx_unpack8_f4(wg0.zw, g0, g1); pg = fma(g1, ha1, fma(g0, ha0, pg));
    mx_unpack8_f4(wu0.zw, u0, u1); pu = fma(u1, ha1, fma(u0, ha0, pu));

    mx_bf_unpack8_f4(x2, ha0, ha1);
    mx_unpack8_f4(wg1.xy, g0, g1); pg = fma(g1, ha1, fma(g0, ha0, pg));
    mx_unpack8_f4(wu1.xy, u0, u1); pu = fma(u1, ha1, fma(u0, ha0, pu));

    mx_bf_unpack8_f4(x3, ha0, ha1);
    mx_unpack8_f4(wg1.zw, g0, g1); pg = fma(g1, ha1, fma(g0, ha0, pg));
    mx_unpack8_f4(wu1.zw, u0, u1); pu = fma(u1, ha1, fma(u0, ha0, pu));

    ag = mx_apply_ue8m0_fma((pg.x + pg.y) + (pg.z + pg.w), sg_u8, nan_g, ag);
    au = mx_apply_ue8m0_fma((pu.x + pu.y) + (pu.z + pu.w), su_u8, nan_u, au);
}

template <int Q, uint ROW_STRIDE>
inline void mx_dot32_pair_hoisted(uint4 wg0, uint4 wg1, uint sg_u8, bool nan_g,
                                  uint4 wu0, uint4 wu1, uint su_u8, bool nan_u,
                                  threadgroup const uint4* s_buf, uint c_loc,
                                  thread float (&ag)[Q], thread float (&au)[Q]) {
    float4 pg[Q], pu[Q];
    float4 g0, g1, u0, u1, ha0, ha1;

    mx_unpack8_f4(wg0.xy, g0, g1);
    mx_unpack8_f4(wu0.xy, u0, u1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 0u], ha0, ha1);
        pg[q] = fma(g1, ha1, g0 * ha0);
        pu[q] = fma(u1, ha1, u0 * ha0);
    }

    mx_unpack8_f4(wg0.zw, g0, g1);
    mx_unpack8_f4(wu0.zw, u0, u1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 1u], ha0, ha1);
        pg[q] = fma(g1, ha1, fma(g0, ha0, pg[q]));
        pu[q] = fma(u1, ha1, fma(u0, ha0, pu[q]));
    }

    mx_unpack8_f4(wg1.xy, g0, g1);
    mx_unpack8_f4(wu1.xy, u0, u1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 2u], ha0, ha1);
        pg[q] = fma(g1, ha1, fma(g0, ha0, pg[q]));
        pu[q] = fma(u1, ha1, fma(u0, ha0, pu[q]));
    }

    mx_unpack8_f4(wg1.zw, g0, g1);
    mx_unpack8_f4(wu1.zw, u0, u1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 3u], ha0, ha1);
        pg[q] = fma(g1, ha1, fma(g0, ha0, pg[q]));
        pu[q] = fma(u1, ha1, fma(u0, ha0, pu[q]));
        ag[q] = mx_apply_ue8m0_fma((pg[q].x + pg[q].y) + (pg[q].z + pg[q].w), sg_u8, nan_g, ag[q]);
        au[q] = mx_apply_ue8m0_fma((pu[q].x + pu[q].y) + (pu[q].z + pu[q].w), su_u8, nan_u, au[q]);
    }
}

template <int Q, uint ROW_STRIDE>
inline void mx_dot32_single_hoisted(uint4 v0, uint4 v1, uint s_u8, bool has_nan,
                                    threadgroup const uint4* s_buf, uint c_loc,
                                    thread float (&acc)[Q]) {
    float4 pv[Q];
    float4 w0, w1, ha0, ha1;

    mx_unpack8_f4(v0.xy, w0, w1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 0u], ha0, ha1);
        pv[q] = fma(w1, ha1, w0 * ha0);
    }

    mx_unpack8_f4(v0.zw, w0, w1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 1u], ha0, ha1);
        pv[q] = fma(w1, ha1, fma(w0, ha0, pv[q]));
    }

    mx_unpack8_f4(v1.xy, w0, w1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 2u], ha0, ha1);
        pv[q] = fma(w1, ha1, fma(w0, ha0, pv[q]));
    }

    mx_unpack8_f4(v1.zw, w0, w1);
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        mx_bf_unpack8_f4(s_buf[uint(q) * ROW_STRIDE + 4u * c_loc + 3u], ha0, ha1);
        pv[q] = fma(w1, ha1, fma(w0, ha0, pv[q]));
        acc[q] = mx_apply_ue8m0_fma((pv[q].x + pv[q].y) + (pv[q].z + pv[q].w), s_u8, has_nan, acc[q]);
    }
}

inline void mx_w13_union_opt_direct1(device const ushort* x,
                                     device const float*  expert_wts,
                                     uint m0, uint pr0,
                                     device const uchar*  wg,
                                     device const uchar*  wu,
                                     device const uchar*  sgp,
                                     device const uchar*  sup,
                                     device ushort*       mid_out,
                                     uint H, uint I, uint nc, uint r, uint li,
                                     bool r_ok, bool x_a16, bool w_a16, float gate_cap, float up_cap) {
    if (!r_ok) return;
    device const ushort* xm = x + ulong(m0) * H;
    float ag = 0.0f, au = 0.0f;
    if (li < nc) {
        uint4 wg0, wg1, wu0, wu1;
        mx_load_w32(wg + li * 32u, w_a16, wg0, wg1);
        mx_load_w32(wu + li * 32u, w_a16, wu0, wu1);
        uint sgb = uint(sgp[li]);
        uint sub = uint(sup[li]);
        for (uint c = li; c < nc; c += MX_LG) {
            const uint cn = c + MX_LG;
            uint4 wg0_n = uint4(0u), wg1_n = uint4(0u), wu0_n = uint4(0u), wu1_n = uint4(0u);
            uint  sgb_n = 0u, sub_n = 0u;
            if (cn < nc) {
                mx_load_w32(wg + cn * 32u, w_a16, wg0_n, wg1_n);
                mx_load_w32(wu + cn * 32u, w_a16, wu0_n, wu1_n);
                sgb_n = uint(sgp[cn]);
                sub_n = uint(sup[cn]);
            }
            uint4 x0, x1, x2, x3;
            mx_load_x32_u4(xm, c, x_a16, x0, x1, x2, x3);
            mx_dot32_pair_u4_q1(wg0, wg1, sgb, mx_has_nan32(wg0, wg1),
                                wu0, wu1, sub, mx_has_nan32(wu0, wu1),
                                x0, x1, x2, x3, ag, au);
            wg0 = wg0_n; wg1 = wg1_n; wu0 = wu0_n; wu1 = wu1_n; sgb = sgb_n; sub = sub_n;
        }
    }
    ag += simd_shuffle_xor(ag, 1); au += simd_shuffle_xor(au, 1);
    ag += simd_shuffle_xor(ag, 2); au += simd_shuffle_xor(au, 2);
    ag += simd_shuffle_xor(ag, 4); au += simd_shuffle_xor(au, 4);
    if (li == 0u) {
        mid_out[ulong(pr0) * I + r] = ink_situ_bf16(ag, au, expert_wts[pr0], gate_cap, up_cap);
    }
}

template <int Q, uint STEP_C>
inline void mx_w13_union_opt_staged(device const ushort* x,
                                    device const float*  expert_wts,
                                    uint packed_m, uint2 packed_p,
                                    device const uchar*  wg,
                                    device const uchar*  wu,
                                    device const uchar*  sgp,
                                    device const uchar*  sup,
                                    device ushort*       mid_out,
                                    threadgroup uint4*   s_buf,
                                    uint H, uint I, uint nc, uint r, uint tid, uint li,
                                    bool r_ok, bool x_a16, bool w_a16, float gate_cap, float up_cap) {
    constexpr uint ROW_STRIDE = STEP_C * 4u; // 128 (Q=2) or 64 (Q=3,4)
    constexpr uint SHIFT      = (ROW_STRIDE == 128u) ? 7u : 6u;
    constexpr uint MASK       = ROW_STRIDE - 1u;

    float ag[Q], au[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) { ag[q] = 0.0f; au[q] = 0.0f; }

    for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, nc - c0);
        const uint blk_u4 = blk_c * 4u;
        const uint tot_s  = uint(Q) * ROW_STRIDE;
        for (uint idx = tid; idx < tot_s; idx += 128u) {
            const uint q   = idx >> SHIFT;
            const uint u4i = idx & MASK;
            if (u4i < blk_u4) {
                const uint m = mx_opt_m4(packed_m, int(q));
                s_buf[idx] = bf_load8(x + ulong(m) * H + (c0 * 4u + u4i) * 8u, x_a16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_ok && li < blk_c) {
            uint4 wg0, wg1, wu0, wu1;
            const uint c_init = c0 + li;
            mx_load_w32(wg + c_init * 32u, w_a16, wg0, wg1);
            mx_load_w32(wu + c_init * 32u, w_a16, wu0, wu1);
            uint sgb = uint(sgp[c_init]);
            uint sub = uint(sup[c_init]);
            for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LG) {
                const uint cl_n = c_loc + MX_LG;
                uint4 wg0_n = uint4(0u), wg1_n = uint4(0u), wu0_n = uint4(0u), wu1_n = uint4(0u);
                uint  sgb_n = 0u, sub_n = 0u;
                if (cl_n < blk_c) {
                    const uint cn = c0 + cl_n;
                    mx_load_w32(wg + cn * 32u, w_a16, wg0_n, wg1_n);
                    mx_load_w32(wu + cn * 32u, w_a16, wu0_n, wu1_n);
                    sgb_n = uint(sgp[cn]);
                    sub_n = uint(sup[cn]);
                }
                mx_dot32_pair_hoisted<Q, ROW_STRIDE>(wg0, wg1, sgb, mx_has_nan32(wg0, wg1),
                                                     wu0, wu1, sub, mx_has_nan32(wu0, wu1),
                                                     s_buf, c_loc, ag, au);
                wg0 = wg0_n; wg1 = wg1_n; wu0 = wu0_n; wu1 = wu1_n; sgb = sgb_n; sub = sub_n;
            }
        }
        if (c0 + STEP_C < nc) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = ag[q], b = au[q];
        a += simd_shuffle_xor(a, 1); b += simd_shuffle_xor(b, 1);
        a += simd_shuffle_xor(a, 2); b += simd_shuffle_xor(b, 2);
        a += simd_shuffle_xor(a, 4); b += simd_shuffle_xor(b, 4);
        ag[q] = a;
        au[q] = b;
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            const ulong pi = ulong(mx_opt_p4(packed_p, q));
            mid_out[pi * I + r] = ink_situ_bf16(ag[q], au[q], expert_wts[pi], gate_cap, up_cap);
        }
    }
}

template <typename ENTRY_T, uint MAX_R>
inline void mx_moe_w13_situ_union_opt_impl(device const ushort*     x,
                                           device const float*      expert_wts,
                                           device const uchar*      union_buf,
                                           device const uchar*      w13,
                                           device const uchar*      s13,
                                           device ushort*           mid_out,
                                           threadgroup uint4*       s_buf,
                                           constant MxMoeSimtParams& p,
                                           uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
    device const ENTRY_T& ent = entries[tg.x];
    const uint e = ent.expert_id;
    const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
    uint m_rem = ent.row_mask & ((p.num_rows >= MAX_R) ? full_rmask : ((1u << p.num_rows) - 1u));
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (m_rem == 0u || e >= p.num_experts || tg.y * 16u >= I) return;

    const uint r     = tg.y * 16u + sg * 4u + (lane / MX_LG);
    const uint li    = lane % MX_LG;
    const bool r_ok  = (r < I);
    const uint nc    = H / 32u;
    const bool x_a16 = (p.flags & 4u) != 0u;
    const bool w_a16 = (p.flags & 8u) != 0u;
    const ulong rg   = ulong(e) * 2ul * I + min(r, I - 1u);
    device const uchar* wg  = w13 + rg * (nc * 32ul);
    device const uchar* wu  = w13 + (rg + I) * (nc * 32ul);
    device const uchar* sgp = s13 + rg * nc;
    device const uchar* sup = s13 + (rg + I) * nc;

    while (m_rem != 0u) {
        uint  packed_m;
        uint2 packed_p;
        uint  win_cnt;
        mx_pop_union_window_opt4<ENTRY_T>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);

        if (win_cnt == 1u) {
            mx_w13_union_opt_direct1(x, expert_wts, mx_opt_m4(packed_m, 0), mx_opt_p4(packed_p, 0),
                                     wg, wu, sgp, sup, mid_out, H, I, nc, r, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if (win_cnt == 2u) {
            mx_w13_union_opt_staged<2, 32u>(x, expert_wts, packed_m, packed_p, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else if (win_cnt == 3u) {
            mx_w13_union_opt_staged<3, 16u>(x, expert_wts, packed_m, packed_p, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        } else {
            mx_w13_union_opt_staged<4, 16u>(x, expert_wts, packed_m, packed_p, wg, wu, sgp, sup, mid_out, s_buf, H, I, nc, r, tid, li, r_ok, x_a16, w_a16, p.gate_cap, p.up_cap);
        }
        if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void mx_w2_union_opt_direct1(device const ushort*            mid_in,
                                    uint pr0,
                                    device const uchar*             wr,
                                    device const uchar*             sr,
                                    coherent(device) device ushort* y_pair,
                                    uint H, uint I, uint nc, uint n, uint li,
                                    bool n_ok, bool m_a16, bool w_a16) {
    if (!n_ok) return;
    device const ushort* mr = mid_in + ulong(pr0) * I;
    float acc = 0.0f;
    if (li < nc) {
        uint4 v0, v1;
        mx_load_w32(wr + li * 32u, w_a16, v0, v1);
        uint sb = uint(sr[li]);
        for (uint c = li; c < nc; c += MX_LD) {
            const uint cn = c + MX_LD;
            uint4 v0_n = uint4(0u), v1_n = uint4(0u);
            uint  sb_n = 0u;
            if (cn < nc) {
                mx_load_w32(wr + cn * 32u, w_a16, v0_n, v1_n);
                sb_n = uint(sr[cn]);
            }
            uint4 m0, m1, m2, m3;
            mx_load_x32_u4(mr, c, m_a16, m0, m1, m2, m3);
            acc = mx_dot32_u4(v0, v1, sb, mx_has_nan32(v0, v1), m0, m1, m2, m3, acc);
            v0 = v0_n; v1 = v1_n; sb = sb_n;
        }
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    if (li == 0u) y_pair[ulong(pr0) * H + n] = f2bf(acc);
}

template <int Q, uint STEP_C>
inline void mx_w2_union_opt_staged(device const ushort*            mid_in,
                                   uint2                           packed_p,
                                   device const uchar*             wr,
                                   device const uchar*             sr,
                                   coherent(device) device ushort* y_pair,
                                   threadgroup uint4*              s_buf,
                                   uint H, uint I, uint nc, uint n, uint tid, uint li,
                                   bool n_ok, bool m_a16, bool w_a16) {
    constexpr uint ROW_STRIDE = STEP_C * 4u; // 128 (Q=2) or 64 (Q=3,4)
    constexpr uint SHIFT      = (ROW_STRIDE == 128u) ? 7u : 6u;
    constexpr uint MASK       = ROW_STRIDE - 1u;

    float acc[Q];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

    for (uint c0 = 0u; c0 < nc; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, nc - c0);
        const uint blk_u4 = blk_c * 4u;
        const uint tot_s  = uint(Q) * ROW_STRIDE;
        for (uint idx = tid; idx < tot_s; idx += 64u) {
            const uint q   = idx >> SHIFT;
            const uint u4i = idx & MASK;
            if (u4i < blk_u4) {
                const uint pr = mx_opt_p4(packed_p, int(q));
                s_buf[idx] = bf_load8(mid_in + ulong(pr) * I + (c0 * 4u + u4i) * 8u, m_a16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok && li < blk_c) {
            uint4 v0, v1;
            const uint c_init = c0 + li;
            mx_load_w32(wr + c_init * 32u, w_a16, v0, v1);
            uint sb = uint(sr[c_init]);
            for (uint c_loc = li; c_loc < blk_c; c_loc += MX_LD) {
                const uint cl_n = c_loc + MX_LD;
                uint4 v0_n = uint4(0u), v1_n = uint4(0u);
                uint  sb_n = 0u;
                if (cl_n < blk_c) {
                    const uint cn = c0 + cl_n;
                    mx_load_w32(wr + cn * 32u, w_a16, v0_n, v1_n);
                    sb_n = uint(sr[cn]);
                }
                mx_dot32_single_hoisted<Q, ROW_STRIDE>(v0, v1, sb, mx_has_nan32(v0, v1), s_buf, c_loc, acc);
                v0 = v0_n; v1 = v1_n; sb = sb_n;
            }
        }
        if (c0 + STEP_C < nc) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!n_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < Q; ++q) {
        float a = acc[q];
        a += simd_shuffle_xor(a, 1);
        a += simd_shuffle_xor(a, 2);
        acc[q] = a;
    }
    if (li == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < Q; ++q) {
            y_pair[ulong(mx_opt_p4(packed_p, q)) * H + n] = f2bf(acc[q]);
        }
    }
}

template <typename ENTRY_T, uint MAX_R>
inline void mx_moe_w2_union_opt_impl(device const ushort*            mid_in,
                                     device const uchar*             union_buf,
                                     device const uchar*             w2,
                                     device const uchar*             s2,
                                     coherent(device) device ushort* y_pair,
                                     device atomic_uint*             tile_ctr,
                                     device const int*               expert_ids,
                                     device ushort*                  out_moe,
                                     device const ushort*            sconv_w,
                                     device ushort*                  conv_ring,
                                     device const ushort*            attn_out,
                                     device ushort*                  blocks,
                                     device ushort*                  partial,
                                     constant MxMoeSimtParams&       p,
                                     threadgroup uint*               s_last,
                                     threadgroup uint4*              s_buf,
                                     uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_cnt = hdr->u_count;
    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint n     = tg.y * 16u + sg * 8u + (lane / MX_LD);
    const uint li    = lane % MX_LD;

    if (tg.x < u_cnt && tg.y * 16u < H) {
        device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
        device const ENTRY_T& ent = entries[tg.x];
        const uint e = ent.expert_id;
        const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
        uint m_rem = ent.row_mask & ((p.num_rows >= MAX_R) ? full_rmask : ((1u << p.num_rows) - 1u));

        if (m_rem != 0u && e < p.num_experts) {
            const bool n_ok  = (n < H);
            const uint nc    = I / 32u;
            const bool m_a16 = ((p.flags & 4u) != 0u) && ((I & 7u) == 0u);
            const bool w_a16 = (p.flags & 8u) != 0u;
            const ulong rn   = ulong(e) * H + min(n, H - 1u);
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;

            while (m_rem != 0u) {
                uint  packed_m;
                uint2 packed_p;
                uint  win_cnt;
                mx_pop_union_window_opt4<ENTRY_T>(ent, m_rem, p.topk, packed_m, packed_p, win_cnt);
                (void)packed_m;

                if (win_cnt == 1u) {
                    mx_w2_union_opt_direct1(mid_in, mx_opt_p4(packed_p, 0), wr, sr, y_pair, H, I, nc, n, li, n_ok, m_a16, w_a16);
                } else if (win_cnt == 2u) {
                    mx_w2_union_opt_staged<2, 32u>(mid_in, packed_p, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else if (win_cnt == 3u) {
                    mx_w2_union_opt_staged<3, 16u>(mid_in, packed_p, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                } else {
                    mx_w2_union_opt_staged<4, 16u>(mid_in, packed_p, wr, sr, y_pair, s_buf, H, I, nc, n, tid, li, n_ok, m_a16, w_a16);
                }
                if (m_rem != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (!ink_moe_rt_last(tile_ctr + tg.y, max(u_cnt, 1u), tid, s_last)) return;
    threadgroup ushort* s_moe_flat = (threadgroup ushort*)s_buf; // <= 1,024 B << 4,096 B `s_buf`!
    const uint R     = min(p.num_rows, MAX_R);
    const uint K     = p.topk;
    const uint E     = p.num_experts;
    const uint c_loc = tid & 15u;
    const uint r_grp = tid >> 4;
    const uint c     = tg.y * 16u + c_loc;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (c < H) {
        for (uint r_i = r_grp; r_i < R; r_i += 4u) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int id = expert_ids[r_i * K + k];
                if (id < 0 || uint(id) >= E) continue;
                sum_c += bf2f(y_pair[(ulong(r_i) * K + k) * H + c]);
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r_i) * H + c] = m_bf;
            } else {
                s_moe_flat[r_i * 16u + c_loc] = m_bf;
            }
        }
    }
    if (fuse_tail) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u && c < H) {
            ushort moe_col[MAX_R];
            for (uint r_i = 0u; r_i < R; ++r_i) moe_col[r_i] = s_moe_flat[r_i * 16u + c_loc];
            mx_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                      (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                      sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

#define DEFINE_MX_UNION_OPT(W13_NAME, W2_NAME, ENTRY_T, MAX_R)                                   \
kernel void W13_NAME(device const ushort*     x          [[buffer(0)]],                          \
                     device const float*      expert_wts [[buffer(1)]],                          \
                     device const uchar*      union_buf  [[buffer(2)]],                          \
                     device const uchar*      w13        [[buffer(3)]],                          \
                     device const uchar*      s13        [[buffer(4)]],                          \
                     device ushort*           mid_out    [[buffer(5)]],                          \
                     constant MxMoeSimtParams& p         [[buffer(6)]],                          \
                     uint2 tg    [[threadgroup_position_in_grid]],                               \
                     uint  tid   [[thread_index_in_threadgroup]],                                \
                     uint  sg    [[simdgroup_index_in_threadgroup]],                             \
                     uint  lane  [[thread_index_in_simdgroup]]) {                                \
    threadgroup uint4 s_buf[256];                                                                \
    mx_moe_w13_situ_union_opt_impl<ENTRY_T, MAX_R>(                                              \
        x, expert_wts, union_buf, w13, s13, mid_out, s_buf, p, tg, tid, sg, lane);               \
}                                                                                                \
kernel void W2_NAME(device const ushort*            mid_in     [[buffer(0)]],                    \
                    device const uchar*             union_buf  [[buffer(1)]],                    \
                    device const uchar*             w2         [[buffer(2)]],                    \
                    device const uchar*             s2         [[buffer(3)]],                    \
                    coherent(device) device ushort* y_pair     [[buffer(4)]],                    \
                    device atomic_uint*             tile_ctr   [[buffer(5)]],                    \
                    device const int*               expert_ids [[buffer(6)]],                    \
                    device ushort*                  out_moe    [[buffer(7)]],                    \
                    device const ushort*            sconv_w    [[buffer(8)]],                    \
                    device ushort*                  conv_ring  [[buffer(9)]],                    \
                    device const ushort*            attn_out   [[buffer(10)]],                   \
                    device ushort*                  blocks     [[buffer(11)]],                   \
                    device ushort*                  partial    [[buffer(12)]],                   \
                    constant MxMoeSimtParams&       p          [[buffer(13)]],                   \
                    uint2 tg   [[threadgroup_position_in_grid]],                                 \
                    uint  tid  [[thread_index_in_threadgroup]],                                  \
                    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
                    uint  lane [[thread_index_in_simdgroup]]) {                                  \
    threadgroup uint  s_last;                                                                    \
    threadgroup uint4 s_buf[256];                                                                \
    mx_moe_w2_union_opt_impl<ENTRY_T, MAX_R>(                                                    \
        mid_in, union_buf, w2, s2, y_pair, tile_ctr, expert_ids, out_moe, sconv_w, conv_ring,    \
        attn_out, blocks, partial, p, &s_last, s_buf, tg, tid, sg, lane);                        \
}

DEFINE_MX_UNION_OPT(mx_moe_w13_situ_union_opt_r4,   mx_moe_w2_union_opt_r4,   UnionEntry,   16u)
DEFINE_MX_UNION_OPT(mx_moe_w13_situ_union32_opt_r4, mx_moe_w2_union32_opt_r4, UnionEntry32, 32u)

kernel void mx_moe_w2_tail_mr(device const ushort*     mid_in     [[buffer(0)]],
                              device const int*        expert_ids [[buffer(1)]],
                              device const uchar*      w2         [[buffer(2)]],
                              device const uchar*      s2         [[buffer(3)]],
                              device ushort*           out_moe    [[buffer(4)]],
                              device const ushort*     sconv_w    [[buffer(5)]],
                              device ushort*           conv_ring  [[buffer(6)]],
                              device const ushort*     attn_out   [[buffer(7)]],
                              device ushort*           blocks     [[buffer(8)]],
                              device ushort*           partial    [[buffer(9)]],
                              constant MxMoeSimtParams& p         [[buffer(10)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]],
                              uint  tid  [[thread_index_in_threadgroup]]) {
    threadgroup float  ys[8][8];
    threadgroup ushort s_moe[64][8];

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint K  = p.topk;
    const uint E  = p.num_experts;
    const uint R  = min(p.num_rows, 64u);
    const uint col_local = lane / MX_LD;
    const uint li        = lane % MX_LD;
    const uint n         = tg.y * 8u + col_local;
    const uint nn        = min(n, H - 1u);
    const uint nc        = I / 32u;
    const bool w_a16     = (p.flags & 8u) != 0u;
    const bool fuse_tail = (p.flags & 1u) != 0u;

    if (p.num_rows == 1u) {
        for (uint k = sg; k < K; k += MX_MOE_SG) {
            const int eid = expert_ids[k];
            if (eid < 0 || uint(eid) >= E) {
                if (li == 0u) ys[k][col_local] = 0.0f;
                continue;
            }
            const uint e = uint(eid);
            const ulong rn = ulong(e) * H + nn;
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;
            device const uint4* hr = (device const uint4*)(mid_in + ulong(k) * I);

            float acc = 0.0f;
            for (uint c = li; c < nc; c += MX_LD) {
                uint4 w0, w1;
                mx_load_w32(wr + c * 32u, w_a16, w0, w1);
                device const uint4* hp = hr + c * 4u;
                acc = mx_dot32_u4(w0, w1, uint(sr[c]), mx_has_nan32(w0, w1), hp[0], hp[1], hp[2], hp[3], acc);
            }
            acc += simd_shuffle_xor(acc, 1);
            acc += simd_shuffle_xor(acc, 2);
            if (li == 0u) {
                ys[k][col_local] = rA_f32(acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 8u && (tg.y * 8u + tid) < H) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int eid = expert_ids[k];
                if (eid < 0 || uint(eid) >= E) continue;
                sum_c += ys[k][tid];
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[tg.y * 8u + tid] = m_bf;
            } else {
                ushort moe_col[1] = {m_bf};
                mx_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                          (p.flags & 2u) != 0u, false, p.tree_parent, tg.y * 8u + tid, moe_col,
                                          sconv_w, conv_ring, attn_out, blocks, partial);
            }
        }
        return;
    }

    const uint r_begin = fuse_tail ? 0u : tg.x;
    const uint r_end   = fuse_tail ? R  : min(tg.x + 1u, p.num_rows);

    for (uint r = r_begin; r < r_end; ++r) {
        for (uint k = sg; k < K; k += MX_MOE_SG) {
            const ulong pr = ulong(r) * K + k;
            const int eid  = expert_ids[pr];
            if (eid < 0 || uint(eid) >= E) {
                if (li == 0u) ys[k][col_local] = 0.0f;
                continue;
            }
            const uint e = uint(eid);
            const ulong rn = ulong(e) * H + nn;
            device const uchar* wr = w2 + rn * (nc * 32ul);
            device const uchar* sr = s2 + rn * nc;
            device const uint4* hr = (device const uint4*)(mid_in + pr * I);

            float acc = 0.0f;
            for (uint c = li; c < nc; c += MX_LD) {
                uint4 w0, w1;
                mx_load_w32(wr + c * 32u, w_a16, w0, w1);
                device const uint4* hp = hr + c * 4u;
                acc = mx_dot32_u4(w0, w1, uint(sr[c]), mx_has_nan32(w0, w1), hp[0], hp[1], hp[2], hp[3], acc);
            }
            acc += simd_shuffle_xor(acc, 1);
            acc += simd_shuffle_xor(acc, 2);
            if (li == 0u) {
                ys[k][col_local] = rA_f32(acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 8u && (tg.y * 8u + tid) < H) {
            float sum_c = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const int eid = expert_ids[r * K + k];
                if (eid < 0 || uint(eid) >= E) continue;
                sum_c += ys[k][tid];
            }
            const ushort m_bf = f2bf(sum_c);
            if (!fuse_tail) {
                out_moe[ulong(r) * H + tg.y * 8u + tid] = m_bf;
            } else {
                s_moe[r][tid] = m_bf;
            }
        }
        if (fuse_tail || (r + 1u < r_end)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (fuse_tail && tid < 8u && (tg.y * 8u + tid) < H) {
        ushort moe_col[64];
        for (uint r = 0u; r < R; ++r) moe_col[r] = s_moe[r][tid];
        mx_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                  (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, tg.y * 8u + tid, moe_col,
                                  sconv_w, conv_ring, attn_out, blocks, partial);
    }
}

// ============================================================================
// 4. Zero-`As` Direct-Device-DMA Grouped Prefill NAX `matmul2d` MXFP8 Experts (`T >= 32`):
//    `5 KiB` TG SRAM (`Bs` ONLY -> 6 TGs/core = 24 SGs/core!), exact `bfloat` preserving UE8M0 s=0..254,
//    O(1) `tile_map` + indirect grid, and `bfloat` `C_half` epilogue!
// ============================================================================
inline bool mx_resolve_tile(device const int* off, device const int* tiles, device const uint2* tile_map,
                            uint E, uint BM, uint max_tiles, uint tile_idx, uint num_tiles,
                            thread uint& out_e, thread uint& out_s0, thread uint& out_rows) {
    if (tile_idx >= num_tiles) return false;
    if (tile_idx < max_tiles) {
        const uint2 tm = tile_map[tile_idx];
        out_e    = tm.x & 0xFFFFu;
        out_rows = tm.x >> 16;
        out_s0   = tm.y;
        return true;
    }
    uint lo = 0u, hi = E;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (uint(tiles[mid]) <= tile_idx) lo = mid;
        else hi = mid;
    }
    out_e = lo;
    const uint local_t = tile_idx - uint(tiles[lo]);
    out_s0 = uint(off[lo]) + local_t * BM;
    const uint end_s = uint(off[lo + 1u]);
    out_rows = min(BM, end_s - out_s0);
    return true;
}

inline uint4 mx_load_w16_raw(device const uchar* wp, bool w_a16) {
    if (w_a16) return *(device const uint4*)wp;
    const uint2 a = uint2(*(device const packed_uint2*)wp);
    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
    return uint4(a.x, a.y, b.x, b.y);
}

inline void mx_decode_block16_to_bf16(uint4 v, uint s_u8, threadgroup bfloat* dst) {
    const uint nm = fp8_word_nan_mask(v.x) | fp8_word_nan_mask(v.y)
                  | fp8_word_nan_mask(v.z) | fp8_word_nan_mask(v.w);
    if (((nm & 0x80808080u) != 0u) || (s_u8 == 255u)) {
        const uint qnan2 = 0x7FC07FC0u;
        threadgroup uint4* dp = (threadgroup uint4*)dst;
        dp[0] = uint4(qnan2);
        dp[1] = uint4(qnan2);
        return;
    }
    uint o[8];
    const bool normal_fold = (s_u8 <= 246u);
    const bool exact_shift = (s_u8 >= 10u); // >= 2^-117 * 2^-9 = 2^-126 normal FP32 w/ <= 3 mantissa bits -> low 16 bits == 0!
    const float sc_fold = normal_fold ? as_type<float>((s_u8 + 8u) << 23) : as_type<float>(s_u8 << 23);

    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const uint t0 = v[i] & 0x00FF00FFu;
        const uint t1 = (v[i] >> 8) & 0x00FF00FFu;
        float2 c0 = mx_e4m3_x2(t0);
        float2 c1 = mx_e4m3_x2(t1);
        if (normal_fold) {
            c0 *= sc_fold;
            c1 *= sc_fold;
        } else {
            c0 = (c0 * 256.0f) * sc_fold;
            c1 = (c1 * 256.0f) * sc_fold;
        }
        if (exact_shift) {
            o[2 * i + 0] = (as_type<uint>(c0.x) >> 16) | (as_type<uint>(c1.x) & 0xFFFF0000u);
            o[2 * i + 1] = (as_type<uint>(c0.y) >> 16) | (as_type<uint>(c1.y) & 0xFFFF0000u);
        } else {
            o[2 * i + 0] = as_type<uint>(bfloat2(bfloat(c0.x), bfloat(c1.x)));
            o[2 * i + 1] = as_type<uint>(bfloat2(bfloat(c0.y), bfloat(c1.y)));
        }
    }
    threadgroup uint4* dp = (threadgroup uint4*)dst;
    dp[0] = uint4(o[0], o[1], o[2], o[3]);
    dp[1] = uint4(o[4], o[5], o[6], o[7]);
}

template <uint BM>
inline void mx_moe_nax_gu_impl(device const ushort*     x_sorted,
                               device const int*        pairs,
                               device const int*        off,
                               device const int*        tiles,
                               device const uchar*      w13,
                               device const uchar*      s13,
                               device const float*      expert_wts,
                               device ushort*           mid_sorted,
                               device const uint2*      tile_map,
                               constant MxMoeNaxParams& p,
                               threadgroup uchar*       smem,
                               uint2 tg, uint tid, uint sg) {
    constexpr uint BN = 64u, BK = 32u;
    constexpr uint NSG = (BM == 16u) ? 2u : 4u;
    constexpr uint NT  = NSG * 32u;
    constexpr uint SM  = (BM == 16u) ? 16u : (BM / 2u);
    constexpr uint SN  = 32u;
    constexpr uint LD  = BK + 8u; // 2 * 64 * 40 * 2B = 10,240 B -> bank-conflict-free NAX `matmul2d`!
    constexpr uint LC  = BN + 4u; // 32 * 68 * 4B = 8,704 B <= 10,240 B FP32!

    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!mx_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    threadgroup bfloat* Bs = (threadgroup bfloat*)smem;
    const uint sr = (BM == 16u) ? 0u : ((sg / 2u) * SM);
    const uint sc = (sg % 2u) * SN;

    const uint vp_cap = min(max(valid_pairs, 1u), 65536u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)x_sorted, dextents<int, 2>(int(H), int(vp_cap)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tail((device bfloat*)(x_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const bool stat_a = (rows == BM) && (s0 + BM <= vp_cap) && ((H & (BK - 1u)) == 0u);
    array<int, 2> st  = {1, int(LD)};
    constexpr uint B_STRIDE = BN * LD;
    constexpr uint STEPS_B  = 128u / NT;
    const uint n_steps = (H + BK - 1u) / BK;

    device const uchar* wp_row[STEPS_B];
    device const uchar* sp_row[STEPS_B];
    uint                b_off[STEPS_B];
    bool                w_ok[STEPS_B];
    bool                w_a16[STEPS_B];
    const uint bq = tid & 1u;
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < STEPS_B; ++step) {
        const uint idx     = tid + step * NT;
        const uint br      = idx >> 1;
        const uint sn_idx  = br / SN;
        const uint j_in_sn = br % SN;
        const uint wcol    = tg.x * 32u + sn_idx * 16u + (j_in_sn % 16u);
        const ulong wrow   = ulong(e) * 2ul * I + (j_in_sn >= 16u ? I : 0u) + min(wcol, I - 1u);
        wp_row[step] = w13 + wrow * H + bq * 16u;
        sp_row[step] = s13 + wrow * (H >> 5);
        b_off[step]  = br * LD + bq * 16u;
        w_ok[step]   = (wcol < I);
        w_a16[step]  = ((ulong(wp_row[step]) & 15ul) == 0ul);
    }

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < STEPS_B; ++step) {
            threadgroup bfloat* dp = Bs_buf + b_off[step];
            if (w_ok[step] && gk < H) {
                mx_decode_block16_to_bf16(mx_load_w16_raw(wp_row[step] + k0, w_a16[step]), uint(sp_row[step][k0 >> 5]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            uint4 raw_nxt[STEPS_B];
            uint  sc_nxt[STEPS_B];
            const uint k_nxt  = (s + 1u) * BK;
            const uint gk_nxt = k_nxt + bq * 16u;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                if (w_ok[step] && gk_nxt < H) {
                    raw_nxt[step] = mx_load_w16_raw(wp_row[step] + k_nxt, w_a16[step]);
                    sc_nxt[step]  = uint(sp_row[step][k_nxt >> 5]);
                } else {
                    raw_nxt[step] = uint4(0u);
                    sc_nxt[step]  = 127u;
                }
            }
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);

            threadgroup bfloat* Bs_nxt = Bs + ((s + 1u) & 1u) * B_STRIDE;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                threadgroup bfloat* dp = Bs_nxt + b_off[step];
                if (w_ok[step] && gk_nxt < H) {
                    mx_decode_block16_to_bf16(raw_nxt[step], sc_nxt[step], dp);
                } else {
                    threadgroup uint4* zp = (threadgroup uint4*)dp;
                    zp[0] = uint4(0u); zp[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            uint4 raw_nxt[STEPS_B];
            uint  sc_nxt[STEPS_B];
            const uint k_nxt  = (s + 1u) * BK;
            const uint gk_nxt = k_nxt + bq * 16u;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                if (w_ok[step] && gk_nxt < H) {
                    raw_nxt[step] = mx_load_w16_raw(wp_row[step] + k_nxt, w_a16[step]);
                    sc_nxt[step]  = uint(sp_row[step][k_nxt >> 5]);
                } else {
                    raw_nxt[step] = uint4(0u);
                    sc_nxt[step]  = 127u;
                }
            }
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            if (sr < rows) {
                auto sA = tA_tail.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }

            threadgroup bfloat* Bs_nxt = Bs + ((s + 1u) & 1u) * B_STRIDE;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                threadgroup bfloat* dp = Bs_nxt + b_off[step];
                if (w_ok[step] && gk_nxt < H) {
                    mx_decode_block16_to_bf16(raw_nxt[step], sc_nxt[step], dp);
                } else {
                    threadgroup uint4* zp = (threadgroup uint4*)dp;
                    zp[0] = uint4(0u); zp[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        if (sr < rows) {
            auto sA = tA_tail.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tg.x * 32u;
    threadgroup float* C_f32 = (threadgroup float*)smem;
    array<int, 2> st_c = {1, int(LC)};

    if constexpr (BM <= 32u) {
        tensor<threadgroup float, extents<int, int(SN), int(SM)>, tensor_inline> tC(
            C_f32 + sr * LC + sc, extents<int, int(SN), int(SM)>(), st_c);
        ct.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (((I & 1u) == 0u) && ((ulong(mid_sorted) & 3ul) == 0ul)) {
            for (uint idx = tid; idx < BM * 16u; idx += NT) {
                const uint r  = idx >> 4;
                const uint c0 = (idx & 15u) << 1;
                if (r >= rows || (n0 + c0 + 1u) >= I) continue;
                const uint sn_i = c0 >> 4;
                const uint jj   = c0 & 15u;
                const float wt  = expert_wts[uint(pairs[s0 + r])];
                const ushort m0 = ink_situ_bf16(C_f32[r * LC + sn_i * SN + jj],
                                                C_f32[r * LC + sn_i * SN + 16u + jj], wt, p.gate_cap, p.up_cap);
                const ushort m1 = ink_situ_bf16(C_f32[r * LC + sn_i * SN + jj + 1u],
                                                C_f32[r * LC + sn_i * SN + 17u + jj], wt, p.gate_cap, p.up_cap);
                *(device uint*)(mid_sorted + ulong(s0 + r) * I + n0 + c0) = uint(m0) | (uint(m1) << 16);
            }
        } else {
            for (uint idx = tid; idx < BM * 32u; idx += NT) {
                const uint r = idx / 32u;
                const uint c = idx % 32u;
                if (r >= rows || (n0 + c) >= I) continue;
                const uint sn_i = c / 16u;
                const uint jj   = c % 16u;
                const float g = C_f32[r * LC + sn_i * SN + jj];
                const float u = C_f32[r * LC + sn_i * SN + 16u + jj];
                const uint pair_id = uint(pairs[s0 + r]);
                mid_sorted[ulong(s0 + r) * I + n0 + c] = ink_situ_bf16(g, u, expert_wts[pair_id], p.gate_cap, p.up_cap);
            }
        }
    } else {
        const bool pack2_ok = ((I & 1u) == 0u) && ((ulong(mid_sorted) & 3ul) == 0ul);
        for (uint half_m = 0u; half_m < 2u; ++half_m) {
            const uint r_base = half_m * 32u;
            if (r_base >= rows) break;
            if ((sg / 2u) == half_m) {
                tensor<threadgroup float, extents<int, int(SN), int(SM)>, tensor_inline> tC(
                    C_f32 + sc, extents<int, int(SN), int(SM)>(), st_c);
                ct.store(tC);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (pack2_ok) {
                for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
                    const uint r_loc = idx >> 4;
                    const uint c0    = (idx & 15u) << 1;
                    const uint r     = r_base + r_loc;
                    if (r >= rows || (n0 + c0 + 1u) >= I) continue;
                    const uint sn_i = c0 >> 4;
                    const uint jj   = c0 & 15u;
                    const float wt  = expert_wts[uint(pairs[s0 + r])];
                    const ushort m0 = ink_situ_bf16(C_f32[r_loc * LC + sn_i * SN + jj],
                                                    C_f32[r_loc * LC + sn_i * SN + 16u + jj], wt, p.gate_cap, p.up_cap);
                    const ushort m1 = ink_situ_bf16(C_f32[r_loc * LC + sn_i * SN + jj + 1u],
                                                    C_f32[r_loc * LC + sn_i * SN + 17u + jj], wt, p.gate_cap, p.up_cap);
                    *(device uint*)(mid_sorted + ulong(s0 + r) * I + n0 + c0) = uint(m0) | (uint(m1) << 16);
                }
            } else {
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint r_loc = idx / 32u;
                    const uint c     = idx % 32u;
                    const uint r     = r_base + r_loc;
                    if (r >= rows || (n0 + c) >= I) continue;
                    const uint sn_i  = c / 16u;
                    const uint jj    = c % 16u;
                    const float g = C_f32[r_loc * LC + sn_i * SN + jj];
                    const float u = C_f32[r_loc * LC + sn_i * SN + 16u + jj];
                    const uint pair_id = uint(pairs[s0 + r]);
                    mid_sorted[ulong(s0 + r) * I + n0 + c] = ink_situ_bf16(g, u, expert_wts[pair_id], p.gate_cap, p.up_cap);
                }
            }
            if (half_m == 0u && rows > 32u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <uint BM>
inline void mx_moe_nax_dn_impl(device const ushort*     mid_sorted,
                               device const int*        pairs,
                               device const int*        off,
                               device const int*        tiles,
                               device const uchar*      w2,
                               device const uchar*      s2,
                               device ushort*           y_sorted,
                               device const uint2*      tile_map,
                               constant MxMoeNaxParams& p,
                               threadgroup uchar*       smem,
                               uint2 tg, uint tid, uint sg) {
    (void)pairs;
    constexpr uint BN = 64u, BK = 32u;
    constexpr uint NSG = (BM == 16u) ? 2u : 4u;
    constexpr uint NT  = NSG * 32u;
    constexpr uint SM  = (BM == 16u) ? 16u : (BM / 2u);
    constexpr uint SN  = 32u;
    constexpr uint LD  = BK + 8u; // 2 * 64 * 40 * 2B = 10,240 B -> bank-conflict-free NAX `matmul2d`!
    constexpr uint STEPS_B = 128u / NT;

    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!mx_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    threadgroup bfloat* Bs = (threadgroup bfloat*)smem;
    const uint sr = (BM == 16u) ? 0u : ((sg / 2u) * SM);
    const uint sc = (sg % 2u) * SN;

    const uint vp_cap = min(max(valid_pairs, 1u), 65536u);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_all((device bfloat*)mid_sorted, dextents<int, 2>(int(I), int(vp_cap)));
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_tail((device bfloat*)(mid_sorted + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ext_b = extents<int, int(BK), int(SN)>;
    using ten_b = tensor<threadgroup bfloat, ext_b, tensor_inline>;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    const bool stat_a = (rows == BM) && (s0 + BM <= vp_cap) && ((I & (BK - 1u)) == 0u);
    array<int, 2> st  = {1, int(LD)};
    constexpr uint B_STRIDE = BN * LD;
    const uint n_steps = (I + BK - 1u) / BK;

    device const uchar* wp_row[STEPS_B];
    device const uchar* sp_row[STEPS_B];
    uint                b_off[STEPS_B];
    bool                w_ok[STEPS_B];
    bool                w_a16[STEPS_B];
    const uint bq = tid & 1u;
    _Pragma("clang loop unroll(full)")
    for (uint step = 0u; step < STEPS_B; ++step) {
        const uint idx   = tid + step * NT;
        const uint br    = idx >> 1;
        const uint wcol  = tg.x * BN + br;
        const ulong wrow = ulong(e) * H + min(wcol, H - 1u);
        wp_row[step] = w2 + wrow * I + bq * 16u;
        sp_row[step] = s2 + wrow * (I >> 5);
        b_off[step]  = br * LD + bq * 16u;
        w_ok[step]   = (wcol < H);
        w_a16[step]  = ((ulong(wp_row[step]) & 15ul) == 0ul);
    }

    auto stage_b = [&](uint k0, threadgroup bfloat* Bs_buf) {
        const uint gk = k0 + bq * 16u;
        _Pragma("clang loop unroll(full)")
        for (uint step = 0u; step < STEPS_B; ++step) {
            threadgroup bfloat* dp = Bs_buf + b_off[step];
            if (w_ok[step] && gk < I) {
                mx_decode_block16_to_bf16(mx_load_w16_raw(wp_row[step] + k0, w_a16[step]), uint(sp_row[step][k0 >> 5]), dp);
            } else {
                threadgroup uint4* zp = (threadgroup uint4*)dp;
                zp[0] = uint4(0u); zp[1] = uint4(0u);
            }
        }
    };

    stage_b(0u, Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (stat_a) {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            uint4 raw_nxt[STEPS_B];
            uint  sc_nxt[STEPS_B];
            const uint k_nxt  = (s + 1u) * BK;
            const uint gk_nxt = k_nxt + bq * 16u;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                if (w_ok[step] && gk_nxt < I) {
                    raw_nxt[step] = mx_load_w16_raw(wp_row[step] + k_nxt, w_a16[step]);
                    sc_nxt[step]  = uint(sp_row[step][k_nxt >> 5]);
                } else {
                    raw_nxt[step] = uint4(0u);
                    sc_nxt[step]  = 127u;
                }
            }
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(s * BK), int(s0 + sr));
            op.run(sA, tB, ct);

            threadgroup bfloat* Bs_nxt = Bs + ((s + 1u) & 1u) * B_STRIDE;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                threadgroup bfloat* dp = Bs_nxt + b_off[step];
                if (w_ok[step] && gk_nxt < I) {
                    mx_decode_block16_to_bf16(raw_nxt[step], sc_nxt[step], dp);
                } else {
                    threadgroup uint4* zp = (threadgroup uint4*)dp;
                    zp[0] = uint4(0u); zp[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        auto sA = tA_all.template slice<int(BK), int(SM)>(int(s_last * BK), int(s0 + sr));
        op.run(sA, tB, ct);
    } else {
        for (uint s = 0u; s + 1u < n_steps; ++s) {
            uint4 raw_nxt[STEPS_B];
            uint  sc_nxt[STEPS_B];
            const uint k_nxt  = (s + 1u) * BK;
            const uint gk_nxt = k_nxt + bq * 16u;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                if (w_ok[step] && gk_nxt < I) {
                    raw_nxt[step] = mx_load_w16_raw(wp_row[step] + k_nxt, w_a16[step]);
                    sc_nxt[step]  = uint(sp_row[step][k_nxt >> 5]);
                } else {
                    raw_nxt[step] = uint4(0u);
                    sc_nxt[step]  = 127u;
                }
            }
            ten_b tB(Bs + (s & 1u) * B_STRIDE + sc * LD, ext_b(), st);
            if (sr < rows) {
                auto sA = tA_tail.slice(int(s * BK), int(sr));
                op.run(sA, tB, ct);
            }

            threadgroup bfloat* Bs_nxt = Bs + ((s + 1u) & 1u) * B_STRIDE;
            _Pragma("clang loop unroll(full)")
            for (uint step = 0u; step < STEPS_B; ++step) {
                threadgroup bfloat* dp = Bs_nxt + b_off[step];
                if (w_ok[step] && gk_nxt < I) {
                    mx_decode_block16_to_bf16(raw_nxt[step], sc_nxt[step], dp);
                } else {
                    threadgroup uint4* zp = (threadgroup uint4*)dp;
                    zp[0] = uint4(0u); zp[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint s_last = n_steps - 1u;
        ten_b tB(Bs + (s_last & 1u) * B_STRIDE + sc * LD, ext_b(), st);
        if (sr < rows) {
            auto sA = tA_tail.slice(int(s_last * BK), int(sr));
            op.run(sA, tB, ct);
        }
    }

    const uint n0 = tg.x * BN;
    if (sr < rows && n0 + sc < H) {
        auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, bfloat>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) cb[i] = bfloat(ct[i]);
        }
        tensor<device bfloat, dextents<int, 2>, tensor_inline> tC_tile(
            (device bfloat*)(y_sorted + ulong(s0) * H), dextents<int, 2>(int(H), int(rows)));
        if (sr + SM <= rows && n0 + sc + SN <= H) {
            auto sC = tC_tile.template slice<int(SN), int(SM)>(int(n0 + sc), int(sr));
            cb.store(sC);
        } else {
            auto sC = tC_tile.slice(int(n0 + sc), int(sr));
            cb.store(sC);
        }
    }
}

kernel void mx_moe_nax_gu_m16_n64_k32(device const ushort*     x_sorted   [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w13        [[buffer(4)]],
                                      device const uchar*      s13        [[buffer(5)]],
                                      device const float*      expert_wts [[buffer(6)]],
                                      device ushort*           mid_sorted [[buffer(7)]],
                                      device const uint2*      tile_map   [[buffer(8)]],
                                      constant MxMoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_gu_impl<16u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void mx_moe_nax_dn_m16_n64_k32(device const ushort*     mid_sorted [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w2         [[buffer(4)]],
                                      device const uchar*      s2         [[buffer(5)]],
                                      device ushort*           y_pair     [[buffer(6)]],
                                      device const uint2*      tile_map   [[buffer(7)]],
                                      constant MxMoeNaxParams& p          [[buffer(8)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_dn_impl<16u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, smem, tg, tid, sg);
}

kernel void mx_moe_nax_gu_m64_n64_k32(device const ushort*     x_sorted   [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w13        [[buffer(4)]],
                                      device const uchar*      s13        [[buffer(5)]],
                                      device const float*      expert_wts [[buffer(6)]],
                                      device ushort*           mid_sorted [[buffer(7)]],
                                      device const uint2*      tile_map   [[buffer(8)]],
                                      constant MxMoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_gu_impl<64u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void mx_moe_nax_dn_m64_n64_k32(device const ushort*     mid_sorted [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w2         [[buffer(4)]],
                                      device const uchar*      s2         [[buffer(5)]],
                                      device ushort*           y_pair     [[buffer(6)]],
                                      device const uint2*      tile_map   [[buffer(7)]],
                                      constant MxMoeNaxParams& p          [[buffer(8)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_dn_impl<64u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, smem, tg, tid, sg);
}

kernel void mx_moe_nax_gu_m32_n64_k32(device const ushort*     x_sorted   [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w13        [[buffer(4)]],
                                      device const uchar*      s13        [[buffer(5)]],
                                      device const float*      expert_wts [[buffer(6)]],
                                      device ushort*           mid_sorted [[buffer(7)]],
                                      device const uint2*      tile_map   [[buffer(8)]],
                                      constant MxMoeNaxParams& p          [[buffer(9)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_gu_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, p, smem, tg, tid, sg);
}

kernel void mx_moe_nax_dn_m32_n64_k32(device const ushort*     mid_sorted [[buffer(0)]],
                                      device const int*        pairs      [[buffer(1)]],
                                      device const int*        off        [[buffer(2)]],
                                      device const int*        tiles      [[buffer(3)]],
                                      device const uchar*      w2         [[buffer(4)]],
                                      device const uchar*      s2         [[buffer(5)]],
                                      device ushort*           y_pair     [[buffer(6)]],
                                      device const uint2*      tile_map   [[buffer(7)]],
                                      constant MxMoeNaxParams& p          [[buffer(8)]],
                                      uint2 tg  [[threadgroup_position_in_grid]],
                                      uint  tid [[thread_index_in_threadgroup]],
                                      uint  sg  [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar smem[10240];
    mx_moe_nax_dn_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, smem, tg, tid, sg);
}

// ============================================================================
// 4b. Native Metal 4 Hardware `device half x device metal_fp8_e4m3_format + ue8m0_block32 -> float`
//     Cooperative 4-SG (`execution_simdgroups<NSG>`, `BM x 64`) Grouped MXFP8 MoE Prefill (`T >= 64`):
//     - Hardware 4-SG multicast across `64 x 64` tiles (`grid_x_gu = 18` -> halves `x_sorted` reads!)
//     - Single `ct` (`32` floats/thread) & single `op.run` call site -> ZERO VGPR spilling!
//     - ZERO threadgroup barriers in both `gu` and `dn` (`dn` has `tgMem = 0` = 100% `32/32` SG occupancy!)
// ============================================================================
template <uint BM>
inline void mx_moe_nax_gu_f16_impl(device half*             x_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w13,
                                   device uchar*            s13,
                                   device const float*      expert_wts,
                                   device half*             mid_sorted,
                                   device const uint2*      tile_map,
                                   device const float*      row_scales,
                                   constant MxMoeNaxParams& p,
                                   threadgroup ushort*      s_gate,
                                   uint2 tg, uint tid) {
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    constexpr uint NT  = NSG * 32u;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint n0 = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (n0 >= I || !mx_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint eff_rows = (s0 + BM <= valid_pairs) ? BM : rows;
    const uint cols_n   = min(BN, I - n0);
    array<int, 2> stA   = {1, int(H)};
    array<int, 2> stMid = {1, int(I)};

    using blk_t   = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;

    ten_a_t tA(x_sorted + ulong(s0) * H, dextents<int, 2>(int(H), int(eff_rows)), stA);
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_t, ten_b_t, float>();

    _Pragma("clang loop unroll(disable)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }
        const ulong wrow = ulong(e) * 2ul * I + ulong(pass) * I + n0;
        ten_b_t tB;
        nax_init_dev_block32<metal_fp8_e4m3_format>(
            tB, w13 + wrow * H, int(H), int(cols_n), 1, int(H), s13 + wrow * (H >> 5));
        op.run(tA, tB, ct);

        if (pass == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    const auto coords = ct.get_multidimensional_index(i);
                    const uint r_loc  = uint(coords[1]);
                    const float rs    = (r_loc < rows) ? row_scales[s0 + r_loc] : 0.0f;
                    s_gate[uint(i) * NT + tid] = f2bf(ct[i] * rs);
                }
            }
        }
    }

    auto cb = op.template get_destination_cooperative_tensor<ten_a_t, ten_b_t, half>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto coords = ct.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                const uint  gs_idx = s0 + r_loc;
                const float rs     = row_scales[gs_idx];
                const float wt     = expert_wts[uint(pairs[gs_idx])];
                const float g_bf   = bf2f(s_gate[uint(i) * NT + tid]);
                cb[i] = ink_situ_half(g_bf, ct[i] * rs, wt, p.gate_cap, p.up_cap);
            } else {
                cb[i] = half(0.0h);
            }
        }
    }

    ten_a_t tMid(mid_sorted + ulong(s0) * I + n0, dextents<int, 2>(int(cols_n), int(rows)), stMid);
    if (rows == BM && cols_n == BN) {
        auto sC = tMid.template slice<int(BN), int(BM)>(0, 0);
        cb.store(sC);
    } else {
        cb.store(tMid);
    }
}

template <uint BM>
inline void mx_moe_nax_dn_f16_impl(device half*             mid_sorted,
                                   device const int*        pairs,
                                   device const int*        off,
                                   device const int*        tiles,
                                   device uchar*            w2,
                                   device uchar*            s2,
                                   device ushort*           y_sorted,
                                   device const uint2*      tile_map,
                                   constant MxMoeNaxParams& p,
                                   uint2 tg) {
    (void)pairs;
    constexpr uint BN  = 64u;
    constexpr uint NSG = (BM == 32u) ? 2u : 4u;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    const uint col_tg = tg.x * BN;
    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (col_tg >= H || !mx_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    const uint eff_rows = (s0 + BM <= valid_pairs) ? BM : rows;
    const uint cols_n   = min(BN, H - col_tg);
    array<int, 2> stA = {1, int(I)};

    using blk_t   = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
    using ten_a_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using ten_b_t = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline, blk_t>;

    ten_a_t tA(mid_sorted + ulong(s0) * I, dextents<int, 2>(int(I), int(eff_rows)), stA);
    ten_b_t tB;
    const ulong wrow = ulong(e) * H + col_tg;
    nax_init_dev_block32<metal_fp8_e4m3_format>(
        tB, w2 + wrow * I, int(I), int(cols_n), 1, int(I), s2 + wrow * (I >> 5));

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<int(NSG)>> op;

    auto ct = op.template get_destination_cooperative_tensor<ten_a_t, ten_b_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }
    op.run(tA, tB, ct);

    device ushort* y_base = y_sorted + ulong(s0) * H + col_tg;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto coords = ct.get_multidimensional_index(i);
            const uint c_loc  = uint(coords[0]);
            const uint r_loc  = uint(coords[1]);
            if (r_loc < rows && c_loc < cols_n) {
                y_base[ulong(r_loc) * H + c_loc] = f2bf(ct[i] * 0.015625f);
            }
        }
    }
}

kernel void mx_moe_nax_gu_f16_m32(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort s_gate[32u * 64u]; // Exact 4.0 KiB, 0 barriers!
    mx_moe_nax_gu_f16_impl<32u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, row_scales, p, s_gate, tg, tid);
}

kernel void mx_moe_nax_gu_f16_m64(device half*             x_sorted   [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w13        [[buffer(4)]],
                                  device uchar*            s13        [[buffer(5)]],
                                  device const float*      expert_wts [[buffer(6)]],
                                  device half*             mid_sorted [[buffer(7)]],
                                  device const uint2*      tile_map   [[buffer(8)]],
                                  device const float*      row_scales [[buffer(9)]],
                                  constant MxMoeNaxParams& p          [[buffer(10)]],
                                  uint2 tg  [[threadgroup_position_in_grid]],
                                  uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort s_gate[32u * 128u]; // Exact 8.0 KiB, 0 barriers!
    mx_moe_nax_gu_f16_impl<64u>(x_sorted, pairs, off, tiles, w13, s13, expert_wts, mid_sorted, tile_map, row_scales, p, s_gate, tg, tid);
}

kernel void mx_moe_nax_dn_f16_m32(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_pair     [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]]) {
    mx_moe_nax_dn_f16_impl<32u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, tg);
}

kernel void mx_moe_nax_dn_f16_m64(device half*             mid_sorted [[buffer(0)]],
                                  device const int*        pairs      [[buffer(1)]],
                                  device const int*        off        [[buffer(2)]],
                                  device const int*        tiles      [[buffer(3)]],
                                  device uchar*            w2         [[buffer(4)]],
                                  device uchar*            s2         [[buffer(5)]],
                                  device ushort*           y_pair     [[buffer(6)]],
                                  device const uint2*      tile_map   [[buffer(7)]],
                                  constant MxMoeNaxParams& p          [[buffer(8)]],
                                  uint2 tg  [[threadgroup_position_in_grid]]) {
    mx_moe_nax_dn_f16_impl<64u>(mid_sorted, pairs, off, tiles, w2, s2, y_pair, tile_map, p, tg);
}

// ============================================================================
// 5. Optional MXFP8 Block-32 Activation Quantizer (§1.2.C Parity Kernel)
// ============================================================================
kernel void mx_w8a8_block32_quant(device const ushort* x_bf16 [[buffer(0)]],
                                  device ushort*       xq_out [[buffer(1)]],
                                  constant uint2&      dims   [[buffer(2)]], // .x = R, .y = K (multiple of 32)
                                  uint gid [[thread_position_in_grid]]) {
    const uint nblk = (dims.x * dims.y) / 32u;
    if (gid >= nblk) return;
    device const ushort* xp = x_bf16 + ulong(gid) * 32ul;
    device ushort*       yp = xq_out + ulong(gid) * 32ul;

    float v[32];
    float bmax = 0.0f;
    for (uint j = 0u; j < 32u; ++j) {
        v[j] = bf2f(xp[j]);
        bmax = max(bmax, fabs(v[j]));
    }
    const float raw = bmax * (1.0f / 448.0f);
    uint e = ((as_type<uint>(raw) + 0x007FFFFFu) & 0x7F800000u) >> 23;
    if (raw <= as_type<float>(0x00400000u)) e = 0u;
    e = min(e, 254u);
    const float scale = (e == 0u) ? as_type<float>(0x00400000u) : as_type<float>(e << 23);
    const float inv   = (e == 0u) ? as_type<float>(0x7F000000u) : precise::divide(1.0f, scale);
    for (uint j = 0u; j < 32u; ++j) {
        const float qv = clamp(v[j] * inv, -448.0f, 448.0f);
        const float dq = fp8_e4m3_to_f32(fp8_e4m3_encode_rne(qv));
        if (e == 0u) {
            yp[j] = f2bf((dq * (1.0f / 256.0f)) * as_type<float>(8u << 23));
        } else {
            yp[j] = f2bf(dq * scale);
        }
    }
}

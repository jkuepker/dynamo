// shaders/exl3_moe.metal — Metal 4.0 + NAX EXL3 (2.5 bpw single-codebook `mcg`) MoE Kernels
//
// Exact ExLlamaV3 `mcg` (0xCBAC1FED) trellis decode + Block-128 Sylvester Hadamard (`H128`):
//   W_eff[K, N] = diag(suh[K]) * (H128_K / sqrt(128)) * W_trellis[K, N] * (H128_N / sqrt(128)) * diag(svh[N])
//
// Packed sequential TG-streaming tile layouts (emitted by `tools/pack_weights.py --tier exl3`):
//   w13.weight : [E=128, nb_gu=I/128 (9), p=2 (0=gate,1=up), kt=H/16 (144), sg=8, 8*K_BITS] uint32
//   w13.scale  : [E=128, 2, I] half    (svh_gate, svh_up)
//   w13.amax   : [2, H] half           (shared suh_gate, suh_up across all 128 experts)
//   w2.weight  : [E=128, nb_dn=H/128 (18), kt=I/16 (72), sg=8, 8*K_BITS] uint32
//   w2.scale   : [E=128, H] half       (svh_down)
//   w2.amax    : [E=128, I] half       (per-expert suh_down; fused into w13 epilogue -> mid_rot!)

#include "ink_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant float EXL3_R_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

struct Exl3HadInParams {
    uint num_rows;
    uint hidden_size;
    uint pad[2];
};

struct Exl3SimtParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  pos0;
    uint  ring_rows;
    uint  num_blocks;
    uint  flags;          // bit0: fuse_tail, bit1: is_block_first, bit5: has_tree_conv
    float outer_denom;
    float gate_cap;
    float up_cap;
    uint  tree_parent[4];
};

struct Exl3NaxParams {
    uint  num_rows;
    uint  num_experts;
    uint  topk;
    uint  hidden_size;
    uint  inter_size;
    uint  max_tiles;
    float gate_cap;
    float up_cap;
    uint  gx_swz;
    uint  pad[3];
};

// Local 32-row union entry matching `nvfp4_moe.metal::UnionEntry32` (40 B, `R <= 32`).
struct UnionEntry32 {
    uint  expert_id;
    uint  row_mask;
    uchar slot_for_row[32];
};

// ============================================================================
// Exact Bit-Level EXL3 `mcg` Codebook, Hoisted Lane Map & Sylvester H128
// ============================================================================
struct Exl3LaneMap {
    uint idx0;
    uint idx1;
    uint s2;   // K=2: lane & 1; K=3: 0..24
    uint s3;   // K=3: s2 + 12 (12..36)
};

template <uint K_BITS>
inline Exl3LaneMap exl3_make_lane_map(uint lane) {
    Exl3LaneMap m;
    if constexpr (K_BITS == 2u) {
        const uint i1 = lane >> 1;
        m.idx0 = (i1 + 15u) & 15u;
        m.idx1 = i1;
        m.s2   = lane & 1u;
        m.s3   = 0u;
    } else {
        const uint b1 = (lane * 8u + 257u) * 3u;
        const uint b0 = b1 - 16u;
        const uint b2 = b1 + 21u;
        const uint i0 = b0 >> 5;
        const uint i2 = (b2 - 1u) >> 5;
        m.idx0 = i0 % 24u;
        m.idx1 = i2 % 24u;
        m.s2   = ((i2 + 1u) << 5) - b2; // 0..24
        m.s3   = m.s2 + 12u;             // 12..36
    }
    return m;
}

inline half exl3_decode_mcg(uint w16) {
    uint x = uint(ushort(w16)) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

inline half4 exl3_decode_mcg4(uint w0, uint w1, uint w2, uint w3) {
    const uint x0 = ((uint(ushort(w0)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint x1 = ((uint(ushort(w1)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint x2 = ((uint(ushort(w2)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint x3 = ((uint(ushort(w3)) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p0 = as_type<half2>(x0), p1 = as_type<half2>(x1);
    const half2 p2 = as_type<half2>(x2), p3 = as_type<half2>(x3);
    return half4(p0.x, p1.x, p2.x, p3.x) + half4(p0.y, p1.y, p2.y, p3.y);
}

template <uint K_BITS>
inline void exl3_decode_words_fast(uint a,
                                   uint b,
                                   Exl3LaneMap lm,
                                   thread half4& c0_w,
                                   thread half4& c1_w) {
    uint w0, w1, w2, w3, w4, w5, w6, w7;
    const ulong ab = (ulong(a) << 32) | ulong(b);
    if constexpr (K_BITS == 2u) {
        const uint v32 = uint(ab >> ((1u - lm.s2) << 4));
        w7 = v32;
        w6 = v32 >> 2;
        w5 = v32 >> 4;
        w4 = v32 >> 6;
        w3 = v32 >> 8;
        w2 = v32 >> 10;
        w1 = v32 >> 12;
        w0 = v32 >> 14;
    } else {
        // Native AGX 64-to-32 funnel extract (0 branches, 100% bit-exact!)
        const uint lo = uint(ab >> lm.s2);
        const uint hi = uint(ab >> lm.s3);
        w7 = lo;
        w6 = lo >> 3;
        w5 = lo >> 6;
        w4 = lo >> 9;
        w3 = hi;
        w2 = hi >> 3;
        w1 = hi >> 6;
        w0 = hi >> 9;
    }
    c0_w = exl3_decode_mcg4(w0, w1, w2, w3);
    c1_w = exl3_decode_mcg4(w4, w5, w6, w7);
}

template <uint K_BITS>
inline void exl3_decode_tile_fast(device const uint* tile,
                                  Exl3LaneMap lm,
                                  thread half4& c0_w,
                                  thread half4& c1_w) {
    exl3_decode_words_fast<K_BITS>(tile[lm.idx0], tile[lm.idx1], lm, c0_w, c1_w);
}

// In-register 128-point Sylvester Hadamard / sqrt(128) across one 32-lane simdgroup (4 floats/lane).
inline float4 exl3_had128_sg(float4 v, uint lane) {
    const float s0 = v.x + v.y, d0 = v.x - v.y;
    const float s1 = v.z + v.w, d1 = v.z - v.w;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    _Pragma("clang loop unroll(full)")
    for (uint i = 1u; i < 32u; i <<= 1) {
        const float sn = ((lane & i) != 0u) ? -1.0f : 1.0f;
        const float p0 = simd_shuffle_xor(h0, ushort(i));
        const float p1 = simd_shuffle_xor(h1, ushort(i));
        const float p2 = simd_shuffle_xor(h2, ushort(i));
        const float p3 = simd_shuffle_xor(h3, ushort(i));
        h0 = h0 * sn + p0;
        h1 = h1 * sn + p1;
        h2 = h2 * sn + p2;
        h3 = h3 * sn + p3;
    }
    return float4(h0, h1, h2, h3) * EXL3_R_SCALE;
}

inline half exl3_f32_to_half_safe(float v) {
    if (ink_isnan(v)) return as_type<half>(ushort(0x7E00u));
    return half(clamp(v, -65504.0f, 65504.0f));
}

inline int exl3_moe_tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline void exl3_apply_moe_tail_channel(uint R, uint H, uint pos0, uint Rr, uint num_blocks,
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
            const int p1 = exl3_moe_tree_step_prev(tree_parent, int(r));
            const int p2 = exl3_moe_tree_step_prev(tree_parent, p1);
            const int p3 = exl3_moe_tree_step_prev(tree_parent, p2);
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

inline bool exl3_resolve_tile(device const int* off,
                              device const int* tiles,
                              device const uint2* tile_map,
                              uint E, uint BM, uint max_tiles,
                              uint tile_idx, uint num_tiles,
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

// ============================================================================
// 1. Hoisted Dual Input Pre-Rotation (`x [R, H] BF16 -> x_rot [2, R, H] half`)
//    Grid = (H/128 = 18, R, 2), TG = (32, 1, 1)
// ============================================================================
kernel void exl3_had128_in_dual(device const ushort*      x       [[buffer(0)]],
                                device const half*        suh_13  [[buffer(1)]],
                                device half*              x_rot   [[buffer(2)]],
                                constant Exl3HadInParams& p       [[buffer(3)]],
                                uint3 tg   [[threadgroup_position_in_grid]],
                                uint  lane [[thread_index_in_simdgroup]]) {
    const uint blk    = tg.x;
    const uint row    = tg.y;
    const uint stream = tg.z; // 0 = gate, 1 = up
    if (row >= p.num_rows) return;
    const uint H   = p.hidden_size;
    const uint col = blk * 128u + lane * 4u;
    if (col + 3u >= H) return;

    device const ushort* xr = x + ulong(row) * H + col;
    device const half*   sh = suh_13 + ulong(stream) * H + col;
    const float4 v = float4(bf2f(xr[0]) * float(sh[0]),
                            bf2f(xr[1]) * float(sh[1]),
                            bf2f(xr[2]) * float(sh[2]),
                            bf2f(xr[3]) * float(sh[3]));
    const float4 h = exl3_had128_sg(v, lane);
    device half* dst = x_rot + (ulong(stream) * p.num_rows + row) * H + col;
    dst[0] = exl3_f32_to_half_safe(h.x);
    dst[1] = exl3_f32_to_half_safe(h.y);
    dst[2] = exl3_f32_to_half_safe(h.z);
    dst[3] = exl3_f32_to_half_safe(h.w);
}

// IEEE-strict single-read dual-stream pre-rotation (0 bit diffs vs `exl3_had128_in_dual`!):
// Grid = (H/128, ceil_div(R, 8), 1), TG = (256, 1, 1) -> 16x fewer TGs, 50% fewer `x` reads!
kernel void exl3_had128_in_dual_vec(device const ushort*      x       [[buffer(0)]],
                                    device const half*        suh_13  [[buffer(1)]],
                                    device half*              x_rot   [[buffer(2)]],
                                    constant Exl3HadInParams& p       [[buffer(3)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.y * 8u + sg;
    const uint H   = p.hidden_size;
    const uint col = tg.x * 128u + lane * 4u;
    if (row >= p.num_rows || col + 3u >= H) return;

    device const ushort* xr = x + ulong(row) * H + col;
    float4 vx;
    if ((ulong(xr) & 7ul) == 0ul) {
        const uint2 raw = *(device const uint2*)xr;
        vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    } else {
        vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
    }
    const half4 sh0 = *(device const half4*)(suh_13 + col);
    const half4 sh1 = *(device const half4*)(suh_13 + ulong(H) + col);
    const float4 h0 = exl3_had128_sg(float4(vx.x * float(sh0.x), vx.y * float(sh0.y),
                                            vx.z * float(sh0.z), vx.w * float(sh0.w)), lane);
    const float4 h1 = exl3_had128_sg(float4(vx.x * float(sh1.x), vx.y * float(sh1.y),
                                            vx.z * float(sh1.z), vx.w * float(sh1.w)), lane);
    *(device half4*)(x_rot + ulong(row) * H + col) =
        half4(exl3_f32_to_half_safe(h0.x), exl3_f32_to_half_safe(h0.y),
              exl3_f32_to_half_safe(h0.z), exl3_f32_to_half_safe(h0.w));
    *(device half4*)(x_rot + (ulong(p.num_rows) + row) * H + col) =
        half4(exl3_f32_to_half_safe(h1.x), exl3_f32_to_half_safe(h1.y),
              exl3_f32_to_half_safe(h1.z), exl3_f32_to_half_safe(h1.w));
}

// ============================================================================
// 1b. v0.10.0 Fused 1-Dispatch `had128_in_dual_vec` + `moe_build_union` (`R = 2..16`):
//     - Eliminates 48 dispatches/step (`193d -> 145d`) with exact `gy_w13=9, gy_w2=18`, `max_w=4`,
//       0 empty TGs, 0 inner-loop barriers, and STRICT 0-BIT-DIFF!
//     - Grid = (1 + (H/128) * ceil_div(R, 8), 1, 1), TG = (256, 1, 1)
// ============================================================================
struct Exl3PrepUnionParams {
    uint num_rows;
    uint num_experts;
    uint topk;
    uint hidden_size;
    uint grid_y_w13;
    uint grid_y_w2;
    uint max_w;
    uint pad;
};

kernel void exl3_prep_had128_union(device const ushort*        x             [[buffer(0)]],
                                   device const half*          suh_13        [[buffer(1)]],
                                   device half*                x_rot         [[buffer(2)]],
                                   device const int*           expert_ids    [[buffer(3)]],
                                   device uchar*               union_buf     [[buffer(4)]],
                                   device IndirectGridArgs*    indirect_args [[buffer(5)]],
                                   constant Exl3PrepUnionParams& p           [[buffer(6)]],
                                   uint tg   [[threadgroup_position_in_grid]],
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_sg_sum[4];
    if (tg == 0u) {
        const uint R = min(p.num_rows, 16u);
        const uint E = min(p.num_experts, 128u);
        const uint K = p.topk;
        const uint max_w = (p.max_w != 0u) ? p.max_w : 4u;

        uint max_dup_in_row = 0u;
        uint total_chunks   = 0u;
        if (tid < E) {
            for (uint r = 0u; r < R; ++r) {
                uint dup = 0u;
                for (uint k = 0u; k < K; ++k) {
                    if (expert_ids[r * K + k] == int(tid)) ++dup;
                }
                max_dup_in_row = max(max_dup_in_row, dup);
            }
            if (max_w >= 16u) {
                total_chunks = max_dup_in_row;
            } else {
                for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
                    uint cnt_occ = 0u;
                    for (uint r = 0u; r < R; ++r) {
                        uint seen = 0u;
                        for (uint k = 0u; k < K; ++k) {
                            if (expert_ids[r * K + k] == int(tid)) {
                                if (seen == occ) { ++cnt_occ; break; }
                                ++seen;
                            }
                        }
                    }
                    total_chunks += (cnt_occ + max_w - 1u) / max_w;
                }
            }
        }
        const uint sg_pre = simd_prefix_exclusive_sum(total_chunks);
        const uint sg_tot = simd_sum(total_chunks);
        if (sg < 4u && lane == 0u) s_sg_sum[sg] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid >= 128u) return;
        uint sg_base = 0u, acc = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            if (s < sg) sg_base += s_sg_sum[s];
            acc += s_sg_sum[s];
        }
        uint out_idx = sg_base + sg_pre;

        if (tid == 0u) {
            device UnionTableHeader* hdr = (device UnionTableHeader*)union_buf;
            hdr->u_count  = acc;
            hdr->num_rows = R;
            hdr->pad[0]   = 0u;
            hdr->pad[1]   = 0u;
            const uint gx = max(acc, 1u);
            indirect_args[0] = IndirectGridArgs{gx, p.grid_y_w13, 1u, 0u};
            indirect_args[1] = IndirectGridArgs{gx, p.grid_y_w2,  1u, 0u};
        }
        if (tid < E && total_chunks > 0u) {
            device UnionEntry* entries = (device UnionEntry*)(union_buf + sizeof(UnionTableHeader));
            for (uint occ = 0u; occ < max_dup_in_row; ++occ) {
                UnionEntry full_ent;
                full_ent.expert_id = tid;
                full_ent.row_mask  = 0u;
                for (uint i = 0u; i < 16u; ++i) full_ent.slot_for_row[i] = 0xFFu;
                for (uint r = 0u; r < R; ++r) {
                    uint seen = 0u;
                    for (uint k = 0u; k < K; ++k) {
                        if (expert_ids[r * K + k] == int(tid)) {
                            if (seen == occ) {
                                full_ent.row_mask |= (1u << r);
                                full_ent.slot_for_row[r] = uchar(k);
                                break;
                            }
                            ++seen;
                        }
                    }
                }
                if (max_w >= 16u) {
                    if (out_idx < 128u) entries[out_idx] = full_ent;
                    ++out_idx;
                } else {
                    uint rem = full_ent.row_mask;
                    while (rem != 0u) {
                        UnionEntry sub = full_ent;
                        uint sub_mask = 0u;
                        for (uint q = 0u; q < max_w && rem != 0u; ++q) {
                            const uint b = rem & (~rem + 1u);
                            sub_mask |= b;
                            rem ^= b;
                        }
                        sub.row_mask = sub_mask;
                        if (out_idx < 128u) entries[out_idx] = sub;
                        ++out_idx;
                    }
                }
            }
        }
        return;
    }

    const uint idx   = tg - 1u;
    const uint H     = p.hidden_size;
    const uint n_blk = H >> 7;
    const uint blk   = idx % n_blk;
    const uint r_grp = idx / n_blk;
    const uint row   = r_grp * 8u + sg;
    const uint col   = blk * 128u + lane * 4u;
    if (row >= p.num_rows || col + 3u >= H) return;

    device const ushort* xr = x + ulong(row) * H + col;
    float4 vx;
    if ((ulong(xr) & 7ul) == 0ul) {
        const uint2 raw = *(device const uint2*)xr;
        vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
    } else {
        vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
    }
    const half4 sh0 = *(device const half4*)(suh_13 + col);
    const half4 sh1 = *(device const half4*)(suh_13 + ulong(H) + col);
    const float4 h0 = exl3_had128_sg(float4(vx.x * float(sh0.x), vx.y * float(sh0.y),
                                            vx.z * float(sh0.z), vx.w * float(sh0.w)), lane);
    const float4 h1 = exl3_had128_sg(float4(vx.x * float(sh1.x), vx.y * float(sh1.y),
                                            vx.z * float(sh1.z), vx.w * float(sh1.w)), lane);
    *(device half4*)(x_rot + ulong(row) * H + col) =
        half4(exl3_f32_to_half_safe(h0.x), exl3_f32_to_half_safe(h0.y),
              exl3_f32_to_half_safe(h0.z), exl3_f32_to_half_safe(h0.w));
    *(device half4*)(x_rot + (ulong(p.num_rows) + row) * H + col) =
        half4(exl3_f32_to_half_safe(h1.x), exl3_f32_to_half_safe(h1.y),
              exl3_f32_to_half_safe(h1.z), exl3_f32_to_half_safe(h1.w));
}

// ============================================================================
// 2. R=1 Decode `w13` — 16 SGs (512 threads): SGs 0..7 = gate, SGs 8..15 = up!
//    Half the registers, contiguous single-stream DRAM reads, 1,152 active SGs!
//    Grid = (topk=8, I/128=9), TG = (512, 1, 1)
// ============================================================================
template <uint K_BITS>
inline void exl3_moe_w13_r1_impl(device const half*      x_rot,
                                 device const int*       expert_ids,
                                 device const float*     expert_wts,
                                 device const uint*      w13,
                                 device const half*      svh_13,
                                 device const half*      suh_dn,
                                 device half*            mid_rot,
                                 constant Exl3SimtParams& p,
                                 threadgroup half*       s_x,
                                 threadgroup float*      s_out,
                                 uint2 tg, uint tid, uint sg, uint lane) {
    const uint k_slot = tg.x;
    const uint nb     = tg.y;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= I) return;

    const int eid = expert_ids[k_slot];
    if (eid < 0 || uint(eid) >= p.num_experts) return;
    const uint e = uint(eid);

    // Stage BOTH x_rot streams [2, H] into TG SRAM (9 KiB total, 512 threads!)
    device const half4* x4 = (device const half4*)x_rot;
    const uint h4_2 = (H >> 2) * 2u;
    for (uint i = tid; i < h4_2; i += 512u) {
        ((threadgroup half4*)s_x)[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_p = sg >> 3;  // 0 = gate, 1 = up
    const uint sg_c = sg & 7u;  // 0..7 output tile
    constexpr uint WPT = 8u * K_BITS;
    const uint kt_gu   = H >> 4;
    const uint nb_gu   = I >> 7;
    const ulong base   = ((((ulong(e) * nb_gu + nb) * 2ul + sg_p) * kt_gu) * 8ul + sg_c) * WPT;
    const ulong stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u;
    const uint r2 = r0 + 8u;
    const uint c0 = lane >> 2;
    const uint c1 = c0 + 8u;

    threadgroup const half* sx = s_x + sg_p * H;
    device const uint* pw = w13 + base;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint kt = 0u; kt < kt_gu; kt += 4u) {
        half2 h0 = half2(0.0h), h1 = half2(0.0h);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u, pw += stride) {
            const uint k0 = (kt + u) << 4;
            const half2 xlo = *(threadgroup const half2*)(sx + k0 + r0);
            const half2 xhi = *(threadgroup const half2*)(sx + k0 + r2);
            half4 w0, w1;
            exl3_decode_tile_fast<K_BITS>(pw, lm, w0, w1);
            h0 = fma(w0.xy, xlo, fma(w0.zw, xhi, h0));
            h1 = fma(w1.xy, xlo, fma(w1.zw, xhi, h1));
        }
        a0 += float(h0.x) + float(h0.y);
        a1 += float(h1.x) + float(h1.y);
    }

    a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(2));
    a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(2));

    if ((lane & 3u) == 0u) {
        s_out[sg_p * 128u + sg_c * 16u + c0] = a0;
        s_out[sg_p * 128u + sg_c * 16u + c1] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG 0 transforms gate[0..128), SG 1 transforms up[0..128) in parallel!
    if (sg < 2u) {
        const uint col = lane * 4u;
        threadgroup float* so = s_out + sg * 128u;
        const float4 h = exl3_had128_sg(float4(so[col], so[col + 1u], so[col + 2u], so[col + 3u]), lane);
        device const half* sv = svh_13 + (ulong(e) * 2ul + sg) * I + nb * 128u + col;
        so[col + 0u] = h.x * float(sv[0]);
        so[col + 1u] = h.y * float(sv[1]);
        so[col + 2u] = h.z * float(sv[2]);
        so[col + 3u] = h.w * float(sv[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG 0 fuses SiTU(g, u) * expert_wt * suh_down -> H128 -> mid_rot!
    if (sg == 0u) {
        const uint  col = lane * 4u;
        const float wt  = expert_wts[k_slot];
        device const half* sd = suh_dn + ulong(e) * I + nb * 128u + col;
        const float4 act = float4(
            ink_situ_f32(s_out[col + 0u], s_out[128u + col + 0u], wt, p.gate_cap, p.up_cap) * float(sd[0]),
            ink_situ_f32(s_out[col + 1u], s_out[128u + col + 1u], wt, p.gate_cap, p.up_cap) * float(sd[1]),
            ink_situ_f32(s_out[col + 2u], s_out[128u + col + 2u], wt, p.gate_cap, p.up_cap) * float(sd[2]),
            ink_situ_f32(s_out[col + 3u], s_out[128u + col + 3u], wt, p.gate_cap, p.up_cap) * float(sd[3])
        );
        const float4 rot = exl3_had128_sg(act, lane);
        device half* dst = mid_rot + ulong(k_slot) * I + nb * 128u + col;
        dst[0] = exl3_f32_to_half_safe(rot.x);
        dst[1] = exl3_f32_to_half_safe(rot.y);
        dst[2] = exl3_f32_to_half_safe(rot.z);
        dst[3] = exl3_f32_to_half_safe(rot.w);
    }
}

kernel void exl3_moe_w13_r1_k2(device const half*      x_rot      [[buffer(0)]],
                               device const int*       expert_ids [[buffer(1)]],
                               device const float*     expert_wts [[buffer(2)]],
                               device const uint*      w13        [[buffer(3)]],
                               device const half*      svh_13     [[buffer(4)]],
                               device const half*      suh_dn     [[buffer(5)]],
                               device half*            mid_rot    [[buffer(6)]],
                               constant Exl3SimtParams& p         [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg  [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  s_x[4608];
    threadgroup float s_out[256];
    exl3_moe_w13_r1_impl<2u>(x_rot, expert_ids, expert_wts, w13, svh_13, suh_dn, mid_rot, p, s_x, s_out, tg, tid, sg, lane);
}

kernel void exl3_moe_w13_r1_k3(device const half*      x_rot      [[buffer(0)]],
                               device const int*       expert_ids [[buffer(1)]],
                               device const float*     expert_wts [[buffer(2)]],
                               device const uint*      w13        [[buffer(3)]],
                               device const half*      svh_13     [[buffer(4)]],
                               device const half*      suh_dn     [[buffer(5)]],
                               device half*            mid_rot    [[buffer(6)]],
                               constant Exl3SimtParams& p         [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg  [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  s_x[4608];
    threadgroup float s_out[256];
    exl3_moe_w13_r1_impl<3u>(x_rot, expert_ids, expert_wts, w13, svh_13, suh_dn, mid_rot, p, s_x, s_out, tg, tid, sg, lane);
}

// ============================================================================
// 2b. v0.10.0 Fused-Had128 R=1 `w13` — 0 `exl3_had128_in_dual` dispatch, 0 `x_rot` DRAM roundtrip,
//     0 extra barriers, 0 extra TG SRAM, 1-step weight prefetch, STRICT 0-BIT-DIFF vs R=1!
// ============================================================================
template <uint K_BITS, bool PREFETCH = false>
inline void exl3_moe_w13_r1_fhad_impl(device const ushort*    x,
                                      device const half*      suh_13,
                                      device const int*       expert_ids,
                                      device const float*     expert_wts,
                                      device const uint*      w13,
                                      device const half*      svh_13,
                                      device const half*      suh_dn,
                                      device half*            mid_rot,
                                      constant Exl3SimtParams& p,
                                      threadgroup half*       s_x,
                                      threadgroup float*      s_out,
                                      uint2 tg, uint sg, uint lane) {
    const uint k_slot = tg.x;
    const uint nb     = tg.y;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= I) return;

    const int eid = expert_ids[k_slot];
    if (eid < 0 || uint(eid) >= p.num_experts) return;
    const uint e = uint(eid);

    // All 16 SGs compute dual-stream H128(x * suh_13) directly into `s_x[2, H]` behind the EXISTING barrier!
    const uint n_blk = H >> 7;
    for (uint blk = sg; blk < n_blk; blk += 16u) {
        const uint col = blk * 128u + lane * 4u;
        device const ushort* xr = x + col;
        float4 vx;
        if ((ulong(xr) & 7ul) == 0ul) {
            const uint2 raw = *(device const uint2*)xr;
            vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
        } else {
            vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
        }
        const half4 sh0 = *(device const half4*)(suh_13 + col);
        const half4 sh1 = *(device const half4*)(suh_13 + ulong(H) + col);
        const float4 h0 = exl3_had128_sg(float4(vx.x * float(sh0.x), vx.y * float(sh0.y),
                                                vx.z * float(sh0.z), vx.w * float(sh0.w)), lane);
        const float4 h1 = exl3_had128_sg(float4(vx.x * float(sh1.x), vx.y * float(sh1.y),
                                                vx.z * float(sh1.z), vx.w * float(sh1.w)), lane);
        *(threadgroup half4*)(s_x + col)     = half4(exl3_f32_to_half_safe(h0.x), exl3_f32_to_half_safe(h0.y),
                                                     exl3_f32_to_half_safe(h0.z), exl3_f32_to_half_safe(h0.w));
        *(threadgroup half4*)(s_x + H + col) = half4(exl3_f32_to_half_safe(h1.x), exl3_f32_to_half_safe(h1.y),
                                                     exl3_f32_to_half_safe(h1.z), exl3_f32_to_half_safe(h1.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_p = sg >> 3;  // 0 = gate, 1 = up
    const uint sg_c = sg & 7u;  // 0..7 output tile
    constexpr uint WPT = 8u * K_BITS;
    const uint kt_gu   = H >> 4;
    const uint nb_gu   = I >> 7;
    const ulong base   = ((((ulong(e) * nb_gu + nb) * 2ul + sg_p) * kt_gu) * 8ul + sg_c) * WPT;
    const ulong stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u;
    const uint r2 = r0 + 8u;
    const uint c0 = lane >> 2;
    const uint c1 = c0 + 8u;

    threadgroup const half* sx = s_x + sg_p * H;
    device const uint* pw = w13 + base;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (PREFETCH) {
        uint wa = pw[lm.idx0];
        uint wb = pw[lm.idx1];
        pw += stride;
        for (uint kt = 0u; kt < kt_gu; kt += 4u) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u) {
                uint wa_n = 0u, wb_n = 0u;
                if (u < 3u || (kt + 4u < kt_gu)) {
                    wa_n = pw[lm.idx0];
                    wb_n = pw[lm.idx1];
                    pw += stride;
                }
                const uint k0 = (kt + u) << 4;
                const half2 xlo = *(threadgroup const half2*)(sx + k0 + r0);
                const half2 xhi = *(threadgroup const half2*)(sx + k0 + r2);
                half4 w0, w1;
                exl3_decode_words_fast<K_BITS>(wa, wb, lm, w0, w1);
                h0 = fma(w0.xy, xlo, fma(w0.zw, xhi, h0));
                h1 = fma(w1.xy, xlo, fma(w1.zw, xhi, h1));
                wa = wa_n; wb = wb_n;
            }
            a0 += float(h0.x) + float(h0.y);
            a1 += float(h1.x) + float(h1.y);
        }
    } else {
        for (uint kt = 0u; kt < kt_gu; kt += 4u) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u, pw += stride) {
                const uint k0 = (kt + u) << 4;
                const half2 xlo = *(threadgroup const half2*)(sx + k0 + r0);
                const half2 xhi = *(threadgroup const half2*)(sx + k0 + r2);
                half4 w0, w1;
                exl3_decode_tile_fast<K_BITS>(pw, lm, w0, w1);
                h0 = fma(w0.xy, xlo, fma(w0.zw, xhi, h0));
                h1 = fma(w1.xy, xlo, fma(w1.zw, xhi, h1));
            }
            a0 += float(h0.x) + float(h0.y);
            a1 += float(h1.x) + float(h1.y);
        }
    }

    a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(2));
    a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(2));

    if ((lane & 3u) == 0u) {
        s_out[sg_p * 128u + sg_c * 16u + c0] = a0;
        s_out[sg_p * 128u + sg_c * 16u + c1] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const uint col = lane * 4u;
        threadgroup float* so = s_out + sg * 128u;
        const float4 h = exl3_had128_sg(float4(so[col], so[col + 1u], so[col + 2u], so[col + 3u]), lane);
        device const half* sv = svh_13 + (ulong(e) * 2ul + sg) * I + nb * 128u + col;
        so[col + 0u] = h.x * float(sv[0]);
        so[col + 1u] = h.y * float(sv[1]);
        so[col + 2u] = h.z * float(sv[2]);
        so[col + 3u] = h.w * float(sv[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint  col = lane * 4u;
        const float wt  = expert_wts[k_slot];
        device const half* sd = suh_dn + ulong(e) * I + nb * 128u + col;
        const float4 act = float4(
            ink_situ_f32(s_out[col + 0u], s_out[128u + col + 0u], wt, p.gate_cap, p.up_cap) * float(sd[0]),
            ink_situ_f32(s_out[col + 1u], s_out[128u + col + 1u], wt, p.gate_cap, p.up_cap) * float(sd[1]),
            ink_situ_f32(s_out[col + 2u], s_out[128u + col + 2u], wt, p.gate_cap, p.up_cap) * float(sd[2]),
            ink_situ_f32(s_out[col + 3u], s_out[128u + col + 3u], wt, p.gate_cap, p.up_cap) * float(sd[3])
        );
        const float4 rot = exl3_had128_sg(act, lane);
        *(device half4*)(mid_rot + ulong(k_slot) * I + nb * 128u + col) =
            half4(exl3_f32_to_half_safe(rot.x), exl3_f32_to_half_safe(rot.y),
                  exl3_f32_to_half_safe(rot.z), exl3_f32_to_half_safe(rot.w));
    }
}

kernel void exl3_moe_w13_r1_k2_fhad(device const ushort*    x          [[buffer(0)]],
                                    device const half*      suh_13     [[buffer(1)]],
                                    device const int*       expert_ids [[buffer(2)]],
                                    device const float*     expert_wts [[buffer(3)]],
                                    device const uint*      w13        [[buffer(4)]],
                                    device const half*      svh_13     [[buffer(5)]],
                                    device const half*      suh_dn     [[buffer(6)]],
                                    device half*            mid_rot    [[buffer(7)]],
                                    constant Exl3SimtParams& p         [[buffer(8)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half  s_x[4608];
    alignas(16) threadgroup float s_out[256];
    exl3_moe_w13_r1_fhad_impl<2u, true>(x, suh_13, expert_ids, expert_wts, w13, svh_13, suh_dn, mid_rot, p, s_x, s_out, tg, sg, lane);
}

kernel void exl3_moe_w13_r1_k3_fhad(device const ushort*    x          [[buffer(0)]],
                                    device const half*      suh_13     [[buffer(1)]],
                                    device const int*       expert_ids [[buffer(2)]],
                                    device const float*     expert_wts [[buffer(3)]],
                                    device const uint*      w13        [[buffer(4)]],
                                    device const half*      svh_13     [[buffer(5)]],
                                    device const half*      suh_dn     [[buffer(6)]],
                                    device half*            mid_rot    [[buffer(7)]],
                                    constant Exl3SimtParams& p         [[buffer(8)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half  s_x[4608];
    alignas(16) threadgroup float s_out[256];
    exl3_moe_w13_r1_fhad_impl<3u, false>(x, suh_13, expert_ids, expert_wts, w13, svh_13, suh_dn, mid_rot, p, s_x, s_out, tg, sg, lane);
}

// ============================================================================
// 3. R=1 Decode `w2` — 8 SGs (256 threads, bit-exact with w2_union!) + Fused Last-TG Combine & TAIL=1!
//    Grid = (topk=8, H/128=18) = 144 TGs * 8 SGs = 1,152 SGs (29 SGs/core), TG = (256, 1, 1)
// ============================================================================
template <uint K_BITS>
inline void exl3_moe_w2_r1_impl(device const half*      mid_rot,
                                device const int*       expert_ids,
                                device const uint*      w2,
                                device const half*      svh_dn,
                                device ushort*          y_pair,
                                device atomic_uint*     tile_ctr,
                                device ushort*          out_moe,
                                device const ushort*    sconv_w,
                                device ushort*          conv_ring,
                                device const ushort*    attn_out,
                                device ushort*          blocks,
                                device ushort*          partial,
                                constant Exl3SimtParams& p,
                                threadgroup half*       s_m,
                                threadgroup float*      s_out,
                                threadgroup uint*       s_last,
                                uint2 tg, uint tid, uint sg, uint lane) {
    const uint k_slot = tg.x;
    const uint nb     = tg.y;
    const uint H      = p.hidden_size;
    const uint I      = p.inter_size;
    if (k_slot >= p.topk || nb * 128u >= H) return;

    const int eid = expert_ids[k_slot];
    if (eid >= 0 && uint(eid) < p.num_experts) {
        const uint e = uint(eid);
        device const half4* m4 = (device const half4*)(mid_rot + ulong(k_slot) * I);
        const uint i4 = I >> 2;
        for (uint i = tid; i < i4; i += 256u) {
            ((threadgroup half4*)s_m)[i] = m4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint WPT = 8u * K_BITS;
        const uint kt_dn   = I >> 4;
        const uint nb_dn   = H >> 7;
        const ulong base_d = (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
        const ulong stride = 8ul * WPT;

        const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
        const uint r0 = (lane & 3u) * 2u;
        const uint r1 = r0 + 1u;
        const uint r2 = r0 + 8u;
        const uint r3 = r0 + 9u;
        const uint c0 = lane >> 2;
        const uint c1 = c0 + 8u;

        float a0 = 0.0f, a1 = 0.0f;
        device const uint* pd = w2 + base_d;
        for (uint kt = 0u; kt < kt_dn; kt += 4u) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 4u; ++u, pd += stride) {
                const uint k0 = (kt + u) << 4;
                const half4 xm = half4(s_m[k0 + r0], s_m[k0 + r1], s_m[k0 + r2], s_m[k0 + r3]);
                half4 wd0, wd1;
                exl3_decode_tile_fast<K_BITS>(pd, lm, wd0, wd1);
                h0 = fma(wd0.xy, xm.xy, fma(wd0.zw, xm.zw, h0));
                h1 = fma(wd1.xy, xm.xy, fma(wd1.zw, xm.zw, h1));
            }
            a0 += float(h0.x) + float(h0.y);
            a1 += float(h1.x) + float(h1.y);
        }

        a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(2));
        a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(2));

        if ((lane & 3u) == 0u) {
            s_out[sg * 16u + c0] = a0;
            s_out[sg * 16u + c1] = a1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint col = lane * 4u;
            const float4 raw = float4(s_out[col + 0u], s_out[col + 1u], s_out[col + 2u], s_out[col + 3u]);
            const float4 h = exl3_had128_sg(raw, lane);
            device const half* sv = svh_dn + ulong(e) * H + nb * 128u + col;
            device ushort* dst = y_pair + ulong(k_slot) * H + nb * 128u + col;
            dst[0] = f2bf(h.x * float(sv[0]));
            dst[1] = f2bf(h.y * float(sv[1]));
            dst[2] = f2bf(h.z * float(sv[2]));
            dst[3] = f2bf(h.w * float(sv[3]));
        }
    }

    // Self-resetting last-TG barrier across k_slot = 0..topk-1 for this 128-channel block:
    if (!ink_moe_rt_last(tile_ctr + nb, p.topk, tid, s_last)) return;
    if (tid < 128u) {
        const uint c = nb * 128u + tid;
        if (c < H) {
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
                exl3_apply_moe_tail_channel(1u, H, p.pos0, p.ring_rows, p.num_blocks,
                                           (p.flags & 2u) != 0u, false, p.tree_parent, c, moe_col,
                                           sconv_w, conv_ring, attn_out, blocks, partial);
            }
        }
    }
}

kernel void exl3_moe_w2_r1_k2(device const half*      mid_rot    [[buffer(0)]],
                              device const int*       expert_ids [[buffer(1)]],
                              device const uint*      w2         [[buffer(2)]],
                              device const half*      svh_dn     [[buffer(3)]],
                              device ushort*          y_pair     [[buffer(4)]],
                              device atomic_uint*     tile_ctr   [[buffer(5)]],
                              device ushort*          out_moe    [[buffer(6)]],
                              device const ushort*    sconv_w    [[buffer(7)]],
                              device ushort*          conv_ring  [[buffer(8)]],
                              device const ushort*    attn_out   [[buffer(9)]],
                              device ushort*          blocks     [[buffer(10)]],
                              device ushort*          partial    [[buffer(11)]],
                              constant Exl3SimtParams& p         [[buffer(12)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg  [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  s_m[1152];
    threadgroup float s_out[128];
    threadgroup uint  s_last;
    exl3_moe_w2_r1_impl<2u>(mid_rot, expert_ids, w2, svh_dn, y_pair, tile_ctr, out_moe,
                            sconv_w, conv_ring, attn_out, blocks, partial, p, s_m, s_out, &s_last, tg, tid, sg, lane);
}

kernel void exl3_moe_w2_r1_k3(device const half*      mid_rot    [[buffer(0)]],
                              device const int*       expert_ids [[buffer(1)]],
                              device const uint*      w2         [[buffer(2)]],
                              device const half*      svh_dn     [[buffer(3)]],
                              device ushort*          y_pair     [[buffer(4)]],
                              device atomic_uint*     tile_ctr   [[buffer(5)]],
                              device ushort*          out_moe    [[buffer(6)]],
                              device const ushort*    sconv_w    [[buffer(7)]],
                              device ushort*          conv_ring  [[buffer(8)]],
                              device const ushort*    attn_out   [[buffer(9)]],
                              device ushort*          blocks     [[buffer(10)]],
                              device ushort*          partial    [[buffer(11)]],
                              constant Exl3SimtParams& p         [[buffer(12)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg  [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  s_m[1152];
    threadgroup float s_out[128];
    threadgroup uint  s_last;
    exl3_moe_w2_r1_impl<3u>(mid_rot, expert_ids, w2, svh_dn, y_pair, tile_ctr, out_moe,
                            sconv_w, conv_ring, attn_out, blocks, partial, p, s_m, s_out, &s_last, tg, tid, sg, lane);
}

// ============================================================================
// 4. Multi-Row Union Decode / Verify (`R = 2..16` & `R = 2..32`) — 16 SGs (512 threads):
//    w13: SGs 0..7 = gate, SGs 8..15 = up (half registers, contiguous streaming!)
//    w2:  SGs 0..7 = kt[0..36), SGs 8..15 = kt[36..72) + Fused Last-TG Combine & TAIL=1!
// ============================================================================
struct UnionEntry64 {
    uint  expert_id;
    uint  pad;
    uint  row_mask_lo;
    uint  row_mask_hi;
    uchar slot_for_row[64];
}; // exact 80 bytes (matches `ink_moe_build_union64`)

template <uint K_BITS, uint MAX_W, typename ENTRY_T = UnionEntry, uint MAX_R = 16u>
inline void exl3_moe_w13_union_impl(device const half*      x_rot,
                                    device const float*     expert_wts,
                                    device const uchar*     union_buf,
                                    device const uint*      w13,
                                    device const half*      svh_13,
                                    device const half*      suh_dn,
                                    device half*            mid_rot,
                                    constant Exl3SimtParams& p,
                                    threadgroup float*      s_g,
                                    threadgroup float*      s_u,
                                    uint2 tg, uint sg, uint lane) {
    const uint nb = tg.y;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint R  = p.num_rows;
    if (nb * 128u >= I) return;
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
    device const ENTRY_T& ent = entries[tg.x];
    const uint e  = ent.expert_id;
    uint m_lo = 0u, m_hi = 0u;
    if constexpr (MAX_R > 32u) {
        const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
        const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
        m_lo = ent.row_mask_lo & rmask_lo;
        m_hi = ent.row_mask_hi & rmask_hi;
    } else {
        const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
        m_lo = ent.row_mask & ((R >= MAX_R) ? full_rmask : ((1u << R) - 1u));
    }
    if ((m_lo | m_hi) == 0u || e >= p.num_experts) return;

    const uint sg_p = sg >> 3;  // 0 = gate, 1 = up
    const uint sg_c = sg & 7u;
    constexpr uint WPT = 8u * K_BITS;
    const uint kt_gu   = H >> 4;
    const uint nb_gu   = I >> 7;
    const ulong base   = ((((ulong(e) * nb_gu + nb) * 2ul + sg_p) * kt_gu) * 8ul + sg_c) * WPT;
    const ulong stride = 8ul * WPT;
    device const half* x_stream = x_rot + ulong(sg_p) * R * H;
    threadgroup float* s_dst    = (sg_p == 0u) ? s_g : s_u;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u;
    const uint r2 = r0 + 8u;
    const uint c0 = lane >> 2;
    const uint c1 = c0 + 8u;

    while ((m_lo | m_hi) != 0u) {
        uint row_idx[MAX_W];
        uint pair_idx[MAX_W];
        uint wcnt = 0u;
        while ((m_lo | m_hi) != 0u && wcnt < MAX_W) {
            uint rr;
            if (m_lo != 0u) { rr = uint(ctz(m_lo));       m_lo &= (m_lo - 1u); }
            else            { rr = 32u + uint(ctz(m_hi)); m_hi &= (m_hi - 1u); }
            row_idx[wcnt]  = rr;
            pair_idx[wcnt] = rr * p.topk + uint(ent.slot_for_row[rr]);
            ++wcnt;
        }
        for (uint q = wcnt; q < MAX_W; ++q) {
            row_idx[q]  = row_idx[0];
            pair_idx[q] = pair_idx[0];
        }

        float a0[MAX_W], a1[MAX_W];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < MAX_W; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

        device const uint* pw = w13 + base;
        auto run_w13_q = [&](auto q_tag) {
            constexpr uint Q = decltype(q_tag)::value;
            device const half* xp[Q];
            half2 h0[Q], h1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                xp[q] = x_stream + ulong(row_idx[q]) * H;
                h0[q] = half2(0.0h); h1[q] = half2(0.0h);
            }
            for (uint kt = 0u; kt < kt_gu; ++kt, pw += stride) {
                const uint k0 = kt << 4;
                half4 w0, w1;
                exl3_decode_tile_fast<K_BITS>(pw, lm, w0, w1);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    device const half* xr = xp[q] + k0;
                    const half2 xlo = *(device const half2*)(xr + r0);
                    const half2 xhi = *(device const half2*)(xr + r2);
                    h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                    h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                }
                if ((kt & 3u) == 3u) {
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                        h0[q] = half2(0.0h); h1[q] = half2(0.0h);
                    }
                }
            }
        };
        if (wcnt == 1u) {
            run_w13_q(integral_constant<uint, 1u>{});
        } else if (wcnt == 2u) {
            run_w13_q(integral_constant<uint, 2u>{});
        } else if (wcnt == 3u) {
            run_w13_q(integral_constant<uint, 3u>{});
        } else if (wcnt == 4u) {
            run_w13_q(integral_constant<uint, 4u>{});
        } else {
            half2 h0[MAX_W], h1[MAX_W];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < MAX_W; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
            for (uint kt = 0u; kt < kt_gu; ++kt, pw += stride) {
                const uint k0 = kt << 4;
                half4 w0, w1;
                exl3_decode_tile_fast<K_BITS>(pw, lm, w0, w1);
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < MAX_W; ++q) {
                    if (q < wcnt) {
                        device const half* xr = x_stream + ulong(row_idx[q]) * H + k0;
                        const half2 xlo = *(device const half2*)(xr + r0);
                        const half2 xhi = *(device const half2*)(xr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                }
                if ((kt & 3u) == 3u) {
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < MAX_W; ++q) {
                        if (q < wcnt) {
                            a0[q] += float(h0[q].x) + float(h0[q].y);
                            a1[q] += float(h1[q].x) + float(h1[q].y);
                            h0[q] = half2(0.0h); h1[q] = half2(0.0h);
                        }
                    }
                }
            }
        }

        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < MAX_W; ++q) {
            if (q < wcnt) {
                a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                if ((lane & 3u) == 0u) {
                    s_dst[q * 128u + sg_c * 16u + c0] = a0[q];
                    s_dst[q * 128u + sg_c * 16u + c1] = a1[q];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SGs 0..wcnt-1 finish all rows in parallel: H128(g)*svh_g, H128(u)*svh_u -> SiTU * wt * suh_dn -> H128!
        if (sg < wcnt) {
            const uint col = lane * 4u;
            threadgroup const float* sgr = s_g + sg * 128u;
            threadgroup const float* sur = s_u + sg * 128u;
            const float4 hg = exl3_had128_sg(float4(sgr[col], sgr[col + 1u], sgr[col + 2u], sgr[col + 3u]), lane);
            const float4 hu = exl3_had128_sg(float4(sur[col], sur[col + 1u], sur[col + 2u], sur[col + 3u]), lane);
            device const half* svg = svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col;
            device const half* svu = svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col;
            device const half* sd  = suh_dn + ulong(e) * I + nb * 128u + col;
            const uint  pi = pair_idx[sg];
            const float wt = expert_wts[pi];
            const float4 act = float4(
                ink_situ_f32(hg.x * float(svg[0]), hu.x * float(svu[0]), wt, p.gate_cap, p.up_cap) * float(sd[0]),
                ink_situ_f32(hg.y * float(svg[1]), hu.y * float(svu[1]), wt, p.gate_cap, p.up_cap) * float(sd[1]),
                ink_situ_f32(hg.z * float(svg[2]), hu.z * float(svu[2]), wt, p.gate_cap, p.up_cap) * float(sd[2]),
                ink_situ_f32(hg.w * float(svg[3]), hu.w * float(svu[3]), wt, p.gate_cap, p.up_cap) * float(sd[3])
            );
            const float4 rot = exl3_had128_sg(act, lane);
            device half* dst = mid_rot + ulong(pi) * I + nb * 128u + col;
            dst[0] = exl3_f32_to_half_safe(rot.x);
            dst[1] = exl3_f32_to_half_safe(rot.y);
            dst[2] = exl3_f32_to_half_safe(rot.z);
            dst[3] = exl3_f32_to_half_safe(rot.w);
        }
        if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void exl3_moe_w13_union_k2_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                     device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                     device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                     device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<2u, 4u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union_k2_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                     device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                     device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                     device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<2u, 8u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union_k3_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                     device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                     device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                     device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<3u, 4u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union_k3_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                     device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                     device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                     device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<3u, 8u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union32_k2_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<2u, 4u, UnionEntry32, 32u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union32_k2_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<2u, 8u, UnionEntry32, 32u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union32_k3_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<3u, 4u, UnionEntry32, 32u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union32_k3_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<3u, 8u, UnionEntry32, 32u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union64_k2_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<2u, 4u, UnionEntry64, 64u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union64_k2_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<2u, 8u, UnionEntry64, 64u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union64_k3_r4(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[4 * 128];
    threadgroup float s_u[4 * 128];
    exl3_moe_w13_union_impl<3u, 4u, UnionEntry64, 64u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}
kernel void exl3_moe_w13_union64_k3_r8(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],
                                       device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],
                                       device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],
                                       device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_g[8 * 128];
    threadgroup float s_u[8 * 128];
    exl3_moe_w13_union_impl<3u, 8u, UnionEntry64, 64u>(x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);
}

template <uint K_BITS, uint MAX_W, typename ENTRY_T = UnionEntry, uint MAX_R = 16u>
inline void exl3_moe_w2_union_impl(device const half*      mid_rot,
                                   device const uchar*     union_buf,
                                   device const uint*      w2,
                                   device const half*      svh_dn,
                                   coherent(device) device ushort* y_pair,
                                   device atomic_uint*     tile_ctr,
                                   device const int*       expert_ids,
                                   device ushort*          out_moe,
                                   device const ushort*    sconv_w,
                                   device ushort*          conv_ring,
                                   device const ushort*    attn_out,
                                   device ushort*          blocks,
                                   device ushort*          partial,
                                   constant Exl3SimtParams& p,
                                   threadgroup float*      s_out, // [MAX_W * 128]
                                   threadgroup uint*       s_last,
                                   uint2 tg, uint tid, uint sg, uint lane) {
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_count = hdr->u_count;
    const uint nb = tg.y;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint R  = p.num_rows;
    if (nb * 128u >= H) return;
    if (u_count == 0u) {
        if (tg.x != 0u) return;
    } else if (tg.x >= u_count) {
        return;
    }

    if (u_count > 0u) {
        device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
        device const ENTRY_T& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_lo = 0u, m_hi = 0u;
        if constexpr (MAX_R > 32u) {
            const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
            const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
            m_lo = ent.row_mask_lo & rmask_lo;
            m_hi = ent.row_mask_hi & rmask_hi;
        } else {
            const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
            m_lo = ent.row_mask & ((R >= MAX_R) ? full_rmask : ((1u << R) - 1u));
        }
        if ((m_lo | m_hi) != 0u && e < p.num_experts) {
            constexpr uint WPT = 8u * K_BITS;
            const uint kt_dn   = I >> 4;
            const uint nb_dn   = H >> 7;
            const ulong base_d = (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
            const ulong stride = 8ul * WPT;

            const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
            const uint r0 = (lane & 3u) * 2u;
            const uint r2 = r0 + 8u;
            const uint c0 = lane >> 2;
            const uint c1 = c0 + 8u;

            while ((m_lo | m_hi) != 0u) {
                uint pair_idx[MAX_W];
                uint wcnt = 0u;
                while ((m_lo | m_hi) != 0u && wcnt < MAX_W) {
                    uint rr;
                    if (m_lo != 0u) { rr = uint(ctz(m_lo));       m_lo &= (m_lo - 1u); }
                    else            { rr = 32u + uint(ctz(m_hi)); m_hi &= (m_hi - 1u); }
                    pair_idx[wcnt] = rr * p.topk + uint(ent.slot_for_row[rr]);
                    ++wcnt;
                }
                for (uint q = wcnt; q < MAX_W; ++q) pair_idx[q] = pair_idx[0];

                float a0[MAX_W], a1[MAX_W];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < MAX_W; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

                device const uint* pd = w2 + base_d;
                auto run_w2_q = [&](auto q_tag) {
                    constexpr uint Q = decltype(q_tag)::value;
                    device const half* mp[Q];
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        mp[q] = mid_rot + ulong(pair_idx[q]) * I;
                        h0[q] = half2(0.0h); h1[q] = half2(0.0h);
                    }
                    for (uint kt = 0u; kt < kt_dn; ++kt, pd += stride) {
                        const uint k0 = kt << 4;
                        half4 wd0, wd1;
                        exl3_decode_tile_fast<K_BITS>(pd, lm, wd0, wd1);
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* mr = mp[q] + k0;
                            const half2 xlo = *(device const half2*)(mr + r0);
                            const half2 xhi = *(device const half2*)(mr + r2);
                            h0[q] = fma(wd0.xy, xlo, fma(wd0.zw, xhi, h0[q]));
                            h1[q] = fma(wd1.xy, xlo, fma(wd1.zw, xhi, h1[q]));
                        }
                        if ((kt & 3u) == 3u) {
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < Q; ++q) {
                                a0[q] += float(h0[q].x) + float(h0[q].y);
                                a1[q] += float(h1[q].x) + float(h1[q].y);
                                h0[q] = half2(0.0h); h1[q] = half2(0.0h);
                            }
                        }
                    }
                };
                if (wcnt == 1u) {
                    run_w2_q(integral_constant<uint, 1u>{});
                } else if (wcnt == 2u) {
                    run_w2_q(integral_constant<uint, 2u>{});
                } else if (wcnt == 3u) {
                    run_w2_q(integral_constant<uint, 3u>{});
                } else if (wcnt == 4u) {
                    run_w2_q(integral_constant<uint, 4u>{});
                } else {
                    half2 h0[MAX_W], h1[MAX_W];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < MAX_W; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    for (uint kt = 0u; kt < kt_dn; ++kt, pd += stride) {
                        const uint k0 = kt << 4;
                        half4 wd0, wd1;
                        exl3_decode_tile_fast<K_BITS>(pd, lm, wd0, wd1);
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < MAX_W; ++q) {
                            if (q < wcnt) {
                                device const half* mr = mid_rot + ulong(pair_idx[q]) * I + k0;
                                const half2 xlo = *(device const half2*)(mr + r0);
                                const half2 xhi = *(device const half2*)(mr + r2);
                                h0[q] = fma(wd0.xy, xlo, fma(wd0.zw, xhi, h0[q]));
                                h1[q] = fma(wd1.xy, xlo, fma(wd1.zw, xhi, h1[q]));
                            }
                        }
                        if ((kt & 3u) == 3u) {
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < MAX_W; ++q) {
                                if (q < wcnt) {
                                    a0[q] += float(h0[q].x) + float(h0[q].y);
                                    a1[q] += float(h1[q].x) + float(h1[q].y);
                                    h0[q] = half2(0.0h); h1[q] = half2(0.0h);
                                }
                            }
                        }
                    }
                }

                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < MAX_W; ++q) {
                    if (q < wcnt) {
                        a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                        a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                        if ((lane & 3u) == 0u) {
                            s_out[q * 128u + sg * 16u + c0] = a0[q];
                            s_out[q * 128u + sg * 16u + c1] = a1[q];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < wcnt) {
                    const uint col = lane * 4u;
                    threadgroup const float* sor = s_out + sg * 128u;
                    const float4 raw = float4(sor[col + 0u], sor[col + 1u], sor[col + 2u], sor[col + 3u]);
                    const float4 h = exl3_had128_sg(raw, lane);
                    device const half* sv = svh_dn + ulong(e) * H + nb * 128u + col;
                    coherent(device) device ushort* dst = y_pair + ulong(pair_idx[sg]) * H + nb * 128u + col;
                    dst[0] = f2bf(h.x * float(sv[0]));
                    dst[1] = f2bf(h.y * float(sv[1]));
                    dst[2] = f2bf(h.z * float(sv[2]));
                    dst[3] = f2bf(h.w * float(sv[3]));
                }
                if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Self-resetting last-TG combine + optional TAIL=1 across all u_count expert TGs!
    if (u_count > 1u && !ink_moe_rt_last(tile_ctr + nb, u_count, tid, s_last)) return;
    if (u_count <= 1u) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint R_cap = min(R, MAX_R);
    const bool fuse_tail = (p.flags & 1u) != 0u;
    if (!fuse_tail) {
        const uint c_loc = tid & 127u;
        const uint r_grp = tid >> 7; // 0 or 1 across 256 threads!
        const uint c = nb * 128u + c_loc;
        if (c < H) {
            for (uint r = r_grp; r < R_cap; r += 2u) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                out_moe[ulong(r) * H + c] = f2bf(sum_c);
            }
        }
    } else if (tid < 128u) {
        const uint c = nb * 128u + tid;
        if (c < H) {
            ushort moe_col[MAX_R];
            for (uint r = 0u; r < R_cap; ++r) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                moe_col[r] = f2bf(sum_c);
            }
            exl3_apply_moe_tail_channel(R_cap, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

#define DEFINE_EXL3_W2_UNION(NAME, KBITS, MAXW, ENTRY_T, MAXR)                                            \
kernel void NAME(device const half* mid_rot [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],   \
                 device const uint* w2 [[buffer(2)]], device const half* svh_dn [[buffer(3)]],            \
                 coherent(device) device ushort* y_pair [[buffer(4)]], device atomic_uint* tile_ctr [[buffer(5)]], \
                 device const int* expert_ids [[buffer(6)]], device ushort* out_moe [[buffer(7)]],        \
                 device const ushort* sconv_w [[buffer(8)]], device ushort* conv_ring [[buffer(9)]],      \
                 device const ushort* attn_out [[buffer(10)]], device ushort* blocks [[buffer(11)]],      \
                 device ushort* partial [[buffer(12)]], constant Exl3SimtParams& p [[buffer(13)]],        \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],     \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {   \
    threadgroup float s_out[(MAXW) * 128];                                                                \
    threadgroup uint  s_last;                                                                             \
    exl3_moe_w2_union_impl<(KBITS), (MAXW), ENTRY_T, (MAXR)>(mid_rot, union_buf, w2, svh_dn, y_pair,      \
                                            tile_ctr, expert_ids, out_moe, sconv_w, conv_ring, attn_out,  \
                                            blocks, partial, p, s_out, &s_last, tg, tid, sg, lane);       \
}

DEFINE_EXL3_W2_UNION(exl3_moe_w2_union_k2_r4,   2u, 4u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union_k2_r8,   2u, 8u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union_k3_r4,   3u, 4u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union_k3_r8,   3u, 8u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union32_k2_r4, 2u, 4u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union32_k2_r8, 2u, 8u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union32_k3_r4, 3u, 4u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union32_k3_r8, 3u, 8u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union64_k2_r4, 2u, 4u, UnionEntry64, 64u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union64_k2_r8, 2u, 8u, UnionEntry64, 64u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union64_k3_r4, 3u, 4u, UnionEntry64, 64u)
DEFINE_EXL3_W2_UNION(exl3_moe_w2_union64_k3_r8, 3u, 8u, UnionEntry64, 64u)

// ============================================================================
// 4b. v0.8.0 High-Occupancy 8-SG (`256T`, 4 KiB -> 32/32 SGs/core!) Software-Pipelined
//     IEEE-Strict (`0`-Bit-Diff vs `R=1`!) EXL3 Union `w13` & `w2` (`MAX_W = 4`):
//     - `w13`: 8 SGs (256T) run gate -> `s_g`, up -> `s_u`, 1 barrier, vectorized `half4` epilogue!
//     - `w2`:  8 SGs (256T) with 4x unroll + `wa_n/wb_n` prefetch + `ushort4` store!
// ============================================================================
template <uint K_BITS, typename ENTRY_T = UnionEntry, uint MAX_R = 16u>
inline void exl3_moe_w13_union_8sg_impl(device const half*       x_rot,
                                        device const float*      expert_wts,
                                        device const uchar*      union_buf,
                                        device const uint*       w13,
                                        device const half*       svh_13,
                                        device const half*       suh_dn,
                                        device half*             mid_rot,
                                        constant Exl3SimtParams& p,
                                        threadgroup float*       s_g,
                                        threadgroup float*       s_u,
                                        uint2 tg, uint sg, uint lane) {
    const uint nb = tg.y;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint R  = p.num_rows;
    if (nb * 128u >= I) return;
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
    device const ENTRY_T& ent = entries[tg.x];
    const uint e  = ent.expert_id;
    uint m_lo = 0u, m_hi = 0u;
    if constexpr (MAX_R > 32u) {
        const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
        const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
        m_lo = ent.row_mask_lo & rmask_lo;
        m_hi = ent.row_mask_hi & rmask_hi;
    } else {
        const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
        m_lo = ent.row_mask & ((R >= MAX_R) ? full_rmask : ((1u << R) - 1u));
    }
    if ((m_lo | m_hi) == 0u || e >= p.num_experts) return;

    constexpr uint WPT = 8u * K_BITS;
    const uint kt_gu   = H >> 4;
    const uint nb_gu   = I >> 7;
    const ulong stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u;
    const uint r2 = r0 + 8u;
    const uint c0 = lane >> 2;
    const uint c1 = c0 + 8u;

    while ((m_lo | m_hi) != 0u) {
        uint row_idx[4];
        uint pair_idx[4];
        uint wcnt = 0u;
        while ((m_lo | m_hi) != 0u && wcnt < 4u) {
            uint rr;
            if (m_lo != 0u) { rr = uint(ctz(m_lo));       m_lo &= (m_lo - 1u); }
            else            { rr = 32u + uint(ctz(m_hi)); m_hi &= (m_hi - 1u); }
            row_idx[wcnt]  = rr;
            pair_idx[wcnt] = rr * p.topk + uint(ent.slot_for_row[rr]);
            ++wcnt;
        }
        for (uint q = wcnt; q < 4u; ++q) {
            row_idx[q]  = row_idx[0];
            pair_idx[q] = pair_idx[0];
        }

        auto run_pass_q = [&](auto q_tag, uint pass, threadgroup float* s_dst) {
            constexpr uint Q = decltype(q_tag)::value;
            device const half* x_stream = x_rot + ulong(pass) * R * H;
            const ulong base = ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg) * WPT;
            device const uint* pw = w13 + base;
            uint tok_o[Q];
            float a0[Q], a1[Q];
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                tok_o[q] = row_idx[q] * H;
                a0[q] = 0.0f; a1[q] = 0.0f;
            }
            uint wa = pw[lm.idx0];
            uint wb = pw[lm.idx1];
            pw += stride;
            for (uint kt = 0u; kt < kt_gu; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint k_idx = kt + u;
                    uint wa_n = 0u, wb_n = 0u;
                    if (u < 3u || (kt + 4u < kt_gu)) {
                        wa_n = pw[lm.idx0];
                        wb_n = pw[lm.idx1];
                        pw += stride;
                    }
                    half4 w0, w1;
                    exl3_decode_words_fast<K_BITS>(wa, wb, lm, w0, w1);
                    const uint k0 = k_idx << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        device const half* xr = x_stream + tok_o[q] + k0;
                        const half2 xlo = *(device const half2*)(xr + r0);
                        const half2 xhi = *(device const half2*)(xr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < Q; ++q) {
                a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                if ((lane & 3u) == 0u) {
                    s_dst[q * 128u + sg * 16u + c0] = a0[q];
                    s_dst[q * 128u + sg * 16u + c1] = a1[q];
                }
            }
        };

        if (wcnt == 1u) {
            run_pass_q(integral_constant<uint, 1u>{}, 0u, s_g);
            run_pass_q(integral_constant<uint, 1u>{}, 1u, s_u);
        } else if (wcnt == 2u) {
            run_pass_q(integral_constant<uint, 2u>{}, 0u, s_g);
            run_pass_q(integral_constant<uint, 2u>{}, 1u, s_u);
        } else if (wcnt == 3u) {
            run_pass_q(integral_constant<uint, 3u>{}, 0u, s_g);
            run_pass_q(integral_constant<uint, 3u>{}, 1u, s_u);
        } else {
            run_pass_q(integral_constant<uint, 4u>{}, 0u, s_g);
            run_pass_q(integral_constant<uint, 4u>{}, 1u, s_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < wcnt) {
            const uint col = lane * 4u;
            const float4 g4 = *(threadgroup const float4*)(s_g + sg * 128u + col);
            const float4 u4 = *(threadgroup const float4*)(s_u + sg * 128u + col);
            const float4 hg = exl3_had128_sg(g4, lane);
            const float4 hu = exl3_had128_sg(u4, lane);
            const half4 svg = *(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col);
            const half4 svu = *(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col);
            const half4 sd  = *(device const half4*)(suh_dn + ulong(e) * I + nb * 128u + col);
            const uint  pi  = pair_idx[sg];
            const float wt  = expert_wts[pi];
            const float4 act = float4(
                ink_situ_f32(hg.x * float(svg.x), hu.x * float(svu.x), wt, p.gate_cap, p.up_cap) * float(sd.x),
                ink_situ_f32(hg.y * float(svg.y), hu.y * float(svu.y), wt, p.gate_cap, p.up_cap) * float(sd.y),
                ink_situ_f32(hg.z * float(svg.z), hu.z * float(svu.z), wt, p.gate_cap, p.up_cap) * float(sd.z),
                ink_situ_f32(hg.w * float(svg.w), hu.w * float(svu.w), wt, p.gate_cap, p.up_cap) * float(sd.w)
            );
            const float4 rot = exl3_had128_sg(act, lane);
            *(device half4*)(mid_rot + ulong(pi) * I + nb * 128u + col) =
                half4(exl3_f32_to_half_safe(rot.x), exl3_f32_to_half_safe(rot.y),
                      exl3_f32_to_half_safe(rot.z), exl3_f32_to_half_safe(rot.w));
        }
        if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_EXL3_W13_UNION_8SG(NAME, KBITS, ENTRY_T, MAXR)                                    \
kernel void NAME(device const half* x_rot [[buffer(0)]], device const float* expert_wts [[buffer(1)]],\
                 device const uchar* union_buf [[buffer(2)]], device const uint* w13 [[buffer(3)]],\
                 device const half* svh_13 [[buffer(4)]], device const half* suh_dn [[buffer(5)]],\
                 device half* mid_rot [[buffer(6)]], constant Exl3SimtParams& p [[buffer(7)]],    \
                 uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],\
                 uint lane [[thread_index_in_simdgroup]]) {                                       \
    alignas(16) threadgroup float s_g[4 * 128];                                                   \
    alignas(16) threadgroup float s_u[4 * 128];                                                   \
    exl3_moe_w13_union_8sg_impl<(KBITS), ENTRY_T, (MAXR)>(                                        \
        x_rot, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, s_g, s_u, tg, sg, lane);   \
}

DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union_8sg_k2_r4,   2u, UnionEntry,   16u)
DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union_8sg_k3_r4,   3u, UnionEntry,   16u)
DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union32_8sg_k2_r4, 2u, UnionEntry32, 32u)
DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union32_8sg_k3_r4, 3u, UnionEntry32, 32u)
DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union64_8sg_k2_r4, 2u, UnionEntry64, 64u)
DEFINE_EXL3_W13_UNION_8SG(exl3_moe_w13_union64_8sg_k3_r4, 3u, UnionEntry64, 64u)

template <uint K_BITS, typename ENTRY_T = UnionEntry, uint MAX_R = 16u>
inline void exl3_moe_w2_union_opt_impl(device const half*      mid_rot,
                                       device const uchar*     union_buf,
                                       device const uint*      w2,
                                       device const half*      svh_dn,
                                       coherent(device) device ushort* y_pair,
                                       device atomic_uint*     tile_ctr,
                                       device const int*       expert_ids,
                                       device ushort*          out_moe,
                                       device const ushort*    sconv_w,
                                       device ushort*          conv_ring,
                                       device const ushort*    attn_out,
                                       device ushort*          blocks,
                                       device ushort*          partial,
                                       constant Exl3SimtParams& p,
                                       threadgroup float*      s_out, // [4 * 128]
                                       threadgroup uint*       s_last,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    const uint nb = tg.y;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint R  = p.num_rows;
    if (nb * 128u >= H) return;
    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_count = hdr->u_count;
    if (u_count == 0u) {
        if (tg.x != 0u) return;
    } else if (tg.x >= u_count) {
        return;
    }

    if (u_count > 0u) {
        device const ENTRY_T* entries = (device const ENTRY_T*)(union_buf + sizeof(UnionTableHeader));
        device const ENTRY_T& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_lo = 0u, m_hi = 0u;
        if constexpr (MAX_R > 32u) {
            const uint rmask_lo = (R >= 32u) ? 0xFFFFFFFFu : ((1u << R) - 1u);
            const uint rmask_hi = (R >= 64u) ? 0xFFFFFFFFu : ((R > 32u) ? ((1u << (R - 32u)) - 1u) : 0u);
            m_lo = ent.row_mask_lo & rmask_lo;
            m_hi = ent.row_mask_hi & rmask_hi;
        } else {
            const uint full_rmask = (MAX_R >= 32u) ? 0xFFFFFFFFu : ((1u << (MAX_R & 31u)) - 1u);
            m_lo = ent.row_mask & ((R >= MAX_R) ? full_rmask : ((1u << R) - 1u));
        }
        if ((m_lo | m_hi) != 0u && e < p.num_experts) {
            constexpr uint WPT = 8u * K_BITS;
            const uint kt_dn   = I >> 4;
            const uint nb_dn   = H >> 7;
            const ulong base_d = (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
            const ulong stride = 8ul * WPT;

            const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
            const uint r0 = (lane & 3u) * 2u;
            const uint r2 = r0 + 8u;
            const uint c0 = lane >> 2;
            const uint c1 = c0 + 8u;

            while ((m_lo | m_hi) != 0u) {
                uint pair_idx[4];
                uint wcnt = 0u;
                while ((m_lo | m_hi) != 0u && wcnt < 4u) {
                    uint rr;
                    if (m_lo != 0u) { rr = uint(ctz(m_lo));       m_lo &= (m_lo - 1u); }
                    else            { rr = 32u + uint(ctz(m_hi)); m_hi &= (m_hi - 1u); }
                    pair_idx[wcnt] = rr * p.topk + uint(ent.slot_for_row[rr]);
                    ++wcnt;
                }
                for (uint q = wcnt; q < 4u; ++q) pair_idx[q] = pair_idx[0];

                auto run_w2_q = [&](auto q_tag) {
                    constexpr uint Q = decltype(q_tag)::value;
                    device const uint* pd = w2 + base_d;
                    uint m_o[Q];
                    float a0[Q], a1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        m_o[q] = pair_idx[q] * I;
                        a0[q] = 0.0f; a1[q] = 0.0f;
                    }
                    uint wa = pd[lm.idx0];
                    uint wb = pd[lm.idx1];
                    pd += stride;
                    for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                        half2 h0[Q], h1[Q];
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                        _Pragma("clang loop unroll(full)")
                        for (uint u = 0u; u < 4u; ++u) {
                            const uint k_idx = kt + u;
                            uint wa_n = 0u, wb_n = 0u;
                            if (u < 3u || (kt + 4u < kt_dn)) {
                                wa_n = pd[lm.idx0];
                                wb_n = pd[lm.idx1];
                                pd += stride;
                            }
                            half4 wd0, wd1;
                            exl3_decode_words_fast<K_BITS>(wa, wb, lm, wd0, wd1);
                            const uint k0 = k_idx << 4;
                            _Pragma("clang loop unroll(full)")
                            for (uint q = 0u; q < Q; ++q) {
                                device const half* mr = mid_rot + m_o[q] + k0;
                                const half2 xlo = *(device const half2*)(mr + r0);
                                const half2 xhi = *(device const half2*)(mr + r2);
                                h0[q] = fma(wd0.xy, xlo, fma(wd0.zw, xhi, h0[q]));
                                h1[q] = fma(wd1.xy, xlo, fma(wd1.zw, xhi, h1[q]));
                            }
                            wa = wa_n; wb = wb_n;
                        }
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            a0[q] += float(h0[q].x) + float(h0[q].y);
                            a1[q] += float(h1[q].x) + float(h1[q].y);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                        a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                        if ((lane & 3u) == 0u) {
                            s_out[q * 128u + sg * 16u + c0] = a0[q];
                            s_out[q * 128u + sg * 16u + c1] = a1[q];
                        }
                    }
                };

                if (wcnt == 1u)      run_w2_q(integral_constant<uint, 1u>{});
                else if (wcnt == 2u) run_w2_q(integral_constant<uint, 2u>{});
                else if (wcnt == 3u) run_w2_q(integral_constant<uint, 3u>{});
                else                 run_w2_q(integral_constant<uint, 4u>{});
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg < wcnt) {
                    const uint col = lane * 4u;
                    const float4 raw = *(threadgroup const float4*)(s_out + sg * 128u + col);
                    const float4 h   = exl3_had128_sg(raw, lane);
                    const half4  sv  = *(device const half4*)(svh_dn + ulong(e) * H + nb * 128u + col);
                    *(coherent(device) device ushort4*)(y_pair + ulong(pair_idx[sg]) * H + nb * 128u + col) =
                        ushort4(f2bf(h.x * float(sv.x)), f2bf(h.y * float(sv.y)),
                                f2bf(h.z * float(sv.z)), f2bf(h.w * float(sv.w)));
                }
                if ((m_lo | m_hi) != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (u_count > 1u && !ink_moe_rt_last(tile_ctr + nb, u_count, tid, s_last)) return;
    if (u_count <= 1u) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint R_cap = min(R, MAX_R);
    const bool fuse_tail = (p.flags & 1u) != 0u;
    if (!fuse_tail) {
        const uint c_loc = tid & 127u;
        const uint r_grp = tid >> 7;
        const uint c = nb * 128u + c_loc;
        if (c < H) {
            for (uint r = r_grp; r < R_cap; r += 2u) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                out_moe[ulong(r) * H + c] = f2bf(sum_c);
            }
        }
    } else if (tid < 128u) {
        const uint c = nb * 128u + tid;
        if (c < H) {
            ushort moe_col[MAX_R];
            for (uint r = 0u; r < R_cap; ++r) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                moe_col[r] = f2bf(sum_c);
            }
            exl3_apply_moe_tail_channel(R_cap, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

#define DEFINE_EXL3_W2_UNION_OPT(NAME, KBITS, ENTRY_T, MAXR)                                     \
kernel void NAME(device const half* mid_rot [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],\
                 device const uint* w2 [[buffer(2)]], device const half* svh_dn [[buffer(3)]],    \
                 coherent(device) device ushort* y_pair [[buffer(4)]], device atomic_uint* tile_ctr [[buffer(5)]],\
                 device const int* expert_ids [[buffer(6)]], device ushort* out_moe [[buffer(7)]],\
                 device const ushort* sconv_w [[buffer(8)]], device ushort* conv_ring [[buffer(9)]],\
                 device const ushort* attn_out [[buffer(10)]], device ushort* blocks [[buffer(11)]],\
                 device ushort* partial [[buffer(12)]], constant Exl3SimtParams& p [[buffer(13)]],\
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\
    alignas(16) threadgroup float s_out[4 * 128];                                                 \
    threadgroup uint s_last;                                                                      \
    exl3_moe_w2_union_opt_impl<(KBITS), ENTRY_T, (MAXR)>(mid_rot, union_buf, w2, svh_dn, y_pair,  \
                                            tile_ctr, expert_ids, out_moe, sconv_w, conv_ring,    \
                                            attn_out, blocks, partial, p, s_out, &s_last, tg, tid, sg, lane);\
}

DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union_opt_k2_r4,   2u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union_opt_k3_r4,   3u, UnionEntry,   16u)
DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union32_opt_k2_r4, 2u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union32_opt_k3_r4, 3u, UnionEntry32, 32u)
DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union64_opt_k2_r4, 2u, UnionEntry64, 64u)
DEFINE_EXL3_W2_UNION_OPT(exl3_moe_w2_union64_opt_k3_r4, 3u, UnionEntry64, 64u)

// ============================================================================
// 5. Grouped Prefill NAX (`T >= 17`): Metal 4 `mpp::tensor_ops::matmul2d` (`half x half -> float`)
//    BM = 32, BN = 128, BK = 16, NSG = 8 (256 threads) with hoisted Exl3LaneMap!
// ============================================================================
template <uint K_BITS>
inline void exl3_moe_nax_gu_impl(device const half*     x_rot,
                                 device const int*      pairs,
                                 device const int*      off,
                                 device const int*      tiles,
                                 device const uint*     w13,
                                 device const half*     svh_13,
                                 device const half*     suh_dn,
                                 device const float*    expert_wts,
                                 device half*           mid_rot,
                                 device const uint2*    tile_map,
                                 constant Exl3NaxParams& p,
                                 threadgroup uchar*     s_work,
                                 threadgroup half*      s_g_out,
                                 threadgroup float*     s_wt,
                                 threadgroup uint*      s_tok,
                                 uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BM   = 32u, BN = 128u, BK = 16u;
    constexpr uint SM   = 16u, SN = 32u;
    constexpr uint LD_A = 24u, LD_B = 24u, LD_C = 128u;
    constexpr uint WPT  = 8u * K_BITS;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint T  = p.num_rows;
    const uint nb = tg.x;
    if (nb * BN >= I) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!exl3_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    if (tid < rows) {
        const uint pr = uint(pairs[s0 + tid]);
        s_tok[tid] = pr / p.topk;
        s_wt[tid]  = expert_wts[pr];
    } else if (tid < BM) {
        s_tok[tid] = 0u;
        s_wt[tid]  = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half* s_A = (threadgroup half*)s_work;
    threadgroup half* s_B = (threadgroup half*)(s_work + BM * LD_A * 2u);
    threadgroup half* s_u_out = (threadgroup half*)s_work;

    const uint sr = (sg >> 2) * SM;
    const uint sc = (sg & 3u) * SN;
    const uint kt_gu = H >> 4;
    const uint nb_gu = I >> 7;
    const ulong tile_stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r1 = r0 + 1u, r2 = r0 + 8u, r3 = r0 + 9u;
    const uint c0 = lane >> 2, c1 = c0 + 8u;

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ten_a = tensor<threadgroup half, extents<int, int(BK), int(SM)>, tensor_inline>;
    using ten_b = tensor<threadgroup half, extents<int, int(BK), int(SN)>, tensor_inline>;
    array<int, 2> st_a = {1, int(LD_A)};
    array<int, 2> st_b = {1, int(LD_B)};

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg) * WPT;

        for (uint kt = 0u; kt < kt_gu; ++kt, pw += tile_stride) {
            const uint k0 = kt << 4;
            {
                const uint rm = tid >> 3;
                const uint ck = (tid & 7u) << 1;
                if (rm < rows) {
                    device const half* xr = x_stream + ulong(s_tok[rm]) * H + k0 + ck;
                    s_A[rm * LD_A + ck + 0u] = xr[0];
                    s_A[rm * LD_A + ck + 1u] = xr[1];
                } else {
                    s_A[rm * LD_A + ck + 0u] = half(0.0h);
                    s_A[rm * LD_A + ck + 1u] = half(0.0h);
                }
            }
            {
                half4 w0, w1;
                exl3_decode_tile_fast<K_BITS>(pw, lm, w0, w1);
                const uint n0 = sg * 16u + c0;
                const uint n1 = sg * 16u + c1;
                s_B[n0 * LD_B + r0] = w0.x; s_B[n0 * LD_B + r1] = w0.y;
                s_B[n0 * LD_B + r2] = w0.z; s_B[n0 * LD_B + r3] = w0.w;
                s_B[n1 * LD_B + r0] = w1.x; s_B[n1 * LD_B + r1] = w1.y;
                s_B[n1 * LD_B + r2] = w1.z; s_B[n1 * LD_B + r3] = w1.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ten_a tA(s_A + sr * LD_A, extents<int, int(BK), int(SM)>(), st_a);
            ten_b tB(s_B + sc * LD_B, extents<int, int(BK), int(SN)>(), st_b);
            op.run(tA, tB, ct);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup half* dst_buf = (pass == 0u) ? s_g_out : s_u_out;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                dst_buf[(sr + uint(coords[1])) * LD_C + (sc + uint(coords[0]))] = exl3_f32_to_half_safe(ct[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint col = lane * 4u;
    device const half* svg = svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * BN + col;
    device const half* svu = svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * BN + col;
    device const half* sd  = suh_dn + ulong(e) * I + nb * BN + col;
    const float4 vg_sc = float4(svg[0], svg[1], svg[2], svg[3]);
    const float4 vu_sc = float4(svu[0], svu[1], svu[2], svu[3]);
    const float4 sd_sc = float4(sd[0],  sd[1],  sd[2],  sd[3]);

    for (uint r = sg; r < rows; r += 8u) {
        threadgroup const half* gp = s_g_out + r * LD_C + col;
        threadgroup const half* up = s_u_out + r * LD_C + col;
        const float4 hg = exl3_had128_sg(float4(gp[0], gp[1], gp[2], gp[3]), lane) * vg_sc;
        const float4 hu = exl3_had128_sg(float4(up[0], up[1], up[2], up[3]), lane) * vu_sc;
        const float  wt = s_wt[r];
        const float4 act = float4(
            ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
        ) * sd_sc;
        const float4 rot = exl3_had128_sg(act, lane);
        device half* dst = mid_rot + ulong(s0 + r) * I + nb * BN + col;
        dst[0] = exl3_f32_to_half_safe(rot.x);
        dst[1] = exl3_f32_to_half_safe(rot.y);
        dst[2] = exl3_f32_to_half_safe(rot.z);
        dst[3] = exl3_f32_to_half_safe(rot.w);
    }
}

kernel void exl3_moe_nax_gu_k2(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],
                               device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],
                               device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                               device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],
                               device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],
                               constant Exl3NaxParams& p [[buffer(10)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar  s_work[8192];
    threadgroup half   s_g_out[32 * 128];
    threadgroup float  s_wt[32];
    threadgroup uint   s_tok[32];
    exl3_moe_nax_gu_impl<2u>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_rot, tile_map, p,
                             s_work, s_g_out, s_wt, s_tok, tg, tid, sg, lane);
}
kernel void exl3_moe_nax_gu_k3(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],
                               device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],
                               device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                               device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],
                               device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],
                               constant Exl3NaxParams& p [[buffer(10)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar  s_work[8192];
    threadgroup half   s_g_out[32 * 128];
    threadgroup float  s_wt[32];
    threadgroup uint   s_tok[32];
    exl3_moe_nax_gu_impl<3u>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_rot, tile_map, p,
                             s_work, s_g_out, s_wt, s_tok, tg, tid, sg, lane);
}

template <uint K_BITS>
inline void exl3_moe_nax_dn_impl(device const half*     mid_rot,
                                 device const int*      off,
                                 device const int*      tiles,
                                 device const uint*     w2,
                                 device const half*     svh_dn,
                                 device ushort*         y_sorted,
                                 device const uint2*    tile_map,
                                 constant Exl3NaxParams& p,
                                 threadgroup uchar*     s_work,
                                 uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BM   = 32u, BN = 128u, BK = 16u;
    constexpr uint SM   = 16u, SN = 32u;
    constexpr uint LD_A = 24u, LD_B = 24u, LD_C = 128u;
    constexpr uint WPT  = 8u * K_BITS;

    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    const uint nb = tg.x;
    if (nb * BN >= H) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!exl3_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tg.y, num_tiles, e, s0, rows)) return;

    threadgroup half* s_A = (threadgroup half*)s_work;
    threadgroup half* s_B = (threadgroup half*)(s_work + BM * LD_A * 2u);
    threadgroup half* s_out = (threadgroup half*)s_work;

    const uint sr = (sg >> 2) * SM;
    const uint sc = (sg & 3u) * SN;
    const uint kt_dn = I >> 4;
    const uint nb_dn = H >> 7;
    const ulong tile_stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r1 = r0 + 1u, r2 = r0 + 8u, r3 = r0 + 9u;
    const uint c0 = lane >> 2, c1 = c0 + 8u;

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ten_a = tensor<threadgroup half, extents<int, int(BK), int(SM)>, tensor_inline>;
    using ten_b = tensor<threadgroup half, extents<int, int(BK), int(SN)>, tensor_inline>;
    array<int, 2> st_a = {1, int(LD_A)};
    array<int, 2> st_b = {1, int(LD_B)};

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
    for (uint kt = 0u; kt < kt_dn; ++kt, pd += tile_stride) {
        const uint k0 = kt << 4;
        {
            const uint rm = tid >> 3;
            const uint ck = (tid & 7u) << 1;
            if (rm < rows) {
                device const half* mr = mid_rot + ulong(s0 + rm) * I + k0 + ck;
                s_A[rm * LD_A + ck + 0u] = mr[0];
                s_A[rm * LD_A + ck + 1u] = mr[1];
            } else {
                s_A[rm * LD_A + ck + 0u] = half(0.0h);
                s_A[rm * LD_A + ck + 1u] = half(0.0h);
            }
        }
        {
            half4 w0, w1;
            exl3_decode_tile_fast<K_BITS>(pd, lm, w0, w1);
            const uint n0 = sg * 16u + c0;
            const uint n1 = sg * 16u + c1;
            s_B[n0 * LD_B + r0] = w0.x; s_B[n0 * LD_B + r1] = w0.y;
            s_B[n0 * LD_B + r2] = w0.z; s_B[n0 * LD_B + r3] = w0.w;
            s_B[n1 * LD_B + r0] = w1.x; s_B[n1 * LD_B + r1] = w1.y;
            s_B[n1 * LD_B + r2] = w1.z; s_B[n1 * LD_B + r3] = w1.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ten_a tA(s_A + sr * LD_A, extents<int, int(BK), int(SM)>(), st_a);
        ten_b tB(s_B + sc * LD_B, extents<int, int(BK), int(SN)>(), st_b);
        op.run(tA, tB, ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto coords = ct.get_multidimensional_index(i);
            s_out[(sr + uint(coords[1])) * LD_C + (sc + uint(coords[0]))] = exl3_f32_to_half_safe(ct[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = lane * 4u;
    device const half* sv = svh_dn + ulong(e) * H + nb * BN + col;
    const float4 sv_sc = float4(sv[0], sv[1], sv[2], sv[3]);
    for (uint r = sg; r < rows; r += 8u) {
        threadgroup const half* op_r = s_out + r * LD_C + col;
        const float4 h = exl3_had128_sg(float4(op_r[0], op_r[1], op_r[2], op_r[3]), lane) * sv_sc;
        device ushort* dst = y_sorted + ulong(s0 + r) * H + nb * BN + col;
        dst[0] = f2bf(h.x);
        dst[1] = f2bf(h.y);
        dst[2] = f2bf(h.z);
        dst[3] = f2bf(h.w);
    }
}

kernel void exl3_moe_nax_dn_k2(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],
                               device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],
                               device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],
                               device const uint2* tile_map [[buffer(6)]], constant Exl3NaxParams& p [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar s_work[8192];
    exl3_moe_nax_dn_impl<2u>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map, p, s_work, tg, tid, sg, lane);
}
kernel void exl3_moe_nax_dn_k3(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],
                               device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],
                               device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],
                               device const uint2* tile_map [[buffer(6)]], constant Exl3NaxParams& p [[buffer(7)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar s_work[8192];
    exl3_moe_nax_dn_impl<3u>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map, p, s_work, tg, tid, sg, lane);
}

// ============================================================================
// 6. v0.3.0 `BM=64, BN=128, BK=32` (`32x32x32` NAX MMA!) EXL3 MoE Prefill
//    - GU: 16B-aligned `LD_A=40, LD_B=40` (`15,360 B` = 2 TGs/core!), 256/256 `uint4` `s_A` loads,
//      `half2` `s_B` stores, overlapped global prefetch (`+39.8%` K2 / `+44–59%` K3 vs BM=32!).
//    - DN: Direct `device half` NAX DMA (ZERO `s_A`) + double-buffered `s_B` (`LD_B=32`, `16,384 B` = 2 TGs/core,
//      only 36 barriers for `I=1152`)!
// ============================================================================
template <uint K_BITS>
inline void exl3_moe_nax_gu_m64_impl(device const half*      x_rot,
                                     device const int*       pairs,
                                     device const int*       off,
                                     device const int*       tiles,
                                     device const uint*      w13,
                                     device const half*      svh_13,
                                     device const half*      suh_dn,
                                     device const float*     expert_wts,
                                     device half*            mid_rot,
                                     device const uint2*     tile_map,
                                     constant Exl3NaxParams& p,
                                     threadgroup uchar*      s_work, // exact 16,384 B
                                     uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint BM   = 64u, BN = 128u, BK = 32u;
    constexpr uint SM   = 32u, SN = 32u;
    constexpr uint LD_A = 40u, LD_B = 40u, LD_C = 128u; // 64*40*2 + 128*40*2 = 5,120 + 10,240 = 15,360 B <= 16,384 B!
    constexpr uint WPT  = 8u * K_BITS;

    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint T     = p.num_rows;
    const uint nb_gu = I >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_gu) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_gu) * gx + tg.x) : tg.y;
    if (nb * BN >= I) return;

    const uint num_tiles = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!exl3_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    // All 256 threads load 1 `uint4` (8 halfs = 16 B) of `s_A[64 x 32]` every `BK=32` step!
    const uint a_rm    = tid >> 2;
    const uint a_ck    = (tid & 3u) << 3;
    const bool a_ok    = (a_rm < rows);
    const ulong a_base = a_ok ? (ulong(uint(pairs[s0 + a_rm]) / p.topk) * H + a_ck) : 0ul;
    const uint a_dst_o = a_rm * LD_A + a_ck;

    threadgroup half* s_A     = (threadgroup half*)s_work;
    threadgroup half* s_B     = (threadgroup half*)(s_work + BM * LD_A * 2u);
    threadgroup half* s_u_out = (threadgroup half*)s_work;

    const uint sr = (sg >> 2) * SM;
    const uint sc = (sg & 3u) * SN;
    const uint kt_gu = H >> 4;
    const ulong tile_stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint n0_b = sg * 16u + (lane >> 2);
    const uint n1_b = n0_b + 8u;

    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ten_a = tensor<threadgroup half, extents<int, int(BK), int(SM)>, tensor_inline>;
    using ten_b = tensor<threadgroup half, extents<int, int(BK), int(SN)>, tensor_inline>;
    array<int, 2> st_a = {1, int(LD_A)};
    array<int, 2> st_b = {1, int(LD_B)};
    ten_a tA(s_A + sr * LD_A, extents<int, int(BK), int(SM)>(), st_a);
    ten_b tB(s_B + sc * LD_B, extents<int, int(BK), int(SN)>(), st_b);

    _Pragma("clang loop unroll(full)")
    for (uint pass = 0u; pass < 2u; ++pass) {
        auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) ct[i] = 0.0f;
        }

        device const half* x_stream = x_rot + ulong(pass) * T * H;
        device const uint* pw = w13 + ((((ulong(e) * nb_gu + nb) * 2ul + pass) * kt_gu) * 8ul + sg) * WPT;

        // Prologue: stage k2 = 0 (kt=0, kt=1)
        {
            *(threadgroup uint4*)(s_A + a_dst_o) = a_ok ? *(device const uint4*)(x_stream + a_base) : uint4(0u);
            device const uint* pw1 = pw + tile_stride;
            half4 w0a, w1a, w0b, w1b;
            exl3_decode_words_fast<K_BITS>(pw[lm.idx0],  pw[lm.idx1],  lm, w0a, w1a);
            exl3_decode_words_fast<K_BITS>(pw1[lm.idx0], pw1[lm.idx1], lm, w0b, w1b);
            *(threadgroup half2*)(s_B + n0_b * LD_B + r0)       = w0a.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + r2)       = w0a.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + r0)       = w1a.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + r2)       = w1a.zw;
            *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r0) = w0b.xy;
            *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r2) = w0b.zw;
            *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r0) = w1b.xy;
            *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r2) = w1b.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k2 = 0u; k2 < kt_gu; k2 += 2u) {
            const bool more = (k2 + 2u < kt_gu);
            uint4 a_nxt = uint4(0u);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                if (a_ok) a_nxt = *(device const uint4*)(x_stream + a_base + ulong((k2 + 2u) << 4));
                device const uint* pw0 = pw + ulong(k2 + 2u) * tile_stride;
                device const uint* pw1 = pw0 + tile_stride;
                wa0_n = pw0[lm.idx0]; wb0_n = pw0[lm.idx1];
                wa1_n = pw1[lm.idx0]; wb1_n = pw1[lm.idx1];
            }

            op.run(tA, tB, ct);

            if (more) {
                half4 w0a, w1a, w0b, w1b;
                exl3_decode_words_fast<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                exl3_decode_words_fast<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *(threadgroup uint4*)(s_A + a_dst_o) = a_nxt;
                *(threadgroup half2*)(s_B + n0_b * LD_B + r0)       = w0a.xy;
                *(threadgroup half2*)(s_B + n0_b * LD_B + r2)       = w0a.zw;
                *(threadgroup half2*)(s_B + n1_b * LD_B + r0)       = w1a.xy;
                *(threadgroup half2*)(s_B + n1_b * LD_B + r2)       = w1a.zw;
                *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r0) = w0b.xy;
                *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r2) = w0b.zw;
                *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r0) = w1b.xy;
                *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r2) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (pass == 0u) {
            if (sr + SM <= rows) {
                auto cb = op.template get_destination_cooperative_tensor<ten_a, ten_b, half>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) cb[i] = exl3_f32_to_half_safe(ct[i]);
                }
                tensor<device half, dextents<int, 2>, tensor_inline> tM(
                    mid_rot + ulong(s0) * I, dextents<int, 2>(int(I), int(rows)), array<int, 2>{1, int(I)});
                auto sC = tM.template slice<int(SN), int(SM)>(int(nb * BN + sc), int(sr));
                cb.store(sC);
            } else {
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        const auto coords = ct.get_multidimensional_index(i);
                        const uint r_loc = sr + uint(coords[1]);
                        if (r_loc < rows) {
                            mid_rot[ulong(s0 + r_loc) * I + nb * BN + sc + uint(coords[0])] = exl3_f32_to_half_safe(ct[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                if (ct.is_valid_element(i)) {
                    const auto coords = ct.get_multidimensional_index(i);
                    s_u_out[(sr + uint(coords[1])) * LD_C + (sc + uint(coords[0]))] = exl3_f32_to_half_safe(ct[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col = lane * 4u;
    device const half* svg = svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * BN + col;
    device const half* svu = svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * BN + col;
    device const half* sd  = suh_dn + ulong(e) * I + nb * BN + col;
    const float4 vg_sc = float4(*(device const half4*)svg);
    const float4 vu_sc = float4(*(device const half4*)svu);
    const float4 sd_sc = float4(*(device const half4*)sd);

    for (uint r = sg; r < rows; r += 8u) {
        device half* dst = mid_rot + ulong(s0 + r) * I + nb * BN + col;
        const half4 gp4 = *(device const half4*)dst;
        const half4 up4 = *(threadgroup const half4*)(s_u_out + r * LD_C + col);
        const float4 hg = exl3_had128_sg(float4(gp4), lane) * vg_sc;
        const float4 hu = exl3_had128_sg(float4(up4), lane) * vu_sc;
        const float  wt = expert_wts[uint(pairs[s0 + r])];
        const float4 act = float4(
            ink_situ_f32(hg.x, hu.x, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.y, hu.y, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.z, hu.z, wt, p.gate_cap, p.up_cap),
            ink_situ_f32(hg.w, hu.w, wt, p.gate_cap, p.up_cap)
        ) * sd_sc;
        const float4 rot = exl3_had128_sg(act, lane);
        *(device half4*)dst = half4(exl3_f32_to_half_safe(rot.x),
                                    exl3_f32_to_half_safe(rot.y),
                                    exl3_f32_to_half_safe(rot.z),
                                    exl3_f32_to_half_safe(rot.w));
    }
}

kernel void exl3_moe_nax_gu_k2_m64(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],
                                   device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],
                                   device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                                   device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],
                                   device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],
                                   constant Exl3NaxParams& p [[buffer(10)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup uchar s_work[16384];
    exl3_moe_nax_gu_m64_impl<2u>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_rot, tile_map, p,
                                 s_work, tg, tid, sg, lane);
}
kernel void exl3_moe_nax_gu_k3_m64(device const half* x_rot [[buffer(0)]], device const int* pairs [[buffer(1)]],
                                   device const int* off [[buffer(2)]], device const int* tiles [[buffer(3)]],
                                   device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                                   device const half* suh_dn [[buffer(6)]], device const float* expert_wts [[buffer(7)]],
                                   device half* mid_rot [[buffer(8)]], device const uint2* tile_map [[buffer(9)]],
                                   constant Exl3NaxParams& p [[buffer(10)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup uchar s_work[16384];
    exl3_moe_nax_gu_m64_impl<3u>(x_rot, pairs, off, tiles, w13, svh_13, suh_dn, expert_wts, mid_rot, tile_map, p,
                                 s_work, tg, tid, sg, lane);
}

template <uint K_BITS>
inline void exl3_moe_nax_dn_m64_impl(device const half*      mid_rot,
                                     device const int*       off,
                                     device const int*       tiles,
                                     device const uint*      w2,
                                     device const half*      svh_dn,
                                     device ushort*          y_sorted,
                                     device const uint2*     tile_map,
                                     constant Exl3NaxParams& p,
                                     threadgroup uchar*      s_work, // exact 16,384 B
                                     uint2 tg, uint sg, uint lane) {
    constexpr uint BM   = 64u, BN = 128u, BK = 32u;
    constexpr uint SM   = 32u, SN = 32u;
    constexpr uint LD_B = 32u, LD_C = 128u; // Double-buffered: 2*128*32*2 = 16,384 B (2 TGs/core!)
    constexpr uint B_STRIDE = BN * LD_B;
    constexpr uint WPT  = 8u * K_BITS;

    const uint H     = p.hidden_size;
    const uint I     = p.inter_size;
    const uint nb_dn = H >> 7;
    const uint gx    = p.gx_swz;
    const uint nb       = (gx > 0u) ? (tg.y % nb_dn) : tg.x;
    const uint tile_idx = (gx > 0u) ? ((tg.y / nb_dn) * gx + tg.x) : tg.y;
    if (nb * BN >= H) return;

    const uint valid_pairs = uint(off[p.num_experts]);
    const uint num_tiles   = uint(tiles[p.num_experts]);
    uint e, s0, rows;
    if (!exl3_resolve_tile(off, tiles, tile_map, p.num_experts, BM, p.max_tiles, tile_idx, num_tiles, e, s0, rows)) return;

    threadgroup half* s_B   = (threadgroup half*)s_work;
    threadgroup half* s_out = (threadgroup half*)s_work;

    const uint sr = (sg >> 2) * SM;
    const uint sc = (sg & 3u) * SN;
    const uint kt_dn = I >> 4;
    const ulong tile_stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u, r2 = r0 + 8u;
    const uint n0_b = sg * 16u + (lane >> 2);
    const uint n1_b = n0_b + 8u;

    const uint vp_cap = max(valid_pairs, 1u);
    tensor<device half, dextents<int, 2>, tensor_inline> tA_all(
        const_cast<device half*>(mid_rot), dextents<int, 2>(int(I), int(vp_cap)));
    constexpr auto desc = matmul2d_descriptor(int(SM), int(SN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ten_a = decltype(tA_all.template slice<int(BK), int(SM)>(0, 0));
    using ten_b = tensor<threadgroup half, extents<int, int(BK), int(SN)>, tensor_inline>;
    array<int, 2> st_b = {1, int(LD_B)};

    auto ct = op.template get_destination_cooperative_tensor<ten_a, ten_b, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    device const uint* pd = w2 + (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
    {
        device const uint* pd1 = pd + tile_stride;
        half4 w0a, w1a, w0b, w1b;
        exl3_decode_words_fast<K_BITS>(pd[lm.idx0],  pd[lm.idx1],  lm, w0a, w1a);
        exl3_decode_words_fast<K_BITS>(pd1[lm.idx0], pd1[lm.idx1], lm, w0b, w1b);
        *(threadgroup half2*)(s_B + n0_b * LD_B + r0)       = w0a.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + r2)       = w0a.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + r0)       = w1a.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + r2)       = w1a.zw;
        *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r0) = w0b.xy;
        *(threadgroup half2*)(s_B + n0_b * LD_B + 16u + r2) = w0b.zw;
        *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r0) = w1b.xy;
        *(threadgroup half2*)(s_B + n1_b * LD_B + 16u + r2) = w1b.zw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool stat_a = (rows == BM) && (s0 + BM <= vp_cap);
    if (stat_a) {
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            const uint cur = (k2 >> 1) & 1u;
            ten_b tB(s_B + cur * B_STRIDE + sc * LD_B, extents<int, int(BK), int(SN)>(), st_b);
            auto sA = tA_all.template slice<int(BK), int(SM)>(int(k2 << 4), int(s0 + sr));
            op.run(sA, tB, ct);
            if (more) {
                half4 w0a, w1a, w0b, w1b;
                exl3_decode_words_fast<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                exl3_decode_words_fast<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                threadgroup half* sb_n = s_B + nxt * B_STRIDE;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + r0)       = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + r2)       = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + r0)       = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + r2)       = w1a.zw;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + 16u + r0) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + 16u + r2) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + 16u + r0) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + 16u + r2) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        tensor<device half, dextents<int, 2>, tensor_inline> tA_tile(
            const_cast<device half*>(mid_rot + ulong(s0) * I), dextents<int, 2>(int(I), int(rows)));
        for (uint k2 = 0u; k2 < kt_dn; k2 += 2u) {
            const bool more = (k2 + 2u < kt_dn);
            uint wa0_n = 0u, wb0_n = 0u, wa1_n = 0u, wb1_n = 0u;
            if (more) {
                device const uint* pd0 = pd + ulong(k2 + 2u) * tile_stride;
                device const uint* pd1 = pd0 + tile_stride;
                wa0_n = pd0[lm.idx0]; wb0_n = pd0[lm.idx1];
                wa1_n = pd1[lm.idx0]; wb1_n = pd1[lm.idx1];
            }
            if (sr < rows) {
                const uint cur = (k2 >> 1) & 1u;
                ten_b tB(s_B + cur * B_STRIDE + sc * LD_B, extents<int, int(BK), int(SN)>(), st_b);
                auto sA = tA_tile.slice(int(k2 << 4), int(sr));
                op.run(sA, tB, ct);
            }
            if (more) {
                half4 w0a, w1a, w0b, w1b;
                exl3_decode_words_fast<K_BITS>(wa0_n, wb0_n, lm, w0a, w1a);
                exl3_decode_words_fast<K_BITS>(wa1_n, wb1_n, lm, w0b, w1b);
                const uint nxt = ((k2 >> 1) + 1u) & 1u;
                threadgroup half* sb_n = s_B + nxt * B_STRIDE;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + r0)       = w0a.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + r2)       = w0a.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + r0)       = w1a.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + r2)       = w1a.zw;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + 16u + r0) = w0b.xy;
                *(threadgroup half2*)(sb_n + n0_b * LD_B + 16u + r2) = w0b.zw;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + 16u + r0) = w1b.xy;
                *(threadgroup half2*)(sb_n + n1_b * LD_B + 16u + r2) = w1b.zw;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sr < rows) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto coords = ct.get_multidimensional_index(i);
                s_out[(sr + uint(coords[1])) * LD_C + (sc + uint(coords[0]))] = exl3_f32_to_half_safe(ct[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = lane * 4u;
    device const half* sv = svh_dn + ulong(e) * H + nb * BN + col;
    const float4 sv_sc = float4(*(device const half4*)sv);
    for (uint r = sg; r < rows; r += 8u) {
        const half4 op4 = *(threadgroup const half4*)(s_out + r * LD_C + col);
        const float4 h = exl3_had128_sg(float4(op4), lane) * sv_sc;
        *(device ushort4*)(y_sorted + ulong(s0 + r) * H + nb * BN + col) =
            ushort4(f2bf(h.x), f2bf(h.y), f2bf(h.z), f2bf(h.w));
    }
}

kernel void exl3_moe_nax_dn_k2_m64(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],
                                   device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],
                                   device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],
                                   device const uint2* tile_map [[buffer(6)]], constant Exl3NaxParams& p [[buffer(7)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup uchar s_work[16384];
    exl3_moe_nax_dn_m64_impl<2u>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map, p, s_work, tg, sg, lane);
}
kernel void exl3_moe_nax_dn_k3_m64(device const half* mid_rot [[buffer(0)]], device const int* off [[buffer(1)]],
                                   device const int* tiles [[buffer(2)]], device const uint* w2 [[buffer(3)]],
                                   device const half* svh_dn [[buffer(4)]], device ushort* y_sorted [[buffer(5)]],
                                   device const uint2* tile_map [[buffer(6)]], constant Exl3NaxParams& p [[buffer(7)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup uchar s_work[16384];
    exl3_moe_nax_dn_m64_impl<3u>(mid_rot, off, tiles, w2, svh_dn, y_sorted, tile_map, p, s_work, tg, sg, lane);
}

// ============================================================================
// 7. v0.13.0 c=1 EXL3 R=5..8 (`145d -> 98d`, STRICT 0-BIT-DIFF vs R=1!)
// ============================================================================
// 98d Pre-Built Indirect Union `w13` (`R = 2..16`, grid `(U, I/16=72, 1)`, `nb = tg.y>>3`, `sub = tg.y&7 == 0`!)
// 16 SGs (512T): SGs 0..7 = gate, SGs 8..15 = up in parallel, 16 KiB `s_x[8192]` overlapped with `s_g/s_u`
// -> 32/32 SGs/core, only 1/2/2/3 `s_x` chunks for Q=1/2/3/4, ZERO double weight reads on R=5..16!
union Exl3Ind13Smem {
    half  s_x[8192]; // 16 KiB: 2 passes x Q rows x B_STEP blocks x 128 halves
    float s_gu[2 * 4 * 128]; // 4 KiB: s_g[4*128] + s_u[4*128]
};

template <uint K_BITS>
inline void exl3_moe_w13_union_ind_impl(device const ushort*     x_bf16,
                                        device const half*       suh_13,
                                        device const float*      expert_wts,
                                        device const uchar*      union_buf,
                                        device const uint*       w13,
                                        device const half*       svh_13,
                                        device const half*       suh_dn,
                                        device half*             mid_rot,
                                        constant Exl3SimtParams& p,
                                        threadgroup Exl3Ind13Smem& smem,
                                        uint2 tg, uint sg, uint lane) {
    const uint R     = min(p.num_rows, 16u);
    const uint n_sub = (R + 3u) >> 2;
    const uint sub   = tg.y & 7u;
    if (sub >= n_sub) return;
    const uint nb = tg.y >> 3;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    if (nb * 128u >= I) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    if (tg.x >= hdr->u_count) return;
    device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
    device const UnionEntry& ent = entries[tg.x];
    const uint e = ent.expert_id;
    uint m_lo = ent.row_mask & ((R >= 16u) ? 0xFFFFu : ((1u << R) - 1u));
    for (uint k = 0u; k < sub * 4u && m_lo != 0u; ++k) m_lo &= (m_lo - 1u);
    if (m_lo == 0u || e >= p.num_experts) return;

    const uint sg_p    = sg >> 3;  // 0 = gate, 1 = up
    const uint sg_c    = sg & 7u;  // 0..7 output tile
    constexpr uint WPT = 8u * K_BITS;
    const uint kt_gu   = H >> 4;
    const uint n_blk   = H >> 7;
    const uint nb_gu   = I >> 7;
    const ulong base   = ((((ulong(e) * nb_gu + nb) * 2ul + sg_p) * kt_gu) * 8ul + sg_c) * WPT;
    const ulong stride = 8ul * WPT;

    const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
    const uint r0 = (lane & 3u) * 2u;
    const uint r2 = r0 + 8u;
    const uint c0 = lane >> 2;
    const uint c1 = c0 + 8u;

    uint row_idx[4], pair_idx[4];
    uint wcnt = 0u;
    while (m_lo != 0u && wcnt < 4u) {
        const uint rr = uint(ctz(m_lo));
        m_lo &= (m_lo - 1u);
        row_idx[wcnt]  = rr;
        pair_idx[wcnt] = rr * p.topk + uint(ent.slot_for_row[rr]);
        ++wcnt;
    }
    for (uint q = wcnt; q < 4u; ++q) { row_idx[q] = row_idx[0]; pair_idx[q] = pair_idx[0]; }

    auto run_w13_q = [&](auto q_tag) {
        constexpr uint Q      = decltype(q_tag)::value;
        constexpr uint B_STEP = (Q == 1u) ? 18u : ((Q <= 3u) ? 9u : 6u);
        device const uint* pw = w13 + base;
        float a0[Q], a1[Q];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < Q; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; }

        uint wa = pw[lm.idx0];
        uint wb = pw[lm.idx1];
        pw += stride;

        for (uint b0 = 0u; b0 < n_blk; b0 += B_STEP) {
            const uint nb_cur = min(B_STEP, n_blk - b0);
            const uint tot_b  = Q * nb_cur;
            threadgroup half* sx_p = smem.s_x + sg_p * (Q * B_STEP * 128u);
            for (uint idx = sg_c; idx < tot_b; idx += 8u) {
                uint q_i, b_i;
                if constexpr (Q == 1u) {
                    q_i = 0u; b_i = idx;
                } else if constexpr (Q == 2u) {
                    q_i = idx & 1u; b_i = idx >> 1;
                } else if constexpr (Q == 4u) {
                    q_i = idx & 3u; b_i = idx >> 2;
                } else {
                    q_i = idx / nb_cur;
                    b_i = idx - q_i * nb_cur;
                }
                const uint col = (b0 + b_i) * 128u + lane * 4u;
                device const ushort* xr = x_bf16 + ulong(row_idx[q_i]) * H + col;
                float4 vx;
                if ((ulong(xr) & 7ul) == 0ul) {
                    const uint2 raw = *(device const uint2*)xr;
                    vx = float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
                } else {
                    vx = float4(bf2f(xr[0]), bf2f(xr[1]), bf2f(xr[2]), bf2f(xr[3]));
                }
                const half4 sh = *(device const half4*)(suh_13 + ulong(sg_p) * H + col);
                const float4 h = exl3_had128_sg(float4(vx.x * float(sh.x), vx.y * float(sh.y),
                                                       vx.z * float(sh.z), vx.w * float(sh.w)), lane);
                *(threadgroup half4*)(sx_p + (q_i * B_STEP + b_i) * 128u + lane * 4u) =
                    half4(exl3_f32_to_half_safe(h.x), exl3_f32_to_half_safe(h.y),
                          exl3_f32_to_half_safe(h.z), exl3_f32_to_half_safe(h.w));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint kt_end = (b0 + nb_cur) << 3;
            for (uint kt = b0 << 3; kt < kt_end; kt += 4u) {
                half2 h0[Q], h1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 4u; ++u) {
                    const uint k_idx = kt + u;
                    uint wa_n = 0u, wb_n = 0u;
                    if (k_idx + 1u < kt_gu) {
                        wa_n = pw[lm.idx0];
                        wb_n = pw[lm.idx1];
                        pw += stride;
                    }
                    half4 w0, w1;
                    exl3_decode_words_fast<K_BITS>(wa, wb, lm, w0, w1);
                    const uint k_loc = (k_idx - (b0 << 3)) << 4;
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        threadgroup const half* xr = sx_p + q * (B_STEP * 128u) + k_loc;
                        const half2 xlo = *(threadgroup const half2*)(xr + r0);
                        const half2 xhi = *(threadgroup const half2*)(xr + r2);
                        h0[q] = fma(w0.xy, xlo, fma(w0.zw, xhi, h0[q]));
                        h1[q] = fma(w1.xy, xlo, fma(w1.zw, xhi, h1[q]));
                    }
                    wa = wa_n; wb = wb_n;
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += float(h0[q].x) + float(h0[q].y);
                    a1[q] += float(h1[q].x) + float(h1[q].y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* s_dst = smem.s_gu + sg_p * (4u * 128u);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < Q; ++q) {
            a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
            a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
            if ((lane & 3u) == 0u) {
                s_dst[q * 128u + sg_c * 16u + c0] = a0[q];
                s_dst[q * 128u + sg_c * 16u + c1] = a1[q];
            }
        }
    };

    if (wcnt == 1u)      run_w13_q(integral_constant<uint, 1u>{});
    else if (wcnt == 2u) run_w13_q(integral_constant<uint, 2u>{});
    else if (wcnt == 3u) run_w13_q(integral_constant<uint, 3u>{});
    else                 run_w13_q(integral_constant<uint, 4u>{});
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < wcnt) {
        const uint col = lane * 4u;
        const float4 g4 = *(threadgroup const float4*)(smem.s_gu + sg * 128u + col);
        const float4 u4 = *(threadgroup const float4*)(smem.s_gu + 4u * 128u + sg * 128u + col);
        const float4 hg = exl3_had128_sg(g4, lane);
        const float4 hu = exl3_had128_sg(u4, lane);
        const half4 svg = *(device const half4*)(svh_13 + (ulong(e) * 2ul + 0ul) * I + nb * 128u + col);
        const half4 svu = *(device const half4*)(svh_13 + (ulong(e) * 2ul + 1ul) * I + nb * 128u + col);
        const half4 sd  = *(device const half4*)(suh_dn + ulong(e) * I + nb * 128u + col);
        const uint  pi  = pair_idx[sg];
        const float wt  = expert_wts[pi];
        const float4 act = float4(
            ink_situ_f32(hg.x * float(svg.x), hu.x * float(svu.x), wt, p.gate_cap, p.up_cap) * float(sd.x),
            ink_situ_f32(hg.y * float(svg.y), hu.y * float(svu.y), wt, p.gate_cap, p.up_cap) * float(sd.y),
            ink_situ_f32(hg.z * float(svg.z), hu.z * float(svu.z), wt, p.gate_cap, p.up_cap) * float(sd.z),
            ink_situ_f32(hg.w * float(svg.w), hu.w * float(svu.w), wt, p.gate_cap, p.up_cap) * float(sd.w)
        );
        const float4 rot = exl3_had128_sg(act, lane);
        *(device half4*)(mid_rot + ulong(pi) * I + nb * 128u + col) =
            half4(exl3_f32_to_half_safe(rot.x), exl3_f32_to_half_safe(rot.y),
                  exl3_f32_to_half_safe(rot.z), exl3_f32_to_half_safe(rot.w));
    }
}

kernel void exl3_moe_w13_union_ind_k2(device const ushort* x_bf16 [[buffer(0)]], device const half* suh_13 [[buffer(1)]],
                                      device const float* expert_wts [[buffer(2)]], device const uchar* union_buf [[buffer(3)]],
                                      device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                                      device const half* suh_dn [[buffer(6)]], device half* mid_rot [[buffer(7)]],
                                      constant Exl3SimtParams& p [[buffer(8)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup Exl3Ind13Smem smem;
    exl3_moe_w13_union_ind_impl<2u>(x_bf16, suh_13, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, smem, tg, sg, lane);
}
kernel void exl3_moe_w13_union_ind_k3(device const ushort* x_bf16 [[buffer(0)]], device const half* suh_13 [[buffer(1)]],
                                      device const float* expert_wts [[buffer(2)]], device const uchar* union_buf [[buffer(3)]],
                                      device const uint* w13 [[buffer(4)]], device const half* svh_13 [[buffer(5)]],
                                      device const half* suh_dn [[buffer(6)]], device half* mid_rot [[buffer(7)]],
                                      constant Exl3SimtParams& p [[buffer(8)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup Exl3Ind13Smem smem;
    exl3_moe_w13_union_ind_impl<3u>(x_bf16, suh_13, expert_wts, union_buf, w13, svh_13, suh_dn, mid_rot, p, smem, tg, sg, lane);
}

// 98d Pre-Built Indirect Union `w2` (`R = 2..16`, grid `(U, H/16=144, 1)`, `nb = tg.y>>3`, `sub = tg.y&7 == 0`!)
// Single-TG `while (m_lo != 0u)` in windows of 4 -> ZERO double weight reads on R=5..16, bit-exact with `w2_union_8sg`!
template <uint K_BITS>
inline void exl3_moe_w2_union_ind_impl(device const half*              mid_rot,
                                       device const uchar*             union_buf,
                                       device const uint*              w2,
                                       device const half*              svh_dn,
                                       coherent(device) device ushort* y_pair,
                                       device atomic_uint*             tile_ctr,
                                       device const int*               expert_ids,
                                       device ushort*                  out_moe,
                                       device const ushort*            sconv_w,
                                       device ushort*                  conv_ring,
                                       device const ushort*            attn_out,
                                       device ushort*                  blocks,
                                       device ushort*                  partial,
                                       constant Exl3SimtParams&        p,
                                       threadgroup float*              s_out,
                                       threadgroup uint*               s_last,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    const uint R     = min(p.num_rows, 16u);
    const uint n_sub = (R + 3u) >> 2;
    const uint sub   = tg.y & 7u;
    if (sub >= n_sub) return;
    const uint nb = tg.y >> 3;
    const uint H  = p.hidden_size;
    const uint I  = p.inter_size;
    if (nb * 128u >= H) return;

    device const UnionTableHeader* hdr = (device const UnionTableHeader*)union_buf;
    const uint u_count = hdr->u_count;
    if (u_count == 0u) {
        if (tg.x != 0u) return;
    } else if (tg.x >= u_count) {
        return;
    }

    if (u_count > 0u) {
        device const UnionEntry* entries = (device const UnionEntry*)(union_buf + sizeof(UnionTableHeader));
        device const UnionEntry& ent = entries[tg.x];
        const uint e = ent.expert_id;
        uint m_lo = ent.row_mask & ((R >= 16u) ? 0xFFFFu : ((1u << R) - 1u));
        for (uint k = 0u; k < sub * 4u && m_lo != 0u; ++k) m_lo &= (m_lo - 1u);
        if (m_lo != 0u && e < p.num_experts) {
            uint pair_idx[4];
            uint wcnt = 0u;
            while (m_lo != 0u && wcnt < 4u) {
                const uint rr = uint(ctz(m_lo));
                m_lo &= (m_lo - 1u);
                pair_idx[wcnt++] = rr * p.topk + uint(ent.slot_for_row[rr]);
            }
            for (uint q = wcnt; q < 4u; ++q) pair_idx[q] = pair_idx[0];

            constexpr uint WPT = 8u * K_BITS;
            const uint kt_dn   = I >> 4;
            const uint nb_dn   = H >> 7;
            const ulong base_d = (((ulong(e) * nb_dn + nb) * kt_dn) * 8ul + sg) * WPT;
            const ulong stride = 8ul * WPT;
            const Exl3LaneMap lm = exl3_make_lane_map<K_BITS>(lane);
            const uint r0 = (lane & 3u) * 2u;
            const uint r2 = r0 + 8u;
            const uint c0 = lane >> 2;
            const uint c1 = c0 + 8u;

            auto run_w2_q = [&](auto q_tag) {
                constexpr uint Q = decltype(q_tag)::value;
                device const uint* pd = w2 + base_d;
                uint m_o[Q];
                float a0[Q], a1[Q];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) { m_o[q] = pair_idx[q] * I; a0[q] = 0.0f; a1[q] = 0.0f; }
                uint wa = pd[lm.idx0], wb = pd[lm.idx1];
                pd += stride;
                for (uint kt = 0u; kt < kt_dn; kt += 4u) {
                    half2 h0[Q], h1[Q];
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) { h0[q] = half2(0.0h); h1[q] = half2(0.0h); }
                    _Pragma("clang loop unroll(full)")
                    for (uint u = 0u; u < 4u; ++u) {
                        uint wa_n = 0u, wb_n = 0u;
                        if (u < 3u || (kt + 4u < kt_dn)) { wa_n = pd[lm.idx0]; wb_n = pd[lm.idx1]; pd += stride; }
                        half4 wd0, wd1;
                        exl3_decode_words_fast<K_BITS>(wa, wb, lm, wd0, wd1);
                        const uint k0 = (kt + u) << 4;
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0u; q < Q; ++q) {
                            device const half* mr = mid_rot + m_o[q] + k0;
                            const half2 xlo = *(device const half2*)(mr + r0);
                            const half2 xhi = *(device const half2*)(mr + r2);
                            h0[q] = fma(wd0.xy, xlo, fma(wd0.zw, xhi, h0[q]));
                            h1[q] = fma(wd1.xy, xlo, fma(wd1.zw, xhi, h1[q]));
                        }
                        wa = wa_n; wb = wb_n;
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint q = 0u; q < Q; ++q) {
                        a0[q] += float(h0[q].x) + float(h0[q].y);
                        a1[q] += float(h1[q].x) + float(h1[q].y);
                    }
                }
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < Q; ++q) {
                    a0[q] += simd_shuffle_xor(a0[q], ushort(1)); a0[q] += simd_shuffle_xor(a0[q], ushort(2));
                    a1[q] += simd_shuffle_xor(a1[q], ushort(1)); a1[q] += simd_shuffle_xor(a1[q], ushort(2));
                    if ((lane & 3u) == 0u) {
                        s_out[q * 128u + sg * 16u + c0] = a0[q];
                        s_out[q * 128u + sg * 16u + c1] = a1[q];
                    }
                }
            };
            if (wcnt == 1u)      run_w2_q(integral_constant<uint, 1u>{});
            else if (wcnt == 2u) run_w2_q(integral_constant<uint, 2u>{});
            else if (wcnt == 3u) run_w2_q(integral_constant<uint, 3u>{});
            else                 run_w2_q(integral_constant<uint, 4u>{});
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < wcnt) {
                const uint col = lane * 4u;
                const float4 raw = *(threadgroup const float4*)(s_out + sg * 128u + col);
                const float4 h   = exl3_had128_sg(raw, lane);
                const half4  sv  = *(device const half4*)(svh_dn + ulong(e) * H + nb * 128u + col);
                *(coherent(device) device ushort4*)(y_pair + ulong(pair_idx[sg]) * H + nb * 128u + col) =
                    ushort4(f2bf(h.x * float(sv.x)), f2bf(h.y * float(sv.y)),
                            f2bf(h.z * float(sv.z)), f2bf(h.w * float(sv.w)));
            }
        }
    }

    const uint arrive_tgt = max(u_count, 1u) * n_sub;
    if (arrive_tgt > 1u && !ink_moe_rt_last(tile_ctr + nb, arrive_tgt, tid, s_last)) return;
    if (arrive_tgt <= 1u) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const bool fuse_tail = (p.flags & 1u) != 0u;
    if (!fuse_tail) {
        const uint c_loc = tid & 127u;
        const uint r_grp = tid >> 7;
        const uint c     = nb * 128u + c_loc;
        if (c < H) {
            for (uint r = r_grp; r < R; r += 2u) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                out_moe[ulong(r) * H + c] = f2bf(sum_c);
            }
        }
    } else if (tid < 128u) {
        const uint c = nb * 128u + tid;
        if (c < H) {
            ushort moe_col[16];
            for (uint r = 0u; r < R; ++r) {
                float sum_c = 0.0f;
                for (uint k = 0u; k < p.topk; ++k) {
                    const int id = expert_ids[r * p.topk + k];
                    if (id < 0 || uint(id) >= p.num_experts) continue;
                    sum_c += bf2f(y_pair[(ulong(r) * p.topk + k) * H + c]);
                }
                moe_col[r] = f2bf(sum_c);
            }
            exl3_apply_moe_tail_channel(R, H, p.pos0, p.ring_rows, p.num_blocks,
                                       (p.flags & 2u) != 0u, (p.flags & 32u) != 0u, p.tree_parent, c, moe_col,
                                       sconv_w, conv_ring, attn_out, blocks, partial);
        }
    }
}

kernel void exl3_moe_w2_union_ind_k2(device const half* mid_rot [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],
                                     device const uint* w2 [[buffer(2)]], device const half* svh_dn [[buffer(3)]],
                                     coherent(device) device ushort* y_pair [[buffer(4)]], device atomic_uint* tile_ctr [[buffer(5)]],
                                     device const int* expert_ids [[buffer(6)]], device ushort* out_moe [[buffer(7)]],
                                     device const ushort* sconv_w [[buffer(8)]], device ushort* conv_ring [[buffer(9)]],
                                     device const ushort* attn_out [[buffer(10)]], device ushort* blocks [[buffer(11)]],
                                     device ushort* partial [[buffer(12)]], constant Exl3SimtParams& p [[buffer(13)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float s_out[4 * 128];
    threadgroup uint s_last;
    exl3_moe_w2_union_ind_impl<2u>(mid_rot, union_buf, w2, svh_dn, y_pair, tile_ctr, expert_ids, out_moe,
                                   sconv_w, conv_ring, attn_out, blocks, partial, p, s_out, &s_last, tg, tid, sg, lane);
}
kernel void exl3_moe_w2_union_ind_k3(device const half* mid_rot [[buffer(0)]], device const uchar* union_buf [[buffer(1)]],
                                     device const uint* w2 [[buffer(2)]], device const half* svh_dn [[buffer(3)]],
                                     coherent(device) device ushort* y_pair [[buffer(4)]], device atomic_uint* tile_ctr [[buffer(5)]],
                                     device const int* expert_ids [[buffer(6)]], device ushort* out_moe [[buffer(7)]],
                                     device const ushort* sconv_w [[buffer(8)]], device ushort* conv_ring [[buffer(9)]],
                                     device const ushort* attn_out [[buffer(10)]], device ushort* blocks [[buffer(11)]],
                                     device ushort* partial [[buffer(12)]], constant Exl3SimtParams& p [[buffer(13)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float s_out[4 * 128];
    threadgroup uint s_last;
    exl3_moe_w2_union_ind_impl<3u>(mid_rot, union_buf, w2, svh_dn, y_pair, tile_ctr, expert_ids, out_moe,
                                   sconv_w, conv_ring, attn_out, blocks, partial, p, s_out, &s_last, tg, tid, sg, lane);
}

// shaders/nemochonk/nc_mxfp4_moe_prefill_nax.metal — NemoChonk grouped expert-sorted OCP MXFP4
// (E2M1 + UE8M0 block-32) MoE prefill on M5 NAX (`bfloat x bfloat -> float`), compiled -ffast-math.
//
// Why dequant-to-bfloat NAX (and not native half x fp4_e2m1):
//   1. Measured on M5 Max (mg15): dequant-to-bfloat NAX is ~7-9x faster than native fp4_e2m1 NAX.
//   2. E2M1 * 2^(exp - 127) is EXACT in bfloat for every normal UE8M0 scale (zero scale rounding,
//      zero FP16 overflow risk!).
//   3. Stage 2 uses an exact hi + lo BF16 split of the F32 clamped_relu2 intermediate (~16 mantissa bits).

#include "nc_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

static inline bfloat nc_moe_nax_bf(float x) {
    return as_type<bfloat>(nc_f2bf(x));
}

static inline void nc_moe_nax_split(float x, thread bfloat& hi, thread bfloat& lo) {
    const ushort hb = nc_f2bf(x);
    hi = as_type<bfloat>(hb);
    lo = nc_moe_nax_bf(x - nc_bf2f(hb));
}

// ---------------------------------------------------------------------------------------------------------
// 1. On-device expert bucketing + tile table builder (single TG of 512 threads, zero host sync)
//    Produces:
//      offs[E + 1]          U32 exclusive prefix sum of pair counts per expert
//      sorted_pairs[P]      U32 pair indices grouped by expert
//      tiles[max_tiles]     uint2 {eid, m0_in_sorted}
//      meta[4]              U32: meta[0] = total_tiles
//      ind[2 * num_windows] packed MTLDispatchThreadgroupsIndirectArguments: {stage1, stage2} per window
//                           (only when win_tiles > 0; windows past the last tile get zero threadgroups)
// Grid: (1) x 512 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_bucket(
    device const int*     topk_ids     [[buffer(0)]],
    device uint*          offs         [[buffer(1)]],
    device uint*          sorted_pairs [[buffer(2)]],
    device uint2*         tiles        [[buffer(3)]],
    device uint*          meta         [[buffer(4)]],
    device uint*          ind          [[buffer(5)]],
    constant NcMoeParams& p            [[buffer(6)]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint s_cnt[512];
    threadgroup uint        s_off[512];
    threadgroup uint        s_sg_tot[16];
    threadgroup uint        s_t_off[512];

    const uint E = p.num_experts;
    const uint P = p.num_tokens * p.topk;

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pair = tid; pair < P; pair += 512u) {
        const int eid = topk_ids[pair];
        if (eid >= 0 && uint(eid) < E) {
            atomic_fetch_add_explicit(&s_cnt[uint(eid)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum of pair counts across 512 slots (16 simdgroups x 32 lanes)
    const uint cnt = (tid < E) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0u;
    const uint incl = simd_prefix_inclusive_sum(cnt);
    if (lane == 31u) s_sg_tot[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_before = 0u;
    for (uint w = 0u; w < sg; ++w) sg_before += s_sg_tot[w];
    const uint my_off = sg_before + incl - cnt;
    s_off[tid] = my_off;
    if (tid < E) offs[tid] = my_off;
    if (tid == 0u) {
        uint tot_p = 0u;
        for (uint w = 0u; w < 16u; ++w) tot_p += s_sg_tot[w];
        offs[E] = tot_p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse s_cnt as atomic write cursor per expert
    atomic_store_explicit(&s_cnt[tid], my_off, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pair = tid; pair < P; pair += 512u) {
        const int eid = topk_ids[pair];
        if (eid >= 0 && uint(eid) < E) {
            const uint pos = atomic_fetch_add_explicit(&s_cnt[uint(eid)], 1u, memory_order_relaxed);
            sorted_pairs[pos] = pair;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum of tile counts per expert (BM = 32)
    const uint nt = (tid < E && cnt > 0u) ? ((cnt + NC_MOE_NAX_TILE_M - 1u) / NC_MOE_NAX_TILE_M) : 0u;
    const uint t_incl = simd_prefix_inclusive_sum(nt);
    if (lane == 31u) s_sg_tot[sg] = t_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_before = 0u;
    for (uint w = 0u; w < sg; ++w) t_before += s_sg_tot[w];
    const uint my_t0 = t_before + t_incl - nt;
    s_t_off[tid] = my_t0;
    if (tid == 0u) {
        uint tot_t = 0u;
        for (uint w = 0u; w < 16u; ++w) tot_t += s_sg_tot[w];
        const uint total = min(tot_t, p.max_tiles);
        meta[0] = total;
        if (p.win_tiles > 0u) {
            const uint nwin = (p.max_tiles + p.win_tiles - 1u) / p.win_tiles;
            for (uint w = 0u; w < nwin; ++w) {
                const uint base = w * p.win_tiles;
                const uint cnt_w = (total > base) ? min(total - base, p.win_tiles) : 0u;
                ind[w * 6u + 0u] = (p.n_inter + 63u) / 64u;
                ind[w * 6u + 1u] = cnt_w;
                ind[w * 6u + 2u] = 1u;
                ind[w * 6u + 3u] = (p.k_in + 63u) / 64u;
                ind[w * 6u + 4u] = cnt_w;
                ind[w * 6u + 5u] = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < E && nt > 0u) {
        for (uint c = 0u; c < nt; ++c) {
            const uint ti = s_t_off[tid] + c;
            if (ti < p.max_tiles) {
                tiles[ti] = uint2(tid, my_off + c * NC_MOE_NAX_TILE_M);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. Grouped MXFP4 MoE NAX Stage 1:
//    inter_f32[row, n] = clamped_relu2(x[tok] @ W1[eid, n]^T, clamp_scale)
//    row = pair (win_tiles == 0) or (tile - win_base) * 32 + row_in_tile (bounded window)
//    BM = 32, BN = 64, BK = 32, 4 simdgroups (128 threads)
//    Grid: (ceil(n_inter / 64), max_tiles) x 128 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_nax_stage1(
    device const ushort*  x_bf16       [[buffer(0)]],
    device const uchar*   w1_blk       [[buffer(1)]],
    device const uchar*   w1_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device float*         inter        [[buffer(7)]],
    constant NcMoeParams& p            [[buffer(8)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]])
{
    threadgroup bfloat sA[32 * 32];
    threadgroup bfloat sW[64 * 32];
    threadgroup uint   s_pair[32];

    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_end = offs[eid + 1u];
    const uint m_cnt = min(32u, m_end - m0);
    const uint n0    = tg.x * 64u;
    if (n0 >= p.n_inter || m_cnt == 0u) return;

    if (tid < 32u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline> tA(sA, extents<int, 32, 32>());
    tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline> tW(sW, extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint K  = p.k_in;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.n_inter;

    for (uint b = 0u; b < nb; ++b) {
        const uint k0 = b * 32u;
        // Stage X[m_cnt, 32] -> sA (128 threads, 8 elems/thread)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint pr = s_pair[r];
            if (pr != 0xFFFFFFFFu) {
                const uint tok = pr / p.topk;
                sA[idx] = as_type<bfloat>(x_bf16[ulong(tok) * K + k0 + k]);
            } else {
                sA[idx] = bfloat(0.0f);
            }
        }
        // Decode W1[eid, n0..n0+63, b] -> sW (128 threads, 16 elems = 8 packed bytes/thread)
        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint nr = idx >> 4;   // 0..63
            const uint jb = idx & 15u;  // 0..15 (byte within 32-elem block)
            const uint n  = n0 + nr;
            if (n < p.n_inter) {
                const ulong rid = exp_row_base + n;
                const uchar byte = w1_blk[rid * ulong(nb * 16u) + b * 16u + jb];
                const float sc   = nc_ue8m0_to_f32(w1_scl[rid * ulong(nb) + b]);
                const float2 wp  = kNcE2m1PairLut[byte];
                sW[nr * 32u + jb * 2u]      = nc_moe_nax_bf(wp.x * sc);
                sW[nr * 32u + jb * 2u + 1u] = nc_moe_nax_bf(wp.y * sc);
            } else {
                sW[nr * 32u + jb * 2u]      = bfloat(0.0f);
                sW[nr * 32u + jb * 2u + 1u] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(c[0]);
        const uint r = uint(c[1]);
        if (r >= m_cnt || n >= p.n_inter) continue;
        const uint pr = s_pair[r];
        const uint ir = (p.win_tiles > 0u) ? (tg.y * 32u + r) : pr;
        inter[ulong(ir) * p.n_inter + n] = nc_clamped_relu2_f32(acc[i], p.clamp_scale);
    }
}

// ---------------------------------------------------------------------------------------------------------
// 3. Grouped MXFP4 MoE NAX Stage 2 (hi + lo BF16 split of F32 inter -> F32 part):
//    part_f32[pair, n] = inter_f32[pair] @ W2[eid, n]^T   (hi half only when s2_single != 0)
//    BM = 32, BN = 64, BK = 32, 4 simdgroups (128 threads)
//    Grid: (ceil(k_in / 64), max_tiles) x 128 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_nax_stage2(
    device const float*   inter        [[buffer(0)]],
    device const uchar*   w2_blk       [[buffer(1)]],
    device const uchar*   w2_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device float*         part         [[buffer(7)]],
    constant NcMoeParams& p            [[buffer(8)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]])
{
    threadgroup bfloat sA_hi[32 * 32];
    threadgroup bfloat sA_lo[32 * 32];
    threadgroup bfloat sW[64 * 32];
    threadgroup uint   s_pair[32];

    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_end = offs[eid + 1u];
    const uint m_cnt = min(32u, m_end - m0);
    const uint n0    = tg.x * 64u;
    if (n0 >= p.k_in || m_cnt == 0u) return;

    if (tid < 32u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline> tA_hi(sA_hi, extents<int, 32, 32>());
    tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline> tA_lo(sA_lo, extents<int, 32, 32>());
    tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline> tW(sW, extents<int, 32, 64>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA_hi), decltype(tW), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint K  = p.n_inter;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.k_in;

    for (uint b = 0u; b < nb; ++b) {
        const uint k0 = b * 32u;
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint pr = s_pair[r];
            if (pr != 0xFFFFFFFFu) {
                bfloat hi, lo;
                const uint ir = (p.win_tiles > 0u) ? (tg.y * 32u + r) : pr;
                nc_moe_nax_split(inter[ulong(ir) * K + k0 + k], hi, lo);
                sA_hi[idx] = hi;
                sA_lo[idx] = lo;
            } else {
                sA_hi[idx] = bfloat(0.0f);
                sA_lo[idx] = bfloat(0.0f);
            }
        }
        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint nr = idx >> 4;
            const uint jb = idx & 15u;
            const uint n  = n0 + nr;
            if (n < p.k_in) {
                const ulong rid = exp_row_base + n;
                const uchar byte = w2_blk[rid * ulong(nb * 16u) + b * 16u + jb];
                const float sc   = nc_ue8m0_to_f32(w2_scl[rid * ulong(nb) + b]);
                const float2 wp  = kNcE2m1PairLut[byte];
                sW[nr * 32u + jb * 2u]      = nc_moe_nax_bf(wp.x * sc);
                sW[nr * 32u + jb * 2u + 1u] = nc_moe_nax_bf(wp.y * sc);
            } else {
                sW[nr * 32u + jb * 2u]      = bfloat(0.0f);
                sW[nr * 32u + jb * 2u + 1u] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA_hi, tW, acc);
        if (p.s2_single == 0u) op.run(tA_lo, tW, acc);  // same branch for the whole dispatch
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const uint n = n0 + uint(c[0]);
        const uint r = uint(c[1]);
        if (r >= m_cnt || n >= p.k_in) continue;
        const uint pr = s_pair[r];
        part[ulong(pr) * p.k_in + n] = acc[i];
    }
}

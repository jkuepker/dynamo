// shaders/nemochonk/nc_mxfp4_moe_prefill_nax.metal — NemoChonk grouped expert-sorted OCP MXFP4
// (E2M1 + UE8M0 block-32) MoE prefill on M5 NAX (`bfloat x bfloat -> float`), compiled -ffast-math.
//
// Wave 9 overhaul (`DYNAMO_NO_NC_W9_MOE_NAX64=1` falls back to Wave 7 `BM = 32` `*_w7` kernels):
//   * Double-buffered `BM = 64, BN = 64, BK = 64` across `128` threads (`4 x execution_simdgroup` of `16 x 64`):
//     `24 KiB` TG memory (`sW[2][64 * 64]` = `16 KiB` + `sA[64 * 64]` = `8 KiB`), 1 threadgroup barrier per K=64
//     tile (`64` Stage-2 barriers vs `256` in Wave 7 — `4x` reduction!).
//   * `uint4` (`16 B` = 32 nibbles = 1 full MXFP4 block) per-lane decode (`16x` fewer `w_scl` loads, LUT-free E2M1).
//   * Stage 1 writes pre-split `ushort2 {hi, lo}` (`4 B/elem`, zero extra window memory) directly in its epilogue;
//     Stage 2 tracks `or_hi` / `or_lo` via `nc_simd_or_u32` during `sA` staging to losslessly skip zero `tA_lo`
//     or both `tA_hi` + `tA_lo` tiles!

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

static inline ushort2 nc_moe_nax_split_u16x2(float x, bool single_pass) {
    ushort hb = nc_f2bf(x);
    if ((hb & 0x7FFFu) == 0u) hb = 0u;
    if (single_pass || hb == 0u) return ushort2(hb, 0u);
    ushort lb = nc_f2bf(x - nc_bf2f(hb));
    if ((lb & 0x7FFFu) == 0u) lb = 0u;
    return ushort2(hb, lb);
}

// Per-lane `uint4` (16 B = 32 nibbles = 1 OCP MXFP4 block) decode into `sW_buf[64][64]` (`128` threads -> `128` blocks:
// `nr = tid >> 1` in `0..63`, `blk = tid & 1` in `0..1`, `1` `w_scl` load per thread!).
static inline void nc_mxfp4_decode_tile64x64(
    threadgroup bfloat* sW_buf,
    device const uchar* w_blk,
    device const uchar* w_scl,
    ulong               exp_row_base,
    uint                n0,
    uint                n_max,
    uint                nb,
    uint                b0,
    uint                tid)
{
    const uint nr  = tid >> 1;   // 0..63
    const uint blk = tid & 1u;   // 0..1 (cols 0..31 or 32..63)
    const uint n   = n0 + nr;
    threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sW_buf + nr * 64u + blk * 32u);
    if (n >= n_max) {
        dst[0] = uint4(0u);
        dst[1] = uint4(0u);
        dst[2] = uint4(0u);
        dst[3] = uint4(0u);
        return;
    }
    const ulong rid    = exp_row_base + n;
    const ulong blk_id = rid * ulong(nb) + b0 + blk;
    const uint4 wv     = reinterpret_cast<device const uint4*>(w_blk)[blk_id];
    const float sc     = nc_ue8m0_to_f32(w_scl[blk_id]);

    _Pragma("clang loop unroll(full)")
    for (uint w = 0u; w < 4u; ++w) {
        const uint word = wv[w];
        uint4 out_bf;
        _Pragma("clang loop unroll(full)")
        for (uint p = 0u; p < 4u; ++p) {
            const uint byte = (word >> (p * 8u)) & 0xFFu;
            const ushort b0_bf = nc_f2bf(nc_e2m1_to_f32_fast(byte & 0xFu) * sc);
            const ushort b1_bf = nc_f2bf(nc_e2m1_to_f32_fast(byte >> 4)   * sc);
            out_bf[p] = uint(b0_bf) | (uint(b1_bf) << 16);
        }
        dst[w] = out_bf;
    }
}

// ---------------------------------------------------------------------------------------------------------
// 1. On-device expert bucketing + tile table builder (single TG of 512 threads, zero host sync)
//    Supports dynamic `p.tile_m` (`64` for Wave 9 `BM=64`, `32` for Wave 7 `BM=32`; `0` defaults to `32`).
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

    const uint E  = p.num_experts;
    const uint P  = p.num_tokens * p.topk;
    const uint tm = (p.tile_m != 0u) ? p.tile_m : NC_MOE_NAX_TILE_M_W7;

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

    // Prefix sum of tile counts per expert (BM = tm)
    const uint nt = (tid < E && cnt > 0u) ? ((cnt + tm - 1u) / tm) : 0u;
    const uint t_incl = simd_prefix_inclusive_sum(nt);
    if (lane == 31u) s_sg_tot[sg] = t_incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_before = 0u;
    for (uint w = 0u; w < sg; ++w) t_before += s_sg_tot[w];
    const uint my_t0 = t_before + t_incl - nt;
    s_t_off[tid] = my_t0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < E && nt > 0u) {
        for (uint c = 0u; c < nt; ++c) {
            const uint ti = s_t_off[tid] + c;
            if (ti < p.max_tiles) {
                tiles[ti] = uint2(tid, my_off + c * tm);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot_t = 0u;
        for (uint w = 0u; w < 16u; ++w) tot_t += s_sg_tot[w];
        const uint total = min(tot_t, p.max_tiles);
        meta[0] = total;
        if (p.win_tiles > 0u) {
            if ((p.bn128_mask & 4u) != 0u) {
                // R1 packed pair windows (`win_tiles` in 64-row units -> `R_win = win_tiles * 64` actual pairs/window).
                // Layout per window w (8 uints = 32 B):
                //   [0..2]: S1 indirect {gx_s1, cnt_w, 1}, [3..5]: S2 indirect {gx_s2, cnt_w, 1},
                //   [6]: win_t_base, [7]: win_p_base.
                const uint R_win = p.win_tiles * NC_MOE_NAX_TILE_M;
                const uint mt32  = (P / NC_MOE_NAX_TILE_M_W7) + min(P, E);
                const uint mt_hi = max(p.max_tiles, mt32);
                const uint nwin  = (mt_hi + p.win_tiles - 1u) / p.win_tiles;
                const uint gx_s1 = (p.n_inter + 63u) / 64u;
                const uint gx_s2 = (p.k_in + 63u) / 64u;
                uint ti = 0u;
                for (uint w = 0u; w < nwin; ++w) {
                    const uint t_base = ti;
                    uint p_base = 0u;
                    if (ti < total) {
                        p_base = tiles[ti].y;
                        while (ti < total) {
                            const uint2 tl = tiles[ti];
                            const uint m_end = min(tl.y + tm, offs[tl.x + 1u]);
                            if (ti > t_base && (m_end - p_base) > R_win) break;
                            ++ti;
                        }
                    }
                    const uint cnt_w = ti - t_base;
                    ind[w * 8u + 0u] = gx_s1;
                    ind[w * 8u + 1u] = cnt_w;
                    ind[w * 8u + 2u] = 1u;
                    ind[w * 8u + 3u] = gx_s2;
                    ind[w * 8u + 4u] = cnt_w;
                    ind[w * 8u + 5u] = 1u;
                    ind[w * 8u + 6u] = t_base;
                    ind[w * 8u + 7u] = p_base;
                }
                meta[1] = ti;
            } else {
                const uint nwin = (p.max_tiles + p.win_tiles - 1u) / p.win_tiles;
                const uint s1_bn = ((p.bn128_mask & 1u) != 0u) ? 128u : 64u;
                const uint s2_bn = ((p.bn128_mask & 2u) != 0u) ? 128u : 64u;
                for (uint w = 0u; w < nwin; ++w) {
                    const uint base = w * p.win_tiles;
                    const uint cnt_w = (total > base) ? min(total - base, p.win_tiles) : 0u;
                    ind[w * 6u + 0u] = (p.n_inter + s1_bn - 1u) / s1_bn;
                    ind[w * 6u + 1u] = cnt_w;
                    ind[w * 6u + 2u] = 1u;
                    ind[w * 6u + 3u] = (p.k_in + s2_bn - 1u) / s2_bn;
                    ind[w * 6u + 4u] = cnt_w;
                    ind[w * 6u + 5u] = 1u;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 2. Wave 9 Double-Buffered Grouped MXFP4 MoE NAX Stage 1 (`BM = 64, BN = 64, BK = 64`, `K % 64 == 0`):
//    inter_u2[row, n] = pre-split ushort2 {hi, lo} of clamped_relu2(x[tok] @ W1[eid, n]^T, clamp_scale)
//    128 threads = 4 x execution_simdgroup (each SG owns 16 x 64 M-subtile), 24 KiB TG SRAM.
//    Grid: (ceil(n_inter / 64), win_tiles_or_max_tiles) x 128 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_nax_stage1(
    device const ushort*  x_bf16       [[buffer(0)]],
    device const uchar*   w1_blk       [[buffer(1)]],
    device const uchar*   w1_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device ushort2*       inter_u2     [[buffer(7)]],
    constant NcMoeParams& p            [[buffer(8)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sW[2][64 * 64];  // 16 KiB
    threadgroup bfloat sA[64 * 64];     //  8 KiB (4 disjoint [16 x 64] per-SG slices)
    threadgroup uint   s_pair[64];

    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_end = offs[eid + 1u];
    const uint m_cnt = min(64u, m_end - m0);
    const uint n0    = tg.x * 64u;
    if (n0 >= p.n_inter || m_cnt == 0u) return;

    const uint K  = p.k_in;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.n_inter;

    if (tid < 64u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    nc_mxfp4_decode_tile64x64(sW[0], w1_blk, w1_scl, exp_row_base, n0, p.n_inter, nb, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0    = sg * 16u;
    const uint sg_mrows = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live     = sg_mrows > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    uint s = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 2u, s ^= 1u) {
        const uint k0 = b0 * 32u;
        if (b0 + 2u < nb) {
            nc_mxfp4_decode_tile64x64(sW[s ^ 1u], w1_blk, w1_scl, exp_row_base, n0, p.n_inter, nb, b0 + 2u, tid);
        }
        if (live) {
            _Pragma("clang loop unroll(full)")
            for (uint u = lane; u < 16u * 8u; u += 32u) {
                const uint r_loc = u >> 3;
                const uint q     = u & 7u;
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u);
                if (r_loc < sg_mrows) {
                    const uint pr  = s_pair[sg_m0 + r_loc];
                    const uint tok = pr / p.topk;
                    *dst = *reinterpret_cast<device const uint4*>(x_bf16 + ulong(tok) * K + k0 + q * 8u);
                } else {
                    *dst = uint4(0u);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tw_t tW(sW[s], extents<int, 64, 64>());
            op.run(tA_sg, tW, acc);
        }
        if (b0 + 2u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (live) {
        const bool single = (p.s2_single != 0u);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m0 + uint(c[1]);
            if (r >= m_cnt || n >= p.n_inter) continue;
            const uint pr = s_pair[r];
            const uint ir = (p.win_tiles > 0u) ? (tg.y * 64u + r) : pr;
            const float act = nc_clamped_relu2_f32(acc[i], p.clamp_scale);
            inter_u2[ulong(ir) * p.n_inter + n] = nc_moe_nax_split_u16x2(act, single);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 3. Wave 9 Double-Buffered Grouped MXFP4 MoE NAX Stage 2 (`BM = 64, BN = 64, BK = 64`, `K % 64 == 0`):
//    Reads pre-split `ushort2 {hi, lo}` from `inter_u2`, tracks `sg_has_hi` / `sg_has_lo` via `nc_simd_or_u32`
//    during `sA` staging, and losslessly skips zero `tA_lo` or both `tA_hi` + `tA_lo` tiles!
//    128 threads = 4 x execution_simdgroup, 24 KiB TG SRAM, 1 TG barrier per K=64 step (64 barriers at K=4096).
//    Grid: (ceil(k_in / 64), win_tiles_or_max_tiles) x 128 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_nax_stage2(
    device const ushort2* inter_u2     [[buffer(0)]],
    device const uchar*   w2_blk       [[buffer(1)]],
    device const uchar*   w2_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device float*         part         [[buffer(7)]],
    constant NcMoeParams& p            [[buffer(8)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sW[2][64 * 64];  // 16 KiB
    threadgroup bfloat sA[64 * 64];     //  8 KiB (4 disjoint [16 x 64] per-SG slices)
    threadgroup uint   s_pair[64];

    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_end = offs[eid + 1u];
    const uint m_cnt = min(64u, m_end - m0);
    const uint n0    = tg.x * 64u;
    if (n0 >= p.k_in || m_cnt == 0u) return;

    const uint K  = p.n_inter;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.k_in;

    if (tid < 64u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    nc_mxfp4_decode_tile64x64(sW[0], w2_blk, w2_scl, exp_row_base, n0, p.k_in, nb, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0    = sg * 16u;
    const uint sg_mrows = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live     = sg_mrows > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);
    threadgroup uint*   sA_u  = reinterpret_cast<threadgroup uint*>(sA_sg);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const bool do_lo = (p.s2_single == 0u);
    uint s = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 2u, s ^= 1u) {
        const uint k0 = b0 * 32u;
        if (b0 + 2u < nb) {
            nc_mxfp4_decode_tile64x64(sW[s ^ 1u], w2_blk, w2_scl, exp_row_base, n0, p.k_in, nb, b0 + 2u, tid);
        }
        if (live) {
            uint lo_packed[16];
            uint my_or_hi = 0u;
            uint my_or_lo = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 16u; ++u) {
                const uint idx2  = lane + u * 32u;  // 0..511 (16 rows x 32 pairs)
                const uint r_loc = idx2 >> 5;       // 0..15
                const uint kp    = idx2 & 31u;      // 0..31 (cols 2*kp, 2*kp+1)
                uint2 raw = uint2(0u, 0u);
                if (r_loc < sg_mrows) {
                    const uint r  = sg_m0 + r_loc;
                    const uint pr = s_pair[r];
                    const uint ir = (p.win_tiles > 0u) ? (tg.y * 64u + r) : pr;
                    raw = *reinterpret_cast<device const uint2*>(inter_u2 + ulong(ir) * K + k0 + 2u * kp);
                }
                const uint hi_pair = (raw.x & 0xFFFFu) | (raw.y << 16);
                const uint lo_pair = (raw.x >> 16)     | (raw.y & 0xFFFF0000u);
                sA_u[idx2]   = hi_pair;
                lo_packed[u] = lo_pair;
                my_or_hi |= (hi_pair & 0x7FFF7FFFu);
                my_or_lo |= (lo_pair & 0x7FFF7FFFu);
            }
            const uint sg_has_hi = nc_simd_or_u32(my_or_hi);
            const uint sg_has_lo = do_lo ? nc_simd_or_u32(my_or_lo) : 0u;

            tw_t tW(sW[s], extents<int, 64, 64>());
            if (sg_has_hi != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc);
            }
            if (sg_has_lo != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 16u; ++u) {
                    sA_u[lane + u * 32u] = lo_packed[u];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc);
            }
        }
        if (b0 + 2u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (live) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m0 + uint(c[1]);
            if (r >= m_cnt || n >= p.k_in) continue;
            const uint pr = s_pair[r];
            part[ulong(pr) * p.k_in + n] = acc[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 4. Wave 10 split-plane kernels (`DYNAMO_NO_NC_W10_MOE_S2_BN128=1` rollback to sections 2 and 3):
//    `inter` is two BF16 planes, hi [R, n_inter] and (2-pass only) lo [R, n_inter], so both passes move
//    coalesced 16 B `uint4` rows and no low half is parked in registers. One staged `sA` tile serves `NT`
//    consecutive 64-col N tiles (`NT = 2` -> BN = 128): `sW[0]` / `sW[1]` hold the two weight tiles.
//    Every matmul is the same `16 x 64 x 64` NAX op, in the same K order, as sections 2 / 3, so the results
//    are bit-identical to them. 24 KiB TG SRAM, 2 TG barriers per K = 64 step.
//    Requires BM = 64 (`tile_m`), `K % 64 == 0` and `N % (64 * NT) == 0`.
// ---------------------------------------------------------------------------------------------------------
template <uint NT>
static inline void nc_mxfp4_moe_s1_split_impl(
    device const ushort*   x_bf16,
    device const uchar*    w1_blk,
    device const uchar*    w1_scl,
    device const uint*     offs,
    device const uint*     sorted_pairs,
    device const uint2*    tiles,
    device const uint*     meta,
    device ushort*         inter_hi,
    device ushort*         inter_lo,
    constant NcMoeParams&  p,
    threadgroup bfloat*    sW,       // [2][64 * 64]
    threadgroup bfloat*    sA,       // [64 * 64]
    threadgroup uint*      s_pair,   // [64]
    uint2 tg, uint tid, uint sg, uint lane)
{
    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_cnt = min(64u, offs[eid + 1u] - m0);
    const uint n0    = tg.x * 64u * NT;
    if (n0 >= p.n_inter || m_cnt == 0u) return;

    const uint K  = p.k_in;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.n_inter;

    if (tid < 64u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0    = sg * 16u;
    const uint sg_mrows = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live     = sg_mrows > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc0 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (NT == 2u && acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    for (uint b0 = 0u; b0 < nb; b0 += 2u) {
        const uint k0 = b0 * 32u;
        for (uint nt = 0u; nt < NT; ++nt) {
            nc_mxfp4_decode_tile64x64(sW + nt * 4096u, w1_blk, w1_scl, exp_row_base, n0 + nt * 64u, p.n_inter,
                                      nb, b0, tid);
        }
        if (live) {
            _Pragma("clang loop unroll(full)")
            for (uint u = lane; u < 16u * 8u; u += 32u) {
                const uint r_loc = u >> 3;
                const uint q     = u & 7u;
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u);
                if (r_loc < sg_mrows) {
                    const uint tok = s_pair[sg_m0 + r_loc] / p.topk;
                    *dst = *reinterpret_cast<device const uint4*>(x_bf16 + ulong(tok) * K + k0 + q * 8u);
                } else {
                    *dst = uint4(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            tw_t tW0(sW, extents<int, 64, 64>());
            op.run(tA_sg, tW0, acc0);
            if (NT == 2u) {
                tw_t tW1(sW + 4096u, extents<int, 64, 64>());
                op.run(tA_sg, tW1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
        const bool single = (p.s2_single != 0u);
        for (uint nt = 0u; nt < NT; ++nt) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (!acc0.is_valid_element(i)) continue;
                const auto c = acc0.get_multidimensional_index(i);
                const uint n = n0 + nt * 64u + uint(c[0]);
                const uint r = sg_m0 + uint(c[1]);
                if (r >= m_cnt || n >= p.n_inter) continue;
                const uint ir = (p.win_tiles > 0u) ? (tg.y * 64u + r) : s_pair[r];
                const float act = nc_clamped_relu2_f32(nt == 0u ? acc0[i] : acc1[i], p.clamp_scale);
                const ushort2 split = nc_moe_nax_split_u16x2(act, single);
                const ulong at = ulong(ir) * p.n_inter + n;
                inter_hi[at] = split.x;
                if (!single) inter_lo[at] = split.y;
            }
        }
    }
}

#define NC_MOE_S1_SPLIT_ARGS                                                                \
    device const ushort* x_bf16 [[buffer(0)]], device const uchar* w1_blk [[buffer(1)]],    \
    device const uchar* w1_scl [[buffer(2)]], device const uint* offs [[buffer(3)]],        \
    device const uint* sorted_pairs [[buffer(4)]], device const uint2* tiles [[buffer(5)]], \
    device const uint* meta [[buffer(6)]], device ushort* inter_hi [[buffer(7)]],           \
    device ushort* inter_lo [[buffer(8)]], constant NcMoeParams& p [[buffer(9)]],           \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],    \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
#define NC_MOE_S1_SPLIT_BODY(NT)                                                                                \
    threadgroup bfloat sW[2 * 64 * 64];                                                                         \
    threadgroup bfloat sA[64 * 64];                                                                             \
    threadgroup uint   s_pair[64];                                                                              \
    nc_mxfp4_moe_s1_split_impl<NT>(x_bf16, w1_blk, w1_scl, offs, sorted_pairs, tiles, meta, inter_hi, inter_lo, \
                                   p, sW, sA, s_pair, tg, tid, sg, lane)

// Grid: (ceil(n_inter / (64 * NT)), win_tiles_or_max_tiles) x 128 threads
kernel void nc_mxfp4_moe_nax_stage1_split(NC_MOE_S1_SPLIT_ARGS)
{
    NC_MOE_S1_SPLIT_BODY(1u);
}

kernel void nc_mxfp4_moe_nax_stage1_bn128(NC_MOE_S1_SPLIT_ARGS)
{
    NC_MOE_S1_SPLIT_BODY(2u);
}

#undef NC_MOE_S1_SPLIT_ARGS
#undef NC_MOE_S1_SPLIT_BODY

// Grid: (ceil(k_in / 128), win_tiles_or_max_tiles) x 128 threads
kernel void nc_mxfp4_moe_nax_stage2_bn128(
    device const ushort*  inter_hi     [[buffer(0)]],
    device const uchar*   w2_blk       [[buffer(1)]],
    device const uchar*   w2_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device const ushort*  inter_lo     [[buffer(7)]],
    device float*         part         [[buffer(8)]],
    constant NcMoeParams& p            [[buffer(9)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sW[2 * 64 * 64];  // 16 KiB: two weight tiles (N0, N0 + 64)
    threadgroup bfloat sA[64 * 64];      //  8 KiB (4 disjoint [16 x 64] per-SG slices)
    threadgroup uint   s_pair[64];

    const uint ti = p.win_base + tg.y;
    if (ti >= meta[0]) return;
    const uint2 tile = tiles[ti];
    const uint eid   = tile.x;
    const uint m0    = tile.y;
    const uint m_cnt = min(64u, offs[eid + 1u] - m0);
    const uint n0    = tg.x * 128u;
    if (n0 >= p.k_in || m_cnt == 0u) return;

    const uint K  = p.n_inter;
    const uint nb = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.k_in;

    if (tid < 64u) {
        s_pair[tid] = (tid < m_cnt) ? sorted_pairs[m0 + tid] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0    = sg * 16u;
    const uint sg_mrows = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live     = sg_mrows > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc0 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    const bool do_lo = (p.s2_single == 0u);
    for (uint b0 = 0u; b0 < nb; b0 += 2u) {
        const uint k0 = b0 * 32u;
        uint sg_has_hi = 0u;
        if (live) {
            uint my_or = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint u = lane; u < 16u * 8u; u += 32u) {
                const uint r_loc = u >> 3;
                const uint q     = u & 7u;
                uint4 val = uint4(0u);
                if (r_loc < sg_mrows) {
                    const uint r  = sg_m0 + r_loc;
                    const uint ir = (p.win_tiles > 0u) ? (tg.y * 64u + r) : s_pair[r];
                    val = *reinterpret_cast<device const uint4*>(inter_hi + ulong(ir) * K + k0 + q * 8u);
                }
                *reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u) = val;
                my_or |= (val.x | val.y | val.z | val.w) & 0x7FFF7FFFu;
            }
            sg_has_hi = nc_simd_or_u32(my_or);
        }
        nc_mxfp4_decode_tile64x64(sW, w2_blk, w2_scl, exp_row_base, n0, p.k_in, nb, b0, tid);
        nc_mxfp4_decode_tile64x64(sW + 4096u, w2_blk, w2_scl, exp_row_base, n0 + 64u, p.k_in, nb, b0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // `lo` is zero wherever `hi` is, so an all-zero `hi` tile skips both passes.
        if (sg_has_hi != 0u) {
            tw_t tW0(sW, extents<int, 64, 64>());
            tw_t tW1(sW + 4096u, extents<int, 64, 64>());
            op.run(tA_sg, tW0, acc0);
            op.run(tA_sg, tW1, acc1);
            if (do_lo) {
                simdgroup_barrier(mem_flags::mem_threadgroup);  // `sA_sg` consumed
                uint my_or = 0u;
                _Pragma("clang loop unroll(full)")
                for (uint u = lane; u < 16u * 8u; u += 32u) {
                    const uint r_loc = u >> 3;
                    const uint q     = u & 7u;
                    uint4 val = uint4(0u);
                    if (r_loc < sg_mrows) {
                        const uint r  = sg_m0 + r_loc;
                        const uint ir = (p.win_tiles > 0u) ? (tg.y * 64u + r) : s_pair[r];
                        val = *reinterpret_cast<device const uint4*>(inter_lo + ulong(ir) * K + k0 + q * 8u);
                    }
                    *reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u) = val;
                    my_or |= (val.x | val.y | val.z | val.w) & 0x7FFF7FFFu;
                }
                if (nc_simd_or_u32(my_or) != 0u) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op.run(tA_sg, tW0, acc0);
                    op.run(tA_sg, tW1, acc1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
        for (uint nt = 0u; nt < 2u; ++nt) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (!acc0.is_valid_element(i)) continue;
                const auto c = acc0.get_multidimensional_index(i);
                const uint n = n0 + nt * 64u + uint(c[0]);
                const uint r = sg_m0 + uint(c[1]);
                if (r >= m_cnt || n >= p.k_in) continue;
                part[ulong(s_pair[r]) * p.k_in + n] = nt == 0u ? acc0[i] : acc1[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// 5. Wave 7 `BM = 32, BN = 64, BK = 32` Rollback Kernels (`DYNAMO_NO_NC_W9_MOE_NAX64=1` or `K % 64 != 0`):
// ---------------------------------------------------------------------------------------------------------
kernel void nc_mxfp4_moe_nax_stage1_w7(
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
        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint nr = idx >> 4;
            const uint jb = idx & 15u;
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

kernel void nc_mxfp4_moe_nax_stage2_w7(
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
        if (p.s2_single == 0u) op.run(tA_lo, tW, acc);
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

// ---------------------------------------------------------------------------------------------------------
// 6. Round 1 W-Tile Decode-Once Looping M-Tiles (`BM = 128` = 2 x 64 M-tiles, `BN = 64, BK = 64`, `K % 64 == 0`):
//    Rollback: `DYNAMO_NO_NC_R1_MOE_WREUSE=1`.
//    * Each TG owns up to 128 rows of one expert for one 64-col N-tile, decoding each K=64 MXFP4 weight tile
//      ONCE into `sW[2][64 * 64]` and looping active M-tiles (`[0..63]`, `[64..127]`) over it!
//    * Uses the EXACT same `16 x 64 x 64` `matmul2d` op and K-loop order as Wave 9 `BM = 64` -> 0-bit identical!
//    * Uses packed pair windows (`ir = (m0 + r) - p_base`) so `inter_u2` packs densely with zero tile padding
//      (cutting 1K windows from 8 -> 3 and 4K windows from 15 -> 11) and coalesced `inter_u2` access!
//    * `TM = 128`: 24 KiB TG SRAM (`sW[2][4096]` + `sA[4096]`), 64 FP32 accumulators/thread (zero spills).
//    * Round 2 `TM = 256` (8 SGs, rollback `DYNAMO_NO_NC_R2_MOE_MLOOP=1`): 4 x 64 M-tiles share one W decode; each SG
//      still owns two 16-row slices, so accumulators stay at 64 FP32/thread. TG memory is 16 + 16 = 32 KiB.
// ---------------------------------------------------------------------------------------------------------
template <uint TM>
[[kernel]] void nc_mxfp4_moe_nax_stage1_wreuse_t(
    device const ushort*  x_bf16       [[buffer(0)]],
    device const uchar*   w1_blk       [[buffer(1)]],
    device const uchar*   w1_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device ushort2*       inter_u2     [[buffer(7)]],
    device const uint*    ind          [[buffer(8)]],
    constant NcMoeParams& p            [[buffer(9)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sW[2][64 * 64];  // 16 KiB
    threadgroup bfloat sA[(TM / 2u) * 64u];  // one [16 x 64] slice per SG (TM / 32 SGs)

    uint ti     = tg.y;
    uint p_base = 0u;
    if (p.win_tiles > 0u) {
        const uint cnt_w = ind[p.win_base * 8u + 1u];
        if (tg.y >= cnt_w) return;
        ti     = ind[p.win_base * 8u + 6u] + tg.y;
        p_base = ind[p.win_base * 8u + 7u];
    }
    if (ti >= meta[0]) return;
    const uint2 tile  = tiles[ti];
    const uint  eid   = tile.x;
    const uint  m0    = tile.y;
    const uint  m_end = offs[eid + 1u];
    const uint  m_cnt = (m_end > m0) ? min(TM, m_end - m0) : 0u;
    const uint  n0    = tg.x * 64u;
    if (n0 >= p.n_inter || m_cnt == 0u) return;

    const uint  K            = p.k_in;
    const uint  nb           = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.n_inter;

    // The decoder partitions one tile over 128 threads; a wider threadgroup shares that single decode.
    if (tid < 128u) nc_mxfp4_decode_tile64x64(sW[0], w1_blk, w1_scl, exp_row_base, n0, p.n_inter, nb, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0 = sg * 16u;
    const uint rows0 = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live0 = rows0 > 0u;
    const uint sg_m1 = TM / 2u + sg * 16u;
    const uint rows1 = (sg_m1 < m_cnt) ? min(16u, m_cnt - sg_m1) : 0u;
    const bool live1 = rows1 > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc0 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    uint s = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 2u, s ^= 1u) {
        const uint k0 = b0 * 32u;
        if (b0 + 2u < nb) {
            if (tid < 128u) nc_mxfp4_decode_tile64x64(sW[s ^ 1u], w1_blk, w1_scl, exp_row_base, n0, p.n_inter, nb, b0 + 2u, tid);
        }
        tw_t tW(sW[s], extents<int, 64, 64>());
        if (live0) {
            _Pragma("clang loop unroll(full)")
            for (uint u = lane; u < 16u * 8u; u += 32u) {
                const uint r_loc = u >> 3;
                const uint q     = u & 7u;
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u);
                if (r_loc < rows0) {
                    const uint tok = sorted_pairs[m0 + sg_m0 + r_loc] / p.topk;
                    *dst = *reinterpret_cast<device const uint4*>(x_bf16 + ulong(tok) * K + k0 + q * 8u);
                } else {
                    *dst = uint4(0u);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA_sg, tW, acc0);
        }
        if (live1) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint u = lane; u < 16u * 8u; u += 32u) {
                const uint r_loc = u >> 3;
                const uint q     = u & 7u;
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sA_sg + r_loc * 64u + q * 8u);
                if (r_loc < rows1) {
                    const uint tok = sorted_pairs[m0 + sg_m1 + r_loc] / p.topk;
                    *dst = *reinterpret_cast<device const uint4*>(x_bf16 + ulong(tok) * K + k0 + q * 8u);
                } else {
                    *dst = uint4(0u);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA_sg, tW, acc1);
        }
        if (b0 + 2u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool single = (p.s2_single != 0u);
    if (live0) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            if (!acc0.is_valid_element(i)) continue;
            const auto c = acc0.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m0 + uint(c[1]);
            if (r >= m_cnt || n >= p.n_inter) continue;
            const uint ir = (p.win_tiles > 0u) ? ((m0 + r) - p_base) : (m0 + r);
            const float act = nc_clamped_relu2_f32(acc0[i], p.clamp_scale);
            inter_u2[ulong(ir) * p.n_inter + n] = nc_moe_nax_split_u16x2(act, single);
        }
    }
    if (live1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (!acc1.is_valid_element(i)) continue;
            const auto c = acc1.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m1 + uint(c[1]);
            if (r >= m_cnt || n >= p.n_inter) continue;
            const uint ir = (p.win_tiles > 0u) ? ((m0 + r) - p_base) : (m0 + r);
            const float act = nc_clamped_relu2_f32(acc1[i], p.clamp_scale);
            inter_u2[ulong(ir) * p.n_inter + n] = nc_moe_nax_split_u16x2(act, single);
        }
    }
}

template <uint TM>
[[kernel]] void nc_mxfp4_moe_nax_stage2_wreuse_t(
    device const ushort2* inter_u2     [[buffer(0)]],
    device const uchar*   w2_blk       [[buffer(1)]],
    device const uchar*   w2_scl       [[buffer(2)]],
    device const uint*    offs         [[buffer(3)]],
    device const uint*    sorted_pairs [[buffer(4)]],
    device const uint2*   tiles        [[buffer(5)]],
    device const uint*    meta         [[buffer(6)]],
    device float*         part         [[buffer(7)]],
    device const uint*    ind          [[buffer(8)]],
    constant NcMoeParams& p            [[buffer(9)]],
    uint2                 tg           [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]],
    uint                  sg           [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sW[2][64 * 64];  // 16 KiB
    threadgroup bfloat sA[(TM / 2u) * 64u];  // one [16 x 64] slice per SG (TM / 32 SGs)

    uint ti     = tg.y;
    uint p_base = 0u;
    if (p.win_tiles > 0u) {
        const uint cnt_w = ind[p.win_base * 8u + 1u];
        if (tg.y >= cnt_w) return;
        ti     = ind[p.win_base * 8u + 6u] + tg.y;
        p_base = ind[p.win_base * 8u + 7u];
    }
    if (ti >= meta[0]) return;
    const uint2 tile  = tiles[ti];
    const uint  eid   = tile.x;
    const uint  m0    = tile.y;
    const uint  m_end = offs[eid + 1u];
    const uint  m_cnt = (m_end > m0) ? min(TM, m_end - m0) : 0u;
    const uint  n0    = tg.x * 64u;
    if (n0 >= p.k_in || m_cnt == 0u) return;

    const uint  K            = p.n_inter;
    const uint  nb           = K >> 5;
    const ulong exp_row_base = ulong(eid) * p.k_in;

    // The decoder partitions one tile over 128 threads; a wider threadgroup shares that single decode.
    if (tid < 128u) nc_mxfp4_decode_tile64x64(sW[0], w2_blk, w2_scl, exp_row_base, n0, p.k_in, nb, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m0 = sg * 16u;
    const uint rows0 = (sg_m0 < m_cnt) ? min(16u, m_cnt - sg_m0) : 0u;
    const bool live0 = rows0 > 0u;
    const uint sg_m1 = TM / 2u + sg * 16u;
    const uint rows1 = (sg_m1 < m_cnt) ? min(16u, m_cnt - sg_m1) : 0u;
    const bool live1 = rows1 > 0u;
    threadgroup bfloat* sA_sg = sA + sg * (16u * 64u);
    threadgroup uint*   sA_u  = reinterpret_cast<threadgroup uint*>(sA_sg);

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta_t = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>;
    using tw_t = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    ta_t tA_sg(sA_sg, extents<int, 64, 16>());
    auto acc0 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<ta_t, tw_t, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    const bool do_lo = (p.s2_single == 0u);
    uint s = 0u;
    for (uint b0 = 0u; b0 < nb; b0 += 2u, s ^= 1u) {
        const uint k0 = b0 * 32u;
        if (b0 + 2u < nb) {
            if (tid < 128u) nc_mxfp4_decode_tile64x64(sW[s ^ 1u], w2_blk, w2_scl, exp_row_base, n0, p.k_in, nb, b0 + 2u, tid);
        }
        tw_t tW(sW[s], extents<int, 64, 64>());
        if (live0) {
            uint lo_packed[16];
            uint my_or_hi = 0u;
            uint my_or_lo = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 16u; ++u) {
                const uint idx2  = lane + u * 32u;
                const uint r_loc = idx2 >> 5;
                const uint kp    = idx2 & 31u;
                uint2 raw = uint2(0u, 0u);
                if (r_loc < rows0) {
                    const uint r  = sg_m0 + r_loc;
                    const uint ir = (p.win_tiles > 0u) ? ((m0 + r) - p_base) : (m0 + r);
                    raw = *reinterpret_cast<device const uint2*>(inter_u2 + ulong(ir) * K + k0 + 2u * kp);
                }
                const uint hi_pair = (raw.x & 0xFFFFu) | (raw.y << 16);
                const uint lo_pair = (raw.x >> 16)     | (raw.y & 0xFFFF0000u);
                sA_u[idx2]   = hi_pair;
                lo_packed[u] = lo_pair;
                my_or_hi |= (hi_pair & 0x7FFF7FFFu);
                my_or_lo |= (lo_pair & 0x7FFF7FFFu);
            }
            const uint sg_has_hi = nc_simd_or_u32(my_or_hi);
            const uint sg_has_lo = do_lo ? nc_simd_or_u32(my_or_lo) : 0u;
            if (sg_has_hi != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc0);
            }
            if (sg_has_lo != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 16u; ++u) {
                    sA_u[lane + u * 32u] = lo_packed[u];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc0);
            }
        }
        if (live1) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint lo_packed[16];
            uint my_or_hi = 0u;
            uint my_or_lo = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < 16u; ++u) {
                const uint idx2  = lane + u * 32u;
                const uint r_loc = idx2 >> 5;
                const uint kp    = idx2 & 31u;
                uint2 raw = uint2(0u, 0u);
                if (r_loc < rows1) {
                    const uint r  = sg_m1 + r_loc;
                    const uint ir = (p.win_tiles > 0u) ? ((m0 + r) - p_base) : (m0 + r);
                    raw = *reinterpret_cast<device const uint2*>(inter_u2 + ulong(ir) * K + k0 + 2u * kp);
                }
                const uint hi_pair = (raw.x & 0xFFFFu) | (raw.y << 16);
                const uint lo_pair = (raw.x >> 16)     | (raw.y & 0xFFFF0000u);
                sA_u[idx2]   = hi_pair;
                lo_packed[u] = lo_pair;
                my_or_hi |= (hi_pair & 0x7FFF7FFFu);
                my_or_lo |= (lo_pair & 0x7FFF7FFFu);
            }
            const uint sg_has_hi = nc_simd_or_u32(my_or_hi);
            const uint sg_has_lo = do_lo ? nc_simd_or_u32(my_or_lo) : 0u;
            if (sg_has_hi != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc1);
            }
            if (sg_has_lo != 0u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < 16u; ++u) {
                    sA_u[lane + u * 32u] = lo_packed[u];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA_sg, tW, acc1);
            }
        }
        if (b0 + 2u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (live0) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            if (!acc0.is_valid_element(i)) continue;
            const auto c = acc0.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m0 + uint(c[1]);
            if (r >= m_cnt || n >= p.k_in) continue;
            const uint pr = sorted_pairs[m0 + r];
            part[ulong(pr) * p.k_in + n] = acc0[i];
        }
    }
    if (live1) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (!acc1.is_valid_element(i)) continue;
            const auto c = acc1.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint r = sg_m1 + uint(c[1]);
            if (r >= m_cnt || n >= p.k_in) continue;
            const uint pr = sorted_pairs[m0 + r];
            part[ulong(pr) * p.k_in + n] = acc1[i];
        }
    }
}

template [[host_name("nc_mxfp4_moe_nax_stage1_wreuse")]] [[kernel]]
decltype(nc_mxfp4_moe_nax_stage1_wreuse_t<128u>) nc_mxfp4_moe_nax_stage1_wreuse_t<128u>;
template [[host_name("nc_mxfp4_moe_nax_stage1_wreuse256")]] [[kernel]]
decltype(nc_mxfp4_moe_nax_stage1_wreuse_t<256u>) nc_mxfp4_moe_nax_stage1_wreuse_t<256u>;
template [[host_name("nc_mxfp4_moe_nax_stage2_wreuse")]] [[kernel]]
decltype(nc_mxfp4_moe_nax_stage2_wreuse_t<128u>) nc_mxfp4_moe_nax_stage2_wreuse_t<128u>;
template [[host_name("nc_mxfp4_moe_nax_stage2_wreuse256")]] [[kernel]]
decltype(nc_mxfp4_moe_nax_stage2_wreuse_t<256u>) nc_mxfp4_moe_nax_stage2_wreuse_t<256u>;

// shaders/nemochonk/nc_bf16_gemv.metal — NemoChonk rows-exact BF16 GEMV (decode / verify R = 1..4)
// and exact FP32 device argmax. Compiled IEEE-strict (-fno-fast-math).
//
// Rows-exact (G0): lane `lane` owns 8-element chunks c = lane, lane + 32, ... of every weight row,
// accumulating in ascending chunk / element order with `fma` and reducing via `nc_simd_sum`.
// Identical per-row arithmetic across R = 1..4 and 2D row tiles -> 0-bit parity `off == mtp`!

#include "nc_common.h"

template <uint RMAX, uint NR, uint SG>
static inline void nc_bf16_gemv_impl(
    device const ushort*   x,
    device const ushort*   w,
    device void*           y,
    constant NcGemvParams& p,
    uint2                  tg,
    uint                   sg,
    uint                   lane,
    uint                   eff_rows)
{
    const uint n0 = (tg.x * SG + sg) * NR;
    const uint r0 = tg.y * RMAX;
    if (n0 >= p.n || r0 >= eff_rows) return;
    const uint R = min(RMAX, eff_rows - r0);
    const uint nr = min(NR, p.n - n0);
    const uint kv = p.k >> 3;
    const uint k_rem = p.k & 7u;

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    for (uint c = lane; c < kv; c += 32u) {
        float xf[RMAX][8];
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R) {
                device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                nc_unpack8(x4[c], xf[r]);
            }
        }
        for (uint j = 0u; j < NR; ++j) {
            if (j < nr) {
                device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(n0 + j) * p.k);
                float wf[8];
                nc_unpack8(w4[c], wf);
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        float a = acc[j][r];
                        for (uint e = 0u; e < 8u; ++e) {
                            a = fma(wf[e], xf[r][e], a);
                        }
                        acc[j][r] = a;
                    }
                }
            }
        }
    }

    if (k_rem != 0u && lane == (kv & 31u)) {
        const uint k0 = kv << 3;
        for (uint j = 0u; j < NR; ++j) {
            if (j < nr) {
                const ulong wb = ulong(n0 + j) * p.k + k0;
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        const ulong xb = ulong(r0 + r) * p.x_stride + k0;
                        float a = acc[j][r];
                        for (uint e = 0u; e < k_rem; ++e) {
                            a = fma(nc_bf2f(w[wb + e]), nc_bf2f(x[xb + e]), a);
                        }
                        acc[j][r] = a;
                    }
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        if (j < nr) {
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    const float s = nc_simd_sum(acc[j][r]);
                    if (lane == 0u) {
                        const ulong yi = ulong(r0 + r) * p.y_stride + (n0 + j);
                        if (p.out_f32 != 0u) {
                            reinterpret_cast<device float*>(y)[yi] = s;
                        } else {
                            reinterpret_cast<device ushort*>(y)[yi] = nc_f2bf(s);
                        }
                    }
                }
            }
        }
    }
}

// Monomorphic R = 1 roofline variant: Grid (ceil(N / 32), 1) x 256 threads (8 SG x 4 outputs)
kernel void nc_bf16_gemv_r1(
    device const ushort*   x    [[buffer(0)]],
    device const ushort*   w    [[buffer(1)]],
    device void*           y    [[buffer(2)]],
    constant NcGemvParams& p    [[buffer(3)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    nc_bf16_gemv_impl<1u, 4u, 8u>(x, w, y, p, tg, sg, lane, p.rows);
}

// Monomorphic R <= 4 (and tiled arbitrary R) variant: Grid (ceil(N / 16), ceil(rows / 4)) x 256 threads
kernel void nc_bf16_gemv_r4(
    device const ushort*   x    [[buffer(0)]],
    device const ushort*   w    [[buffer(1)]],
    device void*           y    [[buffer(2)]],
    constant NcGemvParams& p    [[buffer(3)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    nc_bf16_gemv_impl<4u, 2u, 8u>(x, w, y, p, tg, sg, lane, p.rows);
}

// Round 1 device-predicated `d_active_rows` BF16 LM head GEMV (`DYNAMO_NO_NC_R1_BF16_NOSYNC_ER=1` rollback):
//   Reads `eff_rows = clamp(d_active_rows[0], 1, p.rows)` on-device, eliminating the mid-verify CPU sync!
//   Grid: (ceil(N / 16), ceil(rows / 4)) x 256 threads (0-bit identical to `nc_bf16_gemv_{r1,r4}`)
kernel void nc_bf16_gemv_lm_head_r4(
    device const ushort*   x             [[buffer(0)]],
    device const ushort*   w             [[buffer(1)]],
    device void*           y             [[buffer(2)]],
    device const uint*     d_active_rows [[buffer(3)]],
    constant NcGemvParams& p             [[buffer(4)]],
    uint2                  tg            [[threadgroup_position_in_grid]],
    uint                   sg            [[simdgroup_index_in_threadgroup]],
    uint                   lane          [[thread_index_in_simdgroup]])
{
    const uint eff_rows = (p.rows == 0u) ? 0u : min(p.rows, max(1u, d_active_rows[0]));
    nc_bf16_gemv_impl<4u, 2u, 8u>(x, w, y, p, tg, sg, lane, eff_rows);
}

// ---------------------------------------------------------------------------------------------------------
// Activation-Sparse BF16 GEMV for Dense & Shared `clamped_relu2` W2 projections (`DYNAMO_NO_NC_SPARSE_W2=1`):
// Stages 256-chunk (2048-BF16) tiles of `x` once per threadgroup for all 8 simdgroups and skips all-+0.0f
// 8-element `uint4` chunks (avoiding 16 B weight loads + 8 FMAs per zero chunk) while preserving the exact
// per-lane `c = lane, lane + 32, ...` accumulation order -> 0-bit identical to `nc_bf16_gemv_{r1,r4}`!
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR, uint SG>
static inline void nc_bf16_gemv_sparse_impl(
    device const ushort*   x,
    device const ushort*   w,
    device void*           y,
    threadgroup uint4*     tg_x,
    threadgroup uchar*     tg_nz,
    constant NcGemvParams& p,
    uint2                  tg,
    uint                   tid,
    uint                   sg,
    uint                   lane)
{
    const uint n_tg0 = tg.x * SG * NR;
    const uint r0    = tg.y * RMAX;
    if (n_tg0 >= p.n || r0 >= p.rows) return;

    const uint n0    = n_tg0 + sg * NR;
    const uint R     = min(RMAX, p.rows - r0);
    const uint nr    = (n0 < p.n) ? min(NR, p.n - n0) : 0u;
    const uint kv    = p.k >> 3;
    const uint k_rem = p.k & 7u;

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    for (uint c0 = 0u; c0 < kv; c0 += 256u) {
        const uint tile_n = min(256u, kv - c0);
        uint or_bits = 0u;
        if (tid < tile_n) {
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                    const uint4 v = x4[c0 + tid];
                    tg_x[r * 256u + tid] = v;
                    or_bits |= (v.x | v.y | v.z | v.w);
                }
            }
        }
        tg_nz[tid] = (or_bits != 0u) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nr > 0u) {
            for (uint cl = lane; cl < tile_n; cl += 32u) {
                bool neg_zero_acc = false;
                for (uint j = 0u; j < NR; ++j) {
                    for (uint r = 0u; r < RMAX; ++r) {
                        if (j < nr && r < R && as_type<uint>(acc[j][r]) == 0x80000000u) {
                            neg_zero_acc = true;
                        }
                    }
                }
                if (tg_nz[cl] != 0u || neg_zero_acc) {
                    const uint c = c0 + cl;
                    float xf[RMAX][8];
                    for (uint r = 0u; r < RMAX; ++r) {
                        if (r < R) nc_unpack8(tg_x[r * 256u + cl], xf[r]);
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        if (j < nr) {
                            device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(n0 + j) * p.k);
                            float wf[8];
                            nc_unpack8(w4[c], wf);
                            for (uint r = 0u; r < RMAX; ++r) {
                                if (r < R) {
                                    float a = acc[j][r];
                                    for (uint e = 0u; e < 8u; ++e) {
                                        a = fma(wf[e], xf[r][e], a);
                                    }
                                    acc[j][r] = a;
                                }
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr == 0u) return;

    if (k_rem != 0u && lane == (kv & 31u)) {
        const uint k0 = kv << 3;
        for (uint j = 0u; j < NR; ++j) {
            if (j < nr) {
                const ulong wb = ulong(n0 + j) * p.k + k0;
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        const ulong xb = ulong(r0 + r) * p.x_stride + k0;
                        float a = acc[j][r];
                        for (uint e = 0u; e < k_rem; ++e) {
                            a = fma(nc_bf2f(w[wb + e]), nc_bf2f(x[xb + e]), a);
                        }
                        acc[j][r] = a;
                    }
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        if (j < nr) {
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    const float s = nc_simd_sum(acc[j][r]);
                    if (lane == 0u) {
                        const ulong yi = ulong(r0 + r) * p.y_stride + (n0 + j);
                        if (p.out_f32 != 0u) {
                            reinterpret_cast<device float*>(y)[yi] = s;
                        } else {
                            reinterpret_cast<device ushort*>(y)[yi] = nc_f2bf(s);
                        }
                    }
                }
            }
        }
    }
}

kernel void nc_bf16_gemv_sparse_r1(
    device const ushort*   x    [[buffer(0)]],
    device const ushort*   w    [[buffer(1)]],
    device void*           y    [[buffer(2)]],
    constant NcGemvParams& p    [[buffer(3)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   tid  [[thread_index_in_threadgroup]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    threadgroup uint4 tg_x[1u * 256u];
    threadgroup uchar tg_nz[256u];
    nc_bf16_gemv_sparse_impl<1u, 4u, 8u>(x, w, y, tg_x, tg_nz, p, tg, tid, sg, lane);
}

kernel void nc_bf16_gemv_sparse_r4(
    device const ushort*   x    [[buffer(0)]],
    device const ushort*   w    [[buffer(1)]],
    device void*           y    [[buffer(2)]],
    constant NcGemvParams& p    [[buffer(3)]],
    uint2                  tg   [[threadgroup_position_in_grid]],
    uint                   tid  [[thread_index_in_threadgroup]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    threadgroup uint4 tg_x[4u * 256u];
    threadgroup uchar tg_nz[256u];
    nc_bf16_gemv_sparse_impl<4u, 2u, 8u>(x, w, y, tg_x, tg_nz, p, tg, tid, sg, lane);
}

// ---------------------------------------------------------------------------------------------------------
// Zero-Memory Speculative Prefix Early-Rejection `lm_head` Seed Kernel (`nc_lm_head_seed_dots`):
//   Evaluates `num_seeds <= 64` candidate vocab rows across `rows <= 4` hidden states using the EXACT
//   same 32-lane `uint4` chunk schedule, `fma(wf[e], xf[r][e], a)` order, `k_rem` handling, and
//   `nc_simd_sum` butterfly reduction as `nc_bf16_gemv_{r1,r4}` -> 100.00000% 0-bit identical logits!
//   Grid: (num_seeds, 1, 1) x 32 threads (1 simdgroup per seed token, spreading across all GPU cores)
// ---------------------------------------------------------------------------------------------------------
kernel void nc_lm_head_seed_dots(
    device const ushort*     x            [[buffer(0)]],
    device const ushort*     w            [[buffer(1)]],
    device const int*        seed_ids     [[buffer(2)]],
    device float*            seed_logits  [[buffer(3)]],
    constant NcLmSeedParams& p            [[buffer(4)]],
    uint                     tg           [[threadgroup_position_in_grid]],
    uint                     lane         [[thread_index_in_simdgroup]])
{
    if (tg >= p.num_seeds || p.rows == 0u) return;
    const uint R = min(4u, p.rows);
    const int vid = seed_ids[tg];
    if (vid < 0 || uint(vid) >= p.vocab_size) {
        if (lane == 0u) {
            for (uint r = 0u; r < R; ++r) {
                seed_logits[ulong(r) * p.num_seeds + tg] = -INFINITY;
            }
        }
        return;
    }

    const uint kv    = p.k >> 3;
    const uint k_rem = p.k & 7u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(uint(vid)) * p.k);
    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        nc_unpack8(w4[c], wf);
        for (uint r = 0u; r < 4u; ++r) {
            if (r < R) {
                device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r) * p.x_stride);
                float xf[8];
                nc_unpack8(x4[c], xf);
                float a = acc[r];
                for (uint e = 0u; e < 8u; ++e) {
                    a = fma(wf[e], xf[e], a);
                }
                acc[r] = a;
            }
        }
    }

    if (k_rem != 0u && lane == (kv & 31u)) {
        const uint k0 = kv << 3;
        const ulong wb = ulong(uint(vid)) * p.k + k0;
        for (uint r = 0u; r < 4u; ++r) {
            if (r < R) {
                const ulong xb = ulong(r) * p.x_stride + k0;
                float a = acc[r];
                for (uint e = 0u; e < k_rem; ++e) {
                    a = fma(nc_bf2f(w[wb + e]), nc_bf2f(x[xb + e]), a);
                }
                acc[r] = a;
            }
        }
    }

    for (uint r = 0u; r < 4u; ++r) {
        if (r < R) {
            const float s = nc_simd_sum(acc[r]);
            if (lane == 0u) {
                seed_logits[ulong(r) * p.num_seeds + tg] = s;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Exact FP32 argmax: NaN -> -inf, lowest id wins ties.
// Grid: (rows) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_argmax_f32(
    device const float*      logits  [[buffer(0)]],
    device int*              out_ids [[buffer(1)]],
    constant NcArgmaxParams& p       [[buffer(2)]],
    uint                     tg      [[threadgroup_position_in_grid]],
    uint                     tid     [[thread_index_in_threadgroup]],
    uint                     sg      [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]])
{
    threadgroup float s_val[8];
    threadgroup int   s_id[8];
    if (tg >= p.rows) return;

    device const float* row = logits + ulong(tg) * p.stride;
    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tid; i < p.vocab; i += 256u) {
        float v = row[i];
        if (isnan(v)) v = -INFINITY;
        if (v > best_v || (v == best_v && int(i) < best_i)) {
            best_v = v;
            best_i = int(i);
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int   oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[sg] = best_v;
        s_id[sg]  = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = s_val[0];
        int   gi = s_id[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (s_val[i] > gv || (s_val[i] == gv && s_id[i] < gi)) {
                gv = s_val[i];
                gi = s_id[i];
            }
        }
        out_ids[tg] = gi;
    }
}

// shaders/nemochonk/nc_fp8_gemv.metal — NemoChonk Wave 8 rows-exact per-row FP8 E4M3 GEMV
// (decode / verify R = 1..4), activation-sparse W2 GEMV, and early-reject `lm_head` seed dots.
// Compiled IEEE-strict (-fno-fast-math) by file name.
//
// Rows-exact (G0): lane `lane` owns 16-element chunks c = lane, lane + 32, ... of every weight row
// (16 FP8 bytes = one `uint4` load per chunk), accumulating in ascending chunk / element order with
// `fma` against `kNcE4m3Lut[byte]`, reducing via `nc_simd_sum`, and scaling once by `row_scale[row]`.
// Identical per-row arithmetic across R = 1..4, sparse W2, and seed dots -> 0-bit parity `off == mtp`!

#include "nc_common.h"

template <uint RMAX, uint NR, uint SG>
static inline void nc_fp8_gemv_impl(
    device const ushort*   x,
    device const uchar*    w,
    device const float*    row_scale,
    device void*           y,
    constant NcGemvParams& p,
    uint2                  tg,
    uint                   sg,
    uint                   lane)
{
    const uint n0 = (tg.x * SG + sg) * NR;
    const uint r0 = tg.y * RMAX;
    if (n0 >= p.n || r0 >= p.rows) return;
    const uint R     = min(RMAX, p.rows - r0);
    const uint nr    = min(NR, p.n - n0);
    const uint kv    = p.k >> 4;
    const uint k_rem = p.k & 15u;

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    const bool aligned = ((p.k & 15u) == 0u) && ((p.x_stride & 7u) == 0u);
    if (aligned) {
        for (uint c = lane; c < kv; c += 32u) {
            float xf[RMAX][16];
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                    nc_unpack8(x4[2u * c],      &xf[r][0]);
                    nc_unpack8(x4[2u * c + 1u], &xf[r][8]);
                }
            }
            for (uint j = 0u; j < NR; ++j) {
                if (j < nr) {
                    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(n0 + j) * p.k);
                    float wf[16];
                    nc_unpack_e4m3_16(w4[c], wf);
                    for (uint r = 0u; r < RMAX; ++r) {
                        if (r < R) {
                            float a = acc[j][r];
                            for (uint e = 0u; e < 16u; ++e) {
                                a = fma(wf[e], xf[r][e], a);
                            }
                            acc[j][r] = a;
                        }
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < kv; c += 32u) {
            const uint k0 = c << 4;
            float xf[RMAX][16];
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    const ulong xb = ulong(r0 + r) * p.x_stride + k0;
                    for (uint e = 0u; e < 16u; ++e) {
                        xf[r][e] = nc_bf2f(x[xb + e]);
                    }
                }
            }
            for (uint j = 0u; j < NR; ++j) {
                if (j < nr) {
                    const ulong wb = ulong(n0 + j) * p.k + k0;
                    float wf[16];
                    for (uint e = 0u; e < 16u; ++e) {
                        wf[e] = kNcE4m3Lut[w[wb + e]];
                    }
                    for (uint r = 0u; r < RMAX; ++r) {
                        if (r < R) {
                            float a = acc[j][r];
                            for (uint e = 0u; e < 16u; ++e) {
                                a = fma(wf[e], xf[r][e], a);
                            }
                            acc[j][r] = a;
                        }
                    }
                }
            }
        }
    }

    if (k_rem != 0u && lane == (kv & 31u)) {
        const uint k0 = kv << 4;
        for (uint j = 0u; j < NR; ++j) {
            if (j < nr) {
                const ulong wb = ulong(n0 + j) * p.k + k0;
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        const ulong xb = ulong(r0 + r) * p.x_stride + k0;
                        float a = acc[j][r];
                        for (uint e = 0u; e < k_rem; ++e) {
                            a = fma(kNcE4m3Lut[w[wb + e]], nc_bf2f(x[xb + e]), a);
                        }
                        acc[j][r] = a;
                    }
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        if (j < nr) {
            const float sc = row_scale[n0 + j];
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    const float s = nc_simd_sum(acc[j][r]) * sc;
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
kernel void nc_fp8_gemv_r1(
    device const ushort*   x         [[buffer(0)]],
    device const uchar*    w         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   sg        [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    nc_fp8_gemv_impl<1u, 4u, 8u>(x, w, row_scale, y, p, tg, sg, lane);
}

// Monomorphic R <= 4 (and tiled arbitrary R) variant: Grid (ceil(N / 16), ceil(rows / 4)) x 256 threads
kernel void nc_fp8_gemv_r4(
    device const ushort*   x         [[buffer(0)]],
    device const uchar*    w         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   sg        [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    nc_fp8_gemv_impl<4u, 2u, 8u>(x, w, row_scale, y, p, tg, sg, lane);
}

// ---------------------------------------------------------------------------------------------------------
// Activation-Sparse FP8 GEMV for post-`clamped_relu2` W2 projections (`DYNAMO_NO_NC_SPARSE_W2=1`):
// Stages 128 chunks of 16 BF16 elements (2048 BF16 elements = 256 `uint4`s per row) once per threadgroup
// and skips all-+0.0f 16-element chunks while preserving exact per-lane accumulation order ->
// 100% 0-bit identical to `nc_fp8_gemv_{r1,r4}`! (Caller ensures `k % 16 == 0` and `x_stride % 8 == 0`.)
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR, uint SG>
static inline void nc_fp8_gemv_sparse_impl(
    device const ushort*   x,
    device const uchar*    w,
    device const float*    row_scale,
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

    const uint n0 = n_tg0 + sg * NR;
    const uint R  = min(RMAX, p.rows - r0);
    const uint nr = (n0 < p.n) ? min(NR, p.n - n0) : 0u;
    const uint kv = p.k >> 4;

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    for (uint c0 = 0u; c0 < kv; c0 += 128u) {
        const uint tile_n = min(128u, kv - c0);
        if (tid < tile_n) {
            uint or_bits = 0u;
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                    const uint4 v0 = x4[2u * (c0 + tid)];
                    const uint4 v1 = x4[2u * (c0 + tid) + 1u];
                    tg_x[r * 256u + 2u * tid]      = v0;
                    tg_x[r * 256u + 2u * tid + 1u] = v1;
                    or_bits |= (v0.x | v0.y | v0.z | v0.w | v1.x | v1.y | v1.z | v1.w);
                }
            }
            tg_nz[tid] = (or_bits != 0u) ? 1u : 0u;
        } else if (tid < 128u) {
            tg_nz[tid] = 0u;
        }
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
                    float xf[RMAX][16];
                    for (uint r = 0u; r < RMAX; ++r) {
                        if (r < R) {
                            nc_unpack8(tg_x[r * 256u + 2u * cl],      &xf[r][0]);
                            nc_unpack8(tg_x[r * 256u + 2u * cl + 1u], &xf[r][8]);
                        }
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        if (j < nr) {
                            device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(n0 + j) * p.k);
                            float wf[16];
                            nc_unpack_e4m3_16(w4[c], wf);
                            for (uint r = 0u; r < RMAX; ++r) {
                                if (r < R) {
                                    float a = acc[j][r];
                                    for (uint e = 0u; e < 16u; ++e) {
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

    for (uint j = 0u; j < NR; ++j) {
        if (j < nr) {
            const float sc = row_scale[n0 + j];
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    const float s = nc_simd_sum(acc[j][r]) * sc;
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

kernel void nc_fp8_gemv_sparse_r1(
    device const ushort*   x         [[buffer(0)]],
    device const uchar*    w         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]],
    uint                   sg        [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    threadgroup uint4 tg_x[1u * 256u];
    threadgroup uchar tg_nz[128u];
    nc_fp8_gemv_sparse_impl<1u, 4u, 8u>(x, w, row_scale, y, tg_x, tg_nz, p, tg, tid, sg, lane);
}

kernel void nc_fp8_gemv_sparse_r4(
    device const ushort*   x         [[buffer(0)]],
    device const uchar*    w         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]],
    uint                   sg        [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    threadgroup uint4 tg_x[4u * 256u];
    threadgroup uchar tg_nz[128u];
    nc_fp8_gemv_sparse_impl<4u, 2u, 8u>(x, w, row_scale, y, tg_x, tg_nz, p, tg, tid, sg, lane);
}

// ---------------------------------------------------------------------------------------------------------
// Zero-Memory Speculative Prefix Early-Rejection FP8 `lm_head` Seed Kernel (`nc_fp8_lm_head_seed_dots`):
//   Evaluates `num_seeds <= 64` candidate vocab rows across `rows <= 4` hidden states using the EXACT
//   same 32-lane 16-element chunk schedule, `fma(wf[e], xf[e], a)` order, `k_rem` handling, `nc_simd_sum`,
//   and `* row_scale[vid]` as `nc_fp8_gemv_{r1,r4}` -> 100.00000% 0-bit identical logits!
//   Grid: (num_seeds, 1, 1) x 32 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_fp8_lm_head_seed_dots(
    device const ushort*     x           [[buffer(0)]],
    device const uchar*      w           [[buffer(1)]],
    device const float*      row_scale   [[buffer(2)]],
    device const int*        seed_ids    [[buffer(3)]],
    device float*            seed_logits [[buffer(4)]],
    constant NcLmSeedParams& p           [[buffer(5)]],
    uint                     tg          [[threadgroup_position_in_grid]],
    uint                     lane        [[thread_index_in_simdgroup]])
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

    const uint kv    = p.k >> 4;
    const uint k_rem = p.k & 15u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bool aligned = ((p.k & 15u) == 0u) && ((p.x_stride & 7u) == 0u);
    if (aligned) {
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(uint(vid)) * p.k);
        for (uint c = lane; c < kv; c += 32u) {
            float wf[16];
            nc_unpack_e4m3_16(w4[c], wf);
            for (uint r = 0u; r < 4u; ++r) {
                if (r < R) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r) * p.x_stride);
                    float xf[16];
                    nc_unpack8(x4[2u * c],      &xf[0]);
                    nc_unpack8(x4[2u * c + 1u], &xf[8]);
                    float a = acc[r];
                    for (uint e = 0u; e < 16u; ++e) {
                        a = fma(wf[e], xf[e], a);
                    }
                    acc[r] = a;
                }
            }
        }
    } else {
        for (uint c = lane; c < kv; c += 32u) {
            const uint k0 = c << 4;
            const ulong wb = ulong(uint(vid)) * p.k + k0;
            float wf[16];
            for (uint e = 0u; e < 16u; ++e) {
                wf[e] = kNcE4m3Lut[w[wb + e]];
            }
            for (uint r = 0u; r < 4u; ++r) {
                if (r < R) {
                    const ulong xb = ulong(r) * p.x_stride + k0;
                    float a = acc[r];
                    for (uint e = 0u; e < 16u; ++e) {
                        a = fma(wf[e], nc_bf2f(x[xb + e]), a);
                    }
                    acc[r] = a;
                }
            }
        }
    }

    if (k_rem != 0u && lane == (kv & 31u)) {
        const uint k0 = kv << 4;
        const ulong wb = ulong(uint(vid)) * p.k + k0;
        for (uint r = 0u; r < 4u; ++r) {
            if (r < R) {
                const ulong xb = ulong(r) * p.x_stride + k0;
                float a = acc[r];
                for (uint e = 0u; e < k_rem; ++e) {
                    a = fma(kNcE4m3Lut[w[wb + e]], nc_bf2f(x[xb + e]), a);
                }
                acc[r] = a;
            }
        }
    }

    const float sc = row_scale[uint(vid)];
    for (uint r = 0u; r < 4u; ++r) {
        if (r < R) {
            const float s = nc_simd_sum(acc[r]) * sc;
            if (lane == 0u) {
                seed_logits[ulong(r) * p.num_seeds + tg] = s;
            }
        }
    }
}

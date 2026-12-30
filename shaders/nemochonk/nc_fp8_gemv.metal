// shaders/nemochonk/nc_fp8_gemv.metal — NemoChonk Wave 8/9 rows-exact per-row FP8 E4M3 GEMV
// (decode / verify R = 1..4), activation-sparse W2 GEMV, early-reject `lm_head` seed dots,
// and Wave 9 zero-sync device-side `d_active_rows` early-rejection + predicated LM head / argmax.
// Compiled IEEE-strict (-fno-fast-math) by file name.
//
// Rows-exact (G0): lane `lane` owns 16-element chunks c = lane, lane + 32, ... of every weight row
// (16 FP8 bytes = one `uint4` load per chunk), accumulating in ascending chunk / element order with
// `fma` against LUT-free branchless IEEE bit-manip E4M3 decode (`nc_e4m3_to_f32_fast`, 0-bit identical
// to `kNcE4m3Lut` across all 256 byte values 0x00..0xFF), reducing via `nc_simd_sum`, and scaling once
// by `row_scale[row]`. Identical per-row arithmetic across R = 1..4, sparse W2, and seed dots ->
// 100% 0-bit parity `off == mtp`!

#include "nc_common.h"

// ---------------------------------------------------------------------------------------------------------
// Streamed 4-element LUT-free GEMV template (used by `nc_fp8_gemv_r1` and Wave 8 rollback `nc_fp8_gemv_r4_w8`).
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR, uint SG>
static inline void nc_fp8_gemv_impl(
    device const ushort*   x,
    device const uchar*    w,
    device const float*    row_scale,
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
    const uint R     = min(RMAX, eff_rows - r0);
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
            uint4 xv0[RMAX];
            uint4 xv1[RMAX];
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                    xv0[r] = x4[2u * c];
                    xv1[r] = x4[2u * c + 1u];
                }
            }
            for (uint j = 0u; j < NR; ++j) {
                if (j < nr) {
                    const uint4 wv = reinterpret_cast<device const uint4*>(w + ulong(n0 + j) * p.k)[c];
                    for (uint s = 0u; s < 4u; ++s) {
                        float wf[4];
                        nc_unpack_e4m3_4(wv[s], wf);
                        for (uint r = 0u; r < RMAX; ++r) {
                            if (r < R) {
                                const uint4 xw = (s < 2u) ? xv0[r] : xv1[r];
                                const uint2 xh = ((s & 1u) == 0u) ? xw.xy : xw.zw;
                                float xf[4];
                                nc_unpack4_bf16(xh, xf);
                                float a = acc[j][r];
                                for (uint e = 0u; e < 4u; ++e) {
                                    a = fma(wf[e], xf[e], a);
                                }
                                acc[j][r] = a;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < kv; c += 32u) {
            const uint k0 = c << 4;
            for (uint j = 0u; j < NR; ++j) {
                if (j < nr) {
                    const ulong wb = ulong(n0 + j) * p.k + k0;
                    for (uint s = 0u; s < 4u; ++s) {
                        const ulong base = wb + (s << 2);
                        const uint  w32  = uint(w[base]) | (uint(w[base + 1u]) << 8) |
                                          (uint(w[base + 2u]) << 16) | (uint(w[base + 3u]) << 24);
                        float wf[4];
                        nc_unpack_e4m3_4(w32, wf);
                        for (uint r = 0u; r < RMAX; ++r) {
                            if (r < R) {
                                const ulong xb = ulong(r0 + r) * p.x_stride + k0 + (s << 2);
                                float a = acc[j][r];
                                for (uint e = 0u; e < 4u; ++e) {
                                    a = fma(wf[e], nc_bf2f(x[xb + e]), a);
                                }
                                acc[j][r] = a;
                            }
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
                            a = fma(nc_e4m3_to_f32_fast(w[wb + e]), nc_bf2f(x[xb + e]), a);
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

// Monomorphic R = 1 roofline variant: Grid (ceil(N / 32), 1) x 256 threads (8 SG x 4 outputs, LUT-free)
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
    nc_fp8_gemv_impl<1u, 4u, 8u>(x, w, row_scale, y, p, tg, sg, lane, p.rows);
}

// Wave 8 rollback R <= 4 variant (`DYNAMO_NO_NC_W9_FP8_R4=1`): Grid (ceil(N / 16), ceil(rows / 4)) x 256 threads
kernel void nc_fp8_gemv_r4_w8(
    device const ushort*   x         [[buffer(0)]],
    device const uchar*    w         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   sg        [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    nc_fp8_gemv_impl<4u, 2u, 8u>(x, w, row_scale, y, p, tg, sg, lane, p.rows);
}

// ---------------------------------------------------------------------------------------------------------
// Wave 9 High-Occupancy Zero-Spill R <= 4 FP8 GEMV (`nc_fp8_gemv_r4`):
//   * 16 KiB `threadgroup uint4 tg_x[4 * 256]` (2048 BF16 elements x 4 rows) shared across all 8 simdgroups.
//   * NR = 4 (32 output rows/TG, matching `nc_fp8_gemv_r1`), 2 TGs/core, zero stack spills:
//       live float arrays = acc[4][4](16) + xf[4][4](16) + wf[4](4) = 36 floats!
//   * Streamed 4-element LUT-free IEEE bit-manipulation E4M3 decode in exact ascending `k` order ->
//     100.00000% 0-bit identical to `nc_fp8_gemv_r1`!
//   * Grid: (ceil(N / 32), ceil(rows / 4)) x 256 threads
// ---------------------------------------------------------------------------------------------------------
static inline void nc_fp8_gemv_r4_w9_impl(
    device const ushort*   x,
    device const uchar*    w,
    device const float*    row_scale,
    device void*           y,
    threadgroup uint4*     tg_x,
    constant NcGemvParams& p,
    uint2                  tg,
    uint                   tid,
    uint                   sg,
    uint                   lane,
    uint                   eff_rows)
{
    constexpr uint RMAX = 4u;
    constexpr uint NR   = 4u;
    constexpr uint SG   = 8u;

    const uint n_tg0 = tg.x * SG * NR;
    const uint r0    = tg.y * RMAX;
    if (n_tg0 >= p.n || r0 >= eff_rows) return;

    const uint n0    = n_tg0 + sg * NR;
    const uint R     = min(RMAX, eff_rows - r0);
    const uint nr    = (n0 < p.n) ? min(NR, p.n - n0) : 0u;
    const uint kv    = p.k >> 4;
    const uint k_rem = p.k & 15u;

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    const bool aligned = ((p.k & 15u) == 0u) && ((p.x_stride & 7u) == 0u);
    threadgroup const uint2* tg_x2 = reinterpret_cast<threadgroup const uint2*>(tg_x);
    threadgroup ushort*      tg_xs = reinterpret_cast<threadgroup ushort*>(tg_x);

    for (uint c0 = 0u; c0 < kv; c0 += 128u) {
        const uint tile_n = min(128u, kv - c0);
        if (aligned) {
            const uint u4_cnt = tile_n << 1;  // <= 256 uint4s per row
            if (tid < u4_cnt) {
                const uint gx = (c0 << 1) + tid;
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r0 + r) * p.x_stride);
                        tg_x[r * 256u + tid] = x4[gx];
                    }
                }
            }
        } else {
            const uint elem_cnt = tile_n << 4;
            const uint k_base   = c0 << 4;
            for (uint idx = tid; idx < elem_cnt; idx += 256u) {
                for (uint r = 0u; r < RMAX; ++r) {
                    if (r < R) {
                        tg_xs[r * 2048u + idx] = x[ulong(r0 + r) * p.x_stride + k_base + idx];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nr > 0u) {
            if (aligned) {
                for (uint cl = lane; cl < tile_n; cl += 32u) {
                    const uint c = c0 + cl;
                    for (uint s = 0u; s < 4u; ++s) {
                        float xf[RMAX][4];
                        for (uint r = 0u; r < RMAX; ++r) {
                            if (r < R) {
                                nc_unpack4_bf16(tg_x2[r * 512u + 4u * cl + s], xf[r]);
                            }
                        }
                        for (uint j = 0u; j < NR; ++j) {
                            if (j < nr) {
                                device const uint* wu = reinterpret_cast<device const uint*>(w + ulong(n0 + j) * p.k);
                                float wf[4];
                                nc_unpack_e4m3_4(wu[4u * c + s], wf);
                                for (uint r = 0u; r < RMAX; ++r) {
                                    if (r < R) {
                                        float a = acc[j][r];
                                        for (uint e = 0u; e < 4u; ++e) {
                                            a = fma(wf[e], xf[r][e], a);
                                        }
                                        acc[j][r] = a;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (uint cl = lane; cl < tile_n; cl += 32u) {
                    const uint k0 = (c0 + cl) << 4;
                    for (uint s = 0u; s < 4u; ++s) {
                        float xf[RMAX][4];
                        for (uint r = 0u; r < RMAX; ++r) {
                            if (r < R) {
                                nc_unpack4_bf16(tg_x2[r * 512u + 4u * cl + s], xf[r]);
                            }
                        }
                        for (uint j = 0u; j < NR; ++j) {
                            if (j < nr) {
                                const ulong wb  = ulong(n0 + j) * p.k + k0 + (s << 2);
                                const uint  w32 = uint(w[wb]) | (uint(w[wb + 1u]) << 8) |
                                                  (uint(w[wb + 2u]) << 16) | (uint(w[wb + 3u]) << 24);
                                float wf[4];
                                nc_unpack_e4m3_4(w32, wf);
                                for (uint r = 0u; r < RMAX; ++r) {
                                    if (r < R) {
                                        float a = acc[j][r];
                                        for (uint e = 0u; e < 4u; ++e) {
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr == 0u) return;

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
                            a = fma(nc_e4m3_to_f32_fast(w[wb + e]), nc_bf2f(x[xb + e]), a);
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

kernel void nc_fp8_gemv_r4(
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
    nc_fp8_gemv_r4_w9_impl(x, w, row_scale, y, tg_x, p, tg, tid, sg, lane, p.rows);
}

// Device-predicated `d_active_rows` LM head GEMV (`DYNAMO_NO_NC_W9_NO_SYNC_REJECT=1` rollback):
//   Reads `eff_rows = clamp(d_active_rows[0], 1, p.rows)` on-device, eliminating the mid-verify CPU sync!
kernel void nc_fp8_gemv_lm_head_r4(
    device const ushort*   x             [[buffer(0)]],
    device const uchar*    w             [[buffer(1)]],
    device const float*    row_scale     [[buffer(2)]],
    device void*           y             [[buffer(3)]],
    device const uint*     d_active_rows [[buffer(4)]],
    constant NcGemvParams& p             [[buffer(5)]],
    uint2                  tg            [[threadgroup_position_in_grid]],
    uint                   tid           [[thread_index_in_threadgroup]],
    uint                   sg            [[simdgroup_index_in_threadgroup]],
    uint                   lane          [[thread_index_in_simdgroup]])
{
    threadgroup uint4 tg_x[4u * 256u];
    const uint eff_rows = (p.rows == 0u) ? 0u : min(p.rows, max(1u, d_active_rows[0]));
    nc_fp8_gemv_r4_w9_impl(x, w, row_scale, y, tg_x, p, tg, tid, sg, lane, eff_rows);
}

kernel void nc_fp8_gemv_lm_head_r4_w8(
    device const ushort*   x             [[buffer(0)]],
    device const uchar*    w             [[buffer(1)]],
    device const float*    row_scale     [[buffer(2)]],
    device void*           y             [[buffer(3)]],
    device const uint*     d_active_rows [[buffer(4)]],
    constant NcGemvParams& p             [[buffer(5)]],
    uint2                  tg            [[threadgroup_position_in_grid]],
    uint                   sg            [[simdgroup_index_in_threadgroup]],
    uint                   lane          [[thread_index_in_simdgroup]])
{
    const uint eff_rows = (p.rows == 0u) ? 0u : min(p.rows, max(1u, d_active_rows[0]));
    nc_fp8_gemv_impl<4u, 2u, 8u>(x, w, row_scale, y, p, tg, sg, lane, eff_rows);
}

// ---------------------------------------------------------------------------------------------------------
// Activation-Sparse FP8 GEMV for post-`clamped_relu2` W2 projections (`DYNAMO_NO_NC_SPARSE_W2=1`):
// Stages 128 chunks of 16 BF16 elements (2048 BF16 elements = 256 `uint4`s per row) once per threadgroup
// and skips all-+0.0f 16-element chunks while streaming 4-element LUT-free E4M3 decode ->
// zero register spills and 100% 0-bit identical to `nc_fp8_gemv_{r1,r4}`!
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
    threadgroup const uint2* tg_x2 = reinterpret_cast<threadgroup const uint2*>(tg_x);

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
                    for (uint s = 0u; s < 4u; ++s) {
                        float xf[RMAX][4];
                        for (uint r = 0u; r < RMAX; ++r) {
                            if (r < R) {
                                nc_unpack4_bf16(tg_x2[r * 512u + 4u * cl + s], xf[r]);
                            }
                        }
                        for (uint j = 0u; j < NR; ++j) {
                            if (j < nr) {
                                device const uint* wu = reinterpret_cast<device const uint*>(w + ulong(n0 + j) * p.k);
                                float wf[4];
                                nc_unpack_e4m3_4(wu[4u * c + s], wf);
                                for (uint r = 0u; r < RMAX; ++r) {
                                    if (r < R) {
                                        float a = acc[j][r];
                                        for (uint e = 0u; e < 4u; ++e) {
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
    nc_fp8_gemv_sparse_impl<4u, 4u, 8u>(x, w, row_scale, y, tg_x, tg_nz, p, tg, tid, sg, lane);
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
            const uint4 wv = w4[c];
            for (uint s = 0u; s < 4u; ++s) {
                float wf[4];
                nc_unpack_e4m3_4(wv[s], wf);
                for (uint r = 0u; r < 4u; ++r) {
                    if (r < R) {
                        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r) * p.x_stride);
                        const uint4 xw = x4[2u * c + (s >> 1)];
                        const uint2 xh = ((s & 1u) == 0u) ? xw.xy : xw.zw;
                        float xf[4];
                        nc_unpack4_bf16(xh, xf);
                        float a = acc[r];
                        for (uint e = 0u; e < 4u; ++e) {
                            a = fma(wf[e], xf[e], a);
                        }
                        acc[r] = a;
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < kv; c += 32u) {
            const uint k0 = c << 4;
            const ulong wb = ulong(uint(vid)) * p.k + k0;
            for (uint s = 0u; s < 4u; ++s) {
                const ulong wbs = wb + (s << 2);
                const uint  w32 = uint(w[wbs]) | (uint(w[wbs + 1u]) << 8) |
                                  (uint(w[wbs + 2u]) << 16) | (uint(w[wbs + 3u]) << 24);
                float wf[4];
                nc_unpack_e4m3_4(w32, wf);
                for (uint r = 0u; r < 4u; ++r) {
                    if (r < R) {
                        const ulong xb = ulong(r) * p.x_stride + k0 + (s << 2);
                        float a = acc[r];
                        for (uint e = 0u; e < 4u; ++e) {
                            a = fma(wf[e], nc_bf2f(x[xb + e]), a);
                        }
                        acc[r] = a;
                    }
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
                    a = fma(nc_e4m3_to_f32_fast(w[wb + e]), nc_bf2f(x[xb + e]), a);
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

// ---------------------------------------------------------------------------------------------------------
// Wave 9 Device-Side Early-Rejection Evaluator (`nc_fp8_early_reject_eval`):
//   Bit-exact GPU counterpart of `nc_eval_early_reject_rows`: inspects `seed_logits[K, S]` and writes
//   `d_active_rows[0]` in `[1, total_rows]` on-device with zero CPU sync!
//   Grid: (1, 1, 1) x 32 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_fp8_early_reject_eval(
    device const float*            seed_logits   [[buffer(0)]],
    device const int*              seed_ids      [[buffer(1)]],
    device uint*                   d_active_rows [[buffer(2)]],
    constant NcEarlyRejectParams&  p             [[buffer(3)]],
    uint                           lane          [[thread_index_in_simdgroup]])
{
    const uint K = p.num_drafts;
    const uint S = p.num_seeds;
    if (K == 0u || S == 0u || p.total_rows <= 1u) {
        if (lane == 0u) d_active_rows[0] = p.total_rows;
        return;
    }
    const uint max_m = min(min(K, 4u), p.total_rows - 1u);
    for (uint m = 0u; m < max_m; ++m) {
        const int d_m = p.draft_ids[m];
        int my_idx = 0x7FFFFFFF;
        for (uint s = lane; s < S; s += 32u) {
            if (seed_ids[s] == d_m) {
                my_idx = min(my_idx, int(s));
            }
        }
        int d_idx = my_idx;
        for (uint off = 16u; off > 0u; off >>= 1) {
            d_idx = min(d_idx, simd_shuffle_xor(d_idx, off));
        }
        if (d_idx == 0x7FFFFFFF) {
            if (lane == 0u) d_active_rows[0] = p.total_rows;
            return;
        }
        device const float* row_lg = seed_logits + ulong(m) * S;
        const float raw_d = row_lg[uint(d_idx)];
        const float vd    = isnan(raw_d) ? -INFINITY : raw_d;
        uint beat = 0u;
        for (uint s = lane; s < S; s += 32u) {
            const int cid = seed_ids[s];
            if (cid != d_m) {
                const float raw_c = row_lg[s];
                const float vc    = isnan(raw_c) ? -INFINITY : raw_c;
                if ((vc > vd) || (vc == vd && cid < d_m)) {
                    beat = 1u;
                }
            }
        }
        if (nc_simd_or_u32(beat) != 0u) {
            if (lane == 0u) d_active_rows[0] = m + 1u;
            return;
        }
    }
    if (lane == 0u) d_active_rows[0] = p.total_rows;
}

// ---------------------------------------------------------------------------------------------------------
// Wave 9 Device-Predicated Exact FP32 Argmax (`nc_argmax_f32_active`):
//   Computes argmax for rows `0 .. min(p.rows, d_active_rows[0]) - 1` without a mid-verify CPU sync.
//   Grid: (p.rows) x 256 threads
// ---------------------------------------------------------------------------------------------------------
kernel void nc_argmax_f32_active(
    device const float*      logits        [[buffer(0)]],
    device int*              out_ids       [[buffer(1)]],
    device const uint*       d_active_rows [[buffer(2)]],
    constant NcArgmaxParams& p             [[buffer(3)]],
    uint                     tg            [[threadgroup_position_in_grid]],
    uint                     tid           [[thread_index_in_threadgroup]],
    uint                     sg            [[simdgroup_index_in_threadgroup]],
    uint                     lane          [[thread_index_in_simdgroup]])
{
    threadgroup float s_val[8];
    threadgroup int   s_id[8];
    const uint eff_rows = (p.rows == 0u) ? 0u : min(p.rows, max(1u, d_active_rows[0]));
    if (tg >= eff_rows) return;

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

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
    uint                   lane)
{
    const uint n0 = (tg.x * SG + sg) * NR;
    const uint r0 = tg.y * RMAX;
    if (n0 >= p.n || r0 >= p.rows) return;
    const uint R = min(RMAX, p.rows - r0);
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
    nc_bf16_gemv_impl<1u, 4u, 8u>(x, w, y, p, tg, sg, lane);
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
    nc_bf16_gemv_impl<4u, 2u, 8u>(x, w, y, p, tg, sg, lane);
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

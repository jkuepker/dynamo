// shaders/nemochonk/nc_bf16_prefill_nax.metal — NemoChonk dense BF16 prefill GEMM on the M5 NAX
// (`mpp::tensor_ops::matmul2d<bfloat, bfloat, float>`), compiled -ffast-math by file name.
//
// Zero-staging: X [M, x_stride] and W [N, K] (row-major, transposed RHS) are `tensor_inline` views of
// device memory fed directly into NAX. Accumulates in FP32, stores BF16 (via integer RNE `nc_f2bf`)
// or FP32 (`out_f32 = 1`, e.g. router / lm_head).

#include "nc_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

static inline bfloat nc_nax_bf(float x) {
    return as_type<bfloat>(nc_f2bf(x));
}

template <typename CT>
static inline void nc_dense_epilogue(thread CT& ct, device void* y, thread const NcGemvParams& p, uint m0, uint n0) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) continue;
        const auto c = ct.get_multidimensional_index(i);
        const uint n = n0 + uint(c[0]);
        const uint m = m0 + uint(c[1]);
        if (m >= p.rows || n >= p.n) continue;
        const ulong yi = ulong(m) * p.y_stride + n;
        if (p.out_f32 != 0u) {
            reinterpret_cast<device float*>(y)[yi] = ct[i];
        } else {
            reinterpret_cast<device ushort*>(y)[yi] = nc_f2bf(ct[i]);
        }
    }
}

template <int BM, int BN, int NSG>
static inline void nc_bf16_gemm_nax_impl(
    device bfloat*         X,
    device bfloat*         W,
    device void*           Y,
    thread const NcGemvParams& p,
    uint2                  tg)
{
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= p.rows || n0 >= p.n) return;

    const int M = int(p.rows), N = int(p.n), K = int(p.k);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tX(X, dextents<int, 2>(K, M),
                                                              array<int, 2>{1, int(p.x_stride)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(W, dextents<int, 2>(K, N),
                                                              array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (int(m0) + BM <= M && int(n0) + BN <= N) {
        auto sA = tX.template slice<dynamic_extent, BM>(0, int(m0));
        auto sW = tW.template slice<dynamic_extent, BN>(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        if ((p.y_stride & 7u) == 0u) {
            if (p.out_f32 != 0u) {
                tensor<device float, dextents<int, 2>, tensor_inline> tY(
                    reinterpret_cast<device float*>(Y), dextents<int, 2>(N, M), array<int, 2>{1, int(p.y_stride)});
                auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
                ct.store(sY);
            } else {
                auto cb = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), bfloat>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) cb[i] = nc_nax_bf(ct[i]);
                }
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(
                    reinterpret_cast<device bfloat*>(Y), dextents<int, 2>(N, M), array<int, 2>{1, int(p.y_stride)});
                auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
                cb.store(sY);
            }
        } else {
            nc_dense_epilogue(ct, Y, p, m0, n0);
        }
    } else {
        auto sA = tX.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        nc_dense_epilogue(ct, Y, p, m0, n0);
    }
}

// Grid: (ceil(N / 64), ceil(M / 64)) x 128 threads (4 simdgroups)
kernel void nc_bf16_gemm_nax_64x64(
    device bfloat*         X  [[buffer(0)]],
    device bfloat*         W  [[buffer(1)]],
    device void*           Y  [[buffer(2)]],
    constant NcGemvParams& p  [[buffer(3)]],
    uint2                  tg [[threadgroup_position_in_grid]])
{
    const NcGemvParams lp = p;
    nc_bf16_gemm_nax_impl<64, 64, 4>(X, W, Y, lp, tg);
}

// Grid: (ceil(N / 64), ceil(M / 16)) x 128 threads (4 simdgroups)
kernel void nc_bf16_gemm_nax_16x64(
    device bfloat*         X  [[buffer(0)]],
    device bfloat*         W  [[buffer(1)]],
    device void*           Y  [[buffer(2)]],
    constant NcGemvParams& p  [[buffer(3)]],
    uint2                  tg [[threadgroup_position_in_grid]])
{
    const NcGemvParams lp = p;
    nc_bf16_gemm_nax_impl<16, 64, 4>(X, W, Y, lp, tg);
}

// ---------------------------------------------------------------------------------------------------------
// W10 128 x 64 M-tile weight reuse (`DYNAMO_NO_NC_W10_BF16_REUSE=1` rollback to `nc_bf16_gemm_nax_64x64`):
// each 64 x 64 weight tile is staged once (double-buffered, 16 KiB) and reused by 4 simdgroups x 32 rows.
// X stays zero-staging. Requires M >= 128 and K % 64 == 0.
// ---------------------------------------------------------------------------------------------------------
static inline void nc_bf16_stage_w64(
    threadgroup bfloat* wt, device const bfloat* W, uint K, uint n0, uint N, uint k0, uint tid)
{
    for (uint idx = tid; idx < 64u * 8u; idx += 128u) {
        const uint nr = idx >> 3;
        const uint q  = idx & 7u;
        uint4 val = uint4(0u);
        if (n0 + nr < N) {
            val = *reinterpret_cast<device const uint4*>(W + ulong(n0 + nr) * K + k0 + q * 8u);
        }
        *reinterpret_cast<threadgroup uint4*>(wt + nr * 64u + q * 8u) = val;
    }
}

static inline void nc_bf16_gemm_nax_reuse_impl(
    device bfloat*             X,
    device bfloat*             W,
    device void*               Y,
    thread const NcGemvParams& p,
    uint2                      tg,
    threadgroup bfloat*        wt,  // [2][64 * 64]
    uint                       tid,
    uint                       sg)
{
    const uint n0 = tg.x * 64u;
    const uint mb = tg.y * 128u;
    if (n0 >= p.n || mb >= p.rows) return;

    const uint m0    = mb + sg * 32u;
    const int  mrows = (m0 < p.rows) ? int(min(32u, p.rows - m0)) : 0;
    const bool live  = mrows > 0;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, extents<int, 64, 64>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    device bfloat* xb = X + ulong(live ? m0 : 0u) * p.x_stride;

    nc_bf16_stage_w64(wt, W, p.k, n0, p.n, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0u;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u, s ^= 1u) {
        if (live) {
            tw tW(wt + s * 4096u, extents<int, 64, 64>(), array<int, 2>{1, 64});
            ta tA(xb + k0, dextents<int, 2>(64, mrows), array<int, 2>{1, int(p.x_stride)});
            op.run(tA, tW, acc);
        }
        if (k0 + 64u < p.k) {
            nc_bf16_stage_w64(wt + (s ^ 1u) * 4096u, W, p.k, n0, p.n, k0 + 64u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (live) {
        nc_dense_epilogue(acc, Y, p, m0, n0);
    }
}

// Grid: (ceil(N / 64), ceil(M / 128)) x 128 threads (4 simdgroups x 32 x 64)
kernel void nc_bf16_gemm_nax_reuse_128x64(
    device bfloat*         X   [[buffer(0)]],
    device bfloat*         W   [[buffer(1)]],
    device void*           Y   [[buffer(2)]],
    constant NcGemvParams& p   [[buffer(3)]],
    uint2                  tg  [[threadgroup_position_in_grid]],
    uint                   tid [[thread_index_in_threadgroup]],
    uint                   sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat wt[2 * 64 * 64];
    const NcGemvParams lp = p;
    nc_bf16_gemm_nax_reuse_impl(X, W, Y, lp, tg, wt, tid, sg);
}

// ---------------------------------------------------------------------------------------------------------
// W7 fused GDP input projections: one dispatch covers the N-tiles of all six weights. Each tile runs the same
// impl as `nc_bf16_gemm_nax_*`; q, k, v are written straight into the packed [rows, q + k + v] conv input.
// Grid: (sum_i ceil(n_i / 64), ceil(rows / BM)) x 128 threads
// ---------------------------------------------------------------------------------------------------------
struct NcGdpProjTile {
    device bfloat* W;
    device ushort* Y;
    NcGemvParams   p;
    uint           nt;
};

// Maps grid x (the concatenated N tiles of the six weights) to one weight's tile. False past the last tile.
static inline bool nc_gdp_proj_select(
    device bfloat* Wq, device bfloat* Wk, device bfloat* Wv, device bfloat* Wg, device bfloat* Wd, device bfloat* Wb,
    device ushort* qkv, device ushort* gate, device ushort* decay, device ushort* beta,
    constant NcGdpProjParams& p, uint tile, thread NcGdpProjTile& out)
{
    const uint qkv_stride = p.n_q + p.n_k + p.n_v;
    const uint n[6] = {p.n_q, p.n_k, p.n_v, p.n_gate, p.n_decay, p.n_beta};
    uint nt = tile;
    uint which = 0u;
    while (which < 6u && nt >= (n[which] + 63u) / 64u) {
        nt -= (n[which] + 63u) / 64u;
        ++which;
    }
    if (which >= 6u) return false;

    out.W = Wq;
    out.Y = qkv;
    uint ys = qkv_stride;
    switch (which) {
        case 0u: break;
        case 1u: out.W = Wk; out.Y = qkv + p.n_q; break;
        case 2u: out.W = Wv; out.Y = qkv + p.n_q + p.n_k; break;
        case 3u: out.W = Wg; out.Y = gate;  ys = p.n_gate;  break;
        case 4u: out.W = Wd; out.Y = decay; ys = p.n_decay; break;
        default: out.W = Wb; out.Y = beta;  ys = p.n_beta;  break;
    }
    out.p  = NcGemvParams{n[which], p.k, p.rows, p.k, ys, 0u, 0u, 0u};
    out.nt = nt;
    return true;
}

template <int BM>
static inline void nc_gdp_proj_fused_impl(
    device bfloat* X, device bfloat* Wq, device bfloat* Wk, device bfloat* Wv,
    device bfloat* Wg, device bfloat* Wd, device bfloat* Wb,
    device ushort* qkv, device ushort* gate, device ushort* decay, device ushort* beta,
    constant NcGdpProjParams& p, uint2 tg)
{
    NcGdpProjTile t;
    if (!nc_gdp_proj_select(Wq, Wk, Wv, Wg, Wd, Wb, qkv, gate, decay, beta, p, tg.x, t)) return;
    nc_bf16_gemm_nax_impl<BM, 64, 4>(X, t.W, reinterpret_cast<device void*>(t.Y), t.p, uint2(t.nt, tg.y));
}

#define NC_GDP_PROJ_FUSED_ARGS    \
    device bfloat* X [[buffer(0)]], device bfloat* Wq [[buffer(1)]], device bfloat* Wk [[buffer(2)]], \
    device bfloat* Wv [[buffer(3)]], device bfloat* Wg [[buffer(4)]], device bfloat* Wd [[buffer(5)]], \
    device bfloat* Wb [[buffer(6)]], device ushort* qkv [[buffer(7)]], device ushort* gate [[buffer(8)]], \
    device ushort* decay [[buffer(9)]], device ushort* beta [[buffer(10)]], \
    constant NcGdpProjParams& p [[buffer(11)]], uint2 tg [[threadgroup_position_in_grid]]

kernel void nc_gdp_proj_fused_nax_64x64(NC_GDP_PROJ_FUSED_ARGS)
{
    nc_gdp_proj_fused_impl<64>(X, Wq, Wk, Wv, Wg, Wd, Wb, qkv, gate, decay, beta, p, tg);
}

kernel void nc_gdp_proj_fused_nax_16x64(NC_GDP_PROJ_FUSED_ARGS)
{
    nc_gdp_proj_fused_impl<16>(X, Wq, Wk, Wv, Wg, Wd, Wb, qkv, gate, decay, beta, p, tg);
}

// Grid: (sum_i ceil(n_i / 64), ceil(rows / 128)) x 128 threads
kernel void nc_gdp_proj_fused_nax_reuse_128x64(
    NC_GDP_PROJ_FUSED_ARGS,
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    threadgroup bfloat wt[2 * 64 * 64];
    NcGdpProjTile t;
    if (!nc_gdp_proj_select(Wq, Wk, Wv, Wg, Wd, Wb, qkv, gate, decay, beta, p, tg.x, t)) return;
    nc_bf16_gemm_nax_reuse_impl(X, t.W, reinterpret_cast<device void*>(t.Y), t.p, uint2(t.nt, tg.y), wt, tid, sg);
}

#undef NC_GDP_PROJ_FUSED_ARGS

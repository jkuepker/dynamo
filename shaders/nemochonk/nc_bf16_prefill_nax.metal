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
// W7 fused GDP input projections: one dispatch covers the N-tiles of all six weights. Each tile runs the same
// impl as `nc_bf16_gemm_nax_*`; q, k, v are written straight into the packed [rows, q + k + v] conv input.
// Grid: (sum_i ceil(n_i / 64), ceil(rows / BM)) x 128 threads
// ---------------------------------------------------------------------------------------------------------
template <int BM>
static inline void nc_gdp_proj_fused_impl(
    device bfloat* X, device bfloat* Wq, device bfloat* Wk, device bfloat* Wv,
    device bfloat* Wg, device bfloat* Wd, device bfloat* Wb,
    device ushort* qkv, device ushort* gate, device ushort* decay, device ushort* beta,
    constant NcGdpProjParams& p, uint2 tg)
{
    const uint qkv_stride = p.n_q + p.n_k + p.n_v;
    const uint n[6] = {p.n_q, p.n_k, p.n_v, p.n_gate, p.n_decay, p.n_beta};
    uint nt = tg.x;
    uint which = 0u;
    while (which < 6u && nt >= (n[which] + 63u) / 64u) {
        nt -= (n[which] + 63u) / 64u;
        ++which;
    }
    if (which >= 6u) return;

    device bfloat* W = Wq;
    device ushort* Y = qkv;
    uint ys = qkv_stride;
    switch (which) {
        case 0u: break;
        case 1u: W = Wk; Y = qkv + p.n_q; break;
        case 2u: W = Wv; Y = qkv + p.n_q + p.n_k; break;
        case 3u: W = Wg; Y = gate;  ys = p.n_gate;  break;
        case 4u: W = Wd; Y = decay; ys = p.n_decay; break;
        default: W = Wb; Y = beta;  ys = p.n_beta;  break;
    }
    const NcGemvParams lp = {n[which], p.k, p.rows, p.k, ys, 0u, 0u, 0u};
    nc_bf16_gemm_nax_impl<BM, 64, 4>(X, W, reinterpret_cast<device void*>(Y), lp, uint2(nt, tg.y));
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

#undef NC_GDP_PROJ_FUSED_ARGS

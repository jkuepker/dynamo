// shaders/qwen4/qw4_bf16_dense_prefill_nax.metal — Qwen4 M3.1 dense BF16 prefill GEMM on the M5 NAX
// (`mpp::tensor_ops::matmul2d<bfloat, bfloat, float>`), compiled -ffast-math by file name.
//
// Contract §0.5 / roadmap §9.4: every dense BF16 projection (GDN in/out proj, attention q/k/v/o, QSA
// index_qk_proj, HC, shared expert, router, PLE, lm_head) for prefill (T > 8):
//     Y[m, n] = rA( sum_k float(X[m, k]) * float(W[n, k]) )      W row-major [N, K], FP32 accumulate
// BF16 x BF16 needs no range guard (BF16 has the FP32 exponent range).
//
// Zero-staging: A (= X rows) and B (= W rows, transposed operand) are `tensor_inline` views of device memory
// fed straight to the NAX (no threadgroup copies). Interior tiles use static slices (unpredicated); edge
// tiles (ragged M, N not a multiple of the tile) use dynamic slices with per-element masked stores. K is
// any multiple of 8 (16-byte rows); the op walks K internally.
//
// Epilogues (all from the FP32 `cooperative_tensor`, one integer RNE rounding `qw4_f2bf`):
//   mode 0: Y = rA(acc) (or the raw FP32 acc when out_f32)
//   mode 1: Y = rA(float(Y) + rA(acc))                          residual accumulate
//   mode 2: Y = rA(acc); X_s <- rA(X_s + rA(Y * inj_s)), s < hc   fused HcWrite (== qw4_bf16_gemv hc_fuse)
//
// Grid: (tiles_n, tiles_m) threadgroups of NSG * 32 threads, remapped by `qw4_nax_swizzle` (groups of
// 2^swz_log M-tiles sweep N together so the X rows and W panels stay resident in L2/SLC).
// Buffers: 0 X BF16 [M, x_stride] | 1 W BF16 [N, K] | 2 Y (BF16 | F32) [M, y_stride]
//          3 HC streams BF16 [M, hc_row_stride] (mode 2) | 4 inj BF16 [M, inj_stride] (mode 2) | 5 params

#include "qw4_nax_common.h"

using namespace mpp::tensor_ops;

template <typename CT>
static inline void qw4_dense_epilogue_elems(thread CT& ct, device void* y, device ushort* hc_x,
                                            device const ushort* hc_inj, constant Qw4NaxGemmParams& p,
                                            uint m0, uint n0) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) {
            continue;
        }
        const auto c = ct.get_multidimensional_index(i);
        const uint n = n0 + uint(c[0]);
        const uint m = m0 + uint(c[1]);
        if (m >= p.m || n >= p.n) {
            continue;
        }
        const float acc = ct[i];
        const ulong yi = ulong(m) * p.y_stride + n;
        if (p.out_f32 != 0u) {
            reinterpret_cast<device float*>(y)[yi] = acc;
            continue;
        }
        device ushort* yb = reinterpret_cast<device ushort*>(y);
        if (p.mode == 1u) {
            yb[yi] = qw4_f2bf(qw4_bf2f(yb[yi]) + qw4_rA(acc));
        } else {
            const ushort ob = qw4_f2bf(acc);
            yb[yi] = ob;
            if (p.mode == 2u) {
                const float yv = qw4_bf2f(ob);
                for (uint s = 0u; s < p.hc_count; ++s) {
                    const ulong xi = ulong(m) * p.hc_row_stride + ulong(s) * p.n + n;
                    hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, qw4_bf2f(hc_inj[ulong(m) * p.inj_stride + s]));
                }
            }
        }
    }
}

template <int BM, int BN, int NSG>
static inline void qw4_dense_tile(device bfloat* X, device bfloat* W, device void* Y, device ushort* hc_x,
                                  device const ushort* hc_inj, constant Qw4NaxGemmParams& p, uint m0, uint n0) {
    const int M = int(p.m), N = int(p.n), K = int(p.k);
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
        // Hot path: plain BF16 store through a cooperative BF16 tensor (needs 16-byte aligned Y rows).
        if (p.mode == 0u && (p.y_stride & 7u) == 0u) {
            if (p.out_f32 != 0u) {
                tensor<device float, dextents<int, 2>, tensor_inline> tY(
                    reinterpret_cast<device float*>(Y), dextents<int, 2>(N, M), array<int, 2>{1, int(p.y_stride)});
                auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
                ct.store(sY);
            } else {
                auto cb = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), bfloat>();
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        cb[i] = qw4_nax_bf(ct[i]);
                    }
                }
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(
                    reinterpret_cast<device bfloat*>(Y), dextents<int, 2>(N, M), array<int, 2>{1, int(p.y_stride)});
                auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
                cb.store(sY);
            }
        } else {
            qw4_dense_epilogue_elems(ct, Y, hc_x, hc_inj, p, m0, n0);
        }
    } else {
        auto sA = tX.slice(0, int(m0));
        auto sW = tW.slice(0, int(n0));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        qw4_dense_epilogue_elems(ct, Y, hc_x, hc_inj, p, m0, n0);
    }
}

template <int BM, int BN, int NSG>
static inline void qw4_dense_kernel(device bfloat* x, device bfloat* w, device void* y, device ushort* hc_x,
                                    device const ushort* hc_inj, constant Qw4NaxGemmParams& p, uint2 tg) {
    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = (p.n + uint(BN) - 1u) / uint(BN);
    const uint2 t = qw4_nax_swizzle(tg, tiles_m, tiles_n, p.swz_log);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;
    }
    qw4_dense_tile<BM, BN, NSG>(x, w, y, hc_x, hc_inj, p, t.y * uint(BM), t.x * uint(BN));
}

kernel void qw4_bf16_dense_prefill_nax_64x64(
    device bfloat*             x      [[buffer(0)]],
    device bfloat*             w      [[buffer(1)]],
    device void*               y      [[buffer(2)]],
    device ushort*             hc_x   [[buffer(3)]],
    device const ushort*       hc_inj [[buffer(4)]],
    constant Qw4NaxGemmParams& p      [[buffer(5)]],
    uint2                      tg     [[threadgroup_position_in_grid]])
{
    qw4_dense_kernel<64, 64, 4>(x, w, y, hc_x, hc_inj, p, tg);
}

kernel void qw4_bf16_dense_prefill_nax_32x64(
    device bfloat*             x      [[buffer(0)]],
    device bfloat*             w      [[buffer(1)]],
    device void*               y      [[buffer(2)]],
    device ushort*             hc_x   [[buffer(3)]],
    device const ushort*       hc_inj [[buffer(4)]],
    constant Qw4NaxGemmParams& p      [[buffer(5)]],
    uint2                      tg     [[threadgroup_position_in_grid]])
{
    qw4_dense_kernel<32, 64, 2>(x, w, y, hc_x, hc_inj, p, tg);
}

kernel void qw4_bf16_dense_prefill_nax_128x64(
    device bfloat*             x      [[buffer(0)]],
    device bfloat*             w      [[buffer(1)]],
    device void*               y      [[buffer(2)]],
    device ushort*             hc_x   [[buffer(3)]],
    device const ushort*       hc_inj [[buffer(4)]],
    constant Qw4NaxGemmParams& p      [[buffer(5)]],
    uint2                      tg     [[threadgroup_position_in_grid]])
{
    qw4_dense_kernel<128, 64, 8>(x, w, y, hc_x, hc_inj, p, tg);
}

// P6J small-M tile (BM = 16 x BN = 64) for batched decode / tree verify M = 6..16 (one 16-row NAX tile per N-strip, no
// padding to 32). Same epilogues (mode 0 / 1 / 2, out_f32) and swizzle as the 32x64 / 64x64 / 128x64 tiles.
kernel void qw4_bf16_dense_prefill_nax_16x64(
    device bfloat*             x      [[buffer(0)]],
    device bfloat*             w      [[buffer(1)]],
    device void*               y      [[buffer(2)]],
    device ushort*             hc_x   [[buffer(3)]],
    device const ushort*       hc_inj [[buffer(4)]],
    constant Qw4NaxGemmParams& p      [[buffer(5)]],
    uint2                      tg     [[threadgroup_position_in_grid]])
{
    // NSG = 4 (128 threads): paired ABBA (fleetq #17375, M5 Max, M = 6/8/12/16 x [2048->2048, 2048->4096, 2048->6144,
    // 4096->2048]) measured NSG = 4 faster than NSG = 2 on 15/16 hot and 16/16 cold cells (geomean time 0.883x hot,
    // 0.952x cold).
    qw4_dense_kernel<16, 64, 4>(x, w, y, hc_x, hc_inj, p, tg);
}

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
//
// Also here (P6Q): qw4_hc_up_mix_nax_{64x64,16x64}{,_tap}_wht128_a8 — the HcRead up-mix with the DynamoQ A8 prefill
// quantizer (WHT-128 -> int8 q + FP32 s_x) as its epilogue (see the section at the end of this file).

#include "qw4_nax_common.h"
#include "dyn_dq.h"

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

// =========================================================================================================
// P6Q A8: qw4_hc_up_mix_nax_{64x64,16x64}{,_tap}_wht128_a8 — the P6o fused HcRead up-mix stage (qw4_hc_up_mix_nax_*,
// shaders/qwen4/qw4_hc_prefill_nax.metal; same producer / consumer structure, same NAX op shapes and roundings) with the
// DynamoQ A8 prefill quantizer as its epilogue, straight from the consumer registers:
//     x_in = mix(N, rA(a . W_up^T))                            (BF16; stored only when p.out_stride != 0, + tap)
//     x~   = H_128(sigma (.) x_in)  (unnormalized WHT-128, exact sign XOR, dyn_wht128_sg)
//     s_x[m, b] = max|x~| / 127 (FP32),  q[m, k] = clamp(rint(x~ / s_x), -127, 127) (int8; 0 when s_x == 0)
// == hc_read_nax (no WHT) | barrier | dyn_dq_wht128_i8s_prefill(x_in) (dyn_dq_gemm_nax_a8.metal, also -ffast-math),
// without the BF16 x_in write + re-read of the A8 prefill path. Rollback: DYNAMO_NO_P6Q_HC_A8=1 (Qwen4NaxOpts::p6q_hc_a8).
// Buffers: 0 a | 1 W_up | 2 N | 3 x_in BF16 [M, out_stride] (unused when out_stride == 0) | 4 tap BF16 [M, tap_stride]
//          5 sign_bits U32 [D / 32] | 6 q I8 [M, xt_stride] | 7 ws F32 split-K partials | 8 s_x F32 [M, D / 128] | 9 params
// Grid / threads / threadgroup memory: exactly qw4_hc_up_mix_nax_* (D / 128, ceil(M / BM)) x 256 | 192.
// =========================================================================================================
struct Qw4HcNaxA8Params {  // == Qw4HcNaxParams (qw4_hc_prefill_nax.metal; host dynamo::qwen4::Qw4HcNaxParams)
    uint m;
    uint d_model;
    uint hc_count;
    uint rank;
    uint n_stride;
    uint a_stride;
    uint out_stride;  // 0 => no BF16 x_in store
    uint tap_stride;
    uint inj_stride;
    uint sign_mode;
    uint seed_lo;
    uint seed_hi;
    uint xt_bf16;     // unused (A8)
    uint xt_stride;   // q row stride (int8 elements)
    uint swz_log;
    uint splitk;
};
static_assert(sizeof(Qw4HcNaxA8Params) == 64, "Qw4HcNaxA8Params layout");

constant constexpr uint kQw4HcA8Consumers = 4u;
constant constexpr uint kQw4HcA8SplitKMax = 16u;

template <bool FULL, int OPM, int OPN, int OPS>
static inline void qw4_hc_a8_produce_op(device bfloat* a, device bfloat* w, threadgroup ushort* ub,
                                        constant Qw4HcNaxA8Params& p, uint mr, uint col, uint ub_row0, uint ub_col0) {
    const int M = int(p.m), K = int(p.rank), WT = int(p.hc_count * p.d_model);
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(a, dextents<int, 2>(K, M),
                                                              array<int, 2>{1, int(p.a_stride)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tW(w, dextents<int, 2>(K, WT), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(OPM, OPN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<OPS>> op;
    auto sW = tW.template slice<dynamic_extent, OPN>(0, int(col));
    if (FULL) {
        auto sA = tA.template slice<dynamic_extent, OPM>(0, int(mr));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                ub[(ub_row0 + uint(c[1])) * 128u + ub_col0 + uint(c[0])] = qw4_f2bf(ct[i]);
            }
        }
    } else {
        auto sA = tA.slice(0, int(mr));
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sW), float>();
        op.run(sA, sW, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (ct.is_valid_element(i)) {
                const auto c = ct.get_multidimensional_index(i);
                if (mr + uint(c[1]) < p.m) {
                    ub[(ub_row0 + uint(c[1])) * 128u + ub_col0 + uint(c[0])] = qw4_f2bf(ct[i]);
                }
            }
        }
    }
}

template <int BM, int OPM, int OPN, int OPS>
constexpr uint qw4_hc_a8_pps() {
    return uint(BM / OPM) * uint(128 / OPN) * uint(OPS);
}

template <int BM, int SP, int OPM, int OPN, int OPS>
static inline void qw4_hc_a8_produce(device bfloat* a, device bfloat* w, threadgroup ushort* ub,
                                     constant Qw4HcNaxA8Params& p, uint st, uint m0, uint c0, uint sg) {
    constexpr uint PPS = qw4_hc_a8_pps<BM, OPM, OPN, OPS>();
    constexpr uint CB = uint(128 / OPN);
    const uint sp = sg / PPS, rem = sg - sp * PPS, oi = rem / uint(OPS), rb = oi / CB, cb = oi - rb * CB;
    const uint s = st * uint(SP) + sp;
    const uint mr = m0 + uint(OPM) * rb;
    if (s >= p.hc_count || mr >= p.m) {
        return; // uniform per op group; no barrier inside
    }
    const uint col = s * p.d_model + c0 + uint(OPN) * cb;
    const uint ub_row0 = sp * uint(BM) + uint(OPM) * rb;
    if (mr + uint(OPM) <= p.m) {
        qw4_hc_a8_produce_op<true, OPM, OPN, OPS>(a, w, ub, p, mr, col, ub_row0, uint(OPN) * cb);
    } else {
        qw4_hc_a8_produce_op<false, OPM, OPN, OPS>(a, w, ub, p, mr, col, ub_row0, uint(OPN) * cb);
    }
}

template <int BM, int SP>
static inline void qw4_hc_a8_consume(threadgroup const ushort* ub, device const ushort* nrm,
                                     constant Qw4HcNaxA8Params& p, uint st, uint m0, uint c0, uint c, uint lane,
                                     thread float (&xacc)[BM / 4][4]) {
    constexpr uint CR = uint(BM) / kQw4HcA8Consumers;
    _Pragma("clang loop unroll(full)")
    for (uint sp = 0u; sp < uint(SP); ++sp) {
        const uint s = st * uint(SP) + sp;
        if (s >= p.hc_count) {
            break;
        }
        const ulong ncol = ulong(s) * p.d_model + c0 + 4u * lane;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < CR; ++j) {
            const uint r = c + kQw4HcA8Consumers * j;
            if (m0 + r < p.m) {
                const ushort4 u4 = *reinterpret_cast<threadgroup const ushort4*>(ub + (sp * uint(BM) + r) * 128u +
                                                                                 4u * lane);
                const ushort4 n4 = *reinterpret_cast<device const ushort4*>(nrm + ulong(m0 + r) * p.n_stride + ncol);
                const ushort uu[4] = {u4.x, u4.y, u4.z, u4.w};
                const ushort nn[4] = {n4.x, n4.y, n4.z, n4.w};
                _Pragma("clang loop unroll(full)")
                for (uint i = 0u; i < 4u; ++i) {
                    const float mm = qw4_rA(qw4_sigmoid(qw4_bf2f(uu[i])));
                    xacc[j][i] += qw4_rA(mm * qw4_bf2f(nn[i]));
                }
            }
        }
    }
}

template <int BM, int SP, int OPM, int OPN, int OPS, bool TAP>
kernel void qw4_hc_up_mix_nax_a8(
    device bfloat*              a         [[buffer(0)]],
    device bfloat*              w         [[buffer(1)]],
    device const ushort*        nrm       [[buffer(2)]],
    device ushort*              out       [[buffer(3)]],
    device ushort*              tap       [[buffer(4)]],
    device const uint*          sign_bits [[buffer(5)]],
    device char*                q         [[buffer(6)]],
    device const float*         ws        [[buffer(7)]],
    device float*               s_x       [[buffer(8)]],
    constant Qw4HcNaxA8Params&  p         [[buffer(9)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        tid       [[thread_index_in_threadgroup]],
    uint                        sg        [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    constexpr uint NP   = uint(SP) * qw4_hc_a8_pps<BM, OPM, OPN, OPS>(); // producer simdgroups
    constexpr uint BUF  = uint(SP) * uint(BM) * 128u;                   // ushort per stage buffer
    constexpr uint NBUF = 2u * BUF * 2u <= 16384u ? 2u : 1u;            // double-buffer when it fits 16 KiB
    constexpr uint CR   = uint(BM) / kQw4HcA8Consumers;
    static_assert(NBUF * BUF * 2u <= 16384u, "P6Q A8 up-mix threadgroup memory must stay <= 16 KiB");
    threadgroup ushort ub[NBUF * BUF];

    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = p.d_model / 128u;
    const uint2 t = qw4_nax_swizzle(tg, tiles_m, tiles_n, p.swz_log);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return; // uniform per threadgroup, before any barrier
    }
    const uint m0 = t.y * uint(BM), c0 = t.x * 128u;
    if (p.splitk > 1u) {
        // Split-K prologue (== qw4_hc_up_mix_nax_*): a[m0 .. m0 + BM) = act1(rA(sum_z ws[z])), ascending z (FP32).
        constexpr uint NT = (NP + kQw4HcA8Consumers) * 32u;
        const uint rows = min(uint(BM), p.m - m0);
        const uint r4 = p.rank >> 2;
        device ushort* ab = reinterpret_cast<device ushort*>(a);
        const ulong zs = ulong(p.m) * ulong(p.rank);
        for (uint e = tid; e < rows * r4; e += NT) {
            const uint r = e / r4, n = (e - r * r4) * 4u;
            const ulong o = ulong(m0 + r) * p.rank + n;
            float4 part[kQw4HcA8SplitKMax];
            _Pragma("clang loop unroll(full)")
            for (uint z = 0u; z < kQw4HcA8SplitKMax; ++z) {
                part[z] = z < p.splitk ? *reinterpret_cast<device const float4*>(ws + ulong(z) * zs + o) : float4(0.0f);
            }
            float4 acc = float4(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint z = 0u; z < kQw4HcA8SplitKMax; ++z) {
                if (z < p.splitk) {
                    acc += part[z];
                }
            }
            device ushort* ar = ab + ulong(m0 + r) * p.a_stride + n;
            ar[0] = qw4_hc_act_bits(qw4_f2bf(acc.x), 1u, p.hc_count);
            ar[1] = qw4_hc_act_bits(qw4_f2bf(acc.y), 1u, p.hc_count);
            ar[2] = qw4_hc_act_bits(qw4_f2bf(acc.z), 1u, p.hc_count);
            ar[3] = qw4_hc_act_bits(qw4_f2bf(acc.w), 1u, p.hc_count);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    const uint nst = (p.hc_count + uint(SP) - 1u) / uint(SP);
    const bool prod = sg < NP;
    const uint c = sg - NP; // consumer index (valid when !prod)
    float xacc[CR][4];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CR; ++j) {
        xacc[j][0] = 0.0f;
        xacc[j][1] = 0.0f;
        xacc[j][2] = 0.0f;
        xacc[j][3] = 0.0f;
    }
    if (NBUF == 2u) {
        for (uint it = 0u; it <= nst; ++it) {
            if (prod && it < nst) {
                qw4_hc_a8_produce<BM, SP, OPM, OPN, OPS>(a, w, ub + (it & 1u) * BUF, p, it, m0, c0, sg);
            }
            if (!prod && it >= 1u) {
                qw4_hc_a8_consume<BM, SP>(ub + ((it - 1u) & 1u) * BUF, nrm, p, it - 1u, m0, c0, c, lane, xacc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint st = 0u; st < nst; ++st) {
            if (prod) {
                qw4_hc_a8_produce<BM, SP, OPM, OPN, OPS>(a, w, ub, p, st, m0, c0, sg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!prod) {
                qw4_hc_a8_consume<BM, SP>(ub, nrm, p, st, m0, c0, c, lane, xacc);
            }
            if (st + 1u < nst) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (prod) {
        return;
    }
    // Finalise: x_in (== qw4_hc_mix_body) -> signed WHT-128 -> A8 (== dyn_dq_wht128_i8s_prefill).
    const float hc_f = float(p.hc_count);
    const uint cc = c0 + 4u * lane;
    const uint nblk = p.d_model / 128u;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, cc);
    const bool st_out = p.out_stride != 0u;
    const bool vec_out = (p.out_stride & 3u) == 0u;
    const bool vec_tap = (p.tap_stride & 3u) == 0u;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < CR; ++j) {
        const uint m = m0 + c + kQw4HcA8Consumers * j;
        if (m >= p.m) {
            continue; // uniform per simdgroup
        }
        const ushort4 v4 = ushort4(qw4_f2bf(precise::divide(xacc[j][0], hc_f)), qw4_f2bf(precise::divide(xacc[j][1], hc_f)),
                                   qw4_f2bf(precise::divide(xacc[j][2], hc_f)), qw4_f2bf(precise::divide(xacc[j][3], hc_f)));
        if (st_out) {
            device ushort* orow = out + ulong(m) * p.out_stride + cc;
            if (vec_out) {
                *reinterpret_cast<device ushort4*>(orow) = v4;
            } else {
                orow[0] = v4.x; orow[1] = v4.y; orow[2] = v4.z; orow[3] = v4.w;
            }
        }
        if (TAP) {
            device ushort* trow = tap + ulong(m) * p.tap_stride + cc;
            if (vec_tap) {
                *reinterpret_cast<device ushort4*>(trow) = v4;
            } else {
                trow[0] = v4.x; trow[1] = v4.y; trow[2] = v4.z; trow[3] = v4.w;
            }
        }
        float v[4];
        v[0] = dq_sign_apply(qw4_bf2f(v4.x), sb & 1u);
        v[1] = dq_sign_apply(qw4_bf2f(v4.y), (sb >> 1) & 1u);
        v[2] = dq_sign_apply(qw4_bf2f(v4.z), (sb >> 2) & 1u);
        v[3] = dq_sign_apply(qw4_bf2f(v4.w), (sb >> 3) & 1u);
        dyn_wht128_sg<false>(v, lane);
        const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
        const float s = amax / 127.0f;
        char o[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            o[i] = s > 0.0f ? char(clamp(rint(v[i] / s), -127.0f, 127.0f)) : char(0);
        }
        *reinterpret_cast<device char4*>(q + ulong(m) * ulong(p.xt_stride) + cc) = char4(o[0], o[1], o[2], o[3]);
        if (lane == 0u) {
            s_x[ulong(m) * ulong(nblk) + c0 / 128u] = s;
        }
    }
}

#define QW4_HC_UP_MIX_NAX_A8_SIG                                                                            \
    device bfloat*, device bfloat*, device const ushort*, device ushort*, device ushort*, device const uint*, \
    device char*, device const float*, device float*, constant Qw4HcNaxA8Params&, uint2, uint, uint, uint
// Same op shapes as qw4_hc_up_mix_nax_{64x64,16x64}: 32 x 128 / 4 simdgroups (256 threads), 16 x 128 / 2 (192 threads).
#define QW4_HC_A8_UP64 32, 1, 32, 128, 4
#define QW4_HC_A8_UP16 16, 1, 16, 128, 2
template [[host_name("qw4_hc_up_mix_nax_64x64_wht128_a8")]] kernel void
    qw4_hc_up_mix_nax_a8<QW4_HC_A8_UP64, false>(QW4_HC_UP_MIX_NAX_A8_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_wht128_a8")]] kernel void
    qw4_hc_up_mix_nax_a8<QW4_HC_A8_UP16, false>(QW4_HC_UP_MIX_NAX_A8_SIG);
template [[host_name("qw4_hc_up_mix_nax_64x64_tap_wht128_a8")]] kernel void
    qw4_hc_up_mix_nax_a8<QW4_HC_A8_UP64, true>(QW4_HC_UP_MIX_NAX_A8_SIG);
template [[host_name("qw4_hc_up_mix_nax_16x64_tap_wht128_a8")]] kernel void
    qw4_hc_up_mix_nax_a8<QW4_HC_A8_UP16, true>(QW4_HC_UP_MIX_NAX_A8_SIG);
#undef QW4_HC_A8_UP16
#undef QW4_HC_A8_UP64
#undef QW4_HC_UP_MIX_NAX_A8_SIG

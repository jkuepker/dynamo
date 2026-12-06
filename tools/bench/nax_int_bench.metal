// tools/bench/nax_int_bench.metal — standalone P6a micro-benchmark kernels (NOT part of the CMake shader glob).
//
// Measures M5 Max NAX (`mpp::tensor_ops::matmul2d`) throughput for bf16 / int8 / int4 / int2 operand pairings
// and the threadgroup Sylvester Walsh-Hadamard transform (WHT-128 / WHT-256) overhead.
//
// GEMM contract (all kernels):  C[m, n] = sum_k A[m, k] * B[n, k]
//   A: row-major [M, K]  (K contiguous)      tensor<TA, dextents<int,2>(K, M)>,  strides {1, K}
//   B: row-major [N, K]  (K contiguous, i.e. "NT": transpose_right = true), sub-byte types packed along K,
//      tensor<TB, dextents<int,2>(K, N)>, strides {1, K} (in ELEMENTS, not bytes)
//   C: row-major [M, N]  (float for bf16 A, int32 for int8 A)
// Zero-staging (tensor_inline views of device memory straight into the NAX), interior tiles unpredicated.
// Compiled -std=metal4.0 -ffast-math.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct NaxParams {
    uint m;
    uint n;
    uint k;
    uint swz;  // log2 of the M-tile group size used for L2-friendly tile ordering
};

static inline uint2 nax_swizzle(uint2 tg, uint tiles_m, uint tiles_n, uint swz) {
    // dispatch grid = (tiles_n, tiles_m); remap so groups of 2^swz M-tiles sweep N together.
    const uint lin = tg.y * tiles_n + tg.x;
    const uint g = 1u << swz;
    const uint per_group = g * tiles_n;
    const uint group = lin / per_group;
    const uint first_m = group * g;
    const uint gsize = min(g, tiles_m - first_m);
    const uint in_group = lin - group * per_group;
    return uint2(in_group / gsize, first_m + (in_group % gsize));  // (n tile, m tile)
}

template <typename TA, typename TB, typename TC, int BM, int BN, int NSG>
static inline void nax_gemm(device void* ap, device void* bp, device void* cp, constant NaxParams& p, uint2 tg) {
    const int M = int(p.m), N = int(p.n), K = int(p.k);
    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = (p.n + uint(BN) - 1u) / uint(BN);
    const uint2 t = nax_swizzle(tg, tiles_m, tiles_n, p.swz);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;
    }
    const int m0 = int(t.y) * BM;
    const int n0 = int(t.x) * BN;

    // Sub-byte formats (int4b/int2b/...) are opaque empty structs: their tensor data handle is `device uchar*`
    // and strides/extents are counted in ELEMENTS (not bytes).
    using TAT = tensor<device TA, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    device TC* C = reinterpret_cast<device TC*>(cp);
    TAT tA(reinterpret_cast<typename TAT::data_handle_type>(ap), dextents<int, 2>(K, M), array<int, 2>{1, K});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(bp), dextents<int, 2>(K, N), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if (m0 + BM <= M && n0 + BN <= N) {
        auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
        auto sB = tB.template slice<dynamic_extent, BN>(0, n0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), TC>();
        op.run(sA, sB, ct);
        tensor<device TC, dextents<int, 2>, tensor_inline> tC(C, dextents<int, 2>(N, M), array<int, 2>{1, N});
        auto sC = tC.template slice<BN, BM>(n0, m0);
        ct.store(sC);
    } else {
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), TC>();
        op.run(sA, sB, ct);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
            if (!ct.is_valid_element(i)) {
                continue;
            }
            const auto c = ct.get_multidimensional_index(i);
            const int n = n0 + int(c[0]);
            const int m = m0 + int(c[1]);
            if (m < M && n < N) {
                C[ulong(m) * ulong(N) + ulong(n)] = ct[i];
            }
        }
    }
}

#define NAX_KERNEL(NAME, TA, TB, TC, BM, BN, NSG)                                                              \
    kernel void NAME(device void* a [[buffer(0)]], device void* b [[buffer(1)]], device void* c [[buffer(2)]], \
                     constant NaxParams& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {        \
        nax_gemm<TA, TB, TC, BM, BN, NSG>(a, b, c, p, tg);                                                      \
    }

// "NN" layout test kernel: B stored [K, N] row-major (N contiguous, transpose_right = false); sub-byte B is then
// packed along N. Single 64x64x4 tile; used only for the layout / legality check.
template <typename TA, typename TB, typename TC>
static inline void nax_gemm_nn(device void* ap, device void* bp, device void* cp, constant NaxParams& p, uint2 tg) {
    constexpr int BM = 64, BN = 64, NSG = 4;
    const int M = int(p.m), N = int(p.n), K = int(p.k);
    const uint tiles_m = (p.m + uint(BM) - 1u) / uint(BM);
    const uint tiles_n = (p.n + uint(BN) - 1u) / uint(BN);
    if (tg.x >= tiles_n || tg.y >= tiles_m) {
        return;
    }
    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    using TAT = tensor<device TA, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    device TC* C = reinterpret_cast<device TC*>(cp);
    TAT tA(reinterpret_cast<typename TAT::data_handle_type>(ap), dextents<int, 2>(K, M), array<int, 2>{1, K});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(bp), dextents<int, 2>(N, K), array<int, 2>{1, N});
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, false, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(n0, 0);
    auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), TC>();
    op.run(sA, sB, ct);
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) {
            continue;
        }
        const auto c = ct.get_multidimensional_index(i);
        const int n = n0 + int(c[0]);
        const int m = m0 + int(c[1]);
        if (m < M && n < N) {
            C[ulong(m) * ulong(N) + ulong(n)] = ct[i];
        }
    }
}

#define NAX_NN_KERNEL(NAME, TA, TB, TC)                                                                        \
    kernel void NAME(device void* a [[buffer(0)]], device void* b [[buffer(1)]], device void* c [[buffer(2)]], \
                     constant NaxParams& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {        \
        nax_gemm_nn<TA, TB, TC>(a, b, c, p, tg);                                                                \
    }

NAX_NN_KERNEL(nax_nn_bf_bf, bfloat, bfloat, float)
NAX_NN_KERNEL(nax_nn_bf_i8, bfloat, int8_t, float)
NAX_NN_KERNEL(nax_nn_bf_i4, bfloat, int4b_format, float)
NAX_NN_KERNEL(nax_nn_bf_u4, bfloat, uint4b_format, float)
NAX_NN_KERNEL(nax_nn_i8_i8, int8_t, int8_t, int32_t)
NAX_NN_KERNEL(nax_nn_i8_i4, int8_t, int4b_format, int32_t)
#if defined(__HAVE_INT2B_FORMAT_TYPE__)
NAX_NN_KERNEL(nax_nn_bf_i2, bfloat, int2b_format, float)
NAX_NN_KERNEL(nax_nn_i8_i2, int8_t, int2b_format, int32_t)
#endif

#define NAX_VARIANTS(TAG, TA, TB, TC)                            \
    NAX_KERNEL(nax_##TAG##_16x32x1, TA, TB, TC, 16, 32, 1)         \
    NAX_KERNEL(nax_##TAG##_16x64x2, TA, TB, TC, 16, 64, 2)         \
    NAX_KERNEL(nax_##TAG##_16x128x4, TA, TB, TC, 16, 128, 4)       \
    NAX_KERNEL(nax_##TAG##_32x64x2, TA, TB, TC, 32, 64, 2)         \
    NAX_KERNEL(nax_##TAG##_64x64x4, TA, TB, TC, 64, 64, 4)         \
    NAX_KERNEL(nax_##TAG##_128x64x8, TA, TB, TC, 128, 64, 8)       \
    NAX_KERNEL(nax_##TAG##_64x128x4, TA, TB, TC, 64, 128, 4)       \
    NAX_KERNEL(nax_##TAG##_128x128x8, TA, TB, TC, 128, 128, 8)

// bfloat A -> float
NAX_VARIANTS(bf_bf, bfloat, bfloat, float)
NAX_VARIANTS(bf_i8, bfloat, int8_t, float)
NAX_VARIANTS(bf_u8, bfloat, uint8_t, float)
NAX_VARIANTS(bf_i4, bfloat, int4b_format, float)
NAX_VARIANTS(bf_u4, bfloat, uint4b_format, float)
// int8 A -> int32
NAX_VARIANTS(i8_i8, int8_t, int8_t, int32_t)
NAX_VARIANTS(i8_i4, int8_t, int4b_format, int32_t)
// int2b_format / uint2b_format exist only from Metal 4.1 (`__HAVE_INT2B_FORMAT_TYPE__`); under
// `-std=metal4.0` these kernels are compiled out (the host reports them as unavailable).
#if defined(__HAVE_INT2B_FORMAT_TYPE__)
NAX_VARIANTS(bf_i2, bfloat, int2b_format, float)
NAX_VARIANTS(bf_u2, bfloat, uint2b_format, float)
NAX_VARIANTS(i8_i2, int8_t, int2b_format, int32_t)
#endif

// ---------------------------------------------------------------------------------------------------------
// Sylvester WHT-W (W = 128 | 256) over contiguous W-element blocks of a bf16 row of length D:
//     y = H_W * diag(s) * x / sqrt(W),   s[col] = +-1 from a fixed hash of the column,
// one element per thread, 256 threads per threadgroup (256 / W blocks). Stages with stride < 32 use simd
// shuffles, the rest use threadgroup memory. Epilogue mode 0: bf16 store. Mode 1: dynamic per-block int8
// quantize (scale = amax / 127, q = rint(v / scale)), int8 + one float scale per block.
// ---------------------------------------------------------------------------------------------------------
struct WhtParams {
    uint rows;
    uint d;
    uint mode;  // 0 = bf16 out, 1 = int8 + scale out
    uint pad;
};

static inline float wht_sign(uint col) {
    return ((col * 0x9E3779B1u) >> 31) != 0u ? -1.0f : 1.0f;
}

template <int W>
static inline void wht_block(device const bfloat* x, device bfloat* y, device char* q, device float* scales,
                             constant WhtParams& p, uint tid, uint gid, uint lane, uint sg,
                             threadgroup float* tgm, threadgroup float* red) {
    const ulong idx = ulong(gid) * 256ul + tid;
    const uint col = uint(idx % ulong(p.d));
    float v = float(x[idx]) * wht_sign(col);
    for (uint h = 1u; h < 32u; h <<= 1) {
        const float o = simd_shuffle_xor(v, ushort(h));
        v = (lane & h) != 0u ? (o - v) : (v + o);
    }
    for (uint h = 32u; h < uint(W); h <<= 1) {
        tgm[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float o = tgm[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = (tid & h) != 0u ? (o - v) : (v + o);
    }
    v *= (W == 128) ? 0.08838834764831845f : 0.0625f;
    if (p.mode == 0u) {
        y[idx] = bfloat(v);
        return;
    }
    // per-block amax: simd_max, then across the W/32 simdgroups of this block
    float a = simd_max(fabs(v));
    constexpr uint SGB = uint(W) / 32u;
    red[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = (sg / SGB) * SGB;
    float amax = red[first];
    for (uint i = 1u; i < SGB; ++i) {
        amax = max(amax, red[first + i]);
    }
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    q[idx] = char(clamp(rint(v * inv), -127.0f, 127.0f));
    if ((tid & (uint(W) - 1u)) == 0u) {
        scales[idx / ulong(W)] = amax / 127.0f;
    }
}

#define WHT_KERNEL(NAME, W)                                                                                    \
    kernel void NAME(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],                    \
                     device char* q [[buffer(2)]], device float* scales [[buffer(3)]],                        \
                     constant WhtParams& p [[buffer(4)]], uint tid [[thread_position_in_threadgroup]],         \
                     uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                                            \
        threadgroup float tgm[256];                                                                            \
        threadgroup float red[8];                                                                              \
        wht_block<W>(x, y, q, scales, p, tid, gid, lane, sg, tgm, red);                                        \
    }

WHT_KERNEL(nax_wht128, 128)
WHT_KERNEL(nax_wht256, 256)

// ---- register/shuffle variant: ONE SIMDGROUP PER W-BLOCK, E = W/32 contiguous elements per lane, no threadgroup
// memory and no barriers. Stages h < E are in-register, stages h >= E are `simd_shuffle_xor(lane ^ h/E)`.
// 4 simdgroups (128 threads) per threadgroup; threadgroups = rows * D / W / 4.
template <int W>
static inline void wht_reg_block(device const bfloat* x, device bfloat* y, device char* q, device float* scales,
                                 constant WhtParams& p, uint gid, uint lane, uint sg) {
    constexpr int E = W / 32;
    const ulong blk = ulong(gid) * 4ul + sg;
    const ulong base = blk * ulong(W) + ulong(lane) * ulong(E);
    const uint col0 = uint(blk * ulong(W) % ulong(p.d)) + lane * uint(E);
    float v[E];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < E; ++i) {
        v[i] = float(x[base + ulong(i)]) * wht_sign(col0 + uint(i));
    }
    _Pragma("clang loop unroll(full)")
    for (int h = 1; h < E; h <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < E; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i | h];
                v[i] = a + b;
                v[i | h] = a - b;
            }
        }
    }
    for (uint s = 1u; s < 32u; s <<= 1) {
        const bool hi = (lane & s) != 0u;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < E; ++i) {
            const float o = simd_shuffle_xor(v[i], ushort(s));
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    const float nrm = (W == 128) ? 0.08838834764831845f : 0.0625f;
    if (p.mode == 0u) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < E; ++i) {
            y[base + ulong(i)] = bfloat(v[i] * nrm);
        }
        return;
    }
    float a = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < E; ++i) {
        v[i] *= nrm;
        a = max(a, fabs(v[i]));
    }
    const float amax = simd_max(a);
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < E; ++i) {
        q[base + ulong(i)] = char(clamp(rint(v[i] * inv), -127.0f, 127.0f));
    }
    if (lane == 0u) {
        scales[blk] = amax / 127.0f;
    }
}

#define WHT_REG_KERNEL(NAME, W)                                                                                \
    kernel void NAME(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],                    \
                     device char* q [[buffer(2)]], device float* scales [[buffer(3)]],                        \
                     constant WhtParams& p [[buffer(4)]], uint gid [[threadgroup_position_in_grid]],          \
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {   \
        wht_reg_block<W>(x, y, q, scales, p, gid, lane, sg);                                                   \
    }

WHT_REG_KERNEL(nax_whtr128, 128)
WHT_REG_KERNEL(nax_whtr256, 256)

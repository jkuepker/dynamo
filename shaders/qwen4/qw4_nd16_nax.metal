// shaders/qwen4/qw4_nd16_nax.metal — Qwen4 NAX-Draft-16 hardware-aligned BM=16, BN=64, GK=128
// WHT-INT4 GEMM (`-ffast-math` via "nax" filename). Zero weight staging; fused register WHT-128 on A.

#include "dyn_dq.h"
#include "qw4_nd16.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <int KX, int OX, bool FULL, typename T>
static inline auto nd16_slice(thread T& t, int k, int o) {
    if constexpr (FULL) {
        return t.template slice<KX, OX>(k, o);
    } else {
        return t.slice(k, o);
    }
}

static inline void nd16_store(device void* y, uint y_stride, uint m, uint n, float v, uint mode) {
    const ulong idx = ulong(m) * ulong(y_stride) + n;
    if ((mode & QW4_ND16_MODE_OUT_F32) != 0u) {
        reinterpret_cast<device float*>(y)[idx] = v;
    } else if ((mode & QW4_ND16_MODE_RESIDUAL) != 0u) {
        device ushort* yb = reinterpret_cast<device ushort*>(y);
        yb[idx] = dq_f2bf(dq_bf16_to_f32(yb[idx]) + dq_rA(v));
    } else {
        reinterpret_cast<device ushort*>(y)[idx] = dq_f2bf(v);
    }
}

// 4 simdgroups x 4 rows each = 16 rows x 128 elements staged into threadgroup `bfloat[16 * 128]`.
static inline void nd16_stage_fused_wht128(threadgroup bfloat* stage, device const void* x,
                                           device const uint* sign_bits, constant Qw4Nd16NaxParams& p,
                                           uint m0, uint kb, uint sg, uint lane) {
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    for (uint j = 0u; j < 4u; ++j) {
        const uint ml = sg * 4u + j;
        const uint m  = m0 + ml;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (m < p.M) {
            dq_wht_load_rotate<128u>(v, x, false, ulong(m) * ulong(p.x_stride), kb * 128u, p.sign_mode, sign_bits,
                                     seed, lane);
        }
        *reinterpret_cast<threadgroup ushort4*>(stage + ml * QW4_ND16_GK + 4u * lane) =
            ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

template <uint AMODE, bool FULL>
static inline void nd16_gemm_tile(device const uchar* w, device const ushort* s, device const void* x,
                                  device const uint* sign_bits, device void* y, constant Qw4Nd16NaxParams& p,
                                  uint m0, uint n0, uint sg, uint lane, threadgroup bfloat* stage,
                                  threadgroup float* tg_s) {
    using namespace mpp::tensor_ops;
    constexpr int BM = int(QW4_ND16_BM);
    constexpr int BN = int(QW4_ND16_BN);
    constexpr int GK = int(QW4_ND16_GK);
    const uint KG = p.K / QW4_ND16_GK;
    const bool bf = (p.mode & QW4_ND16_MODE_SCALE_BF16) != 0u;
    const uint tid = sg * 32u + lane;

    using TBT = tensor<device int4b_format, dextents<int, 2>, tensor_inline>;
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sB0 = nd16_slice<GK, BN, FULL>(tB, 0, int(n0));

    if constexpr (AMODE == QW4_ND16_A_BF16) {
        using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x)), dextents<int, 2>(int(p.K), int(p.M)),
               array<int, 2>{1, int(p.x_stride)});
        auto sA0  = nd16_slice<GK, BM, FULL>(tA, 0, int(m0));
        auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        auto acc  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint g = 0u; g < KG; ++g) {
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_ND16_BN) {
                const uint n = n0 + tid;
                tg_s[tid] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tAg = nd16_slice<GK, BM, FULL>(tA, int(g * QW4_ND16_GK), int(m0));
            auto tBg = nd16_slice<GK, BN, FULL>(tB, int(g * QW4_ND16_GK), int(n0));
            op.run(tAg, tBg, part);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    const uint cn = uint(part.get_multidimensional_index(i)[0]);
                    acc[i] = fma(part[i], tg_s[cn], acc[i]);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto c = acc.get_multidimensional_index(i);
                const uint n = n0 + uint(c[0]);
                const uint m = m0 + uint(c[1]);
                if (FULL || (m < p.M && n < p.N)) {
                    nd16_store(y, p.y_stride, m, n, acc[i], p.mode);
                }
            }
        }
    } else {
        using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
        TAT tA(stage, dextents<int, 2>(GK, BM), array<int, 2>{1, GK});
        auto sA0  = tA.template slice<GK, BM>(0, 0);
        auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        auto acc  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint g = 0u; g < KG; ++g) {
            if (g > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < QW4_ND16_BN) {
                const uint n = n0 + tid;
                tg_s[tid] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
            }
            nd16_stage_fused_wht128(stage, x, sign_bits, p, m0, g, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBg = nd16_slice<GK, BN, FULL>(tB, int(g * QW4_ND16_GK), int(n0));
            op.run(sA0, tBg, part);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    const uint cn = uint(part.get_multidimensional_index(i)[0]);
                    acc[i] = fma(part[i], tg_s[cn], acc[i]);
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto c = acc.get_multidimensional_index(i);
                const uint n = n0 + uint(c[0]);
                const uint m = m0 + uint(c[1]);
                if (FULL || (m < p.M && n < p.N)) {
                    nd16_store(y, p.y_stride, m, n, acc[i], p.mode);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_nd16_gemm_nax_i4: Buffers: 0 w (I4_PACKED [N, K/2]) | 1 s (F16/BF16 [N, K/128]) | 2 x (BF16 [M, K])
//   3 sign_bits (U32, sign_mode == 1) | 4 y | 5 Qw4Nd16NaxParams. threadgroup(0): 16 * 128 bfloat (4 KiB).
//   Grid (ceil(N / 64), ceil(M / 16)) x 128 threads. K % 128 == 0.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_nd16_gemm_nax_i4(
    device const uchar*         w         [[buffer(0)]],
    device const ushort*        s         [[buffer(1)]],
    device const void*          x         [[buffer(2)]],
    device const uint*          sign_bits [[buffer(3)]],
    device void*                y         [[buffer(4)]],
    constant Qw4Nd16NaxParams&  p         [[buffer(5)]],
    threadgroup bfloat*         stage     [[threadgroup(0)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        sg        [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_s[QW4_ND16_BN];
    const uint n0 = tg.x * QW4_ND16_BN;
    const uint m0 = tg.y * QW4_ND16_BM;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }
    const bool full = (m0 + QW4_ND16_BM <= p.M) && (n0 + QW4_ND16_BN <= p.N);
    if (p.amode == QW4_ND16_A_BF16) {
        if (full) {
            nd16_gemm_tile<QW4_ND16_A_BF16, true>(w, s, x, sign_bits, y, p, m0, n0, sg, lane, stage, tg_s);
        } else {
            nd16_gemm_tile<QW4_ND16_A_BF16, false>(w, s, x, sign_bits, y, p, m0, n0, sg, lane, stage, tg_s);
        }
    } else {
        if (full) {
            nd16_gemm_tile<QW4_ND16_A_FUSED, true>(w, s, x, sign_bits, y, p, m0, n0, sg, lane, stage, tg_s);
        } else {
            nd16_gemm_tile<QW4_ND16_A_FUSED, false>(w, s, x, sign_bits, y, p, m0, n0, sg, lane, stage, tg_s);
        }
    }
}

// =========================================================================================================
// Barrier-free execution_simdgroup NAX fast path (zero A-staging, pre-rotated device BF16 A, 2x K-unroll)
// =========================================================================================================
template <bool FULL>
static inline void nd16_gemm_sg32_core(device const uchar* w, device const ushort* s, device const void* x_rot,
                                       device void* y, constant Qw4Nd16NaxParams& p, uint m0, uint n0, uint lane,
                                       threadgroup float* tg_s0, threadgroup float* tg_s1) {
    using namespace mpp::tensor_ops;
    constexpr int BM = int(QW4_ND16_BM);
    constexpr int BN = int(QW4_ND16_SG_BN);
    constexpr int GK = int(QW4_ND16_GK);
    const uint KG = p.K / QW4_ND16_GK;
    const bool bf = (p.mode & QW4_ND16_MODE_SCALE_BF16) != 0u;

    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device int4b_format, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x_rot)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});

    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    auto sA0 = nd16_slice<GK, BM, FULL>(tA, 0, int(m0));
    auto sB0 = nd16_slice<GK, BN, FULL>(tB, 0, int(n0));
    auto p0  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto p1  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint n_col = n0 + lane;
    uint g = 0u;
    for (; g + 1u < KG; g += 2u) {
        if (g > 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
        tg_s0[lane] = (FULL || n_col < p.N) ? dq_scale(s[ulong(n_col) * ulong(KG) + g], bf) : 0.0f;
        tg_s1[lane] = (FULL || n_col < p.N) ? dq_scale(s[ulong(n_col) * ulong(KG) + (g + 1u)], bf) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        auto tA0 = nd16_slice<GK, BM, FULL>(tA, int(g * QW4_ND16_GK), int(m0));
        auto tB0 = nd16_slice<GK, BN, FULL>(tB, int(g * QW4_ND16_GK), int(n0));
        auto tA1 = nd16_slice<GK, BM, FULL>(tA, int((g + 1u) * QW4_ND16_GK), int(m0));
        auto tB1 = nd16_slice<GK, BN, FULL>(tB, int((g + 1u) * QW4_ND16_GK), int(n0));
        op.run(tA0, tB0, p0);
        op.run(tA1, tB1, p1);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
            }
        }
    }
    if (g < KG) {
        if (g > 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
        tg_s0[lane] = (FULL || n_col < p.N) ? dq_scale(s[ulong(n_col) * ulong(KG) + g], bf) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tA0 = nd16_slice<GK, BM, FULL>(tA, int(g * QW4_ND16_GK), int(m0));
        auto tB0 = nd16_slice<GK, BN, FULL>(tB, int(g * QW4_ND16_GK), int(n0));
        op.run(tA0, tB0, p0);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const uint cn = uint(acc.get_multidimensional_index(i)[0]);
                acc[i] = fma(p0[i], tg_s0[cn], acc[i]);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint m = m0 + uint(c[1]);
            if (FULL || (m < p.M && n < p.N)) {
                nd16_store(y, p.y_stride, m, n, acc[i], p.mode);
            }
        }
    }
}

// 1 simdgroup (32 threads) per 16 x 32 output tile. Grid (ceil(N / 32), ceil(M / 16)) x 32.
kernel void qw4_nd16_gemm_nax_i4_sg32(
    device const uchar*        w     [[buffer(0)]],
    device const ushort*       s     [[buffer(1)]],
    device const void*         x_rot [[buffer(2)]],
    device void*               y     [[buffer(3)]],
    constant Qw4Nd16NaxParams& p     [[buffer(4)]],
    uint2                      tg    [[threadgroup_position_in_grid]],
    uint                       lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_s0[QW4_ND16_SG_BN];
    threadgroup float tg_s1[QW4_ND16_SG_BN];
    const uint n0 = tg.x * QW4_ND16_SG_BN;
    const uint m0 = tg.y * QW4_ND16_BM;
    if (m0 >= p.M || n0 >= p.N) return;
    if ((m0 + QW4_ND16_BM <= p.M) && (n0 + QW4_ND16_SG_BN <= p.N)) {
        nd16_gemm_sg32_core<true>(w, s, x_rot, y, p, m0, n0, lane, tg_s0, tg_s1);
    } else {
        nd16_gemm_sg32_core<false>(w, s, x_rot, y, p, m0, n0, lane, tg_s0, tg_s1);
    }
}

// 4 independent simdgroups (128 threads) per 16 x 128 output tile (4x L1 A-reuse, zero cross-SG barriers).
// Grid (ceil(N / 128), ceil(M / 16)) x 128.
kernel void qw4_nd16_gemm_nax_i4_sg128(
    device const uchar*        w     [[buffer(0)]],
    device const ushort*       s     [[buffer(1)]],
    device const void*         x_rot [[buffer(2)]],
    device void*               y     [[buffer(3)]],
    constant Qw4Nd16NaxParams& p     [[buffer(4)]],
    uint2                      tg    [[threadgroup_position_in_grid]],
    uint                       sg    [[simdgroup_index_in_threadgroup]],
    uint                       lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_s0[4][QW4_ND16_SG_BN];
    threadgroup float tg_s1[4][QW4_ND16_SG_BN];
    const uint n0 = tg.x * QW4_ND16_SG128_BN + sg * QW4_ND16_SG_BN;
    const uint m0 = tg.y * QW4_ND16_BM;
    if (m0 >= p.M || n0 >= p.N) return;
    if ((m0 + QW4_ND16_BM <= p.M) && (n0 + QW4_ND16_SG_BN <= p.N)) {
        nd16_gemm_sg32_core<true>(w, s, x_rot, y, p, m0, n0, lane, tg_s0[sg], tg_s1[sg]);
    } else {
        nd16_gemm_sg32_core<false>(w, s, x_rot, y, p, m0, n0, lane, tg_s0[sg], tg_s1[sg]);
    }
}

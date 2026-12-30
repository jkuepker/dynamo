// shaders/nemochonk/nc_fp8_prefill_nax.metal — NemoChonk Wave 8/9 per-row FP8 E4M3 prefill & batched-decode
// GEMM on the M5 NAX (`mpp::tensor_ops::matmul2d<bfloat, bfloat, float>`), compiled -ffast-math by file name.
//
// Exact LUT-free SWAR E4M3 -> bfloat tile decode (`nc_e4m3x2_to_bf16x2`): every finite OCP FP8 E4M3 value is
// 100% exact in bfloat (no precision loss, no FP16 range guard, zero constant-cache LUT gathers). Per-row
// `row_scale[n]` is constant across K, so NAX accumulates `X_bf16 @ E4M3_bf16^T` in FP32 across all K tiles
// and applies `* row_scale[n]` ONCE in the FP32 epilogue.
//
// Kernels (all BN = 64, BK = 64, 4 simdgroups = 128 threads):
//   * nc_fp8_gemm_nax_16x64               : M < 32 (batched decode M >= 8 and short prefill)
//   * nc_fp8_gemm_nax_64x64               : 32 <= M < 128 (or K % 64 != 0)
//   * nc_fp8_gemm_nax_reuse_128x64        : M >= 128, K % 64 == 0 — double-buffered tile-reuse (128x64 per TG,
//                                           decoding each 64x64 FP8 tile ONCE and reusing across 4 simdgroups)
//   * nc_fp8_gdp_proj_fused_nax_*         : fused 4 FP8 GDP input projections (wq, wk, wv, wo_gate), including
//                                           Wave 9 `nc_fp8_gdp_proj_fused_nax_reuse_128x64`!

#include "nc_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr uint kNcFp8BN = 64u;
constant constexpr uint kNcFp8BK = 64u;

static inline void nc_fp8_decode_u4_to_bf16(uint4 wv, thread uint4& lo8, thread uint4& hi8) {
    lo8 = uint4(nc_e4m3x2_to_bf16x2(wv.x), nc_e4m3x2_to_bf16x2(wv.x >> 16),
                nc_e4m3x2_to_bf16x2(wv.y), nc_e4m3x2_to_bf16x2(wv.y >> 16));
    hi8 = uint4(nc_e4m3x2_to_bf16x2(wv.z), nc_e4m3x2_to_bf16x2(wv.z >> 16),
                nc_e4m3x2_to_bf16x2(wv.w), nc_e4m3x2_to_bf16x2(wv.w >> 16));
}

// Fast aligned SWAR decode of one [64 x 64] FP8 tile into threadgroup bfloat [64][64] (K % 64 == 0).
// 128 threads x 2 iterations x 16 weights = 4096 weights (zero LUT gathers!).
static inline void nc_fp8_decode_tile64_aligned(
    threadgroup bfloat* wt,
    device const uchar* W,
    uint                K,
    uint                n0,
    uint                ncols,
    uint                k0,
    uint                tid)
{
    for (uint u = tid; u < 256u; u += 128u) {
        const uint nr  = u >> 2;
        const uint col = (u & 3u) << 4;
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(wt + nr * 64u + col);
        if (nr < ncols) {
            const uint4 wv = *reinterpret_cast<device const uint4*>(W + ulong(n0 + nr) * K + k0 + col);
            uint4 lo8, hi8;
            nc_fp8_decode_u4_to_bf16(wv, lo8, hi8);
            dst[0] = lo8;
            dst[1] = hi8;
        } else {
            dst[0] = uint4(0u);
            dst[1] = uint4(0u);
        }
    }
}

// General LUT-free decode for partial K tiles or non-64-aligned K (kc <= 64).
static inline void nc_fp8_decode_tile64_general(
    threadgroup bfloat* wt,
    device const uchar* W,
    uint                K,
    uint                n0,
    uint                ncols,
    uint                k0,
    uint                kc,
    uint                tid)
{
    for (uint u = tid; u < 4096u; u += 128u) {
        const uint nr  = u >> 6;
        const uint col = u & 63u;
        ushort bf = 0u;
        if (nr < ncols && col < kc) {
            bf = nc_e4m3_to_bf16_bits(W[ulong(n0 + nr) * K + k0 + col]);
        }
        wt[u] = as_type<bfloat>(bf);
    }
}

template <typename CT>
static inline void nc_fp8_nax_epilogue(
    thread CT&                 ct,
    threadgroup const float*   tg_scale,
    device void*               y,
    thread const NcGemvParams& p,
    uint                       m0,
    uint                       n0)
{
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) continue;
        const auto c   = ct.get_multidimensional_index(i);
        const uint col = uint(c[0]);
        const uint n   = n0 + col;
        const uint m   = m0 + uint(c[1]);
        if (m >= p.rows || n >= p.n) continue;
        const float val = ct[i] * tg_scale[col];
        const ulong yi  = ulong(m) * p.y_stride + n;
        if (p.out_f32 != 0u) {
            reinterpret_cast<device float*>(y)[yi] = val;
        } else {
            reinterpret_cast<device ushort*>(y)[yi] = nc_f2bf(val);
        }
    }
}

template <int BM>
static inline void nc_fp8_gemm_nax_impl(
    device bfloat*             X,
    device const uchar*        W,
    device const float*        row_scale,
    device void*               Y,
    thread const NcGemvParams& p,
    uint2                      tg,
    threadgroup bfloat*        wt,
    threadgroup float*         tg_scale,
    uint                       tid)
{
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * kNcFp8BN;
    if (m0 >= p.rows || n0 >= p.n) return;

    const int  mrows = int(min(uint(BM), p.rows - m0));
    const uint ncols = min(kNcFp8BN, p.n - n0);
    if (tid < kNcFp8BN) {
        tg_scale[tid] = (tid < ncols) ? row_scale[n0 + tid] : 0.0f;
    }

    device bfloat* xb = X + ulong(m0) * p.x_stride;
    if ((p.k & 63u) == 0u) {
        constexpr auto desc = matmul2d_descriptor(BM, int(kNcFp8BN), int(kNcFp8BK), false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        using tw = tensor<threadgroup bfloat, extents<int, int(kNcFp8BK), int(kNcFp8BN)>, tensor_inline>;
        tw tW(wt, extents<int, int(kNcFp8BK), int(kNcFp8BN)>(), array<int, 2>{1, int(kNcFp8BK)});
        auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.k; k0 += kNcFp8BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            nc_fp8_decode_tile64_aligned(wt, W, p.k, n0, ncols, k0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ta tA(xb + k0, dextents<int, 2>(int(kNcFp8BK), mrows), array<int, 2>{1, int(p.x_stride)});
            op.run(tA, tW, acc);
        }
        nc_fp8_nax_epilogue(acc, tg_scale, Y, p, m0, n0);
    } else {
        constexpr auto desc = matmul2d_descriptor(BM, int(kNcFp8BN), static_cast<int>(dynamic_extent),
                                                  false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        using tw = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
        auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (uint k0 = 0u; k0 < p.k; k0 += kNcFp8BK) {
            const uint kc = min(kNcFp8BK, p.k - k0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            nc_fp8_decode_tile64_general(wt, W, p.k, n0, ncols, k0, kc, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ta tA(xb + k0, dextents<int, 2>(int(kc), mrows), array<int, 2>{1, int(p.x_stride)});
            tw tW(wt, dextents<int, 2>(int(kc), int(ncols)), array<int, 2>{1, int(kNcFp8BK)});
            op.run(tA, tW, acc);
        }
        nc_fp8_nax_epilogue(acc, tg_scale, Y, p, m0, n0);
    }
}

// Shared double-buffered 128x64 tile-reuse implementation (`wt` holds `2 * 64 * 64` bfloats = 16 KiB,
// `1` barrier per K=64 chunk, `4 x execution_simdgroup` `32x64` reuse). Requires `p.k % 64 == 0`.
static inline void nc_fp8_gemm_nax_reuse_128x64_impl(
    device bfloat*             X,
    device const uchar*        W,
    device const float*        row_scale,
    device void*               Y,
    thread const NcGemvParams& p,
    uint2                      tg,
    threadgroup bfloat*        wt,
    threadgroup float*         tg_scale,
    uint                       tid,
    uint                       sg)
{
    constexpr uint TILE = kNcFp8BN * kNcFp8BK;
    const uint n0 = tg.x * kNcFp8BN;
    const uint mb = tg.y * 128u;
    if (n0 >= p.n || mb >= p.rows) return;

    const uint ncols = min(kNcFp8BN, p.n - n0);
    if (tid < kNcFp8BN) {
        tg_scale[tid] = (tid < ncols) ? row_scale[n0 + tid] : 0.0f;
    }

    const uint m0    = mb + sg * 32u;
    const int  mrows = (m0 < p.rows) ? int(min(32u, p.rows - m0)) : 0;
    const bool live  = mrows > 0;

    constexpr auto desc = matmul2d_descriptor(32, int(kNcFp8BN), int(kNcFp8BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, extents<int, int(kNcFp8BK), int(kNcFp8BN)>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    device bfloat* xb = X + ulong(live ? m0 : 0u) * p.x_stride;

    nc_fp8_decode_tile64_aligned(wt, W, p.k, n0, ncols, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0u;
    for (uint k0 = 0u; k0 < p.k; k0 += kNcFp8BK, s ^= 1u) {
        if (live) {
            tw tW(wt + s * TILE, extents<int, int(kNcFp8BK), int(kNcFp8BN)>(), array<int, 2>{1, int(kNcFp8BK)});
            ta tA(xb + k0, dextents<int, 2>(int(kNcFp8BK), mrows), array<int, 2>{1, int(p.x_stride)});
            op.run(tA, tW, acc);
        }
        if (k0 + kNcFp8BK < p.k) {
            nc_fp8_decode_tile64_aligned(wt + (s ^ 1u) * TILE, W, p.k, n0, ncols, k0 + kNcFp8BK, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (live) {
        nc_fp8_nax_epilogue(acc, tg_scale, Y, p, m0, n0);
    }
}

// Grid: (ceil(N / 64), ceil(M / 64)) x 128 threads (4 simdgroups)
kernel void nc_fp8_gemm_nax_64x64(
    device bfloat*         X         [[buffer(0)]],
    device const uchar*    W         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           Y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    threadgroup bfloat wt[kNcFp8BN * kNcFp8BK];
    threadgroup float  tg_scale[kNcFp8BN];
    const NcGemvParams lp = p;
    nc_fp8_gemm_nax_impl<64>(X, W, row_scale, Y, lp, tg, wt, tg_scale, tid);
}

// Grid: (ceil(N / 64), ceil(M / 16)) x 128 threads (4 simdgroups)
kernel void nc_fp8_gemm_nax_16x64(
    device bfloat*         X         [[buffer(0)]],
    device const uchar*    W         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           Y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    threadgroup bfloat wt[kNcFp8BN * kNcFp8BK];
    threadgroup float  tg_scale[kNcFp8BN];
    const NcGemvParams lp = p;
    nc_fp8_gemm_nax_impl<16>(X, W, row_scale, Y, lp, tg, wt, tg_scale, tid);
}

// Grid: (ceil(N / 64), ceil(M / 128)) x 128 threads (4 simdgroups x 32x64)
kernel void nc_fp8_gemm_nax_reuse_128x64(
    device bfloat*         X         [[buffer(0)]],
    device const uchar*    W         [[buffer(1)]],
    device const float*    row_scale [[buffer(2)]],
    device void*           Y         [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]],
    uint                   sg        [[simdgroup_index_in_threadgroup]])
{
    constexpr uint TILE = kNcFp8BN * kNcFp8BK;
    threadgroup bfloat wt[2u * TILE];
    threadgroup float  tg_scale[kNcFp8BN];
    const NcGemvParams lp = p;
    nc_fp8_gemm_nax_reuse_128x64_impl(X, W, row_scale, Y, lp, tg, wt, tg_scale, tid, sg);
}

// ---------------------------------------------------------------------------------------------------------
// Fused FP8 GDP input projections (wq, wk, wv, wo_gate): writes q | k | v directly into packed [rows, q+k+v]
// conv input and gate into [rows, n_gate]. (Tiny BF16 w_decay & w_beta launch alongside in the same stage.)
// Grid: (sum_{i=0..3} ceil(n_i / 64), ceil(rows / BM)) x 128 threads
// ---------------------------------------------------------------------------------------------------------
static inline bool nc_fp8_gdp_proj_select(
    constant NcGdpProjParams& p,
    uint                      tg_x,
    device const uchar*       Wq,
    device const uchar*       Wk,
    device const uchar*       Wv,
    device const uchar*       Wg,
    device const float*       Sq,
    device const float*       Sk,
    device const float*       Sv,
    device const float*       Sg,
    device ushort*            qkv,
    device ushort*            gate,
    thread device const uchar*& W,
    thread device const float*& S,
    thread device ushort*&      Y,
    thread NcGemvParams&        lp,
    thread uint&                nt)
{
    const uint qkv_stride = p.n_q + p.n_k + p.n_v;
    const uint n[4] = {p.n_q, p.n_k, p.n_v, p.n_gate};
    nt = tg_x;
    uint which = 0u;
    while (which < 4u && nt >= (n[which] + 63u) / 64u) {
        nt -= (n[which] + 63u) / 64u;
        ++which;
    }
    if (which >= 4u) return false;

    W = Wq;
    S = Sq;
    Y = qkv;
    uint ys = qkv_stride;
    switch (which) {
        case 0u: break;
        case 1u: W = Wk; S = Sk; Y = qkv + p.n_q; break;
        case 2u: W = Wv; S = Sv; Y = qkv + p.n_q + p.n_k; break;
        default: W = Wg; S = Sg; Y = gate; ys = p.n_gate; break;
    }
    lp = NcGemvParams{n[which], p.k, p.rows, p.k, ys, 0u, 0u, 0u};
    return true;
}

template <int BM>
static inline void nc_fp8_gdp_proj_fused_impl(
    device bfloat*            X,
    device const uchar*       Wq,
    device const uchar*       Wk,
    device const uchar*       Wv,
    device const uchar*       Wg,
    device const float*       Sq,
    device const float*       Sk,
    device const float*       Sv,
    device const float*       Sg,
    device ushort*            qkv,
    device ushort*            gate,
    constant NcGdpProjParams& p,
    uint2                     tg,
    threadgroup bfloat*       wt,
    threadgroup float*        tg_scale,
    uint                      tid)
{
    device const uchar* W = nullptr;
    device const float* S = nullptr;
    device ushort*      Y = nullptr;
    NcGemvParams        lp{};
    uint                nt = 0u;
    if (!nc_fp8_gdp_proj_select(p, tg.x, Wq, Wk, Wv, Wg, Sq, Sk, Sv, Sg, qkv, gate, W, S, Y, lp, nt)) return;
    nc_fp8_gemm_nax_impl<BM>(X, W, S, reinterpret_cast<device void*>(Y), lp, uint2(nt, tg.y), wt, tg_scale, tid);
}

#define NC_FP8_GDP_FUSED_ARGS                                                                               \
    device bfloat* X [[buffer(0)]],                                                                         \
    device const uchar* Wq [[buffer(1)]], device const uchar* Wk [[buffer(2)]],                             \
    device const uchar* Wv [[buffer(3)]], device const uchar* Wg [[buffer(4)]],                             \
    device const float* Sq [[buffer(5)]], device const float* Sk [[buffer(6)]],                             \
    device const float* Sv [[buffer(7)]], device const float* Sg [[buffer(8)]],                             \
    device ushort* qkv [[buffer(9)]], device ushort* gate [[buffer(10)]],                                   \
    constant NcGdpProjParams& p [[buffer(11)]],                                                             \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void nc_fp8_gdp_proj_fused_nax_64x64(NC_FP8_GDP_FUSED_ARGS) {
    threadgroup bfloat wt[kNcFp8BN * kNcFp8BK];
    threadgroup float  tg_scale[kNcFp8BN];
    nc_fp8_gdp_proj_fused_impl<64>(X, Wq, Wk, Wv, Wg, Sq, Sk, Sv, Sg, qkv, gate, p, tg, wt, tg_scale, tid);
}

kernel void nc_fp8_gdp_proj_fused_nax_16x64(NC_FP8_GDP_FUSED_ARGS) {
    threadgroup bfloat wt[kNcFp8BN * kNcFp8BK];
    threadgroup float  tg_scale[kNcFp8BN];
    nc_fp8_gdp_proj_fused_impl<16>(X, Wq, Wk, Wv, Wg, Sq, Sk, Sv, Sg, qkv, gate, p, tg, wt, tg_scale, tid);
}

// Wave 9 (`DYNAMO_NO_NC_W9_GDP_NAX_REUSE=1` rollback): double-buffered 128x64 M-tile reuse for fused FP8 GDP
// projections when M >= 128 and K % 64 == 0 (0-bit identical to 4 separate `nc_fp8_gemm_nax_reuse_128x64` + pack!).
kernel void nc_fp8_gdp_proj_fused_nax_reuse_128x64(
    NC_FP8_GDP_FUSED_ARGS,
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint TILE = kNcFp8BN * kNcFp8BK;
    threadgroup bfloat wt[2u * TILE];
    threadgroup float  tg_scale[kNcFp8BN];
    device const uchar* W = nullptr;
    device const float* S = nullptr;
    device ushort*      Y = nullptr;
    NcGemvParams        lp{};
    uint                nt = 0u;
    if (!nc_fp8_gdp_proj_select(p, tg.x, Wq, Wk, Wv, Wg, Sq, Sk, Sv, Sg, qkv, gate, W, S, Y, lp, nt)) return;
    nc_fp8_gemm_nax_reuse_128x64_impl(X, W, S, reinterpret_cast<device void*>(Y), lp, uint2(nt, tg.y), wt, tg_scale, tid, sg);
}

#undef NC_FP8_GDP_FUSED_ARGS

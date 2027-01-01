// shaders/muse_glimmer/mg_nvfp4_nax.metal — Muse-Glimmer ModelOpt NVFP4_G16 prefill / verify GEMM on the M5 NAX
// (`mpp::tensor_ops::matmul2d`), compiled -ffast-math by file name (AGENTS.md §1.5).
//
//   Y[m, n] = rb( sum_k x[m, k] * e2m1(w[n, k]) * e4m3(s[n, k / 16]) * gscale )      W packed [N, K / 2] bytes
//
// Operand rule (AGENTS.md §1.4): fp4_e2m1 pairs ONLY with half / fp4 / fp8, never bfloat; accumulate FP32.
// Range guard: `mg_nvfp4_nax_act_half` converts the BF16 activations to half with an exact per-row power-of-two
// prescale (amax <= 65504 -> 2^0; else 2^-(floor(log2 amax) - 14)), and every half path multiplies the exact 2^e
// back in the FP32 epilogue (`rscale[m]`). BF16 -> half under the prescale is exact for every value that stays a
// normal half; non-finite rows keep their Inf / NaN bit patterns (integer tests only; fast-math safe).
//
// Variants (all BN = 64, 4 simdgroups, grid (ceil(N / 64), ceil(M / BM)), BM = 16 | 64):
//   * f4g16 : native `half x metal_fp4_e2m1_format -> float` straight from device memory, one 16-column NVFP4 group
//             per NAX run (dynamic K = 16 extents), E4M3 block scale applied per group in the FP32 epilogue.
//   * f4m32 : native `half x metal_fp4_e2m1_format`, K = 32 runs over a zero-masked threadgroup half copy of X
//             ([x_g0 | 0 | x_g1] per row -> two runs isolate the two 16-groups; 2x NAX MACs, static extents).
//   * h16   : exact decode W -> threadgroup half (e2m1 * e4m3 is exact in half), `half x half -> float`.
//   * bf16  : exact decode W -> threadgroup bfloat (e2m1 * e4m3 is exact in bfloat), BF16 X, `bfloat x bfloat`
//             (the dequant-to-bfloat fallback; no half range guard needed, but the FP32 accumulator sees
//             x * e2m1 * e4m3 before gscale, so rows need |x| * 2688 < FP32 max, i.e. |x| < ~1.2e35).
// Buffers (GEMMs): 0 X (half | bfloat) | 1 W u8 | 2 S u8 (E4M3) | 3 Y (BF16 | F32) | 4 rscale F32 [M] | 5 params

#define MG_NAX 1
#include "mg_common.h"

using namespace mpp::tensor_ops;

constant constexpr int kMgBN = int(MG_NAX_BN);
constant constexpr int kMgBK = int(MG_NAX_BK);

// ---------------------------------------------------------------------------------------------------------
// Range guard: BF16 -> half with an exact per-row 2^-e prescale. Grid (M) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void mg_nvfp4_nax_act_half(
    device const ushort*     x      [[buffer(0)]],
    device half*             xh     [[buffer(1)]],
    device float*            rscale [[buffer(2)]],
    constant MgNaxActParams& p      [[buffer(3)]],
    uint                     tg     [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup uint s_max[8];
    const uint r = tg;
    if (r >= p.m) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device half*         hr = xh + ulong(r) * p.h_stride;
    uint mb = 0u;
    for (uint k = tid; k < p.k; k += 256u) {
        mb = max(mb, (uint(xr[k]) << 16) & 0x7FFFFFFFu);
    }
    mb = simd_max(mb);
    if (lane == 0u) {
        s_max[sg] = mb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint amax = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        amax = max(amax, s_max[i]);
    }
    int e = 0;
    if (p.force_exp >= 0) {
        e = min(p.force_exp, 100);
    } else if (amax > MG_HALF_MAX_BITS && amax < 0x7F800000u) {
        e = int(amax >> 23) - 127 - 14;
    }
    const float inv = as_type<float>(uint(127 - e) << 23);  // 2^-e (exact)
    if (tid == 0u) {
        rscale[r] = as_type<float>(uint(127 + e) << 23);    // 2^e  (exact)
    }
    for (uint k = tid; k < p.k; k += 256u) {
        const ushort b = xr[k];
        const uint   a = (uint(b) << 16) & 0x7FFFFFFFu;
        half h;
        if (a >= 0x7F800000u) {
            // Inf -> half Inf, NaN -> half NaN (sign kept), via bits.
            const ushort hs = ushort((uint(b) & 0x8000u) | (a > 0x7F800000u ? 0x7E00u : 0x7C00u));
            h = as_type<half>(hs);
        } else {
            h = half(clamp(mg_bf2f(b) * inv, -65504.0f, 65504.0f));
        }
        hr[k] = h;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Shared epilogue: Y = rb(acc * gscale * rscale[m]) (or FP32).
// ---------------------------------------------------------------------------------------------------------
template <typename CT>
static inline void mg_nax_epilogue(thread CT& ct, device void* y, device const float* rscale,
                                   constant MgNaxGemmParams& p, uint m0, uint n0) {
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
        float v = ct[i] * p.gscale;
        if (p.use_rscale != 0u) {
            v *= rscale[m];
        }
        const ulong yi = ulong(m) * p.y_stride + n;
        if (p.out_f32 != 0u) {
            reinterpret_cast<device float*>(y)[yi] = v;
        } else {
            reinterpret_cast<device ushort*>(y)[yi] = mg_f2bf(v);
        }
    }
}

static inline bool mg_nax_tile(uint2 tg, constant MgNaxGemmParams& p, uint BM, thread uint& m0, thread uint& n0) {
    m0 = tg.y * BM;
    n0 = tg.x * uint(kMgBN);
    return m0 < p.m && n0 < p.n;
}

// ---------------------------------------------------------------------------------------------------------
// f4g16: native half x fp4_e2m1, one NVFP4 group (K = 16) per NAX run, device operands only.
// ---------------------------------------------------------------------------------------------------------
template <int BM>
static inline void mg_nax_f4g16(device half* X, device const uchar* W, device const uchar* S, device void* Y,
                                device const float* rscale, constant MgNaxGemmParams& p, uint2 tg) {
    uint m0, n0;
    if (!mg_nax_tile(tg, p, uint(BM), m0, n0)) {
        return;
    }
    const uint K  = p.k;
    const uint KG = K / 16u;
    const int  mrows = int(min(uint(BM), p.m - m0));
    const int  ncols = int(min(uint(kMgBN), p.n - n0));
    // Static K must be a multiple of 32 for sub-byte operands; K = 16 runs use a dynamic-K descriptor.
    constexpr auto desc = matmul2d_descriptor(BM, kMgBN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tw = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline>;
    auto part = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc  = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    device half*        xb = X + ulong(m0) * p.x_stride;
    device const uchar* wb = W + ulong(n0) * (K / 2u);
    device const uchar* sb = S + ulong(n0) * KG;
    for (uint g = 0u; g < KG; ++g) {
        ta tA(xb + g * 16u, dextents<int, 2>(16, mrows), array<int, 2>{1, int(p.x_stride)});
        tw tW(const_cast<device uchar*>(wb) + g * 8u, dextents<int, 2>(16, ncols), array<int, 2>{1, int(K)});
        op.run(tA, tW, part);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto c = part.get_multidimensional_index(i);
                const uint nn = min(uint(c[0]), uint(ncols - 1));
                acc[i] = fma(part[i], mg_e4m3_to_f32(sb[ulong(nn) * KG + g]), acc[i]);
            }
        }
    }
    mg_nax_epilogue(acc, Y, rscale, p, m0, n0);
}

// ---------------------------------------------------------------------------------------------------------
// f4m32: native half x fp4_e2m1, K = 32 runs against a zero-masked threadgroup copy of X.
//   xs row layout (48 halfs): [x(k0 .. k0 + 15) | 0 x 16 | x(k0 + 16 .. k0 + 31)]
//   A0 = xs[.., 0 .. 31]  -> group 2c only;   A1 = xs[.., 16 .. 47] -> group 2c + 1 only.
// ---------------------------------------------------------------------------------------------------------
template <int BM>
static inline void mg_nax_f4m32(device half* X, device const uchar* W, device const uchar* S, device void* Y,
                                device const float* rscale, constant MgNaxGemmParams& p, uint2 tg,
                                threadgroup half* xs, uint tid) {
    uint m0, n0;
    if (!mg_nax_tile(tg, p, uint(BM), m0, n0)) {
        return;
    }
    const uint K  = p.k;
    const uint KG = K / 16u;
    const uint mrows = min(uint(BM), p.m - m0);
    const int  ncols = int(min(uint(kMgBN), p.n - n0));
    // zero the whole staging area once (middle 16 columns stay zero; rows >= mrows stay zero)
    for (uint u = tid; u < uint(BM) * 48u; u += 128u) {
        xs[u] = half(0.0h);
    }
    constexpr auto desc = matmul2d_descriptor(BM, kMgBN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta = tensor<threadgroup half, extents<int, 32, BM>, tensor_inline>;
    using tw = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline>;
    ta tA0(xs, extents<int, 32, BM>(), array<int, 2>{1, 48});
    ta tA1(xs + 16, extents<int, 32, BM>(), array<int, 2>{1, 48});
    auto p0  = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto p1  = op.template get_destination_cooperative_tensor<ta, tw, float>();
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    device const half*  xb = X + ulong(m0) * p.x_stride;
    device const uchar* wb = W + ulong(n0) * (K / 2u);
    device const uchar* sb = S + ulong(n0) * KG;
    const uint nchunk = K / 32u;
    for (uint c = 0u; c < nchunk; ++c) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // stage BM rows x 32 halfs (4 x uint4 per row)
        for (uint u = tid; u < mrows * 4u; u += 128u) {
            const uint row = u >> 2;
            const uint q   = u & 3u;
            const uint4 v  = *reinterpret_cast<device const uint4*>(xb + ulong(row) * p.x_stride + c * 32u + q * 8u);
            const uint dst = row * 48u + (q < 2u ? q * 8u : 32u + (q - 2u) * 8u);
            *reinterpret_cast<threadgroup uint4*>(xs + dst) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tw tW(const_cast<device uchar*>(wb) + c * 16u, dextents<int, 2>(32, ncols), array<int, 2>{1, int(K)});
        op.run(tA0, tW, p0);
        op.run(tA1, tW, p1);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto cc = acc.get_multidimensional_index(i);
                const uint nn = min(uint(cc[0]), uint(ncols - 1));
                device const uchar* sr = sb + ulong(nn) * KG + 2u * c;
                acc[i] = fma(p1[i], mg_e4m3_to_f32(sr[1]), fma(p0[i], mg_e4m3_to_f32(sr[0]), acc[i]));
            }
        }
    }
    mg_nax_epilogue(acc, Y, rscale, p, m0, n0);
}

// ---------------------------------------------------------------------------------------------------------
// Decode-to-threadgroup paths (h16 / bf16): W tile [BN rows][BK] decoded exactly per K chunk, NAX accumulates
// over K in one cooperative tensor (multiply_accumulate). 128 threads -> 2 NVFP4 groups each per chunk.
// ---------------------------------------------------------------------------------------------------------
template <typename T, bool LUT>
static inline void mg_nax_decode_tile(threadgroup T* wt, device const uchar* W, device const uchar* S, uint K,
                                      uint n0, uint ncols, uint k0, uint tid) {
    const uint KG = K / 16u;
    for (uint u = tid; u < uint(kMgBN) * uint(kMgBK / 16); u += 128u) {
        const uint nr = u / uint(kMgBK / 16);
        const uint gg = u % uint(kMgBK / 16);
        threadgroup T* dst = wt + nr * uint(kMgBK) + gg * 16u;
        if (nr >= ncols) {
            for (uint j = 0u; j < 16u; ++j) {
                dst[j] = T(0.0f);
            }
            continue;
        }
        const ulong n  = ulong(n0 + nr);
        const uint  g  = k0 / 16u + gg;
        const uint2 wv = *reinterpret_cast<device const uint2*>(W + n * (K / 2u) + ulong(g) * 8u);
        const float sc = mg_e4m3_to_f32(S[n * KG + g]);
        if (LUT) {
            float wf[16];
            mg_decode_w16_lut(wv, wf);
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 16u; ++j) {
                dst[j] = T(wf[j] * sc);  // exact in half and bfloat
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 16u; ++j) {
                const uint word = (j < 8u) ? wv.x : wv.y;
                const uint nib  = (word >> ((j & 7u) * 4u)) & 0xFu;
                dst[j] = T(mg_e2m1_to_f32(nib) * sc);  // exact in half and bfloat
            }
        }
    }
}

template <int BM, typename T, bool LUT = false>
static inline void mg_nax_dq(device T* X, device const uchar* W, device const uchar* S, device void* Y,
                             device const float* rscale, constant MgNaxGemmParams& p, uint2 tg,
                             threadgroup T* wt, uint tid) {
    uint m0, n0;
    if (!mg_nax_tile(tg, p, uint(BM), m0, n0)) {
        return;
    }
    const uint K = p.k;
    const int  mrows = int(min(uint(BM), p.m - m0));
    const uint ncols = min(uint(kMgBN), p.n - n0);
    constexpr auto desc = matmul2d_descriptor(BM, kMgBN, kMgBK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using ta = tensor<device T, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup T, extents<int, kMgBK, kMgBN>, tensor_inline>;
    tw tW(wt, extents<int, kMgBK, kMgBN>(), array<int, 2>{1, kMgBK});
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    device T* xb = X + ulong(m0) * p.x_stride;
    for (uint k0 = 0u; k0 < K; k0 += uint(kMgBK)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mg_nax_decode_tile<T, LUT>(wt, W, S, K, n0, ncols, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ta tA(xb + k0, dextents<int, 2>(kMgBK, mrows), array<int, 2>{1, int(p.x_stride)});
        op.run(tA, tW, acc);
    }
    mg_nax_epilogue(acc, Y, rscale, p, m0, n0);
}

// ---------------------------------------------------------------------------------------------------------
// Tile reuse (bf16 LUT path): one threadgroup owns a 64-column N tile and NM * SM rows of M. Each weight tile
// [64][64] is decoded ONCE per K chunk into a double-buffered threadgroup copy and reused by every row block; each
// simdgroup multiplies its own SM x SN sub-tile and keeps its own FP32 accumulator across K. One barrier per chunk:
// buffer (s + 1) & 1 was last read in step s - 1, which the barrier closing that step ordered before this decode.
// ---------------------------------------------------------------------------------------------------------
static inline void mg_nax_decode_w64(threadgroup bfloat* wt, device const uchar* W, device const uchar* S, uint K,
                                     uint n0, uint ncols, uint k0, uint tid, uint nthreads) {
    const uint KG = K / 16u;
    for (uint u = tid; u < uint(kMgBN) * uint(kMgBK / 16); u += nthreads) {
        const uint nr = u / uint(kMgBK / 16);
        const uint gg = u % uint(kMgBK / 16);
        threadgroup bfloat* dst = wt + nr * uint(kMgBK) + gg * 16u;
        if (nr >= ncols) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 16u; ++j) {
                dst[j] = bfloat(0.0f);
            }
            continue;
        }
        const ulong n  = ulong(n0 + nr);
        const uint  g  = k0 / 16u + gg;
        const uint2 wv = *reinterpret_cast<device const uint2*>(W + n * (K / 2u) + ulong(g) * 8u);
        const float sc = mg_e4m3_to_f32(S[n * KG + g]);
        float wf[16];
        mg_decode_w16_lut(wv, wf);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            dst[j] = bfloat(wf[j] * sc);  // exact
        }
    }
}

// Wave 10 ALU decode of the same [64][64] tile (`DYNAMO_NO_MG_W10_NAX_ALU_DB=1` rollback): one `uint4` load is 32
// nibbles = 2 NVFP4 groups of one row (128 units per chunk), no table gather. |e2m1| * 2 is the nibble of
// 0xC8643210 selected by the 3 magnitude bits ({0, 1, 2, 3, 4, 6, 8, 12}); halving and OR-ing the sign bit gives the
// same FP32 bits as kMgE2m1PairLut (nibble 8 -> -0.0f), so the stored BF16 tile is bit-identical to the LUT decode.
static inline void mg_nax_decode_w64_alu(threadgroup bfloat* wt, device const uchar* W, device const uchar* S, uint K,
                                         uint n0, uint ncols, uint k0, uint tid, uint nthreads) {
    const uint KG = K / 16u;
    for (uint u = tid; u < uint(kMgBN) * uint(kMgBK / 32); u += nthreads) {
        const uint nr = u / uint(kMgBK / 32);
        const uint hh = u % uint(kMgBK / 32);
        threadgroup bfloat* dst = wt + nr * uint(kMgBK) + hh * 32u;
        if (nr >= ncols) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 32u; ++j) {
                dst[j] = bfloat(0.0f);
            }
            continue;
        }
        const ulong n  = ulong(n0 + nr);
        const uint  g  = k0 / 16u + 2u * hh;
        const uint4 wv = uint4(*reinterpret_cast<device const packed_uint4*>(W + n * (K / 2u) + ulong(g) * 8u));
        const float s0 = mg_e4m3_to_f32(S[n * KG + g]);
        const float s1 = mg_e4m3_to_f32(S[n * KG + g + 1u]);
        const float4 sc = float4(s0, s0, s1, s1);  // words x, y -> group g; z, w -> group g + 1
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            const uint4  nib = (wv >> (4u * j)) & 0xFu;
            const uint4  mag = (uint4(0xC8643210u) >> ((nib & 7u) << 2u)) & 0xFu;
            const float4 e   = as_type<float4>(as_type<uint4>(float4(mag) * 0.5f) | ((nib & 8u) << 28u));
            const float4 v   = e * sc;
            dst[j]       = bfloat(v.x);  // exact
            dst[8u + j]  = bfloat(v.y);
            dst[16u + j] = bfloat(v.z);
            dst[24u + j] = bfloat(v.w);
        }
    }
}

template <bool ALU>
static inline void mg_nax_decode_w64_sel(threadgroup bfloat* wt, device const uchar* W, device const uchar* S, uint K,
                                         uint n0, uint ncols, uint k0, uint tid, uint nthreads) {
    if (ALU) {
        mg_nax_decode_w64_alu(wt, W, S, K, n0, ncols, k0, tid, nthreads);
    } else {
        mg_nax_decode_w64(wt, W, S, K, n0, ncols, k0, tid, nthreads);
    }
}

template <int SM, int SN, uint NM, bool ALU = false>
static inline void mg_nax_reuse(device bfloat* X, device const uchar* W, device const uchar* S, device void* Y,
                                device const float* rscale, constant MgNaxGemmParams& p, uint2 tg,
                                threadgroup bfloat* wt, uint tid, uint sg) {
    constexpr uint NT   = (uint(kMgBN) / uint(SN)) * NM * 32u;  // threads = simdgroups * 32
    constexpr uint TILE = uint(kMgBN) * uint(kMgBK);
    const uint n0 = tg.x * uint(kMgBN);
    const uint mb = tg.y * NM * uint(SM);
    if (n0 >= p.n || mb >= p.m) {
        return;
    }
    const uint K     = p.k;
    const uint ncols = min(uint(kMgBN), p.n - n0);
    const uint sn0   = (sg % (uint(kMgBN) / uint(SN))) * uint(SN);
    const uint m0    = mb + (sg / (uint(kMgBN) / uint(SN))) * uint(SM);
    const int  mrows = m0 < p.m ? int(min(uint(SM), p.m - m0)) : 0;
    const bool live  = mrows > 0 && sn0 < ncols;

    constexpr auto desc = matmul2d_descriptor(SM, SN, kMgBK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, extents<int, kMgBK, SN>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    device bfloat* xb = X + ulong(live ? m0 : 0u) * p.x_stride;

    mg_nax_decode_w64_sel<ALU>(wt, W, S, K, n0, ncols, 0u, tid, NT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0u;
    for (uint k0 = 0u; k0 < K; k0 += uint(kMgBK), s ^= 1u) {
        if (live) {
            tw tW(wt + s * TILE + sn0 * uint(kMgBK), extents<int, kMgBK, SN>(), array<int, 2>{1, kMgBK});
            ta tA(xb + k0, dextents<int, 2>(kMgBK, mrows), array<int, 2>{1, int(p.x_stride)});
            op.run(tA, tW, acc);
        }
        if (k0 + uint(kMgBK) < K) {
            mg_nax_decode_w64_sel<ALU>(wt + (s ^ 1u) * TILE, W, S, K, n0, ncols, k0 + uint(kMgBK), tid, NT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (live) {
        mg_nax_epilogue(acc, Y, rscale, p, m0, n0 + sn0);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------------------
#define MG_NAX_ARGS(XT)                                               \
    device XT*                x      [[buffer(0)]],                     \
    device const uchar*       w      [[buffer(1)]],                     \
    device const uchar*       s      [[buffer(2)]],                     \
    device void*              y      [[buffer(3)]],                     \
    device const float*       rscale [[buffer(4)]],                     \
    constant MgNaxGemmParams& p      [[buffer(5)]],                     \
    uint2                     tg     [[threadgroup_position_in_grid]],  \
    uint                      tid    [[thread_index_in_threadgroup]]

kernel void mg_nvfp4_nax_f4g16_bm16(MG_NAX_ARGS(half)) {
    (void)tid;
    mg_nax_f4g16<16>(x, w, s, y, rscale, p, tg);
}
kernel void mg_nvfp4_nax_f4g16_bm64(MG_NAX_ARGS(half)) {
    (void)tid;
    mg_nax_f4g16<64>(x, w, s, y, rscale, p, tg);
}
kernel void mg_nvfp4_nax_f4m32_bm16(MG_NAX_ARGS(half)) {
    threadgroup half xs[16 * 48];
    mg_nax_f4m32<16>(x, w, s, y, rscale, p, tg, xs, tid);
}
kernel void mg_nvfp4_nax_f4m32_bm64(MG_NAX_ARGS(half)) {
    threadgroup half xs[64 * 48];
    mg_nax_f4m32<64>(x, w, s, y, rscale, p, tg, xs, tid);
}
kernel void mg_nvfp4_nax_h16_bm16(MG_NAX_ARGS(half)) {
    threadgroup half wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<16, half>(x, w, s, y, rscale, p, tg, wt, tid);
}
kernel void mg_nvfp4_nax_h16_bm64(MG_NAX_ARGS(half)) {
    threadgroup half wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<64, half>(x, w, s, y, rscale, p, tg, wt, tid);
}
kernel void mg_nvfp4_nax_bf16_bm16(MG_NAX_ARGS(bfloat)) {
    threadgroup bfloat wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<16, bfloat>(x, w, s, y, rscale, p, tg, wt, tid);
}
kernel void mg_nvfp4_nax_bf16_bm64(MG_NAX_ARGS(bfloat)) {
    threadgroup bfloat wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<64, bfloat>(x, w, s, y, rscale, p, tg, wt, tid);
}
kernel void mg_nvfp4_nax_bf16_lut_bm16(MG_NAX_ARGS(bfloat)) {
    threadgroup bfloat wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<16, bfloat, true>(x, w, s, y, rscale, p, tg, wt, tid);
}
kernel void mg_nvfp4_nax_bf16_lut_bm64(MG_NAX_ARGS(bfloat)) {
    threadgroup bfloat wt[MG_NAX_BN * MG_NAX_BK];
    mg_nax_dq<64, bfloat, true>(x, w, s, y, rscale, p, tg, wt, tid);
}

// Tile-reuse prefill kernel (m >= 128). Dispatch grid (ceil(n / 64), ceil(m / 128)), 128 threads.
kernel void mg_nvfp4_nax_bf16_lut_reuse_bm128(MG_NAX_ARGS(bfloat), uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat wt[2 * MG_NAX_BN * MG_NAX_BK];
    mg_nax_reuse<32, 64, 4>(x, w, s, y, rscale, p, tg, wt, tid, sg);
}

// Round 2 fused q | k | v | g prompt-pass kernel (`DYNAMO_NO_MG_R2_PF_FUSE=1` rollback). One 256-thread group owns a
// 64-column N tile and 128 rows of M: 8 simdgroups = 4 matrices x 2 row blocks of 64, so the four matrices read the
// same activation rows at the same time. K chunk (64), weight reuse (128 rows) and FP32 accumulation match
// `..._lut_reuse_bm128`. TG memory = 4 x [64 x 64] bfloat = 32 KiB, single-buffered (two barriers per K chunk).
// A matrix with fewer columns than the widest one idles on the out-of-range N tiles.
// Buffers: 0 X | 1..8 (W, S) x 4 | 9..12 Y x 4 | 13 params[4]. Grid (ceil(max n / 64), ceil(m / 128)).
kernel void mg_nvfp4_nax_qkvg_bm128(
    device bfloat*            x   [[buffer(0)]],
    device const uchar*       w0  [[buffer(1)]],
    device const uchar*       s0  [[buffer(2)]],
    device const uchar*       w1  [[buffer(3)]],
    device const uchar*       s1  [[buffer(4)]],
    device const uchar*       w2  [[buffer(5)]],
    device const uchar*       s2  [[buffer(6)]],
    device const uchar*       w3  [[buffer(7)]],
    device const uchar*       s3  [[buffer(8)]],
    device void*              y0  [[buffer(9)]],
    device void*              y1  [[buffer(10)]],
    device void*              y2  [[buffer(11)]],
    device void*              y3  [[buffer(12)]],
    constant MgNaxGemmParams* p   [[buffer(13)]],
    uint2                     tg  [[threadgroup_position_in_grid]],
    uint                      tid [[thread_index_in_threadgroup]],
    uint                      sg  [[simdgroup_index_in_threadgroup]])
{
    constexpr uint TILE = uint(kMgBN) * uint(kMgBK);
    threadgroup bfloat wt[4u * TILE];

    const uint n0 = tg.x * uint(kMgBN);
    const uint m0 = tg.y * 128u + (sg >> 2) * 64u;
    const uint mat = sg & 3u;
    const uint K = p[0].k;
    const int  mrows = m0 < p[0].m ? int(min(64u, p[0].m - m0)) : 0;
    const bool live = mrows > 0 && n0 < p[mat].n;
    const uint nc0 = n0 < p[0].n ? min(uint(kMgBN), p[0].n - n0) : 0u;
    const uint nc1 = n0 < p[1].n ? min(uint(kMgBN), p[1].n - n0) : 0u;
    const uint nc2 = n0 < p[2].n ? min(uint(kMgBN), p[2].n - n0) : 0u;
    const uint nc3 = n0 < p[3].n ? min(uint(kMgBN), p[3].n - n0) : 0u;

    constexpr auto desc = matmul2d_descriptor(64, kMgBN, kMgBK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, extents<int, kMgBK, kMgBN>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    device bfloat* xb = x + ulong(live ? m0 : 0u) * p[0].x_stride;

    for (uint k0 = 0u; k0 < K; k0 += uint(kMgBK)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mg_nax_decode_w64(wt,             w0, s0, K, n0, nc0, k0, tid, 256u);
        mg_nax_decode_w64(wt + TILE,      w1, s1, K, n0, nc1, k0, tid, 256u);
        mg_nax_decode_w64(wt + 2u * TILE, w2, s2, K, n0, nc2, k0, tid, 256u);
        mg_nax_decode_w64(wt + 3u * TILE, w3, s3, K, n0, nc3, k0, tid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            tw tW(wt + mat * TILE, extents<int, kMgBK, kMgBN>(), array<int, 2>{1, kMgBK});
            ta tA(xb + k0, dextents<int, 2>(kMgBK, mrows), array<int, 2>{1, int(p[0].x_stride)});
            op.run(tA, tW, acc);
        }
    }
    if (live) {
        device void* y = mat == 0u ? y0 : (mat == 1u ? y1 : (mat == 2u ? y2 : y3));
        // use_rscale == 0 on this path: the rscale argument is never read.
        mg_nax_epilogue(acc, y, reinterpret_cast<device const float*>(y), p[mat], m0, n0);
    }
}

// Wave 10: the bm128 schedule (double-buffered, one barrier per K chunk) with the ALU weight decode.
kernel void mg_nvfp4_nax_bf16_alu_db_bm128(MG_NAX_ARGS(bfloat), uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat wt[2 * MG_NAX_BN * MG_NAX_BK];
    mg_nax_reuse<32, 64, 4, true>(x, w, s, y, rscale, p, tg, wt, tid, sg);
}

// Wave 9 BM=256 tile-reuse prefill kernel (m >= 256; `DYNAMO_NO_MG_W9_BM256=1` rollback).
// 256 threads = 8 simdgroups x 32x64, wt[2 * 64 * 64] = 16 KiB -> preserves 2 TGs/core while halving W DRAM sweeps!
// Dispatch grid: (ceil(n / 64), ceil(m / 256)) x 256 threads.
kernel void mg_nvfp4_nax_bf16_lut_reuse_bm256(MG_NAX_ARGS(bfloat), uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat wt[2 * MG_NAX_BN * MG_NAX_BK];
    mg_nax_reuse<32, 64, 8>(x, w, s, y, rscale, p, tg, wt, tid, sg);
}

// ---------------------------------------------------------------------------------------------------------
// Wave 9 Fused `gate + up + SwiGLU` NAX prefill kernel (`mg_nvfp4_nax_swiglu_reuse_bm128`):
//   * 256 threads = 8 simdgroups: 4 M-row blocks (4 x 32 = 128 rows) x {gate, up}.
//   * Double-buffered BK = 32: wt_gate[2][64 * 32] + wt_up[2][64 * 32] = 8192 bfloats = 16 KiB (2 TGs/core!).
//   * Threads 0..127 decode 128 NVFP4 groups of W_gate; threads 128..255 decode 128 NVFP4 groups of W_up (1 group/thread).
//   * Epilogue reuses the 16 KiB `wt` buffer (4096 floats = 2 x [32 x 64] per phase) to compute
//     `rb(silu(gate * gscale_gate) * (up * gscale_up))` and write BF16 ONCE, eliminating ws_gate/ws_up DRAM round-trips!
//   * Dispatch grid: (ceil(n / 64), ceil(m / 128)) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
static inline void mg_nax_decode_gate_up_w32(
    threadgroup bfloat* s_buf,
    device const uchar* W_gate,
    device const uchar* S_gate,
    device const uchar* W_up,
    device const uchar* S_up,
    uint                K,
    uint                n0,
    uint                ncols,
    uint                k0,
    uint                tid)
{
    constexpr uint HALF_TILE = 64u * 32u;
    const uint which = tid >> 7;    // 0: gate (threads 0..127), 1: up (threads 128..255)
    const uint u     = tid & 127u;  // 0..127
    const uint nr    = u >> 1;      // 0..63
    const uint gg    = u & 1u;      // 0..1 (cols 0..15 or 16..31)
    threadgroup bfloat* dst = s_buf + which * HALF_TILE + nr * 32u + gg * 16u;
    if (nr >= ncols) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 16u; ++j) {
            dst[j] = bfloat(0.0f);
        }
        return;
    }
    device const uchar* W = (which == 0u) ? W_gate : W_up;
    device const uchar* S = (which == 0u) ? S_gate : S_up;
    const ulong n  = ulong(n0 + nr);
    const uint  KG = K >> 4;
    const uint  g  = (k0 >> 4) + gg;
    const uint2 wv = *reinterpret_cast<device const uint2*>(W + n * (K >> 1) + ulong(g) * 8u);
    const float sc = mg_e4m3_to_f32(S[n * KG + g]);
    float wf[16];
    mg_decode_w16_lut(wv, wf);
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 16u; ++j) {
        dst[j] = bfloat(wf[j] * sc);
    }
}

kernel void mg_nvfp4_nax_swiglu_reuse_bm128(
    device bfloat*                  x      [[buffer(0)]],
    device const uchar*             w_gate [[buffer(1)]],
    device const uchar*             s_gate [[buffer(2)]],
    device const uchar*             w_up   [[buffer(3)]],
    device const uchar*             s_up   [[buffer(4)]],
    device ushort*                  y      [[buffer(5)]],
    constant MgNaxSwigluParams&     p      [[buffer(6)]],
    uint2                           tg     [[threadgroup_position_in_grid]],
    uint                            tid    [[thread_index_in_threadgroup]],
    uint                            sg     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint HALF_TILE = 64u * 32u;   // 2048 bfloats = 4 KiB
    constexpr uint STEP_TILE = 2u * HALF_TILE;
    threadgroup bfloat wt[2u * STEP_TILE];  // 8192 bfloats = 16 KiB

    const uint n0 = tg.x * 64u;
    const uint mb = tg.y * 128u;
    if (n0 >= p.n || mb >= p.m) return;

    const uint K     = p.k;
    const uint ncols = min(64u, p.n - n0);
    const uint m_blk = sg >> 1;      // 0..3
    const uint is_up = sg & 1u;      // 0: gate, 1: up
    const uint m0    = mb + m_blk * 32u;
    const int  mrows = (m0 < p.m) ? int(min(32u, p.m - m0)) : 0;
    const bool live  = mrows > 0;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ta = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tw = tensor<threadgroup bfloat, extents<int, 32, 64>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<ta, tw, float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    device bfloat* xb = x + ulong(live ? m0 : 0u) * p.x_stride;

    mg_nax_decode_gate_up_w32(wt, w_gate, s_gate, w_up, s_up, K, n0, ncols, 0u, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = 0u;
    for (uint k0 = 0u; k0 < K; k0 += 32u, s ^= 1u) {
        if (live) {
            tw tW(wt + s * STEP_TILE + is_up * HALF_TILE, extents<int, 32, 64>(), array<int, 2>{1, 32});
            ta tA(xb + k0, dextents<int, 2>(32, mrows), array<int, 2>{1, int(p.x_stride)});
            op.run(tA, tW, acc);
        }
        if (k0 + 32u < K) {
            mg_nax_decode_gate_up_w32(wt + (s ^ 1u) * STEP_TILE, w_gate, s_gate, w_up, s_up, K, n0, ncols, k0 + 32u, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse `wt` (16 KiB = 8192 ushorts = 4 x [32 x 64] BF16 elements) in ONE single-barrier pass:
    // rounds `gate` and `up` to BF16 (`mg_f2bf`) before `precise::divide(av, 1 + precise::exp(-av)) * bv`
    // to match unfused `nax_gemm -> mg_act(swiglu)` arithmetic exactly!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ushort* tg_gate = reinterpret_cast<threadgroup ushort*>(wt);

    if (is_up == 0u && live) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c   = acc.get_multidimensional_index(i);
            const uint col = uint(c[0]);
            const uint mr  = uint(c[1]);
            tg_gate[(m_blk * 32u + mr) * 64u + col] = mg_f2bf(acc[i] * p.gscale_gate);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up == 1u && live) {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto c   = acc.get_multidimensional_index(i);
            const uint col = uint(c[0]);
            const uint mr  = uint(c[1]);
            const uint n   = n0 + col;
            const uint m   = m0 + mr;
            if (m >= p.m || n >= p.n) continue;
            const float av = mg_bf2f(tg_gate[(m_blk * 32u + mr) * 64u + col]);
            const float bv = mg_bf2f(mg_f2bf(acc[i] * p.gscale_up));
            const float v  = precise::divide(av, 1.0f + precise::exp(-av)) * bv;
            y[ulong(m) * p.y_stride + n] = mg_f2bf(v);
        }
    }
}

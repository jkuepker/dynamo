// shaders/common/dyn_dq_rot.metal — STRICT (-fno-fast-math: no nax/prefill/screen in the file name) DynamoQ input
// rotation (spec §3.2, §3.4):
//
//   x~[r, :] = H_b^⊕(σ ⊙ x[r, :])     UNNORMALIZED (1/b folded into the weights), b in {128, 256}
//
// Kernels: dyn_dq_wht128_rows, dyn_dq_wht256_rows, dyn_dq_wht128_q8_rows (P6Q A8 quantizer, see below).
// One simdgroup per (row, b-block): lane l holds E = b/32 contiguous values, σ applied by sign-bit XOR, register
// stages (strides < E) then simd_shuffle_xor stages (dyn_wht.h) — zero threadgroup memory, zero barriers. Stride
// order 1, 2, 4, ... ascending, each butterfly (lo + hi, lo - hi) => the FP32 sum tree of the CPU loop => 0 ULP.
// Each row is processed independently with identical code => rows-exact for any R.
//
// sign_mode: 0 none | 1 SIGN_BITS u32 buffer (bit (k & 31) of word k >> 5, k = input column) | 2 seeded
// (σ_k = splitmix64(sign_seed + k) >> 63 ? -1 : +1).
// Output: FP32 x~ (decode GEMV input, default) or BF16 rA(x~) (DQ_ROT_OUT_BF16: device-direct NAX A operand).
//
// Buffers: 0 x (BF16 | FP32 [rows, x_stride]) | 1 sign bits u32 (any valid buffer if sign_mode != 1)
//          2 x~ (FP32 | BF16 [rows, out_stride]) | 3 DqRotParams.  Grid: ceil(rows * cols / b / 8) x 256 threads.

#include "dyn_dq.h"

template <uint B>
static inline void dq_wht_rows(device const void* x, device const uint* sign_bits, device void* xt,
                               constant DqRotParams& p, uint tg, uint sg, uint lane) {
    constexpr uint E = B / 32u;
    const uint nblk = p.cols / B;
    const uint idx = tg * 8u + sg;
    if (idx >= p.rows * nblk) {
        return;  // simdgroup-uniform
    }
    const uint r = idx / nblk;
    const uint base = (idx % nblk) * B;
    float v[E];
    dq_wht_load_rotate<B>(v, x, (p.flags & DQ_ROT_IN_F32) != 0u, ulong(r) * ulong(p.x_stride), base, p.sign_mode,
                          sign_bits, dq_seed(p.seed_lo, p.seed_hi), lane);
    const ulong o = ulong(r) * ulong(p.out_stride) + base + E * lane;
    if ((p.flags & DQ_ROT_OUT_BF16) != 0u) {
        device ushort4* yp = reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(xt) + o);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < E / 4u; ++q) {
            yp[q] = ushort4(dq_f2bf(v[4u * q]), dq_f2bf(v[4u * q + 1u]), dq_f2bf(v[4u * q + 2u]),
                            dq_f2bf(v[4u * q + 3u]));
        }
    } else {
        device float4* yp = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(xt) + o);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < E / 4u; ++q) {
            yp[q] = float4(v[4u * q], v[4u * q + 1u], v[4u * q + 2u], v[4u * q + 3u]);
        }
    }
}

kernel void dyn_dq_wht128_rows(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                               device void* xt [[buffer(2)]], constant DqRotParams& p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    dq_wht_rows<128u>(x, sign_bits, xt, p, tg, sg, lane);
}

// P6Q A8 activation quantizer (STRICT twin of dyn_dq_wht128_i8s_prefill; same buffers / DqRotParams):
//   x~ = H_128(σ ⊙ x) per 128-block b of row r (unnormalized, the CPU sum tree => 0 ULP),
//   s_x[r, b] = max|x~| / 127 (IEEE FP32 division), q[r, k] = clamp(rint(x~ / s_x), -127, 127) (0 when s_x == 0).
// IEEE-strict division + RNE => q and s_x are bit-identical to the CPU reference (the FAST prefill kernel may flip ties).
// Each simdgroup owns NB consecutive (row, block) items and issues all their loads before the butterflies (MLP).
// Buffers: 0 x (BF16 | FP32 [rows, x_stride]) | 1 sign bits | 2 q (char [rows, out_stride]) | 3 s_x (FP32 [rows, cols/128])
//          4 DqRotParams.  Grid: ceil(rows * cols / 128 / (8 * DQ_Q8_NB)) x 256 threads.
#define DQ_Q8_NB 1u
// q = rint(RN(v / s)) without a per-element IEEE division: r = RN(1 / s) (one IEEE division per lane), q0 = RN(v r),
// then two Markstein steps q' = RN(q + RN(v - q s) r) (fma): the first makes the estimate faithful, the second returns the
// correctly rounded quotient (Markstein's theorem needs a faithful q and RN(1 / s); RN(v r) alone is not guaranteed
// faithful). Only the sign of a zero quotient can differ from IEEE (irrelevant: char(rint(+-0)) = 0). Verified against
// the IEEE quotient on the host (92M pairs incl. near-ties and tiny s) and bit-exact vs CPU in test_kernels_dq.
// Blocks with s < 2^-100 (1 / s near overflow, subnormal residuals) run it on (v 2^64, s 2^64): the same exact quotient.
// Measured (bench_p6q paired ABBA): per-element IEEE division 1.08-1.16x slower than the 1-step division-free quotient
// (#18918); NB = 2 items per simdgroup 1.02-1.15x slower than NB = 1 (#18918), NB = 4 1.18-1.38x slower than NB = 2
// (#18906).
static inline float dq_q8_quot(float v, float s, float r) {
    const float q0 = v * r;
    const float q1 = fma(fma(-q0, s, v), r, q0);
    return fma(fma(-q1, s, v), r, q1);
}
template <uint NB>
static inline void dq_wht128_q8(device const void* x, device const uint* sign_bits, device char* q, device float* s_x,
                                constant DqRotParams& p, uint tg, uint sg, uint lane) {
    const uint nblk = p.cols / 128u;
    const uint total = p.rows * nblk;
    const uint i0 = (tg * 8u + sg) * NB;
    if (i0 >= total) {
        return;  // simdgroup-uniform
    }
    const bool x_f32 = (p.flags & DQ_ROT_IN_F32) != 0u;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    uint r[NB], k0[NB];
    float v[NB][4];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NB; ++j) {
        const uint i = min(i0 + j, total - 1u);  // tail items recompute the last one (stores are guarded)
        r[j] = i / nblk;
        k0[j] = (i - r[j] * nblk) * 128u + 4u * lane;
    }
    if (x_f32) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NB; ++j) {
            const float4 a = *reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(x) +
                                                                     ulong(r[j]) * ulong(p.x_stride) + k0[j]);
            v[j][0] = a.x;
            v[j][1] = a.y;
            v[j][2] = a.z;
            v[j][3] = a.w;
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NB; ++j) {
            const ushort4 a = *reinterpret_cast<device const ushort4*>(reinterpret_cast<device const ushort*>(x) +
                                                                       ulong(r[j]) * ulong(p.x_stride) + k0[j]);
            v[j][0] = dq_bf16_to_f32(a.x);
            v[j][1] = dq_bf16_to_f32(a.y);
            v[j][2] = dq_bf16_to_f32(a.z);
            v[j][3] = dq_bf16_to_f32(a.w);
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NB; ++j) {
        const uint sb = dq_lane_signs<4u>(p.sign_mode, sign_bits, seed, k0[j]);
        _Pragma("clang loop unroll(full)")
        for (uint e = 0u; e < 4u; ++e) {
            v[j][e] = dq_sign_apply(v[j][e], (sb >> e) & 1u);
        }
        dyn_wht_sg<128u, false>(v[j], lane);
    }
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < NB; ++j) {
        const float amax = simd_max(max(max(fabs(v[j][0]), fabs(v[j][1])), max(fabs(v[j][2]), fabs(v[j][3]))));
        const float s = amax / 127.0f;
        // Tiny s: v / s == (v 2^64) / (s 2^64) exactly (power-of-two scaling is exact), which keeps 1 / s finite and the
        // Markstein residuals normal.
        const float k = s < 0x1p-100f ? 0x1p64f : 1.0f;
        const float ss = s * k;
        const float rs = s > 0.0f ? 1.0f / ss : 0.0f;
        char o[4];
        _Pragma("clang loop unroll(full)")
        for (uint e = 0u; e < 4u; ++e) {
            o[e] = s > 0.0f ? char(clamp(rint(dq_q8_quot(v[j][e] * k, ss, rs)), -127.0f, 127.0f)) : char(0);
        }
        if (i0 + j < total) {
            *reinterpret_cast<device char4*>(q + ulong(r[j]) * ulong(p.out_stride) + k0[j]) = char4(o[0], o[1], o[2], o[3]);
            if (lane == 0u) {
                s_x[ulong(r[j]) * ulong(nblk) + (k0[j] >> 7)] = s;
            }
        }
    }
}

kernel void dyn_dq_wht128_q8_rows(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                                  device char* q [[buffer(2)]], device float* s_x [[buffer(3)]],
                                  constant DqRotParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    dq_wht128_q8<DQ_Q8_NB>(x, sign_bits, q, s_x, p, tg, sg, lane);
}


kernel void dyn_dq_wht256_rows(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                               device void* xt [[buffer(2)]], constant DqRotParams& p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    dq_wht_rows<256u>(x, sign_bits, xt, p, tg, sg, lane);
}

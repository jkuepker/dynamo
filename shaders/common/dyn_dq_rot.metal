// shaders/common/dyn_dq_rot.metal — STRICT (-fno-fast-math: no nax/prefill/screen in the file name) DynamoQ input
// rotation (spec §3.2, §3.4):
//
//   x~[r, :] = H_b^⊕(σ ⊙ x[r, :])     UNNORMALIZED (1/b folded into the weights), b in {128, 256}
//
// Kernels: dyn_dq_wht128_rows, dyn_dq_wht256_rows.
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

kernel void dyn_dq_wht256_rows(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                               device void* xt [[buffer(2)]], constant DqRotParams& p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    dq_wht_rows<256u>(x, sign_bits, xt, p, tg, sg, lane);
}

// shaders/common/dyn_dq_gemm_nax_a8.metal — FAST (-ffast-math: "nax"/"prefill" in the names), metal4.0. Opt-in A8
// prefill route (DYNAMO_P6_A8_PREFILL=1; spec §1.6, §3.2, §3.4). Lossy (activation quantization) => FAST-only,
// prefill rows M >= 64 only, never decode / verify / lm_head; salted "P6A8".
//
//   dyn_dq_wht128_i8s_prefill : x~ = H_128(σ ⊙ x) (register WHT, unnormalized) per 128-block b of row m:
//                               s_x[m, b] = max|x~| / 127 (FP32; 0 => q = 0),
//                               q[m, k]   = clamp(rne(x~ / s_x), -127, 127) (int8, -128 never produced)
//   dyn_dq_gemm_nax_a8_{i8,i4}: int8_t x {int8_t, int4b_format} -> int32 per K-chunk (tilek = G <= 128 => one s_x and
//                               one s[n, g] per chunk; |acc32| <= 127 * 128 * 128 < 2^22, exact), FP32 epilogue
//                               y += (s_x[m, ⌊g·G/128⌋] · s[n, g]) · float(acc32_g), g ascending.
//   (dyn_dq_gemm_nax_a8_i2 lives in dyn_dq_gemm_nax_i2.metal, metal4.1.)
//
// Buffers (prefill): 0 x (BF16 | FP32 via DQ_ROT_IN_F32) | 1 sign bits | 2 q (char [rows, out_stride])
//                    3 s_x (FP32 [rows, cols/128]) | 4 DqRotParams.  Grid ceil(rows * cols / 128 / 8) x 256.
// Buffers (gemm):    0 w | 1 s | 2 q (int8 [M, x_stride]) | 3 s_x | 4 y | 5 DqNaxParams.
//                    Grid (ceil(N/128), ceil(M/64)) x 128.

#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"

kernel void dyn_dq_wht128_i8s_prefill(device const void* x [[buffer(0)]], device const uint* sign_bits [[buffer(1)]],
                                      device char* q [[buffer(2)]], device float* s_x [[buffer(3)]],
                                      constant DqRotParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint nblk = p.cols / 128u;
    const uint idx = tg * 8u + sg;
    if (idx >= p.rows * nblk) {
        return;  // simdgroup-uniform
    }
    const uint r = idx / nblk;
    const uint b = idx % nblk;
    float v[4];
    dq_wht_load_rotate<128u>(v, x, (p.flags & DQ_ROT_IN_F32) != 0u, ulong(r) * ulong(p.x_stride), b * 128u,
                             p.sign_mode, sign_bits, dq_seed(p.seed_lo, p.seed_hi), lane);
    const float amax = simd_max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))));
    const float s = amax / 127.0f;
    char o[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        o[i] = s > 0.0f ? char(clamp(rint(v[i] / s), -127.0f, 127.0f)) : char(0);
    }
    *reinterpret_cast<device char4*>(q + ulong(r) * ulong(p.out_stride) + b * 128u + 4u * lane) =
        char4(o[0], o[1], o[2], o[3]);
    if (lane == 0u) {
        s_x[ulong(r) * ulong(nblk) + b] = s;
    }
}

#define DQ_NAX_A8_KERNEL(SUF, TB)                                                                                   \
    kernel void dyn_dq_gemm_nax_a8_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]], \
                                         device const char* q [[buffer(2)]], device const float* s_x [[buffer(3)]], \
                                         device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],           \
                                         device const ushort* hc_inj [[buffer(6)]],                                 \
                                         constant DqNaxParams& p [[buffer(7)]],                                     \
                                         uint2 tg [[threadgroup_position_in_grid]]) {                              \
        dq_nax_gemm_a8_dispatch<TB>(w, s, q, s_x, y, hc_x, hc_inj, p, tg);                                          \
    }

DQ_NAX_A8_KERNEL(i8, int8_t)
DQ_NAX_A8_KERNEL(i4, int4b_format)

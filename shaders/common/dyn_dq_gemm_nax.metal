// shaders/common/dyn_dq_gemm_nax.metal — FAST (-ffast-math: "nax" in the file name), metal4.0. DynamoQ prefill
// GEMM on the native NAX operands (spec §1.1 N-OP-2/4, §1.5 C1, §3.2, §3.4):
//
//   y[m, n] = Σ_{g ascending} s[n, g] · Σ_{k∈g} rA(x~[m, k]) · q[n, k]      (bfloat x {int8_t, int4b_format} -> float)
//
// Kernels: dyn_dq_gemm_nax_i8, dyn_dq_gemm_nax_i4 (int2b lives in dyn_dq_gemm_nax_i2.metal, metal4.1).
// B = the DynamoQ weight [N, K] consumed IN PLACE from device memory (kLayoutNaxNativePacked, NT, tilek = G) — zero
// weight threadgroup staging, zero dequant. Every bfloat x int product is exact in FP32; only the per-chunk
// K-reduction order is implementation-defined => FAST tier (prefill / batched M > 8 only, never rows-exact).
// A operand (params.amode):
//   DQ_A_BF16  : pre-rotated BF16 x~ straight from device (dyn_dq_wht128_rows with DQ_ROT_OUT_BF16) — no staging
//   DQ_A_F32   : pre-rotated FP32 x~ (dyn_dq_wht{128,256}_rows), staged as rA(x~) into threadgroup memory
//   DQ_A_FUSED : unrotated BF16 x; register WHT-128 (+σ: SIGN_BITS | seeded) fused into the A-tile staging
//                (rollback: DYNAMO_NO_P6C_DQ_FUSED_WHT=1 => standalone pre-pass + DQ_A_BF16)
// Accumulate FP32, store BF16 (default) | FP32 (DQ_MODE_OUT_F32) | Residual. No `half` anywhere => no 65504 hazard.
//
// Buffers: 0 w (uchar) | 1 s (ushort [N, K/G]) | 2 x (A source) | 3 sign bits (u32; fused + sign_mode 1)
//          4 y | 5 DqNaxParams. threadgroup(0): 64 x 128 bfloat staging (16 KiB) for DQ_A_F32 / DQ_A_FUSED.
// Grid (ceil(N/128), ceil(M/64)) x 128 threads. K % G == 0 (and K % 128 == 0 for staged A modes).

#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"

#define DQ_NAX_BF_KERNEL(SUF, TB)                                                                                   \
    kernel void dyn_dq_gemm_nax_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],  \
                                      device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]], \
                                      device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],             \
                                      device const ushort* hc_inj [[buffer(6)]],                                   \
                                      constant DqNaxParams& p [[buffer(7)]],                                       \
                                      threadgroup bfloat* stage [[threadgroup(0)]],                                \
                                      uint2 tg [[threadgroup_position_in_grid]],                                   \
                                      uint sg [[simdgroup_index_in_threadgroup]],                                  \
                                      uint lane [[thread_index_in_simdgroup]]) {                                   \
        threadgroup float tg_s0[DQ_NAX_BN];                                                                        \
        threadgroup float tg_s1[DQ_NAX_BN];                                                                        \
        dq_nax_gemm_bf_dispatch<TB>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, tg_s0, tg_s1);    \
    }

DQ_NAX_BF_KERNEL(i8, int8_t)
DQ_NAX_BF_KERNEL(i4, int4b_format)

// P6F small-M tile (BM = 16 x BN = 64) for batched decode M <= 16 (DYNAMO_NO_P6F_DQ_NAX_BM16=1 rolls back to 64 x 64).
// Same buffers / epilogue / numerics as above; only the output tile (and the A staging rows per simdgroup) shrink.
#define DQ_NAX_BM16_KERNEL(SUF, TB)                                                                                 \
    kernel void dyn_dq_gemm_nax_bm16_##SUF(                                                                         \
        device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],                                  \
        device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]],                             \
        device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]], device const ushort* hc_inj [[buffer(6)]], \
        constant DqNaxParams& p [[buffer(7)]], threadgroup bfloat* stage [[threadgroup(0)]],                        \
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                      \
        uint lane [[thread_index_in_simdgroup]]) {                                                                  \
        threadgroup float tg_s0[DQ_NAX_BN];                                                                         \
        threadgroup float tg_s1[DQ_NAX_BN];                                                                         \
        dq_nax_gemm_bf_dispatch<TB, 16u>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, tg_s0, tg_s1);  \
    }

DQ_NAX_BM16_KERNEL(i8, int8_t)
DQ_NAX_BM16_KERNEL(i4, int4b_format)

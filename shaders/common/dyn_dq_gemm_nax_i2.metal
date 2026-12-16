// shaders/common/dyn_dq_gemm_nax_i2.metal — FAST (-ffast-math: "nax" in the file name) 2-bit DynamoQ NAX GEMMs
// (spec §1.1 N-OP-6 / N-OP-13, §1.5 C6, §3.4):
//   dyn_dq_gemm_nax_i2          bfloat x int2b_format -> float   (same A modes / epilogue as dyn_dq_gemm_nax.metal)
//   dyn_dq_gemm_nax_a8_i2       int8_t x int2b_format -> int32   (A8; same contract as dyn_dq_gemm_nax_a8_{i8,i4})
//   dyn_dq_gemm_nax_a8_bm16_i2  P6R 16 x 64 A8 tile (M <= 16; rows bitwise == the 64 x 64 P6R rows)
//   dyn_dq_gemm_nax_a8_bm16_sk_i2  P6R split-K 16 x 64 A8 tile (DqNaxParams::pad0 = S; FP32 partials + dyn_dq_gemv_reduce)
//
// P6R (DYNAMO_NO_P6R_I2_A8=1 rolls back): dyn_dq_gemm_nax_a8_i2 runs the P6Q 64 x 64 A8 tile (hoisted float4 epilogue,
// 16-bit s table in 16-group windows + s_x from device => <= 2 KiB TG, compile-time KG, L2 swizzle, cooperative BF16 store;
// bitwise == the legacy tile). DQ_MODE_NO_P6Q_A8 (host: DYNAMO_NO_P6R_I2_A8=1 or DYNAMO_NO_P6Q_A8_NAX=1) runs the legacy
// tile in the same kernel. threadgroup(0) >= dq_nax_a8_tg_bytes(BM, KG, G) (host: dq_kernels.hpp).
//
// int2b_format exists only at -std=metal4.1 (`__HAVE_INT2B_FORMAT_TYPE__`); this TU is listed in
// DYNAMO_METAL_STD_41_SOURCES (cmake/Metal4.cmake). Every 2-bit kernel body is wrapped in the guard so a
// -std=metal4.0 compile of the same file is a clean empty TU (the host then reports the kernels as unavailable and
// routes INT2 prefill through the STRICT GEMV, like DYNAMO_NO_P6C_DQ_I2_NAX=1).
// Buffers / grid: identical to dyn_dq_gemm_nax.metal (bf) and dyn_dq_gemm_nax_a8.metal (a8).

#if defined(__HAVE_INT2B_FORMAT_TYPE__)
#define DYN_DQ_NAX_CORE 1
#include "dyn_dq.h"

kernel void dyn_dq_gemm_nax_i2(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],
                               device const void* x [[buffer(2)]], device const uint* sign_bits [[buffer(3)]],
                               device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],
                               device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],
                               threadgroup bfloat* stage [[threadgroup(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float tg_s0[DQ_NAX_BN];
    alignas(16) threadgroup float tg_s1[DQ_NAX_BN];
    dq_nax_gemm_bf_dispatch<int2b_format>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane, stage, tg_s0, tg_s1);
}

// A8 kernels (same buffers / threadgroup(0) contract as DQ_NAX_A8_KERNEL in dyn_dq_gemm_nax_a8.metal).
#define DQ_NAX_A8_I2_KERNEL(SUF, BMT, VAR, SPLIT)                                                                   \
    kernel void dyn_dq_gemm_nax_a8_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]], \
                     device const char* q [[buffer(2)]], device const float* s_x [[buffer(3)]],                     \
                     device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],                               \
                     device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],               \
                     threadgroup float* stage [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],        \
                     uint tid [[thread_index_in_threadgroup]]) {                                                    \
        dq_nax_gemm_a8_p6q_dispatch<int2b_format, BMT, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, tg, tid,       \
                                                                   stage);                                         \
    }

// 64 x 64 (P6R = the P6Q tile; DQ_MODE_NO_P6Q_A8 => legacy tile).
DQ_NAX_A8_I2_KERNEL(i2, 64u, DQ_A8V_W16 | DQ_A8V_SXD, false)
// 16 x 64 (s + s_x TG tables, hoist16 epilogue) and its split-K twin.
DQ_NAX_A8_I2_KERNEL(bm16_i2, 16u, 0u, false)
DQ_NAX_A8_I2_KERNEL(bm16_sk_i2, 16u, 0u, true)

// P6R test probe: hoist decisions of the 64 x 64 / 16 x 64 A8 epilogues for int8 x int2b (dq_a8_hoist_probe).
DQ_A8_HOIST_PROBE(i2, int2b_format)
#else
#include <metal_stdlib>
#endif

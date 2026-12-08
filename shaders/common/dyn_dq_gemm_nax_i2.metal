// shaders/common/dyn_dq_gemm_nax_i2.metal — FAST (-ffast-math: "nax" in the file name) 2-bit DynamoQ NAX GEMMs
// (spec §1.1 N-OP-6 / N-OP-13, §1.5 C6, §3.4):
//   dyn_dq_gemm_nax_i2     bfloat x int2b_format -> float   (same A modes / epilogue as dyn_dq_gemm_nax.metal)
//   dyn_dq_gemm_nax_a8_i2  int8_t x int2b_format -> int32   (opt-in A8 prefill, same contract as dyn_dq_gemm_nax_a8)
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

kernel void dyn_dq_gemm_nax_a8_i2(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],
                                  device const char* q [[buffer(2)]], device const float* s_x [[buffer(3)]],
                                  device void* y [[buffer(4)]], device ushort* hc_x [[buffer(5)]],
                                  device const ushort* hc_inj [[buffer(6)]], constant DqNaxParams& p [[buffer(7)]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
    dq_nax_gemm_a8_dispatch<int2b_format>(w, s, q, s_x, y, hc_x, hc_inj, p, tg);
}
#else
#include <metal_stdlib>
#endif

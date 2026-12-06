// shaders/common/dyn_nax_probe.metal — FAST (-ffast-math: "nax" in the file name), metal4.0. Port of the Phase A
// (#105, tools/bench/nax_int_bench.metal) NAX silicon probe for the 8-bit / 4-bit operand families:
//   C[M, N] = A[M, K] . B[N, K]^T   (NT: B row-major [N, K], sub-byte B packed along K), 64 x 64 x 4 tiles.
// A one-hot A (A[m, k] = δ(k, k_m)) reads every packed B element back through the NAX, which pins the silicon
// bit-packing order (spec §1.2: LSB-first, two's complement => DynamoQMeta::pack_order == 0). The 2-bit families
// live in dyn_nax_probe_i2.metal (metal4.1 only).
// Buffers: 0 A | 1 B | 2 C (float for bfloat A, int32 for int8 A) | 3 DynNaxProbeParams. Grid (ceil(N/64), ceil(M/64)) x 128.

#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

#define DYN_NAX_PROBE_KERNEL(SUF, TA, TB, TC)                                                                       \
    kernel void dyn_nax_probe_##SUF(device void* a [[buffer(0)]], device void* b [[buffer(1)]],                    \
                                    device void* c [[buffer(2)]], constant DynNaxProbeParams& p [[buffer(3)]],     \
                                    uint2 tg [[threadgroup_position_in_grid]]) {                                   \
        dyn_nax_probe_gemm<TA, TB, TC>(a, b, c, p, tg);                                                             \
    }

DYN_NAX_PROBE_KERNEL(bf_i8, bfloat, int8_t, float)
DYN_NAX_PROBE_KERNEL(bf_u8, bfloat, uint8_t, float)
DYN_NAX_PROBE_KERNEL(bf_i4, bfloat, int4b_format, float)
DYN_NAX_PROBE_KERNEL(bf_u4, bfloat, uint4b_format, float)
DYN_NAX_PROBE_KERNEL(i8_i8, int8_t, int8_t, int32_t)
DYN_NAX_PROBE_KERNEL(i8_i4, int8_t, int4b_format, int32_t)

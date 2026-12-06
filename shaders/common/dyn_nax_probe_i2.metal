// shaders/common/dyn_nax_probe_i2.metal — FAST (-ffast-math: "nax" in the file name) 2-bit NAX silicon probe
// (port of #105): bfloat x int2b_format / uint2b_format -> float and int8 x int2b_format -> int32 (spec §1, C6).
//
// int2b_format / uint2b_format exist only at -std=metal4.1 (`__HAVE_INT2B_FORMAT_TYPE__`). Every 2-bit kernel is
// wrapped in the guard, so the default -std=metal4.0 build compiles this TU cleanly as an empty kernel set (the host
// reports the probes as unavailable => SKIP). The coordinator enables them by listing this file in
// DYNAMO_METAL_STD_41_SOURCES (cmake/Metal4.cmake). Same buffers / grid as dyn_nax_probe.metal.

#if defined(__HAVE_INT2B_FORMAT_TYPE__)
#define DYN_FITQ_NAX_CORE 1
#include "dyn_fitq.h"

#define DYN_NAX_PROBE_I2_KERNEL(SUF, TA, TB, TC)                                                                    \
    kernel void dyn_nax_probe_##SUF(device void* a [[buffer(0)]], device void* b [[buffer(1)]],                    \
                                    device void* c [[buffer(2)]], constant DynNaxProbeParams& p [[buffer(3)]],     \
                                    uint2 tg [[threadgroup_position_in_grid]]) {                                   \
        dyn_nax_probe_gemm<TA, TB, TC>(a, b, c, p, tg);                                                             \
    }

DYN_NAX_PROBE_I2_KERNEL(bf_i2, bfloat, int2b_format, float)
DYN_NAX_PROBE_I2_KERNEL(bf_u2, bfloat, uint2b_format, float)
DYN_NAX_PROBE_I2_KERNEL(i8_i2, int8_t, int2b_format, int32_t)
#else
#include <metal_stdlib>
#endif

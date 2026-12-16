// shaders/qwen4/qw4_dq_moe_prefill_nax_i2.metal — FAST (-ffast-math: "prefill" + "nax" in filename), -std=metal4.1.
// Uniform-INT2 grouped NAX MoE prefill (`bfloat x int2b_format -> float`):
//   qw4_dq_moe_nax_gate_up_gather_bm16_p6p_i2
//   qw4_dq_moe_nax_down_bm32_bn128_p6p_i2
//
// `int2b_format` requires `-std=metal4.1` (`__HAVE_INT2B_FORMAT_TYPE__`), configured via
// DYNAMO_METAL_STD_41_SOURCES in cmake/Metal4.cmake. Every math/tile helper is shared via qw4_dq_moe_p6p.h
// with qw4_dq_moe_prefill_nax.metal (`-std=metal4.0`, {i8, i4}).

#if defined(__HAVE_INT2B_FORMAT_TYPE__)
#define DYN_DQ_NAX_CORE 1
#include "qw4_dq_moe_p6p.h"

kernel void qw4_dq_moe_nax_gate_up_gather_bm16_p6p_i2(
    device const Qw4DqExpertRef* refs [[buffer(0)]], device const ushort* xt [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],
    device ushort* hs [[buffer(4)]], device const uint* sign_bits [[buffer(5)]],
    constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort4 st_h4[QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 4u)];
    threadgroup uint4 st_x16[2u * QW4_DQ_NAX_GU_BM_16 * (QW4_DQ_NAX_GU_BN / 8u)];
    threadgroup uint4 tbq[QW4_DQ_P6P_GU_TAB_KG * QW4_DQ_NAX_GU_BN / 8u];
    const uint4 t = tiles[tg.x];
    device const Qw4DqExpertRef& ref = refs[t.x];
    if (t.z == 0u || t.y >= p.n_assign || ref.bits_gu != 2u || ref.group_gu != 128u) {
        return;
    }
    const uint mrows = min(min(t.z, QW4_DQ_NAX_GU_BM_16), p.n_assign - t.y);
    qw4_dq_p6p_gu16_run<int2b_format>(ref, xt, sorted, hs, sign_bits, p, t.y, mrows, tg.y * QW4_DQ_NAX_GU_BN, tid,
                                      reinterpret_cast<threadgroup ushort*>(st_h4), st_x16, tbq);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qw4_dq_moe_nax_down_bm32_bn128_p6p_i2(
    device const Qw4DqExpertRef* refs [[buffer(0)]], device const bfloat* hs [[buffer(1)]],
    device const uint4* tiles [[buffer(2)]], device const uint* sorted [[buffer(3)]],
    device const ushort* wts [[buffer(4)]], device ushort* ys [[buffer(5)]],
    constant Qw4DqMoeNaxParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_wt[QW4_DQ_NAX_DN_BM];
    threadgroup uint4 tbq[QW4_DQ_P6P_DN_TAB_KG * QW4_DQ_NAX_DN_BN_128 / 8u];
    const uint4 t = tiles[tg.x];
    if (t.z == 0u || t.y >= p.n_assign || t.x >= p.n_experts) {
        return;
    }
    device const Qw4DqExpertRef& ref = refs[t.x];
    const uint n0 = tg.y * QW4_DQ_NAX_DN_BN_128;
    if (n0 + QW4_DQ_NAX_DN_BN_128 > p.d_model || ref.bits_dn != 2u || ref.group_dn != 128u) {
        return;
    }
    const uint mrows = min(min(t.z, QW4_DQ_NAX_DN_BM), p.n_assign - t.y);
    qw4_dq_p6p_dn32_run<int2b_format>(ref, hs, sorted, wts, ys, p, t.y, mrows, n0, tid, tg_wt, tbq);
}
#else
#include <metal_stdlib>
#endif

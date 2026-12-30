// shaders/nemochonk/nc_draft_head.metal — INT4 (group 32, symmetric) copy of `lm_head` for MTP drafting only.
// The target model's logits never use it, so it can change draft acceptance but not emitted tokens.
//
// Block layout for row n, block b of 32 weights: 16 bytes of nibbles (element i in bits 4 * (i % 8) of word
// i / 8, two's complement) and one BF16 scale.

#include "nc_common.h"

// Builds the INT4 copy from BF16 `output` on the GPU at load time. Grid: (n) x 256 threads
kernel void nc_draft_head_quantize(
    device const ushort*   w      [[buffer(0)]],
    device uint4*          blocks [[buffer(1)]],
    device ushort*         scales [[buffer(2)]],
    constant NcGemvParams& p      [[buffer(3)]],
    uint                   tg     [[threadgroup_position_in_grid]],
    uint                   tid    [[thread_index_in_threadgroup]])
{
    if (tg >= p.n) return;
    const uint nb = p.k >> 5;
    for (uint b = tid; b < nb; b += 256u) {
        device const ushort* src = w + ulong(tg) * p.k + b * 32u;
        float amax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) amax = max(amax, fabs(nc_bf2f(src[i])));
        const ushort sb  = nc_f2bf(amax / 7.0f);
        const float  sc  = nc_bf2f(sb);
        const float  inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        uint4 q = uint4(0u);
        for (uint i = 0u; i < 32u; ++i) {
            const int v = clamp(int(rint(nc_bf2f(src[i]) * inv)), -8, 7);
            q[i >> 3] |= (uint(v) & 0xFu) << ((i & 7u) * 4u);
        }
        const ulong dst = ulong(tg) * nb + b;
        blocks[dst] = q;
        scales[dst] = sb;
    }
}

// Wave 9 (`DYNAMO_NO_NC_W9_FP8_DRAFT_HEAD=1` rollback): builds the INT4-g32 draft head directly from per-row
// FP8 E4M3 `output` (`e4m3(w) * row_scale[row] -> INT4-g32`) when `trunk_fp8` is ON. Grid: (n) x 256 threads
kernel void nc_draft_head_quantize_fp8(
    device const uchar*    w         [[buffer(0)]],
    device const float*    row_scale [[buffer(1)]],
    device uint4*          blocks    [[buffer(2)]],
    device ushort*         scales    [[buffer(3)]],
    constant NcGemvParams& p         [[buffer(4)]],
    uint                   tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]])
{
    if (tg >= p.n) return;
    const float rsc_raw = row_scale[tg];
    const float rsc = (isfinite(rsc_raw) && rsc_raw > 0.0f) ? rsc_raw : 0.0f;
    const uint  nb  = p.k >> 5;
    for (uint b = tid; b < nb; b += 256u) {
        device const uchar* src = w + ulong(tg) * p.k + b * 32u;
        float wf[32];
        float amax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const float val = nc_e4m3_to_f32_fast(src[i]) * rsc;
            wf[i] = isfinite(val) ? val : 0.0f;
            amax  = max(amax, fabs(wf[i]));
        }
        const ushort sb  = nc_f2bf(amax / 7.0f);
        const float  sc  = nc_bf2f(sb);
        const float  inv = (isfinite(sc) && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint4 q = uint4(0u);
        for (uint i = 0u; i < 32u; ++i) {
            const int v = clamp(int(rint(wf[i] * inv)), -8, 7);
            q[i >> 3] |= (uint(v) & 0xFu) << ((i & 7u) * 4u);
        }
        const ulong dst = ulong(tg) * nb + b;
        blocks[dst] = q;
        scales[dst] = sb;
    }
}

// F32 draft logits [rows, n]. Grid: (ceil(n / 32), rows) x 256 threads (8 simdgroups x 4 outputs)
kernel void nc_draft_head_gemv(
    device const ushort*   x      [[buffer(0)]],
    device const uint4*    blocks [[buffer(1)]],
    device const ushort*   scales [[buffer(2)]],
    device float*          y      [[buffer(3)]],
    constant NcGemvParams& p      [[buffer(4)]],
    uint2                  tg     [[threadgroup_position_in_grid]],
    uint                   sg     [[simdgroup_index_in_threadgroup]],
    uint                   lane   [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg.x * 8u + sg) * 4u;
    if (n0 >= p.n || tg.y >= p.rows) return;
    const uint nr = min(4u, p.n - n0);
    const uint nb = p.k >> 5;
    device const ushort* xr = x + ulong(tg.y) * p.x_stride;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = lane; b < nb; b += 32u) {
        float4 xf[8];
        for (uint i = 0u; i < 8u; ++i) {
            const uint e = b * 32u + i * 4u;
            xf[i] = float4(nc_bf2f(xr[e]), nc_bf2f(xr[e + 1u]), nc_bf2f(xr[e + 2u]), nc_bf2f(xr[e + 3u]));
        }
        for (uint j = 0u; j < nr; ++j) {
            const ulong bi = ulong(n0 + j) * nb + b;
            const uint4 q  = blocks[bi];
            float s = 0.0f;
            for (uint c = 0u; c < 4u; ++c) {
                const int4 lo = as_type<int4>(uint4(q[c]) << uint4(28u, 24u, 20u, 16u)) >> 28;
                const int4 hi = as_type<int4>(uint4(q[c]) << uint4(12u, 8u, 4u, 0u)) >> 28;
                s += dot(float4(lo), xf[c * 2u]) + dot(float4(hi), xf[c * 2u + 1u]);
            }
            acc[j] = fma(s, nc_bf2f(scales[bi]), acc[j]);
        }
    }
    for (uint j = 0u; j < nr; ++j) {
        const float s = nc_simd_sum(acc[j]);
        if (lane == 0u) y[ulong(tg.y) * p.y_stride + n0 + j] = s;
    }
}

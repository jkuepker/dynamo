// shaders/muse_glimmer/mg_ops_strict.metal — Muse-Glimmer norms, activations, RoPE, softcap, argmax, NVFP4 embed
// gather (IEEE-strict -fno-fast-math). Contract: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md §1, §3.
//
//   mg_embed_nvfp4   ModelOpt NVFP4_G16 row gather: raw (DFlash-2) or fused RMSNorm_noscale(1e-5) (target).
//                    The fused norm uses the SAME 256-thread fixed-order reduction as mg_rmsnorm, so
//                    embed(normed) == rmsnorm_noscale(embed(raw)) bit for bit.
//   mg_rmsnorm       mode 0 centered (1 + w) | 1 standard w | 2 noscale, parameterized eps (1e-5 / 1e-8).
//   mg_add_rmsnorm   h <- rb(h + rb(centered(x, w, eps_post)))  [+ xn <- rb(centered(h, w_next, eps_next))]
//   mg_act           swiglu rb(silu(g) * u) | attn_gate rb(a * sigmoid(G))
//   mg_qk_norm_rope  per-head RMSNorm (none / noscale / weighted) * scale -> optional NeoX RoPE -> rb
//   mg_softcap       cap * tanh(x * mult / cap) (output_multiplier + final_logit_softcapping, FP32)
//   mg_argmax        greedy, lowest id on ties, NaN never wins
// Every per-row result depends only on that row (one threadgroup / simdgroup per row): rows-exact R = 1..32.

#include "mg_common.h"

// ---------------------------------------------------------------------------------------------------------
// NVFP4 embedding gather. Grid (rows) x 256 threads.
// Buffers: 0 ids I32 | 1 table u8 [V, dim/2] | 2 scales u8 [V, dim/16] | 3 out BF16 | 4 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_embed_nvfp4(
    device const int*       ids   [[buffer(0)]],
    device const uchar*     table [[buffer(1)]],
    device const uchar*     sc    [[buffer(2)]],
    device ushort*          out   [[buffer(3)]],
    constant MgEmbedParams& p     [[buffer(4)]],
    uint                    tg    [[threadgroup_position_in_grid]],
    uint                    tid   [[thread_index_in_threadgroup]],
    uint                    sg    [[simdgroup_index_in_threadgroup]],
    uint                    lane  [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    const uint r = tg;
    if (r >= p.rows) {
        return;
    }
    const int  id    = ids[r];
    const bool valid = id >= 0 && uint(id) < p.vocab;
    const ulong row  = valid ? ulong(uint(id)) : 0ul;
    device const uchar* tr = table + row * (p.dim / 2u);
    device const uchar* sr = sc + row * (p.dim / 16u);
    device ushort* orow = out + ulong(r) * (p.out_stride != 0u ? p.out_stride : p.dim);
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const uint  nib = (uint(tr[d >> 1]) >> ((d & 1u) * 4u)) & 0xFu;
        const float v   = valid ? (mg_e2m1_to_f32(nib) * mg_e4m3_to_f32(sr[d >> 4])) * p.gscale : 0.0f;
        const ushort b  = mg_f2bf(v);
        orow[d] = b;
        const float vb = mg_bf2f(b);
        ss = fma(vb, vb, ss);
    }
    if (p.normed == 0u) {
        return;
    }
    const float inv = mg_rms_inv(mg_tg_sum256(ss, scratch, sg, lane), p.dim, p.eps);
    for (uint d = tid; d < p.dim; d += 256u) {
        orow[d] = mg_f2bf(mg_bf2f(orow[d]) * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// RMSNorm family. Grid (rows) x 256 threads. Buffers: 0 x | 1 w (unused for mode 2) | 2 y | 3 params
// ---------------------------------------------------------------------------------------------------------
static inline float mg_norm_wfac(uint mode, device const ushort* w, uint d) {
    if (mode == 0u) {
        return 1.0f + mg_bf2f(w[d]);
    }
    if (mode == 1u) {
        return mg_bf2f(w[d]);
    }
    return 1.0f;
}

kernel void mg_rmsnorm(
    device const ushort*   x    [[buffer(0)]],
    device const ushort*   w    [[buffer(1)]],
    device ushort*         y    [[buffer(2)]],
    constant MgNormParams& p    [[buffer(3)]],
    uint                   tg   [[threadgroup_position_in_grid]],
    uint                   tid  [[thread_index_in_threadgroup]],
    uint                   sg   [[simdgroup_index_in_threadgroup]],
    uint                   lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    const uint r = tg;
    if (r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       yr = y + ulong(r) * p.y_stride;
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float v = mg_bf2f(xr[d]);
        ss = fma(v, v, ss);
    }
    const float inv = mg_rms_inv(mg_tg_sum256(ss, scratch, sg, lane), p.dim, p.eps);
    for (uint d = tid; d < p.dim; d += 256u) {
        yr[d] = mg_f2bf((mg_bf2f(xr[d]) * inv) * mg_norm_wfac(p.mode, w, d));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Fused post-norm residual. Grid (rows) x 256 threads.
// Buffers: 0 x | 1 w | 2 h (in/out) | 3 w_next | 4 xn | 5 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_add_rmsnorm(
    device const ushort*      x      [[buffer(0)]],
    device const ushort*      w      [[buffer(1)]],
    device ushort*            h      [[buffer(2)]],
    device const ushort*      w_next [[buffer(3)]],
    device ushort*            xn     [[buffer(4)]],
    constant MgAddNormParams& p      [[buffer(5)]],
    uint                      tg     [[threadgroup_position_in_grid]],
    uint                      tid    [[thread_index_in_threadgroup]],
    uint                      sg     [[simdgroup_index_in_threadgroup]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    const uint r = tg;
    if (r >= p.rows) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride;
    device ushort*       hr = h + ulong(r) * p.h_stride;
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float v = mg_bf2f(xr[d]);
        ss = fma(v, v, ss);
    }
    const float inv = mg_rms_inv(mg_tg_sum256(ss, scratch, sg, lane), p.dim, p.eps);
    float ss2 = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float nv = mg_rb((mg_bf2f(xr[d]) * inv) * (1.0f + mg_bf2f(w[d])));
        const ushort hb = mg_f2bf(mg_bf2f(hr[d]) + nv);
        hr[d] = hb;
        const float hv = mg_bf2f(hb);
        ss2 = fma(hv, hv, ss2);
    }
    if (p.has_next == 0u) {
        return;
    }
    const float inv2 = mg_rms_inv(mg_tg_sum256(ss2, scratch, sg, lane), p.dim, p.eps_next);
    device ushort* xnr = xn + ulong(r) * p.xn_stride;
    for (uint d = tid; d < p.dim; d += 256u) {
        xnr[d] = mg_f2bf((mg_bf2f(hr[d]) * inv2) * (1.0f + mg_bf2f(w_next[d])));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Elementwise activations. Grid (ceil(n / 256), rows) x 256 threads. Buffers: 0 a | 1 b | 2 y | 3 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_act(
    device const ushort*  a   [[buffer(0)]],
    device const ushort*  b   [[buffer(1)]],
    device ushort*        y   [[buffer(2)]],
    constant MgActParams& p   [[buffer(3)]],
    uint2                 gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= p.n || r >= p.rows) {
        return;
    }
    const float av = mg_bf2f(a[ulong(r) * p.a_stride + i]);
    const float bv = mg_bf2f(b[ulong(r) * p.b_stride + i]);
    float v;
    if (p.op == 0u) {
        v = (av / (1.0f + precise::exp(-av))) * bv;
    } else {
        v = av * (1.0f / (1.0f + precise::exp(-bv)));
    }
    y[ulong(r) * p.y_stride + i] = mg_f2bf(v);
}

// ---------------------------------------------------------------------------------------------------------
// Per-head QK RMSNorm + scale + NeoX RoPE. Grid (rows, heads) x 32 threads; lane l owns the rotary pairs
// (2l, 2l + 64) and (2l + 1, 2l + 65).
// Buffers: 0 x | 1 y | 2 positions I32 | 3 w BF16 [128] | 4 inv_freq F32 [64] | 5 params
// ---------------------------------------------------------------------------------------------------------

// Exact Cody-Waite reduction a - k * 2pi (k = rint(a / 2pi)) with a 3-part FP32 2pi and fma, then precise cos/sin.
static inline void mg_sincos_reduced(float a, thread float& s, thread float& c) {
    const float k = rint(a * 0.15915494309189535f);
    float r = fma(-k, 6.28318548202514648f, a);           // C1 = float(2pi)
    r = fma(-k, -1.7484556000744487e-07f, r);              // C2 = float(2pi - C1)
    r = fma(-k, -5.7206140053384903e-15f, r);              // C3 = float(2pi - C1 - C2)
    s = precise::sin(r);
    c = precise::cos(r);
}

kernel void mg_qk_norm_rope(
    device const ushort*         x         [[buffer(0)]],
    device ushort*               y         [[buffer(1)]],
    device const int*            positions [[buffer(2)]],
    device const ushort*         w         [[buffer(3)]],
    device const float*          inv_freq  [[buffer(4)]],
    constant MgQkNormRopeParams& p         [[buffer(5)]],
    uint2                        tg        [[threadgroup_position_in_grid]],
    uint                         lane      [[thread_index_in_simdgroup]])
{
    const uint r = tg.x;
    const uint h = tg.y;
    if (r >= p.rows || h >= p.heads) {
        return;
    }
    device const ushort* xr = x + ulong(r) * p.x_stride + ulong(h) * MG_HEAD_DIM;
    device ushort*       yr = y + ulong(r) * p.y_stride + ulong(h) * MG_HEAD_DIM;
    const uint d0 = 2u * lane;
    const uint dd[4] = {d0, d0 + 1u, d0 + 64u, d0 + 65u};
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
        v[j] = mg_bf2f(xr[dd[j]]);
    }
    if (p.norm_mode != 0u) {
        float ss = v[0] * v[0];
        ss = fma(v[1], v[1], ss);
        ss = fma(v[2], v[2], ss);
        ss = fma(v[3], v[3], ss);
        const float inv = mg_rms_inv(simd_sum(ss), MG_HEAD_DIM, p.eps);
        for (uint j = 0u; j < 4u; ++j) {
            v[j] = v[j] * inv;
            if (p.norm_mode == 2u) {
                v[j] = v[j] * mg_bf2f(w[dd[j]]);
            }
        }
    }
    for (uint j = 0u; j < 4u; ++j) {
        v[j] = v[j] * p.scale;
    }
    if (p.rope != 0u) {
        const float pos = float(positions[r]);
        for (uint j = 0u; j < 2u; ++j) {
            const uint  i   = d0 + j;                                   // pair index 0..63
            const float ang = pos * inv_freq[i];
            float s, c;
            mg_sincos_reduced(ang, s, c);
            const float x1  = v[j];
            const float x2  = v[j + 2u];
            v[j]      = x1 * c - x2 * s;
            v[j + 2u] = x2 * c + x1 * s;
        }
    }
    for (uint j = 0u; j < 4u; ++j) {
        yr[dd[j]] = mg_f2bf(v[j]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Output multiplier + final logit softcap (FP32). Grid (ceil(n / 256), rows) x 256. Buffers: 0 x | 1 y | 2 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_softcap(
    device const float*       x   [[buffer(0)]],
    device float*             y   [[buffer(1)]],
    constant MgSoftcapParams& p   [[buffer(2)]],
    uint2                     gid [[thread_position_in_grid]])
{
    if (gid.x >= p.n || gid.y >= p.rows) {
        return;
    }
    const float v = x[ulong(gid.y) * p.x_stride + gid.x] * p.mult;
    y[ulong(gid.y) * p.y_stride + gid.x] = (p.cap > 0.0f) ? p.cap * precise::tanh(v / p.cap) : v;
}

// ---------------------------------------------------------------------------------------------------------
// Greedy argmax. Grid (rows) x 1024 threads. Buffers: 0 x F32 | 1 out_id I32 [rows] | 2 out_val F32 | 3 params
// ---------------------------------------------------------------------------------------------------------
static inline bool mg_better(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

kernel void mg_argmax(
    device const float*      x       [[buffer(0)]],
    device int*              out_id  [[buffer(1)]],
    device float*            out_val [[buffer(2)]],
    constant MgArgmaxParams& p       [[buffer(3)]],
    uint                     tg      [[threadgroup_position_in_grid]],
    uint                     tid     [[thread_index_in_threadgroup]],
    uint                     sg      [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]])
{
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    const uint r = tg;
    if (r >= p.rows) {
        return;
    }
    device const float* xr = x + ulong(r) * p.x_stride;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n; i += 1024u) {
        const float v = xr[i];
        if (mg_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint  oi = simd_shuffle_xor(bi, o);
        if (mg_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_v[sg] = bv;
        s_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint s = 0u; s < 32u; ++s) {
            if (mg_better(s_v[s], s_i[s], bv, bi)) {
                bv = s_v[s];
                bi = s_i[s];
            }
        }
        if (bi == 0xFFFFFFFFu) {
            out_id[r]  = 0;
            out_val[r] = xr[0];
        } else {
            out_id[r]  = int(bi);
            out_val[r] = bv;
        }
    }
}

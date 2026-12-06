// shaders/qwen4/qw4_norm_hc.metal — Qwen4 norms, 4-stream Hyper-Connections, embedding init and partial
// interleaved mRoPE-64. IEEE-strict.
//
// Contract §2.1 Qwen4MoeTextRMSNorm (zero-centred, optionally grouped):
//     r = rsqrt(mean(xf^2) + eps);  y = rA( (xf * r) * (1.0f + float(w)) )      (1 + w formed in FP32)
// Contract §2.2 RMSNormGated (GDN `linear_attn.norm`, plain w, SIGMOID gate, 3 roundings):
//     n = rA(xf * rsqrt(mean(xf^2) + eps));  m = rA(float(w) * n);  y = rA(m * sigmoid(float(z)))
// Contract §3.2 HcRead (composed by the host wrapper):
//     N = hc_norm(X) [qw4_rmsnorm, grouped 2048] -> d = rA(W_dn . N), raw = rA(W_inj . N) [qw4_bf16_gemv]
//     -> a = rA(silu(rA(d / 4))), inj_s = 2 * rA(sigmoid(rA(raw_s / 4))) [qw4_hc_lowrank_act]
//     -> u = rA(W_up . a) [qw4_bf16_gemv] -> M = rA(sigmoid(u)), P_s = rA(M_s * N_s),
//        x_in = rA((P_0 + P_1 + P_2 + P_3) / 4) (FP32, ascending s) [qw4_hc_mix]
//   HcWrite: X_s <- rA(X_s + rA(y * inj_s)) [qw4_hc_write, or fused in GEMV / MoE combine epilogues]
// Contract §6.2 mRoPE-64: theta_i = float(p_axis(i)) * inv_freq[i] (single FP32 multiply), cos/sin rounded to
//     BF16, NeoX pairs (d, d + 32) on dims 0..63:  y_d = rA(rA(x_d c) + rA(-x_{d+32} s)),
//     y_{d+32} = rA(rA(x_{d+32} c) + rA(x_d s)); dims 64.. pass through. Slot i takes axis H iff
//     i % 3 == 1 && i < 3 * sec_h, W iff i % 3 == 2 && i < 3 * sec_w, else T ([11, 11, 10] interleaved).
//
// All reductions: per-thread fma chains over a fixed stride + fixed xor tree + fixed simdgroup order.

#include "qw4_common.h"

// ---------------------------------------------------------------------------------------------------------
// qw4_rmsnorm. Buffers: 0 x BF16 | 1 w BF16 [w_len] | 2 y BF16 | 3 params. Grid (n_seg, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm(
    device const ushort*       x    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device ushort*             y    [[buffer(2)]],
    constant Qw4RmsNormParams& p    [[buffer(3)]],
    uint2                      tg   [[threadgroup_position_in_grid]],
    uint                       tid  [[thread_index_in_threadgroup]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    const uint j = tg.x;
    const uint r = tg.y;
    const uint L = p.seg_len;
    device const ushort* xin = x + ulong(r) * p.x_row_stride + ulong(j) * p.x_seg_stride;
    device ushort*       yout = y + ulong(r) * p.y_row_stride + ulong(j) * p.y_seg_stride;

    float ss = 0.0f;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        ss = fma(v, v, ss);
    }
    const float total = qw4_tg_sum256(ss, red, sg, lane);
    const float mean = precise::divide(total, float(L));
    const float rs = precise::rsqrt(mean + p.eps);
    const uint wsegs = max(p.w_len / L, 1u);
    device const ushort* wseg = w + ulong(j % wsegs) * L;
    for (uint c = tid; c < L; c += 256u) {
        const float v = qw4_bf2f(xin[c]);
        const float wv = qw4_bf2f(wseg[c]);
        const float g = (p.add_one != 0u) ? (1.0f + wv) : wv;
        yout[c] = qw4_f2bf((v * rs) * g);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_rmsnorm_gated. Buffers: 0 o BF16 [R, H*dim] | 1 z BF16 | 2 w BF16 [dim] | 3 y BF16 | 4 params.
// Grid (heads, rows) x 32 (one simdgroup per (row, head)).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm_gated(
    device const ushort*         x    [[buffer(0)]],
    device const ushort*         z    [[buffer(1)]],
    device const ushort*         w    [[buffer(2)]],
    device ushort*               y    [[buffer(3)]],
    constant Qw4GatedNormParams& p    [[buffer(4)]],
    uint2                        tg   [[threadgroup_position_in_grid]],
    uint                         lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    const uint D = p.dim;
    device const ushort* xr = x + ulong(r) * p.x_row_stride + ulong(h) * D;
    device const ushort* zr = z + ulong(r) * p.z_row_stride + ulong(h) * D;
    device ushort*       yr = y + ulong(r) * p.y_row_stride + ulong(h) * D;
    float ss = 0.0f;
    for (uint c = lane; c < D; c += 32u) {
        const float v = qw4_bf2f(xr[c]);
        ss = fma(v, v, ss);
    }
    ss = qw4_simd_sum(ss);
    const float rs = precise::rsqrt(precise::divide(ss, float(D)) + p.eps);
    for (uint c = lane; c < D; c += 32u) {
        const float n = qw4_rA(qw4_bf2f(xr[c]) * rs);
        const float m = qw4_rA(qw4_bf2f(w[c]) * n);
        yr[c] = qw4_f2bf(m * qw4_sigmoid(qw4_bf2f(zr[c])));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_lowrank_act. Buffers: 0 d BF16 [R, rank] | 1 a BF16 | 2 inj_raw BF16 [R, hc] | 3 inj BF16 | 4 params.
// Grid (ceil(max(rank, hc) / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_lowrank_act(
    device const ushort*     d       [[buffer(0)]],
    device ushort*           a       [[buffer(1)]],
    device const ushort*     inj_raw [[buffer(2)]],
    device ushort*           inj     [[buffer(3)]],
    constant Qw4HcActParams& p       [[buffer(4)]],
    uint2                    gid     [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (r >= p.rows) {
        return;
    }
    const float hc = float(p.hc_count);
    if (i < p.rank) {
        const float dv = qw4_bf2f(d[ulong(r) * p.d_stride + i]);
        const float dq = qw4_rA(precise::divide(dv, hc));
        a[ulong(r) * p.a_stride + i] = qw4_f2bf(qw4_silu(dq));
    }
    if (p.has_inj != 0u && i < p.hc_count) {
        const float raw = qw4_bf2f(inj_raw[ulong(r) * p.inj_in_stride + i]);
        const float q = qw4_rA(precise::divide(raw, hc));
        inj[ulong(r) * p.inj_out_stride + i] = qw4_f2bf(2.0f * qw4_rA(qw4_sigmoid(q)));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_mix. Buffers: 0 N BF16 [R, hc*D] | 1 u BF16 [R, hc*D] | 2 x_in BF16 [R, D] | 3 params.
// Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_mix(
    device const ushort*     nrm [[buffer(0)]],
    device const ushort*     u   [[buffer(1)]],
    device ushort*           out [[buffer(2)]],
    constant Qw4HcMixParams& p   [[buffer(3)]],
    uint2                    gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong o = ulong(s) * p.d_model + c;
        const float m = qw4_rA(qw4_sigmoid(qw4_bf2f(u[ulong(r) * p.u_row_stride + o])));
        const float pv = qw4_rA(m * qw4_bf2f(nrm[ulong(r) * p.n_row_stride + o]));
        acc += pv;
    }
    out[ulong(r) * p.out_stride + c] = qw4_f2bf(precise::divide(acc, float(p.hc_count)));
}

// ---------------------------------------------------------------------------------------------------------
// qw4_hc_write. Buffers: 0 X BF16 [R, x_row_stride] (in/out) | 1 y BF16 [R, y_stride] | 2 inj BF16 | 3 params.
// Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_hc_write(
    device ushort*             hx  [[buffer(0)]],
    device const ushort*       y   [[buffer(1)]],
    device const ushort*       inj [[buffer(2)]],
    constant Qw4HcWriteParams& p   [[buffer(3)]],
    uint2                      gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const float yv = qw4_bf2f(y[ulong(r) * p.y_stride + c]);
    for (uint s = 0u; s < p.hc_count; ++s) {
        const ulong xi = ulong(r) * p.x_row_stride + ulong(s) * p.d_model + c;
        hx[xi] = qw4_hc_write_elem(hx[xi], yv, qw4_bf2f(inj[ulong(r) * p.inj_stride + s]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_embed_hc_init. Buffers: 0 ids I32 [R] | 1 embed BF16 [vocab, D] | 2 X BF16 [R, x_row_stride] | 3 params.
// Out-of-range ids produce zeros. Grid (ceil(D / 256), rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_embed_hc_init(
    device const int*        ids   [[buffer(0)]],
    device const ushort*     embed [[buffer(1)]],
    device ushort*           hx    [[buffer(2)]],
    constant Qw4EmbedParams& p     [[buffer(3)]],
    uint2                    gid   [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d_model || r >= p.rows) {
        return;
    }
    const int id = ids[r];
    const ushort v = (id >= 0 && uint(id) < p.vocab) ? embed[ulong(id) * p.d_model + c] : ushort(0);
    for (uint s = 0u; s < p.hc_count; ++s) {
        hx[ulong(r) * p.x_row_stride + ulong(s) * p.d_model + c] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_rope64. Buffers: 0 x BF16 | 1 positions I32 [3, pos_stride] | 2 inv_freq F32 [32] | 3 y BF16 | 4 params.
// In-place (x == y) is allowed. Grid (heads, rows) x 64.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rope64(
    device const ushort*    x        [[buffer(0)]],
    device const int*       pos      [[buffer(1)]],
    device const float*     inv_freq [[buffer(2)]],
    device ushort*          y        [[buffer(3)]],
    constant Qw4RopeParams& p        [[buffer(4)]],
    uint2                   tg       [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    device const ushort* xr = x + ulong(r) * p.x_row_stride + ulong(h) * p.x_head_stride;
    device ushort*       yr = y + ulong(r) * p.y_row_stride + ulong(h) * p.y_head_stride;
    if (tid < QW4_ROT_PAIRS) {
        const uint i = tid;
        uint axis = 0u;
        if ((i % 3u) == 1u && i < 3u * p.sec_h) {
            axis = 1u;
        } else if ((i % 3u) == 2u && i < 3u * p.sec_w) {
            axis = 2u;
        }
        const float theta = float(pos[ulong(axis) * p.pos_stride + r]) * inv_freq[i];
        ushort y1;
        ushort y2;
        qw4_rope_pair(qw4_bf2f(xr[i]), qw4_bf2f(xr[i + QW4_ROT_PAIRS]), theta, y1, y2);
        yr[i] = y1;
        yr[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint d = QW4_ROT_DIM + tid; d < p.head_dim; d += 64u) {
        yr[d] = xr[d];
    }
}

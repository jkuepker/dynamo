// shaders/qwen4/qw4_ple.metal — Qwen4 layer-1 N-gram Per-Layer Embedding (PLE), IEEE-strict.
//
// Contract §5.2–§5.3 row ids (exact 64-bit integer math):
//   history h = [ctx0, ctx1, ids...] (ctx initialised [EOS, EOS]); for token t:
//     s0 = h[t]; s1 = h[t-1]; s2 = (h[t-1] == EOS) ? EOS : h[t-2]      (EOS segmentation, §5.2 closed form:
//       shifted_s[t] = h[t-s] iff no EOS in h[t-s+1 .. t-1]; an EOS at t itself never cuts t's own shifts)
//     mixed_2 = s0*mult0 ^ s1*mult1;  mixed_3 = mixed_2 ^ s2*mult2      (products < 2^63, no wrap)
//     row_h = (mixed_{2 + h/8} mod P_h) + off_h, h = 0..15 (0..7 bigrams, 8..15 trigrams)
// Contract §5.4 FP8_Embedding: E[t, 128h + d] = rA(float(e4m3(table[row_h, d])) * scalar_scale)
//   (FP32 product exact; 64-bit row addressing: the table is 160,003,584 x 128 B = 19.07 GiB).
// Contract §5.5 layer math (dense GEMVs / grouped norms composed by the host wrapper):
//   Kp = rA(W_key E) [8192]; K = norm_key(Kp); v = rA(W_val E) [2048]; Q = norm_query(X)  (grouped (1 + w))
//   g_s = rA( rA(sum_c rA(K_s[c] Q_s[c])) / sqrt(2048) );  ghat = sign(g) sqrt(max(|g|, 1e-6))
//   G_s = rA(sigmoid(ghat_s) * v)                                       [qw4_ple_gate]
//   Gn = norm_conv(G) (grouped (1 + w))                                  [qw4_rmsnorm]
//   C[t, ch] = rA(silu(sum_j w[ch, j] Gn[t - 3 (3 - j), ch]))  (dilation 3: lags 9, 6, 3, 0)
//   PLE = rA(G + C);  X <- rA(X + PLE)                                   [qw4_ple_conv]
//   Conv state = last 9 rows of Gn (zeros before the sequence start); commit via qw4_ring_commit (L = 9).

#include "qw4_common.h"

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_ngram_ids. Buffers: 0 ids I32 [R] | 1 consts Qw4PleHashConsts | 2 row_ids U32 [R, 16] | 3 params.
// Grid ceil(R / 64) x 64.
// ---------------------------------------------------------------------------------------------------------
static inline int qw4_ple_hist(device const int* ids, constant Qw4PleIdsParams& p, int t) {
    return (t == 0) ? p.ctx0 : (t == 1) ? p.ctx1 : ids[t - 2];
}

kernel void qw4_ple_ngram_ids(
    device const int*              ids    [[buffer(0)]],
    device const Qw4PleHashConsts* hc     [[buffer(1)]],
    device uint*                   rowids [[buffer(2)]],
    constant Qw4PleIdsParams&      p      [[buffer(3)]],
    uint                           r      [[thread_position_in_grid]])
{
    if (r >= p.rows) {
        return;
    }
    const int t  = int(r) + 2;
    const int s0 = qw4_ple_hist(ids, p, t);
    const int s1 = qw4_ple_hist(ids, p, t - 1);
    const int s2 = (s1 == p.eos) ? p.eos : qw4_ple_hist(ids, p, t - 2);
    const ulong m2 = (ulong(uint(s0)) * hc->mult[0]) ^ (ulong(uint(s1)) * hc->mult[1]);
    const ulong m3 = m2 ^ (ulong(uint(s2)) * hc->mult[2]);
    for (uint h = 0u; h < QW4_PLE_HEADS; ++h) {
        const ulong mixed = (h < 8u) ? m2 : m3;
        rowids[ulong(r) * QW4_PLE_HEADS + h] = uint(mixed % ulong(hc->prime[h])) + hc->off[h];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_gather. Buffers: 0 table U8 [rows, head_dim] | 1 row_ids U32 [R, n_heads] | 2 E BF16 [R, out_stride]
//   3 params. Grid (ceil(n_heads * head_dim / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ple_gather(
    device const uchar*         table  [[buffer(0)]],
    device const uint*          rowids [[buffer(1)]],
    device ushort*              e      [[buffer(2)]],
    constant Qw4PleGatherParams& p     [[buffer(3)]],
    uint2                       gid    [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= p.n_heads * p.head_dim || r >= p.rows) {
        return;
    }
    const uint h = i / p.head_dim;
    const uint d = i % p.head_dim;
    const ulong row = ulong(rowids[ulong(r) * p.n_heads + h]);
    const uint code = table[row * ulong(p.head_dim) + d];
    e[ulong(r) * p.out_stride + i] = qw4_f2bf(qw4_e4m3_to_f32(code) * p.scale);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_gate. Buffers: 0 K BF16 [R, hc*D] (normed) | 1 Q BF16 [R, hc*D] (normed) | 2 v BF16 [R, D]
//   3 G BF16 [R, hc*D] | 4 params. Grid (hc, R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ple_gate(
    device const ushort*      kn   [[buffer(0)]],
    device const ushort*      qn   [[buffer(1)]],
    device const ushort*      v    [[buffer(2)]],
    device ushort*            gout [[buffer(3)]],
    constant Qw4PleGateParams& p   [[buffer(4)]],
    uint2                     tg   [[threadgroup_position_in_grid]],
    uint                      tid  [[thread_index_in_threadgroup]],
    uint                      sg   [[simdgroup_index_in_threadgroup]],
    uint                      lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[8];
    const uint s = tg.x;
    const uint r = tg.y;
    const uint D = p.d_model;
    device const ushort* ks = kn + ulong(r) * p.k_stride + ulong(s) * D;
    device const ushort* qs = qn + ulong(r) * p.q_stride + ulong(s) * D;
    float acc = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        acc += qw4_rA(qw4_bf2f(ks[c]) * qw4_bf2f(qs[c]));
    }
    const float sum = qw4_tg_sum256(acc, red, sg, lane);
    const float g = qw4_rA(precise::divide(qw4_rA(sum), p.sqrt_d));
    const float mag = precise::sqrt(max(fabs(g), 1e-6f));
    const float gh = (g > 0.0f) ? mag : ((g < 0.0f) ? -mag : 0.0f);
    const float sig = qw4_sigmoid(gh);
    device const ushort* vr = v + ulong(r) * p.v_stride;
    device ushort* go = gout + ulong(r) * p.g_stride + ulong(s) * D;
    for (uint c = tid; c < D; c += 256u) {
        go[c] = qw4_f2bf(sig * qw4_bf2f(vr[c]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_conv. Buffers: 0 Gn BF16 [R, gn_stride] | 1 ring_in BF16 [9, C] | 2 w BF16 [C, 4] | 3 G BF16
//   [R, g_stride] | 4 X BF16 [R, x_stride] (in/out, in place) | 5 ple_out BF16 (write_ple) | 6 ring_out BF16
//   [9, C] (must not alias ring_in) | 7 params. Grid (ceil(C / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ple_conv(
    device const ushort*      gn       [[buffer(0)]],
    device const ushort*      ring_in  [[buffer(1)]],
    device const ushort*      w        [[buffer(2)]],
    device const ushort*      gv       [[buffer(3)]],
    device ushort*            hx       [[buffer(4)]],
    device ushort*            ple_out  [[buffer(5)]],
    device ushort*            ring_out [[buffer(6)]],
    constant Qw4PleConvParams& p       [[buffer(7)]],
    uint2                     gid      [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const int src = int(r) - int(QW4_PLE_DILATION * (3u - j));
        const float x = (src >= 0) ? qw4_bf2f(gn[ulong(src) * p.gn_stride + ch])
                                   : qw4_bf2f(ring_in[ulong(int(QW4_PLE_CONV_LAGS) + src) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), x, acc);
    }
    const float cv = qw4_rA(qw4_silu(acc));
    const float ple = qw4_rA(qw4_bf2f(gv[ulong(r) * p.g_stride + ch]) + cv);
    const ulong xi = ulong(r) * p.x_stride + ch;
    hx[xi] = qw4_f2bf(qw4_bf2f(hx[xi]) + ple);
    if (p.write_ple != 0u) {
        ple_out[ulong(r) * p.ple_stride + ch] = qw4_f2bf(ple);
    }
    if (r == 0u) {
        for (uint i = 0u; i < QW4_PLE_CONV_LAGS; ++i) {
            const uint idx = p.rows + i;
            ring_out[ulong(i) * C + ch] = (idx < QW4_PLE_CONV_LAGS)
                                              ? ring_in[ulong(idx) * C + ch]
                                              : gn[ulong(idx - QW4_PLE_CONV_LAGS) * p.gn_stride + ch];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_conv_batch (M4 batched decode): B <= 16 slots in ONE launch (Qw4PleConvBatchSlot: gn / ring_in / G /
// X / ring_out / ple_out), shared conv weight. Per slot the instruction sequence is exactly qw4_ple_conv's, so
// every slot is bit-identical to a single-slot qw4_ple_conv call.
// Buffers: 0 w BF16 [C, 4] | 1 slots Qw4PleConvBatchSlot [B] | 2 params (Qw4PleConvParams).
// Grid (ceil(C / 256), rows, B) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ple_conv_batch(
    device const ushort*              w     [[buffer(0)]],
    device const Qw4PleConvBatchSlot* slots [[buffer(1)]],
    constant Qw4PleConvParams&        p     [[buffer(2)]],
    uint3                             gid   [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    device const Qw4PleConvBatchSlot& sl = slots[gid.z];
    device const ushort* gn       = sl.gn;
    device const ushort* ring_in  = sl.ring_in;
    device const ushort* gv       = sl.g;
    device ushort*       hx       = sl.x;
    device ushort*       ring_out = sl.ring_out;
    float acc = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const int src = int(r) - int(QW4_PLE_DILATION * (3u - j));
        const float x = (src >= 0) ? qw4_bf2f(gn[ulong(src) * p.gn_stride + ch])
                                   : qw4_bf2f(ring_in[ulong(int(QW4_PLE_CONV_LAGS) + src) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), x, acc);
    }
    const float cv = qw4_rA(qw4_silu(acc));
    const float ple = qw4_rA(qw4_bf2f(gv[ulong(r) * p.g_stride + ch]) + cv);
    const ulong xi = ulong(r) * p.x_stride + ch;
    hx[xi] = qw4_f2bf(qw4_bf2f(hx[xi]) + ple);
    if (p.write_ple != 0u) {
        sl.ple_out[ulong(r) * p.ple_stride + ch] = qw4_f2bf(ple);
    }
    if (r == 0u) {
        for (uint i = 0u; i < QW4_PLE_CONV_LAGS; ++i) {
            const uint idx = p.rows + i;
            ring_out[ulong(i) * C + ch] = (idx < QW4_PLE_CONV_LAGS)
                                              ? ring_in[ulong(idx) * C + ch]
                                              : gn[ulong(idx - QW4_PLE_CONV_LAGS) * p.gn_stride + ch];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ple_conv_tree: dilation-3 PLE conv across R <= 16 DFS-preorder tree nodes (ring committed separately).
// Buffers: 0 Gn BF16 [R, gn_stride] | 1 ring_in BF16 [9, C] | 2 w BF16 [C, 4] | 3 G BF16 [R, g_stride]
//   4 X BF16 [R, x_stride] (in/out) | 5 ple_out BF16 (write_ple) | 6 params. Grid (ceil(C / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ple_conv_tree(
    device const ushort*          gn      [[buffer(0)]],
    device const ushort*          ring_in [[buffer(1)]],
    device const ushort*          w       [[buffer(2)]],
    device const ushort*          gv      [[buffer(3)]],
    device ushort*                hx      [[buffer(4)]],
    device ushort*                ple_out [[buffer(5)]],
    constant Qw4PleConvTreeParams& p      [[buffer(6)]],
    uint2                         gid     [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const uint steps = QW4_PLE_DILATION * (3u - j);
        int cur = int(r);
        int past_root = 0;
        for (uint s = 0u; s < steps; ++s) {
            if (cur >= 0) {
                const uint wrd = p.parent_packed[uint(cur) >> 2u];
                const uint byt = (wrd >> ((uint(cur) & 3u) * 8u)) & 0xFFu;
                cur = (byt & 0x80u) != 0u ? int(byt) - 256 : int(byt);
            }
            if (cur < 0) ++past_root;
        }
        const float x = (past_root == 0)
                            ? qw4_bf2f(gn[ulong(cur) * p.gn_stride + ch])
                            : qw4_bf2f(ring_in[ulong(int(QW4_PLE_CONV_LAGS) - past_root) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), x, acc);
    }
    const float cv = qw4_rA(qw4_silu(acc));
    const float ple = qw4_rA(qw4_bf2f(gv[ulong(r) * p.g_stride + ch]) + cv);
    const ulong xi = ulong(r) * p.x_stride + ch;
    hx[xi] = qw4_f2bf(qw4_bf2f(hx[xi]) + ple);
    if (p.write_ple != 0u) {
        ple_out[ulong(r) * p.ple_stride + ch] = qw4_f2bf(ple);
    }
}

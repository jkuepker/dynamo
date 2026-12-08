// shaders/qwen4/qw4_gdn.metal — Qwen4 Gated DeltaNet (30 linear-attention layers), IEEE-strict.
//
// Contract §4:
//   conv (K = 4, tap 3 = current):  c = rA(sum_j w[ch, j] * mixed[t - 3 + j]);  y = rA(silu(c))
//   gates:  beta = rA(sigmoid(b));  g = -exp(float(A_log)) * softplus(float(a) + float(dt_bias))  (FP32)
//   norms:  qhat = l2norm(q) * 128^-0.5;  khat = l2norm(k);  l2norm(x) = x * rsqrt(sum x^2 + 1e-6)
//   recurrent (decode & every verify row):
//       S <- e^g S;  kv = S^T khat;  delta = (v - kv) * beta;  S <- S + khat (x) delta;  o = rA(S^T qhat)
//   v head j uses q/k head j / (Hv / Hk) (repeat_interleave).
//   commit-by-replay (§4.4.1): verify records (k, v, g, beta, mixed_qkv) for rows r <= R - 2 in a tape;
//       qw4_gdn_replay re-runs the SAME `qw4_gdn_update` on rows 0..j from the committed state.
//   chunked WY/UT prefill (§4.5, C = 64 absolute grid): qw4_gdn_chunk_prep (per chunk, parallel) +
//       qw4_gdn_chunk_scan (sequential over chunks per (v head, 32-column slice)). The state is carried in
//       FP32 only, so resuming at any multiple of 64 from a saved state is bitwise identical to a cold run.
//
// Recurrent thread mapping: one threadgroup of 128 threads per (v head j, 32-column d_v slice); thread
// (sgi, lane) owns S[sgi*32 .. sgi*32+31][slice*32 + lane] in registers. Reductions over k are a per-thread
// fma chain over its 32 rows + a fixed 4-way sum over simdgroups => identical for every R (rows-exact).
//
// Tape row layout (bytes; Hk = 16, Hv = 32 gives 28,928 B/row/layer):
//   k BF16 [Hk*128] @ 0 | v BF16 [Hv*128] @ Hk*256 | g F32 [Hv] | beta F32 [Hv] | mixed_qkv BF16 [conv_dim]

#include "qw4_common.h"

constant float kQw4L2Eps = 1e-6f;
constant float kQw4QScale = 0.08838834764831845f; // 128^-0.5

static inline uint qw4_tape_v_off(uint hk)          { return hk * QW4_GDN_DK * 2u; }
static inline uint qw4_tape_g_off(uint hk, uint hv) { return qw4_tape_v_off(hk) + hv * QW4_GDN_DV * 2u; }
static inline uint qw4_tape_b_off(uint hk, uint hv) { return qw4_tape_g_off(hk, hv) + hv * 4u; }

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_conv. Buffers: 0 mixed BF16 [R, x_stride] | 1 state_in BF16 [3, C] | 2 w BF16 [C, 4]
//   3 y BF16 [R, y_stride] | 4 state_out BF16 [3, C] (must not alias state_in) | 5 tape U8 | 6 params
// Grid (ceil(C / 256), R) x 256. Any R (prefill uses the same kernel).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_conv(
    device const ushort*      mixed     [[buffer(0)]],
    device const ushort*      state_in  [[buffer(1)]],
    device const ushort*      w         [[buffer(2)]],
    device ushort*            y         [[buffer(3)]],
    device ushort*            state_out [[buffer(4)]],
    device uchar*             tape      [[buffer(5)]],
    constant Qw4GdnConvParams& p        [[buffer(6)]],
    uint2                     gid       [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    float acc = 0.0f;
    for (uint j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int src = int(r) - 3 + int(j);
        const float v = (src >= 0) ? qw4_bf2f(mixed[ulong(src) * p.x_stride + ch])
                                   : qw4_bf2f(state_in[ulong(3 + src) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), v, acc);
    }
    y[ulong(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));

    if (r == 0u) {
        for (uint i = 0u; i < 3u; ++i) {
            const uint idx = p.rows + i; // index into (state_in[0..3) ++ mixed[0..R))
            state_out[ulong(i) * C + ch] = (idx < 3u) ? state_in[ulong(idx) * C + ch]
                                                      : mixed[ulong(idx - 3u) * p.x_stride + ch];
        }
    }
    if (p.write_tape != 0u && r + 1u < p.rows) {
        device ushort* t = reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes + p.tape_mixed_off);
        t[ch] = mixed[ulong(r) * p.x_stride + ch];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_conv_batch (M4 batched decode): B <= 16 slots in ONE launch, each with its own mixed / state / y
// pointers (Qw4GdnConvBatchSlot), shared conv weight. Per slot the instruction sequence is exactly
// qw4_gdn_conv's (no tape), so every slot is bit-identical to a single-slot qw4_gdn_conv call.
// Buffers: 0 w BF16 [C, 4] | 1 slots Qw4GdnConvBatchSlot [B] | 2 params (Qw4GdnConvParams, write_tape = 0).
// Grid (ceil(C / 256), rows, B) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_conv_batch(
    device const ushort*              w     [[buffer(0)]],
    device const Qw4GdnConvBatchSlot* slots [[buffer(1)]],
    constant Qw4GdnConvParams&        p     [[buffer(2)]],
    uint3                             gid   [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    device const Qw4GdnConvBatchSlot& sl = slots[gid.z];
    device const ushort* mixed     = sl.mixed;
    device const ushort* state_in  = sl.state_in;
    device ushort*       y         = sl.y;
    device ushort*       state_out = sl.state_out;
    float acc = 0.0f;
    for (uint j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const int src = int(r) - 3 + int(j);
        const float v = (src >= 0) ? qw4_bf2f(mixed[ulong(src) * p.x_stride + ch])
                                   : qw4_bf2f(state_in[ulong(3 + src) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), v, acc);
    }
    y[ulong(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));

    if (r == 0u) {
        for (uint i = 0u; i < 3u; ++i) {
            const uint idx = p.rows + i; // index into (state_in[0..3) ++ mixed[0..R))
            state_out[ulong(i) * C + ch] = (idx < 3u) ? state_in[ulong(idx) * C + ch]
                                                      : mixed[ulong(idx - 3u) * p.x_stride + ch];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_ring_commit (GDN conv L = 3, PLE conv L = 9): new[i] = (old ++ rows[0..a))[a + i]
// Buffers: 0 old BF16 [L, C] | 1 rows U8 (row stride src_row_bytes, BF16 vector at src_off_bytes)
//          2 new BF16 [L, C] (must not alias old) | 3 params. Grid (ceil(C / 256), L) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_ring_commit(
    device const ushort*         old_state [[buffer(0)]],
    device const uchar*          rows      [[buffer(1)]],
    device ushort*               new_state [[buffer(2)]],
    constant Qw4RingCommitParams& p        [[buffer(3)]],
    uint2                        gid       [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint i  = gid.y;
    if (ch >= p.channels || i >= p.lags) {
        return;
    }
    const uint idx = p.accepted + i;
    ushort v;
    if (idx < p.lags) {
        v = old_state[ulong(idx) * p.channels + ch];
    } else {
        device const ushort* src =
            reinterpret_cast<device const ushort*>(rows + ulong(idx - p.lags) * p.src_row_bytes + p.src_off_bytes);
        v = src[ch];
    }
    new_state[ulong(i) * p.channels + ch] = v;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_gates. Buffers: 0 a BF16 [R, a_stride] | 1 b BF16 [R, b_stride] | 2 A_log BF16 [Hv]
//   3 dt_bias BF16 [Hv] | 4 beta F32 [R, Hv] | 5 g F32 [R, Hv] | 6 params. Grid (Hv, R) threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_gates(
    device const ushort*        a       [[buffer(0)]],
    device const ushort*        b       [[buffer(1)]],
    device const ushort*        a_log   [[buffer(2)]],
    device const ushort*        dt_bias [[buffer(3)]],
    device float*               beta    [[buffer(4)]],
    device float*               g       [[buffer(5)]],
    constant Qw4GdnGatesParams& p       [[buffer(6)]],
    uint2                       gid     [[thread_position_in_grid]])
{
    const uint j = gid.x;
    const uint r = gid.y;
    if (j >= p.hv || r >= p.rows) {
        return;
    }
    const float bv = qw4_bf2f(b[ulong(r) * p.b_stride + j]);
    beta[ulong(r) * p.hv + j] = qw4_rA(qw4_sigmoid(bv));
    const float av = qw4_bf2f(a[ulong(r) * p.a_stride + j]);
    const float u  = av + qw4_bf2f(dt_bias[j]);
    g[ulong(r) * p.hv + j] = -precise::exp(qw4_bf2f(a_log[j])) * qw4_softplus(u);
}

// Shared state update (decode, verify and replay run exactly this code):
//   S <- e^g S;  kv = sum_k S[k] khat[k];  delta = (v - kv) * beta;  S <- fma(khat, delta, S)
static inline void qw4_gdn_update(thread float* S,
                                  threadgroup const float* khat,
                                  uint kb,
                                  float v,
                                  float beta,
                                  float decay,
                                  threadgroup float (*part)[32],
                                  uint sgi,
                                  uint lane) {
    float acc = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = S[i] * decay;
        acc = fma(S[i], khat[kb + i], acc);
    }
    part[sgi][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kv = ((part[0][lane] + part[1][lane]) + part[2][lane]) + part[3][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float delta = (v - kv) * beta;
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = fma(khat[kb + i], delta, S[i]);
    }
}

// khat (and optionally qhat) for one row into threadgroup memory. 128 threads, one element each.
static inline void qw4_gdn_load_k(float kraw, threadgroup float* khat, threadgroup float* red,
                                  uint tid, uint sgi, uint lane) {
    const float ss = qw4_tg_sum128(kraw * kraw, red, sgi, lane);
    khat[tid] = kraw * precise::rsqrt(ss + kQw4L2Eps);
}

static inline void qw4_gdn_load_q(float qraw, threadgroup float* qhat, threadgroup float* red,
                                  uint tid, uint sgi, uint lane) {
    const float ss = qw4_tg_sum128(qraw * qraw, red, sgi, lane);
    qhat[tid] = (qraw * precise::rsqrt(ss + kQw4L2Eps)) * kQw4QScale;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_recurrent. Buffers: 0 qkv BF16 [R, qkv_stride] (post-conv q | k | v) | 1 beta F32 [R, Hv]
//   2 g F32 [R, Hv] | 3 state_in F32 [Hv, 128, 128] | 4 state_out F32 | 5 out BF16 [R, Hv, 128]
//   6 tape U8 [R - 1, tape_row_bytes] | 7 params.  Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_recurrent(
    device const ushort*   qkv       [[buffer(0)]],
    device const float*    beta      [[buffer(1)]],
    device const float*    g         [[buffer(2)]],
    device const float*    state_in  [[buffer(3)]],
    device float*          state_out [[buffer(4)]],
    device ushort*         out       [[buffer(5)]],
    device uchar*          tape      [[buffer(6)]],
    constant Qw4GdnParams& p         [[buffer(7)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]],
    uint                   sgi       [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_q[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    const uint R = p.rows;
    for (uint r = 0u; r < R; ++r) {
        device const ushort* row = qkv + ulong(r) * p.qkv_stride;
        const ushort kbits = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
        const ushort qbits = row[hk * QW4_GDN_DK + tid];
        const ushort vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        qw4_gdn_load_q(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float bt = beta[ulong(r) * p.hv + j];
        const float gt = g[ulong(r) * p.hv + j];
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);

        if (p.write_out != 0u) {
            float acc = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                acc = fma(S[i], tg_q[kb + i], acc);
            }
            tg_part[sgi][lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float o = ((tg_part[0][lane] + tg_part[1][lane]) + tg_part[2][lane]) + tg_part[3][lane];
                out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
            }
        }
        if (p.write_tape != 0u && r + 1u < R) {
            device uchar* trow = tape + ulong(r) * p.tape_row_bytes;
            if (sgi == 0u) {
                reinterpret_cast<device ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v] = vbits;
                if ((j % max(p.hv / p.hk, 1u)) == 0u) {
                    reinterpret_cast<device ushort*>(trow)[hk * QW4_GDN_DK + v] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v];
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<device float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<device float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_replay: S^{(j)} from the committed state by replaying tape rows 0..rows-1 (no outputs).
// Buffers: 0 tape U8 | 1 state_in F32 [Hv, 128, 128] | 2 state_out F32 | 3 params. Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_replay(
    device const uchar*    tape      [[buffer(0)]],
    device const float*    state_in  [[buffer(1)]],
    device float*          state_out [[buffer(2)]],
    constant Qw4GdnParams& p         [[buffer(3)]],
    uint2                  tg        [[threadgroup_position_in_grid]],
    uint                   tid       [[thread_index_in_threadgroup]],
    uint                   sgi       [[simdgroup_index_in_threadgroup]],
    uint                   lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }
    for (uint r = 0u; r < p.rows; ++r) {
        device const uchar* trow = tape + ulong(r) * p.tape_row_bytes;
        const ushort kbits = reinterpret_cast<device const ushort*>(trow)[hk * QW4_GDN_DK + tid];
        const ushort vbits = reinterpret_cast<device const ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v];
        const float  gt = reinterpret_cast<device const float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j];
        const float  bt = reinterpret_cast<device const float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_prep: per (chunk c, v head j) WY/UT quantities into `work` (QW4_GDN_WORK_* layout).
// Buffers: 0 qkv BF16 [T, qkv_stride] | 1 beta F32 [T, Hv] | 2 g F32 [T, Hv] | 3 work F32 | 4 params.
// Grid (n_chunks, Hv) x 128. Padded rows (t >= tokens) use q = k = v = 0, g = beta = 0.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_chunk_prep(
    device const ushort*        qkv  [[buffer(0)]],
    device const float*         beta [[buffer(1)]],
    device const float*         g    [[buffer(2)]],
    device float*               work [[buffer(3)]],
    constant Qw4GdnChunkParams& p    [[buffer(4)]],
    uint2                       tg   [[threadgroup_position_in_grid]],
    uint                        tid  [[thread_index_in_threadgroup]])
{
    threadgroup float tg_L[QW4_GDN_CHUNK][QW4_GDN_CHUNK];
    threadgroup float tg_gamma[QW4_GDN_CHUNK];
    threadgroup float tg_beta[QW4_GDN_CHUNK];
    threadgroup float tg_rs[2][QW4_GDN_CHUNK];

    const uint c  = tg.x;
    const uint j  = tg.y;
    const uint hk = j / max(p.hv / p.hk, 1u);
    const uint C  = QW4_GDN_CHUNK;
    device float* wk = work + (ulong(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
    device float* khat = wk + QW4_GDN_WORK_KHAT;
    device float* qhat = wk + QW4_GDN_WORK_QHAT;
    device float* U    = wk + QW4_GDN_WORK_U;
    device float* W    = wk + QW4_GDN_WORK_W;
    device float* Aqk  = wk + QW4_GDN_WORK_AQK;
    device float* gam  = wk + QW4_GDN_WORK_GAMMA;
    const uint kofs = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK;
    const uint qofs = hk * QW4_GDN_DK;
    const uint vofs = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV;

    // 1. Row norms: threads 0..63 -> k rows, 64..127 -> q rows (sequential fma over 128 dims).
    {
        const uint i = tid & 63u;
        const uint t = c * C + i;
        const bool isq = tid >= 64u;
        float ss = 0.0f;
        if (t < p.tokens) {
            device const ushort* src = qkv + ulong(t) * p.qkv_stride + (isq ? qofs : kofs);
            for (uint d = 0u; d < QW4_GDN_DK; ++d) {
                const float x = qw4_bf2f(src[d]);
                ss = fma(x, x, ss);
            }
        }
        tg_rs[isq ? 1u : 0u][i] = precise::rsqrt(ss + kQw4L2Eps);
        if (tid < C) {
            tg_beta[i] = (t < p.tokens) ? beta[ulong(t) * p.hv + j] : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < C; ++i) {
            const uint t = c * C + i;
            acc += (t < p.tokens) ? g[ulong(t) * p.hv + j] : 0.0f;
            tg_gamma[i] = acc;
            gam[i] = acc;
        }
    }
    // 2. khat / qhat rows (thread = dim).
    {
        const uint d = tid;
        for (uint i = 0u; i < C; ++i) {
            const uint t = c * C + i;
            float kv = 0.0f;
            float qv = 0.0f;
            if (t < p.tokens) {
                device const ushort* rowp = qkv + ulong(t) * p.qkv_stride;
                kv = qw4_bf2f(rowp[kofs + d]) * tg_rs[0][i];
                qv = (qw4_bf2f(rowp[qofs + d]) * tg_rs[1][i]) * kQw4QScale;
            }
            khat[i * QW4_GDN_DK + d] = kv;
            qhat[i * QW4_GDN_DK + d] = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // 3. L = -strictlower((beta_i khat_i . khat_j) * exp(gamma_i - gamma_j)); Aqk = (qhat_i . khat_j) Gamma_ij.
    for (uint e = tid; e < C * C; e += 128u) {
        const uint i = e / C;
        const uint jj = e % C;
        float lv = 0.0f;
        float av = 0.0f;
        if (jj <= i) {
            float dk = 0.0f;
            float dq = 0.0f;
            for (uint d = 0u; d < QW4_GDN_DK; ++d) {
                const float kj = khat[jj * QW4_GDN_DK + d];
                dk = fma(khat[i * QW4_GDN_DK + d], kj, dk);
                dq = fma(qhat[i * QW4_GDN_DK + d], kj, dq);
            }
            const float dec = precise::exp(tg_gamma[i] - tg_gamma[jj]);
            av = dq * dec;
            if (jj < i) {
                lv = -((dk * tg_beta[i]) * dec);
            }
        }
        tg_L[i][jj] = lv;
        Aqk[i * C + jj] = av;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Forward substitution: row i += row_i(old) . L[:i, :i]  (rows < i are final).
    for (uint i = 1u; i < C; ++i) {
        float nv = 0.0f;
        if (tid < i) {
            nv = tg_L[i][tid];
            for (uint m = tid + 1u; m < i; ++m) {
                nv = fma(tg_L[i][m], tg_L[m][tid], nv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < i) {
            tg_L[i][tid] = nv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. U = T (beta V), W = T (beta e^gamma khat), T = L + I (thread = dim).
    {
        const uint d = tid;
        for (uint i = 0u; i < C; ++i) {
            float u = 0.0f;
            float w = 0.0f;
            for (uint jj = 0u; jj <= i; ++jj) {
                const uint t = c * C + jj;
                const float tij = (jj == i) ? 1.0f : tg_L[i][jj];
                const float vb = (t < p.tokens) ? qw4_bf2f(qkv[ulong(t) * p.qkv_stride + vofs + d]) * tg_beta[jj] : 0.0f;
                const float kb = (khat[jj * QW4_GDN_DK + d] * tg_beta[jj]) * precise::exp(tg_gamma[jj]);
                u = fma(tij, vb, u);
                w = fma(tij, kb, w);
            }
            U[i * QW4_GDN_DV + d] = u;
            W[i * QW4_GDN_DK + d] = w;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_chunk_scan: sequential chunk recurrence for (v head j, 32-column slice).
// Buffers: 0 work F32 | 1 state_in F32 [Hv, 128, 128] | 2 state_out F32 (may alias state_in)
//          3 out BF16 [T, Hv, 128] | 4 params.  Grid (4, Hv) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_chunk_scan(
    device const float*         work      [[buffer(0)]],
    device const float*         state_in  [[buffer(1)]],
    device float*               state_out [[buffer(2)]],
    device ushort*              out       [[buffer(3)]],
    constant Qw4GdnChunkParams& p         [[buffer(4)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        tid       [[thread_index_in_threadgroup]],
    uint                        sgi       [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_vnew[QW4_GDN_CHUNK][32];
    threadgroup float tg_part[4][8][32];
    threadgroup float tg_qdec[QW4_GDN_CHUNK];
    threadgroup float tg_kdec[QW4_GDN_CHUNK];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const uint C     = QW4_GDN_CHUNK;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    for (uint c = 0u; c < p.n_chunks; ++c) {
        device const float* wk   = work + (ulong(c) * p.hv + j) * QW4_GDN_WORK_FLOATS;
        device const float* khat = wk + QW4_GDN_WORK_KHAT;
        device const float* qhat = wk + QW4_GDN_WORK_QHAT;
        device const float* U    = wk + QW4_GDN_WORK_U;
        device const float* W    = wk + QW4_GDN_WORK_W;
        device const float* Aqk  = wk + QW4_GDN_WORK_AQK;
        device const float* gam  = wk + QW4_GDN_WORK_GAMMA;
        const float glast = gam[C - 1u];
        if (tid < C) {
            tg_qdec[tid] = precise::exp(gam[tid]);
            tg_kdec[tid] = precise::exp(glast - gam[tid]);
        }

        // V_new = U - W S   (8-row batches)
        for (uint i0 = 0u; i0 < C; i0 += 8u) {
            for (uint ii = 0u; ii < 8u; ++ii) {
                const uint i = i0 + ii;
                float acc = 0.0f;
                for (uint kk = 0u; kk < 32u; ++kk) {
                    acc = fma(W[i * QW4_GDN_DK + kb + kk], S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                for (uint ii = 0u; ii < 8u; ++ii) {
                    const float ws = ((tg_part[0][ii][lane] + tg_part[1][ii][lane]) + tg_part[2][ii][lane]) +
                                     tg_part[3][ii][lane];
                    tg_vnew[i0 + ii][lane] = U[(i0 + ii) * QW4_GDN_DV + v] - ws;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // O = (qhat e^gamma) S + Aqk V_new
        for (uint i0 = 0u; i0 < C; i0 += 8u) {
            for (uint ii = 0u; ii < 8u; ++ii) {
                const uint i = i0 + ii;
                const float qd = tg_qdec[i];
                float acc = 0.0f;
                for (uint kk = 0u; kk < 32u; ++kk) {
                    acc = fma(qhat[i * QW4_GDN_DK + kb + kk] * qd, S[kk], acc);
                }
                tg_part[sgi][ii][lane] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                for (uint ii = 0u; ii < 8u; ++ii) {
                    const uint i = i0 + ii;
                    const uint t = c * C + i;
                    const float inter = ((tg_part[0][ii][lane] + tg_part[1][ii][lane]) + tg_part[2][ii][lane]) +
                                        tg_part[3][ii][lane];
                    float intra = 0.0f;
                    for (uint jj = 0u; jj <= i; ++jj) {
                        intra = fma(Aqk[i * C + jj], tg_vnew[jj][lane], intra);
                    }
                    if (t < p.tokens) {
                        out[(ulong(t) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(inter + intra);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // S <- e^{gamma_63} S + K'^T V_new,  K'_i = khat_i e^{gamma_63 - gamma_i}
        const float sdec = precise::exp(glast);
        for (uint kk = 0u; kk < 32u; ++kk) {
            float acc = 0.0f;
            for (uint i = 0u; i < C; ++i) {
                acc = fma(khat[i * QW4_GDN_DK + kb + kk] * tg_kdec[i], tg_vnew[i][lane], acc);
            }
            S[kk] = S[kk] * sdec + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_recurrent_batch (M3 batched decode): B <= 16 independent sequences in ONE launch. Slot b reads its
// own Qw4GdnBatchSlot (qkv / beta / g rows, state_in / state_out, out), so arbitrary `state_idx` slots batch
// with zero copies. Per slot the instruction sequence is exactly qw4_gdn_recurrent's (same thread mapping,
// same qw4_gdn_load_k / qw4_gdn_load_q / qw4_gdn_update / output reduction), so every slot's BF16 output and
// FP32 state are bit-identical to a single-slot qw4_gdn_recurrent call (no tape: decode rows only).
// Buffers: 0 slots Qw4GdnBatchSlot [B] | 1 params (Qw4GdnParams: rows, hv, hk, qkv_stride, write_out).
// Grid (4, Hv, B) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_recurrent_batch(
    device const Qw4GdnBatchSlot* slots [[buffer(0)]],
    constant Qw4GdnParams&        p     [[buffer(1)]],
    uint3                         tg    [[threadgroup_position_in_grid]],
    uint                          tid   [[thread_index_in_threadgroup]],
    uint                          sgi   [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_q[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    device const Qw4GdnBatchSlot& sl = slots[tg.z];
    device const ushort* qkv = sl.qkv;
    device const float*  beta = sl.beta;
    device const float*  g = sl.g;
    device const float*  state_in = sl.state_in;
    device float*        state_out = sl.state_out;
    device ushort*       out = sl.out;

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    const uint R = p.rows;
    for (uint r = 0u; r < R; ++r) {
        device const ushort* row = qkv + ulong(r) * p.qkv_stride;
        const ushort kbits = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
        const ushort qbits = row[hk * QW4_GDN_DK + tid];
        const ushort vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        qw4_gdn_load_q(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float bt = beta[ulong(r) * p.hv + j];
        const float gt = g[ulong(r) * p.hv + j];
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);

        if (p.write_out != 0u) {
            float acc = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                acc = fma(S[i], tg_q[kb + i], acc);
            }
            tg_part[sgi][lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float o = ((tg_part[0][lane] + tg_part[1][lane]) + tg_part[2][lane]) + tg_part[3][lane];
                out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// ---------------------------------------------------------------------------------------------------------
// M5 multi-layer MTP commit-replay (commit frame 3): ONE launch per kernel family across all layers.
// qw4_gdn_replay_all: layer l = tg.z runs exactly qw4_gdn_replay (same thread mapping, qw4_gdn_load_k /
// qw4_gdn_update sequence) on tape + l * tape_layer_stride, state_in / state_out + l * state_layer_stride (bytes)
// => every layer's FP32 state is bit-identical to a per-layer qw4_gdn_replay call.
// Buffers: 0 tape U8 | 1 state_in F32 | 2 state_out F32 | 3 params. Grid (4, Hv, layers) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_gdn_replay_all(
    device const uchar*             tape_all      [[buffer(0)]],
    device const uchar*             state_in_all  [[buffer(1)]],
    device uchar*                   state_out_all [[buffer(2)]],
    constant Qw4GdnReplayAllParams& p             [[buffer(3)]],
    uint3                           tg            [[threadgroup_position_in_grid]],
    uint                            tid           [[thread_index_in_threadgroup]],
    uint                            sgi           [[simdgroup_index_in_threadgroup]],
    uint                            lane          [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    if (tg.z >= p.layers) {
        return; // uniform per threadgroup
    }
    device const uchar* tape      = tape_all + ulong(tg.z) * p.tape_layer_stride;
    device const float* state_in  = reinterpret_cast<device const float*>(state_in_all + ulong(tg.z) * p.state_layer_stride);
    device float*       state_out = reinterpret_cast<device float*>(state_out_all + ulong(tg.z) * p.state_layer_stride);

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }
    for (uint r = 0u; r < p.rows; ++r) {
        device const uchar* trow = tape + ulong(r) * p.tape_row_bytes;
        const ushort kbits = reinterpret_cast<device const ushort*>(trow)[hk * QW4_GDN_DK + tid];
        const ushort vbits = reinterpret_cast<device const ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v];
        const float  gt = reinterpret_cast<device const float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j];
        const float  bt = reinterpret_cast<device const float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// qw4_ring_commit_all: layer l = gid.z runs exactly qw4_ring_commit on old / new + l * state_layer_stride and
// rows + l * rows_layer_stride (bytes). Buffers: 0 old BF16 | 1 rows U8 | 2 new BF16 | 3 params.
// Grid (ceil(C / 256), L, layers) x 256.
kernel void qw4_ring_commit_all(
    device const uchar*              old_all [[buffer(0)]],
    device const uchar*              rows    [[buffer(1)]],
    device uchar*                    new_all [[buffer(2)]],
    constant Qw4RingCommitAllParams& p       [[buffer(3)]],
    uint3                            gid     [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint i  = gid.y;
    if (ch >= p.channels || i >= p.lags || gid.z >= p.layers) {
        return;
    }
    device const ushort* old_state = reinterpret_cast<device const ushort*>(old_all + ulong(gid.z) * p.state_layer_stride);
    device ushort*       new_state = reinterpret_cast<device ushort*>(new_all + ulong(gid.z) * p.state_layer_stride);
    device const uchar*  lrows     = rows + ulong(gid.z) * p.rows_layer_stride;
    const uint idx = p.accepted + i;
    ushort v;
    if (idx < p.lags) {
        v = old_state[ulong(idx) * p.channels + ch];
    } else {
        device const ushort* src =
            reinterpret_cast<device const ushort*>(lrows + ulong(idx - p.lags) * p.src_row_bytes + p.src_off_bytes);
        v = src[ch];
    }
    new_state[ulong(i) * p.channels + ch] = v;
}

// =========================================================================================================
// Phase D tree verify (R <= 16 DFS-preorder tree, parent_packed / chain_packed int8_t[16])
// =========================================================================================================
static inline int qw4_packed_i8(thread const uint* arr, uint idx) {
    const uint w = arr[idx >> 2u];
    const uint b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return (b & 0x80u) != 0u ? int(b) - 256 : int(b);
}

static inline uint qw4_packed_u8(thread const uint* arr, uint idx) {
    const uint w = arr[idx >> 2u];
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

// qw4_gdn_conv_tree: tree causal conv4 (ancestors walk parent_packed into ring state_in[0..3]).
// Does NOT modify state_in; ring commit happens via qw4_ring_commit_tree. Grid (ceil(C/256), R) x 256.
kernel void qw4_gdn_conv_tree(
    device const ushort*         mixed    [[buffer(0)]],
    device const ushort*         state_in [[buffer(1)]],
    device const ushort*         w        [[buffer(2)]],
    device ushort*               y        [[buffer(3)]],
    constant Qw4GdnConvTreeParams& p      [[buffer(4)]],
    uint2                        gid      [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    const uint par[4] = {p.parent_packed[0], p.parent_packed[1], p.parent_packed[2], p.parent_packed[3]};
    float acc = 0.0f;
    for (uint j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const uint steps = 3u - j;
        int cur = int(r);
        int past_root = 0;
        for (uint s = 0u; s < steps; ++s) {
            if (cur >= 0) cur = qw4_packed_i8(par, uint(cur));
            if (cur < 0) ++past_root;
        }
        const float v = (past_root == 0)
                            ? qw4_bf2f(mixed[ulong(cur) * p.x_stride + ch])
                            : qw4_bf2f(state_in[ulong(3 - past_root) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), v, acc);
    }
    y[ulong(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
}

// qw4_gdn_recurrent_tree: DFS preorder verify across R <= 16 nodes with register-only in-kernel ancestor
// replay on branch switches (reading ancestor inputs from immutable qkv/beta/g so all TG slices stay coherent).
// Writes node trunk_leaf's state directly into state_out and optional tape[0..R-1] for fallback commit replay.
// Grid (4, Hv) x 128.
kernel void qw4_gdn_recurrent_tree(
    device const ushort*      qkv       [[buffer(0)]],
    device const float*       beta      [[buffer(1)]],
    device const float*       g         [[buffer(2)]],
    device const float*       state_in  [[buffer(3)]],
    device ushort*            out       [[buffer(4)]],
    device float*             state_out [[buffer(5)]],
    device uchar*             tape      [[buffer(6)]],
    constant Qw4GdnTreeParams& p        [[buffer(7)]],
    uint2                     tg        [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_index_in_threadgroup]],
    uint                      sgi       [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_q[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;
    const uint par[4] = {p.parent_packed[0], p.parent_packed[1], p.parent_packed[2], p.parent_packed[3]};

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    int prev = -1;
    const uint R = p.rows;
    for (uint r = 0u; r < R; ++r) {
        const int parent_r = qw4_packed_i8(par, r);
        if (r > 0u && parent_r != prev) {
            // Branch switch: reload initial committed state and replay root -> ... -> parent_r from qkv/beta/g.
            for (uint i = 0u; i < 32u; ++i) {
                S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
            }
            int path[16];
            uint plen = 0u;
            int cur = parent_r;
            while (cur >= 0 && plen < 16u) {
                path[plen++] = cur;
                cur = qw4_packed_i8(par, uint(cur));
            }
            for (uint pi = plen; pi > 0u; --pi) {
                const uint a = uint(path[pi - 1u]);
                device const ushort* arow = qkv + ulong(a) * p.qkv_stride;
                const ushort ak = arow[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
                const ushort av = arow[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
                qw4_gdn_load_k(qw4_bf2f(ak), tg_k, tg_red, tid, sgi, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qw4_gdn_update(S, tg_k, kb, qw4_bf2f(av), beta[ulong(a) * p.hv + j],
                               precise::exp(g[ulong(a) * p.hv + j]), tg_part, sgi, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        device const ushort* row = qkv + ulong(r) * p.qkv_stride;
        const ushort kbits = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
        const ushort qbits = row[hk * QW4_GDN_DK + tid];
        const ushort vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        qw4_gdn_load_q(qw4_bf2f(qbits), tg_q, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float bt = beta[ulong(r) * p.hv + j];
        const float gt = g[ulong(r) * p.hv + j];
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);

        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            acc = fma(S[i], tg_q[kb + i], acc);
        }
        tg_part[sgi][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float o = ((tg_part[0][lane] + tg_part[1][lane]) + tg_part[2][lane]) + tg_part[3][lane];
            out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
        }

        if (p.write_tape != 0u) {
            device uchar* trow = tape + ulong(r) * p.tape_row_bytes;
            if (sgi == 0u) {
                reinterpret_cast<device ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v] = vbits;
                if ((j % max(p.hv / p.hk, 1u)) == 0u) {
                    reinterpret_cast<device ushort*>(trow)[hk * QW4_GDN_DK + v] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v];
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<device float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<device float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        if (r == p.trunk_leaf) {
            for (uint i = 0u; i < 32u; ++i) {
                state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev = int(r);
    }
}

// qw4_gdn_replay_tree: commit replay of accepted node chain chain_packed[0..rows-1]. Grid (4, Hv) x 128.
kernel void qw4_gdn_replay_tree(
    device const uchar*             tape      [[buffer(0)]],
    device const float*             state_in  [[buffer(1)]],
    device float*                   state_out [[buffer(2)]],
    constant Qw4GdnReplayTreeParams& p        [[buffer(3)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sgi       [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_red[4];
    threadgroup float tg_part[4][32];

    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;
    const uint chn[4] = {p.chain_packed[0], p.chain_packed[1], p.chain_packed[2], p.chain_packed[3]};

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }
    for (uint step = 0u; step < p.rows; ++step) {
        const uint r = qw4_packed_u8(chn, step);
        device const uchar* trow = tape + ulong(r) * p.tape_row_bytes;
        const ushort kbits = reinterpret_cast<device const ushort*>(trow)[hk * QW4_GDN_DK + tid];
        const ushort vbits = reinterpret_cast<device const ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v];
        const float  gt = reinterpret_cast<device const float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j];
        const float  bt = reinterpret_cast<device const float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j];
        qw4_gdn_load_k(qw4_bf2f(kbits), tg_k, tg_red, tid, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_gdn_update(S, tg_k, kb, qw4_bf2f(vbits), bt, precise::exp(gt), tg_part, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// qw4_ring_commit_tree: new[i] = (old[0..lags) ++ rows[chain[0..accepted)))[accepted + i].
// Grid (ceil(C / 256), L) x 256.
kernel void qw4_ring_commit_tree(
    device const uchar*             old_buf [[buffer(0)]],
    device const uchar*             rows    [[buffer(1)]],
    device uchar*                   new_buf [[buffer(2)]],
    constant Qw4RingCommitTreeParams& p     [[buffer(3)]],
    uint2                           gid     [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint i  = gid.y;
    if (ch >= p.channels || i >= p.lags) {
        return;
    }
    device const ushort* old_state = reinterpret_cast<device const ushort*>(old_buf);
    device ushort*       new_state = reinterpret_cast<device ushort*>(new_buf);
    const uint idx = p.accepted + i;
    ushort v;
    if (idx < p.lags) {
        v = old_state[ulong(idx) * p.channels + ch];
    } else {
        const uint chn[4] = {p.chain_packed[0], p.chain_packed[1], p.chain_packed[2], p.chain_packed[3]};
        const uint r = qw4_packed_u8(chn, idx - p.lags);
        device const ushort* src =
            reinterpret_cast<device const ushort*>(rows + ulong(r) * p.src_row_bytes + p.src_off_bytes);
        v = src[ch];
    }
    new_state[ulong(i) * p.channels + ch] = v;
}

// ---------------------------------------------------------------------------------------------------------
// Phase H: Fused GDN recurrent + gates with reduced barriers (9 -> 4 barriers for R = 1, 0-bit identical
// to qw4_gdn_gates + qw4_gdn_recurrent / qw4_gdn_recurrent_batch).
// ---------------------------------------------------------------------------------------------------------
struct Qw4GdnRecurrentGatesParams {
    uint rows;
    uint hv;
    uint hk;
    uint qkv_stride;
    uint write_out;
    uint write_tape;
    uint tape_row_bytes;
    uint a_stride;
    uint b_stride;
    uint a_row_step;
    uint b_row_step;
    uint pad0;
};

static inline void qw4_gdn_recurrent_gates_body(
    device const ushort*             qkv,
    device const ushort*             a,
    device const ushort*             b,
    device const ushort*             a_log,
    device const ushort*             dt_bias,
    device const float*              state_in,
    device float*                    state_out,
    device ushort*                   out,
    device uchar*                    tape,
    constant Qw4GdnRecurrentGatesParams& p,
    threadgroup float*               tg_k,
    threadgroup float*               tg_q,
    threadgroup float                (*tg_red)[4],
    threadgroup float                (*tg_part)[32],
    threadgroup float                (*tg_part_o)[32],
    uint3                            tg,
    uint                             tid,
    uint                             sgi,
    uint                             lane)
{
    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint hk    = j / max(p.hv / p.hk, 1u);
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    const float dtb = qw4_bf2f(dt_bias[j]);
    const float neg_exp_alog = -precise::exp(qw4_bf2f(a_log[j]));
    const uint R = p.rows;
    const ulong ab_base_a = ulong(tg.z) * p.a_row_step;
    const ulong ab_base_b = ulong(tg.z) * p.b_row_step;

    for (uint r = 0u; r < R; ++r) {
        device const ushort* row = qkv + ulong(r) * p.qkv_stride;
        const ushort kbits = row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid];
        const ushort qbits = row[hk * QW4_GDN_DK + tid];
        const ushort vbits = row[2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v];
        const float kraw = qw4_bf2f(kbits);
        const float qraw = qw4_bf2f(qbits);
        const float ks = qw4_simd_sum(kraw * kraw);
        const float qs = qw4_simd_sum(qraw * qraw);
        if (lane == 0u) {
            tg_red[0][sgi] = ks;
            tg_red[1][sgi] = qs;
        }
        const float bv = qw4_bf2f(b[ab_base_b + ulong(r) * p.b_stride + j]);
        const float bt = qw4_rA(qw4_sigmoid(bv));
        const float av = qw4_bf2f(a[ab_base_a + ulong(r) * p.a_stride + j]);
        const float gt = neg_exp_alog * qw4_softplus(av + dtb);
        const float decay = precise::exp(gt);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ssk = ((tg_red[0][0] + tg_red[0][1]) + tg_red[0][2]) + tg_red[0][3];
        const float ssq = ((tg_red[1][0] + tg_red[1][1]) + tg_red[1][2]) + tg_red[1][3];
        tg_k[tid] = kraw * precise::rsqrt(ssk + kQw4L2Eps);
        tg_q[tid] = (qraw * precise::rsqrt(ssq + kQw4L2Eps)) * kQw4QScale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = S[i] * decay;
            acc = fma(S[i], tg_k[kb + i], acc);
        }
        tg_part[sgi][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = ((tg_part[0][lane] + tg_part[1][lane]) + tg_part[2][lane]) + tg_part[3][lane];
        const float delta = (qw4_bf2f(vbits) - kv) * bt;
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = fma(tg_k[kb + i], delta, S[i]);
        }

        if (p.write_out != 0u) {
            float oacc = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                oacc = fma(S[i], tg_q[kb + i], oacc);
            }
            tg_part_o[sgi][lane] = oacc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float o = ((tg_part_o[0][lane] + tg_part_o[1][lane]) + tg_part_o[2][lane]) + tg_part_o[3][lane];
                out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
            }
        }
        if (p.write_tape != 0u && r + 1u < R) {
            device uchar* trow = tape + ulong(r) * p.tape_row_bytes;
            if (sgi == 0u) {
                reinterpret_cast<device ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v] = vbits;
                if ((j % max(p.hv / p.hk, 1u)) == 0u) {
                    reinterpret_cast<device ushort*>(trow)[hk * QW4_GDN_DK + v] =
                        row[p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + v];
                }
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<device float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<device float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        if (r + 1u < R) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

kernel void qw4_gdn_recurrent_gates(
    device const ushort*             qkv       [[buffer(0)]],
    device const ushort*             a         [[buffer(1)]],
    device const ushort*             b         [[buffer(2)]],
    device const ushort*             a_log     [[buffer(3)]],
    device const ushort*             dt_bias   [[buffer(4)]],
    device const float*              state_in  [[buffer(5)]],
    device float*                    state_out [[buffer(6)]],
    device ushort*                   out       [[buffer(7)]],
    device uchar*                    tape      [[buffer(8)]],
    constant Qw4GdnRecurrentGatesParams& p     [[buffer(9)]],
    uint3                            tg        [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]],
    uint                             sgi       [[simdgroup_index_in_threadgroup]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_q[QW4_GDN_DK];
    threadgroup float tg_red[2][4];
    threadgroup float tg_part[4][32];
    threadgroup float tg_part_o[4][32];
    qw4_gdn_recurrent_gates_body(qkv, a, b, a_log, dt_bias, state_in, state_out, out, tape, p,
                                 tg_k, tg_q, tg_red, tg_part, tg_part_o, tg, tid, sgi, lane);
}

kernel void qw4_gdn_recurrent_batch_gates(
    device const Qw4GdnBatchSlot*    slots     [[buffer(0)]],
    device const ushort*             a         [[buffer(1)]],
    device const ushort*             b         [[buffer(2)]],
    device const ushort*             a_log     [[buffer(3)]],
    device const ushort*             dt_bias   [[buffer(4)]],
    constant Qw4GdnRecurrentGatesParams& p     [[buffer(5)]],
    uint3                            tg        [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]],
    uint                             sgi       [[simdgroup_index_in_threadgroup]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_k[QW4_GDN_DK];
    threadgroup float tg_q[QW4_GDN_DK];
    threadgroup float tg_red[2][4];
    threadgroup float tg_part[4][32];
    threadgroup float tg_part_o[4][32];
    device const Qw4GdnBatchSlot& sl = slots[tg.z];
    qw4_gdn_recurrent_gates_body(sl.qkv, a, b, a_log, dt_bias, sl.state_in, sl.state_out, sl.out, nullptr, p,
                                 tg_k, tg_q, tg_red, tg_part, tg_part_o, tg, tid, sgi, lane);
}

// ---------------------------------------------------------------------------------------------------------
// Phase I: Fused GDN depthwise conv4 + recurrent + gates (0-bit identical to qw4_gdn_conv +
// qw4_gdn_recurrent_gates / qw4_gdn_conv_batch + qw4_gdn_recurrent_batch_gates). Eliminates 30 dispatches,
// 30 DispatchToDispatch barriers, and sc.conv_out DRAM round-trips per forward pass.
// ---------------------------------------------------------------------------------------------------------
struct Qw4GdnConvRecurrentGatesParams {
    uint rows;
    uint hv;
    uint hk;
    uint x_stride;       // elements between rows of mixed (default C = 2*hk*128 + hv*128)
    uint write_out;
    uint write_tape;
    uint tape_row_bytes;
    uint tape_mixed_off; // byte offset of mixed_qkv inside a tape row
    uint a_stride;
    uint b_stride;
    uint a_row_step;     // batch step in elements for `a` (rows * a_stride)
    uint b_row_step;     // batch step in elements for `b` (rows * b_stride)
};

struct Qw4GdnConvBatchGatesSlot {
    device const ushort* mixed;          // BF16 [rows, x_stride] pre-conv
    device const ushort* conv_state_in;  // BF16 [3, C]
    device ushort*       conv_state_out; // BF16 [3, C] (must not alias conv_state_in)
    device const float*  state_in;       // F32 [hv, 128, 128]
    device float*        state_out;      // F32 [hv, 128, 128] (may alias state_in)
    device ushort*       out;            // BF16 [rows, hv, 128]
};

template <bool ALLOW_TAPE>
static inline void qw4_gdn_conv_recurrent_gates_body(
    device const ushort*                     mixed,
    device const ushort*                     conv_state_in,
    device const ushort*                     conv_w,
    device ushort*                           conv_state_out,
    device const ushort*                     a,
    device const ushort*                     b,
    device const ushort*                     a_log,
    device const ushort*                     dt_bias,
    device const float*                      state_in,
    device float*                            state_out,
    device ushort*                           out,
    device uchar*                            tape,
    constant Qw4GdnConvRecurrentGatesParams& p,
    threadgroup float*                       tg_k,
    threadgroup float*                       tg_q,
    threadgroup float                        (*tg_red)[4],
    threadgroup float                        (*tg_part)[32],
    threadgroup float                        (*tg_part_o)[32],
    threadgroup ushort*                      tg_v,
    uint3                                    tg,
    uint                                     tid,
    uint                                     sgi,
    uint                                     lane)
{
    const uint R = p.rows;
    if (R == 0u) {
        return; // uniform per threadgroup
    }
    const uint slice = tg.x;
    const uint j     = tg.y;
    const uint rep   = max(p.hv / p.hk, 1u);
    const uint hk    = j / rep;
    const uint v     = slice * 32u + lane;
    const uint kb    = sgi * 32u;
    const uint C     = 2u * p.hk * QW4_GDN_DK + p.hv * QW4_GDN_DV;
    const ulong sbase = ulong(j) * QW4_GDN_DK * QW4_GDN_DV;

    const uint ch_q = hk * QW4_GDN_DK + tid;
    const uint ch_k = p.hk * QW4_GDN_DK + hk * QW4_GDN_DK + tid;
    const uint ch_v = 2u * p.hk * QW4_GDN_DK + j * QW4_GDN_DV + v;
    const bool is_qk_owner = (slice == 0u) && ((j % rep) == 0u);

    // Preload conv_state_in[0..2] and conv_w[0..3] into registers; write conv_state_out once.
    ushort wq0 = conv_state_in[0u * ulong(C) + ch_q];
    ushort wq1 = conv_state_in[1u * ulong(C) + ch_q];
    ushort wq2 = conv_state_in[2u * ulong(C) + ch_q];
    const float cwq0 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 0u]);
    const float cwq1 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 1u]);
    const float cwq2 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 2u]);
    const float cwq3 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 3u]);

    ushort wk0 = conv_state_in[0u * ulong(C) + ch_k];
    ushort wk1 = conv_state_in[1u * ulong(C) + ch_k];
    ushort wk2 = conv_state_in[2u * ulong(C) + ch_k];
    const float cwk0 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 0u]);
    const float cwk1 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 1u]);
    const float cwk2 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 2u]);
    const float cwk3 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 3u]);

    ushort wv0 = 0u, wv1 = 0u, wv2 = 0u;
    float cwv0 = 0.0f, cwv1 = 0.0f, cwv2 = 0.0f, cwv3 = 0.0f;
    if (sgi == 0u) {
        wv0 = conv_state_in[0u * ulong(C) + ch_v];
        wv1 = conv_state_in[1u * ulong(C) + ch_v];
        wv2 = conv_state_in[2u * ulong(C) + ch_v];
        cwv0 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 0u]);
        cwv1 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 1u]);
        cwv2 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 2u]);
        cwv3 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 3u]);

        const ushort v_arr[3] = {wv0, wv1, wv2};
        for (uint i = 0u; i < 3u; ++i) {
            const uint idx = R + i;
            conv_state_out[ulong(i) * C + ch_v] = (idx < 3u) ? v_arr[idx]
                                                           : mixed[ulong(idx - 3u) * p.x_stride + ch_v];
        }
    }
    if (is_qk_owner) {
        const ushort q_arr[3] = {wq0, wq1, wq2};
        const ushort k_arr[3] = {wk0, wk1, wk2};
        for (uint i = 0u; i < 3u; ++i) {
            const uint idx = R + i;
            conv_state_out[ulong(i) * C + ch_q] = (idx < 3u) ? q_arr[idx]
                                                           : mixed[ulong(idx - 3u) * p.x_stride + ch_q];
            conv_state_out[ulong(i) * C + ch_k] = (idx < 3u) ? k_arr[idx]
                                                           : mixed[ulong(idx - 3u) * p.x_stride + ch_k];
        }
    }

    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }

    const float dtb = qw4_bf2f(dt_bias[j]);
    const float neg_exp_alog = -precise::exp(qw4_bf2f(a_log[j]));
    const ulong ab_base_a = ulong(tg.z) * p.a_row_step;
    const ulong ab_base_b = ulong(tg.z) * p.b_row_step;

    for (uint r = 0u; r < R; ++r) {
        device const ushort* mrow = mixed + ulong(r) * p.x_stride;
        const ushort qraw_bits = mrow[ch_q];
        const ushort kraw_bits = mrow[ch_k];

        float qacc = 0.0f;
        qacc = fma(cwq0, qw4_bf2f(wq0), qacc);
        qacc = fma(cwq1, qw4_bf2f(wq1), qacc);
        qacc = fma(cwq2, qw4_bf2f(wq2), qacc);
        qacc = fma(cwq3, qw4_bf2f(qraw_bits), qacc);
        const ushort qbits = qw4_f2bf(qw4_silu(qw4_rA(qacc)));
        wq0 = wq1; wq1 = wq2; wq2 = qraw_bits;

        float kacc = 0.0f;
        kacc = fma(cwk0, qw4_bf2f(wk0), kacc);
        kacc = fma(cwk1, qw4_bf2f(wk1), kacc);
        kacc = fma(cwk2, qw4_bf2f(wk2), kacc);
        kacc = fma(cwk3, qw4_bf2f(kraw_bits), kacc);
        const ushort kbits = qw4_f2bf(qw4_silu(qw4_rA(kacc)));
        wk0 = wk1; wk1 = wk2; wk2 = kraw_bits;

        ushort vraw_bits = 0u;
        ushort vbits = 0u;
        if (sgi == 0u) {
            vraw_bits = mrow[ch_v];
            float vacc = 0.0f;
            vacc = fma(cwv0, qw4_bf2f(wv0), vacc);
            vacc = fma(cwv1, qw4_bf2f(wv1), vacc);
            vacc = fma(cwv2, qw4_bf2f(wv2), vacc);
            vacc = fma(cwv3, qw4_bf2f(vraw_bits), vacc);
            vbits = qw4_f2bf(qw4_silu(qw4_rA(vacc)));
            wv0 = wv1; wv1 = wv2; wv2 = vraw_bits;
            tg_v[lane] = vbits;
        }

        const float kraw = qw4_bf2f(kbits);
        const float qraw = qw4_bf2f(qbits);
        const float ks = qw4_simd_sum(kraw * kraw);
        const float qs = qw4_simd_sum(qraw * qraw);
        if (lane == 0u) {
            tg_red[0][sgi] = ks;
            tg_red[1][sgi] = qs;
        }
        const float bv = qw4_bf2f(b[ab_base_b + ulong(r) * p.b_stride + j]);
        const float bt = qw4_rA(qw4_sigmoid(bv));
        const float av = qw4_bf2f(a[ab_base_a + ulong(r) * p.a_stride + j]);
        const float gt = neg_exp_alog * qw4_softplus(av + dtb);
        const float decay = precise::exp(gt);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float ssk = ((tg_red[0][0] + tg_red[0][1]) + tg_red[0][2]) + tg_red[0][3];
        const float ssq = ((tg_red[1][0] + tg_red[1][1]) + tg_red[1][2]) + tg_red[1][3];
        tg_k[tid] = kraw * precise::rsqrt(ssk + kQw4L2Eps);
        tg_q[tid] = (qraw * precise::rsqrt(ssq + kQw4L2Eps)) * kQw4QScale;
        const float vf = qw4_bf2f(tg_v[lane]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = S[i] * decay;
            acc = fma(S[i], tg_k[kb + i], acc);
        }
        tg_part[sgi][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = ((tg_part[0][lane] + tg_part[1][lane]) + tg_part[2][lane]) + tg_part[3][lane];
        const float delta = (vf - kv) * bt;
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = fma(tg_k[kb + i], delta, S[i]);
        }

        if (p.write_out != 0u) {
            float oacc = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                oacc = fma(S[i], tg_q[kb + i], oacc);
            }
            tg_part_o[sgi][lane] = oacc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float o = ((tg_part_o[0][lane] + tg_part_o[1][lane]) + tg_part_o[2][lane]) + tg_part_o[3][lane];
                out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
            }
        }
        if (ALLOW_TAPE && p.write_tape != 0u && r + 1u < R) {
            device uchar* trow = tape + ulong(r) * p.tape_row_bytes;
            device ushort* tmix = reinterpret_cast<device ushort*>(trow + p.tape_mixed_off);
            if (sgi == 0u) {
                reinterpret_cast<device ushort*>(trow + qw4_tape_v_off(p.hk))[j * QW4_GDN_DV + v] = vbits;
                tmix[ch_v] = vraw_bits;
            }
            if (is_qk_owner) {
                reinterpret_cast<device ushort*>(trow)[hk * QW4_GDN_DK + tid] = kbits;
                tmix[ch_q] = qraw_bits;
                tmix[ch_k] = kraw_bits;
            }
            if (slice == 0u && tid == 0u) {
                reinterpret_cast<device float*>(trow + qw4_tape_g_off(p.hk, p.hv))[j] = gt;
                reinterpret_cast<device float*>(trow + qw4_tape_b_off(p.hk, p.hv))[j] = bt;
            }
        }
        if (r + 1u < R) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0u; i < 32u; ++i) {
        state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
    }
}

// Grid (4, Hv, 1) x 128. Buffers: 0..11 (12 buffers), 12 params.
kernel void qw4_gdn_conv_recurrent_gates(
    device const ushort*                     mixed          [[buffer(0)]],
    device const ushort*                     conv_state_in  [[buffer(1)]],
    device const ushort*                     conv_w         [[buffer(2)]],
    device ushort*                           conv_state_out [[buffer(3)]],
    device const ushort*                     a              [[buffer(4)]],
    device const ushort*                     b              [[buffer(5)]],
    device const ushort*                     a_log          [[buffer(6)]],
    device const ushort*                     dt_bias        [[buffer(7)]],
    device const float*                      state_in       [[buffer(8)]],
    device float*                            state_out      [[buffer(9)]],
    device ushort*                           out            [[buffer(10)]],
    device uchar*                            tape           [[buffer(11)]],
    constant Qw4GdnConvRecurrentGatesParams& p              [[buffer(12)]],
    uint3                                    tg             [[threadgroup_position_in_grid]],
    uint                                     tid            [[thread_index_in_threadgroup]],
    uint                                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                                     lane           [[thread_index_in_simdgroup]])
{
    threadgroup float  tg_k[QW4_GDN_DK];
    threadgroup float  tg_q[QW4_GDN_DK];
    threadgroup float  tg_red[2][4];
    threadgroup float  tg_part[4][32];
    threadgroup float  tg_part_o[4][32];
    threadgroup ushort tg_v[32];
    qw4_gdn_conv_recurrent_gates_body<true>(mixed, conv_state_in, conv_w, conv_state_out,
                                            a, b, a_log, dt_bias, state_in, state_out, out, tape, p,
                                            tg_k, tg_q, tg_red, tg_part, tg_part_o, tg_v, tg, tid, sgi, lane);
}

// Grid (4, Hv, B) x 128. Buffers: 0..5 (6 buffers), 6 params.
kernel void qw4_gdn_conv_recurrent_batch_gates(
    device const Qw4GdnConvBatchGatesSlot*   slots   [[buffer(0)]],
    device const ushort*                     conv_w  [[buffer(1)]],
    device const ushort*                     a       [[buffer(2)]],
    device const ushort*                     b       [[buffer(3)]],
    device const ushort*                     a_log   [[buffer(4)]],
    device const ushort*                     dt_bias [[buffer(5)]],
    constant Qw4GdnConvRecurrentGatesParams& p       [[buffer(6)]],
    uint3                                    tg      [[threadgroup_position_in_grid]],
    uint                                     tid     [[thread_index_in_threadgroup]],
    uint                                     sgi     [[simdgroup_index_in_threadgroup]],
    uint                                     lane    [[thread_index_in_simdgroup]])
{
    threadgroup float  tg_k[QW4_GDN_DK];
    threadgroup float  tg_q[QW4_GDN_DK];
    threadgroup float  tg_red[2][4];
    threadgroup float  tg_part[4][32];
    threadgroup float  tg_part_o[4][32];
    threadgroup ushort tg_v[32];
    device const Qw4GdnConvBatchGatesSlot& sl = slots[tg.z];
    qw4_gdn_conv_recurrent_gates_body<false>(sl.mixed, sl.conv_state_in, conv_w, sl.conv_state_out,
                                             a, b, a_log, dt_bias, sl.state_in, sl.state_out, sl.out, nullptr, p,
                                             tg_k, tg_q, tg_red, tg_part, tg_part_o, tg_v, tg, tid, sgi, lane);
}

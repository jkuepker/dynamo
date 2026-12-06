// shaders/qwen4/qw4_sampler.metal — Qwen4 greedy argmax, Philox4x32-10 categorical sampling and Mode B
// zero-bias speculative rejection sampling. IEEE-strict.
//
// Contract §9.6 / roadmap §9.10 / AGENTS.md §4:
//   * Greedy: argmax with the LOWEST token id on exact ties; NaN never wins (+0 == -0 -> lower id).
//   * No final logit softcap for Qwen4: `softcap = 0` disables it (the field exists only so a family that
//     needs `cap * tanh(x / cap)` can share the kernel; it is applied before temperature).
//   * Sampling: z_i = softcap(l_i) * inv_temp; categorical draws use Gumbel-max with Philox4x32-10 noise
//     (key = seed, counter = (token, position, sequence, stream tag)); uniforms are strictly inside (0, 1)
//     (24-bit lattice), so an acceptance ratio of 1 is always accepted.
//   * Mode B (T > 0 spec verify): for r = 0..K-1 accept draft d_r iff p_r(d) >= q_r(d) or u * q_r(d) < p_r(d)
//     (u ~ U(0,1)); on the first rejection emit a sample from norm(max(0, p_r - q_r)) and stop; if every draft
//     is accepted emit a bonus sample from p_K. Exact rejection sampling: zero bias.

#include "qw4_common.h"

constant uint kQw4TagSample   = 0x53414D50u; // 'SAMP'
constant uint kQw4TagAccept   = 0x41434350u; // 'ACCP'
constant uint kQw4TagResidual = 0x52455344u; // 'RESD'
constant uint kQw4TagBonus    = 0x424F4E53u; // 'BONS'

static inline bool qw4_better(float va, uint ia, float vb, uint ib) {
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib; // both NaN: total order by id
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// Deterministic argmax over a 1024-thread threadgroup (32 simdgroups). Result broadcast to all threads.
static inline void qw4_tg_argmax(thread float& bv, thread uint& bi, threadgroup float* tv, threadgroup uint* ti,
                                 uint tid, uint sg, uint lane) {
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (qw4_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint i = 1u; i < 32u; ++i) {
            if (qw4_better(tv[i], ti[i], wv, wi)) {
                wv = tv[i];
                wi = ti[i];
            }
        }
        tv[32] = wv;
        ti[32] = wi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bv = tv[32];
    bi = ti[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float qw4_softcap(float x, float cap) {
    return (cap > 0.0f) ? cap * precise::tanh(precise::divide(x, cap)) : x;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_argmax. Buffers: 0 logits F32 [R, stride] | 1 ids I32 [R] | 2 max F32 [R] | 3 params. Grid R x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_argmax(
    device const float*       logits [[buffer(0)]],
    device int*               ids    [[buffer(1)]],
    device float*             vals   [[buffer(2)]],
    constant Qw4ArgmaxParams& p      [[buffer(3)]],
    uint                      r      [[threadgroup_position_in_grid]],
    uint                      tid    [[thread_index_in_threadgroup]],
    uint                      sg     [[simdgroup_index_in_threadgroup]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tv[33];
    threadgroup uint  ti[33];
    device const float* row = logits + ulong(r) * p.stride;
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float v = row[i];
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
    if (tid == 0u) {
        ids[r] = int(bi);
        vals[r] = bv;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_sample: categorical sample of softmax(softcap(l) * inv_temp) via Gumbel-max.
// Buffers: 0 logits F32 [R, stride] | 1 ids I32 [R] | 2 params. Grid R x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_sample(
    device const float*       logits [[buffer(0)]],
    device int*               ids    [[buffer(1)]],
    constant Qw4SampleParams& p      [[buffer(2)]],
    uint                      r      [[threadgroup_position_in_grid]],
    uint                      tid    [[thread_index_in_threadgroup]],
    uint                      sg     [[simdgroup_index_in_threadgroup]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tv[33];
    threadgroup uint  ti[33];
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    device const float* row = logits + ulong(r) * p.stride;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (isnan(l) || l == -INFINITY) {
            continue;
        }
        const uint x = qw4_philox4x32_10(uint4(i, p.pos0 + r, 0u, kQw4TagSample), key).x;
        const float v = qw4_softcap(l, p.softcap) * p.inv_temp + qw4_gumbel(x);
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
    if (tid == 0u) {
        ids[r] = int(bi);
    }
}

// Row softmax statistics of z = softcap(l) * inv_temp (max + fixed-order sum of exp(z - max)).
static inline float2 qw4_row_stats(device const float* row, constant Qw4ModeBParams& p, threadgroup float* red,
                                   uint tid, uint sg, uint lane) {
    float m = -INFINITY;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (!isnan(l)) {
            m = max(m, qw4_softcap(l, p.softcap) * p.inv_temp);
        }
    }
    m = qw4_simd_max(m);
    if (lane == 0u) {
        red[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = red[0];
    for (uint i = 1u; i < 32u; ++i) {
        gm = max(gm, red[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (!isnan(l)) {
            s += precise::exp(qw4_softcap(l, p.softcap) * p.inv_temp - gm);
        }
    }
    s = qw4_simd_sum(s);
    if (lane == 0u) {
        red[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gs = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        gs += red[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return float2(gm, gs);
}

static inline float qw4_prob(float l, float2 st, constant Qw4ModeBParams& p) {
    if (isnan(l)) {
        return 0.0f;
    }
    return precise::divide(precise::exp(qw4_softcap(l, p.softcap) * p.inv_temp - st.x), st.y);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_spec_verify_mode_b. Buffers: 0 target logits F32 [n_seq, R, logit_stride] | 1 draft probs F32
//   [n_seq, R - 1, q_stride] | 2 draft ids I32 [n_seq, R - 1] | 3 out tokens I32 [n_seq, R]
//   4 out count U32 [n_seq] | 5 params. Grid n_seq x 1024. tokens[count..R-1] = -1.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_spec_verify_mode_b(
    device const float*      logits [[buffer(0)]],
    device const float*      qprobs [[buffer(1)]],
    device const int*        drafts [[buffer(2)]],
    device int*              tokens [[buffer(3)]],
    device uint*             count  [[buffer(4)]],
    constant Qw4ModeBParams& p      [[buffer(5)]],
    uint                     b      [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float red[32];
    threadgroup float tv[33];
    threadgroup uint  ti[33];
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    const uint R = max(p.rows, 1u);
    const uint K = R - 1u;
    device const float* lseq = logits + ulong(b) * R * p.logit_stride;
    device const float* qseq = qprobs + ulong(b) * K * p.q_stride;
    device int* tout = tokens + ulong(b) * R;

    for (uint r = 0u; r < K; ++r) {
        device const float* lrow = lseq + ulong(r) * p.logit_stride;
        device const float* qrow = qseq + ulong(r) * p.q_stride;
        const float2 st = qw4_row_stats(lrow, p, red, tid, sg, lane);
        const int d = drafts[ulong(b) * K + r];
        bool accept = false;
        if (d >= 0 && uint(d) < p.vocab) {
            const float pd = qw4_prob(lrow[d], st, p);
            const float qd = max(qrow[d], 0.0f);
            const float u = qw4_u01(qw4_philox4x32_10(uint4(p.pos0 + r, b, 0u, kQw4TagAccept), key).x);
            accept = (pd >= qd) || (u * qd < pd);
        }
        if (accept) {
            if (tid == 0u) {
                tout[r] = d;
            }
            continue;
        }
        // Residual resample from norm(max(0, p - q)) (Gumbel-max over log residual; p fallback if empty).
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint i = tid; i < p.vocab; i += 1024u) {
            const float res = qw4_prob(lrow[i], st, p) - max(qrow[i], 0.0f);
            if (res > 0.0f) {
                const uint x = qw4_philox4x32_10(uint4(i, p.pos0 + r, b, kQw4TagResidual), key).x;
                const float v = precise::log(res) + qw4_gumbel(x);
                if (qw4_better(v, i, bv, bi)) {
                    bv = v;
                    bi = i;
                }
            }
        }
        qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
        if (bi == 0xFFFFFFFFu) {
            for (uint i = tid; i < p.vocab; i += 1024u) {
                const float pv = qw4_prob(lrow[i], st, p);
                if (pv > 0.0f) {
                    const uint x = qw4_philox4x32_10(uint4(i, p.pos0 + r, b, kQw4TagResidual), key).x;
                    const float v = precise::log(pv) + qw4_gumbel(x);
                    if (qw4_better(v, i, bv, bi)) {
                        bv = v;
                        bi = i;
                    }
                }
            }
            qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
        }
        if (tid == 0u) {
            tout[r] = int(bi);
            for (uint j = r + 1u; j < R; ++j) {
                tout[j] = -1; // slots past `count` are defined (-1), never stale
            }
            count[b] = r + 1u;
        }
        return;
    }

    // All drafts accepted: bonus token from p_K.
    device const float* lrow = lseq + ulong(K) * p.logit_stride;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = lrow[i];
        if (isnan(l) || l == -INFINITY) {
            continue;
        }
        const uint x = qw4_philox4x32_10(uint4(i, p.pos0 + K, b, kQw4TagBonus), key).x;
        const float v = qw4_softcap(l, p.softcap) * p.inv_temp + qw4_gumbel(x);
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
    if (tid == 0u) {
        tout[K] = int(bi);
        count[b] = K + 1u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_philox_fill: out[i] = Philox4x32-10((ctr_x0 + i, ctr_y, ctr_z, ctr_w), (key_lo, key_hi)).
// Buffers: 0 out U32x4 [count] | 1 params. Grid ceil(count / 256) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_philox_fill(
    device uint4*             out [[buffer(0)]],
    constant Qw4PhiloxParams& p   [[buffer(1)]],
    uint                      i   [[thread_position_in_grid]])
{
    if (i >= p.count) {
        return;
    }
    out[i] = qw4_philox4x32_10(uint4(p.ctr_x0 + i, p.ctr_y, p.ctr_z, p.ctr_w), uint2(p.key_lo, p.key_hi));
}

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
//   * Wave 2 multi-threadgroup route (qw4_sp_chunk_stats + qw4_*_mtg_*, 64 vocab chunks per row): same contracts, CDF-
//     inversion draws with a 48-bit Philox uniform instead of Gumbel-max (see the "Wave 2 / Lane 2B" section).

#include "qw4_common.h"
#include "dyn_dq.h"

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

// Gumbel-max score of token i of row position `pos` (qw4_sample's draw; shared VERBATIM by qw4_sample and
// qw4_sample_and_probs so both kernels compile the identical expression => 0-bit identical ids).
static inline float qw4_sample_score(float l, uint i, uint pos, uint2 key, float softcap, float inv_temp) {
    const uint x = qw4_philox4x32_10(uint4(i, pos, 0u, kQw4TagSample), key).x;
    return qw4_softcap(l, softcap) * inv_temp + qw4_gumbel(x);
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
        const float v = qw4_sample_score(l, i, p.pos0 + r, key, p.softcap, p.inv_temp);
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

// ---------------------------------------------------------------------------------------------------------
// P6R qw4_sample_and_probs: ONE dispatch per MTP draft step (rows = 1..16 draft rows) that produces BOTH
//   * ids[r]  : the Gumbel-max categorical draw of qw4_sample (same Philox4x32-10 counter (i, pos0 + r, 0, 'SAMP'),
//               same key, same NaN / -inf skip, same qw4_sample_score expression, same qw4_better total order and
//               deterministic argmax) => 0-bit identical to qw4_sample for every row;
//   * q[r, :] : the exact draft distribution q = softmax(softcap(l) * inv_temp) in FP32 that Mode B needs, replacing
//               the single-threaded CPU std::exp loop over [rows, V] (qwen4_graph.cpp T > 0 MTP path).
// q semantics == that CPU loop: NaN / +-inf logits get q = 0; a row with ANY +inf logit (CPU: max = +inf) or with no
// finite logit is all zeros (sum 0 => q = 0).
// Accuracy (vs FP64 softmax, |dq| <= 1e-6): the exponent is formed as (c_i - c_max) * inv_temp with c = softcap(l)
// (NOT c_i * inv_temp - m: at |z| ~ 40 rounding z alone costs ~2e-6 on the large probabilities), exp is precise::exp,
// the per-thread sums are TwoSum-compensated (hi + lo, exact error terms survive -fno-fast-math), the cross-lane /
// cross-simdgroup reduction combines (hi, lo) pairs with TwoSum in a fixed order, and q = precise::divide(e, S).
// Three passes over the row (max + draw | exp + sum, e stored in q | q /= S); pass 2 / 3 touch only the indices the
// thread itself wrote (no barrier needed between them).
// Buffers: 0 logits F32 [rows, logit_stride] | 1 ids I32 [rows] | 2 q F32 [rows, q_stride] | 3 Qw4ModeBParams (rows,
// vocab, logit_stride, q_stride, seed, pos0, inv_temp, softcap; n_seq unused). Grid rows x 1024.
// ---------------------------------------------------------------------------------------------------------
static inline void qw4_two_sum(float a, float b, thread float& s, thread float& e) {
    s = a + b;
    const float z = s - a;
    e = (a - (s - z)) + (b - z);
}

// (hi, lo) += (bh, bl): exact TwoSum of the high parts, low parts summed (commutative in (a, b) => every lane of a
// butterfly ends with identical bits).
static inline void qw4_dd_add(thread float& hi, thread float& lo, float bh, float bl) {
    float s, e;
    qw4_two_sum(hi, bh, s, e);
    const float l = (lo + bl) + e;
    qw4_two_sum(s, l, hi, lo);
}

kernel void qw4_sample_and_probs(
    device const float*      logits [[buffer(0)]],
    device int*              ids    [[buffer(1)]],
    device float*            q      [[buffer(2)]],
    constant Qw4ModeBParams& p      [[buffer(3)]],
    uint                     r      [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tv[33];
    threadgroup uint  ti[33];
    threadgroup float red_hi[32];
    threadgroup float red_lo[32];
    threadgroup uint  red_inf[32];
    if (r >= p.rows) {
        return;  // threadgroup-uniform
    }
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    device const float* row = logits + ulong(r) * p.logit_stride;
    device float* qrow = q + ulong(r) * p.q_stride;

    // Pass 1: qw4_sample's draw (verbatim loop) + max of c = softcap(l) over finite logits + any(+inf).
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    float cmax = -INFINITY;
    uint  pinf = 0u;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        if (l == INFINITY) {
            pinf = 1u;
        } else if (isfinite(l)) {
            cmax = max(cmax, qw4_softcap(l, p.softcap));
        }
        if (isnan(l) || l == -INFINITY) {
            continue;
        }
        const float v = qw4_sample_score(l, i, p.pos0 + r, key, p.softcap, p.inv_temp);
        if (qw4_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
    if (tid == 0u) {
        ids[r] = int(bi);
    }
    cmax = qw4_simd_max(cmax);
    pinf = simd_max(pinf);
    if (lane == 0u) {
        red_hi[sg] = cmax;
        red_inf[sg] = pinf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = red_hi[0];
    uint  ginf = red_inf[0];
    for (uint i = 1u; i < 32u; ++i) {
        gm = max(gm, red_hi[i]);
        ginf = max(ginf, red_inf[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool live = ginf == 0u && gm != -INFINITY;  // threadgroup-uniform

    // Pass 2: e_i = exp((c_i - c_max) * inv_temp) into q (0 for non-finite logits / dead rows), compensated sum.
    float hi = 0.0f;
    float lo = 0.0f;
    for (uint i = tid; i < p.vocab; i += 1024u) {
        const float l = row[i];
        float e = 0.0f;
        if (live && isfinite(l)) {
            e = precise::exp((qw4_softcap(l, p.softcap) - gm) * p.inv_temp);
            float s, err;
            qw4_two_sum(hi, e, s, err);
            hi = s;
            lo += err;
        }
        qrow[i] = e;
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float oh = simd_shuffle_xor(hi, ushort(off));
        const float ol = simd_shuffle_xor(lo, ushort(off));
        qw4_dd_add(hi, lo, oh, ol);
    }
    if (lane == 0u) {
        red_hi[sg] = hi;
        red_lo[sg] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float th = red_hi[0];
    float tl = red_lo[0];
    for (uint i = 1u; i < 32u; ++i) {
        qw4_dd_add(th, tl, red_hi[i], red_lo[i]);
    }
    const float S = th + tl;

    // Pass 3: q_i = e_i / S (same indices this thread wrote in pass 2).
    if (live && S > 0.0f) {
        for (uint i = tid; i < p.vocab; i += 1024u) {
            qrow[i] = precise::divide(qrow[i], S);
        }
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

// =========================================================================================================
// Wave 2 / Lane 2B: multi-threadgroup (MTG) IEEE-strict sample_and_probs and Mode B. Each row is split into
// kQw4SpChunks = 64 contiguous vocab chunks of CS = ceil(V / 64) tokens (tail chunks may be short or empty), so a
// row runs on 64 threadgroups instead of one. The host takes this route only with a caller scratch
// (Qwen4Kernels::sample_scratch_bytes); otherwise the 1-TG kernels above run unchanged.
//
//   * Pass 1 (qw4_sp_chunk_stats, shared by both ops) writes per (row, chunk):
//       - m_c = max of c = softcap(l) over finite logits;
//       - se_c = TwoSum-compensated sum of e_i = exp((c_i - m_c) * inv_temp);
//       - the lowest +inf index.
//     Every consumer reduces the 64 records with ONE fixed-order simdgroup reduction (qw4_sp_row_reduce), so
//     these are bit-identical in every threadgroup:
//       - M = max_c m_c;
//       - S = sum_c se_c * exp((m_c - M) * inv_temp), in double-float;
//       - g_c = exp((m_c - M) * inv_temp) / S.
//   * Probabilities: q_i (sample_and_probs) and p_i (Mode B) are fl(e_i * g_c), and every MTG kernel evaluates
//     that same expression (qw4_sp_w). The error is a few ulp of q (<= ~2e-7 absolute), well inside the
//     1e-6 FP64 contract.
//   * Dead rows (any +inf logit, or no finite logit): q = p = 0. The draw is the lowest +inf index, else -1
//     (== the 1-TG Gumbel-max id when softcap == 0).
//   * Draws use CDF inversion, NOT the 1-TG Gumbel-max id (a different, equally exact, draw):
//       - A 48-bit uniform u (two Philox4x32-10 words, counter (pos0 + r, seq, kind, 'CDFS')) is scaled by the
//         double-float total.
//       - Simdgroup 0 prefix-scans the 64 double-float chunk masses to find chunk c*. These are se_c * g_c from
//         pass 1, or the residual masses from Mode B pass 2.
//       - 1024 threads prefix-scan the recomputed weights of c*'s ~V/64 tokens (bit-identical to the stored q /
//         p values). The pick is the first token whose inclusive prefix is strictly > the target, so a
//         zero-weight token is never drawn. If rounding leaves no crossing, the last positive-weight token is
//         taken.
//     The draw follows the stored distribution up to ~1e-9 relative shifts of the chunk edges. Because the
//     sample_and_probs pick needs only pass 1, it runs concurrently with the q write.
//   * Mode B: the accept test reuses the 1-TG Philox counter (pos0 + r, seq, 0, 'ACCP') and the rule
//     p >= q || u q < p, so accept chains equal the 1-TG kernel's except within FP32 rounding of the
//     boundary. Each of the 64 residual-mass threadgroups evaluates the chain redundantly (identical bits).
//     The residual / bonus token comes from the single selected row r*. rows == 1 needs only pass 1 + pick.
// =========================================================================================================
constant uint kQw4TagCdf   = 0x43444653u; // 'CDFS'
constant uint kQw4SpChunks = 64u;
constant uint kQw4SpNone   = 0xFFFFFFFFu;
constant uint kQw4SpBatch  = 4096u;       // 256 threads x 16 register-cached values (one batch when CS <= 4096)

static inline uint qw4_sp_chunk_len(uint vocab) {
    return (vocab + kQw4SpChunks - 1u) / kQw4SpChunks;
}

// 16 values at b + 256 k (k = 0..15) into registers; out of range -> NaN (never finite, never +inf). All loads are
// independent, so one memory round trip covers the whole batch.
static inline void qw4_sp_load16(device const float* row, uint b, uint i1, thread float* v) {
    _Pragma("clang loop unroll(full)")
    for (uint k = 0u; k < 16u; ++k) {
        const uint i = b + 256u * k;
        v[k] = (i < i1) ? row[i] : as_type<float>(0x7FC00000u);
    }
}

// ---- double-float (hi, lo) helpers; results normalized (hi == fl(hi + lo)) ----
static inline float2 qw4_dd_add2(float2 a, float2 b) {
    float hi = a.x;
    float lo = a.y;
    qw4_dd_add(hi, lo, b.x, b.y);
    return float2(hi, lo);
}

static inline float2 qw4_dd_norm(float a, float b) {
    float s, e;
    qw4_two_sum(a, b, s, e);
    return float2(s, e);
}

static inline float2 qw4_dd_mul_f(float2 a, float b) {
    const float p  = a.x * b;
    const float e0 = fma(a.x, b, -p);
    const float e1 = a.y * b;
    const float e  = e0 + e1;
    return qw4_dd_norm(p, e);
}

static inline float2 qw4_dd_mul(float2 a, float2 b) {
    const float p  = a.x * b.x;
    const float e0 = fma(a.x, b.x, -p);
    const float e1 = a.x * b.y;
    const float e2 = a.y * b.x;
    const float e  = e0 + (e1 + e2);
    return qw4_dd_norm(p, e);
}

static inline bool qw4_dd_gt(float2 a, float2 b) {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

// 48-bit uniform strictly inside (0, 1): (x >> 8) 2^-24 + ((y >> 8) | 1) 2^-48 (both terms exact in FP32).
static inline float2 qw4_u01_dd(uint4 x) {
    const float hi = float(x.x >> 8) * 0x1p-24f;
    const float lo = float((x.y >> 8) | 1u) * 0x1p-48f;
    return qw4_dd_norm(hi, lo);
}

// Inclusive double-float prefix over the 32 lanes (Hillis-Steele, fixed order).
static inline float2 qw4_dd_simd_scan(float2 v, uint lane) {
    for (uint off = 1u; off < 32u; off <<= 1) {
        const float oh = simd_shuffle_up(v.x, ushort(off));
        const float ol = simd_shuffle_up(v.y, ushort(off));
        if (lane >= off) {
            v = qw4_dd_add2(float2(oh, ol), v);
        }
    }
    return v;
}

// Exclusive double-float prefix = a bit-exact copy of lane - 1's inclusive prefix (0 for lane 0).
static inline float2 qw4_dd_simd_prev(float2 inc, uint lane) {
    const float ph = simd_shuffle_up(inc.x, ushort(1));
    const float pl = simd_shuffle_up(inc.y, ushort(1));
    return (lane == 0u) ? float2(0.0f) : float2(ph, pl);
}

// Chunk-level CDF step for ONE simdgroup (lane l owns chunks 2l, 2l + 1 with masses m0, m1). Picks the first chunk
// whose inclusive prefix is > u * total (mass > 0), else (rounding) the last positive chunk. Lane 0 / the winning
// lane store {c*, target relative to c*'s start, force_last} to sel (c* = kQw4SpNone when the total mass is 0).
struct Qw4CdfSel {
    uint   c;
    uint   force_last;
    float2 t;
};

static inline void qw4_cdf_chunk_sg(float2 m0, float2 m1, float2 u, uint lane, threadgroup Qw4CdfSel* sel) {
    const float2 inc = qw4_dd_simd_scan(qw4_dd_add2(m0, m1), lane);
    const float2 excl = qw4_dd_simd_prev(inc, lane);
    const float2 total = float2(simd_shuffle(inc.x, ushort(31)), simd_shuffle(inc.y, ushort(31)));
    if (!(total.x > 0.0f)) { // simdgroup-uniform
        if (lane == 0u) {
            sel->c = kQw4SpNone;
            sel->force_last = 0u;
            sel->t = float2(0.0f);
        }
        return;
    }
    const float2 t = qw4_dd_mul(u, total);
    const float2 inc0 = qw4_dd_add2(excl, m0);
    uint cand = kQw4SpNone;
    if (m0.x > 0.0f && qw4_dd_gt(inc0, t)) {
        cand = 2u * lane;
    } else if (m1.x > 0.0f && qw4_dd_gt(inc, t)) {
        cand = 2u * lane + 1u;
    }
    const uint first = simd_min(cand);
    const uint lastp = simd_max(m1.x > 0.0f ? 2u * lane + 2u : (m0.x > 0.0f ? 2u * lane + 1u : 0u));
    const bool fl = first == kQw4SpNone;
    const uint c = fl ? lastp - 1u : first;
    if (lane == c / 2u) {
        const float2 start = (c & 1u) ? inc0 : excl;
        sel->c = c;
        sel->force_last = fl ? 1u : 0u;
        sel->t = qw4_dd_add2(t, float2(-start.x, -start.y));
    }
}

// Inclusive double-float prefix of v over a 1024-thread threadgroup in tid order (ws: float2[64]). `prev` is a
// bit-exact copy of thread tid - 1's inclusive prefix (0 for tid 0), so the [prev, inc) intervals tile exactly.
static inline float2 qw4_dd_tg_scan(float2 v, thread float2& prev, threadgroup float2* ws, uint sg, uint lane) {
    float2 inc = qw4_dd_simd_scan(v, lane);
    if (lane == 31u) {
        ws[sg] = inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        ws[32u + lane] = qw4_dd_simd_scan(ws[lane], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0u) {
        inc = qw4_dd_add2(ws[32u + sg - 1u], inc);
    }
    prev = qw4_dd_simd_prev(inc, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup); // every ws[32 + sg - 1] read before ws[sg] is overwritten
    if (lane == 31u) {
        ws[sg] = inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && sg > 0u) {
        prev = ws[sg - 1u];
    }
    return inc;
}

// Token-level CDF step over [i0, i0 + n) (1024 threads; thread j owns the contiguous block [j E, j E + E)). The
// first token whose inclusive double-float prefix of w.at() is > t, else (rounding / force_last) the last
// positive-weight token, is written to *out by its owner; *out = -1 (thread 0) when every weight is 0.
// ws: float2[64], wu: uint[64]. No barrier after the write (the caller returns).
template <typename W>
static inline void qw4_cdf_pick_range(thread const W& w, uint i0, uint n, float2 t, bool force_last,
                                      device int* out, threadgroup float2* ws, threadgroup uint* wu, uint tid,
                                      uint sg, uint lane) {
    const uint E = (n + 1023u) / 1024u;
    const uint b0 = min(tid * E, n);
    const uint b1 = min(b0 + E, n);
    float hi = 0.0f;
    float lo = 0.0f;
    for (uint k = b0; k < b1; ++k) {
        float s, e;
        qw4_two_sum(hi, w.at(i0 + k), s, e);
        hi = s;
        lo += e;
    }
    const float2 v = qw4_dd_norm(hi, lo);
    float2 prev;
    const float2 inc = qw4_dd_tg_scan(v, prev, ws, sg, lane);
    const bool pos = v.x > 0.0f;
    const bool hit = !force_last && pos && qw4_dd_gt(inc, t);
    const uint f = simd_min(hit ? tid : kQw4SpNone);
    const uint l = simd_max(pos ? tid + 1u : 0u);
    if (lane == 0u) {
        wu[sg] = f;
        wu[32u + sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = wu[0];
    uint lastp = wu[32];
    for (uint i = 1u; i < 32u; ++i) {
        first = min(first, wu[i]);
        lastp = max(lastp, wu[32u + i]);
    }
    if (lastp == 0u) {
        if (tid == 0u) {
            *out = -1;
        }
        return;
    }
    const bool use_first = first != kQw4SpNone;
    if (tid == (use_first ? first : lastp - 1u)) {
        float2 run = prev;
        uint pick = kQw4SpNone;
        uint last = kQw4SpNone;
        for (uint k = b0; k < b1; ++k) {
            const float x = w.at(i0 + k);
            if (x > 0.0f) {
                last = i0 + k;
                run = qw4_dd_add2(run, float2(x, 0.0f));
                if (use_first && pick == kQw4SpNone && qw4_dd_gt(run, t)) {
                    pick = i0 + k;
                }
            }
        }
        *out = int((pick != kQw4SpNone) ? pick : last);
    }
}

// One simdgroup reduces the 64 chunk records of a row (lane l: chunks l, l + 32) to M (max finite softcap(l)),
// S (double-float sum_c se_c exp((m_c - M) inv_temp)) and pinf (lowest +inf index). Butterfly order => the same
// bits on every lane and in every threadgroup.
static inline void qw4_sp_row_reduce(device const uint4* st, float inv_temp, uint lane, thread float& M,
                                     thread float2& S, thread uint& pinf) {
    const uint4 a = st[lane];
    const uint4 b = st[lane + 32u];
    const float ma = as_type<float>(a.x);
    const float mb = as_type<float>(b.x);
    M = qw4_simd_max(max(ma, mb));
    pinf = simd_min(min(a.w, b.w));
    float hi = 0.0f;
    float lo = 0.0f;
    if (M != -INFINITY) {
        if (ma != -INFINITY) {
            const float2 ca = qw4_dd_mul_f(float2(as_type<float>(a.y), as_type<float>(a.z)),
                                           precise::exp((ma - M) * inv_temp));
            hi = ca.x;
            lo = ca.y;
        }
        if (mb != -INFINITY) {
            const float2 cb = qw4_dd_mul_f(float2(as_type<float>(b.y), as_type<float>(b.z)),
                                           precise::exp((mb - M) * inv_temp));
            qw4_dd_add(hi, lo, cb.x, cb.y);
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float oh = simd_shuffle_xor(hi, ushort(off));
        const float ol = simd_shuffle_xor(lo, ushort(off));
        qw4_dd_add(hi, lo, oh, ol);
    }
    S = float2(hi, lo);
}

// 256-thread fixed-order double-float threadgroup sum (rh / rl: float[8]); result valid in tid 0 only.
static inline float2 qw4_dd_tg_sum256(float hi, float lo, threadgroup float* rh, threadgroup float* rl, uint tid,
                                      uint sg, uint lane) {
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float oh = simd_shuffle_xor(hi, ushort(off));
        const float ol = simd_shuffle_xor(lo, ushort(off));
        qw4_dd_add(hi, lo, oh, ol);
    }
    if (lane == 0u) {
        rh[sg] = hi;
        rl[sg] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float th = 0.0f;
    float tl = 0.0f;
    if (tid == 0u) {
        th = rh[0];
        tl = rl[0];
        for (uint k = 1u; k < 8u; ++k) {
            qw4_dd_add(th, tl, rh[k], rl[k]);
        }
    }
    return float2(th, tl);
}

// Per-chunk probability scale g_c = exp((m_c - M) inv_temp) / S (0 for a chunk without finite logits).
static inline float qw4_sp_scale(uint4 st, float M, float Sf, float inv_temp) {
    const float mc = as_type<float>(st.x);
    return (mc == -INFINITY) ? 0.0f : precise::divide(precise::exp((mc - M) * inv_temp), Sf);
}

// Chunk-relative weight e_i = exp((softcap(l) - m_c) inv_temp): pass 1's se_c summand, bit for bit.
static inline float qw4_sp_e(float l, float mc, float inv_temp, float softcap) {
    return precise::exp((qw4_softcap(l, softcap) - mc) * inv_temp);
}

// Probability of a token of chunk (m_c, g_c) in a live row: q_i (sample_and_probs) == p_i (Mode B) = fl(e_i * g_c),
// 0 for non-finite logits. Every MTG kernel evaluates exactly this expression.
static inline float qw4_sp_w(float l, float mc, float g, float inv_temp, float softcap) {
    if (!isfinite(l)) {
        return 0.0f;
    }
    const float e = qw4_sp_e(l, mc, inv_temp, softcap);
    return e * g;
}

// Double-float mass of chunk c (= se_c * g_c ~ sum of its fl(e_i g_c) to ~1e-9 relative).
static inline float2 qw4_sp_mass(uint4 st, float M, float Sf, float inv_temp) {
    return qw4_dd_mul_f(float2(as_type<float>(st.y), as_type<float>(st.z)), qw4_sp_scale(st, M, Sf, inv_temp));
}

struct Qw4SpRow {
    float M;
    float Sf;
    uint  pinf;
    bool  live; // no +inf logit and at least one finite logit
};

static inline Qw4SpRow qw4_sp_row(device const uint4* st, float inv_temp, uint lane) {
    Qw4SpRow r;
    float2 S;
    qw4_sp_row_reduce(st, inv_temp, lane, r.M, S, r.pinf);
    r.Sf = S.x + S.y;
    r.live = r.pinf == kQw4SpNone && r.M != -INFINITY;
    return r;
}

// ---------------------------------------------------------------------------------------------------------
// Pass 1 (both ops): qw4_sp_chunk_stats. Buffers: 0 logits F32 [G, logit_stride] | 1 stats U32x4 [G, 64]
//   (m_c bits, se_hi bits, se_lo bits, lowest +inf index) | 2 Qw4ModeBParams. Grid (64, G) x 256, G = rows x n_seq.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_sp_chunk_stats(
    device const float*      logits [[buffer(0)]],
    device uint4*            stats  [[buffer(1)]],
    constant Qw4ModeBParams& p      [[buffer(2)]],
    uint2                    tgp    [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float rm[8];
    threadgroup uint  ru[8];
    threadgroup float rh[8];
    threadgroup float rl[8];
    const uint c = tgp.x;
    const uint g = tgp.y;
    const uint CS = qw4_sp_chunk_len(p.vocab);
    const uint i0 = min(c * CS, p.vocab);
    const uint i1 = min(i0 + CS, p.vocab);
    device const float* row = logits + ulong(g) * p.logit_stride;
    float v[16];
    float cm = -INFINITY;
    uint  pi = kQw4SpNone;
    for (uint b = i0 + tid; b < i1; b += kQw4SpBatch) {
        qw4_sp_load16(row, b, i1, v);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < 16u; ++k) {
            if (v[k] == INFINITY) {
                pi = min(pi, b + 256u * k);
            } else if (isfinite(v[k])) {
                cm = max(cm, qw4_softcap(v[k], p.softcap));
            }
        }
    }
    cm = qw4_simd_max(cm);
    pi = simd_min(pi);
    if (lane == 0u) {
        rm[sg] = cm;
        ru[sg] = pi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = rm[0];
    uint  pm = ru[0];
    for (uint k = 1u; k < 8u; ++k) {
        m = max(m, rm[k]);
        pm = min(pm, ru[k]);
    }
    float hi = 0.0f;
    float lo = 0.0f;
    if (m != -INFINITY) {
        for (uint b = i0 + tid; b < i1; b += kQw4SpBatch) {
            if (CS > kQw4SpBatch) {
                qw4_sp_load16(row, b, i1, v); // else: v still holds this thread's only batch
            }
            _Pragma("clang loop unroll(full)")
            for (uint k = 0u; k < 16u; ++k) {
                if (isfinite(v[k])) {
                    const float e = qw4_sp_e(v[k], m, p.inv_temp, p.softcap);
                    float s, err;
                    qw4_two_sum(hi, e, s, err);
                    hi = s;
                    lo += err;
                }
            }
        }
    }
    const float2 se = qw4_dd_tg_sum256(hi, lo, rh, rl, tid, sg, lane);
    if (tid == 0u) {
        stats[ulong(g) * kQw4SpChunks + c] = uint4(as_type<uint>(m), as_type<uint>(se.x), as_type<uint>(se.y), pm);
    }
}

// ---------------------------------------------------------------------------------------------------------
// sample_and_probs pass 2a: qw4_sample_and_probs_mtg_q. q[r, chunk c] = fl(e_i g_c) (0 on dead rows / non-finite
// logits). Buffers: 0 logits | 1 q F32 [rows, q_stride] | 2 stats | 3 params. Grid (64, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_sample_and_probs_mtg_q(
    device const float*      logits [[buffer(0)]],
    device float*            q      [[buffer(1)]],
    device const uint4*      stats  [[buffer(2)]],
    constant Qw4ModeBParams& p      [[buffer(3)]],
    uint2                    tgp    [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float hdr[3];
    const uint c = tgp.x;
    const uint r = tgp.y;
    const uint CS = qw4_sp_chunk_len(p.vocab);
    const uint i0 = min(c * CS, p.vocab);
    const uint i1 = min(i0 + CS, p.vocab);
    device const float* row = logits + ulong(r) * p.logit_stride;
    device float* qrow = q + ulong(r) * p.q_stride;
    device const uint4* st = stats + ulong(r) * kQw4SpChunks;
    float v[16];
    const uint b0 = i0 + tid;
    if (CS <= kQw4SpBatch && b0 < i1) {
        qw4_sp_load16(row, b0, i1, v); // issued before the row reduction: overlaps its latency
    }
    if (sg == 0u) {
        const Qw4SpRow rw = qw4_sp_row(st, p.inv_temp, lane);
        if (lane == 0u) {
            hdr[0] = rw.M;
            hdr[1] = rw.Sf;
            hdr[2] = rw.live ? 1.0f : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool  live = hdr[2] != 0.0f; // threadgroup-uniform
    const uint4 stc = st[c];
    const float mc = as_type<float>(stc.x);
    const float g = live ? qw4_sp_scale(stc, hdr[0], hdr[1], p.inv_temp) : 0.0f;
    for (uint b = b0; b < i1; b += kQw4SpBatch) {
        if (CS > kQw4SpBatch) {
            qw4_sp_load16(row, b, i1, v);
        }
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < 16u; ++k) {
            const uint i = b + 256u * k;
            if (i < i1) {
                qrow[i] = live ? qw4_sp_w(v[k], mc, g, p.inv_temp, p.softcap) : 0.0f;
            }
        }
    }
}

// sample_and_probs weights: the stored q value, recomputed bit for bit from the logit.
struct Qw4CdfWq {
    device const float* l;
    float mc;
    float g;
    float inv_temp;
    float softcap;
    float at(uint i) const { return qw4_sp_w(l[i], mc, g, inv_temp, softcap); }
};

// ---------------------------------------------------------------------------------------------------------
// sample_and_probs pass 2b: qw4_sample_and_probs_mtg_pick (no dependency on 2a: runs concurrently with it). CDF draw
// of ids[r]: simdgroup 0 picks the chunk from the pass-1 masses se_c g_c, 1024 threads its token over the recomputed
// q values. Buffers: 0 logits | 1 ids I32 [rows] | 2 stats | 3 params. Grid rows x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_sample_and_probs_mtg_pick(
    device const float*      logits [[buffer(0)]],
    device int*              ids    [[buffer(1)]],
    device const uint4*      stats  [[buffer(2)]],
    constant Qw4ModeBParams& p      [[buffer(3)]],
    uint                     r      [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float2    ws[64];
    threadgroup uint      wu[64];
    threadgroup Qw4CdfSel sel[1];
    threadgroup float     hdr[2];
    device const uint4* st = stats + ulong(r) * kQw4SpChunks;
    if (sg == 0u) {
        const Qw4SpRow rw = qw4_sp_row(st, p.inv_temp, lane);
        if (!rw.live) { // dead row: lowest +inf index, else -1
            if (lane == 0u) {
                ids[r] = (rw.pinf == kQw4SpNone) ? -1 : int(rw.pinf);
                sel[0].c = kQw4SpNone;
            }
        } else {
            const uint4 x = qw4_philox4x32_10(uint4(p.pos0 + r, 0u, 0u, kQw4TagCdf), uint2(p.seed_lo, p.seed_hi));
            qw4_cdf_chunk_sg(qw4_sp_mass(st[2u * lane], rw.M, rw.Sf, p.inv_temp),
                             qw4_sp_mass(st[2u * lane + 1u], rw.M, rw.Sf, p.inv_temp), qw4_u01_dd(x), lane, sel);
            if (lane == 0u) {
                hdr[0] = rw.M;
                hdr[1] = rw.Sf;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && sel[0].c == kQw4SpNone) {
                ids[r] = -1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = sel[0].c;
    if (c == kQw4SpNone) {
        return; // threadgroup-uniform
    }
    const uint4 stc = st[c];
    Qw4CdfWq w;
    w.l = logits + ulong(r) * p.logit_stride;
    w.mc = as_type<float>(stc.x);
    w.g = qw4_sp_scale(stc, hdr[0], hdr[1], p.inv_temp);
    w.inv_temp = p.inv_temp;
    w.softcap = p.softcap;
    const uint CS = qw4_sp_chunk_len(p.vocab);
    const uint i0 = c * CS;
    qw4_cdf_pick_range(w, i0, min(i0 + CS, p.vocab) - i0, sel[0].t, sel[0].force_last != 0u, ids + r, ws, wu, tid, sg,
                       lane);
}

// Mode B weights of the selected row r* in chunk (m_c, g_c): p_i, or the residual max(0, p_i - max(q_i, 0)).
struct Qw4CdfWmb {
    device const float* l;
    device const float* q;
    float mc;
    float g;
    float inv_temp;
    float softcap;
    bool  res;
    float at(uint i) const {
        const float pv = qw4_sp_w(l[i], mc, g, inv_temp, softcap);
        if (!res) {
            return pv;
        }
        const float d = pv - max(q[i], 0.0f);
        return d > 0.0f ? d : 0.0f;
    }
};

// ---------------------------------------------------------------------------------------------------------
// Mode B pass 2 (K >= 1): qw4_spec_verify_mode_b_mtg_mass. Each threadgroup (c, b) first re-derives sequence b's
// chain. All 64 threadgroups get identical bits:
//   - simdgroup sg reduces rows sg, sg + 8 to their statistics;
//   - lane r < K of simdgroup 0 decides draft r with the 1-TG Philox counter / rule, p(d) = fl(e_d g_c(d)) (a dead
//     row always rejects);
//   - r* = the first rejection (K if none).
// Threadgroup c == 0 writes tokens[b, 0..r*-1] = drafts, tokens[b, r*+1..R-1] = -1, count[b] = r* + 1 and
// rec[b] = (r*, 0, 0, 0). If r* < K and row r* is live, threadgroup c then writes chunk c's double-float residual
// mass sum max(0, p_i - max(q_i, 0)) (the bonus / p fallback uses the pass-1 masses instead).
// Buffers: 0 logits | 1 q probs | 2 drafts | 3 tokens | 4 count | 5 stats | 6 rec U32x4 [n_seq, 2] | 7 mass F32x4
// [n_seq, 64] (res_hi, res_lo, 0, 0) | 8 params. Grid (64, n_seq) x 256. rows <= 16.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_spec_verify_mode_b_mtg_mass(
    device const float*      logits [[buffer(0)]],
    device const float*      qprobs [[buffer(1)]],
    device const int*        drafts [[buffer(2)]],
    device int*              tokens [[buffer(3)]],
    device uint*             count  [[buffer(4)]],
    device const uint4*      stats  [[buffer(5)]],
    device uint4*            rec    [[buffer(6)]],
    device float4*           mass   [[buffer(7)]],
    constant Qw4ModeBParams& p      [[buffer(8)]],
    uint2                    tgp    [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float rm[16];
    threadgroup float rsf[16];
    threadgroup uint  rp[16];
    threadgroup uint  rsel[1];
    threadgroup float rh[8];
    threadgroup float rl[8];
    const uint c = tgp.x;
    const uint b = tgp.y;
    const uint R = clamp(p.rows, 1u, 16u);
    const uint K = R - 1u;
    const uint CS = qw4_sp_chunk_len(p.vocab);
    device const uint4* sb = stats + ulong(b) * R * kQw4SpChunks;
    for (uint r = sg; r < R; r += 8u) { // simdgroup-uniform
        const Qw4SpRow rw = qw4_sp_row(sb + ulong(r) * kQw4SpChunks, p.inv_temp, lane);
        if (lane == 0u) {
            rm[r] = rw.M;
            rsf[r] = rw.Sf;
            rp[r] = rw.live ? kQw4SpNone : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bool rej = false;
        if (lane < K) {
            const uint r = lane;
            const int d = drafts[ulong(b) * K + r];
            bool accept = false;
            if (d >= 0 && uint(d) < p.vocab) {
                float pd = 0.0f;
                if (rp[r] == kQw4SpNone) { // live row
                    const uint4 sd = sb[ulong(r) * kQw4SpChunks + uint(d) / CS];
                    const float l = logits[(ulong(b) * R + r) * p.logit_stride + uint(d)];
                    pd = qw4_sp_w(l, as_type<float>(sd.x), qw4_sp_scale(sd, rm[r], rsf[r], p.inv_temp), p.inv_temp,
                                  p.softcap);
                }
                const float qd = max(qprobs[(ulong(b) * K + r) * p.q_stride + uint(d)], 0.0f);
                const float u = qw4_u01(qw4_philox4x32_10(uint4(p.pos0 + r, b, 0u, kQw4TagAccept),
                                                          uint2(p.seed_lo, p.seed_hi)).x);
                // A dead target row (p == 0 everywhere) always rejects, even when q(d) == 0 (== the 1-TG kernel,
                // whose p is NaN there).
                accept = rp[r] == kQw4SpNone && ((pd >= qd) || (u * qd < pd));
            }
            rej = !accept;
        }
        const uint rstar = min(simd_min(rej ? lane : kQw4SpNone), K);
        if (lane == 0u) {
            rsel[0] = rstar;
        }
        if (c == 0u) {
            device int* tout = tokens + ulong(b) * R;
            if (lane < rstar) {
                tout[lane] = drafts[ulong(b) * K + lane];
            } else if (lane > rstar && lane < R) {
                tout[lane] = -1; // slots past `count` are defined (-1), never stale
            }
            if (lane == 0u) {
                count[b] = rstar + 1u;
                rec[b] = uint4(rstar, 0u, 0u, 0u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rs = rsel[0];
    if (rs >= K || rp[rs] != kQw4SpNone) {
        return; // bonus / dead row r*: the pick needs no residual masses (threadgroup-uniform)
    }
    const uint4 stc = sb[ulong(rs) * kQw4SpChunks + c];
    const float mc = as_type<float>(stc.x);
    const float g = qw4_sp_scale(stc, rm[rs], rsf[rs], p.inv_temp);
    device const float* lrow = logits + (ulong(b) * R + rs) * p.logit_stride;
    device const float* qrow = qprobs + (ulong(b) * K + rs) * p.q_stride;
    const uint i0 = min(c * CS, p.vocab);
    const uint i1 = min(i0 + CS, p.vocab);
    float hi = 0.0f;
    float lo = 0.0f;
    float v[16];
    float qv[16];
    for (uint bb = i0 + tid; bb < i1; bb += kQw4SpBatch) {
        qw4_sp_load16(lrow, bb, i1, v);
        qw4_sp_load16(qrow, bb, i1, qv);
        _Pragma("clang loop unroll(full)")
        for (uint k = 0u; k < 16u; ++k) {
            const float d = qw4_sp_w(v[k], mc, g, p.inv_temp, p.softcap) - max(qv[k], 0.0f);
            const float rv = d > 0.0f ? d : 0.0f;
            float s, err;
            qw4_two_sum(hi, rv, s, err);
            hi = s;
            lo += err;
        }
    }
    const float2 rmass = qw4_dd_tg_sum256(hi, lo, rh, rl, tid, sg, lane);
    if (tid == 0u) {
        mass[ulong(b) * kQw4SpChunks + c] = float4(rmass.x, rmass.y, 0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Mode B pass 3: qw4_spec_verify_mode_b_mtg_pick. tokens[b, r*] = CDF draw (Philox (pos0 + r*, b, 1 | 2, 'CDFS'))
// from the residual of row r* (r* < K, pass-2 masses), from p_{r*} if that residual is empty, from p_K when r* == K
// (pass-1 masses se_c g_c); a dead row r* emits its lowest +inf index, else -1. K == 0 (rows == 1) runs without pass
// 2: r* = 0 and count[b] = 1 are written here. Buffers: 0 logits | 1 q probs | 2 tokens | 3 count | 4 stats | 5 rec |
// 6 mass | 7 params. Grid n_seq x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_spec_verify_mode_b_mtg_pick(
    device const float*      logits [[buffer(0)]],
    device const float*      qprobs [[buffer(1)]],
    device int*              tokens [[buffer(2)]],
    device uint*             count  [[buffer(3)]],
    device const uint4*      stats  [[buffer(4)]],
    device const uint4*      rec    [[buffer(5)]],
    device const float4*     mass   [[buffer(6)]],
    constant Qw4ModeBParams& p      [[buffer(7)]],
    uint                     b      [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float2    ws[64];
    threadgroup uint      wu[64];
    threadgroup Qw4CdfSel sel[1];
    threadgroup float     hdr[2];
    threadgroup uint      ures[1];
    const uint R = clamp(p.rows, 1u, 16u);
    const uint K = R - 1u;
    const uint rs = (K == 0u) ? 0u : rec[b].x;
    device int* tout = tokens + ulong(b) * R;
    device const uint4* st = stats + (ulong(b) * R + rs) * kQw4SpChunks;
    if (sg == 0u) {
        if (K == 0u && lane == 0u) {
            count[b] = 1u;
        }
        const Qw4SpRow rw = qw4_sp_row(st, p.inv_temp, lane);
        if (!rw.live) {
            if (lane == 0u) {
                tout[rs] = (rw.pinf == kQw4SpNone) ? -1 : int(rw.pinf);
                sel[0].c = kQw4SpNone;
            }
        } else {
            float2 m0 = qw4_sp_mass(st[2u * lane], rw.M, rw.Sf, p.inv_temp);
            float2 m1 = qw4_sp_mass(st[2u * lane + 1u], rw.M, rw.Sf, p.inv_temp);
            bool use_res = false;
            if (rs < K) { // residual unless its mass is 0 (=> p_{r*}, the 1-TG fallback)
                device const float4* mb = mass + ulong(b) * kQw4SpChunks;
                const float2 a0 = mb[2u * lane].xy;
                const float2 a1 = mb[2u * lane + 1u].xy;
                float th = a0.x;
                float tl = a0.y;
                qw4_dd_add(th, tl, a1.x, a1.y);
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float oh = simd_shuffle_xor(th, ushort(off));
                    const float ol = simd_shuffle_xor(tl, ushort(off));
                    qw4_dd_add(th, tl, oh, ol);
                }
                use_res = th > 0.0f; // simdgroup-uniform (butterfly => identical bits on every lane)
                if (use_res) {
                    m0 = a0;
                    m1 = a1;
                }
            }
            const uint4 x = qw4_philox4x32_10(uint4(p.pos0 + rs, b, rs < K ? 1u : 2u, kQw4TagCdf),
                                              uint2(p.seed_lo, p.seed_hi));
            qw4_cdf_chunk_sg(m0, m1, qw4_u01_dd(x), lane, sel);
            if (lane == 0u) {
                hdr[0] = rw.M;
                hdr[1] = rw.Sf;
                ures[0] = use_res ? 1u : 0u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && sel[0].c == kQw4SpNone) {
                tout[rs] = -1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = sel[0].c;
    if (c == kQw4SpNone) {
        return; // threadgroup-uniform
    }
    const uint4 stc = st[c];
    Qw4CdfWmb w;
    w.l = logits + (ulong(b) * R + rs) * p.logit_stride;
    w.q = (rs < K) ? qprobs + (ulong(b) * K + rs) * p.q_stride : qprobs;
    w.mc = as_type<float>(stc.x);
    w.g = qw4_sp_scale(stc, hdr[0], hdr[1], p.inv_temp);
    w.inv_temp = p.inv_temp;
    w.softcap = p.softcap;
    w.res = ures[0] != 0u;
    const uint CS = qw4_sp_chunk_len(p.vocab);
    const uint i0 = c * CS;
    qw4_cdf_pick_range(w, i0, min(i0 + CS, p.vocab) - i0, sel[0].t, sel[0].force_last != 0u, tout + rs, ws, wu, tid,
                       sg, lane);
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

// ---------------------------------------------------------------------------------------------------------
// Phase H / P6i: Fused greedy DynamoQ WHT-INT8 lm_head + argmax (R = 1..16, 0-bit == dyn_dq_gemv_i8 + qw4_argmax).
// Eliminates writing and reading R x vocab FP32 logits + intermediate barrier.
// Stage 1: qw4_dq_lm_head_argmax_i8 (NSG = 8 => 256 threads/TG, 32 rows/TG, 0-bit exact).
//   R = 1, 2, 3..4 use the RMAX = 1 / 2 / 4 instantiations (row_base == 0, code unchanged); R = 5..8 use RMAX = 8;
//   R = 9..16 run two 8-row waves on a 2D grid (tg.y = 0 -> rows 0..7, tg.y = 1 -> rows 8..R-1) of the SAME
//   RMAX = 8 body (every row's accumulation is independent of R / wave, so rows stay bit-identical).
//   Buffers: 0 w (I8 [N, K]) | 1 s (F16|BF16 [N, K/G]) | 2 x~ (F32 [R, x_stride])
//            3 blk_val (F32 [R, n_blocks]) | 4 blk_id (U32 [R, n_blocks]) | 5 params.
//   Grid: (n_blocks, R > 8 ? 2 : 1, 1) x 256 threads.
// Stage 2: qw4_dq_lm_head_argmax_stage2.
//   Buffers: 0 blk_val | 1 blk_id | 2 out_id (I32 [R]) | 3 out_val (F32 [R]) | 4 params.
//   Grid: (R, 1, 1) x 1024 threads.
// ---------------------------------------------------------------------------------------------------------
struct Qw4DqHeadArgmaxParams {
    uint N;
    uint K;
    uint G;
    uint R;
    uint x_stride;
    uint n_blocks;
    uint mode;
    uint pad0;
};

template <uint RMAX, bool FULL_R = (RMAX == 1u)>
static inline void qw4_dq_head_argmax_run(device const uchar* w, device const ushort* s, device const float* xt,
                                          device float* blk_val, device uint* blk_id,
                                          constant Qw4DqHeadArgmaxParams& p, uint2 tgp, uint sg, uint lane,
                                          threadgroup float* tv, threadgroup uint* ti) {
    constexpr uint NSG = 8u;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint tg = tgp.x;
    // Only the RMAX = 8 body is launched as a 2-wave grid; RMAX <= 4 keeps row_base == 0 and R == clamp(p.R, 1, RMAX).
    const uint row_base = (RMAX == 8u) ? tgp.y * 8u : 0u;
    if (row_base >= max(p.R, 1u)) {
        return; // uniform per threadgroup, before any barrier
    }
    const uint R = (RMAX == 8u) ? min(p.R - row_base, 8u) : clamp(p.R, 1u, RMAX);
    const uint CPT = K / 16u;
    uint LG = 8u;
    while (LG > CPT && LG > 1u) {
        LG >>= 1;
    }
    const uint SLOTS = 32u / LG;
    const uint ROWS_TG = NSG * SLOTS;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n = tg * ROWS_TG + sg * SLOTS + slot;
    const bool ok = n < N;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);

    float acc[RMAX];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RMAX; ++r) {
        acc[r] = 0.0f;
    }
    for (uint c = li; c < CPT; c += LG) {
        const uint k0 = c * 16u;
        const uint g = k0 / G;
        const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(K) + ulong(c) * 16ul)
                            : uint4(0u);
        const float sc = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
        const half4 h0 = half4(as_type<char4>(wv.x));
        const half4 h1 = half4(as_type<char4>(wv.y));
        const half4 h2 = half4(as_type<char4>(wv.z));
        const half4 h3 = half4(as_type<char4>(wv.w));
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            if (FULL_R || r < R) {
                device const float4* xp =
                    reinterpret_cast<device const float4*>(xt + ulong(row_base + r) * ulong(p.x_stride) + k0);
                float4 p4 = float4(0.0f);
                p4 = fma(float4(h0), xp[0], p4);
                p4 = fma(float4(h1), xp[1], p4);
                p4 = fma(float4(h2), xp[2], p4);
                p4 = fma(float4(h3), xp[3], p4);
                const float d = (p4.x + p4.y) + (p4.z + p4.w);
                acc[r] = fma(d, sc, acc[r]);
            }
        }
    }
    // Cross-simdgroup reduction through tv / ti (32 entries each): rows are reduced RH (<= 4) at a time, so the
    // RMAX <= 4 bodies keep exactly one pass (and the original 8 * RMAX layout); RMAX = 8 does two 4-row halves.
    constexpr uint RH = (RMAX > 4u) ? 4u : RMAX;
    constexpr uint NH = RMAX / RH;
    const uint tid = sg * 32u + lane;
    _Pragma("clang loop unroll(full)")
    for (uint hf = 0u; hf < NH; ++hf) {
        _Pragma("clang loop unroll(full)")
        for (uint rr = 0u; rr < RH; ++rr) {
            const uint r = hf * RH + rr;
            if (FULL_R || r < R) {
                float v = acc[r];
                for (uint o = 1u; o < LG; o <<= 1) {
                    v += simd_shuffle_xor(v, ushort(o));
                }
                float bvr = (li == 0u && ok) ? v : as_type<float>(0x7FC00000u);
                uint  bir = (li == 0u && ok) ? n : 0xFFFFFFFFu;
                for (uint o = 16u; o >= LG; o >>= 1) {
                    const float ov = simd_shuffle_xor(bvr, ushort(o));
                    const uint  oi = simd_shuffle_xor(bir, ushort(o));
                    if (qw4_better(ov, oi, bvr, bir)) {
                        bvr = ov;
                        bir = oi;
                    }
                }
                if (lane == 0u) {
                    tv[sg * RH + rr] = bvr;
                    ti[sg * RH + rr] = bir;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rem = (R > hf * RH) ? min(R - hf * RH, RH) : 0u;
        if (tid < rem) {
            float wv = tv[tid];
            uint  wi = ti[tid];
            for (uint ss = 1u; ss < NSG; ++ss) {
                const float ov = tv[ss * RH + tid];
                const uint  oi = ti[ss * RH + tid];
                if (qw4_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            blk_val[ulong(row_base + hf * RH + tid) * ulong(p.n_blocks) + tg] = wv;
            blk_id[ulong(row_base + hf * RH + tid) * ulong(p.n_blocks) + tg] = wi;
        }
        if (hf + 1u < NH) {
            threadgroup_barrier(mem_flags::mem_threadgroup); // tv / ti are reused by the next half
        }
    }
}

kernel void qw4_dq_lm_head_argmax_i8(
    device const uchar*           w       [[buffer(0)]],
    device const ushort*          s       [[buffer(1)]],
    device const float*           xt      [[buffer(2)]],
    device float*                 blk_val [[buffer(3)]],
    device uint*                  blk_id  [[buffer(4)]],
    constant Qw4DqHeadArgmaxParams& p     [[buffer(5)]],
    uint2                         tg      [[threadgroup_position_in_grid]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[32];
    threadgroup uint  ti[32];
    const uint R = p.R;
    if (R <= 1u) {
        qw4_dq_head_argmax_run<1u>(w, s, xt, blk_val, blk_id, p, tg, sg, lane, tv, ti);
    } else if (R == 2u) {
        qw4_dq_head_argmax_run<2u>(w, s, xt, blk_val, blk_id, p, tg, sg, lane, tv, ti);
    } else if (R <= 4u) {
        qw4_dq_head_argmax_run<4u>(w, s, xt, blk_val, blk_id, p, tg, sg, lane, tv, ti);
    } else {
        qw4_dq_head_argmax_run<8u, false>(w, s, xt, blk_val, blk_id, p, tg, sg, lane, tv, ti);
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6m: qw4_dq_lm_head_argmax_i8_r8 — 2D row-tiled stage 1 for R = 1..16 (0-bit == dyn_dq_gemv_i8 + qw4_argmax and
// == qw4_dq_lm_head_argmax_i8). Each threadgroup owns 2 rows (row_base = tg.y * 2): a full tile runs the 2-row body
// (two accumulators, the RMAX = 2 register footprint), an odd tail tile runs the 1-row body (never reads x~ row
// row_base + 1 nor writes its block winners). Per (row, vocab n) arithmetic, the LG-lane xor sum, the slot argmax
// and the cross-simdgroup qw4_better reduction are line-for-line qw4_dq_head_argmax_run.
// Buffers / params: as qw4_dq_lm_head_argmax_i8 (0 w | 1 s | 2 x~ | 3 blk_val [R, n_blocks] | 4 blk_id | 5 params).
// Grid: (n_blocks, ceil(R / 2), 1) x 256 threads; stage 2 = qw4_dq_lm_head_argmax_stage2, grid (R, 1, 1) x 1024.
// ---------------------------------------------------------------------------------------------------------
template <uint RT>
static inline void qw4_dq_head_argmax_r2_run(device const uchar* w, device const ushort* s, device const float* xt,
                                             device float* blk_val, device uint* blk_id,
                                             constant Qw4DqHeadArgmaxParams& p, uint tg, uint row_base, uint sg,
                                             uint lane, threadgroup float* tv, threadgroup uint* ti) {
    constexpr uint NSG = 8u;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint CPT = K / 16u;
    uint LG = 8u;
    while (LG > CPT && LG > 1u) {
        LG >>= 1;
    }
    const uint SLOTS = 32u / LG;
    const uint ROWS_TG = NSG * SLOTS;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n = tg * ROWS_TG + sg * SLOTS + slot;
    const bool ok = n < N;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);

    float acc[RT];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        acc[r] = 0.0f;
    }
    for (uint c = li; c < CPT; c += LG) {
        const uint k0 = c * 16u;
        const uint g = k0 / G;
        const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(K) + ulong(c) * 16ul)
                            : uint4(0u);
        const float sc = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
        const half4 h0 = half4(as_type<char4>(wv.x));
        const half4 h1 = half4(as_type<char4>(wv.y));
        const half4 h2 = half4(as_type<char4>(wv.z));
        const half4 h3 = half4(as_type<char4>(wv.w));
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            device const float4* xp =
                reinterpret_cast<device const float4*>(xt + ulong(row_base + r) * ulong(p.x_stride) + k0);
            float4 p4 = float4(0.0f);
            p4 = fma(float4(h0), xp[0], p4);
            p4 = fma(float4(h1), xp[1], p4);
            p4 = fma(float4(h2), xp[2], p4);
            p4 = fma(float4(h3), xp[3], p4);
            const float d = (p4.x + p4.y) + (p4.z + p4.w);
            acc[r] = fma(d, sc, acc[r]);
        }
    }
    const uint tid = sg * 32u + lane;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        float v = acc[r];
        for (uint o = 1u; o < LG; o <<= 1) {
            v += simd_shuffle_xor(v, ushort(o));
        }
        float bvr = (li == 0u && ok) ? v : as_type<float>(0x7FC00000u);
        uint  bir = (li == 0u && ok) ? n : 0xFFFFFFFFu;
        for (uint o = 16u; o >= LG; o >>= 1) {
            const float ov = simd_shuffle_xor(bvr, ushort(o));
            const uint  oi = simd_shuffle_xor(bir, ushort(o));
            if (qw4_better(ov, oi, bvr, bir)) {
                bvr = ov;
                bir = oi;
            }
        }
        if (lane == 0u) {
            tv[sg * 2u + r] = bvr;
            ti[sg * 2u + r] = bir;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RT) {
        float wv = tv[tid];
        uint  wi = ti[tid];
        for (uint ss = 1u; ss < NSG; ++ss) {
            const float ov = tv[ss * 2u + tid];
            const uint  oi = ti[ss * 2u + tid];
            if (qw4_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        blk_val[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wv;
        blk_id[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wi;
    }
}

kernel void qw4_dq_lm_head_argmax_i8_r8(
    device const uchar*           w       [[buffer(0)]],
    device const ushort*          s       [[buffer(1)]],
    device const float*           xt      [[buffer(2)]],
    device float*                 blk_val [[buffer(3)]],
    device uint*                  blk_id  [[buffer(4)]],
    constant Qw4DqHeadArgmaxParams& p     [[buffer(5)]],
    uint2                         tg      [[threadgroup_position_in_grid]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[16]; // 8 simdgroups x 2 rows
    threadgroup uint  ti[16];
    const uint row_base = tg.y * 2u;
    if (row_base >= p.R) {
        return; // uniform per threadgroup, before the barrier (also covers p.R == 0)
    }
    if (p.R - row_base >= 2u) {
        qw4_dq_head_argmax_r2_run<2u>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, sg, lane, tv, ti);
    } else {
        qw4_dq_head_argmax_r2_run<1u>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, sg, lane, tv, ti);
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6m: qw4_dq_lm_head_argmax_i8_p6m{,_n1}_r{RMAX} — single-weight-pass fused greedy lm_head stage 1 with 128-thread
// threadgroups (NSG = 4 simdgroups) and ONE row bound per exported kernel (RMAX = 1 / 2 / 4 / 6 / 8, so no kernel
// carries the RMAX = 8 register allocation for small R). Host routing: R = 1 -> r1, 2 -> r2, 3..4 -> r4, 5..6 -> r6,
// 7..8 -> r8 (grid.y = 1: the weights are streamed once); R > RMAX runs ceil(R / RMAX) row waves on tg.y.
// A full wave (Rw == RMAX) runs the predicate-free FULL_R body.
//   _p6m   : NR = 2 adjacent vocab rows per lane slot (each x~ float4 loaded once, used for both rows);
//            ROWS_TG = 4 * (32 / LG) * 2 == the qw4_dq_lm_head_argmax_i8 n_blocks rule (32 rows / TG for K >= 128).
//   _p6m_n1: NR = 1 (dyn_dq_gemv_i8 geometry: ROWS_TG = 4 * (32 / LG), 16 rows / TG for K >= 128).
// Per (row, vocab n) arithmetic (chunk chain c = li, li + LG, .., float4 fma chain, (x + y) + (z + w), fma by the
// group scale, LG-lane xor sum) is line-for-line qw4_dq_head_argmax_run; the winner order qw4_better is a strict
// total order, so the regrouped (NR, slot, simdgroup) reduction is 0-bit identical to dyn_dq_gemv_i8 + qw4_argmax.
// Buffers / params: as qw4_dq_lm_head_argmax_i8 (p.n_blocks = ceil(N / ROWS_TG)); blk_val / blk_id [R, n_blocks].
// Grid: (ceil(N / ROWS_TG), ceil(R / RMAX), 1) x 128 threads; stage 2 = qw4_dq_lm_head_argmax_stage2 (R x 1024).
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR, bool FULL_R>
static inline void qw4_dq_head_argmax_p6m_run(device const uchar* w, device const ushort* s, device const float* xt,
                                              device float* blk_val, device uint* blk_id,
                                              constant Qw4DqHeadArgmaxParams& p, uint tg, uint row_base, uint Rw,
                                              uint sg, uint lane, threadgroup float* tv, threadgroup uint* ti) {
    constexpr uint NSG = 4u;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint CPT = K / 16u;
    uint LG = 8u;
    while (LG > CPT && LG > 1u) {
        LG >>= 1;
    }
    const uint SLOTS = 32u / LG;
    const uint ROWS_TG = NSG * SLOTS * NR;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint n0 = tg * ROWS_TG + (sg * SLOTS + slot) * NR;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);

    float acc[NR][RMAX];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0u; q < NR; ++q) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            acc[q][r] = 0.0f;
        }
    }
    for (uint c = li; c < CPT; c += LG) {
        const uint k0 = c * 16u;
        const uint g = k0 / G;
        half4 h[NR][4];
        float sc[NR];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < NR; ++q) {
            const uint n = n0 + q;
            const bool ok = n < N;
            const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(K) + ulong(c) * 16ul)
                                : uint4(0u);
            sc[q] = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
            h[q][0] = half4(as_type<char4>(wv.x));
            h[q][1] = half4(as_type<char4>(wv.y));
            h[q][2] = half4(as_type<char4>(wv.z));
            h[q][3] = half4(as_type<char4>(wv.w));
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            if (FULL_R || r < Rw) {
                device const float4* xp =
                    reinterpret_cast<device const float4*>(xt + ulong(row_base + r) * ulong(p.x_stride) + k0);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
                _Pragma("clang loop unroll(full)")
                for (uint q = 0u; q < NR; ++q) {
                    float4 p4 = float4(0.0f);
                    p4 = fma(float4(h[q][0]), x0, p4);
                    p4 = fma(float4(h[q][1]), x1, p4);
                    p4 = fma(float4(h[q][2]), x2, p4);
                    p4 = fma(float4(h[q][3]), x3, p4);
                    const float d = (p4.x + p4.y) + (p4.z + p4.w);
                    acc[q][r] = fma(d, sc[q], acc[q][r]);
                }
            }
        }
    }
    const uint tid = sg * 32u + lane;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RMAX; ++r) {
        if (FULL_R || r < Rw) {
            float bvr = as_type<float>(0x7FC00000u);
            uint  bir = 0xFFFFFFFFu;
            _Pragma("clang loop unroll(full)")
            for (uint q = 0u; q < NR; ++q) {
                float v = acc[q][r];
                for (uint o = 1u; o < LG; o <<= 1) {
                    v += simd_shuffle_xor(v, ushort(o));
                }
                const uint n = n0 + q;
                if (li == 0u && n < N && qw4_better(v, n, bvr, bir)) {
                    bvr = v;
                    bir = n;
                }
            }
            for (uint o = 16u; o >= LG; o >>= 1) {
                const float ov = simd_shuffle_xor(bvr, ushort(o));
                const uint  oi = simd_shuffle_xor(bir, ushort(o));
                if (qw4_better(ov, oi, bvr, bir)) {
                    bvr = ov;
                    bir = oi;
                }
            }
            if (lane == 0u) {
                tv[sg * RMAX + r] = bvr;
                ti[sg * RMAX + r] = bir;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Rw) {
        float wv = tv[tid];
        uint  wi = ti[tid];
        for (uint ss = 1u; ss < NSG; ++ss) {
            const float ov = tv[ss * RMAX + tid];
            const uint  oi = ti[ss * RMAX + tid];
            if (qw4_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        blk_val[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wv;
        blk_id[ulong(row_base + tid) * ulong(p.n_blocks) + tg] = wi;
    }
}

template <uint RMAX, uint NR>
kernel void qw4_dq_lm_head_argmax_i8_p6m(
    device const uchar*           w       [[buffer(0)]],
    device const ushort*          s       [[buffer(1)]],
    device const float*           xt      [[buffer(2)]],
    device float*                 blk_val [[buffer(3)]],
    device uint*                  blk_id  [[buffer(4)]],
    constant Qw4DqHeadArgmaxParams& p     [[buffer(5)]],
    uint2                         tg      [[threadgroup_position_in_grid]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[4u * RMAX]; // 4 simdgroups x RMAX rows
    threadgroup uint  ti[4u * RMAX];
    const uint row_base = tg.y * RMAX;
    if (row_base >= p.R) {
        return; // uniform per threadgroup, before the barrier (also covers p.R == 0)
    }
    const uint Rw = min(p.R - row_base, RMAX);
    if (Rw == RMAX) {
        qw4_dq_head_argmax_p6m_run<RMAX, NR, true>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, RMAX, sg, lane, tv,
                                                    ti);
    } else {
        qw4_dq_head_argmax_p6m_run<RMAX, NR, false>(w, s, xt, blk_val, blk_id, p, tg.x, row_base, Rw, sg, lane, tv,
                                                     ti);
    }
}

#define QW4_DQ_HEAD_P6M_SIG                                                                                 \
    device const uchar*, device const ushort*, device const float*, device float*, device uint*,           \
    constant Qw4DqHeadArgmaxParams&, uint2, uint, uint
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_r1")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<1u, 2u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_r2")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<2u, 2u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_r4")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<4u, 2u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_r6")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<6u, 2u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_r8")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<8u, 2u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_n1_r1")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<1u, 1u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_n1_r2")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<2u, 1u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_n1_r4")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<4u, 1u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_n1_r6")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<6u, 1u>(QW4_DQ_HEAD_P6M_SIG);
template [[host_name("qw4_dq_lm_head_argmax_i8_p6m_n1_r8")]] kernel void qw4_dq_lm_head_argmax_i8_p6m<8u, 1u>(QW4_DQ_HEAD_P6M_SIG);
#undef QW4_DQ_HEAD_P6M_SIG

kernel void qw4_dq_lm_head_argmax_stage2(
    device const float*           blk_val [[buffer(0)]],
    device const uint*            blk_id  [[buffer(1)]],
    device int*                   out_id  [[buffer(2)]],
    device float*                 out_val [[buffer(3)]],
    constant Qw4DqHeadArgmaxParams& p     [[buffer(4)]],
    uint                          r       [[threadgroup_position_in_grid]],
    uint                          tid     [[thread_index_in_threadgroup]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[33];
    threadgroup uint  ti[33];
    device const float* bv_row = blk_val + ulong(r) * ulong(p.n_blocks);
    device const uint*  bi_row = blk_id  + ulong(r) * ulong(p.n_blocks);
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_blocks; i += 1024u) {
        const float v = bv_row[i];
        const uint  id = bi_row[i];
        if (qw4_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    qw4_tg_argmax(bv, bi, tv, ti, tid, sg, lane);
    if (tid == 0u) {
        out_id[r] = int(bi);
        out_val[r] = bv;
    }
}

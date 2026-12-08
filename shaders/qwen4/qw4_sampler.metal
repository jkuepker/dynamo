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

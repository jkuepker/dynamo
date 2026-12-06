// shaders/qwen4/qw4_qsa_attn.metal — Qwen4 gated full attention + Sparse QSA indexer (10 layers), IEEE-strict.
//
// Contract §6.4 indexer keys (MEAN-BEFORE-NORM, GROUP-START RoPE):
//     kbar_g = rA( mean_fp32(k_{4g}, .., k_{4g+3}) )              raw k, ((k0 + k1) + k2) + k3, * 0.25 (exact)
//     khat_g = rope64( k_layernorm(kbar_g) [(1 + w), 128], p = 4g )
//   A group completes at position 4g + 3. Raw k of the current incomplete group lives in a 4-row tail ring
//   (QSA_TAIL, slot = pos % 4). Verify steps never write the tail: compress reads tail rows (pos < pos0) and
//   the step's own rows (pos >= pos0); qw4_qsa_tail_commit writes only accepted rows (rollback = truncation).
// Contract §6.4 score / §6.5 selection:
//     score[t, g] = (sum_{h<4} ReLU(q_{t,h} . khat_g)) / sqrt(128)  for g < cg(t) = (t + 1) / 4, else -inf
//     G_sel = top-min(512, cg) by (score desc, g asc) (exact radix select on FP32 order keys + ordered scan)
//     V(t) = { 4g + o : g in G_sel, o < 4 }  U  { 4 cg + o : 4 cg + o <= t }       (no forced sink / window)
//   Dense regime cg(t) <= 512 <=> t <= 2050: V(t) = {0..t}.
// Contract §6.3 attention: s_j = (q . k_j) * scale over V(t) (paged BF16 KV, 64-bit addressing), FP32
//   softmax, o = rA(sum p_j v_j), a = rA(o * rA(sigmoid(gate))). GQA: head h reads KV head h / (H / Hk).
//   qw4_attn_decode: online softmax (log2 domain), 8 simdgroups x interleaved positions, fixed combine order
//   => row r of an R-row verify == 1-row decode at pos0 + r (0 ULP). qw4_attn_ref: exact two-pass softmax
//   reference (prefill / parity), any number of rows.

#include "qw4_common.h"

constant float kQw4Log2e = 1.4426950408889634f;
constant float kQw4SqrtQsaDim = 11.313708498984761f; // sqrt(128)

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_compress. Buffers: 0 k_rows BF16 [R, k_stride] (raw indexer k of this step) | 1 tail BF16 [4, 128]
//   2 k_layernorm w BF16 [128] | 3 inv_freq F32 [32] | 4 pool BF16 [G, 128] | 5 params.
// Grid (groups completing in this step) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_compress(
    device const ushort*          k_rows   [[buffer(0)]],
    device const ushort*          tail     [[buffer(1)]],
    device const ushort*          w        [[buffer(2)]],
    device const float*           inv_freq [[buffer(3)]],
    device ushort*                pool     [[buffer(4)]],
    constant Qw4QsaCompressParams& p       [[buffer(5)]],
    uint                          tg       [[threadgroup_position_in_grid]],
    uint                          tid      [[thread_index_in_threadgroup]],
    uint                          sg       [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_red[4];
    threadgroup float tg_kn[QW4_QSA_DIM];
    const uint g = p.g_lo + tg;
    const uint d = tid;

    float sum = 0.0f;
    for (uint i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint pos = g * QW4_QSA_RATIO + i;
        const ushort b = (pos < p.pos0) ? tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                        : k_rows[ulong(pos - p.pos0) * p.k_stride + d];
        sum += qw4_bf2f(b);
    }
    const float kbar = qw4_rA(sum * 0.25f);
    const float ss = qw4_tg_sum128(kbar * kbar, tg_red, sg, lane);
    const float rs = precise::rsqrt(precise::divide(ss, float(QW4_QSA_DIM)) + p.eps);
    tg_kn[d] = qw4_rA((kbar * rs) * (1.0f + qw4_bf2f(w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* dst = pool + ulong(g) * QW4_QSA_DIM;
    if (d < QW4_ROT_PAIRS) {
        const float theta = float(g * QW4_QSA_RATIO) * inv_freq[d];
        ushort y1;
        ushort y2;
        qw4_rope_pair(tg_kn[d], tg_kn[d + QW4_ROT_PAIRS], theta, y1, y2);
        dst[d] = y1;
        dst[d + QW4_ROT_PAIRS] = y2;
    } else if (d >= QW4_ROT_DIM) {
        dst[d] = qw4_f2bf(tg_kn[d]);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_tail_commit. Buffers: 0 k_rows BF16 [R, k_stride] | 1 tail BF16 [4, 128] | 2 params. Grid 1 x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_tail_commit(
    device const ushort*       k_rows [[buffer(0)]],
    device ushort*             tail   [[buffer(1)]],
    constant Qw4QsaTailParams& p      [[buffer(2)]],
    uint                       tid    [[thread_index_in_threadgroup]])
{
    for (uint i = 0u; i < p.accepted; ++i) {
        const uint pos = p.pos0 + i;
        tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + tid] = k_rows[ulong(i) * p.k_stride + tid];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_score. Buffers: 0 q BF16 [R, q_row_stride] (heads at q_head_stride, after q_layernorm + rope)
//   1 pool BF16 [G, 128] | 2 scores F32 [R, score_stride] | 3 params. Grid (ceil(n_groups / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_score(
    device const ushort*        q      [[buffer(0)]],
    device const ushort*        pool   [[buffer(1)]],
    device float*               scores [[buffer(2)]],
    constant Qw4QsaScoreParams& p      [[buffer(3)]],
    uint2                       gid    [[thread_position_in_grid]])
{
    const uint g = gid.x;
    const uint r = gid.y;
    if (g >= p.n_groups || r >= p.rows) {
        return;
    }
    const uint t = p.pos0 + r;
    const uint cg = (t + 1u) / QW4_QSA_RATIO;
    float score = -INFINITY;
    if (g < cg) {
        device const ushort* kg = pool + ulong(g) * QW4_QSA_DIM;
        float tot = 0.0f;
        for (uint h = 0u; h < p.n_heads; ++h) {
            device const ushort* qh = q + ulong(r) * p.q_row_stride + ulong(h) * p.q_head_stride;
            float dot = 0.0f;
            for (uint d = 0u; d < QW4_QSA_DIM; ++d) {
                dot = fma(qw4_bf2f(qh[d]), qw4_bf2f(kg[d]), dot);
            }
            tot += max(dot, 0.0f);
        }
        score = precise::divide(tot, kQw4SqrtQsaDim);
    }
    scores[ulong(r) * p.score_stride + g] = score;
}

// Exclusive block scan over 1024 threads (32 simdgroups). `tot` gets the block total. 3 barriers.
static inline uint qw4_block_excl_scan(uint v, threadgroup uint* sgt, uint tid, uint sg, uint lane,
                                       thread uint& tot) {
    const uint ex = simd_prefix_exclusive_sum(v);
    if (lane == 31u) {
        sgt[sg] = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint s = 0u;
        for (uint i = 0u; i < 32u; ++i) {
            const uint t = sgt[i];
            sgt[i] = s;
            s += t;
        }
        sgt[32] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint res = sgt[sg] + ex;
    tot = sgt[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_topk. Buffers: 0 scores F32 [R, score_stride] | 1 sel I32 [R, sel_stride] (ascending group ids)
//   2 sel_count U32 [R] | 3 params. Grid R x 1024.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_topk(
    device const float*        scores    [[buffer(0)]],
    device int*                sel       [[buffer(1)]],
    device uint*               sel_count [[buffer(2)]],
    constant Qw4QsaTopkParams& p         [[buffer(3)]],
    uint                       r         [[threadgroup_position_in_grid]],
    uint                       tid       [[thread_index_in_threadgroup]],
    uint                       sg        [[simdgroup_index_in_threadgroup]],
    uint                       lane      [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint tg_state[2]; // prefix, remaining
    threadgroup uint sgt[33];

    const uint t = p.pos0 + r;
    const uint cg = (t + 1u) / QW4_QSA_RATIO;
    const uint K = p.budget_groups;
    device const float* row = scores + ulong(r) * p.score_stride;
    device int* out = sel + ulong(r) * p.sel_stride;

    if (cg <= K) {
        for (uint g = tid; g < cg; g += 1024u) {
            out[g] = int(g);
        }
        if (tid == 0u) {
            sel_count[r] = cg;
        }
        return;
    }

    if (tid == 0u) {
        tg_state[0] = 0u;
        tg_state[1] = K;
    }
    uint mask = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - 8u * pass;
        for (uint b = tid; b < 256u; b += 1024u) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = tg_state[0];
        for (uint g = tid; g < cg; g += 1024u) {
            const uint key = qw4_order_key(row[g]);
            if ((key & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = tg_state[1];
            uint cum = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint hb = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (cum + hb >= rem) {
                    tg_state[0] = prefix | (uint(b) << shift);
                    tg_state[1] = rem - cum;
                    break;
                }
                cum += hb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mask |= 0xFFu << shift;
    }
    const uint T = tg_state[0];
    const uint need_eq = tg_state[1];

    uint run_eq = 0u;
    uint run_out = 0u;
    for (uint base = 0u; base < cg; base += 1024u) {
        const uint g = base + tid;
        const uint key = (g < cg) ? qw4_order_key(row[g]) : 0u;
        const uint is_gt = (g < cg && key > T) ? 1u : 0u;
        const uint is_eq = (g < cg && key == T) ? 1u : 0u;
        uint tot_eq = 0u;
        const uint eq_rank = run_eq + qw4_block_excl_scan(is_eq, sgt, tid, sg, lane, tot_eq);
        const uint take = (is_gt != 0u || (is_eq != 0u && eq_rank < need_eq)) ? 1u : 0u;
        uint tot_take = 0u;
        const uint opos = run_out + qw4_block_excl_scan(take, sgt, tid, sg, lane, tot_take);
        if (take != 0u) {
            out[opos] = int(g);
        }
        run_eq += tot_eq;
        run_out += tot_take;
    }
    if (tid == 0u) {
        sel_count[r] = K;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_kv_append. Buffers: 0 k BF16 [R, k_row_stride] | 1 v BF16 [R, v_row_stride] | 2 page_table I32
//   3 k_pool BF16 | 4 v_pool BF16 | 5 params. Pool element (page, slot, kvh, d) =
//   ((page * page_tokens + slot) * Hk + kvh) * head_dim + d, all in ulong.
// Grid (ceil(Hk * head_dim / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
static inline ulong qw4_kv_addr(device const int* page_table, uint pos, uint page_tokens, uint hk, uint kvh,
                                uint head_dim) {
    const ulong page = ulong(uint(page_table[pos / page_tokens]));
    const ulong slot = ulong(pos % page_tokens);
    return ((page * ulong(page_tokens) + slot) * ulong(hk) + ulong(kvh)) * ulong(head_dim);
}

kernel void qw4_kv_append(
    device const ushort*        k          [[buffer(0)]],
    device const ushort*        v          [[buffer(1)]],
    device const int*           page_table [[buffer(2)]],
    device ushort*              k_pool     [[buffer(3)]],
    device ushort*              v_pool     [[buffer(4)]],
    constant Qw4KvAppendParams& p          [[buffer(5)]],
    uint2                       gid        [[thread_position_in_grid]])
{
    const uint e = gid.x;
    const uint r = gid.y;
    if (e >= p.hk * p.head_dim || r >= p.rows) {
        return;
    }
    const uint kvh = e / p.head_dim;
    const uint d = e % p.head_dim;
    const ulong a = qw4_kv_addr(page_table, p.pos0 + r, p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = k[ulong(r) * p.k_row_stride + e];
    v_pool[a] = v[ulong(r) * p.v_row_stride + e];
}

// Visible-set enumeration (dense causal or QSA-selected groups + incomplete-group tail).
struct Qw4Visible {
    uint nvis;
    uint nsel4;
    uint tail0;
    device const int* selrow;
};

static inline Qw4Visible qw4_visible(constant Qw4AttnParams& p, device const int* sel, device const uint* sel_count,
                                     uint r, uint t) {
    Qw4Visible v;
    v.selrow = sel + ulong(r) * p.sel_stride;
    if (p.sparse != 0u) {
        const uint cg = (t + 1u) / QW4_QSA_RATIO;
        const uint nsel = sel_count[r];
        v.nsel4 = nsel * QW4_QSA_RATIO;
        v.tail0 = cg * QW4_QSA_RATIO;
        v.nvis = v.nsel4 + (t + 1u - v.tail0);
    } else {
        v.nsel4 = 0u;
        v.tail0 = 0u;
        v.nvis = t + 1u;
    }
    return v;
}

static inline uint qw4_visible_pos(thread const Qw4Visible& v, uint i) {
    if (i < v.nsel4) {
        return uint(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_attn_decode. Buffers: 0 q BF16 | 1 gate BF16 | 2 k_pool | 3 v_pool | 4 page_table I32 | 5 sel I32
//   [R, sel_stride] | 6 sel_count U32 [R] | 7 out BF16 | 8 params. Grid (H, R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_decode(
    device const ushort*    q          [[buffer(0)]],
    device const ushort*    gate       [[buffer(1)]],
    device const ushort*    k_pool     [[buffer(2)]],
    device const ushort*    v_pool     [[buffer(3)]],
    device const int*       page_table [[buffer(4)]],
    device const int*       sel        [[buffer(5)]],
    device const uint*      sel_count  [[buffer(6)]],
    device ushort*          out        [[buffer(7)]],
    constant Qw4AttnParams& p          [[buffer(8)]],
    uint2                   tg         [[threadgroup_position_in_grid]],
    uint                    tid        [[thread_index_in_threadgroup]],
    uint                    sg         [[simdgroup_index_in_threadgroup]],
    uint                    lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint h = tg.x;
    const uint r = tg.y;
    const uint t = p.pos0 + r;
    const uint kvh = h / max(p.heads / p.hk, 1u);
    const uint per = p.head_dim / 32u;
    device const ushort* qr = q + ulong(r) * p.q_row_stride + ulong(h) * p.q_head_stride;

    float qf[8];
    float o[8];
    for (uint i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i] = 0.0f;
    }
    const float sl2 = p.scale * kQw4Log2e;
    const Qw4Visible vis = qw4_visible(p, sel, sel_count, r, t);

    float m = -INFINITY;
    float l = 0.0f;
    for (uint i = sg; i < vis.nvis; i += 8u) {
        const uint pos = qw4_visible_pos(vis, i);
        const ulong a = qw4_kv_addr(page_table, pos, p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
        for (uint e = 0u; e < per; ++e) {
            acc = fma(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
        }
        const float s2 = qw4_simd_sum(acc) * sl2;
        const float mn = max(m, s2);
        const float corr = precise::exp2(m - mn);
        const float pe = precise::exp2(s2 - mn);
        l = fma(l, corr, pe);
        for (uint e = 0u; e < per; ++e) {
            o[e] = fma(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), o[e] * corr);
        }
        m = mn;
    }
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
    for (uint e = 0u; e < per; ++e) {
        tg_o[sg][lane + 32u * e] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = tid; d < p.head_dim; d += 256u) {
        float M = tg_m[0];
        for (uint s = 1u; s < 8u; ++s) {
            M = max(M, tg_m[s]);
        }
        float L = 0.0f;
        float O = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            const float f = (tg_m[s] == -INFINITY) ? 0.0f : precise::exp2(tg_m[s] - M);
            L = fma(tg_l[s], f, L);
            O = fma(tg_o[s][d], f, O);
        }
        const float ov = qw4_rA(precise::divide(O, L));
        const float gv = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[ulong(r) * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[ulong(r) * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_attn_ref: exact two-pass softmax reference (same buffers / visible set / addressing as decode).
// Grid (H, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_ref(
    device const ushort*    q          [[buffer(0)]],
    device const ushort*    gate       [[buffer(1)]],
    device const ushort*    k_pool     [[buffer(2)]],
    device const ushort*    v_pool     [[buffer(3)]],
    device const int*       page_table [[buffer(4)]],
    device const int*       sel        [[buffer(5)]],
    device const uint*      sel_count  [[buffer(6)]],
    device ushort*          out        [[buffer(7)]],
    constant Qw4AttnParams& p          [[buffer(8)]],
    uint2                   tg         [[threadgroup_position_in_grid]],
    uint                    tid        [[thread_index_in_threadgroup]],
    uint                    sg         [[simdgroup_index_in_threadgroup]],
    uint                    lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint h = tg.x;
    const uint r = tg.y;
    const uint t = p.pos0 + r;
    const uint kvh = h / max(p.heads / p.hk, 1u);
    const uint per = p.head_dim / 32u;
    device const ushort* qr = q + ulong(r) * p.q_row_stride + ulong(h) * p.q_head_stride;
    float qf[8];
    float o[8];
    for (uint i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i] = 0.0f;
    }
    const Qw4Visible vis = qw4_visible(p, sel, sel_count, r, t);

    // Pass 1: exact max of the scaled scores.
    float m = -INFINITY;
    for (uint i = sg; i < vis.nvis; i += 8u) {
        const ulong a = qw4_kv_addr(page_table, qw4_visible_pos(vis, i), p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
        for (uint e = 0u; e < per; ++e) {
            acc = fma(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
        }
        m = max(m, qw4_simd_sum(acc) * p.scale);
    }
    if (lane == 0u) {
        tg_m[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = tg_m[0];
    for (uint s = 1u; s < 8u; ++s) {
        M = max(M, tg_m[s]);
    }

    // Pass 2: sum of exp and weighted values.
    float l = 0.0f;
    for (uint i = sg; i < vis.nvis; i += 8u) {
        const ulong a = qw4_kv_addr(page_table, qw4_visible_pos(vis, i), p.page_tokens, p.hk, kvh, p.head_dim);
        float acc = 0.0f;
        for (uint e = 0u; e < per; ++e) {
            acc = fma(qf[e], qw4_bf2f(k_pool[a + lane + 32u * e]), acc);
        }
        const float pe = precise::exp(qw4_simd_sum(acc) * p.scale - M);
        l += pe;
        for (uint e = 0u; e < per; ++e) {
            o[e] = fma(pe, qw4_bf2f(v_pool[a + lane + 32u * e]), o[e]);
        }
    }
    if (lane == 0u) {
        tg_l[sg] = l;
    }
    for (uint e = 0u; e < per; ++e) {
        tg_o[sg][lane + 32u * e] = o[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float L = 0.0f;
        float O = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            L += tg_l[s];
            O += tg_o[s][d];
        }
        const float ov = qw4_rA(precise::divide(O, L));
        const float gv = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[ulong(r) * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        out[ulong(r) * p.o_row_stride + ulong(h) * p.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

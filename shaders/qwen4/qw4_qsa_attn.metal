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
#include "dyn_dq.h"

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
    const uint lpos0 = p.pos0 + p.pos_offset; // logical position of row 0 (pos_offset = 0: M2 behaviour)

    float sum = 0.0f;
    for (uint i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint pos = g * QW4_QSA_RATIO + i;
        const ushort b = (pos < lpos0) ? tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                       : k_rows[ulong(pos - lpos0) * p.k_stride + d];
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
        const uint pos = p.pos0 + p.pos_offset + i;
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

// ---------------------------------------------------------------------------------------------------------
// qw4_kv_append_batch (M4 batched decode): B <= 16 slots in ONE launch, each with its own k / v rows, page
// table, pos0 and row count (Qw4KvAppendBatchSlot; rows 0 => params.rows), shared pools. Same 64-bit paged
// addressing (qw4_kv_addr) as qw4_kv_append => bit-identical to B single-slot calls.
// Buffers: 0 k_pool BF16 | 1 v_pool BF16 | 2 slots Qw4KvAppendBatchSlot [B] | 3 params (Qw4KvAppendParams,
// pos0 unused). Grid (ceil(Hk * head_dim / 256), rows, B) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_kv_append_batch(
    device ushort*                     k_pool [[buffer(0)]],
    device ushort*                     v_pool [[buffer(1)]],
    device const Qw4KvAppendBatchSlot* slots  [[buffer(2)]],
    constant Qw4KvAppendParams&        p      [[buffer(3)]],
    uint3                              gid    [[thread_position_in_grid]])
{
    const uint e = gid.x;
    const uint r = gid.y;
    device const Qw4KvAppendBatchSlot& sl = slots[gid.z];
    const uint rows = (sl.rows != 0u) ? min(sl.rows, p.rows) : p.rows;
    if (e >= p.hk * p.head_dim || r >= rows) {
        return;
    }
    const uint kvh = e / p.head_dim;
    const uint d = e % p.head_dim;
    const ulong a = qw4_kv_addr(sl.page_table, sl.pos0 + r, p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = sl.k[ulong(r) * p.k_row_stride + e];
    v_pool[a] = sl.v[ulong(r) * p.v_row_stride + e];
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
struct Qw4AttnWhtParams {
    Qw4AttnParams base;
    uint          rot_stride;
    uint          sign_mode;
    uint          seed_lo;
    uint          seed_hi;
};

struct Qw4AttnSplitWhtParams {
    Qw4AttnSplitParams base;
    uint               rot_stride;
    uint               sign_mode;
    uint               seed_lo;
    uint               seed_hi;
};

static inline void qw4_attn_wht128_epilogue(
    threadgroup const ushort* tg_wht,
    device float*             x_rot,
    device const uint*        sign_bits,
    uint head_dim, uint rot_stride,
    uint sign_mode, uint seed_lo, uint seed_hi,
    uint h, uint r, uint sg, uint lane)
{
    for (uint b_off = sg * 128u; b_off < head_dim; b_off += 8u * 128u) {
        const uint col = h * head_dim + b_off + 4u * lane;
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = dq_bf16_to_f32(tg_wht[b_off + 4u * lane + i]);
        }
        if (sign_mode != 0u) {
            const uint sb = dq_lane_signs<4u>(sign_mode, sign_bits, dq_seed(seed_lo, seed_hi), col);
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 4u; ++i) {
                v[i] = dq_sign_apply(v[i], (sb >> i) & 1u);
            }
        }
        dyn_wht_sg<128u, false>(v, lane);
        *reinterpret_cast<device float4*>(x_rot + ulong(r) * rot_stride + col) =
            float4(v[0], v[1], v[2], v[3]);
    }
}

template <bool WHT>
inline void qw4_attn_decode_body(
    device const ushort*    q,
    device const ushort*    gate,
    device const ushort*    k_pool,
    device const ushort*    v_pool,
    device const int*       page_table,
    device const int*       sel,
    device const uint*      sel_count,
    device ushort*          out,
    device float*           x_rot,
    device const uint*      sign_bits,
    constant Qw4AttnParams& p,
    uint                    rot_stride,
    uint                    sign_mode,
    uint                    seed_lo,
    uint                    seed_hi,
    threadgroup float*      tg_m,
    threadgroup float*      tg_l,
    threadgroup float       (*tg_o)[QW4_ATTN_MAX_HEAD_DIM],
    threadgroup ushort*     tg_wht,
    uint2                   tg,
    uint                    tid,
    uint                    sg,
    uint                    lane)
{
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
        const ushort ob = qw4_f2bf(ov * gv);
        out[ulong(r) * p.o_row_stride + ulong(h) * p.o_head_stride + d] = ob;
        if (WHT) {
            tg_wht[d] = ob;
        }
    }
    if (WHT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_attn_wht128_epilogue(tg_wht, x_rot, sign_bits, p.head_dim, rot_stride,
                                 sign_mode, seed_lo, seed_hi, h, r, sg, lane);
    }
}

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
    threadgroup ushort tg_wht[1];
    qw4_attn_decode_body<false>(q, gate, k_pool, v_pool, page_table, sel, sel_count, out, nullptr, nullptr,
                                p, 0u, 0u, 0u, 0u, tg_m, tg_l, tg_o, tg_wht, tg, tid, sg, lane);
}

kernel void qw4_attn_decode_wht128(
    device const ushort*       q          [[buffer(0)]],
    device const ushort*       gate       [[buffer(1)]],
    device const ushort*       k_pool     [[buffer(2)]],
    device const ushort*       v_pool     [[buffer(3)]],
    device const int*          page_table [[buffer(4)]],
    device const int*          sel        [[buffer(5)]],
    device const uint*         sel_count  [[buffer(6)]],
    device ushort*             out        [[buffer(7)]],
    device float*              x_rot      [[buffer(8)]],
    device const uint*         sign_bits  [[buffer(9)]],
    constant Qw4AttnWhtParams& p          [[buffer(10)]],
    uint2                      tg         [[threadgroup_position_in_grid]],
    uint                       tid        [[thread_index_in_threadgroup]],
    uint                       sg         [[simdgroup_index_in_threadgroup]],
    uint                       lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];
    threadgroup ushort tg_wht[QW4_ATTN_MAX_HEAD_DIM];
    qw4_attn_decode_body<true>(q, gate, k_pool, v_pool, page_table, sel, sel_count, out, x_rot, sign_bits,
                               p.base, p.rot_stride, p.sign_mode, p.seed_lo, p.seed_hi,
                               tg_m, tg_l, tg_o, tg_wht, tg, tid, sg, lane);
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

// =========================================================================================================
// M3: parallel QSA indexer (bit-identical scores, exact chunked top-512) + split-KV FlashDecoding.
// =========================================================================================================

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_score_rf: bit-identical to qw4_qsa_score (same per-(row, head) sequential fma chain over d = 0..127,
// same ascending-head ReLU sum, same precise divide), but one key row is read ONCE for all R rows and the
// 4 heads of a group run on 4 adjacent lanes (cache-friendly 2 KiB working set per simdgroup instead of
// 32 strided 256 B rows per thread). q rows are staged in threadgroup memory (padded against bank conflicts).
// Buffers: 0 q BF16 | 1 pool BF16 [G, 128] | 2 scores F32 [R, score_stride] | 3 params (Qw4QsaScoreParams).
// Grid ceil(n_groups / 64) x 256 threads. R <= 8, n_heads <= 4. Pool addressing is 64-bit.
// ---------------------------------------------------------------------------------------------------------
constant uint kQw4QPad = QW4_QSA_DIM + 4u;

kernel void qw4_qsa_score_rf(
    device const ushort*        q      [[buffer(0)]],
    device const ushort*        pool   [[buffer(1)]],
    device float*               scores [[buffer(2)]],
    constant Qw4QsaScoreParams& p      [[buffer(3)]],
    uint                        tg     [[threadgroup_position_in_grid]],
    uint                        tid    [[thread_index_in_threadgroup]],
    uint                        lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tq[QW4_MAX_ROWS * 4u * kQw4QPad];
    const uint R = min(p.rows, QW4_MAX_ROWS);
    const uint H = min(p.n_heads, 4u);
    for (uint i = tid; i < R * H * QW4_QSA_DIM; i += 256u) {
        const uint r = i / (H * QW4_QSA_DIM);
        const uint hh = (i / QW4_QSA_DIM) % H;
        const uint d = i % QW4_QSA_DIM;
        tq[(r * 4u + hh) * kQw4QPad + d] =
            qw4_bf2f(q[ulong(r) * p.q_row_stride + ulong(hh) * p.q_head_stride + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = tg * 64u + (tid >> 2);
    const uint h = tid & 3u;
    const bool gv = g < p.n_groups;
    device const uint4* k4 = reinterpret_cast<device const uint4*>(pool + ulong(gv ? g : 0u) * QW4_QSA_DIM);
    float dot[QW4_MAX_ROWS];
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        dot[r] = 0.0f;
    }
    if (h < H) {
        threadgroup const float* qh = tq + h * kQw4QPad;
        for (uint c = 0u; c < QW4_QSA_DIM / 8u; ++c) {
            float kf[8];
            qw4_unpack8(k4[c], kf);
            for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
                if (r < R) {
                    threadgroup const float* qr = qh + r * 4u * kQw4QPad + c * 8u;
                    float a = dot[r];
                    for (uint e = 0u; e < 8u; ++e) {
                        a = fma(qr[e], kf[e], a);
                    }
                    dot[r] = a;
                }
            }
        }
    }
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) {
            float tot = 0.0f;
            for (uint hh = 0u; hh < 4u; ++hh) {
                const float dv = simd_shuffle(dot[r], ushort((lane & ~3u) | hh));
                if (hh < H) {
                    tot += max(dv, 0.0f);
                }
            }
            const uint t = p.pos0 + r;
            const uint cg = (t + 1u) / QW4_QSA_RATIO;
            if (h == 0u && gv) {
                scores[ulong(r) * p.score_stride + g] = (g < cg) ? precise::divide(tot, kQw4SqrtQsaDim) : -INFINITY;
            }
        }
    }
}

// Parallel bin search for the radix select: threads 0..255 scan the 256 bins from the top; the unique thread
// whose inclusive count first reaches st[1] (remaining) narrows st[0] (prefix) / st[1]. 3 barriers.
static inline void qw4_radix_pick(threadgroup atomic_uint* hist, threadgroup uint* st, threadgroup uint* sgt,
                                  uint shift, uint tid, uint sg, uint lane) {
    uint c = 0u;
    uint incl = 0u;
    if (tid < 256u) {
        c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
        incl = simd_prefix_inclusive_sum(c);
        if (lane == 31u) {
            sgt[sg] = incl;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint base = 0u;
        for (uint i = 0u; i < sg; ++i) {
            base += sgt[i];
        }
        const uint inc = base + incl;
        const uint exc = inc - c;
        const uint rem = st[1];
        if (inc >= rem && exc < rem) {
            st[2] = st[0] | ((255u - tid) << shift);
            st[3] = rem - exc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        st[0] = st[2];
        st[1] = st[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_select_chunk: exact top-min(budget, n) of one QW4_QSA_CHUNK-group chunk of one row by
// (score desc, g asc) (radix select on FP32 order keys, ties -> lower g), emitted in ascending g order.
//   direct = 1 (the row fits one chunk): writes the final ascending selection + count.
//   direct = 0: writes (key, g) candidates for qw4_qsa_select_merge. The union of per-chunk top-budget sets
//   contains the global top-budget set under the same total order, so the merge is exact.
// Dense rows (cg <= budget) select every group (direct: written here; otherwise by the merge kernel).
// Buffers: 0 scores F32 [R, score_stride] | 1 cand_key U32 [R, n_chunks, budget] | 2 cand_g U32 (same)
//          3 cand_cnt U32 [R, n_chunks] | 4 sel I32 [R, sel_stride] | 5 sel_count U32 [R] | 6 params
// Grid (n_chunks, R) x 1024 threads (4 consecutive groups per thread).
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_select_chunk(
    device const float*         scores    [[buffer(0)]],
    device uint*                cand_key  [[buffer(1)]],
    device uint*                cand_g    [[buffer(2)]],
    device uint*                cand_cnt  [[buffer(3)]],
    device int*                 sel       [[buffer(4)]],
    device uint*                sel_count [[buffer(5)]],
    constant Qw4QsaSelectParams& p        [[buffer(6)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        tid       [[thread_index_in_threadgroup]],
    uint                        sg        [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint st[4];
    threadgroup uint sgt[33];

    const uint chunk = tg.x;
    const uint r = tg.y;
    const uint t = p.pos0 + r;
    const uint cg = (t + 1u) / QW4_QSA_RATIO;
    const uint B = p.budget_groups;
    if (cg <= B) {
        if (p.direct != 0u && chunk == 0u) {
            for (uint g = tid; g < cg; g += 1024u) {
                sel[ulong(r) * p.sel_stride + g] = int(g);
            }
            if (tid == 0u) {
                sel_count[r] = cg;
            }
        }
        return;
    }
    const uint c0 = chunk * p.chunk;
    const ulong cslot = ulong(r) * p.n_chunks + chunk;
    if (c0 >= cg) {
        if (p.direct == 0u && tid == 0u) {
            cand_cnt[cslot] = 0u;
        }
        return;
    }
    const uint c1 = min(cg, c0 + p.chunk);
    const uint n = c1 - c0;
    device const float* row = scores + ulong(r) * p.score_stride;

    uint key[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint g = c0 + tid * 4u + j;
        key[j] = (g < c1) ? qw4_order_key(row[g]) : 0u; // valid keys are always > 0
    }
    uint T = 0u;
    uint need_eq = 0u;
    if (n > B) {
        if (tid == 0u) {
            st[0] = 0u;
            st[1] = B;
        }
        uint mask = 0u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - 8u * pass;
            if (tid < 256u) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint prefix = st[0];
            for (uint j = 0u; j < 4u; ++j) {
                if (key[j] != 0u && (key[j] & mask) == prefix) {
                    atomic_fetch_add_explicit(&hist[(key[j] >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qw4_radix_pick(hist, st, sgt, shift, tid, sg, lane);
            mask |= 0xFFu << shift;
        }
        T = st[0];
        need_eq = st[1];
    }
    uint my_eq = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        my_eq += (key[j] != 0u && key[j] == T) ? 1u : 0u;
    }
    uint tot = 0u;
    uint eq_rank = qw4_block_excl_scan(my_eq, sgt, tid, sg, lane, tot);
    bool take[4];
    uint my_take = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        const bool eq = key[j] != 0u && key[j] == T;
        take[j] = key[j] != 0u && (key[j] > T || (eq && eq_rank < need_eq));
        eq_rank += eq ? 1u : 0u;
        my_take += take[j] ? 1u : 0u;
    }
    uint opos = qw4_block_excl_scan(my_take, sgt, tid, sg, lane, tot);
    for (uint j = 0u; j < 4u; ++j) {
        if (take[j]) {
            const uint g = c0 + tid * 4u + j;
            if (p.direct != 0u) {
                sel[ulong(r) * p.sel_stride + opos] = int(g);
            } else {
                cand_key[cslot * B + opos] = key[j];
                cand_g[cslot * B + opos] = g;
            }
            ++opos;
        }
    }
    if (tid == 0u) {
        if (p.direct != 0u) {
            sel_count[r] = min(n, B);
        } else {
            cand_cnt[cslot] = min(n, B);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_select_merge: exact top-budget over the per-chunk candidates of each row (chunk-major, ascending g
// inside a chunk => slot order == ascending g), emitted ascending. Dense rows write the identity selection.
// Buffers: 0 cand_key | 1 cand_g | 2 cand_cnt | 3 sel I32 [R, sel_stride] | 4 sel_count U32 [R] | 5 params.
// Grid R x 1024 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_select_merge(
    device const uint*           cand_key  [[buffer(0)]],
    device const uint*           cand_g    [[buffer(1)]],
    device const uint*           cand_cnt  [[buffer(2)]],
    device int*                  sel       [[buffer(3)]],
    device uint*                 sel_count [[buffer(4)]],
    constant Qw4QsaSelectParams& p         [[buffer(5)]],
    uint                         r         [[threadgroup_position_in_grid]],
    uint                         tid       [[thread_index_in_threadgroup]],
    uint                         sg        [[simdgroup_index_in_threadgroup]],
    uint                         lane      [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint st[4];
    threadgroup uint sgt[33];
    threadgroup uint tcnt[64];

    const uint t = p.pos0 + r;
    const uint cg = (t + 1u) / QW4_QSA_RATIO;
    const uint B = p.budget_groups;
    device int* out = sel + ulong(r) * p.sel_stride;
    if (cg <= B) {
        for (uint g = tid; g < cg; g += 1024u) {
            out[g] = int(g);
        }
        if (tid == 0u) {
            sel_count[r] = cg;
        }
        return;
    }
    const uint nch = min((cg + p.chunk - 1u) / p.chunk, min(p.n_chunks, 64u));
    if (tid < nch) {
        tcnt[tid] = cand_cnt[ulong(r) * p.n_chunks + tid];
    }
    if (tid == 0u) {
        st[0] = 0u;
        st[1] = B;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint M = nch * B;
    const uint per = (M + 1023u) / 1024u;
    const uint q0 = min(tid * per, M);
    const uint q1 = min(q0 + per, M);
    device const uint* keys = cand_key + ulong(r) * p.n_chunks * B;
    device const uint* gids = cand_g + ulong(r) * p.n_chunks * B;

    uint mask = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - 8u * pass;
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = st[0];
        for (uint q = q0; q < q1; ++q) {
            if ((q % B) < tcnt[q / B]) {
                const uint k = keys[q];
                if ((k & mask) == prefix) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_radix_pick(hist, st, sgt, shift, tid, sg, lane);
        mask |= 0xFFu << shift;
    }
    const uint T = st[0];
    const uint need_eq = st[1];

    uint my_eq = 0u;
    for (uint q = q0; q < q1; ++q) {
        my_eq += ((q % B) < tcnt[q / B] && keys[q] == T) ? 1u : 0u;
    }
    uint tot = 0u;
    uint eq_rank = qw4_block_excl_scan(my_eq, sgt, tid, sg, lane, tot);
    uint my_take = 0u;
    {
        uint er = eq_rank;
        for (uint q = q0; q < q1; ++q) {
            if ((q % B) < tcnt[q / B]) {
                const uint k = keys[q];
                const bool eq = k == T;
                my_take += (k > T || (eq && er < need_eq)) ? 1u : 0u;
                er += eq ? 1u : 0u;
            }
        }
    }
    uint opos = qw4_block_excl_scan(my_take, sgt, tid, sg, lane, tot);
    for (uint q = q0; q < q1; ++q) {
        if ((q % B) < tcnt[q / B]) {
            const uint k = keys[q];
            const bool eq = k == T;
            if (k > T || (eq && eq_rank < need_eq)) {
                out[opos++] = int(gids[q]);
            }
            eq_rank += eq ? 1u : 0u;
        }
    }
    if (tid == 0u) {
        sel_count[r] = B;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Split-KV FlashDecoding (qw4_attn_split + qw4_attn_merge).
//   Visible set V(t) exactly as qw4_attn_decode (dense {0..t} or QSA groups + tail). Its nvis keys are cut into
//   nsplit = ceil(nvis / chunk) contiguous splits, chunk = max(min_chunk, ceil(nvis / max_splits)): a function
//   of nvis only, so a row's partition never depends on R, B or the other rows (rows-exact / batch-exact).
//   Split pass: one threadgroup per (KV head, split, row); simdgroup hh owns query head kvh * G + hh (GQA K/V
//   rows shared through L1), lane owns 8 contiguous dims (one 16-byte K and V load per key), keys in fixed
//   4-key steps with an FP32 log2-domain online softmax. Writes (m, l, o[head_dim]) per (row, head, split).
//   Merge pass: per (head, row, dim), fixed order s = 0..nsplit-1: M = max m_s, L = sum l_s 2^(m_s - M),
//   O = sum o_s 2^(m_s - M); out = rA(rA(O / L) * rA(sigmoid(gate))).
//   Batched (batched = 1): row r reads its own Qw4AttnSlot (page table, selection, position) => B slots with
//   heterogeneous lengths / regimes decode in one launch, each bit-identical to its single-slot call.
// Buffers (split): 0 q | 1 k_pool | 2 v_pool | 3 page_table | 4 sel | 5 sel_count | 6 slots | 7 part_o F32
//   8 part_ml F32 | 9 params. Grid (Hk, max_splits, rows) x 256.
// Buffers (merge): 0 gate | 1 sel_count | 2 slots | 3 part_o | 4 part_ml | 5 out | 6 params. Grid (H, rows) x 256.
// ---------------------------------------------------------------------------------------------------------
struct Qw4VisRow {
    uint t;
    uint nvis;
    uint nsel4;
    uint tail0;
    device const int* selrow;
    device const int* pt;
};

static inline Qw4VisRow qw4_vis_row(constant Qw4AttnSplitParams& p, device const int* page_table,
                                    device const int* sel, device const uint* sel_count,
                                    device const Qw4AttnSlot* slots, uint r) {
    Qw4VisRow v;
    uint sparse;
    uint nsel = 0u;
    if (p.batched != 0u) {
        device const Qw4AttnSlot& s = slots[r];
        v.t = s.t;
        v.pt = s.page_table;
        v.selrow = s.sel;
        sparse = s.sparse;
        if (sparse != 0u) {
            nsel = s.sel_count[0];
        }
    } else {
        v.t = p.pos0 + r;
        v.pt = page_table;
        v.selrow = sel + ulong(r) * p.sel_stride;
        sparse = p.sparse;
        if (sparse != 0u) {
            nsel = sel_count[r];
        }
    }
    if (sparse != 0u) {
        const uint cg = (v.t + 1u) / QW4_QSA_RATIO;
        v.nsel4 = nsel * QW4_QSA_RATIO;
        v.tail0 = cg * QW4_QSA_RATIO;
        v.nvis = v.nsel4 + (v.t + 1u - v.tail0);
    } else {
        v.nsel4 = 0u;
        v.tail0 = 0u;
        v.nvis = v.t + 1u;
    }
    return v;
}

static inline uint qw4_vis_pos(thread const Qw4VisRow& v, uint i) {
    if (i < v.nsel4) {
        return uint(v.selrow[i / QW4_QSA_RATIO]) * QW4_QSA_RATIO + (i % QW4_QSA_RATIO);
    }
    return v.tail0 + (i - v.nsel4);
}

static inline uint qw4_split_chunk(constant Qw4AttnSplitParams& p, uint nvis) {
    const uint ms = max(p.max_splits, 1u);
    return max(max(p.min_chunk, 1u), (nvis + ms - 1u) / ms);
}

kernel void qw4_attn_split(
    device const ushort*        q          [[buffer(0)]],
    device const ushort*        k_pool     [[buffer(1)]],
    device const ushort*        v_pool     [[buffer(2)]],
    device const int*           page_table [[buffer(3)]],
    device const int*           sel        [[buffer(4)]],
    device const uint*          sel_count  [[buffer(5)]],
    device const Qw4AttnSlot*   slots      [[buffer(6)]],
    device float*               part_o     [[buffer(7)]],
    device float*               part_ml    [[buffer(8)]],
    constant Qw4AttnSplitParams& p         [[buffer(9)]],
    uint3                       tg         [[threadgroup_position_in_grid]],
    uint                        sg         [[simdgroup_index_in_threadgroup]],
    uint                        lane       [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint s = tg.y;
    const uint r = tg.z;
    const Qw4VisRow vr = qw4_vis_row(p, page_table, sel, sel_count, slots, r);
    const uint chunk = qw4_split_chunk(p, vr.nvis);
    const uint nsplit = (vr.nvis + chunk - 1u) / chunk;
    if (s >= nsplit) {
        return;
    }
    const uint i0 = s * chunk;
    const uint i1 = min(vr.nvis, i0 + chunk);
    const uint G = max(p.heads / p.hk, 1u);
    const uint lanes = p.head_dim / 8u;
    const bool la = lane < lanes;
    const float sl2 = p.scale * kQw4Log2e;

    for (uint hh = sg; hh < G; hh += 8u) {
        const uint h = kvh * G + hh;
        float qf[8];
        float o[8];
        for (uint e = 0u; e < 8u; ++e) {
            qf[e] = 0.0f;
            o[e] = 0.0f;
        }
        if (la) {
            qw4_unpack8(*reinterpret_cast<device const uint4*>(q + ulong(r) * p.q_row_stride +
                                                              ulong(h) * p.q_head_stride + lane * 8u), qf);
        }
        float m = -INFINITY;
        float l = 0.0f;
        for (uint i = i0; i < i1; i += 4u) {
            const uint nb = min(4u, i1 - i);
            uint4 kq[4];
            uint4 vq[4];
            for (uint b = 0u; b < 4u; ++b) {
                kq[b] = uint4(0u);
                vq[b] = uint4(0u);
                if (b < nb && la) {
                    const uint pos = qw4_vis_pos(vr, i + b);
                    const ulong a = qw4_kv_addr(vr.pt, pos, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                    kq[b] = *reinterpret_cast<device const uint4*>(k_pool + a);
                    vq[b] = *reinterpret_cast<device const uint4*>(v_pool + a);
                }
            }
            float sc[4];
            for (uint b = 0u; b < 4u; ++b) {
                float kf[8];
                qw4_unpack8(kq[b], kf);
                float acc = 0.0f;
                for (uint e = 0u; e < 8u; ++e) {
                    acc = fma(qf[e], kf[e], acc);
                }
                sc[b] = (b < nb) ? qw4_simd_sum(acc) * sl2 : -INFINITY;
            }
            const float mn = max(max(m, max(sc[0], sc[1])), max(sc[2], sc[3]));
            const float corr = (m == -INFINITY) ? 0.0f : precise::exp2(m - mn);
            float pe[4];
            for (uint b = 0u; b < 4u; ++b) {
                pe[b] = (b < nb) ? precise::exp2(sc[b] - mn) : 0.0f;
            }
            l = (((l * corr + pe[0]) + pe[1]) + pe[2]) + pe[3];
            for (uint e = 0u; e < 8u; ++e) {
                o[e] *= corr;
            }
            for (uint b = 0u; b < 4u; ++b) {
                float vf[8];
                qw4_unpack8(vq[b], vf);
                for (uint e = 0u; e < 8u; ++e) {
                    o[e] = fma(pe[b], vf[e], o[e]);
                }
            }
            m = mn;
        }
        const ulong slot = (ulong(r) * p.heads + h) * p.max_splits + s;
        if (la) {
            device float4* po = reinterpret_cast<device float4*>(part_o + slot * p.head_dim + lane * 8u);
            po[0] = float4(o[0], o[1], o[2], o[3]);
            po[1] = float4(o[4], o[5], o[6], o[7]);
        }
        if (lane == 0u) {
            part_ml[slot * 2u] = m;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

template <bool WHT>
inline void qw4_attn_merge_body(
    device const ushort*         gate,
    device const uint*           sel_count,
    device const Qw4AttnSlot*    slots,
    device const float*          part_o,
    device const float*          part_ml,
    device ushort*               out,
    device float*                x_rot,
    device const uint*           sign_bits,
    constant Qw4AttnSplitParams& p,
    uint                         rot_stride,
    uint                         sign_mode,
    uint                         seed_lo,
    uint                         seed_hi,
    threadgroup ushort*          tg_wht,
    uint2                        tg,
    uint                         tid,
    uint                         sg,
    uint                         lane)
{
    const uint h = tg.x;
    const uint r = tg.y;
    const Qw4VisRow vr = qw4_vis_row(p, nullptr, nullptr, sel_count, slots, r);
    const uint chunk = qw4_split_chunk(p, vr.nvis);
    const uint nsplit = (vr.nvis + chunk - 1u) / chunk;
    const ulong base = (ulong(r) * p.heads + h) * p.max_splits;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float M = part_ml[base * 2u];
        for (uint s = 1u; s < nsplit; ++s) {
            M = max(M, part_ml[(base + s) * 2u]);
        }
        float L = 0.0f;
        float O = 0.0f;
        for (uint s = 0u; s < nsplit; ++s) {
            const float ms = part_ml[(base + s) * 2u];
            const float f = (ms == -INFINITY) ? 0.0f : precise::exp2(ms - M);
            L = fma(part_ml[(base + s) * 2u + 1u], f, L);
            O = fma(part_o[(base + s) * p.head_dim + d], f, O);
        }
        const float ov = qw4_rA(precise::divide(O, L));
        const float gv = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[ulong(r) * p.g_row_stride + ulong(h) * p.g_head_stride + d])));
        const ushort ob = qw4_f2bf(ov * gv);
        out[ulong(r) * p.o_row_stride + ulong(h) * p.o_head_stride + d] = ob;
        if (WHT) {
            tg_wht[d] = ob;
        }
    }
    if (WHT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw4_attn_wht128_epilogue(tg_wht, x_rot, sign_bits, p.head_dim, rot_stride,
                                 sign_mode, seed_lo, seed_hi, h, r, sg, lane);
    }
}

kernel void qw4_attn_merge(
    device const ushort*        gate      [[buffer(0)]],
    device const uint*          sel_count [[buffer(1)]],
    device const Qw4AttnSlot*   slots     [[buffer(2)]],
    device const float*         part_o    [[buffer(3)]],
    device const float*         part_ml   [[buffer(4)]],
    device ushort*              out       [[buffer(5)]],
    constant Qw4AttnSplitParams& p        [[buffer(6)]],
    uint2                       tg        [[threadgroup_position_in_grid]],
    uint                        tid       [[thread_index_in_threadgroup]],
    uint                        sg        [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]])
{
    threadgroup ushort tg_wht[1];
    qw4_attn_merge_body<false>(gate, sel_count, slots, part_o, part_ml, out, nullptr, nullptr,
                               p, 0u, 0u, 0u, 0u, tg_wht, tg, tid, sg, lane);
}

kernel void qw4_attn_merge_wht128(
    device const ushort*            gate      [[buffer(0)]],
    device const uint*              sel_count [[buffer(1)]],
    device const Qw4AttnSlot*       slots     [[buffer(2)]],
    device const float*             part_o    [[buffer(3)]],
    device const float*             part_ml   [[buffer(4)]],
    device ushort*                  out       [[buffer(5)]],
    device float*                   x_rot     [[buffer(6)]],
    device const uint*              sign_bits [[buffer(7)]],
    constant Qw4AttnSplitWhtParams& p         [[buffer(8)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sg        [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]])
{
    threadgroup ushort tg_wht[QW4_ATTN_MAX_HEAD_DIM];
    qw4_attn_merge_body<true>(gate, sel_count, slots, part_o, part_ml, out, x_rot, sign_bits,
                              p.base, p.rot_stride, p.sign_mode, p.seed_lo, p.seed_hi, tg_wht, tg, tid, sg, lane);
}

// =========================================================================================================
// M5 decode fusions (IEEE-strict, 0-bit identical to the unfused M4 sequences).
// ---------------------------------------------------------------------------------------------------------
// qw4_rmsnorm_rope64 == qw4_rmsnorm (qw4_norm_hc.metal) + qw4_rope64 applied in place to its BF16 output:
//   pass 1: the 256-thread fma chain + qw4_tg_sum256, precise divide / rsqrt, gain (1 + w) or w with weight
//           segment j % (w_len / L), y = f2bf((x * rs) * g) into threadgroup memory (the exact BF16 that
//           qw4_rmsnorm stores);
//   pass 2: NeoX mRoPE pairs (d, d + 32), d < 32, on those BF16 bits (axis selection / theta / qw4_rope_pair as
//           qw4_rope64), dims >= 64 copied bit-for-bit.
// In place (x == y) is allowed (every read of a (row, head) precedes its barrier and writes).
// Buffers: 0 x BF16 | 1 w BF16 [w_len] | 2 positions I32 [3, pos_stride] | 3 inv_freq F32 [32] | 4 y BF16
//          5 params. Grid (heads, rows) x 256. 64 <= head_dim <= 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_rmsnorm_rope64(
    device const ushort*           x        [[buffer(0)]],
    device const ushort*           w        [[buffer(1)]],
    device const int*              pos      [[buffer(2)]],
    device const float*            inv_freq [[buffer(3)]],
    device ushort*                 y        [[buffer(4)]],
    constant Qw4RmsNormRopeParams& p        [[buffer(5)]],
    uint2                          tg       [[threadgroup_position_in_grid]],
    uint                           tid      [[thread_index_in_threadgroup]],
    uint                           sg       [[simdgroup_index_in_threadgroup]],
    uint                           lane     [[thread_index_in_simdgroup]])
{
    threadgroup float  red[8];
    threadgroup ushort ty[QW4_ATTN_MAX_HEAD_DIM];
    const uint j = tg.x;
    const uint r = tg.y;
    const uint L = p.seg_len;
    device const ushort* xin  = x + ulong(r) * p.x_row_stride + ulong(j) * p.x_seg_stride;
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
        ty[c] = qw4_f2bf((v * rs) * g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
        qw4_rope_pair(qw4_bf2f(ty[i]), qw4_bf2f(ty[i + QW4_ROT_PAIRS]), theta, y1, y2);
        yout[i] = y1;
        yout[i + QW4_ROT_PAIRS] = y2;
    }
    for (uint d = QW4_ROT_DIM + tid; d < L; d += 256u) {
        yout[d] = ty[d];
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_compress_batch: B <= 16 slots (Qw4QsaBatchSlot), slot b = tg.y runs exactly qw4_qsa_compress on its own
// k_rows / tail / pool / pos0 / rows / pos_offset (shared k_layernorm w + inv_freq). Threadgroup tg.x = group
// g_lo + tg.x of the slot (exits past the slot's completing groups).
// Buffers: 0 slots | 1 w BF16 [128] | 2 inv_freq F32 [32] | 3 params. Grid ((rows + 3) / 4, B) x 128.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_qsa_compress_batch(
    device const Qw4QsaBatchSlot* slots    [[buffer(0)]],
    device const ushort*          w        [[buffer(1)]],
    device const float*           inv_freq [[buffer(2)]],
    constant Qw4QsaBatchParams&   p        [[buffer(3)]],
    uint2                         tg       [[threadgroup_position_in_grid]],
    uint                          tid      [[thread_index_in_threadgroup]],
    uint                          sg       [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_red[4];
    threadgroup float tg_kn[QW4_QSA_DIM];
    if (tg.y >= p.batch) {
        return;
    }
    device const Qw4QsaBatchSlot& sl = slots[tg.y];
    const uint rows  = min(sl.rows != 0u ? sl.rows : p.rows, p.rows);
    const uint lpos0 = sl.pos0 + sl.pos_offset;
    const uint g_lo  = lpos0 / QW4_QSA_RATIO;
    const uint g_hi  = (lpos0 + rows) / QW4_QSA_RATIO;
    const uint g     = g_lo + tg.x;
    if (g >= g_hi) {
        return; // uniform per threadgroup
    }
    device const ushort* k_rows = sl.k_rows;
    device const ushort* tail   = sl.tail;
    device ushort*       pool   = sl.pool;
    const uint d = tid;

    float sum = 0.0f;
    for (uint i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint ps = g * QW4_QSA_RATIO + i;
        const ushort b = (ps < lpos0) ? tail[(ps % QW4_QSA_RATIO) * QW4_QSA_DIM + d]
                                      : k_rows[ulong(ps - lpos0) * p.k_stride + d];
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

// qw4_qsa_tail_commit_batch: slot b = threadgroup b runs exactly qw4_qsa_tail_commit (accepted = slot rows).
// Buffers: 0 slots | 1 params. Grid B x 128.
kernel void qw4_qsa_tail_commit_batch(
    device const Qw4QsaBatchSlot* slots [[buffer(0)]],
    constant Qw4QsaBatchParams&   p     [[buffer(1)]],
    uint                          tg    [[threadgroup_position_in_grid]],
    uint                          tid   [[thread_index_in_threadgroup]])
{
    if (tg >= p.batch) {
        return;
    }
    device const Qw4QsaBatchSlot& sl = slots[tg];
    const uint acc = min(sl.rows != 0u ? sl.rows : p.rows, p.rows);
    device const ushort* k_rows = sl.k_rows;
    device ushort*       tail   = sl.tail;
    for (uint i = 0u; i < acc; ++i) {
        const uint ps = sl.pos0 + sl.pos_offset + i;
        tail[(ps % QW4_QSA_RATIO) * QW4_QSA_DIM + tid] = k_rows[ulong(i) * p.k_stride + tid];
    }
}

// qw4_qsa_tail_commit_all (M5 commit frame 3): layer l = threadgroup l runs exactly qw4_qsa_tail_commit on
// k_rows + l * k_layer_stride and tail + l * tail_layer_stride (bytes). Buffers: 0 k_rows | 1 tail | 2 params.
// Grid layers x 128.
kernel void qw4_qsa_tail_commit_all(
    device const uchar*           k_all    [[buffer(0)]],
    device uchar*                 tail_all [[buffer(1)]],
    constant Qw4QsaTailAllParams& p        [[buffer(2)]],
    uint                          tg       [[threadgroup_position_in_grid]],
    uint                          tid      [[thread_index_in_threadgroup]])
{
    if (tg >= p.layers) {
        return;
    }
    device const ushort* k_rows = reinterpret_cast<device const ushort*>(k_all + ulong(tg) * p.k_layer_stride);
    device ushort*       tail   = reinterpret_cast<device ushort*>(tail_all + ulong(tg) * p.tail_layer_stride);
    for (uint i = 0u; i < p.accepted; ++i) {
        const uint ps = p.pos0 + p.pos_offset + i;
        tail[(ps % QW4_QSA_RATIO) * QW4_QSA_DIM + tid] = k_rows[ulong(i) * p.k_stride + tid];
    }
}

// =========================================================================================================
// Phase D Stage D-3: R <= 16 branched tree verify QSA, Attention, KV compaction, and BF16 row gather
// =========================================================================================================
static inline uint qw4_tree_depth(constant const Qw4TreeRouting& rt, uint r) {
    return (rt.depth_packed[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

static inline uint qw4_tree_node(constant const Qw4TreeRouting& rt, uint r, uint rel_d) {
    return (rt.path_packed[(r << 2u) + (rel_d >> 2u)] >> ((rel_d & 3u) * 8u)) & 0xFFu;
}

static inline uint qw4_chain_node(constant const uint* chain_packed, uint i) {
    return (chain_packed[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// qw4_qsa_compress_tree: computes virtual QSA groups [pos0 / 4 .. pos0 / 4 + 3] per tree row r along root->r.
// Grid (4, R) x 128. virt_pool: BF16 [R, 4, 128].
kernel void qw4_qsa_compress_tree(
    device const ushort*             k_rows    [[buffer(0)]],
    device const ushort*             tail      [[buffer(1)]],
    device const ushort*             w         [[buffer(2)]],
    device const float*              inv_freq  [[buffer(3)]],
    device ushort*                   virt_pool [[buffer(4)]],
    constant Qw4QsaCompressTreeParams& p       [[buffer(5)]],
    uint2                            tg        [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]],
    uint                             sg        [[simdgroup_index_in_threadgroup]],
    uint                             lane      [[thread_index_in_simdgroup]])
{
    threadgroup float tg_red[4];
    threadgroup float tg_kn[QW4_QSA_DIM];
    const uint vg = tg.x;
    const uint r = tg.y;
    if (vg >= 4u || r >= p.rows) {
        return;
    }
    const uint d = tid;
    const uint cg_base = p.pos0 / QW4_QSA_RATIO;
    const uint g = cg_base + vg;
    const uint depth_r = qw4_tree_depth(p.rt, r);
    const uint cg = (p.pos0 + depth_r + 1u) / QW4_QSA_RATIO;
    if (g >= cg) {
        return;
    }

    float sum = 0.0f;
    for (uint i = 0u; i < QW4_QSA_RATIO; ++i) {
        const uint pos = g * QW4_QSA_RATIO + i;
        ushort b;
        if (pos < p.pos0) {
            b = tail[(pos % QW4_QSA_RATIO) * QW4_QSA_DIM + d];
        } else {
            const uint node = qw4_tree_node(p.rt, r, pos - p.pos0);
            b = k_rows[ulong(node) * p.k_stride + d];
        }
        sum += qw4_bf2f(b);
    }
    const float kbar = qw4_rA(sum * 0.25f);
    const float ss = qw4_tg_sum128(kbar * kbar, tg_red, sg, lane);
    const float rs = precise::rsqrt(precise::divide(ss, float(QW4_QSA_DIM)) + p.eps);
    tg_kn[d] = qw4_rA((kbar * rs) * (1.0f + qw4_bf2f(w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* dst = virt_pool + (ulong(r) * 4u + vg) * QW4_QSA_DIM;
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

// qw4_qsa_score_tree: scores committed pool[0..cg_base) + virt_pool[r][0..3] per tree row r.
// Grid (ceil(n_groups / 256), R) x 256.
kernel void qw4_qsa_score_tree(
    device const ushort*           q         [[buffer(0)]],
    device const ushort*           pool      [[buffer(1)]],
    device const ushort*           virt_pool [[buffer(2)]],
    device float*                  scores    [[buffer(3)]],
    constant Qw4QsaScoreTreeParams& p        [[buffer(4)]],
    uint2                          gid       [[thread_position_in_grid]])
{
    const uint g = gid.x;
    const uint r = gid.y;
    if (g >= p.n_groups || r >= p.rows) {
        return;
    }
    const uint depth_r = qw4_tree_depth(p.rt, r);
    const uint cg = (p.pos0 + depth_r + 1u) / QW4_QSA_RATIO;
    const uint cg_base = p.pos0 / QW4_QSA_RATIO;
    float score = -INFINITY;
    if (g < cg) {
        device const ushort* kg = (g < cg_base)
                                      ? (pool + ulong(g) * QW4_QSA_DIM)
                                      : (virt_pool + (ulong(r) * 4u + (g - cg_base)) * QW4_QSA_DIM);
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

// qw4_attn_split_tree: FlashDecoding split pass for R <= 16 branched tree verify (paired with qw4_attn_merge).
// slots[r] provides t = pos0 + depth[r], sparse flag, sel, sel_count, page_table; pos >= base.pos0 reads tree_{k,v}.
// Grid (Hk, max_splits, R) x 256.
kernel void qw4_attn_split_tree(
    device const ushort*            q       [[buffer(0)]],
    device const ushort*            k_pool  [[buffer(1)]],
    device const ushort*            v_pool  [[buffer(2)]],
    device const ushort*            tree_k  [[buffer(3)]],
    device const ushort*            tree_v  [[buffer(4)]],
    device const Qw4AttnSlot*       slots   [[buffer(5)]],
    device float*                   part_o  [[buffer(6)]],
    device float*                   part_ml [[buffer(7)]],
    constant Qw4AttnSplitTreeParams& p      [[buffer(8)]],
    uint3                           tg      [[threadgroup_position_in_grid]],
    uint                            sg      [[simdgroup_index_in_threadgroup]],
    uint                            lane    [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint s = tg.y;
    const uint r = tg.z;
    const Qw4VisRow vr = qw4_vis_row(p.base, nullptr, nullptr, nullptr, slots, r);
    const uint chunk = qw4_split_chunk(p.base, vr.nvis);
    const uint nsplit = (vr.nvis + chunk - 1u) / chunk;
    if (s >= nsplit) {
        return;
    }
    const uint i0 = s * chunk;
    const uint i1 = min(vr.nvis, i0 + chunk);
    const uint G = max(p.base.heads / p.base.hk, 1u);
    const uint lanes = p.base.head_dim / 8u;
    const bool la = lane < lanes;
    const float sl2 = p.base.scale * kQw4Log2e;

    for (uint hh = sg; hh < G; hh += 8u) {
        const uint h = kvh * G + hh;
        float qf[8];
        float o[8];
        for (uint e = 0u; e < 8u; ++e) {
            qf[e] = 0.0f;
            o[e] = 0.0f;
        }
        if (la) {
            qw4_unpack8(*reinterpret_cast<device const uint4*>(q + ulong(r) * p.base.q_row_stride +
                                                              ulong(h) * p.base.q_head_stride + lane * 8u),
                        qf);
        }
        float m = -INFINITY;
        float l = 0.0f;
        for (uint i = i0; i < i1; i += 4u) {
            const uint nb = min(4u, i1 - i);
            uint4 kq[4];
            uint4 vq[4];
            for (uint b = 0u; b < 4u; ++b) {
                kq[b] = uint4(0u);
                vq[b] = uint4(0u);
                if (b < nb && la) {
                    const uint pos = qw4_vis_pos(vr, i + b);
                    if (pos < p.base.pos0) {
                        const ulong a =
                            qw4_kv_addr(vr.pt, pos, p.base.page_tokens, p.base.hk, kvh, p.base.head_dim) + lane * 8u;
                        kq[b] = *reinterpret_cast<device const uint4*>(k_pool + a);
                        vq[b] = *reinterpret_cast<device const uint4*>(v_pool + a);
                    } else {
                        const uint node = qw4_tree_node(p.rt, r, pos - p.base.pos0);
                        const ulong a = (ulong(node) * p.base.hk + kvh) * p.base.head_dim + lane * 8u;
                        kq[b] = *reinterpret_cast<device const uint4*>(tree_k + a);
                        vq[b] = *reinterpret_cast<device const uint4*>(tree_v + a);
                    }
                }
            }
            float sc[4];
            for (uint b = 0u; b < 4u; ++b) {
                float kf[8];
                qw4_unpack8(kq[b], kf);
                float acc = 0.0f;
                for (uint e = 0u; e < 8u; ++e) {
                    acc = fma(qf[e], kf[e], acc);
                }
                sc[b] = (b < nb) ? qw4_simd_sum(acc) * sl2 : -INFINITY;
            }
            const float mn = max(max(m, max(sc[0], sc[1])), max(sc[2], sc[3]));
            const float corr = (m == -INFINITY) ? 0.0f : precise::exp2(m - mn);
            float pe[4];
            for (uint b = 0u; b < 4u; ++b) {
                pe[b] = (b < nb) ? precise::exp2(sc[b] - mn) : 0.0f;
            }
            l = (((l * corr + pe[0]) + pe[1]) + pe[2]) + pe[3];
            for (uint e = 0u; e < 8u; ++e) {
                o[e] *= corr;
            }
            for (uint b = 0u; b < 4u; ++b) {
                float vf[8];
                qw4_unpack8(vq[b], vf);
                for (uint e = 0u; e < 8u; ++e) {
                    o[e] = fma(pe[b], vf[e], o[e]);
                }
            }
            m = mn;
        }
        const ulong slot = (ulong(r) * p.base.heads + h) * p.base.max_splits + s;
        if (la) {
            device float4* po = reinterpret_cast<device float4*>(part_o + slot * p.base.head_dim + lane * 8u);
            po[0] = float4(o[0], o[1], o[2], o[3]);
            po[1] = float4(o[4], o[5], o[6], o[7]);
        }
        if (lane == 0u) {
            part_ml[slot * 2u] = m;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

// qw4_attn_decode_tree: fallback tree attention for geometry where split_ok is false.
// Grid (H, R) x 256.
kernel void qw4_attn_decode_tree(
    device const ushort*             q          [[buffer(0)]],
    device const ushort*             gate       [[buffer(1)]],
    device const ushort*             k_pool     [[buffer(2)]],
    device const ushort*             v_pool     [[buffer(3)]],
    device const int*                page_table [[buffer(4)]],
    device const int*                sel        [[buffer(5)]],
    device const uint*               sel_count  [[buffer(6)]],
    device const ushort*             tree_k     [[buffer(7)]],
    device const ushort*             tree_v     [[buffer(8)]],
    device ushort*                   out        [[buffer(9)]],
    constant Qw4AttnDecodeTreeParams& p         [[buffer(10)]],
    uint2                            tg         [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_index_in_threadgroup]],
    uint                             sg         [[simdgroup_index_in_threadgroup]],
    uint                             lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8][QW4_ATTN_MAX_HEAD_DIM];

    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= p.base.heads || r >= p.base.rows) {
        return;
    }
    const uint depth_r = qw4_tree_depth(p.rt, r);
    const uint t = p.base.pos0 + depth_r;
    const uint kvh = h / max(p.base.heads / p.base.hk, 1u);
    const uint per = p.base.head_dim / 32u;
    device const ushort* qr = q + ulong(r) * p.base.q_row_stride + ulong(h) * p.base.q_head_stride;

    float qf[8];
    float o[8];
    for (uint i = 0u; i < 8u; ++i) {
        qf[i] = (i < per) ? qw4_bf2f(qr[lane + 32u * i]) : 0.0f;
        o[i] = 0.0f;
    }
    const float sl2 = p.base.scale * kQw4Log2e;

    Qw4Visible vis;
    vis.selrow = sel + ulong(r) * p.base.sel_stride;
    const uint cg = (t + 1u) / QW4_QSA_RATIO;
    if (cg > p.budget_groups) {
        const uint nsel = sel_count[r];
        vis.nsel4 = nsel * QW4_QSA_RATIO;
        vis.tail0 = cg * QW4_QSA_RATIO;
        vis.nvis = vis.nsel4 + (t + 1u - vis.tail0);
    } else {
        vis.nsel4 = 0u;
        vis.tail0 = 0u;
        vis.nvis = t + 1u;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (uint i = sg; i < vis.nvis; i += 8u) {
        const uint pos = qw4_visible_pos(vis, i);
        const bool in_tree = (pos >= p.base.pos0);
        device const ushort* k_ptr;
        device const ushort* v_ptr;
        if (in_tree) {
            const uint node = qw4_tree_node(p.rt, r, pos - p.base.pos0);
            const ulong a = (ulong(node) * p.base.hk + kvh) * p.base.head_dim;
            k_ptr = tree_k + a;
            v_ptr = tree_v + a;
        } else {
            const ulong a = qw4_kv_addr(page_table, pos, p.base.page_tokens, p.base.hk, kvh, p.base.head_dim);
            k_ptr = k_pool + a;
            v_ptr = v_pool + a;
        }
        float acc = 0.0f;
        for (uint e = 0u; e < per; ++e) {
            acc = fma(qf[e], qw4_bf2f(k_ptr[lane + 32u * e]), acc);
        }
        const float s2 = qw4_simd_sum(acc) * sl2;
        const float mn = max(m, s2);
        const float corr = precise::exp2(m - mn);
        const float pe = precise::exp2(s2 - mn);
        l = fma(l, corr, pe);
        for (uint e = 0u; e < per; ++e) {
            o[e] = fma(pe, qw4_bf2f(v_ptr[lane + 32u * e]), o[e] * corr);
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

    for (uint d = tid; d < p.base.head_dim; d += 256u) {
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
        const float gv = qw4_rA(qw4_sigmoid(qw4_bf2f(
            gate[ulong(r) * p.base.g_row_stride + ulong(h) * p.base.g_head_stride + d])));
        out[ulong(r) * p.base.o_row_stride + ulong(h) * p.base.o_head_stride + d] = qw4_f2bf(ov * gv);
    }
}

// qw4_kv_append_tree: compacts accepted chain[0..accepted-1] from tree_{k,v} into paged {k,v}_pool at pos0..
// Grid (ceil(Hk * head_dim / 256), accepted) x 256.
kernel void qw4_kv_append_tree(
    device const ushort*           tree_k     [[buffer(0)]],
    device const ushort*           tree_v     [[buffer(1)]],
    device const int*              page_table [[buffer(2)]],
    device ushort*                 k_pool     [[buffer(3)]],
    device ushort*                 v_pool     [[buffer(4)]],
    constant Qw4KvAppendTreeParams& p         [[buffer(5)]],
    uint2                          gid        [[thread_position_in_grid]])
{
    const uint e = gid.x;
    const uint r = gid.y;
    if (e >= p.hk * p.head_dim || r >= p.accepted) {
        return;
    }
    const uint node = qw4_chain_node(p.chain_packed, r);
    const uint kvh = e / p.head_dim;
    const uint d = e % p.head_dim;
    const ulong a = qw4_kv_addr(page_table, p.pos0 + r, p.page_tokens, p.hk, kvh, p.head_dim) + d;
    k_pool[a] = tree_k[ulong(node) * p.k_row_stride + e];
    v_pool[a] = tree_v[ulong(node) * p.v_row_stride + e];
}

// qw4_gather_rows_bf16: gathers BF16 rows dst[r] = src[chain[r]] (for ikeep & sc.taps compaction on tree commit).
// Grid (ceil(cols / 256), accepted) x 256.
kernel void qw4_gather_rows_bf16(
    device const ushort*         src [[buffer(0)]],
    device ushort*               dst [[buffer(1)]],
    constant Qw4GatherRowsParams& p  [[buffer(2)]],
    uint2                        gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.cols || r >= p.accepted) {
        return;
    }
    const uint node = qw4_chain_node(p.chain_packed, r);
    dst[ulong(r) * p.dst_stride + c] = src[ulong(node) * p.src_stride + c];
}

// =========================================================================================================
// Phase P: Multi-row KV-sharing dense split-KV, swizzled group-amortized sparse split-KV,
//          and vectorized multi-row QSA score (all IEEE-strict `-fno-fast-math`, 0-bit identical).
// =========================================================================================================

// ---------------------------------------------------------------------------------------------------------
// qw4_qsa_score_p6p_r<R>: 4-threads-per-group coalesced QSA score (G_BLK = 32 groups per 128-thread TG).
// pool is loaded ONCE coalesced into threadgroup tk[32][16] (8 KiB) and shared across R = 1..8 rows;
// q is loaded ONCE into threadgroup tq[R][4][16] (<= 8 KiB). Exact d = 0..127 fma order (0-bit identical
// to qw4_qsa_score). Grid (ceil(n_groups / 32), 1) x 128.
// ---------------------------------------------------------------------------------------------------------
constant uint kQw4QsaP6pGBlk = 32u;

template <uint RR>
inline void qw4_qsa_score_p6p_body(
    device const ushort*        q,
    device const ushort*        pool,
    device float*               scores,
    constant Qw4QsaScoreParams& p,
    threadgroup uint4*          tk,
    threadgroup uint4*          tq,
    uint                        tg,
    uint                        tid)
{
    constexpr uint TPG = kQw4QsaP6pGBlk * 4u;
    const uint H = min(p.n_heads, 4u);
    const uint g0 = tg * kQw4QsaP6pGBlk;
    const uint g_valid = (g0 < p.n_groups) ? min(kQw4QsaP6pGBlk, p.n_groups - g0) : 0u;
    const uint total_k4 = g_valid * 16u;
    for (uint idx = tid; idx < total_k4; idx += TPG) {
        tk[idx] = *reinterpret_cast<device const uint4*>(pool + ulong(g0) * QW4_QSA_DIM + idx * 8u);
    }
    const uint total_q4 = RR * H * 16u;
    for (uint idx = tid; idx < total_q4; idx += TPG) {
        const uint c = idx & 15u;
        const uint hr = idx >> 4u;
        const uint h = hr % H;
        const uint r = hr / H;
        tq[(r * 4u + h) * 16u + c] = *reinterpret_cast<device const uint4*>(
            q + ulong(r) * p.q_row_stride + ulong(h) * p.q_head_stride + c * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gl = tid >> 2u;
    const uint h = tid & 3u;
    const uint g = g0 + gl;

    float dot[RR];
    for (uint r = 0u; r < RR; ++r) {
        dot[r] = 0.0f;
    }
    if (g < p.n_groups && h < H) {
        threadgroup const uint4* kg4 = tk + gl * 16u;
        threadgroup const uint4* qh4 = tq + h * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            float kf[8];
            qw4_unpack8(kg4[c], kf);
            for (uint r = 0u; r < RR; ++r) {
                float qf[8];
                qw4_unpack8(qh4[r * 64u + c], qf);
                float a = dot[r];
                _Pragma("clang loop unroll(full)")
                for (uint e = 0u; e < 8u; ++e) {
                    a = fma(qf[e], kf[e], a);
                }
                dot[r] = a;
            }
        }
    }
    const uint lane = tid & 31u;
    for (uint r = 0u; r < RR; ++r) {
        float tot = 0.0f;
        for (uint hh = 0u; hh < 4u; ++hh) {
            const float dv = simd_shuffle(dot[r], ushort((lane & ~3u) | hh));
            if (hh < H) {
                tot += max(dv, 0.0f);
            }
        }
        if (h == 0u && g < p.n_groups) {
            const uint t = p.pos0 + r;
            const uint cg = (t + 1u) / QW4_QSA_RATIO;
            scores[ulong(r) * p.score_stride + g] = (g < cg) ? precise::divide(tot, kQw4SqrtQsaDim) : -INFINITY;
        }
    }
}

#define QW4_QSA_SCORE_P6P_KERNEL(RR)                                        \
    kernel void qw4_qsa_score_p6p_r##RR(                                    \
        device const ushort*        q      [[buffer(0)]],                   \
        device const ushort*        pool   [[buffer(1)]],                   \
        device float*               scores [[buffer(2)]],                   \
        constant Qw4QsaScoreParams& p      [[buffer(3)]],                   \
        uint                        tg     [[threadgroup_position_in_grid]],\
        uint                        tid    [[thread_index_in_threadgroup]]) \
    {                                                                       \
        threadgroup uint4 tk[kQw4QsaP6pGBlk * 16u];                         \
        threadgroup uint4 tq[RR * 4u * 16u];                                \
        qw4_qsa_score_p6p_body<RR>(q, pool, scores, p, tk, tq, tg, tid);    \
    }

QW4_QSA_SCORE_P6P_KERNEL(1)
QW4_QSA_SCORE_P6P_KERNEL(2)
QW4_QSA_SCORE_P6P_KERNEL(3)
QW4_QSA_SCORE_P6P_KERNEL(4)
QW4_QSA_SCORE_P6P_KERNEL(5)
QW4_QSA_SCORE_P6P_KERNEL(6)
QW4_QSA_SCORE_P6P_KERNEL(7)
QW4_QSA_SCORE_P6P_KERNEL(8)

#undef QW4_QSA_SCORE_P6P_KERNEL

// ---------------------------------------------------------------------------------------------------------
// qw4_attn_split_mr_p6p_b<BR>: Dense Multi-Row KV-Sharing split-KV pass (sparse == 0, batched == 0,
// R = 2..8, when chunk(pos0) == chunk(pos0 + R - 1)). Each TG handles (r_blk, kvh, split) with BR rows,
// loading k_pool & v_pool ONCE per 4-key step and computing exact per-row fma + qw4_simd_sum + precise::exp2
// online softmax (0-bit identical to qw4_attn_split / R = 1).
// Grid: (ceil(rows / BR), Hk, max_splits) x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint BR>
inline void qw4_attn_split_mr_p6p_body(
    device const ushort*         q,
    device const ushort*         k_pool,
    device const ushort*         v_pool,
    device const int*            page_table,
    device float*                part_o,
    device float*                part_ml,
    constant Qw4AttnSplitParams& p,
    uint3                        tg,
    uint                         sg,
    uint                         lane)
{
    const uint r_blk = tg.x;
    const uint kvh = tg.y;
    const uint s = tg.z;
    const uint r_base = r_blk * BR;
    if (r_base >= p.rows) {
        return;
    }
    const uint chunk = qw4_split_chunk(p, p.pos0 + r_base + 1u);
    const uint i0 = s * chunk;
    const uint r_end = min(p.rows, r_base + BR) - 1u;
    const uint nvis_max = p.pos0 + r_end + 1u;
    if (i0 >= nvis_max) {
        return;
    }
    const uint i1_max = min(nvis_max, i0 + chunk);
    const uint G = max(p.heads / p.hk, 1u);
    const uint lanes = p.head_dim / 8u;
    const bool la = lane < lanes;
    const float sl2 = p.scale * kQw4Log2e;
    const ulong kv_step = ulong(p.hk) * p.head_dim;

    uint i1_r[BR];
    bool all_full = (r_base + BR <= p.rows);
    for (uint rr = 0u; rr < BR; ++rr) {
        const uint r = r_base + rr;
        const uint nvis_r = p.pos0 + r + 1u;
        i1_r[rr] = (r < p.rows && i0 < nvis_r) ? min(nvis_r, i0 + chunk) : 0u;
        all_full = all_full && (i1_r[rr] == i1_max);
    }

    for (uint hh = sg; hh < G; hh += 8u) {
        const uint h = kvh * G + hh;
        float qf[BR][8];
        float m[BR];
        float l[BR];
        float o[BR][8];
        for (uint rr = 0u; rr < BR; ++rr) {
            m[rr] = -INFINITY;
            l[rr] = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                qf[rr][e] = 0.0f;
                o[rr][e] = 0.0f;
            }
            if (la && i0 < i1_r[rr]) {
                const uint r = r_base + rr;
                qw4_unpack8(*reinterpret_cast<device const uint4*>(
                    q + ulong(r) * p.q_row_stride + ulong(h) * p.q_head_stride + lane * 8u), qf[rr]);
            }
        }
        if (all_full) {
            for (uint i = i0; i < i1_max; i += 4u) {
                const uint nb = min(4u, i1_max - i);
                uint4 kq[4];
                uint4 vq[4];
                for (uint b = 0u; b < 4u; ++b) {
                    kq[b] = uint4(0u);
                    vq[b] = uint4(0u);
                }
                if (la) {
                    const uint slot0 = i % p.page_tokens;
                    if (nb == 4u && slot0 + 3u < p.page_tokens) {
                        const ulong a0 =
                            (ulong(uint(page_table[i / p.page_tokens])) * p.page_tokens + slot0) * kv_step +
                            ulong(kvh) * p.head_dim + lane * 8u;
                        kq[0] = *reinterpret_cast<device const uint4*>(k_pool + a0);
                        vq[0] = *reinterpret_cast<device const uint4*>(v_pool + a0);
                        kq[1] = *reinterpret_cast<device const uint4*>(k_pool + a0 + kv_step);
                        vq[1] = *reinterpret_cast<device const uint4*>(v_pool + a0 + kv_step);
                        kq[2] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 2u * kv_step);
                        vq[2] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 2u * kv_step);
                        kq[3] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 3u * kv_step);
                        vq[3] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 3u * kv_step);
                    } else {
                        for (uint b = 0u; b < nb; ++b) {
                            const ulong a =
                                qw4_kv_addr(page_table, i + b, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                            kq[b] = *reinterpret_cast<device const uint4*>(k_pool + a);
                            vq[b] = *reinterpret_cast<device const uint4*>(v_pool + a);
                        }
                    }
                }
                float sc[BR][4];
                for (uint b = 0u; b < 4u; ++b) {
                    float kf[8];
                    qw4_unpack8(kq[b], kf);
                    for (uint rr = 0u; rr < BR; ++rr) {
                        float acc = 0.0f;
                        for (uint e = 0u; e < 8u; ++e) {
                            acc = fma(qf[rr][e], kf[e], acc);
                        }
                        sc[rr][b] = (b < nb) ? qw4_simd_sum(acc) * sl2 : -INFINITY;
                    }
                }
                for (uint rr = 0u; rr < BR; ++rr) {
                    const float mn = max(max(m[rr], max(sc[rr][0], sc[rr][1])), max(sc[rr][2], sc[rr][3]));
                    const float corr = (m[rr] == -INFINITY) ? 0.0f : precise::exp2(m[rr] - mn);
                    for (uint b = 0u; b < 4u; ++b) {
                        sc[rr][b] = (b < nb) ? precise::exp2(sc[rr][b] - mn) : 0.0f;
                    }
                    l[rr] = (((l[rr] * corr + sc[rr][0]) + sc[rr][1]) + sc[rr][2]) + sc[rr][3];
                    for (uint e = 0u; e < 8u; ++e) {
                        o[rr][e] *= corr;
                    }
                    m[rr] = mn;
                }
                for (uint b = 0u; b < 4u; ++b) {
                    float vf[8];
                    qw4_unpack8(vq[b], vf);
                    for (uint rr = 0u; rr < BR; ++rr) {
                        const float pb = sc[rr][b];
                        for (uint e = 0u; e < 8u; ++e) {
                            o[rr][e] = fma(pb, vf[e], o[rr][e]);
                        }
                    }
                }
            }
        } else {
            for (uint i = i0; i < i1_max; i += 4u) {
                const uint nb_max = min(4u, i1_max - i);
                uint4 kq[4];
                uint4 vq[4];
                for (uint b = 0u; b < 4u; ++b) {
                    kq[b] = uint4(0u);
                    vq[b] = uint4(0u);
                }
                if (la) {
                    const uint slot0 = i % p.page_tokens;
                    if (nb_max == 4u && slot0 + 3u < p.page_tokens) {
                        const ulong a0 =
                            (ulong(uint(page_table[i / p.page_tokens])) * p.page_tokens + slot0) * kv_step +
                            ulong(kvh) * p.head_dim + lane * 8u;
                        kq[0] = *reinterpret_cast<device const uint4*>(k_pool + a0);
                        vq[0] = *reinterpret_cast<device const uint4*>(v_pool + a0);
                        kq[1] = *reinterpret_cast<device const uint4*>(k_pool + a0 + kv_step);
                        vq[1] = *reinterpret_cast<device const uint4*>(v_pool + a0 + kv_step);
                        kq[2] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 2u * kv_step);
                        vq[2] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 2u * kv_step);
                        kq[3] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 3u * kv_step);
                        vq[3] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 3u * kv_step);
                    } else {
                        for (uint b = 0u; b < nb_max; ++b) {
                            const ulong a =
                                qw4_kv_addr(page_table, i + b, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                            kq[b] = *reinterpret_cast<device const uint4*>(k_pool + a);
                            vq[b] = *reinterpret_cast<device const uint4*>(v_pool + a);
                        }
                    }
                }
                float sc[BR][4];
                for (uint rr = 0u; rr < BR; ++rr) {
                    for (uint b = 0u; b < 4u; ++b) {
                        sc[rr][b] = -INFINITY;
                    }
                }
                for (uint b = 0u; b < nb_max; ++b) {
                    float kf[8];
                    qw4_unpack8(kq[b], kf);
                    for (uint rr = 0u; rr < BR; ++rr) {
                        if (i + b < i1_r[rr]) {
                            float acc = 0.0f;
                            for (uint e = 0u; e < 8u; ++e) {
                                acc = fma(qf[rr][e], kf[e], acc);
                            }
                            sc[rr][b] = qw4_simd_sum(acc) * sl2;
                        }
                    }
                }
                for (uint rr = 0u; rr < BR; ++rr) {
                    if (i < i1_r[rr]) {
                        const uint nb = min(4u, i1_r[rr] - i);
                        const float mn = max(max(m[rr], max(sc[rr][0], sc[rr][1])), max(sc[rr][2], sc[rr][3]));
                        const float corr = (m[rr] == -INFINITY) ? 0.0f : precise::exp2(m[rr] - mn);
                        for (uint b = 0u; b < 4u; ++b) {
                            sc[rr][b] = (b < nb) ? precise::exp2(sc[rr][b] - mn) : 0.0f;
                        }
                        l[rr] = (((l[rr] * corr + sc[rr][0]) + sc[rr][1]) + sc[rr][2]) + sc[rr][3];
                        for (uint e = 0u; e < 8u; ++e) {
                            o[rr][e] *= corr;
                        }
                        m[rr] = mn;
                    } else {
                        for (uint b = 0u; b < 4u; ++b) {
                            sc[rr][b] = 0.0f;
                        }
                    }
                }
                for (uint b = 0u; b < 4u; ++b) {
                    float vf[8];
                    if (b < nb_max) {
                        qw4_unpack8(vq[b], vf);
                    } else {
                        for (uint e = 0u; e < 8u; ++e) {
                            vf[e] = 0.0f;
                        }
                    }
                    for (uint rr = 0u; rr < BR; ++rr) {
                        if (i < i1_r[rr]) {
                            const float pb = sc[rr][b];
                            const bool vb = (i + b < i1_r[rr]);
                            for (uint e = 0u; e < 8u; ++e) {
                                o[rr][e] = fma(pb, vb ? vf[e] : 0.0f, o[rr][e]);
                            }
                        }
                    }
                }
            }
        }
        for (uint rr = 0u; rr < BR; ++rr) {
            if (i0 < i1_r[rr]) {
                const uint r = r_base + rr;
                const ulong slot = (ulong(r) * p.heads + h) * p.max_splits + s;
                if (la) {
                    device float4* po = reinterpret_cast<device float4*>(part_o + slot * p.head_dim + lane * 8u);
                    po[0] = float4(o[rr][0], o[rr][1], o[rr][2], o[rr][3]);
                    po[1] = float4(o[rr][4], o[rr][5], o[rr][6], o[rr][7]);
                }
                if (lane == 0u) {
                    part_ml[slot * 2u] = m[rr];
                    part_ml[slot * 2u + 1u] = l[rr];
                }
            }
        }
    }
}

#define QW4_ATTN_SPLIT_MR_P6P_KERNEL(BR)                                                \
    kernel void qw4_attn_split_mr_p6p(                                                  \
        device const ushort*         q          [[buffer(0)]],                          \
        device const ushort*         k_pool     [[buffer(1)]],                          \
        device const ushort*         v_pool     [[buffer(2)]],                          \
        device const int*            page_table [[buffer(3)]],                          \
        device const int*            sel        [[buffer(4)]],                          \
        device const uint*           sel_count  [[buffer(5)]],                          \
        device const Qw4AttnSlot*    slots      [[buffer(6)]],                          \
        device float*                part_o     [[buffer(7)]],                          \
        device float*                part_ml    [[buffer(8)]],                          \
        constant Qw4AttnSplitParams& p          [[buffer(9)]],                          \
        uint3                        tg         [[threadgroup_position_in_grid]],       \
        uint                         sg         [[simdgroup_index_in_threadgroup]],     \
        uint                         lane       [[thread_index_in_simdgroup]])          \
    {                                                                                   \
        (void)sel; (void)sel_count; (void)slots;                                        \
        qw4_attn_split_mr_p6p_body<BR>(q, k_pool, v_pool, page_table, part_o, part_ml, p, tg, sg, lane); \
    }

QW4_ATTN_SPLIT_MR_P6P_KERNEL(2)

#undef QW4_ATTN_SPLIT_MR_P6P_KERNEL

// ---------------------------------------------------------------------------------------------------------
// qw4_attn_split_swz_p6p: Row-inner swizzled & QSA group-amortized split-KV pass (batched == 0, R = 1..8).
// Grid: (rows, Hk, max_splits) x 256 -> r = tg.x is INNER so all R rows for one (kvh, split) co-schedule
// into L2/SLC concurrently. Inside the 4-key loop, aligned QSA groups with page_tokens % 4 == 0 compute
// qw4_kv_addr ONCE for key 0 and step + ulong(p.hk) * p.head_dim for keys 1..3.
// 0-bit identical to qw4_attn_split.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_attn_split_swz_p6p(
    device const ushort*         q          [[buffer(0)]],
    device const ushort*         k_pool     [[buffer(1)]],
    device const ushort*         v_pool     [[buffer(2)]],
    device const int*            page_table [[buffer(3)]],
    device const int*            sel        [[buffer(4)]],
    device const uint*           sel_count  [[buffer(5)]],
    device const Qw4AttnSlot*    slots      [[buffer(6)]],
    device float*                part_o     [[buffer(7)]],
    device float*                part_ml    [[buffer(8)]],
    constant Qw4AttnSplitParams& p          [[buffer(9)]],
    uint3                        tg         [[threadgroup_position_in_grid]],
    uint                         sg         [[simdgroup_index_in_threadgroup]],
    uint                         lane       [[thread_index_in_simdgroup]])
{
    const uint r = tg.x;
    const uint kvh = tg.y;
    const uint s = tg.z;
    const Qw4VisRow vr = qw4_vis_row(p, page_table, sel, sel_count, slots, r);
    const uint chunk = qw4_split_chunk(p, vr.nvis);
    const uint nsplit = (vr.nvis + chunk - 1u) / chunk;
    if (s >= nsplit) {
        return;
    }
    const uint i0 = s * chunk;
    const uint i1 = min(vr.nvis, i0 + chunk);
    const uint G = max(p.heads / p.hk, 1u);
    const uint lanes = p.head_dim / 8u;
    const bool la = lane < lanes;
    const float sl2 = p.scale * kQw4Log2e;
    const ulong kv_step = ulong(p.hk) * p.head_dim;
    const bool pt4 = (p.page_tokens & 3u) == 0u;

    for (uint hh = sg; hh < G; hh += 8u) {
        const uint h = kvh * G + hh;
        float qf[8];
        float o[8];
        for (uint e = 0u; e < 8u; ++e) {
            qf[e] = 0.0f;
            o[e] = 0.0f;
        }
        if (la) {
            qw4_unpack8(*reinterpret_cast<device const uint4*>(q + ulong(r) * p.q_row_stride +
                                                              ulong(h) * p.q_head_stride + lane * 8u), qf);
        }
        float m = -INFINITY;
        float l = 0.0f;
        for (uint i = i0; i < i1; i += 4u) {
            const uint nb = min(4u, i1 - i);
            uint4 kq[4];
            uint4 vq[4];
            for (uint b = 0u; b < 4u; ++b) {
                kq[b] = uint4(0u);
                vq[b] = uint4(0u);
            }
            if (la) {
                if (nb == 4u && i + 3u < vr.nsel4 && (i & 3u) == 0u && pt4) {
                    const uint pos0 = uint(vr.selrow[i >> 2]) * QW4_QSA_RATIO;
                    const ulong a0 = qw4_kv_addr(vr.pt, pos0, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                    kq[0] = *reinterpret_cast<device const uint4*>(k_pool + a0);
                    vq[0] = *reinterpret_cast<device const uint4*>(v_pool + a0);
                    kq[1] = *reinterpret_cast<device const uint4*>(k_pool + a0 + kv_step);
                    vq[1] = *reinterpret_cast<device const uint4*>(v_pool + a0 + kv_step);
                    kq[2] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 2u * kv_step);
                    vq[2] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 2u * kv_step);
                    kq[3] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 3u * kv_step);
                    vq[3] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 3u * kv_step);
                } else if (p.sparse == 0u && p.batched == 0u && nb == 4u && (i % p.page_tokens) + 3u < p.page_tokens) {
                    const ulong a0 = qw4_kv_addr(vr.pt, i, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                    kq[0] = *reinterpret_cast<device const uint4*>(k_pool + a0);
                    vq[0] = *reinterpret_cast<device const uint4*>(v_pool + a0);
                    kq[1] = *reinterpret_cast<device const uint4*>(k_pool + a0 + kv_step);
                    vq[1] = *reinterpret_cast<device const uint4*>(v_pool + a0 + kv_step);
                    kq[2] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 2u * kv_step);
                    vq[2] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 2u * kv_step);
                    kq[3] = *reinterpret_cast<device const uint4*>(k_pool + a0 + 3u * kv_step);
                    vq[3] = *reinterpret_cast<device const uint4*>(v_pool + a0 + 3u * kv_step);
                } else {
                    ulong a_grp = 0ul;
                    bool has_grp = false;
                    for (uint b = 0u; b < nb; ++b) {
                        const uint idx = i + b;
                        ulong a;
                        if (idx < vr.nsel4 && pt4) {
                            if (has_grp && (idx & 3u) != 0u) {
                                a_grp += kv_step;
                                a = a_grp;
                            } else {
                                const uint pos = qw4_vis_pos(vr, idx);
                                a = qw4_kv_addr(vr.pt, pos, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                                a_grp = a;
                                has_grp = true;
                            }
                        } else {
                            has_grp = false;
                            const uint pos = qw4_vis_pos(vr, idx);
                            a = qw4_kv_addr(vr.pt, pos, p.page_tokens, p.hk, kvh, p.head_dim) + lane * 8u;
                        }
                        kq[b] = *reinterpret_cast<device const uint4*>(k_pool + a);
                        vq[b] = *reinterpret_cast<device const uint4*>(v_pool + a);
                    }
                }
            }
            float sc[4];
            for (uint b = 0u; b < 4u; ++b) {
                float kf[8];
                qw4_unpack8(kq[b], kf);
                float acc = 0.0f;
                for (uint e = 0u; e < 8u; ++e) {
                    acc = fma(qf[e], kf[e], acc);
                }
                sc[b] = (b < nb) ? qw4_simd_sum(acc) * sl2 : -INFINITY;
            }
            const float mn = max(max(m, max(sc[0], sc[1])), max(sc[2], sc[3]));
            const float corr = (m == -INFINITY) ? 0.0f : precise::exp2(m - mn);
            float pe[4];
            for (uint b = 0u; b < 4u; ++b) {
                pe[b] = (b < nb) ? precise::exp2(sc[b] - mn) : 0.0f;
            }
            l = (((l * corr + pe[0]) + pe[1]) + pe[2]) + pe[3];
            for (uint e = 0u; e < 8u; ++e) {
                o[e] *= corr;
            }
            for (uint b = 0u; b < 4u; ++b) {
                float vf[8];
                qw4_unpack8(vq[b], vf);
                for (uint e = 0u; e < 8u; ++e) {
                    o[e] = fma(pe[b], vf[e], o[e]);
                }
            }
            m = mn;
        }
        const ulong slot = (ulong(r) * p.heads + h) * p.max_splits + s;
        if (la) {
            device float4* po = reinterpret_cast<device float4*>(part_o + slot * p.head_dim + lane * 8u);
            po[0] = float4(o[0], o[1], o[2], o[3]);
            po[1] = float4(o[4], o[5], o[6], o[7]);
        }
        if (lane == 0u) {
            part_ml[slot * 2u] = m;
            part_ml[slot * 2u + 1u] = l;
        }
    }
}

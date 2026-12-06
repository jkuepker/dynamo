// shaders/qwen4/qw4_fp8b128_moe.metal — Qwen4 routed-expert FP8_Block128 GEMV + MoE router / union /
// SwiGLU / combine (decode & verify, R = 1..8), IEEE-strict.
//
// Contract §7:
//   W[n, k] = e4m3(Wq[n, k]) * S[n / 128, k / 128]     (S = `weight_scale_inv`, MULTIPLICATIVE, F32)
//   y[n]    = sum_{kblk ascending} S[n/128, kblk] * ( sum_{k in kblk} float(e4m3) * float(x[k]) )
//   -> the K loop splits at every 128 columns; each block partial is an FP32 fma chain + fixed xor tree,
//      then `acc = fma(block_sum, S, acc)`. Exact E4M3 decode (qw4_e4m3_to_f32), never folded into BF16.
//
// Router (§7.4): l = rA(W_gate . x) (BF16 logits from qw4_bf16_gemv), p = softmax_fp32(l) (max-subtracted,
//   precise::exp), top-k by (value desc, expert id asc), w_k = rA(v_k / sum_m v_m) (renorm in FP32 over the
//   k selected values in selection order). NaN logits lose to every finite value.
// Experts: g = rA(Wg . x), u = rA(Wu . x), h = rA(rA(silu(g)) * u), y_e = rA(rA(Wd . h) * w_k).
// Shared: s = BF16 SwiGLU (qw4_bf16_gemv + qw4_swiglu), sigma_s = rA(sigmoid(rA(w_sgate . x))).
// Combine: out = rA( sum_{experts ascending id} float(y_e) + rA(sigma_s * s) )   (FP32, one rounding)
//          hf_bitwise: acc = 0; for e ascending: acc = rA(acc + y_e); out = rA(acc + rA(sigma_s * s)).
//
// Rows-exact: the union kernels evaluate every (row, expert) pair with the same lane assignment and FMA
// chain whatever other rows share the expert, and the combine order is ascending expert id (independent of
// slot order and R).

#include "qw4_common.h"

// One simdgroup: FP8 block-128 dot products of weight row `wrow` (K bytes) against up to 8 BF16 rows.
// Row r participates iff bit r of `mask` is set (mask is simdgroup-uniform). x rows are at `x + xoff[r]`.
static inline void qw4_fp8b128_dot_rows(device const uchar* wrow,
                                        device const float* srow,
                                        device const ushort* x,
                                        thread const ulong* xoff,
                                        uint K,
                                        uint mask,
                                        uint lane,
                                        thread float* acc) {
    const uint nkb = K >> 7;
    for (uint kb = 0u; kb < nkb; ++kb) {
        const uint wq = *reinterpret_cast<device const uint*>(wrow + ulong(kb) * 128u + lane * 4u);
        const float w0 = qw4_e4m3_to_f32(wq & 0xFFu);
        const float w1 = qw4_e4m3_to_f32((wq >> 8) & 0xFFu);
        const float w2 = qw4_e4m3_to_f32((wq >> 16) & 0xFFu);
        const float w3 = qw4_e4m3_to_f32(wq >> 24);
        const float sc = srow[kb];
        for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
            if ((mask >> r) & 1u) {
                const uint2 xq = *reinterpret_cast<device const uint2*>(x + xoff[r] + ulong(kb) * 128u + lane * 4u);
                float xf[4];
                qw4_unpack4(xq, xf);
                float part = 0.0f;
                part = fma(w0, xf[0], part);
                part = fma(w1, xf[1], part);
                part = fma(w2, xf[2], part);
                part = fma(w3, xf[3], part);
                const float bs = qw4_simd_sum(part);
                acc[r] = fma(bs, sc, acc[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_fp8b128_gemv: generic FP8_Block128 GEMV y[r, n] (BF16 or F32 out)
// Buffers: 0 x BF16 [R, x_stride] | 1 Wq U8 [N, K] | 2 S F32 [N/128, K/128] | 3 y | 4 params
// Grid: ceil(N / 8) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_fp8b128_gemv(
    device const ushort*    x    [[buffer(0)]],
    device const uchar*     wq   [[buffer(1)]],
    device const float*     s    [[buffer(2)]],
    device void*            y    [[buffer(3)]],
    constant Qw4GemvParams& p    [[buffer(4)]],
    uint                    tg   [[threadgroup_position_in_grid]],
    uint                    sg   [[simdgroup_index_in_threadgroup]],
    uint                    lane [[thread_index_in_simdgroup]])
{
    const uint n = tg * 8u + sg;
    if (n >= p.n) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_ROWS);
    ulong xoff[QW4_MAX_ROWS];
    float acc[QW4_MAX_ROWS];
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = ulong(r) * p.x_stride;
        acc[r] = 0.0f;
    }
    const uint mask = (1u << R) - 1u;
    qw4_fp8b128_dot_rows(wq + ulong(n) * p.k, s + ulong(n >> 7) * (p.k >> 7), x, xoff, p.k, mask, lane, acc);
    if (lane == 0u) {
        for (uint r = 0u; r < R; ++r) {
            if (p.out_f32 != 0u) {
                reinterpret_cast<device float*>(y)[ulong(r) * p.y_stride + n] = acc[r];
            } else {
                reinterpret_cast<device ushort*>(y)[ulong(r) * p.y_stride + n] = qw4_f2bf(acc[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_route: one threadgroup (256 threads) per row.
// Buffers: 0 logits BF16 [R, logit_stride] | 1 ids I32 [R, k] | 2 w BF16 [R, k] | 3 probs F32 [R, E] | 4 params
// ---------------------------------------------------------------------------------------------------------
static inline bool qw4_route_better(float va, uint ia, float vb, uint ib) {
    return (va > vb) || (va == vb && ia < ib);
}

kernel void qw4_moe_route(
    device const ushort*     logits [[buffer(0)]],
    device int*              ids    [[buffer(1)]],
    device ushort*           wout   [[buffer(2)]],
    device float*            probs  [[buffer(3)]],
    constant Qw4RouteParams& p      [[buffer(4)]],
    uint                     row    [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sg     [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    threadgroup float tg_p[1024];
    threadgroup float tg_red[8];
    threadgroup float tg_bv[8];
    threadgroup uint  tg_bi[8];
    threadgroup float tg_selv[16];
    threadgroup uint  tg_seli[16];

    const uint E = min(p.n_experts, 1024u);
    const uint K = min(p.top_k, 16u);
    device const ushort* lrow = logits + ulong(row) * p.logit_stride;

    // Max (order-independent exactly).
    float m = -INFINITY;
    for (uint e = tid; e < E; e += 256u) {
        float l = qw4_bf2f(lrow[e]);
        if (isnan(l)) {
            l = -INFINITY;
        }
        tg_p[e] = l;
        m = max(m, l);
    }
    m = qw4_simd_max(m);
    if (lane == 0u) {
        tg_red[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = tg_red[0];
    for (uint i = 1u; i < 8u; ++i) {
        gm = max(gm, tg_red[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // exp + fixed-order sum.
    float part = 0.0f;
    for (uint e = tid; e < E; e += 256u) {
        const float ex = (gm == -INFINITY) ? 1.0f : precise::exp(tg_p[e] - gm);
        tg_p[e] = ex;
        part += ex;
    }
    part = qw4_simd_sum(part);
    if (lane == 0u) {
        tg_red[sg] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        sum += tg_red[i];
    }
    for (uint e = tid; e < E; e += 256u) {
        const float pe = precise::divide(tg_p[e], sum);
        tg_p[e] = pe;
        probs[ulong(row) * E + e] = pe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Top-k: k rounds of (value desc, id asc) argmax; selected entries are knocked out with -1.
    for (uint it = 0u; it < K; ++it) {
        float bv = -2.0f;
        uint  bi = 0xFFFFFFFFu;
        for (uint e = tid; e < E; e += 256u) {
            const float v = tg_p[e];
            if (qw4_route_better(v, e, bv, bi)) {
                bv = v;
                bi = e;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (qw4_route_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_bv[sg] = bv;
            tg_bi[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float wv = tg_bv[0];
            uint  wi = tg_bi[0];
            for (uint i = 1u; i < 8u; ++i) {
                if (qw4_route_better(tg_bv[i], tg_bi[i], wv, wi)) {
                    wv = tg_bv[i];
                    wi = tg_bi[i];
                }
            }
            tg_selv[it] = wv;
            tg_seli[it] = wi;
            tg_p[wi] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float s = 0.0f;
        for (uint i = 0u; i < K; ++i) {
            s += tg_selv[i];
        }
        for (uint i = 0u; i < K; ++i) {
            ids[ulong(row) * K + i] = int(tg_seli[i]);
            const float wv = (s > 0.0f) ? precise::divide(tg_selv[i], s) : 0.0f;
            wout[ulong(row) * K + i] = qw4_f2bf(wv);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_union: ascending unique experts over the R x k selections (single thread; <= 64 ids).
// Buffers: 0 ids I32 [R, k] | 1 union_ids I32 [R * k] | 2 union_count U32 [1] | 3 params
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_moe_union(
    device const int*           ids         [[buffer(0)]],
    device int*                 union_ids   [[buffer(1)]],
    device uint*                union_count [[buffer(2)]],
    constant Qw4MoeUnionParams& p           [[buffer(3)]],
    uint                        tid         [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    uint bits[32];
    for (uint i = 0u; i < 32u; ++i) {
        bits[i] = 0u;
    }
    const uint n = min(p.rows, QW4_MAX_ROWS) * min(p.top_k, 16u);
    for (uint i = 0u; i < n; ++i) {
        const int e = ids[i];
        if (e >= 0 && uint(e) < min(p.n_experts, 1024u)) {
            bits[uint(e) >> 5] |= 1u << (uint(e) & 31u);
        }
    }
    uint c = 0u;
    for (uint wi = 0u; wi < 32u; ++wi) {
        uint b = bits[wi];
        while (b != 0u) {
            const uint t = ctz(b);
            union_ids[c++] = int(wi * 32u + t);
            b &= b - 1u;
        }
    }
    for (uint i = c; i < n; ++i) {
        union_ids[i] = -1;
    }
    union_count[0] = c;
}

// Rows of the step that selected expert `e` (bit r) and their slot index.
static inline uint qw4_rows_for_expert(device const int* ids, uint R, uint K, int e, thread uint* slot) {
    uint mask = 0u;
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        slot[r] = 0u;
        if (r < R) {
            for (uint s = 0u; s < K; ++s) {
                if (ids[r * K + s] == e) {
                    mask |= 1u << r;
                    slot[r] = s;
                }
            }
        }
    }
    return mask;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_gate_up: h[r, s, n] = rA(rA(silu(rA(Wg_e . x_r))) * rA(Wu_e . x_r)) for every row r selecting e.
// Buffers: 0 x BF16 [R, x_stride] | 1 ids I32 [R, k] | 2 union_ids | 3 union_count
//          4 Wg U8 [E, I, D] | 5 Sg F32 [E, I/128, D/128] | 6 Wu U8 | 7 Su F32 | 8 h BF16 [R, k, I] | 9 params
// Grid: (ceil(I / 8), R * k) x 256 threads; groups beyond union_count exit.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_moe_gate_up(
    device const ushort*         x           [[buffer(0)]],
    device const int*            ids         [[buffer(1)]],
    device const int*            union_ids   [[buffer(2)]],
    device const uint*           union_count [[buffer(3)]],
    device const uchar*          wg          [[buffer(4)]],
    device const float*          sgs         [[buffer(5)]],
    device const uchar*          wu          [[buffer(6)]],
    device const float*          sus         [[buffer(7)]],
    device ushort*               h           [[buffer(8)]],
    constant Qw4MoeExpertParams& p           [[buffer(9)]],
    uint2                        tg          [[threadgroup_position_in_grid]],
    uint                         sg          [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= union_count[0]) {
        return;
    }
    const int e = union_ids[tg.y];
    const uint n = tg.x * 8u + sg;
    if (e < 0 || n >= p.d_ff) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_ROWS);
    const uint K = min(p.top_k, 16u);
    uint slot[QW4_MAX_ROWS];
    const uint mask = qw4_rows_for_expert(ids, R, K, e, slot);

    ulong xoff[QW4_MAX_ROWS];
    float ag[QW4_MAX_ROWS];
    float au[QW4_MAX_ROWS];
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = ulong(r) * p.x_stride;
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    const ulong wrow = (ulong(e) * p.d_ff + n) * ulong(p.d_model);
    const ulong srow = (ulong(e) * (p.d_ff >> 7) + (n >> 7)) * ulong(p.d_model >> 7);
    qw4_fp8b128_dot_rows(wg + wrow, sgs + srow, x, xoff, p.d_model, mask, lane, ag);
    qw4_fp8b128_dot_rows(wu + wrow, sus + srow, x, xoff, p.d_model, mask, lane, au);
    if (lane == 0u) {
        for (uint r = 0u; r < R; ++r) {
            if ((mask >> r) & 1u) {
                const float g  = qw4_rA(ag[r]);
                const float u  = qw4_rA(au[r]);
                const float hv = qw4_rA(qw4_silu(g)) * u;
                h[(ulong(r) * K + slot[r]) * p.d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_down: y[r, s, n] = rA(rA(Wd_e . h[r, s]) * w[r, s]) for every row r selecting e.
// Buffers: 0 h BF16 [R, k, I] | 1 ids | 2 w BF16 [R, k] | 3 union_ids | 4 union_count
//          5 Wd U8 [E, D, I] | 6 Sd F32 [E, D/128, I/128] | 7 y BF16 [R, k, D] | 8 params
// Grid: (ceil(D / 8), R * k) x 256 threads.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_moe_down(
    device const ushort*         h           [[buffer(0)]],
    device const int*            ids         [[buffer(1)]],
    device const ushort*         wts         [[buffer(2)]],
    device const int*            union_ids   [[buffer(3)]],
    device const uint*           union_count [[buffer(4)]],
    device const uchar*          wd          [[buffer(5)]],
    device const float*          sds         [[buffer(6)]],
    device ushort*               y           [[buffer(7)]],
    constant Qw4MoeExpertParams& p           [[buffer(8)]],
    uint2                        tg          [[threadgroup_position_in_grid]],
    uint                         sg          [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= union_count[0]) {
        return;
    }
    const int e = union_ids[tg.y];
    const uint n = tg.x * 8u + sg;
    if (e < 0 || n >= p.d_model) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_ROWS);
    const uint K = min(p.top_k, 16u);
    uint slot[QW4_MAX_ROWS];
    const uint mask = qw4_rows_for_expert(ids, R, K, e, slot);

    ulong xoff[QW4_MAX_ROWS];
    float acc[QW4_MAX_ROWS];
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        xoff[r] = (ulong(r) * K + slot[r]) * p.d_ff;
        acc[r] = 0.0f;
    }
    const ulong wrow = (ulong(e) * p.d_model + n) * ulong(p.d_ff);
    const ulong srow = (ulong(e) * (p.d_model >> 7) + (n >> 7)) * ulong(p.d_ff >> 7);
    qw4_fp8b128_dot_rows(wd + wrow, sds + srow, h, xoff, p.d_ff, mask, lane, acc);
    if (lane == 0u) {
        for (uint r = 0u; r < R; ++r) {
            if ((mask >> r) & 1u) {
                const float wk = qw4_bf2f(wts[ulong(r) * K + slot[r]]);
                y[(ulong(r) * K + slot[r]) * p.d_model + n] = qw4_f2bf(qw4_rA(acc[r]) * wk);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_swiglu: h = rA(rA(silu(g)) * u) (shared expert; g/u are BF16 GEMV outputs)
// Buffers: 0 g | 1 u | 2 h | 3 params. Grid: (ceil(n / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_swiglu(
    device const ushort*      g   [[buffer(0)]],
    device const ushort*      u   [[buffer(1)]],
    device ushort*            h   [[buffer(2)]],
    constant Qw4SwigluParams& p   [[buffer(3)]],
    uint2                     gid [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= p.n || r >= p.rows) {
        return;
    }
    const float gv = qw4_bf2f(g[ulong(r) * p.g_stride + i]);
    const float uv = qw4_bf2f(u[ulong(r) * p.u_stride + i]);
    h[ulong(r) * p.h_stride + i] = qw4_f2bf(qw4_rA(qw4_silu(gv)) * uv);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_combine
// Buffers: 0 y BF16 [R, k, D] | 1 ids I32 [R, k] | 2 s BF16 [R, shared_stride] | 3 gate logit BF16
//          [R, gate_stride] | 4 out BF16 [R, out_stride] | 5 X BF16 (hc_fuse) | 6 inj BF16 (hc_fuse) | 7 params
// Grid: (ceil(D / 256), R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_moe_combine(
    device const ushort*          y     [[buffer(0)]],
    device const int*             ids   [[buffer(1)]],
    device const ushort*          sh    [[buffer(2)]],
    device const ushort*          gate  [[buffer(3)]],
    device ushort*                out   [[buffer(4)]],
    device ushort*                hc_x  [[buffer(5)]],
    device const ushort*          hc_inj [[buffer(6)]],
    constant Qw4MoeCombineParams& p     [[buffer(7)]],
    uint2                         gid   [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= p.d_model || r >= p.rows) {
        return;
    }
    const uint K = min(p.top_k, 16u);

    // Slot order by ascending expert id (insertion sort, k <= 16).
    uint ord[16];
    int  key[16];
    for (uint s = 0u; s < K; ++s) {
        const int e = ids[ulong(r) * K + s];
        uint j = s;
        while (j > 0u && key[j - 1u] > e) {
            key[j] = key[j - 1u];
            ord[j] = ord[j - 1u];
            --j;
        }
        key[j] = e;
        ord[j] = s;
    }

    float shv = 0.0f;
    if (p.has_shared != 0u) {
        const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[ulong(r) * p.gate_stride])));
        shv = qw4_rA(sig * qw4_bf2f(sh[ulong(r) * p.shared_stride + d]));
    }

    float res;
    if (p.hf_bitwise != 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < K; ++i) {
            acc = qw4_rA(acc + qw4_bf2f(y[(ulong(r) * K + ord[i]) * p.d_model + d]));
        }
        res = acc + shv;
    } else {
        float acc = 0.0f;
        for (uint i = 0u; i < K; ++i) {
            acc += qw4_bf2f(y[(ulong(r) * K + ord[i]) * p.d_model + d]);
        }
        res = acc + shv;
    }
    const ushort ob = qw4_f2bf(res);
    out[ulong(r) * p.out_stride + d] = ob;
    if (p.hc_fuse != 0u) {
        const float ov = qw4_bf2f(ob);
        for (uint st = 0u; st < p.hc_count; ++st) {
            const ulong xi = ulong(r) * p.hc_row_stride + ulong(st) * p.d_model + d;
            hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov, qw4_bf2f(hc_inj[ulong(r) * p.inj_stride + st]));
        }
    }
}

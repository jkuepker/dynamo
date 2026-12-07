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

// =========================================================================================================
// M3 roofline FP8_Block128 MoE (decode / verify R = 1..8, batched union B = 1..16), IEEE-strict.
//
// Bit-identical to qw4_moe_gate_up + qw4_moe_down + qw4_moe_combine by construction:
//   * 16-byte lanes: lane L of the simdgroup loads 16 consecutive E4M3 bytes; lanes 8G..8G+7 cover one
//     128-wide K block (4 blocks per simdgroup step). M2 lane m (4 bytes of a block) maps to
//     (lane 8G + m / 4, sub-chunk i = m % 4) of the new layout. The per-M2-lane fma chain (4 elements, from
//     0.0f) is reproduced as partial p_i, and M2's xor tree (16, 8, 4, 2, 1) becomes lane-xor (4, 2, 1)
//     inside the 8-lane group followed by the in-register pairs (p0 + p2) + (p1 + p3): the same additions on
//     the same operands (IEEE + is commutative), hence the same block sum bits;
//   * the FP32 scale chain acc = fma(block_sum, S[n/128, kb], acc) runs over kb ascending, as in M2;
//   * gate + up + SwiGLU share one activation read and store h once (same rA points as M2);
//   * down + w_k + combine are fused: each simdgroup walks the step's ascending union of experts, so every
//     row accumulates its experts' rA(rA(Wd . h) * w_k) in ascending expert id exactly like qw4_moe_combine
//     (FP32 sum or hf_bitwise per-add rounding), then adds rA(sigma_s * s) and applies HcWrite;
//   * an expert selected by several rows (verify rows or batched slots) loads its weights once and dots them
//     against every selecting row; per-(row, expert) arithmetic never depends on the other rows, so row r of a
//     B-slot batch is bit-identical to a 1-row call (rows-exact / batch-exact).
// =========================================================================================================

// Per-lane cached routing ids (R * K <= 256 entries, 8 per lane).
static inline void qw4_moe_load_ids(device const int* ids, uint rk, uint lane, thread int* myid) {
    for (uint t = 0u; t < 8u; ++t) {
        const uint i = lane + 32u * t;
        myid[t] = (i < rk) ? ids[i] : -1;
    }
}

// Rows selecting expert e (bit r of `mask`) and their slot (4 bits per row: rows 0-7 in slo, 8-15 in shi).
// Uniform across the simdgroup.
static inline uint qw4_moe_expert_rows(thread const int* myid, uint rk, uint K, int e, uint lane,
                                       thread uint& slo, thread uint& shi) {
    uint m = 0u;
    uint lo = 0u;
    uint hi = 0u;
    for (uint t = 0u; t < 8u; ++t) {
        const uint i = lane + 32u * t;
        if (i < rk && myid[t] == e) {
            const uint r = i / K;
            const uint s = i - r * K;
            m |= 1u << r;
            if (r < 8u) {
                lo |= s << (4u * r);
            } else {
                hi |= s << (4u * (r - 8u));
            }
        }
    }
    slo = simd_or(lo);
    shi = simd_or(hi);
    return simd_or(m);
}

static inline uint qw4_moe_slot(uint slo, uint shi, uint r) {
    return (r < 8u) ? ((slo >> (4u * r)) & 15u) : ((shi >> (4u * (r - 8u))) & 15u);
}

static inline void qw4_e4m3x16(uint4 q, thread float* f) {
    qw4_e4m3x4(q.x, f);
    qw4_e4m3x4(q.y, f + 4);
    qw4_e4m3x4(q.z, f + 8);
    qw4_e4m3x4(q.w, f + 12);
}

static inline void qw4_bf16x16(device const ushort* src, thread float* f) {
    device const uint4* s4 = reinterpret_cast<device const uint4*>(src);
    qw4_unpack8(s4[0], f);
    qw4_unpack8(s4[1], f + 8);
}

// M2-identical block-128 sum for the calling lane's 8-lane group (see header comment).
static inline float qw4_blk128_sum16(thread const float* wf, thread const float* xf) {
    float p0 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float p3 = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        p0 = fma(wf[j], xf[j], p0);
        p1 = fma(wf[4u + j], xf[4u + j], p1);
        p2 = fma(wf[8u + j], xf[8u + j], p2);
        p3 = fma(wf[12u + j], xf[12u + j], p3);
    }
    p0 += simd_shuffle_xor(p0, 4u);
    p1 += simd_shuffle_xor(p1, 4u);
    p2 += simd_shuffle_xor(p2, 4u);
    p3 += simd_shuffle_xor(p3, 4u);
    p0 += simd_shuffle_xor(p0, 2u);
    p1 += simd_shuffle_xor(p1, 2u);
    p2 += simd_shuffle_xor(p2, 2u);
    p3 += simd_shuffle_xor(p3, 2u);
    p0 += simd_shuffle_xor(p0, 1u);
    p1 += simd_shuffle_xor(p1, 1u);
    p2 += simd_shuffle_xor(p2, 1u);
    p3 += simd_shuffle_xor(p3, 1u);
    return (p0 + p2) + (p1 + p3);
}

// Ascending-block FP32 scale chain over the 4 blocks of one simdgroup step.
static inline float qw4_blk_chain(float bs, device const float* srow, uint it, uint nkb, float acc) {
    for (uint g = 0u; g < 4u; ++g) {
        const uint b = it * 4u + g;
        const float v = simd_shuffle(bs, ushort(g * 8u));
        if (b < nkb) {
            acc = fma(v, srow[b], acc);
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_union_rf: ascending unique experts over the rows x k selections (rows <= 16, single thread).
// Buffers: 0 ids I32 [R, k] | 1 union_ids I32 [R * k] | 2 union_count U32 [1] | 3 params
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_moe_union_rf(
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
    const uint n = min(p.rows, QW4_MAX_BATCH) * min(p.top_k, 16u);
    const uint E = min(p.n_experts, 1024u);
    for (uint i = 0u; i < n; ++i) {
        const int e = ids[i];
        if (e >= 0 && uint(e) < E) {
            bits[uint(e) >> 5] |= 1u << (uint(e) & 31u);
        }
    }
    uint c = 0u;
    for (uint wi = 0u; wi < 32u; ++wi) {
        uint b = bits[wi];
        while (b != 0u) {
            union_ids[c++] = int(wi * 32u + ctz(b));
            b &= b - 1u;
        }
    }
    for (uint i = c; i < n; ++i) {
        union_ids[i] = -1;
    }
    union_count[0] = c;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_gate_up_rf: h[r, s, n] = rA(rA(silu(rA(Wg_e . x_r))) * rA(Wu_e . x_r)) for every row r selecting e.
// Buffers / grid: as qw4_moe_gate_up, with ceil(I / (8 * NR)) x (R * k) threadgroups of 256 threads.
// Requires x_stride % 8 == 0 (16-byte activation lanes).
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR>
kernel void qw4_moe_gate_up_rf(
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
    const uint n0 = (tg.x * 8u + sg) * NR;
    if (e < 0 || n0 >= p.d_ff) {
        return;
    }
    const uint R = min(p.rows, RMAX);
    const uint K = min(p.top_k, 16u);
    const uint rk = R * K;
    int myid[8];
    qw4_moe_load_ids(ids, rk, lane, myid);
    uint slo = 0u;
    uint shi = 0u;
    const uint mask = qw4_moe_expert_rows(myid, rk, K, e, lane, slo, shi);

    const uint D = p.d_model;
    const uint nkb = D >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    ulong wrow[NR];
    ulong srow[NR];
    for (uint j = 0u; j < NR; ++j) {
        const uint n = min(n0 + j, p.d_ff - 1u);
        wrow[j] = (ulong(e) * p.d_ff + n) * ulong(D);
        srow[j] = (ulong(e) * (p.d_ff >> 7) + (n >> 7)) * ulong(nkb);
    }
    float ag[NR][RMAX];
    float au[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            ag[j][r] = 0.0f;
            au[j][r] = 0.0f;
        }
    }

    for (uint it = 0u; it * 4u < nkb; ++it) {
        const uint kb = it * 4u + grp;
        const bool act = kb < nkb;
        const ulong off = ulong(kb) * 128u + li * 16u;
        float wgf[NR][16];
        float wuf[NR][16];
        for (uint j = 0u; j < NR; ++j) {
            const uint4 qg = act ? *reinterpret_cast<device const uint4*>(wg + wrow[j] + off) : uint4(0u);
            const uint4 qu = act ? *reinterpret_cast<device const uint4*>(wu + wrow[j] + off) : uint4(0u);
            qw4_e4m3x16(qg, wgf[j]);
            qw4_e4m3x16(qu, wuf[j]);
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (((mask >> r) & 1u) != 0u) {
                float xf[16];
                if (act) {
                    qw4_bf16x16(x + ulong(r) * p.x_stride + off, xf);
                } else {
                    for (uint i = 0u; i < 16u; ++i) {
                        xf[i] = 0.0f;
                    }
                }
                for (uint j = 0u; j < NR; ++j) {
                    const float bg = qw4_blk128_sum16(wgf[j], xf);
                    const float bu = qw4_blk128_sum16(wuf[j], xf);
                    ag[j][r] = qw4_blk_chain(bg, sgs + srow[j], it, nkb, ag[j][r]);
                    au[j][r] = qw4_blk_chain(bu, sus + srow[j], it, nkb, au[j][r]);
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        const uint n = n0 + j;
        if (n >= p.d_ff) {
            break;
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (((mask >> r) & 1u) != 0u && lane == ((j * RMAX + r) & 31u)) {
                const float g  = qw4_rA(ag[j][r]);
                const float u  = qw4_rA(au[j][r]);
                const float hv = qw4_rA(qw4_silu(g)) * u;
                h[(ulong(r) * K + qw4_moe_slot(slo, shi, r)) * p.d_ff + n] = qw4_f2bf(hv);
            }
        }
    }
}

#define QW4_GATE_UP_RF_SIG                                                                                  \
    device const ushort*, device const int*, device const int*, device const uint*, device const uchar*,   \
    device const float*, device const uchar*, device const float*, device ushort*,                        \
    constant Qw4MoeExpertParams&, uint2, uint, uint
template [[host_name("qw4_moe_gate_up_rf_r1")]]  kernel void qw4_moe_gate_up_rf<1u, 2u>(QW4_GATE_UP_RF_SIG);
template [[host_name("qw4_moe_gate_up_rf_r4")]]  kernel void qw4_moe_gate_up_rf<4u, 1u>(QW4_GATE_UP_RF_SIG);
template [[host_name("qw4_moe_gate_up_rf_r8")]]  kernel void qw4_moe_gate_up_rf<8u, 1u>(QW4_GATE_UP_RF_SIG);
template [[host_name("qw4_moe_gate_up_rf_r16")]] kernel void qw4_moe_gate_up_rf<16u, 1u>(QW4_GATE_UP_RF_SIG);
#undef QW4_GATE_UP_RF_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_down_combine_rf: out[r, n] = rA( sum_{e in sel(r), ascending} rA(rA(Wd_e . h[r, s_e]) * w[r, s_e])
//                                         + rA(sigma_s * s[r, n]) )   (+ fused HcWrite)
// Buffers: 0 h BF16 [R, k, I] | 1 ids I32 [R, k] | 2 w BF16 [R, k] | 3 union_ids | 4 union_count
//          5 Wd U8 [E, D, I] | 6 Sd F32 [E, D/128, I/128] | 7 s BF16 [R, shared_stride] | 8 gate logit BF16
//          9 out BF16 [R, out_stride] | 10 X BF16 (hc_fuse) | 11 inj BF16 (hc_fuse) | 12 params
// Grid: ceil(D / (8 * NR)) threadgroups x 256 threads (one simdgroup = NR output features, all rows).
// ---------------------------------------------------------------------------------------------------------
template <uint RMAX, uint NR>
kernel void qw4_moe_down_combine_rf(
    device const ushort*              h           [[buffer(0)]],
    device const int*                 ids         [[buffer(1)]],
    device const ushort*              wts         [[buffer(2)]],
    device const int*                 union_ids   [[buffer(3)]],
    device const uint*                union_count [[buffer(4)]],
    device const uchar*               wd          [[buffer(5)]],
    device const float*               sds         [[buffer(6)]],
    device const ushort*              sh          [[buffer(7)]],
    device const ushort*              gate        [[buffer(8)]],
    device ushort*                    out         [[buffer(9)]],
    device ushort*                    hc_x        [[buffer(10)]],
    device const ushort*              hc_inj      [[buffer(11)]],
    constant Qw4MoeDownCombineParams& p           [[buffer(12)]],
    uint                              tg          [[threadgroup_position_in_grid]],
    uint                              sg          [[simdgroup_index_in_threadgroup]],
    uint                              lane        [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg * 8u + sg) * NR;
    if (n0 >= p.d_model) {
        return;
    }
    const uint R = min(p.rows, RMAX);
    const uint K = min(p.top_k, 16u);
    const uint rk = R * K;
    int myid[8];
    qw4_moe_load_ids(ids, rk, lane, myid);

    const uint D = p.d_model;
    const uint F = p.d_ff;
    const uint nkb = F >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    uint nn[NR];
    for (uint j = 0u; j < NR; ++j) {
        nn[j] = min(n0 + j, D - 1u);
    }
    float comb[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            comb[j][r] = 0.0f;
        }
    }

    const uint U = min(union_count[0], rk);
    for (uint u = 0u; u < U; ++u) {
        const int e = union_ids[u];
        if (e < 0 || uint(e) >= p.n_experts) {
            continue; // uniform
        }
        uint slo = 0u;
        uint shi = 0u;
        const uint mask = qw4_moe_expert_rows(myid, rk, K, e, lane, slo, shi);
        ulong wrow[NR];
        ulong srow[NR];
        for (uint j = 0u; j < NR; ++j) {
            wrow[j] = (ulong(e) * D + nn[j]) * ulong(F);
            srow[j] = (ulong(e) * (D >> 7) + (nn[j] >> 7)) * ulong(nkb);
        }
        float acc[NR][RMAX];
        for (uint j = 0u; j < NR; ++j) {
            for (uint r = 0u; r < RMAX; ++r) {
                acc[j][r] = 0.0f;
            }
        }
        for (uint it = 0u; it * 4u < nkb; ++it) {
            const uint kb = it * 4u + grp;
            const bool act = kb < nkb;
            const ulong off = ulong(kb) * 128u + li * 16u;
            float wf[NR][16];
            for (uint j = 0u; j < NR; ++j) {
                const uint4 q = act ? *reinterpret_cast<device const uint4*>(wd + wrow[j] + off) : uint4(0u);
                qw4_e4m3x16(q, wf[j]);
            }
            for (uint r = 0u; r < RMAX; ++r) {
                if (((mask >> r) & 1u) != 0u) {
                    float xf[16];
                    if (act) {
                        qw4_bf16x16(h + (ulong(r) * K + qw4_moe_slot(slo, shi, r)) * F + off, xf);
                    } else {
                        for (uint i = 0u; i < 16u; ++i) {
                            xf[i] = 0.0f;
                        }
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        acc[j][r] = qw4_blk_chain(qw4_blk128_sum16(wf[j], xf), sds + srow[j], it, nkb, acc[j][r]);
                    }
                }
            }
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (((mask >> r) & 1u) != 0u) {
                const float wk = qw4_bf2f(wts[ulong(r) * K + qw4_moe_slot(slo, shi, r)]);
                for (uint j = 0u; j < NR; ++j) {
                    const float yv = qw4_bf2f(qw4_f2bf(qw4_rA(acc[j][r]) * wk));
                    comb[j][r] = (p.hf_bitwise != 0u) ? qw4_rA(comb[j][r] + yv) : (comb[j][r] + yv);
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        const uint n = n0 + j;
        if (n >= D) {
            break;
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R && lane == ((j * RMAX + r) & 31u)) {
                float shv = 0.0f;
                if (p.has_shared != 0u) {
                    const float sig = qw4_rA(qw4_sigmoid(qw4_bf2f(gate[ulong(r) * p.gate_stride])));
                    shv = qw4_rA(sig * qw4_bf2f(sh[ulong(r) * p.shared_stride + n]));
                }
                const ushort ob = qw4_f2bf(comb[j][r] + shv);
                out[ulong(r) * p.out_stride + n] = ob;
                if (p.hc_fuse != 0u) {
                    const float ov = qw4_bf2f(ob);
                    for (uint st = 0u; st < p.hc_count; ++st) {
                        const ulong xi = ulong(r) * p.hc_row_stride + ulong(st) * D + n;
                        hc_x[xi] = qw4_hc_write_elem(hc_x[xi], ov, qw4_bf2f(hc_inj[ulong(r) * p.inj_stride + st]));
                    }
                }
            }
        }
    }
}

#define QW4_DOWN_RF_SIG                                                                                     \
    device const ushort*, device const int*, device const ushort*, device const int*, device const uint*,  \
    device const uchar*, device const float*, device const ushort*, device const ushort*, device ushort*,  \
    device ushort*, device const ushort*, constant Qw4MoeDownCombineParams&, uint, uint, uint
template [[host_name("qw4_moe_down_combine_rf_r1")]]  kernel void qw4_moe_down_combine_rf<1u, 2u>(QW4_DOWN_RF_SIG);
template [[host_name("qw4_moe_down_combine_rf_r4")]]  kernel void qw4_moe_down_combine_rf<4u, 1u>(QW4_DOWN_RF_SIG);
template [[host_name("qw4_moe_down_combine_rf_r8")]]  kernel void qw4_moe_down_combine_rf<8u, 1u>(QW4_DOWN_RF_SIG);
template [[host_name("qw4_moe_down_combine_rf_r16")]] kernel void qw4_moe_down_combine_rf<16u, 1u>(QW4_DOWN_RF_SIG);
// M4 R = 1 candidate: NR = 1 (D / 8 = 256 threadgroups at D = 2048) vs NR = 2 rf_r1 (128) -- paired ABBA.
template [[host_name("qw4_moe_down_combine_rf_r1n1")]] kernel void qw4_moe_down_combine_rf<1u, 1u>(QW4_DOWN_RF_SIG);
#undef QW4_DOWN_RF_SIG

// =========================================================================================================
// M4 zero-spill 2D-parallel FP8 MoE (R / B = 2..16, DYNAMO_NO_QW4_M4_MOE_2D=1 restores the M3 kernels).
//
// The M3 RMAX = 8 / 16 instantiations hold [NR][RMAX] accumulator arrays across the whole K loop (32 live
// accumulators for gate + up at RMAX = 16) and spill. The M4 kernels walk the expert's selecting rows
// (simdgroup-uniform `mask`) in ascending tiles of <= 4 (ctz; m &= m - 1) and keep ONLY [4] row accumulators;
// an expert hit by more than 4 rows re-streams its weight rows per tile (L1 / L2 hits). Per (row, output) the
// arithmetic is exactly the M3 one -- qw4_blk128_sum16 block sums and the ascending qw4_blk_chain scale chain
// -- so h / y are bit-identical to qw4_moe_gate_up / qw4_moe_down for every multiplicity 1..16.
// =========================================================================================================

// Takes up to 4 set bits of `m` (ascending row order) into rows[0..n), clearing them. Uniform when m is.
static inline uint qw4_take4(thread uint& m, thread uint* rows) {
    uint n = 0u;
    for (uint t = 0u; t < 4u; ++t) {
        rows[t] = 0u;
        if (m != 0u) {
            rows[t] = ctz(m);
            m &= m - 1u;
            ++n;
        }
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_gate_up_rf_t4: h[r, s, n] = rA(rA(silu(rA(Wg_e . x_r))) * rA(Wu_e . x_r)), rows in tiles of 4.
// Buffers / grid: as qw4_moe_gate_up_rf (ceil(I / (8 * NR)) x (R * k) threadgroups x 256), rows <= 16.
// ---------------------------------------------------------------------------------------------------------
template <uint NR>
kernel void qw4_moe_gate_up_rf_t4(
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
    const uint n0 = (tg.x * 8u + sg) * NR;
    if (e < 0 || n0 >= p.d_ff) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_BATCH);
    const uint K = min(p.top_k, 16u);
    const uint rk = R * K;
    int myid[8];
    qw4_moe_load_ids(ids, rk, lane, myid);
    uint slo = 0u;
    uint shi = 0u;
    uint m = qw4_moe_expert_rows(myid, rk, K, e, lane, slo, shi);

    const uint D = p.d_model;
    const uint nkb = D >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    ulong wrow[NR];
    ulong srow[NR];
    for (uint j = 0u; j < NR; ++j) {
        const uint n = min(n0 + j, p.d_ff - 1u);
        wrow[j] = (ulong(e) * p.d_ff + n) * ulong(D);
        srow[j] = (ulong(e) * (p.d_ff >> 7) + (n >> 7)) * ulong(nkb);
    }

    while (m != 0u) { // uniform
        uint tr[4];
        const uint cnt = qw4_take4(m, tr);
        float ag[NR][4];
        float au[NR][4];
        for (uint j = 0u; j < NR; ++j) {
            for (uint t = 0u; t < 4u; ++t) {
                ag[j][t] = 0.0f;
                au[j][t] = 0.0f;
            }
        }
        for (uint it = 0u; it * 4u < nkb; ++it) {
            const uint kb = it * 4u + grp;
            const bool act = kb < nkb;
            const ulong off = ulong(kb) * 128u + li * 16u;
            float wgf[NR][16];
            float wuf[NR][16];
            for (uint j = 0u; j < NR; ++j) {
                const uint4 qg = act ? *reinterpret_cast<device const uint4*>(wg + wrow[j] + off) : uint4(0u);
                const uint4 qu = act ? *reinterpret_cast<device const uint4*>(wu + wrow[j] + off) : uint4(0u);
                qw4_e4m3x16(qg, wgf[j]);
                qw4_e4m3x16(qu, wuf[j]);
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt) {
                    float xf[16];
                    if (act) {
                        qw4_bf16x16(x + ulong(tr[t]) * p.x_stride + off, xf);
                    } else {
                        for (uint i = 0u; i < 16u; ++i) {
                            xf[i] = 0.0f;
                        }
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        const float bg = qw4_blk128_sum16(wgf[j], xf);
                        const float bu = qw4_blk128_sum16(wuf[j], xf);
                        ag[j][t] = qw4_blk_chain(bg, sgs + srow[j], it, nkb, ag[j][t]);
                        au[j][t] = qw4_blk_chain(bu, sus + srow[j], it, nkb, au[j][t]);
                    }
                }
            }
        }
        for (uint j = 0u; j < NR; ++j) {
            const uint n = n0 + j;
            if (n >= p.d_ff) {
                break;
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt && lane == ((j * 4u + t) & 31u)) {
                    const uint r = tr[t];
                    const float g  = qw4_rA(ag[j][t]);
                    const float u  = qw4_rA(au[j][t]);
                    const float hv = qw4_rA(qw4_silu(g)) * u;
                    h[(ulong(r) * K + qw4_moe_slot(slo, shi, r)) * p.d_ff + n] = qw4_f2bf(hv);
                }
            }
        }
    }
}

template [[host_name("qw4_moe_gate_up_rf_t4")]] kernel void qw4_moe_gate_up_rf_t4<1u>(
    device const ushort*, device const int*, device const int*, device const uint*, device const uchar*,
    device const float*, device const uchar*, device const float*, device ushort*,
    constant Qw4MoeExpertParams&, uint2, uint, uint);

// ---------------------------------------------------------------------------------------------------------
// qw4_moe_down_rf: y[r, s, n] = rA(rA(Wd_e . h[r, s]) * w[r, s]) for every row r selecting e (2D-parallel over
// (output block, union expert); rows in tiles of 4). Bit-identical to qw4_moe_down; feeds qw4_moe_combine.
// Buffers: as qw4_moe_down (0 h | 1 ids | 2 w | 3 union_ids | 4 union_count | 5 Wd | 6 Sd | 7 y | 8 params).
// Grid: (ceil(D / (8 * NR)), R * k) threadgroups x 256 threads; groups beyond union_count exit at once.
// Requires h / Wd 16-byte aligned, rows <= 16.
// ---------------------------------------------------------------------------------------------------------
template <uint NR>
kernel void qw4_moe_down_rf(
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
    const uint n0 = (tg.x * 8u + sg) * NR;
    if (e < 0 || uint(e) >= p.n_experts || n0 >= p.d_model) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_BATCH);
    const uint K = min(p.top_k, 16u);
    const uint rk = R * K;
    int myid[8];
    qw4_moe_load_ids(ids, rk, lane, myid);
    uint slo = 0u;
    uint shi = 0u;
    uint m = qw4_moe_expert_rows(myid, rk, K, e, lane, slo, shi);

    const uint D = p.d_model;
    const uint F = p.d_ff;
    const uint nkb = F >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    ulong wrow[NR];
    ulong srow[NR];
    for (uint j = 0u; j < NR; ++j) {
        const uint n = min(n0 + j, D - 1u);
        wrow[j] = (ulong(e) * D + n) * ulong(F);
        srow[j] = (ulong(e) * (D >> 7) + (n >> 7)) * ulong(nkb);
    }

    while (m != 0u) { // uniform
        uint tr[4];
        const uint cnt = qw4_take4(m, tr);
        ulong hoff[4];
        for (uint t = 0u; t < 4u; ++t) {
            hoff[t] = (ulong(tr[t]) * K + qw4_moe_slot(slo, shi, tr[t])) * F;
        }
        float acc[NR][4];
        for (uint j = 0u; j < NR; ++j) {
            for (uint t = 0u; t < 4u; ++t) {
                acc[j][t] = 0.0f;
            }
        }
        for (uint it = 0u; it * 4u < nkb; ++it) {
            const uint kb = it * 4u + grp;
            const bool act = kb < nkb;
            const ulong off = ulong(kb) * 128u + li * 16u;
            float wf[NR][16];
            for (uint j = 0u; j < NR; ++j) {
                const uint4 q = act ? *reinterpret_cast<device const uint4*>(wd + wrow[j] + off) : uint4(0u);
                qw4_e4m3x16(q, wf[j]);
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt) {
                    float xf[16];
                    if (act) {
                        qw4_bf16x16(h + hoff[t] + off, xf);
                    } else {
                        for (uint i = 0u; i < 16u; ++i) {
                            xf[i] = 0.0f;
                        }
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        acc[j][t] = qw4_blk_chain(qw4_blk128_sum16(wf[j], xf), sds + srow[j], it, nkb, acc[j][t]);
                    }
                }
            }
        }
        for (uint j = 0u; j < NR; ++j) {
            const uint n = n0 + j;
            if (n >= D) {
                break;
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt && lane == ((j * 4u + t) & 31u)) {
                    const uint r = tr[t];
                    const uint sl = qw4_moe_slot(slo, shi, r);
                    const float wk = qw4_bf2f(wts[ulong(r) * K + sl]);
                    y[(ulong(r) * K + sl) * D + n] = qw4_f2bf(qw4_rA(acc[j][t]) * wk);
                }
            }
        }
    }
}

template [[host_name("qw4_moe_down_rf")]] kernel void qw4_moe_down_rf<1u>(
    device const ushort*, device const int*, device const ushort*, device const int*, device const uint*,
    device const uchar*, device const float*, device ushort*, constant Qw4MoeExpertParams&, uint2, uint, uint);

// =========================================================================================================
// Phase G FP8-Block128 MoE decode optimizations (0-bit identical to M4/M3, rollback: DYNAMO_NO_P6G_MOE_OPT=1).
//   * qw4_blk128_sum16_u4: decodes 4 E4M3 bytes at a time from uint4 instead of materializing float[16] arrays
//     (low VGPRs for higher threadgroup occupancy on R=1 gate_up and NR=2 2D down).
//   * qw4_moe_gate_up_p6g_r1n1: R=1 gate_up at 256t NR=1 (512 TGs vs 256 TGs, ~1.59x speedup).
//   * qw4_moe_down_p6g_n2: R>=2 2D down at 256t NR=2 (2x fewer TGs, ~1.25-1.36x speedup).
// =========================================================================================================

static inline float qw4_blk128_sum16_u4(uint4 q, thread const float* xf) {
    float f[4];
    qw4_e4m3x4(q.x, f);
    float p0 = 0.0f;
    p0 = fma(f[0], xf[0], p0);
    p0 = fma(f[1], xf[1], p0);
    p0 = fma(f[2], xf[2], p0);
    p0 = fma(f[3], xf[3], p0);
    qw4_e4m3x4(q.y, f);
    float p1 = 0.0f;
    p1 = fma(f[0], xf[4], p1);
    p1 = fma(f[1], xf[5], p1);
    p1 = fma(f[2], xf[6], p1);
    p1 = fma(f[3], xf[7], p1);
    qw4_e4m3x4(q.z, f);
    float p2 = 0.0f;
    p2 = fma(f[0], xf[8], p2);
    p2 = fma(f[1], xf[9], p2);
    p2 = fma(f[2], xf[10], p2);
    p2 = fma(f[3], xf[11], p2);
    qw4_e4m3x4(q.w, f);
    float p3 = 0.0f;
    p3 = fma(f[0], xf[12], p3);
    p3 = fma(f[1], xf[13], p3);
    p3 = fma(f[2], xf[14], p3);
    p3 = fma(f[3], xf[15], p3);
    p0 += simd_shuffle_xor(p0, 4u);
    p1 += simd_shuffle_xor(p1, 4u);
    p2 += simd_shuffle_xor(p2, 4u);
    p3 += simd_shuffle_xor(p3, 4u);
    p0 += simd_shuffle_xor(p0, 2u);
    p1 += simd_shuffle_xor(p1, 2u);
    p2 += simd_shuffle_xor(p2, 2u);
    p3 += simd_shuffle_xor(p3, 2u);
    p0 += simd_shuffle_xor(p0, 1u);
    p1 += simd_shuffle_xor(p1, 1u);
    p2 += simd_shuffle_xor(p2, 1u);
    p3 += simd_shuffle_xor(p3, 1u);
    return (p0 + p2) + (p1 + p3);
}

// Low-VGPR R=1 gate_up (union; grid ceil(I / (nsg * NR)) x (R * K) x (nsg * 32) threads).
template <uint NR>
kernel void qw4_moe_gate_up_p6g_r1(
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
    uint                         nsg         [[simdgroups_per_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= union_count[0]) {
        return;
    }
    const int e = union_ids[tg.y];
    const uint n0 = (tg.x * nsg + sg) * NR;
    if (e < 0 || uint(e) >= p.n_experts || n0 >= p.d_ff) {
        return;
    }
    const uint K = min(p.top_k, 16u);
    uint slot = 0u;
    bool found = false;
    for (uint s = 0u; s < K; ++s) {
        if (ids[s] == e) {
            slot = s;
            found = true;
        }
    }
    if (!found) {
        return;
    }
    const uint D = p.d_model;
    const uint nkb = D >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    ulong wrow[NR];
    ulong srow[NR];
    float ag[NR];
    float au[NR];
    for (uint j = 0u; j < NR; ++j) {
        const uint n = min(n0 + j, p.d_ff - 1u);
        wrow[j] = (ulong(e) * p.d_ff + n) * ulong(D);
        srow[j] = (ulong(e) * (p.d_ff >> 7) + (n >> 7)) * ulong(nkb);
        ag[j] = 0.0f;
        au[j] = 0.0f;
    }
    for (uint it = 0u; it * 4u < nkb; ++it) {
        const uint kb = it * 4u + grp;
        const bool act = kb < nkb;
        const ulong off = ulong(kb) * 128u + li * 16u;
        float xf[16];
        if (act) {
            qw4_bf16x16(x + off, xf);
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                xf[i] = 0.0f;
            }
        }
        for (uint j = 0u; j < NR; ++j) {
            const uint4 qg = act ? *reinterpret_cast<device const uint4*>(wg + wrow[j] + off) : uint4(0u);
            const uint4 qu = act ? *reinterpret_cast<device const uint4*>(wu + wrow[j] + off) : uint4(0u);
            ag[j] = qw4_blk_chain(qw4_blk128_sum16_u4(qg, xf), sgs + srow[j], it, nkb, ag[j]);
            au[j] = qw4_blk_chain(qw4_blk128_sum16_u4(qu, xf), sus + srow[j], it, nkb, au[j]);
        }
    }
    for (uint j = 0u; j < NR; ++j) {
        const uint n = n0 + j;
        if (n < p.d_ff && lane == (j & 31u)) {
            const float g = qw4_rA(ag[j]);
            const float u = qw4_rA(au[j]);
            h[ulong(slot) * p.d_ff + n] = qw4_f2bf(qw4_rA(qw4_silu(g)) * u);
        }
    }
}

// Low-VGPR 2D down with NR output features per simdgroup (cuts TG count and amortizes ids/h).
template <uint NR>
kernel void qw4_moe_down_p6g(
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
    uint                         nsg         [[simdgroups_per_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= union_count[0]) {
        return;
    }
    const int e = union_ids[tg.y];
    const uint n0 = (tg.x * nsg + sg) * NR;
    if (e < 0 || uint(e) >= p.n_experts || n0 >= p.d_model) {
        return;
    }
    const uint R = min(p.rows, QW4_MAX_BATCH);
    const uint K = min(p.top_k, 16u);
    const uint rk = R * K;
    int myid[8];
    qw4_moe_load_ids(ids, rk, lane, myid);
    uint slo = 0u;
    uint shi = 0u;
    uint m = qw4_moe_expert_rows(myid, rk, K, e, lane, slo, shi);

    const uint D = p.d_model;
    const uint F = p.d_ff;
    const uint nkb = F >> 7;
    const uint grp = lane >> 3;
    const uint li = lane & 7u;
    ulong wrow[NR];
    ulong srow[NR];
    for (uint j = 0u; j < NR; ++j) {
        const uint n = min(n0 + j, D - 1u);
        wrow[j] = (ulong(e) * D + n) * ulong(F);
        srow[j] = (ulong(e) * (D >> 7) + (n >> 7)) * ulong(nkb);
    }

    while (m != 0u) {
        uint tr[4];
        const uint cnt = qw4_take4(m, tr);
        ulong hoff[4];
        for (uint t = 0u; t < 4u; ++t) {
            hoff[t] = (ulong(tr[t]) * K + qw4_moe_slot(slo, shi, tr[t])) * F;
        }
        float acc[NR][4];
        for (uint j = 0u; j < NR; ++j) {
            for (uint t = 0u; t < 4u; ++t) {
                acc[j][t] = 0.0f;
            }
        }
        for (uint it = 0u; it * 4u < nkb; ++it) {
            const uint kb = it * 4u + grp;
            const bool act = kb < nkb;
            const ulong off = ulong(kb) * 128u + li * 16u;
            uint4 qd[NR];
            for (uint j = 0u; j < NR; ++j) {
                qd[j] = act ? *reinterpret_cast<device const uint4*>(wd + wrow[j] + off) : uint4(0u);
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt) {
                    float xf[16];
                    if (act) {
                        qw4_bf16x16(h + hoff[t] + off, xf);
                    } else {
                        for (uint i = 0u; i < 16u; ++i) {
                            xf[i] = 0.0f;
                        }
                    }
                    for (uint j = 0u; j < NR; ++j) {
                        acc[j][t] = qw4_blk_chain(qw4_blk128_sum16_u4(qd[j], xf), sds + srow[j], it, nkb, acc[j][t]);
                    }
                }
            }
        }
        for (uint j = 0u; j < NR; ++j) {
            const uint n = n0 + j;
            if (n >= D) {
                break;
            }
            for (uint t = 0u; t < 4u; ++t) {
                if (t < cnt && lane == ((j * 4u + t) & 31u)) {
                    const uint r = tr[t];
                    const uint sl = qw4_moe_slot(slo, shi, r);
                    const float wk = qw4_bf2f(wts[ulong(r) * K + sl]);
                    y[(ulong(r) * K + sl) * D + n] = qw4_f2bf(qw4_rA(acc[j][t]) * wk);
                }
            }
        }
    }
}

#define QW4_P6G_GU_SIG                                                                                      \
    device const ushort*, device const int*, device const int*, device const uint*, device const uchar*,   \
    device const float*, device const uchar*, device const float*, device ushort*,                        \
    constant Qw4MoeExpertParams&, uint2, uint, uint, uint
template [[host_name("qw4_moe_gate_up_p6g_r1n1")]] kernel void qw4_moe_gate_up_p6g_r1<1u>(QW4_P6G_GU_SIG);
#undef QW4_P6G_GU_SIG

#define QW4_P6G_DN_SIG                                                                                      \
    device const ushort*, device const int*, device const ushort*, device const int*, device const uint*,  \
    device const uchar*, device const float*, device ushort*, constant Qw4MoeExpertParams&, uint2, uint,   \
    uint, uint
template [[host_name("qw4_moe_down_p6g_n2")]] kernel void qw4_moe_down_p6g<2u>(QW4_P6G_DN_SIG);
#undef QW4_P6G_DN_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_e4m3_probe: decodes all 256 E4M3 codes with qw4_e4m3_to_f32 (M2) and qw4_e4m3_fast (M3 lanes) for the
// exhaustive G0 unpack check. Buffers: 0 out_m2 F32 [256] | 1 out_m3 F32 [256]. Grid 1 x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_e4m3_probe(
    device float* out_m2 [[buffer(0)]],
    device float* out_m3 [[buffer(1)]],
    uint          tid    [[thread_position_in_grid]])
{
    if (tid < 256u) {
        out_m2[tid] = qw4_e4m3_to_f32(tid);
        float f[4];
        qw4_e4m3x4(tid << 8, f); // byte lane 1 exercises the shift path
        out_m3[tid] = f[1];
    }
}

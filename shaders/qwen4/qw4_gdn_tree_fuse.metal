// shaders/qwen4/qw4_gdn_tree_fuse.metal — P6T fused GDN tree verify (IEEE-strict, -fno-fast-math by file name).
//
// STATUS: both kernels in this file are 0-bit correct but MEASURED LOSER / NEUTRAL vs the 4-dispatch chain (fleetq
// #19546 / #19550; see Qwen4Kernels::gdn_conv_recurrent_tree in qwen4_kernels.hpp) — opt-in only, do not wire by default.
//
// qw4_gdn_conv_recurrent_tree_p6t: ONE dispatch for an R = 1..16 DFS-preorder tree verify GDN layer, 0-bit identical to
// the Phase D 4-dispatch chain
//     qw4_gdn_conv_tree (conv over parent[]) + strided copy (raw mixed -> tape) + qw4_gdn_gates | barrier |
//     qw4_gdn_recurrent_tree (branch re-replay from state_in, trunk_leaf state -> state_out, tape k/v/g/beta)
// for every output byte: out [R, Hv, 128], state_out (node trunk_leaf's state) and, with write_tape, tape rows 0..R-1
// (k post-conv | v post-conv | g | beta | raw mixed_qkv). Like qw4_gdn_conv_tree it does NOT touch the conv ring (the
// commit runs qw4_ring_commit_tree from the tape's raw mixed rows), and post-conv qkv / beta / g are never written to
// device memory.
//
// Thread mapping == qw4_gdn_recurrent_tree: grid (4, Hv) x 128, threadgroup (slice, v head j), thread (sgi, lane) owns
// S[sgi*32 .. sgi*32+31][slice*32 + lane]. Every rounding point is the reference's:
//   conv (tap 3 = node r, taps 0..2 = ancestors at distance 3..1, past the root -> conv_state_in[3 - past_root]):
//       c = rA(fma chain over taps 0..3);  y = rA(silu(c))                                      (== qw4_gdn_conv_tree)
//   gates: beta = rA(sigmoid(b)); g = -exp(A_log) * softplus(a + dt_bias); decay = exp(g)        (== qw4_gdn_gates)
//   khat = k * rsqrt(sum k^2 + eps), qhat = (q * rsqrt(sum q^2 + eps)) * 128^-0.5, sums = simd xor tree + 4-way add
//   update: S <- S * decay; kv = 4-way sum of per-simdgroup fma chains; delta = (v - kv) * beta; S <- fma(khat, delta, S)
//   o = 4-way sum of fma(S, qhat) chains, stored BF16                                           (== qw4_gdn_recurrent_tree)
//
// Phase 1 (once per node, all R rows):
//   a. all raw q / k (own channel) and v (slice columns) of rows 0..R-1 are fetched with 8-row unrolled independent loads
//      into threadgroup memory (one memory latency per 8 rows instead of one per row) and copied to the tape's raw mixed
//      section; the gates of node tid are computed by threads tid < R meanwhile.
//   b. q / k conv runs IN PLACE in DECREASING row order (row r only reads rows <= r: itself and its ancestors), so the
//      raw buffers become post-conv buffers with no extra storage; each thread only touches its own column (no barrier).
//      v conv (node r by simdgroup r & 3) reads raw v / writes post-conv v in separate buffers (cross-simdgroup reads).
//   c. per-node l2-norm partials (simd xor tree) land in tg_red; khat is never materialised: every use reads
//      bf2f(k bits) * rsqrt(ssk + eps) — the exact product the reference stores in its khat buffer.
// Phase 2 runs the DFS recurrence. A branch switch (parent[r] != r - 1) reloads state_in and re-replays root -> parent[r]
// from the cached post-conv k / v / gates (bit-identical to the reference, which re-reads them from the post-conv qkv /
// beta / g buffers). Reductions ping-pong two partial buffers: 1 barrier per replayed ancestor, 2 per row.
//
// Buffers: 0 mixed BF16 [R, x_stride] pre-conv | 1 conv_state_in BF16 [3, C] | 2 conv_w BF16 [C, 4] | 3 a BF16 [R, a_stride]
//   4 b BF16 [R, b_stride] | 5 A_log BF16 [Hv] | 6 dt_bias BF16 [Hv] | 7 state_in F32 [Hv, 128, 128]
//   8 state_out F32 [Hv, 128, 128] (must not alias state_in) | 9 out BF16 [R, Hv, 128] | 10 tape U8 [R, tape_row_bytes]
//   11 params (Qw4GdnConvRecurrentTreeParams; mirrored + static_assert'ed in qwen4_kernels.hpp). C = 2 Hk 128 + Hv 128.

#include "qw4_common.h"

constant float kQw4P6tL2Eps  = 1e-6f;
constant float kQw4P6tQScale = 0.08838834764831845f; // 128^-0.5 (== qw4_gdn.metal kQw4QScale)

struct Qw4GdnConvRecurrentTreeParams {
    uint rows;            // R (1..16)
    uint hv;
    uint hk;
    uint x_stride;        // elements between rows of mixed (>= C)
    uint a_stride;
    uint b_stride;
    uint write_tape;
    uint tape_row_bytes;
    uint tape_mixed_off;  // byte offset of raw mixed_qkv inside a tape row
    uint trunk_leaf;      // node whose post-update state is written to state_out
    uint _pad0;
    uint _pad1;
    uint parent_packed[4]; // 16 int8_t parents (node 0 = -1, 0 <= parent[i] < i)
};

static inline uint qw4_p6t_tape_v_off(uint hk)          { return hk * QW4_GDN_DK * 2u; }
static inline uint qw4_p6t_tape_g_off(uint hk, uint hv) { return qw4_p6t_tape_v_off(hk) + hv * QW4_GDN_DV * 2u; }
static inline uint qw4_p6t_tape_b_off(uint hk, uint hv) { return qw4_p6t_tape_g_off(hk, hv) + hv * 4u; }

static inline int qw4_p6t_parent(thread const uint* arr, uint idx) {
    const uint w = arr[idx >> 2u];
    const uint b = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return (b & 0x80u) != 0u ? int(b) - 256 : int(b);
}

#define QW4_P6T_MAX_ROWS 16u
#define QW4_P6T_LOAD_UNROLL 8u

// Tap table of node r (computed once per node, == qw4_gdn_conv_tree's walk): byte j (j = 0..2, distance 3 - j) is the
// source node (0..15) or 0x80 | ring row (3 - past_root, 0..2) once the walk passes the root. Tap 3 is node r itself.
static inline uint qw4_p6t_taps(thread const uint* par, uint r) {
    uint t = 0u;
    for (uint j = 0u; j < 3u; ++j) {
        const uint steps = 3u - j;
        int cur = int(r);
        int past_root = 0;
        for (uint s = 0u; s < steps; ++s) {
            if (cur >= 0) cur = qw4_p6t_parent(par, uint(cur));
            if (cur < 0) ++past_root;
        }
        const uint code = (past_root == 0) ? uint(cur) : (0x80u | uint(3 - past_root));
        t |= code << (8u * j);
    }
    return t;
}

static inline ushort qw4_p6t_tap(threadgroup const ushort* col, uint stride, uint code, ushort ring0, ushort ring1,
                                 ushort ring2) {
    if ((code & 0x80u) == 0u) return col[code * stride];
    const uint ri = code & 3u;
    return ri == 0u ? ring0 : (ri == 1u ? ring1 : ring2);
}

// Tree causal conv4 of one channel at node r (same fma order / rounding as qw4_gdn_conv_tree).
static inline ushort qw4_p6t_conv(threadgroup const ushort* col, uint stride, uint r, uint taps, ushort ring0,
                                  ushort ring1, ushort ring2, float w0, float w1, float w2, float w3) {
    float acc = 0.0f;
    acc = fma(w0, qw4_bf2f(qw4_p6t_tap(col, stride, taps & 0xFFu, ring0, ring1, ring2)), acc);
    acc = fma(w1, qw4_bf2f(qw4_p6t_tap(col, stride, (taps >> 8) & 0xFFu, ring0, ring1, ring2)), acc);
    acc = fma(w2, qw4_bf2f(qw4_p6t_tap(col, stride, (taps >> 16) & 0xFFu, ring0, ring1, ring2)), acc);
    acc = fma(w3, qw4_bf2f(col[r * stride]), acc);
    return qw4_f2bf(qw4_silu(qw4_rA(acc)));
}

#define QW4_P6T_CONV_GROUP 4u

[[max_total_threads_per_threadgroup(128)]]
kernel void qw4_gdn_conv_recurrent_tree_p6t(
    device const ushort*                     mixed         [[buffer(0)]],
    device const ushort*                     conv_state_in [[buffer(1)]],
    device const ushort*                     conv_w        [[buffer(2)]],
    device const ushort*                     a             [[buffer(3)]],
    device const ushort*                     b             [[buffer(4)]],
    device const ushort*                     a_log         [[buffer(5)]],
    device const ushort*                     dt_bias       [[buffer(6)]],
    device const float*                      state_in      [[buffer(7)]],
    device float*                            state_out     [[buffer(8)]],
    device ushort*                           out           [[buffer(9)]],
    device uchar*                            tape          [[buffer(10)]],
    constant Qw4GdnConvRecurrentTreeParams&  p             [[buffer(11)]],
    uint2                                    tg            [[threadgroup_position_in_grid]],
    uint                                     tid           [[thread_index_in_threadgroup]],
    uint                                     sgi           [[simdgroup_index_in_threadgroup]],
    uint                                     lane          [[thread_index_in_simdgroup]])
{
    threadgroup ushort tg_qb[QW4_P6T_MAX_ROWS][QW4_GDN_DK];   // raw q -> post-conv q bits (in place)
    threadgroup ushort tg_kb[QW4_P6T_MAX_ROWS][QW4_GDN_DK];   // raw k -> post-conv k bits (in place)
    threadgroup ushort tg_vr[QW4_P6T_MAX_ROWS][32];           // raw v of this slice
    threadgroup ushort tg_v[QW4_P6T_MAX_ROWS][32];            // post-conv v of this slice
    threadgroup float  tg_red[QW4_P6T_MAX_ROWS][2][4];        // per-node simdgroup partial sums of k^2 / q^2
    threadgroup uint   tg_taps[QW4_P6T_MAX_ROWS];             // conv tap table per node (qw4_p6t_taps)
    threadgroup float  tg_beta[QW4_P6T_MAX_ROWS];
    threadgroup float  tg_decay[QW4_P6T_MAX_ROWS];
    threadgroup float  tg_q[QW4_GDN_DK];                      // qhat of the current row
    threadgroup float  tg_part[2][4][32];                     // ping-pong reduction partials

    const uint R = min(p.rows, QW4_P6T_MAX_ROWS);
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
    const bool wt = p.write_tape != 0u;
    const uint par[4] = {p.parent_packed[0], p.parent_packed[1], p.parent_packed[2], p.parent_packed[3]};

    // ---- Phase 1a: batched raw loads (+ tape raw mixed), ring / weights, gates -------------------------------------
    const ushort rq0 = conv_state_in[0u * ulong(C) + ch_q];
    const ushort rq1 = conv_state_in[1u * ulong(C) + ch_q];
    const ushort rq2 = conv_state_in[2u * ulong(C) + ch_q];
    const ushort rk0 = conv_state_in[0u * ulong(C) + ch_k];
    const ushort rk1 = conv_state_in[1u * ulong(C) + ch_k];
    const ushort rk2 = conv_state_in[2u * ulong(C) + ch_k];
    const ushort rv0 = conv_state_in[0u * ulong(C) + ch_v];
    const ushort rv1 = conv_state_in[1u * ulong(C) + ch_v];
    const ushort rv2 = conv_state_in[2u * ulong(C) + ch_v];
    const float cwq0 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 0u]);
    const float cwq1 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 1u]);
    const float cwq2 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 2u]);
    const float cwq3 = qw4_bf2f(conv_w[ulong(ch_q) * 4u + 3u]);
    const float cwk0 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 0u]);
    const float cwk1 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 1u]);
    const float cwk2 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 2u]);
    const float cwk3 = qw4_bf2f(conv_w[ulong(ch_k) * 4u + 3u]);
    const float cwv0 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 0u]);
    const float cwv1 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 1u]);
    const float cwv2 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 2u]);
    const float cwv3 = qw4_bf2f(conv_w[ulong(ch_v) * 4u + 3u]);

    for (uint r0 = 0u; r0 < R; r0 += QW4_P6T_LOAD_UNROLL) {
        ushort lq[QW4_P6T_LOAD_UNROLL], lk[QW4_P6T_LOAD_UNROLL];
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < QW4_P6T_LOAD_UNROLL; ++u) {
            const ulong rr = ulong(min(r0 + u, R - 1u));  // clamped: loads stay unconditional / independent
            lq[u] = mixed[rr * p.x_stride + ch_q];
            lk[u] = mixed[rr * p.x_stride + ch_k];
        }
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < QW4_P6T_LOAD_UNROLL; ++u) {
            const uint r = r0 + u;
            if (r < R) {
                tg_qb[r][tid] = lq[u];
                tg_kb[r][tid] = lk[u];
                if (wt && is_qk_owner) {
                    device ushort* tmix =
                        reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes + p.tape_mixed_off);
                    tmix[ch_q] = lq[u];
                    tmix[ch_k] = lk[u];
                }
            }
        }
    }
    {   // raw v of rows r = sgi + 4 m (m = 0..3) for this slice's 32 columns
        ushort lv[4];
        _Pragma("clang loop unroll(full)")
        for (uint m = 0u; m < 4u; ++m) {
            const ulong rr = ulong(min(sgi + 4u * m, R - 1u));
            lv[m] = mixed[rr * p.x_stride + ch_v];
        }
        _Pragma("clang loop unroll(full)")
        for (uint m = 0u; m < 4u; ++m) {
            const uint r = sgi + 4u * m;
            if (r < R) {
                tg_vr[r][lane] = lv[m];
                if (wt) {
                    reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes + p.tape_mixed_off)[ch_v] = lv[m];
                }
            }
        }
    }
    if (tid < R) {  // gates of node tid (== qw4_gdn_gates)
        const uint r = tid;
        const float bv = qw4_bf2f(b[ulong(r) * p.b_stride + j]);
        const float bt = qw4_rA(qw4_sigmoid(bv));
        const float av = qw4_bf2f(a[ulong(r) * p.a_stride + j]);
        const float u  = av + qw4_bf2f(dt_bias[j]);
        const float gt = -precise::exp(qw4_bf2f(a_log[j])) * qw4_softplus(u);
        tg_beta[r]  = bt;
        tg_decay[r] = precise::exp(gt);
        tg_taps[r]  = qw4_p6t_taps(par, r);
        if (wt && slice == 0u) {
            device uchar* trow = tape + ulong(r) * p.tape_row_bytes;
            reinterpret_cast<device float*>(trow + qw4_p6t_tape_g_off(p.hk, p.hv))[j] = gt;
            reinterpret_cast<device float*>(trow + qw4_p6t_tape_b_off(p.hk, p.hv))[j] = bt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // raw v rows / tap table are read across simdgroups

    // ---- Phase 1b: conv (q / k in place, decreasing r, 4-row groups), l2-norm partials, v conv ---------------------
    // A group (rows top, top-1, .., top-3) reads only raw rows <= top (none overwritten yet) and stores after all its
    // convs: in-place safe. The R % 4 top rows run as single-row groups first (uniform branch), so every unrolled
    // 4-row group is full.
    const uint rem = R % QW4_P6T_CONV_GROUP;
    for (uint ri = R; ri > R - rem; --ri) {
        const uint r = ri - 1u;
        const uint tp = tg_taps[r];
        const ushort qbits = qw4_p6t_conv(&tg_qb[0][tid], QW4_GDN_DK, r, tp, rq0, rq1, rq2, cwq0, cwq1, cwq2, cwq3);
        const ushort kbits = qw4_p6t_conv(&tg_kb[0][tid], QW4_GDN_DK, r, tp, rk0, rk1, rk2, cwk0, cwk1, cwk2, cwk3);
        const float kraw = qw4_bf2f(kbits);
        const float qraw = qw4_bf2f(qbits);
        const float ks = qw4_simd_sum(kraw * kraw);
        const float qs = qw4_simd_sum(qraw * qraw);
        tg_qb[r][tid] = qbits;
        tg_kb[r][tid] = kbits;
        if (lane == 0u) {
            tg_red[r][0][sgi] = ks;
            tg_red[r][1][sgi] = qs;
        }
        if (wt && is_qk_owner) {
            reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes)[hk * QW4_GDN_DK + tid] = kbits;
        }
        if (sgi == (r & 3u)) {
            const ushort vbits = qw4_p6t_conv(&tg_vr[0][lane], 32u, r, tp, rv0, rv1, rv2, cwv0, cwv1, cwv2, cwv3);
            tg_v[r][lane] = vbits;
            if (wt) {
                reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes + qw4_p6t_tape_v_off(p.hk))
                    [j * QW4_GDN_DV + v] = vbits;
            }
        }
    }
    for (int top = int(R - rem) - 1; top >= 0; top -= int(QW4_P6T_CONV_GROUP)) {
        ushort qb[QW4_P6T_CONV_GROUP], kbt[QW4_P6T_CONV_GROUP];
        float  ks[QW4_P6T_CONV_GROUP], qs[QW4_P6T_CONV_GROUP];
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < QW4_P6T_CONV_GROUP; ++u) {
            const uint r = uint(max(top - int(u), 0));
            const uint tp = tg_taps[r];
            qb[u]  = qw4_p6t_conv(&tg_qb[0][tid], QW4_GDN_DK, r, tp, rq0, rq1, rq2, cwq0, cwq1, cwq2, cwq3);
            kbt[u] = qw4_p6t_conv(&tg_kb[0][tid], QW4_GDN_DK, r, tp, rk0, rk1, rk2, cwk0, cwk1, cwk2, cwk3);
        }
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < QW4_P6T_CONV_GROUP; ++u) {
            const float kraw = qw4_bf2f(kbt[u]);
            const float qraw = qw4_bf2f(qb[u]);
            ks[u] = qw4_simd_sum(kraw * kraw);
            qs[u] = qw4_simd_sum(qraw * qraw);
        }
        // v conv: the group's 4 consecutive rows hit each simdgroup exactly once (node r by simdgroup r & 3).
        const int rv_i = top - int((uint(top) - sgi) & 3u);
        ushort vbits = 0u;
        if (rv_i >= 0) {
            vbits = qw4_p6t_conv(&tg_vr[0][lane], 32u, uint(rv_i), tg_taps[uint(rv_i)], rv0, rv1, rv2, cwv0, cwv1,
                                 cwv2, cwv3);
        }
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < QW4_P6T_CONV_GROUP; ++u) {
            const int ri = top - int(u);
            if (ri >= 0) {
                const uint r = uint(ri);
                tg_qb[r][tid] = qb[u];
                tg_kb[r][tid] = kbt[u];
                if (lane == 0u) {
                    tg_red[r][0][sgi] = ks[u];
                    tg_red[r][1][sgi] = qs[u];
                }
                if (wt && is_qk_owner) {
                    reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes)[hk * QW4_GDN_DK + tid] =
                        kbt[u];
                }
            }
        }
        if (rv_i >= 0) {
            tg_v[uint(rv_i)][lane] = vbits;
            if (wt) {
                reinterpret_cast<device ushort*>(tape + ulong(rv_i) * p.tape_row_bytes + qw4_p6t_tape_v_off(p.hk))
                    [j * QW4_GDN_DV + v] = vbits;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Phase 2: DFS-preorder recurrence with branch re-replay ------------------------------------------------
    float S[32];
    for (uint i = 0u; i < 32u; ++i) {
        S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
    }
    uint ph = 0u;
    for (uint r = 0u; r < R; ++r) {
        const int parent_r = qw4_p6t_parent(par, r);
        if (r > 0u && parent_r != int(r) - 1) {
            // Branch switch: reload the committed state and replay root -> ... -> parent_r (== recurrent_tree).
            for (uint i = 0u; i < 32u; ++i) {
                S[i] = state_in[sbase + ulong(kb + i) * QW4_GDN_DV + v];
            }
            uint path[QW4_P6T_MAX_ROWS];
            uint plen = 0u;
            int cur = parent_r;
            while (cur >= 0 && plen < QW4_P6T_MAX_ROWS) {
                path[plen++] = uint(cur);
                cur = qw4_p6t_parent(par, uint(cur));
            }
            for (uint pi = plen; pi > 0u; --pi) {
                const uint an = path[pi - 1u];
                const float rka = precise::rsqrt(
                    (((tg_red[an][0][0] + tg_red[an][0][1]) + tg_red[an][0][2]) + tg_red[an][0][3]) + kQw4P6tL2Eps);
                const float decay = tg_decay[an];
                float acc = 0.0f;
                for (uint i = 0u; i < 32u; ++i) {
                    S[i] = S[i] * decay;
                    acc = fma(S[i], qw4_bf2f(tg_kb[an][kb + i]) * rka, acc);
                }
                tg_part[ph][sgi][lane] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float kv = ((tg_part[ph][0][lane] + tg_part[ph][1][lane]) + tg_part[ph][2][lane]) +
                                 tg_part[ph][3][lane];
                ph ^= 1u;
                const float delta = (qw4_bf2f(tg_v[an][lane]) - kv) * tg_beta[an];
                for (uint i = 0u; i < 32u; ++i) {
                    S[i] = fma(qw4_bf2f(tg_kb[an][kb + i]) * rka, delta, S[i]);
                }
            }
        }

        // qhat of row r into tg_q (visible after the kv barrier below; the previous row's readers passed its o barrier).
        const float ssq = ((tg_red[r][1][0] + tg_red[r][1][1]) + tg_red[r][1][2]) + tg_red[r][1][3];
        tg_q[tid] = (qw4_bf2f(tg_qb[r][tid]) * precise::rsqrt(ssq + kQw4P6tL2Eps)) * kQw4P6tQScale;
        const float rk = precise::rsqrt(
            (((tg_red[r][0][0] + tg_red[r][0][1]) + tg_red[r][0][2]) + tg_red[r][0][3]) + kQw4P6tL2Eps);

        const float decay = tg_decay[r];
        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = S[i] * decay;
            acc = fma(S[i], qw4_bf2f(tg_kb[r][kb + i]) * rk, acc);
        }
        tg_part[ph][sgi][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float kv = ((tg_part[ph][0][lane] + tg_part[ph][1][lane]) + tg_part[ph][2][lane]) + tg_part[ph][3][lane];
        ph ^= 1u;
        const float delta = (qw4_bf2f(tg_v[r][lane]) - kv) * tg_beta[r];
        for (uint i = 0u; i < 32u; ++i) {
            S[i] = fma(qw4_bf2f(tg_kb[r][kb + i]) * rk, delta, S[i]);
        }

        float oacc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            oacc = fma(S[i], tg_q[kb + i], oacc);
        }
        tg_part[ph][sgi][lane] = oacc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float o = ((tg_part[ph][0][lane] + tg_part[ph][1][lane]) + tg_part[ph][2][lane]) + tg_part[ph][3][lane];
            out[(ulong(r) * p.hv + j) * QW4_GDN_DV + v] = qw4_f2bf(o);
        }
        ph ^= 1u;

        if (r == p.trunk_leaf) {
            for (uint i = 0u; i < 32u; ++i) {
                state_out[sbase + ulong(kb + i) * QW4_GDN_DV + v] = S[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_gdn_conv_gates_tree_p6t: the PARALLEL prologue of the Phase D tree chain in ONE dispatch, 0-bit identical to
//     qw4_gdn_conv_tree (y = post-conv qkv) + qw4_nd16_copy_strided (raw mixed rows -> tape @ tape_mixed_off)
//     + qw4_gdn_gates (beta, g)
// (same per-element code; the caller then barriers and runs the unchanged qw4_gdn_recurrent_tree). Keeps the full-GPU
// parallelism of the conv (one thread per (channel, row)) that the single-dispatch qw4_gdn_conv_recurrent_tree_p6t gives
// up, and drops 2 of the 4 dispatches. Grid (ceil(C / 256), R) x 256; thread (ch < Hv, r) also computes gates (j = ch).
// Buffers: 0 mixed BF16 [R, x_stride] | 1 conv_state_in BF16 [3, C] | 2 conv_w BF16 [C, 4] | 3 y BF16 [R, y_stride]
//   4 a BF16 [R, a_stride] | 5 b BF16 [R, b_stride] | 6 A_log BF16 [Hv] | 7 dt_bias BF16 [Hv] | 8 beta F32 [R, Hv]
//   9 g F32 [R, Hv] | 10 tape U8 [R, tape_row_bytes] | 11 params (Qw4GdnConvGatesTreeParams, mirrored in qwen4_kernels.hpp)
// ---------------------------------------------------------------------------------------------------------
struct Qw4GdnConvGatesTreeParams {
    uint rows;
    uint channels;
    uint x_stride;
    uint y_stride;
    uint hv;
    uint a_stride;
    uint b_stride;
    uint write_tape;
    uint tape_row_bytes;
    uint tape_mixed_off;
    uint _pad0;
    uint _pad1;
    uint parent_packed[4];
};

kernel void qw4_gdn_conv_gates_tree_p6t(
    device const ushort*                 mixed    [[buffer(0)]],
    device const ushort*                 state_in [[buffer(1)]],
    device const ushort*                 w        [[buffer(2)]],
    device ushort*                       y        [[buffer(3)]],
    device const ushort*                 a        [[buffer(4)]],
    device const ushort*                 b        [[buffer(5)]],
    device const ushort*                 a_log    [[buffer(6)]],
    device const ushort*                 dt_bias  [[buffer(7)]],
    device float*                        beta     [[buffer(8)]],
    device float*                        g        [[buffer(9)]],
    device uchar*                        tape     [[buffer(10)]],
    constant Qw4GdnConvGatesTreeParams&  p        [[buffer(11)]],
    uint2                                gid      [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r  = gid.y;
    const uint C  = p.channels;
    if (ch >= C || r >= p.rows) {
        return;
    }
    // == qw4_gdn_conv_tree
    const uint par[4] = {p.parent_packed[0], p.parent_packed[1], p.parent_packed[2], p.parent_packed[3]};
    float acc = 0.0f;
    for (uint j = 0u; j < QW4_GDN_CONV_K; ++j) {
        const uint steps = 3u - j;
        int cur = int(r);
        int past_root = 0;
        for (uint s = 0u; s < steps; ++s) {
            if (cur >= 0) cur = qw4_p6t_parent(par, uint(cur));
            if (cur < 0) ++past_root;
        }
        const float v = (past_root == 0)
                            ? qw4_bf2f(mixed[ulong(cur) * p.x_stride + ch])
                            : qw4_bf2f(state_in[ulong(3 - past_root) * C + ch]);
        acc = fma(qw4_bf2f(w[ulong(ch) * 4u + j]), v, acc);
    }
    y[ulong(r) * p.y_stride + ch] = qw4_f2bf(qw4_silu(qw4_rA(acc)));
    // == qw4_nd16_copy_strided (raw mixed row r -> tape mixed section)
    if (p.write_tape != 0u) {
        reinterpret_cast<device ushort*>(tape + ulong(r) * p.tape_row_bytes + p.tape_mixed_off)[ch] =
            mixed[ulong(r) * p.x_stride + ch];
    }
    // == qw4_gdn_gates (j = ch)
    if (ch < p.hv) {
        const uint j = ch;
        const float bv = qw4_bf2f(b[ulong(r) * p.b_stride + j]);
        beta[ulong(r) * p.hv + j] = qw4_rA(qw4_sigmoid(bv));
        const float av = qw4_bf2f(a[ulong(r) * p.a_stride + j]);
        const float u = av + qw4_bf2f(dt_bias[j]);
        g[ulong(r) * p.hv + j] = -precise::exp(qw4_bf2f(a_log[j])) * qw4_softplus(u);
    }
}

// shaders/common/dyn_fitq_gemv_p6v.metal — STRICT (-fno-fast-math by file name) Phase V FITQ dense decode GEMV.
//
//   y[r, :] = σ_out ⊙ Ĥ_128( (W~ x'_r) * unit * f16(s_row) ),   r = 0..R-1, R = 1..8     (rot_out = 128)
//   logits[r, n] = (W~ x'_r)[n] * unit * f16(s_row[n])                                        (plain8 lm_head)
//   argmax_n logits[r, n] (lowest id on ties, NaN never wins)                                 (fused greedy head)
//
// Same operands / decode (dyn_fitq.h) / epilogue rounding as dyn_fitq_gemv.metal; differences (all host-visible via
// src/kernels/fitq_gemv_p6v.hpp):
//   * Monomorphic row bound RT in {1, 2, 4, 8} (R = 1 | 2 | 3..4 | 5..8): R = 1 holds ONE accumulator, never acc[8].
//   * Threadgroup = (8 / NT) x KI simdgroups over one 128-row rot_out block: simdgroup sg owns NT row tiles starting at
//     NT * (sg % (8 / NT)) and K slice sg / (8 / NT) of the threadgroup's K range (intra-threadgroup K split KI in
//     {1, 2, 4}, combined in threadgroup memory in ascending slice order). NT = 2 for the packed R >= 3 kernels (both
//     tiles share every x' load: R = 8 is x'-load bound), else 1 — a work assignment only, the per-(tile, row) FMA chain
//     is unchanged. Grid (N / 128, S): an inter-threadgroup split S in {1, 2, 4} is combined INSIDE the
//     same dispatch by the last-arriving threadgroup of each block (device-scope fence + self-resetting counter, the
//     ck_last_tg pattern of shaders/inkling2/attn_decode.metal) in ascending s order — no combine dispatch, no barrier.
//   * Packed codes: the baseline per-lane chain (w_j = q_j - c via native u8 -> f32 byte converts, fma over j
//     ascending, tiles ascending); t5's 3-bit fine-crumb gather is branchless (dyn_fitq_p6v_fetch, integer-identical
//     to fitq_decode_tile_sg). With (S, KI) == (split_k, 1) the output is bit-identical to dyn_fitq_gemv_*.
//   * plain8: coalesced row-major uint4 (16 B) loads, 8 lanes per row (one 128 B line per row per step) x 4 rows per
//     lane slot (every x' float4 feeds 4 weight rows). u8 - 128 is formed EXACTLY as the two's-complement byte
//     (u8 ^ 0x80) -> half4 (|v| <= 128 exact) — the deferred `Σ u8 x - 128 Σ x` form costs one extra FADD per element
//     (or a separate Σx pass) and adds cancellation, so the exact XOR form is used (identical cost to a u8 convert).
//   * Fused epilogues: Store | Residual | FP32 | HcWrite (y = rA(o) BF16 AND X_s <- rA(X_s + rA(y * inj_s)) for
//     s < hc_count, line-for-line qw4_hc_write_elem), so gdn_out / attn_o need no separate hc_write dispatch.
//   * dyn_fitq_lm_head_argmax_plain8_p6v_r*: the plain8 rot_out = 1 head GEMV + per-threadgroup argmax + last-arriver
//     global argmax per row; the logit expression is the SAME inline as dyn_fitq_gemv_ro1_plain8_p6v_r* (FP32 logits)
//     => fused ids / values are 0-bit identical to that GEMV + argmax. No [R, N] FP32 logits round trip.
//
// Rows-exact (P2a): the lane -> (row, k) map, the K slice partition (KI, S: fixed per shape by the host, never from R),
// the per-lane FMA chains, the xor trees and the slice / split sums are identical for every RT and R, and row r only
// reads x'_r => row r of an R-row dispatch == the 1-row dispatch, 0-bit.
//
// Buffers (GEMV): 0 streams | 1 s_row fp16 [N] | 2 out_signs u32 | 3 x' FP32 [R, x_stride] | 4 y (BF16 | FP32)
//                 5 hc_x BF16 [R, hc_x_stride] (HcWrite) | 6 hc_inj BF16 [R, inj_stride] | 7 part FP32
//                 [N/128, S, 8, 128] (S > 1) | 8 ctr u32 [N/128] (zeroed once; self-resetting) | 9 params
//                 threadgroup(0): KI * RT * 128 FP32.
// Buffers (head):  0 u8 [N, K] | 1 s_row | 2 x' | 3 logits FP32 [R, y_stride] (logits kernel) | 4 blk_val FP32
//                 [8, n_blocks] | 5 blk_id u32 [8, n_blocks] | 6 ctr u32 [1] | 7 out_id I32 [R] | 8 out_val FP32 [R]
//                 | 9 params.

#include "dyn_fitq.h"
#include "dyn_wht.h"

struct DynFitqP6vParams {
    uint  N;
    uint  K;
    uint  R;            // 1..8 (the host routes R to the RT = 1 | 2 | 4 | 8 kernel)
    uint  x_stride;     // FP32 elements, multiple of 4
    uint  y_stride;     // elements
    uint  flags;        // DYN_P6V_*
    uint  split_k;      // S (grid.y) in {1, 2, 4}
    uint  ksplit;       // KI (simdgroups per row tile) in {1, 2, 4}
    float unit;
    uint  hc_count;     // HcWrite streams
    uint  hc_x_stride;  // HcWrite X row stride (elements)
    uint  inj_stride;   // HcWrite inj row stride (elements)
    uint  n_blocks;     // head: threadgroups (blocks of 128 vocab rows)
    uint  pad0, pad1, pad2;
};

#define DYN_P6V_OUT_F32 1u
#define DYN_P6V_RESIDUAL 2u
#define DYN_P6V_HCWRITE 4u

// Per-row x' base pointers (thread-local array; rows >= R alias row R - 1 and are never stored).
typedef device const float* dyn_p6v_xptr;

// ---------------------------------------------------------------------------------------------------------
// Greedy total order (== qw4_better / qw4_argmax): NaN never beats a number; larger value wins; equal values
// (+0 == -0) -> lower id. Order-independent => any reduction tree gives the same (value, id).
// ---------------------------------------------------------------------------------------------------------
static inline bool dyn_fitq_p6v_better(float va, uint ia, float vb, uint ib) {
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// Last-arriving threadgroup of a group of `n` (ck_last_tg): release fence by every thread, one relaxed counter bump,
// acquire fence in the winner; the winner resets the counter (ready for the next dispatch after a barrier).
static inline bool dyn_fitq_p6v_last_tg(device atomic_uint* ctr, uint n, uint tid, threadgroup uint* flag) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint old = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        const bool last = (old == n - 1u);
        if (last) {
            atomic_store_explicit(ctr, 0u, memory_order_relaxed);
        }
        *flag = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = (*flag != 0u);
    if (last) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    return last;
}

// ---------------------------------------------------------------------------------------------------------
// Packed trellis codes: one simdgroup, one 16-row tile, tiles [kt0, kt1). Per lane / row: the baseline
// dyn_fitq_gemv_impl chain (w_j = q_j - c, fma over j ascending, tiles ascending), 2 tiles in flight per step.
// Result after the xor-16 fold: lanes 0..15 hold rows 0..15 of the tile.
// ---------------------------------------------------------------------------------------------------------
// Tile decode == fitq_decode_tile_sg (dyn_fitq.h), integer-identical, except that the f = 3 (t5) fine-crumb gather is
// branchless (the header's 4-way `sel` branch diverges across the lanes of every simdgroup).
template <int CT>
static inline uint2 dyn_fitq_p6v_fetch(device const uint* streams, uint K, uint nt, uint kt, thread const FitqLaneMap& m,
                                       uint lane) {
    typedef FitqTraits<CT> Tr;
    if constexpr (Tr::F != 3u) {
        return fitq_fetch_tile_sg<CT>(streams, K, nt, kt, m, lane);
    } else {
        device const uint* tile = streams + (ulong(nt) * ulong(K / 16u) + ulong(kt)) * ulong(Tr::W);
        const uint wc = lane < Tr::WC ? tile[lane] : 0u;
        const uint x0 = fitq_window(simd_shuffle(wc, ushort(m.j00)), simd_shuffle(wc, ushort(m.j10)), m.off0);
        const uint x1 = fitq_window(simd_shuffle(wc, ushort(m.j01)), simd_shuffle(wc, ushort(m.j11)), m.off1);
        const uint ph0 = 2u * m.kh, ph1 = ph0 + 1u;
        const uint wf = lane < Tr::WF ? tile[Tr::WC + lane] : 0u;
        const uint cv0 = fitq_coarse_q3(x0, ph0);
        const uint cv1 = fitq_coarse_q3(x1, ph1);
        const uint g = m.n >> 1;
        const uint u0 = simd_shuffle(wf, ushort(3u * g));
        const uint u1 = simd_shuffle(wf, ushort(3u * g + 1u));
        const uint u2 = simd_shuffle(wf, ushort(3u * g + 2u));
        const uint sel = ((m.n & 1u) << 1) | m.kh;
        const uint us = sel == 0u ? u0 : (sel == 1u ? u1 : u2);
        const uint e0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        const uint e1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        const uint fv0 = sel == 3u ? e0 : (us & 0x07070707u);
        const uint fv1 = sel == 3u ? e1 : ((us >> 3) & 0x07070707u);
        return uint2(Tr::SC * cv0 + Tr::DELTA * fv0, Tr::SC * cv1 + Tr::DELTA * fv1);
    }
}

// NT decoded tiles (row tiles nt .. nt + NT - 1, same k) x RT rows: every x' float4 is loaded once and feeds all NT
// tiles; per (tile, row) the FMA chain is exactly the NT = 1 chain (w_j = q_j - c, j ascending).
template <uint RT, uint NT>
static inline void dyn_fitq_p6v_fma8(thread const uint2* v, float c, thread const dyn_p6v_xptr* xrow, uint k, uint R,
                                     thread float (&acc)[NT][RT]) {
    float w[NT][8];
    _Pragma("clang loop unroll(full)")
    for (uint t = 0u; t < NT; ++t) {
        // Native u8 -> f32 byte conversions (== float(fitq_byte(v, j)), exact), then the exact FP32 `q - c`.
        const float4 lo = float4(as_type<uchar4>(v[t].x)) - c;
        const float4 hi = float4(as_type<uchar4>(v[t].y)) - c;
        w[t][0] = lo.x;
        w[t][1] = lo.y;
        w[t][2] = lo.z;
        w[t][3] = lo.w;
        w[t][4] = hi.x;
        w[t][5] = hi.y;
        w[t][6] = hi.z;
        w[t][7] = hi.w;
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        if (RT <= 2u || r < R) {
            device const float4* xp = reinterpret_cast<device const float4*>(xrow[r] + k);
            const float4 a = xp[0];
            const float4 b = xp[1];
            _Pragma("clang loop unroll(full)")
            for (uint t = 0u; t < NT; ++t) {
                float s = acc[t][r];
                s = fma(w[t][0], a.x, s);
                s = fma(w[t][1], a.y, s);
                s = fma(w[t][2], a.z, s);
                s = fma(w[t][3], a.w, s);
                s = fma(w[t][4], b.x, s);
                s = fma(w[t][5], b.y, s);
                s = fma(w[t][6], b.z, s);
                s = fma(w[t][7], b.w, s);
                acc[t][r] = s;
            }
        }
    }
}

// Packed codes: one simdgroup, NT consecutive 16-row tiles [nt, nt + NT), tiles [kt0, kt1) (NT = 1: 2 k-tiles in
// flight per step). Result after the xor-16 fold: lanes 0..15 hold rows 0..15 of each tile.
template <int CT, uint RT, uint NT>
static inline void dyn_fitq_p6v_packed_sg(device const uint* streams, uint K, uint nt, uint kt0, uint kt1,
                                          thread const dyn_p6v_xptr* xrow, uint R, uint lane,
                                          thread float (&acc)[NT][RT]) {
    const float c = fitq_centre<CT>();
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint kh = lane >> 4;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0u; t < NT; ++t) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            acc[t][r] = 0.0f;
        }
    }
    uint kt = kt0;
    if constexpr (NT == 1u) {
        for (; kt + 1u < kt1; kt += 2u) {
            const uint2 v0[1] = {dyn_fitq_p6v_fetch<CT>(streams, K, nt, kt, m, lane)};
            const uint2 v1[1] = {dyn_fitq_p6v_fetch<CT>(streams, K, nt, kt + 1u, m, lane)};
            dyn_fitq_p6v_fma8<RT, 1u>(v0, c, xrow, kt * 16u + 8u * kh, R, acc);
            dyn_fitq_p6v_fma8<RT, 1u>(v1, c, xrow, kt * 16u + 16u + 8u * kh, R, acc);
        }
    }
    for (; kt < kt1; ++kt) {
        uint2 v[NT];
        _Pragma("clang loop unroll(full)")
        for (uint t = 0u; t < NT; ++t) {
            v[t] = dyn_fitq_p6v_fetch<CT>(streams, K, nt + t, kt, m, lane);
        }
        dyn_fitq_p6v_fma8<RT, NT>(v, c, xrow, kt * 16u + 8u * kh, R, acc);
    }
    _Pragma("clang loop unroll(full)")
    for (uint t = 0u; t < NT; ++t) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            acc[t][r] += simd_shuffle_xor(acc[t][r], ushort(16));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// plain8: one simdgroup, 16 consecutive rows [row0, row0 + 16), 16-byte chunks [c0, c1) of K. Lane = slot * 8 + li:
// slot (0..3) owns rows row0 + 4 * slot + nr (nr = 0..3), li strides the chunks (c0 + li, +8, ...). Per (row, chunk):
//   p4 = fma(v_3, x_3, fma(v_2, x_2, fma(v_1, x_1, v_0 * x_0)))  (float4, v = u8 - 128 exact),
//   acc += (p4.x + p4.y) + (p4.z + p4.w)          (chunks ascending per lane)
// then the fixed xor tree over the 8 lanes of the slot (strides 1, 2, 4). Rows >= N read nothing (results unused).
// ---------------------------------------------------------------------------------------------------------
template <uint RT>
static inline void dyn_fitq_p6v_plain8_sg(device const uchar* u8, uint N, uint K, uint row0, uint c0, uint c1,
                                          thread const dyn_p6v_xptr* xrow, uint R, uint lane,
                                          thread float (&acc)[4][RT]) {
    const uint slot = lane >> 3;
    const uint li = lane & 7u;
    const uint nb = row0 + 4u * slot;
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < 4u; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            acc[nr][r] = 0.0f;
        }
    }
    device const uchar* wrow[4];
    bool ok[4];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < 4u; ++nr) {
        ok[nr] = (nb + nr) < N;
        wrow[nr] = u8 + ulong(ok[nr] ? nb + nr : 0u) * ulong(K);
    }
    for (uint c = c0 + li; c < c1; c += 8u) {
        half4 h[4][4];
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < 4u; ++nr) {
            const uint4 wv = ok[nr] ? *reinterpret_cast<device const uint4*>(wrow[nr] + ulong(c) * 16ul) : uint4(0u);
            h[nr][0] = half4(as_type<char4>(wv.x ^ 0x80808080u));
            h[nr][1] = half4(as_type<char4>(wv.y ^ 0x80808080u));
            h[nr][2] = half4(as_type<char4>(wv.z ^ 0x80808080u));
            h[nr][3] = half4(as_type<char4>(wv.w ^ 0x80808080u));
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            if (RT <= 2u || r < R) {
                device const float4* xp = reinterpret_cast<device const float4*>(xrow[r] + c * 16u);
                const float4 a0 = xp[0];
                const float4 a1 = xp[1];
                const float4 a2 = xp[2];
                const float4 a3 = xp[3];
                _Pragma("clang loop unroll(full)")
                for (uint nr = 0u; nr < 4u; ++nr) {
                    float4 p4 = float4(h[nr][0]) * a0;
                    p4 = fma(float4(h[nr][1]), a1, p4);
                    p4 = fma(float4(h[nr][2]), a2, p4);
                    p4 = fma(float4(h[nr][3]), a3, p4);
                    acc[nr][r] += (p4.x + p4.y) + (p4.z + p4.w);
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < 4u; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            float v = acc[nr][r];
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            acc[nr][r] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// rot_out = 128 epilogue of one staged row (one simdgroup): Ĥ_128 -> σ_out -> Store | Residual | FP32 | HcWrite.
// ---------------------------------------------------------------------------------------------------------
static inline void dyn_fitq_p6v_store_row(threadgroup const float* row, device const uint* out_signs, device void* y,
                                          device ushort* hc_x, device const ushort* hc_inj,
                                          constant DynFitqP6vParams& p, uint r, uint n0, uint lane) {
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = row[4u * lane + i];
    }
    dyn_wht_sg<128u, true>(v, lane);
    const uint sb = dyn_wht_lane_sign_bits<128u>(out_signs, n0, lane);
    const uint nl = n0 + 4u * lane;
    float o[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        o[i] = dyn_sign_apply(v[i], (sb >> i) & 1u);
    }
    if ((p.flags & DYN_P6V_OUT_F32) != 0u) {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(y) + ulong(r) * ulong(p.y_stride) + nl) =
            float4(o[0], o[1], o[2], o[3]);
        return;
    }
    device ushort* yb = reinterpret_cast<device ushort*>(y) + ulong(r) * ulong(p.y_stride) + nl;
    if ((p.flags & DYN_P6V_RESIDUAL) != 0u) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            yb[i] = dyn_f2bf(dyn_bf2f(yb[i]) + dyn_rA(o[i]));
        }
        return;
    }
    ushort ob[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        ob[i] = dyn_f2bf(o[i]);
        yb[i] = ob[i];
    }
    if ((p.flags & DYN_P6V_HCWRITE) != 0u) {
        for (uint s = 0u; s < p.hc_count; ++s) {
            const float inj = dyn_bf2f(hc_inj[ulong(r) * ulong(p.inj_stride) + s]);
            device ushort* hx = hc_x + ulong(r) * ulong(p.hc_x_stride) + ulong(s) * ulong(p.N) + nl;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0u; i < 4u; ++i) {
                hx[i] = dyn_f2bf(dyn_bf2f(hx[i]) + dyn_rA(dyn_bf2f(ob[i]) * inj));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// rot_out = 128 GEMV (every code). Grid (N / 128, S) x (256 * KI) threads; threadgroup(0) red = KI * RT * 128 FP32.
// ---------------------------------------------------------------------------------------------------------
template <int CT, uint RT>
static inline void dyn_fitq_p6v_gemv_impl(device const uint* streams, device const ushort* s_row,
                                          device const uint* out_signs, device const float* x, device void* y,
                                          device ushort* hc_x, device const ushort* hc_inj,
                                          coherent(device) device float* part, device atomic_uint* ctr,
                                          constant DynFitqP6vParams& p, threadgroup float* red,
                                          threadgroup uint* flag, uint2 tg, uint tid, uint sg, uint lane) {
    const uint N = p.N;
    const uint K = p.K;
    const uint R = clamp(p.R, 1u, RT);
    const uint S = p.split_k;
    const uint KI = p.ksplit;
    // Packed R >= 3 kernels give each simdgroup NT = 2 row tiles (x' loads shared by both) => 4 x KI simdgroups.
    constexpr uint NT = (!FitqTraits<CT>::PLAIN && RT >= 4u) ? 2u : 1u;
    constexpr uint SGK = 8u / NT;  // simdgroups per K slice
    const uint NSG = SGK * KI;
    const uint nb = tg.x;
    const uint n0 = nb * 128u;
    const uint rt = (sg % SGK) * NT;  // first row tile of this simdgroup
    const uint ki = sg / SGK;
    const uint slice = tg.y * KI + ki;  // K slice index, 0 .. S * KI - 1
    dyn_p6v_xptr xrow[RT];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        xrow[r] = x + ulong(min(r, R - 1u)) * ulong(p.x_stride);
    }
    if constexpr (FitqTraits<CT>::PLAIN) {
        const uint cps = (K / 16u) / (S * KI);
        float acc[4][RT];
        dyn_fitq_p6v_plain8_sg<RT>(reinterpret_cast<device const uchar*>(streams), N, K, n0 + rt * 16u, slice * cps,
                                   slice * cps + cps, xrow, R, lane, acc);
        if ((lane & 7u) == 0u) {
            const uint rl = rt * 16u + 4u * (lane >> 3);
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < 4u; ++nr) {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < RT; ++r) {
                    if (RT <= 2u || r < R) {
                        red[(ki * RT + r) * 128u + rl + nr] = acc[nr][r];
                    }
                }
            }
        }
    } else {
        const uint kts = (K / 16u) / (S * KI);
        float acc[NT][RT];
        dyn_fitq_p6v_packed_sg<CT, RT, NT>(streams, K, nb * 8u + rt, slice * kts, slice * kts + kts, xrow, R, lane,
                                           acc);
        if (lane < 16u) {
            _Pragma("clang loop unroll(full)")
            for (uint t = 0u; t < NT; ++t) {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < RT; ++r) {
                    if (RT <= 2u || r < R) {
                        red[(ki * RT + r) * 128u + (rt + t) * 16u + lane] = acc[t][r];
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint NTH = 32u * NSG;  // threads per threadgroup
    // Slice combine (ascending ki) -> y~ (S == 1) or this split's partial (S > 1). Element e = (r, i) is owned by
    // one thread, so the in-place write of red[r][i] never races a read of another element.
    for (uint e = tid; e < R * 128u; e += NTH) {
        const uint r = e >> 7;
        const uint i = e & 127u;
        float v = red[r * 128u + i];
        for (uint q = 1u; q < KI; ++q) {
            v += red[(q * RT + r) * 128u + i];
        }
        if (S == 1u) {
            red[r * 128u + i] = (v * p.unit) * fitq_f16(s_row[n0 + i]);
        } else {
            part[((ulong(nb) * ulong(S) + ulong(tg.y)) * 8ul + ulong(r)) * 128ul + ulong(i)] = v;
        }
    }
    if (S > 1u) {
        if (!dyn_fitq_p6v_last_tg(ctr + nb, S, tid, flag)) {
            return;
        }
        for (uint e = tid; e < R * 128u; e += NTH) {
            const uint r = e >> 7;
            const uint i = e & 127u;
            float v = part[((ulong(nb) * ulong(S)) * 8ul + ulong(r)) * 128ul + ulong(i)];
            for (uint s = 1u; s < S; ++s) {
                v += part[((ulong(nb) * ulong(S) + ulong(s)) * 8ul + ulong(r)) * 128ul + ulong(i)];
            }
            red[r * 128u + i] = (v * p.unit) * fitq_f16(s_row[n0 + i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < R; r += NSG) {  // simdgroup-uniform
        dyn_fitq_p6v_store_row(red + r * 128u, out_signs, y, hc_x, hc_inj, p, r, n0, lane);
    }
}

#define DYN_FITQ_P6V_GEMV_KERNEL(SUF, CT, RT)                                                                      \
    kernel void dyn_fitq_gemv_p6v_##SUF##_r##RT(                                                                     \
        device const uint* streams [[buffer(0)]], device const ushort* s_row [[buffer(1)]],                         \
        device const uint* out_signs [[buffer(2)]], device const float* x [[buffer(3)]], device void* y [[buffer(4)]], \
        device ushort* hc_x [[buffer(5)]], device const ushort* hc_inj [[buffer(6)]],                               \
        coherent(device) device float* part [[buffer(7)]], device atomic_uint* ctr [[buffer(8)]],                   \
        constant DynFitqP6vParams& p [[buffer(9)]], threadgroup float* red [[threadgroup(0)]],                      \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                      \
        threadgroup uint flag;                                                                                       \
        dyn_fitq_p6v_gemv_impl<CT, RT>(streams, s_row, out_signs, x, y, hc_x, hc_inj, part, ctr, p, red, &flag, tg,  \
                                       tid, sg, lane);                                                               \
    }

#define DYN_FITQ_P6V_GEMV_CODE(SUF, CT)      \
    DYN_FITQ_P6V_GEMV_KERNEL(SUF, CT, 1)     \
    DYN_FITQ_P6V_GEMV_KERNEL(SUF, CT, 2)     \
    DYN_FITQ_P6V_GEMV_KERNEL(SUF, CT, 4)     \
    DYN_FITQ_P6V_GEMV_KERNEL(SUF, CT, 8)

DYN_FITQ_P6V_GEMV_CODE(t2, DYN_FITQ_CT_T2)
DYN_FITQ_P6V_GEMV_CODE(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_P6V_GEMV_CODE(t3, DYN_FITQ_CT_T3)
DYN_FITQ_P6V_GEMV_CODE(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_P6V_GEMV_CODE(t4, DYN_FITQ_CT_T4)
DYN_FITQ_P6V_GEMV_CODE(t5, DYN_FITQ_CT_T5)
DYN_FITQ_P6V_GEMV_CODE(t6, DYN_FITQ_CT_T6)
DYN_FITQ_P6V_GEMV_CODE(plain8, DYN_FITQ_CT_PLAIN8)

// ---------------------------------------------------------------------------------------------------------
// plain8 rot_out = 1 head: 8 simdgroups x 16 rows = 128 vocab rows per threadgroup, full K per simdgroup.
// The logit of (r, n) is `(acc * unit) * f16(s_row[n])` in BOTH kernels below (one shared inline).
// ---------------------------------------------------------------------------------------------------------
template <uint RT, bool ARGMAX>
static inline void dyn_fitq_p6v_head_impl(device const uchar* u8, device const ushort* s_row, device const float* x,
                                          device float* logits, coherent(device) device float* blk_val,
                                          coherent(device) device uint* blk_id, device atomic_uint* ctr,
                                          device int* out_id, device float* out_val, constant DynFitqP6vParams& p,
                                          threadgroup float* tv, threadgroup uint* ti, threadgroup uint* flag,
                                          uint tg, uint tid, uint sg, uint lane) {
    const uint N = p.N;
    const uint R = clamp(p.R, 1u, RT);
    dyn_p6v_xptr xrow[RT];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < RT; ++r) {
        xrow[r] = x + ulong(min(r, R - 1u)) * ulong(p.x_stride);
    }
    const uint row0 = tg * 128u + sg * 16u;
    float acc[4][RT];
    dyn_fitq_p6v_plain8_sg<RT>(u8, N, p.K, row0, 0u, p.K / 16u, xrow, R, lane, acc);
    const uint li = lane & 7u;
    const uint nb = row0 + 4u * (lane >> 3);
    float sr[4];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < 4u; ++nr) {
        sr[nr] = (li == 0u && nb + nr < N) ? fitq_f16(s_row[nb + nr]) : 0.0f;
    }
    if constexpr (!ARGMAX) {
        if (li == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < 4u; ++nr) {
                if (nb + nr < N) {
                    _Pragma("clang loop unroll(full)")
                    for (uint r = 0u; r < RT; ++r) {
                        if (RT <= 2u || r < R) {
                            logits[ulong(r) * ulong(p.y_stride) + nb + nr] = (acc[nr][r] * p.unit) * sr[nr];
                        }
                    }
                }
            }
        }
        return;
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RT; ++r) {
            if (RT <= 2u || r < R) {
                float bv = as_type<float>(0x7FC00000u);
                uint bi = 0xFFFFFFFFu;
                if (li == 0u) {
                    _Pragma("clang loop unroll(full)")
                    for (uint nr = 0u; nr < 4u; ++nr) {
                        if (nb + nr < N) {
                            const float o = (acc[nr][r] * p.unit) * sr[nr];
                            if (dyn_fitq_p6v_better(o, nb + nr, bv, bi)) {
                                bv = o;
                                bi = nb + nr;
                            }
                        }
                    }
                }
                for (uint off = 16u; off >= 8u; off >>= 1) {  // slot leaders: lanes 0, 8, 16, 24
                    const float ov = simd_shuffle_xor(bv, ushort(off));
                    const uint oi = simd_shuffle_xor(bi, ushort(off));
                    if (dyn_fitq_p6v_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0u) {
                    tv[sg * 8u + r] = bv;
                    ti[sg * 8u + r] = bi;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < R) {
            float wv = tv[tid];
            uint wi = ti[tid];
            for (uint s = 1u; s < 8u; ++s) {
                const float ov = tv[s * 8u + tid];
                const uint oi = ti[s * 8u + tid];
                if (dyn_fitq_p6v_better(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            blk_val[ulong(tid) * ulong(p.n_blocks) + tg] = wv;
            blk_id[ulong(tid) * ulong(p.n_blocks) + tg] = wi;
        }
        if (!dyn_fitq_p6v_last_tg(ctr, p.n_blocks, tid, flag)) {
            return;
        }
        if (sg < R) {
            float bv = as_type<float>(0x7FC00000u);
            uint bi = 0xFFFFFFFFu;
            for (uint b = lane; b < p.n_blocks; b += 32u) {
                const float ov = blk_val[ulong(sg) * ulong(p.n_blocks) + b];
                const uint oi = blk_id[ulong(sg) * ulong(p.n_blocks) + b];
                if (dyn_fitq_p6v_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            for (uint off = 16u; off >= 1u; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, ushort(off));
                const uint oi = simd_shuffle_xor(bi, ushort(off));
                if (dyn_fitq_p6v_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                out_id[sg] = int(bi);
                out_val[sg] = bv;
            }
        }
    }
}

#define DYN_FITQ_P6V_HEAD_SIG                                                                                      \
    device const uchar* u8 [[buffer(0)]], device const ushort* s_row [[buffer(1)]],                                 \
        device const float* x [[buffer(2)]], device float* logits [[buffer(3)]],                                    \
        coherent(device) device float* blk_val [[buffer(4)]], coherent(device) device uint* blk_id [[buffer(5)]],   \
        device atomic_uint* ctr [[buffer(6)]], device int* out_id [[buffer(7)]], device float* out_val [[buffer(8)]], \
        constant DynFitqP6vParams& p [[buffer(9)]], uint tg [[threadgroup_position_in_grid]],                       \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                       \
        uint lane [[thread_index_in_simdgroup]]

#define DYN_FITQ_P6V_HEAD_KERNELS(RT)                                                                              \
    kernel void dyn_fitq_gemv_ro1_plain8_p6v_r##RT(DYN_FITQ_P6V_HEAD_SIG) {                                         \
        threadgroup float tv[64];                                                                                    \
        threadgroup uint ti[64];                                                                                     \
        threadgroup uint flag;                                                                                       \
        dyn_fitq_p6v_head_impl<RT, false>(u8, s_row, x, logits, blk_val, blk_id, ctr, out_id, out_val, p, tv, ti,   \
                                          &flag, tg, tid, sg, lane);                                                 \
    }                                                                                                                \
    kernel void dyn_fitq_lm_head_argmax_plain8_p6v_r##RT(DYN_FITQ_P6V_HEAD_SIG) {                                   \
        threadgroup float tv[64];                                                                                    \
        threadgroup uint ti[64];                                                                                     \
        threadgroup uint flag;                                                                                       \
        dyn_fitq_p6v_head_impl<RT, true>(u8, s_row, x, logits, blk_val, blk_id, ctr, out_id, out_val, p, tv, ti,    \
                                         &flag, tg, tid, sg, lane);                                                  \
    }

DYN_FITQ_P6V_HEAD_KERNELS(1)
DYN_FITQ_P6V_HEAD_KERNELS(2)
DYN_FITQ_P6V_HEAD_KERNELS(4)
DYN_FITQ_P6V_HEAD_KERNELS(8)

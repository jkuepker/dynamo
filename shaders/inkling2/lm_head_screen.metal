// shaders/lm_head_screen.metal — Rigorous Exact FP8 `HeadScreen` (Cauchy-Schwarz + Higham Lemma 3.1)
//
// Compiled with `-std=metal4.0 -O3 -ffast-math` per CMakeLists.txt; all bound arithmetic and
// NaN/Inf/+-0 comparisons use explicit `#pragma clang fp` + integer IEEE-754 bit ordering so
// `-ffast-math` (`-ffinite-math-only`) NEVER alters a single candidate or argmax tie-break!
//
// 3-Stage Zero-Host-Sync Pipeline (greedy 1-row steps ONLY, C_cap = 64):
//   Stage 1: `screen_fp8_gemv_f32`    — Fast TG-cached `h` x `screen_fp8 [V, D]` -> `a [V]` F32
//   Stage 2: `head_screen_candidates` — Exact `hn` bound + Pass 1 `L = max lo_n` + Pass 2 ascending `cand`
//   Stage 3a:`lm_head_{bf16,p12}_m1`  — Exact candidate gather (or full V fallback) in `dense_proj.metal`
//   Stage 3b:`screen_argmax_f32`      — Exact lowest-ID argmax writing `out_token_id` & `out_max_logit`

#include "ink_common.h"

struct ScreenGemvParams {
    uint vocab_size;    // 200058
    uint hidden_size;   // 2304
    uint flags;         // bit0: x_aligned16, bit1: scale_per_row
    uint pad;
};

struct HeadScreenParams {
    uint vocab_size;    // 200058
    uint hidden_size;   // 2304
    uint cand_cap;      // 64
    uint flags;         // bit0: write_max_logit
};

constant constexpr float SC_WIDEN     = 9.5367431640625e-7f;       // 2^-20
constant constexpr float SC_HN_MARGIN = 1.00048828125f;            // 1 + 2^-11
constant constexpr float SC_HN_FLOOR  = 8.881784197001252e-16f;    // 2^-50
constant constexpr float SC_T_ABS     = 1.262177448353619e-29f;    // 2^-96
constant constexpr float SC_M_MAX     = 1.2379400392853803e27f;    // 2^90
constant constexpr int   SC_NONFINITE = 0x7FFFFFFF;

// Total IEEE-754 order key on non-NaN floats (canonicalizes -0.0f == +0.0f; immune to -ffast-math!).
inline uint ieee_order_key(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u; // both +0.0f and -0.0f -> 0x80000000u
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline bool sc_argmax_better(float x, uint ix, float bv, uint bi) {
    if (ix == 0xFFFFFFFFu || ink_isnan(x)) return false;
    if (bi == 0xFFFFFFFFu || ink_isnan(bv)) return true;
    const uint kx = ieee_order_key(x);
    const uint kb = ieee_order_key(bv);
    return (kx > kb) || (kx == kb && ix < bi);
}

// ============================================================================
// Stage 1: TG-Cached (`s_h[288]`, 4.5 KiB -> 32/32 SGs/core!) 256B-Coalesced `uint4` FP8 Screen GEMV
//          8 simdgroups (256 threads), 16 lanes/row * 16B `uint4` = 256B/row,
//          2 rows/half-SG -> 4 rows/SG = 32 rows/TG (`6,252` TGs, 0 L1D contention w/ `screen_fp8`!).
// ============================================================================
inline void sc_fp8_unpack8_f4(uint2 vw, thread float4& w0, thread float4& w1) {
    const float2 a0 = mx_e4m3_x2(vw.x & 0x00FF00FFu);
    const float2 b0 = mx_e4m3_x2((vw.x >> 8) & 0x00FF00FFu);
    const float2 a1 = mx_e4m3_x2(vw.y & 0x00FF00FFu);
    const float2 b1 = mx_e4m3_x2((vw.y >> 8) & 0x00FF00FFu);
    w0 = float4(a0.x, b0.x, a0.y, b0.y);
    w1 = float4(a1.x, b1.x, a1.y, b1.y);
}

inline void sc_bf_unpack8_f4(uint4 xq, thread float4& a0, thread float4& a1) {
    const float2 p0 = float2(as_type<bfloat2>(xq.x));
    const float2 p1 = float2(as_type<bfloat2>(xq.y));
    const float2 p2 = float2(as_type<bfloat2>(xq.z));
    const float2 p3 = float2(as_type<bfloat2>(xq.w));
    a0 = float4(p0.x, p0.y, p1.x, p1.y);
    a1 = float4(p2.x, p2.y, p3.x, p3.y);
}

kernel void screen_fp8_gemv_f32(device const ushort*      h_bf16 [[buffer(0)]],
                                device const uchar*       q_fp8  [[buffer(1)]],
                                device const float*       scales [[buffer(2)]],
                                device uint*              a_bits [[buffer(3)]],
                                constant ScreenGemvParams& p     [[buffer(4)]],
                                uint  tg   [[threadgroup_position_in_grid]],
                                uint  tid  [[thread_index_in_threadgroup]],
                                uint  sg   [[simdgroup_index_in_threadgroup]],
                                uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_h[288]; // 4.5 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core (100% occupancy)!

    const uint V = p.vocab_size;
    const uint D = p.hidden_size;
    const bool x_a16         = (p.flags & 1u) != 0u;
    const bool scale_per_row = (p.flags & 2u) != 0u;
    const bool w_a16         = (p.flags & 4u) != 0u;

    if (D <= 2304u) {
        const uint k8 = D / 8u;
        for (uint i = tid; i < k8; i += 256u) {
            s_h[i] = bf_load8(h_bf16 + i * 8u, x_a16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint LG = 16u;
    constexpr int  RS = 2; // 2 rows per 16-lane half-SG -> 4 rows/SG -> 32 rows/TG!
    const uint half_sg = lane / LG;
    const uint li      = lane % LG;
    const uint nb      = (tg * 16u + sg * 2u + half_sg) * uint(RS);
    if (nb >= V) return;

    device const uchar* wr[RS];
    float sc[RS];
    uint  nan_m[RS];
    float acc[RS];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < RS; ++r) {
        const uint n = min(nb + uint(r), V - 1u);
        wr[r]    = q_fp8 + ulong(n) * D;
        sc[r]    = scales[scale_per_row ? n : 0u] * 256.0f;
        nan_m[r] = 0u;
        acc[r]   = 0.0f;
    }

    const uint k16 = D / 16u;
    const bool wa  = w_a16 && ((D & 15u) == 0u);

    for (uint c = li; c < k16; c += LG) {
        const uint4 x0 = (D <= 2304u) ? s_h[2u * c + 0u] : bf_load8(h_bf16 + c * 16u,      x_a16);
        const uint4 x1 = (D <= 2304u) ? s_h[2u * c + 1u] : bf_load8(h_bf16 + c * 16u + 8u, x_a16);
        float4 xa0, xa1, xb0, xb1;
        sc_bf_unpack8_f4(x0, xa0, xa1);
        sc_bf_unpack8_f4(x1, xb0, xb1);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RS; ++r) {
            device const uchar* wp = wr[r] + ulong(c) * 16ul;
            uint4 qv;
            if (wa) {
                qv = *(device const uint4*)wp;
            } else {
                const uint2 p0 = uint2(*(device const packed_uint2*)wp);
                const uint2 p1 = uint2(*(device const packed_uint2*)(wp + 8u));
                qv = uint4(p0.x, p0.y, p1.x, p1.y);
            }
            nan_m[r] |= fp8_word_nan_mask(qv.x) | fp8_word_nan_mask(qv.y)
                      | fp8_word_nan_mask(qv.z) | fp8_word_nan_mask(qv.w);
            float4 w0, w1, w2, w3;
            sc_fp8_unpack8_f4(qv.xy, w0, w1);
            sc_fp8_unpack8_f4(qv.zw, w2, w3);
            float4 pv = w0 * xa0;
            pv = fma(w1, xa1, pv);
            pv = fma(w2, xb0, pv);
            pv = fma(w3, xb1, pv);
            acc[r] += (pv.x + pv.y) + (pv.z + pv.w);
        }
    }
    if (((D & 8u) != 0u) && (li == 0u)) {
        const uint col = k16 * 16u;
        float4 xa0, xa1;
        sc_bf_unpack8_f4(bf_load8(h_bf16 + col, x_a16), xa0, xa1);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RS; ++r) {
            const uint2 w2u = uint2(*(device const packed_uint2*)(wr[r] + col));
            nan_m[r] |= fp8_word_nan_mask(w2u.x) | fp8_word_nan_mask(w2u.y);
            float4 w0, w1;
            sc_fp8_unpack8_f4(w2u, w0, w1);
            float4 pv = fma(w1, xa1, w0 * xa0);
            acc[r] += (pv.x + pv.y) + (pv.z + pv.w);
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < RS; ++r) {
        float s = acc[r];
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 8);
        uint nm = nan_m[r] & 0x80808080u;
        nm |= simd_shuffle_xor(nm, 1);
        nm |= simd_shuffle_xor(nm, 2);
        nm |= simd_shuffle_xor(nm, 4);
        nm |= simd_shuffle_xor(nm, 8);
        if (li == 0u && (nb + uint(r)) < V) {
            const float out_v = s * sc[r];
            a_bits[nb + uint(r)] = (nm != 0u || !ink_isfinite(sc[r])) ? 0x7FC00000u : as_type<uint>(out_v);
        }
    }
}

// ============================================================================
// Stage 2: Exact Multi-Core Cauchy-Schwarz + Higham Bound Screening
//   - `head_screen_pass1`  (64 TGs across all 40 GPU cores: computes `hn` + `lmax_key[64]`, `bad[64]`)
//   - `head_screen_pass2`  (64 TGs across all 40 GPU cores: collects ascending candidates per chunk)
//   - `head_screen_compact`(1 TG: merges ascending `cand[0..C-1]`, `cnt[0]`, + Stage-3a `IndirectGridArgs`!)
//   (`head_screen_candidates` single-TG reference entrypoint is also preserved.)
// ============================================================================
#pragma clang fp contract(off) reassociate(off)

inline float2 sc_lohi_exact(float a, float hn, float b) {
    const float m  = fma(hn, b, fabs(a));
    const float lo = fma(-SC_WIDEN, m, fma(-hn, b, a)) - SC_T_ABS;
    const float hi = fma(SC_WIDEN,  m, fma(hn,  b, a)) + SC_T_ABS;
    return float2(lo, hi);
}

inline uint sc_compute_hn_sg0(device const ushort* h_bf16, uint D, uint lane) {
    float q = 0.0f;
    uint h_bad = 0u;
    for (uint k = lane; k < D; k += 32u) {
        const float x = bf2f(h_bf16[k]);
        h_bad |= ink_isfinite(x) ? 0u : 1u;
        q = fma(x, x, q);
    }
    q = q + simd_shuffle_xor(q, 16);
    q = q + simd_shuffle_xor(q, 8);
    q = q + simd_shuffle_xor(q, 4);
    q = q + simd_shuffle_xor(q, 2);
    q = q + simd_shuffle_xor(q, 1);
    h_bad = simd_max(h_bad);
    const float hn_v = fma(precise::sqrt(q), SC_HN_MARGIN, SC_HN_FLOOR);
    return (h_bad != 0u || !ink_isfinite(hn_v)) ? 0x7FC00000u : as_type<uint>(hn_v);
}

constant constexpr uint SC_GRID_TGS = 64u;
// Workspace layout in `ws_u32`:
//   [0..63]     : tg_lkey[64]
//   [64..127]   : tg_bad[64]
//   [128]       : hn_bits
//   [192..255]  : tg_cnt[64]
//   [256..4351] : tg_cands[64 * 64]

kernel void head_screen_pass1(device const uint*        a_bits [[buffer(0)]],
                              device const ushort*      h_bf16 [[buffer(1)]],
                              device const uint*        b_bits [[buffer(2)]],
                              device uint*              ws_u32 [[buffer(3)]],
                              constant HeadScreenParams& p     [[buffer(4)]],
                              uint g    [[threadgroup_position_in_grid]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint tgs  [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup uint s_hn[1];
    threadgroup uint s_lkey[8];
    threadgroup uint s_bad[8];

    const uint V = p.vocab_size;
    const uint D = p.hidden_size;

    if (sg == 0u) {
        const uint hnu = sc_compute_hn_sg0(h_bf16, D, lane);
        if (lane == 0u) {
            s_hn[0] = hnu;
            if (g == 0u) ws_u32[128u] = hnu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint  hn_u = s_hn[0];
    const float hn   = as_type<float>(hn_u);
    uint bad = ((hn_u & 0x7F800000u) == 0x7F800000u || V == 0u) ? 1u : 0u;

    const uint blk = (V + SC_GRID_TGS - 1u) / SC_GRID_TGS;
    const uint g0  = min(g * blk, V);
    const uint g1  = min(g0 + blk, V);

    uint lmax_key = 0u;
    for (uint n = g0 + tid; n < g1; n += tgs) {
        const uint au = a_bits[n];
        const uint bu = b_bits[n];
        const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x80000000u) == 0u);
        if (!ok_ab) { bad = 1u; continue; }
        const float an = as_type<float>(au);
        const float bn = as_type<float>(bu);
        const float mn = fma(hn, bn, fabs(an));
        if (!ink_isfinite(mn) || !(mn <= SC_M_MAX)) { bad = 1u; continue; }
        const float lo = sc_lohi_exact(an, hn, bn).x;
        if (!ink_isfinite(lo)) { bad = 1u; continue; }
        lmax_key = max(lmax_key, ieee_order_key(lo));
    }

    lmax_key = simd_max(lmax_key);
    bad      = simd_max(bad);
    if (lane == 0u) {
        s_lkey[sg] = lmax_key;
        s_bad[sg]  = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint lk = 0u, bd = 0u;
        for (uint j = 0u; j < nsg; ++j) { lk = max(lk, s_lkey[j]); bd |= s_bad[j]; }
        ws_u32[g]       = lk;
        ws_u32[64u + g] = bd;
    }
}

kernel void head_screen_pass2(device const uint*        a_bits [[buffer(0)]],
                              device const uint*        b_bits [[buffer(1)]],
                              device uint*              ws_u32 [[buffer(2)]],
                              constant HeadScreenParams& p     [[buffer(3)]],
                              uint g    [[threadgroup_position_in_grid]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint tgs  [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup uint s_lkey[1];
    threadgroup uint s_bad[1];
    threadgroup uint s_cnt[8];

    if (sg == 0u) {
        uint lk = 0u, bd = 0u;
        for (uint i = lane; i < SC_GRID_TGS; i += 32u) {
            lk = max(lk, ws_u32[i]);
            bd |= ws_u32[64u + i];
        }
        lk = simd_max(lk);
        bd = simd_max(bd);
        if (lane == 0u) { s_lkey[0] = lk; s_bad[0] = bd; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_bad[0] != 0u || s_lkey[0] == 0u) {
        if (tid == 0u) ws_u32[192u + g] = 0xFFFFFFFFu;
        return;
    }

    const uint  V      = p.vocab_size;
    const uint  C      = min(p.cand_cap, 64u);
    const float hn     = as_type<float>(ws_u32[128u]);
    const uint  gk     = s_lkey[0];
    const uint  L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
    const float L      = as_type<float>(L_bits);

    const uint blk = (V + SC_GRID_TGS - 1u) / SC_GRID_TGS;
    const uint g0  = min(g * blk, V);
    const uint g1  = min(g0 + blk, V);
    const uint sub = ((g1 - g0) + tgs - 1u) / tgs;
    const uint n0  = min(g0 + tid * sub, g1);
    const uint n1  = min(n0 + sub, g1);

    uint mine = 0u;
    for (uint n = n0; n < n1; ++n) {
        const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
        if (hi >= L) ++mine;
    }

    const uint pre = simd_prefix_exclusive_sum(mine);
    const uint tot = simd_sum(mine);
    if (lane == 0u) s_cnt[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u, all = 0u;
    for (uint j = 0u; j < nsg; ++j) {
        if (j < sg) base += s_cnt[j];
        all += s_cnt[j];
    }

    device uint* dst = ws_u32 + 256u + g * 64u;
    uint pos = base + pre;
    if (mine != 0u && pos < C) {
        for (uint n = n0; n < n1 && pos < C; ++n) {
            const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
            if (hi >= L) dst[pos++] = n;
        }
    }
    if (tid == 0u) ws_u32[192u + g] = all;
}

kernel void head_screen_compact(device const uint*        ws_u32   [[buffer(0)]],
                                device int*               cand     [[buffer(1)]],
                                device int*               cnt      [[buffer(2)]],
                                device IndirectGridArgs*  ind_args [[buffer(3)]],
                                constant HeadScreenParams& p       [[buffer(4)]],
                                uint tid  [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (tid >= 32u) return;
    const uint V = p.vocab_size;
    const uint C = p.cand_cap;

    uint bad = 0u;
    for (uint g = lane; g < SC_GRID_TGS; g += 32u) {
        if (ws_u32[192u + g] == 0xFFFFFFFFu) bad = 1u;
    }
    bad = simd_max(bad);

    if (bad != 0u) {
        for (uint j = lane; j < C; j += 32u) cand[j] = -1;
        if (lane == 0u) {
            cnt[0] = SC_NONFINITE;
            ind_args[0] = IndirectGridArgs{(V + 7u) / 8u, 1u, 1u, 0u};
        }
        return;
    }

    if (lane == 0u) {
        uint total = 0u;
        uint out_p = 0u;
        for (uint g = 0u; g < SC_GRID_TGS; ++g) {
            const uint gc = ws_u32[192u + g];
            const uint take = (out_p < C) ? min(gc, C - out_p) : 0u;
            device const uint* src = ws_u32 + 256u + g * 64u;
            for (uint k = 0u; k < take; ++k) {
                cand[out_p++] = int(src[k]);
            }
            total += gc;
        }
        while (out_p < C) cand[out_p++] = -1;
        const int final_cnt = int(min(total, uint(SC_NONFINITE - 1)));
        cnt[0] = final_cnt;
        const bool fast = (final_cnt >= 1) && (uint(final_cnt) <= C);
        ind_args[0] = IndirectGridArgs{fast ? ((uint(final_cnt) + 7u) / 8u) : ((V + 7u) / 8u), 1u, 1u, 0u};
    }
}

inline bool sc_rt_last(device atomic_uint* ctr, uint n, uint tid, bool wrote_ws, threadgroup uint* flag) {
    (void)wrote_ws;
    return ink_moe_rt_last(ctr, n, tid, flag);
}

// Fused Stage 1 + Stage 2 Pass 1 (`screen_fp8_gemv_pass1`):
//   Streams `q_fp8 [V, D]` (RS=4 -> 64 rows/TG = 3,126 TGs, L1D `h_bf16`, 0 `s_h` barrier!)
//   AND computes exact `hn`, `lmax_key`, and `bad` directly into 64-slot `ws_u32[0..128]`
//   (which is self-reset to 0 by `head_screen_pass2_compact`'s final TG)!
#pragma clang fp contract(fast)
inline float sc_fp8_dot8_u2(uint2 w, uint4 x, thread uint& nan_mask) {
    nan_mask |= fp8_word_nan_mask(w.x) | fp8_word_nan_mask(w.y);
    const float2 a0 = mx_e4m3_x2(w.x & 0x00FF00FFu), b0 = mx_e4m3_x2((w.x >> 8) & 0x00FF00FFu);
    const float2 a1 = mx_e4m3_x2(w.y & 0x00FF00FFu), b1 = mx_e4m3_x2((w.y >> 8) & 0x00FF00FFu);
    float4 p0 = float4(a0.x, b0.x, a0.y, b0.y) * float4(bf_lo(x.x), bf_hi(x.x), bf_lo(x.y), bf_hi(x.y));
    p0 = fma(float4(a1.x, b1.x, a1.y, b1.y), float4(bf_lo(x.z), bf_hi(x.z), bf_lo(x.w), bf_hi(x.w)), p0);
    return (p0.x + p0.y) + (p0.z + p0.w);
}

inline void sc_fp8_gemv_rs4_sg32(device const ushort*      h_bf16,
                                 threadgroup const uint4*  s_h,
                                 device const uchar*       q_fp8,
                                 device const float*       scales,
                                 uint V, uint D, uint nb, uint lane,
                                 bool x_a16, bool scale_per_row, bool w_a16,
                                 thread uint (&out_bits)[4]) {
    if (nb >= V) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) out_bits[r] = 0u;
        return;
    }

    device const uchar* wr[4];
    float sc[4];
    uint  nm[4];
    float acc[4];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
        const uint n = min(nb + uint(r), V - 1u);
        wr[r]  = q_fp8 + ulong(n) * D;
        sc[r]  = scales[scale_per_row ? n : 0u] * 256.0f;
        nm[r]  = 0u;
        acc[r] = 0.0f;
    }

    const uint k8 = D >> 3;
    const bool wa = w_a16 && ((D & 7u) == 0u);

    for (uint c = lane; c < k8; c += 32u) {
        const uint4 xv = (D <= 2304u) ? s_h[c] : bf_load8(h_bf16 + c * 8u, x_a16);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) {
            device const uchar* wp = wr[r] + c * 8u;
            const uint2 wv = wa ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            acc[r] += sc_fp8_dot8_u2(wv, xv, nm[r]);
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
        const float s = simd_sum(acc[r]) * sc[r];
        const uint  m = simd_max(nm[r] & 0x80808080u);
        out_bits[r] = (m != 0u || !ink_isfinite(sc[r])) ? 0x7FC00000u : as_type<uint>(s);
    }
}
#pragma clang fp contract(off) reassociate(off)

kernel void screen_fp8_gemv_pass1(device const ushort*      h_bf16 [[buffer(0)]],
                                  device const uchar*       q_fp8  [[buffer(1)]],
                                  device const float*       scales [[buffer(2)]],
                                  device const uint*        b_bits [[buffer(3)]],
                                  device uint*              a_bits [[buffer(4)]],
                                  device uint*              ws_u32 [[buffer(5)]],
                                  constant ScreenGemvParams& p     [[buffer(6)]],
                                  uint  tg   [[threadgroup_position_in_grid]],
                                  uint  tid  [[thread_index_in_threadgroup]],
                                  uint  sg   [[simdgroup_index_in_threadgroup]],
                                  uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_h[288]; // 4.5 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core (100% occupancy, 6,252 TGs)!
    threadgroup uint  s_hn[1];
    threadgroup uint  s_lkey[8];
    threadgroup uint  s_bad[8];

    const uint V = p.vocab_size;
    const uint D = p.hidden_size;
    const bool x_a16         = (p.flags & 1u) != 0u;
    const bool scale_per_row = (p.flags & 2u) != 0u;
    const bool w_a16         = (p.flags & 4u) != 0u;

    if (D <= 2304u) {
        const uint k8 = D / 8u;
        for (uint i = tid; i < k8; i += 256u) {
            s_h[i] = bf_load8(h_bf16 + i * 8u, x_a16);
        }
    }
    if (sg == 0u) {
        const uint hnu = sc_compute_hn_sg0(h_bf16, D, lane);
        if (lane == 0u) {
            s_hn[0] = hnu;
            if (tg == 0u) ws_u32[128u] = hnu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = (tg * 8u + sg) * 4u;

    uint out_bits[4];
    sc_fp8_gemv_rs4_sg32(h_bf16, s_h, q_fp8, scales, V, D, nb, lane, x_a16, scale_per_row, w_a16, out_bits);

    const uint  hn_u = s_hn[0];
    const float hn   = as_type<float>(hn_u);
    uint bad      = ((hn_u & 0x7F800000u) == 0x7F800000u || V == 0u) ? 1u : 0u;
    uint lmax_key = 0u;

    if (lane == 0u && nb < V) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 4u; ++r) {
            const uint n = nb + r;
            if (n < V) {
                const uint au = out_bits[r];
                a_bits[n] = au;
                const uint bu = b_bits[n];
                const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                                && ((bu & 0x7F800000u) != 0x7F800000u)
                                && ((bu & 0x80000000u) == 0u);
                if (!ok_ab) {
                    bad = 1u;
                } else {
                    const float an = as_type<float>(au);
                    const float bn = as_type<float>(bu);
                    const float mn = fma(hn, bn, fabs(an));
                    if (!ink_isfinite(mn) || !(mn <= SC_M_MAX)) {
                        bad = 1u;
                    } else {
                        const float lo = sc_lohi_exact(an, hn, bn).x;
                        if (!ink_isfinite(lo)) bad = 1u;
                        else lmax_key = max(lmax_key, ieee_order_key(lo));
                    }
                }
            }
        }
    }

    lmax_key = simd_max(lmax_key);
    bad      = simd_max(bad);
    if (lane == 0u) {
        s_lkey[sg] = lmax_key;
        s_bad[sg]  = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint lk = 0u, bd = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            lk = max(lk, s_lkey[j]);
            bd |= s_bad[j];
        }
        const uint slot = tg & 63u;
        device atomic_uint* ws_lk = (device atomic_uint*)(ws_u32 + slot);
        if (lk > atomic_load_explicit(ws_lk, memory_order_relaxed)) {
            atomic_fetch_max_explicit(ws_lk, lk, memory_order_relaxed);
        }
        if (bd != 0u) {
            device atomic_uint* ws_bd = (device atomic_uint*)(ws_u32 + 64u + slot);
            atomic_fetch_or_explicit(ws_bd, bd, memory_order_relaxed);
        }
    }
}

// v0.13.0 Bit-Exact `[G0.4]` HeadScreen Pass 1 Variants:
// Hoists `bf_unpack` ONCE per `c` across all `RS` rows + hoisted `wa` + 1-step `uint2` weight prefetch
// + optional zero-`s_h` L1 broadcast (`USE_SH=false`) + `RS=2` vs `RS=4` (0-bit-diff guaranteed!).
#pragma clang fp contract(fast)
inline float sc_fp8_dot8_u2_f4(uint2 w, float4 x0, float4 x1, thread uint& nan_mask) {
    nan_mask |= fp8_word_nan_mask(w.x) | fp8_word_nan_mask(w.y);
    const float2 a0 = mx_e4m3_x2(w.x & 0x00FF00FFu), b0 = mx_e4m3_x2((w.x >> 8) & 0x00FF00FFu);
    const float2 a1 = mx_e4m3_x2(w.y & 0x00FF00FFu), b1 = mx_e4m3_x2((w.y >> 8) & 0x00FF00FFu);
    float4 p0 = float4(a0.x, b0.x, a0.y, b0.y) * x0;
    p0 = fma(float4(a1.x, b1.x, a1.y, b1.y), x1, p0);
    return (p0.x + p0.y) + (p0.z + p0.w);
}

template <int RS, bool USE_SH>
inline void sc_fp8_gemv_v013_sg32(device const ushort*     h_bf16,
                                  threadgroup const uint4* s_h,
                                  device const uchar*      q_fp8,
                                  device const float*      scales,
                                  uint V, uint D, uint nb, uint lane,
                                  bool x_a16, bool scale_per_row, bool w_a16,
                                  thread uint (&out_bits)[RS]) {
    if (nb >= V) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RS; ++r) out_bits[r] = 0u;
        return;
    }
    device const uchar* wr[RS];
    float sc[RS], acc[RS];
    uint  nm[RS];
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < RS; ++r) {
        const uint n = min(nb + uint(r), V - 1u);
        wr[r]  = q_fp8 + ulong(n) * D;
        sc[r]  = scales[scale_per_row ? n : 0u] * 256.0f;
        nm[r]  = 0u;
        acc[r] = 0.0f;
    }

    const uint k8 = D >> 3;
    const bool wa = w_a16 && ((D & 7u) == 0u);
    const bool use_sh_now = USE_SH && (D <= 2304u);

    if (wa && lane < k8) {
        uint2 w_cur[RS];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RS; ++r) w_cur[r] = *(device const uint2*)(wr[r] + lane * 8u);
        if (use_sh_now) {
            for (uint c = lane; c < k8; c += 32u) {
                uint2 wv[RS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) wv[r] = w_cur[r];
                if (c + 32u < k8) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < RS; ++r) w_cur[r] = *(device const uint2*)(wr[r] + (c + 32u) * 8u);
                }
                const uint4 xv = s_h[c];
                const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) acc[r] += sc_fp8_dot8_u2_f4(wv[r], x0, x1, nm[r]);
            }
        } else if (x_a16) {
            device const uint4* h4 = (device const uint4*)h_bf16;
            for (uint c = lane; c < k8; c += 32u) {
                uint2 wv[RS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) wv[r] = w_cur[r];
                if (c + 32u < k8) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < RS; ++r) w_cur[r] = *(device const uint2*)(wr[r] + (c + 32u) * 8u);
                }
                const uint4 xv = h4[c];
                const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) acc[r] += sc_fp8_dot8_u2_f4(wv[r], x0, x1, nm[r]);
            }
        } else {
            for (uint c = lane; c < k8; c += 32u) {
                uint2 wv[RS];
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) wv[r] = w_cur[r];
                if (c + 32u < k8) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < RS; ++r) w_cur[r] = *(device const uint2*)(wr[r] + (c + 32u) * 8u);
                }
                const uint4 xv = bf_load8(h_bf16 + c * 8u, false);
                const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RS; ++r) acc[r] += sc_fp8_dot8_u2_f4(wv[r], x0, x1, nm[r]);
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            const uint4 xv = use_sh_now ? s_h[c] : bf_load8(h_bf16 + c * 8u, x_a16);
            const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
            const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RS; ++r) {
                device const uchar* wp = wr[r] + c * 8u;
                const uint2 wv = wa ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                acc[r] += sc_fp8_dot8_u2_f4(wv, x0, x1, nm[r]);
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < RS; ++r) {
        const float s = simd_sum(acc[r]) * sc[r];
        const uint  m = simd_max(nm[r] & 0x80808080u);
        out_bits[r] = (m != 0u || !ink_isfinite(sc[r])) ? 0x7FC00000u : as_type<uint>(s);
    }
}
#pragma clang fp contract(off) reassociate(off)

template <int RS, uint NSG, bool USE_SH>
inline void screen_fp8_pass1_v013_impl(device const ushort*      h_bf16,
                                       device const uchar*       q_fp8,
                                       device const float*       scales,
                                       device const uint*        b_bits,
                                       device uint*              a_bits,
                                       device uint*              ws_u32,
                                       constant ScreenGemvParams& p,
                                       threadgroup uint4*        s_h,
                                       threadgroup uint*         s_hn,
                                       threadgroup uint*         s_lkey,
                                       threadgroup uint*         s_bad,
                                       uint tg, uint tid, uint sg, uint lane) {
    const uint V = p.vocab_size;
    const uint D = p.hidden_size;
    const bool x_a16         = (p.flags & 1u) != 0u;
    const bool scale_per_row = (p.flags & 2u) != 0u;
    const bool w_a16         = (p.flags & 4u) != 0u;

    if constexpr (USE_SH) {
        if (D <= 2304u) {
            const uint k8 = D / 8u;
            for (uint i = tid; i < k8; i += NSG * 32u) {
                s_h[i] = bf_load8(h_bf16 + i * 8u, x_a16);
            }
        }
    }
    if (sg == 0u) {
        const uint hnu = sc_compute_hn_sg0(h_bf16, D, lane);
        if (lane == 0u) {
            s_hn[0] = hnu;
            if (tg == 0u) ws_u32[128u] = hnu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = (tg * NSG + sg) * uint(RS);
    uint out_bits[RS];
    sc_fp8_gemv_v013_sg32<RS, USE_SH>(h_bf16, s_h, q_fp8, scales, V, D, nb, lane, x_a16, scale_per_row, w_a16, out_bits);

    const uint  hn_u = s_hn[0];
    const float hn   = as_type<float>(hn_u);
    uint bad      = ((hn_u & 0x7F800000u) == 0x7F800000u || V == 0u) ? 1u : 0u;
    uint lmax_key = 0u;

    if (lane == 0u && nb < V) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < uint(RS); ++r) {
            const uint n = nb + r;
            if (n < V) {
                const uint au = out_bits[r];
                a_bits[n] = au;
                const uint bu = b_bits[n];
                const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                                && ((bu & 0x7F800000u) != 0x7F800000u)
                                && ((bu & 0x80000000u) == 0u);
                if (!ok_ab) {
                    bad = 1u;
                } else {
                    const float an = as_type<float>(au);
                    const float bn = as_type<float>(bu);
                    const float mn = fma(hn, bn, fabs(an));
                    if (!ink_isfinite(mn) || !(mn <= SC_M_MAX)) {
                        bad = 1u;
                    } else {
                        const float lo = sc_lohi_exact(an, hn, bn).x;
                        if (!ink_isfinite(lo)) bad = 1u;
                        else lmax_key = max(lmax_key, ieee_order_key(lo));
                    }
                }
            }
        }
    }

    lmax_key = simd_max(lmax_key);
    bad      = simd_max(bad);
    if (lane == 0u) {
        s_lkey[sg] = lmax_key;
        s_bad[sg]  = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint lk = 0u, bd = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < NSG; ++j) {
            lk = max(lk, s_lkey[j]);
            bd |= s_bad[j];
        }
        const uint slot = tg & 63u;
        device atomic_uint* ws_lk = (device atomic_uint*)(ws_u32 + slot);
        if (lk > atomic_load_explicit(ws_lk, memory_order_relaxed)) {
            atomic_fetch_max_explicit(ws_lk, lk, memory_order_relaxed);
        }
        if (bd != 0u) {
            device atomic_uint* ws_bd = (device atomic_uint*)(ws_u32 + 64u + slot);
            atomic_fetch_or_explicit(ws_bd, bd, memory_order_relaxed);
        }
    }
}

kernel void screen_fp8_gemv_pass1_v013(device const ushort*      h_bf16 [[buffer(0)]],
                                       device const uchar*       q_fp8  [[buffer(1)]],
                                       device const float*       scales [[buffer(2)]],
                                       device const uint*        b_bits [[buffer(3)]],
                                       device uint*              a_bits [[buffer(4)]],
                                       device uint*              ws_u32 [[buffer(5)]],
                                       constant ScreenGemvParams& p     [[buffer(6)]],
                                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 s_h[288];
    threadgroup uint  s_hn[1], s_lkey[8], s_bad[8];
    screen_fp8_pass1_v013_impl<4, 8u, true>(h_bf16, q_fp8, scales, b_bits, a_bits, ws_u32, p, s_h, s_hn, s_lkey, s_bad, tg, tid, sg, lane);
}

// Fused Pass 2 + Atomic Last-TG Compact (self-resetting `ctr_u32` + self-resetting `ws_u32[0..127]`!)
kernel void head_screen_pass2_compact(device const uint*              a_bits   [[buffer(0)]],
                                      device const uint*              b_bits   [[buffer(1)]],
                                      coherent(device) device uint*   ws_u32   [[buffer(2)]],
                                      device atomic_uint*             ctr_u32  [[buffer(3)]],
                                      device int*                     cand     [[buffer(4)]],
                                      device int*                     cnt      [[buffer(5)]],
                                      device IndirectGridArgs*        ind_args [[buffer(6)]],
                                      constant HeadScreenParams&      p        [[buffer(7)]],
                                      uint g    [[threadgroup_position_in_grid]],
                                      uint tid  [[thread_position_in_threadgroup]],
                                      uint tgs  [[threads_per_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg   [[simdgroup_index_in_threadgroup]],
                                      uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup uint s_lkey[1];
    threadgroup uint s_bad[1];
    threadgroup uint s_cnt[8];
    threadgroup uint s_last;

    if (sg == 0u) {
        uint lk = 0u, bd = 0u;
        for (uint i = lane; i < SC_GRID_TGS; i += 32u) {
            lk = max(lk, ws_u32[i]);
            bd |= ws_u32[64u + i];
        }
        lk = simd_max(lk);
        bd = simd_max(bd);
        if (lane == 0u) { s_lkey[0] = lk; s_bad[0] = bd; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint V = p.vocab_size;
    const uint C = min(p.cand_cap, 64u);
    bool wrote_ws = false;

    if (s_bad[0] != 0u || s_lkey[0] == 0u) {
        if (tid == 0u) {
            ws_u32[192u + g] = 0xFFFFFFFFu;
            wrote_ws = true;
        }
    } else {
        const float hn     = as_type<float>(ws_u32[128u]);
        const uint  gk     = s_lkey[0];
        const uint  L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
        const float L      = as_type<float>(L_bits);

        const uint blk = (V + SC_GRID_TGS - 1u) / SC_GRID_TGS;
        const uint g0  = min(g * blk, V);
        const uint g1  = min(g0 + blk, V);
        const uint sub = ((g1 - g0) + tgs - 1u) / tgs;
        const uint n0  = min(g0 + tid * sub, g1);
        const uint n1  = min(n0 + sub, g1);

        uint mine = 0u;
        for (uint n = n0; n < n1; ++n) {
            const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
            if (hi >= L) ++mine;
        }

        const uint pre = simd_prefix_exclusive_sum(mine);
        const uint tot = simd_sum(mine);
        if (lane == 0u) s_cnt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base = 0u, all = 0u;
        for (uint j = 0u; j < nsg; ++j) {
            if (j < sg) base += s_cnt[j];
            all += s_cnt[j];
        }

        coherent(device) device uint* dst = ws_u32 + 256u + g * 64u;
        uint pos = base + pre;
        if (mine != 0u && pos < C) {
            for (uint n = n0; n < n1 && pos < C; ++n) {
                const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
                if (hi >= L) dst[pos++] = n;
            }
            wrote_ws = true;
        }
        if (tid == 0u) {
            ws_u32[192u + g] = all;
            wrote_ws = true;
        }
    }

    if (!sc_rt_last(ctr_u32, SC_GRID_TGS, tid, wrote_ws, &s_last)) return;

    // Self-reset Pass-1 atomic buckets `ws_u32[0..127]` now that all 64 Pass-2 TGs have finished reading them!
    if (tid < 128u) {
        ws_u32[tid] = 0u;
    }

    if (tid >= 32u) return;
    uint bad = 0u;
    for (uint q = lane; q < SC_GRID_TGS; q += 32u) {
        if (ws_u32[192u + q] == 0xFFFFFFFFu) bad = 1u;
    }
    bad = simd_max(bad);

    if (bad != 0u) {
        for (uint j = lane; j < p.cand_cap; j += 32u) cand[j] = -1;
        if (lane == 0u) {
            cnt[0] = SC_NONFINITE;
            ind_args[0] = IndirectGridArgs{(V + 7u) / 8u, 1u, 1u, 0u};
        }
        return;
    }

    if (lane == 0u) {
        uint total = 0u;
        uint out_p = 0u;
        for (uint q = 0u; q < SC_GRID_TGS; ++q) {
            const uint gc = ws_u32[192u + q];
            const uint take = (out_p < p.cand_cap) ? min(gc, p.cand_cap - out_p) : 0u;
            coherent(device) device const uint* src = ws_u32 + 256u + q * 64u;
            for (uint k = 0u; k < take; ++k) {
                cand[out_p++] = int(src[k]);
            }
            total += gc;
        }
        while (out_p < p.cand_cap) cand[out_p++] = -1;
        const int final_cnt = int(min(total, uint(SC_NONFINITE - 1)));
        cnt[0] = final_cnt;
        const bool fast = (final_cnt >= 1) && (uint(final_cnt) <= p.cand_cap);
        ind_args[0] = IndirectGridArgs{fast ? ((uint(final_cnt) + 7u) / 8u) : ((V + 7u) / 8u), 1u, 1u, 0u};
    }
}

kernel void head_screen_candidates(device const uint*        a_bits [[buffer(0)]],
                                   device const ushort*      h_bf16 [[buffer(1)]],
                                   device const uint*        b_bits [[buffer(2)]],
                                   device int*               cand   [[buffer(3)]],
                                   device int*               cnt    [[buffer(4)]],
                                   constant HeadScreenParams& p     [[buffer(5)]],
                                   uint tid  [[thread_position_in_threadgroup]],
                                   uint tgs  [[threads_per_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup uint s_hn_bits[1];
    threadgroup uint s_lmax_key[32];
    threadgroup uint s_bad[32];
    threadgroup uint s_cnt[32];

    const uint V = p.vocab_size;
    const uint D = p.hidden_size;
    const uint C = p.cand_cap;

    // 1. Exact norm upper bound `hn >= ||h||_2` (32-lane strided FMA + 5-step xor tree)
    if (sg == 0u) {
        float q = 0.0f;
        uint h_bad = 0u;
        for (uint k = lane; k < D; k += 32u) {
            const float x = bf2f(h_bf16[k]);
            h_bad |= ink_isfinite(x) ? 0u : 1u;
            q = fma(x, x, q);
        }
        q = q + simd_shuffle_xor(q, 16);
        q = q + simd_shuffle_xor(q, 8);
        q = q + simd_shuffle_xor(q, 4);
        q = q + simd_shuffle_xor(q, 2);
        q = q + simd_shuffle_xor(q, 1);
        h_bad = simd_max(h_bad);
        if (lane == 0u) {
            const float hn_v = fma(precise::sqrt(q), SC_HN_MARGIN, SC_HN_FLOOR);
            s_hn_bits[0] = (h_bad != 0u || !ink_isfinite(hn_v)) ? 0x7FC00000u : as_type<uint>(hn_v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint  hn_u = s_hn_bits[0];
    const float hn   = as_type<float>(hn_u);
    uint bad = ((hn_u & 0x7F800000u) == 0x7F800000u || V == 0u) ? 1u : 0u;

    // 2. Pass 1: Compute L = max_n lo_n using integer-ordered keys (zero -INFINITY fast-math hazard!)
    uint lmax_key = 0u;
    for (uint n = tid; n < V; n += tgs) {
        const uint au = a_bits[n];
        const uint bu = b_bits[n];
        const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x7F800000u) != 0x7F800000u)
                        && ((bu & 0x80000000u) == 0u);
        if (!ok_ab) {
            bad = 1u;
            continue;
        }
        const float an = as_type<float>(au);
        const float bn = as_type<float>(bu);
        const float mn = fma(hn, bn, fabs(an));
        if (!ink_isfinite(mn) || !(mn <= SC_M_MAX)) {
            bad = 1u;
            continue;
        }
        const float lo = sc_lohi_exact(an, hn, bn).x;
        if (!ink_isfinite(lo)) {
            bad = 1u;
            continue;
        }
        lmax_key = max(lmax_key, ieee_order_key(lo));
    }

    lmax_key = simd_max(lmax_key);
    bad      = simd_max(bad);
    if (lane == 0u) {
        s_lmax_key[sg] = lmax_key;
        s_bad[sg]      = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint global_lkey = 0u;
    uint any_bad     = 0u;
    for (uint j = 0u; j < nsg; ++j) {
        global_lkey = max(global_lkey, s_lmax_key[j]);
        any_bad    |= s_bad[j];
    }

    if (any_bad != 0u || global_lkey == 0u) {
        for (uint j = tid; j < C; j += tgs) cand[j] = -1;
        if (tid == 0u) cnt[0] = SC_NONFINITE;
        return;
    }

    // Reconstruct exact float L from global_lkey
    const uint L_bits = (global_lkey & 0x80000000u) ? (global_lkey ^ 0x80000000u) : (~global_lkey);
    const float L     = as_type<float>(L_bits);

    // 3. Pass 2: Contiguous chunk per thread -> ascending candidate indices!
    const uint chunk = (V + tgs - 1u) / tgs;
    const uint n0    = min(tid * chunk, V);
    const uint n1    = min(n0 + chunk, V);

    uint mine = 0u;
    for (uint n = n0; n < n1; ++n) {
        const float an = as_type<float>(a_bits[n]);
        const float bn = as_type<float>(b_bits[n]);
        const float hi = sc_lohi_exact(an, hn, bn).y;
        if (hi >= L) ++mine;
    }

    const uint pre = simd_prefix_exclusive_sum(mine);
    const uint tot = simd_sum(mine);
    if (lane == 0u) s_cnt[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u, all = 0u;
    for (uint j = 0u; j < nsg; ++j) {
        if (j < sg) base += s_cnt[j];
        all += s_cnt[j];
    }

    for (uint j = all + tid; j < C; j += tgs) cand[j] = -1;

    uint pos = base + pre;
    if (mine != 0u && pos < C) {
        for (uint n = n0; n < n1 && pos < C; ++n) {
            const float an = as_type<float>(a_bits[n]);
            const float bn = as_type<float>(b_bits[n]);
            const float hi = sc_lohi_exact(an, hn, bn).y;
            if (hi >= L) {
                cand[pos++] = int(n);
            }
        }
    }
    if (tid == 0u) {
        cnt[0] = int(min(all, uint(SC_NONFINITE - 1)));
    }
}

// ============================================================================
// Stage 3b: `screen_argmax_f32` (Exact lowest-index maximum over candidates or full V)
//           1 threadgroup of 1024 threads (32 simdgroups).
// ============================================================================
kernel void screen_argmax_f32(device const int*         cand          [[buffer(0)]],
                              device const int*         cnt           [[buffer(1)]],
                              device const uint*        y_bits        [[buffer(2)]],
                              device int*               out_token_id  [[buffer(3)]],
                              device uint*              out_max_logit [[buffer(4)]],
                              constant HeadScreenParams& p            [[buffer(5)]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint tgs  [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup float s_val[32];
    threadgroup uint  s_idx[32];

    const int  ct   = cnt[0];
    const bool path = (ct >= 1) && (uint(ct) <= p.cand_cap);
    const uint neff = path ? uint(ct) : p.vocab_size;

    float bv = 0.0f;
    uint  bi = 0xFFFFFFFFu;
    for (uint j = tid; j < neff; j += tgs) {
        const float x  = as_type<float>(y_bits[j]);
        const uint  id = path ? uint(cand[j]) : j;
        if (sc_argmax_better(x, id, bv, bi)) {
            bv = x;
            bi = id;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = as_type<float>(simd_shuffle_xor(as_type<uint>(bv), off));
        const uint  oi = simd_shuffle_xor(bi, off);
        if (sc_argmax_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }

    if (lane == 0u) {
        s_val[sg] = bv;
        s_idx[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = 0.0f;
        uint  gi = 0xFFFFFFFFu;
        for (uint j = 0u; j < nsg; ++j) {
            if (sc_argmax_better(s_val[j], s_idx[j], gm, gi)) {
                gm = s_val[j];
                gi = s_idx[j];
            }
        }
        if (gi == 0xFFFFFFFFu) {
            // All entries were NaN: deterministically pick lowest valid candidate / token 0.
            out_token_id[0] = path ? cand[0] : 0;
            if ((p.flags & 1u) != 0u) out_max_logit[0] = (neff > 0u) ? y_bits[0] : 0x7FC00000u;
        } else {
            out_token_id[0] = int(gi);
            if ((p.flags & 1u) != 0u) out_max_logit[0] = as_type<uint>(gm);
        }
    }
}

// ============================================================================
// Multi-Row (`R = 2..16`) Exact FP8 `HeadScreen` Sharing ONE `screen_fp8` Pass!
//   - `head_screen_hn_mr`: 1 SG per row computes exact `hn[m]` into `ws_u32[m * 4352 + 128]` (< 1.5 us)
//   - `screen_fp8_gemv_pass1_mr_{8,16}`: streams 200 MB `screen_fp8` ONCE across all `R` rows (0 bit diffs vs R=1!)
//   - `head_screen_pass2_compact_mr`: `(64, R, 1)` grid compacts per-row candidates + indirect dispatch args!
// ============================================================================
constant constexpr uint SC_WS_STRIDE = 4352u;

kernel void head_screen_hn_mr(device const ushort*      h_bf16 [[buffer(0)]],
                              device uint*              ws_u32 [[buffer(1)]],
                              constant ScreenGemvParams& p     [[buffer(2)]], // p.pad = R
                              uint tg   [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= p.pad) return;
    const uint hnu = sc_compute_hn_sg0(h_bf16 + ulong(tg) * p.hidden_size, p.hidden_size, lane);
    if (lane == 0u) {
        ws_u32[tg * SC_WS_STRIDE + 128u] = hnu;
    }
}

#pragma clang fp contract(fast)
template <int MB>
inline void sc_fp8_gemv_mr_dots(device const ushort*     h_bf16,
                                device const uchar*      q_fp8,
                                device const float*      scales,
                                threadgroup uint4*       s_h,
                                uint V, uint D, uint R, uint nb, uint tid, uint lane,
                                bool x_a16, bool scale_per_row, bool w_a16,
                                thread float (&acc)[4][MB],
                                thread float (&sc)[4],
                                thread uint  (&nm)[4]) {
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; ++q) {
        const uint n = min(nb + uint(q), V - 1u);
        sc[q] = scales[scale_per_row ? n : 0u] * 256.0f;
        nm[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    const uint k8 = D >> 3;
    const bool wa = w_a16 && ((D & 7u) == 0u);
    device const uchar* wr0 = q_fp8 + ulong(min(nb + 0u, V - 1u)) * D;
    device const uchar* wr1 = q_fp8 + ulong(min(nb + 1u, V - 1u)) * D;
    device const uchar* wr2 = q_fp8 + ulong(min(nb + 2u, V - 1u)) * D;
    device const uchar* wr3 = q_fp8 + ulong(min(nb + 3u, V - 1u)) * D;

    // Exact 8.0 KiB `s_h[512]` (`4` TGs/core * `8` SGs/TG = `32/32` SGs/core 100% occ) + `NV = 4` vocab rows/SG
    // (`grid = 6,252` TGs -> `-50%` `s_h` reads, `-50%` `bf16` unpacks, `-50%` `threadgroup_barrier`s, 0 bit diffs vs R=1!)
    constexpr uint STEP_C   = (MB <= 4) ? 128u : ((MB <= 8) ? 64u : 32u);
    constexpr uint STEPS_IN = STEP_C / 32u;

    for (uint c0 = 0u; c0 < k8; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, k8 - c0);
        const uint tot_u4 = R * STEP_C;
        for (uint idx = tid; idx < tot_u4; idx += 256u) {
            const uint m      = idx / STEP_C;
            const uint c_loc  = idx - m * STEP_C;
            const uint c_glob = c0 + c_loc;
            s_h[idx] = (c_glob < k8) ? bf_load8(h_bf16 + ulong(m) * D + c_glob * 8u, x_a16) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (nb < V) {
            _Pragma("clang loop unroll(full)")
            for (uint si = 0u; si < STEPS_IN; ++si) {
                const uint c_loc = si * 32u + lane;
                if (c_loc < blk_c) {
                    const uint c = c0 + c_loc;
                    device const uchar* wp0 = wr0 + c * 8u;
                    device const uchar* wp1 = wr1 + c * 8u;
                    device const uchar* wp2 = wr2 + c * 8u;
                    device const uchar* wp3 = wr3 + c * 8u;
                    const uint2 wv0 = wa ? *(device const uint2*)wp0 : uint2(*(device const packed_uint2*)wp0);
                    const uint2 wv1 = wa ? *(device const uint2*)wp1 : uint2(*(device const packed_uint2*)wp1);
                    const uint2 wv2 = wa ? *(device const uint2*)wp2 : uint2(*(device const packed_uint2*)wp2);
                    const uint2 wv3 = wa ? *(device const uint2*)wp3 : uint2(*(device const packed_uint2*)wp3);
                    nm[0] |= fp8_word_nan_mask(wv0.x) | fp8_word_nan_mask(wv0.y);
                    nm[1] |= fp8_word_nan_mask(wv1.x) | fp8_word_nan_mask(wv1.y);
                    nm[2] |= fp8_word_nan_mask(wv2.x) | fp8_word_nan_mask(wv2.y);
                    nm[3] |= fp8_word_nan_mask(wv3.x) | fp8_word_nan_mask(wv3.y);
                    float4 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                    sc_fp8_unpack8_f4(wv0, w0a, w0b);
                    sc_fp8_unpack8_f4(wv1, w1a, w1b);
                    sc_fp8_unpack8_f4(wv2, w2a, w2b);
                    sc_fp8_unpack8_f4(wv3, w3a, w3b);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < R) {
                            const uint4 xv = s_h[uint(m) * STEP_C + c_loc];
                            float4 xa0, xa1;
                            sc_bf_unpack8_f4(xv, xa0, xa1);
                            float4 p0 = fma(w0b, xa1, w0a * xa0);
                            float4 p1 = fma(w1b, xa1, w1a * xa0);
                            float4 p2 = fma(w2b, xa1, w2a * xa0);
                            float4 p3 = fma(w3b, xa1, w3a * xa0);
                            acc[0][m] += (p0.x + p0.y) + (p0.z + p0.w);
                            acc[1][m] += (p1.x + p1.y) + (p1.z + p1.w);
                            acc[2][m] += (p2.x + p2.y) + (p2.z + p2.w);
                            acc[3][m] += (p3.x + p3.y) + (p3.z + p3.w);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#pragma clang fp contract(off) reassociate(off)

template <int MB>
inline void screen_fp8_gemv_pass1_mr_impl(device const ushort*      h_bf16,
                                          device const uchar*       q_fp8,
                                          device const float*       scales,
                                          device const uint*        b_bits,
                                          device uint*              a_bits,
                                          device uint*              ws_u32,
                                          threadgroup uint4*        s_h,
                                          constant ScreenGemvParams& p,
                                          uint tg, uint tid, uint sg, uint lane) {
    const uint V = p.vocab_size;
    const uint D = p.hidden_size;
    const uint R = min(p.pad, uint(MB));
    const bool x_a16         = (p.flags & 1u) != 0u;
    const bool scale_per_row = (p.flags & 2u) != 0u;
    const bool w_a16         = (p.flags & 4u) != 0u;
    const uint nb            = (tg * 8u + sg) * 4u;

    float acc[4][MB];
    float sc[4];
    uint  nm[4];
    sc_fp8_gemv_mr_dots<MB>(h_bf16, q_fp8, scales, s_h, V, D, R, nb, tid, lane,
                            x_a16, scale_per_row, w_a16, acc, sc, nm);

    uint lkey_m[MB];
    uint bad_m[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        lkey_m[m] = 0u;
        const uint hn_u = (uint(m) < R) ? ws_u32[uint(m) * SC_WS_STRIDE + 128u] : 0u;
        bad_m[m] = (uint(m) < R && ((hn_u & 0x7F800000u) == 0x7F800000u || V == 0u)) ? 1u : 0u;
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < 4; ++q) {
        const uint any_nm = simd_max(nm[q] & 0x80808080u);
        const uint n = nb + uint(q);
        const uint bu = (n < V) ? b_bits[n] : 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < R) {
                const float s = simd_sum(acc[q][m]) * sc[q];
                if (lane == 0u && n < V) {
                    const uint au = (any_nm != 0u || !ink_isfinite(sc[q])) ? 0x7FC00000u : as_type<uint>(s);
                    a_bits[ulong(uint(m)) * V + n] = au;
                    const uint  hn_u = ws_u32[uint(m) * SC_WS_STRIDE + 128u];
                    const float hn   = as_type<float>(hn_u);
                    const bool ok_ab = ((au & 0x7F800000u) != 0x7F800000u)
                                    && ((bu & 0x7F800000u) != 0x7F800000u)
                                    && ((bu & 0x80000000u) == 0u);
                    if (!ok_ab) {
                        bad_m[m] = 1u;
                    } else {
                        const float an = as_type<float>(au);
                        const float bn = as_type<float>(bu);
                        const float mn = fma(hn, bn, fabs(an));
                        if (!ink_isfinite(mn) || !(mn <= SC_M_MAX)) {
                            bad_m[m] = 1u;
                        } else {
                            const float lo = sc_lohi_exact(an, hn, bn).x;
                            if (!ink_isfinite(lo)) bad_m[m] = 1u;
                            else lkey_m[m] = max(lkey_m[m], ieee_order_key(lo));
                        }
                    }
                }
            }
        }
    }

    threadgroup uint* s_lkey = (threadgroup uint*)s_h;
    threadgroup uint* s_bad  = s_lkey + 128u;
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        lkey_m[m] = simd_max(lkey_m[m]);
        bad_m[m]  = simd_max(bad_m[m]);
        if (lane == 0u) {
            s_lkey[m * 8 + int(sg)] = lkey_m[m];
            s_bad[m * 8 + int(sg)]  = bad_m[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < R) {
        const uint m = tid;
        uint lk = 0u, bd = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            lk = max(lk, s_lkey[m * 8u + j]);
            bd |= s_bad[m * 8u + j];
        }
        const uint slot = tg & 63u;
        device uint* ws_m = ws_u32 + m * SC_WS_STRIDE;
        device atomic_uint* ws_lk = (device atomic_uint*)(ws_m + slot);
        if (lk > atomic_load_explicit(ws_lk, memory_order_relaxed)) {
            atomic_fetch_max_explicit(ws_lk, lk, memory_order_relaxed);
        }
        if (bd != 0u) {
            device atomic_uint* ws_bd = (device atomic_uint*)(ws_m + 64u + slot);
            atomic_fetch_or_explicit(ws_bd, bd, memory_order_relaxed);
        }
    }
}

#define DEFINE_SCREEN_FP8_MR(NAME, MB)                                                           \
kernel void NAME(device const ushort*      h_bf16 [[buffer(0)]],                                 \
                 device const uchar*       q_fp8  [[buffer(1)]],                                 \
                 device const float*       scales [[buffer(2)]],                                 \
                 device const uint*        b_bits [[buffer(3)]],                                 \
                 device uint*              a_bits [[buffer(4)]],                                 \
                 device uint*              ws_u32 [[buffer(5)]],                                 \
                 constant ScreenGemvParams& p     [[buffer(6)]],                                 \
                 uint tg   [[threadgroup_position_in_grid]],                                     \
                 uint tid  [[thread_index_in_threadgroup]],                                      \
                 uint sg   [[simdgroup_index_in_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]]) {                                      \
    threadgroup uint4 s_h[512]; /* Exact 8.0 KiB -> 4 TGs/core * 8 SGs = 32/32 SGs/core! */      \
    screen_fp8_gemv_pass1_mr_impl<MB>(h_bf16, q_fp8, scales, b_bits, a_bits, ws_u32,             \
                                      s_h, p, tg, tid, sg, lane);                                \
}

DEFINE_SCREEN_FP8_MR(screen_fp8_gemv_pass1_m4,  4)
DEFINE_SCREEN_FP8_MR(screen_fp8_gemv_pass1_m8,  8)
DEFINE_SCREEN_FP8_MR(screen_fp8_gemv_pass1_m16, 16)

kernel void head_screen_pass2_compact_mr(device const uint*            a_bits_all [[buffer(0)]],
                                         device const uint*            b_bits     [[buffer(1)]],
                                         coherent(device) device uint* ws_all     [[buffer(2)]],
                                         device atomic_uint*           ctr_all    [[buffer(3)]],
                                         device int*                   cand_row0  [[buffer(4)]],
                                         device int*                   cnt_row0   [[buffer(5)]],
                                         device int*                   cand_extra [[buffer(6)]],
                                         device int*                   cnt_extra  [[buffer(7)]],
                                         device IndirectGridArgs*      ind_all    [[buffer(8)]],
                                         constant HeadScreenParams&    p          [[buffer(9)]],
                                         uint2 tg  [[threadgroup_position_in_grid]],
                                         uint tid  [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg   [[simdgroup_index_in_threadgroup]],
                                         uint nsg  [[simdgroups_per_threadgroup]]) {
    const uint tgs = nsg * 32u;
    threadgroup uint s_lkey[1];
    threadgroup uint s_bad[1];
    threadgroup uint s_cnt[8];
    threadgroup uint s_last;

    const uint g = tg.x;
    const uint m = tg.y;
    const uint V = p.vocab_size;
    const uint C = min(p.cand_cap, 64u);
    const bool separate_row0 = (p.flags & 2u) != 0u;

    device const uint*            a_bits = a_bits_all + ulong(m) * V;
    coherent(device) device uint* ws_u32 = ws_all + m * SC_WS_STRIDE;
    device atomic_uint*           ctr_u32 = ctr_all + m * 16u;
    device int* cand = (m == 0u || !separate_row0) ? (cand_row0 + m * (p.cand_cap + 1u)) : (cand_extra + m * p.cand_cap);
    device int* cnt  = (m == 0u || !separate_row0) ? (cnt_row0  + m * (p.cand_cap + 1u)) : (cnt_extra  + m);
    device IndirectGridArgs* ind_args = ind_all + m;

    if (sg == 0u) {
        uint lk = 0u, bd = 0u;
        for (uint i = lane; i < SC_GRID_TGS; i += 32u) {
            lk = max(lk, ws_u32[i]);
            bd |= ws_u32[64u + i];
        }
        lk = simd_max(lk);
        bd = simd_max(bd);
        if (lane == 0u) { s_lkey[0] = lk; s_bad[0] = bd; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool wrote_ws = false;
    if (s_bad[0] != 0u || s_lkey[0] == 0u) {
        if (tid == 0u) {
            ws_u32[192u + g] = 0xFFFFFFFFu;
            wrote_ws = true;
        }
    } else {
        const float hn     = as_type<float>(ws_u32[128u]);
        const uint  gk     = s_lkey[0];
        const uint  L_bits = (gk & 0x80000000u) ? (gk ^ 0x80000000u) : (~gk);
        const float L      = as_type<float>(L_bits);

        const uint blk = (V + SC_GRID_TGS - 1u) / SC_GRID_TGS;
        const uint g0  = min(g * blk, V);
        const uint g1  = min(g0 + blk, V);
        const uint sub = ((g1 - g0) + tgs - 1u) / tgs;
        const uint n0  = min(g0 + tid * sub, g1);
        const uint n1  = min(n0 + sub, g1);

        uint mine = 0u;
        for (uint n = n0; n < n1; ++n) {
            const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
            if (hi >= L) ++mine;
        }

        const uint pre = simd_prefix_exclusive_sum(mine);
        const uint tot = simd_sum(mine);
        if (lane == 0u) s_cnt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base = 0u, all = 0u;
        for (uint j = 0u; j < nsg; ++j) {
            if (j < sg) base += s_cnt[j];
            all += s_cnt[j];
        }

        coherent(device) device uint* dst = ws_u32 + 256u + g * 64u;
        uint pos = base + pre;
        if (mine != 0u && pos < C) {
            for (uint n = n0; n < n1 && pos < C; ++n) {
                const float hi = sc_lohi_exact(as_type<float>(a_bits[n]), hn, as_type<float>(b_bits[n])).y;
                if (hi >= L) dst[pos++] = n;
            }
            wrote_ws = true;
        }
        if (tid == 0u) {
            ws_u32[192u + g] = all;
            wrote_ws = true;
        }
    }

    if (!sc_rt_last(ctr_u32, SC_GRID_TGS, tid, wrote_ws, &s_last)) return;

    if (tid < 128u) {
        ws_u32[tid] = 0u;
    }
    if (tid >= 32u) return;

    uint bad = 0u;
    for (uint q = lane; q < SC_GRID_TGS; q += 32u) {
        if (ws_u32[192u + q] == 0xFFFFFFFFu) bad = 1u;
    }
    bad = simd_max(bad);

    if (bad != 0u) {
        for (uint j = lane; j < p.cand_cap; j += 32u) cand[j] = -1;
        if (lane == 0u) {
            cnt[0] = SC_NONFINITE;
            ind_args[0] = IndirectGridArgs{(V + 7u) / 8u, 1u, 1u, 0u};
        }
        return;
    }

    if (lane == 0u) {
        uint total = 0u;
        uint out_p = 0u;
        for (uint q = 0u; q < SC_GRID_TGS; ++q) {
            const uint gc = ws_u32[192u + q];
            const uint take = (out_p < p.cand_cap) ? min(gc, p.cand_cap - out_p) : 0u;
            coherent(device) device const uint* src = ws_u32 + 256u + q * 64u;
            for (uint k = 0u; k < take; ++k) {
                cand[out_p++] = int(src[k]);
            }
            total += gc;
        }
        while (out_p < p.cand_cap) cand[out_p++] = -1;
        const int final_cnt = int(min(total, uint(SC_NONFINITE - 1)));
        cnt[0] = final_cnt;
        const bool fast = (final_cnt >= 1) && (uint(final_cnt) <= p.cand_cap);
        ind_args[0] = IndirectGridArgs{fast ? ((uint(final_cnt) + 7u) / 8u) : ((V + 7u) / 8u), 1u, 1u, 0u};
    }
}

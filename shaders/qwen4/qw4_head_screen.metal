// shaders/qwen4/qw4_head_screen.metal — Qwen4 exact FP8 HeadScreen (greedy 1-row steps, C_cap = 64).
//
// Compiled with `-ffast-math` (file name contains "screen", AGENTS.md §1.5). Nothing here decides a token on
// its own: this file only produces a candidate SET that provably contains the exact greedy token, and the
// IEEE-strict `qw4_head_gather` / `qw4_head_argmax` (qw4_bf16_gemv.metal) re-evaluate the candidates with the
// bit-exact qw4_bf16_gemv arithmetic. Every NaN / Inf test is an integer bit test (fast-math may fold isnan),
// every bound carries explicit relative + absolute margins, rows with a non-finite bound (non-finite weights or
// overflow) are forced candidates, and a non-finite activation or candidate overflow (> C_cap) routes the step to
// the exact full-vocabulary path. Greedy token ids are
// therefore 0-bit identical to full BF16 lm_head + qw4_argmax (NaN loses, ties -> lowest id).
//
// Offline / startup quantizer (qw4_head_quantize_fp8), per vocabulary row n of W [V, D] (BF16):
//   s_n  = amax_n / 448,  q_n[k] = E4M3_RNE(W[n, k] / s_n) clamped to +-448, with NO subnormal codes:
//          |v| < 2^-7 -> 0, 2^-7 <= |v| < 2^-6 -> +-2^-6 (accounted for in b_n). Hence every nonzero code
//          decodes EXACTLY through the half-precision bit trick even when denormals are flushed.
//   e_n  = (b_n + g1 ||W_n|| + g2 s_n ||q_n||) (1 + 2^-8) + 2^-56, where
//          b_n = ||W_n - s_n q_n||_2 (quantization error), g1 bounds the exact GEMV's rounding (chain depth
//          K/32 + 5), g2 bounds the screen dot's rounding in ANY summation order (depth <= K) plus the FP32
//          evaluation error of b_n itself.
// Screen (qw4_head_screen_fp8): a_n = s_n * 256 * sum_k half(q_n[k]) * x[k]   (half(q) = E4M3 * 2^-8 exactly)
//   ||x|| <= xn = sqrt(sum x^2)(1 + 2^-10) + 2^-60,
//   bnd_n = (xn e_n + |a_n| 2^-16 + (s_n + 1) 2^-100)(1 + 2^-12),   lo_n = a_n - bnd_n,  hi_n = a_n + bnd_n.
//   For the exact GEMV logit z_n (FP32, qw4_bf16_gemv order): |z_n - a_n| <= ||x|| e_n + u |a_n| + tiny, so
//   z_n in [lo_n, hi_n]. With L = max_n lo_n, the greedy token n* (max z, lowest id) and every tied maximiser
//   satisfy hi >= z_max >= L: the candidate set {n : hi_n >= L} contains all of them.
// Pipeline (zero host sync): screen (per-block max lo) -> collect (per-chunk ascending candidates) -> compact
//   (merge or fallback + indirect args) -> qw4_head_gather (indirect, strict) -> qw4_head_argmax (strict).

#include "qw4_common.h"

constant uint kQw4HsRowsPerSg = 4u;       // rows per simdgroup in the screen GEMV (32 rows / threadgroup)
constant uint kQw4HsBadKey    = 0u;       // block key meaning "non-finite somewhere in this block"

// Zero-canonicalised monotone order key (-0 == +0); finite floats map to keys >= 0x007FFFFF.
static inline uint qw4_hs_key(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) == 0u) {
        return 0x80000000u;
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// E4M3 encode (no subnormal codes; |v| <= 448 already clamped).
static inline uint qw4_hs_encode(float v) {
    const uint u = as_type<uint>(v);
    const uint sgn = (u >> 24) & 0x80u;
    uint a = u & 0x7FFFFFFFu;
    if (a < 0x3C000000u) {          // |v| < 2^-7
        return 0u;
    }
    if (a < 0x3C800000u) {          // 2^-7 <= |v| < 2^-6
        return sgn | 0x08u;
    }
    a = a + 0x7FFFFu + ((a >> 20) & 1u); // RNE to 3 mantissa bits
    a &= 0xFFF00000u;
    uint e = (a >> 23) - 120u;
    uint m = (a >> 20) & 7u;
    if (e > 15u || (e == 15u && m == 7u)) {
        e = 15u;
        m = 6u;                      // 448
    }
    return sgn | (e << 3) | m;
}

// Exact FP32 value of a (normal or zero) E4M3 code.
static inline float qw4_hs_decode(uint c) {
    const uint c7 = c & 0x7Fu;
    const uint mag = (c7 != 0u) ? ((c7 << 20) + (120u << 23)) : 0u;
    return as_type<float>(mag | ((c & 0x80u) << 24));
}

// 4 codes of a word -> E4M3 * 2^-8 (exact: every nonzero code is a normal half).
static inline void qw4_hs_unpack4(uint w, thread float* f) {
    const uint lo = ((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u); // codes 0, 2
    const uint hi = ((w >> 1) & 0x3F803F80u) | (w & 0x80008000u);        // codes 1, 3
    const float2 a = float2(as_type<half2>(lo));
    const float2 b = float2(as_type<half2>(hi));
    f[0] = a.x;
    f[1] = b.x;
    f[2] = a.y;
    f[3] = b.y;
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_quantize_fp8. Buffers: 0 W BF16 [V, D] | 1 q U8 [V, D] | 2 scale F32 [V] | 3 err F32 [V] | 4 params.
// Grid ceil(V / 8) x 256 (one simdgroup per row). D % 8 == 0.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_head_quantize_fp8(
    device const ushort*         w     [[buffer(0)]],
    device uchar*                q     [[buffer(1)]],
    device float*                scale [[buffer(2)]],
    device float*                err   [[buffer(3)]],
    constant Qw4HeadQuantParams& p     [[buffer(4)]],
    uint                         tg    [[threadgroup_position_in_grid]],
    uint                         sg    [[simdgroup_index_in_threadgroup]],
    uint                         lane  [[thread_index_in_simdgroup]])
{
    const uint n = tg * 8u + sg;
    if (n >= p.vocab) {
        return;
    }
    const uint D = p.d;
    device const ushort* wr = w + ulong(n) * D;
    device uchar* qr = q + ulong(n) * D;

    uint amax = 0u;
    uint bad = 0u;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 v = *reinterpret_cast<device const uint4*>(wr + k);
        const uint wv[4] = {v.x, v.y, v.z, v.w};
        for (uint i = 0u; i < 4u; ++i) {
            const uint a0 = wv[i] & 0x7FFFu;
            const uint a1 = (wv[i] >> 16) & 0x7FFFu;
            bad |= (a0 >= 0x7F80u || a1 >= 0x7F80u) ? 1u : 0u;
            amax = max(amax, max(a0, a1));
        }
    }
    amax = simd_max(amax);
    bad = simd_max(bad);
    const float amax_f = as_type<float>(amax << 16);
    const float s = (amax != 0u) ? amax_f * (1.0f / 448.0f) : 1.0f;
    const float inv = (amax != 0u) ? 448.0f / amax_f : 0.0f;

    float sb = 0.0f;
    float sw = 0.0f;
    float sq = 0.0f;
    for (uint k = lane * 8u; k < D; k += 256u) {
        const uint4 v = *reinterpret_cast<device const uint4*>(wr + k);
        float wf[8];
        qw4_unpack8(v, wf);
        uint codes[8];
        for (uint i = 0u; i < 8u; ++i) {
            const float t = clamp(wf[i] * inv, -448.0f, 448.0f);
            codes[i] = (bad != 0u) ? 0u : qw4_hs_encode(t);
            const float dq = qw4_hs_decode(codes[i]);
            const float d = wf[i] - s * dq;
            sb = fma(d, d, sb);
            sw = fma(wf[i], wf[i], sw);
            sq = fma(dq, dq, sq);
        }
        const uint lo = codes[0] | (codes[1] << 8) | (codes[2] << 16) | (codes[3] << 24);
        const uint hi = codes[4] | (codes[5] << 8) | (codes[6] << 16) | (codes[7] << 24);
        *reinterpret_cast<device uint2*>(qr + k) = uint2(lo, hi);
    }
    sb = simd_sum(sb);
    sw = simd_sum(sw);
    sq = simd_sum(sq);
    if (lane == 0u) {
        const float m = 1.0f + 0x1p-8f;
        const float e = (sqrt(sb) * m + p.gemv_gamma * (sqrt(sw) * m) + p.screen_gamma * (s * (sqrt(sq) * m))) * m +
                        0x1p-56f;
        const bool ok = bad == 0u && qw4_bits_isfinite(e) && qw4_bits_isfinite(s * 256.0f);
        scale[n] = s;
        err[n] = ok ? e : as_type<float>(0x7F800000u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_fp8<CPL>: CPL = D / 512 16-byte chunks per lane (x kept in registers).
// Buffers: 0 x BF16 [D] | 1 q U8 [V, D] | 2 scale F32 [V] | 3 err F32 [V] | 4 hi F32 [V] | 5 blk U32 [n_blocks]
//          6 params. Grid n_blocks = ceil(V / 32) x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint CPL>
kernel void qw4_head_screen_fp8(
    device const ushort*          x     [[buffer(0)]],
    device const uchar*           q     [[buffer(1)]],
    device const float*           scale [[buffer(2)]],
    device const float*           err   [[buffer(3)]],
    device float*                 hi    [[buffer(4)]],
    device uint*                  blk   [[buffer(5)]],
    constant Qw4HeadScreenParams& p     [[buffer(6)]],
    uint                          tg    [[threadgroup_position_in_grid]],
    uint                          sg    [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_key[8];
    threadgroup uint tg_bad[8];
    const uint D = p.d;

    float xf[CPL][16];
    float xs = 0.0f;
    uint xbad = 0u;
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        const uint4 a = x4[0];
        const uint4 b = x4[1];
        qw4_unpack8(a, xf[i]);
        qw4_unpack8(b, xf[i] + 8);
        for (uint e = 0u; e < 16u; ++e) {
            xbad |= qw4_bits_isfinite(xf[i][e]) ? 0u : 1u;
            xs = fma(xf[i][e], xf[i][e], xs);
        }
    }
    xs = simd_sum(xs);
    xbad = simd_max(xbad);
    const float xn = sqrt(xs) * (1.0f + 0x1p-10f) + 0x1p-60f;

    uint key = 0x00000000u;
    uint bad = xbad | (qw4_bits_isfinite(xn) ? 0u : 1u);
    bool any = false;
    const uint nb = (tg * 8u + sg) * kQw4HsRowsPerSg;
    for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
        const uint n = nb + j;
        if (n >= p.vocab) {
            break; // uniform
        }
        device const uint4* q4 = reinterpret_cast<device const uint4*>(q + ulong(n) * D);
        float acc = 0.0f;
        for (uint i = 0u; i < CPL; ++i) {
            const uint4 v = q4[lane + 32u * i];
            float f[16];
            qw4_hs_unpack4(v.x, f);
            qw4_hs_unpack4(v.y, f + 4);
            qw4_hs_unpack4(v.z, f + 8);
            qw4_hs_unpack4(v.w, f + 12);
            for (uint e = 0u; e < 16u; ++e) {
                acc = fma(f[e], xf[i][e], acc);
            }
        }
        acc = simd_sum(acc);
        const float sn = scale[n];
        const float a = acc * (sn * 256.0f);
        const float bnd = (xn * err[n] + fabs(a) * 0x1p-16f + (sn + 1.0f) * 0x1p-100f) * (1.0f + 0x1p-12f);
        const float lo = a - bnd;
        const float h = a + bnd;
        // A row whose bound is not finite (non-finite weights -> err = +Inf, or overflow) cannot be screened out:
        // it becomes a forced candidate (hi = +Inf) and is re-evaluated exactly; it never contributes to L.
        const bool rb = !qw4_bits_isfinite(lo) || !qw4_bits_isfinite(h) || !qw4_bits_isfinite(a);
        if (lane == 0u) {
            hi[n] = rb ? as_type<float>(0x7F800000u) : h;
        }
        if (!rb) {
            key = any ? max(key, qw4_hs_key(lo)) : qw4_hs_key(lo);
            any = true;
        }
    }
    if (lane == 0u) {
        tg_key[sg] = any ? key : 0x00000001u; // empty simdgroup (past V): neutral minimum
        tg_bad[sg] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        uint k = tg_key[0];
        uint b = tg_bad[0];
        for (uint i = 1u; i < 8u; ++i) {
            k = max(k, tg_key[i]);
            b |= tg_bad[i];
        }
        blk[tg] = (b != 0u) ? kQw4HsBadKey : k;
    }
}

#define QW4_HS_SIG                                                                                          \
    device const ushort*, device const uchar*, device const float*, device const float*, device float*,    \
    device uint*, constant Qw4HeadScreenParams&, uint, uint, uint
template [[host_name("qw4_head_screen_fp8_c1")]] kernel void qw4_head_screen_fp8<1u>(QW4_HS_SIG);
template [[host_name("qw4_head_screen_fp8_c2")]] kernel void qw4_head_screen_fp8<2u>(QW4_HS_SIG);
template [[host_name("qw4_head_screen_fp8_c4")]] kernel void qw4_head_screen_fp8<4u>(QW4_HS_SIG);
#undef QW4_HS_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_collect: L = max lo over all blocks; chunk c collects its rows with hi >= L in ascending id
// order (first cand_cap kept) and the exact count. Any bad block -> count = 0xFFFFFFFF (fallback).
// Buffers: 0 hi F32 [V] | 1 blk U32 [n_blocks] | 2 cand U32 [n_chunks, cap] | 3 ccnt U32 [n_chunks] | 4 params.
// Grid n_chunks x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_head_screen_collect(
    device const float*           hi   [[buffer(0)]],
    device const uint*            blk  [[buffer(1)]],
    device uint*                  cand [[buffer(2)]],
    device uint*                  ccnt [[buffer(3)]],
    constant Qw4HeadScreenParams& p    [[buffer(4)]],
    uint                          tg   [[threadgroup_position_in_grid]],
    uint                          tid  [[thread_index_in_threadgroup]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_a[8];
    threadgroup uint tg_b[8];
    uint mk = 0u;
    uint bad = 0u;
    for (uint i = tid; i < p.n_blocks; i += 256u) {
        const uint k = blk[i];
        bad |= (k == kQw4HsBadKey) ? 1u : 0u;
        mk = max(mk, k);
    }
    mk = simd_max(mk);
    bad = simd_max(bad);
    if (lane == 0u) {
        tg_a[sg] = mk;
        tg_b[sg] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint L = tg_a[0];
    uint B = tg_b[0];
    for (uint i = 1u; i < 8u; ++i) {
        L = max(L, tg_a[i]);
        B |= tg_b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (B != 0u) {
        if (tid == 0u) {
            ccnt[tg] = 0xFFFFFFFFu;
        }
        return;
    }
    const uint per = (p.vocab + p.n_chunks - 1u) / p.n_chunks;
    const uint r0 = min(tg * per, p.vocab);
    const uint r1 = min(r0 + per, p.vocab);
    const uint sub = (r1 - r0 + 255u) / 256u;
    const uint s0 = min(r0 + tid * sub, r1);
    const uint s1 = min(s0 + sub, r1);
    uint mine = 0u;
    for (uint n = s0; n < s1; ++n) {
        mine += (qw4_hs_key(hi[n]) >= L) ? 1u : 0u;
    }
    const uint pre = simd_prefix_exclusive_sum(mine);
    const uint tot = simd_sum(mine);
    if (lane == 0u) {
        tg_a[sg] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    uint all = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        base += (i < sg) ? tg_a[i] : 0u;
        all += tg_a[i];
    }
    uint pos = base + pre;
    for (uint n = s0; n < s1 && pos < p.cand_cap; ++n) {
        if (qw4_hs_key(hi[n]) >= L) {
            cand[tg * p.cand_cap + pos] = n;
            ++pos;
        }
    }
    if (tid == 0u) {
        ccnt[tg] = all;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_compact: merge the per-chunk candidate lists (ascending ids) or select the exact
// full-vocabulary fallback; writes the gather header and the indirect dispatch arguments.
// Buffers: 0 cand | 1 ccnt | 2 list U32 [cap] | 3 hdr U32 [4] {count, fallback, n_candidates, 0}
//          4 indirect U32 [3] (threadgroups for qw4_head_gather) | 5 params. Grid 1 x 64.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_head_screen_compact(
    device const uint*            cand [[buffer(0)]],
    device const uint*            ccnt [[buffer(1)]],
    device uint*                  list [[buffer(2)]],
    device uint*                  hdr  [[buffer(3)]],
    device uint*                  ind  [[buffer(4)]],
    constant Qw4HeadScreenParams& p    [[buffer(5)]],
    uint                          tid  [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_off[65];
    threadgroup uint tg_flag[1];
    if (tid == 0u) {
        uint off = 0u;
        uint bad = 0u;
        for (uint c = 0u; c < p.n_chunks; ++c) {
            const uint k = ccnt[c];
            bad |= (k == 0xFFFFFFFFu) ? 1u : 0u;
            tg_off[c] = off;
            off += (k == 0xFFFFFFFFu) ? 0u : k;
        }
        tg_off[64] = off;
        const bool fb = bad != 0u || off > p.cand_cap || off == 0u || p.force_fallback != 0u;
        tg_flag[0] = fb ? 1u : 0u;
        const uint count = fb ? p.vocab : off;
        hdr[0] = count;
        hdr[1] = fb ? 1u : 0u;
        hdr[2] = (bad != 0u) ? 0xFFFFFFFFu : off;
        hdr[3] = 0u;
        ind[0] = (count + 7u) / 8u;
        ind[1] = 1u;
        ind[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_flag[0] == 0u && tid < p.n_chunks) {
        const uint k = ccnt[tid];
        const uint o = tg_off[tid];
        for (uint i = 0u; i < k; ++i) {
            list[o + i] = cand[tid * p.cand_cap + i];
        }
    }
}

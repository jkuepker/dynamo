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
#include "dyn_dq.h"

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

// Same 4 codes as exact halves (E4M3 * 2^-8; batched screen keeps 4 decoded rows in registers).
static inline void qw4_hs_unpack4h(uint w, thread half* f) {
    const uint lo = ((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u);
    const uint hi = ((w >> 1) & 0x3F803F80u) | (w & 0x80008000u);
    const half2 a = as_type<half2>(lo);
    const half2 b = as_type<half2>(hi);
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

// =========================================================================================================
// M5 batched exact HeadScreen (R <= 16 rows, one FP8 weight pass). Per row r the candidate-set construction is
// the 1-row pipeline above with the same rigorous bounds (xn margins, per-row bad flag = non-finite x or xn,
// rb -> hi = +Inf forced candidate, empty-simdgroup key 1, L = max lo, compact's fallback rule) on the row's own
// slices: hi [r, V], blk [r, n_blocks], cand [r, n_chunks, cap], ccnt [r, n_chunks], list [r, cap], hdr [r, 4].
// Only the screen dot's summation order differs (any order is covered by the bound), so the exact re-evaluation
// (qw4_head_gather_batch / qw4_head_argmax_batch, IEEE-strict) returns the 1-row (and full lm_head) result.
// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_fp8_batch<CPL>: 32 vocab rows per threadgroup (4 per simdgroup), each 16-byte FP8 chunk decoded
// once (to half, in registers) and applied to all R rows. x is staged per 512-column slice (CPL = D / 512 slices)
// and per 8-row block into threadgroup memory as FP32, lane-major (16 KiB, conflict-free float4 reads). Buffers: 0 x BF16 [R, x_stride] | 1 q U8 [V, D] | 2 scale F32 [V]
// 3 err F32 [V] | 4 hi F32 [R, V] | 5 blk U32 [R, n_blocks] | 6 params. Grid n_blocks x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint CPL>
kernel void qw4_head_screen_fp8_batch(
    device const ushort*               x     [[buffer(0)]],
    device const uchar*                q     [[buffer(1)]],
    device const float*                scale [[buffer(2)]],
    device const float*                err   [[buffer(3)]],
    device float*                      hi    [[buffer(4)]],
    device uint*                       blk   [[buffer(5)]],
    constant Qw4HeadScreenBatchParams& p     [[buffer(6)]],
    uint                               tg    [[threadgroup_position_in_grid]],
    uint                               tid   [[thread_index_in_threadgroup]],
    uint                               sg    [[simdgroup_index_in_threadgroup]],
    uint                               lane  [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[8][4][32];                  // 8 rows x one 512-column slice, FP32, lane-major (16 KiB)
    threadgroup float tg_xn[QW4_MAX_BATCH];
    threadgroup uint  tg_xbad[QW4_MAX_BATCH];
    threadgroup uint  tg_key[8][QW4_MAX_BATCH];
    const uint D = p.d;
    const uint R = min(p.rows, QW4_MAX_BATCH);
    const uint V = p.vocab;

    // Per-row ||x|| bound (any summation order: the (1 + 2^-10) margin covers it) and non-finite flag.
    for (uint r = sg; r < R; r += 8u) {
        device const ushort* xr = x + ulong(r) * p.x_stride;
        float ss = 0.0f;
        uint xb = 0u;
        for (uint k = lane; k < D; k += 32u) {
            const float v = qw4_bf2f(xr[k]);
            xb |= qw4_bits_isfinite(v) ? 0u : 1u;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        xb = simd_max(xb);
        if (lane == 0u) {
            const float xn = sqrt(ss) * (1.0f + 0x1p-10f) + 0x1p-60f;
            tg_xn[r] = xn;
            tg_xbad[r] = xb | (qw4_bits_isfinite(xn) ? 0u : 1u);
        }
    }

    const uint nb = (tg * 8u + sg) * kQw4HsRowsPerSg;
    float acc[kQw4HsRowsPerSg][QW4_MAX_BATCH];
    for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
        for (uint r = 0u; r < QW4_MAX_BATCH; ++r) {
            acc[j][r] = 0.0f;
        }
    }
    for (uint i = 0u; i < CPL; ++i) {
        // The simdgroup's 4 FP8 row chunks for this slice, decoded once (E4M3 * 2^-8 is exact in half). Rows past V
        // are computed on a clamped row and never stored.
        half f[kQw4HsRowsPerSg][16];
        for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
            const uint n = min(nb + j, V - 1u);
            const uint4 v = reinterpret_cast<device const uint4*>(q + ulong(n) * D)[lane + 32u * i];
            qw4_hs_unpack4h(v.x, f[j]);
            qw4_hs_unpack4h(v.y, f[j] + 4);
            qw4_hs_unpack4h(v.z, f[j] + 8);
            qw4_hs_unpack4h(v.w, f[j] + 12);
        }
        for (uint rh = 0u; rh < QW4_MAX_BATCH; rh += 8u) { // compile-time row blocks (acc indices stay static)
            if (rh < R) {                                  // uniform per threadgroup
                threadgroup_barrier(mem_flags::mem_threadgroup); // previous block consumed (and tg_xn written)
                // Stage rows rh .. rh + 7 of slice i: 4-column group c4 -> lane c4 / 4, float4 q = c4 % 4.
                for (uint e = tid; e < 8u * 128u; e += 256u) {
                    const uint r  = e >> 7;
                    const uint c4 = e & 127u;
                    if (rh + r < R) {
                        const uint2 b = *reinterpret_cast<device const uint2*>(x + ulong(rh + r) * p.x_stride +
                                                                              i * 512u + c4 * 4u);
                        xs[r][c4 & 3u][c4 >> 2] = float4(as_type<float>(b.x << 16), as_type<float>(b.x & 0xFFFF0000u),
                                                         as_type<float>(b.y << 16), as_type<float>(b.y & 0xFFFF0000u));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint rr = 0u; rr < 8u; ++rr) {
                    const uint r = rh + rr;
                    if (r < R) {
                        const float4 x0 = xs[rr][0][lane];
                        const float4 x1 = xs[rr][1][lane];
                        const float4 x2 = xs[rr][2][lane];
                        const float4 x3 = xs[rr][3][lane];
                        const float xf[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                              x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
                        for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
                            float a = acc[j][r];
                            for (uint e = 0u; e < 16u; ++e) {
                                a = fma(float(f[j][e]), xf[e], a);
                            }
                            acc[j][r] = a;
                        }
                    }
                }
            }
        }
    }

    uint key[QW4_MAX_BATCH];
    for (uint r = 0u; r < QW4_MAX_BATCH; ++r) {
        key[r] = 0x00000001u; // empty / all-forced simdgroup: neutral minimum
    }
    for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
        const uint n = nb + j;
        if (n < V) {
            const float sn = scale[n];
            const float en = err[n];
            for (uint r = 0u; r < QW4_MAX_BATCH; ++r) {
                if (r < R) {
                    const float s = simd_sum(acc[j][r]);
                    const float a = s * (sn * 256.0f);
                    const float bnd = (tg_xn[r] * en + fabs(a) * 0x1p-16f + (sn + 1.0f) * 0x1p-100f) * (1.0f + 0x1p-12f);
                    const float lo = a - bnd;
                    const float h = a + bnd;
                    const bool rb = !qw4_bits_isfinite(lo) || !qw4_bits_isfinite(h) || !qw4_bits_isfinite(a);
                    if (lane == 0u) {
                        hi[ulong(r) * V + n] = rb ? as_type<float>(0x7F800000u) : h;
                    }
                    if (!rb) {
                        key[r] = max(key[r], qw4_hs_key(lo));
                    }
                }
            }
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < QW4_MAX_BATCH; ++r) {
            tg_key[sg][r] = key[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        const uint r = tid;
        uint k = tg_key[0][r];
        for (uint s = 1u; s < 8u; ++s) {
            k = max(k, tg_key[s][r]);
        }
        blk[r * p.n_blocks + tg] = (tg_xbad[r] != 0u) ? kQw4HsBadKey : k;
    }
}

#define QW4_HSB_SIG                                                                                         \
    device const ushort*, device const uchar*, device const float*, device const float*, device float*,    \
    device uint*, constant Qw4HeadScreenBatchParams&, uint, uint, uint, uint
template [[host_name("qw4_head_screen_fp8_batch_c1")]] kernel void qw4_head_screen_fp8_batch<1u>(QW4_HSB_SIG);
template [[host_name("qw4_head_screen_fp8_batch_c2")]] kernel void qw4_head_screen_fp8_batch<2u>(QW4_HSB_SIG);
template [[host_name("qw4_head_screen_fp8_batch_c4")]] kernel void qw4_head_screen_fp8_batch<4u>(QW4_HSB_SIG);
#undef QW4_HSB_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_collect_batch: row tg.y == qw4_head_screen_collect on its slices. Threadgroup (0, 0) also
// resets the gather's indirect arguments to {0, R, 1} (qw4_head_screen_compact_batch atomically maxes x).
// Buffers: 0 hi [R, V] | 1 blk [R, n_blocks] | 2 cand [R, n_chunks, cap] | 3 ccnt [R, n_chunks] | 4 ind U32 [3]
// 5 params. Grid (n_chunks, R) x 256.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_head_screen_collect_batch(
    device const float*                hi_all  [[buffer(0)]],
    device const uint*                 blk_all [[buffer(1)]],
    device uint*                       cand    [[buffer(2)]],
    device uint*                       ccnt    [[buffer(3)]],
    device uint*                       ind     [[buffer(4)]],
    constant Qw4HeadScreenBatchParams& p       [[buffer(5)]],
    uint2                              tg2     [[threadgroup_position_in_grid]],
    uint                               tid     [[thread_index_in_threadgroup]],
    uint                               sg      [[simdgroup_index_in_threadgroup]],
    uint                               lane    [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_a[8];
    threadgroup uint tg_b[8];
    const uint tg = tg2.x;
    const uint row = tg2.y;
    if (tg == 0u && row == 0u && tid == 0u) {
        ind[0] = 0u;
        ind[1] = p.rows;
        ind[2] = 1u;
    }
    if (row >= p.rows) {
        return; // uniform per threadgroup
    }
    device const float* hi  = hi_all + ulong(row) * p.vocab;
    device const uint*  blk = blk_all + row * p.n_blocks;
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
    const uint cslot = row * p.n_chunks + tg;
    if (B != 0u) {
        if (tid == 0u) {
            ccnt[cslot] = 0xFFFFFFFFu;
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
            cand[cslot * p.cand_cap + pos] = n;
            ++pos;
        }
    }
    if (tid == 0u) {
        ccnt[cslot] = all;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_screen_compact_batch: row tg.y == qw4_head_screen_compact on its slices; the gather's indirect x
// count is the atomic max over rows of ceil(count_r / 8) (ind reset by the collect stage).
// Buffers: 0 cand | 1 ccnt | 2 list [R, cap] | 3 hdr [R, 4] | 4 ind U32 [3] | 5 params. Grid (1, R) x 64.
// ---------------------------------------------------------------------------------------------------------
kernel void qw4_head_screen_compact_batch(
    device const uint*                 cand_all [[buffer(0)]],
    device const uint*                 ccnt_all [[buffer(1)]],
    device uint*                       list_all [[buffer(2)]],
    device uint*                       hdr_all  [[buffer(3)]],
    device uint*                       ind      [[buffer(4)]],
    constant Qw4HeadScreenBatchParams& p        [[buffer(5)]],
    uint2                              tg2      [[threadgroup_position_in_grid]],
    uint                               tid      [[thread_index_in_threadgroup]])
{
    threadgroup uint tg_off[65];
    threadgroup uint tg_flag[1];
    const uint row = tg2.y;
    if (row >= p.rows) {
        return;
    }
    device const uint* cand = cand_all + row * p.n_chunks * p.cand_cap;
    device const uint* ccnt = ccnt_all + row * p.n_chunks;
    device uint*       list = list_all + row * p.cand_cap;
    device uint*       hdr  = hdr_all + row * 4u;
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
        atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(ind), (count + 7u) / 8u,
                                  memory_order_relaxed);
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

// =========================================================================================================
// M5 Q4-g64 MTP draft head (APPROXIMATE: a draft proposal only; every drafted token is still verified by the
// exact target lm_head, so it can never change greedy output — T = 0 spec off == on).
// qw4_head_quantize_q4_g64: per row n, per 64-column group g: s = half(amax / 7) (0 for an all-zero, non-finite
//   or half-overflowing group), q = clamp(rint(w / float(s)), -7, 7) as a signed 4-bit nibble (element 2i in the
//   low nibble of byte i). Storage: q4 U8 [V, D / 2] + scales F16 [V, D / 64]; 64-bit element / byte indexing.
// Buffers: 0 W BF16 [V, D] | 1 q4 U8 | 2 scales F16 | 3 params. Grid ceil(V * D / 64 / 256) x 256 (one group
// per thread).
// =========================================================================================================
kernel void qw4_head_quantize_q4_g64(
    device const ushort*    w     [[buffer(0)]],
    device uchar*           q4    [[buffer(1)]],
    device half*            sc    [[buffer(2)]],
    constant Qw4HeadQ4Params& p   [[buffer(3)]],
    uint                    gid   [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong e0 = ulong(gid) * 64ul;       // first element of the group (V * D < 2^64)
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + e0);
    uint amax = 0u;
    uint bad = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        const uint4 v = w4[i];
        const uint wv[4] = {v.x, v.y, v.z, v.w};
        for (uint k = 0u; k < 4u; ++k) {
            const uint a0 = wv[k] & 0x7FFFu;
            const uint a1 = (wv[k] >> 16) & 0x7FFFu;
            bad |= (a0 >= 0x7F80u || a1 >= 0x7F80u) ? 1u : 0u;
            amax = max(amax, max(a0, a1));
        }
    }
    const float amax_f = as_type<float>(amax << 16);
    const half  sh = half(amax_f * (1.0f / 7.0f));
    const float sf = float(sh);
    const bool  ok = bad == 0u && amax != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    const float inv = ok ? 1.0f / sf : 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    device uint4* o4 = reinterpret_cast<device uint4*>(q4 + e0 / 2ul);
    for (uint i = 0u; i < 2u; ++i) {
        uint words[4];
        for (uint k = 0u; k < 4u; ++k) {
            const uint4 v = w4[i * 4u + k];
            const uint wv[4] = {v.x, v.y, v.z, v.w};
            uint word = 0u;
            for (uint m = 0u; m < 4u; ++m) {
                const float f0 = as_type<float>(wv[m] << 16);
                const float f1 = as_type<float>(wv[m] & 0xFFFF0000u);
                const int q0 = ok ? int(clamp(rint(f0 * inv), -7.0f, 7.0f)) : 0;
                const int q1 = ok ? int(clamp(rint(f1 * inv), -7.0f, 7.0f)) : 0;
                word |= ((uint(q0) & 0xFu) | ((uint(q1) & 0xFu) << 4)) << (8u * m);
            }
            words[k] = word;
        }
        o4[i] = uint4(words[0], words[1], words[2], words[3]);
    }
}

// Lowest-id greedy order (NaN loses to every number, ties -> lowest id); integer NaN test (fast-math TU).
static inline bool qw4_q4_better(float va, uint ia, float vb, uint ib) {
    const bool na = qw4_bits_isnan(va);
    const bool nb = qw4_bits_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (!na && va != vb) {
        return va > vb;
    }
    return ia < ib;
}

// 8 signed nibbles of a word -> float (element 2i = low nibble of byte i).
static inline void qw4_q4_unpack8(uint w, thread float* f) {
    for (uint i = 0u; i < 8u; ++i) {
        f[i] = float(int(w << (28u - 4u * i)) >> 28);
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q4_argmax_stage1<CPL>: 1-row Q4-g64 GEMV fused with a per-threadgroup greedy pick (no V-sized
// logit buffer). Lane l owns 16-column chunks c = l + 32 i (i < CPL = D / 512; x in registers); chunk c uses
// group scale c / 4. 8 simdgroups x 8 vocab rows = 64 rows per threadgroup.
// Buffers: 0 x BF16 [D] | 1 q4 U8 [V, D / 2] | 2 scales F16 [V, D / 64] | 3 blk_val F32 [n_blocks]
//          4 blk_id U32 [n_blocks] | 5 params. Grid n_blocks = ceil(V / 64) x 256.
// ---------------------------------------------------------------------------------------------------------
constant uint kQw4Q4RowsPerSg = 8u;

template <uint CPL>
kernel void qw4_head_q4_argmax_stage1(
    device const ushort*      x       [[buffer(0)]],
    device const uchar*       q4      [[buffer(1)]],
    device const half*        sc      [[buffer(2)]],
    device float*             blk_val [[buffer(3)]],
    device uint*              blk_id  [[buffer(4)]],
    constant Qw4HeadQ4Params& p       [[buffer(5)]],
    uint                      tg      [[threadgroup_position_in_grid]],
    uint                      sg      [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    float xf[CPL][16];
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        qw4_unpack8(x4[0], xf[i]);
        qw4_unpack8(x4[1], xf[i] + 8);
    }
    const ulong rb = ulong(p.d) / 2ul;   // bytes per q4 row
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    const uint n0 = (tg * 8u + sg) * kQw4Q4RowsPerSg;
    for (uint j = 0u; j < kQw4Q4RowsPerSg; ++j) {
        const uint n = n0 + j;
        if (n < p.vocab) { // uniform per simdgroup
            device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(n) * rb);
            device const half*  sr = sc + ulong(n) * p.groups;
            float acc = 0.0f;
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                const uint2 v = qr[c];
                float f[16];
                qw4_q4_unpack8(v.x, f);
                qw4_q4_unpack8(v.y, f + 8);
                float d = 0.0f;
                for (uint e = 0u; e < 16u; ++e) {
                    d = fma(f[e], xf[i][e], d);
                }
                acc = fma(d, float(sr[c >> 2]), acc);
            }
            const float s = simd_sum(acc);
            if (qw4_q4_better(s, n, bv, bi)) {
                bv = s;
                bi = n;
            }
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        blk_val[tg] = wv;
        blk_id[tg] = wi;
    }
}

#define QW4_Q4S1_SIG                                                                                        \
    device const ushort*, device const uchar*, device const half*, device float*, device uint*,            \
    constant Qw4HeadQ4Params&, uint, uint, uint
template [[host_name("qw4_head_q4_argmax_stage1_c1")]] kernel void qw4_head_q4_argmax_stage1<1u>(QW4_Q4S1_SIG);
template [[host_name("qw4_head_q4_argmax_stage1_c2")]] kernel void qw4_head_q4_argmax_stage1<2u>(QW4_Q4S1_SIG);
template [[host_name("qw4_head_q4_argmax_stage1_c4")]] kernel void qw4_head_q4_argmax_stage1<4u>(QW4_Q4S1_SIG);
#undef QW4_Q4S1_SIG

// qw4_head_q4_argmax_stage2: greedy pick over the stage-1 block winners (lowest id on ties, NaN loses).
// Buffers: 0 blk_val F32 [n_blocks] | 1 blk_id U32 | 2 out_id I32 [1] | 3 out_val F32 [1] | 4 params. Grid 1 x 1024.
kernel void qw4_head_q4_argmax_stage2(
    device const float*       blk_val [[buffer(0)]],
    device const uint*        blk_id  [[buffer(1)]],
    device int*               out_id  [[buffer(2)]],
    device float*             out_val [[buffer(3)]],
    constant Qw4HeadQ4Params& p       [[buffer(4)]],
    uint                      tid     [[thread_index_in_threadgroup]],
    uint                      sg      [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[32];
    threadgroup uint  ti[32];
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.n_blocks; i += 1024u) {
        if (qw4_q4_better(blk_val[i], blk_id[i], bv, bi)) {
            bv = blk_val[i];
            bi = blk_id[i];
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (qw4_q4_better(ov, oi, bv, bi)) {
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
        for (uint s = 1u; s < 32u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        out_id[0] = int(wi);
        out_val[0] = wv;
    }
}

// =========================================================================================================
// P6m: contiguous vocabulary-shortlist Q4-g64 MTP draft argmax (APPROXIMATE draft head, like the full-vocab one).
// The draft pick is restricted to V_s shortlisted token ids (e.g. the V_s most frequent tokens): their Q4 rows are
// gathered once into a contiguous [V_s, D / 2] + [V_s, D / 64] table, so a draft step streams V_s instead of V rows.
// The winner is reported as its GLOBAL token id, and exact ties break toward the lowest GLOBAL id (shortlist order
// is irrelevant), i.e. the result is 0-bit the full-vocab Q4 argmax restricted to the shortlisted set.
// =========================================================================================================
struct Qw4HeadQ4ShortlistParams {
    uint vocab;     // full vocabulary V (shortlist id bounds guard)
    uint shortlist; // V_s shortlisted rows (<= vocab)
    uint d;         // hidden size D (% 64 == 0 for the build; 512 / 1024 / 2048 for stage1_c1 / c2 / c4)
    uint n_blocks;  // ceil(V_s / 64) stage-1 threadgroups (unused by the build)
};
static_assert(sizeof(Qw4HeadQ4ShortlistParams) == 16, "Qw4HeadQ4ShortlistParams layout");

// qw4_head_q4_shortlist_build: q4_dst[i] = q4_src[ids[i]], sc_dst[i] = sc_src[ids[i]] (raw bits, uint4 / 2-byte
// copies); ids[i] >= vocab writes an all-zero row (zero nibbles, +0 scales) and never reads the source.
// Buffers: 0 q4_src U8 [V, D / 2] | 1 sc_src F16 [V, D / 64] | 2 ids U32 [V_s] | 3 q4_dst U8 [V_s, D / 2]
//          4 sc_dst F16 [V_s, D / 64] | 5 params.  16-byte aligned q4 views. Grid ceil(V_s / 8) x 256 (one row per
// simdgroup).
kernel void qw4_head_q4_shortlist_build(
    device const uchar*              q4_src [[buffer(0)]],
    device const ushort*             sc_src [[buffer(1)]],
    device const uint*               ids    [[buffer(2)]],
    device uchar*                    q4_dst [[buffer(3)]],
    device ushort*                   sc_dst [[buffer(4)]],
    constant Qw4HeadQ4ShortlistParams& p    [[buffer(5)]],
    uint                             tg     [[threadgroup_position_in_grid]],
    uint                             sg     [[simdgroup_index_in_threadgroup]],
    uint                             lane   [[thread_index_in_simdgroup]])
{
    const uint idx = tg * 8u + sg;
    if (idx >= p.shortlist) {
        return; // uniform per simdgroup (no barriers)
    }
    const uint gid = ids[idx];
    const uint nq = p.d >> 5;     // uint4 per q4 row (D / 2 bytes)
    const uint groups = p.d >> 6; // scales per row
    device uint4*  q4_row = reinterpret_cast<device uint4*>(q4_dst + ulong(idx) * ulong(p.d >> 1));
    device ushort* sc_row = sc_dst + ulong(idx) * ulong(groups);
    if (gid < p.vocab) {
        device const uint4*  q4_in = reinterpret_cast<device const uint4*>(q4_src + ulong(gid) * ulong(p.d >> 1));
        device const ushort* sc_in = sc_src + ulong(gid) * ulong(groups);
        for (uint i = lane; i < nq; i += 32u) {
            q4_row[i] = q4_in[i];
        }
        for (uint g = lane; g < groups; g += 32u) {
            sc_row[g] = sc_in[g];
        }
    } else {
        for (uint i = lane; i < nq; i += 32u) {
            q4_row[i] = uint4(0u);
        }
        for (uint g = lane; g < groups; g += 32u) {
            sc_row[g] = ushort(0);
        }
    }
}

// qw4_head_q4_shortlist_argmax_stage1<CPL>: qw4_head_q4_argmax_stage1 over the contiguous shortlist table (identical
// x registers, per-row Q4 dot, simd_sum and 64-rows-per-threadgroup layout); shortlist row idx competes as global id
// ids[idx] (rows with ids[idx] >= vocab are skipped). Output block winners carry GLOBAL ids, so the unchanged
// qw4_head_q4_argmax_stage2 (Qw4HeadQ4Params{vocab, d, d / 64, n_blocks}) finishes the pick.
// Buffers: 0 x BF16 [D] | 1 q4 U8 [V_s, D / 2] | 2 scales F16 [V_s, D / 64] | 3 ids U32 [V_s]
//          4 blk_val F32 [n_blocks] | 5 blk_id U32 [n_blocks] | 6 params. Grid n_blocks = ceil(V_s / 64) x 256.
template <uint CPL>
kernel void qw4_head_q4_shortlist_argmax_stage1(
    device const ushort*             x       [[buffer(0)]],
    device const uchar*              q4      [[buffer(1)]],
    device const half*               sc      [[buffer(2)]],
    device const uint*               ids     [[buffer(3)]],
    device float*                    blk_val [[buffer(4)]],
    device uint*                     blk_id  [[buffer(5)]],
    constant Qw4HeadQ4ShortlistParams& p     [[buffer(6)]],
    uint                             tg      [[threadgroup_position_in_grid]],
    uint                             sg      [[simdgroup_index_in_threadgroup]],
    uint                             lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    float xf[CPL][16];
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        qw4_unpack8(x4[0], xf[i]);
        qw4_unpack8(x4[1], xf[i] + 8);
    }
    const ulong rb = ulong(p.d) / 2ul;   // bytes per q4 row
    const uint groups = p.d >> 6;
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    const uint n0 = (tg * 8u + sg) * kQw4Q4RowsPerSg;
    for (uint j = 0u; j < kQw4Q4RowsPerSg; ++j) {
        const uint idx = n0 + j;
        if (idx < p.shortlist) { // uniform per simdgroup
            const uint gid = ids[idx];
            if (gid < p.vocab) {
                device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(idx) * rb);
                device const half*  sr = sc + ulong(idx) * groups;
                float acc = 0.0f;
                for (uint i = 0u; i < CPL; ++i) {
                    const uint c = lane + 32u * i;
                    const uint2 v = qr[c];
                    float f[16];
                    qw4_q4_unpack8(v.x, f);
                    qw4_q4_unpack8(v.y, f + 8);
                    float d = 0.0f;
                    for (uint e = 0u; e < 16u; ++e) {
                        d = fma(f[e], xf[i][e], d);
                    }
                    acc = fma(d, float(sr[c >> 2]), acc);
                }
                const float s = simd_sum(acc);
                if (qw4_q4_better(s, gid, bv, bi)) {
                    bv = s;
                    bi = gid;
                }
            }
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        blk_val[tg] = wv;
        blk_id[tg] = wi;
    }
}

#define QW4_Q4SL1_SIG                                                                                       \
    device const ushort*, device const uchar*, device const half*, device const uint*, device float*,      \
    device uint*, constant Qw4HeadQ4ShortlistParams&, uint, uint, uint
template [[host_name("qw4_head_q4_shortlist_argmax_stage1_c1")]]
kernel void qw4_head_q4_shortlist_argmax_stage1<1u>(QW4_Q4SL1_SIG);
template [[host_name("qw4_head_q4_shortlist_argmax_stage1_c2")]]
kernel void qw4_head_q4_shortlist_argmax_stage1<2u>(QW4_Q4SL1_SIG);
template [[host_name("qw4_head_q4_shortlist_argmax_stage1_c4")]]
kernel void qw4_head_q4_shortlist_argmax_stage1<4u>(QW4_Q4SL1_SIG);
#undef QW4_Q4SL1_SIG

// Integer-keyed exact total ordering matching qw4_q4_better across all IEEE-754 floats (NaN loses, ties -> lowest id).
static inline bool qw4_top16_better(float va, uint ia, float vb, uint ib) {
    const bool na = qw4_bits_isnan(va);
    const bool nb = qw4_bits_isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na) {
        return false;
    }
    const uint ka = qw4_hs_key(va);
    const uint kb = qw4_hs_key(vb);
    if (ka != kb) {
        return ka > kb;
    }
    return ia < ib;
}

// Exact IEEE fp16 -> fp32 via integer bit decoding (fast-math safe for subnormals / Inf / NaN).
static inline float qw4_head_f16(ushort h) {
    const uint s = uint(h >> 15) << 31;
    const uint e = (uint(h) >> 10) & 31u;
    const uint m = uint(h) & 1023u;
    uint f;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        const uint p = 31u - clz(m);
        f = s | ((p + 103u) << 23) | ((m << (23u - p)) & 0x7FFFFFu);
    }
    return as_type<float>(f);
}

// Quantize FITQ plain8 (u8 - 128) * unit * f16(s_row[n]) -> Q4-g64 (same U8 q4 + F16 scale layout).
// Buffers: 0 w_u8 U8 [V, D] | 1 s_row F16 [V] | 2 q4 U8 [V, D / 2] | 3 scales F16 [V, D / 64] | 4 params.
kernel void qw4_head_quantize_q4_g64_plain8(
    device const uchar*           w_u8 [[buffer(0)]],
    device const ushort*          s_row [[buffer(1)]],
    device uchar*                 q4   [[buffer(2)]],
    device half*                  sc   [[buffer(3)]],
    constant Qw4HeadQ4Plain8Params& p  [[buffer(4)]],
    uint                          gid  [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong n = ulong(gid) / ulong(p.groups);
    const ulong g = ulong(gid) % ulong(p.groups);
    const ushort sr_bits = s_row[n];
    const float sr_f = qw4_head_f16(sr_bits);
    const float scale = p.unit * sr_f;
    const bool sr_ok = (sr_bits & 0x7C00u) != 0x7C00u && qw4_bits_isfinite(scale);
    const ulong e0 = n * ulong(p.d) + g * 64ul;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w_u8 + e0);
    uint words[16];
    uint amax_q = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint4 v = w4[i];
        words[i * 4u + 0u] = v.x;
        words[i * 4u + 1u] = v.y;
        words[i * 4u + 2u] = v.z;
        words[i * 4u + 3u] = v.w;
    }
    for (uint i = 0u; i < 16u; ++i) {
        const uint w = words[i];
        for (uint b = 0u; b < 4u; ++b) {
            const int q = int((w >> (8u * b)) & 0xFFu) - 128;
            amax_q = max(amax_q, uint(q < 0 ? -q : q));
        }
    }
    const float amax = float(amax_q) * fabs(scale);
    const half  sh = half(amax * (1.0f / 7.0f));
    const float sf = float(sh);
    const bool  ok = sr_ok && amax_q != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    const float inv = ok ? (scale / sf) : 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    device uint4* o4 = reinterpret_cast<device uint4*>(q4 + e0 / 2ul);
    for (uint i = 0u; i < 2u; ++i) {
        uint out_words[4];
        for (uint k = 0u; k < 4u; ++k) {
            const uint w0 = words[i * 8u + k * 2u + 0u];
            const uint w1 = words[i * 8u + k * 2u + 1u];
            uint ow = 0u;
            for (uint m = 0u; m < 2u; ++m) {
                const int d0 = int((w0 >> (16u * m)) & 0xFFu) - 128;
                const int d1 = int((w0 >> (16u * m + 8u)) & 0xFFu) - 128;
                const int q0 = ok ? int(clamp(rint(float(d0) * inv), -7.0f, 7.0f)) : 0;
                const int q1 = ok ? int(clamp(rint(float(d1) * inv), -7.0f, 7.0f)) : 0;
                ow |= ((uint(q0) & 0xFu) | ((uint(q1) & 0xFu) << 4)) << (8u * m);
            }
            for (uint m = 0u; m < 2u; ++m) {
                const int d0 = int((w1 >> (16u * m)) & 0xFFu) - 128;
                const int d1 = int((w1 >> (16u * m + 8u)) & 0xFFu) - 128;
                const int q0 = ok ? int(clamp(rint(float(d0) * inv), -7.0f, 7.0f)) : 0;
                const int q1 = ok ? int(clamp(rint(float(d1) * inv), -7.0f, 7.0f)) : 0;
                ow |= ((uint(q0) & 0xFu) | ((uint(q1) & 0xFu) << 4)) << (8u * (2u + m));
            }
            out_words[k] = ow;
        }
        o4[i] = uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    }
}

// Multi-row (1..7) Q4-g64 GEMV outputting FP32 logits [rows, V] in ONE weight pass.
// Buffers: 0 x BF16 [rows, D] | 1 q4 U8 [V, D/2] | 2 scales F16 [V, D/64] | 3 logits F32 [rows, V] | 4 params.
template <uint CPL>
kernel void qw4_head_q4_gemv(
    device const ushort*      x      [[buffer(0)]],
    device const uchar*       q4     [[buffer(1)]],
    device const half*        sc     [[buffer(2)]],
    device float*             logits [[buffer(3)]],
    constant Qw4HeadQ4Params& p      [[buffer(4)]],
    uint                      tg     [[threadgroup_position_in_grid]],
    uint                      sg     [[simdgroup_index_in_threadgroup]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    const uint rows = min(p.n_blocks, 7u);
    if (rows == 0u) {
        return;
    }
    const ulong rb = ulong(p.d) / 2ul;
    const uint n0 = (tg * 8u + sg) * kQw4Q4RowsPerSg;
    for (uint j = 0u; j < kQw4Q4RowsPerSg; ++j) {
        const uint n = n0 + j;
        if (n < p.vocab) {
            device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(n) * rb);
            device const half*  sr = sc + ulong(n) * p.groups;
            float acc[7];
            for (uint r = 0u; r < rows; ++r) {
                acc[r] = 0.0f;
            }
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                const uint2 v = qr[c];
                float f[16];
                qw4_q4_unpack8(v.x, f);
                qw4_q4_unpack8(v.y, f + 8);
                const float s = float(sr[c >> 2]);
                for (uint r = 0u; r < rows; ++r) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(
                        x + ulong(r) * ulong(p.d) + ulong(c) * 16ul);
                    float xf[16];
                    qw4_unpack8(x4[0], xf);
                    qw4_unpack8(x4[1], xf + 8);
                    float d = 0.0f;
                    for (uint e = 0u; e < 16u; ++e) {
                        d = fma(f[e], xf[e], d);
                    }
                    acc[r] = fma(d, s, acc[r]);
                }
            }
            for (uint r = 0u; r < rows; ++r) {
                const float tot = simd_sum(acc[r]);
                if (lane == 0u) {
                    logits[ulong(r) * ulong(p.vocab) + n] = tot;
                }
            }
        }
    }
}

#define QW4_Q4G_SIG                                                                                        \
    device const ushort*, device const uchar*, device const half*, device float*,                          \
    constant Qw4HeadQ4Params&, uint, uint, uint
template [[host_name("qw4_head_q4_gemv_c1")]] kernel void qw4_head_q4_gemv<1u>(QW4_Q4G_SIG);
template [[host_name("qw4_head_q4_gemv_c2")]] kernel void qw4_head_q4_gemv<2u>(QW4_Q4G_SIG);
template [[host_name("qw4_head_q4_gemv_c4")]] kernel void qw4_head_q4_gemv<4u>(QW4_Q4G_SIG);
#undef QW4_Q4G_SIG

// ---------------------------------------------------------------------------------------------------------
// Exact Q4-g64 HeadScreen for DynamoQ WHT-INT8 lm_head (greedy 1-row steps, C_cap = 64).
// xt is ALREADY in the WHT-128 rotated FP32 basis (H_128(σ_lm ⊙ x)), and (q4, sc) are in the same basis.
// Buffers: 0 xt F32 [D] | 1 q4 U8 [V, D/2] | 2 sc F16 [V, D/64] | 3 err F32 [V] | 4 hi F32 [V]
//          5 blk U32 [n_blocks] | 6 Qw4HeadScreenParams. Grid n_blocks = ceil(V / 32) x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint CPL>
kernel void qw4_dq_head_screen_q4(
    device const float*           xt   [[buffer(0)]],
    device const uchar*           q4   [[buffer(1)]],
    device const half*            sc   [[buffer(2)]],
    device const float*           err  [[buffer(3)]],
    device float*                 hi   [[buffer(4)]],
    device uint*                  blk  [[buffer(5)]],
    constant Qw4HeadScreenParams& p    [[buffer(6)]],
    uint                          tg   [[threadgroup_position_in_grid]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_key[8];
    threadgroup uint tg_bad[8];
    const uint D = p.d;

    float xf[CPL][16];
    float xs = 0.0f;
    uint xbad = 0u;
    for (uint i = 0u; i < CPL; ++i) {
        device const float4* x4 = reinterpret_cast<device const float4*>(xt + (lane + 32u * i) * 16u);
        const float4 a0 = x4[0];
        const float4 a1 = x4[1];
        const float4 a2 = x4[2];
        const float4 a3 = x4[3];
        xf[i][0]  = a0.x; xf[i][1]  = a0.y; xf[i][2]  = a0.z; xf[i][3]  = a0.w;
        xf[i][4]  = a1.x; xf[i][5]  = a1.y; xf[i][6]  = a1.z; xf[i][7]  = a1.w;
        xf[i][8]  = a2.x; xf[i][9]  = a2.y; xf[i][10] = a2.z; xf[i][11] = a2.w;
        xf[i][12] = a3.x; xf[i][13] = a3.y; xf[i][14] = a3.z; xf[i][15] = a3.w;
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
    const ulong rb = ulong(D) / 2ul;
    const uint groups = D / 64u;
    const uint nb = (tg * 8u + sg) * kQw4HsRowsPerSg;
    for (uint j = 0u; j < kQw4HsRowsPerSg; ++j) {
        const uint n = nb + j;
        if (n >= p.vocab) {
            break; // uniform
        }
        device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(n) * rb);
        device const ushort* sr = reinterpret_cast<device const ushort*>(sc) + ulong(n) * groups;
        float acc = 0.0f;
        for (uint i = 0u; i < CPL; ++i) {
            const uint c = lane + 32u * i;
            const uint2 v = qr[c];
            float f[16];
            qw4_q4_unpack8(v.x, f);
            qw4_q4_unpack8(v.y, f + 8);
            float d = 0.0f;
            for (uint e = 0u; e < 16u; ++e) {
                d = fma(f[e], xf[i][e], d);
            }
            acc = fma(d, qw4_head_f16(sr[c >> 2]), acc);
        }
        const float a = simd_sum(acc);
        const float bnd = (xn * err[n] + fabs(a) * 0x1p-16f + 0x1p-100f) * (1.0f + 0x1p-12f);
        const float lo = a - bnd;
        const float h = a + bnd;
        const bool rb_row = !qw4_bits_isfinite(lo) || !qw4_bits_isfinite(h) || !qw4_bits_isfinite(a);
        if (lane == 0u) {
            hi[n] = rb_row ? as_type<float>(0x7F800000u) : h;
        }
        if (!rb_row) {
            key = any ? max(key, qw4_hs_key(lo)) : qw4_hs_key(lo);
            any = true;
        }
    }
    if (lane == 0u) {
        tg_key[sg] = any ? key : 0x00000001u;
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

#define QW4_DQ_HS_SIG                                                                                       \
    device const float*, device const uchar*, device const half*, device const float*, device float*,      \
    device uint*, constant Qw4HeadScreenParams&, uint, uint, uint
template [[host_name("qw4_dq_head_screen_q4_c1")]] kernel void qw4_dq_head_screen_q4<1u>(QW4_DQ_HS_SIG);
template [[host_name("qw4_dq_head_screen_q4_c2")]] kernel void qw4_dq_head_screen_q4<2u>(QW4_DQ_HS_SIG);
template [[host_name("qw4_dq_head_screen_q4_c4")]] kernel void qw4_dq_head_screen_q4<4u>(QW4_DQ_HS_SIG);
#undef QW4_DQ_HS_SIG

// Exact GPU top-16 Stage 1: grid (n_blocks, rows) x 256 -> per-block sorted top-16 (blk_val, blk_id).
kernel void qw4_logits_top16_stage1(
    device const float*      logits  [[buffer(0)]],
    device float*            blk_val [[buffer(1)]],
    device uint*             blk_id  [[buffer(2)]],
    constant Qw4Top16Params& p       [[buffer(3)]],
    uint2                    tg      [[threadgroup_position_in_grid]],
    uint                     tid     [[thread_index_in_threadgroup]],
    uint                     sg      [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]])
{
    const uint row = tg.y;
    if (row >= p.rows || tg.x >= p.n_blocks) {
        return;
    }
    const uint per_blk = (p.vocab + p.n_blocks - 1u) / p.n_blocks;
    const uint b0 = tg.x * per_blk;
    const uint b1 = min(b0 + per_blk, p.vocab);
    device const float* lr = logits + ulong(row) * ulong(p.vocab);
    device float* out_bv = blk_val + (ulong(row) * ulong(p.n_blocks) + tg.x) * 16ul;
    device uint*  out_bi = blk_id  + (ulong(row) * ulong(p.n_blocks) + tg.x) * 16ul;
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    threadgroup float win_val_tg;
    threadgroup uint  win_id_tg;
    const float nan_f = as_type<float>(0x7FC00000u);

    if (per_blk <= 1024u) {
        float lv[4];
        uint  li[4];
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            const uint idx = b0 + tid + s * 256u;
            if (idx < b1) {
                lv[s] = lr[idx];
                li[s] = idx;
            } else {
                lv[s] = nan_f;
                li[s] = 0xFFFFFFFFu;
            }
        }
        uint used = 0u;
        for (uint k = 0u; k < 16u; ++k) {
            float bv = nan_f;
            uint  bi = 0xFFFFFFFFu;
            _Pragma("clang loop unroll(full)")
            for (uint s = 0u; s < 4u; ++s) {
                if (((used >> s) & 1u) == 0u && qw4_top16_better(lv[s], li[s], bv, bi)) {
                    bv = lv[s];
                    bi = li[s];
                }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint  oi = simd_shuffle_xor(bi, off);
                if (qw4_top16_better(ov, oi, bv, bi)) {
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
                for (uint s = 1u; s < 8u; ++s) {
                    if (qw4_top16_better(tv[s], ti[s], wv, wi)) {
                        wv = tv[s];
                        wi = ti[s];
                    }
                }
                out_bv[k] = wv;
                out_bi[k] = wi;
                win_id_tg = wi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint wid = win_id_tg;
            if (wid != 0xFFFFFFFFu) {
                _Pragma("clang loop unroll(full)")
                for (uint s = 0u; s < 4u; ++s) {
                    if (li[s] == wid) {
                        used |= (1u << s);
                    }
                }
            }
        }
        return;
    }

    float prev_v = nan_f;
    uint  prev_i = 0xFFFFFFFFu;
    for (uint k = 0u; k < 16u; ++k) {
        if (k > 0u && prev_i == 0xFFFFFFFFu) {
            if (tid == 0u) {
                out_bv[k] = nan_f;
                out_bi[k] = 0xFFFFFFFFu;
            }
            continue;
        }
        float bv = nan_f;
        uint  bi = 0xFFFFFFFFu;
        for (uint idx = b0 + tid; idx < b1; idx += 256u) {
            const float v = lr[idx];
            if (!qw4_bits_isnan(v) && (k == 0u || qw4_top16_better(prev_v, prev_i, v, idx))) {
                if (qw4_top16_better(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (qw4_top16_better(ov, oi, bv, bi)) {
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
            for (uint s = 1u; s < 8u; ++s) {
                if (qw4_top16_better(tv[s], ti[s], wv, wi)) {
                    wv = tv[s];
                    wi = ti[s];
                }
            }
            out_bv[k] = wv;
            out_bi[k] = wi;
            win_val_tg = wv;
            win_id_tg = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev_v = win_val_tg;
        prev_i = win_id_tg;
    }
}

// Exact GPU top-16 Stage 2: grid (1, rows) x 256 -> sorted global top-16 (out_val, out_id) per row.
kernel void qw4_logits_top16_stage2(
    device const float*      blk_val [[buffer(0)]],
    device const uint*       blk_id  [[buffer(1)]],
    device float*            out_val [[buffer(2)]],
    device int*              out_id  [[buffer(3)]],
    constant Qw4Top16Params& p       [[buffer(4)]],
    uint2                    tg      [[threadgroup_position_in_grid]],
    uint                     tid     [[thread_index_in_threadgroup]],
    uint                     sg      [[simdgroup_index_in_threadgroup]],
    uint                     lane    [[thread_index_in_simdgroup]])
{
    const uint row = tg.y;
    if (row >= p.rows) {
        return;
    }
    const float nan_f = as_type<float>(0x7FC00000u);
    device const float* row_bv = blk_val + ulong(row) * ulong(p.n_blocks) * 16ul;
    device const uint*  row_bi = blk_id  + ulong(row) * ulong(p.n_blocks) * 16ul;
    device float* out_v = out_val + ulong(row) * 16ul;
    device int*   out_i = out_id  + ulong(row) * 16ul;
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    threadgroup uint  win_id_tg;
    uint cur = 0u;
    const ulong b_off = ulong(tid) * 16ul;
    const bool active = tid < p.n_blocks;
    for (uint k = 0u; k < 16u; ++k) {
        const float cv = (active && cur < 16u) ? row_bv[b_off + cur] : nan_f;
        const uint  ci = (active && cur < 16u) ? row_bi[b_off + cur] : 0xFFFFFFFFu;
        float bv = cv;
        uint  bi = ci;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (qw4_top16_better(ov, oi, bv, bi)) {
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
            for (uint s = 1u; s < 8u; ++s) {
                if (qw4_top16_better(tv[s], ti[s], wv, wi)) {
                    wv = tv[s];
                    wi = ti[s];
                }
            }
            out_v[k] = wv;
            out_i[k] = int(wi);
            win_id_tg = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (win_id_tg != 0xFFFFFFFFu && ci == win_id_tg && !qw4_bits_isnan(cv)) {
            ++cur;
        }
    }
}

// =========================================================================================================
// P6i: fused Q4-g64 multi-row GEMV + per-block exact top-16 (DFlash2 draft head, rows = 1..7).
// Same per-row arithmetic as qw4_head_q4_gemv<CPL> (identical fma chain, group scale, simd_sum), but the FP32 logits
// never reach memory: a threadgroup owns the contiguous vocab block [tg * per_blk, (tg + 1) * per_blk) (per_blk =
// ceil(vocab / n_blocks) <= 1024, i.e. n_blocks = top16_blocks(vocab): the SAME partition as qw4_logits_top16_stage1),
// each simdgroup walks its slice of <= 128 vocab rows and keeps the logit of vocab row (slice base + 32 s + lane) in
// register cv[row][s] (s < 4); 16 rounds of (lane best -> 32-lane butterfly -> winner retired) give each simdgroup's
// sorted top-16 per row and a final 8-list merge (one simdgroup per row) emits the block's sorted top-16.
// Output (blk_val F32 / blk_id U32 [rows, n_blocks, 16]) matches qw4_head_q4_gemv + qw4_logits_top16_stage1
// (NaN never selected, padding (NaN, 0xFFFFFFFF), ties -> lowest id, -0 == +0) and feeds qw4_logits_top16_stage2.
// Buffers: 0 x BF16 [rows, D] | 1 q4 U8 [V, D / 2] | 2 scales F16 [V, D / 64] | 3 blk_val | 4 blk_id | 5 params (qw4_common.h).
// Grid n_blocks x 256 (n_blocks <= 256 and per_blk <= 1024, i.e. vocab <= 262144; larger vocabs stay 2-pass).
// =========================================================================================================

template <uint CPL>
kernel void qw4_head_q4_top16_stage1(
    device const ushort*           x       [[buffer(0)]],
    device const uchar*            q4      [[buffer(1)]],
    device const half*             sc      [[buffer(2)]],
    device float*                  blk_val [[buffer(3)]],
    device uint*                   blk_id  [[buffer(4)]],
    constant Qw4HeadQ4Top16Params& p       [[buffer(5)]],
    uint                           tg      [[threadgroup_position_in_grid]],
    uint                           sg      [[simdgroup_index_in_threadgroup]],
    uint                           lane    [[thread_index_in_simdgroup]])
{
    threadgroup float sl_v[8 * 7 * 16];
    threadgroup uint  sl_i[8 * 7 * 16];
    const uint rows = min(p.rows, 7u);
    const float nan_f = as_type<float>(0x7FC00000u);
    const uint per_blk = (p.vocab + p.n_blocks - 1u) / p.n_blocks;
    const uint per_sg = (per_blk + 7u) / 8u;
    const uint b0 = tg * per_blk;
    const uint b1 = min(b0 + per_blk, p.vocab);
    const uint s0 = min(b0 + sg * per_sg, b1);
    const uint cnt = min(min(b0 + (sg + 1u) * per_sg, b1) - s0, 128u);

    float cv[7][4];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 7u; ++r) {
        _Pragma("clang loop unroll(full)")
        for (uint s = 0u; s < 4u; ++s) {
            cv[r][s] = nan_f;
        }
    }
    const ulong rb = ulong(p.d) / 2ul;
    const uint groups = p.d / 64u;
    for (uint j = 0u; j < cnt; ++j) { // uniform per simdgroup
        const uint n = s0 + j;
        device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(n) * rb);
        device const half*  sr = sc + ulong(n) * groups;
        float acc[7];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 7u; ++r) {
            acc[r] = 0.0f;
        }
        for (uint i = 0u; i < CPL; ++i) {
            const uint c = lane + 32u * i;
            const uint2 v = qr[c];
            float f[16];
            qw4_q4_unpack8(v.x, f);
            qw4_q4_unpack8(v.y, f + 8);
            const float s = float(sr[c >> 2]);
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 7u; ++r) {
                if (r < rows) {
                    device const uint4* x4 = reinterpret_cast<device const uint4*>(
                        x + ulong(r) * ulong(p.d) + ulong(c) * 16ul);
                    float xf[16];
                    qw4_unpack8(x4[0], xf);
                    qw4_unpack8(x4[1], xf + 8);
                    float d = 0.0f;
                    for (uint e = 0u; e < 16u; ++e) {
                        d = fma(f[e], xf[e], d);
                    }
                    acc[r] = fma(d, s, acc[r]);
                }
            }
        }
        const bool mine = lane == (j & 31u);
        const uint slot = j >> 5;
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 7u; ++r) {
            if (r < rows) {
                const float tot = simd_sum(acc[r]);
                cv[r][0] = (mine && slot == 0u) ? tot : cv[r][0];
                cv[r][1] = (mine && slot == 1u) ? tot : cv[r][1];
                cv[r][2] = (mine && slot == 2u) ? tot : cv[r][2];
                cv[r][3] = (mine && slot == 3u) ? tot : cv[r][3];
            }
        }
    }

    // Per-simdgroup sorted top-16 of every row (rows interleave for ILP).
    for (uint k = 0u; k < 16u; ++k) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 7u; ++r) {
            if (r < rows) {
                float bv = nan_f;
                uint  bi = 0xFFFFFFFFu;
                _Pragma("clang loop unroll(full)")
                for (uint s = 0u; s < 4u; ++s) {
                    const uint id = s0 + s * 32u + lane;
                    if (qw4_top16_better(cv[r][s], id, bv, bi)) {
                        bv = cv[r][s];
                        bi = id;
                    }
                }
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const uint  oi = simd_shuffle_xor(bi, off);
                    if (qw4_top16_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0u) {
                    sl_v[(sg * 7u + r) * 16u + k] = bv;
                    sl_i[(sg * 7u + r) * 16u + k] = bi;
                }
                _Pragma("clang loop unroll(full)")
                for (uint s = 0u; s < 4u; ++s) {
                    cv[r][s] = (s0 + s * 32u + lane == bi) ? nan_f : cv[r][s];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge the 8 simdgroup lists of row `sg` (lane l < 8 owns list l).
    if (sg < rows) {
        const uint r = sg;
        device float* out_bv = blk_val + (ulong(r) * ulong(p.n_blocks) + tg) * 16ul;
        device uint*  out_bi = blk_id  + (ulong(r) * ulong(p.n_blocks) + tg) * 16ul;
        uint cur = 0u;
        for (uint k = 0u; k < 16u; ++k) {
            float hv = nan_f;
            uint  hi = 0xFFFFFFFFu;
            if (lane < 8u && cur < 16u) {
                hv = sl_v[(lane * 7u + r) * 16u + cur];
                hi = sl_i[(lane * 7u + r) * 16u + cur];
            }
            float bv = hv;
            uint  bi = hi;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint  oi = simd_shuffle_xor(bi, off);
                if (qw4_top16_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                out_bv[k] = bv;
                out_bi[k] = bi;
            }
            if (bi != 0xFFFFFFFFu && hi == bi) {
                ++cur;
            }
        }
    }
}

#define QW4_Q4T16_SIG                                                                                       \
    device const ushort*, device const uchar*, device const half*, device float*, device uint*,            \
    constant Qw4HeadQ4Top16Params&, uint, uint, uint
template [[host_name("qw4_head_q4_top16_stage1_c1")]] kernel void qw4_head_q4_top16_stage1<1u>(QW4_Q4T16_SIG);
template [[host_name("qw4_head_q4_top16_stage1_c2")]] kernel void qw4_head_q4_top16_stage1<2u>(QW4_Q4T16_SIG);
template [[host_name("qw4_head_q4_top16_stage1_c4")]] kernel void qw4_head_q4_top16_stage1<4u>(QW4_Q4T16_SIG);
#undef QW4_Q4T16_SIG

// =========================================================================================================
// P6i: Q2-g64 MTP draft head (APPROXIMATE: a draft proposal only; every drafted token is verified by the exact target
// lm_head, so greedy output is unchanged). Group = 64 columns, symmetric 2-bit codes {0, 1, 2, 3} -> {-1.5, -0.5,
// +0.5, +1.5} x scale, 4 codes / byte LSB-first (element 4b + i at bits [2i, 2i + 2) of byte b), scale =
// half(amax / 1.5) (0 for an all-zero, non-finite or half-overflowing group; its codes are 2, i.e. 0xAA bytes).
// Code of a group element w (nearest level, midpoints -s / 0 / +s, ties to the higher code, no division):
//   w < -s -> 0 | w < 0 -> 1 | w < s -> 2 | otherwise 3  (-0 == +0 -> 2).
// Storage: q2 U8 [V, D / 4] + scales F16 [V, D / 64] (V * D / 4 + V * D / 32 bytes). Structs in qw4_common.h.
// =========================================================================================================

static inline uint qw4_q2_code(float w, float sf) {
    return (w < -sf) ? 0u : ((w < 0.0f) ? 1u : ((w < sf) ? 2u : 3u));
}

// qw4_head_quantize_q2_bf16. Buffers: 0 W BF16 [V, D] | 1 q2 U8 [V, D / 4] | 2 scales F16 [V, D / 64] | 3 params.
// Grid ceil(V * D / 64 / 256) x 256 (one 64-group per thread; output word o = elements 16 o .. 16 o + 15).
kernel void qw4_head_quantize_q2_bf16(
    device const ushort*      w   [[buffer(0)]],
    device uchar*             q2  [[buffer(1)]],
    device half*              sc  [[buffer(2)]],
    constant Qw4HeadQ2Params& p   [[buffer(3)]],
    uint                      gid [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong e0 = ulong(gid) * 64ul;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + e0);
    uint amax = 0u;
    uint bad = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        const uint4 v = w4[i];
        const uint wv[4] = {v.x, v.y, v.z, v.w};
        for (uint k = 0u; k < 4u; ++k) {
            const uint a0 = wv[k] & 0x7FFFu;
            const uint a1 = (wv[k] >> 16) & 0x7FFFu;
            bad |= (a0 >= 0x7F80u || a1 >= 0x7F80u) ? 1u : 0u;
            amax = max(amax, max(a0, a1));
        }
    }
    const float amax_f = as_type<float>(amax << 16);
    const half  sh = half(precise::divide(amax_f, 1.5f));
    const float sf = float(sh);
    const bool  ok = bad == 0u && amax != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    device uint4* o4 = reinterpret_cast<device uint4*>(q2 + e0 / 4ul);
    uint words[4];
    for (uint o = 0u; o < 4u; ++o) {
        uint word = 0u;
        for (uint m = 0u; m < 2u; ++m) {
            const uint4 v = w4[o * 2u + m];
            const uint wv[4] = {v.x, v.y, v.z, v.w};
            for (uint k = 0u; k < 4u; ++k) {
                const uint c0 = ok ? qw4_q2_code(as_type<float>(wv[k] << 16), sf) : 2u;
                const uint c1 = ok ? qw4_q2_code(as_type<float>(wv[k] & 0xFFFF0000u), sf) : 2u;
                const uint e = m * 8u + k * 2u; // element within the 16-element output word
                word |= (c0 << (2u * e)) | (c1 << (2u * e + 2u));
            }
        }
        words[o] = word;
    }
    o4[0] = uint4(words[0], words[1], words[2], words[3]);
}

// qw4_head_quantize_q2_dq_i8: DynamoQ WHT-INT8 lm_head -> Q2-g64 (same rotated basis, same layout). value(n, k) =
// float(q[n, k]) * s[n, k / group] (exact in FP32); per 64-group sh = half(amax / 1.5).
// Grid ceil(V * D / 64 / 256) x 256. Buffers: 0 q INT8 [V, D] | 1 scales F16|BF16 [V, D / group] | 2 q2 U8 [V, D / 4]
// | 3 sc F16 [V, D / 64] | 4 Qw4HeadQ2DqParams.
kernel void qw4_head_quantize_q2_dq_i8(
    device const uchar*          wq  [[buffer(0)]],
    device const ushort*         ws  [[buffer(1)]],
    device uchar*                q2  [[buffer(2)]],
    device half*                 sc  [[buffer(3)]],
    constant Qw4HeadQ2DqParams&  p   [[buffer(4)]],
    uint                         gid [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong n = ulong(gid) / ulong(p.groups);
    const ulong g = ulong(gid) % ulong(p.groups);
    const uint kg = p.d / p.group_size;
    const ulong sidx = n * ulong(kg) + (g * 64ul) / ulong(p.group_size);
    const float scale = dq_scale(ws[sidx], p.scale_bf16 != 0u);
    const bool  sr_ok = qw4_bits_isfinite(scale);
    const ulong e0 = n * ulong(p.d) + g * 64ul;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(wq + e0);
    uint words[16];
    uint amax_q = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint4 v = w4[i];
        words[i * 4u + 0u] = v.x;
        words[i * 4u + 1u] = v.y;
        words[i * 4u + 2u] = v.z;
        words[i * 4u + 3u] = v.w;
    }
    for (uint i = 0u; i < 16u; ++i) {
        const char4 c = as_type<char4>(words[i]);
        for (uint b = 0u; b < 4u; ++b) {
            const int q = int(c[b]);
            amax_q = max(amax_q, uint(q < 0 ? -q : q));
        }
    }
    const float amax = float(amax_q) * fabs(scale);
    const half  sh = half(precise::divide(amax, 1.5f));
    const float sf = float(sh);
    const bool  ok = sr_ok && amax_q != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    device uint4* o4 = reinterpret_cast<device uint4*>(q2 + e0 / 4ul);
    uint out_words[4];
    for (uint o = 0u; o < 4u; ++o) {
        uint word = 0u;
        for (uint m = 0u; m < 4u; ++m) { // input word 4 o + m holds elements 16 o + 4 m .. + 3
            const char4 c = as_type<char4>(words[o * 4u + m]);
            for (uint b = 0u; b < 4u; ++b) {
                const uint code = ok ? qw4_q2_code(float(int(c[b])) * scale, sf) : 2u;
                word |= code << (2u * (m * 4u + b));
            }
        }
        out_words[o] = word;
    }
    o4[0] = uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q2_argmax_stage1<CPL>: 1-row Q2-g64 GEMV fused with a per-threadgroup greedy pick; structure and output
// contract of qw4_head_q4_argmax_stage1 (lane owns 16-column chunks c = lane + 32 i, chunk scale c / 4, 8 simdgroups x
// 8 vocab rows = 64 rows / threadgroup, blk_val / blk_id [n_blocks] feed the EXISTING qw4_head_q4_argmax_stage2) with a
// 4-byte chunk (16 codes) per lane instead of 8.
// Buffers: 0 x BF16 [D] | 1 q2 U8 [V, D / 4] | 2 scales F16 [V, D / 64] | 3 blk_val F32 [n_blocks]
//          4 blk_id U32 [n_blocks] | 5 params. Grid n_blocks = ceil(V / 64) x 256.
// ---------------------------------------------------------------------------------------------------------
// 16 codes of a word -> {-1.5, -0.5, +0.5, +1.5} (element i = bits [2i, 2i + 2)); exact in FP32.
static inline void qw4_q2_unpack16(uint w, thread float* f) {
    for (uint i = 0u; i < 16u; ++i) {
        f[i] = float((w >> (2u * i)) & 3u) - 1.5f;
    }
}

template <uint CPL>
kernel void qw4_head_q2_argmax_stage1(
    device const ushort*      x       [[buffer(0)]],
    device const uchar*       q2      [[buffer(1)]],
    device const half*        sc      [[buffer(2)]],
    device float*             blk_val [[buffer(3)]],
    device uint*              blk_id  [[buffer(4)]],
    constant Qw4HeadQ2Params& p       [[buffer(5)]],
    uint                      tg      [[threadgroup_position_in_grid]],
    uint                      sg      [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    float xf[CPL][16];
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        qw4_unpack8(x4[0], xf[i]);
        qw4_unpack8(x4[1], xf[i] + 8);
    }
    const ulong rb = ulong(p.d) / 4ul;   // bytes per q2 row
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    const uint n0 = (tg * 8u + sg) * kQw4Q4RowsPerSg;
    for (uint j = 0u; j < kQw4Q4RowsPerSg; ++j) {
        const uint n = n0 + j;
        if (n < p.vocab) { // uniform per simdgroup
            device const uint* qr = reinterpret_cast<device const uint*>(q2 + ulong(n) * rb);
            device const half* sr = sc + ulong(n) * p.groups;
            float acc = 0.0f;
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                const uint v = qr[c];
                float f[16];
                qw4_q2_unpack16(v, f);
                float d = 0.0f;
                for (uint e = 0u; e < 16u; ++e) {
                    d = fma(f[e], xf[i][e], d);
                }
                acc = fma(d, float(sr[c >> 2]), acc);
            }
            const float s = simd_sum(acc);
            if (qw4_q4_better(s, n, bv, bi)) {
                bv = s;
                bi = n;
            }
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        blk_val[tg] = wv;
        blk_id[tg] = wi;
    }
}

#define QW4_Q2S1_SIG                                                                                        \
    device const ushort*, device const uchar*, device const half*, device float*, device uint*,            \
    constant Qw4HeadQ2Params&, uint, uint, uint
template [[host_name("qw4_head_q2_argmax_stage1_c1")]] kernel void qw4_head_q2_argmax_stage1<1u>(QW4_Q2S1_SIG);
template [[host_name("qw4_head_q2_argmax_stage1_c2")]] kernel void qw4_head_q2_argmax_stage1<2u>(QW4_Q2S1_SIG);
template [[host_name("qw4_head_q2_argmax_stage1_c4")]] kernel void qw4_head_q2_argmax_stage1<4u>(QW4_Q2S1_SIG);
#undef QW4_Q2S1_SIG

// =========================================================================================================
// P6N: FULL-VOCABULARY coarse-to-fine MTP draft heads (APPROXIMATE draft proposals: every drafted token is still
// verified by the exact target lm_head, so greedy output is unchanged — T = 0 spec off == on).
//   Stage 1 (coarse; streams EVERY vocabulary row, no id shortlist): per-row score from a 2-bit (Variant A, Q2-g64,
//     143 MB at 248320 x 2048) or 1-bit (Variant B, Q1-g64 sign + F16 mean|w| scale, 79.5 MB) table; ONE winner per
//     block of B = 8 * RPS consecutive rows (B = 64 / 128 / 256, qw4_q4_better order: NaN loses, ties -> lowest id)
//     -> cand_id U32 [ceil(V / B)] (+ cand_val F32, the coarse score; diagnostics only).
//   Stage 2 (qw4_head_q4_rerank_stage2_*): EXACT Q4-g64 score of only the candidate rows with the per-row arithmetic
//     of qw4_head_q4_argmax_stage1 (same lane chunking, fma chain and simd_sum) -> per-threadgroup winners, then the
//     UNCHANGED qw4_head_q4_argmax_stage2 picks (out_id, out_val). Whenever the full-vocabulary Q4 argmax row is a
//     candidate, the result is 0-bit the full-vocabulary qw4_head_q4_argmax (identical row values, identical order).
// Host pipeline: stage 1 (grid ceil(V / B) x 256) | barrier | rerank (grid ceil(n_cand / (8 * RPS2)) x 256) |
//   barrier | qw4_head_q4_argmax_stage2 (Qw4HeadQ4Params{V, D, D / 64, rerank blocks}, grid 1 x 1024).
// =========================================================================================================

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q2_topk_stage1<CPL, RPS>_b{8 * RPS}: qw4_head_q2_argmax_stage1 (identical per-row Q2 arithmetic) with RPS
// rows per simdgroup -> one candidate per 8 * RPS rows. _b64 (RPS = 8) == qw4_head_q2_argmax_stage1 blk_id / blk_val.
// Buffers: 0 x BF16 [D] | 1 q2 U8 [V, D / 4] | 2 scales F16 [V, D / 64] | 3 cand_id U32 [n_blocks]
//          4 cand_val F32 [n_blocks] | 5 Qw4HeadQ2Params{vocab, d, d / 64, n_blocks}. Grid ceil(V / (8 RPS)) x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint CPL, uint RPS, uint TAG = 0u>  // TAG: distinct specialization for the spec-named default alias
kernel void qw4_head_q2_topk_stage1(
    device const ushort*      x        [[buffer(0)]],
    device const uchar*       q2       [[buffer(1)]],
    device const half*        sc       [[buffer(2)]],
    device uint*              cand_id  [[buffer(3)]],
    device float*             cand_val [[buffer(4)]],
    constant Qw4HeadQ2Params& p        [[buffer(5)]],
    uint                      tg       [[threadgroup_position_in_grid]],
    uint                      sg       [[simdgroup_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    float xf[CPL][16];
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        qw4_unpack8(x4[0], xf[i]);
        qw4_unpack8(x4[1], xf[i] + 8);
    }
    const ulong rb = ulong(p.d) / 4ul;   // bytes per q2 row
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    const uint n0 = (tg * 8u + sg) * RPS;
    for (uint j = 0u; j < RPS; ++j) {
        const uint n = n0 + j;
        if (n < p.vocab) { // uniform per simdgroup
            device const uint* qr = reinterpret_cast<device const uint*>(q2 + ulong(n) * rb);
            device const half* sr = sc + ulong(n) * p.groups;
            float acc = 0.0f;
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                const uint v = qr[c];
                float f[16];
                qw4_q2_unpack16(v, f);
                float d = 0.0f;
                for (uint e = 0u; e < 16u; ++e) {
                    d = fma(f[e], xf[i][e], d);
                }
                acc = fma(d, float(sr[c >> 2]), acc);
            }
            const float s = simd_sum(acc);
            if (qw4_q4_better(s, n, bv, bi)) {
                bv = s;
                bi = n;
            }
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        cand_id[tg] = wi;
        cand_val[tg] = wv;
    }
}

#define QW4_Q2TK_SIG                                                                                        \
    device const ushort*, device const uchar*, device const half*, device uint*, device float*,            \
    constant Qw4HeadQ2Params&, uint, uint, uint
#define QW4_Q2TK_INST(C, R, B)                                                                              \
    template [[host_name("qw4_head_q2_topk_stage1_c" #C "_b" #B)]]                                          \
    kernel void qw4_head_q2_topk_stage1<C##u, R##u>(QW4_Q2TK_SIG);
QW4_Q2TK_INST(1, 8, 64)
QW4_Q2TK_INST(2, 8, 64)
QW4_Q2TK_INST(4, 8, 64)
QW4_Q2TK_INST(1, 16, 128)
QW4_Q2TK_INST(2, 16, 128)
QW4_Q2TK_INST(4, 16, 128)
QW4_Q2TK_INST(1, 32, 256)
QW4_Q2TK_INST(2, 32, 256)
QW4_Q2TK_INST(4, 32, 256)
// Default Variant A (top-1 per 64-row block == qw4_head_q2_argmax_stage1 winners; 1.53x vs full Q4 in fleetq #17964,
// compute-bound on the 2-bit unpack, dominated by Variant B).
template [[host_name("qw4_head_q2_topk_stage1_c1")]] kernel void qw4_head_q2_topk_stage1<1u, 8u, 1u>(QW4_Q2TK_SIG);
template [[host_name("qw4_head_q2_topk_stage1_c2")]] kernel void qw4_head_q2_topk_stage1<2u, 8u, 1u>(QW4_Q2TK_SIG);
template [[host_name("qw4_head_q2_topk_stage1_c4")]] kernel void qw4_head_q2_topk_stage1<4u, 8u, 1u>(QW4_Q2TK_SIG);
#undef QW4_Q2TK_INST
#undef QW4_Q2TK_SIG

// ---------------------------------------------------------------------------------------------------------
// Q1-g64 sign head (Variant B). Group = 64 columns: bit k of the group = 1 iff the IEEE sign bit of w_k is CLEAR
// (w >= +0 -> +s, w <= -0 -> -s), LSB-first (element 8 b + i = bit i of byte b), scale s = half(mean_k |w_k|) (the
// L2-optimal scale of a sign code; 0 for an all-zero, non-finite or half-overflowing group, whose bits are then 0).
// Storage: q1 U8 [V, D / 8] (V * D / 8 B) + scales F16 [V, D / 64] (same layout as the Q4 / Q2 scales).
// Every non-finite / sign test is an integer bit test (fast-math TU); the |w| sum runs in ascending element order.
// ---------------------------------------------------------------------------------------------------------
struct Qw4HeadQ1Params {
    uint vocab;
    uint d;         // % 64 == 0 (quantize / prep), 512 / 1024 / 2048 (stage 1)
    uint groups;    // d / 64
    uint n_blocks;  // stage-1 threadgroups (== candidates)
};
static_assert(sizeof(Qw4HeadQ1Params) == 16, "Qw4HeadQ1Params layout");

// qw4_head_quantize_q1_g64_bf16. Buffers: 0 W BF16 [V, D] | 1 q1 U8 [V, D / 8] | 2 scales F16 [V, D / 64] | 3 params.
// Grid ceil(V * D / 64 / 256) x 256 (one 64-group per thread -> one uint2 of sign bits).
kernel void qw4_head_quantize_q1_g64_bf16(
    device const ushort*      w   [[buffer(0)]],
    device uint2*             q1  [[buffer(1)]],
    device half*              sc  [[buffer(2)]],
    constant Qw4HeadQ1Params& p   [[buffer(3)]],
    uint                      gid [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w + ulong(gid) * 64ul);
    uint  bits[2] = {0u, 0u};
    uint  bad = 0u;
    float s = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        const uint4 v = w4[i];
        const uint wv[4] = {v.x, v.y, v.z, v.w};
        for (uint k = 0u; k < 4u; ++k) {
            const uint e = i * 8u + k * 2u;           // element of the low half; e + 1 for the high half
            const uint b0 = wv[k] & 0xFFFFu;
            const uint b1 = wv[k] >> 16;
            bad |= ((b0 & 0x7FFFu) >= 0x7F80u || (b1 & 0x7FFFu) >= 0x7F80u) ? 1u : 0u;
            s += as_type<float>((b0 & 0x7FFFu) << 16);
            s += as_type<float>((b1 & 0x7FFFu) << 16);
            bits[e >> 5] |= (((b0 >> 15) ^ 1u) << (e & 31u)) | (((b1 >> 15) ^ 1u) << ((e + 1u) & 31u));
        }
    }
    const half  sh = half(s * (1.0f / 64.0f));
    const float sf = float(sh);
    const bool  ok = bad == 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    q1[gid] = ok ? uint2(bits[0], bits[1]) : uint2(0u);
}

// qw4_dq_head_quantize_q1_g64: DynamoQ WHT-INT8 lm_head -> Q1-g64 (same rotated basis, same layout). value(n, k) =
// float(q[n, k]) * s[n, k / group]; bit = sign bit of that product clear (q == 0 -> + unless s < 0); per 64-group
// sh = half((float(sum |q|) * |s|) / 64) (one scale per 64-group since group_size in {64, 128}).
// Grid ceil(V * D / 64 / 256) x 256. Buffers: 0 q INT8 [V, D] | 1 scales F16|BF16 [V, D / group] | 2 q1 U8 [V, D / 8]
// | 3 sc F16 [V, D / 64] | 4 Qw4HeadQ2DqParams.
kernel void qw4_dq_head_quantize_q1_g64(
    device const uchar*          wq  [[buffer(0)]],
    device const ushort*         ws  [[buffer(1)]],
    device uint2*                q1  [[buffer(2)]],
    device half*                 sc  [[buffer(3)]],
    constant Qw4HeadQ2DqParams&  p   [[buffer(4)]],
    uint                         gid [[thread_position_in_grid]])
{
    const ulong ngroups = ulong(p.vocab) * ulong(p.groups);
    if (ulong(gid) >= ngroups) {
        return;
    }
    const ulong n = ulong(gid) / ulong(p.groups);
    const ulong g = ulong(gid) % ulong(p.groups);
    const uint kg = p.d / p.group_size;
    const ulong sidx = n * ulong(kg) + (g * 64ul) / ulong(p.group_size);
    const float scale = dq_scale(ws[sidx], p.scale_bf16 != 0u);
    const bool  sr_ok = qw4_bits_isfinite(scale);
    const uint  sneg = as_type<uint>(scale) >> 31;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(wq + n * ulong(p.d) + g * 64ul);
    uint bits[2] = {0u, 0u};
    uint sumq = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint4 v = w4[i];
        const uint wv[4] = {v.x, v.y, v.z, v.w};
        for (uint k = 0u; k < 4u; ++k) {
            const char4 c = as_type<char4>(wv[k]);
            for (uint b = 0u; b < 4u; ++b) {
                const int  q = int(c[b]);
                const uint e = i * 16u + k * 4u + b;
                const uint neg = q == 0 ? sneg : ((q < 0 ? 1u : 0u) ^ sneg);
                sumq += uint(q < 0 ? -q : q);
                bits[e >> 5] |= (neg ^ 1u) << (e & 31u);
            }
        }
    }
    const float amean = (float(sumq) * fabs(scale)) * (1.0f / 64.0f);
    const half  sh = half(amean);
    const float sf = float(sh);
    const bool  ok = sr_ok && sumq != 0u && qw4_bits_isfinite(sf) && sf > 0.0f;
    sc[gid] = ok ? sh : half(0.0f);
    q1[gid] = ok ? uint2(bits[0], bits[1]) : uint2(0u);
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q1_prep_x: per 64-group g of x (BF16 [D]): s_x = amax / 127 (0 when amax == 0), u_k = clamp(rint(x_k * 127 /
// amax), -127, 127) + 128 in [1, 255], 8 bit planes A_j (64-bit, bit k = bit j of u_k), C = 8192 - sum_k u_k, and a
// non-finite flag. For a group's sign bits b (b_k = 1 <-> +1) the integer dot is then exactly
//   sum_k (2 b_k - 1)(u_k - 128) = 2 sum_j 2^j popcount(b & A_j) - 256 popcount(b) + C        (|.| <= 8128).
// Output xq U32 [G, 20]: {A_0.lo, A_0.hi, ..., A_7.lo, A_7.hi, s_x bits, C, bad, 0}. Grid G x 32 (one simdgroup per
// group; lane l owns elements l and l + 32). Buffers: 0 x BF16 [D] | 1 xq | 2 Qw4HeadQ1Params (d, groups).
// ---------------------------------------------------------------------------------------------------------
static inline uint qw4_q1_ballot(bool c) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(c)));
}

kernel void qw4_head_q1_prep_x(
    device const ushort*      x    [[buffer(0)]],
    device uint*              xq   [[buffer(1)]],
    constant Qw4HeadQ1Params& p    [[buffer(2)]],
    uint                      g    [[threadgroup_position_in_grid]],
    uint                      lane [[thread_index_in_simdgroup]])
{
    if (g >= p.groups) {
        return;
    }
    const ushort a = x[g * 64u + lane];
    const ushort b = x[g * 64u + 32u + lane];
    const uint ma = uint(a) & 0x7FFFu;
    const uint mb = uint(b) & 0x7FFFu;
    const uint bad = simd_or((ma >= 0x7F80u || mb >= 0x7F80u) ? 1u : 0u);
    const uint amax_b = simd_max(max(ma, mb));
    const float amax = as_type<float>(amax_b << 16);
    const bool  ok = bad == 0u && amax_b != 0u;
    const float inv = ok ? precise::divide(127.0f, amax) : 0.0f;
    const float sx = ok ? precise::divide(amax, 127.0f) : 0.0f;
    const float fa = as_type<float>(uint(a) << 16);
    const float fb = as_type<float>(uint(b) << 16);
    const uint ua = uint(int(clamp(rint(fa * inv), -127.0f, 127.0f)) + 128);
    const uint ub = uint(int(clamp(rint(fb * inv), -127.0f, 127.0f)) + 128);
    uint planes[16];
    for (uint j = 0u; j < 8u; ++j) {
        planes[2u * j + 0u] = qw4_q1_ballot(((ua >> j) & 1u) != 0u);
        planes[2u * j + 1u] = qw4_q1_ballot(((ub >> j) & 1u) != 0u);
    }
    const uint usum = simd_sum(ua + ub);
    if (lane == 0u) {
        device uint* o = xq + g * 20u;
        for (uint i = 0u; i < 16u; ++i) {
            o[i] = planes[i];
        }
        o[16] = as_type<uint>(sx);
        o[17] = as_type<uint>(int(8192u) - int(usum));
        o[18] = bad;
        o[19] = 0u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q1_{topk,top2}_stage1<CPL, RPS, TOPK>_b{8 * RPS}: Q1-g64 coarse score of every vocabulary row, the best
// TOPK (1 | 2) rows of each block of 8 * RPS rows. Lane l owns 64-group g = l % (8 CPL) of row (l / (8 CPL)) of each pass (32 / (8 CPL) rows per pass;
// D = 2048: one row per simdgroup pass), score = xor-tree sum over the row's lanes of float(int dot) * (s_x * s_w).
// A non-finite x scores every row 0 -> each block emits its first row (lowest id), so an all-NaN step reproduces the
// full Q4 argmax (0, NaN) after the rerank.
// Buffers: 0 xq U32 [G, 20] (qw4_head_q1_prep_x) | 1 q1 U8 [V, D / 8] | 2 scales F16 [V, D / 64]
//          3 cand_id U32 [TOPK n_blocks] | 4 cand_val F32 [TOPK n_blocks] | 5 Qw4HeadQ1Params.
// Grid n_blocks = ceil(V / (8 RPS)) x 256.
// ---------------------------------------------------------------------------------------------------------
// (v, n) into the running top-TOPK (TOPK = 1 | 2) list (qw4_q4_better order; slot 0 best).
template <uint TOPK>
static inline void qw4_q1_insert(thread float* bv, thread uint* bi, float v, uint n) {
    if (qw4_q4_better(v, n, bv[0], bi[0])) {
        if (TOPK == 2u) {
            bv[TOPK - 1u] = bv[0];
            bi[TOPK - 1u] = bi[0];
        }
        bv[0] = v;
        bi[0] = n;
    } else if (TOPK == 2u && qw4_q4_better(v, n, bv[TOPK - 1u], bi[TOPK - 1u])) {
        bv[TOPK - 1u] = v;
        bi[TOPK - 1u] = n;
    }
}

template <uint CPL, uint RPS, uint TOPK, uint TAG = 0u>  // TAG: distinct specialization for the default alias
kernel void qw4_head_q1_topk_stage1(
    device const uint*        xq       [[buffer(0)]],
    device const uchar*       q1       [[buffer(1)]],
    device const half*        sc       [[buffer(2)]],
    device uint*              cand_id  [[buffer(3)]],
    device float*             cand_val [[buffer(4)]],
    constant Qw4HeadQ1Params& p        [[buffer(5)]],
    uint                      tg       [[threadgroup_position_in_grid]],
    uint                      sg       [[simdgroup_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]])
{
    constexpr uint GPR = 8u * CPL;      // 64-groups per row (D / 64)
    constexpr uint RPP = 32u / GPR;     // rows per simdgroup pass
    static_assert(RPS % RPP == 0u, "rows per simdgroup must be a multiple of rows per pass");
    static_assert(TOPK == 1u || TOPK == 2u, "top-1 or top-2 per block");
    constexpr uint NPASS = RPS / RPP;
    threadgroup float tv[8 * TOPK];
    threadgroup uint  ti[8 * TOPK];
    const uint g = lane % GPR;
    const uint rr = lane / GPR;
    device const uint* xg = xq + g * 20u;
    uint A[16];
    for (uint i = 0u; i < 16u; ++i) {
        A[i] = xg[i];
    }
    const float sx = as_type<float>(xg[16]);
    const int   C = as_type<int>(xg[17]);
    const bool  xbad = simd_or(xg[18]) != 0u;
    const ulong rb = ulong(GPR) * 8ul;  // bytes per q1 row
    float bv[TOPK];
    uint  bi[TOPK];
    for (uint k = 0u; k < TOPK; ++k) {
        bv[k] = as_type<float>(0x7FC00000u);
        bi[k] = 0xFFFFFFFFu;
    }
    const uint n0 = (tg * 8u + sg) * RPS;
    for (uint ps = 0u; ps < NPASS; ++ps) {
        const uint n = n0 + ps * RPP + rr;
        const bool ok = n < p.vocab;
        const ulong nc = ulong(ok ? n : 0u);  // clamped rows are computed (all lanes shuffle), never picked
        const uint2 b = *reinterpret_cast<device const uint2*>(q1 + nc * rb + ulong(g) * 8ul);
        const float sw = float(sc[nc * GPR + g]);
        int t = 0;
        for (uint j = 0u; j < 8u; ++j) {
            t += int(popcount(b.x & A[2u * j]) + popcount(b.y & A[2u * j + 1u])) << j;
        }
        const int dot = 2 * t - 256 * int(popcount(b.x) + popcount(b.y)) + C;
        float v = float(dot) * (sx * sw);
        for (uint o = 1u; o < GPR; o <<= 1) {
            v += simd_shuffle_xor(v, ushort(o));
        }
        v = xbad ? 0.0f : v;
        if (ok) {
            qw4_q1_insert<TOPK>(bv, bi, v, n);
        }
    }
    for (uint o = GPR; o < 32u; o <<= 1) {  // merge the row groups' (disjoint-row) lists
        float ov[TOPK];
        uint  oi[TOPK];
        for (uint k = 0u; k < TOPK; ++k) {
            ov[k] = simd_shuffle_xor(bv[k], ushort(o));
            oi[k] = simd_shuffle_xor(bi[k], ushort(o));
        }
        for (uint k = 0u; k < TOPK; ++k) {
            qw4_q1_insert<TOPK>(bv, bi, ov[k], oi[k]);
        }
    }
    if (lane == 0u) {
        for (uint k = 0u; k < TOPK; ++k) {
            tv[sg * TOPK + k] = bv[k];
            ti[sg * TOPK + k] = bi[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv[TOPK];
        uint  wi[TOPK];
        for (uint k = 0u; k < TOPK; ++k) {
            wv[k] = tv[k];
            wi[k] = ti[k];
        }
        for (uint s = 1u; s < 8u; ++s) {
            for (uint k = 0u; k < TOPK; ++k) {
                qw4_q1_insert<TOPK>(wv, wi, tv[s * TOPK + k], ti[s * TOPK + k]);
            }
        }
        for (uint k = 0u; k < TOPK; ++k) {
            cand_id[tg * TOPK + k] = wi[k];
            cand_val[tg * TOPK + k] = wv[k];
        }
    }
}

#define QW4_Q1TK_SIG                                                                                        \
    device const uint*, device const uchar*, device const half*, device uint*, device float*,              \
    constant Qw4HeadQ1Params&, uint, uint, uint
#define QW4_Q1TK_INST(NAME, C, R, K, B)                                                                     \
    template [[host_name("qw4_head_q1_" #NAME "_stage1_c" #C "_b" #B)]]                                     \
    kernel void qw4_head_q1_topk_stage1<C##u, R##u, K##u>(QW4_Q1TK_SIG);
// Top-1 per block (n_cand = ceil(V / B)).
QW4_Q1TK_INST(topk, 1, 8, 1, 64)
QW4_Q1TK_INST(topk, 2, 8, 1, 64)
QW4_Q1TK_INST(topk, 4, 8, 1, 64)
QW4_Q1TK_INST(topk, 1, 16, 1, 128)
QW4_Q1TK_INST(topk, 2, 16, 1, 128)
QW4_Q1TK_INST(topk, 4, 16, 1, 128)
QW4_Q1TK_INST(topk, 1, 32, 1, 256)
QW4_Q1TK_INST(topk, 2, 32, 1, 256)
QW4_Q1TK_INST(topk, 4, 32, 1, 256)
// Top-2 per block (n_cand = 2 * ceil(V / B); cand_id[2 tg + {0, 1}] = {best, second}, 0xFFFFFFFF if the block has a
// single row): keeps a same-block runner-up whose coarse score beats the true Q4 winner.
QW4_Q1TK_INST(top2, 1, 8, 2, 64)
QW4_Q1TK_INST(top2, 2, 8, 2, 64)
QW4_Q1TK_INST(top2, 4, 8, 2, 64)
QW4_Q1TK_INST(top2, 1, 16, 2, 128)
QW4_Q1TK_INST(top2, 2, 16, 2, 128)
QW4_Q1TK_INST(top2, 4, 16, 2, 128)
QW4_Q1TK_INST(top2, 1, 32, 2, 256)
QW4_Q1TK_INST(top2, 2, 32, 2, 256)
QW4_Q1TK_INST(top2, 4, 32, 2, 256)
// Default Variant B (paired ABBA fleetq #17964, V = 248320, D = 2048: 172.6 vs 484.2 us = 2.81x; 100% planted-recall
// incl. same-block runner-ups): top-2 per 128-row block (n_cand = 2 ceil(V / 128)) -> qw4_head_q4_rerank_stage2_c*_s1.
template [[host_name("qw4_head_q1_topk_stage1_c1")]] kernel void qw4_head_q1_topk_stage1<1u, 16u, 2u, 1u>(QW4_Q1TK_SIG);
template [[host_name("qw4_head_q1_topk_stage1_c2")]] kernel void qw4_head_q1_topk_stage1<2u, 16u, 2u, 1u>(QW4_Q1TK_SIG);
template [[host_name("qw4_head_q1_topk_stage1_c4")]] kernel void qw4_head_q1_topk_stage1<4u, 16u, 2u, 1u>(QW4_Q1TK_SIG);
#undef QW4_Q1TK_INST
#undef QW4_Q1TK_SIG

// ---------------------------------------------------------------------------------------------------------
// qw4_head_q4_rerank_stage2<CPL, RPS>: exact Q4-g64 score of candidate rows cand_id[0 .. n_cand) read IN PLACE from the
// full [V, D / 2] table (no gather / shortlist build), per-row code identical to qw4_head_q4_argmax_stage1 (x in
// registers, lane chunks c = lane + 32 i, fma chain, simd_sum); ids >= vocab are skipped. RPS candidates per simdgroup
// (RPS = 8: 64 per threadgroup | _s1: 8 per threadgroup). The per-threadgroup winners (GLOBAL ids) feed the unchanged
// qw4_head_q4_argmax_stage2 (Qw4HeadQ4Params{vocab, d, d / 64, n_blocks}).
// Buffers: 0 x BF16 [D] | 1 q4 U8 [V, D / 2] | 2 scales F16 [V, D / 64] | 3 cand_id U32 [n_cand]
//          4 blk_val F32 [n_blocks] | 5 blk_id U32 [n_blocks] | 6 Qw4HeadQ4ShortlistParams{vocab, n_cand, d, n_blocks}.
// Grid n_blocks = ceil(n_cand / (8 RPS)) x 256.
// ---------------------------------------------------------------------------------------------------------
template <uint CPL, uint RPS>
kernel void qw4_head_q4_rerank_stage2(
    device const ushort*               x       [[buffer(0)]],
    device const uchar*                q4      [[buffer(1)]],
    device const half*                 sc      [[buffer(2)]],
    device const uint*                 ids     [[buffer(3)]],
    device float*                      blk_val [[buffer(4)]],
    device uint*                       blk_id  [[buffer(5)]],
    constant Qw4HeadQ4ShortlistParams& p       [[buffer(6)]],
    uint                               tg      [[threadgroup_position_in_grid]],
    uint                               sg      [[simdgroup_index_in_threadgroup]],
    uint                               lane    [[thread_index_in_simdgroup]])
{
    threadgroup float tv[8];
    threadgroup uint  ti[8];
    float xf[CPL][16];
    for (uint i = 0u; i < CPL; ++i) {
        device const uint4* x4 = reinterpret_cast<device const uint4*>(x + (lane + 32u * i) * 16u);
        qw4_unpack8(x4[0], xf[i]);
        qw4_unpack8(x4[1], xf[i] + 8);
    }
    const ulong rb = ulong(p.d) / 2ul;   // bytes per q4 row
    const uint groups = p.d >> 6;
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    const uint n0 = (tg * 8u + sg) * RPS;
    for (uint j = 0u; j < RPS; ++j) {
        const uint idx = n0 + j;
        if (idx < p.shortlist) { // uniform per simdgroup
            const uint gid = ids[idx];
            if (gid < p.vocab) {
                device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(gid) * rb);
                device const half*  sr = sc + ulong(gid) * groups;
                float acc = 0.0f;
                for (uint i = 0u; i < CPL; ++i) {
                    const uint c = lane + 32u * i;
                    const uint2 v = qr[c];
                    float f[16];
                    qw4_q4_unpack8(v.x, f);
                    qw4_q4_unpack8(v.y, f + 8);
                    float d = 0.0f;
                    for (uint e = 0u; e < 16u; ++e) {
                        d = fma(f[e], xf[i][e], d);
                    }
                    acc = fma(d, float(sr[c >> 2]), acc);
                }
                const float s = simd_sum(acc);
                if (qw4_q4_better(s, gid, bv, bi)) {
                    bv = s;
                    bi = gid;
                }
            }
        }
    }
    if (lane == 0u) {
        tv[sg] = bv;
        ti[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = tv[0];
        uint  wi = ti[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (qw4_q4_better(tv[s], ti[s], wv, wi)) {
                wv = tv[s];
                wi = ti[s];
            }
        }
        blk_val[tg] = wv;
        blk_id[tg] = wi;
    }
}

#define QW4_Q4RR_SIG                                                                                        \
    device const ushort*, device const uchar*, device const half*, device const uint*, device float*,      \
    device uint*, constant Qw4HeadQ4ShortlistParams&, uint, uint, uint
template [[host_name("qw4_head_q4_rerank_stage2_c1")]] kernel void qw4_head_q4_rerank_stage2<1u, 8u>(QW4_Q4RR_SIG);
template [[host_name("qw4_head_q4_rerank_stage2_c2")]] kernel void qw4_head_q4_rerank_stage2<2u, 8u>(QW4_Q4RR_SIG);
template [[host_name("qw4_head_q4_rerank_stage2_c4")]] kernel void qw4_head_q4_rerank_stage2<4u, 8u>(QW4_Q4RR_SIG);
template [[host_name("qw4_head_q4_rerank_stage2_c1_s1")]] kernel void qw4_head_q4_rerank_stage2<1u, 1u>(QW4_Q4RR_SIG);
template [[host_name("qw4_head_q4_rerank_stage2_c2_s1")]] kernel void qw4_head_q4_rerank_stage2<2u, 1u>(QW4_Q4RR_SIG);
template [[host_name("qw4_head_q4_rerank_stage2_c4_s1")]] kernel void qw4_head_q4_rerank_stage2<4u, 1u>(QW4_Q4RR_SIG);
#undef QW4_Q4RR_SIG

// =========================================================================================================
// P6O: tighter coarse-to-fine MTP draft head (APPROXIMATE draft proposals, like every head above: each drafted token is
// verified by the exact target lm_head, so T = 0 spec off == on). Rollback: DYNAMO_NO_P6O_MTP_QUANT=1 (P6N chain).
//   qw4_head_q1_rr_p6o<CPL, RPS, TOPK, SG>: qw4_head_q1_topk_stage1 (identical per-row Q1 integer dot; optional
//     per-128-column scale SG = 128, or one per-row scale SG = 0) FUSED with the exact Q4-g64 rerank of the block's TOPK candidates inside the same
//     threadgroup (per-row arithmetic of qw4_head_q4_rerank_stage2 / qw4_head_q4_argmax_stage1: lane chunks c = lane +
//     32 i, fma chain, simd_sum), so the rerank dispatch + its device barrier disappear. One (value, id) per block feeds
//     the UNCHANGED qw4_head_q4_argmax_stage2 (Qw4HeadQ4Params{V, D, D / 64, n_blocks}). For the same (B, TOPK, SG) the
//     candidate set, the per-row Q4 values and the total order equal the P6N chain, so the pick is 0-bit the P6N pick.
// Buffers: 0 xq U32 [G, 20] (qw4_head_q1_prep_x) | 1 q1 U8 [V, D / 8] | 2 q1 scales F16 [V, D / SG] ([V] for SG = 0)
//          3 x BF16 [D]
//          | 4 q4 U8 [V, D / 2] | 5 q4 scales F16 [V, D / 64] | 6 blk_val F32 [n_blocks] | 7 blk_id U32 [n_blocks]
//          | 8 Qw4HeadQ1Params{vocab, d, d / 64, n_blocks}. Grid n_blocks = ceil(V / (8 RPS)) x 256.
// =========================================================================================================
// Constant-index top-K insertion (registers only, no dynamically indexed thread arrays): (v, n) replaces the worst
// slot when better, then one unrolled compare-and-swap pass restores the qw4_q4_better order (slot 0 best).
template <uint K>
static inline void qw4_p6o_topk_insert(thread float* bv, thread uint* bi, float v, uint n) {
    if (qw4_q4_better(v, n, bv[K - 1u], bi[K - 1u])) {
        bv[K - 1u] = v;
        bi[K - 1u] = n;
#pragma unroll
        for (uint s = K - 1u; s > 0u; --s) {
            if (qw4_q4_better(bv[s], bi[s], bv[s - 1u], bi[s - 1u])) {
                const float tvv = bv[s];
                const uint  tii = bi[s];
                bv[s] = bv[s - 1u];
                bi[s] = bi[s - 1u];
                bv[s - 1u] = tvv;
                bi[s - 1u] = tii;
            }
        }
    }
}

// Simdgroup-wide best (qw4_q4_better order) of one (v, n) per lane.
static inline void qw4_p6o_simd_best(thread float& v, thread uint& n) {
    for (ushort o = 16u; o > 0u; o >>= 1) {
        const float ov = simd_shuffle_xor(v, o);
        const uint  on = simd_shuffle_xor(n, o);
        if (qw4_q4_better(ov, on, v, n)) {
            v = ov;
            n = on;
        }
    }
}

template <uint CPL, uint RPS, uint TOPK, uint SG>
kernel void qw4_head_q1_rr_p6o(
    device const uint*        xq      [[buffer(0)]],
    device const uchar*       q1      [[buffer(1)]],
    device const half*        sc1     [[buffer(2)]],
    device const ushort*      x       [[buffer(3)]],
    device const uchar*       q4      [[buffer(4)]],
    device const half*        sc4     [[buffer(5)]],
    device float*             blk_val [[buffer(6)]],
    device uint*              blk_id  [[buffer(7)]],
    constant Qw4HeadQ1Params& p       [[buffer(8)]],
    uint                      tg      [[threadgroup_position_in_grid]],
    uint                      sg      [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    constexpr uint GPR = 8u * CPL;          // 64-groups per row (D / 64)
    constexpr uint RPP = 32u / GPR;         // rows per simdgroup pass
    constexpr uint SPG = SG == 0u ? GPR : SG / 64u;  // 64-groups per Q1 scale (SG = 0: one scale per row)
    constexpr uint SPR = GPR / SPG;                  // Q1 scales per row
    static_assert(RPS % RPP == 0u, "rows per simdgroup must be a multiple of rows per pass");
    static_assert(TOPK >= 1u && TOPK <= 8u, "1..8 reranked candidates per block (one simdgroup each, 8 x TOPK <= 64)");
    static_assert(SG == 0u || SG == 64u || SG == 128u, "Q1 scale group 64 | 128 | row (0)");
    constexpr uint NPASS = RPS / RPP;
    threadgroup float tv[8 * TOPK];
    threadgroup uint  ti[8 * TOPK];
    threadgroup uint  tc[TOPK];
    threadgroup float rv[TOPK];
    threadgroup uint  ri[TOPK];
    const uint g = lane % GPR;
    const uint rr = lane / GPR;
    device const uint* xg = xq + g * 20u;
    uint A[16];
    for (uint i = 0u; i < 16u; ++i) {
        A[i] = xg[i];
    }
    const float sx = as_type<float>(xg[16]);
    const int   C = as_type<int>(xg[17]);
    const bool  xbad = simd_or(xg[18]) != 0u;
    const ulong rb = ulong(GPR) * 8ul;      // bytes per q1 row
    float bv[TOPK];
    uint  bi[TOPK];
    for (uint k = 0u; k < TOPK; ++k) {
        bv[k] = as_type<float>(0x7FC00000u);
        bi[k] = 0xFFFFFFFFu;
    }
    const uint n0 = (tg * 8u + sg) * RPS;
    for (uint ps = 0u; ps < NPASS; ++ps) {
        const uint n = n0 + ps * RPP + rr;
        const bool ok = n < p.vocab;
        const ulong nc = ulong(ok ? n : 0u);  // clamped rows are computed (all lanes shuffle), never picked
        const uint2 b = *reinterpret_cast<device const uint2*>(q1 + nc * rb + ulong(g) * 8ul);
        const float sw = float(sc1[nc * SPR + g / SPG]);
        int t = 0;
        for (uint j = 0u; j < 8u; ++j) {
            t += int(popcount(b.x & A[2u * j]) + popcount(b.y & A[2u * j + 1u])) << j;
        }
        const int dot = 2 * t - 256 * int(popcount(b.x) + popcount(b.y)) + C;
        float v = float(dot) * (sx * sw);
        for (uint o = 1u; o < GPR; o <<= 1) {
            v += simd_shuffle_xor(v, ushort(o));
        }
        v = xbad ? 0.0f : v;
        if (ok) {
            qw4_p6o_topk_insert<TOPK>(bv, bi, v, n);
        }
    }
    for (uint o = GPR; o < 32u; o <<= 1) {  // merge the row groups' (disjoint-row) lists
        float ov[TOPK];
        uint  oi[TOPK];
        for (uint k = 0u; k < TOPK; ++k) {
            ov[k] = simd_shuffle_xor(bv[k], ushort(o));
            oi[k] = simd_shuffle_xor(bi[k], ushort(o));
        }
        for (uint k = 0u; k < TOPK; ++k) {
            qw4_p6o_topk_insert<TOPK>(bv, bi, ov[k], oi[k]);
        }
    }
    if (lane == 0u) {
        for (uint k = 0u; k < TOPK; ++k) {
            tv[sg * TOPK + k] = bv[k];
            ti[sg * TOPK + k] = bi[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        // Simdgroup-parallel top-TOPK of the 8 x TOPK per-simdgroup lists (rows are disjoint, ids unique): lane l holds
        // entries l and l + 32; TOPK rounds of a simdgroup best + removal of the winner.
        constexpr uint NE = 8u * TOPK;
        float ev[2];
        uint  ei[2];
        for (uint h = 0u; h < 2u; ++h) {
            const uint e = lane + 32u * h;
            ev[h] = e < NE ? tv[e] : as_type<float>(0x7FC00000u);
            ei[h] = e < NE ? ti[e] : 0xFFFFFFFFu;
        }
        for (uint k = 0u; k < TOPK; ++k) {
            const bool  b1 = qw4_q4_better(ev[1], ei[1], ev[0], ei[0]);
            float wv = b1 ? ev[1] : ev[0];
            uint  wi = b1 ? ei[1] : ei[0];
            qw4_p6o_simd_best(wv, wi);
            if (lane == 0u) {
                tc[k] = wi;
            }
            if (wi != 0xFFFFFFFFu) {  // remove the winner (unique id); an invalid winner leaves only invalid entries
                if (ei[0] == wi) {
                    ev[0] = as_type<float>(0x7FC00000u);
                    ei[0] = 0xFFFFFFFFu;
                }
                if (ei[1] == wi) {
                    ev[1] = as_type<float>(0x7FC00000u);
                    ei[1] = 0xFFFFFFFFu;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Exact Q4-g64 rerank: simdgroup k scores candidate k (x chunk loaded per i: same values / order as x-in-registers).
    if (sg < TOPK) {
        const uint gid = tc[sg];
        float s = as_type<float>(0x7FC00000u);
        uint  id = 0xFFFFFFFFu;
        if (gid < p.vocab) {  // uniform per simdgroup
            device const uint2* qr = reinterpret_cast<device const uint2*>(q4 + ulong(gid) * (ulong(p.d) / 2ul));
            device const half*  sr = sc4 + ulong(gid) * p.groups;
            float acc = 0.0f;
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                device const uint4* x4 = reinterpret_cast<device const uint4*>(x + c * 16u);
                float xf[16];
                qw4_unpack8(x4[0], xf);
                qw4_unpack8(x4[1], xf + 8);
                const uint2 v = qr[c];
                float f[16];
                qw4_q4_unpack8(v.x, f);
                qw4_q4_unpack8(v.y, f + 8);
                float d = 0.0f;
                for (uint e = 0u; e < 16u; ++e) {
                    d = fma(f[e], xf[e], d);
                }
                acc = fma(d, float(sr[c >> 2]), acc);
            }
            s = simd_sum(acc);
            id = gid;
        }
        if (lane == 0u) {
            rv[sg] = s;
            ri[sg] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float wv = as_type<float>(0x7FC00000u);
        uint  wi = 0xFFFFFFFFu;
        for (uint k = 0u; k < TOPK; ++k) {
            if (qw4_q4_better(rv[k], ri[k], wv, wi)) {
                wv = rv[k];
                wi = ri[k];
            }
        }
        blk_val[tg] = wv;
        blk_id[tg] = wi;
    }
}

#define QW4_Q1RR_SIG                                                                                        \
    device const uint*, device const uchar*, device const half*, device const ushort*, device const uchar*,\
    device const half*, device float*, device uint*, constant Qw4HeadQ1Params&, uint, uint, uint
#define QW4_Q1RR_INST(C, R, B, K, S)                                                                        \
    template [[host_name("qw4_head_q1_rr_p6o_c" #C "_b" #B "_k" #K "_s" #S)]]                               \
    kernel void qw4_head_q1_rr_p6o<C##u, R##u, K##u, S##u>(QW4_Q1RR_SIG);
#define QW4_Q1RR_CPL(B, R, K, S) QW4_Q1RR_INST(1, R, B, K, S) QW4_Q1RR_INST(2, R, B, K, S) QW4_Q1RR_INST(4, R, B, K, S)
QW4_Q1RR_CPL(128, 16, 2, 64)
QW4_Q1RR_CPL(128, 16, 2, 128)
QW4_Q1RR_CPL(128, 16, 4, 64)
QW4_Q1RR_CPL(128, 16, 4, 128)
QW4_Q1RR_CPL(256, 32, 2, 64)
QW4_Q1RR_CPL(256, 32, 2, 128)
QW4_Q1RR_CPL(256, 32, 4, 64)
QW4_Q1RR_CPL(256, 32, 4, 128)
QW4_Q1RR_CPL(128, 16, 2, 0)
QW4_Q1RR_CPL(128, 16, 4, 0)
QW4_Q1RR_CPL(256, 32, 2, 0)
QW4_Q1RR_CPL(256, 32, 4, 0)
QW4_Q1RR_CPL(256, 32, 8, 0)
QW4_Q1RR_CPL(256, 32, 8, 64)
QW4_Q1RR_CPL(512, 64, 4, 0)
QW4_Q1RR_CPL(512, 64, 8, 0)
QW4_Q1RR_CPL(512, 64, 8, 64)
QW4_Q1RR_CPL(512, 64, 8, 128)
#undef QW4_Q1RR_CPL
#undef QW4_Q1RR_INST
#undef QW4_Q1RR_SIG

// qw4_head_q1_scale128_p6o: per-128-column Q1 scales from the per-64 table (same rows): s128 = half(0.5 (s_a + s_b))
// (the L2-optimal sign-code scale over the 128 columns == the mean of the two 64-column means), 0 when either half is 0
// (all-zero / non-finite half: its bits are 0 and must not be decoded with the other half's scale).
// Buffers: 0 s64 F16 [V, D / 64] | 1 s128 F16 [V, D / 128] | 2 uint n = V * D / 128. Grid ceil(n / 256) x 256.
kernel void qw4_head_q1_scale128_p6o(
    device const half* s64  [[buffer(0)]],
    device half*       s128 [[buffer(1)]],
    constant uint&     n    [[buffer(2)]],
    uint               gid  [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    const float a = float(s64[2u * gid]);
    const float b = float(s64[2u * gid + 1u]);
    s128[gid] = (a > 0.0f && b > 0.0f) ? half(0.5f * (a + b)) : half(0.0f);
}

// qw4_head_q1_scale_row_p6o: one Q1 scale per row = half(mean of the row's per-64 scales) (== mean |w| of the row: the
// L2-optimal sign-code scale), 0 when any group scale is 0 (its bits are 0; the row then scores 0).
// Buffers: 0 s64 F16 [V, G] | 1 srow F16 [V] | 2 uint2 {V, G}. Grid ceil(V / 256) x 256.
kernel void qw4_head_q1_scale_row_p6o(
    device const half* s64  [[buffer(0)]],
    device half*       srow [[buffer(1)]],
    constant uint2&    vg   [[buffer(2)]],
    uint               gid  [[thread_position_in_grid]])
{
    if (gid >= vg.x) {
        return;
    }
    float s = 0.0f;
    bool  zero = false;
    for (uint g = 0u; g < vg.y; ++g) {
        const float a = float(s64[ulong(gid) * vg.y + g]);
        zero = zero || !(a > 0.0f);
        s += a;
    }
    srow[gid] = zero ? half(0.0f) : half(s / float(vg.y));
}

// qw4_head_p6o_shadow_cmp (DYNAMO_P6O_Q1_SHADOW=1 audit only): cnt[2 v] += 1, cnt[2 v + 1] += (ids[v] == ref[0]) for
// v < n. Buffers: 0 ref I32 [1] (full-vocabulary Q4 argmax) | 1 ids I32 [n] | 2 cnt U32 [2 n] | 3 uint n. Grid 1 x 32.
kernel void qw4_head_p6o_shadow_cmp(
    device const int*  ref [[buffer(0)]],
    device const int*  ids [[buffer(1)]],
    device uint*       cnt [[buffer(2)]],
    constant uint&     n   [[buffer(3)]],
    uint               tid [[thread_position_in_grid]])
{
    if (tid >= n) {
        return;
    }
    cnt[2u * tid] += 1u;
    cnt[2u * tid + 1u] += ids[tid] == ref[0] ? 1u : 0u;
}

// =========================================================================================================
// P6O startup MTP-layer weight compression (DRAFT-ONLY weights: the MTP layer never feeds the trunk, and every drafted
// token is verified by the exact target, so T = 0 spec off == on). One-time conversion kernels; DynamoQ layout:
// row-major [N, K] LSB-first two's complement, per-(row, 128-group) F16 scale s = alpha * amax / qmax with the
// packer's clip grid alpha in {1.00, 0.98, ..., 0.80} (tools/packers/qwen4/dynamoq/gptq_ldlq.py, RTN branch),
// q = clamp(rint(w / s), -2^(b-1), 2^(b-1) - 1).
// =========================================================================================================
struct Qw4P6oQuantParams {
    uint n;          // rows
    uint k;          // columns (% 128 == 0)
    uint g_src;      // requant: source group size (64 | 128); quant: 128 (WHT block)
    uint src_bf16;   // requant: source scales are BF16 (else F16)
    uint sign_mode;  // quant: 0 none | 2 seeded (dq_seed_sign_bit)
    uint seed_lo;
    uint seed_hi;
    uint pad;
};
static_assert(sizeof(Qw4P6oQuantParams) == 32, "Qw4P6oQuantParams layout");

// Clip-searched scale of one 128-group given its values through `val(e)` (re-read per pass: no 128-float array).
template <typename F>
static inline float qw4_p6o_pick_scale(F val, float amax, float qmax, float qlo, float qhi) {
    float best_s = 0.0f;
    float best_e = INFINITY;
    for (uint ai = 0u; ai <= 10u; ++ai) {
        const float a = 1.0f - 0.02f * float(ai);
        const float s = float(half(a * amax / qmax));
        if (!(s > 0.0f) || !qw4_bits_isfinite(s)) {
            continue;
        }
        float err = 0.0f;
        for (uint e = 0u; e < 128u; ++e) {
            const float w = val(e);
            const float d = w - clamp(rint(w / s), qlo, qhi) * s;
            err = fma(d, d, err);
        }
        if (err < best_e) {
            best_e = err;
            best_s = s;
        }
    }
    return best_s;
}

// qw4_p6o_dq_requant_i4: WHT-INT8 [N, K] (+ F16 | BF16 scales [N, K / g_src]) -> WHT-INT4 [N, K / 2] + F16 [N, K / 128]
// in the SAME rotated basis (σ, rot, act group unchanged). One thread per (row, 128-group).
// Buffers: 0 q8 I8 [N, K] | 1 s8 [N, K / g_src] | 2 q4 U8 [N, K / 2] | 3 s4 F16 [N, K / 128] | 4 params.
kernel void qw4_p6o_dq_requant_i4(
    device const char*         q8  [[buffer(0)]],
    device const ushort*       s8  [[buffer(1)]],
    device uchar*              q4  [[buffer(2)]],
    device half*               s4  [[buffer(3)]],
    constant Qw4P6oQuantParams& p  [[buffer(4)]],
    uint                       gid [[thread_position_in_grid]])
{
    const uint G = p.k / 128u;
    if (gid >= p.n * G) {
        return;
    }
    const uint n = gid / G, g = gid % G;
    const ulong base = ulong(n) * p.k + ulong(g) * 128u;
    const uint kg = p.k / p.g_src;
    auto val = [&](uint e) {
        const uint c = g * 128u + e;
        return float(q8[base + e]) * dq_scale(s8[ulong(n) * kg + c / p.g_src], p.src_bf16 != 0u);
    };
    float amax = 0.0f;
    for (uint e = 0u; e < 128u; ++e) {
        amax = max(amax, fabs(val(e)));
    }
    const float s = amax > 0.0f && qw4_bits_isfinite(amax) ? qw4_p6o_pick_scale(val, amax, 7.0f, -8.0f, 7.0f) : 0.0f;
    s4[ulong(n) * G + g] = half(s);
    for (uint e = 0u; e < 128u; e += 2u) {
        const int a = s > 0.0f ? int(clamp(rint(val(e) / s), -8.0f, 7.0f)) : 0;
        const int b = s > 0.0f ? int(clamp(rint(val(e + 1u) / s), -8.0f, 7.0f)) : 0;
        q4[(base + e) / 2u] = uchar((uint(a) & 0xFu) | ((uint(b) & 0xFu) << 4));
    }
}

// qw4_p6o_dq_quant_wht_i8: BF16 W [N, K] -> WHT-INT8 [N, K] + F16 [N, K / 128] with W'' = W D_σ H_128 / 128 (the packer's
// rotate_weights_wht: unnormalised Sylvester butterflies, strides 1, 2, 4, ... in FP32), so W'' x~ = W x for the
// engine's x~ = H_128 (σ ⊙ x). One thread per (row, 128-block). Buffers: 0 W BF16 | 1 q8 I8 | 2 s F16 | 3 params.
kernel void qw4_p6o_dq_quant_wht_i8(
    device const ushort*       w   [[buffer(0)]],
    device char*               q8  [[buffer(1)]],
    device half*               s8  [[buffer(2)]],
    constant Qw4P6oQuantParams& p  [[buffer(3)]],
    uint                       gid [[thread_position_in_grid]])
{
    const uint G = p.k / 128u;
    if (gid >= p.n * G) {
        return;
    }
    const uint n = gid / G, g = gid % G;
    const ulong base = ulong(n) * p.k + ulong(g) * 128u;
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    float t[128];
    for (uint e = 0u; e < 128u; ++e) {
        const float v = as_type<float>(uint(w[base + e]) << 16);
        const uint sb = p.sign_mode == 2u ? dq_seed_sign_bit(seed, g * 128u + e) : 0u;
        t[e] = sb != 0u ? -v : v;
    }
    for (uint h = 1u; h < 128u; h <<= 1) {
        for (uint i = 0u; i < 128u; i += 2u * h) {
            for (uint j = i; j < i + h; ++j) {
                const float a = t[j], b = t[j + h];
                t[j] = a + b;
                t[j + h] = a - b;
            }
        }
    }
    float amax = 0.0f;
    for (uint e = 0u; e < 128u; ++e) {
        t[e] *= (1.0f / 128.0f);
        amax = max(amax, fabs(t[e]));
    }
    auto val = [&](uint e) { return t[e]; };
    const float s = amax > 0.0f && qw4_bits_isfinite(amax) ? qw4_p6o_pick_scale(val, amax, 127.0f, -128.0f, 127.0f) : 0.0f;
    s8[ulong(n) * G + g] = half(s);
    for (uint e = 0u; e < 128u; ++e) {
        q8[base + e] = s > 0.0f ? char(int(clamp(rint(t[e] / s), -128.0f, 127.0f))) : char(0);
    }
}

// =========================================================================================================
// P6Q: multi-branch Tree-MTP draft head. ONE Q1 -> Q4 pass returns the top-B (B <= 4) exact Q4 logits of a row plus a
// full-vocabulary probability estimate, so a single MTP draft pass yields both the greedy token and its branch
// candidates (APPROXIMATE draft proposals: the exact target lm_head verifies every tree node, T = 0 spec off == on).
// Host rollback: DYNAMO_NO_P6Q_MTP_TREE=1 (linear P6O chain, src/models/qwen4/qwen4_mtp_tree.hpp).
//   qw4_head_q1_rr_topk_p6q<CPL, RPS, TOPK, SG, B, NR> (stage 1), per block of 8 RPS vocabulary rows and per activation
//     row of NR rows that share ONE Q1 / Q4 weight pass: the qw4_head_q1_rr_p6o Q1 screen, top-TOPK selection and exact
//     in-threadgroup Q4-g64 rerank (identical per-row arithmetic and candidate order: slot 0 == the p6o block winner,
//     bit for bit), then the block's best B reranked (value, id) pairs in qw4_q4_better order plus a block "tail"
//     log-sum-exp (m, s): the LSE of every row's Q1 coarse score EXCEPT the TOPK reranked rows, merged with the exact Q4
//     values of the reranked rows that are not emitted (rank >= B).
//   qw4_head_q1_rr_topk_p6q_stage2<B>, per activation row: the global top-B of the n_blocks * B pairs (NaN loses, ties
//     -> lowest id: slot 0 == qw4_head_q4_argmax_stage2's pick), lse = log(sum exp(emitted exact) + sum exp(tails)),
//     prob_k = exp(l_k - lse) (0 for a non-finite l_k), cum_mass = sum_k prob_k, margin = l_0 - l_1, tail_mass = the
//     tails' share of the partition sum. The Q1 tail is an ESTIMATE (sign-code scores): probabilities only steer the
//     draft tree's shape, never an emitted token.
// Buffers (stage 1): 0 xq U32 [rows, G, 20] (qw4_head_q1_prep_x per row) | 1 q1 U8 [V, D / 8] | 2 q1 scales F16
//   [V, D / SG] ([V] for SG = 0) | 3 x BF16 [rows, D] | 4 q4 U8 [V, D / 2] | 5 q4 scales F16 [V, D / 64]
//   | 6 blk_val F32 [rows, n_blocks, B] | 7 blk_id U32 [rows, n_blocks, B] | 8 blk_lse F32 [rows, n_blocks, 2]
//   | 9 Qw4HeadQ1TopkParams. Grid (n_blocks = ceil(V / (8 RPS)), ceil(rows / NR)) x 256.
// Buffers (stage 2): 0 blk_val | 1 blk_id | 2 blk_lse | 3 out Qw4HeadTopkOut [rows] | 4 Qw4HeadQ1TopkParams.
//   Grid rows x 1024.
// =========================================================================================================
struct Qw4HeadQ1TopkParams {
    uint vocab;
    uint d;         // 512 / 1024 / 2048
    uint groups;    // d / 64
    uint n_blocks;  // stage-1 threadgroups along x
    uint rows;      // activation rows (>= 1)
    uint pad0;
    uint pad1;
    uint pad2;
};
static_assert(sizeof(Qw4HeadQ1TopkParams) == 32, "Qw4HeadQ1TopkParams layout");

struct Qw4HeadTopkOut {
    uint  ids[4];      // top-B token ids (0xFFFFFFFF past B / for an invalid slot)
    float logits[4];   // exact Q4-g64 logits (NaN past B)
    float probs[4];    // full-vocabulary softmax estimate (0 for a non-finite logit)
    float lse;         // log partition-sum estimate
    float margin;      // logits[0] - logits[1] (NaN when B == 1 or either is non-finite)
    float cum_mass;    // sum_k probs[k]
    float tail_mass;   // share of the Q1-estimated tail in the partition sum
};
static_assert(sizeof(Qw4HeadTopkOut) == 64, "Qw4HeadTopkOut layout");

// LSE accumulator (m, s) with s == 0 meaning empty (no infinity sentinels under fast-math); non-finite values skipped.
static inline void qw4_p6q_lse_add(thread float& m, thread float& s, float v) {
    if (!qw4_bits_isfinite(v)) {
        return;
    }
    if (!(s > 0.0f)) {
        m = v;
        s = 1.0f;
    } else if (v > m) {
        s = fma(s, exp(m - v), 1.0f);
        m = v;
    } else {
        s += exp(v - m);
    }
}

static inline void qw4_p6q_lse_merge(thread float& m, thread float& s, float m2, float s2) {
    if (!(s2 > 0.0f) || !qw4_bits_isfinite(s2) || !qw4_bits_isfinite(m2)) {
        return;
    }
    if (!(s > 0.0f)) {
        m = m2;
        s = s2;
    } else if (m2 > m) {
        s = fma(s, exp(m - m2), s2);
        m = m2;
    } else {
        s = fma(s2, exp(m2 - m), s);
    }
}

// Simdgroup-wide top-B of the lanes' sorted (qw4_q4_better order, slot 0 best) lists of B entries with unique ids: B
// rounds of a simdgroup best over the list heads, the owning lane pops its head. Result identical on every lane.
template <uint B>
static inline void qw4_p6q_simd_topb(thread float* bv, thread uint* bi, thread float* ov, thread uint* oi) {
    for (uint k = 0u; k < B; ++k) {
        float wv = bv[0];
        uint  wi = bi[0];
        qw4_p6o_simd_best(wv, wi);
        ov[k] = wv;
        oi[k] = wi;
        if (wi != 0xFFFFFFFFu && bi[0] == wi) {  // an invalid winner leaves only invalid heads: nothing to pop
            for (uint j = 0u; j + 1u < B; ++j) {
                bv[j] = bv[j + 1u];
                bi[j] = bi[j + 1u];
            }
            bv[B - 1u] = as_type<float>(0x7FC00000u);
            bi[B - 1u] = 0xFFFFFFFFu;
        }
    }
}

// Simdgroup-wide merge of the lanes' (m, s) LSE pairs (s == 0: empty). Result identical on every lane.
static inline void qw4_p6q_simd_lse(thread float& m, thread float& s) {
    const bool  ok = s > 0.0f && qw4_bits_isfinite(s) && qw4_bits_isfinite(m);
    const float mv = simd_max(ok ? m : -3.0e38f);
    s = simd_sum(ok ? s * exp(m - mv) : 0.0f);
    m = s > 0.0f ? mv : 0.0f;
}

template <uint CPL, uint RPS, uint TOPK, uint SG, uint B, uint NR>
kernel void qw4_head_q1_rr_topk_p6q(
    device const uint*            xq      [[buffer(0)]],
    device const uchar*           q1      [[buffer(1)]],
    device const half*            sc1     [[buffer(2)]],
    device const ushort*          x       [[buffer(3)]],
    device const uchar*           q4      [[buffer(4)]],
    device const half*            sc4     [[buffer(5)]],
    device float*                 blk_val [[buffer(6)]],
    device uint*                  blk_id  [[buffer(7)]],
    device float*                 blk_lse [[buffer(8)]],
    constant Qw4HeadQ1TopkParams& p       [[buffer(9)]],
    uint2                         tgp     [[threadgroup_position_in_grid]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    constexpr uint GPR = 8u * CPL;                   // 64-groups per row (D / 64)
    constexpr uint RPP = 32u / GPR;                  // vocabulary rows per simdgroup pass
    constexpr uint SPG = SG == 0u ? GPR : SG / 64u;  // 64-groups per Q1 scale (SG = 0: one scale per row)
    constexpr uint SPR = GPR / SPG;                  // Q1 scales per vocabulary row
    static_assert(RPS % RPP == 0u, "rows per simdgroup must be a multiple of rows per pass");
    static_assert(TOPK >= 1u && TOPK <= 8u, "1..8 reranked candidates per block");
    static_assert(B >= 1u && B <= TOPK && B <= 4u, "top-B (B <= min(TOPK, 4)) emitted per block");
    static_assert(NR == 1u || NR == 2u || NR == 4u, "1 | 2 | 4 activation rows per weight pass");
    static_assert(SG == 0u || SG == 64u || SG == 128u, "Q1 scale group 64 | 128 | row (0)");
    static_assert(RPS <= 32u, "one lane owns each of the simdgroup's rows for the tail LSE");
    constexpr uint NPASS = RPS / RPP;
    constexpr uint NE = 8u * TOPK;                   // per activation row: 8 simdgroup lists of TOPK
    constexpr uint NC = NR * TOPK;                   // reranked candidates per threadgroup
    threadgroup float tv[NR * NE];
    threadgroup uint  ti[NR * NE];
    threadgroup float tm[NR * 8u];
    threadgroup float ts[NR * 8u];
    threadgroup uint  tc[NC];
    threadgroup float tq[NC];
    threadgroup float rv[NC];
    threadgroup uint  ri[NC];
    const uint tg = tgp.x;
    const uint row0 = tgp.y * NR;
    const uint g = lane % GPR;
    const uint rr = lane / GPR;
    uint  A[NR][16];
    float sx[NR];
    int   C[NR];
    bool  xbad[NR];
    for (uint r = 0u; r < NR; ++r) {
        const uint row = min(row0 + r, p.rows - 1u);  // clamped rows are computed, never written
        device const uint* xg = xq + (ulong(row) * ulong(p.groups) + ulong(g)) * 20ul;
        for (uint i = 0u; i < 16u; ++i) {
            A[r][i] = xg[i];
        }
        sx[r] = as_type<float>(xg[16]);
        C[r] = as_type<int>(xg[17]);
        xbad[r] = simd_or(xg[18]) != 0u;
    }
    const ulong rb = ulong(GPR) * 8ul;  // bytes per q1 row
    float bv[NR][TOPK];
    uint  bi[NR][TOPK];
    float own_v[NR];  // lane l < RPS owns row n0 + l of this simdgroup for the tail LSE (one exp per lane, not per row)
    for (uint r = 0u; r < NR; ++r) {
        for (uint k = 0u; k < TOPK; ++k) {
            bv[r][k] = as_type<float>(0x7FC00000u);
            bi[r][k] = 0xFFFFFFFFu;
        }
        own_v[r] = 0.0f;
    }
    const uint n0 = (tg * 8u + sg) * RPS;
    const ushort own_src = ushort((lane % RPP) * GPR);  // a lane of the row group that holds the owned row's score
    const uint   own_ps = lane / RPP;                   // pass that scores the owned row
    for (uint ps = 0u; ps < NPASS; ++ps) {
        const uint n = n0 + ps * RPP + rr;
        const bool ok = n < p.vocab;
        const ulong nc = ulong(ok ? n : 0u);  // clamped rows are computed (all lanes shuffle), never picked
        const uint2 b = *reinterpret_cast<device const uint2*>(q1 + nc * rb + ulong(g) * 8ul);
        const float sw = float(sc1[nc * SPR + g / SPG]);
        for (uint r = 0u; r < NR; ++r) {
            int t = 0;
            for (uint j = 0u; j < 8u; ++j) {
                t += int(popcount(b.x & A[r][2u * j]) + popcount(b.y & A[r][2u * j + 1u])) << j;
            }
            const int dot = 2 * t - 256 * int(popcount(b.x) + popcount(b.y)) + C[r];
            float v = float(dot) * (sx[r] * sw);
            for (uint o = 1u; o < GPR; o <<= 1) {
                v += simd_shuffle_xor(v, ushort(o));
            }
            v = xbad[r] ? 0.0f : v;
            if (ok) {
                qw4_p6o_topk_insert<TOPK>(bv[r], bi[r], v, n);
            }
            const float vo = simd_shuffle(v, own_src);
            own_v[r] = own_ps == ps ? vo : own_v[r];
        }
    }
    // Per activation row: simdgroup LSE of the RPS owned Q1 scores (identical on every lane).
    const bool own = lane < RPS && n0 + lane < p.vocab;
    float lm[NR];
    float ls[NR];
    for (uint r = 0u; r < NR; ++r) {
        const bool  okv = own && qw4_bits_isfinite(own_v[r]);
        const float mv = simd_max(okv ? own_v[r] : -3.0e38f);
        ls[r] = simd_sum(okv ? exp(own_v[r] - mv) : 0.0f);
        lm[r] = ls[r] > 0.0f ? mv : 0.0f;
    }
    for (uint o = GPR; o < 32u; o <<= 1) {  // merge the row groups' (disjoint-row) lists
        for (uint r = 0u; r < NR; ++r) {
            float ov[TOPK];
            uint  oi[TOPK];
            for (uint k = 0u; k < TOPK; ++k) {
                ov[k] = simd_shuffle_xor(bv[r][k], ushort(o));
                oi[k] = simd_shuffle_xor(bi[r][k], ushort(o));
            }
            for (uint k = 0u; k < TOPK; ++k) {
                qw4_p6o_topk_insert<TOPK>(bv[r], bi[r], ov[k], oi[k]);
            }
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < NR; ++r) {
            for (uint k = 0u; k < TOPK; ++k) {
                tv[r * NE + sg * TOPK + k] = bv[r][k];
                ti[r * NE + sg * TOPK + k] = bi[r][k];
            }
            tm[r * 8u + sg] = lm[r];
            ts[r * 8u + sg] = ls[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        // Per activation row, the p6o simdgroup-parallel top-TOPK of the 8 x TOPK lists (rounds of best + removal).
        for (uint r = 0u; r < NR; ++r) {
            float ev[2];
            uint  ei[2];
            for (uint h = 0u; h < 2u; ++h) {
                const uint e = lane + 32u * h;
                ev[h] = e < NE ? tv[r * NE + e] : as_type<float>(0x7FC00000u);
                ei[h] = e < NE ? ti[r * NE + e] : 0xFFFFFFFFu;
            }
            for (uint k = 0u; k < TOPK; ++k) {
                const bool  b1 = qw4_q4_better(ev[1], ei[1], ev[0], ei[0]);
                float wv = b1 ? ev[1] : ev[0];
                uint  wi = b1 ? ei[1] : ei[0];
                qw4_p6o_simd_best(wv, wi);
                if (lane == 0u) {
                    tc[r * TOPK + k] = wi;
                    tq[r * TOPK + k] = wv;
                }
                if (wi != 0xFFFFFFFFu) {
                    if (ei[0] == wi) {
                        ev[0] = as_type<float>(0x7FC00000u);
                        ei[0] = 0xFFFFFFFFu;
                    }
                    if (ei[1] == wi) {
                        ev[1] = as_type<float>(0x7FC00000u);
                        ei[1] = 0xFFFFFFFFu;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Exact Q4-g64 rerank (the p6o per-candidate code): simdgroup sg scores candidates sg, sg + 8, ...
    for (uint j = sg; j < NC; j += 8u) {
        const uint row = min(row0 + j / TOPK, p.rows - 1u);
        const uint gid = tc[j];
        float s = as_type<float>(0x7FC00000u);
        uint  id = 0xFFFFFFFFu;
        if (gid < p.vocab) {  // uniform per simdgroup
            device const ushort* xr = x + ulong(row) * ulong(p.d);
            device const uint2*  qr = reinterpret_cast<device const uint2*>(q4 + ulong(gid) * (ulong(p.d) / 2ul));
            device const half*   sr = sc4 + ulong(gid) * p.groups;
            float acc = 0.0f;
            for (uint i = 0u; i < CPL; ++i) {
                const uint c = lane + 32u * i;
                device const uint4* x4 = reinterpret_cast<device const uint4*>(xr + c * 16u);
                float xf[16];
                qw4_unpack8(x4[0], xf);
                qw4_unpack8(x4[1], xf + 8);
                const uint2 v = qr[c];
                float f[16];
                qw4_q4_unpack8(v.x, f);
                qw4_q4_unpack8(v.y, f + 8);
                float d = 0.0f;
                for (uint e = 0u; e < 16u; ++e) {
                    d = fma(f[e], xf[e], d);
                }
                acc = fma(d, float(sr[c >> 2]), acc);
            }
            s = simd_sum(acc);
            id = gid;
        }
        if (lane == 0u) {
            rv[j] = s;
            ri[j] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < NR) {
        const uint r = lane;
        const uint row = row0 + r;
        if (row < p.rows) {
            float m = tm[r * 8u];
            float s = ts[r * 8u];
            for (uint q = 1u; q < 8u; ++q) {
                qw4_p6q_lse_merge(m, s, tm[r * 8u + q], ts[r * 8u + q]);
            }
            if (s > 0.0f) {  // remove the reranked rows' Q1 terms (they re-enter with exact values below)
                float sub = 0.0f;
                for (uint k = 0u; k < TOPK; ++k) {
                    const float q = tq[r * TOPK + k];
                    if (tc[r * TOPK + k] < p.vocab && qw4_bits_isfinite(q)) {
                        sub += exp(q - m);
                    }
                }
                s = max(s - sub, 0.0f);
            }
            float ov[B];
            uint  oi[B];
            for (uint k = 0u; k < B; ++k) {
                ov[k] = as_type<float>(0x7FC00000u);
                oi[k] = 0xFFFFFFFFu;
            }
            for (uint k = 0u; k < TOPK; ++k) {
                qw4_p6o_topk_insert<B>(ov, oi, rv[r * TOPK + k], ri[r * TOPK + k]);
            }
            for (uint k = 0u; k < TOPK; ++k) {  // reranked but not emitted -> exact tail terms
                const uint id = ri[r * TOPK + k];
                bool emitted = false;
                for (uint e = 0u; e < B; ++e) {
                    emitted = emitted || oi[e] == id;
                }
                if (!emitted && id < p.vocab) {
                    qw4_p6q_lse_add(m, s, rv[r * TOPK + k]);
                }
            }
            const ulong base = (ulong(row) * ulong(p.n_blocks) + ulong(tg)) * ulong(B);
            for (uint k = 0u; k < B; ++k) {
                blk_val[base + k] = ov[k];
                blk_id[base + k] = oi[k];
            }
            const ulong lb = (ulong(row) * ulong(p.n_blocks) + ulong(tg)) * 2ul;
            blk_lse[lb + 0ul] = s > 0.0f ? m : 0.0f;
            blk_lse[lb + 1ul] = s;
        }
    }
}

#define QW4_Q1RRT_SIG                                                                                       \
    device const uint*, device const uchar*, device const half*, device const ushort*, device const uchar*,\
    device const half*, device float*, device uint*, device float*, constant Qw4HeadQ1TopkParams&, uint2,  \
    uint, uint
#define QW4_Q1RRT_INST(C, R, BL, K, S, T, N)                                                                \
    template [[host_name("qw4_head_q1_rr_topk_p6q_c" #C "_b" #BL "_k" #K "_s" #S "_t" #T "_r" #N)]]          \
    kernel void qw4_head_q1_rr_topk_p6q<C##u, R##u, K##u, S##u, T##u, N##u>(QW4_Q1RRT_SIG);
#define QW4_Q1RRT_CPL(R, BL, K, S, T, N)                                                                    \
    QW4_Q1RRT_INST(1, R, BL, K, S, T, N) QW4_Q1RRT_INST(2, R, BL, K, S, T, N) QW4_Q1RRT_INST(4, R, BL, K, S, T, N)
// The shipped P6O default (128-row blocks, top-4 reranked rows, per-row Q1 scale) at B = 2 | 4. Rows-batched passes
// default to NR = 1 (activation rows on grid y: 4 rows 0.889x of 4 sequential p6o picks, fleetq #18916); NR = 2
// shares the weight pass but measured a tie (the Q1 screen is ALU-bound), NR = 4 spills (1.68x, not instantiated).
QW4_Q1RRT_CPL(16, 128, 4, 0, 2, 1)
QW4_Q1RRT_CPL(16, 128, 4, 0, 4, 1)
QW4_Q1RRT_CPL(16, 128, 4, 0, 4, 2)
#undef QW4_Q1RRT_CPL
#undef QW4_Q1RRT_INST
#undef QW4_Q1RRT_SIG

template <uint B>
kernel void qw4_head_q1_rr_topk_p6q_stage2(
    device const float*           blk_val [[buffer(0)]],
    device const uint*            blk_id  [[buffer(1)]],
    device const float*           blk_lse [[buffer(2)]],
    device Qw4HeadTopkOut*        out     [[buffer(3)]],
    constant Qw4HeadQ1TopkParams& p       [[buffer(4)]],
    uint                          row     [[threadgroup_position_in_grid]],
    uint                          tid     [[thread_index_in_threadgroup]],
    uint                          sg      [[simdgroup_index_in_threadgroup]],
    uint                          lane    [[thread_index_in_simdgroup]])
{
    static_assert(B >= 1u && B <= 4u, "top-B, B <= 4");
    threadgroup float tv[32u * B];
    threadgroup uint  ti[32u * B];
    threadgroup float tl[32u * 4u];
    if (row >= p.rows) {  // uniform per threadgroup
        return;
    }
    const uint ne = p.n_blocks * B;
    device const float* bvp = blk_val + ulong(row) * ulong(ne);
    device const uint*  bip = blk_id + ulong(row) * ulong(ne);
    device const float* blp = blk_lse + ulong(row) * ulong(p.n_blocks) * 2ul;
    float bv[B];
    uint  bi[B];
    for (uint k = 0u; k < B; ++k) {
        bv[k] = as_type<float>(0x7FC00000u);
        bi[k] = 0xFFFFFFFFu;
    }
    float me = 0.0f, se = 0.0f, mt = 0.0f, st = 0.0f;  // exact emitted / tail LSE accumulators
    for (uint i = tid; i < ne; i += 1024u) {
        const float v = bvp[i];
        const uint  id = bip[i];
        qw4_p6o_topk_insert<B>(bv, bi, v, id);
        if (id < p.vocab) {
            qw4_p6q_lse_add(me, se, v);
        }
    }
    for (uint i = tid; i < p.n_blocks; i += 1024u) {
        qw4_p6q_lse_merge(mt, st, blp[2u * i], blp[2u * i + 1u]);
    }
    float wv[B];
    uint  wi[B];
    qw4_p6q_simd_topb<B>(bv, bi, wv, wi);
    qw4_p6q_simd_lse(me, se);
    qw4_p6q_simd_lse(mt, st);
    if (lane == 0u) {
        for (uint k = 0u; k < B; ++k) {
            tv[sg * B + k] = wv[k];
            ti[sg * B + k] = wi[k];
        }
        tl[sg * 4u + 0u] = me;
        tl[sg * 4u + 1u] = se;
        tl[sg * 4u + 2u] = mt;
        tl[sg * 4u + 3u] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) {
        return;
    }
    // Simdgroup 0: lane l holds simdgroup l's sorted top-B list and LSE pairs (1024 threads = 32 simdgroups).
    for (uint k = 0u; k < B; ++k) {
        bv[k] = tv[lane * B + k];
        bi[k] = ti[lane * B + k];
    }
    me = tl[lane * 4u + 0u];
    se = tl[lane * 4u + 1u];
    mt = tl[lane * 4u + 2u];
    st = tl[lane * 4u + 3u];
    qw4_p6q_simd_topb<B>(bv, bi, wv, wi);
    qw4_p6q_simd_lse(me, se);
    qw4_p6q_simd_lse(mt, st);
    if (lane != 0u) {
        return;
    }
    float m = me, s = se;
    qw4_p6q_lse_merge(m, s, mt, st);
    const bool  have = s > 0.0f;
    const float lse = have ? m + log(s) : as_type<float>(0x7FC00000u);
    Qw4HeadTopkOut o;
    float cum = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        o.ids[k] = 0xFFFFFFFFu;
        o.logits[k] = as_type<float>(0x7FC00000u);
        o.probs[k] = 0.0f;
    }
    for (uint k = 0u; k < B; ++k) {
        o.ids[k] = wi[k];
        o.logits[k] = wv[k];
        const bool fin = have && wi[k] < p.vocab && qw4_bits_isfinite(wv[k]);
        o.probs[k] = fin ? exp(wv[k] - lse) : 0.0f;
        cum += o.probs[k];
    }
    constexpr uint K1 = B >= 2u ? 1u : 0u;
    o.lse = lse;
    o.margin = (B >= 2u && qw4_bits_isfinite(wv[0]) && qw4_bits_isfinite(wv[K1])) ? wv[0] - wv[K1]
                                                                                    : as_type<float>(0x7FC00000u);
    o.cum_mass = cum;
    o.tail_mass = (have && st > 0.0f) ? (st * exp(mt - m)) / s : 0.0f;
    out[row] = o;
}

#define QW4_Q1RRT2_SIG                                                                                      \
    device const float*, device const uint*, device const float*, device Qw4HeadTopkOut*,                  \
    constant Qw4HeadQ1TopkParams&, uint, uint, uint, uint
template [[host_name("qw4_head_q1_rr_topk_p6q_stage2_t2")]]
kernel void qw4_head_q1_rr_topk_p6q_stage2<2u>(QW4_Q1RRT2_SIG);
template [[host_name("qw4_head_q1_rr_topk_p6q_stage2_t4")]]
kernel void qw4_head_q1_rr_topk_p6q_stage2<4u>(QW4_Q1RRT2_SIG);
#undef QW4_Q1RRT2_SIG

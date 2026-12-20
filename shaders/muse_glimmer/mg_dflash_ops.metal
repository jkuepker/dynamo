// shaders/muse_glimmer/mg_dflash_ops.metal — Muse-Glimmer DFlash-2 drafter ops (IEEE-strict -fno-fast-math).
//
// Math: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md §6 + the op-for-op DFlash2 reference
// tools/eval/qwen4_dflash_reference.py (dyn_conv_f32 / conv_res_norm / _attn / _select), with the Muse-Glimmer
// drafter constants: eps 1e-5, theta 5e5, Hq 32 / Hkv 8, Dh 128, SWA 2048, is_causal = false, conv K = 2, g = 16,
// selector rank 256, top-16. The drafter's RMSNorms (hidden_norm, norm, input / post_attention, q_norm / k_norm)
// are plain `x * w` with eps 1e-5: mg_rmsnorm mode 1 / mg_qk_norm_rope norm_mode 2 (mg_ops_strict.metal).
//
//   mg_df_dyn_conv          grouped dynamic depthwise conv (attention_conv / mlp_conv); mode 1 fuses branch 1 +
//                           residual + RMSNorm of the UNROUNDED sum (conv_res_norm). Tap 1 is causal inside the
//                           block (zero for block row 0), so rows-exact means prefix-consistent (row t depends on
//                           rows <= t only).
//   mg_bf16_gemv            BF16 [N, K] GEMV (kernel_projection, hidden_projection), rows-exact R = 1..32.
//   mg_df_tap_concat        fc input: [rows, n_taps * H] from the 5 captured target layers.
//   mg_df_top16             per-row top-16 of logits * mult (desc, ties -> lowest id, non-finite -> -3e38).
//   mg_df_candidate_selector rank-R pairwise selector, sequential greedy picks (one threadgroup).
//   mg_df_attn_block        non-causal SWA block attention: shared mg_attn_row_head core (lo_mode = 1, use_mask = 1,
//                           masks = all block bits), block K / V written at slots anchor .. anchor + B - 1.

#include "mg_common.h"

// ---------------------------------------------------------------------------------------------------------
// Dynamic conv. Grid (rows) x 256 threads.
// Buffers: 0 x | 1 dkp BF16 [rows, dk_stride] | 2 base BF16 [2, K, dim] | 3 resid | 4 norm_w | 5 y | 6 n_out | 7 params
// ---------------------------------------------------------------------------------------------------------
static inline float mg_dyn_conv_acc(device const ushort* x, device const ushort* dkp, device const ushort* base,
                                    constant MgDynConvParams& p, uint t, uint c) {
    const uint G = p.dim / 16u;
    float acc = 0.0f;
    for (uint tap = 0u; tap < p.ktaps; ++tap) {
        if (t < tap) {
            continue;
        }
        const float xv = mg_bf2f(x[ulong(t - tap) * p.x_stride + c]);
        const float bk = mg_bf2f(base[(ulong(p.branch) * p.ktaps + tap) * p.dim + c]);
        const float dk = mg_bf2f(dkp[ulong(t) * p.dk_stride + (p.branch * p.ktaps + tap) * G + c / 16u]);
        acc = acc + (bk * xv + dk * xv);
    }
    return acc;
}

kernel void mg_df_dyn_conv(
    device const ushort*      x      [[buffer(0)]],
    device const ushort*      dkp    [[buffer(1)]],
    device const ushort*      base   [[buffer(2)]],
    device const ushort*      resid  [[buffer(3)]],
    device const ushort*      norm_w [[buffer(4)]],
    device ushort*            y      [[buffer(5)]],
    device ushort*            n_out  [[buffer(6)]],
    constant MgDynConvParams& p      [[buffer(7)]],
    uint                      tg     [[threadgroup_position_in_grid]],
    uint                      tid    [[thread_index_in_threadgroup]],
    uint                      sg     [[simdgroup_index_in_threadgroup]],
    uint                      lane   [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8];
    const uint t = tg;
    if (t >= p.rows) {
        return;
    }
    if (p.mode == 0u) {
        for (uint c = tid; c < p.dim; c += 256u) {
            y[ulong(t) * p.y_stride + c] = mg_f2bf(mg_dyn_conv_acc(x, dkp, base, p, t, c));
        }
        return;
    }
    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float s = mg_dyn_conv_acc(x, dkp, base, p, t, c) + mg_bf2f(resid[ulong(t) * p.r_stride + c]);
        y[ulong(t) * p.y_stride + c] = mg_f2bf(s);
        ss = fma(s, s, ss);
    }
    const float inv = mg_rms_inv(mg_tg_sum256(ss, scratch, sg, lane), p.dim, p.eps);
    for (uint c = tid; c < p.dim; c += 256u) {
        const float s = mg_dyn_conv_acc(x, dkp, base, p, t, c) + mg_bf2f(resid[ulong(t) * p.r_stride + c]);
        n_out[ulong(t) * p.n_stride + c] = mg_f2bf((s * inv) * mg_bf2f(norm_w[c]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// BF16 GEMV, rows-exact. Grid (ceil(N / 8)) x 128 threads (4 simdgroups x 2 columns); lane l owns the 8-column
// chunks l, l + 32, ... ascending (fixed fma chain), one simd_sum per (row, column).
// Buffers: 0 x BF16 | 1 w BF16 [N, K] | 2 y (BF16 | F32) | 3 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_bf16_gemv(
    device const ushort*       x    [[buffer(0)]],
    device const ushort*       w    [[buffer(1)]],
    device void*               y    [[buffer(2)]],
    constant MgBf16GemvParams& p    [[buffer(3)]],
    uint                       tg   [[threadgroup_position_in_grid]],
    uint                       sg   [[simdgroup_index_in_threadgroup]],
    uint                       lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg * 4u + sg) * 2u;
    if (n0 >= p.n) {
        return;
    }
    const uint ncol = min(2u, p.n - n0);
    const uint KC   = p.k / 8u;
    for (uint rb = 0u; rb < p.rows; rb += 8u) {
        const uint nr = min(8u, p.rows - rb);
        float acc[8][2];
        for (uint r = 0u; r < 8u; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        for (uint ch = lane; ch < KC; ch += 32u) {
            float wf[2][8];
            for (uint c = 0u; c < 2u; ++c) {
                const ulong n  = ulong(n0 + min(c, ncol - 1u));
                const uint4 wv = *reinterpret_cast<device const uint4*>(w + n * p.k + ulong(ch) * 8u);
                const uint  ww[4] = {wv.x, wv.y, wv.z, wv.w};
                for (uint i = 0u; i < 4u; ++i) {
                    wf[c][2u * i]      = as_type<float>(ww[i] << 16);
                    wf[c][2u * i + 1u] = as_type<float>(ww[i] & 0xFFFF0000u);
                }
            }
            for (uint r = 0u; r < nr; ++r) {
                const uint4 xv = *reinterpret_cast<device const uint4*>(x + ulong(rb + r) * p.x_stride + ulong(ch) * 8u);
                const uint  xx[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
                for (uint i = 0u; i < 4u; ++i) {
                    xf[2u * i]      = as_type<float>(xx[i] << 16);
                    xf[2u * i + 1u] = as_type<float>(xx[i] & 0xFFFF0000u);
                }
                for (uint c = 0u; c < 2u; ++c) {
                    float a = acc[r][c];
                    for (uint j = 0u; j < 8u; ++j) {
                        a = fma(wf[c][j], xf[j], a);
                    }
                    acc[r][c] = a;
                }
            }
        }
        for (uint r = 0u; r < nr; ++r) {
            for (uint c = 0u; c < 2u; ++c) {
                const float v = simd_sum(acc[r][c]);
                if (lane == 0u && c < ncol) {
                    const ulong yi = ulong(rb + r) * p.y_stride + n0 + c;
                    if (p.out_f32 != 0u) {
                        reinterpret_cast<device float*>(y)[yi] = v;
                    } else {
                        reinterpret_cast<device ushort*>(y)[yi] = mg_f2bf(v);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Tap concat. Grid (ceil(n_taps * dim / 256), rows) x 256. Buffers: 0 taps BF16 | 1 dst BF16 | 2 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_df_tap_concat(
    device const ushort*        taps [[buffer(0)]],
    device ushort*              dst  [[buffer(1)]],
    constant MgTapConcatParams& p    [[buffer(2)]],
    uint2                       gid  [[thread_position_in_grid]])
{
    const uint i = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || i >= p.n_taps * p.dim) {
        return;
    }
    const uint t = i / p.dim;
    const uint d = i - t * p.dim;
    dst[ulong(r) * p.dst_stride + i] = taps[ulong(t) * p.tap_stride + ulong(r) * p.src_stride + d];
}

// ---------------------------------------------------------------------------------------------------------
// Top-16 (16 exclusion passes of an exact (value desc, id asc) total-order argmax). Grid (rows) x 1024.
// Buffers: 0 logits F32 | 1 out_ids I32 [rows, 16] | 2 out_vals F32 [rows, 16] | 3 params
// ---------------------------------------------------------------------------------------------------------
static inline bool mg_t16_before(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

kernel void mg_df_top16(
    device const float*     x        [[buffer(0)]],
    device int*             out_ids  [[buffer(1)]],
    device float*           out_vals [[buffer(2)]],
    constant MgTop16Params& p        [[buffer(3)]],
    uint                    tg       [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    sg       [[simdgroup_index_in_threadgroup]],
    uint                    lane     [[thread_index_in_simdgroup]])
{
    threadgroup float s_v[32];
    threadgroup uint  s_i[32];
    threadgroup float s_pv;
    threadgroup uint  s_pi;
    const uint r = tg;
    if (r >= p.rows) {
        return;
    }
    device const float* xr = x + ulong(r) * p.x_stride;
    float pv = INFINITY;   // previous pick (exclusive upper bound in the total order)
    uint  pi = 0u;
    bool  first = true;
    for (uint k = 0u; k < MG_TOPK; ++k) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint i = tid; i < p.n; i += 1024u) {
            float v = xr[i] * p.mult;
            if (!isfinite(v)) {
                v = -3.0e38f;
            }
            const bool after = first || mg_t16_before(pv, pi, v, i);
            if (after && mg_t16_before(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const uint  oi = simd_shuffle_xor(bi, o);
            if (mg_t16_before(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_v[sg] = bv;
            s_i[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            for (uint s = 0u; s < 32u; ++s) {
                if (mg_t16_before(s_v[s], s_i[s], bv, bi)) {
                    bv = s_v[s];
                    bi = s_i[s];
                }
            }
            out_ids[ulong(r) * MG_TOPK + k]  = (bi == 0xFFFFFFFFu) ? -1 : int(bi);
            out_vals[ulong(r) * MG_TOPK + k] = bv;
            s_pv = bv;
            s_pi = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pv = s_pv;
        pi = s_pi;
        first = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Candidate selector. ONE threadgroup of 512 threads (16 simdgroups = 16 candidates).
// Buffers: 0 cand_ids I32 [k, 16] | 1 cand_vals F32 [k, 16] | 2 hproj F32 [k, hproj_stride] | 3 pred BF16 [V, rank]
//          4 succ BF16 [V, rank] | 5 picks I32 [k] (-1 after a stop) | 6 sel_logits F32 [k, 16] (-inf invalid) | 7 params
// ---------------------------------------------------------------------------------------------------------
kernel void mg_df_candidate_selector(
    device const int*          cand_ids  [[buffer(0)]],
    device const float*        cand_vals [[buffer(1)]],
    device const float*        hproj     [[buffer(2)]],
    device const ushort*       pred      [[buffer(3)]],
    device const ushort*       succ      [[buffer(4)]],
    device int*                picks     [[buffer(5)]],
    device float*              sel       [[buffer(6)]],
    constant MgSelectorParams& p         [[buffer(7)]],
    uint                       tid       [[thread_index_in_threadgroup]],
    uint                       sg        [[simdgroup_index_in_threadgroup]],
    uint                       lane      [[thread_index_in_simdgroup]])
{
    threadgroup float ph[MG_SEL_MAX_RANK];
    threadgroup float s_raw[MG_TOPK];
    threadgroup int   s_prev;
    threadgroup int   s_stop;
    if (tid == 0u) {
        s_prev = p.anchor;
        s_stop = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < p.k_rows; ++s) {
        if (s_stop != 0) {
            if (tid == 0u) {
                picks[s] = -1;
            }
            if (tid < MG_TOPK) {
                sel[ulong(s) * MG_TOPK + tid] = -INFINITY;
            }
            continue;
        }
        const int  prev  = s_prev;
        const bool pv_ok = prev >= 0 && uint(prev) < p.vocab;
        for (uint d = tid; d < p.rank; d += 512u) {
            ph[d] = pv_ok ? mg_bf2f(pred[ulong(uint(prev)) * p.rank + d]) * hproj[ulong(s) * p.hproj_stride + d]
                          : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint j   = sg;
            const int  vid = cand_ids[ulong(s) * MG_TOPK + j];
            const bool ok  = vid >= 0 && uint(vid) < p.vocab;
            float d = 0.0f;
            if (ok) {
                for (uint e = lane; e < p.rank; e += 32u) {
                    d = fma(mg_bf2f(succ[ulong(uint(vid)) * p.rank + e]), ph[e], d);
                }
            }
            d = simd_sum(d);
            if (lane == 0u) {
                float raw = cand_vals[ulong(s) * MG_TOPK + j] + d;
                if (p.softcap > 0.0f) {
                    raw = p.softcap * precise::tanh(raw / p.softcap);
                }
                raw = ok ? raw : -INFINITY;
                s_raw[j] = raw;
                sel[ulong(s) * MG_TOPK + j] = raw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best = -INFINITY;
            int   bid  = -1;
            for (uint j = 0u; j < MG_TOPK; ++j) {
                const float v   = s_raw[j];
                const int   vid = cand_ids[ulong(s) * MG_TOPK + j];
                if (!isfinite(v)) {
                    continue;
                }
                if (bid < 0 || v > best || (v == best && vid < bid)) {
                    best = v;
                    bid  = vid;
                }
            }
            picks[s] = bid;
            if (bid < 0) {
                s_stop = 1;
            } else {
                s_prev = bid;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Non-causal SWA block attention (DFlash-2). Same ABI as mg_attn_decode.
// ---------------------------------------------------------------------------------------------------------
kernel void mg_df_attn_block(
    device const ushort*   q          [[buffer(0)]],
    device const ushort*   k_pool     [[buffer(1)]],
    device const ushort*   v_pool     [[buffer(2)]],
    device const int*      page_table [[buffer(3)]],
    device const int*      positions  [[buffer(4)]],
    device const uint*     masks      [[buffer(5)]],
    device ushort*         out        [[buffer(6)]],
    constant MgAttnParams& p          [[buffer(7)]],
    uint2                  tg         [[threadgroup_position_in_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]])
{
    threadgroup uint  t_slots[MG_MAX_TREE_ROWS];
    threadgroup float t_m[MG_ATTN_SPLITS];
    threadgroup float t_l[MG_ATTN_SPLITS];
    threadgroup float t_acc[MG_ATTN_SPLITS * MG_HEAD_DIM];
    if (tg.x >= p.rows || tg.y >= p.hq) {
        return;
    }
    mg_attn_row_head(q, k_pool, v_pool, page_table, positions, masks, out, p, tg.x, tg.y, tid, sg, lane, t_slots,
                     t_m, t_l, t_acc);
}

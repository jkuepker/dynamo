// shaders/qwen4/qw4_bf16_gemv.metal — Qwen4 dense BF16 GEMV (decode / verify, R = 1..8), IEEE-strict.
//
// Contract §0.5 / roadmap §9.4: every dense BF16 projection (GDN in/out proj, attention q/k/v/o, QSA
// index_qk_proj, HC W_dn / W_up / W_inj, shared expert, router, PLE key/value, lm_head):
//     y[r, n] = rA( sum_k float(W[n, k]) * float(x[r, k]) )      (FP32 accumulate, one BF16 rounding)
// or the raw FP32 sum when `out_f32 = 1` (logits).
//
// Rows-exact (G0): one simdgroup owns output n for ALL rows. Lane l accumulates the 8-element chunks
// c = l, l + 32, ... with a fixed `fma` chain per row, then a fixed xor-butterfly tree. The per-row
// arithmetic is the same instruction sequence for every R, so row r of an R-row call is bit-identical to a
// 1-row call on that row.
//
// Optional fused HcWrite epilogue (`hc_fuse = 1`, contract §3.5): X_s <- rA(X_s + rA(y * inj_s)) for all
// streams, sharing `qw4_hc_write_elem` with the unfused `qw4_hc_write` (fused == unfused bitwise).
//
// Buffers: 0 x BF16 [R, x_stride] | 1 W BF16 [N, K] | 2 y (BF16 or F32) [R, y_stride]
//          3 X BF16 [R, hc_row_stride] (hc_fuse) | 4 inj BF16 [R, inj_stride] (hc_fuse) | 5 params
// Grid: ceil(N / 8) threadgroups of 256 threads (8 simdgroups, one output feature each).
//
// M4 `hc_act` epilogue (BF16 out, hc_fuse = 0): y = qw4_hc_act_bits(rA(dot)) == qw4_bf16_gemv + qw4_hc_lowrank_act.

#include "qw4_common.h"

kernel void qw4_bf16_gemv(
    device const ushort*        x      [[buffer(0)]],
    device const ushort*        w      [[buffer(1)]],
    device void*                y      [[buffer(2)]],
    device ushort*              hc_x   [[buffer(3)]],
    device const ushort*        hc_inj [[buffer(4)]],
    constant Qw4GemvParams&     p      [[buffer(5)]],
    uint                        tg     [[threadgroup_position_in_grid]],
    uint                        sg     [[simdgroup_index_in_threadgroup]],
    uint                        lane   [[thread_index_in_simdgroup]])
{
    const uint n = tg * 8u + sg;
    if (n >= p.n) {
        return; // uniform per simdgroup
    }
    const uint R  = min(p.rows, QW4_MAX_ROWS);
    const uint kv = p.k >> 3;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w) + ulong(n) * ulong(kv);

    float acc[QW4_MAX_ROWS];
    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        qw4_unpack8(w4[c], wf);
        for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
            if (r < R) {
                device const uint4* x4 =
                    reinterpret_cast<device const uint4*>(x + ulong(r) * ulong(p.x_stride));
                float xf[8];
                qw4_unpack8(x4[c], xf);
                float a = acc[r];
                for (uint j = 0u; j < 8u; ++j) {
                    a = fma(wf[j], xf[j], a);
                }
                acc[r] = a;
            }
        }
    }

    for (uint r = 0u; r < QW4_MAX_ROWS; ++r) {
        if (r < R) {
            const float s = qw4_simd_sum(acc[r]);
            if (lane == 0u) {
                if (p.out_f32 != 0u) {
                    reinterpret_cast<device float*>(y)[ulong(r) * p.y_stride + n] = s;
                } else {
                    ushort yb = qw4_f2bf(s);
                    if (p.hc_act != 0u) {
                        yb = qw4_hc_act_bits(yb, p.hc_act, p.hc_count); // M4 fused HC low-rank activation
                    }
                    reinterpret_cast<device ushort*>(y)[ulong(r) * p.y_stride + n] = yb;
                    if (p.hc_fuse != 0u) {
                        const float yv = qw4_bf2f(yb);
                        for (uint st = 0u; st < p.hc_count; ++st) {
                            const ulong xi = ulong(r) * p.hc_row_stride + ulong(st) * p.n + n;
                            const float inj = qw4_bf2f(hc_inj[ulong(r) * p.inj_stride + st]);
                            hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, inj);
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================================================
// M3 roofline BF16 GEMV (decode / verify R = 1..8, batched decode B = 1..16), IEEE-strict.
//
// Bit-identical to `qw4_bf16_gemv` by construction: lane l still owns the 8-element chunks c = l, l + 32, ...
// of every weight row, runs the SAME per-(row, output) `fma` chain (chunks ascending, elements ascending) and
// the SAME `qw4_simd_sum` xor tree. Only the memory schedule changes:
//   * NR output features per simdgroup: each row's activation chunk is loaded ONCE per lane and reused for NR
//     weight rows (M2 reloads it per output feature), and NR independent 16-byte weight loads are in flight
//     per lane per step;
//   * RMAX in {1, 2, 4, 8, 16} is a compile-time row bound (no dead row loop at R = 1) and up to 16 batched
//     slots share one weight pass. The per-row arithmetic never depends on RMAX or R, so row r of any call is
//     bit-identical to a 1-row call on that row (rows-exact and batch-exact);
//   * AL = false handles K % 8 != 0 / unaligned strides with scalar loads: the partial tail chunk extends its
//     lane's chain in order and elements >= K are skipped (never multiplied by 0).
// Epilogue (out_f32 / BF16 / fused HcWrite / M4 hc_act) is unchanged, spread over lanes.
// M4: SG simdgroups per threadgroup (8 for every M3 variant; 4 for the 40-core small-N R = 1 variant
// qw4_bf16_gemv_rf_r1_s4: N = 256 -> 64 threadgroups instead of 8). SG only changes which simdgroup owns which
// output feature, never the per-output lane chunking / fma chain / xor tree.
// Buffers: identical to qw4_bf16_gemv. Grid: ceil(N / (SG * NR)) threadgroups x (32 * SG) threads.
// M5: 2D grid (ceil(N / (SG * NR)), ceil(rows / RMAX)): threadgroup row tile tg.y owns rows
// [tg.y * RMAX, tg.y * RMAX + min(RMAX, rows - tg.y * RMAX)) of the WHOLE call (p.rows = total rows). The per-row
// lane chunking / fma chain / xor tree never depends on the tile, so any row tiling is 0-bit identical to the
// M4 host loop of <= 16-row dispatches (grid y = 1 reproduces the M3 / M4 dispatch exactly).
// =========================================================================================================

// Shared epilogue for output (row, n) with FP32 dot `s` (out_f32 / BF16 / M4 hc_act / fused HcWrite).
static inline void qw4_gemv_rf_store(device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                     constant Qw4GemvParams& p, uint row, uint n, float s) {
    if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y)[ulong(row) * p.y_stride + n] = s;
        return;
    }
    ushort yb = qw4_f2bf(s);
    if (p.hc_act != 0u) {
        yb = qw4_hc_act_bits(yb, p.hc_act, p.hc_count); // M4 fused HC low-rank activation
    }
    reinterpret_cast<device ushort*>(y)[ulong(row) * p.y_stride + n] = yb;
    if (p.hc_fuse != 0u) {
        const float yv = qw4_bf2f(yb);
        for (uint st = 0u; st < p.hc_count; ++st) {
            const ulong xi = ulong(row) * p.hc_row_stride + ulong(st) * p.n + n;
            const float inj = qw4_bf2f(hc_inj[ulong(row) * p.inj_stride + st]);
            hc_x[xi] = qw4_hc_write_elem(hc_x[xi], yv, inj);
        }
    }
}

template <uint RMAX, uint NR, bool AL, uint SG>
kernel void qw4_bf16_gemv_rf(
    device const ushort*        x      [[buffer(0)]],
    device const ushort*        w      [[buffer(1)]],
    device void*                y      [[buffer(2)]],
    device ushort*              hc_x   [[buffer(3)]],
    device const ushort*        hc_inj [[buffer(4)]],
    constant Qw4GemvParams&     p      [[buffer(5)]],
    uint2                       tg     [[threadgroup_position_in_grid]],
    uint                        sg     [[simdgroup_index_in_threadgroup]],
    uint                        lane   [[thread_index_in_simdgroup]])
{
    const uint n0   = (tg.x * SG + sg) * NR;
    const uint row0 = tg.y * RMAX; // M5: 2D grid, row tile tg.y (grid y = 1 for every M3 / M4 dispatch)
    if (n0 >= p.n || row0 >= p.rows) {
        return; // uniform per simdgroup
    }
    const uint R  = min(p.rows - row0, RMAX);
    const uint K  = p.k;
    const uint kv = (K + 7u) >> 3;
    ulong wbase[NR];
    for (uint j = 0u; j < NR; ++j) {
        wbase[j] = ulong(min(n0 + j, p.n - 1u)) * ulong(K); // clamped rows are computed, never stored
    }

    float acc[NR][RMAX];
    for (uint j = 0u; j < NR; ++j) {
        for (uint r = 0u; r < RMAX; ++r) {
            acc[j][r] = 0.0f;
        }
    }

    for (uint c = lane; c < kv; c += 32u) {
        float wf[NR][8];
        uint ne = 8u;
        if (AL) {
            for (uint j = 0u; j < NR; ++j) {
                qw4_unpack8(*reinterpret_cast<device const uint4*>(w + wbase[j] + ulong(c) * 8u), wf[j]);
            }
        } else {
            ne = min(8u, K - c * 8u);
            for (uint j = 0u; j < NR; ++j) {
                device const ushort* wr = w + wbase[j] + ulong(c) * 8u;
                for (uint e = 0u; e < 8u; ++e) {
                    wf[j][e] = (e < ne) ? qw4_bf2f(wr[e]) : 0.0f;
                }
            }
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R) {
                float xf[8];
                device const ushort* xr = x + ulong(row0 + r) * ulong(p.x_stride) + ulong(c) * 8u;
                if (AL) {
                    qw4_unpack8(*reinterpret_cast<device const uint4*>(xr), xf);
                } else {
                    for (uint e = 0u; e < 8u; ++e) {
                        xf[e] = (e < ne) ? qw4_bf2f(xr[e]) : 0.0f;
                    }
                }
                for (uint j = 0u; j < NR; ++j) {
                    float a = acc[j][r];
                    for (uint e = 0u; e < 8u; ++e) {
                        if (AL || e < ne) {
                            a = fma(wf[j][e], xf[e], a);
                        }
                    }
                    acc[j][r] = a;
                }
            }
        }
    }

    for (uint j = 0u; j < NR; ++j) {
        const uint n = n0 + j;
        if (n >= p.n) {
            break; // uniform
        }
        for (uint r = 0u; r < RMAX; ++r) {
            if (r < R) {
                const float s = qw4_simd_sum(acc[j][r]);
                if (lane == ((j * RMAX + r) & 31u)) {
                    qw4_gemv_rf_store(y, hc_x, hc_inj, p, row0 + r, n, s);
                }
            }
        }
    }
}

#define QW4_GEMV_RF_SIG                                                                                     \
    device const ushort*, device const ushort*, device void*, device ushort*, device const ushort*,       \
    constant Qw4GemvParams&, uint2, uint, uint
template [[host_name("qw4_bf16_gemv_rf_r1")]]  kernel void qw4_bf16_gemv_rf<1u, 4u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r2")]]  kernel void qw4_bf16_gemv_rf<2u, 4u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r4")]]  kernel void qw4_bf16_gemv_rf<4u, 2u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r8")]]  kernel void qw4_bf16_gemv_rf<8u, 2u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r16")]] kernel void qw4_bf16_gemv_rf<16u, 1u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_ua")]]  kernel void qw4_bf16_gemv_rf<16u, 1u, false, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r4n1")]] kernel void qw4_bf16_gemv_rf<4u, 1u, true, 8u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r8n1")]] kernel void qw4_bf16_gemv_rf<8u, 1u, true, 8u>(QW4_GEMV_RF_SIG);
// M4: 40-core small-N R = 1 (4 simdgroups x 1 output = 4 outputs / 128-thread threadgroup) and the wide-N
// R = 1 NR = 2 candidate (16 outputs / 256-thread threadgroup; ABBA vs NR = 4 rf_r1).
template [[host_name("qw4_bf16_gemv_rf_r1_s4")]] kernel void qw4_bf16_gemv_rf<1u, 1u, true, 4u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r1n2")]]  kernel void qw4_bf16_gemv_rf<1u, 2u, true, 8u>(QW4_GEMV_RF_SIG);
// M5: one-simdgroup threadgroups for tiny N (hc.inject N = 4, shared-expert scalar gate N = 1) at rows > 16:
// the 2D grid spreads the rows over (N x ceil(rows / RMAX)) threadgroups instead of one 8-simdgroup threadgroup
// per 16-row host dispatch.
template [[host_name("qw4_bf16_gemv_rf_r16_s1")]] kernel void qw4_bf16_gemv_rf<16u, 1u, true, 1u>(QW4_GEMV_RF_SIG);
template [[host_name("qw4_bf16_gemv_rf_r4_s1")]]  kernel void qw4_bf16_gemv_rf<4u, 1u, true, 1u>(QW4_GEMV_RF_SIG);
#undef QW4_GEMV_RF_SIG

// =========================================================================================================
// M5 candidate: threadgroup-staged activations (qw4_bf16_gemv_rf_r16_tgx, R = 8..16, aligned, 8 simdgroups x
// NR = 1). Every simdgroup of a threadgroup reads the SAME activation chunk c = lane + 32 b at step b, so the
// 256 threads stage the R x 32 chunks of K-block b ONCE into threadgroup memory (R x 512 B) instead of 8
// redundant device (L1) reads. Lane l still consumes chunks l, l + 32, ... in ascending order with the same fma
// chain and xor tree => 0-bit identical to qw4_bf16_gemv_rf. Simdgroups past N compute a clamped row and skip
// the store (no early return across the barriers).
// Buffers / grid: as qw4_bf16_gemv_rf (SG = 8, NR = 1), 2D row tiles of RMAX.
// =========================================================================================================
template <uint RMAX>
kernel void qw4_bf16_gemv_rf_tgx(
    device const ushort*        x      [[buffer(0)]],
    device const ushort*        w      [[buffer(1)]],
    device void*                y      [[buffer(2)]],
    device ushort*              hc_x   [[buffer(3)]],
    device const ushort*        hc_inj [[buffer(4)]],
    constant Qw4GemvParams&     p      [[buffer(5)]],
    uint2                       tg     [[threadgroup_position_in_grid]],
    uint                        tid    [[thread_index_in_threadgroup]],
    uint                        sg     [[simdgroup_index_in_threadgroup]],
    uint                        lane   [[thread_index_in_simdgroup]])
{
    threadgroup uint4 xs[RMAX][32];
    const uint n    = tg.x * 8u + sg;
    const uint row0 = tg.y * RMAX;
    if (row0 >= p.rows) {
        return; // uniform per threadgroup
    }
    const uint  R     = min(p.rows - row0, RMAX);
    const uint  kv    = p.k >> 3;
    const ulong wbase = ulong(min(n, p.n - 1u)) * ulong(p.k); // clamped rows are computed, never stored

    float acc[RMAX];
    for (uint r = 0u; r < RMAX; ++r) {
        acc[r] = 0.0f;
    }
    const uint nblk = (kv + 31u) >> 5;
    for (uint b = 0u; b < nblk; ++b) {
        for (uint i = tid; i < RMAX * 32u; i += 256u) {
            const uint r  = i >> 5;
            const uint cc = i & 31u;
            const uint c  = b * 32u + cc;
            if (r < R && c < kv) {
                xs[r][cc] = *reinterpret_cast<device const uint4*>(x + ulong(row0 + r) * ulong(p.x_stride) +
                                                                   ulong(c) * 8u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = b * 32u + lane;
        if (c < kv) {
            float wf[8];
            qw4_unpack8(*reinterpret_cast<device const uint4*>(w + wbase + ulong(c) * 8u), wf);
            for (uint r = 0u; r < RMAX; ++r) {
                if (r < R) {
                    float xf[8];
                    qw4_unpack8(xs[r][lane], xf);
                    float a = acc[r];
                    for (uint e = 0u; e < 8u; ++e) {
                        a = fma(wf[e], xf[e], a);
                    }
                    acc[r] = a;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n >= p.n) {
        return; // uniform per simdgroup (after the last barrier)
    }
    for (uint r = 0u; r < RMAX; ++r) {
        if (r < R) {
            const float s = qw4_simd_sum(acc[r]);
            if (lane == (r & 31u)) {
                qw4_gemv_rf_store(y, hc_x, hc_inj, p, row0 + r, n, s);
            }
        }
    }
}

template [[host_name("qw4_bf16_gemv_rf_r16_tgx")]] kernel void qw4_bf16_gemv_rf_tgx<16u>(
    device const ushort*, device const ushort*, device void*, device ushort*, device const ushort*,
    constant Qw4GemvParams&, uint2, uint, uint, uint);

// =========================================================================================================
// FP8 HeadScreen stage 3 (IEEE-strict): exact BF16 re-evaluation of the screened rows + greedy pick.
// `qw4_head_gather` computes z[i] = sum_k W[row_i, k] * x[k] with EXACTLY the qw4_bf16_gemv (out_f32) lane
// chunking, fma chain and xor tree, so each re-evaluated logit is bit-identical to the full-vocabulary
// logits[row_i]. row_i = list[i] (screened candidates, ascending ids) or i (fallback: hdr.count = V).
// Buffers: 0 x BF16 [K] | 1 W BF16 [V, K] | 2 list U32 [cap] | 3 hdr U32 {count, fallback, ..} | 4 z F32
//          5 params. Dispatched indirectly with ceil(count / 8) threadgroups x 256 threads.
// =========================================================================================================
kernel void qw4_head_gather(
    device const ushort*          x    [[buffer(0)]],
    device const ushort*          w    [[buffer(1)]],
    device const uint*            list [[buffer(2)]],
    device const uint*            hdr  [[buffer(3)]],
    device float*                 z    [[buffer(4)]],
    constant Qw4HeadScreenParams& p    [[buffer(5)]],
    uint                          tg   [[threadgroup_position_in_grid]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    const uint i = tg * 8u + sg;
    if (i >= hdr[0]) {
        return;
    }
    const uint row = (hdr[1] != 0u) ? i : list[i];
    const uint kv = p.d >> 3;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w) + ulong(row) * ulong(kv);
    device const uint4* x4 = reinterpret_cast<device const uint4*>(x);
    float a = 0.0f;
    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        float xf[8];
        qw4_unpack8(w4[c], wf);
        qw4_unpack8(x4[c], xf);
        for (uint j = 0u; j < 8u; ++j) {
            a = fma(wf[j], xf[j], a);
        }
    }
    const float s = qw4_simd_sum(a);
    if (lane == 0u) {
        z[i] = s;
    }
}

// qw4_argmax semantics: NaN loses to every number, equal values -> lowest token id.
static inline bool qw4_head_better(float va, uint ia, float vb, uint ib) {
    const bool na = qw4_bits_isnan(va);
    const bool nb = qw4_bits_isnan(vb);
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

// Greedy pick over the gathered logits. Buffers: 0 z F32 | 1 list U32 | 2 hdr U32 | 3 out_id I32 [1]
// 4 out_val F32 [1] | 5 out_info U32 [2] {path (0 screened / 1 fallback), candidate count} | 6 params.
// Grid 1 x 1024.
kernel void qw4_head_argmax(
    device const float*           z        [[buffer(0)]],
    device const uint*            list     [[buffer(1)]],
    device const uint*            hdr      [[buffer(2)]],
    device int*                   out_id   [[buffer(3)]],
    device float*                 out_val  [[buffer(4)]],
    device uint*                  out_info [[buffer(5)]],
    constant Qw4HeadScreenParams& p        [[buffer(6)]],
    uint                          tid      [[thread_index_in_threadgroup]],
    uint                          sg       [[simdgroup_index_in_threadgroup]],
    uint                          lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tv[32];
    threadgroup uint  ti[32];
    const uint count = min(hdr[0], p.vocab);
    const bool full = hdr[1] != 0u;
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 1024u) {
        const uint id = full ? i : list[i];
        const float v = z[i];
        if (qw4_head_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (qw4_head_better(ov, oi, bv, bi)) {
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
        for (uint i = 1u; i < 32u; ++i) {
            if (qw4_head_better(tv[i], ti[i], wv, wi)) {
                wv = tv[i];
                wi = ti[i];
            }
        }
        out_id[0] = int(wi);
        out_val[0] = wv;
        out_info[0] = full ? 1u : 0u;
        out_info[1] = hdr[2];
    }
}

// =========================================================================================================
// M5 batched exact HeadScreen tail (IEEE-strict): R <= 16 rows, each row exactly the 1-row qw4_head_gather /
// qw4_head_argmax on its own slice (x row r, list [r, cap], hdr [r, 4], z [r, vocab], outputs [r]).
// qw4_head_gather_batch: dispatched indirectly with (max_r ceil(count_r / 8), R, 1) threadgroups x 256 (the
// x count is the device atomic max written by qw4_head_screen_compact_batch); tiles past a row's count exit.
// Buffers: 0 x BF16 [R, x_stride] | 1 W BF16 [V, K] | 2 list U32 [R, cap] | 3 hdr U32 [R, 4] | 4 z F32 [R, V]
//          5 params (Qw4HeadScreenBatchParams).
// =========================================================================================================
kernel void qw4_head_gather_batch(
    device const ushort*               x    [[buffer(0)]],
    device const ushort*               w    [[buffer(1)]],
    device const uint*                 list [[buffer(2)]],
    device const uint*                 hdr  [[buffer(3)]],
    device float*                      z    [[buffer(4)]],
    constant Qw4HeadScreenBatchParams& p    [[buffer(5)]],
    uint2                              tg   [[threadgroup_position_in_grid]],
    uint                               sg   [[simdgroup_index_in_threadgroup]],
    uint                               lane [[thread_index_in_simdgroup]])
{
    const uint r = tg.y;
    if (r >= p.rows) {
        return;
    }
    device const uint* h = hdr + r * 4u;
    const uint i = tg.x * 8u + sg;
    if (i >= h[0]) {
        return;
    }
    const uint row = (h[1] != 0u) ? i : list[r * p.cand_cap + i];
    const uint kv = p.d >> 3;
    device const uint4* w4 = reinterpret_cast<device const uint4*>(w) + ulong(row) * ulong(kv);
    device const uint4* x4 = reinterpret_cast<device const uint4*>(x + ulong(r) * p.x_stride);
    float a = 0.0f;
    for (uint c = lane; c < kv; c += 32u) {
        float wf[8];
        float xf[8];
        qw4_unpack8(w4[c], wf);
        qw4_unpack8(x4[c], xf);
        for (uint j = 0u; j < 8u; ++j) {
            a = fma(wf[j], xf[j], a);
        }
    }
    const float s = qw4_simd_sum(a);
    if (lane == 0u) {
        z[ulong(r) * p.vocab + i] = s;
    }
}

// qw4_head_argmax_batch: row tg.y == qw4_head_argmax on its slices. Buffers: 0 z F32 [R, V] | 1 list [R, cap]
// 2 hdr [R, 4] | 3 out_id I32 [R] | 4 out_val F32 [R] | 5 out_info U32 [R, 2] | 6 params. Grid (1, R) x 1024.
kernel void qw4_head_argmax_batch(
    device const float*                z        [[buffer(0)]],
    device const uint*                 list     [[buffer(1)]],
    device const uint*                 hdr      [[buffer(2)]],
    device int*                        out_id   [[buffer(3)]],
    device float*                      out_val  [[buffer(4)]],
    device uint*                       out_info [[buffer(5)]],
    constant Qw4HeadScreenBatchParams& p        [[buffer(6)]],
    uint2                              tg       [[threadgroup_position_in_grid]],
    uint                               tid      [[thread_index_in_threadgroup]],
    uint                               sg       [[simdgroup_index_in_threadgroup]],
    uint                               lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tv[32];
    threadgroup uint  ti[32];
    const uint r = tg.y;
    if (r >= p.rows) {
        return; // uniform per threadgroup
    }
    device const uint*  h  = hdr + r * 4u;
    device const uint*  lr = list + r * p.cand_cap;
    device const float* zr = z + ulong(r) * p.vocab;
    const uint count = min(h[0], p.vocab);
    const bool full = h[1] != 0u;
    float bv = as_type<float>(0x7FC00000u);
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < count; i += 1024u) {
        const uint id = full ? i : lr[i];
        const float v = zr[i];
        if (qw4_head_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (qw4_head_better(ov, oi, bv, bi)) {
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
        for (uint i = 1u; i < 32u; ++i) {
            if (qw4_head_better(tv[i], ti[i], wv, wi)) {
                wv = tv[i];
                wi = ti[i];
            }
        }
        out_id[r] = int(wi);
        out_val[r] = wv;
        out_info[2u * r] = full ? 1u : 0u;
        out_info[2u * r + 1u] = h[2];
    }
}

// =========================================================================================================
// P6N IEEE-strict tiled BF16 router GEMM (prefill M = 16..4096, small N <= 512, K % 8 == 0), 0-bit identical
// to qw4_bf16_gemv / qw4_bf16_gemv_rf* for every (row, output).
//
// The qw4_bf16_gemv result for output (m, n) is fixed by two things only:
//   (1) partial p_l = the fma chain over the 8-element chunks c = l, l + 32, l + 64, ... (chunks ascending,
//       elements ascending, `a = fma(w, x, a)` from a = +0), l = 0..31;
//   (2) the qw4_simd_sum xor tree over the 32 partials (offsets 16, 8, 4, 2, 1).
// It does NOT fix which thread computes which partial. Here one simdgroup owns a TM x TN (= 32) output tile and
// lane l computes partial p_l of ALL 32 outputs (register blocking: per chunk TM activation + TN weight 16-byte
// loads feed TM * TN * 8 fma, instead of 1 + R loads per 8 * R fma in the GEMV). The 32 partial vectors are then
// reduced by a TRANSPOSING butterfly: at offset o (16, 8, 4, 2, 1) lane l keeps the half of its outputs selected by
// bit o of l and adds the partner's (lane l ^ o) partial of the same outputs. Every add is exactly the xor-tree add
// s_l + s_{l ^ o} of qw4_simd_sum (float + is commutative), so after 5 steps lane l holds output l = m * TN + n,
// bit-identical to the GEMV, with 31 shuffles instead of 32 x 5.
// Tail chunks (c >= kv) are skipped, never multiplied by 0 (keeps the -0 / +0 sign of an all-zero chain).
//
// STAGE = true stages each 32-chunk K-block of the BM x 256 activation and BN x 256 weight tile in threadgroup
// memory ((BM + BN) x 512 B); lane l reads chunk l of every staged row (the same chunk it would load from device).
// Ragged M / N: rows / outputs are clamped for the loads and skipped at the store (no early return before barriers).
// Buffers: identical to qw4_bf16_gemv (0 x | 1 W | 2 y | 3 hc_x | 4 hc_inj | 5 Qw4GemvParams; p.rows = M). The
// epilogue is qw4_gemv_rf_store (out_f32 / BF16 / M4 hc_act / fused HcWrite), each G0-tested 0-bit vs bf16_gemv.
// Grid: (ceil(N / (TN * SGN)), ceil(M / (TM * SGM))) threadgroups x (32 * SGM * SGN) threads.
// =========================================================================================================
template <uint E>
static inline float qw4_rg_elem(uint4 q) {
    const uint w = (E < 2u) ? q.x : ((E < 4u) ? q.y : ((E < 6u) ? q.z : q.w));
    return as_type<float>((E & 1u) ? (w & 0xFFFF0000u) : (w << 16));
}

template <uint TM, uint TN, uint E>
static inline void qw4_rg_fma8(thread float (&acc)[TM * TN], thread const uint4 (&xq)[TM], thread const uint4 (&wq)[TN]) {
    float wf[TN];
    for (uint j = 0u; j < TN; ++j) {
        wf[j] = qw4_rg_elem<E>(wq[j]);
    }
    for (uint m = 0u; m < TM; ++m) {
        const float xf = qw4_rg_elem<E>(xq[m]);
        for (uint j = 0u; j < TN; ++j) {
            acc[m * TN + j] = fma(wf[j], xf, acc[m * TN + j]);
        }
    }
}

template <uint TM, uint TN>
static inline void qw4_rg_chunk(thread float (&acc)[TM * TN], thread const uint4 (&xq)[TM], thread const uint4 (&wq)[TN]) {
    qw4_rg_fma8<TM, TN, 0u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 1u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 2u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 3u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 4u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 5u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 6u>(acc, xq, wq);
    qw4_rg_fma8<TM, TN, 7u>(acc, xq, wq);
}

// One transposing butterfly step: 2H values -> H values (keep half by lane bit `O`).
template <uint H, uint O>
static inline void qw4_rg_bfly(thread float* v, uint lane) {
    const bool up = (lane & O) != 0u;
    for (uint k = 0u; k < H; ++k) {
        const float keep = up ? v[k + H] : v[k];
        const float send = up ? v[k] : v[k + H];
        v[k] = keep + simd_shuffle_xor(send, ushort(O));
    }
}

// ID only distinguishes the production instantiation from the identical measured candidate.
template <uint TM, uint TN, uint SGM, uint SGN, bool STAGE, uint ID>
kernel void qw4_router_gemm_bf16_p6n_t(
    device const ushort*        x      [[buffer(0)]],
    device const ushort*        w      [[buffer(1)]],
    device void*                y      [[buffer(2)]],
    device ushort*              hc_x   [[buffer(3)]],
    device const ushort*        hc_inj [[buffer(4)]],
    constant Qw4GemvParams&     p      [[buffer(5)]],
    uint2                       tg     [[threadgroup_position_in_grid]],
    uint                        tid    [[thread_index_in_threadgroup]],
    uint                        sg     [[simdgroup_index_in_threadgroup]],
    uint                        lane   [[thread_index_in_simdgroup]])
{
    static_assert(TM * TN == 32u, "one output per lane after the transposing butterfly");
    constexpr uint BM = TM * SGM;
    constexpr uint BN = TN * SGN;
    constexpr uint NT = 32u * SGM * SGN;
    threadgroup uint4 xs[STAGE ? BM : 1u][32];
    threadgroup uint4 ws[STAGE ? BN : 1u][32];

    const uint sgm = sg / SGN;
    const uint sgn = sg % SGN;
    const uint m0  = tg.y * BM + sgm * TM;
    const uint n0  = tg.x * BN + sgn * TN;
    const uint kv  = p.k >> 3;

    float acc[TM * TN];
    for (uint i = 0u; i < TM * TN; ++i) {
        acc[i] = 0.0f;
    }

    if (STAGE) {
        const uint tm0 = tg.y * BM;
        const uint tn0 = tg.x * BN;
        const uint nblk = (kv + 31u) >> 5;
        for (uint b = 0u; b < nblk; ++b) {
            for (uint i = tid; i < (BM + BN) * 32u; i += NT) {
                const uint r  = i >> 5;
                const uint cc = i & 31u;
                const uint c  = min(b * 32u + cc, kv - 1u); // clamped chunks are staged, never consumed
                if (r < BM) {
                    const uint row = min(tm0 + r, p.rows - 1u);
                    xs[r][cc] = *reinterpret_cast<device const uint4*>(x + ulong(row) * ulong(p.x_stride) + ulong(c) * 8u);
                } else {
                    const uint n = min(tn0 + (r - BM), p.n - 1u);
                    ws[r - BM][cc] = *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(p.k) + ulong(c) * 8u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b * 32u + lane < kv) {
                uint4 xq[TM];
                uint4 wq[TN];
                for (uint m = 0u; m < TM; ++m) {
                    xq[m] = xs[sgm * TM + m][lane];
                }
                for (uint j = 0u; j < TN; ++j) {
                    wq[j] = ws[sgn * TN + j][lane];
                }
                qw4_rg_chunk<TM, TN>(acc, xq, wq);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (m0 >= p.rows || n0 >= p.n) {
            return; // uniform per simdgroup; no barriers on this path
        }
        device const ushort* xr[TM];
        device const ushort* wr[TN];
        for (uint m = 0u; m < TM; ++m) {
            xr[m] = x + ulong(min(m0 + m, p.rows - 1u)) * ulong(p.x_stride);
        }
        for (uint j = 0u; j < TN; ++j) {
            wr[j] = w + ulong(min(n0 + j, p.n - 1u)) * ulong(p.k);
        }
        for (uint c = lane; c < kv; c += 32u) {
            uint4 xq[TM];
            uint4 wq[TN];
            for (uint m = 0u; m < TM; ++m) {
                xq[m] = *reinterpret_cast<device const uint4*>(xr[m] + ulong(c) * 8u);
            }
            for (uint j = 0u; j < TN; ++j) {
                wq[j] = *reinterpret_cast<device const uint4*>(wr[j] + ulong(c) * 8u);
            }
            qw4_rg_chunk<TM, TN>(acc, xq, wq);
        }
    }

    // Transposing butterfly == qw4_simd_sum per output; lane l ends with output l = m * TN + n.
    qw4_rg_bfly<16u, 16u>(acc, lane);
    qw4_rg_bfly<8u, 8u>(acc, lane);
    qw4_rg_bfly<4u, 4u>(acc, lane);
    qw4_rg_bfly<2u, 2u>(acc, lane);
    qw4_rg_bfly<1u, 1u>(acc, lane);
    const uint row = m0 + lane / TN;
    const uint n   = n0 + lane % TN;
    if (row < p.rows && n < p.n) {
        qw4_gemv_rf_store(y, hc_x, hc_inj, p, row, n, acc[0]);
    }
}

#define QW4_ROUTER_GEMM_SIG                                                                                 \
    device const ushort*, device const ushort*, device void*, device ushort*, device const ushort*,       \
    constant Qw4GemvParams&, uint2, uint, uint, uint
// Production name == t8x4_s1x4 (8 rows x 4 outputs per simdgroup, 4 simdgroups along N: 8 x 16 tile, 128 threads).
// P6N paired ABBA vs the production rows > 16 GEMV (qw4_bf16_gemv_rf_r16_tgx 2D grid), [M, 2048] x [256, 2048]^T BF16
// (test_qwen4_nax `p6n_router`, fleetq #17955): t8x4_s1x4 2.96x (M = 64), 3.11x (512), 3.15x (2048: 233.6 vs 736.1 us),
// 3.27x (4096), every paired range > 1. The other non-staged tiles are within noise of it (2.80x..3.31x).
// LOSERS (kept only as measured comparators): threadgroup-staged _tg variants 1.84x..2.23x vs rf, i.e. ~0.65x of the
// non-staged tile (2 barriers per 32-chunk K-block for 256 fma per lane; L1 already serves the shared rows).
template [[host_name("qw4_router_gemm_bf16_p6n")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 1u, 4u, false, 1u>(QW4_ROUTER_GEMM_SIG);
// Measured candidates (tile TM x TN, SGM x SGN simdgroups, s = threadgroup staged).
template [[host_name("qw4_router_gemm_bf16_p6n_t8x4_s1x4")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 1u, 4u, false, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t8x4_s2x4")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 2u, 4u, false, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t8x4_s4x2")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 4u, 2u, false, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t4x8_s1x4")]]
kernel void qw4_router_gemm_bf16_p6n_t<4u, 8u, 1u, 4u, false, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t4x8_s4x1")]]
kernel void qw4_router_gemm_bf16_p6n_t<4u, 8u, 4u, 1u, false, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t8x4_s2x4_tg")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 2u, 4u, true, 0u>(QW4_ROUTER_GEMM_SIG);
template [[host_name("qw4_router_gemm_bf16_p6n_t8x4_s1x2_tg")]]
kernel void qw4_router_gemm_bf16_p6n_t<8u, 4u, 1u, 2u, true, 0u>(QW4_ROUTER_GEMM_SIG);
#undef QW4_ROUTER_GEMM_SIG

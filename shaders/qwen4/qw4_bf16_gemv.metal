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
// =========================================================================================================
template <uint RMAX, uint NR, bool AL, uint SG>
kernel void qw4_bf16_gemv_rf(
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
    const uint n0 = (tg * SG + sg) * NR;
    if (n0 >= p.n) {
        return; // uniform per simdgroup
    }
    const uint R  = min(p.rows, RMAX);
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
                device const ushort* xr = x + ulong(r) * ulong(p.x_stride) + ulong(c) * 8u;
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
}

#define QW4_GEMV_RF_SIG                                                                                     \
    device const ushort*, device const ushort*, device void*, device ushort*, device const ushort*,       \
    constant Qw4GemvParams&, uint, uint, uint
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
#undef QW4_GEMV_RF_SIG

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

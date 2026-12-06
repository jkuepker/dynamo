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
                    const ushort yb = qw4_f2bf(s);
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

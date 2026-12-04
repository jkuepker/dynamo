// shaders/short_conv.metal — Inkling-2-Mini Causal Short Convolutions (K=4, Lag-Major [4, C])
//
// IEEE-strict (-fno-fast-math). Self-contained namespace `sc_util` for zero symbol collisions.
// Supports:
//   - Static K=4 conv (5^-0.5): attn_sconv, mlp_sconv, SWA k_sconv/v_sconv
//   - Dynamic K=4 conv (9^-0.5): Full-layer k_sconv/v_sconv with taps from normed x_k/x_v
//   - Rr=19 ring hazard safety: T <= 16 writes ring in-kernel; T > 16 uses deferred `ink_sconv_ring_write`
//   - Optional exact block-residual update:
//       is_block_first:     blocks.push(partial); partial = rA(float(attn_out) + float(mc))
//       non-block-first:    partial = rA((float(partial) + float(attn_out)) + float(mc))

#include <metal_stdlib>
using namespace metal;

namespace sc_util {

struct ShortConvParams {
    uint  T;
    uint  C;
    uint  Hk;
    uint  K;
    uint  Rr;
    uint  pos0;
    uint  flags;      // bit0: write ring in-kernel, bit1: dyn conv, bit2: res first, bit3: res non-first, bit4: has_tree_conv
    float cscale;
    uint  num_blocks;
    uint  row_offset;
    uint  pad[2];
    uint  tree_parent[4];
};

inline float bf2f(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline ushort f2bf(float v) {
    return as_type<ushort>(bfloat(v));
}

inline float rA(float v) {
    return bf2f(f2bf(v));
}

inline int tree_step_prev(constant const uint* tp, int cur) {
    if (cur < 0) return cur - 1;
    const int p = int(char((tp[uint(cur) >> 2u] >> ((uint(cur) & 3u) * 8u)) & 0xFFu));
    return (p < 0) ? -1 : p;
}

inline float read_tree_x(device const ushort* x,
                         device const ushort* ring,
                         int tcur,
                         uint pos0,
                         uint Rr,
                         uint C,
                         uint ch) {
    if (tcur >= 0) {
        return bf2f(x[ulong(uint(tcur)) * C + ch]);
    }
    const int q = int(pos0) + tcur;
    if (q < 0) return 0.0f;
    return bf2f(ring[ulong(uint(q) % Rr) * C + ch]);
}

inline float read_causal_x(device const ushort* x,
                           device const ushort* ring,
                           long q,
                           uint pos0,
                           uint Rr,
                           uint C,
                           uint ch) {
    if (q < 0) return 0.0f;
    if (uint(q) >= pos0) {
        return bf2f(x[ulong(uint(q) - pos0) * C + ch]);
    }
    return bf2f(ring[ulong(uint(q) % Rr) * C + ch]);
}

} // namespace sc_util

// Static K=4 causal short convolution (+ optional in-kernel ring write for T <= Rr - K + 1,
// plus optional exact block-residual update when flags bits 2 or 3 are set).
// Buffer bindings:
//   0: x [T, C] BF16
//   1: w [4, C] BF16 lag-major (lag 0 = current)
//   2: ring [Rr, C] BF16 (read/write)
//   3: out [T, C] BF16
//   4: attn_out [T, C] BF16 (optional, for residual update)
//   5: blocks [max_blocks, T, C] BF16 (optional, updated at num_blocks when res_first)
//   6: partial [T, C] BF16 (optional, updated in-place when res_first or res_non_first)
//   7: ShortConvParams
kernel void ink_sconv_static_bf16(device const ushort* x        [[buffer(0)]],
                                  device const ushort* w        [[buffer(1)]],
                                  device ushort*       ring     [[buffer(2)]],
                                  device ushort*       out      [[buffer(3)]],
                                  device const ushort* attn_out [[buffer(4)]],
                                  device ushort*       blocks   [[buffer(5)]],
                                  device ushort*       partial  [[buffer(6)]],
                                  constant sc_util::ShortConvParams& p [[buffer(7)]],
                                  uint gid [[thread_position_in_grid]]) {
    const uint total = p.T * p.C;
    if (gid >= total) return;
    const uint t = gid / p.C;
    const uint c = gid % p.C;
    const long pp = long(p.pos0 + t);

    const bool has_tree = (p.flags & 16u) != 0u;
    int tcur = int(t);
    float acc = 0.0f;
    for (uint l = 0; l < p.K; ++l) {
        const float wt = sc_util::bf2f(w[ulong(l) * p.C + c]);
        float xv;
        if (has_tree) {
            xv = sc_util::read_tree_x(x, ring, tcur, p.pos0, p.Rr, p.C, c);
            tcur = sc_util::tree_step_prev(p.tree_parent, tcur);
        } else {
            xv = sc_util::read_causal_x(x, ring, pp - long(l), p.pos0, p.Rr, p.C, c);
        }
        acc = fma(wt, xv, acc);
    }
    const float x_cur = sc_util::bf2f(x[ulong(t) * p.C + c]);
    const float yv = sc_util::rA((acc + x_cur) * p.cscale);
    const ushort y_bf = sc_util::f2bf(yv);
    out[ulong(t) * p.C + c] = y_bf;

    // Optional residual update (strict parenthesization per kernel-math-contracts.md §3.3).
    const bool res_first = (p.flags & 4u) != 0u;
    const bool res_cont  = (p.flags & 8u) != 0u;
    if (res_first || res_cont) {
        const ulong idx = ulong(t) * p.C + c;
        const float a_val = sc_util::bf2f(attn_out[idx]);
        if (res_first) {
            blocks[(ulong(p.num_blocks) * p.T + t) * p.C + c] = partial[idx];
            partial[idx] = sc_util::f2bf(a_val + yv);
        } else {
            const float p_val = sc_util::bf2f(partial[idx]);
            partial[idx] = sc_util::f2bf((p_val + a_val) + yv);
        }
    }

    // Ring write hazard guard: safe in-kernel ONLY when T <= Rr - (K - 1) (e.g. T <= 16 for Rr=19).
    if ((p.flags & 1u) != 0u && (t + p.Rr >= p.T)) {
        const uint row = uint(pp) % p.Rr;
        ring[ulong(row) * p.C + c] = x[ulong(t) * p.C + c];
    }
}

// Dynamic K=4 causal short convolution (full layers {5, 11, 17, 23}, scale = 9^-0.5).
// Buffer bindings:
//   0: x [T, C] BF16 (C = Hk * 128 = 1024)
//   1: static_w [4, C] BF16 lag-major
//   2: dyn_taps [T, Hk, 4] BF16 (lag 0 = current)
//   3: ring [Rr, C] BF16
//   4: out [T, C] BF16
//   5: ShortConvParams
kernel void ink_sconv_dyn_bf16(device const ushort* x        [[buffer(0)]],
                               device const ushort* static_w [[buffer(1)]],
                               device const ushort* dyn_taps [[buffer(2)]],
                               device ushort*       ring     [[buffer(3)]],
                               device ushort*       out      [[buffer(4)]],
                               constant sc_util::ShortConvParams& p [[buffer(5)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint total = p.T * p.C;
    if (gid >= total) return;
    const uint t = gid / p.C;
    const uint c = gid % p.C;
    const uint dh = p.C / p.Hk;
    const uint h = c / dh;
    const long pp = long(p.pos0 + t);

    const bool has_tree = (p.flags & 16u) != 0u;
    int tcur = int(t);
    float acc = 0.0f;
    for (uint l = 0; l < p.K; ++l) {
        const float sw = sc_util::bf2f(static_w[ulong(l) * p.C + c]);
        const float dw = sc_util::bf2f(dyn_taps[(ulong(t) * p.Hk + h) * p.K + l]);
        float xv;
        if (has_tree) {
            xv = sc_util::read_tree_x(x, ring, tcur, p.pos0, p.Rr, p.C, c);
            tcur = sc_util::tree_step_prev(p.tree_parent, tcur);
        } else {
            xv = sc_util::read_causal_x(x, ring, pp - long(l), p.pos0, p.Rr, p.C, c);
        }
        acc = fma(sw + dw, xv, acc);
    }
    const float x_cur = sc_util::bf2f(x[ulong(t) * p.C + c]);
    out[ulong(t) * p.C + c] = sc_util::f2bf((acc + x_cur) * p.cscale);

    if ((p.flags & 1u) != 0u && (t + p.Rr >= p.T)) {
        const uint row = uint(pp) % p.Rr;
        ring[ulong(row) * p.C + c] = x[ulong(t) * p.C + c];
    }
}

// Deferred ring write for T > Rr - (K - 1) (prefill chunks).
// Writes only trailing rows t >= max(0, T - Rr) AFTER conv reads have completed.
// Buffer bindings:
//   0: x [T, C] BF16
//   1: ring [Rr, C] BF16
//   2: ShortConvParams
kernel void ink_sconv_ring_write(device const ushort* x    [[buffer(0)]],
                                 device ushort*       ring [[buffer(1)]],
                                 constant sc_util::ShortConvParams& p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    const uint t_start = (p.T > p.Rr) ? (p.T - p.Rr) : 0u;
    const uint nrows = p.T - t_start;
    if (gid >= nrows * p.C) return;
    const uint t = t_start + gid / p.C;
    const uint c = gid % p.C;
    const uint row = (p.pos0 + t) % p.Rr;
    ring[ulong(row) * p.C + c] = x[ulong(t) * p.C + c];
}

// Vectorized 64-bit (`uint2` = 4 BF16) deferred ring write for prefill (`C % 4 == 0`).
kernel void ink_sconv_ring_write_vec(device const ushort* x    [[buffer(0)]],
                                     device ushort*       ring [[buffer(1)]],
                                     constant sc_util::ShortConvParams& p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
    const uint t_start = (p.T > p.Rr) ? (p.T - p.Rr) : 0u;
    const uint nrows = p.T - t_start;
    const uint c4_tot = p.C >> 2u;
    if (gid >= nrows * c4_tot) return;
    const uint t = t_start + gid / c4_tot;
    const uint c4 = gid % c4_tot;
    const uint row = (p.pos0 + t) % p.Rr;
    ((device uint2*)(ring + ulong(row) * p.C))[c4] = ((device const uint2*)(x + ulong(t) * p.C))[c4];
}

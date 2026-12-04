// shaders/dense_proj.metal — Rows-Exact IEEE-Strict Dense GEMVs (BF16, P12, FP8_PerRow, NVFP4)
//
// Compiled with `-std=metal4.0 -O3 -fno-fast-math` for 100% G0 bitwise rows-exact fidelity:
//   1. `in_proj` (unified [8600|8664, 2304] & Tier 2a/2b split_sensitive [8192] + wr + sink + kv_taps)
//   2. `wo_ud` ([2304, 3072], with optional fused sigmoid(gate) pre-mul)
//   3. `controllers.{down, gain, forget}` (BF16 / P12 / FP8_PerRow, BF16-out & F32-out)
//   4. `lm_head` & `HeadScreen` Stage-3a `LogitsGather` (BF16 / P12 / FP8_PerRow / NVFP4 -> F32 logits)
//
// P12 Twin Guarantee: Every P12 kernel uses the EXACT 256-lane (or 32-lane for lm_head) chunk mapping,
// `bf_dot8` FMA chain, and reduction tree of its BF16 twin -> 0 differing bits across R=1..16!

#include "ink_common.h"

// ============================================================================
// Parameter Structs
// ============================================================================
struct DenseGemvParams {
    uint  num_rows;     // M (1..16+)
    uint  out_rows;     // N
    uint  in_cols;      // K (multiple of 8 for BF16/P12/FP8, multiple of 16 for NVFP4)
    uint  flags;        // bit0: fuse_gate, bit1: x_aligned16, bit2: w_aligned16,
                        // bit3: g_aligned16, bit4: amax_per_row, bit5: scale_per_row
    uint  cand_cap;     // >0 enables HeadScreen LogitsGather row indirection on R==1
    float outer_denom;  // 2688.0f for NVFP4
    uint  pad[2];
};

struct InProjParams {
    uint  num_rows;       // R
    uint  in_cols;        // 2304
    uint  total_out_rows; // 8600 (local) or 8664 (full), or 8192 (split main)
    uint  flags;          // bit0: is_full_layer, bit1: xq_a16, bit2: xk_a16, bit3: xv_a16,
                          // bit4: w_a16, bit5..6: amax_mode (0=scalar, 1=subtensor4, 2=per_row)
    float outer_denom;    // 2688.0f
    uint  pad[3];
};

// ============================================================================
// Shared Row Load Helpers (Optional Sigmoid Gate Fusion for `wo_ud`)
// ============================================================================
inline uint4 load_x_gated8_a16(device const uint4* x4, device const uint4* g4, uint idx) {
    const uint4 xv = x4[idx];
    const uint4 gv = g4[idx];
    uint4 out;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float a0 = bf_lo(xv[i]), a1 = bf_hi(xv[i]);
        const float g0 = bf_lo(gv[i]), g1 = bf_hi(gv[i]);
        const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-g0));
        const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-g1));
        out[i] = bf_pack2(a0 * s0, a1 * s1);
    }
    return out;
}

inline uint4 load_x_gated8(device const ushort* xr, device const ushort* gr, uint c,
                           bool x_a16, bool g_a16, bool fuse_gate) {
    const uint4 xv = bf_load8(xr + c * 8u, x_a16);
    if (!fuse_gate) return xv;
    const uint4 gv = bf_load8(gr + c * 8u, g_a16);
    uint4 out;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < 4; ++i) {
        const float a0 = bf_lo(xv[i]), a1 = bf_hi(xv[i]);
        const float g0 = bf_lo(gv[i]), g1 = bf_hi(gv[i]);
        const float s0 = precise::divide(1.0f, 1.0f + precise::exp(-g0));
        const float s1 = precise::divide(1.0f, 1.0f + precise::exp(-g1));
        out[i] = bf_pack2(a0 * s0, a1 * s1);
    }
    return out;
}

// IEEE-exact (`-fno-fast-math`, 0-bit-diff vs `load_x_gated8`!) pre-pass for `exact_rows=true` `R >= 2` `fuse_gate=true`
kernel void ink_dense_apply_gate_bf16_exact(device const ushort* X    [[buffer(0)]],
                                            device const ushort* G    [[buffer(1)]],
                                            device ushort*       Y    [[buffer(2)]],
                                            constant uint4&      p    [[buffer(3)]], // .x=M, .y=K, .z=flags(bit1:x_a16, bit3:g_a16)
                                            uint tg   [[threadgroup_position_in_grid]],
                                            uint sg   [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg * 8u + sg;
    if (m >= p.x) return;
    const uint K     = p.y;
    const uint k8    = K >> 3;
    const bool x_a16 = (p.z & 2u) != 0u;
    const bool g_a16 = (p.z & 8u) != 0u;
    device const ushort* xr = X + ulong(m) * K;
    device const ushort* gr = G + ulong(m) * K;
    device uint4*        yr = (device uint4*)(Y + ulong(m) * K);
    for (uint c = lane; c < k8; c += 32u) {
        yr[c] = load_x_gated8(xr, gr, c, x_a16, g_a16, true);
    }
}

// 2D-parallelized IEEE-exact (`-fno-fast-math`, 0-bit-diff vs `load_x_gated8`!) pre-pass (`grid_x=ceil_div(k8,32), grid_y=M, tg_x=32`):
kernel void ink_dense_apply_gate_bf16_exact_2d(device const ushort* X [[buffer(0)]],
                                               device const ushort* G [[buffer(1)]],
                                               device ushort*       Y [[buffer(2)]],
                                               constant uint4&      p [[buffer(3)]], // .x=M, .y=K, .z=flags(bit1:x_a16, bit3:g_a16)
                                               uint2 tg   [[threadgroup_position_in_grid]],
                                               uint  lane [[thread_index_in_simdgroup]]) {
    const uint m  = tg.y;
    const uint K  = p.y;
    const uint k8 = K >> 3;
    const uint c  = tg.x * 32u + lane;
    if (m >= p.x || c >= k8) return;
    const bool x_a16 = (p.z & 2u) != 0u;
    const bool g_a16 = (p.z & 8u) != 0u;
    device const ushort* xr = X + ulong(m) * K;
    device const ushort* gr = G + ulong(m) * K;
    ((device uint4*)(Y + ulong(m) * K))[c] = load_x_gated8(xr, gr, c, x_a16, g_a16, true);
}

inline uint4 p12_load_chunk_mono(thread const P12Row& w, uint c, thread uint& esc_pos) {
    uint4 v = p12_chunk(w, c);
    if (__builtin_expect(esc_pos < w.ns, 0)) {
        uint ep = esc_pos;
        while (ep < w.ns) {
            const uint ent = w.side[ep];
            const uint col = ent >> 16;
            const uint ch  = col >> 3;
            if (ch < c) { ++ep; continue; }
            if (ch > c) break;
            const uint j  = (col >> 1) & 3u;
            const uint sh = (col & 1u) * 16u;
            v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
            ++ep;
        }
        esc_pos = ep;
    }
    return v;
}

inline float bf_dot8_f4(float4 w0, float4 w1, float4 x0, float4 x1) {
    float a = w0.x * x0.x;
    a = fma(w0.y, x0.y, a);
    a = fma(w0.z, x0.z, a);
    a = fma(w0.w, x0.w, a);
    a = fma(w1.x, x1.x, a);
    a = fma(w1.y, x1.y, a);
    a = fma(w1.z, x1.z, a);
    a = fma(w1.w, x1.w, a);
    return a;
}

inline float bf_dot8_decoded(float4 w0, float4 w1, uint4 x) {
    float a = w0.x * bf_lo(x.x);
    a = fma(w0.y, bf_hi(x.x), a);
    a = fma(w0.z, bf_lo(x.y), a);
    a = fma(w0.w, bf_hi(x.y), a);
    a = fma(w1.x, bf_lo(x.z), a);
    a = fma(w1.y, bf_hi(x.z), a);
    a = fma(w1.z, bf_lo(x.w), a);
    a = fma(w1.w, bf_hi(x.w), a);
    return a;
}

// ============================================================================
// Barrier-Free 128-Thread (4 SGs, P=2 rows/SG = 8 rows/TG, 32 lanes/row) Core
// for BF16 & P12 Dense GEMVs -> 0 TG barriers, 0 idle tail lanes on K=2304/3072,
// 0-bit difference between P12 & BF16 twins AND 0-bit difference across R=1..16!
// ============================================================================
template <int MB, bool IS_P12>
inline void dense_rows32_bf16_p12(device const uchar* w_bytes,
                                  device const uint*  p12_aux,
                                  uint total_nrows,
                                  uint wrow_base,
                                  uint seg_row0,
                                  uint seg_nrows,
                                  device const ushort* X,
                                  device const ushort* G,
                                  uint K,
                                  bool x_a16,
                                  bool w_a16,
                                  bool g_a16,
                                  bool fuse_gate,
                                  uint m_valid,
                                  uint lane,
                                  thread float* out_totals) {
    constexpr int P = 2;
    const uint k8 = K / 8u;

    P12Row pr[P];
    device const ushort* wr_bf16[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        if constexpr (IS_P12) {
            pr[q] = p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
        } else {
            wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(gr) * K;
        }
    }

    float acc[P][MB];
    uint  esc_pos[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        esc_pos[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 4u;
        constexpr uint BLOCK = 32u * U;
        const uint nblk      = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) {
                xv[u] = load_x_gated8(X, G, c + 32u * u, x_a16, g_a16, fuse_gate);
            }
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr[q], c + 32u * u, esc_pos[q])
                                            : bf_load8(wr_bf16[q] + (c + 32u * u) * 8u, w_a16);
                    acc[q][0] += bf_dot8(wv, xv[u]);
                }
            }
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
            const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr[q], c, esc_pos[q])
                                        : bf_load8(wr_bf16[q] + c * 8u, w_a16);
                acc[q][0] += bf_dot8(wv, xv);
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            float4 w0[P], w1[P];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr[q], c, esc_pos[q])
                                        : bf_load8(wr_bf16[q] + c * 8u, w_a16);
                w0[q] = float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
                w1[q] = float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                    const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += bf_dot8_f4(w0[q], w1[q], x0, x1);
                    }
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                out_totals[q * MB + m] = simd_sum(acc[q][m]);
            }
        }
    }
}

// ============================================================================
// Barrier-Free 128-Thread (4 SGs, P=2 rows/SG = 8 rows/TG, 32 lanes/row)
// Per-Row FP8 E4M3FN Core (with branchless 0x7F/0xFF NaN guard!)
// ============================================================================
inline float fp8_dot8_fast(uint2 w, uint4 x, thread uint& nan_mask) {
    nan_mask |= fp8_word_nan_mask(w.x) | fp8_word_nan_mask(w.y);
    const float2 a0 = mx_e4m3_x2(w.x),      b0 = mx_e4m3_x2(w.x >> 8);
    const float2 a1 = mx_e4m3_x2(w.y),      b1 = mx_e4m3_x2(w.y >> 8);
    float a = a0.x * bf_lo(x.x);
    a = fma(b0.x, bf_hi(x.x), a);
    a = fma(a0.y, bf_lo(x.y), a);
    a = fma(b0.y, bf_hi(x.y), a);
    a = fma(a1.x, bf_lo(x.z), a);
    a = fma(b1.x, bf_hi(x.z), a);
    a = fma(a1.y, bf_lo(x.w), a);
    a = fma(b1.y, bf_hi(x.w), a);
    return a;
}

inline float fp8_dot8_decoded(float2 a0, float2 b0, float2 a1, float2 b1, uint4 x) {
    float a = a0.x * bf_lo(x.x);
    a = fma(b0.x, bf_hi(x.x), a);
    a = fma(a0.y, bf_lo(x.y), a);
    a = fma(b0.y, bf_hi(x.y), a);
    a = fma(a1.x, bf_lo(x.z), a);
    a = fma(b1.x, bf_hi(x.z), a);
    a = fma(a1.y, bf_lo(x.w), a);
    a = fma(b1.y, bf_hi(x.w), a);
    return a;
}

inline float fp8_dot8_f4(float2 a0, float2 b0, float2 a1, float2 b1, float4 x0, float4 x1) {
    float a = a0.x * x0.x;
    a = fma(b0.x, x0.y, a);
    a = fma(a0.y, x0.z, a);
    a = fma(b0.y, x0.w, a);
    a = fma(a1.x, x1.x, a);
    a = fma(b1.x, x1.y, a);
    a = fma(a1.y, x1.z, a);
    a = fma(b1.y, x1.w, a);
    return a;
}

template <int MB, bool HOIST = true>
inline void dense_rows32_fp8(device const uchar* w_fp8,
                             device const float* row_scales,
                             bool scale_per_row,
                             uint wrow_base,
                             uint seg_row0,
                             uint seg_nrows,
                             device const ushort* X,
                             device const ushort* G,
                             uint K,
                             bool x_a16,
                             bool w_a16,
                             bool g_a16,
                             bool fuse_gate,
                             uint m_valid,
                             uint lane,
                             thread float* out_totals) {
    constexpr int P = 2;
    const uint k8 = K / 8u;

    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = wrow_base + min(seg_row0 + uint(q), seg_nrows - 1u);
        wr[q]    = w_fp8 + ulong(gr) * K;
        sc[q]    = row_scales[scale_per_row ? gr : 0u] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 3u;
        constexpr uint BLOCK = 32u * U; // 96 -> 288 = 3*96, 384 = 4*96 (0 tail iterations!)
        const uint nblk      = k8 / BLOCK;
        uint c = lane;
        for (uint b = 0u; b < nblk; ++b, c += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) {
                xv[u] = load_x_gated8(X, G, c + 32u * u, x_a16, g_a16, fuse_gate);
            }
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    device const uchar* wp = wr[q] + (c + 32u * u) * 8u;
                    const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                    acc[q][0] += fp8_dot8_fast(wv, xv[u], nan_m[q]);
                }
            }
        }
        for (c = nblk * BLOCK + lane; c < k8; c += 32u) {
            const uint4 xv = load_x_gated8(X, G, c, x_a16, g_a16, fuse_gate);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + c * 8u;
                const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                acc[q][0] += fp8_dot8_fast(wv, xv, nan_m[q]);
            }
        }
    } else if constexpr (HOIST) {
        for (uint c = lane; c < k8; c += 32u) {
            float2 a0[P], b0[P], a1[P], b1[P];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + c * 8u;
                const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                nan_m[q] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                a0[q] = mx_e4m3_x2(wv.x);      b0[q] = mx_e4m3_x2(wv.x >> 8);
                a1[q] = mx_e4m3_x2(wv.y);      b1[q] = mx_e4m3_x2(wv.y >> 8);
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                    const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += fp8_dot8_f4(a0[q], b0[q], a1[q], b1[q], x0, x1);
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            uint2 wv[P];
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + c * 8u;
                wv[q] = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            }
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        acc[q][m] += fp8_dot8_fast(wv[q], xv, nan_m[q]);
                    }
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint any_nan = simd_max(nan_m[q] & 0x80808080u);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = simd_sum(acc[q][m]);
                out_totals[q * MB + m] = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * sc[q]);
            }
        }
    }
}

// ============================================================================
// Zero-Array Coalesced NVFP4 Dense GEMV Core (8 lanes/row, 128B uint4 loads,
// 0 idle tail lanes on K=2304 & K=3072, 16 or 32 rows per 128-thread TG!)
// + v0.14.0 bit-exact 1 KiB `half2` E2M1 LUT + 1 KiB E4M3 scale LUT (0-bit-diff!)
// ============================================================================
#define DENSE_NV14_E2M1_H(n) (((uint(n) & 7u) << 9) | ((uint(n) & 8u) << 12))
#define DENSE_NV14_PAIR(lo, hi) (DENSE_NV14_E2M1_H(lo) | (DENSE_NV14_E2M1_H(hi) << 16))
#define DENSE_NV14_PAIR_ROW(hi) \
    DENSE_NV14_PAIR(0,hi),  DENSE_NV14_PAIR(1,hi),  DENSE_NV14_PAIR(2,hi),  DENSE_NV14_PAIR(3,hi),  \
    DENSE_NV14_PAIR(4,hi),  DENSE_NV14_PAIR(5,hi),  DENSE_NV14_PAIR(6,hi),  DENSE_NV14_PAIR(7,hi),  \
    DENSE_NV14_PAIR(8,hi),  DENSE_NV14_PAIR(9,hi),  DENSE_NV14_PAIR(10,hi), DENSE_NV14_PAIR(11,hi), \
    DENSE_NV14_PAIR(12,hi), DENSE_NV14_PAIR(13,hi), DENSE_NV14_PAIR(14,hi), DENSE_NV14_PAIR(15,hi)

constant uint kDenseNvE2m1Pair2m14Lut[256] = {
    DENSE_NV14_PAIR_ROW(0),  DENSE_NV14_PAIR_ROW(1),  DENSE_NV14_PAIR_ROW(2),  DENSE_NV14_PAIR_ROW(3),
    DENSE_NV14_PAIR_ROW(4),  DENSE_NV14_PAIR_ROW(5),  DENSE_NV14_PAIR_ROW(6),  DENSE_NV14_PAIR_ROW(7),
    DENSE_NV14_PAIR_ROW(8),  DENSE_NV14_PAIR_ROW(9),  DENSE_NV14_PAIR_ROW(10), DENSE_NV14_PAIR_ROW(11),
    DENSE_NV14_PAIR_ROW(12), DENSE_NV14_PAIR_ROW(13), DENSE_NV14_PAIR_ROW(14), DENSE_NV14_PAIR_ROW(15)
};

// Bit-exact `nv_e4m3_scale(b)` = `e4m3 * 2^-8` (0x7F/0xFF -> qNaN)
#define DENSE_NV14_E4M3_B(b) \
    (((b) & 0x7Fu) == 0x7Fu ? 0x7FC00000u : \
     (((b) & 0x78u) != 0u ? ((((b) & 0x80u) << 24) | (((((b) >> 3) & 0xFu) + 112u) << 23) | (((b) & 7u) << 20)) : \
      (((b) & 7u) == 0u ? (((b) & 0x80u) << 24) : \
       (((b) & 7u) == 1u ? ((((b) & 0x80u) << 24) | (110u << 23)) : \
        (((b) & 7u) == 2u ? ((((b) & 0x80u) << 24) | (111u << 23)) : \
         (((b) & 7u) == 3u ? ((((b) & 0x80u) << 24) | (111u << 23) | (4u << 20)) : \
          (((b) & 7u) == 4u ? ((((b) & 0x80u) << 24) | (112u << 23)) : \
           (((b) & 7u) == 5u ? ((((b) & 0x80u) << 24) | (112u << 23) | (2u << 20)) : \
            (((b) & 7u) == 6u ? ((((b) & 0x80u) << 24) | (112u << 23) | (4u << 20)) : \
                                ((((b) & 0x80u) << 24) | (112u << 23) | (6u << 20)))))))))))
#define DENSE_NV14_E4M3_ROW(r) \
    DENSE_NV14_E4M3_B((r)*8+0), DENSE_NV14_E4M3_B((r)*8+1), DENSE_NV14_E4M3_B((r)*8+2), DENSE_NV14_E4M3_B((r)*8+3), \
    DENSE_NV14_E4M3_B((r)*8+4), DENSE_NV14_E4M3_B((r)*8+5), DENSE_NV14_E4M3_B((r)*8+6), DENSE_NV14_E4M3_B((r)*8+7)

constant uint kDenseNvE4m3ScaleBits[256] = {
    DENSE_NV14_E4M3_ROW(0),  DENSE_NV14_E4M3_ROW(1),  DENSE_NV14_E4M3_ROW(2),  DENSE_NV14_E4M3_ROW(3),
    DENSE_NV14_E4M3_ROW(4),  DENSE_NV14_E4M3_ROW(5),  DENSE_NV14_E4M3_ROW(6),  DENSE_NV14_E4M3_ROW(7),
    DENSE_NV14_E4M3_ROW(8),  DENSE_NV14_E4M3_ROW(9),  DENSE_NV14_E4M3_ROW(10), DENSE_NV14_E4M3_ROW(11),
    DENSE_NV14_E4M3_ROW(12), DENSE_NV14_E4M3_ROW(13), DENSE_NV14_E4M3_ROW(14), DENSE_NV14_E4M3_ROW(15),
    DENSE_NV14_E4M3_ROW(16), DENSE_NV14_E4M3_ROW(17), DENSE_NV14_E4M3_ROW(18), DENSE_NV14_E4M3_ROW(19),
    DENSE_NV14_E4M3_ROW(20), DENSE_NV14_E4M3_ROW(21), DENSE_NV14_E4M3_ROW(22), DENSE_NV14_E4M3_ROW(23),
    DENSE_NV14_E4M3_ROW(24), DENSE_NV14_E4M3_ROW(25), DENSE_NV14_E4M3_ROW(26), DENSE_NV14_E4M3_ROW(27),
    DENSE_NV14_E4M3_ROW(28), DENSE_NV14_E4M3_ROW(29), DENSE_NV14_E4M3_ROW(30), DENSE_NV14_E4M3_ROW(31)
};

inline void nv_dense_unpack8_h4_lut(uint v, thread half4& w0, thread half4& w1) {
    const half2 p0 = as_type<half2>(kDenseNvE2m1Pair2m14Lut[v & 0xFFu]);
    const half2 p1 = as_type<half2>(kDenseNvE2m1Pair2m14Lut[(v >> 8) & 0xFFu]);
    const half2 p2 = as_type<half2>(kDenseNvE2m1Pair2m14Lut[(v >> 16) & 0xFFu]);
    const half2 p3 = as_type<half2>(kDenseNvE2m1Pair2m14Lut[v >> 24]);
    w0 = half4(p0, p1);
    w1 = half4(p2, p3);
}

inline float nv_dense_scale_lut(uint b) {
    return as_type<float>(kDenseNvE4m3ScaleBits[b & 0xFFu]);
}

inline void nv_dense_unpack8_h4(uint v, thread half4& w0, thread half4& w1) {
    const half2 c0 = as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12));
    const half2 c1 = as_type<half2>(((v & 0x00700070u) << 5) | ((v & 0x00800080u) <<  8));
    const half2 c2 = as_type<half2>(((v & 0x07000700u) << 1) | ((v & 0x08000800u) <<  4));
    const half2 c3 = as_type<half2>(((v & 0x70007000u) >> 3) |  (v & 0x80008000u));
    w0 = half4(c0.x, c1.x, c2.x, c3.x);
    w1 = half4(c0.y, c1.y, c2.y, c3.y);
}

inline void nv_dense_unpack8_f4(uint v, thread float4& w0, thread float4& w1) {
    half4 h0, h1;
    nv_dense_unpack8_h4(v, h0, h1);
    w0 = float4(h0);
    w1 = float4(h1);
}

inline float nv_dense_dot16_h4(half4 w0, half4 w1, half4 w2, half4 w3, float sb,
                               float4 f0, float4 f1, float4 f2, float4 f3, float acc) {
    float4 p = float4(w0) * f0;
    p = fma(float4(w1), f1, p);
    p = fma(float4(w2), f2, p);
    p = fma(float4(w3), f3, p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dense_dot16_h4_x(half4 w0, half4 w1, half4 w2, half4 w3, float sb, uint4 x0, uint4 x1, float acc) {
    float4 p = float4(w0) * float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
    p = fma(float4(w1), float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w)), p);
    p = fma(float4(w2), float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y)), p);
    p = fma(float4(w3), float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w)), p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dense_dot16_decoded(float4 w0, float4 w1, float4 w2, float4 w3, float sb, uint4 x0, uint4 x1, float acc) {
    float4 p = w0 * float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
    p = fma(w1, float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w)), p);
    p = fma(w2, float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y)), p);
    p = fma(w3, float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w)), p);
    return fma((p.x + p.y) + (p.z + p.w), sb, acc);
}

inline float nv_dense_dot16_u2(uint2 wv, float sb, uint4 x0, uint4 x1, float acc) {
    float4 w0, w1, w2, w3;
    nv_dense_unpack8_f4(wv.x, w0, w1);
    nv_dense_unpack8_f4(wv.y, w2, w3);
    return nv_dense_dot16_decoded(w0, w1, w2, w3, sb, x0, x1, acc);
}

template <int MB, typename OutT, uint P_ROWS = 1u, bool HOIST = true>
inline void dense_nvfp4_gemv_impl(device const uchar*  w_nv,
                                  device const uchar*  s_e4m3,
                                  device const float*  amax_buf,
                                  device const ushort* X,
                                  device const ushort* G,
                                  device OutT*         Y,
                                  threadgroup uint4*   s_xg,
                                  constant DenseGemvParams& p,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    constexpr uint LG      = 8u; // 8 lanes/row (128B uint4 coalesced loads)
    constexpr uint ROWS_TG = 16u * P_ROWS;
    const uint N   = p.out_rows;
    const uint K   = p.in_cols;
    const uint g   = sg * 4u + (lane / LG);
    const uint row = tg.x * ROWS_TG + g * P_ROWS;
    const uint li  = lane % LG;
    const uint m0  = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint rows = min(uint(MB), p.num_rows - m0);

    const bool fuse_gate    = (p.flags & 1u) != 0u;
    const bool x_a16        = (p.flags & 2u) != 0u;
    const bool w_a16        = (p.flags & 4u) != 0u;
    const bool g_a16        = (p.flags & 8u) != 0u;
    const bool amax_per_row = (p.flags & 16u) != 0u;

    const uint r_clamp      = min(row, N - 1u);
    device const uchar* wr  = w_nv   + ulong(r_clamp) * (K / 2u);
    device const uchar* br  = s_e4m3 + ulong(r_clamp) * (K / 16u);
    const float gs          = nv_global_scale(amax_buf[amax_per_row ? r_clamp : 0u], p.outer_denom) * NV_FOLD;

    const uint row1         = row + 1u;
    const bool has1         = (P_ROWS == 2u) && (row1 < N);
    const uint r1_clamp     = min(row1, N - 1u);
    device const uchar* wr1 = w_nv   + ulong(r1_clamp) * (K / 2u);
    device const uchar* br1 = s_e4m3 + ulong(r1_clamp) * (K / 16u);
    const float gs1         = has1 ? (nv_global_scale(amax_buf[amax_per_row ? r1_clamp : 0u], p.outer_denom) * NV_FOLD) : 0.0f;

    float acc[MB];
    float acc1[(P_ROWS == 2u) ? MB : 1];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
    if constexpr (P_ROWS == 2u) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc1[m] = 0.0f;
    }

    const uint nc32   = K / 32u;
    const bool wa     = w_a16 && ((K & 31u) == 0u);
    const bool s_even = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);

    if constexpr (MB == 1) {
        if (fuse_gate) {
            for (uint c0 = 0u; c0 < nc32; c0 += 32u) {
                const uint gq = c0 * 4u + tid;
                s_xg[tid] = (gq * 8u < K) ? load_x_gated8(X + ulong(m0) * K, G ? (G + ulong(m0) * K) : nullptr,
                                                          gq, x_a16, g_a16, true)
                                          : uint4(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)")
                for (uint step = 0u; step < 4u; ++step) {
                    const uint c_local = step * 8u + li;
                    const uint c       = c0 + c_local;
                    if (c < nc32 && row < N) {
                        device const uchar* wp = wr + ulong(c) * 16ul;
                        uint4 w4;
                        if (wa) {
                            w4 = *(device const uint4*)wp;
                        } else {
                            const uint2 a = uint2(*(device const packed_uint2*)wp);
                            const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                            w4 = uint4(a.x, a.y, b.x, b.y);
                        }
                        const ushort s16 = s_even ? *(device const ushort*)(br + 2u * c)
                                                  : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
                        acc[0] = nv_dense_dot16_u2(w4.xy, nv_e4m3_scale(s16 & 0xFFu),
                                                   s_xg[4u * c_local + 0u], s_xg[4u * c_local + 1u], acc[0]);
                        acc[0] = nv_dense_dot16_u2(w4.zw, nv_e4m3_scale(s16 >> 8),
                                                   s_xg[4u * c_local + 2u], s_xg[4u * c_local + 3u], acc[0]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            if (row >= N) return;
            for (uint c = li; c < nc32; c += LG) {
                device const uchar* wp = wr + ulong(c) * 16ul;
                uint4 w4;
                if (wa) {
                    w4 = *(device const uint4*)wp;
                } else {
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    w4 = uint4(a.x, a.y, b.x, b.y);
                }
                const ushort s16 = s_even ? *(device const ushort*)(br + 2u * c)
                                          : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
                device const ushort* xm = X + ulong(m0) * K;
                const uint4 x0 = bf_load8(xm + (4u * c + 0u) * 8u, x_a16);
                const uint4 x1 = bf_load8(xm + (4u * c + 1u) * 8u, x_a16);
                const uint4 x2 = bf_load8(xm + (4u * c + 2u) * 8u, x_a16);
                const uint4 x3 = bf_load8(xm + (4u * c + 3u) * 8u, x_a16);
                acc[0] = nv_dense_dot16_u2(w4.xy, nv_e4m3_scale(s16 & 0xFFu), x0, x1, acc[0]);
                acc[0] = nv_dense_dot16_u2(w4.zw, nv_e4m3_scale(s16 >> 8),    x2, x3, acc[0]);
            }
        }
    } else if constexpr (HOIST) {
        // 4 KiB `s_xg[256]` (100% TG occupancy!) + `half4` hoisted weights + `P_ROWS` (1 or 2) X-reuse:
        // Cuts L1 X traffic 16x-32x, halves BF16 unpacks (P=2), halves weight VGPRs (`half4`), 0 bit diffs vs R=1!
        constexpr uint STEP_C = (MB <= 4) ? 16u : 8u;
        constexpr uint SHIFT  = (MB <= 4) ? 6u  : 5u; // ROW_STRIDE = STEP_C * 4 = 64 or 32
        constexpr uint MASK   = (1u << SHIFT) - 1u;
        constexpr uint ROW_STRIDE = 1u << SHIFT;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_s  = rows * ROW_STRIDE;
            for (uint idx = tid; idx < tot_s; idx += 128u) {
                const uint m   = idx >> SHIFT;
                const uint u4i = idx & MASK;
                if (u4i < blk_u4) {
                    const ulong x_off = ulong(m0 + m) * K;
                    s_xg[idx] = fuse_gate
                        ? load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, c0 * 4u + u4i, x_a16, g_a16, true)
                        : bf_load8(X + x_off + (c0 * 4u + u4i) * 8u, x_a16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row < N) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += LG) {
                    const uint c = c0 + c_loc;
                    device const uchar* wp = wr + ulong(c) * 16ul;
                    uint4 w4;
                    if (wa) {
                        w4 = *(device const uint4*)wp;
                    } else {
                        const uint2 a = uint2(*(device const packed_uint2*)wp);
                        const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                        w4 = uint4(a.x, a.y, b.x, b.y);
                    }
                    const ushort s16 = s_even ? *(device const ushort*)(br + 2u * c)
                                              : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
                    const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
                    const float sb1 = nv_e4m3_scale(s16 >> 8);

                    uint4 w4_b = uint4(0u);
                    float sb0_b = 0.0f, sb1_b = 0.0f;
                    if constexpr (P_ROWS == 2u) {
                        if (has1) {
                            device const uchar* wp1 = wr1 + ulong(c) * 16ul;
                            if (wa) {
                                w4_b = *(device const uint4*)wp1;
                            } else {
                                const uint2 a = uint2(*(device const packed_uint2*)wp1);
                                const uint2 b = uint2(*(device const packed_uint2*)(wp1 + 8u));
                                w4_b = uint4(a.x, a.y, b.x, b.y);
                            }
                            const ushort s16_b = s_even ? *(device const ushort*)(br1 + 2u * c)
                                                        : (ushort(br1[2u * c]) | (ushort(br1[2u * c + 1u]) << 8));
                            sb0_b = nv_e4m3_scale(s16_b & 0xFFu);
                            sb1_b = nv_e4m3_scale(s16_b >> 8);
                        }
                    }

                    half4 ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                    nv_dense_unpack8_h4(w4.x, ha0, ha1);
                    nv_dense_unpack8_h4(w4.y, ha2, ha3);
                    if constexpr (P_ROWS == 2u) {
                        if (has1) {
                            nv_dense_unpack8_h4(w4_b.x, hb0, hb1);
                            nv_dense_unpack8_h4(w4_b.y, hb2, hb3);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            const uint4 x0 = xp[0], x1 = xp[1];
                            const float4 f0 = float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                            const float4 f1 = float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                            const float4 f2 = float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                            const float4 f3 = float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
                            acc[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb0, f0, f1, f2, f3, acc[m]);
                            if constexpr (P_ROWS == 2u) {
                                if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb0_b, f0, f1, f2, f3, acc1[m]);
                            }
                        }
                    }

                    nv_dense_unpack8_h4(w4.z, ha0, ha1);
                    nv_dense_unpack8_h4(w4.w, ha2, ha3);
                    if constexpr (P_ROWS == 2u) {
                        if (has1) {
                            nv_dense_unpack8_h4(w4_b.z, hb0, hb1);
                            nv_dense_unpack8_h4(w4_b.w, hb2, hb3);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            const uint4 x2 = xp[2], x3 = xp[3];
                            const float4 f0 = float4(bf_lo(x2.x), bf_hi(x2.x), bf_lo(x2.y), bf_hi(x2.y));
                            const float4 f1 = float4(bf_lo(x2.z), bf_hi(x2.z), bf_lo(x2.w), bf_hi(x2.w));
                            const float4 f2 = float4(bf_lo(x3.x), bf_hi(x3.x), bf_lo(x3.y), bf_hi(x3.y));
                            const float4 f3 = float4(bf_lo(x3.z), bf_hi(x3.z), bf_lo(x3.w), bf_hi(x3.w));
                            acc[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb1, f0, f1, f2, f3, acc[m]);
                            if constexpr (P_ROWS == 2u) {
                                if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb1_b, f0, f1, f2, f3, acc1[m]);
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (row >= N) return;
        for (uint c = li; c < nc32; c += LG) {
            device const uchar* wp = wr + ulong(c) * 16ul;
            uint4 w4;
            if (wa) {
                w4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                w4 = uint4(a.x, a.y, b.x, b.y);
            }
            const ushort s16 = s_even ? *(device const ushort*)(br + 2u * c)
                                      : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
            const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
            const float sb1 = nv_e4m3_scale(s16 >> 8);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < rows) {
                    const ulong x_off = ulong(m0 + uint(m)) * K;
                    device const ushort* xm = X + x_off;
                    device const ushort* gm = G ? (G + x_off) : nullptr;
                    const uint4 x0 = load_x_gated8(xm, gm, 4u * c + 0u, x_a16, g_a16, fuse_gate);
                    const uint4 x1 = load_x_gated8(xm, gm, 4u * c + 1u, x_a16, g_a16, fuse_gate);
                    const uint4 x2 = load_x_gated8(xm, gm, 4u * c + 2u, x_a16, g_a16, fuse_gate);
                    const uint4 x3 = load_x_gated8(xm, gm, 4u * c + 3u, x_a16, g_a16, fuse_gate);
                    acc[m] = nv_dense_dot16_u2(w4.xy, sb0, x0, x1, acc[m]);
                    acc[m] = nv_dense_dot16_u2(w4.zw, sb1, x2, x3, acc[m]);
                }
            }
        }
    }

    if (row >= N) return;
    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv = uint2(*(device const packed_uint2*)(wr + ulong(u) * 8ul));
        const float sb = nv_e4m3_scale(br[u]);
        const uint2 wv1 = has1 ? uint2(*(device const packed_uint2*)(wr1 + ulong(u) * 8ul)) : uint2(0u);
        const float sb1 = has1 ? nv_e4m3_scale(br1[u]) : 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < rows) {
                const ulong x_off = ulong(m0 + uint(m)) * K;
                const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u,      x_a16, g_a16, fuse_gate);
                const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u + 1u, x_a16, g_a16, fuse_gate);
                acc[m] = nv_dense_dot16_u2(wv, sb, x0, x1, acc[m]);
                if constexpr (P_ROWS == 2u) {
                    if (has1) acc1[m] = nv_dense_dot16_u2(wv1, sb1, x0, x1, acc1[m]);
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < rows) {
            float s = acc[m];
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (li == 0u) {
                const ulong idx = ulong(m0 + uint(m)) * N + row;
                if constexpr (is_same_v<OutT, ushort>) Y[idx] = f2bf(s * gs);
                else                                   Y[idx] = s * gs;
            }
            if constexpr (P_ROWS == 2u) {
                if (has1) {
                    float s1 = acc1[m];
                    s1 += simd_shuffle_xor(s1, 1);
                    s1 += simd_shuffle_xor(s1, 2);
                    s1 += simd_shuffle_xor(s1, 4);
                    if (li == 0u) {
                        const ulong idx1 = ulong(m0 + uint(m)) * N + row1;
                        if constexpr (is_same_v<OutT, ushort>) Y[idx1] = f2bf(s1 * gs1);
                        else                                   Y[idx1] = s1 * gs1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 1. Generic Single-Matrix Dense GEMV Entrypoints (`wo_ud`, `wr`, `sink`, `ctrl`)
//    4 simdgroups (128 threads) per TG, P = 2 rows/SG -> 8 rows/TG, 2 KiB `s_xg[128]` on `fuse_gate`!
// ============================================================================

#define DEFINE_DENSE_BF16_P12(NAME, MB, IS_P12, OUT_T)                                           \
kernel void NAME(device const uchar*       w_bytes [[buffer(0)]],                                \
                 device const uint*        p12_aux [[buffer(1)]],                                \
                 device const ushort*      X       [[buffer(2)]],                                \
                 device const ushort*      G       [[buffer(3)]],                                \
                 device OUT_T*             Y       [[buffer(4)]],                                \
                 constant DenseGemvParams& p       [[buffer(5)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_xg[((MB) == 1) ? 128u : 1u]; /* 2 KiB -> 16 TGs/core = 100% occupancy! */\
    const uint row0 = (tg.x * 4u + sg) * 2u;                                                     \
    const uint m0   = tg.y * uint(MB);                                                           \
    if (m0 >= p.num_rows) return;                                                                \
    const uint m_valid   = min(uint(MB), p.num_rows - m0);                                       \
    const bool fuse_gate = (p.flags & 1u) != 0u;                                                 \
    float totals[2 * (MB)];                                                                      \
    if (((MB) == 1) && fuse_gate) {                                                              \
        const uint k8 = p.in_cols / 8u;                                                          \
        P12Row pr[2];                                                                            \
        device const ushort* wr_bf16[2];                                                         \
        for (int q = 0; q < 2; ++q) {                                                            \
            const uint gr = min(row0 + uint(q), p.out_rows - 1u);                                \
            if constexpr (IS_P12) pr[q] = p12_row(w_bytes, p12_aux, p.out_rows, gr, k8);         \
            else                  wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(gr) * p.in_cols; \
        }                                                                                        \
        float a0 = 0.0f, a1 = 0.0f;                                                              \
        const bool w_a16 = (p.flags & 4u) != 0u;                                                 \
        for (uint c0 = 0u; c0 < k8; c0 += 128u) {                                                \
            const uint cg = c0 + tid;                                                            \
            s_xg[tid] = (cg < k8) ? load_x_gated8(X + ulong(m0) * p.in_cols,                     \
                                                  G ? (G + ulong(m0) * p.in_cols) : nullptr,     \
                                                  cg, (p.flags & 2u) != 0u, (p.flags & 8u) != 0u, true) \
                                  : uint4(0u);                                                   \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
            _Pragma("clang loop unroll(full)")                                                   \
            for (uint step = 0u; step < 4u; ++step) {                                            \
                const uint cl = step * 32u + lane;                                               \
                const uint c  = c0 + cl;                                                         \
                if (c < k8 && row0 < p.out_rows) {                                               \
                    const uint4 xv = s_xg[cl];                                                   \
                    const uint4 w0 = IS_P12 ? p12_load_chunk(pr[0], c) : bf_load8(wr_bf16[0] + c * 8u, w_a16); \
                    const uint4 w1 = IS_P12 ? p12_load_chunk(pr[1], c) : bf_load8(wr_bf16[1] + c * 8u, w_a16); \
                    a0 += bf_dot8(w0, xv);                                                       \
                    a1 += bf_dot8(w1, xv);                                                       \
                }                                                                                \
            }                                                                                    \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        }                                                                                        \
        totals[0] = simd_sum(a0);                                                                \
        totals[1] = simd_sum(a1);                                                                \
    } else {                                                                                     \
        if (row0 >= p.out_rows) return;                                                          \
        dense_rows32_bf16_p12<MB, IS_P12>(                                                       \
            w_bytes, p12_aux, p.out_rows, 0u, row0, p.out_rows,                                  \
            X + ulong(m0) * p.in_cols, G ? (G + ulong(m0) * p.in_cols) : nullptr,                \
            p.in_cols, (p.flags & 2u) != 0u, (p.flags & 4u) != 0u,                               \
            (p.flags & 8u) != 0u, fuse_gate, m_valid, lane, totals);                             \
    }                                                                                            \
    if (lane == 0u && row0 < p.out_rows) {                                                       \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (row0 + q < p.out_rows) {                                                         \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    const ulong idx = ulong(m0 + m) * p.out_rows + row0 + q;                     \
                    if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(totals[q * (MB) + m]); \
                    else                                    Y[idx] = totals[q * (MB) + m];       \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_BF16_P12(dense_gemv_bf16_bf16_m1, 1, false, ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_bf16_bf16_m4, 4, false, ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_bf16_bf16_m8, 8, false, ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_bf16_f32_m1,  1, false, float)
DEFINE_DENSE_BF16_P12(dense_gemv_bf16_f32_m4,  4, false, float)
DEFINE_DENSE_BF16_P12(dense_gemv_bf16_f32_m8,  8, false, float)

DEFINE_DENSE_BF16_P12(dense_gemv_p12_bf16_m1,  1, true,  ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_p12_bf16_m4,  4, true,  ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_p12_bf16_m8,  8, true,  ushort)
DEFINE_DENSE_BF16_P12(dense_gemv_p12_f32_m1,   1, true,  float)
DEFINE_DENSE_BF16_P12(dense_gemv_p12_f32_m4,   4, true,  float)
DEFINE_DENSE_BF16_P12(dense_gemv_p12_f32_m8,   8, true,  float)

#define DEFINE_DENSE_FP8_H(NAME, MB, OUT_T, HOIST)                                               \
kernel void NAME(device const uchar*       w_fp8   [[buffer(0)]],                                \
                 device const float*       scales  [[buffer(1)]],                                \
                 device const ushort*      X       [[buffer(2)]],                                \
                 device const ushort*      G       [[buffer(3)]],                                \
                 device OUT_T*             Y       [[buffer(4)]],                                \
                 constant DenseGemvParams& p       [[buffer(5)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_xg[((MB) == 1) ? 128u : 1u];                                             \
    const uint row0 = (tg.x * 4u + sg) * 2u;                                                     \
    const uint m0   = tg.y * uint(MB);                                                           \
    if (m0 >= p.num_rows) return;                                                                \
    const uint m_valid   = min(uint(MB), p.num_rows - m0);                                       \
    const bool fuse_gate = (p.flags & 1u) != 0u;                                                 \
    float totals[2 * (MB)];                                                                      \
    if (((MB) == 1) && fuse_gate) {                                                              \
        const uint k8 = p.in_cols / 8u;                                                          \
        const bool scale_per_row = (p.flags & 32u) != 0u;                                        \
        const bool w_a16         = (p.flags & 4u) != 0u;                                         \
        const uint gr0 = min(row0 + 0u, p.out_rows - 1u);                                        \
        const uint gr1 = min(row0 + 1u, p.out_rows - 1u);                                        \
        device const uchar* wr0 = w_fp8 + ulong(gr0) * p.in_cols;                                \
        device const uchar* wr1 = w_fp8 + ulong(gr1) * p.in_cols;                                \
        uint nm0 = 0u, nm1 = 0u;                                                                 \
        float a0 = 0.0f, a1 = 0.0f;                                                              \
        for (uint c0 = 0u; c0 < k8; c0 += 128u) {                                                \
            const uint cg = c0 + tid;                                                            \
            s_xg[tid] = (cg < k8) ? load_x_gated8(X + ulong(m0) * p.in_cols,                     \
                                                  G ? (G + ulong(m0) * p.in_cols) : nullptr,     \
                                                  cg, (p.flags & 2u) != 0u, (p.flags & 8u) != 0u, true) \
                                  : uint4(0u);                                                   \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
            _Pragma("clang loop unroll(full)")                                                   \
            for (uint step = 0u; step < 4u; ++step) {                                            \
                const uint cl = step * 32u + lane;                                               \
                const uint c  = c0 + cl;                                                         \
                if (c < k8 && row0 < p.out_rows) {                                               \
                    const uint4 xv  = s_xg[cl];                                                  \
                    const uint2 wv0 = w_a16 ? *(device const uint2*)(wr0 + c * 8u) : uint2(*(device const packed_uint2*)(wr0 + c * 8u)); \
                    const uint2 wv1 = w_a16 ? *(device const uint2*)(wr1 + c * 8u) : uint2(*(device const packed_uint2*)(wr1 + c * 8u)); \
                    a0 += fp8_dot8_fast(wv0, xv, nm0);                                           \
                    a1 += fp8_dot8_fast(wv1, xv, nm1);                                           \
                }                                                                                \
            }                                                                                    \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
        }                                                                                        \
        totals[0] = (simd_max(nm0 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a0) * (scales[scale_per_row ? gr0 : 0u] * 256.0f)); \
        totals[1] = (simd_max(nm1 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a1) * (scales[scale_per_row ? gr1 : 0u] * 256.0f)); \
    } else {                                                                                     \
        if (row0 >= p.out_rows) return;                                                          \
        dense_rows32_fp8<MB, HOIST>(w_fp8, scales, (p.flags & 32u) != 0u, 0u, row0, p.out_rows,  \
                                    X + ulong(m0) * p.in_cols,                                   \
                                    G ? (G + ulong(m0) * p.in_cols) : nullptr,                   \
                                    p.in_cols, (p.flags & 2u) != 0u, (p.flags & 4u) != 0u,       \
                                    (p.flags & 8u) != 0u, fuse_gate,                             \
                                    m_valid, lane, totals);                                      \
    }                                                                                            \
    if (lane == 0u && row0 < p.out_rows) {                                                       \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (row0 + q < p.out_rows) {                                                         \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    const ulong idx = ulong(m0 + m) * p.out_rows + row0 + q;                     \
                    if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(totals[q * (MB) + m]); \
                    else                                    Y[idx] = totals[q * (MB) + m];       \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_FP8_H(dense_gemv_fp8_bf16_m1,     1, ushort, true)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_bf16_m4,     4, ushort, true)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_bf16_m8,     8, ushort, true)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_bf16_m8_leg, 8, ushort, false)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_f32_m1,      1, float,  true)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_f32_m4,      4, float,  true)
DEFINE_DENSE_FP8_H(dense_gemv_fp8_f32_m8,      8, float,  true)

#define DEFINE_DENSE_NVFP4_EX(NAME, MB, OUT_T, P_ROWS, HOIST)                                    \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device OUT_T*             Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_xg[((MB) == 1) ? 128u : ((HOIST) ? 256u : 1u)];                          \
    dense_nvfp4_gemv_impl<MB, OUT_T, P_ROWS, HOIST>(w_nv, s_e4m3, amax_b, X, G, Y, s_xg, p, tg, tid, sg, lane); \
}

DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_bf16_m1,      1, ushort, 1u, true)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_bf16_m4,      4, ushort, 2u, true)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_bf16_m8,      8, ushort, 2u, true)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_bf16_m8_leg,  8, ushort, 1u, false)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_f32_m1,       1, float,  1u, true)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_f32_m4,       4, float,  2u, true)
DEFINE_DENSE_NVFP4_EX(dense_gemv_nvfp4_f32_m8,       8, float,  2u, true)

// ============================================================================
// 2. Stacked Unified `in_proj` (`[8600 | 8664, 2304]`: BF16, P12, FP8_PerRow)
//    Slices: q(3072) | r(384) | gate(3072) | sink(24) | k(1024) | v(1024) [| kt(32) | vt(32)]
// ============================================================================
inline void map_unified_inproj_row(uint global_row,
                                   device const ushort* x_q,
                                   device const ushort* x_k,
                                   device const ushort* x_v,
                                   device ushort* out_q,
                                   device ushort* out_r,
                                   device ushort* out_gate,
                                   device ushort* out_sink,
                                   device ushort* out_k,
                                   device ushort* out_v,
                                   device ushort* out_kt,
                                   device ushort* out_vt,
                                   uint flags,
                                   thread uint& wrow_base,
                                   thread uint& seg_row0,
                                   thread uint& seg_nrows,
                                   thread device const ushort*& X_sel,
                                   thread device ushort*& Y_sel,
                                   thread bool& x_a16) {
    const bool xq_a16 = (flags & 2u) != 0u;
    const bool xk_a16 = (flags & 4u) != 0u;
    const bool xv_a16 = (flags & 8u) != 0u;

    if (global_row < 3072u) {
        wrow_base = 0u;    seg_row0 = global_row;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = xq_a16;
    } else if (global_row < 3456u) {
        wrow_base = 3072u; seg_row0 = global_row - 3072u; seg_nrows = 384u;  X_sel = x_q; Y_sel = out_r;    x_a16 = xq_a16;
    } else if (global_row < 6528u) {
        wrow_base = 3456u; seg_row0 = global_row - 3456u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = xq_a16;
    } else if (global_row < 6552u) {
        wrow_base = 6528u; seg_row0 = global_row - 6528u; seg_nrows = 24u;   X_sel = x_q; Y_sel = out_sink; x_a16 = xq_a16;
    } else if (global_row < 7576u) {
        wrow_base = 6552u; seg_row0 = global_row - 6552u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = xk_a16;
    } else if (global_row < 8600u) {
        wrow_base = 7576u; seg_row0 = global_row - 7576u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = xv_a16;
    } else if (global_row < 8632u) {
        wrow_base = 8600u; seg_row0 = global_row - 8600u; seg_nrows = 32u;   X_sel = x_k; Y_sel = out_kt;   x_a16 = xk_a16;
    } else {
        wrow_base = 8632u; seg_row0 = global_row - 8632u; seg_nrows = 32u;   X_sel = x_v; Y_sel = out_vt;   x_a16 = xv_a16;
    }
}

#define DEFINE_INPROJ_UNIFIED_BF16_P12(NAME, MB, IS_P12)                                         \
kernel void NAME(device const uchar*  w_bytes  [[buffer(0)]],                                    \
                 device const uint*   p12_aux  [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_r    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_sink [[buffer(8)]],                                    \
                 device ushort*       out_k    [[buffer(9)]],                                    \
                 device ushort*       out_v    [[buffer(10)]],                                   \
                 device ushort*       out_kt   [[buffer(11)]],                                   \
                 device ushort*       out_vt   [[buffer(12)]],                                   \
                 constant InProjParams& p      [[buffer(13)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = (tg.x * 4u + sg) * 2u;                                               \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;                              \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint wrow_base, seg_row0, seg_nrows;                                                         \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,          \
                           out_k, out_v, out_kt, out_vt, p.flags,                                \
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);                 \
    float totals[2 * (MB)];                                                                      \
    dense_rows32_bf16_p12<MB, IS_P12>(                                                           \
        w_bytes, p12_aux, p.total_out_rows, wrow_base, seg_row0, seg_nrows,                      \
        X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                                       \
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (seg_row0 + q < seg_nrows) {                                                      \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * seg_nrows + seg_row0 + q] = f2bf(totals[q * (MB) + m]);\
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_bf16_m1, 1, false)
DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_bf16_m4, 4, false)
DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_bf16_m8, 8, false)
DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_p12_m1,  1, true)
DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_p12_m4,  4, true)
DEFINE_INPROJ_UNIFIED_BF16_P12(ink_inproj_unified_p12_m8,  8, true)

#define DEFINE_INPROJ_UNIFIED_FP8(NAME, MB)                                                      \
kernel void NAME(device const uchar*  w_fp8    [[buffer(0)]],                                    \
                 device const float*  scales   [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_r    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_sink [[buffer(8)]],                                    \
                 device ushort*       out_k    [[buffer(9)]],                                    \
                 device ushort*       out_v    [[buffer(10)]],                                   \
                 device ushort*       out_kt   [[buffer(11)]],                                   \
                 device ushort*       out_vt   [[buffer(12)]],                                   \
                 constant InProjParams& p      [[buffer(13)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = (tg.x * 4u + sg) * 2u;                                               \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;                              \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint wrow_base, seg_row0, seg_nrows;                                                         \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,          \
                           out_k, out_v, out_kt, out_vt, p.flags,                                \
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);                 \
    float totals[2 * (MB)];                                                                      \
    dense_rows32_fp8<MB>(w_fp8, scales, true, wrow_base, seg_row0, seg_nrows,                    \
                         X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                      \
                         x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);     \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (seg_row0 + q < seg_nrows) {                                                      \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * seg_nrows + seg_row0 + q] = f2bf(totals[q * (MB) + m]);\
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_UNIFIED_FP8(ink_inproj_unified_fp8_m1, 1)
DEFINE_INPROJ_UNIFIED_FP8(ink_inproj_unified_fp8_m4, 4)
DEFINE_INPROJ_UNIFIED_FP8(ink_inproj_unified_fp8_m8, 8)

// ============================================================================
// 3. Tier 2a/2b Split `in_proj_main` (`[8192, 2304]`: q(3072)|gate(3072)|k(1024)|v(1024))
//    + `kv_taps` (`[64, 2304]`: k_taps(32)|v_taps(32))
// ============================================================================
inline void map_main_inproj_row(uint global_row,
                                device const ushort* x_q,
                                device const ushort* x_k,
                                device const ushort* x_v,
                                device ushort* out_q,
                                device ushort* out_gate,
                                device ushort* out_k,
                                device ushort* out_v,
                                uint flags,
                                thread uint& sub_idx,
                                thread uint& wrow_base,
                                thread uint& seg_row0,
                                thread uint& seg_nrows,
                                thread device const ushort*& X_sel,
                                thread device ushort*& Y_sel,
                                thread bool& x_a16) {
    if (global_row < 3072u) {
        sub_idx = 0u; wrow_base = 0u;    seg_row0 = global_row;         seg_nrows = 3072u; X_sel = x_q; Y_sel = out_q;    x_a16 = (flags & 2u) != 0u;
    } else if (global_row < 6144u) {
        sub_idx = 1u; wrow_base = 3072u; seg_row0 = global_row - 3072u; seg_nrows = 3072u; X_sel = x_q; Y_sel = out_gate; x_a16 = (flags & 2u) != 0u;
    } else if (global_row < 7168u) {
        sub_idx = 2u; wrow_base = 6144u; seg_row0 = global_row - 6144u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k;    x_a16 = (flags & 4u) != 0u;
    } else {
        sub_idx = 3u; wrow_base = 7168u; seg_row0 = global_row - 7168u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v;    x_a16 = (flags & 8u) != 0u;
    }
}

#define DEFINE_INPROJ_MAIN_FP8_H(NAME, MB, HOIST)                                                \
kernel void NAME(device const uchar*  w_fp8    [[buffer(0)]],                                    \
                 device const float*  scales   [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_gate [[buffer(6)]],                                    \
                 device ushort*       out_k    [[buffer(7)]],                                    \
                 device ushort*       out_v    [[buffer(8)]],                                    \
                 constant InProjParams& p      [[buffer(9)]],                                    \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = (tg.x * 4u + sg) * 2u;                                               \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= 8192u || m0 >= p.num_rows) return;                                         \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint sub_idx, wrow_base, seg_row0, seg_nrows;                                                \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_main_inproj_row(global_row, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,       \
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);           \
    float totals[2 * (MB)];                                                                      \
    dense_rows32_fp8<MB, HOIST>(w_fp8, scales, true, wrow_base, seg_row0, seg_nrows,             \
                                X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,               \
                                x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals); \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (seg_row0 + q < seg_nrows) {                                                      \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * seg_nrows + seg_row0 + q] = f2bf(totals[q * (MB) + m]);\
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_MAIN_FP8_H(ink_inproj_main_fp8_m1,     1, true)
DEFINE_INPROJ_MAIN_FP8_H(ink_inproj_main_fp8_m4,     4, true)
DEFINE_INPROJ_MAIN_FP8_H(ink_inproj_main_fp8_m8,     8, true)
DEFINE_INPROJ_MAIN_FP8_H(ink_inproj_main_fp8_m8_leg, 8, false)

template <int MB, bool HOIST = true>
inline void inproj_main_nvfp4_impl(device const uchar*  w_nv,
                                   device const uchar*  s_e4m3,
                                   device const float*  amax_b,
                                   device const ushort* x_q,
                                   device const ushort* x_k,
                                   device const ushort* x_v,
                                   device ushort*       out_q,
                                   device ushort*       out_gate,
                                   device ushort*       out_k,
                                   device ushort*       out_v,
                                   threadgroup uint4*   s_x,
                                   constant InProjParams& p,
                                   uint2 tg,
                                   uint  tid,
                                   uint  sg,
                                   uint  lane) {
    constexpr uint LG      = 8u;
    constexpr uint P_ROWS  = (HOIST && MB > 1) ? 2u : 1u;
    constexpr uint ROWS_TG = 16u * P_ROWS;
    const uint K   = p.in_cols;
    const uint gr  = tg.x * ROWS_TG + (sg * 4u + (lane / LG)) * P_ROWS;
    const uint li  = lane % LG;
    const uint m0  = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint rows = min(uint(MB), p.num_rows - m0);

    // All 4 segments (`3072 | 3072 | 1024 | 1024`) are multiples of 1024 -> every 32-row TG has uniform X_sel/Y_sel!
    const uint gr_cl = min(gr, 8191u);
    uint sub_idx, wrow_base, seg_row0, seg_nrows;
    device const ushort* X_sel;
    device ushort* Y_sel;
    bool x_a16;
    map_main_inproj_row(gr_cl, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);
    if constexpr (P_ROWS == 2u) {
        uint t_s, t_wb, t_r0, t_nr;
        device ushort* t_y;
        map_main_inproj_row(min(tg.x * ROWS_TG, 8191u), x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,
                            t_s, t_wb, t_r0, t_nr, X_sel, t_y, x_a16);
    }

    const bool w_a16     = (p.flags & 16u) != 0u;
    const uint amax_mode = (p.flags >> 5) & 3u;
    const uint ai0 = (amax_mode == 2u) ? gr_cl : ((amax_mode == 1u) ? sub_idx : 0u);
    const float gs0 = nv_global_scale(amax_b[ai0], p.outer_denom) * NV_FOLD;
    const uint gr1  = gr + 1u;
    const bool has1 = (P_ROWS == 2u) && (gr1 < 8192u);
    const uint gr1_cl = min(gr1, 8191u);
    const uint ai1  = (amax_mode == 2u) ? gr1_cl : ((amax_mode == 1u) ? sub_idx : 0u);
    const float gs1 = has1 ? (nv_global_scale(amax_b[ai1], p.outer_denom) * NV_FOLD) : 0.0f;

    device const uchar* wr0 = w_nv   + ulong(gr_cl)  * (K / 2u);
    device const uchar* br0 = s_e4m3 + ulong(gr_cl)  * (K / 16u);
    device const uchar* wr1 = w_nv   + ulong(gr1_cl) * (K / 2u);
    device const uchar* br1 = s_e4m3 + ulong(gr1_cl) * (K / 16u);

    float acc[MB];
    float acc1[(P_ROWS == 2u) ? MB : 1];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
    if constexpr (P_ROWS == 2u) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc1[m] = 0.0f;
    }

    const uint nc32   = K / 32u;
    const bool wa     = w_a16 && ((K & 31u) == 0u);
    const bool s_even = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);

    if constexpr (HOIST && MB > 1) {
        constexpr uint STEP_C = (MB <= 4) ? 16u : 8u;
        constexpr uint SHIFT  = (MB <= 4) ? 6u  : 5u;
        constexpr uint MASK   = (1u << SHIFT) - 1u;
        constexpr uint ROW_STRIDE = 1u << SHIFT;
        for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
            const uint blk_c  = min(STEP_C, nc32 - c0);
            const uint blk_u4 = blk_c * 4u;
            const uint tot_s  = rows * ROW_STRIDE;
            for (uint idx = tid; idx < tot_s; idx += 128u) {
                const uint m   = idx >> SHIFT;
                const uint u4i = idx & MASK;
                if (u4i < blk_u4) {
                    s_x[idx] = bf_load8(X_sel + ulong(m0 + m) * K + (c0 * 4u + u4i) * 8u, x_a16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gr < 8192u) {
                for (uint c_loc = li; c_loc < blk_c; c_loc += LG) {
                    const uint c = c0 + c_loc;
                    device const uchar* wp0 = wr0 + ulong(c) * 16ul;
                    device const uchar* wp1 = wr1 + ulong(c) * 16ul;
                    uint4 w4_0, w4_1 = uint4(0u);
                    if (wa) {
                        w4_0 = *(device const uint4*)wp0;
                        if (has1) w4_1 = *(device const uint4*)wp1;
                    } else {
                        const uint2 a0 = uint2(*(device const packed_uint2*)wp0);
                        const uint2 b0 = uint2(*(device const packed_uint2*)(wp0 + 8u));
                        w4_0 = uint4(a0.x, a0.y, b0.x, b0.y);
                        if (has1) {
                            const uint2 a1 = uint2(*(device const packed_uint2*)wp1);
                            const uint2 b1 = uint2(*(device const packed_uint2*)(wp1 + 8u));
                            w4_1 = uint4(a1.x, a1.y, b1.x, b1.y);
                        }
                    }
                    const ushort s16_0 = s_even ? *(device const ushort*)(br0 + 2u * c)
                                                : (ushort(br0[2u * c]) | (ushort(br0[2u * c + 1u]) << 8));
                    const float sb0_0 = nv_e4m3_scale(s16_0 & 0xFFu);
                    const float sb1_0 = nv_e4m3_scale(s16_0 >> 8);
                    float sb0_1 = 0.0f, sb1_1 = 0.0f;
                    if (has1) {
                        const ushort s16_1 = s_even ? *(device const ushort*)(br1 + 2u * c)
                                                    : (ushort(br1[2u * c]) | (ushort(br1[2u * c + 1u]) << 8));
                        sb0_1 = nv_e4m3_scale(s16_1 & 0xFFu);
                        sb1_1 = nv_e4m3_scale(s16_1 >> 8);
                    }

                    half4 ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                    nv_dense_unpack8_h4(w4_0.x, ha0, ha1); nv_dense_unpack8_h4(w4_0.y, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w4_1.x, hb0, hb1); nv_dense_unpack8_h4(w4_1.y, hb2, hb3); }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_x + uint(m) * ROW_STRIDE + 4u * c_loc;
                            const uint4 x0 = xp[0], x1 = xp[1];
                            const float4 f0 = float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                            const float4 f1 = float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                            const float4 f2 = float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                            const float4 f3 = float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
                            acc[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb0_0, f0, f1, f2, f3, acc[m]);
                            if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb0_1, f0, f1, f2, f3, acc1[m]);
                        }
                    }

                    nv_dense_unpack8_h4(w4_0.z, ha0, ha1); nv_dense_unpack8_h4(w4_0.w, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w4_1.z, hb0, hb1); nv_dense_unpack8_h4(w4_1.w, hb2, hb3); }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_x + uint(m) * ROW_STRIDE + 4u * c_loc;
                            const uint4 x2 = xp[2], x3 = xp[3];
                            const float4 f0 = float4(bf_lo(x2.x), bf_hi(x2.x), bf_lo(x2.y), bf_hi(x2.y));
                            const float4 f1 = float4(bf_lo(x2.z), bf_hi(x2.z), bf_lo(x2.w), bf_hi(x2.w));
                            const float4 f2 = float4(bf_lo(x3.x), bf_hi(x3.x), bf_lo(x3.y), bf_hi(x3.y));
                            const float4 f3 = float4(bf_lo(x3.z), bf_hi(x3.z), bf_lo(x3.w), bf_hi(x3.w));
                            acc[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb1_0, f0, f1, f2, f3, acc[m]);
                            if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb1_1, f0, f1, f2, f3, acc1[m]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (gr >= 8192u) return;
        for (uint c = li; c < nc32; c += LG) {
            device const uchar* wp = wr0 + ulong(c) * 16ul;
            uint4 w4;
            if (wa) {
                w4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                w4 = uint4(a.x, a.y, b.x, b.y);
            }
            const ushort s16 = s_even ? *(device const ushort*)(br0 + 2u * c)
                                      : (ushort(br0[2u * c]) | (ushort(br0[2u * c + 1u]) << 8));
            const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
            const float sb1 = nv_e4m3_scale(s16 >> 8);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < rows) {
                    device const ushort* xm = X_sel + ulong(m0 + uint(m)) * K + c * 32u;
                    const uint4 x0 = bf_load8(xm +  0u, x_a16);
                    const uint4 x1 = bf_load8(xm +  8u, x_a16);
                    const uint4 x2 = bf_load8(xm + 16u, x_a16);
                    const uint4 x3 = bf_load8(xm + 24u, x_a16);
                    acc[m] = nv_dense_dot16_u2(w4.xy, sb0, x0, x1, acc[m]);
                    acc[m] = nv_dense_dot16_u2(w4.zw, sb1, x2, x3, acc[m]);
                }
            }
        }
    }

    if (gr >= 8192u) return;
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < rows) {
            float s = acc[m];
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 4);
            if (li == 0u && seg_row0 < seg_nrows) {
                Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0] = f2bf(s * gs0);
            }
            if constexpr (P_ROWS == 2u) {
                if (has1) {
                    float s1 = acc1[m];
                    s1 += simd_shuffle_xor(s1, 1);
                    s1 += simd_shuffle_xor(s1, 2);
                    s1 += simd_shuffle_xor(s1, 4);
                    if (li == 0u && (seg_row0 + 1u) < seg_nrows) {
                        Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0 + 1u] = f2bf(s1 * gs1);
                    }
                }
            }
        }
    }
}

#define DEFINE_INPROJ_MAIN_NVFP4_H(NAME, MB, HOIST)                                              \
kernel void NAME(device const uchar*  w_nv     [[buffer(0)]],                                    \
                 device const uchar*  s_e4m3   [[buffer(1)]],                                    \
                 device const float*  amax_b   [[buffer(2)]],                                    \
                 device const ushort* x_q      [[buffer(3)]],                                    \
                 device const ushort* x_k      [[buffer(4)]],                                    \
                 device const ushort* x_v      [[buffer(5)]],                                    \
                 device ushort*       out_q    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_k    [[buffer(8)]],                                    \
                 device ushort*       out_v    [[buffer(9)]],                                    \
                 constant InProjParams& p      [[buffer(10)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_x[((HOIST) && (MB) > 1) ? 256u : 1u];                                    \
    inproj_main_nvfp4_impl<MB, HOIST>(w_nv, s_e4m3, amax_b, x_q, x_k, x_v,                       \
                                      out_q, out_gate, out_k, out_v, s_x, p, tg, tid, sg, lane); \
}

DEFINE_INPROJ_MAIN_NVFP4_H(ink_inproj_main_nvfp4_m1,     1, true)
DEFINE_INPROJ_MAIN_NVFP4_H(ink_inproj_main_nvfp4_m4,     4, true)
DEFINE_INPROJ_MAIN_NVFP4_H(ink_inproj_main_nvfp4_m8,     8, true)
DEFINE_INPROJ_MAIN_NVFP4_H(ink_inproj_main_nvfp4_m8_leg, 8, false)

// Split `kv_taps` (`[64, 2304]`: rows 0..31 read x_k -> out_kt, rows 32..63 read x_v -> out_vt)
#define DEFINE_KV_TAPS_BF16_P12(NAME, MB, IS_P12)                                                \
kernel void NAME(device const uchar*  w_bytes [[buffer(0)]],                                     \
                 device const uint*   p12_aux [[buffer(1)]],                                     \
                 device const ushort* x_k     [[buffer(2)]],                                     \
                 device const ushort* x_v     [[buffer(3)]],                                     \
                 device ushort*       out_kt  [[buffer(4)]],                                     \
                 device ushort*       out_vt  [[buffer(5)]],                                     \
                 constant InProjParams& p     [[buffer(6)]],                                     \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = (tg.x * 4u + sg) * 2u;                                               \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= 64u || m0 >= p.num_rows) return;                                           \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    const bool second  = (global_row >= 32u);                                                    \
    const uint wbase   = second ? 32u : 0u;                                                      \
    const uint srow    = second ? (global_row - 32u) : global_row;                               \
    device const ushort* X_sel = second ? x_v : x_k;                                             \
    device ushort*       Y_sel = second ? out_vt : out_kt;                                       \
    const bool x_a16   = second ? ((p.flags & 8u) != 0u) : ((p.flags & 4u) != 0u);               \
    float totals[2 * (MB)];                                                                      \
    dense_rows32_bf16_p12<MB, IS_P12>(                                                           \
        w_bytes, p12_aux, 64u, wbase, srow, 32u,                                                 \
        X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                                       \
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (srow + q < 32u) {                                                                \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * 32ul + srow + q] = f2bf(totals[q * (MB) + m]);         \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_KV_TAPS_BF16_P12(ink_kv_taps_bf16_m1, 1, false)
DEFINE_KV_TAPS_BF16_P12(ink_kv_taps_bf16_m8, 8, false)
DEFINE_KV_TAPS_BF16_P12(ink_kv_taps_p12_m1,  1, true)
DEFINE_KV_TAPS_BF16_P12(ink_kv_taps_p12_m8,  8, true)

#define DEFINE_KV_TAPS_FP8(NAME, MB)                                                             \
kernel void NAME(device const uchar*  w_fp8   [[buffer(0)]],                                     \
                 device const float*  scales  [[buffer(1)]],                                     \
                 device const ushort* x_k     [[buffer(2)]],                                     \
                 device const ushort* x_v     [[buffer(3)]],                                     \
                 device ushort*       out_kt  [[buffer(4)]],                                     \
                 device ushort*       out_vt  [[buffer(5)]],                                     \
                 constant InProjParams& p     [[buffer(6)]],                                     \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = (tg.x * 4u + sg) * 2u;                                               \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= 64u || m0 >= p.num_rows) return;                                           \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    const bool second  = (global_row >= 32u);                                                    \
    const uint wbase   = second ? 32u : 0u;                                                      \
    const uint srow    = second ? (global_row - 32u) : global_row;                               \
    device const ushort* X_sel = second ? x_v : x_k;                                             \
    device ushort*       Y_sel = second ? out_vt : out_kt;                                       \
    const bool x_a16   = second ? ((p.flags & 8u) != 0u) : ((p.flags & 4u) != 0u);               \
    float totals[2 * (MB)];                                                                      \
    dense_rows32_fp8<MB>(w_fp8, scales, true, wbase, srow, 32u,                                  \
                         X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                      \
                         x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);     \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (srow + q < 32u) {                                                                \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * 32ul + srow + q] = f2bf(totals[q * (MB) + m]);         \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_KV_TAPS_FP8(ink_kv_taps_fp8_m1, 1)
DEFINE_KV_TAPS_FP8(ink_kv_taps_fp8_m8, 8)

// ============================================================================
// 4. Barrier-Free `lm_head` & `HeadScreen` Stage-3a `LogitsGather` (F32 Out)
//    4 simdgroups (128 threads) per TG, P = 2 rows per simdgroup (8 rows/TG).
//    When `p.cand_cap > 0` (R==1), `1 <= cnt[0] <= cand_cap` gathers ONLY candidate rows
//    using the EXACT SAME instructions as `lm_head_full` -> 0-bit difference by construction!
// ============================================================================
template <int MB, bool IS_P12>
inline void lm_head_bf16_p12_impl(device const uchar*  w_bytes,
                                  device const uint*   p12_aux,
                                  device const ushort* X,
                                  device float*        Y,
                                  device const int*    cand,
                                  device const int*    cnt,
                                  threadgroup uint4*   s_x,
                                  constant DenseGemvParams& p,
                                  uint2 tg,
                                  uint  tid,
                                  uint  sg,
                                  uint  lane) {
    constexpr int P = 2;
    const uint k8   = p.in_cols / 8u;
    const uint row0 = (tg.x * 4u + sg) * uint(P);
    const uint m0   = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint m_valid = min(uint(MB), p.num_rows - m0);

    uint lim = p.out_rows;
    int  ind = 0;
    if constexpr (MB == 1) {
        if (p.cand_cap > 0u) {
            const int ct = cnt[0];
            if (ct >= 1 && uint(ct) <= p.cand_cap) {
                if (row0 >= uint(ct)) return;
                lim = uint(ct);
                ind = ct;
            }
        }
        if (row0 >= lim) return;
    }

    const bool x_a16 = (p.flags & 2u) != 0u;
    const bool w_a16 = (p.flags & 4u) != 0u;

    P12Row pr[P];
    device const ushort* wr_bf16[P];
    for (int q = 0; q < P; ++q) {
        const uint r = (ind > 0) ? uint(cand[min(row0 + uint(q), uint(ind) - 1u)])
                                 : min(row0 + uint(q), p.out_rows - 1u);
        if constexpr (IS_P12) {
            pr[q] = p12_row(w_bytes, p12_aux, p.out_rows, r, k8);
        } else {
            wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(r) * p.in_cols;
        }
    }

    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        constexpr uint U     = 4u;
        constexpr uint BLOCK = 32u * U;
        const uint nblk      = k8 / BLOCK;
        uint i = lane;
        for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
            uint4 xv[U];
            _Pragma("clang loop unroll(full)")
            for (uint u = 0u; u < U; ++u) xv[u] = bf_load8(X + (i + 32u * u) * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                _Pragma("clang loop unroll(full)")
                for (uint u = 0u; u < U; ++u) {
                    const uint4 wv = IS_P12 ? p12_load_chunk(pr[q], i + 32u * u)
                                            : bf_load8(wr_bf16[q] + (i + 32u * u) * 8u, w_a16);
                    acc[q][0] += bf_dot8(wv, xv[u]);
                }
            }
        }
        for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
            const uint4 xv = bf_load8(X + i * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const uint4 wv = IS_P12 ? p12_load_chunk(pr[q], i)
                                        : bf_load8(wr_bf16[q] + i * 8u, w_a16);
                acc[q][0] += bf_dot8(wv, xv);
            }
        }
    } else {
        // Multi-row verify/batch path (`MB=8, P=4` = 16 vocab rows/TG in 4 KiB `s_x[256]`, or `MB=16, P=2` in 8 KiB `s_x[512]`):
        // Streams 691 MB `unembed` ONCE across all 1..16 rows with 100% 32-lane utilization and 0 bit diffs vs R=1!
        const uint total_u4 = m_valid * 32u;
        for (uint i0 = 0u; i0 < k8; i0 += 32u) {
            for (uint idx = tid; idx < total_u4; idx += 128u) {
                const uint m = idx >> 5;
                const uint c = i0 + (idx & 31u);
                s_x[idx] = (c < k8) ? bf_load8(X + ulong(m0 + m) * p.in_cols + c * 8u, x_a16) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint i = i0 + lane;
            if (i < k8 && row0 < lim) {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) {
                    const uint4 wv = IS_P12 ? p12_load_chunk(pr[q], i)
                                            : bf_load8(wr_bf16[q] + i * 8u, w_a16);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            acc[q][m] += bf_dot8(wv, s_x[uint(m) * 32u + lane]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row0 >= lim) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = simd_sum(acc[q][m]);
                if (lane == 0u && (row0 + uint(q)) < lim) {
                    Y[ulong(m0 + uint(m)) * p.out_rows + row0 + uint(q)] = s;
                }
            }
        }
    }
}

#define DEFINE_LM_HEAD_BF16_P12(NAME, MB, IS_P12)                                                \
kernel void NAME(device const uchar*       w_bytes [[buffer(0)]],                                \
                 device const uint*        p12_aux [[buffer(1)]],                                \
                 device const ushort*      X       [[buffer(2)]],                                \
                 device float*             Y       [[buffer(3)]],                                \
                 device const int*         cand    [[buffer(4)]],                                \
                 device const int*         cnt     [[buffer(5)]],                                \
                 constant DenseGemvParams& p       [[buffer(6)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_x[((MB) == 1) ? 1u : (uint(MB) * 32u)];                                  \
    lm_head_bf16_p12_impl<MB, IS_P12>(w_bytes, p12_aux, X, Y, cand, cnt, s_x, p, tg, tid, sg, lane); \
}

DEFINE_LM_HEAD_BF16_P12(lm_head_bf16_m1,  1,  false)
DEFINE_LM_HEAD_BF16_P12(lm_head_bf16_m8,  8,  false)
DEFINE_LM_HEAD_BF16_P12(lm_head_bf16_m16, 16, false)
DEFINE_LM_HEAD_BF16_P12(lm_head_p12_m1,   1,  true)
DEFINE_LM_HEAD_BF16_P12(lm_head_p12_m8,   8,  true)
DEFINE_LM_HEAD_BF16_P12(lm_head_p12_m16,  16, true)

// Per-row FP8 `lm_head` & `LogitsGather` (4 SGs/TG, P = 2 rows/SG, TG-staged `s_x` on `MB > 1`)
template <int MB>
inline void lm_head_fp8_impl(device const uchar*  w_fp8,
                             device const float*  scales,
                             device const ushort* X,
                             device float*        Y,
                             device const int*    cand,
                             device const int*    cnt,
                             threadgroup uint4*   s_x,
                             constant DenseGemvParams& p,
                             uint2 tg,
                             uint  tid,
                             uint  sg,
                             uint  lane) {
    constexpr int P = 2;
    const uint k8   = p.in_cols / 8u;
    const uint row0 = (tg.x * 4u + sg) * uint(P);
    const uint m0   = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint m_valid = min(uint(MB), p.num_rows - m0);

    uint lim = p.out_rows;
    int  ind = 0;
    if constexpr (MB == 1) {
        if (p.cand_cap > 0u) {
            const int ct = cnt[0];
            if (ct >= 1 && uint(ct) <= p.cand_cap) {
                if (row0 >= uint(ct)) return;
                lim = uint(ct);
                ind = ct;
            }
        }
        if (row0 >= lim) return;
    }

    const bool x_a16         = (p.flags & 2u) != 0u;
    const bool w_a16         = (p.flags & 4u) != 0u;
    const bool scale_per_row = (p.flags & 32u) != 0u;

    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint r = (ind > 0) ? uint(cand[min(row0 + uint(q), uint(ind) - 1u)])
                                 : min(row0 + uint(q), p.out_rows - 1u);
        wr[q]    = w_fp8 + ulong(r) * p.in_cols;
        sc[q]    = scales[scale_per_row ? r : 0u] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    if constexpr (MB == 1) {
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 xv = bf_load8(X + ulong(m0) * p.in_cols + i * 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + i * 8u;
                const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                acc[q][0] += fp8_dot8_fast(wv, xv, nan_m[q]);
            }
        }
    } else {
        const uint total_u4 = m_valid * 32u;
        for (uint i0 = 0u; i0 < k8; i0 += 32u) {
            for (uint idx = tid; idx < total_u4; idx += 128u) {
                const uint m = idx >> 5;
                const uint c = i0 + (idx & 31u);
                s_x[idx] = (c < k8) ? bf_load8(X + ulong(m0 + m) * p.in_cols + c * 8u, x_a16) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint i = i0 + lane;
            if (i < k8 && row0 < lim) {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) {
                    device const uchar* wp = wr[q] + i * 8u;
                    const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            acc[q][m] += fp8_dot8_fast(wv, s_x[uint(m) * 32u + lane], nan_m[q]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row0 >= lim) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint any_nan = simd_max(nan_m[q] & 0x80808080u);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc[q][m]) * sc[q]);
                if (lane == 0u && (row0 + uint(q)) < lim) {
                    Y[ulong(m0 + uint(m)) * p.out_rows + row0 + uint(q)] = s;
                }
            }
        }
    }
}

#define DEFINE_LM_HEAD_FP8(NAME, MB)                                                             \
kernel void NAME(device const uchar*       w_fp8  [[buffer(0)]],                                 \
                 device const float*       scales [[buffer(1)]],                                 \
                 device const ushort*      X      [[buffer(2)]],                                 \
                 device float*             Y      [[buffer(3)]],                                 \
                 device const int*         cand   [[buffer(4)]],                                 \
                 device const int*         cnt    [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_x[((MB) == 1) ? 1u : (uint(MB) * 32u)];                                  \
    lm_head_fp8_impl<MB>(w_fp8, scales, X, Y, cand, cnt, s_x, p, tg, tid, sg, lane);             \
}

DEFINE_LM_HEAD_FP8(lm_head_fp8_m1,  1)
DEFINE_LM_HEAD_FP8(lm_head_fp8_m8,  8)
DEFINE_LM_HEAD_FP8(lm_head_fp8_m16, 16)

// NVFP4 `lm_head` & `LogitsGather` (4 SGs/TG, P = 2 rows/SG, TG-staged `s_x` on `MB > 1`)
template <int MB>
inline void lm_head_nvfp4_impl(device const uchar*  w_nv,
                               device const uchar*  s_e4m3,
                               device const float*  amax_b,
                               device const ushort* X,
                               device float*        Y,
                               device const int*    cand,
                               device const int*    cnt,
                               threadgroup uint4*   s_x,
                               constant DenseGemvParams& p,
                               uint2 tg,
                               uint  tid,
                               uint  sg,
                               uint  lane) {
    constexpr int P = 2;
    const uint K    = p.in_cols;
    const uint row0 = (tg.x * 4u + sg) * uint(P);
    const uint m0   = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint m_valid = min(uint(MB), p.num_rows - m0);

    uint lim = p.out_rows;
    int  ind = 0;
    if constexpr (MB == 1) {
        if (p.cand_cap > 0u) {
            const int ct = cnt[0];
            if (ct >= 1 && uint(ct) <= p.cand_cap) {
                if (row0 >= uint(ct)) return;
                lim = uint(ct);
                ind = ct;
            }
        }
        if (row0 >= lim) return;
    }

    const bool x_a16        = (p.flags & 2u) != 0u;
    const bool w_a16        = (p.flags & 4u) != 0u;
    const bool amax_per_row = (p.flags & 16u) != 0u;

    device const uchar* wr[P];
    device const uchar* br[P];
    float gs[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint r = (ind > 0) ? uint(cand[min(row0 + uint(q), uint(ind) - 1u)])
                                 : min(row0 + uint(q), p.out_rows - 1u);
        wr[q] = w_nv   + ulong(r) * (K / 2u);
        br[q] = s_e4m3 + ulong(r) * (K / 16u);
        gs[q] = nv_global_scale(amax_b[amax_per_row ? r : 0u], p.outer_denom) * NV_FOLD;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    const uint nblk = K / 16u;
    if constexpr (MB == 1) {
        for (uint u = lane; u < nblk; u += 32u) {
            const uint4 x0 = bf_load8(X + ulong(m0) * K + u * 16u,      x_a16);
            const uint4 x1 = bf_load8(X + ulong(m0) * K + u * 16u + 8u, x_a16);
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                device const uchar* wp = wr[q] + ulong(u) * 8ul;
                const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                acc[q][0] = nv_dense_dot16_u2(wv, nv_e4m3_scale(br[q][u]), x0, x1, acc[q][0]);
            }
        }
    } else {
        const uint total_u4 = m_valid * 64u;
        for (uint u0 = 0u; u0 < nblk; u0 += 32u) {
            for (uint idx = tid; idx < total_u4; idx += 128u) {
                const uint m = idx >> 6;
                const uint c = u0 * 2u + (idx & 63u);
                s_x[idx] = (c * 8u < K) ? bf_load8(X + ulong(m0 + m) * K + c * 8u, x_a16) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint u = u0 + lane;
            if (u < nblk && row0 < lim) {
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) {
                    device const uchar* wp = wr[q] + ulong(u) * 8ul;
                    const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
                    const float sb = nv_e4m3_scale(br[q][u]);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            threadgroup const uint4* xp = s_x + uint(m) * 64u + lane * 2u;
                            acc[q][m] = nv_dense_dot16_u2(wv, sb, xp[0], xp[1], acc[q][m]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row0 >= lim) return;
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < m_valid) {
                const float s = simd_sum(acc[q][m]) * gs[q];
                if (lane == 0u && (row0 + uint(q)) < lim) {
                    Y[ulong(m0 + uint(m)) * p.out_rows + row0 + uint(q)] = s;
                }
            }
        }
    }
}

#define DEFINE_LM_HEAD_NVFP4(NAME, MB)                                                           \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device float*             Y      [[buffer(4)]],                                 \
                 device const int*         cand   [[buffer(5)]],                                 \
                 device const int*         cnt    [[buffer(6)]],                                 \
                 constant DenseGemvParams& p      [[buffer(7)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint4 s_x[((MB) == 1) ? 1u : (uint(MB) * 64u)];                                  \
    lm_head_nvfp4_impl<MB>(w_nv, s_e4m3, amax_b, X, Y, cand, cnt, s_x, p, tg, tid, sg, lane);    \
}

DEFINE_LM_HEAD_NVFP4(lm_head_nvfp4_m1,  1)
DEFINE_LM_HEAD_NVFP4(lm_head_nvfp4_m8,  8)
DEFINE_LM_HEAD_NVFP4(lm_head_nvfp4_m16, 16)

// ============================================================================
// 4b. Fused IEEE-Strict `HeadScreen` Stage 3a+3b (`LogitsGather` + `Argmax` in 1 Launch!)
//     Zero global atomics when `n_tgs == 1` (`1 <= cnt <= 8`, 99%+ of greedy steps!),
//     and self-resetting `ink_moe_rt_last` combine when `n_tgs > 1` (including full-V fallback)!
// ============================================================================
inline void hs_finish_argmax_epilogue(coherent(device) device uint* y_bits,
                                      device const int*             cand,
                                      device const int*             cnt,
                                      device atomic_uint*           ctr_u32,
                                      device int*                   out_token_id,
                                      device uint*                  out_max_logit,
                                      constant DenseGemvParams&     p,
                                      threadgroup uint*             s_last,
                                      threadgroup float             s_val[4],
                                      threadgroup uint              s_idx[4],
                                      uint row0, float y0, float y1,
                                      uint tid, uint sg, uint lane) {
    const int  ct    = cnt[0];
    const bool fast  = (ct >= 1) && (uint(ct) <= p.cand_cap);
    const uint neff  = fast ? uint(ct) : p.out_rows;
    const uint n_tgs = (neff + 7u) / 8u;

    if (n_tgs <= 1u) {
        if (lane == 0u && row0 < neff) {
            y_bits[row0] = as_type<uint>(y0);
            if (row0 + 1u < neff) y_bits[row0 + 1u] = as_type<uint>(y1);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
        if (lane == 0u && row0 < neff) {
            y_bits[row0] = as_type<uint>(y0);
            if (row0 + 1u < neff) y_bits[row0 + 1u] = as_type<uint>(y1);
        }
        if (!ink_moe_rt_last(ctr_u32, n_tgs, tid, s_last)) return;
    }

    float bv = 0.0f;
    uint  bi = 0xFFFFFFFFu;
    for (uint j = tid; j < neff; j += 128u) {
        const float x  = as_type<float>(y_bits[j]);
        const uint  id = fast ? uint(cand[j]) : j;
        if (ink_argmax_better(x, id, bv, bi)) {
            bv = x;
            bi = id;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = as_type<float>(simd_shuffle_xor(as_type<uint>(bv), off));
        const uint  oi = simd_shuffle_xor(bi, off);
        if (ink_argmax_better(ov, oi, bv, bi)) {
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
        for (uint j = 0u; j < 4u; ++j) {
            if (ink_argmax_better(s_val[j], s_idx[j], gm, gi)) {
                gm = s_val[j];
                gi = s_idx[j];
            }
        }
        if (gi == 0xFFFFFFFFu) {
            out_token_id[0] = fast ? cand[0] : 0;
            if ((p.flags & 64u) != 0u) out_max_logit[0] = (neff > 0u) ? y_bits[0] : 0x7FC00000u;
        } else {
            out_token_id[0] = int(gi);
            if ((p.flags & 64u) != 0u) out_max_logit[0] = as_type<uint>(gm);
        }
    }
}

template <bool IS_P12>
inline void hs_gather_bf16_p12_pair(device const uchar*       w_bytes,
                                    device const uint*        p12_aux,
                                    device const ushort*      X,
                                    device const int*         cand,
                                    device const int*         cnt,
                                    constant DenseGemvParams& p,
                                    uint row0, uint lane,
                                    thread float& out_y0, thread float& out_y1) {
    out_y0 = 0.0f;
    out_y1 = 0.0f;
    const int  ct   = cnt[0];
    const bool fast = (ct >= 1) && (uint(ct) <= p.cand_cap);
    const uint lim  = fast ? uint(ct) : p.out_rows;
    if (row0 >= lim) return;

    const uint k8    = p.in_cols / 8u;
    const bool x_a16 = (p.flags & 2u) != 0u;
    const bool w_a16 = (p.flags & 4u) != 0u;

    P12Row pr[2];
    device const ushort* wr_bf16[2];
    for (int q = 0; q < 2; ++q) {
        const uint r = fast ? uint(cand[min(row0 + uint(q), lim - 1u)])
                            : min(row0 + uint(q), p.out_rows - 1u);
        if constexpr (IS_P12) pr[q] = p12_row(w_bytes, p12_aux, p.out_rows, r, k8);
        else                  wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(r) * p.in_cols;
    }

    float a0 = 0.0f, a1 = 0.0f;
    constexpr uint U = 4u, BLOCK = 32u * U;
    const uint nblk = k8 / BLOCK;
    uint i = lane;
    for (uint b = 0u; b < nblk; ++b, i += BLOCK) {
        uint4 xv[U];
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) xv[u] = bf_load8(X + (i + 32u * u) * 8u, x_a16);
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < U; ++u) {
            const uint4 w0 = IS_P12 ? p12_load_chunk(pr[0], i + 32u * u) : bf_load8(wr_bf16[0] + (i + 32u * u) * 8u, w_a16);
            const uint4 w1 = IS_P12 ? p12_load_chunk(pr[1], i + 32u * u) : bf_load8(wr_bf16[1] + (i + 32u * u) * 8u, w_a16);
            a0 += bf_dot8(w0, xv[u]);
            a1 += bf_dot8(w1, xv[u]);
        }
    }
    for (i = nblk * BLOCK + lane; i < k8; i += 32u) {
        const uint4 xv = bf_load8(X + i * 8u, x_a16);
        const uint4 w0 = IS_P12 ? p12_load_chunk(pr[0], i) : bf_load8(wr_bf16[0] + i * 8u, w_a16);
        const uint4 w1 = IS_P12 ? p12_load_chunk(pr[1], i) : bf_load8(wr_bf16[1] + i * 8u, w_a16);
        a0 += bf_dot8(w0, xv);
        a1 += bf_dot8(w1, xv);
    }
    out_y0 = simd_sum(a0);
    out_y1 = simd_sum(a1);
}

#define DEFINE_HS_GATHER_ARGMAX_BF16_P12(NAME, IS_P12)                                           \
kernel void NAME(device const uchar*           w_bytes       [[buffer(0)]],                      \
                 device const uint*            p12_aux       [[buffer(1)]],                      \
                 device const ushort*          X             [[buffer(2)]],                      \
                 coherent(device) device uint* y_bits        [[buffer(3)]],                      \
                 device const int*             cand          [[buffer(4)]],                      \
                 device const int*             cnt           [[buffer(5)]],                      \
                 device atomic_uint*           ctr_u32       [[buffer(6)]],                      \
                 device int*                   out_token_id  [[buffer(7)]],                      \
                 device uint*                  out_max_logit [[buffer(8)]],                      \
                 constant DenseGemvParams&     p             [[buffer(9)]],                      \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  tid  [[thread_index_in_threadgroup]],                                     \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    threadgroup uint  s_last;                                                                    \
    threadgroup float s_val[4];                                                                  \
    threadgroup uint  s_idx[4];                                                                  \
    const uint row0 = (tg.x * 4u + sg) * 2u;                                                     \
    float y0 = 0.0f, y1 = 0.0f;                                                                  \
    hs_gather_bf16_p12_pair<IS_P12>(w_bytes, p12_aux, X, cand, cnt, p, row0, lane, y0, y1);      \
    hs_finish_argmax_epilogue(y_bits, cand, cnt, ctr_u32, out_token_id, out_max_logit, p,        \
                              &s_last, s_val, s_idx, row0, y0, y1, tid, sg, lane);               \
}

DEFINE_HS_GATHER_ARGMAX_BF16_P12(head_screen_gather_argmax_bf16, false)
DEFINE_HS_GATHER_ARGMAX_BF16_P12(head_screen_gather_argmax_p12,  true)

kernel void head_screen_gather_argmax_fp8(device const uchar*           w_fp8         [[buffer(0)]],
                                          device const float*           scales        [[buffer(1)]],
                                          device const ushort*          X             [[buffer(2)]],
                                          coherent(device) device uint* y_bits        [[buffer(3)]],
                                          device const int*             cand          [[buffer(4)]],
                                          device const int*             cnt           [[buffer(5)]],
                                          device atomic_uint*           ctr_u32       [[buffer(6)]],
                                          device int*                   out_token_id  [[buffer(7)]],
                                          device uint*                  out_max_logit [[buffer(8)]],
                                          constant DenseGemvParams&     p             [[buffer(9)]],
                                          uint2 tg   [[threadgroup_position_in_grid]],
                                          uint  tid  [[thread_index_in_threadgroup]],
                                          uint  sg   [[simdgroup_index_in_threadgroup]],
                                          uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup float s_val[4];
    threadgroup uint  s_idx[4];
    const uint row0 = (tg.x * 4u + sg) * 2u;
    const int  ct   = cnt[0];
    const bool fast = (ct >= 1) && (uint(ct) <= p.cand_cap);
    const uint lim  = fast ? uint(ct) : p.out_rows;
    float y0 = 0.0f, y1 = 0.0f;
    if (row0 < lim) {
        const uint k8            = p.in_cols / 8u;
        const bool x_a16         = (p.flags & 2u) != 0u;
        const bool w_a16         = (p.flags & 4u) != 0u;
        const bool scale_per_row = (p.flags & 32u) != 0u;
        const uint r0 = fast ? uint(cand[min(row0 + 0u, lim - 1u)]) : min(row0 + 0u, p.out_rows - 1u);
        const uint r1 = fast ? uint(cand[min(row0 + 1u, lim - 1u)]) : min(row0 + 1u, p.out_rows - 1u);
        device const uchar* wr0 = w_fp8 + ulong(r0) * p.in_cols;
        device const uchar* wr1 = w_fp8 + ulong(r1) * p.in_cols;
        const float sc0 = scales[scale_per_row ? r0 : 0u] * 256.0f;
        const float sc1 = scales[scale_per_row ? r1 : 0u] * 256.0f;
        uint nm0 = 0u, nm1 = 0u;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 xv  = bf_load8(X + i * 8u, x_a16);
            const uint2 wv0 = w_a16 ? *(device const uint2*)(wr0 + i * 8u) : uint2(*(device const packed_uint2*)(wr0 + i * 8u));
            const uint2 wv1 = w_a16 ? *(device const uint2*)(wr1 + i * 8u) : uint2(*(device const packed_uint2*)(wr1 + i * 8u));
            a0 += fp8_dot8_fast(wv0, xv, nm0);
            a1 += fp8_dot8_fast(wv1, xv, nm1);
        }
        y0 = (simd_max(nm0 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a0) * sc0);
        y1 = (simd_max(nm1 & 0x80808080u) != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(a1) * sc1);
    }
    hs_finish_argmax_epilogue(y_bits, cand, cnt, ctr_u32, out_token_id, out_max_logit, p,
                              &s_last, s_val, s_idx, row0, y0, y1, tid, sg, lane);
}

kernel void head_screen_gather_argmax_nvfp4(device const uchar*           w_nv          [[buffer(0)]],
                                            device const uchar*           s_e4m3        [[buffer(1)]],
                                            device const float*           amax_b        [[buffer(2)]],
                                            device const ushort*          X             [[buffer(3)]],
                                            coherent(device) device uint* y_bits        [[buffer(4)]],
                                            device const int*             cand          [[buffer(5)]],
                                            device const int*             cnt           [[buffer(6)]],
                                            device atomic_uint*           ctr_u32       [[buffer(7)]],
                                            device int*                   out_token_id  [[buffer(8)]],
                                            device uint*                  out_max_logit [[buffer(9)]],
                                            constant DenseGemvParams&     p             [[buffer(10)]],
                                            uint2 tg   [[threadgroup_position_in_grid]],
                                            uint  tid  [[thread_index_in_threadgroup]],
                                            uint  sg   [[simdgroup_index_in_threadgroup]],
                                            uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup uint  s_last;
    threadgroup float s_val[4];
    threadgroup uint  s_idx[4];
    const uint row0 = (tg.x * 4u + sg) * 2u;
    const int  ct   = cnt[0];
    const bool fast = (ct >= 1) && (uint(ct) <= p.cand_cap);
    const uint lim  = fast ? uint(ct) : p.out_rows;
    float y0 = 0.0f, y1 = 0.0f;
    if (row0 < lim) {
        const uint K            = p.in_cols;
        const bool x_a16        = (p.flags & 2u) != 0u;
        const bool w_a16        = (p.flags & 4u) != 0u;
        const bool amax_per_row = (p.flags & 16u) != 0u;
        const uint r0 = fast ? uint(cand[min(row0 + 0u, lim - 1u)]) : min(row0 + 0u, p.out_rows - 1u);
        const uint r1 = fast ? uint(cand[min(row0 + 1u, lim - 1u)]) : min(row0 + 1u, p.out_rows - 1u);
        device const uchar* wr0 = w_nv   + ulong(r0) * (K / 2u);
        device const uchar* wr1 = w_nv   + ulong(r1) * (K / 2u);
        device const uchar* br0 = s_e4m3 + ulong(r0) * (K / 16u);
        device const uchar* br1 = s_e4m3 + ulong(r1) * (K / 16u);
        const float gs0 = nv_global_scale(amax_b[amax_per_row ? r0 : 0u], p.outer_denom) * NV_FOLD;
        const float gs1 = nv_global_scale(amax_b[amax_per_row ? r1 : 0u], p.outer_denom) * NV_FOLD;
        float a0 = 0.0f, a1 = 0.0f;
        const uint nblk = K / 16u;
        for (uint u = lane; u < nblk; u += 32u) {
            const uint4 x0 = bf_load8(X + u * 16u,      x_a16);
            const uint4 x1 = bf_load8(X + u * 16u + 8u, x_a16);
            const uint2 wv0 = w_a16 ? *(device const uint2*)(wr0 + ulong(u) * 8ul) : uint2(*(device const packed_uint2*)(wr0 + ulong(u) * 8ul));
            const uint2 wv1 = w_a16 ? *(device const uint2*)(wr1 + ulong(u) * 8ul) : uint2(*(device const packed_uint2*)(wr1 + ulong(u) * 8ul));
            a0 = nv_dense_dot16_u2(wv0, nv_e4m3_scale(br0[u]), x0, x1, a0);
            a1 = nv_dense_dot16_u2(wv1, nv_e4m3_scale(br1[u]), x0, x1, a1);
        }
        y0 = simd_sum(a0) * gs0;
        y1 = simd_sum(a1) * gs1;
    }
    hs_finish_argmax_epilogue(y_bits, cand, cnt, ctr_u32, out_token_id, out_max_logit, p,
                              &s_last, s_val, s_idx, row0, y0, y1, tid, sg, lane);
}

// ============================================================================
// 5. WHT-128 Head Rotation Helper Kernel (`ink_wht128_heads_f32` — 1 SG per 128-dim head)
// ============================================================================
kernel void ink_wht128_heads_f32(device const float* x_in       [[buffer(0)]],
                                 device float*       y_out      [[buffer(1)]],
                                 constant uint&      num_heads  [[buffer(2)]],
                                 uint tg   [[threadgroup_position_in_grid]],
                                 uint sg   [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint nsg  [[simdgroups_per_threadgroup]]) {
    const uint h = tg * nsg + sg;
    if (h >= num_heads) return;
    device const float4* xp = (device const float4*)(x_in  + ulong(h) * 128ul);
    device float4*       yp = (device float4*)(y_out + ulong(h) * 128ul);
    yp[lane] = ink_wht128_lane4(xp[lane], lane);
}

// ============================================================================
// 6. v0.12.0 Zero-Barrier Read-Weight-Once Exact Multi-Row (`R=2..8`) Dense Kernels
//    STRICT 0-BIT-DIFF vs `R=1` (and P12 == BF16 twin!) by preserving exact lane count,
//    ascending `c` order, exact FMA order, and exact `simd_sum` / `xor(1,2,4)` trees:
//      - `P = 1` row/SG (or 1 row/8-lane group for NVFP4): halves live VGPRs (0 spills!),
//        doubles TG count (`wo_proj`: 144/288 TGs NVFP4, 576 TGs FP8/P12/BF16 -> full 40-core fill!)
//      - Zero TG SRAM & ZERO `threadgroup_barrier`s (eliminates 24 barriers/TG in NVFP4!)
//      - Hoisted `float4` NVFP4 weights (eliminates 128 redundant `half->float` casts/blk!)
//      - 1-step weight prefetch + hoisted aligned fast-path + `xp += K` pointer stepping
//      - Fused split FP8 `in_proj` (`w_main+w_r+w_sink[+w_kvt]` -> 1 disp!) & fused aux FP8
// ============================================================================

struct SplitFp8InProjParams {
    uint num_rows;       // R
    uint in_cols;        // 2304
    uint total_out_rows; // 8192..8664 (full split) or 384..472 (aux only)
    uint flags;          // bit0: has_r, bit1: has_sink, bit2: has_kvt,
                         // bit3: xq_a16, bit4: xk_a16, bit5: xv_a16,
                         // bit6: wm_a16, bit7: wr_a16, bit8: ws_a16, bit9: wkvt_a16,
                         // bit10: r_spr, bit11: sink_spr, bit12: kvt_spr, bit13: main_spr
};

// 6a. P=1 32-lane BF16 / P12 exact multi-row core (0-bit-diff vs R=1 & P12==BF16 twin!)
template <int MB, bool IS_P12>
inline void dense_row32_bf16_p12_v012(device const uchar*  w_bytes,
                                      device const uint*   p12_aux,
                                      uint                 total_nrows,
                                      uint                 gr,
                                      device const ushort* X,
                                      device const ushort* G,
                                      uint                 K,
                                      bool                 x_a16,
                                      bool                 w_a16,
                                      bool                 g_a16,
                                      bool                 fuse_gate,
                                      uint                 m_valid,
                                      uint                 lane,
                                      thread float*        out_totals) {
    const uint k8 = K / 8u;
    P12Row pr;
    device const ushort* wr_bf16 = nullptr;
    if constexpr (IS_P12) {
        pr = p12_row(w_bytes, p12_aux, total_nrows, gr, k8);
    } else {
        wr_bf16 = ((device const ushort*)w_bytes) + ulong(gr) * K;
    }

    float acc[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
    uint esc_pos = 0u;

    if (x_a16 && w_a16 && !fuse_gate) {
        if (lane < k8) {
            const uint k_u4 = K >> 3;
            uint4 wv_cur = IS_P12 ? p12_load_chunk_mono(pr, lane, esc_pos)
                                  : *(device const uint4*)(wr_bf16 + lane * 8u);
            for (uint c = lane; c < k8; c += 32u) {
                const uint4 wv = wv_cur;
                if (c + 32u < k8) {
                    wv_cur = IS_P12 ? p12_load_chunk_mono(pr, c + 32u, esc_pos)
                                    : *(device const uint4*)(wr_bf16 + (c + 32u) * 8u);
                }
                const float4 w0 = float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
                const float4 w1 = float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
                device const uint4* xp = ((device const uint4*)X) + c;
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < m_valid) {
                        acc[m] += bf_dot8_decoded(w0, w1, xp[uint(m) * k_u4]);
                    }
                }
            }
        }
    } else if (x_a16 && w_a16 && g_a16 && fuse_gate) {
        if (lane < k8) {
            const uint k_u4 = K >> 3;
            uint4 wv_cur = IS_P12 ? p12_load_chunk_mono(pr, lane, esc_pos)
                                  : *(device const uint4*)(wr_bf16 + lane * 8u);
            device const uint4* x4 = (device const uint4*)X;
            device const uint4* g4 = (device const uint4*)G;
            for (uint c = lane; c < k8; c += 32u) {
                const uint4 wv = wv_cur;
                if (c + 32u < k8) {
                    wv_cur = IS_P12 ? p12_load_chunk_mono(pr, c + 32u, esc_pos)
                                    : *(device const uint4*)(wr_bf16 + (c + 32u) * 8u);
                }
                const float4 w0 = float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
                const float4 w1 = float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < m_valid) {
                        const uint4 xv = load_x_gated8_a16(x4, g4, uint(m) * k_u4 + c);
                        acc[m] += bf_dot8_decoded(w0, w1, xv);
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            const uint4 wv = IS_P12 ? p12_load_chunk_mono(pr, c, esc_pos)
                                    : bf_load8(wr_bf16 + c * 8u, w_a16);
            const float4 w0 = float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
            const float4 w1 = float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    acc[m] += bf_dot8_decoded(w0, w1, xv);
                }
            }
        }
    }

    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) out_totals[m] = simd_sum(acc[m]);
    }
}

// 6b. P=1 32-lane FP8_PerRow exact multi-row core (0-bit-diff vs R=1!)
template <int MB>
inline void dense_row32_fp8_v012(device const uchar*  w_fp8,
                                 device const float*  row_scales,
                                 bool                 scale_per_row,
                                 uint                 gr,
                                 device const ushort* X,
                                 device const ushort* G,
                                 uint                 K,
                                 bool                 x_a16,
                                 bool                 w_a16,
                                 bool                 g_a16,
                                 bool                 fuse_gate,
                                 uint                 m_valid,
                                 uint                 lane,
                                 thread float*        out_totals) {
    const uint k8 = K / 8u;
    device const uchar* wr = w_fp8 + ulong(gr) * K;
    const float sc = row_scales[scale_per_row ? gr : 0u] * 256.0f;
    uint nan_m = 0u;
    float acc[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    if (x_a16 && w_a16 && !fuse_gate) {
        if (lane < k8) {
            const uint k_u4 = K >> 3;
            uint2 wv_cur = *(device const uint2*)(wr + lane * 8u);
            for (uint c = lane; c < k8; c += 32u) {
                const uint2 wv = wv_cur;
                if (c + 32u < k8) {
                    wv_cur = *(device const uint2*)(wr + (c + 32u) * 8u);
                }
                nan_m |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                const float2 a0 = mx_e4m3_x2(wv.x);      const float2 b0 = mx_e4m3_x2(wv.x >> 8);
                const float2 a1 = mx_e4m3_x2(wv.y);      const float2 b1 = mx_e4m3_x2(wv.y >> 8);
                device const uint4* xp = ((device const uint4*)X) + c;
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < m_valid) {
                        acc[m] += fp8_dot8_decoded(a0, b0, a1, b1, xp[uint(m) * k_u4]);
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            device const uchar* wp = wr + c * 8u;
            const uint2 wv = w_a16 ? *(device const uint2*)wp : uint2(*(device const packed_uint2*)wp);
            nan_m |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
            const float2 a0 = mx_e4m3_x2(wv.x);      const float2 b0 = mx_e4m3_x2(wv.x >> 8);
            const float2 a1 = mx_e4m3_x2(wv.y);      const float2 b1 = mx_e4m3_x2(wv.y >> 8);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    acc[m] += fp8_dot8_decoded(a0, b0, a1, b1, xv);
                }
            }
        }
    }

    const uint any_nan = simd_max(nan_m & 0x80808080u);
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            const float s = simd_sum(acc[m]);
            out_totals[m] = (any_nan != 0u) ? as_type<float>(0x7FC00000u) : (s * sc);
        }
    }
}

// 6c. Zero-TG Zero-Barrier P=1 Hoisted-float4/half4 1-Step-Prefetch NVFP4 Core (0-bit-diff vs R=1!)
template <int MB, bool USE_LUT = false>
inline void dense_nvfp4_row8_v012(device const uchar*  wr,
                                  device const uchar*  br,
                                  device const ushort* X,
                                  device const ushort* G,
                                  uint                 K,
                                  bool                 x_a16,
                                  bool                 wa,
                                  bool                 s_even,
                                  bool                 g_a16,
                                  bool                 fuse_gate,
                                  uint                 rows,
                                  uint                 li,
                                  thread float*        acc) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    const uint nc32 = K / 32u;
    if (x_a16 && wa && s_even && !fuse_gate) {
        if (li < nc32) {
            const uint k_u4 = K >> 3;
            uint4  w4_cur  = *(device const uint4*)(wr + ulong(li) * 16ul);
            ushort s16_cur = *(device const ushort*)(br + 2u * li);
            for (uint c = li; c < nc32; c += 8u) {
                const uint4  w4  = w4_cur;
                const ushort s16 = s16_cur;
                if (c + 8u < nc32) {
                    w4_cur  = *(device const uint4*)(wr + ulong(c + 8u) * 16ul);
                    s16_cur = *(device const ushort*)(br + 2u * (c + 8u));
                }
                const float sb0 = USE_LUT ? nv_dense_scale_lut(s16 & 0xFFu) : nv_e4m3_scale(s16 & 0xFFu);
                const float sb1 = USE_LUT ? nv_dense_scale_lut(s16 >> 8)    : nv_e4m3_scale(s16 >> 8);
                device const uint4* xp0 = ((device const uint4*)X) + 4u * c;
                if constexpr (USE_LUT) {
                    half4 h0, h1, h2, h3;
                    nv_dense_unpack8_h4_lut(w4.x, h0, h1);
                    nv_dense_unpack8_h4_lut(w4.y, h2, h3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4;
                            acc[m] = nv_dense_dot16_h4_x(h0, h1, h2, h3, sb0, xp0[off], xp0[off + 1u], acc[m]);
                        }
                    }
                    nv_dense_unpack8_h4_lut(w4.z, h0, h1);
                    nv_dense_unpack8_h4_lut(w4.w, h2, h3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4;
                            acc[m] = nv_dense_dot16_h4_x(h0, h1, h2, h3, sb1, xp0[off + 2u], xp0[off + 3u], acc[m]);
                        }
                    }
                } else {
                    float4 w0, w1, w2, w3;
                    nv_dense_unpack8_f4(w4.x, w0, w1);
                    nv_dense_unpack8_f4(w4.y, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb0, xp0[off], xp0[off + 1u], acc[m]);
                        }
                    }
                    nv_dense_unpack8_f4(w4.z, w0, w1);
                    nv_dense_unpack8_f4(w4.w, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb1, xp0[off + 2u], xp0[off + 3u], acc[m]);
                        }
                    }
                }
            }
        }
    } else if (x_a16 && wa && s_even && g_a16 && fuse_gate) {
        if (li < nc32) {
            const uint k_u4 = K >> 3;
            uint4  w4_cur  = *(device const uint4*)(wr + ulong(li) * 16ul);
            ushort s16_cur = *(device const ushort*)(br + 2u * li);
            device const uint4* x4 = (device const uint4*)X;
            device const uint4* g4 = (device const uint4*)G;
            for (uint c = li; c < nc32; c += 8u) {
                const uint4  w4  = w4_cur;
                const ushort s16 = s16_cur;
                if (c + 8u < nc32) {
                    w4_cur  = *(device const uint4*)(wr + ulong(c + 8u) * 16ul);
                    s16_cur = *(device const ushort*)(br + 2u * (c + 8u));
                }
                const float sb0 = USE_LUT ? nv_dense_scale_lut(s16 & 0xFFu) : nv_e4m3_scale(s16 & 0xFFu);
                const float sb1 = USE_LUT ? nv_dense_scale_lut(s16 >> 8)    : nv_e4m3_scale(s16 >> 8);
                const uint c4   = 4u * c;
                if constexpr (USE_LUT) {
                    half4 h0, h1, h2, h3;
                    nv_dense_unpack8_h4_lut(w4.x, h0, h1);
                    nv_dense_unpack8_h4_lut(w4.y, h2, h3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4 + c4;
                            const uint4 x0 = load_x_gated8_a16(x4, g4, off + 0u);
                            const uint4 x1 = load_x_gated8_a16(x4, g4, off + 1u);
                            acc[m] = nv_dense_dot16_h4_x(h0, h1, h2, h3, sb0, x0, x1, acc[m]);
                        }
                    }
                    nv_dense_unpack8_h4_lut(w4.z, h0, h1);
                    nv_dense_unpack8_h4_lut(w4.w, h2, h3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4 + c4;
                            const uint4 x2 = load_x_gated8_a16(x4, g4, off + 2u);
                            const uint4 x3 = load_x_gated8_a16(x4, g4, off + 3u);
                            acc[m] = nv_dense_dot16_h4_x(h0, h1, h2, h3, sb1, x2, x3, acc[m]);
                        }
                    }
                } else {
                    float4 w0, w1, w2, w3;
                    nv_dense_unpack8_f4(w4.x, w0, w1);
                    nv_dense_unpack8_f4(w4.y, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4 + c4;
                            const uint4 x0 = load_x_gated8_a16(x4, g4, off + 0u);
                            const uint4 x1 = load_x_gated8_a16(x4, g4, off + 1u);
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb0, x0, x1, acc[m]);
                        }
                    }
                    nv_dense_unpack8_f4(w4.z, w0, w1);
                    nv_dense_unpack8_f4(w4.w, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            const uint off = uint(m) * k_u4 + c4;
                            const uint4 x2 = load_x_gated8_a16(x4, g4, off + 2u);
                            const uint4 x3 = load_x_gated8_a16(x4, g4, off + 3u);
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb1, x2, x3, acc[m]);
                        }
                    }
                }
            }
        }
    } else {
        for (uint c = li; c < nc32; c += 8u) {
            device const uchar* wp = wr + ulong(c) * 16ul;
            uint4 w4;
            if (wa) {
                w4 = *(device const uint4*)wp;
            } else {
                const uint2 a = uint2(*(device const packed_uint2*)wp);
                const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                w4 = uint4(a.x, a.y, b.x, b.y);
            }
            const ushort s16 = s_even ? *(device const ushort*)(br + 2u * c)
                                      : (ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8));
            const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
            const float sb1 = nv_e4m3_scale(s16 >> 8);
            float4 w0, w1, w2, w3;
            nv_dense_unpack8_f4(w4.x, w0, w1);
            nv_dense_unpack8_f4(w4.y, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < rows) {
                    const ulong x_off = ulong(m) * K;
                    const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 0u, x_a16, g_a16, fuse_gate);
                    const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 1u, x_a16, g_a16, fuse_gate);
                    acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb0, x0, x1, acc[m]);
                }
            }
            nv_dense_unpack8_f4(w4.z, w0, w1);
            nv_dense_unpack8_f4(w4.w, w2, w3);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < rows) {
                    const ulong x_off = ulong(m) * K;
                    const uint4 x2 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 2u, x_a16, g_a16, fuse_gate);
                    const uint4 x3 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 4u * c + 3u, x_a16, g_a16, fuse_gate);
                    acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb1, x2, x3, acc[m]);
                }
            }
        }
    }

    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv = uint2(*(device const packed_uint2*)(wr + ulong(u) * 8ul));
        const float sb = nv_e4m3_scale(br[u]);
        float4 w0, w1, w2, w3;
        nv_dense_unpack8_f4(wv.x, w0, w1);
        nv_dense_unpack8_f4(wv.y, w2, w3);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < rows) {
                const ulong x_off = ulong(m) * K;
                const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u,      x_a16, g_a16, fuse_gate);
                const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u + 1u, x_a16, g_a16, fuse_gate);
                acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb, x0, x1, acc[m]);
            }
        }
    }
}

// Generic single-matrix v0.12.0 entrypoints (`wo_proj`, `wr`, `sink`, `ctrl`)
#define DEFINE_DENSE_BF16_P12_V012(NAME, MB, IS_P12, OUT_T)                                      \
kernel void NAME(device const uchar*       w_bytes [[buffer(0)]],                                \
                 device const uint*        p12_aux [[buffer(1)]],                                \
                 device const ushort*      X       [[buffer(2)]],                                \
                 device const ushort*      G       [[buffer(3)]],                                \
                 device OUT_T*             Y       [[buffer(4)]],                                \
                 constant DenseGemvParams& p       [[buffer(5)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row = tg.x * nsg + sg;                                                            \
    const uint m0  = tg.y * uint(MB);                                                            \
    if (row >= p.out_rows || m0 >= p.num_rows) return;                                           \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    float totals[MB];                                                                            \
    dense_row32_bf16_p12_v012<MB, IS_P12>(                                                       \
        w_bytes, p12_aux, p.out_rows, row,                                                       \
        X + ulong(m0) * p.in_cols, G ? (G + ulong(m0) * p.in_cols) : nullptr,                    \
        p.in_cols, (p.flags & 2u) != 0u, (p.flags & 4u) != 0u,                                   \
        (p.flags & 8u) != 0u, (p.flags & 1u) != 0u, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint m = 0u; m < m_valid; ++m) {                                                    \
            const ulong idx = ulong(m0 + m) * p.out_rows + row;                                  \
            if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(totals[m]);                    \
            else                                    Y[idx] = totals[m];                          \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_bf16_v012_m2, 2, false, ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_bf16_v012_m4, 4, false, ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_bf16_v012_m8, 8, false, ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_f32_v012_m2,  2, false, float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_f32_v012_m4,  4, false, float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_f32_v012_m8,  8, false, float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_bf16_v012_m2,  2, true,  ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_bf16_v012_m4,  4, true,  ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_bf16_v012_m8,  8, true,  ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_f32_v012_m2,   2, true,  float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_f32_v012_m4,   4, true,  float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_f32_v012_m8,   8, true,  float)

#define DEFINE_DENSE_NVFP4_V012(NAME, MB, OUT_T)                                                 \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device OUT_T*             Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row = tg.x * (nsg * 4u) + sg * 4u + (lane >> 3);                                  \
    const uint li  = lane & 7u;                                                                  \
    const uint m0  = tg.y * uint(MB);                                                            \
    if (row >= p.out_rows || m0 >= p.num_rows) return;                                           \
    const uint rows         = min(uint(MB), p.num_rows - m0);                                    \
    const uint K            = p.in_cols;                                                         \
    const bool fuse_gate    = (p.flags & 1u) != 0u;                                              \
    const bool x_a16        = (p.flags & 2u) != 0u;                                              \
    const bool w_a16        = (p.flags & 4u) != 0u;                                              \
    const bool g_a16        = (p.flags & 8u) != 0u;                                              \
    const bool amax_per_row = (p.flags & 16u) != 0u;                                             \
    const bool wa           = w_a16 && ((K & 31u) == 0u);                                        \
    const bool s_even       = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);               \
    const float gs          = nv_global_scale(amax_b[amax_per_row ? row : 0u], p.outer_denom) * NV_FOLD; \
    float acc[MB];                                                                               \
    dense_nvfp4_row8_v012<MB>(                                                                   \
        w_nv + ulong(row) * (K / 2u), s_e4m3 + ulong(row) * (K / 16u),                           \
        X + ulong(m0) * K, G ? (G + ulong(m0) * K) : nullptr,                                    \
        K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc);                                  \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s = acc[m];                                                                    \
            s += simd_shuffle_xor(s, 1);                                                         \
            s += simd_shuffle_xor(s, 2);                                                         \
            s += simd_shuffle_xor(s, 4);                                                         \
            if (li == 0u) {                                                                      \
                const ulong idx = ulong(m0 + uint(m)) * p.out_rows + row;                        \
                if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(s * gs);                   \
                else                                    Y[idx] = s * gs;                         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_bf16_v012_m2, 2, ushort)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_bf16_v012_m4, 4, ushort)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_bf16_v012_m8, 8, ushort)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_f32_v012_m2,  2, float)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_f32_v012_m4,  4, float)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_f32_v012_m8,  8, float)

// Unified `in_proj` v0.12.0 (BF16, P12, FP8_PerRow — P=1, 0-bit-diff vs R=1!)
#define DEFINE_INPROJ_UNIFIED_BF16_P12_V012(NAME, MB, IS_P12)                                    \
kernel void NAME(device const uchar*  w_bytes  [[buffer(0)]],                                    \
                 device const uint*   p12_aux  [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_r    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_sink [[buffer(8)]],                                    \
                 device ushort*       out_k    [[buffer(9)]],                                    \
                 device ushort*       out_v    [[buffer(10)]],                                   \
                 device ushort*       out_kt   [[buffer(11)]],                                   \
                 device ushort*       out_vt   [[buffer(12)]],                                   \
                 constant InProjParams& p      [[buffer(13)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = tg.x * nsg + sg;                                                     \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;                              \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint wrow_base, seg_row0, seg_nrows;                                                         \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,          \
                           out_k, out_v, out_kt, out_vt, p.flags,                                \
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);                 \
    float totals[MB];                                                                            \
    dense_row32_bf16_p12_v012<MB, IS_P12>(                                                       \
        w_bytes, p12_aux, p.total_out_rows, global_row,                                          \
        X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                                       \
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint m = 0u; m < m_valid; ++m) {                                                    \
            Y_sel[ulong(m0 + m) * seg_nrows + seg_row0] = f2bf(totals[m]);                       \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_bf16_v012_m2, 2, false)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_bf16_v012_m4, 4, false)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_bf16_v012_m8, 8, false)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_p12_v012_m2,  2, true)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_p12_v012_m4,  4, true)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_p12_v012_m8,  8, true)

#define DEFINE_INPROJ_UNIFIED_FP8_V012(NAME, MB)                                                 \
kernel void NAME(device const uchar*  w_fp8    [[buffer(0)]],                                    \
                 device const float*  scales   [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_r    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_sink [[buffer(8)]],                                    \
                 device ushort*       out_k    [[buffer(9)]],                                    \
                 device ushort*       out_v    [[buffer(10)]],                                   \
                 device ushort*       out_kt   [[buffer(11)]],                                   \
                 device ushort*       out_vt   [[buffer(12)]],                                   \
                 constant InProjParams& p      [[buffer(13)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = tg.x * nsg + sg;                                                     \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= p.total_out_rows || m0 >= p.num_rows) return;                              \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint wrow_base, seg_row0, seg_nrows;                                                         \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_unified_inproj_row(global_row, x_q, x_k, x_v, out_q, out_r, out_gate, out_sink,          \
                           out_k, out_v, out_kt, out_vt, p.flags,                                \
                           wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);                 \
    float totals[MB];                                                                            \
    dense_row32_fp8_v012<MB>(                                                                    \
        w_fp8, scales, true, global_row,                                                         \
        X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                                       \
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint m = 0u; m < m_valid; ++m) {                                                    \
            Y_sel[ulong(m0 + m) * seg_nrows + seg_row0] = f2bf(totals[m]);                       \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_UNIFIED_FP8_V012(ink_inproj_unified_fp8_v012_m2, 2)
DEFINE_INPROJ_UNIFIED_FP8_V012(ink_inproj_unified_fp8_v012_m4, 4)
DEFINE_INPROJ_UNIFIED_FP8_V012(ink_inproj_unified_fp8_v012_m8, 8)

// Split `in_proj_main` v0.12.0 (FP8 & NVFP4 — P=1, 0-TG, 0-barrier, 0-bit-diff vs R=1!)
#define DEFINE_INPROJ_MAIN_FP8_V012(NAME, MB)                                                    \
kernel void NAME(device const uchar*  w_fp8    [[buffer(0)]],                                    \
                 device const float*  scales   [[buffer(1)]],                                    \
                 device const ushort* x_q      [[buffer(2)]],                                    \
                 device const ushort* x_k      [[buffer(3)]],                                    \
                 device const ushort* x_v      [[buffer(4)]],                                    \
                 device ushort*       out_q    [[buffer(5)]],                                    \
                 device ushort*       out_gate [[buffer(6)]],                                    \
                 device ushort*       out_k    [[buffer(7)]],                                    \
                 device ushort*       out_v    [[buffer(8)]],                                    \
                 constant InProjParams& p      [[buffer(9)]],                                    \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint global_row = tg.x * nsg + sg;                                                     \
    const uint m0         = tg.y * uint(MB);                                                     \
    if (global_row >= 8192u || m0 >= p.num_rows) return;                                         \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    uint sub_idx, wrow_base, seg_row0, seg_nrows;                                                \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_main_inproj_row(global_row, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,       \
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);           \
    float totals[MB];                                                                            \
    dense_row32_fp8_v012<MB>(                                                                    \
        w_fp8, scales, true, global_row,                                                         \
        X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,                                       \
        x_a16, (p.flags & 16u) != 0u, false, false, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint m = 0u; m < m_valid; ++m) {                                                    \
            Y_sel[ulong(m0 + m) * seg_nrows + seg_row0] = f2bf(totals[m]);                       \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_MAIN_FP8_V012(ink_inproj_main_fp8_v012_m2, 2)
DEFINE_INPROJ_MAIN_FP8_V012(ink_inproj_main_fp8_v012_m4, 4)
DEFINE_INPROJ_MAIN_FP8_V012(ink_inproj_main_fp8_v012_m8, 8)

// Fused Split FP8 `in_proj` (1 dispatch for `w_main + w_r + w_sink [+ w_kvt]`, 0-bit-diff vs R=1!)
// and Fused Aux FP8 (`w_r + w_sink [+ w_kvt]` -> 1 dispatch concurrent with NVFP4 `w_main`, 0-bit-diff vs R=1!)
#define DEFINE_INPROJ_SPLIT_FP8_V012(NAME, MB)                                                   \
kernel void NAME(device const uchar*  w_main   [[buffer(0)]],                                    \
                 device const float*  s_main   [[buffer(1)]],                                    \
                 device const uchar*  w_r      [[buffer(2)]],                                    \
                 device const float*  s_r      [[buffer(3)]],                                    \
                 device const uchar*  w_sink   [[buffer(4)]],                                    \
                 device const float*  s_sink   [[buffer(5)]],                                    \
                 device const uchar*  w_kvt    [[buffer(6)]],                                    \
                 device const float*  s_kvt    [[buffer(7)]],                                    \
                 device const ushort* x_q      [[buffer(8)]],                                    \
                 device const ushort* x_k      [[buffer(9)]],                                    \
                 device const ushort* x_v      [[buffer(10)]],                                   \
                 device ushort*       out_q    [[buffer(11)]],                                   \
                 device ushort*       out_r    [[buffer(12)]],                                   \
                 device ushort*       out_gate [[buffer(13)]],                                   \
                 device ushort*       out_sink [[buffer(14)]],                                   \
                 device ushort*       out_k    [[buffer(15)]],                                   \
                 device ushort*       out_v    [[buffer(16)]],                                   \
                 device ushort*       out_kt   [[buffer(17)]],                                   \
                 device ushort*       out_vt   [[buffer(18)]],                                   \
                 constant SplitFp8InProjParams& p [[buffer(19)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint m0 = tg.y * uint(MB);                                                             \
    if (m0 >= p.num_rows) return;                                                                \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    const uint gr      = ((MB) == 1) ? ((tg.x * nsg + sg) * 2u) : (tg.x * nsg + sg);             \
    if (gr >= p.total_out_rows) return;                                                          \
    device const uchar*  w_sel = w_main;                                                         \
    device const float*  s_sel = s_main;                                                         \
    device const ushort* X_sel = x_q;                                                            \
    device ushort*       Y_sel = out_q;                                                          \
    uint wrow_base = 0u, seg_row0 = 0u, seg_nrows = 3072u;                                       \
    bool x_a16 = (p.flags & 8u) != 0u;                                                           \
    bool w_a16 = (p.flags & 64u) != 0u;                                                          \
    bool spr   = (p.flags & 8192u) != 0u;                                                        \
    if (gr < 3072u) {                                                                            \
        seg_row0 = gr;                                                                           \
    } else if (gr < 6144u) {                                                                     \
        wrow_base = 3072u; seg_row0 = gr - 3072u; seg_nrows = 3072u; Y_sel = out_gate;           \
    } else if (gr < 7168u) {                                                                     \
        wrow_base = 6144u; seg_row0 = gr - 6144u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k; x_a16 = (p.flags & 16u) != 0u; \
    } else if (gr < 8192u) {                                                                     \
        wrow_base = 7168u; seg_row0 = gr - 7168u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v; x_a16 = (p.flags & 32u) != 0u; \
    } else if (gr < 8576u) {                                                                     \
        if ((p.flags & 1u) == 0u) return;                                                        \
        w_sel = w_r; s_sel = s_r; wrow_base = 0u; seg_row0 = gr - 8192u; seg_nrows = 384u;       \
        Y_sel = out_r; w_a16 = (p.flags & 128u) != 0u; spr = (p.flags & 1024u) != 0u;            \
    } else if (gr < 8600u) {                                                                     \
        if ((p.flags & 2u) == 0u) return;                                                        \
        w_sel = w_sink; s_sel = s_sink; wrow_base = 0u; seg_row0 = gr - 8576u; seg_nrows = 24u;  \
        Y_sel = out_sink; w_a16 = (p.flags & 256u) != 0u; spr = (p.flags & 2048u) != 0u;         \
    } else if (gr < 8632u) {                                                                     \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 0u; seg_row0 = gr - 8600u; seg_nrows = 32u;    \
        X_sel = x_k; Y_sel = out_kt; x_a16 = (p.flags & 16u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    } else {                                                                                     \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 32u; seg_row0 = gr - 8632u; seg_nrows = 32u;   \
        X_sel = x_v; Y_sel = out_vt; x_a16 = (p.flags & 32u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    }                                                                                            \
    if constexpr ((MB) == 1) {                                                                   \
        float totals[2];                                                                         \
        dense_rows32_fp8<1, true>(w_sel, s_sel, spr, wrow_base, seg_row0, seg_nrows,             \
                                  X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,             \
                                  x_a16, w_a16, false, false, 1u, lane, totals);                 \
        if (lane == 0u) {                                                                        \
            Y_sel[ulong(m0) * seg_nrows + seg_row0 + 0u] = f2bf(totals[0]);                      \
            if (seg_row0 + 1u < seg_nrows) Y_sel[ulong(m0) * seg_nrows + seg_row0 + 1u] = f2bf(totals[1]); \
        }                                                                                        \
    } else {                                                                                     \
        float totals[MB];                                                                        \
        dense_row32_fp8_v012<MB>(w_sel, s_sel, spr, wrow_base + seg_row0,                        \
                                 X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,              \
                                 x_a16, w_a16, false, false, m_valid, lane, totals);             \
        if (lane == 0u) {                                                                        \
            for (uint m = 0u; m < m_valid; ++m) {                                                \
                Y_sel[ulong(m0 + m) * seg_nrows + seg_row0] = f2bf(totals[m]);                   \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_SPLIT_FP8_V012(ink_inproj_split_fp8_v012_m1, 1)

#define DEFINE_INPROJ_AUX_FP8_V012(NAME, MB)                                                     \
kernel void NAME(device const uchar*  w_r      [[buffer(0)]],                                    \
                 device const float*  s_r      [[buffer(1)]],                                    \
                 device const uchar*  w_sink   [[buffer(2)]],                                    \
                 device const float*  s_sink   [[buffer(3)]],                                    \
                 device const uchar*  w_kvt    [[buffer(4)]],                                    \
                 device const float*  s_kvt    [[buffer(5)]],                                    \
                 device const ushort* x_q      [[buffer(6)]],                                    \
                 device const ushort* x_k      [[buffer(7)]],                                    \
                 device const ushort* x_v      [[buffer(8)]],                                    \
                 device ushort*       out_r    [[buffer(9)]],                                    \
                 device ushort*       out_sink [[buffer(10)]],                                   \
                 device ushort*       out_kt   [[buffer(11)]],                                   \
                 device ushort*       out_vt   [[buffer(12)]],                                   \
                 constant SplitFp8InProjParams& p [[buffer(13)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint m0 = tg.y * uint(MB);                                                             \
    if (m0 >= p.num_rows) return;                                                                \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    const uint gr      = ((MB) == 1) ? ((tg.x * nsg + sg) * 2u) : (tg.x * nsg + sg);             \
    if (gr >= p.total_out_rows) return;                                                          \
    device const uchar*  w_sel = w_r;                                                            \
    device const float*  s_sel = s_r;                                                            \
    device const ushort* X_sel = x_q;                                                            \
    device ushort*       Y_sel = out_r;                                                          \
    uint wrow_base = 0u, seg_row0 = 0u, seg_nrows = 384u;                                        \
    bool x_a16 = (p.flags & 8u) != 0u;                                                           \
    bool w_a16 = (p.flags & 128u) != 0u;                                                         \
    bool spr   = (p.flags & 1024u) != 0u;                                                        \
    if (gr < 384u) {                                                                             \
        if ((p.flags & 1u) == 0u) return;                                                        \
        seg_row0 = gr;                                                                           \
    } else if (gr < 408u) {                                                                      \
        if ((p.flags & 2u) == 0u) return;                                                        \
        w_sel = w_sink; s_sel = s_sink; wrow_base = 0u; seg_row0 = gr - 384u; seg_nrows = 24u;   \
        Y_sel = out_sink; w_a16 = (p.flags & 256u) != 0u; spr = (p.flags & 2048u) != 0u;         \
    } else if (gr < 440u) {                                                                      \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 0u; seg_row0 = gr - 408u; seg_nrows = 32u;     \
        X_sel = x_k; Y_sel = out_kt; x_a16 = (p.flags & 16u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    } else {                                                                                     \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 32u; seg_row0 = gr - 440u; seg_nrows = 32u;    \
        X_sel = x_v; Y_sel = out_vt; x_a16 = (p.flags & 32u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    }                                                                                            \
    if constexpr ((MB) == 1) {                                                                   \
        float totals[2];                                                                         \
        dense_rows32_fp8<1, true>(w_sel, s_sel, spr, wrow_base, seg_row0, seg_nrows,             \
                                  X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,             \
                                  x_a16, w_a16, false, false, 1u, lane, totals);                 \
        if (lane == 0u) {                                                                        \
            Y_sel[ulong(m0) * seg_nrows + seg_row0 + 0u] = f2bf(totals[0]);                      \
            if (seg_row0 + 1u < seg_nrows) Y_sel[ulong(m0) * seg_nrows + seg_row0 + 1u] = f2bf(totals[1]); \
        }                                                                                        \
    } else {                                                                                     \
        float totals[MB];                                                                        \
        dense_row32_fp8_v012<MB>(w_sel, s_sel, spr, wrow_base + seg_row0,                        \
                                 X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,              \
                                 x_a16, w_a16, false, false, m_valid, lane, totals);             \
        if (lane == 0u) {                                                                        \
            for (uint m = 0u; m < m_valid; ++m) {                                                \
                Y_sel[ulong(m0 + m) * seg_nrows + seg_row0] = f2bf(totals[m]);                   \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_AUX_FP8_V012(ink_inproj_aux_fp8_v012_m1, 1)
DEFINE_INPROJ_AUX_FP8_V012(ink_inproj_aux_fp8_v012_m2, 2)
DEFINE_INPROJ_AUX_FP8_V012(ink_inproj_aux_fp8_v012_m4, 4)
DEFINE_INPROJ_AUX_FP8_V012(ink_inproj_aux_fp8_v012_m8, 8)

// 6d. P=2 Zero-TG Zero-Barrier 1-Step-Prefetch X-Reuse Cores (NVFP4 & FP8, 0-bit-diff vs R=1!)
//     Shares each L1 `X` load & BF16 unpack across 2 adjacent output rows (-50% L1 & BF16 ALU!)
//     while `64T` (2 SGs/TG) preserves full 144-TG (`wo_proj` NVFP4) / 576-TG (`wo_proj` FP8) wave fill!
template <int MB>
inline void dense_row32_fp8_p2_v012(device const uchar*  w_fp8,
                                    device const float*  row_scales,
                                    bool                 scale_per_row,
                                    uint                 wrow_base,
                                    uint                 seg_row0,
                                    uint                 seg_nrows,
                                    device const ushort* X,
                                    device const ushort* G,
                                    uint                 K,
                                    bool                 x_a16,
                                    bool                 w_a16,
                                    bool                 g_a16,
                                    bool                 fuse_gate,
                                    uint                 m_valid,
                                    uint                 lane,
                                    thread float*        out_totals) {
    const uint k8   = K / 8u;
    const uint gr0  = wrow_base + min(seg_row0,      seg_nrows - 1u);
    const uint gr1  = wrow_base + min(seg_row0 + 1u, seg_nrows - 1u);
    device const uchar* wr0 = w_fp8 + ulong(gr0) * K;
    device const uchar* wr1 = w_fp8 + ulong(gr1) * K;
    const float sc0 = row_scales[scale_per_row ? gr0 : 0u] * 256.0f;
    const float sc1 = row_scales[scale_per_row ? gr1 : 0u] * 256.0f;
    uint nan0 = 0u, nan1 = 0u;
    float acc0[MB], acc1[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if (x_a16 && w_a16 && !fuse_gate) {
        if (lane < k8) {
            const uint k_u4 = K >> 3;
            uint2 w0_cur = *(device const uint2*)(wr0 + lane * 8u);
            uint2 w1_cur = *(device const uint2*)(wr1 + lane * 8u);
            for (uint c = lane; c < k8; c += 32u) {
                const uint2 w0 = w0_cur;
                const uint2 w1 = w1_cur;
                if (c + 32u < k8) {
                    w0_cur = *(device const uint2*)(wr0 + (c + 32u) * 8u);
                    w1_cur = *(device const uint2*)(wr1 + (c + 32u) * 8u);
                }
                nan0 |= fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y);
                nan1 |= fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y);
                const float2 a00 = mx_e4m3_x2(w0.x); const float2 b00 = mx_e4m3_x2(w0.x >> 8);
                const float2 a01 = mx_e4m3_x2(w0.y); const float2 b01 = mx_e4m3_x2(w0.y >> 8);
                const float2 a10 = mx_e4m3_x2(w1.x); const float2 b10 = mx_e4m3_x2(w1.x >> 8);
                const float2 a11 = mx_e4m3_x2(w1.y); const float2 b11 = mx_e4m3_x2(w1.y >> 8);
                device const uint4* xp = ((device const uint4*)X) + c;
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < m_valid) {
                        const uint4 xv = xp[uint(m) * k_u4];
                        const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                        const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                        acc0[m] += fp8_dot8_f4(a00, b00, a01, b01, x0, x1);
                        acc1[m] += fp8_dot8_f4(a10, b10, a11, b11, x0, x1);
                    }
                }
            }
        }
    } else if (x_a16 && w_a16 && g_a16 && fuse_gate) {
        if (lane < k8) {
            const uint k_u4 = K >> 3;
            uint2 w0_cur = *(device const uint2*)(wr0 + lane * 8u);
            uint2 w1_cur = *(device const uint2*)(wr1 + lane * 8u);
            device const uint4* x4 = (device const uint4*)X;
            device const uint4* g4 = (device const uint4*)G;
            for (uint c = lane; c < k8; c += 32u) {
                const uint2 w0 = w0_cur;
                const uint2 w1 = w1_cur;
                if (c + 32u < k8) {
                    w0_cur = *(device const uint2*)(wr0 + (c + 32u) * 8u);
                    w1_cur = *(device const uint2*)(wr1 + (c + 32u) * 8u);
                }
                nan0 |= fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y);
                nan1 |= fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y);
                const float2 a00 = mx_e4m3_x2(w0.x); const float2 b00 = mx_e4m3_x2(w0.x >> 8);
                const float2 a01 = mx_e4m3_x2(w0.y); const float2 b01 = mx_e4m3_x2(w0.y >> 8);
                const float2 a10 = mx_e4m3_x2(w1.x); const float2 b10 = mx_e4m3_x2(w1.x >> 8);
                const float2 a11 = mx_e4m3_x2(w1.y); const float2 b11 = mx_e4m3_x2(w1.y >> 8);
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < m_valid) {
                        const uint4 xv = load_x_gated8_a16(x4, g4, uint(m) * k_u4 + c);
                        const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                        const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                        acc0[m] += fp8_dot8_f4(a00, b00, a01, b01, x0, x1);
                        acc1[m] += fp8_dot8_f4(a10, b10, a11, b11, x0, x1);
                    }
                }
            }
        }
    } else {
        for (uint c = lane; c < k8; c += 32u) {
            device const uchar* wp0 = wr0 + c * 8u;
            device const uchar* wp1 = wr1 + c * 8u;
            const uint2 w0 = w_a16 ? *(device const uint2*)wp0 : uint2(*(device const packed_uint2*)wp0);
            const uint2 w1 = w_a16 ? *(device const uint2*)wp1 : uint2(*(device const packed_uint2*)wp1);
            nan0 |= fp8_word_nan_mask(w0.x) | fp8_word_nan_mask(w0.y);
            nan1 |= fp8_word_nan_mask(w1.x) | fp8_word_nan_mask(w1.y);
            const float2 a00 = mx_e4m3_x2(w0.x); const float2 b00 = mx_e4m3_x2(w0.x >> 8);
            const float2 a01 = mx_e4m3_x2(w0.y); const float2 b01 = mx_e4m3_x2(w0.y >> 8);
            const float2 a10 = mx_e4m3_x2(w1.x); const float2 b10 = mx_e4m3_x2(w1.x >> 8);
            const float2 a11 = mx_e4m3_x2(w1.y); const float2 b11 = mx_e4m3_x2(w1.y >> 8);
            _Pragma("clang loop unroll(full)")
            for (int m = 0; m < MB; ++m) {
                if (uint(m) < m_valid) {
                    const uint4 xv = load_x_gated8(X + ulong(m) * K, G ? (G + ulong(m) * K) : nullptr,
                                                   c, x_a16, g_a16, fuse_gate);
                    const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                    const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                    acc0[m] += fp8_dot8_f4(a00, b00, a01, b01, x0, x1);
                    acc1[m] += fp8_dot8_f4(a10, b10, a11, b11, x0, x1);
                }
            }
        }
    }

    const uint any0 = simd_max(nan0 & 0x80808080u);
    const uint any1 = simd_max(nan1 & 0x80808080u);
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            out_totals[0 * MB + m] = (any0 != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc0[m]) * sc0);
            out_totals[1 * MB + m] = (any1 != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc1[m]) * sc1);
        }
    }
}

template <int MB, bool USE_LUT = false>
inline void dense_nvfp4_row8_p2_v012(device const uchar*  wr0,
                                     device const uchar*  br0,
                                     device const uchar*  wr1,
                                     device const uchar*  br1,
                                     bool                 has1,
                                     device const ushort* X,
                                     device const ushort* G,
                                     uint                 K,
                                     bool                 x_a16,
                                     bool                 wa,
                                     bool                 s_even,
                                     bool                 g_a16,
                                     bool                 fuse_gate,
                                     uint                 rows,
                                     uint                 li,
                                     thread float*        acc0,
                                     thread float*        acc1) {
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint nc32 = K / 32u;
    if (x_a16 && wa && s_even && !fuse_gate) {
        if (li < nc32) {
            const uint k_u4 = K >> 3;
            uint4  w0_cur = *(device const uint4*)(wr0 + ulong(li) * 16ul);
            ushort s0_cur = *(device const ushort*)(br0 + 2u * li);
            uint4  w1_cur = has1 ? *(device const uint4*)(wr1 + ulong(li) * 16ul) : uint4(0u);
            ushort s1_cur = has1 ? *(device const ushort*)(br1 + 2u * li) : ushort(0u);
            for (uint c = li; c < nc32; c += 8u) {
                const uint4  w0_v = w0_cur; const ushort s0_v = s0_cur;
                const uint4  w1_v = w1_cur; const ushort s1_v = s1_cur;
                if (c + 8u < nc32) {
                    w0_cur = *(device const uint4*)(wr0 + ulong(c + 8u) * 16ul);
                    s0_cur = *(device const ushort*)(br0 + 2u * (c + 8u));
                    if (has1) {
                        w1_cur = *(device const uint4*)(wr1 + ulong(c + 8u) * 16ul);
                        s1_cur = *(device const ushort*)(br1 + 2u * (c + 8u));
                    }
                }
                const float sb00 = USE_LUT ? nv_dense_scale_lut(s0_v & 0xFFu) : nv_e4m3_scale(s0_v & 0xFFu);
                const float sb01 = USE_LUT ? nv_dense_scale_lut(s0_v >> 8)    : nv_e4m3_scale(s0_v >> 8);
                const float sb10 = has1 ? (USE_LUT ? nv_dense_scale_lut(s1_v & 0xFFu) : nv_e4m3_scale(s1_v & 0xFFu)) : 0.0f;
                const float sb11 = has1 ? (USE_LUT ? nv_dense_scale_lut(s1_v >> 8)    : nv_e4m3_scale(s1_v >> 8))    : 0.0f;
                device const uint4* xp0 = ((device const uint4*)X) + 4u * c;

                // First 16 weights (`w.xy`): unpack once, reuse BF16 `f0..f3` across both rows!
                half4 ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                if constexpr (USE_LUT) {
                    nv_dense_unpack8_h4_lut(w0_v.x, ha0, ha1); nv_dense_unpack8_h4_lut(w0_v.y, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4_lut(w1_v.x, hb0, hb1); nv_dense_unpack8_h4_lut(w1_v.y, hb2, hb3); }
                } else {
                    nv_dense_unpack8_h4(w0_v.x, ha0, ha1); nv_dense_unpack8_h4(w0_v.y, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w1_v.x, hb0, hb1); nv_dense_unpack8_h4(w1_v.y, hb2, hb3); }
                }
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < rows) {
                        const uint off = uint(m) * k_u4;
                        const uint4 x0 = xp0[off];
                        const uint4 x1 = xp0[off + 1u];
                        const float4 f0 = float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                        const float4 f1 = float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                        const float4 f2 = float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                        const float4 f3 = float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
                        acc0[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb00, f0, f1, f2, f3, acc0[m]);
                        if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb10, f0, f1, f2, f3, acc1[m]);
                    }
                }
                // Second 16 weights (`w.zw`)
                if constexpr (USE_LUT) {
                    nv_dense_unpack8_h4_lut(w0_v.z, ha0, ha1); nv_dense_unpack8_h4_lut(w0_v.w, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4_lut(w1_v.z, hb0, hb1); nv_dense_unpack8_h4_lut(w1_v.w, hb2, hb3); }
                } else {
                    nv_dense_unpack8_h4(w0_v.z, ha0, ha1); nv_dense_unpack8_h4(w0_v.w, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w1_v.z, hb0, hb1); nv_dense_unpack8_h4(w1_v.w, hb2, hb3); }
                }
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < rows) {
                        const uint off = uint(m) * k_u4;
                        const uint4 x2 = xp0[off + 2u];
                        const uint4 x3 = xp0[off + 3u];
                        const float4 f0 = float4(bf_lo(x2.x), bf_hi(x2.x), bf_lo(x2.y), bf_hi(x2.y));
                        const float4 f1 = float4(bf_lo(x2.z), bf_hi(x2.z), bf_lo(x2.w), bf_hi(x2.w));
                        const float4 f2 = float4(bf_lo(x3.x), bf_hi(x3.x), bf_lo(x3.y), bf_hi(x3.y));
                        const float4 f3 = float4(bf_lo(x3.z), bf_hi(x3.z), bf_lo(x3.w), bf_hi(x3.w));
                        acc0[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb01, f0, f1, f2, f3, acc0[m]);
                        if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb11, f0, f1, f2, f3, acc1[m]);
                    }
                }
            }
        }
    } else if (x_a16 && wa && s_even && g_a16 && fuse_gate) {
        if (li < nc32) {
            const uint k_u4 = K >> 3;
            uint4  w0_cur = *(device const uint4*)(wr0 + ulong(li) * 16ul);
            ushort s0_cur = *(device const ushort*)(br0 + 2u * li);
            uint4  w1_cur = has1 ? *(device const uint4*)(wr1 + ulong(li) * 16ul) : uint4(0u);
            ushort s1_cur = has1 ? *(device const ushort*)(br1 + 2u * li) : ushort(0u);
            device const uint4* x4 = (device const uint4*)X;
            device const uint4* g4 = (device const uint4*)G;
            for (uint c = li; c < nc32; c += 8u) {
                const uint4  w0_v = w0_cur; const ushort s0_v = s0_cur;
                const uint4  w1_v = w1_cur; const ushort s1_v = s1_cur;
                if (c + 8u < nc32) {
                    w0_cur = *(device const uint4*)(wr0 + ulong(c + 8u) * 16ul);
                    s0_cur = *(device const ushort*)(br0 + 2u * (c + 8u));
                    if (has1) {
                        w1_cur = *(device const uint4*)(wr1 + ulong(c + 8u) * 16ul);
                        s1_cur = *(device const ushort*)(br1 + 2u * (c + 8u));
                    }
                }
                const float sb00 = USE_LUT ? nv_dense_scale_lut(s0_v & 0xFFu) : nv_e4m3_scale(s0_v & 0xFFu);
                const float sb01 = USE_LUT ? nv_dense_scale_lut(s0_v >> 8)    : nv_e4m3_scale(s0_v >> 8);
                const float sb10 = has1 ? (USE_LUT ? nv_dense_scale_lut(s1_v & 0xFFu) : nv_e4m3_scale(s1_v & 0xFFu)) : 0.0f;
                const float sb11 = has1 ? (USE_LUT ? nv_dense_scale_lut(s1_v >> 8)    : nv_e4m3_scale(s1_v >> 8))    : 0.0f;
                const uint  c4   = 4u * c;

                half4 ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                if constexpr (USE_LUT) {
                    nv_dense_unpack8_h4_lut(w0_v.x, ha0, ha1); nv_dense_unpack8_h4_lut(w0_v.y, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4_lut(w1_v.x, hb0, hb1); nv_dense_unpack8_h4_lut(w1_v.y, hb2, hb3); }
                } else {
                    nv_dense_unpack8_h4(w0_v.x, ha0, ha1); nv_dense_unpack8_h4(w0_v.y, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w1_v.x, hb0, hb1); nv_dense_unpack8_h4(w1_v.y, hb2, hb3); }
                }
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < rows) {
                        const uint off = uint(m) * k_u4 + c4;
                        const uint4 x0 = load_x_gated8_a16(x4, g4, off + 0u);
                        const uint4 x1 = load_x_gated8_a16(x4, g4, off + 1u);
                        const float4 f0 = float4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                        const float4 f1 = float4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                        const float4 f2 = float4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                        const float4 f3 = float4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
                        acc0[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb00, f0, f1, f2, f3, acc0[m]);
                        if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb10, f0, f1, f2, f3, acc1[m]);
                    }
                }
                if constexpr (USE_LUT) {
                    nv_dense_unpack8_h4_lut(w0_v.z, ha0, ha1); nv_dense_unpack8_h4_lut(w0_v.w, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4_lut(w1_v.z, hb0, hb1); nv_dense_unpack8_h4_lut(w1_v.w, hb2, hb3); }
                } else {
                    nv_dense_unpack8_h4(w0_v.z, ha0, ha1); nv_dense_unpack8_h4(w0_v.w, ha2, ha3);
                    if (has1) { nv_dense_unpack8_h4(w1_v.z, hb0, hb1); nv_dense_unpack8_h4(w1_v.w, hb2, hb3); }
                }
                _Pragma("clang loop unroll(full)")
                for (int m = 0; m < MB; ++m) {
                    if (uint(m) < rows) {
                        const uint off = uint(m) * k_u4 + c4;
                        const uint4 x2 = load_x_gated8_a16(x4, g4, off + 2u);
                        const uint4 x3 = load_x_gated8_a16(x4, g4, off + 3u);
                        const float4 f0 = float4(bf_lo(x2.x), bf_hi(x2.x), bf_lo(x2.y), bf_hi(x2.y));
                        const float4 f1 = float4(bf_lo(x2.z), bf_hi(x2.z), bf_lo(x2.w), bf_hi(x2.w));
                        const float4 f2 = float4(bf_lo(x3.x), bf_hi(x3.x), bf_lo(x3.y), bf_hi(x3.y));
                        const float4 f3 = float4(bf_lo(x3.z), bf_hi(x3.z), bf_lo(x3.w), bf_hi(x3.w));
                        acc0[m] = nv_dense_dot16_h4(ha0, ha1, ha2, ha3, sb01, f0, f1, f2, f3, acc0[m]);
                        if (has1) acc1[m] = nv_dense_dot16_h4(hb0, hb1, hb2, hb3, sb11, f0, f1, f2, f3, acc1[m]);
                    }
                }
            }
        }
    } else {
        dense_nvfp4_row8_v012<MB>(wr0, br0, X, G, K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc0);
        if (has1) dense_nvfp4_row8_v012<MB>(wr1, br1, X, G, K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc1);
        return;
    }

    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint u = nc32 * 2u;
        const uint2 wv0 = uint2(*(device const packed_uint2*)(wr0 + ulong(u) * 8ul));
        const float sb0 = nv_e4m3_scale(br0[u]);
        const uint2 wv1 = has1 ? uint2(*(device const packed_uint2*)(wr1 + ulong(u) * 8ul)) : uint2(0u);
        const float sb1 = has1 ? nv_e4m3_scale(br1[u]) : 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < rows) {
                const ulong x_off = ulong(m) * K;
                const uint4 x0 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u,      x_a16, g_a16, fuse_gate);
                const uint4 x1 = load_x_gated8(X + x_off, G ? (G + x_off) : nullptr, 2u * u + 1u, x_a16, g_a16, fuse_gate);
                acc0[m] = nv_dense_dot16_u2(wv0, sb0, x0, x1, acc0[m]);
                if (has1) acc1[m] = nv_dense_dot16_u2(wv1, sb1, x0, x1, acc1[m]);
            }
        }
    }
}

#define DEFINE_DENSE_FP8_P2_V012(NAME, MB, OUT_T)                                                \
kernel void NAME(device const uchar*       w_fp8  [[buffer(0)]],                                 \
                 device const float*       scales [[buffer(1)]],                                 \
                 device const ushort*      X      [[buffer(2)]],                                 \
                 device const ushort*      G      [[buffer(3)]],                                 \
                 device OUT_T*             Y      [[buffer(4)]],                                 \
                 constant DenseGemvParams& p      [[buffer(5)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row0 = (tg.x * nsg + sg) * 2u;                                                    \
    const uint m0   = tg.y * uint(MB);                                                           \
    if (row0 >= p.out_rows || m0 >= p.num_rows) return;                                          \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    float totals[2 * (MB)];                                                                      \
    dense_row32_fp8_p2_v012<MB>(                                                                 \
        w_fp8, scales, (p.flags & 32u) != 0u, 0u, row0, p.out_rows,                              \
        X + ulong(m0) * p.in_cols, G ? (G + ulong(m0) * p.in_cols) : nullptr,                    \
        p.in_cols, (p.flags & 2u) != 0u, (p.flags & 4u) != 0u,                                   \
        (p.flags & 8u) != 0u, (p.flags & 1u) != 0u, m_valid, lane, totals);                      \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (row0 + q < p.out_rows) {                                                         \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    const ulong idx = ulong(m0 + m) * p.out_rows + row0 + q;                     \
                    if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(totals[q * (MB) + m]); \
                    else                                    Y[idx] = totals[q * (MB) + m];       \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_bf16_p2_v012_m2, 2, ushort)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_bf16_p2_v012_m4, 4, ushort)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_bf16_p2_v012_m8, 8, ushort)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_f32_p2_v012_m2,  2, float)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_f32_p2_v012_m4,  4, float)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_f32_p2_v012_m8,  8, float)

#define DEFINE_INPROJ_SPLIT_FP8_P2_V012(NAME, MB)                                                \
kernel void NAME(device const uchar*  w_main   [[buffer(0)]],                                    \
                 device const float*  s_main   [[buffer(1)]],                                    \
                 device const uchar*  w_r      [[buffer(2)]],                                    \
                 device const float*  s_r      [[buffer(3)]],                                    \
                 device const uchar*  w_sink   [[buffer(4)]],                                    \
                 device const float*  s_sink   [[buffer(5)]],                                    \
                 device const uchar*  w_kvt    [[buffer(6)]],                                    \
                 device const float*  s_kvt    [[buffer(7)]],                                    \
                 device const ushort* x_q      [[buffer(8)]],                                    \
                 device const ushort* x_k      [[buffer(9)]],                                    \
                 device const ushort* x_v      [[buffer(10)]],                                   \
                 device ushort*       out_q    [[buffer(11)]],                                   \
                 device ushort*       out_r    [[buffer(12)]],                                   \
                 device ushort*       out_gate [[buffer(13)]],                                   \
                 device ushort*       out_sink [[buffer(14)]],                                   \
                 device ushort*       out_k    [[buffer(15)]],                                   \
                 device ushort*       out_v    [[buffer(16)]],                                   \
                 device ushort*       out_kt   [[buffer(17)]],                                   \
                 device ushort*       out_vt   [[buffer(18)]],                                   \
                 constant SplitFp8InProjParams& p [[buffer(19)]],                                \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint m0 = tg.y * uint(MB);                                                             \
    const uint gr = (tg.x * nsg + sg) * 2u;                                                      \
    if (gr >= p.total_out_rows || m0 >= p.num_rows) return;                                      \
    const uint m_valid = min(uint(MB), p.num_rows - m0);                                         \
    device const uchar*  w_sel = w_main;                                                         \
    device const float*  s_sel = s_main;                                                         \
    device const ushort* X_sel = x_q;                                                            \
    device ushort*       Y_sel = out_q;                                                          \
    uint wrow_base = 0u, seg_row0 = 0u, seg_nrows = 3072u;                                       \
    bool x_a16 = (p.flags & 8u) != 0u;                                                           \
    bool w_a16 = (p.flags & 64u) != 0u;                                                          \
    bool spr   = (p.flags & 8192u) != 0u;                                                        \
    if (gr < 3072u) {                                                                            \
        seg_row0 = gr;                                                                           \
    } else if (gr < 6144u) {                                                                     \
        wrow_base = 3072u; seg_row0 = gr - 3072u; seg_nrows = 3072u; Y_sel = out_gate;           \
    } else if (gr < 7168u) {                                                                     \
        wrow_base = 6144u; seg_row0 = gr - 6144u; seg_nrows = 1024u; X_sel = x_k; Y_sel = out_k; x_a16 = (p.flags & 16u) != 0u; \
    } else if (gr < 8192u) {                                                                     \
        wrow_base = 7168u; seg_row0 = gr - 7168u; seg_nrows = 1024u; X_sel = x_v; Y_sel = out_v; x_a16 = (p.flags & 32u) != 0u; \
    } else if (gr < 8576u) {                                                                     \
        if ((p.flags & 1u) == 0u) return;                                                        \
        w_sel = w_r; s_sel = s_r; wrow_base = 0u; seg_row0 = gr - 8192u; seg_nrows = 384u;       \
        Y_sel = out_r; w_a16 = (p.flags & 128u) != 0u; spr = (p.flags & 1024u) != 0u;            \
    } else if (gr < 8600u) {                                                                     \
        if ((p.flags & 2u) == 0u) return;                                                        \
        w_sel = w_sink; s_sel = s_sink; wrow_base = 0u; seg_row0 = gr - 8576u; seg_nrows = 24u;  \
        Y_sel = out_sink; w_a16 = (p.flags & 256u) != 0u; spr = (p.flags & 2048u) != 0u;         \
    } else if (gr < 8632u) {                                                                     \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 0u; seg_row0 = gr - 8600u; seg_nrows = 32u;    \
        X_sel = x_k; Y_sel = out_kt; x_a16 = (p.flags & 16u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    } else {                                                                                     \
        if ((p.flags & 4u) == 0u) return;                                                        \
        w_sel = w_kvt; s_sel = s_kvt; wrow_base = 32u; seg_row0 = gr - 8632u; seg_nrows = 32u;   \
        X_sel = x_v; Y_sel = out_vt; x_a16 = (p.flags & 32u) != 0u; w_a16 = (p.flags & 512u) != 0u; spr = (p.flags & 4096u) != 0u; \
    }                                                                                            \
    float totals[2 * (MB)];                                                                      \
    dense_row32_fp8_p2_v012<MB>(w_sel, s_sel, spr, wrow_base, seg_row0, seg_nrows,               \
                                X_sel + ulong(m0) * p.in_cols, nullptr, p.in_cols,               \
                                x_a16, w_a16, false, false, m_valid, lane, totals);              \
    if (lane == 0u) {                                                                            \
        for (uint q = 0u; q < 2u; ++q) {                                                         \
            if (seg_row0 + q < seg_nrows) {                                                      \
                for (uint m = 0u; m < m_valid; ++m) {                                            \
                    Y_sel[ulong(m0 + m) * seg_nrows + seg_row0 + q] = f2bf(totals[q * (MB) + m]);\
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_SPLIT_FP8_P2_V012(ink_inproj_split_fp8_p2_v012_m2, 2)
DEFINE_INPROJ_SPLIT_FP8_P2_V012(ink_inproj_split_fp8_p2_v012_m4, 4)
DEFINE_INPROJ_SPLIT_FP8_P2_V012(ink_inproj_split_fp8_p2_v012_m8, 8)

#define DEFINE_DENSE_NVFP4_P2_V012(NAME, MB, OUT_T)                                              \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device OUT_T*             Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row0 = (tg.x * (nsg * 4u) + sg * 4u + (lane >> 3)) * 2u;                          \
    const uint li   = lane & 7u;                                                                 \
    const uint m0   = tg.y * uint(MB);                                                           \
    if (row0 >= p.out_rows || m0 >= p.num_rows) return;                                          \
    const uint rows         = min(uint(MB), p.num_rows - m0);                                    \
    const uint K            = p.in_cols;                                                         \
    const bool has1         = (row0 + 1u < p.out_rows);                                          \
    const uint r1           = has1 ? (row0 + 1u) : row0;                                         \
    const bool fuse_gate    = (p.flags & 1u) != 0u;                                              \
    const bool x_a16        = (p.flags & 2u) != 0u;                                              \
    const bool w_a16        = (p.flags & 4u) != 0u;                                              \
    const bool g_a16        = (p.flags & 8u) != 0u;                                              \
    const bool amax_per_row = (p.flags & 16u) != 0u;                                             \
    const bool wa           = w_a16 && ((K & 31u) == 0u);                                        \
    const bool s_even       = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);               \
    const float gs0 = nv_global_scale(amax_b[amax_per_row ? row0 : 0u], p.outer_denom) * NV_FOLD;\
    const float gs1 = has1 ? (nv_global_scale(amax_b[amax_per_row ? r1 : 0u], p.outer_denom) * NV_FOLD) : 0.0f; \
    float acc0[MB], acc1[MB];                                                                    \
    dense_nvfp4_row8_p2_v012<MB>(                                                                \
        w_nv + ulong(row0) * (K / 2u), s_e4m3 + ulong(row0) * (K / 16u),                         \
        w_nv + ulong(r1)   * (K / 2u), s_e4m3 + ulong(r1)   * (K / 16u), has1,                   \
        X + ulong(m0) * K, G ? (G + ulong(m0) * K) : nullptr,                                    \
        K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc0, acc1);                           \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s = acc0[m];                                                                   \
            s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4); \
            if (li == 0u) {                                                                      \
                const ulong idx = ulong(m0 + uint(m)) * p.out_rows + row0;                       \
                if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(s * gs0);                  \
                else                                    Y[idx] = s * gs0;                        \
            }                                                                                    \
            if (has1) {                                                                          \
                float s1 = acc1[m];                                                              \
                s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 4); \
                if (li == 0u) {                                                                  \
                    const ulong idx1 = ulong(m0 + uint(m)) * p.out_rows + r1;                    \
                    if constexpr (is_same_v<OUT_T, ushort>) Y[idx1] = f2bf(s1 * gs1);            \
                    else                                    Y[idx1] = s1 * gs1;                  \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_bf16_p2_v012_m2, 2, ushort)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_bf16_p2_v012_m4, 4, ushort)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_bf16_p2_v012_m8, 8, ushort)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_f32_p2_v012_m2,  2, float)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_f32_p2_v012_m4,  4, float)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_f32_p2_v012_m8,  8, float)

#define DEFINE_INPROJ_MAIN_NVFP4_P2_V012(NAME, MB)                                               \
kernel void NAME(device const uchar*  w_nv     [[buffer(0)]],                                    \
                 device const uchar*  s_e4m3   [[buffer(1)]],                                    \
                 device const float*  amax_b   [[buffer(2)]],                                    \
                 device const ushort* x_q      [[buffer(3)]],                                    \
                 device const ushort* x_k      [[buffer(4)]],                                    \
                 device const ushort* x_v      [[buffer(5)]],                                    \
                 device ushort*       out_q    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_k    [[buffer(8)]],                                    \
                 device ushort*       out_v    [[buffer(9)]],                                    \
                 constant InProjParams& p      [[buffer(10)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint gr0 = (tg.x * (nsg * 4u) + sg * 4u + (lane >> 3)) * 2u;                           \
    const uint li  = lane & 7u;                                                                  \
    const uint m0  = tg.y * uint(MB);                                                            \
    if (gr0 >= 8192u || m0 >= p.num_rows) return;                                                \
    const uint rows = min(uint(MB), p.num_rows - m0);                                            \
    uint sub_idx, wrow_base, seg_row0, seg_nrows;                                                \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_main_inproj_row(gr0, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,              \
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);           \
    const uint K         = p.in_cols;                                                            \
    const uint gr1       = gr0 + 1u;                                                             \
    const bool w_a16     = (p.flags & 16u) != 0u;                                                \
    const uint amax_mode = (p.flags >> 5) & 3u;                                                  \
    const uint ai0       = (amax_mode == 2u) ? gr0 : ((amax_mode == 1u) ? sub_idx : 0u);         \
    const uint ai1       = (amax_mode == 2u) ? gr1 : ((amax_mode == 1u) ? sub_idx : 0u);         \
    const float gs0      = nv_global_scale(amax_b[ai0], p.outer_denom) * NV_FOLD;                \
    const float gs1      = nv_global_scale(amax_b[ai1], p.outer_denom) * NV_FOLD;                \
    const bool wa        = w_a16 && ((K & 31u) == 0u);                                           \
    const bool s_even    = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);                  \
    float acc0[MB], acc1[MB];                                                                    \
    dense_nvfp4_row8_p2_v012<MB>(                                                                \
        w_nv + ulong(gr0) * (K / 2u), s_e4m3 + ulong(gr0) * (K / 16u),                           \
        w_nv + ulong(gr1) * (K / 2u), s_e4m3 + ulong(gr1) * (K / 16u), true,                     \
        X_sel + ulong(m0) * K, nullptr, K, x_a16, wa, s_even, false, false, rows, li, acc0, acc1); \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s0 = acc0[m];                                                                  \
            s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 4); \
            float s1 = acc1[m];                                                                  \
            s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 4); \
            if (li == 0u) {                                                                      \
                Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0 + 0u] = f2bf(s0 * gs0);         \
                Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0 + 1u] = f2bf(s1 * gs1);         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_INPROJ_MAIN_NVFP4_P2_V012(ink_inproj_main_nvfp4_p2_v012_m2, 2)
DEFINE_INPROJ_MAIN_NVFP4_P2_V012(ink_inproj_main_nvfp4_p2_v012_m4, 4)
DEFINE_INPROJ_MAIN_NVFP4_P2_V012(ink_inproj_main_nvfp4_p2_v012_m8, 8)

// ============================================================================
// 7. v0.13.0 R=1 Zero-TG 1-Step-Prefetch (`m1`) + 1-Dispatch TG-Shared Fused-Gate `wo_proj` (`48d`, 0-bit-diff!)
// ============================================================================
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_bf16_v012_m1, 1, false, ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_bf16_f32_v012_m1,  1, false, float)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_bf16_v012_m1,  1, true,  ushort)
DEFINE_DENSE_BF16_P12_V012(dense_gemv_p12_f32_v012_m1,   1, true,  float)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_bf16_v012_m1,   1, ushort)
DEFINE_DENSE_NVFP4_V012(dense_gemv_nvfp4_f32_v012_m1,    1, float)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_bf16_p2_v012_m1, 1, ushort)
DEFINE_DENSE_NVFP4_P2_V012(dense_gemv_nvfp4_f32_p2_v012_m1,  1, float)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_bf16_p2_v012_m1, 1, ushort)
DEFINE_DENSE_FP8_P2_V012(dense_gemv_fp8_f32_p2_v012_m1,  1, float)
DEFINE_INPROJ_MAIN_NVFP4_P2_V012(ink_inproj_main_nvfp4_p2_v012_m1, 1)
DEFINE_INPROJ_SPLIT_FP8_P2_V012(ink_inproj_split_fp8_p2_v012_m1, 1)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_bf16_v012_m1, 1, false)
DEFINE_INPROJ_UNIFIED_BF16_P12_V012(ink_inproj_unified_p12_v012_m1,  1, true)
DEFINE_INPROJ_UNIFIED_FP8_V012(ink_inproj_unified_fp8_v012_m1, 1)

// 7a. 1-Dispatch TG-Shared Fused-Gate NVFP4 `wo_proj` (`128T`, 16 rows/TG, `8 KiB` `s_xg[512]` -> 16 SGs/core):
//     Eliminates `pre_gate` dispatch + `DispatchToDispatch` barrier (`96d -> 48d`), computes `exp(-g)` ONCE per 16 rows!
template <int MB>
inline void dense_nvfp4_tggate_impl(device const uchar*       w_nv,
                                    device const uchar*       s_e4m3,
                                    device const float*       amax_b,
                                    device const ushort*      X,
                                    device const ushort*      G,
                                    device ushort*            Y,
                                    threadgroup uint4*        s_xg, // [512] for MB=1 (8 KiB), [1024] for MB>1 (16 KiB)
                                    constant DenseGemvParams& p,
                                    uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint TG_T    = (MB == 1) ? 128u : 512u;
    constexpr uint ROWS_TG = (MB == 1) ? 16u  : 64u;
    const uint m0 = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint rows = min(uint(MB), p.num_rows - m0);
    const uint N    = p.out_rows;
    const uint K    = p.in_cols;
    const uint row  = tg.x * ROWS_TG + sg * 4u + (lane >> 3);
    const uint li   = lane & 7u;
    const bool r_ok = (row < N);

    const bool x_a16        = (p.flags & 2u) != 0u;
    const bool w_a16        = (p.flags & 4u) != 0u;
    const bool g_a16        = (p.flags & 8u) != 0u;
    const bool amax_per_row = (p.flags & 16u) != 0u;
    const uint nc32         = K >> 5;
    const uint k_u4         = K >> 3;
    const bool wa           = w_a16 && ((K & 31u) == 0u);
    const bool s_even       = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);
    const uint r_cl         = min(row, N - 1u);
    device const uchar* wr  = w_nv   + ulong(r_cl) * (K / 2u);
    device const uchar* br  = s_e4m3 + ulong(r_cl) * (K / 16u);
    const float gs          = nv_global_scale(amax_b[amax_per_row ? r_cl : 0u], p.outer_denom) * NV_FOLD;

    float acc[MB];
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) acc[m] = 0.0f;

    // MB=1: 512 uint4s (8 KiB) -> STEP_C=128 (1 chunk for K=4096).
    // MB=2/4/8: 1024 uint4s (16 KiB) -> STEP_C=128/64/32 (1/2/4 chunks for K=4096, 36 TGs = 4x fewer exp(-g)!).
    constexpr uint STEP_C     = (MB <= 2) ? 128u : ((MB <= 4) ? 64u : 32u);
    constexpr uint SHIFT      = (MB <= 2) ? 9u   : ((MB <= 4) ? 8u  : 7u);
    constexpr uint ROW_STRIDE = 1u << SHIFT; // 512 / 256 / 128 `uint4`s
    constexpr uint MASK       = ROW_STRIDE - 1u;
    device const uint4* x4_all = (device const uint4*)X;
    device const uint4* g4_all = (device const uint4*)G;

    for (uint c0 = 0u; c0 < nc32; c0 += STEP_C) {
        const uint blk_c  = min(STEP_C, nc32 - c0);
        const uint blk_u4 = blk_c * 4u;
        const uint tot_s  = rows * ROW_STRIDE;
        if (x_a16 && g_a16) {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m   = idx >> SHIFT;
                const uint u4i = idx & MASK;
                if (u4i < blk_u4) {
                    s_xg[idx] = load_x_gated8_a16(x4_all, g4_all, uint(m0 + m) * k_u4 + c0 * 4u + u4i);
                }
            }
        } else {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m   = idx >> SHIFT;
                const uint u4i = idx & MASK;
                if (u4i < blk_u4) {
                    const ulong off = ulong(m0 + m) * K;
                    s_xg[idx] = load_x_gated8(X + off, G + off, c0 * 4u + u4i, x_a16, g_a16, true);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_ok && li < blk_c) {
            if (wa && s_even) {
                uint4  w4_cur  = *(device const uint4*)(wr + ulong(c0 + li) * 16ul);
                ushort s16_cur = *(device const ushort*)(br + 2u * (c0 + li));
                for (uint c_loc = li; c_loc < blk_c; c_loc += 8u) {
                    const uint4  w4  = w4_cur;
                    const ushort s16 = s16_cur;
                    if (c_loc + 8u < blk_c) {
                        w4_cur  = *(device const uint4*)(wr + ulong(c0 + c_loc + 8u) * 16ul);
                        s16_cur = *(device const ushort*)(br + 2u * (c0 + c_loc + 8u));
                    }
                    const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
                    const float sb1 = nv_e4m3_scale(s16 >> 8);
                    float4 w0, w1, w2, w3;
                    nv_dense_unpack8_f4(w4.x, w0, w1);
                    nv_dense_unpack8_f4(w4.y, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb0, xp[0], xp[1], acc[m]);
                        }
                    }
                    nv_dense_unpack8_f4(w4.z, w0, w1);
                    nv_dense_unpack8_f4(w4.w, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb1, xp[2], xp[3], acc[m]);
                        }
                    }
                }
            } else {
                for (uint c_loc = li; c_loc < blk_c; c_loc += 8u) {
                    const uint c = c0 + c_loc;
                    device const uchar* wp = wr + ulong(c) * 16ul;
                    const uint2 a = uint2(*(device const packed_uint2*)wp);
                    const uint2 b = uint2(*(device const packed_uint2*)(wp + 8u));
                    const uint4 w4 = uint4(a.x, a.y, b.x, b.y);
                    const ushort s16 = ushort(br[2u * c]) | (ushort(br[2u * c + 1u]) << 8);
                    const float sb0 = nv_e4m3_scale(s16 & 0xFFu);
                    const float sb1 = nv_e4m3_scale(s16 >> 8);
                    float4 w0, w1, w2, w3;
                    nv_dense_unpack8_f4(w4.x, w0, w1); nv_dense_unpack8_f4(w4.y, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb0, xp[0], xp[1], acc[m]);
                        }
                    }
                    nv_dense_unpack8_f4(w4.z, w0, w1); nv_dense_unpack8_f4(w4.w, w2, w3);
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < rows) {
                            threadgroup const uint4* xp = s_xg + uint(m) * ROW_STRIDE + 4u * c_loc;
                            acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb1, xp[2], xp[3], acc[m]);
                        }
                    }
                }
            }
        }
        if (c0 + STEP_C < nc32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r_ok) return;
    if (((K & 16u) != 0u) && (li == 0u)) {
        const uint  u  = nc32 * 2u;
        const uint2 wv = uint2(*(device const packed_uint2*)(wr + ulong(u) * 8ul));
        const float sb = nv_e4m3_scale(br[u]);
        float4 w0, w1, w2, w3;
        nv_dense_unpack8_f4(wv.x, w0, w1); nv_dense_unpack8_f4(wv.y, w2, w3);
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) {
            if (uint(m) < rows) {
                const ulong x_off = ulong(m0 + uint(m)) * K;
                const uint4 x0 = load_x_gated8(X + x_off, G + x_off, 2u * u,      x_a16, g_a16, true);
                const uint4 x1 = load_x_gated8(X + x_off, G + x_off, 2u * u + 1u, x_a16, g_a16, true);
                acc[m] = nv_dense_dot16_decoded(w0, w1, w2, w3, sb, x0, x1, acc[m]);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < rows) {
            float s = acc[m];
            s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
            if (li == 0u) Y[ulong(m0 + uint(m)) * N + row] = f2bf(s * gs);
        }
    }
}

#define DEFINE_DENSE_NVFP4_TGGATE(NAME, MB)                                                      \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device ushort*            Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup uint4 s_xg[((MB) == 1) ? 512u : 1024u];                              \
    dense_nvfp4_tggate_impl<MB>(w_nv, s_e4m3, amax_b, X, G, Y, s_xg, p, tg, tid, sg, lane);      \
}

DEFINE_DENSE_NVFP4_TGGATE(dense_gemv_nvfp4_bf16_tggate_m1, 1)

// 7b. 1-Dispatch TG-Shared Fused-Gate FP8 `wo_proj`:
//     MB=1: 256T (8 SG) x P=2 -> 16 rows/TG, 8 KiB `s_xg[512]` (1 chunk).
//     MB>1: 512T (16 SG) x P=4 -> 64 rows/TG (36 TGs = 4x fewer `exp(-g)`!), 16 KiB `s_xg[1024]` (1/2/4 chunks)!
template <int MB>
inline void dense_fp8_tggate_impl(device const uchar*       w_fp8,
                                  device const float*       row_scales,
                                  device const ushort*      X,
                                  device const ushort*      G,
                                  device ushort*            Y,
                                  threadgroup uint4*        s_xg,
                                  constant DenseGemvParams& p,
                                  uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint TG_T = (MB == 1) ? 256u : 512u;
    constexpr int  P    = (MB == 1) ? 2    : 4;
    constexpr uint NSG  = (MB == 1) ? 8u   : 16u;
    const uint m0 = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint m_valid = min(uint(MB), p.num_rows - m0);
    const uint N       = p.out_rows;
    const uint K       = p.in_cols;
    const uint k8      = K >> 3;
    const uint row0    = (tg.x * NSG + sg) * uint(P);
    const bool r0_ok   = (row0 < N);
    const bool x_a16   = (p.flags & 2u) != 0u;
    const bool w_a16   = (p.flags & 4u) != 0u;
    const bool g_a16   = (p.flags & 8u) != 0u;
    const bool spr     = (p.flags & 32u) != 0u;

    device const uchar* wr[P];
    float sc[P];
    uint  nan_m[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = min(row0 + uint(q), N - 1u);
        wr[q]    = w_fp8 + ulong(gr) * K;
        sc[q]    = row_scales[spr ? gr : 0u] * 256.0f;
        nan_m[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    constexpr uint STEP_C = (MB <= 2) ? 512u : ((MB <= 4) ? 256u : 128u);
    constexpr uint SHIFT  = (MB <= 2) ? 9u   : ((MB <= 4) ? 8u   : 7u);
    constexpr uint MASK   = STEP_C - 1u;
    device const uint4* x4_all = (device const uint4*)X;
    device const uint4* g4_all = (device const uint4*)G;

    for (uint c0 = 0u; c0 < k8; c0 += STEP_C) {
        const uint blk_c = min(STEP_C, k8 - c0);
        const uint tot_s = m_valid * STEP_C;
        if (x_a16 && g_a16) {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m  = idx >> SHIFT;
                const uint ci = idx & MASK;
                if (ci < blk_c) s_xg[idx] = load_x_gated8_a16(x4_all, g4_all, uint(m0 + m) * k8 + c0 + ci);
            }
        } else {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m  = idx >> SHIFT;
                const uint ci = idx & MASK;
                if (ci < blk_c) {
                    const ulong off = ulong(m0 + m) * K;
                    s_xg[idx] = load_x_gated8(X + off, G + off, c0 + ci, x_a16, g_a16, true);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0_ok && lane < blk_c) {
            if (w_a16) {
                uint2 w_cur[P];
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) w_cur[q] = *(device const uint2*)(wr[q] + (c0 + lane) * 8u);
                for (uint ci = lane; ci < blk_c; ci += 32u) {
                    uint2 wv[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) wv[q] = w_cur[q];
                    if (ci + 32u < blk_c) {
                        _Pragma("clang loop unroll(full)")
                        for (int q = 0; q < P; ++q) w_cur[q] = *(device const uint2*)(wr[q] + (c0 + ci + 32u) * 8u);
                    }
                    float2 a0[P], b0[P], a1[P], b1[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        nan_m[q] |= fp8_word_nan_mask(wv[q].x) | fp8_word_nan_mask(wv[q].y);
                        a0[q] = mx_e4m3_x2(wv[q].x);      b0[q] = mx_e4m3_x2(wv[q].x >> 8);
                        a1[q] = mx_e4m3_x2(wv[q].y);      b1[q] = mx_e4m3_x2(wv[q].y >> 8);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            const uint4 xv = s_xg[uint(m) * STEP_C + ci];
                            const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                            const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                            _Pragma("clang loop unroll(full)")
                            for (int q = 0; q < P; ++q) acc[q][m] += fp8_dot8_f4(a0[q], b0[q], a1[q], b1[q], x0, x1);
                        }
                    }
                }
            } else {
                for (uint ci = lane; ci < blk_c; ci += 32u) {
                    float2 a0[P], b0[P], a1[P], b1[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        const uint2 wv = uint2(*(device const packed_uint2*)(wr[q] + (c0 + ci) * 8u));
                        nan_m[q] |= fp8_word_nan_mask(wv.x) | fp8_word_nan_mask(wv.y);
                        a0[q] = mx_e4m3_x2(wv.x);      b0[q] = mx_e4m3_x2(wv.x >> 8);
                        a1[q] = mx_e4m3_x2(wv.y);      b1[q] = mx_e4m3_x2(wv.y >> 8);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            const uint4 xv = s_xg[uint(m) * STEP_C + ci];
                            const float4 x0 = float4(bf_lo(xv.x), bf_hi(xv.x), bf_lo(xv.y), bf_hi(xv.y));
                            const float4 x1 = float4(bf_lo(xv.z), bf_hi(xv.z), bf_lo(xv.w), bf_hi(xv.w));
                            _Pragma("clang loop unroll(full)")
                            for (int q = 0; q < P; ++q) acc[q][m] += fp8_dot8_f4(a0[q], b0[q], a1[q], b1[q], x0, x1);
                        }
                    }
                }
            }
        }
        if (c0 + STEP_C < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r0_ok) return;
    uint any_nan[P];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) any_nan[q] = simd_max(nan_m[q] & 0x80808080u);
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const float t = (any_nan[q] != 0u) ? as_type<float>(0x7FC00000u) : (simd_sum(acc[q][m]) * sc[q]);
                if (lane == 0u && (row0 + uint(q)) < N) {
                    Y[ulong(m0 + uint(m)) * N + row0 + uint(q)] = f2bf(t);
                }
            }
        }
    }
}

#define DEFINE_DENSE_FP8_TGGATE(NAME, MB)                                                        \
kernel void NAME(device const uchar*       w_fp8  [[buffer(0)]],                                 \
                 device const float*       scales [[buffer(1)]],                                 \
                 device const ushort*      X      [[buffer(2)]],                                 \
                 device const ushort*      G      [[buffer(3)]],                                 \
                 device ushort*            Y      [[buffer(4)]],                                 \
                 constant DenseGemvParams& p      [[buffer(5)]],                                 \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup uint4 s_xg[((MB) == 1) ? 512u : 1024u];                              \
    dense_fp8_tggate_impl<MB>(w_fp8, scales, X, G, Y, s_xg, p, tg, tid, sg, lane);               \
}

DEFINE_DENSE_FP8_TGGATE(dense_gemv_fp8_bf16_tggate_m1, 1)

// 7c. 1-Dispatch TG-Shared Fused-Gate BF16/P12 `wo_proj`:
//     MB=1: 256T (8 SG) x P=1 -> 8 rows/TG, 8 KiB `s_xg[512]`.
//     MB>1: 512T (16 SG) x P=2 -> 32 rows/TG (72 TGs = 4x fewer `exp(-g)`!), 16 KiB `s_xg[1024]`!
template <int MB, bool IS_P12>
inline void dense_bf16_p12_tggate_impl(device const uchar*       w_bytes,
                                       device const uint*        p12_aux,
                                       device const ushort*      X,
                                       device const ushort*      G,
                                       device ushort*            Y,
                                       threadgroup uint4*        s_xg,
                                       constant DenseGemvParams& p,
                                       uint2 tg, uint tid, uint sg, uint lane) {
    constexpr uint TG_T = (MB == 1) ? 256u : 512u;
    constexpr int  P    = (MB == 1) ? 1    : 2;
    constexpr uint NSG  = (MB == 1) ? 8u   : 16u;
    const uint m0 = tg.y * uint(MB);
    if (m0 >= p.num_rows) return;
    const uint m_valid = min(uint(MB), p.num_rows - m0);
    const uint N       = p.out_rows;
    const uint K       = p.in_cols;
    const uint k8      = K >> 3;
    const uint row0    = (tg.x * NSG + sg) * uint(P);
    const bool r0_ok   = (row0 < N);
    const bool x_a16   = (p.flags & 2u) != 0u;
    const bool w_a16   = (p.flags & 4u) != 0u;
    const bool g_a16   = (p.flags & 8u) != 0u;

    P12Row pr[P];
    device const ushort* wr_bf16[P];
    uint esc_pos[P];
    float acc[P][MB];
    _Pragma("clang loop unroll(full)")
    for (int q = 0; q < P; ++q) {
        const uint gr = min(row0 + uint(q), N - 1u);
        if constexpr (IS_P12) pr[q] = p12_row(w_bytes, p12_aux, N, gr, k8);
        else                  wr_bf16[q] = ((device const ushort*)w_bytes) + ulong(gr) * K;
        esc_pos[q] = 0u;
        _Pragma("clang loop unroll(full)")
        for (int m = 0; m < MB; ++m) acc[q][m] = 0.0f;
    }

    constexpr uint STEP_C = (MB <= 2) ? 512u : ((MB <= 4) ? 256u : 128u);
    constexpr uint SHIFT  = (MB <= 2) ? 9u   : ((MB <= 4) ? 8u   : 7u);
    constexpr uint MASK   = STEP_C - 1u;
    device const uint4* x4_all = (device const uint4*)X;
    device const uint4* g4_all = (device const uint4*)G;

    for (uint c0 = 0u; c0 < k8; c0 += STEP_C) {
        const uint blk_c = min(STEP_C, k8 - c0);
        const uint tot_s = m_valid * STEP_C;
        if (x_a16 && g_a16) {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m  = idx >> SHIFT;
                const uint ci = idx & MASK;
                if (ci < blk_c) s_xg[idx] = load_x_gated8_a16(x4_all, g4_all, uint(m0 + m) * k8 + c0 + ci);
            }
        } else {
            for (uint idx = tid; idx < tot_s; idx += TG_T) {
                const uint m  = idx >> SHIFT;
                const uint ci = idx & MASK;
                if (ci < blk_c) {
                    const ulong off = ulong(m0 + m) * K;
                    s_xg[idx] = load_x_gated8(X + off, G + off, c0 + ci, x_a16, g_a16, true);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0_ok && lane < blk_c) {
            if (IS_P12 || w_a16) {
                uint4 wv_cur[P];
                _Pragma("clang loop unroll(full)")
                for (int q = 0; q < P; ++q) {
                    wv_cur[q] = IS_P12 ? p12_load_chunk_mono(pr[q], c0 + lane, esc_pos[q])
                                       : *(device const uint4*)(wr_bf16[q] + (c0 + lane) * 8u);
                }
                for (uint ci = lane; ci < blk_c; ci += 32u) {
                    uint4 wv[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) wv[q] = wv_cur[q];
                    if (ci + 32u < blk_c) {
                        _Pragma("clang loop unroll(full)")
                        for (int q = 0; q < P; ++q) {
                            wv_cur[q] = IS_P12 ? p12_load_chunk_mono(pr[q], c0 + ci + 32u, esc_pos[q])
                                               : *(device const uint4*)(wr_bf16[q] + (c0 + ci + 32u) * 8u);
                        }
                    }
                    float4 w0[P], w1[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        w0[q] = float4(bf_lo(wv[q].x), bf_hi(wv[q].x), bf_lo(wv[q].y), bf_hi(wv[q].y));
                        w1[q] = float4(bf_lo(wv[q].z), bf_hi(wv[q].z), bf_lo(wv[q].w), bf_hi(wv[q].w));
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            const uint4 xv = s_xg[uint(m) * STEP_C + ci];
                            _Pragma("clang loop unroll(full)")
                            for (int q = 0; q < P; ++q) acc[q][m] += bf_dot8_decoded(w0[q], w1[q], xv);
                        }
                    }
                }
            } else {
                for (uint ci = lane; ci < blk_c; ci += 32u) {
                    float4 w0[P], w1[P];
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < P; ++q) {
                        const uint4 wv = bf_load8(wr_bf16[q] + (c0 + ci) * 8u, false);
                        w0[q] = float4(bf_lo(wv.x), bf_hi(wv.x), bf_lo(wv.y), bf_hi(wv.y));
                        w1[q] = float4(bf_lo(wv.z), bf_hi(wv.z), bf_lo(wv.w), bf_hi(wv.w));
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < MB; ++m) {
                        if (uint(m) < m_valid) {
                            const uint4 xv = s_xg[uint(m) * STEP_C + ci];
                            _Pragma("clang loop unroll(full)")
                            for (int q = 0; q < P; ++q) acc[q][m] += bf_dot8_decoded(w0[q], w1[q], xv);
                        }
                    }
                }
            }
        }
        if (c0 + STEP_C < k8) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!r0_ok) return;
    _Pragma("clang loop unroll(full)")
    for (int m = 0; m < MB; ++m) {
        if (uint(m) < m_valid) {
            _Pragma("clang loop unroll(full)")
            for (int q = 0; q < P; ++q) {
                const float t = simd_sum(acc[q][m]);
                if (lane == 0u && (row0 + uint(q)) < N) Y[ulong(m0 + uint(m)) * N + row0 + uint(q)] = f2bf(t);
            }
        }
    }
}

#define DEFINE_DENSE_BF16_P12_TGGATE(NAME, MB, IS_P12)                                           \
kernel void NAME(device const uchar*       w_bytes [[buffer(0)]],                                \
                 device const uint*        p12_aux [[buffer(1)]],                                \
                 device const ushort*      X       [[buffer(2)]],                                \
                 device const ushort*      G       [[buffer(3)]],                                \
                 device ushort*            Y       [[buffer(4)]],                                \
                 constant DenseGemvParams& p       [[buffer(5)]],                                \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup uint4 s_xg[((MB) == 1) ? 512u : 1024u];                              \
    dense_bf16_p12_tggate_impl<MB, IS_P12>(w_bytes, p12_aux, X, G, Y, s_xg, p, tg, tid, sg, lane); \
}

DEFINE_DENSE_BF16_P12_TGGATE(dense_gemv_bf16_bf16_tggate_m1, 1, false)
DEFINE_DENSE_BF16_P12_TGGATE(dense_gemv_p12_bf16_tggate_m1,  1, true)

// ============================================================================
// 8. v0.14.0 H4Lut Exact NVFP4 Dense (`R=1..8` `wo_proj` & `in_proj`, 0-bit-diff!)
//    Uses bit-exact 1 KiB `kDenseNvE2m1Pair2m14Lut` + 1 KiB `kDenseNvE4m3ScaleBits`
// ============================================================================
#define DEFINE_DENSE_NVFP4_V014(NAME, MB, OUT_T)                                                 \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device OUT_T*             Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row = tg.x * (nsg * 4u) + sg * 4u + (lane >> 3);                                  \
    const uint li  = lane & 7u;                                                                  \
    const uint m0  = tg.y * uint(MB);                                                            \
    if (row >= p.out_rows || m0 >= p.num_rows) return;                                           \
    const uint rows         = min(uint(MB), p.num_rows - m0);                                    \
    const uint K            = p.in_cols;                                                         \
    const bool fuse_gate    = (p.flags & 1u) != 0u;                                              \
    const bool x_a16        = (p.flags & 2u) != 0u;                                              \
    const bool w_a16        = (p.flags & 4u) != 0u;                                              \
    const bool g_a16        = (p.flags & 8u) != 0u;                                              \
    const bool amax_per_row = (p.flags & 16u) != 0u;                                             \
    const bool wa           = w_a16 && ((K & 31u) == 0u);                                        \
    const bool s_even       = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);               \
    const float gs          = nv_global_scale(amax_b[amax_per_row ? row : 0u], p.outer_denom) * NV_FOLD; \
    float acc[MB];                                                                               \
    dense_nvfp4_row8_v012<MB, true>(                                                             \
        w_nv + ulong(row) * (K / 2u), s_e4m3 + ulong(row) * (K / 16u),                           \
        X + ulong(m0) * K, G ? (G + ulong(m0) * K) : nullptr,                                    \
        K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc);                                  \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s = acc[m];                                                                    \
            s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4); \
            if (li == 0u) {                                                                      \
                const ulong idx = ulong(m0 + uint(m)) * p.out_rows + row;                        \
                if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(s * gs);                   \
                else                                    Y[idx] = s * gs;                         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

#define DEFINE_DENSE_NVFP4_P2_V014(NAME, MB, OUT_T)                                              \
kernel void NAME(device const uchar*       w_nv   [[buffer(0)]],                                 \
                 device const uchar*       s_e4m3 [[buffer(1)]],                                 \
                 device const float*       amax_b [[buffer(2)]],                                 \
                 device const ushort*      X      [[buffer(3)]],                                 \
                 device const ushort*      G      [[buffer(4)]],                                 \
                 device OUT_T*             Y      [[buffer(5)]],                                 \
                 constant DenseGemvParams& p      [[buffer(6)]],                                 \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint row0 = (tg.x * (nsg * 4u) + sg * 4u + (lane >> 3)) * 2u;                          \
    const uint li   = lane & 7u;                                                                 \
    const uint m0   = tg.y * uint(MB);                                                           \
    if (row0 >= p.out_rows || m0 >= p.num_rows) return;                                          \
    const uint rows         = min(uint(MB), p.num_rows - m0);                                    \
    const uint K            = p.in_cols;                                                         \
    const bool has1         = (row0 + 1u < p.out_rows);                                          \
    const uint r1           = has1 ? (row0 + 1u) : row0;                                         \
    const bool fuse_gate    = (p.flags & 1u) != 0u;                                              \
    const bool x_a16        = (p.flags & 2u) != 0u;                                              \
    const bool w_a16        = (p.flags & 4u) != 0u;                                              \
    const bool g_a16        = (p.flags & 8u) != 0u;                                              \
    const bool amax_per_row = (p.flags & 16u) != 0u;                                             \
    const bool wa           = w_a16 && ((K & 31u) == 0u);                                        \
    const bool s_even       = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);               \
    const float gs0 = nv_global_scale(amax_b[amax_per_row ? row0 : 0u], p.outer_denom) * NV_FOLD;\
    const float gs1 = has1 ? (nv_global_scale(amax_b[amax_per_row ? r1 : 0u], p.outer_denom) * NV_FOLD) : 0.0f; \
    float acc0[MB], acc1[MB];                                                                    \
    dense_nvfp4_row8_p2_v012<MB, true>(                                                          \
        w_nv + ulong(row0) * (K / 2u), s_e4m3 + ulong(row0) * (K / 16u),                         \
        w_nv + ulong(r1)   * (K / 2u), s_e4m3 + ulong(r1)   * (K / 16u), has1,                   \
        X + ulong(m0) * K, G ? (G + ulong(m0) * K) : nullptr,                                    \
        K, x_a16, wa, s_even, g_a16, fuse_gate, rows, li, acc0, acc1);                           \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s = acc0[m];                                                                   \
            s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4); \
            if (li == 0u) {                                                                      \
                const ulong idx = ulong(m0 + uint(m)) * p.out_rows + row0;                       \
                if constexpr (is_same_v<OUT_T, ushort>) Y[idx] = f2bf(s * gs0);                  \
                else                                    Y[idx] = s * gs0;                        \
            }                                                                                    \
            if (has1) {                                                                          \
                float s1 = acc1[m];                                                              \
                s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 4); \
                if (li == 0u) {                                                                  \
                    const ulong idx1 = ulong(m0 + uint(m)) * p.out_rows + r1;                    \
                    if constexpr (is_same_v<OUT_T, ushort>) Y[idx1] = f2bf(s1 * gs1);            \
                    else                                    Y[idx1] = s1 * gs1;                  \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

#define DEFINE_INPROJ_MAIN_NVFP4_P2_V014(NAME, MB)                                               \
kernel void NAME(device const uchar*  w_nv     [[buffer(0)]],                                    \
                 device const uchar*  s_e4m3   [[buffer(1)]],                                    \
                 device const float*  amax_b   [[buffer(2)]],                                    \
                 device const ushort* x_q      [[buffer(3)]],                                    \
                 device const ushort* x_k      [[buffer(4)]],                                    \
                 device const ushort* x_v      [[buffer(5)]],                                    \
                 device ushort*       out_q    [[buffer(6)]],                                    \
                 device ushort*       out_gate [[buffer(7)]],                                    \
                 device ushort*       out_k    [[buffer(8)]],                                    \
                 device ushort*       out_v    [[buffer(9)]],                                    \
                 constant InProjParams& p      [[buffer(10)]],                                   \
                 uint2 tg   [[threadgroup_position_in_grid]],                                    \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                                  \
                 uint  nsg  [[simdgroups_per_threadgroup]],                                      \
                 uint  lane [[thread_index_in_simdgroup]]) {                                     \
    const uint gr0 = (tg.x * (nsg * 4u) + sg * 4u + (lane >> 3)) * 2u;                           \
    const uint li  = lane & 7u;                                                                  \
    const uint m0  = tg.y * uint(MB);                                                            \
    if (gr0 >= 8192u || m0 >= p.num_rows) return;                                                \
    const uint rows = min(uint(MB), p.num_rows - m0);                                            \
    uint sub_idx, wrow_base, seg_row0, seg_nrows;                                                \
    device const ushort* X_sel;                                                                  \
    device ushort* Y_sel;                                                                        \
    bool x_a16;                                                                                  \
    map_main_inproj_row(gr0, x_q, x_k, x_v, out_q, out_gate, out_k, out_v, p.flags,              \
                        sub_idx, wrow_base, seg_row0, seg_nrows, X_sel, Y_sel, x_a16);           \
    const uint K         = p.in_cols;                                                            \
    const uint gr1       = gr0 + 1u;                                                             \
    const bool w_a16     = (p.flags & 16u) != 0u;                                                \
    const uint amax_mode = (p.flags >> 5) & 3u;                                                  \
    const uint ai0       = (amax_mode == 2u) ? gr0 : ((amax_mode == 1u) ? sub_idx : 0u);         \
    const uint ai1       = (amax_mode == 2u) ? gr1 : ((amax_mode == 1u) ? sub_idx : 0u);         \
    const float gs0      = nv_global_scale(amax_b[ai0], p.outer_denom) * NV_FOLD;                \
    const float gs1      = nv_global_scale(amax_b[ai1], p.outer_denom) * NV_FOLD;                \
    const bool wa        = w_a16 && ((K & 31u) == 0u);                                           \
    const bool s_even    = ((ulong(s_e4m3) & 1ul) == 0ul) && ((K & 31u) == 0u);                  \
    float acc0[MB], acc1[MB];                                                                    \
    dense_nvfp4_row8_p2_v012<MB, true>(                                                          \
        w_nv + ulong(gr0) * (K / 2u), s_e4m3 + ulong(gr0) * (K / 16u),                           \
        w_nv + ulong(gr1) * (K / 2u), s_e4m3 + ulong(gr1) * (K / 16u), true,                     \
        X_sel + ulong(m0) * K, nullptr, K, x_a16, wa, s_even, false, false, rows, li, acc0, acc1); \
    _Pragma("clang loop unroll(full)")                                                           \
    for (int m = 0; m < MB; ++m) {                                                               \
        if (uint(m) < rows) {                                                                    \
            float s0 = acc0[m];                                                                  \
            s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 4); \
            float s1 = acc1[m];                                                                  \
            s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 4); \
            if (li == 0u) {                                                                      \
                Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0 + 0u] = f2bf(s0 * gs0);         \
                Y_sel[ulong(m0 + uint(m)) * seg_nrows + seg_row0 + 1u] = f2bf(s1 * gs1);         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_DENSE_NVFP4_V014(dense_gemv_nvfp4_bf16_v014_m1,       1, ushort)
DEFINE_DENSE_NVFP4_V014(dense_gemv_nvfp4_bf16_v014_m2,       2, ushort)
DEFINE_DENSE_NVFP4_V014(dense_gemv_nvfp4_bf16_v014_m4,       4, ushort)
DEFINE_DENSE_NVFP4_V014(dense_gemv_nvfp4_bf16_v014_m8,       8, ushort)
DEFINE_DENSE_NVFP4_P2_V014(dense_gemv_nvfp4_bf16_p2_v014_m1, 1, ushort)
DEFINE_DENSE_NVFP4_P2_V014(dense_gemv_nvfp4_bf16_p2_v014_m2, 2, ushort)
DEFINE_DENSE_NVFP4_P2_V014(dense_gemv_nvfp4_bf16_p2_v014_m4, 4, ushort)
DEFINE_DENSE_NVFP4_P2_V014(dense_gemv_nvfp4_bf16_p2_v014_m8, 8, ushort)
DEFINE_INPROJ_MAIN_NVFP4_P2_V014(ink_inproj_main_nvfp4_p2_v014_m1, 1)
DEFINE_INPROJ_MAIN_NVFP4_P2_V014(ink_inproj_main_nvfp4_p2_v014_m2, 2)
DEFINE_INPROJ_MAIN_NVFP4_P2_V014(ink_inproj_main_nvfp4_p2_v014_m4, 4)
DEFINE_INPROJ_MAIN_NVFP4_P2_V014(ink_inproj_main_nvfp4_p2_v014_m8, 8)

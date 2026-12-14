// shaders/common/dyn_dq_gemv.metal — STRICT (-fno-fast-math) rows-exact DynamoQ GEMV, R = 1..16 (spec §3.2, §3.4):
//
//   y[r, n] = rA( Σ_chunks fma( Σ_{k∈chunk} q[n,k] · x~[r,k],  s[n, g(chunk)],  · ) )
//
// Kernels: dyn_dq_gemv_i8, dyn_dq_gemv_i4, dyn_dq_gemv_i2 (monomorphic per bit width; SIMT unpack of the native
// LSB-first layout, no int2b type => metal4.0) + dyn_dq_gemv_reduce (inter-threadgroup split-K combine).
//
// Bandwidth design (decode is DRAM-bound; target 400-500+ GB/s on M5 Max):
//   * Weights stream as 16-byte `uint4` chunks (16 int8 | 32 int4 | 64 int2), always inside one group (G >= 64,
//     chunks G-aligned). LG = min(8, pow2floor(chunks per simdgroup slice)) lanes per output row => 8 x 16 B =
//     one 128-byte cache line per row per step; a simdgroup holds 32/LG row-slots of NR rows each (every x~ float4 load
//     feeds NR rows). No software double-buffering (low VGPRs => high simdgroup occupancy hides DRAM latency).
//   * Each 16-B chunk is unpacked ONCE (outside the row loop) with exact two's-complement char4 byte tricks
//     (int4: 2 vector shifts per 8 values -> half4 natural order; int8: as_type -> half4; int2: 4 shifts per 16,
//     kept as char4), then per row:
//       p4 = Σ fma(float4(q4), x4, p4)   (fixed order),  pr = (p4.x + p4.y) + (p4.z + p4.w),
//       acc[r] = fma(pr, s[n, g], acc[r])                 (chunks ascending per lane)
//     then a fixed simd_shuffle_xor tree over the LG lanes (strides 1 .. LG/2 ascending).
//   * RMAX is a compile-time row bound (R = 1 has exactly NR accumulators, no row branch). The per-row operation
//     sequence above never depends on RMAX, R, NR or the batch tiling => row r of an R-row dispatch == the 1-row
//     dispatch, 0-bit (P2a).
//   * K is split (fixed per (N, K, bits) by the host — dq_gemv_sg_split / dq_gemv_split_k, NEVER from R):
//       sg_split Q in {1, 2, 4}: the 4 simdgroups of a threadgroup split one row set's K range; partials are
//         combined in threadgroup memory in ascending slice order (no extra dispatch);
//       split_k S in {1, 2, 4, 8} (grid.y): FP32 partials [S, R, N], dyn_dq_gemv_reduce sums s = 0..S-1.
//     Q is passed in mode bits [9:8] (log2 Q).
//
// Epilogue (mode bits): default y = rA(v) BF16 | DQ_MODE_OUT_F32 (FP32) | DQ_MODE_RESIDUAL (y = rA(y + rA(v))).
// Scales fp16 (default) | bf16 (kDqScaleBf16).
//
// Buffers: 0 w (uchar [N, K*bits/8]) | 1 s (ushort [N, K/G]) | 2 x~ (FP32 [R, x_stride], x_stride % 4 == 0)
//          3 y (BF16 | FP32 [R, y_stride]) | 4 part (FP32 [split_k, R, N]) | 5 DqGemvParams
//          threadgroup(0): Q x rows_per_tg x RMAX FP32 (Q > 1).
// Grid: (ceil(N / rows_per_tg), split_k) x 128 threads; rows_per_tg = (4 / Q) * (32 / LG) * NR.
//
// Phase G: R = 1..16. dyn_dq_gemv_{i8,i4,i2} serve R <= 8 (RMAX in {1,2,4,8}, identical to Phase F).
// R = 9..16: monomorphic kernels dyn_dq_gemv_r{6,8,10,12,16}_* (same NR / rows_per_tg / grid as the R <= 8 kernel).
//
// Phase O (P6O, R = 3..8, i8 / i4; DqKernels::gemv routes per (bits, Q, R) via dq_gemv_p6o_route, rollback
// DYNAMO_NO_P6O_DQ_GEMV_TGX=1): exact-R FULL_R kernels with the baseline's S / Q / LG (=> 0-bit identical rows):
//   dyn_dq_gemv_tgx_r{3..8}_*  threadgroup-staged x~ (<= 4 KiB) — measured slower everywhere (barriers), never routed;
//   dyn_dq_gemv_xr_r{3..8}_*   direct x~, native NR (routed: i8 R >= 4 / 5);
//   dyn_dq_gemv_xrn_r{3..8}_*  direct x~, alternate NR (i8 2 | i4 1; routed: every i4 R = 3..8, i8 R = 4 at Q = 1).
// DqKernels::gemv plans R > 8 as one single-pass dispatch (R <= 10) or balanced sequential waves
// (6 + (R - 6) | 8 + (R - 8); an int4 / int2 R = 8 wave with split_k == 1 runs the plain R <= 8 kernel); with
// split_k > 1 the waves share one part buffer (DqGemvParams::pad0, see dq_gemv_run) and one reduce.

// P6P (R = 1..8, i8 / i4): exact-R kernels for R = 1, 2 (`xr_r{1,2}_i8`, `xrn_r{1,2}_i4`), plus 2x-chunk unrolled
// (`OPT = 1`: `xru2_r{1,2,3}_i8`, `xrnu2_r2_i8`) with dual uint4 prefetch and same-group scale reuse (0-bit identical).

#include "dyn_dq.h"

#define DQ_GEMV_LG_MAX 8u

template <uint BITS> struct DqGemvTraits;
template <> struct DqGemvTraits<8u> { static constexpr constant uint NR = 1u; };
template <> struct DqGemvTraits<4u> { static constexpr constant uint NR = 2u; };
template <> struct DqGemvTraits<2u> { static constexpr constant uint NR = 2u; };

static inline uint dq_gemv_lg(uint chunks) {
    uint l = DQ_GEMV_LG_MAX;
    while (l > chunks && l > 1u) {
        l >>= 1;
    }
    return l;
}

static inline void dq_gemv_store(device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                 constant DqGemvParams& p, uint r, uint n, float v) {
    const ulong i = ulong(r) * ulong(p.y_stride) + n;
    if ((p.mode & DQ_MODE_OUT_F32) != 0u) {
        reinterpret_cast<device float*>(y)[i] = v;
    } else if ((p.mode & DQ_MODE_RESIDUAL) != 0u) {
        device ushort* yb = reinterpret_cast<device ushort*>(y);
        yb[i] = dq_f2bf(dq_bf16_to_f32(yb[i]) + dq_rA(v));
    } else {
        const ushort ob = dq_f2bf(v);
        reinterpret_cast<device ushort*>(y)[i] = ob;
        if ((p.mode & DQ_MODE_HC_FUSE) != 0u) {
            const float yv = dq_bf16_to_f32(ob);
            for (uint st = 0u; st < p.hc_count; ++st) {
                const ulong xi = ulong(r) * ulong(p.hc_row_stride) + ulong(st) * ulong(p.N) + n;
                hc_x[xi] = dq_hc_write_elem(hc_x[xi], yv, dq_bf16_to_f32(hc_inj[ulong(r) * ulong(p.inj_stride) + st]));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// One 16-byte chunk, unpacked ONCE per chunk (outside the row loop; exact two's complement), and its dot with x~.
//   i8 / i4: half4 in natural element order (|q| <= 128 is exact in fp16, fp16 -> fp32 exact) => the per-row body
//            is contiguous float4 x~ loads + fma, no per-row convert-from-char or swizzle.
//   i2     : char4 (half4 storage would cost ~64 VGPRs at NR = 2); x~ is swizzled to the char4 element order.
// ---------------------------------------------------------------------------------------------------------
template <uint BITS> struct DqChunk {
    half4 h[128u / BITS / 4u];  // h[j] = elements 4j .. 4j+3
};
template <> struct DqChunk<2u> {
    char4 q[16];  // q[4j + t] = elements 16j + {t, t+4, t+8, t+12}
};

static inline char4 dq_c4(uint v) { return as_type<char4>(v); }

template <uint BITS> static inline DqChunk<BITS> dq_unpack_chunk(uint4 c) {
    DqChunk<BITS> u;
    const uint w[4] = {c.x, c.y, c.z, c.w};
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 4u; ++j) {
        if constexpr (BITS == 8u) {
            u.h[j] = half4(dq_c4(w[j]));  // elements 4j .. 4j+3
        } else if constexpr (BITS == 4u) {
            // byte b holds elements 2b ([3:0]) and 2b+1 ([7:4]); arithmetic char shift sign-extends.
            const char4 lo = dq_c4((w[j] & 0x0F0F0F0Fu) << 4) >> 4;  // elements 8j + {0, 2, 4, 6}
            const char4 hi = dq_c4(w[j] & 0xF0F0F0F0u) >> 4;         // elements 8j + {1, 3, 5, 7}
            u.h[2u * j + 0u] = half4(char4(lo.x, hi.x, lo.y, hi.y));  // elements 8j + 0 .. 3
            u.h[2u * j + 1u] = half4(char4(lo.z, hi.z, lo.w, hi.w));  // elements 8j + 4 .. 7
        } else {
            u.q[4u * j + 0u] = dq_c4((w[j] & 0x03030303u) << 6) >> 6;  // elements 16j + {0, 4, 8, 12}
            u.q[4u * j + 1u] = dq_c4((w[j] & 0x0C0C0C0Cu) << 4) >> 6;  // elements 16j + {1, 5, 9, 13}
            u.q[4u * j + 2u] = dq_c4((w[j] & 0x30303030u) << 2) >> 6;  // elements 16j + {2, 6, 10, 14}
            u.q[4u * j + 3u] = dq_c4(w[j] & 0xC0C0C0C0u) >> 6;         // elements 16j + {3, 7, 11, 15}
        }
    }
    return u;
}

// out[nr] = Σ_{k∈chunk} q[nr]·x~ for NR weight rows sharing ONE pass over the chunk's x~ (each float4 of x~ is
// loaded once and feeds all NR rows). Per row: a fixed float4 fma chain over the char4 order above, then a fixed
// horizontal sum — identical for every NR / RMAX.
// XP: `device const float4*` (x~ straight from the activation buffer) or `threadgroup const float4*` (P6O TGX staged x~):
// identical fma chain / horizontal sum on identical FP32 values => identical bits.
template <uint BITS, uint NR, typename XP>
static inline void dq_chunk_dot(thread const DqChunk<BITS>* u, XP xp, thread float* out) {
    float4 p[NR];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        p[nr] = float4(0.0f);
    }
    if constexpr (BITS != 2u) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 128u / BITS / 4u; ++j) {
            const float4 a = xp[j];
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                p[nr] = fma(float4(u[nr].h[j]), a, p[nr]);
            }
        }
    } else {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 4u; ++j) {
            const float4 a = xp[4u * j];
            const float4 b = xp[4u * j + 1u];
            const float4 c = xp[4u * j + 2u];
            const float4 d = xp[4u * j + 3u];
            const float4 x0 = float4(a.x, b.x, c.x, d.x);
            const float4 x1 = float4(a.y, b.y, c.y, d.y);
            const float4 x2 = float4(a.z, b.z, c.z, d.z);
            const float4 x3 = float4(a.w, b.w, c.w, d.w);
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                p[nr] = fma(float4(u[nr].q[4u * j + 0u]), x0, p[nr]);
                p[nr] = fma(float4(u[nr].q[4u * j + 1u]), x1, p[nr]);
                p[nr] = fma(float4(u[nr].q[4u * j + 2u]), x2, p[nr]);
                p[nr] = fma(float4(u[nr].q[4u * j + 3u]), x3, p[nr]);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        out[nr] = (p[nr].x + p[nr].y) + (p[nr].z + p[nr].w);
    }
}

// RMAX is the compile-time row bound. FULL_R (default: RMAX == 1) asserts R == RMAX so every `r < R` predicate folds
// away (used by the monomorphic R = 6..16 kernels when p.R >= RMAX). MULTI_WAVE: the dispatch is one wave of a multi-wave
// R > 8 plan; with split_k > 1 DqGemvParams::pad0 = 0 | (R_total << 16) | r_off places this wave's rows in the shared
// part [S, R_total, N] (xt / y / hc_* are sliced by the host per wave). Per-(row, n) arithmetic is identical for every
// RMAX / R / FULL_R / MULTI_WAVE, so any row split is 0-bit rows-exact.
// NRX (default DqGemvTraits<BITS>::NR): weight rows per lane slot. Grid-only (rows_per_tg = (4 / Q) * (32 / LG) * NRX): every
// (row, n) runs the identical chunk schedule / fma chain / xor tree for any NRX, so a P6O XR kernel may override it.
template <uint BITS, uint RMAX, bool FULL_R = (RMAX == 1u), bool MULTI_WAVE = false, uint NRX = DqGemvTraits<BITS>::NR,
          uint OPT = 0u>
static inline void dq_gemv_run(device const uchar* w, device const ushort* s, device const float* xt, device void* y,
                               device float* part, device ushort* hc_x, device const ushort* hc_inj,
                               constant DqGemvParams& p, uint2 tg, uint sg, uint lane,
                               threadgroup float* red) {
    constexpr uint EPC = 128u / BITS;  // elements per 16-byte chunk
    constexpr uint NR = NRX;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint R = clamp(p.R, 1u, RMAX);
    const uint RB = K * BITS / 8u;  // row bytes
    const uint S = max(p.split_k, 1u);
    const uint Q = min(1u << ((p.mode >> DQ_GEMV_SG_SPLIT_SHIFT) & 3u), DQ_GEMV_SG);  // simdgroups splitting K
    const uint CPT = (RB / 16u) / S;            // chunks per threadgroup split
    const uint CPQ = CPT / Q;                   // chunks per simdgroup slice
    const uint LG = dq_gemv_lg(CPQ);
    const uint SLOTS = 32u / LG;
    const uint RSG = SLOTS * NR;                // rows per simdgroup row-group
    const uint ROWS_TG = (DQ_GEMV_SG / Q) * RSG;
    const uint qi = sg % Q;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint rl0 = (sg / Q) * RSG + slot * NR;  // first local row of this slot
    const uint n0 = tg.x * ROWS_TG + rl0;
    const uint c0 = tg.y * CPT + qi * CPQ;
    const uint c1 = c0 + CPQ;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);

    float acc[NR][RMAX];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            acc[nr][r] = 0.0f;
        }
    }

    if constexpr (OPT == 0u) {
        for (uint c = c0 + li; c < c1; c += LG) {
            const uint k0 = c * EPC;
            const uint g = k0 / G;
            DqChunk<BITS> u[NR];
            float sc[NR];
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                const uint n = n0 + nr;
                const bool ok = n < N;
                const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(RB) + ulong(c) * 16ul)
                                    : uint4(0u);
                sc[nr] = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
                u[nr] = dq_unpack_chunk<BITS>(wv);
            }
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < RMAX; ++r) {
                if (FULL_R || r < R) {
                    device const float4* xp =
                        reinterpret_cast<device const float4*>(xt + ulong(r) * ulong(p.x_stride) + k0);
                    float d[NR];
                    dq_chunk_dot<BITS, NR>(u, xp, d);
                    _Pragma("clang loop unroll(full)")
                    for (uint nr = 0u; nr < NR; ++nr) {
                        acc[nr][r] = fma(d[nr], sc[nr], acc[nr][r]);
                    }
                }
            }
        }
    } else {
        // OPT == 1u: 2x-chunk unroll with dual uint4 prefetch and same-group scale reuse (exact ascending chunk order).
        uint c = c0 + li;
        for (; c + LG < c1; c += 2u * LG) {
            const uint c1_i = c + LG;
            const uint k0_0 = c * EPC;
            const uint k0_1 = c1_i * EPC;
            const uint g0 = k0_0 / G;
            const uint g1 = k0_1 / G;
            uint4 wv0[NR], wv1[NR];
            float sc0[NR], sc1[NR];
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                const uint n = n0 + nr;
                const bool ok = n < N;
                const ulong wr = ulong(n) * ulong(RB);
                const ulong sr = ulong(n) * ulong(KG);
                wv0[nr] = ok ? *reinterpret_cast<device const uint4*>(w + wr + ulong(c) * 16ul) : uint4(0u);
                wv1[nr] = ok ? *reinterpret_cast<device const uint4*>(w + wr + ulong(c1_i) * 16ul) : uint4(0u);
                sc0[nr] = ok ? dq_scale(s[sr + g0], bf) : 0.0f;
                sc1[nr] = ok ? ((g1 == g0) ? sc0[nr] : dq_scale(s[sr + g1], bf)) : 0.0f;
            }
            {
                DqChunk<BITS> u[NR];
                _Pragma("clang loop unroll(full)")
                for (uint nr = 0u; nr < NR; ++nr) {
                    u[nr] = dq_unpack_chunk<BITS>(wv0[nr]);
                }
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < RMAX; ++r) {
                    if (FULL_R || r < R) {
                        device const float4* xp =
                            reinterpret_cast<device const float4*>(xt + ulong(r) * ulong(p.x_stride) + k0_0);
                        float d[NR];
                        dq_chunk_dot<BITS, NR>(u, xp, d);
                        _Pragma("clang loop unroll(full)")
                        for (uint nr = 0u; nr < NR; ++nr) {
                            acc[nr][r] = fma(d[nr], sc0[nr], acc[nr][r]);
                        }
                    }
                }
            }
            {
                DqChunk<BITS> u[NR];
                _Pragma("clang loop unroll(full)")
                for (uint nr = 0u; nr < NR; ++nr) {
                    u[nr] = dq_unpack_chunk<BITS>(wv1[nr]);
                }
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < RMAX; ++r) {
                    if (FULL_R || r < R) {
                        device const float4* xp =
                            reinterpret_cast<device const float4*>(xt + ulong(r) * ulong(p.x_stride) + k0_1);
                        float d[NR];
                        dq_chunk_dot<BITS, NR>(u, xp, d);
                        _Pragma("clang loop unroll(full)")
                        for (uint nr = 0u; nr < NR; ++nr) {
                            acc[nr][r] = fma(d[nr], sc1[nr], acc[nr][r]);
                        }
                    }
                }
            }
        }
        if (c < c1) {
            const uint k0 = c * EPC;
            const uint g = k0 / G;
            DqChunk<BITS> u[NR];
            float sc[NR];
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                const uint n = n0 + nr;
                const bool ok = n < N;
                const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(RB) + ulong(c) * 16ul)
                                    : uint4(0u);
                sc[nr] = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
                u[nr] = dq_unpack_chunk<BITS>(wv);
            }
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < RMAX; ++r) {
                if (FULL_R || r < R) {
                    device const float4* xp =
                        reinterpret_cast<device const float4*>(xt + ulong(r) * ulong(p.x_stride) + k0);
                    float d[NR];
                    dq_chunk_dot<BITS, NR>(u, xp, d);
                    _Pragma("clang loop unroll(full)")
                    for (uint nr = 0u; nr < NR; ++nr) {
                        acc[nr][r] = fma(d[nr], sc[nr], acc[nr][r]);
                    }
                }
            }
        }
    }

    // Fixed xor tree over the LG lanes of the slot (LG is simdgroup-uniform).
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < RMAX; ++r) {
            if (FULL_R || r < R) {
                float v = acc[nr][r];
                for (uint o = 1u; o < LG; o <<= 1) {
                    v += simd_shuffle_xor(v, ushort(o));
                }
                acc[nr][r] = v;
            }
        }
    }

    if (Q > 1u) {  // threadgroup-uniform
        if (li == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < RMAX; ++r) {
                    red[(qi * ROWS_TG + rl0 + nr) * RMAX + r] = acc[nr][r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qi != 0u) {
            return;
        }
        // Slices combined in ascending order: v = p_0 + p_1 + ... + p_{Q-1}.
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < RMAX; ++r) {
                float v = acc[nr][r];
                for (uint qq = 1u; qq < Q; ++qq) {
                    v += red[(qq * ROWS_TG + rl0 + nr) * RMAX + r];
                }
                acc[nr][r] = v;
            }
        }
    }
    if (li != 0u) {
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        const uint n = n0 + nr;
        if (n < N) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < RMAX; ++r) {
                if (FULL_R || r < R) {
                    if (S == 1u) {
                        dq_gemv_store(y, hc_x, hc_inj, p, r, n, acc[nr][r]);
                    } else if constexpr (MULTI_WAVE) {
                        const uint R_total = p.pad0 != 0u ? (p.pad0 >> 16) : R;
                        const uint r_off = p.pad0 & 0xFFFFu;
                        part[(ulong(tg.y) * ulong(R_total) + ulong(r_off + r)) * ulong(N) + n] = acc[nr][r];
                    } else {
                        part[(ulong(tg.y) * ulong(R) + r) * ulong(N) + n] = acc[nr][r];
                    }
                }
            }
        }
    }
}

// R <= 8 (RMAX in {1, 2, 4, 8}; identical instantiation set to the pre-Phase-G kernel => no VGPR change).
template <uint BITS>
static inline void dq_gemv_impl_r8(device const uchar* w, device const ushort* s, device const float* xt,
                                   device void* y, device float* part, device ushort* hc_x,
                                   device const ushort* hc_inj, constant DqGemvParams& p, uint2 tg, uint sg,
                                   uint lane, threadgroup float* red) {
    const uint R = p.R;
    if (R <= 1u) {
        dq_gemv_run<BITS, 1u>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    } else if (R == 2u) {
        dq_gemv_run<BITS, 2u>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    } else if (R <= 4u) {
        dq_gemv_run<BITS, 4u>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    } else {
        dq_gemv_run<BITS, 8u>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    }
}

#define DQ_GEMV_KERNEL(SUF, BITS, CALL)                                                                              \
    kernel void dyn_dq_gemv_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],       \
                                  device const float* xt [[buffer(2)]], device void* y [[buffer(3)]],              \
                                  device float* part [[buffer(4)]], device ushort* hc_x [[buffer(5)]],             \
                                  device const ushort* hc_inj [[buffer(6)]],                                       \
                                  constant DqGemvParams& p [[buffer(7)]],                                          \
                                  threadgroup float* red [[threadgroup(0)]],                                       \
                                  uint2 tg [[threadgroup_position_in_grid]],                                       \
                                  uint sg [[simdgroup_index_in_threadgroup]],                                      \
                                  uint lane [[thread_index_in_simdgroup]]) {                                       \
        CALL(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);                                               \
    }

// Monomorphic single-pass kernels (RMAX fixed per kernel, no row ladder). One uniform branch on p.R >= RMAX selects the
// FULL_R body in which every row predicate folds away.
template <uint BITS, uint RMAX>
static inline void dq_gemv_mono_impl(device const uchar* w, device const ushort* s, device const float* xt,
                                     device void* y, device float* part, device ushort* hc_x,
                                     device const ushort* hc_inj, constant DqGemvParams& p, uint2 tg, uint sg,
                                     uint lane, threadgroup float* red) {
    if (p.R >= RMAX) {
        dq_gemv_run<BITS, RMAX, true, true>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    } else {
        dq_gemv_run<BITS, RMAX, false, true>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);
    }
}

#define DQ_CALL_R8_8 dq_gemv_impl_r8<8u>
#define DQ_CALL_R8_4 dq_gemv_impl_r8<4u>
#define DQ_CALL_R8_2 dq_gemv_impl_r8<2u>
#define DQ_CALL_M6_I8 dq_gemv_mono_impl<8u, 6u>
#define DQ_CALL_M6_I4 dq_gemv_mono_impl<4u, 6u>
#define DQ_CALL_M6_I2 dq_gemv_mono_impl<2u, 6u>
#define DQ_CALL_M8_I8 dq_gemv_mono_impl<8u, 8u>
#define DQ_CALL_M8_I4 dq_gemv_mono_impl<4u, 8u>
#define DQ_CALL_M8_I2 dq_gemv_mono_impl<2u, 8u>
#define DQ_CALL_M10_I8 dq_gemv_mono_impl<8u, 10u>
#define DQ_CALL_M10_I4 dq_gemv_mono_impl<4u, 10u>
#define DQ_CALL_M10_I2 dq_gemv_mono_impl<2u, 10u>
#define DQ_CALL_M12_I8 dq_gemv_mono_impl<8u, 12u>
#define DQ_CALL_M12_I4 dq_gemv_mono_impl<4u, 12u>
#define DQ_CALL_M12_I2 dq_gemv_mono_impl<2u, 12u>
#define DQ_CALL_M16_I8 dq_gemv_mono_impl<8u, 16u>
#define DQ_CALL_M16_I4 dq_gemv_mono_impl<4u, 16u>
#define DQ_CALL_M16_I2 dq_gemv_mono_impl<2u, 16u>

// R = 1..8 (production small-R kernels; Phase-F instantiation set).
DQ_GEMV_KERNEL(i8, 8u, DQ_CALL_R8_8)
DQ_GEMV_KERNEL(i4, 4u, DQ_CALL_R8_4)
DQ_GEMV_KERNEL(i2, 2u, DQ_CALL_R8_2)
// Monomorphic RMAX = 6 | 8 | 10 | 12 | 16 (single-pass or a wave of DqKernels::gemv's balanced multi-wave plan).
DQ_GEMV_KERNEL(r6_i8, 8u, DQ_CALL_M6_I8)
DQ_GEMV_KERNEL(r6_i4, 4u, DQ_CALL_M6_I4)
DQ_GEMV_KERNEL(r6_i2, 2u, DQ_CALL_M6_I2)
DQ_GEMV_KERNEL(r8_i8, 8u, DQ_CALL_M8_I8)
DQ_GEMV_KERNEL(r8_i4, 4u, DQ_CALL_M8_I4)
DQ_GEMV_KERNEL(r8_i2, 2u, DQ_CALL_M8_I2)
DQ_GEMV_KERNEL(r10_i8, 8u, DQ_CALL_M10_I8)
DQ_GEMV_KERNEL(r10_i4, 4u, DQ_CALL_M10_I4)
DQ_GEMV_KERNEL(r10_i2, 2u, DQ_CALL_M10_I2)
DQ_GEMV_KERNEL(r12_i8, 8u, DQ_CALL_M12_I8)
DQ_GEMV_KERNEL(r12_i4, 4u, DQ_CALL_M12_I4)
DQ_GEMV_KERNEL(r12_i2, 2u, DQ_CALL_M12_I2)
DQ_GEMV_KERNEL(r16_i8, 8u, DQ_CALL_M16_I8)
DQ_GEMV_KERNEL(r16_i4, 4u, DQ_CALL_M16_I4)
DQ_GEMV_KERNEL(r16_i2, 2u, DQ_CALL_M16_I2)

// ---------------------------------------------------------------------------------------------------------------------
// P6O TGX: threadgroup-staged x~, monomorphic R = 3..8 (FULL_R), i8 / i4 — dyn_dq_gemv_tgx_r{3..8}_{i8,i4}.
//
// Same N / K / S / Q / LG / NR / rows_per_tg / grid as the R <= 8 kernel (host-chosen, never from R), and the same per-lane
// chunk schedule c = c0 + j * LG + li (j ascending), written as a threadgroup-uniform step loop (steps = ceil(CPQ / LG);
// lanes with c >= c1 skip the fma exactly as the baseline loop never visits them). Per step, the x~ window of every slice
// qi (LG consecutive chunks = one contiguous K segment of LG * EPC floats per row) is loaded cooperatively by the 128
// threads into threadgroup memory ONCE (instead of 4 / Q simdgroups x 32 / LG slots re-reading it from device memory) in
// row batches of RB = min(R, 1024 / (Q * LG * EPC)) rows (<= 4 KiB staging), then each lane runs the identical
// dq_chunk_dot fma chain / horizontal sum and acc = fma(pr, s, acc) on the staged copy (exact FP32 values). Rows are
// independent accumulators, so the row batching never changes any row's operation sequence. The xor tree, the Q > 1
// combine (aliased onto the staging buffer behind a barrier) and dq_gemv_store / split-K part writes are the baseline's
// => row t of an R-row TGX pass == the 1-row baseline dispatch at t, 0-bit.
//
// threadgroup(0): max(RB * Q * LG * EPC, Q > 1 ? Q * rows_per_tg * R : 0) FP32 (host: dq_gemv_tgx_tg_bytes).
// ---------------------------------------------------------------------------------------------------------------------
#define DQ_GEMV_TGX_STAGE_FLOATS 1024u  // 4 KiB staging budget

template <uint BITS, uint R>
static inline void dq_gemv_tgx_run(device const uchar* w, device const ushort* s, device const float* xt, device void* y,
                                   device float* part, device ushort* hc_x, device const ushort* hc_inj,
                                   constant DqGemvParams& p, uint2 tg, uint sg, uint lane, uint tid,
                                   threadgroup float* tgm) {
    constexpr uint EPC = 128u / BITS;  // elements per 16-byte chunk
    constexpr uint NR = DqGemvTraits<BITS>::NR;
    const uint N = p.N;
    const uint K = p.K;
    const uint G = p.G;
    const uint RB = K * BITS / 8u;  // row bytes
    const uint S = max(p.split_k, 1u);
    const uint Q = min(1u << ((p.mode >> DQ_GEMV_SG_SPLIT_SHIFT) & 3u), DQ_GEMV_SG);
    const uint CPT = (RB / 16u) / S;
    const uint CPQ = CPT / Q;
    const uint LG = dq_gemv_lg(CPQ);
    const uint SLOTS = 32u / LG;
    const uint RSG = SLOTS * NR;
    const uint ROWS_TG = (DQ_GEMV_SG / Q) * RSG;
    const uint qi = sg % Q;
    const uint slot = lane / LG;
    const uint li = lane % LG;
    const uint rl0 = (sg / Q) * RSG + slot * NR;
    const uint n0 = tg.x * ROWS_TG + rl0;
    const uint cb = tg.y * CPT;  // first chunk of this threadgroup's split
    const uint c0 = cb + qi * CPQ;
    const uint c1 = c0 + CPQ;
    const uint KG = K / G;
    const bool bf = dq_scale_is_bf16(p.mode);

    // Staging geometry (all powers of two): WF floats per (row, slice) window, QWF per staged row, RBT rows per batch.
    const uint WF = LG * EPC;
    const uint QWF = Q * WF;
    const uint RBT = max(1u, min(R, DQ_GEMV_TGX_STAGE_FLOATS / QWF));
    const uint wf_log = ctz(WF);
    const uint qwf_log = ctz(QWF);
    const uint steps = (CPQ + LG - 1u) / LG;
    threadgroup float4* xs4 = reinterpret_cast<threadgroup float4*>(tgm);

    float acc[NR][R];
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < R; ++r) {
            acc[nr][r] = 0.0f;
        }
    }

    for (uint j = 0u; j < steps; ++j) {  // threadgroup-uniform trip count (barriers inside)
        const uint c = c0 + j * LG + li;
        const bool act = c < c1;
        const uint k0 = c * EPC;
        const uint g = k0 / G;
        DqChunk<BITS> u[NR];
        float sc[NR];
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            const uint n = n0 + nr;
            const bool ok = act && n < N;
            const uint4 wv = ok ? *reinterpret_cast<device const uint4*>(w + ulong(n) * ulong(RB) + ulong(c) * 16ul)
                                : uint4(0u);
            sc[nr] = ok ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
            u[nr] = dq_unpack_chunk<BITS>(wv);
        }
        for (uint b0 = 0u; b0 < R; b0 += RBT) {
            const uint nb = min(RBT, R - b0);
            if (j != 0u || b0 != 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);  // previous batch fully consumed
            }
            // Cooperative load: xs[rr][qq][o] = x~[b0 + rr, (cb + qq * CPQ + j * LG) * EPC + o] (0 past the slice end).
            const uint cnt4 = (nb << qwf_log) >> 2;
            for (uint i4 = tid; i4 < cnt4; i4 += DQ_GEMV_SG * 32u) {
                const uint f = i4 << 2;
                const uint rr = f >> qwf_log;
                const uint rem = f & (QWF - 1u);
                const uint qq = rem >> wf_log;
                const uint o = rem & (WF - 1u);
                const uint cs = cb + qq * CPQ;            // slice start chunk
                const uint cc = cs + j * LG + o / EPC;    // chunk of this float4
                float4 v = float4(0.0f);
                if (cc < cs + CPQ) {
                    v = *reinterpret_cast<device const float4*>(xt + ulong(b0 + rr) * ulong(p.x_stride) +
                                                                ulong(cc) * EPC + (o & (EPC - 1u)));
                }
                xs4[i4] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act) {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < R; ++r) {
                    if (r >= b0 && r < b0 + nb) {  // threadgroup-uniform
                        threadgroup const float4* xp = reinterpret_cast<threadgroup const float4*>(
                            tgm + ((((r - b0) * Q + qi) << wf_log) + li * EPC));
                        float d[NR];
                        dq_chunk_dot<BITS, NR>(u, xp, d);
                        _Pragma("clang loop unroll(full)")
                        for (uint nr = 0u; nr < NR; ++nr) {
                            acc[nr][r] = fma(d[nr], sc[nr], acc[nr][r]);
                        }
                    }
                }
            }
        }
    }

    // Fixed xor tree over the LG lanes of the slot (identical to dq_gemv_run).
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < R; ++r) {
            float v = acc[nr][r];
            for (uint o = 1u; o < LG; o <<= 1) {
                v += simd_shuffle_xor(v, ushort(o));
            }
            acc[nr][r] = v;
        }
    }

    if (Q > 1u) {  // threadgroup-uniform; `red` aliases the staging buffer
        threadgroup float* red = tgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup is done reading the last staged batch
        if (li == 0u) {
            _Pragma("clang loop unroll(full)")
            for (uint nr = 0u; nr < NR; ++nr) {
                _Pragma("clang loop unroll(full)")
                for (uint r = 0u; r < R; ++r) {
                    red[(qi * ROWS_TG + rl0 + nr) * R + r] = acc[nr][r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qi != 0u) {
            return;
        }
        // Slices combined in ascending order: v = p_0 + p_1 + ... + p_{Q-1}.
        _Pragma("clang loop unroll(full)")
        for (uint nr = 0u; nr < NR; ++nr) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < R; ++r) {
                float v = acc[nr][r];
                for (uint qq = 1u; qq < Q; ++qq) {
                    v += red[(qq * ROWS_TG + rl0 + nr) * R + r];
                }
                acc[nr][r] = v;
            }
        }
    }
    if (li != 0u) {
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint nr = 0u; nr < NR; ++nr) {
        const uint n = n0 + nr;
        if (n < N) {
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < R; ++r) {
                if (S == 1u) {
                    dq_gemv_store(y, hc_x, hc_inj, p, r, n, acc[nr][r]);
                } else {
                    part[(ulong(tg.y) * ulong(R) + r) * ulong(N) + n] = acc[nr][r];
                }
            }
        }
    }
}

#define DQ_GEMV_TGX_KERNEL(SUF, BITS, RR)                                                                            \
    kernel void dyn_dq_gemv_tgx_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],   \
                                      device const float* xt [[buffer(2)]], device void* y [[buffer(3)]],          \
                                      device float* part [[buffer(4)]], device ushort* hc_x [[buffer(5)]],         \
                                      device const ushort* hc_inj [[buffer(6)]],                                   \
                                      constant DqGemvParams& p [[buffer(7)]],                                      \
                                      threadgroup float* tgm [[threadgroup(0)]],                                   \
                                      uint2 tg [[threadgroup_position_in_grid]],                                   \
                                      uint sg [[simdgroup_index_in_threadgroup]],                                  \
                                      uint lane [[thread_index_in_simdgroup]],                                     \
                                      uint tid [[thread_index_in_threadgroup]]) {                                  \
        dq_gemv_tgx_run<BITS, RR>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, tid, tgm);                     \
    }

DQ_GEMV_TGX_KERNEL(r3_i8, 8u, 3u)
DQ_GEMV_TGX_KERNEL(r4_i8, 8u, 4u)
DQ_GEMV_TGX_KERNEL(r5_i8, 8u, 5u)
DQ_GEMV_TGX_KERNEL(r6_i8, 8u, 6u)
DQ_GEMV_TGX_KERNEL(r7_i8, 8u, 7u)
DQ_GEMV_TGX_KERNEL(r8_i8, 8u, 8u)
DQ_GEMV_TGX_KERNEL(r3_i4, 4u, 3u)
DQ_GEMV_TGX_KERNEL(r4_i4, 4u, 4u)
DQ_GEMV_TGX_KERNEL(r5_i4, 4u, 5u)
DQ_GEMV_TGX_KERNEL(r6_i4, 4u, 6u)
DQ_GEMV_TGX_KERNEL(r7_i4, 4u, 7u)
DQ_GEMV_TGX_KERNEL(r8_i4, 4u, 8u)

// ---------------------------------------------------------------------------------------------------------------------
// P6O XR: direct-x~ exact-R kernels dyn_dq_gemv_xr_r{3..8}_{i8,i4} (native NR) and dyn_dq_gemv_xrn_r{3..8}_{i8,i4}
// (alternate NR: i8 2, i4 1). ONE instantiation dq_gemv_run<BITS, R, FULL_R = true, false, NR> (no RMAX ladder, no runtime
// row predicates, no dual-FULL_R branch) => straight-line R-row body. Same S / Q / LG as the baseline (host), grid from
// the kernel's NR. threadgroup(0): dq_gemv_r16_tg_bytes(rows_per_tg, Q, R).
// ---------------------------------------------------------------------------------------------------------------------
#define DQ_GEMV_XR_KERNEL(SUF, BITS, RR, NRK)                                                                         \
    kernel void dyn_dq_gemv_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],        \
                                  device const float* xt [[buffer(2)]], device void* y [[buffer(3)]],               \
                                  device float* part [[buffer(4)]], device ushort* hc_x [[buffer(5)]],              \
                                  device const ushort* hc_inj [[buffer(6)]],                                        \
                                  constant DqGemvParams& p [[buffer(7)]],                                           \
                                  threadgroup float* red [[threadgroup(0)]],                                        \
                                  uint2 tg [[threadgroup_position_in_grid]],                                        \
                                  uint sg [[simdgroup_index_in_threadgroup]],                                       \
                                  uint lane [[thread_index_in_simdgroup]]) {                                        \
        dq_gemv_run<BITS, RR, true, false, NRK>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);             \
    }

DQ_GEMV_XR_KERNEL(xr_r3_i8, 8u, 3u, 1u)
DQ_GEMV_XR_KERNEL(xr_r4_i8, 8u, 4u, 1u)
DQ_GEMV_XR_KERNEL(xr_r5_i8, 8u, 5u, 1u)
DQ_GEMV_XR_KERNEL(xr_r6_i8, 8u, 6u, 1u)
DQ_GEMV_XR_KERNEL(xr_r7_i8, 8u, 7u, 1u)
DQ_GEMV_XR_KERNEL(xr_r8_i8, 8u, 8u, 1u)
DQ_GEMV_XR_KERNEL(xr_r3_i4, 4u, 3u, 2u)
DQ_GEMV_XR_KERNEL(xr_r4_i4, 4u, 4u, 2u)
DQ_GEMV_XR_KERNEL(xr_r5_i4, 4u, 5u, 2u)
DQ_GEMV_XR_KERNEL(xr_r6_i4, 4u, 6u, 2u)
DQ_GEMV_XR_KERNEL(xr_r7_i4, 4u, 7u, 2u)
DQ_GEMV_XR_KERNEL(xr_r8_i4, 4u, 8u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r3_i8, 8u, 3u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r4_i8, 8u, 4u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r5_i8, 8u, 5u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r6_i8, 8u, 6u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r7_i8, 8u, 7u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r8_i8, 8u, 8u, 2u)
DQ_GEMV_XR_KERNEL(xrn_r3_i4, 4u, 3u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r4_i4, 4u, 4u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r5_i4, 4u, 5u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r6_i4, 4u, 6u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r7_i4, 4u, 7u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r8_i4, 4u, 8u, 1u)

// P6P verified winners: exact-R R = 1, 2 (`xr_r{1,2}_i8`, `xrn_r{1,2}_i4`) and 2x-chunk unrolled
// (`xru2_r{1,2,3}_i8`, `xrnu2_r2_i8`). All 0-bit identical to baseline R = 1.
#define DQ_GEMV_XRO_KERNEL(SUF, BITS, RR, NRK, OPTK)                                                                  \
    kernel void dyn_dq_gemv_##SUF(device const uchar* w [[buffer(0)]], device const ushort* s [[buffer(1)]],        \
                                  device const float* xt [[buffer(2)]], device void* y [[buffer(3)]],               \
                                  device float* part [[buffer(4)]], device ushort* hc_x [[buffer(5)]],              \
                                  device const ushort* hc_inj [[buffer(6)]],                                        \
                                  constant DqGemvParams& p [[buffer(7)]],                                           \
                                  threadgroup float* red [[threadgroup(0)]],                                        \
                                  uint2 tg [[threadgroup_position_in_grid]],                                        \
                                  uint sg [[simdgroup_index_in_threadgroup]],                                       \
                                  uint lane [[thread_index_in_simdgroup]]) {                                        \
        dq_gemv_run<BITS, RR, true, false, NRK, OPTK>(w, s, xt, y, part, hc_x, hc_inj, p, tg, sg, lane, red);       \
    }

DQ_GEMV_XR_KERNEL(xr_r1_i8, 8u, 1u, 1u)
DQ_GEMV_XR_KERNEL(xr_r2_i8, 8u, 2u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r1_i4, 4u, 1u, 1u)
DQ_GEMV_XR_KERNEL(xrn_r2_i4, 4u, 2u, 1u)
DQ_GEMV_XRO_KERNEL(xru2_r1_i8, 8u, 1u, 1u, 1u)
DQ_GEMV_XRO_KERNEL(xru2_r2_i8, 8u, 2u, 1u, 1u)
DQ_GEMV_XRO_KERNEL(xru2_r3_i8, 8u, 3u, 1u, 1u)
DQ_GEMV_XRO_KERNEL(xrnu2_r2_i8, 8u, 2u, 2u, 1u)

// Split-K combine: v = part[0] + part[1] + ... (s ascending), then the GEMV epilogue.
// Grid (ceil(N / 256), R) x 256 threads. Buffers: 0 part | 1 y | 2 hc_x | 3 hc_inj | 4 DqGemvParams.
kernel void dyn_dq_gemv_reduce(device const float* part [[buffer(0)]], device void* y [[buffer(1)]],
                               device ushort* hc_x [[buffer(2)]], device const ushort* hc_inj [[buffer(3)]],
                               constant DqGemvParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint n = tg.x * 256u + tid;
    const uint r = tg.y;
    const uint R = clamp(p.R, 1u, 16u);
    if (n >= p.N || r >= R) {
        return;
    }
    const uint S = max(p.split_k, 1u);
    float v = part[ulong(r) * ulong(p.N) + n];
    for (uint s = 1u; s < S; ++s) {
        v += part[(ulong(s) * ulong(R) + r) * ulong(p.N) + n];
    }
    dq_gemv_store(y, hc_x, hc_inj, p, r, n, v);
}

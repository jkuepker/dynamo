// shaders/common/dyn_fitq_gemv.metal — STRICT (-fno-fast-math by file name) rows-exact FITQ GEMV (spec §2.3.2).
//
//   y[r, :] = σ_out ⊙ Ĥ_rot_out( (W~ x'_r) * unit * f16(s_row) ),   r = 0..R-1, R = 1..8
//
// Kernels (one monomorphic kernel per code, never a runtime switch):
//   dyn_fitq_gemv_{t2,t2p5,t3,t3p5,t4,t5,t6,plain8}   main GEMV (+ fused epilogue when split_k == 1)
//   dyn_fitq_gemv_combine                             split-K combine (s ascending) + the same epilogue
//   dyn_fitq_decode_{t2,..,t6}                         debug/property-test dump of the decoded u8 codes [N, K]
//
// Threadgroup = 8 simdgroups x 16 output rows = 128 rows (one rot_out block); grid (ceil(N/128), split_k).
// Lane l: tile row n = l & 15, half kh = l >> 4 owns 8 codes per 16x16 tile (dyn_fitq.h). Per row r (innermost
// loop, identical code for every R): acc_r = fma(q_j - c, x'_r[k_j], acc_r) over tiles ascending, j = 0..7
// ascending; then acc_r += simd_shuffle_xor(acc_r, 16). Row r depends only on x'_r, the weights and the fixed
// per-lane FMA order => row r of an R-row dispatch == the 1-row dispatch, 0-bit (P2a).
// Epilogue: y~ = (acc * unit) * f16(s_row[n]) (two FP32 multiplies, this order) -> threadgroup staging [8][128]
// (plain stores, no butterflies) -> one simdgroup per row: Ĥ_128 (register/shuffle, IEEE 1/sqrt(128)) -> σ_out ->
// RNE BF16 (or Residual: rA(y + rA(v))). rot_out = 1 (lm_head / drafter): per-row epilogue, optional FP32 out.
//
// Buffers: 0 streams (u32 tiles | plain8 u8 [N, K]) | 1 s_row fp16 [N] | 2 out_signs u32 | 3 x' FP32 [R, x_stride]
//          4 y (BF16 | FP32) [R, y_stride] | 5 part FP32 [split_k, R, N] | 6 DynFitqGemvParams.

#include "dyn_fitq.h"
#include "dyn_wht.h"

struct DynFitqGemvParams {
    uint  N;
    uint  K;
    uint  R;          // 1..8
    uint  x_stride;   // FP32 elements, multiple of 4
    uint  y_stride;   // elements
    uint  rot_out;    // 128 | 1
    uint  split_k;    // 1 | 2 | 4 | 8 (divides K/16), fixed per shape at load
    uint  flags;      // bit0: FP32 output (rot_out == 1 only); bit1: Residual epilogue (BF16)
    float unit;
    uint  pad0, pad1, pad2;
};

#define DYN_GEMV_OUT_F32 1u
#define DYN_GEMV_RESIDUAL 2u

// Store the staged y~ [R][128] of block nb (shared by the GEMV and the split-K combine).
static inline void dyn_fitq_gemv_store(threadgroup const float* buf, device const uint* out_signs, device void* y,
                                       constant DynFitqGemvParams& p, uint nb, uint sg, uint lane) {
    const uint R = min(p.R, 8u);
    if (sg >= R) {
        return;
    }
    const uint r = sg;
    const uint n0 = nb * 128u;
    device float* yf = reinterpret_cast<device float*>(y) + ulong(r) * ulong(p.y_stride);
    device ushort* yb = reinterpret_cast<device ushort*>(y) + ulong(r) * ulong(p.y_stride);
    const bool out_f32 = (p.flags & DYN_GEMV_OUT_F32) != 0u;
    const bool residual = (p.flags & DYN_GEMV_RESIDUAL) != 0u;
    if (p.rot_out == 128u) {
        float v[4];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = buf[r * 128u + 4u * lane + i];
        }
        dyn_wht_sg<128u, true>(v, lane);
        const uint sb = dyn_wht_lane_sign_bits<128u>(out_signs, n0, lane);
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 4u; ++i) {
            const uint n = n0 + 4u * lane + i;
            const float o = dyn_sign_apply(v[i], (sb >> i) & 1u);
            if (out_f32) {
                yf[n] = o;
            } else if (residual) {
                yb[n] = dyn_f2bf(dyn_bf2f(yb[n]) + dyn_rA(o));
            } else {
                yb[n] = dyn_f2bf(o);
            }
        }
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        const uint nl = lane + 32u * i;
        const uint n = n0 + nl;
        if (n < p.N) {
            const float o = buf[r * 128u + nl];
            if (out_f32) {
                yf[n] = o;
            } else if (residual) {
                yb[n] = dyn_f2bf(dyn_bf2f(yb[n]) + dyn_rA(o));
            } else {
                yb[n] = dyn_f2bf(o);
            }
        }
    }
}

template <int CT>
static inline void dyn_fitq_gemv_impl(device const uint* streams, device const ushort* s_row,
                                      device const uint* out_signs, device const float* xr, device void* y,
                                      device float* part, constant DynFitqGemvParams& p, uint2 tg, uint sg,
                                      uint lane, threadgroup float* buf) {
    const uint N = p.N;
    const uint K = p.K;
    const uint R = min(p.R, 8u);
    const uint KT = K / 16u;
    const uint S = max(p.split_k, 1u);
    const uint kt0 = tg.y * (KT / S);
    const uint kt1 = kt0 + KT / S;
    const uint nt = tg.x * 8u + sg;
    const bool active = nt * 16u < N;
    const uint kh = lane >> 4;
    float acc[8];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] = 0.0f;
    }
    if (active) {
        const float c = fitq_centre<CT>();
        const FitqLaneMap m = fitq_lane_map<CT>(lane);
        for (uint kt = kt0; kt < kt1; ++kt) {
            const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nt, kt, m, lane);
            float w[8];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 8u; ++j) {
                w[j] = float(fitq_byte(v, j)) - c;
            }
            const uint k = kt * 16u + 8u * kh;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 8u; ++r) {
                if (r < R) {
                    device const float4* xp =
                        reinterpret_cast<device const float4*>(xr + ulong(r) * ulong(p.x_stride) + k);
                    const float4 a = xp[0];
                    const float4 b = xp[1];
                    float s = acc[r];
                    s = fma(w[0], a.x, s);
                    s = fma(w[1], a.y, s);
                    s = fma(w[2], a.z, s);
                    s = fma(w[3], a.w, s);
                    s = fma(w[4], b.x, s);
                    s = fma(w[5], b.y, s);
                    s = fma(w[6], b.z, s);
                    s = fma(w[7], b.w, s);
                    acc[r] = s;
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            acc[r] += simd_shuffle_xor(acc[r], ushort(16));
        }
    }
    const uint n = nt * 16u + (lane & 15u);
    if (S > 1u) {
        if (active && kh == 0u) {
            for (uint r = 0u; r < R; ++r) {
                part[(ulong(tg.y) * ulong(R) + ulong(r)) * ulong(N) + ulong(n)] = acc[r];
            }
        }
        return;
    }
    if (p.rot_out == 1u) {
        // rot_out == 1: every 16-row tile is independent, so each lane writes its own element directly (same
        // `(acc * unit) * s_row` value and the same store/residual semantics as dyn_fitq_gemv_store) — no staging
        // buffer and no threadgroup barrier. `active` implies n < N (N % 16 == 0).
        if (active && kh == 0u) {
            const float sr = fitq_f16(s_row[n]);
            const bool out_f32 = (p.flags & DYN_GEMV_OUT_F32) != 0u;
            const bool residual = (p.flags & DYN_GEMV_RESIDUAL) != 0u;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 8u; ++r) {
                if (r < R) {
                    const float o = (acc[r] * p.unit) * sr;
                    if (out_f32) {
                        reinterpret_cast<device float*>(y)[ulong(r) * ulong(p.y_stride) + n] = o;
                    } else {
                        device ushort* yb = reinterpret_cast<device ushort*>(y) + ulong(r) * ulong(p.y_stride);
                        yb[n] = residual ? dyn_f2bf(dyn_bf2f(yb[n]) + dyn_rA(o)) : dyn_f2bf(o);
                    }
                }
            }
        }
        return;
    }
    if (active && kh == 0u) {
        const float sr = fitq_f16(s_row[n]);
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            if (r < R) {
                buf[r * 128u + sg * 16u + (lane & 15u)] = (acc[r] * p.unit) * sr;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dyn_fitq_gemv_store(buf, out_signs, y, p, tg.x, sg, lane);
}

// rot_out == 1 GEMV (packed codes): 4 simdgroups x 16 rows = 64 rows per threadgroup (grid (ceil(N/64), split_k)),
// no staging buffer, no threadgroup memory, no barrier; R == 8 is a compile-time specialisation (no `r < R` tests
// in the K loop). Per-lane FMA order, shuffle reduction, split-K partial layout and the final `(acc * unit) * s_row`
// store are IDENTICAL to dyn_fitq_gemv_impl => bit-identical output (and combine-compatible `part`).
template <int CT, uint RFIX>
static inline void dyn_fitq_gemv_ro1_impl(device const uint* streams, device const ushort* s_row,
                                          device const float* xr, device void* y, device float* part,
                                          constant DynFitqGemvParams& p, uint2 tg, uint sg, uint lane) {
    const uint N = p.N;
    const uint K = p.K;
    constexpr uint R = RFIX;  // compile-time row count: rows r >= RFIX are dead code after the full unroll
    const uint KT = K / 16u;
    const uint S = max(p.split_k, 1u);
    const uint kt0 = tg.y * (KT / S);
    const uint kt1 = kt0 + KT / S;
    const uint nt = tg.x * 4u + sg;
    if (nt * 16u >= N) {
        return;  // uniform per simdgroup; no threadgroup barrier below
    }
    const uint kh = lane >> 4;
    float acc[8];
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] = 0.0f;
    }
    const float c = fitq_centre<CT>();
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    for (uint kt = kt0; kt < kt1; ++kt) {
        const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nt, kt, m, lane);
        float w[8];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0u; j < 8u; ++j) {
            w[j] = float(fitq_byte(v, j)) - c;
        }
        const uint k = kt * 16u + 8u * kh;
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            if (r < R) {
                device const float4* xp = reinterpret_cast<device const float4*>(xr + ulong(r) * ulong(p.x_stride) + k);
                const float4 a = xp[0];
                const float4 b = xp[1];
                float s = acc[r];
                s = fma(w[0], a.x, s);
                s = fma(w[1], a.y, s);
                s = fma(w[2], a.z, s);
                s = fma(w[3], a.w, s);
                s = fma(w[4], b.x, s);
                s = fma(w[5], b.y, s);
                s = fma(w[6], b.z, s);
                s = fma(w[7], b.w, s);
                acc[r] = s;
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] += simd_shuffle_xor(acc[r], ushort(16));
    }
    if (kh != 0u) {
        return;
    }
    const uint n = nt * 16u + (lane & 15u);
    if (S > 1u) {
        for (uint r = 0u; r < R; ++r) {
            part[(ulong(tg.y) * ulong(R) + ulong(r)) * ulong(N) + ulong(n)] = acc[r];
        }
        return;
    }
    const float sr = fitq_f16(s_row[n]);
    const bool out_f32 = (p.flags & DYN_GEMV_OUT_F32) != 0u;
    const bool residual = (p.flags & DYN_GEMV_RESIDUAL) != 0u;
    _Pragma("clang loop unroll(full)")
    for (uint r = 0u; r < 8u; ++r) {
        if (r < R) {
            const float o = (acc[r] * p.unit) * sr;
            if (out_f32) {
                reinterpret_cast<device float*>(y)[ulong(r) * ulong(p.y_stride) + n] = o;
            } else {
                device ushort* yb = reinterpret_cast<device ushort*>(y) + ulong(r) * ulong(p.y_stride);
                yb[n] = residual ? dyn_f2bf(dyn_bf2f(yb[n]) + dyn_rA(o)) : dyn_f2bf(o);
            }
        }
    }
}

#define DYN_FITQ_GEMV_RO1_KERNEL(SUF, CT)                                                                        \
    kernel void dyn_fitq_gemv_ro1_##SUF(device const uint* streams [[buffer(0)]],                               \
                                        device const ushort* s_row [[buffer(1)]],                               \
                                        device const uint* out_signs [[buffer(2)]],                             \
                                        device const float* xr [[buffer(3)]], device void* y [[buffer(4)]],     \
                                        device float* part [[buffer(5)]],                                       \
                                        constant DynFitqGemvParams& p [[buffer(6)]],                            \
                                        uint2 tg [[threadgroup_position_in_grid]],                              \
                                        uint sg [[simdgroup_index_in_threadgroup]],                             \
                                        uint lane [[thread_index_in_simdgroup]]) {                              \
        switch (min(p.R, 8u)) {                                                                                  \
            case 1u: dyn_fitq_gemv_ro1_impl<CT, 1u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 2u: dyn_fitq_gemv_ro1_impl<CT, 2u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 3u: dyn_fitq_gemv_ro1_impl<CT, 3u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 4u: dyn_fitq_gemv_ro1_impl<CT, 4u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 5u: dyn_fitq_gemv_ro1_impl<CT, 5u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 6u: dyn_fitq_gemv_ro1_impl<CT, 6u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            case 7u: dyn_fitq_gemv_ro1_impl<CT, 7u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;      \
            default: dyn_fitq_gemv_ro1_impl<CT, 8u>(streams, s_row, xr, y, part, p, tg, sg, lane); break;     \
        }                                                                                                        \
    }

DYN_FITQ_GEMV_RO1_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_GEMV_RO1_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_GEMV_RO1_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_GEMV_RO1_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_GEMV_RO1_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_GEMV_RO1_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_GEMV_RO1_KERNEL(t6, DYN_FITQ_CT_T6)

// Coalesced row-major plain8 GEMV: all 32 lanes read consecutive 8-byte chunks along K (256-B cacheline bursts)
// for each row n = nt*16 + nr. Deterministic per-row FMA + simd_sum order preserves R = 1..8 rows-exactness.
static inline void dyn_fitq_gemv_plain8_impl(device const uchar* u8, device const ushort* s_row,
                                             device const uint* out_signs, device const float* xr, device void* y,
                                             device float* part, constant DynFitqGemvParams& p, uint2 tg, uint sg,
                                             uint lane, threadgroup float* buf) {
    const uint N = p.N;
    const uint K = p.K;
    const uint R = min(p.R, 8u);
    const uint KT = K / 16u;
    const uint S = max(p.split_k, 1u);
    const uint k0 = (tg.y * (KT / S)) * 16u;
    const uint k1 = k0 + (KT / S) * 16u;
    const uint nt = tg.x * 8u + sg;
    for (uint nr = 0u; nr < 16u; ++nr) {
        const uint n = nt * 16u + nr;
        if (n >= N) {
            break;
        }
        float acc[8];
        _Pragma("clang loop unroll(full)")
        for (uint r = 0u; r < 8u; ++r) {
            acc[r] = 0.0f;
        }
        device const uchar* wrow = u8 + ulong(n) * ulong(K);
        for (uint k = k0 + lane * 8u; k < k1; k += 256u) {
            const uint2 v = *reinterpret_cast<device const uint2*>(wrow + k);
            float w[8];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0u; j < 8u; ++j) {
                w[j] = float(fitq_byte(v, j)) - 128.0f;
            }
            for (uint r = 0u; r < R; ++r) {
                device const float4* xp =
                    reinterpret_cast<device const float4*>(xr + ulong(r) * ulong(p.x_stride) + k);
                const float4 a = xp[0];
                const float4 b = xp[1];
                float s = acc[r];
                s = fma(w[0], a.x, s);
                s = fma(w[1], a.y, s);
                s = fma(w[2], a.z, s);
                s = fma(w[3], a.w, s);
                s = fma(w[4], b.x, s);
                s = fma(w[5], b.y, s);
                s = fma(w[6], b.z, s);
                s = fma(w[7], b.w, s);
                acc[r] = s;
            }
        }
        for (uint r = 0u; r < R; ++r) {
            acc[r] = simd_sum(acc[r]);
        }
        if (lane == 0u) {
            if (S > 1u) {
                for (uint r = 0u; r < R; ++r) {
                    part[(ulong(tg.y) * ulong(R) + ulong(r)) * ulong(N) + ulong(n)] = acc[r];
                }
            } else {
                const float sr = fitq_f16(s_row[n]);
                for (uint r = 0u; r < R; ++r) {
                    buf[r * 128u + sg * 16u + nr] = (acc[r] * p.unit) * sr;
                }
            }
        }
    }
    if (S > 1u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dyn_fitq_gemv_store(buf, out_signs, y, p, tg.x, sg, lane);
}

#define DYN_FITQ_GEMV_KERNEL(SUF, CT)                                                                            \
    kernel void dyn_fitq_gemv_##SUF(device const uint* streams [[buffer(0)]],                                   \
                                    device const ushort* s_row [[buffer(1)]],                                   \
                                    device const uint* out_signs [[buffer(2)]],                                 \
                                    device const float* xr [[buffer(3)]], device void* y [[buffer(4)]],         \
                                    device float* part [[buffer(5)]],                                           \
                                    constant DynFitqGemvParams& p [[buffer(6)]],                                \
                                    uint2 tg [[threadgroup_position_in_grid]],                                  \
                                    uint sg [[simdgroup_index_in_threadgroup]],                                 \
                                    uint lane [[thread_index_in_simdgroup]]) {                                  \
        threadgroup float buf[8u * 128u];                                                                        \
        dyn_fitq_gemv_impl<CT>(streams, s_row, out_signs, xr, y, part, p, tg, sg, lane, buf);                  \
    }

DYN_FITQ_GEMV_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_GEMV_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_GEMV_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_GEMV_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_GEMV_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_GEMV_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_GEMV_KERNEL(t6, DYN_FITQ_CT_T6)

kernel void dyn_fitq_gemv_plain8(device const uint* streams [[buffer(0)]],
                                 device const ushort* s_row [[buffer(1)]],
                                 device const uint* out_signs [[buffer(2)]],
                                 device const float* xr [[buffer(3)]], device void* y [[buffer(4)]],
                                 device float* part [[buffer(5)]],
                                 constant DynFitqGemvParams& p [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8u * 128u];
    dyn_fitq_gemv_plain8_impl(reinterpret_cast<device const uchar*>(streams), s_row, out_signs, xr, y, part, p, tg, sg,
                              lane, buf);
}

// Split-K combine: acc = Σ_{s ascending} part[s, r, n]; then the identical epilogue. Grid ceil(N/128) x 256.
kernel void dyn_fitq_gemv_combine(device const float* part [[buffer(0)]], device const ushort* s_row [[buffer(1)]],
                                  device const uint* out_signs [[buffer(2)]], device void* y [[buffer(3)]],
                                  constant DynFitqGemvParams& p [[buffer(4)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8u * 128u];
    const uint R = min(p.R, 8u);
    const uint S = max(p.split_k, 1u);
    for (uint idx = tid; idx < R * 128u; idx += 256u) {
        const uint r = idx >> 7;
        const uint n = tg * 128u + (idx & 127u);
        if (n < p.N) {
            float acc = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                acc += part[(ulong(s) * ulong(R) + ulong(r)) * ulong(p.N) + ulong(n)];
            }
            buf[idx] = (acc * p.unit) * fitq_f16(s_row[n]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dyn_fitq_gemv_store(buf, out_signs, y, p, tg, sg, lane);
}

// Decoded-code dump (P3a): one simdgroup per 16x16 tile, out u8 [N, K] row-major. Grid (N/16)*(K/16) x 32.
struct DynFitqDecodeParams {
    uint N, K, pad0, pad1;
};

template <int CT>
static inline void dyn_fitq_decode_impl(device const uint* streams, device uchar* out, constant DynFitqDecodeParams& p,
                                        uint tg, uint lane) {
    const uint KT = p.K / 16u;
    const uint nt = tg / KT;
    const uint kt = tg % KT;
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint2 v = fitq_fetch_tile_sg<CT>(streams, p.K, nt, kt, m, lane);
    device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(nt * 16u + (lane & 15u)) * ulong(p.K) + kt * 16u +
                                                        8u * (lane >> 4));
    *dst = v;
}

#define DYN_FITQ_DECODE_KERNEL(SUF, CT)                                                                          \
    kernel void dyn_fitq_decode_##SUF(device const uint* streams [[buffer(0)]], device uchar* out [[buffer(1)]], \
                                      constant DynFitqDecodeParams& p [[buffer(2)]],                            \
                                      uint tg [[threadgroup_position_in_grid]],                                 \
                                      uint lane [[thread_index_in_simdgroup]]) {                                \
        dyn_fitq_decode_impl<CT>(streams, out, p, tg, lane);                                                    \
    }

DYN_FITQ_DECODE_KERNEL(t2, DYN_FITQ_CT_T2)
DYN_FITQ_DECODE_KERNEL(t2p5, DYN_FITQ_CT_T2P5)
DYN_FITQ_DECODE_KERNEL(t3, DYN_FITQ_CT_T3)
DYN_FITQ_DECODE_KERNEL(t3p5, DYN_FITQ_CT_T3P5)
DYN_FITQ_DECODE_KERNEL(t4, DYN_FITQ_CT_T4)
DYN_FITQ_DECODE_KERNEL(t5, DYN_FITQ_CT_T5)
DYN_FITQ_DECODE_KERNEL(t6, DYN_FITQ_CT_T6)

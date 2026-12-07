#pragma once

// shaders/common/dyn_fitq.h — FITQ v1.0 device primitives shared by every `dyn_fitq_*` kernel (lane `p6b-kernels`).
//
// Spec: docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §2.2.1 (container / decode), §2.3 (kernels).
// Integer-only + explicitly IEEE operations => bit-identical under -ffast-math and -fno-fast-math TUs.
// Family-agnostic (AGENTS.md §2.3): no model constants here. Every helper is `static inline` and prefixed
// `fitq_` / `dyn_` so the shared AIR never collides with Inkling / Qwen4 symbols at metallib link time.
//
// Packed trellis codes (all 7 FITQ packed codes decode to u8, spec R6):
//   streams u32 [N/16][K/16][W], W = WC (coarse) + WF (fine) words per 16x16 tile; tile value index
//   v = 16*(n%16) + k%16, 4-value step t = v/4 (64 steps per tile, a 256-value cyclic ring).
//   x_t   = window(coarse, B_c = 32*WC bits, end = (t+1)*KS, L)    MSB-first: bit x = bit 31-(x&31) of word x>>5,
//           cyclic (tail-biting) over B_c; t3p5 (L = 24) reads a 32-bit window and shifts it right by 8.
//   mono  (t2/t2p5/t3): r = (x*K_syav[t&3] & 0x87878787)*0x11 + x*K_syav[t&3]                     (mod 2^32)
//   split (t3p5..t6)  : r = SC*coarse_{q2|q3}(x, t&3) + DELTA*fine(t)    (per byte lane, never carries)
//   q[4t + j] = byte_j(r) (little-endian byte order).
//   W~[n,k] = (q - c)*unit*f16(s_row[n]), c = C256/256 (exact in FP32).
// plain8 / int8row: offset-binary u8 with centre 128: v = u8 - 128 == (int8)(u8 ^ 0x80).
//
// NAX staging (spec §2.3.3): packed codes stage `q - z_ct` as int8 (z_ct keeps every value in int8 range);
// the FP32 epilogue subtracts Δc * Σ_k rA(x'_k) with Δc = c - z_ct.
//
// | code  | CT | L  | KS | WC | WF | F | SC | DELTA | C256  (c)            | q range | z_ct | Δc          |
// | t2    | 0  | 32 | 8  | 16 | 0  | - | -  | -     | 32347 (126.35546875) | 0..255  | 128  | -1.64453125 |
// | t2p5  | 1  | 32 | 10 | 20 | 0  | - | -  | -     | 32347                | 0..255  | 128  | -1.64453125 |
// | t3    | 2  | 32 | 12 | 24 | 0  | - | -  | -     | 32347                | 0..255  | 128  | -1.64453125 |
// | t3p5  | 3  | 24 | 6  | 12 | 16 | 2 | 1  | 4     | 5376  (21.0)         | 0..42   | 21   | 0           |
// | t4    | 4  | 32 | 8  | 16 | 16 | 2 | 1  | 4     | 7296  (28.5)         | 0..57   | 28   | 0.5         |
// | t5    | 5  | 32 | 8  | 16 | 24 | 3 | 4  | 7     | 29312 (114.5)        | 0..229  | 114  | 0.5         |
// | t6    | 6  | 32 | 8  | 16 | 32 | 4 | 4  | 3     | 28800 (112.5)        | 0..225  | 112  | 0.5         |
// | plain8| 7  |    |    |    |    |   |    |       | 32768 (128.0)        | 0..255  | 128  | 0           |
// t3p5 uses coarse_q2; t4/t5/t6 use coarse_q3. Host twin: src/kernels/fitq_kernels.hpp (FitqCodeInfo).

#include <metal_stdlib>

#include "dyn_wht.h"

using namespace metal;

// Code-type indices (host: CT = uint8_t(dynamo::FitqCode) - 1 for T2..Plain8).
#define DYN_FITQ_CT_T2     0
#define DYN_FITQ_CT_T2P5   1
#define DYN_FITQ_CT_T3     2
#define DYN_FITQ_CT_T3P5   3
#define DYN_FITQ_CT_T4     4
#define DYN_FITQ_CT_T5     5
#define DYN_FITQ_CT_T6     6
#define DYN_FITQ_CT_PLAIN8 7

template <int CT> struct FitqTraits;

#define DYN_FITQ_TRAITS(CT_, L_, KS_, WC_, WF_, F_, SC_, DELTA_, C256_, Z_, SPLIT_, Q2_, PLAIN_) \
    template <> struct FitqTraits<CT_> {                                                         \
        static constexpr constant uint L     = L_;                                               \
        static constexpr constant uint KS    = KS_;                                              \
        static constexpr constant uint WC    = WC_;                                              \
        static constexpr constant uint WF    = WF_;                                              \
        static constexpr constant uint W     = WC_ + WF_;                                        \
        static constexpr constant uint F     = F_;                                               \
        static constexpr constant uint SC    = SC_;                                              \
        static constexpr constant uint DELTA = DELTA_;                                           \
        static constexpr constant int  C256  = C256_;                                            \
        static constexpr constant int  Z     = Z_;                                               \
        static constexpr constant bool SPLIT = SPLIT_;                                           \
        static constexpr constant bool Q2    = Q2_;                                              \
        static constexpr constant bool PLAIN = PLAIN_;                                           \
    };

//               CT  L   KS  WC  WF  F  SC DELTA C256   Z    SPLIT  Q2     PLAIN
DYN_FITQ_TRAITS(0, 32, 8,  16, 0,  0, 0, 0,    32347, 128, false, false, false)  // t2
DYN_FITQ_TRAITS(1, 32, 10, 20, 0,  0, 0, 0,    32347, 128, false, false, false)  // t2p5
DYN_FITQ_TRAITS(2, 32, 12, 24, 0,  0, 0, 0,    32347, 128, false, false, false)  // t3
DYN_FITQ_TRAITS(3, 24, 6,  12, 16, 2, 1, 4,    5376,  21,  true,  true,  false)  // t3p5
DYN_FITQ_TRAITS(4, 32, 8,  16, 16, 2, 1, 4,    7296,  28,  true,  false, false)  // t4
DYN_FITQ_TRAITS(5, 32, 8,  16, 24, 3, 4, 7,    29312, 114, true,  false, false)  // t5
DYN_FITQ_TRAITS(6, 32, 8,  16, 32, 4, 4, 3,    28800, 112, true,  false, false)  // t6
DYN_FITQ_TRAITS(7, 0,  0,  0,  0,  0, 0, 0,    32768, 128, false, false, true)   // plain8
#undef DYN_FITQ_TRAITS

// Exact code centre c = C256 / 256 (power-of-two division: exact in every math mode).
template <int CT> static inline float fitq_centre() { return float(FitqTraits<CT>::C256) * 0.00390625f; }

// Δc = c - z_ct (exact: |Δc| * 256 < 2^24).
template <int CT> static inline float fitq_delta_c() {
    return float(FitqTraits<CT>::C256 - 256 * FitqTraits<CT>::Z) * 0.00390625f;
}

// ---------------------------------------------------------------------------------------------------------
// Scalar trellis primitives (spec §2.2.1; integer-only)
// ---------------------------------------------------------------------------------------------------------
static inline uint fitq_syav_k(uint ph) {
    return ph == 0u ? 0x229C08B7u : ph == 1u ? 0x1721C301u : ph == 2u ? 0x1CBE79B1u : 0xEF93FDEDu;
}
static inline uint fitq_split_k0(uint ph) {
    return ph == 0u ? 0xA4B0A0D3u : ph == 1u ? 0x56A38BFBu : ph == 2u ? 0x67BC822Du : 0xED744423u;
}
static inline uint fitq_split_k1(uint ph) {
    return ph == 0u ? 0xCA260199u : ph == 1u ? 0xE0A3BAE7u : ph == 2u ? 0x30541CA5u : 0x6764AA37u;
}

// Monolithic (t2/t2p5/t3) step decode: 4 bytes of r = q[4t .. 4t+3].
static inline uint fitq_syav(uint x, uint ph) {
    const uint r1 = x * fitq_syav_k(ph);
    return (r1 & 0x87878787u) * 0x11u + r1;
}

// Split-code coarse values (per byte lane: q2 in 0..30, q3 in 0..45).
static inline uint fitq_coarse_q2(uint x, uint ph) {
    const uint a = x * fitq_split_k0(ph);
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}
static inline uint fitq_coarse_q3(uint x, uint ph) {
    const uint a = x * fitq_split_k0(ph);
    const uint b = x * fitq_split_k1(ph);
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

// 32 MSB-first stream bits starting at bit `off` of word w0 (continuing into w1).
static inline uint fitq_window(uint w0, uint w1, uint off) {
    return off == 0u ? w0 : ((w0 << off) | (w1 >> (32u - off)));
}

// Fine values of step t (F bits per value, per byte lane j) from the tile's fine words (thread-local copy).
template <uint F> static inline uint fitq_fine(thread const uint* wf, uint t) {
    if (F == 2u) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    } else if (F == 4u) {
        const uint u = wf[t >> 1];
        return (t & 1u) != 0u ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    } else if (F == 3u) {
        const uint g = t >> 3, s = t & 7u;
        const uint u0 = wf[3u * g], u1 = wf[3u * g + 1u], u2 = wf[3u * g + 2u];
        switch (s) {
            case 0u: return u0 & 0x07070707u;
            case 1u: return (u0 >> 3) & 0x07070707u;
            case 2u: return u1 & 0x07070707u;
            case 3u: return (u1 >> 3) & 0x07070707u;
            case 4u: return u2 & 0x07070707u;
            case 5u: return (u2 >> 3) & 0x07070707u;
            case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    return 0u;
}

// Exact IEEE fp16 -> fp32 (subnormals / Inf / NaN exact; integer-only => identical in every math mode).
static inline float fitq_f16(ushort h) {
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
        const uint p = 31u - clz(m);  // MSB position 0..9
        f = s | ((p + 103u) << 23) | ((m << (23u - p)) & 0x7FFFFFu);
    }
    return as_type<float>(f);
}

// ±1 sign bit `idx` (bit idx&31 of word idx>>5, set <=> sigma = -1; spec §0.1).
static inline uint fitq_sign(device const uint* bits, uint idx) { return (bits[idx >> 5] >> (idx & 31u)) & 1u; }

// Exact sign flip (sign-bit XOR, never a multiply).
static inline float dyn_sign_apply(float v, uint bit) { return as_type<float>(as_type<uint>(v) ^ (bit << 31)); }

// BF16 <-> FP32 (integer RNE; NaN quieted) — identical in every math mode.
static inline float dyn_bf2f(ushort b) { return as_type<float>(uint(b) << 16); }
static inline ushort dyn_f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
static inline float dyn_rA(float f) { return dyn_bf2f(dyn_f2bf(f)); }

// ---------------------------------------------------------------------------------------------------------
// Simdgroup-cooperative 16x16 tile decoder (zero threadgroup memory; one coalesced load per tile).
// Lane l: row n = l & 15, half kh = l >> 4 decodes steps t0 = 4n + 2kh and t0 + 1, i.e. the 8 values at
// k = 8kh .. 8kh + 7 of tile row n. Result: .x bytes j = q[k = 8kh + j], .y bytes j = q[k = 8kh + 4 + j].
// Every lane MUST call it (simd_shuffle) — callers keep the loop simdgroup-uniform.
// ---------------------------------------------------------------------------------------------------------
struct FitqLaneMap {
    uint j00, j10, off0;  // step t0: first / next coarse word, bit offset
    uint j01, j11, off1;  // step t0 + 1
    uint n, kh;
};

template <int CT> static inline FitqLaneMap fitq_lane_map(uint lane) {
    typedef FitqTraits<CT> Tr;
    FitqLaneMap m;
    m.n = lane & 15u;
    m.kh = lane >> 4;
    if constexpr (Tr::PLAIN) {
        m.j00 = m.j10 = m.off0 = m.j01 = m.j11 = m.off1 = 0u;
        return m;
    }
    const uint bc = 32u * Tr::WC;  // B_c = 64 * KS
    const uint t0 = 4u * m.n + 2u * m.kh;
    const uint s0 = ((t0 + 1u) * Tr::KS + bc - Tr::L) % bc;
    const uint s1 = ((t0 + 2u) * Tr::KS + bc - Tr::L) % bc;
    m.j00 = s0 >> 5;
    m.j10 = (m.j00 + 1u < Tr::WC) ? m.j00 + 1u : 0u;
    m.off0 = s0 & 31u;
    m.j01 = s1 >> 5;
    m.j11 = (m.j01 + 1u < Tr::WC) ? m.j01 + 1u : 0u;
    m.off1 = s1 & 31u;
    return m;
}

template <int CT>
static inline uint2 fitq_decode_tile_sg(device const uint* tile, thread const FitqLaneMap& m, uint lane) {
    typedef FitqTraits<CT> Tr;
    const uint wc = lane < Tr::WC ? tile[lane] : 0u;
    uint x0 = fitq_window(simd_shuffle(wc, ushort(m.j00)), simd_shuffle(wc, ushort(m.j10)), m.off0);
    uint x1 = fitq_window(simd_shuffle(wc, ushort(m.j01)), simd_shuffle(wc, ushort(m.j11)), m.off1);
    if constexpr (Tr::L == 24u) {
        x0 >>= 8;
        x1 >>= 8;
    }
    const uint ph0 = 2u * m.kh, ph1 = ph0 + 1u;
    if constexpr (!Tr::SPLIT) {
        return uint2(fitq_syav(x0, ph0), fitq_syav(x1, ph1));
    }
    const uint wf = lane < Tr::WF ? tile[Tr::WC + lane] : 0u;
    const uint cv0 = Tr::Q2 ? fitq_coarse_q2(x0, ph0) : fitq_coarse_q3(x0, ph0);
    const uint cv1 = Tr::Q2 ? fitq_coarse_q2(x1, ph1) : fitq_coarse_q3(x1, ph1);
    uint fv0, fv1;
    if constexpr (Tr::F == 2u) {
        const uint u = simd_shuffle(wf, ushort(m.n));
        const uint sh = 4u * m.kh;
        fv0 = (u >> sh) & 0x03030303u;
        fv1 = (u >> (sh + 2u)) & 0x03030303u;
    } else if constexpr (Tr::F == 3u) {
        const uint g = m.n >> 1;
        const uint u0 = simd_shuffle(wf, ushort(3u * g));
        const uint u1 = simd_shuffle(wf, ushort(3u * g + 1u));
        const uint u2 = simd_shuffle(wf, ushort(3u * g + 2u));
        const uint sel = ((m.n & 1u) << 1) | m.kh;
        if (sel == 0u) {
            fv0 = u0 & 0x07070707u;
            fv1 = (u0 >> 3) & 0x07070707u;
        } else if (sel == 1u) {
            fv0 = u1 & 0x07070707u;
            fv1 = (u1 >> 3) & 0x07070707u;
        } else if (sel == 2u) {
            fv0 = u2 & 0x07070707u;
            fv1 = (u2 >> 3) & 0x07070707u;
        } else {
            fv0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            fv1 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    } else {
        const uint u = simd_shuffle(wf, ushort(2u * m.n + m.kh));
        fv0 = u & 0x0F0F0F0Fu;
        fv1 = (u >> 4) & 0x0F0F0F0Fu;
    }
    return uint2(Tr::SC * cv0 + Tr::DELTA * fv0, Tr::SC * cv1 + Tr::DELTA * fv1);
}

// plain8 "tile": the same lane layout read straight from row-major u8 [N, K] (K % 16 == 0, 8-byte aligned).
static inline uint2 fitq_plain8_tile_sg(device const uchar* u8, uint K, uint row0, uint k0, uint lane) {
    return *reinterpret_cast<device const uint2*>(u8 + ulong(row0 + (lane & 15u)) * ulong(K) + k0 + ((lane >> 4) << 3));
}

// Unified per-lane fetch of the 8 u8 codes of tile (nt, kt) for code CT.
template <int CT>
static inline uint2 fitq_fetch_tile_sg(device const uint* streams, uint K, uint nt, uint kt,
                                       thread const FitqLaneMap& m, uint lane) {
    if constexpr (FitqTraits<CT>::PLAIN) {
        return fitq_plain8_tile_sg(reinterpret_cast<device const uchar*>(streams), K, nt * 16u, kt * 16u, lane);
    }
    const ulong tile = (ulong(nt) * ulong(K / 16u) + ulong(kt)) * ulong(FitqTraits<CT>::W);
    return fitq_decode_tile_sg<CT>(streams + tile, m, lane);
}

// Byte j (0..7) of a decoded lane pair.
static inline uint fitq_byte(uint2 v, uint j) { return ((j < 4u ? v.x : v.y) >> (8u * (j & 3u))) & 0xFFu; }

// Per-byte `q - z` as packed int8 (two's complement bytes) — exact for every code (ranges above).
template <int CT> static inline uint fitq_sub_z(uint v) {
    if constexpr (FitqTraits<CT>::Z == 128) {
        return v ^ 0x80808080u;
    }
    uint o = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        const int q = int((v >> (8u * j)) & 0xFFu) - FitqTraits<CT>::Z;
        o |= (uint(q) & 0xFFu) << (8u * j);
    }
    return o;
}

// Routed-MoE activation (FP32): act = 0 GELU-tanh, 1 SiLU (dynamo::FitqMoeActivation). h = rA(rA(act(g)) * u).
// The tanh argument is clamped to [-10, 10]: under -ffast-math (FAST prefill kernels) tanh is evaluated through exp
// and returns inf/inf = NaN for |arg| >~ 44 (and g^3 overflows to inf for |g| >~ 7e12). The clamp is bit-neutral for
// the STRICT kernels: |tanh(x)| rounds to exactly 1.0f for every |x| >= 9.01.
static inline float dyn_fitq_act(float g, uint act) {
    if (act == 0u) {
        const float t = clamp(0.7978845608028654f * (g + 0.044715f * g * g * g), -10.0f, 10.0f);
        return 0.5f * g * (1.0f + tanh(t));
    }
    return g / (1.0f + exp(-g));
}
static inline float dyn_fitq_glu(float g, float u, uint act) { return dyn_rA(dyn_rA(dyn_fitq_act(g, act)) * u); }

// Per-expert weight reference (routed MoE): GPU addresses written by the host (BufferView::gpu_addr).
// Host twin: dynamo::FitqExpertRef (src/kernels/fitq_kernels.hpp), 40 bytes.
struct DynFitqExpertRef {
    device const uint*   streams;    // packed streams (or plain8 u8)
    device const ushort* s_row;      // fp16 [N]
    device const uint*   out_signs;  // [ceil(N/32)] (rot_out = 128)
    device const uint*   sign_in;    // per-expert input signs (down: block 256), may be null for gate_up
    float                unit;       // FITQ trellis unit (1.0 for plain8)
    uint                 ct;         // code type index (DYN_FITQ_CT_*); dispatches skip other codes
};

// =========================================================================================================
// FAST-only NAX core (compiled only in TUs that `#define DYN_FITQ_NAX_CORE` before including this header:
// dyn_fitq_gemm_nax.metal, dyn_fitq_moe_prefill_nax.metal, dyn_nax_probe*.metal — all `-ffast-math` by name).
// GEMM orientation (spec §0.1, §1.1): C[M, N] = A[M, K] . W[N, K]^T, activations = left operand, weights = right
// operand, NT layout (transpose_right = true). Tile BM x BN = 64 x 128 (one rot_out block per N tile), 4 simdgroups.
// =========================================================================================================
#if defined(DYN_FITQ_NAX_CORE)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define DYN_NAX_BM 64u
#define DYN_NAX_BN 128u
#define DYN_NAX_BK 128u
#define DYN_NAX_CAP 64u  // cooperative-tensor capacity per thread (64 x 128 / 128 threads)

// Cooperative decode of the [ncols x kc] B chunk (matrix rows nrow0.., k0..) into threadgroup int8 `q - z_ct`
// (row stride DYN_NAX_BK). plain8 => u8 ^ 0x80. One 16x16 tile per simdgroup iteration (simdgroup-uniform loop).
template <int CT>
static inline void dyn_fitq_nax_stage_b(threadgroup int8_t* wt, device const uint* streams, uint K, uint nrow0,
                                        uint ncols, uint k0, uint kc, uint sg, uint lane) {
    const FitqLaneMap m = fitq_lane_map<CT>(lane);
    const uint tiles_k = kc / 16u;
    const uint ntiles = (ncols / 16u) * tiles_k;
    for (uint i = sg; i < ntiles; i += 4u) {
        const uint tn = i / tiles_k;
        const uint tk = i % tiles_k;
        const uint2 v = fitq_fetch_tile_sg<CT>(streams, K, nrow0 / 16u + tn, k0 / 16u + tk, m, lane);
        *reinterpret_cast<threadgroup uint2*>(wt + (tn * 16u + (lane & 15u)) * DYN_NAX_BK + tk * 16u +
                                              8u * (lane >> 4)) = uint2(fitq_sub_z<CT>(v.x), fitq_sub_z<CT>(v.y));
    }
}

// bfloat A [mrows, K] (device, row stride xs) x NMAT staged int8 B matrices (rows nrow0_i .. + ncols) -> FP32.
// Accumulates directly in cooperative tensor register(s) via multiply_accumulate, eliminating scalar spill arrays.
template <int CT, uint NMAT, typename EPI>
static inline void dyn_fitq_nax_gemm_bf_i8(device bfloat* A, uint xs, uint mrows, uint K, device const uint* w0,
                                           uint nrow0, device const uint* w1, uint nrow1, uint ncols,
                                           threadgroup int8_t* wt, uint sg, uint lane, thread EPI& epi) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(int(DYN_NAX_BM), int(DYN_NAX_BN), static_cast<int>(dynamic_extent),
                                              false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TA = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TB = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    if constexpr (NMAT == 1u) {
        auto acc0 = op.template get_destination_cooperative_tensor<TA, TB, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            if (acc0.is_valid_element(i)) {
                acc0[i] = 0.0f;
            }
        }
        for (uint k0 = 0u; k0 < K; k0 += DYN_NAX_BK) {
            const uint kc = min(DYN_NAX_BK, K - k0);
            TA tA(A + k0, dextents<int, 2>(int(kc), int(mrows)), array<int, 2>{1, int(xs)});
            TB tB(wt, dextents<int, 2>(int(kc), int(ncols)), array<int, 2>{1, int(DYN_NAX_BK)});
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_fitq_nax_stage_b<CT>(wt, w0, K, nrow0, ncols, k0, kc, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, acc0);
        }
        epi(acc0, acc0, acc0);
    } else {
        auto acc0 = op.template get_destination_cooperative_tensor<TA, TB, float>();
        auto acc1 = op.template get_destination_cooperative_tensor<TA, TB, float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
            if (acc0.is_valid_element(i)) {
                acc0[i] = 0.0f;
            }
            if (acc1.is_valid_element(i)) {
                acc1[i] = 0.0f;
            }
        }
        for (uint k0 = 0u; k0 < K; k0 += DYN_NAX_BK) {
            const uint kc = min(DYN_NAX_BK, K - k0);
            TA tA(A + k0, dextents<int, 2>(int(kc), int(mrows)), array<int, 2>{1, int(xs)});
            TB tB(wt, dextents<int, 2>(int(kc), int(ncols)), array<int, 2>{1, int(DYN_NAX_BK)});
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_fitq_nax_stage_b<CT>(wt, w0, K, nrow0, ncols, k0, kc, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, acc0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_fitq_nax_stage_b<CT>(wt, w1, K, nrow1, ncols, k0, kc, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, acc1);
        }
        epi(acc0, acc1, acc0);
    }
}

// bfloat A x device uint8 B (plain8 `_u8direct`, N-OP-3): zero staging, one NAX op over the full K.
template <typename EPI>
static inline void dyn_fitq_nax_gemm_bf_u8(device bfloat* A, uint xs, uint mrows, uint K, device uchar* W,
                                           uint ncols, thread EPI& epi) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(int(DYN_NAX_BM), int(DYN_NAX_BN), static_cast<int>(dynamic_extent),
                                              false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TA = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TB = tensor<device uint8_t, dextents<int, 2>, tensor_inline>;
    auto part = op.template get_destination_cooperative_tensor<TA, TB, float>();
    TA tA(A, dextents<int, 2>(int(K), int(mrows)), array<int, 2>{1, int(xs)});
    TB tB(W, dextents<int, 2>(int(K), int(ncols)), array<int, 2>{1, int(K)});
    op.run(tA, tB, part);
    epi(part, part, part);
}

// A8 (spec §1.6): int8 A [mrows, K] x staged int8 B -> exact int32 per 256-block, FP32 epilogue per block:
//   v += s_x[m, blk] * (float(acc32_blk) - Δc * float(qsum[m, blk]))   (blocks ascending)
template <int CT, typename EPI>
static inline void dyn_fitq_nax_gemm_i8_i8(device int8_t* Aq, uint xs, uint mrows, uint K, device const float* s_x,
                                           device const int* qsum, device const uint* w, uint nrow0, uint ncols,
                                           threadgroup int8_t* wt, uint sg, uint lane, float dc, thread EPI& epi) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(int(DYN_NAX_BM), int(DYN_NAX_BN), static_cast<int>(dynamic_extent),
                                              false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    using TA = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TB = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>;
    auto part = op.template get_destination_cooperative_tensor<TA, TB, int>();
    const uint nb = K / 256u;
    float v0[DYN_NAX_CAP];
    int ab[DYN_NAX_CAP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < DYN_NAX_CAP; ++i) {
        v0[i] = 0.0f;
    }
    for (uint blk = 0u; blk < nb; ++blk) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < DYN_NAX_CAP; ++i) {
            ab[i] = 0;
        }
        for (uint k0 = blk * 256u; k0 < blk * 256u + 256u; k0 += DYN_NAX_BK) {
            TA tA(Aq + k0, dextents<int, 2>(int(DYN_NAX_BK), int(mrows)), array<int, 2>{1, int(xs)});
            TB tB(wt, dextents<int, 2>(int(DYN_NAX_BK), int(ncols)), array<int, 2>{1, int(DYN_NAX_BK)});
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dyn_fitq_nax_stage_b<CT>(wt, w, K, nrow0, ncols, k0, DYN_NAX_BK, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, part);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                if (part.is_valid_element(i)) {
                    ab[i] += part[i];
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto c = part.get_multidimensional_index(i);
                const uint ml = uint(c[1]);
                if (ml < mrows) {
                    const float sx = s_x[ml * nb + blk];
                    const float qs = float(qsum[ml * nb + blk]);
                    v0[i] = fma(sx, float(ab[i]) - dc * qs, v0[i]);
                }
            }
        }
    }
    epi(v0, v0, part);
}

// Scatter the FP32 values of rows [16*pass, 16*pass + 16) of the M tile into stage[16][128].
template <typename V, typename C>
static inline void dyn_nax_stage_rows(threadgroup float* stage, thread V& v, thread C& ct, uint mrows,
                                      uint pass) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (ct.is_valid_element(i)) {
            const auto c = ct.get_multidimensional_index(i);
            const uint nl = uint(c[0]);
            const uint ml = uint(c[1]);
            if (ml >= 16u * pass && ml < 16u * pass + 16u && ml < mrows) {
                stage[(ml - 16u * pass) * DYN_NAX_BN + nl] = v[i];
            }
        }
    }
}

// Output rotation of one staged row (all 32 lanes): returns the lane's 4 values n = 4*lane + i of
// σ_out ⊙ Ĥ_128(stage_row) (signs at absolute index sign_base + 4*lane + i).
static inline float4 dyn_nax_rot_row(threadgroup const float* row, device const uint* out_signs, uint sign_base,
                                     uint lane) {
    float v[4];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 4u; ++i) {
        v[i] = row[4u * lane + i];
    }
    dyn_wht_sg<128u, true>(v, lane);
    const uint sb = dyn_wht_lane_sign_bits<128u>(out_signs, sign_base, lane);
    return float4(dyn_sign_apply(v[0], sb & 1u), dyn_sign_apply(v[1], (sb >> 1) & 1u),
                  dyn_sign_apply(v[2], (sb >> 2) & 1u), dyn_sign_apply(v[3], (sb >> 3) & 1u));
}

// NAX silicon probe GEMM (port of the #105 harness): C[M, N] = A[M, K] . B[N, K]^T, 64 x 64 x 4 NT tile.
struct DynNaxProbeParams {
    uint M, N, K, pad0;
};

template <typename TA, typename TB, typename TC>
static inline void dyn_nax_probe_gemm(device void* ap, device void* bp, device void* cp,
                                      constant DynNaxProbeParams& p, uint2 tg) {
    using namespace mpp::tensor_ops;
    const int M = int(p.M), N = int(p.N), K = int(p.K);
    const int m0 = int(tg.y) * 64, n0 = int(tg.x) * 64;
    if (m0 >= M || n0 >= N) {
        return;
    }
    using TAT = tensor<device TA, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    device TC* C = reinterpret_cast<device TC*>(cp);
    TAT tA(reinterpret_cast<typename TAT::data_handle_type>(ap), dextents<int, 2>(K, M), array<int, 2>{1, K});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(bp), dextents<int, 2>(K, N), array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, m0);
    auto sB = tB.slice(0, n0);
    auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), TC>();
    op.run(sA, sB, ct);
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
        if (!ct.is_valid_element(i)) {
            continue;
        }
        const auto c = ct.get_multidimensional_index(i);
        const int n = n0 + int(c[0]);
        const int m = m0 + int(c[1]);
        if (m < M && n < N) {
            C[ulong(m) * ulong(N) + ulong(n)] = ct[i];
        }
    }
}
#endif  // DYN_FITQ_NAX_CORE

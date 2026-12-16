#pragma once

// shaders/common/dyn_dq.h — DynamoQ (Phase C) shared shader helpers (spec docs/plans/2026-12-06-dynamo-quant-fitq-
// dflash-spec.md §1.2, §3.2, §3.4). Integer-only / explicitly-IEEE helpers => bit-identical in STRICT and FAST TUs.
//
//   * Packed weights (DynamoQMeta::pack_order == 0, kLayoutNaxNativePacked): row-major [N, K], LSB-first two's
//     complement along K — exactly the silicon-verified int4b_format / int2b_format order (#105 one-hot probe,
//     dyn_nax_probe*.metal):
//       byte = row[(k * b) / 8];  slot = k % (8 / b);  raw = (byte >> (slot * b)) & ((1 << b) - 1)
//       v    = raw >= 2^(b-1) ? raw - 2^b : raw
//     int4: k even -> bits [3:0], k odd -> [7:4];  int2: k % 4 = 0..3 -> bits [1:0], [3:2], [5:4], [7:6].
//     A little-endian u32 word w holding elements j = 0..32/b-1 => element j = bits [b*j, b*j + b).
//   * Group scales s[n, g] ([N, K/G], G in {64, 128}): fp16 (default) or bf16 (DynamoQMeta::scale_dtype). The dtype
//     is selected by the `kDqScaleBf16` mode bit (uniform per dispatch). NOTE: the host runtime's
//     MetalDevice::get_pipeline(name) has no function-constant specialization API, so the switch is a params bit
//     rather than a [[function_constant]] (an unspecialized function constant would make pipeline creation fail).
//   * Signs σ (DynamoQMeta::sign_mode): 0 none | 1 SIGN_BITS (bit (i & 31) of word i >> 5 set <=> σ_i = -1) |
//     2 seeded: σ_i = (dq_splitmix64(sign_seed + i) >> 63) ? -1 : +1, i = input column index 0..K-1
//     (bit-exact twin of the Python packer's `splitmix64`, tools/packers/qwen4/ple_pack.py).
//   * Rotation (§3.2): x~ = H_b^⊕(σ ⊙ x), UNNORMALIZED (1/b folded into the weights, flags.bit1), b in {128, 256}.

#include <metal_stdlib>

#include "dyn_wht.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------------------
// Parameter PODs (host twins in src/kernels/dq_kernels.hpp, static_assert-checked sizes)
// ---------------------------------------------------------------------------------------------------------
// dyn_dq_wht{128,256}_rows / dyn_dq_wht128_i8s_prefill
struct DqRotParams {
    uint rows;        // R (any; decode uses 1..8)
    uint cols;        // K (multiple of the block)
    uint x_stride;    // input row stride (elements)
    uint out_stride;  // output row stride (elements; x~ FP32/BF16 or A8 q int8)
    uint sign_mode;   // 0 none | 1 SIGN_BITS | 2 seeded
    uint flags;       // DQ_ROT_*
    uint seed_lo;     // sign_seed bits [31:0]
    uint seed_hi;     // sign_seed bits [63:32]
};
#define DQ_ROT_IN_F32 1u    // input x is FP32 (default BF16)
#define DQ_ROT_OUT_BF16 2u  // output rA(x~) BF16 (default FP32); integer RNE => STRICT-exact

// dyn_dq_gemv_{i8,i4,i2} / dyn_dq_gemv_reduce (spec §3.4 signature + P6E hc_fuse epilogue)
struct DqGemvParams {
    uint N, K, G, R, x_stride, y_stride, split_k, mode;
    uint hc_count, hc_row_stride, inj_stride, pad0;
};

// dyn_dq_gemm_nax_{i8,i4,i2} / dyn_dq_gemm_nax_a8_{i8,i4,i2}
struct DqNaxParams {
    uint M, N, K, G;
    uint x_stride;   // A row stride (elements of the A dtype)
    uint y_stride;   // output row stride (elements)
    uint mode;       // DQ_MODE_* | kDqScaleBf16
    uint amode;      // DQ_A_* (bfloat-activation kernels)
    uint sign_mode;  // fused WHT only
    uint seed_lo, seed_hi;
    uint pad0;
    uint hc_count, hc_row_stride, inj_stride, pad1;
};
#define DQ_A_BF16 0u   // A = pre-rotated BF16 x~ read straight from device (zero A staging)
#define DQ_A_F32 1u    // A = pre-rotated FP32 x~, staged as rA(x~) into threadgroup memory
#define DQ_A_FUSED 2u  // A = BF16 x (unrotated): register WHT-128 (+σ) fused into the A-tile staging

// dyn_dq_argmax_blocks: stage 2 of the fused LM-head argmax (and a plain FP32 row argmax with DQ_ARGMAX_IMPLICIT_IDS).
struct DqArgmaxParams {
    uint rows;        // R
    uint blocks;      // candidates per row (N tiles of the NAX stage 1, or N logits when ids are implicit)
    uint row_stride;  // elements between rows of vals / ids
    uint flags;       // DQ_ARGMAX_*
};
#define DQ_ARGMAX_IMPLICIT_IDS 1u  // candidate id = its index in the row (vals = raw FP32 logits; the ids buffer is unused)

// dyn_dq_row_i4_gather
struct DqGatherParams {
    uint tokens, dim, table_rows, heads, copies, out_stride, mode, pad0;
};

// Mode bits shared by GEMV / NAX / gather.
#define DQ_MODE_OUT_F32 1u   // FP32 output (default BF16 rA)
#define DQ_MODE_RESIDUAL 2u  // BF16 y = rA(y + rA(v))
constant uint kDqScaleBf16 = 4u;  // group / row scales are bf16 (default fp16)
#define DQ_MODE_HC_FUSE 8u   // BF16 y = rA(v); X_s <- rA(X_s + rA(y * inj_s))
// P6H rollback (DYNAMO_NO_P6H_DQ_NAX_OPT=1): the NAX dense GEMM keeps the pre-P6H scale schedule; the host sets this
// bit together with the legacy threadgroup(0) sizing. (Bit 4 = 16; GEMV uses mode bits [9:8].)
#define DQ_MODE_NO_P6H_OPT 16u
// P6K rollback (DYNAMO_NO_P6K_DQ_NAX=1): NAX dense GEMM / MoE prefill roll back to pre-P6K path. Bit 8 is unused by
// DqNaxParams.mode and Qw4DqMoeNaxParams.bucket (DQ_GEMV_SG_SPLIT_SHIFT=8 is GEMV-only).
#ifndef DQ_MODE_NO_P6K_OPT
#define DQ_MODE_NO_P6K_OPT (1u << 8)
#endif
// P6P benchmark-only DqNaxParams.mode bit (never set by DqKernels): BF16-scale dense NAX skips the P6P bfloat-table fast
// path (= the pre-P6P BF16-scale route). Bit 9 (DQ_MODE_P6P_BM128_NO_SWZ) is likewise benchmark-only.
#define DQ_MODE_P6P_NO_BF16_FAST (1u << 10)
// GEMV geometry (mirrored on the host: dq_gemv_lanes_per_row / dq_gemv_rows_per_slot / dq_gemv_rows_per_tg /
// dq_gemv_sg_split / dq_gemv_split_k).
#define DQ_GEMV_SG 4u                 // simdgroups per threadgroup (128 threads)
#define DQ_GEMV_SG_SPLIT_SHIFT 8u     // DqGemvParams.mode bits [9:8] = log2(simdgroup K-split Q), Q in {1, 2, 4}

// ---------------------------------------------------------------------------------------------------------
// Scalars: BF16 / fp16 decode, RNE BF16 encode, exact sign flip
// ---------------------------------------------------------------------------------------------------------
static inline float dq_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

// Exact IEEE fp16 -> fp32 (subnormals / Inf / NaN exact; integer-only => identical in every math mode).
static inline float dq_f16_to_f32(ushort h) {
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

static inline bool dq_scale_is_bf16(uint mode) { return (mode & kDqScaleBf16) != 0u; }
static inline float dq_scale(ushort raw, bool bf16) { return bf16 ? dq_bf16_to_f32(raw) : dq_f16_to_f32(raw); }

// RNE FP32 -> BF16 bits (NaN quieted) — integer-only.
static inline ushort dq_f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}
static inline float dq_rA(float f) { return dq_bf16_to_f32(dq_f2bf(f)); }

// Exact Qwen4 HcWrite element update: X_s <- rA(X_s + rA(y * inj_s)).
static inline ushort dq_hc_write_elem(ushort x_bits, float yv, float inj) {
    return dq_f2bf(dq_bf16_to_f32(x_bits) + dq_rA(yv * inj));
}

// Exact sign flip (sign-bit XOR, never a multiply).
static inline float dq_sign_apply(float v, uint bit) { return as_type<float>(as_type<uint>(v) ^ (bit << 31)); }

// ---------------------------------------------------------------------------------------------------------
// Packed-integer unpackers (LSB-first two's complement; pack_order == 0 only)
// ---------------------------------------------------------------------------------------------------------
// Scalar: element `slot` of one byte.
static inline int dq_unpack4(uint byte, uint slot) { return int(((byte >> (4u * slot)) & 0xFu) ^ 0x8u) - 8; }
static inline int dq_unpack2(uint byte, uint slot) { return int(((byte >> (2u * slot)) & 0x3u) ^ 0x2u) - 2; }

// Scalar: element k of a packed row.
static inline int dq_i8_at(device const uchar* row, uint k) { return int(as_type<char>(row[k])); }
static inline int dq_i4_at(device const uchar* row, uint k) { return dq_unpack4(uint(row[k >> 1]), k & 1u); }
static inline int dq_i2_at(device const uchar* row, uint k) { return dq_unpack2(uint(row[k >> 2]), k & 3u); }

// Word: element j (0 .. 32/BITS - 1) of a little-endian u32 word (sign-extending arithmetic shift).
template <uint BITS> static inline int dq_word_elem(uint w, uint j) {
    return as_type<int>(w << (32u - BITS * (j + 1u))) >> (32u - BITS);
}

// Element e (0 .. 128/BITS - 1) of a 16-byte chunk as FP32 (exact: |v| <= 128).
template <uint BITS> static inline float dq_chunk_elem(uint4 c, uint e) {
    constexpr uint EPW = 32u / BITS;  // elements per word
    const uint wi = e / EPW;
    const uint w = wi == 0u ? c.x : (wi == 1u ? c.y : (wi == 2u ? c.z : c.w));
    return float(dq_word_elem<BITS>(w, e % EPW));
}

// ---------------------------------------------------------------------------------------------------------
// Seeded signs (sign_mode 2): exact twin of the Python packer's splitmix64
// ---------------------------------------------------------------------------------------------------------
static inline ulong dq_splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15UL;
    ulong z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}
static inline ulong dq_seed(uint lo, uint hi) { return (ulong(hi) << 32) | ulong(lo); }
// 1 <=> σ_i = -1.
static inline uint dq_seed_sign_bit(ulong seed, uint i) { return uint(dq_splitmix64(seed + ulong(i)) >> 63); }
static inline float dq_sigma(ulong seed, uint i) { return dq_seed_sign_bit(seed, i) != 0u ? -1.0f : 1.0f; }

// Sign bits (bit i <=> element idx0 + i) of E contiguous elements starting at idx0 (E in {4, 8}; idx0 % E == 0, so a
// SIGN_BITS run never straddles a 32-bit word).
template <uint E>
static inline uint dq_lane_signs(uint sign_mode, device const uint* bits, ulong seed, uint idx0) {
    if (sign_mode == 1u) {
        return (bits[idx0 >> 5] >> (idx0 & 31u)) & ((1u << E) - 1u);
    }
    if (sign_mode == 2u) {
        uint m = 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            m |= dq_seed_sign_bit(seed, idx0 + i) << i;
        }
        return m;
    }
    return 0u;
}

// One rotation block (B = 32 * E, B in {128, 256}) of one row: lane l loads elements [base + E*l, +E) (BF16 or FP32),
// applies σ (exact XOR), then the unnormalized register / simd-shuffle Sylvester butterfly (dyn_wht.h, ascending
// strides => same FP32 sum tree as the CPU loop). Every lane of the simdgroup must call it.
template <uint B>
static inline void dq_wht_load_rotate(thread float* v, device const void* x, bool x_f32, ulong row_off, uint base,
                                      uint sign_mode, device const uint* sign_bits, ulong seed, uint lane) {
    constexpr uint E = B / 32u;
    const uint idx0 = base + E * lane;
    if (x_f32) {
        device const float4* xp = reinterpret_cast<device const float4*>(
            reinterpret_cast<device const float*>(x) + row_off + idx0);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < E / 4u; ++q) {
            const float4 a = xp[q];
            v[4u * q + 0u] = a.x;
            v[4u * q + 1u] = a.y;
            v[4u * q + 2u] = a.z;
            v[4u * q + 3u] = a.w;
        }
    } else {
        device const ushort4* xp = reinterpret_cast<device const ushort4*>(
            reinterpret_cast<device const ushort*>(x) + row_off + idx0);
        _Pragma("clang loop unroll(full)")
        for (uint q = 0u; q < E / 4u; ++q) {
            const ushort4 a = xp[q];
            v[4u * q + 0u] = dq_bf16_to_f32(a.x);
            v[4u * q + 1u] = dq_bf16_to_f32(a.y);
            v[4u * q + 2u] = dq_bf16_to_f32(a.z);
            v[4u * q + 3u] = dq_bf16_to_f32(a.w);
        }
    }
    const uint sb = dq_lane_signs<E>(sign_mode, sign_bits, seed, idx0);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < E; ++i) {
        v[i] = dq_sign_apply(v[i], (sb >> i) & 1u);
    }
    dyn_wht_sg<B, false>(v, lane);
}

// =========================================================================================================
// FAST-only NAX core (TUs that `#define DYN_DQ_NAX_CORE` before including this header: dyn_dq_gemm_nax*.metal,
// all `-ffast-math` by file name). Orientation (spec §0.1, §1.1): C[M, N] = A[M, K] . W[N, K]^T, activations =
// left operand, weights = right operand straight from device (NT, transpose_right = true, packed along K —
// kLayoutNaxNativePacked, ZERO weight staging). Tile BM x BN = 64 x 128, 4 simdgroups (verified #105 tile),
// tilek = G (64 | 128): each K-chunk's FP32 (or exact int32) cooperative-tensor partial is multiplied by its group
// scale s[n, g] in FP32 and accumulated (chunks ascending; never folded into the integer tile, §1.1 rule 3).
// =========================================================================================================
#if defined(DYN_DQ_NAX_CORE)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define DQ_NAX_BM 64u
#define DQ_NAX_BN 64u
#define DQ_NAX_SK 128u   // staged A columns per step (= one WHT-128 block)
#define DQ_NAX_CAP 32u   // cooperative-tensor capacity per thread (64 x 64 / 128 threads)
// Threadgroup(0) layout (the host sizes it with dq_nax_tg_bytes(); kDqNaxPreloadKg mirrors this):
//   DQ_A_BF16 : `stage` reinterpreted as float = KG * 64 preloaded scales when KG <= 32 (host: KG * 256 B), else
//               tg_s0 / tg_s1 = stage[0..127] floats (host: >= 512 B).
//   staged    : BM x 128 bfloat A tile; tg_s0 / tg_s1 (512 B) are carved behind it (legacy and P6H alike).
// The kernels declare NO static threadgroup arrays: they pass tg_s0 = tg_s1 = nullptr and the tile carves them
// (dyn_dq_gemm_nax_i2.metal passes its own non-null arrays, which win).
#define DQ_NAX_PRELOAD_KG 32u

static inline uint2 dq_nax_swizzle(uint2 tg, uint tiles_m, uint tiles_n, uint swz_log) {
    if (swz_log == 0u) {
        return tg;
    }
    const uint swz = 1u << swz_log;
    const uint linear = tg.y * tiles_n + tg.x;
    const uint grp = linear / (swz * tiles_n);
    const uint rem = linear - grp * (swz * tiles_n);
    const uint y0 = grp * swz;
    const uint rows = min(swz, tiles_m - y0);
    const uint tx = rem / rows;
    const uint ty = y0 + (rem - tx * rows);
    return uint2(tx, ty);
}

// P6R split-K BM = 16 kernels (dyn_dq_gemm_nax_bm16_sk_*, dyn_dq_gemm_nax_a8_bm16_sk_*) only: DqNaxParams::pad0 = S (0 | 1 =
// one split). grid.y = tiles_m * S; split ks reduces K groups [ks * KG / S, (ks + 1) * KG / S) and writes its FP32 partial
// tile to y + ks * M * y_stride (host: y = part [S, M, N], y_stride = N, DQ_MODE_OUT_F32, then dyn_dq_gemv_reduce applies
// the BF16 / residual / hc_fuse epilogue). The host guarantees (K / 128) % S == 0 (every split starts on a 128 block).
static inline uint dq_nax_split_count(constant DqNaxParams& p) { return max(p.pad0, 1u); }

static inline void dq_nax_store(device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                constant DqNaxParams& p, uint m, uint n, float v) {
    const ulong i = ulong(m) * ulong(p.y_stride) + n;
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
                const ulong xi = ulong(m) * ulong(p.hc_row_stride) + ulong(st) * ulong(p.N) + n;
                hc_x[xi] = dq_hc_write_elem(hc_x[xi], yv, dq_bf16_to_f32(hc_inj[ulong(m) * ulong(p.inj_stride) + st]));
            }
        }
    }
}

// Tile slices: FULL (interior tile, m0 + BM <= M && n0 + BN <= N) => static `template slice<KX, OX>` extents (the
// unpredicated hardware fast path); edge tiles => dynamic slices (bounds-predicated).
template <int KX, int OX, bool FULL, typename T>
static inline auto dq_nax_slice(thread T& t, int k, int o) {
    if constexpr (FULL) {
        return t.template slice<KX, OX>(k, o);
    } else {
        return t.slice(k, o);
    }
}

// acc += part * s[n, g] (FP32, per destination column n). Each thread owns only a few distinct columns c[0]: the
// scale is (re)loaded only when c[0] changes; FULL tiles drop the n < N predicate.
template <bool FULL, typename CT>
static inline void dq_nax_scale_acc(thread CT& part, thread CT& acc, device const ushort* s, uint n0, uint N, uint KG,
                                    uint g, bool bf) {
    device const ushort* sg = s + g;
    uint last = 0xFFFFFFFFu;
    float sc = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < part.get_capacity(); ++i) {
        if (part.is_valid_element(i)) {
            const auto c = part.get_multidimensional_index(i);
            const uint cn = uint(c[0]);
            if (cn != last) {
                last = cn;
                const uint n = n0 + cn;
                sc = (FULL || n < N) ? dq_scale(sg[ulong(n) * ulong(KG)], bf) : 0.0f;
            }
            acc[i] = fma(part[i], sc, acc[i]);
        }
    }
}

template <bool FULL, typename CT>
static inline void dq_nax_store_tile(thread CT& acc, device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                     constant DqNaxParams& p, uint m0, uint n0) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint m = m0 + uint(c[1]);
            if (FULL || (m < p.M && n < p.N)) {
                dq_nax_store(y, hc_x, hc_inj, p, m, n, acc[i]);
            }
        }
    }
}

template <int BN, int BM, bool FULL, typename CT, typename OP, typename SA, typename SB>
static inline void dq_nax_store_bf_or_tile(thread CT& acc, thread OP& op, thread SA& sA0, thread SB& sB0, device void* y,
                                           device ushort* hc_x, device const ushort* hc_inj, constant DqNaxParams& p,
                                           uint m0, uint n0) {
    using namespace mpp::tensor_ops;
    if constexpr (FULL) {
        if ((p.mode & (DQ_MODE_OUT_F32 | DQ_MODE_RESIDUAL | DQ_MODE_HC_FUSE)) == 0u && (p.y_stride & 7u) == 0u) {
            auto cb = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    cb[i] = bfloat(acc[i]);
                }
            }
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tY(
                reinterpret_cast<device bfloat*>(y), dextents<int, 2>(int(p.N), int(p.M)),
                array<int, 2>{1, int(p.y_stride)});
            auto sY = tY.template slice<BN, BM>(int(n0), int(m0));
            cb.store(sY);
            return;
        }
    }
    dq_nax_store_tile<FULL>(acc, y, hc_x, hc_inj, p, m0, n0);
}

// Stage the BM x 128 bfloat A block [m0.., kb*128..] into threadgroup memory: simdgroup sg owns rows
// 16*sg .. 16*sg+15 (row-uniform branches only => the simd_shuffle butterflies stay convergent).
//   DQ_A_F32   : rA(x~) from pre-rotated FP32
//   DQ_A_FUSED : rA(H_128(σ ⊙ x)) from unrotated BF16 (register WHT-128, unnormalized)
template <uint AMODE, uint BMT = DQ_NAX_BM>
static inline void dq_nax_stage_a(threadgroup bfloat* stage, device const void* x, device const uint* sign_bits,
                                  constant DqNaxParams& p, uint m0, uint kb, uint sg, uint lane) {
    const ulong seed = dq_seed(p.seed_lo, p.seed_hi);
    constexpr uint RPS = BMT / 4u;  // rows per simdgroup
    for (uint j = 0u; j < RPS; ++j) {
        const uint ml = RPS * sg + j;
        const uint m = m0 + ml;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (m < p.M) {
            if (AMODE == DQ_A_FUSED) {
                dq_wht_load_rotate<128u>(v, x, false, ulong(m) * ulong(p.x_stride), kb * 128u, p.sign_mode, sign_bits,
                                         seed, lane);
            } else {
                const float4 a = *reinterpret_cast<device const float4*>(
                    reinterpret_cast<device const float*>(x) + ulong(m) * ulong(p.x_stride) + kb * 128u + 4u * lane);
                v[0] = a.x;
                v[1] = a.y;
                v[2] = a.z;
                v[3] = a.w;
            }
        }
        *reinterpret_cast<threadgroup ushort4*>(stage + ml * DQ_NAX_SK + 4u * lane) =
            ushort4(dq_f2bf(v[0]), dq_f2bf(v[1]), dq_f2bf(v[2]), dq_f2bf(v[3]));
    }
}

// Total order for the greedy argmax: larger value wins, an exact tie goes to the LOWEST index (AGENTS.md §4). Being a
// total order, any reduction tree gives the same result (deterministic).
static inline bool dq_argmax_better(float v, uint i, float best, uint best_i) {
    return v > best || (v == best && i < best_i);
}

// Fused LM-head argmax epilogue (BM = 16 tile, 128 threads): instead of storing the [16, 64] FP32 tile, reduce each row to
// its (max, lowest-id-of-max) over the 64 columns and write ONE partial per (row, N tile):
//   part vals  FP32 [M, T]  at y            (T = ceil(N / 64); this tile = column t.x)
//   part ids   u32  [M, T]  right behind them
// The FP32 accumulators are exactly the ones the OUT_F32 store would have written (same K loop / epilogue), so the winner
// is the argmax of the materialized logits. `tg` = 16 x 64 floats of threadgroup memory (the host guarantees >= 4 KiB).
template <typename CT>
static inline void dq_nax_argmax_epilogue(thread CT& acc, device void* y, constant DqNaxParams& p, uint m0, uint n0,
                                          uint tile, threadgroup float* tg, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the K loop's scale tables alias `tg`
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto c = acc.get_multidimensional_index(i);
            tg[uint(c[1]) * DQ_NAX_BN + uint(c[0])] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tid >> 3;  // 16 rows x 8 threads; each thread scans 8 ascending columns
    const uint sub = tid & 7u;
    float best = -FLT_MAX;
    uint best_i = 0xFFFFFFFFu;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0u; j < 8u; ++j) {
        const uint cn = sub * 8u + j;
        const uint n = n0 + cn;
        if (n < p.N) {
            const float v = tg[row * DQ_NAX_BN + cn];
            if (dq_argmax_better(v, n, best, best_i)) {
                best = v;
                best_i = n;
            }
        }
    }
    // The 8 threads of a row live in one simdgroup (aligned groups of 8 lanes): all lanes shuffle, rows >= M just skip the store.
    _Pragma("clang loop unroll(full)")
    for (uint off = 1u; off < 8u; off <<= 1) {
        const float ov = simd_shuffle_xor(best, ushort(off));
        const uint oi = simd_shuffle_xor(best_i, ushort(off));
        if (dq_argmax_better(ov, oi, best, best_i)) {
            best = ov;
            best_i = oi;
        }
    }
    const uint m = m0 + row;
    if (sub == 0u && m < p.M) {
        const uint T = (p.N + DQ_NAX_BN - 1u) / DQ_NAX_BN;
        device float* pv = reinterpret_cast<device float*>(y);
        device uint* pi = reinterpret_cast<device uint*>(pv + ulong(p.M) * ulong(T));
        pv[ulong(m) * ulong(T) + tile] = best;
        pi[ulong(m) * ulong(T) + tile] = best_i;
    }
}

template <bool FULL, typename CT>
static inline void dq_nax_scale_acc_tg(thread CT& part, thread CT& acc, threadgroup const float* tg_s) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < part.get_capacity(); ++i) {
        if (part.is_valid_element(i)) {
            const uint cn = uint(part.get_multidimensional_index(i)[0]);
            acc[i] = fma(part[i], tg_s[cn], acc[i]);
        }
    }
}

// Scale decode with the hardware fp16 -> fp32 convert (exact for normals / subnormals / Inf / NaN); bf16 as before.
// NOTE: never put a data-dependent `if (cn != last)` into a cooperative-tensor FMA loop: measured -30..-40% on M5 Max.
static inline float dq_nax_scale(ushort raw, bool bf) {
    return bf ? dq_bf16_to_f32(raw) : float(as_type<half>(raw));
}

// REGISTER RULE (M5 Max NAX, measured): at most THREE 32-float cooperative tensors per thread (p0, p1, acc); a 4th+
// spills to the device stack (-35..-45%). Do not add partials (no 4-group unroll).
template <bool FULL, typename CT>
static inline void dq_nax_scale_acc_tg2(thread CT& p0, thread CT& p1, thread CT& acc,
                                        threadgroup const float* tg_s0, threadgroup const float* tg_s1) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const uint cn = uint(acc.get_multidimensional_index(i)[0]);
            acc[i] = fma(p1[i], tg_s1[cn], fma(p0[i], tg_s0[cn], acc[i]));
        }
    }
}

template <bool FULL, typename CT>
static inline void dq_nax_scale_acc_tg_h(thread CT& part, thread CT& acc, threadgroup const half* tg_h) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < part.get_capacity(); ++i) {
        if (part.is_valid_element(i)) {
            const uint cn = uint(part.get_multidimensional_index(i)[0]);
            acc[i] = fma(part[i], float(tg_h[cn]), acc[i]);
        }
    }
}

// Verify once per thread (outside the K loop) that cooperative_tensor<64, 64> has the 4-aligned 2-block column
// layout (col_lo+0..3, col_hi+0..3) so scale loads can be vectorized as half4/float4 and hoisted into registers.
template <typename CT>
static inline bool dq_nax_check_hoist4(thread const CT& ct, thread uint& col_lo, thread uint& col_hi) {
    if (ct.get_capacity() != 32u) {
        return false;
    }
    col_lo = uint(ct.get_multidimensional_index(uint16_t(0))[0]);
    col_hi = uint(ct.get_multidimensional_index(uint16_t(8))[0]);
    if ((col_lo & 3u) != 0u || (col_hi & 3u) != 0u) {
        return false;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32u; ++i) {
        if (!ct.is_valid_element(i) ||
            uint(ct.get_multidimensional_index(i)[0]) != (((i & 8u) == 0u ? col_lo : col_hi) + (i & 3u))) {
            return false;
        }
    }
    return true;
}

template <typename CT>
static inline void dq_nax_scale_acc_hoist1(thread const CT& part, thread CT& acc, float4 s_lo, float4 s_hi) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32u; ++i) {
        const float sc = ((i & 8u) == 0u) ? s_lo[i & 3u] : s_hi[i & 3u];
        acc[i] = fma(part[i], sc, acc[i]);
    }
}

template <typename CT>
static inline void dq_nax_scale_acc_hoist2(thread const CT& p0, thread const CT& p1, thread CT& acc, float4 s0_lo,
                                           float4 s0_hi, float4 s1_lo, float4 s1_hi) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32u; ++i) {
        const float sc0 = ((i & 8u) == 0u) ? s0_lo[i & 3u] : s0_hi[i & 3u];
        const float sc1 = ((i & 8u) == 0u) ? s1_lo[i & 3u] : s1_hi[i & 3u];
        acc[i] = fma(p1[i], sc1, fma(p0[i], sc0, acc[i]));
    }
}

// P6P: BF16 twin of dq_nax_scale_acc_tg_h (raw bf16 bits in threadgroup memory; bfloat -> float is exact).
template <bool FULL, typename CT>
static inline void dq_nax_scale_acc_tg_bf(thread CT& part, thread CT& acc, threadgroup const bfloat* tg_b) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < part.get_capacity(); ++i) {
        if (part.is_valid_element(i)) {
            const uint cn = uint(part.get_multidimensional_index(i)[0]);
            acc[i] = fma(part[i], float(tg_b[cn]), acc[i]);
        }
    }
}

// 16-bit scale table entry (ST = half | bfloat): the raw fp16 / bf16 bits, reinterpreted (never converted).
template <typename ST>
static inline ST dq_nax_scale_raw(ushort raw) {
    return as_type<ST>(raw);
}
// The preloaded 16-bit scale table (KG <= 32 groups x BN = 64 columns x 2 B) fits the 4 KiB P6K / P6P budget.
static_assert(DQ_NAX_PRELOAD_KG * DQ_NAX_BN * 2u == 4096u, "16-bit scale preload table must stay 4 KiB");

// P6K fast path for DQ_A_BF16 (BMT == 64, KG <= 32): single-partial p0 loop (64 vs 96 CT regs/thread) + 16-bit TG scale
// table (ST = half for FP16 scales, bfloat for BF16 scales since P6P) + 4-wide register-hoisted scale loads. Both
// fp16 -> fp32 and bf16 -> fp32 are exact, so this is bitwise identical to the FP32-table / tg2 path.
template <typename TB, uint G, bool FULL, uint BMT, bool ARGMAX, typename ST>
static inline void dq_nax_gemm_bf16_p6k_fast(device const uchar* w, device const ushort* s, device const void* x,
                                             device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                             constant DqNaxParams& p, uint m0, uint n0, uint tid,
                                             threadgroup bfloat* stage) {
    using namespace mpp::tensor_ops;
    constexpr int GK = int(G);
    constexpr int BM = int(BMT);
    constexpr int BN = int(DQ_NAX_BN);
    const uint KG = p.K / G;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(m0));
    auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    uint col_lo = 0u, col_hi = 0u;
    const bool hoist4 = dq_nax_check_hoist4(acc, col_lo, col_hi);
    threadgroup ST* tg_h = reinterpret_cast<threadgroup ST*>(stage);
    for (uint i = tid; i < KG * DQ_NAX_BN; i += 128u) {
        const uint c = i / KG;
        const uint kg = i - c * KG;
        const uint n = n0 + c;
        tg_h[kg * DQ_NAX_BN + c] = dq_nax_scale_raw<ST>((FULL || n < p.N) ? s[ulong(n) * ulong(KG) + kg] : ushort(0));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < KG; ++g) {
        auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * G), int(m0));
        auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int(g * G), int(n0));
        op.run(tA0, tB0, p0);
        threadgroup const ST* gp = tg_h + g * DQ_NAX_BN;
        if (hoist4) {
            using ST4 = vec<ST, 4>;
            const float4 slo = float4(*reinterpret_cast<threadgroup const ST4*>(gp + col_lo));
            const float4 shi = float4(*reinterpret_cast<threadgroup const ST4*>(gp + col_hi));
            dq_nax_scale_acc_hoist1(p0, acc, slo, shi);
        } else if constexpr (is_same_v<ST, half>) {
            dq_nax_scale_acc_tg_h<FULL>(p0, acc, gp);
        } else {
            dq_nax_scale_acc_tg_bf<FULL>(p0, acc, gp);
        }
    }
    if constexpr (ARGMAX) {
        dq_nax_argmax_epilogue(acc, y, p, m0, n0, n0 / DQ_NAX_BN, reinterpret_cast<threadgroup float*>(stage), tid);
    } else {
        dq_nax_store_bf_or_tile<BN, BM, FULL>(acc, op, sA0, sB0, y, hc_x, hc_inj, p, m0, n0);
    }
}

// bfloat A x {int8_t | int4b_format | int2b_format} B (device) -> FP32, tilek = G, group-scale epilogue per chunk.
// FULL = interior tile (static slices, no bounds predicates); the K loop / epilogue order is identical either way.
// SPLIT (P6R split-K, BM = 16 kernels): reduce only K groups [g_lo, g_lo + kgl) (g_lo * G a multiple of 128); every
// index below is `gb + local` with gb = 0 / KGL = KG when !SPLIT (identical code and arithmetic to the pre-P6R tile).
template <typename TB, uint G, uint AMODE, bool FULL, uint BMT = DQ_NAX_BM, bool ARGMAX = false, bool SPLIT = false>
static inline void dq_nax_gemm_bf_tile(device const uchar* w, device const ushort* s, device const void* x,
                                       device const uint* sign_bits, device void* y, device ushort* hc_x,
                                       device const ushort* hc_inj, constant DqNaxParams& p, uint m0,
                                       uint n0, uint sg, uint lane, threadgroup bfloat* stage,
                                       threadgroup float* tg_s0, threadgroup float* tg_s1, uint g_lo = 0u,
                                       uint kgl = 0u) {
    using namespace mpp::tensor_ops;
    constexpr int GK = int(G);
    constexpr int BM = int(BMT);
    constexpr int BN = int(DQ_NAX_BN);
    const uint KG = p.K / G;               // scale row stride (full K)
    const uint gb = SPLIT ? g_lo : 0u;     // first global group of this threadgroup
    const uint KGL = SPLIT ? kgl : KG;     // groups reduced by this threadgroup
    const bool bf = dq_scale_is_bf16(p.mode);
    const uint tid = sg * 32u + lane;
    const bool p6h = (p.mode & DQ_MODE_NO_P6H_OPT) == 0u;
    const bool p6k = p6h && (p.mode & DQ_MODE_NO_P6K_OPT) == 0u;
    if constexpr (AMODE == DQ_A_BF16 && BMT == 64u && !ARGMAX && !SPLIT) {
        // P6P: BF16 scales take the fast path too (bfloat table). DQ_MODE_P6P_NO_BF16_FAST (benchmarks only, never set
        // by DqKernels) restores the pre-P6P BF16-scale route (P6H p0/p1 FP32 table + hoist4) for paired A/Bs.
        if (p6k && KG <= DQ_NAX_PRELOAD_KG && !(bf && (p.mode & DQ_MODE_P6P_NO_BF16_FAST) != 0u)) {
            if (bf) {
                dq_nax_gemm_bf16_p6k_fast<TB, G, FULL, BMT, ARGMAX, bfloat>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                            stage);
            } else {
                dq_nax_gemm_bf16_p6k_fast<TB, G, FULL, BMT, ARGMAX, half>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                          stage);
            }
            return;
        }
    }
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    if constexpr (AMODE == DQ_A_BF16) {
        using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
        TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x)), dextents<int, 2>(int(p.K), int(p.M)),
               array<int, 2>{1, int(p.x_stride)});
        auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(m0));
        auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
        auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        uint col_lo = 0u, col_hi = 0u;
        const bool tg_carved = (tg_s0 == nullptr);
        const bool hoist4 = p6k && (BMT == 64u) && dq_nax_check_hoist4(acc, col_lo, col_hi);
        const bool hoist4_tail = hoist4 && tg_carved;
        uint g = 0u;
        if (tg_carved) {  // no static arrays in the kernel: carve them from the front of `stage` (16B aligned)
            tg_s0 = reinterpret_cast<threadgroup float*>(stage);
            tg_s1 = tg_s0 + DQ_NAX_BN;
        }
        if (KGL <= DQ_NAX_PRELOAD_KG) {
            threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(stage);
            if (p6h) {
                // P6H: row-coalesced preload (adjacent threads read adjacent kg of one row) + hardware fp16 decode.
                for (uint i = tid; i < KGL * DQ_NAX_BN; i += 128u) {
                    const uint c = i / KGL;
                    const uint kg = i - c * KGL;
                    const uint n = n0 + c;
                    tg_s[kg * DQ_NAX_BN + c] =
                        (FULL || n < p.N) ? dq_nax_scale(s[ulong(n) * ulong(KG) + gb + kg], bf) : 0.0f;
                }
            } else {
                for (uint i = tid; i < KGL * DQ_NAX_BN; i += 128u) {
                    const uint kg = i / DQ_NAX_BN;
                    const uint c = i % DQ_NAX_BN;
                    const uint n = n0 + c;
                    tg_s[i] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + gb + kg], bf) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (; g + 1u < KGL; g += 2u) {
                auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g) * G), int(m0));
                auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g) * G), int(n0));
                auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g + 1u) * G), int(m0));
                auto tB1 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g + 1u) * G), int(n0));
                op.run(tA0, tB0, p0);
                op.run(tA1, tB1, p1);
                threadgroup const float* sp0 = tg_s + g * DQ_NAX_BN;
                threadgroup const float* sp1 = tg_s + (g + 1u) * DQ_NAX_BN;
                if (hoist4) {
                    const float4 s0l = *reinterpret_cast<threadgroup const float4*>(sp0 + col_lo);
                    const float4 s0h = *reinterpret_cast<threadgroup const float4*>(sp0 + col_hi);
                    const float4 s1l = *reinterpret_cast<threadgroup const float4*>(sp1 + col_lo);
                    const float4 s1h = *reinterpret_cast<threadgroup const float4*>(sp1 + col_hi);
                    dq_nax_scale_acc_hoist2(p0, p1, acc, s0l, s0h, s1l, s1h);
                } else {
                    dq_nax_scale_acc_tg2<FULL>(p0, p1, acc, sp0, sp1);
                }
            }
            if (g < KGL) {
                auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g) * G), int(m0));
                auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g) * G), int(n0));
                op.run(tA0, tB0, p0);
                threadgroup const float* sp0 = tg_s + g * DQ_NAX_BN;
                if (hoist4) {
                    const float4 s0l = *reinterpret_cast<threadgroup const float4*>(sp0 + col_lo);
                    const float4 s0h = *reinterpret_cast<threadgroup const float4*>(sp0 + col_hi);
                    dq_nax_scale_acc_hoist1(p0, acc, s0l, s0h);
                } else {
                    dq_nax_scale_acc_tg<FULL>(p0, acc, sp0);
                }
            }
        } else {
            for (; g + 1u < KGL; g += 2u) {
                if (g > 0u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < DQ_NAX_BN) {
                    const uint n = n0 + tid;
                    tg_s0[tid] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + gb + g], bf) : 0.0f;
                } else {
                    const uint c = tid - DQ_NAX_BN;
                    const uint n = n0 + c;
                    tg_s1[c] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + gb + (g + 1u)], bf) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g) * G), int(m0));
                auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g) * G), int(n0));
                auto tA1 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g + 1u) * G), int(m0));
                auto tB1 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g + 1u) * G), int(n0));
                op.run(tA0, tB0, p0);
                op.run(tA1, tB1, p1);
                if (hoist4_tail) {
                    const float4 s0l = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_lo);
                    const float4 s0h = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_hi);
                    const float4 s1l = *reinterpret_cast<threadgroup const float4*>(tg_s1 + col_lo);
                    const float4 s1h = *reinterpret_cast<threadgroup const float4*>(tg_s1 + col_hi);
                    dq_nax_scale_acc_hoist2(p0, p1, acc, s0l, s0h, s1l, s1h);
                } else {
                    dq_nax_scale_acc_tg2<FULL>(p0, p1, acc, tg_s0, tg_s1);
                }
            }
            if (g < KGL) {
                if (g > 0u) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < DQ_NAX_BN) {
                    const uint n = n0 + tid;
                    tg_s0[tid] = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + gb + g], bf) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int((gb + g) * G), int(m0));
                auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int((gb + g) * G), int(n0));
                op.run(tA0, tB0, p0);
                if (hoist4_tail) {
                    const float4 s0l = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_lo);
                    const float4 s0h = *reinterpret_cast<threadgroup const float4*>(tg_s0 + col_hi);
                    dq_nax_scale_acc_hoist1(p0, acc, s0l, s0h);
                } else {
                    dq_nax_scale_acc_tg<FULL>(p0, acc, tg_s0);
                }
            }
        }
        if constexpr (ARGMAX) {
            dq_nax_argmax_epilogue(acc, y, p, m0, n0, n0 / DQ_NAX_BN, reinterpret_cast<threadgroup float*>(stage), tid);
        } else {
            dq_nax_store_bf_or_tile<BN, BM, FULL>(acc, op, sA0, sB0, y, hc_x, hc_inj, p, m0, n0);
        }
    } else {
        // The staged A tile is always a full BM x 128 block (rows >= M staged as 0).
        using TAT = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
        TAT tA(stage, dextents<int, 2>(int(DQ_NAX_SK), BM), array<int, 2>{1, int(DQ_NAX_SK)});
        auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, 0);
        auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
        auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        const uint nkb = SPLIT ? (KGL * G) / DQ_NAX_SK : p.K / DQ_NAX_SK;  // 128-column blocks reduced here
        const uint kbb = SPLIT ? (gb * G) / DQ_NAX_SK : 0u;               // first global block
        // tg_s0 / tg_s1 carved behind the A tile unless the kernel passed its own arrays (i2). P6H: hardware fp16
        // scale decode, no leading barrier at kb == 0 (nothing was staged before), and for G == 64 the two NAX
        // products of a block are issued back to back (p1) before one fused tg2 epilogue.
        const bool p6h = (p.mode & DQ_MODE_NO_P6H_OPT) == 0u;
        if (tg_s0 == nullptr) {
            tg_s0 = reinterpret_cast<threadgroup float*>(stage + BMT * DQ_NAX_SK);
            tg_s1 = tg_s0 + DQ_NAX_BN;
        }
        auto p1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        for (uint kbl = 0u; kbl < nkb; ++kbl) {
            const uint kb = kbb + kbl;  // global block (== kbl when !SPLIT)
            if (!p6h || kbl > 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            dq_nax_stage_a<AMODE, BMT>(stage, x, sign_bits, p, m0, kb, sg, lane);
            if constexpr (DQ_NAX_SK / G == 2u) {
                if (tid < DQ_NAX_BN) {
                    const uint n = n0 + tid;
                    const ushort r = (FULL || n < p.N) ? s[ulong(n) * ulong(KG) + kb * 2u] : ushort(0);
                    tg_s0[tid] = p6h ? dq_nax_scale(r, bf) : dq_scale(r, bf);
                } else {
                    const uint c = tid - DQ_NAX_BN;
                    const uint n = n0 + c;
                    const ushort r = (FULL || n < p.N) ? s[ulong(n) * ulong(KG) + kb * 2u + 1u] : ushort(0);
                    tg_s1[c] = p6h ? dq_nax_scale(r, bf) : dq_scale(r, bf);
                }
            } else {
                if (tid < DQ_NAX_BN) {
                    const uint n = n0 + tid;
                    const ushort r = (FULL || n < p.N) ? s[ulong(n) * ulong(KG) + kb] : ushort(0);
                    tg_s0[tid] = p6h ? dq_nax_scale(r, bf) : dq_scale(r, bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (DQ_NAX_SK / G == 2u) {
                auto sA1 = dq_nax_slice<GK, BM, FULL>(tA, int(G), 0);
                auto sB1 = dq_nax_slice<GK, BN, FULL>(tB, int(kb * DQ_NAX_SK + G), int(n0));
                auto sA_0 = dq_nax_slice<GK, BM, FULL>(tA, 0, 0);
                auto sB_0 = dq_nax_slice<GK, BN, FULL>(tB, int(kb * DQ_NAX_SK), int(n0));
                if (p6h) {
                    op.run(sA_0, sB_0, part);
                    op.run(sA1, sB1, p1);
                    dq_nax_scale_acc_tg2<FULL>(part, p1, acc, tg_s0, tg_s1);
                } else {
                    op.run(sA_0, sB_0, part);
                    dq_nax_scale_acc_tg<FULL>(part, acc, tg_s0);
                    op.run(sA1, sB1, part);
                    dq_nax_scale_acc_tg<FULL>(part, acc, tg_s1);
                }
            } else {
                auto sA_0 = dq_nax_slice<GK, BM, FULL>(tA, 0, 0);
                auto sB_0 = dq_nax_slice<GK, BN, FULL>(tB, int(kb * DQ_NAX_SK), int(n0));
                op.run(sA_0, sB_0, part);
                dq_nax_scale_acc_tg<FULL>(part, acc, tg_s0);
            }
        }
        if constexpr (ARGMAX) {
            dq_nax_argmax_epilogue(acc, y, p, m0, n0, n0 / DQ_NAX_BN, reinterpret_cast<threadgroup float*>(stage), tid);
        } else {
            dq_nax_store_bf_or_tile<BN, BM, FULL>(acc, op, sA0, sB0, y, hc_x, hc_inj, p, m0, n0);
        }
    }
}

template <typename TB, uint G, uint AMODE, uint BMT, bool ARGMAX = false, bool SPLIT = false>
static inline void dq_nax_gemm_bf(device const uchar* w, device const ushort* s, device const void* x,
                                  device const uint* sign_bits, device void* y, device ushort* hc_x,
                                  device const ushort* hc_inj, constant DqNaxParams& p, uint2 tg,
                                  uint sg, uint lane, threadgroup bfloat* stage,
                                  threadgroup float* tg_s0, threadgroup float* tg_s1) {
    const uint tiles_m = (p.M + BMT - 1u) / BMT;
    const uint tiles_n = (p.N + DQ_NAX_BN - 1u) / DQ_NAX_BN;
    // P6R split-K (dq_nax_split_count): decode the split before the swizzle / bounds check; FP32 partial tile per split.
    uint g_lo = 0u, kgl = 0u;
    if constexpr (SPLIT) {
        const uint S = dq_nax_split_count(p);
        const uint ks = tg.y / tiles_m;
        tg.y -= ks * tiles_m;
        if (ks >= S) {
            return;  // threadgroup-uniform
        }
        kgl = (p.K / G) / S;
        g_lo = ks * kgl;
        y = reinterpret_cast<device float*>(y) + ulong(ks) * ulong(p.M) * ulong(p.y_stride);
    }
    uint swz = (tiles_m >= 4u && tiles_n >= 4u) ? 2u : 0u;
    // P6H: larger M-tile groups per weight strip => fewer weight re-reads (16 tiles = 1024 rows, else 8).
    if ((p.mode & DQ_MODE_NO_P6H_OPT) == 0u) {
        // M <= 1024 (tiles_m <= 16): A is small enough that the legacy group of 4 won; 8 tiles from M >= 1088; 16 tiles
        // only when the A strip stays moderate (M >= 2048 and K > 2048 won +3..8%; K = 2048, N = 8192 lost 4%).
        if (tiles_m >= 32u && tiles_n >= 8u && p.K > 2048u) {
            swz = 4u;
        } else if (tiles_m >= 17u && tiles_n >= 4u) {
            swz = 3u;
        }
    }
    const uint2 t = dq_nax_swizzle(tg, tiles_m, tiles_n, swz);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;  // threadgroup-uniform
    }
    const uint m0 = t.y * BMT;
    const uint n0 = t.x * DQ_NAX_BN;
    if (m0 + BMT <= p.M && n0 + DQ_NAX_BN <= p.N) {  // threadgroup-uniform
        dq_nax_gemm_bf_tile<TB, G, AMODE, true, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, m0, n0, sg,
                                                                    lane, stage, tg_s0, tg_s1, g_lo, kgl);
    } else {
        dq_nax_gemm_bf_tile<TB, G, AMODE, false, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, m0, n0, sg,
                                                                     lane, stage, tg_s0, tg_s1, g_lo, kgl);
    }
}

// Runtime (G, amode) -> monomorphic instantiation (uniform switch). BMT = output tile rows (64 default, 16 small-M);
// SPLIT = P6R split-K BM = 16 kernels (dyn_dq_gemm_nax_bm16_sk_*).
template <typename TB, uint BMT = DQ_NAX_BM, bool ARGMAX = false, bool SPLIT = false>
static inline void dq_nax_gemm_bf_dispatch(device const uchar* w, device const ushort* s, device const void* x,
                                           device const uint* sign_bits, device void* y, device ushort* hc_x,
                                           device const ushort* hc_inj, constant DqNaxParams& p,
                                           uint2 tg, uint sg, uint lane, threadgroup bfloat* stage,
                                           threadgroup float* tg_s0, threadgroup float* tg_s1) {
    if (p.G == 128u) {
        if (p.amode == DQ_A_FUSED) {
            dq_nax_gemm_bf<TB, 128u, DQ_A_FUSED, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                     stage, tg_s0, tg_s1);
        } else if (p.amode == DQ_A_F32) {
            dq_nax_gemm_bf<TB, 128u, DQ_A_F32, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                   stage, tg_s0, tg_s1);
        } else {
            dq_nax_gemm_bf<TB, 128u, DQ_A_BF16, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                    stage, tg_s0, tg_s1);
        }
    } else {
        if (p.amode == DQ_A_FUSED) {
            dq_nax_gemm_bf<TB, 64u, DQ_A_FUSED, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                    stage, tg_s0, tg_s1);
        } else if (p.amode == DQ_A_F32) {
            dq_nax_gemm_bf<TB, 64u, DQ_A_F32, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                  stage, tg_s0, tg_s1);
        } else {
            dq_nax_gemm_bf<TB, 64u, DQ_A_BF16, BMT, ARGMAX, SPLIT>(w, s, x, sign_bits, y, hc_x, hc_inj, p, tg, sg, lane,
                                                                   stage, tg_s0, tg_s1);
        }
    }
}

// =========================================================================================================
// P6P: BM = 128 x BN = 64 dense NAX tile, 8 simdgroups (256 threads), DQ_A_BF16 only (rollback:
// DYNAMO_NO_P6P_DQ_NAX_BM128=1). 128 x 64 / 256 threads = 32 output elements per thread (the 64 x 64 / NSG = 4 VGPR
// budget: p0 + acc = 64 CT floats), and every weight chunk read from device feeds 2x the rows. Same K loop as P6K:
// tilek = G, acc = fma(p0, s[n, g], acc) chunks ascending, 16-bit scale table preloaded into threadgroup memory
// (KG <= 32 => <= 4 KiB; ST = half | bfloat = the raw scale bits) + the hoist4 register path when the 128 x 64 /
// NSG = 8 cooperative-tensor layout passes dq_nax_check_hoist4 (else the scalar TG-table loop). KG > 32 is never
// routed here by the host; it still runs correctly via the device-direct dq_nax_scale_acc (no TG table).
// Staged A modes (F32 / FUSED) are NOT supported: a 128 x 128 bfloat A tile is 32 KiB (> the 16 KiB budget).
// =========================================================================================================
#define DQ_NAX_BM128 128u
#define DQ_NAX_BM128_THREADS 256u
// Benchmark-only (never set by DqKernels): bm128 without the L2 M-tile swizzle (row-major tile order).
#define DQ_MODE_P6P_BM128_NO_SWZ (1u << 9)

template <typename TB, uint G, bool FULL, bool ARGMAX, typename ST>
static inline void dq_nax_gemm_bf16_bm128_p6p(device const uchar* w, device const ushort* s, device const void* x,
                                              device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                              constant DqNaxParams& p, uint m0, uint n0, uint tid,
                                              threadgroup bfloat* stage) {
    static_assert(!ARGMAX, "the fused argmax epilogue assumes the 16-row / 128-thread tile");
    using namespace mpp::tensor_ops;
    constexpr int GK = int(G);
    constexpr int BM = int(DQ_NAX_BM128);
    constexpr int BN = int(DQ_NAX_BN);
    const uint KG = p.K / G;
    using TAT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device bfloat*>(const_cast<device void*>(x)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(m0));
    auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
    auto p0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    if (KG <= DQ_NAX_PRELOAD_KG) {
        uint col_lo = 0u, col_hi = 0u;
        const bool hoist4 = dq_nax_check_hoist4(acc, col_lo, col_hi);
        threadgroup ST* tg_h = reinterpret_cast<threadgroup ST*>(stage);
        for (uint i = tid; i < KG * DQ_NAX_BN; i += DQ_NAX_BM128_THREADS) {  // row-coalesced (adjacent kg of one row)
            const uint c = i / KG;
            const uint kg = i - c * KG;
            const uint n = n0 + c;
            tg_h[kg * DQ_NAX_BN + c] = dq_nax_scale_raw<ST>((FULL || n < p.N) ? s[ulong(n) * ulong(KG) + kg] : ushort(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < KG; ++g) {
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * G), int(m0));
            auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int(g * G), int(n0));
            op.run(tA0, tB0, p0);
            threadgroup const ST* gp = tg_h + g * DQ_NAX_BN;
            if (hoist4) {
                using ST4 = vec<ST, 4>;
                const float4 slo = float4(*reinterpret_cast<threadgroup const ST4*>(gp + col_lo));
                const float4 shi = float4(*reinterpret_cast<threadgroup const ST4*>(gp + col_hi));
                dq_nax_scale_acc_hoist1(p0, acc, slo, shi);
            } else if constexpr (is_same_v<ST, half>) {
                dq_nax_scale_acc_tg_h<FULL>(p0, acc, gp);
            } else {
                dq_nax_scale_acc_tg_bf<FULL>(p0, acc, gp);
            }
        }
    } else {
        const bool bf = dq_scale_is_bf16(p.mode);
        for (uint g = 0u; g < KG; ++g) {
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * G), int(m0));
            auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int(g * G), int(n0));
            op.run(tA0, tB0, p0);
            dq_nax_scale_acc<FULL>(p0, acc, s, n0, p.N, KG, g, bf);
        }
    }
    dq_nax_store_bf_or_tile<BN, BM, FULL>(acc, op, sA0, sB0, y, hc_x, hc_inj, p, m0, n0);
}

// Grid (ceil(N / 64), ceil(M / 128)) x 256 threads. L2 M-tile swizzle = the P6H row-group sizes expressed in 128-row
// tiles (256 rows from M > 128, 512 rows from M > 1024, 1024 rows for M >= ~2K with K > 2048).
template <typename TB, uint G>
static inline void dq_nax_gemm_bm128(device const uchar* w, device const ushort* s, device const void* x,
                                     device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                     constant DqNaxParams& p, uint2 tg, uint tid, threadgroup bfloat* stage) {
    const uint tiles_m = (p.M + DQ_NAX_BM128 - 1u) / DQ_NAX_BM128;
    const uint tiles_n = (p.N + DQ_NAX_BN - 1u) / DQ_NAX_BN;
    uint swz = 0u;
    if ((p.mode & DQ_MODE_P6P_BM128_NO_SWZ) != 0u) {
        swz = 0u;
    } else if (tiles_m >= 16u && tiles_n >= 8u && p.K > 2048u) {
        swz = 3u;
    } else if (tiles_m >= 9u && tiles_n >= 4u) {
        swz = 2u;
    } else if (tiles_m >= 2u && tiles_n >= 4u) {
        swz = 1u;
    }
    const uint2 t = dq_nax_swizzle(tg, tiles_m, tiles_n, swz);
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;  // threadgroup-uniform
    }
    const uint m0 = t.y * DQ_NAX_BM128;
    const uint n0 = t.x * DQ_NAX_BN;
    const bool full = m0 + DQ_NAX_BM128 <= p.M && n0 + DQ_NAX_BN <= p.N;  // threadgroup-uniform
    if (dq_scale_is_bf16(p.mode)) {
        if (full) {
            dq_nax_gemm_bf16_bm128_p6p<TB, G, true, false, bfloat>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid, stage);
        } else {
            dq_nax_gemm_bf16_bm128_p6p<TB, G, false, false, bfloat>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid, stage);
        }
    } else {
        if (full) {
            dq_nax_gemm_bf16_bm128_p6p<TB, G, true, false, half>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid, stage);
        } else {
            dq_nax_gemm_bf16_bm128_p6p<TB, G, false, false, half>(w, s, x, y, hc_x, hc_inj, p, m0, n0, tid, stage);
        }
    }
}

template <typename TB>
static inline void dq_nax_gemm_bm128_dispatch(device const uchar* w, device const ushort* s, device const void* x,
                                              device void* y, device ushort* hc_x, device const ushort* hc_inj,
                                              constant DqNaxParams& p, uint2 tg, uint tid, threadgroup bfloat* stage) {
    if (p.G == 128u) {
        dq_nax_gemm_bm128<TB, 128u>(w, s, x, y, hc_x, hc_inj, p, tg, tid, stage);
    } else {
        dq_nax_gemm_bm128<TB, 64u>(w, s, x, y, hc_x, hc_inj, p, tg, tid, stage);
    }
}

// A8 (spec §1.6, §3.2): int8 A (device, x_stride) x {int8_t | int4b | int2b} B (device) -> exact int32 per chunk,
// FP32 epilogue y += (s_x[m, ⌊g·G/128⌋] · s[n, g]) · float(acc32_g), chunks ascending. s_x: FP32 [M, K/128].
template <typename TB, uint G, bool FULL>
static inline void dq_nax_gemm_a8_tile(device const uchar* w, device const ushort* s, device const char* q,
                                       device const float* s_x, device void* y, device ushort* hc_x,
                                       device const ushort* hc_inj, constant DqNaxParams& p, uint m0,
                                       uint n0) {
    using namespace mpp::tensor_ops;
    constexpr int GK = int(G);
    constexpr int BM = int(DQ_NAX_BM);
    constexpr int BN = int(DQ_NAX_BN);
    const uint KG = p.K / G;
    const uint KB = p.K / 128u;
    const bool bf = dq_scale_is_bf16(p.mode);
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device char*>(q)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(m0));
    auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    float acc[DQ_NAX_CAP];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < DQ_NAX_CAP; ++i) {
        acc[i] = 0.0f;
    }
    for (uint g = 0u; g < KG; ++g) {
        auto sA = dq_nax_slice<GK, BM, FULL>(tA, int(g * G), int(m0));
        auto sB = dq_nax_slice<GK, BN, FULL>(tB, int(g * G), int(n0));
        op.run(sA, sB, part);
        const uint xb = (g * G) / 128u;
        // Scales reloaded only when this thread's column (c[0]) / row (c[1]) changes; FULL drops the predicates.
        uint last_n = 0xFFFFFFFFu;
        uint last_m = 0xFFFFFFFFu;
        float sw = 0.0f;
        float sx = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < part.get_capacity(); ++i) {
            if (part.is_valid_element(i)) {
                const auto c = part.get_multidimensional_index(i);
                const uint cn = uint(c[0]);
                const uint cm = uint(c[1]);
                if (cn != last_n) {
                    last_n = cn;
                    const uint n = n0 + cn;
                    sw = (FULL || n < p.N) ? dq_scale(s[ulong(n) * ulong(KG) + g], bf) : 0.0f;
                }
                if (cm != last_m) {
                    last_m = cm;
                    const uint m = m0 + cm;
                    sx = (FULL || m < p.M) ? s_x[ulong(m) * ulong(KB) + xb] : 0.0f;
                }
                acc[i] = fma(sx * sw, float(part[i]), acc[i]);
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < part.get_capacity(); ++i) {
        if (part.is_valid_element(i)) {
            const auto c = part.get_multidimensional_index(i);
            const uint n = n0 + uint(c[0]);
            const uint m = m0 + uint(c[1]);
            if (FULL || (m < p.M && n < p.N)) {
                dq_nax_store(y, hc_x, hc_inj, p, m, n, acc[i]);
            }
        }
    }
}

template <typename TB, uint G>
static inline void dq_nax_gemm_a8(device const uchar* w, device const ushort* s, device const char* q,
                                  device const float* s_x, device void* y, device ushort* hc_x,
                                  device const ushort* hc_inj, constant DqNaxParams& p, uint2 tg) {
    const uint m0 = tg.y * DQ_NAX_BM;
    const uint n0 = tg.x * DQ_NAX_BN;
    if (m0 >= p.M || n0 >= p.N) {
        return;  // threadgroup-uniform
    }
    if (m0 + DQ_NAX_BM <= p.M && n0 + DQ_NAX_BN <= p.N) {  // threadgroup-uniform
        dq_nax_gemm_a8_tile<TB, G, true>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0);
    } else {
        dq_nax_gemm_a8_tile<TB, G, false>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0);
    }
}

template <typename TB>
static inline void dq_nax_gemm_a8_dispatch(device const uchar* w, device const ushort* s, device const char* q,
                                           device const float* s_x, device void* y, device ushort* hc_x,
                                           device const ushort* hc_inj, constant DqNaxParams& p,
                                           uint2 tg) {
    if (p.G == 128u) {
        dq_nax_gemm_a8<TB, 128u>(w, s, q, s_x, y, hc_x, hc_inj, p, tg);
    } else {
        dq_nax_gemm_a8<TB, 64u>(w, s, q, s_x, y, hc_x, hc_inj, p, tg);
    }
}

// =========================================================================================================
// P6Q A8 dense NAX (dyn_dq_gemm_nax_a8_{i8,i4} 64 x 64 and dyn_dq_gemm_nax_a8_bm16_{i8,i4} 16 x 64; 128 threads).
// Same contract as dq_nax_gemm_a8_tile (exact int32 chunk sums, FP32 epilogue acc = fma(s_x * s, float(acc32), acc),
// chunks ascending => bitwise identical to the legacy tile), but:
//   * s[n, g] preloaded into threadgroup memory as the raw 16-bit bits (ST = half | bfloat; row-coalesced reads) once
//     per K window of WKG groups; s_x[m, kb] either read from device per chunk (issued ahead of op.run; 64 x 64) or
//     preloaded as an FP32 [kb][row] table (16 x 64) — VAR below;
//   * branch-free epilogue: register-hoisted float4 s (4-aligned column pairs) x 4 per-thread s_x rows when the
//     int32 destination layout passes dq_a8_check_hoist (64 x 64), else the scalar per-element loop (16 x 64);
//   * compile-time KG = 16 | 32 for G = 128 (Qwen4 K = 2048 | 4096); L2 M-tile swizzle; FP32 accumulator cooperative
//     tensor => cooperative BF16 tile store on interior tiles.
// Rollback (DYNAMO_NO_P6Q_A8_NAX=1): DQ_MODE_NO_P6Q_A8 => the legacy tile above (64 x 64 kernels only).
// threadgroup(0) = dq_nax_a8_tg_bytes (host: dq_kernels.hpp): 64 x 64 <= 2 KiB, 16 x 64 <= 6 KiB.
// Measured (paired ABBA, tests/test_kernels_dq bench_p6q, fleetq #18906 / #18918 / #18926 / #18931): the TG-memory
// footprint dominates at K = 4096 (both tables, WKG 32 = 12 KiB: 0.72x BF16 at [4096 -> 2048] M = 512; 2 KiB: 1.38x).
// =========================================================================================================
#define DQ_MODE_NO_P6Q_A8 (1u << 11)        // rollback: legacy A8 tile
#define DQ_MODE_P6Q_A8_NO_HOIST (1u << 12)  // benchmark / test only: force the scalar per-element epilogue
#define DQ_MODE_P6Q_A8_RT_KG (1u << 13)     // benchmark / test only: runtime-KG K loop (no compile-time KG = 16 | 32)
#define DQ_MODE_P6Q_A8_SWZ_SHIFT 16u        // benchmark / test only: bits [18:16] = 0 auto | 1 + forced swz_log (0..4)
#define DQ_NAX_A8_WKG 32u                   // scale-table window (groups per preload)

// Hoistable int32 destination layout (64 x 64 / 4 simdgroups, 32 elements per thread): element i covers column
// (i & 8 ? c_hi : c_lo) + (i & 3) (4-aligned) and row rows[((i >> 2) & 1) | (((i >> 4) & 1) << 1)].
template <typename CT>
static inline bool dq_a8_check_hoist(thread const CT& ct, thread uint& c_lo, thread uint& c_hi, thread uint4& rows) {
    if (ct.get_capacity() != 32u) {
        return false;
    }
    c_lo = uint(ct.get_multidimensional_index(uint16_t(0))[0]);
    c_hi = uint(ct.get_multidimensional_index(uint16_t(8))[0]);
    rows = uint4(uint(ct.get_multidimensional_index(uint16_t(0))[1]), uint(ct.get_multidimensional_index(uint16_t(4))[1]),
                 uint(ct.get_multidimensional_index(uint16_t(16))[1]),
                 uint(ct.get_multidimensional_index(uint16_t(20))[1]));
    if ((c_lo & 3u) != 0u || (c_hi & 3u) != 0u) {
        return false;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32u; ++i) {
        const auto c = ct.get_multidimensional_index(i);
        if (!ct.is_valid_element(i) || uint(c[0]) != (((i & 8u) == 0u ? c_lo : c_hi) + (i & 3u)) ||
            uint(c[1]) != rows[((i >> 2) & 1u) | (((i >> 4) & 1u) << 1)]) {
            return false;
        }
    }
    return true;
}

// acc += (s_x[row] * s[col]) * float(part) — hoisted (8 column scales + 4 row scales in registers).
template <typename PT, typename CT>
static inline void dq_a8_epi_hoist(thread const PT& part, thread CT& acc, float4 sw_lo, float4 sw_hi, float4 sx) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32u; ++i) {
        const float sw = ((i & 8u) == 0u) ? sw_lo[i & 3u] : sw_hi[i & 3u];
        const float sxr = sx[((i >> 2) & 1u) | (((i >> 4) & 1u) << 1)];
        acc[i] = fma(sxr * sw, float(part[i]), acc[i]);
    }
}

// P6R: hoistable int32 destination layout of the 16 x 64 tile (4 simdgroups, 8 elements per thread): element i covers
// column cq[(i >> 2) & 1] + (i & 3) (4-aligned) and row rr[(i >> 2) & 1]. Checked at run time (threadgroup-uniform);
// any other layout keeps the scalar per-element epilogue.
template <typename CT>
static inline bool dq_a8_check_hoist16(thread const CT& ct, thread uint2& cq, thread uint2& rr) {
    if (ct.get_capacity() != 8u) {
        return false;
    }
    cq = uint2(uint(ct.get_multidimensional_index(uint16_t(0))[0]), uint(ct.get_multidimensional_index(uint16_t(4))[0]));
    rr = uint2(uint(ct.get_multidimensional_index(uint16_t(0))[1]), uint(ct.get_multidimensional_index(uint16_t(4))[1]));
    if ((cq.x & 3u) != 0u || (cq.y & 3u) != 0u) {
        return false;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 8u; ++i) {
        const auto c = ct.get_multidimensional_index(i);
        if (!ct.is_valid_element(i) || uint(c[0]) != cq[(i >> 2) & 1u] + (i & 3u) || uint(c[1]) != rr[(i >> 2) & 1u]) {
            return false;
        }
    }
    return true;
}

// acc += (s_x[row] * s[col]) * float(part) — 16 x 64 hoisted (8 column scales + 2 row scales in registers). Same fma per
// element as the scalar epilogue => bitwise identical.
template <typename PT, typename CT>
static inline void dq_a8_epi_hoist16(thread const PT& part, thread CT& acc, float4 sw0, float4 sw1, float2 sx) {
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 8u; ++i) {
        const float sw = ((i & 4u) == 0u) ? sw0[i & 3u] : sw1[i & 3u];
        acc[i] = fma(sx[(i >> 2) & 1u] * sw, float(part[i]), acc[i]);
    }
}

// VAR = scale-source bitmask (compile-time per kernel): DQ_A8V_W16 (s table windows of 16 groups instead of
// DQ_NAX_A8_WKG) | DQ_A8V_SXD (s_x read from device per chunk, issued before op.run; no s_x table).
//   64 x 64 kernels: W16 | SXD (<= 2 KiB TG). 16 x 64 kernels: 0 (s + s_x tables, <= 6 KiB).
#define DQ_A8V_W16 1u
#define DQ_A8V_SXD 2u

// KGC = compile-time count of the K groups this threadgroup reduces (0 = runtime). `hoist` is threadgroup-uniform (one
// layout per tile shape). SPLIT (P6R split-K): the threadgroup reduces groups [g_lo, g_lo + kgl) of the full K / G
// (g_lo * G a multiple of 128); !SPLIT => g_lo = 0, the whole K (identical code / arithmetic to the pre-P6R tile).
template <typename TB, uint G, uint BMT, bool FULL, uint KGC, typename ST, uint VAR = 0u, bool SPLIT = false>
static inline void dq_nax_gemm_a8_p6q_tile(device const uchar* w, device const ushort* s, device const char* q,
                                           device const float* s_x, device void* y, device ushort* hc_x,
                                           device const ushort* hc_inj, constant DqNaxParams& p, uint m0, uint n0,
                                           uint tid, threadgroup float* stage, uint g_lo = 0u, uint kgl = 0u) {
    using namespace mpp::tensor_ops;
    constexpr int GK = int(G);
    constexpr int BM = int(BMT);
    constexpr int BN = int(DQ_NAX_BN);
    constexpr uint NT = 128u;  // 4 simdgroups
    // KG = groups reduced here; KGF = the full K / G (scale row stride); gb = first global group.
    const uint KG = KGC != 0u ? KGC : (SPLIT ? kgl : p.K / G);
    const uint KGF = SPLIT ? p.K / G : KG;
    const uint gb = SPLIT ? g_lo : 0u;
    const uint KB = p.K / 128u;
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device char*>(q)), dextents<int, 2>(int(p.K), int(p.M)),
           array<int, 2>{1, int(p.x_stride)});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)),
           dextents<int, 2>(int(p.K), int(p.N)), array<int, 2>{1, int(p.K)});
    constexpr auto desc = matmul2d_descriptor(BM, BN, GK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = dq_nax_slice<GK, BM, FULL>(tA, 0, int(m0));
    auto sB0 = dq_nax_slice<GK, BN, FULL>(tB, 0, int(n0));
    auto part = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }
    uint c_lo = 0u, c_hi = 0u;
    uint4 rows = uint4(0u);
    constexpr bool SXD = (VAR & DQ_A8V_SXD) != 0u;
    // P6R: the 16 x 64 tile (s_x table, !SXD) hoists too (dq_a8_check_hoist16); 64 x 64 as P6Q.
    constexpr bool H16 = BMT == 16u && !SXD;
    uint2 cq = uint2(0u), rr = uint2(0u);
    bool hoist = false;
    if ((p.mode & DQ_MODE_P6Q_A8_NO_HOIST) == 0u) {
        if constexpr (H16) {
            hoist = dq_a8_check_hoist16(part, cq, rr);
        } else {
            hoist = dq_a8_check_hoist(part, c_lo, c_hi, rows);
        }
    }
    constexpr uint WKG = (VAR & DQ_A8V_W16) != 0u ? 16u : DQ_NAX_A8_WKG;
    // threadgroup(0): s table [min(KG, WKG)][64] raw 16-bit, then (!SXD) the s_x table [blocks per window][BMT] FP32.
    threadgroup ST* tsw = reinterpret_cast<threadgroup ST*>(stage);
    threadgroup float* tsx = stage + (min(KG, WKG) * DQ_NAX_BN * 2u) / 4u;
    const uint mrem = p.M - m0;
    const bool4 rv = bool4(FULL || rows.x < mrem, FULL || rows.y < mrem, FULL || rows.z < mrem, FULL || rows.w < mrem);
    device const float* sxr = s_x + ulong(m0) * ulong(KB);
    for (uint g0 = 0u; g0 < KG; g0 += WKG) {
        const uint wkg = min(WKG, KG - g0);
        const uint kb0 = ((gb + g0) * G) / 128u;
        const uint wkb = (wkg * G + 127u) / 128u;
        if (g0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Row-coalesced: adjacent threads read adjacent groups / blocks of one row.
        for (uint i = tid; i < wkg * DQ_NAX_BN; i += NT) {
            const uint c = i / wkg;
            const uint kg = i - c * wkg;
            const uint n = n0 + c;
            tsw[kg * DQ_NAX_BN + c] =
                dq_nax_scale_raw<ST>((FULL || n < p.N) ? s[ulong(n) * ulong(KGF) + gb + g0 + kg] : ushort(0));
        }
        if constexpr (!SXD) {
            for (uint i = tid; i < wkb * BMT; i += NT) {
                const uint r = i / wkb;
                const uint kb = i - r * wkb;
                const uint m = m0 + r;
                tsx[kb * BMT + r] = (FULL || m < p.M) ? s_x[ulong(m) * ulong(KB) + kb0 + kb] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint gl = 0u; gl < wkg; ++gl) {
            const uint g = gb + g0 + gl;
            const uint xb = (g * G) / 128u;
            auto tA0 = dq_nax_slice<GK, BM, FULL>(tA, int(g * G), int(m0));
            auto tB0 = dq_nax_slice<GK, BN, FULL>(tB, int(g * G), int(n0));
            if (H16 && hoist) {
                op.run(tA0, tB0, part);
                using ST4 = vec<ST, 4>;
                threadgroup const ST* gp = tsw + gl * DQ_NAX_BN;
                const float4 s0 = float4(*reinterpret_cast<threadgroup const ST4*>(gp + cq.x));
                const float4 s1 = float4(*reinterpret_cast<threadgroup const ST4*>(gp + cq.y));
                threadgroup const float* xp = tsx + ((gl * G) / 128u) * BMT;
                dq_a8_epi_hoist16(part, acc, s0, s1, float2(xp[rr.x], xp[rr.y]));
            } else if (!H16 && hoist) {
                float4 sxv = float4(0.0f);
                if constexpr (SXD) {  // issued before the NAX product (latency overlap)
                    sxv = float4(rv.x ? sxr[ulong(rows.x) * KB + xb] : 0.0f, rv.y ? sxr[ulong(rows.y) * KB + xb] : 0.0f,
                                 rv.z ? sxr[ulong(rows.z) * KB + xb] : 0.0f, rv.w ? sxr[ulong(rows.w) * KB + xb] : 0.0f);
                }
                op.run(tA0, tB0, part);
                using ST4 = vec<ST, 4>;
                threadgroup const ST* gp = tsw + gl * DQ_NAX_BN;
                const float4 slo = float4(*reinterpret_cast<threadgroup const ST4*>(gp + c_lo));
                const float4 shi = float4(*reinterpret_cast<threadgroup const ST4*>(gp + c_hi));
                if constexpr (!SXD) {
                    threadgroup const float* xp = tsx + ((gl * G) / 128u) * BMT;
                    sxv = float4(xp[rows.x], xp[rows.y], xp[rows.z], xp[rows.w]);
                }
                dq_a8_epi_hoist(part, acc, slo, shi, sxv);
            } else {
                op.run(tA0, tB0, part);
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < part.get_capacity(); ++i) {
                    if (part.is_valid_element(i)) {
                        const auto c = part.get_multidimensional_index(i);
                        const uint cm = uint(c[1]);
                        const float sw = float(tsw[gl * DQ_NAX_BN + uint(c[0])]);
                        float sx;
                        if constexpr (SXD) {
                            sx = (FULL || cm < mrem) ? sxr[ulong(cm) * KB + xb] : 0.0f;
                        } else {
                            sx = tsx[((gl * G) / 128u) * BMT + cm];
                        }
                        acc[i] = fma(sx * sw, float(part[i]), acc[i]);
                    }
                }
            }
        }
    }
    dq_nax_store_bf_or_tile<BN, BM, FULL>(acc, op, sA0, sB0, y, hc_x, hc_inj, p, m0, n0);
}

template <typename TB, uint G, uint BMT, bool FULL, typename ST, uint VAR, bool SPLIT = false>
static inline void dq_nax_gemm_a8_p6q_kg(device const uchar* w, device const ushort* s, device const char* q,
                                         device const float* s_x, device void* y, device ushort* hc_x,
                                         device const ushort* hc_inj, constant DqNaxParams& p, uint m0, uint n0,
                                         uint tid, threadgroup float* stage, uint ks = 0u) {
    // KG = groups reduced by this threadgroup (the whole K / G unless SPLIT).
    const uint KG = SPLIT ? (p.K / G) / dq_nax_split_count(p) : p.K / G;
    const uint g_lo = SPLIT ? ks * KG : 0u;
    if (G == 128u && (p.mode & DQ_MODE_P6Q_A8_RT_KG) == 0u) {  // compile-time KG for the Qwen4 K = 2048 | 4096
        if (KG == 16u) {
            dq_nax_gemm_a8_p6q_tile<TB, G, BMT, FULL, 16u, ST, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0,
                                                                           tid, stage, g_lo, KG);
            return;
        }
        if (KG == 32u) {
            dq_nax_gemm_a8_p6q_tile<TB, G, BMT, FULL, 32u, ST, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0,
                                                                           tid, stage, g_lo, KG);
            return;
        }
        if constexpr (SPLIT) {  // K = 2048 / S = 2 | K = 4096 / S = 4
            if (KG == 8u) {
                dq_nax_gemm_a8_p6q_tile<TB, G, BMT, FULL, 8u, ST, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0,
                                                                              n0, tid, stage, g_lo, KG);
                return;
            }
        }
    }
    dq_nax_gemm_a8_p6q_tile<TB, G, BMT, FULL, 0u, ST, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0, tid, stage,
                                                                  g_lo, KG);
}

// A8 L2 M-tile swizzle (log2 of the M-tiles per weight-strip group). Auto = the P6H dense-NAX policy.
static inline uint dq_nax_a8_swz(constant DqNaxParams& p, uint tiles_m, uint tiles_n) {
    const uint forced = (p.mode >> DQ_MODE_P6Q_A8_SWZ_SHIFT) & 7u;
    if (forced != 0u) {
        return min(forced - 1u, 4u);
    }
    if (tiles_m >= 32u && tiles_n >= 8u && p.K > 2048u) {
        return 4u;
    }
    if (tiles_m >= 17u && tiles_n >= 4u) {
        return 3u;
    }
    return (tiles_m >= 4u && tiles_n >= 4u) ? 2u : 0u;
}

// SPLIT: grid.y = tiles_m * S; split ks = tg.y / tiles_m is decoded BEFORE the swizzle / bounds check, and its FP32
// partial tile goes to y + ks * M * y_stride (the host binds y = part [S, M, N], y_stride = N, DQ_MODE_OUT_F32 and runs
// dyn_dq_gemv_reduce afterwards).
template <typename TB, uint G, uint BMT, uint VAR, bool SPLIT = false>
static inline void dq_nax_gemm_a8_p6q(device const uchar* w, device const ushort* s, device const char* q,
                                      device const float* s_x, device void* y, device ushort* hc_x,
                                      device const ushort* hc_inj, constant DqNaxParams& p, uint2 tg, uint tid,
                                      threadgroup float* stage) {
    const uint tiles_m = (p.M + BMT - 1u) / BMT;
    const uint tiles_n = (p.N + DQ_NAX_BN - 1u) / DQ_NAX_BN;
    uint ks = 0u;
    if constexpr (SPLIT) {
        ks = tg.y / tiles_m;
        tg.y -= ks * tiles_m;
        if (ks >= dq_nax_split_count(p)) {
            return;  // threadgroup-uniform
        }
        y = reinterpret_cast<device float*>(y) + ulong(ks) * ulong(p.M) * ulong(p.y_stride);
    }
    const uint2 t = dq_nax_swizzle(tg, tiles_m, tiles_n, dq_nax_a8_swz(p, tiles_m, tiles_n));
    if (t.x >= tiles_n || t.y >= tiles_m) {
        return;  // threadgroup-uniform
    }
    const uint m0 = t.y * BMT;
    const uint n0 = t.x * DQ_NAX_BN;
    const bool full = m0 + BMT <= p.M && n0 + DQ_NAX_BN <= p.N;  // threadgroup-uniform
    if (dq_scale_is_bf16(p.mode)) {
        if (full) {
            dq_nax_gemm_a8_p6q_kg<TB, G, BMT, true, bfloat, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                        stage, ks);
        } else {
            dq_nax_gemm_a8_p6q_kg<TB, G, BMT, false, bfloat, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                         stage, ks);
        }
    } else {
        if (full) {
            dq_nax_gemm_a8_p6q_kg<TB, G, BMT, true, half, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                      stage, ks);
        } else {
            dq_nax_gemm_a8_p6q_kg<TB, G, BMT, false, half, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, m0, n0, tid,
                                                                       stage, ks);
        }
    }
}

// Kernel entry for dyn_dq_gemm_nax_a8{,_bm16}{,_sk}_{i8,i4,i2}. Grid (ceil(N / 64), ceil(M / BMT) * S) x 128 threads
// (S = 1 unless SPLIT).
template <typename TB, uint BMT, uint VAR = 0u, bool SPLIT = false>
static inline void dq_nax_gemm_a8_p6q_dispatch(device const uchar* w, device const ushort* s, device const char* q,
                                               device const float* s_x, device void* y, device ushort* hc_x,
                                               device const ushort* hc_inj, constant DqNaxParams& p, uint2 tg,
                                               uint tid, threadgroup float* stage) {
    if (BMT == DQ_NAX_BM && !SPLIT && (p.mode & DQ_MODE_NO_P6Q_A8) != 0u) {
        dq_nax_gemm_a8_dispatch<TB>(w, s, q, s_x, y, hc_x, hc_inj, p, tg);
        return;
    }
    if (p.G == 128u) {
        dq_nax_gemm_a8_p6q<TB, 128u, BMT, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, tg, tid, stage);
    } else {
        dq_nax_gemm_a8_p6q<TB, 64u, BMT, VAR, SPLIT>(w, s, q, s_x, y, hc_x, hc_inj, p, tg, tid, stage);
    }
}

// P6R test probe body: the hoist decision of the P6Q A8 epilogues for int8 x TB, 128 threads, one threadgroup.
// out[2 * tid + {0, 1}] = {dq_a8_check_hoist on the 64 x 64 int32 destination, dq_a8_check_hoist16 on the 16 x 64} (0 | 1).
template <typename TB>
static inline void dq_a8_hoist_probe(device const char* q, device const uchar* w, device uint* out, uint tid) {
    using namespace mpp::tensor_ops;
    using TAT = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    using TBT = tensor<device TB, dextents<int, 2>, tensor_inline>;
    TAT tA(reinterpret_cast<device int8_t*>(const_cast<device char*>(q)), dextents<int, 2>(128, 64),
           array<int, 2>{1, 128});
    TBT tB(reinterpret_cast<typename TBT::data_handle_type>(const_cast<device uchar*>(w)), dextents<int, 2>(128, 64),
           array<int, 2>{1, 128});
    {
        constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.template slice<128, 64>(0, 0);
        auto sB = tB.template slice<128, 64>(0, 0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
        uint c_lo = 0u, c_hi = 0u;
        uint4 rows = uint4(0u);
        out[2u * tid] = dq_a8_check_hoist(ct, c_lo, c_hi, rows) ? 1u : 0u;
    }
    {
        constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto sA = tA.template slice<128, 16>(0, 0);
        auto sB = tB.template slice<128, 64>(0, 0);
        auto ct = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
        uint2 cq = uint2(0u), rr = uint2(0u);
        out[2u * tid + 1u] = dq_a8_check_hoist16(ct, cq, rr) ? 1u : 0u;
    }
}

// dyn_dq_nax_a8_hoist_probe_<SUF>: buffers 0 q (int8 [64, 128]) | 1 w (TB [64, 128]) | 2 out (u32 [256]).
#define DQ_A8_HOIST_PROBE(SUF, TB)                                                                                  \
    [[max_total_threads_per_threadgroup(128)]]                                                                      \
    kernel void dyn_dq_nax_a8_hoist_probe_##SUF(device const char* q [[buffer(0)]],                                \
                                                device const uchar* w [[buffer(1)]], device uint* out [[buffer(2)]], \
                                                uint tid [[thread_index_in_threadgroup]]) {                          \
        dq_a8_hoist_probe<TB>(q, w, out, tid);                                                                      \
    }
#endif  // DYN_DQ_NAX_CORE

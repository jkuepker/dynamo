#pragma once

// shaders/common/dyn_wht.h — Sylvester Walsh-Hadamard transforms in registers + simd_shuffle_xor (spec §1.3, C3).
//
// NO threadgroup memory and NO barriers in any butterfly (threadgroup-memory WHT is a measured 4–6x loser).
// One simdgroup owns one B-block; lane l holds E = B/32 values. Butterfly order is the CPU reference order
// (spec §1.3.2, `fitq_hadamard_f32`): stages with stride 1, 2, 4, ... ascending; each butterfly writes
// (lo + hi, lo - hi). Register stages handle strides < E, `simd_shuffle_xor(·, 1..16)` strides E..16E, computing
// `hi ? (partner - self) : (self + partner)` — the same FP32 sum tree, so in a STRICT TU the result is
// bit-identical (0 ULP) to the CPU loop. Normalization is ONE final multiply by the FP32 constant
// RN(1/sqrtf(B)) (asserted against the host's `1.0f / std::sqrt((float)B)` in tests/test_kernels_fitq.mm).
//
//   B = 32..256 : lane l holds x[E*l + i], i = 0..E-1 (contiguous).
//   B = 2048    : H_2048 = H_16 ⊗ H_128 (Kronecker): lane l holds x[128*ih + 4*l + j], ih = 0..15, j = 0..3
//                 (v[4*ih + j], 64 FP32 registers). Stage A = H_128 per 128-block (strides 1, 2 in registers,
//                 4..64 by simd_shuffle_xor 1..16), stage B = strides 128..1024 across ih in registers.
//                 Ascending stride order => identical sum tree => STRICT 0-ULP.
// The same code compiles in FAST TUs (tolerance-checked only).
// Unnormalized variants (NORM = false) serve DynamoQ (1/b folded into weights).

#include <metal_stdlib>

using namespace metal;

// RN(1/sqrtf(B)) bit patterns: 1/sqrt(2) rounds to 0x3F3504F3 and power-of-two scaling is exact.
template <uint B> static inline float dyn_wht_inv() {
    return B == 2u      ? as_type<float>(0x3F3504F3u)
         : B == 4u      ? 0.5f
         : B == 8u      ? as_type<float>(0x3EB504F3u)
         : B == 16u     ? 0.25f
         : B == 32u     ? as_type<float>(0x3E3504F3u)
         : B == 64u     ? 0.125f
         : B == 128u    ? as_type<float>(0x3DB504F3u)
         : B == 256u    ? 0.0625f
         : B == 512u    ? as_type<float>(0x3D3504F3u)
         : B == 1024u   ? 0.03125f
         : B == 2048u   ? as_type<float>(0x3CB504F3u)
                        : 1.0f;
}

// Register stages (strides 1 .. E/2) on E contiguous per-lane values.
template <uint E> static inline void dyn_wht_reg_stages(thread float* v) {
    _Pragma("clang loop unroll(full)")
    for (uint h = 1u; h < E; h <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            if ((i & h) == 0u) {
                const float a = v[i];
                const float b = v[i | h];
                v[i] = a + b;
                v[i | h] = a - b;
            }
        }
    }
}

// Shuffle stages (lane strides 1..16) on N per-lane values.
template <uint N> static inline void dyn_wht_shuffle_stages(thread float* v, uint lane) {
    _Pragma("clang loop unroll(full)")
    for (uint s = 1u; s < 32u; s <<= 1) {
        const bool hi = (lane & s) != 0u;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < N; ++i) {
            const float o = simd_shuffle_xor(v[i], ushort(s));
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
}

// H_B on one B-block held by one simdgroup (B in {32, 64, 128, 256}); every lane must call it.
template <uint B, bool NORM> static inline void dyn_wht_sg(thread float* v, uint lane) {
    constexpr uint E = B / 32u;
    dyn_wht_reg_stages<E>(v);
    dyn_wht_shuffle_stages<E>(v, lane);
    if (NORM) {
        const float inv = dyn_wht_inv<B>();
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < E; ++i) {
            v[i] = v[i] * inv;
        }
    }
}

template <bool NORM> static inline void dyn_wht128_sg(thread float* v, uint lane) { dyn_wht_sg<128u, NORM>(v, lane); }
template <bool NORM> static inline void dyn_wht256_sg(thread float* v, uint lane) { dyn_wht_sg<256u, NORM>(v, lane); }

// H_2048 = H_16 ⊗ H_128 on v[64] (layout above); every lane must call it.
template <bool NORM> static inline void dyn_wht2048_kron(thread float* v, uint lane) {
    // Stage A: strides 1, 2 (registers) per 128-block.
    _Pragma("clang loop unroll(full)")
    for (uint ih = 0u; ih < 16u; ++ih) {
        dyn_wht_reg_stages<4u>(v + 4u * ih);
    }
    // Stage A: strides 4..64 (simd_shuffle_xor 1..16) on all 64 registers.
    dyn_wht_shuffle_stages<64u>(v, lane);
    // Stage B: strides 128..1024 across the 16 per-lane blocks (registers only).
    _Pragma("clang loop unroll(full)")
    for (uint h = 1u; h < 16u; h <<= 1) {
        _Pragma("clang loop unroll(full)")
        for (uint ih = 0u; ih < 16u; ++ih) {
            if ((ih & h) == 0u) {
                _Pragma("clang loop unroll(full)")
                for (uint j = 0u; j < 4u; ++j) {
                    const float a = v[4u * ih + j];
                    const float b = v[4u * (ih | h) + j];
                    v[4u * ih + j] = a + b;
                    v[4u * (ih | h) + j] = a - b;
                }
            }
        }
    }
    if (NORM) {
        const float inv = dyn_wht_inv<2048u>();
        _Pragma("clang loop unroll(full)")
        for (uint i = 0u; i < 64u; ++i) {
            v[i] = v[i] * inv;
        }
    }
}

// Global element index of register i for lane `lane` of a B-block starting at `base`.
template <uint B> static inline uint dyn_wht_index(uint base, uint lane, uint i) {
    return B == 2048u ? base + 128u * (i >> 2) + 4u * lane + (i & 3u) : base + (B / 32u) * lane + i;
}

// Sign bits (set <=> -1) of the lane's E contiguous elements [base + E*lane, +E) for B <= 256 (never straddle a
// 32-bit word: E | 32 and base % 32 == 0).
template <uint B> static inline uint dyn_wht_lane_sign_bits(device const uint* bits, uint base, uint lane) {
    constexpr uint E = B / 32u;
    const uint idx = base + E * lane;
    return (bits[idx >> 5] >> (idx & 31u)) & ((E == 32u) ? 0xFFFFFFFFu : ((1u << E) - 1u));
}

// Sign bits of the 4 elements [base + 128*ih + 4*lane, +4) for the B = 2048 Kronecker layout.
static inline uint dyn_wht2048_sign_nib(device const uint* bits, uint base, uint ih, uint lane) {
    const uint idx = base + 128u * ih + 4u * lane;
    return (bits[idx >> 5] >> (idx & 31u)) & 0xFu;
}

// ---------------------------------------------------------------------------------------------------------
// A8 int8 + scale epilogue (spec §1.6): per activation block of 256 values
//   s = amax / 127 (FP32; s = 0 => q = 0),  q = clamp(rne(v / s), -127, 127)  (-128 never produced)
// `qsum` = exact int32 Σ q over the block (for the Δc correction of packed codes).
// ---------------------------------------------------------------------------------------------------------
static inline char dyn_quant_i8(float v, float s) {
    return s > 0.0f ? char(clamp(rint(v / s), -127.0f, 127.0f)) : char(0);
}

// B = 256 block (E = 8 per lane): returns the block scale; q[8] per lane; qsum (simdgroup total).
static inline float dyn_wht256_quant_i8(thread const float* v, thread char* q, thread int& qsum) {
    float a = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 8u; ++i) {
        a = max(a, fabs(v[i]));
    }
    const float amax = simd_max(a);
    const float s = amax / 127.0f;
    int ls = 0;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0u; i < 8u; ++i) {
        q[i] = dyn_quant_i8(v[i], s);
        ls += int(q[i]);
    }
    qsum = simd_sum(ls);
    return s;
}

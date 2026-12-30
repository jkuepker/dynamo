#pragma once

// src/models/nemochonk/nc_fp8.hpp — Pure C++20 OCP FP8 E4M3FN per-row quantization & dequantization
// helpers for NemoChonk Wave 8 (`DYNAMO_NC_W8_TRUNK_FP8=1`).
//
// Contract:
//   * OCP FP8 E4M3FN (bias 7, max finite 448.0, no infinity; 0x7F / 0xFF are NaN and NEVER emitted).
//   * Per-row symmetric quantization: `scale = amax / 448.0`, exact `0.0f` when `amax == 0` (or non-finite).
//   * Exact bit-level IEEE round-to-nearest-even (RNE) independent of host FPU rounding mode.
//   * Safe across `amax` in `[1e-30, 1e30]` via FP64 inverse-scale arithmetic.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace dynamo::nemochonk {

inline constexpr float kNcFp8E4m3Max = 448.0f;

inline float nc_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float nc_e4m3_to_f32(uint8_t code) noexcept {
    const uint32_t sign = (uint32_t(code) & 0x80u) << 24;
    const uint32_t e    = (uint32_t(code) >> 3) & 0xFu;
    const uint32_t m    = uint32_t(code) & 0x7u;
    if (e == 15u && m == 7u) {
        return 0.0f;  // NaN codes are never emitted; match kNcE4m3Lut safety
    }
    float mag = 0.0f;
    if (e == 0u) {
        mag = static_cast<float>(m) * 0x1p-9f;
    } else {
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        std::memcpy(&mag, &bits, sizeof(mag));
    }
    uint32_t out_bits = 0u;
    std::memcpy(&out_bits, &mag, sizeof(out_bits));
    out_bits |= sign;
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

// Exact IEEE round-to-nearest-even FP32 -> OCP FP8 E4M3FN, saturating finite values to [-448, 448].
// Never emits 0x7F or 0xFF (NaN).
inline uint8_t nc_f32_to_e4m3_rne(float x) noexcept {
    if (!std::isfinite(x)) {
        if (std::isnan(x)) return 0x00u;
        return std::signbit(x) ? 0xFEu : 0x7Eu;
    }
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t  sign  = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;

    // Canonical zero (+0.0) for exact 0 or values <= half the smallest subnormal (2^-10 = 0x3A800000;
    // at exact 2^-10 tie-to-even rounds to 0 since 0 is even).
    if (abs_u <= 0x3A800000u) {
        return 0x00u;
    }
    // Saturate magnitudes >= 448.0f (0x43E00000) to 0x7E (448.0).
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Subnormal range: (2^-10, 2^-6 = 0x3C800000)
    if (abs_u < 0x3C800000u) {
        const int      exp   = static_cast<int>(abs_u >> 23) - 127;  // -10 .. -7
        const uint32_t sig   = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);      // 21 .. 24
        uint32_t       q     = sig >> shift;
        const uint32_t rem   = sig & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint8_t>(sign | q);  // q in 1..8 (q == 8 -> 0x08 = 2^-6 normal)
    }
    // Normal range: [2^-6, 448.0)
    const uint32_t e4     = static_cast<uint32_t>((static_cast<int>(abs_u >> 23) - 127) + 7);  // 1 .. 15
    const uint32_t mant23 = abs_u & 0x007FFFFFu;
    uint32_t       code   = (e4 << 3) | (mant23 >> 20);
    const uint32_t rem    = mant23 & 0x000FFFFFu;
    constexpr uint32_t kHalf = 0x00080000u;
    if (rem > kHalf || (rem == kHalf && (code & 1u) != 0u)) {
        ++code;
    }
    if (code > 0x7Eu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | code);
}

// Quantize rows [row0, row1) of a row-major BF16 matrix `[N, K]` into per-row OCP FP8 E4M3FN.
inline void nc_quantize_bf16_rows_range(const uint16_t* src_bf16,
                                        uint32_t row0,
                                        uint32_t row1,
                                        uint32_t k,
                                        uint8_t* dst_fp8,
                                        float* dst_scales) noexcept {
    for (uint32_t r = row0; r < row1; ++r) {
        const uint16_t* srow = src_bf16 + static_cast<size_t>(r) * k;
        uint8_t*        drow = dst_fp8 + static_cast<size_t>(r) * k;

        float amax = 0.0f;
        for (uint32_t c = 0u; c < k; ++c) {
            const float v = nc_bf16_to_f32(srow[c]);
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }

        if (!(amax > 0.0f)) {
            dst_scales[r] = 0.0f;
            if (k > 0u) std::memset(drow, 0, k);
            continue;
        }

        const float scale = static_cast<float>(static_cast<double>(amax) / 448.0);
        if (!(scale > 0.0f) || !std::isfinite(scale)) {
            dst_scales[r] = 0.0f;
            if (k > 0u) std::memset(drow, 0, k);
            continue;
        }
        dst_scales[r] = scale;
        const double inv_scale = 1.0 / static_cast<double>(scale);
        for (uint32_t c = 0u; c < k; ++c) {
            const float v = nc_bf16_to_f32(srow[c]);
            if (!std::isfinite(v)) {
                drow[c] = 0x00u;
                continue;
            }
            const double scaled = static_cast<double>(v) * inv_scale;
            const double clamped = std::clamp(scaled, -448.0, 448.0);
            drow[c] = nc_f32_to_e4m3_rne(static_cast<float>(clamped));
        }
    }
}

// Parallel per-row BF16 -> OCP FP8 E4M3FN quantization across CPU cores.
inline void nc_quantize_bf16_rows_to_fp8(const uint16_t* src_bf16,
                                         uint32_t n,
                                         uint32_t k,
                                         uint8_t* dst_fp8,
                                         float* dst_scales,
                                         uint32_t max_threads = 0u) {
    if (n == 0u || k == 0u) {
        for (uint32_t r = 0u; r < n; ++r) dst_scales[r] = 0.0f;
        return;
    }
    const uint64_t numel = uint64_t(n) * k;
    uint32_t nthreads = (max_threads > 0u) ? max_threads : std::thread::hardware_concurrency();
    if (nthreads == 0u) nthreads = 1u;
    nthreads = std::min<uint32_t>(nthreads, 16u);
    if (numel < (1ull << 18) || n < nthreads * 2u) {
        nc_quantize_bf16_rows_range(src_bf16, 0u, n, k, dst_fp8, dst_scales);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(nthreads - 1u);
    const uint32_t chunk = (n + nthreads - 1u) / nthreads;
    for (uint32_t t = 1u; t < nthreads; ++t) {
        const uint32_t r0 = t * chunk;
        if (r0 >= n) break;
        const uint32_t r1 = std::min(n, r0 + chunk);
        pool.emplace_back([=]() {
            nc_quantize_bf16_rows_range(src_bf16, r0, r1, k, dst_fp8, dst_scales);
        });
    }
    nc_quantize_bf16_rows_range(src_bf16, 0u, std::min(n, chunk), k, dst_fp8, dst_scales);
    for (auto& th : pool) th.join();
}

} // namespace dynamo::nemochonk

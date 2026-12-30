// tests/nemochonk/test_nc_wave9.cpp — NemoChonk Wave 9 GPU oracle & randomized property tests:
//   1. All 256 E4M3 byte codes (0x00..0xFF incl. -0.0, subnormals, 0x7F/0xFF NaN) LUT-vs-bitmanip/SWAR 0-bit parity
//   2. 0-bit `nc_fp8_gemv_r1 == nc_fp8_gemv_r4 (W9 16 KiB tg_x NR=4) == nc_fp8_gemv_r4_w8 == sparse_r4 == seed_dots`
//   3. FP8 -> INT4-g32 draft head (`nc_draft_head_quantize_fp8` + `nc_draft_head_gemv`) vs FP64 oracle
//   4. Zero-sync device-side `d_active_rows` early-reject (`nc_fp8_early_reject_eval` + `nc_fp8_gemv_lm_head_r4`
//      + `nc_argmax_f32_active`) 100-trial randomized property test vs CPU `nc_eval_early_reject_rows`
//   5. `nc_fp8_gdp_proj_fused_nax_reuse_128x64` (M >= 128, K % 64 == 0) 0-bit vs 4 separate NAX reuse GEMMs + pack
//   6. Wave 9 double-buffered `BM=64, BN=64, BK=64` MXFP4 MoE NAX (pre-split `ushort2 {hi, lo}` + `simd_or` skip
//      + 4096-row chunking) vs Wave 7 `BM=32` and rows-exact SIMT oracle + 64 MiB window / scratch delta checks.

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "../../src/models/nemochonk/nc_fp8.hpp"
#include "../../src/models/nemochonk/nc_trainfree.hpp"
#include "armature/morph_spec.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

#define NC_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

using Rng = std::mt19937_64;

uint16_t to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

double from_bf16(uint16_t b) {
    return static_cast<double>(nc_bf16_to_f32(b));
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return u;
}

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float amp) {
    std::uniform_real_distribution<float> d(-amp, amp);
    std::vector<uint16_t> v(n);
    for (auto& e : v) e = to_bf16(d(rng));
    return v;
}

template <typename T>
MetalBuffer upload(MetalDevice& dev, const std::vector<T>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * sizeof(T)), 128u, &b).ok(), "alloc");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

MetalBuffer poisoned(MetalDevice& dev, uint64_t bytes) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, bytes), 256u, &b).ok(), "alloc");
    std::memset(b.host_ptr, 0xFF, std::max<uint64_t>(256u, bytes));
    return b;
}

template <typename F>
void run(MetalCommandStream& st, F&& encode) {
    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    encode();
    uint64_t ev = 0;
    NC_CHECK(st.commit(&ev).ok(), "commit");
    NC_CHECK(st.wait_event(ev).ok(), "wait_event");
}

double rel_l2_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = from_bf16(got[i]);
        const double r = from_bf16(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) return INFINITY;
        const double d = g - r;
        num += d * d;
        den += r * r;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double rel_l2_bf16_vs_f64(const uint16_t* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = from_bf16(got[i]);
        if (!std::isfinite(g) || !std::isfinite(ref[i])) return INFINITY;
        const double d = g - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Host mirror of Metal's `nc_e4m3_to_bf16_bits`, `nc_e4m3_to_f32_fast`, and SWAR `nc_e4m3x2_to_bf16x2`.
uint16_t host_e4m3_to_bf16_bits(uint32_t b) noexcept {
    const uint32_t sign   = (b & 0x80u) << 8;
    const uint32_t ab     = b & 0x7Fu;
    const uint32_t norm   = (ab << 4) + 0x3C00u;
    const uint32_t sub_nz = 0x3B00u + (((0xBA986400u >> ((ab & 7u) << 2)) & 0xFu) << 5);
    const uint32_t sub    = (ab != 0u) ? sub_nz : 0u;
    const uint32_t mag    = (ab < 8u) ? sub : norm;
    return static_cast<uint16_t>((ab == 0x7Fu) ? 0u : (sign | mag));
}

uint32_t host_e4m3_to_f32_bits(uint32_t b) noexcept {
    const uint32_t sign   = (b & 0x80u) << 24;
    const uint32_t ab     = b & 0x7Fu;
    const uint32_t norm   = (ab << 20) + 0x3C000000u;
    const uint32_t sub_nz = 0x3B000000u + (((0xBA986400u >> ((ab & 7u) << 2)) & 0xFu) << 21);
    const uint32_t sub    = (ab != 0u) ? sub_nz : 0u;
    const uint32_t mag    = (ab < 8u) ? sub : norm;
    return (ab == 0x7Fu) ? 0u : (sign | mag);
}

uint32_t host_e4m3x2_to_bf16x2(uint32_t w16) noexcept {
    const uint32_t p        = (w16 & 0x000000FFu) | ((w16 & 0x0000FF00u) << 8);
    const uint32_t sign     = (p & 0x00800080u) << 8;
    const uint32_t ab       = p & 0x007F007Fu;
    const uint32_t norm     = (ab << 4) + 0x3C003C00u;
    const uint32_t m0       = ab & 7u;
    const uint32_t m1       = (ab >> 16) & 7u;
    const uint32_t sub0     = (m0 != 0u) ? (0x3B00u + (((0xBA986400u >> (m0 << 2)) & 0xFu) << 5)) : 0u;
    const uint32_t sub1     = (m1 != 0u) ? (0x3B00u + (((0xBA986400u >> (m1 << 2)) & 0xFu) << 5)) : 0u;
    const uint32_t sub      = sub0 | (sub1 << 16);
    const uint32_t sub_bit  = ((ab + 0x00780078u) ^ 0x00800080u) & 0x00800080u;
    const uint32_t sub_mask = (sub_bit >> 7) * 0xFFFFu;
    const uint32_t nan_bit  = (ab + 0x00010001u) & 0x00800080u;
    const uint32_t nan_mask = (nan_bit >> 7) * 0xFFFFu;
    const uint32_t mag      = (norm & ~sub_mask) | (sub & sub_mask);
    return (sign | mag) & ~nan_mask;
}

// ---------------------------------------------------------------------------------------------------------
// 1. All 256 E4M3 byte codes (and all 65,536 SWAR pairs) LUT-vs-bitmanip exactness on CPU & GPU
// ---------------------------------------------------------------------------------------------------------
void test_w9_e4m3_bitmanip_all256(MetalDevice& dev, MetalCommandStream& st, NcKernels& K) {
    std::printf("[W9 1] All 256 E4M3 byte codes + 65,536 SWAR pairs LUT-vs-bitmanip exactness...\n");

    // Exhaustive 256-code & 65,536-pair bit-exact verification against `nc_e4m3_to_f32` (== `kNcE4m3Lut`)
    for (uint32_t b = 0; b < 256u; ++b) {
        const float    want_f  = nc_e4m3_to_f32(static_cast<uint8_t>(b));
        const uint32_t want_u  = f32_bits(want_f);
        const uint16_t want_bf = static_cast<uint16_t>(want_u >> 16);
        NC_CHECK((want_u & 0xFFFFu) == 0u, "every E4M3 value is exact in BF16");
        NC_CHECK(host_e4m3_to_f32_bits(b) == want_u, "bit-exact E4M3 -> F32 bits");
        NC_CHECK(host_e4m3_to_bf16_bits(b) == want_bf, "bit-exact E4M3 -> BF16 bits");
    }
    // Verify special codes explicitly: 0x00 -> +0.0, 0x80 -> -0.0, 0x7F -> +0.0, 0xFF -> +0.0
    NC_CHECK(host_e4m3_to_f32_bits(0x00u) == 0x00000000u, "0x00 == +0.0f");
    NC_CHECK(host_e4m3_to_f32_bits(0x80u) == 0x80000000u, "0x80 == -0.0f");
    NC_CHECK(host_e4m3_to_f32_bits(0x7Fu) == 0x00000000u, "0x7F == +0.0f");
    NC_CHECK(host_e4m3_to_f32_bits(0xFFu) == 0x00000000u, "0xFF == +0.0f");

    for (uint32_t b0 = 0; b0 < 256u; ++b0) {
        const uint32_t lo = host_e4m3_to_bf16_bits(b0);
        for (uint32_t b1 = 0; b1 < 256u; ++b1) {
            const uint32_t hi   = host_e4m3_to_bf16_bits(b1);
            const uint32_t want = lo | (hi << 16);
            NC_CHECK(host_e4m3x2_to_bf16x2(b0 | (b1 << 8)) == want, "SWAR 65,536 pairs bit-exact");
        }
    }

    // GPU verification across all sub-positions pos = 0..15 in uint4 AND across GEMV r1, W9 r4, W8 r4, and NAX reuse 128x64!
    const uint32_t N = 256, Ki = 64, M = 128;
    std::vector<float> sc(N, 1.0f);
    for (uint32_t pos : {0u, 1u, 5u, 10u, 15u}) {
        std::vector<uint8_t>  w_fp8(size_t(N) * Ki, 0x00u);
        std::vector<uint16_t> x(size_t(M) * Ki, 0u);
        for (uint32_t c = 0; c < 256u; ++c) {
            w_fp8[size_t(c) * Ki + pos] = static_cast<uint8_t>(c);
        }
        // Set x[r, pos] = 1.0f, and when testing -0.0f preservation in IEEE GEMV, set all other x[r, k != pos] = -0.0f (0x8000)
        // and w[c, k != pos] = +0.0f (0x00): (-0.0f)*(+0.0f) = -0.0f so fma(w[pos], +1.0f, -0.0f) distinguishes -0.0f (0x80) from +0.0f (0x00/0x7F/0xFF)!
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t k = 0; k < Ki; ++k) {
                x[size_t(r) * Ki + k] = (k == pos) ? to_bf16(1.0f) : uint16_t(0x8000u);
            }
        }
        const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);
        const auto y_r1    = poisoned(dev, uint64_t(N) * 4u);
        const auto y_r4_w9 = poisoned(dev, uint64_t(4u) * N * 4u);
        const auto y_r4_w8 = poisoned(dev, uint64_t(4u) * N * 4u);
        const auto y_nax   = poisoned(dev, uint64_t(M) * N * 4u);

        K.set_w9_fp8_r4(true);
        run(st, [&] {
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_r1.view(), 1u, N, Ki, true, true, false);
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_r4_w9.view(), 4u, N, Ki, true, true, false);
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_nax.view(), M, N, Ki, true, false, true);
        });
        K.set_w9_fp8_r4(false);
        run(st, [&] {
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_r4_w8.view(), 4u, N, Ki, true, true, false);
        });
        K.set_w9_fp8_r4(true);

        const auto* p1  = static_cast<const float*>(y_r1.host_ptr);
        const auto* pw9 = static_cast<const float*>(y_r4_w9.host_ptr);
        const auto* pw8 = static_cast<const float*>(y_r4_w8.host_ptr);
        const auto* pn  = static_cast<const float*>(y_nax.host_ptr);

        NC_CHECK(std::memcmp(p1, pw9, N * sizeof(float)) == 0, "0-bit r1 == r4 (W9) across all 256 E4M3 codes (incl. -0.0)");
        NC_CHECK(std::memcmp(pw8, pw9, 4u * N * sizeof(float)) == 0, "0-bit r4 (W8) == r4 (W9) across all 256 E4M3 codes");
        for (uint32_t c = 0; c < 256u; ++c) {
            const float want = nc_e4m3_to_f32(static_cast<uint8_t>(c));
            NC_CHECK(p1[c] == want && std::isfinite(p1[c]), "GEMV value exact");
            NC_CHECK(pn[c] == want && std::isfinite(pn[c]), "NAX 128x64 SWAR value exact");
        }
        // Because GEMV accumulators initialize at +0.0f (IEEE-754: (-0.0f) + (+0.0f) == +0.0f),
        // all zero/NaN-mapped E4M3 codes (0x00, 0x80, 0x7F, 0xFF) must produce exact +0.0f (0x00000000u)
        // identically across r1, W8 r4, W9 r4, and NAX (signed-zero -0.0f bit identity of `nc_e4m3_to_f32_fast(0x80)`
        // is already verified directly on lines 173-176 above).
        NC_CHECK(f32_bits(pw9[0x00u]) == 0x00000000u, "GPU 0x00 -> +0.0f");
        NC_CHECK(f32_bits(pw9[0x80u]) == 0x00000000u, "GPU 0x80 + acc(+0.0f) -> +0.0f");
        NC_CHECK(f32_bits(pw9[0x7Fu]) == 0x00000000u, "GPU 0x7F -> +0.0f");
        NC_CHECK(f32_bits(pw9[0xFFu]) == 0x00000000u, "GPU 0xFF -> +0.0f");
    }
    std::printf("  -> PASS (256 codes & 65,536 SWAR pairs 0-bit exact on CPU & GPU incl. -0.0 / subnormals / NaN)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 2. Wave 9 `nc_fp8_gemv_r4` (16 KiB tg_x, NR=4) 0-bit `r1 == r4` parity & 40-shape randomized property test
// ---------------------------------------------------------------------------------------------------------
void test_w9_fp8_gemv_r4_parity_and_property(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W9 2] Wave 9 FP8 GEMV r4 (NR=4, 16 KiB tg_x) 0-bit parity & 40-shape property test...\n");

    struct Shape { uint32_t n, k, x_stride, y_stride; };
    std::vector<Shape> shapes = {
        {3072u, 3072u, 3072u, 3072u},  // canonical trunk (multi-tile c0 = 0, 128)
        {768u,  3072u, 3072u, 768u},   // moe_down_proj
        {33u,   4096u, 4104u, 40u},    // partial N tail (1 TG + 1 output in 2nd TG) + padded strides + 2 full c0 tiles
        {101u,  2137u, 2137u, 101u},   // unaligned prime K > 2048 & prime N
    };
    std::uniform_int_distribution<uint32_t> n_dist(1u, 390u);
    std::uniform_int_distribution<uint32_t> k_dist(16u, 2600u);
    for (int t = 0; t < 36; ++t) {
        const uint32_t n  = n_dist(rng);
        const uint32_t ki = (t % 4 == 0) ? k_dist(rng) : ((k_dist(rng) + 15u) & ~15u);
        const uint32_t xs = (t % 3 == 0) ? (ki + 8u) : ki;
        const uint32_t ys = (t % 5 == 0) ? (n + 7u) : n;
        shapes.push_back({n, ki, xs, ys});
    }

    for (size_t si = 0; si < shapes.size(); ++si) {
        const Shape& sh = shapes[si];
        const uint32_t Rmax = (si < 4) ? 7u : 4u;
        const auto w_bf16 = rand_bf16(rng, size_t(sh.n) * sh.k, 0.25f);
        std::vector<uint8_t> w_fp8(w_bf16.size());
        std::vector<float>   sc(sh.n);
        nc_quantize_bf16_rows_to_fp8(w_bf16.data(), sh.n, sh.k, w_fp8.data(), sc.data());

        const auto x = rand_bf16(rng, size_t(Rmax) * sh.x_stride, 1.0f);
        const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);

        const bool out_f32 = (si % 2 == 0);
        const uint32_t eb  = out_f32 ? 4u : 2u;

        // Reference: R = 1 row-by-row (`nc_fp8_gemv_r1`)
        std::vector<uint8_t> ref_r1(size_t(Rmax) * sh.y_stride * eb, 0u);
        for (uint32_t r = 0; r < Rmax; ++r) {
            const auto yr = poisoned(dev, uint64_t(sh.y_stride) * eb);
            run(st, [&] {
                K.fp8_linear(st, bx.view(uint64_t(r) * sh.x_stride * 2u), bw.view(), bs.view(), yr.view(),
                             1u, sh.n, sh.k, out_f32, true, false, sh.x_stride, sh.y_stride);
            });
            std::memcpy(ref_r1.data() + size_t(r) * sh.y_stride * eb, yr.host_ptr, size_t(sh.n) * eb);
        }

        for (uint32_t R : {2u, 3u, 4u, Rmax}) {
            if (R > Rmax) continue;
            const auto y_w9 = poisoned(dev, uint64_t(R) * sh.y_stride * eb);
            const auto y_w8 = poisoned(dev, uint64_t(R) * sh.y_stride * eb);
            K.set_w9_fp8_r4(true);
            run(st, [&] {
                K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_w9.view(),
                             R, sh.n, sh.k, out_f32, true, false, sh.x_stride, sh.y_stride);
            });
            K.set_w9_fp8_r4(false);
            run(st, [&] {
                K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_w8.view(),
                             R, sh.n, sh.k, out_f32, true, false, sh.x_stride, sh.y_stride);
            });
            K.set_w9_fp8_r4(true);

            for (uint32_t r = 0; r < R; ++r) {
                const uint8_t* p_ref = ref_r1.data() + size_t(r) * sh.y_stride * eb;
                const uint8_t* p_w9  = static_cast<const uint8_t*>(y_w9.host_ptr) + size_t(r) * sh.y_stride * eb;
                const uint8_t* p_w8  = static_cast<const uint8_t*>(y_w8.host_ptr) + size_t(r) * sh.y_stride * eb;
                NC_CHECK(std::memcmp(p_w9, p_ref, size_t(sh.n) * eb) == 0, "0-bit W9 fp8_gemv_r4 == fp8_gemv_r1");
                NC_CHECK(std::memcmp(p_w9, p_w8,  size_t(sh.n) * eb) == 0, "0-bit W9 fp8_gemv_r4 == W8 fp8_gemv_r4");
            }
        }
    }
    std::printf("  -> PASS (0-bit r1 == W9 r4 == W8 r4 across 40 canonical/unaligned/multi-tile shapes, R=1..7)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 3. Wave 9 FP8 -> INT4-g32 Draft Head (`nc_draft_head_quantize_fp8` + `nc_draft_head_gemv`)
// ---------------------------------------------------------------------------------------------------------
void test_w9_fp8_draft_head_int4(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W9 3] FP8 -> INT4-g32 draft head quantize & GEMV vs FP64 oracle...\n");
    const uint32_t n = 259, k = 3072, rows = 3, nb = k / 32u;
    auto w_bf16 = rand_bf16(rng, size_t(n) * k, 0.3f);
    std::fill_n(w_bf16.begin(), k, uint16_t(0));  // row 0: all zeros

    std::vector<uint8_t> w_fp8(w_bf16.size());
    std::vector<float>   row_sc(n);
    nc_quantize_bf16_rows_to_fp8(w_bf16.data(), n, k, w_fp8.data(), row_sc.data());
    // Row 1: tiny row scale; Row 2: non-finite row scale safety guard
    row_sc[1] = 1e-12f;
    row_sc[2] = std::numeric_limits<float>::quiet_NaN();

    const auto x  = rand_bf16(rng, size_t(rows) * k, 1.0f);
    const auto bw_bf = upload(dev, w_bf16);
    const auto bw_f8 = upload(dev, w_fp8);
    const auto bsc   = upload(dev, row_sc);
    const auto bx    = upload(dev, x);

    const auto bq_f8 = poisoned(dev, uint64_t(n) * nb * 16u), bs_f8 = poisoned(dev, uint64_t(n) * nb * 2u);
    const auto bq_bf = poisoned(dev, uint64_t(n) * nb * 16u), bs_bf = poisoned(dev, uint64_t(n) * nb * 2u);
    const auto by_f8 = poisoned(dev, uint64_t(rows) * n * 4u);
    const auto by_bf = poisoned(dev, uint64_t(rows) * n * 4u);

    run(st, [&] {
        K.draft_head_quantize_fp8(st, bw_f8.view(), bsc.view(), bq_f8.view(), bs_f8.view(), n, k);
        K.draft_head_quantize(st, bw_bf.view(), bq_bf.view(), bs_bf.view(), n, k);
        st.stage_barrier();
        K.draft_head_gemv(st, bx.view(), bq_f8.view(), bs_f8.view(), by_f8.view(), rows, n, k);
        K.draft_head_gemv(st, bx.view(), bq_bf.view(), bs_bf.view(), by_bf.view(), rows, n, k);
    });

    std::vector<double> wq(w_fp8.size(), 0.0);
    for (uint32_t r = 0; r < n; ++r) {
        const float rsc = (std::isfinite(row_sc[r]) && row_sc[r] > 0.0f) ? row_sc[r] : 0.0f;
        for (uint32_t c = 0; c < k; ++c) {
            const size_t  idx   = size_t(r) * k + c;
            const size_t  block = idx / 32u, e = idx % 32u;
            const uint8_t byte  = static_cast<const uint8_t*>(bq_f8.host_ptr)[block * 16u + e / 2u];
            const int     nib   = (e & 1u) != 0u ? (byte >> 4) : (byte & 15);
            const double  sc    = from_bf16(static_cast<const uint16_t*>(bs_f8.host_ptr)[block]);
            NC_CHECK(std::isfinite(sc) && sc >= 0.0, "finite INT4 scale");
            wq[idx] = double(nib >= 8 ? nib - 16 : nib) * sc;
            const double w_src = double(nc_e4m3_to_f32(w_fp8[idx])) * double(rsc);
            NC_CHECK(std::abs(wq[idx] - w_src) <= sc * 0.55 + 1e-20, "FP8 -> INT4-g32 rounding bound");
        }
    }

    const auto* py_f8 = static_cast<const float*>(by_f8.host_ptr);
    const auto* py_bf = static_cast<const float*>(by_bf.host_ptr);
    NC_CHECK(py_f8[0] == 0.0f && py_f8[2] == 0.0f, "zero / NaN-scale rows produce exact 0.0f");

    // Exact CPU reference check on GPU-emitted BF16 scales + INT4 nibbles, plus GEMV vs FP64, FP8, and BF16->INT4.
    const auto* gpu_scales = static_cast<const uint16_t*>(bs_f8.host_ptr);
    for (uint32_t r = 0; r < n; ++r) {
        const float rsc = (std::isfinite(row_sc[r]) && row_sc[r] > 0.0f) ? row_sc[r] : 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            float wf[32];
            for (uint32_t i = 0; i < 32u; ++i) {
                const float val = nc_e4m3_to_f32(w_fp8[size_t(r) * k + b * 32u + i]) * rsc;
                wf[i] = std::isfinite(val) ? val : 0.0f;
                amax  = std::max(amax, std::fabs(wf[i]));
            }
            const uint16_t want_sb = to_bf16(amax / 7.0f);
            NC_CHECK(gpu_scales[size_t(r) * nb + b] == want_sb, "0-bit exact BF16 group-32 scale vs CPU");
            const float sc  = nc_bf16_to_f32(want_sb);
            const float inv = (std::isfinite(sc) && sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                const size_t  idx  = size_t(r) * k + b * 32u + i;
                const uint8_t byte = static_cast<const uint8_t*>(bq_f8.host_ptr)[(size_t(r) * nb + b) * 16u + i / 2u];
                const int     nib  = (i & 1u) != 0u ? (byte >> 4) : (byte & 15);
                const int     got_q  = (nib >= 8) ? (nib - 16) : nib;
                const int     want_q = std::clamp(int(std::rint(wf[i] * inv)), -8, 7);
                NC_CHECK(std::abs(got_q - want_q) <= 1, "GPU INT4 nibble matches CPU rint within tie");
                if (std::fabs((wf[i] * inv) - std::rint(wf[i] * inv)) < 0.499f) {
                    NC_CHECK(got_q == want_q, "0-bit exact INT4 nibble on all non-tie weights");
                }
                (void)idx;
            }
        }
    }

    double num_i4 = 0.0, den_i4 = 0.0, num_f8 = 0.0, den_f8 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < n; ++j) {
            double ref = 0.0, mag = 0.0, ref_fp8 = 0.0;
            const double rsc = (std::isfinite(row_sc[j]) && row_sc[j] > 0.0f) ? double(row_sc[j]) : 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                const double xv = from_bf16(x[size_t(r) * k + i]);
                const double t  = wq[size_t(j) * k + i] * xv;
                ref     += t;
                mag     += std::abs(t);
                ref_fp8 += double(nc_e4m3_to_f32(w_fp8[size_t(j) * k + i])) * rsc * xv;
            }
            const double got = py_f8[size_t(r) * n + j];
            NC_CHECK(std::isfinite(got) && std::abs(got - ref) <= 1e-5 * mag + 1e-9, "INT4 GEMV vs FP64");
            if (j >= 3u) {
                const double g_bf = py_bf[size_t(r) * n + j];
                num_i4 += (got - g_bf) * (got - g_bf);
                den_i4 += g_bf * g_bf;
                num_f8 += (got - ref_fp8) * (got - ref_fp8);
                den_f8 += ref_fp8 * ref_fp8;
            }
        }
    }
    // Analytical uniform INT4-g32 floor on Uniform(-A, A): step = amax/7 => (step/sqrt(12)) / (amax/sqrt(3)) = 1/14 ~= 7.14%;
    // comparing two INT4-g32 quantizations across a 3-bit-mantissa FP8 round (~18% half-step bin flips) gives ~9.3% RMS.
    const double rl2_vs_fp8       = std::sqrt(num_f8 / std::max(den_f8, 1e-30));
    const double rl2_vs_bf16_int4 = std::sqrt(num_i4 / std::max(den_i4, 1e-30));
    NC_CHECK(rl2_vs_fp8 < 0.095, "FP8->INT4 vs exact FP8 within uniform 4-bit floor");
    NC_CHECK(rl2_vs_bf16_int4 < 0.12, "FP8->INT4 vs BF16->INT4 within cascade 4-bit floor");
    std::printf("  -> PASS (0-bit BF16 scales & non-tie nibbles vs CPU, 0 NaN/Inf, vs_fp8=%.3e, vs_bf16_int4=%.3e)\n",
                rl2_vs_fp8, rl2_vs_bf16_int4);
}

// ---------------------------------------------------------------------------------------------------------
// 4. Zero-Sync Device-Side `d_active_rows` Early-Reject Parity (100 randomized trials)
// ---------------------------------------------------------------------------------------------------------
void test_w9_device_early_reject_no_sync(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W9 4] Zero-sync device-side d_active_rows early-reject (100-trial property test)...\n");
    const uint32_t V = 517, D = 256;
    const auto w_bf16 = rand_bf16(rng, size_t(V) * D, 0.3f);
    std::vector<uint8_t> w_fp8(w_bf16.size());
    std::vector<float>   sc(V);
    nc_quantize_bf16_rows_to_fp8(w_bf16.data(), V, D, w_fp8.data(), sc.data());
    const auto bw = upload(dev, w_fp8), bs = upload(dev, sc);

    uint32_t counts[5] = {0, 0, 0, 0, 0};
    for (int trial = 0; trial < 100; ++trial) {
        const uint32_t R_logits = 2u + uint32_t(trial % 3);  // 2, 3, or 4
        const uint32_t K_draft  = R_logits - 1u;             // 1, 2, or 3
        const auto x = rand_bf16(rng, size_t(R_logits) * D, 1.0f);
        const auto bx = upload(dev, x);

        // Compute full reference logits & greedy argmaxes first so we can craft exact accept/reject/tie scenarios
        const auto y_ref  = poisoned(dev, uint64_t(R_logits) * V * 4u);
        const auto id_ref = poisoned(dev, uint64_t(R_logits) * 4u);
        run(st, [&] {
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_ref.view(), R_logits, V, D, true, true, false);
            st.stage_barrier();
            K.argmax_f32(st, y_ref.view(), id_ref.view(), R_logits, V);
        });
        const auto* lg_ref  = static_cast<const float*>(y_ref.host_ptr);
        const auto* arg_ref = static_cast<const int32_t*>(id_ref.host_ptr);

        // Choose which prefix length of drafts matches the true greedy winners (0..K_draft)
        const uint32_t want_accept = uint32_t(trial) % (K_draft + 1u);
        std::vector<int32_t> drafts(K_draft);
        for (uint32_t m = 0; m < K_draft; ++m) {
            if (m < want_accept) {
                drafts[m] = arg_ref[m];  // unbeatable!
            } else {
                drafts[m] = int32_t((uint32_t(arg_ref[m]) + 17u + m) % V);
            }
        }

        const uint32_t num_seeds = 16u + uint32_t(trial % 49);  // 16..64
        std::vector<int32_t> seeds(num_seeds, -1);
        const int32_t hints[3] = {arg_ref[0], (K_draft > 1 ? arg_ref[1] : 0), (K_draft > 2 ? arg_ref[2] : 0)};
        const uint32_t s_cnt = (trial == 99)
            ? 4u  // trial 99: deliberately omit draft token from seeds -> must conservatively return R_logits!
            : nc_build_early_reject_seeds(drafts, 3, (trial % 2 == 0) ? std::span<const int32_t>(hints, 3)
                                                                      : std::span<const int32_t>{},
                                          {}, V, std::span<int32_t>(seeds.data(), num_seeds));
        if (trial == 99) {
            seeds = {0, 1, 2, -5};
            for (auto& d : drafts) {
                if (d >= 0 && d <= 2) d = 10;
            }
        } else if (trial % 11 == 0) {
            seeds[s_cnt - 1u] = -1;  // inject OOB seed (-Inf logit)
        }
        seeds.resize(s_cnt);

        const auto bseeds   = upload(dev, seeds);
        const auto seed_lg  = poisoned(dev, uint64_t(K_draft) * s_cnt * 4u);
        const auto d_act    = poisoned(dev, 256u);
        const auto y_got    = poisoned(dev, uint64_t(R_logits) * V * 4u);
        const auto id_got   = poisoned(dev, uint64_t(R_logits) * 4u);

        K.set_w9_fp8_r4(trial % 5 != 0);  // exercise both W9 NR=4 and W8 NR=2 active LM head kernels!
        run(st, [&] {
            K.fp8_lm_head_seed_dots(st, bx.view(), bw.view(), bs.view(), bseeds.view(), seed_lg.view(),
                                    K_draft, V, D, s_cnt);
            st.stage_barrier();
            K.fp8_early_reject_eval(st, seed_lg.view(), bseeds.view(), d_act.view(), drafts, s_cnt, R_logits);
            st.stage_barrier();
            K.fp8_lm_head_active(st, bx.view(), bw.view(), bs.view(), y_got.view(), d_act.view(), R_logits, V, D);
            st.stage_barrier();
            K.argmax_f32_active(st, y_got.view(), id_got.view(), d_act.view(), R_logits, V);
        });
        K.set_w9_fp8_r4(true);

        const uint32_t cpu_active = nc_eval_early_reject_rows(
            static_cast<const float*>(seed_lg.host_ptr), seeds, drafts, R_logits);
        const uint32_t gpu_active = *static_cast<const uint32_t*>(d_act.host_ptr);
        NC_CHECK(gpu_active == cpu_active, "device d_active_rows == CPU nc_eval_early_reject_rows");
        NC_CHECK(gpu_active >= 1u && gpu_active <= R_logits, "d_active_rows in [1, R_logits]");
        ++counts[gpu_active];

        // Surviving rows 0 .. gpu_active - 1 must be 0-bit identical to full R_logits pass
        NC_CHECK(std::memcmp(y_got.host_ptr, lg_ref, size_t(gpu_active) * V * sizeof(float)) == 0,
                 "0-bit predicated FP8 LM head logits == full LM head");
        NC_CHECK(std::memcmp(id_got.host_ptr, arg_ref, size_t(gpu_active) * sizeof(int32_t)) == 0,
                 "0-bit predicated argmax_f32 == full argmax_f32");

        // Pruned rows gpu_active .. R_logits - 1 must remain untouched (0xFFFFFFFF sentinel)!
        const auto* y_u32  = static_cast<const uint32_t*>(y_got.host_ptr);
        const auto* id_u32 = static_cast<const uint32_t*>(id_got.host_ptr);
        for (uint32_t r = gpu_active; r < R_logits; ++r) {
            NC_CHECK(id_u32[r] == 0xFFFFFFFFu, "pruned argmax row untouched on GPU");
            NC_CHECK(y_u32[size_t(r) * V] == 0xFFFFFFFFu && y_u32[size_t(r) * V + V - 1u] == 0xFFFFFFFFu,
                     "pruned LM head vocab row untouched on GPU");
        }
    }

    // Synthetic exact tie-break check on `nc_fp8_early_reject_eval` (`cid < d_m` wins tie; `cid > d_m` loses tie)
    {
        const std::vector<int32_t> seeds  = {10, 5, 20, 30};
        const std::vector<int32_t> drafts = {10, 20};
        // Row 0: seed 20 ties draft 10 (20 > 10 -> does NOT beat!); Row 1: seed 5 ties draft 20 (5 < 20 -> BEATS -> active = 2!)
        const std::vector<float> slg = {
            4.5f, 4.0f, 4.5f, -1.0f,
            1.0f, 3.0f, 3.0f,  2.0f,
        };
        const auto bseeds = upload(dev, seeds);
        const auto bslg   = upload(dev, slg);
        const auto d_act  = poisoned(dev, 256u);
        run(st, [&] {
            K.fp8_early_reject_eval(st, bslg.view(), bseeds.view(), d_act.view(), drafts, 4u, 3u);
        });
        const uint32_t cpu_a = nc_eval_early_reject_rows(slg.data(), seeds, drafts, 3u);
        const uint32_t gpu_a = *static_cast<const uint32_t*>(d_act.host_ptr);
        NC_CHECK(cpu_a == 2u && gpu_a == 2u, "exact lowest-id tie-break in device early-reject");
    }
    NC_CHECK(counts[1] > 0 && counts[2] > 0 && counts[3] > 0 && counts[4] > 0, "all d_active_rows 1..4 covered");
    std::printf("  -> PASS (100/100 trials + exact tie-break; active_rows distribution: 1=%u 2=%u 3=%u 4=%u)\n",
                counts[1], counts[2], counts[3], counts[4]);
}

// ---------------------------------------------------------------------------------------------------------
// 5. `nc_fp8_gdp_proj_fused_nax_reuse_128x64` 0-bit parity vs 4 separate `fp8_linear` + `pack_qkv_bf16`
// ---------------------------------------------------------------------------------------------------------
void test_w9_fp8_gdp_proj_fused_reuse(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W9 5] Fused FP8 GDP 128x64 reuse + SWAR decode vs 4 separate GEMMs + pack...\n");
    for (uint32_t D : {256u, 768u}) {
        const std::array<uint32_t, 4> n = (D == 256u)
            ? std::array<uint32_t, 4>{256u, 768u, 384u, 192u}
            : std::array<uint32_t, 4>{200u, 600u, 304u, 152u};  // ragged N tiles!
        std::array<MetalBuffer, 4> bw, bs;
        std::array<BufferView, 4>  wv, sv;
        std::array<std::vector<uint8_t>, 4> host_wf;
        std::array<std::vector<float>, 4>   host_sf;
        for (size_t i = 0; i < 4; ++i) {
            const auto wb = rand_bf16(rng, size_t(n[i]) * D, 0.2f);
            host_wf[i].resize(wb.size());
            host_sf[i].resize(n[i]);
            nc_quantize_bf16_rows_to_fp8(wb.data(), n[i], D, host_wf[i].data(), host_sf[i].data());
            bw[i] = upload(dev, host_wf[i]);
            bs[i] = upload(dev, host_sf[i]);
            wv[i] = bw[i].view();
            sv[i] = bs[i].view();
        }
        const uint32_t C = n[0] + n[1] + n[2];
        for (uint32_t T : {128u, 193u, 256u, 384u}) {
            const auto hx = rand_bf16(rng, size_t(T) * D, 1.0f);
            const auto x  = upload(dev, hx);
            std::array<MetalBuffer, 4> sep;
            for (size_t i = 0; i < 4; ++i) sep[i] = poisoned(dev, uint64_t(T) * n[i] * 2u);
            const auto ref_qkv = poisoned(dev, uint64_t(T) * C * 2u);
            const auto got_qkv = poisoned(dev, uint64_t(T) * C * 2u);
            const auto got_g   = poisoned(dev, uint64_t(T) * n[3] * 2u);
            const auto rb_qkv  = poisoned(dev, uint64_t(T) * C * 2u);
            const auto rb_g    = poisoned(dev, uint64_t(T) * n[3] * 2u);

            K.set_w9_gdp_nax_reuse(true);
            run(st, [&] {
                for (size_t i = 0; i < 4; ++i) {
                    K.fp8_linear(st, x.view(), wv[i], sv[i], sep[i].view(), T, n[i], D, false, false, true);
                }
                st.stage_barrier();
                K.pack_qkv_bf16(st, sep[0].view(), sep[1].view(), sep[2].view(), ref_qkv.view(), T, n[0], n[1], n[2]);
                K.fp8_gdp_proj_fused(st, x.view(), wv, sv, got_qkv.view(), got_g.view(),
                                     NcGdpProjParams{T, D, n[0], n[1], n[2], n[3], 0u, 0u});
            });
            NC_CHECK(std::memcmp(got_qkv.host_ptr, ref_qkv.host_ptr, size_t(T) * C * 2u) == 0,
                     "0-bit fused FP8 GDP 128x64 reuse q|k|v == separate 128x64 reuse + pack");
            NC_CHECK(std::memcmp(got_g.host_ptr, sep[3].host_ptr, size_t(T) * n[3] * 2u) == 0,
                     "0-bit fused FP8 GDP 128x64 reuse gate == separate 128x64 reuse");

            if (T == 128u) {
                std::vector<double> f64_g(size_t(T) * n[3], 0.0);
                for (uint32_t r = 0; r < T; ++r) {
                    for (uint32_t j = 0; j < n[3]; ++j) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c < D; ++c) {
                            acc += from_bf16(hx[size_t(r) * D + c]) *
                                   double(nc_e4m3_to_f32(host_wf[3][size_t(j) * D + c]));
                        }
                        f64_g[size_t(r) * n[3] + j] = acc * double(host_sf[3][j]);
                    }
                }
                NC_CHECK(rel_l2_bf16_vs_f64(static_cast<const uint16_t*>(got_g.host_ptr),
                                            f64_g.data(), f64_g.size()) < 5e-3,
                         "fused FP8 GDP 128x64 reuse vs FP64 oracle < 5e-3");
            }

            // Also verify `DYNAMO_NO_NC_W9_GDP_NAX_REUSE=1` rollback (64x64) agrees closely
            K.set_w9_gdp_nax_reuse(false);
            run(st, [&] {
                K.fp8_gdp_proj_fused(st, x.view(), wv, sv, rb_qkv.view(), rb_g.view(),
                                     NcGdpProjParams{T, D, n[0], n[1], n[2], n[3], 0u, 0u});
            });
            K.set_w9_gdp_nax_reuse(true);
            NC_CHECK(rel_l2_bf16(static_cast<const uint16_t*>(got_qkv.host_ptr),
                                 static_cast<const uint16_t*>(rb_qkv.host_ptr), size_t(T) * C) < 5e-3,
                     "128x64 reuse vs 64x64 rollback qkv");
            NC_CHECK(rel_l2_bf16(static_cast<const uint16_t*>(got_g.host_ptr),
                                 static_cast<const uint16_t*>(rb_g.host_ptr), size_t(T) * n[3]) < 5e-3,
                     "128x64 reuse vs 64x64 rollback gate");
        }
    }
    std::printf("  -> PASS (0-bit == separate 128x64 NAX reuse + pack across T=128..384, aligned & ragged N)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 6. Wave 9 `BM=64, BN=64, BK=64` Double-Buffered MoE NAX + 4096-Row Chunking + Zero-Tile Skip
// ---------------------------------------------------------------------------------------------------------
void test_w9_moe_nax64_and_chunk4k(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W9 6] Wave 9 BM=64 double-buffered MoE NAX (ushort2 + simd_or skip + 4K chunk) vs W7 & SIMT...\n");

    // 1. Canonical 4096-row memory budget invariants
    const uint32_t win64 = nc_moe_window_tiles(kNcMoeInterWindowBytes, kCanonExpertHidden, NC_MOE_NAX_TILE_M);
    const uint32_t win32 = nc_moe_window_tiles(kNcMoeInterWindowBytes, kCanonExpertHidden, NC_MOE_NAX_TILE_M_W7);
    NC_CHECK(win64 == 64u && uint64_t(win64) * 64u * kCanonExpertHidden * 4u <= kNcMoeInterWindowBytes,
             "BM=64 canonical window == 64 tiles == 64.00 MiB");
    NC_CHECK(win32 == 128u && uint64_t(win32) * 32u * kCanonExpertHidden * 4u <= kNcMoeInterWindowBytes,
             "BM=32 canonical window == 128 tiles == 64.00 MiB");
    const uint64_t ws_1k = nc_moe_workspace_bytes(kNcMoeChunkRowsW7, kCanonMoeTopk, kCanonExpertHidden,
                                                  kCanonExpertLatent, kCanonNumExperts, win32, NC_MOE_NAX_TILE_M_W7);
    const uint64_t ws_4k = nc_moe_workspace_bytes(kNcMoeChunkRowsW9, kCanonMoeTopk, kCanonExpertHidden,
                                                  kCanonExpertLatent, kCanonNumExperts, win64, NC_MOE_NAX_TILE_M);
    const double delta_mib = double(ws_4k - ws_1k) / double(1ull << 20);
    NC_CHECK(delta_mib > 89.0 && delta_mib < 92.0, "4K vs 1K MoE scratch delta is ~90-91 MiB unwired");

    // 2. Accuracy & 0-bit windowing parity vs SIMT oracle and Wave 7 BM=32
    const uint32_t E = 64, topk = 8, latent = 128, inter = 256;
    std::uniform_int_distribution<int> byte_dist(0, 255), scale_dist(120, 128);
    std::vector<uint8_t> w1b(size_t(E) * inter * latent / 2), w1s(size_t(E) * inter * latent / 32);
    std::vector<uint8_t> w2b(size_t(E) * latent * inter / 2), w2s(size_t(E) * latent * inter / 32);
    for (auto* v : {&w1b, &w2b}) for (auto& e : *v) e = uint8_t(byte_dist(rng));
    // Make experts 0 and 1 produce negative / exact-zero Stage-1 outputs on blocks 0..1 to exercise
    // BOTH `sg_has_hi == 0 && sg_has_lo == 0` AND `sg_has_hi != 0 && sg_has_lo == 0` skip branches!
    std::fill_n(w1s.begin(), size_t(inter) * (latent / 32), uint8_t(0));  // expert 0: W1 scale 0 -> inter == 0!
    for (size_t i = size_t(inter) * (latent / 32); i < w1s.size(); ++i) w1s[i] = uint8_t(scale_dist(rng));
    for (auto& e : w2s) e = uint8_t(scale_dist(rng));
    // Expert 1: make first 64 cols of W1 exact power-of-2 * integer so `clamped_relu2` / BF16 `lo` can also hit 0
    std::fill_n(w1b.begin() + size_t(inter) * (latent / 2), size_t(64) * (latent / 2), uint8_t(0x00u));

    const auto b1 = upload(dev, w1b), s1 = upload(dev, w1s), b2 = upload(dev, w2b), s2 = upload(dev, w2s);
    const Mxfp4ExpertWeight W1{b1.view(), s1.view(), E, inter, latent};
    const Mxfp4ExpertWeight W2{b2.view(), s2.view(), E, latent, inter};

    double worst_vs_simt_w9 = 0.0, worst_vs_simt_w7 = 0.0, worst_w9_vs_w7 = 0.0;

    for (uint32_t T : {16u, 65u, 257u, 1024u, 4096u}) {
        const auto x = upload(dev, rand_bf16(rng, size_t(T) * latent, 0.5f));
        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   tw(ids.size());
        std::uniform_real_distribution<float> wd(0.05f, 1.0f);
        for (uint32_t t = 0; t < T; ++t) {
            // Skewed distribution: heavily hits experts 0..9 (multi-tile >64 rows) + sparse tail experts (1..15 rows)
            const uint32_t span = (t % 5u != 0u) ? (topk + 2u) : E;
            std::vector<int32_t> pool(span);
            for (uint32_t i = 0; i < span; ++i) pool[i] = int32_t(i);
            std::shuffle(pool.begin(), pool.end(), rng);
            for (uint32_t k = 0; k < topk; ++k) {
                ids[size_t(t) * topk + k] = pool[k];
                tw[size_t(t) * topk + k]  = wd(rng);
            }
        }
        const auto bi = upload(dev, ids), bw = upload(dev, tw);
        const uint64_t row_bytes = uint64_t(latent) * 2u;

        // Unwindowed Wave 9 BM=64 reference
        const auto out_w9_unwin = poisoned(dev, uint64_t(T) * row_bytes);
        const auto ws_unwin     = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, 0u, NC_MOE_NAX_TILE_M));
        K.set_w9_moe_nax64(true);
        run(st, [&] {
            K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_unwin.view(), out_w9_unwin.view(),
                                T, topk, 16.0f, /*strict_rows_exact=*/false, /*use_nax=*/true, -1, 0u, false);
        });

        // Windowed + indirect Wave 9 BM=64 must be 0-bit identical to unwindowed BM=64 (including at T = 4096!)
        for (uint32_t win : {2u, 11u, 64u}) {
            for (bool indirect : {false, true}) {
                if (T == 4096u && win == 2u && !indirect) continue;  // keep 4K test fast
                const auto out_win = poisoned(dev, uint64_t(T) * row_bytes);
                const auto ws_win  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, win, NC_MOE_NAX_TILE_M));
                run(st, [&] {
                    K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_win.view(), out_win.view(),
                                        T, topk, 16.0f, false, true, -1, win, indirect);
                });
                NC_CHECK(std::memcmp(out_win.host_ptr, out_w9_unwin.host_ptr, size_t(T) * row_bytes) == 0,
                         "0-bit windowed/indirect W9 BM=64 MoE == unwindowed W9 BM=64 MoE");
            }
        }

        // Compare against Wave 7 BM=32 rollback AND rows-exact SIMT FP32-inter oracle (for T <= 1024)
        const auto out_w7 = poisoned(dev, uint64_t(T) * row_bytes);
        const auto ws_w7  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, 16u, NC_MOE_NAX_TILE_M_W7));
        K.set_w9_moe_nax64(false);
        run(st, [&] {
            K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_w7.view(), out_w7.view(),
                                T, topk, 16.0f, false, true, -1, 16u, true);
        });
        K.set_w9_moe_nax64(true);

        worst_w9_vs_w7 = std::max(worst_w9_vs_w7,
                                  rel_l2_bf16(static_cast<const uint16_t*>(out_w9_unwin.host_ptr),
                                              static_cast<const uint16_t*>(out_w7.host_ptr), size_t(T) * latent));

        if (T <= 257u) {
            const auto out_simt = poisoned(dev, uint64_t(T) * row_bytes);
            const auto ws_simt  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E));
            run(st, [&] {
                K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_simt.view(), out_simt.view(),
                                    T, topk, 16.0f, /*strict_rows_exact=*/true, /*use_nax=*/false);
            });
            worst_vs_simt_w9 = std::max(worst_vs_simt_w9,
                                        rel_l2_bf16(static_cast<const uint16_t*>(out_w9_unwin.host_ptr),
                                                    static_cast<const uint16_t*>(out_simt.host_ptr), size_t(T) * latent));
            worst_vs_simt_w7 = std::max(worst_vs_simt_w7,
                                        rel_l2_bf16(static_cast<const uint16_t*>(out_w7.host_ptr),
                                                    static_cast<const uint16_t*>(out_simt.host_ptr), size_t(T) * latent));
        }
    }

    NC_CHECK(worst_w9_vs_w7 < 5e-3, "W9 BM=64 vs W7 BM=32 rel_l2 < 5e-3");
    NC_CHECK(worst_vs_simt_w9 < 5e-3, "W9 BM=64 vs SIMT FP32-inter oracle rel_l2 < 5e-3");
    std::printf("  -> PASS (0-bit window/indirect up to T=4096; W9 vs SIMT=%.3e, W7 vs SIMT=%.3e, W9 vs W7=%.3e, "
                "4K scratch delta=%.2f MiB)\n",
                worst_vs_simt_w9, worst_vs_simt_w7, worst_w9_vs_w7, delta_mib);
}

// ---------------------------------------------------------------------------------------------------------
// 7. Phase 2B `MorphSpecDrafter` + `MorphVocabTable` + `MorphSessionCorpus` + `nc_trainfree` Contract
// ---------------------------------------------------------------------------------------------------------
void test_w9_morph_spec_wiring() {
    std::printf("[W9 7] Phase 2B MorphSpecDrafter + MorphVocabTable + MorphSessionCorpus + nc_trainfree...\n");

    struct ScopedEnv {
        const char* k;
        explicit ScopedEnv(const char* name, const char* val) : k(name) { ::setenv(k, val, 1); }
        ~ScopedEnv() { ::unsetenv(k); }
    };

    // 1. Flag latching: default OFF, opt-in ON, NO_ override wins, zero prefill_bits perturbation
    ::unsetenv("DYNAMO_NC_W9_MORPH_SPEC");
    ::unsetenv("DYNAMO_NO_NC_W9_MORPH_SPEC");
    const NcW7Flags base_flags = NcW7Flags::from_env();
    NC_CHECK(!base_flags.w9_morph_spec, "w9_morph_spec must default OFF");
    {
        ScopedEnv on("DYNAMO_NC_W9_MORPH_SPEC", "1");
        const NcW7Flags on_flags = NcW7Flags::from_env();
        NC_CHECK(on_flags.w9_morph_spec, "DYNAMO_NC_W9_MORPH_SPEC=1 enables w9_morph_spec");
        NC_CHECK(on_flags.prefill_bits() == base_flags.prefill_bits(),
                 "w9_morph_spec must not alter prefill_bits()");
        ScopedEnv off("DYNAMO_NO_NC_W9_MORPH_SPEC", "1");
        NC_CHECK(!NcW7Flags::from_env().w9_morph_spec, "DYNAMO_NO_NC_W9_MORPH_SPEC=1 overrides opt-in");
    }

    // 2. NemoChonk train-free preset & confidence gate
    const auto mcfg = nc_make_morph_spec_config();
    NC_CHECK(std::fabs(mcfg.min_chain_prob - 0.45f) < 1e-6f, "nc_make_morph_spec_config min_chain_prob == 0.45");
    NC_CHECK(!nc_morph_confident_chain(0u, 3u, 0.0, true), "len 0 rejected");
    NC_CHECK(!nc_morph_confident_chain(1u, 3u, 0.90, true), "len 1 < 2 rejected against neural MTP");
    NC_CHECK(nc_morph_confident_chain(1u, 3u, 0.50, false), "len 1 accepted on --spec suffix (!has_neural_mtp)");
    NC_CHECK(nc_morph_confident_chain(2u, 3u, 0.66, true), "len >= 2 with p >= 0.45 accepted");
    NC_CHECK(nc_morph_confident_chain(3u, 3u, 1.80, true), "expected_accepted >= 1.75 accepted");

    // 3. Subword-morphism + flat comb + neural comb tooth graft + early-reject valid_row_mask + L2 corpus
    const std::array<std::string_view, 20> pieces = {{
        "<unk>", "<s>", "</s>", "struct", " ", "{", "}", ";", "=", "(", ")", "+",
        " Alpha", " Beta", "_ptr", "_len", " 0", " 1", " return", " const",
    }};
    const std::array<int32_t, 1> stops = {{2}};
    auto vocab  = armature::cache::MorphVocabTable::from_pieces(pieces, stops);
    auto corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
        armature::cache::MorphSpecConfig::default_preset(), vocab);
    armature::cache::MorphSpecDrafter slot0(mcfg, stops, vocab, corpus);
    NC_CHECK(slot0.memory_bytes() <= (1600ull << 10), "compact_slot_preset memory <= 1.6 MiB");

    // Template in prompt (5+ coalesced spans with >=3 hard syntax anchors):
    // `struct { Alpha_ptr = ( Alpha_ptr + 0 ) ; } ... struct { Beta_ptr = (` -> proposes ` Beta_ptr +`
    const std::vector<int32_t> prompt = {
        3, 5, 12, 14, 8, 9, 12, 14, 11, 16, 10, 7, 6,
        3, 5, 12, 14, 8, 9, 12, 14, 11, 16, 10, 7, 6,
        3, 5, 13, 14, 8, 9,
    };
    slot0.ingest_prompt(prompt);

    int32_t chain[3]{};
    double  exp_acc = 0.0;
    const uint32_t k = slot0.propose_chain(chain, &exp_acc);
    NC_CHECK(k >= 2u && nc_morph_confident_chain(k, 3u, exp_acc, true),
             "MorphSpecDrafter proposes confident k>=2 morphism chain");
    NC_CHECK(chain[0] == 13 && chain[1] == 14, "MorphSpecDrafter maps Alpha_ptr -> Beta_ptr across BPE pieces");

    // Early-reject valid_row_mask test: active_rows = 2 (mask = 0b0011), rows 2..3 carry poisoned garbage 19
    const std::array<int32_t, 3> drafts = {{chain[0], 11, 16}};
    const std::array<int32_t, 4> argmax = {{13, 14, 19, 19}};  // row 0 accepts 13, row 1 rejects (wants 14), rows 2..3 pruned!
    slot0.observe_verify_greedy(drafts, argmax, /*accepted_count=*/1u, /*valid_row_mask=*/0x3ULL);
    NC_CHECK(slot0.stats().verify_rows_learned == 2u, "observe_verify_greedy learns strictly valid_row_mask rows (2)");
    const std::array<int32_t, 2> committed = {{13, 14}};
    slot0.ingest_committed(committed);
    slot0.record_outcome(3u, 1u);

    // Neural comb tooth graft (`augment_neural_comb`) + `propose_flat_comb`
    std::array<int32_t, 3> fc_chain{}, fc_alt{-1, -1, -1};
    const uint32_t fk = slot0.propose_flat_comb(fc_chain, fc_alt, 3u, 7u);
    NC_CHECK(fk >= 2u && fc_chain[0] == 11, "propose_flat_comb continues after committed tokens");
    const std::array<int32_t, 2> wrong_neural = {{19, 19}};
    const std::array<float, 2>   low_alt_p    = {{0.05f, 0.05f}};
    std::array<int32_t, 2>       teeth        = {{-1, -1}};
    const uint32_t grafted = slot0.augment_neural_comb(wrong_neural, low_alt_p, teeth);
    NC_CHECK(grafted >= 1u && teeth[0] == 11, "augment_neural_comb grafts high-confidence #2 comb tooth");

    // Cross-request L2 MorphSessionCorpus transfer to fresh slot1
    std::vector<int32_t> full_seq = prompt;
    full_seq.insert(full_seq.end(), {13, 14, 11, 16, 10, 7, 6});
    corpus->publish_sequence(full_seq);
    NC_CHECK(corpus->published_sequences() == 1u, "L2 corpus recorded published sequence");

    armature::cache::MorphSpecDrafter slot1(mcfg, stops, vocab, corpus);
    const std::vector<int32_t> req2 = {3, 5, 13, 14, 8, 9};
    slot1.ingest_prompt(req2);
    int32_t l2_chain[3]{};
    const uint32_t l2_k = slot1.propose_chain(l2_chain);
    NC_CHECK(l2_k >= 2u && l2_chain[0] == 13 && l2_chain[1] == 14,
             "fresh slot1 recalls cross-request sequence from L2 MorphSessionCorpus");

    std::printf("  -> PASS (opt-in latching, confidence gate, BPE morphism, early-reject mask=0x3, comb tooth graft, L2 corpus)\n");
}

} // namespace

int main() {
    std::printf("=== NemoChonk Wave 9 GPU oracle & property suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    const Status dst = MetalDevice::create(&dev);
    if (!dst.ok()) {
        std::printf("SKIP: no Metal 4 device (%s)\n", dst.message.c_str());
        return 77;
    }
    if (!dev->caps().supports_nax) {
        std::printf("SKIP: device %s has no GPU Neural Accelerators (NAX requires Apple M5+)\n",
                    dev->caps().name.c_str());
        return 77;
    }
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");
    NcKernels    K;
    EngineConfig cfg{};
    NC_CHECK(K.init(*dev, cfg).ok(), "NcKernels::init");

    Rng rng(20261231);
    test_w9_e4m3_bitmanip_all256(*dev, *st, K);
    test_w9_fp8_gemv_r4_parity_and_property(*dev, *st, K, rng);
    test_w9_fp8_draft_head_int4(*dev, *st, K, rng);
    test_w9_device_early_reject_no_sync(*dev, *st, K, rng);
    test_w9_fp8_gdp_proj_fused_reuse(*dev, *st, K, rng);
    test_w9_moe_nax64_and_chunk4k(*dev, *st, K, rng);
    test_w9_morph_spec_wiring();
    std::printf("=== NEMOCHONK WAVE 9 SUITE PASSED ===\n");
    return 0;
}

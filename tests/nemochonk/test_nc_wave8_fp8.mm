// tests/nemochonk/test_nc_wave8_fp8.mm — Wave 8 per-row FP8 E4M3 quantization, rows-exact GEMV,
// activation-sparse W2 GEMV, early-reject seed dots, and NAX GEMM (16x64 / 64x64 / reuse 128x64 /
// fused GDP) GPU oracle & randomized property tests.

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "../../src/models/nemochonk/nc_fp8.hpp"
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

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float amp) {
    std::uniform_real_distribution<float> d(-amp, amp);
    std::vector<uint16_t> v(n);
    for (auto& e : v) e = to_bf16(d(rng));
    return v;
}

std::vector<uint16_t> rand_bf16_gauss(Rng& rng, size_t n, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<uint16_t> v(n);
    for (auto& e : v) e = to_bf16(std::clamp(d(rng), -5.0f * sigma, 5.0f * sigma));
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
    std::memset(b.host_ptr, 0xFF, bytes);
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

double rel_l2_f32(const float* got, const double* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return INFINITY;
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double rel_l2_bf16(const uint16_t* got, const double* ref, size_t n) {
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

std::vector<double> fp64_fp8_matmul(const std::vector<uint16_t>& x,
                                    uint32_t rows,
                                    uint32_t x_stride,
                                    const std::vector<uint8_t>& w_fp8,
                                    const std::vector<float>& row_scale,
                                    uint32_t n,
                                    uint32_t k) {
    std::vector<double> ref(size_t(rows) * n, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t c = 0; c < k; ++c) {
                acc += from_bf16(x[size_t(r) * x_stride + c]) * double(nc_e4m3_to_f32(w_fp8[size_t(j) * k + c]));
            }
            ref[size_t(r) * n + j] = acc * double(row_scale[j]);
        }
    }
    return ref;
}

std::vector<double> fp64_bf16_matmul(const std::vector<uint16_t>& x,
                                     uint32_t rows,
                                     uint32_t x_stride,
                                     const std::vector<uint16_t>& w_bf16,
                                     uint32_t n,
                                     uint32_t k) {
    std::vector<double> ref(size_t(rows) * n, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t c = 0; c < k; ++c) {
                acc += from_bf16(x[size_t(r) * x_stride + c]) * from_bf16(w_bf16[size_t(j) * k + c]);
            }
            ref[size_t(r) * n + j] = acc;
        }
    }
    return ref;
}

// (a) Per-row FP8 E4M3 quantization/dequantization edge cases + 120-shape randomized property test
void test_fp8_quant_edge_and_property(Rng& rng) {
    std::printf("[W8 1] Per-row FP8 E4M3 quantization edge cases & 120-shape property test...\n");

    // 1. Exact round-trip of all 254 finite OCP E4M3 codes (0x7F/0xFF are NaN and never emitted).
    for (uint32_t c = 0u; c < 256u; ++c) {
        if (c == 0x7Fu || c == 0xFFu) {
            NC_CHECK(nc_e4m3_to_f32(uint8_t(c)) == 0.0f, "NaN slot safe 0.0f");
            continue;
        }
        const float v = nc_e4m3_to_f32(uint8_t(c));
        NC_CHECK(std::isfinite(v) && std::fabs(v) <= 448.0f, "finite E4M3 value in [-448, 448]");
        const uint8_t rt = nc_f32_to_e4m3_rne(v);
        if (c == 0x80u) {
            NC_CHECK(rt == 0x00u, "-0.0 canonicalizes to 0x00");
        } else {
            NC_CHECK(rt == uint8_t(c), "exact E4M3 round-trip");
        }
    }

    // 2. Exact RNE tie-to-even midpoints & saturation & non-finite sanitization
    NC_CHECK(nc_f32_to_e4m3_rne(0.0f) == 0x00u, "+0.0");
    NC_CHECK(nc_f32_to_e4m3_rne(-0.0f) == 0x00u, "-0.0");
    NC_CHECK(nc_f32_to_e4m3_rne(0x1p-10f) == 0x00u, "2^-10 ties-to-even -> 0");
    NC_CHECK(nc_f32_to_e4m3_rne(0x1.0001p-10f) == 0x01u, "> 2^-10 -> min subnormal 0x01");
    NC_CHECK(nc_f32_to_e4m3_rne(1.5f * 0x1p-9f) == 0x02u, "1.5/512 ties-to-even -> 2/512");
    NC_CHECK(nc_f32_to_e4m3_rne(2.5f * 0x1p-9f) == 0x02u, "2.5/512 ties-to-even -> 2/512");
    NC_CHECK(nc_f32_to_e4m3_rne(7.5f * 0x1p-9f) == 0x08u, "7.5/512 ties-to-even -> normal 0x08 (2^-6)");
    NC_CHECK(nc_f32_to_e4m3_rne(432.0f) == 0x7Eu, "432 ties-to-even -> 448 (0x7E)");
    NC_CHECK(nc_f32_to_e4m3_rne(448.0f) == 0x7Eu, "448 -> 0x7E");
    NC_CHECK(nc_f32_to_e4m3_rne(1e20f) == 0x7Eu, "+overflow saturates to 0x7E");
    NC_CHECK(nc_f32_to_e4m3_rne(-1e20f) == 0xFEu, "-overflow saturates to 0xFE");
    NC_CHECK(nc_f32_to_e4m3_rne(std::numeric_limits<float>::infinity()) == 0x7Eu, "+Inf -> 0x7E");
    NC_CHECK(nc_f32_to_e4m3_rne(-std::numeric_limits<float>::infinity()) == 0xFEu, "-Inf -> 0xFE");
    NC_CHECK(nc_f32_to_e4m3_rne(std::numeric_limits<float>::quiet_NaN()) == 0x00u, "NaN -> 0x00");

    // 3. Per-row edge scales: 0.0, subnormals, amax = 1e-30 .. 1e30, NaN/Inf in input
    const std::array<float, 9> amps = {0.0f, 1e-30f, 1e-20f, 1e-10f, 1e-3f, 1.0f, 1e10f, 1e20f, 1e30f};
    const uint32_t K = 64;
    std::vector<uint16_t> w_edge(amps.size() * K, 0u);
    for (size_t r = 0; r < amps.size(); ++r) {
        if (amps[r] == 0.0f) continue;
        for (uint32_t c = 0; c < K; ++c) {
            const float sign = (c & 1u) ? -1.0f : 1.0f;
            const float frac = static_cast<float>(c + 1u) / static_cast<float>(K);
            w_edge[r * K + c] = to_bf16(sign * amps[r] * frac);
        }
    }
    std::vector<uint8_t> q_edge(w_edge.size(), 0x7Fu);
    std::vector<float>   s_edge(amps.size(), std::numeric_limits<float>::quiet_NaN());
    nc_quantize_bf16_rows_to_fp8(w_edge.data(), uint32_t(amps.size()), K, q_edge.data(), s_edge.data());

    NC_CHECK(s_edge[0] == 0.0f, "zero row scale == 0.0f");
    for (uint32_t c = 0; c < K; ++c) NC_CHECK(q_edge[c] == 0x00u, "zero row bytes == 0x00");
    for (size_t r = 1; r < amps.size(); ++r) {
        NC_CHECK(std::isfinite(s_edge[r]) && s_edge[r] > 0.0f, "positive finite row scale");
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0; c < K; ++c) {
            const uint8_t code = q_edge[r * K + c];
            NC_CHECK(code != 0x7Fu && code != 0xFFu, "no NaN code emitted");
            const double dq = double(nc_e4m3_to_f32(code)) * double(s_edge[r]);
            const double rf = from_bf16(w_edge[r * K + c]);
            NC_CHECK(std::isfinite(dq), "finite dequant");
            num += (dq - rf) * (dq - rf);
            den += rf * rf;
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-300));
        NC_CHECK(rl2 < 3.5e-2, "extreme amax row rel_l2");
    }

    // 4. Property test over 120 randomized shapes (including zero rows & wide scale dynamic range)
    std::uniform_int_distribution<uint32_t> n_dist(1u, 257u);
    std::uniform_int_distribution<uint32_t> k_dist(1u, 384u);
    std::uniform_real_distribution<float>   log_amp(-25.0f, 25.0f);
    std::normal_distribution<float>         gauss(0.0f, 1.0f);
    double worst_rl2 = 0.0;

    for (int trial = 0; trial < 120; ++trial) {
        const uint32_t N = n_dist(rng);
        const uint32_t Ki = k_dist(rng);
        std::vector<uint16_t> w(size_t(N) * Ki, 0u);
        std::vector<bool>     is_zero_row(N, false);
        for (uint32_t r = 0; r < N; ++r) {
            if (r % 19u == 0u) {
                is_zero_row[r] = true;
                continue;
            }
            const float row_amp = std::pow(10.0f, log_amp(rng));
            for (uint32_t c = 0; c < Ki; ++c) {
                w[size_t(r) * Ki + c] = to_bf16(std::clamp(gauss(rng), -6.0f, 6.0f) * row_amp);
            }
        }
        std::vector<uint8_t> q(w.size(), 0x7Fu);
        std::vector<float>   sc(N, std::numeric_limits<float>::quiet_NaN());
        nc_quantize_bf16_rows_to_fp8(w.data(), N, Ki, q.data(), sc.data());

        for (uint32_t r = 0; r < N; ++r) {
            NC_CHECK(std::isfinite(sc[r]) && sc[r] >= 0.0f, "finite non-negative scale");
            if (is_zero_row[r]) {
                NC_CHECK(sc[r] == 0.0f, "zero row exact 0.0f scale");
                for (uint32_t c = 0; c < Ki; ++c) NC_CHECK(q[size_t(r) * Ki + c] == 0x00u, "zero row exact 0");
                continue;
            }
            double num = 0.0, den = 0.0;
            for (uint32_t c = 0; c < Ki; ++c) {
                const uint8_t code = q[size_t(r) * Ki + c];
                NC_CHECK(code != 0x7Fu && code != 0xFFu, "never emit E4M3 NaN");
                const double dq = double(nc_e4m3_to_f32(code)) * double(sc[r]);
                const double rf = from_bf16(w[size_t(r) * Ki + c]);
                NC_CHECK(std::isfinite(dq), "finite dequant value");
                num += (dq - rf) * (dq - rf);
                den += rf * rf;
            }
            if (den > 0.0 && Ki >= 16u) {
                worst_rl2 = std::max(worst_rl2, std::sqrt(num / den));
            }
        }
    }
    NC_CHECK(worst_rl2 < 5e-2, "120-shape property test rel_l2 bound");
    std::printf("  -> PASS (254 finite round-trips, amax 1e-30..1e30, 120 random shapes, 0 NaN/Inf, worst_rl2=%.3e)\n",
                worst_rl2);
}

// Verify GPU LUT tables (`kNcE4m3Lut` in GEMV & `kNcE4m3Bf16Lut` in NAX) match host `nc_e4m3_to_f32` for all 256 codes.
void test_gpu_e4m3_lut_exact(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K) {
    std::printf("[W8 2] GPU E4M3 LUT exactness (all 256 byte codes in GEMV & NAX)...\n");
    const uint32_t N = 256, Ki = 64, M = 16;
    std::vector<uint8_t> w_fp8(size_t(N) * Ki, 0x00u);
    std::vector<float>   sc(N, 1.0f);
    for (uint32_t c = 0; c < 256u; ++c) {
        w_fp8[size_t(c) * Ki + 0u] = uint8_t(c);
    }
    std::vector<uint16_t> x(size_t(M) * Ki, 0u);
    for (uint32_t r = 0; r < M; ++r) x[size_t(r) * Ki + 0u] = to_bf16(1.0f);

    const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);
    const auto y_gemv = poisoned(dev, uint64_t(N) * 4u);
    const auto y_nax  = poisoned(dev, uint64_t(M) * N * 4u);
    run(st, [&] {
        K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_gemv.view(), 1u, N, Ki, /*out_f32=*/true,
                     /*strict_rows_exact=*/true, /*use_nax=*/false);
        K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_nax.view(), M, N, Ki, /*out_f32=*/true,
                     /*strict_rows_exact=*/false, /*use_nax=*/true);
    });
    const auto* pg = static_cast<const float*>(y_gemv.host_ptr);
    const auto* pn = static_cast<const float*>(y_nax.host_ptr);
    for (uint32_t c = 0; c < 256u; ++c) {
        const float want = nc_e4m3_to_f32(uint8_t(c));
        NC_CHECK(pg[c] == want && std::isfinite(pg[c]), "kNcE4m3Lut exact match");
        NC_CHECK(pn[c] == want && std::isfinite(pn[c]), "kNcE4m3Bf16Lut exact match");
    }
    std::printf("  -> PASS (256/256 codes exact in GEMV & NAX)\n");
}

// (b) `nc_fp8_gemv_*`, `nc_fp8_gemv_sparse_*`, `nc_fp8_lm_head_seed_dots` oracle + 0-bit R=1..4 parity
void test_fp8_gemv_and_rows_exact(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W8 3] FP8 GEMV vs FP64 oracle, 0-bit R=1..4 rows-exact, sparse W2, seed dots...\n");
    struct Shape { uint32_t n, k, x_stride, y_stride; };
    const std::vector<Shape> shapes = {
        {128u, 256u, 256u, 128u},
        {307u, 512u, 520u, 320u},   // non-tile N, padded x_stride / y_stride
        {768u, 3072u, 3072u, 768u}, // realistic NemoChonk moe_down_proj
        {101u, 137u, 137u, 101u},   // unaligned prime K & N (fallback path)
    };

    double worst_dq_f32 = 0.0, worst_dq_bf16 = 0.0, worst_bf16_ref = 0.0, realistic_bf16_ref = 0.0;

    for (const Shape& sh : shapes) {
        const auto w_bf16 = (sh.n >= 512u && sh.k >= 1024u)
                                ? rand_bf16_gauss(rng, size_t(sh.n) * sh.k, 0.1f)
                                : rand_bf16(rng, size_t(sh.n) * sh.k, 0.25f);
        std::vector<uint8_t> w_fp8(size_t(sh.n) * sh.k);
        std::vector<float>   sc(sh.n);
        nc_quantize_bf16_rows_to_fp8(w_bf16.data(), sh.n, sh.k, w_fp8.data(), sc.data());

        // Inject an all-zero row to test zero-row handling on GPU
        sc[0] = 0.0f;
        std::fill_n(w_fp8.begin(), sh.k, uint8_t(0));

        const uint32_t Rmax = 4;
        const auto x = rand_bf16(rng, size_t(Rmax) * sh.x_stride, 1.0f);
        const auto ref_dq   = fp64_fp8_matmul(x, Rmax, sh.x_stride, w_fp8, sc, sh.n, sh.k);
        const auto ref_bf16 = fp64_bf16_matmul(x, Rmax, sh.x_stride, w_bf16, sh.n, sh.k);

        const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);

        for (bool out_f32 : {true, false}) {
            const uint32_t eb = out_f32 ? 4u : 2u;
            // Run R = 1 individually for each row 0..3 as the rows-exact reference
            std::vector<uint8_t> ref_r1(size_t(Rmax) * sh.y_stride * eb, 0u);
            for (uint32_t r = 0; r < Rmax; ++r) {
                const auto yr = poisoned(dev, uint64_t(sh.y_stride) * eb);
                run(st, [&] {
                    K.fp8_linear(st, bx.view(uint64_t(r) * sh.x_stride * 2u), bw.view(), bs.view(), yr.view(),
                                 1u, sh.n, sh.k, out_f32, /*strict_rows_exact=*/true, /*use_nax=*/false,
                                 sh.x_stride, sh.y_stride);
                });
                std::memcpy(ref_r1.data() + size_t(r) * sh.y_stride * eb, yr.host_ptr, size_t(sh.n) * eb);
            }

            // Compare R = 2, 3, 4 bit-for-bit against R = 1!
            for (uint32_t R : {2u, 3u, 4u}) {
                const auto yR = poisoned(dev, uint64_t(R) * sh.y_stride * eb);
                run(st, [&] {
                    K.fp8_linear(st, bx.view(), bw.view(), bs.view(), yR.view(),
                                 R, sh.n, sh.k, out_f32, /*strict_rows_exact=*/true, /*use_nax=*/false,
                                 sh.x_stride, sh.y_stride);
                });
                for (uint32_t r = 0; r < R; ++r) {
                    NC_CHECK(std::memcmp(static_cast<const uint8_t*>(yR.host_ptr) + size_t(r) * sh.y_stride * eb,
                                         ref_r1.data() + size_t(r) * sh.y_stride * eb,
                                         size_t(sh.n) * eb) == 0,
                             "0-bit R=1 == R=2..4 rows-exact parity");
                }
            }

            // Check accuracy vs FP64 dequantized FP8 oracle and original BF16 oracle (skip zero row 0 for BF16 ref)
            for (uint32_t r = 0; r < Rmax; ++r) {
                const uint8_t* row_ptr = ref_r1.data() + size_t(r) * sh.y_stride * eb;
                const double*  dq_row  = ref_dq.data() + size_t(r) * sh.n;
                const double*  bf_row  = ref_bf16.data() + size_t(r) * sh.n;
                if (out_f32) {
                    const auto* pf = reinterpret_cast<const float*>(row_ptr);
                    NC_CHECK(pf[0] == 0.0f, "zero row exact 0.0f output");
                    worst_dq_f32   = std::max(worst_dq_f32, rel_l2_f32(pf, dq_row, sh.n));
                    const double bf_err = rel_l2_f32(pf + 1, bf_row + 1, sh.n - 1);
                    worst_bf16_ref = std::max(worst_bf16_ref, bf_err);
                    if (sh.n >= 512u && sh.k >= 1024u) {
                        realistic_bf16_ref = std::max(realistic_bf16_ref, bf_err);
                    }
                } else {
                    const auto* pb = reinterpret_cast<const uint16_t*>(row_ptr);
                    NC_CHECK(pb[0] == 0u, "zero row exact 0 BF16 output");
                    worst_dq_bf16 = std::max(worst_dq_bf16, rel_l2_bf16(pb, dq_row, sh.n));
                }
            }

            // Check activation-sparse FP8 GEMV is 0-bit identical to dense FP8 GEMV (when aligned)
            if ((sh.k % 16u == 0u) && (sh.x_stride % 8u == 0u)) {
                std::vector<uint16_t> x_sp(x.size(), 0u);
                std::uniform_real_distribution<float> p(0.0f, 1.0f);
                for (size_t i = 0; i < x_sp.size(); ++i) {
                    x_sp[i] = (p(rng) < 0.15f) ? x[i] : uint16_t(0u);
                }
                const auto bx_sp = upload(dev, x_sp);
                for (uint32_t R : {1u, 3u, 4u}) {
                    const auto yd = poisoned(dev, uint64_t(R) * sh.y_stride * eb);
                    const auto ys = poisoned(dev, uint64_t(R) * sh.y_stride * eb);
                    run(st, [&] {
                        K.fp8_linear(st, bx_sp.view(), bw.view(), bs.view(), yd.view(),
                                     R, sh.n, sh.k, out_f32, true, false, sh.x_stride, sh.y_stride);
                        K.fp8_linear_relu2_sparse(st, bx_sp.view(), bw.view(), bs.view(), ys.view(),
                                                  R, sh.n, sh.k, out_f32, true, false, sh.x_stride, sh.y_stride,
                                                  /*sparse_override=*/1);
                    });
                    for (uint32_t r = 0; r < R; ++r) {
                        NC_CHECK(std::memcmp(static_cast<const uint8_t*>(yd.host_ptr) + size_t(r) * sh.y_stride * eb,
                                             static_cast<const uint8_t*>(ys.host_ptr) + size_t(r) * sh.y_stride * eb,
                                             size_t(sh.n) * eb) == 0,
                                 "0-bit sparse FP8 GEMV == dense FP8 GEMV");
                    }
                }
            }
        }

        // Check `nc_fp8_lm_head_seed_dots` is 0-bit identical to `nc_fp8_gemv_r4`
        const uint32_t nseeds = 32u;
        std::vector<int32_t> seeds(nseeds);
        for (uint32_t s = 0; s < nseeds; ++s) {
            if (s == nseeds - 2u) seeds[s] = -1;
            else if (s == nseeds - 1u) seeds[s] = int32_t(sh.n);
            else seeds[s] = int32_t((s * 17u) % sh.n);
        }
        const auto bseeds = upload(dev, seeds);
        const auto y_full = poisoned(dev, uint64_t(Rmax) * sh.n * 4u);
        const auto y_seed = poisoned(dev, uint64_t(Rmax) * nseeds * 4u);
        run(st, [&] {
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), y_full.view(),
                         Rmax, sh.n, sh.k, /*out_f32=*/true, true, false, sh.x_stride, sh.n);
            K.fp8_lm_head_seed_dots(st, bx.view(), bw.view(), bs.view(), bseeds.view(), y_seed.view(),
                                    Rmax, sh.n, sh.k, nseeds, sh.x_stride);
        });
        const auto* pf = static_cast<const float*>(y_full.host_ptr);
        const auto* ps = static_cast<const float*>(y_seed.host_ptr);
        for (uint32_t r = 0; r < Rmax; ++r) {
            for (uint32_t s = 0; s < nseeds; ++s) {
                const float got = ps[size_t(r) * nseeds + s];
                if (seeds[s] < 0 || uint32_t(seeds[s]) >= sh.n) {
                    NC_CHECK(std::isinf(got) && got < 0.0f, "OOB seed -> -inf");
                } else {
                    const float want = pf[size_t(r) * sh.n + uint32_t(seeds[s])];
                    NC_CHECK(std::memcmp(&got, &want, 4u) == 0, "0-bit fp8_lm_head_seed_dots == fp8_gemv");
                }
            }
        }
    }

    NC_CHECK(worst_dq_f32 < 1e-5, "FP8 GEMV F32 vs exact FP64 dequant < 1e-5");
    NC_CHECK(worst_dq_bf16 < 5e-3, "FP8 GEMV BF16 vs exact FP64 dequant < 5e-3");
    // Analytical 3-bit mantissa floating-point quantization floor: ~0.09 / sqrt(12) ~= 2.6% RMS
    // (independent of weight distribution); finite-sample max over rows stays well below 3.5e-2.
    NC_CHECK(realistic_bf16_ref < 3.0e-2, "FP8 GEMV vs random BF16 on realistic trunk shape < 3.0e-2");
    NC_CHECK(worst_bf16_ref < 3.5e-2, "FP8 GEMV vs random BF16 across all small shapes < 3.5e-2");
    std::printf("  -> PASS (dq_f32=%.3e, dq_bf16=%.3e, vs_bf16(trunk=%.3e all=%.3e), 0-bit R=1..4 & sparse & seed_dots)\n",
                worst_dq_f32, worst_dq_bf16, realistic_bf16_ref, worst_bf16_ref);
}

// (c) `nc_fp8_gemm_nax_*` (16x64 / 64x64 / reuse 128x64) + fused GDP projections vs FP64 oracle
void test_fp8_nax_gemm(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W8 4] FP8 NAX GEMM (16x64, 64x64, reuse 128x64, partial tiles, fused GDP) vs FP64...\n");
    struct Shape { uint32_t m, n, k; };
    const std::vector<Shape> shapes = {
        {8u,    73u,   96u},    // 16x64 + partial M, N, K (K % 64 != 0)
        {17u,  128u,  256u},    // 16x64 + partial M
        {32u,  193u,  320u},    // 64x64 + partial M, N
        {63u,  256u,  768u},    // 64x64 + partial M, realistic latent K=768
        {128u, 384u,  512u},    // reuse 128x64 exact
        {193u, 311u,  768u},    // reuse 128x64 + partial M, N
        {256u, 512u, 1536u},    // reuse 128x64 realistic GDP wo K=1536
        {512u, 256u, 3072u},    // reuse 128x64 realistic trunk K=3072
        {1024u, 128u, 768u},    // reuse 128x64 M=1024
        {130u,  80u,  104u},    // M>=128 with K % 64 != 0 -> routes to 64x64 general K
    };

    double worst_f32 = 0.0, worst_bf16 = 0.0;
    for (const Shape& sh : shapes) {
        const auto w_bf16 = rand_bf16(rng, size_t(sh.n) * sh.k, 0.2f);
        std::vector<uint8_t> w_fp8(size_t(sh.n) * sh.k);
        std::vector<float>   sc(sh.n);
        nc_quantize_bf16_rows_to_fp8(w_bf16.data(), sh.n, sh.k, w_fp8.data(), sc.data());

        const auto x = rand_bf16(rng, size_t(sh.m) * sh.k, 1.0f);
        const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);

        // Sample rows for FP64 oracle when M*N*K is huge (always check all boundary rows + interior)
        std::vector<uint32_t> check_rows;
        if (uint64_t(sh.m) * sh.n * sh.k <= (32ull << 20)) {
            for (uint32_t r = 0; r < sh.m; ++r) check_rows.push_back(r);
        } else {
            for (uint32_t r : {0u, 1u, 31u, 32u, 63u, 64u, 127u, 128u, sh.m / 2u, sh.m - 2u, sh.m - 1u}) {
                if (r < sh.m) check_rows.push_back(r);
            }
            std::sort(check_rows.begin(), check_rows.end());
            check_rows.erase(std::unique(check_rows.begin(), check_rows.end()), check_rows.end());
        }

        for (bool out_f32 : {true, false}) {
            const uint32_t eb = out_f32 ? 4u : 2u;
            const auto by = poisoned(dev, uint64_t(sh.m) * sh.n * eb);
            run(st, [&] {
                K.fp8_linear(st, bx.view(), bw.view(), bs.view(), by.view(),
                             sh.m, sh.n, sh.k, out_f32, /*strict_rows_exact=*/false, /*use_nax=*/true);
            });

            // Every single output element must be finite (also catches unwritten poisoned NaNs!).
            if (out_f32) {
                const auto* py = static_cast<const float*>(by.host_ptr);
                for (size_t i = 0; i < size_t(sh.m) * sh.n; ++i) NC_CHECK(std::isfinite(py[i]), "NAX F32 finite");
            } else {
                const auto* py = static_cast<const uint16_t*>(by.host_ptr);
                for (size_t i = 0; i < size_t(sh.m) * sh.n; ++i) {
                    NC_CHECK(std::isfinite(nc_bf16_to_f32(py[i])), "NAX BF16 finite");
                }
            }

            std::vector<double> ref_sub(check_rows.size() * sh.n, 0.0);
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const uint32_t r = check_rows[ri];
                for (uint32_t j = 0; j < sh.n; ++j) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < sh.k; ++c) {
                        acc += from_bf16(x[size_t(r) * sh.k + c]) * double(nc_e4m3_to_f32(w_fp8[size_t(j) * sh.k + c]));
                    }
                    ref_sub[ri * sh.n + j] = acc * double(sc[j]);
                }
            }
            if (out_f32) {
                const auto* py = static_cast<const float*>(by.host_ptr);
                std::vector<float> got_sub(check_rows.size() * sh.n);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    std::memcpy(&got_sub[ri * sh.n], &py[size_t(check_rows[ri]) * sh.n], sh.n * sizeof(float));
                }
                worst_f32 = std::max(worst_f32, rel_l2_f32(got_sub.data(), ref_sub.data(), got_sub.size()));
            } else {
                const auto* py = static_cast<const uint16_t*>(by.host_ptr);
                std::vector<uint16_t> got_sub(check_rows.size() * sh.n);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    std::memcpy(&got_sub[ri * sh.n], &py[size_t(check_rows[ri]) * sh.n], sh.n * sizeof(uint16_t));
                }
                worst_bf16 = std::max(worst_bf16, rel_l2_bf16(got_sub.data(), ref_sub.data(), got_sub.size()));
            }
        }
    }
    NC_CHECK(worst_f32 < 5e-3, "FP8 NAX F32 rel_l2 < 5e-3");
    NC_CHECK(worst_bf16 < 5e-3, "FP8 NAX BF16 rel_l2 < 5e-3");

    // Extreme row_scale dynamic range in NAX (1e-30 and 1e30): proves epilogue scaling never overflows/underflows BF16
    {
        const uint32_t M = 128, N = 64, Ki = 64;
        std::vector<uint8_t> w_fp8(size_t(N) * Ki, 0x38u);  // 0x38 = +1.0f in E4M3
        std::vector<float>   sc(N, 1.0f);
        for (uint32_t j = 0; j < N; ++j) {
            sc[j] = (j & 1u) ? 1e30f : 1e-30f;
        }
        std::vector<uint16_t> x(size_t(M) * Ki, to_bf16(1.0f));
        const auto bx = upload(dev, x), bw = upload(dev, w_fp8), bs = upload(dev, sc);
        const auto by = poisoned(dev, uint64_t(M) * N * 4u);
        run(st, [&] {
            K.fp8_linear(st, bx.view(), bw.view(), bs.view(), by.view(), M, N, Ki, /*out_f32=*/true,
                         /*strict_rows_exact=*/false, /*use_nax=*/true);
        });
        const auto* py = static_cast<const float*>(by.host_ptr);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < N; ++j) {
                const float want = float(Ki) * sc[j];
                const float got  = py[size_t(m) * N + j];
                NC_CHECK(std::isfinite(got) && std::fabs(got - want) <= 1e-5f * want,
                         "extreme row_scale 1e-30 / 1e30 exact in NAX");
            }
        }
    }

    // Fused 4-projection FP8 GDP NAX vs 4 separate FP8 GEMMs + pack_qkv_bf16
    {
        const uint32_t D = 256;
        const std::array<uint32_t, 4> n = {256u, 768u, 384u, 192u};
        std::array<MetalBuffer, 4> bw, bs;
        std::array<BufferView, 4>  wv, sv;
        for (size_t i = 0; i < 4; ++i) {
            const auto wb = rand_bf16(rng, size_t(n[i]) * D, 0.2f);
            std::vector<uint8_t> wf(wb.size());
            std::vector<float>   sf(n[i]);
            nc_quantize_bf16_rows_to_fp8(wb.data(), n[i], D, wf.data(), sf.data());
            bw[i] = upload(dev, wf);
            bs[i] = upload(dev, sf);
            wv[i] = bw[i].view();
            sv[i] = bs[i].view();
        }
        const uint32_t C = n[0] + n[1] + n[2];
        for (uint32_t T : {8u, 16u, 32u, 64u, 100u}) {
            const auto x = upload(dev, rand_bf16(rng, size_t(T) * D, 1.0f));
            std::array<MetalBuffer, 4> sep;
            for (size_t i = 0; i < 4; ++i) sep[i] = poisoned(dev, uint64_t(T) * n[i] * 2u);
            const auto ref_qkv = poisoned(dev, uint64_t(T) * C * 2u);
            const auto got_qkv = poisoned(dev, uint64_t(T) * C * 2u);
            const auto got_g   = poisoned(dev, uint64_t(T) * n[3] * 2u);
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
                     "0-bit fused FP8 GDP q|k|v");
            NC_CHECK(std::memcmp(got_g.host_ptr, sep[3].host_ptr, size_t(T) * n[3] * 2u) == 0,
                     "0-bit fused FP8 GDP gate");
        }
    }
    std::printf("  -> PASS (NAX f32=%.3e, bf16=%.3e, 0-bit fused FP8 GDP T=8..100)\n", worst_f32, worst_bf16);
}

} // namespace

int main() {
    std::printf("=== NemoChonk Wave 8 FP8 GPU oracle & property suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");
    NcKernels    K;
    EngineConfig cfg{};
    NC_CHECK(K.init(*dev, cfg).ok(), "NcKernels::init");

    Rng rng(20261230);
    test_fp8_quant_edge_and_property(rng);
    test_gpu_e4m3_lut_exact(*dev, *st, K);
    test_fp8_gemv_and_rows_exact(*dev, *st, K, rng);
    test_fp8_nax_gemm(*dev, *st, K, rng);
    std::printf("=== NEMOCHONK WAVE 8 FP8 SUITE PASSED ===\n");
    return 0;
}

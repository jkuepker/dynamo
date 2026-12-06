// tests/qwen4/test_qwen4_kernels.mm — Qwen4 G0 per-kernel unit oracle suite (M2.2).
//
// Independent CPU FP64 / FP32 reference oracles written directly from
// docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7 and the §10.1 G0 table, plus bitwise rows-exact
// checks (R = 1..8, contract §0.4 / AGENTS.md §4).
//
// Harness rules (guards against vacuous passes):
//   * every GPU output is pre-filled with a NaN sentinel and checked for surviving sentinels;
//   * every bitwise rows-exact check is paired with an oracle-tolerance check on the same output;
//   * the rows-exact reference is R sequential 1-row calls with state committed between them.
//
// Exit code: 0 = all pass, 1 = failure, 77 = no Metal 4 device.

#import <Foundation/Foundation.h>

#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

// =========================================================================================================
// Reporting
// =========================================================================================================
int g_checks = 0;
int g_failures = 0;
int g_skips = 0;

void report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

[[maybe_unused]] void skip(const char* fmt, ...) {
    ++g_skips;
    std::printf("  [SKIP] ");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

#define REQUIRE_OK(expr)                                                                       \
    do {                                                                                       \
        const ::dynamo::Status _st = (expr);                                                   \
        if (!_st.ok()) {                                                                       \
            report(false, "%s:%d: %s -> %s", __FILE__, __LINE__, #expr, _st.message.c_str());  \
            return;                                                                            \
        }                                                                                      \
    } while (0)

// =========================================================================================================
// BF16 / E4M3 / float helpers (CPU twins of qw4_common.h)
// =========================================================================================================
inline float bf2f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float rA(float f) { return bf2f(f2bf(f)); }
[[maybe_unused]] inline double rAd(double d) { return double(rA(float(d))); }

[[maybe_unused]] inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// BF16 ULP distance (sign-magnitude ordered).
[[maybe_unused]] inline int bf16_ulp(uint16_t a, uint16_t b) {
    auto ord = [](uint16_t v) { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

[[maybe_unused]] double e4m3_to_double(uint8_t v) {
    const int s = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 7;
    if (e == 15 && m == 7) return std::nan("");
    double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -mag : mag;
}

[[maybe_unused]] inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
[[maybe_unused]] inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// =========================================================================================================
// Tolerance checks (contract §10.1: rel_l2 <= tol.rel_l2 AND max_abs <= tol.max_abs * max(1, max|ref|))
// =========================================================================================================
struct Tol {
    double max_abs;
    double rel_l2;
};

bool check_tol(const char* what, const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    double max_ref = 0.0, max_err = 0.0, num = 0.0, den = 0.0;
    size_t n_nan = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++n_nan;
        const double e = got[i] - ref[i];
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        max_err = std::max(max_err, std::fabs(e));
        num += e * e;
        den += ref[i] * ref[i];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    const double lim = tol.max_abs * std::max(1.0, max_ref);
    const bool ok = n_nan == 0 && max_err <= lim && rel <= tol.rel_l2;
    report(ok, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim %.1e) nonfinite=%zu", what, ref.size(),
           max_err, lim, rel, tol.rel_l2, n_nan);
    return ok;
}

std::vector<double> bf16_to_d(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf2f(p[i]);
    return v;
}

// =========================================================================================================
// GPU context & buffers
// =========================================================================================================
struct Gpu {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> stream;
    Qwen4Kernels k;
    std::string metallib;
};

Gpu* g_gpu = nullptr;

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return mb.view(off, len); }
    uint64_t bytes() const { return mb.size; }
};

Buf make_buf(uint64_t bytes) {
    Buf b;
    const Status st = g_gpu->dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(std::max<uint64_t>(bytes, 16)));
    return b;
}

template <typename T> Buf make_buf_from(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    std::memcpy(b.mb.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

// NaN sentinel fill (BF16 0xFFFF / F32 0xFFFFFFFF).
void fill_sentinel(const Buf& b) { std::memset(b.mb.host_ptr, 0xFF, size_t(b.mb.size)); }

size_t count_sentinel_u16(const uint16_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFu);
    return c;
}

[[maybe_unused]] size_t count_sentinel_u32(const uint32_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFFFFFu);
    return c;
}

// Run `enc` inside one frame and wait for completion.
template <typename F> Status run_frame(F&& enc) {
    MetalCommandStream& s = *g_gpu->stream;
    Status st = s.begin_frame();
    if (!st.ok()) return st;
    Status est = enc(s);
    uint64_t v = 0;
    st = s.commit(&v);
    if (!st.ok()) return st;
    st = s.wait_event(v);
    if (!st.ok()) return st;
    return est;
}

// =========================================================================================================
// Random data
// =========================================================================================================
std::mt19937_64 g_rng(0x5157454E34ULL);

float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(urand(lo, hi));
    return v;
}

// =========================================================================================================
// 1. qw4_bf16_gemv
// =========================================================================================================
void test_bf16_gemv() {
    std::printf("\n== qw4_bf16_gemv (dense BF16, R = 1..8) ==\n");
    const uint32_t shapes[][2] = {{1000, 2048}, {256, 8192}, {8, 512}};
    for (auto& sh : shapes) {
        const uint32_t N = sh[0], K = sh[1], R = 8;
        const float ws = 1.0f / std::sqrt(float(K));
        auto w = rand_bf16(size_t(N) * K, -ws * 1.7f, ws * 1.7f);
        auto x = rand_bf16(size_t(R) * K, -2.0f, 2.0f);
        Buf bw = make_buf_from(w), bx = make_buf_from(x);
        Buf y8 = make_buf(size_t(R) * N * 2), yf = make_buf(size_t(R) * N * 4);
        fill_sentinel(y8);
        fill_sentinel(yf);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.y = y8.view(); a.rows = R; a.n = N; a.k = K;
            Status st = g_gpu->k.bf16_gemv(s, a);
            if (!st.ok()) return st;
            a.y = yf.view(); a.out_f32 = true;
            return g_gpu->k.bf16_gemv(s, a);
        }));
        std::vector<double> ref(size_t(R) * N);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += double(bf2f(w[size_t(n) * K + k])) * bf2f(x[size_t(r) * K + k]);
                ref[size_t(r) * N + n] = acc;
            }
        char name[128];
        const uint16_t* yb = y8.as<uint16_t>();
        report(count_sentinel_u16(yb, size_t(R) * N) == 0, "N=%u K=%u: no surviving sentinel (BF16 out)", N, K);
        std::snprintf(name, sizeof name, "N=%u K=%u BF16 out vs FP64", N, K);
        check_tol(name, bf16_to_d(yb, size_t(R) * N), ref, Tol{8e-3, 4e-3});
        std::vector<double> gf(size_t(R) * N);
        for (size_t i = 0; i < gf.size(); ++i) gf[i] = yf.as<float>()[i];
        std::snprintf(name, sizeof name, "N=%u K=%u F32 out vs FP64", N, K);
        check_tol(name, gf, ref, Tol{1e-5, 1e-5});
        // BF16 output must be exactly rA(F32 output) (single rounding point).
        size_t mism = 0;
        for (size_t i = 0; i < gf.size(); ++i) mism += (yb[i] != f2bf(yf.as<float>()[i]));
        report(mism == 0, "N=%u K=%u: BF16 out == rA(F32 out) bitwise (%zu mismatches)", N, K, mism);

        // Rows-exact: row r of every R-row call == the 1-row call on row r.
        std::vector<Buf> one(R);
        for (uint32_t r = 0; r < R; ++r) {
            one[r] = make_buf(size_t(N) * 2);
            fill_sentinel(one[r]);
        }
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t r = 0; r < R; ++r) {
                Bf16GemvArgs a;
                a.x = bx.at(uint64_t(r) * K * 2, uint64_t(K) * 2); a.w = bw.view(); a.y = one[r].view();
                a.rows = 1; a.n = N; a.k = K;
                Status st = g_gpu->k.bf16_gemv(s, a);
                if (!st.ok()) return st;
            }
            return Status::Ok();
        }));
        size_t bad_rows = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf yr = make_buf(size_t(RR) * N * 2);
            fill_sentinel(yr);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.y = yr.view(); a.rows = RR; a.n = N; a.k = K;
                return g_gpu->k.bf16_gemv(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r)
                if (std::memcmp(yr.as<uint16_t>() + size_t(r) * N, one[r].as<uint16_t>(), size_t(N) * 2) != 0)
                    ++bad_rows;
        }
        report(bad_rows == 0, "N=%u K=%u: rows-exact R=1..8 vs 1-row calls (0-bit diff; %zu bad rows)", N, K,
               bad_rows);
    }
}

} // namespace

// =========================================================================================================
// main
// =========================================================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("=== dynamo Qwen4 G0 kernel oracle suite (tests/qwen4/test_qwen4_kernels) ===\n");
        static Gpu gpu;
        g_gpu = &gpu;
        Status st = MetalDevice::create(&gpu.dev);
        if (!st.ok()) {
            std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
            return 77;
        }
        st = load_qwen4_metallib(*gpu.dev, EngineConfig{}, &gpu.metallib);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Device: %s | metallib: %s\n", gpu.dev->caps().name.c_str(), gpu.metallib.c_str());
        st = MetalCommandStream::create(*gpu.dev, kMaxArgTableSlots, &gpu.stream);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: MetalCommandStream::create: %s\n", st.message.c_str());
            return 1;
        }
        st = gpu.k.init(*gpu.dev);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Qwen4Kernels: %zu pipelines resolved\n", kKernelNames.size());

        const char* only = (argc > 1) ? argv[1] : nullptr;
        struct T {
            const char* name;
            void (*fn)();
        };
        const T tests[] = {
            {"gemv", test_bf16_gemv},
        };
        for (const T& t : tests) {
            if (only != nullptr && std::strcmp(only, t.name) != 0) continue;
            t.fn();
        }

        std::printf("\n=== G0 summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        gpu.stream.reset();
        gpu.dev.reset();
        return g_failures == 0 ? 0 : 1;
    }
}

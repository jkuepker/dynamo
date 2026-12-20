// tests/qwen4/test_qwen4_kernels.mm — Qwen4 G0 per-kernel unit oracle suite (M2.2).
//
// Independent CPU FP64 / FP32 reference oracles written directly from
// docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7 and the §10.1 G0 table, plus bitwise rows-exact
// checks (R = 1..8, contract §0.4 / AGENTS.md §4).
//
// Harness rules (guards against vacuous passes):
//   * GPU outputs are pre-filled with a NaN sentinel (0xFF bytes) and checked for surviving sentinels;
//   * every bitwise rows-exact check is paired with an oracle-tolerance check on the same output;
//   * the rows-exact reference for stateful kernels is R sequential 1-row calls with state committed
//     between them (GDN state / conv rings / PLE ring / QSA tail), never R independent calls;
//   * "twin" checks (CPU FP32 re-implementations with the GPU reduction order) report exact-match counts
//     honestly: transcendentals (rsqrt / exp / sin / cos) are only required to agree within 1 BF16 ULP.
//
// Usage: test_qwen4_kernels [test-name]      Exit code: 0 = all pass, 1 = failure, 77 = no Metal 4 device.

#import <Foundation/Foundation.h>

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "kernels/dq_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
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

bool report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void skip(const char* fmt, ...) {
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

#define TRY_ST(expr)                        \
    do {                                    \
        const ::dynamo::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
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
inline double rAd(double d) { return double(rA(float(d))); }

// BF16 ULP distance (sign-magnitude ordered; NaN vs NaN = 0, NaN vs number = huge).
inline int bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7FFFu) > 0x7F80u, nb = (b & 0x7FFFu) > 0x7F80u;
    if (na || nb) return (na && nb) ? 0 : 1 << 20;
    auto ord = [](uint16_t v) { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

double e4m3_to_double(uint8_t v) {
    const int s = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 7;
    if (e == 15 && m == 7) return std::nan("");
    double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -mag : mag;
}

inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// FP32 twins that mirror the GPU op sequence (each op rounded to float).
inline float sigmoid_f(float x) {
    const float e = float(std::exp(-double(x)));
    const float d = 1.0f + e;
    return 1.0f / d;
}

// Emulates qw4_simd_sum: xor butterfly 16, 8, 4, 2, 1 (lane 0 result).
float tree32(const float* v) {
    float a[32], b[32];
    std::memcpy(a, v, sizeof a);
    for (int off = 16; off > 0; off >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ off];
        std::memcpy(a, b, sizeof a);
    }
    return a[0];
}

// =========================================================================================================
// Tolerance / bitwise checks (contract §10.1: rel_l2 <= tol.rel_l2 AND max_abs <= tol.max_abs * max(1, max|ref|))
// =========================================================================================================
struct Tol {
    double max_abs;
    double rel_l2;
};

struct TolResult {
    double max_err = 0, lim = 0, rel = 0;
    size_t nonfinite = 0;
    bool ok = false;
};

TolResult measure_tol(const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    TolResult t;
    double max_ref = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++t.nonfinite;
        const double e = got[i] - ref[i];
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        t.max_err = std::max(t.max_err, std::fabs(e));
        num += e * e;
        den += ref[i] * ref[i];
    }
    t.rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    t.lim = tol.max_abs * std::max(1.0, max_ref);
    t.ok = t.nonfinite == 0 && t.max_err <= t.lim && t.rel <= tol.rel_l2;
    return t;
}

bool check_tol(const char* what, const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    const TolResult t = measure_tol(got, ref, tol);
    return report(t.ok, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim %.1e) nonfinite=%zu", what, ref.size(),
                  t.max_err, t.lim, t.rel, tol.rel_l2, t.nonfinite);
}

std::vector<double> bf16_to_d(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf2f(p[i]);
    return v;
}

std::vector<double> f32_to_d(const float* p, size_t n) {
    return std::vector<double>(p, p + n);
}

struct BitCmp {
    size_t mism = 0;
    int max_ulp = 0;
};

BitCmp cmp_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    BitCmp c;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            ++c.mism;
            c.max_ulp = std::max(c.max_ulp, bf16_ulp(a[i], b[i]));
        }
    }
    return c;
}

// Twin check: <= max_ulp everywhere and at least min_exact of the elements bit-exact.
bool check_twin(const char* what, const uint16_t* gpu, const uint16_t* twin, size_t n, int max_ulp,
                double min_exact) {
    const BitCmp c = cmp_bf16(gpu, twin, n);
    const double exact = n ? double(n - c.mism) / double(n) : 1.0;
    return report(c.max_ulp <= max_ulp && exact >= min_exact,
                  "%s: %zu/%zu bit-exact (%.4f%%), max %d BF16 ULP (allowed %d ULP, >= %.2f%% exact)", what,
                  n - c.mism, n, 100.0 * exact, c.max_ulp, max_ulp, 100.0 * min_exact);
}

bool same_bytes(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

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
    BufferView from(uint64_t off) const { return mb.view(off); }
    uint64_t bytes() const { return mb.size; }
};

Buf make_buf(uint64_t bytes) {
    Buf b;
    const uint64_t n = std::max<uint64_t>(bytes, 16);
    const Status st = g_gpu->dev->alloc_shared(n, 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(n));
    return b;
}

template <typename T> Buf make_buf_from(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    std::memcpy(b.mb.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

template <typename T> void upload(const Buf& b, const std::vector<T>& v) {
    std::memcpy(b.mb.host_ptr, v.data(), v.size() * sizeof(T));
}

template <typename T> std::vector<T> download(const Buf& b, size_t n) {
    std::vector<T> v(n);
    std::memcpy(v.data(), b.mb.host_ptr, n * sizeof(T));
    return v;
}

void fill_sentinel(const Buf& b) { std::memset(b.mb.host_ptr, 0xFF, size_t(b.mb.size)); }

size_t count_sentinel_u16(const uint16_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFu);
    return c;
}

size_t count_sentinel_u32(const uint32_t* p, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += (p[i] == 0xFFFFFFFFu);
    return c;
}

// Run `enc` inside one frame and wait for completion.
template <typename F> Status run_frame(F&& enc) {
    MetalCommandStream& s = *g_gpu->stream;
    TRY_ST(s.begin_frame());
    const Status est = enc(s);
    uint64_t v = 0;
    TRY_ST(s.commit(&v));
    TRY_ST(s.wait_event(v));
    return est;
}

inline void bar(MetalCommandStream& s) { s.stage_barrier(StageBarrier::DispatchToDispatch); }

Qwen4Kernels& K() { return g_gpu->k; }

// Scoped M2 / M3 path selection (ABBA + tests that inspect M2-only intermediates).
struct OptsGuard {
    Qwen4KernelOpts saved;
    explicit OptsGuard(const Qwen4KernelOpts& o) : saved(K().opts()) { K().set_opts(o); }
    ~OptsGuard() { K().set_opts(saved); }
    OptsGuard(const OptsGuard&) = delete;
    OptsGuard& operator=(const OptsGuard&) = delete;
};

// Every M5 switch off (= all DYNAMO_NO_QW4_M5_*=1): the exact M4 dispatch sequences.
void clear_m5(Qwen4KernelOpts& o) {
    o.m5_gemv_2d = o.m5_batch_screen = o.m5_q4_draft = o.m5_fuse_norm_rope = o.m5_replay_all = false;
    o.p6k_decode_fuse = false; // M2 / M3 / M4 baselines never take the Phase K or Phase P routes
    o.p6p_attn_decode = false;
}

Qwen4KernelOpts m2_opts() {
    Qwen4KernelOpts o;
    o.roofline_gemv = o.roofline_moe = o.parallel_qsa = o.split_kv = o.head_screen = false;
    o.m4_small_n = o.m4_moe_2d = o.m4_hc_fuse = false;
    clear_m5(o);
    return o;
}

// Exact M3 paths (every M4 / M5 switch off): the M3 tests / ABBA baselines stay M3 whatever the newer defaults are.
Qwen4KernelOpts m3_opts() {
    Qwen4KernelOpts o;
    o.m4_small_n = o.m4_moe_2d = o.m4_hc_fuse = false;
    clear_m5(o);
    return o;
}

// Exact M4 paths (every M4 switch on, every M5 switch off).
Qwen4KernelOpts m4_opts() {
    Qwen4KernelOpts o;
    clear_m5(o);
    return o;
}

// M5 paths (every switch on), with the batched HeadScreen forced for every R = 1..16 so its kernels are exercised
// (and ABBA'd) at every row count; m5_default_opts() keeps the production R routing.
Qwen4KernelOpts m5_opts() {
    Qwen4KernelOpts o;
    o.m5_batch_screen_lo = 1;
    o.m5_batch_screen_hi = QW4_MAX_BATCH;
    return o;
}
Qwen4KernelOpts m5_default_opts() { return Qwen4KernelOpts{}; }

// =========================================================================================================
// Random data
// =========================================================================================================
std::mt19937_64 g_rng(0x5157454E34ULL);

float urand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

int irand(int lo, int hi) {
    std::uniform_int_distribution<int> d(lo, hi);
    return d(g_rng);
}

std::vector<uint16_t> rand_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(urand(lo, hi));
    return v;
}

std::vector<float> rand_f32(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = urand(lo, hi);
    return v;
}

// Finite E4M3 code with exponent field <= emax (emax <= 14 never produces the 0x7F / 0xFF NaN codes).
uint8_t rand_e4m3(int emax) {
    return uint8_t((irand(0, 1) << 7) | (irand(0, emax) << 3) | irand(0, 7));
}

std::vector<float> host_inv_freq() {
    std::vector<float> f(32);
    rope_inv_freq_fp32(kRopeTheta, f.data());
    return f;
}

// =========================================================================================================
// 1. qw4_bf16_gemv
// =========================================================================================================
void test_bf16_gemv() {
    std::printf("\n== qw4_bf16_gemv (dense BF16, R = 1..8) ==\n");
    const uint32_t shapes[][2] = {{1000, 2048}, {256, 8192}, {8, 512}};
    for (auto& sh : shapes) {
        const uint32_t N = sh[0], Kd = sh[1], R = 8;
        const float ws = 1.7f / std::sqrt(float(Kd));
        auto w = rand_bf16(size_t(N) * Kd, -ws, ws);
        auto x = rand_bf16(size_t(R) * Kd, -2.0f, 2.0f);
        Buf bw = make_buf_from(w), bx = make_buf_from(x);
        Buf y8 = make_buf(size_t(R) * N * 2), yf = make_buf(size_t(R) * N * 4);
        fill_sentinel(y8);
        fill_sentinel(yf);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.y = y8.view(); a.rows = R; a.n = N; a.k = Kd;
            TRY_ST(K().bf16_gemv(s, a));
            a.y = yf.view(); a.out_f32 = true;
            return K().bf16_gemv(s, a);
        }));
        std::vector<double> ref(size_t(R) * N);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < Kd; ++k) acc += double(bf2f(w[size_t(n) * Kd + k])) * bf2f(x[size_t(r) * Kd + k]);
                ref[size_t(r) * N + n] = acc;
            }
        char name[160];
        const uint16_t* yb = y8.as<uint16_t>();
        report(count_sentinel_u16(yb, size_t(R) * N) == 0 && count_sentinel_u32(yf.as<uint32_t>(), size_t(R) * N) == 0,
               "N=%u K=%u: no surviving sentinel", N, Kd);
        std::snprintf(name, sizeof name, "N=%u K=%u BF16 out vs FP64", N, Kd);
        check_tol(name, bf16_to_d(yb, size_t(R) * N), ref, Tol{8e-3, 4e-3});
        std::snprintf(name, sizeof name, "N=%u K=%u F32 out vs FP64", N, Kd);
        check_tol(name, f32_to_d(yf.as<float>(), size_t(R) * N), ref, Tol{1e-5, 1e-5});
        size_t mism = 0;
        for (size_t i = 0; i < size_t(R) * N; ++i) mism += (yb[i] != f2bf(yf.as<float>()[i]));
        report(mism == 0, "N=%u K=%u: BF16 out == rA(F32 out) bitwise (single rounding; %zu mismatches)", N, Kd, mism);

        std::vector<Buf> one(R);
        for (uint32_t r = 0; r < R; ++r) {
            one[r] = make_buf(size_t(N) * 2);
            fill_sentinel(one[r]);
        }
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t r = 0; r < R; ++r) {
                Bf16GemvArgs a;
                a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view(); a.y = one[r].view();
                a.rows = 1; a.n = N; a.k = Kd;
                TRY_ST(K().bf16_gemv(s, a));
            }
            return Status::Ok();
        }));
        size_t bad_rows = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf yr = make_buf(size_t(RR) * N * 2);
            fill_sentinel(yr);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.y = yr.view(); a.rows = RR; a.n = N; a.k = Kd;
                return K().bf16_gemv(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r)
                if (!same_bytes(yr.as<uint16_t>() + size_t(r) * N, one[r].as<uint16_t>(), size_t(N) * 2)) ++bad_rows;
        }
        report(bad_rows == 0, "N=%u K=%u: rows-exact R=1..8 vs 1-row calls (0-bit diff; %zu bad rows)", N, Kd, bad_rows);
    }
}

// =========================================================================================================
// 2. FP8_Block128 + MoE
// =========================================================================================================
void test_e4m3_decode() {
    std::printf("\n== E4M3 exact decode (all 256 codes, via qw4_ple_gather scale = 1) ==\n");
    std::vector<uint8_t> table(256);
    for (int c = 0; c < 256; ++c) table[size_t(c)] = uint8_t(c);
    std::vector<uint32_t> ids = {0, 1};
    Buf bt = make_buf_from(table), bi = make_buf_from(ids), be = make_buf(256 * 2);
    fill_sentinel(be);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        PleGatherArgs a;
        a.table = bt.view(); a.row_ids = bi.view(); a.e = be.view(); a.rows = 1; a.n_heads = 2; a.head_dim = 128;
        a.scale = 1.0f;
        return K().ple_gather(s, a);
    }));
    const uint16_t* e = be.as<uint16_t>();
    size_t finite = 0, bad = 0, nan_ok = 0;
    for (int c = 0; c < 256; ++c) {
        const double ref = e4m3_to_double(uint8_t(c));
        if (std::isnan(ref)) {
            nan_ok += std::isnan(bf2f(e[c])) ? 1 : 0;
            continue;
        }
        ++finite;
        if (double(bf2f(e[c])) != ref || e[c] != f2bf(float(ref))) ++bad;
    }
    report(finite == 254 && bad == 0, "254 finite codes decode exactly (%zu finite, %zu mismatches)", finite, bad);
    report(nan_ok == 2, "0x7F / 0xFF decode to NaN (%zu/2)", nan_ok);
    report(e[0x00] == 0x0000 && e[0x80] == 0x8000 && bf2f(e[0x01]) == std::ldexp(1.0f, -9) &&
               bf2f(e[0x08]) == std::ldexp(1.0f, -6) && bf2f(e[0x7E]) == 448.0f && bf2f(e[0xFE]) == -448.0f,
           "edge codes: +0, -0, min subnormal 2^-9, min normal 2^-6, max normal +-448");
}

void test_fp8b128_gemv() {
    std::printf("\n== qw4_fp8b128_gemv (128x128 block scales, block-split K loop, R = 1..8) ==\n");
    const uint32_t N = 256, Kd = 384, R = 8; // 2 x 3 scale blocks: crosses the 128 / 256 boundaries
    std::vector<uint8_t> w(size_t(N) * Kd);
    for (auto& c : w) c = rand_e4m3(9);
    std::vector<float> sc((N / 128) * (Kd / 128));
    for (auto& v : sc) v = std::ldexp(urand(0.5f, 1.0f), irand(-9, -3)); // 2^-9 .. 2^-3: very different per block
    auto x = rand_bf16(size_t(R) * Kd, -1.0f, 1.0f);
    Buf bw = make_buf_from(w), bs = make_buf_from(sc), bx = make_buf_from(x);
    Buf y = make_buf(size_t(R) * N * 2), yf = make_buf(size_t(R) * N * 4);
    fill_sentinel(y);
    fill_sentinel(yf);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        Fp8GemvArgs a;
        a.x = bx.view(); a.w = bw.view(); a.scale = bs.view(); a.y = y.view(); a.rows = R; a.n = N; a.k = Kd;
        TRY_ST(K().fp8b128_gemv(s, a));
        a.y = yf.view(); a.out_f32 = true;
        return K().fp8b128_gemv(s, a);
    }));
    std::vector<double> ref(size_t(R) * N), wrong(size_t(R) * N);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0, accw = 0.0;
            for (uint32_t kb = 0; kb < Kd / 128; ++kb) {
                double part = 0.0;
                for (uint32_t k = kb * 128; k < kb * 128 + 128; ++k)
                    part += e4m3_to_double(w[size_t(n) * Kd + k]) * bf2f(x[size_t(r) * Kd + k]);
                acc += part * sc[(n / 128) * (Kd / 128) + kb];
                accw += part * sc[size_t(kb % (N / 128)) * (Kd / 128) + (n / 128) % (Kd / 128)];
            }
            ref[size_t(r) * N + n] = acc;
            wrong[size_t(r) * N + n] = accw;
        }
    report(count_sentinel_u16(y.as<uint16_t>(), size_t(R) * N) == 0, "no surviving sentinel");
    check_tol("W8A16 BF16 out vs FP64 dequant oracle", bf16_to_d(y.as<uint16_t>(), size_t(R) * N), ref, Tol{1.5e-2, 2e-3});
    check_tol("W8A16 F32 out vs FP64 dequant oracle", f32_to_d(yf.as<float>(), size_t(R) * N), ref, Tol{1e-5, 1e-5});
    const TolResult tw = measure_tol(f32_to_d(yf.as<float>(), size_t(R) * N), wrong, Tol{1.5e-2, 2e-3});
    report(!tw.ok, "discriminates a mis-indexed scale block (rel_l2 vs wrong-block oracle = %.3e)", tw.rel);
    size_t bad_rows = 0;
    std::vector<std::vector<uint16_t>> one(R);
    for (uint32_t r = 0; r < R; ++r) {
        Buf y1 = make_buf(size_t(N) * 2);
        fill_sentinel(y1);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Fp8GemvArgs a;
            a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view(); a.scale = bs.view(); a.y = y1.view();
            a.rows = 1; a.n = N; a.k = Kd;
            return K().fp8b128_gemv(s, a);
        }));
        one[r] = download<uint16_t>(y1, N);
    }
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf yr = make_buf(size_t(RR) * N * 2);
        fill_sentinel(yr);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Fp8GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.scale = bs.view(); a.y = yr.view(); a.rows = RR; a.n = N; a.k = Kd;
            return K().fp8b128_gemv(s, a);
        }));
        for (uint32_t r = 0; r < RR; ++r)
            if (!same_bytes(yr.as<uint16_t>() + size_t(r) * N, one[r].data(), size_t(N) * 2)) ++bad_rows;
    }
    report(bad_rows == 0, "rows-exact R=1..8 vs 1-row calls (0-bit diff; %zu bad rows)", bad_rows);
}

// CPU router oracle on BF16 logits: (ids by (p desc, id asc), FP64 probs, w = v / sum).
struct RouteRef {
    std::vector<int> ids;
    std::vector<double> w;
    std::vector<double> probs;
};

RouteRef route_ref(const uint16_t* logits, uint32_t E, uint32_t k) {
    RouteRef rr;
    std::vector<double> l(E);
    double m = -INFINITY;
    for (uint32_t e = 0; e < E; ++e) {
        double v = bf2f(logits[e]);
        if (std::isnan(v)) v = -INFINITY;
        l[e] = v;
        m = std::max(m, v);
    }
    rr.probs.resize(E);
    double s = 0;
    for (uint32_t e = 0; e < E; ++e) s += (rr.probs[e] = std::exp(l[e] - m));
    for (auto& p : rr.probs) p /= s;
    std::vector<int> ord(E);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rr.probs[size_t(a)] > rr.probs[size_t(b)]; });
    double sv = 0;
    for (uint32_t i = 0; i < k; ++i) {
        rr.ids.push_back(ord[i]);
        sv += rr.probs[size_t(ord[i])];
    }
    for (uint32_t i = 0; i < k; ++i) rr.w.push_back(rr.probs[size_t(ord[i])] / sv);
    return rr;
}

void test_moe_route() {
    std::printf("\n== qw4_moe_route (E = 256, top-8, BF16 logits, FP32 softmax, ties -> lower id) ==\n");
    const uint32_t E = 256, k = 8, R = 8;
    std::vector<uint16_t> lg = rand_bf16(size_t(R) * E, -4.0f, 4.0f);
    // Row 5: all equal -> ids 0..7, w = 1/8.
    for (uint32_t e = 0; e < E; ++e) lg[5 * E + e] = f2bf(0.0f);
    // Row 6: boundary ties: 6 clear winners, then 4 equal logits at ids {200, 150, 77, 3}.
    for (uint32_t e = 0; e < E; ++e) lg[6 * E + e] = f2bf(urand(-3.0f, 1.5f));
    for (uint32_t i = 0; i < 6; ++i) lg[6 * E + 250 - i] = f2bf(5.0f - 0.25f * float(i));
    for (uint32_t id : {200u, 150u, 77u, 3u}) lg[6 * E + id] = f2bf(3.0f);
    // Row 7: NaN logits (some at would-be top positions) and -inf lose to every finite value.
    for (uint32_t id : {0u, 9u, 100u, 255u}) lg[7 * E + id] = 0x7FC0;
    lg[7 * E + 10] = 0xFF80; // -inf
    Buf bl = make_buf_from(lg);
    Buf bid = make_buf(R * k * 4), bw = make_buf(R * k * 2), bp = make_buf(size_t(R) * E * 4);
    fill_sentinel(bid);
    fill_sentinel(bw);
    fill_sentinel(bp);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        MoeRouteArgs a{bl.view(), bid.view(), bw.view(), bp.view(), R, E, k, 0};
        return K().moe_route(s, a);
    }));
    const int* gid = bid.as<int>();
    const uint16_t* gw = bw.as<uint16_t>();
    size_t id_mism = 0;
    std::vector<double> gwd, rwd, gpd, rpd;
    for (uint32_t r = 0; r < R; ++r) {
        RouteRef rr = route_ref(lg.data() + size_t(r) * E, E, k);
        for (uint32_t i = 0; i < k; ++i) {
            id_mism += (gid[r * k + i] != rr.ids[i]);
            gwd.push_back(bf2f(gw[r * k + i]));
            rwd.push_back(rr.w[i]);
        }
        for (uint32_t e = 0; e < E; ++e) {
            gpd.push_back(bp.as<float>()[size_t(r) * E + e]);
            rpd.push_back(rr.probs[e]);
        }
    }
    report(id_mism == 0, "selected ids == oracle (value desc, id asc) on all rows incl. ties / NaN (%zu mismatches)",
           id_mism);
    bool r5 = true;
    for (uint32_t i = 0; i < k; ++i) r5 = r5 && gid[5 * k + i] == int(i) && gw[5 * k + i] == f2bf(0.125f);
    report(r5, "all-equal logits pick ids 0..7 with w = rA(1/8)");
    report(gid[6 * k + 6] == 3 && gid[6 * k + 7] == 77, "budget-boundary tie {200,150,77,3} -> {3, 77} (got %d, %d)",
           gid[6 * k + 6], gid[6 * k + 7]);
    bool nan_lost = true;
    for (uint32_t i = 0; i < k; ++i)
        for (int bad_id : {0, 9, 100, 255, 10}) nan_lost = nan_lost && gid[7 * k + i] != bad_id;
    report(nan_lost, "NaN / -inf logits never selected");
    // §10.1 router row: w tol 1e-3 / 2e-4 against the reference INCLUDING the final BF16 cast ("renorm then
    // BF16 cast"), i.e. rA(FP64 v / sum v); plus the bitwise view of the same comparison.
    {
        std::vector<double> rwd_bf(rwd.size());
        std::vector<uint16_t> rw16(rwd.size());
        for (size_t i = 0; i < rwd.size(); ++i) {
            rw16[i] = f2bf(float(rwd[i]));
            rwd_bf[i] = bf2f(rw16[i]);
        }
        check_tol("renormalised weights w vs rA(FP64 v / sum v)", gwd, rwd_bf, Tol{1e-3, 2e-4});
        check_twin("renormalised weights == rA(FP64 v / sum v)", gw, rw16.data(), rw16.size(), 0, 1.0);
    }
    check_tol("softmax probs (FP32) vs FP64", gpd, rpd, Tol{1e-6, 1e-6});

    // Rows-exact (ids, weights, probs) R = 1..8.
    size_t bad = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf i2 = make_buf(RR * k * 4), w2 = make_buf(RR * k * 2), p2 = make_buf(size_t(RR) * E * 4);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            MoeRouteArgs a{bl.view(), i2.view(), w2.view(), p2.view(), RR, E, k, 0};
            return K().moe_route(s, a);
        }));
        bad += !same_bytes(i2.as<int>(), gid, RR * k * 4) || !same_bytes(w2.as<uint16_t>(), gw, RR * k * 2) ||
               !same_bytes(p2.as<float>(), bp.as<float>(), size_t(RR) * E * 4);
    }
    report(bad == 0, "rows-exact R=1..8 (ids, weights, probs bitwise; %zu bad calls)", bad);
}

// MoE expert weights (FP8_Block128) + shared expert (BF16) for the reduced-E layer test.
struct MoeWeights {
    uint32_t E = 0, D = 0, I = 0, Is = 0;
    std::vector<uint16_t> router, sh_gate, sh_up, sh_down, sh_scalar;
    std::vector<uint8_t> wg, wu, wd;
    std::vector<float> sg, su, sd;
    Buf b_router, b_wg, b_sg, b_wu, b_su, b_wd, b_sd, b_shg, b_shu, b_shd, b_shs;
};

MoeWeights make_moe_weights(uint32_t E, uint32_t D, uint32_t I, uint32_t Is) {
    MoeWeights m;
    m.E = E;
    m.D = D;
    m.I = I;
    m.Is = Is;
    m.router = rand_bf16(size_t(E) * D, -0.15f, 0.15f);
    auto codes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& c : v) c = rand_e4m3(9);
        return v;
    };
    auto scales = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& s : v) s = std::ldexp(urand(0.5f, 1.0f), irand(-7, -5));
        return v;
    };
    m.wg = codes(size_t(E) * I * D);
    m.wu = codes(size_t(E) * I * D);
    m.wd = codes(size_t(E) * D * I);
    m.sg = scales(size_t(E) * (I / 128) * (D / 128));
    m.su = scales(size_t(E) * (I / 128) * (D / 128));
    m.sd = scales(size_t(E) * (D / 128) * (I / 128));
    const float s1 = 1.7f / std::sqrt(float(D)), s2 = 1.7f / std::sqrt(float(Is));
    m.sh_gate = rand_bf16(size_t(Is) * D, -s1, s1);
    m.sh_up = rand_bf16(size_t(Is) * D, -s1, s1);
    m.sh_down = rand_bf16(size_t(D) * Is, -s2, s2);
    m.sh_scalar = rand_bf16(D, -s1 * 2, s1 * 2);
    m.b_router = make_buf_from(m.router);
    m.b_wg = make_buf_from(m.wg); m.b_sg = make_buf_from(m.sg);
    m.b_wu = make_buf_from(m.wu); m.b_su = make_buf_from(m.su);
    m.b_wd = make_buf_from(m.wd); m.b_sd = make_buf_from(m.sd);
    m.b_shg = make_buf_from(m.sh_gate); m.b_shu = make_buf_from(m.sh_up);
    m.b_shd = make_buf_from(m.sh_down); m.b_shs = make_buf_from(m.sh_scalar);
    return m;
}

struct MoeScratch {
    Buf logits, ids, weights, probs, union_ids, union_count, h, y, shg, shu, shh, sho, shgate, out;
};

MoeScratch make_moe_scratch(const MoeWeights& m, uint32_t R, uint32_t k) {
    MoeScratch s;
    s.logits = make_buf(size_t(R) * m.E * 2);
    s.ids = make_buf(size_t(R) * k * 4);
    s.weights = make_buf(size_t(R) * k * 2);
    s.probs = make_buf(size_t(R) * m.E * 4);
    s.union_ids = make_buf(size_t(R) * k * 4);
    s.union_count = make_buf(4);
    s.h = make_buf(size_t(R) * k * m.I * 2);
    s.y = make_buf(size_t(R) * k * m.D * 2);
    s.shg = make_buf(size_t(R) * m.Is * 2);
    s.shu = make_buf(size_t(R) * m.Is * 2);
    s.shh = make_buf(size_t(R) * m.Is * 2);
    s.sho = make_buf(size_t(R) * m.D * 2);
    s.shgate = make_buf(size_t(R) * 2);
    s.out = make_buf(size_t(R) * m.D * 2);
    for (const Buf* b : {&s.logits, &s.ids, &s.weights, &s.probs, &s.h, &s.y, &s.shg, &s.shu, &s.shh, &s.sho,
                         &s.shgate, &s.out})
        fill_sentinel(*b);
    return s;
}

MoeLayerArgs moe_args(const MoeWeights& m, const MoeScratch& s, const BufferView& x, uint32_t R, uint32_t k) {
    MoeLayerArgs a{};
    a.x = x;
    a.w_router = m.b_router.view();
    a.experts = MoeExpertWeights{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                                 m.b_sd.view(), m.E, m.D, m.I};
    a.w_sh_gate = m.b_shg.view(); a.w_sh_up = m.b_shu.view(); a.w_sh_down = m.b_shd.view();
    a.w_sh_gate_scalar = m.b_shs.view(); a.shared_ff = m.Is;
    a.logits = s.logits.view(); a.ids = s.ids.view(); a.weights = s.weights.view(); a.probs = s.probs.view();
    a.union_ids = s.union_ids.view(); a.union_count = s.union_count.view(); a.h = s.h.view();
    a.y_experts = s.y.view(); a.sh_g = s.shg.view(); a.sh_u = s.shu.view(); a.sh_h = s.shh.view();
    a.sh_out = s.sho.view(); a.sh_gate = s.shgate.view(); a.out = s.out.view();
    a.rows = R; a.top_k = k;
    return a;
}

void test_moe_layer() {
    std::printf("\n== MoE block: router + union + FP8 experts + shared expert + combine (E = 16, top-8) ==\n");
    // M2 path pinned: these checks inspect the unfused y_experts intermediate (the M3 fused path is checked
    // bit-for-bit against this one in test_m3_moe).
    Qwen4KernelOpts pin = K().opts();
    pin.roofline_moe = false;
    OptsGuard guard(pin);
    const uint32_t E = 16, k = 8, D = 512, I = 256, Is = 256, R = 8;
    MoeWeights m = make_moe_weights(E, D, I, Is);
    auto x = rand_bf16(size_t(R) * D, -1.0f, 1.0f);
    Buf bx = make_buf_from(x);
    MoeScratch sc = make_moe_scratch(m, R, k);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().moe_layer(s, moe_args(m, sc, bx.view(), R, k)); }));
    auto logits = download<uint16_t>(sc.logits, size_t(R) * E);
    auto ids = download<int>(sc.ids, size_t(R) * k);
    auto wts = download<uint16_t>(sc.weights, size_t(R) * k);
    auto yex = download<uint16_t>(sc.y, size_t(R) * k * D);
    auto sho = download<uint16_t>(sc.sho, size_t(R) * D);
    auto shg = download<uint16_t>(sc.shgate, R);
    auto out = download<uint16_t>(sc.out, size_t(R) * D);
    report(count_sentinel_u16(out.data(), out.size()) == 0 && count_sentinel_u16(yex.data(), yex.size()) == 0,
           "no surviving sentinel in out / y_experts");

    // Union rows.
    std::vector<int> uni(ids.begin(), ids.end());
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    const uint32_t ucount = sc.union_count.as<uint32_t>()[0];
    report(ucount == uni.size() && same_bytes(sc.union_ids.as<int>(), uni.data(), uni.size() * 4),
           "union expert rows = sorted unique selections (%u experts)", ucount);

    // FP64 oracle following contract §7.4 rounding points (routing from the GPU's BF16 logits).
    std::vector<double> dec(256);
    for (int c = 0; c < 256; ++c) dec[size_t(c)] = e4m3_to_double(uint8_t(c));
    auto fp8dot = [&](const std::vector<uint8_t>& W, const std::vector<float>& S, uint32_t e, uint32_t n, uint32_t Nn,
                      uint32_t Kk, const double* xv) {
        double acc = 0;
        const uint8_t* wr = W.data() + (size_t(e) * Nn + n) * Kk;
        const float* sr = S.data() + (size_t(e) * (Nn / 128) + n / 128) * (Kk / 128);
        for (uint32_t kb = 0; kb < Kk / 128; ++kb) {
            double part = 0;
            for (uint32_t i = kb * 128; i < kb * 128 + 128; ++i) part += dec[wr[i]] * xv[i];
            acc += part * sr[kb];
        }
        return acc;
    };
    std::vector<double> ref(size_t(R) * D);
    size_t id_mism = 0;
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<double> xv(D);
        for (uint32_t i = 0; i < D; ++i) xv[i] = bf2f(x[size_t(r) * D + i]);
        RouteRef rr = route_ref(logits.data() + size_t(r) * E, E, k);
        std::vector<std::pair<int, std::vector<double>>> ys;
        for (uint32_t s = 0; s < k; ++s) {
            const uint32_t e = uint32_t(rr.ids[s]);
            id_mism += ids[r * k + s] != int(e);
            const double wk = rAd(rr.w[s]);
            std::vector<double> h(I);
            for (uint32_t n = 0; n < I; ++n) {
                const double g = rAd(fp8dot(m.wg, m.sg, e, n, I, D, xv.data()));
                const double u = rAd(fp8dot(m.wu, m.su, e, n, I, D, xv.data()));
                h[n] = rAd(rAd(silu_d(g)) * u);
            }
            std::vector<double> y(D);
            for (uint32_t n = 0; n < D; ++n) y[n] = rAd(rAd(fp8dot(m.wd, m.sd, e, n, D, I, h.data())) * wk);
            ys.emplace_back(int(e), std::move(y));
        }
        std::sort(ys.begin(), ys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<double> shh(Is);
        for (uint32_t n = 0; n < Is; ++n) {
            double g = 0, u = 0;
            for (uint32_t i = 0; i < D; ++i) {
                g += double(bf2f(m.sh_gate[size_t(n) * D + i])) * xv[i];
                u += double(bf2f(m.sh_up[size_t(n) * D + i])) * xv[i];
            }
            shh[n] = rAd(rAd(silu_d(rAd(g))) * rAd(u));
        }
        double gl = 0;
        for (uint32_t i = 0; i < D; ++i) gl += double(bf2f(m.sh_scalar[i])) * xv[i];
        const double sig = rAd(sigmoid_d(rAd(gl)));
        for (uint32_t d = 0; d < D; ++d) {
            double s = 0;
            for (uint32_t i = 0; i < Is; ++i) s += double(bf2f(m.sh_down[size_t(d) * Is + i])) * shh[i];
            double acc = 0;
            for (auto& ye : ys) acc += ye.second[d];
            ref[size_t(r) * D + d] = rAd(acc + rAd(sig * rAd(s)));
        }
    }
    report(id_mism == 0, "GPU expert ids == CPU router on GPU logits (%zu mismatches)", id_mism);
    check_tol("MoE out (canonical FP32 ascending-id combine) vs FP64 oracle", bf16_to_d(out.data(), out.size()), ref,
              Tol{1.5e-2, 2e-3});

    // Combine twins from the GPU's own y_e / s / gate (canonical and --hf-bitwise-moe).
    MoeScratch sc_hf = make_moe_scratch(m, R, k);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        MoeLayerArgs a = moe_args(m, sc_hf, bx.view(), R, k);
        a.hf_bitwise = true;
        return K().moe_layer(s, a);
    }));
    auto out_hf = download<uint16_t>(sc_hf.out, size_t(R) * D);
    std::vector<uint16_t> twin_c(size_t(R) * D), twin_h(size_t(R) * D);
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<std::pair<int, uint32_t>> ord;
        for (uint32_t s = 0; s < k; ++s) ord.emplace_back(ids[r * k + s], s);
        std::sort(ord.begin(), ord.end());
        const float sig = rA(sigmoid_f(bf2f(shg[r])));
        for (uint32_t d = 0; d < D; ++d) {
            const float shv = rA(sig * bf2f(sho[size_t(r) * D + d]));
            float acc = 0.0f, acch = 0.0f;
            for (auto& o : ord) {
                const float yv = bf2f(yex[(size_t(r) * k + o.second) * D + d]);
                acc = acc + yv;
                acch = rA(acch + yv);
            }
            twin_c[size_t(r) * D + d] = f2bf(acc + shv);
            twin_h[size_t(r) * D + d] = f2bf(acch + shv);
        }
    }
    check_twin("canonical combine == FP32 ascending-id twin", out.data(), twin_c.data(), out.size(), 1, 0.999);
    check_twin("--hf-bitwise-moe combine == HF per-add BF16 twin", out_hf.data(), twin_h.data(), out.size(), 0, 1.0);
    const BitCmp hc = cmp_bf16(out.data(), out_hf.data(), out.size());
    std::printf("  [INFO] canonical vs hf-bitwise differ on %zu/%zu elements (max %d ULP)\n", hc.mism, out.size(),
                hc.max_ulp);

    // Slot-order independence: reversed slots (ids + y) combine to the same bits.
    {
        std::vector<int> rid(ids.size());
        std::vector<uint16_t> ry(yex.size());
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t s = 0; s < k; ++s) {
                rid[r * k + s] = ids[r * k + (k - 1 - s)];
                std::memcpy(&ry[(size_t(r) * k + s) * D], &yex[(size_t(r) * k + (k - 1 - s)) * D], size_t(D) * 2);
            }
        Buf bri = make_buf_from(rid), bry = make_buf_from(ry), bo = make_buf(size_t(R) * D * 2);
        fill_sentinel(bo);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            MoeCombineArgs c{};
            c.y_experts = bry.view(); c.ids = bri.view(); c.shared = sc.sho.view(); c.shared_gate = sc.shgate.view();
            c.out = bo.view(); c.rows = R; c.top_k = k; c.d_model = D;
            return K().moe_combine(s, c);
        }));
        report(same_bytes(bo.as<uint16_t>(), out.data(), out.size() * 2),
               "combine order = ascending expert id, independent of slot order (reversed slots bitwise equal)");
    }

    // Fused HcWrite in the combine == unfused qw4_hc_write.
    {
        auto X = rand_bf16(size_t(R) * 4 * D, -2.0f, 2.0f);
        std::vector<uint16_t> inj(size_t(R) * 4);
        for (auto& v : inj) v = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        Buf bxf = make_buf_from(X), bxu = make_buf_from(X), binj = make_buf_from(inj);
        MoeScratch s2 = make_moe_scratch(m, R, k);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            MoeLayerArgs a = moe_args(m, s2, bx.view(), R, k);
            a.hc_fuse = true; a.hc_x = bxf.view(); a.hc_inj = binj.view();
            TRY_ST(K().moe_layer(s, a));
            HcWriteArgs w{bxu.view(), sc.out.view(), binj.view(), R, D, 4, 0, 0, 0};
            return K().hc_write(s, w);
        }));
        report(same_bytes(bxf.as<uint16_t>(), bxu.as<uint16_t>(), X.size() * 2) &&
                   same_bytes(s2.out.as<uint16_t>(), out.data(), out.size() * 2),
               "fused HcWrite epilogue in MoE combine == unfused qw4_hc_write (bitwise)");
    }

    // Rows-exact: R-row block (union dispatch) vs 1-row blocks.
    std::vector<std::vector<uint16_t>> one(R);
    for (uint32_t r = 0; r < R; ++r) {
        MoeScratch s1 = make_moe_scratch(m, 1, k);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().moe_layer(s, moe_args(m, s1, bx.at(uint64_t(r) * D * 2, uint64_t(D) * 2), 1, k));
        }));
        one[r] = download<uint16_t>(s1.out, D);
    }
    size_t bad_rows = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        MoeScratch sr = make_moe_scratch(m, RR, k);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().moe_layer(s, moe_args(m, sr, bx.view(), RR, k)); }));
        for (uint32_t r = 0; r < RR; ++r)
            if (!same_bytes(sr.out.as<uint16_t>() + size_t(r) * D, one[r].data(), size_t(D) * 2)) ++bad_rows;
    }
    report(bad_rows == 0, "rows-exact R=1..8 through route + union + experts + shared + combine (%zu bad rows)",
           bad_rows);
}

// =========================================================================================================
// 3. Norms, Hyper-Connections, mRoPE
// =========================================================================================================

// CPU twin of the qw4_rmsnorm statistics (256 strided fma chains, xor tree, ascending simdgroups).
float twin_sumsq256(const uint16_t* x, uint32_t L) {
    float part[256] = {};
    for (uint32_t c = 0; c < L; ++c) {
        const float v = bf2f(x[c]);
        part[c % 256] = std::fma(v, v, part[c % 256]);
    }
    float s = tree32(part);
    for (int sg = 1; sg < 8; ++sg) s += tree32(part + 32 * sg);
    return s;
}

struct NormCase {
    const char* name;
    uint32_t rows, n_seg, seg_len, x_seg_stride, w_len;
};

void test_rmsnorm() {
    std::printf("\n== qw4_rmsnorm: Qwen4MoeTextRMSNorm (1.0f + float(w)) in FP32 ==\n");
    const NormCase cases[] = {
        {"hc_norm grouped 4 x 2048", 8, 4, 2048, 2048, 8192},
        {"q_norm per head 16 x 256 (QG stride 512)", 8, 16, 256, 512, 256},
        {"mtp pre_fc_norm_hidden ungrouped 8192", 8, 1, 8192, 8192, 8192},
    };
    for (const NormCase& nc : cases) {
        const uint32_t R = nc.rows, xrs = nc.n_seg * nc.x_seg_stride, yrs = nc.n_seg * nc.seg_len;
        auto x = rand_bf16(size_t(R) * xrs, -3.0f, 3.0f);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t j = 0; j < nc.n_seg; ++j)
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    uint16_t& v = x[size_t(r) * xrs + size_t(j) * nc.x_seg_stride + c];
                    v = f2bf(bf2f(v) * float(1 + (j % 4)) * (r == 3 ? 0.0f : 1.0f)); // row 3 = zeros
                }
        std::vector<uint16_t> w(nc.w_len);
        for (uint32_t i = 0; i < nc.w_len; ++i)
            w[i] = (i % 97 == 0) ? f2bf(13.0f) : (i % 89 == 0) ? f2bf(-6.5f) : f2bf(urand(-0.4f, 0.4f));
        Buf bx = make_buf_from(x), bw = make_buf_from(w), by = make_buf(size_t(R) * yrs * 2);
        fill_sentinel(by);
        auto args = [&](uint32_t rows, const BufferView& xv, const BufferView& yv) {
            RmsNormArgs a{};
            a.x = xv; a.w = bw.view(); a.y = yv; a.rows = rows; a.n_seg = nc.n_seg; a.seg_len = nc.seg_len;
            a.x_seg_stride = nc.x_seg_stride; a.w_len = nc.w_len;
            return a;
        };
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().rmsnorm(s, args(R, bx.view(), by.view())); }));
        const uint16_t* y = by.as<uint16_t>();
        std::vector<double> ref(size_t(R) * yrs), glob(size_t(R) * yrs);
        std::vector<uint16_t> twin32(size_t(R) * yrs), twin16(size_t(R) * yrs);
        for (uint32_t r = 0; r < R; ++r) {
            double gss = 0;
            for (uint32_t j = 0; j < nc.n_seg; ++j)
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    const double v = bf2f(x[size_t(r) * xrs + size_t(j) * nc.x_seg_stride + c]);
                    gss += v * v;
                }
            const double grs = 1.0 / std::sqrt(gss / (double(nc.seg_len) * nc.n_seg) + 1e-6);
            for (uint32_t j = 0; j < nc.n_seg; ++j) {
                const uint16_t* xs = x.data() + size_t(r) * xrs + size_t(j) * nc.x_seg_stride;
                const uint16_t* ws = w.data() + size_t(j % (nc.w_len / nc.seg_len)) * nc.seg_len;
                double ss = 0;
                for (uint32_t c = 0; c < nc.seg_len; ++c) ss += double(bf2f(xs[c])) * bf2f(xs[c]);
                const double rs = 1.0 / std::sqrt(ss / nc.seg_len + 1e-6);
                const float tot = twin_sumsq256(xs, nc.seg_len);
                const float mean = tot / float(nc.seg_len);
                const float rs32 = float(1.0 / std::sqrt(double(mean + 1e-6f)));
                for (uint32_t c = 0; c < nc.seg_len; ++c) {
                    const size_t o = size_t(r) * yrs + size_t(j) * nc.seg_len + c;
                    const float v = bf2f(xs[c]), wv = bf2f(ws[c]);
                    ref[o] = rAd(double(v) * rs * (1.0 + double(wv)));
                    glob[o] = rAd(double(v) * grs * (1.0 + double(wv)));
                    twin32[o] = f2bf((v * rs32) * (1.0f + wv));
                    twin16[o] = f2bf((v * rs32) * rA(1.0f + wv)); // forbidden BF16-folded (1 + w)
                }
            }
        }
        char nm[200];
        report(count_sentinel_u16(y, ref.size()) == 0, "%s: no surviving sentinel", nc.name);
        std::snprintf(nm, sizeof nm, "%s vs FP64", nc.name);
        check_tol(nm, bf16_to_d(y, ref.size()), ref, Tol{8e-3, 4e-3});
        std::snprintf(nm, sizeof nm, "%s == FP32-(1+w) HF-rounding twin", nc.name);
        check_twin(nm, y, twin32.data(), ref.size(), 0, 1.0); // §10.1: 0 vs HF-rounding twin
        const BitCmp b16 = cmp_bf16(y, twin16.data(), ref.size());
        report(b16.mism > ref.size() / 10, "%s: differs from forbidden BF16-folded (1+w) on %zu/%zu elements", nc.name,
               b16.mism, ref.size());
        bool zero_ok = true;
        for (uint32_t c = 0; c < yrs; ++c) zero_ok = zero_ok && (y[size_t(3) * yrs + c] & 0x7FFFu) == 0;
        report(zero_ok, "%s: zero row -> zeros (r = rsqrt(1e-6) = 1e3, no NaN)", nc.name);
        if (nc.n_seg > 1 && nc.x_seg_stride == nc.seg_len) {
            const TolResult tg = measure_tol(bf16_to_d(y, ref.size()), glob, Tol{8e-3, 4e-3});
            report(!tg.ok, "%s: grouped statistics != global statistics (rel_l2 vs global = %.3e)", nc.name, tg.rel);
        }
        size_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            Buf y1 = make_buf(size_t(yrs) * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return K().rmsnorm(s, args(1, bx.at(uint64_t(r) * xrs * 2, uint64_t(xrs) * 2), y1.view()));
            }));
            bad += !same_bytes(y1.as<uint16_t>(), y + size_t(r) * yrs, size_t(yrs) * 2);
        }
        report(bad == 0, "%s: rows-exact (each row of R=8 == 1-row call; %zu bad rows)", nc.name, bad);
    }
}

void test_rmsnorm_gated() {
    std::printf("\n== qw4_rmsnorm_gated: plain w, SIGMOID gate, 3 BF16 roundings ==\n");
    const uint32_t R = 8, H = 32, Dh = 128, W = H * Dh;
    auto x = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    auto z = rand_bf16(size_t(R) * W, -6.0f, 6.0f);
    auto w = rand_bf16(Dh, 0.86f, 1.04f);
    Buf bx = make_buf_from(x), bz = make_buf_from(z), bw = make_buf_from(w), by = make_buf(size_t(R) * W * 2);
    fill_sentinel(by);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        GatedNormArgs a{bx.view(), bz.view(), bw.view(), by.view(), R, H, Dh, 0, 0, 0, kRmsEps};
        return K().rmsnorm_gated(s, a);
    }));
    const uint16_t* y = by.as<uint16_t>();
    std::vector<double> ref(size_t(R) * W);
    std::vector<uint16_t> twin(ref.size()), silu_v(ref.size()), onew(ref.size()), single(ref.size());
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < H; ++h) {
            const size_t base = size_t(r) * W + size_t(h) * Dh;
            double ss = 0;
            float part[32] = {};
            for (uint32_t c = 0; c < Dh; ++c) {
                const float v = bf2f(x[base + c]);
                ss += double(v) * v;
                part[c % 32] = std::fma(v, v, part[c % 32]);
            }
            const double rs = 1.0 / std::sqrt(ss / Dh + 1e-6);
            const float tot = tree32(part);
            const float rs32 = float(1.0 / std::sqrt(double(tot / float(Dh) + 1e-6f)));
            for (uint32_t c = 0; c < Dh; ++c) {
                const float xv = bf2f(x[base + c]), zv = bf2f(z[base + c]), wv = bf2f(w[c]);
                const double n = rAd(xv * rs), mm = rAd(double(wv) * n);
                ref[base + c] = rAd(mm * sigmoid_d(zv));
                const float n32 = rA(xv * rs32), m32 = rA(wv * n32);
                twin[base + c] = f2bf(m32 * sigmoid_f(zv));
                silu_v[base + c] = f2bf(m32 * (zv * sigmoid_f(zv)));
                onew[base + c] = f2bf(rA((1.0f + wv) * n32) * sigmoid_f(zv));
                single[base + c] = f2bf(((xv * rs32) * wv) * sigmoid_f(zv));
            }
        }
    report(count_sentinel_u16(y, ref.size()) == 0, "no surviving sentinel");
    check_tol("RMSNormGated vs FP64 (3-rounding oracle)", bf16_to_d(y, ref.size()), ref, Tol{8e-3, 4e-3});
    check_twin("RMSNormGated == FP32 3-rounding twin", y, twin.data(), ref.size(), 0, 1.0); // §10.1: 0 vs twin
    const BitCmp cs = cmp_bf16(y, silu_v.data(), ref.size()), co = cmp_bf16(y, onew.data(), ref.size()),
                 c1 = cmp_bf16(y, single.data(), ref.size());
    report(cs.mism > ref.size() / 2, "gate is sigmoid, not SiLU (SiLU variant differs on %zu/%zu)", cs.mism, ref.size());
    report(co.mism > ref.size() / 2, "weight is plain w, not (1 + w) (differs on %zu/%zu)", co.mism, ref.size());
    report(c1.mism > 0, "intermediate roundings #1/#2 are observable (single-rounding variant differs on %zu/%zu)",
           c1.mism, ref.size());
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        Buf y1 = make_buf(size_t(W) * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GatedNormArgs a{bx.at(uint64_t(r) * W * 2, uint64_t(W) * 2), bz.at(uint64_t(r) * W * 2, uint64_t(W) * 2),
                            bw.view(), y1.view(), 1, H, Dh, 0, 0, 0, kRmsEps};
            return K().rmsnorm_gated(s, a);
        }));
        bad += !same_bytes(y1.as<uint16_t>(), y + size_t(r) * W, size_t(W) * 2);
    }
    report(bad == 0, "rows-exact (each row of R=8 == 1-row call; %zu bad rows)", bad);
}

// HC weights + FP64 oracle (contract §3.2).
struct HcWeights {
    uint32_t D, hc, rank;
    std::vector<uint16_t> norm, dn, up, inj;
    Buf b_norm, b_dn, b_up, b_inj;
};

HcWeights make_hc(uint32_t D, uint32_t hc, uint32_t rank) {
    HcWeights h{D, hc, rank, {}, {}, {}, {}, {}, {}, {}, {}};
    const uint32_t W = D * hc;
    h.norm = rand_bf16(W, -0.5f, 0.5f);
    h.dn = rand_bf16(size_t(rank) * W, -2.0f / std::sqrt(float(W)), 2.0f / std::sqrt(float(W)));
    h.up = rand_bf16(size_t(W) * rank, -2.5f / std::sqrt(float(rank)), 2.5f / std::sqrt(float(rank)));
    h.inj = rand_bf16(size_t(hc) * W, -4.0f / std::sqrt(float(W)), 4.0f / std::sqrt(float(W)));
    h.b_norm = make_buf_from(h.norm); h.b_dn = make_buf_from(h.dn); h.b_up = make_buf_from(h.up);
    h.b_inj = make_buf_from(h.inj);
    return h;
}

void hc_oracle(const HcWeights& h, const uint16_t* X, double div, std::vector<double>& x_in, std::vector<double>& inj) {
    const uint32_t D = h.D, hc = h.hc, W = D * hc, rank = h.rank;
    std::vector<double> N(W);
    for (uint32_t s = 0; s < hc; ++s) {
        double ss = 0;
        for (uint32_t c = 0; c < D; ++c) ss += double(bf2f(X[s * D + c])) * bf2f(X[s * D + c]);
        const double rs = 1.0 / std::sqrt(ss / D + 1e-6);
        for (uint32_t c = 0; c < D; ++c) N[s * D + c] = rAd(bf2f(X[s * D + c]) * rs * (1.0 + bf2f(h.norm[s * D + c])));
    }
    std::vector<double> a(rank);
    for (uint32_t i = 0; i < rank; ++i) {
        double d = 0;
        for (uint32_t c = 0; c < W; ++c) d += double(bf2f(h.dn[size_t(i) * W + c])) * N[c];
        a[i] = rAd(silu_d(rAd(rAd(d) / div)));
    }
    std::vector<double> M(W);
    for (uint32_t c = 0; c < W; ++c) {
        double u = 0;
        for (uint32_t i = 0; i < rank; ++i) u += double(bf2f(h.up[size_t(c) * rank + i])) * a[i];
        M[c] = rAd(sigmoid_d(rAd(u)));
    }
    x_in.assign(D, 0.0);
    for (uint32_t c = 0; c < D; ++c) {
        double acc = 0;
        for (uint32_t s = 0; s < hc; ++s) acc += rAd(M[s * D + c] * N[s * D + c]);
        x_in[c] = rAd(acc / hc);
    }
    inj.assign(hc, 0.0);
    for (uint32_t s = 0; s < hc; ++s) {
        double v = 0;
        for (uint32_t c = 0; c < W; ++c) v += double(bf2f(h.inj[size_t(s) * W + c])) * N[c];
        inj[s] = 2.0 * rAd(sigmoid_d(rAd(rAd(v) / div)));
    }
}

struct HcScratch {
    Buf normed, d, a, u, inj_raw, x_in, inj;
};

HcScratch make_hc_scratch(uint32_t R, const HcWeights& h) {
    const uint32_t W = h.D * h.hc;
    HcScratch s{make_buf(size_t(R) * W * 2), make_buf(size_t(R) * h.rank * 2), make_buf(size_t(R) * h.rank * 2),
                make_buf(size_t(R) * W * 2), make_buf(size_t(R) * h.hc * 2), make_buf(size_t(R) * h.D * 2),
                make_buf(size_t(R) * h.hc * 2)};
    fill_sentinel(s.x_in);
    fill_sentinel(s.inj);
    return s;
}

HcReadArgs hc_args(const HcWeights& h, const HcScratch& s, const BufferView& x, uint32_t R, bool has_inj) {
    HcReadArgs a{};
    a.x = x; a.w_norm = h.b_norm.view(); a.w_down = h.b_dn.view(); a.w_up = h.b_up.view(); a.w_inj = h.b_inj.view();
    a.normed = s.normed.view(); a.d = s.d.view(); a.a = s.a.view(); a.u = s.u.view(); a.inj_raw = s.inj_raw.view();
    a.x_in = s.x_in.view(); a.inj = s.inj.view(); a.rows = R; a.d_model = h.D; a.hc_count = h.hc; a.rank = h.rank;
    a.has_inj = has_inj;
    return a;
}

void test_hc() {
    std::printf("\n== 4-stream Hyper-Connections: HcRead / HcWrite / hyper_connection_mixer (hc = 4, rank 256) ==\n");
    const uint32_t D = 2048, hc = 4, rank = 256, R = 8, W = D * hc;
    HcWeights h = make_hc(D, hc, rank);
    auto X = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t c = 0; c < D; ++c) X[size_t(r) * W + s * D + c] = f2bf(bf2f(X[size_t(r) * W + s * D + c]) * (0.5f + s));
    Buf bX = make_buf_from(X);
    HcScratch sc = make_hc_scratch(R, h), sm = make_hc_scratch(R, h);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        TRY_ST(K().hc_read(s, hc_args(h, sc, bX.view(), R, true)));
        return K().hc_read(s, hc_args(h, sm, bX.view(), R, false));
    }));
    std::vector<double> rx, ri, rx_all, ri_all, rxw, riw, rx_all_w;
    for (uint32_t r = 0; r < R; ++r) {
        hc_oracle(h, X.data() + size_t(r) * W, 4.0, rx, ri);
        rx_all.insert(rx_all.end(), rx.begin(), rx.end());
        ri_all.insert(ri_all.end(), ri.begin(), ri.end());
        hc_oracle(h, X.data() + size_t(r) * W, 1.0, rxw, riw); // wrong: missing "/ hc_count"
        rx_all_w.insert(rx_all_w.end(), rxw.begin(), rxw.end());
    }
    const uint16_t* xin = sc.x_in.as<uint16_t>();
    report(count_sentinel_u16(xin, size_t(R) * D) == 0 && count_sentinel_u16(sc.inj.as<uint16_t>(), size_t(R) * hc) == 0,
           "no surviving sentinel (x_in, inj)");
    check_tol("HcRead x_in vs FP64 oracle", bf16_to_d(xin, size_t(R) * D), rx_all, Tol{1.5e-2, 6e-3});
    check_tol("HcRead inj = 2 * sigmoid(rA(W_inj N) / 4) vs FP64", bf16_to_d(sc.inj.as<uint16_t>(), size_t(R) * hc),
              ri_all, Tol{1.5e-2, 6e-3});
    const TolResult tw = measure_tol(bf16_to_d(xin, size_t(R) * D), rx_all_w, Tol{1.5e-2, 6e-3});
    report(!tw.ok, "'/ hc_count' placement is observable (oracle without /4 rejected, rel_l2 = %.3e)", tw.rel);
    report(same_bytes(sm.x_in.as<uint16_t>(), xin, size_t(R) * D * 2),
           "hyper_connection_mixer (no inject) x_in == HcRead x_in with the same weights");

    // HcWrite: exact CPU twin (pure multiply / add with BF16 roundings).
    auto y = rand_bf16(size_t(R) * D, -1.5f, 1.5f);
    auto inj = download<uint16_t>(sc.inj, size_t(R) * hc);
    Buf by = make_buf_from(y), bXw = make_buf_from(X);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HcWriteArgs a{bXw.view(), by.view(), sc.inj.view(), R, D, hc, 0, 0, 0};
        return K().hc_write(s, a);
    }));
    std::vector<uint16_t> twin(X);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t s = 0; s < hc; ++s)
            for (uint32_t c = 0; c < D; ++c) {
                uint16_t& xv = twin[size_t(r) * W + s * D + c];
                const float t = rA(bf2f(y[size_t(r) * D + c]) * bf2f(inj[r * hc + s]));
                xv = f2bf(bf2f(xv) + t);
            }
    report(same_bytes(bXw.as<uint16_t>(), twin.data(), twin.size() * 2),
           "HcWrite X_s <- rA(X_s + rA(y * inj_s)) == exact CPU twin (all streams)");

    // Fused HcWrite in the GEMV (o_proj / out_proj epilogue) == unfused GEMV + qw4_hc_write.
    {
        const uint32_t Kin = 1024;
        auto wo = rand_bf16(size_t(D) * Kin, -0.05f, 0.05f);
        auto ain = rand_bf16(size_t(R) * Kin, -1.0f, 1.0f);
        Buf bwo = make_buf_from(wo), bain = make_buf_from(ain), bXf = make_buf_from(X), bXu = make_buf_from(X);
        Buf yf = make_buf(size_t(R) * D * 2), yu = make_buf(size_t(R) * D * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs g;
            g.x = bain.view(); g.w = bwo.view(); g.y = yf.view(); g.rows = R; g.n = D; g.k = Kin;
            g.hc_fuse = true; g.hc_x = bXf.view(); g.hc_inj = sc.inj.view();
            TRY_ST(K().bf16_gemv(s, g));
            g.y = yu.view(); g.hc_fuse = false; g.hc_x = {}; g.hc_inj = {};
            TRY_ST(K().bf16_gemv(s, g));
            bar(s);
            HcWriteArgs a{bXu.view(), yu.view(), sc.inj.view(), R, D, hc, 0, 0, 0};
            return K().hc_write(s, a);
        }));
        report(same_bytes(bXf.as<uint16_t>(), bXu.as<uint16_t>(), X.size() * 2) &&
                   same_bytes(yf.as<uint16_t>(), yu.as<uint16_t>(), size_t(R) * D * 2),
               "fused HcWrite (GEMV epilogue) == unfused GEMV + qw4_hc_write (bitwise)");
    }

    // Identical-stream init (embed repeat x4 bit copies) then HcRead.
    {
        const uint32_t V = 64;
        auto emb = rand_bf16(size_t(V) * D, -0.08f, 0.08f);
        std::vector<int> ids = {5, 63, 0, 17, 5, 42, 9, 31};
        Buf bemb = make_buf_from(emb), bids = make_buf_from(ids), bXe = make_buf(size_t(R) * W * 2);
        fill_sentinel(bXe);
        HcScratch se = make_hc_scratch(R, h);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            EmbedArgs e{bids.view(), bemb.view(), bXe.view(), R, D, hc, V, 0};
            TRY_ST(K().embed_hc_init(s, e));
            bar(s);
            return K().hc_read(s, hc_args(h, se, bXe.view(), R, true));
        }));
        bool copies = true;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t s = 0; s < hc; ++s)
                copies = copies && same_bytes(bXe.as<uint16_t>() + size_t(r) * W + s * D, emb.data() + size_t(ids[r]) * D,
                                              size_t(D) * 2);
        report(copies, "embed_hc_init: X[t, s, :] = embed[id_t] bit copies for all 4 streams");
        std::vector<double> ex;
        for (uint32_t r = 0; r < R; ++r) {
            hc_oracle(h, bXe.as<uint16_t>() + size_t(r) * W, 4.0, rx, ri);
            ex.insert(ex.end(), rx.begin(), rx.end());
        }
        check_tol("HcRead on identical-stream init vs FP64", bf16_to_d(se.x_in.as<uint16_t>(), size_t(R) * D), ex,
                  Tol{1.5e-2, 6e-3});
    }

    // Rows-exact HcRead.
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        HcScratch s1 = make_hc_scratch(1, h);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().hc_read(s, hc_args(h, s1, bX.at(uint64_t(r) * W * 2, uint64_t(W) * 2), 1, true));
        }));
        bad += !same_bytes(s1.x_in.as<uint16_t>(), xin + size_t(r) * D, size_t(D) * 2) ||
               !same_bytes(s1.inj.as<uint16_t>(), sc.inj.as<uint16_t>() + r * hc, hc * 2);
    }
    report(bad == 0, "HcRead rows-exact (x_in, inj of R=8 == 1-row calls; %zu bad rows)", bad);
}

// HF partial interleaved mRoPE-64 oracle (FP32 theta, BF16 cos/sin, HF rounding chain).
uint16_t rope_axis(uint32_t i, uint32_t sec_h, uint32_t sec_w) {
    if (i % 3 == 1 && i < 3 * sec_h) return 1;
    if (i % 3 == 2 && i < 3 * sec_w) return 2;
    return 0;
}

void test_rope() {
    std::printf("\n== qw4_rope64: partial interleaved mRoPE-64 ([11,11,10], theta = 1e7, 192-dim passthrough) ==\n");
    const uint32_t R = 8, H = 16, Dh = 256;
    auto inv = host_inv_freq();
    // inv_freq sanity: slot 0 = 1, slot 31 = 1e7^(-62/64).
    report(inv[0] == 1.0f && std::fabs(double(inv[31]) - std::pow(1e7, -62.0 / 64.0)) < 1e-12,
           "inv_freq[i] = 1 / 1e7^(2i/64) in FP32 (inv[0] = %g, inv[31] = %.6e)", double(inv[0]), double(inv[31]));
    const int pT[R] = {0, 65536, 1048575, 7, 123456, 999, 2, 524288};
    for (int pass = 0; pass < 2; ++pass) {
        const bool distinct_axes = pass == 1;
        std::vector<int> pos(3 * R);
        for (uint32_t r = 0; r < R; ++r) {
            pos[r] = pT[r];
            pos[R + r] = distinct_axes ? pT[r] + 3 * int(r) + 1 : pT[r];
            pos[2 * R + r] = distinct_axes ? pT[r] + 5 * int(r) + 2 : pT[r];
        }
        auto x = rand_bf16(size_t(R) * H * Dh, -2.0f, 2.0f);
        Buf bx = make_buf_from(x), bp = make_buf_from(pos), bi = make_buf_from(inv), by = make_buf(x.size() * 2);
        Buf bin = make_buf_from(x);
        fill_sentinel(by);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            RopeArgs a{};
            a.x = bx.view(); a.positions = bp.view(); a.inv_freq = bi.view(); a.y = by.view(); a.rows = R; a.heads = H;
            a.head_dim = Dh;
            TRY_ST(K().rope64(s, a));
            a.x = bin.view(); a.y = bin.view(); // in place
            return K().rope64(s, a);
        }));
        std::vector<uint16_t> twin(x), contiguous(x);
        std::vector<double> ref(x.size());
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < H; ++h) {
                const size_t b = (size_t(r) * H + h) * Dh;
                for (uint32_t d = 0; d < Dh; ++d) ref[b + d] = bf2f(x[b + d]);
                for (uint32_t i = 0; i < 32; ++i) {
                    for (int variant = 0; variant < 2; ++variant) {
                        const uint32_t ax = variant == 0 ? rope_axis(i, 11, 10) : (i < 11 ? 0u : (i < 22 ? 1u : 2u));
                        const float th = float(pos[ax * R + r]) * inv[i];
                        const float c = rA(float(std::cos(double(th)))), sn = rA(float(std::sin(double(th))));
                        const float x1 = bf2f(x[b + i]), x2 = bf2f(x[b + i + 32]);
                        const uint16_t y1 = f2bf(rA(x1 * c) + rA(-x2 * sn)), y2 = f2bf(rA(x2 * c) + rA(x1 * sn));
                        auto& dst = variant == 0 ? twin : contiguous;
                        dst[b + i] = y1;
                        dst[b + i + 32] = y2;
                        if (variant == 0) {
                            const double cd = rAd(std::cos(double(th))), sd = rAd(std::sin(double(th)));
                            ref[b + i] = rAd(rAd(x1 * cd) + rAd(-double(x2) * sd));
                            ref[b + i + 32] = rAd(rAd(x2 * cd) + rAd(double(x1) * sd));
                        }
                    }
                }
            }
        const uint16_t* y = by.as<uint16_t>();
        char nm[160];
        std::snprintf(nm, sizeof nm, "rope64 (%s) vs FP64 (FP32 theta, BF16 cos/sin)",
                      distinct_axes ? "distinct T/H/W" : "text: T = H = W");
        check_tol(nm, bf16_to_d(y, ref.size()), ref, Tol{1.5e-2, 6e-3});
        std::snprintf(nm, sizeof nm, "rope64 (%s) == HF rounding twin", distinct_axes ? "distinct T/H/W" : "T = H = W");
        check_twin(nm, y, twin.data(), x.size(), 1, 0.99);
        bool pass_ok = true;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < H; ++h) {
                const size_t b = (size_t(r) * H + h) * Dh;
                pass_ok = pass_ok && same_bytes(y + b + 64, x.data() + b + 64, (Dh - 64) * 2);
            }
        report(pass_ok, "dims 64..255 pass through bit-exactly");
        report(same_bytes(bin.as<uint16_t>(), y, x.size() * 2), "in-place == out-of-place");
        if (distinct_axes) {
            const BitCmp cc = cmp_bf16(y, contiguous.data(), x.size());
            report(cc.mism > 0, "interleaved section map (T = 0,3,..; H = 1,4,..,31; W = 2,5,..,29) != contiguous "
                                "[11,11,10] (%zu elements differ)", cc.mism);
        }
    }
}

// =========================================================================================================
// 4. Gated DeltaNet
// =========================================================================================================
constexpr uint32_t kHk = 16, kHv = 32, kDk = 128;
constexpr uint32_t kConvDim = 2 * kHk * kDk + kHv * kDk; // 8192

void test_gdn_conv() {
    std::printf("\n== qw4_gdn_conv: causal conv K = 4 + SiLU, ring state, commit truncation ==\n");
    const uint32_t C = kConvDim, R = 8, TR = gdn_tape_row_bytes(kHk, kHv), MO = gdn_tape_mixed_off(kHk, kHv);
    auto mixed = rand_bf16(size_t(R) * C, -2.0f, 2.0f);
    auto w = rand_bf16(size_t(C) * 4, -0.6f, 0.6f);
    auto st0 = rand_bf16(size_t(3) * C, -2.0f, 2.0f);
    std::vector<uint16_t> zero(size_t(3) * C, 0);
    Buf bm = make_buf_from(mixed), bw = make_buf_from(w);
    for (int init = 0; init < 2; ++init) {
        const std::vector<uint16_t>& s_init = init == 0 ? zero : st0;
        Buf bs = make_buf_from(s_init), bso = make_buf(size_t(3) * C * 2), by = make_buf(size_t(R) * C * 2);
        Buf tape = make_buf(size_t(R - 1) * TR);
        fill_sentinel(by);
        fill_sentinel(bso);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnConvArgs a{bm.view(), bs.view(), bw.view(), by.view(), bso.view(), tape.view(), R, C, 0, 0, true, TR, MO};
            return K().gdn_conv(s, a);
        }));
        std::vector<double> ref(size_t(R) * C);
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t ch = 0; ch < C; ++ch) {
                double acc = 0;
                for (int j = 0; j < 4; ++j) {
                    const int src = int(r) - 3 + j;
                    const double v = src >= 0 ? bf2f(mixed[size_t(src) * C + ch]) : bf2f(s_init[size_t(3 + src) * C + ch]);
                    acc += double(bf2f(w[size_t(ch) * 4 + size_t(j)])) * v;
                }
                ref[size_t(r) * C + ch] = rAd(silu_d(rAd(acc)));
            }
        const char* nm = init == 0 ? "conv from sequence start (pos < 3 zero pad)" : "conv with carried state";
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s vs FP64", nm);
        check_tol(buf, bf16_to_d(by.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        report(same_bytes(bso.as<uint16_t>(), mixed.data() + size_t(R - 3) * C, size_t(3) * C * 2),
               "%s: state_out == last 3 pre-conv rows", nm);
        bool tape_ok = true;
        for (uint32_t r = 0; r + 1 < R; ++r)
            tape_ok = tape_ok && same_bytes(tape.as<uint8_t>() + size_t(r) * TR + MO, mixed.data() + size_t(r) * C, C * 2);
        report(tape_ok, "%s: tape.mixed_qkv rows 0..R-2 recorded bit-exactly", nm);

        // Sequential 1-row steps (ping-pong state) — the rows-exact reference.
        std::vector<std::vector<uint16_t>> ys(R), states(R + 1);
        states[0] = s_init;
        Buf pa = make_buf_from(s_init), pb = make_buf(size_t(3) * C * 2);
        for (uint32_t r = 0; r < R; ++r) {
            Buf y1 = make_buf(size_t(C) * 2);
            const Buf& st_in = (r % 2 == 0) ? pa : pb;
            const Buf& sout = (r % 2 == 0) ? pb : pa;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnConvArgs a{bm.at(uint64_t(r) * C * 2, uint64_t(C) * 2), st_in.view(), bw.view(), y1.view(), sout.view(),
                              {}, 1, C, 0, 0, false, 0, 0};
                return K().gdn_conv(s, a);
            }));
            ys[r] = download<uint16_t>(y1, C);
            states[r + 1] = download<uint16_t>(sout, size_t(3) * C);
        }
        size_t bad = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf yr = make_buf(size_t(RR) * C * 2), so = make_buf(size_t(3) * C * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnConvArgs a{bm.view(), bs.view(), bw.view(), yr.view(), so.view(), {}, RR, C, 0, 0, false, 0, 0};
                return K().gdn_conv(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r) bad += !same_bytes(yr.as<uint16_t>() + size_t(r) * C, ys[r].data(), C * 2);
            bad += !same_bytes(so.as<uint16_t>(), states[RR].data(), size_t(3) * C * 2);
        }
        report(bad == 0, "%s: rows-exact R=1..8 == sequential 1-row steps (outputs + ring state; %zu diffs)", nm, bad);
        // Commit truncation: accepted a < R -> ring_commit(state, tape.mixed, a); a = R -> verify state_out (flip).
        size_t cbad = 0;
        for (uint32_t acc = 1; acc < R; ++acc) {
            Buf nsb = make_buf(size_t(3) * C * 2);
            fill_sentinel(nsb);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                RingCommitArgs a{bs.view(), tape.view(), nsb.view(), 3, C, acc, TR, MO};
                return K().ring_commit(s, a);
            }));
            cbad += !same_bytes(nsb.as<uint16_t>(), states[acc].data(), size_t(3) * C * 2);
        }
        cbad += !same_bytes(bso.as<uint16_t>(), states[R].data(), size_t(3) * C * 2);
        report(cbad == 0, "%s: commit(accepted = 1..8) ring == sequential ring after `accepted` steps (%zu diffs)", nm,
               cbad);
    }
}

void test_gdn_gates() {
    std::printf("\n== qw4_gdn_gates: beta = rA(sigmoid(b)), g = -exp(A_log) softplus(a + dt_bias) ==\n");
    const uint32_t R = 8, Hv = kHv;
    auto a = rand_bf16(size_t(R) * Hv, -8.0f, 8.0f);
    auto b = rand_bf16(size_t(R) * Hv, -8.0f, 8.0f);
    auto alog = rand_bf16(Hv, -4.25f, 4.88f);
    auto dtb = rand_bf16(Hv, -1.0f, 1.0f);
    alog[0] = f2bf(4.875f);
    alog[1] = f2bf(-4.25f);
    a[0] = f2bf(25.0f);  // u > 20: softplus(u) = u
    a[1] = f2bf(19.5f);  // just below the threshold
    a[2] = f2bf(-60.0f); // softplus underflow region (log1p accuracy)
    dtb[0] = f2bf(0.0f);
    dtb[2] = f2bf(0.0f);
    Buf ba = make_buf_from(a), bb = make_buf_from(b), bl = make_buf_from(alog), bd = make_buf_from(dtb);
    Buf bbeta = make_buf(size_t(R) * Hv * 4), bg = make_buf(size_t(R) * Hv * 4);
    fill_sentinel(bbeta);
    fill_sentinel(bg);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        GdnGatesArgs g{ba.view(), bb.view(), bl.view(), bd.view(), bbeta.view(), bg.view(), R, Hv, 0, 0};
        return K().gdn_gates(s, g);
    }));
    std::vector<double> rb, rg, gb, gg;
    size_t beta_bf16 = 0;
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t j = 0; j < Hv; ++j) {
            const size_t i = size_t(r) * Hv + j;
            rb.push_back(rAd(sigmoid_d(bf2f(b[i]))));
            const double u = double(bf2f(a[i])) + bf2f(dtb[j]);
            const double sp = u > 20.0 ? u : std::log1p(std::exp(u));
            rg.push_back(-std::exp(double(bf2f(alog[j]))) * sp);
            gb.push_back(bbeta.as<float>()[i]);
            gg.push_back(bg.as<float>()[i]);
            beta_bf16 += f2bf(bbeta.as<float>()[i]) == f2bf(float(gb.back())) && rA(float(gb.back())) == float(gb.back());
        }
    report(beta_bf16 == rb.size(), "beta values are BF16-representable (rA applied; %zu/%zu)", beta_bf16, rb.size());
    check_tol("beta vs FP64 rA(sigmoid(b))", gb, rb, Tol{4e-3, 4e-3});
    check_tol("g vs FP64 (A_log extremes, softplus threshold 20, log1p tail)", gg, rg, Tol{1e-5, 1e-6});
    report(gg[0] == double(-std::exp(4.875f) * 25.0f) || std::fabs(gg[0] - rg[0]) <= 1e-5 * std::fabs(rg[0]),
           "u = 25 > 20 takes the linear branch (g = %.6f, ref %.6f)", gg[0], rg[0]);
    report(gg[2] < 0.0 && std::fabs(gg[2] - rg[2]) <= 1e-5 * std::fabs(rg[2]), "softplus(-60) tail accurate (g = %.6e)",
           gg[2]);
}

// FP64 recurrent oracle (contract §4.3–§4.4); state [Hv][128][128], qkv rows BF16.
void gdn_oracle(const uint16_t* qkv, uint32_t stride, const float* beta, const float* g, uint32_t T, uint32_t hv,
                uint32_t hk, std::vector<double>& S, std::vector<double>* out, bool interleave = true) {
    const uint32_t D = kDk;
    for (uint32_t t = 0; t < T; ++t) {
        const uint16_t* row = qkv + size_t(t) * stride;
        for (uint32_t j = 0; j < hv; ++j) {
            const uint32_t h = interleave ? j / (hv / hk) : j % hk;
            double q[128], k[128], v[128], qs = 0, ks = 0;
            for (uint32_t d = 0; d < D; ++d) {
                q[d] = bf2f(row[h * D + d]);
                k[d] = bf2f(row[hk * D + h * D + d]);
                v[d] = bf2f(row[2 * hk * D + j * D + d]);
                qs += q[d] * q[d];
                ks += k[d] * k[d];
            }
            const double qr = 1.0 / std::sqrt(qs + 1e-6) / std::sqrt(128.0), kr = 1.0 / std::sqrt(ks + 1e-6);
            for (uint32_t d = 0; d < D; ++d) {
                q[d] *= qr;
                k[d] *= kr;
            }
            double* Sj = S.data() + size_t(j) * D * D;
            const double dec = std::exp(double(g[size_t(t) * hv + j])), bt = beta[size_t(t) * hv + j];
            for (size_t i = 0; i < size_t(D) * D; ++i) Sj[i] *= dec;
            for (uint32_t c = 0; c < D; ++c) {
                double kv = 0;
                for (uint32_t r = 0; r < D; ++r) kv += Sj[size_t(r) * D + c] * k[r];
                const double delta = (v[c] - kv) * bt;
                for (uint32_t r = 0; r < D; ++r) Sj[size_t(r) * D + c] += k[r] * delta;
            }
            if (out != nullptr)
                for (uint32_t c = 0; c < D; ++c) {
                    double o = 0;
                    for (uint32_t r = 0; r < D; ++r) o += Sj[size_t(r) * D + c] * q[r];
                    out->push_back(o);
                }
        }
    }
}

// Random post-conv qkv + gates for GDN tests.
struct GdnInputs {
    std::vector<uint16_t> qkv;
    std::vector<float> beta, g;
};

GdnInputs make_gdn_inputs(uint32_t T, uint32_t hv, uint32_t hk, bool with_wipe) {
    GdnInputs in;
    const uint32_t width = 2 * hk * kDk + hv * kDk;
    in.qkv = rand_bf16(size_t(T) * width, -1.0f, 1.0f);
    in.beta.resize(size_t(T) * hv);
    in.g.resize(size_t(T) * hv);
    for (size_t i = 0; i < in.beta.size(); ++i) {
        in.beta[i] = rA(urand(0.05f, 0.95f));
        in.g[i] = -std::exp(urand(-6.0f, 0.0f));
    }
    if (with_wipe)
        for (uint32_t t = 0; t < T; t += 3) in.g[size_t(t) * hv + 1] = -40.0f; // g << 0: state wiped (no clamping)
    return in;
}

void test_gdn_recurrent_replay() {
    std::printf("\n== qw4_gdn_recurrent / qw4_gdn_replay: FP32 state, R = 1..8 rows-exact, commit-by-replay ==\n");
    const uint32_t R = 8, Hv = kHv, Hk = kHk, Wd = kConvDim, TR = gdn_tape_row_bytes(Hk, Hv);
    report(TR == 28928, "tape row = %u B/row/layer (contract: 28,928)", TR);
    GdnInputs in = make_gdn_inputs(R, Hv, Hk, true);
    const size_t SN = size_t(Hv) * kDk * kDk;
    std::vector<float> S0(SN);
    for (auto& v : S0) v = urand(-0.1f, 0.1f);
    Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
    Buf bs8 = make_buf(SN * 4), bo8 = make_buf(size_t(R) * Hv * kDk * 2), tape = make_buf(size_t(R - 1) * TR);
    fill_sentinel(bs8);
    fill_sentinel(bo8);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        GdnRecurrentArgs a{bq.view(), bb.view(), bg.view(), bs0.view(), bs8.view(), bo8.view(), tape.view(), R, Hv, Hk,
                           0, true, true, TR};
        return K().gdn_recurrent(s, a);
    }));
    std::vector<double> S(S0.begin(), S0.end()), out;
    gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), R, Hv, Hk, S, &out);
    report(count_sentinel_u16(bo8.as<uint16_t>(), out.size()) == 0 && count_sentinel_u32(bs8.as<uint32_t>(), SN) == 0,
           "no surviving sentinel (out, state)");
    check_tol("recurrent out vs FP64 (repeat_interleave heads, l2norm eps inside rsqrt)",
              bf16_to_d(bo8.as<uint16_t>(), out.size()), out, Tol{1.5e-2, 6e-3});
    check_tol("recurrent FP32 state vs FP64", f32_to_d(bs8.as<float>(), SN), S, Tol{1e-4, 1e-5});
    {
        std::vector<double> S2(S0.begin(), S0.end()), out2;
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), R, Hv, Hk, S2, &out2, false);
        const TolResult tw = measure_tol(bf16_to_d(bo8.as<uint16_t>(), out.size()), out2, Tol{1.5e-2, 6e-3});
        report(!tw.ok, "head map is repeat_interleave (j / 2), not j %% 16 (wrong-map oracle rel_l2 = %.3e)", tw.rel);
    }
    // Tape contents.
    bool tape_ok = true;
    for (uint32_t r = 0; r + 1 < R; ++r) {
        const uint8_t* tr = tape.as<uint8_t>() + size_t(r) * TR;
        const uint16_t* row = in.qkv.data() + size_t(r) * Wd;
        tape_ok = tape_ok && same_bytes(tr, row + Hk * kDk, Hk * kDk * 2) &&
                  same_bytes(tr + Hk * kDk * 2, row + 2 * Hk * kDk, Hv * kDk * 2) &&
                  same_bytes(tr + (Hk + Hv) * kDk * 2, in.g.data() + size_t(r) * Hv, Hv * 4) &&
                  same_bytes(tr + (Hk + Hv) * kDk * 2 + Hv * 4, in.beta.data() + size_t(r) * Hv, Hv * 4);
    }
    report(tape_ok, "tape rows 0..R-2 hold (k, v, g, beta) bit-exactly");

    // Sequential 1-row decode steps (state carried) -> S^(r), outputs.
    std::vector<std::vector<float>> Ss(R + 1);
    std::vector<std::vector<uint16_t>> os(R);
    Ss[0] = S0;
    Buf sa = make_buf_from(S0), sb = make_buf(SN * 4);
    for (uint32_t r = 0; r < R; ++r) {
        Buf o1 = make_buf(size_t(Hv) * kDk * 2);
        const Buf& si = (r % 2 == 0) ? sa : sb;
        const Buf& so = (r % 2 == 0) ? sb : sa;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnRecurrentArgs a{bq.at(uint64_t(r) * Wd * 2, uint64_t(Wd) * 2), bb.at(uint64_t(r) * Hv * 4, Hv * 4),
                               bg.at(uint64_t(r) * Hv * 4, Hv * 4), si.view(), so.view(), o1.view(), {}, 1, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        os[r] = download<uint16_t>(o1, size_t(Hv) * kDk);
        Ss[r + 1] = download<float>(so, SN);
    }
    size_t bad = 0;
    for (uint32_t RR = 1; RR <= R; ++RR) {
        Buf so = make_buf(SN * 4), oo = make_buf(size_t(RR) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnRecurrentArgs a{bq.view(), bb.view(), bg.view(), bs0.view(), so.view(), oo.view(), {}, RR, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        for (uint32_t r = 0; r < RR; ++r)
            bad += !same_bytes(oo.as<uint16_t>() + size_t(r) * Hv * kDk, os[r].data(), size_t(Hv) * kDk * 2);
        bad += !same_bytes(so.as<float>(), Ss[RR].data(), SN * 4);
    }
    report(bad == 0, "rows-exact R=1..8: outputs + state == R sequential 1-row steps (0 ULP; %zu diffs)", bad);
    // Commit-by-replay.
    size_t rbad = 0;
    for (uint32_t j = 0; j + 1 < R; ++j) {
        Buf so = make_buf(SN * 4);
        fill_sentinel(so);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnReplayArgs a{tape.view(), bs0.view(), so.view(), j + 1, Hv, Hk, TR};
            return K().gdn_replay(s, a);
        }));
        rbad += !same_bytes(so.as<float>(), Ss[j + 1].data(), SN * 4);
    }
    report(rbad == 0, "commit-by-replay: S^(j) for j = 0..R-2 == j+1 sequential decode steps (bitwise; %zu diffs)", rbad);
    report(same_bytes(bs8.as<float>(), Ss[R].data(), SN * 4), "all-accepted flip: verify working state == S^(R-1)");
}

void test_gdn_chunk() {
    std::printf("\n== qw4_gdn_chunk_scan: C = 64 WY/UT prefill, resume_grid_bitwise ==\n");
    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    for (uint32_t T : {1u, 63u, 64u, 65u, 4096u}) {
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = (T == 4096) ? 0.0f : urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf work = make_buf(gdn_chunk_work_bytes(T, Hv)), so = make_buf(SN * 4), bo = make_buf(size_t(T) * Hv * kDk * 2);
        fill_sentinel(so);
        fill_sentinel(bo);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnChunkArgs a{bq.view(), bb.view(), bg.view(), work.view(), bs.view(), so.view(), bo.view(), T, Hv, Hk, 0};
            return K().gdn_chunk(s, a);
        }));
        std::vector<double> S(S0.begin(), S0.end()), out;
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[160];
        report(count_sentinel_u16(bo.as<uint16_t>(), out.size()) == 0, "T=%u: no surviving sentinel", T);
        std::snprintf(nm, sizeof nm, "T=%u chunked out vs FP64 recurrent oracle", T);
        check_tol(nm, bf16_to_d(bo.as<uint16_t>(), out.size()), out, Tol{2e-2, 8e-3});
        std::snprintf(nm, sizeof nm, "T=%u chunked FP32 state vs FP64 recurrent oracle", T);
        check_tol(nm, f32_to_d(so.as<float>(), SN), S, Tol{5e-4, 1e-4});
    }

    // resume_grid_bitwise: conv + gates + chunk, cold 192 == 64 + resumed 128 (and cold 128 == 64 + 64).
    {
        const uint32_t T = 192;
        auto mixed = rand_bf16(size_t(T) * Wd, -1.5f, 1.5f);
        auto cw = rand_bf16(size_t(Wd) * 4, -0.6f, 0.6f);
        auto av = rand_bf16(size_t(T) * Hv, -3.0f, 3.0f), bv = rand_bf16(size_t(T) * Hv, -3.0f, 3.0f);
        auto alog = rand_bf16(Hv, -2.0f, 1.0f), dtb = rand_bf16(Hv, -1.0f, 1.0f);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        std::vector<uint16_t> zc(size_t(3) * Wd, 0);
        Buf bm = make_buf_from(mixed), bcw = make_buf_from(cw), ba = make_buf_from(av), bb = make_buf_from(bv);
        Buf bal = make_buf_from(alog), bdt = make_buf_from(dtb), bs0 = make_buf_from(S0), bz = make_buf_from(zc);
        // Run [t0, t0 + n) from (conv_state_in, S_in): returns out rows, final state, final conv state.
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& cin, const BufferView& st_in, Buf& cout, Buf& sout,
                           Buf& out) -> Status {
            Buf qkv = make_buf(size_t(n) * Wd * 2), beta = make_buf(size_t(n) * Hv * 4), g = make_buf(size_t(n) * Hv * 4);
            Buf work = make_buf(gdn_chunk_work_bytes(n, Hv));
            return run_frame([&](MetalCommandStream& s) {
                GdnConvArgs c{bm.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2), cin, bcw.view(), qkv.view(), cout.view(),
                              {}, n, Wd, 0, 0, false, 0, 0};
                TRY_ST(K().gdn_conv(s, c));
                GdnGatesArgs gg{ba.at(uint64_t(t0) * Hv * 2, uint64_t(n) * Hv * 2), bb.at(uint64_t(t0) * Hv * 2, uint64_t(n) * Hv * 2),
                                bal.view(), bdt.view(), beta.view(), g.view(), n, Hv, 0, 0};
                TRY_ST(K().gdn_gates(s, gg));
                bar(s);
                GdnChunkArgs ch{qkv.view(), beta.view(), g.view(), work.view(), st_in, sout.view(), out.view(), n, Hv, Hk, 0};
                return K().gdn_chunk(s, ch);
            });
        };
        Buf c_cold = make_buf(size_t(3) * Wd * 2), s_cold = make_buf(SN * 4), o_cold = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, T, bz.view(), bs0.view(), c_cold, s_cold, o_cold));
        Buf c1 = make_buf(size_t(3) * Wd * 2), s1 = make_buf(SN * 4), o1 = make_buf(size_t(64) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, 64, bz.view(), bs0.view(), c1, s1, o1));
        Buf c2 = make_buf(size_t(3) * Wd * 2), s2 = make_buf(SN * 4), o2 = make_buf(size_t(128) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(64, 128, c1.view(), s1.view(), c2, s2, o2));
        const size_t ob = size_t(Hv) * kDk * 2;
        const bool ok192 = same_bytes(o_cold.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o_cold.as<uint8_t>() + 64 * ob, o2.as<uint8_t>(), 128 * ob) &&
                           same_bytes(s_cold.as<float>(), s2.as<float>(), SN * 4) &&
                           same_bytes(c_cold.as<uint16_t>(), c2.as<uint16_t>(), size_t(3) * Wd * 2);
        report(ok192, "resume_grid_bitwise: cold 192 == 64 + resumed 128 (outputs, FP32 state, conv state: 0-bit diff)");
        Buf c3 = make_buf(size_t(3) * Wd * 2), s3 = make_buf(SN * 4), o3 = make_buf(size_t(64) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(64, 64, c1.view(), s1.view(), c3, s3, o3));
        Buf c4 = make_buf(size_t(3) * Wd * 2), s4 = make_buf(SN * 4), o4 = make_buf(size_t(128) * Hv * kDk * 2);
        REQUIRE_OK(run_seg(0, 128, bz.view(), bs0.view(), c4, s4, o4));
        const bool ok128 = same_bytes(o4.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o4.as<uint8_t>() + 64 * ob, o3.as<uint8_t>(), 64 * ob) &&
                           same_bytes(s4.as<float>(), s3.as<float>(), SN * 4);
        report(ok128, "resume_grid_bitwise: cold 128 == 64 + resumed 64 (0-bit diff)");

        // Prefill -> decode continuation: recurrent step at t = 192 from the chunked state vs FP64.
        auto extra = make_gdn_inputs(1, Hv, Hk, false);
        Buf eq = make_buf_from(extra.qkv), eb = make_buf_from(extra.beta), eg = make_buf_from(extra.g);
        Buf so = make_buf(SN * 4), oo = make_buf(size_t(Hv) * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnRecurrentArgs a{eq.view(), eb.view(), eg.view(), s_cold.view(), so.view(), oo.view(), {}, 1, Hv, Hk, 0,
                               true, false, 0};
            return K().gdn_recurrent(s, a);
        }));
        // FP64 oracle over the same post-conv inputs: recompute them with the GPU conv/gates (deterministic).
        Buf qa = make_buf(size_t(T) * Wd * 2), ba2 = make_buf(size_t(T) * Hv * 4), ga2 = make_buf(size_t(T) * Hv * 4);
        Buf cs = make_buf(size_t(3) * Wd * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnConvArgs c{bm.view(), bz.view(), bcw.view(), qa.view(), cs.view(), {}, T, Wd, 0, 0, false, 0, 0};
            TRY_ST(K().gdn_conv(s, c));
            GdnGatesArgs gg{ba.view(), bb.view(), bal.view(), bdt.view(), ba2.view(), ga2.view(), T, Hv, 0, 0};
            return K().gdn_gates(s, gg);
        }));
        std::vector<double> S(S0.begin(), S0.end()), o_ref;
        gdn_oracle(qa.as<uint16_t>(), Wd, ba2.as<float>(), ga2.as<float>(), T, Hv, Hk, S, nullptr);
        gdn_oracle(extra.qkv.data(), Wd, extra.beta.data(), extra.g.data(), 1, Hv, Hk, S, &o_ref);
        check_tol("prefill (chunked 192) -> decode step continuation vs FP64", bf16_to_d(oo.as<uint16_t>(), o_ref.size()),
                  o_ref, Tol{2e-2, 8e-3});
        check_tol("continuation state vs FP64", f32_to_d(so.as<float>(), SN), S, Tol{5e-4, 1e-4});
    }
}

// =========================================================================================================
// 5. QSA indexer + attention
// =========================================================================================================
constexpr uint32_t kQd = 128;

// Contract §6.4 compressed key oracle (CPU twin of the BF16 pipeline; RoPE cos/sin via libm).
std::vector<uint16_t> qsa_key_twin(const uint16_t* k4[4], const std::vector<uint16_t>& wn, uint32_t pos,
                                   const std::vector<float>& inv, bool norm_before_mean = false) {
    float kb[kQd];
    if (!norm_before_mean) {
        for (uint32_t d = 0; d < kQd; ++d) {
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = s + bf2f(k4[i][d]);
            kb[d] = rA(s * 0.25f);
        }
    } else {
        float acc[kQd] = {};
        for (int i = 0; i < 4; ++i) {
            double ss = 0;
            for (uint32_t d = 0; d < kQd; ++d) ss += double(bf2f(k4[i][d])) * bf2f(k4[i][d]);
            const float rs = float(1.0 / std::sqrt(ss / kQd + 1e-6));
            for (uint32_t d = 0; d < kQd; ++d) acc[d] += rA((bf2f(k4[i][d]) * rs) * (1.0f + bf2f(wn[d])));
        }
        for (uint32_t d = 0; d < kQd; ++d) kb[d] = rA(acc[d] * 0.25f);
    }
    float kn[kQd];
    if (!norm_before_mean) {
        float part[128] = {};
        for (uint32_t d = 0; d < kQd; ++d) part[d] = kb[d] * kb[d];
        const float tot = ((tree32(part) + tree32(part + 32)) + tree32(part + 64)) + tree32(part + 96);
        const float rs = float(1.0 / std::sqrt(double(tot / 128.0f + 1e-6f)));
        for (uint32_t d = 0; d < kQd; ++d) kn[d] = rA((kb[d] * rs) * (1.0f + bf2f(wn[d])));
    } else {
        std::memcpy(kn, kb, sizeof kn);
    }
    std::vector<uint16_t> out(kQd);
    for (uint32_t i = 0; i < 32; ++i) {
        const float th = float(pos) * inv[i];
        const float c = rA(float(std::cos(double(th)))), s = rA(float(std::sin(double(th))));
        out[i] = f2bf(rA(kn[i] * c) + rA(-kn[i + 32] * s));
        out[i + 32] = f2bf(rA(kn[i + 32] * c) + rA(kn[i] * s));
    }
    for (uint32_t d = 64; d < kQd; ++d) out[d] = f2bf(kn[d]);
    return out;
}

void test_qsa_compress_tail() {
    std::printf("\n== QSA compressed keys: mean-before-norm, group-start RoPE, QSA_TAIL ring + rollback ==\n");
    const uint32_t N = 48;
    auto inv = host_inv_freq();
    auto wn = rand_bf16(kQd, -0.3f, 0.3f);
    std::vector<uint16_t> kr(size_t(N) * kQd);
    const float mag[4] = {1.0f, 64.0f, 1.0f / 64.0f, 8.0f};
    for (uint32_t p = 0; p < N; ++p)
        for (uint32_t d = 0; d < kQd; ++d) kr[size_t(p) * kQd + d] = f2bf(urand(-1.0f, 1.0f) * mag[(p * 7 + d / 32) % 4]);
    Buf bk = make_buf_from(kr), bw = make_buf_from(wn), bi = make_buf_from(inv);
    const uint32_t G = N / 4;

    // Sequential decode: compress (if a group completes) then tail commit, one position per frame.
    Buf pool_seq = make_buf(size_t(G) * kQd * 2), tail_seq = make_buf(4 * kQd * 2);
    fill_sentinel(pool_seq);
    std::vector<std::vector<uint16_t>> tails(N + 1);
    tails[0] = download<uint16_t>(tail_seq, 4 * kQd);
    auto step = [&](const Buf& pool, const Buf& tail, uint32_t pos0, uint32_t rows, uint32_t accepted,
                    const BufferView& krows) {
        return run_frame([&](MetalCommandStream& s) {
            QsaCompressArgs c{krows, tail.view(), bw.view(), bi.view(), pool.view(), pos0, rows, 0, kRmsEps};
            TRY_ST(K().qsa_compress(s, c));
            bar(s);
            QsaTailCommitArgs t{krows, tail.view(), pos0, accepted, 0};
            return K().qsa_tail_commit(s, t);
        });
    };
    for (uint32_t p = 0; p < N; ++p) {
        REQUIRE_OK(step(pool_seq, tail_seq, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        tails[p + 1] = download<uint16_t>(tail_seq, 4 * kQd);
    }
    std::vector<uint16_t> twin, nbm, late;
    std::vector<double> ref;
    for (uint32_t g = 0; g < G; ++g) {
        const uint16_t* k4[4] = {&kr[(4 * g) * kQd], &kr[(4 * g + 1) * kQd], &kr[(4 * g + 2) * kQd], &kr[(4 * g + 3) * kQd]};
        auto t = qsa_key_twin(k4, wn, 4 * g, inv);
        auto a = qsa_key_twin(k4, wn, 4 * g, inv, true);
        auto l = qsa_key_twin(k4, wn, 4 * g + 3, inv);
        twin.insert(twin.end(), t.begin(), t.end());
        nbm.insert(nbm.end(), a.begin(), a.end());
        late.insert(late.end(), l.begin(), l.end());
        // FP64 oracle.
        double kb[kQd], ss = 0;
        for (uint32_t d = 0; d < kQd; ++d) {
            double s = 0;
            for (int i = 0; i < 4; ++i) s += bf2f(k4[i][d]);
            kb[d] = rAd(s / 4.0);
            ss += kb[d] * kb[d];
        }
        const double rs = 1.0 / std::sqrt(ss / kQd + 1e-6);
        double kn[kQd];
        for (uint32_t d = 0; d < kQd; ++d) kn[d] = rAd(kb[d] * rs * (1.0 + bf2f(wn[d])));
        std::vector<double> o(kQd);
        for (uint32_t i = 0; i < 32; ++i) {
            const double th = double(float(4 * g) * inv[i]);
            const double c = rAd(std::cos(th)), s = rAd(std::sin(th));
            o[i] = rAd(rAd(kn[i] * c) + rAd(-kn[i + 32] * s));
            o[i + 32] = rAd(rAd(kn[i + 32] * c) + rAd(kn[i] * s));
        }
        for (uint32_t d = 64; d < kQd; ++d) o[d] = kn[d];
        ref.insert(ref.end(), o.begin(), o.end());
    }
    const uint16_t* pool = pool_seq.as<uint16_t>();
    report(count_sentinel_u16(pool, size_t(G) * kQd) == 0, "every completed group written (no sentinel)");
    check_tol("compressed keys vs FP64 (mean-before-norm, RoPE at 4g)", bf16_to_d(pool, ref.size()), ref, Tol{1e-2, 4e-3});
    check_twin("compressed keys == contract twin", pool, twin.data(), twin.size(), 1, 0.99);
    const BitCmp cn = cmp_bf16(pool, nbm.data(), twin.size()), cl = cmp_bf16(pool, late.data(), twin.size());
    report(cn.mism > twin.size() / 2, "mean-BEFORE-norm: norm-before-mean variant differs on %zu/%zu", cn.mism, twin.size());
    report(cl.mism > twin.size() / 8, "group-START RoPE: RoPE at 4g+3 differs on %zu/%zu", cl.mism, twin.size());
    bool tail_ok = true;
    for (uint32_t p = 0; p < N; ++p) tail_ok = tail_ok && same_bytes(tails[p + 1].data() + (p % 4) * kQd, &kr[size_t(p) * kQd], kQd * 2);
    report(tail_ok, "QSA_TAIL ring slot p %% 4 holds raw k of position p");

    // Speculative verify with garbage rejected rows, commit a prefix, continue: == never-speculated run.
    for (uint32_t pos0 : {21u, 14u, 3u}) {
        for (uint32_t acc : {1u, 2u, 5u}) {
            Buf pool = make_buf(size_t(G) * kQd * 2), tail = make_buf(4 * kQd * 2);
            for (uint32_t p = 0; p < pos0; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
            std::vector<uint16_t> spec(size_t(8) * kQd);
            std::memcpy(spec.data(), &kr[size_t(pos0) * kQd], size_t(acc) * kQd * 2);
            for (size_t i = size_t(acc) * kQd; i < spec.size(); ++i) spec[i] = f2bf(urand(-50.0f, 50.0f)); // garbage drafts
            Buf bspec = make_buf_from(spec);
            REQUIRE_OK(step(pool, tail, pos0, 8, acc, bspec.view()));
            for (uint32_t p = pos0 + acc; p < N; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
            report(same_bytes(pool.as<uint16_t>(), pool_seq.as<uint16_t>(), size_t(G) * kQd * 2) &&
                       same_bytes(tail.as<uint16_t>(), tail_seq.as<uint16_t>(), 4 * kQd * 2),
                   "rollback: verify 8 rows @%u, accept %u, continue -> pool + tail bitwise == sequential", pos0, acc);
        }
    }
    // All-accepted 8-row verify (groups completing mid-verify) == sequential.
    {
        Buf pool = make_buf(size_t(G) * kQd * 2), tail = make_buf(4 * kQd * 2);
        for (uint32_t p = 0; p < 13; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        REQUIRE_OK(step(pool, tail, 13, 8, 8, bk.at(uint64_t(13) * kQd * 2, 8 * kQd * 2)));
        for (uint32_t p = 21; p < N; ++p) REQUIRE_OK(step(pool, tail, p, 1, 1, bk.at(uint64_t(p) * kQd * 2, kQd * 2)));
        report(same_bytes(pool.as<uint16_t>(), pool_seq.as<uint16_t>(), size_t(G) * kQd * 2) &&
                   same_bytes(tail.as<uint16_t>(), tail_seq.as<uint16_t>(), 4 * kQd * 2),
               "rows-exact compress: 8-row verify @13 (groups 3, 4 complete mid-verify) == sequential");
    }
}

// Stable (score desc, g asc) top-budget of the GPU scores; returns ascending group ids.
std::vector<int> topk_ref(const float* scores, uint32_t cg, uint32_t budget) {
    std::vector<int> ord(cg);
    std::iota(ord.begin(), ord.end(), 0);
    if (cg <= budget) return ord;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    ord.resize(budget);
    std::sort(ord.begin(), ord.end());
    return ord;
}

struct QsaRun {
    std::vector<float> scores;
    std::vector<int> sel;
    std::vector<uint32_t> cnt;
};

QsaRun run_qsa(const Buf& q, const Buf& pool, uint32_t pos0, uint32_t rows, uint32_t q_row_off_rows = 0) {
    QsaRun out;
    const uint32_t ng = (pos0 + rows) / 4;
    Buf sc = make_buf(size_t(rows) * ng * 4), sel = make_buf(size_t(rows) * kQsaBudgetGroups * 4), cnt = make_buf(rows * 4);
    fill_sentinel(sc);
    fill_sentinel(sel);
    fill_sentinel(cnt);
    const Status st = run_frame([&](MetalCommandStream& s) {
        QsaScoreArgs a{q.from(uint64_t(q_row_off_rows) * 4 * kQd * 2), pool.view(), sc.view(), rows, pos0, 4, 0, kQd, ng};
        TRY_ST(K().qsa_score(s, a));
        bar(s);
        QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), rows, pos0, kQsaBudgetGroups, ng, 0};
        return K().qsa_topk(s, t);
    });
    if (!st.ok()) {
        report(false, "run_qsa: %s", st.message.c_str());
        return out;
    }
    out.scores = download<float>(sc, size_t(rows) * ng);
    out.sel = download<int>(sel, size_t(rows) * kQsaBudgetGroups);
    out.cnt = download<uint32_t>(cnt, rows);
    return out;
}

void test_qsa_index() {
    std::printf("\n== qw4_qsa_index (score + exact top-512): dense t = 2050 vs sparse t = 2051, ties -> lower g ==\n");
    const uint32_t G = 513;
    std::vector<uint16_t> pool = rand_bf16(size_t(G) * kQd, 0.1f, 1.0f);
    for (uint32_t d = 0; d < kQd; ++d) pool[size_t(512) * kQd + d] = f2bf(urand(-1.0f, -0.1f)); // group 512 scores 0
    auto q = rand_bf16(size_t(2) * 4 * kQd, 0.1f, 1.0f);
    Buf bp = make_buf_from(pool), bq = make_buf_from(q);
    QsaRun r0 = run_qsa(bq, bp, 2050, 1);
    QsaRun r1 = run_qsa(bq, bp, 2051, 1, 1);
    QsaRun r2 = run_qsa(bq, bp, 2050, 2);
    if (r0.sel.empty() || r1.sel.empty() || r2.sel.empty()) return;
    bool dense = r0.cnt[0] == 512;
    for (uint32_t i = 0; i < 512 && dense; ++i) dense = r0.sel[i] == int(i);
    report(dense, "t = 2050: cg = 512 <= budget -> all 512 groups selected, V(t) = {0..2050} (%u groups, |V| = %u)",
           r0.cnt[0], 4 * r0.cnt[0] + (2051 - 4 * 512));
    bool sparse = r1.cnt[0] == 512;
    for (uint32_t i = 0; i < 512 && sparse; ++i) sparse = r1.sel[i] == int(i);
    report(sparse, "t = 2051: cg = 513 > budget -> sparse; losing group 512 (tokens 2048..2051, incl. t itself) "
                   "excluded, |V| = 2048 + ((t+1) mod 4) = %u", 4 * r1.cnt[0] + (2052 - 4 * 513));
    report(r1.scores[512] == 0.0f, "ReLU: all-negative group key scores exactly 0 (got %g)", double(r1.scores[512]));
    report(r2.cnt[0] == r0.cnt[0] && r2.cnt[1] == r1.cnt[0] &&
               same_bytes(r2.sel.data(), r0.sel.data(), kQsaBudgetGroups * 4) &&
               same_bytes(r2.sel.data() + kQsaBudgetGroups, r1.sel.data(), kQsaBudgetGroups * 4) &&
               same_bytes(r2.scores.data(), r0.scores.data(), 512 * 4) &&
               same_bytes(r2.scores.data() + 513, r1.scores.data(), 513 * 4),
           "rows-exact: R=2 @2050 rows == separate 1-row calls (scores + selection)");
    // Score accuracy vs FP64.
    {
        std::vector<double> ref, got;
        for (uint32_t g = 0; g < 513; ++g) {
            double tot = 0;
            for (uint32_t h = 0; h < 4; ++h) {
                double dot = 0;
                for (uint32_t d = 0; d < kQd; ++d) dot += double(bf2f(q[size_t(4 + h) * kQd + d])) * bf2f(pool[size_t(g) * kQd + d]);
                tot += std::max(dot, 0.0);
            }
            ref.push_back(tot / std::sqrt(128.0));
            got.push_back(r1.scores[g]);
        }
        check_tol("indexer scores sum_h ReLU(q_h . k) / sqrt(128) vs FP64", got, ref, Tol{1e-3, 2e-4});
    }
    // Ties at the budget boundary: groups 0..509 strong, 510..519 identical keys, rest weak.
    {
        const uint32_t G2 = 600;
        std::vector<uint16_t> p2(size_t(G2) * kQd);
        auto tie = rand_bf16(kQd, 0.2f, 0.4f);
        for (uint32_t g = 0; g < G2; ++g)
            for (uint32_t d = 0; d < kQd; ++d)
                p2[size_t(g) * kQd + d] = (g >= 510 && g < 520) ? tie[d]
                                          : g < 510             ? f2bf(urand(0.5f, 1.0f))
                                                                : f2bf(urand(0.0f, 0.15f));
        Buf bp2 = make_buf_from(p2);
        QsaRun rt = run_qsa(bq, bp2, 4 * G2 - 1, 1);
        if (rt.sel.empty()) return;
        auto ref = topk_ref(rt.scores.data(), G2, 512);
        bool ok = rt.cnt[0] == 512 && same_bytes(rt.sel.data(), ref.data(), 512 * 4);
        report(ok && rt.sel[510] == 510 && rt.sel[511] == 511,
               "tie at the budget boundary (10 equal groups 510..519) -> lower g wins {510, 511}");
    }
    // Randomised with many duplicate scores; R = 8 rows crossing group completions.
    {
        const uint32_t G3 = 900, R = 8, pos0 = 3590;
        std::vector<uint16_t> p3(size_t(G3) * kQd);
        std::vector<std::vector<uint16_t>> protos;
        for (int i = 0; i < 6; ++i) protos.push_back(rand_bf16(kQd, -0.5f, 1.0f));
        for (uint32_t g = 0; g < G3; ++g) {
            const auto& pr = protos[size_t(irand(0, 5))];
            std::memcpy(&p3[size_t(g) * kQd], pr.data(), kQd * 2);
        }
        auto q3 = rand_bf16(size_t(R) * 4 * kQd, -0.5f, 1.0f);
        Buf bp3 = make_buf_from(p3), bq3 = make_buf_from(q3);
        QsaRun rr = run_qsa(bq3, bp3, pos0, R);
        if (rr.sel.empty()) return;
        const uint32_t ng = (pos0 + R) / 4;
        size_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t cg = (pos0 + r + 1) / 4;
            auto ref = topk_ref(rr.scores.data() + size_t(r) * ng, cg, 512);
            bad += rr.cnt[r] != ref.size() || !same_bytes(rr.sel.data() + size_t(r) * 512, ref.data(), ref.size() * 4);
            for (uint32_t g = cg; g < ng; ++g) bad += rr.scores[size_t(r) * ng + g] != -INFINITY;
        }
        report(bad == 0, "exact selected set == stable (score desc, g asc) sort on 8 rows with heavy ties; groups "
                         ">= cg(t) score -inf (%zu diffs)", bad);
        size_t rbad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            QsaRun one = run_qsa(bq3, bp3, pos0 + r, 1, r);
            if (one.sel.empty()) return;
            const uint32_t cg = (pos0 + r + 1) / 4;
            rbad += one.cnt[0] != rr.cnt[r] || !same_bytes(one.sel.data(), rr.sel.data() + size_t(r) * 512, rr.cnt[r] * 4) ||
                    !same_bytes(one.scores.data(), rr.scores.data() + size_t(r) * ng, size_t(cg) * 4);
        }
        report(rbad == 0, "rows-exact: R=8 indexer rows == 1-row calls at pos0 + r (%zu diffs)", rbad);
    }
}

// Paged KV test fixture.
struct KvFixture {
    uint32_t H = 16, Hk = 2, Dh = 256, PT = 64, npos = 0, npages = 0;
    std::vector<int> page_table;
    std::vector<uint16_t> K, V; // logical [pos][Hk][Dh]
    Buf kpool, vpool, pt;
};

KvFixture make_kv(uint32_t npos, uint32_t extra_pages) {
    KvFixture f;
    f.npos = npos;
    f.npages = (npos + f.PT - 1) / f.PT + extra_pages;
    f.page_table.resize(f.npages);
    std::iota(f.page_table.begin(), f.page_table.end(), 0);
    std::shuffle(f.page_table.begin(), f.page_table.end(), g_rng);
    f.K = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    f.V = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    const size_t page_elems = size_t(f.PT) * f.Hk * f.Dh;
    f.kpool = make_buf(f.npages * page_elems * 2);
    f.vpool = make_buf(f.npages * page_elems * 2);
    f.pt = make_buf_from(f.page_table);
    return f;
}

// Write positions [0, n) of the fixture directly into the pools (host).
void kv_host_write(const KvFixture& f, uint32_t n, uint16_t* kp, uint16_t* vp) {
    const size_t row = size_t(f.Hk) * f.Dh;
    for (uint32_t p = 0; p < n; ++p) {
        const size_t a = (size_t(uint32_t(f.page_table[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(kp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(vp + a, &f.V[size_t(p) * row], row * 2);
    }
}

// FP64 gated attention oracle over an explicit visible list.
void attn_oracle(const KvFixture& f, const uint16_t* qg, uint32_t qg_stride_head, const std::vector<uint32_t>& vis,
                 uint32_t h, std::vector<double>& out) {
    const uint32_t Dh = f.Dh, kvh = h / (f.H / f.Hk);
    const uint16_t* q = qg + size_t(h) * qg_stride_head;
    const uint16_t* gt = q + Dh;
    std::vector<double> s(vis.size());
    double m = -INFINITY;
    for (size_t i = 0; i < vis.size(); ++i) {
        const uint16_t* k = &f.K[(size_t(vis[i]) * f.Hk + kvh) * Dh];
        double d = 0;
        for (uint32_t e = 0; e < Dh; ++e) d += double(bf2f(q[e])) * bf2f(k[e]);
        s[i] = d / std::sqrt(double(Dh));
        m = std::max(m, s[i]);
    }
    double l = 0;
    for (auto& v : s) l += (v = std::exp(v - m));
    for (uint32_t e = 0; e < Dh; ++e) {
        double o = 0;
        for (size_t i = 0; i < vis.size(); ++i) o += s[i] * bf2f(f.V[(size_t(vis[i]) * f.Hk + kvh) * Dh + e]);
        out.push_back(rAd(rAd(o / l) * rAd(sigmoid_d(bf2f(gt[e])))));
    }
}

AttnArgs attn_args(const KvFixture& f, const Buf& qg, const Buf& out, uint32_t pos0, uint32_t rows, uint32_t qrow0,
                   const BufferView& kp, const BufferView& vp) {
    AttnArgs a{};
    const uint32_t qgs = f.H * 2 * f.Dh;
    a.q = qg.from(uint64_t(qrow0) * qgs * 2);
    a.gate = qg.from(uint64_t(qrow0) * qgs * 2 + uint64_t(f.Dh) * 2);
    a.k_pool = kp; a.v_pool = vp; a.page_table = f.pt.view(); a.out = out.view();
    a.rows = rows; a.pos0 = pos0; a.heads = f.H; a.hk = f.Hk; a.head_dim = f.Dh; a.page_tokens = f.PT;
    a.q_row_stride = qgs; a.q_head_stride = 2 * f.Dh; a.g_row_stride = qgs; a.g_head_stride = 2 * f.Dh;
    return a;
}

void test_attention() {
    std::printf("\n== qw4_attn_decode / qw4_attn_ref: paged BF16 KV, H = 16, Hk = 2 (GQA 8:1), head_dim 256 ==\n");
    const uint32_t R = 8;
    for (int sparse = 0; sparse < 2; ++sparse) {
        const uint32_t pos0 = sparse ? 2051 : 300;
        KvFixture f = make_kv(pos0 + R, 1);
        const uint32_t qgs = f.H * 2 * f.Dh, row = f.Hk * f.Dh, HD = f.H * f.Dh;
        kv_host_write(f, pos0, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        auto qg = rand_bf16(size_t(R) * qgs, -1.0f, 1.0f);
        for (size_t i = 0; i < qg.size(); ++i)
            if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f); // sharper softmax
        Buf bqg = make_buf_from(qg);
        Buf bk = make_buf_from(std::vector<uint16_t>(f.K.begin() + ptrdiff_t(size_t(pos0) * row), f.K.end()));
        Buf bv = make_buf_from(std::vector<uint16_t>(f.V.begin() + ptrdiff_t(size_t(pos0) * row), f.V.end()));
        // Selection (sparse): random compressed keys + indexer q.
        Buf sel = make_buf(size_t(R) * kQsaBudgetGroups * 4), cnt = make_buf(R * 4);
        std::vector<std::vector<uint32_t>> visible(R);
        if (sparse) {
            const uint32_t ng = (pos0 + R) / 4;
            Buf pool = make_buf_from(rand_bf16(size_t(ng) * kQd, -1.0f, 1.0f));
            Buf iq = make_buf_from(rand_bf16(size_t(R) * 4 * kQd, -1.0f, 1.0f));
            Buf sc = make_buf(size_t(R) * ng * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                QsaScoreArgs a{iq.view(), pool.view(), sc.view(), R, pos0, 4, 0, kQd, ng};
                TRY_ST(K().qsa_score(s, a));
                bar(s);
                QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), R, pos0, kQsaBudgetGroups, ng, 0};
                return K().qsa_topk(s, t);
            }));
            size_t sbad = 0;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t t = pos0 + r, cg = (t + 1) / 4;
                auto ref = topk_ref(sc.as<float>() + size_t(r) * ng, cg, 512);
                sbad += !same_bytes(sel.as<int>() + size_t(r) * 512, ref.data(), ref.size() * 4);
                for (int g : ref)
                    for (uint32_t o = 0; o < 4; ++o) visible[r].push_back(4 * uint32_t(g) + o);
                for (uint32_t p = 4 * cg; p <= t; ++p) visible[r].push_back(p);
            }
            report(sbad == 0, "sparse regime selection exact (t = %u..%u)", pos0, pos0 + R - 1);
            report(visible[0].size() == 2048 + ((pos0 + 1) % 4), "|V(t=%u)| = %zu = 2048 + ((t+1) mod 4)", pos0,
                   visible[0].size());
        } else {
            for (uint32_t r = 0; r < R; ++r)
                for (uint32_t p = 0; p <= pos0 + r; ++p) visible[r].push_back(p);
        }
        Buf out = make_buf(size_t(R) * HD * 2), outr = make_buf(size_t(R) * HD * 2);
        fill_sentinel(out);
        fill_sentinel(outr);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            KvAppendArgs ka{bk.view(), bv.view(), f.pt.view(), f.kpool.view(), f.vpool.view(), R, pos0, f.Hk, f.Dh, f.PT, 0, 0};
            TRY_ST(K().kv_append(s, ka));
            bar(s);
            AttnArgs a = attn_args(f, bqg, out, pos0, R, 0, f.kpool.view(), f.vpool.view());
            a.sparse = sparse != 0; a.sel = sel.view(); a.sel_count = cnt.view();
            TRY_ST(K().attn_decode(s, a));
            a.out = outr.view();
            return K().attn_ref(s, a);
        }));
        // kv_append addressing: pools now match a host write of all positions.
        {
            Buf kh = make_buf(f.kpool.bytes()), vh = make_buf(f.vpool.bytes());
            kv_host_write(f, pos0 + R, kh.as<uint16_t>(), vh.as<uint16_t>());
            report(same_bytes(kh.as<uint8_t>(), f.kpool.as<uint8_t>(), f.kpool.bytes()) &&
                       same_bytes(vh.as<uint8_t>(), f.vpool.as<uint8_t>(), f.vpool.bytes()),
                   "%s: qw4_kv_append paged writes == host paged layout (shuffled page table)", sparse ? "sparse" : "dense");
        }
        std::vector<double> ref;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, visible[r], h, ref);
        const char* nm = sparse ? "sparse (QSA)" : "dense";
        char b[200];
        report(count_sentinel_u16(out.as<uint16_t>(), ref.size()) == 0, "%s: no surviving sentinel", nm);
        std::snprintf(b, sizeof b, "%s attn_decode (online softmax + sigmoid gate) vs FP64 @t=%u..%u", nm, pos0, pos0 + R - 1);
        check_tol(b, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        std::snprintf(b, sizeof b, "%s attn_ref (two-pass softmax) vs FP64", nm);
        check_tol(b, bf16_to_d(outr.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        const BitCmp pr = cmp_bf16(out.as<uint16_t>(), outr.as<uint16_t>(), ref.size());
        report(pr.max_ulp <= 2, "%s: attn_ref vs attn_decode parity (max %d BF16 ULP, %zu/%zu differ)", nm, pr.max_ulp,
               pr.mism, ref.size());
        // Rows-exact (KV of all rows already appended).
        std::vector<std::vector<uint16_t>> one(R);
        for (uint32_t r = 0; r < R; ++r) {
            Buf o1 = make_buf(size_t(HD) * 2);
            Buf s1 = make_buf(kQsaBudgetGroups * 4), c1 = make_buf(4);
            std::memcpy(s1.as<int>(), sel.as<int>() + size_t(r) * 512, 512 * 4);
            c1.as<uint32_t>()[0] = cnt.as<uint32_t>()[r];
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnArgs a = attn_args(f, bqg, o1, pos0 + r, 1, r, f.kpool.view(), f.vpool.view());
                a.sparse = sparse != 0; a.sel = s1.view(); a.sel_count = c1.view();
                return K().attn_decode(s, a);
            }));
            one[r] = download<uint16_t>(o1, HD);
        }
        size_t bad = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            Buf o = make_buf(size_t(RR) * HD * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnArgs a = attn_args(f, bqg, o, pos0, RR, 0, f.kpool.view(), f.vpool.view());
                a.sparse = sparse != 0; a.sel = sel.view(); a.sel_count = cnt.view();
                return K().attn_decode(s, a);
            }));
            for (uint32_t r = 0; r < RR; ++r) bad += !same_bytes(o.as<uint16_t>() + size_t(r) * HD, one[r].data(), HD * 2);
        }
        report(bad == 0, "%s: rows-exact R=1..8 attn_decode == 1-row decode at pos0 + r (0 ULP; %zu bad rows)", nm, bad);
    }
    // attn_ref as a causal prefill kernel (T = 40 rows from position 0) vs FP64.
    {
        const uint32_t T = 40;
        KvFixture f = make_kv(T, 0);
        kv_host_write(f, T, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
        auto qg = rand_bf16(size_t(T) * qgs, -2.0f, 2.0f);
        Buf bqg = make_buf_from(qg), out = make_buf(size_t(T) * HD * 2);
        fill_sentinel(out);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().attn_ref(s, attn_args(f, bqg, out, 0, T, 0, f.kpool.view(), f.vpool.view()));
        }));
        std::vector<double> ref;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> vis(t + 1);
            std::iota(vis.begin(), vis.end(), 0u);
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(t) * qgs, 2 * f.Dh, vis, h, ref);
        }
        check_tol("attn_ref causal prefill (T = 40, t = 0 sees only itself) vs FP64",
                  bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
    }
}

void test_attention_ulong() {
    std::printf("\n== qw4_attn_decode 64-bit addressing: KV page beyond 2^32 elements (> 8 GiB pool) ==\n");
    KvFixture f = make_kv(260, 0); // 5 pages
    const uint32_t pos0 = 256, R = 4;
    const uint64_t page_elems = uint64_t(f.PT) * f.Hk * f.Dh, page_bytes = page_elems * 2;
    const uint64_t P0 = (uint64_t(1) << 32) / page_elems + 4; // even page id; element offset > 2^32
    const uint64_t big_pages = P0 + 2 * f.npages + 2;
    const uint64_t big_bytes = big_pages * page_bytes;
    MetalBuffer big;
    const Status st = g_gpu->dev->alloc_unwired_shared(big_bytes, &big);
    if (!st.ok() || big.host_ptr == nullptr) {
        skip("could not allocate %.2f GiB unwired KV pool (%s) — 64-bit addressing NOT verified on this machine",
             double(big_bytes) / double(1ull << 30), st.message.c_str());
        return;
    }
    // Big pool: K at page P0 + 2i, V at the following page (v_pool view = big + 1 page).
    std::vector<int> pt_big(f.npages);
    for (uint32_t i = 0; i < f.npages; ++i) pt_big[i] = int(P0 + 2 * i);
    report(uint64_t(pt_big[0]) * page_elems > (uint64_t(1) << 32),
           "first KV element offset %" PRIu64 " > 2^32 (pool %.2f GiB)", uint64_t(pt_big[0]) * page_elems,
           double(big_bytes) / double(1ull << 30));
    const size_t row = size_t(f.Hk) * f.Dh;
    uint16_t* bp = static_cast<uint16_t*>(big.host_ptr);
    for (uint32_t p = 0; p < pos0; ++p) {
        const uint64_t a = (uint64_t(uint32_t(pt_big[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(bp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(bp + a + page_elems, &f.V[size_t(p) * row], row * 2);
    }
    kv_host_write(f, pos0, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
    Buf ptb = make_buf_from(pt_big);
    const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
    auto qg = rand_bf16(size_t(R) * qgs, -2.0f, 2.0f);
    Buf bqg = make_buf_from(qg);
    Buf bk = make_buf_from(std::vector<uint16_t>(f.K.begin() + ptrdiff_t(size_t(pos0) * row), f.K.end()));
    Buf bv = make_buf_from(std::vector<uint16_t>(f.V.begin() + ptrdiff_t(size_t(pos0) * row), f.V.end()));
    Buf o_small = make_buf(size_t(R) * HD * 2), o_big = make_buf(size_t(R) * HD * 2);
    fill_sentinel(o_small);
    fill_sentinel(o_big);
    const BufferView kbig = big.view(0, big_bytes - page_bytes), vbig = big.view(page_bytes, big_bytes - page_bytes);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        KvAppendArgs ka{bk.view(), bv.view(), f.pt.view(), f.kpool.view(), f.vpool.view(), R, pos0, f.Hk, f.Dh, f.PT, 0, 0};
        TRY_ST(K().kv_append(s, ka));
        ka.page_table = ptb.view(); ka.k_pool = kbig; ka.v_pool = vbig;
        TRY_ST(K().kv_append(s, ka));
        bar(s);
        TRY_ST(K().attn_decode(s, attn_args(f, bqg, o_small, pos0, R, 0, f.kpool.view(), f.vpool.view())));
        AttnArgs a = attn_args(f, bqg, o_big, pos0, R, 0, kbig, vbig);
        a.page_table = ptb.view();
        return K().attn_decode(s, a);
    }));
    bool appended = true;
    for (uint32_t p = pos0; p < pos0 + R; ++p) {
        const uint64_t a = (uint64_t(uint32_t(pt_big[p / f.PT])) * f.PT + p % f.PT) * row;
        appended = appended && same_bytes(bp + a, &f.K[size_t(p) * row], row * 2) &&
                   same_bytes(bp + a + page_elems, &f.V[size_t(p) * row], row * 2);
    }
    report(appended, "qw4_kv_append wrote rows beyond the 2^32-element boundary at the exact 64-bit address");
    std::vector<double> ref;
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<uint32_t> vis(pos0 + r + 1);
        std::iota(vis.begin(), vis.end(), 0u);
        for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, vis, h, ref);
    }
    check_tol("attn_decode on the > 8 GiB pool vs FP64", bf16_to_d(o_big.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
    report(same_bytes(o_big.as<uint16_t>(), o_small.as<uint16_t>(), ref.size() * 2),
           "pages at element offset > 2^32 give bit-identical attention to the same data at low addresses");
}

// =========================================================================================================
// 6. PLE
// =========================================================================================================
uint64_t splitmix64(uint64_t v) {
    v = v + 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

bool is_prime_u64(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

// Literal contract §5.2 definition (seg_start / shifted_s over the full history).
std::vector<uint32_t> ple_ids_literal(const std::vector<int>& ids, int ctx0, int ctx1, int eos, const Qw4PleHashConsts& hc) {
    std::vector<int> h = {ctx0, ctx1};
    h.insert(h.end(), ids.begin(), ids.end());
    std::vector<uint32_t> out;
    for (size_t t = 2; t < h.size(); ++t) {
        int last_eos = -1;
        for (size_t u = 0; u < t; ++u)
            if (h[u] == eos) last_eos = int(u);
        const int seg = last_eos + 1;
        int sh[3];
        for (int s = 0; s < 3; ++s) sh[s] = (int(t) - seg >= s && int(t) - s >= 0) ? h[t - size_t(s)] : eos;
        const uint64_t m2 = (uint64_t(uint32_t(sh[0])) * hc.mult[0]) ^ (uint64_t(uint32_t(sh[1])) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(sh[2])) * hc.mult[2]);
        for (int hh = 0; hh < 16; ++hh) out.push_back(uint32_t((hh < 8 ? m2 : m3) % hc.prime[hh]) + hc.off[hh]);
    }
    return out;
}

void test_ple_hash() {
    std::printf("\n== PLE n-gram hash: splitmix64 multipliers, primes, offsets, EOS segmentation (exact) ==\n");
    const uint64_t GAMMA = 0x9E3779B97F4A7C15ULL;
    const uint64_t mult_max = 0x7FFFFFFFFFFFFFFFULL / 248320ULL, half = mult_max / 2;
    bool mult_ok = mult_max == 37143089710272ULL && half == 18571544855136ULL;
    for (uint64_t i = 0; i < 3; ++i) {
        const uint64_t m = 2 * (splitmix64(1234ULL + GAMMA * (i + 1)) % half) + 1;
        mult_ok = mult_ok && m == kPleHash.mult[i];
    }
    report(mult_ok, "multipliers = 2 * (splitmix64(1234 + GAMMA (i+1)) mod %" PRIu64 ") + 1 = [%" PRIu64 ", %" PRIu64
                    ", %" PRIu64 "]", half, kPleHash.mult[0], kPleHash.mult[1], kPleHash.mult[2]);
    bool primes_ok = true;
    uint64_t v = 10000000ULL - 1, off = 0;
    for (int h = 0; h < 16; ++h) {
        do ++v;
        while (!is_prime_u64(v));
        primes_ok = primes_ok && v == kPleHash.prime[h] && off == kPleHash.off[h];
        off += v;
    }
    const uint64_t padded = (off + 511) / 512 * 512;
    report(primes_ok && off == 160003086ULL && padded == 160003584ULL && padded == 128ULL * kPleShardRows,
           "16 primes after 9,999,999 + offsets; sum P = %" PRIu64 " -> padded %" PRIu64 " = 128 x 1,250,028", off, padded);

    const int E = kPleEosId;
    // Contract example [eos, eos | 5, 7, eos, 9, 11] + EOS-boundary leak checks.
    const std::vector<int> ex = {5, 7, E, 9, 11};
    auto lit = ple_ids_literal(ex, E, E, E, kPleHash);
    std::vector<uint32_t> cf(ex.size() * 16);
    const int32_t ctx[2] = {E, E};
    ple_ngram_row_ids_cpu(ex.data(), uint32_t(ex.size()), ctx, E, kPleHash, cf.data());
    report(lit == cf, "closed form == literal seg_start/shifted definition on [eos, eos | 5, 7, eos, 9, 11]");
    {
        const std::vector<int> ex2 = {6, 8, E, 9, 11}; // different pre-EOS tokens
        auto lit2 = ple_ids_literal(ex2, E, E, E, kPleHash);
        report(std::equal(lit.begin() + 3 * 16, lit.end(), lit2.begin() + 3 * 16) &&
                   !std::equal(lit.begin(), lit.begin() + 16, lit2.begin()),
               "tokens before EOS never leak into post-EOS bigrams / trigrams (rows of 9, 11 unchanged)");
        // Token right after EOS: bigram/trigram are (9, EOS) / (9, EOS, EOS).
        std::vector<uint32_t> after(16);
        const int32_t c2[2] = {E, E};
        const int one9 = 9;
        ple_ngram_row_ids_cpu(&one9, 1, c2, E, kPleHash, after.data());
        report(std::equal(after.begin(), after.end(), lit.begin() + 3 * 16),
               "first token after EOS hashes exactly like a sequence-initial token");
        const std::vector<int> imend = {5, 7, 248046, 9, 11}, imend2 = {6, 8, 248046, 9, 11};
        auto li = ple_ids_literal(imend, E, E, E, kPleHash), li2 = ple_ids_literal(imend2, E, E, E, kPleHash);
        report(!std::equal(li.begin() + 3 * 16, li.begin() + 4 * 16, li2.begin() + 3 * 16),
               "<|im_end|> (248046) does NOT reset n-gram history");
    }
    // Random sequences with EOS, GPU vs CPU, ctx carry-over, rows-exact.
    std::vector<int> seq(96);
    for (auto& t : seq) t = irand(0, 248319);
    for (size_t i : {size_t(0), size_t(7), size_t(8), size_t(30), size_t(31), size_t(32), size_t(60), size_t(95)}) seq[i] = E;
    seq[40] = 248046;
    auto lit_all = ple_ids_literal(seq, E, E, E, kPleHash);
    std::vector<uint32_t> cpu_all(seq.size() * 16);
    ple_ngram_row_ids_cpu(seq.data(), uint32_t(seq.size()), ctx, E, kPleHash, cpu_all.data());
    report(lit_all == cpu_all, "closed form == literal definition on 96 random tokens with EOS runs");
    Buf bc = make_buf(sizeof(Qw4PleHashConsts));
    std::memcpy(bc.as<void>(), &kPleHash, sizeof(Qw4PleHashConsts));
    Buf bs = make_buf_from(seq), bo = make_buf(seq.size() * 16 * 4);
    fill_sentinel(bo);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        PleIdsArgs a{bs.view(), bc.view(), bo.view(), uint32_t(seq.size()), E, E, E};
        return K().ple_ngram_ids(s, a);
    }));
    report(same_bytes(bo.as<uint32_t>(), cpu_all.data(), cpu_all.size() * 4), "GPU qw4_ple_ngram_ids == CPU (all 96 x 16 ids)");
    size_t bad = 0;
    for (uint32_t R = 1; R <= 8; ++R) {
        int c0 = E, c1 = E;
        for (uint32_t p = 0; p + R <= seq.size(); p += R) {
            Buf o = make_buf(size_t(R) * 16 * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                PleIdsArgs a{bs.at(uint64_t(p) * 4, uint64_t(R) * 4), bc.view(), o.view(), R, E, c0, c1};
                return K().ple_ngram_ids(s, a);
            }));
            bad += !same_bytes(o.as<uint32_t>(), cpu_all.data() + size_t(p) * 16, size_t(R) * 64);
            c0 = R >= 2 ? seq[p + R - 2] : c1;
            c1 = seq[p + R - 1];
        }
    }
    report(bad == 0, "rows-exact R=1..8 with ctx carry-over == full recompute (%zu bad steps)", bad);
}

void test_ple_dequant() {
    std::printf("\n== PLE FP8_Embedding: rA(e4m3 * 0.005126953125), shard-boundary rows ==\n");
    report(kPleScalarScale == bf2f(0x3BA8) && kPleScalarScale == 21.0f * std::ldexp(1.0f, -12),
           "scalar_scale == BF16 0x3BA8 == 21 * 2^-12 == 0.005126953125");
    const uint32_t rows_tab = kPleShardRows + 72;
    std::vector<uint8_t> table(size_t(rows_tab) * 128);
    for (size_t i = 0; i < table.size(); ++i) table[i] = uint8_t((i * 131 + (i >> 7) * 7) & 0xFF);
    for (int d = 0; d < 128; ++d) {
        table[size_t(kPleShardRows - 1) * 128 + size_t(d)] = uint8_t(d);       // codes 0..127
        table[size_t(kPleShardRows) * 128 + size_t(d)] = uint8_t(128 + d);     // codes 128..255
    }
    std::vector<uint32_t> ids(32);
    const uint32_t picks[16] = {kPleShardRows - 1, kPleShardRows, 0, rows_tab - 1, 1, 777, kPleShardRows + 1, 5,
                                kPleShardRows - 1, kPleShardRows, 3, 99999, 1250000, 42, 2, kPleShardRows + 71};
    for (int i = 0; i < 16; ++i) {
        ids[size_t(i)] = picks[i];
        ids[size_t(16 + i)] = picks[15 - i];
    }
    Buf bt = make_buf_from(table), bi = make_buf_from(ids), be = make_buf(size_t(2) * 2048 * 2);
    fill_sentinel(be);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        PleGatherArgs a{bt.view(), bi.view(), be.view(), 2, 16, 128, 0, kPleScalarScale};
        return K().ple_gather(s, a);
    }));
    size_t bad = 0, exact_prod = 0, finite = 0;
    for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t h = 0; h < 16; ++h)
            for (uint32_t d = 0; d < 128; ++d) {
                const uint8_t code = table[size_t(ids[r * 16 + h]) * 128 + d];
                const double dv = e4m3_to_double(code);
                const uint16_t got = be.as<uint16_t>()[size_t(r) * 2048 + h * 128 + d];
                if (std::isnan(dv)) {
                    bad += !std::isnan(bf2f(got));
                    continue;
                }
                const float prod = float(dv) * kPleScalarScale;
                exact_prod += double(prod) == dv * double(kPleScalarScale);
                ++finite;
                bad += got != f2bf(prod);
            }
    report(bad == 0, "gathered rows == rA(float(e4m3) * scale) bitwise incl. rows 1250027 / 1250028 (%zu mismatches)", bad);
    report(exact_prod == finite, "FP32 product e4m3 * scale is exact for every finite code (%zu/%zu)", exact_prod, finite);
}

// PLE weights + FP64 oracle (contract §5.5).
struct PleWeights {
    uint32_t D, hc;
    std::vector<uint16_t> wk, wv, nk, nq, nc, conv;
    Buf b_wk, b_wv, b_nk, b_nq, b_nc, b_conv;
};

std::vector<double> grouped_norm_d(const std::vector<double>& x, const std::vector<uint16_t>& w, uint32_t D, uint32_t hc) {
    std::vector<double> y(x.size());
    for (uint32_t s = 0; s < hc; ++s) {
        double ss = 0;
        for (uint32_t c = 0; c < D; ++c) ss += x[s * D + c] * x[s * D + c];
        const double rs = 1.0 / std::sqrt(ss / D + 1e-6);
        for (uint32_t c = 0; c < D; ++c) y[s * D + c] = rAd(x[s * D + c] * rs * (1.0 + bf2f(w[s * D + c])));
    }
    return y;
}

void test_ple_layer() {
    std::printf("\n== PLE layer: key/value proj, norm_{key,query,conv} (1+w), headwise gate, dilation-3 conv, X += PLE ==\n");
    const uint32_t D = 2048, hc = 4, W = D * hc, R = 8, L = 9;
    PleWeights pw{D, hc, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    const float s1 = 2.0f / std::sqrt(float(D));
    pw.wk = rand_bf16(size_t(W) * D, -s1, s1);
    pw.wv = rand_bf16(size_t(D) * D, -s1, s1);
    pw.nk = rand_bf16(W, -0.35f, 1.47f);
    pw.nq = rand_bf16(W, -0.35f, 1.47f);
    pw.nc = rand_bf16(W, -0.35f, 0.5f);
    pw.conv = rand_bf16(size_t(W) * 4, -0.318f, 0.3f);
    pw.b_wk = make_buf_from(pw.wk); pw.b_wv = make_buf_from(pw.wv); pw.b_nk = make_buf_from(pw.nk);
    pw.b_nq = make_buf_from(pw.nq); pw.b_nc = make_buf_from(pw.nc); pw.b_conv = make_buf_from(pw.conv);
    auto e = rand_bf16(size_t(R) * D, -2.3f, 2.3f);
    auto X = rand_bf16(size_t(R) * W, -2.0f, 2.0f);
    auto ring0 = rand_bf16(size_t(L) * W, -2.0f, 2.0f);
    Buf be = make_buf_from(e), bx = make_buf_from(X), br = make_buf_from(ring0), bro = make_buf(size_t(L) * W * 2);
    Buf kp = make_buf(size_t(R) * W * 2), kn = make_buf(size_t(R) * W * 2), qn = make_buf(size_t(R) * W * 2);
    Buf vv = make_buf(size_t(R) * D * 2), gg = make_buf(size_t(R) * W * 2), gn = make_buf(size_t(R) * W * 2);
    Buf po = make_buf(size_t(R) * W * 2);
    fill_sentinel(po);
    fill_sentinel(bro);
    auto args = [&](uint32_t rows, const BufferView& ev, const BufferView& xv, const BufferView& rin, const BufferView& rout,
                    const BufferView& pov) {
        PleLayerArgs a{};
        a.e = ev; a.x = xv; a.w_key = pw.b_wk.view(); a.w_value = pw.b_wv.view(); a.w_norm_key = pw.b_nk.view();
        a.w_norm_query = pw.b_nq.view(); a.w_norm_conv = pw.b_nc.view(); a.w_conv = pw.b_conv.view();
        a.ring_in = rin; a.ring_out = rout; a.kp = kp.view(); a.kn = kn.view(); a.qn = qn.view(); a.v = vv.view();
        a.g = gg.view(); a.gn = gn.view(); a.ple_out = pov; a.rows = rows; a.d_model = D; a.hc_count = hc;
        return a;
    };
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        return K().ple_layer(s, args(R, be.view(), bx.view(), br.view(), bro.view(), po.view()));
    }));
    auto gn_gpu = download<uint16_t>(gn, size_t(R) * W);
    // FP64 oracle.
    std::vector<double> ref_ple, ref_x, ref_ple_d1;
    std::vector<std::vector<double>> gn_hist;
    for (uint32_t i = 0; i < L; ++i) {
        std::vector<double> row(W);
        for (uint32_t c = 0; c < W; ++c) row[c] = bf2f(ring0[size_t(i) * W + c]);
        gn_hist.push_back(row);
    }
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<double> ev(D), xv(W), kpd(W), vd(D);
        for (uint32_t i = 0; i < D; ++i) ev[i] = bf2f(e[size_t(r) * D + i]);
        for (uint32_t c = 0; c < W; ++c) xv[c] = bf2f(X[size_t(r) * W + c]);
        for (uint32_t n = 0; n < W; ++n) {
            double a = 0;
            for (uint32_t i = 0; i < D; ++i) a += double(bf2f(pw.wk[size_t(n) * D + i])) * ev[i];
            kpd[n] = rAd(a);
        }
        for (uint32_t n = 0; n < D; ++n) {
            double a = 0;
            for (uint32_t i = 0; i < D; ++i) a += double(bf2f(pw.wv[size_t(n) * D + i])) * ev[i];
            vd[n] = rAd(a);
        }
        auto Kn = grouped_norm_d(kpd, pw.nk, D, hc), Qn = grouped_norm_d(xv, pw.nq, D, hc);
        std::vector<double> G(W);
        for (uint32_t s = 0; s < hc; ++s) {
            double acc = 0;
            for (uint32_t c = 0; c < D; ++c) acc += rAd(Kn[s * D + c] * Qn[s * D + c]);
            const double g = rAd(rAd(acc) / std::sqrt(double(D)));
            const double mag = std::sqrt(std::max(std::fabs(g), 1e-6));
            const double gh = g > 0 ? mag : (g < 0 ? -mag : 0.0);
            for (uint32_t c = 0; c < D; ++c) G[s * D + c] = rAd(sigmoid_d(gh) * vd[c]);
        }
        auto Gn = grouped_norm_d(G, pw.nc, D, hc);
        gn_hist.push_back(Gn);
        const size_t t = gn_hist.size() - 1;
        for (uint32_t c = 0; c < W; ++c) {
            double acc = 0, acc1 = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                acc += double(bf2f(pw.conv[size_t(c) * 4 + j])) * gn_hist[t - 3 * (3 - j)][c];
                acc1 += double(bf2f(pw.conv[size_t(c) * 4 + j])) * gn_hist[t - (3 - j)][c];
            }
            const double ple = rAd(G[c] + rAd(silu_d(acc)));
            ref_ple.push_back(ple);
            ref_ple_d1.push_back(rAd(G[c] + rAd(silu_d(acc1))));
            ref_x.push_back(rAd(xv[c] + ple));
        }
    }
    report(count_sentinel_u16(po.as<uint16_t>(), ref_ple.size()) == 0, "no surviving sentinel (PLE out)");
    check_tol("PLE(X) vs FP64 oracle", bf16_to_d(po.as<uint16_t>(), ref_ple.size()), ref_ple, Tol{1.5e-2, 6e-3});
    check_tol("X <- rA(X + PLE) (layers.1 = ple_layer_ids [2] stream injection) vs FP64", bf16_to_d(bx.as<uint16_t>(), ref_x.size()), ref_x,
              Tol{1.5e-2, 6e-3});
    const TolResult td = measure_tol(bf16_to_d(po.as<uint16_t>(), ref_ple.size()), ref_ple_d1, Tol{1.5e-2, 6e-3});
    report(!td.ok, "dilation 3 is observable (dilation-1 oracle rejected, rel_l2 = %.3e)", td.rel);
    {
        std::vector<uint16_t> cat(ring0);
        cat.insert(cat.end(), gn_gpu.begin(), gn_gpu.end());
        report(same_bytes(bro.as<uint16_t>(), cat.data() + size_t(R) * W, size_t(L) * W * 2),
               "ring_out == last 9 rows of (ring_in ++ Gn)");
    }
    // Sequential 1-row layer calls with ring carry == R-row call; partial commits via qw4_ring_commit (L = 9).
    std::vector<std::vector<uint16_t>> rings(R + 1), xs(R);
    rings[0] = ring0;
    Buf ra = make_buf_from(ring0), rb = make_buf(size_t(L) * W * 2), x1 = make_buf_from(X);
    for (uint32_t r = 0; r < R; ++r) {
        const Buf& rin = (r % 2 == 0) ? ra : rb;
        const Buf& rout = (r % 2 == 0) ? rb : ra;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().ple_layer(s, args(1, be.at(uint64_t(r) * D * 2, uint64_t(D) * 2),
                                        x1.at(uint64_t(r) * W * 2, uint64_t(W) * 2), rin.view(), rout.view(), {}));
        }));
        rings[r + 1] = download<uint16_t>(rout, size_t(L) * W);
    }
    report(same_bytes(x1.as<uint16_t>(), bx.as<uint16_t>(), X.size() * 2) &&
               same_bytes(rings[R].data(), bro.as<uint16_t>(), size_t(L) * W * 2),
           "rows-exact: R=8 PLE layer == 8 sequential 1-row steps (X + conv ring, 0-bit diff)");
    size_t bad = 0;
    for (uint32_t RR = 1; RR < R; ++RR) {
        Buf xr = make_buf_from(X), ro = make_buf(size_t(L) * W * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().ple_layer(s, args(RR, be.view(), xr.view(), br.view(), ro.view(), {}));
        }));
        bad += !same_bytes(xr.as<uint16_t>(), x1.as<uint16_t>(), size_t(RR) * W * 2) ||
               !same_bytes(ro.as<uint16_t>(), rings[RR].data(), size_t(L) * W * 2);
    }
    report(bad == 0, "rows-exact R=1..7 (X rows + ring) == sequential steps (%zu bad calls)", bad);
    size_t cbad = 0;
    for (uint32_t acc = 1; acc < R; ++acc) {
        Buf nr = make_buf(size_t(L) * W * 2);
        fill_sentinel(nr);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            RingCommitArgs a{br.view(), gn.view(), nr.view(), L, W, acc, W * 2, 0};
            return K().ring_commit(s, a);
        }));
        cbad += !same_bytes(nr.as<uint16_t>(), rings[acc].data(), size_t(L) * W * 2);
    }
    report(cbad == 0, "PLE ring commit(accepted = 1..7) == sequential ring after `accepted` steps (%zu diffs)", cbad);
}

// =========================================================================================================
// 7. Sampler
// =========================================================================================================
std::array<uint32_t, 4> philox_cpu(std::array<uint32_t, 4> c, std::array<uint32_t, 2> k) {
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * c[0], p1 = uint64_t(0xCD9E8D57u) * c[2];
        c = {uint32_t(p1 >> 32) ^ c[1] ^ k[0], uint32_t(p1), uint32_t(p0 >> 32) ^ c[3] ^ k[1], uint32_t(p0)};
        k[0] += 0x9E3779B9u;
        k[1] += 0xBB67AE85u;
    }
    return c;
}

void test_argmax() {
    std::printf("\n== qw4_argmax: greedy, lowest token id on exact ties, NaN never wins (V = 248,320) ==\n");
    const uint32_t V = 248320, R = 8;
    auto lg = rand_f32(size_t(R) * V, -10.0f, 10.0f);
    lg[size_t(0) * V + 1000] = 50.0f; lg[size_t(0) * V + 5] = 50.0f;           // tie -> 5
    lg[size_t(1) * V + 248319] = 60.0f;                                         // last id
    for (uint32_t i = 0; i < V; ++i) lg[size_t(2) * V + i] = 1.25f;              // all equal -> 0
    lg[size_t(3) * V + 77] = std::nanf(""); lg[size_t(3) * V + 78] = 40.0f; lg[size_t(3) * V + 200000] = 40.0f;
    lg[size_t(4) * V + 9] = 0.0f; lg[size_t(4) * V + 3] = -0.0f;
    for (uint32_t i = 0; i < V; ++i) lg[size_t(4) * V + i] = (i == 3 || i == 9) ? lg[size_t(4) * V + i] : -1.0f; // -0 == +0 -> 3
    Buf bl = make_buf_from(lg), bi = make_buf(R * 4), bv = make_buf(R * 4);
    fill_sentinel(bi);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        ArgmaxArgs a{bl.view(), bi.view(), bv.view(), R, V, 0};
        return K().argmax(s, a);
    }));
    size_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        int best = -1;
        float bv2 = 0;
        for (uint32_t i = 0; i < V; ++i) {
            const float v = lg[size_t(r) * V + i];
            if (std::isnan(v)) continue;
            if (best < 0 || v > bv2) {
                best = int(i);
                bv2 = v;
            }
        }
        bad += bi.as<int>()[r] != best;
    }
    const int* g = bi.as<int>();
    report(bad == 0, "argmax == CPU lowest-id oracle on all rows (%zu mismatches)", bad);
    report(g[0] == 5 && g[1] == 248319 && g[2] == 0 && g[3] == 78 && g[4] == 3,
           "edge rows: tie -> 5 (%d), last id (%d), all-equal -> 0 (%d), NaN skipped + tie -> 78 (%d), -0 == +0 -> 3 (%d)",
           g[0], g[1], g[2], g[3], g[4]);
}

void test_philox() {
    std::printf("\n== Philox4x32-10: Random123 known-answer vectors, GPU == CPU ==\n");
    const auto k0 = philox_cpu({0, 0, 0, 0}, {0, 0});
    const auto k1 = philox_cpu({0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}, {0xFFFFFFFFu, 0xFFFFFFFFu});
    const auto k2 = philox_cpu({0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u}, {0xA4093822u, 0x299F31D0u});
    report(k0 == std::array<uint32_t, 4>{0x6627E8D5u, 0xE169C58Du, 0xBC57AC4Cu, 0x9B00DBD8u} &&
               k1 == std::array<uint32_t, 4>{0x408F276Du, 0x41C83B0Eu, 0xA20BC7C6u, 0x6D5451FDu} &&
               k2 == std::array<uint32_t, 4>{0xD16CFE09u, 0x94FDCCEBu, 0x5001E420u, 0x24126EA1u},
           "CPU reference matches the 3 Random123 philox4x32-10 KAT vectors");
    const uint32_t N = 4096;
    Buf o = make_buf(size_t(N) * 16), o2 = make_buf(size_t(N) * 16);
    fill_sentinel(o);
    const uint64_t key = 0x0123456789ABCDEFULL;
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        PhiloxArgs a{o.view(), N, key, 1000, 7, 0xDEADBEEFu, 3};
        TRY_ST(K().philox_fill(s, a));
        a.out = o2.view();
        return K().philox_fill(s, a);
    }));
    size_t bad = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const auto c = philox_cpu({1000 + i, 7, 0xDEADBEEFu, 3}, {uint32_t(key), uint32_t(key >> 32)});
        bad += !same_bytes(o.as<uint32_t>() + 4 * i, c.data(), 16);
    }
    report(bad == 0, "GPU qw4_philox_fill == CPU for 4096 counters (%zu mismatches)", bad);
    report(same_bytes(o.as<uint8_t>(), o2.as<uint8_t>(), size_t(N) * 16), "deterministic: repeated fill bit-identical");
}

double chi2(const std::vector<double>& cnt, const std::vector<double>& p, double n) {
    double x = 0;
    for (size_t i = 0; i < p.size(); ++i) x += (cnt[i] - n * p[i]) * (cnt[i] - n * p[i]) / (n * p[i]);
    return x;
}

void test_sampling() {
    std::printf("\n== qw4_sample (Philox Gumbel-max) + qw4_spec_verify_mode_b (zero-bias rejection sampling) ==\n");
    const uint32_t V = 8;
    const double crit = 24.32; // chi^2_{0.999}, 7 dof
    // Categorical sampling at T = 0.7.
    {
        const uint32_t N = 100000;
        const float T = 0.7f;
        std::vector<float> l = {1.0f, 0.5f, -0.25f, 2.0f, 0.0f, -1.0f, 1.5f, 0.25f};
        std::vector<float> lg(size_t(N) * V);
        for (uint32_t r = 0; r < N; ++r) std::memcpy(&lg[size_t(r) * V], l.data(), V * 4);
        Buf bl = make_buf_from(lg), a = make_buf(N * 4), b = make_buf(N * 4), c = make_buf(N * 4);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            SampleArgs sa{bl.view(), a.view(), N, V, 0, 0x1234ULL, 0, T, 0.0f};
            TRY_ST(K().sample(s, sa));
            sa.ids = b.view();
            TRY_ST(K().sample(s, sa));
            sa.ids = c.view(); sa.seed = 0x9999ULL;
            return K().sample(s, sa);
        }));
        std::vector<double> p(V), cnt(V, 0);
        double z = 0;
        for (uint32_t i = 0; i < V; ++i) z += (p[i] = std::exp(double(l[i]) / T));
        for (auto& v : p) v /= z;
        for (uint32_t r = 0; r < N; ++r) cnt[size_t(a.as<int>()[r])] += 1;
        const double x2 = chi2(cnt, p, N);
        report(x2 < crit, "categorical T=0.7: empirical == softmax(l/T) (chi^2 = %.2f < %.2f, N = %u)", x2, crit, N);
        report(same_bytes(a.as<int>(), b.as<int>(), N * 4), "same seed / counters -> bit-identical samples");
        size_t diff = 0;
        for (uint32_t r = 0; r < N; ++r) diff += a.as<int>()[r] != c.as<int>()[r];
        report(diff > N / 2, "different seed -> different samples (%zu/%u differ)", diff, N);
    }
    // Mode B with an adversarial draft distribution.
    const std::vector<double> p = {0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02};
    const std::vector<double> q = {0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25, 0.30};
    const uint32_t N = 200000, R = 2;
    std::vector<float> logits(size_t(N) * R * V), qp(size_t(N) * V);
    for (uint32_t b = 0; b < N; ++b)
        for (uint32_t i = 0; i < V; ++i) {
            for (uint32_t r = 0; r < R; ++r) logits[(size_t(b) * R + r) * V + i] = float(std::log(p[i]));
            qp[size_t(b) * V + i] = float(q[i]);
        }
    std::mt19937_64 drng(0xD5AF7ULL);
    std::discrete_distribution<int> qd(q.begin(), q.end());
    std::vector<int> drafts(N);
    for (auto& d : drafts) d = qd(drng);
    Buf bl = make_buf_from(logits), bq = make_buf_from(qp), bd = make_buf_from(drafts);
    Buf bt = make_buf(size_t(N) * R * 4), bc = make_buf(N * 4), bt2 = make_buf(size_t(N) * R * 4), bc2 = make_buf(N * 4);
    fill_sentinel(bt);
    fill_sentinel(bc);
    fill_sentinel(bt2);
    fill_sentinel(bc2);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        ModeBArgs a{bl.view(), bq.view(), bd.view(), bt.view(), bc.view(), R, V, 0, 0, 0xC0FFEEULL, 1000, 1.0f, 0.0f, N, {}};
        TRY_ST(K().spec_verify_mode_b(s, a));
        a.tokens = bt2.view(); a.count = bc2.view();
        return K().spec_verify_mode_b(s, a);
    }));
    std::vector<double> cnt(V, 0), bonus(V, 0);
    size_t accepted = 0, bad_count = 0;
    for (uint32_t b = 0; b < N; ++b) {
        const uint32_t c = bc.as<uint32_t>()[b];
        const int t0 = bt.as<int>()[size_t(b) * R];
        bad_count += (c != 1 && c != 2) || t0 < 0 || t0 >= int(V);
        if (bad_count) continue;
        cnt[size_t(t0)] += 1;
        if (c == 2) {
            ++accepted;
            bad_count += t0 != drafts[b];
            bonus[size_t(bt.as<int>()[size_t(b) * R + 1])] += 1;
        } else {
            bad_count += bt.as<int>()[size_t(b) * R + 1] != -1; // slot past count must be -1
        }
    }
    report(bad_count == 0, "outputs well-formed (count in {1, 2}, accepted token == draft, slots past count == -1)");
    const double x2 = chi2(cnt, p, N);
    report(x2 < crit, "Mode B emitted-token distribution == target p under adversarial q (chi^2 = %.2f < %.2f, N = %u)", x2,
           crit, N);
    // Discriminating power: resampling from p (instead of the residual) is biased.
    {
        double rej = 0;
        std::vector<double> bias(V, 0);
        for (uint32_t i = 0; i < V; ++i) {
            const double a = std::min(1.0, p[i] / q[i]);
            bias[i] += q[i] * a;
            rej += q[i] * (1 - a);
        }
        double ex = 0;
        for (uint32_t i = 0; i < V; ++i) {
            bias[i] += rej * p[i];
            ex += N * (bias[i] - p[i]) * (bias[i] - p[i]) / p[i];
        }
        report(ex > 100 * crit, "test is discriminating: a biased resample-from-p scheme would score chi^2 ~ %.0f", ex);
    }
    double acc_exp = 0;
    for (uint32_t i = 0; i < V; ++i) acc_exp += q[i] * std::min(1.0, p[i] / q[i]);
    const double sd = std::sqrt(N * acc_exp * (1 - acc_exp));
    report(std::fabs(double(accepted) - N * acc_exp) < 5 * sd, "acceptance rate %.4f == sum_d q min(1, p/q) = %.4f (+-5 sd)",
           double(accepted) / N, acc_exp);
    double nb = 0;
    for (auto v : bonus) nb += v;
    const double xb = chi2(bonus, p, nb);
    report(xb < crit, "bonus token after full acceptance ~ p_K (chi^2 = %.2f)", xb);
    report(same_bytes(bt.as<int>(), bt2.as<int>(), size_t(N) * R * 4) && same_bytes(bc.as<uint32_t>(), bc2.as<uint32_t>(), N * 4),
           "Philox-seeded Mode B is deterministic (repeat bit-identical)");
    // Exact accept rule: recompute u = (x >> 8) 2^-24 + 2^-25 from Philox (pos0 + r, b, 0, 'ACCP') on the CPU and
    // check accept <=> (p >= q || u q < p) per sequence. Decisions within 1e-5 relative of the boundary (where the
    // GPU's FP32 softmax vs the CPU's FP64 p could legitimately flip) are counted separately, not as failures.
    {
        size_t decisive_bad = 0, ambiguous = 0;
        for (uint32_t b = 0; b < N && bad_count == 0; ++b) {
            const int d = drafts[b];
            const uint32_t x = philox_cpu({1000u, b, 0u, 0x41434350u}, {0xC0FFEEu, 0u})[0];
            const double u = double(x >> 8) * std::ldexp(1.0, -24) + std::ldexp(1.0, -25);
            const double pd = p[size_t(d)], qd = double(float(q[size_t(d)]));
            const bool want = pd >= qd || u * qd < pd;
            const bool got = bc.as<uint32_t>()[b] == 2;
            if (std::fabs(u * qd - pd) <= 1e-5 * pd) {
                ++ambiguous;
                continue;
            }
            decisive_bad += want != got;
        }
        report(bad_count == 0 && decisive_bad == 0,
               "accept decisions == CPU Philox u (24-bit interior lattice) under p >= q || u q < p for all %u sequences "
               "(%zu mismatches, %zu boundary-ambiguous skipped)", N, decisive_bad, ambiguous);
    }
    // p_d >= q_d must always accept.
    {
        const uint32_t M = 20000;
        std::vector<int> d0(M, 0); // p0 = 0.30 >= q0 = 0.02
        std::vector<int> d2(M, 2); // p2 = 0.15 >= q2 = 0.06
        Buf b0 = make_buf_from(d0), b2 = make_buf_from(d2), t0 = make_buf(size_t(M) * R * 4), c0 = make_buf(M * 4);
        Buf t2 = make_buf(size_t(M) * R * 4), c2 = make_buf(M * 4);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            ModeBArgs a{bl.view(), bq.view(), b0.view(), t0.view(), c0.view(), R, V, 0, 0, 0xABCULL, 0, 1.0f, 0.0f, M, {}};
            TRY_ST(K().spec_verify_mode_b(s, a));
            a.drafts = b2.view(); a.tokens = t2.view(); a.count = c2.view();
            return K().spec_verify_mode_b(s, a);
        }));
        size_t rej = 0;
        for (uint32_t b = 0; b < M; ++b) {
            rej += c0.as<uint32_t>()[b] != 2 || t0.as<int>()[size_t(b) * R] != 0;
            rej += c2.as<uint32_t>()[b] != 2 || t2.as<int>()[size_t(b) * R] != 2;
        }
        report(rej == 0, "p(d) >= q(d) -> always accepted (%zu rejections in %u trials)", rej, 2 * M);
    }
    // Multi-draft (K = 3) chain: well-formed and deterministic.
    {
        const uint32_t M = 5000, R4 = 4;
        std::vector<float> l4(size_t(M) * R4 * V), q4(size_t(M) * (R4 - 1) * V);
        for (size_t i = 0; i < l4.size(); ++i) l4[i] = float(std::log(p[i % V]));
        for (size_t i = 0; i < q4.size(); ++i) q4[i] = float(q[i % V]);
        std::vector<int> d4(size_t(M) * (R4 - 1));
        for (auto& d : d4) d = qd(drng);
        Buf bl4 = make_buf_from(l4), bq4 = make_buf_from(q4), bd4 = make_buf_from(d4);
        Buf t = make_buf(size_t(M) * R4 * 4), c = make_buf(M * 4), tt = make_buf(size_t(M) * R4 * 4), cc = make_buf(M * 4);
        fill_sentinel(t);
        fill_sentinel(tt);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            ModeBArgs a{bl4.view(), bq4.view(), bd4.view(), t.view(), c.view(), R4, V, 0, 0, 0x77ULL, 50, 1.0f, 0.0f, M, {}};
            TRY_ST(K().spec_verify_mode_b(s, a));
            a.tokens = tt.view(); a.count = cc.view();
            return K().spec_verify_mode_b(s, a);
        }));
        size_t bad = 0;
        for (uint32_t b = 0; b < M; ++b) {
            const uint32_t n = c.as<uint32_t>()[b];
            bad += n < 1 || n > R4;
            for (uint32_t i = 0; i + 1 < n && n <= R4; ++i) bad += t.as<int>()[size_t(b) * R4 + i] != d4[size_t(b) * 3 + i];
            for (uint32_t i = n; i < R4; ++i) bad += t.as<int>()[size_t(b) * R4 + i] != -1;
        }
        report(bad == 0 && same_bytes(t.as<int>(), tt.as<int>(), size_t(M) * R4 * 4) &&
                   same_bytes(c.as<uint32_t>(), cc.as<uint32_t>(), M * 4),
               "K = 3 draft chain: accepted prefix == drafts, 1 <= emitted <= 4, tail == -1, deterministic");
    }
}

// =========================================================================================================
// P6R qw4_sample_and_probs: fused Gumbel-max draw + exact FP32 draft distribution (one dispatch per MTP draft step).
//   (a) ids == qw4_sample (Qwen4Kernels::sample) BIT-IDENTICAL for rows = 1..16 at V = 248320 and a small V, T = 0.7 /
//       1.0, softcap 0 and 30, several pos0 / seeds, including rows with NaN / -inf / +inf logits;
//   (b) q vs an FP64 softmax of (l - l_max) * inv_temp (inv_temp = the FP32 1 / T the kernel receives): max |dq|
//       <= 1e-6 (softcap 0: Qwen4), NaN / +-inf -> exactly 0, a row with any +inf or without a finite logit -> all 0
//       (== the CPU loop in qwen4_graph.cpp it replaces), sum(q) == 1 within 2e-6 on live rows;
//   (c) timing: GPU sample_and_probs vs sample alone and vs the single-threaded CPU FP64 softmax loop it replaces.
// =========================================================================================================
// FP64 reference of the kernel's contract (softcap applied in FP64 from the FP32 logit).
std::vector<double> p6r_ref_probs(const float* l, uint32_t V, float inv_temp, float softcap) {
    std::vector<double> q(V, 0.0);
    bool pinf = false;
    double cmax = -INFINITY;
    auto cap = [&](double x) { return softcap > 0.0f ? double(softcap) * std::tanh(x / double(softcap)) : x; };
    for (uint32_t i = 0; i < V; ++i) {
        if (l[i] == INFINITY) pinf = true;
        else if (std::isfinite(l[i])) cmax = std::max(cmax, cap(double(l[i])));
    }
    if (pinf || !std::isfinite(cmax)) return q;
    double s = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isfinite(l[i])) continue;
        q[i] = std::exp((cap(double(l[i])) - cmax) * double(inv_temp));
        s += q[i];
    }
    for (uint32_t i = 0; i < V; ++i) q[i] /= s;
    return q;
}

void test_p6r_sample_probs() {
    std::printf("\n== P6R qw4_sample_and_probs (fused Gumbel-max draw + exact FP32 draft probabilities) ==\n");
    if (!K().sample_and_probs_ready()) {
        report(false, "qw4_sample_and_probs pipeline unavailable");
        return;
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t id_cases = 0, id_bad = 0, q_rows = 0, q_bad = 0, special_bad = 0;
    double worst_dq = 0.0, worst_sum = 0.0;
    for (uint32_t V : {248320u, 1000u}) {
        for (float T : {0.7f, 1.0f}) {
            for (float cap : {0.0f, 30.0f}) {
                const uint32_t RM = kSampleProbsMaxRows;
                const uint32_t ls = V + (V == 1000u ? 24u : 0u), qs = V + (V == 1000u ? 8u : 0u);
                std::vector<float> lg(size_t(RM) * ls, 0.0f);
                for (uint32_t r = 0; r < RM; ++r) {
                    // Rows of very different sharpness: logit scale 0.5 .. 12 plus an offset up to +-30 (|z| ~ 40+ at
                    // T = 0.7 stresses the exponent formation), a few planted near-ties.
                    const float sc = 0.5f + 0.75f * float(r), off = float(int(r % 5) - 2) * 15.0f;
                    for (uint32_t i = 0; i < V; ++i) lg[size_t(r) * ls + i] = off + sc * nd(g_rng);
                    lg[size_t(r) * ls + (r * 37u) % V] = off + sc * 4.5f;
                    lg[size_t(r) * ls + (r * 37u + 11u) % V] = off + sc * 4.5f;
                }
                // Special rows: 3 = NaN / -inf sprinkled (finite rest), 6 = one +inf, 9 = all NaN, 12 = all -inf.
                for (uint32_t i = 0; i < V; i += 97u) lg[size_t(3) * ls + i] = NAN;
                for (uint32_t i = 5u; i < V; i += 101u) lg[size_t(3) * ls + i] = -INFINITY;
                lg[size_t(6) * ls + V / 3u] = INFINITY;
                for (uint32_t i = 0; i < V; ++i) lg[size_t(9) * ls + i] = NAN;
                for (uint32_t i = 0; i < V; ++i) lg[size_t(12) * ls + i] = -INFINITY;
                Buf bl = make_buf_from(lg), bid0 = make_buf(RM * 4), bid1 = make_buf(RM * 4),
                    bq = make_buf(size_t(RM) * qs * 4);
                const float inv_temp = 1.0f / T;
                for (uint32_t R : {1u, 2u, 3u, 5u, 8u, 13u, 15u, 16u}) {
                    for (uint32_t trial = 0; trial < 2u; ++trial) {
                        const uint64_t seed = 0xABCD0000ULL + R * 7u + trial;
                        const uint32_t pos0 = 1000u * trial + R;
                        fill_sentinel(bid0);
                        fill_sentinel(bid1);
                        fill_sentinel(bq);
                        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                            SampleArgs sa{bl.view(), bid0.view(), R, V, ls, seed, pos0, T, cap};
                            TRY_ST(K().sample(s, sa));
                            SampleAndProbsArgs pa;
                            pa.logits = bl.view(); pa.ids = bid1.view(); pa.q_probs = bq.view();
                            pa.rows = R; pa.vocab = V; pa.logit_stride = ls; pa.q_stride = qs;
                            pa.seed = seed; pa.pos0 = pos0; pa.temperature = T; pa.softcap = cap;
                            return K().sample_and_probs(s, pa);
                        }));
                        ++id_cases;
                        if (!same_bytes(bid0.as<int>(), bid1.as<int>(), size_t(R) * 4u)) {
                            ++id_bad;
                            std::printf("  [p6r sample] V=%u T=%.1f cap=%.0f R=%u trial=%u: ids != qw4_sample\n", V, T, cap,
                                        R, trial);
                        }
                        if (trial != 0u) continue;
                        for (uint32_t r = 0; r < R; ++r) {
                            const float* lr = &lg[size_t(r) * ls];
                            const float* qr = bq.as<float>() + size_t(r) * qs;
                            const std::vector<double> ref = p6r_ref_probs(lr, V, inv_temp, cap);
                            double md = 0.0, sum = 0.0, rsum = 0.0;
                            for (uint32_t i = 0; i < V; ++i) {
                                md = std::max(md, std::fabs(double(qr[i]) - ref[i]));
                                sum += double(qr[i]);
                                rsum += ref[i];
                                if (!std::isfinite(lr[i]) && qr[i] != 0.0f) ++special_bad;
                                if (!std::isfinite(qr[i])) ++special_bad;
                            }
                            if (rsum == 0.0 && sum != 0.0) ++special_bad;  // dead rows: exactly all zeros
                            // softcap 0 (Qwen4): the 1e-6 contract; softcap 30 runs precise::tanh in FP32 (~1 ulp of c),
                            // so it is held to 2e-5.
                            const double tol = cap > 0.0f ? 2e-5 : 1e-6;
                            ++q_rows;
                            if (md > tol || (rsum > 0.0 && std::fabs(sum - 1.0) > 2e-6)) {
                                ++q_bad;
                                std::printf("  [p6r sample] V=%u T=%.1f cap=%.0f R=%u row %u: max|dq| %.3e sum %.9f\n", V,
                                            T, cap, R, r, md, sum);
                            }
                            if (cap == 0.0f) worst_dq = std::max(worst_dq, md);
                            if (rsum > 0.0) worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
                        }
                    }
                }
            }
        }
    }
    report(id_bad == 0, "ids == qw4_sample bit-identical: %zu/%zu cases (rows 1..16, V 248320 / 1000, T 0.7 / 1.0, "
                        "softcap 0 / 30, NaN / -inf / +inf rows)", id_cases - id_bad, id_cases);
    report(q_bad == 0, "q vs FP64 softmax: %zu/%zu rows within tol (worst max|dq| %.3e at softcap 0, <= 1e-6), worst "
                       "|sum - 1| %.3e", q_rows - q_bad, q_rows, worst_dq, worst_sum);
    report(special_bad == 0, "NaN / +-inf logits -> q = 0, +inf / all-NaN / all--inf rows -> all-zero q, no non-finite q "
                             "(%zu violations)", special_bad);

    // (c) Timing at the 35B vocab: GPU fused vs qw4_sample alone and vs the CPU FP64 loop (qwen4_graph.cpp T > 0 MTP).
    {
        const uint32_t V = 248320u, RM = 15u;
        std::vector<float> lg(size_t(RM) * V);
        for (auto& v : lg) v = 3.0f * nd(g_rng);
        Buf bl = make_buf_from(lg), bid = make_buf(RM * 4), bq = make_buf(size_t(RM) * V * 4);
        for (uint32_t R : {1u, 4u, 15u}) {
            // Steady-state GPU time per op: 8 barrier-separated ops per frame (a lone single-threadgroup dispatch per
            // frame never lets the GPU clock ramp and made this check flaky), best of 5 frames.
            auto gpu_us = [&](bool probs) {
                constexpr int kOps = 8;
                double best = 1e30;
                for (int rep = 0; rep < 5; ++rep) {
                    const Status st = run_frame([&](MetalCommandStream& s) {
                        for (int i = 0; i < kOps; ++i) {
                            if (i) bar(s);
                            if (!probs) {
                                TRY_ST(K().sample(s, SampleArgs{bl.view(), bid.view(), R, V, V, 7ULL, 3u, 0.7f, 0.0f}));
                                continue;
                            }
                            SampleAndProbsArgs pa;
                            pa.logits = bl.view(); pa.ids = bid.view(); pa.q_probs = bq.view();
                            pa.rows = R; pa.vocab = V; pa.seed = 7ULL; pa.pos0 = 3u; pa.temperature = 0.7f;
                            TRY_ST(K().sample_and_probs(s, pa));
                        }
                        return Status::Ok();
                    });
                    if (!st.ok()) return std::nan("");
                    best = std::min(best, g_gpu->stream->last_gpu_duration_us() / kOps);
                }
                return best;
            };
            const double us_s = gpu_us(false), us_p = gpu_us(true);
            // The CPU loop being replaced (double exp over [R, V], single-threaded).
            std::vector<float> qcpu(V), tmp(V);
            const auto t0 = std::chrono::steady_clock::now();
            const double inv_t = 1.0 / 0.7;
            for (uint32_t j = 0; j < R; ++j) {
                const float* l = &lg[size_t(j) * V];
                double mx = -INFINITY;
                for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, double(l[i]) * inv_t);
                double s = 0.0;
                for (uint32_t i = 0; i < V; ++i) {
                    const double e = std::exp(double(l[i]) * inv_t - mx);
                    tmp[i] = float(e);
                    s += e;
                }
                for (uint32_t i = 0; i < V; ++i) qcpu[i] = float(double(tmp[i]) / s);
            }
            const double cpu_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            double chk = 0.0;  // keeps the CPU loop observable
            for (uint32_t i = 0; i < V; i += 4096u) chk += double(qcpu[i]);
            report(std::isfinite(us_p) && us_p < cpu_us,
                   "timing R=%2u V=%u: sample_and_probs %.1f us (qw4_sample alone %.1f us, +%.1f us for q) vs CPU FP64 "
                   "softmax loop %.1f us -> %.1fx (cpu chk %.3e)", R, V, us_p, us_s, us_p - us_s, cpu_us, cpu_us / us_p,
                   chk);
        }
    }
}

// =========================================================================================================
// 8. M3 decode optimisation: roofline GEMV / MoE, parallel QSA + split-KV, batched GDN, exact FP8 HeadScreen,
//    and within-process paired ABBA benchmarks against the M2 kernels (A = M3, B = M2 baseline).
// =========================================================================================================

// Fast deterministic fill for bench-sized tensors (std::mt19937 is too slow for ~1 GB of weights).
uint64_t g_fast_ctr = 0x243F6A8885A308D3ULL;
inline uint64_t fast_u64() { return splitmix64(g_fast_ctr++); }

void fast_bf16(uint16_t* p, size_t n, float scale) {
    const float k = scale / 32768.0f;
    for (size_t i = 0; i < n; i += 4) {
        const uint64_t v = fast_u64();
        for (size_t j = 0; j < 4 && i + j < n; ++j) p[i + j] = f2bf(float(int16_t(uint16_t(v >> (16 * j)))) * k);
    }
}

// Finite E4M3 codes (bit 6 cleared: exponent field <= 7, never the 0x7F / 0xFF NaN codes).
void fast_e4m3(uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t v = fast_u64() & 0xBFBFBFBFBFBFBFBFULL;
        std::memcpy(p + i, &v, std::min<size_t>(8, n - i));
    }
}

void fast_scales(float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v = fast_u64();
        p[i] = std::ldexp(0.5f + float(v & 0xFFFFu) / 131072.0f, -7 + int((v >> 16) % 3u));
    }
}

// CPU twin of the qw4_bf16_gemv / qw4_bf16_gemv_rf F32 dot (lane chunks, per-lane fma chain, xor tree),
// including the K % 8 tail rule of the unaligned variant (elements >= K skipped).
float gemv_twin(const uint16_t* w, const uint16_t* x, uint32_t K) {
    float lanes[32];
    const uint32_t kv = (K + 7) / 8;
    for (uint32_t l = 0; l < 32; ++l) {
        float a = 0.0f;
        for (uint32_t c = l; c < kv; c += 32) {
            const uint32_t ne = std::min<uint32_t>(8, K - c * 8);
            for (uint32_t e = 0; e < ne; ++e) a = std::fma(bf2f(w[c * 8 + e]), bf2f(x[c * 8 + e]), a);
        }
        lanes[l] = a;
    }
    return tree32(lanes);
}

// ---- paired ABBA harness ----
struct AbbaRow {
    std::string name;
    double m2_us, m3_us, bytes, speedup;
};
std::vector<AbbaRow> g_abba;

double median(std::vector<double> v) {
    if (v.empty()) return std::nan("");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// `enc` encodes one op with the CURRENT kernel opts; each timed frame runs `reps` barrier-separated copies.
// Cycle c runs A B B A (even) / B A A B (odd), A = M3, B = M2; cycle 0 is warm-up and dropped.
template <typename F>
void abba(const char* name, double bytes, const Qwen4KernelOpts& m3o, const Qwen4KernelOpts& m2o, int reps, F&& enc) {
    const Qwen4KernelOpts saved = K().opts();
    bool ok = true;
    auto run = [&](const Qwen4KernelOpts& o) -> double {
        K().set_opts(o);
        const Status st = run_frame([&](MetalCommandStream& s) {
            for (int i = 0; i < reps; ++i) {
                if (i) bar(s);
                TRY_ST(enc(s));
            }
            return Status::Ok();
        });
        if (!st.ok()) {
            ok = false;
            std::printf("  [ABBA] %s: %s\n", name, st.message.c_str());
            return std::nan("");
        }
        return g_gpu->stream->last_gpu_duration_us() / reps;
    };
    const int cycles = 9;
    std::vector<double> ta, tb, rr;
    for (int c = 0; c < cycles; ++c) {
        double a1, a2, b1, b2;
        if (c % 2 == 0) {
            a1 = run(m3o); b1 = run(m2o); b2 = run(m2o); a2 = run(m3o);
        } else {
            b1 = run(m2o); a1 = run(m3o); a2 = run(m3o); b2 = run(m2o);
        }
        if (c == 0) continue;
        ta.push_back(0.5 * (a1 + a2));
        tb.push_back(0.5 * (b1 + b2));
        rr.push_back(tb.back() / ta.back());
    }
    K().set_opts(saved);
    AbbaRow row{name, median(tb), median(ta), bytes, median(rr)};
    report(ok && std::isfinite(row.speedup), "ABBA %s timed (%d paired cycles after warm-up)", name, cycles - 1);
    g_abba.push_back(row);
    std::printf("  [ABBA] %-38s M2 %9.1f us %7.1f GB/s | M3 %9.1f us %7.1f GB/s | %.2fx\n", name, row.m2_us,
                bytes / row.m2_us / 1e3, row.m3_us, bytes / row.m3_us / 1e3, row.speedup);
}

Qwen4KernelOpts opts_without(bool Qwen4KernelOpts::*field) {
    Qwen4KernelOpts o = m3_opts();
    o.*field = false;
    return o;
}

// ---------------------------------------------------------------------------------------------------------
// GEMV
// ---------------------------------------------------------------------------------------------------------
void test_m3_gemv() {
    std::printf("\n== M3 roofline BF16 GEMV: bit-identical to M2, R/B = 1..16, K %% 8 tails, fused HcWrite ==\n");
    OptsGuard m3(m3_opts()); // M3 paths regardless of the DYNAMO_NO_QW4_* env flags
    const Qwen4KernelOpts m2g = opts_without(&Qwen4KernelOpts::roofline_gemv);
    struct Sh {
        uint32_t N, K;
    };
    // {9001, 1024}: N >= 8177 selects the NR = 2 multi-row variants (rf_r4 / rf_r8; HcRead w_up has N = 8192)
    // and the odd N exercises the clamped tail rows.
    const Sh shapes[] = {{6144, 2048}, {2048, 4096}, {9001, 1024}, {1003, 520}, {5, 2048}};
    const uint32_t R = 16;
    const uint32_t rcounts[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16};
    for (const Sh& sh : shapes) {
        const uint32_t N = sh.N, Kd = sh.K;
        Buf bw = make_buf(size_t(N) * Kd * 2), bx = make_buf(size_t(R) * Kd * 2);
        fast_bf16(bw.as<uint16_t>(), size_t(N) * Kd, 1.7f / std::sqrt(float(Kd)));
        fast_bf16(bx.as<uint16_t>(), size_t(R) * Kd, 2.0f);
        // M2 1-row references (BF16 + F32) for every row.
        Buf rb = make_buf(size_t(R) * N * 2), rf = make_buf(size_t(R) * N * 4);
        {
            OptsGuard g(m2g);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t r = 0; r < R; ++r) {
                    Bf16GemvArgs a;
                    a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view();
                    a.y = rb.at(uint64_t(r) * N * 2, uint64_t(N) * 2); a.rows = 1; a.n = N; a.k = Kd;
                    TRY_ST(K().bf16_gemv(s, a));
                    a.y = rf.at(uint64_t(r) * N * 4, uint64_t(N) * 4); a.out_f32 = true;
                    TRY_ST(K().bf16_gemv(s, a));
                }
                return Status::Ok();
            }));
        }
        size_t bad = 0, sent = 0;
        for (uint32_t RR : rcounts) {
            Buf yb = make_buf(size_t(RR) * N * 2), yf = make_buf(size_t(RR) * N * 4);
            fill_sentinel(yb);
            fill_sentinel(yf);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.y = yb.view(); a.rows = RR; a.n = N; a.k = Kd;
                TRY_ST(K().bf16_gemv(s, a));
                a.y = yf.view(); a.out_f32 = true;
                return K().bf16_gemv(s, a);
            }));
            sent += count_sentinel_u16(yb.as<uint16_t>(), size_t(RR) * N) + count_sentinel_u32(yf.as<uint32_t>(), size_t(RR) * N);
            bad += !same_bytes(yb.as<uint16_t>(), rb.as<uint16_t>(), size_t(RR) * N * 2);
            bad += !same_bytes(yf.as<float>(), rf.as<float>(), size_t(RR) * N * 4);
        }
        report(bad == 0 && sent == 0,
               "[%u <- %u] M3 R/B in {1,2,3,4,5,7,8,9,12,16} == M2 1-row calls, BF16 + F32 (0-bit; %zu bad, %zu sentinel)",
               N, Kd, bad, sent);
        // F32 output == CPU twin of the M2 reduction order (spot rows).
        {
            size_t tb = 0;
            for (uint32_t r : {0u, 15u})
                for (uint32_t n = 0; n < N; n += std::max<uint32_t>(1, N / 97)) {
                    const float t = gemv_twin(bw.as<uint16_t>() + size_t(n) * Kd, bx.as<uint16_t>() + size_t(r) * Kd, Kd);
                    tb += std::memcmp(&t, rf.as<float>() + size_t(r) * N + n, 4) != 0;
                }
            report(tb == 0, "[%u <- %u] F32 logits == CPU lane-chain + xor-tree twin (%zu mismatches)", N, Kd, tb);
        }
        // Fused HcWrite epilogue, 16 rows, M3 vs M2.
        {
            Buf X2 = make_buf(size_t(R) * 4 * N * 2), X3 = make_buf(size_t(R) * 4 * N * 2), inj = make_buf(size_t(R) * 4 * 2);
            fast_bf16(X2.as<uint16_t>(), size_t(R) * 4 * N, 2.0f);
            std::memcpy(X3.as<uint16_t>(), X2.as<uint16_t>(), size_t(R) * 4 * N * 2);
            for (uint32_t i = 0; i < R * 4; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
            Buf y2 = make_buf(size_t(R) * N * 2), y3 = make_buf(size_t(R) * N * 2);
            auto enc = [&](const Buf& X, const Buf& y) {
                return [&](MetalCommandStream& s) {
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = y.view(); a.rows = R; a.n = N; a.k = Kd;
                    a.hc_fuse = true; a.hc_x = X.view(); a.hc_inj = inj.view();
                    return K().bf16_gemv(s, a);
                };
            };
            {
                OptsGuard g(m2g);
                REQUIRE_OK(run_frame(enc(X2, y2)));
            }
            REQUIRE_OK(run_frame(enc(X3, y3)));
            report(same_bytes(X2.as<uint16_t>(), X3.as<uint16_t>(), size_t(R) * 4 * N * 2) &&
                       same_bytes(y2.as<uint16_t>(), y3.as<uint16_t>(), size_t(R) * N * 2),
                   "[%u <- %u] fused HcWrite epilogue (16 rows): M3 streams + y == M2 (0-bit)", N, Kd);
        }
        // Unaligned activation view -> scalar-load variant (AL = false) == aligned variant.
        if (Kd % 8 == 0) {
            Buf bx2 = make_buf(size_t(R) * Kd * 2 + 16);
            std::memcpy(bx2.as<uint8_t>() + 2, bx.as<uint8_t>(), size_t(R) * Kd * 2);
            Buf yu = make_buf(size_t(R) * N * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx2.at(2, size_t(R) * Kd * 2); a.w = bw.view(); a.y = yu.view(); a.rows = R; a.n = N; a.k = Kd;
                a.out_f32 = true;
                return K().bf16_gemv_batch(s, a);
            }));
            report(same_bytes(yu.as<float>(), rf.as<float>(), size_t(R) * N * 4),
                   "[%u <- %u] unaligned-x scalar variant (AL = false) == 16-byte variant == M2 (0-bit)", N, Kd);
        }
    }
    // K % 8 != 0 tails (batch API, unaligned kernel): == CPU twin bitwise, rows-exact R = 1..16.
    for (uint32_t Kd : {517u, 7u, 1031u}) {
        const uint32_t N = 300;
        auto w = rand_bf16(size_t(N) * Kd, -0.2f, 0.2f);
        auto x = rand_bf16(size_t(R) * Kd, -2.0f, 2.0f);
        Buf bw = make_buf_from(w), bx = make_buf_from(x), yf = make_buf(size_t(R) * N * 4), yb = make_buf(size_t(R) * N * 2);
        fill_sentinel(yf);
        fill_sentinel(yb);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.y = yf.view(); a.rows = R; a.n = N; a.k = Kd; a.out_f32 = true;
            TRY_ST(K().bf16_gemv_batch(s, a));
            a.y = yb.view(); a.out_f32 = false;
            return K().bf16_gemv_batch(s, a);
        }));
        size_t tb = 0, bb = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                const float t = gemv_twin(&w[size_t(n) * Kd], &x[size_t(r) * Kd], Kd);
                tb += std::memcmp(&t, yf.as<float>() + size_t(r) * N + n, 4) != 0;
                bb += yb.as<uint16_t>()[size_t(r) * N + n] != f2bf(t);
            }
        size_t rbad = 0;
        for (uint32_t RR : {1u, 3u, 8u, 11u}) {
            Buf y = make_buf(size_t(RR) * N * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx.at(uint64_t(16 - RR) * Kd * 2, uint64_t(RR) * Kd * 2); a.w = bw.view(); a.y = y.view();
                a.rows = RR; a.n = N; a.k = Kd; a.out_f32 = true;
                return K().bf16_gemv_batch(s, a);
            }));
            rbad += !same_bytes(y.as<float>(), yf.as<float>() + size_t(16 - RR) * N, size_t(RR) * N * 4);
        }
        report(tb == 0 && bb == 0 && rbad == 0,
               "K = %u (K %% 8 = %u tail): F32 + BF16 == CPU twin (elements >= K skipped) and rows-exact (%zu / %zu / %zu)",
               Kd, Kd % 8, tb, bb, rbad);
    }
}

// ---------------------------------------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------------------------------------
MoeWeights make_moe_weights_fast(uint32_t E, uint32_t D, uint32_t I, uint32_t Is) {
    MoeWeights m;
    m.E = E; m.D = D; m.I = I; m.Is = Is;
    const size_t ws = size_t(E) * I * D, ss = size_t(E) * (I / 128) * (D / 128);
    m.b_router = make_buf(size_t(E) * D * 2);
    fast_bf16(m.b_router.as<uint16_t>(), size_t(E) * D, 0.15f);
    for (Buf* b : {&m.b_wg, &m.b_wu, &m.b_wd}) {
        *b = make_buf(ws);
        fast_e4m3(b->as<uint8_t>(), ws);
    }
    for (Buf* b : {&m.b_sg, &m.b_su, &m.b_sd}) {
        *b = make_buf(ss * 4);
        fast_scales(b->as<float>(), ss);
    }
    const float s1 = 1.7f / std::sqrt(float(D)), s2 = 1.7f / std::sqrt(float(Is));
    m.b_shg = make_buf(size_t(Is) * D * 2); fast_bf16(m.b_shg.as<uint16_t>(), size_t(Is) * D, s1);
    m.b_shu = make_buf(size_t(Is) * D * 2); fast_bf16(m.b_shu.as<uint16_t>(), size_t(Is) * D, s1);
    m.b_shd = make_buf(size_t(D) * Is * 2); fast_bf16(m.b_shd.as<uint16_t>(), size_t(D) * Is, s2);
    m.b_shs = make_buf(size_t(D) * 2); fast_bf16(m.b_shs.as<uint16_t>(), D, 2 * s1);
    return m;
}

void test_m3_moe() {
    std::printf("\n== M3 roofline FP8 MoE: 16-byte E4M3 lanes, fused gate/up/SwiGLU + down/w_k/combine, union B<=16 ==\n");
    OptsGuard m3(m3_opts());
    {
        Buf o2 = make_buf(1024), o3 = make_buf(1024);
        fill_sentinel(o2);
        fill_sentinel(o3);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().e4m3_probe(s, o2.view(), o3.view()); }));
        size_t bad = 0, nan_ok = 0;
        for (int c = 0; c < 256; ++c) {
            const double ref = e4m3_to_double(uint8_t(c));
            const float a = o2.as<float>()[c], b = o3.as<float>()[c];
            if (std::isnan(ref)) {
                nan_ok += std::isnan(a) && std::isnan(b);
                continue;
            }
            bad += !(double(a) == ref && double(b) == ref && std::signbit(a) == std::signbit(ref) &&
                     std::memcmp(&a, &b, 4) == 0);
        }
        report(bad == 0 && nan_ok == 2,
               "exhaustive E4M3: all 256 codes, M3 x4/x16 lane decode == M2 decode == exact value (signed zeros, "
               "subnormals, +-448; 0x7F/0xFF NaN) (%zu mismatches, %zu/2 NaN)", bad, nan_ok);
    }
    const Qwen4KernelOpts m2m = opts_without(&Qwen4KernelOpts::roofline_moe);
    const uint32_t E = 32, k = 8, D = 1024, I = 256, Is = 256, R = 16;
    MoeWeights m = make_moe_weights_fast(E, D, I, Is);
    Buf bx = make_buf(size_t(R) * D * 2);
    fast_bf16(bx.as<uint16_t>(), size_t(R) * D, 1.0f);
    for (int variant = 0; variant < 3; ++variant) {
        const bool hf = variant == 1, hcf = variant == 2;
        const char* vn = variant == 0 ? "canonical" : variant == 1 ? "hf_bitwise" : "fused HcWrite";
        Buf X0 = make_buf(size_t(R) * 4 * D * 2), inj = make_buf(size_t(R) * 4 * 2);
        fast_bf16(X0.as<uint16_t>(), size_t(R) * 4 * D, 2.0f);
        for (uint32_t i = 0; i < R * 4; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        auto layer = [&](MoeScratch& sc, uint32_t rows, uint32_t r0, const Buf* X) {
            return run_frame([&](MetalCommandStream& s) {
                MoeLayerArgs a = moe_args(m, sc, bx.at(uint64_t(r0) * D * 2, uint64_t(rows) * D * 2), rows, k);
                a.hf_bitwise = hf;
                if (hcf) {
                    a.hc_fuse = true;
                    a.hc_x = X->at(uint64_t(r0) * 4 * D * 2, uint64_t(rows) * 4 * D * 2);
                    a.hc_inj = inj.at(uint64_t(r0) * 8, uint64_t(rows) * 8);
                }
                return K().moe_layer(s, a);
            });
        };
        // M2 1-row references.
        std::vector<std::vector<uint16_t>> ref_out(R), ref_h(R), ref_x(R);
        {
            OptsGuard g(m2m);
            for (uint32_t r = 0; r < R; ++r) {
                MoeScratch s1 = make_moe_scratch(m, 1, k);
                Buf X = make_buf(size_t(R) * 4 * D * 2);
                std::memcpy(X.as<uint8_t>(), X0.as<uint8_t>(), X.bytes());
                REQUIRE_OK(layer(s1, 1, r, &X));
                ref_out[r] = download<uint16_t>(s1.out, D);
                ref_h[r] = download<uint16_t>(s1.h, size_t(k) * I);
                ref_x[r].assign(X.as<uint16_t>() + size_t(r) * 4 * D, X.as<uint16_t>() + size_t(r + 1) * 4 * D);
            }
        }
        size_t bad = 0, sent = 0;
        for (uint32_t RR = 1; RR <= R; ++RR) {
            MoeScratch sc = make_moe_scratch(m, RR, k);
            Buf X = make_buf(size_t(R) * 4 * D * 2);
            std::memcpy(X.as<uint8_t>(), X0.as<uint8_t>(), X.bytes());
            REQUIRE_OK(layer(sc, RR, 0, &X));
            sent += count_sentinel_u16(sc.out.as<uint16_t>(), size_t(RR) * D);
            for (uint32_t r = 0; r < RR; ++r) {
                bad += !same_bytes(sc.out.as<uint16_t>() + size_t(r) * D, ref_out[r].data(), size_t(D) * 2);
                bad += !same_bytes(sc.h.as<uint16_t>() + size_t(r) * k * I, ref_h[r].data(), size_t(k) * I * 2);
                if (hcf) bad += !same_bytes(X.as<uint16_t>() + size_t(r) * 4 * D, ref_x[r].data(), size_t(4) * D * 2);
            }
        }
        report(bad == 0 && sent == 0,
               "%s: M3 moe_layer R/B = 1..16 (union of up to %u experts) == M2 1-row blocks: out + h%s (0-bit; %zu diffs)",
               vn, E, hcf ? " + HC streams" : "", bad);
        if (variant == 0) {
            // Same 8-row block through the full M2 pipeline (union dispatch) vs M3.
            MoeScratch s2 = make_moe_scratch(m, 8, k), s3 = make_moe_scratch(m, 8, k);
            {
                OptsGuard g(m2m);
                REQUIRE_OK(layer(s2, 8, 4, nullptr));
            }
            REQUIRE_OK(layer(s3, 8, 4, nullptr));
            report(same_bytes(s2.out.as<uint16_t>(), s3.out.as<uint16_t>(), size_t(8) * D * 2) &&
                       same_bytes(s2.union_ids.as<int>(), s3.union_ids.as<int>(), size_t(8) * k * 4) &&
                       s2.union_count.as<uint32_t>()[0] == s3.union_count.as<uint32_t>()[0],
                   "R = 8 verify block: M3 == M2 (out, union ids, union count; %u experts)",
                   s3.union_count.as<uint32_t>()[0]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// QSA
// ---------------------------------------------------------------------------------------------------------
std::vector<uint16_t> tie_pool(uint32_t G) {
    std::vector<uint16_t> p(size_t(G) * kQd);
    std::vector<std::vector<uint16_t>> protos;
    for (int i = 0; i < 6; ++i) protos.push_back(rand_bf16(kQd, -0.5f, 1.0f));
    fast_bf16(p.data(), p.size(), 1.0f);
    for (uint32_t g = 0; g < G; ++g)
        if (fast_u64() % 2 == 0) std::memcpy(&p[size_t(g) * kQd], protos[size_t(fast_u64() % 6)].data(), kQd * 2);
    return p;
}

void test_m3_qsa() {
    std::printf("\n== M3 QSA: compress pos_offset, parallel score + chunked exact top-512 (bit-identical to M2) ==\n");
    OptsGuard m3(m3_opts());
    {
        const uint32_t N = 40;
        auto inv = host_inv_freq();
        auto wn = rand_bf16(kQd, -0.3f, 0.3f);
        auto kr = rand_bf16(size_t(N) * kQd, -1.0f, 1.0f);
        Buf bk = make_buf_from(kr), bw = make_buf_from(wn), bi = make_buf_from(inv);
        for (uint32_t off : {0u, 1u, 63u, 257u}) {
            const uint32_t G = (N + off) / 4 + 1;
            Buf pa = make_buf(size_t(G) * kQd * 2), pb = make_buf(size_t(G) * kQd * 2);
            Buf ta = make_buf(4 * kQd * 2), tb = make_buf(4 * kQd * 2);
            fill_sentinel(pa);
            fill_sentinel(pb);
            uint32_t p = 0, step = 0;
            while (p < N) {
                const uint32_t rows = std::min<uint32_t>((step % 3 == 2) ? 3u : 1u, N - p);
                const BufferView kv = bk.at(uint64_t(p) * kQd * 2, uint64_t(rows) * kQd * 2);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    QsaCompressArgs ca{kv, ta.view(), bw.view(), bi.view(), pa.view(), p, rows, 0, kRmsEps, off};
                    TRY_ST(K().qsa_compress(s, ca));
                    QsaCompressArgs cb{kv, tb.view(), bw.view(), bi.view(), pb.view(), p + off, rows, 0, kRmsEps};
                    TRY_ST(K().qsa_compress(s, cb));
                    bar(s);
                    QsaTailCommitArgs xa{kv, ta.view(), p, rows, 0, off};
                    TRY_ST(K().qsa_tail_commit(s, xa));
                    QsaTailCommitArgs xb{kv, tb.view(), p + off, rows, 0};
                    return K().qsa_tail_commit(s, xb);
                }));
                p += rows;
                ++step;
            }
            const size_t written = size_t(G) * kQd - count_sentinel_u16(pa.as<uint16_t>(), size_t(G) * kQd);
            report(written > 0 && same_bytes(pa.as<uint16_t>(), pb.as<uint16_t>(), size_t(G) * kQd * 2) &&
                       same_bytes(ta.as<uint16_t>(), tb.as<uint16_t>(), 4 * kQd * 2),
                   "pos_offset = %u: compress + tail at (pos0 = p, offset) == (pos0 = p + offset, 0), mixed 1/3-row "
                   "steps (pool %zu elems written, tail ring; 0-bit)", off, written);
        }
    }
    const Qwen4KernelOpts m2q = opts_without(&Qwen4KernelOpts::parallel_qsa);
    struct C {
        uint32_t pos0, R;
    };
    const C cases[] = {{2046, 8}, {4095, 8}, {20000, 8}, {70001, 8}, {131068, 4}};
    for (const C& c : cases) {
        const uint32_t ng = (c.pos0 + c.R) / 4;
        Buf bp = make_buf_from(tie_pool(ng));
        Buf bq = make_buf_from(rand_bf16(size_t(c.R) * 4 * kQd, -0.5f, 1.0f));
        QsaRun r2, r3;
        {
            OptsGuard g(m2q);
            r2 = run_qsa(bq, bp, c.pos0, c.R);
        }
        r3 = run_qsa(bq, bp, c.pos0, c.R);
        if (r2.sel.empty() || r3.sel.empty()) return;
        size_t ex = 0;
        for (uint32_t r = 0; r < c.R; ++r) {
            const uint32_t cg = (c.pos0 + r + 1) / 4;
            auto ref = topk_ref(r3.scores.data() + size_t(r) * ng, cg, 512);
            ex += r3.cnt[r] != ref.size() || !same_bytes(r3.sel.data() + size_t(r) * 512, ref.data(), ref.size() * 4);
        }
        const bool same = same_bytes(r2.scores.data(), r3.scores.data(), r2.scores.size() * 4) &&
                          same_bytes(r2.cnt.data(), r3.cnt.data(), c.R * 4) &&
                          same_bytes(r2.sel.data(), r3.sel.data(), r2.sel.size() * 4);
        report(same && ex == 0,
               "t = %u..%u (cg up to %u, %u chunk%s, heavy ties): M3 scores + selection == M2 (0-bit) and == stable "
               "(score desc, g asc) top-512 (%zu row diffs)", c.pos0, c.pos0 + c.R - 1, ng,
               std::max(1u, (ng + kQsaChunkGroups - 1) / kQsaChunkGroups),
               ng > kQsaChunkGroups ? "s, merge" : ", direct", ex);
        if (c.pos0 == 70001) {
            size_t rb = 0;
            for (uint32_t r = 0; r < c.R; ++r) {
                QsaRun one = run_qsa(bq, bp, c.pos0 + r, 1, r);
                if (one.sel.empty()) return;
                const uint32_t cg = (c.pos0 + r + 1) / 4;
                rb += one.cnt[0] != r3.cnt[r] || !same_bytes(one.sel.data(), r3.sel.data() + size_t(r) * 512, 512 * 4) ||
                      !same_bytes(one.scores.data(), r3.scores.data() + size_t(r) * ng, size_t(cg) * 4);
            }
            report(rb == 0, "rows-exact (multi-chunk): R = 8 rows == 1-row calls at pos0 + r (%zu diffs)", rb);
        }
    }
    // All-equal scores across 5 chunks: every tie -> the 512 lowest groups.
    {
        const uint32_t pos0 = 70000, ng = (pos0 + 1) / 4;
        std::vector<uint16_t> pool(size_t(ng) * kQd);
        auto proto = rand_bf16(kQd, 0.1f, 1.0f);
        for (uint32_t g = 0; g < ng; ++g) std::memcpy(&pool[size_t(g) * kQd], proto.data(), kQd * 2);
        Buf bp = make_buf_from(pool), bq = make_buf_from(rand_bf16(4 * kQd, 0.1f, 1.0f));
        QsaRun r3 = run_qsa(bq, bp, pos0, 1);
        if (r3.sel.empty()) return;
        bool ok = r3.cnt[0] == 512;
        for (uint32_t i = 0; i < 512 && ok; ++i) ok = r3.sel[i] == int(i);
        report(ok, "all %u groups tie across 5 chunks -> selection = groups 0..511 (ties -> lower g)", ng);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Split-KV attention
// ---------------------------------------------------------------------------------------------------------
KvFixture make_kv_fast(uint32_t npos) {
    KvFixture f;
    f.npos = npos;
    f.npages = (npos + f.PT - 1) / f.PT;
    f.page_table.resize(f.npages);
    std::iota(f.page_table.begin(), f.page_table.end(), 0);
    std::shuffle(f.page_table.begin(), f.page_table.end(), g_rng);
    f.K.resize(size_t(npos) * f.Hk * f.Dh);
    f.V.resize(size_t(npos) * f.Hk * f.Dh);
    fast_bf16(f.K.data(), f.K.size(), 1.0f);
    fast_bf16(f.V.data(), f.V.size(), 1.0f);
    const size_t page_elems = size_t(f.PT) * f.Hk * f.Dh;
    f.kpool = make_buf(f.npages * page_elems * 2);
    f.vpool = make_buf(f.npages * page_elems * 2);
    f.pt = make_buf_from(f.page_table);
    kv_host_write(f, npos, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
    return f;
}

std::vector<int> rand_sel(uint32_t cg, uint32_t n) {
    std::vector<int> a(cg);
    std::iota(a.begin(), a.end(), 0);
    for (uint32_t i = 0; i < n; ++i) std::swap(a[i], a[i + size_t(fast_u64() % (cg - i))]);
    a.resize(n);
    std::sort(a.begin(), a.end());
    return a;
}

std::vector<uint32_t> vis_list(uint32_t t, bool sparse, const int* sel, uint32_t nsel, uint32_t base) {
    std::vector<uint32_t> v;
    if (!sparse) {
        for (uint32_t p = 0; p <= t; ++p) v.push_back(base + p);
        return v;
    }
    const uint32_t cg = (t + 1) / 4;
    for (uint32_t i = 0; i < nsel; ++i)
        for (uint32_t o = 0; o < 4; ++o) v.push_back(base + 4 * uint32_t(sel[i]) + o);
    for (uint32_t p = 4 * cg; p <= t; ++p) v.push_back(base + p);
    return v;
}

void test_m3_attn() {
    std::printf("\n== M3 split-KV FlashDecoding: fixed splits + fixed-order merge; vs FP64, M2, rows-/batch-exact ==\n");
    OptsGuard m3(m3_opts());
    const Qwen4KernelOpts m2a = opts_without(&Qwen4KernelOpts::split_kv);
    struct C {
        uint32_t pos0;
        bool sparse;
    };
    const C cases[] = {{0, false}, {57, false}, {300, false}, {2043, false}, {2051, true}, {4088, true}, {32760, true}};
    const uint32_t R = 8;
    for (const C& c : cases) {
        KvFixture f = make_kv_fast(c.pos0 + R);
        const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
        auto qg = rand_bf16(size_t(R) * qgs, -1.0f, 1.0f);
        for (size_t i = 0; i < qg.size(); ++i)
            if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f);
        Buf bqg = make_buf_from(qg);
        Buf sel = make_buf(size_t(R) * kQsaBudgetGroups * 4), cnt = make_buf(R * 4);
        std::vector<std::vector<uint32_t>> vis(R);
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t t = c.pos0 + r;
            if (c.sparse) {
                auto s = rand_sel((t + 1) / 4, 512);
                std::memcpy(sel.as<int>() + size_t(r) * 512, s.data(), 512 * 4);
                cnt.as<uint32_t>()[r] = 512;
                vis[r] = vis_list(t, true, s.data(), 512, 0);
            } else {
                vis[r] = vis_list(t, false, nullptr, 0, 0);
            }
        }
        auto dec = [&](const Buf& out, uint32_t pos0, uint32_t rows, uint32_t r0, const Buf& sb, const Buf& cb) {
            return run_frame([&](MetalCommandStream& s) {
                AttnArgs a = attn_args(f, bqg, out, pos0, rows, r0, f.kpool.view(), f.vpool.view());
                a.sparse = c.sparse; a.sel = sb.view(); a.sel_count = cb.view();
                return K().attn_decode(s, a);
            });
        };
        Buf o3 = make_buf(size_t(R) * HD * 2), o3b = make_buf(size_t(R) * HD * 2), o2 = make_buf(size_t(R) * HD * 2);
        fill_sentinel(o3);
        REQUIRE_OK(dec(o3, c.pos0, R, 0, sel, cnt));
        REQUIRE_OK(dec(o3b, c.pos0, R, 0, sel, cnt));
        {
            OptsGuard g(m2a);
            REQUIRE_OK(dec(o2, c.pos0, R, 0, sel, cnt));
        }
        std::vector<double> ref;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, vis[r], h, ref);
        const size_t nv = vis[0].size();
        const size_t chunk = std::max<size_t>(kAttnMinChunk, (nv + kAttnMaxSplits - 1) / kAttnMaxSplits);
        char nm[200];
        std::snprintf(nm, sizeof nm, "%s t = %u..%u (|V| = %zu, %zu splits): split-KV vs FP64", c.sparse ? "sparse" : "dense",
                      c.pos0, c.pos0 + R - 1, nv, (nv + chunk - 1) / chunk);
        check_tol(nm, bf16_to_d(o3.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        // Split-KV is a different (fixed) FP32 order than M2: compare both against FP64 instead of each other.
        const BitCmp pr = cmp_bf16(o3.as<uint16_t>(), o2.as<uint16_t>(), ref.size());
        const TolResult e3 = measure_tol(bf16_to_d(o3.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        const TolResult e2 = measure_tol(bf16_to_d(o2.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        // Slack: 1 BF16 ULP at the output scale (both round the same FP32 value to BF16).
        double mref = 0;
        for (double v : ref) mref = std::max(mref, std::fabs(v));
        const double ulp = std::ldexp(1.0, -7) * std::max(1.0, mref);
        report(e3.rel <= 1.25 * e2.rel + 1e-4 && e3.max_err <= 1.25 * e2.max_err + ulp &&
                   same_bytes(o3.as<uint16_t>(), o3b.as<uint16_t>(), ref.size() * 2),
               "  t = %u: split-KV error vs FP64 (rel %.3e, max %.3e) <= 1.25x M2's (rel %.3e, max %.3e) + 1 ULP; "
               "%zu/%zu elements differ from M2 (max %d BF16 ULP); repeat run 0-bit", c.pos0, e3.rel, e3.max_err,
               e2.rel, e2.max_err, pr.mism, ref.size(), pr.max_ulp);
        size_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            Buf o1 = make_buf(size_t(HD) * 2), s1 = make_buf(kQsaBudgetGroups * 4), c1 = make_buf(4);
            std::memcpy(s1.as<int>(), sel.as<int>() + size_t(r) * 512, 512 * 4);
            c1.as<uint32_t>()[0] = cnt.as<uint32_t>()[r];
            REQUIRE_OK(dec(o1, c.pos0 + r, 1, r, s1, c1));
            bad += !same_bytes(o1.as<uint16_t>(), o3.as<uint16_t>() + size_t(r) * HD, HD * 2);
        }
        report(bad == 0, "  t = %u: rows-exact R = 8 split-KV rows == 1-row calls at pos0 + r (0-bit; %zu bad)", c.pos0, bad);
    }

    // Batched decode: 16 heterogeneous slots over 2 sequences with distinct page tables in one shared pool.
    {
        const uint32_t S = 4096;
        KvFixture f = make_kv_fast(2 * S);
        const uint32_t half = f.npages / 2, qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh, B = 16;
        std::vector<int> ptA(f.page_table.begin(), f.page_table.begin() + half);
        std::vector<int> ptB(f.page_table.begin() + half, f.page_table.end());
        Buf bptA = make_buf_from(ptA), bptB = make_buf_from(ptB);
        const uint32_t ts[B] = {5, 4095, 63, 2051, 64, 700, 2050, 3000, 2052, 4000, 0, 1023, 2499, 2047, 3333, 4094};
        auto qg = rand_bf16(size_t(B) * qgs, -1.0f, 1.0f);
        for (size_t i = 0; i < qg.size(); ++i)
            if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f);
        Buf bqg = make_buf_from(qg), sel = make_buf(size_t(B) * 512 * 4), cnt = make_buf(B * 4);
        std::vector<Qw4AttnSlot> slots(B);
        std::vector<std::vector<uint32_t>> vis(B);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t t = ts[b], cg = (t + 1) / 4;
            const bool sp = cg > 512;
            if (sp) {
                auto s = rand_sel(cg, 512);
                std::memcpy(sel.as<int>() + size_t(b) * 512, s.data(), 512 * 4);
                cnt.as<uint32_t>()[b] = 512;
            }
            vis[b] = vis_list(t, sp, sel.as<int>() + size_t(b) * 512, 512, (b % 2) ? S : 0);
            slots[b].page_table = ((b % 2) ? bptB : bptA).view().gpu_addr;
            slots[b].sel = sel.view().gpu_addr + uint64_t(b) * 512 * 4;
            slots[b].sel_count = cnt.view().gpu_addr + uint64_t(b) * 4;
            slots[b].t = t;
            slots[b].sparse = sp ? 1u : 0u;
        }
        Buf bslots = make_buf_from(slots);
        std::vector<std::vector<uint16_t>> one(B);
        for (uint32_t b = 0; b < B; ++b) {
            Buf o1 = make_buf(size_t(HD) * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnArgs a{};
                a.q = bqg.from(uint64_t(b) * qgs * 2);
                a.gate = bqg.from(uint64_t(b) * qgs * 2 + uint64_t(f.Dh) * 2);
                a.k_pool = f.kpool.view(); a.v_pool = f.vpool.view(); a.page_table = ((b % 2) ? bptB : bptA).view();
                a.out = o1.view(); a.rows = 1; a.pos0 = ts[b]; a.heads = f.H; a.hk = f.Hk; a.head_dim = f.Dh;
                a.page_tokens = f.PT; a.q_row_stride = qgs; a.q_head_stride = 2 * f.Dh; a.g_row_stride = qgs;
                a.g_head_stride = 2 * f.Dh; a.sparse = slots[b].sparse != 0;
                a.sel = sel.at(uint64_t(b) * 512 * 4, 512 * 4); a.sel_count = cnt.at(uint64_t(b) * 4, 4);
                return K().attn_decode(s, a);
            }));
            one[b] = download<uint16_t>(o1, HD);
        }
        Buf ob = make_buf(size_t(B) * HD * 2);
        size_t bad = 0;
        for (uint32_t BB : {1u, 5u, 16u}) {
            fill_sentinel(ob);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnBatchArgs a{};
                a.q = bqg.view(); a.gate = bqg.from(uint64_t(f.Dh) * 2); a.k_pool = f.kpool.view();
                a.v_pool = f.vpool.view(); a.slots = bslots.view(); a.out = ob.view(); a.batch = BB; a.heads = f.H;
                a.hk = f.Hk; a.head_dim = f.Dh; a.page_tokens = f.PT; a.q_row_stride = qgs; a.q_head_stride = 2 * f.Dh;
                a.g_row_stride = qgs; a.g_head_stride = 2 * f.Dh;
                return K().attn_decode_batch(s, a);
            }));
            for (uint32_t b = 0; b < BB; ++b) bad += !same_bytes(ob.as<uint16_t>() + size_t(b) * HD, one[b].data(), HD * 2);
        }
        std::vector<double> ref;
        for (uint32_t b = 0; b < B; ++b)
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(b) * qgs, 2 * f.Dh, vis[b], h, ref);
        check_tol("batched B = 16 (2 page tables, dense + sparse, t = 0..4095) vs FP64",
                  bf16_to_d(ob.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        report(bad == 0, "batch-exact: B in {1, 5, 16} slots == single-slot split-KV calls (per-slot page table / t / "
                         "sel; 0-bit; %zu bad rows)", bad);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Batched GDN
// ---------------------------------------------------------------------------------------------------------
void test_m3_gdn_batch() {
    std::printf("\n== M3 batched GDN decode: B = 16 slots, per-slot state pointers (Hv = 32, Hk = 16) ==\n");
    OptsGuard m3(m3_opts());
    const uint32_t B = 16, Hv = kHv, Hk = kHk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    for (uint32_t rows : {1u, 2u}) {
        std::vector<GdnInputs> in(B);
        std::vector<Buf> q(B), be(B), g(B), s_in(B), s_out(B), o(B), r_out(B), r_s(B);
        std::vector<Qw4GdnBatchSlot> sl(B);
        for (uint32_t b = 0; b < B; ++b) {
            in[b] = make_gdn_inputs(rows, Hv, Hk, b % 3 == 0);
            q[b] = make_buf_from(in[b].qkv); be[b] = make_buf_from(in[b].beta); g[b] = make_buf_from(in[b].g);
            s_in[b] = make_buf(SN * 4);
            for (size_t i = 0; i < SN; ++i) s_in[b].as<float>()[i] = float(int32_t(uint32_t(fast_u64()))) * 4.6e-11f;
            const bool inplace = (b % 2) == 1;
            s_out[b] = inplace ? s_in[b] : make_buf(SN * 4);
            o[b] = make_buf(size_t(rows) * Hv * kDk * 2);
            fill_sentinel(o[b]);
            r_out[b] = make_buf(size_t(rows) * Hv * kDk * 2);
            r_s[b] = make_buf(SN * 4);
            // Single-slot reference (state_in copy -> separate state_out).
            Buf sin_copy = make_buf(SN * 4);
            std::memcpy(sin_copy.as<float>(), s_in[b].as<float>(), SN * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnRecurrentArgs a{q[b].view(), be[b].view(), g[b].view(), sin_copy.view(), r_s[b].view(),
                                   r_out[b].view(), {}, rows, Hv, Hk, 0, true, false, 0};
                return K().gdn_recurrent(s, a);
            }));
            sl[b].qkv = q[b].view().gpu_addr;
            sl[b].beta = be[b].view().gpu_addr;
            sl[b].g = g[b].view().gpu_addr;
            sl[b].state_in = s_in[b].view().gpu_addr;
            sl[b].state_out = s_out[b].view().gpu_addr;
            sl[b].out = o[b].view().gpu_addr;
        }
        Buf bsl = make_buf_from(sl);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnRecurrentBatchArgs a{bsl.view(), B, rows, Hv, Hk, 0, true};
            return K().gdn_recurrent_batch(s, a);
        }));
        size_t bad = 0, sent = 0;
        for (uint32_t b = 0; b < B; ++b) {
            sent += count_sentinel_u16(o[b].as<uint16_t>(), size_t(rows) * Hv * kDk);
            bad += !same_bytes(o[b].as<uint16_t>(), r_out[b].as<uint16_t>(), size_t(rows) * Hv * kDk * 2);
            bad += !same_bytes(s_out[b].as<float>(), r_s[b].as<float>(), SN * 4);
        }
        report(bad == 0 && sent == 0,
               "rows/slot = %u: B = 16 batched (8 in-place states) == 16 single-slot qw4_gdn_recurrent calls: BF16 out + "
               "FP32 state (0-bit; %zu diffs)", rows, bad);
    }
}

// ---------------------------------------------------------------------------------------------------------
// FP8 HeadScreen
// ---------------------------------------------------------------------------------------------------------
struct HeadBufs {
    Buf q, scale, err, hi, blk, cand, ccnt, list, hdr, ind, z, id, val, info;
};

HeadBufs make_head_bufs(uint32_t V, uint32_t D) {
    HeadBufs h;
    h.q = make_buf(size_t(V) * D);
    h.scale = make_buf(size_t(V) * 4);
    h.err = make_buf(size_t(V) * 4);
    h.hi = make_buf(size_t(V) * 4);
    h.blk = make_buf(size_t(head_screen_blocks(V)) * 4);
    h.cand = make_buf(size_t(kHeadScreenChunks) * kHeadScreenCap * 4);
    h.ccnt = make_buf(kHeadScreenChunks * 4);
    h.list = make_buf(kHeadScreenCap * 4);
    h.hdr = make_buf(16);
    h.ind = make_buf(16);
    h.z = make_buf(size_t(V) * 4);
    h.id = make_buf(4);
    h.val = make_buf(4);
    h.info = make_buf(8);
    return h;
}

HeadScreenArgs head_args(const HeadBufs& h, const BufferView& x, const Buf& w, uint32_t V, uint32_t D, bool force) {
    HeadScreenArgs a{};
    a.x = x; a.w = w.view(); a.q = h.q.view(); a.scale = h.scale.view(); a.err = h.err.view(); a.hi = h.hi.view();
    a.blk = h.blk.view(); a.cand = h.cand.view(); a.ccnt = h.ccnt.view(); a.list = h.list.view(); a.hdr = h.hdr.view();
    a.indirect = h.ind.view(); a.z = h.z.view(); a.out_id = h.id.view(); a.out_val = h.val.view();
    a.out_info = h.info.view(); a.vocab = V; a.d = D; a.force_fallback = force;
    return a;
}

void plant_row(uint16_t* w, uint32_t row, uint32_t D, const std::vector<uint16_t>& x, double target) {
    double n2 = 0;
    for (uint32_t d = 0; d < D; ++d) n2 += double(bf2f(x[d])) * bf2f(x[d]);
    for (uint32_t d = 0; d < D; ++d) w[size_t(row) * D + d] = f2bf(float(target / n2 * bf2f(x[d])));
}

// Runs one greedy step through both paths and checks id / logit bit-parity. Returns 1 if screened.
int head_case(const char* name, const HeadBufs& h, const Buf& bw, const Buf& bx, uint32_t V, uint32_t D, bool force,
              size_t* hits_total, bool check_bound) {
    Buf zf = make_buf(size_t(V) * 4), idr = make_buf(4), vr = make_buf(4);
    {
        OptsGuard g(m2_opts());
        const Status st = run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs a;
            a.x = bx.view(); a.w = bw.view(); a.y = zf.view(); a.rows = 1; a.n = V; a.k = D; a.out_f32 = true;
            TRY_ST(K().bf16_gemv(s, a));
            bar(s);
            ArgmaxArgs am{zf.view(), idr.view(), vr.view(), 1, V, V};
            return K().argmax(s, am);
        });
        if (!st.ok()) {
            report(false, "%s: reference: %s", name, st.message.c_str());
            return 0;
        }
    }
    fill_sentinel(h.id);
    fill_sentinel(h.info);
    const Status st = run_frame([&](MetalCommandStream& s) {
        return K().head_screen_argmax(s, head_args(h, bx.view(), bw, V, D, force));
    });
    if (!st.ok()) {
        report(false, "%s: %s", name, st.message.c_str());
        return 0;
    }
    const int id = h.id.as<int>()[0], idref = idr.as<int>()[0];
    const bool fb = h.info.as<uint32_t>()[0] != 0;
    const uint32_t ncand = h.info.as<uint32_t>()[1], count = h.hdr.as<uint32_t>()[0];
    bool zok = true, inlist = fb;
    if (!fb) {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t row = h.list.as<uint32_t>()[i];
            zok = zok && row < V && std::memcmp(h.z.as<float>() + i, zf.as<float>() + row, 4) == 0;
            inlist = inlist || int(row) == idref;
        }
        *hits_total += 1;
    }
    size_t bound_bad = 0;
    if (check_bound && !fb)
        for (uint32_t n = 0; n < V; ++n) bound_bad += !(h.hi.as<float>()[n] >= zf.as<float>()[n]);
    if (fb && !force) {
        const uint32_t nb = head_screen_blocks(V);
        size_t bad_blk = 0, inf_err = 0, bad_hi = 0;
        for (uint32_t b = 0; b < nb; ++b) bad_blk += h.blk.as<uint32_t>()[b] == 0;
        for (uint32_t n = 0; n < V; ++n) {
            inf_err += !std::isfinite(h.err.as<float>()[n]);
            bad_hi += !std::isfinite(h.hi.as<float>()[n]);
        }
        uint32_t ccmax = 0, ccbad = 0;
        for (uint32_t c = 0; c < kHeadScreenChunks; ++c) {
            const uint32_t v = h.ccnt.as<uint32_t>()[c];
            ccbad += v == 0xFFFFFFFFu;
            if (v != 0xFFFFFFFFu) ccmax = std::max(ccmax, v);
        }
        std::printf("  [INFO] %s fallback: hdr {%u, %u, %u}, bad blocks %zu, err=inf rows %zu, non-finite hi %zu, "
                    "chunk counts: %u bad, max %u; hi[ref] = %.6g z[ref] = %.6g err[ref] = %.4g scale[ref] = %.4g\n",
                    name, h.hdr.as<uint32_t>()[0], h.hdr.as<uint32_t>()[1], h.hdr.as<uint32_t>()[2], bad_blk, inf_err,
                    bad_hi, ccbad, ccmax, double(h.hi.as<float>()[idref]), double(zf.as<float>()[idref]),
                    double(h.err.as<float>()[idref]), double(h.scale.as<float>()[idref]));
    }
    report(id == idref && std::memcmp(h.val.as<float>(), vr.as<float>(), 4) == 0 && zok && inlist && bound_bad == 0,
           "%s: id %d == full lm_head + argmax %d, logit bits equal; path %s (%u candidates%s)%s", name, id, idref,
           fb ? "FALLBACK (exact full V)" : "screened", ncand == 0xFFFFFFFFu ? 0u : ncand,
           fb ? "" : ", re-evaluated z == full logits bitwise", check_bound && !fb ? ", hi_n >= z_n for all n" : "");
    return fb ? 0 : 1;
}

void test_m3_head_screen() {
    std::printf("\n== M3 exact FP8 HeadScreen (V = 248,320, D = 2048, C_cap = 64): greedy id + logit bit-parity ==\n");
    OptsGuard m3(m3_opts());
    const uint32_t V = 248320, D = 2048;
    Buf bw = make_buf(size_t(V) * D * 2);
    uint16_t* w = bw.as<uint16_t>();
    fast_bf16(w, size_t(V) * D, 0.05f);
    const uint32_t NC = 8;
    std::vector<std::vector<uint16_t>> xs(NC);
    for (auto& x : xs) x = rand_bf16(D, -1.0f, 1.0f);
    plant_row(w, 123457, D, xs[0], 12.0);
    plant_row(w, 5000, D, xs[1], 12.0);
    std::memcpy(w + size_t(200000) * D, w + size_t(5000) * D, size_t(D) * 2); // exact tie
    plant_row(w, 1000, D, xs[2], 12.0);
    plant_row(w, 240000, D, xs[2], 12.25); // near tie, higher id wins
    plant_row(w, 248319, D, xs[3], 12.0);  // last id
    plant_row(w, 9, D, xs[5], 12.0);
    xs[5][100] = 0x7FC0;                   // NaN activation (after planting: the weights stay finite)
    plant_row(w, 77, D, xs[6], 12.0);
    plant_row(w, 31, D, xs[7], 8.0);
    HeadBufs h = make_head_bufs(V, D);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQuantArgs a{bw.view(), h.q.view(), h.scale.view(), h.err.view(), V, D};
        return K().head_quantize_fp8(s, a);
    }));
    // Quantizer: no NaN / subnormal codes, s = amax / 448, err_n >= ||W_n - s_n q_n|| (FP64), sampled rows.
    {
        size_t bad_code = 0, bad_err = 0, bad_scale = 0, rows = 0;
        for (uint32_t n = 0; n < V; n += 97) {
            ++rows;
            const uint8_t* qr = h.q.as<uint8_t>() + size_t(n) * D;
            const float s = h.scale.as<float>()[n];
            double e2 = 0, amax = 0;
            for (uint32_t d = 0; d < D; ++d) {
                const uint8_t c = qr[d];
                bad_code += (c & 0x7F) == 0x7F || ((c & 0x78) == 0 && (c & 7) != 0);
                const double wv = bf2f(w[size_t(n) * D + d]);
                amax = std::max(amax, std::fabs(wv));
                const double dlt = wv - double(s) * e4m3_to_double(c);
                e2 += dlt * dlt;
            }
            bad_scale += float(amax) * (1.0f / 448.0f) != s;
            bad_err += !(double(h.err.as<float>()[n]) >= std::sqrt(e2)) || !std::isfinite(h.err.as<float>()[n]);
        }
        report(bad_code == 0 && bad_err == 0 && bad_scale == 0,
               "quantizer (%zu sampled rows): no NaN / subnormal E4M3 codes, s_n = amax_n / 448, err_n >= ||W_n - s_n "
               "q_n|| (%zu / %zu / %zu bad)", rows, bad_code, bad_scale, bad_err);
    }
    const char* names[NC] = {"single planted winner", "exact tie ids 5000 / 200000 -> 5000", "near tie 1000 vs 240000",
                             "last id 248319", "unplanted random logits", "NaN activation", "force_fallback",
                             "moderate margin"};
    size_t hits = 0;
    int screened = 0;
    std::vector<Buf> bxs;
    for (uint32_t c = 0; c < NC; ++c) {
        bxs.push_back(make_buf_from(xs[c]));
        screened += head_case(names[c], h, bw, bxs.back(), V, D, c == 6, &hits, c == 0 || c == 2);
    }
    report(screened >= 4, "screen path actually taken (non-vacuous parity): %d / %u steps screened", screened, NC);

    // Other widths (C1 / C2 screen variants) and a non-finite weight row (-> exact fallback).
    for (uint32_t D2 : {512u, 1024u}) {
        const uint32_t V2 = 50000;
        Buf bw2 = make_buf(size_t(V2) * D2 * 2);
        fast_bf16(bw2.as<uint16_t>(), size_t(V2) * D2, 0.08f);
        auto x2 = rand_bf16(D2, -1.0f, 1.0f);
        plant_row(bw2.as<uint16_t>(), 4321, D2, x2, 10.0);
        Buf bx2 = make_buf_from(x2);
        HeadBufs h2 = make_head_bufs(V2, D2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQuantArgs a{bw2.view(), h2.q.view(), h2.scale.view(), h2.err.view(), V2, D2};
            return K().head_quantize_fp8(s, a);
        }));
        char nm[96];
        std::snprintf(nm, sizeof nm, "D = %u planted winner", D2);
        head_case(nm, h2, bw2, bx2, V2, D2, false, &hits, true);
        if (D2 == 512) {
            bw2.as<uint16_t>()[size_t(17) * D2 + 3] = 0x7F80; // +Inf weight
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                HeadQuantArgs a{bw2.view(), h2.q.view(), h2.scale.view(), h2.err.view(), V2, D2};
                return K().head_quantize_fp8(s, a);
            }));
            std::snprintf(nm, sizeof nm, "D = %u with a +Inf weight row", D2);
            head_case(nm, h2, bw2, bx2, V2, D2, false, &hits, false);
            bool forced = h2.info.as<uint32_t>()[0] == 1;
            for (uint32_t i = 0; i < h2.hdr.as<uint32_t>()[0] && !forced; ++i) forced = h2.list.as<uint32_t>()[i] == 17;
            report(h2.err.as<float>()[17] == INFINITY && forced,
                   "non-finite weight row -> err = +Inf -> forced candidate (exact re-evaluation), never screened out");
        }
    }

    // ABBA: HeadScreen (case 0) vs M2 full lm_head GEMV + qw4_argmax.
    Qwen4KernelOpts m2h = m2_opts();
    abba("HeadScreen (screened step) vs full lm_head", double(V) * D * 2, m3_opts(), m2h, 4,
         [&](MetalCommandStream& s) { return K().head_screen_argmax(s, head_args(h, bxs[0].view(), bw, V, D, false)); });
    // Worst case: screen + exact full-V fallback (e.g. flat logits / > 64 candidates).
    abba("HeadScreen (fallback step) vs full lm_head", double(V) * D * 2, m3_opts(), m2h, 4,
         [&](MetalCommandStream& s) { return K().head_screen_argmax(s, head_args(h, bxs[0].view(), bw, V, D, true)); });
}

// ---------------------------------------------------------------------------------------------------------
// ABBA benchmarks: GEMV, MoE, QSA + split-KV
// ---------------------------------------------------------------------------------------------------------
void test_m3_bench() {
    std::printf("\n== M3 paired ABBA benchmarks vs M2 (GPU time per op, median of 8 paired cycles) ==\n");
    OptsGuard m3(m3_opts());
    const Qwen4KernelOpts m3o = m3_opts();
    {
        const Qwen4KernelOpts m2o = opts_without(&Qwen4KernelOpts::roofline_gemv);
        struct G {
            const char* name;
            uint32_t N, K;
            bool f32;
        };
        const G gs[] = {{"GEMV [2048->6144]", 6144, 2048, false}, {"GEMV [4096->2048]", 2048, 4096, false},
                        {"GEMV lm_head [2048->248320]", 248320, 2048, true}};
        for (const G& g : gs) {
            Buf bw = make_buf(size_t(g.N) * g.K * 2), bx = make_buf(size_t(8) * g.K * 2);
            fast_bf16(bw.as<uint16_t>(), size_t(g.N) * g.K, 0.03f);
            fast_bf16(bx.as<uint16_t>(), size_t(8) * g.K, 1.0f);
            const uint32_t yb = g.f32 ? 4 : 2;
            Buf y2 = make_buf(size_t(8) * g.N * yb), y3 = make_buf(size_t(8) * g.N * yb);
            for (uint32_t rows : {1u, 8u}) {
                auto enc = [&](const Buf& y) {
                    return [&, rows](MetalCommandStream& s) {
                        Bf16GemvArgs a;
                        a.x = bx.view(); a.w = bw.view(); a.y = y.view(); a.rows = rows; a.n = g.N; a.k = g.K;
                        a.out_f32 = g.f32;
                        return K().bf16_gemv(s, a);
                    };
                };
                {
                    OptsGuard og(m2o);
                    REQUIRE_OK(run_frame(enc(y2)));
                }
                REQUIRE_OK(run_frame(enc(y3)));
                report(same_bytes(y2.as<uint8_t>(), y3.as<uint8_t>(), size_t(rows) * g.N * yb),
                       "%s R=%u: M3 output == M2 output (0-bit)", g.name, rows);
                const double bytes = double(g.N) * g.K * 2 + double(rows) * (g.K * 2 + g.N * yb);
                const int reps = std::clamp(int(4e8 / bytes), 3, 200);
                char nm[96];
                std::snprintf(nm, sizeof nm, "%s %s", g.name, rows == 1 ? "R=1" : "B=8");
                abba(nm, bytes, m3o, m2o, reps, enc(y3));
            }
        }
    }
    {
        const Qwen4KernelOpts m2o = opts_without(&Qwen4KernelOpts::roofline_moe);
        const uint32_t E = 256, k = 8, D = 2048, I = 512, Is = 512;
        MoeWeights m = make_moe_weights_fast(E, D, I, Is);
        Buf bx = make_buf(size_t(8) * D * 2);
        fast_bf16(bx.as<uint16_t>(), size_t(8) * D, 1.0f);
        for (uint32_t rows : {1u, 8u}) {
            MoeScratch s2 = make_moe_scratch(m, rows, k), s3 = make_moe_scratch(m, rows, k);
            auto enc = [&](MoeScratch& sc) {
                return [&, rows](MetalCommandStream& s) { return K().moe_layer(s, moe_args(m, sc, bx.view(), rows, k)); };
            };
            {
                OptsGuard og(m2o);
                REQUIRE_OK(run_frame(enc(s2)));
            }
            REQUIRE_OK(run_frame(enc(s3)));
            const uint32_t U = s3.union_count.as<uint32_t>()[0];
            report(same_bytes(s2.out.as<uint16_t>(), s3.out.as<uint16_t>(), size_t(rows) * D * 2),
                   "MoE E=256 top-8 D=2048 I=512 %s: M3 out == M2 out (0-bit, %u union experts)",
                   rows == 1 ? "R=1" : "B=8", U);
            const double bytes = double(U) * 3 * I * D + double(E) * D * 2 + 3.0 * Is * D * 2;
            char nm[96];
            std::snprintf(nm, sizeof nm, "MoE 256e top-8 %s (U=%u)", rows == 1 ? "B=1" : "B=8", U);
            abba(nm, bytes, m3o, m2o, rows == 1 ? 20 : 8, enc(s3));
        }
    }
    for (uint32_t t : {4095u, 32767u}) {
        const uint32_t ng = (t + 1) / 4;
        Buf bp = make_buf(size_t(ng) * kQd * 2);
        fast_bf16(bp.as<uint16_t>(), size_t(ng) * kQd, 1.0f);
        Buf bq = make_buf_from(rand_bf16(4 * kQd, -1.0f, 1.0f));
        Buf sc = make_buf(size_t(ng) * 4), sel = make_buf(kQsaBudgetGroups * 4), cnt = make_buf(4);
        Buf sel2 = make_buf(kQsaBudgetGroups * 4), cnt2 = make_buf(4);
        KvFixture f = make_kv_fast(t + 1);
        const uint32_t qgs = f.H * 2 * f.Dh;
        Buf bqg = make_buf_from(rand_bf16(qgs, -1.0f, 1.0f)), out = make_buf(size_t(f.H) * f.Dh * 2);
        auto index = [&](const Buf& s_, const Buf& c_) {
            return [&](MetalCommandStream& s) {
                QsaIndexArgs a{bq.view(), bp.view(), sc.view(), s_.view(), c_.view(), 1, t, 4, 0, kQd, ng};
                return K().qsa_index(s, a);
            };
        };
        auto attn = [&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, out, t, 1, 0, f.kpool.view(), f.vpool.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return K().attn_decode(s, a);
        };
        {
            OptsGuard og(m2_opts());
            REQUIRE_OK(run_frame(index(sel2, cnt2)));
        }
        REQUIRE_OK(run_frame(index(sel, cnt)));
        report(same_bytes(sel.as<int>(), sel2.as<int>(), kQsaBudgetGroups * 4) && cnt.as<uint32_t>()[0] == 512,
               "QSA t=%u: M3 selection == M2 selection (0-bit, 512 groups)", t);
        const double ib = double(ng) * kQd * 2, ab = double(2048 + (t + 1) % 4) * f.Hk * f.Dh * 2 * 2;
        char nm[96];
        std::snprintf(nm, sizeof nm, "QSA index t=%uK", (t + 1) / 1024);
        abba(nm, ib, m3o, opts_without(&Qwen4KernelOpts::parallel_qsa), 10, index(sel, cnt));
        std::snprintf(nm, sizeof nm, "attn decode (sparse) t=%uK", (t + 1) / 1024);
        Qwen4KernelOpts m2a = opts_without(&Qwen4KernelOpts::split_kv);
        abba(nm, ab, m3o, m2a, 10, attn);
        std::snprintf(nm, sizeof nm, "QSA + attn total t=%uK", (t + 1) / 1024);
        Qwen4KernelOpts m2b = m3o;
        m2b.parallel_qsa = false;
        m2b.split_kv = false;
        abba(nm, ib + ab, m3o, m2b, 10, [&](MetalCommandStream& s) {
            TRY_ST(index(sel, cnt)(s));
            bar(s);
            return attn(s);
        });
    }
}

// =========================================================================================================
// 9. M4 decode optimisation: 40-core small-N GEMV, fused HcRead (hc_act epilogue + qw4_hc_up_mix), zero-spill
//    2D-parallel FP8 MoE, batched conv / KV append. Every M4 path is 0-bit memcmp-identical to its M3 / M2
//    reference (deterministic seeded property tests), rollback flags restore M3, and within-process paired ABBA
//    measures each candidate (A = M4 candidate, B = M3 baseline; cycle 0 dropped).
// =========================================================================================================

// ---- generic paired ABBA (A = candidate, B = baseline) ----
struct Abba4Row {
    std::string name;
    double base_us, cand_us, bytes, speedup, lo, hi;
};
std::vector<Abba4Row> g_abba4;

template <typename FB, typename FA>
void abba_pair(const char* name, double bytes, int reps, FB&& base, FA&& cand) {
    const Qwen4KernelOpts saved = K().opts();
    bool ok = true;
    auto run = [&](auto& f) -> double {
        const Status st = run_frame([&](MetalCommandStream& s) {
            for (int i = 0; i < reps; ++i) {
                if (i) bar(s);
                TRY_ST(f(s));
            }
            return Status::Ok();
        });
        if (!st.ok()) {
            ok = false;
            std::printf("  [ABBA4] %s: %s\n", name, st.message.c_str());
            return std::nan("");
        }
        return g_gpu->stream->last_gpu_duration_us() / reps;
    };
    const int cycles = 9;
    std::vector<double> ta, tb, rr;
    for (int c = 0; c < cycles; ++c) {
        double a1, a2, b1, b2;
        if (c % 2 == 0) {
            a1 = run(cand); b1 = run(base); b2 = run(base); a2 = run(cand);
        } else {
            b1 = run(base); a1 = run(cand); a2 = run(cand); b2 = run(base);
        }
        if (c == 0) continue; // warm-up
        ta.push_back(0.5 * (a1 + a2));
        tb.push_back(0.5 * (b1 + b2));
        rr.push_back(tb.back() / ta.back());
    }
    K().set_opts(saved);
    const double lo = rr.empty() ? std::nan("") : *std::min_element(rr.begin(), rr.end());
    const double hi = rr.empty() ? std::nan("") : *std::max_element(rr.begin(), rr.end());
    Abba4Row row{name, median(tb), median(ta), bytes, median(rr), lo, hi};
    report(ok && std::isfinite(row.speedup), "ABBA %s timed (%d paired cycles after warm-up)", name, cycles - 1);
    g_abba4.push_back(row);
    std::printf("  [ABBA4] %-46s base %9.1f us | cand %9.1f us | %.3fx (paired range %.3f..%.3f)\n", name,
                row.base_us, row.cand_us, row.speedup, lo, hi);
}

// Same op, two kernel-opts settings (each frame sets its opts before encoding).
template <typename F>
void abba_opts(const char* name, double bytes, int reps, const Qwen4KernelOpts& base_o, const Qwen4KernelOpts& cand_o,
               F&& enc) {
    abba_pair(name, bytes, reps, [&](MetalCommandStream& s) { K().set_opts(base_o); return enc(s); },
              [&](MetalCommandStream& s) { K().set_opts(cand_o); return enc(s); });
}

// =========================================================================================================
// Wave 2 / Lane 2B: multi-threadgroup (64 vocab chunks / row) IEEE-strict sample_and_probs + spec_verify_mode_b.
//   (0) routing: scratch size helper, eligibility (scratch / vocab / rows / opts), legacy fallbacks bit-identical;
//   (a) sample_and_probs q vs FP64 softmax (<= 1e-6 at softcap 0), ids == a CPU FP64 replica of the CDF draw over the
//       stored q (same 48-bit Philox uniform; draws within 1e-8 of an interval edge are not judged), dead rows (+inf ->
//       lowest +inf id, all NaN / -inf -> -1), deterministic;
//   (b) statistics: planted support on chunk boundaries / partial last chunk (chi^2 vs exact p) and a flat row binned
//       by chunk and by position inside the chunk;
//   (c) Mode B vs the 1-TG kernel: accept chains equal (boundary-ambiguous decisions excluded), forced r* = 0 / mid /
//       K, residual / bonus tokens consistent with FP64 CDF inversion, dead rows, zero-residual fallback, n_seq > 1,
//       deterministic; emitted-token / bonus / acceptance statistics under an adversarial q.
// =========================================================================================================
constexpr uint32_t kTagCdfCpu = 0x43444653u; // 'CDFS'

double u48_cpu(uint32_t c0, uint32_t c1, uint32_t c2, uint64_t seed) {
    const auto x = philox_cpu({c0, c1, c2, kTagCdfCpu}, {uint32_t(seed), uint32_t(seed >> 32)});
    return double(x[0] >> 8) * std::ldexp(1.0, -24) + double((x[1] >> 8) | 1u) * std::ldexp(1.0, -48);
}

inline void neumaier(double& s, double& c, double x) {
    const double t = s + x;
    c += (std::fabs(s) >= std::fabs(x)) ? (s - t) + x : (x - t) + s;
    s = t;
}

// FP64 inverse CDF of non-negative weights at u: first index whose inclusive prefix > u * total (-1 if no mass);
// margin = distance of the target to the nearest edge of that index's interval, relative to the total.
struct CdfRef {
    int    id;
    double lo, hi, t, total, margin;
};
CdfRef cdf_ref(const std::vector<double>& w, double u) {
    double s = 0.0, c = 0.0;
    for (double x : w) if (x > 0.0) neumaier(s, c, x);
    const double total = s + c;
    if (!(total > 0.0)) return {-1, 0, 0, 0, 0, 1.0};
    const double t = u * total;
    s = c = 0.0;
    int last = -1;
    double llo = 0.0, lhi = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
        if (!(w[i] > 0.0)) continue;
        const double lo = s + c;
        neumaier(s, c, w[i]);
        const double hi = s + c;
        last = int(i);
        llo = lo;
        lhi = hi;
        if (hi > t) return {int(i), lo, hi, t, total, std::min(t - lo, hi - t) / total};
    }
    return {last, llo, lhi, t, total, 0.0};
}

// Weights of one Mode B selected row in FP64: residual max(0, p - max(q, 0)) or p.
std::vector<double> mb_weights(const std::vector<double>& p, const float* q, bool residual) {
    std::vector<double> w(p);
    if (residual) {
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::max(0.0, p[i] - std::max(double(q[i]), 0.0));
    }
    return w;
}

// Lowest +inf index of a row, else -1 (the multi-TG dead-row draw).
int dead_row_id(const float* l, uint32_t V) {
    for (uint32_t i = 0; i < V; ++i)
        if (l[i] == INFINITY) return int(i);
    return -1;
}

Qwen4KernelOpts fast_sampler_opts(bool on) {
    Qwen4KernelOpts o = K().opts();
    o.p6r_fast_sampler = on;
    return o;
}

void test_p6r_fast_sampler() {
    std::printf("\n== Wave 2 / Lane 2B: multi-TG IEEE-strict sample_and_probs + spec_verify_mode_b (64 chunks / row) ==\n");
    if (!K().sampler_mtg_ready()) {
        report(false, "multi-TG sampler pipelines unavailable (qw4_sp_chunk_stats / *_mtg_*)");
        return;
    }
    OptsGuard og(fast_sampler_opts(true));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint64_t SB = Qwen4Kernels::sample_scratch_bytes();
    Buf sc = make_buf(Qwen4Kernels::sample_scratch_bytes(16, 4));

    // (0) Routing.
    {
        const BufferView s1 = sc.at(0, SB);
        bool ok = SB == 33280u && Qwen4Kernels::sample_scratch_bytes(16) == SB && SB <= 65536u &&
                  Qwen4Kernels::sample_scratch_bytes(16, 3) == 3u * SB && Qwen4Kernels::sample_scratch_bytes(0, 0) == 2080u;
        ok = ok && K().sampler_mtg_eligible(16, 248320, 1, s1) && K().sampler_mtg_eligible(1, 4096, 1, s1) &&
             K().sampler_mtg_eligible(8, 248320, 2, s1) && !K().sampler_mtg_eligible(16, 248320, 2, s1) &&
             !K().sampler_mtg_eligible(17, 248320, 1, sc.view()) && !K().sampler_mtg_eligible(4, 4095, 1, s1) &&
             !K().sampler_mtg_eligible(4, 248320, 1, BufferView{}) &&
             !K().sampler_mtg_eligible(16, 248320, 1, sc.at(0, SB - 16)) &&
             !K().sampler_mtg_eligible(1, 248320, 1, sc.at(4, 4096));
        {
            OptsGuard off(fast_sampler_opts(false));
            ok = ok && !K().sampler_mtg_eligible(16, 248320, 1, s1);
        }
        report(ok, "scratch: sample_scratch_bytes() = sample_scratch_bytes(16) = %llu B <= 64 KiB; eligibility gates "
                   "(rows <= 16, n_seq x rows fits, vocab >= 4096, valid 16-B aligned scratch, p6r_fast_sampler)",
               (unsigned long long)SB);
        // Fallbacks: no / short scratch, small vocab, opts off => the 1-TG kernel (ids == qw4_sample bit for bit).
        size_t bad = 0, cases = 0;
        for (uint32_t V : {248320u, 4095u}) {
            const uint32_t R = 4;
            std::vector<float> lg(size_t(R) * V);
            for (auto& v : lg) v = 2.0f * nd(g_rng);
            Buf bl = make_buf_from(lg), b0 = make_buf(R * 4), b1 = make_buf(R * 4), bq = make_buf(size_t(R) * V * 4);
            for (int mode = 0; mode < 3; ++mode) {
                if (V == 4095u ? mode != 0 : mode == 0) continue; // V = 4095: full scratch; V = 248320: short / off
                OptsGuard g(fast_sampler_opts(mode != 2));
                fill_sentinel(b1);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    TRY_ST(K().sample(s, SampleArgs{bl.view(), b0.view(), R, V, V, 99ULL, 7u, 0.8f, 0.0f}));
                    SampleAndProbsArgs pa;
                    pa.logits = bl.view(); pa.ids = b1.view(); pa.q_probs = bq.view();
                    pa.rows = R; pa.vocab = V; pa.seed = 99ULL; pa.pos0 = 7u; pa.temperature = 0.8f;
                    pa.scratch = mode == 1 ? sc.at(0, Qwen4Kernels::sample_scratch_bytes(R) - 16) : sc.at(0, SB);
                    return K().sample_and_probs(s, pa);
                }));
                ++cases;
                bad += !same_bytes(b0.as<int>(), b1.as<int>(), R * 4);
            }
        }
        report(bad == 0, "fallbacks (V = 4095 with scratch, short scratch, DYNAMO_NO_P6R_FAST_SAMPLER opts) take the 1-TG "
                         "kernel: ids == qw4_sample bit-identical (%zu/%zu)", cases - bad, cases);
    }

    // (a) sample_and_probs: q accuracy, exact CDF draw vs CPU replica, dead rows, determinism.
    {
        size_t q_rows = 0, q_bad = 0, special_bad = 0, id_rows = 0, id_bad = 0, id_amb = 0, det_bad = 0, dead_bad = 0;
        double worst_dq = 0.0, worst_leg = 0.0, worst_sum = 0.0;
        for (uint32_t V : {248320u, 4133u}) {
            const uint32_t RM = kSampleProbsMaxRows;
            const uint32_t ls = V + (V == 4133u ? 27u : 0u), qs = V + (V == 4133u ? 5u : 0u);
            for (float T : {0.7f, 1.0f}) {
                for (float cap : {0.0f, 30.0f}) {
                    std::vector<float> lg(size_t(RM) * ls, 0.0f);
                    for (uint32_t r = 0; r < RM; ++r) {
                        const float scl = 0.5f + 0.75f * float(r), off = float(int(r % 5) - 2) * 15.0f;
                        for (uint32_t i = 0; i < V; ++i) lg[size_t(r) * ls + i] = off + scl * nd(g_rng);
                        lg[size_t(r) * ls + (r * 37u) % V] = off + scl * 4.5f;
                        lg[size_t(r) * ls + (r * 37u + 11u) % V] = off + scl * 4.5f;
                    }
                    // Special rows: 3 = NaN / -inf sprinkled, 6 = two +inf, 9 = all NaN, 12 = all -inf.
                    for (uint32_t i = 0; i < V; i += 97u) lg[size_t(3) * ls + i] = NAN;
                    for (uint32_t i = 5u; i < V; i += 101u) lg[size_t(3) * ls + i] = -INFINITY;
                    lg[size_t(6) * ls + V / 3u] = INFINITY;
                    lg[size_t(6) * ls + V - 1u] = INFINITY;
                    for (uint32_t i = 0; i < V; ++i) lg[size_t(9) * ls + i] = NAN;
                    for (uint32_t i = 0; i < V; ++i) lg[size_t(12) * ls + i] = -INFINITY;
                    Buf bl = make_buf_from(lg), bid0 = make_buf(RM * 4), bid1 = make_buf(RM * 4), bid2 = make_buf(RM * 4);
                    Buf bq0 = make_buf(size_t(RM) * qs * 4), bq1 = make_buf(size_t(RM) * qs * 4),
                        bq2 = make_buf(size_t(RM) * qs * 4);
                    for (uint32_t R : {1u, 2u, 5u, 8u, 13u, 16u}) {
                        const uint64_t seed = 0x5EED0000ULL + R * 13u + uint64_t(T * 10.0f) + uint64_t(cap);
                        const uint32_t pos0 = 100u * R + 1u;
                        fill_sentinel(bid0); fill_sentinel(bid1); fill_sentinel(bid2);
                        fill_sentinel(bq0); fill_sentinel(bq1); fill_sentinel(bq2);
                        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                            SampleAndProbsArgs pa;
                            pa.logits = bl.view(); pa.rows = R; pa.vocab = V; pa.logit_stride = ls; pa.q_stride = qs;
                            pa.seed = seed; pa.pos0 = pos0; pa.temperature = T; pa.softcap = cap;
                            pa.ids = bid0.view(); pa.q_probs = bq0.view();
                            if (K().sample_and_probs_ready()) TRY_ST(K().sample_and_probs(s, pa)); // legacy 1-TG
                            pa.scratch = sc.at(0, SB);
                            pa.ids = bid1.view(); pa.q_probs = bq1.view();
                            TRY_ST(K().sample_and_probs(s, pa));
                            bar(s);
                            pa.ids = bid2.view(); pa.q_probs = bq2.view();
                            return K().sample_and_probs(s, pa);
                        }));
                        det_bad += !same_bytes(bid1.as<int>(), bid2.as<int>(), R * 4) ||
                                   !same_bytes(bq1.as<float>(), bq2.as<float>(), (size_t(R - 1) * qs + V) * 4);
                        const float inv_temp = 1.0f / T;
                        for (uint32_t r = 0; r < R; ++r) {
                            const float* lr = &lg[size_t(r) * ls];
                            const float* qr = bq1.as<float>() + size_t(r) * qs;
                            const float* ql = bq0.as<float>() + size_t(r) * qs;
                            const std::vector<double> ref = p6r_ref_probs(lr, V, inv_temp, cap);
                            double md = 0.0, sum = 0.0, rsum = 0.0, ml = 0.0;
                            std::vector<double> w(V);
                            for (uint32_t i = 0; i < V; ++i) {
                                md = std::max(md, std::fabs(double(qr[i]) - ref[i]));
                                if (K().sample_and_probs_ready()) ml = std::max(ml, std::fabs(double(qr[i]) - double(ql[i])));
                                sum += double(qr[i]);
                                rsum += ref[i];
                                w[i] = double(qr[i]);
                                if (!std::isfinite(lr[i]) && qr[i] != 0.0f) ++special_bad;
                                if (!std::isfinite(qr[i]) || qr[i] < 0.0f) ++special_bad;
                            }
                            if (rsum == 0.0 && sum != 0.0) ++special_bad;
                            const double tol = cap > 0.0f ? 2e-5 : 1e-6;
                            ++q_rows;
                            if (md > tol || (rsum > 0.0 && std::fabs(sum - 1.0) > 2e-6)) {
                                ++q_bad;
                                std::printf("  [mtg sample] V=%u T=%.1f cap=%.0f R=%u row %u: max|dq| %.3e sum %.9f\n", V, T,
                                            cap, R, r, md, sum);
                            }
                            if (cap == 0.0f) worst_dq = std::max(worst_dq, md);
                            worst_leg = std::max(worst_leg, ml);
                            if (rsum > 0.0) worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
                            const int got = bid1.as<int>()[r];
                            if (rsum == 0.0) {
                                const int want = dead_row_id(lr, V);
                                if (got != want) {
                                    ++dead_bad;
                                    std::printf("  [mtg sample] dead row V=%u R=%u r=%u: id %d want %d\n", V, R, r, got, want);
                                }
                                // softcap 0: the 1-TG Gumbel-max id of a dead row is the same (lowest +inf / -1).
                                if (cap == 0.0f && K().sample_and_probs_ready() && bid0.as<int>()[r] != want) ++dead_bad;
                                continue;
                            }
                            const CdfRef cr = cdf_ref(w, u48_cpu(pos0 + r, 0u, 0u, seed));
                            ++id_rows;
                            if (cr.margin < 1e-8) { // chunk masses se_c g_c vs the stored q: ~1e-9 relative
                                ++id_amb;
                                continue;
                            }
                            if (got != cr.id) {
                                ++id_bad;
                                std::printf("  [mtg sample] V=%u T=%.1f cap=%.0f R=%u row %u: id %d, CPU CDF %d (margin %.2e)\n",
                                            V, T, cap, R, r, got, cr.id, cr.margin);
                            }
                        }
                    }
                }
            }
        }
        report(q_bad == 0, "MTG q vs FP64 softmax: %zu/%zu rows within tol (worst max|dq| %.3e at softcap 0, <= 1e-6), "
                           "worst |sum - 1| %.3e, max |q_mtg - q_1TG| %.3e", q_rows - q_bad, q_rows, worst_dq, worst_sum,
               worst_leg);
        report(special_bad == 0, "MTG NaN / +-inf logits -> q = 0, dead rows all-zero q, no negative / non-finite q (%zu)",
               special_bad);
        report(id_bad == 0, "MTG ids == CPU FP64 CDF inversion of the stored q at the 48-bit Philox u: %zu/%zu live rows "
                            "(%zu within 1e-8 of an edge skipped)", id_rows - id_bad - id_amb, id_rows - id_amb, id_amb);
        report(dead_bad == 0, "MTG dead rows: two +inf -> lowest +inf id, all NaN / all -inf -> -1 (== 1-TG at softcap 0)");
        report(det_bad == 0, "MTG sample_and_probs deterministic (repeat ids + q bit-identical)");
    }

    // (b) Statistics of the draw: planted support on chunk edges / partial last chunk; flat row binned per chunk / offset.
    {
        auto draw_many = [&](const std::vector<float>& row, uint32_t V, float T, uint32_t frames, std::vector<int>* out) {
            const uint32_t R = 16, calls = 64;
            std::vector<float> lg(size_t(R) * V);
            for (uint32_t r = 0; r < R; ++r) std::memcpy(&lg[size_t(r) * V], row.data(), size_t(V) * 4);
            Buf bl = make_buf_from(lg), bq = make_buf(size_t(R) * V * 4), bid = make_buf(size_t(R) * calls * 4);
            out->clear();
            for (uint32_t f = 0; f < frames; ++f) {
                const Status st = run_frame([&](MetalCommandStream& s) {
                    for (uint32_t c = 0; c < calls; ++c) {
                        if (c) bar(s);
                        SampleAndProbsArgs pa;
                        pa.logits = bl.view(); pa.q_probs = bq.view(); pa.ids = bid.at(uint64_t(c) * R * 4, R * 4);
                        pa.rows = R; pa.vocab = V; pa.seed = 0xD1CEULL; pa.pos0 = (f * calls + c) * R;
                        pa.temperature = T; pa.scratch = sc.at(0, SB);
                        TRY_ST(K().sample_and_probs(s, pa));
                    }
                    return Status::Ok();
                });
                if (!st.ok()) return st;
                out->insert(out->end(), bid.as<int>(), bid.as<int>() + size_t(R) * calls);
            }
            return Status::Ok();
        };
        for (uint32_t V : {248320u, 4133u}) {
            const uint32_t CS = (V + 63u) / 64u;
            std::vector<uint32_t> sup = {0u, CS - 1u, CS, 7u * CS + 5u, 31u * CS - 1u, 31u * CS, 40u * CS + 17u,
                                         63u * CS - 1u, 63u * CS, V - 2u, V - 1u, 13u * CS + 3u};
            std::sort(sup.begin(), sup.end());
            sup.erase(std::unique(sup.begin(), sup.end()), sup.end());
            const std::vector<double> wt = {3, 1, 4, 1.5, 5, 9, 2, 6, 0.25, 3.5, 8, 0.05};
            const float T = 0.8f;
            std::vector<float> row(V, -INFINITY);
            std::vector<double> p(sup.size());
            double z = 0.0;
            for (size_t k = 0; k < sup.size(); ++k) {
                row[sup[k]] = float(std::log(wt[k]) * double(T));
                z += (p[k] = std::exp(double(row[sup[k]]) / double(T)));
            }
            for (auto& v : p) v /= z;
            std::vector<int> ids;
            REQUIRE_OK(draw_many(row, V, T, 24, &ids));
            std::vector<double> cnt(sup.size(), 0.0);
            size_t off = 0;
            for (int id : ids) {
                const auto it = std::find(sup.begin(), sup.end(), uint32_t(id));
                if (id < 0 || it == sup.end()) { ++off; continue; }
                cnt[size_t(it - sup.begin())] += 1.0;
            }
            const double n = double(ids.size()), x2 = chi2(cnt, p, n);
            const double crit = sup.size() == 12 ? 31.26 : 29.59; // chi^2_{0.999}, 11 / 10 dof
            report(off == 0 && x2 < crit, "MTG planted V=%u (%zu tokens on chunk edges / last chunk, CS=%u): chi^2 = %.2f < "
                                          "%.2f, N = %.0f, %zu off-support draws", V, sup.size(), CS, x2, crit, n, off);
        }
        {
            const uint32_t V = 248320u, CS = (V + 63u) / 64u;
            std::vector<float> row(V, 0.0f); // uniform
            std::vector<int> ids;
            REQUIRE_OK(draw_many(row, V, 1.0f, 24, &ids));
            std::vector<double> byc(64, 0.0), byo(64, 0.0), p(64, 1.0 / 64.0);
            size_t bad = 0;
            for (int id : ids) {
                if (id < 0 || uint32_t(id) >= V) { ++bad; continue; }
                byc[size_t(uint32_t(id) / CS)] += 1.0;
                byo[size_t(uint64_t(uint32_t(id) % CS) * 64u / CS)] += 1.0;
            }
            const double n = double(ids.size()), xc = chi2(byc, p, n), xo = chi2(byo, p, n);
            report(bad == 0 && xc < 103.4 && xo < 103.4,
                   "MTG flat V=248320: per-chunk chi^2 = %.1f, within-chunk-offset chi^2 = %.1f (< 103.4, 63 dof), N = %.0f",
                   xc, xo, n);
        }
    }

    // (c) Mode B.
    auto run_mb = [&](MetalCommandStream& s, const Buf& bl, const Buf* bq, const Buf* bd, const Buf& bt, const Buf& bc,
                      uint32_t R, uint32_t V, uint32_t ns, uint64_t seed, uint32_t pos0, float T, float cap, bool mtg) {
        ModeBArgs a{bl.view(), bq ? bq->view() : BufferView{}, bd ? bd->view() : BufferView{}, bt.view(), bc.view(),
                    R, V, 0, 0, seed, pos0, T, cap, ns,
                    mtg ? sc.at(0, Qwen4Kernels::sample_scratch_bytes(R, ns)) : BufferView{}};
        return K().spec_verify_mode_b(s, a);
    };
    {
        struct Cfg {
            uint32_t V, R, ns;
            float T, cap;
        };
        std::vector<Cfg> cfgs = {{248320u, 1u, 1u, 0.7f, 0.0f},  {248320u, 4u, 3u, 1.0f, 0.0f},
                                 {248320u, 8u, 1u, 0.7f, 0.0f},  {248320u, 16u, 2u, 0.7f, 0.0f},
                                 {248320u, 4u, 1u, 0.7f, 30.0f}};
        for (uint32_t R : {1u, 2u, 4u, 8u, 16u})
            for (uint32_t ns : {1u, 3u})
                for (float T : {0.7f, 1.0f}) cfgs.push_back({4133u, R, ns, T, 0.0f});
        size_t seqs = 0, chain_bad = 0, chain_amb = 0, form_bad = 0, tok_bad = 0, det_bad = 0, rej_rows = 0, bonus_rows = 0;
        for (const Cfg& cf : cfgs) {
            const uint32_t V = cf.V, R = cf.R, ns = cf.ns, Kd = R - 1u;
            const float inv_temp = 1.0f / cf.T;
            std::vector<float> lg(size_t(ns) * R * V), qv(size_t(ns) * std::max(Kd, 1u) * V, 0.0f);
            std::vector<int> dr(size_t(ns) * std::max(Kd, 1u), 0);
            std::vector<std::vector<double>> pr(size_t(ns) * R);
            for (uint32_t b = 0; b < ns; ++b) {
                for (uint32_t r = 0; r < R; ++r) {
                    float* l = &lg[(size_t(b) * R + r) * V];
                    for (uint32_t i = 0; i < V; ++i) l[i] = 2.5f * nd(g_rng);
                    if ((b + r) % 5u == 2u) for (uint32_t i = 3u; i < V; i += 89u) l[i] = (i % 2u) ? NAN : -INFINITY;
                    pr[size_t(b) * R + r] = p6r_ref_probs(l, V, inv_temp, cf.cap);
                    if (r >= Kd) continue;
                    // Draft distribution: softmax of the target logits + noise (high but imperfect acceptance).
                    std::vector<float> ql(V);
                    for (uint32_t i = 0; i < V; ++i) ql[i] = std::isfinite(l[i]) ? l[i] + 0.6f * nd(g_rng) : -INFINITY;
                    const std::vector<double> qd = p6r_ref_probs(ql.data(), V, inv_temp, cf.cap);
                    float* qrow = &qv[(size_t(b) * Kd + r) * V];
                    for (uint32_t i = 0; i < V; ++i) qrow[i] = float(qd[i]);
                    std::discrete_distribution<int> dd(qd.begin(), qd.end());
                    dr[size_t(b) * Kd + r] = dd(g_rng);
                }
            }
            Buf bl = make_buf_from(lg), bq = make_buf_from(qv), bd = make_buf_from(dr);
            Buf t0 = make_buf(size_t(ns) * R * 4), c0 = make_buf(ns * 4), t1 = make_buf(size_t(ns) * R * 4),
                c1 = make_buf(ns * 4), t2 = make_buf(size_t(ns) * R * 4), c2 = make_buf(ns * 4);
            fill_sentinel(t0); fill_sentinel(t1); fill_sentinel(t2);
            const uint64_t seed = 0xB0B0ULL + R * 31u + ns + uint64_t(cf.T * 10.0f);
            const uint32_t pos0 = 4000u + R;
            const Buf* pq = Kd ? &bq : nullptr;
            const Buf* pd = Kd ? &bd : nullptr;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                TRY_ST(run_mb(s, bl, pq, pd, t0, c0, R, V, ns, seed, pos0, cf.T, cf.cap, false));
                TRY_ST(run_mb(s, bl, pq, pd, t1, c1, R, V, ns, seed, pos0, cf.T, cf.cap, true));
                bar(s);
                return run_mb(s, bl, pq, pd, t2, c2, R, V, ns, seed, pos0, cf.T, cf.cap, true);
            }));
            det_bad += !same_bytes(t1.as<int>(), t2.as<int>(), size_t(ns) * R * 4) ||
                       !same_bytes(c1.as<uint32_t>(), c2.as<uint32_t>(), ns * 4);
            for (uint32_t b = 0; b < ns; ++b) {
                ++seqs;
                const uint32_t n0 = c0.as<uint32_t>()[b], n1 = c1.as<uint32_t>()[b];
                const int* tk = t1.as<int>() + size_t(b) * R;
                if (n1 < 1u || n1 > R) { ++form_bad; continue; }
                const uint32_t rs = n1 - 1u;
                for (uint32_t i = 0; i < rs; ++i) form_bad += tk[i] != dr[size_t(b) * Kd + i];
                for (uint32_t i = n1; i < R; ++i) form_bad += tk[i] != -1;
                // Chain vs 1-TG: the first differing decision must be boundary-ambiguous (|u q - p| <= 1e-5 p).
                if (n0 != n1) {
                    const uint32_t r = std::min(n0, n1) - 1u;
                    const int d = dr[size_t(b) * Kd + r];
                    const auto x = philox_cpu({pos0 + r, b, 0u, 0x41434350u}, {uint32_t(seed), uint32_t(seed >> 32)})[0];
                    const double u = double(x >> 8) * std::ldexp(1.0, -24) + std::ldexp(1.0, -25);
                    const double p = pr[size_t(b) * R + r][size_t(d)], q = double(qv[(size_t(b) * Kd + r) * V + d]);
                    if (std::fabs(u * q - p) <= (cf.cap > 0.0f ? 1e-4 : 1e-5) * p) ++chain_amb;
                    else {
                        ++chain_bad;
                        std::printf("  [mtg mode b] V=%u R=%u ns=%u b=%u: count %u vs 1-TG %u\n", V, R, ns, b, n1, n0);
                    }
                }
                // tokens[r*]: FP64 CDF inversion of the residual (r* < K, p if the residual is empty) / p_K at the
                // MTG Philox u; the GPU token's interval must contain the target within 1e-6 of p's unit mass (FP32 p
                // rounding; 5e-5 with softcap 30, whose FP32 tanh is held to 2e-5 above).
                const std::vector<double>& p = pr[size_t(b) * R + rs];
                const bool res = rs < Kd;
                std::vector<double> w = mb_weights(p, res ? &qv[(size_t(b) * Kd + rs) * V] : nullptr, res);
                double tw = 0.0;
                for (double x : w) tw += x;
                if (!(tw > 0.0)) w = p;
                const CdfRef cr = cdf_ref(w, u48_cpu(pos0 + rs, b, res ? 1u : 2u, seed));
                const int got = tk[rs];
                (res ? rej_rows : bonus_rows) += 1;
                bool ok = got >= 0 && uint32_t(got) < V && cr.id >= 0;
                if (ok && got != cr.id) {
                    double lo = 0.0;
                    for (int i = 0; i < got; ++i) lo += w[size_t(i)];
                    const double hi = lo + w[size_t(got)], tol = cf.cap > 0.0f ? 5e-5 : 1e-6;
                    ok = w[size_t(got)] > -1e-7 && lo <= cr.t + tol && hi >= cr.t - tol;
                }
                if (!ok) {
                    ++tok_bad;
                    std::printf("  [mtg mode b] V=%u R=%u ns=%u b=%u r*=%u: token %d, FP64 CDF %d (margin %.2e)\n", V, R, ns,
                                b, rs, got, cr.id, cr.margin);
                }
            }
        }
        report(chain_bad == 0, "MTG Mode B accept chains == 1-TG kernel: %zu sequences (V 248320 / 4133, R 1..16, n_seq 1 / 3, "
                               "T 0.7 / 1.0, softcap 0 / 30), %zu mismatches, %zu boundary-ambiguous", seqs, chain_bad,
               chain_amb);
        report(form_bad == 0, "MTG Mode B well-formed: 1 <= count <= R, accepted prefix == drafts, tail == -1 (%zu)", form_bad);
        report(tok_bad == 0, "MTG residual (%zu) / bonus (%zu) tokens == FP64 CDF inversion at the 48-bit Philox u "
                             "(within 1e-6 of unit mass; %zu violations)", rej_rows, bonus_rows, tok_bad);
        report(det_bad == 0, "MTG Mode B deterministic (repeat tokens + counts bit-identical)");
    }
    // Forced r* (0 / mid / K-1 / K), dead rows, zero-residual fallback, n_seq = 6, V % 64 != 0.
    {
        const uint32_t V = 5001u, R = 8u, Kd = 7u, ns = 7u;
        const float T = 0.9f;
        const uint32_t want_rs[ns] = {0u, 3u, 6u, 7u, 0u, 2u, 1u};
        std::vector<float> lg(size_t(ns) * R * V), qv(size_t(ns) * Kd * V, 0.0f);
        std::vector<int> dr(size_t(ns) * Kd, 0);
        for (auto& v : lg) v = 2.0f * nd(g_rng);
        for (uint32_t b = 0; b < ns; ++b) {
            for (uint32_t r = 0; r < Kd; ++r) {
                float* l = &lg[(size_t(b) * R + r) * V];
                float* q = &qv[(size_t(b) * Kd + r) * V];
                if (r < want_rs[b]) { // p(d) >= q(d): always accepted
                    const int d = int((b * 977u + r * 131u) % V);
                    l[d] = 20.0f;
                    q[d] = 1e-6f;
                    dr[size_t(b) * Kd + r] = d;
                } else if (r == want_rs[b]) { // p(d) = 0 < q(d): always rejected
                    const int d = int((b * 577u + 11u) % V);
                    l[d] = -INFINITY;
                    q[d] = 0.5f;
                    dr[size_t(b) * Kd + r] = d;
                    if (b == 5u) { // zero residual: q >= p everywhere -> the p fallback
                        const std::vector<double> p = p6r_ref_probs(l, V, 1.0f / T, 0.0f);
                        for (uint32_t i = 0; i < V; ++i) q[i] = std::max(q[i], float(2.0 * p[i]) + 1e-12f);
                    }
                }
            }
        }
        // Seq 4: r* = 0 on an all -inf target row -> token -1; seq 3 bonus row K carries two +inf -> lowest id.
        for (uint32_t i = 0; i < V; ++i) lg[(size_t(4) * R + 0) * V + i] = -INFINITY;
        lg[(size_t(3) * R + Kd) * V + 4321u] = INFINITY;
        lg[(size_t(3) * R + Kd) * V + 999u] = INFINITY;
        // Seq 6: r* = 1 on a target row with +inf logits and q(d) == 0 (dead rows always reject) -> lowest +inf id.
        lg[(size_t(6) * R + 1) * V + 4567u] = INFINITY;
        lg[(size_t(6) * R + 1) * V + 123u] = INFINITY;
        qv[(size_t(6) * Kd + 1) * V + size_t(dr[size_t(6) * Kd + 1])] = 0.0f;
        Buf bl = make_buf_from(lg), bq = make_buf_from(qv), bd = make_buf_from(dr);
        Buf t0 = make_buf(size_t(ns) * R * 4), c0 = make_buf(ns * 4), t1 = make_buf(size_t(ns) * R * 4), c1 = make_buf(ns * 4);
        fill_sentinel(t1);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(run_mb(s, bl, &bq, &bd, t0, c0, R, V, ns, 0x1234ULL, 77u, T, 0.0f, false));
            return run_mb(s, bl, &bq, &bd, t1, c1, R, V, ns, 0x1234ULL, 77u, T, 0.0f, true);
        }));
        size_t bad = 0;
        for (uint32_t b = 0; b < ns; ++b) {
            const uint32_t n = c1.as<uint32_t>()[b];
            const int* tk = t1.as<int>() + size_t(b) * R;
            bad += n != want_rs[b] + 1u || c0.as<uint32_t>()[b] != n;
            for (uint32_t i = 0; i + 1u < n; ++i) bad += tk[i] != dr[size_t(b) * Kd + i];
            for (uint32_t i = n; i < R; ++i) bad += tk[i] != -1;
            const uint32_t rs = want_rs[b];
            const int tok = tk[rs];
            const float* l = &lg[(size_t(b) * R + rs) * V];
            if (b == 4u) bad += tok != -1;
            else if (b == 3u) bad += tok != 999;
            else if (b == 6u) bad += tok != 123;
            else {
                bad += tok < 0 || uint32_t(tok) >= V || !std::isfinite(l[tok]);
                if (b != 5u && rs < Kd) bad += tok == dr[size_t(b) * Kd + rs]; // residual excludes the rejected draft
            }
            if (bad) std::printf("  [mtg mode b forced] b=%u count %u (1-TG %u) want r*=%u token %d\n", b, n,
                                 c0.as<uint32_t>()[b], rs, tok);
        }
        report(bad == 0, "MTG Mode B forced r* = 0 / 3 / 6 / K / 0 / 2 / 1 (n_seq = 7, V = 5001): counts == 1-TG, prefix, "
                         "tail -1, all -inf r* row -> -1, +inf bonus row -> lowest +inf id, zero-residual -> p fallback, "
                         "dead row with q(d) = 0 rejects -> lowest +inf id");
    }
    // Statistics under an adversarial q (planted support on chunk edges, V = 248320): emitted ~ p, bonus ~ p_K,
    // acceptance == sum_d q min(1, p / q); second run with q = 2p (residual always empty -> the p fallback).
    for (int variant = 0; variant < 2; ++variant) {
        const uint32_t V = 248320u, CS = (V + 63u) / 64u, R = 2u, ns = 16u, calls = 125u, frames = 16u;
        const std::vector<uint32_t> sup = {0u, CS - 1u, CS, 20u * CS + 7u, 41u * CS - 1u, 41u * CS, 63u * CS, V - 1u};
        const std::vector<double> p = {0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02};
        std::vector<double> q = {0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.25, 0.30};
        if (variant == 1) q = p;
        const size_t S = sup.size();
        std::vector<float> row(V, -INFINITY), qrow(V, 0.0f);
        for (size_t k = 0; k < S; ++k) {
            row[sup[k]] = float(std::log(p[k]));
            qrow[sup[k]] = float(variant == 1 ? 2.0 * p[k] : q[k]);
        }
        std::vector<float> lg(size_t(ns) * R * V), qv(size_t(ns) * V);
        for (uint32_t b = 0; b < ns; ++b) {
            for (uint32_t r = 0; r < R; ++r) std::memcpy(&lg[(size_t(b) * R + r) * V], row.data(), size_t(V) * 4);
            std::memcpy(&qv[size_t(b) * V], qrow.data(), size_t(V) * 4);
        }
        std::discrete_distribution<int> qd(q.begin(), q.end());
        const uint32_t N = ns * calls * frames;
        std::vector<int> drafts(N);
        for (auto& d : drafts) d = int(sup[size_t(qd(g_rng))]);
        Buf bl = make_buf_from(lg), bq = make_buf_from(qv), bd = make_buf_from(drafts);
        Buf bt = make_buf(size_t(N) * R * 4), bc = make_buf(size_t(N) * 4);
        for (uint32_t f = 0; f < frames; ++f) {
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t c = 0; c < calls; ++c) {
                    if (c) bar(s);
                    const uint64_t j = uint64_t(f) * calls + c;
                    ModeBArgs a{bl.view(), bq.view(), bd.at(j * ns * 4, ns * 4), bt.at(j * ns * R * 4, ns * R * 4),
                                bc.at(j * ns * 4, ns * 4), R, V, 0, 0, 0xFACEULL + uint64_t(variant), uint32_t(j * R), 1.0f,
                                0.0f, ns, sc.at(0, Qwen4Kernels::sample_scratch_bytes(R, ns))};
                    TRY_ST(K().spec_verify_mode_b(s, a));
                }
                return Status::Ok();
            }));
        }
        auto idx = [&](int t) {
            const auto it = std::find(sup.begin(), sup.end(), uint32_t(t));
            return it == sup.end() ? -1 : int(it - sup.begin());
        };
        std::vector<double> cnt(S, 0.0), bonus(S, 0.0);
        size_t accepted = 0, bad = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t c = bc.as<uint32_t>()[i];
            const int k0 = idx(bt.as<int>()[size_t(i) * R]);
            if ((c != 1u && c != 2u) || k0 < 0) { ++bad; continue; }
            cnt[size_t(k0)] += 1.0;
            if (c == 2u) {
                ++accepted;
                const int kb = idx(bt.as<int>()[size_t(i) * R + 1]);
                bad += bt.as<int>()[size_t(i) * R] != drafts[i] || kb < 0;
                if (kb >= 0) bonus[size_t(kb)] += 1.0;
            } else {
                bad += bt.as<int>()[size_t(i) * R + 1] != -1;
            }
        }
        const double crit = 24.32; // chi^2_{0.999}, 7 dof
        const double x2 = chi2(cnt, p, N);
        double nb = 0.0;
        for (double v : bonus) nb += v;
        const double xb = chi2(bonus, p, nb);
        double acc_exp = 0.0;
        for (size_t k = 0; k < S; ++k) acc_exp += q[k] * std::min(1.0, p[k] / (variant == 1 ? 2.0 * q[k] : q[k]));
        const double sd = std::sqrt(N * acc_exp * (1.0 - acc_exp));
        report(bad == 0 && x2 < crit && xb < crit && std::fabs(double(accepted) - N * acc_exp) < 5.0 * sd,
               "MTG Mode B %s (V = 248320, support on chunk edges, N = %u): emitted chi^2 = %.2f, bonus chi^2 = %.2f "
               "(< %.2f), acceptance %.4f vs %.4f (+-5 sd), %zu malformed", variant == 0 ? "adversarial q" : "q = 2p (zero "
               "residual -> p)", N, x2, xb, crit, double(accepted) / N, acc_exp, bad);
    }
}


// Paired GPU ABBA at the 35B vocab: legacy 1-TG kernels (base: p6r_fast_sampler off) vs multi-TG (cand).
void test_p6r_fast_sampler_bench() {
    std::printf("\n== Wave 2 / Lane 2B ABBA: 1-TG vs multi-TG sample_and_probs / spec_verify_mode_b (V = 248320) ==\n");
    if (!K().sampler_mtg_ready() || !K().sample_and_probs_ready()) {
        report(false, "multi-TG / 1-TG sampler pipelines unavailable");
        return;
    }
    const uint32_t V = 248320u, RM = 8u;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> lg(size_t(RM) * V);
    for (auto& v : lg) v = 3.0f * nd(g_rng);
    // Draft distributions: softmax of the target logits + noise; drafts drawn from them (realistic acceptance).
    std::vector<float> qv(size_t(RM) * V);
    std::vector<int> dr(RM);
    for (uint32_t r = 0; r < RM; ++r) {
        std::vector<float> ql(V);
        for (uint32_t i = 0; i < V; ++i) ql[i] = lg[size_t(r) * V + i] + 0.5f * nd(g_rng);
        const std::vector<double> qd = p6r_ref_probs(ql.data(), V, 1.0f / 0.8f, 0.0f);
        for (uint32_t i = 0; i < V; ++i) qv[size_t(r) * V + i] = float(qd[i]);
        std::discrete_distribution<int> dd(qd.begin(), qd.end());
        dr[r] = dd(g_rng);
    }
    Buf bl = make_buf_from(lg), bq = make_buf_from(qv), bd = make_buf_from(dr), bid = make_buf(RM * 4),
        bqo = make_buf(size_t(RM) * V * 4), bt = make_buf(RM * 4), bc = make_buf(16), sc = make_buf(Qwen4Kernels::sample_scratch_bytes());
    const Qwen4KernelOpts on = fast_sampler_opts(true), off = fast_sampler_opts(false);
    char lbl[128];
    for (uint32_t R : {1u, 4u, 8u}) {
        std::snprintf(lbl, sizeof lbl, "P6R W2 sample_and_probs R=%u 1-TG vs MTG", R);
        abba_opts(lbl, double(R) * V * 8.0, 5, off, on, [&](MetalCommandStream& s) {
            SampleAndProbsArgs pa;
            pa.logits = bl.view(); pa.ids = bid.view(); pa.q_probs = bqo.view(); pa.rows = R; pa.vocab = V;
            pa.seed = 11ULL; pa.pos0 = 5u; pa.temperature = 0.8f; pa.scratch = sc.view();
            return K().sample_and_probs(s, pa);
        });
        const double sp_s = g_abba4.back().speedup;
        std::snprintf(lbl, sizeof lbl, "P6R W2 spec_verify_mode_b R=%u 1-TG vs MTG", R);
        abba_opts(lbl, double(R) * V * 4.0, 5, off, on, [&](MetalCommandStream& s) {
            ModeBArgs a{bl.view(), R > 1u ? bq.view() : BufferView{}, R > 1u ? bd.view() : BufferView{}, bt.view(), bc.view(),
                        R, V, 0, 0, 0xABCDULL, 9u, 0.8f, 0.0f, 1u, sc.view()};
            return K().spec_verify_mode_b(s, a);
        });
        const double sp_m = g_abba4.back().speedup;
        std::printf("  [P6R W2] R=%u: sample_and_probs %.2fx (target >= 10x: %s), spec_verify_mode_b %.2fx (target >= 8x: "
                    "%s), accepted %u/%u drafts\n", R, sp_s, sp_s >= 10.0 ? "MET" : "NOT MET", sp_m,
                    sp_m >= 8.0 ? "MET" : "NOT MET", bc.as<uint32_t>()[0] - 1u, R - 1u);
        report(sp_s > 1.0 && sp_m > 1.0, "P6R W2 R=%u: multi-TG faster than 1-TG (sample_and_probs %.2fx, Mode B %.2fx)", R,
               sp_s, sp_m);
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4 GEMV: small-N s4 / wide-N NR = 2 candidates / hc_act epilogue, R = 1..16, M4 vs M3 vs M2 (0-bit)
// ---------------------------------------------------------------------------------------------------------
void test_m4_gemv() {
    std::printf("\n== M4 BF16 GEMV: small-N R = 1 (4 simdgroups), NR = 2 candidate, hc_act epilogue (0-bit) ==\n");
    OptsGuard g4(m4_opts());
    const Qwen4KernelOpts o4 = m4_opts(), o3 = m3_opts(), o2 = m2_opts();
    struct Sh {
        uint32_t N, K;
        bool batch_api; // K % 8 != 0 -> bf16_gemv_batch (unaligned kernel)
    };
    const Sh shapes[] = {{1, 2048, false},   {4, 2048, false},    {32, 2048, false},  {256, 2048, false},
                         {512, 2048, false}, {640, 2048, false},  {1024, 2048, false}, {2048, 2048, false},
                         {8192, 2048, false}, {256, 8192, false}, {5, 520, false},    {1003, 1032, false},
                         {33, 7, true},      {1025, 517, true}};
    const uint32_t R = 16;
    const uint32_t rows_total = R * (R + 1) / 2; // RR = 1..16 regions
    for (const Sh& sh : shapes) {
        const uint32_t N = sh.N, Kd = sh.K;
        Buf bw = make_buf(size_t(N) * Kd * 2), bx = make_buf(size_t(R) * Kd * 2);
        fast_bf16(bw.as<uint16_t>(), size_t(N) * Kd, 1.7f / std::sqrt(float(Kd)));
        fast_bf16(bx.as<uint16_t>(), size_t(R) * Kd, 2.0f);
        auto gemv = [&](MetalCommandStream& s, const Bf16GemvArgs& a) {
            return sh.batch_api ? K().bf16_gemv_batch(s, a) : K().bf16_gemv(s, a);
        };
        // Variants: 0 BF16, 1 F32, 2 hc_act 1, 3 hc_act 2.
        auto set_variant = [](Bf16GemvArgs& a, int v) {
            a.out_f32 = v == 1;
            a.hc_act = v == 2 ? 1u : (v == 3 ? 2u : 0u);
            a.hc_count = 4;
        };
        auto vbytes = [](int v) { return v == 1 ? 4u : 2u; };
        // M2 1-row references for every row and variant.
        Buf ref[4];
        for (int v = 0; v < 4; ++v) ref[v] = make_buf(size_t(R) * N * vbytes(v));
        {
            OptsGuard g(o2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t r = 0; r < R; ++r)
                    for (int v = 0; v < 4; ++v) {
                        Bf16GemvArgs a;
                        a.x = bx.at(uint64_t(r) * Kd * 2, uint64_t(Kd) * 2); a.w = bw.view();
                        a.y = ref[v].at(uint64_t(r) * N * vbytes(v), uint64_t(N) * vbytes(v));
                        a.rows = 1; a.n = N; a.k = Kd;
                        set_variant(a, v);
                        TRY_ST(gemv(s, a));
                    }
                return Status::Ok();
            }));
        }
        // hc_act 1 / 2 == bf16_gemv (BF16) + qw4_hc_lowrank_act (the M3 hc_read stages 2 + 3).
        {
            Buf act1 = make_buf(size_t(R) * N * 2), act2 = make_buf(size_t(R) * 4 * 2), dmy = make_buf(size_t(R) * N * 2);
            fill_sentinel(act1);
            fill_sentinel(act2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                HcLowrankActArgs a{};
                a.d = ref[0].view(); a.a = act1.view(); a.rows = R; a.rank = N; a.hc_count = 4; a.has_inj = false;
                TRY_ST(K().hc_lowrank_act(s, a));
                if (N == 4) {
                    HcLowrankActArgs b{};
                    b.d = ref[0].view(); b.a = dmy.view(); b.inj_raw = ref[0].view(); b.inj = act2.view(); b.rows = R;
                    b.rank = N; b.hc_count = 4; b.has_inj = true;
                    TRY_ST(K().hc_lowrank_act(s, b));
                }
                return Status::Ok();
            }));
            bool ok = same_bytes(act1.as<uint16_t>(), ref[2].as<uint16_t>(), size_t(R) * N * 2);
            if (N == 4) ok = ok && same_bytes(act2.as<uint16_t>(), ref[3].as<uint16_t>(), size_t(R) * 4 * 2);
            report(ok, "[%u <- %u] bf16_gemv(hc_act = 1%s) == bf16_gemv + qw4_hc_lowrank_act (0-bit, 16 rows)", N, Kd,
                   N == 4 ? ", 2" : "");
        }
        // Auto dispatch R = 1..16 under M4 / M3 / M2 opts.
        size_t bad = 0, sent = 0;
        for (const Qwen4KernelOpts* o : {&o4, &o3, &o2}) {
            OptsGuard g(*o);
            Buf out[4];
            for (int v = 0; v < 4; ++v) {
                out[v] = make_buf(size_t(rows_total) * N * vbytes(v));
                fill_sentinel(out[v]);
            }
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                uint32_t base = 0;
                for (uint32_t RR = 1; RR <= R; ++RR) {
                    for (int v = 0; v < 4; ++v) {
                        Bf16GemvArgs a;
                        a.x = bx.at(0, uint64_t(RR) * Kd * 2); a.w = bw.view();
                        a.y = out[v].at(uint64_t(base) * N * vbytes(v), uint64_t(RR) * N * vbytes(v));
                        a.rows = RR; a.n = N; a.k = Kd;
                        set_variant(a, v);
                        TRY_ST(gemv(s, a));
                    }
                    base += RR;
                }
                return Status::Ok();
            }));
            uint32_t base = 0;
            for (uint32_t RR = 1; RR <= R; ++RR) {
                for (int v = 0; v < 4; ++v) {
                    const uint8_t* got = out[v].as<uint8_t>() + size_t(base) * N * vbytes(v);
                    bad += !same_bytes(got, ref[v].as<uint8_t>(), size_t(RR) * N * vbytes(v));
                }
                base += RR;
            }
            for (int v = 0; v < 4; ++v)
                sent += v == 1 ? count_sentinel_u32(out[v].as<uint32_t>(), size_t(rows_total) * N)
                               : count_sentinel_u16(out[v].as<uint16_t>(), size_t(rows_total) * N);
        }
        // Pinned M4 candidates (both regardless of the auto choice): every row as a 1-row dispatch.
        size_t pbad = 0;
        if (!sh.batch_api) {
            for (Kernel kk : {Kernel::Bf16GemvRfR1S4, Kernel::Bf16GemvRfR1N2, Kernel::Bf16GemvRfR1}) {
                Buf out[4];
                for (int v = 0; v < 4; ++v) {
                    out[v] = make_buf(size_t(R) * N * vbytes(v));
                    fill_sentinel(out[v]);
                }
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    for (int v = 0; v < 4; ++v) {
                        Bf16GemvArgs a;
                        a.x = bx.view(); a.w = bw.view(); a.y = out[v].view(); a.rows = R; a.n = N; a.k = Kd;
                        set_variant(a, v);
                        TRY_ST(K().bf16_gemv_pinned(s, a, kk));
                    }
                    return Status::Ok();
                }));
                for (int v = 0; v < 4; ++v)
                    pbad += !same_bytes(out[v].as<uint8_t>(), ref[v].as<uint8_t>(), size_t(R) * N * vbytes(v));
            }
        }
        report(bad == 0 && sent == 0 && pbad == 0,
               "[%u <- %u%s] M4 / M3 / M2 auto R = 1..16 x {BF16, F32, hc_act 1, hc_act 2} + pinned rf_r1_s4 / "
               "rf_r1n2 / rf_r1 == M2 1-row refs (0-bit; %zu bad, %zu sentinel, %zu pinned bad)",
               N, Kd, sh.batch_api ? ", batch API K % 8 tail" : "", bad, sent, pbad);
    }
    // hc_act argument validation.
    {
        Buf w = make_buf(64 * 64 * 2), x = make_buf(64 * 2), y = make_buf(64 * 4);
        auto st = [&](uint32_t act, bool f32, bool fuse, uint32_t hc) {
            return run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = x.view(); a.w = w.view(); a.y = y.view(); a.rows = 1; a.n = 64; a.k = 64;
                a.hc_act = act; a.out_f32 = f32; a.hc_fuse = fuse; a.hc_count = hc; a.hc_x = y.view(); a.hc_inj = y.view();
                return K().bf16_gemv(s, a);
            });
        };
        report(!st(3, false, false, 4).ok() && !st(1, true, false, 4).ok() && !st(2, false, false, 0).ok() &&
                   !st(1, false, false, 9).ok() && st(1, false, false, 4).ok(),
               "bf16_gemv rejects hc_act > 2, hc_act with F32 out, hc_count outside 1..8");
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4 fused HcRead: hc_read fused == unfused (M3 / M2), standalone hc_up_mix == bf16_gemv + hc_mix
// ---------------------------------------------------------------------------------------------------------
void test_m4_hc() {
    std::printf("\n== M4 fused HcRead (hc_act GEMV epilogue + qw4_hc_up_mix): 0-bit vs M3 / M2 5-dispatch HcRead ==\n");
    OptsGuard g4(m4_opts());
    const Qwen4KernelOpts o3 = m3_opts(), o2 = m2_opts();
    struct G {
        uint32_t D, hc, rank;
    };
    const G geos[] = {{2048, 4, 256}, {256, 4, 16}, {512, 4, 32}, {200, 4, 64}, {96, 3, 520}};
    const uint32_t RX = 20; // > 16: chunked hc_up_mix
    std::vector<uint32_t> rcounts;
    for (uint32_t r = 1; r <= 16; ++r) rcounts.push_back(r);
    rcounts.push_back(RX);
    for (const G& gg : geos) {
        const uint32_t D = gg.D, hc = gg.hc, rank = gg.rank, W = D * hc;
        HcWeights h = make_hc(D, hc, rank);
        auto X = rand_bf16(size_t(RX) * W, -2.0f, 2.0f);
        for (uint32_t r = 0; r < RX; ++r)
            for (uint32_t s = 0; s < hc; ++s)
                for (uint32_t c = 0; c < D; ++c)
                    X[size_t(r) * W + s * D + c] = f2bf(bf2f(X[size_t(r) * W + s * D + c]) * (0.5f + s));
        Buf bX = make_buf_from(X);
        for (bool inj : {false, true}) {
            HcScratch s3 = make_hc_scratch(RX, h), s2 = make_hc_scratch(RX, h);
            {
                OptsGuard g(o3);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().hc_read(s, hc_args(h, s3, bX.view(), RX, inj)); }));
            }
            {
                OptsGuard g(o2);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().hc_read(s, hc_args(h, s2, bX.view(), RX, inj)); }));
            }
            const bool m3m2 = same_bytes(s3.x_in.as<uint16_t>(), s2.x_in.as<uint16_t>(), size_t(RX) * D * 2) &&
                              same_bytes(s3.a.as<uint16_t>(), s2.a.as<uint16_t>(), size_t(RX) * rank * 2) &&
                              (!inj || same_bytes(s3.inj.as<uint16_t>(), s2.inj.as<uint16_t>(), size_t(RX) * hc * 2));
            size_t bad = 0, sent = 0, untouched = 0;
            for (uint32_t RR : rcounts) {
                HcScratch sf = make_hc_scratch(RR, h);
                fill_sentinel(sf.a);
                fill_sentinel(sf.d);
                fill_sentinel(sf.u);
                fill_sentinel(sf.inj_raw);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    return K().hc_read(s, hc_args(h, sf, bX.at(0, uint64_t(RR) * W * 2), RR, inj));
                }));
                sent += count_sentinel_u16(sf.x_in.as<uint16_t>(), size_t(RR) * D) +
                        count_sentinel_u16(sf.a.as<uint16_t>(), size_t(RR) * rank) +
                        (inj ? count_sentinel_u16(sf.inj.as<uint16_t>(), size_t(RR) * hc) : 0);
                bad += !same_bytes(sf.x_in.as<uint16_t>(), s3.x_in.as<uint16_t>(), size_t(RR) * D * 2);
                bad += !same_bytes(sf.a.as<uint16_t>(), s3.a.as<uint16_t>(), size_t(RR) * rank * 2);
                bad += !same_bytes(sf.normed.as<uint16_t>(), s3.normed.as<uint16_t>(), size_t(RR) * W * 2);
                if (inj) bad += !same_bytes(sf.inj.as<uint16_t>(), s3.inj.as<uint16_t>(), size_t(RR) * hc * 2);
                // Path-taken control: the fused path never writes d / u / inj_raw.
                untouched += (count_sentinel_u16(sf.d.as<uint16_t>(), size_t(RR) * rank) == size_t(RR) * rank) &&
                             (count_sentinel_u16(sf.u.as<uint16_t>(), size_t(RR) * W) == size_t(RR) * W) &&
                             (count_sentinel_u16(sf.inj_raw.as<uint16_t>(), size_t(RR) * hc) == size_t(RR) * hc);
            }
            report(m3m2 && bad == 0 && sent == 0 && untouched == rcounts.size(),
                   "D=%u hc=%u rank=%u %s: fused hc_read R/B = 1..16, 20 == unfused M3 (== M2) x_in, a, normed%s "
                   "(0-bit; %zu bad, %zu sentinel; fused path taken: d / u / inj_raw untouched in %zu/%zu)", D, hc,
                   rank, inj ? "HcRead" : "mixer", inj ? ", inj" : "", bad, sent, untouched, rcounts.size());
        }
        // Standalone hc_up_mix == bf16_gemv(w_up, a -> u) + hc_mix(N, u -> x_in), aligned + unaligned a.
        {
            Buf ba = make_buf(size_t(RX) * (rank + 8) * 2 + 16), bn = make_buf(size_t(RX) * W * 2);
            fast_bf16(ba.as<uint16_t>(), ba.bytes() / 2, 3.0f);
            fast_bf16(bn.as<uint16_t>(), size_t(RX) * W, 2.0f);
            Buf u = make_buf(size_t(RX) * W * 2), xr = make_buf(size_t(RX) * D * 2);
            size_t bad = 0;
            struct L {
                uint64_t off;
                uint32_t stride;
            };
            for (const L& l : {L{0, rank}, L{2, rank}, L{0, rank + 4}}) {
                const BufferView av = ba.at(l.off, uint64_t(RX) * l.stride * 2);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Bf16GemvArgs g;
                    g.x = av; g.w = h.b_up.view(); g.y = u.view(); g.rows = RX; g.n = W; g.k = rank; g.x_stride = l.stride;
                    TRY_ST(K().bf16_gemv_batch(s, g));
                    bar(s);
                    HcMixArgs m{};
                    m.normed = bn.view(); m.u = u.view(); m.x_in = xr.view(); m.rows = RX; m.d_model = D; m.hc_count = hc;
                    return K().hc_mix(s, m);
                }));
                for (uint32_t RR : rcounts) {
                    Buf xo = make_buf(size_t(RR) * D * 2);
                    fill_sentinel(xo);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        HcUpMixArgs m{};
                        m.a = ba.at(l.off, uint64_t(RR) * l.stride * 2); m.w_up = h.b_up.view(); m.normed = bn.view();
                        m.x_in = xo.view(); m.rows = RR; m.d_model = D; m.hc_count = hc; m.rank = rank;
                        m.a_stride = l.stride;
                        return K().hc_up_mix(s, m);
                    }));
                    bad += !same_bytes(xo.as<uint16_t>(), xr.as<uint16_t>(), size_t(RR) * D * 2);
                }
            }
            report(bad == 0,
                   "D=%u hc=%u rank=%u: hc_up_mix R = 1..16, 20 (aligned r1/r4/r8/r16, unaligned view, a_stride %% 8 != 0) "
                   "== bf16_gemv + hc_mix (0-bit; %zu bad)", D, hc, rank, bad);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4 MoE: zero-spill tile-of-4 gate/up + 2D-parallel down + combine vs M3 1D down_combine vs M2
// ---------------------------------------------------------------------------------------------------------

// Hand-crafted routing [16, k]: rows < mult all select the shared experts {5, 20} (random slots) plus distinct
// others; mult = 0 => every row selects the SAME 8 experts (multiplicity 16 for all of them), shuffled slots.
std::vector<int> moe_ids_mult(uint32_t E, uint32_t k, uint32_t R, uint32_t mult) {
    std::vector<int> ids(size_t(R) * k);
    auto pick = [&](std::vector<int>& row, const std::vector<int>& base) {
        row = base;
        while (row.size() < k) {
            const int e = int(fast_u64() % E);
            if (std::find(row.begin(), row.end(), e) == row.end() && e != 5 && e != 20) row.push_back(e);
        }
        for (size_t i = row.size(); i > 1; --i) std::swap(row[i - 1], row[size_t(fast_u64() % i)]);
    };
    std::vector<int> same;
    pick(same, {});
    for (uint32_t r = 0; r < R; ++r) {
        std::vector<int> row;
        if (mult == 0) {
            row = same;
            for (size_t i = row.size(); i > 1; --i) std::swap(row[i - 1], row[size_t(fast_u64() % i)]);
        } else {
            pick(row, r < mult ? std::vector<int>{5, 20} : std::vector<int>{});
        }
        std::copy(row.begin(), row.end(), ids.begin() + size_t(r) * k);
    }
    return ids;
}

struct MoeIo {
    Buf uid, ucnt, h, y, out, X;
};

MoeIo make_moe_io(uint32_t R, uint32_t k, uint32_t D, uint32_t I) {
    MoeIo io{make_buf(size_t(R) * k * 4), make_buf(16), make_buf(size_t(R) * k * I * 2), make_buf(size_t(R) * k * D * 2),
             make_buf(size_t(R) * D * 2), make_buf(size_t(R) * 4 * D * 2)};
    fill_sentinel(io.h);
    fill_sentinel(io.y);
    fill_sentinel(io.out);
    return io;
}

void test_m4_moe() {
    std::printf("\n== M4 FP8 MoE: zero-spill tile-of-4 gate/up + 2D-parallel down + combine (R / B = 1..16, 0-bit) ==\n");
    OptsGuard g4(m4_opts());
    const Qwen4KernelOpts o4 = m4_opts(), o3 = m3_opts(), o2 = m2_opts();
    const uint32_t E = 32, k = 8, D = 1024, I = 256, Is = 256, R = 16;
    MoeWeights m = make_moe_weights_fast(E, D, I, Is);
    const MoeExpertWeights ew{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                              m.b_sd.view(), E, D, I};
    Buf bx = make_buf(size_t(R) * D * 2), bw = make_buf(size_t(R) * k * 2), bs = make_buf(size_t(R) * D * 2);
    Buf bg = make_buf(size_t(R) * 2), binj = make_buf(size_t(R) * 4 * 2), X0 = make_buf(size_t(R) * 4 * D * 2);
    fast_bf16(bx.as<uint16_t>(), size_t(R) * D, 1.0f);
    fast_bf16(bs.as<uint16_t>(), size_t(R) * D, 0.5f);
    fast_bf16(bg.as<uint16_t>(), R, 3.0f);
    fast_bf16(X0.as<uint16_t>(), size_t(R) * 4 * D, 2.0f);
    for (uint32_t i = 0; i < R * k; ++i) bw.as<uint16_t>()[i] = f2bf(urand(0.02f, 0.5f));
    for (uint32_t i = 0; i < R * 4; ++i) binj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));

    // union -> gate_up -> (down -> combine | fused down_combine) over rows [r0, r0 + n) of the routing.
    auto pipe = [&](MetalCommandStream& s, const Buf& ids, MoeIo& io, uint32_t r0, uint32_t n, bool fused_dc, bool hf,
                    bool hcf) -> Status {
        const BufferView idv = ids.at(uint64_t(r0) * k * 4, uint64_t(n) * k * 4);
        const BufferView wv = bw.at(uint64_t(r0) * k * 2, uint64_t(n) * k * 2);
        const BufferView hv = io.h.at(uint64_t(r0) * k * I * 2, uint64_t(n) * k * I * 2);
        const BufferView yv = io.y.at(uint64_t(r0) * k * D * 2, uint64_t(n) * k * D * 2);
        const BufferView uid = io.uid.at(uint64_t(r0) * k * 4, uint64_t(n) * k * 4);
        const BufferView ucnt = io.ucnt.at(r0 >= 8 ? 4 : 0, 4);
        MoeUnionArgs ua{idv, uid, ucnt, n, k, E};
        TRY_ST(K().moe_union(s, ua));
        bar(s);
        MoeGateUpArgs gu{};
        gu.x = bx.at(uint64_t(r0) * D * 2, uint64_t(n) * D * 2); gu.ids = idv; gu.union_ids = uid;
        gu.union_count = ucnt; gu.h = hv; gu.ew = ew; gu.rows = n; gu.top_k = k;
        TRY_ST(K().moe_gate_up(s, gu));
        bar(s);
        const BufferView outv = io.out.at(uint64_t(r0) * D * 2, uint64_t(n) * D * 2);
        const BufferView xv = io.X.at(uint64_t(r0) * 4 * D * 2, uint64_t(n) * 4 * D * 2);
        const BufferView injv = binj.at(uint64_t(r0) * 8, uint64_t(n) * 8);
        const BufferView sv = bs.at(uint64_t(r0) * D * 2, uint64_t(n) * D * 2);
        const BufferView gv = bg.at(uint64_t(r0) * 2, uint64_t(n) * 2);
        if (fused_dc) {
            MoeDownCombineArgs dc{};
            dc.h = hv; dc.ids = idv; dc.weights = wv; dc.union_ids = uid; dc.union_count = ucnt; dc.shared = sv;
            dc.shared_gate = gv; dc.out = outv; dc.hc_x = xv; dc.hc_inj = injv; dc.ew = ew; dc.rows = n; dc.top_k = k;
            dc.hf_bitwise = hf; dc.hc_fuse = hcf;
            return K().moe_down_combine(s, dc);
        }
        MoeDownArgs dn{};
        dn.h = hv; dn.ids = idv; dn.weights = wv; dn.union_ids = uid; dn.union_count = ucnt; dn.y = yv; dn.ew = ew;
        dn.rows = n; dn.top_k = k;
        TRY_ST(K().moe_down(s, dn));
        bar(s);
        MoeCombineArgs cb{};
        cb.y_experts = yv; cb.ids = idv; cb.shared = sv; cb.shared_gate = gv; cb.out = outv; cb.hc_x = xv;
        cb.hc_inj = injv; cb.rows = n; cb.top_k = k; cb.d_model = D; cb.hf_bitwise = hf; cb.hc_fuse = hcf;
        return K().moe_combine(s, cb);
    };
    struct Pat {
        const char* name;
        uint32_t mult;
    };
    const Pat pats[] = {{"shared experts x1", 1}, {"shared experts x2", 2}, {"shared experts x5 (4 + 1 tile)", 5},
                        {"shared experts x16 (4 tiles)", 16}, {"all 8 experts x16", 0}};
    for (const Pat& pt : pats) {
        Buf ids = make_buf_from(moe_ids_mult(E, k, R, pt.mult));
        size_t bad_h = 0, bad_y = 0, bad_out = 0, bad_x = 0, sent = 0;
        for (int variant = 0; variant < 4; ++variant) {
            const bool hf = (variant & 1) != 0, hcf = (variant & 2) != 0;
            for (uint32_t RR = 1; RR <= R; ++RR) {
                MoeIo a4 = make_moe_io(R, k, D, I), a3 = make_moe_io(R, k, D, I), a2 = make_moe_io(R, k, D, I);
                for (MoeIo* io : {&a4, &a3, &a2}) std::memcpy(io->X.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
                {
                    OptsGuard g(o4);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return pipe(s, ids, a4, 0, RR, false, hf, hcf); }));
                }
                {
                    OptsGuard g(o3);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return pipe(s, ids, a3, 0, RR, true, hf, hcf); }));
                }
                {
                    OptsGuard g(o2); // M2 kernels are rows <= 8: rows [0, 8) and [8, RR) as two blocks (rows-exact)
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        TRY_ST(pipe(s, ids, a2, 0, std::min(RR, 8u), false, hf, hcf));
                        return RR > 8 ? pipe(s, ids, a2, 8, RR - 8, false, hf, hcf) : Status::Ok();
                    }));
                }
                sent += count_sentinel_u16(a4.out.as<uint16_t>(), size_t(RR) * D) +
                        count_sentinel_u16(a4.h.as<uint16_t>(), size_t(RR) * k * I) +
                        count_sentinel_u16(a4.y.as<uint16_t>(), size_t(RR) * k * D);
                bad_h += !same_bytes(a4.h.as<uint16_t>(), a2.h.as<uint16_t>(), size_t(RR) * k * I * 2) ||
                         !same_bytes(a3.h.as<uint16_t>(), a2.h.as<uint16_t>(), size_t(RR) * k * I * 2);
                bad_y += !same_bytes(a4.y.as<uint16_t>(), a2.y.as<uint16_t>(), size_t(RR) * k * D * 2);
                bad_out += !same_bytes(a4.out.as<uint16_t>(), a3.out.as<uint16_t>(), size_t(RR) * D * 2) ||
                           !same_bytes(a4.out.as<uint16_t>(), a2.out.as<uint16_t>(), size_t(RR) * D * 2);
                if (hcf)
                    bad_x += !same_bytes(a4.X.as<uint16_t>(), a3.X.as<uint16_t>(), size_t(R) * 4 * D * 2) ||
                             !same_bytes(a4.X.as<uint16_t>(), a2.X.as<uint16_t>(), size_t(R) * 4 * D * 2);
            }
        }
        report(bad_h + bad_y + bad_out + bad_x + sent == 0,
               "%s: R/B = 1..16 x {canonical, hf_bitwise, hc_fuse, both}: M4 (t4 gate/up at R >= 5 + 2D down + combine) == M3 "
               "(rf gate/up + 1D down_combine) == M2 (h, y_experts, out, HC streams; 0-bit; %zu/%zu/%zu/%zu bad, %zu "
               "sentinel)", pt.name, bad_h, bad_y, bad_out, bad_x, sent);
    }
    // Full moe_layer (natural routing; plus 16 identical rows => every expert hit by all 16 rows).
    for (int dup = 0; dup < 2; ++dup) {
        Buf xin = make_buf(size_t(R) * D * 2);
        for (uint32_t r = 0; r < R; ++r)
            std::memcpy(xin.as<uint16_t>() + size_t(r) * D, bx.as<uint16_t>() + size_t(dup ? 0 : r) * D, size_t(D) * 2);
        size_t bad = 0, path = 0;
        for (int variant = 0; variant < 3; ++variant) {
            const bool hf = variant == 1, hcf = variant == 2;
            for (uint32_t RR = 1; RR <= R; ++RR) {
                MoeScratch s4 = make_moe_scratch(m, RR, k), s3 = make_moe_scratch(m, RR, k);
                Buf X4 = make_buf(X0.bytes()), X3 = make_buf(X0.bytes());
                std::memcpy(X4.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
                std::memcpy(X3.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
                auto layer = [&](MoeScratch& sc, Buf& X) {
                    return run_frame([&](MetalCommandStream& s) {
                        MoeLayerArgs a = moe_args(m, sc, xin.at(0, uint64_t(RR) * D * 2), RR, k);
                        a.hf_bitwise = hf;
                        if (hcf) {
                            a.hc_fuse = true; a.hc_x = X.view(); a.hc_inj = binj.view();
                        }
                        return K().moe_layer(s, a);
                    });
                };
                {
                    OptsGuard g(o4);
                    REQUIRE_OK(layer(s4, X4));
                }
                {
                    OptsGuard g(o3);
                    REQUIRE_OK(layer(s3, X3));
                }
                bad += !same_bytes(s4.out.as<uint16_t>(), s3.out.as<uint16_t>(), size_t(RR) * D * 2) ||
                       !same_bytes(s4.h.as<uint16_t>(), s3.h.as<uint16_t>(), size_t(RR) * k * I * 2) ||
                       count_sentinel_u16(s4.out.as<uint16_t>(), size_t(RR) * D) != 0 ||
                       (hcf && !same_bytes(X4.as<uint8_t>(), X3.as<uint8_t>(), X0.bytes()));
                // Path-taken control: M4 R >= 5 writes y_experts (2D down), M3 (fused 1D down_combine) never does.
                const size_t ny = size_t(RR) * k * D;
                const bool y4 = count_sentinel_u16(s4.y.as<uint16_t>(), ny) == 0;
                const bool y3 = count_sentinel_u16(s3.y.as<uint16_t>(), ny) == ny;
                const bool y4_none = count_sentinel_u16(s4.y.as<uint16_t>(), ny) == ny;
                path += (RR >= 5 ? y4 : y4_none) && y3;
            }
        }
        report(bad == 0 && path == size_t(3) * R,
               "moe_layer %s: M4 == M3 for R/B = 1..16 x {canonical, hf_bitwise, hc_fuse} (out, h, HC streams; 0-bit; "
               "%zu bad; 2D path taken iff R >= 5: %zu/%u)", dup ? "16 identical rows (every expert x16)" : "natural routing",
               bad, path, 3 * R);
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4 batched conv / KV append vs per-slot loops
// ---------------------------------------------------------------------------------------------------------
void test_m4_batch() {
    std::printf("\n== M4 batched gdn_conv / ple_conv / kv_append (B = 1..16 slots, rows = 1..4; 0-bit vs per-slot) ==\n");
    const uint32_t B = 16;
    for (uint32_t C : {8192u, 1000u}) {
        Buf w = make_buf(size_t(C) * 8);
        fast_bf16(w.as<uint16_t>(), size_t(C) * 4, 0.7f);
        size_t gbad = 0, gsent = 0, pbad = 0, psent = 0;
        for (uint32_t rows = 1; rows <= 4; ++rows) {
            const uint32_t xs = C + 8, ys = C + 16;
            // ---- GDN conv ----
            std::vector<Buf> mx(B), si(B), yr(B), sr(B), yb(B), sb(B);
            std::vector<Qw4GdnConvBatchSlot> gs(B);
            for (uint32_t b = 0; b < B; ++b) {
                mx[b] = make_buf(size_t(rows) * xs * 2); fast_bf16(mx[b].as<uint16_t>(), size_t(rows) * xs, 2.0f);
                si[b] = make_buf(size_t(3) * C * 2); fast_bf16(si[b].as<uint16_t>(), size_t(3) * C, 2.0f);
                yr[b] = make_buf(size_t(rows) * ys * 2); sr[b] = make_buf(size_t(3) * C * 2);
                yb[b] = make_buf(size_t(rows) * ys * 2); sb[b] = make_buf(size_t(3) * C * 2);
                gs[b] = {mx[b].view().gpu_addr, si[b].view().gpu_addr, yb[b].view().gpu_addr, sb[b].view().gpu_addr};
            }
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t b = 0; b < B; ++b) {
                    GdnConvArgs a{};
                    a.mixed = mx[b].view(); a.state_in = si[b].view(); a.w = w.view(); a.y = yr[b].view();
                    a.state_out = sr[b].view(); a.rows = rows; a.channels = C; a.x_stride = xs; a.y_stride = ys;
                    TRY_ST(K().gdn_conv(s, a));
                }
                return Status::Ok();
            }));
            Buf gsl = make_buf_from(gs);
            for (uint32_t nb = 1; nb <= B; ++nb) {
                for (uint32_t b = 0; b < nb; ++b) {
                    fill_sentinel(yb[b]);
                    fill_sentinel(sb[b]);
                }
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    GdnConvBatchArgs a{w.view(), gsl.view(), nb, rows, C, xs, ys};
                    return K().gdn_conv_batch(s, a);
                }));
                for (uint32_t b = 0; b < nb; ++b) {
                    for (uint32_t r = 0; r < rows; ++r) {
                        gbad += !same_bytes(yb[b].as<uint16_t>() + size_t(r) * ys, yr[b].as<uint16_t>() + size_t(r) * ys,
                                            size_t(C) * 2);
                        gsent += count_sentinel_u16(yb[b].as<uint16_t>() + size_t(r) * ys, C);
                    }
                    gbad += !same_bytes(sb[b].as<uint16_t>(), sr[b].as<uint16_t>(), size_t(3) * C * 2);
                }
            }
            // ---- PLE conv (in-place X) ----
            for (bool wp : {false, true}) {
                std::vector<Buf> gn(B), ri(B), gv(B), x0(B), xr(B), xb(B), ro_r(B), ro_b(B), pl_r(B), pl_b(B);
                std::vector<Qw4PleConvBatchSlot> ps(B);
                for (uint32_t b = 0; b < B; ++b) {
                    gn[b] = make_buf(size_t(rows) * xs * 2); fast_bf16(gn[b].as<uint16_t>(), size_t(rows) * xs, 2.0f);
                    ri[b] = make_buf(size_t(9) * C * 2); fast_bf16(ri[b].as<uint16_t>(), size_t(9) * C, 2.0f);
                    gv[b] = make_buf(size_t(rows) * C * 2); fast_bf16(gv[b].as<uint16_t>(), size_t(rows) * C, 1.0f);
                    x0[b] = make_buf(size_t(rows) * ys * 2); fast_bf16(x0[b].as<uint16_t>(), size_t(rows) * ys, 4.0f);
                    xr[b] = make_buf(x0[b].bytes()); xb[b] = make_buf(x0[b].bytes());
                    std::memcpy(xr[b].as<uint8_t>(), x0[b].as<uint8_t>(), x0[b].bytes());
                    ro_r[b] = make_buf(size_t(9) * C * 2); ro_b[b] = make_buf(size_t(9) * C * 2);
                    pl_r[b] = make_buf(size_t(rows) * C * 2); pl_b[b] = make_buf(size_t(rows) * C * 2);
                    ps[b] = {gn[b].view().gpu_addr, ri[b].view().gpu_addr, gv[b].view().gpu_addr, xb[b].view().gpu_addr,
                             ro_b[b].view().gpu_addr, wp ? pl_b[b].view().gpu_addr : 0ull};
                }
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    for (uint32_t b = 0; b < B; ++b) {
                        PleConvArgs a{};
                        a.gn = gn[b].view(); a.ring_in = ri[b].view(); a.w = w.view(); a.g = gv[b].view();
                        a.x = xr[b].view(); a.ple_out = pl_r[b].view(); a.ring_out = ro_r[b].view(); a.rows = rows;
                        a.channels = C; a.gn_stride = xs; a.g_stride = C; a.x_stride = ys; a.write_ple = wp;
                        TRY_ST(K().ple_conv(s, a));
                    }
                    return Status::Ok();
                }));
                Buf psl = make_buf_from(ps);
                for (uint32_t nb = 1; nb <= B; ++nb) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        std::memcpy(xb[b].as<uint8_t>(), x0[b].as<uint8_t>(), x0[b].bytes());
                        fill_sentinel(ro_b[b]);
                        fill_sentinel(pl_b[b]);
                    }
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        PleConvBatchArgs a{w.view(), psl.view(), nb, rows, C, xs, C, ys, wp, C};
                        return K().ple_conv_batch(s, a);
                    }));
                    for (uint32_t b = 0; b < nb; ++b) {
                        pbad += !same_bytes(xb[b].as<uint8_t>(), xr[b].as<uint8_t>(), x0[b].bytes());
                        pbad += !same_bytes(ro_b[b].as<uint8_t>(), ro_r[b].as<uint8_t>(), size_t(9) * C * 2);
                        if (wp) {
                            pbad += !same_bytes(pl_b[b].as<uint8_t>(), pl_r[b].as<uint8_t>(), size_t(rows) * C * 2);
                            psent += count_sentinel_u16(pl_b[b].as<uint16_t>(), size_t(rows) * C);
                        } else {
                            psent += size_t(rows) * C - count_sentinel_u16(pl_b[b].as<uint16_t>(), size_t(rows) * C);
                        }
                        psent += count_sentinel_u16(ro_b[b].as<uint16_t>(), size_t(9) * C);
                    }
                }
            }
        }
        report(gbad == 0 && gsent == 0,
               "C=%u: gdn_conv_batch B = 1..16 x rows 1..4 (strided x / y) == per-slot gdn_conv: y + state_out (0-bit; "
               "%zu bad, %zu sentinel)", C, gbad, gsent);
        report(pbad == 0 && psent == 0,
               "C=%u: ple_conv_batch B = 1..16 x rows 1..4 x write_ple {0, 1} == per-slot ple_conv: X (in place), "
               "ring_out, ple_out (0-bit; ple_out untouched when off; %zu bad, %zu sentinel)", C, pbad, psent);
    }
    // ---- KV append: distinct page tables, non-aligned pos0, per-slot rows ----
    {
        const uint32_t hk = 2, hd = 256, PT = 64, PPS = 13, P = B * PPS, wdt = hk * hd;
        const size_t pool_elems = size_t(P) * PT * wdt;
        std::vector<int> perm(P);
        std::iota(perm.begin(), perm.end(), 0);
        for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[size_t(fast_u64() % i)]);
        Buf kp0 = make_buf(pool_elems * 2), vp0 = make_buf(pool_elems * 2);
        fast_bf16(kp0.as<uint16_t>(), pool_elems, 1.0f);
        fast_bf16(vp0.as<uint16_t>(), pool_elems, 1.0f);
        Buf kpr = make_buf(kp0.bytes()), vpr = make_buf(vp0.bytes()), kpb = make_buf(kp0.bytes()), vpb = make_buf(vp0.bytes());
        size_t bad = 0;
        for (uint32_t rows = 1; rows <= 4; ++rows) {
            const uint32_t ks = wdt + 8, vs = wdt + 24;
            std::vector<Buf> kb(B), vb(B), pt(B);
            std::vector<Qw4KvAppendBatchSlot> sl(B);
            std::vector<uint32_t> pos(B), nr(B);
            for (uint32_t b = 0; b < B; ++b) {
                pos[b] = 61u + 37u * b + 3u * rows + (b % 3u) * 64u; // crosses page boundaries
                nr[b] = (b % 4u == 3u && rows > 1) ? rows - 1 : rows;
                kb[b] = make_buf(size_t(rows) * ks * 2); fast_bf16(kb[b].as<uint16_t>(), size_t(rows) * ks, 2.0f);
                vb[b] = make_buf(size_t(rows) * vs * 2); fast_bf16(vb[b].as<uint16_t>(), size_t(rows) * vs, 2.0f);
                pt[b] = make_buf_from(std::vector<int>(perm.begin() + b * PPS, perm.begin() + (b + 1) * PPS));
                sl[b] = {kb[b].view().gpu_addr, vb[b].view().gpu_addr, pt[b].view().gpu_addr, pos[b],
                         nr[b] == rows && (b % 2u) == 0 ? 0u : nr[b]};
            }
            Buf bsl = make_buf_from(sl);
            for (uint32_t nb = 1; nb <= B; ++nb) {
                for (const Buf* d : {&kpr, &kpb}) std::memcpy(d->as<uint8_t>(), kp0.as<uint8_t>(), kp0.bytes());
                for (const Buf* d : {&vpr, &vpb}) std::memcpy(d->as<uint8_t>(), vp0.as<uint8_t>(), vp0.bytes());
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        KvAppendArgs a{kb[b].view(), vb[b].view(), pt[b].view(), kpr.view(), vpr.view(), nr[b], pos[b],
                                       hk, hd, PT, ks, vs};
                        TRY_ST(K().kv_append(s, a));
                    }
                    bar(s);
                    KvAppendBatchArgs a{kpb.view(), vpb.view(), bsl.view(), nb, rows, hk, hd, PT, ks, vs};
                    return K().kv_append_batch(s, a);
                }));
                bad += !same_bytes(kpb.as<uint8_t>(), kpr.as<uint8_t>(), kp0.bytes()) ||
                       !same_bytes(vpb.as<uint8_t>(), vpr.as<uint8_t>(), vp0.bytes());
            }
        }
        report(bad == 0,
               "kv_append_batch B = 1..16 x rows 1..4 (distinct shuffled page tables, non-aligned pos0 crossing pages, "
               "per-slot rows, strided k / v) == per-slot kv_append: full K / V pools (0-bit; %zu bad)", bad);
    }
}

// ---------------------------------------------------------------------------------------------------------
// M4 rollback flags + register-pressure report
// ---------------------------------------------------------------------------------------------------------
void test_m4_rollback() {
    std::printf("\n== M4 rollback flags (DYNAMO_NO_QW4_M4_*) + pipeline register-pressure proxy ==\n");
    const char* names[3] = {"DYNAMO_NO_QW4_M4_SMALL_N", "DYNAMO_NO_QW4_M4_MOE_2D", "DYNAMO_NO_QW4_M4_HC_FUSE"};
    std::string saved[3];
    bool had[3];
    for (int i = 0; i < 3; ++i) {
        const char* v = std::getenv(names[i]);
        had[i] = v != nullptr;
        saved[i] = v ? v : "";
        unsetenv(names[i]);
    }
    bool ok = true;
    auto probe = [&](int which, const char* val, bool expect_on[3]) {
        if (which >= 0) setenv(names[which], val, 1);
        Qwen4Kernels kk;
        const Status st = kk.init(*g_gpu->dev);
        const Qwen4KernelOpts& o = kk.opts();
        const bool m3_on = o.roofline_gemv && o.roofline_moe && o.split_kv && o.parallel_qsa && o.head_screen;
        const bool got[3] = {o.m4_small_n, o.m4_moe_2d, o.m4_hc_fuse};
        ok = ok && st.ok() && m3_on && got[0] == expect_on[0] && got[1] == expect_on[1] && got[2] == expect_on[2];
        if (which >= 0) unsetenv(names[which]);
    };
    bool all_on[3] = {true, true, true};
    probe(-1, nullptr, all_on);
    for (int i = 0; i < 3; ++i) {
        bool e[3] = {true, true, true};
        e[i] = false;
        probe(i, "1", e);
        probe(i, "0", all_on); // "0" keeps the path on
    }
    for (int i = 0; i < 3; ++i)
        if (had[i]) setenv(names[i], saved[i].c_str(), 1);
    report(ok, "init(): each DYNAMO_NO_QW4_M4_{SMALL_N,MOE_2D,HC_FUSE}=1 clears exactly its switch (=0 / unset keep it), "
               "M3 switches untouched");
    const Qwen4KernelOpts o3 = m3_opts();
    report(!o3.m4_small_n && !o3.m4_moe_2d && !o3.m4_hc_fuse && o3.roofline_gemv && o3.roofline_moe,
           "m3_opts() (= every DYNAMO_NO_QW4_M4_*=1) keeps all M3 switches on and every M4 switch off");
    struct P {
        const char* what;
        Kernel k;
    };
    const P ps[] = {{"M3 qw4_moe_gate_up_rf_r8", Kernel::MoeGateUpRfR8},
                    {"M3 qw4_moe_gate_up_rf_r16", Kernel::MoeGateUpRfR16},
                    {"M4 qw4_moe_gate_up_rf_t4", Kernel::MoeGateUpRfT4},
                    {"M3 qw4_moe_down_combine_rf_r16", Kernel::MoeDownCombineRfR16},
                    {"M4 qw4_moe_down_rf", Kernel::MoeDownRf},
                    {"M4 qw4_hc_up_mix_r16", Kernel::HcUpMixR16},
                    {"M4 qw4_bf16_gemv_rf_r1_s4", Kernel::Bf16GemvRfR1S4}};
    bool fits = true;
    for (const P& p : ps) {
        const uint32_t mt = K().pipeline(p.k).max_threads_per_threadgroup;
        std::printf("  [INFO] %-34s maxTotalThreadsPerThreadgroup = %u\n", p.what, mt);
        if (std::strncmp(p.what, "M4", 2) == 0) fits = fits && mt >= 256;
    }
    report(fits, "every M4 pipeline admits its dispatch width (>= 256 threads / threadgroup)");
}

// ---------------------------------------------------------------------------------------------------------
// M4 paired ABBA at Qwen4-35B-A3B geometry (A = M4 candidate, B = M3 baseline)
// ---------------------------------------------------------------------------------------------------------
void test_m4_bench() {
    std::printf("\n== M4 paired ABBA benchmarks (A = M4 candidate, B = M3 baseline; GPU us / op, median of 8 paired "
                "cycles after a dropped warm-up cycle) ==\n");
    OptsGuard g4(m4_opts());
    const Qwen4KernelOpts o4 = m4_opts(), o3 = m3_opts();
    Qwen4KernelOpts o4_nofuse = o4;
    o4_nofuse.m4_hc_fuse = false;
    // ---- R = 1 GEMV variants (pinned) ----
    {
        struct G {
            const char* tag;
            uint32_t N, K;
            bool f32;
            Kernel base, cand;
        };
        const G gs[] = {
            {"s4 vs rf_r1 NR=4", 32, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"s4 vs rf_r1 NR=4", 256, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"s4 vs rf_r1 NR=4", 512, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"s4 vs rf_r1 NR=4", 640, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"s4 vs rf_r1 NR=4", 1024, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"s4 vs rf_r1 NR=4", 256, 8192, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1S4},
            {"NR=2 vs NR=4", 2048, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1N2},
            {"NR=2 vs NR=4", 2048, 4096, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1N2},
            {"NR=2 vs NR=4", 2048, 512, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1N2},
            {"NR=2 vs NR=4", 8192, 2048, false, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1N2},
            {"NR=2 vs NR=4", 248320, 2048, true, Kernel::Bf16GemvRfR1, Kernel::Bf16GemvRfR1N2},
        };
        for (const G& g : gs) {
            Buf bw = make_buf(size_t(g.N) * g.K * 2), bx = make_buf(size_t(g.K) * 2);
            fast_bf16(bw.as<uint16_t>(), size_t(g.N) * g.K, 0.03f);
            fast_bf16(bx.as<uint16_t>(), g.K, 1.0f);
            const uint32_t yb = g.f32 ? 4 : 2;
            Buf y = make_buf(size_t(g.N) * yb);
            auto enc = [&](Kernel kk) {
                return [&, kk](MetalCommandStream& s) {
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = y.view(); a.rows = 1; a.n = g.N; a.k = g.K; a.out_f32 = g.f32;
                    return K().bf16_gemv_pinned(s, a, kk);
                };
            };
            const double bytes = double(g.N) * g.K * 2 + g.K * 2 + double(g.N) * yb;
            char nm[128];
            std::snprintf(nm, sizeof nm, "GEMV R=1 [%u->%u]%s %s", g.K, g.N, g.f32 ? " F32" : "", g.tag);
            abba_pair(nm, bytes, std::clamp(int(4e8 / bytes), 3, 400), enc(g.base), enc(g.cand));
        }
    }
    // ---- MoE (E = 256, top-8, D = 2048, I = 512, shared I = 512) ----
    {
        const uint32_t E = 256, k = 8, D = 2048, I = 512, Is = 512, RB = 16;
        MoeWeights m = make_moe_weights_fast(E, D, I, Is);
        Buf bx = make_buf(size_t(RB) * D * 2), X0 = make_buf(size_t(RB) * 4 * D * 2), inj = make_buf(size_t(RB) * 8);
        fast_bf16(bx.as<uint16_t>(), size_t(RB) * D, 1.0f);
        fast_bf16(X0.as<uint16_t>(), size_t(RB) * 4 * D, 2.0f);
        for (uint32_t i = 0; i < RB * 4; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        const MoeExpertWeights ew{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                                  m.b_sd.view(), E, D, I};
        // R = 1 down + combine: NR = 1 (256 TGs) vs NR = 2 (128 TGs).
        {
            MoeScratch sc = make_moe_scratch(m, 1, k);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().moe_layer(s, moe_args(m, sc, bx.view(), 1, k)); }));
            auto enc = [&](Kernel kk) {
                return [&, kk](MetalCommandStream& s) {
                    MoeDownCombineArgs dc{};
                    dc.h = sc.h.view(); dc.ids = sc.ids.view(); dc.weights = sc.weights.view();
                    dc.union_ids = sc.union_ids.view(); dc.union_count = sc.union_count.view(); dc.shared = sc.sho.view();
                    dc.shared_gate = sc.shgate.view(); dc.out = sc.out.view(); dc.ew = ew; dc.rows = 1; dc.top_k = k;
                    return K().moe_down_combine_pinned(s, dc, kk);
                };
            };
            Buf o1 = make_buf(size_t(D) * 2), o2 = make_buf(size_t(D) * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                MoeDownCombineArgs dc{};
                dc.h = sc.h.view(); dc.ids = sc.ids.view(); dc.weights = sc.weights.view(); dc.union_ids = sc.union_ids.view();
                dc.union_count = sc.union_count.view(); dc.shared = sc.sho.view(); dc.shared_gate = sc.shgate.view();
                dc.ew = ew; dc.rows = 1; dc.top_k = k;
                dc.out = o1.view();
                TRY_ST(K().moe_down_combine_pinned(s, dc, Kernel::MoeDownCombineRfR1));
                dc.out = o2.view();
                return K().moe_down_combine_pinned(s, dc, Kernel::MoeDownCombineRfR1N1);
            }));
            report(same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), size_t(D) * 2) &&
                       same_bytes(o1.as<uint16_t>(), sc.out.as<uint16_t>(), size_t(D) * 2),
                   "MoE R=1 down_combine NR = 1 == NR = 2 == moe_layer out (0-bit)");
            abba_pair("MoE down+combine R=1 NR=1 (256 TG) vs NR=2 (128 TG)", 8.0 * I * D, 40,
                      enc(Kernel::MoeDownCombineRfR1), enc(Kernel::MoeDownCombineRfR1N1));
        }
        for (uint32_t rows : {2u, 4u, 5u, 6u, 8u, 12u, 16u}) {
            MoeScratch s4 = make_moe_scratch(m, rows, k), s3 = make_moe_scratch(m, rows, k);
            Buf X4 = make_buf(X0.bytes()), X3 = make_buf(X0.bytes());
            std::memcpy(X4.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
            std::memcpy(X3.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
            auto enc = [&](MoeScratch& sc, Buf& X) {
                return [&, rows](MetalCommandStream& s) {
                    MoeLayerArgs a = moe_args(m, sc, bx.view(), rows, k);
                    a.hc_fuse = true; a.hc_x = X.view(); a.hc_inj = inj.view();
                    return K().moe_layer(s, a);
                };
            };
            {
                OptsGuard g(o3);
                REQUIRE_OK(run_frame(enc(s3, X3)));
            }
            REQUIRE_OK(run_frame(enc(s4, X4)));
            const uint32_t U = s4.union_count.as<uint32_t>()[0];
            report(same_bytes(s4.out.as<uint16_t>(), s3.out.as<uint16_t>(), size_t(rows) * D * 2) &&
                       same_bytes(X4.as<uint8_t>(), X3.as<uint8_t>(), X0.bytes()),
                   "MoE layer B=%u (U=%u, hc_fuse): M4 out + HC streams == M3 (0-bit)", rows, U);
            const double bytes = double(U) * 3 * I * D + double(E) * D * 2 + 3.0 * Is * D * 2;
            char nm[128];
            std::snprintf(nm, sizeof nm, "MoE layer B=%u (U=%u) M4 t4+2D vs M3 1D", rows, U);
            abba_opts(nm, bytes, rows <= 4 ? 16 : 8, o3, o4, enc(s4, X4));
            // Stage attribution (same routing / union / h state as the layer above); rows <= 4 keep the M3 kernels.
            if (rows >= 5) {
                auto gate_up = [&](MetalCommandStream& s) {
                    MoeGateUpArgs gu{};
                    gu.x = bx.view(); gu.ids = s4.ids.view(); gu.union_ids = s4.union_ids.view();
                    gu.union_count = s4.union_count.view(); gu.h = s4.h.view(); gu.ew = ew; gu.rows = rows; gu.top_k = k;
                    return K().moe_gate_up(s, gu);
                };
                std::snprintf(nm, sizeof nm, "MoE gate_up B=%u t4 vs rf_r%u", rows, rows <= 4 ? 4u : rows <= 8 ? 8u : 16u);
                abba_opts(nm, double(U) * 2 * I * D, 10, o3, o4, gate_up);
                auto down = [&](MetalCommandStream& s) {
                    if (!K().opts().m4_moe_2d) {
                        MoeDownCombineArgs dc{};
                        dc.h = s4.h.view(); dc.ids = s4.ids.view(); dc.weights = s4.weights.view();
                        dc.union_ids = s4.union_ids.view(); dc.union_count = s4.union_count.view();
                        dc.shared = s4.sho.view(); dc.shared_gate = s4.shgate.view(); dc.out = s4.out.view(); dc.ew = ew;
                        dc.rows = rows; dc.top_k = k;
                        return K().moe_down_combine(s, dc);
                    }
                    MoeDownArgs dn{};
                    dn.h = s4.h.view(); dn.ids = s4.ids.view(); dn.weights = s4.weights.view();
                    dn.union_ids = s4.union_ids.view(); dn.union_count = s4.union_count.view(); dn.y = s4.y.view();
                    dn.ew = ew; dn.rows = rows; dn.top_k = k;
                    TRY_ST(K().moe_down(s, dn));
                    bar(s);
                    MoeCombineArgs cb{};
                    cb.y_experts = s4.y.view(); cb.ids = s4.ids.view(); cb.shared = s4.sho.view();
                    cb.shared_gate = s4.shgate.view(); cb.out = s4.out.view(); cb.rows = rows; cb.top_k = k; cb.d_model = D;
                    return K().moe_combine(s, cb);
                };
                std::snprintf(nm, sizeof nm, "MoE down B=%u 2D down+combine vs 1D", rows);
                abba_opts(nm, double(U) * I * D, 10, o3, o4, down);
            }
        }
    }
    // ---- HcRead (D = 2048, hc = 4, rank = 256) ----
    {
        const uint32_t D = 2048, hc = 4, rank = 256, RB = 16, W = D * hc;
        HcWeights h = make_hc(D, hc, rank);
        Buf bX = make_buf(size_t(RB) * W * 2);
        fast_bf16(bX.as<uint16_t>(), size_t(RB) * W, 2.0f);
        HcScratch sc = make_hc_scratch(RB, h);
        for (uint32_t rows : {1u, 4u, 8u, 16u}) {
            auto enc = [&, rows](MetalCommandStream& s) { return K().hc_read(s, hc_args(h, sc, bX.view(), rows, true)); };
            const double bytes = double(W) * rank * 2 * 2 + double(hc) * W * 2 + double(rows) * W * 2 * 3;
            char nm[128];
            std::snprintf(nm, sizeof nm, "hc_read R=%u fused (3 disp) vs unfused (5 disp)", rows);
            abba_opts(nm, bytes, 40, o4_nofuse, o4, enc);
            std::snprintf(nm, sizeof nm, "hc_read R=%u M4 (fused + s4) vs M3", rows);
            abba_opts(nm, bytes, 40, o3, o4, enc);
        }
    }
    // ---- batched conv / KV append vs per-slot loops (rows = 1 decode) ----
    {
        const uint32_t C = 8192, Bm = 16;
        Buf w = make_buf(size_t(C) * 8);
        fast_bf16(w.as<uint16_t>(), size_t(C) * 4, 0.7f);
        std::vector<Buf> mx(Bm), si(Bm), y(Bm), so(Bm), ri(Bm), ro(Bm), gv(Bm), xx(Bm);
        std::vector<Qw4GdnConvBatchSlot> gsl(Bm);
        std::vector<Qw4PleConvBatchSlot> psl(Bm);
        for (uint32_t b = 0; b < Bm; ++b) {
            mx[b] = make_buf(size_t(C) * 2); si[b] = make_buf(size_t(3) * C * 2); y[b] = make_buf(size_t(C) * 2);
            so[b] = make_buf(size_t(3) * C * 2); ri[b] = make_buf(size_t(9) * C * 2); ro[b] = make_buf(size_t(9) * C * 2);
            gv[b] = make_buf(size_t(C) * 2); xx[b] = make_buf(size_t(C) * 2);
            fast_bf16(mx[b].as<uint16_t>(), C, 1.0f);
            fast_bf16(xx[b].as<uint16_t>(), C, 1.0f);
            gsl[b] = {mx[b].view().gpu_addr, si[b].view().gpu_addr, y[b].view().gpu_addr, so[b].view().gpu_addr};
            psl[b] = {mx[b].view().gpu_addr, ri[b].view().gpu_addr, gv[b].view().gpu_addr, xx[b].view().gpu_addr,
                      ro[b].view().gpu_addr, 0ull};
        }
        Buf bgs = make_buf_from(gsl), bps = make_buf_from(psl);
        const uint32_t hk = 2, hd = 256, PT = 256, PPS = 4;
        Buf kp = make_buf(size_t(Bm) * PPS * PT * hk * hd * 2), vp = make_buf(kp.bytes());
        std::vector<Buf> kb(Bm), vb(Bm), pt(Bm);
        std::vector<Qw4KvAppendBatchSlot> ksl(Bm);
        for (uint32_t b = 0; b < Bm; ++b) {
            kb[b] = make_buf(size_t(hk) * hd * 2); vb[b] = make_buf(size_t(hk) * hd * 2);
            std::vector<int> t(PPS);
            for (uint32_t i = 0; i < PPS; ++i) t[i] = int(b * PPS + i);
            pt[b] = make_buf_from(t);
            ksl[b] = {kb[b].view().gpu_addr, vb[b].view().gpu_addr, pt[b].view().gpu_addr, 300u + 41u * b, 0u};
        }
        Buf bks = make_buf_from(ksl);
        for (uint32_t B : {4u, 8u, 16u}) {
            char nm[128];
            std::snprintf(nm, sizeof nm, "gdn_conv_batch B=%u vs %u x gdn_conv", B, B);
            abba_pair(nm, double(B) * C * 2 * 8, 100,
                      [&](MetalCommandStream& s) {
                          for (uint32_t b = 0; b < B; ++b) {
                              GdnConvArgs a{};
                              a.mixed = mx[b].view(); a.state_in = si[b].view(); a.w = w.view(); a.y = y[b].view();
                              a.state_out = so[b].view(); a.rows = 1; a.channels = C;
                              TRY_ST(K().gdn_conv(s, a));
                          }
                          return Status::Ok();
                      },
                      [&](MetalCommandStream& s) {
                          GdnConvBatchArgs a{w.view(), bgs.view(), B, 1, C, 0, 0};
                          return K().gdn_conv_batch(s, a);
                      });
            std::snprintf(nm, sizeof nm, "ple_conv_batch B=%u vs %u x ple_conv", B, B);
            abba_pair(nm, double(B) * C * 2 * 24, 100,
                      [&](MetalCommandStream& s) {
                          for (uint32_t b = 0; b < B; ++b) {
                              PleConvArgs a{};
                              a.gn = mx[b].view(); a.ring_in = ri[b].view(); a.w = w.view(); a.g = gv[b].view();
                              a.x = xx[b].view(); a.ring_out = ro[b].view(); a.rows = 1; a.channels = C;
                              TRY_ST(K().ple_conv(s, a));
                          }
                          return Status::Ok();
                      },
                      [&](MetalCommandStream& s) {
                          PleConvBatchArgs a{w.view(), bps.view(), B, 1, C, 0, 0, 0, false, 0};
                          return K().ple_conv_batch(s, a);
                      });
            std::snprintf(nm, sizeof nm, "kv_append_batch B=%u vs %u x kv_append", B, B);
            abba_pair(nm, double(B) * hk * hd * 2 * 4, 100,
                      [&](MetalCommandStream& s) {
                          for (uint32_t b = 0; b < B; ++b) {
                              KvAppendArgs a{kb[b].view(), vb[b].view(), pt[b].view(), kp.view(), vp.view(), 1,
                                             300u + 41u * b, hk, hd, PT, 0, 0};
                              TRY_ST(K().kv_append(s, a));
                          }
                          return Status::Ok();
                      },
                      [&](MetalCommandStream& s) {
                          KvAppendBatchArgs a{kp.view(), vp.view(), bks.view(), B, 1, hk, hd, PT, 0, 0};
                          return K().kv_append_batch(s, a);
                      });
        }
    }
}

// =========================================================================================================
// 10. M5 decode optimisation: 2D-grid GEMV, multi-row parallel QSA select, batched exact FP8 HeadScreen, Q4-g64
//     MTP draft head, 0-bit decode / MTP fusions. Every exact M5 path is memcmp-identical to the M4 path it
//     replaces (both sides pinned with OptsGuard so the DYNAMO_NO_QW4_M5_*=1 run still exercises both).
// =========================================================================================================

// ---------------------------------------------------------------------------------------------------------
// GEMV: rows > 16 as one 2D grid == M4 16-row host loop == M2
// ---------------------------------------------------------------------------------------------------------
struct GemvCase {
    uint32_t N, K;
    bool     f32, hc_fuse;
    uint32_t hc_act;
};

void test_m5_gemv() {
    std::printf("\n== M5 BF16 GEMV: rows > 16 in ONE 2D grid (tiny-N 1-simdgroup tiles, TGX candidate) == M4 loop (0-bit) ==\n");
    const Qwen4KernelOpts o4 = m4_opts(), o5 = m5_opts(), o2 = m2_opts();
    const GemvCase cases[] = {
        {640, 2048, false, false, 0},  // idx_qk
        {4, 8192, false, false, 2},    // hc.inject (fused hc_act 2), K = hc * D
        {1, 2048, false, false, 0},    // shared-expert scalar gate
        {256, 8192, false, false, 1},  // hc.down (fused hc_act 1)
        {2048, 512, false, true, 0},   // shared-expert down + fused HcWrite
        {777, 1000, true, false, 0},   // F32 out, odd N
        {300, 1003, false, false, 0},  // K % 8 != 0 -> unaligned 2D variant
        {32, 2048, false, false, 0},   // tiny-N boundary
        {33, 2048, false, false, 0},
    };
    for (const GemvCase& g : cases) {
        const bool aligned = (g.K % 8u) == 0;
        for (uint32_t rows : {17u, 31u, 48u, 64u}) {
            const uint32_t yb = g.f32 ? 4 : 2, hc = 4;
            Buf bx = make_buf(size_t(rows) * g.K * 2), bw = make_buf(size_t(g.N) * g.K * 2);
            fast_bf16(bx.as<uint16_t>(), size_t(rows) * g.K, 1.0f);
            fast_bf16(bw.as<uint16_t>(), size_t(g.N) * g.K, 0.05f);
            Buf inj = make_buf(size_t(rows) * hc * 2), X0 = make_buf(size_t(rows) * hc * g.N * 2);
            for (uint32_t i = 0; i < rows * hc; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
            fast_bf16(X0.as<uint16_t>(), size_t(rows) * hc * g.N, 2.0f);
            struct Out {
                Buf y, X;
            };
            auto run = [&](const Qwen4KernelOpts& o, bool batch_api, Kernel pinned) -> Out {
                Out out{make_buf(size_t(rows) * g.N * yb), make_buf(X0.bytes())};
                fill_sentinel(out.y);
                std::memcpy(out.X.as<uint8_t>(), X0.as<uint8_t>(), X0.bytes());
                OptsGuard og(o);
                const Status st = run_frame([&](MetalCommandStream& s) {
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = out.y.view(); a.rows = rows; a.n = g.N; a.k = g.K;
                    a.out_f32 = g.f32; a.hc_fuse = g.hc_fuse; a.hc_x = out.X.view(); a.hc_inj = inj.view();
                    a.hc_count = hc; a.hc_act = g.hc_act;
                    if (pinned != Kernel::Count) return K().bf16_gemv_pinned(s, a, pinned);
                    return batch_api ? K().bf16_gemv_batch(s, a) : K().bf16_gemv(s, a);
                });
                if (!st.ok()) report(false, "gemv run: %s", st.message.c_str());
                return out;
            };
            const size_t ybytes = size_t(rows) * g.N * yb;
            Out r4 = run(o4, true, Kernel::Count), r5 = run(o5, true, Kernel::Count);
            const size_t sent = g.f32 ? count_sentinel_u32(r5.y.as<uint32_t>(), ybytes / 4)
                                      : count_sentinel_u16(r5.y.as<uint16_t>(), ybytes / 2);
            bool ok = same_bytes(r4.y.as<uint8_t>(), r5.y.as<uint8_t>(), ybytes) &&
                      same_bytes(r4.X.as<uint8_t>(), r5.X.as<uint8_t>(), X0.bytes()) && sent == 0;
            bool m2ok = true;
            if (aligned) {
                Out r2 = run(o2, false, Kernel::Count);
                m2ok = same_bytes(r2.y.as<uint8_t>(), r5.y.as<uint8_t>(), ybytes) &&
                       same_bytes(r2.X.as<uint8_t>(), r5.X.as<uint8_t>(), X0.bytes());
            }
            // Pinned variants through the 2D grid (every tiling of the same rows is the same per-row arithmetic).
            size_t pin_bad = 0;
            if (aligned) {
                for (Kernel kk : {Kernel::Bf16GemvRfR16, Kernel::Bf16GemvRfR16S1, Kernel::Bf16GemvRfR4S1,
                                  Kernel::Bf16GemvRfR16Tgx, Kernel::Bf16GemvRfR8N1, Kernel::Bf16GemvRfR1S4}) {
                    Out rp = run(o5, true, kk);
                    pin_bad += !same_bytes(rp.y.as<uint8_t>(), r4.y.as<uint8_t>(), ybytes) ||
                               !same_bytes(rp.X.as<uint8_t>(), r4.X.as<uint8_t>(), X0.bytes());
                }
            } else {
                Out rp = run(o5, true, Kernel::Bf16GemvRfUa);
                pin_bad += !same_bytes(rp.y.as<uint8_t>(), r4.y.as<uint8_t>(), ybytes);
            }
            report(ok && m2ok && pin_bad == 0,
                   "[%u->%u]%s%s%s R=%u: M5 2D grid == M4 16-row loop%s (y%s), pinned 2D tilings %s (0-bit; %zu bad)",
                   g.K, g.N, g.f32 ? " F32" : "", g.hc_fuse ? " +HcWrite" : "",
                   g.hc_act == 1 ? " hc_act=1" : g.hc_act == 2 ? " hc_act=2" : "", rows, aligned ? " == M2" : "",
                   g.hc_fuse ? " + HC streams" : "",
                   aligned ? "r16/r16_s1/r4_s1/r16_tgx/r8n1/r1_s4" : "ua", pin_bad);
        }
    }
    // TGX at R = 8..16 (single tile) == the M4 R16 / R8 variants.
    {
        const uint32_t N = 1000, KD = 2048;
        Buf bx = make_buf(size_t(16) * KD * 2), bw = make_buf(size_t(N) * KD * 2);
        fast_bf16(bx.as<uint16_t>(), size_t(16) * KD, 1.0f);
        fast_bf16(bw.as<uint16_t>(), size_t(N) * KD, 0.05f);
        size_t bad = 0;
        for (uint32_t rows = 8; rows <= 16; ++rows) {
            Buf ya = make_buf(size_t(rows) * N * 4), yb2 = make_buf(size_t(rows) * N * 4);
            fill_sentinel(yb2);
            OptsGuard og(o5);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs a;
                a.x = bx.view(); a.w = bw.view(); a.rows = rows; a.n = N; a.k = KD; a.out_f32 = true;
                a.y = ya.view();
                TRY_ST(K().bf16_gemv_pinned(s, a, Kernel::Bf16GemvRfR16));
                a.y = yb2.view();
                return K().bf16_gemv_pinned(s, a, Kernel::Bf16GemvRfR16Tgx);
            }));
            bad += !same_bytes(ya.as<uint8_t>(), yb2.as<uint8_t>(), size_t(rows) * N * 4);
        }
        report(bad == 0, "qw4_bf16_gemv_rf_r16_tgx (threadgroup-staged x) == qw4_bf16_gemv_rf_r16 for R = 8..16, N = 1000 "
                         "(partial last threadgroup; 0-bit; %zu bad)", bad);
    }
}

// ---------------------------------------------------------------------------------------------------------
// QSA: multi-row parallel radix select (rows up to 64) == M2 qw4_qsa_topk == stable CPU top-512
// ---------------------------------------------------------------------------------------------------------
void test_m5_qsa() {
    std::printf("\n== M5 QSA: parallel exact top-512 for rows > 8 (direct 1-chunk dispatch / 8-row chunk+merge slices) ==\n");
    Qwen4KernelOpts m2q = m5_opts();
    m2q.parallel_qsa = false;
    struct C {
        uint32_t pos0, R;
    };
    const C cases[] = {{2040, 33}, {2030, 64}, {6000, 64}, {16300, 40}, {20000, 9},
                       {20000, 64}, {70001, 17}, {100000, 16}, {131000, 64}};
    for (const C& c : cases) {
        const uint32_t ng = (c.pos0 + c.R) / 4;
        const uint32_t nch = std::max(1u, (ng + kQsaChunkGroups - 1) / kQsaChunkGroups);
        Buf bp = make_buf_from(tie_pool(ng));
        Buf bq = make_buf_from(rand_bf16(size_t(c.R) * 4 * kQd, -0.5f, 1.0f));
        QsaRun r2, r5;
        {
            OptsGuard g(m2q);
            r2 = run_qsa(bq, bp, c.pos0, c.R);
        }
        {
            OptsGuard g(m5_opts());
            r5 = run_qsa(bq, bp, c.pos0, c.R);
        }
        if (r2.sel.empty() || r5.sel.empty()) return;
        size_t ex = 0, dense = 0;
        for (uint32_t r = 0; r < c.R; ++r) {
            const uint32_t cg = (c.pos0 + r + 1) / 4;
            dense += cg <= 512;
            auto ref = topk_ref(r5.scores.data() + size_t(r) * ng, cg, 512);
            ex += r5.cnt[r] != ref.size() || !same_bytes(r5.sel.data() + size_t(r) * 512, ref.data(), ref.size() * 4);
        }
        const bool same = same_bytes(r2.scores.data(), r5.scores.data(), r2.scores.size() * 4) &&
                          same_bytes(r2.cnt.data(), r5.cnt.data(), c.R * 4) &&
                          same_bytes(r2.sel.data(), r5.sel.data(), r2.sel.size() * 4);
        report(same && ex == 0,
               "R = %u, t = %u..%u (cg up to %u, %u chunk%s, %zu dense + %zu sparse rows, heavy ties): M5 selection == "
               "M2 qw4_qsa_topk (0-bit, sentinel-filled) == stable top-512 (%zu row diffs)", c.R, c.pos0,
               c.pos0 + c.R - 1, ng, nch,
               nch == 1 ? ", ONE direct dispatch"
                        : (c.R <= 16 ? "s, 8-row chunk+merge slices" : "s, R > 16: qw4_qsa_topk (slices lose)"),
               dense, size_t(c.R) - dense, ex);
        if ((c.pos0 == 20000 && c.R == 64) || (c.pos0 == 100000 && c.R == 16)) {
            size_t rb = 0;
            for (uint32_t r : {0u, 7u, 8u, 9u, 15u, 33u, 63u}) {
                if (r >= c.R) continue;
                OptsGuard g(m5_opts());
                QsaRun one = run_qsa(bq, bp, c.pos0 + r, 1, r);
                if (one.sel.empty()) return;
                rb += one.cnt[0] != r5.cnt[r] || !same_bytes(one.sel.data(), r5.sel.data() + size_t(r) * 512, 512 * 4);
            }
            report(rb == 0, "rows-exact: rows 0 / 7 / 8 / 9 / 15 / 33 / 63 (< R) of R = %u, t = %u == 1-row calls "
                   "(%zu diffs)", c.R, c.pos0, rb);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Fusions: rmsnorm_rope64, batched QSA compress / tail commit, multi-layer commit-replay
// ---------------------------------------------------------------------------------------------------------
void fill_gdn_tape(uint8_t* t, uint32_t rows, uint32_t trb, uint32_t hk, uint32_t hv) {
    const uint32_t conv = 2u * hk * 128u + hv * 128u;
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* row = t + size_t(r) * trb;
        fast_bf16(reinterpret_cast<uint16_t*>(row), size_t(hk) * 128, 1.0f);
        fast_bf16(reinterpret_cast<uint16_t*>(row + hk * 256u), size_t(hv) * 128, 1.0f);
        float* g = reinterpret_cast<float*>(row + hk * 256u + hv * 256u);
        float* b = g + hv;
        for (uint32_t j = 0; j < hv; ++j) {
            g[j] = -urand(0.01f, 0.6f);
            b[j] = urand(0.05f, 0.95f);
        }
        fast_bf16(reinterpret_cast<uint16_t*>(row + gdn_tape_mixed_off(hk, hv)), conv, 1.0f);
    }
}

void test_m5_fuse() {
    std::printf("\n== M5 0-bit fusions: rmsnorm_rope64, qsa_compress / tail_commit batch, multi-layer commit-replay ==\n");
    const Qwen4KernelOpts o4 = m4_opts(), o5 = m5_opts();
    auto inv = host_inv_freq();
    Buf binv = make_buf_from(inv);
    // ---- rmsnorm_rope64 ----
    {
        struct L {
            const char* what;
            uint32_t heads, hd, xseg, xrow, w_len;
            bool in_place, add_one;
        };
        const L ls[] = {
            {"q (interleaved q|gate, hd 256)", 16, 256, 512, 16 * 512, 0, false, true},
            {"k (contiguous hd 256, in place)", 2, 256, 0, 0, 0, true, true},
            {"indexer q (hd 128, row stride 640)", 4, 128, 0, 640, 0, false, true},
            {"plain w, per-head weights (hd 64)", 3, 64, 0, 0, 3 * 64, false, false},
        };
        for (const L& l : ls) {
            for (uint32_t rows : {1u, 3u, 8u, 17u, 64u}) {
                const uint32_t xss = l.xseg ? l.xseg : l.hd, xrs = l.xrow ? l.xrow : l.heads * xss;
                const uint32_t yrs = l.heads * l.hd, ps = rows + 5;
                const uint32_t wl = l.w_len ? l.w_len : l.hd;
                Buf x0 = make_buf(size_t(rows) * xrs * 2), w = make_buf_from(rand_bf16(wl, -0.4f, 0.4f));
                fast_bf16(x0.as<uint16_t>(), size_t(rows) * xrs, 3.0f);
                std::vector<int> pos(size_t(3) * ps, -1);
                for (uint32_t r = 0; r < rows; ++r) {
                    pos[r] = int(1000 + 3 * r);
                    pos[ps + r] = int(400 + r);
                    pos[2 * ps + r] = int(70000 - 7 * r);
                }
                Buf bpos = make_buf_from(pos);
                auto run = [&](const Qwen4KernelOpts& o) -> Buf {
                    Buf xi = make_buf(x0.bytes());
                    std::memcpy(xi.as<uint8_t>(), x0.as<uint8_t>(), x0.bytes());
                    Buf y = l.in_place ? Buf{} : make_buf(size_t(rows) * yrs * 2);
                    if (!l.in_place) fill_sentinel(y);
                    OptsGuard og(o);
                    const Status st = run_frame([&](MetalCommandStream& s) {
                        RmsNormRopeArgs a{};
                        a.x = xi.view(); a.w = w.view(); a.y = l.in_place ? xi.view() : y.view();
                        a.positions = bpos.view(); a.inv_freq = binv.view(); a.rows = rows; a.heads = l.heads;
                        a.head_dim = l.hd; a.x_row_stride = xrs; a.x_seg_stride = xss; a.w_len = wl;
                        a.add_one = l.add_one; a.pos_stride = ps;
                        if (l.in_place) {
                            a.y_row_stride = xrs; a.y_seg_stride = xss;
                        }
                        return K().rmsnorm_rope64(s, a);
                    });
                    if (!st.ok()) report(false, "rmsnorm_rope64: %s", st.message.c_str());
                    if (l.in_place) return xi;
                    return y;
                };
                Buf y4 = run(o4), y5 = run(o5);
                const size_t n = l.in_place ? size_t(rows) * xrs : size_t(rows) * yrs;
                report(same_bytes(y4.as<uint8_t>(), y5.as<uint8_t>(), n * 2) &&
                           count_sentinel_u16(y5.as<uint16_t>(), n) == 0,
                       "rmsnorm_rope64 %s, R = %u (T/H/W positions distinct per row, pos_stride %u): fused == "
                       "rmsnorm | rope64 (0-bit)", l.what, rows, ps);
            }
        }
    }
    // ---- qsa_compress_batch / qsa_tail_commit_batch ----
    {
        const uint32_t KS = 640, RM = 3;
        Buf wn = make_buf_from(rand_bf16(kQd, -0.3f, 0.3f));
        for (uint32_t B : {1u, 5u, 16u}) {
            std::vector<Buf> kr(B), t4(B), t5(B), p4(B), p5(B);
            std::vector<Qw4QsaBatchSlot> sl(B);
            std::vector<uint32_t> G(B), rows(B), pos0(B), poff(B);
            for (uint32_t b = 0; b < B; ++b) {
                pos0[b] = 37u * b * 4u + ((b + 1u) % 4u) + 4096u * (b % 3u); // slot 0: rows 1..3 complete group 0
                rows[b] = (b % 3u == 0) ? 0u : (b % 3u);
                poff[b] = (b % 5u == 4u) ? 1u : 0u;
                const uint32_t rr = rows[b] ? rows[b] : RM;
                G[b] = (pos0[b] + poff[b] + rr) / 4 + 1;
                kr[b] = make_buf(size_t(RM) * KS * 2);
                fast_bf16(kr[b].as<uint16_t>(), size_t(RM) * KS, 1.0f);
                t4[b] = make_buf(4 * kQd * 2);
                fast_bf16(t4[b].as<uint16_t>(), 4 * kQd, 1.0f);
                t5[b] = make_buf(4 * kQd * 2);
                std::memcpy(t5[b].as<uint8_t>(), t4[b].as<uint8_t>(), 4 * kQd * 2);
                p4[b] = make_buf(size_t(G[b]) * kQd * 2);
                p5[b] = make_buf(size_t(G[b]) * kQd * 2);
                fill_sentinel(p4[b]);
                fill_sentinel(p5[b]);
                sl[b] = {kr[b].view().gpu_addr + 512u, t5[b].view().gpu_addr, p5[b].view().gpu_addr, pos0[b], rows[b],
                         poff[b], 0u};
            }
            Buf bsl = make_buf_from(sl);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t rr = rows[b] ? rows[b] : RM;
                    QsaCompressArgs ca{kr[b].from(512), t4[b].view(), wn.view(), binv.view(), p4[b].view(), pos0[b], rr,
                                       KS, kRmsEps, poff[b]};
                    TRY_ST(K().qsa_compress(s, ca));
                }
                bar(s);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t rr = rows[b] ? rows[b] : RM;
                    QsaTailCommitArgs ta{kr[b].from(512), t4[b].view(), pos0[b], rr, KS, poff[b]};
                    TRY_ST(K().qsa_tail_commit(s, ta));
                }
                return Status::Ok();
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                QsaCompressBatchArgs ca{bsl.view(), wn.view(), binv.view(), B, RM, KS, kRmsEps};
                TRY_ST(K().qsa_compress_batch(s, ca));
                bar(s);
                QsaTailCommitBatchArgs ta{bsl.view(), B, RM, KS};
                return K().qsa_tail_commit_batch(s, ta);
            }));
            size_t bad = 0, written = 0;
            for (uint32_t b = 0; b < B; ++b) {
                bad += !same_bytes(p4[b].as<uint8_t>(), p5[b].as<uint8_t>(), size_t(G[b]) * kQd * 2) ||
                       !same_bytes(t4[b].as<uint8_t>(), t5[b].as<uint8_t>(), 4 * kQd * 2);
                written += size_t(G[b]) * kQd - count_sentinel_u16(p5[b].as<uint16_t>(), size_t(G[b]) * kQd);
            }
            report(bad == 0 && written > 0,
                   "qsa_compress_batch + qsa_tail_commit_batch B = %u (per-slot pos0 mod 4, rows 1..3, pos_offset 0/1, "
                   "k_stride 640) == per-slot qsa_compress + qsa_tail_commit: pools + tails (0-bit; %zu bad slots, %zu "
                   "pool elems written)", B, bad, written);
        }
    }
    // ---- multi-layer commit-replay (MTP commit frame 3 geometry) ----
    {
        const uint32_t Hv = 32, Hk = 16, C = 2 * Hk * 128 + Hv * 128, TR = 8, NL = 30, NF = 10, KS = 640;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint64_t tls = uint64_t(TR) * trb, sbytes = uint64_t(Hv) * 128 * 128 * 4, cs = uint64_t(3) * C * 2;
        Buf tape = make_buf(tls * NL);
        for (uint32_t l = 0; l < NL; ++l) fill_gdn_tape(tape.as<uint8_t>() + l * tls, TR, trb, Hk, Hv);
        Buf sin = make_buf(sbytes * NL), conv = make_buf(cs * NL);
        for (size_t i = 0; i < sbytes * NL / 4; ++i) sin.as<float>()[i] = float(int32_t(fast_u64() % 2001) - 1000) * 1e-4f;
        fast_bf16(conv.as<uint16_t>(), cs * NL / 2, 1.0f);
        Buf ikeep = make_buf(size_t(NF) * TR * KS * 2), tails0 = make_buf(size_t(NF) * 4 * kQd * 2);
        fast_bf16(ikeep.as<uint16_t>(), size_t(NF) * TR * KS, 1.0f);
        fast_bf16(tails0.as<uint16_t>(), size_t(NF) * 4 * kQd, 1.0f);
        for (uint32_t acc : {1u, 3u, 7u}) {
            struct Out {
                Buf so, co, tl;
            };
            auto run = [&](const Qwen4KernelOpts& o) -> Out {
                Out r{make_buf(sbytes * NL), make_buf(cs * NL), make_buf(tails0.bytes())};
                fill_sentinel(r.so);
                fill_sentinel(r.co);
                std::memcpy(r.tl.as<uint8_t>(), tails0.as<uint8_t>(), tails0.bytes());
                OptsGuard og(o);
                const Status st = run_frame([&](MetalCommandStream& s) {
                    GdnReplayAllArgs ra{};
                    ra.tape = tape.view(); ra.state_in = sin.view(); ra.state_out = r.so.view(); ra.layers = NL;
                    ra.tape_layer_stride = uint32_t(tls); ra.accepted = acc; ra.hv = Hv; ra.hk = Hk;
                    TRY_ST(K().gdn_replay_all(s, ra));
                    RingCommitAllArgs rc{};
                    rc.old_state = conv.view(); rc.rows = tape.view(); rc.new_state = r.co.view(); rc.layers = NL;
                    rc.rows_layer_stride = uint32_t(tls); rc.lags = 3; rc.channels = C; rc.accepted = acc;
                    rc.src_row_bytes = trb; rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
                    TRY_ST(K().ring_commit_all(s, rc));
                    QsaTailCommitAllArgs tc{};
                    tc.k_rows = ikeep.from(4 * 128 * 2); tc.tail = r.tl.view(); tc.layers = NF;
                    tc.k_layer_stride = TR * KS * 2; tc.pos0 = 4097; tc.accepted = acc; tc.k_stride = KS;
                    return K().qsa_tail_commit_all(s, tc);
                });
                if (!st.ok()) report(false, "commit-replay: %s", st.message.c_str());
                return r;
            };
            Out r4 = run(o4), r5 = run(o5);
            report(same_bytes(r4.so.as<uint8_t>(), r5.so.as<uint8_t>(), sbytes * NL) &&
                       same_bytes(r4.co.as<uint8_t>(), r5.co.as<uint8_t>(), cs * NL) &&
                       same_bytes(r4.tl.as<uint8_t>(), r5.tl.as<uint8_t>(), tails0.bytes()) &&
                       count_sentinel_u32(r5.so.as<uint32_t>(), sbytes * NL / 4) == 0,
                   "accepted = %u: gdn_replay_all (%u layers) + ring_commit_all (%u layers, tape mixed rows) + "
                   "qsa_tail_commit_all (%u layers, ikeep layout) == per-layer M4 calls (0-bit, 3 launches vs %u)",
                   acc, NL, NL, NF, 2 * NL + NF);
        }
        // PLE ring (lags 9, one layer) through ring_commit_all == ring_commit.
        {
            const uint32_t W = 8192, acc = 5;
            Buf old = make_buf(size_t(9) * W * 2), gn = make_buf(size_t(acc) * W * 2);
            fast_bf16(old.as<uint16_t>(), size_t(9) * W, 1.0f);
            fast_bf16(gn.as<uint16_t>(), size_t(acc) * W, 1.0f);
            Buf n4 = make_buf(old.bytes()), n5 = make_buf(old.bytes());
            fill_sentinel(n5);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                RingCommitArgs r{old.view(), gn.view(), n4.view(), 9, W, acc, W * 2, 0};
                TRY_ST(K().ring_commit(s, r));
                OptsGuard og(o5);
                RingCommitAllArgs ra{};
                ra.old_state = old.view(); ra.rows = gn.view(); ra.new_state = n5.view(); ra.layers = 1; ra.lags = 9;
                ra.channels = W; ra.accepted = acc; ra.src_row_bytes = W * 2;
                return K().ring_commit_all(s, ra);
            }));
            report(same_bytes(n4.as<uint8_t>(), n5.as<uint8_t>(), old.bytes()),
                   "ring_commit_all PLE ring (lags 9, accepted 5, one layer) == ring_commit (0-bit)");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// M5 rollback flags
// ---------------------------------------------------------------------------------------------------------
void test_m5_rollback() {
    std::printf("\n== M5 rollback flags (DYNAMO_NO_QW4_M5_*) ==\n");
    constexpr int NF = 5;
    const char* names[NF] = {"DYNAMO_NO_QW4_M5_GEMV_2D", "DYNAMO_NO_QW4_M5_BATCH_SCREEN", "DYNAMO_NO_QW4_M5_Q4_DRAFT",
                             "DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE", "DYNAMO_NO_QW4_M5_REPLAY_ALL"};
    std::string saved[NF];
    bool had[NF];
    for (int i = 0; i < NF; ++i) {
        const char* v = std::getenv(names[i]);
        had[i] = v != nullptr;
        saved[i] = v ? v : "";
        unsetenv(names[i]);
    }
    bool ok = true;
    auto probe = [&](int which, const char* val, const bool expect_on[NF]) {
        if (which >= 0) setenv(names[which], val, 1);
        Qwen4Kernels kk;
        const Status st = kk.init(*g_gpu->dev);
        const Qwen4KernelOpts& o = kk.opts();
        const bool older = o.roofline_gemv && o.roofline_moe && o.split_kv && o.parallel_qsa && o.head_screen &&
                           o.m4_small_n && o.m4_moe_2d && o.m4_hc_fuse;
        const bool got[NF] = {o.m5_gemv_2d, o.m5_batch_screen, o.m5_q4_draft, o.m5_fuse_norm_rope, o.m5_replay_all};
        bool match = true;
        for (int i = 0; i < NF; ++i) match = match && got[i] == expect_on[i];
        ok = ok && st.ok() && older && match;
        if (which >= 0) unsetenv(names[which]);
    };
    const bool all_on[NF] = {true, true, true, true, true};
    probe(-1, nullptr, all_on);
    for (int i = 0; i < NF; ++i) {
        bool e[NF] = {true, true, true, true, true};
        e[i] = false;
        probe(i, "1", e);
        probe(i, "0", all_on); // "0" keeps the path on
    }
    for (int i = 0; i < NF; ++i)
        if (had[i]) setenv(names[i], saved[i].c_str(), 1);
    report(ok, "init(): each DYNAMO_NO_QW4_M5_{GEMV_2D,BATCH_SCREEN,Q4_DRAFT,FUSE_NORM_ROPE,REPLAY_ALL}=1 clears exactly "
               "its switch (=0 / unset keep it), M3 / M4 switches untouched");
    const Qwen4KernelOpts o4 = m4_opts();
    report(!o4.m5_gemv_2d && !o4.m5_batch_screen && !o4.m5_q4_draft && !o4.m5_fuse_norm_rope && !o4.m5_replay_all &&
               o4.m4_small_n && o4.m4_moe_2d && o4.m4_hc_fuse,
           "m4_opts() (= every DYNAMO_NO_QW4_M5_*=1) keeps all M4 switches on and every M5 switch off");
    bool fits = true;
    for (Kernel k : {Kernel::Bf16GemvRfR16Tgx, Kernel::HeadScreenFp8BatchC4, Kernel::HeadScreenCollectBatch,
                     Kernel::HeadGatherBatch, Kernel::HeadArgmaxBatch, Kernel::HeadQ4ArgmaxStage1C4,
                     Kernel::HeadQ4ArgmaxStage2, Kernel::RmsNormRope64, Kernel::QsaCompressBatch, Kernel::GdnReplayAll,
                     Kernel::RingCommitAll}) {
        const uint32_t mt = K().pipeline(k).max_threads_per_threadgroup;
        const uint32_t need = (k == Kernel::HeadArgmaxBatch || k == Kernel::HeadQ4ArgmaxStage2) ? 1024u
                              : (k == Kernel::QsaCompressBatch || k == Kernel::GdnReplayAll) ? 128u : 256u;
        std::printf("  [INFO] %-34s maxTotalThreadsPerThreadgroup = %u (dispatch %u)\n",
                    kKernelNames[static_cast<size_t>(k)], mt, need);
        fits = fits && mt >= need;
    }
    report(fits, "every M5 pipeline admits its dispatch width");
}

// ---------------------------------------------------------------------------------------------------------
// Batched exact FP8 HeadScreen (R = 1..16)
// ---------------------------------------------------------------------------------------------------------
struct HeadBatchBufs {
    Buf hi, blk, cand, ccnt, list, hdr, ind, z, id, val, info;
};

HeadBatchBufs make_head_batch_bufs(uint32_t R, uint32_t V) {
    HeadBatchBufs b;
    b.hi = make_buf(size_t(R) * V * 4);
    b.blk = make_buf(size_t(R) * head_screen_blocks(V) * 4);
    b.cand = make_buf(size_t(R) * kHeadScreenChunks * kHeadScreenCap * 4);
    b.ccnt = make_buf(size_t(R) * kHeadScreenChunks * 4);
    b.list = make_buf(size_t(R) * kHeadScreenCap * 4);
    b.hdr = make_buf(size_t(R) * 16);
    b.ind = make_buf(16);
    b.z = make_buf(size_t(R) * V * 4);
    b.id = make_buf(size_t(R) * 4);
    b.val = make_buf(size_t(R) * 4);
    b.info = make_buf(size_t(R) * 8);
    return b;
}

HeadScreenBatchArgs head_batch_args(const HeadBatchBufs& b, const HeadBufs& h, const Buf& x, const Buf& w, uint32_t R,
                                    uint32_t V, uint32_t D, uint32_t xs, bool force) {
    HeadScreenBatchArgs a{};
    a.x = x.view(); a.w = w.view(); a.q = h.q.view(); a.scale = h.scale.view(); a.err = h.err.view();
    a.hi = b.hi.view(); a.blk = b.blk.view(); a.cand = b.cand.view(); a.ccnt = b.ccnt.view(); a.list = b.list.view();
    a.hdr = b.hdr.view(); a.indirect = b.ind.view(); a.z = b.z.view(); a.out_id = b.id.view(); a.out_val = b.val.view();
    a.out_info = b.info.view(); a.rows = R; a.vocab = V; a.d = D; a.x_stride = xs; a.force_fallback = force;
    return a;
}

// Full BF16 lm_head (FP32 logits, R rows, rows-exact) + qw4_argmax on the M4 path.
struct HeadRef {
    Buf z, id, val;
};

HeadRef head_ref(const Buf& bx, const Buf& bw, uint32_t R, uint32_t V, uint32_t D, uint32_t xs) {
    HeadRef r{make_buf(size_t(R) * V * 4), make_buf(size_t(R) * 4), make_buf(size_t(R) * 4)};
    OptsGuard g(m4_opts());
    const Status st = run_frame([&](MetalCommandStream& s) {
        Bf16GemvArgs a;
        a.x = bx.view(); a.w = bw.view(); a.y = r.z.view(); a.rows = R; a.n = V; a.k = D; a.x_stride = xs; a.y_stride = V;
        a.out_f32 = true;
        TRY_ST(K().bf16_gemv(s, a));
        bar(s);
        ArgmaxArgs am{r.z.view(), r.id.view(), r.val.view(), R, V, V};
        return K().argmax(s, am);
    });
    if (!st.ok()) report(false, "head_ref: %s", st.message.c_str());
    return r;
}

// One batched step vs the reference (id + logit bits per row, re-evaluated candidate logits == full logits), and
// the DYNAMO_NO_QW4_M5_BATCH_SCREEN=1 per-row path vs the reference. Returns the number of screened rows.
int head_batch_case(const char* name, const HeadBatchBufs& b, const HeadBufs& h, const Buf& bx, const Buf& bw,
                    uint32_t R, uint32_t V, uint32_t D, uint32_t xs, bool force, const HeadRef& ref) {
    auto run = [&](const Qwen4KernelOpts& o) {
        fill_sentinel(b.id);
        fill_sentinel(b.val);
        fill_sentinel(b.info);
        OptsGuard g(o);
        return run_frame([&](MetalCommandStream& s) {
            return K().head_screen_argmax_batch(s, head_batch_args(b, h, bx, bw, R, V, D, xs, force));
        });
    };
    Status st = run(m5_opts());
    if (!st.ok()) {
        report(false, "%s: %s", name, st.message.c_str());
        return 0;
    }
    size_t bad = 0, zbad = 0;
    int screened = 0;
    std::vector<uint32_t> info5 = download<uint32_t>(b.info, size_t(R) * 2);
    for (uint32_t r = 0; r < R; ++r) {
        bad += b.id.as<int>()[r] != ref.id.as<int>()[r] || std::memcmp(b.val.as<float>() + r, ref.val.as<float>() + r, 4);
        if (info5[2 * r] == 0) {
            ++screened;
            const uint32_t count = b.hdr.as<uint32_t>()[4 * r];
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = b.list.as<uint32_t>()[r * kHeadScreenCap + i];
                zbad += row >= V || std::memcmp(b.z.as<float>() + size_t(r) * V + i, ref.z.as<float>() + size_t(r) * V + row, 4);
            }
        }
    }
    Qwen4KernelOpts orb = m5_opts();
    orb.m5_batch_screen = false;
    st = run(orb);
    size_t rb_bad = 0, info_diff = 0;
    for (uint32_t r = 0; r < R && st.ok(); ++r) {
        rb_bad += b.id.as<int>()[r] != ref.id.as<int>()[r] || std::memcmp(b.val.as<float>() + r, ref.val.as<float>() + r, 4);
        info_diff += b.info.as<uint32_t>()[2 * r] != info5[2 * r];
    }
    const Status st_rb = st;
    st = run(m5_default_opts()); // production R routing (1-row screen / batched / BF16 lm_head)
    size_t rt_bad = 0;
    for (uint32_t r = 0; r < R && st.ok(); ++r) {
        rt_bad += b.id.as<int>()[r] != ref.id.as<int>()[r] || std::memcmp(b.val.as<float>() + r, ref.val.as<float>() + r, 4);
    }
    report(st_rb.ok() && st.ok() && bad == 0 && zbad == 0 && rb_bad == 0 && rt_bad == 0,
           "%s R = %u%s: batched id + logit bits == full lm_head + argmax for every row (%d / %u rows screened, rest "
           "exact fallback; re-evaluated z == full logits); per-row rollback and default routing == ref (%zu / %zu / "
           "%zu / %zu bad; screen-vs-fallback path differs from 1-row screens on %zu rows)", name, R,
           force ? " force_fallback" : "", screened, R, bad, zbad, rb_bad, rt_bad, info_diff);
    return screened;
}

void test_m5_head_batch() {
    std::printf("\n== M5 batched exact FP8 HeadScreen (R = 1..16, one FP8 weight pass): per-row id + logit bit-parity ==\n");
    struct Cfg {
        uint32_t V, D, xs;
        bool inf_row;
    };
    const Cfg cfgs[] = {{60000, 512, 512, true}, {60000, 1024, 1032, false}, {60000, 2048, 2048, false}};
    constexpr uint32_t NC = 9;
    const char* cname[NC] = {"planted", "exact tie", "near tie", "random", "NaN x", "+Inf x", "100-way tie > C_cap",
                             "last id", "margin 8"};
    int screened_total = 0;
    uint32_t rows_total = 0;
    for (const Cfg& c : cfgs) {
        std::printf("  -- V = %u, D = %u, x_stride = %u%s; row r of an R-row step uses case (r + R) %% %u --\n", c.V, c.D,
                    c.xs, c.inf_row ? ", +Inf weight row 17" : "", NC);
        for (uint32_t i = 0; i < NC; ++i) std::printf("     case %u: %s\n", i, cname[i]);
        Buf bw = make_buf(size_t(c.V) * c.D * 2);
        uint16_t* w = bw.as<uint16_t>();
        fast_bf16(w, size_t(c.V) * c.D, 0.05f);
        std::vector<std::vector<uint16_t>> xs(NC);
        for (auto& x : xs) x = rand_bf16(c.D, -1.0f, 1.0f);
        plant_row(w, 12345, c.D, xs[0], 12.0);
        plant_row(w, 500, c.D, xs[1], 12.0);
        std::memcpy(w + size_t(40000) * c.D, w + size_t(500) * c.D, size_t(c.D) * 2); // exact tie -> 500
        plant_row(w, 1000, c.D, xs[2], 12.0);
        plant_row(w, 50000, c.D, xs[2], 12.25);                                     // near tie, higher id wins
        plant_row(w, 9, c.D, xs[4], 12.0);
        xs[4][100] = 0x7FC0;                                                         // NaN activation
        plant_row(w, 77, c.D, xs[5], 12.0);
        xs[5][5] = 0x7F80;                                                           // +Inf activation
        plant_row(w, 20000, c.D, xs[6], 12.0);
        for (uint32_t i = 1; i < 100; ++i)
            std::memcpy(w + size_t(20000 + i) * c.D, w + size_t(20000) * c.D, size_t(c.D) * 2); // > 64 candidates
        plant_row(w, c.V - 1, c.D, xs[7], 12.0);
        plant_row(w, 31, c.D, xs[8], 8.0);
        if (c.inf_row) w[size_t(17) * c.D + 3] = 0x7F80;
        HeadBufs h = make_head_bufs(c.V, c.D);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQuantArgs a{bw.view(), h.q.view(), h.scale.view(), h.err.view(), c.V, c.D};
            return K().head_quantize_fp8(s, a);
        }));
        HeadBatchBufs b = make_head_batch_bufs(16, c.V);
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 8u, 16u}) {
            Buf bx = make_buf(size_t(R) * c.xs * 2);
            for (uint32_t r = 0; r < R; ++r)
                std::memcpy(bx.as<uint16_t>() + size_t(r) * c.xs, xs[(r + R) % NC].data(), size_t(c.D) * 2);
            HeadRef ref = head_ref(bx, bw, R, c.V, c.D, c.xs);
            char nm[64];
            std::snprintf(nm, sizeof nm, "D = %u", c.D);
            screened_total += head_batch_case(nm, b, h, bx, bw, R, c.V, c.D, c.xs, false, ref);
            rows_total += R;
            if (R == 5) head_batch_case(nm, b, h, bx, bw, R, c.V, c.D, c.xs, true, ref);
        }
    }
    report(screened_total >= int(rows_total / 4), "screen path actually taken (non-vacuous): %d / %u rows screened",
           screened_total, rows_total);

    // Qwen4 geometry: V = 248,320, D = 2048 parity + paired ABBA vs full BF16 lm_head + argmax and vs R 1-row screens.
    const uint32_t V = 248320, D = 2048;
    Buf bw = make_buf(size_t(V) * D * 2);
    uint16_t* w = bw.as<uint16_t>();
    fast_bf16(w, size_t(V) * D, 0.05f);
    std::vector<std::vector<uint16_t>> xs(16);
    for (auto& x : xs) x = rand_bf16(D, -1.0f, 1.0f);
    for (uint32_t r = 0; r < 16; ++r)
        if (r % 4 != 3) plant_row(w, 1000 + 15013 * r, D, xs[r], 12.0 - 0.25 * (r % 3)); // most rows: confident winners
    std::memcpy(w + size_t(247000) * D, w + size_t(1000) * D, size_t(D) * 2);           // exact tie for row 0 -> 1000
    HeadBufs h = make_head_bufs(V, D);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQuantArgs a{bw.view(), h.q.view(), h.scale.view(), h.err.view(), V, D};
        return K().head_quantize_fp8(s, a);
    }));
    HeadBatchBufs b = make_head_batch_bufs(16, V);
    Buf bx = make_buf(size_t(16) * D * 2);
    for (uint32_t r = 0; r < 16; ++r) std::memcpy(bx.as<uint16_t>() + size_t(r) * D, xs[r].data(), size_t(D) * 2);
    for (uint32_t R : {2u, 5u, 16u}) {
        HeadRef ref = head_ref(bx, bw, R, V, D, D);
        head_batch_case("V = 248320, D = 2048", b, h, bx, bw, R, V, D, D, false, ref);
    }
    Qwen4KernelOpts bf16o = m5_opts();
    bf16o.head_screen = false;
    Qwen4KernelOpts rowo = m5_opts();
    rowo.m5_batch_screen = false;
    for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 8u, 16u}) {
        auto enc = [&, R](MetalCommandStream& s) {
            return K().head_screen_argmax_batch(s, head_batch_args(b, h, bx, bw, R, V, D, D, false));
        };
        char nm[128];
        std::snprintf(nm, sizeof nm, "HeadScreen batch R=%u vs BF16 lm_head+argmax", R);
        abba_opts(nm, double(V) * D * 2, 4, bf16o, m5_opts(), enc);
        std::snprintf(nm, sizeof nm, "HeadScreen batch R=%u vs %u x 1-row screens", R, R);
        abba_opts(nm, double(V) * D, 4, rowo, m5_opts(), enc);
        std::snprintf(nm, sizeof nm, "HeadScreen default routing R=%u vs BF16 lm_head+argmax", R);
        abba_opts(nm, double(V) * D * 2, 4, bf16o, m5_default_opts(), enc);
    }
    // Informational: every row screens (only the 12 planted rows, repeated to 16 -> no fallback row at any R).
    // Separates the R cost of the batched screen from the cost of a fallback row (screen + full BF16 W pass).
    Buf bx2 = make_buf(size_t(16) * D * 2);
    {
        uint32_t k = 0;
        for (uint32_t r = 0; r < 16; ++r) {
            while (k % 16 % 4 == 3) ++k;
            std::memcpy(bx2.as<uint16_t>() + size_t(r) * D, xs[k % 16].data(), size_t(D) * 2);
            ++k;
        }
    }
    for (uint32_t R : {4u, 8u, 16u}) {
        HeadRef ref = head_ref(bx2, bw, R, V, D, D);
        head_batch_case("V = 248320, D = 2048, all rows planted", b, h, bx2, bw, R, V, D, D, false, ref);
        auto enc = [&, R](MetalCommandStream& s) {
            return K().head_screen_argmax_batch(s, head_batch_args(b, h, bx2, bw, R, V, D, D, false));
        };
        char nm[128];
        std::snprintf(nm, sizeof nm, "HeadScreen batch R=%u, all rows screened (info) vs BF16 lm_head+argmax", R);
        abba_opts(nm, double(V) * D * 2, 4, bf16o, m5_opts(), enc);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Q4-g64 MTP draft head
// ---------------------------------------------------------------------------------------------------------
void test_m5_q4() {
    std::printf("\n== M5 Q4-g64 MTP draft head (V = 248,320, D = 2048): sizing, quantizer, top-1 agreement, determinism ==\n");
    const uint32_t V = 248320, D = 2048, G = D / 64, NT = 64, NU = 64; // NU unplanted (informational) trials
    report(head_q4_bytes(V, D) == 254279680ull && head_q4_scale_bytes(V, D) == 15892480ull &&
               head_q4_total_bytes(V, D) == 270172160ull && uint64_t(V) * D == 508559360ull,
           "64-bit sizing: nibbles %llu B + F16 scales %llu B = %llu B (270.2 MB) for V * D = %llu elements",
           (unsigned long long)head_q4_bytes(V, D), (unsigned long long)head_q4_scale_bytes(V, D),
           (unsigned long long)head_q4_total_bytes(V, D), (unsigned long long)(uint64_t(V) * D));
    Buf bw = make_buf(size_t(V) * D * 2);
    uint16_t* w = bw.as<uint16_t>();
    fast_bf16(w, size_t(V) * D, 0.05f);
    // Trials 0..31: one spike (logit 12 vs bulk sigma ~0.75); trials 32..63: "realistic" planted top-5
    // (8.0, 7.0, 6.6, 6.3, 6.0: top-2 gap 1.0); ids distinct across trials.
    std::vector<std::vector<uint16_t>> xs(NT + NU);
    for (auto& x : xs) x = rand_bf16(D, -1.0f, 1.0f);
    auto pid = [](uint32_t t, uint32_t k) { return (t * 5u + k) * 761u + 3u; };
    const double tops[5] = {8.0, 7.0, 6.6, 6.3, 6.0};
    for (uint32_t t = 0; t < NT; ++t) {
        if (t < 32) {
            plant_row(w, pid(t, 0), D, xs[t], 12.0);
        } else {
            for (uint32_t k = 0; k < 5; ++k) plant_row(w, pid(t, k), D, xs[t], tops[k]);
        }
    }
    w[size_t(5) * D + 0] = 0x7FC0; // NaN weight: group (5, 0) -> scale 0 (row 5 logit NaN in the exact head)
    Buf q4a = make_buf(head_q4_bytes(V, D)), sca = make_buf(head_q4_scale_bytes(V, D));
    Buf q4b = make_buf(head_q4_bytes(V, D)), scb = make_buf(head_q4_scale_bytes(V, D));
    fill_sentinel(q4a);
    fill_sentinel(sca);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQ4QuantArgs a{bw.view(), q4a.view(), sca.view(), V, D};
        TRY_ST(K().head_quantize_q4_g64(s, a));
        HeadQ4QuantArgs b2{bw.view(), q4b.view(), scb.view(), V, D};
        return K().head_quantize_q4_g64(s, b2);
    }));
    report(same_bytes(q4a.as<uint8_t>(), q4b.as<uint8_t>(), head_q4_bytes(V, D)) &&
               same_bytes(sca.as<uint8_t>(), scb.as<uint8_t>(), head_q4_scale_bytes(V, D)),
           "quantizer deterministic (two runs byte-identical, %llu B)", (unsigned long long)head_q4_total_bytes(V, D));
    {
        size_t bad_scale = 0, bad_err = 0, bad_code = 0, groups = 0;
        for (uint32_t n = 0; n < V; n += 97) {
            for (uint32_t g = 0; g < G; ++g) {
                ++groups;
                const uint16_t* wr = w + size_t(n) * D + size_t(g) * 64;
                const uint8_t* qr = q4a.as<uint8_t>() + (size_t(n) * D + size_t(g) * 64) / 2;
                float amax = 0.0f;
                bool nf = false;
                for (uint32_t e = 0; e < 64; ++e) {
                    nf = nf || !std::isfinite(bf2f(wr[e]));
                    amax = std::max(amax, std::fabs(bf2f(wr[e])));
                }
                const _Float16 sh = static_cast<_Float16>(amax * (1.0f / 7.0f));
                const float s = nf || amax == 0.0f ? 0.0f : float(sh);
                uint16_t gbits;
                std::memcpy(&gbits, sca.as<uint8_t>() + (size_t(n) * G + g) * 2, 2);
                uint16_t cbits;
                const _Float16 sc_c = static_cast<_Float16>(s);
                std::memcpy(&cbits, &sc_c, 2);
                bad_scale += gbits != cbits;
                for (uint32_t e = 0; e < 64; ++e) {
                    const int q = int(int8_t(uint8_t(((qr[e / 2] >> (4 * (e % 2))) & 0xF) << 4)) >> 4);
                    bad_code += q < -7 || q > 7;
                    const double err = std::fabs(double(bf2f(wr[e])) - double(q) * s);
                    bad_err += !nf && err > 0.51 * s + std::fabs(double(amax) - 7.0 * s) + 1e-30;
                }
            }
        }
        uint16_t nan_scale;
        std::memcpy(&nan_scale, sca.as<uint8_t>() + size_t(5) * G * 2, 2);
        report(bad_scale == 0 && bad_err == 0 && bad_code == 0 && nan_scale == 0,
               "quantizer (%zu sampled groups): s = half(amax / 7), q in [-7, 7], |w - q s| <= s / 2 (+ clamp slack); "
               "non-finite group -> s = 0 (%zu / %zu / %zu bad)", groups, bad_scale, bad_code, bad_err);
    }
    // Exact reference ids (full BF16 lm_head + argmax, 16 rows at a time).
    std::vector<int> ref(NT + NU);
    {
        Buf bx = make_buf(size_t(16) * D * 2);
        for (uint32_t t0 = 0; t0 < NT + NU; t0 += 16) {
            for (uint32_t r = 0; r < 16; ++r)
                std::memcpy(bx.as<uint16_t>() + size_t(r) * D, xs[t0 + r].data(), size_t(D) * 2);
            HeadRef hr = head_ref(bx, bw, 16, V, D, D);
            for (uint32_t r = 0; r < 16; ++r) ref[t0 + r] = hr.id.as<int>()[r];
        }
    }
    const uint32_t nb = head_q4_blocks(V);
    Buf bv = make_buf(size_t(nb) * 4), bi = make_buf(size_t(nb) * 4), oid = make_buf(4), oval = make_buf(4);
    std::vector<Buf> bxs;
    for (auto& x : xs) bxs.push_back(make_buf_from(x));
    auto q4_enc = [&](uint32_t t) {
        return [&, t](MetalCommandStream& s) {
            HeadQ4ArgmaxArgs a{bxs[t].view(), q4a.view(), sca.view(), bv.view(), bi.view(), oid.view(), oval.view(), V, D};
            return K().head_q4_argmax(s, a);
        };
    };
    uint32_t agree_spike = 0, agree_real = 0, agree_rand = 0, planted_ok = 0;
    for (uint32_t t = 0; t < NT + NU; ++t) {
        fill_sentinel(oid);
        REQUIRE_OK(run_frame(q4_enc(t)));
        const int id = oid.as<int>()[0];
        const bool ag = id == ref[t];
        if (t < 32) {
            agree_spike += ag;
            planted_ok += ref[t] == int(pid(t, 0));
        } else if (t < NT) {
            agree_real += ag;
            planted_ok += ref[t] == int(pid(t, 0));
        } else {
            agree_rand += ag;
        }
    }
    report(planted_ok == NT, "fixtures: exact greedy token == planted top-1 in %u / %u trials", planted_ok, NT);
    report(agree_spike * 100 >= 95u * 32, "spike trials (logit 12 vs bulk ~N(0, 0.75)): Q4 top-1 == exact top-1 in %u / 32 "
                                          "(%.1f%%, need >= 95%%)", agree_spike, 100.0 * agree_spike / 32);
    report(agree_real * 100 >= 95u * 32,
           "realistic planted top-5 trials (8.0 / 7.0 / 6.6 / 6.3 / 6.0, top-2 gap 1.0): Q4 top-1 == exact in %u / 32 "
           "(%.1f%%, need >= 95%%)", agree_real, 100.0 * agree_real / 32);
    std::printf("  [INFO] unplanted random logits (top-2 gap ~0.1 at V = 248K, below Q4 noise): agreement %u / %u "
                "(%.1f%%; not gated: a draft head only proposes; the exact verify decides)\n", agree_rand, NU,
                100.0 * agree_rand / NU);
    // Determinism: three runs of trial 0 (+ trial 40) bit-identical (id, logit, block winners).
    {
        bool det = true;
        for (uint32_t t : {0u, 40u}) {
            std::vector<uint8_t> first;
            for (int rep = 0; rep < 3; ++rep) {
                fill_sentinel(bv);
                REQUIRE_OK(run_frame(q4_enc(t)));
                std::vector<uint8_t> cur(size_t(nb) * 8 + 8);
                std::memcpy(cur.data(), bv.as<uint8_t>(), size_t(nb) * 4);
                std::memcpy(cur.data() + size_t(nb) * 4, bi.as<uint8_t>(), size_t(nb) * 4);
                std::memcpy(cur.data() + size_t(nb) * 8, oid.as<uint8_t>(), 4);
                std::memcpy(cur.data() + size_t(nb) * 8 + 4, oval.as<uint8_t>(), 4);
                if (rep == 0) first = cur;
                det = det && cur == first;
            }
        }
        report(det, "determinism: 3 runs x 2 trials -> identical out_id / out_val bits and %u per-block winners", nb);
    }
    // Paired ABBA: Q4 draft head vs exact FP8 HeadScreen (both one greedy row).
    HeadBufs h = make_head_bufs(V, D);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQuantArgs a{bw.view(), h.q.view(), h.scale.view(), h.err.view(), V, D};
        return K().head_quantize_fp8(s, a);
    }));
    OptsGuard g5(m5_opts());
    abba_pair("MTP draft head: Q4-g64 argmax vs FP8 HeadScreen (R=1)", double(head_q4_total_bytes(V, D)), 8,
              [&](MetalCommandStream& s) { return K().head_screen_argmax(s, head_args(h, bxs[0].view(), bw, V, D, false)); },
              q4_enc(0));
    abba_pair("MTP draft head: Q4-g64 argmax vs BF16 lm_head+argmax (R=1)", double(head_q4_total_bytes(V, D)), 4,
              [&](MetalCommandStream& s) {
                  Qwen4KernelOpts o = m5_opts();
                  o.head_screen = false;
                  K().set_opts(o);
                  return K().head_screen_argmax(s, head_args(h, bxs[0].view(), bw, V, D, false));
              },
              [&](MetalCommandStream& s) {
                  K().set_opts(m5_opts());
                  return q4_enc(0)(s);
              });
}

// ---------------------------------------------------------------------------------------------------------
// P6b DFlash2 fast draft head (Q4-g64 plain8 quantize + multi-row Q4 GEMV + GPU exact top-16)
// ---------------------------------------------------------------------------------------------------------
void test_p6b_df_opt() {
    std::printf("\n== P6b DFlash2 fast draft head: GPU top-16 (NaN/Inf/-0/tie 0-bit) + plain8 Q4 quant & multi-row GEMV ==\n");
    const uint32_t V = 248320, D = 2048, G = D / 64, R = 7;
    const uint32_t nb = top16_blocks(V);

    // 1. GPU top-16 vs CPU reference (descending value, ascending id tie-break, NaN skipped, ±Inf / -0.0f preserved).
    Buf blog = make_buf(size_t(R) * V * 4), bval = make_buf(size_t(R) * nb * 16 * 4),
        bid = make_buf(size_t(R) * nb * 16 * 4), oval = make_buf(size_t(R) * 16 * 4),
        oid = make_buf(size_t(R) * 16 * 4);
    float* lp = blog.as<float>();
    uint64_t rng = 0x6B16ull;
    auto next_u = [&]() {
        rng += 0x9E3779B97F4A7C15ull;
        uint64_t x = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    for (size_t i = 0; i < size_t(R) * V; ++i) lp[i] = float(int(next_u() % 20001) - 10000) * 1e-3f;
    // Inject edge cases across rows and blocks: +Inf, -Inf, exact ties across blocks, -0.0f vs +0.0f, NaNs
    for (uint32_t r = 0; r < R; ++r) {
        float* row = lp + size_t(r) * V;
        row[17] = std::numeric_limits<float>::quiet_NaN();
        row[1024 * 3 + 5] = std::numeric_limits<float>::quiet_NaN();
        row[1024 * 7 + 9] = 15.25f;
        row[1024 * 11 + 2] = 15.25f;
        row[1024 * 120 + 88] = 15.25f;
        if (r == 2) {
            row[500] = std::numeric_limits<float>::infinity();
            row[V - 1] = -std::numeric_limits<float>::infinity();
        }
        if (r == 4) {
            for (uint32_t i = 0; i < 64; ++i) row[2048 + i] = -0.0f;
            row[2049] = 0.0f;
            for (uint32_t i = 0; i < V; ++i) {
                if (row[i] > 0.0f && i != 2049) row[i] = -1.0f;
            }
        }
    }
    for (uint32_t rows : {1u, 3u, 7u}) {
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            LogitsTop16Args ta{blog.view(), bval.view(), bid.view(), oval.view(), oid.view(), rows, V};
            return K().logits_top16(s, ta);
        }));
        bool bit0 = true;
        for (uint32_t r = 0; r < rows; ++r) {
            const float* row = lp + size_t(r) * V;
            struct Ref { float v; int32_t id; };
            std::vector<Ref> top;
            top.reserve(16);
            for (uint32_t i = 0; i < V; ++i) {
                const float v = row[i];
                if (v != v) continue;
                if (top.size() == 16 && !(v > top.back().v)) continue;
                top.push_back({v, int32_t(i)});
                size_t p = top.size() - 1;
                while (p > 0 && top[p].v > top[p - 1].v) {
                    std::swap(top[p], top[p - 1]);
                    --p;
                }
                if (top.size() > 16) top.pop_back();
            }
            for (uint32_t j = 0; j < 16; ++j) {
                const int32_t gid = oid.as<int32_t>()[size_t(r) * 16 + j];
                const float   gv  = oval.as<float>()[size_t(r) * 16 + j];
                bit0 = bit0 && gid == top[j].id && std::memcmp(&gv, &top[j].v, 4) == 0;
            }
        }
        report(bit0, "qw4_logits_top16 rows=%u V=%u (ties, NaN, +-Inf, +-0.0): vs CPU top16 %s",
               rows, V, bit0 ? "0-bit" : "MISMATCH");
    }

    // 2. FITQ plain8 Q4-g64 quantizer + multi-row (1..7) GEMV parity vs 1-row argmax & FP32 reference.
    Buf bu8 = make_buf(size_t(V) * D), bsrow = make_buf(size_t(V) * 2),
        q4 = make_buf(head_q4_bytes(V, D)), qsc = make_buf(head_q4_scale_bytes(V, D));
    uint8_t* u8p = bu8.as<uint8_t>();
    uint16_t* srp = bsrow.as<uint16_t>();
    const float unit = 1.25f;
    auto put_f16 = [&](uint32_t n, float v) {
        const _Float16 h = static_cast<_Float16>(v);
        std::memcpy(&srp[n], &h, 2);
    };
    for (size_t i = 0; i < size_t(V) * D; ++i) u8p[i] = uint8_t(128 + int(next_u() % 41) - 20);
    for (uint32_t n = 0; n < V; ++n) put_f16(n, (n % 2 == 0 ? 1.0f : -1.0f) * (0.002f + float(n % 17) * 0.0005f));
    srp[5] = 0x7E00; // NaN scale edge case
    // Plant strong spike on row 100 for x[0], row 200 for x[1], ..., row 700 for x[6]
    Buf bx = make_buf(size_t(R) * D * 2);
    for (uint32_t r = 0; r < R; ++r) {
        auto xv = rand_bf16(D, -1.0f, 1.0f);
        std::memcpy(bx.as<uint16_t>() + size_t(r) * D, xv.data(), size_t(D) * 2);
        const uint32_t target_id = (r + 1u) * 100u;
        put_f16(target_id, 0.05f);
        for (uint32_t d = 0; d < D; ++d) {
            u8p[size_t(target_id) * D + d] = (bf2f(xv[d]) >= 0.0f) ? 248 : 8;
        }
    }
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQ4Plain8QuantArgs qp{bu8.view(), bsrow.view(), q4.view(), qsc.view(), V, D, unit};
        return K().head_quantize_q4_g64_plain8(s, qp);
    }));
    // Check quantizer scales + dequant error on sampled rows.
    {
        size_t bad = 0;
        for (uint32_t n = 0; n < V; n += 401) {
            if (n == 5) continue;
            _Float16 sh_in;
            std::memcpy(&sh_in, &srp[n], 2);
            const float eff_s = unit * float(sh_in);
            for (uint32_t g = 0; g < G; ++g) {
                uint32_t amax_q = 0;
                for (uint32_t e = 0; e < 64; ++e) {
                    const int d = int(u8p[size_t(n) * D + g * 64 + e]) - 128;
                    amax_q = std::max(amax_q, uint32_t(d < 0 ? -d : d));
                }
                const _Float16 want_sc = static_cast<_Float16>(float(amax_q) * std::fabs(eff_s) * (1.0f / 7.0f));
                uint16_t wc = 0, gc = 0;
                std::memcpy(&wc, &want_sc, 2);
                std::memcpy(&gc, qsc.as<uint8_t>() + (size_t(n) * G + g) * 2, 2);
                if (wc != gc) ++bad;
            }
        }
        uint16_t nan_sc = 0xFFFF;
        std::memcpy(&nan_sc, qsc.as<uint8_t>() + size_t(5) * G * 2, 2);
        report(bad == 0 && nan_sc == 0, "plain8 Q4-g64 quantizer: sampled scale match (bad=%zu) & NaN s_row -> scale 0", bad);
    }
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQ4GemvArgs ga{bx.view(), q4.view(), qsc.view(), blog.view(), R, V, D};
        TRY_ST(K().head_q4_gemv(s, ga));
        bar(s);
        LogitsTop16Args ta{blog.view(), bval.view(), bid.view(), oval.view(), oid.view(), R, V};
        return K().logits_top16(s, ta);
    }));
    bool planted_hit = true;
    for (uint32_t r = 0; r < R; ++r) planted_hit = planted_hit && oid.as<int32_t>()[size_t(r) * 16] == int32_t((r + 1u) * 100u);
    // Also verify row 0 argmax == qw4_head_q4_argmax 0-bit
    Buf abv = make_buf(size_t(head_q4_blocks(V)) * 4), abi = make_buf(size_t(head_q4_blocks(V)) * 4),
        aoid = make_buf(4), aoval = make_buf(4);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        HeadQ4ArgmaxArgs aa{bx.view(), q4.view(), qsc.view(), abv.view(), abi.view(), aoid.view(), aoval.view(), V, D};
        return K().head_q4_argmax(s, aa);
    }));
    const bool r0_exact = aoid.as<int32_t>()[0] == oid.as<int32_t>()[0] &&
                          std::memcmp(aoval.as<float>(), oval.as<float>(), 4) == 0;
    report(planted_hit && r0_exact, "qw4_head_q4_gemv rows=%u V=%u D=%u: all planted spikes top-1 (%s) & row0 == head_q4_argmax (%s)",
           R, V, D, planted_hit ? "yes" : "NO", r0_exact ? "0-bit" : "DIFF");
}

// ---------------------------------------------------------------------------------------------------------
// M5 paired ABBA at Qwen4-35B-A3B geometry (A = M5 candidate, B = M4 baseline)
// ---------------------------------------------------------------------------------------------------------
void test_m5_bench() {
    std::printf("\n== M5 paired ABBA benchmarks (A = M5 candidate, B = M4 baseline; GPU us / op, median of 8 paired "
                "cycles after a dropped warm-up cycle) ==\n");
    OptsGuard g5(m5_opts());
    const Qwen4KernelOpts o4 = m4_opts(), o5 = m5_opts();
    struct S {
        uint32_t K, N;
    };
    // ---- rows > 16 GEMV: 2D grid vs M4 16-row loop ----
    const S shapes[] = {{2048, 8192}, {2048, 4096}, {4096, 2048}, {2048, 256}, {8192, 256}, {8192, 4}, {2048, 1}};
    for (const S& sh : shapes) {
        for (uint32_t rows : {32u, 64u}) {
            Buf bw = make_buf(size_t(sh.N) * sh.K * 2), bx = make_buf(size_t(rows) * sh.K * 2);
            Buf y = make_buf(size_t(rows) * sh.N * 2);
            fast_bf16(bw.as<uint16_t>(), size_t(sh.N) * sh.K, 0.03f);
            fast_bf16(bx.as<uint16_t>(), size_t(rows) * sh.K, 1.0f);
            auto mk = [&](Kernel pinned) {
                return [&, pinned](MetalCommandStream& s) {
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = y.view(); a.rows = rows; a.n = sh.N; a.k = sh.K;
                    if (pinned != Kernel::Count) return K().bf16_gemv_pinned(s, a, pinned);
                    return K().bf16_gemv(s, a);
                };
            };
            const double bytes = double(sh.N) * sh.K * 2 + double(rows) * (sh.K + sh.N) * 2;
            const int reps = std::clamp(int(4e8 / bytes), 3, 400);
            char nm[128];
            std::snprintf(nm, sizeof nm, "GEMV B=%u [%u->%u] 2D grid vs 16-row loop", rows, sh.K, sh.N);
            abba_opts(nm, bytes, reps, o4, o5, mk(Kernel::Count));
            if (sh.N > 32) {
                K().set_opts(o5);
                std::snprintf(nm, sizeof nm, "GEMV B=%u [%u->%u] 2D r16_tgx vs 2D r16", rows, sh.K, sh.N);
                abba_pair(nm, bytes, reps, mk(Kernel::Bf16GemvRfR16), mk(Kernel::Bf16GemvRfR16Tgx));
            } else {
                K().set_opts(o5);
                std::snprintf(nm, sizeof nm, "GEMV B=%u [%u->%u] 2D r4_s1 vs 2D r16_s1", rows, sh.K, sh.N);
                abba_pair(nm, bytes, reps, mk(Kernel::Bf16GemvRfR16S1), mk(Kernel::Bf16GemvRfR4S1));
                std::snprintf(nm, sizeof nm, "GEMV B=%u [%u->%u] 2D r16_s1 vs 2D r16 (8 SG)", rows, sh.K, sh.N);
                abba_pair(nm, bytes, reps, mk(Kernel::Bf16GemvRfR16), mk(Kernel::Bf16GemvRfR16S1));
            }
        }
    }
    // ---- threadgroup-staged x (R = 8..16) vs the register / L1 variants ----
    for (const S& sh : shapes) {
        if (sh.N < 32) continue;
        Buf bw = make_buf(size_t(sh.N) * sh.K * 2), bx = make_buf(size_t(16) * sh.K * 2);
        Buf y = make_buf(size_t(16) * sh.N * 2);
        fast_bf16(bw.as<uint16_t>(), size_t(sh.N) * sh.K, 0.03f);
        fast_bf16(bx.as<uint16_t>(), size_t(16) * sh.K, 1.0f);
        for (uint32_t rows : {16u, 12u, 8u}) {
            auto mk = [&, rows](Kernel pinned) {
                return [&, rows, pinned](MetalCommandStream& s) {
                    K().set_opts(o5);
                    Bf16GemvArgs a;
                    a.x = bx.view(); a.w = bw.view(); a.y = y.view(); a.rows = rows; a.n = sh.N; a.k = sh.K;
                    if (pinned != Kernel::Count) return K().bf16_gemv_pinned(s, a, pinned);
                    return K().bf16_gemv(s, a);
                };
            };
            const double bytes = double(sh.N) * sh.K * 2 + double(rows) * (sh.K + sh.N) * 2;
            char nm[128];
            std::snprintf(nm, sizeof nm, "GEMV B=%u [%u->%u] r16_tgx vs %s", rows, sh.K, sh.N, rows > 8 ? "r16" : "auto");
            abba_pair(nm, bytes, std::clamp(int(4e8 / bytes), 3, 400), mk(rows > 8 ? Kernel::Bf16GemvRfR16 : Kernel::Count),
                      mk(Kernel::Bf16GemvRfR16Tgx));
        }
    }
    // ---- QSA select, rows > 8: M5 parallel radix select vs M4 (= M2 qw4_qsa_topk for rows > 8) ----
    {
        Qwen4KernelOpts o4q = o4;
        o4q.parallel_qsa = false;
        struct Q {
            uint32_t pos0, R;
        };
        for (const Q& q : {Q{8000, 16}, Q{8000, 64}, Q{100000, 16}, Q{100000, 32}, Q{100000, 64}}) {
            const uint32_t ng = (q.pos0 + q.R) / 4;
            Buf sc = make_buf(size_t(q.R) * ng * 4), sel = make_buf(size_t(q.R) * 512 * 4), cnt = make_buf(size_t(q.R) * 4);
            for (size_t i = 0; i < size_t(q.R) * ng; ++i) sc.as<float>()[i] = float(fast_u64() % 4096) * 0.01f;
            auto enc = [&](MetalCommandStream& s) {
                QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), q.R, q.pos0, kQsaBudgetGroups, ng, 0};
                return K().qsa_topk(s, t);
            };
            char nm[128];
            std::snprintf(nm, sizeof nm, "QSA top-512 R=%u t~%u (%u chunk%s) parallel vs qw4_qsa_topk", q.R, q.pos0,
                          (ng + kQsaChunkGroups - 1) / kQsaChunkGroups, ng > kQsaChunkGroups ? "s" : "");
            abba_opts(nm, double(q.R) * ng * 4, 4, o4q, o5, enc);
        }
    }
    // ---- rmsnorm_rope64 fused vs rmsnorm | rope64 ----
    {
        auto inv = host_inv_freq();
        Buf binv = make_buf_from(inv);
        for (uint32_t rows : {1u, 8u}) {
            const uint32_t H = 16, hd = 256;
            Buf x = make_buf(size_t(rows) * 2 * H * hd * 2), y = make_buf(size_t(rows) * H * hd * 2);
            Buf wq = make_buf_from(rand_bf16(hd, -0.3f, 0.3f));
            fast_bf16(x.as<uint16_t>(), size_t(rows) * 2 * H * hd, 2.0f);
            std::vector<int> pos(size_t(3) * rows);
            for (uint32_t i = 0; i < 3 * rows; ++i) pos[i] = int(5000 + i);
            Buf bpos = make_buf_from(pos);
            auto enc = [&, rows](MetalCommandStream& s) {
                RmsNormRopeArgs a{};
                a.x = x.view(); a.w = wq.view(); a.y = y.view(); a.positions = bpos.view(); a.inv_freq = binv.view();
                a.rows = rows; a.heads = H; a.head_dim = hd; a.x_seg_stride = 2 * hd; a.x_row_stride = 2 * H * hd;
                return K().rmsnorm_rope64(s, a);
            };
            char nm[128];
            std::snprintf(nm, sizeof nm, "rmsnorm_rope64 q R=%u fused vs rmsnorm|rope64", rows);
            abba_opts(nm, double(rows) * H * hd * 6, 100, o4, o5, enc);
        }
    }
    // ---- MTP commit frame 3: 30 GDN replays + 30 conv ring commits + 10 QSA tails, accepted = 3 ----
    {
        const uint32_t Hv = 32, Hk = 16, C = 2 * Hk * 128 + Hv * 128, TR = 8, NL = 30, NF = 10, KS = 640, acc = 3;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint64_t tls = uint64_t(TR) * trb, sbytes = uint64_t(Hv) * 128 * 128 * 4, cs = uint64_t(3) * C * 2;
        Buf tape = make_buf(tls * NL), sin = make_buf(sbytes * NL), so = make_buf(sbytes * NL);
        Buf conv = make_buf(cs * NL), co = make_buf(cs * NL);
        for (uint32_t l = 0; l < NL; ++l) fill_gdn_tape(tape.as<uint8_t>() + l * tls, TR, trb, Hk, Hv);
        Buf ikeep = make_buf(size_t(NF) * TR * KS * 2), tails = make_buf(size_t(NF) * 4 * kQd * 2);
        fast_bf16(ikeep.as<uint16_t>(), size_t(NF) * TR * KS, 1.0f);
        auto enc = [&](MetalCommandStream& s) {
            GdnReplayAllArgs ra{};
            ra.tape = tape.view(); ra.state_in = sin.view(); ra.state_out = so.view(); ra.layers = NL;
            ra.tape_layer_stride = uint32_t(tls); ra.accepted = acc; ra.hv = Hv; ra.hk = Hk;
            TRY_ST(K().gdn_replay_all(s, ra));
            RingCommitAllArgs rc{};
            rc.old_state = conv.view(); rc.rows = tape.view(); rc.new_state = co.view(); rc.layers = NL;
            rc.rows_layer_stride = uint32_t(tls); rc.lags = 3; rc.channels = C; rc.accepted = acc; rc.src_row_bytes = trb;
            rc.src_off_bytes = gdn_tape_mixed_off(Hk, Hv);
            TRY_ST(K().ring_commit_all(s, rc));
            QsaTailCommitAllArgs tc{};
            tc.k_rows = ikeep.from(1024); tc.tail = tails.view(); tc.layers = NF; tc.k_layer_stride = TR * KS * 2;
            tc.pos0 = 4097; tc.accepted = acc; tc.k_stride = KS;
            return K().qsa_tail_commit_all(s, tc);
        };
        abba_opts("MTP commit frame 3 (30 GDN + 30 ring + 10 tail, acc 3) 3 launches vs 70", double(sbytes) * NL * 2,
                  10, o4, o5, enc);
    }
    // ---- batched QSA key maintenance (B = 16 decode slots) vs per-slot loops ----
    {
        const uint32_t B = 16, KS = 640;
        auto inv = host_inv_freq();
        Buf binv = make_buf_from(inv), wn = make_buf_from(rand_bf16(kQd, -0.3f, 0.3f));
        std::vector<Buf> kr(B), tl(B), pl(B);
        std::vector<Qw4QsaBatchSlot> sl(B);
        for (uint32_t b = 0; b < B; ++b) {
            kr[b] = make_buf(size_t(KS) * 2);
            tl[b] = make_buf(4 * kQd * 2);
            pl[b] = make_buf(size_t(2000) * kQd * 2);
            fast_bf16(kr[b].as<uint16_t>(), KS, 1.0f);
            sl[b] = {kr[b].view().gpu_addr + 1024u, tl[b].view().gpu_addr, pl[b].view().gpu_addr, 4000u + 4u * b + 3u, 1u,
                     0u, 0u};
        }
        Buf bsl = make_buf_from(sl);
        abba_pair("QSA compress+tail B=16 (every slot completes a group) batch vs per-slot", double(B) * kQd * 2 * 6, 100,
                  [&](MetalCommandStream& s) {
                      for (uint32_t b = 0; b < B; ++b) {
                          QsaCompressArgs ca{kr[b].from(1024), tl[b].view(), wn.view(), binv.view(), pl[b].view(),
                                             4000u + 4u * b + 3u, 1, KS, kRmsEps, 0};
                          TRY_ST(K().qsa_compress(s, ca));
                      }
                      bar(s);
                      for (uint32_t b = 0; b < B; ++b) {
                          QsaTailCommitArgs ta{kr[b].from(1024), tl[b].view(), 4000u + 4u * b + 3u, 1, KS, 0};
                          TRY_ST(K().qsa_tail_commit(s, ta));
                      }
                      return Status::Ok();
                  },
                  [&](MetalCommandStream& s) {
                      QsaCompressBatchArgs ca{bsl.view(), wn.view(), binv.view(), B, 1, KS, kRmsEps};
                      TRY_ST(K().qsa_compress_batch(s, ca));
                      bar(s);
                      QsaTailCommitBatchArgs ta{bsl.view(), B, 1, KS};
                      return K().qsa_tail_commit_batch(s, ta);
                  });
    }
}

void test_p6g_moe_unit() {
    std::printf("\n== Phase G FP8-Block128 MoE unit + property checks (0-bit, R=1..16 rows-exact, edge cases) ==\n");
    OptsGuard g4(m4_opts());
    MetalPipeline p_gu_r1n1, p_dn_n2;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_moe_gate_up_p6g_r1n1", &p_gu_r1n1));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_moe_down_p6g_n2", &p_dn_n2));

    // Exercise aligned and non-pow2-grid D/I shapes (D=384, I=384, multiples of 128) with E=32 (moe_ids_mult uses 5,20).
    for (const auto& dims : {std::pair<uint32_t, uint32_t>{1024u, 256u}, std::pair<uint32_t, uint32_t>{384u, 384u}}) {
        const uint32_t D = dims.first, I = dims.second, Is = I, E = 32, k = 8, R = 16;
        MoeWeights m = make_moe_weights_fast(E, D, I, Is);
        const MoeExpertWeights ew{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                                  m.b_sd.view(), E, D, I};
        Buf bx = make_buf(size_t(R) * D * 2), bw = make_buf(size_t(R) * k * 2), bs = make_buf(size_t(R) * D * 2);
        Buf bg = make_buf(size_t(R) * 2), binj = make_buf(size_t(R) * 8), X0 = make_buf(size_t(R) * 4 * D * 2);
        fast_bf16(bx.as<uint16_t>(), size_t(R) * D, 1.0f);
        fast_bf16(bs.as<uint16_t>(), size_t(R) * D, 0.5f);
        fast_bf16(bg.as<uint16_t>(), R, 3.0f);
        fast_bf16(X0.as<uint16_t>(), size_t(R) * 4 * D, 2.0f);
        for (uint32_t i = 0; i < R * k; ++i) bw.as<uint16_t>()[i] = f2bf(urand(0.02f, 0.5f));
        for (uint32_t i = 0; i < R * 4; ++i) binj.as<uint16_t>()[i] = f2bf(0.25f);

        std::vector<int32_t> idv = moe_ids_mult(E, k, R, 5);
        Buf ids = make_buf_from(idv);

        MoeIo a_ref = make_moe_io(R, k, D, I), a_p6g = make_moe_io(R, k, D, I);
        // Check R=1 gate_up_p6g_r1n1 == moe_gate_up (0-bit) + R=1..16 down_p6g_n2 == moe_down (0-bit) +
        // 2D (down_p6g_n2 + moe_combine) == 1D moe_down_combine (0-bit out + hc_x) + rows-exact.
        std::vector<uint16_t> row1_y(size_t(R) * k * D);
        for (uint32_t r = 0; r < R; ++r) {
            MoeIo s1 = make_moe_io(1, k, D, I);
            std::memset(s1.h.as<uint8_t>(), 0x77, s1.h.bytes());
            std::memset(s1.y.as<uint8_t>(), 0x77, s1.y.bytes());
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView id1 = ids.at(uint64_t(r) * k * 4, uint64_t(k) * 4);
                TRY_ST(K().moe_union(s, MoeUnionArgs{id1, s1.uid.view(), s1.ucnt.view(), 1, k, E}));
                bar(s);
                TRY_ST(K().moe_gate_up(s, MoeGateUpArgs{bx.at(uint64_t(r) * D * 2, D * 2), id1, s1.uid.view(),
                                                       s1.ucnt.view(), s1.h.view(), ew, 1, k, 0}));
                bar(s);
                Qw4MoeExpertParams ep{1, k, D, I, D, E, 0, 0};
                const BufferView dn_b[8] = {s1.h.view(), id1, bw.at(uint64_t(r) * k * 2, k * 2), s1.uid.view(),
                                            s1.ucnt.view(), ew.w_down, ew.s_down, s1.y.view()};
                s.dispatch_threadgroups(p_dn_n2, (D + 15u) / 16u, k, 1, 256, 1, 1, dn_b, 8, &ep, sizeof ep);
                return Status::Ok();
            }));
            std::memcpy(row1_y.data() + size_t(r) * k * D, s1.y.as<uint8_t>(), size_t(k) * D * 2);
        }

        bool ok_gu = true, ok_dn = true, ok_2d = true, ok_re = true;
        for (uint32_t rows : {1u, 2u, 3u, 4u, 7u, 8u, 16u}) {
            std::memset(a_ref.h.as<uint8_t>(), 0x77, a_ref.h.bytes());
            std::memset(a_p6g.h.as<uint8_t>(), 0x77, a_p6g.h.bytes());
            std::memset(a_ref.y.as<uint8_t>(), 0x77, a_ref.y.bytes());
            std::memset(a_p6g.y.as<uint8_t>(), 0x77, a_p6g.y.bytes());
            std::memcpy(a_ref.X.as<uint8_t>(), X0.as<uint8_t>(), size_t(rows) * 4u * D * 2u);
            std::memcpy(a_p6g.X.as<uint8_t>(), X0.as<uint8_t>(), size_t(rows) * 4u * D * 2u);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids.at(0, uint64_t(rows) * k * 4);
                const BufferView wv_r = bw.at(0, uint64_t(rows) * k * 2);
                TRY_ST(K().moe_union(s, MoeUnionArgs{idv_r, a_ref.uid.view(), a_ref.ucnt.view(), rows, k, E}));
                bar(s);
                TRY_ST(K().moe_gate_up(s, MoeGateUpArgs{bx.at(0, uint64_t(rows) * D * 2), idv_r, a_ref.uid.view(),
                                                       a_ref.ucnt.view(), a_ref.h.view(), ew, rows, k, 0}));
                bar(s);
                TRY_ST(K().moe_down(s, MoeDownArgs{a_ref.h.view(), idv_r, wv_r, a_ref.uid.view(), a_ref.ucnt.view(),
                                                   a_ref.y.view(), ew, rows, k}));
                if (rows >= 2u) {
                    bar(s);
                    MoeDownCombineArgs dc{};
                    dc.h = a_ref.h.view(); dc.ids = idv_r; dc.weights = wv_r; dc.union_ids = a_ref.uid.view();
                    dc.union_count = a_ref.ucnt.view(); dc.shared = bs.at(0, uint64_t(rows) * D * 2);
                    dc.shared_gate = bg.at(0, uint64_t(rows) * 2); dc.out = a_ref.out.view(); dc.ew = ew;
                    dc.rows = rows; dc.top_k = k; dc.hc_fuse = true; dc.hc_x = a_ref.X.view();
                    dc.hc_inj = binj.at(0, uint64_t(rows) * 8);
                    return K().moe_down_combine(s, dc);
                }
                return Status::Ok();
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids.at(0, uint64_t(rows) * k * 4);
                const BufferView wv_r = bw.at(0, uint64_t(rows) * k * 2);
                TRY_ST(K().moe_union(s, MoeUnionArgs{idv_r, a_p6g.uid.view(), a_p6g.ucnt.view(), rows, k, E}));
                bar(s);
                Qw4MoeExpertParams ep{rows, k, D, I, D, E, 0, 0};
                if (rows == 1u) {
                    const BufferView gu_b[9] = {bx.at(0, D * 2), idv_r, a_p6g.uid.view(), a_p6g.ucnt.view(),
                                                ew.w_gate, ew.s_gate, ew.w_up, ew.s_up, a_p6g.h.view()};
                    s.dispatch_threadgroups(p_gu_r1n1, (I + 7u) / 8u, k, 1, 256, 1, 1, gu_b, 9, &ep, sizeof ep);
                } else {
                    TRY_ST(K().moe_gate_up(s, MoeGateUpArgs{bx.at(0, uint64_t(rows) * D * 2), idv_r, a_p6g.uid.view(),
                                                           a_p6g.ucnt.view(), a_p6g.h.view(), ew, rows, k, 0}));
                }
                bar(s);
                const BufferView dn_b[8] = {a_p6g.h.view(), idv_r, wv_r, a_p6g.uid.view(), a_p6g.ucnt.view(),
                                            ew.w_down, ew.s_down, a_p6g.y.view()};
                s.dispatch_threadgroups(p_dn_n2, (D + 15u) / 16u, rows * k, 1, 256, 1, 1, dn_b, 8, &ep, sizeof ep);
                if (rows >= 2u) {
                    bar(s);
                    MoeCombineArgs cb{};
                    cb.y_experts = a_p6g.y.view(); cb.ids = idv_r; cb.shared = bs.at(0, uint64_t(rows) * D * 2);
                    cb.shared_gate = bg.at(0, uint64_t(rows) * 2); cb.out = a_p6g.out.view(); cb.rows = rows;
                    cb.top_k = k; cb.d_model = D; cb.hc_fuse = true; cb.hc_x = a_p6g.X.view();
                    cb.hc_inj = binj.at(0, uint64_t(rows) * 8);
                    return K().moe_combine(s, cb);
                }
                return Status::Ok();
            }));
            if (rows == 1u && !same_bytes(a_p6g.h.as<uint16_t>(), a_ref.h.as<uint16_t>(), size_t(k) * I * 2)) {
                ok_gu = false;
            }
            if (!same_bytes(a_p6g.y.as<uint16_t>(), a_ref.y.as<uint16_t>(), size_t(rows) * k * D * 2)) {
                ok_dn = false;
            }
            if (rows >= 2u &&
                (!same_bytes(a_p6g.out.as<uint16_t>(), a_ref.out.as<uint16_t>(), size_t(rows) * D * 2) ||
                 !same_bytes(a_p6g.X.as<uint16_t>(), a_ref.X.as<uint16_t>(), size_t(rows) * 4u * D * 2))) {
                ok_2d = false;
            }
            if (!same_bytes(a_p6g.y.as<uint16_t>(), row1_y.data(), size_t(rows) * k * D * 2)) {
                ok_re = false;
            }
        }
        report(ok_gu, "P6G FP8 gate_up_p6g_r1n1 (D=%u, I=%u, invalid ids) == baseline (0-bit)", D, I);
        report(ok_dn, "P6G FP8 down_p6g_n2 (D=%u, I=%u, R=1..16, invalid ids) == baseline (0-bit)", D, I);
        report(ok_2d, "P6G FP8 2D (down_p6g_n2 + combine) == 1D down_combine (out+hc_x, R=2..16, D=%u, I=%u, 0-bit)", D, I);
        report(ok_re, "P6G FP8 down_p6g_n2 R=1..16 rows-exact == R=1 (D=%u, I=%u, 0-bit)", D, I);

        // Also check invalid expert ids (-1 and >= E) guard on gate_up_p6g_r1n1 == moe_gate_up & down_p6g_n2 == moe_down.
        {
            std::vector<int32_t> id_oob = idv;
            id_oob[2] = -1;
            id_oob[k + 1] = int32_t(E + 2);
            Buf ids_oob = make_buf_from(id_oob);
            std::memset(a_ref.h.as<uint8_t>(), 0x77, a_ref.h.bytes());
            std::memset(a_p6g.h.as<uint8_t>(), 0x77, a_p6g.h.bytes());
            std::memset(a_ref.y.as<uint8_t>(), 0x77, a_ref.y.bytes());
            std::memset(a_p6g.y.as<uint8_t>(), 0x77, a_p6g.y.bytes());
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids_oob.at(0, uint64_t(k) * 4);
                TRY_ST(K().moe_union(s, MoeUnionArgs{idv_r, a_ref.uid.view(), a_ref.ucnt.view(), 1, k, E}));
                bar(s);
                return K().moe_gate_up(s, MoeGateUpArgs{bx.at(0, D * 2), idv_r, a_ref.uid.view(),
                                                       a_ref.ucnt.view(), a_ref.h.view(), ew, 1, k, 0});
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids_oob.at(0, uint64_t(k) * 4);
                Qw4MoeExpertParams ep{1, k, D, I, D, E, 0, 0};
                const BufferView gu_b[9] = {bx.at(0, D * 2), idv_r, a_ref.uid.view(), a_ref.ucnt.view(),
                                            ew.w_gate, ew.s_gate, ew.w_up, ew.s_up, a_p6g.h.view()};
                s.dispatch_threadgroups(p_gu_r1n1, (I + 7u) / 8u, k, 1, 256, 1, 1, gu_b, 9, &ep, sizeof ep);
                return Status::Ok();
            }));
            const uint32_t rr = 4u;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids_oob.at(0, uint64_t(rr) * k * 4);
                TRY_ST(K().moe_union(s, MoeUnionArgs{idv_r, a_ref.uid.view(), a_ref.ucnt.view(), rr, k, E}));
                bar(s);
                return K().moe_down(s, MoeDownArgs{a_ref.h.view(), idv_r, bw.at(0, uint64_t(rr) * k * 2),
                                                   a_ref.uid.view(), a_ref.ucnt.view(), a_ref.y.view(), ew, rr, k});
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView idv_r = ids_oob.at(0, uint64_t(rr) * k * 4);
                Qw4MoeExpertParams ep{rr, k, D, I, D, E, 0, 0};
                const BufferView dn_b[8] = {a_ref.h.view(), idv_r, bw.at(0, uint64_t(rr) * k * 2),
                                            a_ref.uid.view(), a_ref.ucnt.view(), ew.w_down, ew.s_down, a_p6g.y.view()};
                s.dispatch_threadgroups(p_dn_n2, (D + 15u) / 16u, rr * k, 1, 256, 1, 1, dn_b, 8, &ep, sizeof ep);
                return Status::Ok();
            }));
            report(same_bytes(a_p6g.h.as<uint16_t>(), a_ref.h.as<uint16_t>(), size_t(k) * I * 2) &&
                       same_bytes(a_p6g.y.as<uint16_t>(), a_ref.y.as<uint16_t>(), size_t(rr) * k * D * 2),
                   "P6G FP8 invalid ids (-1 / >= E) guard == baseline (D=%u, I=%u, 0-bit)", D, I);
        }
    }
}

void test_p6g_moe_bench() {
    std::printf("\n== Phase G FP8-Block128 MoE paired ABBA + 0-bit parity (E=256 top-8 D=2048 I=512) ==\n");
    OptsGuard g4(m4_opts());
    MetalPipeline p_gu_r1n1, p_dn_n2;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_moe_gate_up_p6g_r1n1", &p_gu_r1n1));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_moe_down_p6g_n2", &p_dn_n2));

    const uint32_t E = 256, k = 8, D = 2048, I = 512, Is = 512, RB = 16;
    MoeWeights m = make_moe_weights_fast(E, D, I, Is);
    const MoeExpertWeights ew{m.b_wg.view(), m.b_sg.view(), m.b_wu.view(), m.b_su.view(), m.b_wd.view(),
                              m.b_sd.view(), E, D, I};
    Buf bx = make_buf(size_t(RB) * D * 2), X0 = make_buf(size_t(RB) * 4 * D * 2), inj = make_buf(size_t(RB) * 8);
    fast_bf16(bx.as<uint16_t>(), size_t(RB) * D, 1.0f);
    fast_bf16(X0.as<uint16_t>(), size_t(RB) * 4 * D, 2.0f);
    for (uint32_t i = 0; i < RB * 4; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));

    // R = 1 gate_up
    {
        MoeScratch sc = make_moe_scratch(m, 1, k);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            MoeLayerArgs a = moe_args(m, sc, bx.view(), 1, k);
            a.hc_fuse = true; a.hc_x = X0.view(); a.hc_inj = inj.view();
            return K().moe_layer(s, a);
        }));
        const uint32_t U = sc.union_count.as<uint32_t>()[0];
        const BufferView gu_bufs[9] = {bx.view(), sc.ids.view(), sc.union_ids.view(), sc.union_count.view(),
                                       ew.w_gate, ew.s_gate, ew.w_up, ew.s_up, sc.h.view()};
        Qw4MoeExpertParams ep{1, k, D, I, D, E, 0, 0};
        Buf h_ref = make_buf(sc.h.bytes());
        std::memcpy(h_ref.as<uint8_t>(), sc.h.as<uint8_t>(), sc.h.bytes());
        std::memset(sc.h.as<uint8_t>(), 0, sc.h.bytes());
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            s.dispatch_threadgroups(p_gu_r1n1, I / 8u, k, 1, 256, 1, 1, gu_bufs, 9, &ep, sizeof ep);
            return Status::Ok();
        }));
        report(same_bytes(sc.h.as<uint16_t>(), h_ref.as<uint16_t>(), k * I * 2),
               "P6G FP8 R=1 gate_up n1 (256t) == baseline (0-bit)");
        auto gu_base = [&](MetalCommandStream& s) {
            MoeGateUpArgs gu{bx.view(), sc.ids.view(), sc.union_ids.view(), sc.union_count.view(), sc.h.view(), ew, 1, k, 0};
            return K().moe_gate_up(s, gu);
        };
        abba_pair("FP8 R=1 gate_up p6g_r1n1 (256t) vs base", double(U) * 2 * I * D, 32, gu_base,
                  [&](MetalCommandStream& s) {
                      s.dispatch_threadgroups(p_gu_r1n1, I / 8u, k, 1, 256, 1, 1, gu_bufs, 9, &ep, sizeof ep);
                      return Status::Ok();
                  });
    }

    // R = 2, 4, 8, 16: down_p6g_n2 0-bit parity + 2D (down_p6g_n2 + combine) vs 1D down_combine
    for (uint32_t rows : {2u, 4u, 8u, 16u}) {
        MoeScratch sc = make_moe_scratch(m, rows, k);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().moe_layer(s, moe_args(m, sc, bx.view(), rows, k)); }));
        const uint32_t U = sc.union_count.as<uint32_t>()[0];
        const BufferView dn_bufs[8] = {sc.h.view(), sc.ids.view(), sc.weights.view(), sc.union_ids.view(),
                                       sc.union_count.view(), ew.w_down, ew.s_down, sc.y.view()};
        Qw4MoeExpertParams ep{rows, k, D, I, D, E, 0, 0};

        Buf y_ref = make_buf(sc.y.bytes());
        if (rows >= 5) {
            std::memcpy(y_ref.as<uint8_t>(), sc.y.as<uint8_t>(), sc.y.bytes());
        } else {
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                MoeDownArgs dn{sc.h.view(), sc.ids.view(), sc.weights.view(), sc.union_ids.view(),
                               sc.union_count.view(), y_ref.view(), ew, rows, k};
                return K().moe_down(s, dn);
            }));
        }
        std::memset(sc.y.as<uint8_t>(), 0, sc.y.bytes());
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            s.dispatch_threadgroups(p_dn_n2, D / 16u, rows * k, 1, 256, 1, 1, dn_bufs, 8, &ep, sizeof ep);
            return Status::Ok();
        }));
        report(same_bytes(sc.y.as<uint16_t>(), y_ref.as<uint16_t>(), size_t(rows) * k * D * 2),
               "P6G FP8 R=%u down_p6g_n2 == baseline (0-bit)", rows);

        char nm[128];
        if (rows >= 4u) {
            auto dn_base = [&](MetalCommandStream& s) {
                MoeDownArgs dn{sc.h.view(), sc.ids.view(), sc.weights.view(), sc.union_ids.view(),
                               sc.union_count.view(), sc.y.view(), ew, rows, k};
                return K().moe_down(s, dn);
            };
            std::snprintf(nm, sizeof nm, "FP8 R=%u down p6g_n2(256t) vs base", rows);
            abba_pair(nm, double(U) * I * D, 12, dn_base, [&](MetalCommandStream& s) {
                s.dispatch_threadgroups(p_dn_n2, D / 16u, rows * k, 1, 256, 1, 1, dn_bufs, 8, &ep, sizeof ep);
                return Status::Ok();
            });
        }
        if (rows <= 4u) {
            std::snprintf(nm, sizeof nm, "FP8 R=%u 2D (down_n2+combine) vs 1D down_combine", rows);
            abba_pair(nm, double(U) * I * D, 12,
                      [&](MetalCommandStream& s) {
                          MoeDownCombineArgs dc{};
                          dc.h = sc.h.view(); dc.ids = sc.ids.view(); dc.weights = sc.weights.view();
                          dc.union_ids = sc.union_ids.view(); dc.union_count = sc.union_count.view();
                          dc.shared = sc.sho.view(); dc.shared_gate = sc.shgate.view(); dc.out = sc.out.view();
                          dc.ew = ew; dc.rows = rows; dc.top_k = k; dc.hc_fuse = true; dc.hc_x = X0.view(); dc.hc_inj = inj.view();
                          return K().moe_down_combine(s, dc);
                      },
                      [&](MetalCommandStream& s) {
                          s.dispatch_threadgroups(p_dn_n2, D / 16u, rows * k, 1, 256, 1, 1, dn_bufs, 8, &ep, sizeof ep);
                          bar(s);
                          MoeCombineArgs cb{};
                          cb.y_experts = sc.y.view(); cb.ids = sc.ids.view(); cb.shared = sc.sho.view();
                          cb.shared_gate = sc.shgate.view(); cb.out = sc.out.view(); cb.rows = rows; cb.top_k = k; cb.d_model = D;
                          cb.hc_fuse = true; cb.hc_x = X0.view(); cb.hc_inj = inj.view();
                          return K().moe_combine(s, cb);
                      });
        }
    }
}

} // namespace

// =========================================================================================================
// Phase H: Decode fusion G0 verification & paired ABBA
// =========================================================================================================
namespace {

void test_p6h_head_argmax() {
    std::printf("\n[test_p6h_head_argmax] Fused DynamoQ INT8 lm_head + argmax (0-bit == dyn_dq_gemv_i8 + qw4_argmax)\n");
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    std::mt19937 rng(0x50681234u);

    auto run_parity = [&](uint32_t N, uint32_t K_dim, uint32_t G, uint32_t rows, bool scale_bf16, bool test_ties) {
        const uint32_t KG = K_dim / G;
        Buf w = make_buf(size_t(N) * K_dim);
        Buf sc = make_buf(size_t(N) * KG * 2u);
        Buf xt = make_buf(size_t(rows) * K_dim * 4u);
        Buf logits = make_buf(size_t(rows) * N * 4u);
        Buf part = make_buf(size_t(rows) * N * 4u);
        Buf scratch = make_buf(dq_lm_head_argmax_scratch_bytes(rows, N));
        Buf id_ref = make_buf(size_t(rows) * 4u);
        Buf val_ref = make_buf(size_t(rows) * 4u);
        Buf id_got = make_buf(size_t(rows) * 4u);
        Buf val_got = make_buf(size_t(rows) * 4u);

        std::uniform_int_distribution<int> i8d(-120, 120);
        std::uniform_real_distribution<float> fsd(0.005f, 0.05f);
        std::uniform_real_distribution<float> fxd(-1.5f, 1.5f);
        int8_t* wp = w.as<int8_t>();
        uint16_t* sp = sc.as<uint16_t>();
        for (size_t i = 0; i < size_t(N) * K_dim; ++i) wp[i] = int8_t(i8d(rng));
        for (size_t i = 0; i < size_t(N) * KG; ++i) {
            float sv = fsd(rng);
            if (scale_bf16) {
                sp[i] = f2bf(sv);
            } else {
                // FP16 normal positive scale
                __fp16 h = static_cast<__fp16>(sv);
                std::memcpy(&sp[i], &h, 2);
            }
        }
        float* xtp = xt.as<float>();
        for (size_t i = 0; i < size_t(rows) * K_dim; ++i) xtp[i] = fxd(rng);

        if (test_ties && N >= 200) {
            // Make rows 17, 19, 137 identical and highest to verify lowest-id tie break!
            for (uint32_t k = 0; k < K_dim; ++k) {
                int8_t v = (k & 1u) ? 96 : -64;
                wp[size_t(17) * K_dim + k] = v;
                wp[size_t(19) * K_dim + k] = v;
                wp[size_t(137) * K_dim + k] = v;
            }
            for (uint32_t g = 0; g < KG; ++g) {
                uint16_t s_max = scale_bf16 ? f2bf(0.25f) : uint16_t(0x3400u); // fp16 0.25
                sp[size_t(17) * KG + g] = s_max;
                sp[size_t(19) * KG + g] = s_max;
                sp[size_t(137) * KG + g] = s_max;
            }
            // Also plant an exact NaN weight scale on row 5 -> NaN must never win over valid row 17.
            sp[size_t(5) * KG] = scale_bf16 ? uint16_t(0x7FC0u) : uint16_t(0x7E00u);
        }

        DqWeight dw{};
        dw.q = w.view(); dw.scales = sc.view();
        dw.n = N; dw.k = K_dim; dw.bits = 8; dw.group_size = G; dw.scale_bf16 = scale_bf16;

        // Reference: dyn_dq_gemv (in <=8-row waves) + qw4_argmax
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t r0 = 0; r0 < rows; r0 += 8u) {
                const uint32_t rr = std::min<uint32_t>(8u, rows - r0);
                DqGemvArgs ga{};
                ga.w = dw;
                ga.xt = xt.view().slice(uint64_t(r0) * K_dim * 4u, uint64_t(rr) * K_dim * 4u);
                ga.y = logits.view().slice(uint64_t(r0) * N * 4u, uint64_t(rr) * N * 4u);
                ga.part = part.view();
                ga.rows = rr; ga.x_stride = K_dim; ga.y_stride = N; ga.out_f32 = true;
                TRY_ST(dq.gemv(s, ga));
            }
            bar(s);
            ArgmaxArgs am{};
            am.logits = logits.view(); am.ids = id_ref.view(); am.vals = val_ref.view(); am.rows = rows; am.vocab = N;
            return K().argmax(s, am);
        }));

        std::memset(id_got.as<uint8_t>(), 0xFF, size_t(rows) * 4u);
        std::memset(val_got.as<uint8_t>(), 0xFF, size_t(rows) * 4u);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            DqLmHeadArgmaxArgs fa{};
            fa.w = w.view(); fa.scales = sc.view(); fa.xt = xt.view();
            fa.scratch = scratch.view(); fa.out_id = id_got.view(); fa.out_val = val_got.view();
            fa.rows = rows; fa.n = N; fa.k = K_dim; fa.group_size = G; fa.x_stride = K_dim;
            fa.scale_bf16 = scale_bf16;
            return K().dq_lm_head_argmax(s, fa);
        }));
        bool id_ok = same_bytes(id_ref.as<uint8_t>(), id_got.as<uint8_t>(), size_t(rows) * 4u);
        bool val_ok = same_bytes(val_ref.as<uint8_t>(), val_got.as<uint8_t>(), size_t(rows) * 4u);
        report(id_ok && val_ok, "qw4_dq_lm_head_argmax_i8 N=%u K=%u G=%u R=%u bf16=%d == gemv+argmax (0-bit)",
               N, K_dim, G, rows, int(scale_bf16));
    };

    for (uint32_t r : {1u, 2u, 3u, 4u}) {
        run_parity(4099u, 512u, 128u, r, false, r == 1u);
    }
    run_parity(2560u, 256u, 64u, 4u, true, true);
    run_parity(248320u, 2048u, 128u, 1u, false, true);
    run_parity(248320u, 2048u, 128u, 4u, true, false);

    // Paired ABBA on real Qwen4-35B lm_head shape (N=248320, K=2048, G=128)
    {
        const uint32_t N = 248320u, K_dim = 2048u, G = 128u;
        Buf w = make_buf(size_t(N) * K_dim);
        Buf sc = make_buf(size_t(N) * (K_dim / G) * 2u);
        Buf xt = make_buf(4u * K_dim * 4u);
        Buf logits = make_buf(4u * N * 4u);
        Buf part = make_buf(4u * N * 4u);
        Buf scratch = make_buf(dq_lm_head_argmax_scratch_bytes(4u, N));
        Buf out_id = make_buf(4u * 4u);
        Buf out_val = make_buf(4u * 4u);
        std::uniform_int_distribution<int> i8d(-64, 64);
        for (size_t i = 0; i < size_t(N) * K_dim; ++i) w.as<int8_t>()[i] = int8_t(i8d(rng));
        for (size_t i = 0; i < size_t(N) * (K_dim / G); ++i) sc.as<uint16_t>()[i] = 0x3C00u; // fp16 1.0
        for (size_t i = 0; i < 4u * K_dim; ++i) xt.as<float>()[i] = 0.01f * float((i % 31u) - 15);
        DqWeight dw{};
        dw.q = w.view(); dw.scales = sc.view();
        dw.n = N; dw.k = K_dim; dw.bits = 8; dw.group_size = G; dw.scale_bf16 = false;

        for (uint32_t R : {1u, 4u}) {
            char label[96];
            std::snprintf(label, sizeof label, "dq_lm_head_argmax R=%u vs gemv+argmax", R);
            abba_pair(label, double(N) * K_dim + double(N) * (K_dim / G) * 2.0, 8,
                      [&](MetalCommandStream& s) {
                          DqGemvArgs ga{};
                          ga.w = dw; ga.xt = xt.view(); ga.y = logits.view(); ga.part = part.view();
                          ga.rows = R; ga.x_stride = K_dim; ga.y_stride = N; ga.out_f32 = true;
                          TRY_ST(dq.gemv(s, ga));
                          bar(s);
                          ArgmaxArgs am{};
                          am.logits = logits.view(); am.ids = out_id.view(); am.vals = out_val.view();
                          am.rows = R; am.vocab = N;
                          return K().argmax(s, am);
                      },
                      [&](MetalCommandStream& s) {
                          DqLmHeadArgmaxArgs fa{};
                          fa.w = w.view(); fa.scales = sc.view(); fa.xt = xt.view();
                          fa.scratch = scratch.view(); fa.out_id = out_id.view(); fa.out_val = out_val.view();
                          fa.rows = R; fa.n = N; fa.k = K_dim; fa.group_size = G; fa.x_stride = K_dim;
                          fa.scale_bf16 = false;
                          return K().dq_lm_head_argmax(s, fa);
                      });
        }
    }
}

void test_p6h_gdn_attn() {
    std::printf("\n[test_p6h_gdn_attn] GDN recurrent+gates barrier fusion & Attn decode/merge WHT-128\n");
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    std::mt19937 rng(0x50689ABCu);
    std::uniform_real_distribution<float> f32d(-1.0f, 1.0f);

    // 1. GDN recurrent + gates (0-bit == gdn_gates + barrier + gdn_recurrent)
    {
        const uint32_t Hv = 32u, Hk = 16u, C = 2u * Hk * 128u + Hv * 128u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint64_t sbytes = uint64_t(Hv) * 128u * 128u * 4u;
        Buf qkv = make_buf(8u * C * 2u), a = make_buf(16u * Hv * 2u), b = make_buf(16u * Hv * 2u);
        Buf a_log = make_buf(Hv * 2u), dt_bias = make_buf(Hv * 2u);
        Buf beta = make_buf(16u * Hv * 4u), g = make_buf(16u * Hv * 4u);
        Buf sin0 = make_buf(sbytes), sout_ref = make_buf(sbytes), sout_got = make_buf(sbytes);
        Buf out_ref = make_buf(16u * Hv * 128u * 2u), out_got = make_buf(16u * Hv * 128u * 2u);
        Buf tape_ref = make_buf(8u * trb), tape_got = make_buf(8u * trb);
        for (size_t i = 0; i < 8u * C; ++i) qkv.as<uint16_t>()[i] = f2bf(f32d(rng));
        for (size_t i = 0; i < 16u * Hv; ++i) {
            a.as<uint16_t>()[i] = f2bf(0.2f * f32d(rng));
            b.as<uint16_t>()[i] = f2bf(0.5f * f32d(rng));
        }
        for (size_t i = 0; i < Hv; ++i) {
            a_log.as<uint16_t>()[i] = f2bf(0.1f * f32d(rng));
            dt_bias.as<uint16_t>()[i] = f2bf(0.3f * f32d(rng));
        }
        for (size_t i = 0; i < sbytes / 4u; ++i) sin0.as<float>()[i] = 0.05f * f32d(rng);

        for (uint32_t R : {1u, 4u, 8u}) {
            bool wt = R > 1u;
            fill_sentinel(sout_ref); fill_sentinel(sout_got);
            fill_sentinel(out_ref); fill_sentinel(out_got);
            fill_sentinel(tape_ref); fill_sentinel(tape_got);

            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnGatesArgs gg{a.view(), b.view(), a_log.view(), dt_bias.view(), beta.view(), g.view(), R, Hv, 0, 0};
                TRY_ST(K().gdn_gates(s, gg));
                bar(s);
                GdnRecurrentArgs ra{qkv.view(), beta.view(), g.view(), sin0.view(), sout_ref.view(),
                                    out_ref.view(), tape_ref.view(), R, Hv, Hk, 0, true, wt, trb};
                return K().gdn_recurrent(s, ra);
            }));

            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnRecurrentGatesArgs ra{qkv.view(), a.view(), b.view(), a_log.view(), dt_bias.view(), sin0.view(),
                                         sout_got.view(), out_got.view(), tape_got.view(), R, Hv, Hk, 0, true, wt, trb,
                                         Hv, Hv};
                return K().gdn_recurrent_gates(s, ra);
            }));

            bool ok = same_bytes(sout_ref.as<uint8_t>(), sout_got.as<uint8_t>(), sbytes) &&
                      same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), size_t(R) * Hv * 128u * 2u) &&
                      (!wt || same_bytes(tape_ref.as<uint8_t>(), tape_got.as<uint8_t>(), size_t(R - 1u) * trb));
            report(ok, "qw4_gdn_recurrent_gates R=%u tape=%d == gdn_gates+gdn_recurrent (0-bit)", R, int(wt));

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "gdn_recurrent_gates R=%u vs gates+recurrent", R);
            abba_pair(lbl, double(sbytes) * 2.0, 16,
                      [&](MetalCommandStream& s) {
                          GdnGatesArgs gg{a.view(), b.view(), a_log.view(), dt_bias.view(), beta.view(), g.view(), R, Hv, 0, 0};
                          TRY_ST(K().gdn_gates(s, gg));
                          bar(s);
                          GdnRecurrentArgs ra{qkv.view(), beta.view(), g.view(), sin0.view(), sout_ref.view(),
                                              out_ref.view(), tape_ref.view(), R, Hv, Hk, 0, true, false, trb};
                          return K().gdn_recurrent(s, ra);
                      },
                      [&](MetalCommandStream& s) {
                          GdnRecurrentGatesArgs ra{qkv.view(), a.view(), b.view(), a_log.view(), dt_bias.view(), sin0.view(),
                                                   sout_got.view(), out_got.view(), tape_got.view(), R, Hv, Hk, 0, true, false, trb,
                                                   Hv, Hv};
                          return K().gdn_recurrent_gates(s, ra);
                      });
        }

        // Batch B=1, 4, 8, 16
        const uint32_t Bmax = 16u;
        Buf slots_buf = make_buf(Bmax * sizeof(Qw4GdnBatchSlot));
        std::vector<Buf> st_in_b, st_out_ref_b, st_out_got_b, qkv_b, out_ref_b, out_got_b;
        for (uint32_t b_i = 0; b_i < Bmax; ++b_i) {
            st_in_b.push_back(make_buf(sbytes));
            st_out_ref_b.push_back(make_buf(sbytes));
            st_out_got_b.push_back(make_buf(sbytes));
            qkv_b.push_back(make_buf(C * 2u));
            out_ref_b.push_back(make_buf(Hv * 128u * 2u));
            out_got_b.push_back(make_buf(Hv * 128u * 2u));
            for (size_t i = 0; i < C; ++i) qkv_b.back().as<uint16_t>()[i] = f2bf(f32d(rng));
            for (size_t i = 0; i < sbytes / 4u; ++i) st_in_b.back().as<float>()[i] = 0.05f * f32d(rng);
        }

        for (uint32_t B : {1u, 4u, 8u, 16u}) {
            auto set_slots = [&](bool ref_mode) {
                auto* sl = slots_buf.as<Qw4GdnBatchSlot>();
                for (uint32_t bi = 0; bi < B; ++bi) {
                    sl[bi].qkv = qkv_b[bi].view().gpu_addr;
                    sl[bi].beta = beta.view().gpu_addr + bi * Hv * 4u;
                    sl[bi].g = g.view().gpu_addr + bi * Hv * 4u;
                    sl[bi].state_in = st_in_b[bi].view().gpu_addr;
                    sl[bi].state_out = (ref_mode ? st_out_ref_b[bi] : st_out_got_b[bi]).view().gpu_addr;
                    sl[bi].out = (ref_mode ? out_ref_b[bi] : out_got_b[bi]).view().gpu_addr;
                }
            };
            for (uint32_t bi = 0; bi < B; ++bi) {
                fill_sentinel(st_out_ref_b[bi]); fill_sentinel(st_out_got_b[bi]);
                fill_sentinel(out_ref_b[bi]); fill_sentinel(out_got_b[bi]);
            }
            set_slots(true);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnGatesArgs gg{a.view(), b.view(), a_log.view(), dt_bias.view(), beta.view(), g.view(), B, Hv, 0, 0};
                TRY_ST(K().gdn_gates(s, gg));
                bar(s);
                GdnRecurrentBatchArgs ba{slots_buf.view(), B, 1u, Hv, Hk, 0u, true};
                return K().gdn_recurrent_batch(s, ba);
            }));
            set_slots(false);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                GdnRecurrentBatchGatesArgs ba{slots_buf.view(), a.view(), b.view(), a_log.view(), dt_bias.view(),
                                              B, 1u, Hv, Hk, 0u, true, Hv, Hv};
                return K().gdn_recurrent_batch_gates(s, ba);
            }));
            bool bok = true;
            for (uint32_t bi = 0; bi < B; ++bi) {
                bok = bok && same_bytes(st_out_ref_b[bi].as<uint8_t>(), st_out_got_b[bi].as<uint8_t>(), sbytes) &&
                             same_bytes(out_ref_b[bi].as<uint8_t>(), out_got_b[bi].as<uint8_t>(), Hv * 128u * 2u);
            }
            report(bok, "qw4_gdn_recurrent_batch_gates B=%u == gdn_gates+gdn_recurrent_batch (0-bit)", B);

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "gdn_recurrent_batch_gates B=%u vs gates+batch", B);
            abba_pair(lbl, double(B) * double(sbytes) * 2.0, 12,
                      [&](MetalCommandStream& s) {
                          GdnGatesArgs gg{a.view(), b.view(), a_log.view(), dt_bias.view(), beta.view(), g.view(), B, Hv, 0, 0};
                          TRY_ST(K().gdn_gates(s, gg));
                          bar(s);
                          GdnRecurrentBatchArgs ba{slots_buf.view(), B, 1u, Hv, Hk, 0u, true};
                          return K().gdn_recurrent_batch(s, ba);
                      },
                      [&](MetalCommandStream& s) {
                          GdnRecurrentBatchGatesArgs ba{slots_buf.view(), a.view(), b.view(), a_log.view(), dt_bias.view(),
                                                        B, 1u, Hv, Hk, 0u, true, Hv, Hv};
                          return K().gdn_recurrent_batch_gates(s, ba);
                      });
        }
    }

    // 2. Attn decode / merge + WHT-128 (0-bit == attn_decode + barrier + wht128)
    {
        const uint32_t Hq = 16u, Hk = 2u, hd = 256u, pt = 256u, seq_len = 512u, n_pages = 2u;
        const uint32_t kv_w = Hk * hd, q_w = Hq * hd;
        const uint64_t pool_elems = uint64_t(n_pages) * pt * kv_w;
        Buf q = make_buf(8u * q_w * 2u), gate = make_buf(8u * q_w * 2u);
        Buf kpool = make_buf(pool_elems * 2u), vpool = make_buf(pool_elems * 2u);
        Buf ptbl = make_buf(n_pages * 4u);
        Buf out_ref = make_buf(8u * q_w * 2u), out_got = make_buf(8u * q_w * 2u);
        Buf xrot_ref = make_buf(8u * q_w * 4u), xrot_got = make_buf(8u * q_w * 4u);
        Buf sbits = make_buf((q_w / 32u) * 4u);
        for (size_t i = 0; i < 8u * q_w; ++i) {
            q.as<uint16_t>()[i] = f2bf(f32d(rng));
            gate.as<uint16_t>()[i] = f2bf(f32d(rng));
        }
        for (size_t i = 0; i < pool_elems; ++i) {
            kpool.as<uint16_t>()[i] = f2bf(0.25f * f32d(rng));
            vpool.as<uint16_t>()[i] = f2bf(0.25f * f32d(rng));
        }
        for (uint32_t i = 0; i < n_pages; ++i) ptbl.as<int32_t>()[i] = int32_t(i);
        for (size_t i = 0; i < q_w / 32u; ++i) sbits.as<uint32_t>()[i] = rng();
        const uint64_t seed = 0xCAFEBABEDEADBEEFull;

        for (bool split : {false, true}) {
            Qwen4KernelOpts opts = K().opts();
            opts.split_kv = split;
            K().set_opts(opts);
            for (uint32_t R : {1u, 4u, 8u}) {
                for (uint32_t smode : {0u, 2u}) {
                    fill_sentinel(out_ref); fill_sentinel(out_got);
                    fill_sentinel(xrot_ref); fill_sentinel(xrot_got);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        AttnArgs aa{q.view(), gate.view(), kpool.view(), vpool.view(), ptbl.view(),
                                    {}, {}, out_ref.view(), R, seq_len - R, Hq, Hk, hd, pt};
                        TRY_ST(K().attn_decode(s, aa));
                        bar(s);
                        DqWhtArgs wa{};
                        wa.x = out_ref.view(); wa.xt = xrot_ref.view();
                        wa.signs.mode = smode; wa.signs.bits = sbits.view(); wa.signs.seed = seed;
                        wa.rows = R; wa.cols = q_w; wa.block = 128u;
                        return dq.wht_rows(s, wa);
                    }));
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        AttnArgs aa{q.view(), gate.view(), kpool.view(), vpool.view(), ptbl.view(),
                                    {}, {}, out_got.view(), R, seq_len - R, Hq, Hk, hd, pt};
                        AttnWhtArgs aw{xrot_got.view(), sbits.view(), q_w, smode, seed};
                        return K().attn_decode_wht128(s, aa, aw);
                    }));
                    bool ok = same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), size_t(R) * q_w * 2u) &&
                              same_bytes(xrot_ref.as<uint8_t>(), xrot_got.as<uint8_t>(), size_t(R) * q_w * 4u);
                    report(ok, "qw4_attn_%s_wht128 R=%u smode=%u == attn+wht128 (0-bit)",
                           split ? "merge" : "decode", R, smode);
                }
            }
            for (uint32_t R : {1u, 4u}) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "attn_%s_wht128 R=%u vs attn+wht128", split ? "merge" : "decode", R);
                abba_pair(lbl, double(seq_len) * kv_w * 4.0, 16,
                          [&](MetalCommandStream& s) {
                              AttnArgs aa{q.view(), gate.view(), kpool.view(), vpool.view(), ptbl.view(),
                                          {}, {}, out_ref.view(), R, seq_len - R, Hq, Hk, hd, pt};
                              TRY_ST(K().attn_decode(s, aa));
                              bar(s);
                              DqWhtArgs wa{};
                              wa.x = out_ref.view(); wa.xt = xrot_ref.view();
                              wa.signs.mode = 2u; wa.signs.seed = seed;
                              wa.rows = R; wa.cols = q_w; wa.block = 128u;
                              return dq.wht_rows(s, wa);
                          },
                          [&](MetalCommandStream& s) {
                              AttnArgs aa{q.view(), gate.view(), kpool.view(), vpool.view(), ptbl.view(),
                                          {}, {}, out_got.view(), R, seq_len - R, Hq, Hk, hd, pt};
                              AttnWhtArgs aw{xrot_got.view(), sbits.view(), q_w, 2u, seed};
                              return K().attn_decode_wht128(s, aa, aw);
                          });
            }
        }
        Qwen4KernelOpts opts = K().opts();
        opts.split_kv = true;
        K().set_opts(opts);
    }

    // 3. Batched Attn decode + WHT-128 (0-bit == attn_decode_batch + barrier + wht128)
    {
        const uint32_t Bmax = 16u, Hq = 16u, Hk = 2u, hd = 256u, pt = 256u, seq_len = 512u, n_pages = 2u;
        const uint32_t kv_w = Hk * hd, q_w = Hq * hd;
        const uint64_t pool_elems = uint64_t(n_pages) * pt * kv_w;
        Buf q = make_buf(size_t(Bmax) * q_w * 2u), gate = make_buf(size_t(Bmax) * q_w * 2u);
        Buf kpool = make_buf(pool_elems * 2u), vpool = make_buf(pool_elems * 2u);
        Buf ptbl = make_buf(n_pages * 4u);
        Buf out_ref = make_buf(size_t(Bmax) * q_w * 2u), out_got = make_buf(size_t(Bmax) * q_w * 2u);
        Buf xrot_ref = make_buf(size_t(Bmax) * q_w * 4u), xrot_got = make_buf(size_t(Bmax) * q_w * 4u);
        Buf sbits = make_buf((q_w / 32u) * 4u);
        for (size_t i = 0; i < size_t(Bmax) * q_w; ++i) {
            q.as<uint16_t>()[i] = f2bf(f32d(rng));
            gate.as<uint16_t>()[i] = f2bf(f32d(rng));
        }
        for (size_t i = 0; i < pool_elems; ++i) {
            kpool.as<uint16_t>()[i] = f2bf(0.25f * f32d(rng));
            vpool.as<uint16_t>()[i] = f2bf(0.25f * f32d(rng));
        }
        for (uint32_t i = 0; i < n_pages; ++i) ptbl.as<int32_t>()[i] = int32_t(i);
        for (size_t i = 0; i < q_w / 32u; ++i) sbits.as<uint32_t>()[i] = rng();
        std::vector<Qw4AttnSlot> slots(Bmax);
        for (uint32_t b = 0; b < Bmax; ++b) {
            slots[b].page_table = ptbl.view().gpu_addr;
            slots[b].t = seq_len - 1u - (b % 31u);
            slots[b].sparse = 0u;
        }
        Buf bslots = make_buf_from(slots);
        const uint64_t seed = 0x13572468ACE02468ull;

        for (uint32_t B : {1u, 4u, 8u, 16u}) {
            for (uint32_t smode : {0u, 2u}) {
                fill_sentinel(out_ref); fill_sentinel(out_got);
                fill_sentinel(xrot_ref); fill_sentinel(xrot_got);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    AttnBatchArgs ab{};
                    ab.q = q.view(); ab.gate = gate.view(); ab.k_pool = kpool.view(); ab.v_pool = vpool.view();
                    ab.slots = bslots.view(); ab.out = out_ref.view(); ab.batch = B;
                    ab.heads = Hq; ab.hk = Hk; ab.head_dim = hd; ab.page_tokens = pt;
                    ab.q_row_stride = q_w; ab.q_head_stride = hd;
                    ab.g_row_stride = q_w; ab.g_head_stride = hd;
                    ab.o_row_stride = q_w; ab.o_head_stride = hd;
                    TRY_ST(K().attn_decode_batch(s, ab));
                    bar(s);
                    DqWhtArgs wa{};
                    wa.x = out_ref.view(); wa.xt = xrot_ref.view();
                    wa.signs.mode = smode; wa.signs.bits = sbits.view(); wa.signs.seed = seed;
                    wa.rows = B; wa.cols = q_w; wa.block = 128u;
                    return dq.wht_rows(s, wa);
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    AttnBatchArgs ab{};
                    ab.q = q.view(); ab.gate = gate.view(); ab.k_pool = kpool.view(); ab.v_pool = vpool.view();
                    ab.slots = bslots.view(); ab.out = out_got.view(); ab.batch = B;
                    ab.heads = Hq; ab.hk = Hk; ab.head_dim = hd; ab.page_tokens = pt;
                    ab.q_row_stride = q_w; ab.q_head_stride = hd;
                    ab.g_row_stride = q_w; ab.g_head_stride = hd;
                    ab.o_row_stride = q_w; ab.o_head_stride = hd;
                    AttnWhtArgs aw{xrot_got.view(), sbits.view(), q_w, smode, seed};
                    return K().attn_decode_batch_wht128(s, ab, aw);
                }));
                bool ok = same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), size_t(B) * q_w * 2u) &&
                          same_bytes(xrot_ref.as<uint8_t>(), xrot_got.as<uint8_t>(), size_t(B) * q_w * 4u);
                report(ok, "qw4_attn_merge_wht128_batch B=%u smode=%u == attn_decode_batch+wht128 (0-bit)", B, smode);
            }
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "attn_merge_wht128_batch B=%u vs batch+wht128", B);
            abba_pair(lbl, double(B) * double(seq_len) * kv_w * 4.0, 16,
                      [&](MetalCommandStream& s) {
                          AttnBatchArgs ab{};
                          ab.q = q.view(); ab.gate = gate.view(); ab.k_pool = kpool.view(); ab.v_pool = vpool.view();
                          ab.slots = bslots.view(); ab.out = out_ref.view(); ab.batch = B;
                          ab.heads = Hq; ab.hk = Hk; ab.head_dim = hd; ab.page_tokens = pt;
                          ab.q_row_stride = q_w; ab.q_head_stride = hd;
                          ab.g_row_stride = q_w; ab.g_head_stride = hd;
                          ab.o_row_stride = q_w; ab.o_head_stride = hd;
                          TRY_ST(K().attn_decode_batch(s, ab));
                          bar(s);
                          DqWhtArgs wa{};
                          wa.x = out_ref.view(); wa.xt = xrot_ref.view();
                          wa.signs.mode = 2u; wa.signs.seed = seed;
                          wa.rows = B; wa.cols = q_w; wa.block = 128u;
                          return dq.wht_rows(s, wa);
                      },
                      [&](MetalCommandStream& s) {
                          AttnBatchArgs ab{};
                          ab.q = q.view(); ab.gate = gate.view(); ab.k_pool = kpool.view(); ab.v_pool = vpool.view();
                          ab.slots = bslots.view(); ab.out = out_got.view(); ab.batch = B;
                          ab.heads = Hq; ab.hk = Hk; ab.head_dim = hd; ab.page_tokens = pt;
                          ab.q_row_stride = q_w; ab.q_head_stride = hd;
                          ab.g_row_stride = q_w; ab.g_head_stride = hd;
                          ab.o_row_stride = q_w; ab.o_head_stride = hd;
                          AttnWhtArgs aw{xrot_got.view(), sbits.view(), q_w, 2u, seed};
                          return K().attn_decode_batch_wht128(s, ab, aw);
                      });
        }
    }
}

} // namespace

// =========================================================================================================
// Phase I: Fused GDN conv4 + recurrent + gates & 40-core qw4_rmsnorm_wht128 probe
// =========================================================================================================
namespace {

void test_p6i_gdn() {
    std::printf("\n[test_p6i_gdn] Fused GDN conv+recurrent+gates & qw4_rmsnorm_wht128 G0 0-bit parity\n");
    MetalPipeline p_conv_rec, p_conv_rec_batch, p_norm_wht;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_gdn_conv_recurrent_gates", &p_conv_rec));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_gdn_conv_recurrent_batch_gates", &p_conv_rec_batch));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_rmsnorm_wht128", &p_norm_wht));

    std::mt19937 rng(0x5069474EULL);
    std::uniform_real_distribution<float> f32d(-1.2f, 1.2f);

    struct GdnShape {
        uint32_t hk, hv;
    };
    const GdnShape shapes[] = {{16u, 32u}, {2u, 4u}, {2u, 2u}};

    // 1. Single-sequence qw4_gdn_conv_recurrent_gates (R = 1, 2, 4, 8; tape on/off; strides; denormal/neg edge cases)
    for (const GdnShape& sh : shapes) {
        const uint32_t Hk = sh.hk, Hv = sh.hv;
        const uint32_t C = 2u * Hk * 128u + Hv * 128u;
        const uint32_t xs = C + 16u;
        const uint32_t as = Hv + 4u;
        const uint32_t bs = Hv + 8u;
        const uint32_t trb = gdn_tape_row_bytes(Hk, Hv);
        const uint32_t tmo = gdn_tape_mixed_off(Hk, Hv);
        const uint64_t sbytes = uint64_t(Hv) * 128u * 128u * 4u;
        const uint64_t cbytes = uint64_t(3) * C * 2u;
        const uint32_t Rmax = 8u;

        Buf mixed = make_buf(uint64_t(Rmax) * xs * 2u);
        Buf csin = make_buf(cbytes);
        Buf cw = make_buf(uint64_t(C) * 8u);
        Buf conv_out_ref = make_buf(uint64_t(Rmax) * C * 2u);
        Buf csout_ref = make_buf(cbytes), csout_got = make_buf(cbytes);
        Buf a = make_buf(uint64_t(Rmax) * as * 2u), b = make_buf(uint64_t(Rmax) * bs * 2u);
        Buf a_log = make_buf(uint64_t(Hv) * 2u), dt_bias = make_buf(uint64_t(Hv) * 2u);
        Buf sin0 = make_buf(sbytes), sout_ref = make_buf(sbytes), sout_got = make_buf(sbytes);
        Buf out_ref = make_buf(uint64_t(Rmax) * Hv * 128u * 2u), out_got = make_buf(uint64_t(Rmax) * Hv * 128u * 2u);
        Buf tape_ref = make_buf(uint64_t(Rmax) * trb), tape_got = make_buf(uint64_t(Rmax) * trb);

        for (size_t i = 0; i < uint64_t(Rmax) * xs; ++i) mixed.as<uint16_t>()[i] = f2bf(f32d(rng));
        for (size_t i = 0; i < uint64_t(3) * C; ++i) csin.as<uint16_t>()[i] = f2bf(f32d(rng));
        for (size_t i = 0; i < uint64_t(C) * 4u; ++i) cw.as<uint16_t>()[i] = f2bf(0.5f * f32d(rng));
        for (size_t i = 0; i < uint64_t(Rmax) * as; ++i) a.as<uint16_t>()[i] = f2bf(2.0f * f32d(rng));
        for (size_t i = 0; i < uint64_t(Rmax) * bs; ++i) b.as<uint16_t>()[i] = f2bf(1.5f * f32d(rng));
        for (size_t i = 0; i < Hv; ++i) {
            a_log.as<uint16_t>()[i] = f2bf(0.4f * f32d(rng));
            dt_bias.as<uint16_t>()[i] = f2bf(0.6f * f32d(rng));
        }
        for (size_t i = 0; i < sbytes / 4u; ++i) sin0.as<float>()[i] = 0.05f * f32d(rng);

        // Inject negative zero, BF16 subnormals, large negative/positive gate edge cases across q/k/v channels.
        const uint16_t edge_bf16[6] = {0x8000u, 0x0001u, 0x8001u, 0x0080u, f2bf(-18.5f), f2bf(25.0f)};
        for (uint32_t e = 0; e < 6u; ++e) {
            mixed.as<uint16_t>()[e] = edge_bf16[e];                                   // q
            mixed.as<uint16_t>()[Hk * 128u + e] = edge_bf16[(e + 1u) % 6u];          // k
            mixed.as<uint16_t>()[2u * Hk * 128u + e] = edge_bf16[(e + 2u) % 6u];     // v
            csin.as<uint16_t>()[e] = edge_bf16[(e + 3u) % 6u];
            csin.as<uint16_t>()[C + Hk * 128u + e] = edge_bf16[(e + 4u) % 6u];
            csin.as<uint16_t>()[2u * C + 2u * Hk * 128u + e] = edge_bf16[(e + 5u) % 6u];
        }
        a.as<uint16_t>()[0] = f2bf(-50.0f);
        a.as<uint16_t>()[as] = f2bf(24.0f);
        dt_bias.as<uint16_t>()[0] = f2bf(0.0f);

        for (uint32_t R : {1u, 2u, 4u, 8u}) {
            for (bool wt : {false, true}) {
                if (R == 1u && wt) continue;
                fill_sentinel(csout_ref); fill_sentinel(csout_got);
                fill_sentinel(sout_ref); fill_sentinel(sout_got);
                fill_sentinel(out_ref); fill_sentinel(out_got);
                fill_sentinel(tape_ref); fill_sentinel(tape_got);

                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    GdnConvArgs ca{};
                    ca.mixed = mixed.view(); ca.state_in = csin.view(); ca.w = cw.view();
                    ca.y = conv_out_ref.view(); ca.state_out = csout_ref.view();
                    ca.tape = tape_ref.view(); ca.rows = R; ca.channels = C; ca.x_stride = xs;
                    ca.write_tape = wt; ca.tape_row_bytes = trb; ca.tape_mixed_off = tmo;
                    TRY_ST(K().gdn_conv(s, ca));
                    bar(s);
                    GdnRecurrentGatesArgs ra{};
                    ra.qkv = conv_out_ref.view(); ra.a = a.view(); ra.b = b.view();
                    ra.a_log = a_log.view(); ra.dt_bias = dt_bias.view();
                    ra.state_in = sin0.view(); ra.state_out = sout_ref.view(); ra.out = out_ref.view();
                    ra.tape = tape_ref.view(); ra.rows = R; ra.hv = Hv; ra.hk = Hk;
                    ra.write_out = true; ra.write_tape = wt; ra.tape_row_bytes = trb;
                    ra.a_stride = as; ra.b_stride = bs;
                    return K().gdn_recurrent_gates(s, ra);
                }));

                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Qw4GdnConvRecurrentGatesParams p{R, Hv, Hk, xs, 1u, (wt && R > 1u) ? 1u : 0u,
                                                     trb, tmo, as, bs, 0u, 0u};
                    const BufferView bufs[12] = {mixed.view(), csin.view(), cw.view(), csout_got.view(),
                                                 a.view(), b.view(), a_log.view(), dt_bias.view(),
                                                 sin0.view(), sout_got.view(), out_got.view(),
                                                 (wt && R > 1u) ? tape_got.view() : mixed.view()};
                    s.dispatch_threadgroups(p_conv_rec, 4u, Hv, 1u, 128u, 1u, 1u, bufs, 12u, &p, sizeof(p));
                    return Status::Ok();
                }));

                const bool ok_sent = count_sentinel_u16(csout_got.as<uint16_t>(), uint64_t(3) * C) == 0 &&
                                     count_sentinel_u32(sout_got.as<uint32_t>(), sbytes / 4u) == 0 &&
                                     count_sentinel_u16(out_got.as<uint16_t>(), uint64_t(R) * Hv * 128u) == 0;
                const bool ok_out = same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), uint64_t(R) * Hv * 128u * 2u);
                const bool ok_st = same_bytes(sout_ref.as<uint8_t>(), sout_got.as<uint8_t>(), sbytes);
                const bool ok_cs = same_bytes(csout_ref.as<uint8_t>(), csout_got.as<uint8_t>(), cbytes);
                const bool ok_tp = !wt || same_bytes(tape_ref.as<uint8_t>(), tape_got.as<uint8_t>(),
                                                     uint64_t(R - 1u) * trb);
                report(ok_sent && ok_out && ok_st && ok_cs && ok_tp,
                       "qw4_gdn_conv_recurrent_gates (Hk=%u,Hv=%u) R=%u tape=%d == conv+rec_gates (0-bit: "
                       "sent=%d out=%d st=%d cs=%d tape=%d)",
                       Hk, Hv, R, int(wt), ok_sent, ok_out, ok_st, ok_cs, ok_tp);
            }
        }

        // Verify in-place state_in == state_out + write_out = 0 + commit-by-replay from fused tape (R = 8).
        {
            std::vector<Buf> seq_cs(Rmax + 1), seq_st(Rmax + 1), seq_out(Rmax);
            seq_cs[0] = make_buf(cbytes);
            seq_st[0] = make_buf(sbytes);
            std::memcpy(seq_cs[0].mb.host_ptr, csin.mb.host_ptr, cbytes);
            std::memcpy(seq_st[0].mb.host_ptr, sin0.mb.host_ptr, sbytes);
            for (uint32_t r = 0; r < Rmax; ++r) {
                seq_cs[r + 1] = make_buf(cbytes);
                seq_st[r + 1] = make_buf(sbytes);
                std::memcpy(seq_st[r + 1].mb.host_ptr, seq_st[r].mb.host_ptr, sbytes); // test state_in == state_out
                seq_out[r] = make_buf(uint64_t(Hv) * 128u * 2u);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Qw4GdnConvRecurrentGatesParams p{1u, Hv, Hk, xs, 1u, 0u, trb, tmo, as, bs, 0u, 0u};
                    const BufferView bufs[12] = {mixed.at(uint64_t(r) * xs * 2u, uint64_t(xs) * 2u),
                                                 seq_cs[r].view(), cw.view(), seq_cs[r + 1].view(),
                                                 a.at(uint64_t(r) * as * 2u, uint64_t(as) * 2u),
                                                 b.at(uint64_t(r) * bs * 2u, uint64_t(bs) * 2u),
                                                 a_log.view(), dt_bias.view(),
                                                 seq_st[r + 1].view(), seq_st[r + 1].view(),
                                                 seq_out[r].view(), mixed.view()};
                    s.dispatch_threadgroups(p_conv_rec, 4u, Hv, 1u, 128u, 1u, 1u, bufs, 12u, &p, sizeof(p));
                    return Status::Ok();
                }));
            }
            bool ok_seq = true;
            for (uint32_t r = 0; r < Rmax; ++r) {
                ok_seq = ok_seq && same_bytes(out_got.as<uint8_t>() + uint64_t(r) * Hv * 128u * 2u,
                                              seq_out[r].as<uint8_t>(), uint64_t(Hv) * 128u * 2u);
            }
            ok_seq = ok_seq && same_bytes(sout_got.as<uint8_t>(), seq_st[Rmax].as<uint8_t>(), sbytes) &&
                     same_bytes(csout_got.as<uint8_t>(), seq_cs[Rmax].as<uint8_t>(), cbytes);
            report(ok_seq, "qw4_gdn_conv_recurrent_gates (Hk=%u,Hv=%u) R=8 == 8 sequential R=1 (in-place state)", Hk, Hv);

            bool ok_rep = true;
            for (uint32_t acc = 1u; acc < Rmax; ++acc) {
                Buf r_st = make_buf(sbytes), r_cs = make_buf(cbytes);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    TRY_ST(K().gdn_replay(s, GdnReplayArgs{tape_got.view(), sin0.view(), r_st.view(), acc, Hv, Hk, trb}));
                    return K().ring_commit(s, RingCommitArgs{csin.view(), tape_got.view(), r_cs.view(), 3u, C, acc, trb, tmo});
                }));
                ok_rep = ok_rep && same_bytes(r_st.as<uint8_t>(), seq_st[acc].as<uint8_t>(), sbytes) &&
                         same_bytes(r_cs.as<uint8_t>(), seq_cs[acc].as<uint8_t>(), cbytes);
            }
            report(ok_rep, "qw4_gdn_conv_recurrent_gates (Hk=%u,Hv=%u) tape replay + ring_commit (acc=1..7, 0-bit)", Hk, Hv);
        }
    }

    // 2. Batched qw4_gdn_conv_recurrent_batch_gates (B = 1, 4, 8, 16; R = 1, 2; 35B & tiny shapes)
    for (const GdnShape& sh : shapes) {
        const uint32_t Hk = sh.hk, Hv = sh.hv;
        const uint32_t C = 2u * Hk * 128u + Hv * 128u;
        const uint32_t xs = C + 8u, as = Hv + 4u, bs = Hv + 4u;
        const uint64_t sbytes = uint64_t(Hv) * 128u * 128u * 4u;
        const uint64_t cbytes = uint64_t(3) * C * 2u;
        const uint32_t Bmax = 16u, Rmax = 2u;

        Buf cw = make_buf(uint64_t(C) * 8u);
        Buf a = make_buf(uint64_t(Bmax) * Rmax * as * 2u), b = make_buf(uint64_t(Bmax) * Rmax * bs * 2u);
        Buf a_log = make_buf(uint64_t(Hv) * 2u), dt_bias = make_buf(uint64_t(Hv) * 2u);
        for (size_t i = 0; i < uint64_t(C) * 4u; ++i) cw.as<uint16_t>()[i] = f2bf(0.5f * f32d(rng));
        for (size_t i = 0; i < uint64_t(Bmax) * Rmax * as; ++i) a.as<uint16_t>()[i] = f2bf(2.0f * f32d(rng));
        for (size_t i = 0; i < uint64_t(Bmax) * Rmax * bs; ++i) b.as<uint16_t>()[i] = f2bf(1.5f * f32d(rng));
        for (size_t i = 0; i < Hv; ++i) {
            a_log.as<uint16_t>()[i] = f2bf(0.4f * f32d(rng));
            dt_bias.as<uint16_t>()[i] = f2bf(0.6f * f32d(rng));
        }

        std::vector<Buf> mx_b(Bmax), csin_b(Bmax), csout_ref_b(Bmax), csout_got_b(Bmax), cvy_b(Bmax);
        std::vector<Buf> sin_b(Bmax), sout_ref_b(Bmax), sout_got_b(Bmax), out_ref_b(Bmax), out_got_b(Bmax);
        for (uint32_t bi = 0; bi < Bmax; ++bi) {
            mx_b[bi] = make_buf(uint64_t(Rmax) * xs * 2u);
            csin_b[bi] = make_buf(cbytes);
            csout_ref_b[bi] = make_buf(cbytes);
            csout_got_b[bi] = make_buf(cbytes);
            cvy_b[bi] = make_buf(uint64_t(Rmax) * C * 2u);
            sin_b[bi] = make_buf(sbytes);
            sout_ref_b[bi] = make_buf(sbytes);
            sout_got_b[bi] = make_buf(sbytes);
            out_ref_b[bi] = make_buf(uint64_t(Rmax) * Hv * 128u * 2u);
            out_got_b[bi] = make_buf(uint64_t(Rmax) * Hv * 128u * 2u);
            for (size_t i = 0; i < uint64_t(Rmax) * xs; ++i) mx_b[bi].as<uint16_t>()[i] = f2bf(f32d(rng));
            for (size_t i = 0; i < uint64_t(3) * C; ++i) csin_b[bi].as<uint16_t>()[i] = f2bf(f32d(rng));
            for (size_t i = 0; i < sbytes / 4u; ++i) sin_b[bi].as<float>()[i] = 0.05f * f32d(rng);
            if (bi == 0u) {
                mx_b[bi].as<uint16_t>()[0] = 0x8000u;
                mx_b[bi].as<uint16_t>()[Hk * 128u] = 0x0001u;
                mx_b[bi].as<uint16_t>()[2u * Hk * 128u] = 0x8001u;
            }
        }
        Buf c_slots = make_buf(Bmax * sizeof(Qw4GdnConvBatchSlot));
        Buf r_slots = make_buf(Bmax * sizeof(Qw4GdnBatchSlot));
        Buf f_slots = make_buf(Bmax * sizeof(Qw4GdnConvBatchGatesSlot));

        for (uint32_t R : {1u, 2u}) {
            for (uint32_t B : {1u, 4u, 8u, 16u}) {
                auto* csl = c_slots.as<Qw4GdnConvBatchSlot>();
                auto* rsl = r_slots.as<Qw4GdnBatchSlot>();
                auto* fsl = f_slots.as<Qw4GdnConvBatchGatesSlot>();
                for (uint32_t bi = 0; bi < B; ++bi) {
                    fill_sentinel(csout_ref_b[bi]); fill_sentinel(csout_got_b[bi]);
                    fill_sentinel(sout_ref_b[bi]); fill_sentinel(sout_got_b[bi]);
                    fill_sentinel(out_ref_b[bi]); fill_sentinel(out_got_b[bi]);
                    csl[bi] = {mx_b[bi].view().gpu_addr, csin_b[bi].view().gpu_addr, cvy_b[bi].view().gpu_addr,
                               csout_ref_b[bi].view().gpu_addr};
                    rsl[bi] = {cvy_b[bi].view().gpu_addr, 0ull, 0ull, sin_b[bi].view().gpu_addr,
                               sout_ref_b[bi].view().gpu_addr, out_ref_b[bi].view().gpu_addr};
                    fsl[bi] = {mx_b[bi].view().gpu_addr, csin_b[bi].view().gpu_addr, csout_got_b[bi].view().gpu_addr,
                               sin_b[bi].view().gpu_addr, sout_got_b[bi].view().gpu_addr, out_got_b[bi].view().gpu_addr};
                }
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    GdnConvBatchArgs cb{cw.view(), c_slots.view(), B, R, C, xs, C};
                    TRY_ST(K().gdn_conv_batch(s, cb));
                    bar(s);
                    GdnRecurrentBatchGatesArgs rb{r_slots.view(), a.view(), b.view(), a_log.view(), dt_bias.view(),
                                                  B, R, Hv, Hk, C, true, as, bs};
                    return K().gdn_recurrent_batch_gates(s, rb);
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Qw4GdnConvRecurrentGatesParams p{R, Hv, Hk, xs, 1u, 0u, 0u, 0u, as, bs, R * as, R * bs};
                    const BufferView bufs[6] = {f_slots.view(), cw.view(), a.view(), b.view(), a_log.view(), dt_bias.view()};
                    s.dispatch_threadgroups(p_conv_rec_batch, 4u, Hv, B, 128u, 1u, 1u, bufs, 6u, &p, sizeof(p));
                    return Status::Ok();
                }));
                bool bok = true;
                for (uint32_t bi = 0; bi < B; ++bi) {
                    bok = bok &&
                          count_sentinel_u16(csout_got_b[bi].as<uint16_t>(), uint64_t(3) * C) == 0 &&
                          count_sentinel_u32(sout_got_b[bi].as<uint32_t>(), sbytes / 4u) == 0 &&
                          count_sentinel_u16(out_got_b[bi].as<uint16_t>(), uint64_t(R) * Hv * 128u) == 0 &&
                          same_bytes(csout_ref_b[bi].as<uint8_t>(), csout_got_b[bi].as<uint8_t>(), cbytes) &&
                          same_bytes(sout_ref_b[bi].as<uint8_t>(), sout_got_b[bi].as<uint8_t>(), sbytes) &&
                          same_bytes(out_ref_b[bi].as<uint8_t>(), out_got_b[bi].as<uint8_t>(), uint64_t(R) * Hv * 128u * 2u);
                }
                report(bok, "qw4_gdn_conv_recurrent_batch_gates (Hk=%u,Hv=%u) B=%u R=%u == conv_b+rec_b_gates (0-bit)",
                       Hk, Hv, B, R);
            }
        }
    }

    // 3. qw4_rmsnorm_wht128 G0 0-bit parity (D = 2048 and n_seg = 4 x 512, R = 1, 4, 8, 16)
    {
        DqKernels dq;
        REQUIRE_OK(dq.init(*g_gpu->dev));
        struct NormCase {
            uint32_t n_seg, L;
        };
        const NormCase cases[] = {{1u, 2048u}, {4u, 512u}};
        for (const NormCase& nc : cases) {
            const uint32_t D = nc.n_seg * nc.L;
            const uint32_t Rmax = 16u;
            Buf x = make_buf(uint64_t(Rmax) * D * 2u);
            Buf w = make_buf(uint64_t(D) * 2u);
            Buf y_ref = make_buf(uint64_t(Rmax) * D * 2u);
            Buf out_ref = make_buf(uint64_t(Rmax) * D * 4u);
            Buf out_got = make_buf(uint64_t(Rmax) * D * 4u);
            Buf sbits = make_buf((D / 32u) * 4u);
            for (size_t i = 0; i < uint64_t(Rmax) * D; ++i) x.as<uint16_t>()[i] = f2bf(f32d(rng));
            for (size_t i = 0; i < D; ++i) w.as<uint16_t>()[i] = f2bf(0.5f * f32d(rng));
            for (size_t i = 0; i < D / 32u; ++i) sbits.as<uint32_t>()[i] = rng();
            const uint64_t seed = 0x9876543210ABCDEFULL;

            for (uint32_t R : {1u, 4u, 8u, 16u}) {
                for (uint32_t smode : {0u, 1u, 2u}) {
                    for (bool out_bf16 : {false, true}) {
                        const bool add_one = (smode != 1u);
                        fill_sentinel(out_ref); fill_sentinel(out_got);
                        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                            RmsNormArgs na{x.view(), w.view(), y_ref.view(), R, nc.n_seg, nc.L, D, nc.L, D, nc.L, D,
                                           add_one, kRmsEps};
                            TRY_ST(K().rmsnorm(s, na));
                            bar(s);
                            DqWhtArgs wa{};
                            wa.x = y_ref.view(); wa.xt = out_ref.view();
                            wa.signs.mode = smode; wa.signs.bits = sbits.view(); wa.signs.seed = seed;
                            wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = out_bf16;
                            return dq.wht_rows(s, wa);
                        }));
                        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                            Qw4RmsNormWhtParams np{R, nc.n_seg, nc.L, D, nc.L, D, nc.L, D,
                                                   add_one ? 1u : 0u, kRmsEps, smode, out_bf16 ? 1u : 0u,
                                                   uint32_t(seed), uint32_t(seed >> 32), 0u, 0u};
                            const BufferView bufs[4] = {x.view(), w.view(), sbits.view(), out_got.view()};
                            s.dispatch_threadgroups(p_norm_wht, nc.n_seg, R, 1u, 256u, 1u, 1u, bufs, 4u, &np, sizeof(np));
                            return Status::Ok();
                        }));
                        const size_t obytes = size_t(R) * D * (out_bf16 ? 2u : 4u);
                        const bool ok = same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), obytes);
                        report(ok, "qw4_rmsnorm_wht128 (%ux%u) R=%u smode=%u bf16=%d add1=%d == rmsnorm+wht128 (0-bit)",
                               nc.n_seg, nc.L, R, smode, int(out_bf16), int(add_one));
                    }
                }
            }
        }
    }
}

void test_p6i_bench() {
    std::printf("\n[p6ibench] 30-layer GDN conv+recurrent+gates & qw4_rmsnorm_wht128 paired ABBA\n");
    MetalPipeline p_conv_rec, p_conv_rec_batch, p_norm_wht;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_gdn_conv_recurrent_gates", &p_conv_rec));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_gdn_conv_recurrent_batch_gates", &p_conv_rec_batch));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_rmsnorm_wht128", &p_norm_wht));

    const uint32_t L_GDN = 30u;
    const uint32_t Hv = 32u, Hk = 16u, C = 2u * Hk * 128u + Hv * 128u;
    const uint32_t trb = gdn_tape_row_bytes(Hk, Hv), tmo = gdn_tape_mixed_off(Hk, Hv);
    const uint64_t sbytes = uint64_t(Hv) * 128u * 128u * 4u;
    const uint64_t cbytes = uint64_t(3) * C * 2u;

    // 1. 30-layer single-sequence decode/verify: R = 1, 4, 8
    {
        const uint32_t Rmax = 8u;
        Buf mixed = make_buf(uint64_t(Rmax) * C * 2u);
        Buf conv_out = make_buf(uint64_t(Rmax) * C * 2u);
        Buf a = make_buf(uint64_t(Rmax) * Hv * 2u), b = make_buf(uint64_t(Rmax) * Hv * 2u);
        Buf gout = make_buf(uint64_t(Rmax) * Hv * 128u * 2u);
        std::vector<Buf> cw(L_GDN), csin(L_GDN), csout(L_GDN), alog(L_GDN), dtb(L_GDN), st_in(L_GDN), st_out(L_GDN), tape(L_GDN);
        for (uint32_t l = 0; l < L_GDN; ++l) {
            cw[l] = make_buf(uint64_t(C) * 8u);
            csin[l] = make_buf(cbytes);
            csout[l] = make_buf(cbytes);
            alog[l] = make_buf(uint64_t(Hv) * 2u);
            dtb[l] = make_buf(uint64_t(Hv) * 2u);
            st_in[l] = make_buf(sbytes);
            st_out[l] = make_buf(sbytes);
            tape[l] = make_buf(uint64_t(Rmax) * trb);
            fast_bf16(cw[l].as<uint16_t>(), uint64_t(C) * 4u, 0.5f);
        }
        fast_bf16(mixed.as<uint16_t>(), uint64_t(Rmax) * C, 1.0f);
        fast_bf16(a.as<uint16_t>(), uint64_t(Rmax) * Hv, 0.2f);
        fast_bf16(b.as<uint16_t>(), uint64_t(Rmax) * Hv, 0.5f);

        for (uint32_t R : {1u, 4u, 8u}) {
            const bool wt = (R > 1u);
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "30L GDN conv+rec+gates R=%u (tape=%d)", R, int(wt));
            const double bytes30 = double(L_GDN) * (double(sbytes) * 2.0 + double(R) * C * 4.0);
            abba_pair(lbl, bytes30, 4,
                      [&](MetalCommandStream& s) {
                          for (uint32_t l = 0; l < L_GDN; ++l) {
                              if (l > 0u) bar(s);
                              GdnConvArgs ca{};
                              ca.mixed = mixed.view(); ca.state_in = csin[l].view(); ca.w = cw[l].view();
                              ca.y = conv_out.view(); ca.state_out = csout[l].view();
                              ca.tape = tape[l].view(); ca.rows = R; ca.channels = C;
                              ca.write_tape = wt; ca.tape_row_bytes = trb; ca.tape_mixed_off = tmo;
                              TRY_ST(K().gdn_conv(s, ca));
                              bar(s);
                              GdnRecurrentGatesArgs ra{};
                              ra.qkv = conv_out.view(); ra.a = a.view(); ra.b = b.view();
                              ra.a_log = alog[l].view(); ra.dt_bias = dtb[l].view();
                              ra.state_in = st_in[l].view(); ra.state_out = wt ? st_out[l].view() : st_in[l].view();
                              ra.out = gout.view(); ra.tape = tape[l].view();
                              ra.rows = R; ra.hv = Hv; ra.hk = Hk; ra.write_out = true;
                              ra.write_tape = wt; ra.tape_row_bytes = trb;
                              TRY_ST(K().gdn_recurrent_gates(s, ra));
                          }
                          return Status::Ok();
                      },
                      [&](MetalCommandStream& s) {
                          Qw4GdnConvRecurrentGatesParams p{R, Hv, Hk, C, 1u, wt ? 1u : 0u, trb, tmo, Hv, Hv, 0u, 0u};
                          for (uint32_t l = 0; l < L_GDN; ++l) {
                              if (l > 0u) bar(s);
                              const BufferView bufs[12] = {mixed.view(), csin[l].view(), cw[l].view(), csout[l].view(),
                                                           a.view(), b.view(), alog[l].view(), dtb[l].view(),
                                                           st_in[l].view(), wt ? st_out[l].view() : st_in[l].view(),
                                                           gout.view(), wt ? tape[l].view() : mixed.view()};
                              s.dispatch_threadgroups(p_conv_rec, 4u, Hv, 1u, 128u, 1u, 1u, bufs, 12u, &p, sizeof(p));
                          }
                          return Status::Ok();
                      });
        }
    }

    // 2. 30-layer batched decode: B = 1, 4, 8, 16 (R = 1, in-place GDN state)
    {
        const uint32_t Bmax = 16u;
        Buf mixed = make_buf(uint64_t(Bmax) * C * 2u);
        Buf conv_out = make_buf(uint64_t(Bmax) * C * 2u);
        Buf a = make_buf(uint64_t(Bmax) * Hv * 2u), b = make_buf(uint64_t(Bmax) * Hv * 2u);
        Buf gout = make_buf(uint64_t(Bmax) * Hv * 128u * 2u);
        fast_bf16(mixed.as<uint16_t>(), uint64_t(Bmax) * C, 1.0f);
        fast_bf16(a.as<uint16_t>(), uint64_t(Bmax) * Hv, 0.2f);
        fast_bf16(b.as<uint16_t>(), uint64_t(Bmax) * Hv, 0.5f);

        std::vector<Buf> cw(L_GDN), alog(L_GDN), dtb(L_GDN);
        std::vector<Buf> csin_l(L_GDN), csout_l(L_GDN), st_l(L_GDN);
        std::vector<Buf> c_slots_l(L_GDN), r_slots_l(L_GDN), f_slots_l(L_GDN);
        for (uint32_t l = 0; l < L_GDN; ++l) {
            cw[l] = make_buf(uint64_t(C) * 8u);
            alog[l] = make_buf(uint64_t(Hv) * 2u);
            dtb[l] = make_buf(uint64_t(Hv) * 2u);
            csin_l[l] = make_buf(uint64_t(Bmax) * cbytes);
            csout_l[l] = make_buf(uint64_t(Bmax) * cbytes);
            st_l[l] = make_buf(uint64_t(Bmax) * sbytes);
            c_slots_l[l] = make_buf(Bmax * sizeof(Qw4GdnConvBatchSlot));
            r_slots_l[l] = make_buf(Bmax * sizeof(Qw4GdnBatchSlot));
            f_slots_l[l] = make_buf(Bmax * sizeof(Qw4GdnConvBatchGatesSlot));
            auto* csl = c_slots_l[l].as<Qw4GdnConvBatchSlot>();
            auto* rsl = r_slots_l[l].as<Qw4GdnBatchSlot>();
            auto* fsl = f_slots_l[l].as<Qw4GdnConvBatchGatesSlot>();
            for (uint32_t bi = 0; bi < Bmax; ++bi) {
                const uint64_t mx_addr = mixed.view().gpu_addr + uint64_t(bi) * C * 2u;
                const uint64_t cy_addr = conv_out.view().gpu_addr + uint64_t(bi) * C * 2u;
                const uint64_t csi_addr = csin_l[l].view().gpu_addr + uint64_t(bi) * cbytes;
                const uint64_t cso_addr = csout_l[l].view().gpu_addr + uint64_t(bi) * cbytes;
                const uint64_t st_addr = st_l[l].view().gpu_addr + uint64_t(bi) * sbytes;
                const uint64_t go_addr = gout.view().gpu_addr + uint64_t(bi) * Hv * 128u * 2u;
                csl[bi] = {mx_addr, csi_addr, cy_addr, cso_addr};
                rsl[bi] = {cy_addr, 0ull, 0ull, st_addr, st_addr, go_addr};
                fsl[bi] = {mx_addr, csi_addr, cso_addr, st_addr, st_addr, go_addr};
            }
        }

        for (uint32_t B : {1u, 4u, 8u, 16u}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "30L GDN conv+rec+gates batch B=%u", B);
            const double bytes30 = double(L_GDN) * double(B) * (double(sbytes) * 2.0 + double(C) * 4.0);
            abba_pair(lbl, bytes30, 4,
                      [&](MetalCommandStream& s) {
                          for (uint32_t l = 0; l < L_GDN; ++l) {
                              if (l > 0u) bar(s);
                              GdnConvBatchArgs cb{cw[l].view(), c_slots_l[l].view(), B, 1u, C, C, C};
                              TRY_ST(K().gdn_conv_batch(s, cb));
                              bar(s);
                              GdnRecurrentBatchGatesArgs rb{r_slots_l[l].view(), a.view(), b.view(), alog[l].view(),
                                                            dtb[l].view(), B, 1u, Hv, Hk, C, true, Hv, Hv};
                              TRY_ST(K().gdn_recurrent_batch_gates(s, rb));
                          }
                          return Status::Ok();
                      },
                      [&](MetalCommandStream& s) {
                          Qw4GdnConvRecurrentGatesParams p{1u, Hv, Hk, C, 1u, 0u, 0u, 0u, Hv, Hv, Hv, Hv};
                          for (uint32_t l = 0; l < L_GDN; ++l) {
                              if (l > 0u) bar(s);
                              const BufferView bufs[6] = {f_slots_l[l].view(), cw[l].view(), a.view(), b.view(),
                                                          alog[l].view(), dtb[l].view()};
                              s.dispatch_threadgroups(p_conv_rec_batch, 4u, Hv, B, 128u, 1u, 1u, bufs, 6u, &p, sizeof(p));
                          }
                          return Status::Ok();
                      });
        }
    }

    // 3. qw4_rmsnorm_wht128 probe: R = 1, 4, 8, 16 (D = 2048)
    {
        DqKernels dq;
        REQUIRE_OK(dq.init(*g_gpu->dev));
        const uint32_t D = 2048u, Rmax = 16u;
        Buf x = make_buf(uint64_t(Rmax) * D * 2u), w = make_buf(uint64_t(D) * 2u);
        Buf y = make_buf(uint64_t(Rmax) * D * 2u), xt = make_buf(uint64_t(Rmax) * D * 4u);
        Buf sbits = make_buf((D / 32u) * 4u);
        fast_bf16(x.as<uint16_t>(), uint64_t(Rmax) * D, 1.0f);
        fast_bf16(w.as<uint16_t>(), D, 0.5f);
        const uint64_t seed = 0x1122334455667788ULL;

        for (uint32_t R : {1u, 4u, 8u, 16u}) {
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "qw4_rmsnorm_wht128 D=2048 R=%u (F32 out)", R);
            abba_pair(lbl, double(R) * D * 8.0, 40,
                      [&](MetalCommandStream& s) {
                          RmsNormArgs na{x.view(), w.view(), y.view(), R, 1u, D, D, D, D, D, D, true, kRmsEps};
                          TRY_ST(K().rmsnorm(s, na));
                          bar(s);
                          DqWhtArgs wa{};
                          wa.x = y.view(); wa.xt = xt.view();
                          wa.signs.mode = 2u; wa.signs.seed = seed;
                          wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = false;
                          return dq.wht_rows(s, wa);
                      },
                      [&](MetalCommandStream& s) {
                          Qw4RmsNormWhtParams np{R, 1u, D, D, D, D, D, D, 1u, kRmsEps, 2u, 0u,
                                                 uint32_t(seed), uint32_t(seed >> 32), 0u, 0u};
                          const BufferView bufs[4] = {x.view(), w.view(), sbits.view(), xt.view()};
                          s.dispatch_threadgroups(p_norm_wht, 1u, R, 1u, 256u, 1u, 1u, bufs, 4u, &np, sizeof(np));
                          return Status::Ok();
                      });
        }
        abba_pair("qw4_rmsnorm_wht128 D=2048 R=16 (BF16 out)", double(16u) * D * 6.0, 40,
                  [&](MetalCommandStream& s) {
                      RmsNormArgs na{x.view(), w.view(), y.view(), 16u, 1u, D, D, D, D, D, D, true, kRmsEps};
                      TRY_ST(K().rmsnorm(s, na));
                      bar(s);
                      DqWhtArgs wa{};
                      wa.x = y.view(); wa.xt = xt.view();
                      wa.signs.mode = 2u; wa.signs.seed = seed;
                      wa.rows = 16u; wa.cols = D; wa.block = 128u; wa.out_bf16 = true;
                      return dq.wht_rows(s, wa);
                  },
                  [&](MetalCommandStream& s) {
                      Qw4RmsNormWhtParams np{16u, 1u, D, D, D, D, D, D, 1u, kRmsEps, 2u, 1u,
                                             uint32_t(seed), uint32_t(seed >> 32), 0u, 0u};
                      const BufferView bufs[4] = {x.view(), w.view(), sbits.view(), xt.view()};
                      s.dispatch_threadgroups(p_norm_wht, 1u, 16u, 1u, 256u, 1u, 1u, bufs, 4u, &np, sizeof(np));
                      return Status::Ok();
                  });
    }
}

// =========================================================================================================
// Phase J: IEEE-strict fused qw4_hc_mix_wht128 & qw4_hc_mix_tap_wht128 G0 0-bit parity + paired ABBA
// =========================================================================================================

void test_p6j_hc() {
    std::printf("\n[test_p6j_hc] qw4_hc_mix_wht128 & qw4_hc_mix_tap_wht128 G0 0-bit parity\n");
    MetalPipeline p_mix_wht, p_mix_tap_wht;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_mix_wht128", &p_mix_wht));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_mix_tap_wht128", &p_mix_tap_wht));
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));

    std::mt19937 rng(0x506A4843ULL);
    std::uniform_real_distribution<float> f32d(-2.0f, 2.0f);

    const uint32_t D = 2048u, hc = 4u, Rmax = 64u, W = hc * D;
    const uint32_t tap_stride = D * 3u;  // test non-default tap stride too
    Buf nrm = make_buf(uint64_t(Rmax) * W * 2u);
    Buf u = make_buf(uint64_t(Rmax) * W * 2u);
    Buf sbits = make_buf((D / 32u) * 4u);
    Buf out_ref = make_buf(uint64_t(Rmax) * D * 2u);
    Buf out_got = make_buf(uint64_t(Rmax) * D * 2u);
    Buf tap_ref = make_buf(uint64_t(Rmax) * tap_stride * 2u);
    Buf tap_got = make_buf(uint64_t(Rmax) * tap_stride * 2u);
    Buf xt_ref = make_buf(uint64_t(Rmax) * D * 4u);
    Buf xt_got = make_buf(uint64_t(Rmax) * D * 4u);

    for (size_t i = 0; i < uint64_t(Rmax) * W; ++i) {
        nrm.as<uint16_t>()[i] = f2bf(f32d(rng));
        u.as<uint16_t>()[i] = f2bf(f32d(rng));
    }
    for (size_t i = 0; i < D / 32u; ++i) {
        sbits.as<uint32_t>()[i] = rng();
    }
    const uint64_t seed = 0xCAFE12349876BEEFULL;

    for (uint32_t R : {1u, 8u, 16u, 64u}) {
        for (uint32_t smode : {0u, 1u, 2u}) {
            for (bool out_bf16 : {false, true}) {
                // 1) qw4_hc_mix_wht128 == qw4_hc_mix + dyn_dq_wht128_rows
                fill_sentinel(out_ref);
                fill_sentinel(out_got);
                fill_sentinel(xt_ref);
                fill_sentinel(xt_got);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    HcMixArgs mx{};
                    mx.normed = nrm.view(); mx.u = u.view(); mx.x_in = out_ref.view();
                    mx.rows = R; mx.d_model = D; mx.hc_count = hc;
                    TRY_ST(K().hc_mix(s, mx));
                    bar(s);
                    DqWhtArgs wa{};
                    wa.x = out_ref.view(); wa.xt = xt_ref.view();
                    wa.signs.mode = smode; wa.signs.bits = sbits.view(); wa.signs.seed = seed;
                    wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = out_bf16;
                    return dq.wht_rows(s, wa);
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Qw4HcMixWhtParams mp{R, D, hc, smode, uint32_t(seed), uint32_t(seed >> 32),
                                         out_bf16 ? 1u : 0u, 0u};
                    const BufferView bufs[5] = {nrm.view(), u.view(), sbits.view(), out_got.view(), xt_got.view()};
                    s.dispatch_threadgroups(p_mix_wht, D / 128u, R, 1u, 32u, 1u, 1u, bufs, 5u, &mp, sizeof(mp));
                    return Status::Ok();
                }));
                const size_t obytes = size_t(R) * D * 2u;
                const size_t xbytes = size_t(R) * D * (out_bf16 ? 2u : 4u);
                const bool ok_out = count_sentinel_u16(out_got.as<uint16_t>(), size_t(R) * D) == 0 &&
                                    same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), obytes);
                const bool ok_xt = same_bytes(xt_ref.as<uint8_t>(), xt_got.as<uint8_t>(), xbytes);
                report(ok_out && ok_xt,
                       "qw4_hc_mix_wht128 R=%u sm=%u bf16=%d == hc_mix+wht128 (out=%d, xt=%d, 0-bit)",
                       R, smode, int(out_bf16), int(ok_out), int(ok_xt));

                // 2) qw4_hc_mix_tap_wht128 == qw4_hc_mix_tap + dyn_dq_wht128_rows (with strided tap)
                fill_sentinel(out_ref);
                fill_sentinel(out_got);
                fill_sentinel(tap_ref);
                fill_sentinel(tap_got);
                fill_sentinel(xt_ref);
                fill_sentinel(xt_got);
                const uint32_t ts = (R == 1u) ? 0u : tap_stride;  // cover both default (0 -> D) and strided tap
                const uint32_t eff_ts = (ts != 0u) ? ts : D;
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    HcMixArgs mx{};
                    mx.normed = nrm.view(); mx.u = u.view(); mx.x_in = out_ref.view();
                    mx.tap = tap_ref.view(); mx.tap_stride = eff_ts;
                    mx.rows = R; mx.d_model = D; mx.hc_count = hc;
                    TRY_ST(K().hc_mix(s, mx));
                    bar(s);
                    DqWhtArgs wa{};
                    wa.x = out_ref.view(); wa.xt = xt_ref.view();
                    wa.signs.mode = smode; wa.signs.bits = sbits.view(); wa.signs.seed = seed;
                    wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = out_bf16;
                    return dq.wht_rows(s, wa);
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Qw4HcMixWhtParams mp{R, D, hc, smode, uint32_t(seed), uint32_t(seed >> 32),
                                         out_bf16 ? 1u : 0u, ts};
                    const BufferView bufs[6] = {nrm.view(), u.view(), sbits.view(), out_got.view(),
                                                tap_got.view(), xt_got.view()};
                    s.dispatch_threadgroups(p_mix_tap_wht, D / 128u, R, 1u, 32u, 1u, 1u, bufs, 6u, &mp, sizeof(mp));
                    return Status::Ok();
                }));
                bool ok_tap = true;
                for (uint32_t r = 0; r < R; ++r) {
                    const uint16_t* tr = tap_ref.as<uint16_t>() + size_t(r) * eff_ts;
                    const uint16_t* tg = tap_got.as<uint16_t>() + size_t(r) * eff_ts;
                    if (count_sentinel_u16(tg, D) != 0 || !same_bytes(tr, tg, size_t(D) * 2u)) {
                        ok_tap = false;
                        break;
                    }
                }
                const bool ok_tout = count_sentinel_u16(out_got.as<uint16_t>(), size_t(R) * D) == 0 &&
                                     same_bytes(out_ref.as<uint8_t>(), out_got.as<uint8_t>(), obytes);
                const bool ok_txt = same_bytes(xt_ref.as<uint8_t>(), xt_got.as<uint8_t>(), xbytes);
                report(ok_tout && ok_tap && ok_txt,
                       "qw4_hc_mix_tap_wht128 R=%u sm=%u bf16=%d ts=%u == hc_mix_tap+wht128 (0-bit)",
                       R, smode, int(out_bf16), eff_ts);
            }
        }
    }
}

void test_p6j_bench() {
    std::printf("\n[p6jbench] qw4_hc_mix_wht128 & qw4_hc_mix_tap_wht128 paired ABBA (D=2048, hc=4)\n");
    MetalPipeline p_mix_wht, p_mix_tap_wht;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_mix_wht128", &p_mix_wht));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_mix_tap_wht128", &p_mix_tap_wht));
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));

    const uint32_t D = 2048u, hc = 4u, Rmax = 2048u, W = hc * D;
    Buf nrm = make_buf(uint64_t(Rmax) * W * 2u);
    Buf u = make_buf(uint64_t(Rmax) * W * 2u);
    Buf sbits = make_buf((D / 32u) * 4u);
    Buf out = make_buf(uint64_t(Rmax) * D * 2u);
    Buf tap = make_buf(uint64_t(Rmax) * D * 2u);
    Buf xt = make_buf(uint64_t(Rmax) * D * 4u);
    fast_bf16(nrm.as<uint16_t>(), uint64_t(Rmax) * W, 0.8f);
    fast_bf16(u.as<uint16_t>(), uint64_t(Rmax) * W, 0.4f);
    const uint64_t seed = 0x1122334455667788ULL;

    for (uint32_t R : {1u, 16u, 64u, 512u, 2048u}) {
        const int reps = (R >= 512u) ? 4 : 32;
        const bool out_bf16 = (R >= 16u);
        const double bytes = double(R) * (2.0 * W * 2.0 + double(D) * (2.0 + (out_bf16 ? 2.0 : 4.0)));
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "qw4_hc_mix_wht128 R=%u (%s)", R, out_bf16 ? "BF16" : "F32");
        abba_pair(lbl, bytes, reps,
                  [&](MetalCommandStream& s) {
                      HcMixArgs mx{};
                      mx.normed = nrm.view(); mx.u = u.view(); mx.x_in = out.view();
                      mx.rows = R; mx.d_model = D; mx.hc_count = hc;
                      TRY_ST(K().hc_mix(s, mx));
                      bar(s);
                      DqWhtArgs wa{};
                      wa.x = out.view(); wa.xt = xt.view();
                      wa.signs.mode = 2u; wa.signs.seed = seed;
                      wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = out_bf16;
                      return dq.wht_rows(s, wa);
                  },
                  [&](MetalCommandStream& s) {
                      Qw4HcMixWhtParams mp{R, D, hc, 2u, uint32_t(seed), uint32_t(seed >> 32),
                                           out_bf16 ? 1u : 0u, 0u};
                      const BufferView bufs[5] = {nrm.view(), u.view(), sbits.view(), out.view(), xt.view()};
                      s.dispatch_threadgroups(p_mix_wht, D / 128u, R, 1u, 32u, 1u, 1u, bufs, 5u, &mp, sizeof(mp));
                      return Status::Ok();
                  });

        if (R == 16u || R == 512u || R == 2048u) {
            std::snprintf(lbl, sizeof lbl, "qw4_hc_mix_tap_wht128 R=%u (BF16)", R);
            abba_pair(lbl, bytes + double(R) * D * 2.0, reps,
                      [&](MetalCommandStream& s) {
                          HcMixArgs mx{};
                          mx.normed = nrm.view(); mx.u = u.view(); mx.x_in = out.view();
                          mx.tap = tap.view(); mx.tap_stride = D;
                          mx.rows = R; mx.d_model = D; mx.hc_count = hc;
                          TRY_ST(K().hc_mix(s, mx));
                          bar(s);
                          DqWhtArgs wa{};
                          wa.x = out.view(); wa.xt = xt.view();
                          wa.signs.mode = 2u; wa.signs.seed = seed;
                          wa.rows = R; wa.cols = D; wa.block = 128u; wa.out_bf16 = true;
                          return dq.wht_rows(s, wa);
                      },
                      [&](MetalCommandStream& s) {
                          Qw4HcMixWhtParams mp{R, D, hc, 2u, uint32_t(seed), uint32_t(seed >> 32), 1u, D};
                          const BufferView bufs[6] = {nrm.view(), u.view(), sbits.view(), out.view(),
                                                      tap.view(), xt.view()};
                          s.dispatch_threadgroups(p_mix_tap_wht, D / 128u, R, 1u, 32u, 1u, 1u, bufs, 6u, &mp, sizeof(mp));
                          return Status::Ok();
                      });
        }
    }
}

// =========================================================================================================
// Phase K / P6k decode fusions (each IEEE-strict, 0-bit identical to the path it replaces; rollback
// DYNAMO_NO_P6K_DECODE_FUSE=1 -> Qwen4KernelOpts::p6k_decode_fuse = false restores the exact previous dispatches).
//   SHIPPED : qw4_rmsnorm_v8 (uint4 8-BF16 aligned path inside rmsnorm()), qw4_hc_down_inj_gemv (W_dn + W_inj in ONE
//             launch inside hc_read_fused(), R = 2 and 8 only).
//   DROPPED (measured losers, kernels removed; every one passed 0-bit parity): R = 5..8 fused lm_head argmax at
//             NSG = 2 / 4 (0.896x-0.990x), qw4_hc_up_mix_wht128 RR = 1/2/4 and cooperative 64-TG last-arriver split
//             (0.218x-0.889x), W_dn + W_inj fusion at R = 1, 3..7 (0.984x-1.030x, range crossing 1.0).
// =========================================================================================================
Qwen4KernelOpts p6k_off_opts() {
    Qwen4KernelOpts o = m5_default_opts();
    o.p6k_decode_fuse = false;
    return o;
}

void test_p6k_norm() {
    std::printf("\n[test_p6k_norm] rmsnorm(): P6k uint4 qw4_rmsnorm_v8 route == qw4_rmsnorm (0-bit), rollback, paired ABBA\n");
    {
        MetalPipeline pv8;
        REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_rmsnorm_v8", &pv8));
    }
    struct Case {
        uint32_t rows, n_seg, L, w_len, add_one, row_pad, seg_pad, x_off16;
    };
    const Case cases[] = {
        {1, 4, 2048, 8192, 1, 0, 0, 0},  {2, 4, 2048, 8192, 1, 0, 0, 0},  {5, 4, 2048, 8192, 1, 8, 0, 0},
        {8, 4, 2048, 8192, 1, 0, 8, 0},  {16, 4, 2048, 8192, 1, 0, 0, 0}, {3, 1, 2048, 2048, 0, 0, 0, 0},
        {2, 4, 2048, 2048, 1, 16, 0, 0}, {2, 2, 4096, 8192, 1, 0, 0, 0},  {3, 6, 1024, 6144, 1, 8, 0, 0},
        {4, 8, 1024, 4096, 1, 0, 8, 0},  {7, 4, 1024, 4096, 0, 24, 0, 0},
        // un-routed (fall back to qw4_rmsnorm): short L, ragged L, odd strides, misaligned view, > 4096
        {1, 32, 128, 128, 0, 0, 0, 0},   {3, 6, 136, 816, 1, 8, 0, 0},   {2, 4, 2048, 8192, 1, 3, 0, 0},
        {2, 4, 2048, 8192, 1, 0, 0, 3},  {1, 2, 8192, 8192, 1, 0, 0, 0},  {2, 4, 2048, 8192, 1, 0, 0, 8},
    };
    const Qwen4KernelOpts on = m5_default_opts(), off = p6k_off_opts();
    for (const Case& c : cases) {
        const uint32_t xss = c.L + c.seg_pad, xrs = c.n_seg * xss + c.row_pad;
        Buf x = make_buf(uint64_t(c.rows) * xrs * 2u + 64u), wv = make_buf(uint64_t(c.w_len) * 2u + 64u);
        Buf y_ref = make_buf(uint64_t(c.rows) * xrs * 2u + 64u), y_got = make_buf(uint64_t(c.rows) * xrs * 2u + 64u);
        fast_bf16(x.as<uint16_t>(), size_t(c.rows) * xrs, 3.0f);
        fast_bf16(wv.as<uint16_t>(), c.w_len, 0.5f);
        auto enc = [&](MetalCommandStream& s, const Buf& y) {
            RmsNormArgs n{};
            n.x = x.from(uint64_t(c.x_off16) * 2u); n.w = wv.view(); n.y = y.view(); n.rows = c.rows; n.n_seg = c.n_seg;
            n.seg_len = c.L; n.x_row_stride = xrs; n.x_seg_stride = xss; n.y_row_stride = xrs; n.y_seg_stride = xss;
            n.w_len = c.w_len; n.add_one = c.add_one != 0u;
            return K().rmsnorm(s, n);
        };
        fill_sentinel(y_ref);
        fill_sentinel(y_got);
        OptsGuard g(off);
        const bool ok1 = run_frame([&](MetalCommandStream& s) { return enc(s, y_ref); }).ok();
        K().set_opts(on);
        const bool ok2 = run_frame([&](MetalCommandStream& s) { return enc(s, y_got); }).ok();
        report(ok1 && ok2 && same_bytes(y_ref.as<uint8_t>(), y_got.as<uint8_t>(), size_t(y_ref.bytes())),
               "rmsnorm P6k on == off rows=%u n_seg=%u L=%u w_len=%u add_one=%u pads=%u/%u off=%u (0-bit)", c.rows,
               c.n_seg, c.L, c.w_len, c.add_one, c.row_pad, c.seg_pad, c.x_off16);
    }
    // Paired ABBA (A = P6k on, B = off): HcRead hc_norm geometry plus the other routed shapes.
    struct Bench {
        uint32_t rows, n_seg, L, w_len;
    };
    const Bench bench[] = {{1, 4, 2048, 8192}, {2, 4, 2048, 8192}, {4, 4, 2048, 8192}, {8, 4, 2048, 8192},
                           {16, 4, 2048, 8192}, {1, 1, 2048, 2048}, {4, 1, 2048, 2048}, {1, 2, 4096, 8192},
                           {2, 8, 1024, 8192}};
    for (const Bench& b : bench) {
        const uint32_t xrs = b.n_seg * b.L;
        Buf x = make_buf(uint64_t(b.rows) * xrs * 2u), wv = make_buf(uint64_t(b.w_len) * 2u),
            y = make_buf(uint64_t(b.rows) * xrs * 2u);
        fast_bf16(x.as<uint16_t>(), size_t(b.rows) * xrs, 3.0f);
        fast_bf16(wv.as<uint16_t>(), b.w_len, 0.5f);
        char label[96];
        std::snprintf(label, sizeof label, "P6k rmsnorm_v8 R=%u n_seg=%u L=%u", b.rows, b.n_seg, b.L);
        abba_opts(label, double(b.rows) * xrs * 4.0, 300, off, on, [&](MetalCommandStream& s) {
            RmsNormArgs n{};
            n.x = x.view(); n.w = wv.view(); n.y = y.view(); n.rows = b.rows; n.n_seg = b.n_seg; n.seg_len = b.L;
            n.w_len = b.w_len; n.add_one = true;
            return K().rmsnorm(s, n);
        });
    }
}

struct P6kDownInjParams {
    uint32_t rows, k, n_dn, n_inj, x_stride, a_stride, inj_stride, hc_count;
};
static_assert(sizeof(P6kDownInjParams) == 32, "P6kDownInjParams layout");

void test_p6k_hc() {
    std::printf("\n[test_p6k_hc] HcRead W_dn + W_inj ONE launch (qw4_hc_down_inj_gemv): 0-bit vs 2 launches, rollback, paired ABBA\n");
    MetalPipeline pv[2];
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_down_inj_gemv_r4", &pv[0]));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_hc_down_inj_gemv_r8", &pv[1]));
    const uint32_t D = 2048u, hc = 4u, RANK = 256u, W = hc * D, NW = 40u, tap_stride = D * 2u;
    // p6o_hc_decode off on BOTH arms: its HcRead route does not depend on p6k, so it would otherwise hide the P6k delta.
    Qwen4KernelOpts on = m5_default_opts(), off = p6k_off_opts();
    on.p6o_hc_decode = off.p6o_hc_decode = false;
    Buf wdn = make_buf(uint64_t(NW) * RANK * W * 2u), winj = make_buf(uint64_t(NW) * hc * W * 2u),
        wup = make_buf(uint64_t(NW) * W * RANK * 2u);
    Buf x = make_buf(16u * W * 2u), wnorm = make_buf(W * 2u), normed = make_buf(16u * W * 2u);
    Buf a = make_buf(16u * RANK * 2u), d = make_buf(16u * RANK * 2u), u = make_buf(16u * W * 2u),
        inj_raw = make_buf(16u * hc * 2u);
    Buf xin_ref = make_buf(16u * D * 2u), xin_got = make_buf(16u * D * 2u), inj_ref = make_buf(16u * hc * 2u),
        inj_got = make_buf(16u * hc * 2u), a_ref = make_buf(16u * RANK * 2u), a_got = make_buf(16u * RANK * 2u),
        tap_ref = make_buf(16u * tap_stride * 2u), tap_got = make_buf(16u * tap_stride * 2u);
    fast_bf16(wdn.as<uint16_t>(), size_t(NW) * RANK * W, 0.05f);
    fast_bf16(winj.as<uint16_t>(), size_t(NW) * hc * W, 0.05f);
    fast_bf16(wup.as<uint16_t>(), size_t(NW) * W * RANK, 0.3f);
    fast_bf16(x.as<uint16_t>(), size_t(16) * W, 3.0f);
    fast_bf16(wnorm.as<uint16_t>(), W, 0.5f);

    auto hc_enc = [&](MetalCommandStream& s, uint32_t R, uint32_t wi, const Buf& xin, const Buf& inj, const Buf& aa,
                      const Buf* tap) -> Status {
        HcReadArgs h{};
        h.x = x.view(); h.w_norm = wnorm.view();
        h.w_down = wdn.at(uint64_t(wi) * RANK * W * 2u, uint64_t(RANK) * W * 2u);
        h.w_up = wup.at(uint64_t(wi) * W * RANK * 2u, uint64_t(W) * RANK * 2u);
        h.w_inj = winj.at(uint64_t(wi) * hc * W * 2u, uint64_t(hc) * W * 2u);
        h.normed = normed.view(); h.d = d.view(); h.a = aa.view(); h.u = u.view(); h.inj_raw = inj_raw.view();
        h.x_in = xin.view(); h.inj = inj.view(); h.rows = R; h.d_model = D; h.hc_count = hc; h.rank = RANK;
        if (tap) { h.tap = tap->view(); h.tap_stride = tap_stride; }
        return K().hc_read(s, h);
    };
    // End-to-end hc_read parity (a, inj, x_in, tap): P6k on == off, every R = 1..8, two weight layers, +/- tap.
    for (uint32_t R = 1u; R <= 8u; ++R) {
        for (uint32_t wi : {0u, 7u}) {
            const bool use_tap = (R & 1u) != 0u;
            fill_sentinel(xin_ref); fill_sentinel(xin_got); fill_sentinel(inj_ref); fill_sentinel(inj_got);
            fill_sentinel(a_ref); fill_sentinel(a_got); fill_sentinel(tap_ref); fill_sentinel(tap_got);
            OptsGuard g(off);
            const bool ok1 = run_frame([&](MetalCommandStream& s) {
                return hc_enc(s, R, wi, xin_ref, inj_ref, a_ref, use_tap ? &tap_ref : nullptr);
            }).ok();
            K().set_opts(on);
            const bool ok2 = run_frame([&](MetalCommandStream& s) {
                return hc_enc(s, R, wi, xin_got, inj_got, a_got, use_tap ? &tap_got : nullptr);
            }).ok();
            bool ok_t = true;
            if (use_tap) {
                for (uint32_t r = 0; r < R; ++r)
                    ok_t = ok_t && same_bytes(tap_ref.as<uint16_t>() + size_t(r) * tap_stride,
                                              tap_got.as<uint16_t>() + size_t(r) * tap_stride, size_t(D) * 2u);
            }
            const bool ok_a = same_bytes(a_ref.as<uint8_t>(), a_got.as<uint8_t>(), size_t(R) * RANK * 2u);
            const bool ok_i = same_bytes(inj_ref.as<uint8_t>(), inj_got.as<uint8_t>(), size_t(R) * hc * 2u);
            const bool ok_x = same_bytes(xin_ref.as<uint8_t>(), xin_got.as<uint8_t>(), size_t(R) * D * 2u);
            report(ok1 && ok2 && ok_a && ok_i && ok_x && ok_t,
                   "hc_read P6k on == off R=%u w=%u tap=%d (a=%d inj=%d x_in=%d tap=%d, 0-bit)", R, wi, int(use_tap),
                   int(ok_a), int(ok_i), int(ok_x), int(ok_t));
        }
    }
    // Isolated kernel (direct pipelines) vs the two bf16_gemv launches, R = 1..8 (R = 1 / 3..7 are reported, not routed).
    auto base_enc = [&](MetalCommandStream& s, uint32_t R, uint32_t wi, const Buf& aa, const Buf& inj) -> Status {
        Bf16GemvArgs g{};
        g.x = x.view(); g.w = wdn.at(uint64_t(wi) * RANK * W * 2u, uint64_t(RANK) * W * 2u); g.y = aa.view();
        g.x_stride = W; g.rows = R; g.n = RANK; g.k = W; g.hc_count = hc; g.hc_act = 1u;
        TRY_ST(K().bf16_gemv(s, g));
        g.w = winj.at(uint64_t(wi) * hc * W * 2u, uint64_t(hc) * W * 2u); g.y = inj.view(); g.n = hc; g.hc_act = 2u;
        return K().bf16_gemv(s, g);
    };
    auto cand_enc = [&](MetalCommandStream& s, uint32_t R, uint32_t wi, const Buf& aa, const Buf& inj) -> Status {
        const int v = R <= 4u ? 0 : 1;
        const uint32_t rmax = v == 0 ? 4u : 8u;
        P6kDownInjParams p{R, W, RANK, hc, W, RANK, hc, hc};
        const BufferView bufs[5] = {x.view(), wdn.at(uint64_t(wi) * RANK * W * 2u, uint64_t(RANK) * W * 2u),
                                    winj.at(uint64_t(wi) * hc * W * 2u, uint64_t(hc) * W * 2u), aa.view(), inj.view()};
        s.dispatch_threadgroups(pv[v], (RANK + hc) / 4u, (R + rmax - 1u) / rmax, 1u, 128u, 1u, 1u, bufs, 5u, &p,
                                sizeof(p));
        return Status::Ok();
    };
    OptsGuard g0(m5_default_opts());
    for (uint32_t R = 1u; R <= 8u; ++R) {
        fill_sentinel(a_ref); fill_sentinel(a_got); fill_sentinel(inj_ref); fill_sentinel(inj_got);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return base_enc(s, R, 3u, a_ref, inj_ref); }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return cand_enc(s, R, 3u, a_got, inj_got); }));
        const bool ok_a = count_sentinel_u16(a_got.as<uint16_t>(), size_t(R) * RANK) == 0 &&
                          same_bytes(a_ref.as<uint8_t>(), a_got.as<uint8_t>(), size_t(R) * RANK * 2u);
        const bool ok_i = count_sentinel_u16(inj_got.as<uint16_t>(), size_t(R) * hc) == 0 &&
                          same_bytes(inj_ref.as<uint8_t>(), inj_got.as<uint8_t>(), size_t(R) * hc * 2u);
        report(ok_a && ok_i, "qw4_hc_down_inj_gemv R=%u == bf16_gemv(a, act1) + bf16_gemv(inj, act2) (a=%d inj=%d, 0-bit)",
               R, int(ok_a), int(ok_i));
    }
    for (uint32_t R = 1u; R <= 8u; ++R) {
        uint32_t wb = 0u, wc = 0u;
        char label[96];
        std::snprintf(label, sizeof label, "P6k hc_down_inj_gemv R=%u (1 launch) vs 2 launches", R);
        abba_pair(label, double(RANK + hc) * W * 2.0, 100,
                  [&](MetalCommandStream& s) { return base_enc(s, R, wb++ % NW, a_ref, inj_ref); },
                  [&](MetalCommandStream& s) { return cand_enc(s, R, wc++ % NW, a_got, inj_got); });
    }
    // End-to-end hc_read (norm + gemv + up_mix), A = P6k on, B = off.
    for (uint32_t R = 1u; R <= 8u; ++R) {
        uint32_t wi = 0u;
        char label[96];
        std::snprintf(label, sizeof label, "P6k hc_read e2e R=%u (rmsnorm_v8 + fused gemv)", R);
        abba_opts(label, double(RANK * 2 + hc) * W * 2.0, 100, off, on, [&](MetalCommandStream& s) {
            return hc_enc(s, R, wi++ % NW, xin_ref, inj_ref, a_ref, nullptr);
        });
    }
}

void test_p6l_mtp() {
    std::printf("\n[test_p6l_mtp] qw4_mtp_embed_norm (0-bit) and qw4_copy_u4\n");
    MetalPipeline p_emb_nrm, p_copy_u4;
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_mtp_embed_norm", &p_emb_nrm));
    REQUIRE_OK(g_gpu->dev->get_pipeline("qw4_copy_u4", &p_copy_u4));

    // 1. qw4_mtp_embed_norm == embed_hc_init(hc=1) + rmsnorm(add_one=1) across R=1..16 (0-bit, D=2048)
    {
        constexpr uint32_t V = 64, D = 2048, RMAX = 16;
        std::mt19937 rng(0x6C3300u);
        Buf bem = make_buf(size_t(V) * D * 2u), bw = make_buf(size_t(D) * 2u), bids = make_buf(size_t(RMAX) * 4u);
        Buf bmid = make_buf(size_t(RMAX) * D * 2u), bref = make_buf(size_t(RMAX) * D * 2u), bgot = make_buf(size_t(RMAX) * D * 2u);
        for (size_t i = 0; i < size_t(V) * D; ++i) bem.as<uint16_t>()[i] = f2bf(float(int(rng() % 200) - 100) * 0.02f);
        for (size_t i = 0; i < D; ++i) bw.as<uint16_t>()[i] = f2bf(float(int(rng() % 100) - 50) * 0.01f);
        const int32_t edge_ids[16] = {0, 63, -1, 64, 17, 5, 31, 0, -5, 42, 11, 29, 63, 7, 100, 1};
        for (uint32_t i = 0; i < RMAX; ++i) bids.as<int32_t>()[i] = edge_ids[i];

        bool ok = true;
        for (uint32_t R : {1u, 2u, 4u, 7u, 8u, 16u}) {
            std::memset(bref.as<uint8_t>(), 0xA5, size_t(R) * D * 2u);
            std::memset(bgot.as<uint8_t>(), 0x5A, size_t(R) * D * 2u);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                EmbedArgs ea{bids.view(), bem.view(), bmid.view(), R, D, 1u, V, D};
                if (Status st = K().embed_hc_init(s, ea); !st.ok()) return st;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                RmsNormArgs na{};
                na.x = bmid.view(); na.w = bw.view(); na.y = bref.view();
                na.rows = R; na.n_seg = 1u; na.seg_len = D; na.w_len = D; na.add_one = true;
                if (Status st = K().rmsnorm(s, na); !st.ok()) return st;
                struct MtpEmbedNormParams {
                    uint32_t rows, d_model, vocab, add_one;
                    float eps;
                    uint32_t p0, p1, p2;
                } ep{R, D, V, 1u, kRmsEps, 0u, 0u, 0u};
                const BufferView eb[4] = {bids.view(), bem.view(), bw.view(), bgot.view()};
                s.dispatch_threadgroups(p_emb_nrm, 1u, R, 1u, 256u, 1u, 1u, eb, 4u, &ep, sizeof ep, 0u);
                return Status::Ok();
            }));
            ok = ok && std::memcmp(bref.as<uint8_t>(), bgot.as<uint8_t>(), size_t(R) * D * 2u) == 0;
        }
        report(ok, "qw4_mtp_embed_norm (D=%u) == embed_hc_init + rmsnorm across R=1..16 (0-bit)", D);
    }

    // 2. qw4_copy_u4: 1024 B & 16384 B bit-exact
    {
        bool copy_ok = true;
        std::mt19937 rng(0x6C4400u);
        for (uint32_t bytes : {1024u, 16384u}) {
            Buf src = make_buf(bytes), dst = make_buf(bytes);
            for (uint32_t i = 0; i < bytes / 4u; ++i) src.as<uint32_t>()[i] = rng();
            std::memset(dst.as<uint8_t>(), 0x55, bytes);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                struct CopyU4Params { uint32_t count_u4, p0, p1, p2; } cp{bytes / 16u, 0u, 0u, 0u};
                const BufferView cb[2] = {src.view(), dst.view()};
                s.dispatch_threadgroups(p_copy_u4, (cp.count_u4 + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, cb, 2u, &cp, sizeof cp, 0u);
                return Status::Ok();
            }));
            copy_ok = copy_ok && std::memcmp(src.as<uint8_t>(), dst.as<uint8_t>(), bytes) == 0;
        }
        report(copy_ok, "qw4_copy_u4: 1024B & 16384B bit-exact");
    }
}

// =========================================================================================================
// P6m decode / HC / MTP draft / sampler kernels (resolved directly by name; no host wrapper routes them yet):
//   qw4_hc_up_mix_p6m_r{1,2,4}{,_tap}      IEEE-strict, 0-bit == qw4_bf16_gemv + qw4_hc_mix == qw4_hc_up_mix
//   qw4_hc_down_inj_gemv_p6m_*             IEEE-strict, 0-bit == 2 x qw4_bf16_gemv + qw4_hc_lowrank_act
//   qw4_head_q4_shortlist_build / _argmax  -ffast-math draft head, 0-bit == full-vocab Q4 GEMV restricted to ids
//   qw4_dq_lm_head_argmax_i8_r8            IEEE-strict, 0-bit == qw4_dq_lm_head_argmax_i8 == dyn_dq_gemv_i8 + argmax
// =========================================================================================================
struct P6mShortlistParams {
    uint32_t vocab, shortlist, d, n_blocks;
};
static_assert(sizeof(P6mShortlistParams) == 16, "P6mShortlistParams layout (Qw4HeadQ4ShortlistParams)");

struct P6mDqHeadArgmaxParams {
    uint32_t N, K, G, R, x_stride, n_blocks, mode, pad0;
};
static_assert(sizeof(P6mDqHeadArgmaxParams) == 32, "P6mDqHeadArgmaxParams layout (Qw4DqHeadArgmaxParams)");
static_assert(sizeof(Qw4HcUpMixParams) == 32, "Qw4HcUpMixParams layout");
static_assert(sizeof(Qw4HeadQ4Params) == 16, "Qw4HeadQ4Params layout");

constexpr uint32_t kP6mNumUp = 4u;
constexpr uint32_t kP6mUpRt[kP6mNumUp] = {1u, 2u, 4u, 8u};
const char* const kP6mUpNames[kP6mNumUp] = {"qw4_hc_up_mix_p6m_r1", "qw4_hc_up_mix_p6m_r2", "qw4_hc_up_mix_p6m_r4",
                                            "qw4_hc_up_mix_p6m_r8"};
const char* const kP6mUpTapNames[kP6mNumUp] = {"qw4_hc_up_mix_p6m_r1_tap", "qw4_hc_up_mix_p6m_r2_tap",
                                               "qw4_hc_up_mix_p6m_r4_tap", "qw4_hc_up_mix_p6m_r8_tap"};

struct P6mDownVariant {
    const char* name;
    uint32_t    rt, sg; // row tile, simdgroups per threadgroup (tgx: 8)
};
const P6mDownVariant kP6mDown[] = {
    {"qw4_hc_down_inj_gemv_p6m_r1_s1", 1u, 1u},  {"qw4_hc_down_inj_gemv_p6m_r1_s2", 1u, 2u},
    {"qw4_hc_down_inj_gemv_p6m_r1_s4", 1u, 4u},  {"qw4_hc_down_inj_gemv_p6m_r2_s2", 2u, 2u},
    {"qw4_hc_down_inj_gemv_p6m_r2_s4", 2u, 4u},  {"qw4_hc_down_inj_gemv_p6m_r4_s2", 4u, 2u},
    {"qw4_hc_down_inj_gemv_p6m_tgx_r4", 4u, 8u}, {"qw4_hc_down_inj_gemv_p6m_tgx_r8", 8u, 8u},
};
constexpr size_t kP6mNumDown = sizeof(kP6mDown) / sizeof(kP6mDown[0]);

struct P6mHcPipes {
    MetalPipeline up[kP6mNumUp], up_tap[kP6mNumUp];
    MetalPipeline down[kP6mNumDown];
    MetalPipeline down_r4, down_r8; // existing P6k fused kernels (bench comparators)
};

Status p6m_load_hc(P6mHcPipes* pp) {
    for (uint32_t i = 0; i < kP6mNumUp; ++i) {
        TRY_ST(g_gpu->dev->get_pipeline(kP6mUpNames[i], &pp->up[i]));
        TRY_ST(g_gpu->dev->get_pipeline(kP6mUpTapNames[i], &pp->up_tap[i]));
    }
    for (size_t i = 0; i < kP6mNumDown; ++i) TRY_ST(g_gpu->dev->get_pipeline(kP6mDown[i].name, &pp->down[i]));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_hc_down_inj_gemv_r4", &pp->down_r4));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_hc_down_inj_gemv_r8", &pp->down_r8));
    return Status::Ok();
}

// qw4_hc_up_mix_p6m_r{rt}{,_tap}: grid (ceil(D / 8), ceil(rows / rt)) x 256; params at buffer 4 (plain) / 5 (tap).
void p6m_up_enc(MetalCommandStream& s, const MetalPipeline& pipe, uint32_t rt, bool tap, const Qw4HcUpMixParams& p,
                const BufferView& a, const BufferView& w, const BufferView& nrm, const BufferView& out,
                const BufferView& tp) {
    const uint32_t gx = (p.d_model + 7u) / 8u, gy = (p.rows + rt - 1u) / rt;
    if (tap) {
        const BufferView b[5] = {a, w, nrm, out, tp};
        s.dispatch_threadgroups(pipe, gx, gy, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof(p));
    } else {
        const BufferView b[4] = {a, w, nrm, out};
        s.dispatch_threadgroups(pipe, gx, gy, 1u, 256u, 1u, 1u, b, 4u, &p, sizeof(p));
    }
}

// qw4_hc_down_inj_gemv(_p6m)*: grid (ceil(N / sg), ceil(rows / rt)) x (32 * sg); params at buffer 5.
void p6m_down_enc(MetalCommandStream& s, const MetalPipeline& pipe, uint32_t rt, uint32_t sg,
                  const P6kDownInjParams& p, const BufferView& x, const BufferView& wdn, const BufferView& winj,
                  const BufferView& a, const BufferView& inj) {
    const BufferView b[5] = {x, wdn, winj, a, inj};
    s.dispatch_threadgroups(pipe, (p.n_dn + p.n_inj + sg - 1u) / sg, (p.rows + rt - 1u) / rt, 1u, 32u * sg, 1u, 1u, b,
                            5u, &p, sizeof(p));
}

void p6m_fill_bf16(uint16_t* p, size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(d(rng));
}

// Edge BF16 values (-0, +0, subnormals, large magnitudes, 1.0) planted every ~`step` elements.
void p6m_plant_edges(uint16_t* p, size_t n, size_t step, std::mt19937& rng) {
    static const uint16_t kEdges[] = {0x8000u, 0x0000u, 0x0001u, 0x8003u, 0x007Fu, 0x4700u, 0xC6FAu, 0x3F80u};
    constexpr size_t kNe = sizeof(kEdges) / sizeof(kEdges[0]);
    for (size_t i = size_t(rng()) % step; i < n; i += step) p[i] = kEdges[size_t(rng()) % kNe];
}

inline uint16_t p6m_f16_bits(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

// Random Q4 nibbles (full signed 4-bit range) and positive F16 scales in [0.002, 0.022).
void p6m_fill_q4(uint8_t* q, size_t nq, uint16_t* sc, size_t ns) {
    for (size_t i = 0; i < nq; i += 8) {
        const uint64_t v = fast_u64();
        std::memcpy(q + i, &v, std::min<size_t>(8, nq - i));
    }
    for (size_t i = 0; i < ns; ++i) sc[i] = p6m_f16_bits(0.002f + float(fast_u64() & 0xFFFFu) * (0.02f / 65536.0f));
}

// qw4_q4_better / qw4_better on the CPU: NaN loses, larger wins, ties (incl. NaN vs NaN) -> lowest id.
inline bool p6m_better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

struct P6mPick {
    int32_t id;
    float   val;
};

// Greedy pick over logits[ids[0 .. vs - 1]] (ids >= V skipped), global-id tie-break.
P6mPick p6m_ref_pick(const float* logits, const uint32_t* ids, uint32_t vs, uint32_t V) {
    float bv = std::nanf("");
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < vs; ++i) {
        const uint32_t g = ids[i];
        if (g >= V) continue;
        if (p6m_better(logits[g], g, bv, bi)) {
            bv = logits[g];
            bi = g;
        }
    }
    return P6mPick{int32_t(bi), bv};
}

struct P6mSlPipes {
    MetalPipeline build, s1[3], s2;
};

// qw4_head_q4_shortlist_build: grid ceil(V_s / 8) x 256, params at buffer 5.
void p6m_sl_build_enc(MetalCommandStream& s, const P6mSlPipes& sp, uint32_t V, uint32_t D, uint32_t vs,
                      const BufferView& q4, const BufferView& sc, const BufferView& ids, const BufferView& q4s,
                      const BufferView& scs) {
    const P6mShortlistParams p{V, vs, D, (vs + 63u) / 64u};
    const BufferView b[5] = {q4, sc, ids, q4s, scs};
    s.dispatch_threadgroups(sp.build, (vs + 7u) / 8u, 1u, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof(p));
}

// qw4_head_q4_shortlist_argmax_stage1_c{1,2,4} (grid ceil(V_s / 64) x 256, params at 6) + qw4_head_q4_argmax_stage2
// (grid 1 x 1024, Qw4HeadQ4Params at 4).
void p6m_sl_argmax_enc(MetalCommandStream& s, const P6mSlPipes& sp, uint32_t V, uint32_t D, uint32_t vs,
                       const BufferView& x, const BufferView& q4s, const BufferView& scs, const BufferView& ids,
                       const BufferView& bv, const BufferView& bi, const BufferView& oid, const BufferView& oval) {
    const uint32_t nb = (vs + 63u) / 64u;
    const uint32_t ci = D == 512u ? 0u : D == 1024u ? 1u : 2u;
    const P6mShortlistParams p{V, vs, D, nb};
    const BufferView b1[6] = {x, q4s, scs, ids, bv, bi};
    s.dispatch_threadgroups(sp.s1[ci], nb, 1u, 1u, 256u, 1u, 1u, b1, 6u, &p, sizeof(p));
    bar(s);
    const Qw4HeadQ4Params p2{V, D, D / 64u, nb};
    const BufferView b2[4] = {bv, bi, oid, oval};
    s.dispatch_threadgroups(sp.s2, 1u, 1u, 1u, 1024u, 1u, 1u, b2, 4u, &p2, sizeof(p2));
}

Status p6m_load_sl(P6mSlPipes* sp) {
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_shortlist_build", &sp->build));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_shortlist_argmax_stage1_c1", &sp->s1[0]));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_shortlist_argmax_stage1_c2", &sp->s1[1]));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_shortlist_argmax_stage1_c4", &sp->s1[2]));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_argmax_stage2", &sp->s2));
    return Status::Ok();
}

// Host n_blocks rule of dq_lm_head_argmax: LG lanes per vocab row, `slot_rows` (= NSG * NR) x 32 / LG rows per
// threadgroup. 8 for qw4_dq_lm_head_argmax_i8 / _i8_r8 / _i8_p6m_r* (NSG = 4, NR = 2); 4 for _i8_p6m_n1_r*.
uint32_t p6m_dq_nblocks(uint32_t N, uint32_t Kd, uint32_t slot_rows = 8u) {
    const uint32_t cpt = Kd / 16u;
    uint32_t lg = 8u;
    while (lg > cpt && lg > 1u) lg >>= 1;
    const uint32_t rows_tg = slot_rows * (32u / lg);
    return (N + rows_tg - 1u) / rows_tg;
}

constexpr uint32_t kP6mLmRmax[5] = {1u, 2u, 4u, 6u, 8u};
// Host routing of the single-pass family: R = 1 -> r1, 2 -> r2, 3..4 -> r4, 5..6 -> r6, >= 7 -> r8 (index into
// kP6mLmRmax); R > RMAX runs ceil(R / RMAX) row waves on tg.y.
inline uint32_t p6m_lm_route(uint32_t R) { return R <= 1u ? 0u : R == 2u ? 1u : R <= 4u ? 2u : R <= 6u ? 3u : 4u; }

struct P6mLmPipes {
    MetalPipeline r8, i8, st2;
    MetalPipeline p6m[2][5]; // [0] NR = 2 (qw4_dq_lm_head_argmax_i8_p6m_r*), [1] NR = 1 (_p6m_n1_r*); by kP6mLmRmax
};

Status p6m_load_lm(P6mLmPipes* lp) {
    TRY_ST(g_gpu->dev->get_pipeline("qw4_dq_lm_head_argmax_i8_r8", &lp->r8));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_dq_lm_head_argmax_i8", &lp->i8));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_dq_lm_head_argmax_stage2", &lp->st2));
    for (uint32_t i = 0; i < 5u; ++i) {
        char name[64];
        std::snprintf(name, sizeof name, "qw4_dq_lm_head_argmax_i8_p6m_r%u", kP6mLmRmax[i]);
        TRY_ST(g_gpu->dev->get_pipeline(name, &lp->p6m[0][i]));
        std::snprintf(name, sizeof name, "qw4_dq_lm_head_argmax_i8_p6m_n1_r%u", kP6mLmRmax[i]);
        TRY_ST(g_gpu->dev->get_pipeline(name, &lp->p6m[1][i]));
    }
    return Status::Ok();
}

// Stage 1 (`k1`, grid (n_blocks, gy) x `threads`, params at 5) + qw4_dq_lm_head_argmax_stage2 (grid R x 1024,
// params at 4).
void p6m_lm_enc(MetalCommandStream& s, const MetalPipeline& k1, uint32_t gy, const MetalPipeline& st2,
                const P6mDqHeadArgmaxParams& p, const BufferView& w, const BufferView& sc, const BufferView& xt,
                const BufferView& bv, const BufferView& bi, const BufferView& oid, const BufferView& oval,
                uint32_t threads = 256u) {
    const BufferView b1[5] = {w, sc, xt, bv, bi};
    s.dispatch_threadgroups(k1, p.n_blocks, gy, 1u, threads, 1u, 1u, b1, 5u, &p, sizeof(p));
    bar(s);
    const BufferView b2[4] = {bv, bi, oid, oval};
    s.dispatch_threadgroups(st2, p.R, 1u, 1u, 1024u, 1u, 1u, b2, 4u, &p, sizeof(p));
}

// ---------------------------------------------------------------------------------------------------------
// test_p6m_hc: qw4_hc_up_mix_p6m_* and qw4_hc_down_inj_gemv_p6m_* G0 0-bit parity, property shapes, rows-exact.
// ---------------------------------------------------------------------------------------------------------
void test_p6m_hc() {
    std::printf("\n[test_p6m_hc] P6m qw4_hc_up_mix_p6m_r{1,2,4,8}{,_tap} & qw4_hc_down_inj_gemv_p6m_*: G0 0-bit parity\n");
    P6mHcPipes pp;
    REQUIRE_OK(p6m_load_hc(&pp));
    {
        bool ok = true;
        for (uint32_t i = 0; i < kP6mNumUp; ++i)
            ok = ok && pp.up[i].max_threads_per_threadgroup >= 256u && pp.up_tap[i].max_threads_per_threadgroup >= 256u;
        for (size_t i = 0; i < kP6mNumDown; ++i) ok = ok && pp.down[i].max_threads_per_threadgroup >= 32u * kP6mDown[i].sg;
        report(ok, "P6m HC pipelines admit their threadgroup widths (hc_up_mix_p6m 256, down_inj_p6m 32 * SG)");
    }
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364D48u);

    // ---- 1. qw4_hc_up_mix_p6m_r{1,2,4,8}{,_tap} ----
    // Paths: rank 256 + a_stride % 8 == 0 -> fast path; rank / 8 <= MAX_KV (64; 32 for r8) -> staged; else direct.
    struct UpCase {
        const char* name;
        uint32_t    D, hc, rank, as, ns, os, ts;
        bool        tap_default; // p._pad0 = 0 (tap stride = D; requires ts == D)
    };
    const UpCase cases[] = {
        {"qwen4-35b (fast)", 2048u, 4u, 256u, 256u, 8192u, 2048u, 2048u, true},
        {"35b-strided (fast)", 2048u, 4u, 256u, 264u, 8192u + 64u, 2048u + 32u, 3u * 2048u, false},
        {"D200-hc3-r64 (staged)", 200u, 3u, 64u, 64u, 600u, 200u, 600u, false},
        {"D40-r128 (staged)", 40u, 4u, 128u, 136u, 160u, 40u, 40u, true},
        {"D256-r512 (r8 direct)", 256u, 4u, 512u, 520u, 1032u, 264u, 256u, true},
        {"D136-r520 (direct)", 136u, 2u, 520u, 528u, 272u, 136u, 408u, false},
        {"D96-r2048 (direct)", 96u, 4u, 2048u, 2048u, 384u, 96u, 96u, true},
        {"D64-hc5 odd a_stride", 64u, 5u, 256u, 259u, 320u, 64u, 192u, false},
        {"D72-r1040 odd a_stride", 72u, 2u, 1040u, 1043u, 150u, 80u, 72u, true},
    };
    constexpr uint32_t RM = 16u;
    for (const UpCase& c : cases) {
        const uint32_t W = c.hc * c.D;
        const bool gemv_ref = (c.as % 8u) == 0u; // bf16_gemv needs x_stride % 8 == 0
        Buf a = make_buf(uint64_t(RM) * c.as * 2u + 64u), w = make_buf(uint64_t(W) * c.rank * 2u);
        Buf nrm = make_buf(uint64_t(RM) * c.ns * 2u), u = make_buf(uint64_t(RM) * W * 2u);
        Buf o_ref = make_buf(uint64_t(RM) * c.os * 2u), o_up = make_buf(uint64_t(RM) * c.os * 2u),
            o_got = make_buf(uint64_t(RM) * c.os * 2u);
        Buf t_ref = make_buf(uint64_t(RM) * c.ts * 2u), t_up = make_buf(uint64_t(RM) * c.ts * 2u),
            t_got = make_buf(uint64_t(RM) * c.ts * 2u);
        p6m_fill_bf16(a.as<uint16_t>(), size_t(RM) * c.as, rng, -1.5f, 3.0f);
        p6m_fill_bf16(w.as<uint16_t>(), size_t(W) * c.rank, rng, -0.08f, 0.08f);
        p6m_fill_bf16(nrm.as<uint16_t>(), size_t(RM) * c.ns, rng, -3.0f, 3.0f);
        p6m_plant_edges(a.as<uint16_t>(), size_t(RM) * c.as, 29u, rng);
        p6m_plant_edges(nrm.as<uint16_t>(), size_t(RM) * c.ns, 41u, rng);

        auto ref_unfused = [&](MetalCommandStream& s, uint32_t R, bool tap) -> Status {
            Bf16GemvArgs g{};
            g.x = a.view(); g.w = w.view(); g.y = u.view();
            g.rows = R; g.n = W; g.k = c.rank; g.x_stride = c.as; g.y_stride = W;
            TRY_ST(K().bf16_gemv(s, g));
            bar(s);
            HcMixArgs mx{};
            mx.normed = nrm.view(); mx.u = u.view(); mx.x_in = o_ref.view();
            mx.rows = R; mx.d_model = c.D; mx.hc_count = c.hc;
            mx.n_row_stride = c.ns; mx.u_row_stride = W; mx.out_stride = c.os;
            if (tap) { mx.tap = t_ref.view(); mx.tap_stride = c.ts; }
            return K().hc_mix(s, mx);
        };
        auto ref_fused = [&](MetalCommandStream& s, uint32_t R, bool tap) -> Status {
            HcUpMixArgs m{};
            m.a = a.view(); m.w_up = w.view(); m.normed = nrm.view(); m.x_in = o_up.view();
            m.rows = R; m.d_model = c.D; m.hc_count = c.hc; m.rank = c.rank;
            m.a_stride = c.as; m.n_row_stride = c.ns; m.out_stride = c.os;
            if (tap) { m.tap = t_up.view(); m.tap_stride = c.ts; }
            return K().hc_up_mix(s, m);
        };
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            for (int ti = 0; ti < 2; ++ti) {
                const bool tap = ti != 0;
                fill_sentinel(o_ref); fill_sentinel(o_up); fill_sentinel(t_ref); fill_sentinel(t_up);
                const bool ok_r1 = !gemv_ref || run_frame([&](MetalCommandStream& s) { return ref_unfused(s, R, tap); }).ok();
                const bool ok_r2 = run_frame([&](MetalCommandStream& s) { return ref_fused(s, R, tap); }).ok();
                uint32_t mask = 0;
                for (uint32_t v = 0; v < kP6mNumUp; ++v) {
                    fill_sentinel(o_got); fill_sentinel(t_got);
                    const Qw4HcUpMixParams p{R, c.D, c.hc, c.rank, c.as, c.ns, c.os,
                                             tap ? (c.tap_default ? 0u : c.ts) : 0u};
                    bool ok = ok_r1 && ok_r2 && run_frame([&](MetalCommandStream& s) {
                        p6m_up_enc(s, tap ? pp.up_tap[v] : pp.up[v], kP6mUpRt[v], tap, p, a.view(), w.view(), nrm.view(),
                                   o_got.view(), t_got.view());
                        return Status::Ok();
                    }).ok();
                    for (uint32_t r = 0; r < R && ok; ++r) {
                        const uint16_t* g = o_got.as<uint16_t>() + size_t(r) * c.os;
                        ok = count_sentinel_u16(g, c.D) == 0 &&
                             same_bytes(g, o_up.as<uint16_t>() + size_t(r) * c.os, size_t(c.D) * 2u) &&
                             (!gemv_ref || same_bytes(g, o_ref.as<uint16_t>() + size_t(r) * c.os, size_t(c.D) * 2u));
                        if (tap) {
                            const uint16_t* tg = t_got.as<uint16_t>() + size_t(r) * c.ts;
                            ok = ok && count_sentinel_u16(tg, c.D) == 0 &&
                                 same_bytes(tg, t_up.as<uint16_t>() + size_t(r) * c.ts, size_t(c.D) * 2u) &&
                                 (!gemv_ref || same_bytes(tg, t_ref.as<uint16_t>() + size_t(r) * c.ts, size_t(c.D) * 2u));
                        }
                    }
                    // Nothing written past row R - 1.
                    const size_t tail = size_t(RM - R) * c.os;
                    ok = ok && count_sentinel_u16(o_got.as<uint16_t>() + size_t(R) * c.os, tail) == tail;
                    if (ok) mask |= 1u << v;
                }
                report(mask == 15u, "hc_up_mix_p6m %-24s R=%2u tap=%d: r1/r2/r4/r8 == %s (pass mask %u/15, 0-bit)", c.name, R,
                       int(tap), gemv_ref ? "bf16_gemv+hc_mix AND hc_up_mix" : "hc_up_mix (ua)", mask);
            }
        }
        // Bitwise rows-exact (real geometry): row r of an 8-row launch == a 1-row launch on row r.
        if (&c == &cases[0]) {
            for (uint32_t v = 0; v < kP6mNumUp; ++v) {
                fill_sentinel(o_got); fill_sentinel(o_up);
                const Qw4HcUpMixParams p8{8u, c.D, c.hc, c.rank, c.as, c.ns, c.os, 0u};
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6m_up_enc(s, pp.up[v], kP6mUpRt[v], false, p8, a.view(), w.view(), nrm.view(), o_got.view(),
                               o_got.view());
                    return Status::Ok();
                }));
                const Qw4HcUpMixParams p1{1u, c.D, c.hc, c.rank, c.as, c.ns, c.os, 0u};
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    for (uint32_t r = 0; r < 8u; ++r) {
                        p6m_up_enc(s, pp.up[v], kP6mUpRt[v], false, p1, a.from(uint64_t(r) * c.as * 2u), w.view(),
                                   nrm.from(uint64_t(r) * c.ns * 2u), o_up.from(uint64_t(r) * c.os * 2u),
                                   o_up.from(uint64_t(r) * c.os * 2u));
                    }
                    return Status::Ok();
                }));
                bool ok = true;
                for (uint32_t r = 0; r < 8u; ++r) {
                    const uint16_t* g8 = o_got.as<uint16_t>() + size_t(r) * c.os;
                    ok = ok && count_sentinel_u16(g8, c.D) == 0 &&
                         same_bytes(g8, o_up.as<uint16_t>() + size_t(r) * c.os, size_t(c.D) * 2u);
                }
                report(ok, "hc_up_mix_p6m_r%u rows-exact: row r of R=8 == 1-row launch on row r (0-bit, r = 0..7)",
                       kP6mUpRt[v]);
            }
        }
    }

    // ---- 2. qw4_hc_down_inj_gemv_p6m_* vs qw4_bf16_gemv (W_dn) + qw4_bf16_gemv (W_inj) + qw4_hc_lowrank_act ----
    struct DnCase {
        const char* name;
        uint32_t    k, n_dn, n_inj, xs, as, is; // hc_count = n_inj
    };
    const DnCase dcases[] = {
        {"qwen4-35b", 8192u, 256u, 4u, 8192u, 256u, 4u},
        {"K2048-N253 strided", 2048u, 250u, 3u, 2088u, 264u, 7u},
        {"K1000-N42", 1000u, 37u, 5u, 1008u, 40u, 5u},
        {"K4104-N131 strided", 4104u, 129u, 2u, 4112u, 130u, 3u},
    };
    for (const DnCase& c : dcases) {
        Buf x = make_buf(uint64_t(RM) * c.xs * 2u), wdn = make_buf(uint64_t(c.n_dn) * c.k * 2u),
            winj = make_buf(uint64_t(c.n_inj) * c.k * 2u);
        Buf dd = make_buf(uint64_t(RM) * c.n_dn * 2u), raw = make_buf(uint64_t(RM) * c.n_inj * 2u);
        Buf a_ref = make_buf(uint64_t(RM) * c.as * 2u), a_got = make_buf(uint64_t(RM) * c.as * 2u),
            i_ref = make_buf(uint64_t(RM) * c.is * 2u), i_got = make_buf(uint64_t(RM) * c.is * 2u);
        p6m_fill_bf16(x.as<uint16_t>(), size_t(RM) * c.xs, rng, -3.0f, 3.0f);
        p6m_fill_bf16(wdn.as<uint16_t>(), size_t(c.n_dn) * c.k, rng, -0.05f, 0.05f);
        p6m_fill_bf16(winj.as<uint16_t>(), size_t(c.n_inj) * c.k, rng, -0.05f, 0.05f);
        p6m_plant_edges(x.as<uint16_t>(), size_t(RM) * c.xs, 53u, rng);
        p6m_plant_edges(wdn.as<uint16_t>(), size_t(c.n_dn) * c.k, 997u, rng);

        auto ref_enc = [&](MetalCommandStream& s, uint32_t R) -> Status {
            Bf16GemvArgs g{};
            g.x = x.view(); g.w = wdn.view(); g.y = dd.view();
            g.rows = R; g.n = c.n_dn; g.k = c.k; g.x_stride = c.xs; g.y_stride = c.n_dn;
            TRY_ST(K().bf16_gemv(s, g));
            g.w = winj.view(); g.y = raw.view(); g.n = c.n_inj; g.y_stride = c.n_inj;
            TRY_ST(K().bf16_gemv(s, g));
            bar(s);
            HcLowrankActArgs h{};
            h.d = dd.view(); h.a = a_ref.view(); h.inj_raw = raw.view(); h.inj = i_ref.view();
            h.rows = R; h.rank = c.n_dn; h.hc_count = c.n_inj; h.d_stride = c.n_dn; h.a_stride = c.as;
            h.inj_in_stride = c.n_inj; h.inj_out_stride = c.is; h.has_inj = true;
            return K().hc_lowrank_act(s, h);
        };
        auto rows_equal = [&](uint32_t R, const Buf& ga, const Buf& ra, const Buf& gi, const Buf& ri) {
            bool ok = true;
            for (uint32_t r = 0; r < R && ok; ++r) {
                const uint16_t* pa = ga.as<uint16_t>() + size_t(r) * c.as;
                const uint16_t* pi = gi.as<uint16_t>() + size_t(r) * c.is;
                ok = count_sentinel_u16(pa, c.n_dn) == 0 && count_sentinel_u16(pi, c.n_inj) == 0 &&
                     same_bytes(pa, ra.as<uint16_t>() + size_t(r) * c.as, size_t(c.n_dn) * 2u) &&
                     same_bytes(pi, ri.as<uint16_t>() + size_t(r) * c.is, size_t(c.n_inj) * 2u);
            }
            return ok;
        };
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            fill_sentinel(a_ref); fill_sentinel(i_ref);
            const bool ok_ref = run_frame([&](MetalCommandStream& s) { return ref_enc(s, R); }).ok();
            uint32_t mask = 0;
            for (size_t v = 0; v < kP6mNumDown; ++v) {
                fill_sentinel(a_got); fill_sentinel(i_got);
                const P6kDownInjParams p{R, c.k, c.n_dn, c.n_inj, c.xs, c.as, c.is, c.n_inj};
                const bool ran = run_frame([&](MetalCommandStream& s) {
                    p6m_down_enc(s, pp.down[v], kP6mDown[v].rt, kP6mDown[v].sg, p, x.view(), wdn.view(), winj.view(),
                                 a_got.view(), i_got.view());
                    return Status::Ok();
                }).ok();
                if (ok_ref && ran && rows_equal(R, a_got, a_ref, i_got, i_ref)) mask |= 1u << v;
            }
            const uint32_t all = (1u << kP6mNumDown) - 1u;
            report(mask == all,
                   "hc_down_inj_gemv_p6m %-18s R=%2u: r1_s1/r1_s2/r1_s4/r2_s2/r2_s4/r4_s2/tgx_r4/tgx_r8 == 2 x bf16_gemv "
                   "+ hc_lowrank_act (pass mask 0x%02X/0x%02X, 0-bit)", c.name, R, mask, all);
        }
        // Bitwise rows-exact (real geometry): row r of an 8-row launch == a 1-row launch on row r, every variant.
        if (&c == &dcases[0]) {
            uint32_t mask = 0;
            for (size_t v = 0; v < kP6mNumDown; ++v) {
                fill_sentinel(a_got); fill_sentinel(i_got); fill_sentinel(a_ref); fill_sentinel(i_ref);
                const P6kDownInjParams p8{8u, c.k, c.n_dn, c.n_inj, c.xs, c.as, c.is, c.n_inj};
                const P6kDownInjParams p1{1u, c.k, c.n_dn, c.n_inj, c.xs, c.as, c.is, c.n_inj};
                const bool ran = run_frame([&](MetalCommandStream& s) {
                    p6m_down_enc(s, pp.down[v], kP6mDown[v].rt, kP6mDown[v].sg, p8, x.view(), wdn.view(), winj.view(),
                                 a_got.view(), i_got.view());
                    for (uint32_t r = 0; r < 8u; ++r) {
                        p6m_down_enc(s, pp.down[v], kP6mDown[v].rt, kP6mDown[v].sg, p1,
                                     x.from(uint64_t(r) * c.xs * 2u), wdn.view(), winj.view(),
                                     a_ref.from(uint64_t(r) * c.as * 2u), i_ref.from(uint64_t(r) * c.is * 2u));
                    }
                    return Status::Ok();
                }).ok();
                if (ran && rows_equal(8u, a_got, a_ref, i_got, i_ref)) mask |= 1u << v;
            }
            report(mask == (1u << kP6mNumDown) - 1u,
                   "hc_down_inj_gemv_p6m rows-exact: row r of R=8 == 1-row launch on row r, all %zu variants (mask 0x%02X, "
                   "0-bit)", kP6mNumDown, mask);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// test_p6m_shortlist: qw4_head_q4_shortlist_build + qw4_head_q4_shortlist_argmax_stage1_c{1,2,4} + stage 2.
// Reference: full-vocab qw4_head_q4_gemv (rows = 1) logits, CPU greedy pick over the shortlisted GLOBAL ids.
// ---------------------------------------------------------------------------------------------------------
void test_p6m_shortlist() {
    std::printf("\n[test_p6m_shortlist] P6m contiguous-shortlist Q4-g64 MTP draft argmax (0-bit == full Q4 GEMV over ids)\n");
    P6mSlPipes sp;
    REQUIRE_OK(p6m_load_sl(&sp));
    report(sp.build.max_threads_per_threadgroup >= 256u && sp.s1[0].max_threads_per_threadgroup >= 256u &&
               sp.s1[1].max_threads_per_threadgroup >= 256u && sp.s1[2].max_threads_per_threadgroup >= 256u &&
               sp.s2.max_threads_per_threadgroup >= 1024u,
           "shortlist pipelines admit 256 (build / stage 1) and 1024 (stage 2) threads");
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364D53u);
    const uint32_t V = 248320u, VSMAX = 65536u;
    uint32_t prop_trials = 0, prop_pass = 0;
    for (uint32_t ci = 0; ci < 3u; ++ci) {
        const uint32_t D = 512u << ci, G = D / 64u, RB = D / 2u;
        Buf q4 = make_buf(head_q4_bytes(V, D)), sc = make_buf(head_q4_scale_bytes(V, D));
        p6m_fill_q4(q4.as<uint8_t>(), size_t(head_q4_bytes(V, D)), sc.as<uint16_t>(), size_t(V) * G);
        Buf q4s = make_buf(head_q4_bytes(VSMAX, D)), scs = make_buf(head_q4_scale_bytes(VSMAX, D));
        Buf ids = make_buf(uint64_t(VSMAX) * 4u), x = make_buf(uint64_t(D) * 2u), logits = make_buf(uint64_t(V) * 4u);
        Buf bv = make_buf(uint64_t(VSMAX / 64u) * 4u), bi = make_buf(uint64_t(VSMAX / 64u) * 4u), oid = make_buf(16u),
            oval = make_buf(16u);
        std::vector<uint32_t> perm(V);
        std::iota(perm.begin(), perm.end(), 0u);
        std::shuffle(perm.begin(), perm.end(), rng);
        uint32_t* ip = ids.as<uint32_t>();

        auto set_x = [&](float lo, float hi) { p6m_fill_bf16(x.as<uint16_t>(), D, rng, lo, hi); };
        auto ref_logits = [&]() {
            return run_frame([&](MetalCommandStream& s) {
                HeadQ4GemvArgs ga{x.view(), q4.view(), sc.view(), logits.view(), 1u, V, D};
                return K().head_q4_gemv(s, ga);
            }).ok();
        };
        auto run_sl = [&](uint32_t vs) {
            fill_sentinel(oid); fill_sentinel(oval); fill_sentinel(bi);
            return run_frame([&](MetalCommandStream& s) {
                p6m_sl_build_enc(s, sp, V, D, vs, q4.view(), sc.view(), ids.view(), q4s.view(), scs.view());
                bar(s);
                p6m_sl_argmax_enc(s, sp, V, D, vs, x.view(), q4s.view(), scs.view(), ids.view(), bv.view(), bi.view(),
                                  oid.view(), oval.view());
                return Status::Ok();
            }).ok();
        };
        // bits: compare the winning logit bit-exactly (NaN == NaN); else by value (zero-tie cases).
        auto matches = [&](uint32_t vs, bool bits, P6mPick* out_ref) {
            const P6mPick ref = p6m_ref_pick(logits.as<float>(), ip, vs, V);
            const int32_t gid = oid.as<int32_t>()[0];
            const float gv = oval.as<float>()[0];
            const bool vok = (std::isnan(ref.val) && std::isnan(gv)) ||
                             (bits ? std::memcmp(&ref.val, &gv, 4) == 0 : ref.val == gv);
            if (out_ref) *out_ref = ref;
            if (gid != ref.id || !vok)
                std::printf("    mismatch D=%u V_s=%u: gpu (%d, %.9g) vs ref (%d, %.9g)\n", D, vs, gid, double(gv),
                            ref.id, double(ref.val));
            return gid == ref.id && vok;
        };

        // (a) Build bit-exactness: unsorted ids, out-of-range ids -> zero rows.
        for (uint32_t vs : {1u, 63u, 64u, 65u, 1023u, 32768u, 65536u}) {
            for (uint32_t i = 0; i < vs; ++i) ip[i] = perm[i];
            if (vs >= 64u) {
                ip[3] = V + 5u;
                ip[vs - 1u] = 0xFFFFFFFFu;
            }
            fill_sentinel(q4s); fill_sentinel(scs);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6m_sl_build_enc(s, sp, V, D, vs, q4.view(), sc.view(), ids.view(), q4s.view(), scs.view());
                return Status::Ok();
            }));
            size_t bad = 0, zero_rows = 0;
            const std::vector<uint8_t> zq(RB, 0u);
            const std::vector<uint16_t> zs(G, 0u);
            for (uint32_t i = 0; i < vs; ++i) {
                const uint8_t* gq = q4s.as<uint8_t>() + size_t(i) * RB;
                const uint16_t* gs = scs.as<uint16_t>() + size_t(i) * G;
                if (ip[i] < V) {
                    bad += !same_bytes(gq, q4.as<uint8_t>() + size_t(ip[i]) * RB, RB) ||
                           !same_bytes(gs, sc.as<uint16_t>() + size_t(ip[i]) * G, size_t(G) * 2u);
                } else {
                    ++zero_rows;
                    bad += !same_bytes(gq, zq.data(), RB) || !same_bytes(gs, zs.data(), size_t(G) * 2u);
                }
            }
            report(bad == 0, "shortlist_build D=%u V_s=%u (unsorted ids, %zu out-of-range -> zero rows): %zu bad rows "
                             "(bit-exact gather)", D, vs, zero_rows, bad);
        }

        // (b) Argmax parity on unsorted perm prefixes (V_s % 64 != 0 included; one out-of-range id when V_s >= 64).
        set_x(-1.0f, 1.0f);
        REQUIRE_OK(ref_logits() ? Status::Ok() : Status::Err(ErrorCode::BackendError, "head_q4_gemv reference failed"));
        for (uint32_t vs : {1u, 37u, 64u, 65u, 500u, 4099u, 32768u, 65536u}) {
            for (uint32_t i = 0; i < vs; ++i) ip[i] = perm[(i * 7u + ci) % V];
            if (vs >= 64u) ip[3] = V + 5u;
            const bool ran = run_sl(vs);
            report(ran && matches(vs, true, nullptr),
                   "shortlist_argmax_stage1_c%u + stage2 D=%u V=%u V_s=%u == full Q4 GEMV over shortlisted ids "
                   "(id + logit, 0-bit)", 1u << ci, D, V, vs);
        }

        // (c) Randomised property trials: random V_s, unsorted ids, ~3% invalid ids, signed / one-signed activations.
        for (uint32_t t = 0; t < 17u; ++t) {
            const uint32_t vs = 1u + uint32_t(rng() % 6000u);
            const uint32_t start = uint32_t(rng() % (V - vs));
            for (uint32_t i = 0; i < vs; ++i) ip[i] = (rng() % 33u == 0u) ? V + uint32_t(rng() % 1000u) : perm[start + i];
            const uint32_t mode = t % 3u;
            const float amp = 0.25f + float(rng() % 8u);
            set_x(mode == 1u ? 0.0f : -amp, mode == 2u ? 0.0f : amp);
            ++prop_trials;
            if (ref_logits() && run_sl(vs) && matches(vs, true, nullptr)) ++prop_pass;
        }

        // (d) Edge cases (D = 2048): global-id tie-break, NaN scales, all-NaN, zero ties, all-invalid shortlist.
        if (D == 2048u) {
            const uint32_t plant_gid[3] = {90000u, 1234u, 45000u}, plant_pos[3] = {5u, 199u, 777u};
            std::vector<uint32_t> pool;
            pool.reserve(V);
            for (uint32_t g : perm)
                if (g != plant_gid[0] && g != plant_gid[1] && g != plant_gid[2]) pool.push_back(g);
            set_x(-1.0f, 1.0f);
            const uint16_t* xp = x.as<uint16_t>();
            // Row gid := sign * 7 * sign(x) nibbles, every group scale = `scale_bits`.
            auto plant_row = [&](uint32_t gid, int sign, uint16_t scale_bits) {
                uint8_t* qr = q4.as<uint8_t>() + size_t(gid) * RB;
                for (uint32_t i = 0; i < RB; ++i) {
                    uint8_t byte = 0;
                    for (uint32_t h = 0; h < 2u; ++h) {
                        const bool pos = (bf2f(xp[2u * i + h]) >= 0.0f) == (sign > 0);
                        byte |= uint8_t((pos ? 0x7u : 0x9u) << (4u * h)); // +7 | -7
                    }
                    qr[i] = byte;
                }
                for (uint32_t g = 0; g < G; ++g) sc.as<uint16_t>()[size_t(gid) * G + g] = scale_bits;
            };
            const uint32_t vs = 1024u;
            for (uint32_t i = 0; i < vs; ++i) ip[i] = pool[i];
            for (int k = 0; k < 3; ++k) {
                ip[plant_pos[k]] = plant_gid[k];
                plant_row(plant_gid[k], +1, 0x3800u); // scale 0.5: identical rows, far above the random bulk
            }
            P6mPick ref{};
            bool ok = ref_logits() && run_sl(vs) && matches(vs, true, &ref);
            report(ok && oid.as<int32_t>()[0] == 1234,
                   "shortlist tie-break: identical rows gid 90000 / 1234 / 45000 at shortlist pos 5 / 199 / 777 -> "
                   "winner %d (want 1234 = lowest GLOBAL id, not lowest shortlist index)", oid.as<int32_t>()[0]);
            // NaN scale on the would-be winner: it must lose to every finite score.
            sc.as<uint16_t>()[size_t(1234) * G] = 0x7E00u;
            ok = ref_logits() && run_sl(vs) && matches(vs, true, &ref);
            report(ok && oid.as<int32_t>()[0] == 45000,
                   "shortlist NaN scale: gid 1234 NaN -> winner %d (want 45000), == reference", oid.as<int32_t>()[0]);
            // All-NaN shortlist: NaN vs NaN breaks by lowest id -> (min gid, NaN).
            {
                const uint32_t n = 37u;
                uint32_t mn = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < n; ++i) {
                    ip[i] = pool[2000u + i];
                    mn = std::min(mn, ip[i]);
                    sc.as<uint16_t>()[size_t(ip[i]) * G] = 0x7E00u;
                }
                ok = ref_logits() && run_sl(n) && matches(n, true, &ref);
                report(ok && oid.as<int32_t>()[0] == int32_t(mn) && std::isnan(oval.as<float>()[0]),
                       "shortlist all-NaN (V_s=37): (%d, NaN=%d) == (lowest gid %u, NaN)", oid.as<int32_t>()[0],
                       int(std::isnan(oval.as<float>()[0])), mn);
            }
            // Zero ties: 25 rows with zero scales (logit exactly 0) + 25 strongly negative rows -> lowest zero gid.
            {
                const uint32_t n = 50u;
                uint32_t mn = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < n; ++i) {
                    ip[i] = pool[3000u + i];
                    if (i < 25u) {
                        for (uint32_t g = 0; g < G; ++g) sc.as<uint16_t>()[size_t(ip[i]) * G + g] = 0u;
                        mn = std::min(mn, ip[i]);
                    } else {
                        plant_row(ip[i], -1, 0x3800u);
                    }
                }
                ok = ref_logits() && run_sl(n) && matches(n, false, &ref);
                report(ok && oid.as<int32_t>()[0] == int32_t(mn) && oval.as<float>()[0] == 0.0f,
                       "shortlist zero ties (25 x logit 0, 25 negative): winner %d == lowest zero-row gid %u, value 0",
                       oid.as<int32_t>()[0], mn);
            }
            // Every shortlisted id out of range: no candidate -> (-1, NaN).
            {
                for (uint32_t i = 0; i < 10u; ++i) ip[i] = V + i * 3u;
                ok = run_sl(10u);
                report(ok && oid.as<int32_t>()[0] == -1 && std::isnan(oval.as<float>()[0]),
                       "shortlist with only out-of-range ids -> (%d, NaN=%d) (want -1, NaN)", oid.as<int32_t>()[0],
                       int(std::isnan(oval.as<float>()[0])));
            }
            // Host-wrapper ABI property test (head_q4_shortlist_build / _argmax): shortlist != D (both < D and > D).
            {
                p6m_fill_q4(q4.as<uint8_t>(), size_t(head_q4_bytes(V, D)), sc.as<uint16_t>(), size_t(V) * G);
                const uint32_t cases[] = {17u, D - 64u, D + 129u, 4096u, 32768u};
                uint32_t hw_pass = 0u, hw_tot = 0u;
                for (uint32_t vs_case : cases) {
                    ++hw_tot;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (uint32_t i = 0; i < vs_case; ++i) ip[i] = perm[i];
                    set_x(-1.0f, 1.0f);
                    fill_sentinel(oid);
                    fill_sentinel(oval);
                    fill_sentinel(bi);
                    const bool ran = ref_logits() &&
                        run_frame([&](MetalCommandStream& s) {
                            HeadQ4ShortlistBuildArgs sb{
                                q4.view(), sc.view(), ids.view(), q4s.view(), scs.view(), V, D, vs_case};
                            TRY_ST(K().head_q4_shortlist_build(s, sb));
                            bar(s);
                            HeadQ4ShortlistArgmaxArgs qa{
                                x.view(), q4s.view(), scs.view(), ids.view(), bv.view(), bi.view(),
                                oid.view(), oval.view(), V, D, vs_case};
                            return K().head_q4_shortlist_argmax(s, qa);
                        }).ok();
                    P6mPick ref{};
                    if (ran && matches(vs_case, true, &ref)) ++hw_pass;
                }
                report(hw_pass == hw_tot,
                       "shortlist host-wrapper ABI property (D=%u, shortlist != D): %u / %u 0-bit",
                       D, hw_pass, hw_tot);
            }
        }
    }
    report(prop_pass == prop_trials, "shortlist property trials (random V_s <= 6000, unsorted ids, invalid ids, D = "
                                     "512 / 1024 / 2048): %u / %u 0-bit", prop_pass, prop_trials);
}

// ---------------------------------------------------------------------------------------------------------
// test_p6m_lm_head: qw4_dq_lm_head_argmax_i8_r8 + stage 2 vs (A) qw4_dq_lm_head_argmax_i8 + stage 2 (always) and
// (B) dyn_dq_gemv_i8 + qw4_argmax (0-bit claim where the production GEMV runs split_k = sg_split = 1).
// ---------------------------------------------------------------------------------------------------------
void test_p6m_lm_head() {
    std::printf("\n[test_p6m_lm_head] P6m qw4_dq_lm_head_argmax_i8_r8 (2D, R_TILE = 2) & single-pass i8_p6m{,_n1}_r* "
                "(0-bit == fused i8 == gemv + argmax)\n");
    P6mLmPipes lp;
    REQUIRE_OK(p6m_load_lm(&lp));
    {
        bool ok = lp.r8.max_threads_per_threadgroup >= 256u && lp.st2.max_threads_per_threadgroup >= 1024u;
        for (uint32_t nri = 0; nri < 2u; ++nri)
            for (uint32_t i = 0; i < 5u; ++i) ok = ok && lp.p6m[nri][i].max_threads_per_threadgroup >= 128u;
        report(ok, "qw4_dq_lm_head_argmax_i8_r8 admits 256 threads, i8_p6m{,_n1}_r{1,2,4,6,8} 128, stage 2 1024");
    }
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364D4Cu);
    constexpr uint32_t RM = 16u;

    struct Shape {
        uint32_t N, k, G, xs;
    };
    // Fill weights / scales / x~; plant rows {17, 19, 137, N - 3} identical and maximal for row 0, a NaN scale on
    // row 5 and (R >= 3) an all-zero x~ row 2 (every logit +0 -> lowest id 0 must win; NaN row 5 must lose).
    auto fill = [&](const Shape& sh, bool bf, const Buf& w, const Buf& sc, const Buf& xt, bool refill_w) {
        const uint32_t KG = sh.k / sh.G;
        float* xp = xt.as<float>();
        if (refill_w) {
            std::uniform_real_distribution<float> fx(-1.5f, 1.5f);
            for (size_t i = 0; i < size_t(RM) * sh.xs; ++i) xp[i] = fx(rng);
            for (uint32_t k = 0; k < sh.xs; ++k) xp[size_t(2) * sh.xs + k] = 0.0f;
            int8_t* wp = w.as<int8_t>();
            for (size_t i = 0; i < size_t(sh.N) * sh.k; i += 8) {
                const uint64_t v = fast_u64();
                std::memcpy(wp + i, &v, std::min<size_t>(8, size_t(sh.N) * sh.k - i));
            }
            for (uint32_t t : {17u, 19u, 137u, sh.N - 3u})
                for (uint32_t k = 0; k < sh.k; ++k) wp[size_t(t) * sh.k + k] = int8_t(xp[k] >= 0.0f ? 100 : -100);
        }
        uint16_t* sp = sc.as<uint16_t>();
        std::uniform_real_distribution<float> fs(0.005f, 0.05f);
        for (size_t i = 0; i < size_t(sh.N) * KG; ++i) sp[i] = bf ? f2bf(fs(rng)) : p6m_f16_bits(fs(rng));
        for (uint32_t t : {17u, 19u, 137u, sh.N - 3u})
            for (uint32_t g = 0; g < KG; ++g) sp[size_t(t) * KG + g] = bf ? f2bf(0.25f) : uint16_t(0x3400u);
        sp[size_t(5) * KG] = bf ? uint16_t(0x7FC0u) : uint16_t(0x7E00u);
    };

    auto run_case = [&](const char* tag, const Shape& sh, bool bf, uint32_t R, const Buf& w, const Buf& sc,
                        const Buf& xt) {
        const uint32_t nb = p6m_dq_nblocks(sh.N, sh.k);
        const P6mDqHeadArgmaxParams p{sh.N, sh.k, sh.G, R, sh.xs, nb, bf ? 4u : 0u, 0u};
        Buf bv = make_buf(uint64_t(R) * nb * 4u), bi = make_buf(uint64_t(R) * nb * 4u);
        Buf id_a = make_buf(uint64_t(R) * 4u), val_a = make_buf(uint64_t(R) * 4u), id_b = make_buf(uint64_t(R) * 4u),
            val_b = make_buf(uint64_t(R) * 4u), id_c = make_buf(uint64_t(R) * 4u), val_c = make_buf(uint64_t(R) * 4u);
        fill_sentinel(bi); fill_sentinel(id_a); fill_sentinel(val_a);
        const bool ok_a = run_frame([&](MetalCommandStream& s) {
            p6m_lm_enc(s, lp.r8, (R + 1u) / 2u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                       id_a.view(), val_a.view());
            return Status::Ok();
        }).ok();
        const bool blk_ok = count_sentinel_u32(bi.as<uint32_t>(), size_t(R) * nb) == 0;
        fill_sentinel(id_b); fill_sentinel(val_b);
        const bool ok_b = run_frame([&](MetalCommandStream& s) {
            p6m_lm_enc(s, lp.i8, R > 8u ? 2u : 1u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                       id_b.view(), val_b.view());
            return Status::Ok();
        }).ok();
        const bool ab = ok_a && ok_b && blk_ok && same_bytes(id_a.as<uint8_t>(), id_b.as<uint8_t>(), size_t(R) * 4u) &&
                        same_bytes(val_a.as<uint8_t>(), val_b.as<uint8_t>(), size_t(R) * 4u);
        // (P) single-pass 128-thread family vs the fused i8 reference: NR = 2 / NR = 1, the routed RMAX plus r4 / r8
        // (R > RMAX exercises the tg.y row waves and the non-FULL_R tail body).
        uint32_t pm_runs = 0, pm_pass = 0;
        for (uint32_t nri = 0; nri < 2u; ++nri) {
            const uint32_t nbv = p6m_dq_nblocks(sh.N, sh.k, nri == 0u ? 8u : 4u);
            const P6mDqHeadArgmaxParams pv{sh.N, sh.k, sh.G, R, sh.xs, nbv, bf ? 4u : 0u, 0u};
            Buf bvp = make_buf(uint64_t(R) * nbv * 4u), bip = make_buf(uint64_t(R) * nbv * 4u),
                idp = make_buf(uint64_t(R) * 4u), valp = make_buf(uint64_t(R) * 4u);
            const uint32_t cand_idx[3] = {p6m_lm_route(R), 2u, 4u};
            for (uint32_t j = 0; j < 3u; ++j) {
                const uint32_t idx = cand_idx[j];
                if ((j >= 1u && idx == cand_idx[0]) || (j == 2u && idx == cand_idx[1])) continue;
                const uint32_t rmax = kP6mLmRmax[idx];
                fill_sentinel(bip); fill_sentinel(idp); fill_sentinel(valp);
                const bool ran = run_frame([&](MetalCommandStream& s) {
                    p6m_lm_enc(s, lp.p6m[nri][idx], (R + rmax - 1u) / rmax, lp.st2, pv, w.view(), sc.view(), xt.view(),
                               bvp.view(), bip.view(), idp.view(), valp.view(), 128u);
                    return Status::Ok();
                }).ok();
                ++pm_runs;
                if (ran && count_sentinel_u32(bip.as<uint32_t>(), size_t(R) * nbv) == 0 &&
                    same_bytes(idp.as<uint8_t>(), id_b.as<uint8_t>(), size_t(R) * 4u) &&
                    same_bytes(valp.as<uint8_t>(), val_b.as<uint8_t>(), size_t(R) * 4u)) {
                    ++pm_pass;
                } else {
                    std::printf("    mismatch: qw4_dq_lm_head_argmax_i8_p6m%s_r%u R=%u vs fused i8\n",
                                nri == 0u ? "" : "_n1", rmax, R);
                }
            }
        }
        const bool pm = ok_b && pm_runs == pm_pass;
        report(pm, "i8_p6m{,_n1}_r* %s N=%u K=%u G=%u xs=%u R=%2u %s: %u / %u (variant, RMAX) runs == fused i8 (0-bit)",
               tag, sh.N, sh.k, sh.G, sh.xs, R, bf ? "BF16" : "FP16", pm_pass, pm_runs);
        // (B) dyn_dq_gemv_i8 (<= 8-row waves) + qw4_argmax.
        const bool prod1 = dq_gemv_split_k(sh.N, sh.k, 8u) == 1u && dq_gemv_sg_split(sh.N, sh.k, 8u, 1u) == 1u;
        Buf logits = make_buf(uint64_t(R) * sh.N * 4u), part = make_buf(prod1 ? 16u : uint64_t(64) * sh.N * 4u);
        fill_sentinel(id_c); fill_sentinel(val_c);
        const Status st_c = run_frame([&](MetalCommandStream& s) {
            DqWeight dw{};
            dw.q = w.view(); dw.scales = sc.view(); dw.n = sh.N; dw.k = sh.k; dw.bits = 8; dw.group_size = sh.G;
            dw.scale_bf16 = bf;
            for (uint32_t r0 = 0; r0 < R; r0 += 8u) {
                const uint32_t rr = std::min<uint32_t>(8u, R - r0);
                DqGemvArgs ga{};
                ga.w = dw;
                ga.xt = xt.view().slice(uint64_t(r0) * sh.xs * 4u, uint64_t(rr) * sh.xs * 4u);
                ga.y = logits.view().slice(uint64_t(r0) * sh.N * 4u, uint64_t(rr) * sh.N * 4u);
                ga.part = part.view();
                ga.rows = rr; ga.x_stride = sh.xs; ga.y_stride = sh.N; ga.out_f32 = true;
                TRY_ST(dq.gemv(s, ga));
            }
            bar(s);
            ArgmaxArgs am{};
            am.logits = logits.view(); am.ids = id_c.view(); am.vals = val_c.view(); am.rows = R; am.vocab = sh.N;
            return K().argmax(s, am);
        });
        const bool ac = st_c.ok() && same_bytes(id_a.as<uint8_t>(), id_c.as<uint8_t>(), size_t(R) * 4u) &&
                        same_bytes(val_a.as<uint8_t>(), val_c.as<uint8_t>(), size_t(R) * 4u);
        // Planted expectations: row 0 -> 17 (identical rows 17 / 19 / 137 / N - 3, lowest id), row 2 (zero x~) -> 0.
        const int32_t* ia = id_a.as<int32_t>();
        const bool plant_ok = ia[0] == 17 && (R < 3u || (ia[2] == 0 && val_a.as<float>()[2] == 0.0f));
        if (prod1 && st_c.ok()) {
            report(ab && ac && plant_ok,
                   "i8_r8 %s N=%u K=%u G=%u xs=%u R=%2u %s: == fused i8 (%d) == gemv+argmax (%d), planted ties/NaN/zero "
                   "(%d) (0-bit)", tag, sh.N, sh.k, sh.G, sh.xs, R, bf ? "BF16" : "FP16", int(ab), int(ac),
                   int(plant_ok));
        } else {
            report(ab && plant_ok,
                   "i8_r8 %s N=%u K=%u G=%u xs=%u R=%2u %s: == fused i8 (%d), planted ties/NaN/zero (%d) (0-bit)", tag,
                   sh.N, sh.k, sh.G, sh.xs, R, bf ? "BF16" : "FP16", int(ab), int(plant_ok));
            std::printf("    [INFO] gemv+argmax reference (production split_k=%u sg_split=%u; not gated): %s\n",
                        dq_gemv_split_k(sh.N, sh.k, 8u), dq_gemv_sg_split(sh.N, sh.k, 8u, 1u),
                        !st_c.ok() ? st_c.message.c_str() : ac ? "identical" : "differs");
        }
    };

    // Real Qwen4-35B lm_head shape, FP16 and BF16 scales, R = 1..8 plus 2-wave-equivalent 12 / 16.
    {
        const Shape sh{248320u, 2048u, 128u, 2048u};
        Buf w = make_buf(uint64_t(sh.N) * sh.k), sc = make_buf(uint64_t(sh.N) * (sh.k / sh.G) * 2u),
            xt = make_buf(uint64_t(RM) * sh.xs * 4u);
        for (int bfi = 0; bfi < 2; ++bfi) {
            const bool bf = bfi != 0;
            fill(sh, bf, w, sc, xt, bfi == 0);
            for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u}) run_case("qwen4-35b", sh, bf, R, w, sc, xt);
        }
        // Bitwise rows-exact: row r of an R = 8 launch == an R = 1 launch on row r (id + value).
        {
            const uint32_t nb = p6m_dq_nblocks(sh.N, sh.k);
            Buf bv = make_buf(uint64_t(8) * nb * 4u), bi = make_buf(uint64_t(8) * nb * 4u);
            Buf id8 = make_buf(32u), val8 = make_buf(32u), id1 = make_buf(32u), val1 = make_buf(32u);
            fill_sentinel(id8); fill_sentinel(val8); fill_sentinel(id1); fill_sentinel(val1);
            const P6mDqHeadArgmaxParams p8{sh.N, sh.k, sh.G, 8u, sh.xs, nb, 4u, 0u};
            const P6mDqHeadArgmaxParams p1{sh.N, sh.k, sh.G, 1u, sh.xs, nb, 4u, 0u};
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.r8, 4u, lp.st2, p8, w.view(), sc.view(), xt.view(), bv.view(), bi.view(), id8.view(),
                           val8.view());
                for (uint32_t r = 0; r < 8u; ++r) {
                    bar(s);
                    p6m_lm_enc(s, lp.r8, 1u, lp.st2, p1, w.view(), sc.view(), xt.from(uint64_t(r) * sh.xs * 4u),
                               bv.view(), bi.view(), id1.from(uint64_t(r) * 4u), val1.from(uint64_t(r) * 4u));
                }
                return Status::Ok();
            }));
            report(count_sentinel_u32(id8.as<uint32_t>(), 8u) == 0 && same_bytes(id8.as<uint8_t>(), id1.as<uint8_t>(), 32u) &&
                       same_bytes(val8.as<uint8_t>(), val1.as<uint8_t>(), 32u),
                   "i8_r8 rows-exact (qwen4-35b, BF16 scales): row r of R=8 == R=1 launch on row r (id + value, 0-bit)");
        }
        // Rows-exact for the single-pass family: row r of an R = 8 _r8 launch == an R = 1 _r1 launch on row r.
        for (uint32_t nri = 0; nri < 2u; ++nri) {
            const uint32_t nb = p6m_dq_nblocks(sh.N, sh.k, nri == 0u ? 8u : 4u);
            Buf bv = make_buf(uint64_t(8) * nb * 4u), bi = make_buf(uint64_t(8) * nb * 4u);
            Buf id8 = make_buf(32u), val8 = make_buf(32u), id1 = make_buf(32u), val1 = make_buf(32u);
            fill_sentinel(id8); fill_sentinel(val8); fill_sentinel(id1); fill_sentinel(val1);
            const P6mDqHeadArgmaxParams p8{sh.N, sh.k, sh.G, 8u, sh.xs, nb, 4u, 0u};
            const P6mDqHeadArgmaxParams p1{sh.N, sh.k, sh.G, 1u, sh.xs, nb, 4u, 0u};
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.p6m[nri][4], 1u, lp.st2, p8, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                           id8.view(), val8.view(), 128u);
                for (uint32_t r = 0; r < 8u; ++r) {
                    bar(s);
                    p6m_lm_enc(s, lp.p6m[nri][0], 1u, lp.st2, p1, w.view(), sc.view(), xt.from(uint64_t(r) * sh.xs * 4u),
                               bv.view(), bi.view(), id1.from(uint64_t(r) * 4u), val1.from(uint64_t(r) * 4u), 128u);
                }
                return Status::Ok();
            }));
            report(count_sentinel_u32(id8.as<uint32_t>(), 8u) == 0 && same_bytes(id8.as<uint8_t>(), id1.as<uint8_t>(), 32u) &&
                       same_bytes(val8.as<uint8_t>(), val1.as<uint8_t>(), 32u),
                   "i8_p6m%s rows-exact (qwen4-35b, BF16 scales): row r of R=8 (_r8) == R=1 (_r1) on row r (0-bit)",
                   nri == 0u ? "" : "_n1");
        }
    }
    // Property shapes: non-multiple-of-32 N, CPT < 8 (K = 64 -> LG = 4), G = 64 / 128, strided x~, FP16 / BF16.
    const Shape shapes[] = {
        {4099u, 512u, 128u, 512u}, {4099u, 512u, 64u, 524u}, {257u, 256u, 64u, 256u}, {1999u, 2048u, 128u, 2060u},
        {2560u, 256u, 64u, 260u},  {4099u, 64u, 64u, 64u},   {1999u, 64u, 64u, 72u},  {1999u, 2048u, 64u, 2048u},
    };
    for (const Shape& sh : shapes) {
        Buf w = make_buf(uint64_t(sh.N) * sh.k), sc = make_buf(uint64_t(sh.N) * (sh.k / sh.G) * 2u),
            xt = make_buf(uint64_t(RM) * sh.xs * 4u);
        for (int bfi = 0; bfi < 2; ++bfi) {
            const bool bf = bfi != 0;
            fill(sh, bf, w, sc, xt, bfi == 0);
            for (uint32_t R : {1u, 3u, 6u, 8u, 16u}) run_case("prop", sh, bf, R, w, sc, xt);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// test_p6m_bench: paired ABBA (A = P6m candidate, B = baseline) at Qwen4-35B geometry.
// ---------------------------------------------------------------------------------------------------------
void test_p6m_bench() {
    std::printf("\n[p6m_bench] P6m paired ABBA (A = candidate, B = baseline; Qwen4-35B geometry)\n");
    Qwen4KernelOpts p6m_o = m5_default_opts();
    p6m_o.p6o_hc_decode = false;  // baselines stay the P6m-era routes (p6o_hc_bench measures the p6o kernels)
    OptsGuard og(p6m_o);
    P6mHcPipes pp;
    REQUIRE_OK(p6m_load_hc(&pp));
    // 1. hc_up_mix (D = 2048, hc = 4, rank = 256), W_up cycled over NW = 40 layer slices (4 MiB each).
    {
        const uint32_t D = 2048u, hc = 4u, RANK = 256u, W = hc * D, NW = 40u;
        Buf wup = make_buf(uint64_t(NW) * W * RANK * 2u);
        Buf a = make_buf(8u * RANK * 2u), nrm = make_buf(uint64_t(8) * W * 2u), out = make_buf(8u * D * 2u);
        fast_bf16(wup.as<uint16_t>(), size_t(NW) * W * RANK, 0.3f);
        fast_bf16(a.as<uint16_t>(), size_t(8) * RANK, 2.0f);
        fast_bf16(nrm.as<uint16_t>(), size_t(8) * W, 3.0f);
        auto wslice = [&](uint32_t i) { return wup.at(uint64_t(i % NW) * W * RANK * 2u, uint64_t(W) * RANK * 2u); };
        for (uint32_t R : {1u, 2u, 4u, 5u, 8u}) {
            for (uint32_t v = 0; v < kP6mNumUp; ++v) {
                uint32_t wb = 0u, wc = 0u;
                char label[96];
                std::snprintf(label, sizeof label, "P6m hc_up_mix R=%u p6m_r%u vs hc_up_mix_r%u", R, kP6mUpRt[v],
                              R == 1u ? 1u : R <= 4u ? 4u : 8u);
                abba_pair(label, double(W) * RANK * 2.0, 100,
                          [&](MetalCommandStream& s) {
                              HcUpMixArgs m{};
                              m.a = a.view(); m.w_up = wslice(wb++); m.normed = nrm.view(); m.x_in = out.view();
                              m.rows = R; m.d_model = D; m.hc_count = hc; m.rank = RANK;
                              return K().hc_up_mix(s, m);
                          },
                          [&](MetalCommandStream& s) {
                              const Qw4HcUpMixParams p{R, D, hc, RANK, RANK, W, D, 0u};
                              p6m_up_enc(s, pp.up[v], kP6mUpRt[v], false, p, a.view(), wslice(wc++), nrm.view(),
                                         out.view(), out.view());
                              return Status::Ok();
                          });
            }
        }
    }
    // 2. W_dn + W_inj (K = 8192, n_dn = 256, n_inj = 4), cycled over NW = 40 layers: baseline = 2 x bf16_gemv (hc_act).
    {
        const uint32_t Kd = 8192u, NDN = 256u, NINJ = 4u, NW = 40u;
        Buf wdn = make_buf(uint64_t(NW) * NDN * Kd * 2u), winj = make_buf(uint64_t(NW) * NINJ * Kd * 2u);
        Buf x = make_buf(uint64_t(8) * Kd * 2u), a = make_buf(8u * NDN * 2u), inj = make_buf(8u * NINJ * 2u);
        fast_bf16(wdn.as<uint16_t>(), size_t(NW) * NDN * Kd, 0.05f);
        fast_bf16(winj.as<uint16_t>(), size_t(NW) * NINJ * Kd, 0.05f);
        fast_bf16(x.as<uint16_t>(), size_t(8) * Kd, 3.0f);
        auto wdn_at = [&](uint32_t i) { return wdn.at(uint64_t(i % NW) * NDN * Kd * 2u, uint64_t(NDN) * Kd * 2u); };
        auto winj_at = [&](uint32_t i) { return winj.at(uint64_t(i % NW) * NINJ * Kd * 2u, uint64_t(NINJ) * Kd * 2u); };
        auto base = [&](MetalCommandStream& s, uint32_t R, uint32_t wi) -> Status {
            Bf16GemvArgs g{};
            g.x = x.view(); g.w = wdn_at(wi); g.y = a.view();
            g.x_stride = Kd; g.rows = R; g.n = NDN; g.k = Kd; g.hc_count = NINJ; g.hc_act = 1u;
            TRY_ST(K().bf16_gemv(s, g));
            g.w = winj_at(wi); g.y = inj.view(); g.n = NINJ; g.hc_act = 2u;
            return K().bf16_gemv(s, g);
        };
        const double bytes = double(NDN + NINJ) * Kd * 2.0;
        for (uint32_t R : {1u, 2u, 4u, 5u, 8u}) {
            const P6kDownInjParams p{R, Kd, NDN, NINJ, Kd, NDN, NINJ, NINJ};
            {
                uint32_t wb = 0u, wc = 0u;
                const bool r4 = R <= 4u;
                char label[96];
                std::snprintf(label, sizeof label, "P6m down_inj R=%u existing r%u vs 2x bf16_gemv", R, r4 ? 4u : 8u);
                abba_pair(label, bytes, 100, [&](MetalCommandStream& s) { return base(s, R, wb++); },
                          [&](MetalCommandStream& s) {
                              p6m_down_enc(s, r4 ? pp.down_r4 : pp.down_r8, r4 ? 4u : 8u, 4u, p, x.view(), wdn_at(wc),
                                           winj_at(wc), a.view(), inj.view());
                              ++wc;
                              return Status::Ok();
                          });
            }
            for (size_t v = 0; v < kP6mNumDown; ++v) {
                uint32_t wb = 0u, wc = 0u;
                char label[96];
                std::snprintf(label, sizeof label, "P6m down_inj R=%u %s vs 2x bf16_gemv", R,
                              kP6mDown[v].name + std::strlen("qw4_hc_down_inj_gemv_"));
                abba_pair(label, bytes, 100, [&](MetalCommandStream& s) { return base(s, R, wb++); },
                          [&](MetalCommandStream& s) {
                              p6m_down_enc(s, pp.down[v], kP6mDown[v].rt, kP6mDown[v].sg, p, x.view(), wdn_at(wc),
                                           winj_at(wc), a.view(), inj.view());
                              ++wc;
                              return Status::Ok();
                          });
            }
        }
    }
    // 3. MTP draft: full-vocab Q4 argmax (V = 248320, D = 2048) vs shortlist stage 1 + stage 2; build latency.
    {
        P6mSlPipes sp;
        REQUIRE_OK(p6m_load_sl(&sp));
        const uint32_t V = 248320u, D = 2048u;
        Buf q4 = make_buf(head_q4_bytes(V, D)), sc = make_buf(head_q4_scale_bytes(V, D));
        p6m_fill_q4(q4.as<uint8_t>(), size_t(head_q4_bytes(V, D)), sc.as<uint16_t>(), size_t(V) * (D / 64u));
        Buf x = make_buf(uint64_t(D) * 2u);
        fast_bf16(x.as<uint16_t>(), D, 1.0f);
        std::vector<uint32_t> perm(V);
        std::iota(perm.begin(), perm.end(), 0u);
        std::mt19937 rng(0x50364D42u);
        std::shuffle(perm.begin(), perm.end(), rng);
        Buf ids = make_buf_from(perm);
        const uint32_t nb = head_q4_blocks(V);
        Buf bv = make_buf(uint64_t(nb) * 4u), bi = make_buf(uint64_t(nb) * 4u), oid = make_buf(16u), oval = make_buf(16u);
        auto full = [&](MetalCommandStream& s) {
            HeadQ4ArgmaxArgs ha{x.view(), q4.view(), sc.view(), bv.view(), bi.view(), oid.view(), oval.view(), V, D};
            return K().head_q4_argmax(s, ha);
        };
        for (uint32_t vs : {32768u, 65536u}) {
            Buf q4s = make_buf(head_q4_bytes(vs, D)), scs = make_buf(head_q4_scale_bytes(vs, D));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6m_sl_build_enc(s, sp, V, D, vs, q4.view(), sc.view(), ids.view(), q4s.view(), scs.view());
                return Status::Ok();
            }));
            char label[96];
            std::snprintf(label, sizeof label, "P6m MTP draft shortlist V_s=%u vs full Q4 argmax", vs);
            abba_pair(label, double(head_q4_total_bytes(vs, D)), 20, full, [&](MetalCommandStream& s) {
                p6m_sl_argmax_enc(s, sp, V, D, vs, x.view(), q4s.view(), scs.view(), ids.view(), bv.view(), bi.view(),
                                  oid.view(), oval.view());
                return Status::Ok();
            });
            std::snprintf(label, sizeof label, "P6m shortlist build V_s=%u (cand) | full Q4 argmax", vs);
            abba_pair(label, 2.0 * double(head_q4_total_bytes(vs, D)), 20, full, [&](MetalCommandStream& s) {
                p6m_sl_build_enc(s, sp, V, D, vs, q4.view(), sc.view(), ids.view(), q4s.view(), scs.view());
                return Status::Ok();
            });
        }
    }
    // 4. Greedy DynamoQ INT8 lm_head (N = 248320, K = 2048, G = 128): r8 vs gemv + argmax and vs the 1D fused i8.
    {
        P6mLmPipes lp;
        REQUIRE_OK(p6m_load_lm(&lp));
        DqKernels dq;
        REQUIRE_OK(dq.init(*g_gpu->dev));
        const uint32_t N = 248320u, Kd = 2048u, G = 128u;
        Buf w = make_buf(uint64_t(N) * Kd), sc = make_buf(uint64_t(N) * (Kd / G) * 2u), xt = make_buf(8u * Kd * 4u);
        Buf logits = make_buf(uint64_t(8) * N * 4u), part = make_buf(uint64_t(8) * N * 4u);
        for (size_t i = 0; i < size_t(N) * Kd; i += 8) {
            const uint64_t v = fast_u64();
            std::memcpy(w.as<uint8_t>() + i, &v, 8);
        }
        for (size_t i = 0; i < size_t(N) * (Kd / G); ++i) sc.as<uint16_t>()[i] = 0x2000u + uint16_t(fast_u64() & 0x3FFu);
        for (size_t i = 0; i < size_t(8) * Kd; ++i) xt.as<float>()[i] = 0.01f * float(int(i % 31u) - 15);
        const uint32_t nb = p6m_dq_nblocks(N, Kd);         // i8 / i8_r8 / i8_p6m (NR = 2): 32 rows / TG
        const uint32_t nb1 = p6m_dq_nblocks(N, Kd, 4u);    // i8_p6m_n1: 16 rows / TG
        Buf bv = make_buf(uint64_t(8) * nb1 * 4u), bi = make_buf(uint64_t(8) * nb1 * 4u), oid = make_buf(32u),
            oval = make_buf(32u);
        DqWeight dw{};
        dw.q = w.view(); dw.scales = sc.view(); dw.n = N; dw.k = Kd; dw.bits = 8; dw.group_size = G; dw.scale_bf16 = false;
        const double bytes = double(N) * Kd + double(N) * (Kd / G) * 2.0;
        for (uint32_t R : {1u, 2u, 4u, 5u, 8u}) {
            const P6mDqHeadArgmaxParams p{N, Kd, G, R, Kd, nb, 0u, 0u};
            const P6mDqHeadArgmaxParams p_n1{N, Kd, G, R, Kd, nb1, 0u, 0u};
            const uint32_t ri = p6m_lm_route(R), rmax = kP6mLmRmax[ri];
            auto gemv_base = [&](MetalCommandStream& s) {
                DqGemvArgs ga{};
                ga.w = dw; ga.xt = xt.view(); ga.y = logits.view(); ga.part = part.view();
                ga.rows = R; ga.x_stride = Kd; ga.y_stride = N; ga.out_f32 = true;
                TRY_ST(dq.gemv(s, ga));
                bar(s);
                ArgmaxArgs am{};
                am.logits = logits.view(); am.ids = oid.view(); am.vals = oval.view(); am.rows = R; am.vocab = N;
                return K().argmax(s, am);
            };
            auto i8_base = [&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.i8, 1u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(), oid.view(),
                           oval.view());
                return Status::Ok();
            };
            auto cand_r8 = [&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.r8, (R + 1u) / 2u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                           oid.view(), oval.view());
                return Status::Ok();
            };
            auto cand_p6m = [&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.p6m[0][ri], 1u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                           oid.view(), oval.view(), 128u);
                return Status::Ok();
            };
            auto cand_n1 = [&](MetalCommandStream& s) {
                p6m_lm_enc(s, lp.p6m[1][ri], 1u, lp.st2, p_n1, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                           oid.view(), oval.view(), 128u);
                return Status::Ok();
            };
            char label[96];
            std::snprintf(label, sizeof label, "P6m lm_head i8_r8 R=%u vs dq_gemv+argmax", R);
            abba_pair(label, bytes, 8, gemv_base, cand_r8);
            std::snprintf(label, sizeof label, "P6m lm_head i8_r8 R=%u vs fused i8 (1D)", R);
            abba_pair(label, bytes, 8, i8_base, cand_r8);
            std::snprintf(label, sizeof label, "P6m lm_head i8_p6m_r%u R=%u vs dq_gemv+argmax", rmax, R);
            abba_pair(label, bytes, 8, gemv_base, cand_p6m);
            std::snprintf(label, sizeof label, "P6m lm_head i8_p6m_r%u R=%u vs fused i8 (1D)", rmax, R);
            abba_pair(label, bytes, 8, i8_base, cand_p6m);
            std::snprintf(label, sizeof label, "P6m lm_head i8_p6m_n1_r%u R=%u vs dq_gemv+argmax", rmax, R);
            abba_pair(label, bytes, 8, gemv_base, cand_n1);
            std::snprintf(label, sizeof label, "P6m lm_head i8_p6m_n1_r%u R=%u vs fused i8 (1D)", rmax, R);
            abba_pair(label, bytes, 8, i8_base, cand_n1);
        }
    }
}

// =========================================================================================================
// P6N: FULL-vocabulary coarse-to-fine MTP draft heads (-ffast-math qw4_head_screen.metal; approximate draft only).
//   Variant A: qw4_head_q2_topk_stage1_c*_b{64,128,256} (Q2-g64) -> qw4_head_q4_rerank_stage2_c*{,_s1} -> stage 2.
//   Variant B: qw4_head_q1_prep_x + qw4_head_q1_topk_stage1_c*_b* (Q1-g64 sign + F16 mean|w|) -> rerank -> stage 2.
// G0: quantizer / prep CPU twins, stage-1 block-winner property, 0-bit rerank vs Q4 GEMV over the candidates (NaN /
// tie / zero / out-of-range edges), planted-distribution agreement vs the full-vocab Q4 argmax, paired ABBA.
// =========================================================================================================
struct P6nQ1Params {
    uint32_t vocab, d, groups, n_blocks;
};
static_assert(sizeof(P6nQ1Params) == 16, "P6nQ1Params layout (Qw4HeadQ1Params)");
static_assert(sizeof(Qw4HeadQ2Params) == 16, "Qw4HeadQ2Params layout");
static_assert(sizeof(Qw4HeadQ2DqParams) == 32, "Qw4HeadQ2DqParams layout");

constexpr uint32_t kP6nBlk[3] = {64u, 128u, 256u};
constexpr uint32_t kP6nXqWords = 20u;  // per 64-group of x: 16 plane words, s_x, C, bad, 0

struct P6nHeadPipes {
    MetalPipeline q2tk[3][3], q1tk[3][3], q1t2[3][3], rr[3][2];  // [c1 | c2 | c4][b64 | b128 | b256]; rr [c][s8 | s1]
    MetalPipeline q2s1[3], q1_bf16, q1_dq, prep, st2;
    MetalPipeline q1def[3], q2def[3];  // qw4_head_q1_topk_stage1_c* (== top2 b128), qw4_head_q2_topk_stage1_c* (== b64)
};

Status p6n_load_head(P6nHeadPipes* P) {
    char nm[96];
    for (uint32_t c = 0; c < 3u; ++c) {
        const uint32_t cpl = 1u << c;
        for (uint32_t b = 0; b < 3u; ++b) {
            std::snprintf(nm, sizeof nm, "qw4_head_q2_topk_stage1_c%u_b%u", cpl, kP6nBlk[b]);
            TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q2tk[c][b]));
            std::snprintf(nm, sizeof nm, "qw4_head_q1_topk_stage1_c%u_b%u", cpl, kP6nBlk[b]);
            TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q1tk[c][b]));
            std::snprintf(nm, sizeof nm, "qw4_head_q1_top2_stage1_c%u_b%u", cpl, kP6nBlk[b]);
            TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q1t2[c][b]));
        }
        std::snprintf(nm, sizeof nm, "qw4_head_q4_rerank_stage2_c%u", cpl);
        TRY_ST(g_gpu->dev->get_pipeline(nm, &P->rr[c][0]));
        std::snprintf(nm, sizeof nm, "qw4_head_q4_rerank_stage2_c%u_s1", cpl);
        TRY_ST(g_gpu->dev->get_pipeline(nm, &P->rr[c][1]));
        std::snprintf(nm, sizeof nm, "qw4_head_q2_argmax_stage1_c%u", cpl);
        TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q2s1[c]));
    }
    for (uint32_t c = 0; c < 3u; ++c) {  // spec-named defaults: Q1 top-2 / 128 rows, Q2 top-1 / 64 rows
        std::snprintf(nm, sizeof nm, "qw4_head_q1_topk_stage1_c%u", 1u << c);
        TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q1def[c]));
        std::snprintf(nm, sizeof nm, "qw4_head_q2_topk_stage1_c%u", 1u << c);
        TRY_ST(g_gpu->dev->get_pipeline(nm, &P->q2def[c]));
    }
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_quantize_q1_g64_bf16", &P->q1_bf16));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_dq_head_quantize_q1_g64", &P->q1_dq));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q1_prep_x", &P->prep));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_argmax_stage2", &P->st2));
    return Status::Ok();
}

inline uint32_t p6n_ci(uint32_t D) { return D == 512u ? 0u : D == 1024u ? 1u : 2u; }
inline uint32_t p6n_ncand(uint32_t V, uint32_t bi) { return (V + kP6nBlk[bi] - 1u) / kP6nBlk[bi]; }
// Variants: 0 = A (Q2 top-1 / block) | 1 = B (Q1 top-1 / block) | 2 = B2 (Q1 top-2 / block).
inline uint32_t p6n_var_cands(uint32_t var, uint32_t V, uint32_t bi) { return (var == 2u ? 2u : 1u) * p6n_ncand(V, bi); }
const char* const kP6nVarName[3] = {"A Q2 top1", "B Q1 top1", "B2 Q1 top2"};
inline uint64_t p6n_q1_bytes(uint32_t V, uint32_t D) { return uint64_t(V) * D / 8u; }
inline uint32_t p6n_rr_per_tg(uint32_t ri) { return ri == 0u ? 64u : 8u; }

float p6n_h2f(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, 2);
    return float(v);
}

void p6n_enc_q1_quant(MetalCommandStream& s, const P6nHeadPipes& P, uint32_t V, uint32_t D, const BufferView& w,
                      const BufferView& q1, const BufferView& sc) {
    const P6nQ1Params p{V, D, D / 64u, 0u};
    const uint64_t ng = uint64_t(V) * (D / 64u);
    const BufferView b[3] = {w, q1, sc};
    s.dispatch_threadgroups(P.q1_bf16, uint32_t((ng + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, b, 3u, &p, sizeof p);
}

// Stage 1 of Variant A (grid ceil(V / B) x 256, Qw4HeadQ2Params at buffer 5).
void p6n_enc_q2_s1(MetalCommandStream& s, const P6nHeadPipes& P, uint32_t bi, uint32_t V, uint32_t D,
                   const BufferView& x, const BufferView& q2, const BufferView& sc, const BufferView& cid,
                   const BufferView& cval) {
    const uint32_t nb = p6n_ncand(V, bi);
    const Qw4HeadQ2Params p{V, D, D / 64u, nb};
    const BufferView b[5] = {x, q2, sc, cid, cval};
    s.dispatch_threadgroups(P.q2tk[p6n_ci(D)][bi], nb, 1u, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof p);
}

// Stage 1 of Variant B: qw4_head_q1_prep_x (grid G x 32) | barrier | qw4_head_q1_topk_stage1 (grid ceil(V / B) x 256).
void p6n_enc_q1_s1(MetalCommandStream& s, const P6nHeadPipes& P, uint32_t bi, uint32_t V, uint32_t D,
                   const BufferView& x, const BufferView& xq, const BufferView& q1, const BufferView& sc,
                   const BufferView& cid, const BufferView& cval, bool top2 = false) {
    const uint32_t nb = p6n_ncand(V, bi), G = D / 64u;
    const P6nQ1Params p{V, D, G, nb};
    const BufferView b0[2] = {x, xq};
    s.dispatch_threadgroups(P.prep, G, 1u, 1u, 32u, 1u, 1u, b0, 2u, &p, sizeof p);
    bar(s);
    const BufferView b[5] = {xq, q1, sc, cid, cval};
    s.dispatch_threadgroups(top2 ? P.q1t2[p6n_ci(D)][bi] : P.q1tk[p6n_ci(D)][bi], nb, 1u, 1u, 256u, 1u, 1u, b, 5u, &p,
                            sizeof p);
}

// Exact Q4 rerank over cid[0 .. ncand) | barrier | qw4_head_q4_argmax_stage2 -> (oid, oval).
void p6n_enc_rr(MetalCommandStream& s, const P6nHeadPipes& P, uint32_t ri, uint32_t V, uint32_t D, uint32_t ncand,
                const BufferView& x, const BufferView& q4, const BufferView& sc, const BufferView& cid,
                const BufferView& bv, const BufferView& bi, const BufferView& oid, const BufferView& oval) {
    const uint32_t nb = (ncand + p6n_rr_per_tg(ri) - 1u) / p6n_rr_per_tg(ri);
    const P6mShortlistParams p{V, ncand, D, nb};
    const BufferView b[6] = {x, q4, sc, cid, bv, bi};
    s.dispatch_threadgroups(P.rr[p6n_ci(D)][ri], nb, 1u, 1u, 256u, 1u, 1u, b, 6u, &p, sizeof p);
    bar(s);
    const Qw4HeadQ4Params p2{V, D, D / 64u, nb};
    const BufferView b2[4] = {bv, bi, oid, oval};
    s.dispatch_threadgroups(P.st2, 1u, 1u, 1u, 1024u, 1u, 1u, b2, 4u, &p2, sizeof p2);
}

struct P6nHeadBufs {
    Buf xq, cid, cval, bv, bi, oid, oval;
};

P6nHeadBufs p6n_head_bufs(uint32_t V, uint32_t D) {
    P6nHeadBufs h;
    const uint64_t nc = 2u * ((V + 63u) / 64u);
    h.xq = make_buf(uint64_t(D / 64u) * kP6nXqWords * 4u);
    h.cid = make_buf(nc * 4u);
    h.cval = make_buf(nc * 4u);
    h.bv = make_buf((nc / 8u + 1u) * 4u);
    h.bi = make_buf((nc / 8u + 1u) * 4u);
    h.oid = make_buf(16u);
    h.oval = make_buf(16u);
    return h;
}

// Full coarse-to-fine pipeline (variant 0 = A Q2, 1 = B Q1 top-1, 2 = B2 Q1 top-2): stage 1 | barrier | rerank |
// barrier | stage 2.
void p6n_enc_pipe(MetalCommandStream& s, const P6nHeadPipes& P, uint32_t var, uint32_t bi, uint32_t ri, uint32_t V,
                  uint32_t D, const BufferView& x, const BufferView& qc, const BufferView& scc, const BufferView& q4,
                  const BufferView& sc4, const P6nHeadBufs& B) {
    if (var == 0u) p6n_enc_q2_s1(s, P, bi, V, D, x, qc, scc, B.cid.view(), B.cval.view());
    else p6n_enc_q1_s1(s, P, bi, V, D, x, B.xq.view(), qc, scc, B.cid.view(), B.cval.view(), var == 2u);
    bar(s);
    p6n_enc_rr(s, P, ri, V, D, p6n_var_cands(var, V, bi), x, q4, sc4, B.cid.view(), B.bv.view(), B.bi.view(), B.oid.view(),
               B.oval.view());
}

// ---- CPU twins ----
// One 64-group of BF16 weights -> (bits lo, hi), F16 scale (sequential ascending |w| sum, as the kernel).
void p6n_q1_twin_bf16(const uint16_t* w, uint32_t* bits, uint16_t* sc) {
    bool bad = false;
    float s = 0.0f;
    bits[0] = bits[1] = 0u;
    for (uint32_t e = 0; e < 64u; ++e) {
        bad = bad || (w[e] & 0x7FFFu) >= 0x7F80u;
        s += bf2f(uint16_t(w[e] & 0x7FFFu));
        bits[e >> 5] |= uint32_t(((w[e] >> 15) & 1u) ^ 1u) << (e & 31u);
    }
    const uint16_t sh = p6m_f16_bits(s * (1.0f / 64.0f));
    const float sf = p6n_h2f(sh);
    const bool ok = !bad && std::isfinite(sf) && sf > 0.0f;
    *sc = ok ? sh : uint16_t(0);
    if (!ok) bits[0] = bits[1] = 0u;
}

void p6n_q1_twin_dq(const int8_t* q, float scale, uint32_t* bits, uint16_t* sc) {
    const uint32_t sneg = std::signbit(scale) ? 1u : 0u;
    uint32_t sumq = 0u;
    bits[0] = bits[1] = 0u;
    for (uint32_t e = 0; e < 64u; ++e) {
        const int v = q[e];
        const uint32_t neg = v == 0 ? sneg : ((v < 0 ? 1u : 0u) ^ sneg);
        sumq += uint32_t(v < 0 ? -v : v);
        bits[e >> 5] |= (neg ^ 1u) << (e & 31u);
    }
    const float amean = (float(sumq) * std::fabs(scale)) * (1.0f / 64.0f);
    const uint16_t sh = p6m_f16_bits(amean);
    const float sf = p6n_h2f(sh);
    const bool ok = std::isfinite(scale) && sumq != 0u && std::isfinite(sf) && sf > 0.0f;
    *sc = ok ? sh : uint16_t(0);
    if (!ok) bits[0] = bits[1] = 0u;
}

// qw4_head_q1_prep_x twin for one 64-group of x -> 20 words.
void p6n_prep_twin(const uint16_t* x, uint32_t* o) {
    uint32_t amax_b = 0u, bad = 0u;
    for (uint32_t k = 0; k < 64u; ++k) {
        const uint32_t m = x[k] & 0x7FFFu;
        bad |= m >= 0x7F80u ? 1u : 0u;
        amax_b = std::max(amax_b, m);
    }
    const float amax = bf2f(uint16_t(amax_b));
    const bool ok = bad == 0u && amax_b != 0u;
    const float inv = ok ? 127.0f / amax : 0.0f;
    const float sx = ok ? amax / 127.0f : 0.0f;
    uint32_t u[64], usum = 0u;
    for (uint32_t k = 0; k < 64u; ++k) {
        u[k] = uint32_t(int(std::clamp(std::rint(bf2f(x[k]) * inv), -127.0f, 127.0f)) + 128);
        usum += u[k];
    }
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t lo = 0u, hi = 0u;
        for (uint32_t l = 0; l < 32u; ++l) {
            lo |= ((u[l] >> j) & 1u) << l;
            hi |= ((u[l + 32u] >> j) & 1u) << l;
        }
        o[2u * j] = lo;
        o[2u * j + 1u] = hi;
    }
    std::memcpy(&o[16], &sx, 4);
    const int32_t C = int32_t(8192) - int32_t(usum);
    std::memcpy(&o[17], &C, 4);
    o[18] = bad;
    o[19] = 0u;
}

// Exact integer dot of a group's sign bits with the prepped x group (direct form, not the popcount identity).
int32_t p6n_q1_dot(const uint32_t* bits, const uint32_t* xq) {
    int32_t d = 0;
    for (uint32_t k = 0; k < 64u; ++k) {
        uint32_t u = 0u;
        for (uint32_t j = 0; j < 8u; ++j) u |= ((xq[2u * j + (k >> 5)] >> (k & 31u)) & 1u) << j;
        const int32_t q = int32_t(u) - 128;
        d += ((bits[k >> 5] >> (k & 31u)) & 1u) ? q : -q;
    }
    return d;
}

// Coarse Q1 score (FP64) of row n: sum_g dot_g * s_x(g) * s_w(n, g).
double p6n_q1_score(const uint8_t* q1, const uint16_t* sc, const uint32_t* xq, uint32_t n, uint32_t D) {
    const uint32_t G = D / 64u;
    double s = 0.0;
    for (uint32_t g = 0; g < G; ++g) {
        uint32_t bits[2];
        std::memcpy(bits, q1 + (size_t(n) * G + g) * 8u, 8);
        float sx;
        std::memcpy(&sx, &xq[g * kP6nXqWords + 16u], 4);
        s += double(p6n_q1_dot(bits, xq + g * kP6nXqWords)) * double(sx) * double(p6n_h2f(sc[size_t(n) * G + g]));
    }
    return s;
}

// Row := bulk row + beta x with beta = (target - <row, x>) / ||x||^2 so the BF16 logit is ~target and the row keeps a
// realistic bulk component (its quantization noise matches the other rows).
void p6n_plant(uint16_t* w, uint32_t row, uint32_t D, const uint16_t* x, double target) {
    double n2 = 0.0, dot = 0.0;
    uint16_t* r = w + size_t(row) * D;
    for (uint32_t k = 0; k < D; ++k) {
        n2 += double(bf2f(x[k])) * bf2f(x[k]);
        dot += double(bf2f(r[k])) * bf2f(x[k]);
    }
    const double beta = (target - dot) / n2;
    for (uint32_t k = 0; k < D; ++k) r[k] = f2bf(float(double(bf2f(r[k])) + beta * bf2f(x[k])));
}

void test_p6n_coarse_head() {
    std::printf("\n[test_p6n_coarse_head] P6N full-vocab coarse-to-fine MTP draft heads (Q2 / Q1 stage 1 -> exact Q4 "
                "rerank)\n");
    P6nHeadPipes P;
    REQUIRE_OK(p6n_load_head(&P));
    {
        bool ok = P.prep.max_threads_per_threadgroup >= 32u && P.st2.max_threads_per_threadgroup >= 1024u &&
                  P.q1_bf16.max_threads_per_threadgroup >= 256u && P.q1_dq.max_threads_per_threadgroup >= 256u;
        for (uint32_t c = 0; c < 3u; ++c) {
            for (uint32_t b = 0; b < 3u; ++b)
                ok = ok && P.q2tk[c][b].max_threads_per_threadgroup >= 256u &&
                     P.q1tk[c][b].max_threads_per_threadgroup >= 256u && P.q1t2[c][b].max_threads_per_threadgroup >= 256u;
            ok = ok && P.rr[c][0].max_threads_per_threadgroup >= 256u && P.rr[c][1].max_threads_per_threadgroup >= 256u;
        }
        report(ok, "P6N head pipelines resolve (q2/q1 topk c{1,2,4} x b{64,128,256}, rerank c{1,2,4}{,_s1}, q1 "
                   "quantizers, prep) and admit their thread counts");
    }
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364E48u);

    // (a) qw4_head_quantize_q1_g64_bf16 vs CPU twin (sign bits exact, scale <= 1 half-ULP), edge groups.
    for (uint32_t D : {512u, 2048u}) {
        const uint32_t V = 4099u, G = D / 64u;
        Buf w = make_buf(uint64_t(V) * D * 2u), q1 = make_buf(p6n_q1_bytes(V, D)), sc = make_buf(uint64_t(V) * G * 2u);
        uint16_t* wp = w.as<uint16_t>();
        fast_bf16(wp, size_t(V) * D, 0.05f);
        for (uint32_t k = 0; k < 64u; ++k) {
            wp[size_t(5) * D + 2u * 64u + k] = 0u;                                      // all +0 group
            wp[size_t(6) * D + k] = 0x8000u;                                            // all -0 group
            wp[size_t(7) * D + 3u * 64u + k] = f2bf(k % 2u ? 2.0e6f : -3.0e6f);         // mean > 65504 -> scale 0
            wp[size_t(8) * D + 64u + k] = (k % 3u == 0u) ? 0x8000u : (k % 3u == 1u ? 0u : f2bf(0.01f));  // +-0 mix
        }
        wp[size_t(3) * D + 5u] = 0x7FC0u;   // NaN group (3, 0)
        wp[size_t(4) * D + 70u] = 0xFF80u;  // -Inf group (4, 1)
        fill_sentinel(q1);
        fill_sentinel(sc);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1.view(), sc.view());
            return Status::Ok();
        }));
        size_t bad_bits = 0, ulp1 = 0, bad_sc = 0;
        for (size_t gi = 0; gi < size_t(V) * G; ++gi) {
            uint32_t tb[2];
            uint16_t ts;
            p6n_q1_twin_bf16(wp + gi * 64u, tb, &ts);
            bad_bits += std::memcmp(tb, q1.as<uint8_t>() + gi * 8u, 8) != 0;
            const uint16_t gs = sc.as<uint16_t>()[gi];
            if (gs != ts) {
                if (std::abs(int(gs) - int(ts)) == 1 && ts != 0u && gs != 0u) ++ulp1;
                else ++bad_sc;
            }
        }
        const bool edges = sc.as<uint16_t>()[size_t(3) * G] == 0u && sc.as<uint16_t>()[size_t(4) * G + 1u] == 0u &&
                           sc.as<uint16_t>()[size_t(5) * G + 2u] == 0u && sc.as<uint16_t>()[size_t(6) * G] == 0u &&
                           sc.as<uint16_t>()[size_t(7) * G + 3u] == 0u && sc.as<uint16_t>()[size_t(8) * G + 1u] != 0u;
        report(bad_bits == 0 && bad_sc == 0 && edges,
               "q1_g64_bf16 D=%u V=%u: %zu groups, sign bits == twin (%zu bad), scales == twin (%zu off by 1 half-ULP, "
               "%zu worse), NaN / Inf / zero / overflow groups -> scale 0 (%d)", D, V, size_t(V) * G, bad_bits, ulp1,
               bad_sc, int(edges));
    }

    // (b) qw4_dq_head_quantize_q1_g64 (INT8 + F16 / BF16 group scales, group 64 / 128) vs CPU twin.
    for (uint32_t gs_i = 0; gs_i < 2u; ++gs_i) {
        for (uint32_t bf = 0; bf < 2u; ++bf) {
            const uint32_t V = 1999u, D = 512u, GS = gs_i ? 128u : 64u, KG = D / GS, G = D / 64u;
            Buf wq = make_buf(uint64_t(V) * D), ws = make_buf(uint64_t(V) * KG * 2u), q1 = make_buf(p6n_q1_bytes(V, D)),
                sc = make_buf(uint64_t(V) * G * 2u);
            int8_t* qp = wq.as<int8_t>();
            for (size_t i = 0; i < size_t(V) * D; ++i) qp[i] = int8_t(int(fast_u64() % 255u) - 127);
            for (size_t i = 0; i < size_t(V) * D; i += 11u) qp[i] = 0;
            for (uint32_t k = 0; k < 64u; ++k) qp[size_t(9) * D + k] = 0;  // all-zero group -> scale 0
            uint16_t* sp = ws.as<uint16_t>();
            for (size_t i = 0; i < size_t(V) * KG; ++i) {
                const float f = 0.001f + float(fast_u64() % 1000u) * 1e-5f;
                sp[i] = bf ? f2bf(f) : p6m_f16_bits(f);
            }
            sp[size_t(11) * KG] = bf ? f2bf(-0.02f) : p6m_f16_bits(-0.02f);     // negative scale flips signs
            sp[size_t(12) * KG] = bf ? uint16_t(0x7FC0u) : uint16_t(0x7E00u);   // NaN scale -> 0
            fill_sentinel(q1);
            fill_sentinel(sc);
            const Qw4HeadQ2DqParams p{V, D, G, GS, bf, 0u, 0u, 0u};
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                const BufferView b[4] = {wq.view(), ws.view(), q1.view(), sc.view()};
                const uint64_t ng = uint64_t(V) * G;
                s.dispatch_threadgroups(P.q1_dq, uint32_t((ng + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, b, 4u, &p,
                                        sizeof p);
                return Status::Ok();
            }));
            size_t bad_bits = 0, ulp1 = 0, bad_sc = 0;
            for (uint32_t n = 0; n < V; ++n) {
                for (uint32_t g = 0; g < G; ++g) {
                    const uint16_t raw = sp[size_t(n) * KG + (g * 64u) / GS];
                    const float scale = bf ? bf2f(raw) : p6n_h2f(raw);
                    uint32_t tb[2];
                    uint16_t ts;
                    p6n_q1_twin_dq(qp + size_t(n) * D + g * 64u, scale, tb, &ts);
                    const size_t gi = size_t(n) * G + g;
                    bad_bits += std::memcmp(tb, q1.as<uint8_t>() + gi * 8u, 8) != 0;
                    const uint16_t gsc = sc.as<uint16_t>()[gi];
                    if (gsc != ts) {
                        if (std::abs(int(gsc) - int(ts)) == 1 && ts != 0u && gsc != 0u) ++ulp1;
                        else ++bad_sc;
                    }
                }
            }
            report(bad_bits == 0 && bad_sc == 0 && sc.as<uint16_t>()[size_t(9) * G] == 0u &&
                       sc.as<uint16_t>()[size_t(12) * G] == 0u,
                   "dq_head_quantize_q1_g64 group=%u %s scales: bits == twin (%zu bad), scales (%zu off by 1 ULP, %zu "
                   "worse), zero group / NaN scale -> 0, negative scale flips signs", GS, bf ? "BF16" : "FP16", bad_bits,
                   ulp1, bad_sc);
        }
    }

    // (c) qw4_head_q1_prep_x == twin (20 words per group, exact), D = 512 / 1024 / 2048, edge groups.
    for (uint32_t D : {512u, 1024u, 2048u}) {
        const uint32_t G = D / 64u;
        Buf x = make_buf(uint64_t(D) * 2u), xq = make_buf(uint64_t(G) * kP6nXqWords * 4u);
        p6m_fill_bf16(x.as<uint16_t>(), D, rng, -3.0f, 3.0f);
        for (uint32_t k = 0; k < 64u; ++k) x.as<uint16_t>()[64u + k] = (k & 1u) ? 0x8000u : 0u;  // zero group
        x.as<uint16_t>()[130] = f2bf(250.0f);                                                   // outlier
        fill_sentinel(xq);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            const P6nQ1Params p{0u, D, G, 0u};
            const BufferView b[2] = {x.view(), xq.view()};
            s.dispatch_threadgroups(P.prep, G, 1u, 1u, 32u, 1u, 1u, b, 2u, &p, sizeof p);
            return Status::Ok();
        }));
        size_t bad = 0;
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t t[kP6nXqWords];
            p6n_prep_twin(x.as<uint16_t>() + g * 64u, t);
            bad += std::memcmp(t, xq.as<uint32_t>() + g * kP6nXqWords, sizeof t) != 0;
        }
        report(bad == 0, "q1_prep_x D=%u: %u groups == twin (planes, s_x, C, bad flag; zero group + outlier) (%zu bad)",
               D, G, bad);
    }

    // (d) Q1 / Q2 stage 1 block winners (V = 5003, D = 512 / 1024 / 2048, B = 64 / 128 / 256).
    for (uint32_t D : {512u, 1024u, 2048u}) {
        const uint32_t V = 5003u, G = D / 64u;
        Buf w = make_buf(uint64_t(V) * D * 2u), q1 = make_buf(p6n_q1_bytes(V, D)), sc1 = make_buf(uint64_t(V) * G * 2u);
        Buf q2 = make_buf(head_q2_bytes(V, D)), sc2 = make_buf(head_q4_scale_bytes(V, D));
        fast_bf16(w.as<uint16_t>(), size_t(V) * D, 0.05f);
        Buf x = make_buf(uint64_t(D) * 2u);
        p6m_fill_bf16(x.as<uint16_t>(), D, rng, -1.0f, 1.0f);
        P6nHeadBufs B = p6n_head_bufs(V, D);
        const uint32_t nc64 = p6n_ncand(V, 0u);
        Buf ref_id = make_buf(uint64_t(nc64) * 4u), ref_val = make_buf(uint64_t(nc64) * 4u);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1.view(), sc1.view());
            HeadQ2QuantArgs qa{};
            qa.w = w.view(); qa.q2 = q2.view(); qa.scales = sc2.view(); qa.vocab = V; qa.d = D;
            return K().head_quantize_q2_bf16(s, qa);
        }));
        // Q2: b64 == qw4_head_q2_argmax_stage1 (blk_id / blk_val bits); b128 / b256 == merge of the b64 winners.
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            const Qw4HeadQ2Params p{V, D, G, nc64};
            const BufferView b[5] = {x.view(), q2.view(), sc2.view(), ref_val.view(), ref_id.view()};
            s.dispatch_threadgroups(P.q2s1[p6n_ci(D)], nc64, 1u, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof p);
            return Status::Ok();
        }));
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            const uint32_t nc = p6n_ncand(V, bi), m = kP6nBlk[bi] / 64u;
            fill_sentinel(B.cid);
            fill_sentinel(B.cval);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6n_enc_q2_s1(s, P, bi, V, D, x.view(), q2.view(), sc2.view(), B.cid.view(), B.cval.view());
                return Status::Ok();
            }));
            size_t bad = 0;
            for (uint32_t t = 0; t < nc; ++t) {
                float wv = std::nanf("");
                uint32_t wi = 0xFFFFFFFFu;
                for (uint32_t j = 0; j < m && t * m + j < nc64; ++j) {
                    const float v = ref_val.as<float>()[t * m + j];
                    const uint32_t i = ref_id.as<uint32_t>()[t * m + j];
                    if (p6m_better(v, i, wv, wi)) {
                        wv = v;
                        wi = i;
                    }
                }
                bad += B.cid.as<uint32_t>()[t] != wi || std::memcmp(B.cval.as<float>() + t, &wv, 4) != 0;
            }
            if (bi == 0u) {  // spec-named default qw4_head_q2_topk_stage1_c* == b64
                Buf c2 = make_buf(uint64_t(nc) * 4u), v2 = make_buf(uint64_t(nc) * 4u);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    const Qw4HeadQ2Params p{V, D, G, nc};
                    const BufferView b[5] = {x.view(), q2.view(), sc2.view(), c2.view(), v2.view()};
                    s.dispatch_threadgroups(P.q2def[p6n_ci(D)], nc, 1u, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof p);
                    return Status::Ok();
                }));
                bad += !same_bytes(c2.as<uint8_t>(), B.cid.as<uint8_t>(), size_t(nc) * 4u) ||
                       !same_bytes(v2.as<uint8_t>(), B.cval.as<uint8_t>(), size_t(nc) * 4u);
            }
            report(bad == 0, "q2_topk_stage1_c%u_b%u D=%u V=%u: %u candidates == %s (id + coarse value, 0-bit; %zu bad)",
                   1u << p6n_ci(D), kP6nBlk[bi], D, V, nc, bi == 0u ? "qw4_head_q2_argmax_stage1 blk winners"
                                                                    : "merged b64 winners", bad);
        }
        // Q1: GPU winner of each block is a valid row of the block whose FP64 twin score is the block max (1e-5 rel).
        for (uint32_t pass = 0; pass < 2u; ++pass) {  // 1 = non-finite x (NaN): every block emits its first row
            if (pass == 1u) x.as<uint16_t>()[D / 3u] = 0x7FC0u;
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                const uint32_t nc = p6n_ncand(V, bi), Bk = kP6nBlk[bi];
                fill_sentinel(B.cid);
                fill_sentinel(B.cval);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6n_enc_q1_s1(s, P, bi, V, D, x.view(), B.xq.view(), q1.view(), sc1.view(), B.cid.view(),
                                  B.cval.view());
                    return Status::Ok();
                }));
                size_t bad = 0;
                double max_rel = 0.0;
                for (uint32_t t = 0; t < nc; ++t) {
                    const uint32_t id = B.cid.as<uint32_t>()[t], r0 = t * Bk, r1 = std::min(V, r0 + Bk);
                    if (pass == 1u) {
                        bad += id != r0 || B.cval.as<float>()[t] != 0.0f;
                        continue;
                    }
                    if (id < r0 || id >= r1) {
                        ++bad;
                        continue;
                    }
                    double best = -1e300;
                    for (uint32_t n = r0; n < r1; ++n)
                        best = std::max(best, p6n_q1_score(q1.as<uint8_t>(), sc1.as<uint16_t>(), B.xq.as<uint32_t>(),
                                                           n, D));
                    const double si = p6n_q1_score(q1.as<uint8_t>(), sc1.as<uint16_t>(), B.xq.as<uint32_t>(), id, D);
                    const double tol = 1e-5 * std::max(1.0, std::fabs(best));
                    bad += si < best - tol;
                    max_rel = std::max(max_rel, std::fabs(double(B.cval.as<float>()[t]) - si) /
                                                    std::max(1.0, std::fabs(si)));
                }
                bad += max_rel > 1e-5;
                report(bad == 0, "q1_topk_stage1_c%u_b%u D=%u V=%u %s: %u block winners %s (max coarse-value rel err "
                                 "%.2e; %zu bad)", 1u << p6n_ci(D), Bk, D, V, pass ? "NaN x" : "random x", nc,
                       pass ? "== first row of each block, value 0" : "== FP64 twin block max (1e-5)", max_rel, bad);
            }
        }
    }

    // (d2) Q1 top-2 per block (V = 5003, D = 512 / 2048): {best, second} of each block == FP64 twin top-2 (1e-5).
    for (uint32_t D : {512u, 2048u}) {
        const uint32_t V = 5003u, G = D / 64u;
        Buf w = make_buf(uint64_t(V) * D * 2u), q1 = make_buf(p6n_q1_bytes(V, D)), sc1 = make_buf(uint64_t(V) * G * 2u);
        fast_bf16(w.as<uint16_t>(), size_t(V) * D, 0.05f);
        Buf x = make_buf(uint64_t(D) * 2u);
        p6m_fill_bf16(x.as<uint16_t>(), D, rng, -1.0f, 1.0f);
        P6nHeadBufs B = p6n_head_bufs(V, D);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1.view(), sc1.view());
            return Status::Ok();
        }));
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            if (pass == 1u) x.as<uint16_t>()[D / 5u] = 0x7FC0u;
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                const uint32_t nc = p6n_ncand(V, bi), Bk = kP6nBlk[bi];
                fill_sentinel(B.cid);
                fill_sentinel(B.cval);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6n_enc_q1_s1(s, P, bi, V, D, x.view(), B.xq.view(), q1.view(), sc1.view(), B.cid.view(),
                                  B.cval.view(), true);
                    return Status::Ok();
                }));
                size_t bad = 0;
                for (uint32_t t = 0; t < nc; ++t) {
                    const uint32_t i0 = B.cid.as<uint32_t>()[2u * t], i1 = B.cid.as<uint32_t>()[2u * t + 1u];
                    const uint32_t r0 = t * Bk, r1 = std::min(V, r0 + Bk);
                    if (pass == 1u) {  // NaN x: first two rows of the block (or the single row + 0xFFFFFFFF)
                        bad += i0 != r0 || i1 != (r1 - r0 >= 2u ? r0 + 1u : 0xFFFFFFFFu);
                        continue;
                    }
                    if (i0 < r0 || i0 >= r1 || (r1 - r0 >= 2u && (i1 < r0 || i1 >= r1 || i1 == i0))) {
                        ++bad;
                        continue;
                    }
                    double b1 = -1e300, b2 = -1e300;
                    for (uint32_t n = r0; n < r1; ++n) {
                        const double v = p6n_q1_score(q1.as<uint8_t>(), sc1.as<uint16_t>(), B.xq.as<uint32_t>(), n, D);
                        if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) { b2 = v; }
                    }
                    const double s0 = p6n_q1_score(q1.as<uint8_t>(), sc1.as<uint16_t>(), B.xq.as<uint32_t>(), i0, D);
                    const double s1 = p6n_q1_score(q1.as<uint8_t>(), sc1.as<uint16_t>(), B.xq.as<uint32_t>(), i1, D);
                    const double tol = 1e-5 * std::max(1.0, std::fabs(b1));
                    bad += s0 < b1 - tol || s1 < b2 - tol || s1 > s0 + tol;
                }
                report(bad == 0, "q1_top2_stage1_c%u_b%u D=%u V=%u %s: %u blocks, {best, second} %s (%zu bad)",
                       1u << p6n_ci(D), Bk, D, V, pass ? "NaN x" : "random x", nc,
                       pass ? "== first two rows" : "== FP64 twin top-2 (1e-5)", bad);
                if (bi == 1u) {  // spec-named default qw4_head_q1_topk_stage1_c* == top2 b128 (byte-identical)
                    const std::vector<uint32_t> ref_c = download<uint32_t>(B.cid, 2u * nc);
                    const std::vector<uint32_t> ref_v = download<uint32_t>(B.cval, 2u * nc);
                    fill_sentinel(B.cid);
                    fill_sentinel(B.cval);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        const P6nQ1Params p{V, D, G, nc};
                        const BufferView b0[2] = {x.view(), B.xq.view()};
                        s.dispatch_threadgroups(P.prep, G, 1u, 1u, 32u, 1u, 1u, b0, 2u, &p, sizeof p);
                        bar(s);
                        const BufferView b[5] = {B.xq.view(), q1.view(), sc1.view(), B.cid.view(), B.cval.view()};
                        s.dispatch_threadgroups(P.q1def[p6n_ci(D)], nc, 1u, 1u, 256u, 1u, 1u, b, 5u, &p, sizeof p);
                        return Status::Ok();
                    }));
                    report(same_bytes(ref_c.data(), B.cid.as<uint32_t>(), size_t(2u) * nc * 4u) &&
                               same_bytes(ref_v.data(), B.cval.as<uint32_t>(), size_t(2u) * nc * 4u),
                           "default qw4_head_q1_topk_stage1_c%u == q1_top2_stage1_c%u_b128 (D=%u, %s, byte-identical)",
                           1u << p6n_ci(D), 1u << p6n_ci(D), D, pass ? "NaN x" : "random x");
                }
            }
        }
    }

    // (e) Rerank 0-bit: qw4_head_q4_rerank_stage2_c*{,_s1} + stage 2 == greedy pick of head_q4_gemv over the candidates.
    uint32_t rr_trials = 0, rr_pass = 0;
    for (uint32_t D : {512u, 1024u, 2048u}) {
        const uint32_t V = 40000u, G = D / 64u, RB = D / 2u;
        Buf q4 = make_buf(head_q4_bytes(V, D)), sc = make_buf(head_q4_scale_bytes(V, D));
        p6m_fill_q4(q4.as<uint8_t>(), size_t(head_q4_bytes(V, D)), sc.as<uint16_t>(), size_t(V) * G);
        Buf x = make_buf(uint64_t(D) * 2u), logits = make_buf(uint64_t(V) * 4u), cid = make_buf(4096u * 4u);
        Buf bv = make_buf(4096u), bi = make_buf(4096u), oid = make_buf(16u), oval = make_buf(16u);
        uint32_t* ip = cid.as<uint32_t>();
        auto ref_logits = [&]() {
            return run_frame([&](MetalCommandStream& s) {
                HeadQ4GemvArgs ga{x.view(), q4.view(), sc.view(), logits.view(), 1u, V, D};
                return K().head_q4_gemv(s, ga);
            }).ok();
        };
        auto run_rr = [&](uint32_t n, uint32_t ri) {
            fill_sentinel(oid); fill_sentinel(oval); fill_sentinel(bi);
            return run_frame([&](MetalCommandStream& s) {
                p6n_enc_rr(s, P, ri, V, D, n, x.view(), q4.view(), sc.view(), cid.view(), bv.view(), bi.view(),
                           oid.view(), oval.view());
                return Status::Ok();
            }).ok();
        };
        auto matches = [&](uint32_t n, bool bits) {
            const P6mPick ref = p6m_ref_pick(logits.as<float>(), ip, n, V);
            const int32_t gid = oid.as<int32_t>()[0];
            const float gv = oval.as<float>()[0];
            const bool vok = (std::isnan(ref.val) && std::isnan(gv)) ||
                             (bits ? std::memcmp(&ref.val, &gv, 4) == 0 : ref.val == gv);
            if (gid != ref.id || !vok)
                std::printf("    rerank mismatch D=%u n=%u: gpu (%d, %.9g) vs ref (%d, %.9g)\n", D, n, gid, double(gv),
                            ref.id, double(ref.val));
            return gid == ref.id && vok;
        };
        p6m_fill_bf16(x.as<uint16_t>(), D, rng, -1.0f, 1.0f);
        REQUIRE_OK(ref_logits() ? Status::Ok() : Status::Err(ErrorCode::BackendError, "head_q4_gemv reference failed"));
        for (uint32_t n : {1u, 7u, 64u, 65u, 970u, 3880u, 4096u}) {
            for (uint32_t i = 0; i < n; ++i) ip[i] = (rng() % 31u == 0u) ? V + uint32_t(rng() % 100u) : uint32_t(rng() % V);
            if (n > 10u) ip[n - 1u] = ip[0];  // duplicate candidate
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                ++rr_trials;
                if (run_rr(n, ri) && matches(n, true)) ++rr_pass;
            }
        }
        if (D == 2048u) {
            p6m_fill_bf16(x.as<uint16_t>(), D, rng, -1.0f, 1.0f);
            const uint16_t* xp = x.as<uint16_t>();
            auto plant = [&](uint32_t gid, int sign, uint16_t scale_bits) {
                uint8_t* qr = q4.as<uint8_t>() + size_t(gid) * RB;
                for (uint32_t i = 0; i < RB; ++i) {
                    uint8_t byte = 0;
                    for (uint32_t h = 0; h < 2u; ++h) {
                        const bool pos = (bf2f(xp[2u * i + h]) >= 0.0f) == (sign > 0);
                        byte |= uint8_t((pos ? 0x7u : 0x9u) << (4u * h));
                    }
                    qr[i] = byte;
                }
                for (uint32_t g = 0; g < G; ++g) sc.as<uint16_t>()[size_t(gid) * G + g] = scale_bits;
            };
            // Identical maximal rows 30000 / 1234 / 20000 listed in that order -> lowest GLOBAL id 1234.
            for (uint32_t i = 0; i < 500u; ++i) ip[i] = 2000u + i * 7u;
            ip[10] = 30000u; ip[200] = 1234u; ip[499] = 20000u;
            for (uint32_t g : {30000u, 1234u, 20000u}) plant(g, +1, 0x3800u);
            bool ok = ref_logits();
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                const bool r = ok && run_rr(500u, ri) && matches(500u, true) && oid.as<int32_t>()[0] == 1234;
                report(r, "rerank%s tie-break: identical rows 30000 / 1234 / 20000 -> %d (lowest global id)",
                       ri ? "_s1" : "", oid.as<int32_t>()[0]);
            }
            sc.as<uint16_t>()[size_t(1234) * G] = 0x7E00u;  // NaN scale: must lose
            ok = ref_logits();
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                const bool r = ok && run_rr(500u, ri) && matches(500u, true) && oid.as<int32_t>()[0] == 20000;
                report(r, "rerank%s NaN scale on 1234 -> %d (want 20000)", ri ? "_s1" : "", oid.as<int32_t>()[0]);
            }
            {  // all-NaN candidates -> (lowest id, NaN)
                uint32_t mn = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < 37u; ++i) {
                    ip[i] = 5000u + i * 13u;
                    mn = std::min(mn, ip[i]);
                    sc.as<uint16_t>()[size_t(ip[i]) * G + 3u] = 0x7E00u;
                }
                ok = ref_logits();
                for (uint32_t ri = 0; ri < 2u; ++ri) {
                    const bool r = ok && run_rr(37u, ri) && matches(37u, true) && oid.as<int32_t>()[0] == int32_t(mn) &&
                                   std::isnan(oval.as<float>()[0]);
                    report(r, "rerank%s all-NaN candidates -> (%d, NaN) == (lowest id %u, NaN)", ri ? "_s1" : "",
                           oid.as<int32_t>()[0], mn);
                }
            }
            {  // zero ties: 20 zero-scale rows + 20 strongly negative rows -> lowest zero-row id, value 0
                uint32_t mn = 0xFFFFFFFFu;
                for (uint32_t i = 0; i < 40u; ++i) {
                    ip[i] = 9000u + ((i * 37u) % 40u) * 11u;
                    if (i < 20u) {
                        for (uint32_t g = 0; g < G; ++g) sc.as<uint16_t>()[size_t(ip[i]) * G + g] = 0u;
                        mn = std::min(mn, ip[i]);
                    } else {
                        plant(ip[i], -1, 0x3800u);
                    }
                }
                ok = ref_logits();
                for (uint32_t ri = 0; ri < 2u; ++ri) {
                    const bool r = ok && run_rr(40u, ri) && matches(40u, false) && oid.as<int32_t>()[0] == int32_t(mn) &&
                                   oval.as<float>()[0] == 0.0f;
                    report(r, "rerank%s zero ties -> %d == lowest zero-row id %u, value 0", ri ? "_s1" : "",
                           oid.as<int32_t>()[0], mn);
                }
            }
            {  // only out-of-range candidates -> (-1, NaN)
                for (uint32_t i = 0; i < 9u; ++i) ip[i] = V + i;
                for (uint32_t ri = 0; ri < 2u; ++ri) {
                    const bool r = run_rr(9u, ri) && oid.as<int32_t>()[0] == -1 && std::isnan(oval.as<float>()[0]);
                    report(r, "rerank%s only out-of-range ids -> (%d, NaN) (want -1)", ri ? "_s1" : "",
                           oid.as<int32_t>()[0]);
                }
            }
        }
    }
    report(rr_pass == rr_trials, "rerank_stage2_c{1,2,4}{,_s1} + stage 2 == greedy pick of qw4_head_q4_gemv over the "
                                 "candidates (random / duplicate / out-of-range ids, n_cand 1..4096): %u / %u 0-bit",
           rr_pass, rr_trials);
}

// Planted-distribution agreement of both variants with the full-vocabulary Q4 argmax at Qwen4-35B geometry.
void test_p6n_head_recall() {
    std::printf("\n[test_p6n_head_recall] P6N coarse-to-fine draft heads vs full-vocab qw4_head_q4_argmax (V = 248320, "
                "D = 2048, tables quantized from ONE BF16 W)\n");
    P6nHeadPipes P;
    REQUIRE_OK(p6n_load_head(&P));
    OptsGuard og(m5_default_opts());
    const uint32_t V = 248320u, D = 2048u, G = D / 64u, NCLS = 5u, NPC = 40u, NT = NCLS * NPC;
    Buf q4 = make_buf(head_q4_bytes(V, D)), sc4 = make_buf(head_q4_scale_bytes(V, D));
    Buf q2 = make_buf(head_q2_bytes(V, D)), sc2 = make_buf(head_q4_scale_bytes(V, D));
    Buf q1 = make_buf(p6n_q1_bytes(V, D)), sc1 = make_buf(uint64_t(V) * G * 2u);
    Buf xs = make_buf(uint64_t(NT) * D * 2u);
    std::mt19937 rng(0x50364E52u);
    p6m_fill_bf16(xs.as<uint16_t>(), size_t(NT) * D, rng, -1.0f, 1.0f);
    // Trial t (class t / NPC) owns ids [1240 t, 1240 t + 1240): top id A = 1240 t + 17; class tops (bulk sigma ~0.75,
    // bulk max ~3.4): 0 spike 12 | 1 realistic 8 / 7 / 6.6 / 6.3 / 6.0 (A + 256 k: distinct 256-blocks) | 2 close
    // 6.0 / 5.85 / 5.7 (distinct blocks) | 3 same-block 6.0 at A, 5.85 at A + 1 (SAME 64-block), 5.7 at A + 512 | 4 bulk.
    {
        Buf w = make_buf(uint64_t(V) * D * 2u);
        uint16_t* wp = w.as<uint16_t>();
        fast_bf16(wp, size_t(V) * D, 0.05f);
        for (uint32_t t = 0; t < NT; ++t) {
            const uint32_t cls = t / NPC, A = 1240u * t + 17u;
            const uint16_t* x = xs.as<uint16_t>() + size_t(t) * D;
            if (cls == 0u) {
                p6n_plant(wp, A, D, x, 12.0);
            } else if (cls == 1u) {
                const double tops[5] = {8.0, 7.0, 6.6, 6.3, 6.0};
                for (uint32_t k = 0; k < 5u; ++k) p6n_plant(wp, A + 256u * k, D, x, tops[k]);
            } else if (cls == 2u) {
                p6n_plant(wp, A, D, x, 6.0);
                p6n_plant(wp, A + 256u, D, x, 5.85);
                p6n_plant(wp, A + 512u, D, x, 5.7);
            } else if (cls == 3u) {
                p6n_plant(wp, A, D, x, 6.0);
                p6n_plant(wp, A + 1u, D, x, 5.85);
                p6n_plant(wp, A + 512u, D, x, 5.7);
            }
        }
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ4QuantArgs a4{w.view(), q4.view(), sc4.view(), V, D};
            TRY_ST(K().head_quantize_q4_g64(s, a4));
            HeadQ2QuantArgs a2{};
            a2.w = w.view(); a2.q2 = q2.view(); a2.scales = sc2.view(); a2.vocab = V; a2.d = D;
            TRY_ST(K().head_quantize_q2_bf16(s, a2));
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1.view(), sc1.view());
            return Status::Ok();
        }));
    }
    report(head_q2_total_bytes(V, D) == uint64_t(V) * D / 4u + uint64_t(V) * D / 32u &&
               p6n_q1_bytes(V, D) + uint64_t(V) * G * 2u == uint64_t(V) * D / 8u + uint64_t(V) * D / 32u,
           "table sizes: Q4 %.1f MB | Q2 %.1f MB (Variant A, +resident) | Q1 %.1f MB (Variant B, +resident)",
           head_q4_total_bytes(V, D) / 1e6, head_q2_total_bytes(V, D) / 1e6,
           (p6n_q1_bytes(V, D) + uint64_t(V) * G * 2u) / 1e6);
    const uint32_t nb = head_q4_blocks(V);
    Buf fbv = make_buf(uint64_t(nb) * 4u), fbi = make_buf(uint64_t(nb) * 4u), fid = make_buf(16u), fval = make_buf(16u);
    P6nHeadBufs B = p6n_head_bufs(V, D);
    uint32_t agree[3][3][NCLS] = {}, incand[3][3][NCLS] = {};
    uint32_t inv_ok = 0, inv_tot = 0, s1_same = 0, s1_tot = 0;
    int32_t s8_id = 0;
    float s8_val = 0.0f;
    for (uint32_t t = 0; t < NT; ++t) {
        const uint32_t cls = t / NPC;
        const BufferView x = xs.at(uint64_t(t) * D * 2u, uint64_t(D) * 2u);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ4ArgmaxArgs ha{x, q4.view(), sc4.view(), fbv.view(), fbi.view(), fid.view(), fval.view(), V, D};
            return K().head_q4_argmax(s, ha);
        }));
        const int32_t ref_id = fid.as<int32_t>()[0];
        const float ref_val = fval.as<float>()[0];
        for (uint32_t var = 0; var < 3u; ++var) {
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                for (uint32_t ri = 0; ri < (bi == 0u ? 2u : 1u); ++ri) {
                    fill_sentinel(B.oid);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        p6n_enc_pipe(s, P, var, bi, ri, V, D, x, var ? q1.view() : q2.view(),
                                     var ? sc1.view() : sc2.view(), q4.view(), sc4.view(), B);
                        return Status::Ok();
                    }));
                    const bool same = B.oid.as<int32_t>()[0] == ref_id && std::memcmp(B.oval.as<float>(), &ref_val, 4) == 0;
                    if (ri == 1u) {  // _s1 rerank must equal the s8 rerank result exactly (id + value bits)
                        ++s1_tot;
                        s1_same += B.oid.as<int32_t>()[0] == s8_id && std::memcmp(B.oval.as<float>(), &s8_val, 4) == 0;
                        continue;
                    }
                    s8_id = B.oid.as<int32_t>()[0];
                    s8_val = B.oval.as<float>()[0];
                    bool in = false;
                    const uint32_t nc = p6n_var_cands(var, V, bi);
                    for (uint32_t i = 0; i < nc && !in; ++i) in = int32_t(B.cid.as<uint32_t>()[i]) == ref_id;
                    agree[var][bi][cls] += same;
                    incand[var][bi][cls] += in;
                    ++inv_tot;
                    inv_ok += !in || same;  // whenever the Q4 argmax is a candidate, the output is 0-bit the full head
                }
            }
        }
    }
    report(inv_ok == inv_tot, "invariant: Q4 argmax row among candidates => output == full-vocab Q4 argmax (id + value "
                              "bits): %u / %u", inv_ok, inv_tot);
    report(s1_same == s1_tot, "rerank _s1 (8 cands / TG) agrees with the s8 path's outcome: %u / %u", s1_same, s1_tot);
    const char* cls_name[NCLS] = {"spike(+12)", "realistic top-5", "close top-3 (0.15 gaps)", "same-64-block close",
                                  "bulk (no plant)"};
    for (uint32_t var = 0; var < 3u; ++var) {
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            std::printf("  [RECALL] %-10s -> Q4 rerank B=%3u (%4u cands):", kP6nVarName[var], kP6nBlk[bi],
                        p6n_var_cands(var, V, bi));
            uint32_t tot = 0;
            for (uint32_t c = 0; c < NCLS; ++c) {
                std::printf(" %s %u/%u", cls_name[c], agree[var][bi][c], NPC);
                if (c < 4u) tot += agree[var][bi][c];
            }
            std::printf(" | planted %u/%u = %.1f%%\n", tot, 4u * NPC, 100.0 * tot / (4.0 * NPC));
            report(agree[var][bi][0] == NPC && agree[var][bi][1] == NPC,
                   "%s B=%u: spike + realistic top-5 classes 100%% agreement with full Q4 argmax (%u/%u, %u/%u)",
                   kP6nVarName[var], kP6nBlk[bi], agree[var][bi][0], NPC, agree[var][bi][1], NPC);
        }
    }
    // Edge: all-NaN x and all-zero x -> both variants == full Q4 argmax (0, NaN) / (0, 0).
    for (uint32_t edge = 0; edge < 2u; ++edge) {
        Buf xe = make_buf(uint64_t(D) * 2u);
        for (uint32_t k = 0; k < D; ++k) xe.as<uint16_t>()[k] = edge == 0u ? 0x7FC0u : 0u;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ4ArgmaxArgs ha{xe.view(), q4.view(), sc4.view(), fbv.view(), fbi.view(), fid.view(), fval.view(), V, D};
            return K().head_q4_argmax(s, ha);
        }));
        bool ok = true;
        for (uint32_t var = 0; var < 3u; ++var) {
            for (uint32_t bi = 0; bi < 3u; ++bi) {
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6n_enc_pipe(s, P, var, bi, 0u, V, D, xe.view(), var ? q1.view() : q2.view(),
                                 var ? sc1.view() : sc2.view(), q4.view(), sc4.view(), B);
                    return Status::Ok();
                }));
                ok = ok && B.oid.as<int32_t>()[0] == fid.as<int32_t>()[0] &&
                     std::memcmp(B.oval.as<float>(), fval.as<float>(), 4) == 0;
            }
        }
        report(ok && fid.as<int32_t>()[0] == 0, "%s x: all 3 variants x B={64,128,256} == full Q4 argmax (%d, %g)",
               edge == 0u ? "all-NaN" : "all-zero", fid.as<int32_t>()[0], double(fval.as<float>()[0]));
    }
}

// Paired ABBA at Qwen4-35B draft-head geometry. Every arm rotates 8 x vectors; Variant B alternates 2 Q1 table copies
// (2 x 79.5 MB) so neither coarse table can sit in the SLC across reps.
void test_p6n_head_bench() {
    std::printf("\n[p6n_head_bench] P6N MTP draft head paired ABBA (A = coarse-to-fine, B = full Q4 argmax c4 + stage 2; "
                "V = 248320, D = 2048)\n");
    P6nHeadPipes P;
    REQUIRE_OK(p6n_load_head(&P));
    OptsGuard og(m5_default_opts());
    const uint32_t V = 248320u, D = 2048u, G = D / 64u, NX = 8u;
    Buf q4 = make_buf(head_q4_bytes(V, D)), sc4 = make_buf(head_q4_scale_bytes(V, D));
    Buf q2 = make_buf(head_q2_bytes(V, D)), sc2 = make_buf(head_q4_scale_bytes(V, D));
    Buf q1[2] = {make_buf(p6n_q1_bytes(V, D)), make_buf(p6n_q1_bytes(V, D))};
    Buf sc1[2] = {make_buf(uint64_t(V) * G * 2u), make_buf(uint64_t(V) * G * 2u)};
    Buf xs = make_buf(uint64_t(NX) * D * 2u);
    fast_bf16(xs.as<uint16_t>(), size_t(NX) * D, 1.0f);
    {
        Buf w = make_buf(uint64_t(V) * D * 2u);
        fast_bf16(w.as<uint16_t>(), size_t(V) * D, 0.05f);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ4QuantArgs a4{w.view(), q4.view(), sc4.view(), V, D};
            TRY_ST(K().head_quantize_q4_g64(s, a4));
            HeadQ2QuantArgs a2{};
            a2.w = w.view(); a2.q2 = q2.view(); a2.scales = sc2.view(); a2.vocab = V; a2.d = D;
            TRY_ST(K().head_quantize_q2_bf16(s, a2));
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1[0].view(), sc1[0].view());
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1[1].view(), sc1[1].view());
            return Status::Ok();
        }));
    }
    const uint32_t nb = head_q4_blocks(V);
    Buf fbv = make_buf(uint64_t(nb) * 4u), fbi = make_buf(uint64_t(nb) * 4u), fid = make_buf(16u), fval = make_buf(16u);
    P6nHeadBufs B = p6n_head_bufs(V, D);
    auto xv = [&](uint32_t i) { return xs.at(uint64_t(i % NX) * D * 2u, uint64_t(D) * 2u); };
    uint32_t cb = 0;
    auto full = [&](MetalCommandStream& s) {
        HeadQ4ArgmaxArgs ha{xv(cb++), q4.view(), sc4.view(), fbv.view(), fbi.view(), fid.view(), fval.view(), V, D};
        return K().head_q4_argmax(s, ha);
    };
    const double q4b = double(head_q4_total_bytes(V, D));
    for (uint32_t var = 0; var < 3u; ++var) {
        for (uint32_t bi = 0; bi < 3u; ++bi) {
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                uint32_t cc = 0;
                char label[112];
                std::snprintf(label, sizeof label, "P6N draft %s b%u rr%s vs full Q4", kP6nVarName[var], kP6nBlk[bi],
                              ri ? "_s1" : "_s8");
                abba_pair(label, q4b, 12, full, [&](MetalCommandStream& s) {
                    const uint32_t i = cc++;
                    p6n_enc_pipe(s, P, var, bi, ri, V, D, xv(i), var ? q1[i & 1u].view() : q2.view(),
                                 var ? sc1[i & 1u].view() : sc2.view(), q4.view(), sc4.view(), B);
                    return Status::Ok();
                });
            }
        }
    }
    // Stage-1-only cost (coarse stream without the rerank) for the best block size, to split the budget.
    for (uint32_t var = 0; var < 2u; ++var) {
        uint32_t cc = 0;
        char label[112];
        std::snprintf(label, sizeof label, "P6N stage-1 only %c %s b256 vs full Q4", var ? 'B' : 'A', var ? "Q1" : "Q2");
        abba_pair(label, q4b, 12, full, [&](MetalCommandStream& s) {
            const uint32_t i = cc++;
            if (var == 0u) p6n_enc_q2_s1(s, P, 2u, V, D, xv(i), q2.view(), sc2.view(), B.cid.view(), B.cval.view());
            else p6n_enc_q1_s1(s, P, 2u, V, D, xv(i), B.xq.view(), q1[i & 1u].view(), sc1[i & 1u].view(), B.cid.view(),
                               B.cval.view());
            return Status::Ok();
        });
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6N fused MTP input projection qw4_mtp_fc_hc_write_r{1,2,4,8}{,n2} (IEEE-strict): 0-bit == 2 x bf16_gemv (fc_embedding
// n rows, fc_hidden n * hc rows) + barrier + qw4_hc_write (X and mehat), rows-exact, paired ABBA (keep only if >= 1.05x).
// ---------------------------------------------------------------------------------------------------------
struct P6nFcParams {
    uint32_t rows, d, hc_count, x_stride, x_row_stride, inj_stride, pad0, pad1;
};
static_assert(sizeof(P6nFcParams) == 32, "P6nFcParams layout (Qw4MtpFcHcParams)");

struct P6nFcVariant {
    const char* name;
    uint32_t    rt, nr;
};
const P6nFcVariant kP6nFc[] = {{"qw4_mtp_fc_hc_write_r1", 1u, 1u}, {"qw4_mtp_fc_hc_write_r2", 2u, 1u},
                               {"qw4_mtp_fc_hc_write_r4", 4u, 1u}, {"qw4_mtp_fc_hc_write_r8", 8u, 1u},
                               {"qw4_mtp_fc_hc_write_r1n2", 1u, 2u}, {"qw4_mtp_fc_hc_write_r2n2", 2u, 2u}};
constexpr uint32_t kP6nNumFc = sizeof(kP6nFc) / sizeof(kP6nFc[0]);

void p6n_fc_enc(MetalCommandStream& s, const MetalPipeline& k, const P6nFcVariant& v, const P6nFcParams& p,
                const BufferView& men, const BufferView& mn, const BufferView& we, const BufferView& wh,
                const BufferView& X, const BufferView& mehat, const BufferView& inj) {
    const BufferView b[7] = {men, mn, we, wh, X, mehat, inj};
    s.dispatch_threadgroups(k, (p.d + 8u * v.nr - 1u) / (8u * v.nr), (p.rows + v.rt - 1u) / v.rt, 1u, 256u, 1u, 1u, b,
                            7u, &p, sizeof p);
}

// Production MTP emb_fc on the IEEE GEMV path (qwen4_graph encode_mtp, decode / verify rows).
Status p6n_fc_base(MetalCommandStream& s, uint32_t n, uint32_t D, uint32_t HC, const BufferView& men,
                   const BufferView& mn, const BufferView& we, const BufferView& wh, const BufferView& X,
                   const BufferView& mehat, const BufferView& inj) {
    Bf16GemvArgs g{};
    g.x = men; g.w = we; g.y = mehat; g.rows = n; g.n = D; g.k = D;
    TRY_ST(K().bf16_gemv(s, g));
    Bf16GemvArgs h{};
    h.x = mn; h.w = wh; h.y = X; h.rows = n * HC; h.n = D; h.k = D;
    TRY_ST(K().bf16_gemv(s, h));
    bar(s);
    HcWriteArgs hw{};
    hw.x = X; hw.y = mehat; hw.inj = inj; hw.rows = n; hw.d_model = D; hw.hc_count = HC;
    return K().hc_write(s, hw);
}

void test_p6n_mtp_fc() {
    std::printf("\n[test_p6n_mtp_fc] fused qw4_mtp_fc_hc_write == 2 x bf16_gemv + qw4_hc_write (0-bit), rows-exact, ABBA\n");
    MetalPipeline pk[kP6nNumFc];
    for (uint32_t i = 0; i < kP6nNumFc; ++i) REQUIRE_OK(g_gpu->dev->get_pipeline(kP6nFc[i].name, &pk[i]));
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364E46u);
    const uint32_t HC = 4u, NMAX = 8u;
    uint32_t ok = 0, tot = 0;
    for (uint32_t D : {256u, 2048u}) {
        Buf we = make_buf(uint64_t(D) * D * 2u), wh = make_buf(uint64_t(D) * D * 2u);
        Buf men = make_buf(uint64_t(NMAX) * D * 2u), mn = make_buf(uint64_t(NMAX) * HC * D * 2u);
        Buf inj = make_buf(uint64_t(NMAX) * HC * 2u), X0 = make_buf(uint64_t(NMAX) * HC * D * 2u);
        Buf Xr = make_buf(uint64_t(NMAX) * HC * D * 2u), Xc = make_buf(uint64_t(NMAX) * HC * D * 2u);
        Buf er = make_buf(uint64_t(NMAX) * D * 2u), ec = make_buf(uint64_t(NMAX) * D * 2u);
        p6m_fill_bf16(we.as<uint16_t>(), size_t(D) * D, rng, -0.06f, 0.06f);
        p6m_fill_bf16(wh.as<uint16_t>(), size_t(D) * D, rng, -0.06f, 0.06f);
        p6m_fill_bf16(men.as<uint16_t>(), size_t(NMAX) * D, rng, -2.0f, 2.0f);
        p6m_fill_bf16(mn.as<uint16_t>(), size_t(NMAX) * HC * D, rng, -2.0f, 2.0f);
        p6m_plant_edges(men.as<uint16_t>(), size_t(NMAX) * D, 97, rng);
        p6m_plant_edges(mn.as<uint16_t>(), size_t(NMAX) * HC * D, 89, rng);
        p6m_plant_edges(we.as<uint16_t>(), size_t(D) * D, 1013, rng);
        p6m_fill_bf16(X0.as<uint16_t>(), size_t(NMAX) * HC * D, rng, -1.0f, 1.0f);  // X is overwritten by fc_hidden
        for (uint32_t pass = 0; pass < 2u; ++pass) {  // 0: inj = 1 (production sc.ones) | 1: random inj
            for (uint32_t i = 0; i < NMAX * HC; ++i)
                inj.as<uint16_t>()[i] = pass == 0u ? f2bf(1.0f) : f2bf(0.25f + float(rng() % 1000u) * 1.5e-3f);
            for (uint32_t n = 1; n <= NMAX; ++n) {
                fill_sentinel(Xr); fill_sentinel(er);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    return p6n_fc_base(s, n, D, HC, men.view(), mn.view(), we.view(), wh.view(), Xr.view(), er.view(),
                                       inj.view());
                }));
                for (uint32_t v = 0; v < kP6nNumFc; ++v) {
                    fill_sentinel(Xc); fill_sentinel(ec);
                    const P6nFcParams p{n, D, HC, D, HC * D, HC, 0u, 0u};
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        p6n_fc_enc(s, pk[v], kP6nFc[v], p, men.view(), mn.view(), we.view(), wh.view(), Xc.view(),
                                   ec.view(), inj.view());
                        return Status::Ok();
                    }));
                    ++tot;
                    const bool same = same_bytes(Xr.as<uint8_t>(), Xc.as<uint8_t>(), size_t(n) * HC * D * 2u) &&
                                      same_bytes(er.as<uint8_t>(), ec.as<uint8_t>(), size_t(n) * D * 2u);
                    if (same) ++ok;
                    else std::printf("    mismatch %s D=%u n=%u inj=%s\n", kP6nFc[v].name, D, n, pass ? "rand" : "1");
                }
            }
        }
        // rows-exact: row r of the n = 8 call (r8 and r4 tiles) == the n = 1 call on row r (r1).
        bool ex = true;
        for (uint32_t v : {2u, 3u}) {
            const P6nFcParams p8{8u, D, HC, D, HC * D, HC, 0u, 0u};
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6n_fc_enc(s, pk[v], kP6nFc[v], p8, men.view(), mn.view(), we.view(), wh.view(), Xc.view(), ec.view(),
                           inj.view());
                return Status::Ok();
            }));
            for (uint32_t r = 0; r < 8u; ++r) {
                const P6nFcParams p1{1u, D, HC, D, HC * D, HC, 0u, 0u};
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6n_fc_enc(s, pk[0], kP6nFc[0], p1, men.from(uint64_t(r) * D * 2u),
                               mn.from(uint64_t(r) * HC * D * 2u), we.view(), wh.view(), Xr.view(), er.view(),
                               inj.from(uint64_t(r) * HC * 2u));
                    return Status::Ok();
                }));
                ex = ex && same_bytes(Xr.as<uint8_t>(), Xc.as<uint8_t>() + size_t(r) * HC * D * 2u, size_t(HC) * D * 2u) &&
                     same_bytes(er.as<uint8_t>(), ec.as<uint8_t>() + size_t(r) * D * 2u, size_t(D) * 2u);
            }
        }
        report(ex, "mtp_fc_hc_write D=%u rows-exact: row r of n = 8 (r4 / r8 tiles) == n = 1 call on row r (0-bit)", D);
    }
    report(ok == tot, "mtp_fc_hc_write_r{1,2,4,8}{,n2} == bf16_gemv(fc_e) + bf16_gemv(fc_h) + hc_write (X + mehat, 0-bit; "
                      "D = 256 / 2048, n = 1..8, inj = 1 / random, edge BF16): %u / %u", ok, tot);

    // Paired ABBA at Qwen4-35B geometry (D = 2048, hc = 4); weights cycled over NW = 40 copies (16 MB each pair).
    const uint32_t D = 2048u, NW = 40u;
    Buf we = make_buf(uint64_t(NW) * D * D * 2u), wh = make_buf(uint64_t(NW) * D * D * 2u);
    fast_bf16(we.as<uint16_t>(), size_t(NW) * D * D, 0.05f);
    fast_bf16(wh.as<uint16_t>(), size_t(NW) * D * D, 0.05f);
    Buf men = make_buf(uint64_t(NMAX) * D * 2u), mn = make_buf(uint64_t(NMAX) * HC * D * 2u);
    Buf inj = make_buf(uint64_t(NMAX) * HC * 2u), X = make_buf(uint64_t(NMAX) * HC * D * 2u), e = make_buf(uint64_t(NMAX) * D * 2u);
    fast_bf16(men.as<uint16_t>(), size_t(NMAX) * D, 2.0f);
    fast_bf16(mn.as<uint16_t>(), size_t(NMAX) * HC * D, 2.0f);
    for (uint32_t i = 0; i < NMAX * HC; ++i) inj.as<uint16_t>()[i] = f2bf(1.0f);
    auto wslice = [&](const Buf& b, uint32_t i) { return b.at(uint64_t(i % NW) * D * D * 2u, uint64_t(D) * D * 2u); };
    const double bytes = 2.0 * D * D * 2.0;
    for (uint32_t n : {1u, 2u, 4u, 5u, 8u}) {
        for (uint32_t v = 0; v < kP6nNumFc; ++v) {
            if (kP6nFc[v].nr == 2u && n > 2u) continue;
            if (kP6nFc[v].rt > 1u && kP6nFc[v].rt / 2u >= n && !(n == 5u && kP6nFc[v].rt == 8u)) continue;
            uint32_t wb = 0u, wc = 0u;
            char label[112];
            std::snprintf(label, sizeof label, "P6N mtp_fc n=%u %s vs 2x gemv+hc_write", n,
                          kP6nFc[v].name + std::strlen("qw4_mtp_fc_hc_write_"));
            const P6nFcParams p{n, D, HC, D, HC * D, HC, 0u, 0u};
            abba_pair(label, bytes, 40,
                      [&](MetalCommandStream& s) {
                          const uint32_t i = wb++;
                          return p6n_fc_base(s, n, D, HC, men.view(), mn.view(), wslice(we, i), wslice(wh, i), X.view(),
                                             e.view(), inj.view());
                      },
                      [&](MetalCommandStream& s) {
                          const uint32_t i = wc++;
                          p6n_fc_enc(s, pk[v], kP6nFc[v], p, men.view(), mn.view(), wslice(we, i), wslice(wh, i),
                                     X.view(), e.view(), inj.view());
                          return Status::Ok();
                      });
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6N host wrappers (Qwen4Kernels::head_quantize_q1_g64 / dq_head_quantize_q1_g64 / head_q1_rerank_argmax /
// mtp_fc_hc_write / router_gemm_bf16_p6n): each wrapper is 0-bit vs the raw-pipeline encoders above (or vs bf16_gemv +
// hc_write), with every same-typed param field carrying a DISTINCT value (vocab != d, groups != n_blocks, padded
// x / y / inj strides, ragged V / M / N) so a host-struct field-order bug, a wrong grid or a wrong kernel choice
// diverges; padding outside the logical outputs must stay untouched. Plus argument rejection.
// ---------------------------------------------------------------------------------------------------------
void test_p6n_wrappers() {
    std::printf("\n[test_p6n_wrappers] P6N host-wrapper ABI: Q1 quantisers / Q1 rerank argmax / mtp_fc_hc_write / router "
                "GEMM == raw pipelines (0-bit)\n");
    P6nHeadPipes P;
    REQUIRE_OK(p6n_load_head(&P));
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364E57u);
    constexpr uint64_t kPad = 64u;  // bytes of sentinel tail after every output

    // (a) head_quantize_q1_g64 (BF16 head) == qw4_head_quantize_q1_g64_bf16 raw dispatch.
    for (uint32_t D : {512u, 1024u, 2048u}) {
        const uint32_t V = 1003u, G = D / 64u;
        Buf w = make_buf(uint64_t(V) * D * 2u);
        fast_bf16(w.as<uint16_t>(), size_t(V) * D, 0.05f);
        w.as<uint16_t>()[size_t(7) * D + 3u] = 0x7FC0u;  // NaN group -> scale 0
        Buf q1r = make_buf(head_q1_bytes(V, D) + kPad), scr = make_buf(head_q4_scale_bytes(V, D) + kPad);
        Buf q1w = make_buf(head_q1_bytes(V, D) + kPad), scw = make_buf(head_q4_scale_bytes(V, D) + kPad);
        for (const Buf* b : {&q1r, &scr, &q1w, &scw}) fill_sentinel(*b);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            p6n_enc_q1_quant(s, P, V, D, w.view(), q1r.view(), scr.view());
            HeadQ1QuantArgs a{};
            a.w = w.view(); a.q1 = q1w.view(); a.scales = scw.view(); a.vocab = V; a.d = D;
            return K().head_quantize_q1_g64(s, a);
        }));
        const bool same = same_bytes(q1r.as<uint8_t>(), q1w.as<uint8_t>(), size_t(q1r.bytes())) &&
                          same_bytes(scr.as<uint8_t>(), scw.as<uint8_t>(), size_t(scr.bytes()));
        const bool pad = count_sentinel_u32(q1w.as<uint32_t>() + head_q1_bytes(V, D) / 4u, kPad / 4u) == kPad / 4u;
        report(same && pad && scw.as<uint16_t>()[size_t(7) * G] == 0u,
               "K().head_quantize_q1_g64 D=%u V=%u (G=%u) == raw qw4_head_quantize_q1_g64_bf16 (codes + scales + "
               "padding 0-bit)", D, V, G);
    }

    // (b) dq_head_quantize_q1_g64 (INT8 + F16 / BF16 scales, group 64 / 128) == raw qw4_dq_head_quantize_q1_g64.
    for (uint32_t D : {512u, 2048u}) {
        for (uint32_t GS : {64u, 128u}) {
            for (uint32_t bf = 0; bf < 2u; ++bf) {
                const uint32_t V = 777u, KG = D / GS, G = D / 64u;
                Buf wq = make_buf(uint64_t(V) * D), ws = make_buf(uint64_t(V) * KG * 2u);
                for (size_t i = 0; i < size_t(V) * D; ++i) wq.as<int8_t>()[i] = int8_t(int(fast_u64() % 255u) - 127);
                for (size_t i = 0; i < size_t(V) * KG; ++i) {
                    const float f = 0.001f + float(fast_u64() % 1000u) * 1e-5f;
                    ws.as<uint16_t>()[i] = bf ? f2bf((i % 7u) == 3u ? -f : f) : p6m_f16_bits((i % 7u) == 3u ? -f : f);
                }
                Buf q1r = make_buf(head_q1_bytes(V, D) + kPad), scr = make_buf(head_q4_scale_bytes(V, D) + kPad);
                Buf q1w = make_buf(head_q1_bytes(V, D) + kPad), scw = make_buf(head_q4_scale_bytes(V, D) + kPad);
                for (const Buf* b : {&q1r, &scr, &q1w, &scw}) fill_sentinel(*b);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    const Qw4HeadQ2DqParams p{V, D, G, GS, bf, 0u, 0u, 0u};
                    const BufferView b[4] = {wq.view(), ws.view(), q1r.view(), scr.view()};
                    s.dispatch_threadgroups(P.q1_dq, uint32_t((uint64_t(V) * G + 255u) / 256u), 1u, 1u, 256u, 1u, 1u, b,
                                            4u, &p, sizeof p);
                    DqHeadQ1QuantArgs a{};
                    a.q = wq.view(); a.s = ws.view(); a.q1 = q1w.view(); a.scales = scw.view();
                    a.vocab = V; a.d = D; a.group_size = GS; a.scale_bf16 = bf != 0u;
                    return K().dq_head_quantize_q1_g64(s, a);
                }));
                report(same_bytes(q1r.as<uint8_t>(), q1w.as<uint8_t>(), size_t(q1r.bytes())) &&
                           same_bytes(scr.as<uint8_t>(), scw.as<uint8_t>(), size_t(scr.bytes())),
                       "K().dq_head_quantize_q1_g64 D=%u group=%u %s scales V=%u == raw qw4_dq_head_quantize_q1_g64 "
                       "(0-bit incl. padding)", D, GS, bf ? "BF16" : "F16", V);
            }
        }
    }

    // (c) head_q1_rerank_argmax (top2_b128 default + top1_b256) == raw prep | stage 1 | rerank _s1 | stage 2, and on a
    //     planted winner == the full-vocab K().head_q4_argmax (id + value bits).
    for (uint32_t D : {512u, 1024u, 2048u}) {
        const uint32_t V = 4099u, G = D / 64u;  // V % 128 != 0, % 256 != 0
        Buf w = make_buf(uint64_t(V) * D * 2u), xs = make_buf(uint64_t(4u) * D * 2u);
        fast_bf16(w.as<uint16_t>(), size_t(V) * D, 0.05f);
        p6m_fill_bf16(xs.as<uint16_t>(), size_t(4u) * D, rng, -1.0f, 1.0f);
        // trial 0 random x, trial 1 planted spike (id 2053), trial 2 planted same-block runner-up (2600 / 2601), 3 NaN x.
        p6n_plant(w.as<uint16_t>(), 2053u, D, xs.as<uint16_t>() + size_t(1) * D, 12.0);
        p6n_plant(w.as<uint16_t>(), 2600u, D, xs.as<uint16_t>() + size_t(2) * D, 6.0);
        p6n_plant(w.as<uint16_t>(), 2601u, D, xs.as<uint16_t>() + size_t(2) * D, 5.85);
        xs.as<uint16_t>()[size_t(3) * D + 5u] = 0x7FC0u;
        Buf q1 = make_buf(head_q1_bytes(V, D)), sc1 = make_buf(head_q4_scale_bytes(V, D));
        Buf q4 = make_buf(head_q4_bytes(V, D)), sc4 = make_buf(head_q4_scale_bytes(V, D));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ1QuantArgs a{};
            a.w = w.view(); a.q1 = q1.view(); a.scales = sc1.view(); a.vocab = V; a.d = D;
            TRY_ST(K().head_quantize_q1_g64(s, a));
            HeadQ4QuantArgs a4{w.view(), q4.view(), sc4.view(), V, D};
            return K().head_quantize_q4_g64(s, a4);
        }));
        const uint32_t ncmax = head_q1_max_cands(V);
        P6nHeadBufs R = p6n_head_bufs(V, D);
        Buf xq = make_buf(head_q1_xq_bytes(D) + kPad), cid = make_buf(uint64_t(ncmax) * 4u + kPad);
        Buf cval = make_buf(uint64_t(ncmax) * 4u + kPad), bv = make_buf(uint64_t(head_q1_rerank_blocks(ncmax)) * 4u);
        Buf bi = make_buf(uint64_t(head_q1_rerank_blocks(ncmax)) * 4u), oid = make_buf(16u), oval = make_buf(16u);
        const uint32_t nb4 = head_q4_blocks(V);
        Buf fbv = make_buf(uint64_t(nb4) * 4u), fbi = make_buf(uint64_t(nb4) * 4u), fid = make_buf(16u),
            fval = make_buf(16u);
        for (uint32_t mode = 0; mode < 2u; ++mode) {
            const HeadQ1Mode hm = mode ? HeadQ1Mode::Top1B256 : HeadQ1Mode::Top2B128;
            const uint32_t blk_i = mode ? 2u : 1u, nc = head_q1_cands(V, hm);
            uint32_t same = 0, planted = 0;
            for (uint32_t t = 0; t < 4u; ++t) {
                const BufferView x = xs.at(uint64_t(t) * D * 2u, uint64_t(D) * 2u);
                for (const Buf* b : {&xq, &cid, &cval, &oid, &oval, &R.xq, &R.cid, &R.oid, &R.oval}) fill_sentinel(*b);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6n_enc_q1_s1(s, P, blk_i, V, D, x, R.xq.view(), q1.view(), sc1.view(), R.cid.view(), R.cval.view(),
                                  mode == 0u);
                    bar(s);
                    p6n_enc_rr(s, P, 1u, V, D, nc, x, q4.view(), sc4.view(), R.cid.view(), R.bv.view(), R.bi.view(),
                               R.oid.view(), R.oval.view());
                    return Status::Ok();
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    HeadQ1RerankArgs a{};
                    a.x = x; a.q1 = q1.view(); a.q1_scales = sc1.view(); a.q4 = q4.view(); a.q4_scales = sc4.view();
                    a.xq = xq.view(); a.cand_id = cid.view(); a.cand_val = cval.view(); a.blk_val = bv.view();
                    a.blk_id = bi.view(); a.out_id = oid.view(); a.out_val = oval.view(); a.vocab = V; a.d = D;
                    a.mode = hm;
                    return K().head_q1_rerank_argmax(s, a);
                }));
                const bool eq = same_bytes(R.xq.as<uint8_t>(), xq.as<uint8_t>(), size_t(head_q1_xq_bytes(D))) &&
                                same_bytes(R.cid.as<uint8_t>(), cid.as<uint8_t>(), size_t(nc) * 4u) &&
                                same_bytes(R.cval.as<uint8_t>(), cval.as<uint8_t>(), size_t(nc) * 4u) &&
                                same_bytes(R.oid.as<uint8_t>(), oid.as<uint8_t>(), 4u) &&
                                same_bytes(R.oval.as<uint8_t>(), oval.as<uint8_t>(), 4u) &&
                                count_sentinel_u32(cid.as<uint32_t>() + nc, kPad / 4u) == kPad / 4u &&
                                count_sentinel_u32(xq.as<uint32_t>() + size_t(G) * kHeadQ1XqWords, kPad / 4u) == kPad / 4u;
                same += eq ? 1u : 0u;
                if (t == 1u || t == 2u) {
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        HeadQ4ArgmaxArgs ha{x, q4.view(), sc4.view(), fbv.view(), fbi.view(), fid.view(), fval.view(), V, D};
                        return K().head_q4_argmax(s, ha);
                    }));
                    const int32_t want = t == 1u ? 2053 : 2600;
                    planted += (oid.as<int32_t>()[0] == want && fid.as<int32_t>()[0] == want &&
                                same_bytes(oval.as<uint8_t>(), fval.as<uint8_t>(), 4u))
                                   ? 1u
                                   : 0u;
                }
            }
            // top1_b256 may legitimately drop the same-block runner-up case only when the runner-up out-scores the winner
            // in Q1; the planted spike (trial 1) must always survive.
            const uint32_t need_planted = mode == 0u ? 2u : 1u;
            report(same == 4u && planted >= need_planted,
                   "K().head_q1_rerank_argmax %s D=%u V=%u (stage-1 blocks %u, %u cands, rerank blocks %u) == raw "
                   "prep|stage1|rerank_s1|stage2 (%u/4 trials 0-bit incl. NaN x); planted winners == full Q4 argmax "
                   "(id + value bits) %u/2", mode ? "top1_b256" : "top2_b128", D, V,
                   mode ? (V + 255u) / 256u : (V + 127u) / 128u, nc, head_q1_rerank_blocks(nc), same, planted);
        }
        // Rejection: d not in {512, 1024, 2048}, undersized candidate scratch, misaligned x.
        HeadQ1RerankArgs a{};
        a.x = xs.at(0, uint64_t(D) * 2u); a.q1 = q1.view(); a.q1_scales = sc1.view(); a.q4 = q4.view();
        a.q4_scales = sc4.view(); a.xq = xq.view(); a.cand_id = cid.view(); a.cand_val = cval.view();
        a.blk_val = bv.view(); a.blk_id = bi.view(); a.out_id = oid.view(); a.out_val = oval.view(); a.vocab = V; a.d = D;
        bool rej = true;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            HeadQ1RerankArgs b = a;
            b.d = 256u;
            rej = rej && !K().head_q1_rerank_argmax(s, b).ok();
            b = a;
            b.cand_id = cid.at(0, 16u);
            rej = rej && !K().head_q1_rerank_argmax(s, b).ok();
            b = a;
            b.x = xs.at(8u, uint64_t(D) * 2u);
            rej = rej && !K().head_q1_rerank_argmax(s, b).ok();
            return Status::Ok();
        }));
        report(rej, "head_q1_rerank_argmax D=%u rejects d=256 / undersized cand_id / misaligned x", D);
    }

    // (d) mtp_fc_hc_write (_r1n2 at rows = 1, _r1 at rows 2..8) == bf16_gemv(fc_e) + per-row bf16_gemv(fc_h) + hc_write
    //     with padded x_stride (D + 8), x_row_stride (hc * D + 24) and inj_stride (hc + 3).
    {
        uint32_t ok = 0, tot = 0;
        for (uint32_t D : {512u, 1024u, 2048u}) {
            const uint32_t HC = 4u, NMAX = 8u, XS = D + 8u, XR = HC * D + 24u, IS = HC + 3u;
            Buf we = make_buf(uint64_t(D) * D * 2u), wh = make_buf(uint64_t(D) * D * 2u);
            Buf men = make_buf(uint64_t(NMAX) * XS * 2u), mn = make_buf(uint64_t(NMAX) * HC * XS * 2u);
            Buf inj = make_buf(uint64_t(NMAX) * IS * 2u);
            Buf Xr = make_buf(uint64_t(NMAX) * XR * 2u), Xw = make_buf(uint64_t(NMAX) * XR * 2u);
            Buf er = make_buf(uint64_t(NMAX) * D * 2u + kPad), ew = make_buf(uint64_t(NMAX) * D * 2u + kPad);
            p6m_fill_bf16(we.as<uint16_t>(), size_t(D) * D, rng, -0.06f, 0.06f);
            p6m_fill_bf16(wh.as<uint16_t>(), size_t(D) * D, rng, -0.06f, 0.06f);
            p6m_fill_bf16(men.as<uint16_t>(), size_t(NMAX) * XS, rng, -2.0f, 2.0f);
            p6m_fill_bf16(mn.as<uint16_t>(), size_t(NMAX) * HC * XS, rng, -2.0f, 2.0f);
            p6m_plant_edges(mn.as<uint16_t>(), size_t(NMAX) * HC * XS, 89, rng);
            for (uint32_t i = 0; i < NMAX * IS; ++i) inj.as<uint16_t>()[i] = f2bf(0.25f + float(rng() % 1000u) * 1.5e-3f);
            for (uint32_t n = 1; n <= NMAX; ++n) {
                for (const Buf* b : {&Xr, &Xw, &er, &ew}) fill_sentinel(*b);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Bf16GemvArgs g{};
                    g.x = men.view(); g.w = we.view(); g.y = er.view(); g.rows = n; g.n = D; g.k = D; g.x_stride = XS;
                    TRY_ST(K().bf16_gemv(s, g));
                    for (uint32_t r = 0; r < n; ++r) {
                        Bf16GemvArgs h{};
                        h.x = mn.from(uint64_t(r) * HC * XS * 2u); h.w = wh.view(); h.y = Xr.from(uint64_t(r) * XR * 2u);
                        h.rows = HC; h.n = D; h.k = D; h.x_stride = XS; h.y_stride = D;
                        TRY_ST(K().bf16_gemv(s, h));
                    }
                    bar(s);
                    HcWriteArgs hw{};
                    hw.x = Xr.view(); hw.y = er.view(); hw.inj = inj.view(); hw.rows = n; hw.d_model = D; hw.hc_count = HC;
                    hw.x_row_stride = XR; hw.inj_stride = IS;
                    return K().hc_write(s, hw);
                }));
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    MtpFcHcWriteArgs a{};
                    a.men = men.view(); a.mn = mn.view(); a.fc_e = we.view(); a.fc_h = wh.view(); a.x = Xw.view();
                    a.mehat = ew.view(); a.inj = inj.view(); a.rows = n; a.d_model = D; a.hc_count = HC;
                    a.x_stride = XS; a.x_row_stride = XR; a.inj_stride = IS;
                    return K().mtp_fc_hc_write(s, a);
                }));
                ++tot;
                const bool same = same_bytes(Xr.as<uint8_t>(), Xw.as<uint8_t>(), size_t(Xr.bytes())) &&
                                  same_bytes(er.as<uint8_t>(), ew.as<uint8_t>(), size_t(er.bytes()));
                if (same) ++ok;
                else std::printf("    mismatch mtp_fc_hc_write D=%u n=%u\n", D, n);
            }
            bool rej = true;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                MtpFcHcWriteArgs a{};
                a.men = men.view(); a.mn = mn.view(); a.fc_e = we.view(); a.fc_h = wh.view(); a.x = Xw.view();
                a.mehat = ew.view(); a.inj = inj.view(); a.d_model = D; a.hc_count = HC; a.x_stride = XS;
                a.x_row_stride = XR; a.inj_stride = IS;
                MtpFcHcWriteArgs b = a;
                b.rows = 0u;
                rej = rej && !K().mtp_fc_hc_write(s, b).ok();
                b.rows = 9u;
                rej = rej && !K().mtp_fc_hc_write(s, b).ok();
                b = a;
                b.rows = 1u;
                b.hc_count = 5u;
                rej = rej && !K().mtp_fc_hc_write(s, b).ok();
                b = a;
                b.rows = 1u;
                b.men = men.from(8u);
                rej = rej && !K().mtp_fc_hc_write(s, b).ok();
                b = a;
                b.rows = 1u;
                b.x = mn.view();  // output aliasing an input
                rej = rej && !K().mtp_fc_hc_write(s, b).ok();
                return Status::Ok();
            }));
            report(rej, "mtp_fc_hc_write D=%u rejects rows 0 / 9, hc_count 5, misaligned men, X aliasing mn", D);
        }
        report(ok == tot, "K().mtp_fc_hc_write == bf16_gemv(fc_e) + bf16_gemv(fc_h) + hc_write (X incl. row padding + "
                          "mehat, 0-bit; D = 512 / 1024 / 2048, rows 1..8, padded x / X / inj strides): %u / %u", ok, tot);
    }

    // (e) router_gemm_bf16_p6n == bf16_gemv (BF16 + F32 out, padded x_stride / y_stride, ragged M / N, hc_fuse / hc_act).
    {
        uint32_t ok = 0, tot = 0;
        struct Shape {
            uint32_t n, k;
        };
        for (const Shape sh : {Shape{256u, 2048u}, Shape{40u, 136u}}) {
            const uint32_t MMAX = 1024u, N = sh.n, KK = sh.k, XS = KK + 8u, YS = N + 3u;
            Buf x = make_buf(uint64_t(MMAX) * XS * 2u), wr = make_buf(uint64_t(N) * KK * 2u);
            p6m_fill_bf16(x.as<uint16_t>(), size_t(MMAX) * XS, rng, -2.0f, 2.0f);
            p6m_fill_bf16(wr.as<uint16_t>(), size_t(N) * KK, rng, -0.05f, 0.05f);
            p6m_plant_edges(x.as<uint16_t>(), size_t(MMAX) * XS, 1009, rng);
            Buf ya = make_buf(uint64_t(MMAX) * YS * 4u), yb = make_buf(uint64_t(MMAX) * YS * 4u);
            for (uint32_t M : {16u, 65u, 257u, 1024u}) {
                for (uint32_t f32 = 0; f32 < 2u; ++f32) {
                    fill_sentinel(ya);
                    fill_sentinel(yb);
                    Bf16GemvArgs g{};
                    g.x = x.view(); g.w = wr.view(); g.rows = M; g.n = N; g.k = KK; g.x_stride = XS; g.y_stride = YS;
                    g.out_f32 = f32 != 0u;
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        Bf16GemvArgs a = g;
                        a.y = ya.view();
                        TRY_ST(K().bf16_gemv(s, a));
                        Bf16GemvArgs b = g;
                        b.y = yb.view();
                        return K().router_gemm_bf16_p6n(s, b);
                    }));
                    ++tot;
                    if (same_bytes(ya.as<uint8_t>(), yb.as<uint8_t>(), size_t(ya.bytes()))) ++ok;
                    else std::printf("    mismatch router_gemm M=%u N=%u K=%u %s\n", M, N, KK, f32 ? "F32" : "BF16");
                }
            }
        }
        // Fused epilogues (the router never uses them, but the wrapper forwards every Qw4GemvParams field).
        {
            const uint32_t M = 65u, N = 256u, KK = 2048u, HC = 4u, HS = HC * N + 8u, IS = HC + 1u;
            Buf x = make_buf(uint64_t(M) * KK * 2u), wr = make_buf(uint64_t(N) * KK * 2u);
            p6m_fill_bf16(x.as<uint16_t>(), size_t(M) * KK, rng, -2.0f, 2.0f);
            p6m_fill_bf16(wr.as<uint16_t>(), size_t(N) * KK, rng, -0.05f, 0.05f);
            Buf inj = make_buf(uint64_t(M) * IS * 2u);
            for (uint32_t i = 0; i < M * IS; ++i) inj.as<uint16_t>()[i] = f2bf(0.5f + float(rng() % 100u) * 1e-2f);
            Buf hxa = make_buf(uint64_t(M) * HS * 2u), hxb = make_buf(uint64_t(M) * HS * 2u);
            p6m_fill_bf16(hxa.as<uint16_t>(), size_t(M) * HS, rng, -1.0f, 1.0f);
            std::memcpy(hxb.as<uint8_t>(), hxa.as<uint8_t>(), size_t(hxa.bytes()));
            Buf ya = make_buf(uint64_t(M) * N * 2u), yb = make_buf(uint64_t(M) * N * 2u);
            for (uint32_t mode = 0; mode < 3u; ++mode) {  // 0 hc_fuse | 1 hc_act 1 | 2 hc_act 2
                fill_sentinel(ya);
                fill_sentinel(yb);
                Bf16GemvArgs g{};
                g.x = x.view(); g.w = wr.view(); g.rows = M; g.n = N; g.k = KK;
                if (mode == 0u) {
                    g.hc_fuse = true; g.hc_count = HC; g.hc_row_stride = HS; g.inj_stride = IS; g.hc_inj = inj.view();
                } else {
                    g.hc_act = mode; g.hc_count = HC;
                }
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    Bf16GemvArgs a = g;
                    a.y = ya.view(); a.hc_x = hxa.view();
                    TRY_ST(K().bf16_gemv(s, a));
                    Bf16GemvArgs b = g;
                    b.y = yb.view(); b.hc_x = hxb.view();
                    return K().router_gemm_bf16_p6n(s, b);
                }));
                ++tot;
                if (same_bytes(ya.as<uint8_t>(), yb.as<uint8_t>(), size_t(ya.bytes())) &&
                    same_bytes(hxa.as<uint8_t>(), hxb.as<uint8_t>(), size_t(hxa.bytes())))
                    ++ok;
                else std::printf("    mismatch router_gemm epilogue mode %u\n", mode);
            }
        }
        report(ok == tot, "K().router_gemm_bf16_p6n == K().bf16_gemv (rows 16 / 65 / 257 / 1024, [256 x 2048] + ragged "
                          "[40 x 136], BF16 + F32 out, padded x / y strides incl. padding, hc_fuse / hc_act 1 / 2): %u / %u",
               ok, tot);
        Buf x = make_buf(uint64_t(32u) * 2056u * 2u), wr = make_buf(uint64_t(256u) * 2056u * 2u),
            y = make_buf(uint64_t(32u) * 256u * 4u);
        bool rej = true;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs g{};
            g.x = x.view(); g.w = wr.view(); g.y = y.view(); g.rows = 32u; g.n = 256u; g.k = 2052u;  // K % 8 != 0
            rej = rej && !K().router_gemm_bf16_p6n(s, g).ok();
            g.k = 2048u;
            g.x = x.from(8u);  // misaligned x
            rej = rej && !K().router_gemm_bf16_p6n(s, g).ok();
            g.x = x.view();
            g.rows = 0u;
            rej = rej && !K().router_gemm_bf16_p6n(s, g).ok();
            return Status::Ok();
        }));
        report(rej, "router_gemm_bf16_p6n rejects K %% 8 != 0, misaligned x, rows = 0");
    }

    // Paired ABBA at the router shape (N = 256, K = 2048): M = 16 (the wiring threshold, not in the P6N kernel ABBA)
    // and M = 64 vs the production rows-exact GEMV.
    {
        const uint32_t N = 256u, KK = 2048u;
        Buf x = make_buf(uint64_t(64u) * KK * 2u), wr = make_buf(uint64_t(N) * KK * 2u), y = make_buf(uint64_t(64u) * N * 2u);
        fast_bf16(x.as<uint16_t>(), size_t(64u) * KK, 1.0f);
        fast_bf16(wr.as<uint16_t>(), size_t(N) * KK, 0.05f);
        for (uint32_t M : {16u, 64u}) {
            Bf16GemvArgs g{};
            g.x = x.view(); g.w = wr.view(); g.y = y.view(); g.rows = M; g.n = N; g.k = KK;
            char label[96];
            std::snprintf(label, sizeof label, "P6N router_gemm M=%u [256x2048] vs bf16_gemv", M);
            abba_pair(label, double(N) * KK * 2.0 + double(M) * KK * 2.0, 40,
                      [&](MetalCommandStream& s) { return K().bf16_gemv(s, g); },
                      [&](MetalCommandStream& s) { return K().router_gemm_bf16_p6n(s, g); });
        }
    }
}

} // namespace

// =========================================================================================================
// P6O: fused DynamoQ routed gate_up + SwiGLU + down-input WHT-128 (qw4_dq_moe_gu_wht128_p6o_*) and the TG-staged
//      R = 5..8 greedy lm_head argmax (qw4_dq_lm_head_argmax_i8_p6o_*), both IEEE-strict (qw4_dq_moe.metal).
//      0-bit parity vs the production chains (gu_nowht_q1 + moe_wht128; fused i8 / R = 1 dq_gemv + argmax), rows-exact,
//      FP64 oracle, scratch compatibility, and within-process paired ABBA (A = p6o, B = production; cycle 0 dropped).
// =========================================================================================================
namespace {

constexpr uint32_t kP6oTopK = 8u;

uint32_t p6o_lg(uint32_t cpr) {
    uint32_t l = 8u;
    while (l > cpr && l > 1u) l >>= 1;
    return l;
}

float p6o_h2f(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return float(h);
}

// Synthetic DynamoQ routed experts: LSB-first two's complement gate / up (/ down) + FP16 | BF16 group scales.
// group_gu = 64 for e % 3 == 0 else 128; BF16 gate/up scales for odd e (per-expert mixed scale dtypes).
struct P6oExperts {
    uint32_t E = 0, D = 0, I = 0, bits = 8;
    Buf blob, refs;
    std::vector<uint64_t> off;  // [E][6]: gate_q, up_q, down_q, gate_s, up_s, down_s
    std::vector<uint32_t> g_gu;
    std::vector<uint8_t> bf_gu;
    const uint8_t* q(uint32_t e, uint32_t t) const { return blob.as<uint8_t>() + off[size_t(e) * 6u + t]; }
    const uint16_t* s(uint32_t e, uint32_t t) const { return reinterpret_cast<const uint16_t*>(q(e, t)); }
    uint64_t gu_bytes(uint32_t e) const {
        return 2ull * I * D * bits / 8u + 2ull * I * (D / g_gu[e]) * 2u;
    }
};

P6oExperts p6o_make_experts(uint32_t E, uint32_t D, uint32_t I, uint32_t bits, bool with_down) {
    P6oExperts x;
    x.E = E; x.D = D; x.I = I; x.bits = bits;
    x.off.assign(size_t(E) * 6u, 0u);
    x.g_gu.assign(E, 128u);
    x.bf_gu.assign(E, 0u);
    auto a256 = [](uint64_t v) { return (v + 255u) & ~uint64_t(255); };
    const uint64_t gu_q = uint64_t(I) * D * bits / 8u, dn_q = with_down ? uint64_t(D) * I * bits / 8u : 16u;
    const uint64_t gu_s = uint64_t(I) * (D / 64u) * 2u, dn_s = with_down ? uint64_t(D) * (I / 64u) * 2u : 16u;
    uint64_t total = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint64_t sz[6] = {gu_q, gu_q, dn_q, gu_s, gu_s, dn_s};
        for (uint32_t t = 0; t < 6u; ++t) {
            x.off[size_t(e) * 6u + t] = total;
            total += a256(sz[t]);
        }
    }
    x.blob = make_buf(total);
    x.refs = make_buf(uint64_t(E) * sizeof(Qw4DqExpertRef));
    uint8_t* base = x.blob.as<uint8_t>();
    for (uint64_t i = 0; i + 8u <= total; i += 8u) {
        const uint64_t v = fast_u64();
        std::memcpy(base + i, &v, 8);
    }
    const float avg = bits == 8u ? 64.0f : (bits == 4u ? 4.0f : 1.0f);
    const float sgu = 1.0f / (std::sqrt(float(D)) * avg * 0.6f);
    const float sdn = 1.0f / (std::sqrt(float(I)) * avg * 3.0f);
    auto scale = [](float b, bool bf) {
        const float v = b * (0.5f + float(fast_u64() & 0xFFFFu) / 65536.0f);
        return bf ? f2bf(v) : p6m_f16_bits(v);
    };
    auto* refs = x.refs.as<Qw4DqExpertRef>();
    const uint64_t ga = x.blob.mb.gpu_addr;
    for (uint32_t e = 0; e < E; ++e) {
        x.g_gu[e] = (e % 3u == 0u) ? 64u : 128u;
        x.bf_gu[e] = uint8_t((e % 2u) == 1u);
        const uint32_t g_dn = (e % 3u == 1u) ? 64u : 128u;
        const bool bf_dn = (e % 4u) == 2u;
        auto* gs = reinterpret_cast<uint16_t*>(base + x.off[size_t(e) * 6u + 3u]);
        auto* us = reinterpret_cast<uint16_t*>(base + x.off[size_t(e) * 6u + 4u]);
        for (uint64_t i = 0; i < uint64_t(I) * (D / x.g_gu[e]); ++i) gs[i] = scale(sgu, x.bf_gu[e] != 0u);
        for (uint64_t i = 0; i < uint64_t(I) * (D / x.g_gu[e]); ++i) us[i] = scale(sgu, x.bf_gu[e] != 0u);
        if (with_down) {
            auto* ds = reinterpret_cast<uint16_t*>(base + x.off[size_t(e) * 6u + 5u]);
            for (uint64_t i = 0; i < uint64_t(D) * (I / g_dn); ++i) ds[i] = scale(sdn, bf_dn);
        }
        Qw4DqExpertRef r{};
        r.gate_q = ga + x.off[size_t(e) * 6u + 0u];
        r.up_q = ga + x.off[size_t(e) * 6u + 1u];
        r.down_q = ga + x.off[size_t(e) * 6u + (with_down ? 2u : 0u)];
        r.gate_s = ga + x.off[size_t(e) * 6u + 3u];
        r.up_s = ga + x.off[size_t(e) * 6u + 4u];
        r.down_s = ga + x.off[size_t(e) * 6u + (with_down ? 5u : 3u)];
        r.bits_gu = bits;
        r.bits_dn = bits;
        r.group_gu = x.g_gu[e];
        r.group_dn = g_dn;
        r.scale_flags = (x.bf_gu[e] ? QW4_DQ_SCALE_GU_BF16 : 0u) | (bf_dn ? QW4_DQ_SCALE_DN_BF16 : 0u);
        refs[e] = r;
    }
    return x;
}

int p6o_q_at(const uint8_t* row, uint32_t k, uint32_t bits) {
    if (bits == 8u) return int(int8_t(row[k]));
    if (bits == 4u) {
        const int v = (k & 1u) ? (row[k >> 1] >> 4) : (row[k >> 1] & 0xF);
        return v >= 8 ? v - 16 : v;
    }
    const int v = (row[k >> 2] >> (2u * (k & 3u))) & 3;
    return v >= 2 ? v - 4 : v;
}

// Row r: top_k distinct experts (uniform over E); x~ uniform [-1, 1] with row stride xs.
void p6o_fill_routing(std::mt19937& rng, uint32_t E, uint32_t rows, uint32_t D, uint32_t xs, int32_t* ids, float* xt) {
    std::vector<int32_t> perm(E);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (uint32_t j = 0; j < kP6oTopK; ++j) ids[r * kP6oTopK + j] = perm[j];
        for (uint32_t k = 0; k < xs; ++k) xt[size_t(r) * xs + k] = k < D ? ux(rng) : 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------
// gate_up + WHT-128: production baseline (q1 64t -> barrier -> wht128 32t) vs qw4_dq_moe_gu_wht128_p6o_{i8,i4}.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kP6oGuThreads[] = {64u, 128u, 256u, 512u, 1024u};

struct P6oGuPipes {
    MetalPipeline q1[2], wht, p6o[2];
};

Status p6o_load_gu(P6oGuPipes* gp) {
    const char* suf[2] = {"i8", "i4"};
    for (uint32_t b = 0; b < 2u; ++b) {
        char name[96];
        std::snprintf(name, sizeof name, "qw4_dq_moe_gu_nowht_q1_%s", suf[b]);
        TRY_ST(g_gpu->dev->get_pipeline(name, &gp->q1[b]));
        std::snprintf(name, sizeof name, "qw4_dq_moe_gu_wht128_p6o_%s", suf[b]);
        TRY_ST(g_gpu->dev->get_pipeline(name, &gp->p6o[b]));
    }
    return g_gpu->dev->get_pipeline("qw4_dq_moe_wht128", &gp->wht);
}

Qw4DqMoeParams p6o_gu_params(const P6oExperts& x, uint32_t R, uint32_t xs, uint32_t sign_mode, uint64_t seed,
                             uint32_t flags) {
    Qw4DqMoeParams p{};
    p.rows = R; p.top_k = kP6oTopK; p.d_model = x.D; p.d_ff = x.I; p.x_stride = xs; p.n_pairs = R * kP6oTopK;
    p.sign_mode = sign_mode; p.seed_lo = uint32_t(seed); p.seed_hi = uint32_t(seed >> 32); p.n_experts = x.E;
    p.flags = flags;
    return p;
}

// Production baseline (qwen4_graph.cpp p6g_routed_gu).
void p6o_enc_gu_base(MetalCommandStream& s, const P6oGuPipes& gp, const P6oExperts& x, const Qw4DqMoeParams& p,
                     const BufferView& xt, const BufferView& ids, const BufferView& sb, const BufferView& h,
                     const BufferView& ht) {
    const uint32_t bi = x.bits == 8u ? 0u : 1u;
    const uint32_t rows_tg = 2u * (32u / p6o_lg(x.D * x.bits / 8u / 16u));
    const BufferView b1[4] = {x.refs.view(), xt, ids, h};
    s.dispatch_threadgroups(gp.q1[bi], (x.I + rows_tg - 1u) / rows_tg, p.n_pairs, 1u, 64u, 1u, 1u, b1, 4u, &p, sizeof p);
    bar(s);
    const BufferView b2[4] = {h, ids, sb, ht};
    s.dispatch_threadgroups(gp.wht, x.I / 128u, p.n_pairs, 1u, 32u, 1u, 1u, b2, 4u, &p, sizeof p);
}

// Candidate: grid (I / 128, P) x threads; 0 refs | 1 xt | 2 ids | 3 sign_bits | 4 ht | 5 params.
void p6o_enc_gu(MetalCommandStream& s, const P6oGuPipes& gp, const P6oExperts& x, const Qw4DqMoeParams& p,
                uint32_t threads, const BufferView& xt, const BufferView& ids, const BufferView& sb,
                const BufferView& ht) {
    const BufferView b[5] = {x.refs.view(), xt, ids, sb, ht};
    s.dispatch_threadgroups(gp.p6o[x.bits == 8u ? 0u : 1u], x.I / 128u, p.n_pairs, 1u, threads, 1u, 1u, b, 5u, &p,
                            sizeof p);
}

void test_p6o_gu() {
    std::printf("\n[test_p6o_gu] qw4_dq_moe_gu_wht128_p6o_{i8,i4} == gu_nowht_q1 + moe_wht128 (0-bit), rows-exact, "
                "FP64 oracle\n");
    P6oGuPipes gp;
    REQUIRE_OK(p6o_load_gu(&gp));
    report(gp.p6o[0].max_threads_per_threadgroup >= 1024u && gp.p6o[1].max_threads_per_threadgroup >= 1024u,
           "p6o gu_wht128 i8 / i4 admit 1024 threads (%u / %u)", gp.p6o[0].max_threads_per_threadgroup,
           gp.p6o[1].max_threads_per_threadgroup);
    struct Dims {
        uint32_t D, I;
    };
    const uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (uint32_t bits : {8u, 4u}) {
        for (const Dims dm : {Dims{2048u, 512u}, Dims{384u, 256u}, Dims{128u, 128u}}) {
            const uint32_t E = 24u, RM = 16u, PM = RM * kP6oTopK, xs = dm.D + 4u, I = dm.I;
            P6oExperts x = p6o_make_experts(E, dm.D, I, bits, false);
            std::mt19937 rng(0x50364F00u + bits * 7u + dm.D);
            std::vector<int32_t> ids(PM);
            Buf bxt = make_buf(uint64_t(RM) * xs * 4u);
            p6o_fill_routing(rng, E, RM, dm.D, xs, ids.data(), bxt.as<float>());
            ids[3] = -1;                                         // invalid (negative)
            ids[2u * kP6oTopK + 5u] = int32_t(E + 3u);           // invalid (>= E)
            ids[4u * kP6oTopK + 1u] = ids[4u * kP6oTopK + 0u];   // duplicate expert inside one row
            Buf bids = make_buf_from(ids);
            Buf bsb = make_buf((I / 32u + 1u) * 4u);
            for (uint32_t i = 0; i < I / 32u + 1u; ++i) bsb.as<uint32_t>()[i] = uint32_t(fast_u64());
            Buf h = make_buf(uint64_t(PM) * I * 2u), ht_b = make_buf(uint64_t(PM) * I * 4u),
                ht_c = make_buf(uint64_t(PM) * I * 4u);
            auto valid = [&](uint32_t pair) { return ids[pair] >= 0 && uint32_t(ids[pair]) < E; };
            struct Mode {
                uint32_t sign_mode, flags;
            };
            for (const Mode md : {Mode{0u, 0u}, Mode{1u, 0u}, Mode{2u, 0u}, Mode{0u, QW4_DQ_MOE_FLAG_NO_WHT}}) {
                uint32_t runs = 0, pass = 0;
                bool base_ok = true;
                for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
                    const Qw4DqMoeParams p = p6o_gu_params(x, R, xs, md.sign_mode, seed, md.flags);
                    const uint32_t P = p.n_pairs;
                    fill_sentinel(h);
                    fill_sentinel(ht_b);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        p6o_enc_gu_base(s, gp, x, p, bxt.view(), bids.view(), bsb.view(), h.view(), ht_b.view());
                        return Status::Ok();
                    }));
                    for (uint32_t pair = 0; pair < P; ++pair) {
                        const size_t sen = count_sentinel_u32(ht_b.as<uint32_t>() + size_t(pair) * I, I);
                        if (valid(pair) ? sen != 0u : sen != I) base_ok = false;
                    }
                    for (uint32_t th : kP6oGuThreads) {
                        fill_sentinel(ht_c);
                        const bool ran = run_frame([&](MetalCommandStream& s) {
                            p6o_enc_gu(s, gp, x, p, th, bxt.view(), bids.view(), bsb.view(), ht_c.view());
                            return Status::Ok();
                        }).ok();
                        ++runs;
                        if (ran && same_bytes(ht_c.as<uint8_t>(), ht_b.as<uint8_t>(), size_t(P) * I * 4u)) {
                            ++pass;
                        } else {
                            std::printf("    mismatch: p6o %ut i%u D=%u I=%u R=%u sign=%u flags=%u\n", th, bits, dm.D, I,
                                        R, md.sign_mode, md.flags);
                        }
                    }
                }
                report(base_ok && runs > 0 && pass == runs,
                       "p6o gu_wht128 i%u D=%u I=%u sign_mode=%u%s R=1..8,16: %u / %u (R, threads 64..1024) runs == q1 "
                       "+ wht128 (0-bit; invalid -1 / >= E ids untouched, in-row duplicate)",
                       bits, dm.D, I, md.sign_mode, md.flags ? " NO_WHT" : "", pass, runs);
            }
            // Rows-exact: row r of an R = 8 launch == an R = 1 launch on row r (seeded σ_dn, every thread count).
            {
                const uint32_t R = 8u, P = R * kP6oTopK;
                Buf ht_r = make_buf(uint64_t(P) * I * 4u);
                uint32_t runs = 0, pass = 0;
                for (uint32_t th : kP6oGuThreads) {
                    fill_sentinel(ht_c);
                    fill_sentinel(ht_r);
                    const Qw4DqMoeParams p8 = p6o_gu_params(x, R, xs, 2u, seed, 0u);
                    const Qw4DqMoeParams p1 = p6o_gu_params(x, 1u, xs, 2u, seed, 0u);
                    const bool ran = run_frame([&](MetalCommandStream& s) {
                        p6o_enc_gu(s, gp, x, p8, th, bxt.view(), bids.view(), bsb.view(), ht_c.view());
                        for (uint32_t r = 0; r < R; ++r) {
                            p6o_enc_gu(s, gp, x, p1, th, bxt.from(uint64_t(r) * xs * 4u),
                                       bids.from(uint64_t(r) * kP6oTopK * 4u), bsb.view(),
                                       ht_r.from(uint64_t(r) * kP6oTopK * I * 4u));
                        }
                        return Status::Ok();
                    }).ok();
                    ++runs;
                    if (ran && same_bytes(ht_c.as<uint8_t>(), ht_r.as<uint8_t>(), size_t(P) * I * 4u)) ++pass;
                }
                report(runs > 0 && pass == runs,
                       "p6o gu_wht128 i%u D=%u I=%u rows-exact: row r of R=8 == R=1 launch on row r (%u / %u thread "
                       "counts, 0-bit)", bits, dm.D, I, pass, runs);
            }
            // FP64 oracle: pre-rotation h (NO_WHT) vs FP64 SwiGLU, and the SIGN_BITS WHT-128 of that exact h vs an FP64
            // butterfly (R = 2, 256 threads).
            {
                const uint32_t R = 2u, P = R * kP6oTopK;
                Buf ht_w = make_buf(uint64_t(P) * I * 4u);
                fill_sentinel(ht_c);
                fill_sentinel(ht_w);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6o_enc_gu(s, gp, x, p6o_gu_params(x, R, xs, 0u, seed, QW4_DQ_MOE_FLAG_NO_WHT), 256u, bxt.view(),
                               bids.view(), bsb.view(), ht_c.view());
                    p6o_enc_gu(s, gp, x, p6o_gu_params(x, R, xs, 1u, seed, 0u), 256u, bxt.view(), bids.view(),
                               bsb.view(), ht_w.view());
                    return Status::Ok();
                }));
                std::vector<double> got_h, ref_h, got_w, ref_w;
                const float* hg = ht_c.as<float>();
                const float* wg = ht_w.as<float>();
                const uint32_t* sbits = bsb.as<uint32_t>();
                const uint32_t RBq = dm.D * bits / 8u;
                for (uint32_t pair = 0; pair < P; ++pair) {
                    if (!valid(pair)) continue;
                    const uint32_t e = uint32_t(ids[pair]);
                    const float* xr = bxt.as<float>() + size_t(pair / kP6oTopK) * xs;
                    const uint32_t G = x.g_gu[e], KG = dm.D / G;
                    const bool bf = x.bf_gu[e] != 0u;
                    auto sc = [&](uint16_t v) { return double(bf ? bf2f(v) : p6o_h2f(v)); };
                    for (uint32_t n = 0; n < I; ++n) {
                        double g = 0.0, u = 0.0;
                        for (uint32_t kk = 0; kk < dm.D; ++kk) {
                            g += double(p6o_q_at(x.q(e, 0) + size_t(n) * RBq, kk, bits)) *
                                 sc(x.s(e, 3)[size_t(n) * KG + kk / G]) * double(xr[kk]);
                            u += double(p6o_q_at(x.q(e, 1) + size_t(n) * RBq, kk, bits)) *
                                 sc(x.s(e, 4)[size_t(n) * KG + kk / G]) * double(xr[kk]);
                        }
                        const double gv = rAd(g), uv = rAd(u);
                        ref_h.push_back(rAd(rAd(gv / (1.0 + std::exp(-gv))) * uv));
                        got_h.push_back(hg[size_t(pair) * I + n]);
                    }
                    for (uint32_t b0 = 0; b0 < I; b0 += 128u) {
                        double v[128];
                        for (uint32_t i = 0; i < 128u; ++i) {
                            const uint32_t idx = b0 + i;
                            const double hv = hg[size_t(pair) * I + idx];
                            v[i] = ((sbits[idx >> 5] >> (idx & 31u)) & 1u) ? -hv : hv;
                        }
                        for (uint32_t hh = 1; hh < 128u; hh <<= 1)
                            for (uint32_t i = 0; i < 128u; ++i)
                                if ((i & hh) == 0u) {
                                    const double a0 = v[i], c0 = v[i | hh];
                                    v[i] = a0 + c0;
                                    v[i | hh] = a0 - c0;
                                }
                        for (uint32_t i = 0; i < 128u; ++i) {
                            ref_w.push_back(v[i]);
                            got_w.push_back(wg[size_t(pair) * I + b0 + i]);
                        }
                    }
                }
                char what[128];
                std::snprintf(what, sizeof what, "p6o gu_wht128 i%u D=%u I=%u h (NO_WHT) vs FP64 SwiGLU oracle", bits,
                              dm.D, I);
                check_tol(what, got_h, ref_h, Tol{2e-2, 1e-2});
                std::snprintf(what, sizeof what, "p6o gu_wht128 i%u D=%u I=%u h~ (SIGN_BITS) vs FP64 WHT-128 of h",
                              bits, dm.D, I);
                check_tol(what, got_w, ref_w, Tol{1e-5, 1e-5});
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// lm_head argmax: qw4_dq_lm_head_argmax_i8_p6o_r{5,6,7,8} (NSG = 4, NR = 2 => ROWS_TG == p6m's; 128 threads).
// ---------------------------------------------------------------------------------------------------------
struct P6oLmPipes {
    MetalPipeline r[4];  // [RR - 5]
};

Status p6o_load_lm(P6oLmPipes* op) {
    for (uint32_t r = 5u; r <= 8u; ++r) {
        char name[96];
        std::snprintf(name, sizeof name, "qw4_dq_lm_head_argmax_i8_p6o_r%u", r);
        TRY_ST(g_gpu->dev->get_pipeline(name, &op->r[r - 5u]));
    }
    return Status::Ok();
}

void test_p6o_lm() {
    std::printf("\n[test_p6o_lm] qw4_dq_lm_head_argmax_i8_p6o_r{5,6,7,8} == fused i8 == R=1 dq_gemv + argmax (0-bit)\n");
    P6mLmPipes lp;
    REQUIRE_OK(p6m_load_lm(&lp));
    P6oLmPipes op;
    REQUIRE_OK(p6o_load_lm(&op));
    {
        bool ok = true;
        for (uint32_t r = 0; r < 4u; ++r) ok = ok && op.r[r].max_threads_per_threadgroup >= 128u;
        report(ok, "p6o lm_head r5..r8 admit 128 threads (%u %u %u %u)", op.r[0].max_threads_per_threadgroup,
               op.r[1].max_threads_per_threadgroup, op.r[2].max_threads_per_threadgroup,
               op.r[3].max_threads_per_threadgroup);
    }
    // Scratch compatibility: p6o n_blocks == p6m n_blocks (8 slot rows x 32 / LG per TG) and blk_val + blk_id
    // (2 x align256(R x n_blocks x 4)) fit dq_lm_head_argmax_scratch_bytes(rows, n).
    {
        bool ok = true;
        for (uint32_t N : {248320u, 4099u, 257u, 1999u, 33u})
            for (uint32_t Kd : {2048u, 192u, 64u})
                for (uint32_t R = 1u; R <= 8u; ++R) {
                    const uint64_t nb = p6m_dq_nblocks(N, Kd, 8u);
                    const uint64_t bsz = (uint64_t(R) * nb * 4u + 255u) & ~255ull;
                    ok = ok && 2u * bsz <= dq_lm_head_argmax_scratch_bytes(R, N);
                }
        report(ok, "p6o lm_head n_blocks (ROWS_TG = 32 at K >= 128, == p6m) fits dq_lm_head_argmax_scratch_bytes R=1..8");
    }
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    OptsGuard og(m5_default_opts());
    std::mt19937 rng(0x50364F4Cu);
    constexpr uint32_t RM = 16u;
    struct Shape {
        uint32_t N, k, G, xs;
    };
    // Planted cases (== test_p6m_lm_head): rows {17, 19, 137, N - 3} identical and maximal for row 0, NaN scale on
    // vocab row 5, all-zero x~ row 2 (every logit +0 -> id 0 wins).
    auto fill = [&](const Shape& sh, bool bf, const Buf& w, const Buf& sc, const Buf& xt, bool refill_w) {
        const uint32_t KG = sh.k / sh.G;
        float* xp = xt.as<float>();
        if (refill_w) {
            std::uniform_real_distribution<float> fx(-1.5f, 1.5f);
            for (size_t i = 0; i < size_t(RM) * sh.xs; ++i) xp[i] = fx(rng);
            for (uint32_t k = 0; k < sh.xs; ++k) xp[size_t(2) * sh.xs + k] = 0.0f;
            int8_t* wp = w.as<int8_t>();
            for (size_t i = 0; i < size_t(sh.N) * sh.k; i += 8) {
                const uint64_t v = fast_u64();
                std::memcpy(wp + i, &v, std::min<size_t>(8, size_t(sh.N) * sh.k - i));
            }
            for (uint32_t t : {17u, 19u, 137u, sh.N - 3u})
                for (uint32_t k = 0; k < sh.k; ++k) wp[size_t(t) * sh.k + k] = int8_t(xp[k] >= 0.0f ? 100 : -100);
        }
        uint16_t* sp = sc.as<uint16_t>();
        std::uniform_real_distribution<float> fs(0.005f, 0.05f);
        for (size_t i = 0; i < size_t(sh.N) * KG; ++i) sp[i] = bf ? f2bf(fs(rng)) : p6m_f16_bits(fs(rng));
        for (uint32_t t : {17u, 19u, 137u, sh.N - 3u})
            for (uint32_t g = 0; g < KG; ++g) sp[size_t(t) * KG + g] = bf ? f2bf(0.25f) : uint16_t(0x3400u);
        sp[size_t(5) * KG] = bf ? uint16_t(0x7FC0u) : uint16_t(0x7E00u);
    };
    auto run_case = [&](const char* tag, const Shape& sh, bool bf, uint32_t R, const Buf& w, const Buf& sc,
                        const Buf& xt) {
        const uint32_t nb = p6m_dq_nblocks(sh.N, sh.k);
        const P6mDqHeadArgmaxParams p{sh.N, sh.k, sh.G, R, sh.xs, nb, bf ? 4u : 0u, 0u};
        Buf bv = make_buf(uint64_t(R) * nb * 4u), bi = make_buf(uint64_t(R) * nb * 4u);
        Buf id_r = make_buf(uint64_t(R) * 4u), val_r = make_buf(uint64_t(R) * 4u);
        Buf idp = make_buf(uint64_t(R) * 4u), valp = make_buf(uint64_t(R) * 4u);
        fill_sentinel(id_r);
        fill_sentinel(val_r);
        const bool ok_r = run_frame([&](MetalCommandStream& s) {
            p6m_lm_enc(s, lp.i8, R > 8u ? 2u : 1u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(),
                       id_r.view(), val_r.view());
            return Status::Ok();
        }).ok();
        uint32_t runs = 0, pass = 0;
        for (uint32_t rr = 5u; rr <= 8u; ++rr) {
            fill_sentinel(bi); fill_sentinel(idp); fill_sentinel(valp);
            const bool ran = run_frame([&](MetalCommandStream& s) {
                p6m_lm_enc(s, op.r[rr - 5u], (R + rr - 1u) / rr, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(),
                           bi.view(), idp.view(), valp.view(), 128u);
                return Status::Ok();
            }).ok();
            ++runs;
            if (ran && count_sentinel_u32(bi.as<uint32_t>(), size_t(R) * nb) == 0 &&
                same_bytes(idp.as<uint8_t>(), id_r.as<uint8_t>(), size_t(R) * 4u) &&
                same_bytes(valp.as<uint8_t>(), val_r.as<uint8_t>(), size_t(R) * 4u)) {
                ++pass;
            } else {
                std::printf("    mismatch: p6o_r%u R=%u N=%u K=%u vs fused i8\n", rr, R, sh.N, sh.k);
            }
        }
        const int32_t* ir = id_r.as<int32_t>();
        const bool plant_ok = ir[0] == 17 && (R < 3u || (ir[2] == 0 && val_r.as<float>()[2] == 0.0f));
        report(ok_r && plant_ok && pass == runs,
               "p6o lm_head %s N=%u K=%u G=%u xs=%u R=%2u %s: %u / %u RR in 5..8 == fused i8 (0-bit id + value; "
               "planted ties / NaN scale / zero row %d)",
               tag, sh.N, sh.k, sh.G, sh.xs, R, bf ? "BF16" : "FP16", pass, runs, int(plant_ok));
    };
    // Real Qwen4-35B lm_head shape: R = 5..8 (+ partial / multi-wave R = 1, 3, 12, 16), FP16 and BF16 scales.
    {
        const Shape sh{248320u, 2048u, 128u, 2048u};
        Buf w = make_buf(uint64_t(sh.N) * sh.k), sc = make_buf(uint64_t(sh.N) * (sh.k / sh.G) * 2u),
            xt = make_buf(uint64_t(RM) * sh.xs * 4u);
        for (int bfi = 0; bfi < 2; ++bfi) {
            const bool bf = bfi != 0;
            fill(sh, bf, w, sc, xt, bfi == 0);
            for (uint32_t R : {1u, 3u, 5u, 6u, 7u, 8u, 12u, 16u}) run_case("qwen4-35b", sh, bf, R, w, sc, xt);
        }
        // Rows-exact vs the R = 1 production GEMV: row r of p6o_r{rr} at R = rr == dyn_dq_gemv_i8 (rows = 1) on row r +
        // qw4_argmax (BF16 scales).
        const bool prod1 = dq_gemv_split_k(sh.N, sh.k, 8u) == 1u && dq_gemv_sg_split(sh.N, sh.k, 8u, 1u) == 1u;
        Buf logits = make_buf(uint64_t(8) * sh.N * 4u), part = make_buf(prod1 ? 16u : uint64_t(64) * sh.N * 4u);
        Buf id_g = make_buf(32u), val_g = make_buf(32u);
        fill_sentinel(id_g); fill_sentinel(val_g);
        const Status st_g = run_frame([&](MetalCommandStream& s) {
            DqWeight dw{};
            dw.q = w.view(); dw.scales = sc.view(); dw.n = sh.N; dw.k = sh.k; dw.bits = 8; dw.group_size = sh.G;
            dw.scale_bf16 = true;
            for (uint32_t r = 0; r < 8u; ++r) {
                DqGemvArgs ga{};
                ga.w = dw;
                ga.xt = xt.view().slice(uint64_t(r) * sh.xs * 4u, uint64_t(sh.xs) * 4u);
                ga.y = logits.view().slice(uint64_t(r) * sh.N * 4u, uint64_t(sh.N) * 4u);
                ga.part = part.view();
                ga.rows = 1u; ga.x_stride = sh.xs; ga.y_stride = sh.N; ga.out_f32 = true;
                TRY_ST(dq.gemv(s, ga));
            }
            bar(s);
            ArgmaxArgs am{};
            am.logits = logits.view(); am.ids = id_g.view(); am.vals = val_g.view(); am.rows = 8u; am.vocab = sh.N;
            return K().argmax(s, am);
        });
        const uint32_t nb = p6m_dq_nblocks(sh.N, sh.k);
        Buf bvp = make_buf(uint64_t(8) * nb * 4u), bip = make_buf(uint64_t(8) * nb * 4u), idp = make_buf(32u),
            valp = make_buf(32u);
        uint32_t runs = 0, pass = 0;
        for (uint32_t rr = 5u; rr <= 8u; ++rr) {
            const P6mDqHeadArgmaxParams pv{sh.N, sh.k, sh.G, rr, sh.xs, nb, 4u, 0u};
            fill_sentinel(idp); fill_sentinel(valp);
            const bool ran = run_frame([&](MetalCommandStream& s) {
                p6m_lm_enc(s, op.r[rr - 5u], 1u, lp.st2, pv, w.view(), sc.view(), xt.view(), bvp.view(), bip.view(),
                           idp.view(), valp.view(), 128u);
                return Status::Ok();
            }).ok();
            ++runs;
            if (ran && same_bytes(idp.as<uint8_t>(), id_g.as<uint8_t>(), size_t(rr) * 4u) &&
                same_bytes(valp.as<uint8_t>(), val_g.as<uint8_t>(), size_t(rr) * 4u)) {
                ++pass;
            } else {
                std::printf("    mismatch: p6o_r%u vs R=1 dq_gemv + argmax\n", rr);
            }
        }
        if (prod1) {
            report(st_g.ok() && pass == runs,
                   "p6o lm_head qwen4-35b BF16: row r of p6o_r{rr} (rr = 5..8) == R=1 dyn_dq_gemv_i8 + qw4_argmax on "
                   "row r: %u / %u (0-bit id + value)", pass, runs);
        } else {
            std::printf("    [INFO] R=1 dq_gemv reference not split-free (split_k=%u sg_split=%u): %u / %u identical\n",
                        dq_gemv_split_k(sh.N, sh.k, 8u), dq_gemv_sg_split(sh.N, sh.k, 8u, 1u), pass, runs);
        }
    }
    // Property shapes: N not a multiple of 32, CPT < 8 (K = 64 -> LG = 4), CPT = 12 (K = 192), G = 64 / 128, strided x~.
    const Shape shapes[] = {
        {4099u, 512u, 128u, 512u}, {4099u, 512u, 64u, 524u}, {257u, 256u, 64u, 256u}, {1999u, 2048u, 128u, 2060u},
        {4099u, 64u, 64u, 64u},    {1999u, 192u, 64u, 196u}, {1999u, 2048u, 64u, 2048u},
    };
    for (const Shape& sh : shapes) {
        Buf w = make_buf(uint64_t(sh.N) * sh.k), sc = make_buf(uint64_t(sh.N) * (sh.k / sh.G) * 2u),
            xt = make_buf(uint64_t(RM) * sh.xs * 4u);
        for (int bfi = 0; bfi < 2; ++bfi) {
            const bool bf = bfi != 0;
            fill(sh, bf, w, sc, xt, bfi == 0);
            for (uint32_t R : {3u, 5u, 6u, 7u, 8u, 16u}) run_case("prop", sh, bf, R, w, sc, xt);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// test_p6o_gu_bench: E = 256 top-8 D = 2048 I = 512, fresh routing + x~ per rep (32 reps / frame) so the experts stream
// from DRAM; A = p6o (256 / 512 / 1024 threads), B = production gu_nowht_q1 (64t) -> barrier -> moe_wht128.
// Ceiling diagnostic: q1 alone (no wht128, no barrier) vs q1 + wht128 = the most ANY fusion can gain.
// ---------------------------------------------------------------------------------------------------------
void test_p6o_gu_bench() {
    std::printf("\n[p6o_gu_bench] gate_up + WHT-128 paired ABBA (E=256 top-8 D=2048 I=512, sign_mode 2)\n");
    P6oGuPipes gp;
    REQUIRE_OK(p6o_load_gu(&gp));
    const uint32_t E = 256u, D = 2048u, I = 512u, ITERS = 32u, RMAX = 16u, PM = RMAX * kP6oTopK;
    const uint64_t seed = 0x5EEDull;
    for (uint32_t bits : {8u, 4u}) {
        const uint32_t bi = bits == 8u ? 0u : 1u;
        P6oExperts x = p6o_make_experts(E, D, I, bits, false);
        std::vector<Buf> bids, bxt;
        for (uint32_t it = 0; it < ITERS; ++it) {
            bids.push_back(make_buf(uint64_t(PM) * 4u));
            bxt.push_back(make_buf(uint64_t(RMAX) * D * 4u));
        }
        Buf sb = make_buf(64u), h = make_buf(uint64_t(PM) * I * 2u), ht = make_buf(uint64_t(PM) * I * 4u),
            ht2 = make_buf(uint64_t(PM) * I * 4u);
        std::mt19937 rng(0x50364F42u + bits);
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            double ub = 0.0;
            for (uint32_t it = 0; it < ITERS; ++it) {
                int32_t* ip = bids[it].as<int32_t>();
                p6o_fill_routing(rng, E, R, D, D, ip, bxt[it].as<float>());
                std::vector<int32_t> u(ip, ip + R * kP6oTopK);
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                for (int32_t e : u) ub += double(x.gu_bytes(uint32_t(e)));
            }
            const double bytes = ub / ITERS;
            const Qw4DqMoeParams p = p6o_gu_params(x, R, D, 2u, seed, 0u);
            const uint32_t P = p.n_pairs;
            {  // 0-bit at production geometry (iteration 0), every benched thread count.
                fill_sentinel(ht);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    p6o_enc_gu_base(s, gp, x, p, bxt[0].view(), bids[0].view(), sb.view(), h.view(), ht.view());
                    return Status::Ok();
                }));
                uint32_t runs = 0, pass = 0;
                for (uint32_t th : {256u, 512u, 1024u}) {
                    fill_sentinel(ht2);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        p6o_enc_gu(s, gp, x, p, th, bxt[0].view(), bids[0].view(), sb.view(), ht2.view());
                        return Status::Ok();
                    }));
                    ++runs;
                    pass += same_bytes(ht2.as<uint8_t>(), ht.as<uint8_t>(), size_t(P) * I * 4u) ? 1u : 0u;
                }
                report(pass == runs && count_sentinel_u32(ht.as<uint32_t>(), size_t(P) * I) == 0,
                       "p6o gu_wht128 bench geometry i%u R=%u: %u / %u thread counts == q1 + wht128 (0-bit, E=256)",
                       bits, R, pass, runs);
            }
            uint32_t cb = 0;
            auto base = [&](MetalCommandStream& s) {
                const uint32_t it = cb++ % ITERS;
                p6o_enc_gu_base(s, gp, x, p, bxt[it].view(), bids[it].view(), sb.view(), h.view(), ht.view());
                return Status::Ok();
            };
            {
                uint32_t cc = 0;
                char label[96];
                std::snprintf(label, sizeof label, "P6O diag gu ceiling (q1 alone) i%u R=%2u vs q1+wht128", bits, R);
                abba_pair(label, bytes, int(ITERS), base, [&](MetalCommandStream& s) {
                    const uint32_t it = cc++ % ITERS;
                    const uint32_t rows_tg = 2u * (32u / p6o_lg(x.D * x.bits / 8u / 16u));
                    const BufferView b1[4] = {x.refs.view(), bxt[it].view(), bids[it].view(), h.view()};
                    s.dispatch_threadgroups(gp.q1[bi], (x.I + rows_tg - 1u) / rows_tg, p.n_pairs, 1u, 64u, 1u, 1u, b1,
                                            4u, &p, sizeof p);
                    return Status::Ok();
                });
            }
            for (uint32_t th : {256u, 512u, 1024u}) {
                uint32_t cc = 0;
                char label[96];
                std::snprintf(label, sizeof label, "P6O gu_wht128_p6o i%u R=%2u %4ut vs q1+wht128", bits, R, th);
                abba_pair(label, bytes, int(ITERS), base, [&](MetalCommandStream& s) {
                    const uint32_t it = cc++ % ITERS;
                    p6o_enc_gu(s, gp, x, p, th, bxt[it].view(), bids[it].view(), sb.view(), ht.view());
                    return Status::Ok();
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// test_p6o_lm_bench: N = 248320, K = 2048, G = 128, R = 5..8; A = p6o_r{R}, B = the production p6m route (R = 5..6 ->
// p6m_r6, 7..8 -> p6m_r8) and B' = p6m_r8. Both arms include qw4_dq_lm_head_argmax_stage2.
// ---------------------------------------------------------------------------------------------------------
void test_p6o_lm_bench() {
    std::printf("\n[p6o_lm_bench] lm_head argmax R = 4..8 paired ABBA (N=248320 K=2048 G=128)\n");
    OptsGuard og(m5_default_opts());
    P6mLmPipes lp;
    REQUIRE_OK(p6m_load_lm(&lp));
    P6oLmPipes op;
    REQUIRE_OK(p6o_load_lm(&op));
    const uint32_t N = 248320u, Kd = 2048u, G = 128u;
    Buf w = make_buf(uint64_t(N) * Kd), sc = make_buf(uint64_t(N) * (Kd / G) * 2u), xt = make_buf(8u * Kd * 4u);
    for (size_t i = 0; i < size_t(N) * Kd; i += 8) {
        const uint64_t v = fast_u64();
        std::memcpy(w.as<uint8_t>() + i, &v, 8);
    }
    for (size_t i = 0; i < size_t(N) * (Kd / G); ++i) sc.as<uint16_t>()[i] = 0x2000u + uint16_t(fast_u64() & 0x3FFu);
    for (size_t i = 0; i < size_t(8) * Kd; ++i) xt.as<float>()[i] = 0.01f * float(int(i % 31u) - 15);
    const uint32_t nb = p6m_dq_nblocks(N, Kd);
    Buf bv = make_buf(dq_lm_head_argmax_scratch_bytes(8u, N)), bi = make_buf(dq_lm_head_argmax_scratch_bytes(8u, N)),
        oid = make_buf(32u), oval = make_buf(32u);
    const double bytes = double(N) * Kd + double(N) * (Kd / G) * 2.0;
    auto p6m_arm = [&](uint32_t ri, uint32_t R) {
        return [&, ri, R](MetalCommandStream& s) {
            const P6mDqHeadArgmaxParams p{N, Kd, G, R, Kd, nb, 0u, 0u};
            p6m_lm_enc(s, lp.p6m[0][ri], (R + kP6mLmRmax[ri] - 1u) / kP6mLmRmax[ri], lp.st2, p, w.view(), sc.view(),
                       xt.view(), bv.view(), bi.view(), oid.view(), oval.view(), 128u);
            return Status::Ok();
        };
    };
    auto p6o_arm = [&](uint32_t R) {
        return [&, R](MetalCommandStream& s) {
            const P6mDqHeadArgmaxParams p{N, Kd, G, R, Kd, nb, 0u, 0u};
            p6m_lm_enc(s, op.r[R - 5u], 1u, lp.st2, p, w.view(), sc.view(), xt.view(), bv.view(), bi.view(), oid.view(),
                       oval.view(), 128u);
            return Status::Ok();
        };
    };
    // Diagnostics: predicated r6 / r8 bodies on R = 4 work, and the per-row cost beyond the R = 4 DRAM floor.
    abba_pair("P6O diag lm_head R=4: p6m_r6 vs p6m_r4", bytes, 8, p6m_arm(2u, 4u), p6m_arm(3u, 4u));
    abba_pair("P6O diag lm_head R=4: p6m_r8 vs p6m_r4", bytes, 8, p6m_arm(2u, 4u), p6m_arm(4u, 4u));
    abba_pair("P6O diag lm_head R=6 (p6m_r6) vs R=4 (p6m_r4)", bytes, 8, p6m_arm(2u, 4u), p6m_arm(3u, 6u));
    abba_pair("P6O diag lm_head R=8 (p6m_r8) vs R=4 (p6m_r4)", bytes, 8, p6m_arm(2u, 4u), p6m_arm(4u, 8u));
    for (uint32_t R = 5u; R <= 8u; ++R) {
        const uint32_t ri = p6m_lm_route(R);
        char label[96];
        std::snprintf(label, sizeof label, "P6O lm_head R=%u p6o_r%u vs p6m_r%u (route)", R, R, kP6mLmRmax[ri]);
        abba_pair(label, bytes, 8, p6m_arm(ri, R), p6o_arm(R));
        if (ri != 4u) {
            std::snprintf(label, sizeof label, "P6O lm_head R=%u p6o_r%u vs p6m_r8", R, R);
            abba_pair(label, bytes, 8, p6m_arm(4u, R), p6o_arm(R));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// test_p6o_dc_bench (optional moe_str_dc check, measurement only): routed down + combine + shared-expert DynamoQ down +
// HcWrite at E = 256 top-8 D = 2048 I = Is = 512. B = production qw4_dq_moe_down_combine_p6m_{i8 | i4_sh8} (BR = 1, 64t),
// A = the existing occupancy variants (BR = 2 / 4 at 64t, BR = 4 at 32t, legacy 128t NR = 2). 0-bit out + hc_x first.
// ---------------------------------------------------------------------------------------------------------
void test_p6o_dc_bench() {
    std::printf("\n[p6o_dc_bench] down_combine occupancy sweep (E=256 top-8 D=2048 I=512, shared DQ INT8, HC fuse)\n");
    const uint32_t E = 256u, D = 2048u, I = 512u, Is = 512u, ITERS = 16u, RMAX = 16u, PM = RMAX * kP6oTopK, HC = 4u;
    struct Var {
        const char* suf;
        uint32_t sg, br, nr;  // nr = 2: legacy qw4_dq_moe_down_combine_* (grid (D / rows_tg, R))
    };
    const Var vars[] = {{"", 2u, 1u, 0u}, {"_br2", 2u, 2u, 0u}, {"_br4", 2u, 4u, 0u}, {"_br4_t32", 1u, 4u, 0u},
                        {"legacy", 4u, 1u, 2u}};
    Buf shq = make_buf(uint64_t(D) * Is), shs = make_buf(uint64_t(D) * (Is / 128u) * 2u),
        shht = make_buf(uint64_t(RMAX) * Is * 4u), shg = make_buf(uint64_t(RMAX) * 2u),
        out = make_buf(uint64_t(RMAX) * D * 2u), out_b = make_buf(uint64_t(RMAX) * D * 2u),
        hcx = make_buf(uint64_t(RMAX) * HC * D * 2u), hcx0 = make_buf(uint64_t(RMAX) * HC * D * 2u),
        hcx_b = make_buf(uint64_t(RMAX) * HC * D * 2u), inj = make_buf(uint64_t(RMAX) * HC * 2u);
    for (uint64_t i = 0; i < shq.bytes(); i += 8u) {
        const uint64_t v = fast_u64();
        std::memcpy(shq.as<uint8_t>() + i, &v, 8);
    }
    for (uint64_t i = 0; i < uint64_t(D) * (Is / 128u); ++i) shs.as<uint16_t>()[i] = f2bf(urand(0.5f, 1.5f) / 2048.0f);
    for (uint64_t i = 0; i < uint64_t(RMAX) * Is; ++i) shht.as<float>()[i] = urand(-2.0f, 2.0f);
    for (uint32_t i = 0; i < RMAX; ++i) shg.as<uint16_t>()[i] = f2bf(urand(-2.0f, 2.0f));
    fast_bf16(hcx0.as<uint16_t>(), size_t(RMAX) * HC * D, 2.0f);
    for (uint32_t i = 0; i < RMAX * HC; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
    for (uint32_t bits : {8u, 4u}) {
        P6oExperts x = p6o_make_experts(E, D, I, bits, true);
        const char* bsuf = bits == 8u ? "i8" : "i4_sh8";
        MetalPipeline pipes[5];
        for (uint32_t v = 0; v < 5u; ++v) {
            char name[96];
            if (vars[v].nr == 2u) {
                std::snprintf(name, sizeof name, "qw4_dq_moe_down_combine_%s", bsuf);
            } else {
                std::snprintf(name, sizeof name, "qw4_dq_moe_down_combine_p6m_%s%s", bsuf, vars[v].suf);
            }
            REQUIRE_OK(g_gpu->dev->get_pipeline(name, &pipes[v]));
        }
        std::vector<Buf> bids, bw, bht;
        std::mt19937 rng(0x50364F44u + bits);
        for (uint32_t it = 0; it < ITERS; ++it) {
            bids.push_back(make_buf(uint64_t(PM) * 4u));
            bw.push_back(make_buf(uint64_t(PM) * 2u));
            bht.push_back(make_buf(uint64_t(PM) * I * 4u));
            for (uint64_t i = 0; i < uint64_t(PM) * I; ++i) bht[it].as<float>()[i] = urand(-3.0f, 3.0f);
            for (uint32_t i = 0; i < PM; ++i) bw[it].as<uint16_t>()[i] = f2bf(urand(0.05f, 0.3f));
        }
        std::vector<float> xdummy(size_t(RMAX) * D);
        for (uint32_t R : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            double ub = 0.0;
            for (uint32_t it = 0; it < ITERS; ++it) {
                int32_t* ip = bids[it].as<int32_t>();
                p6o_fill_routing(rng, E, R, D, D, ip, xdummy.data());
                std::vector<int32_t> u(ip, ip + R * kP6oTopK);
                std::sort(u.begin(), u.end());
                u.erase(std::unique(u.begin(), u.end()), u.end());
                ub += double(u.size()) * D * I * bits / 8.0;
            }
            const double bytes = ub / ITERS + double(D) * Is;
            Qw4DqMoeDownCombineParams p{};
            p.rows = R; p.top_k = kP6oTopK; p.d_model = D; p.d_ff = I; p.n_experts = E;
            p.out_stride = D; p.shared_stride = D; p.gate_stride = 1u;
            p.hc_count = HC; p.hc_row_stride = HC * D; p.inj_stride = HC;
            p.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_HC_FUSE | QW4_DQ_DC_SH_BF16;
            p.sh_d_ff = Is; p.sh_group = 128u;
            const uint32_t lg = p6o_lg(I * bits / 8u / 16u);
            auto enc = [&](MetalCommandStream& s, uint32_t v, uint32_t it) {
                const BufferView b[11] = {x.refs.view(), bht[it].view(), bids[it].view(), bw[it].view(), shq.view(),
                                          shs.view(), shht.view(), shg.view(), out.view(), hcx.view(), inj.view()};
                const Var& vr = vars[v];
                const uint32_t rows_tg = vr.sg * (32u / lg) * (vr.nr == 2u ? 2u : 1u);
                const uint32_t gy = vr.nr == 2u ? R : (R + vr.br - 1u) / vr.br;
                s.dispatch_threadgroups(pipes[v], (D + rows_tg - 1u) / rows_tg, gy, 1u, vr.sg * 32u, 1u, 1u, b, 11u,
                                        &p, sizeof p);
            };
            // 0-bit: every variant's out + hc_x == the production p6m BR = 1 kernel (iteration 0, fresh hc_x).
            uint32_t runs = 0, pass = 0;
            for (uint32_t v = 0; v < 5u; ++v) {
                std::memcpy(hcx.as<uint8_t>(), hcx0.as<uint8_t>(), hcx.bytes());
                fill_sentinel(out);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    enc(s, v, 0u);
                    return Status::Ok();
                }));
                if (v == 0u) {
                    std::memcpy(out_b.as<uint8_t>(), out.as<uint8_t>(), out.bytes());
                    std::memcpy(hcx_b.as<uint8_t>(), hcx.as<uint8_t>(), hcx.bytes());
                    continue;
                }
                ++runs;
                pass += (same_bytes(out.as<uint8_t>(), out_b.as<uint8_t>(), size_t(R) * D * 2u) &&
                         same_bytes(hcx.as<uint8_t>(), hcx_b.as<uint8_t>(), size_t(R) * HC * D * 2u))
                            ? 1u
                            : 0u;
            }
            report(pass == runs && count_sentinel_u16(out_b.as<uint16_t>(), size_t(R) * D) == 0,
                   "p6o dc sweep %s R=%u: %u / %u variants == p6m BR=1 (0-bit out + hc_x)", bsuf, R, pass, runs);
            for (uint32_t v = 1u; v < 5u; ++v) {
                uint32_t cb = 0, cc = 0;
                char label[96];
                std::snprintf(label, sizeof label, "P6O dc %s R=%2u %s vs p6m BR=1", bsuf, R,
                              vars[v].nr == 2u ? "legacy_sg4_nr2" : vars[v].suf + 1);
                abba_pair(label, bytes, int(ITERS),
                          [&](MetalCommandStream& s) {
                              enc(s, 0u, cb++ % ITERS);
                              return Status::Ok();
                          },
                          [&, v](MetalCommandStream& s) {
                              enc(s, v, cc++ % ITERS);
                              return Status::Ok();
                          });
            }
        }
    }
}

} // namespace

// =========================================================================================================
// main
// =========================================================================================================
// ---- P6o p6o_hc_decode bench helpers ----
const MetalPipeline& p6o_pipe(const std::string& name) {
    static std::vector<std::pair<std::string, MetalPipeline>>* cache = new std::vector<std::pair<std::string, MetalPipeline>>();
    for (auto& e : *cache) {
        if (e.first == name) return e.second;
    }
    MetalPipeline mp{};
    const Status st = g_gpu->dev->get_pipeline(name, &mp);
    if (!st.ok() || !mp.valid()) {
        std::fprintf(stderr, "p6o_pipe: missing pipeline %s\n", name.c_str());
        std::exit(1);
    }
    cache->emplace_back(name, mp);
    return cache->back().second;
}

bool p6o_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// =========================================================================================================
// test_p6o_hc: p6o_hc_decode (DYNAMO_NO_P6O_HC_DECODE) G0 — routing queries, 0-bit parity of p6o on == p6o off == the
// M3 5-dispatch HcRead chain (rmsnorm | 2 x bf16_gemv | hc_lowrank_act | bf16_gemv | hc_mix) for R = 1..8 (with / without
// inject and AttnNext tap), FP64 oracle tolerance, rows-exact, sentinel no-overrun, strided hc_up_mix, odd-shape fallback,
// and qw4_rmsnorm_gated_wht128_p6o == qw4_rmsnorm_gated_wht128 (FP32 / BF16 out, sign modes 0 / 1 / 2, strided rows).
// =========================================================================================================
Qwen4KernelOpts p6o_hc_opts(bool on) {
    Qwen4KernelOpts o = m5_default_opts();
    o.p6o_hc_decode = on;
    return o;
}

void test_p6o_hc() {
    std::printf("\n[test_p6o_hc] p6o_hc_decode: exact-R HcRead down_inj / up_mix (+tap) and gated WHT norm, 0-bit vs p6o off\n");
    const uint32_t D = 2048u, HC = 4u, RANK = 256u, W = D * HC, RM = 16u, TS = D + 64u;
    HcWeights h = make_hc(D, HC, RANK);
    auto X = rand_bf16(size_t(RM) * W, -2.0f, 2.0f);
    for (uint32_t r = 0; r < RM; ++r)
        for (uint32_t s = 0; s < HC; ++s)
            for (uint32_t c = 0; c < D; ++c) X[size_t(r) * W + s * D + c] = f2bf(bf2f(X[size_t(r) * W + s * D + c]) * (0.5f + s));
    Buf bX = make_buf_from(X);

    // ---- 1. routing queries ----
    {
        HcScratch sc = make_hc_scratch(8u, h);
        bool on_all = true, off_any = false, p6m_any = false, fuse_any = false, noinj_all = true, r9 = true;
        for (uint32_t R = 1u; R <= 8u; ++R) {
            const HcReadArgs a = hc_args(h, sc, bX.view(), R, true);
            HcUpMixArgs m{};
            m.a = sc.a.view(); m.w_up = h.b_up.view(); m.normed = sc.normed.view(); m.x_in = sc.x_in.view();
            m.rows = R; m.d_model = D; m.hc_count = HC; m.rank = RANK;
            { OptsGuard g(p6o_hc_opts(true)); on_all = on_all && K().hc_read_uses_p6o(a) && K().hc_up_mix_uses_p6o(m); }
            { OptsGuard g(p6o_hc_opts(false)); off_any = off_any || K().hc_read_uses_p6o(a) || K().hc_up_mix_uses_p6o(m); }
            {
                Qwen4KernelOpts o = p6o_hc_opts(true);
                o.p6m_hc_opt = false;
                OptsGuard g(o);
                p6m_any = p6m_any || K().hc_read_uses_p6o(a) || K().hc_up_mix_uses_p6o(m);
            }
            {
                Qwen4KernelOpts o = p6o_hc_opts(true);
                o.m4_hc_fuse = false;
                OptsGuard g(o);
                fuse_any = fuse_any || K().hc_read_uses_p6o(a);
            }
            OptsGuard g(p6o_hc_opts(true));
            noinj_all = noinj_all && K().hc_read_uses_p6o(hc_args(h, sc, bX.view(), R, false));
        }
        {
            OptsGuard g(p6o_hc_opts(true));
            HcUpMixArgs m{};
            m.a = sc.a.view(); m.w_up = h.b_up.view(); m.normed = sc.normed.view(); m.x_in = sc.x_in.view();
            m.rows = 9u; m.d_model = D; m.hc_count = HC; m.rank = RANK;
            r9 = !K().hc_up_mix_uses_p6o(m) && !K().hc_read_uses_p6o(hc_args(h, sc, bX.view(), 9u, true));
            m.rows = 4u; m.rank = 128u;
            r9 = r9 && !K().hc_up_mix_uses_p6o(m);
            m.rank = RANK; m.hc_count = 3u;
            r9 = r9 && !K().hc_up_mix_uses_p6o(m);
            m.hc_count = HC; m.a_stride = RANK + 4u;
            r9 = r9 && !K().hc_up_mix_uses_p6o(m);
        }
        report(on_all, "p6o on: hc_read and hc_up_mix route to the p6o kernels at every R = 1..8 (Qwen4 geometry)");
        report(!off_any, "p6o off (DYNAMO_NO_P6O_HC_DECODE): no p6o route at any R");
        report(!p6m_any, "p6m off (DYNAMO_NO_P6M_HC_OPT): no p6o route at any R (full pre-p6m rollback)");
        report(!fuse_any, "no p6o down_inj route under m4_hc_fuse off (M3 5-dispatch chain)");
        report(noinj_all, "no-inject (final mixer) hc_read routes W_dn to the p6o kernel (n_inj = 0) at every R = 1..8");
        report(r9, "no p6o route for R = 9 / rank 128 / hc 3 / a_stride %% 8 != 0");
    }

    // ---- 2. hc_read parity: p6o on == p6o off == M3 5-dispatch chain, R = 1..8, inject x tap ----
    Qwen4KernelOpts m3c = p6o_hc_opts(false);
    m3c.m4_hc_fuse = false;
    std::vector<std::vector<uint16_t>> xin8(2);
    for (int inj = 1; inj >= 0; --inj) {
        for (int tp = 0; tp < 2; ++tp) {
            if (tp && !inj) continue; // the tap is only fused into the inject (attn) HcRead
            uint32_t pass = 0;
            for (uint32_t R = 1u; R <= 8u; ++R) {
                Buf tb[3] = {make_buf(size_t(RM) * TS * 2u), make_buf(size_t(RM) * TS * 2u), make_buf(size_t(RM) * TS * 2u)};
                HcScratch sc[3] = {make_hc_scratch(RM, h), make_hc_scratch(RM, h), make_hc_scratch(RM, h)};
                const Qwen4KernelOpts os[3] = {p6o_hc_opts(true), p6o_hc_opts(false), m3c};
                bool ok = true;
                for (int v = 0; v < 3; ++v) {
                    fill_sentinel(tb[v]); fill_sentinel(sc[v].a);
                    OptsGuard g(os[v]);
                    HcReadArgs a = hc_args(h, sc[v], bX.view(), R, inj != 0);
                    if (tp) { a.tap = tb[v].view(); a.tap_stride = TS; }
                    ok = ok && run_frame([&](MetalCommandStream& s) { return K().hc_read(s, a); }).ok();
                }
                const uint16_t* x0 = sc[0].x_in.as<uint16_t>();
                ok = ok && count_sentinel_u16(x0, size_t(R) * D) == 0 &&
                     count_sentinel_u16(x0 + size_t(R) * D, size_t(RM - R) * D) == size_t(RM - R) * D;
                for (int v = 1; v < 3 && ok; ++v) {
                    ok = same_bytes(x0, sc[v].x_in.as<uint16_t>(), size_t(R) * D * 2u) &&
                         same_bytes(sc[0].a.as<uint16_t>(), sc[v].a.as<uint16_t>(), size_t(R) * RANK * 2u);
                    if (inj) ok = ok && same_bytes(sc[0].inj.as<uint16_t>(), sc[v].inj.as<uint16_t>(), size_t(R) * HC * 2u);
                    if (tp) {
                        for (uint32_t r = 0; r < R && ok; ++r)
                            ok = same_bytes(tb[0].as<uint16_t>() + size_t(r) * TS, x0 + size_t(r) * D, size_t(D) * 2u) &&
                                 same_bytes(tb[v].as<uint16_t>() + size_t(r) * TS, x0 + size_t(r) * D, size_t(D) * 2u);
                        ok = ok && count_sentinel_u16(tb[0].as<uint16_t>() + size_t(R) * TS, size_t(RM - R) * TS) ==
                                       size_t(RM - R) * TS;
                    }
                }
                if (inj) ok = ok && count_sentinel_u16(sc[0].inj.as<uint16_t>(), size_t(R) * HC) == 0 &&
                              count_sentinel_u16(sc[0].inj.as<uint16_t>() + size_t(R) * HC, size_t(RM - R) * HC) ==
                                  size_t(RM - R) * HC;
                if (ok) pass |= 1u << (R - 1u);
                if (R == 8u && !tp) xin8[inj] = download<uint16_t>(sc[0].x_in, size_t(R) * D);
            }
            report(pass == 0xFFu, "hc_read p6o on == p6o off == M3 5-dispatch chain (x_in, a%s%s), R = 1..8, no write past "
                   "row R - 1 (pass mask 0x%02X, 0-bit)", inj ? ", inj" : ", no inject", tp ? ", tap" : "", pass);
        }
    }
    // FP64 oracle (R = 8, p6o on) and the no-inject mixer == inject x_in (same weights).
    {
        std::vector<double> rx, ri, rx_all;
        for (uint32_t r = 0; r < 8u; ++r) {
            hc_oracle(h, X.data() + size_t(r) * W, 4.0, rx, ri);
            rx_all.insert(rx_all.end(), rx.begin(), rx.end());
        }
        check_tol("p6o HcRead x_in (R = 8) vs FP64 oracle", bf16_to_d(xin8[1].data(), size_t(8) * D), rx_all,
                  Tol{1.5e-2, 6e-3});
        report(xin8[0] == xin8[1], "p6o no-inject HcRead x_in == inject HcRead x_in (same weights, R = 8)");
    }
    // Rows-exact (p6o on): row r of an R-row HcRead == the 1-row HcRead of row r, for every R = 2..8.
    {
        OptsGuard g(p6o_hc_opts(true));
        std::vector<HcScratch> s1;
        for (uint32_t r = 0; r < 8u; ++r) s1.push_back(make_hc_scratch(1u, h));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t r = 0; r < 8u; ++r) {
                TRY_ST(K().hc_read(s, hc_args(h, s1[r], bX.at(uint64_t(r) * W * 2u, uint64_t(W) * 2u), 1u, true)));
                bar(s);
            }
            return Status::Ok();
        }));
        uint32_t pass = 0;
        for (uint32_t R = 2u; R <= 8u; ++R) {
            HcScratch sc = make_hc_scratch(R, h);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().hc_read(s, hc_args(h, sc, bX.view(), R, true)); }));
            bool ok = true;
            for (uint32_t r = 0; r < R && ok; ++r)
                ok = same_bytes(sc.x_in.as<uint16_t>() + size_t(r) * D, s1[r].x_in.as<uint16_t>(), size_t(D) * 2u) &&
                     same_bytes(sc.inj.as<uint16_t>() + size_t(r) * HC, s1[r].inj.as<uint16_t>(), size_t(HC) * 2u);
            if (ok) pass |= 1u << (R - 1u);
        }
        report(pass == 0xFEu, "p6o hc_read rows-exact: row r of R = 2..8 == 1-row call on row r (x_in, inj; mask 0x%02X)",
               pass);
    }

    // ---- 3. hc_up_mix: strided a / N / out + tap stride (p6o route) and odd shapes (fallback), on == off ----
    {
        struct UpCase {
            const char* name;
            uint32_t    D, hc, rank, as, ns, os, ts;
            bool        p6o;
        };
        const UpCase cases[] = {
            {"qwen4-35b strided", 2048u, 4u, 256u, 264u, 8192u + 64u, 2048u + 32u, 3u * 2048u, true},
            {"D200 hc4 r256 (odd D)", 200u, 4u, 256u, 256u, 800u, 200u, 200u, true},
            {"D136 hc3 r256 (fallback)", 136u, 3u, 256u, 256u, 408u, 136u, 136u, false},
            {"D96 hc4 r128 (fallback)", 96u, 4u, 128u, 128u, 384u, 96u, 96u, false},
        };
        std::mt19937 rng(0x50364F48u);
        for (const UpCase& c : cases) {
            const uint32_t Wc = c.hc * c.D;
            Buf a = make_buf(uint64_t(RM) * c.as * 2u), w = make_buf(uint64_t(Wc) * c.rank * 2u),
                nrm = make_buf(uint64_t(RM) * c.ns * 2u);
            p6m_fill_bf16(a.as<uint16_t>(), size_t(RM) * c.as, rng, -1.5f, 3.0f);
            p6m_fill_bf16(w.as<uint16_t>(), size_t(Wc) * c.rank, rng, -0.08f, 0.08f);
            p6m_fill_bf16(nrm.as<uint16_t>(), size_t(RM) * c.ns, rng, -3.0f, 3.0f);
            p6m_plant_edges(a.as<uint16_t>(), size_t(RM) * c.as, 29u, rng);
            p6m_plant_edges(nrm.as<uint16_t>(), size_t(RM) * c.ns, 41u, rng);
            uint32_t pass = 0;
            bool routed = true;
            for (uint32_t R = 1u; R <= 8u; ++R) {
                for (int tp = 0; tp < 2; ++tp) {
                    Buf o[2] = {make_buf(uint64_t(RM) * c.os * 2u), make_buf(uint64_t(RM) * c.os * 2u)};
                    Buf t[2] = {make_buf(uint64_t(RM) * c.ts * 2u), make_buf(uint64_t(RM) * c.ts * 2u)};
                    bool ok = true;
                    for (int v = 0; v < 2; ++v) {
                        fill_sentinel(o[v]); fill_sentinel(t[v]);
                        OptsGuard g(p6o_hc_opts(v == 0));
                        HcUpMixArgs m{};
                        m.a = a.view(); m.w_up = w.view(); m.normed = nrm.view(); m.x_in = o[v].view();
                        m.rows = R; m.d_model = c.D; m.hc_count = c.hc; m.rank = c.rank;
                        m.a_stride = c.as; m.n_row_stride = c.ns; m.out_stride = c.os;
                        if (tp) { m.tap = t[v].view(); m.tap_stride = c.ts; }
                        if (v == 0) routed = routed && (K().hc_up_mix_uses_p6o(m) == c.p6o);
                        ok = ok && run_frame([&](MetalCommandStream& s) { return K().hc_up_mix(s, m); }).ok();
                    }
                    for (uint32_t r = 0; r < R && ok; ++r) {
                        const uint16_t* g0 = o[0].as<uint16_t>() + size_t(r) * c.os;
                        ok = count_sentinel_u16(g0, c.D) == 0 &&
                             same_bytes(g0, o[1].as<uint16_t>() + size_t(r) * c.os, size_t(c.D) * 2u) &&
                             count_sentinel_u16(g0 + c.D, c.os - c.D) == c.os - c.D; // stride gap untouched
                        if (tp) ok = ok && same_bytes(t[0].as<uint16_t>() + size_t(r) * c.ts, g0, size_t(c.D) * 2u) &&
                                     same_bytes(t[1].as<uint16_t>() + size_t(r) * c.ts, g0, size_t(c.D) * 2u);
                    }
                    ok = ok && count_sentinel_u16(o[0].as<uint16_t>() + size_t(R) * c.os, size_t(RM - R) * c.os) ==
                                   size_t(RM - R) * c.os;
                    if (ok) pass |= 1u << ((R - 1u) * 2u + uint32_t(tp));
                }
            }
            report(pass == 0xFFFFu && routed, "hc_up_mix %-26s p6o on == off, R = 1..8 x tap (route %s, mask 0x%04X, 0-bit)",
                   c.name, c.p6o ? "p6o" : "fallback", pass);
        }
    }

    // ---- 4. qw4_rmsnorm_gated_wht128_p6o == qw4_rmsnorm_gated_wht128 ----
    {
        const uint32_t H = 32u, GW = H * 128u, XS = GW + 64u, ZS = GW + 128u, OS = GW + 32u, RG = 16u;
        Buf xg = make_buf(uint64_t(RG) * XS * 2u + 16u), zg = make_buf(uint64_t(RG) * ZS * 2u + 16u),
            wg = make_buf(128u * 2u + 16u), sbits = make_buf(uint64_t(GW / 32u) * 4u);
        std::mt19937 rng(0x50364F47u);
        p6m_fill_bf16(xg.as<uint16_t>(), size_t(RG) * XS + 8u, rng, -2.5f, 2.5f);
        p6m_fill_bf16(zg.as<uint16_t>(), size_t(RG) * ZS + 8u, rng, -6.0f, 6.0f);
        p6m_fill_bf16(wg.as<uint16_t>(), 128u + 8u, rng, -1.5f, 1.5f);
        p6m_plant_edges(xg.as<uint16_t>(), size_t(RG) * XS, 31u, rng);
        p6m_plant_edges(zg.as<uint16_t>(), size_t(RG) * ZS, 37u, rng);
        for (uint32_t i = 0; i < GW / 32u; ++i) sbits.as<uint32_t>()[i] = uint32_t(fast_u64());
        // one all-zero head (rs = rsqrt(eps)) in row 0
        std::memset(xg.as<uint16_t>() + 5u * 128u, 0, 128u * 2u);
        uint32_t fails = 0, runs = 0;
        bool routed = true, fallback = true;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            for (uint32_t sm = 0; sm <= 2u; ++sm) {
                for (int bf = 0; bf < 2; ++bf) {
                    for (int strided = 0; strided < 2; ++strided) {
                        Buf o[2] = {make_buf(uint64_t(RG) * OS * 4u), make_buf(uint64_t(RG) * OS * 4u)};
                        bool ok = true;
                        for (int v = 0; v < 2; ++v) {
                            fill_sentinel(o[v]);
                            OptsGuard g(p6o_hc_opts(v == 0));
                            RmsNormGatedWhtArgs ga{};
                            ga.x = xg.view(); ga.z = zg.view(); ga.w = wg.view(); ga.sign_bits = sbits.view();
                            ga.out = o[v].view(); ga.rows = R; ga.heads = H; ga.sign_mode = sm;
                            ga.seed = 0x0123456789ABCDEFull ^ R; ga.out_bf16 = bf != 0; ga.eps = 1e-6f;
                            if (strided) { ga.x_row_stride = XS; ga.z_row_stride = ZS; ga.out_stride = OS; }
                            if (v == 0) routed = routed && (K().rmsnorm_gated_wht128_uses_p6o(ga) == (R <= 8u));
                            ok = ok && run_frame([&](MetalCommandStream& s) { return K().rmsnorm_gated_wht128(s, ga); }).ok();
                        }
                        const size_t n = size_t(R) * (strided ? OS : GW) * (bf ? 2u : 4u);
                        ok = ok && same_bytes(o[0].as<uint8_t>(), o[1].as<uint8_t>(), size_t(RG) * OS * 4u) &&
                             (bf ? count_sentinel_u16(o[0].as<uint16_t>(), n / 2u) <= (strided ? size_t(R) * 32u : 0u)
                                 : count_sentinel_u32(o[0].as<uint32_t>(), n / 4u) <= (strided ? size_t(R) * 32u : 0u));
                        fails += !ok;
                        ++runs;
                    }
                }
            }
        }
        // Misaligned x (2-byte offset view) -> base kernel (route off), still == p6o-off output.
        {
            OptsGuard g(p6o_hc_opts(true));
            RmsNormGatedWhtArgs ga{};
            ga.x = xg.from(2u); ga.z = zg.view(); ga.w = wg.view(); ga.out = xg.view(); ga.rows = 1u; ga.heads = H;
            fallback = !K().rmsnorm_gated_wht128_uses_p6o(ga);
            ga.x = xg.view(); ga.x_row_stride = GW + 2u;
            fallback = fallback && !K().rmsnorm_gated_wht128_uses_p6o(ga);
        }
        report(fails == 0 && routed, "rmsnorm_gated_wht128 p6o (R = 1..8; R = 16 stays on the base kernel) == p6o off: "
               "sign_mode 0/1/2 x FP32/BF16 x strided (%u/%u runs 0-bit, whole output buffer)", runs - fails, runs);
        report(fallback, "rmsnorm_gated_wht128: misaligned x view / odd row stride -> base kernel (no p6o route)");
    }
}

// test_p6o_hc_bench: Stage A — each wired kernel vs the production p6o-off dispatch it replaces; Stage B (the wiring
// gate) — the FULL rows-exact HcRead chain (rmsnorm | down_inj | up_mix) through K().hc_read with
// p6o_hc_decode off (B) vs on (A), 80 HcReads per frame over 80 distinct layer weight sets (w_norm, W_dn, W_inj, W_up:
// ~680 MB with DYNAMO_P6O_HC_BENCH_FULL=1, 24 layers / reps otherwise), R = 1..8, attn HcRead (+tap), mlp HcRead and
// the no-inject final mixer; plus the GDN-out gated WHT norm (30 calls / frame, R = 1..8).
void test_p6o_hc_bench() {
    std::printf("\n[p6o_hc_bench] p6o_hc_decode paired ABBA (A = p6o on, B = p6o off; Qwen4-35B geometry, cycle 0 dropped)\n");
    const bool quick = !p6o_env_on("DYNAMO_P6O_HC_BENCH_FULL");
    const uint32_t D = 2048u, HC = 4u, RANK = 256u, W = D * HC, NL = quick ? 24u : 80u, TS = D;
    const int REPS = quick ? 24 : 80;
    // All NL layers' weights in one buffer per tensor (layer l at offset l * size).
    HcWeights hw{D, HC, RANK, {}, {}, {}, {}, make_buf(uint64_t(NL) * W * 2u), make_buf(uint64_t(NL) * RANK * W * 2u),
                 make_buf(uint64_t(NL) * W * RANK * 2u), make_buf(uint64_t(NL) * HC * W * 2u)};
    fast_bf16(hw.b_norm.as<uint16_t>(), size_t(NL) * W, 0.5f);
    fast_bf16(hw.b_dn.as<uint16_t>(), size_t(NL) * RANK * W, 0.02f);
    fast_bf16(hw.b_up.as<uint16_t>(), size_t(NL) * W * RANK, 0.15f);
    fast_bf16(hw.b_inj.as<uint16_t>(), size_t(NL) * HC * W, 0.04f);
    Buf X = make_buf(uint64_t(8) * W * 2u), tap = make_buf(uint64_t(8) * TS * 2u);
    fast_bf16(X.as<uint16_t>(), size_t(8) * W, 2.0f);
    HcScratch sc = make_hc_scratch(8u, hw);
    auto args = [&](uint32_t li, uint32_t R, bool inj, bool tp) {
        const uint32_t l = li % NL;
        HcReadArgs a{};
        a.x = X.view(); a.w_norm = hw.b_norm.at(uint64_t(l) * W * 2u, uint64_t(W) * 2u);
        a.w_down = hw.b_dn.at(uint64_t(l) * RANK * W * 2u, uint64_t(RANK) * W * 2u);
        a.w_up = hw.b_up.at(uint64_t(l) * W * RANK * 2u, uint64_t(W) * RANK * 2u);
        a.w_inj = hw.b_inj.at(uint64_t(l) * HC * W * 2u, uint64_t(HC) * W * 2u);
        a.normed = sc.normed.view(); a.d = sc.d.view(); a.a = sc.a.view(); a.u = sc.u.view();
        a.inj_raw = sc.inj_raw.view(); a.x_in = sc.x_in.view(); a.inj = sc.inj.view();
        a.rows = R; a.d_model = D; a.hc_count = HC; a.rank = RANK; a.has_inj = inj;
        if (tp) { a.tap = tap.view(); a.tap_stride = TS; }
        return a;
    };
    const Qwen4KernelOpts on = p6o_hc_opts(true), off = p6o_hc_opts(false);
    // ---- Stage A (per kernel) ----
    // W_dn + W_inj: qw4_hc_down_inj_gemv_p6o_r<R> vs the production p6o-off route (R = 1: 2 x bf16_gemv hc_act;
    // R = 2: p6m r1_s1; 3..4: p6m r1_s4; 5..8: p6m r2_s4 — exactly what hc_read_fused dispatches with p6o off).
    {
        P6mHcPipes pp;
        REQUIRE_OK(p6m_load_hc(&pp));
        auto x = sc.normed.view();
        auto base = [&](MetalCommandStream& s, uint32_t R, uint32_t li) -> Status {
            const HcReadArgs a = args(li, R, true, false);
            if (R == 1u) {
                Bf16GemvArgs g{};
                g.x = x; g.w = a.w_down; g.y = a.a; g.x_stride = W; g.rows = R; g.n = RANK; g.k = W;
                g.hc_count = HC; g.hc_act = 1u;
                TRY_ST(K().bf16_gemv(s, g));
                g.w = a.w_inj; g.y = a.inj; g.n = HC; g.hc_act = 2u;
                return K().bf16_gemv(s, g);
            }
            const P6kDownInjParams p{R, W, RANK, HC, W, RANK, HC, HC};
            const size_t v = R == 2u ? 0u : (R <= 4u ? 2u : 4u);
            p6m_down_enc(s, pp.down[v], kP6mDown[v].rt, kP6mDown[v].sg, p, x, a.w_down, a.w_inj, a.a, a.inj);
            return Status::Ok();
        };
        for (uint32_t R = 1u; R <= 8u; ++R) {
            const MetalPipeline& pipe = p6o_pipe("qw4_hc_down_inj_gemv_p6o_r" + std::to_string(R));
            const P6kDownInjParams p{R, W, RANK, HC, W, RANK, HC, HC};
            uint32_t lb = 0u, lc = 0u;
            char label[128];
            std::snprintf(label, sizeof label, "P6O stageA down_inj R=%u p6o_r%u vs %s", R, R,
                          R == 1u ? "2x bf16_gemv" : R == 2u ? "p6m_r1_s1" : R <= 4u ? "p6m_r1_s4" : "p6m_r2_s4");
            abba_pair(label, double(RANK + HC) * W * 2.0, REPS, [&](MetalCommandStream& s) { return base(s, R, lb++); },
                      [&](MetalCommandStream& s) {
                          const HcReadArgs a = args(lc++, R, true, false);
                          const BufferView b[5] = {x, a.w_down, a.w_inj, a.a, a.inj};
                          s.dispatch_threadgroups(pipe, (RANK + HC + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, b, 5u, &p, sizeof(p));
                          return Status::Ok();
                      });
        }
        // hc_up_mix (+ tap): K().hc_up_mix with p6o off (hc_up_mix_r1 / _r4 / p6m_r8) vs on (p6o_r<R>).
        for (int tp = 0; tp < 2; ++tp) {
            for (uint32_t R = 1u; R <= 8u; ++R) {
                uint32_t li = 0u;
                char label[128];
                std::snprintf(label, sizeof label, "P6O stageA up_mix%s R=%u p6o_r%u vs %s", tp ? "_tap" : "", R, R,
                              R == 1u ? "hc_up_mix_r1" : R <= 4u ? "hc_up_mix_r4" : "p6m_r8");
                abba_opts(label, double(W) * RANK * 2.0, REPS, off, on, [&](MetalCommandStream& s) {
                    const HcReadArgs a = args(li++, R, true, tp != 0);
                    HcUpMixArgs m{};
                    m.a = a.a; m.w_up = a.w_up; m.normed = a.normed; m.x_in = a.x_in; m.rows = R; m.d_model = D;
                    m.hc_count = HC; m.rank = RANK; m.tap = a.tap; m.tap_stride = a.tap_stride;
                    return K().hc_up_mix(s, m);
                });
            }
        }
    }
    // ---- Stage B (full rows-exact HcRead chain) ----
    struct Kind { const char* name; bool inj, tap; };
    const Kind kinds[] = {{"attn HcRead (+tap)", true, true}, {"mlp HcRead", true, false}, {"mixer HcRead (no inj)", false, false}};
    for (const Kind& kd : kinds) {
        for (uint32_t R = 1u; R <= 8u; ++R) {
            uint32_t li = 0u;
            char label[128];
            std::snprintf(label, sizeof label, "P6O hc_read R=%u %s", R, kd.name);
            abba_opts(label, double(2u * RANK + HC) * W * 2.0, REPS, off, on,
                      [&](MetalCommandStream& s) { return K().hc_read(s, args(li++, R, kd.inj, kd.tap)); });
        }
    }
    // GDN out: qw4_rmsnorm_gated_wht128 (32 heads x 128, FP32 out at decode, sign_mode 2), 30 calls / frame.
    {
        const uint32_t H = 32u, GW = H * 128u, NG = 30u, RX = 8u;
        Buf xg = make_buf(uint64_t(RX) * GW * 2u), zg = make_buf(uint64_t(RX) * GW * 2u), wg = make_buf(uint64_t(NG) * 256u),
            og = make_buf(uint64_t(RX) * GW * 4u);
        fast_bf16(xg.as<uint16_t>(), size_t(RX) * GW, 2.0f);
        fast_bf16(zg.as<uint16_t>(), size_t(RX) * GW, 4.0f);
        fast_bf16(wg.as<uint16_t>(), size_t(NG) * 128u, 1.5f);
        // Routed rows only (R = 1..8, FP32 decode out + BF16 out). Larger row counts stay on the base kernel: the 2-head
        // variant LOST there (fleetq #18262: R = 16 1.054x / 1.036x, R = 64 0.902x / 0.897x, R = 512 0.809x / 0.812x).
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            for (int bf = 0; bf < 2; ++bf) {
                uint32_t li = 0u;
                char label[128];
                std::snprintf(label, sizeof label, "P6O rmsnorm_gated_wht128 R=%u %s", R, bf ? "BF16" : "FP32");
                abba_opts(label, double(R) * GW * (4.0 + (bf ? 2.0 : 4.0)), 30, off, on,
                          [&](MetalCommandStream& s) {
                              RmsNormGatedWhtArgs g{};
                              g.x = xg.view(); g.z = zg.view(); g.w = wg.at(uint64_t(li++ % NG) * 256u, 256u);
                              g.out = og.view(); g.rows = R; g.heads = H; g.sign_mode = 2u; g.seed = 0x5EEDull;
                              g.out_bf16 = bf != 0;
                              return K().rmsnorm_gated_wht128(s, g);
                          });
            }
        }
    }
}

// =========================================================================================================
// test_p6p_attn & test_p6p_attn_bench: Phase P dense multi-row KV-sharing attn_split, sparse swizzled
// group-amortized attn_split, and vectorized multi-row qw4_qsa_score_p6p.
// =========================================================================================================
Qwen4KernelOpts p6p_attn_opts(bool on) {
    Qwen4KernelOpts o = m5_default_opts();
    o.p6p_attn_decode = on;
    return o;
}

void test_p6p_attn() {
    std::printf("\n[test_p6p_attn] p6p_attn_decode: 0-bit parity vs qw4_attn_split / qw4_qsa_score, rows-exact R=1..8, "
                "chunk boundaries, dense->sparse, WHT128, and DYNAMO_NO_P6P_ATTN_DECODE=1 rollback\n");
    // 0. Env rollback flag DYNAMO_NO_P6P_ATTN_DECODE=1 check.
    {
        const char* prev = std::getenv("DYNAMO_NO_P6P_ATTN_DECODE");
        const std::string saved = prev ? prev : "";
        const bool had = prev != nullptr;
        Qwen4Kernels tmp;
        setenv("DYNAMO_NO_P6P_ATTN_DECODE", "1", 1);
        REQUIRE_OK(tmp.init(*g_gpu->dev));
        const bool off_ok = !tmp.opts().p6p_attn_decode;
        unsetenv("DYNAMO_NO_P6P_ATTN_DECODE");
        REQUIRE_OK(tmp.init(*g_gpu->dev));
        const bool on_ok = tmp.opts().p6p_attn_decode;
        if (had) setenv("DYNAMO_NO_P6P_ATTN_DECODE", saved.c_str(), 1);
        report(off_ok && on_ok, "DYNAMO_NO_P6P_ATTN_DECODE=1 disables p6p_attn_decode (default on)");
    }
    // 1. QSA score 0-bit parity: p6p (true) == p6p (false, rf) == scalar qw4_qsa_score (parallel_qsa=false),
    //    R = 1..8, n_heads in {1, 2, 4}, strided q, misaligned fallback, rows-exact R=1 == R=2..8.
    {
        struct QC { uint32_t pos0, R, H, qrs, qhs; };
        const QC cases[] = {
            {0u, 1u, 4u, 0u, 128u},
            {5u, 2u, 4u, 0u, 128u},
            {9u, 3u, 4u, 512u, 128u},
            {15u, 4u, 2u, 0u, 128u},
            {3u, 5u, 4u, 512u, 128u},
            {2043u, 6u, 4u, 640u, 136u},
            {2050u, 7u, 2u, 0u, 128u},
            {0u, 8u, 4u, 0u, 128u},
            {2046u, 8u, 4u, 640u, 136u},
            {4095u, 8u, 1u, 0u, 128u},
            {16383u, 8u, 4u, 0u, 128u},
        };
        for (const QC& c : cases) {
            const uint32_t ng = (c.pos0 + c.R) / 4u;
            const uint32_t qrs = c.qrs != 0u ? c.qrs : c.H * c.qhs;
            const uint32_t ss = ng + 17u;
            Buf bp = make_buf_from(rand_bf16(size_t(ng) * kQd, -1.0f, 1.0f));
            Buf bq = make_buf_from(rand_bf16(size_t(c.R) * qrs, -1.0f, 1.0f));
            auto run_sc = [&](const Qwen4KernelOpts& o, uint32_t pos0, uint32_t rows, uint32_t r0, const Buf& out) {
                OptsGuard g(o);
                return run_frame([&](MetalCommandStream& s) {
                    QsaScoreArgs a{bq.from(uint64_t(r0) * qrs * 2u), bp.view(), out.view(), rows, pos0, c.H,
                                   qrs, c.qhs, ss};
                    return K().qsa_score(s, a);
                });
            };
            Buf s_p6p = make_buf(size_t(c.R) * ss * 4u);
            Buf s_rf = make_buf(size_t(c.R) * ss * 4u);
            Buf s_m2 = make_buf(size_t(c.R) * ss * 4u);
            fill_sentinel(s_p6p); fill_sentinel(s_rf); fill_sentinel(s_m2);
            Qwen4KernelOpts o_m2 = p6p_attn_opts(false);
            o_m2.parallel_qsa = false;
            REQUIRE_OK(run_sc(p6p_attn_opts(true), c.pos0, c.R, 0u, s_p6p));
            REQUIRE_OK(run_sc(p6p_attn_opts(false), c.pos0, c.R, 0u, s_rf));
            REQUIRE_OK(run_sc(o_m2, c.pos0, c.R, 0u, s_m2));
            size_t bad = 0;
            for (uint32_t r = 0; r < c.R; ++r) {
                const float* rp = s_p6p.as<float>() + size_t(r) * ss;
                const float* rr = s_rf.as<float>() + size_t(r) * ss;
                const float* rm = s_m2.as<float>() + size_t(r) * ss;
                bad += !same_bytes(rp, rr, size_t(ng) * 4u) || !same_bytes(rp, rm, size_t(ng) * 4u);
                Buf s1 = make_buf(size_t(ss) * 4u);
                fill_sentinel(s1);
                REQUIRE_OK(run_sc(p6p_attn_opts(true), c.pos0 + r, 1u, r, s1));
                const uint32_t cg = (c.pos0 + r + 1u) / 4u;
                bad += !same_bytes(s1.as<float>(), rp, size_t(cg) * 4u);
                for (uint32_t g = cg; g < ng; ++g) bad += !std::isinf(rp[g]) || rp[g] > 0.0f;
            }
            report(bad == 0, "qsa_score_p6p pos0=%u R=%u H=%u qrs=%u qhs=%u: == qsa_score_rf == qsa_score & R=1==R (0-bit, %zu diffs)",
                   c.pos0, c.R, c.H, qrs, c.qhs, bad);
        }
        // Misaligned q view fallback (2B offset) -> still 0-bit identical to qw4_qsa_score.
        {
            const uint32_t pos0 = 2051u, R = 5u, H = 4u, ng = (pos0 + R) / 4u;
            Buf bp = make_buf_from(rand_bf16(size_t(ng) * kQd, -1.0f, 1.0f));
            Buf bq = make_buf_from(rand_bf16(size_t(R) * H * kQd + 4u, -1.0f, 1.0f));
            Buf s_p6p = make_buf(size_t(R) * ng * 4u), s_m2 = make_buf(size_t(R) * ng * 4u);
            auto enc = [&](const Qwen4KernelOpts& o, const Buf& out) {
                OptsGuard g(o);
                return run_frame([&](MetalCommandStream& s) {
                    QsaScoreArgs a{bq.from(2u), bp.view(), out.view(), R, pos0, H, 0u, kQd, ng};
                    return K().qsa_score(s, a);
                });
            };
            Qwen4KernelOpts o_m2 = p6p_attn_opts(false);
            o_m2.parallel_qsa = false;
            REQUIRE_OK(enc(p6p_attn_opts(true), s_p6p));
            REQUIRE_OK(enc(o_m2, s_m2));
            report(same_bytes(s_p6p.as<float>(), s_m2.as<float>(), size_t(R) * ng * 4u),
                   "qsa_score misaligned q (2B offset) fallback == qw4_qsa_score (0-bit)");
        }
    }

    // 2. Dense qw4_attn_split_mr_p6p (BR=2) & Sparse qw4_attn_split_swz_p6p:
    //    0-bit == qw4_attn_split at identical max_splits, R=1 == R=2..8 across chunk boundaries,
    //    ragged tails, page_tokens in {4, 13, 16, 64, 256}, dense->sparse boundary 2048..2052, 4096, 16384.
    {
        struct AC { uint32_t pos0, R, pt; bool sparse; };
        const AC cases[] = {
            {0u, 8u, 64u, false},
            {57u, 5u, 16u, false},
            {1020u, 8u, 64u, false},   // straddles chunk boundary at max_splits=16 (1024 vs 1025)
            {2044u, 8u, 64u, false},   // straddles chunk boundary at max_splits=32 (2048 vs 2049) & dense->sparse
            {2048u, 5u, 4u, false},    // dense->sparse boundary, small pt=4
            {2050u, 8u, 256u, false},
            {2051u, 8u, 64u, true},    // sparse entry, ragged tail
            {2052u, 7u, 16u, true},
            {4092u, 8u, 64u, false},   // straddles chunk boundary at max_splits=64 (4096 vs 4097)
            {4096u, 8u, 13u, true},    // non-multiple-of-4 page_tokens (pt=13) sparse
            {4096u, 8u, 256u, true},   // sparse 4K
            {16384u, 8u, 256u, true},  // sparse 16K
            {16384u, 5u, 64u, false},  // dense 16K
        };
        const MetalPipeline p_split = p6o_pipe("qw4_attn_split");
        const MetalPipeline p_merge = p6o_pipe("qw4_attn_merge");
        const MetalPipeline p_mr = p6o_pipe("qw4_attn_split_mr_p6p");
        const MetalPipeline p_swz = p6o_pipe("qw4_attn_split_swz_p6p");
        const uint32_t HD = 16u * 256u;

        for (const AC& c : cases) {
            KvFixture f = make_kv_fast(c.pos0 + c.R);
            if (f.PT != c.pt) {
                f.PT = c.pt;
                f.npages = (f.npos + f.PT - 1u) / f.PT;
                f.page_table.resize(f.npages);
                std::iota(f.page_table.begin(), f.page_table.end(), 0);
                std::shuffle(f.page_table.begin(), f.page_table.end(), g_rng);
                const size_t page_elems = size_t(f.PT) * f.Hk * f.Dh;
                f.kpool = make_buf(f.npages * page_elems * 2u);
                f.vpool = make_buf(f.npages * page_elems * 2u);
                f.pt = make_buf_from(f.page_table);
                kv_host_write(f, f.npos, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            }
            const uint32_t qgs = f.H * 2u * f.Dh;
            auto qg = rand_bf16(size_t(c.R) * qgs, -1.0f, 1.0f);
            for (size_t i = 0; i < qg.size(); ++i)
                if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f);
            Buf bqg = make_buf_from(qg);
            Buf sel = make_buf(size_t(c.R) * kQsaBudgetGroups * 4u), cnt = make_buf(c.R * 4u);
            for (uint32_t r = 0; r < c.R; ++r) {
                if (c.sparse) {
                    const uint32_t cg = (c.pos0 + r + 1u) / 4u;
                    auto s = rand_sel(cg, 512u);
                    std::memcpy(sel.as<int>() + size_t(r) * 512u, s.data(), 512u * 4u);
                    cnt.as<uint32_t>()[r] = 512u;
                }
            }

            // 2a. Production attn_decode + attn_decode_wht128: p6p on (R=1..R == R-row) == p6p off (0-bit).
            Buf o_on = make_buf(size_t(c.R) * HD * 2u), o_off = make_buf(size_t(c.R) * HD * 2u);
            Buf xrot_on = make_buf(size_t(c.R) * HD * 4u), xrot_off = make_buf(size_t(c.R) * HD * 4u);
            for (bool p6p_on : {true, false}) {
                OptsGuard g(p6p_attn_opts(p6p_on));
                Buf& o_multi = p6p_on ? o_on : o_off;
                Buf& xr = p6p_on ? xrot_on : xrot_off;
                fill_sentinel(o_multi);
                fill_sentinel(xr);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    AttnArgs a = attn_args(f, bqg, o_multi, c.pos0, c.R, 0u, f.kpool.view(), f.vpool.view());
                    a.sparse = c.sparse; a.sel = sel.view(); a.sel_count = cnt.view();
                    AttnWhtArgs aw{xr.view(), {}, HD, 2u, 0xCAFEBABE12345678ull};
                    return K().attn_decode_wht128(s, a, aw);
                }));
                size_t bad = 0;
                for (uint32_t r = 0; r < c.R; ++r) {
                    Buf o1 = make_buf(size_t(HD) * 2u), xr1 = make_buf(size_t(HD) * 4u);
                    Buf s1 = make_buf(kQsaBudgetGroups * 4u), c1 = make_buf(4u);
                    if (c.sparse) {
                        std::memcpy(s1.as<int>(), sel.as<int>() + size_t(r) * 512u, 512u * 4u);
                        c1.as<uint32_t>()[0] = cnt.as<uint32_t>()[r];
                    }
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        AttnArgs a = attn_args(f, bqg, o1, c.pos0 + r, 1u, r, f.kpool.view(), f.vpool.view());
                        a.sparse = c.sparse; a.sel = s1.view(); a.sel_count = c1.view();
                        AttnWhtArgs aw{xr1.view(), {}, HD, 2u, 0xCAFEBABE12345678ull};
                        return K().attn_decode_wht128(s, a, aw);
                    }));
                    bad += !same_bytes(o1.as<uint16_t>(), o_multi.as<uint16_t>() + size_t(r) * HD, size_t(HD) * 2u);
                    bad += !same_bytes(xr1.as<float>(), xr.as<float>() + size_t(r) * HD, size_t(HD) * 4u);
                }
                report(bad == 0 && count_sentinel_u16(o_multi.as<uint16_t>(), size_t(c.R) * HD) == 0,
                       "attn_decode_wht128 %s pos0=%u R=%u pt=%u p6p=%d: R=1==R (0-bit, %zu diffs)",
                       c.sparse ? "sparse" : "dense", c.pos0, c.R, c.pt, p6p_on ? 1 : 0, bad);
            }
            report(same_bytes(o_on.as<uint16_t>(), o_off.as<uint16_t>(), size_t(c.R) * HD * 2u) &&
                       same_bytes(xrot_on.as<float>(), xrot_off.as<float>(), size_t(c.R) * HD * 4u),
                   "attn_decode_wht128 %s pos0=%u R=%u pt=%u: p6p on == p6p off (0-bit)",
                   c.sparse ? "sparse" : "dense", c.pos0, c.R, c.pt);
            {
                Buf o_on_plain = make_buf(size_t(c.R) * HD * 2u), o_off_plain = make_buf(size_t(c.R) * HD * 2u);
                for (int mode = 0; mode < 2; ++mode) {
                    OptsGuard g(p6p_attn_opts(mode == 0));
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        AttnArgs a = attn_args(f, bqg, mode == 0 ? o_on_plain : o_off_plain, c.pos0, c.R, 0u,
                                               f.kpool.view(), f.vpool.view());
                        a.sparse = c.sparse; a.sel = sel.view(); a.sel_count = cnt.view();
                        return K().attn_decode(s, a);
                    }));
                }
                report(same_bytes(o_on_plain.as<uint16_t>(), o_off_plain.as<uint16_t>(), size_t(c.R) * HD * 2u),
                       "attn_decode %s pos0=%u R=%u pt=%u: p6p on == p6p off (0-bit)",
                       c.sparse ? "sparse" : "dense", c.pos0, c.R, c.pt);
            }

            // 2b. Direct kernel equivalence: qw4_attn_split_swz_p6p == qw4_attn_split (0-bit) at max_splits=16,64
            //     and qw4_attn_split_mr_p6p == qw4_attn_split (0-bit) when dense & chunk(pos0)==chunk(pos0+R-1).
            Buf po = make_buf(size_t(c.R) * f.H * 64u * f.Dh * 4u);
            Buf pml = make_buf(size_t(c.R) * f.H * 64u * 8u);
            auto run_direct = [&](const MetalPipeline& split_pipe, uint32_t gx, uint32_t gy, uint32_t gz,
                                  uint32_t ms, const Buf& out) {
                Qw4AttnSplitParams p{};
                p.rows = c.R; p.pos0 = c.pos0; p.heads = f.H; p.hk = f.Hk; p.head_dim = f.Dh;
                p.page_tokens = f.PT; p.q_row_stride = qgs; p.q_head_stride = 2u * f.Dh;
                p.g_row_stride = qgs; p.g_head_stride = 2u * f.Dh; p.o_row_stride = HD; p.o_head_stride = f.Dh;
                p.sparse = c.sparse ? 1u : 0u; p.sel_stride = kQsaBudgetGroups;
                p.scale = 1.0f / std::sqrt(float(f.Dh));
                p.batched = 0u; p.max_splits = ms; p.min_chunk = kAttnMinChunk;
                return run_frame([&](MetalCommandStream& s) {
                    const BufferView sb[9] = {bqg.view(), f.kpool.view(), f.vpool.view(), f.pt.view(),
                                              c.sparse ? sel.view() : BufferView{},
                                              c.sparse ? cnt.view() : BufferView{},
                                              BufferView{}, po.view(), pml.view()};
                    s.dispatch_threadgroups(split_pipe, gx, gy, gz, 256u, 1u, 1u, sb, 9u, &p, sizeof(p));
                    bar(s);
                    const BufferView mb[6] = {bqg.from(uint64_t(f.Dh) * 2u), c.sparse ? cnt.view() : BufferView{},
                                              BufferView{}, po.view(), pml.view(), out.view()};
                    s.dispatch_threadgroups(p_merge, f.H, c.R, 1u, 256u, 1u, 1u, mb, 6u, &p, sizeof(p));
                    return Status::Ok();
                });
            };
            for (uint32_t ms : {16u, 64u}) {
                Buf o_ref = make_buf(size_t(c.R) * HD * 2u), o_swz = make_buf(size_t(c.R) * HD * 2u);
                REQUIRE_OK(run_direct(p_split, f.Hk, ms, c.R, ms, o_ref));
                REQUIRE_OK(run_direct(p_swz, c.R, f.Hk, ms, ms, o_swz));
                bool ok = same_bytes(o_ref.as<uint16_t>(), o_swz.as<uint16_t>(), size_t(c.R) * HD * 2u);
                auto chunk_fn = [&](uint32_t nv) { return std::max(kAttnMinChunk, (nv + ms - 1u) / ms); };
                if (!c.sparse && chunk_fn(c.pos0 + 1u) == chunk_fn(c.pos0 + c.R)) {
                    Buf o_mr = make_buf(size_t(c.R) * HD * 2u);
                    REQUIRE_OK(run_direct(p_mr, (c.R + 1u) / 2u, f.Hk, ms, ms, o_mr));
                    ok = ok && same_bytes(o_ref.as<uint16_t>(), o_mr.as<uint16_t>(), size_t(c.R) * HD * 2u);
                }
                report(ok, "direct split equivalence pos0=%u R=%u %s pt=%u ms=%u: == qw4_attn_split (0-bit)",
                       c.pos0, c.R, c.sparse ? "sparse" : "dense", c.pt, ms);
            }
        }
    }
}

void test_p6p_attn_bench() {
    std::printf("\n[p6p_attn_bench] Phase P paired ABBA sweeps (A = cand, B = base; cycle 0 dropped)\n");
    // 1. QSA score: qw4_qsa_score_p6p_r<R> (opts on) vs qw4_qsa_score_rf (opts off) vs qw4_qsa_score (parallel_qsa=false).
    {
        for (uint32_t t : {4095u, 16383u, 32767u, 131071u}) {
            const uint32_t max_ng = (t + 8u) / 4u;
            Buf bp = make_buf(size_t(max_ng) * kQd * 2u);
            fast_bf16(bp.as<uint16_t>(), size_t(max_ng) * kQd, 1.0f);
            Buf bq = make_buf_from(rand_bf16(8u * 4u * kQd, -1.0f, 1.0f));
            Buf sc = make_buf(8u * size_t(max_ng) * 4u);
            const Qwen4KernelOpts o_on = p6p_attn_opts(true), o_off = p6p_attn_opts(false);
            Qwen4KernelOpts o_m2 = o_off;
            o_m2.parallel_qsa = false;
            for (uint32_t R : {1u, 5u, 8u}) {
                const uint32_t ng = (t + R) / 4u;
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "P6P qsa_score t=%u R=%u p6p vs rf", t, R);
                abba_opts(lbl, double(ng) * kQd * 2.0, 20, o_off, o_on, [&](MetalCommandStream& s) {
                    QsaScoreArgs a{bq.view(), bp.view(), sc.view(), R, t, 4u, 0u, kQd, ng};
                    return K().qsa_score(s, a);
                });
                std::snprintf(lbl, sizeof lbl, "P6P qsa_score t=%u R=%u p6p vs m2", t, R);
                abba_opts(lbl, double(ng) * kQd * 2.0, 20, o_m2, o_on, [&](MetalCommandStream& s) {
                    QsaScoreArgs a{bq.view(), bp.view(), sc.view(), R, t, 4u, 0u, kQd, ng};
                    return K().qsa_score(s, a);
                });
            }
        }
    }

    // 2. Dense MR (BR=2) vs swz64 vs base64 across R = 1, 5, 7, 8 at 2K (2040), 4K (4088), 16K (16376),
    //    plus sparse swz64 vs base64 and max_splits (16 vs 32 vs 64).
    {
        const MetalPipeline p_split = p6o_pipe("qw4_attn_split");
        const MetalPipeline p_mr = p6o_pipe("qw4_attn_split_mr_p6p");
        const MetalPipeline p_swz = p6o_pipe("qw4_attn_split_swz_p6p");
        const MetalPipeline p_merge = p6o_pipe("qw4_attn_merge");

        const uint32_t max_pos = 16384u + 16u;
        KvFixture f = make_kv_fast(max_pos);
        const uint32_t qgs = f.H * 2u * f.Dh, HD = f.H * f.Dh;
        Buf bqg = make_buf_from(rand_bf16(size_t(8u) * qgs, -1.0f, 1.0f));
        Buf out = make_buf(size_t(8u) * HD * 2u);
        Buf po = make_buf(size_t(8u) * f.H * 64u * f.Dh * 4u);
        Buf pml = make_buf(size_t(8u) * f.H * 64u * 8u);
        Buf sel = make_buf(size_t(8u) * kQsaBudgetGroups * 4u), cnt = make_buf(8u * 4u);

        auto enc_split_merge = [&](MetalCommandStream& s, const MetalPipeline& pipe, uint32_t gx, uint32_t gy,
                                   uint32_t gz, uint32_t pos0, uint32_t R, uint32_t ms, bool sparse) {
            Qw4AttnSplitParams p{};
            p.rows = R; p.pos0 = pos0; p.heads = f.H; p.hk = f.Hk; p.head_dim = f.Dh;
            p.page_tokens = f.PT; p.q_row_stride = qgs; p.q_head_stride = 2u * f.Dh;
            p.g_row_stride = qgs; p.g_head_stride = 2u * f.Dh; p.o_row_stride = HD; p.o_head_stride = f.Dh;
            p.sparse = sparse ? 1u : 0u; p.sel_stride = kQsaBudgetGroups;
            p.scale = 1.0f / std::sqrt(float(f.Dh));
            p.batched = 0u; p.max_splits = ms; p.min_chunk = kAttnMinChunk;
            const BufferView sb[9] = {bqg.view(), f.kpool.view(), f.vpool.view(), f.pt.view(),
                                      sparse ? sel.view() : BufferView{}, sparse ? cnt.view() : BufferView{},
                                      BufferView{}, po.view(), pml.view()};
            s.dispatch_threadgroups(pipe, gx, gy, gz, 256u, 1u, 1u, sb, 9u, &p, sizeof(p));
            bar(s);
            const BufferView mb[6] = {bqg.from(uint64_t(f.Dh) * 2u), sparse ? cnt.view() : BufferView{},
                                      BufferView{}, po.view(), pml.view(), out.view()};
            s.dispatch_threadgroups(p_merge, f.H, R, 1u, 256u, 1u, 1u, mb, 6u, &p, sizeof(p));
            return Status::Ok();
        };

        // 2a. Dense: R = 1, 5, 7, 8 across 2K, 4K, 16K.
        for (uint32_t pos0 : {2040u, 4088u, 16376u}) {
            const double bytes = double(pos0 + 1u) * f.Hk * f.Dh * 4.0;
            for (uint32_t R : {1u, 5u, 7u, 8u}) {
                char lbl[96];
                if (R == 1u) {
                    std::snprintf(lbl, sizeof lbl, "P6P dense pos0=%u R=1 swz64 vs base64", pos0);
                    abba_pair(lbl, bytes, 10,
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_split, f.Hk, 64u, 1u, pos0, 1u, 64u, false);
                              },
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_swz, 1u, f.Hk, 64u, pos0, 1u, 64u, false);
                              });
                } else {
                    std::snprintf(lbl, sizeof lbl, "P6P dense pos0=%u R=%u mr vs base64", pos0, R);
                    abba_pair(lbl, bytes, 10,
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_split, f.Hk, 64u, R, pos0, R, 64u, false);
                              },
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_mr, (R + 1u) / 2u, f.Hk, 64u, pos0, R, 64u, false);
                              });
                }
            }
        }

        // 2b. Sparse: R = 1, 5, 7, 8 across 2K (2052), 4K (4088), 16K (16376) + max_splits 16 vs 32 vs 64.
        for (uint32_t pos0 : {2052u, 4088u, 16376u}) {
            for (uint32_t r = 0; r < 8u; ++r) {
                auto sv = rand_sel((pos0 + r + 1u) / 4u, 512u);
                std::memcpy(sel.as<int>() + size_t(r) * 512u, sv.data(), 512u * 4u);
                cnt.as<uint32_t>()[r] = 512u;
            }
            const double bytes = double(2051u) * f.Hk * f.Dh * 4.0;
            for (uint32_t R : {1u, 5u, 7u, 8u}) {
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "P6P sparse pos0=%u R=%u swz64 vs base64", pos0, R);
                abba_pair(lbl, bytes, 10,
                          [&](MetalCommandStream& s) {
                              return enc_split_merge(s, p_split, f.Hk, 64u, R, pos0, R, 64u, true);
                          },
                          [&](MetalCommandStream& s) {
                              return enc_split_merge(s, p_swz, R, f.Hk, 64u, pos0, R, 64u, true);
                          });
                if (R == 1u || R == 5u || R == 8u) {
                    std::snprintf(lbl, sizeof lbl, "P6P sparse pos0=%u R=%u swz32 vs swz16", pos0, R);
                    abba_pair(lbl, bytes, 10,
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_swz, R, f.Hk, 16u, pos0, R, 16u, true);
                              },
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_swz, R, f.Hk, 32u, pos0, R, 32u, true);
                              });
                    std::snprintf(lbl, sizeof lbl, "P6P sparse pos0=%u R=%u swz64 vs swz16", pos0, R);
                    abba_pair(lbl, bytes, 10,
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_swz, R, f.Hk, 16u, pos0, R, 16u, true);
                              },
                              [&](MetalCommandStream& s) {
                                  return enc_split_merge(s, p_swz, R, f.Hk, 64u, pos0, R, 64u, true);
                              });
                }
            }
        }
    }
}

// =========================================================================================================
// P6T (Phase T, p6t-verify-r16):
//   test_p6t_gdn_tree       : qw4_gdn_conv_recurrent_tree_p6t (Qwen4Kernels::gdn_conv_recurrent_tree) G0 — 0-bit vs the
//                             graph's 4-dispatch tree chain (gdn_conv_tree + qw4_nd16_copy_strided mixed -> tape +
//                             gdn_gates | barrier | gdn_recurrent_tree) over out / state_out / every tape byte, for
//                             arbitrary DFS trees R = 1..16 (random, linear, star, 7-branch-point full binary, deep chains,
//                             any trunk_leaf incl. internal nodes), tape on / off, 35B + reduced head geometries, strided
//                             mixed / a / b, gate edge cases; path property (tree node u == linear fused run of root -> u);
//                             linear R <= 8 == Phase I gdn_conv_recurrent_gates (out + state); wrapper validation.
//   test_p6t_gdn_tree_bench : paired ABBA, 30 GDN layers / frame at 35B geometry (Hk 16, Hv 32), tape on:
//                             base = the 4-dispatch chain (+ barrier) vs cand = the fused kernel.
//   test_p6t_dq_moe_r16     : DynamoQ stream MoE at R = 12 / 16 (P = 96 / 128): qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8} == p6m
//                             BR = 1 (production R >= 2 down_combine) byte-for-byte (out + HcWrite) for I = 512 (register
//                             fast path) / 256 (generic), every shared / HC / HF_BITWISE flag, rows-exact (R = 16 row t ==
//                             R = 1); qw4_dq_moe_gu_p6p_i4 (nsg 1 / 2 / 4) == gu_nowht_q1_i4 (h) and + wht128 (h~),
//                             rows-exact. Invalid (-1 / >= E) ids, in-row / cross-row duplicates, an all-unrouted row.
// =========================================================================================================
namespace {

struct P6tCopyParams {  // == Qw4Nd16CopyParams (qw4_nd16_copy_strided)
    uint32_t rows, cols, src_stride, dst_stride;
};

// Random DFS-preorder parent array: node i hangs off a uniformly chosen node of the root -> (i - 1) path, biased by
// `chain_bias` (0..100 %) towards i - 1 itself.
std::array<int8_t, kMaxTreeRows> p6t_random_tree(std::mt19937& rng, uint32_t R, uint32_t chain_bias) {
    std::array<int8_t, kMaxTreeRows> par{};
    par.fill(int8_t(-1));
    std::vector<uint32_t> path = {0u};
    for (uint32_t i = 1; i < R; ++i) {
        uint32_t p = path.back();
        if (rng() % 100u >= chain_bias) p = path[rng() % path.size()];
        while (path.back() != p) path.pop_back();
        par[i] = static_cast<int8_t>(p);
        path.push_back(i);
    }
    return par;
}

uint32_t p6t_branch_points(const std::array<int8_t, kMaxTreeRows>& par, uint32_t R) {
    uint32_t nk[kMaxTreeRows] = {}, bp = 0;
    for (uint32_t i = 1; i < R; ++i) ++nk[uint32_t(par[i])];
    for (uint32_t u = 0; u < R; ++u) bp += nk[u] > 1u ? 1u : 0u;
    return bp;
}

struct P6tGdnFix {
    uint32_t Hk = 0, Hv = 0, C = 0, xs = 0, as = 0, bs = 0, trb = 0, tmo = 0;
    uint64_t sbytes = 0;
    Buf mixed, csin, cw, a, b, a_log, dt_bias, sin0;
    Buf conv_out, beta, g;                           // reference scratch
    Buf out_r, sout_r, tape_r, out_c, sout_c, tape_c;
};

P6tGdnFix p6t_make_fix(uint32_t Hk, uint32_t Hv, uint32_t pad, uint32_t seed) {
    P6tGdnFix f;
    f.Hk = Hk; f.Hv = Hv;
    f.C = 2u * Hk * 128u + Hv * 128u;
    f.xs = f.C + pad; f.as = Hv + (pad ? 4u : 0u); f.bs = Hv + (pad ? 8u : 0u);
    f.trb = gdn_tape_row_bytes(Hk, Hv); f.tmo = gdn_tape_mixed_off(Hk, Hv);
    f.sbytes = uint64_t(Hv) * 128u * 128u * 4u;
    const uint32_t RM = kMaxTreeRows;
    f.mixed = make_buf(uint64_t(RM) * f.xs * 2u);
    f.csin = make_buf(uint64_t(3) * f.C * 2u);
    f.cw = make_buf(uint64_t(f.C) * 8u);
    f.a = make_buf(uint64_t(RM) * f.as * 2u);
    f.b = make_buf(uint64_t(RM) * f.bs * 2u);
    f.a_log = make_buf(uint64_t(Hv) * 2u);
    f.dt_bias = make_buf(uint64_t(Hv) * 2u);
    f.sin0 = make_buf(f.sbytes);
    f.conv_out = make_buf(uint64_t(RM) * f.C * 2u);
    f.beta = make_buf(uint64_t(RM) * Hv * 4u);
    f.g = make_buf(uint64_t(RM) * Hv * 4u);
    f.out_r = make_buf(uint64_t(RM) * Hv * 128u * 2u);
    f.out_c = make_buf(uint64_t(RM) * Hv * 128u * 2u);
    f.sout_r = make_buf(f.sbytes);
    f.sout_c = make_buf(f.sbytes);
    f.tape_r = make_buf(uint64_t(RM) * f.trb);
    f.tape_c = make_buf(uint64_t(RM) * f.trb);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.2f, 1.2f);
    for (uint64_t i = 0; i < uint64_t(RM) * f.xs; ++i) f.mixed.as<uint16_t>()[i] = f2bf(d(rng));
    for (uint64_t i = 0; i < uint64_t(3) * f.C; ++i) f.csin.as<uint16_t>()[i] = f2bf(d(rng));
    for (uint64_t i = 0; i < uint64_t(f.C) * 4u; ++i) f.cw.as<uint16_t>()[i] = f2bf(0.5f * d(rng));
    for (uint64_t i = 0; i < uint64_t(RM) * f.as; ++i) f.a.as<uint16_t>()[i] = f2bf(2.0f * d(rng));
    for (uint64_t i = 0; i < uint64_t(RM) * f.bs; ++i) f.b.as<uint16_t>()[i] = f2bf(1.5f * d(rng));
    for (uint32_t i = 0; i < Hv; ++i) {
        f.a_log.as<uint16_t>()[i] = f2bf(0.4f * d(rng));
        f.dt_bias.as<uint16_t>()[i] = f2bf(0.6f * d(rng));
    }
    for (uint64_t i = 0; i < f.sbytes / 4u; ++i) f.sin0.as<float>()[i] = 0.05f * d(rng);
    // Edge cases: -0, BF16 subnormals, large +/- values in q / k / v channels and the ring; softplus u > 20 branch.
    const uint16_t edge[6] = {0x8000u, 0x0001u, 0x8001u, 0x0080u, f2bf(-18.5f), f2bf(25.0f)};
    for (uint32_t e = 0; e < 6u; ++e) {
        f.mixed.as<uint16_t>()[e] = edge[e];
        f.mixed.as<uint16_t>()[f.xs + Hk * 128u + e] = edge[(e + 1u) % 6u];
        f.mixed.as<uint16_t>()[2u * f.xs + 2u * Hk * 128u + e] = edge[(e + 2u) % 6u];
        f.csin.as<uint16_t>()[e] = edge[(e + 3u) % 6u];
        f.csin.as<uint16_t>()[f.C + Hk * 128u + e] = edge[(e + 4u) % 6u];
        f.csin.as<uint16_t>()[2u * f.C + 2u * Hk * 128u + e] = edge[(e + 5u) % 6u];
    }
    f.a.as<uint16_t>()[0] = f2bf(-50.0f);
    f.a.as<uint16_t>()[f.as] = f2bf(24.0f);
    return f;
}

// Graph-identical 4-dispatch reference (qwen4_graph.cpp tree verify GDN branch): conv_tree | strided mixed -> tape |
// gates, barrier, recurrent_tree. `outs` selects (out, state_out, tape).
Status p6t_enc_ref(MetalCommandStream& s, const P6tGdnFix& f, uint32_t R, const std::array<int8_t, kMaxTreeRows>& par,
                   uint32_t trunk, bool wt, const BufferView& out, const BufferView& sout, const BufferView& tape,
                   const BufferView& mixed, const BufferView& a, const BufferView& b, const BufferView& sin,
                   const BufferView& csin) {
    Qwen4Kernels::GdnConvTreeArgs ca{};
    ca.mixed = mixed; ca.state_in = csin; ca.w = f.cw.view(); ca.y = f.conv_out.view();
    ca.rows = R; ca.channels = f.C; ca.x_stride = f.xs; ca.parent = par;
    TRY_ST(K().gdn_conv_tree(s, ca));
    if (wt) {
        const P6tCopyParams cp{R, f.C, f.xs, f.trb / 2u};
        const BufferView bufs[2] = {mixed, tape.slice(f.tmo, tape.size - f.tmo)};
        s.dispatch_threadgroups(p6o_pipe("qw4_nd16_copy_strided"), (f.C + 255u) / 256u, R, 1u, 256u, 1u, 1u, bufs, 2u,
                                &cp, sizeof cp);
    }
    GdnGatesArgs gg{};
    gg.a = a; gg.b = b; gg.a_log = f.a_log.view(); gg.dt_bias = f.dt_bias.view();
    gg.beta = f.beta.view(); gg.g = f.g.view(); gg.rows = R; gg.hv = f.Hv; gg.a_stride = f.as; gg.b_stride = f.bs;
    TRY_ST(K().gdn_gates(s, gg));
    bar(s);
    Qwen4Kernels::GdnRecurrentTreeArgs ra{};
    ra.qkv = f.conv_out.view(); ra.beta = f.beta.view(); ra.g = f.g.view(); ra.state_in = sin; ra.out = out;
    ra.state_out = sout; ra.tape = tape; ra.rows = R; ra.hv = f.Hv; ra.hk = f.Hk; ra.tape_row_bytes = f.trb;
    ra.trunk_leaf = trunk; ra.write_tape = wt; ra.parent = par;
    return K().gdn_recurrent_tree(s, ra);
}

// Prologue-only reference (3 dispatches, no barrier between them in the graph): conv_tree | strided copy | gates.
Status p6t_enc_prologue_ref(MetalCommandStream& s, const P6tGdnFix& f, uint32_t R,
                            const std::array<int8_t, kMaxTreeRows>& par, bool wt, const BufferView& y,
                            const BufferView& beta, const BufferView& g, const BufferView& tape, const BufferView& mixed,
                            const BufferView& a, const BufferView& b, const BufferView& csin) {
    Qwen4Kernels::GdnConvTreeArgs ca{};
    ca.mixed = mixed; ca.state_in = csin; ca.w = f.cw.view(); ca.y = y;
    ca.rows = R; ca.channels = f.C; ca.x_stride = f.xs; ca.parent = par;
    TRY_ST(K().gdn_conv_tree(s, ca));
    if (wt) {
        const P6tCopyParams cp{R, f.C, f.xs, f.trb / 2u};
        const BufferView bufs[2] = {mixed, tape.slice(f.tmo, tape.size - f.tmo)};
        s.dispatch_threadgroups(p6o_pipe("qw4_nd16_copy_strided"), (f.C + 255u) / 256u, R, 1u, 256u, 1u, 1u, bufs, 2u,
                                &cp, sizeof cp);
    }
    GdnGatesArgs gg{};
    gg.a = a; gg.b = b; gg.a_log = f.a_log.view(); gg.dt_bias = f.dt_bias.view();
    gg.beta = beta; gg.g = g; gg.rows = R; gg.hv = f.Hv; gg.a_stride = f.as; gg.b_stride = f.bs;
    return K().gdn_gates(s, gg);
}

Qwen4Kernels::GdnConvGatesTreeArgs p6t_prologue_args(const P6tGdnFix& f, uint32_t R,
                                                     const std::array<int8_t, kMaxTreeRows>& par, bool wt,
                                                     const BufferView& y, const BufferView& beta, const BufferView& g,
                                                     const BufferView& tape, const BufferView& mixed,
                                                     const BufferView& a, const BufferView& b, const BufferView& csin) {
    Qwen4Kernels::GdnConvGatesTreeArgs c{};
    c.mixed = mixed; c.conv_state_in = csin; c.conv_w = f.cw.view(); c.y = y; c.a = a; c.b = b;
    c.a_log = f.a_log.view(); c.dt_bias = f.dt_bias.view(); c.beta = beta; c.g = g; c.tape = tape;
    c.rows = R; c.channels = f.C; c.hv = f.Hv; c.x_stride = f.xs; c.a_stride = f.as; c.b_stride = f.bs;
    c.tape_row_bytes = f.trb; c.tape_mixed_off = f.tmo; c.write_tape = wt; c.parent = par;
    return c;
}

// 2-dispatch split chain: qw4_gdn_conv_gates_tree_p6t | barrier | gdn_recurrent_tree (scratch y / beta / g from f).
Status p6t_enc_split(MetalCommandStream& s, const P6tGdnFix& f, uint32_t R,
                     const std::array<int8_t, kMaxTreeRows>& par, uint32_t trunk, bool wt, const BufferView& out,
                     const BufferView& sout, const BufferView& tape, const BufferView& mixed, const BufferView& a,
                     const BufferView& b, const BufferView& sin, const BufferView& csin) {
    TRY_ST(K().gdn_conv_gates_tree(s, p6t_prologue_args(f, R, par, wt, f.conv_out.view(), f.beta.view(), f.g.view(),
                                                        tape, mixed, a, b, csin)));
    bar(s);
    Qwen4Kernels::GdnRecurrentTreeArgs ra{};
    ra.qkv = f.conv_out.view(); ra.beta = f.beta.view(); ra.g = f.g.view(); ra.state_in = sin; ra.out = out;
    ra.state_out = sout; ra.tape = tape; ra.rows = R; ra.hv = f.Hv; ra.hk = f.Hk; ra.tape_row_bytes = f.trb;
    ra.trunk_leaf = trunk; ra.write_tape = wt; ra.parent = par;
    return K().gdn_recurrent_tree(s, ra);
}

Qwen4Kernels::GdnConvRecurrentTreeArgs p6t_cand_args(const P6tGdnFix& f, uint32_t R,
                                                     const std::array<int8_t, kMaxTreeRows>& par, uint32_t trunk,
                                                     bool wt, const BufferView& out, const BufferView& sout,
                                                     const BufferView& tape, const BufferView& mixed,
                                                     const BufferView& a, const BufferView& b, const BufferView& sin,
                                                     const BufferView& csin) {
    Qwen4Kernels::GdnConvRecurrentTreeArgs c{};
    c.mixed = mixed; c.conv_state_in = csin; c.conv_w = f.cw.view(); c.a = a; c.b = b;
    c.a_log = f.a_log.view(); c.dt_bias = f.dt_bias.view(); c.state_in = sin; c.state_out = sout; c.out = out;
    c.tape = tape; c.rows = R; c.hv = f.Hv; c.hk = f.Hk; c.x_stride = f.xs; c.a_stride = f.as; c.b_stride = f.bs;
    c.tape_row_bytes = f.trb; c.tape_mixed_off = f.tmo; c.trunk_leaf = trunk; c.write_tape = wt; c.parent = par;
    return c;
}

// One (tree, trunk, tape) case: reference vs fused, sentinel-filled outputs, byte compare. Returns pass.
bool p6t_gdn_case(const P6tGdnFix& f, uint32_t R, const std::array<int8_t, kMaxTreeRows>& par, uint32_t trunk,
                  bool wt) {
    for (const Buf* bf : {&f.out_r, &f.out_c, &f.sout_r, &f.sout_c, &f.tape_r, &f.tape_c}) fill_sentinel(*bf);
    const Status s1 = run_frame([&](MetalCommandStream& s) {
        return p6t_enc_ref(s, f, R, par, trunk, wt, f.out_r.view(), f.sout_r.view(), f.tape_r.view(), f.mixed.view(),
                           f.a.view(), f.b.view(), f.sin0.view(), f.csin.view());
    });
    const Status s2 = run_frame([&](MetalCommandStream& s) {
        return K().gdn_conv_recurrent_tree(s, p6t_cand_args(f, R, par, trunk, wt, f.out_c.view(), f.sout_c.view(),
                                                            f.tape_c.view(), f.mixed.view(), f.a.view(), f.b.view(),
                                                            f.sin0.view(), f.csin.view()));
    });
    if (!s1.ok() || !s2.ok()) {
        std::printf("    p6t case error: %s | %s\n", s1.message.c_str(), s2.message.c_str());
        return false;
    }
    const uint64_t ob = uint64_t(R) * f.Hv * 128u * 2u;
    const bool ok_out = same_bytes(f.out_r.as<uint8_t>(), f.out_c.as<uint8_t>(), ob) &&
                        count_sentinel_u16(f.out_c.as<uint16_t>(), ob / 2u) == 0;
    const bool ok_st = same_bytes(f.sout_r.as<uint8_t>(), f.sout_c.as<uint8_t>(), f.sbytes) &&
                       count_sentinel_u32(f.sout_c.as<uint32_t>(), f.sbytes / 4u) == 0;
    const bool ok_tp = wt ? same_bytes(f.tape_r.as<uint8_t>(), f.tape_c.as<uint8_t>(), uint64_t(R) * f.trb)
                          : count_sentinel_u32(f.tape_c.as<uint32_t>(), f.tape_c.bytes() / 4u) == f.tape_c.bytes() / 4u;
    if (!(ok_out && ok_st && ok_tp)) {
        std::printf("    p6t mismatch Hk=%u Hv=%u R=%u trunk=%u tape=%d: out=%d state=%d tape=%d | parents", f.Hk, f.Hv,
                    R, trunk, int(wt), ok_out, ok_st, ok_tp);
        for (uint32_t i = 0; i < R; ++i) std::printf(" %d", int(par[i]));
        std::printf("\n");
    }
    return ok_out && ok_st && ok_tp;
}

} // namespace

void test_p6t_gdn_tree() {
    std::printf("\n[test_p6t_gdn_tree] qw4_gdn_conv_recurrent_tree_p6t == gdn_conv_tree + copy + gdn_gates + "
                "gdn_recurrent_tree (0-bit), R = 1..16 DFS trees\n");
    if (!K().tree16_ready()) REQUIRE_OK(K().init_tree16(*g_gpu->dev));
    report(K().gdn_conv_recurrent_tree_ready() == K().opts().p6t_gdn_tree_fuse,
           "qw4_gdn_conv_recurrent_tree_p6t resolved by init_tree16 (ready=%d, p6t_gdn_tree_fuse=%d)",
           int(K().gdn_conv_recurrent_tree_ready()), int(K().opts().p6t_gdn_tree_fuse));
    struct Shape {
        uint32_t hk, hv, pad;
    };
    const Shape shapes[] = {{16u, 32u, 16u}, {2u, 4u, 0u}, {2u, 2u, 8u}, {1u, 4u, 4u}};
    std::mt19937 rng(0x50365447u);
    for (const Shape& sh : shapes) {
        const P6tGdnFix f = p6t_make_fix(sh.hk, sh.hv, sh.pad, 0x7000u + sh.hk * 131u + sh.hv);
        uint32_t runs = 0, pass = 0, max_bp = 0;
        auto run_case = [&](uint32_t R, const std::array<int8_t, kMaxTreeRows>& par, uint32_t trunk, bool wt) {
            ++runs;
            pass += p6t_gdn_case(f, R, par, trunk, wt) ? 1u : 0u;
            max_bp = std::max(max_bp, p6t_branch_points(par, R));
        };
        const uint32_t n_rand = sh.hv == 32u ? 3u : 6u;
        for (uint32_t R = 1; R <= kMaxTreeRows; ++R) {
            std::array<int8_t, kMaxTreeRows> lin{}, star{};
            for (uint32_t i = 0; i < kMaxTreeRows; ++i) {
                lin[i] = static_cast<int8_t>(int(i) - 1);
                star[i] = i == 0 ? int8_t(-1) : int8_t(0);
            }
            run_case(R, lin, R - 1u, true);              // the graph's linear R = 9..16 route
            run_case(R, star, R - 1u, (R & 1u) != 0u);
            for (uint32_t t = 0; t < n_rand; ++t) {
                const auto par = p6t_random_tree(rng, R, t == 0 ? 70u : (t == 1 ? 0u : 35u));
                run_case(R, par, uint32_t(rng() % R), t != 1u);  // any trunk node (leaf or internal)
            }
        }
        // 7 branch points (full binary depth 3 [+ one chain node]) and a deep chain with late branches.
        const std::array<int8_t, kMaxTreeRows> fb = {-1, 0, 1, 1, 0, 4, 4, 5, 5, 4, 0, 10, 10, 11, 11, 14};
        std::array<int8_t, kMaxTreeRows> fbp{};
        {   // DFS-preorder full binary: 0 -> {1 -> {2, 3}, ...} built from the path rule to be safe.
            const int8_t pre[15] = {-1, 0, 1, 2, 2, 1, 5, 5, 0, 8, 9, 9, 8, 12, 12};
            for (uint32_t i = 0; i < 15u; ++i) fbp[i] = pre[i];
            fbp[15] = 14;
        }
        run_case(15u, fbp, 14u, true);
        run_case(16u, fbp, 15u, true);
        run_case(16u, fbp, 3u, true);
        run_case(16u, fb, 7u, true);
        const std::array<int8_t, kMaxTreeRows> deep = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 8, 3};
        run_case(16u, deep, 13u, true);
        run_case(16u, deep, 15u, false);
        report(pass == runs && max_bp == 7u,
               "p6t gdn_conv_recurrent_tree (Hk=%u,Hv=%u,pad=%u): %u / %u cases 0-bit == 4-dispatch chain (out + "
               "state_out + R tape rows; R=1..16 linear/star/random/7-branch, max branch points %u)",
               sh.hk, sh.hv, sh.pad, pass, runs, max_bp);

        // Parallel prologue qw4_gdn_conv_gates_tree_p6t == conv_tree + copy + gates (y, beta, g, tape mixed section,
        // sentinels elsewhere untouched), and the 2-dispatch split chain == the 4-dispatch chain (out, state, tape).
        {
            const uint32_t RM = kMaxTreeRows;
            Buf yr = make_buf(uint64_t(RM) * f.C * 2u), yc = make_buf(uint64_t(RM) * f.C * 2u),
                br = make_buf(uint64_t(RM) * f.Hv * 4u), bc = make_buf(uint64_t(RM) * f.Hv * 4u),
                gr = make_buf(uint64_t(RM) * f.Hv * 4u), gc = make_buf(uint64_t(RM) * f.Hv * 4u),
                tr = make_buf(uint64_t(RM) * f.trb), tc = make_buf(uint64_t(RM) * f.trb);
            uint32_t pr_runs = 0, pr_pass = 0, sp_runs = 0, sp_pass = 0;
            for (uint32_t R = 1; R <= kMaxTreeRows; ++R) {
                for (uint32_t t = 0; t < 3u; ++t) {
                    const auto par = p6t_random_tree(rng, R, t == 0 ? 100u : (t == 1 ? 0u : 40u));
                    const bool wt = t != 2u || (R & 1u) == 0u;
                    for (const Buf* bf : {&yr, &yc, &br, &bc, &gr, &gc, &tr, &tc}) fill_sentinel(*bf);
                    const Status s1 = run_frame([&](MetalCommandStream& s) {
                        return p6t_enc_prologue_ref(s, f, R, par, wt, yr.view(), br.view(), gr.view(), tr.view(),
                                                    f.mixed.view(), f.a.view(), f.b.view(), f.csin.view());
                    });
                    const Status s2 = run_frame([&](MetalCommandStream& s) {
                        return K().gdn_conv_gates_tree(
                            s, p6t_prologue_args(f, R, par, wt, yc.view(), bc.view(), gc.view(), tc.view(),
                                                 f.mixed.view(), f.a.view(), f.b.view(), f.csin.view()));
                    });
                    ++pr_runs;
                    pr_pass += (s1.ok() && s2.ok() && same_bytes(yr.as<uint8_t>(), yc.as<uint8_t>(), yr.bytes()) &&
                                same_bytes(br.as<uint8_t>(), bc.as<uint8_t>(), br.bytes()) &&
                                same_bytes(gr.as<uint8_t>(), gc.as<uint8_t>(), gr.bytes()) &&
                                same_bytes(tr.as<uint8_t>(), tc.as<uint8_t>(), tr.bytes()) &&
                                count_sentinel_u16(yc.as<uint16_t>(), size_t(R) * f.C) == 0)
                                   ? 1u
                                   : 0u;
                    // Split chain vs 4-dispatch chain.
                    const uint32_t trunk = uint32_t(rng() % R);
                    for (const Buf* bf : {&f.out_r, &f.out_c, &f.sout_r, &f.sout_c, &f.tape_r, &f.tape_c})
                        fill_sentinel(*bf);
                    const Status s3 = run_frame([&](MetalCommandStream& s) {
                        return p6t_enc_ref(s, f, R, par, trunk, wt, f.out_r.view(), f.sout_r.view(), f.tape_r.view(),
                                           f.mixed.view(), f.a.view(), f.b.view(), f.sin0.view(), f.csin.view());
                    });
                    const Status s4 = run_frame([&](MetalCommandStream& s) {
                        return p6t_enc_split(s, f, R, par, trunk, wt, f.out_c.view(), f.sout_c.view(), f.tape_c.view(),
                                             f.mixed.view(), f.a.view(), f.b.view(), f.sin0.view(), f.csin.view());
                    });
                    ++sp_runs;
                    sp_pass += (s3.ok() && s4.ok() &&
                                same_bytes(f.out_r.as<uint8_t>(), f.out_c.as<uint8_t>(), f.out_r.bytes()) &&
                                same_bytes(f.sout_r.as<uint8_t>(), f.sout_c.as<uint8_t>(), f.sbytes) &&
                                same_bytes(f.tape_r.as<uint8_t>(), f.tape_c.as<uint8_t>(), f.tape_r.bytes()))
                                   ? 1u
                                   : 0u;
                }
            }
            report(pr_pass == pr_runs && sp_pass == sp_runs,
                   "p6t gdn_conv_gates_tree (Hk=%u,Hv=%u): prologue %u / %u == conv_tree + copy + gates (y, beta, g, "
                   "tape; 0-bit) | split chain %u / %u == 4-dispatch chain (out, state, tape)",
                   sh.hk, sh.hv, pr_pass, pr_runs, sp_pass, sp_runs);
        }

        // Path property: node u's state / outputs == the fused LINEAR run over the gathered root -> u rows.
        {
            uint32_t pruns = 0, ppass = 0;
            Buf mx = make_buf(uint64_t(kMaxTreeRows) * f.xs * 2u), la = make_buf(uint64_t(kMaxTreeRows) * f.as * 2u),
                lb = make_buf(uint64_t(kMaxTreeRows) * f.bs * 2u);
            for (uint32_t t = 0; t < 8u; ++t) {
                const uint32_t R = 6u + uint32_t(rng() % 11u);
                const auto par = p6t_random_tree(rng, R, 30u);
                const uint32_t u = uint32_t(rng() % R);
                std::vector<uint32_t> path;
                for (int v = int(u); v >= 0; v = par[uint32_t(v)]) path.insert(path.begin(), uint32_t(v));
                const uint32_t L = uint32_t(path.size());
                for (uint32_t i = 0; i < L; ++i) {
                    std::memcpy(mx.as<uint8_t>() + uint64_t(i) * f.xs * 2u,
                                f.mixed.as<uint8_t>() + uint64_t(path[i]) * f.xs * 2u, uint64_t(f.xs) * 2u);
                    std::memcpy(la.as<uint8_t>() + uint64_t(i) * f.as * 2u,
                                f.a.as<uint8_t>() + uint64_t(path[i]) * f.as * 2u, uint64_t(f.as) * 2u);
                    std::memcpy(lb.as<uint8_t>() + uint64_t(i) * f.bs * 2u,
                                f.b.as<uint8_t>() + uint64_t(path[i]) * f.bs * 2u, uint64_t(f.bs) * 2u);
                }
                std::array<int8_t, kMaxTreeRows> lin{};
                for (uint32_t i = 0; i < kMaxTreeRows; ++i) lin[i] = static_cast<int8_t>(int(i) - 1);
                fill_sentinel(f.sout_r); fill_sentinel(f.sout_c);
                const Status s1 = run_frame([&](MetalCommandStream& s) {
                    return K().gdn_conv_recurrent_tree(s, p6t_cand_args(f, R, par, u, false, f.out_r.view(),
                                                                        f.sout_r.view(), f.tape_r.view(),
                                                                        f.mixed.view(), f.a.view(), f.b.view(),
                                                                        f.sin0.view(), f.csin.view()));
                });
                const Status s2 = run_frame([&](MetalCommandStream& s) {
                    return K().gdn_conv_recurrent_tree(s, p6t_cand_args(f, L, lin, L - 1u, false, f.out_c.view(),
                                                                        f.sout_c.view(), f.tape_c.view(), mx.view(),
                                                                        la.view(), lb.view(), f.sin0.view(),
                                                                        f.csin.view()));
                });
                bool ok = s1.ok() && s2.ok() && same_bytes(f.sout_r.as<uint8_t>(), f.sout_c.as<uint8_t>(), f.sbytes);
                const uint64_t rb = uint64_t(f.Hv) * 128u * 2u;
                for (uint32_t i = 0; ok && i < L; ++i) {
                    ok = same_bytes(f.out_r.as<uint8_t>() + uint64_t(path[i]) * rb, f.out_c.as<uint8_t>() + i * rb, rb);
                }
                ++pruns;
                ppass += ok ? 1u : 0u;
            }
            report(ppass == pruns,
                   "p6t gdn_conv_recurrent_tree (Hk=%u,Hv=%u): tree node u state + path outputs == linear fused run "
                   "over the gathered root -> u rows (%u / %u)", sh.hk, sh.hv, ppass, pruns);
        }

        // Linear R <= 8 vs Phase I qw4_gdn_conv_recurrent_gates (out + final state; different tape / ring contract).
        {
            uint32_t lruns = 0, lpass = 0;
            Buf csout = make_buf(uint64_t(3) * f.C * 2u);
            std::array<int8_t, kMaxTreeRows> lin{};
            for (uint32_t i = 0; i < kMaxTreeRows; ++i) lin[i] = static_cast<int8_t>(int(i) - 1);
            for (uint32_t R = 1; R <= 8u; ++R) {
                fill_sentinel(f.out_r); fill_sentinel(f.out_c); fill_sentinel(f.sout_r); fill_sentinel(f.sout_c);
                const Status s1 = run_frame([&](MetalCommandStream& s) {
                    GdnConvRecurrentGatesArgs ra{};
                    ra.mixed = f.mixed.view(); ra.conv_state_in = f.csin.view(); ra.conv_w = f.cw.view();
                    ra.conv_state_out = csout.view(); ra.a = f.a.view(); ra.b = f.b.view(); ra.a_log = f.a_log.view();
                    ra.dt_bias = f.dt_bias.view(); ra.state_in = f.sin0.view(); ra.state_out = f.sout_r.view();
                    ra.out = f.out_r.view(); ra.rows = R; ra.hv = f.Hv; ra.hk = f.Hk; ra.x_stride = f.xs;
                    ra.write_out = true; ra.a_stride = f.as; ra.b_stride = f.bs;
                    return K().gdn_conv_recurrent_gates(s, ra);
                });
                const Status s2 = run_frame([&](MetalCommandStream& s) {
                    return K().gdn_conv_recurrent_tree(s, p6t_cand_args(f, R, lin, R - 1u, false, f.out_c.view(),
                                                                        f.sout_c.view(), f.tape_c.view(),
                                                                        f.mixed.view(), f.a.view(), f.b.view(),
                                                                        f.sin0.view(), f.csin.view()));
                });
                ++lruns;
                lpass += (s1.ok() && s2.ok() &&
                          same_bytes(f.out_r.as<uint8_t>(), f.out_c.as<uint8_t>(), uint64_t(R) * f.Hv * 256u) &&
                          same_bytes(f.sout_r.as<uint8_t>(), f.sout_c.as<uint8_t>(), f.sbytes))
                             ? 1u
                             : 0u;
            }
            report(lpass == lruns,
                   "p6t gdn_conv_recurrent_tree (Hk=%u,Hv=%u) linear R=1..8 == Phase I gdn_conv_recurrent_gates "
                   "(out + state, %u / %u)", sh.hk, sh.hv, lpass, lruns);
        }
    }

    // Wrapper validation (no dispatch on bad input).
    {
        const P6tGdnFix f = p6t_make_fix(2u, 4u, 0u, 0x77u);
        std::array<int8_t, kMaxTreeRows> lin{};
        for (uint32_t i = 0; i < kMaxTreeRows; ++i) lin[i] = static_cast<int8_t>(int(i) - 1);
        auto bad = [&](Qwen4Kernels::GdnConvRecurrentTreeArgs c) {
            return !run_frame([&](MetalCommandStream& s) { return K().gdn_conv_recurrent_tree(s, c); }).ok();
        };
        auto base = [&]() {
            return p6t_cand_args(f, 4u, lin, 3u, true, f.out_c.view(), f.sout_c.view(), f.tape_c.view(),
                                 f.mixed.view(), f.a.view(), f.b.view(), f.sin0.view(), f.csin.view());
        };
        bool ok = !bad(base());
        { auto c = base(); c.rows = 0; ok = ok && bad(c); }
        { auto c = base(); c.rows = 17; ok = ok && bad(c); }
        { auto c = base(); c.trunk_leaf = 4; ok = ok && bad(c); }
        { auto c = base(); c.parent[0] = 0; ok = ok && bad(c); }
        { auto c = base(); c.parent[2] = 2; ok = ok && bad(c); }
        { auto c = base(); c.parent[3] = -1; ok = ok && bad(c); }
        { auto c = base(); c.state_out = c.state_in; ok = ok && bad(c); }
        { auto c = base(); c.tape = f.tape_c.at(0, uint64_t(3) * f.trb); ok = ok && bad(c); }
        { auto c = base(); c.x_stride = f.C - 8u; ok = ok && bad(c); }
        { auto c = base(); c.hv = 3; ok = ok && bad(c); }
        { auto c = base(); c.parent[9] = 12; ok = ok && !bad(c); }  // entries >= rows are ignored
        report(ok, "p6t gdn_conv_recurrent_tree wrapper rejects bad rows / trunk / parents / aliasing / tape / strides");
    }
}

void test_p6t_gdn_tree_bench() {
    std::printf("\n[p6t_gdn_tree_bench] 30-layer tree verify GDN paired ABBA (Hk 16, Hv 32, tape on): base = conv_tree + "
                "copy + gates | barrier | recurrent_tree vs cand = qw4_gdn_conv_recurrent_tree_p6t\n");
    if (!K().tree16_ready()) REQUIRE_OK(K().init_tree16(*g_gpu->dev));
    Qwen4KernelOpts on = K().opts();
    on.p6t_gdn_tree_fuse = true;  // opt-in route (measured loser); the bench measures it regardless of the env default
    OptsGuard og(on);
    if (!K().gdn_conv_recurrent_tree_ready()) {
        skip("qw4_gdn_conv_recurrent_tree_p6t unavailable");
        return;
    }
    constexpr uint32_t L = 30u;
    const P6tGdnFix f = p6t_make_fix(16u, 32u, 0u, 0xB3A5u);
    struct Layer {
        Buf mixed, a, b, csin, sin, sout, tape, out;
    };
    std::vector<Layer> ls(L);
    for (uint32_t l = 0; l < L; ++l) {
        Layer& y = ls[l];
        y.mixed = make_buf(f.mixed.bytes()); y.a = make_buf(f.a.bytes()); y.b = make_buf(f.b.bytes());
        y.csin = make_buf(f.csin.bytes()); y.sin = make_buf(f.sbytes); y.sout = make_buf(f.sbytes);
        y.tape = make_buf(f.tape_r.bytes()); y.out = make_buf(f.out_r.bytes());
        std::memcpy(y.mixed.as<uint8_t>(), f.mixed.as<uint8_t>(), f.mixed.bytes());
        std::memcpy(y.a.as<uint8_t>(), f.a.as<uint8_t>(), f.a.bytes());
        std::memcpy(y.b.as<uint8_t>(), f.b.as<uint8_t>(), f.b.bytes());
        std::memcpy(y.csin.as<uint8_t>(), f.csin.as<uint8_t>(), f.csin.bytes());
        std::memcpy(y.sin.as<uint8_t>(), f.sin0.as<uint8_t>(), f.sbytes);
    }
    std::array<int8_t, kMaxTreeRows> lin{};
    for (uint32_t i = 0; i < kMaxTreeRows; ++i) lin[i] = static_cast<int8_t>(int(i) - 1);
    struct Case {
        const char* name;
        uint32_t R, trunk;
        std::array<int8_t, kMaxTreeRows> par;
    };
    // Branched trees (DFS preorder, trunk = first-child chain tip).
    const std::array<int8_t, kMaxTreeRows> t8_2bp = {-1, 0, 1, 2, 3, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1, -1};
    const std::array<int8_t, kMaxTreeRows> t16_3bp = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 4, 2, 13, 0};
    const std::array<int8_t, kMaxTreeRows> t12_4bp = {-1, 0, 1, 2, 3, 4, 5, 3, 2, 1, 9, 0, -1, -1, -1, -1};
    const std::array<int8_t, kMaxTreeRows> t16_7bp = {-1, 0, 1, 2, 2, 1, 5, 5, 0, 8, 9, 9, 8, 12, 12, 14};
    const Case cases[] = {
        {"R=1 linear", 1u, 0u, lin},          {"R=8 linear", 8u, 7u, lin},
        {"R=9 linear", 9u, 8u, lin},          {"R=12 linear", 12u, 11u, lin},
        {"R=16 linear", 16u, 15u, lin},       {"R=8 tree 2bp", 8u, 5u, t8_2bp},
        {"R=12 tree 4bp", 12u, 6u, t12_4bp},  {"R=16 tree 3bp", 16u, 11u, t16_3bp},
        {"R=16 tree 7bp", 16u, 15u, t16_7bp},
    };
    for (const Case& c : cases) {
        // 0-bit gate on layer 0 before timing.
        report(p6t_gdn_case(f, c.R, c.par, c.trunk, true), "p6t bench case %s: fused == chain (0-bit) before timing",
               c.name);
        const double bytes = double(L) * (2.0 * f.sbytes + double(c.R) * (f.trb + f.xs * 2.0 + f.Hv * 256.0));
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "P6T gdn tree x%u %s fused vs 4-dispatch", L, c.name);
        abba_pair(lbl, bytes, 1,
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(p6t_enc_ref(s, f, c.R, c.par, c.trunk, true, y.out.view(), y.sout.view(),
                                             y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(), y.sin.view(),
                                             y.csin.view()));
                          bar(s);
                      }
                      return Status::Ok();
                  },
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(K().gdn_conv_recurrent_tree(
                              s, p6t_cand_args(f, c.R, c.par, c.trunk, true, y.out.view(), y.sout.view(),
                                               y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(), y.sin.view(),
                                               y.csin.view())));
                          bar(s);
                      }
                      return Status::Ok();
                  });
        if (!K().gdn_conv_gates_tree_ready()) continue;
        // 2-dispatch split: qw4_gdn_conv_gates_tree_p6t | barrier | gdn_recurrent_tree vs the 4-dispatch chain.
        std::snprintf(lbl, sizeof lbl, "P6T gdn tree x%u %s split2 vs 4-dispatch", L, c.name);
        abba_pair(lbl, bytes, 1,
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(p6t_enc_ref(s, f, c.R, c.par, c.trunk, true, y.out.view(), y.sout.view(),
                                             y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(), y.sin.view(),
                                             y.csin.view()));
                          bar(s);
                      }
                      return Status::Ok();
                  },
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(p6t_enc_split(s, f, c.R, c.par, c.trunk, true, y.out.view(), y.sout.view(),
                                               y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(), y.sin.view(),
                                               y.csin.view()));
                          bar(s);
                      }
                      return Status::Ok();
                  });
        if (c.R != 16u && c.R != 9u) continue;
        // Breakdown (diagnosis): (a) prologue alone, 3 dispatches vs the 1-dispatch prologue;
        // (b) gdn_recurrent_tree alone (base) vs the single-dispatch fused kernel (cand): cand / base - 1 = the cost of
        //     the fused kernel's serial conv prologue on top of the recurrence it shares with the chain.
        std::snprintf(lbl, sizeof lbl, "P6T diag x%u %s prologue 1-disp vs 3-disp", L, c.name);
        abba_pair(lbl, bytes, 1,
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(p6t_enc_prologue_ref(s, f, c.R, c.par, true, f.conv_out.view(), f.beta.view(),
                                                      f.g.view(), y.tape.view(), y.mixed.view(), y.a.view(),
                                                      y.b.view(), y.csin.view()));
                          bar(s);
                      }
                      return Status::Ok();
                  },
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(K().gdn_conv_gates_tree(
                              s, p6t_prologue_args(f, c.R, c.par, true, f.conv_out.view(), f.beta.view(), f.g.view(),
                                                   y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(),
                                                   y.csin.view())));
                          bar(s);
                      }
                      return Status::Ok();
                  });
        std::snprintf(lbl, sizeof lbl, "P6T diag x%u %s fused vs recurrent_tree only", L, c.name);
        abba_pair(lbl, bytes, 1,
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          Qwen4Kernels::GdnRecurrentTreeArgs ra{};
                          ra.qkv = f.conv_out.view(); ra.beta = f.beta.view(); ra.g = f.g.view();
                          ra.state_in = y.sin.view(); ra.out = y.out.view(); ra.state_out = y.sout.view();
                          ra.tape = y.tape.view(); ra.rows = c.R; ra.hv = f.Hv; ra.hk = f.Hk; ra.tape_row_bytes = f.trb;
                          ra.trunk_leaf = c.trunk; ra.write_tape = true; ra.parent = c.par;
                          TRY_ST(K().gdn_recurrent_tree(s, ra));
                          bar(s);
                      }
                      return Status::Ok();
                  },
                  [&](MetalCommandStream& s) -> Status {
                      for (uint32_t l = 0; l < L; ++l) {
                          const Layer& y = ls[l];
                          TRY_ST(K().gdn_conv_recurrent_tree(
                              s, p6t_cand_args(f, c.R, c.par, c.trunk, true, y.out.view(), y.sout.view(),
                                               y.tape.view(), y.mixed.view(), y.a.view(), y.b.view(), y.sin.view(),
                                               y.csin.view())));
                          bar(s);
                      }
                      return Status::Ok();
                  });
    }
}

void test_p6t_dq_moe_r16() {
    std::printf("\n[test_p6t_dq_moe_r16] DynamoQ stream MoE at R = 12 / 16 (P = 96 / 128): dc_p6p == p6m BR=1, "
                "gu_p6p_i4 == gu_nowht_q1_i4 (0-bit), rows-exact\n");
    constexpr uint32_t E = 24u, HC = 4u, K8 = kP6oTopK;
    struct Geo {
        uint32_t D, I;
    };
    // ---- down + combine ----
    for (const Geo geo : {Geo{2048u, 512u}, Geo{256u, 512u}, Geo{256u, 256u}}) {
        const uint32_t D = geo.D, I = geo.I, Is = 512u;
        for (uint32_t kind = 0; kind < 3u; ++kind) {  // 0: i8 (sh 8) | 1: i4 (sh 4) | 2: i4_sh8
            const uint32_t bits = kind == 0u ? 8u : 4u, sh_bits = kind == 1u ? 4u : 8u;
            const char* suf = kind == 0u ? "i8" : (kind == 1u ? "i4" : "i4_sh8");
            // By value: p6o_pipe returns a reference into a growing std::vector cache (invalidated by later calls).
            const MetalPipeline p_cand = p6o_pipe(std::string("qw4_dq_moe_dc_p6p_") + suf);
            const MetalPipeline p_base = p6o_pipe(std::string("qw4_dq_moe_down_combine_p6m_") + suf);
            P6oExperts x = p6o_make_experts(E, D, I, bits, true);
            const uint32_t RM = 16u, PM = RM * K8;
            std::mt19937 rng(0x5036DC00u + kind * 17u + D);
            std::vector<int32_t> ids(PM);
            std::vector<float> xd(size_t(RM) * D);
            p6o_fill_routing(rng, E, RM, D, D, ids.data(), xd.data());
            ids[3] = -1;                                   // unrouted slot
            ids[2u * K8 + 5u] = int32_t(E + 3u);           // id >= E
            ids[4u * K8 + 1u] = ids[4u * K8 + 0u];         // in-row duplicate
            ids[11u * K8 + 2u] = ids[10u * K8 + 2u];       // cross-row duplicate
            for (uint32_t s = 0; s < K8; ++s) ids[9u * K8 + s] = -1;  // row 9: nothing routed
            Buf bids = make_buf_from(ids), bw = make_buf(uint64_t(PM) * 2u), bht = make_buf(uint64_t(PM) * I * 4u);
            for (uint32_t i = 0; i < PM; ++i) bw.as<uint16_t>()[i] = f2bf(urand(0.05f, 0.3f));
            for (uint64_t i = 0; i < uint64_t(PM) * I; ++i) bht.as<float>()[i] = urand(-3.0f, 3.0f);
            const bool sh_bf = kind != 0u;
            Buf shq = make_buf(uint64_t(D) * Is * sh_bits / 8u), shs = make_buf(uint64_t(D) * (Is / 128u) * 2u),
                sht = make_buf(uint64_t(RM) * Is * 4u), shg = make_buf(uint64_t(RM) * 2u),
                shb = make_buf(uint64_t(RM) * D * 2u), inj = make_buf(uint64_t(RM) * HC * 2u),
                hc0 = make_buf(uint64_t(RM) * HC * D * 2u), hc_b = make_buf(uint64_t(RM) * HC * D * 2u),
                hc_c = make_buf(uint64_t(RM) * HC * D * 2u), out_b = make_buf(uint64_t(RM) * D * 2u),
                out_c = make_buf(uint64_t(RM) * D * 2u), hc1 = make_buf(uint64_t(HC) * D * 2u),
                out1 = make_buf(uint64_t(D) * 2u);
            for (uint64_t i = 0; i < shq.bytes(); i += 8u) {
                const uint64_t v = fast_u64();
                std::memcpy(shq.as<uint8_t>() + i, &v, 8);
            }
            for (uint64_t i = 0; i < uint64_t(D) * (Is / 128u); ++i) {
                const float v = urand(0.5f, 1.5f) / float(D);
                shs.as<uint16_t>()[i] = sh_bf ? f2bf(v) : p6m_f16_bits(v);
            }
            for (uint64_t i = 0; i < uint64_t(RM) * Is; ++i) sht.as<float>()[i] = urand(-2.0f, 2.0f);
            for (uint32_t i = 0; i < RM; ++i) shg.as<uint16_t>()[i] = f2bf(urand(-2.0f, 2.0f));
            fast_bf16(shb.as<uint16_t>(), size_t(RM) * D, 1.5f);
            fast_bf16(hc0.as<uint16_t>(), size_t(RM) * HC * D, 2.0f);
            for (uint32_t i = 0; i < RM * HC; ++i) inj.as<uint16_t>()[i] = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
            const uint32_t lg = p6o_lg(I * bits / 8u / 16u);
            const uint32_t rows_tg = 2u * (32u / lg);
            auto make_p = [&](uint32_t R, uint32_t shk, bool hc, bool hf) {
                Qw4DqMoeDownCombineParams p{};
                p.rows = R; p.top_k = K8; p.d_model = D; p.d_ff = I; p.n_experts = E;
                p.out_stride = D; p.shared_stride = D; p.gate_stride = 1u;
                p.hc_count = HC; p.hc_row_stride = HC * D; p.inj_stride = HC;
                p.flags = (shk == 1u ? QW4_DQ_DC_HAS_SHARED_BUF : 0u) |
                          (shk == 2u ? QW4_DQ_DC_HAS_SHARED_DQ | (sh_bf ? QW4_DQ_DC_SH_BF16 : 0u) : 0u) |
                          (hc ? QW4_DQ_DC_HC_FUSE : 0u) | (hf ? QW4_DQ_DC_HF_BITWISE : 0u);
                p.sh_d_ff = Is; p.sh_group = 128u;
                return p;
            };
            // Row-sliced views (row0 = first token row; R rows).
            auto enc = [&](MetalCommandStream& s, const MetalPipeline& pso, const Qw4DqMoeDownCombineParams& p,
                           uint32_t row0, const Buf& out, const Buf& hcx, uint64_t hc_off) {
                const uint32_t shk = (p.flags & QW4_DQ_DC_HAS_SHARED_DQ) ? 2u : ((p.flags & QW4_DQ_DC_HAS_SHARED_BUF) ? 1u : 0u);
                const BufferView b[11] = {x.refs.view(),
                                          bht.from(uint64_t(row0) * K8 * I * 4u),
                                          bids.from(uint64_t(row0) * K8 * 4u),
                                          bw.from(uint64_t(row0) * K8 * 2u),
                                          shk == 2u ? shq.view() : shb.from(uint64_t(row0) * D * 2u),
                                          shs.view(),
                                          sht.from(uint64_t(row0) * Is * 4u),
                                          shg.from(uint64_t(row0) * 2u),
                                          out.view(),
                                          hcx.from(hc_off),
                                          inj.from(uint64_t(row0) * HC * 2u)};
                s.dispatch_threadgroups(pso, (D + rows_tg - 1u) / rows_tg, p.rows, 1u, 64u, 1u, 1u, b, 11u, &p,
                                        sizeof p);
                return Status::Ok();
            };
            uint32_t runs = 0, pass = 0;
            bool exact = true;
            for (uint32_t R : {12u, 16u}) {
                for (uint32_t fl = 0; fl < 12u; ++fl) {
                    const uint32_t shk = fl % 3u;
                    const bool hc = ((fl / 3u) % 2u) != 0u, hf = (fl / 6u) != 0u;
                    const Qw4DqMoeDownCombineParams p = make_p(R, shk, hc, hf);
                    std::memcpy(hc_b.as<uint8_t>(), hc0.as<uint8_t>(), hc0.bytes());
                    std::memcpy(hc_c.as<uint8_t>(), hc0.as<uint8_t>(), hc0.bytes());
                    fill_sentinel(out_b);
                    fill_sentinel(out_c);
                    const Status s1 = run_frame([&](MetalCommandStream& s) { return enc(s, p_base, p, 0u, out_b, hc_b, 0u); });
                    const Status s2 = run_frame([&](MetalCommandStream& s) { return enc(s, p_cand, p, 0u, out_c, hc_c, 0u); });
                    const bool eq = s1.ok() && s2.ok() &&
                                    same_bytes(out_b.as<uint8_t>(), out_c.as<uint8_t>(), size_t(R) * D * 2u) &&
                                    same_bytes(hc_b.as<uint8_t>(), hc_c.as<uint8_t>(), hc0.bytes()) &&
                                    count_sentinel_u16(out_c.as<uint16_t>(), size_t(R) * D) == 0;
                    ++runs;
                    pass += eq ? 1u : 0u;
                    if (!eq && fl == 0u) {
                        // Diagnose: first differing element vs the r1 kernel (2 sg, NR = 1 at R = 1 per row) and FP64.
                        const MetalPipeline p_r1 = p6o_pipe(std::string("qw4_dq_moe_down_combine_r1_") + suf);
                        const uint16_t* ob = out_b.as<uint16_t>();
                        const uint16_t* oc = out_c.as<uint16_t>();
                        size_t nd = 0, first = SIZE_MAX;
                        uint32_t rows_bad = 0;
                        for (uint32_t r = 0; r < R; ++r) {
                            bool rb = false;
                            for (uint32_t n = 0; n < D; ++n) {
                                if (ob[size_t(r) * D + n] != oc[size_t(r) * D + n]) {
                                    ++nd;
                                    rb = true;
                                    if (first == SIZE_MAX) first = size_t(r) * D + n;
                                }
                            }
                            rows_bad += rb ? 1u : 0u;
                        }
                        if (first != SIZE_MAX) {
                            const uint32_t r = uint32_t(first / D), n = uint32_t(first % D);
                            const Qw4DqMoeDownCombineParams p1 = make_p(1u, 0u, false, false);
                            std::memcpy(hc1.as<uint8_t>(), hc0.as<uint8_t>() + uint64_t(r) * HC * D * 2u,
                                        uint64_t(HC) * D * 2u);
                            (void)run_frame([&](MetalCommandStream& s) { return enc(s, p_r1, p1, r, out1, hc1, 0u); });
                            const float vr1 = bf2f(out1.as<uint16_t>()[n]);
                            // FP64: ascending (expert, slot) order, rA(rA(y) * w) accumulated in FP32.
                            std::vector<std::pair<int32_t, uint32_t>> ord;
                            for (uint32_t s = 0; s < K8; ++s) {
                                const int32_t e = ids[r * K8 + s];
                                if (e >= 0 && uint32_t(e) < E) ord.push_back({e, s});
                            }
                            std::sort(ord.begin(), ord.end());
                            const auto* refs = x.refs.as<Qw4DqExpertRef>();
                            float comb = 0.0f;
                            for (const auto& es : ord) {
                                const Qw4DqExpertRef& rf = refs[uint32_t(es.first)];
                                const uint8_t* wq = x.blob.as<uint8_t>() + (rf.down_q - x.blob.mb.gpu_addr) +
                                                    size_t(n) * I * bits / 8u;
                                const uint16_t* ws = reinterpret_cast<const uint16_t*>(
                                                         x.blob.as<uint8_t>() + (rf.down_s - x.blob.mb.gpu_addr)) +
                                                     size_t(n) * (I / rf.group_dn);
                                const bool bfs = (rf.scale_flags & QW4_DQ_SCALE_DN_BF16) != 0u;
                                double y = 0.0;
                                const uint32_t pr = r * K8 + es.second;
                                for (uint32_t k = 0; k < I; ++k) {
                                    const uint16_t sv = ws[k / rf.group_dn];
                                    y += double(p6o_q_at(wq, k, bits)) * double(bfs ? bf2f(sv) : p6o_h2f(sv)) *
                                         double(bht.as<float>()[size_t(pr) * I + k]);
                                }
                                comb += rA(rA(float(y)) * bf2f(bw.as<uint16_t>()[pr]));
                            }
                            std::printf("    dc diag %s D=%u I=%u R=%u: %zu diffs in %u rows; first r=%u n=%u: p6m %.6g "
                                        "dc_p6p %.6g r1 %.6g fp64-chain %.6g\n",
                                        suf, D, I, R, nd, rows_bad, r, n, double(bf2f(ob[first])),
                                        double(bf2f(oc[first])), double(vr1), double(bf2f(f2bf(comb))));
                        }
                    }
                    if (!eq) std::printf("    dc_p6p %s D=%u I=%u R=%u flags=0x%x differs from p6m BR=1\n", suf, D, I, R,
                                         p.flags);
                    // Rows-exact (R = 16, every flag set): row t of the R-row call == the 1-row call on row t.
                    if (R == 16u && fl == 11u) {
                        const Qw4DqMoeDownCombineParams p1 = make_p(1u, shk, hc, hf);
                        for (uint32_t t = 0; t < R; ++t) {
                            std::memcpy(hc1.as<uint8_t>(), hc0.as<uint8_t>() + uint64_t(t) * HC * D * 2u,
                                        uint64_t(HC) * D * 2u);
                            const Status s3 = run_frame([&](MetalCommandStream& s) {
                                return enc(s, p_cand, p1, t, out1, hc1, 0u);
                            });
                            exact = exact && s3.ok() &&
                                    same_bytes(out1.as<uint8_t>(), out_c.as<uint8_t>() + uint64_t(t) * D * 2u,
                                               uint64_t(D) * 2u) &&
                                    same_bytes(hc1.as<uint8_t>(), hc_c.as<uint8_t>() + uint64_t(t) * HC * D * 2u,
                                               uint64_t(HC) * D * 2u);
                        }
                    }
                }
            }
            report(pass == runs && exact,
                   "p6t dc_p6p_%s D=%u I=%u R=12,16 (P=96,128): %u / %u flag sets == p6m BR=1 (0-bit out + hc_x), "
                   "rows-exact R=16 row t == R=1 (%d)",
                   suf, D, I, pass, runs, int(exact));
        }
    }

    // ---- gate_up (INT4): gu_p6p_i4 (nsg 1 / 2 / 4) == gu_nowht_q1_i4 (64 t); + wht128 ----
    {
        const MetalPipeline p_q1 = p6o_pipe("qw4_dq_moe_gu_nowht_q1_i4");
        const MetalPipeline p_gu = p6o_pipe("qw4_dq_moe_gu_p6p_i4");
        const MetalPipeline p_wht = p6o_pipe("qw4_dq_moe_wht128");
        for (const Geo geo : {Geo{2048u, 512u}, Geo{384u, 256u}}) {
            const uint32_t D = geo.D, I = geo.I, RM = 16u, PM = RM * K8, xs = D + 4u;
            P6oExperts x = p6o_make_experts(E, D, I, 4u, false);
            std::mt19937 rng(0x5036A700u + D);
            std::vector<int32_t> ids(PM);
            Buf bxt = make_buf(uint64_t(RM) * xs * 4u);
            p6o_fill_routing(rng, E, RM, D, xs, ids.data(), bxt.as<float>());
            ids[3] = -1;
            ids[2u * K8 + 5u] = int32_t(E + 3u);
            ids[4u * K8 + 1u] = ids[4u * K8 + 0u];
            ids[13u * K8 + 6u] = ids[12u * K8 + 6u];
            Buf bids = make_buf_from(ids), bsb = make_buf((I / 32u + 1u) * 4u);
            for (uint32_t i = 0; i < I / 32u + 1u; ++i) bsb.as<uint32_t>()[i] = uint32_t(fast_u64());
            Buf h_b = make_buf(uint64_t(PM) * I * 2u), h_c = make_buf(uint64_t(PM) * I * 2u),
                ht_b = make_buf(uint64_t(PM) * I * 4u), ht_c = make_buf(uint64_t(PM) * I * 4u),
                h1 = make_buf(uint64_t(K8) * I * 2u);
            const uint32_t lg = p6o_lg(D * 4u / 8u / 16u);
            auto enc_gu = [&](MetalCommandStream& s, uint32_t nsg, const Qw4DqMoeParams& p, uint32_t row0,
                              const Buf& h) {
                const BufferView b[4] = {x.refs.view(), bxt.from(uint64_t(row0) * xs * 4u),
                                         bids.from(uint64_t(row0) * K8 * 4u), h.view()};
                const uint32_t rt = (nsg == 0u ? 2u : nsg) * (32u / lg);
                s.dispatch_threadgroups(nsg == 0u ? p_q1 : p_gu, (I + rt - 1u) / rt, p.n_pairs, 1u,
                                        (nsg == 0u ? 2u : nsg) * 32u, 1u, 1u, b, 4u, &p, sizeof p);
            };
            auto enc_wht = [&](MetalCommandStream& s, const Qw4DqMoeParams& p, const Buf& h, const Buf& ht) {
                const BufferView b[4] = {h.view(), bids.view(), bsb.view(), ht.view()};
                s.dispatch_threadgroups(p_wht, I / 128u, p.n_pairs, 1u, 32u, 1u, 1u, b, 4u, &p, sizeof p);
            };
            uint32_t runs = 0, pass = 0;
            bool exact = true;
            for (uint32_t R : {12u, 16u}) {
                const Qw4DqMoeParams p = p6o_gu_params(x, R, xs, 2u, 0x9E3779B97F4A7C15ull, 0u);
                fill_sentinel(h_b); fill_sentinel(ht_b);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                    enc_gu(s, 0u, p, 0u, h_b);
                    bar(s);
                    enc_wht(s, p, h_b, ht_b);
                    return Status::Ok();
                }));
                for (uint32_t nsg : {1u, 2u, 4u}) {
                    fill_sentinel(h_c); fill_sentinel(ht_c);
                    const Status st = run_frame([&](MetalCommandStream& s) {
                        enc_gu(s, nsg, p, 0u, h_c);
                        bar(s);
                        enc_wht(s, p, h_c, ht_c);
                        return Status::Ok();
                    });
                    const bool eq = st.ok() && same_bytes(h_b.as<uint8_t>(), h_c.as<uint8_t>(), h_b.bytes()) &&
                                    same_bytes(ht_b.as<uint8_t>(), ht_c.as<uint8_t>(), ht_b.bytes());
                    ++runs;
                    pass += eq ? 1u : 0u;
                    if (!eq) std::printf("    gu_p6p_i4 D=%u I=%u R=%u nsg=%u differs from q1\n", D, I, R, nsg);
                    if (R == 16u && nsg == 1u) {  // rows-exact: row t of R = 16 == the 1-row launch on row t
                        const Qw4DqMoeParams p1 = p6o_gu_params(x, 1u, xs, 2u, 0x9E3779B97F4A7C15ull, 0u);
                        for (uint32_t t = 0; t < R; ++t) {
                            fill_sentinel(h1);
                            const Status s3 = run_frame([&](MetalCommandStream& s) {
                                enc_gu(s, 1u, p1, t, h1);
                                return Status::Ok();
                            });
                            exact = exact && s3.ok() &&
                                    same_bytes(h1.as<uint8_t>(), h_c.as<uint8_t>() + uint64_t(t) * K8 * I * 2u,
                                               uint64_t(K8) * I * 2u);
                        }
                    }
                }
                // Invalid pairs untouched; valid pairs fully written.
                bool sent_ok = true;
                for (uint32_t pr = 0; pr < R * K8; ++pr) {
                    const bool valid = ids[pr] >= 0 && uint32_t(ids[pr]) < E;
                    const size_t sen = count_sentinel_u16(h_b.as<uint16_t>() + size_t(pr) * I, I);
                    if (valid ? sen != 0u : sen != I) {
                        std::printf("    gu sentinel pair %u (row %u, id %d, valid %d): %zu / %u sentinel\n", pr,
                                    pr / K8, ids[pr], int(valid), sen, I);
                    }
                    sent_ok = sent_ok && (valid ? sen == 0u : sen == I);
                }
                report(sent_ok, "p6t gu_nowht_q1_i4 D=%u I=%u R=%u: valid pairs written, invalid untouched", D, I, R);
            }
            report(pass == runs && exact,
                   "p6t gu_p6p_i4 D=%u I=%u R=12,16 (P=96,128): %u / %u (R, nsg 1/2/4) == gu_nowht_q1_i4 (h) + wht128 "
                   "(h~) 0-bit, rows-exact R=16 row t == R=1 (%d)",
                   D, I, pass, runs, int(exact));
        }
    }
}

void test_p6u_gu_128t() {
    std::printf("\n== P6U gu_p6p_i4 128t (4 simdgroups, R >= 4) == 64t == q1 0-bit G0 ==\n");
    const MetalPipeline p_q1 = p6o_pipe("qw4_dq_moe_gu_nowht_q1_i4");
    const MetalPipeline p_p6p = p6o_pipe("qw4_dq_moe_gu_p6p_i4");
    constexpr uint32_t E = 16u, D = 2048u, I = 512u, K8 = kP6oTopK;
    const uint32_t lg = p6o_lg((D * 4u / 8u) / 16u);
    for (bool bf : {false, true}) {
        std::mt19937 rng(bf ? 0x616263u : 0x646566u);
        P6oExperts x = p6o_make_experts(E, D, I, 4u, bf);
        const uint32_t xs = D + 16u;
        for (uint32_t R : {1u, 4u, 8u, 16u}) {
            const uint32_t PM = R * K8;
            std::vector<int32_t> ids(PM);
            Buf bx = make_buf(uint64_t(R) * xs * 4u);
            p6o_fill_routing(rng, E, R, D, xs, ids.data(), bx.as<float>());
            Buf bids = make_buf_from(ids);
            Buf h64 = make_buf(uint64_t(PM) * I * 2u);
            Buf h128 = make_buf(uint64_t(PM) * I * 2u);
            Buf hq1 = make_buf(uint64_t(PM) * I * 2u);
            fill_sentinel(h64); fill_sentinel(h128); fill_sentinel(hq1);
            const Qw4DqMoeParams p = p6o_gu_params(x, R, xs, 2u, 0x9E3779B97F4A7C15ull, 0u);
            auto enc = [&](MetalCommandStream& s, const MetalPipeline& pl, uint32_t nsg, const Buf& out) {
                const uint32_t rtg = nsg * (32u / lg);
                const BufferView b[4] = {x.refs.view(), bx.view(), bids.view(), out.view()};
                s.dispatch_threadgroups(pl, (I + rtg - 1u) / rtg, PM, 1u, nsg * 32u, 1u, 1u, b, 4u, &p, sizeof p);
            };
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { enc(s, p_q1, 2u, hq1); return Status::Ok(); }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { enc(s, p_p6p, 2u, h64); return Status::Ok(); }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { enc(s, p_p6p, 4u, h128); return Status::Ok(); }));
            const bool eq = same_bytes(hq1.as<uint8_t>(), h64.as<uint8_t>(), hq1.bytes()) &&
                            same_bytes(h64.as<uint8_t>(), h128.as<uint8_t>(), h64.bytes());
            report(eq, "p6u gu_p6p_i4 128t == 64t == q1 0-bit (bf=%d R=%u)", int(bf), R);
        }
    }
}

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
        std::printf("Qwen4Kernels: %zu qw4_* pipelines resolved\n", kKernelNames.size());
        {
            const Qwen4KernelOpts& o = gpu.k.opts();
            std::printf("M3 paths from env (DYNAMO_NO_QW4_*): roofline_gemv=%d roofline_moe=%d parallel_qsa=%d "
                        "split_kv=%d head_screen=%d\n", o.roofline_gemv, o.roofline_moe, o.parallel_qsa, o.split_kv,
                        o.head_screen);
            std::printf("M4 paths from env (DYNAMO_NO_QW4_M4_*): m4_small_n=%d m4_moe_2d=%d m4_hc_fuse=%d\n",
                        o.m4_small_n, o.m4_moe_2d, o.m4_hc_fuse);
            std::printf("M5 paths from env (DYNAMO_NO_QW4_M5_*): m5_gemv_2d=%d m5_batch_screen=%d m5_q4_draft=%d "
                        "m5_fuse_norm_rope=%d m5_replay_all=%d\n", o.m5_gemv_2d, o.m5_batch_screen, o.m5_q4_draft,
                        o.m5_fuse_norm_rope, o.m5_replay_all);
        }

        const char* only = (argc > 1) ? argv[1] : nullptr;
        struct T {
            const char* name;
            void (*fn)();
        };
        const T tests[] = {
            {"gemv", test_bf16_gemv},
            {"e4m3", test_e4m3_decode},
            {"fp8", test_fp8b128_gemv},
            {"route", test_moe_route},
            {"moe", test_moe_layer},
            {"rmsnorm", test_rmsnorm},
            {"gated", test_rmsnorm_gated},
            {"hc", test_hc},
            {"rope", test_rope},
            {"conv", test_gdn_conv},
            {"gates", test_gdn_gates},
            {"recurrent", test_gdn_recurrent_replay},
            {"chunk", test_gdn_chunk},
            {"qsa_keys", test_qsa_compress_tail},
            {"qsa_index", test_qsa_index},
            {"attn", test_attention},
            {"ulong", test_attention_ulong},
            {"ple_hash", test_ple_hash},
            {"ple_dequant", test_ple_dequant},
            {"ple_layer", test_ple_layer},
            {"argmax", test_argmax},
            {"philox", test_philox},
            {"sampling", test_sampling},
            {"p6r_sample", test_p6r_sample_probs},
            {"p6r_fast_sampler", test_p6r_fast_sampler},
            {"p6r_fast_sampler_bench", test_p6r_fast_sampler_bench},
            {"m3_gemv", test_m3_gemv},
            {"m3_moe", test_m3_moe},
            {"m3_qsa", test_m3_qsa},
            {"m3_attn", test_m3_attn},
            {"m3_gdn", test_m3_gdn_batch},
            {"m3_head", test_m3_head_screen},
            {"m3_bench", test_m3_bench},
            {"m4_gemv", test_m4_gemv},
            {"m4_hc", test_m4_hc},
            {"m4_moe", test_m4_moe},
            {"m4_batch", test_m4_batch},
            {"m4_rollback", test_m4_rollback},
            {"m4_bench", test_m4_bench},
            {"m5_gemv", test_m5_gemv},
            {"m5_qsa", test_m5_qsa},
            {"m5_fuse", test_m5_fuse},
            {"m5_head", test_m5_head_batch},
            {"m5_q4", test_m5_q4},
            {"m5_rollback", test_m5_rollback},
            {"m5_bench", test_m5_bench},
            {"p6b_df_opt", test_p6b_df_opt},
            {"p6g_moe_unit", test_p6g_moe_unit},
            {"p6g_moe", test_p6g_moe_bench},
            {"p6h_head", test_p6h_head_argmax},
            {"p6h_gdn", test_p6h_gdn_attn},
            {"p6i_gdn", test_p6i_gdn},
            {"p6ibench", test_p6i_bench},
            {"p6j_hc", test_p6j_hc},
            {"p6jbench", test_p6j_bench},
            {"p6k_norm", test_p6k_norm},
            {"p6k_hc", test_p6k_hc},
            {"p6l_mtp", test_p6l_mtp},
            {"p6m_hc", test_p6m_hc},
            {"p6m_shortlist", test_p6m_shortlist},
            {"p6m_lm_head", test_p6m_lm_head},
            {"p6m_bench", test_p6m_bench},
            {"p6n_head", test_p6n_coarse_head},
            {"p6n_head_recall", test_p6n_head_recall},
            {"p6n_head_bench", test_p6n_head_bench},
            {"p6n_mtp_fc", test_p6n_mtp_fc},
            {"p6n_wrappers", test_p6n_wrappers},
            {"p6o_gu", test_p6o_gu},
            {"p6o_lm", test_p6o_lm},
            {"p6o_gu_bench", test_p6o_gu_bench},
            {"p6o_lm_bench", test_p6o_lm_bench},
            {"p6o_dc_bench", test_p6o_dc_bench},
            {"p6o_hc", test_p6o_hc},
            {"p6o_hc_bench", test_p6o_hc_bench},
            {"p6p_attn", test_p6p_attn},
            {"p6p_attn_bench", test_p6p_attn_bench},
            {"p6t_gdn_tree", test_p6t_gdn_tree},
            {"p6t_gdn_tree_bench", test_p6t_gdn_tree_bench},
            {"p6t_dq_moe_r16", test_p6t_dq_moe_r16},
            {"p6u_gu_128t", test_p6u_gu_128t},
        };
        for (const T& t : tests) {
            if (only != nullptr && std::strcmp(only, t.name) != 0) continue;
            t.fn();
        }
        if (!g_abba.empty()) {
            std::printf("\n=== M3 paired ABBA table (A = M3, B = M2 baseline; GPU us per op, median of 8 cycles) ===\n");
            std::printf("  %-40s %10s %9s %10s %9s %8s\n", "op", "M2 us", "M2 GB/s", "M3 us", "M3 GB/s", "speedup");
            for (const AbbaRow& r : g_abba)
                std::printf("  %-40s %10.1f %9.1f %10.1f %9.1f %7.2fx\n", r.name.c_str(), r.m2_us, r.bytes / r.m2_us / 1e3,
                            r.m3_us, r.bytes / r.m3_us / 1e3, r.speedup);
        }
        if (!g_abba4.empty()) {
            std::printf("\n=== M4 / M5 paired ABBA table (A = candidate, B = baseline; GPU us per op, median of 8 paired "
                        "cycles, cycle 0 dropped) ===\n");
            std::printf("  %-50s %10s %10s %8s %16s\n", "op", "base us", "cand us", "speedup", "paired range");
            for (const Abba4Row& r : g_abba4)
                std::printf("  %-50s %10.1f %10.1f %7.3fx %7.3f..%-7.3f\n", r.name.c_str(), r.base_us, r.cand_us,
                            r.speedup, r.lo, r.hi);
        }

        std::printf("\n=== G0 summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        gpu.k = Qwen4Kernels{}; // release the kernels' internal scratch buffers while the device is alive
        gpu.stream.reset();
        gpu.dev.reset();
        return g_failures == 0 ? 0 : 1;
    }
}

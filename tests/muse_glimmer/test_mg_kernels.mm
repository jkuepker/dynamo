// tests/muse_glimmer/test_mg_kernels.mm — Muse-Glimmer-1.5 G0 kernel suite + paired ABBA NAX microbenchmark
// (shaders/muse_glimmer/mg_*.metal, src/models/muse_glimmer/kernels/mg_kernels.{hpp,mm}).
//
// G0 (FP64 CPU oracles, docs/plans/2026-12-19-muse-glimmer-15-dynamo.md):
//   embed     ModelOpt NVFP4_G16 gather: raw bit-exact vs CPU, normed vs FP64 RMSNorm_noscale(1e-5), fused normed ==
//             rmsnorm_noscale(raw) bitwise, raw != normed (DFlash-2 raw vs target normed trap), out-of-range ids -> 0.
//   norms     centered (1 + w) / standard w / noscale; eps 1e-8 vs 1e-5 trap (tiny-magnitude rows), centered vs
//             standard trap; fused add_rmsnorm == separate kernels bitwise; rows-exact R = 1..32.
//   act       swiglu / attn_gate vs FP64; rows-exact.
//   rope      Q = RMSNorm_noscale * 3.87 (+ NeoX theta 5e5), K unscaled, NoPE skip, DFlash-2 weighted norm; positions up
//             to 1M; 3.87 / NoPE traps; rows-exact.
//   head      output_multiplier + softcap 20 vs FP64 (and != plain softcap); argmax lowest-id ties, NaN never wins.
//   gemv      NVFP4 GEMV [N, 6656] / [N, 19968] / [N, 2048], fused Q+K+V+G (4 mats), FP32 out; FP64 oracle;
//             rows-exact R = 1..32 (0-bit).
//   nax       half x fp4_e2m1 (f4g16, f4m32), dequant-to-half (h16), dequant-to-bfloat (bf16) vs FP64 oracle;
//             range guard with activations |x| > 65504 (65280 / 1e6 / 1e30 / 3e38 rows) incl. a forced-unguarded
//             negative control (must overflow), ragged M / N.
//   attn      decode SWA-2048 / full causal over a shuffled paged pool, Hq/Hkv 32/2 and 32/8, FP64 oracle; rows-exact
//             multi-row and flat32 chain-tree verify == R = 1 decode (0-bit, R = 1..32); branching tree vs oracle.
//   prefill   NAX attention prefill SWA-2048 / full NoPE causal / DFlash-2 non-causal vs FP64 oracle.
//   dflash    dyn_conv (branch 0) + conv_res_norm (branch 1, residual, norm from the unrounded sum) vs FP64 and
//             prefix-consistent rows; bf16_gemv vs FP64 + rows-exact; tap concat exact; top-16 exact vs CPU; candidate
//             selector vs FP64; non-causal block attention vs FP64 + query-subset 0-bit.
// ABBA: within-process paired A-B-B-A (cycle 0 dropped), GPU command-buffer time, NVFP4 prefill paths
//   (act_half + GEMM) f4g16 / f4m32 / h16 vs bf16 on [4096, 6656], [19968, 6656], [6656, 19968] at M = 16, 32, 128, 1024,
//   with path-vs-bf16 rel_l2 and sampled FP64 oracle rows.
//
// Usage: test_mg_kernels [path/muse_glimmer.metallib] [--no-bench] [test-name ...]
//   Exit code: 0 = pass, 1 = failure (or no checks ran), 77 = no Metal 4 device / no NAX.

#import <Foundation/Foundation.h>

#include "models/muse_glimmer/kernels/mg_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::muse_glimmer;

namespace {

// =========================================================================================================
// Reporting
// =========================================================================================================
int g_checks = 0;
int g_failures = 0;

bool report(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
    return ok;
}

void info(const char* fmt, ...) {
    std::printf("  [INFO] ");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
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
// Numeric helpers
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

double e4m3_d(uint8_t v) {
    const int s = (v >> 7) & 1, e = (v >> 3) & 0xF, m = v & 7;
    if (e == 15 && m == 7) return std::nan("");
    const double mag = (e == 0) ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -mag : mag;
}

double e2m1_d(uint32_t n) {
    static const double lut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = lut[n & 7u];
    return (n & 8u) ? -v : v;
}

inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct Tol {
    double max_abs;  // relative to max(1, max|ref|)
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

bool check_tol(const std::string& what, const std::vector<double>& got, const std::vector<double>& ref, Tol tol) {
    const TolResult t = measure_tol(got, ref, tol);
    return report(t.ok, "%s: n=%zu max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim %.1e) nonfinite=%zu", what.c_str(),
                  ref.size(), t.max_err, t.lim, t.rel, tol.rel_l2, t.nonfinite);
}

double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (a[i] - b[i]) * (a[i] - b[i]);
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<double> bf16_to_d(const uint16_t* p, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf2f(p[i]);
    return v;
}

// =========================================================================================================
// GPU harness
// =========================================================================================================
struct Gpu {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> stream;
    MgKernels k;
    std::string metallib;
};

Gpu* g_gpu = nullptr;

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
    BufferView from(uint64_t off) const { return mb.view(off); }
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

void fill_sentinel(const Buf& b) { std::memset(b.mb.host_ptr, 0xFF, size_t(b.mb.size)); }

template <typename F> Status run_frame(F&& enc, double* gpu_us = nullptr) {
    MetalCommandStream& s = *g_gpu->stream;
    TRY_ST(s.begin_frame());
    const Status est = enc(s);
    uint64_t v = 0;
    TRY_ST(s.commit(&v));
    TRY_ST(s.wait_event(v));
    if (gpu_us != nullptr) *gpu_us = s.last_gpu_duration_us();
    return est;
}

inline void bar(MetalCommandStream& s) { s.stage_barrier(StageBarrier::DispatchToDispatch); }

MgKernels& K() { return g_gpu->k; }

// =========================================================================================================
// Random data
// =========================================================================================================
std::mt19937_64 g_rng(0x4D47313530ULL);

float nrand(float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    return d(g_rng);
}

std::vector<uint16_t> rand_bf16(size_t n, float sd = 1.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(nrand(sd));
    return v;
}

// ModelOpt NVFP4_G16 host matrix.
struct HostNv {
    uint32_t n = 0, k = 0;
    float gscale = 1.0f;
    std::vector<uint8_t> w;  // [n, k/2]
    std::vector<uint8_t> s;  // [n, k/16]
    double at(uint32_t r, uint32_t c) const {
        const uint8_t b = w[size_t(r) * (k / 2) + c / 2];
        const uint32_t nib = (c & 1u) ? (b >> 4) : (b & 0xFu);
        return e2m1_d(nib) * e4m3_d(s[size_t(r) * (k / 16) + c / 16]) * double(gscale);
    }
};

HostNv rand_nv(uint32_t n, uint32_t k, float gscale = 0.0123f) {
    HostNv h;
    h.n = n;
    h.k = k;
    h.gscale = gscale;
    h.w.resize(size_t(n) * k / 2);
    h.s.resize(size_t(n) * k / 16);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> ex(3, 10), mt(0, 7);
    for (auto& b : h.w) b = uint8_t(byte(g_rng));
    for (auto& b : h.s) b = uint8_t((ex(g_rng) << 3) | mt(g_rng));
    return h;
}

struct DevNv {
    Buf w, s;
    NvFp4Weight view(const HostNv& h) const {
        NvFp4Weight v;
        v.w = w.view();
        v.s = s.view();
        v.gscale = h.gscale;
        v.n = h.n;
        v.k = h.k;
        return v;
    }
};

DevNv upload(const HostNv& h) { return DevNv{make_buf_from(h.w), make_buf_from(h.s)}; }

// Dense FP64 dequantized rows of an NVFP4 matrix (for the oracles).
std::vector<double> dequant(const HostNv& h) {
    std::vector<double> d(size_t(h.n) * h.k);
    for (uint32_t r = 0; r < h.n; ++r)
        for (uint32_t c = 0; c < h.k; ++c) d[size_t(r) * h.k + c] = h.at(r, c);
    return d;
}

// =========================================================================================================
// Rows-exact harness: run(s, r0, rows, out) computes rows [r0, r0 + rows) into `out` (a view at that call's row 0).
// R = 1 reference per row vs every batched R = 1..max_rows: bitwise.
// =========================================================================================================
using RowRun = std::function<Status(MetalCommandStream&, uint32_t r0, uint32_t rows, const BufferView& out)>;

bool rows_exact(const std::string& what, uint32_t max_rows, size_t row_bytes, const RowRun& run) {
    Buf ref = make_buf(max_rows * row_bytes);
    fill_sentinel(ref);
    std::vector<Buf> outs;
    for (uint32_t r = 1; r <= max_rows; ++r) {
        outs.push_back(make_buf(r * row_bytes));
        fill_sentinel(outs.back());
    }
    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
        for (uint32_t t = 0; t < max_rows; ++t) TRY_ST(run(s, t, 1, ref.from(t * row_bytes)));
        for (uint32_t r = 1; r <= max_rows; ++r) TRY_ST(run(s, 0, r, outs[r - 1].view()));
        return Status::Ok();
    });
    if (!st.ok()) return report(false, "%s rows-exact: %s", what.c_str(), st.message.c_str());
    size_t bad_rows = 0;
    uint32_t first_bad_r = 0;
    for (uint32_t r = 1; r <= max_rows; ++r) {
        for (uint32_t t = 0; t < r; ++t) {
            if (std::memcmp(outs[r - 1].as<uint8_t>() + t * row_bytes, ref.as<uint8_t>() + t * row_bytes, row_bytes) != 0) {
                if (bad_rows == 0) first_bad_r = r;
                ++bad_rows;
            }
        }
    }
    return report(bad_rows == 0, "%s rows-exact R=1..%u: %zu mismatching rows (first R=%u)", what.c_str(), max_rows,
                  bad_rows, first_bad_r);
}

bool any_diff(const Buf& a, const Buf& b, size_t bytes) { return std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), bytes) != 0; }

// =========================================================================================================
// Test: embed
// =========================================================================================================
void test_embed() {
    std::printf("[embed] ModelOpt NVFP4_G16 gather raw / normed\n");
    const uint32_t V = 97, D = 6656, R = 9;
    HostNv t = rand_nv(V, D, 0.0037f);
    DevNv dt = upload(t);
    std::vector<int32_t> ids = {0, 96, 5, 5, 42, -1, 97, 13, 77};
    Buf bids = make_buf_from(ids);
    Buf raw = make_buf(R * D * 2), nrm = make_buf(R * D * 2), nrm2 = make_buf(R * D * 2);
    fill_sentinel(raw);
    fill_sentinel(nrm);
    fill_sentinel(nrm2);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().embed_nvfp4(s, bids.view(), dt.view(t), V, raw.view(), R, false));
        TRY_ST(K().embed_nvfp4(s, bids.view(), dt.view(t), V, nrm.view(), R, true, 1e-5f));
        bar(s);
        return K().rmsnorm_noscale(s, raw.view(), nrm2.view(), R, D, 1e-5f);
    }));
    // raw: bit-exact vs CPU (e2m1 * e4m3 exact in FP32, one FP32 multiply by gscale, RNE to BF16)
    size_t mism = 0;
    std::vector<double> ref_n, got_n;
    for (uint32_t r = 0; r < R; ++r) {
        const bool valid = ids[r] >= 0 && uint32_t(ids[r]) < V;
        double ss = 0.0;
        std::vector<double> rowv(D);
        for (uint32_t d = 0; d < D; ++d) {
            float v = 0.0f;
            if (valid) {
                const uint8_t b = t.w[size_t(ids[r]) * (D / 2) + d / 2];
                const uint32_t nib = (d & 1u) ? (b >> 4) : (b & 0xFu);
                v = float(e2m1_d(nib) * e4m3_d(t.s[size_t(ids[r]) * (D / 16) + d / 16])) * t.gscale;
            }
            const uint16_t e = f2bf(v);
            mism += (raw.as<uint16_t>()[r * D + d] != e);
            rowv[d] = bf2f(e);
            ss += rowv[d] * rowv[d];
        }
        const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
        for (uint32_t d = 0; d < D; ++d) {
            ref_n.push_back(rowv[d] * inv);
            got_n.push_back(bf2f(nrm.as<uint16_t>()[r * D + d]));
        }
    }
    report(mism == 0, "embed raw bit-exact vs CPU (incl. ids -1 / 97 -> zeros): %zu mismatches", mism);
    check_tol("embed normed vs FP64 RMSNorm_noscale(1e-5)", got_n, ref_n, {8e-3, 4e-3});
    report(!any_diff(nrm, nrm2, R * D * 2), "embed fused normed == rmsnorm_noscale(raw) bitwise");
    report(any_diff(raw, nrm, R * D * 2), "trap: raw (DFlash-2) differs from normed (target)");
}

// =========================================================================================================
// Test: norms
// =========================================================================================================
std::vector<double> norm_ref(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w, uint32_t rows,
                             uint32_t dim, NormMode mode, double eps) {
    std::vector<double> y(size_t(rows) * dim);
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t d = 0; d < dim; ++d) ss += double(bf2f(x[r * dim + d])) * bf2f(x[r * dim + d]);
        const double inv = 1.0 / std::sqrt(ss / dim + eps);
        for (uint32_t d = 0; d < dim; ++d) {
            const double wf = mode == NormMode::Centered ? 1.0 + bf2f(w[d]) : mode == NormMode::Standard ? bf2f(w[d]) : 1.0;
            y[r * dim + d] = bf2f(x[r * dim + d]) * inv * wf;
        }
    }
    return y;
}

void test_norms() {
    std::printf("[norms] centered (1 + w) / standard w / noscale, eps 1e-5 / 1e-8\n");
    const uint32_t D = 6656, R = 32;
    std::vector<uint16_t> x = rand_bf16(size_t(R) * D, 1.5f);
    // rows 30, 31: tiny magnitude (mean x^2 ~ 1e-8): eps 1e-8 vs 1e-5 differ by ~2x / ~30x
    for (uint32_t d = 0; d < D; ++d) {
        x[30 * D + d] = f2bf(nrand(1e-4f));
        x[31 * D + d] = f2bf(nrand(3e-5f));
    }
    std::vector<uint16_t> w = rand_bf16(D, 0.3f);
    Buf bx = make_buf_from(x), bw = make_buf_from(w);
    const NormMode modes[3] = {NormMode::Centered, NormMode::Standard, NormMode::NoScale};
    const char* mname[3] = {"centered", "standard", "noscale"};
    const float epss[2] = {1e-5f, 1e-8f};
    Buf outs[3][2];
    for (int m = 0; m < 3; ++m)
        for (int e = 0; e < 2; ++e) {
            outs[m][e] = make_buf(R * D * 2);
            fill_sentinel(outs[m][e]);
        }
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        for (int m = 0; m < 3; ++m)
            for (int e = 0; e < 2; ++e) TRY_ST(K().rmsnorm(s, modes[m], bx.view(), bw.view(), outs[m][e].view(), R, D, epss[e]));
        return Status::Ok();
    }));
    for (int m = 0; m < 3; ++m) {
        for (int e = 0; e < 2; ++e) {
            const auto ref = norm_ref(x, w, R, D, modes[m], epss[e]);
            const auto got = bf16_to_d(outs[m][e].as<uint16_t>(), size_t(R) * D);
            check_tol(std::string("rmsnorm ") + mname[m] + (e == 0 ? " eps=1e-5" : " eps=1e-8"), got, ref, {8e-3, 4e-3});
        }
    }
    // eps trap on the tiny rows: GPU(1e-8) must match oracle(1e-8) and be far from oracle(1e-5)
    {
        const auto ref8 = norm_ref(x, w, R, D, NormMode::Centered, 1e-8);
        const auto ref5 = norm_ref(x, w, R, D, NormMode::Centered, 1e-5);
        std::vector<double> g, r8, r5;
        for (uint32_t i = 30 * D; i < 32 * D; ++i) {
            g.push_back(bf2f(outs[0][1].as<uint16_t>()[i]));
            r8.push_back(ref8[i]);
            r5.push_back(ref5[i]);
        }
        const double e8 = rel_l2(g, r8), e5 = rel_l2(g, r5);
        report(e8 < 5e-3 && e5 > 0.3, "trap eps: post-norm eps=1e-8 rows rel_l2 vs oracle(1e-8)=%.2e, vs oracle(1e-5)=%.2e",
               e8, e5);
    }
    report(any_diff(outs[0][0], outs[1][0], R * D * 2), "trap: centered (1 + w) differs from standard w");
    for (int m = 0; m < 3; ++m) {
        rows_exact(std::string("rmsnorm ") + mname[m], R, D * 2,
                   [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& out) {
                       return K().rmsnorm(s, modes[m], bx.from(r0 * D * 2), bw.view(), out, rows, D, 1e-8f);
                   });
    }

    // fused residual add + centered norm (+ next centered norm) == separate kernels, bitwise
    std::vector<uint16_t> h = rand_bf16(size_t(R) * D, 2.0f);
    std::vector<uint16_t> w2 = rand_bf16(D, 0.3f);
    Buf bh = make_buf_from(h), bh2 = make_buf_from(h), bw2 = make_buf_from(w2);
    Buf xn = make_buf(R * D * 2), tmp = make_buf(R * D * 2), xn2 = make_buf(R * D * 2);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().add_rmsnorm(s, bx.view(), bw.view(), bh.view(), R, D, 1e-8f, bw2.view(), xn.view(), 1e-5f));
        TRY_ST(K().rmsnorm(s, NormMode::Centered, bx.view(), bw.view(), tmp.view(), R, D, 1e-8f));
        return Status::Ok();
    }));
    for (size_t i = 0; i < h.size(); ++i) bh2.as<uint16_t>()[i] = f2bf(bf2f(h[i]) + bf2f(tmp.as<uint16_t>()[i]));
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        return K().rmsnorm(s, NormMode::Centered, bh2.view(), bw2.view(), xn2.view(), R, D, 1e-5f);
    }));
    report(!any_diff(bh, bh2, R * D * 2), "add_rmsnorm: h = rb(h + rb(centered(x, 1e-8))) == separate (0-bit)");
    report(!any_diff(xn, xn2, R * D * 2), "add_rmsnorm: next centered(h, 1e-5) == separate (0-bit)");
}

// =========================================================================================================
// Test: act
// =========================================================================================================
void test_act() {
    std::printf("[act] swiglu / attn_gate\n");
    const uint32_t N = 19968, R = 32;
    std::vector<uint16_t> a = rand_bf16(size_t(R) * N, 3.0f), b = rand_bf16(size_t(R) * N, 3.0f);
    Buf ba = make_buf_from(a), bb = make_buf_from(b), y0 = make_buf(R * N * 2), y1 = make_buf(R * N * 2);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().swiglu(s, ba.view(), bb.view(), y0.view(), R, N));
        return K().attn_gate(s, ba.view(), bb.view(), y1.view(), R, N);
    }));
    std::vector<double> r0(a.size()), r1(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        r0[i] = silu_d(bf2f(a[i])) * bf2f(b[i]);
        r1[i] = bf2f(a[i]) * sigmoid_d(bf2f(b[i]));
    }
    check_tol("swiglu silu(g) * u", bf16_to_d(y0.as<uint16_t>(), a.size()), r0, {8e-3, 4e-3});
    check_tol("attn_gate a * sigmoid(G)", bf16_to_d(y1.as<uint16_t>(), a.size()), r1, {8e-3, 4e-3});
    rows_exact("swiglu", R, N * 2, [&](MetalCommandStream& s, uint32_t r0_, uint32_t rows, const BufferView& out) {
        return K().act(s, ActOp::SwiGlu, ba.from(r0_ * N * 2), bb.from(r0_ * N * 2), out, rows, N);
    });
}

// =========================================================================================================
// Test: QK norm + RoPE
// =========================================================================================================
std::vector<double> qk_ref(const std::vector<uint16_t>& x, const std::vector<int32_t>& pos, uint32_t rows,
                           uint32_t heads, QkNorm norm, float scale, bool rope, const std::vector<uint16_t>& w,
                           float theta) {
    float inv_freq[64];
    mg_rope_inv_freq_fp32(theta, inv_freq);
    std::vector<double> y(size_t(rows) * heads * 128);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t o = (size_t(r) * heads + h) * 128;
            double v[128];
            double ss = 0.0;
            for (int d = 0; d < 128; ++d) {
                v[d] = bf2f(x[o + d]);
                ss += v[d] * v[d];
            }
            if (norm != QkNorm::None) {
                const double inv = 1.0 / std::sqrt(ss / 128.0 + 1e-5);
                for (int d = 0; d < 128; ++d) v[d] *= inv * (norm == QkNorm::Weighted ? double(bf2f(w[d])) : 1.0);
            }
            for (int d = 0; d < 128; ++d) v[d] *= scale;
            if (rope) {
                for (int i = 0; i < 64; ++i) {
                    // angle in FP32 exactly as HF (inv_freq FP32, pos * inv_freq FP32), cos / sin in FP64
                    const float ang = float(pos[r]) * inv_freq[i];
                    const double c = std::cos(double(ang)), s = std::sin(double(ang));
                    const double x1 = v[i], x2 = v[i + 64];
                    v[i] = x1 * c - x2 * s;
                    v[i + 64] = x2 * c + x1 * s;
                }
            }
            for (int d = 0; d < 128; ++d) y[o + d] = v[d];
        }
    return y;
}

void test_rope() {
    std::printf("[rope] qk_norm_rope: Q * 3.87, K, NoPE, DFlash-2 weighted\n");
    const uint32_t R = 32, HQ = 32, HK = 2;
    std::vector<uint16_t> q = rand_bf16(size_t(R) * HQ * 128, 2.0f), k = rand_bf16(size_t(R) * HK * 128, 2.0f);
    std::vector<uint16_t> w = rand_bf16(128, 0.5f);
    std::vector<int32_t> pos(R);
    for (uint32_t r = 0; r < R; ++r) pos[r] = int32_t(r < 8 ? r : r < 16 ? 2040 + r : r < 24 ? 100000 + 7 * r : 1048000 + r);
    std::vector<float> invf(64);
    mg_rope_inv_freq_fp32(kMgRopeTheta, invf.data());
    Buf bq = make_buf_from(q), bk = make_buf_from(k), bw = make_buf_from(w), bp = make_buf_from(pos),
        bf = make_buf_from(invf);
    const BufferView fv = bf.view();
    Buf yq = make_buf(q.size() * 2), yk = make_buf(k.size() * 2), yqn = make_buf(q.size() * 2), yq1 = make_buf(q.size() * 2),
        yd = make_buf(q.size() * 2);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().qk_norm_rope(s, bq.view(), yq.view(), bp.view(), R, HQ, QkNorm::NoScale, kMgQkScale, true, fv));
        TRY_ST(K().qk_norm_rope(s, bk.view(), yk.view(), bp.view(), R, HK, QkNorm::NoScale, 1.0f, true, fv));
        TRY_ST(K().qk_norm_rope(s, bq.view(), yqn.view(), bp.view(), R, HQ, QkNorm::NoScale, kMgQkScale, false, fv));
        TRY_ST(K().qk_norm_rope(s, bq.view(), yq1.view(), bp.view(), R, HQ, QkNorm::NoScale, 1.0f, true, fv));
        return K().qk_norm_rope(s, bq.view(), yd.view(), bp.view(), R, HQ, QkNorm::Weighted, 1.0f, true, fv, bw.view());
    }));
    const Tol tol{1.5e-2, 4e-3};
    check_tol("Q RMSNorm_noscale * 3.87 + NeoX(5e5)", bf16_to_d(yq.as<uint16_t>(), q.size()),
              qk_ref(q, pos, R, HQ, QkNorm::NoScale, 3.87f, true, w, 5e5f), tol);
    check_tol("K RMSNorm_noscale + NeoX(5e5)", bf16_to_d(yk.as<uint16_t>(), k.size()),
              qk_ref(k, pos, R, HK, QkNorm::NoScale, 1.0f, true, w, 5e5f), tol);
    check_tol("Q NoPE (full layers) * 3.87", bf16_to_d(yqn.as<uint16_t>(), q.size()),
              qk_ref(q, pos, R, HQ, QkNorm::NoScale, 3.87f, false, w, 5e5f), tol);
    check_tol("DFlash-2 weighted q_norm + NeoX", bf16_to_d(yd.as<uint16_t>(), q.size()),
              qk_ref(q, pos, R, HQ, QkNorm::Weighted, 1.0f, true, w, 5e5f), tol);
    report(any_diff(yq, yq1, q.size() * 2), "trap: qk_scale_factor 3.87 changes Q");
    report(any_diff(yq, yqn, q.size() * 2), "trap: NeoX RoPE vs NoPE differ");
    rows_exact("qk_norm_rope Q", R, HQ * 128 * 2, [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& out) {
        return K().qk_norm_rope(s, bq.from(r0 * HQ * 256), out, bp.from(r0 * 4), rows, HQ, QkNorm::NoScale, kMgQkScale,
                                true, fv);
    });
}

// =========================================================================================================
// Test: softcap + argmax
// =========================================================================================================
void test_head() {
    std::printf("[head] output_multiplier + softcap 20, argmax\n");
    const uint32_t R = 4, N = 202048;
    std::vector<float> lg(size_t(R) * N);
    for (auto& v : lg) v = nrand(40.0f);
    Buf bl = make_buf_from(lg), y = make_buf(lg.size() * 4), y2 = make_buf(lg.size() * 4);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().softcap(s, bl.view(), y.view(), R, N));
        return K().softcap(s, bl.view(), y2.view(), R, N, 1.0f, 20.0f);
    }));
    std::vector<double> ref(lg.size()), got(lg.size());
    for (size_t i = 0; i < lg.size(); ++i) {
        ref[i] = 20.0 * std::tanh(double(lg[i]) * 0.19611613513818404 / 20.0);
        got[i] = y.as<float>()[i];
    }
    check_tol("softcap 20 * tanh(x * 0.19611613513818404 / 20)", got, ref, {1e-6, 1e-6});
    report(any_diff(y, y2, lg.size() * 4), "trap: output_multiplier applied before softcap");

    // argmax: ties -> lowest id, NaN never wins, -inf row
    std::vector<float> a(size_t(R) * N);
    for (auto& v : a) v = nrand(1.0f);
    a[0 * N + 777] = 9.0f;
    a[0 * N + 123] = 9.0f;      // tie -> 123
    a[0 * N + 5] = std::nanf("");
    a[1 * N + 202047] = 7.5f;   // last id
    a[1 * N + 99] = std::nanf("");
    for (uint32_t i = 0; i < N; ++i) a[2 * N + i] = -INFINITY;  // all -inf -> 0
    for (uint32_t i = 0; i < N; ++i) a[3 * N + i] = 3.25f;      // all equal -> 0
    a[3 * N + 0] = std::nanf("");                              // NaN at 0 -> 1
    Buf ba = make_buf_from(a), ids = make_buf(R * 4), vals = make_buf(R * 4);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().argmax(s, ba.view(), R, N, ids.view(), vals.view()); }));
    const int32_t* gi = ids.as<int32_t>();
    report(gi[0] == 123 && gi[1] == 202047 && gi[2] == 0 && gi[3] == 1,
           "argmax lowest-id tiebreak / NaN loses: got {%d, %d, %d, %d} want {123, 202047, 0, 1}", gi[0], gi[1], gi[2],
           gi[3]);
}

// =========================================================================================================
// Test: NVFP4 GEMV
// =========================================================================================================
std::vector<double> gemv_ref(const HostNv& h, const std::vector<uint16_t>& x, uint32_t rows) {
    const std::vector<double> d = dequant(h);
    std::vector<double> y(size_t(rows) * h.n);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t n = 0; n < h.n; ++n) {
            double acc = 0.0;
            const double* wr = &d[size_t(n) * h.k];
            for (uint32_t k = 0; k < h.k; ++k) acc += double(bf2f(x[size_t(r) * h.k + k])) * wr[k];
            y[size_t(r) * h.n + n] = acc;
        }
    return y;
}

void test_gemv() {
    std::printf("[gemv] NVFP4_G16 GEMV R = 1..32\n");
    const uint32_t R = 32;
    struct Shape { uint32_t n, k; };
    const Shape shapes[3] = {{259, 6656}, {67, 19968}, {130, 2048}};
    for (const Shape& sh : shapes) {
        HostNv h = rand_nv(sh.n, sh.k);
        DevNv dh = upload(h);
        std::vector<uint16_t> x = rand_bf16(size_t(R) * sh.k);
        Buf bx = make_buf_from(x), y = make_buf(R * sh.n * 2), yf = make_buf(R * sh.n * 4);
        fill_sentinel(y);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
            TRY_ST(K().nvfp4_gemv(s, bx.view(), R, dh.view(h), y.view()));
            return K().nvfp4_gemv(s, bx.view(), R, dh.view(h), yf.view(), true);
        }));
        const auto ref = gemv_ref(h, x, R);
        char nm[96];
        std::snprintf(nm, sizeof nm, "gemv [%u, %u] R=32 BF16 out", sh.n, sh.k);
        check_tol(nm, bf16_to_d(y.as<uint16_t>(), ref.size()), ref, {8e-3, 4e-3});
        std::vector<double> gf(yf.as<float>(), yf.as<float>() + ref.size());
        std::snprintf(nm, sizeof nm, "gemv [%u, %u] R=32 FP32 out (lm_head)", sh.n, sh.k);
        check_tol(nm, gf, ref, {1e-4, 1e-5});
        std::snprintf(nm, sizeof nm, "gemv [%u, %u]", sh.n, sh.k);
        rows_exact(nm, R, sh.n * 2, [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& out) {
            return K().nvfp4_gemv(s, bx.from(size_t(r0) * sh.k * 2), rows, dh.view(h), out);
        });
    }
    // fused Q + K + V + G (4 matrices sharing X)
    const uint32_t Kd = 6656;
    HostNv m[4] = {rand_nv(512, Kd, 0.011f), rand_nv(256, Kd, 0.017f), rand_nv(256, Kd, 0.013f), rand_nv(512, Kd, 0.019f)};
    DevNv dm[4] = {upload(m[0]), upload(m[1]), upload(m[2]), upload(m[3])};
    std::vector<uint16_t> x = rand_bf16(size_t(R) * Kd);
    Buf bx = make_buf_from(x);
    Buf ys[4], yr[4];
    for (int i = 0; i < 4; ++i) {
        ys[i] = make_buf(R * m[i].n * 2);
        yr[i] = make_buf(R * m[i].n * 2);
    }
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        NvFp4Weight w[4];
        BufferView yv[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = dm[i].view(m[i]);
            yv[i] = ys[i].view();
            TRY_ST(K().nvfp4_gemv(s, bx.view(), R, w[i], yr[i].view()));
        }
        return K().nvfp4_gemv(s, bx.view(), R, 0, w, yv, 4);
    }));
    bool same = true;
    for (int i = 0; i < 4; ++i) same = same && !any_diff(ys[i], yr[i], R * m[i].n * 2);
    report(same, "fused Q+K+V+G GEMV (4 mats) == 4 single GEMVs (0-bit)");
    const auto refg = gemv_ref(m[3], x, R);
    check_tol("fused GEMV G matrix vs FP64", bf16_to_d(ys[3].as<uint16_t>(), refg.size()), refg, {8e-3, 4e-3});
    rows_exact("fused Q+K+V+G GEMV (V slot)", R, 256 * 2,
               [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& out) {
                   NvFp4Weight w[4];
                   BufferView yv[4];
                   for (int i = 0; i < 4; ++i) {
                       w[i] = dm[i].view(m[i]);
                       yv[i] = (i == 2) ? out : ys[i].view();
                   }
                   return K().nvfp4_gemv(s, bx.from(size_t(r0) * Kd * 2), rows, 0, w, yv, 4);
               });
}

// =========================================================================================================
// Test: byte-pair-LUT decode == per-nibble decode, 0-bit (strict GEMV + bf16 NAX), and rows-exact R = 1..32
// =========================================================================================================
void test_fastgemv() {
    std::printf("[fastgemv] byte-pair LUT decode vs per-nibble decode (0-bit)\n");
    const bool saved = K().fast_gemv();
    // every byte value appears in every row, so all 256 table entries are exercised against all x columns
    struct Shape { uint32_t n, k, rows; };
    const Shape shapes[] = {{1, 2048, 1}, {7, 2048, 3}, {259, 6656, 1}, {259, 6656, 9},
                            {67, 19968, 4}, {130, 6656, 31}, {64, 6656, 32}, {513, 2048, 17}};
    int trial = 0;
    size_t bad = 0, cases = 0;
    for (int rep = 0; rep < 4; ++rep) {
        for (const Shape& sh : shapes) {
            HostNv h = rand_nv(sh.n, sh.k, 0.004f + 0.003f * float(rep));
            for (size_t i = 0; i < h.w.size() && i < 256; ++i) h.w[i] = uint8_t(i + uint32_t(trial));
            if (rep == 3) {  // extreme exponents, signed zeros and subnormal scales
                for (auto& v : h.s) v = uint8_t(g_rng() % 0x7Eu) | uint8_t((g_rng() & 1u) << 7);
            }
            DevNv dh = upload(h);
            Buf bx = make_buf_from(rand_bf16(size_t(sh.rows) * sh.k, rep == 2 ? 300.0f : 1.0f));
            for (int f32 = 0; f32 < 2; ++f32) {
                const size_t bytes = size_t(sh.rows) * sh.n * (f32 ? 4u : 2u);
                Buf a = make_buf(bytes), b = make_buf(bytes);
                for (int mode = 0; mode < 2; ++mode) {
                    K().set_fast_gemv(mode != 0);
                    Buf& out = mode != 0 ? b : a;
                    fill_sentinel(out);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                        return K().nvfp4_gemv(s, bx.view(), sh.rows, dh.view(h), out.view(), f32 != 0);
                    }));
                }
                ++cases;
                bad += any_diff(a, b, bytes) ? 1u : 0u;
            }
            if ((sh.k % MG_NAX_BK) == 0) {
                const size_t bytes = size_t(sh.rows) * sh.n * 4u;
                Buf a = make_buf(bytes), b = make_buf(bytes);
                for (int mode = 0; mode < 2; ++mode) {
                    K().set_fast_gemv(mode != 0);
                    Buf& out = mode != 0 ? b : a;
                    fill_sentinel(out);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                        return K().nax_gemm(s, NaxPath::Bf16, bx.view(), sh.k, BufferView{}, dh.view(h), out.view(),
                                            sh.rows, 0, true);
                    }));
                }
                ++cases;
                bad += any_diff(a, b, bytes) ? 1u : 0u;
            }
            ++trial;
        }
    }
    report(bad == 0, "LUT vs per-nibble (strict BF16/FP32 out + bf16 NAX): %zu / %zu cases differ", bad, cases);
    K().set_fast_gemv(true);
    HostNv h = rand_nv(259, 6656);
    DevNv dh = upload(h);
    Buf bx = make_buf_from(rand_bf16(size_t(32) * 6656));
    rows_exact("LUT gemv [259, 6656] FP32", 32, size_t(259) * 4, [&](MetalCommandStream& s, uint32_t r0, uint32_t rows,
                                                                     const BufferView& out) {
        return K().nvfp4_gemv(s, bx.from(size_t(r0) * 6656 * 2), rows, dh.view(h), out, true);
    });
    K().set_fast_gemv(saved);
}

// =========================================================================================================
// Test: C2R1 register-ALU NVFP4 decode == byte-pair LUT decode, 0-bit, every row-block kernel
// =========================================================================================================
void test_alugemv() {
    std::printf("[alugemv] register-ALU decode vs byte-pair LUT (0-bit)\n");
    const bool saved_fast = K().fast_gemv(), saved_alu = K().alu_gemv();
    K().set_fast_gemv(true);
    std::mt19937_64 rng(0xC2A11ULL);
    size_t bad = 0, cases = 0;
    const uint32_t row_counts[] = {1, 2, 4, 5, 8, 16, 31, 32};
    for (int trial = 0; trial < 6; ++trial) {
        const uint32_t k = (trial % 3 == 0) ? 6656u : (trial % 3 == 1 ? 2048u : 19968u);
        const uint32_t n_mats = 1u + uint32_t(trial % 4);
        HostNv h[4];
        DevNv dh[4];
        NvFp4Weight w[4];
        for (uint32_t i = 0; i < n_mats; ++i) {
            h[i] = rand_nv(1u + uint32_t(rng() % 300u), k);
            for (auto& v : h[i].w) v = uint8_t(rng());  // all 256 packed bytes, incl. the -0 nibble
            if (trial >= 3) {  // extreme / subnormal / signed-zero scales
                for (auto& v : h[i].s) v = uint8_t(uint8_t(rng() % 0x7Eu) | uint8_t((rng() & 1u) << 7));
            }
            dh[i] = upload(h[i]);
            w[i] = dh[i].view(h[i]);
        }
        for (uint32_t rows : row_counts) {
            Buf bx = make_buf_from(rand_bf16(size_t(rows) * k, trial == 2 ? 300.0f : 1.0f));
            for (int f32 = 0; f32 < 2; ++f32) {
                Buf out[2][4];
                for (int mode = 0; mode < 2; ++mode) {
                    BufferView yv[4];
                    for (uint32_t i = 0; i < n_mats; ++i) {
                        out[mode][i] = make_buf(size_t(rows) * h[i].n * (f32 ? 4u : 2u));
                        fill_sentinel(out[mode][i]);
                        yv[i] = out[mode][i].view();
                    }
                    K().set_alu_gemv(mode != 0);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                        return K().nvfp4_gemv(s, bx.view(), rows, 0, w, yv, n_mats, f32 != 0);
                    }));
                }
                for (uint32_t i = 0; i < n_mats; ++i) {
                    ++cases;
                    bad += any_diff(out[0][i], out[1][i], size_t(rows) * h[i].n * (f32 ? 4u : 2u)) ? 1u : 0u;
                }
            }
        }
    }
    report(bad == 0, "ALU vs LUT GEMV (R = 1..32, BF16/FP32, 1..4 mats): %zu / %zu cases differ", bad, cases);
    K().set_fast_gemv(saved_fast);
    K().set_alu_gemv(saved_alu);
}

// =========================================================================================================
// Test: premise of tree early rejection. The head recomputed on (a) a gathered column subset and (b) a compacted row
// subset must reproduce the full [R, V] head, for both verify paths (strict GEMV and bf16 NAX).
// =========================================================================================================
void test_subhead() {
    std::printf("[subhead] gathered columns / compacted rows == full head\n");
    const uint32_t V = 2048 + 37, H = 6656;
    HostNv head = rand_nv(V, H, 0.01f);
    DevNv dh = upload(head);
    for (const uint32_t R : {4u, 9u, 16u, 17u, 31u}) {
        const std::vector<uint16_t> x = rand_bf16(size_t(R) * H);
        std::vector<uint32_t> cols, rows;
        for (uint32_t i = 0; i < 61; ++i) cols.push_back(uint32_t(g_rng() % V));
        for (uint32_t r = 0; r < R; ++r) {
            if (r == 0 || g_rng() % 3u != 0u) rows.push_back(r);
        }
        HostNv sub = head;
        sub.n = uint32_t(cols.size());
        sub.w.clear();
        sub.s.clear();
        for (const uint32_t c : cols) {
            sub.w.insert(sub.w.end(), head.w.begin() + size_t(c) * H / 2, head.w.begin() + size_t(c + 1) * H / 2);
            sub.s.insert(sub.s.end(), head.s.begin() + size_t(c) * H / 16, head.s.begin() + size_t(c + 1) * H / 16);
        }
        DevNv ds = upload(sub);
        std::vector<uint16_t> xc;
        for (const uint32_t r : rows) xc.insert(xc.end(), x.begin() + size_t(r) * H, x.begin() + size_t(r + 1) * H);
        Buf bx = make_buf_from(x), bxc = make_buf_from(xc);
        for (int nax = 0; nax < 2; ++nax) {
            const uint32_t M = uint32_t(rows.size());
            Buf full = make_buf(size_t(R) * V * 4), gath = make_buf(size_t(R) * sub.n * 4), comp = make_buf(size_t(M) * V * 4);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                auto lin = [&](const Buf& in, uint32_t m, const HostNv& h, const DevNv& d, const Buf& out) {
                    if (nax == 0) return K().nvfp4_gemv(s, in.view(), m, d.view(h), out.view(), true);
                    return K().nax_gemm(s, NaxPath::Bf16, in.view(), H, BufferView{}, d.view(h), out.view(), m, 0, true);
                };
                TRY_ST(lin(bx, R, head, dh, full));
                TRY_ST(lin(bx, R, sub, ds, gath));
                return lin(bxc, M, head, dh, comp);
            }));
            double dg = 0.0, dc = 0.0;
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t j = 0; j < sub.n; ++j) {
                    dg = std::max(dg, std::fabs(double(gath.as<float>()[r * sub.n + j]) - full.as<float>()[r * V + cols[j]]));
                }
            }
            for (uint32_t i = 0; i < M; ++i) {
                dc += std::memcmp(comp.as<float>() + size_t(i) * V, full.as<float>() + size_t(rows[i]) * V, V * 4) != 0;
            }
            report(dg == 0.0 && dc == 0.0, "%s R=%u->%u: gathered columns max|diff|=%.3e, compacted rows differing=%.0f",
                   nax ? "bf16 NAX" : "strict GEMV", R, M, dg, dc);
        }
    }
}

// =========================================================================================================
// Test: NVFP4 NAX GEMM (all paths) + range guard
// =========================================================================================================
const char* path_name(NaxPath p) {
    switch (p) {
        case NaxPath::F4G16: return "f4g16 (half x fp4_e2m1, K=16 runs)";
        case NaxPath::F4M32: return "f4m32 (half x fp4_e2m1, masked K=32)";
        case NaxPath::H16: return "h16 (dequant->half, half x half)";
        case NaxPath::Bf16: return "bf16 (dequant->bfloat, bfloat x bfloat)";
    }
    return "?";
}

const NaxPath kPaths[4] = {NaxPath::F4G16, NaxPath::F4M32, NaxPath::H16, NaxPath::Bf16};

void test_nax() {
    std::printf("[nax] NVFP4 NAX GEMM paths vs FP64 + range guard\n");
    struct Case { uint32_t m, n, k; };
    const Case cases[4] = {{16, 256, 512}, {37, 200, 6656}, {100, 130, 1024}, {64, 64, 2048}};
    for (const Case& c : cases) {
        HostNv h = rand_nv(c.n, c.k);
        DevNv dh = upload(h);
        std::vector<uint16_t> x = rand_bf16(size_t(c.m) * c.k);
        Buf bx = make_buf_from(x), xh = make_buf(size_t(c.m) * c.k * 2), rs = make_buf(c.m * 4);
        const auto ref = gemv_ref(h, x, c.m);
        for (NaxPath p : kPaths) {
            Buf y = make_buf(size_t(c.m) * c.n * 2);
            fill_sentinel(y);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return K().nvfp4_prefill(s, p, bx.view(), c.m, 0, dh.view(h), y.view(), xh.view(), rs.view());
            }));
            char nm[160];
            std::snprintf(nm, sizeof nm, "nax %s M=%u [%u, %u]", path_name(p), c.m, c.n, c.k);
            check_tol(nm, bf16_to_d(y.as<uint16_t>(), ref.size()), ref, {8e-3, 4e-3});
        }
    }
    // Tile reuse (m >= 128): bit-identical to the bm64 kernel, BF16 and FP32 outputs, MG15 shapes, partial tiles.
    {
        const Case rc[] = {{128, 19968, 6656}, {300, 6656, 19968}, {257, 8192, 6656}, {1024, 6656, 8192},
                           {129, 200, 1024}, {161, 64, 64}, {500, 130, 2048}};
        for (const Case& c : rc) {
            HostNv h = rand_nv(c.n, c.k);
            DevNv dh = upload(h);
            std::vector<uint16_t> x = rand_bf16(size_t(c.m) * c.k);
            Buf bx = make_buf_from(x);
            for (bool f32 : {false, true}) {
                const size_t bytes = size_t(c.m) * c.n * (f32 ? 4u : 2u);
                Buf a = make_buf(bytes), b = make_buf(bytes);
                fill_sentinel(a);
                fill_sentinel(b);
                for (bool reuse : {false, true}) {
                    g_gpu->k.set_tile_reuse(reuse);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        return K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, dh.view(h),
                                            (reuse ? b : a).view(), c.m, 0, f32);
                    }));
                }
                report(std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), bytes) == 0,
                       "tile reuse == bm64 bitwise M=%u [%u, %u] %s", c.m, c.n, c.k, f32 ? "f32" : "bf16");
                // Wave 9 BM=256 vs BM=128 explicit 0-bit bitwise check for m >= 256
                if (c.m >= 256) {
                    Buf b128 = make_buf(bytes), b256 = make_buf(bytes);
                    fill_sentinel(b128);
                    fill_sentinel(b256);
                    g_gpu->k.set_tile_reuse(true);
                    g_gpu->k.set_bm256(false);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        return K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, dh.view(h),
                                            b128.view(), c.m, 0, f32);
                    }));
                    g_gpu->k.set_bm256(true);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        return K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, dh.view(h),
                                            b256.view(), c.m, 0, f32);
                    }));
                    g_gpu->k.set_bm256(false);
                    report(std::memcmp(b128.as<uint8_t>(), b256.as<uint8_t>(), bytes) == 0,
                           "W9 bm256 == bm128 bitwise M=%u [%u, %u] %s", c.m, c.n, c.k, f32 ? "f32" : "bf16");
                }
                // FP64 reference on a row prefix (tail rows covered by the bitwise check above)
                if (!f32 && c.n <= 256) {
                    const auto ref = gemv_ref(h, x, c.m);
                    check_tol("tile reuse vs FP64", bf16_to_d(b.as<uint16_t>(), ref.size()), ref, {8e-3, 4e-3});
                }
            }
        }
    }
    // Wave 10 ALU decode vs byte-pair LUT (both bm128 reuse kernels) with every packed byte value and every finite
    // E4M3 scale code in the weights, plus partial M / N tiles.
    {
        const Case ac[] = {{128, 64, 512}, {131, 70, 1024}, {300, 200, 2048}};
        for (const Case& c : ac) {
            HostNv h = rand_nv(c.n, c.k);
            for (size_t i = 0; i < h.w.size(); ++i) h.w[i] = uint8_t((i * 37u + i / 256u) & 0xFFu);
            for (size_t i = 0; i < h.s.size(); ++i) {
                const uint8_t code = uint8_t((i * 11u + i / 256u) & 0xFFu);
                h.s[i] = (code & 0x7Fu) == 0x7Fu ? uint8_t(code - 1u) : code;  // skip the two NaN codes
            }
            DevNv dh = upload(h);
            std::vector<uint16_t> x = rand_bf16(size_t(c.m) * c.k);
            Buf bx = make_buf_from(x);
            for (bool f32 : {false, true}) {
                const size_t bytes = size_t(c.m) * c.n * (f32 ? 4u : 2u);
                Buf lut = make_buf(bytes), alu = make_buf(bytes);
                fill_sentinel(lut);
                fill_sentinel(alu);
                const bool was = K().alu_db();
                for (bool on : {false, true}) {
                    g_gpu->k.set_alu_db(on);
                    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                        return K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, dh.view(h),
                                            (on ? alu : lut).view(), c.m, 0, f32);
                    }));
                }
                g_gpu->k.set_alu_db(was);
                report(std::memcmp(lut.as<uint8_t>(), alu.as<uint8_t>(), bytes) == 0,
                       "W10 ALU decode == LUT decode bitwise M=%u [%u, %u] %s", c.m, c.n, c.k, f32 ? "f32" : "bf16");
            }
        }
    }
    // Wave 9 fused `gate + up + SwiGLU` NAX (`mg_nvfp4_nax_swiglu_reuse_bm128`) vs unfused NAX & FP64 oracle
    // + 0-bit pass-grid chunk-invariance across M = 32, 96, 160, 256!
    {
        const Case sc_cases[] = {{32, 19968, 6656}, {96, 19968, 6656}, {128, 19968, 6656},
                                 {256, 19968, 6656}, {129, 200, 1024}, {257, 130, 512}};
        for (const Case& c : sc_cases) {
            HostNv h_gate = rand_nv(c.n, c.k, 0.0117f);
            HostNv h_up   = rand_nv(c.n, c.k, 0.0131f);
            DevNv  d_gate = upload(h_gate);
            DevNv  d_up   = upload(h_up);
            std::vector<uint16_t> x = rand_bf16(size_t(c.m) * c.k);
            // Inject a large-magnitude row so some gate logits hit < -88 (tests fast-math exp(-g) Inf safety!)
            for (uint32_t k = 0; k < c.k; ++k) x[k] = f2bf((k & 1u) ? -30.0f : 30.0f);
            Buf bx = make_buf_from(x);
            const size_t bytes = size_t(c.m) * c.n * 2u;
            Buf y_fused = make_buf(bytes), y_unfused = make_buf(bytes), mg = make_buf(bytes), mu = make_buf(bytes);
            fill_sentinel(y_fused);
            fill_sentinel(y_unfused);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                TRY_ST(K().nax_swiglu(s, bx.view(), c.m, 0, d_gate.view(h_gate), d_up.view(h_up), y_fused.view()));
                TRY_ST(K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, d_gate.view(h_gate), mg.view(), c.m));
                TRY_ST(K().nax_gemm(s, NaxPath::Bf16, bx.view(), 0, BufferView{}, d_up.view(h_up), mu.view(), c.m));
                bar(s);
                return K().swiglu(s, mg.view(), mu.view(), y_unfused.view(), c.m, c.n);
            }));
            char nm[160];
            std::snprintf(nm, sizeof nm, "W9 nax_swiglu vs unfused NAX M=%u [%u, %u]", c.m, c.n, c.k);
            check_tol(nm, bf16_to_d(y_fused.as<uint16_t>(), size_t(c.m) * c.n),
                      bf16_to_d(y_unfused.as<uint16_t>(), size_t(c.m) * c.n), {8e-3, 4e-3});
            if (c.m == 256) {
                Buf y_c32 = make_buf(bytes), y_c96 = make_buf(bytes);
                fill_sentinel(y_c32);
                fill_sentinel(y_c96);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
                    for (uint32_t r0 = 0; r0 < c.m; r0 += 32u) {
                        TRY_ST(K().nax_swiglu(s, bx.from(size_t(r0) * c.k * 2u), 32u, 0,
                                              d_gate.view(h_gate), d_up.view(h_up),
                                              y_c32.from(size_t(r0) * c.n * 2u)));
                    }
                    TRY_ST(K().nax_swiglu(s, bx.view(), 96u, 0, d_gate.view(h_gate), d_up.view(h_up), y_c96.view()));
                    return K().nax_swiglu(s, bx.from(96ull * c.k * 2u), 160u, 0, d_gate.view(h_gate), d_up.view(h_up),
                                          y_c96.from(96ull * c.n * 2u));
                }));
                report(std::memcmp(y_fused.as<uint8_t>(), y_c32.as<uint8_t>(), bytes) == 0 &&
                           std::memcmp(y_fused.as<uint8_t>(), y_c96.as<uint8_t>(), bytes) == 0,
                       "W9 nax_swiglu 0-bit chunk-invariance (256 == 8x32 == 96+160) [%u, %u]", c.n, c.k);
            }
            if (c.n <= 256) {
                const auto rg = gemv_ref(h_gate, x, c.m);
                const auto ru = gemv_ref(h_up, x, c.m);
                std::vector<double> ref(rg.size());
                for (size_t i = 0; i < ref.size(); ++i) ref[i] = silu_d(rg[i]) * ru[i];
                std::snprintf(nm, sizeof nm, "W9 nax_swiglu vs FP64 oracle M=%u [%u, %u]", c.m, c.n, c.k);
                check_tol(nm, bf16_to_d(y_fused.as<uint16_t>(), ref.size()), ref, {8e-3, 4e-3});
            }
        }
    }
    // Range guard: rows with |x| > 65504 (65280 = largest BF16 <= 65504; 65504 itself RNE-rounds to BF16 65536;
    // 1e6, 1e30, 1e38 (largest that keeps the exact FP32 product finite)).
    {
        const uint32_t M = 8, N = 128, Kd = 512;
        HostNv h = rand_nv(N, Kd);
        DevNv dh = upload(h);
        std::vector<uint16_t> x = rand_bf16(size_t(M) * Kd);
        const float big[M] = {65280.0f, 1.0e6f, 1.0e30f, 1.0e38f, 70000.0f, 1.0f, 2.0e5f, 65504.0f};
        for (uint32_t r = 0; r < M; ++r) {
            x[size_t(r) * Kd + 3] = f2bf(big[r]);
            x[size_t(r) * Kd + 300] = f2bf(-big[r] * 0.5f);
        }
        Buf bx = make_buf_from(x), xh = make_buf(size_t(M) * Kd * 2), rs = make_buf(M * 4);
        const auto ref = gemv_ref(h, x, M);
        for (NaxPath p : kPaths) {
            Buf y = make_buf(size_t(M) * N * 2);
            fill_sentinel(y);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return K().nvfp4_prefill(s, p, bx.view(), M, 0, dh.view(h), y.view(), xh.view(), rs.view());
            }));
            // per-row relative check (rows span 1e0 .. 1e38). The bf16 fallback accumulates x * (e2m1 * e4m3) before
            // the FP32 gscale epilogue, so |x| * 2688 must stay < FP32 max (|x| < ~1.2e35): its 1e38 row is out of
            // contract and skipped (the half paths prescale by 2^-e and cover it).
            bool ok = true;
            double worst = 0.0;
            for (uint32_t r = 0; r < M; ++r) {
                if (p == NaxPath::Bf16 && r == 3) continue;
                std::vector<double> g, rr;
                for (uint32_t n = 0; n < N; ++n) {
                    g.push_back(bf2f(y.as<uint16_t>()[r * N + n]));
                    rr.push_back(ref[r * N + n]);
                }
                const TolResult t = measure_tol(g, rr, {8e-3, 4e-3});
                worst = std::max(worst, t.rel);
                ok = ok && t.ok;
            }
            report(ok, "range guard |x| up to 1e38: %s worst row rel_l2=%.3e", path_name(p), worst);
        }
        // rscale must be exact powers of two: 1 for amax <= 65504
        const float* r = rs.as<float>();
        report(r[0] == 1.0f && r[5] == 1.0f && r[7] == 4.0f && r[1] > 1.0f && r[3] > 1.0f,
               "range guard rscale: 65280 / 1 -> 1, bf16(65504) = 65536 -> %g, 1e6 -> %g, 1e38 -> %g", double(r[7]),
               double(r[1]), double(r[3]));
        // negative control: force e = 0 (no prescale) on the 1e6 row -> half overflow saturates (clamped to 65504)
        Buf y = make_buf(size_t(M) * N * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
            TRY_ST(K().nax_act_half(s, bx.view(), M, Kd, 0, xh.view(), 0, rs.view(), 0));
            bar(s);
            return K().nax_gemm(s, NaxPath::H16, xh.view(), 0, rs.view(), dh.view(h), y.view(), M);
        }));
        std::vector<double> g, rr;
        for (uint32_t n = 0; n < N; ++n) {
            g.push_back(bf2f(y.as<uint16_t>()[1 * N + n]));
            rr.push_back(ref[1 * N + n]);
        }
        report(rel_l2(g, rr) > 1e-2, "negative control: unguarded half cast of |x| = 1e6 is wrong (rel_l2=%.3e)",
               rel_l2(g, rr));
    }
}

// =========================================================================================================
// Attention helpers
// =========================================================================================================
struct KvPool {
    uint32_t hkv = 2, page_tokens = 32, n_pages = 0;
    std::vector<int32_t> page_table;
    std::vector<uint16_t> k, v;
    Buf bk, bv, bpt;
    size_t addr(uint32_t pos, uint32_t kvh) const {
        const size_t page = size_t(page_table[pos / page_tokens]);
        return ((page * page_tokens + pos % page_tokens) * hkv + kvh) * 128;
    }
};

KvPool make_pool(uint32_t tokens, uint32_t hkv, uint32_t page_tokens) {
    KvPool p;
    p.hkv = hkv;
    p.page_tokens = page_tokens;
    p.n_pages = (tokens + page_tokens - 1) / page_tokens + 1;
    p.page_table.resize(p.n_pages);
    std::iota(p.page_table.begin(), p.page_table.end(), 0);
    std::shuffle(p.page_table.begin(), p.page_table.end(), g_rng);
    const size_t n = size_t(p.n_pages) * page_tokens * hkv * 128;
    p.k = rand_bf16(n, 1.0f);
    p.v = rand_bf16(n, 1.0f);
    p.bk = make_buf_from(p.k);
    p.bv = make_buf_from(p.v);
    p.bpt = make_buf_from(p.page_table);
    return p;
}

// FP64 attention for one (row, head) over an explicit key-slot list.
void attn_ref_row(const KvPool& kv, const uint16_t* q, const std::vector<uint32_t>& slots, uint32_t kvh, double scale,
                  double* out) {
    std::vector<double> sc(slots.size());
    double mx = -1e300;
    for (size_t i = 0; i < slots.size(); ++i) {
        const size_t a = kv.addr(slots[i], kvh);
        double d = 0.0;
        for (int j = 0; j < 128; ++j) d += double(bf2f(q[j])) * bf2f(kv.k[a + j]);
        sc[i] = d * scale;
        mx = std::max(mx, sc[i]);
    }
    double l = 0.0;
    for (auto& s : sc) {
        s = std::exp(s - mx);
        l += s;
    }
    for (int j = 0; j < 128; ++j) out[j] = 0.0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const size_t a = kv.addr(slots[i], kvh);
        for (int j = 0; j < 128; ++j) out[j] += sc[i] * bf2f(kv.v[a + j]);
    }
    for (int j = 0; j < 128; ++j) out[j] /= l;
}

std::vector<uint32_t> range_slots(uint32_t lo, uint32_t hi) {
    std::vector<uint32_t> s;
    for (uint32_t i = lo; i <= hi; ++i) s.push_back(i);
    return s;
}

uint32_t win_lo(uint32_t base, uint32_t window) { return (window > 0 && base + 1 > window) ? base - (window - 1) : 0; }

// =========================================================================================================
// Test: attention decode + tree verify
// =========================================================================================================
void test_attn() {
    std::printf("[attn] decode SWA-2048 / full, flat32 tree verify\n");
    const uint32_t pos0 = 2060, R = 32;
    for (uint32_t hkv : {2u, 8u}) {
        const uint32_t HQ = 32;
        KvPool kv = make_pool(pos0 + R + 8, hkv, 32);
        std::vector<uint16_t> q = rand_bf16(size_t(R) * HQ * 128, 1.5f);
        Buf bq = make_buf_from(q);
        std::vector<int32_t> pos(R);
        std::vector<uint32_t> chain(R);
        for (uint32_t t = 0; t < R; ++t) {
            pos[t] = int32_t(pos0 + t);
            chain[t] = (t == 31) ? 0xFFFFFFFFu : ((1u << (t + 1)) - 1u);
        }
        Buf bpos = make_buf_from(pos), bmask = make_buf_from(chain);
        for (uint32_t window : {kMgSlidingWindow, 0u}) {
            AttnArgs a;
            a.q = bq.view();
            a.k_pool = kv.bk.view();
            a.v_pool = kv.bv.view();
            a.page_table = kv.bpt.view();
            a.positions = bpos.view();
            a.masks = bmask.view();
            a.rows = R;
            a.hq = HQ;
            a.hkv = hkv;
            a.pos0 = pos0;
            a.window = window;
            a.page_tokens = kv.page_tokens;
            Buf out = make_buf(size_t(R) * HQ * 256);
            fill_sentinel(out);
            a.out = out.view();
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); }));
            std::vector<double> ref(size_t(R) * HQ * 128);
            for (uint32_t t = 0; t < R; ++t) {
                const auto slots = range_slots(win_lo(pos0 + t, window), pos0 + t);
                for (uint32_t h = 0; h < HQ; ++h)
                    attn_ref_row(kv, &q[(size_t(t) * HQ + h) * 128], slots, h / (HQ / hkv), kMgAttnScale,
                                 &ref[(size_t(t) * HQ + h) * 128]);
            }
            char nm[128];
            std::snprintf(nm, sizeof nm, "attn decode Hq=32 Hkv=%u %s pos %u..%u vs FP64", hkv,
                          window ? "SWA-2048" : "full causal", pos0, pos0 + R - 1);
            check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, {6e-3, 3e-3});
            // rows-exact: multi-row (use_mask = 0) and chain tree verify (use_mask = 1) vs R = 1 decode
            for (int tree = 0; tree < 2; ++tree) {
                std::snprintf(nm, sizeof nm, "attn %s Hkv=%u %s", tree ? "flat32 chain-tree verify" : "multi-row decode",
                              hkv, window ? "SWA" : "full");
                rows_exact(nm, R, HQ * 256, [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& o) {
                    AttnArgs b = a;
                    b.q = bq.from(size_t(r0) * HQ * 256);
                    b.positions = bpos.from(r0 * 4);
                    b.out = o;
                    b.rows = rows;
                    if (rows == 1) {
                        b.use_mask = false;  // the R = 1 reference is a plain decode at pos0 + r0
                    } else {
                        b.use_mask = tree != 0;
                        b.masks = bmask.view();
                    }
                    return K().attn_decode(s, b);
                });
            }
        }
        // SWA vs full differ for pos > 2047
        // branching tree vs FP64 oracle
        {
            const int parent[12] = {-1, 0, 0, 1, 1, 2, 3, 3, 5, 6, 8, 4};
            const uint32_t T = 12;
            std::vector<uint32_t> masks(T);
            std::vector<int32_t> tpos(T);
            std::vector<uint32_t> depth(T);
            for (uint32_t j = 0; j < T; ++j) {
                masks[j] = (parent[j] < 0 ? 0u : masks[uint32_t(parent[j])]) | (1u << j);
                depth[j] = parent[j] < 0 ? 0u : depth[uint32_t(parent[j])] + 1u;
                tpos[j] = int32_t(pos0 + depth[j]);
            }
            Buf bm = make_buf_from(masks), bp = make_buf_from(tpos), out = make_buf(size_t(T) * HQ * 256);
            AttnArgs a;
            a.q = bq.view();
            a.k_pool = kv.bk.view();
            a.v_pool = kv.bv.view();
            a.page_table = kv.bpt.view();
            a.positions = bp.view();
            a.masks = bm.view();
            a.use_mask = true;
            a.rows = T;
            a.hq = HQ;
            a.hkv = hkv;
            a.pos0 = pos0;
            a.window = kMgSlidingWindow;
            a.page_tokens = kv.page_tokens;
            a.out = out.view();
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); }));
            std::vector<double> ref(size_t(T) * HQ * 128);
            for (uint32_t j = 0; j < T; ++j) {
                auto slots = range_slots(win_lo(uint32_t(tpos[j]), kMgSlidingWindow), pos0 - 1);
                for (uint32_t b = 0; b < T; ++b)
                    if ((masks[j] >> b) & 1u) slots.push_back(pos0 + b);
                for (uint32_t h = 0; h < HQ; ++h)
                    attn_ref_row(kv, &q[(size_t(j) * HQ + h) * 128], slots, h / (HQ / hkv), kMgAttnScale,
                                 &ref[(size_t(j) * HQ + h) * 128]);
            }
            char nm[96];
            std::snprintf(nm, sizeof nm, "branching tree verify (12 nodes) Hkv=%u vs FP64", hkv);
            check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, {6e-3, 3e-3});
        }
    }
    // kv_append round trip
    {
        KvPool kv = make_pool(256, 2, 32);
        const uint32_t Rr = 5;
        std::vector<uint16_t> ks = rand_bf16(Rr * 256), vs = rand_bf16(Rr * 256);
        std::vector<int32_t> ps = {3, 77, 128, 200, 255};
        Buf bks = make_buf_from(ks), bvs = make_buf_from(vs), bps = make_buf_from(ps);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().kv_append(s, bks.view(), bvs.view(), kv.bk.view(), kv.bv.view(), kv.bpt.view(), bps.view(), Rr, 2, 32);
        }));
        size_t mism = 0;
        for (uint32_t r = 0; r < Rr; ++r)
            for (uint32_t h = 0; h < 2; ++h)
                for (uint32_t d = 0; d < 128; ++d) {
                    const size_t a = kv.addr(uint32_t(ps[r]), h) + d;
                    mism += kv.bk.as<uint16_t>()[a] != ks[r * 256 + h * 128 + d];
                    mism += kv.bv.as<uint16_t>()[a] != vs[r * 256 + h * 128 + d];
                }
        report(mism == 0, "kv_append into shuffled paged pool: %zu mismatches", mism);
    }
}

// =========================================================================================================
// Test: C2R1 GQA-grouped decode / tree verify == per-head kernel, 0-bit
// =========================================================================================================
void test_gqa_attn() {
    std::printf("[gqa] grouped-head attention vs per-head kernel (0-bit)\n");
    const bool saved = K().gqa_attn();
    K().set_gqa_attn(true);
    K().set_gqa_ht_cap(0);
    report(K().attn_heads_per_tg(1, 32, 2) == 4 && K().attn_heads_per_tg(8, 32, 2) == 8 &&
               K().attn_heads_per_tg(32, 32, 2) == 8 && K().attn_heads_per_tg(32, 32, 8) == 4 &&
               K().attn_heads_per_tg(1, 4, 2) == 2 && K().attn_heads_per_tg(1, 2, 2) == 1,
           "heads-per-threadgroup policy");
    const bool saved_tr2 = K().gqa_tr2();
    K().set_gqa_tr2(true);
    report(K().attn_uses_tr2(2, 32, 2) && K().attn_uses_tr2(31, 32, 8) && !K().attn_uses_tr2(1, 32, 2) &&
               !K().attn_uses_tr2(16, 4, 2),
           "two-row tile policy");
    std::mt19937_64 rng(0xC26A0ULL);
    size_t bad = 0, cases = 0;
    const uint32_t pos0 = 2060, HQ = 32;
    for (uint32_t hkv : {2u, 8u}) {
        KvPool kv = make_pool(pos0 + 40, hkv, 32);
        for (int trial = 0; trial < 40; ++trial) {
            const uint32_t rows = trial < 4 ? (trial == 0 ? 1u : trial == 1 ? 2u : trial == 2 ? 9u : 32u)
                                            : 1u + uint32_t(rng() % 32u);
            const bool tree = (trial % 2) == 1;
            // small windows put the two rows of a tile many keys apart (and let the window start inside the tree)
            const uint32_t window = trial >= 30 ? 3u + uint32_t(rng() % 40u) : ((trial % 4) < 2 ? kMgSlidingWindow : 0u);
            // short contexts too: fewer keys than the 8 partials leaves some of them empty; 2040.. puts the window
            // edge between rows of one tile
            const uint32_t p0 = trial % 7 == 6 ? uint32_t(rng() % 4u)
                                               : (trial >= 14 && trial < 22 ? 2040u + uint32_t(rng() % 12u) : pos0);
            std::vector<uint16_t> q = rand_bf16(size_t(rows) * HQ * 128, trial % 5 == 4 ? 6.0f : 1.5f);
            std::vector<int32_t> pos(rows);
            std::vector<uint32_t> masks(rows), depth(rows);
            for (uint32_t t = 0; t < rows; ++t) {  // random ancestor-closed tree
                const int parent = t == 0 ? -1 : int(rng() % t);
                masks[t] = (parent < 0 ? 0u : masks[uint32_t(parent)]) | (1u << t);
                depth[t] = parent < 0 ? 0u : depth[uint32_t(parent)] + 1u;
                pos[t] = int32_t(p0 + (tree ? depth[t] : t));
            }
            Buf bq = make_buf_from(q), bpos = make_buf_from(pos), bmask = make_buf_from(masks);
            AttnArgs a;
            a.q = bq.view();
            a.k_pool = kv.bk.view();
            a.v_pool = kv.bv.view();
            a.page_table = kv.bpt.view();
            a.positions = bpos.view();
            a.masks = bmask.view();
            a.use_mask = tree;
            a.rows = rows;
            a.hq = HQ;
            a.hkv = hkv;
            a.pos0 = p0;
            a.window = window;
            a.page_tokens = kv.page_tokens;
            Buf ref = make_buf(size_t(rows) * HQ * 256);
            fill_sentinel(ref);
            a.out = ref.view();
            K().set_gqa_attn(false);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); }));
            K().set_gqa_attn(true);
            for (uint32_t cap : {0u, 2u, 4u, 8u, 16u}) {
                K().set_gqa_ht_cap(cap);
                Buf out = make_buf(size_t(rows) * HQ * 256);
                fill_sentinel(out);
                a.out = out.view();
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); }));
                ++cases;
                bad += any_diff(ref, out, size_t(rows) * HQ * 256) ? 1u : 0u;
            }
            K().set_gqa_ht_cap(0);
            // cap 0 above took the two-row tile; cover the one-row policy kernel too
            K().set_gqa_tr2(false);
            Buf one = make_buf(size_t(rows) * HQ * 256);
            fill_sentinel(one);
            a.out = one.view();
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); }));
            ++cases;
            bad += any_diff(ref, one, size_t(rows) * HQ * 256) ? 1u : 0u;
            K().set_gqa_tr2(true);
        }
    }
    report(bad == 0, "GQA vs per-head attention (SWA/full, causal/tree, R = 1..32, HT 2..16): %zu / %zu cases differ",
           bad, cases);
    K().set_gqa_attn(saved);
    K().set_gqa_tr2(saved_tr2);
}

// =========================================================================================================
// Test: rows with no visible key give 0 (not NaN) and negative positions act as 0, on every decode attention kernel
// =========================================================================================================
void test_attn_empty_rows() {
    std::printf("[empty] masked-empty rows / negative positions, per-head and grouped kernels\n");
    const bool saved = K().gqa_attn(), saved_tr2 = K().gqa_tr2();
    std::mt19937_64 rng(0x5EC3B004ULL);
    const uint32_t HQ = 32;
    size_t diff = 0, nans = 0, nonzero = 0, cases = 0;
    for (uint32_t hkv : {2u, 8u}) {
        KvPool kv = make_pool(512, hkv, 32);
        for (int trial = 0; trial < 60; ++trial) {
            const uint32_t rows = trial == 0 ? 1u : 2u + uint32_t(rng() % 31u);
            const bool tree = (trial % 3) != 2;
            const uint32_t window = (trial % 2) ? 0u : 3u + uint32_t(rng() % 40u);
            const uint32_t p0 = (trial % 4) < 2 ? 0u : 100u + uint32_t(rng() % 100u);
            std::vector<uint16_t> q = rand_bf16(size_t(rows) * HQ * 128, 1.5f);
            std::vector<int32_t> pos(rows), pos_nn(rows);
            std::vector<uint32_t> masks(rows);
            std::vector<bool> empty(rows, false);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint64_t kind = rng() % 4u;
                pos[r] = kind == 0 ? -1 - int32_t(rng() % 1000u) : kind == 1 ? INT32_MIN : int32_t(p0 + rng() % 64u);
                pos_nn[r] = std::max(pos[r], 0);
                masks[r] = (rng() % 2u) ? 0u : uint32_t(rng()) & uint32_t((1ull << rows) - 1u);
                // no committed key (pos0 == 0) and no tree key
                empty[r] = tree && p0 == 0u && masks[r] == 0u;
            }
            Buf bq = make_buf_from(q), bpos = make_buf_from(pos), bnn = make_buf_from(pos_nn), bm = make_buf_from(masks);
            AttnArgs a;
            a.q = bq.view();
            a.k_pool = kv.bk.view();
            a.v_pool = kv.bv.view();
            a.page_table = kv.bpt.view();
            a.masks = bm.view();
            a.use_mask = tree;
            a.rows = rows;
            a.hq = HQ;
            a.hkv = hkv;
            a.pos0 = p0;
            a.window = window;
            a.page_tokens = kv.page_tokens;
            const size_t bytes = size_t(rows) * HQ * 256;
            auto run = [&](const Buf& positions, bool gqa, bool tr2, uint32_t cap) {
                K().set_gqa_attn(gqa);
                K().set_gqa_tr2(tr2);
                K().set_gqa_ht_cap(cap);
                Buf out = make_buf(bytes);
                fill_sentinel(out);
                a.positions = positions.view();
                a.out = out.view();
                const Status st = run_frame([&](MetalCommandStream& s) { return K().attn_decode(s, a); });
                if (!st.ok()) report(false, "attn_decode: %s", st.message.c_str());
                return out;
            };
            const Buf ref = run(bnn, false, false, 0);  // per-head kernel, non-negative positions
            for (size_t i = 0; i < bytes / 2; ++i) nans += (ref.as<uint16_t>()[i] & 0x7FFFu) > 0x7F80u ? 1u : 0u;
            for (uint32_t r = 0; r < rows; ++r) {
                if (!empty[r]) continue;
                for (size_t i = 0; i < HQ * 128; ++i) nonzero += ref.as<uint16_t>()[r * HQ * 128 + i] != 0 ? 1u : 0u;
            }
            auto cmp = [&](const Buf& out) {
                ++cases;
                diff += any_diff(ref, out, bytes) ? 1u : 0u;
            };
            cmp(run(bpos, false, false, 0));
            for (uint32_t cap : {0u, 2u, 4u, 8u, 16u}) cmp(run(bpos, true, false, cap));
            cmp(run(bpos, true, true, 0));
        }
    }
    report(diff == 0 && nans == 0 && nonzero == 0,
           "empty rows / negative positions: %zu / %zu cases differ, %zu NaNs, %zu non-zero empty-row values", diff,
           cases, nans, nonzero);
    K().set_gqa_ht_cap(0);
    K().set_gqa_attn(saved);
    K().set_gqa_tr2(saved_tr2);
}

// =========================================================================================================
// Test: NAX attention prefill
// =========================================================================================================
void test_prefill() {
    std::printf("[prefill] NAX attention prefill (SWA-2048 / full NoPE / DFlash-2 non-causal)\n");
    struct Case { const char* name; uint32_t rows, pos0, hq, hkv, window; bool causal; uint32_t anchor; };
    const Case cases[5] = {
        {"SWA-2048 causal", 96, 2000, 32, 2, 2048, true, 0},
        {"full NoPE causal from 0", 100, 0, 32, 2, 0, true, 0},
        {"full causal pos0=33 ragged", 45, 33, 32, 2, 0, true, 0},
        {"DFlash-2 non-causal SWA block", 16, 2100, 32, 8, 2048, false, 2100},
        // lo = 81 and hi = 115: adjacent key blocks 2 and 3 are both partial (the barrier W10 must keep).
        {"window 20, partial -> partial", 16, 100, 32, 2, 20, true, 0},
    };
    for (const Case& c : cases) {
        KvPool kv = make_pool(c.pos0 + c.rows + 32, c.hkv, 64);
        std::vector<uint16_t> q = rand_bf16(size_t(c.rows) * c.hq * 128, 1.5f);
        Buf bq = make_buf_from(q), out = make_buf(size_t(c.rows) * c.hq * 256);
        fill_sentinel(out);
        AttnPrefillArgs a;
        a.q = bq.view();
        a.k_pool = kv.bk.view();
        a.v_pool = kv.bv.view();
        a.page_table = kv.bpt.view();
        a.out = out.view();
        a.rows = c.rows;
        a.pos0 = c.pos0;
        a.hq = c.hq;
        a.hkv = c.hkv;
        a.page_tokens = kv.page_tokens;
        a.window = c.window;
        a.causal = c.causal;
        a.kv_end = c.anchor + c.rows;
        a.anchor = c.anchor;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_prefill_nax(s, a); }));
        std::vector<double> ref(size_t(c.rows) * c.hq * 128);
        for (uint32_t r = 0; r < c.rows; ++r) {
            const uint32_t t = c.pos0 + r;
            const auto slots = c.causal ? range_slots(win_lo(t, c.window), t)
                                        : range_slots(win_lo(c.anchor, c.window), c.anchor + c.rows - 1);
            for (uint32_t h = 0; h < c.hq; ++h)
                attn_ref_row(kv, &q[(size_t(r) * c.hq + h) * 128], slots, h / (c.hq / c.hkv), kMgAttnScale,
                             &ref[(size_t(r) * c.hq + h) * 128]);
        }
        char nm[128];
        std::snprintf(nm, sizeof nm, "attn prefill NAX %s rows=%u Hq=%u Hkv=%u vs FP64", c.name, c.rows, c.hq, c.hkv);
        check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, {2e-2, 1e-2});
        {
            // Wave 10 barrier elision: bit-identical to the three-barrier schedule (DYNAMO_NO_MG_W10_ATTN_PF=1),
            // including the partial -> partial key-block transitions.
            const bool was = K().attn_pf();
            Buf legacy = make_buf(size_t(c.rows) * c.hq * 256);
            fill_sentinel(legacy);
            AttnPrefillArgs l = a;
            l.out = legacy.view();
            g_gpu->k.set_attn_pf(false);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_prefill_nax(s, l); }));
            g_gpu->k.set_attn_pf(true);
            fill_sentinel(out);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().attn_prefill_nax(s, a); }));
            g_gpu->k.set_attn_pf(was);
            report(std::memcmp(out.as<uint8_t>(), legacy.as<uint8_t>(), size_t(c.rows) * c.hq * 256) == 0,
                   "W10 attn prefill barrier elision == legacy bitwise %s", c.name);
        }
        if (!c.causal) {
            // strict DFlash-2 block attention on the same inputs
            std::vector<int32_t> pos(c.rows);
            std::vector<uint32_t> masks(c.rows, (1u << c.rows) - 1u);
            for (uint32_t r = 0; r < c.rows; ++r) pos[r] = int32_t(c.anchor + r);
            Buf bp = make_buf_from(pos), bm = make_buf_from(masks), o2 = make_buf(size_t(c.rows) * c.hq * 256);
            AttnArgs b;
            b.q = bq.view();
            b.k_pool = kv.bk.view();
            b.v_pool = kv.bv.view();
            b.page_table = kv.bpt.view();
            b.positions = bp.view();
            b.masks = bm.view();
            b.out = o2.view();
            b.rows = c.rows;
            b.hq = c.hq;
            b.hkv = c.hkv;
            b.pos0 = c.anchor;
            b.window = c.window;
            b.page_tokens = kv.page_tokens;
            b.use_mask = true;
            b.window_from_pos0 = true;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().df_attn_block(s, b); }));
            check_tol("DFlash-2 df_attn_block (strict, non-causal SWA) vs FP64",
                      bf16_to_d(o2.as<uint16_t>(), ref.size()), ref, {6e-3, 3e-3});
            rows_exact("df_attn_block query subset", c.rows, c.hq * 256,
                       [&](MetalCommandStream& s, uint32_t r0, uint32_t rows, const BufferView& o) {
                           AttnArgs d = b;
                           d.q = bq.from(size_t(r0) * c.hq * 256);
                           d.positions = bp.from(r0 * 4);
                           d.masks = bm.from(r0 * 4);
                           d.out = o;
                           d.rows = rows;
                           return K().df_attn_block(s, d);
                       });
        }
    }
}

// =========================================================================================================
// Test: DFlash-2 ops
// =========================================================================================================
void test_dflash() {
    std::printf("[dflash] dyn_conv / conv_res_norm / bf16_gemv / tap concat / top16 / selector\n");
    const uint32_t D = 6656, B = 16, G = D / 16, KP = 2 * 2 * G;
    std::vector<uint16_t> x = rand_bf16(size_t(B) * D, 1.0f), dkp = rand_bf16(size_t(B) * KP, 0.5f),
                          base = rand_bf16(size_t(2) * 2 * D, 0.5f), resid = rand_bf16(size_t(B) * D, 2.0f),
                          nw = rand_bf16(D, 0.5f);
    Buf bx = make_buf_from(x), bd = make_buf_from(dkp), bb = make_buf_from(base), br = make_buf_from(resid),
        bn = make_buf_from(nw);
    Buf y0 = make_buf(B * D * 2), y1 = make_buf(B * D * 2), n1 = make_buf(B * D * 2);
    DynConvArgs c0;
    c0.x = bx.view();
    c0.dkp = bd.view();
    c0.base = bb.view();
    c0.rows = B;
    c0.dim = D;
    c0.branch = 0;
    c0.y = y0.view();
    DynConvArgs c1 = c0;
    c1.branch = 1;
    c1.res_norm = true;
    c1.resid = br.view();
    c1.norm_w = bn.view();
    c1.y = y1.view();
    c1.n_out = n1.view();
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
        TRY_ST(K().df_dyn_conv(s, c0));
        return K().df_dyn_conv(s, c1);
    }));
    std::vector<double> r0(size_t(B) * D), r1(size_t(B) * D), rn(size_t(B) * D);
    for (uint32_t t = 0; t < B; ++t) {
        double ss = 0.0;
        for (uint32_t ch = 0; ch < D; ++ch) {
            double a[2] = {0.0, 0.0};
            for (uint32_t br_ = 0; br_ < 2; ++br_)
                for (uint32_t tap = 0; tap < 2; ++tap) {
                    if (t < tap) continue;
                    const double xv = bf2f(x[size_t(t - tap) * D + ch]);
                    const double bk = bf2f(base[(size_t(br_) * 2 + tap) * D + ch]);
                    const double dk = bf2f(dkp[size_t(t) * KP + (br_ * 2 + tap) * G + ch / 16]);
                    a[br_] += bk * xv + dk * xv;
                }
            r0[size_t(t) * D + ch] = a[0];
            r1[size_t(t) * D + ch] = a[1] + bf2f(resid[size_t(t) * D + ch]);
            ss += r1[size_t(t) * D + ch] * r1[size_t(t) * D + ch];
        }
        const double inv = 1.0 / std::sqrt(ss / D + 1e-5);
        for (uint32_t ch = 0; ch < D; ++ch) rn[size_t(t) * D + ch] = r1[size_t(t) * D + ch] * inv * bf2f(nw[ch]);
    }
    check_tol("dyn_conv branch 0 (K=2, g=16) vs FP64", bf16_to_d(y0.as<uint16_t>(), r0.size()), r0, {8e-3, 4e-3});
    check_tol("conv_res_norm branch 1 + residual vs FP64", bf16_to_d(y1.as<uint16_t>(), r1.size()), r1, {8e-3, 4e-3});
    check_tol("conv_res_norm RMSNorm(x*w, 1e-5) of unrounded sum vs FP64", bf16_to_d(n1.as<uint16_t>(), rn.size()), rn,
              {8e-3, 4e-3});
    std::vector<Buf> keep;  // per-call scratch, alive until the rows-exact frame completes
    rows_exact("conv_res_norm (prefix rows)", B, D * 2,
               [&](MetalCommandStream& s, uint32_t r0_, uint32_t rows, const BufferView& o) {
        // prefix-consistency: rows [0, R) of an R-row block; the R = 1 reference of row t is the t-th row of the
        // (t + 1)-row prefix (tap 1 reads row t - 1 of the same block).
        DynConvArgs c = c1;
        c.rows = r0_ + rows;
        keep.push_back(make_buf(size_t(c.rows) * D * 2));
        keep.push_back(make_buf(size_t(c.rows) * D * 2));
        c.y = keep[keep.size() - 2].view();
        c.n_out = keep.back().view();
        TRY_ST(K().df_dyn_conv(s, c));
        s.stage_barrier(StageBarrier::DispatchToBlit);
        s.copy_buffer(keep.back().from(size_t(r0_) * D * 2), o, size_t(rows) * D * 2);
        s.stage_barrier(StageBarrier::BlitToDispatch);
        return Status::Ok();
    });

    // bf16_gemv (kernel_projection [1664, 6656] BF16 out; hidden_projection [256, 6656] FP32 out)
    {
        const uint32_t R = 32;
        std::vector<uint16_t> w = rand_bf16(size_t(KP) * D, 0.02f), wh = rand_bf16(size_t(256) * D, 0.02f);
        std::vector<uint16_t> xx = rand_bf16(size_t(R) * D, 1.0f);
        Buf bw = make_buf_from(w), bwh = make_buf_from(wh), bxx = make_buf_from(xx), y = make_buf(R * KP * 2),
            yh = make_buf(R * 256 * 4);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) -> Status {
            TRY_ST(K().bf16_gemv(s, bxx.view(), bw.view(), y.view(), R, KP, D));
            return K().bf16_gemv(s, bxx.view(), bwh.view(), yh.view(), R, 256, D, true);
        }));
        std::vector<double> ref(size_t(R) * KP), refh(size_t(R) * 256);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t n = 0; n < KP; ++n) {
                double a = 0.0;
                for (uint32_t k = 0; k < D; ++k) a += double(bf2f(xx[size_t(r) * D + k])) * bf2f(w[size_t(n) * D + k]);
                ref[size_t(r) * KP + n] = a;
            }
            for (uint32_t n = 0; n < 256; ++n) {
                double a = 0.0;
                for (uint32_t k = 0; k < D; ++k) a += double(bf2f(xx[size_t(r) * D + k])) * bf2f(wh[size_t(n) * D + k]);
                refh[size_t(r) * 256 + n] = a;
            }
        }
        check_tol("bf16_gemv kernel_projection [1664, 6656] vs FP64", bf16_to_d(y.as<uint16_t>(), ref.size()), ref,
                  {8e-3, 4e-3});
        check_tol("bf16_gemv hidden_projection [256, 6656] FP32 vs FP64",
                  std::vector<double>(yh.as<float>(), yh.as<float>() + refh.size()), refh, {1e-4, 1e-5});
        rows_exact("bf16_gemv", R, KP * 2, [&](MetalCommandStream& s, uint32_t r0_, uint32_t rows, const BufferView& o) {
            return K().bf16_gemv(s, bxx.from(size_t(r0_) * D * 2), bw.view(), o, rows, KP, D);
        });
    }

    // tap concat (5 taps)
    {
        const uint32_t R = 7, T = 5;
        std::vector<uint16_t> taps = rand_bf16(size_t(T) * R * D);
        Buf bt = make_buf_from(taps), dst = make_buf(size_t(R) * T * D * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().df_tap_concat(s, bt.view(), dst.view(), R, D, T); }));
        size_t mism = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t d = 0; d < D; ++d)
                    mism += dst.as<uint16_t>()[size_t(r) * T * D + size_t(t) * D + d] != taps[(size_t(t) * R + r) * D + d];
        report(mism == 0, "tap concat [7, 5 x 6656] exact: %zu mismatches", mism);
    }

    // top-16
    {
        const uint32_t R = 3, V = 202048;
        std::vector<float> lg(size_t(R) * V);
        for (auto& v : lg) v = nrand(3.0f);
        lg[0 * V + 10] = lg[0 * V + 9000] = lg[0 * V + 50] = 20.0f;  // ties -> 10, 50, 9000
        lg[1 * V + 7] = std::nanf("");
        lg[1 * V + 8] = INFINITY;  // non-finite -> -3e38
        Buf bl = make_buf_from(lg), ids = make_buf(R * 16 * 4), vals = make_buf(R * 16 * 4);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return K().df_top16(s, bl.view(), R, V, ids.view(), vals.view(), kMgOutputMult);
        }));
        size_t mism = 0;
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<uint32_t> order(V);
            std::iota(order.begin(), order.end(), 0u);
            std::vector<float> vm(V);
            for (uint32_t i = 0; i < V; ++i) {
                float v = lg[size_t(r) * V + i] * kMgOutputMult;
                vm[i] = std::isfinite(v) ? v : -3.0e38f;
            }
            std::partial_sort(order.begin(), order.begin() + 16, order.end(),
                              [&](uint32_t a, uint32_t b) { return vm[a] > vm[b] || (vm[a] == vm[b] && a < b); });
            for (int j = 0; j < 16; ++j) {
                mism += uint32_t(ids.as<int32_t>()[r * 16 + j]) != order[j];
                mism += vals.as<float>()[r * 16 + j] != vm[order[j]];
            }
        }
        report(mism == 0 && ids.as<int32_t>()[0] == 10 && ids.as<int32_t>()[1] == 50 && ids.as<int32_t>()[2] == 9000,
               "top-16 (desc, ties -> lowest id, non-finite -> -3e38) exact vs CPU: %zu mismatches", mism);
    }

    // candidate selector
    {
        const uint32_t KR = 7, RANK = 256, V = 5000;
        std::vector<uint16_t> pred = rand_bf16(size_t(V) * RANK, 0.5f), succ = rand_bf16(size_t(V) * RANK, 0.5f);
        std::vector<float> hproj(size_t(KR) * RANK), cv(KR * 16);
        std::vector<int32_t> cid(KR * 16);
        for (auto& v : hproj) v = nrand(1.0f);
        for (uint32_t s = 0; s < KR; ++s)
            for (uint32_t j = 0; j < 16; ++j) {
                cid[s * 16 + j] = int32_t(std::uniform_int_distribution<int>(0, int(V) - 1)(g_rng));
                cv[s * 16 + j] = 3.0f - 0.25f * float(j) + nrand(0.1f);
            }
        cid[2 * 16 + 5] = -1;  // invalid candidate
        Buf bp = make_buf_from(pred), bs = make_buf_from(succ), bh = make_buf_from(hproj), bcv = make_buf_from(cv),
            bci = make_buf_from(cid), picks = make_buf(KR * 4), sel = make_buf(KR * 16 * 4);
        for (float cap : {0.0f, 20.0f}) {
            SelectorArgs a;
            a.cand_ids = bci.view();
            a.cand_vals = bcv.view();
            a.hproj = bh.view();
            a.pred = bp.view();
            a.succ = bs.view();
            a.picks = picks.view();
            a.sel = sel.view();
            a.k_rows = KR;
            a.rank = RANK;
            a.vocab = V;
            a.anchor = 1234;
            a.softcap = cap;
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().df_candidate_selector(s, a); }));
            int prev = 1234;
            size_t pick_mism = 0;
            std::vector<double> ref, got;
            for (uint32_t s = 0; s < KR; ++s) {
                double best = -1e300;
                int bid = -1;
                for (uint32_t j = 0; j < 16; ++j) {
                    const int id = cid[s * 16 + j];
                    if (id < 0) continue;
                    double d = 0.0;
                    for (uint32_t e = 0; e < RANK; ++e)
                        d += double(bf2f(succ[size_t(id) * RANK + e])) *
                             (double(bf2f(pred[size_t(prev) * RANK + e])) * hproj[s * RANK + e]);
                    double raw = double(cv[s * 16 + j]) + d;
                    if (cap > 0.0f) raw = cap * std::tanh(raw / cap);
                    ref.push_back(raw);
                    got.push_back(sel.as<float>()[s * 16 + j]);
                    if (raw > best || (raw == best && id < bid)) {
                        best = raw;
                        bid = id;
                    }
                }
                pick_mism += picks.as<int32_t>()[s] != bid;
                prev = picks.as<int32_t>()[s];  // follow the device chain (ties are measure-zero)
            }
            char nm[96];
            std::snprintf(nm, sizeof nm, "candidate selector (rank 256, softcap %g) logits vs FP64", double(cap));
            check_tol(nm, got, ref, {1e-5, 1e-5});
            report(pick_mism == 0 && sel.as<float>()[2 * 16 + 5] == -INFINITY,
                   "candidate selector greedy picks == FP64 (%zu mismatches), invalid candidate -> -inf", pick_mism);
        }
    }
}

// =========================================================================================================
// ABBA microbenchmark: NVFP4 NAX prefill paths
// =========================================================================================================
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

void bench_nax() {
    std::printf("[abba] NVFP4 NAX prefill: half x fp4_e2m1 vs dequant-to-bfloat (paired ABBA, cycle 0 dropped)\n");
    struct Shape { uint32_t n, k; };
    const Shape shapes[3] = {{4096, 6656}, {19968, 6656}, {6656, 19968}};
    const uint32_t Ms[4] = {16, 32, 128, 1024};
    const int cycles = 6, iters = 4;
    for (const Shape& sh : shapes) {
        HostNv h = rand_nv(sh.n, sh.k);
        DevNv dh = upload(h);
        const NvFp4Weight w = dh.view(h);
        for (uint32_t M : Ms) {
            std::vector<uint16_t> x = rand_bf16(size_t(M) * sh.k);
            Buf bx = make_buf_from(x), xh = make_buf(size_t(M) * sh.k * 2), rs = make_buf(M * 4);
            Buf ys[4];
            for (int i = 0; i < 4; ++i) ys[i] = make_buf(size_t(M) * sh.n * 2);
            auto time_path = [&](NaxPath p, double* us) -> Status {
                double t = 0.0;
                TRY_ST(run_frame(
                    [&](MetalCommandStream& s) -> Status {
                        for (int i = 0; i < iters; ++i) {
                            TRY_ST(K().nvfp4_prefill(s, p, bx.view(), M, 0, w, ys[int(p)].view(), xh.view(), rs.view()));
                            bar(s);
                        }
                        return Status::Ok();
                    },
                    &t));
                *us = t / iters;
                return Status::Ok();
            };
            // warm-up (also produces each path's output for the error comparison)
            for (NaxPath p : kPaths) {
                double t;
                REQUIRE_OK(time_path(p, &t));
            }
            // error: every path vs the bf16 path (all), and sampled rows vs FP64 oracle
            std::vector<double> yb = bf16_to_d(ys[int(NaxPath::Bf16)].as<uint16_t>(), size_t(M) * sh.n);
            const uint32_t srows[2] = {0, M - 1};
            std::vector<std::vector<double>> orc(2);
            for (int si = 0; si < 2; ++si) {
                orc[si].resize(256);
                for (uint32_t j = 0; j < 256; ++j) {
                    const uint32_t n = uint32_t((uint64_t(j) * sh.n) / 256);
                    double a = 0.0;
                    for (uint32_t k = 0; k < sh.k; ++k) a += double(bf2f(x[size_t(srows[si]) * sh.k + k])) * h.at(n, k);
                    orc[si][j] = a;
                }
            }
            auto oracle_err = [&](NaxPath p) {
                std::vector<double> g, r;
                for (int si = 0; si < 2; ++si)
                    for (uint32_t j = 0; j < 256; ++j) {
                        const uint32_t n = uint32_t((uint64_t(j) * sh.n) / 256);
                        g.push_back(bf2f(ys[int(p)].as<uint16_t>()[size_t(srows[si]) * sh.n + n]));
                        r.push_back(orc[si][j]);
                    }
                return rel_l2(g, r);
            };
            const double flop = 2.0 * M * double(sh.n) * sh.k;
            for (NaxPath A : {NaxPath::F4G16, NaxPath::F4M32, NaxPath::H16}) {
                std::vector<double> ta, tb;
                for (int c = 0; c < cycles; ++c) {
                    double a1, b1, b2, a2;
                    REQUIRE_OK(time_path(A, &a1));
                    REQUIRE_OK(time_path(NaxPath::Bf16, &b1));
                    REQUIRE_OK(time_path(NaxPath::Bf16, &b2));
                    REQUIRE_OK(time_path(A, &a2));
                    if (c == 0) continue;  // drop cycle 0
                    ta.push_back(0.5 * (a1 + a2));
                    tb.push_back(0.5 * (b1 + b2));
                }
                const double ma = median(ta), mb = median(tb);
                const std::vector<double> ya = bf16_to_d(ys[int(A)].as<uint16_t>(), size_t(M) * sh.n);
                std::printf("  [ABBA] [%5u, %5u] M=%4u  %-6s %9.1f us (%6.2f TF/s)  bf16 %9.1f us (%6.2f TF/s)  "
                            "A/B speed %.3fx  rel_l2(A vs bf16)=%.2e  oracle rel_l2 A=%.2e bf16=%.2e\n",
                            sh.n, sh.k, M, A == NaxPath::F4G16 ? "f4g16" : A == NaxPath::F4M32 ? "f4m32" : "h16", ma,
                            flop / ma * 1e-6, mb, flop / mb * 1e-6, mb / ma, rel_l2(ya, yb), oracle_err(A),
                            oracle_err(NaxPath::Bf16));
                std::fflush(stdout);
                report(oracle_err(A) < 1e-2 && oracle_err(NaxPath::Bf16) < 1e-2 && rel_l2(ya, yb) < 1e-2,
                       "ABBA [%u, %u] M=%u path errors within 1e-2", sh.n, sh.k, M);
            }
        }
    }
}

bool want(const std::vector<std::string>& sel, const char* name) {
    return sel.empty() || std::find(sel.begin(), sel.end(), name) != sel.end();
}


} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("=== dynamo Muse-Glimmer-1.5 G0 kernel suite (tests/muse_glimmer/test_mg_kernels) ===\n");
        Gpu gpu;
        g_gpu = &gpu;
        Status st = MetalDevice::create(&gpu.dev);
        if (!st.ok()) {
            std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
            return 77;
        }
        if (!gpu.dev->caps().supports_nax) {
            std::printf("SKIP: device %s has no GPU Neural Accelerators (NAX requires Apple M5+)\n",
                        gpu.dev->caps().name.c_str());
            return 77;
        }
        EngineConfig lib_cfg{};
        bool bench = true;
        std::vector<std::string> sel;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.size() > 9 && a.compare(a.size() - 9, 9, ".metallib") == 0) {
                lib_cfg.metallib_path = a;
            } else if (a == "--no-bench") {
                bench = false;
            } else if (a == "--gpu") {
                // ctest GPU label passes --gpu; nothing to change
            } else {
                sel.push_back(a);
            }
        }
        st = load_muse_glimmer_metallib(*gpu.dev, lib_cfg, &gpu.metallib);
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
        std::printf("MgKernels: %zu mg_* pipelines resolved\n", kMgKernelNames.size());
        info("NAX paths: %s | %s | %s | %s", path_name(NaxPath::F4G16), path_name(NaxPath::F4M32),
             path_name(NaxPath::H16), path_name(NaxPath::Bf16));

        if (want(sel, "embed")) test_embed();
        if (want(sel, "norms")) test_norms();
        if (want(sel, "act")) test_act();
        if (want(sel, "rope")) test_rope();
        if (want(sel, "head")) test_head();
        if (want(sel, "gemv")) test_gemv();
        if (want(sel, "fastgemv")) test_fastgemv();
        if (want(sel, "alugemv")) test_alugemv();
        if (want(sel, "subhead")) test_subhead();
        if (want(sel, "nax")) test_nax();
        if (want(sel, "attn")) test_attn();
        if (want(sel, "gqa")) test_gqa_attn();
        if (want(sel, "empty")) test_attn_empty_rows();
        if (want(sel, "prefill")) test_prefill();
        if (want(sel, "dflash")) test_dflash();
        if (bench && want(sel, "abba")) bench_nax();

        std::printf("=== %d checks, %d failures ===\n", g_checks, g_failures);
        return (g_checks > 0 && g_failures == 0) ? 0 : 1;
    }
}

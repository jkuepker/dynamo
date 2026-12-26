// tests/qwen4/test_qwen4_nax.mm — Qwen4 M3.1 G0 suite + paired ABBA benchmark for the Metal 4 NAX prefill
// kernels (shaders/qwen4/qw4_*_prefill_nax.metal, src/models/qwen4/kernels/qwen4_nax_kernels.{hpp,mm}).
//
// G0 (contract §10.1 tolerances, docs/plans/2026-12-04-qwen4-math-contracts.md):
//   * dense BF16 GEMM: FP64 oracle {8e-3, 4e-3} (F32 out {1e-5, 1e-5}), every tile shape, ragged M/N/K,
//     strided X/Y, residual + fused HcWrite epilogues (bitwise CPU twins), parity vs Qwen4Kernels::bf16_gemv;
//   * FP8_Block128 MoE: FP64 oracle {1.5e-2, 2e-3}; Path A / Path B range guard driven through the activation
//     amax (values 65280 = largest BF16 <= 65504, the requested 65504 / 65520 which RNE-round to BF16 65536,
//     1e20, +Inf) with the path asserted through the kernel's path_stats counters; forced A vs forced B;
//     shared expert + hf_bitwise + fused HcWrite; parity vs the SIMT moe_union/gate_up/down/combine chain;
//   * GDN chunk C = 64: FP64 recurrent oracle (out {2e-2, 8e-3}, state {5e-4, 1e-4}) for T = 64, 128, 256 and
//     tail chunks T = 19, 100; resume_grid_bitwise (cold [0, 128) == [0, 64) + resumed [64, 128); cold 192 ==
//     64 + 128) must be 0-bit; parity vs Qwen4Kernels::gdn_chunk;
//   * attention head_dim 256: FP64 oracle {1.5e-2, 6e-3}; dense causal T = 1, 33, 128, 256 at pos0 = 0 and
//     pos0 > 0; QSA sparse pos0 = 2040, T = 32 (dense <-> sparse switch between t = 2050 and t = 2051);
//     shuffled (non-contiguous) page tables; 64-bit KV addressing on a > 8 GiB pool; parity vs attn_ref.
// Harness rules as in test_qwen4_kernels.mm: outputs pre-filled with a NaN sentinel and checked.
//
// Benchmark: within-process paired ABBA (A = NAX, B = SIMT M2 kernels), GPU command-buffer time, cycle 0
// dropped, >= 5 measured cycles; prints latency, TFLOP/s and speedup. Small shapes by default, `--bench`
// selects the extended (full-size) set.
//
// M5 (DYNAMO_NO_QW4_M5_NAX_OPT rollback; both paths exercised in-process regardless of the env flag):
//   * qsa: qw4_qsa_score_nax{,_bm32} vs FP64 oracle {1e-5, 1e-5} and vs M2 qw4_qsa_score (tolerance), exact -inf
//     causal mask, no writes past n_groups, rows {1, 16, 64} x n_groups {1, 63, 512, 4097, 8192} at both pos0
//     edges, ragged / multi-tile rows, non-contiguous q strides + offsets, 32-case randomized sweep, unaligned
//     -> M2 fallback (bitwise), rollback == Qwen4Kernels::qsa_score (bitwise);
//   * m5moe: per-tile gather vs M4 per-row gather, fresh NaN-sentinel workspaces: full MoE bitwise (out, stats,
//     x_amax, xs_half, h, y); BF16 activation rows written (== M4) exactly for Path B tiles and untouched for
//     Path A tiles (Auto / ForceA / ForceB, probes 65280 / 65504 / -1e20 / Inf / NaN, 5-tile hot experts).
//   * m5bench (on demand): paired ABBA QSA NAX vs M2 (rows 64 / 1024, ng 8192) and NAX MoE M5 vs M4
//     (T = 1024 / 2048, E = 256, top-8, D = 2048, I = 512), plus the gather stage alone.
//
// P6i draft-head kernels (tests `p6i_argmax16`, `p6i_top16`, `p6i_q2`; each ends with its paired ABBA benchmark):
//   * qw4_dq_lm_head_argmax_i8 R = 1..16 (2-wave Y grid for R > 8): 0-bit (out_id AND out_val) == dyn_dq_gemv_i8 +
//     qw4_argmax, lowest-id ties, NaN loses, fp16 / bf16 (normal + subnormal) scales, odd N / n_blocks;
//   * qw4_head_q4_top16_stage1_c{1,2,4} (+ qw4_logits_top16_stage2): 0-bit == qw4_head_q4_gemv_c* +
//     qw4_logits_top16_stage1 + stage2 (block lists AND final top-16), NaN / Inf / ties / vocab tails;
//   * Q2-g64 draft head: qw4_head_quantize_q2_{bf16,dq_i8} bit-exact vs a CPU quantizer, qw4_head_q2_argmax_stage1_c*
//     (+ the existing qw4_head_q4_argmax_stage2) vs a CPU FP64 oracle over the dequantized codes.
//
// P6M (tests `p6m_qsa_bq4g8`, `p6m_gdn_prep`; kernels resolved straight from qwen4.metallib, each ends with ABBA):
//   * qw4_attn_prefill_nax_sparse_bq4g8 vs FP64 oracle {4e-3, 4e-3} and no worse than bq2g8 (run alongside as the
//     control; bq2g8 itself measures rel_l2 ~2.6e-3, so 2e-3 sits below the BF16 floor), G = 8/4/2/1,
//     aligned / unaligned pos0, ragged R, custom unions (empty / overlapping / disjoint / newest groups), padded
//     strides, 0-bit 64-grid and 4-grid chunk parity; ABBA vs bq2g8 and bq32 at pos0 = 2048 / 4096 / 8192 / 16384;
//   * qw4_gdn_prefill_nax_prep_p6m (norm -> prep_p6m -> scan) vs FP64 recurrent oracle (out {2e-2, 8e-3}, state
//     {2e-3, 5e-4}) and vs the full split prep, aliasing, 0-bit resume; ABBA prep alone and full chain, Hv = 32.
//
// P6o (test `p6o_hc`): fused HcRead Qwen4NaxKernels::hc_read_nax (qw4_hc_down_act_nax_*, qw4_hc_inj_act_nax_p6o,
//   qw4_hc_up_mix_nax_*{,_tap}{,_wht128}) vs the 6-dispatch NAX hc_read of qwen4_graph.cpp at M = 8 / 9 / 12 / 16 / 64 /
//   100 / 1024 / 2048: a / inj / x_in / tap 0-bit, FP64 oracle {8e-3, 4e-3}, xt vs FP64 WHT-128 {8e-3, 1e-3}, NaN
//   sentinels, rollback == baseline; paired ABBA (GPU + wall time per call) at M = 8 / 9 / 12 / 16 / 64 / 1024 / 2048.
//
// P6Q (tests `p6q_hc`, `p6q_bench` on demand): A8 epilogue hc_read_nax(a8) (qw4_hc_up_mix_nax_*_wht128_a8) vs
//   hc_read_nax | DqKernels::wht_i8s_prefill (s_x / x_in / tap 0-bit, q 0-bit up to +-1 rounding-tie flips, FP64
//   quantizer bound, rollback), hc_read_nax at M = 5..16 on T16x64 / T64x64; ABBA at T = 1024 / 2048 / 4096.
//
// Usage: test_qwen4_nax [path/qwen4.metallib] [--bench] [test-name]
//   Exit code: 0 = pass, 1 = failure (or no checks ran), 77 = no Metal 4 device.

#import <Foundation/Foundation.h>

#include "models/qwen4/kernels/qwen4_nax_kernels.hpp"
#include "kernels/dq_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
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
bool g_bench_full = false;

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

void info(const char* fmt, ...) {
    std::printf("  [INFO] ");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

bool is_metallib_arg(const char* a) {
    const size_t n = std::strlen(a);
    return n > 9 && std::strcmp(a + n - 9, ".metallib") == 0;
}

bool env_set(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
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
// BF16 / E4M3 helpers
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

// hc_write element (qw4_hc_write_elem): X <- rA(X + rA(y * inj)).
inline uint16_t hc_write_elem(uint16_t x, float y, float inj) { return f2bf(bf2f(x) + rA(y * inj)); }

// =========================================================================================================
// Tolerance / bitwise checks (contract §10.1)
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

std::vector<double> f32_to_d(const float* p, size_t n) { return std::vector<double>(p, p + n); }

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

// NAX vs SIMT parity (informational + loose bound: both are within the oracle tolerance independently).
// (BF16 ULP distances near zero are large in count but tiny in value; the oracle checks bound the error.)
void parity_info(const char* what, const uint16_t* a, const uint16_t* b, size_t n, const char* an = "NAX",
                 const char* bn = "SIMT") {
    const BitCmp c = cmp_bf16(a, b, n);
    double max_abs = 0;
    for (size_t i = 0; i < n; ++i) max_abs = std::max(max_abs, std::fabs(double(bf2f(a[i])) - double(bf2f(b[i]))));
    info("%s %s vs %s: %zu/%zu bit-identical (%.2f%%), max %d BF16 ULP, max |diff| %.3e", what, an, bn, n - c.mism, n,
         n ? 100.0 * double(n - c.mism) / double(n) : 100.0, c.max_ulp, max_abs);
}

bool same_bytes(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

// =========================================================================================================
// GPU context & buffers
// =========================================================================================================
struct Gpu {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> stream;
    Qwen4Kernels k;
    Qwen4NaxKernels nax;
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
Qwen4NaxKernels& N() { return g_gpu->nax; }

// =========================================================================================================
// Random data
// =========================================================================================================
std::mt19937_64 g_rng(0x4E41583351574EULL);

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

uint8_t rand_e4m3(int emax) { return uint8_t((irand(0, 1) << 7) | (irand(0, emax) << 3) | irand(0, 7)); }

// =========================================================================================================
// 1. Dense BF16 GEMM
// =========================================================================================================
// FP64 reference acc[m, n] = sum_k X[m, k] W[n, k].
std::vector<double> dense_ref(const std::vector<uint16_t>& X, uint32_t xs, const std::vector<uint16_t>& W, uint32_t M,
                              uint32_t Nn, uint32_t Kk) {
    std::vector<double> wd(size_t(Nn) * Kk);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = bf2f(W[i]);
    std::vector<double> acc(size_t(M) * Nn);
    std::vector<double> xr(Kk);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < Kk; ++k) xr[k] = bf2f(X[size_t(m) * xs + k]);
        for (uint32_t n = 0; n < Nn; ++n) {
            const double* w = wd.data() + size_t(n) * Kk;
            double s = 0;
            for (uint32_t k = 0; k < Kk; ++k) s += xr[k] * w[k];
            acc[size_t(m) * Nn + n] = s;
        }
    }
    return acc;
}

const char* tile_name(NaxDenseTile t) {
    switch (t) {
    case NaxDenseTile::Auto: return "auto";
    case NaxDenseTile::T32x64: return "32x64";
    case NaxDenseTile::T64x64: return "64x64";
    case NaxDenseTile::T128x64: return "128x64";
    case NaxDenseTile::T16x64: return "16x64";
    }
    return "?";
}

void test_dense() {
    std::printf("\n== qw4_bf16_dense_prefill_nax: bfloat x bfloat NAX GEMM (zero-staging, swizzle, any M/N/K) ==\n");
    struct Case {
        uint32_t m, n, k, xs, ys;
    };
    const Case cases[] = {
        {1, 96, 256, 0, 0},       {7, 130, 72, 80, 136},   {33, 200, 520, 0, 0},
        {64, 128, 512, 0, 0},     {130, 300, 1024, 1032, 304}, {200, 512, 2048, 0, 0},
    };
    for (const Case& c : cases) {
        const uint32_t xs = c.xs ? c.xs : c.k, ys = c.ys ? c.ys : c.n;
        auto X = rand_bf16(size_t(c.m) * xs, -1.0f, 1.0f);
        const float ws = 1.7f / std::sqrt(float(c.k));
        auto W = rand_bf16(size_t(c.n) * c.k, -ws, ws);
        Buf bx = make_buf_from(X), bw = make_buf_from(W);
        const std::vector<double> acc = dense_ref(X, xs, W, c.m, c.n, c.k);
        std::vector<double> ref(acc.size());
        for (size_t i = 0; i < acc.size(); ++i) ref[i] = rAd(acc[i]);
        auto gather_y = [&](const uint16_t* y) {
            std::vector<double> v(size_t(c.m) * c.n);
            for (uint32_t m = 0; m < c.m; ++m)
                for (uint32_t n = 0; n < c.n; ++n) v[size_t(m) * c.n + n] = bf2f(y[size_t(m) * ys + n]);
            return v;
        };
        // SIMT reference output (bf16_gemv, 8-row dispatches).
        Buf ysimt = make_buf(size_t(c.m) * ys * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            Bf16GemvArgs g{};
            g.x = bx.view(); g.w = bw.view(); g.y = ysimt.view(); g.rows = c.m; g.n = c.n; g.k = c.k;
            g.x_stride = xs; g.y_stride = ys;
            return K().bf16_gemv(s, g);
        }));
        std::vector<uint16_t> simt_dense(size_t(c.m) * c.n);
        for (uint32_t m = 0; m < c.m; ++m)
            std::memcpy(&simt_dense[size_t(m) * c.n], ysimt.as<uint16_t>() + size_t(m) * ys, size_t(c.n) * 2);

        for (NaxDenseTile t : {NaxDenseTile::Auto, NaxDenseTile::T32x64, NaxDenseTile::T64x64, NaxDenseTile::T128x64,
                               NaxDenseTile::T16x64}) {
            Buf by = make_buf(size_t(c.m) * ys * 2);
            fill_sentinel(by);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                NaxDenseGemmArgs a{};
                a.x = bx.view(); a.w = bw.view(); a.y = by.view(); a.m = c.m; a.n = c.n; a.k = c.k;
                a.x_stride = xs; a.y_stride = ys; a.tile = t;
                return N().dense_gemm(s, a);
            }));
            const std::vector<double> got = gather_y(by.as<uint16_t>());
            size_t sent = 0;
            for (double v : got) sent += std::isnan(v);
            char nm[200];
            std::snprintf(nm, sizeof nm, "M=%u N=%u K=%u xs=%u ys=%u tile %s: BF16 out vs FP64 (sentinels %zu)", c.m,
                          c.n, c.k, xs, ys, tile_name(t), sent);
            check_tol(nm, got, ref, Tol{8e-3, 4e-3});
            if (t == NaxDenseTile::Auto) {
                std::vector<uint16_t> nd(size_t(c.m) * c.n);
                for (uint32_t m = 0; m < c.m; ++m)
                    std::memcpy(&nd[size_t(m) * c.n], by.as<uint16_t>() + size_t(m) * ys, size_t(c.n) * 2);
                const BitCmp pc = cmp_bf16(nd.data(), simt_dense.data(), nd.size());
                report(pc.max_ulp <= 2, "M=%u N=%u K=%u: NAX vs SIMT bf16_gemv parity (%zu/%zu differ, max %d ULP <= 2)",
                       c.m, c.n, c.k, pc.mism, nd.size(), pc.max_ulp);
            }
        }
        // Gap columns of a strided Y are untouched.
        if (ys > c.n) {
            Buf by = make_buf(size_t(c.m) * ys * 2);
            fill_sentinel(by);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                NaxDenseGemmArgs a{};
                a.x = bx.view(); a.w = bw.view(); a.y = by.view(); a.m = c.m; a.n = c.n; a.k = c.k;
                a.x_stride = xs; a.y_stride = ys;
                return N().dense_gemm(s, a);
            }));
            size_t touched = 0;
            for (uint32_t m = 0; m < c.m; ++m)
                for (uint32_t n = c.n; n < ys; ++n) touched += by.as<uint16_t>()[size_t(m) * ys + n] != 0xFFFFu;
            report(touched == 0, "M=%u N=%u: y_stride gap columns untouched (%zu written)", c.m, c.n, touched);
        }
        // F32 output.
        {
            Buf by = make_buf(size_t(c.m) * ys * 4);
            fill_sentinel(by);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                NaxDenseGemmArgs a{};
                a.x = bx.view(); a.w = bw.view(); a.y = by.view(); a.m = c.m; a.n = c.n; a.k = c.k;
                a.x_stride = xs; a.y_stride = ys; a.out_f32 = true;
                return N().dense_gemm(s, a);
            }));
            std::vector<double> got(size_t(c.m) * c.n);
            std::vector<float> accf(size_t(c.m) * c.n);
            for (uint32_t m = 0; m < c.m; ++m)
                for (uint32_t n = 0; n < c.n; ++n) {
                    accf[size_t(m) * c.n + n] = by.as<float>()[size_t(m) * ys + n];
                    got[size_t(m) * c.n + n] = accf[size_t(m) * c.n + n];
                }
            char nm[160];
            std::snprintf(nm, sizeof nm, "M=%u N=%u K=%u: F32 out vs FP64", c.m, c.n, c.k);
            check_tol(nm, got, acc, Tol{1e-5, 1e-5});

            // Residual: Y = rA(Y0 + rA(acc)) bitwise vs the F32 accumulator of the same kernel.
            auto Y0 = rand_bf16(size_t(c.m) * ys, -2.0f, 2.0f);
            Buf br = make_buf_from(Y0);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                NaxDenseGemmArgs a{};
                a.x = bx.view(); a.w = bw.view(); a.y = br.view(); a.m = c.m; a.n = c.n; a.k = c.k;
                a.x_stride = xs; a.y_stride = ys; a.mode = NaxDenseMode::Residual;
                return N().dense_gemm(s, a);
            }));
            size_t rbad = 0;
            std::vector<double> rgot(size_t(c.m) * c.n), rref(size_t(c.m) * c.n);
            for (uint32_t m = 0; m < c.m; ++m)
                for (uint32_t n = 0; n < c.n; ++n) {
                    const size_t yi = size_t(m) * ys + n, ai = size_t(m) * c.n + n;
                    const uint16_t tw = f2bf(bf2f(Y0[yi]) + rA(accf[ai]));
                    rbad += br.as<uint16_t>()[yi] != tw;
                    rgot[ai] = bf2f(br.as<uint16_t>()[yi]);
                    rref[ai] = rAd(double(bf2f(Y0[yi])) + rAd(acc[ai]));
                }
            report(rbad == 0, "M=%u N=%u: residual epilogue == rA(Y0 + rA(acc)) twin (bitwise; %zu diffs)", c.m, c.n,
                   rbad);
            check_tol("residual epilogue vs FP64", rgot, rref, Tol{8e-3, 4e-3});
        }
    }

    // Fused HcWrite (hc = 4) == CPU twin (qw4_hc_write_elem) on the kernel's own Y.
    {
        const uint32_t M = 70, Nn = 192, Kk = 384, hc = 4;
        auto X = rand_bf16(size_t(M) * Kk, -1.0f, 1.0f);
        auto W = rand_bf16(size_t(Nn) * Kk, -0.1f, 0.1f);
        auto HX = rand_bf16(size_t(M) * hc * Nn, -2.0f, 2.0f);
        std::vector<uint16_t> inj(size_t(M) * hc);
        for (auto& v : inj) v = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        Buf bx = make_buf_from(X), bw = make_buf_from(W), bhx = make_buf_from(HX), binj = make_buf_from(inj);
        Buf by = make_buf(size_t(M) * Nn * 2);
        fill_sentinel(by);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            NaxDenseGemmArgs a{};
            a.x = bx.view(); a.w = bw.view(); a.y = by.view(); a.hc_x = bhx.view(); a.hc_inj = binj.view();
            a.m = M; a.n = Nn; a.k = Kk; a.mode = NaxDenseMode::HcWrite; a.hc_count = hc;
            return N().dense_gemm(s, a);
        }));
        size_t bad = 0;
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t st = 0; st < hc; ++st)
                for (uint32_t n = 0; n < Nn; ++n) {
                    const size_t xi = (size_t(m) * hc + st) * Nn + n;
                    const uint16_t tw = hc_write_elem(HX[xi], bf2f(by.as<uint16_t>()[size_t(m) * Nn + n]),
                                                      bf2f(inj[size_t(m) * hc + st]));
                    bad += bhx.as<uint16_t>()[xi] != tw;
                }
        report(count_sentinel_u16(by.as<uint16_t>(), size_t(M) * Nn) == 0 && bad == 0,
               "fused HcWrite epilogue: X_s == rA(X_s + rA(Y * inj_s)) twin on the kernel's Y (bitwise; %zu diffs)", bad);
        const std::vector<double> acc = dense_ref(X, Kk, W, M, Nn, Kk);
        std::vector<double> ref(acc.size());
        for (size_t i = 0; i < acc.size(); ++i) ref[i] = rAd(acc[i]);
        check_tol("HcWrite mode Y vs FP64", bf16_to_d(by.as<uint16_t>(), ref.size()), ref, Tol{8e-3, 4e-3});
    }

    // Argument validation.
    {
        Buf b = make_buf(4096);
        NaxDenseGemmArgs a{};
        a.x = b.view(); a.w = b.view(); a.y = b.view(); a.m = 1; a.n = 8; a.k = 12;
        Status st = Status::Ok();
        (void)run_frame([&](MetalCommandStream& s) {
            st = N().dense_gemm(s, a);
            return Status::Ok();
        });
        report(!st.ok(), "dense_gemm rejects K %% 8 != 0 (%s)", st.message.c_str());
    }
}

// =========================================================================================================
// 2. FP8_Block128 MoE
// =========================================================================================================
struct MoeW {
    uint32_t E = 0, D = 0, I = 0;
    std::vector<uint8_t> wg, wu, wd;
    std::vector<float> sg, su, sd;
    Buf b_wg, b_sg, b_wu, b_su, b_wd, b_sd;
    MoeExpertWeights ew() const {
        return MoeExpertWeights{b_wg.view(), b_sg.view(), b_wu.view(), b_su.view(), b_wd.view(), b_sd.view(), E, D, I};
    }
};

// `zero_col` >= 0: gate/up weight column zero_col is +0 for every expert (amax probes put the huge
// activation there, so Path B stays exact while a half cast (Path A) would produce Inf * 0 = NaN).
MoeW make_moe_w(uint32_t E, uint32_t D, uint32_t I, int zero_col) {
    MoeW m;
    m.E = E;
    m.D = D;
    m.I = I;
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
    if (zero_col >= 0)
        for (size_t r = 0; r < size_t(E) * I; ++r) m.wg[r * D + size_t(zero_col)] = m.wu[r * D + size_t(zero_col)] = 0;
    m.sg = scales(size_t(E) * (I / 128) * (D / 128));
    m.su = scales(size_t(E) * (I / 128) * (D / 128));
    m.sd = scales(size_t(E) * (D / 128) * (I / 128));
    m.b_wg = make_buf_from(m.wg); m.b_sg = make_buf_from(m.sg);
    m.b_wu = make_buf_from(m.wu); m.b_su = make_buf_from(m.su);
    m.b_wd = make_buf_from(m.wd); m.b_sd = make_buf_from(m.sd);
    return m;
}

// Random routing: top_k distinct experts per token (deliberately skewed so some experts span several M tiles
// and others stay empty), BF16 weights.
void make_routing(uint32_t T, uint32_t k, uint32_t E, std::vector<int>& ids, std::vector<uint16_t>& wts) {
    ids.resize(size_t(T) * k);
    wts.resize(size_t(T) * k);
    std::vector<int> pool(E);
    for (uint32_t t = 0; t < T; ++t) {
        std::iota(pool.begin(), pool.end(), 0);
        for (uint32_t s = 0; s < k; ++s) {
            // Bias towards low ids: pick among the first half with probability 1/2.
            const uint32_t lim = (irand(0, 1) == 0 && E - s > E / 2) ? std::max<uint32_t>(E / 2 - s, 1) : E - s;
            const uint32_t j = s + uint32_t(irand(0, int(lim) - 1));
            std::swap(pool[s], pool[j]);
            ids[size_t(t) * k + s] = pool[s];
            wts[size_t(t) * k + s] = f2bf(urand(0.02f, 0.4f));
        }
    }
}

struct MoeRefIn {
    const std::vector<uint16_t>* x;
    const std::vector<int>* ids;
    const std::vector<uint16_t>* wts;
    const std::vector<uint16_t>* sh;    // optional [T, D]
    const std::vector<uint16_t>* gate;  // optional [T]
    uint32_t T, k;
};

// FP64 oracle (contract §7.4 rounding points). `hf`: --hf-bitwise-moe combine (BF16 rounding after every add in
// ascending expert id order, as HF's per-expert index_add_ on a BF16 buffer) instead of one final rounding.
std::vector<double> moe_ref(const MoeW& m, const MoeRefIn& in, bool hf = false) {
    const uint32_t D = m.D, I = m.I, k = in.k;
    std::vector<double> dec(256);
    for (int c = 0; c < 256; ++c) dec[size_t(c)] = e4m3_to_double(uint8_t(c));
    auto fp8dot = [&](const std::vector<uint8_t>& W, const std::vector<float>& S, uint32_t e, uint32_t n, uint32_t Nn,
                      uint32_t Kk, const double* xv) {
        double acc = 0;
        const uint8_t* wr = W.data() + (size_t(e) * Nn + n) * Kk;
        const float* sr = S.data() + (size_t(e) * (Nn / 128) + n / 128) * (Kk / 128);
        for (uint32_t kb = 0; kb < Kk / 128; ++kb) {
            double part = 0;
            for (uint32_t i = kb * 128; i < kb * 128 + 128; ++i)
                if (wr[i] != 0) part += dec[wr[i]] * xv[i];
            acc += part * sr[kb];
        }
        return acc;
    };
    std::vector<double> ref(size_t(in.T) * D, std::nan(""));
    for (uint32_t t = 0; t < in.T; ++t) {
        std::vector<double> xv(D);
        for (uint32_t i = 0; i < D; ++i) xv[i] = bf2f((*in.x)[size_t(t) * D + i]);
        std::vector<std::pair<int, std::vector<double>>> ys;
        for (uint32_t s = 0; s < k; ++s) {
            const uint32_t e = uint32_t((*in.ids)[size_t(t) * k + s]);
            const double wk = bf2f((*in.wts)[size_t(t) * k + s]);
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
        double sig = 0;
        if (in.sh != nullptr) sig = rAd(sigmoid_d(bf2f((*in.gate)[t])));
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0;
            for (auto& ye : ys) acc = hf ? rAd(acc + ye.second[d]) : acc + ye.second[d];
            const double shv = in.sh != nullptr ? rAd(sig * bf2f((*in.sh)[size_t(t) * D + d])) : 0.0;
            ref[size_t(t) * D + d] = rAd(acc + shv);
        }
    }
    return ref;
}

struct NaxMoeRun {
    Buf out, ws, stats;
};

Status nax_moe_encode(MetalCommandStream& s, const MoeW& m, const BufferView& x, const BufferView& ids,
                      const BufferView& wts, const BufferView& out, const BufferView& ws, const BufferView& stats,
                      uint32_t T, uint32_t k, NaxMoePath path, const BufferView& sh = {}, const BufferView& gate = {},
                      bool hf = false, const BufferView& hcx = {}, const BufferView& hcinj = {}) {
    NaxMoeArgs a{};
    a.x = x; a.ids = ids; a.weights = wts; a.ew = m.ew(); a.out = out; a.workspace = ws; a.path_stats = stats;
    a.tokens = T; a.top_k = k; a.force_path = path;
    if (sh.valid()) {
        a.has_shared = true; a.shared = sh; a.shared_gate = gate;
    }
    a.hf_bitwise = hf;
    if (hcx.valid()) {
        a.hc_fuse = true; a.hc_x = hcx; a.hc_inj = hcinj;
    }
    return N().moe(s, a);
}

// SIMT M2 chain over 8-row blocks: union -> gate_up -> down -> combine (routing given).
struct SimtMoeScratch {
    Buf uids, ucnt, h, y;
};

SimtMoeScratch make_simt_moe_scratch(const MoeW& m, uint32_t T, uint32_t k) {
    SimtMoeScratch sc;
    const uint32_t nb = (T + 7) / 8;
    sc.uids = make_buf(size_t(nb) * 8 * k * 4);
    sc.ucnt = make_buf(size_t(nb) * 16);
    sc.h = make_buf(size_t(T) * k * m.I * 2);
    sc.y = make_buf(size_t(T) * k * m.D * 2);
    return sc;
}

Status simt_moe_encode(MetalCommandStream& s, const MoeW& m, const SimtMoeScratch& sc, const Buf& x, const Buf& ids,
                       const Buf& wts, const Buf& out, uint32_t T, uint32_t k, const Buf* sh = nullptr,
                       const Buf* gate = nullptr) {
    const uint32_t D = m.D, I = m.I;
    for (uint32_t r0 = 0; r0 < T; r0 += 8) {
        const uint32_t rr = std::min<uint32_t>(8, T - r0);
        const uint32_t b = r0 / 8;
        const BufferView vid = ids.at(uint64_t(r0) * k * 4, uint64_t(rr) * k * 4);
        const BufferView vwt = wts.at(uint64_t(r0) * k * 2, uint64_t(rr) * k * 2);
        const BufferView vui = sc.uids.at(uint64_t(b) * 8 * k * 4, uint64_t(8) * k * 4);
        const BufferView vuc = sc.ucnt.at(uint64_t(b) * 16, 16);
        const BufferView vh = sc.h.at(uint64_t(r0) * k * I * 2, uint64_t(rr) * k * I * 2);
        const BufferView vy = sc.y.at(uint64_t(r0) * k * D * 2, uint64_t(rr) * k * D * 2);
        MoeUnionArgs ua{vid, vui, vuc, rr, k, m.E};
        TRY_ST(K().moe_union(s, ua));
        bar(s);
        MoeGateUpArgs gu{};
        gu.x = x.at(uint64_t(r0) * D * 2, uint64_t(rr) * D * 2); gu.ids = vid; gu.union_ids = vui; gu.union_count = vuc;
        gu.h = vh; gu.ew = m.ew(); gu.rows = rr; gu.top_k = k;
        TRY_ST(K().moe_gate_up(s, gu));
        bar(s);
        MoeDownArgs dn{};
        dn.h = vh; dn.ids = vid; dn.weights = vwt; dn.union_ids = vui; dn.union_count = vuc; dn.y = vy; dn.ew = m.ew();
        dn.rows = rr; dn.top_k = k;
        TRY_ST(K().moe_down(s, dn));
        bar(s);
        MoeCombineArgs cb{};
        cb.y_experts = vy; cb.ids = vid; cb.out = out.at(uint64_t(r0) * D * 2, uint64_t(rr) * D * 2);
        cb.rows = rr; cb.top_k = k; cb.d_model = D; cb.has_shared = sh != nullptr;
        if (sh != nullptr) {
            cb.shared = sh->at(uint64_t(r0) * D * 2, uint64_t(rr) * D * 2);
            cb.shared_gate = gate->at(uint64_t(r0) * 2, uint64_t(rr) * 2);
        }
        TRY_ST(K().moe_combine(s, cb));
    }
    return Status::Ok();
}

void test_moe() {
    std::printf("\n== qw4_fp8b128_moe_prefill_nax: bucketing + grouped gate/up/SwiGLU + down + combine ==\n");
    const uint32_t E = 16, D = 512, I = 256, k = 8;
    const int zcol = 5;
    MoeW m = make_moe_w(E, D, I, zcol);
    for (uint32_t T : {1u, 37u, 200u}) {
        auto x = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
        std::vector<int> ids;
        std::vector<uint16_t> wts;
        make_routing(T, k, E, ids, wts);
        auto sh = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
        auto gate = rand_bf16(T, -3.0f, 3.0f);
        Buf bx = make_buf_from(x), bi = make_buf_from(ids), bw = make_buf_from(wts), bsh = make_buf_from(sh),
            bg = make_buf_from(gate);
        Buf ws = make_buf(nax_moe_workspace_bytes(T, k, E, D, I));
        fill_sentinel(ws);
        Buf out = make_buf(size_t(T) * D * 2), stats = make_buf(16);
        fill_sentinel(out);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), out.view(), ws.view(), stats.view(), T, k,
                                  NaxMoePath::Auto, bsh.view(), bg.view());
        }));
        MoeRefIn ri{&x, &ids, &wts, &sh, &gate, T, k};
        const std::vector<double> ref = moe_ref(m, ri);
        char nm[200];
        std::snprintf(nm, sizeof nm, "T=%u E=%u top-%u: MoE out (+ shared) vs FP64 oracle (sentinels %zu)", T, E, k,
                      count_sentinel_u16(out.as<uint16_t>(), ref.size()));
        check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 2e-3});
        const uint32_t* st = stats.as<uint32_t>();
        report(st[1] == 0 && st[3] == 0 && st[0] > 0 && st[2] > 0,
               "T=%u: |x| <= 65504 everywhere -> Path A for every tile (gate_up A=%u B=%u, down A=%u B=%u)", T, st[0],
               st[1], st[2], st[3]);
        // SIMT parity.
        SimtMoeScratch sc = make_simt_moe_scratch(m, T, k);
        Buf os = make_buf(size_t(T) * D * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return simt_moe_encode(s, m, sc, bx, bi, bw, os, T, k, &bsh, &bg);
        }));
        check_tol("  SIMT chain (reference point) vs FP64", bf16_to_d(os.as<uint16_t>(), ref.size()), ref,
                  Tol{1.5e-2, 2e-3});
        parity_info("MoE out", out.as<uint16_t>(), os.as<uint16_t>(), ref.size());
        std::snprintf(nm, sizeof nm, "T=%u: NAX MoE vs SIMT Qwen4Kernels chain (SIMT as reference)", T);
        check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), bf16_to_d(os.as<uint16_t>(), ref.size()),
                  Tol{1.5e-2, 2e-3});

        // Forced Path B on the same data (exact E4M3 -> bfloat decode) and forced Path A.
        for (NaxMoePath p : {NaxMoePath::ForceB, NaxMoePath::ForceA}) {
            Buf o2 = make_buf(size_t(T) * D * 2), st2 = make_buf(16);
            fill_sentinel(o2);
            fill_sentinel(ws); // no stale workspace rows from the previous path may hide a missing write
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), o2.view(), ws.view(), st2.view(), T, k, p,
                                      bsh.view(), bg.view());
            }));
            const uint32_t* s2 = st2.as<uint32_t>();
            const bool b = p == NaxMoePath::ForceB;
            std::snprintf(nm, sizeof nm, "T=%u forced Path %s vs FP64 (stats A=%u/%u B=%u/%u)", T, b ? "B" : "A", s2[0],
                          s2[2], s2[1], s2[3]);
            const bool path_ok = b ? (s2[0] == 0 && s2[2] == 0 && s2[1] > 0) : (s2[1] == 0 && s2[3] == 0 && s2[0] > 0);
            report(path_ok, "T=%u: force_path %s honoured by every tile", T, b ? "B" : "A");
            check_tol(nm, bf16_to_d(o2.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 2e-3});
            if (b) parity_info("MoE out", o2.as<uint16_t>(), out.as<uint16_t>(), ref.size(), "Path B", "Path A");
        }

        // Determinism: a second run is bitwise identical (deterministic bucketing, no output atomics).
        {
            Buf o3 = make_buf(size_t(T) * D * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), o3.view(), ws.view(), {}, T, k,
                                      NaxMoePath::Auto, bsh.view(), bg.view());
            }));
            report(same_bytes(o3.as<uint16_t>(), out.as<uint16_t>(), size_t(T) * D * 2),
                   "T=%u: re-run bitwise identical (deterministic bucketing)", T);
        }

        if (T == 37) {
            // hf_bitwise combine + fused HcWrite (twin on the kernel's own out), no shared expert.
            Buf o4 = make_buf(size_t(T) * D * 2), o5 = make_buf(size_t(T) * D * 2);
            auto HX = rand_bf16(size_t(T) * 4 * D, -2.0f, 2.0f);
            std::vector<uint16_t> inj(size_t(T) * 4);
            for (auto& v : inj) v = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
            Buf bhx = make_buf_from(HX), binj = make_buf_from(inj);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                TRY_ST(nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), o4.view(), ws.view(), {}, T, k,
                                      NaxMoePath::Auto, {}, {}, true));
                bar(s);
                return Status::Ok();
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), o5.view(), ws.view(), {}, T, k,
                                      NaxMoePath::Auto, {}, {}, false, bhx.view(), binj.view());
            }));
            MoeRefIn r2{&x, &ids, &wts, nullptr, nullptr, T, k};
            const std::vector<double> ref2 = moe_ref(m, r2);
            const std::vector<double> ref2h = moe_ref(m, r2, true);
            check_tol("T=37 hf_bitwise combine (no shared) vs FP64 HF per-add-rounded oracle",
                      bf16_to_d(o4.as<uint16_t>(), ref2h.size()), ref2h, Tol{1.5e-2, 2e-3});
            {
                const TolResult tc = measure_tol(bf16_to_d(o4.as<uint16_t>(), ref2.size()), ref2, Tol{1.5e-2, 2e-3});
                info("T=37 hf_bitwise vs canonical-combine oracle: rel_l2 = %.3e (expected > 0: per-add rounding)",
                     tc.rel);
            }
            check_tol("T=37 hc_fuse out (no shared) vs FP64", bf16_to_d(o5.as<uint16_t>(), ref2.size()), ref2,
                      Tol{1.5e-2, 2e-3});
            size_t bad = 0;
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t s2 = 0; s2 < 4; ++s2)
                    for (uint32_t d = 0; d < D; ++d) {
                        const size_t xi = (size_t(t) * 4 + s2) * D + d;
                        bad += bhx.as<uint16_t>()[xi] !=
                               hc_write_elem(HX[xi], bf2f(o5.as<uint16_t>()[size_t(t) * D + d]), bf2f(inj[size_t(t) * 4 + s2]));
                    }
            report(bad == 0, "T=37 fused HcWrite in the NAX combine == rA(X + rA(out * inj)) twin (bitwise; %zu diffs)",
                   bad);
        }
    }

    // Path A / Path B range guard driven by the activation amax. Token 3 carries the probe value in column
    // `zcol` whose gate/up weights are +0: exact math contributes 0, Path B (bfloat) keeps that, a half cast of
    // |x| > 65504 would be Inf and Inf * 0 = NaN.
    std::printf("  -- Path A / Path B range guard (probe at token 3, column %d; gate/up weights there are 0) --\n", zcol);
    const uint32_t T = 24;
    auto x = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
    std::vector<int> ids;
    std::vector<uint16_t> wts;
    make_routing(T, k, E, ids, wts);
    Buf bi = make_buf_from(ids), bw = make_buf_from(wts);
    Buf ws = make_buf(nax_moe_workspace_bytes(T, k, E, D, I));
    MoeRefIn ri{&x, &ids, &wts, nullptr, nullptr, T, k};
    const std::vector<double> ref = moe_ref(m, ri); // probe column has zero weights -> same reference
    struct Probe {
        const char* name;
        float value;
        bool expect_b;
        bool finite;
    };
    const Probe probes[] = {
        {"65280 (largest BF16 <= 65504)", 65280.0f, false, true},
        {"65504 (-> BF16 65536 by RNE)", 65504.0f, true, true},
        {"65520 (-> BF16 65536 by RNE)", 65520.0f, true, true},
        {"1e20", 1e20f, true, true},
        {"+Inf", INFINITY, true, false},
    };
    for (const Probe& pr : probes) {
        std::vector<uint16_t> xp = x;
        xp[size_t(3) * D + zcol] = f2bf(pr.value);
        Buf bx = make_buf_from(xp), out = make_buf(size_t(T) * D * 2), stats = make_buf(16);
        fill_sentinel(out);
        fill_sentinel(ws);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), out.view(), ws.view(), stats.view(), T, k,
                                  NaxMoePath::Auto);
        }));
        const uint32_t* st = stats.as<uint32_t>();
        // Token 3 sits in exactly top_k expert tiles (<= 24 rows per expert -> one tile each). Its h row stays
        // finite (zero weights) except for +Inf, where Inf * 0 = NaN propagates into h and the down guard
        // (NaN bits > 65504 bits) must route those tiles to Path B as well.
        const uint32_t want_dn_b = pr.finite ? 0u : k;
        const bool path_ok = (pr.expect_b ? (st[1] == k) : (st[1] == 0)) && st[3] == want_dn_b;
        report(path_ok, "probe %s (BF16 0x%04X): gate_up Path B tiles = %u (expected %u), down Path B = %u (expected %u)",
               pr.name, unsigned(f2bf(pr.value)), st[1], pr.expect_b ? k : 0u, st[3], want_dn_b);
        std::vector<double> got = bf16_to_d(out.as<uint16_t>(), ref.size()), rr = ref;
        // Exclude the Inf token from the comparison (its output is NaN by IEEE: Inf * 0).
        if (!pr.finite) {
            got.erase(got.begin() + 3 * D, got.begin() + 4 * D);
            rr.erase(rr.begin() + 3 * D, rr.begin() + 4 * D);
        }
        char nm[200];
        std::snprintf(nm, sizeof nm, "probe %s: outputs%s vs FP64 (huge value x zero weight contributes 0)", pr.name,
                      pr.finite ? "" : " of the 23 finite tokens");
        check_tol(nm, got, rr, Tol{1.5e-2, 2e-3});
    }
    // Negative control: forcing Path A on the 1e20 probe must break token 3 (proves the probe is sensitive).
    {
        std::vector<uint16_t> xp = x;
        xp[size_t(3) * D + zcol] = f2bf(1e20f);
        Buf bx = make_buf_from(xp), out = make_buf(size_t(T) * D * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), out.view(), ws.view(), {}, T, k,
                                  NaxMoePath::ForceA);
        }));
        size_t nonfinite = 0;
        for (uint32_t d = 0; d < D; ++d) nonfinite += !std::isfinite(bf2f(out.as<uint16_t>()[size_t(3) * D + d]));
        report(nonfinite > 0, "negative control: forced Path A on the 1e20 probe overflows half (%zu/%u non-finite)",
               nonfinite, D);
    }
}

// =========================================================================================================
// 3. GatedDeltaNet chunked prefill
// =========================================================================================================
constexpr uint32_t kDk = 128;

void gdn_oracle(const uint16_t* qkv, uint32_t stride, const float* beta, const float* g, uint32_t T, uint32_t hv,
                uint32_t hk, std::vector<double>& S, std::vector<double>* out) {
    const uint32_t D = kDk;
    for (uint32_t t = 0; t < T; ++t) {
        const uint16_t* row = qkv + size_t(t) * stride;
        for (uint32_t j = 0; j < hv; ++j) {
            const uint32_t h = j / (hv / hk);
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
        for (uint32_t t = 0; t < T; t += 3) in.g[size_t(t) * hv + 1] = -40.0f;
    return in;
}

Status nax_gdn_encode(MetalCommandStream& s, const BufferView& qkv, const BufferView& beta, const BufferView& g,
                      const BufferView& ws, const BufferView& sin, const BufferView& sout, const BufferView& out,
                      uint32_t T, uint32_t hv, uint32_t hk) {
    NaxGdnArgs a{};
    a.qkv = qkv; a.beta = beta; a.g = g; a.workspace = ws; a.state_in = sin; a.state_out = sout; a.out = out;
    a.tokens = T; a.hv = hv; a.hk = hk;
    return N().gdn_chunk(s, a);
}

void test_gdn() {
    std::printf("\n== qw4_gdn_prefill_nax: C = 64 WY/UT chunks, split-precision NAX, FP32 state ==\n");
    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    for (uint32_t T : {64u, 128u, 256u, 19u, 100u}) {
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), so = make_buf(SN * 4), bo = make_buf(size_t(T) * Hv * kDk * 2);
        fill_sentinel(ws);
        fill_sentinel(so);
        fill_sentinel(bo);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), so.view(), bo.view(), T, Hv, Hk);
        }));
        std::vector<double> S(S0.begin(), S0.end()), out;
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[160];
        report(count_sentinel_u16(bo.as<uint16_t>(), out.size()) == 0 && count_sentinel_u32(so.as<uint32_t>(), SN) == 0,
               "T=%u: no surviving sentinel (out, state)", T);
        std::snprintf(nm, sizeof nm, "T=%u NAX chunked out vs FP64 recurrent oracle", T);
        check_tol(nm, bf16_to_d(bo.as<uint16_t>(), out.size()), out, Tol{2e-2, 8e-3});
        std::snprintf(nm, sizeof nm, "T=%u NAX chunked FP32 state vs FP64 recurrent oracle", T);
        check_tol(nm, f32_to_d(so.as<float>(), SN), S, Tol{5e-4, 1e-4});
        // SIMT parity.
        Buf work = make_buf(gdn_chunk_work_bytes(T, Hv)), so2 = make_buf(SN * 4), bo2 = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnChunkArgs a{bq.view(), bb.view(), bg.view(), work.view(), bs.view(), so2.view(), bo2.view(), T, Hv, Hk, 0};
            return K().gdn_chunk(s, a);
        }));
        parity_info("GDN out", bo.as<uint16_t>(), bo2.as<uint16_t>(), out.size());
        std::snprintf(nm, sizeof nm, "T=%u NAX out vs SIMT Qwen4Kernels::gdn_chunk (SIMT as reference)", T);
        check_tol(nm, bf16_to_d(bo.as<uint16_t>(), out.size()), bf16_to_d(bo2.as<uint16_t>(), out.size()),
                  Tol{2e-2, 8e-3});
        std::snprintf(nm, sizeof nm, "T=%u NAX FP32 state vs SIMT gdn_chunk state", T);
        check_tol(nm, f32_to_d(so.as<float>(), SN), f32_to_d(so2.as<float>(), SN), Tol{5e-4, 1e-4});
    }

    // State aliasing (state_out == state_in) gives the same bits as separate buffers.
    {
        const uint32_t T = 100;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, false);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g);
        Buf sa = make_buf_from(S0), sb = make_buf_from(S0), so = make_buf(SN * 4);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        Buf o1 = make_buf(size_t(T) * Hv * kDk * 2), o2 = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sa.view(), so.view(), o1.view(), T, Hv, Hk);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sb.view(), sb.view(), o2.view(), T, Hv, Hk);
        }));
        report(same_bytes(so.as<float>(), sb.as<float>(), SN * 4) &&
                   same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), size_t(T) * Hv * kDk * 2),
               "state_out aliasing state_in == separate buffers (bitwise)");
    }

    // resume_grid_bitwise.
    {
        const uint32_t T = 192;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
        const size_t ob = size_t(Hv) * kDk * 2;
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& sin, Buf& sout, Buf& out) -> Status {
            Buf ws = make_buf(nax_gdn_workspace_bytes(n, Hv, Hk));
            return run_frame([&](MetalCommandStream& s) {
                return nax_gdn_encode(s, bq.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2),
                                      bb.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4),
                                      bg.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4), ws.view(), sin, sout.view(),
                                      out.view(), n, Hv, Hk);
            });
        };
        Buf s_c128 = make_buf(SN * 4), o_c128 = make_buf(128 * ob);
        REQUIRE_OK(run_seg(0, 128, bs0.view(), s_c128, o_c128));
        Buf s1 = make_buf(SN * 4), o1 = make_buf(64 * ob);
        REQUIRE_OK(run_seg(0, 64, bs0.view(), s1, o1));
        Buf s2 = make_buf(SN * 4), o2 = make_buf(64 * ob);
        REQUIRE_OK(run_seg(64, 64, s1.view(), s2, o2));
        const bool ok128 = same_bytes(o_c128.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o_c128.as<uint8_t>() + 64 * ob, o2.as<uint8_t>(), 64 * ob) &&
                           same_bytes(s_c128.as<float>(), s2.as<float>(), SN * 4);
        size_t od = 0, sd = 0;
        for (size_t i = 0; i < 64 * ob / 2; ++i) od += o_c128.as<uint16_t>()[64 * ob / 2 + i] != o2.as<uint16_t>()[i];
        for (size_t i = 0; i < SN; ++i) sd += s_c128.as<uint32_t>()[i] != s2.as<uint32_t>()[i];
        report(ok128, "resume_grid_bitwise: cold [0,128) == [0,64) + resumed [64,128) (outputs + FP32 state; "
                      "%zu out / %zu state words differ)", od, sd);
        Buf s_c192 = make_buf(SN * 4), o_c192 = make_buf(192 * ob);
        REQUIRE_OK(run_seg(0, 192, bs0.view(), s_c192, o_c192));
        Buf s3 = make_buf(SN * 4), o3 = make_buf(128 * ob);
        REQUIRE_OK(run_seg(64, 128, s1.view(), s3, o3));
        const bool ok192 = same_bytes(o_c192.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o_c192.as<uint8_t>() + 64 * ob, o3.as<uint8_t>(), 128 * ob) &&
                           same_bytes(s_c192.as<float>(), s3.as<float>(), SN * 4);
        report(ok192, "resume_grid_bitwise: cold [0,192) == [0,64) + resumed [64,192) (0-bit diff)");
        // Tail resume: cold [0,100) == [0,64) + resumed [64,100).
        Buf s_c100 = make_buf(SN * 4), o_c100 = make_buf(100 * ob);
        REQUIRE_OK(run_seg(0, 100, bs0.view(), s_c100, o_c100));
        Buf s4 = make_buf(SN * 4), o4 = make_buf(36 * ob);
        REQUIRE_OK(run_seg(64, 36, s1.view(), s4, o4));
        const bool ok100 = same_bytes(o_c100.as<uint8_t>(), o1.as<uint8_t>(), 64 * ob) &&
                           same_bytes(o_c100.as<uint8_t>() + 64 * ob, o4.as<uint8_t>(), 36 * ob) &&
                           same_bytes(s_c100.as<float>(), s4.as<float>(), SN * 4);
        report(ok100, "resume_grid_bitwise (tail chunk): cold [0,100) == [0,64) + resumed [64,100) (0-bit diff)");
    }
}

// =========================================================================================================
// 4. Attention (head_dim 256, dense causal + QSA sparse)
// =========================================================================================================
constexpr uint32_t kQd = 128;

struct KvFixture {
    uint32_t H = 16, Hk = 2, Dh = 256, PT = 64, npos = 0, npages = 0;
    std::vector<int> page_table;
    std::vector<uint16_t> K, V;
    Buf kpool, vpool, pt;
};

KvFixture make_kv(uint32_t npos, uint32_t extra_pages) {
    KvFixture f;
    f.npos = npos;
    f.npages = (npos + f.PT - 1) / f.PT + extra_pages;
    f.page_table.resize(f.npages);
    std::iota(f.page_table.begin(), f.page_table.end(), 0);
    std::shuffle(f.page_table.begin(), f.page_table.end(), g_rng); // non-contiguous pages
    f.K = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    f.V = rand_bf16(size_t(npos) * f.Hk * f.Dh, -1.0f, 1.0f);
    const size_t page_elems = size_t(f.PT) * f.Hk * f.Dh;
    f.kpool = make_buf(f.npages * page_elems * 2);
    f.vpool = make_buf(f.npages * page_elems * 2);
    f.pt = make_buf_from(f.page_table);
    return f;
}

void kv_host_write(const KvFixture& f, uint32_t n, uint16_t* kp, uint16_t* vp) {
    const size_t row = size_t(f.Hk) * f.Dh;
    for (uint32_t p = 0; p < n; ++p) {
        const size_t a = (size_t(uint32_t(f.page_table[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(kp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(vp + a, &f.V[size_t(p) * row], row * 2);
    }
}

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

AttnArgs attn_args(const KvFixture& f, const Buf& qg, const Buf& out, uint32_t pos0, uint32_t rows,
                   const BufferView& kp, const BufferView& vp, const BufferView& pt) {
    AttnArgs a{};
    const uint32_t qgs = f.H * 2 * f.Dh;
    a.q = qg.view();
    a.gate = qg.from(uint64_t(f.Dh) * 2);
    a.k_pool = kp; a.v_pool = vp; a.page_table = pt; a.out = out.view();
    a.rows = rows; a.pos0 = pos0; a.heads = f.H; a.hk = f.Hk; a.head_dim = f.Dh; a.page_tokens = f.PT;
    a.q_row_stride = qgs; a.q_head_stride = 2 * f.Dh; a.g_row_stride = qgs; a.g_head_stride = 2 * f.Dh;
    return a;
}

std::vector<uint16_t> make_qg(const KvFixture& f, uint32_t R) {
    const uint32_t qgs = f.H * 2 * f.Dh;
    auto qg = rand_bf16(size_t(R) * qgs, -1.0f, 1.0f);
    for (size_t i = 0; i < qg.size(); ++i)
        if ((i / f.Dh) % 2 == 0) qg[i] = f2bf(bf2f(qg[i]) * 3.0f); // sharper softmax
    return qg;
}

// QSA selection via the M2 indexer kernels; fills `visible` (contract §6.5 incl. dense regime rows).
bool make_selection(uint32_t pos0, uint32_t R, Buf& sel, Buf& cnt, std::vector<std::vector<uint32_t>>& visible) {
    const uint32_t ng = (pos0 + R) / 4;
    Buf pool = make_buf_from(rand_bf16(size_t(ng) * kQd, -1.0f, 1.0f));
    Buf iq = make_buf_from(rand_bf16(size_t(R) * 4 * kQd, -1.0f, 1.0f));
    Buf sc = make_buf(size_t(R) * ng * 4);
    sel = make_buf(size_t(R) * kQsaBudgetGroups * 4);
    cnt = make_buf(size_t(R) * 4);
    const Status st = run_frame([&](MetalCommandStream& s) {
        QsaScoreArgs a{iq.view(), pool.view(), sc.view(), R, pos0, 4, 0, kQd, ng};
        TRY_ST(K().qsa_score(s, a));
        bar(s);
        QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), R, pos0, kQsaBudgetGroups, ng, 0};
        return K().qsa_topk(s, t);
    });
    if (!st.ok()) {
        report(false, "make_selection: %s", st.message.c_str());
        return false;
    }
    visible.assign(R, {});
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = pos0 + r, cg = (t + 1) / 4;
        if (cg <= kQsaBudgetGroups) {
            for (uint32_t p = 0; p <= t; ++p) visible[r].push_back(p);
            continue;
        }
        const float* srow = sc.as<float>() + size_t(r) * ng;
        std::vector<int> ord(cg);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return srow[a] > srow[b]; });
        ord.resize(kQsaBudgetGroups);
        std::sort(ord.begin(), ord.end());
        for (int g : ord)
            for (uint32_t o = 0; o < 4; ++o) visible[r].push_back(4 * uint32_t(g) + o);
        for (uint32_t p = 4 * cg; p <= t; ++p) visible[r].push_back(p);
    }
    return true;
}

void test_attention() {
    std::printf("\n== qw4_attn_prefill_nax: head_dim 256, H = 16, Hk = 2, paged BF16 KV (shuffled pages) ==\n");
    struct Case {
        uint32_t T, pos0;
    };
    const Case cases[] = {{1, 0}, {33, 0}, {128, 0}, {256, 0}, {1, 300}, {33, 77}, {128, 64}, {256, 129}};
    for (const Case& c : cases) {
        KvFixture f = make_kv(c.pos0 + c.T, 1);
        kv_host_write(f, c.pos0 + c.T, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
        auto qg = make_qg(f, c.T);
        Buf bqg = make_buf_from(qg), out = make_buf(size_t(c.T) * HD * 2), outr = make_buf(size_t(c.T) * HD * 2);
        fill_sentinel(out);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(N().attention(s, attn_args(f, bqg, out, c.pos0, c.T, f.kpool.view(), f.vpool.view(), f.pt.view())));
            return K().attn_ref(s, attn_args(f, bqg, outr, c.pos0, c.T, f.kpool.view(), f.vpool.view(), f.pt.view()));
        }));
        std::vector<double> ref;
        for (uint32_t r = 0; r < c.T; ++r) {
            std::vector<uint32_t> vis(c.pos0 + r + 1);
            std::iota(vis.begin(), vis.end(), 0u);
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, vis, h, ref);
        }
        char nm[200];
        std::snprintf(nm, sizeof nm, "dense causal T=%u pos0=%u vs FP64 (sentinels %zu)", c.T, c.pos0,
                      count_sentinel_u16(out.as<uint16_t>(), ref.size()));
        check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        parity_info("attn", out.as<uint16_t>(), outr.as<uint16_t>(), ref.size());
        std::snprintf(nm, sizeof nm, "dense causal T=%u pos0=%u: NAX vs SIMT attn_ref (SIMT as reference)", c.T, c.pos0);
        check_tol(nm, bf16_to_d(out.as<uint16_t>(), ref.size()), bf16_to_d(outr.as<uint16_t>(), ref.size()),
                  Tol{1.5e-2, 6e-3});
    }

    // QSA sparse prefill across the dense -> sparse boundary (t = 2040..2071; dense iff t <= 2050).
    {
        const uint32_t pos0 = 2040, R = 32;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * f.Dh, HD = f.H * f.Dh;
        auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), out = make_buf(size_t(R) * HD * 2), outr = make_buf(size_t(R) * HD * 2);
        fill_sentinel(out);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        report(visible[10].size() == 2051 && visible[11].size() == 2048 && visible[12].size() == 2049,
               "visible-set sizes: |V(2050)| = %zu (dense), |V(2051)| = %zu, |V(2052)| = %zu (sparse 2048 + tail)",
               visible[10].size(), visible[11].size(), visible[12].size());
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, out, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            TRY_ST(N().attention(s, a));
            a.out = outr.view();
            return K().attn_ref(s, a);
        }));
        std::vector<double> ref;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, visible[r], h, ref);
        report(count_sentinel_u16(out.as<uint16_t>(), ref.size()) == 0, "sparse: no surviving sentinel");
        const size_t nd = size_t(11) * HD;
        std::vector<double> got = bf16_to_d(out.as<uint16_t>(), ref.size());
        check_tol("QSA sparse prefill pos0=2040 T=32 (all rows) vs FP64", got, ref, Tol{1.5e-2, 6e-3});
        check_tol("  dense-regime rows t=2040..2050 vs FP64", std::vector<double>(got.begin(), got.begin() + ptrdiff_t(nd)),
                  std::vector<double>(ref.begin(), ref.begin() + ptrdiff_t(nd)), Tol{1.5e-2, 6e-3});
        check_tol("  sparse-regime rows t=2051..2071 vs FP64", std::vector<double>(got.begin() + ptrdiff_t(nd), got.end()),
                  std::vector<double>(ref.begin() + ptrdiff_t(nd), ref.end()), Tol{1.5e-2, 6e-3});
        // Negative control: the dense oracle for t = 2051 must NOT match (the sparse set really differs).
        {
            std::vector<uint32_t> all(2052);
            std::iota(all.begin(), all.end(), 0u);
            std::vector<double> dref;
            for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(11) * qgs, 2 * f.Dh, all, h, dref);
            std::vector<double> g11(got.begin() + ptrdiff_t(nd), got.begin() + ptrdiff_t(nd + HD));
            const TolResult tr = measure_tol(g11, dref, Tol{1.5e-2, 6e-3});
            info("t=2051 vs a full-causal oracle: rel_l2 = %.3e (sparse selection visible in the output)", tr.rel);
        }
        parity_info("sparse attn", out.as<uint16_t>(), outr.as<uint16_t>(), ref.size());
        check_tol("QSA sparse pos0=2040 T=32: NAX vs SIMT attn_ref (SIMT as reference)",
                  bf16_to_d(out.as<uint16_t>(), ref.size()), bf16_to_d(outr.as<uint16_t>(), ref.size()),
                  Tol{1.5e-2, 6e-3});
        // Rows-split invariance: [2040, 2056) + [2056, 2072) == one call.
        {
            Buf o2 = make_buf(size_t(R) * HD * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                for (uint32_t part = 0; part < 2; ++part) {
                    const uint32_t r0 = part * 16;
                    AttnArgs a = attn_args(f, bqg, o2, pos0 + r0, 16, f.kpool.view(), f.vpool.view(), f.pt.view());
                    a.q = bqg.from(uint64_t(r0) * qgs * 2);
                    a.gate = bqg.from(uint64_t(r0) * qgs * 2 + uint64_t(f.Dh) * 2);
                    a.out = o2.from(uint64_t(r0) * HD * 2);
                    a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4);
                    a.sel_count = cnt.from(uint64_t(r0) * 4);
                    TRY_ST(N().attention(s, a));
                }
                return Status::Ok();
            }));
            if (N().opts().p6l_qsa_bq32) {
                check_tol("sparse BQ32: two 16-row calls vs one 32-row call",
                          bf16_to_d(o2.as<uint16_t>(), ref.size()), bf16_to_d(out.as<uint16_t>(), ref.size()),
                          Tol{1.5e-2, 6e-3});
            } else {
                report(same_bytes(o2.as<uint16_t>(), out.as<uint16_t>(), size_t(R) * HD * 2),
                       "sparse: two 16-row calls == one 32-row call (bitwise; row-local results)");
            }
        }
    }
}

void test_attention_ulong() {
    std::printf("\n== qw4_attn_prefill_nax 64-bit addressing: KV pages beyond 2^32 elements (> 8 GiB pool) ==\n");
    const uint32_t pos0 = 2040, R = 32;
    KvFixture f = make_kv(pos0 + R, 0);
    const uint64_t page_elems = uint64_t(f.PT) * f.Hk * f.Dh, page_bytes = page_elems * 2;
    const uint64_t P0 = (uint64_t(1) << 32) / page_elems + 4;
    const uint64_t big_pages = P0 + 2 * f.npages + 2;
    const uint64_t big_bytes = big_pages * page_bytes;
    MetalBuffer big;
    const Status st = g_gpu->dev->alloc_unwired_shared(big_bytes, &big);
    if (!st.ok() || big.host_ptr == nullptr) {
        skip("could not allocate %.2f GiB unwired KV pool (%s) — 64-bit addressing NOT verified on this machine",
             double(big_bytes) / double(1ull << 30), st.message.c_str());
        return;
    }
    std::vector<int> pt_big(f.npages);
    for (uint32_t i = 0; i < f.npages; ++i) pt_big[i] = int(P0 + 2 * i);
    report(uint64_t(pt_big[0]) * page_elems > (uint64_t(1) << 32), "first KV element offset %" PRIu64 " > 2^32 (pool %.2f GiB)",
           uint64_t(pt_big[0]) * page_elems, double(big_bytes) / double(1ull << 30));
    const size_t row = size_t(f.Hk) * f.Dh;
    uint16_t* bp = static_cast<uint16_t*>(big.host_ptr);
    for (uint32_t p = 0; p < pos0 + R; ++p) {
        const uint64_t a = (uint64_t(uint32_t(pt_big[p / f.PT])) * f.PT + p % f.PT) * row;
        std::memcpy(bp + a, &f.K[size_t(p) * row], row * 2);
        std::memcpy(bp + a + page_elems, &f.V[size_t(p) * row], row * 2);
    }
    kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
    Buf ptb = make_buf_from(pt_big);
    const uint32_t HD = f.H * f.Dh;
    auto qg = make_qg(f, R);
    Buf bqg = make_buf_from(qg), o_small = make_buf(size_t(R) * HD * 2), o_big = make_buf(size_t(R) * HD * 2);
    fill_sentinel(o_small);
    fill_sentinel(o_big);
    Buf sel, cnt;
    std::vector<std::vector<uint32_t>> visible;
    if (!make_selection(pos0, R, sel, cnt, visible)) return;
    const BufferView kbig = big.view(0, big_bytes - page_bytes), vbig = big.view(page_bytes, big_bytes - page_bytes);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        AttnArgs a = attn_args(f, bqg, o_small, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
        a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
        TRY_ST(N().attention(s, a));
        a = attn_args(f, bqg, o_big, pos0, R, kbig, vbig, ptb.view());
        a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
        return N().attention(s, a);
    }));
    std::vector<double> ref;
    const uint32_t qgs = f.H * 2 * f.Dh;
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, visible[r], h, ref);
    check_tol("dense + sparse NAX attention on the > 8 GiB pool vs FP64", bf16_to_d(o_big.as<uint16_t>(), ref.size()), ref,
              Tol{1.5e-2, 6e-3});
    report(same_bytes(o_big.as<uint16_t>(), o_small.as<uint16_t>(), ref.size() * 2),
           "pages at element offset > 2^32 give bit-identical attention to the same data at low addresses");
}

// =========================================================================================================
// 5. Paired ABBA benchmark
// =========================================================================================================
struct AbbaResult {
    double a_us = 0, b_us = 0, speedup = 0;
    double r_min = 0, r_max = 0; // range of the per-cycle paired ratio B / A over the measured cycles
};

// A, B, B, A per cycle; cycle 0 dropped; returns medians over the measured cycles of mean(A), mean(B) and of the
// per-cycle ratio B / A. Each timed sample = GPU duration of one command buffer containing `reps` invocations.
template <typename FA, typename FB>
AbbaResult abba(FA&& enc_a, FB&& enc_b, uint32_t cycles, uint32_t reps) {
    auto time_one = [&](auto& enc) -> double {
        const Status st = run_frame([&](MetalCommandStream& s) {
            for (uint32_t i = 0; i < reps; ++i) {
                TRY_ST(enc(s));
                bar(s);
            }
            return Status::Ok();
        });
        if (!st.ok()) {
            report(false, "abba: %s", st.message.c_str());
            return NAN;
        }
        return g_gpu->stream->last_gpu_duration_us() / double(reps);
    };
    std::vector<double> as, bs, rs;
    for (uint32_t c = 0; c < cycles + 1; ++c) {
        const double a1 = time_one(enc_a);
        const double b1 = time_one(enc_b);
        const double b2 = time_one(enc_b);
        const double a2 = time_one(enc_a);
        if (c == 0) continue; // warm-up cycle dropped
        const double a = 0.5 * (a1 + a2), b = 0.5 * (b1 + b2);
        as.push_back(a);
        bs.push_back(b);
        rs.push_back(b / a);
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? NAN : v[v.size() / 2];
    };
    const double rmin = rs.empty() ? NAN : *std::min_element(rs.begin(), rs.end());
    const double rmax = rs.empty() ? NAN : *std::max_element(rs.begin(), rs.end());
    return AbbaResult{med(as), med(bs), med(rs), rmin, rmax};
}

struct BenchRow {
    std::string name;
    double flops;
    AbbaResult r;
};

void print_bench(const std::vector<BenchRow>& rows, uint32_t cycles) {
    std::printf("\n  ABBA (A = NAX, B = SIMT M2), GPU time per call, median of %u measured cycles (cycle 0 dropped)\n",
                cycles);
    std::printf("  %-46s %12s %12s %10s %10s %9s\n", "workload", "NAX us", "SIMT us", "NAX TF/s", "SIMT TF/s", "speedup");
    for (const BenchRow& b : rows) {
        std::printf("  %-46s %12.1f %12.1f %10.2f %10.2f %8.2fx\n", b.name.c_str(), b.r.a_us, b.r.b_us,
                    b.flops / (b.r.a_us * 1e6), b.flops / (b.r.b_us * 1e6), b.r.speedup);
    }
}

void test_bench() {
    const bool full = g_bench_full;
    std::printf("\n== Paired ABBA benchmark: NAX prefill vs SIMT M2 kernels (%s shapes) ==\n",
                full ? "extended --bench" : "default fast");
    const uint32_t cycles = full ? 8 : 5;
    std::vector<BenchRow> rows;

    // Dense GEMM: GDN/attention in-proj shape (N = 8192, K = 2048) and an MLP-ish square.
    for (uint32_t M : full ? std::vector<uint32_t>{512, 2048} : std::vector<uint32_t>{512}) {
        const uint32_t Nn = 8192, Kk = 2048;
        Buf bx = make_buf_from(rand_bf16(size_t(M) * Kk, -1.0f, 1.0f));
        Buf bw = make_buf_from(rand_bf16(size_t(Nn) * Kk, -0.03f, 0.03f));
        Buf y1 = make_buf(size_t(M) * Nn * 2), y2 = make_buf(size_t(M) * Nn * 2);
        auto a = [&](MetalCommandStream& s) {
            NaxDenseGemmArgs g{};
            g.x = bx.view(); g.w = bw.view(); g.y = y1.view(); g.m = M; g.n = Nn; g.k = Kk;
            return N().dense_gemm(s, g);
        };
        auto b = [&](MetalCommandStream& s) {
            Bf16GemvArgs g{};
            g.x = bx.view(); g.w = bw.view(); g.y = y2.view(); g.rows = M; g.n = Nn; g.k = Kk;
            return K().bf16_gemv(s, g);
        };
        char nm[96];
        std::snprintf(nm, sizeof nm, "dense GEMM M=%u N=%u K=%u", M, Nn, Kk);
        rows.push_back({nm, 2.0 * M * Nn * Kk, abba(a, b, cycles, 3)});
        // Tile sweep (informational).
        for (NaxDenseTile t : {NaxDenseTile::T32x64, NaxDenseTile::T64x64, NaxDenseTile::T128x64}) {
            auto at = [&](MetalCommandStream& s) {
                NaxDenseGemmArgs g{};
                g.x = bx.view(); g.w = bw.view(); g.y = y1.view(); g.m = M; g.n = Nn; g.k = Kk; g.tile = t;
                return N().dense_gemm(s, g);
            };
            const AbbaResult r = abba(at, a, 2, 3);
            info("dense M=%u tile %-6s: %.1f us (%.2f TFLOP/s)", M, tile_name(t), r.a_us,
                 2.0 * M * Nn * Kk / (r.a_us * 1e6));
        }
    }

    // MoE: D = 2048, I = 512, top-8.
    {
        const uint32_t T = full ? 2048 : 512, E = full ? 256 : 64, D = 2048, I = 512, k = 8;
        MoeW m = make_moe_w(E, D, I, -1);
        std::vector<int> ids;
        std::vector<uint16_t> wts;
        ids.resize(size_t(T) * k);
        wts.resize(size_t(T) * k);
        std::vector<int> pool(E);
        for (uint32_t t = 0; t < T; ++t) {
            std::iota(pool.begin(), pool.end(), 0);
            for (uint32_t s = 0; s < k; ++s) {
                std::swap(pool[s], pool[s + uint32_t(irand(0, int(E - s) - 1))]);
                ids[size_t(t) * k + s] = pool[s];
                wts[size_t(t) * k + s] = f2bf(urand(0.02f, 0.3f));
            }
        }
        Buf bx = make_buf_from(rand_bf16(size_t(T) * D, -1.0f, 1.0f)), bi = make_buf_from(ids), bw = make_buf_from(wts);
        Buf ws = make_buf(nax_moe_workspace_bytes(T, k, E, D, I));
        Buf o1 = make_buf(size_t(T) * D * 2), o2 = make_buf(size_t(T) * D * 2);
        SimtMoeScratch sc = make_simt_moe_scratch(m, T, k);
        auto a = [&](MetalCommandStream& s) {
            return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), o1.view(), ws.view(), {}, T, k, NaxMoePath::Auto);
        };
        auto b = [&](MetalCommandStream& s) { return simt_moe_encode(s, m, sc, bx, bi, bw, o2, T, k); };
        char nm[96];
        std::snprintf(nm, sizeof nm, "FP8 MoE T=%u E=%u top-%u D=%u I=%u", T, E, k, D, I);
        rows.push_back({nm, 6.0 * T * k * double(D) * I, abba(a, b, cycles, 1)});
    }

    // GDN: Hv = 32, Hk = 16.
    {
        const uint32_t T = full ? 4096 : 1024, Hv = 32, Hk = 16, Wd = 2 * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, false);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g);
        Buf s0 = make_buf(SN * 4), s1 = make_buf(SN * 4), s2 = make_buf(SN * 4);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), work = make_buf(gdn_chunk_work_bytes(T, Hv));
        Buf o1 = make_buf(size_t(T) * Hv * kDk * 2), o2 = make_buf(size_t(T) * Hv * kDk * 2);
        auto a = [&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), s0.view(), s1.view(), o1.view(), T, Hv, Hk);
        };
        auto b = [&](MetalCommandStream& s) {
            GdnChunkArgs g{bq.view(), bb.view(), bg.view(), work.view(), s0.view(), s2.view(), o2.view(), T, Hv, Hk, 0};
            return K().gdn_chunk(s, g);
        };
        // Effective chunked-form FLOPs per (chunk, head): 5 [64x64x128] + 3 [64x128x128] products.
        const double C = 64, Dk = 128;
        const double per = 5 * 2 * C * C * Dk + 3 * 2 * C * Dk * Dk;
        char nm[96];
        std::snprintf(nm, sizeof nm, "GDN chunk T=%u Hv=%u Hk=%u", T, Hv, Hk);
        rows.push_back({nm, per * double((T + 63) / 64) * Hv, abba(a, b, cycles, 1)});
        // Stage breakdown (informational): each NAX stage alone in its own command buffer (workspace is valid
        // from the runs above).
        {
            const uint32_t nch = (T + 63) / 64, tp = nch * 64;
            const Qw4NaxGdnParams p{T, nch, Hv, Hk, Wd, tp, 0, 0};
            struct Stage {
                const char* name;
                NaxKernel k;
                uint32_t gx, gy;
                std::vector<BufferView> bufs;
            };
            const Stage stages[] = {
                {"norm", NaxKernel::GdnNorm, (tp * (2 * Hk + Hv) + 3) / 4, 1, {bq.view(), ws.view()}},
                {"prep", NaxKernel::GdnPrep, nch, Hv, {bb.view(), bg.view(), ws.view()}},
                {"scan", NaxKernel::GdnScan, QW4_GDN_DV / QW4_NAX_GDN_SW, Hv, {ws.view(), s0.view(), s1.view(), o1.view()}},
            };
            for (const Stage& stg : stages) {
                std::vector<double> ts;
                for (int it = 0; it < 4; ++it) {
                    const Status st = run_frame([&](MetalCommandStream& s) {
                        const uint32_t tx = stg.k == NaxKernel::GdnPrep   ? QW4_NAX_GDN_PREP_THREADS
                                            : stg.k == NaxKernel::GdnScan ? QW4_NAX_GDN_SCAN_THREADS
                                                                          : 128u;
                        s.dispatch_threadgroups(N().pipeline(stg.k), stg.gx, stg.gy, 1, tx, 1, 1, stg.bufs.data(),
                                                uint32_t(stg.bufs.size()), &p, sizeof(p), 0);
                        return Status::Ok();
                    });
                    if (st.ok() && it > 0) ts.push_back(g_gpu->stream->last_gpu_duration_us());
                }
                std::sort(ts.begin(), ts.end());
                info("GDN T=%u stage %-4s: %.1f us", T, stg.name, ts.empty() ? NAN : ts[ts.size() / 2]);
            }
        }
    }

    // Attention: dense causal prefill from pos0 = 0, H = 16, Hk = 2, head_dim 256.
    {
        const uint32_t T = full ? 4096 : 1024;
        KvFixture f = make_kv(T, 0);
        kv_host_write(f, T, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * f.Dh;
        Buf bqg = make_buf_from(make_qg(f, T)), o1 = make_buf(size_t(T) * HD * 2), o2 = make_buf(size_t(T) * HD * 2);
        auto a = [&](MetalCommandStream& s) {
            return N().attention(s, attn_args(f, bqg, o1, 0, T, f.kpool.view(), f.vpool.view(), f.pt.view()));
        };
        auto b = [&](MetalCommandStream& s) {
            return K().attn_ref(s, attn_args(f, bqg, o2, 0, T, f.kpool.view(), f.vpool.view(), f.pt.view()));
        };
        const double keys = double(T) * double(T + 1) / 2.0;
        char nm[96];
        std::snprintf(nm, sizeof nm, "attention dense causal T=%u H=16 Hk=2 D=256", T);
        rows.push_back({nm, 4.0 * f.H * f.Dh * keys, abba(a, b, cycles, 1)});
    }
    // Attention: QSA sparse prefill rows at t ~ 8k (2048 visible keys each).
    if (full) {
        const uint32_t pos0 = 8192, R = 512;
        KvFixture f = make_kv(pos0 + R, 0);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * f.Dh;
        Buf bqg = make_buf_from(make_qg(f, R)), o1 = make_buf(size_t(R) * HD * 2), o2 = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (make_selection(pos0, R, sel, cnt, visible)) {
            auto mk = [&](const Buf& o) {
                AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return a;
            };
            auto a = [&](MetalCommandStream& s) { return N().attention(s, mk(o1)); };
            auto b = [&](MetalCommandStream& s) { return K().attn_ref(s, mk(o2)); };
            double keys = 0;
            for (auto& v : visible) keys += double(v.size());
            char nm[96];
            std::snprintf(nm, sizeof nm, "attention QSA sparse t=%u..%u", pos0, pos0 + R - 1);
            rows.push_back({nm, 4.0 * f.H * f.Dh * keys, abba(a, b, cycles, 1)});
        }
    }
    print_bench(rows, cycles);
    for (const BenchRow& b : rows) report(std::isfinite(b.r.a_us) && b.r.a_us > 0, "bench %s ran", b.name.c_str());
}

// =========================================================================================================
// 6. M5 QSA indexer scoring on the NAX (qw4_qsa_score_nax*) vs FP64 oracle and M2 qw4_qsa_score
// =========================================================================================================
constexpr uint32_t kQsaDim = 128;
constexpr uint32_t kNegInfBits = 0xFF800000u;

// Restores the kernel switches on scope exit (tests toggle them regardless of DYNAMO_NO_QW4_M5_NAX_OPT).
struct OptsGuard {
    Qwen4NaxOpts saved;
    OptsGuard() : saved(N().opts()) {}
    ~OptsGuard() { N().set_opts(saved); }
};

Qwen4NaxOpts make_opts(bool gather, bool qsa) {
    Qwen4NaxOpts o;
    o.m5_gather = gather;
    o.m5_qsa = qsa;
    return o;
}

struct QsaCase {
    uint32_t rows, pos0, nh, qhs, qrs, q_off, ss; // q_off in elements; ss = 0 -> n_groups
    NaxQsaTile tile;
};

struct QsaData {
    QsaCase c;
    uint32_t ng = 0, ss = 0;
    std::vector<uint16_t> q, pool;
    Buf bq, bpool;
};

// q / pool gaps (bytes the kernel must never read: head / row padding, pool rows >= n_groups) hold BF16 1e30 so
// any over-read shows up as a huge score.
QsaData make_qsa(const QsaCase& c) {
    QsaData d;
    d.c = c;
    d.ng = (c.pos0 + c.rows) / 4;
    d.ss = c.ss != 0 ? c.ss : d.ng;
    const uint16_t poison = f2bf(1e30f);
    const size_t qn = size_t(c.q_off) + size_t(c.rows) * c.qrs + size_t(c.nh) * c.qhs + kQsaDim;
    d.q.assign(qn, poison);
    for (uint32_t r = 0; r < c.rows; ++r)
        for (uint32_t h = 0; h < c.nh; ++h)
            for (uint32_t i = 0; i < kQsaDim; ++i)
                d.q[size_t(c.q_off) + size_t(r) * c.qrs + size_t(h) * c.qhs + i] = f2bf(urand(-1.0f, 1.0f));
    d.pool.assign((size_t(d.ng) + 64) * kQsaDim, poison);
    for (size_t i = 0; i < size_t(d.ng) * kQsaDim; ++i) d.pool[i] = f2bf(urand(-1.0f, 1.0f));
    d.bq = make_buf_from(d.q);
    d.bpool = make_buf_from(d.pool);
    return d;
}

// FP64 oracle [rows, n_groups] (masked entries -inf).
std::vector<double> qsa_oracle(const QsaData& d) {
    const QsaCase& c = d.c;
    std::vector<double> pd(size_t(d.ng) * kQsaDim);
    for (size_t i = 0; i < pd.size(); ++i) pd[i] = bf2f(d.pool[i]);
    std::vector<double> ref(size_t(c.rows) * d.ng, -INFINITY), qd(size_t(c.nh) * kQsaDim);
    const double inv = 1.0 / std::sqrt(128.0);
    for (uint32_t r = 0; r < c.rows; ++r) {
        for (uint32_t h = 0; h < c.nh; ++h)
            for (uint32_t i = 0; i < kQsaDim; ++i)
                qd[size_t(h) * kQsaDim + i] = bf2f(d.q[size_t(c.q_off) + size_t(r) * c.qrs + size_t(h) * c.qhs + i]);
        const uint32_t cg = std::min((c.pos0 + r + 1) / 4, d.ng);
        for (uint32_t g = 0; g < cg; ++g) {
            const double* kg = pd.data() + size_t(g) * kQsaDim;
            double tot = 0;
            for (uint32_t h = 0; h < c.nh; ++h) {
                const double* qh = qd.data() + size_t(h) * kQsaDim;
                double dot = 0;
                for (uint32_t i = 0; i < kQsaDim; ++i) dot += qh[i] * kg[i];
                tot += std::max(dot, 0.0);
            }
            ref[size_t(r) * d.ng + g] = tot * inv;
        }
    }
    return ref;
}

// Runs NaxKernels::qsa_score with m5_qsa = `nax` into a fresh NaN-sentinel score buffer [rows, ss] (+ 64 floats).
Buf run_qsa(const QsaData& d, bool nax, NaxQsaTile tile) {
    Buf sc = make_buf((size_t(d.c.rows) * d.ss + 64) * 4);
    fill_sentinel(sc);
    N().set_opts(make_opts(N().opts().m5_gather, nax));
    const Status st = run_frame([&](MetalCommandStream& s) {
        NaxQsaScoreArgs a{};
        a.q = d.bq.from(uint64_t(d.c.q_off) * 2);
        a.pool = d.bpool.view();
        a.scores = sc.view();
        a.rows = d.c.rows;
        a.pos0 = d.c.pos0;
        a.n_heads = d.c.nh;
        a.q_row_stride = d.c.qrs;
        a.q_head_stride = d.c.qhs;
        a.score_stride = d.c.ss;
        a.tile = tile;
        return N().qsa_score(s, a);
    });
    if (!st.ok()) report(false, "qsa_score: %s", st.message.c_str());
    return sc;
}

struct QsaCmp {
    size_t mask_bad = 0, sentinel = 0, pad_bad = 0;
    std::vector<double> got, ref;
};

// Splits a [rows, ss] score buffer into: exact -inf on masked entries, finite unmasked values (paired with `ref`,
// [rows, ng]), no leftover sentinel inside [rows, ng), untouched sentinel in the [ng, ss) padding and past the end.
QsaCmp qsa_collect(const QsaData& d, const Buf& sc, const std::vector<double>& ref) {
    QsaCmp q;
    const uint32_t* u = sc.as<uint32_t>();
    const float* f = sc.as<float>();
    for (uint32_t r = 0; r < d.c.rows; ++r) {
        const uint32_t cg = (d.c.pos0 + r + 1) / 4;
        for (uint32_t g = 0; g < d.ss; ++g) {
            const size_t i = size_t(r) * d.ss + g;
            if (g >= d.ng) {
                q.pad_bad += u[i] != 0xFFFFFFFFu;
                continue;
            }
            if (u[i] == 0xFFFFFFFFu) {
                ++q.sentinel;
            } else if (g >= cg) {
                q.mask_bad += u[i] != kNegInfBits;
            } else if (!std::isfinite(f[i])) {
                ++q.mask_bad;
            } else {
                q.got.push_back(f[i]);
                q.ref.push_back(ref[size_t(r) * d.ng + g]);
            }
        }
    }
    for (size_t i = size_t(d.c.rows) * d.ss; i < size_t(d.c.rows) * d.ss + 64; ++i) q.pad_bad += u[i] != 0xFFFFFFFFu;
    return q;
}

std::vector<double> scores_as_ref(const QsaData& d, const Buf& sc) {
    std::vector<double> v(size_t(d.c.rows) * d.ng);
    for (uint32_t r = 0; r < d.c.rows; ++r)
        for (uint32_t g = 0; g < d.ng; ++g) v[size_t(r) * d.ng + g] = sc.as<float>()[size_t(r) * d.ss + g];
    return v;
}

const char* qsa_tile_name(NaxQsaTile t) {
    return t == NaxQsaTile::BM32 ? "bm32" : (t == NaxQsaTile::BM64 ? "bm64" : "auto");
}

// One case: NAX vs FP64 oracle (+ mask / sentinel / padding), NAX vs M2 qw4_qsa_score (both tolerance).
void qsa_case(const QsaCase& c, const char* tag) {
    const QsaData d = make_qsa(c);
    char nm[256];
    std::snprintf(nm, sizeof nm, "%s rows=%u pos0=%u ng=%u heads=%u q_head_stride=%u q_row_stride=%u q_off=%u ss=%u %s",
                  tag, c.rows, c.pos0, d.ng, c.nh, c.qhs, c.qrs, c.q_off, d.ss, qsa_tile_name(c.tile));
    if (d.ng == 0) {
        const Buf sc = run_qsa(d, true, c.tile);
        report(count_sentinel_u32(sc.as<uint32_t>(), size_t(c.rows) * d.ss + 64) == size_t(c.rows) * d.ss + 64,
               "%s: n_groups == 0 -> nothing written", nm);
        return;
    }
    const std::vector<double> ref = qsa_oracle(d);
    const Buf nax = run_qsa(d, true, c.tile);
    const Buf m2 = run_qsa(d, false, c.tile);
    const QsaCmp a = qsa_collect(d, nax, ref);
    report(a.mask_bad == 0 && a.sentinel == 0 && a.pad_bad == 0,
           "%s: causal mask exact -inf / finite elsewhere (bad %zu), unwritten %zu, padding / tail writes %zu", nm,
           a.mask_bad, a.sentinel, a.pad_bad);
    // FP32-accumulated K = 128 BF16 dots (exact products): measured max |err| ~5e-7, rel_l2 ~6e-8.
    check_tol("  NAX vs FP64 oracle", a.got, a.ref, Tol{2e-6, 5e-7});
    const QsaCmp b = qsa_collect(d, nax, scores_as_ref(d, m2));
    check_tol("  NAX vs M2 qw4_qsa_score", b.got, b.ref, Tol{2e-6, 5e-7});
}

void test_qsa() {
    std::printf("\n== qw4_qsa_score_nax: QSA indexer scoring (bfloat x bfloat NAX, ReLU-sum over 4 heads) ==\n");
    OptsGuard guard;
    // Fixed matrix: rows {1, 16, 64} x n_groups {1, 63, 512, 4097, 8192} at both pos0 edges of each n_groups
    // ((pos0 + rows) / 4 == ng with pos0 + rows = 4 ng and 4 ng + 3), contiguous q.
    for (uint32_t rows : {1u, 16u, 64u}) {
        for (uint32_t ng : {1u, 63u, 512u, 4097u, 8192u}) {
            const int64_t lo = int64_t(4) * ng - rows, hi = lo + 3;
            if (hi < 0) {
                info("rows=%u ng=%u: infeasible ((pos0 + rows) / 4 >= rows / 4 > ng)", rows, ng);
                continue;
            }
            const int64_t p_lo = std::max<int64_t>(lo, 0);
            qsa_case(QsaCase{rows, uint32_t(p_lo), 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto}, "fixed");
            if (hi != p_lo) {
                qsa_case(QsaCase{rows, uint32_t(hi), 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto}, "fixed");
            }
        }
    }
    // Tile variants (forced BM 32 / 64) and multi M-tile rows from pos0 = 0 (most tiles fully masked).
    qsa_case(QsaCase{64, 4000, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::BM32}, "tile");
    qsa_case(QsaCase{16, 4000, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::BM64}, "tile");
    qsa_case(QsaCase{300, 0, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto}, "prefill");
    qsa_case(QsaCase{257, 1021, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::BM32}, "prefill");
    qsa_case(QsaCase{1, 0, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto}, "empty");
    // Non-contiguous q: padded heads / rows, q not at the buffer start, padded score rows.
    qsa_case(QsaCase{64, 8000, 4, 256, 4 * 256 + 64, 8, 2100, NaxQsaTile::Auto}, "strided");
    qsa_case(QsaCase{33, 777, 4, 136, 4 * 136 + 8, 24, 0, NaxQsaTile::Auto}, "strided");

    // Randomized property sweep (shapes, heads, strides, offsets, tiles) vs oracle and M2.
    for (int it = 0; it < 32; ++it) {
        QsaCase c{};
        c.rows = uint32_t(irand(0, 3) == 0 ? irand(1, 8) : irand(1, 160));
        c.pos0 = uint32_t(irand(0, 3) == 0 ? irand(0, 64) : irand(0, 3000));
        c.nh = uint32_t(irand(1, 4));
        const uint32_t qhs_opts[] = {128, 136, 192, 256};
        c.qhs = qhs_opts[irand(0, 3)];
        c.qrs = (c.nh - 1) * c.qhs + kQsaDim + 8u * uint32_t(irand(0, 6));
        c.q_off = 8u * uint32_t(irand(0, 4));
        const uint32_t ng = (c.pos0 + c.rows) / 4;
        c.ss = irand(0, 1) == 0 ? 0u : ng + uint32_t(irand(1, 40));
        const NaxQsaTile tiles[] = {NaxQsaTile::Auto, NaxQsaTile::BM32, NaxQsaTile::BM64};
        c.tile = tiles[irand(0, 2)];
        char tag[32];
        std::snprintf(tag, sizeof tag, "random#%d", it);
        qsa_case(c, tag);
    }

    // Unaligned operands fall back to M2 (bitwise == explicit M2), rollback == Qwen4Kernels::qsa_score bitwise,
    // NAX determinism.
    {
        const QsaData d = make_qsa(QsaCase{24, 3000, 4, 132, 4 * 132, 4, 0, NaxQsaTile::Auto});
        const Buf a = run_qsa(d, true, NaxQsaTile::Auto), b = run_qsa(d, false, NaxQsaTile::Auto);
        report(same_bytes(a.as<uint8_t>(), b.as<uint8_t>(), size_t(a.bytes())),
               "q_head_stride %% 8 != 0 / q 8-byte aligned -> M2 fallback, bitwise == M2 qw4_qsa_score");
    }
    {
        const QsaData d = make_qsa(QsaCase{16, 6000, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto});
        const Buf a = run_qsa(d, false, NaxQsaTile::Auto);
        Buf b = make_buf(a.bytes());
        fill_sentinel(b);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            QsaScoreArgs q{d.bq.view(), d.bpool.view(), b.view(), 16, 6000, 4, 0, kQsaDim, 0};
            return K().qsa_score(s, q);
        }));
        report(same_bytes(a.as<uint8_t>(), b.as<uint8_t>(), size_t(a.bytes())),
               "m5_qsa off (DYNAMO_NO_QW4_M5_NAX_OPT=1) == Qwen4Kernels::qsa_score (M2) bitwise");
        const Buf n1 = run_qsa(d, true, NaxQsaTile::Auto), n2 = run_qsa(d, true, NaxQsaTile::Auto);
        report(same_bytes(n1.as<uint8_t>(), n2.as<uint8_t>(), size_t(n1.bytes())), "NAX qsa_score re-run bitwise identical");
    }
}

// =========================================================================================================
// 7. M5 MoE: per-tile gather (Path-A dead-write elimination) — bit-identical to the M4 rollback path
// =========================================================================================================
// Params of a direct gather dispatch (stage benchmark), as Qwen4NaxKernels::moe fills them.
Qw4NaxMoeParams gather_params(const NaxMoeWorkspaceLayout& L, uint32_t T, uint32_t k, uint32_t E, uint32_t D,
                              uint32_t I) {
    Qw4NaxMoeParams p{};
    p.tokens = T;
    p.top_k = k;
    p.n_experts = E;
    p.d_model = D;
    p.d_ff = I;
    p.x_stride = D;
    p.n_assign = L.n_assign;
    p.max_tiles = L.max_tiles;
    return p;
}

template <typename T> const T* ws_at(const Buf& ws, uint64_t off) { return reinterpret_cast<const T*>(ws.as<uint8_t>() + off); }

struct MoeOptRun {
    std::vector<uint16_t> out;
    Buf ws;
    uint32_t st[4] = {0, 0, 0, 0};
};

MoeOptRun run_moe_with(const Qwen4NaxOpts& o, const MoeW& m, const Buf& bx, const Buf& bi, const Buf& bw, uint32_t T,
                       uint32_t k, NaxMoePath path, const Buf* sh, const Buf* gate) {
    MoeOptRun r;
    N().set_opts(o);
    r.ws = make_buf(nax_moe_workspace_bytes(T, k, m.E, m.D, m.I));
    fill_sentinel(r.ws);
    Buf out = make_buf(size_t(T) * m.D * 2), st = make_buf(16);
    fill_sentinel(out);
    const Status s0 = run_frame([&](MetalCommandStream& s) {
        return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), out.view(), r.ws.view(), st.view(), T, k, path,
                              sh != nullptr ? sh->view() : BufferView{}, gate != nullptr ? gate->view() : BufferView{});
    });
    if (!s0.ok()) report(false, "nax moe: %s", s0.message.c_str());
    r.out = download<uint16_t>(out, size_t(T) * m.D);
    std::memcpy(r.st, st.as<uint32_t>(), 16);
    return r;
}

// M5 per-tile gather vs the M4 rollback (fresh NaN-sentinel workspaces): output, path counters, x_amax / xs_half /
// h / y bitwise; the BF16 activation copy must be written (== M4) exactly for Path B tiles and left untouched for
// Path A tiles.
void moe_m5_vs_m4(const char* tag, const MoeW& m, const std::vector<uint16_t>& x, const std::vector<int>& ids,
                  const std::vector<uint16_t>& wts, uint32_t T, uint32_t k, NaxMoePath path, bool with_shared) {
    const uint32_t D = m.D, I = m.I;
    Buf bx = make_buf_from(x), bi = make_buf_from(ids), bw = make_buf_from(wts);
    auto sh = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
    auto gate = rand_bf16(T, -3.0f, 3.0f);
    Buf bsh = make_buf_from(sh), bg = make_buf_from(gate);
    const Buf* psh = with_shared ? &bsh : nullptr;
    const Buf* pg = with_shared ? &bg : nullptr;
    const NaxMoeWorkspaceLayout L = nax_moe_workspace_layout(T, k, m.E, D, I);
    const MoeOptRun ref = run_moe_with(make_opts(false, true), m, bx, bi, bw, T, k, path, psh, pg);
    // Path B tiles from the M4 run's tile map and per-row amax (same predicate as qw4_moe_path_a).
    std::vector<uint8_t> row_b(L.n_assign, 0);
    uint32_t b_tiles = 0;
    {
        const uint32_t nt = ws_at<uint32_t>(ref.ws, L.n_tiles)[0];
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t e = ws_at<uint32_t>(ref.ws, L.tile_expert)[t], mt = ws_at<uint32_t>(ref.ws, L.tile_mt)[t];
            const uint32_t r0 = ws_at<uint32_t>(ref.ws, L.offsets)[e] + mt * 64;
            const uint32_t nr = std::min<uint32_t>(64, ws_at<uint32_t>(ref.ws, L.counts)[e] - mt * 64);
            bool b = path == NaxMoePath::ForceB;
            if (path == NaxMoePath::Auto)
                for (uint32_t i = 0; i < nr; ++i) b = b || ws_at<uint32_t>(ref.ws, L.x_amax)[r0 + i] > QW4_NAX_FP16_MAX_BITS;
            b_tiles += b;
            for (uint32_t i = 0; i < nr; ++i) row_b[r0 + i] = b;
        }
    }
    {
        const MoeOptRun r = run_moe_with(make_opts(true, true), m, bx, bi, bw, T, k, path, psh, pg);
        const size_t na = L.n_assign;
        auto region_eq = [&](uint64_t off, size_t bytes) {
            return same_bytes(r.ws.as<uint8_t>() + off, ref.ws.as<uint8_t>() + off, bytes);
        };
        const bool out_eq = same_bytes(r.out.data(), ref.out.data(), r.out.size() * 2);
        const bool st_eq = std::memcmp(r.st, ref.st, 16) == 0;
        const bool act_eq = region_eq(L.x_amax, na * 4) && region_eq(L.xs_half, na * D * 2) &&
                            region_eq(L.h_amax, na * 4) && region_eq(L.h_bf16, na * I * 2) &&
                            region_eq(L.h_half, na * I * 2) && region_eq(L.y_sorted, na * D * 2);
        size_t bf_bad = 0, bf_written = 0;
        for (size_t s = 0; s < na; ++s) {
            const uint8_t* g = r.ws.as<uint8_t>() + L.xs_bf16 + s * D * 2;
            const uint8_t* w = ref.ws.as<uint8_t>() + L.xs_bf16 + s * D * 2;
            const bool untouched = count_sentinel_u16(reinterpret_cast<const uint16_t*>(g), D) == D;
            bf_written += !untouched;
            if (row_b[s]) {
                bf_bad += !same_bytes(g, w, size_t(D) * 2);
            } else {
                bf_bad += !untouched;
            }
        }
        report(out_eq && st_eq && act_eq && bf_bad == 0,
               "%s T=%u path=%u M5 gather_tile vs M4 gather: out %s, stats %s (A/B %u/%u %u/%u), x_amax/xs_half/h/y "
               "%s, xs_bf16 rows written %zu/%zu (%u Path B tiles), mismatching rows %zu",
               tag, T, unsigned(path), out_eq ? "==" : "DIFF", st_eq ? "==" : "DIFF", r.st[0], r.st[1], r.st[2],
               r.st[3], act_eq ? "==" : "DIFF", bf_written, na, b_tiles, bf_bad);
    }
}

void test_m5_moe() {
    std::printf("\n== M5 MoE: per-tile gather (Path-A dead-write elimination) vs M4 per-row gather ==\n");
    OptsGuard guard;
    // Full MoE pipeline bitwise == M4 for all paths, Path B probes, multi-tile experts (T = 200, 300 hot experts).
    const uint32_t E = 16, D = 512, I = 256, k = 8;
    const int zcol = 5;
    MoeW m = make_moe_w(E, D, I, zcol);
    {
        // Degenerate routing: every token -> experts 0..7 (300 rows = 5 M tiles each, ragged last tile), one
        // Path B probe row in the middle tile of every hot expert.
        const uint32_t T = 300;
        auto x = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
        std::vector<int> ids(size_t(T) * k);
        std::vector<uint16_t> wts(size_t(T) * k);
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t s = 0; s < k; ++s) {
                ids[size_t(t) * k + s] = int(7 - s);
                wts[size_t(t) * k + s] = f2bf(urand(0.02f, 0.4f));
            }
        moe_m5_vs_m4("hot-experts", m, x, ids, wts, T, k, NaxMoePath::Auto, true);
        x[size_t(150) * D + zcol] = f2bf(1e20f);
        moe_m5_vs_m4("hot-experts probe 1e20 @ t=150", m, x, ids, wts, T, k, NaxMoePath::Auto, true);
    }
    for (uint32_t T : {1u, 37u, 200u}) {
        auto x = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
        std::vector<int> ids;
        std::vector<uint16_t> wts;
        make_routing(T, k, E, ids, wts);
        for (NaxMoePath p : {NaxMoePath::Auto, NaxMoePath::ForceA, NaxMoePath::ForceB})
            moe_m5_vs_m4("routed+shared", m, x, ids, wts, T, k, p, true);
    }
    for (uint32_t T : {24u, 200u}) {
        auto x = rand_bf16(size_t(T) * D, -1.0f, 1.0f);
        std::vector<int> ids;
        std::vector<uint16_t> wts;
        make_routing(T, k, E, ids, wts);
        const struct {
            const char* name;
            uint16_t bits;
        } probes[] = {{"probe 65280 (Path A)", f2bf(65280.0f)}, {"probe 65504 (-> 65536, Path B)", f2bf(65504.0f)},
                      {"probe -1e20 (Path B)", f2bf(-1e20f)},   {"probe +Inf (Path B)", 0x7F80u},
                      {"probe NaN (Path B)", 0x7FC0u}};
        for (const auto& pr : probes) {
            std::vector<uint16_t> xp = x;
            xp[size_t(3) * D + zcol] = pr.bits;
            moe_m5_vs_m4(pr.name, m, xp, ids, wts, T, k, NaxMoePath::Auto, false);
        }
    }
}

// =========================================================================================================
// 8. M5 paired ABBA benchmarks (on demand: `test_qwen4_nax m5bench`)
// =========================================================================================================
MoeW make_moe_w_fast(uint32_t E, uint32_t D, uint32_t I) {
    MoeW m;
    m.E = E;
    m.D = D;
    m.I = I;
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto codes = [&](size_t n) {
        Buf b = make_buf(n);
        uint8_t* v = b.as<uint8_t>();
        for (size_t i = 0; i < n; i += 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            for (size_t j = 0; j < 8 && i + j < n; ++j) {
                const uint8_t c = uint8_t(st >> (8 * j));
                v[i + j] = uint8_t((c & 0x87u) | (((c >> 3) & 7u) << 3)); // exponent <= 7: never NaN
            }
        }
        return b;
    };
    auto scales = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& s : v) s = std::ldexp(urand(0.5f, 1.0f), irand(-7, -5));
        return make_buf_from(v);
    };
    m.b_wg = codes(size_t(E) * I * D);
    m.b_wu = codes(size_t(E) * I * D);
    m.b_wd = codes(size_t(E) * D * I);
    m.b_sg = scales(size_t(E) * (I / 128) * (D / 128));
    m.b_su = scales(size_t(E) * (I / 128) * (D / 128));
    m.b_sd = scales(size_t(E) * (D / 128) * (I / 128));
    return m;
}

void print_abba(const char* name, const char* an, const char* bn, const AbbaResult& r) {
    std::printf("  %-52s %s %9.1f us | %s %9.1f us | %s/%s median %.4fx [min %.4f, max %.4f] %s\n", name, an, r.a_us,
                bn, r.b_us, bn, an, r.speedup, r.r_min, r.r_max,
                r.r_min > 1.0 ? "CLEAN WIN" : (r.r_max < 1.0 ? "CLEAN LOSS" : "range crosses 1.0"));
}

// =========================================================================================================
// P6J: small-M BF16 dense NAX tile 16x64 (qw4_bf16_dense_prefill_nax_16x64, NSG = 4)
// =========================================================================================================
void test_dense_16x64() {
    std::printf("\n== P6J: qw4_bf16_dense_prefill_nax_16x64: G0 vs FP64 (R = 6,8,12,16; Store / out_f32 / Residual / HcWrite) "
                "+ paired ABBA vs qw4_bf16_gemv ==\n");
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {2048, 4096}, {2048, 6144}, {4096, 2048}};
    const uint32_t Rs[] = {6, 8, 12, 16};
    struct Cell {
        Shape shape;
        uint32_t m;
        bool cold;
        AbbaResult vs_gemv, vs_t32;  // ratios B / A (A = 16x64): gemv / 16x64, 32x64 / 16x64
    };
    std::vector<Cell> cells;
    for (const Shape& sh : shapes) {
        const uint32_t Kk = sh.k, Nn = sh.n;
        const uint64_t wbytes = uint64_t(Nn) * Kk * 2;
        const uint32_t M16 = 16;
        auto X = rand_bf16(size_t(M16) * Kk, -1.0f, 1.0f);
        const float ws = 1.7f / std::sqrt(float(Kk));
        auto W = rand_bf16(size_t(Nn) * Kk, -ws, ws);
        Buf bx = make_buf_from(X);
        // weight copies: copy 0 serves the G0 checks, all copies rotate in the cold ABBA (> SLC working set)
        const uint64_t stride = (wbytes + 16383) / 16384 * 16384;
        const uint32_t ncopy = uint32_t(std::min<uint64_t>(96, std::max<uint64_t>(2, (768ull << 20) / stride)));
        Buf bw = make_buf(stride * ncopy);
        for (uint32_t c = 0; c < ncopy; ++c) std::memcpy(bw.as<uint8_t>() + c * stride, W.data(), size_t(wbytes));
        const std::vector<double> acc = dense_ref(X, Kk, W, M16, Nn, Kk);  // rows are independent of R
        auto Y0all = rand_bf16(size_t(M16) * Nn, -2.0f, 2.0f);
        auto HXall = rand_bf16(size_t(M16) * 4 * Nn, -2.0f, 2.0f);
        std::vector<uint16_t> inj(size_t(M16) * 4);
        for (auto& v : inj) v = f2bf(2.0f * rA(urand(0.05f, 0.95f)));
        Buf binj = make_buf_from(inj);

        for (uint32_t R : Rs) {
            char nm[200];
            auto dispatch = [&](NaxDenseTile t, const Buf& y, bool f32, NaxDenseMode mode, const Buf* hcx) {
                return run_frame([&](MetalCommandStream& s) {
                    NaxDenseGemmArgs a{};
                    a.x = bx.view(); a.w = bw.at(0, wbytes); a.y = y.view(); a.m = R; a.n = Nn; a.k = Kk;
                    a.tile = t; a.out_f32 = f32; a.mode = mode;
                    if (hcx != nullptr) { a.hc_x = hcx->view(); a.hc_inj = binj.view(); a.hc_count = 4; }
                    return N().dense_gemm(s, a);
                });
            };
            const size_t cnt = size_t(R) * Nn;
            std::vector<double> ref(cnt), accr(cnt);
            for (size_t i = 0; i < cnt; ++i) { accr[i] = acc[i]; ref[i] = rAd(acc[i]); }
            for (NaxDenseTile t : {NaxDenseTile::T16x64}) {
                const char* tn = "16x64";
                // mode 0 (Store, BF16) + out_f32
                Buf by = make_buf(cnt * 2);
                fill_sentinel(by);
                REQUIRE_OK(dispatch(t, by, false, NaxDenseMode::Store, nullptr));
                size_t sent = 0;
                for (size_t i = 0; i < cnt; ++i) sent += by.as<uint16_t>()[i] == 0xFFFFu;
                std::snprintf(nm, sizeof nm, "%s [%u->%u] R=%u mode 0 BF16 vs FP64 (<= 5e-3; sentinels %zu)", tn, Kk, Nn, R, sent);
                report(sent == 0, "%s: all outputs written", nm);
                check_tol(nm, bf16_to_d(by.as<uint16_t>(), cnt), ref, Tol{5e-3, 5e-3});
                Buf bf = make_buf(cnt * 4);
                REQUIRE_OK(dispatch(t, bf, true, NaxDenseMode::Store, nullptr));
                std::snprintf(nm, sizeof nm, "%s [%u->%u] R=%u out_f32 vs FP64", tn, Kk, Nn, R);
                check_tol(nm, f32_to_d(bf.as<float>(), cnt), accr, Tol{1e-5, 1e-5});
                // Residual: oracle rA(Y0 + rA(acc)) (<= 5e-3) + bitwise twin on this kernel's own F32 acc
                Buf br = make_buf_from(Y0all);
                REQUIRE_OK(dispatch(t, br, false, NaxDenseMode::Residual, nullptr));
                std::vector<double> rref(cnt);
                size_t rbad = 0;
                for (size_t i = 0; i < cnt; ++i) {
                    rref[i] = rAd(double(bf2f(Y0all[i])) + rAd(acc[i]));
                    rbad += br.as<uint16_t>()[i] != f2bf(bf2f(Y0all[i]) + rA(bf.as<float>()[i]));
                }
                std::snprintf(nm, sizeof nm, "%s [%u->%u] R=%u Residual vs FP64 (<= 5e-3)", tn, Kk, Nn, R);
                check_tol(nm, bf16_to_d(br.as<uint16_t>(), cnt), rref, Tol{5e-3, 5e-3});
                report(rbad == 0, "%s [%u->%u] R=%u Residual == rA(Y0 + rA(acc)) twin (bitwise; %zu diffs)", tn, Kk, Nn, R, rbad);
                // HcWrite (hc = 4): Y == mode 0 Y bitwise, X_s == rA(X_s + rA(Y * inj_s)) twin bitwise
                Buf bhx = make_buf_from(HXall), byh = make_buf(cnt * 2);
                fill_sentinel(byh);
                REQUIRE_OK(dispatch(t, byh, false, NaxDenseMode::HcWrite, &bhx));
                size_t hbad = 0, ydiff = 0;
                for (uint32_t m = 0; m < R; ++m)
                    for (uint32_t n = 0; n < Nn; ++n) {
                        const size_t yi = size_t(m) * Nn + n;
                        ydiff += byh.as<uint16_t>()[yi] != by.as<uint16_t>()[yi];
                        for (uint32_t st = 0; st < 4; ++st) {
                            const size_t xi = (size_t(m) * 4 + st) * Nn + n;
                            hbad += bhx.as<uint16_t>()[xi] != hc_write_elem(HXall[xi], bf2f(byh.as<uint16_t>()[yi]), bf2f(inj[size_t(m) * 4 + st]));
                        }
                    }
                std::snprintf(nm, sizeof nm, "%s [%u->%u] R=%u HcWrite Y vs FP64 (<= 5e-3)", tn, Kk, Nn, R);
                check_tol(nm, bf16_to_d(byh.as<uint16_t>(), cnt), ref, Tol{5e-3, 5e-3});
                report(hbad == 0 && ydiff == 0, "%s [%u->%u] R=%u HcWrite twin bitwise (%zu X_s diffs, %zu Y != mode 0)", tn, Kk, Nn, R, hbad, ydiff);
            }
            // informational: vs the 32x64 tile (same K walk?) — bit differences in BF16 outputs
            {
                Buf a16 = make_buf(cnt * 2), a32 = make_buf(cnt * 2);
                REQUIRE_OK(dispatch(NaxDenseTile::T16x64, a16, false, NaxDenseMode::Store, nullptr));
                REQUIRE_OK(dispatch(NaxDenseTile::T32x64, a32, false, NaxDenseMode::Store, nullptr));
                const BitCmp c = cmp_bf16(a16.as<uint16_t>(), a32.as<uint16_t>(), cnt);
                info("[%u->%u] R=%u 16x64 vs 32x64 BF16 outputs: %zu / %zu differ (max %d ULP)", Kk, Nn, R, c.mism, cnt, c.max_ulp);
                report(c.max_ulp <= 1, "[%u->%u] R=%u 16x64 within 1 BF16 ULP of 32x64 (max %d ULP)", Kk, Nn, R, c.max_ulp);
            }
        }

        // ---- paired ABBA: A = 16x64; B = qw4_bf16_gemv | 32x64. hot (1 weight) and cold (rotating copies) ----
        Buf by = make_buf(size_t(M16) * Nn * 2);
        for (uint32_t R : Rs) {
            for (int cold = 0; cold < 2; ++cold) {
                uint32_t it = 0;
                auto wview = [&]() { return bw.at(uint64_t(cold ? (it++ % ncopy) : 0u) * stride, wbytes); };
                auto enc_t = [&](NaxDenseTile t) {
                    return [&, t](MetalCommandStream& s) -> Status {
                        NaxDenseGemmArgs a{};
                        a.x = bx.view(); a.w = wview(); a.y = by.view(); a.m = R; a.n = Nn; a.k = Kk; a.tile = t;
                        return N().dense_gemm(s, a);
                    };
                };
                auto a16 = enc_t(NaxDenseTile::T16x64);
                auto b32 = enc_t(NaxDenseTile::T32x64);
                auto bgemv = [&](MetalCommandStream& s) -> Status {
                    Bf16GemvArgs g{};
                    g.x = bx.view(); g.w = wview(); g.y = by.view(); g.rows = R; g.n = Nn; g.k = Kk;
                    return K().bf16_gemv(s, g);
                };
                Cell c{sh, R, cold != 0, {}, {}};
                c.vs_gemv = abba(a16, bgemv, 10, 8);
                c.vs_t32 = abba(a16, b32, 10, 8);
                cells.push_back(c);
                char nm[96];
                std::snprintf(nm, sizeof nm, "16x64 vs gemv [%u->%u] M=%2u %s", Kk, Nn, R, cold ? "cold" : "hot ");
                print_abba(nm, "16x64", "gemv", c.vs_gemv);
            }
        }
    }
    // Summary: 16x64 vs the 32x64 tile / the SIMT GEMV, over the 16 shape x M cells (hot and cold).
    for (int cold = 0; cold < 2; ++cold) {
        double g_t32 = 0, g_gemv = 0;
        uint32_t n = 0, t32_wins = 0, gemv_wins = 0;
        for (const Cell& c : cells) {
            if (c.cold != (cold != 0)) continue;
            ++n;
            g_t32 += std::log(c.vs_t32.speedup);
            g_gemv += std::log(c.vs_gemv.speedup);
            t32_wins += c.vs_t32.speedup > 1.0;
            gemv_wins += c.vs_gemv.speedup > 1.0;
        }
        std::printf("  [BENCH] %s over %u cells: 16x64 faster than 32x64 on %u (geomean %.4fx); 16x64 faster than "
                    "qw4_bf16_gemv on %u (geomean %.4fx)\n",
                    cold ? "cold" : "hot ", n, t32_wins, std::exp(g_t32 / n), gemv_wins, std::exp(g_gemv / n));
    }
    report(!cells.empty(), "dense_16x64 ABBA completed (%zu cells; timings informational)", cells.size());
}

void test_m5_bench() {
    std::printf("\n== M5 paired ABBA benchmarks (within-process, cycle 0 dropped; ratio = B / A, > 1 => A faster) ==\n");
    OptsGuard guard;
    const Qwen4NaxOpts m5 = make_opts(true, true), m4 = make_opts(false, false);

    // QSA indexer scoring: NAX vs M2 qw4_qsa_score.
    for (uint32_t rows : {64u, 1024u}) {
        const uint32_t ng = 8192, pos0 = 4 * ng - rows;
        const QsaData d = make_qsa(QsaCase{rows, pos0, 4, kQsaDim, 4 * kQsaDim, 0, 0, NaxQsaTile::Auto});
        Buf sa = make_buf(size_t(rows) * ng * 4), sb = make_buf(size_t(rows) * ng * 4);
        auto enc = [&](bool nax, const Buf& sc) {
            return [&, nax, psc = &sc](MetalCommandStream& s) {
                N().set_opts(make_opts(true, nax));
                NaxQsaScoreArgs a{};
                a.q = d.bq.view(); a.pool = d.bpool.view(); a.scores = psc->view();
                a.rows = rows; a.pos0 = pos0; a.n_heads = 4; a.q_head_stride = kQsaDim;
                return N().qsa_score(s, a);
            };
        };
        auto ea = enc(true, sa);
        auto eb = enc(false, sb);
        const AbbaResult r = abba(ea, eb, 12, rows == 64 ? 20 : 4);
        char nm[96];
        std::snprintf(nm, sizeof nm, "QSA score rows=%u ng=%u (A = NAX, B = M2 qw4_qsa_score)", rows, ng);
        print_abba(nm, "NAX", "M2", r);
        report(std::isfinite(r.a_us) && r.a_us > 0, "bench %s ran", nm);
    }

    // MoE: E = 256, top-8, D = 2048, I = 512.
    const uint32_t E = 256, D = 2048, I = 512, k = 8;
    std::printf("  generating E=%u FP8 expert weights (%.0f MiB)...\n", E, 3.0 * E * I * D / 1048576.0);
    MoeW m = make_moe_w_fast(E, D, I);
    for (uint32_t T : {1024u, 2048u}) {
        std::vector<int> ids(size_t(T) * k);
        std::vector<uint16_t> wts(size_t(T) * k);
        std::vector<int> pool(E);
        for (uint32_t t = 0; t < T; ++t) {
            std::iota(pool.begin(), pool.end(), 0);
            for (uint32_t s = 0; s < k; ++s) {
                std::swap(pool[s], pool[s + uint32_t(irand(0, int(E - s) - 1))]);
                ids[size_t(t) * k + s] = pool[s];
                wts[size_t(t) * k + s] = f2bf(urand(0.02f, 0.3f));
            }
        }
        Buf bx = make_buf_from(rand_bf16(size_t(T) * D, -1.0f, 1.0f)), bi = make_buf_from(ids), bw = make_buf_from(wts);
        Buf ws = make_buf(nax_moe_workspace_bytes(T, k, E, D, I));
        Buf o1 = make_buf(size_t(T) * D * 2), o2 = make_buf(size_t(T) * D * 2);
        auto enc = [&](const Qwen4NaxOpts o, const Buf& out) {
            return [&, o, pout = &out](MetalCommandStream& s) {
                N().set_opts(o);
                return nax_moe_encode(s, m, bx.view(), bi.view(), bw.view(), pout->view(), ws.view(), {}, T, k,
                                      NaxMoePath::Auto);
            };
        };
        char nm[128];
        {
            auto ea = enc(m5, o1);
            auto eb = enc(m4, o2);
            const AbbaResult r = abba(ea, eb, 10, 2);
            std::snprintf(nm, sizeof nm, "NAX MoE T=%u E=%u top-%u D=%u I=%u: M5 gather vs M4", T, E, k, D, I);
            print_abba(nm, "M5", "M4", r);
            report(std::isfinite(r.a_us) && r.a_us > 0, "bench %s ran", nm);
        }
        report(same_bytes(o1.as<uint8_t>(), o2.as<uint8_t>(), size_t(T) * D * 2),
               "T=%u: benchmark outputs M5 == M4 bitwise", T);
        // (P6H dq-moe gather benchmark lives in test_dq_moe_bench: `test_qwen4_nax dqbench`)

        // Stage breakdown (informational): the gather alone on a bucketed workspace (from the runs above).
        const NaxMoeWorkspaceLayout L = nax_moe_workspace_layout(T, k, E, D, I);
        const Qw4NaxMoeParams p = gather_params(L, T, k, E, D, I);
        const BufferView xb = ws.at(L.xs_bf16, uint64_t(L.rows_pad) * D * 2), xh = ws.at(L.xs_half, uint64_t(L.rows_pad) * D * 2);
        const BufferView xam = ws.at(L.x_amax, uint64_t(L.rows_pad) * 4), so = ws.at(L.sorted, uint64_t(L.n_assign) * 4);
        const BufferView off = ws.at(L.offsets, uint64_t(E + 1) * 4), cnt = ws.at(L.counts, uint64_t(E) * 4);
        const BufferView te = ws.at(L.tile_expert, uint64_t(L.max_tiles) * 4), tm = ws.at(L.tile_mt, uint64_t(L.max_tiles) * 4);
        const BufferView nt = ws.at(L.n_tiles, 16);
        auto ga = [&](MetalCommandStream& s) {
            const std::array<BufferView, 10> b = {bx.view(), so, xb, xh, xam, off, cnt, te, tm, nt};
            s.dispatch_threadgroups(N().pipeline(NaxKernel::MoeGatherTile), L.max_tiles, 1, 1, 256, 1, 1, b.data(), 10, &p,
                                    sizeof p, 0);
            return Status::Ok();
        };
        auto gb = [&](MetalCommandStream& s) {
            const std::array<BufferView, 5> b = {bx.view(), so, xb, xh, xam};
            s.dispatch_threadgroups(N().pipeline(NaxKernel::MoeGather), L.n_assign, 1, 1, 64, 1, 1, b.data(), 5, &p,
                                    sizeof p, 0);
            return Status::Ok();
        };
        const AbbaResult rg = abba(ga, gb, 10, 10);
        std::snprintf(nm, sizeof nm, "  stage gather T=%u (per-tile half-only vs per-row bf16+half)", T);
        print_abba(nm, "M5", "M4", rg);
    }
}

// =========================================================================================================
// P6H: DynamoQ zero-copy MoE gather (qw4_dq_moe_nax_gate_up_gather_{i8,i4}) vs gather + gate_up_{i8,i4}
// =========================================================================================================
struct DqMoeSet {
    Buf blob, refs;
    uint32_t E = 0, D = 0, I = 0;
    uint32_t mask_gu = 0, mask_dn = 0;
};

uint16_t f2half(float v) {
    const __fp16 h = static_cast<__fp16>(v);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// Expert e uses bits (e & 1 ? b : a) for gate/up and down. Random packed bytes are valid int8 / int4 payloads.
bool make_dq_moe(DqMoeSet* out, uint32_t E, uint32_t D, uint32_t I, uint32_t gu_a, uint32_t gu_b, uint32_t dn_a,
                 uint32_t dn_b, bool bf) {
    auto al = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    std::vector<uint64_t> off(size_t(E) * 6);
    uint64_t total = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t bg = (e & 1u) ? gu_b : gu_a, bd = (e & 1u) ? dn_b : dn_a;
        const uint64_t sz[6] = {uint64_t(I) * D * bg / 8, uint64_t(I) * D * bg / 8, uint64_t(D) * I * bd / 8,
                                uint64_t(I) * (D / 128) * 2, uint64_t(I) * (D / 128) * 2, uint64_t(D) * (I / 128) * 2};
        for (int j = 0; j < 6; ++j) {
            off[size_t(e) * 6 + j] = total;
            total += al(sz[j]);
        }
        out->mask_gu |= bg == 8 ? 1u : 2u;
        out->mask_dn |= bd == 8 ? 1u : 2u;
    }
    out->blob = make_buf(total);
    out->refs = make_buf(uint64_t(E) * sizeof(Qw4DqExpertRef));
    out->E = E;
    out->D = D;
    out->I = I;
    uint64_t x = 0x9E3779B97F4A7C15ull ^ (uint64_t(E) << 20) ^ D;
    auto* base = out->blob.as<uint8_t>();
    auto* refs = out->refs.as<Qw4DqExpertRef>();
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t bg = (e & 1u) ? gu_b : gu_a, bd = (e & 1u) ? dn_b : dn_a;
        const uint64_t sz[6] = {uint64_t(I) * D * bg / 8, uint64_t(I) * D * bg / 8, uint64_t(D) * I * bd / 8,
                                uint64_t(I) * (D / 128) * 2, uint64_t(I) * (D / 128) * 2, uint64_t(D) * (I / 128) * 2};
        for (int j = 0; j < 6; ++j) {
            uint8_t* p = base + off[size_t(e) * 6 + j];
            if (j < 3) {
                for (uint64_t i = 0; i + 8 <= sz[j]; i += 8) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    std::memcpy(p + i, &x, 8);
                }
                for (uint64_t i = sz[j] & ~uint64_t(7); i < sz[j]; ++i) p[i] = uint8_t(i * 131u);
            } else {
                const float sc = (j == 5 ? bd : bg) == 8 ? 1.0f / 256.0f : 1.0f / 16.0f;
                for (uint64_t i = 0; i < sz[j] / 2; ++i) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    const float v = sc * (0.5f + float(x & 1023u) / 1023.0f);
                    const uint16_t h = bf ? f2bf(v) : f2half(v);
                    std::memcpy(p + 2 * i, &h, 2);
                }
            }
        }
        Qw4DqExpertRef& r = refs[e];
        r.gate_q = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 0];
        r.up_q = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 1];
        r.down_q = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 2];
        r.gate_s = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 3];
        r.up_s = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 4];
        r.down_s = out->blob.mb.gpu_addr + off[size_t(e) * 6 + 5];
        r.bits_gu = (e & 1u) ? gu_b : gu_a;
        r.bits_dn = (e & 1u) ? dn_b : dn_a;
        r.group_gu = 128;
        r.group_dn = 128;
        r.scale_flags = bf ? (QW4_DQ_SCALE_GU_BF16 | QW4_DQ_SCALE_DN_BF16) : 0u;
        r._pad0 = 0;
    }
    return true;
}

struct DqMoeRoute {
    Buf ids, wts, xt;
    uint32_t T = 0, top_k = 8, xs = 0;
};

// hot = every token also hits experts 0..2 (multi-tile experts + ragged tail); `invalid` marks ~6% of the
// assignments unrouted (-1 or >= E).
DqMoeRoute make_dq_route(uint32_t T, uint32_t E, uint32_t D, uint32_t xs, bool hot, bool invalid) {
    DqMoeRoute r;
    r.T = T;
    r.xs = xs;
    const uint32_t k = r.top_k;
    std::vector<int32_t> ids(size_t(T) * k);
    std::vector<uint16_t> w(size_t(T) * k);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < k; ++s) {
            int32_t e = hot && s < 3 ? int32_t(s) : irand(0, int(E) - 1);
            if (invalid && irand(0, 15) == 0) e = (irand(0, 1) != 0) ? -1 : int32_t(E + irand(0, 7));
            ids[size_t(t) * k + s] = e;
            w[size_t(t) * k + s] = f2bf(urand(0.02f, 0.4f));
        }
    }
    r.ids = make_buf_from(ids);
    r.wts = make_buf_from(w);
    std::vector<uint16_t> x(size_t(T) * xs, 0);
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t c = 0; c < D; ++c) x[size_t(t) * xs + c] = f2bf(urand(-1.0f, 1.0f));
    r.xt = make_buf_from(x);
    return r;
}

struct DqMoeRun {
    Buf ws, signs;
    DqMoeNaxArgs a;
    DqMoeNaxLayout L;
    Qw4DqMoeNaxParams p;
};

void setup_dq_run(DqMoeRun* R, const DqMoeSet& S, const DqMoeRoute& r, uint32_t sign_mode) {
    R->L = dq_moe_nax_layout(r.T, r.top_k, S.E, S.D, S.I);
    R->ws = make_buf(R->L.total);
    R->signs = make_buf(std::max<uint32_t>(S.I / 8u, 16u));
    for (uint32_t i = 0; i < S.I / 8u; ++i) R->signs.as<uint8_t>()[i] = uint8_t(irand(0, 255));
    DqMoeNaxArgs& a = R->a;
    a.refs = S.refs.view();
    a.ids = r.ids.view();
    a.weights = r.wts.view();
    a.xt = r.xt.view();
    a.sign_bits = sign_mode == 1u ? R->signs.view() : S.refs.view();
    a.workspace = R->ws.view();
    a.tokens = r.T;
    a.top_k = r.top_k;
    a.d_model = S.D;
    a.d_ff = S.I;
    a.x_stride = r.xs;
    a.n_experts = S.E;
    a.sign_mode = sign_mode;
    a.seed = 0x5EEDull + sign_mode;
    a.bucket_mask_gu = S.mask_gu;
    a.bucket_mask_dn = S.mask_dn;
    a.bucket_mask = S.mask_gu | S.mask_dn;
    Qw4DqMoeNaxParams& p = R->p;
    std::memset(&p, 0, sizeof p);
    p.n_assign = r.T * r.top_k;
    p.top_k = r.top_k;
    p.d_model = S.D;
    p.d_ff = S.I;
    p.tokens = r.T;
    p.n_experts = S.E;
    p.max_tiles = R->L.max_tiles;
    p.x_stride = r.xs;
    p.sign_mode = sign_mode;
    p.seed_lo = uint32_t(a.seed & 0xFFFFFFFFull);
    p.seed_hi = uint32_t(a.seed >> 32);
}

// Encode the new fused kernel for every bucket present (needs the scan / bucket results already in R->ws).
void encode_dq_gather_gu(MetalCommandStream& s, DqMoeRun& R, const DqMoeSet& S, const DqMoeRoute& r,
                         const MetalPipeline* pg) {
    const BufferView W = R.ws.view();
    const BufferView sorted = W.slice(R.L.sorted, uint64_t(r.T) * r.top_k * 4u);
    const BufferView hs = W.slice(R.L.hs, uint64_t(r.T) * r.top_k * S.I * 2u);
    const BufferView ind = W.slice(R.L.ind_gu, 24u);
    const BufferView sb = R.a.sign_mode == 1u ? R.a.sign_bits : R.a.refs;
    for (uint32_t b = 0; b < 2u; ++b) {
        if ((S.mask_gu & (1u << b)) == 0u) continue;
        R.p.bucket = b;
        const BufferView tiles = W.slice(R.L.tiles_gu + uint64_t(b) * R.L.max_tiles * 16u, uint64_t(R.L.max_tiles) * 16u);
        const std::array<BufferView, 6> bufs = {R.a.refs, r.xt.view(), tiles, sorted, hs, sb};
        s.dispatch_threadgroups_indirect(pg[b], ind.gpu_addr + uint64_t(b) * 12u, 128, 1, 1, bufs.data(), 6u, &R.p,
                                         uint32_t(sizeof(R.p)), 0);
    }
}

bool get_dq_gather_pipes(MetalPipeline* pg) {
    const char* names[2] = {"qw4_dq_moe_nax_gate_up_gather_i8", "qw4_dq_moe_nax_gate_up_gather_i4"};
    for (int b = 0; b < 2; ++b) {
        const Status st = g_gpu->dev->get_pipeline(names[b], &pg[b]);
        if (!st.ok() || !pg[b].valid()) {
            report(false, "pipeline %s: %s", names[b], st.message.c_str());
            return false;
        }
        info("%s: maxTotalThreadsPerThreadgroup = %u", names[b], unsigned(pg[b].max_threads_per_threadgroup));
        if (!report(pg[b].max_threads_per_threadgroup >= 128u, "%s supports a 128-thread threadgroup", names[b]))
            return false;
    }
    return true;
}

// Independent host FP64 oracle (sign_mode 0): hs = rA(H_128(silu(g) * u)) from the dequantized gate / up, and
// ys = rA(Σ down · hs_gpu * w) from the GPU hs (decouples the two stages). rel_l2 <= 4e-3 (BF16 outputs).
void dq_moe_oracle_case(const MetalPipeline* pg, uint32_t gu_a, uint32_t gu_b, uint32_t dn_a, uint32_t dn_b, bool bf) {
    const uint32_t E = 4, D = 256, I = 128, T = 17;
    DqMoeSet S;
    make_dq_moe(&S, E, D, I, gu_a, gu_b, dn_a, dn_b, bf);
    const DqMoeRoute r = make_dq_route(T, E, D, D, true, true);
    DqMoeRun R;
    setup_dq_run(&R, S, r, 0);
    const uint32_t n_assign = T * r.top_k;
    BufferView ys, inv;
    Status st = run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R.a, &ys, &inv); });
    if (!st.ok()) {
        report(false, "oracle: dq_moe_nax failed: %s", st.message.c_str());
        return;
    }
    std::memset(R.ws.as<uint8_t>() + R.L.hs, 0xFF, size_t(n_assign) * I * 2);
    st = run_frame([&](MetalCommandStream& s) {
        encode_dq_gather_gu(s, R, S, r, pg);
        return Status::Ok();
    });
    if (!st.ok()) {
        report(false, "oracle: gate_up_gather failed: %s", st.message.c_str());
        return;
    }
    const uint32_t* sorted = reinterpret_cast<const uint32_t*>(R.ws.as<uint8_t>() + R.L.sorted);
    const uint32_t nvalid = reinterpret_cast<const uint32_t*>(R.ws.as<uint8_t>() + R.L.offsets)[E];
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(R.ws.as<uint8_t>() + R.L.hs);
    const uint16_t* ysg = reinterpret_cast<const uint16_t*>(R.ws.as<uint8_t>() + R.L.ys);
    const int32_t* ids = r.ids.as<int32_t>();
    const uint16_t* wts = r.wts.as<uint16_t>();
    const uint16_t* xt = r.xt.as<uint16_t>();
    const uint8_t* blob = S.blob.as<uint8_t>();
    const Qw4DqExpertRef* refs = S.refs.as<Qw4DqExpertRef>();
    auto ptr = [&](uint64_t addr) { return blob + (addr - S.blob.mb.gpu_addr); };
    auto qv = [](const uint8_t* q, uint32_t bits, uint64_t i) -> double {
        if (bits == 8) return double(int8_t(q[i]));
        const uint8_t b = q[i >> 1];
        const int v = (i & 1u) ? (b >> 4) : (b & 15);
        return double(v >= 8 ? v - 16 : v);
    };
    auto sv = [&](const uint8_t* sp, uint64_t i) -> double {
        uint16_t raw;
        std::memcpy(&raw, sp + 2 * i, 2);
        if (bf) return double(bf2f(raw));
        __fp16 h;
        std::memcpy(&h, &raw, 2);
        return double(float(h));
    };
    std::vector<double> got_h, ref_h, got_y, ref_y;
    for (uint32_t s = 0; s < nvalid; ++s) {
        const uint32_t a = sorted[s], tok = a / r.top_k;
        const Qw4DqExpertRef& e = refs[uint32_t(ids[a])];
        std::vector<double> h(I);
        for (uint32_t n = 0; n < I; ++n) {
            double g = 0, u = 0;
            for (uint32_t grp = 0; grp < D / 128; ++grp) {
                double pg_ = 0, pu = 0;
                for (uint32_t k = grp * 128; k < (grp + 1) * 128; ++k) {
                    const double x = double(bf2f(xt[size_t(tok) * r.xs + k]));
                    pg_ += x * qv(ptr(e.gate_q), e.bits_gu, uint64_t(n) * D + k);
                    pu += x * qv(ptr(e.up_q), e.bits_gu, uint64_t(n) * D + k);
                }
                g += pg_ * sv(ptr(e.gate_s), uint64_t(n) * (D / 128) + grp);
                u += pu * sv(ptr(e.up_s), uint64_t(n) * (D / 128) + grp);
            }
            h[n] = silu_d(g) * u;
        }
        for (uint32_t b0 = 0; b0 < I; b0 += 128) {  // unnormalized WHT-128 (Sylvester order)
            for (uint32_t i = 0; i < 128; ++i) {
                double acc = 0;
                for (uint32_t j = 0; j < 128; ++j) acc += (__builtin_popcount(i & j) & 1) ? -h[b0 + j] : h[b0 + j];
                ref_h.push_back(acc);
                got_h.push_back(double(bf2f(hs[size_t(s) * I + b0 + i])));
            }
        }
        const double w = double(bf2f(wts[a]));
        for (uint32_t n = 0; n < D; ++n) {
            double y = 0;
            for (uint32_t grp = 0; grp < I / 128; ++grp) {
                double part = 0;
                for (uint32_t k = grp * 128; k < (grp + 1) * 128; ++k)
                    part += double(bf2f(hs[size_t(s) * I + k])) * qv(ptr(e.down_q), e.bits_dn, uint64_t(n) * I + k);
                y += part * sv(ptr(e.down_s), uint64_t(n) * (I / 128) + grp);
            }
            ref_y.push_back(y * w);
            got_y.push_back(double(bf2f(ysg[size_t(s) * D + n])));
        }
    }
    char nm[96];
    std::snprintf(nm, sizeof nm, "oracle gu={%u,%u} dn={%u,%u} %s hs (gate_up_gather)", gu_a, gu_b, dn_a, dn_b,
                  bf ? "bf16" : "fp16");
    check_tol(nm, got_h, ref_h, Tol{2e-2, 4e-3});
    std::snprintf(nm, sizeof nm, "oracle gu={%u,%u} dn={%u,%u} %s ys (down)", gu_a, gu_b, dn_a, dn_b, bf ? "bf16" : "fp16");
    check_tol(nm, got_y, ref_y, Tol{2e-2, 4e-3});
}

void test_dq_moe_gather() {
    std::printf("\n== DynamoQ MoE P6H: zero-copy gather_gate_up vs gather + gate_up (bitwise), ragged / hot / unrouted ==\n");
    if (!K().init_dq_nax(*g_gpu->dev).ok()) {
        skip("dq_moe_nax pipelines unavailable (no Metal 4 NAX metallib)");
        return;
    }
    MetalPipeline pg[2];
    if (!get_dq_gather_pipes(pg)) return;
    dq_moe_oracle_case(pg, 4, 8, 8, 4, false);
    dq_moe_oracle_case(pg, 8, 4, 4, 8, true);
    struct Cfg {
        uint32_t gu_a, gu_b, dn_a, dn_b;
        bool bf;
    };
    // gu = i4 with dn = i8 is the Qwen4-35B-A3B dq-dn8 production config; experts alternate so both buckets run.
    const Cfg cfgs[] = {{8, 4, 8, 4, false}, {4, 4, 8, 8, true}, {8, 8, 4, 4, false}, {4, 8, 8, 4, true}};
    const uint32_t Ts[] = {1, 16, 17, 33, 64, 128, 300};
    uint32_t case_id = 0;
    for (const Cfg& c : cfgs) {
        // (D, I): KG = 4 / 2 N-tiles; KG = 18 (> 16: two-pass scale fallback in legacy); 3 N-tiles (d_ff = 384);
        // KG = 5 (odd: single-group tail of the g += 2 loop).
        for (uint32_t di = 0; di < 4; ++di) {
            const uint32_t D = di == 1 ? 2304u : (di == 3 ? 640u : 512u), E = 12, I = di == 2 ? 384u : 256u;
            DqMoeSet S;
            make_dq_moe(&S, E, D, I, c.gu_a, c.gu_b, c.dn_a, c.dn_b, c.bf);
            size_t tot = 0, bad = 0, oob = 0;
            int worst_ulp = 0;
            for (uint32_t T : Ts) {
                const uint32_t sign_mode = case_id % 3u;
                const uint32_t xs = D + ((case_id & 1u) ? 16u : 0u);
                const DqMoeRoute r = make_dq_route(T, E, D, xs, (T % 2u) == 1u, (case_id % 4u) == 3u);
                ++case_id;
                DqMoeRun R;
                setup_dq_run(&R, S, r, sign_mode);
                const size_t n_hs = size_t(T) * r.top_k * I;
                std::memset(R.ws.as<uint8_t>() + R.L.hs, 0xFF, n_hs * 2);
                BufferView ys, inv;
                Status st = run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R.a, &ys, &inv); });
                if (!st.ok()) {
                    report(false, "dq_moe_nax (legacy) failed: %s", st.message.c_str());
                    return;
                }
                std::vector<uint16_t> ref(n_hs);
                std::memcpy(ref.data(), R.ws.as<uint8_t>() + R.L.hs, n_hs * 2);
                std::memset(R.ws.as<uint8_t>() + R.L.hs, 0xFF, n_hs * 2);
                st = run_frame([&](MetalCommandStream& s) {
                    encode_dq_gather_gu(s, R, S, r, pg);
                    return Status::Ok();
                });
                if (!st.ok()) {
                    report(false, "gate_up_gather failed: %s", st.message.c_str());
                    return;
                }
                const uint16_t* got = reinterpret_cast<const uint16_t*>(R.ws.as<uint8_t>() + R.L.hs);
                for (size_t i = 0; i < n_hs; ++i) {
                    if (got[i] != ref[i]) {
                        ++bad;
                        worst_ulp = std::max(worst_ulp, bf16_ulp(got[i], ref[i]));
                    }
                    oob += (ref[i] == 0xFFFFu) != (got[i] == 0xFFFFu);  // untouched <=> untouched (unrouted rows)
                }
                tot += n_hs;
            }
            report(bad == 0 && oob == 0,
                   "gu={%u,%u} dn={%u,%u} %s D=%u (KG=%u): gather_gate_up vs gather+gate_up hs %zu/%zu bit-identical, max %d "
                   "ULP, untouched-row mismatches %zu",
                   c.gu_a, c.gu_b, c.dn_a, c.dn_b, c.bf ? "bf16-scales" : "fp16-scales", D, D / 128u, tot - bad, tot,
                   worst_ulp, oob);
        }
    }
}

// On-demand paired ABBA (`test_qwen4_nax dqbench`): [gather + gate_up] vs zero-copy [gate_up_gather], Qwen4-35B-A3B
// MoE dims (E = 256, top-8, D = 2048, I = 512, gu = i4, dn = i8). Both rows of tiles come from one scan + bucket.
void test_dq_moe_bench() {
    std::printf("\n== DynamoQ MoE P6H paired ABBA (within-process, cycle 0 dropped): gate_up_gather (A) vs gather + gate_up (B); ratio B/A > 1 => A faster ==\n");
    if (!K().init_dq_nax(*g_gpu->dev).ok()) {
        skip("dq_moe_nax pipelines unavailable");
        return;
    }
    MetalPipeline pg[2], plg, plgu[2], pdn[2];
    if (!g_gpu->dev->get_pipeline("qw4_dq_moe_nax_down_i8", &pdn[0]).ok() ||
        !g_gpu->dev->get_pipeline("qw4_dq_moe_nax_down_i4", &pdn[1]).ok()) {
        report(false, "down dq moe pipelines missing");
        return;
    }
    if (!get_dq_gather_pipes(pg)) return;
    if (!g_gpu->dev->get_pipeline("qw4_dq_moe_nax_gather", &plg).ok() ||
        !g_gpu->dev->get_pipeline("qw4_dq_moe_nax_gate_up_i8", &plgu[0]).ok() ||
        !g_gpu->dev->get_pipeline("qw4_dq_moe_nax_gate_up_i4", &plgu[1]).ok()) {
        report(false, "legacy dq moe pipelines missing");
        return;
    }
    const uint32_t E = 256, D = 2048, I = 512;
    DqMoeSet S;
    make_dq_moe(&S, E, D, I, 4, 4, 8, 8, false);
    for (uint32_t T : {1024u, 2048u, 4096u}) {
        const DqMoeRoute r = make_dq_route(T, E, D, D, false, false);
        DqMoeRun R;
        setup_dq_run(&R, S, r, 2);
        BufferView ys, inv;
        const Status st = run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R.a, &ys, &inv); });
        if (!st.ok()) {
            report(false, "dq_moe_nax failed: %s", st.message.c_str());
            return;
        }
        const BufferView W = R.ws.view();
        const uint64_t n = uint64_t(T) * r.top_k;
        auto legacy = [&](MetalCommandStream& s) {
            const BufferView sorted = W.slice(R.L.sorted, n * 4u), off = W.slice(R.L.offsets, (uint64_t(E) + 1u) * 4u);
            const BufferView xs = W.slice(R.L.xs, n * D * 2u), hs = W.slice(R.L.hs, n * I * 2u);
            const BufferView ind = W.slice(R.L.ind_gu, 24u);
            {
                const std::array<BufferView, 4> bufs = {r.xt.view(), sorted, off, xs};
                s.dispatch_threadgroups(plg, uint32_t(n), 1, 1, 128, 1, 1, bufs.data(), 4u, &R.p, uint32_t(sizeof(R.p)), 0);
            }
            bar(s);
            for (uint32_t b = 0; b < 2u; ++b) {
                if ((S.mask_gu & (1u << b)) == 0u) continue;
                R.p.bucket = b;
                const BufferView tiles = W.slice(R.L.tiles_gu + uint64_t(b) * R.L.max_tiles * 16u, uint64_t(R.L.max_tiles) * 16u);
                const std::array<BufferView, 5> bufs = {R.a.refs, xs, tiles, hs, R.a.refs};
                s.dispatch_threadgroups_indirect(plgu[b], ind.gpu_addr + uint64_t(b) * 12u, 128, 1, 1, bufs.data(), 5u, &R.p,
                                                 uint32_t(sizeof(R.p)), 0);
            }
            return Status::Ok();
        };
        auto fused = [&](MetalCommandStream& s) {
            encode_dq_gather_gu(s, R, S, r, pg);
            return Status::Ok();
        };
        // abba(A = candidate, B = baseline): B / A > 1 => the zero-copy kernel is faster.
        const AbbaResult res = abba(fused, legacy, 8, 2);
        char nm[128];
        std::snprintf(nm, sizeof nm, "dq MoE gather+gate_up T=%u E=%u D=%u I=%u (gu=i4)", T, E, D, I);
        print_abba(nm, "gate_up_gather", "gather+gate_up", res);
        report(std::isfinite(res.a_us) && res.a_us > 0 && std::isfinite(res.b_us) && res.b_us > 0, "bench %s ran", nm);

        // Full routed GEMM pipeline: [gate_up_gather + down] (A) vs [gather + gate_up + down] (B).
        auto down = [&](MetalCommandStream& s) {
            const BufferView sorted = W.slice(R.L.sorted, n * 4u);
            const BufferView hs = W.slice(R.L.hs, n * I * 2u), ys = W.slice(R.L.ys, n * D * 2u);
            const BufferView ind = W.slice(R.L.ind_dn, 24u);
            for (uint32_t b = 0; b < 2u; ++b) {
                if ((S.mask_dn & (1u << b)) == 0u) continue;
                R.p.bucket = b;
                const BufferView tiles = W.slice(R.L.tiles_dn + uint64_t(b) * R.L.max_tiles * 16u, uint64_t(R.L.max_tiles) * 16u);
                const std::array<BufferView, 6> bufs = {R.a.refs, hs, tiles, sorted, R.a.weights, ys};
                s.dispatch_threadgroups_indirect(pdn[b], ind.gpu_addr + uint64_t(b) * 12u, 128, 1, 1, bufs.data(), 6u, &R.p,
                                                 uint32_t(sizeof(R.p)), 0);
            }
        };
        auto fused_full = [&](MetalCommandStream& s) {
            fused(s);
            bar(s);
            down(s);
            return Status::Ok();
        };
        auto legacy_full = [&](MetalCommandStream& s) {
            legacy(s);
            bar(s);
            down(s);
            return Status::Ok();
        };
        const AbbaResult rf = abba(fused_full, legacy_full, 8, 2);
        std::snprintf(nm, sizeof nm, "dq MoE gu + down T=%u E=%u D=%u I=%u (gu=i4, dn=i8)", T, E, D, I);
        print_abba(nm, "gather_gu+down", "gather+gu+down", rf);

        // down alone.
        auto down_only = [&](MetalCommandStream& s) {
            down(s);
            return Status::Ok();
        };
        const AbbaResult rd = abba(down_only, down_only, 6, 2);
        std::printf("  down alone T=%u: %.1f us\n", T, rd.a_us);
    }
}

// =========================================================================================================
// 9. P6i draft-head kernels: fused DQ lm_head argmax R <= 16, fused Q4 top-16 stage 1, Q2-g64 draft head
// =========================================================================================================
// Mirrors of the shader-local parameter PODs (qw4_sampler.metal / qw4_head_screen.metal).
struct P6iDqHeadArgmaxParams {
    uint32_t N, K, G, R, x_stride, n_blocks, mode, pad0;
};
struct P6iHeadQ4Top16Params {
    uint32_t vocab, d, rows, n_blocks;
};
struct P6iHeadQ2Params {
    uint32_t vocab, d, groups, n_blocks;
};
struct P6iHeadQ2DqParams {
    uint32_t vocab, d, groups, group_size, scale_bf16, pad0, pad1, pad2;
};
static_assert(sizeof(P6iDqHeadArgmaxParams) == 32 && sizeof(P6iHeadQ4Top16Params) == 16 &&
                  sizeof(P6iHeadQ2Params) == 16 && sizeof(P6iHeadQ2DqParams) == 32,
              "P6i parameter mirrors must match the shader structs");

bool p6i_pipeline(const char* name, MetalPipeline* out) {
    const Status st = g_gpu->dev->get_pipeline(name, out);
    if (!st.ok()) report(false, "pipeline %s: %s", name, st.message.c_str());
    return st.ok();
}

template <size_t NB, typename P>
void p6i_dispatch(MetalCommandStream& s, const MetalPipeline& pl, uint32_t gx, uint32_t gy, uint32_t tx,
                  const std::array<BufferView, NB>& b, const P& p) {
    s.dispatch_threadgroups(pl, gx, gy, 1, tx, 1, 1, b.data(), uint32_t(NB), &p, uint32_t(sizeof(P)), 0);
}

inline uint32_t as_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline uint16_t p6i_f2h(float f) {
    const __fp16 h = static_cast<__fp16>(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
inline float p6i_h2f(uint16_t b) {
    __fp16 h;
    std::memcpy(&h, &b, 2);
    return float(h);
}

struct P6iRng {
    uint64_t s;
    explicit P6iRng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float uni() { return float(next() >> 40) * (1.0f / 16777216.0f); } // [0, 1)
    float sym() { return 2.0f * uni() - 1.0f; }
    float normal() { return (uni() + uni() + uni() + uni() - 2.0f) * 1.7320508f; } // Irwin-Hall, unit variance
};

// ---------------------------------------------------------------------------------------------------------
// 9.1 qw4_dq_lm_head_argmax_i8 R = 1..16 vs dyn_dq_gemv_i8 + qw4_argmax (0-bit)
// ---------------------------------------------------------------------------------------------------------
struct P6iDqHead {
    uint32_t N = 0, Kd = 0, G = 0;
    bool bf16 = false;
    Buf w, sc, xt, logits, part, bv, bi, id_ref, val_ref, id_got, val_got;
    MetalPipeline p1, p2;
    DqKernels* dq = nullptr;

    uint32_t n_blocks() const {
        uint32_t lg = 8u;
        while (lg > Kd / 16u && lg > 1u) lg >>= 1;
        const uint32_t rows_tg = 8u * (32u / lg);
        return (N + rows_tg - 1u) / rows_tg;
    }
    Status base(MetalCommandStream& s, uint32_t R) const {
        DqWeight dw{};
        dw.q = w.view(); dw.scales = sc.view(); dw.n = N; dw.k = Kd; dw.bits = 8; dw.group_size = G;
        dw.scale_bf16 = bf16;
        DqGemvArgs ga{};
        ga.w = dw; ga.xt = xt.view(); ga.y = logits.view(); ga.part = part.view();
        ga.rows = R; ga.x_stride = Kd; ga.y_stride = N; ga.out_f32 = true;
        TRY_ST(dq->gemv(s, ga));
        bar(s);
        ArgmaxArgs am{};
        am.logits = logits.view(); am.ids = id_ref.view(); am.vals = val_ref.view(); am.rows = R; am.vocab = N;
        return K().argmax(s, am);
    }
    // The host launches (n_blocks, R > 8 ? 2 : 1, 1) x 256 threads, then (R, 1, 1) x 1024 threads for stage 2.
    Status fused(MetalCommandStream& s, uint32_t R) const {
        const uint32_t nb = n_blocks();
        const P6iDqHeadArgmaxParams p{N, Kd, G, R, Kd, nb, bf16 ? 4u : 0u, 0u};
        p6i_dispatch<5>(s, p1, nb, R > 8u ? 2u : 1u, 256, {w.view(), sc.view(), xt.view(), bv.view(), bi.view()}, p);
        bar(s);
        p6i_dispatch<4>(s, p2, R, 1, 1024, {bv.view(), bi.view(), id_got.view(), val_got.view()}, p);
        return Status::Ok();
    }
};

void p6i_dq_head_config(DqKernels& dq, uint32_t N, uint32_t Kd, uint32_t G, bool bf16, int flavor,
                        const std::vector<uint32_t>& Rs, bool bench) {
    const uint32_t KG = Kd / G, RM = 16;
    P6iDqHead h;
    h.N = N; h.Kd = Kd; h.G = G; h.bf16 = bf16; h.dq = &dq;
    if (!p6i_pipeline("qw4_dq_lm_head_argmax_i8", &h.p1) || !p6i_pipeline("qw4_dq_lm_head_argmax_stage2", &h.p2)) return;
    const uint32_t nb = h.n_blocks();
    h.w = make_buf(size_t(N) * Kd);
    h.sc = make_buf(size_t(N) * KG * 2u);
    h.xt = make_buf(size_t(RM) * Kd * 4u);
    h.logits = make_buf(size_t(RM) * N * 4u);
    h.part = make_buf(size_t(8) * RM * N * 4u);
    h.bv = make_buf(size_t(RM) * nb * 4u);
    h.bi = make_buf(size_t(RM) * nb * 4u);
    h.id_ref = make_buf(RM * 4u); h.val_ref = make_buf(RM * 4u);
    h.id_got = make_buf(RM * 4u); h.val_got = make_buf(RM * 4u);

    P6iRng rng(0x9E3779B97F4A7C15ULL ^ (uint64_t(N) << 20) ^ (uint64_t(Kd) << 3) ^ uint64_t(flavor + 1));
    int8_t* wp = h.w.as<int8_t>();
    uint16_t* sp = h.sc.as<uint16_t>();
    float* xp = h.xt.as<float>();
    for (size_t i = 0; i < size_t(N) * Kd; ++i) wp[i] = int8_t(int(rng.next() % 241u) - 120);
    for (size_t i = 0; i < size_t(N) * KG; ++i) {
        const float sv = 0.005f + 0.045f * rng.uni();
        sp[i] = bf16 ? f2bf(sv) : p6i_f2h(sv);
    }
    for (size_t i = 0; i < size_t(RM) * Kd; ++i) xp[i] = flavor == 1 ? 0.1f + 1.4f * rng.uni() : 3.0f * rng.uni() - 1.5f;
    const uint32_t tie_ids[4] = {17u, 19u, 137u, N >= 200u ? N - 3u : 0u};
    if (N >= 8) { // normal / subnormal scales of both formats
        sp[size_t(3) * KG] = bf16 ? uint16_t(0x0040u) : uint16_t(0x0200u);
        sp[size_t(4) * KG + KG - 1u] = uint16_t(0x0001u);
    }
    if (flavor == 1) {
        for (uint32_t t : tie_ids) {
            for (uint32_t k = 0; k < Kd; ++k) wp[size_t(t) * Kd + k] = 100;
            for (uint32_t g = 0; g < KG; ++g) sp[size_t(t) * KG + g] = bf16 ? f2bf(0.25f) : uint16_t(0x3400u);
        }
        sp[size_t(5) * KG] = bf16 ? uint16_t(0x7FC0u) : uint16_t(0x7E00u); // NaN scale -> NaN logit must lose
    }
    for (uint32_t R : Rs) {
        std::vector<float> saved;
        if (flavor == 2) { // one NaN activation row: its logits are all NaN, both paths must agree bit-for-bit
            saved.assign(xp + size_t(R - 1) * Kd, xp + size_t(R) * Kd);
            for (uint32_t k = 0; k < Kd; ++k) xp[size_t(R - 1) * Kd + k] = std::nanf("");
        }
        fill_sentinel(h.id_got); fill_sentinel(h.val_got); fill_sentinel(h.bv); fill_sentinel(h.bi);
        const Status s1 = run_frame([&](MetalCommandStream& s) { return h.base(s, R); });
        const Status s2 = run_frame([&](MetalCommandStream& s) { return h.fused(s, R); });
        if (flavor == 2) std::memcpy(xp + size_t(R - 1) * Kd, saved.data(), saved.size() * 4u);
        if (!s1.ok() || !s2.ok()) {
            report(false, "p6i dq head N=%u K=%u R=%u: %s", N, Kd, R, (s1.ok() ? s2 : s1).message.c_str());
            continue;
        }
        const bool id_ok = same_bytes(h.id_ref.as<uint8_t>(), h.id_got.as<uint8_t>(), size_t(R) * 4u);
        const bool val_ok = same_bytes(h.val_ref.as<uint8_t>(), h.val_got.as<uint8_t>(), size_t(R) * 4u);
        bool extra = true;
        if (flavor == 1) { // planted exact ties: the lowest id (17) wins every row; the NaN-scale row 5 never does
            for (uint32_t r = 0; r < R; ++r) extra = extra && h.id_got.as<int32_t>()[r] == 17;
        }
        report(id_ok && val_ok && extra, "dq_lm_head_argmax N=%u K=%u G=%u R=%2u %s flavor %d == gemv + argmax (0-bit id+val%s)",
               N, Kd, G, R, bf16 ? "bf16" : "fp16", flavor, flavor == 1 ? ", ties -> id 17" : "");
    }
    if (bench) {
        std::printf("\n  -- paired ABBA (A = fused qw4_dq_lm_head_argmax_i8 + stage2, B = dyn_dq_gemv_i8 + qw4_argmax), "
                    "N=%u K=%u G=%u, cycle 0 dropped, ratio B / A --\n", N, Kd, G);
        for (uint32_t R : {1u, 2u, 4u, 7u, 8u, 12u, 16u}) { // R = 1 / 2 / 4: unchanged-path regression guards
            auto a = [&](MetalCommandStream& s) { return h.fused(s, R); };
            auto b = [&](MetalCommandStream& s) { return h.base(s, R); };
            const AbbaResult r = abba(a, b, 10, 4);
            char nm[96];
            std::snprintf(nm, sizeof nm, "dq lm_head argmax R=%u N=%u D=%u", R, N, Kd);
            print_abba(nm, "fused", "gemv+argmax", r);
            report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "bench %s ran", nm);
        }
    }
}

void test_p6i_argmax16() {
    std::printf("\n== P6i: qw4_dq_lm_head_argmax_i8 R = 1..16 (2-wave Y grid for R > 8) vs dyn_dq_gemv_i8 + qw4_argmax ==\n");
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    std::vector<uint32_t> all(16);
    std::iota(all.begin(), all.end(), 1u);
    const std::vector<uint32_t> some = {1, 2, 4, 5, 8, 9, 12, 16};
    p6i_dq_head_config(dq, 4099, 512, 128, false, 0, all, false);
    p6i_dq_head_config(dq, 4099, 512, 128, false, 1, all, false);
    p6i_dq_head_config(dq, 4099, 512, 128, false, 2, some, false);
    p6i_dq_head_config(dq, 2561, 256, 64, true, 0, all, false);
    p6i_dq_head_config(dq, 2561, 256, 64, true, 1, all, false);
    p6i_dq_head_config(dq, 2561, 256, 64, true, 2, some, false);
    p6i_dq_head_config(dq, 33, 64, 64, false, 0, all, false);
    p6i_dq_head_config(dq, 1, 64, 64, true, 0, some, false);
    p6i_dq_head_config(dq, 248320, 2048, 128, false, 0, some, true);
    p6i_dq_head_config(dq, 248320, 2048, 64, true, 1, {7, 16}, false);
}

// ---------------------------------------------------------------------------------------------------------
// 9.2 qw4_head_q4_top16_stage1_c{1,2,4} (+ stage 2) vs qw4_head_q4_gemv + qw4_logits_top16_stage1 + stage 2 (0-bit)
// ---------------------------------------------------------------------------------------------------------
struct P6iTop16Run {
    uint32_t V = 0, D = 0, nb = 0;
    Buf x, q4, sc, logits, rbv, rbi, rov, roi, fbv, fbi, fov, foi;
    MetalPipeline p1, p2;

    Status base(MetalCommandStream& s, uint32_t rows) const {
        HeadQ4GemvArgs g{};
        g.x = x.view(); g.q4 = q4.view(); g.scales = sc.view(); g.logits = logits.view();
        g.rows = rows; g.vocab = V; g.d = D;
        TRY_ST(K().head_q4_gemv(s, g));
        bar(s);
        LogitsTop16Args t{};
        t.logits = logits.view(); t.blk_val = rbv.view(); t.blk_id = rbi.view(); t.out_val = rov.view();
        t.out_id = roi.view(); t.rows = rows; t.vocab = V;
        return K().logits_top16(s, t);
    }
    Status fused(MetalCommandStream& s, uint32_t rows) const {
        const P6iHeadQ4Top16Params p{V, D, rows, nb};
        p6i_dispatch<5>(s, p1, nb, 1, 256, {x.view(), q4.view(), sc.view(), fbv.view(), fbi.view()}, p);
        bar(s);
        const Qw4Top16Params q{V, rows, nb, 0u};
        p6i_dispatch<4>(s, p2, 1, rows, 256, {fbv.view(), fbi.view(), fov.view(), foi.view()}, q);
        return Status::Ok();
    }
};

void p6i_top16_config(uint32_t V, uint32_t D, const std::vector<uint32_t>& rows_list, bool bench) {
    P6iTop16Run t;
    t.V = V; t.D = D; t.nb = top16_blocks(V);
    const uint32_t RM = 7;
    const char* nm = D == 512 ? "qw4_head_q4_top16_stage1_c1" : (D == 1024 ? "qw4_head_q4_top16_stage1_c2" : "qw4_head_q4_top16_stage1_c4");
    if (!p6i_pipeline(nm, &t.p1) || !p6i_pipeline("qw4_logits_top16_stage2", &t.p2)) return;
    const size_t blk = size_t(RM) * t.nb * 16u * 4u;
    t.x = make_buf(size_t(RM) * D * 2u);
    t.q4 = make_buf(head_q4_bytes(V, D));
    t.sc = make_buf(head_q4_scale_bytes(V, D));
    t.logits = make_buf(size_t(RM) * V * 4u);
    t.rbv = make_buf(blk); t.rbi = make_buf(blk); t.fbv = make_buf(blk); t.fbi = make_buf(blk);
    t.rov = make_buf(RM * 16u * 4u); t.roi = make_buf(RM * 16u * 4u);
    t.fov = make_buf(RM * 16u * 4u); t.foi = make_buf(RM * 16u * 4u);
    Buf wbuf = make_buf(size_t(V) * D * 2u);
    P6iRng rng(0xC0FFEE1234567ULL ^ (uint64_t(V) << 12) ^ D);
    uint16_t* wp = wbuf.as<uint16_t>();
    uint16_t* xp = t.x.as<uint16_t>();
    for (size_t i = 0; i < size_t(V) * D; ++i) wp[i] = f2bf(0.04f * rng.normal());
    for (size_t i = 0; i < size_t(RM) * D; ++i) xp[i] = f2bf(rng.sym());
    auto quantize = [&]() {
        return run_frame([&](MetalCommandStream& s) {
            HeadQ4QuantArgs qa{};
            qa.w = wbuf.view(); qa.q4 = t.q4.view(); qa.scales = t.sc.view(); qa.vocab = V; qa.d = D;
            return K().head_quantize_q4_g64(s, qa);
        });
    };
    if (!report(quantize().ok(), "p6i top16 V=%u D=%u: head_quantize_q4_g64", V, D)) return;

    std::vector<uint32_t> planted;
    for (uint32_t id : {5u, 6u, 63u, 64u, 65u, 1000u, 1023u, 1024u, V / 2u, V >= 2u ? V - 2u : 0u, V - 1u}) {
        if (id < V) planted.push_back(id);
    }
    std::sort(planted.begin(), planted.end());
    planted.erase(std::unique(planted.begin(), planted.end()), planted.end());

    auto run = [&](uint32_t rows, int flavor) {
        std::vector<uint16_t> saved(xp, xp + size_t(RM) * D);
        if (flavor == 1) {
            for (size_t i = 0; i < size_t(RM) * D; ++i) xp[i] = f2bf(0.1f + 0.9f * std::fabs(rng.sym()));
        } else if (flavor == 2) { // last row all-NaN, first row (rows > 1) carries a +Inf
            for (uint32_t k = 0; k < D; ++k) xp[size_t(rows - 1) * D + k] = 0x7FC0u;
            if (rows > 1) xp[3] = 0x7F80u;
        }
        fill_sentinel(t.rbv); fill_sentinel(t.rbi); fill_sentinel(t.fbv); fill_sentinel(t.fbi);
        fill_sentinel(t.rov); fill_sentinel(t.roi); fill_sentinel(t.fov); fill_sentinel(t.foi);
        const Status s1 = run_frame([&](MetalCommandStream& s) { return t.base(s, rows); });
        const Status s2 = run_frame([&](MetalCommandStream& s) { return t.fused(s, rows); });
        std::memcpy(xp, saved.data(), saved.size() * 2u);
        if (!s1.ok() || !s2.ok()) {
            report(false, "p6i top16 V=%u D=%u rows=%u: %s", V, D, rows, (s1.ok() ? s2 : s1).message.c_str());
            return;
        }
        const size_t nblk = size_t(rows) * t.nb * 16u * 4u, nout = size_t(rows) * 16u * 4u;
        const bool blk_ok = same_bytes(t.rbv.as<uint8_t>(), t.fbv.as<uint8_t>(), nblk) &&
                            same_bytes(t.rbi.as<uint8_t>(), t.fbi.as<uint8_t>(), nblk);
        const bool out_ok = same_bytes(t.rov.as<uint8_t>(), t.fov.as<uint8_t>(), nout) &&
                            same_bytes(t.roi.as<uint8_t>(), t.foi.as<uint8_t>(), nout);
        bool ties_ok = true;
        if (flavor == 1) { // identical planted rows: the lowest ids, ascending, lead every row's top-16
            const size_t m = std::min<size_t>(16, planted.size());
            for (uint32_t r = 0; r < rows; ++r) {
                for (size_t i = 0; i < m; ++i) ties_ok = ties_ok && uint32_t(t.foi.as<int32_t>()[r * 16u + i]) == planted[i];
            }
        }
        report(blk_ok && out_ok && ties_ok, "top16 V=%u D=%u(c%u) rows=%u flavor %d: block lists + top-16 0-bit == gemv + top16 stage1/2%s",
               V, D, D / 512u, rows, flavor, flavor == 1 ? " (ties -> ascending ids)" : "");
    };
    for (uint32_t rows : rows_list) run(rows, 0);
    for (uint32_t rows : {1u, rows_list.back()}) run(rows, 2);
    // Planted identical rows (equal logits for every x) -> ties.
    for (uint32_t id : planted) {
        for (uint32_t k = 0; k < D; ++k) wp[size_t(id) * D + k] = 0x3F00u; // 0.5
    }
    if (quantize().ok()) {
        for (uint32_t rows : {1u, rows_list.back()}) run(rows, 1);
    }

    if (bench) {
        std::printf("\n  -- paired ABBA (A = qw4_head_q4_top16_stage1_c%u + stage2, B = qw4_head_q4_gemv_c%u + top16 stage1 + "
                    "stage2), V=%u D=%u, cycle 0 dropped, ratio B / A --\n", D / 512u, D / 512u, V, D);
        for (uint32_t rows : {7u, 4u, 1u}) {
            auto a = [&](MetalCommandStream& s) { return t.fused(s, rows); };
            auto b = [&](MetalCommandStream& s) { return t.base(s, rows); };
            const AbbaResult r = abba(a, b, 10, 4);
            char name[96];
            std::snprintf(name, sizeof name, "q4 top16 rows=%u V=%u D=%u", rows, V, D);
            print_abba(name, "fused", "gemv+top16", r);
            report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "bench %s ran", name);
        }
    }
}

void test_p6i_top16() {
    std::printf("\n== P6i: qw4_head_q4_top16_stage1_c{1,2,4} vs qw4_head_q4_gemv + qw4_logits_top16_stage1 (0-bit) ==\n");
    p6i_top16_config(5, 512, {1, 4, 7}, false);          // V < 16: padding ids
    p6i_top16_config(17, 512, {1, 7}, false);
    p6i_top16_config(1025, 1024, {1, 2, 3, 4, 5, 6, 7}, false);
    p6i_top16_config(4099, 512, {1, 2, 3, 4, 5, 6, 7}, false);
    p6i_top16_config(20011, 2048, {1, 2, 3, 4, 5, 6, 7}, false);
    p6i_top16_config(100003, 1024, {1, 4, 7}, false);
    p6i_top16_config(248320, 2048, {1, 4, 7}, true);
}

// ---------------------------------------------------------------------------------------------------------
// 9.3 Q2-g64 draft head
// ---------------------------------------------------------------------------------------------------------
struct P6iQ2Host {
    std::vector<uint8_t> q;
    std::vector<uint16_t> s;
};

inline uint32_t p6i_q2_code(float w, float sf) { return (w < -sf) ? 0u : ((w < 0.0f) ? 1u : ((w < sf) ? 2u : 3u)); }

P6iQ2Host p6i_q2_quant_bf16(const std::vector<uint16_t>& w, uint32_t V, uint32_t D) {
    const size_t ng = size_t(V) * (D / 64u);
    P6iQ2Host h;
    h.q.assign(size_t(V) * D / 4u, 0);
    h.s.assign(ng, 0);
    for (size_t g = 0; g < ng; ++g) {
        uint32_t amax = 0;
        bool bad = false;
        for (size_t e = 0; e < 64; ++e) {
            const uint32_t a = w[g * 64 + e] & 0x7FFFu;
            bad = bad || a >= 0x7F80u;
            amax = std::max(amax, a);
        }
        const uint16_t sh = p6i_f2h(bf2f(uint16_t(amax)) / 1.5f);
        const float sf = p6i_h2f(sh);
        const bool ok = !bad && amax != 0 && std::isfinite(sf) && sf > 0.0f;
        h.s[g] = ok ? sh : uint16_t(0);
        for (size_t e = 0; e < 64; ++e) {
            const uint32_t code = ok ? p6i_q2_code(bf2f(w[g * 64 + e]), sf) : 2u;
            h.q[(g * 64 + e) / 4] = uint8_t(h.q[(g * 64 + e) / 4] | (code << (2u * (e % 4))));
        }
    }
    return h;
}

P6iQ2Host p6i_q2_quant_dq(const std::vector<int8_t>& q8, const std::vector<uint16_t>& s, uint32_t V, uint32_t D,
                          uint32_t G, bool bf16) {
    const size_t groups = D / 64u, ng = size_t(V) * groups;
    P6iQ2Host h;
    h.q.assign(size_t(V) * D / 4u, 0);
    h.s.assign(ng, 0);
    for (size_t g = 0; g < ng; ++g) {
        const size_t n = g / groups, gi = g % groups;
        const uint16_t sraw = s[n * (D / G) + (gi * 64) / G];
        const float scale = bf16 ? bf2f(sraw) : p6i_h2f(sraw);
        uint32_t amax_q = 0;
        for (size_t e = 0; e < 64; ++e) amax_q = std::max<uint32_t>(amax_q, uint32_t(std::abs(int(q8[g * 64 + e]))));
        const float amax = float(amax_q) * std::fabs(scale);
        const uint16_t sh = p6i_f2h(amax / 1.5f);
        const float sf = p6i_h2f(sh);
        const bool ok = std::isfinite(scale) && amax_q != 0 && std::isfinite(sf) && sf > 0.0f;
        h.s[g] = ok ? sh : uint16_t(0);
        for (size_t e = 0; e < 64; ++e) {
            const uint32_t code = ok ? p6i_q2_code(float(int(q8[g * 64 + e])) * scale, sf) : 2u;
            h.q[(g * 64 + e) / 4] = uint8_t(h.q[(g * 64 + e) / 4] | (code << (2u * (e % 4))));
        }
    }
    return h;
}

Status p6i_gpu_q2_bf16(const Buf& w, const Buf& q2, const Buf& sc, uint32_t V, uint32_t D) {
    MetalPipeline pl;
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_quantize_q2_bf16", &pl));
    const uint64_t groups = uint64_t(V) * (D / 64u);
    const P6iHeadQ2Params p{V, D, D / 64u, 0};
    return run_frame([&](MetalCommandStream& s) {
        p6i_dispatch<3>(s, pl, uint32_t((groups + 255u) / 256u), 1, 256, {w.view(), q2.view(), sc.view()}, p);
        return Status::Ok();
    });
}

Status p6i_gpu_q2_dq(const Buf& wq, const Buf& ws, const Buf& q2, const Buf& sc, uint32_t V, uint32_t D, uint32_t G,
                     bool bf16) {
    MetalPipeline pl;
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_quantize_q2_dq_i8", &pl));
    const uint64_t groups = uint64_t(V) * (D / 64u);
    const P6iHeadQ2DqParams p{V, D, D / 64u, G, bf16 ? 1u : 0u, 0u, 0u, 0u};
    return run_frame([&](MetalCommandStream& s) {
        p6i_dispatch<4>(s, pl, uint32_t((groups + 255u) / 256u), 1, 256, {wq.view(), ws.view(), q2.view(), sc.view()}, p);
        return Status::Ok();
    });
}

bool p6i_same_q2(const char* what, const P6iQ2Host& h, const Buf& q2, const Buf& sc) {
    size_t qm = 0, sm = 0;
    const uint8_t* qp = q2.as<uint8_t>();
    const uint16_t* sp = sc.as<uint16_t>();
    for (size_t i = 0; i < h.q.size(); ++i) qm += qp[i] != h.q[i];
    for (size_t i = 0; i < h.s.size(); ++i) sm += sp[i] != h.s[i];
    return report(qm == 0 && sm == 0, "%s: GPU == CPU quantizer (code bytes %zu / %zu differ, scales %zu / %zu differ)",
                  what, qm, h.q.size(), sm, h.s.size());
}

// FP64 logits of the dequantized Q2 head; returns ||x|| * max_n ||w_n|| (error-scale bound).
double p6i_q2_logits(const P6iQ2Host& h, const std::vector<uint16_t>& xbf, uint32_t V, uint32_t D, std::vector<double>& z) {
    const size_t groups = D / 64u;
    z.assign(V, 0.0);
    double xn = 0;
    std::vector<double> x(D);
    for (uint32_t k = 0; k < D; ++k) { x[k] = bf2f(xbf[k]); xn += x[k] * x[k]; }
    double wmax = 0;
    for (uint32_t n = 0; n < V; ++n) {
        double acc = 0, wn = 0;
        for (size_t g = 0; g < groups; ++g) {
            const double sf = p6i_h2f(h.s[size_t(n) * groups + g]);
            double d = 0;
            for (size_t e = 0; e < 64; ++e) {
                const size_t i = (size_t(n) * groups + g) * 64 + e;
                const double v = double((h.q[i / 4] >> (2u * (i % 4))) & 3u) - 1.5;
                d += v * x[g * 64 + e];
                wn += (v * sf) * (v * sf);
            }
            acc += sf * d;
        }
        z[n] = acc;
        wmax = std::max(wmax, std::sqrt(wn));
    }
    return std::sqrt(xn) * wmax;
}

// GPU pick must be a (numerical) maximiser; with a decisive margin it must be exactly the lowest-id maximiser.
bool p6i_check_argmax(const char* what, const std::vector<double>& z, int got_id, float got_val, double tol) {
    double zmax = -INFINITY, z2 = -INFINITY;
    int imax = -1;
    for (size_t n = 0; n < z.size(); ++n) {
        if (z[n] > zmax) { z2 = zmax; zmax = z[n]; imax = int(n); }
        else if (z[n] > z2) { z2 = z[n]; }
    }
    const bool in_range = got_id >= 0 && size_t(got_id) < z.size();
    const bool near = in_range && std::fabs(z[size_t(got_id)] - zmax) <= tol;
    const bool decisive = zmax - z2 > 4.0 * tol;
    const bool exact = !decisive || got_id == imax;
    const bool val_ok = in_range && std::isfinite(got_val) && std::fabs(double(got_val) - z[size_t(got_id)]) <= tol;
    return report(near && exact && val_ok, "%s: id %d (oracle %d, %s) val %.6f (oracle %.6f) tol %.2e", what, got_id, imax,
                  decisive ? "decisive" : "near-tie", double(got_val), in_range ? z[size_t(got_id)] : NAN, tol);
}

Status p6i_q2_argmax_gpu(const Buf& x, const Buf& q2, const Buf& sc, uint32_t V, uint32_t D, int* id, float* val) {
    MetalPipeline p1, p2;
    const char* nm = D == 512 ? "qw4_head_q2_argmax_stage1_c1" : (D == 1024 ? "qw4_head_q2_argmax_stage1_c2" : "qw4_head_q2_argmax_stage1_c4");
    TRY_ST(g_gpu->dev->get_pipeline(nm, &p1));
    TRY_ST(g_gpu->dev->get_pipeline("qw4_head_q4_argmax_stage2", &p2));
    const uint32_t nb = (V + 63u) / 64u;
    Buf bv = make_buf(size_t(nb) * 4u), bi = make_buf(size_t(nb) * 4u), oid = make_buf(4), oval = make_buf(4);
    const P6iHeadQ2Params p{V, D, D / 64u, nb};
    TRY_ST(run_frame([&](MetalCommandStream& s) {
        p6i_dispatch<5>(s, p1, nb, 1, 256, {x.view(), q2.view(), sc.view(), bv.view(), bi.view()}, p);
        bar(s);
        p6i_dispatch<4>(s, p2, 1, 1, 1024, {bv.view(), bi.view(), oid.view(), oval.view()}, p);
        return Status::Ok();
    }));
    *id = oid.as<int32_t>()[0];
    *val = oval.as<float>()[0];
    return Status::Ok();
}

// Quantizers (bf16 + dq_i8, both scale formats / DynamoQ groups) vs the CPU quantizer, incl. edge groups.
void p6i_q2_quantizer_tests() {
    // ---- BF16 ----
    {
        const uint32_t V = 3001, D = 512, groups = D / 64;
        P6iRng rng(0x51F0A7ULL);
        std::vector<uint16_t> w(size_t(V) * D);
        for (auto& v : w) v = f2bf(0.03f * rng.normal());
        auto set_group = [&](uint32_t n, uint32_t g, auto&& fn) {
            for (uint32_t e = 0; e < 64; ++e) w[(size_t(n) * groups + g) * 64 + e] = fn(e);
        };
        set_group(0, 0, [](uint32_t) { return uint16_t(0); });                                   // all zero (amax == 0)
        set_group(0, 1, [](uint32_t e) { return e == 7 ? uint16_t(0x7FC0u) : f2bf(0.02f); });      // NaN
        set_group(0, 2, [](uint32_t e) { return e == 9 ? uint16_t(0x7F80u) : f2bf(-0.02f); });     // +Inf
        set_group(0, 3, [](uint32_t e) { return e == 0 ? uint16_t(0xFF80u) : f2bf(0.5f); });       // -Inf
        set_group(0, 4, [](uint32_t e) { return e == 1 ? f2bf(1e-30f) : uint16_t(0); });           // scale underflows to 0
        set_group(0, 5, [](uint32_t e) { return e == 2 ? f2bf(1e5f) : f2bf(1.0f); });              // scale overflows half
        set_group(0, 6, [](uint32_t e) { return e == 2 ? f2bf(3e38f) : f2bf(1.0f); });             // overflows half
        // amax = 1.5 -> scale exactly 1.0: boundary values -1 / -0 / +0 / just below +1 / +1 / 1.5 / -1.5.
        set_group(0, 7, [](uint32_t e) {
            const uint16_t v[8] = {f2bf(1.5f), f2bf(-1.5f), f2bf(1.0f), f2bf(-1.0f), uint16_t(0x8000u), uint16_t(0),
                                   uint16_t(0x3F7Fu), uint16_t(0xBF7Fu)};
            return v[e % 8];
        });
        set_group(1, 0, [](uint32_t e) { return e % 2 ? f2bf(-0.01f) : f2bf(0.01f); });
        Buf wb = make_buf_from(w), q2 = make_buf(size_t(V) * D / 4u), sc = make_buf(size_t(V) * groups * 2u);
        fill_sentinel(q2); fill_sentinel(sc);
        REQUIRE_OK(p6i_gpu_q2_bf16(wb, q2, sc, V, D));
        const P6iQ2Host cpu = p6i_q2_quant_bf16(w, V, D);
        p6i_same_q2("qw4_head_quantize_q2_bf16 V=3001 D=512 (zero / NaN / Inf / underflow / overflow / boundary groups)",
                    cpu, q2, sc);
        report(cpu.s[0] == 0 && cpu.s[1] == 0 && cpu.s[2] == 0 && cpu.s[3] == 0 && cpu.s[4] == 0 && cpu.s[5] == 0 &&
                   cpu.s[6] == 0 && cpu.s[7] == 0x3C00u,
               "Q2 edge groups: non-finite / zero / half-overflow groups -> scale 0; amax 1.5 -> scale 1.0 (CPU oracle sanity)");
        const uint8_t* qp = q2.as<uint8_t>();
        // group 7 of row 0: elements 0..7 = {1.5, -1.5, 1.0, -1.0, -0, +0, 0.996, -0.996} -> codes {3, 0, 3, 1, 2, 2, 2, 1}
        const uint32_t exp_codes[8] = {3, 0, 3, 1, 2, 2, 2, 1};
        bool ok = true;
        for (uint32_t e = 0; e < 8; ++e) ok = ok && ((qp[(7u * 64u + e) / 4u] >> (2u * (e % 4u))) & 3u) == exp_codes[e];
        report(ok, "Q2 code boundaries: -s -> 1, -0 / +0 -> 2, +s -> 3, |w| < s keeps the inner codes");
    }
    // ---- DQ INT8 ----
    for (uint32_t G : {64u, 128u}) {
        for (bool bf16 : {false, true}) {
            const uint32_t V = 600, D = 512, KG = D / G;
            P6iRng rng(0xD0A1ULL + G + (bf16 ? 7 : 0));
            std::vector<int8_t> q8(size_t(V) * D);
            std::vector<uint16_t> s(size_t(V) * KG);
            for (auto& v : q8) v = int8_t(int(rng.next() % 256u) - 128);
            for (auto& v : s) { const float f = (rng.sym() >= 0 ? 1.0f : -1.0f) * (0.001f + 0.02f * rng.uni()); v = bf16 ? f2bf(f) : p6i_f2h(f); }
            for (uint32_t k = 0; k < 64; ++k) q8[k] = 0;                                  // zero group
            s[size_t(1) * KG] = bf16 ? uint16_t(0x7FC0u) : uint16_t(0x7E00u);              // NaN scale row 1 group
            s[size_t(2) * KG] = bf16 ? uint16_t(0x7F80u) : uint16_t(0x7C00u);              // +Inf scale
            s[size_t(3) * KG] = 0;                                                         // zero scale
            s[size_t(4) * KG] = bf16 ? uint16_t(0x0040u) : uint16_t(0x0200u);              // subnormal scale
            s[size_t(5) * KG] = bf16 ? f2bf(30000.0f) : uint16_t(0x7BFFu);                 // scale * 128 overflows half
            for (uint32_t k = 0; k < 64; ++k) q8[size_t(6) * D + k] = int8_t(k % 3 == 0 ? -128 : 127);
            Buf wq = make_buf_from(q8), ws = make_buf_from(s), q2 = make_buf(size_t(V) * D / 4u),
                sc = make_buf(size_t(V) * (D / 64u) * 2u);
            fill_sentinel(q2); fill_sentinel(sc);
            REQUIRE_OK(p6i_gpu_q2_dq(wq, ws, q2, sc, V, D, G, bf16));
            const P6iQ2Host cpu = p6i_q2_quant_dq(q8, s, V, D, G, bf16);
            char nm[128];
            std::snprintf(nm, sizeof nm, "qw4_head_quantize_q2_dq_i8 V=%u D=%u G=%u %s (NaN/Inf/zero/subnormal scales)", V, D, G,
                          bf16 ? "bf16" : "fp16");
            p6i_same_q2(nm, cpu, q2, sc);
        }
    }
}

// One argmax configuration: GPU-quantized Q2 head, c1 / c2 / c4 by D, vs FP64 oracle over the dequantized codes.
void p6i_q2_argmax_config(uint32_t V, uint32_t D) {
    const uint32_t groups = D / 64;
    P6iRng rng(0xA11CE5ULL ^ (uint64_t(V) << 8) ^ D);
    std::vector<uint16_t> w(size_t(V) * D);
    for (auto& v : w) v = f2bf(0.05f * rng.normal());
    auto plant = [&](uint32_t n, uint16_t v) { for (uint32_t k = 0; k < D; ++k) w[size_t(n) * D + k] = v; };
    // Non-finite weight groups (the quantizer zeroes them): NaN in row 10, +Inf in row 11, -Inf in row V - 1.
    w[size_t(10) * D + 70] = 0x7FC0u;
    w[size_t(11) * D + 3] = 0x7F80u;
    w[size_t(V - 1) * D + 5] = 0xFF80u;
    plant(12, 0); // an all-zero row (amax == 0)
    Buf wb = make_buf_from(w), q2 = make_buf(size_t(V) * D / 4u), sc = make_buf(size_t(V) * groups * 2u);
    char what[160];
    auto requant = [&]() -> P6iQ2Host {
        wb = make_buf_from(w);
        const Status st = p6i_gpu_q2_bf16(wb, q2, sc, V, D);
        report(st.ok(), "p6i q2 V=%u D=%u: quantize ran", V, D);
        const P6iQ2Host cpu = p6i_q2_quant_bf16(w, V, D);
        std::snprintf(what, sizeof what, "Q2 quantize V=%u D=%u", V, D);
        p6i_same_q2(what, cpu, q2, sc);
        return cpu;
    };
    P6iQ2Host cpu = requant();
    // Random activations (normal-ish BF16): several trials.
    for (int trial = 0; trial < 6; ++trial) {
        std::vector<uint16_t> x(D);
        for (auto& v : x) v = f2bf(rng.normal());
        Buf xb = make_buf_from(x);
        std::vector<double> z;
        const double mag = p6i_q2_logits(cpu, x, V, D, z);
        int id = -1; float val = NAN;
        if (!p6i_q2_argmax_gpu(xb, q2, sc, V, D, &id, &val).ok()) { report(false, "q2 argmax run"); return; }
        std::snprintf(what, sizeof what, "q2_argmax_c%u V=%u D=%u trial %d (random x)", D / 512u, V, D, trial);
        p6i_check_argmax(what, z, id, val, double(D) * 6e-8 * mag);
    }
    // Exact ties across 64-row blocks and threadgroups: identical planted rows, positive x.
    const uint32_t tie_a[3] = {63u, 64u, V - 1u};
    const uint32_t tie_b[3] = {200u < V ? 200u : 100u, 64u, V - 1u};
    for (int variant = 0; variant < 2; ++variant) {
        const uint32_t* ids = variant == 0 ? tie_a : tie_b;
        for (uint32_t i = 0; i < 3; ++i) plant(ids[i], 0x3F00u); // 0.5
        cpu = requant();
        std::vector<uint16_t> x(D);
        for (auto& v : x) v = f2bf(0.2f + 0.8f * rng.uni());
        Buf xb = make_buf_from(x);
        int id = -1; float val = NAN;
        if (!p6i_q2_argmax_gpu(xb, q2, sc, V, D, &id, &val).ok()) { report(false, "q2 argmax run"); return; }
        const int expect = int(*std::min_element(ids, ids + 3));
        report(id == expect, "q2_argmax_c%u V=%u D=%u planted equal rows {%u, %u, %u} -> lowest id %d (got %d)", D / 512u, V, D,
               ids[0], ids[1], ids[2], expect, id);
        std::vector<double> z;
        const double mag = p6i_q2_logits(cpu, x, V, D, z);
        std::snprintf(what, sizeof what, "q2_argmax_c%u V=%u D=%u planted ties oracle", D / 512u, V, D);
        p6i_check_argmax(what, z, id, val, double(D) * 6e-8 * mag);
        for (uint32_t i = 0; i < 3; ++i) { for (uint32_t k = 0; k < D; ++k) w[size_t(ids[i]) * D + k] = f2bf(0.05f * rng.normal()); }
    }
    // NaN activations: Q2 follows exactly the Q4 draft head's (NaN loses, then lowest id) convention.
    {
        cpu = requant();
        std::vector<uint16_t> x(D);
        for (auto& v : x) v = f2bf(rng.normal());
        x[D / 2] = 0x7FC0u;
        Buf xb = make_buf_from(x);
        int id2 = -1; float val2 = 0;
        const bool ran = p6i_q2_argmax_gpu(xb, q2, sc, V, D, &id2, &val2).ok();
        Buf q4 = make_buf(head_q4_bytes(V, D)), s4 = make_buf(head_q4_scale_bytes(V, D));
        Buf bv = make_buf(size_t(head_q4_blocks(V)) * 4u), bi = make_buf(size_t(head_q4_blocks(V)) * 4u), oid = make_buf(4), oval = make_buf(4);
        const Status st = run_frame([&](MetalCommandStream& s) {
            HeadQ4QuantArgs qa{};
            qa.w = wb.view(); qa.q4 = q4.view(); qa.scales = s4.view(); qa.vocab = V; qa.d = D;
            TRY_ST(K().head_quantize_q4_g64(s, qa));
            bar(s);
            HeadQ4ArgmaxArgs aa{};
            aa.x = xb.view(); aa.q4 = q4.view(); aa.scales = s4.view(); aa.blk_val = bv.view(); aa.blk_id = bi.view();
            aa.out_id = oid.view(); aa.out_val = oval.view(); aa.vocab = V; aa.d = D;
            return K().head_q4_argmax(s, aa);
        });
        report(ran && st.ok() && id2 == oid.as<int32_t>()[0] && std::isnan(val2) && std::isnan(oval.as<float>()[0]),
               "q2_argmax_c%u V=%u D=%u NaN activation: id %d / NaN val == Q4 draft head (id %d)", D / 512u, V, D, id2,
               oid.as<int32_t>()[0]);
    }
}

// Fraction of trials where the Q2 head's argmax equals the argmax of the EXACT (unquantized) head, on peaky logits.
double p6i_q2_agreement(bool dq, uint32_t V, uint32_t D, int trials, const char* label) {
    P6iRng rng(dq ? 0xD00D5ULL : 0xBF16ULL);
    std::vector<float> wex(size_t(V) * D);
    Buf q2 = make_buf(size_t(V) * D / 4u), sc = make_buf(size_t(V) * (D / 64u) * 2u);
    if (!dq) {
        std::vector<uint16_t> w(size_t(V) * D);
        for (size_t i = 0; i < w.size(); ++i) { w[i] = f2bf(0.05f * rng.normal()); wex[i] = bf2f(w[i]); }
        Buf wb = make_buf_from(w);
        if (!p6i_gpu_q2_bf16(wb, q2, sc, V, D).ok()) return -1.0;
    } else {
        const uint32_t G = 128;
        std::vector<int8_t> q8(size_t(V) * D);
        std::vector<uint16_t> s(size_t(V) * (D / G));
        for (auto& v : q8) v = int8_t(int(rng.next() % 255u) - 127);
        for (auto& v : s) v = p6i_f2h(0.002f + 0.004f * rng.uni());
        for (size_t i = 0; i < q8.size(); ++i) wex[i] = float(q8[i]) * p6i_h2f(s[(i / D) * (D / G) + (i % D) / G]);
        Buf wq = make_buf_from(q8), ws = make_buf_from(s);
        if (!p6i_gpu_q2_dq(wq, ws, q2, sc, V, D, G, false).ok()) return -1.0;
    }
    double ss = 0;
    for (float v : wex) ss += double(v) * v;
    const double sigma = std::sqrt(ss / double(wex.size()));
    int agree = 0;
    for (int t = 0; t < trials; ++t) {
        const uint32_t tgt = uint32_t(rng.next() % V);
        std::vector<uint16_t> x(D);
        std::vector<double> xd(D);
        for (uint32_t k = 0; k < D; ++k) {
            x[k] = f2bf(rng.normal() + 0.3f * wex[size_t(tgt) * D + k] / float(sigma));
            xd[k] = bf2f(x[k]);
        }
        int exact = 0;
        double best = -INFINITY;
        for (uint32_t n = 0; n < V; ++n) {
            double a = 0;
            for (uint32_t k = 0; k < D; ++k) a += double(wex[size_t(n) * D + k]) * xd[k];
            if (a > best) { best = a; exact = int(n); }
        }
        Buf xb = make_buf_from(x);
        int id = -1; float val = 0;
        if (!p6i_q2_argmax_gpu(xb, q2, sc, V, D, &id, &val).ok()) return -1.0;
        agree += id == exact;
    }
    const double rate = double(agree) / double(trials);
    info("Q2-g64 %s top-1 agreement vs exact %s head (peaky logits, V=%u D=%u): %d / %d = %.1f%%", label, dq ? "DQ-INT8" : "BF16", V,
         D, agree, trials, 100.0 * rate);
    return rate;
}

void test_p6i_q2() {
    std::printf("\n== P6i: Q2-g64 MTP draft head (quantizers, argmax c1/c2/c4, agreement, ABBA vs Q4-g64) ==\n");
    p6i_q2_quantizer_tests();
    p6i_q2_argmax_config(4099, 512);
    p6i_q2_argmax_config(3333, 1024);
    p6i_q2_argmax_config(20011, 2048);
    p6i_q2_argmax_config(100003, 1024); // n_blocks = 1563 > 1024: stage 2 strided loop
    // All-zero row beating all-negative rows: val exactly +0.
    {
        const uint32_t V = 70, D = 512;
        P6iRng rng(0x2E10ULL);
        std::vector<uint16_t> w(size_t(V) * D), x(D);
        for (auto& v : w) v = f2bf(-(0.01f + 0.05f * rng.uni()));
        for (uint32_t k = 0; k < D; ++k) { w[size_t(33) * D + k] = 0; x[k] = f2bf(0.1f + rng.uni()); }
        Buf wb = make_buf_from(w), xb = make_buf_from(x), q2 = make_buf(size_t(V) * D / 4u), sc = make_buf(size_t(V) * (D / 64u) * 2u);
        int id = -1; float val = NAN;
        const bool ran = p6i_gpu_q2_bf16(wb, q2, sc, V, D).ok() && p6i_q2_argmax_gpu(xb, q2, sc, V, D, &id, &val).ok();
        report(ran && id == 33 && as_u32(val) == 0u, "q2_argmax zero row (amax == 0 -> scale 0) wins over negative rows: id %d val bits 0x%08X", id, as_u32(val));
    }
    // Top-1 agreement on peaky vectors vs the exact weights.
    const double r_bf = p6i_q2_agreement(false, 20011, 512, 64, "bf16-quantized");
    report(r_bf >= 0.60, "Q2 (BF16 source) top-1 agreement %.1f%% >= 60%%", 100.0 * r_bf);
    const double r_dq = p6i_q2_agreement(true, 20011, 512, 64, "dq_i8-quantized");
    report(r_dq >= 0.60, "Q2 (DQ-INT8 source) top-1 agreement %.1f%% >= 60%%", 100.0 * r_dq);

    // Paired ABBA: Q2-g64 c4 + stage2 (A) vs Q4-g64 c4 + stage2 (B) at the real lm_head geometry.
    {
        const uint32_t V = 248320, D = 2048, nb = (V + 63u) / 64u;
        MetalPipeline p2s, p4s, ps2;
        if (!p6i_pipeline("qw4_head_q2_argmax_stage1_c4", &p2s) || !p6i_pipeline("qw4_head_q4_argmax_stage1_c4", &p4s) ||
            !p6i_pipeline("qw4_head_q4_argmax_stage2", &ps2)) return;
        P6iRng rng(0xABBA5EEDULL);
        Buf q2 = make_buf(size_t(V) * D / 4u), s2 = make_buf(size_t(V) * (D / 64u) * 2u);
        Buf q4 = make_buf(head_q4_bytes(V, D)), s4 = make_buf(head_q4_scale_bytes(V, D));
        for (size_t i = 0; i < size_t(V) * D / 4u; ++i) q2.as<uint8_t>()[i] = uint8_t(rng.next());
        for (size_t i = 0; i < size_t(V) * D / 2u; ++i) q4.as<uint8_t>()[i] = uint8_t(rng.next());
        for (size_t i = 0; i < size_t(V) * (D / 64u); ++i) { s2.as<uint16_t>()[i] = p6i_f2h(0.002f + 0.03f * rng.uni()); s4.as<uint16_t>()[i] = p6i_f2h(0.002f + 0.03f * rng.uni()); }
        Buf x = make_buf_from(rand_bf16(D, -1.0f, 1.0f));
        Buf bv = make_buf(size_t(nb) * 4u), bi = make_buf(size_t(nb) * 4u), oid = make_buf(4), oval = make_buf(4);
        const P6iHeadQ2Params p{V, D, D / 64u, nb};
        auto a = [&](MetalCommandStream& s) {
            p6i_dispatch<5>(s, p2s, nb, 1, 256, {x.view(), q2.view(), s2.view(), bv.view(), bi.view()}, p);
            bar(s);
            p6i_dispatch<4>(s, ps2, 1, 1, 1024, {bv.view(), bi.view(), oid.view(), oval.view()}, p);
            return Status::Ok();
        };
        auto b = [&](MetalCommandStream& s) {
            p6i_dispatch<5>(s, p4s, nb, 1, 256, {x.view(), q4.view(), s4.view(), bv.view(), bi.view()}, p);
            bar(s);
            p6i_dispatch<4>(s, ps2, 1, 1, 1024, {bv.view(), bi.view(), oid.view(), oval.view()}, p);
            return Status::Ok();
        };
        std::printf("\n  -- paired ABBA (A = qw4_head_q2_argmax_stage1_c4 + stage2, B = qw4_head_q4_argmax_stage1_c4 + stage2), "
                    "V=%u D=%u, cycle 0 dropped, ratio B / A --\n", V, D);
        const AbbaResult r = abba(a, b, 12, 8);
        print_abba("q2 vs q4 draft head argmax V=248320 D=2048", "q2", "q4", r);
        report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "bench q2 vs q4 argmax ran");
    }
}

void test_p6l_qsa_bq32() {
    std::printf("\n== Phase L2: qw4_attn_prefill_nax_sparse_bq32 (union sparse BQ=32, ragged, disjoint/empty-mask, 64-grid, micro-ABBA) ==\n");
    const uint32_t H = 16, Hk = 2, Dh = 256, HD = H * Dh;
    // 1. Ragged shapes at pos0=2048 (mixed dense+sparse) and pos0=8192 (sparse-only + disjoint random sel -> empty union tiles).
    for (uint32_t pos0 : {2048u, 8192u}) {
        for (uint32_t R : {17u, 32u, 64u, 128u, 256u}) {
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            const uint32_t qgs = H * 2 * Dh;
            auto qg = make_qg(f, R);
            Buf bqg = make_buf_from(qg), out_bq32 = make_buf(size_t(R) * HD * 2), out_leg = make_buf(size_t(R) * HD * 2);
            fill_sentinel(out_bq32); fill_sentinel(out_leg);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            if (pos0 == 8192u && R == 64u) {
                // Deliberately disjoint small sparse selections across rows to test empty-mask union tiles.
                sel = make_buf(size_t(R) * kQsaBudgetGroups * 4);
                cnt = make_buf(size_t(R) * 4);
                visible.assign(R, {});
                std::mt19937 rng(0x6C2A3200u + R);
                for (uint32_t r = 0; r < R; ++r) {
                    const uint32_t t = pos0 + r, cg = (t + 1) / 4;
                    int* sr = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
                    uint32_t scnt = 0;
                    // Every 4th row selects 0 groups (empty Phase A!), other rows pick 3 sorted groups from disjoint ranges.
                    if ((r & 3u) != 0u) {
                        uint32_t base = (r * 17u) % (cg - 16u);
                        sr[0] = int(base); sr[1] = int(base + 3u); sr[2] = int(base + 9u);
                        scnt = 3u;
                        for (uint32_t i = 0; i < scnt; ++i)
                            for (uint32_t u = 0; u < 4u; ++u) visible[r].push_back(uint32_t(sr[i]) * 4u + u);
                    }
                    cnt.as<uint32_t>()[r] = scnt;
                    for (uint32_t p = cg * 4u; p <= t; ++p) visible[r].push_back(p);
                }
            } else {
                if (!make_selection(pos0, R, sel, cnt, visible)) return;
            }
            const Qwen4NaxOpts prev = N().opts();
            Qwen4NaxOpts on = prev; on.p6l_qsa_bq32 = true; on.p6l_qsa_bq2g8 = false;
            Qwen4NaxOpts off = prev; off.p6l_qsa_bq32 = false; off.p6l_qsa_bq2g8 = false;
            N().set_opts(on);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnArgs a = attn_args(f, bqg, out_bq32, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return N().attention(s, a);
            }));
            N().set_opts(off);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                AttnArgs a = attn_args(f, bqg, out_leg, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return N().attention(s, a);
            }));
            N().set_opts(prev);
            char nm[160];
            std::snprintf(nm, sizeof nm, "QSA BQ32 pos0=%u R=%u vs legacy AttnSparse (sentinels %zu)",
                          pos0, R, count_sentinel_u16(out_bq32.as<uint16_t>(), size_t(R) * HD));
            check_tol(nm, bf16_to_d(out_bq32.as<uint16_t>(), size_t(R) * HD),
                      bf16_to_d(out_leg.as<uint16_t>(), size_t(R) * HD), Tol{1.5e-2, 6e-3});
            if (R <= 64u) {
                std::vector<double> ref;
                for (uint32_t r = 0; r < R; ++r)
                    for (uint32_t h = 0; h < H; ++h)
                        attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * Dh, visible[r], h, ref);
                std::snprintf(nm, sizeof nm, "QSA BQ32 pos0=%u R=%u vs FP64 oracle", pos0, R);
                check_tol(nm, bf16_to_d(out_bq32.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
            }
        }
    }
    // 2. 64-grid chunked parity across dense->sparse transition: [2048,2176) cold == [2048,2112) + [2112,2176).
    {
        const uint32_t pos0 = 2048, R = 128;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = H * 2 * Dh;
        auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), o_cold = make_buf(size_t(R) * HD * 2), o_chunk = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        const Qwen4NaxOpts prev = N().opts();
        Qwen4NaxOpts on = prev; on.p6l_qsa_bq32 = true; on.p6l_qsa_bq2g8 = false;
        N().set_opts(on);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, o_cold, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return N().attention(s, a);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t c = 0; c < 2u; ++c) {
                const uint32_t r0 = c * 64u;
                AttnArgs a = attn_args(f, bqg, o_chunk, pos0 + r0, 64u, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                a.out = o_chunk.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(N().attention(s, a));
            }
            return Status::Ok();
        }));
        N().set_opts(prev);
        report(same_bytes(o_cold.as<uint16_t>(), o_chunk.as<uint16_t>(), size_t(R) * HD * 2u),
               "QSA BQ32 64-grid parity: cold [2048,2176) == [2048,2112)+[2112,2176) (0-bit diff)");
    }
    // 3. Micro-ABBA: AttnSparseBq32 (A) vs legacy AttnSparse (B) at rows=256, pos0=2048 & 8192.
    for (uint32_t pos0 : {2048u, 8192u}) {
        const uint32_t R = 256u;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), o1 = make_buf(size_t(R) * HD * 2), o2 = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        const Qwen4NaxOpts prev = N().opts();
        Qwen4NaxOpts on = prev; on.p6l_qsa_bq32 = true; on.p6l_qsa_bq2g8 = false;
        Qwen4NaxOpts off = prev; off.p6l_qsa_bq32 = false; off.p6l_qsa_bq2g8 = false;
        auto mk = [&](const Buf& o) {
            AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return a;
        };
        auto run_a = [&](MetalCommandStream& s) { N().set_opts(on); return N().attention(s, mk(o1)); };
        auto run_b = [&](MetalCommandStream& s) { N().set_opts(off); return N().attention(s, mk(o2)); };
        const AbbaResult r = abba(run_a, run_b, 6, 3);
        N().set_opts(prev);
        std::printf("  [ABBA] QSA sparse pos0=%u R=%u (H=%u, Hk=%u): bq32=%.1f us vs legacy=%.1f us -> %.2fx (%.2f..%.2fx)\n",
                    pos0, R, H, Hk, r.a_us, r.b_us, r.speedup, r.r_min, r.r_max);
        report(std::isfinite(r.a_us) && r.a_us > 0, "QSA BQ32 ABBA pos0=%u ran", pos0);
    }
}

void test_p6l_qsa_bq2g8() {
    std::printf("\n== Phase L2: qw4_attn_prefill_nax_sparse_bq2g8 (BQ=2 x G<=8, 128T, ragged, empty-mask, 64-grid, micro-ABBA) ==\n");
    const Qwen4NaxOpts prev = N().opts();
    Qwen4NaxOpts on_bq2 = prev; on_bq2.p6l_qsa_bq2g8 = true; on_bq2.p6l_qsa_bq32 = false; on_bq2.p6l_qsa_force_bq32 = false;
    Qwen4NaxOpts on_bq32 = prev; on_bq32.p6l_qsa_bq2g8 = false; on_bq32.p6l_qsa_bq32 = true;
    Qwen4NaxOpts off_leg = prev; off_leg.p6l_qsa_bq2g8 = false; off_leg.p6l_qsa_bq32 = false;

    struct Case {
        uint32_t pos0, R, H;
        bool     disjoint;
    };
    std::vector<Case> cases;
    for (uint32_t pos0 : {2048u, 8192u}) {
        for (uint32_t R : {1u, 17u, 32u, 64u, 128u, 256u}) {
            cases.push_back({pos0, R, 16u, (pos0 == 8192u && R == 64u)});
        }
    }
    cases.push_back({2051u, 1u, 16u, false});
    cases.push_back({8192u, 17u, 8u, false}); // G=4 (H=8, Hk=2)

    for (const Case& c : cases) {
        KvFixture f = make_kv(c.pos0 + c.R, 1);
        kv_host_write(f, c.pos0 + c.R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        f.H = c.H;
        const uint32_t HD = f.H * f.Dh, qgs = f.H * 2 * f.Dh;
        auto qg = make_qg(f, c.R);
        Buf bqg = make_buf_from(qg), out_bq2 = make_buf(size_t(c.R) * HD * 2), out_leg = make_buf(size_t(c.R) * HD * 2);
        fill_sentinel(out_bq2);
        fill_sentinel(out_leg);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (c.disjoint) {
            sel = make_buf(size_t(c.R) * kQsaBudgetGroups * 4);
            cnt = make_buf(size_t(c.R) * 4);
            visible.assign(c.R, {});
            for (uint32_t r = 0; r < c.R; ++r) {
                const uint32_t t = c.pos0 + r, cg = (t + 1) / 4;
                int* sr = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
                uint32_t scnt = 0;
                if ((r & 3u) != 0u) {
                    const uint32_t base = (r * 17u) % (cg - 16u);
                    sr[0] = int(base); sr[1] = int(base + 3u); sr[2] = int(base + 9u);
                    scnt = 3u;
                    for (uint32_t i = 0; i < scnt; ++i)
                        for (uint32_t u = 0; u < 4u; ++u) visible[r].push_back(uint32_t(sr[i]) * 4u + u);
                }
                cnt.as<uint32_t>()[r] = scnt;
                for (uint32_t p = cg * 4u; p <= t; ++p) visible[r].push_back(p);
            }
        } else {
            if (!make_selection(c.pos0, c.R, sel, cnt, visible)) return;
        }
        N().set_opts(on_bq2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, out_bq2, c.pos0, c.R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return N().attention(s, a);
        }));
        N().set_opts(off_leg);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, out_leg, c.pos0, c.R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return N().attention(s, a);
        }));
        N().set_opts(prev);
        char nm[160];
        std::snprintf(nm, sizeof nm, "QSA BQ2G8 H=%u pos0=%u R=%u vs legacy AttnSparse (sentinels %zu)",
                      c.H, c.pos0, c.R, count_sentinel_u16(out_bq2.as<uint16_t>(), size_t(c.R) * HD));
        check_tol(nm, bf16_to_d(out_bq2.as<uint16_t>(), size_t(c.R) * HD),
                  bf16_to_d(out_leg.as<uint16_t>(), size_t(c.R) * HD), Tol{1.5e-2, 6e-3});
        if (c.R <= 64u) {
            std::vector<double> ref;
            for (uint32_t r = 0; r < c.R; ++r)
                for (uint32_t h = 0; h < f.H; ++h)
                    attn_oracle(f, qg.data() + size_t(r) * qgs, 2 * f.Dh, visible[r], h, ref);
            std::snprintf(nm, sizeof nm, "QSA BQ2G8 H=%u pos0=%u R=%u vs FP64 oracle", c.H, c.pos0, c.R);
            check_tol(nm, bf16_to_d(out_bq2.as<uint16_t>(), ref.size()), ref, Tol{1.5e-2, 6e-3});
        }
    }

    // 64-grid chunked parity across dense->sparse transition: [2048,2176) cold == [2048,2112) + [2112,2176).
    {
        const uint32_t pos0 = 2048, R = 128;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * f.Dh, qgs = f.H * 2 * f.Dh;
        auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), o_cold = make_buf(size_t(R) * HD * 2), o_chunk = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        N().set_opts(on_bq2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, o_cold, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return N().attention(s, a);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            for (uint32_t c = 0; c < 2u; ++c) {
                const uint32_t r0 = c * 64u;
                AttnArgs a = attn_args(f, bqg, o_chunk, pos0 + r0, 64u, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(f.Dh) * 2u);
                a.out = o_chunk.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(N().attention(s, a));
            }
            return Status::Ok();
        }));
        N().set_opts(prev);
        report(same_bytes(o_cold.as<uint16_t>(), o_chunk.as<uint16_t>(), size_t(R) * HD * 2u),
               "QSA BQ2G8 64-grid parity: cold [2048,2176) == [2048,2112)+[2112,2176) (0-bit diff)");
    }

    // Micro-ABBA at pos0=2048 & 8192, R=256: bq2g8 vs legacy AND vs bq32.
    for (uint32_t pos0 : {2048u, 8192u}) {
        const uint32_t R = 256u;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * f.Dh;
        auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), o1 = make_buf(size_t(R) * HD * 2), o2 = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        auto mk = [&](const Buf& o) {
            AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return a;
        };
        auto run_bq2  = [&](MetalCommandStream& s) { N().set_opts(on_bq2); return N().attention(s, mk(o1)); };
        auto run_leg  = [&](MetalCommandStream& s) { N().set_opts(off_leg); return N().attention(s, mk(o2)); };
        auto run_bq32 = [&](MetalCommandStream& s) { N().set_opts(on_bq32); return N().attention(s, mk(o2)); };
        const AbbaResult rl = abba(run_bq2, run_leg, 6, 3);
        const AbbaResult r3 = abba(run_bq2, run_bq32, 6, 3);
        N().set_opts(prev);
        std::printf("  [ABBA] QSA bq2g8 vs legacy pos0=%u R=%u: bq2g8=%.1f us vs legacy=%.1f us -> %.2fx (%.2f..%.2fx)\n",
                    pos0, R, rl.a_us, rl.b_us, rl.speedup, rl.r_min, rl.r_max);
        std::printf("  [ABBA] QSA bq2g8 vs bq32   pos0=%u R=%u: bq2g8=%.1f us vs bq32=%.1f us -> %.2fx (%.2f..%.2fx)\n",
                    pos0, R, r3.a_us, r3.b_us, r3.speedup, r3.r_min, r3.r_max);
        report(std::isfinite(rl.a_us) && rl.a_us > 0 && std::isfinite(r3.b_us) && r3.b_us > 0,
               "QSA BQ2G8 ABBA pos0=%u ran", pos0);
    }
}

// =========================================================================================================
// P6M: qw4_attn_prefill_nax_sparse_bq4g8 (BQ = 4 x G <= 8, 256 threads) and qw4_gdn_prefill_nax_prep_p6m.
// Both kernels are resolved directly from qwen4.metallib and dispatched here (the production dispatcher in
// qwen4_nax_kernels.mm is not wired to them yet).
// =========================================================================================================
enum class P6mSparse { Bq4g8, Bq2g8, Bq32 };

const char* p6m_sparse_name(P6mSparse k) {
    switch (k) {
    case P6mSparse::Bq4g8: return "bq4g8";
    case P6mSparse::Bq2g8: return "bq2g8";
    case P6mSparse::Bq32: return "bq32";
    }
    return "?";
}

struct P6mPipes {
    bool resolved = false, ok = false;
    MetalPipeline bq4g8, prep_p6m;
};

P6mPipes& p6m_pipes() {
    static P6mPipes P;
    if (!P.resolved) {
        P.resolved = true;
        P.ok = p6i_pipeline("qw4_attn_prefill_nax_sparse_bq4g8", &P.bq4g8) &&
               p6i_pipeline("qw4_gdn_prefill_nax_prep_p6m", &P.prep_p6m);
    }
    return P;
}

// Mirrors Qwen4NaxKernels::attention's parameter defaults; dense-regime rows (t <= 4 * budget + 2) go to
// qw4_attn_prefill_nax_dense, the sparse rows to ONE explicitly chosen sparse kernel over the whole span.
Status p6m_attn_encode(MetalCommandStream& s, const AttnArgs& a, P6mSparse which) {
    const uint32_t D = a.head_dim;
    auto od = [](uint32_t v, uint32_t d) { return v != 0u ? v : d; };
    Qw4NaxAttnParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.heads = a.heads;
    p.hk = a.hk;
    p.page_tokens = a.page_tokens;
    p.q_head_stride = od(a.q_head_stride, D);
    p.g_head_stride = od(a.g_head_stride, D);
    p.o_head_stride = od(a.o_head_stride, D);
    p.q_row_stride = od(a.q_row_stride, a.heads * p.q_head_stride);
    p.g_row_stride = od(a.g_row_stride, a.heads * p.g_head_stride);
    p.o_row_stride = od(a.o_row_stride, a.heads * p.o_head_stride);
    p.sel_stride = a.sel_stride;
    p.scale = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(float(D));
    const uint64_t t_max_dense = uint64_t(kQsaBudgetGroups) * QW4_QSA_RATIO + 2u;
    const uint32_t n_dense = uint64_t(a.pos0) > t_max_dense
                                 ? 0u
                                 : uint32_t(std::min<uint64_t>(a.rows, t_max_dense - a.pos0 + 1u));
    const std::array<BufferView, 8> bufs = {a.q, a.gate, a.k_pool, a.v_pool, a.page_table, a.sel, a.sel_count, a.out};
    if (n_dense > 0) {
        p.row_lo = 0;
        p.row_hi = n_dense;
        p6i_dispatch(s, N().pipeline(NaxKernel::AttnDense), (n_dense + 31u) / 32u, a.heads, 256u, bufs, p);
    }
    if (n_dense < a.rows) {
        p.row_lo = n_dense;
        p.row_hi = a.rows;
        const uint32_t t_lo = a.pos0 + n_dense, t_hi = a.pos0 + a.rows - 1u;
        switch (which) {
        case P6mSparse::Bq4g8:
            if (!p6m_pipes().ok) return Status::Err(ErrorCode::BackendError, "bq4g8 pipeline unavailable");
            p6i_dispatch(s, p6m_pipes().bq4g8, (t_hi >> 2) - (t_lo >> 2) + 1u, a.hk, 256u, bufs, p);
            break;
        case P6mSparse::Bq2g8:
            p6i_dispatch(s, N().pipeline(NaxKernel::AttnSparseBq2G8), (t_hi >> 1) - (t_lo >> 1) + 1u, a.hk, 128u, bufs, p);
            break;
        case P6mSparse::Bq32:
            p6i_dispatch(s, N().pipeline(NaxKernel::AttnSparseBq32), t_hi / 32u - t_lo / 32u + 1u, a.heads, 256u, bufs, p);
            break;
        }
    }
    return Status::Ok();
}

// Host-built QSA selections exercising the union / mask edge cases: empty Phase A rows, 1..3 groups shared with
// neighbours, exactly one BK = 16 batch (4 groups) from disjoint ranges, ragged 5..13 group counts, the newest
// complete groups (last key == t for t % 4 == 3), and a few hundred random groups. Sorted, distinct, g < cg(t);
// a row never ends up with an empty visible set (t % 4 == 3 has an empty tail, so it gets >= 1 group).
void p6m_custom_selection(uint32_t pos0, uint32_t R, uint32_t seed, Buf& sel, Buf& cnt,
                          std::vector<std::vector<uint32_t>>& visible) {
    sel = make_buf(size_t(R) * kQsaBudgetGroups * 4);
    cnt = make_buf(size_t(R) * 4);
    visible.assign(R, {});
    std::mt19937 rng(seed);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = pos0 + r, cg = (t + 1) / 4;
        std::vector<uint32_t> gs;
        auto pick = [&](uint32_t n, uint32_t lo, uint32_t hi) {
            std::uniform_int_distribution<uint32_t> d(lo, hi - 1u);
            while (gs.size() < n) {
                const uint32_t g = d(rng);
                if (std::find(gs.begin(), gs.end(), g) == gs.end()) gs.push_back(g);
            }
        };
        switch (r % 6u) {
        case 0: break;                                                            // empty Phase A
        case 1: pick(1u + r % 3u, 0u, 16u); break;                                // overlapping small sets
        case 2: { const uint32_t b = (r * 97u) % (cg - 64u); pick(4u, b, b + 8u); } break; // one full BK batch
        case 3: pick(5u + (r * 7u) % 9u, 0u, cg); break;                          // ragged last batch
        case 4: for (uint32_t g = cg - 7u; g < cg; ++g) gs.push_back(g); break;   // newest complete groups
        default: pick(std::min<uint32_t>(kQsaBudgetGroups, 300u), 0u, cg); break; // large random set
        }
        if (gs.empty() && (t % 4u) == 3u) gs.push_back(cg - 1u);
        std::sort(gs.begin(), gs.end());
        int* sr = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
        for (size_t i = 0; i < gs.size(); ++i) sr[i] = int(gs[i]);
        cnt.as<uint32_t>()[r] = uint32_t(gs.size());
        for (uint32_t g : gs)
            for (uint32_t o = 0; o < 4u; ++o) visible[r].push_back(4u * g + o);
        for (uint32_t p = 4u * cg; p <= t; ++p) visible[r].push_back(p);
    }
}

void test_p6m_qsa_bq4g8() {
    std::printf("\n== P6M: qw4_attn_prefill_nax_sparse_bq4g8 (BQ=4 x G<=8, BK=16, 256T, 29.41 KiB TG): FP64 oracle, "
                "ragged / unaligned tiles, G = 8/4/2/1, strided q/gate/out, custom unions, 64-grid parity, micro-ABBA ==\n");
    if (!p6m_pipes().ok) return;
    {
        const MetalPipeline& pl = p6m_pipes().bq4g8;
        report(pl.max_threads_per_threadgroup >= 256u,
               "bq4g8 pipeline max_threads_per_threadgroup = %u >= 256 (8 simdgroups launchable)",
               pl.max_threads_per_threadgroup);
    }
    // max_abs 4e-3 as briefed. rel_l2 4e-3: the production bq2g8 kernel measures rel_l2 2.4e-3 .. 3.0e-3 against
    // the same oracle on these real top-512 selections (BF16 P and the rA(o) / rA(o * rA(sigmoid)) output
    // roundings dominate); 2e-3 is below that floor. The bq2g8 comparison check below gates "no worse than prod".
    const Tol tol_oracle{4e-3, 4e-3};
    const Tol tol_pair{1.5e-2, 6e-3};
    const uint32_t Dh = 256;

    // Runs bq4g8 and the bq2g8 control on the same inputs, checks sentinels and both against the oracle.
    struct Strides {
        uint32_t q_pad = 0, o_row_pad = 0, o_head_gap = 0; // extra elements per q/gate row, per out row / head
    };
    auto run_case = [&](KvFixture& f, uint32_t pos0, uint32_t R, const std::vector<uint16_t>& qg_rows, uint32_t qgs,
                        Buf& sel, Buf& cnt, const std::vector<std::vector<uint32_t>>& visible, bool oracle,
                        Strides st, const char* tag) {
        const uint32_t ohs = Dh + st.o_head_gap, ors = f.H * ohs + st.o_row_pad;
        const uint32_t qrs = qgs + st.q_pad;
        std::vector<uint16_t> qg(size_t(R) * qrs, f2bf(0.0f));
        for (uint32_t r = 0; r < R; ++r) std::memcpy(&qg[size_t(r) * qrs], &qg_rows[size_t(r) * qgs], size_t(qgs) * 2);
        Buf bqg = make_buf_from(qg);
        Buf o4 = make_buf(size_t(R) * ors * 2), o2 = make_buf(size_t(R) * ors * 2);
        fill_sentinel(o4);
        fill_sentinel(o2);
        auto mk = [&](const Buf& o) {
            AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.q_row_stride = qrs; a.g_row_stride = qrs; a.o_row_stride = ors; a.o_head_stride = ohs;
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return a;
        };
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(p6m_attn_encode(s, mk(o4), P6mSparse::Bq4g8));
            return p6m_attn_encode(s, mk(o2), P6mSparse::Bq2g8);
        }));
        // Gather the logical [R, H, Dh] outputs; everything in the stride gaps must still be the sentinel.
        const size_t n = size_t(R) * f.H * Dh;
        std::vector<uint16_t> g4(n), g2(n);
        size_t gap_written = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t h = 0; h < f.H; ++h) {
                const size_t src = size_t(r) * ors + size_t(h) * ohs;
                std::memcpy(&g4[(size_t(r) * f.H + h) * Dh], o4.as<uint16_t>() + src, size_t(Dh) * 2);
                std::memcpy(&g2[(size_t(r) * f.H + h) * Dh], o2.as<uint16_t>() + src, size_t(Dh) * 2);
                for (uint32_t e = Dh; e < ohs; ++e) gap_written += o4.as<uint16_t>()[src + e] != 0xFFFFu;
            }
        const size_t sent = count_sentinel_u16(g4.data(), n);
        report(sent == 0 && gap_written == 0, "%s: 0 surviving sentinels (%zu), 0 writes into stride gaps (%zu)", tag,
               sent, gap_written);
        char nm[200];
        std::snprintf(nm, sizeof nm, "%s: bq4g8 vs bq2g8", tag);
        check_tol(nm, bf16_to_d(g4.data(), n), bf16_to_d(g2.data(), n), tol_pair);
        parity_info(tag, g4.data(), g2.data(), n, "bq4g8", "bq2g8");
        if (oracle) {
            std::vector<double> ref;
            for (uint32_t r = 0; r < R; ++r)
                for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg_rows.data() + size_t(r) * qgs, 2 * Dh, visible[r], h, ref);
            std::snprintf(nm, sizeof nm, "%s: bq4g8 vs FP64 oracle", tag);
            const TolResult c4 = measure_tol(bf16_to_d(g4.data(), n), ref, tol_oracle);
            check_tol(nm, bf16_to_d(g4.data(), n), ref, tol_oracle);
            const TolResult c2 = measure_tol(bf16_to_d(g2.data(), n), ref, tol_oracle);
            report(c4.max_err <= c2.max_err + 2.5e-4 && c4.rel <= 1.1 * c2.rel + 1e-4,
                   "%s: bq4g8 no less accurate than production bq2g8 (max_abs %.3e vs %.3e, rel_l2 %.3e vs %.3e)", tag,
                   c4.max_err, c2.max_err, c4.rel, c2.rel);
        }
    };

    // 1. Real QSA selections (M2 indexer top-512), H = 16 / Hk = 2 (G = 8): aligned and unaligned pos0, ragged R
    //    (nq = 1..4 on the first / last tiles, t_a > tblk and t_b < tblk + 4 edges, Phase B t % 4 = 0..3).
    for (uint32_t pos0 : {2048u, 2051u, 4096u, 4097u, 4098u, 4099u, 8192u, 16384u}) {
        const uint32_t Rmax = 64;
        KvFixture f = make_kv(pos0 + Rmax, 1);
        kv_host_write(f, pos0 + Rmax, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, Rmax);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, Rmax, sel, cnt, visible)) return;
        for (uint32_t R : {1u, 2u, 3u, 4u, 5u, 7u, 17u, 32u, 64u}) {
            char tag[96];
            std::snprintf(tag, sizeof tag, "G=8 pos0=%u R=%u", pos0, R);
            run_case(f, pos0, R, qg, qgs, sel, cnt, visible, R <= 32u, Strides{}, tag);
        }
    }

    // 2. GQA ratios G = 4 / 2 / 1 (H = 8 / 4 / 2, Hk = 2) at unaligned pos0 with ragged R.
    for (uint32_t H : {8u, 4u, 2u}) {
        for (uint32_t pos0 : {2051u, 4097u}) {
            const uint32_t Rmax = 32;
            KvFixture f = make_kv(pos0 + Rmax, 1);
            kv_host_write(f, pos0 + Rmax, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            f.H = H;
            const uint32_t qgs = f.H * 2 * Dh;
            const auto qg = make_qg(f, Rmax);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            if (!make_selection(pos0, Rmax, sel, cnt, visible)) return;
            for (uint32_t R : {1u, 3u, 7u, 32u}) {
                char tag[96];
                std::snprintf(tag, sizeof tag, "G=%u pos0=%u R=%u", H / 2u, pos0, R);
                run_case(f, pos0, R, qg, qgs, sel, cnt, visible, true, Strides{}, tag);
            }
        }
    }

    // 3. Custom unions (empty / overlapping / disjoint / ragged / newest groups / large) + padded strides.
    for (uint32_t H : {16u, 8u, 2u}) {
        for (uint32_t pos0 : {8192u, 8193u, 16386u}) {
            const uint32_t R = 37;
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            f.H = H;
            const uint32_t qgs = f.H * 2 * Dh;
            const auto qg = make_qg(f, R);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            p6m_custom_selection(pos0, R, 0x9640u + pos0 + H, sel, cnt, visible);
            char tag[96];
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u", H / 2u, pos0, R);
            run_case(f, pos0, R, qg, qgs, sel, cnt, visible, true, Strides{}, tag);
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u padded q/gate/out strides", H / 2u, pos0, R);
            run_case(f, pos0, R, qg, qgs, sel, cnt, visible, true, Strides{64u, 136u, 24u}, tag);
        }
    }

    // 4. 64-grid / 4-grid chunked parity (0-bit): one call vs the same rows split into several calls.
    auto chunk_parity = [&](uint32_t pos0, uint32_t R, const std::vector<uint32_t>& cuts, const char* what) {
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        Buf bqg = make_buf_from(make_qg(f, R)), o_cold = make_buf(size_t(R) * HD * 2), o_chunk = make_buf(size_t(R) * HD * 2);
        fill_sentinel(o_cold);
        fill_sentinel(o_chunk);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, o_cold, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return p6m_attn_encode(s, a, P6mSparse::Bq4g8);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            uint32_t r0 = 0;
            for (size_t i = 0; i <= cuts.size(); ++i) {
                const uint32_t r1 = i < cuts.size() ? cuts[i] : R;
                AttnArgs a = attn_args(f, bqg, o_chunk, pos0 + r0, r1 - r0, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                a.out = o_chunk.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(p6m_attn_encode(s, a, P6mSparse::Bq4g8));
                r0 = r1;
            }
            return Status::Ok();
        }));
        size_t diff = 0;
        for (size_t i = 0; i < size_t(R) * HD; ++i) diff += o_cold.as<uint16_t>()[i] != o_chunk.as<uint16_t>()[i];
        report(diff == 0 && count_sentinel_u16(o_cold.as<uint16_t>(), size_t(R) * HD) == 0,
               "bq4g8 %s (0-bit diff: %zu BF16 words differ)", what, diff);
    };
    chunk_parity(2048u, 128u, {64u}, "64-grid parity: cold [2048,2176) == [2048,2112) + [2112,2176) (dense->sparse)");
    chunk_parity(4096u, 128u, {64u}, "64-grid parity: cold [4096,4224) == [4096,4160) + [4160,4224) (pure sparse)");
    chunk_parity(4096u, 8u, {4u}, "4-grid parity: cold [4096,4104) == [4096,4100) + [4100,4104)");
    chunk_parity(16384u, 192u, {64u, 128u}, "64-grid parity: cold [16384,16576) == 3 x 64-row calls");

    // 5. Paired micro-ABBA (H = 16, Hk = 2), real top-512 selections: bq4g8 (A) vs bq2g8 (B) and vs bq32 (B).
    std::printf("\n  -- paired micro-ABBA, H=16 Hk=2 D=256, cycle 0 dropped, 6 measured cycles x 3 reps, ratio B / A --\n");
    for (uint32_t pos0 : {2048u, 4096u, 8192u, 16384u}) {
        const uint32_t R = g_bench_full ? 512u : 256u;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh;
        Buf bqg = make_buf_from(make_qg(f, R)), oa = make_buf(size_t(R) * HD * 2), ob = make_buf(size_t(R) * HD * 2);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!make_selection(pos0, R, sel, cnt, visible)) return;
        auto mk = [&](const Buf& o) {
            AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return a;
        };
        for (P6mSparse b : {P6mSparse::Bq2g8, P6mSparse::Bq32}) {
            auto run_a = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(oa), P6mSparse::Bq4g8); };
            auto run_b = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(ob), b); };
            const AbbaResult r = abba(run_a, run_b, 6, 3);
            char nm[96];
            std::snprintf(nm, sizeof nm, "QSA sparse pos0=%u R=%u bq4g8 vs %s", pos0, R, p6m_sparse_name(b));
            print_abba(nm, "bq4g8", p6m_sparse_name(b), r);
            report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
        }
    }
}

// norm -> prep_p6m -> scan with exactly Qwen4NaxKernels::gdn_chunk's geometry, workspace and parameters.
Status nax_gdn_p6m_encode(MetalCommandStream& s, const BufferView& qkv, const BufferView& beta, const BufferView& g,
                          const BufferView& ws, const BufferView& sin, const BufferView& sout, const BufferView& out,
                          uint32_t T, uint32_t hv, uint32_t hk) {
    if (!p6m_pipes().ok) return Status::Err(ErrorCode::BackendError, "prep_p6m pipeline unavailable");
    const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u, width = 2u * hk * kDk + hv * kDk;
    if (ws.size < nax_gdn_workspace_bytes(T, hv, hk)) return Status::Err(ErrorCode::InvalidArgument, "p6m gdn: workspace");
    const Qw4NaxGdnParams p{T, nch, hv, hk, width, tp, 0, 0};
    p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                 std::array<BufferView, 2>{qkv, ws}, p);
    bar(s);
    p6i_dispatch(s, p6m_pipes().prep_p6m, nch, hv, QW4_NAX_GDN_PREP_THREADS, std::array<BufferView, 3>{beta, g, ws}, p);
    bar(s);
    p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                 std::array<BufferView, 4>{ws, sin, sout, out}, p);
    return Status::Ok();
}

void test_p6m_gdn_prep() {
    std::printf("\n== P6M: qw4_gdn_prefill_nax_prep_p6m (hi-only KK / QK / U / W, split Q' / K' / A / W planes, FP32 T): "
                "FP64 oracle, parity vs full split prep, aliasing, chunk-grid resume, micro-ABBA ==\n");
    if (!p6m_pipes().ok) return;
    const Tol tol_out{2e-2, 8e-3}, tol_state{2e-3, 5e-4}, tol_state_m2{5e-4, 1e-4};

    struct Case {
        uint32_t T, hv, hk;
    };
    std::vector<Case> cases;
    for (uint32_t T : {1u, 19u, 63u, 64u, 65u, 100u, 128u, 256u, 512u, 1024u, 2048u}) cases.push_back({T, 4u, 2u});
    cases.push_back({128u, 32u, 16u});
    cases.push_back({256u, 32u, 16u});
    for (const Case& c : cases) {
        const uint32_t T = c.T, Hv = c.hv, Hk = c.hk, Wd = 2 * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), so = make_buf(SN * 4), bo = make_buf(ON * 2);
        Buf ws2 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), so2 = make_buf(SN * 4), bo2 = make_buf(ON * 2);
        fill_sentinel(ws);
        fill_sentinel(so);
        fill_sentinel(bo);
        fill_sentinel(so2);
        fill_sentinel(bo2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(nax_gdn_p6m_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), so.view(), bo.view(), T, Hv, Hk));
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws2.view(), bs.view(), so2.view(), bo2.view(), T, Hv, Hk);
        }));
        std::vector<double> S(S0.begin(), S0.end()), out;
        out.reserve(ON);
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[200];
        report(count_sentinel_u16(bo.as<uint16_t>(), ON) == 0 && count_sentinel_u32(so.as<uint32_t>(), SN) == 0,
               "T=%u Hv=%u Hk=%u: 0 surviving sentinels (out, state)", T, Hv, Hk);
        const std::vector<double> got_o = bf16_to_d(bo.as<uint16_t>(), ON), got_s = f32_to_d(so.as<float>(), SN);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6m out vs FP64 recurrent oracle", T, Hv);
        check_tol(nm, got_o, out, tol_out);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6m FP32 state vs FP64 recurrent oracle", T, Hv);
        check_tol(nm, got_s, S, tol_state);
        const TolResult m2 = measure_tol(got_s, S, tol_state_m2);
        const TolResult ro = measure_tol(bf16_to_d(bo2.as<uint16_t>(), ON), out, tol_out);
        const TolResult rs = measure_tol(f32_to_d(so2.as<float>(), SN), S, tol_state_m2);
        info("T=%u Hv=%u state vs oracle: p6m max_abs=%.3e rel_l2=%.3e (%s the split-prep G0 {5e-4, 1e-4}) | full split "
             "prep: out max_abs=%.3e rel_l2=%.3e, state max_abs=%.3e rel_l2=%.3e",
             T, Hv, m2.max_err, m2.rel, m2.ok ? "within" : "OUTSIDE", ro.max_err, ro.rel, rs.max_err, rs.rel);
        parity_info("GDN out", bo.as<uint16_t>(), bo2.as<uint16_t>(), ON, "prep_p6m", "prep");
        {
            double md = 0;
            size_t nd = 0;
            for (size_t i = 0; i < SN; ++i) {
                const double d = std::fabs(double(so.as<float>()[i]) - double(so2.as<float>()[i]));
                md = std::max(md, d);
                nd += so.as<uint32_t>()[i] != so2.as<uint32_t>()[i];
            }
            info("GDN FP32 state prep_p6m vs prep: %zu/%zu words differ, max |diff| %.3e", nd, SN, md);
        }
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6m out vs full split prep (as reference)", T, Hv);
        check_tol(nm, got_o, bf16_to_d(bo2.as<uint16_t>(), ON), tol_out);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6m FP32 state vs full split prep (as reference)", T, Hv);
        check_tol(nm, got_s, f32_to_d(so2.as<float>(), SN), tol_state);
    }

    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    // State aliasing (state_out == state_in) == separate buffers, bitwise.
    {
        const uint32_t T = 100;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g);
        Buf sa = make_buf_from(S0), sb = make_buf_from(S0), so = make_buf(SN * 4);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        Buf o1 = make_buf(size_t(T) * Hv * kDk * 2), o2 = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_p6m_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sa.view(), so.view(), o1.view(), T, Hv, Hk);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_p6m_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sb.view(), sb.view(), o2.view(), T, Hv, Hk);
        }));
        report(same_bytes(so.as<float>(), sb.as<float>(), SN * 4) &&
                   same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), size_t(T) * Hv * kDk * 2),
               "p6m: state_out aliasing state_in == separate buffers (bitwise)");
    }

    // 64-grid chunked resume (0-bit): cold [0,128) / [0,192) / [0,100) == [0,64) + resumed rest.
    {
        const uint32_t T = 192;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
        const size_t ob = size_t(Hv) * kDk * 2;
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& sin, Buf& sout, Buf& out) -> Status {
            Buf ws = make_buf(nax_gdn_workspace_bytes(n, Hv, Hk));
            return run_frame([&](MetalCommandStream& s) {
                return nax_gdn_p6m_encode(s, bq.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2),
                                          bb.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4),
                                          bg.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4), ws.view(), sin, sout.view(),
                                          out.view(), n, Hv, Hk);
            });
        };
        Buf s1 = make_buf(SN * 4), o1 = make_buf(64 * ob);
        REQUIRE_OK(run_seg(0, 64, bs0.view(), s1, o1));
        struct Resume {
            uint32_t total;
        };
        for (const Resume rc : {Resume{128u}, Resume{192u}, Resume{100u}}) {
            Buf sc = make_buf(SN * 4), oc = make_buf(rc.total * ob);
            REQUIRE_OK(run_seg(0, rc.total, bs0.view(), sc, oc));
            Buf s2 = make_buf(SN * 4), o2 = make_buf((rc.total - 64u) * ob);
            REQUIRE_OK(run_seg(64, rc.total - 64u, s1.view(), s2, o2));
            size_t od = 0, sd = 0;
            for (size_t i = 0; i < 64 * ob / 2; ++i) od += oc.as<uint16_t>()[i] != o1.as<uint16_t>()[i];
            for (size_t i = 0; i < (rc.total - 64u) * ob / 2; ++i) od += oc.as<uint16_t>()[64 * ob / 2 + i] != o2.as<uint16_t>()[i];
            for (size_t i = 0; i < SN; ++i) sd += sc.as<uint32_t>()[i] != s2.as<uint32_t>()[i];
            report(od == 0 && sd == 0,
                   "p6m resume_grid_bitwise: cold [0,%u) == [0,64) + resumed [64,%u) (%zu out / %zu state words differ)",
                   rc.total, rc.total, od, sd);
        }
    }

    // Paired micro-ABBA, full Qwen4 geometry Hv = 32, Hk = 16.
    std::printf("\n  -- paired micro-ABBA, Hv=32 Hk=16, cycle 0 dropped, 6 measured cycles x 3 reps, ratio B / A --\n");
    for (uint32_t T : {128u, 512u, 1024u, 2048u}) {
        const uint32_t hv = 32, hk = 16;
        const size_t sn = size_t(hv) * kDk * kDk;
        GdnInputs in = make_gdn_inputs(T, hv, hk, true);
        std::vector<float> S0(sn);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk)), s1 = make_buf(sn * 4), o1 = make_buf(size_t(T) * hv * kDk * 2);
        const uint32_t nch = (T + 63u) / 64u;
        const Qw4NaxGdnParams p{T, nch, hv, hk, 2u * hk * kDk + hv * kDk, nch * 64u, 0, 0};
        // Populate the planes once (norm), then time the prep kernels alone on the same workspace.
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
        }));
        const std::array<BufferView, 3> pb = {bb.view(), bg.view(), ws.view()};
        auto prep_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, p6m_pipes().prep_p6m, nch, hv, QW4_NAX_GDN_PREP_THREADS, pb, p);
            return Status::Ok();
        };
        auto prep_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS, pb, p);
            return Status::Ok();
        };
        auto chain_a = [&](MetalCommandStream& s) {
            return nax_gdn_p6m_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
        };
        auto chain_b = [&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
        };
        const AbbaResult rp = abba(prep_a, prep_b, 6, 3);
        const AbbaResult rc = abba(chain_a, chain_b, 6, 3);
        char nm[96];
        std::snprintf(nm, sizeof nm, "GDN prep kernel T=%u Hv=32 Hk=16", T);
        print_abba(nm, "prep_p6m", "prep", rp);
        std::snprintf(nm, sizeof nm, "GDN norm+prep+scan T=%u Hv=32 Hk=16", T);
        print_abba(nm, "p6m", "split", rc);
        report(std::isfinite(rp.a_us) && rp.a_us > 0 && std::isfinite(rc.a_us) && rc.a_us > 0 &&
                   std::isfinite(rp.b_us) && std::isfinite(rc.b_us),
               "GDN p6m ABBA T=%u ran", T);
    }
}


// =========================================================================================================
// P6N (tests `p6n_router`, `p6n_gdn_profile`; kernels resolved straight from qwen4.metallib)
// =========================================================================================================
// Median GPU time (us) per invocation: `runs` measured frames (one warm-up frame dropped) of `reps` invocations.
template <typename F> double p6n_time_us(F&& enc, uint32_t reps, uint32_t runs) {
    std::vector<double> v;
    for (uint32_t r = 0; r < runs + 1u; ++r) {
        const Status st = run_frame([&](MetalCommandStream& s) {
            for (uint32_t i = 0; i < reps; ++i) {
                TRY_ST(enc(s));
                bar(s);
            }
            return Status::Ok();
        });
        if (!st.ok()) {
            report(false, "p6n_time_us: %s", st.message.c_str());
            return NAN;
        }
        if (r > 0) v.push_back(g_gpu->stream->last_gpu_duration_us() / double(reps));
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---- qw4_router_gemm_bf16_p6n: IEEE-strict tiled BF16 GEMM, 0-bit == qw4_bf16_gemv ----
struct P6nRouterVar {
    const char* name;
    uint32_t bm, bn, threads;
};
const P6nRouterVar kP6nRouterVars[] = {
    {"qw4_router_gemm_bf16_p6n", 8, 16, 128},
    {"qw4_router_gemm_bf16_p6n_t8x4_s1x4", 8, 16, 128},
    {"qw4_router_gemm_bf16_p6n_t8x4_s2x4", 16, 16, 256},
    {"qw4_router_gemm_bf16_p6n_t8x4_s4x2", 32, 8, 256},
    {"qw4_router_gemm_bf16_p6n_t4x8_s1x4", 4, 32, 128},
    {"qw4_router_gemm_bf16_p6n_t4x8_s4x1", 16, 8, 128},
    {"qw4_router_gemm_bf16_p6n_t8x4_s2x4_tg", 16, 16, 256},
    {"qw4_router_gemm_bf16_p6n_t8x4_s1x2_tg", 8, 8, 64},
};
constexpr size_t kP6nRouterNV = sizeof(kP6nRouterVars) / sizeof(kP6nRouterVars[0]);

struct P6nRouterPipes {
    bool resolved = false, ok = false;
    MetalPipeline v[kP6nRouterNV];
    MetalPipeline m2; // qw4_bf16_gemv (M2 reference kernel)
};

P6nRouterPipes& p6n_router_pipes() {
    static P6nRouterPipes P;
    if (!P.resolved) {
        P.resolved = true;
        P.ok = p6i_pipeline("qw4_bf16_gemv", &P.m2);
        for (size_t i = 0; i < kP6nRouterNV; ++i) P.ok = p6i_pipeline(kP6nRouterVars[i].name, &P.v[i]) && P.ok;
    }
    return P;
}

Qw4GemvParams p6n_gemv_params(uint32_t M, uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool f32) {
    Qw4GemvParams p{};
    p.n = N;
    p.k = K;
    p.rows = M;
    p.x_stride = xs;
    p.y_stride = ys;
    p.out_f32 = f32 ? 1u : 0u;
    p.hc_count = 4;
    p.hc_row_stride = 4u * N;
    p.inj_stride = 4;
    return p;
}

void p6n_router_encode(MetalCommandStream& s, size_t vi, const BufferView& x, const BufferView& w, const BufferView& y,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t xs, uint32_t ys, bool f32) {
    const P6nRouterVar& v = kP6nRouterVars[vi];
    const Qw4GemvParams p = p6n_gemv_params(M, N, K, xs, ys, f32);
    p6i_dispatch(s, p6n_router_pipes().v[vi], (N + v.bn - 1u) / v.bn, (M + v.bm - 1u) / v.bm, v.threads,
                 std::array<BufferView, 5>{x, w, y, BufferView{}, BufferView{}}, p);
}

// Production Qwen4Kernels::bf16_gemv (rows > 16: one 2D grid of qw4_bf16_gemv_rf_r16_tgx tiles).
Status p6n_gemv_prod(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y, uint32_t M,
                     uint32_t Nn, uint32_t Kd, uint32_t xs, uint32_t ys, bool f32) {
    Bf16GemvArgs g{};
    g.x = x; g.w = w; g.y = y; g.rows = M; g.n = Nn; g.k = Kd; g.x_stride = xs; g.y_stride = ys; g.out_f32 = f32;
    return K().bf16_gemv(s, g);
}

// M2 qw4_bf16_gemv in <= 8-row dispatches.
void p6n_gemv_m2(MetalCommandStream& s, const Buf& x, const Buf& w, const Buf& y, uint32_t M, uint32_t N, uint32_t K,
                 uint32_t xs, uint32_t ys, bool f32) {
    const uint32_t yb = f32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < M; r0 += 8u) {
        const uint32_t rr = std::min<uint32_t>(8u, M - r0);
        const Qw4GemvParams p = p6n_gemv_params(rr, N, K, xs, ys, f32);
        p6i_dispatch(s, p6n_router_pipes().m2, (N + 7u) / 8u, 1u, 256u,
                     std::array<BufferView, 5>{x.from(uint64_t(r0) * xs * 2u), w.view(),
                                               y.from(uint64_t(r0) * ys * yb), BufferView{}, BufferView{}},
                     p);
    }
}

// Bitwise compare of the valid [M, N] region (NaN == NaN for the Inf / NaN probe rows) + padding untouched.
struct P6nCmp {
    size_t diff = 0, pad_touched = 0, nan_both = 0;
};
P6nCmp p6n_cmp(const Buf& a, const Buf& b, uint32_t M, uint32_t N, uint32_t ys, bool f32) {
    P6nCmp c;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < ys; ++n) {
            const size_t i = size_t(m) * ys + n;
            if (f32) {
                const uint32_t ua = a.as<uint32_t>()[i], ub = b.as<uint32_t>()[i];
                if (n >= N) {
                    c.pad_touched += ua != 0xFFFFFFFFu;
                    continue;
                }
                const bool na = (ua & 0x7FFFFFFFu) > 0x7F800000u, nb = (ub & 0x7FFFFFFFu) > 0x7F800000u;
                if (na && nb) {
                    ++c.nan_both;
                } else {
                    c.diff += ua != ub;
                }
            } else {
                const uint16_t ua = a.as<uint16_t>()[i], ub = b.as<uint16_t>()[i];
                if (n >= N) {
                    c.pad_touched += ua != 0xFFFFu;
                    continue;
                }
                const bool na = (ua & 0x7FFFu) > 0x7F80u, nb = (ub & 0x7FFFu) > 0x7F80u;
                if (na && nb) {
                    ++c.nan_both;
                } else {
                    c.diff += ua != ub;
                }
            }
        }
    }
    return c;
}

void test_p6n_router() {
    std::printf("\n== P6N: qw4_router_gemm_bf16_p6n (IEEE-strict tiled BF16 GEMM, transposing-butterfly reduction): 0-bit vs "
                "qw4_bf16_gemv (M2) and Qwen4Kernels::bf16_gemv (rf), FP64 oracle, paired ABBA ==\n");
    if (!p6n_router_pipes().ok) return;
    struct Case {
        uint32_t M, N, K, xs, ys;
        bool f32, special;
    };
    const Case cases[] = {
        {64, 256, 2048, 2048, 256, false, false},  {64, 256, 2048, 2048, 256, true, false},
        {17, 256, 2048, 2048, 256, false, false},  {1, 256, 2048, 2048, 256, false, false},
        {100, 100, 2048, 2056, 104, false, false}, {100, 100, 2048, 2056, 104, true, false},
        {33, 512, 1032, 1040, 520, false, false},  {5, 33, 136, 144, 40, true, false},
        {7, 3, 8, 8, 4, false, false},             {300, 256, 2048, 2048, 256, false, true},
        {300, 256, 2048, 2048, 264, true, true},   {513, 256, 2048, 2048, 256, true, false},
    };
    size_t g0_pass = 0, g0_total = 0;
    for (const Case& c : cases) {
        const uint32_t yb = c.f32 ? 4u : 2u;
        std::vector<uint16_t> X = rand_bf16(size_t(c.M) * c.xs, -1.0f, 1.0f);
        const std::vector<uint16_t> W = rand_bf16(size_t(c.N) * c.K, -0.25f, 0.25f);
        if (c.special) {
            X[size_t(3) * c.xs + 5] = 0x7F80u;                                 // +Inf
            X[size_t(4) * c.xs + 9] = 0x7FC1u;                                 // NaN
            X[size_t(5) * c.xs + 1] = 0xFF80u;                                 // -Inf
            for (uint32_t k = 0; k < c.K; ++k) X[size_t(6) * c.xs + k] = 0x8000u; // all -0 row (+0 sums)
            X[size_t(7) * c.xs + 2] = 0x7F7Fu;                                 // BF16 max (FP32 overflow probes)
            X[size_t(7) * c.xs + 3] = 0x7F7Fu;
        }
        Buf bx = make_buf_from(X), bw = make_buf_from(W);
        const size_t ybytes = size_t(c.M) * c.ys * yb;
        Buf yr = make_buf(ybytes), ym = make_buf(ybytes);
        fill_sentinel(yr);
        fill_sentinel(ym);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(p6n_gemv_prod(s, bx.view(), bw.view(), yr.view(), c.M, c.N, c.K, c.xs, c.ys, c.f32));
            p6n_gemv_m2(s, bx, bw, ym, c.M, c.N, c.K, c.xs, c.ys, c.f32);
            return Status::Ok();
        }));
        {
            const P6nCmp rm = p6n_cmp(yr, ym, c.M, c.N, c.ys, c.f32);
            report(rm.diff == 0, "router ref: rf == M2 qw4_bf16_gemv M=%u N=%u K=%u (%zu diff)", c.M, c.N, c.K, rm.diff);
        }
        for (size_t vi = 0; vi < kP6nRouterNV; ++vi) {
            Buf yv = make_buf(ybytes);
            fill_sentinel(yv);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                p6n_router_encode(s, vi, bx.view(), bw.view(), yv.view(), c.M, c.N, c.K, c.xs, c.ys, c.f32);
                return Status::Ok();
            }));
            const P6nCmp r1 = p6n_cmp(yv, yr, c.M, c.N, c.ys, c.f32);
            const P6nCmp r2 = p6n_cmp(yv, ym, c.M, c.N, c.ys, c.f32);
            const bool ok = r1.diff == 0 && r2.diff == 0 && r1.pad_touched == 0;
            ++g0_total;
            g0_pass += ok;
            report(ok, "%s M=%u N=%u K=%u xs=%u ys=%u %s%s: 0-bit vs rf (%zu diff) and M2 (%zu diff), %zu NaN==NaN, "
                       "padding untouched (%zu)", kP6nRouterVars[vi].name, c.M, c.N, c.K, c.xs, c.ys,
                   c.f32 ? "F32" : "BF16", c.special ? " Inf/NaN/-0 probes" : "", r1.diff, r2.diff, r1.nan_both,
                   r1.pad_touched);
            if (vi == 0 && c.f32 && !c.special) {
                std::vector<double> got(size_t(c.M) * c.N);
                for (uint32_t m = 0; m < c.M; ++m)
                    for (uint32_t n = 0; n < c.N; ++n) got[size_t(m) * c.N + n] = yv.as<float>()[size_t(m) * c.ys + n];
                char nm[128];
                std::snprintf(nm, sizeof nm, "router p6n F32 M=%u N=%u K=%u vs FP64 oracle", c.M, c.N, c.K);
                check_tol(nm, got, dense_ref(X, c.xs, W, c.M, c.N, c.K), Tol{1e-5, 1e-5});
            }
        }
    }
    // Epilogues: M4 hc_act (1 hc_down, 2 hc_inj) and fused HcWrite (y AND X_s updated in place) == bf16_gemv.
    {
        const uint32_t M = 37, Nn = 256, Kd = 2048, HCn = 4;
        Buf bx = make_buf_from(rand_bf16(size_t(M) * Kd, -1.0f, 1.0f));
        Buf bw = make_buf_from(rand_bf16(size_t(Nn) * Kd, -0.25f, 0.25f));
        const std::vector<uint16_t> X0 = rand_bf16(size_t(M) * HCn * Nn, -2.0f, 2.0f);
        Buf binj = make_buf_from(rand_bf16(size_t(M) * HCn, 0.0f, 1.5f));
        for (uint32_t mode = 0; mode < 3; ++mode) {
            const bool fuse = mode == 0;
            const uint32_t act = fuse ? 0u : mode;
            Buf yr = make_buf(size_t(M) * Nn * 2), yv = make_buf(size_t(M) * Nn * 2);
            Buf xr = make_buf_from(X0), xv = make_buf_from(X0);
            fill_sentinel(yr);
            fill_sentinel(yv);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                Bf16GemvArgs g{};
                g.x = bx.view(); g.w = bw.view(); g.y = yr.view(); g.rows = M; g.n = Nn; g.k = Kd;
                g.hc_fuse = fuse; g.hc_x = fuse ? xr.view() : BufferView{}; g.hc_inj = fuse ? binj.view() : BufferView{};
                g.hc_count = HCn; g.hc_act = act;
                TRY_ST(K().bf16_gemv(s, g));
                Qw4GemvParams p = p6n_gemv_params(M, Nn, Kd, Kd, Nn, false);
                p.hc_fuse = fuse ? 1u : 0u;
                p.hc_act = act;
                p.hc_count = HCn;
                p.hc_row_stride = HCn * Nn;
                p.inj_stride = HCn;
                p6i_dispatch(s, p6n_router_pipes().v[0], (Nn + 15u) / 16u, (M + 7u) / 8u, 128u,
                             std::array<BufferView, 5>{bx.view(), bw.view(), yv.view(), fuse ? xv.view() : BufferView{},
                                                       fuse ? binj.view() : BufferView{}},
                             p);
                return Status::Ok();
            }));
            const bool ok = same_bytes(yr.as<uint16_t>(), yv.as<uint16_t>(), size_t(M) * Nn * 2) &&
                            same_bytes(xr.as<uint16_t>(), xv.as<uint16_t>(), X0.size() * 2);
            ++g0_total;
            g0_pass += ok;
            report(ok, "qw4_router_gemm_bf16_p6n epilogue %s M=%u N=%u: y%s 0-bit == Qwen4Kernels::bf16_gemv",
                   fuse ? "hc_fuse (HcWrite)" : (act == 1u ? "hc_act=1 (hc_down)" : "hc_act=2 (hc_inj)"), M, Nn,
                   fuse ? " and X_s" : "");
        }
    }
    info("router G0: %zu/%zu (variant x case) 0-bit checks passed", g0_pass, g0_total);

    // Paired ABBA vs the production rows > 16 GEMV (qw4_bf16_gemv_rf_r16_tgx 2D grid), router geometry.
    std::printf("\n  -- paired ABBA, [M, 2048] x [256, 2048]^T BF16 out, cycle 0 dropped, ratio B / A (B = rf_r16_tgx "
                "production GEMV) --\n");
    const uint32_t N = 256, Kd = 2048;
    const std::vector<uint16_t> W = rand_bf16(size_t(N) * Kd, -0.25f, 0.25f);
    Buf bw = make_buf_from(W);
    for (uint32_t M : {64u, 512u, 2048u, 4096u}) {
        Buf bx = make_buf_from(rand_bf16(size_t(M) * Kd, -1.0f, 1.0f));
        Buf ya = make_buf(size_t(M) * N * 2), yb = make_buf(size_t(M) * N * 2);
        auto prod = [&](MetalCommandStream& s) { return p6n_gemv_prod(s, bx.view(), bw.view(), yb.view(), M, N, Kd, Kd, N, false); };
        const uint32_t reps = M <= 512u ? 20u : 5u;
        for (size_t vi = 0; vi < kP6nRouterNV; ++vi) {
            auto cand = [&](MetalCommandStream& s) {
                p6n_router_encode(s, vi, bx.view(), bw.view(), ya.view(), M, N, Kd, Kd, N, false);
                return Status::Ok();
            };
            const AbbaResult r = abba(cand, prod, 6, reps);
            char nm[128];
            std::snprintf(nm, sizeof nm, "M=%u %s", M, kP6nRouterVars[vi].name + 24);
            print_abba(nm, "p6n", "rf", r);
            report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "router ABBA %s ran", nm);
        }
        if (M == 2048u) {
            const double us = p6n_time_us(prod, reps, 5);
            info("router baseline (rf_r16_tgx) M=2048: %.1f us/call -> x40 MoE layers = %.2f ms per pf_2048", us, us * 40e-3);
        }
    }
}

// ---- GDN sub-kernel profile (norm / prep / prep_p6m / scan alone, Hv = 32, Hk = 16) ----
void test_p6n_gdn_profile() {
    std::printf("\n== P6N: GDN prefill sub-kernel profile (Hv=32 Hk=16; norm / prep / scan timed alone on a populated "
                "workspace; median of 5 frames) ==\n");
    if (!p6m_pipes().ok) return;
    for (uint32_t T : {1024u, 2048u, 4096u}) {
        const uint32_t hv = 32, hk = 16;
        const size_t sn = size_t(hv) * kDk * kDk;
        GdnInputs in = make_gdn_inputs(T, hv, hk, true);
        std::vector<float> S0(sn);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk)), s1 = make_buf(sn * 4), o1 = make_buf(size_t(T) * hv * kDk * 2);
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        const Qw4NaxGdnParams p{T, nch, hv, hk, 2u * hk * kDk + hv * kDk, tp, 0, 0};
        auto chain = [&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
        };
        REQUIRE_OK(run_frame(chain));
        auto norm = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{bq.view(), ws.view()}, p);
            return Status::Ok();
        };
        auto prep = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), ws.view()}, p);
            return Status::Ok();
        };
        auto prep6 = [&](MetalCommandStream& s) {
            p6i_dispatch(s, p6m_pipes().prep_p6m, nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), ws.view()}, p);
            return Status::Ok();
        };
        auto scan = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{ws.view(), bs.view(), s1.view(), o1.view()}, p);
            return Status::Ok();
        };
        const double tn = p6n_time_us(norm, 3, 5), tpp = p6n_time_us(prep, 3, 5), tp6 = p6n_time_us(prep6, 3, 5);
        const double ts = p6n_time_us(scan, 3, 5), tc = p6n_time_us(chain, 3, 5);
        info("GDN T=%u: norm %.1f us | prep %.1f us (prep_p6m %.1f) | scan %.1f us | chain %.1f us (sum %.1f) -> x30 GDN "
             "layers: chain %.2f ms (norm %.2f / prep %.2f / scan %.2f)",
             T, tn, tpp, tp6, ts, tc, tn + tpp + ts, tc * 30e-3, tn * 30e-3, tpp * 30e-3, ts * 30e-3);
        report(std::isfinite(tc) && tc > 0, "GDN profile T=%u ran", T);
    }
}

// ---- P6N GDN: 16 KiB prep / scan variants (0-bit == default chain) ----
struct P6nGdnPipes {
    bool resolved = false, ok = false;
    MetalPipeline prep, scan;
};

P6nGdnPipes& p6n_gdn_pipes() {
    static P6nGdnPipes P;
    if (!P.resolved) {
        P.resolved = true;
        P.ok = p6i_pipeline("qw4_gdn_prefill_nax_prep_p6n", &P.prep) &&
               p6i_pipeline("qw4_gdn_prefill_nax_scan_p6n", &P.scan);
    }
    return P;
}

// norm -> prep{,_p6n} -> scan{,_p6n} with exactly Qwen4NaxKernels::gdn_chunk's geometry, workspace and parameters.
Status nax_gdn_p6n_encode(MetalCommandStream& s, const BufferView& qkv, const BufferView& beta, const BufferView& g,
                          const BufferView& ws, const BufferView& sin, const BufferView& sout, const BufferView& out,
                          uint32_t T, uint32_t hv, uint32_t hk, bool p6n_prep, bool p6n_scan) {
    if (!p6n_gdn_pipes().ok) return Status::Err(ErrorCode::BackendError, "p6n gdn pipelines unavailable");
    const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u, width = 2u * hk * kDk + hv * kDk;
    if (ws.size < nax_gdn_workspace_bytes(T, hv, hk)) return Status::Err(ErrorCode::InvalidArgument, "p6n gdn: workspace");
    const Qw4NaxGdnParams p{T, nch, hv, hk, width, tp, 0, 0};
    p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                 std::array<BufferView, 2>{qkv, ws}, p);
    bar(s);
    p6i_dispatch(s, p6n_prep ? p6n_gdn_pipes().prep : N().pipeline(NaxKernel::GdnPrep), nch, hv,
                 QW4_NAX_GDN_PREP_THREADS, std::array<BufferView, 3>{beta, g, ws}, p);
    bar(s);
    p6i_dispatch(s, p6n_scan ? p6n_gdn_pipes().scan : N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv,
                 QW4_NAX_GDN_SCAN_THREADS, std::array<BufferView, 4>{ws, sin, sout, out}, p);
    return Status::Ok();
}

void test_p6n_gdn() {
    std::printf("\n== P6N: qw4_gdn_prefill_nax_prep_p6n / _scan_p6n (16 KiB threadgroup memory): 0-bit vs default chain, "
                "FP64 oracle (state {5e-4, 1e-4} hard), aliasing, chunk-grid resume, paired ABBA ==\n");
    if (!p6n_gdn_pipes().ok) return;
    const Tol tol_out{2e-2, 8e-3}, tol_state{5e-4, 1e-4};
    struct Case {
        uint32_t T, hv, hk;
    };
    std::vector<Case> cases;
    for (uint32_t T : {1u, 19u, 63u, 64u, 65u, 100u, 128u, 256u, 1024u, 2048u}) cases.push_back({T, 4u, 2u});
    cases.push_back({65u, 32u, 16u});
    cases.push_back({1024u, 32u, 16u});
    size_t bit_pass = 0, bit_total = 0;
    for (const Case& c : cases) {
        const uint32_t T = c.T, Hv = c.hv, Hk = c.hk, Wd = 2 * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf wsr = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), sr = make_buf(SN * 4), orf = make_buf(ON * 2);
        fill_sentinel(sr);
        fill_sentinel(orf);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), wsr.view(), bs.view(), sr.view(), orf.view(), T,
                                      Hv, Hk, false, false);
        }));
        const char* vn[3] = {"prep_p6n", "scan_p6n", "prep_p6n+scan_p6n"};
        Buf sv = make_buf(SN * 4), ov = make_buf(ON * 2);
        for (int v = 0; v < 3; ++v) {
            Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
            fill_sentinel(ws);
            fill_sentinel(sv);
            fill_sentinel(ov);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), sv.view(), ov.view(), T,
                                          Hv, Hk, v != 1, v != 0);
            }));
            const bool ok = same_bytes(sv.as<float>(), sr.as<float>(), SN * 4) &&
                            same_bytes(ov.as<uint16_t>(), orf.as<uint16_t>(), ON * 2) &&
                            count_sentinel_u16(ov.as<uint16_t>(), ON) == 0 && count_sentinel_u32(sv.as<uint32_t>(), SN) == 0;
            ++bit_total;
            bit_pass += ok;
            report(ok, "T=%u Hv=%u Hk=%u %s: out AND FP32 state 0-bit == default norm+prep+scan, 0 sentinels", T, Hv, Hk,
                   vn[v]);
        }
        // sv / ov now hold the full p6n chain (v = 2: prep_p6n + scan_p6n).
        std::vector<double> S(S0.begin(), S0.end()), out;
        out.reserve(ON);
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[160];
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6n out vs FP64 recurrent oracle", T, Hv);
        check_tol(nm, bf16_to_d(ov.as<uint16_t>(), ON), out, tol_out);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6n FP32 state vs FP64 recurrent oracle (G0 {5e-4, 1e-4})", T, Hv);
        check_tol(nm, f32_to_d(sv.as<float>(), SN), S, tol_state);
    }
    info("GDN p6n G0: %zu/%zu 0-bit (case x variant) checks vs the default chain", bit_pass, bit_total);

    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    // State aliasing (state_out == state_in) == separate buffers, bitwise.
    {
        const uint32_t T = 100;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g);
        Buf sa = make_buf_from(S0), sb = make_buf_from(S0), so = make_buf(SN * 4);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        Buf o1 = make_buf(size_t(T) * Hv * kDk * 2), o2 = make_buf(size_t(T) * Hv * kDk * 2);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sa.view(), so.view(), o1.view(), T, Hv,
                                      Hk, true, true);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sb.view(), sb.view(), o2.view(), T, Hv,
                                      Hk, true, true);
        }));
        report(same_bytes(so.as<float>(), sb.as<float>(), SN * 4) &&
                   same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), size_t(T) * Hv * kDk * 2),
               "p6n: state_out aliasing state_in == separate buffers (bitwise)");
    }
    // 64-grid chunked resume (0-bit): cold [0,128) / [0,192) / [0,100) == [0,64) + resumed rest.
    {
        const uint32_t T = 192;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
        const size_t ob = size_t(Hv) * kDk * 2;
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& sin, Buf& sout, Buf& out) -> Status {
            Buf ws = make_buf(nax_gdn_workspace_bytes(n, Hv, Hk));
            return run_frame([&](MetalCommandStream& s) {
                return nax_gdn_p6n_encode(s, bq.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2),
                                          bb.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4),
                                          bg.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4), ws.view(), sin, sout.view(),
                                          out.view(), n, Hv, Hk, true, true);
            });
        };
        Buf s1 = make_buf(SN * 4), o1 = make_buf(64 * ob);
        REQUIRE_OK(run_seg(0, 64, bs0.view(), s1, o1));
        for (const uint32_t total : {128u, 192u, 100u}) {
            Buf sc = make_buf(SN * 4), oc = make_buf(total * ob);
            REQUIRE_OK(run_seg(0, total, bs0.view(), sc, oc));
            Buf s2 = make_buf(SN * 4), o2 = make_buf((total - 64u) * ob);
            REQUIRE_OK(run_seg(64, total - 64u, s1.view(), s2, o2));
            size_t od = 0, sd = 0;
            for (size_t i = 0; i < 64 * ob / 2; ++i) od += oc.as<uint16_t>()[i] != o1.as<uint16_t>()[i];
            for (size_t i = 0; i < (total - 64u) * ob / 2; ++i) od += oc.as<uint16_t>()[64 * ob / 2 + i] != o2.as<uint16_t>()[i];
            for (size_t i = 0; i < SN; ++i) sd += sc.as<uint32_t>()[i] != s2.as<uint32_t>()[i];
            report(od == 0 && sd == 0,
                   "p6n resume_grid_bitwise: cold [0,%u) == [0,64) + resumed [64,%u) (%zu out / %zu state words differ)",
                   total, total, od, sd);
        }
    }

    // Occupancy probe (default scan, one TG per (slice, head)): Hv = Hk = 10 (40 TGs) vs 11 (44 TGs), T = 2048.
    {
        double t_hv[2] = {0, 0};
        for (int i = 0; i < 2; ++i) {
            const uint32_t T = 2048, hv = 10u + uint32_t(i), hk = hv;
            const size_t sn = size_t(hv) * kDk * kDk;
            GdnInputs in = make_gdn_inputs(T, hv, hk, true);
            std::vector<float> S0(sn, 0.01f);
            Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
            Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk)), s1 = make_buf(sn * 4), o1 = make_buf(size_t(T) * hv * kDk * 2);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
            }));
            const Qw4NaxGdnParams p{T, 32u, hv, hk, 2u * hk * kDk + hv * kDk, 2048u, 0, 0};
            auto scan = [&](MetalCommandStream& s) {
                p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                             std::array<BufferView, 4>{ws.view(), bs.view(), s1.view(), o1.view()}, p);
                return Status::Ok();
            };
            t_hv[i] = p6n_time_us(scan, 3, 5);
        }
        info("occupancy probe: default scan T=2048 Hv=10 (40 TGs) %.1f us | Hv=11 (44 TGs) %.1f us -> ratio %.2f "
             "(~1.1 smooth, ~2 = 1 TG/core wave quantization)", t_hv[0], t_hv[1], t_hv[1] / t_hv[0]);
    }

    // Paired micro-ABBA, full Qwen4 geometry Hv = 32, Hk = 16.
    std::printf("\n  -- paired micro-ABBA, Hv=32 Hk=16, cycle 0 dropped, ratio B / A (B = default kernel / chain) --\n");
    for (uint32_t T : {1024u, 2048u, 4096u}) {
        const uint32_t hv = 32, hk = 16;
        const size_t sn = size_t(hv) * kDk * kDk;
        GdnInputs in = make_gdn_inputs(T, hv, hk, true);
        std::vector<float> S0(sn);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk)), s1 = make_buf(sn * 4), o1 = make_buf(size_t(T) * hv * kDk * 2);
        const uint32_t nch = (T + 63u) / 64u;
        const Qw4NaxGdnParams p{T, nch, hv, hk, 2u * hk * kDk + hv * kDk, nch * 64u, 0, 0};
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk);
        }));
        const std::array<BufferView, 3> pb = {bb.view(), bg.view(), ws.view()};
        const std::array<BufferView, 4> sb = {ws.view(), bs.view(), s1.view(), o1.view()};
        auto prep_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, p6n_gdn_pipes().prep, nch, hv, QW4_NAX_GDN_PREP_THREADS, pb, p);
            return Status::Ok();
        };
        auto prep_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS, pb, p);
            return Status::Ok();
        };
        auto scan_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, p6n_gdn_pipes().scan, QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS, sb, p);
            return Status::Ok();
        };
        auto scan_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS, sb, p);
            return Status::Ok();
        };
        auto chain_a = [&](MetalCommandStream& s) {
            return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv, hk,
                                      true, true);
        };
        auto chain_b = [&](MetalCommandStream& s) {
            return nax_gdn_p6n_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv,
                                      hk, false, false);
        };
        const AbbaResult rp = abba(prep_a, prep_b, 6, 3);
        const AbbaResult rs = abba(scan_a, scan_b, 6, 3);
        const AbbaResult rc = abba(chain_a, chain_b, 6, 3);
        char nm[96];
        std::snprintf(nm, sizeof nm, "GDN prep T=%u Hv=32 Hk=16", T);
        print_abba(nm, "prep_p6n", "prep", rp);
        std::snprintf(nm, sizeof nm, "GDN scan T=%u Hv=32 Hk=16", T);
        print_abba(nm, "scan_p6n", "scan", rs);
        std::snprintf(nm, sizeof nm, "GDN norm+prep_p6n+scan_p6n T=%u Hv=32 Hk=16", T);
        print_abba(nm, "p6n", "default", rc);
        report(std::isfinite(rc.a_us) && rc.a_us > 0 && std::isfinite(rc.b_us) && rc.b_us > 0, "GDN p6n ABBA T=%u ran", T);
    }
}

// ---- P6N prefill audit (on demand: `test_qwen4_nax p6n_audit`): QSA sparse kernels and production DQ MoE ----
void test_p6n_audit() {
    std::printf("\n== P6N audit: qw4_attn_prefill_nax_sparse_bq4g8 vs bq32 / bq2g8 (H=16 Hk=2 D=256, real top-512 "
                "selections) and production DynamoQ NAX MoE timing ==\n");
    if (p6m_pipes().ok) {
        std::printf("  -- paired ABBA, cycle 0 dropped, 4 measured cycles x 1 rep, ratio B / A (A = bq4g8) --\n");
        for (uint32_t pos0 : {2048u, 4096u, 6144u, 8192u}) {
            for (uint32_t R : {512u, 1024u, 2048u, 4096u}) {
                if ((pos0 == 4096u || pos0 == 6144u) && R == 4096u) continue;
                KvFixture f = make_kv(pos0 + R, 1);
                kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
                const uint32_t HD = f.H * f.Dh;
                Buf bqg = make_buf_from(make_qg(f, R)), oa = make_buf(size_t(R) * HD * 2), ob = make_buf(size_t(R) * HD * 2);
                Buf sel, cnt;
                std::vector<std::vector<uint32_t>> visible;
                if (!make_selection(pos0, R, sel, cnt, visible)) return;
                const uint64_t t_max_dense = uint64_t(kQsaBudgetGroups) * QW4_QSA_RATIO + 2u;
                const uint32_t n_dense = pos0 > t_max_dense ? 0u : uint32_t(std::min<uint64_t>(R, t_max_dense - pos0 + 1u));
                auto mk = [&](const Buf& o) {
                    AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                    a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                    return a;
                };
                for (P6mSparse b : {P6mSparse::Bq32, P6mSparse::Bq2g8}) {
                    auto run_a = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(oa), P6mSparse::Bq4g8); };
                    auto run_b = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(ob), b); };
                    const AbbaResult r = abba(run_a, run_b, 4, 1);
                    char nm[128];
                    std::snprintf(nm, sizeof nm, "abs [%u,%u) sparse rows %u: bq4g8 vs %s", pos0, pos0 + R, R - n_dense,
                                  p6m_sparse_name(b));
                    print_abba(nm, "bq4g8", p6m_sparse_name(b), r);
                    report(n_dense < R && std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0,
                           "audit %s ran (sparse rows dispatched)", nm);
                }
                {
                    auto run_a = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(oa), P6mSparse::Bq32); };
                    auto run_b = [&](MetalCommandStream& s) { return p6m_attn_encode(s, mk(ob), P6mSparse::Bq2g8); };
                    const AbbaResult r = abba(run_a, run_b, 4, 1);
                    char nm[128];
                    std::snprintf(nm, sizeof nm, "abs [%u,%u) sparse rows %u: bq32 vs bq2g8", pos0, pos0 + R, R - n_dense);
                    print_abba(nm, "bq32", "bq2g8", r);
                    report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "audit %s ran", nm);
                }
            }
        }
    }
    if (K().init_dq_nax(*g_gpu->dev).ok()) {
        const uint32_t E = 256, D = 2048, I = 512;
        DqMoeSet S;
        make_dq_moe(&S, E, D, I, 4, 4, 8, 8, false);
        for (uint32_t T : {1024u, 2048u, 4096u}) {
            const DqMoeRoute r = make_dq_route(T, E, D, D, false, false);
            DqMoeRun R;
            setup_dq_run(&R, S, r, 2);
            auto prod = [&](MetalCommandStream& s) {
                BufferView ys, inv;
                return K().dq_moe_nax(s, R.a, &ys, &inv);
            };
            const double us = p6n_time_us(prod, 2, 5);
            info("production K().dq_moe_nax (scan + bucket + gate_up_gather + down, gu=i4 dn=i8) T=%u E=%u D=%u I=%u: "
                 "%.1f us -> x40 MoE layers %.2f ms", T, E, D, I, us, us * 40e-3);
            report(std::isfinite(us) && us > 0, "dq_moe_nax timing T=%u ran", T);
        }
    } else {
        skip("dq_moe_nax pipelines unavailable");
    }
}

// =========================================================================================================
// P6o: fused HcRead on the NAX (shaders/qwen4/qw4_hc_prefill_nax.metal, Qwen4NaxKernels::hc_read_nax)
//   B (baseline) = the 6-dispatch NAX hc_read of qwen4_graph.cpp (rmsnorm | dense down + IEEE GEMV inj |
//                  qw4_hc_lowrank_act | dense up | qw4_hc_mix(_tap) / qw4_hc_mix(_tap)_wht128), same pinned tile;
//   A (fused)    = rmsnorm | qw4_hc_down_act_nax_* + qw4_hc_inj_act_nax_p6o | qw4_hc_up_mix_nax_*.
//   G0: a / inj / x_in / tap 0-bit vs B; FP64 oracle {8e-3, 4e-3} (x_in, inj); xt vs FP64 WHT of x_in {8e-3, 1e-3}
//   + bit-identical share vs the IEEE xt; NaN sentinels (rows >= M, tap gaps untouched); rollback path == B.
//   ABBA: GPU (command-buffer) and host wall time per call, cycle 0 dropped, ratio B / A (> 1 => fused faster).
// =========================================================================================================
struct P6oHcW {
    uint32_t D = 2048, HC = 4, RANK = 256, W = 8192;
    std::vector<uint16_t> h_down, h_up, h_inj;
    std::vector<uint32_t> h_signs;
    Buf w_norm, w_down, w_up, w_inj, signs;
};

struct P6oHcOut {
    Buf normed, a, d, u, inj_raw, x_in, inj, tap, xt, ws;
};

struct P6oHcCase {
    uint32_t     m;
    bool         inj;
    uint32_t     tap_stride; // 0 => no tap
    bool         wht;
    uint32_t     sign_mode;
    bool         xt_bf16;
    NaxDenseTile tile;
};

constexpr uint32_t kP6oGuardRows = 3;

uint64_t p6o_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

constexpr uint64_t kP6oSeed = 0x5EED0F0CA11ULL;

P6oHcOut p6o_alloc_out(const P6oHcW& w, uint32_t M, uint32_t tap_stride) {
    const uint64_t R = M + kP6oGuardRows;
    P6oHcOut o;
    o.normed = make_buf(R * w.W * 2);
    o.a = make_buf(R * w.RANK * 2);
    o.d = make_buf(R * w.RANK * 2);
    o.u = make_buf(R * w.W * 2);
    o.inj_raw = make_buf(R * w.HC * 2);
    o.x_in = make_buf(R * w.D * 2);
    o.inj = make_buf(R * w.HC * 2);
    o.tap = make_buf(R * std::max(tap_stride, w.D) * 2);
    o.xt = make_buf(R * w.D * 4);
    o.ws = make_buf(nax_hc_read_workspace_bytes(uint32_t(R), w.RANK, NaxDenseTile::T16x64));
    for (const Buf* b : {&o.normed, &o.a, &o.d, &o.u, &o.inj_raw, &o.x_in, &o.inj, &o.tap, &o.xt, &o.ws}) {
        fill_sentinel(*b);
    }
    return o;
}

NaxHcReadArgs p6o_args(const P6oHcW& w, const Buf& x, const P6oHcOut& o, const P6oHcCase& c) {
    NaxHcReadArgs a{};
    a.x = x.view(); a.w_norm = w.w_norm.view(); a.w_down = w.w_down.view(); a.w_up = w.w_up.view();
    a.w_inj = w.w_inj.view(); a.normed = o.normed.view(); a.a = o.a.view(); a.x_in = o.x_in.view();
    a.inj = o.inj.view(); a.d = o.d.view(); a.u = o.u.view(); a.inj_raw = o.inj_raw.view(); a.ws = o.ws.view();
    if (c.tap_stride != 0) {
        a.tap = o.tap.view();
        a.tap_stride = c.tap_stride;
    }
    a.wht = c.wht; a.xt = o.xt.view(); a.sign_bits = w.signs.view(); a.sign_mode = c.sign_mode; a.seed = kP6oSeed;
    a.xt_bf16 = c.xt_bf16;
    a.rows = c.m; a.d_model = w.D; a.hc_count = w.HC; a.rank = w.RANK; a.has_inj = c.inj; a.tile = c.tile;
    return a;
}

// The 6-dispatch NAX hc_read exactly as qwen4_graph.cpp (Impl::hc_read, use_nax branch) encodes it.
Status p6o_enc_base(MetalCommandStream& s, const P6oHcW& w, const Buf& x, const P6oHcOut& o, const P6oHcCase& c) {
    const uint32_t M = c.m;
    RmsNormArgs n{};
    n.x = x.view(); n.w = w.w_norm.view(); n.y = o.normed.view(); n.rows = M; n.n_seg = w.HC; n.seg_len = w.D;
    n.w_len = w.W; n.add_one = true;
    TRY_ST(K().rmsnorm(s, n));
    bar(s);
    NaxDenseGemmArgs g{};
    g.x = o.normed.view(); g.w = w.w_down.view(); g.y = o.d.view(); g.m = M; g.n = w.RANK; g.k = w.W; g.tile = c.tile;
    TRY_ST(N().dense_gemm(s, g));
    if (c.inj) {
        Bf16GemvArgs gi{};
        gi.x = o.normed.view(); gi.w = w.w_inj.view(); gi.y = o.inj_raw.view(); gi.rows = M; gi.n = w.HC; gi.k = w.W;
        TRY_ST(K().bf16_gemv(s, gi));
    }
    bar(s);
    HcLowrankActArgs la{};
    la.d = o.d.view(); la.a = o.a.view(); la.inj_raw = o.inj_raw.view(); la.inj = o.inj.view();
    la.rows = M; la.rank = w.RANK; la.hc_count = w.HC; la.has_inj = c.inj;
    TRY_ST(K().hc_lowrank_act(s, la));
    bar(s);
    NaxDenseGemmArgs u{};
    u.x = o.a.view(); u.w = w.w_up.view(); u.y = o.u.view(); u.m = M; u.n = w.W; u.k = w.RANK; u.tile = c.tile;
    TRY_ST(N().dense_gemm(s, u));
    bar(s);
    if (c.wht) {
        HcMixWhtArgs wa{};
        wa.normed = o.normed.view(); wa.u = o.u.view(); wa.sign_bits = w.signs.view(); wa.x_in = o.x_in.view();
        wa.xt = o.xt.view(); wa.rows = M; wa.d_model = w.D; wa.hc_count = w.HC; wa.sign_mode = c.sign_mode;
        wa.seed = kP6oSeed; wa.out_bf16 = c.xt_bf16;
        if (c.tap_stride != 0) {
            wa.tap = o.tap.view();
            wa.tap_stride = c.tap_stride;
        }
        return K().hc_mix_wht128(s, wa);
    }
    HcMixArgs mx{};
    mx.normed = o.normed.view(); mx.u = o.u.view(); mx.x_in = o.x_in.view(); mx.rows = M; mx.d_model = w.D;
    mx.hc_count = w.HC;
    if (c.tap_stride != 0) {
        mx.tap = o.tap.view();
        mx.tap_stride = c.tap_stride;
    }
    return K().hc_mix(s, mx);
}

Status p6o_enc_fused(MetalCommandStream& s, const P6oHcW& w, const Buf& x, const P6oHcOut& o, const P6oHcCase& c) {
    return N().hc_read_nax(s, K(), p6o_args(w, x, o, c));
}

P6oHcW p6o_make_weights() {
    P6oHcW w;
    w.h_down = rand_bf16(size_t(w.RANK) * w.W, -0.03f, 0.03f);
    w.h_up = rand_bf16(size_t(w.W) * w.RANK, -0.25f, 0.25f);
    w.h_inj = rand_bf16(size_t(w.HC) * w.W, -0.03f, 0.03f);
    w.h_signs.resize(w.D / 32);
    for (auto& v : w.h_signs) v = uint32_t(g_rng());
    w.w_norm = make_buf_from(rand_bf16(w.W, -0.3f, 0.3f));
    w.w_down = make_buf_from(w.h_down);
    w.w_up = make_buf_from(w.h_up);
    w.w_inj = make_buf_from(w.h_inj);
    w.signs = make_buf_from(w.h_signs);
    return w;
}

// FP64 oracle of one row from the (shared, bitwise-checked) normed row: returns x_in [D] and inj [HC].
void p6o_oracle_row(const P6oHcW& w, const uint16_t* nrow, std::vector<double>* x_ref, std::vector<double>* inj_ref) {
    const uint32_t D = w.D, HC = w.HC, RK = w.RANK, W = w.W;
    const float hc = float(HC);
    std::vector<double> nd(W);
    for (uint32_t k = 0; k < W; ++k) nd[k] = bf2f(nrow[k]);
    std::vector<double> a(RK);
    for (uint32_t j = 0; j < RK; ++j) {
        const uint16_t* wr = w.h_down.data() + size_t(j) * W;
        double s = 0;
        for (uint32_t k = 0; k < W; ++k) s += nd[k] * bf2f(wr[k]);
        const float q = rA(float(rAd(s)) / hc);
        a[j] = rA(float(silu_d(q)));
    }
    inj_ref->assign(HC, 0.0);
    for (uint32_t t = 0; t < HC; ++t) {
        const uint16_t* wr = w.h_inj.data() + size_t(t) * W;
        double s = 0;
        for (uint32_t k = 0; k < W; ++k) s += nd[k] * bf2f(wr[k]);
        const float q = rA(float(rAd(s)) / hc);
        (*inj_ref)[t] = rA(2.0f * rA(float(sigmoid_d(q))));
    }
    x_ref->assign(D, 0.0);
    for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < HC; ++s) {
            const uint16_t* wr = w.h_up.data() + size_t(s * D + d) * RK;
            double u = 0;
            for (uint32_t j = 0; j < RK; ++j) u += a[j] * bf2f(wr[j]);
            const float mm = rA(float(sigmoid_d(rAd(u))));
            acc += rA(mm * float(nd[s * D + d]));
        }
        (*x_ref)[d] = rA(acc / hc);
    }
}

// FP64 unnormalized signed WHT-128 of one BF16 row (sign_mode 1: bits, 2: seeded splitmix64).
void p6o_wht_ref(const P6oHcW& w, const uint16_t* xrow, uint32_t sign_mode, std::vector<double>* out) {
    out->assign(w.D, 0.0);
    for (uint32_t b0 = 0; b0 < w.D; b0 += 128) {
        double v[128];
        for (uint32_t i = 0; i < 128; ++i) {
            const uint32_t idx = b0 + i;
            uint32_t sb = 0;
            if (sign_mode == 1) sb = (w.h_signs[idx >> 5] >> (idx & 31u)) & 1u;
            if (sign_mode == 2) sb = uint32_t(p6o_splitmix64(kP6oSeed + idx) >> 63);
            v[i] = sb ? -double(bf2f(xrow[idx])) : double(bf2f(xrow[idx]));
        }
        for (uint32_t h = 1; h < 128; h <<= 1) {
            for (uint32_t i = 0; i < 128; ++i) {
                if ((i & h) == 0) {
                    const double x0 = v[i], x1 = v[i | h];
                    v[i] = x0 + x1;
                    v[i | h] = x0 - x1;
                }
            }
        }
        for (uint32_t i = 0; i < 128; ++i) (*out)[b0 + i] = v[i];
    }
}

// Rows [0, M) fully written (no sentinel) and rows [M, M + guard) untouched, for a [rows, stride] BF16 buffer
// whose first `width` columns are written.
bool p6o_sentinels_ok(const Buf& b, uint32_t M, uint32_t stride, uint32_t width, size_t* holes, size_t* stray) {
    const uint16_t* p = b.as<uint16_t>();
    *holes = 0;
    *stray = 0;
    for (uint32_t r = 0; r < M + kP6oGuardRows; ++r) {
        for (uint32_t c = 0; c < stride; ++c) {
            const bool sent = p[size_t(r) * stride + c] == 0xFFFFu;
            const bool written = r < M && c < width;
            if (written && sent) ++*holes;
            if (!written && !sent) ++*stray;
        }
    }
    return *holes == 0 && *stray == 0;
}

const char* p6o_tile_name(NaxDenseTile t) { return t == NaxDenseTile::T16x64 ? "16x64" : "64x64"; }

void p6o_case_name(const P6oHcCase& c, char* nm, size_t n) {
    std::snprintf(nm, n, "M=%u tile=%s inj=%d tap=%u wht=%d%s", c.m, p6o_tile_name(c.tile), int(c.inj), c.tap_stride,
                  int(c.wht), c.wht ? (c.sign_mode == 1 ? " s1" : " s2") : "");
}

struct P6oAcc {
    uint32_t m;
    double x_rel, x_abs, inj_rel, inj_abs, xt_rel, xt_abs;
    bool bit_ok;
};

void p6o_run_case(const P6oHcW& w, const P6oHcCase& c, std::vector<P6oAcc>* accs) {
    char nm[160];
    p6o_case_name(c, nm, sizeof nm);
    const uint32_t M = c.m, D = w.D, HC = w.HC, W = w.W;
    Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * W, -2.0f, 2.0f));
    P6oHcOut ob = p6o_alloc_out(w, M, c.tap_stride), of = p6o_alloc_out(w, M, c.tap_stride),
             orb = p6o_alloc_out(w, M, c.tap_stride);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_base(s, w, x, ob, c); }));
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_fused(s, w, x, of, c); }));
    {
        OptsGuard og;
        Qwen4NaxOpts o = N().opts();
        o.p6o_hc_nax = false;
        N().set_opts(o);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_fused(s, w, x, orb, c); }));
    }
    const size_t nx = size_t(M) * D;
    // T16x64 runs the split-K down (tolerance-exact); with p6o_hc_splitk off it must be 0-bit like T64x64.
    const bool splitk = c.tile == NaxDenseTile::T16x64;
    if (splitk) {
        P6oHcOut on = p6o_alloc_out(w, M, c.tap_stride);
        {
            OptsGuard og;
            Qwen4NaxOpts o = N().opts();
            o.p6o_hc_splitk = false;
            N().set_opts(o);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_fused(s, w, x, on, c); }));
        }
        bool nb = same_bytes(on.x_in.as<uint16_t>(), ob.x_in.as<uint16_t>(), nx * 2) &&
                  same_bytes(on.a.as<uint16_t>(), ob.a.as<uint16_t>(), size_t(M) * w.RANK * 2);
        if (c.inj) nb = nb && same_bytes(on.inj.as<uint16_t>(), ob.inj.as<uint16_t>(), size_t(M) * HC * 2);
        if (c.tap_stride != 0) {
            nb = nb && same_bytes(on.tap.as<uint16_t>(), ob.tap.as<uint16_t>(), size_t(M) * c.tap_stride * 2);
        }
        report(nb, "p6o %s: fused with p6o_hc_splitk = false (single-pass 16x64 down) == 6-dispatch chain bitwise", nm);
        // Split-K a vs the single-pass a: tolerance (FP32 partial-sum order only).
        const std::vector<double> ga = bf16_to_d(of.a.as<uint16_t>(), size_t(M) * w.RANK);
        const std::vector<double> ra = bf16_to_d(ob.a.as<uint16_t>(), size_t(M) * w.RANK);
        const BitCmp bs = cmp_bf16(of.a.as<uint16_t>(), ob.a.as<uint16_t>(), size_t(M) * w.RANK);
        const TolResult ta = measure_tol(ga, ra, Tol{8e-3, 4e-3});
        report(ta.ok, "p6o %s: split-K a vs single-pass a: max_abs=%.3e rel_l2=%.3e (%zu/%zu bit-identical)", nm,
               ta.max_err, ta.rel, size_t(M) * w.RANK - bs.mism, size_t(M) * w.RANK);
    }

    // 0-bit vs the 6-dispatch chain (T64x64; T16x64 split-K: inj / normed only, the rest is tolerance-checked).
    const BitCmp bn = cmp_bf16(of.normed.as<uint16_t>(), ob.normed.as<uint16_t>(), size_t(M) * W);
    const BitCmp ba = cmp_bf16(of.a.as<uint16_t>(), ob.a.as<uint16_t>(), size_t(M) * w.RANK);
    const BitCmp bx = cmp_bf16(of.x_in.as<uint16_t>(), ob.x_in.as<uint16_t>(), nx);
    const BitCmp bi = c.inj ? cmp_bf16(of.inj.as<uint16_t>(), ob.inj.as<uint16_t>(), size_t(M) * HC) : BitCmp{};
    BitCmp bt{};
    if (c.tap_stride != 0) {
        bt = cmp_bf16(of.tap.as<uint16_t>(), ob.tap.as<uint16_t>(), size_t(M) * c.tap_stride);
    }
    const bool bit_ok = bn.mism == 0 && ba.mism == 0 && bx.mism == 0 && bi.mism == 0 && bt.mism == 0;
    if (splitk) {
        report(bn.mism == 0 && bi.mism == 0, "p6o %s: split-K fused: normed / inj == 6-dispatch chain bitwise; "
                                              "a %zu, x_in %zu, tap %zu BF16 mismatches (max %d ULP; tolerance-checked)",
               nm, ba.mism, bx.mism, bt.mism, std::max({ba.max_ulp, bx.max_ulp, bt.max_ulp}));
        if (c.tap_stride != 0) {
            bool tap_same = true;
            for (uint32_t r = 0; r < M; ++r) {
                tap_same = tap_same && same_bytes(of.tap.as<uint16_t>() + size_t(r) * c.tap_stride,
                                                  of.x_in.as<uint16_t>() + size_t(r) * D, size_t(D) * 2);
            }
            report(tap_same, "p6o %s: tap rows == x_in rows bitwise", nm);
        }
    } else {
        report(bit_ok, "p6o %s: fused == 6-dispatch NAX chain bitwise (normed %zu, a %zu, inj %zu, x_in %zu, tap %zu "
                       "mismatches; max %d ULP)", nm, bn.mism, ba.mism, bi.mism, bx.mism, bt.mism,
               std::max({ba.max_ulp, bi.max_ulp, bx.max_ulp, bt.max_ulp}));
    }

    // Rollback (DYNAMO_NO_P6O_HC_NAX) path == the explicit 6-dispatch chain.
    {
        bool rb = same_bytes(orb.x_in.as<uint16_t>(), ob.x_in.as<uint16_t>(), nx * 2) &&
                  same_bytes(orb.a.as<uint16_t>(), ob.a.as<uint16_t>(), size_t(M) * w.RANK * 2);
        if (c.inj) rb = rb && same_bytes(orb.inj.as<uint16_t>(), ob.inj.as<uint16_t>(), size_t(M) * HC * 2);
        if (c.tap_stride != 0) {
            rb = rb && same_bytes(orb.tap.as<uint16_t>(), ob.tap.as<uint16_t>(), size_t(M) * c.tap_stride * 2);
        }
        if (c.wht) {
            rb = rb && same_bytes(orb.xt.as<uint8_t>(), ob.xt.as<uint8_t>(), nx * (c.xt_bf16 ? 2 : 4));
        }
        report(rb, "p6o %s: rollback hc_read_nax (p6o_hc_nax = false) == explicit 6-dispatch chain bitwise", nm);
    }

    // Sentinels: written rows complete, guard rows / tap gaps untouched.
    {
        size_t h = 0, st = 0;
        bool ok = p6o_sentinels_ok(of.x_in, M, D, D, &h, &st);
        size_t h2 = 0, st2 = 0, h3 = 0, st3 = 0, h4 = 0, st4 = 0;
        ok = p6o_sentinels_ok(of.a, M, w.RANK, w.RANK, &h2, &st2) && ok;
        if (c.inj) ok = p6o_sentinels_ok(of.inj, M, HC, HC, &h3, &st3) && ok;
        if (c.tap_stride != 0) ok = p6o_sentinels_ok(of.tap, M, c.tap_stride, D, &h4, &st4) && ok;
        size_t h5 = 0, st5 = 0;
        if (c.wht && c.xt_bf16) ok = p6o_sentinels_ok(of.xt, M, D, D, &h5, &st5) && ok;
        if (c.wht && !c.xt_bf16) {
            const uint32_t* p = of.xt.as<uint32_t>();
            for (size_t i = 0; i < size_t(M + kP6oGuardRows) * D; ++i) {
                const bool sent = p[i] == 0xFFFFFFFFu;
                if (i < nx && sent) ++h5;
                if (i >= nx && !sent) ++st5;
            }
            ok = ok && h5 == 0 && st5 == 0;
        }
        report(ok, "p6o %s: outputs complete, rows >= M / tap gaps untouched (holes x %zu a %zu inj %zu tap %zu xt %zu; "
                   "stray %zu %zu %zu %zu %zu)", nm, h, h2, h3, h4, h5, st, st2, st3, st4, st5);
    }

    // FP64 oracle (all rows for M <= 128, else 128 spread rows incl. first / last).
    std::vector<uint32_t> rows;
    if (M <= 128) {
        for (uint32_t r = 0; r < M; ++r) rows.push_back(r);
    } else {
        for (uint32_t i = 0; i < 128; ++i) rows.push_back(uint32_t((uint64_t(i) * (M - 1)) / 127));
    }
    std::vector<double> gx, rx, gi, ri, xr, ir;
    const uint16_t* nrm = of.normed.as<uint16_t>();
    for (uint32_t r : rows) {
        p6o_oracle_row(w, nrm + size_t(r) * W, &xr, &ir);
        for (uint32_t d = 0; d < D; ++d) {
            gx.push_back(bf2f(of.x_in.as<uint16_t>()[size_t(r) * D + d]));
            rx.push_back(xr[d]);
        }
        if (c.inj) {
            for (uint32_t t = 0; t < HC; ++t) {
                gi.push_back(bf2f(of.inj.as<uint16_t>()[size_t(r) * HC + t]));
                ri.push_back(ir[t]);
            }
        }
    }
    char what[224];
    std::snprintf(what, sizeof what, "p6o %s: x_in vs FP64 oracle (%zu rows)", nm, rows.size());
    const TolResult tx = measure_tol(gx, rx, Tol{8e-3, 4e-3});
    report(tx.ok, "%s: max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim 4e-3) nonfinite=%zu", what, tx.max_err, tx.lim, tx.rel,
           tx.nonfinite);
    TolResult ti{};
    if (c.inj) {
        std::snprintf(what, sizeof what, "p6o %s: inj vs FP64 oracle", nm);
        ti = measure_tol(gi, ri, Tol{8e-3, 4e-3});
        report(ti.ok, "%s: max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim 4e-3)", what, ti.max_err, ti.lim, ti.rel);
    }
    TolResult tw{};
    if (c.wht) {
        std::vector<double> gw, rw, wr;
        size_t same = 0;
        for (uint32_t r = 0; r < M; ++r) {
            p6o_wht_ref(w, of.x_in.as<uint16_t>() + size_t(r) * D, c.sign_mode, &wr);
            for (uint32_t d = 0; d < D; ++d) {
                const size_t i = size_t(r) * D + d;
                if (c.xt_bf16) {
                    gw.push_back(bf2f(of.xt.as<uint16_t>()[i]));
                    rw.push_back(rAd(wr[d]));
                    same += of.xt.as<uint16_t>()[i] == ob.xt.as<uint16_t>()[i];
                } else {
                    gw.push_back(of.xt.as<float>()[i]);
                    rw.push_back(wr[d]);
                    same += of.xt.as<uint32_t>()[i] == ob.xt.as<uint32_t>()[i];
                }
            }
        }
        tw = measure_tol(gw, rw, Tol{8e-3, 1e-3});
        report(tw.ok, "p6o %s: xt (%s) vs FP64 signed WHT-128 of x_in: max_abs=%.3e (lim %.3e) rel_l2=%.3e (lim 1e-3); "
                      "%zu/%zu (%.3f%%) bit-identical to the IEEE qw4_hc_mix_wht128 xt", nm, c.xt_bf16 ? "bf16" : "f32",
               tw.max_err, tw.lim, tw.rel, same, nx, 100.0 * double(same) / double(nx));
    }
    accs->push_back({M, tx.rel, tx.max_err, ti.rel, ti.max_err, tw.rel, tw.max_err, bit_ok});

    // Row invariance (cold == resumed): the first rows of a longer pass are bit-identical to a shorter pass.
    if (M >= 9 && !c.wht) {
        const uint32_t M2 = M + (splitk ? 7u : 37u);
        Buf x2 = make_buf(size_t(M2 + kP6oGuardRows) * W * 2);
        std::memcpy(x2.as<uint16_t>(), x.as<uint16_t>(), size_t(M) * W * 2);
        const std::vector<uint16_t> extra = rand_bf16(size_t(M2 + kP6oGuardRows - M) * W, -2.0f, 2.0f);
        std::memcpy(x2.as<uint16_t>() + size_t(M) * W, extra.data(), extra.size() * 2);
        P6oHcCase c2 = c;
        c2.m = M2;
        P6oHcOut o2 = p6o_alloc_out(w, M2, c.tap_stride);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_fused(s, w, x2, o2, c2); }));
        bool same = same_bytes(o2.x_in.as<uint16_t>(), of.x_in.as<uint16_t>(), nx * 2);
        if (c.inj) same = same && same_bytes(o2.inj.as<uint16_t>(), of.inj.as<uint16_t>(), size_t(M) * HC * 2);
        report(same, "p6o %s: rows [0, %u) of an M = %u pass == the M = %u pass bitwise (row invariance)", nm, M, M2, M);
    }
}

struct P6oAbba {
    AbbaResult gpu;
    double a_wall = 0, b_wall = 0, wall = 0, w_min = 0, w_max = 0;
};

// Paired ABBA recording GPU command-buffer time AND host wall time (begin_frame .. commit + wait) per call.
template <typename FA, typename FB>
P6oAbba p6o_abba(FA&& enc_a, FB&& enc_b, uint32_t cycles, uint32_t reps) {
    auto time_one = [&](auto& enc, double* wall) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        const Status st = run_frame([&](MetalCommandStream& s) {
            for (uint32_t i = 0; i < reps; ++i) {
                TRY_ST(enc(s));
                bar(s);
            }
            return Status::Ok();
        });
        const auto t1 = std::chrono::steady_clock::now();
        *wall = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps);
        if (!st.ok()) {
            report(false, "p6o abba: %s", st.message.c_str());
            return NAN;
        }
        return g_gpu->stream->last_gpu_duration_us() / double(reps);
    };
    std::vector<double> as, bs, rs, aw, bw, rw;
    for (uint32_t c = 0; c < cycles + 1; ++c) {
        double wa1 = 0, wb1 = 0, wb2 = 0, wa2 = 0;
        const double a1 = time_one(enc_a, &wa1);
        const double b1 = time_one(enc_b, &wb1);
        const double b2 = time_one(enc_b, &wb2);
        const double a2 = time_one(enc_a, &wa2);
        if (c == 0) continue;
        as.push_back(0.5 * (a1 + a2));
        bs.push_back(0.5 * (b1 + b2));
        rs.push_back(bs.back() / as.back());
        aw.push_back(0.5 * (wa1 + wa2));
        bw.push_back(0.5 * (wb1 + wb2));
        rw.push_back(bw.back() / aw.back());
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? NAN : v[v.size() / 2];
    };
    P6oAbba r;
    r.gpu = AbbaResult{med(as), med(bs), med(rs), *std::min_element(rs.begin(), rs.end()),
                       *std::max_element(rs.begin(), rs.end())};
    r.a_wall = med(aw);
    r.b_wall = med(bw);
    r.wall = med(rw);
    r.w_min = *std::min_element(rw.begin(), rw.end());
    r.w_max = *std::max_element(rw.begin(), rw.end());
    return r;
}

// Direct encode of one P6o kernel (stage profile).
template <size_t NB>
void p6o_dispatch(MetalCommandStream& s, NaxKernel k, uint32_t gx, uint32_t gy, uint32_t tx,
                  const std::array<BufferView, NB>& b, const Qw4HcNaxParams& p) {
    s.dispatch_threadgroups(N().pipeline(k), gx, gy, 1, tx, 1, 1, b.data(), static_cast<uint32_t>(NB), &p,
                            static_cast<uint32_t>(sizeof(p)), 0);
}

Qw4HcNaxParams p6o_params(const P6oHcW& w, uint32_t M, uint32_t tap_stride) {
    Qw4HcNaxParams p{};
    p.m = M; p.d_model = w.D; p.hc_count = w.HC; p.rank = w.RANK; p.n_stride = w.W; p.a_stride = w.RANK;
    p.out_stride = w.D; p.tap_stride = tap_stride; p.inj_stride = w.HC; p.sign_mode = 1; p.seed_lo = 0; p.seed_hi = 0;
    p.xt_bf16 = 1; p.xt_stride = w.D;
    const uint32_t tm = (M + (M <= 16 ? 15u : 63u)) / (M <= 16 ? 16u : 64u);
    p.swz_log = tm >= 8u ? 3u : (tm >= 4u ? 2u : 0u);
    return p;
}

// On demand (`test_qwen4_nax p6o_hc_prof`): per-stage GPU time of the two HcRead chains.
void test_p6o_hc_profile() {
    std::printf("\n== P6o HcRead stage profile (GPU us per dispatch, median of 5) ==\n");
    const P6oHcW w = p6o_make_weights();
    std::printf("  %6s | %8s %8s %8s %8s %8s %8s %8s | %8s %8s %8s %8s %8s %8s\n", "M", "B norm", "B down", "B inj",
                "B act", "B up", "B mix", "B mixW", "A down", "A dnSK16", "A inj", "A dn+inj", "A up", "A upW");
    for (uint32_t M : {4u, 8u, 16u, 64u, 1024u, 2048u}) {
        const NaxDenseTile tile = M <= 16 ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64;
        const bool t16 = tile == NaxDenseTile::T16x64;
        const uint32_t bm = t16 ? 16u : 64u, tm = (M + bm - 1) / bm;
        const P6oHcCase c{M, true, 2048 + 64, true, 1, true, tile};
        Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * w.W, -2.0f, 2.0f));
        P6oHcOut o = p6o_alloc_out(w, M, c.tap_stride);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return p6o_enc_base(s, w, x, o, c); }));
        const Qw4HcNaxParams p = p6o_params(w, M, c.tap_stride);
        const uint32_t reps = M <= 64 ? 20u : 4u;
        auto T = [&](auto&& f) { return p6n_time_us(f, reps, 5); };
        const double b_norm = T([&](MetalCommandStream& s) {
            RmsNormArgs n{};
            n.x = x.view(); n.w = w.w_norm.view(); n.y = o.normed.view(); n.rows = M; n.n_seg = w.HC; n.seg_len = w.D;
            n.w_len = w.W;
            return K().rmsnorm(s, n);
        });
        const double b_down = T([&](MetalCommandStream& s) {
            NaxDenseGemmArgs g{};
            g.x = o.normed.view(); g.w = w.w_down.view(); g.y = o.d.view(); g.m = M; g.n = w.RANK; g.k = w.W; g.tile = tile;
            return N().dense_gemm(s, g);
        });
        const double b_inj = T([&](MetalCommandStream& s) {
            Bf16GemvArgs gi{};
            gi.x = o.normed.view(); gi.w = w.w_inj.view(); gi.y = o.inj_raw.view(); gi.rows = M; gi.n = w.HC; gi.k = w.W;
            return K().bf16_gemv(s, gi);
        });
        const double b_act = T([&](MetalCommandStream& s) {
            HcLowrankActArgs la{};
            la.d = o.d.view(); la.a = o.a.view(); la.inj_raw = o.inj_raw.view(); la.inj = o.inj.view();
            la.rows = M; la.rank = w.RANK; la.hc_count = w.HC;
            return K().hc_lowrank_act(s, la);
        });
        const double b_up = T([&](MetalCommandStream& s) {
            NaxDenseGemmArgs u{};
            u.x = o.a.view(); u.w = w.w_up.view(); u.y = o.u.view(); u.m = M; u.n = w.W; u.k = w.RANK; u.tile = tile;
            return N().dense_gemm(s, u);
        });
        const double b_mix = T([&](MetalCommandStream& s) {
            HcMixArgs mx{};
            mx.normed = o.normed.view(); mx.u = o.u.view(); mx.x_in = o.x_in.view(); mx.rows = M; mx.d_model = w.D;
            mx.hc_count = w.HC;
            return K().hc_mix(s, mx);
        });
        const double b_mixw = T([&](MetalCommandStream& s) {
            HcMixWhtArgs wa{};
            wa.normed = o.normed.view(); wa.u = o.u.view(); wa.sign_bits = w.signs.view(); wa.x_in = o.x_in.view();
            wa.xt = o.xt.view(); wa.rows = M; wa.d_model = w.D; wa.hc_count = w.HC; wa.sign_mode = 1; wa.out_bf16 = true;
            wa.tap = o.tap.view(); wa.tap_stride = c.tap_stride;
            return K().hc_mix_wht128(s, wa);
        });
        const std::array<BufferView, 3> bd = {o.normed.view(), w.w_down.view(), o.a.view()};
        const std::array<BufferView, 3> bi = {o.normed.view(), w.w_inj.view(), o.inj.view()};
        const NaxKernel kd = t16 ? NaxKernel::HcDownAct16x64 : NaxKernel::HcDownAct64x64;
        const double a_down = T([&](MetalCommandStream& s) {
            p6o_dispatch(s, kd, w.RANK / 64u, tm, 128u, bd, p);
            return Status::Ok();
        });
        Qw4HcNaxParams pk = p;
        pk.splitk = kHcNaxDownSplitK16;
        const std::array<BufferView, 3> bk = {o.normed.view(), w.w_down.view(), o.ws.view()};
        const double a_part = T([&](MetalCommandStream& s) {
            s.dispatch_threadgroups(N().pipeline(NaxKernel::HcDownPart16x64), w.RANK / 64u, (M + 15) / 16, pk.splitk, 128,
                                    1, 1, bk.data(), 3u, &pk, sizeof(pk), 0);
            return Status::Ok();
        });
        const bool r1 = M <= kHcNaxSmallRows;
        const NaxKernel ki = r1 ? NaxKernel::HcInjActR1 : NaxKernel::HcInjAct;
        const uint32_t gi = r1 ? M : (M + kHcNaxInjRows - 1) / kHcNaxInjRows;
        const double a_inj = T([&](MetalCommandStream& s) {
            p6o_dispatch(s, ki, gi, 1, w.HC * 32u, bi, p);
            return Status::Ok();
        });
        const double a_dninj = T([&](MetalCommandStream& s) {
            if (t16) {
                s.dispatch_threadgroups(N().pipeline(NaxKernel::HcDownPart16x64), w.RANK / 64u, (M + 15) / 16, pk.splitk,
                                        128, 1, 1, bk.data(), 3u, &pk, sizeof(pk), 0);
            } else {
                p6o_dispatch(s, kd, w.RANK / 64u, tm, 128u, bd, p);
            }
            p6o_dispatch(s, ki, gi, 1, w.HC * 32u, bi, p);
            return Status::Ok();
        });
        const std::array<BufferView, 8> bu = {o.a.view(), w.w_up.view(), o.normed.view(), o.x_in.view(),
                                              o.tap.view(), w.signs.view(), o.xt.view(), t16 ? o.ws.view() : o.normed.view()};
        const bool u16 = M <= kHcNaxSmallRows;
        const uint32_t ubm = u16 ? kHcNaxUpBm16 : kHcNaxUpBm64, utm = (M + ubm - 1) / ubm;
        const uint32_t uthr = u16 ? kHcNaxUpThreads16 : kHcNaxUpThreads64;
        Qw4HcNaxParams pu = p;
        pu.swz_log = utm >= 8u ? 3u : (utm >= 4u ? 2u : 0u);
        pu.splitk = t16 ? kHcNaxDownSplitK16 : 1u; // T16x64: time the split-K reduce prologue too
        const double a_up = T([&](MetalCommandStream& s) {
            p6o_dispatch(s, u16 ? NaxKernel::HcUpMix16x64 : NaxKernel::HcUpMix64x64, w.D / 128u, utm, uthr, bu, pu);
            return Status::Ok();
        });
        const double a_upw = T([&](MetalCommandStream& s) {
            p6o_dispatch(s, u16 ? NaxKernel::HcUpMix16x64TapWht : NaxKernel::HcUpMix64x64TapWht, w.D / 128u, utm, uthr,
                         bu, pu);
            return Status::Ok();
        });
        std::printf("  %6u | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f\n", M, b_norm,
                    b_down, b_inj, b_act, b_up, b_mix, b_mixw, a_down, a_part, a_inj, a_dninj, a_up, a_upw);
        report(std::isfinite(a_up) && a_up > 0, "p6o profile M=%u ran", M);
    }
}

void test_p6o_hc_nax() {
    std::printf("\n== P6o: fused HcRead NAX (qw4_hc_down_act_nax / qw4_hc_inj_act_nax_p6o / qw4_hc_up_mix_nax) vs the "
                "6-dispatch NAX hc_read: 0-bit, FP64 oracle, sentinels, rollback, paired ABBA ==\n");
    OptsGuard og; // the fused chain is exercised regardless of DYNAMO_NO_P6O_HC_NAX
    {
        Qwen4NaxOpts o = N().opts();
        o.p6o_hc_nax = true;
        N().set_opts(o);
    }
    const P6oHcW w = p6o_make_weights();
    const auto tile_for = [](uint32_t m) { return m <= 16u ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64; };
    std::vector<P6oHcCase> cases;
    for (uint32_t m : {8u, 9u, 12u, 16u, 64u, 100u, 1024u, 2048u}) {
        cases.push_back({m, true, 0, false, 0, true, tile_for(m)});                       // attn / mlp HcRead
        cases.push_back({m, true, 2048 + 64, true, (m & 1u) ? 2u : 1u, true, tile_for(m)}); // DynamoQ + AttnNext tap
    }
    cases.push_back({9, false, 0, false, 0, true, NaxDenseTile::T16x64});        // final mixer (no inj)
    cases.push_back({12, true, 2048 + 4, false, 0, true, NaxDenseTile::T16x64}); // tap stride % 8 != 0 (masked path)
    cases.push_back({100, true, 2048 + 8, false, 0, true, NaxDenseTile::T64x64}); // ragged 64x64 + tap
    cases.push_back({100, true, 0, false, 0, true, NaxDenseTile::T16x64});      // multi-tile ragged 16x64
    cases.push_back({64, true, 2048 + 4, true, 1, false, NaxDenseTile::T64x64}); // F32 xt + tap
    cases.push_back({16, false, 0, true, 0, true, NaxDenseTile::T16x64});         // sign_mode 0, mixer
    std::vector<P6oAcc> accs;
    for (const P6oHcCase& c : cases) p6o_run_case(w, c, &accs);

    std::printf("\n  -- accuracy summary (fused chain; FP64 oracle; xt vs FP64 WHT of x_in) --\n");
    std::printf("  %6s %12s %12s %12s %12s %12s %12s %8s\n", "M", "x rel_l2", "x max_abs", "inj rel_l2", "inj max_abs",
                "xt rel_l2", "xt max_abs", "0-bit");
    for (size_t i = 0; i < accs.size(); ++i) {
        const P6oAcc& a = accs[i];
        char nm[160];
        p6o_case_name(cases[i], nm, sizeof nm);
        std::printf("  %6u %12.3e %12.3e %12.3e %12.3e %12.3e %12.3e %8s  %s\n", a.m, a.x_rel, a.x_abs, a.inj_rel,
                    a.inj_abs, a.xt_rel, a.xt_abs, a.bit_ok ? "yes" : "NO", nm);
    }

    // Paired ABBA: A = fused hc_read_nax, B = 6-dispatch chain. GPU time + wall time per call.
    std::printf("\n  -- paired ABBA (A = fused P6o, B = 6-dispatch NAX hc_read), cycle 0 dropped, ratio B / A --\n");
    std::printf("  %-44s %10s %10s %8s %18s | %10s %10s %8s %18s\n", "workload", "A gpu us", "B gpu us", "gpu x",
                "[min, max]", "A wall us", "B wall us", "wall x", "[min, max]");
    double lg = 0, lw = 0;
    int nb = 0;
    for (uint32_t m : {8u, 9u, 12u, 16u, 64u, 1024u, 2048u}) {
        for (int v = 0; v < 2; ++v) {
            const P6oHcCase c = v == 0 ? P6oHcCase{m, true, 0, false, 0, true, tile_for(m)}
                                       : P6oHcCase{m, true, 2048 + 64, true, 1, true, tile_for(m)};
            Buf x = make_buf_from(rand_bf16(size_t(m + kP6oGuardRows) * w.W, -2.0f, 2.0f));
            P6oHcOut oa = p6o_alloc_out(w, m, c.tap_stride), ob = p6o_alloc_out(w, m, c.tap_stride);
            auto ea = [&](MetalCommandStream& s) { return p6o_enc_fused(s, w, x, oa, c); };
            auto eb = [&](MetalCommandStream& s) { return p6o_enc_base(s, w, x, ob, c); };
            const uint32_t reps = m <= 64u ? 16u : (m <= 1024u ? 4u : 2u);
            const P6oAbba r = p6o_abba(ea, eb, 8, reps);
            char nm[128];
            std::snprintf(nm, sizeof nm, "M=%u %s tile=%s", m, v == 0 ? "plain   " : "wht+tap ", p6o_tile_name(c.tile));
            std::printf("  %-44s %10.1f %10.1f %7.3fx [%6.3f, %6.3f] | %10.1f %10.1f %7.3fx [%6.3f, %6.3f]%s\n", nm,
                        r.gpu.a_us, r.gpu.b_us, r.gpu.speedup, r.gpu.r_min, r.gpu.r_max, r.a_wall, r.b_wall, r.wall,
                        r.w_min, r.w_max, r.gpu.r_min > 1.0 ? "  CLEAN WIN" : "");
            report(std::isfinite(r.gpu.a_us) && r.gpu.a_us > 0 && std::isfinite(r.gpu.b_us) && r.gpu.b_us > 0,
                   "p6o ABBA %s ran", nm);
            if (m >= 1024u) {
                // No-regression gate for the large-M prefill shapes (the exact ratios are in the table above).
                report(r.gpu.speedup >= 0.98, "p6o ABBA %s: no regression (gpu median ratio %.3f >= 0.98, min %.3f)", nm,
                       r.gpu.speedup, r.gpu.r_min);
            }
            lg += std::log(r.gpu.speedup);
            lw += std::log(r.wall);
            ++nb;
        }
    }
    std::printf("  geomean over %d cells: gpu %.3fx, wall %.3fx\n", nb, std::exp(lg / nb), std::exp(lw / nb));
}

// =========================================================================================================
// P6P: GDN prefill sub-stage breakdown (conv + gates + norm + prep + scan at T = 512, 2048, 4096,
// Hk = 16, Hv = 32, D = 128)
// =========================================================================================================
void test_p6p_gdn_profile() {
    std::printf("\n== P6P: GDN prefill sub-stage breakdown (Hk=16, Hv=32, D=128; T = 512, 2048, 4096) ==\n");
    const uint32_t hv = 32, hk = 16, D = kDk, C = 2u * hk * D + hv * D;
    const size_t sn = size_t(hv) * D * D;
    Buf cw = make_buf_from(rand_bf16(size_t(C) * 4u, -0.5f, 0.5f));
    Buf alog = make_buf_from(rand_bf16(hv, -2.0f, 2.0f));
    Buf dtb = make_buf_from(rand_bf16(hv, -1.0f, 1.0f));
    Buf cin = make_buf_from(rand_bf16(3u * C, -1.0f, 1.0f));
    Buf cout = make_buf(3u * C * 2u);
    std::vector<float> S0(sn);
    for (auto& v : S0) v = urand(-0.1f, 0.1f);
    Buf bs = make_buf_from(S0), s1 = make_buf(sn * 4u);

    for (uint32_t T : {512u, 2048u, 4096u}) {
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        Buf mixed = make_buf_from(rand_bf16(size_t(T) * C, -1.0f, 1.0f));
        Buf conv_out = make_buf(size_t(T) * C * 2u);
        Buf ga = make_buf_from(rand_bf16(size_t(T) * hv, -2.0f, 2.0f));
        Buf gb = make_buf_from(rand_bf16(size_t(T) * hv, -2.0f, 2.0f));
        Buf beta = make_buf(size_t(T) * hv * 4u), g = make_buf(size_t(T) * hv * 4u);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        Buf out = make_buf(size_t(T) * hv * D * 2u);
        const Qw4NaxGdnParams p{T, nch, hv, hk, C, tp, 0, 0};

        auto do_conv = [&](MetalCommandStream& s) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = cin.view(); ca.w = cw.view();
            ca.y = conv_out.view(); ca.state_out = cout.view();
            ca.rows = T; ca.channels = C;
            return K().gdn_conv(s, ca);
        };
        auto do_gates = [&](MetalCommandStream& s) {
            GdnGatesArgs gg{};
            gg.a = ga.view(); gg.b = gb.view(); gg.a_log = alog.view(); gg.dt_bias = dtb.view();
            gg.beta = beta.view(); gg.g = g.view(); gg.rows = T; gg.hv = hv;
            return K().gdn_gates(s, gg);
        };
        auto do_norm = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{conv_out.view(), ws.view()}, p);
            return Status::Ok();
        };
        auto do_prep = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{beta.view(), g.view(), ws.view()}, p);
            return Status::Ok();
        };
        auto do_scan = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv,
                         QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{ws.view(), bs.view(), s1.view(), out.view()}, p);
            return Status::Ok();
        };
        auto do_full = [&](MetalCommandStream& s) {
            TRY_ST(do_conv(s));
            TRY_ST(do_gates(s));
            bar(s);
            return nax_gdn_encode(s, conv_out.view(), beta.view(), g.view(), ws.view(), bs.view(), s1.view(),
                                  out.view(), T, hv, hk);
        };
        REQUIRE_OK(run_frame(do_full));

        const uint32_t reps = T <= 512u ? 4u : 2u;
        const double t_conv  = p6n_time_us(do_conv, reps, 5);
        const double t_gates = p6n_time_us(do_gates, reps, 5);
        const double t_norm  = p6n_time_us(do_norm, reps, 5);
        const double t_prep  = p6n_time_us(do_prep, reps, 5);
        const double t_scan  = p6n_time_us(do_scan, reps, 5);
        const double t_full  = p6n_time_us(do_full, reps, 5);
        const double sum_us  = t_conv + t_gates + t_norm + t_prep + t_scan;
        info("T=%4u: conv=%6.1f | gates=%5.1f | norm=%6.1f | prep=%6.1f | scan=%6.1f | sum=%6.1f | full=%6.1f us "
             "(x30=%.2f ms: conv %.2f + gates %.2f + norm %.2f + prep %.2f + scan %.2f)",
             T, t_conv, t_gates, t_norm, t_prep, t_scan, sum_us, t_full, t_full * 30e-3, t_conv * 30e-3,
             t_gates * 30e-3, t_norm * 30e-3, t_prep * 30e-3, t_scan * 30e-3);
        report(std::isfinite(t_full) && t_full > 0, "p6p GDN profile T=%u ran", T);
    }
}

void test_p6p_gdn_conv_norm() {
    std::printf("\n== P6P: qw4_gdn_prefill_conv_norm_p6p: 0-bit == gdn_conv + norm, ABBA T=512,2048,4096 ==\n");
    struct Case {
        uint32_t T, hv, hk, pad_stride;
    };
    const Case cases[] = {
        {1, 4, 2, 0},   {2, 4, 2, 0},    {3, 4, 2, 0},   {4, 4, 2, 16},  {19, 4, 2, 0},
        {63, 4, 2, 0},  {64, 4, 2, 32},  {65, 4, 2, 0},  {100, 4, 2, 0}, {128, 4, 2, 0},
        {65, 32, 16, 0}, {512, 32, 16, 16},
    };
    for (const Case& c : cases) {
        const uint32_t T = c.T, hv = c.hv, hk = c.hk, width = 2u * hk * kDk + hv * kDk;
        const uint32_t xs = width + c.pad_stride;
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        const uint64_t plane_bytes = 4ull * tp * hk * kDk * 2u + uint64_t(tp) * hv * kDk * 2u;

        std::vector<uint16_t> h_mixed(size_t(T) * xs, 0xFFFFu);
        for (uint32_t r = 0; r < T; ++r) {
            auto row = rand_bf16(width, -2.0f, 2.0f);
            std::memcpy(&h_mixed[size_t(r) * xs], row.data(), width * 2u);
        }
        Buf mixed = make_buf_from(h_mixed);
        Buf cin = make_buf_from(rand_bf16(3u * width, -2.0f, 2.0f));
        Buf cw = make_buf_from(rand_bf16(size_t(width) * 4u, -1.0f, 1.0f));
        Buf conv_out = make_buf(size_t(T) * width * 2u);
        Buf cout_ref = make_buf(3u * width * 2u), cout_p6p = make_buf(3u * width * 2u);
        Buf ws_ref = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        Buf ws_p6p = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        fill_sentinel(cout_ref);
        fill_sentinel(cout_p6p);
        fill_sentinel(ws_ref);
        fill_sentinel(ws_p6p);

        const Qw4NaxGdnParams p{T, nch, hv, hk, width, tp, 0, 0};
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = cin.view(); ca.w = cw.view();
            ca.y = conv_out.view(); ca.state_out = cout_ref.view();
            ca.rows = T; ca.channels = width; ca.x_stride = xs;
            TRY_ST(K().gdn_conv(s, ca));
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{conv_out.view(), ws_ref.view()}, p);
            return Status::Ok();
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            NaxGdnConvNormArgs na{};
            na.mixed = mixed.view(); na.conv_state_in = cin.view(); na.conv_w = cw.view();
            na.conv_state_out = cout_p6p.view(); na.workspace = ws_p6p.view();
            na.tokens = T; na.hv = hv; na.hk = hk; na.x_stride = xs;
            return N().gdn_prefill_conv_norm(s, na);
        }));

        const bool state_ok = same_bytes(cout_ref.as<uint16_t>(), cout_p6p.as<uint16_t>(), 3u * width * 2u);
        size_t plane_diffs = 0;
        const uint16_t* pr = ws_ref.as<uint16_t>();
        const uint16_t* pp = ws_p6p.as<uint16_t>();
        for (size_t i = 0; i < plane_bytes / 2u; ++i) plane_diffs += (pr[i] != pp[i]);
        report(state_ok && plane_diffs == 0,
               "T=%u Hv=%u Hk=%u xs=%u conv_norm_p6p == conv+norm (0-bit: state_ok=%d, plane_diffs=%zu/%llu)",
               T, hv, hk, xs, int(state_ok), plane_diffs, (unsigned long long)(plane_bytes / 2u));
    }

    // Paired ABBA at T = 512, 2048, 4096 (Hk=16, Hv=32, D=128).
    const uint32_t hv = 32, hk = 16, width = 2u * hk * kDk + hv * kDk;
    Buf cw = make_buf_from(rand_bf16(size_t(width) * 4u, -0.5f, 0.5f));
    Buf cin = make_buf_from(rand_bf16(3u * width, -1.0f, 1.0f));
    Buf cout = make_buf(3u * width * 2u);
    for (uint32_t T : {512u, 2048u, 4096u}) {
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        Buf mixed = make_buf_from(rand_bf16(size_t(T) * width, -1.0f, 1.0f));
        Buf conv_out = make_buf(size_t(T) * width * 2u);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        const Qw4NaxGdnParams p{T, nch, hv, hk, width, tp, 0, 0};

        auto enc_a = [&](MetalCommandStream& s) {
            NaxGdnConvNormArgs na{};
            na.mixed = mixed.view(); na.conv_state_in = cin.view(); na.conv_w = cw.view();
            na.conv_state_out = cout.view(); na.workspace = ws.view();
            na.tokens = T; na.hv = hv; na.hk = hk;
            return N().gdn_prefill_conv_norm(s, na);
        };
        auto enc_b = [&](MetalCommandStream& s) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = cin.view(); ca.w = cw.view();
            ca.y = conv_out.view(); ca.state_out = cout.view();
            ca.rows = T; ca.channels = width;
            TRY_ST(K().gdn_conv(s, ca));
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{conv_out.view(), ws.view()}, p);
            return Status::Ok();
        };
        const AbbaResult r = abba(enc_a, enc_b, 8, T <= 512u ? 4u : 2u);
        char nm[96];
        std::snprintf(nm, sizeof nm, "conv_norm T=%u Hv=32 Hk=16", T);
        print_abba(nm, "conv_norm_p6p", "conv+norm", r);
        report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "conv_norm ABBA T=%u ran", T);
    }
}

void test_p6p_gdn() {
    std::printf("\n== P6P: qw4_gdn_prefill_conv_norm_p6p + GdnPrep + _scan_p6p (full split-precision): "
                "FP64 oracle, 0-bit conv+norm & resume invariance, aliasing, rollback flag, paired ABBA ==\n");
    const bool env_off = env_set("DYNAMO_NO_P6P_GDN_PREFILL");
    report(N().opts().p6p_gdn_prefill == !env_off,
           "Qwen4NaxKernels::init parsed DYNAMO_NO_P6P_GDN_PREFILL (%s -> p6p_gdn_prefill=%d)",
           env_off ? "set" : "unset", int(N().opts().p6p_gdn_prefill));

    // 1. Accuracy vs FP64 oracle (O BF16 tol + ULP vs f2bf(oracle), FP32 state S <= 1e-4) + full fused stage parity.
    const Tol tol_out{2e-2, 8e-3}, tol_state{1e-4, 1e-4};
    struct Case {
        uint32_t T, hv, hk;
    };
    std::vector<Case> cases;
    for (uint32_t T : {1u, 19u, 63u, 64u, 65u, 100u, 128u, 256u}) cases.push_back({T, 4u, 2u});
    cases.push_back({65u, 32u, 16u});
    cases.push_back({256u, 32u, 16u});
    for (const Case& c : cases) {
        const uint32_t T = c.T, Hv = c.hv, Hk = c.hk, Wd = 2u * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, T >= 64u);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), sv = make_buf(SN * 4u), ov = make_buf(ON * 2u);
        fill_sentinel(ws);
        fill_sentinel(sv);
        fill_sentinel(ov);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), sv.view(), ov.view(), T, Hv, Hk);
        }));
        report(count_sentinel_u16(ov.as<uint16_t>(), ON) == 0 && count_sentinel_u32(sv.as<uint32_t>(), SN) == 0,
               "T=%u Hv=%u p6p gdn_chunk: 0 surviving sentinels", T, Hv);
        std::vector<double> S(S0.begin(), S0.end()), out;
        out.reserve(ON);
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[160];
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6p out vs FP64 oracle", T, Hv);
        check_tol(nm, bf16_to_d(ov.as<uint16_t>(), ON), out, tol_out);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u p6p FP32 state vs FP64 oracle (<= 1e-4)", T, Hv);
        check_tol(nm, f32_to_d(sv.as<float>(), SN), S, tol_state);
        std::vector<uint16_t> out_bf16(ON);
        for (size_t i = 0; i < ON; ++i) out_bf16[i] = f2bf(float(out[i]));
        const BitCmp bc = cmp_bf16(ov.as<uint16_t>(), out_bf16.data(), ON);
        info("T=%u Hv=%u p6p out vs f2bf(FP64 oracle): %zu/%zu differ, max_ulp=%d",
             T, Hv, bc.mism, ON, bc.max_ulp);
    }

    // 2. Full conv_norm_p6p + gdn_chunk(skip_norm=true) 0-bit == conv + gdn_chunk(skip_norm=false), plus DYNAMO_NO_P6P_GDN_PREFILL toggle.
    for (const Case& c : {Case{65u, 4u, 2u}, Case{128u, 32u, 16u}}) {
        const uint32_t T = c.T, Hv = c.hv, Hk = c.hk, Wd = 2u * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        Buf mixed = make_buf_from(rand_bf16(size_t(T) * Wd, -1.5f, 1.5f));
        Buf cin = make_buf_from(rand_bf16(3u * Wd, -1.5f, 1.5f));
        Buf cw = make_buf_from(rand_bf16(size_t(Wd) * 4u, -0.5f, 0.5f));
        Buf cout1 = make_buf(3u * Wd * 2u), cout2 = make_buf(3u * Wd * 2u), conv_y = make_buf(size_t(T) * Wd * 2u);
        std::vector<float> hbeta(size_t(T) * Hv), hg(size_t(T) * Hv), S0(SN);
        for (auto& v : hbeta) v = urand(0.05f, 0.95f);
        for (auto& v : hg) v = urand(-0.15f, -0.005f);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bb = make_buf_from(hbeta), bg = make_buf_from(hg), bs = make_buf_from(S0);
        Buf ws1 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), ws2 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        Buf s1 = make_buf(SN * 4u), s2 = make_buf(SN * 4u), o1 = make_buf(ON * 2u), o2 = make_buf(ON * 2u);

        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = cin.view(); ca.w = cw.view();
            ca.y = conv_y.view(); ca.state_out = cout1.view(); ca.rows = T; ca.channels = Wd;
            TRY_ST(K().gdn_conv(s, ca));
            bar(s);
            return nax_gdn_encode(s, conv_y.view(), bb.view(), bg.view(), ws1.view(), bs.view(), s1.view(), o1.view(),
                                  T, Hv, Hk);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            NaxGdnConvNormArgs na{};
            na.mixed = mixed.view(); na.conv_state_in = cin.view(); na.conv_w = cw.view();
            na.conv_state_out = cout2.view(); na.workspace = ws2.view(); na.tokens = T; na.hv = Hv; na.hk = Hk;
            TRY_ST(N().gdn_prefill_conv_norm(s, na));
            bar(s);
            NaxGdnArgs ga{};
            ga.beta = bb.view(); ga.g = bg.view(); ga.workspace = ws2.view();
            ga.state_in = bs.view(); ga.state_out = s2.view(); ga.out = o2.view();
            ga.tokens = T; ga.hv = Hv; ga.hk = Hk; ga.skip_norm = true;
            return N().gdn_chunk(s, ga);
        }));
        report(same_bytes(cout1.as<uint16_t>(), cout2.as<uint16_t>(), 3u * Wd * 2u) &&
                   same_bytes(s1.as<float>(), s2.as<float>(), SN * 4u) &&
                   same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), ON * 2u),
               "T=%u Hv=%u conv_norm_p6p + gdn_chunk(skip_norm) == conv + gdn_chunk (0-bit)", T, Hv);
    }

    // Rollback toggle (opts.p6p_gdn_prefill = false -> 0-bit == GdnNorm + GdnPrep + GdnScan).
    {
        const uint32_t T = 100u, Hv = 4u, Hk = 2u;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws1 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), ws2 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        Buf s1 = make_buf(SN * 4u), s2 = make_buf(SN * 4u), o1 = make_buf(ON * 2u), o2 = make_buf(ON * 2u);
        const Qwen4NaxOpts saved = N().opts();
        Qwen4NaxOpts off = saved;
        off.p6p_gdn_prefill = false;
        off.p6m_gdn_split = false;
        g_gpu->nax.set_opts(off);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws1.view(), bs.view(), s1.view(), o1.view(), T, Hv, Hk);
        }));
        g_gpu->nax.set_opts(saved);
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u, wd = 2u * Hk * kDk + Hv * kDk;
        const Qw4NaxGdnParams p{T, nch, Hv, Hk, wd, tp, 0, 0};
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * Hk + Hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{bq.view(), ws2.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, Hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), ws2.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, Hv, QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{ws2.view(), bs.view(), s2.view(), o2.view()}, p);
            return Status::Ok();
        }));
        report(same_bytes(s1.as<float>(), s2.as<float>(), SN * 4u) &&
                   same_bytes(o1.as<uint16_t>(), o2.as<uint16_t>(), ON * 2u),
               "p6p_gdn_prefill=false rollback == baseline GdnNorm+GdnPrep+GdnScan (0-bit)");
    }

    // 3. State aliasing + chunk-grid resume (0-bit).
    {
        const uint32_t Hv = 4u, Hk = 2u, Wd = 2u * Hk * kDk + Hv * kDk, T = 192u;
        const size_t SN = size_t(Hv) * kDk * kDk, ob = size_t(Hv) * kDk * 2u;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
        Buf sa = make_buf_from(S0), sb = make_buf_from(S0), ws = make_buf(nax_gdn_workspace_bytes(100u, Hv, Hk));
        Buf o1a = make_buf(100u * ob), o1b = make_buf(100u * ob);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), bs0.view(), sa.view(), o1a.view(), 100u, Hv,
                                  Hk);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return nax_gdn_encode(s, bq.view(), bb.view(), bg.view(), ws.view(), sb.view(), sb.view(), o1b.view(), 100u, Hv,
                                  Hk);
        }));
        report(same_bytes(sa.as<float>(), sb.as<float>(), SN * 4u) && same_bytes(o1a.as<uint16_t>(), o1b.as<uint16_t>(), 100u * ob),
               "p6p: state_out aliasing state_in == separate buffers (bitwise)");

        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& sin, Buf& sout, Buf& out) -> Status {
            Buf wseg = make_buf(nax_gdn_workspace_bytes(n, Hv, Hk));
            return run_frame([&](MetalCommandStream& s) {
                return nax_gdn_encode(s, bq.at(uint64_t(t0) * Wd * 2u, uint64_t(n) * Wd * 2u),
                                      bb.at(uint64_t(t0) * Hv * 4u, uint64_t(n) * Hv * 4u),
                                      bg.at(uint64_t(t0) * Hv * 4u, uint64_t(n) * Hv * 4u), wseg.view(), sin, sout.view(),
                                      out.view(), n, Hv, Hk);
            });
        };
        Buf s1 = make_buf(SN * 4u), o1 = make_buf(64u * ob);
        REQUIRE_OK(run_seg(0u, 64u, bs0.view(), s1, o1));
        for (const uint32_t total : {128u, 192u, 100u}) {
            Buf sc = make_buf(SN * 4u), oc = make_buf(total * ob);
            REQUIRE_OK(run_seg(0u, total, bs0.view(), sc, oc));
            Buf s2 = make_buf(SN * 4u), o2 = make_buf((total - 64u) * ob);
            REQUIRE_OK(run_seg(64u, total - 64u, s1.view(), s2, o2));
            size_t od = 0, sd = 0;
            for (size_t i = 0; i < 64u * ob / 2u; ++i) od += oc.as<uint16_t>()[i] != o1.as<uint16_t>()[i];
            for (size_t i = 0; i < (total - 64u) * ob / 2u; ++i)
                od += oc.as<uint16_t>()[64u * ob / 2u + i] != o2.as<uint16_t>()[i];
            for (size_t i = 0; i < SN; ++i) sd += sc.as<uint32_t>()[i] != s2.as<uint32_t>()[i];
            report(od == 0 && sd == 0,
                   "p6p resume_grid_bitwise: cold [0,%u) == [0,64) + resumed [64,%u) (%zu out / %zu state words differ)",
                   total, total, od, sd);
        }
    }

    // 4. Paired ABBA across T = 512, 2048, 4096 (Hk=16, Hv=32, D=128).
    std::printf("\n  -- P6P paired ABBA (Hv=32 Hk=16 D=128, cycle 0 dropped, ratio B / A where B = baseline) --\n");
    const uint32_t hv = 32u, hk = 16u, width = 2u * hk * kDk + hv * kDk;
    const size_t sn = size_t(hv) * kDk * kDk;
    Buf cw = make_buf_from(rand_bf16(size_t(width) * 4u, -0.5f, 0.5f));
    Buf cin = make_buf_from(rand_bf16(3u * width, -1.0f, 1.0f));
    Buf cout = make_buf(3u * width * 2u);
    for (uint32_t T : {512u, 2048u, 4096u}) {
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        Buf mixed = make_buf_from(rand_bf16(size_t(T) * width, -1.0f, 1.0f));
        Buf conv_out = make_buf(size_t(T) * width * 2u);
        Buf bq = make_buf_from(rand_bf16(size_t(T) * width, -1.0f, 1.0f));
        Buf ba = make_buf_from(rand_bf16(size_t(T) * hv, -0.5f, 0.5f));
        Buf bdt = make_buf_from(rand_bf16(size_t(T) * hv, -1.0f, 1.0f));
        std::vector<float> a_log_v(hv, -1.0f);
        Buf alog = make_buf_from(a_log_v), dtb = make_buf_from(std::vector<float>(hv, 0.0f));
        Buf beta = make_buf(size_t(T) * hv * 4u), gbuf = make_buf(size_t(T) * hv * 4u);
        std::vector<float> S0(sn, 0.01f);
        Buf bs = make_buf_from(S0), ws = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        Buf s1 = make_buf(sn * 4u), o1 = make_buf(size_t(T) * hv * kDk * 2u);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            GdnGatesArgs ga{ba.view(), bdt.view(), alog.view(), dtb.view(), beta.view(), gbuf.view(), T, hv};
            TRY_ST(K().gdn_gates(s, ga));
            bar(s);
            return nax_gdn_encode(s, bq.view(), beta.view(), gbuf.view(), ws.view(), bs.view(), s1.view(), o1.view(), T, hv,
                                  hk);
        }));
        const Qw4NaxGdnParams p{T, nch, hv, hk, width, tp, 0, 0};
        const std::array<BufferView, 4> sb = {ws.view(), bs.view(), s1.view(), o1.view()};
        const uint32_t reps = T <= 512u ? 4u : 2u;

        auto scan_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScanP6p), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         sb, p);
            return Status::Ok();
        };
        auto scan_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         sb, p);
            return Status::Ok();
        };
        auto chunk_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{bq.view(), ws.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{beta.view(), gbuf.view(), ws.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScanP6p), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         sb, p);
            return Status::Ok();
        };
        auto chunk_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * hk + hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{bq.view(), ws.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{beta.view(), gbuf.view(), ws.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScan), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         sb, p);
            return Status::Ok();
        };
        auto full_a = [&](MetalCommandStream& s) {
            NaxGdnConvNormArgs na{};
            na.mixed = mixed.view(); na.conv_state_in = cin.view(); na.conv_w = cw.view();
            na.conv_state_out = cout.view(); na.workspace = ws.view(); na.tokens = T; na.hv = hv; na.hk = hk;
            TRY_ST(N().gdn_prefill_conv_norm(s, na));
            GdnGatesArgs ga{ba.view(), bdt.view(), alog.view(), dtb.view(), beta.view(), gbuf.view(), T, hv};
            TRY_ST(K().gdn_gates(s, ga));
            bar(s);
            NaxGdnArgs args{};
            args.beta = beta.view(); args.g = gbuf.view(); args.workspace = ws.view();
            args.state_in = bs.view(); args.state_out = s1.view(); args.out = o1.view();
            args.tokens = T; args.hv = hv; args.hk = hk; args.skip_norm = true;
            return N().gdn_chunk(s, args);
        };
        auto full_b = [&](MetalCommandStream& s) {
            GdnConvArgs ca{};
            ca.mixed = mixed.view(); ca.state_in = cin.view(); ca.w = cw.view();
            ca.y = conv_out.view(); ca.state_out = cout.view(); ca.rows = T; ca.channels = width;
            TRY_ST(K().gdn_conv(s, ca));
            GdnGatesArgs ga{ba.view(), bdt.view(), alog.view(), dtb.view(), beta.view(), gbuf.view(), T, hv};
            TRY_ST(K().gdn_gates(s, ga));
            bar(s);
            return chunk_b(s);
        };

        char nm[96];
        const AbbaResult rs = abba(scan_a, scan_b, 8, reps);
        std::snprintf(nm, sizeof nm, "scan T=%u Hv=32 Hk=16", T);
        print_abba(nm, "scan_p6p", "scan_def", rs);
        const AbbaResult rc = abba(chunk_a, chunk_b, 8, reps);
        std::snprintf(nm, sizeof nm, "gdn_chunk T=%u Hv=32 Hk=16", T);
        print_abba(nm, "p6p_chunk", "base_chunk", rc);
        const AbbaResult rf = abba(full_a, full_b, 8, reps);
        std::snprintf(nm, sizeof nm, "gdn_core T=%u Hv=32 Hk=16", T);
        print_abba(nm, "p6p_core", "base_core", rf);
        report(std::isfinite(rs.a_us) && std::isfinite(rc.a_us) && std::isfinite(rf.a_us),
               "P6P GDN ABBA suite T=%u ran", T);
    }
}

// =========================================================================================================
// P6Q HcRead crossover (test `p6q_hc_xover`, on demand): hc_read_nax(T16x64, split-K ws) {plain, wht128, a8} vs the
// rows-exact decode Qwen4Kernels::hc_read (p6o exact-R kernels for R <= 8; R > 8 = 2 x bf16_gemv + hc_up_mix) at
// D = 2048, hc = 4, rank = 256, has_inj. COLD weights: kP6qXoverSets distinct copies (8.3 MB each) rotated one per call,
// kP6qXoverSets calls (barrier-separated) per timed command buffer, cycle 0 dropped, ratio = B / A (> 1 => NAX faster).
// Also: p6q_hc_opt (DYNAMO_NO_P6Q_HC_OPT, SP = 2 up-mix for <= 16-row passes) on vs off — 0-bit (plain / tap /
// tap + wht128, incl. guard rows) and cold-weight ABBA at M = 1 / 4 / 8 / 16 (+ M = 64: not routed, must be equal).
// NOTE: T16x64 rows are NOT bit-identical to the rows-exact p6o decode (NAX accumulation order, split-K down), so a
// lower DYNAMO_P6O_HC_BATCH_MIN only applies where strict rows-exact verify is not required.
// =========================================================================================================
constexpr uint32_t kP6qXoverSets = 32;

const char* p6q_kind_name(int kind) { return kind == 0 ? "plain" : (kind == 1 ? "tap" : "tap+wht128"); }

P6oHcCase p6q_opt_case(uint32_t M, int kind) {
    const NaxDenseTile tile = M <= 16u ? NaxDenseTile::T16x64 : NaxDenseTile::T64x64;
    return P6oHcCase{M, true, kind >= 1 ? 2048u + 64u : 0u, kind == 2, 1u, true, tile};
}

// p6q_hc_opt on vs off: every output of hc_read_nax (x_in, a, inj, tap, xt incl. guard rows) bitwise equal.
void p6q_opt_check(const P6oHcW& w, const Buf& x, uint32_t M, int kind) {
    OptsGuard og;
    const P6oHcCase c = p6q_opt_case(M, kind);
    P6oHcOut oon = p6o_alloc_out(w, M, c.tap_stride), oof = p6o_alloc_out(w, M, c.tap_stride);
    Qwen4NaxOpts on = og.saved, off = og.saved;
    on.p6q_hc_opt = true;
    off.p6q_hc_opt = false;
    N().set_opts(off);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return N().hc_read_nax(s, K(), p6o_args(w, x, oof, c)); }));
    N().set_opts(on);
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return N().hc_read_nax(s, K(), p6o_args(w, x, oon, c)); }));
    const size_t gr = M + kP6oGuardRows;
    const bool same = same_bytes(oon.x_in.as<uint16_t>(), oof.x_in.as<uint16_t>(), gr * w.D * 2u) &&
                      same_bytes(oon.a.as<uint16_t>(), oof.a.as<uint16_t>(), gr * w.RANK * 2u) &&
                      same_bytes(oon.inj.as<uint16_t>(), oof.inj.as<uint16_t>(), gr * w.HC * 2u) &&
                      same_bytes(oon.tap.as<uint16_t>(), oof.tap.as<uint16_t>(), size_t(oon.tap.bytes())) &&
                      same_bytes(oon.xt.as<uint16_t>(), oof.xt.as<uint16_t>(), size_t(oon.xt.bytes()));
    report(same, "p6q_hc_opt M=%u %s %s: x_in / a / inj / tap / xt (incl. guard rows) 0-bit on == off", M,
           p6o_tile_name(c.tile), p6q_kind_name(kind));
}

// G0 (`p6q_hc_opt`): env parse + 0-bit on == off at M = 1 / 3 / 8 / 16 (SP = 2 routed) and 17 / 64 (not routed).
void test_p6q_hc_opt() {
    std::printf("\n== P6Q: p6q_hc_opt (SP = 2 small-pass up-mix in hc_read_nax): env, 0-bit on == off ==\n");
    const bool env_off = env_set("DYNAMO_NO_P6Q_HC_OPT");
    report(N().opts().p6q_hc_opt == !env_off, "Qwen4NaxKernels::init parsed DYNAMO_NO_P6Q_HC_OPT (%s -> p6q_hc_opt=%d)",
           env_off ? "set" : "unset", int(N().opts().p6q_hc_opt));
    const P6oHcW w = p6o_make_weights();
    for (const uint32_t M : {1u, 3u, 8u, 16u, 17u, 64u}) {
        Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * w.W, -2.0f, 2.0f));
        for (const int kind : {0, 1, 2}) p6q_opt_check(w, x, M, kind);
    }
}

void test_p6q_hc_xover() {
    std::printf("\n== P6Q: HcRead decode / verify crossover, hc_read_nax(T16x64) vs Qwen4Kernels::hc_read (p6o R <= 8), "
                "cold weights (%u copies) ==\n", kP6qXoverSets);
    OptsGuard og;
    const P6oHcW w = p6o_make_weights();
    struct Set {
        Buf w_norm, w_down, w_up, w_inj;
    };
    auto clone = [](const Buf& b) {
        Buf c = make_buf(b.bytes());
        std::memcpy(c.mb.host_ptr, b.mb.host_ptr, size_t(b.bytes()));
        return c;
    };
    std::vector<Set> sets(kP6qXoverSets);
    for (Set& s : sets) {
        s.w_norm = clone(w.w_norm);
        s.w_down = clone(w.w_down);
        s.w_up = clone(w.w_up);
        s.w_inj = clone(w.w_inj);
    }
    const Qwen4NaxOpts base = N().opts();
    const uint32_t D = w.D, nb = D / 128u;
    std::printf("  %4s %-12s %10s | %10s %8s %17s | %10s %8s %17s | %10s %8s %17s\n", "M", "B route", "B us", "A plain",
                "B/A", "[min, max]", "A wht128", "B/A", "[min, max]", "A a8", "B/A", "[min, max]");
    for (const uint32_t M : {1u, 2u, 4u, 6u, 8u, 9u, 10u, 11u, 12u, 16u}) {
        Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * w.W, -2.0f, 2.0f));
        P6oHcOut o = p6o_alloc_out(w, M, 0u);
        Buf q = make_buf(size_t(M + kP6oGuardRows) * D), sx = make_buf(size_t(M + kP6oGuardRows) * nb * 4u);
        uint32_t ib = 0, ia = 0;
        auto enc_b = [&](MetalCommandStream& s) {
            const Set& ws = sets[ib++ % kP6qXoverSets];
            HcReadArgs a{};
            a.x = x.view(); a.w_norm = ws.w_norm.view(); a.w_down = ws.w_down.view(); a.w_up = ws.w_up.view();
            a.w_inj = ws.w_inj.view(); a.normed = o.normed.view(); a.d = o.d.view(); a.a = o.a.view(); a.u = o.u.view();
            a.inj_raw = o.inj_raw.view(); a.x_in = o.x_in.view(); a.inj = o.inj.view();
            a.rows = M; a.d_model = D; a.hc_count = w.HC; a.rank = w.RANK; a.has_inj = true;
            return K().hc_read(s, a);
        };
        auto enc_a = [&](MetalCommandStream& s, int kind) {
            const Set& ws = sets[ia++ % kP6qXoverSets];
            const P6oHcCase c{M, true, 0u, kind == 1, 2u, true, NaxDenseTile::T16x64};
            NaxHcReadArgs a = p6o_args(w, x, o, c);
            a.w_norm = ws.w_norm.view(); a.w_down = ws.w_down.view(); a.w_up = ws.w_up.view(); a.w_inj = ws.w_inj.view();
            if (kind == 2) {
                a.a8 = true; a.q = q.view(); a.s_x = sx.view(); a.sign_mode = 2u; a.seed = kP6oSeed;
            }
            return N().hc_read_nax(s, K(), a);
        };
        AbbaResult r[4];
        for (int kind = 0; kind < 4; ++kind) {
            Qwen4NaxOpts ok = base;
            ok.p6q_hc_opt = kind != 3; // kind 3: plain with the P6Q small-pass up-mix rolled back (pre-P6Q baseline)
            r[kind] = abba(
                [&](MetalCommandStream& s) {
                    N().set_opts(ok);
                    return enc_a(s, kind == 3 ? 0 : kind);
                },
                enc_b, 8, kP6qXoverSets);
        }
        N().set_opts(base);
        std::printf("  %4u %-12s %10.2f | %10.2f %7.3fx [%6.3f, %6.3f] | %10.2f %7.3fx [%6.3f, %6.3f] | %10.2f %7.3fx "
                    "[%6.3f, %6.3f] | opt-off plain %8.2f %7.3fx [%6.3f, %6.3f]%s\n", M,
                    M <= 8u ? "p6o exact-R" : "gemv+up_mix", r[0].b_us, r[0].a_us, r[0].speedup, r[0].r_min, r[0].r_max,
                    r[1].a_us, r[1].speedup, r[1].r_min, r[1].r_max, r[2].a_us, r[2].speedup, r[2].r_min, r[2].r_max,
                    r[3].a_us, r[3].speedup, r[3].r_min, r[3].r_max, r[0].r_min > 1.0 ? "  <- T16x64 plain CLEAN WIN" : "");
        report(std::isfinite(r[0].a_us) && std::isfinite(r[0].b_us), "p6q hc xover M=%u ran", M);
    }

    // p6q_hc_opt (SP = 2 small-pass up-mix) on vs off: 0-bit and cold-weight ABBA of the full hc_read_nax.
    std::printf("\n  -- p6q_hc_opt (SP = 2 small-pass up-mix) on vs off, hc_read_nax, cold weights; ratio = off / on --\n");
    for (const uint32_t M : {1u, 4u, 8u, 16u, 64u}) {
        Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * w.W, -2.0f, 2.0f));
        for (const int kind : {0, 1, 2}) { // plain | tap | tap + wht128
            p6q_opt_check(w, x, M, kind);
            const P6oHcCase c = p6q_opt_case(M, kind);
            P6oHcOut oon = p6o_alloc_out(w, M, c.tap_stride);
            Qwen4NaxOpts on = base, off = base;
            on.p6q_hc_opt = true;
            off.p6q_hc_opt = false;
            uint32_t ia = 0, ib = 0;
            auto enc = [&](MetalCommandStream& s, bool opt, uint32_t& ctr) {
                const Set& ws = sets[ctr++ % kP6qXoverSets];
                N().set_opts(opt ? on : off);
                NaxHcReadArgs a = p6o_args(w, x, oon, c);
                a.w_norm = ws.w_norm.view(); a.w_down = ws.w_down.view(); a.w_up = ws.w_up.view();
                a.w_inj = ws.w_inj.view();
                return N().hc_read_nax(s, K(), a);
            };
            const AbbaResult r = abba([&](MetalCommandStream& s) { return enc(s, true, ia); },
                                      [&](MetalCommandStream& s) { return enc(s, false, ib); }, 8, kP6qXoverSets);
            char nm[96];
            std::snprintf(nm, sizeof nm, "hc_read_nax %s M=%u %s", p6o_tile_name(c.tile), M, p6q_kind_name(kind));
            print_abba(nm, "p6q_on", "p6q_off", r);
        }
    }
    N().set_opts(base);
}

// =========================================================================================================
// P6Q (tests `p6q_hc` (G0) and `p6q_bench` (on demand, paired ABBA)):
//   * A8 epilogue hc_read_nax(a8) (qw4_hc_up_mix_nax_*_wht128_a8) vs hc_read_nax | DqKernels::wht_i8s_prefill(x_in):
//     s_x / x_in / tap 0-bit, q 0-bit up to +-1 flips at rounding ties (both quantizers are -ffast-math TUs with the
//     same IR), dequantized |q s_x - WHT(x_in)| <= s_x / 2 (FP64), x_in-less variant, rollback (p6q_hc_a8 = false);
//   * Fast-Verify: hc_read_nax at M = 5..16 on T16x64 and T64x64 (p6o_run_case: 0-bit / split-K tolerance, oracle).
//   * ABBA (p6q_bench): A8 epilogue vs hc_read_nax + wht_i8s_prefill at T = 1024 / 2048 / 4096.
// Reverted loser (not kept): the single-dispatch decode HcRead (+ WHT-128) macro-fusion; see the P6Q commit message.
// =========================================================================================================
constexpr uint32_t kP6qTapStride = 2048 + 64;

// A8 epilogue: hc_read_nax(a8) vs hc_read_nax | DqKernels::wht_i8s_prefill(x_in).
void p6q_a8_case(DqKernels& dq, const P6oHcW& w, uint32_t M, NaxDenseTile tile, bool tap, uint32_t sign_mode,
                 bool store_x) {
    char nm[128];
    std::snprintf(nm, sizeof nm, "M=%u tile=%s tap=%d s%u x_in=%s", M, p6o_tile_name(tile), int(tap), sign_mode,
                  store_x ? "stored" : "none");
    const uint32_t D = w.D, W = w.W, nb = D / 128u;
    const uint32_t tsd = tap ? kP6qTapStride : 0u;
    const P6oHcCase c{M, true, tsd, false, 0, true, tile};
    Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * W, -2.0f, 2.0f));
    P6oHcOut ob = p6o_alloc_out(w, M, tsd), of = p6o_alloc_out(w, M, tsd), orb = p6o_alloc_out(w, M, tsd);
    const size_t qn = size_t(M + kP6oGuardRows) * D, sn = size_t(M + kP6oGuardRows) * nb;
    Buf qb = make_buf(qn), qf = make_buf(qn), qr = make_buf(qn);
    Buf sb = make_buf(sn * 4), sf = make_buf(sn * 4), sr = make_buf(sn * 4);
    for (const Buf* b : {&qb, &qf, &qr, &sb, &sf, &sr}) fill_sentinel(*b);
    auto a8_args = [&](const P6oHcOut& o, const Buf& q, const Buf& sx, bool with_x) {
        NaxHcReadArgs a = p6o_args(w, x, o, c);
        a.a8 = true; a.q = q.view(); a.s_x = sx.view(); a.sign_mode = sign_mode; a.seed = kP6oSeed;
        a.sign_bits = w.signs.view();
        if (!with_x) a.x_in = BufferView{};
        return a;
    };
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        TRY_ST(N().hc_read_nax(s, K(), p6o_args(w, x, ob, c)));
        bar(s);
        DqI8sArgs ia{};
        ia.x = ob.x_in.view(); ia.signs.mode = sign_mode; ia.signs.bits = w.signs.view(); ia.signs.seed = kP6oSeed;
        ia.act.q = qb.view(); ia.act.s_x = sb.view(); ia.act.x_stride = D; ia.rows = M; ia.cols = D;
        return dq.wht_i8s_prefill(s, ia);
    }));
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return N().hc_read_nax(s, K(), a8_args(of, qf, sf, store_x)); }));
    {
        OptsGuard og;
        Qwen4NaxOpts o = N().opts();
        o.p6q_hc_a8 = false;
        N().set_opts(o);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return N().hc_read_nax(s, K(), a8_args(orb, qr, sr, true)); }));
    }
    const size_t nq = size_t(M) * D, ns = size_t(M) * nb;
    size_t mq = 0, ms = 0, ms_bad = 0, rq = 0, rs = 0;
    for (size_t i = 0; i < nq; ++i) {
        mq += qf.as<uint8_t>()[i] != qb.as<uint8_t>()[i];
        rq += qr.as<uint8_t>()[i] != qb.as<uint8_t>()[i];
    }
    for (size_t i = 0; i < ns; ++i) {
        const uint32_t ua = sf.as<uint32_t>()[i], ub = sb.as<uint32_t>()[i];
        if (ua != ub) {
            ++ms;
            const float fa = sf.as<float>()[i], fb = sb.as<float>()[i];
            const bool ok_sign = std::isfinite(fa) && std::isfinite(fb) && fa >= 0.0f && fb >= 0.0f;
            const uint32_t ulp = ua > ub ? (ua - ub) : (ub - ua);
            if (!ok_sign || ulp > 2u) ++ms_bad;
        }
        rs += sr.as<uint32_t>()[i] != sb.as<uint32_t>()[i];
    }
    size_t mx = 0, mt = 0;
    if (store_x) mx = cmp_bf16(of.x_in.as<uint16_t>(), ob.x_in.as<uint16_t>(), nq).mism;
    if (tap) mt = cmp_bf16(of.tap.as<uint16_t>(), ob.tap.as<uint16_t>(), size_t(M) * tsd).mism;
    // Fused quantizer runs in a -ffast-math TU (amax * (1/127.0f)) while baseline Wht128Q8Rows uses IEEE divide;
    // Gate: s_x within <= 2 ULP (non-negative finite), x_in / tap 0-bit, q mismatches limited to rounding ties.
    size_t ties = 0, hard = 0;
    if (mq != 0) {
        std::vector<double> ref;
        const uint16_t* xb = ob.x_in.as<uint16_t>();
        for (uint32_t r = 0; r < M; ++r) {
            bool row_ref = false;
            for (uint32_t k = 0; k < D; ++k) {
                const size_t i = size_t(r) * D + k;
                const int qa = int8_t(qf.as<uint8_t>()[i]), qbv = int8_t(qb.as<uint8_t>()[i]);
                if (qa == qbv) continue;
                if (!row_ref) {
                    p6o_wht_ref(w, xb + size_t(r) * D, sign_mode, &ref);
                    row_ref = true;
                }
                const double s = sb.as<float>()[size_t(r) * nb + k / 128u];
                const double t = s > 0.0 ? std::fabs(ref[k] / s) : 0.0;
                const bool tie = std::fabs(t - std::floor(t) - 0.5) < 1e-3;
                (std::abs(qa - qbv) == 1 && tie) ? ++ties : ++hard;
            }
        }
    }
    report(ms_bad == 0 && mx == 0 && mt == 0 && hard == 0,
           "p6q a8 %s: fused vs hc_read_nax | wht_i8s_prefill: s_x >2ULP %zu (1-2ULP %zu/%zu), x_in %zu, tap %zu; q %zu/%zu "
           "mismatches (%zu +-1 rounding-tie flips, %zu other)", nm, ms_bad, ms, ns, mx, mt, mq, nq, ties, hard);
    report(rq == 0 && rs == 0, "p6q a8 %s: rollback (p6q_hc_a8 = false) == baseline bitwise (q %zu, s_x %zu)", nm, rq, rs);
    {
        size_t hole = 0, stray = 0;
        for (size_t i = 0; i < qn; ++i) {
            const bool sent = qf.as<uint8_t>()[i] == 0xFFu && (i >= nq || qb.as<uint8_t>()[i] != 0xFFu);
            if (i < nq && sent) ++hole;
            if (i >= nq && !sent) ++stray;
        }
        for (size_t i = 0; i < sn; ++i) {
            const bool sent = sf.as<uint32_t>()[i] == 0xFFFFFFFFu;
            if (i < ns && sent) ++hole;
            if (i >= ns && !sent) ++stray;
        }
        size_t hx = 0, sx = 0;
        const bool xok = store_x ? p6o_sentinels_ok(of.x_in, M, D, D, &hx, &sx)
                                 : count_sentinel_u16(of.x_in.as<uint16_t>(), size_t(M + kP6oGuardRows) * D) ==
                                       size_t(M + kP6oGuardRows) * D;
        report(hole == 0 && stray == 0 && xok, "p6q a8 %s: q / s_x complete, guard rows untouched, x_in %s (holes %zu, "
               "stray %zu)", nm, store_x ? "complete" : "never written", hole, stray);
    }
    // Quantizer semantics vs FP64: |q * s_x - WHT(sigma x_in)| <= s_x / 2 (+ FP32 slack) on every element.
    {
        std::vector<double> ref;
        double worst = 0.0;
        size_t viol = 0;
        const uint16_t* xb = ob.x_in.as<uint16_t>();
        for (uint32_t r = 0; r < M; ++r) {
            p6o_wht_ref(w, xb + size_t(r) * D, sign_mode, &ref);
            for (uint32_t b = 0; b < nb; ++b) {
                const float s = sf.as<float>()[size_t(r) * nb + b];
                double amax = 0.0;
                for (uint32_t i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(ref[b * 128 + i]));
                for (uint32_t i = 0; i < 128; ++i) {
                    const size_t k = size_t(r) * D + b * 128 + i;
                    const double e = std::fabs(double(int8_t(qf.as<uint8_t>()[k])) * s - ref[b * 128 + i]);
                    const double lim = 0.5 * double(s) * 1.001 + 1e-5 * amax + 1e-30;
                    worst = std::max(worst, e / (double(s) > 0 ? double(s) : 1.0));
                    viol += e > lim;
                }
            }
        }
        report(viol == 0, "p6q a8 %s: |q s_x - FP64 WHT(x_in)| <= s_x / 2 everywhere (worst %.4f s_x, %zu violations)",
               nm, worst, viol);
    }
}

void test_p6q_hc() {
    std::printf("\n== P6Q: A8 up-mix epilogue (qw4_hc_up_mix_nax_*_wht128_a8) vs hc_read_nax | wht_i8s_prefill; "
                "hc_read_nax M = 5..16 (T16x64 / T64x64) ==\n");
    OptsGuard og;
    {
        Qwen4NaxOpts o = N().opts();
        o.p6o_hc_nax = true;
        o.p6q_hc_a8 = true;
        N().set_opts(o);
    }
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    const P6oHcW w = p6o_make_weights();

    // A8 prefill epilogue.
    p6q_a8_case(dq, w, 64, NaxDenseTile::T64x64, false, 2, true);
    p6q_a8_case(dq, w, 100, NaxDenseTile::T64x64, true, 1, true);
    p6q_a8_case(dq, w, 1024, NaxDenseTile::T64x64, false, 2, false);
    p6q_a8_case(dq, w, 16, NaxDenseTile::T16x64, true, 2, true);   // split-K down + 16-row up-mix
    p6q_a8_case(dq, w, 12, NaxDenseTile::T16x64, false, 1, false);

    // Fast-Verify shapes: hc_read_nax at M = 5..16 on both pinned tiles (0-bit vs the 6-dispatch chain; T16x64 split-K
    // tolerance-checked + 0-bit with p6o_hc_splitk off), FP64 oracle, sentinels, row invariance (M >= 9).
    std::vector<P6oAcc> accs;
    for (uint32_t m = 5; m <= 16; ++m) {
        p6o_run_case(w, {m, true, 0, false, 0, true, NaxDenseTile::T16x64}, &accs);
        p6o_run_case(w, {m, true, (m & 1u) ? 2048u + 64u : 0u, (m & 1u) == 0u, (m & 2u) ? 1u : 2u, true,
                         NaxDenseTile::T64x64}, &accs);
    }
    size_t nbit = 0;
    for (const P6oAcc& a : accs) nbit += a.bit_ok;
    info("p6q hc_read_nax M = 5..16: %zu/%zu cases 0-bit vs the 6-dispatch chain (the rest are T16x64 split-K, "
         "tolerance-checked above)", nbit, accs.size());
}

void test_p6q_bench() {
    std::printf("\n== P6Q paired ABBA: A8 up-mix epilogue (hc_read_nax a8) vs hc_read_nax + wht_i8s_prefill, ratio = B / A "
                "(> 1 => fused faster) ==\n");
    OptsGuard og;
    {
        Qwen4NaxOpts o = N().opts();
        o.p6o_hc_nax = true;
        o.p6q_hc_a8 = true;
        N().set_opts(o);
    }
    DqKernels dq;
    REQUIRE_OK(dq.init(*g_gpu->dev));
    const P6oHcW w = p6o_make_weights();
    // A8 prefill epilogue: A = hc_read_nax(a8) [x_in stored | not], B = hc_read_nax | barrier | wht_i8s_prefill(x_in).
    std::printf("  %-34s %10s %10s %8s %18s | %10s %10s %8s %18s\n", "workload", "A gpu us", "B gpu us", "gpu x",
                "[min, max]", "A wall us", "B wall us", "wall x", "[min, max]");
    double lg = 0;
    int nbm = 0;
    for (uint32_t M : {1024u, 2048u, 4096u}) {
        const P6oHcCase c{M, true, 0, false, 0, true, NaxDenseTile::T64x64};
        Buf x = make_buf_from(rand_bf16(size_t(M + kP6oGuardRows) * w.W, -2.0f, 2.0f));
        P6oHcOut oa = p6o_alloc_out(w, M, 0), ob = p6o_alloc_out(w, M, 0);
        Buf qa = make_buf(size_t(M) * w.D), qbb = make_buf(size_t(M) * w.D);
        Buf sa = make_buf(size_t(M) * (w.D / 128u) * 4u), sbb = make_buf(size_t(M) * (w.D / 128u) * 4u);
        for (int v = 0; v < 2; ++v) {
            const bool with_x = v == 0;
            auto ea = [&](MetalCommandStream& s) {
                NaxHcReadArgs a = p6o_args(w, x, oa, c);
                a.a8 = true; a.q = qa.view(); a.s_x = sa.view(); a.sign_mode = 2; a.seed = kP6oSeed;
                if (!with_x) a.x_in = BufferView{};
                return N().hc_read_nax(s, K(), a);
            };
            auto eb = [&](MetalCommandStream& s) {
                TRY_ST(N().hc_read_nax(s, K(), p6o_args(w, x, ob, c)));
                bar(s);
                DqI8sArgs ia{};
                ia.x = ob.x_in.view(); ia.signs.mode = 2; ia.signs.seed = kP6oSeed;
                ia.act.q = qbb.view(); ia.act.s_x = sbb.view(); ia.act.x_stride = w.D; ia.rows = M; ia.cols = w.D;
                return dq.wht_i8s_prefill(s, ia);
            };
            const uint32_t reps = M <= 1024u ? 8u : (M <= 2048u ? 4u : 2u);
            const P6oAbba r = p6o_abba(ea, eb, 10, reps);
            char nm[96];
            std::snprintf(nm, sizeof nm, "a8 T=%u %s", M, with_x ? "(x_in stored)" : "(no x_in)    ");
            std::printf("  %-34s %10.1f %10.1f %7.3fx [%6.3f, %6.3f] | %10.1f %10.1f %7.3fx [%6.3f, %6.3f]%s\n", nm,
                        r.gpu.a_us, r.gpu.b_us, r.gpu.speedup, r.gpu.r_min, r.gpu.r_max, r.a_wall, r.b_wall, r.wall,
                        r.w_min, r.w_max, r.gpu.r_min > 1.0 ? "  CLEAN WIN" : "");
            report(std::isfinite(r.gpu.a_us) && r.gpu.a_us > 0, "p6q ABBA %s ran", nm);
            lg += std::log(r.gpu.speedup);
            ++nbm;
        }
    }
    std::printf("  a8 geomean over %d cells: gpu %.3fx\n", nbm, std::exp(lg / nbm));
}

// =========================================================================================================
// P6R (tests `p6r_qsa`, `p6r_gdn`): 16K QSA sparse attention (qw4_attn_prefill_nax_sparse_bq8g8_p6r + cutoff
// policy, rollback DYNAMO_NO_P6R_QSA16K) and guarded-FP16 mixed-precision GDN (qw4_gdn_prefill_nax_{prep,scan}_p6r,
// rollback DYNAMO_NO_P6R_GDN_MIXED).
// =========================================================================================================
enum class P6rSparse : uint32_t { Bq8g8 = 0, Bq2g8, Bq32, Bq4g8, V2 };

const char* p6r_sparse_name(P6rSparse w) {
    switch (w) {
    case P6rSparse::Bq8g8: return "bq8g8";
    case P6rSparse::Bq2g8: return "bq2g8";
    case P6rSparse::Bq32: return "bq32";
    case P6rSparse::Bq4g8: return "bq4g8";
    case P6rSparse::V2: return "v2";
    }
    return "?";
}

// Dense-regime rows -> qw4_attn_prefill_nax_dense, every sparse row -> ONE explicitly chosen sparse kernel
// (mirrors Qwen4NaxKernels::attention's parameter defaults, like p6m_attn_encode).
Status p6r_attn_encode(MetalCommandStream& s, const AttnArgs& a, P6rSparse which) {
    if (which == P6rSparse::Bq2g8) return p6m_attn_encode(s, a, P6mSparse::Bq2g8);
    if (which == P6rSparse::Bq32) return p6m_attn_encode(s, a, P6mSparse::Bq32);
    if (which == P6rSparse::Bq4g8) return p6m_attn_encode(s, a, P6mSparse::Bq4g8);
    const uint32_t D = a.head_dim;
    auto od = [](uint32_t v, uint32_t d) { return v != 0u ? v : d; };
    Qw4NaxAttnParams p{};
    p.rows = a.rows;
    p.pos0 = a.pos0;
    p.heads = a.heads;
    p.hk = a.hk;
    p.page_tokens = a.page_tokens;
    p.q_head_stride = od(a.q_head_stride, D);
    p.g_head_stride = od(a.g_head_stride, D);
    p.o_head_stride = od(a.o_head_stride, D);
    p.q_row_stride = od(a.q_row_stride, a.heads * p.q_head_stride);
    p.g_row_stride = od(a.g_row_stride, a.heads * p.g_head_stride);
    p.o_row_stride = od(a.o_row_stride, a.heads * p.o_head_stride);
    p.sel_stride = a.sel_stride;
    p.scale = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(float(D));
    const uint64_t t_max_dense = uint64_t(kQsaBudgetGroups) * QW4_QSA_RATIO + 2u;
    const uint32_t n_dense = uint64_t(a.pos0) > t_max_dense
                                 ? 0u
                                 : uint32_t(std::min<uint64_t>(a.rows, t_max_dense - a.pos0 + 1u));
    const std::array<BufferView, 8> bufs = {a.q, a.gate, a.k_pool, a.v_pool, a.page_table, a.sel, a.sel_count, a.out};
    if (n_dense > 0) {
        p.row_lo = 0;
        p.row_hi = n_dense;
        p6i_dispatch(s, N().pipeline(NaxKernel::AttnDense), (n_dense + 31u) / 32u, a.heads, 256u, bufs, p);
    }
    if (n_dense < a.rows) {
        p.row_lo = n_dense;
        p.row_hi = a.rows;
        const uint32_t t_lo = a.pos0 + n_dense, t_hi = a.pos0 + a.rows - 1u;
        if (which == P6rSparse::V2)
            p6i_dispatch(s, N().pipeline(NaxKernel::AttnSparseBq2G8P6r), (t_hi >> 1) - (t_lo >> 1) + 1u, a.hk, 256u,
                         bufs, p);
        else
            p6i_dispatch(s, N().pipeline(NaxKernel::AttnSparseBq8G8P6r), t_hi / kP6rQsaBq - t_lo / kP6rQsaBq + 1u,
                         a.hk, 256u, bufs, p);
    }
    return Status::Ok();
}

struct P6rSelStats {
    double overlap = 0;  // mean |sel(t) n sel(t - 1)| / max(|sel(t)|, |sel(t - 1)|) over consecutive sparse rows
    double union8 = 0;   // mean union size (groups) of the 8-token tiles on the absolute pos / 8 grid
    double sel_mean = 0; // mean |sel(t)|
};

// QSA selections from the M2 indexer (Qwen4Kernels::qsa_score + qsa_topk, budget 512) driven by indexer queries
// following an AR(1) walk iq_r = sqrt(1 - eps^2) iq_{r-1} + eps n_r. eps = 1: independent rows (== make_selection,
// consecutive overlap ~ 512 / cg); small eps: the strongly correlated consecutive-token selections of a real model
// (the generator is calibrated on the measured overlap, see p6r_calibrated_selection). Fills `visible` (contract
// §6.5) when requested.
bool p6r_selection(uint32_t pos0, uint32_t R, float eps, uint64_t seed, Buf& sel, Buf& cnt,
                   std::vector<std::vector<uint32_t>>* visible, P6rSelStats* st) {
    const uint32_t ng = (pos0 + R) / 4u;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<uint16_t> pool(size_t(ng) * kQd);
    for (auto& x : pool) x = f2bf(u(rng));
    std::vector<float> cur(size_t(4) * kQd);
    for (auto& x : cur) x = u(rng);
    std::vector<uint16_t> iq(size_t(R) * 4u * kQd);
    const float keep = std::sqrt(std::max(0.0f, 1.0f - eps * eps));
    for (uint32_t r = 0; r < R; ++r) {
        if (r > 0)
            for (auto& x : cur) x = keep * x + eps * u(rng);
        for (size_t i = 0; i < cur.size(); ++i) iq[size_t(r) * cur.size() + i] = f2bf(cur[i]);
    }
    Buf bpool = make_buf_from(pool), biq = make_buf_from(iq), sc = make_buf(size_t(R) * ng * 4u);
    sel = make_buf(size_t(R) * kQsaBudgetGroups * 4u);
    cnt = make_buf(size_t(R) * 4u);
    const Status rs = run_frame([&](MetalCommandStream& s) {
        QsaScoreArgs a{biq.view(), bpool.view(), sc.view(), R, pos0, 4, 0, kQd, ng};
        TRY_ST(K().qsa_score(s, a));
        bar(s);
        QsaTopkArgs t{sc.view(), sel.view(), cnt.view(), R, pos0, kQsaBudgetGroups, ng, 0};
        return K().qsa_topk(s, t);
    });
    if (!rs.ok()) {
        report(false, "p6r_selection: %s", rs.message.c_str());
        return false;
    }
    auto row = [&](uint32_t r) {
        const int* sr = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
        const uint32_t n = cnt.as<uint32_t>()[r];
        std::vector<uint32_t> g(n);
        for (uint32_t i = 0; i < n; ++i) g[i] = uint32_t(sr[i]);
        std::sort(g.begin(), g.end());
        return g;
    };
    auto sparse = [&](uint32_t r) { return (pos0 + r + 1u) / 4u > kQsaBudgetGroups; };
    if (st != nullptr) {
        *st = P6rSelStats{};
        double ov = 0, un = 0, sm = 0;
        size_t nov = 0, nun = 0, nsm = 0;
        std::vector<uint32_t> prev;
        bool have_prev = false;
        for (uint32_t r = 0; r < R; ++r) {
            if (!sparse(r)) {
                have_prev = false;
                continue;
            }
            std::vector<uint32_t> g = row(r);
            sm += double(g.size());
            ++nsm;
            if (have_prev && !g.empty() && !prev.empty()) {
                std::vector<uint32_t> isect;
                std::set_intersection(g.begin(), g.end(), prev.begin(), prev.end(), std::back_inserter(isect));
                ov += double(isect.size()) / double(std::max(g.size(), prev.size()));
                ++nov;
            }
            prev = std::move(g);
            have_prev = true;
        }
        for (uint32_t t0 = ((pos0 + 7u) / 8u) * 8u; t0 + 8u <= pos0 + R; t0 += 8u) {
            if (!sparse(t0 - pos0)) continue;
            std::vector<uint32_t> uni;
            for (uint32_t q = 0; q < 8u; ++q) {
                const std::vector<uint32_t> g = row(t0 - pos0 + q);
                std::vector<uint32_t> m;
                std::set_union(uni.begin(), uni.end(), g.begin(), g.end(), std::back_inserter(m));
                uni = std::move(m);
            }
            un += double(uni.size());
            ++nun;
        }
        st->overlap = nov ? ov / double(nov) : 0.0;
        st->union8 = nun ? un / double(nun) : 0.0;
        st->sel_mean = nsm ? sm / double(nsm) : 0.0;
    }
    if (visible != nullptr) {
        visible->assign(R, {});
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t t = pos0 + r, cg = (t + 1u) / 4u;
            if (!sparse(r)) {
                for (uint32_t q = 0; q <= t; ++q) (*visible)[r].push_back(q);
                continue;
            }
            for (uint32_t g : row(r))
                for (uint32_t o = 0; o < 4u; ++o) (*visible)[r].push_back(4u * g + o);
            for (uint32_t q = 4u * cg; q <= t; ++q) (*visible)[r].push_back(q);
        }
    }
    return true;
}

// Target consecutive-token overlap of the "realistic" selections (the brief: consecutive tokens share 75-90% of
// their selected groups). The AR(1) step eps is picked per pos0 from a short calibration sweep (256 rows).
constexpr double kP6rTargetOverlap = 0.85;

float p6r_calibrate_eps(uint32_t pos0) {
    float best = 0.1f;
    double best_d = 1e9;
    for (float eps : {0.02f, 0.035f, 0.05f, 0.07f, 0.1f, 0.14f, 0.2f}) {
        Buf sel, cnt;
        P6rSelStats st;
        if (!p6r_selection(pos0, 256u, eps, 0x5EEDull + pos0, sel, cnt, nullptr, &st)) break;
        const double d = std::fabs(st.overlap - kP6rTargetOverlap);
        if (d < best_d) {
            best_d = d;
            best = eps;
        }
    }
    return best;
}

struct P6rStrides {
    uint32_t q_pad = 0, o_row_pad = 0, o_head_gap = 0;
};

// Runs bq8g8 and the bq2g8 control on identical inputs: sentinels / stride gaps, bq8g8 vs bq2g8, and the
// `oracle_rows` (all rows when empty and R <= 32) vs the FP64 oracle, bq8g8 no less accurate than bq2g8.
void p6r_qsa_case(KvFixture& f, uint32_t pos0, uint32_t R, const std::vector<uint16_t>& qg_rows, uint32_t qgs, Buf& sel,
                  Buf& cnt, const std::vector<std::vector<uint32_t>>& visible, std::vector<uint32_t> oracle_rows,
                  P6rStrides st, const char* tag, double* worst_rel8 = nullptr, double* worst_rel2 = nullptr) {
    const uint32_t Dh = f.Dh;
    const uint32_t ohs = Dh + st.o_head_gap, ors = f.H * ohs + st.o_row_pad, qrs = qgs + st.q_pad;
    std::vector<uint16_t> qg(size_t(R) * qrs, f2bf(0.0f));
    for (uint32_t r = 0; r < R; ++r) std::memcpy(&qg[size_t(r) * qrs], &qg_rows[size_t(r) * qgs], size_t(qgs) * 2);
    Buf bqg = make_buf_from(qg);
    Buf o8 = make_buf(size_t(R) * ors * 2), o2 = make_buf(size_t(R) * ors * 2);
    fill_sentinel(o8);
    fill_sentinel(o2);
    auto mk = [&](const Buf& o) {
        AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
        a.q_row_stride = qrs; a.g_row_stride = qrs; a.o_row_stride = ors; a.o_head_stride = ohs;
        a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
        return a;
    };
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        TRY_ST(p6r_attn_encode(s, mk(o8), P6rSparse::Bq8g8));
        return p6r_attn_encode(s, mk(o2), P6rSparse::Bq2g8);
    }));
    const size_t n = size_t(R) * f.H * Dh;
    std::vector<uint16_t> g8(n), g2(n);
    size_t gap_written = 0;
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < f.H; ++h) {
            const size_t src = size_t(r) * ors + size_t(h) * ohs;
            std::memcpy(&g8[(size_t(r) * f.H + h) * Dh], o8.as<uint16_t>() + src, size_t(Dh) * 2);
            std::memcpy(&g2[(size_t(r) * f.H + h) * Dh], o2.as<uint16_t>() + src, size_t(Dh) * 2);
            for (uint32_t e = Dh; e < ohs; ++e) gap_written += o8.as<uint16_t>()[src + e] != 0xFFFFu;
        }
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t e = f.H * ohs; e < ors; ++e) gap_written += o8.as<uint16_t>()[size_t(r) * ors + e] != 0xFFFFu;
    const size_t sent = count_sentinel_u16(g8.data(), n);
    report(sent == 0 && gap_written == 0, "%s: 0 surviving sentinels (%zu), 0 writes into stride gaps (%zu)", tag, sent,
           gap_written);
    char nm[220];
    std::snprintf(nm, sizeof nm, "%s: bq8g8 vs bq2g8 (production control)", tag);
    check_tol(nm, bf16_to_d(g8.data(), n), bf16_to_d(g2.data(), n), Tol{1.5e-2, 6e-3});
    if (oracle_rows.empty() && R <= 32u) {
        oracle_rows.resize(R);
        std::iota(oracle_rows.begin(), oracle_rows.end(), 0u);
    }
    if (oracle_rows.empty()) return;
    std::vector<double> ref, got8, got2;
    for (uint32_t r : oracle_rows) {
        for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg_rows.data() + size_t(r) * qgs, 2 * Dh, visible[r], h, ref);
        for (size_t i = 0; i < size_t(f.H) * Dh; ++i) {
            got8.push_back(bf2f(g8[size_t(r) * f.H * Dh + i]));
            got2.push_back(bf2f(g2[size_t(r) * f.H * Dh + i]));
        }
    }
    // {4e-3, 4e-3}: the BF16-P / BF16-output floor (production bq2g8 measures rel_l2 ~2.5e-3 on the same oracle).
    const Tol tol_oracle{4e-3, 4e-3};
    std::snprintf(nm, sizeof nm, "%s: bq8g8 vs FP64 oracle (%zu rows)", tag, oracle_rows.size());
    check_tol(nm, got8, ref, tol_oracle);
    const TolResult c8 = measure_tol(got8, ref, tol_oracle), c2 = measure_tol(got2, ref, tol_oracle);
    report(c8.max_err <= c2.max_err + 2.5e-4 && c8.rel <= 1.1 * c2.rel + 1e-4,
           "%s: bq8g8 no less accurate than production bq2g8 (max_abs %.3e vs %.3e, rel_l2 %.3e vs %.3e)", tag, c8.max_err,
           c2.max_err, c8.rel, c2.rel);
    if (worst_rel8 != nullptr) *worst_rel8 = std::max(*worst_rel8, c8.rel);
    if (worst_rel2 != nullptr) *worst_rel2 = std::max(*worst_rel2, c2.rel);
}

// Encodes rows [pos0, pos0 + R) split at absolute `cut` (multiple of 64): rows below with `lo`, the rest with `hi`
// (sub-views per span, exactly like separate 64-grid calls).
Status p6r_split_encode(MetalCommandStream& s, KvFixture& f, const Buf& bqg, const Buf& out, const Buf& sel,
                        const Buf& cnt, uint32_t pos0, uint32_t R, uint32_t cut, P6rSparse lo, P6rSparse hi) {
    const uint32_t HD = f.H * f.Dh, qgs = f.H * 2 * f.Dh;
    const uint32_t rc = cut <= pos0 ? 0u : std::min(R, cut - pos0);
    for (int part = 0; part < 2; ++part) {
        const uint32_t r0 = part == 0 ? 0u : rc, r1 = part == 0 ? rc : R;
        if (r1 <= r0) continue;
        AttnArgs a = attn_args(f, bqg, out, pos0 + r0, r1 - r0, f.kpool.view(), f.vpool.view(), f.pt.view());
        a.q = bqg.from(uint64_t(r0) * qgs * 2u);
        a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(f.Dh) * 2u);
        a.out = out.from(uint64_t(r0) * HD * 2u);
        a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u); a.sel_count = cnt.from(uint64_t(r0) * 4u);
        TRY_ST(p6r_attn_encode(s, a, part == 0 ? lo : hi));
    }
    return Status::Ok();
}

void test_p6r_qsa() {
    std::printf("\n== P6R: qw4_attn_prefill_nax_sparse_bq8g8_p6r (BQ=8 x G<=8, BK=32, TG bitmap union, 29064 B TG) + "
                "attention() cutoff policy: FP64 oracle, controls, 64-grid parity, rollback, paired GPU ABBA ==\n");
    OptsGuard og;
    const bool env_on = env_set("DYNAMO_P6R_QSA16K") && !env_set("DYNAMO_NO_P6R_QSA16K");
    report(N().opts().p6r_qsa16k == env_on,
           "Qwen4NaxKernels::init parsed DYNAMO_P6R_QSA16K/DYNAMO_NO_P6R_QSA16K (p6r_qsa16k=%d)",
           int(N().opts().p6r_qsa16k));
    {
        const MetalPipeline& pl = N().pipeline(NaxKernel::AttnSparseBq8G8P6r);
        report(pl.max_threads_per_threadgroup >= 256u, "bq8g8_p6r max_threads_per_threadgroup = %u >= 256",
               pl.max_threads_per_threadgroup);
    }
    const uint32_t Dh = 256;
    double worst8 = 0, worst2 = 0;

    // 1. Independent (indexer) selections, G = 8: aligned / unaligned pos0, ragged R (nq = 1..8 on edge tiles,
    //    Phase B t % 4 = 0..3), > 1 bitmap window at pos0 = 20000 (cg up to 5008 > 4096 groups).
    for (uint32_t pos0 : {2051u, 4096u, 4099u, 8192u, 16389u, 20000u}) {
        const uint32_t Rmax = 64;
        KvFixture f = make_kv(pos0 + Rmax, 1);
        kv_host_write(f, pos0 + Rmax, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, Rmax);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!p6r_selection(pos0, Rmax, 1.0f, 0xA11CEull + pos0, sel, cnt, &visible, nullptr)) return;
        for (uint32_t R : {1u, 3u, 7u, 8u, 9u, 17u, 64u}) {
            char tag[96];
            std::snprintf(tag, sizeof tag, "indep G=8 pos0=%u R=%u", pos0, R);
            std::vector<uint32_t> rows;
            if (R == 64u) rows = {0u, 7u, 8u, 31u, 32u, 63u};
            p6r_qsa_case(f, pos0, R, qg, qgs, sel, cnt, visible, rows, P6rStrides{}, tag, &worst8, &worst2);
        }
    }
    // 2. Correlated (calibrated) selections, G = 8, and GQA ratios G = 4 / 2 / 1 (H = 8 / 4 / 2).
    for (uint32_t H : {16u, 8u, 4u, 2u}) {
        const uint32_t pos0 = H == 16u ? 8195u : 4097u, R = 40;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        f.H = H;
        const uint32_t qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, R);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!p6r_selection(pos0, R, 0.05f, 0xC0DEull + H, sel, cnt, &visible, nullptr)) return;
        char tag[96];
        std::snprintf(tag, sizeof tag, "correlated G=%u pos0=%u R=%u", H / 2u, pos0, R);
        p6r_qsa_case(f, pos0, R, qg, qgs, sel, cnt, visible, {0u, 1u, 5u, 12u, 13u, 22u, 31u, 39u}, P6rStrides{}, tag,
                     &worst8, &worst2);
    }
    // 3. Custom unions (empty / overlapping / disjoint / ragged / newest groups / large) + padded strides.
    for (uint32_t H : {16u, 8u, 2u}) {
        for (uint32_t pos0 : {8193u, 16386u}) {
            const uint32_t R = 37;
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            f.H = H;
            const uint32_t qgs = f.H * 2 * Dh;
            const auto qg = make_qg(f, R);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            p6m_custom_selection(pos0, R, 0x9650u + pos0 + H, sel, cnt, visible);
            char tag[120];
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u", H / 2u, pos0, R);
            p6r_qsa_case(f, pos0, R, qg, qgs, sel, cnt, visible, {}, P6rStrides{}, tag, &worst8, &worst2);
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u padded q/gate/out strides", H / 2u, pos0, R);
            p6r_qsa_case(f, pos0, R, qg, qgs, sel, cnt, visible, {}, P6rStrides{64u, 136u, 24u}, tag, &worst8, &worst2);
        }
    }
    info("bq8g8 vs FP64 oracle: worst rel_l2 %.3e (production bq2g8 on the same rows: %.3e). The P6R parity target "
         "rel_l2 <= 5e-4 sits below this BF16-P / BF16-output floor, which every sparse kernel shares.", worst8, worst2);

    // 4. 64-grid / 8-grid chunk parity (0-bit): one call vs the same rows split into several calls.
    auto chunk_parity = [&](uint32_t pos0, uint32_t R, const std::vector<uint32_t>& cuts, const char* what) {
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        Buf bqg = make_buf_from(make_qg(f, R)), o_cold = make_buf(size_t(R) * HD * 2), o_chunk = make_buf(size_t(R) * HD * 2);
        fill_sentinel(o_cold);
        fill_sentinel(o_chunk);
        Buf sel, cnt;
        if (!p6r_selection(pos0, R, 0.05f, 0xF00Dull + pos0, sel, cnt, nullptr, nullptr)) return;
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, o_cold, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return p6r_attn_encode(s, a, P6rSparse::Bq8g8);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            uint32_t r0 = 0;
            for (size_t i = 0; i <= cuts.size(); ++i) {
                const uint32_t r1 = i < cuts.size() ? cuts[i] : R;
                AttnArgs a = attn_args(f, bqg, o_chunk, pos0 + r0, r1 - r0, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                a.out = o_chunk.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(p6r_attn_encode(s, a, P6rSparse::Bq8g8));
                r0 = r1;
            }
            return Status::Ok();
        }));
        size_t diff = 0;
        for (size_t i = 0; i < size_t(R) * HD; ++i) diff += o_cold.as<uint16_t>()[i] != o_chunk.as<uint16_t>()[i];
        report(diff == 0 && count_sentinel_u16(o_cold.as<uint16_t>(), size_t(R) * HD) == 0,
               "bq8g8 %s (0-bit diff: %zu BF16 words differ)", what, diff);
    };
    chunk_parity(2048u, 128u, {64u}, "64-grid parity: cold [2048,2176) == [2048,2112) + [2112,2176) (dense->sparse)");
    chunk_parity(4096u, 128u, {64u}, "64-grid parity: cold [4096,4224) == [4096,4160) + [4160,4224)");
    chunk_parity(4096u, 16u, {8u}, "8-grid parity: cold [4096,4112) == [4096,4104) + [4104,4112)");
    chunk_parity(16384u, 192u, {64u, 128u}, "64-grid parity: cold [16384,16576) == 3 x 64-row calls");
    chunk_parity(20416u, 128u, {64u}, "64-grid parity, 2 bitmap windows: cold [20416,20544) == 2 x 64-row calls");

    // 5. Production dispatch (Qwen4NaxKernels::attention): p6r on == bq32 below the cutoff + bq8g8 above (0-bit);
    //    rollback (p6r_qsa16k = false) == the pre-P6R dispatch bq32 below p6m_qsa_bq32_cutoff + bq2g8 above (0-bit);
    //    the production split itself is 64-grid invariant.
    {
        const Qwen4NaxOpts base = N().opts();
        Qwen4NaxOpts on = base, off = base;
        on.p6r_qsa16k = true;
        off.p6r_qsa16k = false;
        const uint32_t cut_new = on.p6r_qsa_bq32_cutoff, cut_old = off.p6m_qsa_bq32_cutoff;
        for (const uint32_t cut : {cut_new, cut_old}) {
            const uint32_t pos0 = cut - 64u, R = 192;
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
            Buf bqg = make_buf_from(make_qg(f, R));
            Buf sel, cnt;
            if (!p6r_selection(pos0, R, 0.05f, 0xD15Eull + cut, sel, cnt, nullptr, nullptr)) return;
            Buf o_on = make_buf(size_t(R) * HD * 2), o_off = make_buf(size_t(R) * HD * 2);
            Buf e_on = make_buf(size_t(R) * HD * 2), e_off = make_buf(size_t(R) * HD * 2), o_ch = make_buf(size_t(R) * HD * 2);
            for (const Buf* b : {&o_on, &o_off, &e_on, &e_off, &o_ch}) fill_sentinel(*b);
            auto mk = [&](const Buf& o) {
                AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return a;
            };
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                N().set_opts(on);
                TRY_ST(N().attention(s, mk(o_on)));
                N().set_opts(off);
                TRY_ST(N().attention(s, mk(o_off)));
                N().set_opts(base);
                TRY_ST(p6r_split_encode(s, f, bqg, e_on, sel, cnt, pos0, R, cut_new, P6rSparse::Bq32, P6rSparse::Bq8g8));
                return p6r_split_encode(s, f, bqg, e_off, sel, cnt, pos0, R, cut_old, P6rSparse::Bq32, P6rSparse::Bq2g8);
            }));
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                N().set_opts(on);
                for (uint32_t r0 = 0; r0 < R; r0 += 64u) {
                    AttnArgs a = attn_args(f, bqg, o_ch, pos0 + r0, 64u, f.kpool.view(), f.vpool.view(), f.pt.view());
                    a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                    a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                    a.out = o_ch.from(uint64_t(r0) * HD * 2u);
                    a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                    a.sel_count = cnt.from(uint64_t(r0) * 4u);
                    TRY_ST(N().attention(s, a));
                }
                N().set_opts(base);
                return Status::Ok();
            }));
            const size_t nb = size_t(R) * HD * 2;
            report(same_bytes(o_on.as<uint8_t>(), e_on.as<uint8_t>(), nb) &&
                       count_sentinel_u16(o_on.as<uint16_t>(), nb / 2) == 0,
                   "attention() p6r on, [%u,%u): == bq32 [.., %u) + bq8g8 [%u, ..) (0-bit)", pos0, pos0 + R, cut_new,
                   cut_new);
            report(same_bytes(o_off.as<uint8_t>(), e_off.as<uint8_t>(), nb),
                   "attention() DYNAMO_NO_P6R_QSA16K rollback, [%u,%u): == pre-P6R bq32 [.., %u) + bq2g8 [%u, ..) (0-bit)",
                   pos0, pos0 + R, cut_old, cut_old);
            report(same_bytes(o_on.as<uint8_t>(), o_ch.as<uint8_t>(), nb),
                   "attention() p6r on, [%u,%u): cold == 3 x 64-row calls across the cutoff (0-bit)", pos0, pos0 + R);
        }
    }

}

// On demand (`test_qwen4_nax p6r_qsa_bench`): paired GPU ABBA, Qwen4 geometry H = 16, Hk = 2, D = 256, budget 512,
// rows = 2048. Correlated selections (consecutive overlap calibrated to ~0.85) drive the cutoff policy; independent
// selections are the pessimistic bound (overlap ~ 512 / cg) and are reported alongside.
void test_p6r_qsa_bench() {
    std::printf("\n== P6R QSA sparse paired GPU ABBA: bq8g8_p6r vs bq2g8 / bq32, attention() P6R vs pre-P6R ==\n");
    OptsGuard og;
    const uint32_t Dh = 256;
    std::printf("\n  -- paired GPU ABBA (H=16 Hk=2 D=256 budget=512 rows=2048), cycle 0 dropped, 5 measured cycles x 1 rep, "
                "ratio B / A (> 1 => A faster) --\n");
    for (uint32_t pos0 : {2048u, 4096u, 8192u, 12288u, 14336u}) {
        const uint32_t R = 2048;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), oa = make_buf(size_t(R) * HD * 2), ob = make_buf(size_t(R) * HD * 2);
        const float eps_c = p6r_calibrate_eps(pos0);
        for (int dist = 0; dist < 2; ++dist) {
            const bool corr = dist == 0;
            Buf sel, cnt;
            P6rSelStats st;
            std::vector<std::vector<uint32_t>> visible;
            if (!p6r_selection(pos0, R, corr ? eps_c : 1.0f, 0xBEEFull + pos0 + uint64_t(dist), sel, cnt,
                               corr && pos0 == 14336u ? &visible : nullptr, &st))
                return;
            std::printf("  pos0=%u %s selections (eps %.3f): consecutive overlap %.3f, mean |sel| %.1f, mean union of 8 "
                        "tokens %.1f groups\n", pos0, corr ? "correlated " : "independent", corr ? eps_c : 1.0f, st.overlap,
                        st.sel_mean, st.union8);
            auto mk = [&](const Buf& o) {
                AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return a;
            };
            for (P6rSparse b : {P6rSparse::Bq2g8, P6rSparse::Bq32}) {
                auto run_a = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(oa), P6rSparse::Bq8g8); };
                auto run_b = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(ob), b); };
                const AbbaResult r = abba(run_a, run_b, 5, 1);
                char nm[128];
                std::snprintf(nm, sizeof nm, "%s pos0=%u bq8g8 vs %s", corr ? "corr " : "indep", pos0, p6r_sparse_name(b));
                print_abba(nm, "bq8g8", p6r_sparse_name(b), r);
                report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
            }
            {
                const Qwen4NaxOpts base = N().opts();
                Qwen4NaxOpts on = base, off = base;
                on.p6r_qsa16k = true;
                off.p6r_qsa16k = false;
                off.p6r_qsa16k_v2 = false; // pre-P6R: bq32 + bq2g8
                auto run_a = [&](MetalCommandStream& s) { N().set_opts(on); return N().attention(s, mk(oa)); };
                auto run_b = [&](MetalCommandStream& s) { N().set_opts(off); return N().attention(s, mk(ob)); };
                const AbbaResult r = abba(run_a, run_b, 5, 1);
                N().set_opts(base);
                char nm[128];
                std::snprintf(nm, sizeof nm, "%s pos0=%u attention() P6R vs pre-P6R", corr ? "corr " : "indep", pos0);
                print_abba(nm, "p6r", "pre", r);
                report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
            }
            if (!visible.empty()) {
                // Sampled oracle rows at the 16K benchmark shape (full FP64 on 2048 rows would dominate the run).
                std::vector<uint32_t> rows;
                for (uint32_t r = 0; r < R; r += 131u) rows.push_back(r);
                rows.push_back(R - 1u);
                p6r_qsa_case(f, pos0, R, qg, qgs, sel, cnt, visible, rows, P6rStrides{},
                             "bench shape corr pos0=14336 R=2048 (sampled rows)");
            }
        }
    }
}

// =========================================================================================================
// P6R wave 2 (tests `p6r_qsa_v2` (G0) and `p6r_qsa_v2_bench` (on demand)): qw4_attn_prefill_nax_sparse_bq2g8_p6r,
// the 0-bit bq2g8 replacement behind opts().p6r_qsa16k_v2 (rollback DYNAMO_NO_P6R_QSA16K_V2=1).
// =========================================================================================================
struct P6r2SelStats {
    double overlap = 0;                   // mean |sel(t) n sel(t - 1)| / max(|sel(t)|, |sel(t - 1)|), sparse rows
    double union2 = 0, union4 = 0, union8 = 0; // mean union (groups) of aligned 2 / 4 / 8-token tiles, sparse rows
    double sel_mean = 0;
};

// Direct keep-fraction QSA selections: each sparse row keeps round(keep * 512) groups of the previous row and draws
// the rest uniformly from the groups [0, cg(t)) the previous row did not select (falling back to its dropped groups
// only when that pool runs dry near the dense boundary), so the consecutive overlap is exactly `keep` wherever
// cg(t) >= 1024 - keep * 512. Dense-regime rows carry the identity selection (as qw4_qsa_topk writes it). Rows are
// strictly ascending. Fills `visible` (contract §6.5) and `st` when requested.
void p6r2_keep_selection(uint32_t pos0, uint32_t R, double keep, uint64_t seed, Buf& sel, Buf& cnt,
                         std::vector<std::vector<uint32_t>>* visible, P6r2SelStats* st) {
    const uint32_t B = kQsaBudgetGroups;
    sel = make_buf(size_t(R) * B * 4u);
    cnt = make_buf(size_t(R) * 4u);
    std::mt19937_64 rng(seed);
    std::vector<std::vector<uint32_t>> rows(R);
    std::vector<uint32_t> prev;
    std::vector<uint8_t> in_prev;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = pos0 + r, cg = (t + 1u) / 4u;
        std::vector<uint32_t> cur;
        if (cg <= B) {
            cur.resize(cg);
            std::iota(cur.begin(), cur.end(), 0u);
        } else {
            in_prev.assign(cg, 0u);
            for (uint32_t g : prev) in_prev[g] = 1u;
            std::vector<uint32_t> kept = prev;
            std::shuffle(kept.begin(), kept.end(), rng);
            const size_t nkeep = std::min(kept.size(), size_t(std::lround(keep * double(B))));
            cur.assign(kept.begin(), kept.begin() + long(nkeep));
            std::vector<uint32_t> fresh;
            fresh.reserve(cg);
            for (uint32_t g = 0; g < cg; ++g)
                if (!in_prev[g]) fresh.push_back(g);
            const size_t need = B - cur.size();
            for (size_t i = 0; i < std::min(need, fresh.size()); ++i) {
                std::uniform_int_distribution<size_t> d(i, fresh.size() - 1u);
                std::swap(fresh[i], fresh[d(rng)]);
                cur.push_back(fresh[i]);
            }
            for (size_t i = nkeep; cur.size() < B && i < kept.size(); ++i) cur.push_back(kept[i]);
            std::sort(cur.begin(), cur.end());
        }
        int* sr = sel.as<int>() + size_t(r) * B;
        for (size_t i = 0; i < cur.size(); ++i) sr[i] = int(cur[i]);
        cnt.as<uint32_t>()[r] = uint32_t(cur.size());
        rows[r] = cur;
        prev = std::move(cur);
    }
    auto sparse = [&](uint32_t r) { return (pos0 + r + 1u) / 4u > B; };
    if (st != nullptr) {
        *st = P6r2SelStats{};
        double ov = 0, sm = 0;
        size_t nov = 0, nsm = 0;
        for (uint32_t r = 0; r < R; ++r) {
            if (!sparse(r)) continue;
            sm += double(rows[r].size());
            ++nsm;
            if (r > 0 && sparse(r - 1u)) {
                std::vector<uint32_t> isect;
                std::set_intersection(rows[r].begin(), rows[r].end(), rows[r - 1u].begin(), rows[r - 1u].end(),
                                      std::back_inserter(isect));
                ov += double(isect.size()) / double(std::max(rows[r].size(), rows[r - 1u].size()));
                ++nov;
            }
        }
        auto tile_union = [&](uint32_t bq) {
            double un = 0;
            size_t n = 0;
            for (uint32_t t0 = ((pos0 + bq - 1u) / bq) * bq; t0 + bq <= pos0 + R; t0 += bq) {
                if (!sparse(t0 - pos0)) continue;
                std::vector<uint32_t> uni;
                for (uint32_t qi = 0; qi < bq; ++qi) {
                    const std::vector<uint32_t>& g = rows[t0 - pos0 + qi];
                    std::vector<uint32_t> m;
                    std::set_union(uni.begin(), uni.end(), g.begin(), g.end(), std::back_inserter(m));
                    uni = std::move(m);
                }
                un += double(uni.size());
                ++n;
            }
            return n ? un / double(n) : 0.0;
        };
        st->overlap = nov ? ov / double(nov) : 0.0;
        st->union2 = tile_union(2u);
        st->union4 = tile_union(4u);
        st->union8 = tile_union(8u);
        st->sel_mean = nsm ? sm / double(nsm) : 0.0;
    }
    if (visible != nullptr) {
        visible->assign(R, {});
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t t = pos0 + r, cg = (t + 1u) / 4u;
            if (!sparse(r)) {
                for (uint32_t x = 0; x <= t; ++x) (*visible)[r].push_back(x);
                continue;
            }
            for (uint32_t g : rows[r])
                for (uint32_t o = 0; o < 4u; ++o) (*visible)[r].push_back(4u * g + o);
            for (uint32_t x = 4u * cg; x <= t; ++x) (*visible)[r].push_back(x);
        }
    }
}

struct P6r2Acc {
    double max_abs = 0, rel = 0;
    size_t rows = 0;
};

// v2 and bq2g8 on identical inputs: v2 must be 0-bit equal to bq2g8 (all rows, incl. dense-regime rows), write no
// stride gaps and leave no sentinel; `oracle_rows` (all rows when empty and R <= 32) vs the FP64 oracle.
void p6r2_case(KvFixture& f, uint32_t pos0, uint32_t R, const std::vector<uint16_t>& qg_rows, uint32_t qgs,
               const Buf& sel, const Buf& cnt, const std::vector<std::vector<uint32_t>>& visible,
               std::vector<uint32_t> oracle_rows, P6rStrides st, const char* tag, P6r2Acc* acc = nullptr) {
    const uint32_t Dh = f.Dh;
    const uint32_t ohs = Dh + st.o_head_gap, ors = f.H * ohs + st.o_row_pad, qrs = qgs + st.q_pad;
    std::vector<uint16_t> qg(size_t(R) * qrs, f2bf(0.0f));
    for (uint32_t r = 0; r < R; ++r) std::memcpy(&qg[size_t(r) * qrs], &qg_rows[size_t(r) * qgs], size_t(qgs) * 2);
    Buf bqg = make_buf_from(qg);
    Buf ov = make_buf(size_t(R) * ors * 2), o2 = make_buf(size_t(R) * ors * 2);
    fill_sentinel(ov);
    fill_sentinel(o2);
    auto mk = [&](const Buf& o) {
        AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
        a.q_row_stride = qrs; a.g_row_stride = qrs; a.o_row_stride = ors; a.o_head_stride = ohs;
        a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
        return a;
    };
    REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
        TRY_ST(p6r_attn_encode(s, mk(ov), P6rSparse::V2));
        return p6r_attn_encode(s, mk(o2), P6rSparse::Bq2g8);
    }));
    const size_t n = size_t(R) * f.H * Dh;
    std::vector<uint16_t> gv(n);
    size_t gap_written = 0;
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < f.H; ++h) {
            const size_t src = size_t(r) * ors + size_t(h) * ohs;
            std::memcpy(&gv[(size_t(r) * f.H + h) * Dh], ov.as<uint16_t>() + src, size_t(Dh) * 2);
            for (uint32_t e = Dh; e < ohs; ++e) gap_written += ov.as<uint16_t>()[src + e] != 0xFFFFu;
        }
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t e = f.H * ohs; e < ors; ++e) gap_written += ov.as<uint16_t>()[size_t(r) * ors + e] != 0xFFFFu;
    const size_t sent = count_sentinel_u16(gv.data(), n);
    size_t diff = 0;
    for (size_t i = 0; i < size_t(R) * ors; ++i) diff += ov.as<uint16_t>()[i] != o2.as<uint16_t>()[i];
    report(sent == 0 && gap_written == 0 && diff == 0,
           "%s: v2 == bq2g8 0-bit (%zu BF16 words differ), 0 sentinels (%zu), 0 stride-gap writes (%zu)", tag, diff,
           sent, gap_written);
    if (oracle_rows.empty() && R <= 32u) {
        oracle_rows.resize(R);
        std::iota(oracle_rows.begin(), oracle_rows.end(), 0u);
    }
    if (oracle_rows.empty()) return;
    std::vector<double> ref, got;
    for (uint32_t r : oracle_rows) {
        for (uint32_t h = 0; h < f.H; ++h) attn_oracle(f, qg_rows.data() + size_t(r) * qgs, 2 * Dh, visible[r], h, ref);
        for (size_t i = 0; i < size_t(f.H) * Dh; ++i) got.push_back(bf2f(gv[size_t(r) * f.H * Dh + i]));
    }
    char nm[220];
    std::snprintf(nm, sizeof nm, "%s: v2 vs FP64 oracle (%zu rows)", tag, oracle_rows.size());
    const Tol tol_oracle{4e-3, 4e-3};
    check_tol(nm, got, ref, tol_oracle);
    if (acc != nullptr) {
        const TolResult t = measure_tol(got, ref, tol_oracle);
        acc->max_abs = std::max(acc->max_abs, t.max_err);
        acc->rel = std::max(acc->rel, t.rel);
        acc->rows += oracle_rows.size();
    }
}

void test_p6r_qsa_v2() {
    std::printf("\n== P6R wave 2: qw4_attn_prefill_nax_sparse_bq2g8_p6r (0-bit bq2g8, parallel rank-merge union, 256T "
                "prefetched gather, 32224 B TG): 0-bit vs bq2g8, FP64 oracle, 64-grid parity, dispatch, rollback ==\n");
    OptsGuard og;
    report(N().opts().p6r_qsa16k_v2 == !env_set("DYNAMO_NO_P6R_QSA16K_V2"),
           "Qwen4NaxKernels::init parsed DYNAMO_NO_P6R_QSA16K_V2 (p6r_qsa16k_v2=%d)", int(N().opts().p6r_qsa16k_v2));
    {
        const MetalPipeline& pl = N().pipeline(NaxKernel::AttnSparseBq2G8P6r);
        report(pl.max_threads_per_threadgroup >= 256u, "bq2g8_p6r max_threads_per_threadgroup = %u >= 256",
               pl.max_threads_per_threadgroup);
    }
    const uint32_t Dh = 256;
    P6r2Acc acc;

    // 1. Independent indexer selections, G = 8: aligned / odd pos0, ragged R (nq = 1 edge tiles, Phase B t % 4 = 0..3).
    for (uint32_t pos0 : {2047u, 2051u, 4099u, 8192u, 16389u}) {
        const uint32_t Rmax = 64;
        KvFixture f = make_kv(pos0 + Rmax, 1);
        kv_host_write(f, pos0 + Rmax, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, Rmax);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        if (!p6r_selection(pos0, Rmax, 1.0f, 0xB0B0ull + pos0, sel, cnt, &visible, nullptr)) return;
        for (uint32_t R : {1u, 2u, 3u, 8u, 17u, 64u}) {
            char tag[96];
            std::snprintf(tag, sizeof tag, "indep G=8 pos0=%u R=%u", pos0, R);
            std::vector<uint32_t> rows;
            if (R == 64u) rows = {0u, 1u, 2u, 31u, 62u, 63u};
            p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, rows, P6rStrides{}, tag, &acc);
        }
    }
    // 2. Keep-fraction regimes (80 / 40 / 15 % shared groups), G = 8 / 4 / 2 / 1, plus a > 16K-group context.
    for (const double keep : {0.8, 0.4, 0.15}) {
        for (uint32_t H : {16u, 8u, 4u, 2u}) {
            const uint32_t pos0 = H == 16u ? 14337u : 6144u, R = 40;
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            f.H = H;
            const uint32_t qgs = f.H * 2 * Dh;
            const auto qg = make_qg(f, R);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            p6r2_keep_selection(pos0, R, keep, 0x6EEDull + H + uint64_t(keep * 100), sel, cnt, &visible, nullptr);
            char tag[96];
            std::snprintf(tag, sizeof tag, "keep=%.2f G=%u pos0=%u R=%u", keep, H / 2u, pos0, R);
            p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, {0u, 1u, 6u, 7u, 20u, 39u}, P6rStrides{}, tag, &acc);
        }
    }
    {
        const uint32_t pos0 = 70001u, R = 24;  // cg ~ 17500 > 16384: group ids beyond 14 bits
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, R);
        Buf sel, cnt;
        std::vector<std::vector<uint32_t>> visible;
        p6r2_keep_selection(pos0, R, 0.4, 0x70001ull, sel, cnt, &visible, nullptr);
        p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, {}, P6rStrides{}, "keep=0.40 G=8 pos0=70001 R=24 (cg > 16384)",
                  &acc);
    }
    // 3. Custom unions (empty / overlapping / disjoint / ragged / newest groups / large) + padded strides.
    for (uint32_t H : {16u, 8u, 2u}) {
        for (uint32_t pos0 : {8193u, 16386u}) {
            const uint32_t R = 37;
            KvFixture f = make_kv(pos0 + R, 1);
            kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
            f.H = H;
            const uint32_t qgs = f.H * 2 * Dh;
            const auto qg = make_qg(f, R);
            Buf sel, cnt;
            std::vector<std::vector<uint32_t>> visible;
            p6m_custom_selection(pos0, R, 0x2B2Bu + pos0 + H, sel, cnt, visible);
            char tag[120];
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u", H / 2u, pos0, R);
            p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, {}, P6rStrides{}, tag, &acc);
            std::snprintf(tag, sizeof tag, "custom unions G=%u pos0=%u R=%u padded q/gate/out strides", H / 2u, pos0, R);
            p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, {}, P6rStrides{64u, 136u, 24u}, tag, &acc);
        }
    }
    info("v2 vs FP64 oracle over %zu rows: worst max_abs %.3e, worst rel_l2 %.3e (== production bq2g8: 0-bit equal)",
         acc.rows, acc.max_abs, acc.rel);

    // 4. 64-grid / 2-grid chunk parity (0-bit): one call vs the same rows split into several calls.
    auto chunk_parity = [&](uint32_t pos0, uint32_t R, const std::vector<uint32_t>& cuts, double keep, const char* what) {
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        Buf bqg = make_buf_from(make_qg(f, R)), o_cold = make_buf(size_t(R) * HD * 2), o_chunk = make_buf(size_t(R) * HD * 2);
        fill_sentinel(o_cold);
        fill_sentinel(o_chunk);
        Buf sel, cnt;
        p6r2_keep_selection(pos0, R, keep, 0xC4C4ull + pos0, sel, cnt, nullptr, nullptr);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            AttnArgs a = attn_args(f, bqg, o_cold, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return p6r_attn_encode(s, a, P6rSparse::V2);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            uint32_t r0 = 0;
            for (size_t i = 0; i <= cuts.size(); ++i) {
                const uint32_t r1 = i < cuts.size() ? cuts[i] : R;
                AttnArgs a = attn_args(f, bqg, o_chunk, pos0 + r0, r1 - r0, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                a.out = o_chunk.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(p6r_attn_encode(s, a, P6rSparse::V2));
                r0 = r1;
            }
            return Status::Ok();
        }));
        size_t diff = 0;
        for (size_t i = 0; i < size_t(R) * HD; ++i) diff += o_cold.as<uint16_t>()[i] != o_chunk.as<uint16_t>()[i];
        report(diff == 0 && count_sentinel_u16(o_cold.as<uint16_t>(), size_t(R) * HD) == 0,
               "v2 %s (0-bit diff: %zu BF16 words differ)", what, diff);
    };
    chunk_parity(2048u, 128u, {64u}, 0.4, "64-grid parity: cold [2048,2176) == [2048,2112) + [2112,2176) (dense->sparse)");
    chunk_parity(4096u, 192u, {64u, 128u}, 0.15, "64-grid parity: cold [4096,4288) == 3 x 64-row calls (keep 0.15)");
    chunk_parity(14336u, 256u, {64u, 128u, 192u}, 0.4, "64-grid parity: cold [14336,14592) == 4 x 64-row calls (keep 0.40)");
    chunk_parity(16384u, 128u, {64u}, 0.8, "64-grid parity: cold [16384,16512) == 2 x 64-row calls (keep 0.80)");
    chunk_parity(8192u, 16u, {2u, 6u, 8u}, 0.4, "2-grid parity: cold [8192,8208) == rows split at 2 / 6 / 8");

    // 5. Production dispatch: v2 on == bq32 below p6m_qsa_bq32_cutoff + v2 above == v2 off (bq2g8) (0-bit), cold ==
    //    64-row calls; gating: v2 never engages with p6r_qsa16k, p6m_qsa_bq4g8 or force_bq32 set.
    {
        const Qwen4NaxOpts base = N().opts();
        Qwen4NaxOpts on = base, off = base;
        on.p6r_qsa16k = false;
        on.p6r_qsa16k_v2 = true;
        off.p6r_qsa16k = false;
        off.p6r_qsa16k_v2 = false;
        const uint32_t cut = on.p6m_qsa_bq32_cutoff;
        const uint32_t pos0 = cut - 64u, R = 192;
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        Buf bqg = make_buf_from(make_qg(f, R));
        Buf sel, cnt;
        p6r2_keep_selection(pos0, R, 0.4, 0xD15Bull, sel, cnt, nullptr, nullptr);
        Buf o_on = make_buf(size_t(R) * HD * 2), o_off = make_buf(size_t(R) * HD * 2), e_on = make_buf(size_t(R) * HD * 2);
        Buf o_ch = make_buf(size_t(R) * HD * 2);
        for (const Buf* b : {&o_on, &o_off, &e_on, &o_ch}) fill_sentinel(*b);
        auto mk = [&](const Buf& o) {
            AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
            a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
            return a;
        };
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            N().set_opts(on);
            TRY_ST(N().attention(s, mk(o_on)));
            N().set_opts(off);
            TRY_ST(N().attention(s, mk(o_off)));
            N().set_opts(base);
            return p6r_split_encode(s, f, bqg, e_on, sel, cnt, pos0, R, cut, P6rSparse::Bq32, P6rSparse::V2);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            N().set_opts(on);
            for (uint32_t r0 = 0; r0 < R; r0 += 64u) {
                AttnArgs a = attn_args(f, bqg, o_ch, pos0 + r0, 64u, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.q = bqg.from(uint64_t(r0) * qgs * 2u);
                a.gate = bqg.from(uint64_t(r0) * qgs * 2u + uint64_t(Dh) * 2u);
                a.out = o_ch.from(uint64_t(r0) * HD * 2u);
                a.sparse = true; a.sel = sel.from(uint64_t(r0) * kQsaBudgetGroups * 4u);
                a.sel_count = cnt.from(uint64_t(r0) * 4u);
                TRY_ST(N().attention(s, a));
            }
            N().set_opts(base);
            return Status::Ok();
        }));
        const size_t nb = size_t(R) * HD * 2;
        report(same_bytes(o_on.as<uint8_t>(), e_on.as<uint8_t>(), nb) && count_sentinel_u16(o_on.as<uint16_t>(), nb / 2) == 0,
               "attention() v2 on, [%u,%u): == bq32 [.., %u) + v2 [%u, ..) (0-bit)", pos0, pos0 + R, cut, cut);
        report(same_bytes(o_on.as<uint8_t>(), o_off.as<uint8_t>(), nb),
               "attention() v2 on == DYNAMO_NO_P6R_QSA16K_V2 rollback (bq2g8) [%u,%u) (0-bit)", pos0, pos0 + R);
        report(same_bytes(o_on.as<uint8_t>(), o_ch.as<uint8_t>(), nb),
               "attention() v2 on, [%u,%u): cold == 3 x 64-row calls across the cutoff (0-bit)", pos0, pos0 + R);
        // Gating: with v2 on but an older switch moved, attention() is 0-bit the old dispatch (bq4g8 / bq8g8 are
        // not bit-equal to bq2g8, so equality with the explicit old split proves v2 stayed out).
        struct Gate {
            const char* what;
            void (*set)(Qwen4NaxOpts&);
            P6rSparse lo, hi;
            uint32_t cut;
        };
        const uint32_t cut_r = base.p6r_qsa_bq32_cutoff;
        const Gate gates[] = {
            {"p6r_qsa16k on -> bq32 + bq8g8", [](Qwen4NaxOpts& o) { o.p6r_qsa16k = true; }, P6rSparse::Bq32, P6rSparse::Bq8g8,
             cut_r},
            {"p6m_qsa_bq4g8 on -> bq32 + bq4g8", [](Qwen4NaxOpts& o) { o.p6m_qsa_bq4g8 = true; }, P6rSparse::Bq32,
             P6rSparse::Bq4g8, cut},
        };
        for (const Gate& gt : gates) {
            Qwen4NaxOpts o = on;
            gt.set(o);
            Buf og_out = make_buf(nb), ex = make_buf(nb);
            REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
                N().set_opts(o);
                TRY_ST(N().attention(s, mk(og_out)));
                N().set_opts(base);
                return p6r_split_encode(s, f, bqg, ex, sel, cnt, pos0, R, gt.cut, gt.lo, gt.hi);
            }));
            report(same_bytes(og_out.as<uint8_t>(), ex.as<uint8_t>(), nb), "attention() v2 gate: %s (0-bit)", gt.what);
        }
    }
}

// On demand (`test_qwen4_nax p6r_qsa_v2_bench`): paired GPU ABBA, Qwen4 geometry H = 16, Hk = 2, D = 256, budget 512,
// rows = 2048, three keep-fraction regimes (high 80 % / medium 40 % / low 15 % shared groups between consecutive
// tokens; the low regime floors near 512 / cg at small pos0). A = v2, B in {bq2g8, bq4g8, bq32, bq8g8}, plus the
// production dispatch attention() v2 on vs off. Gate (printed): v2 CLEAN WIN vs bq2g8 (min paired ratio > 1) on high
// and medium at every pos0 >= 4096, and median ratio >= 1 on low. P6R2_DIAG=1 adds a keep = 1.0 cell at pos0 = 14336
// (every token selects the same 512 groups: cache-resident K / V) to separate per-step cost from DRAM traffic.
void test_p6r_qsa_v2_bench() {
    std::printf("\n== P6R wave 2 QSA paired GPU ABBA: v2 (qw4_attn_prefill_nax_sparse_bq2g8_p6r) vs bq2g8 / bq4g8 / bq32 / "
                "bq8g8, 3 overlap regimes ==\n");
    OptsGuard og;
    const uint32_t Dh = 256, R = 2048;
    std::printf("  -- H=16 Hk=2 D=256 budget=512 rows=%u, cycle 0 dropped, 5 measured cycles x 1 rep, ratio B / A "
                "(> 1 => v2 faster) --\n", R);
    struct Regime {
        const char* name;
        double keep;
    };
    const Regime regimes[] = {{"high", 0.80}, {"medium", 0.40}, {"low", 0.15}, {"diag", 1.0}};
    bool gate_ok = true;
    for (uint32_t pos0 : {2048u, 4096u, 8192u, 12288u, 14336u}) {
        KvFixture f = make_kv(pos0 + R, 1);
        kv_host_write(f, pos0 + R, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh, qgs = f.H * 2 * Dh;
        const auto qg = make_qg(f, R);
        Buf bqg = make_buf_from(qg), oa = make_buf(size_t(R) * HD * 2), ob = make_buf(size_t(R) * HD * 2);
        for (const Regime& rg : regimes) {
            if (rg.keep > 0.99 && (pos0 != 14336u || !env_set("P6R2_DIAG"))) continue;
            Buf sel, cnt;
            P6r2SelStats st;
            std::vector<std::vector<uint32_t>> visible;
            const bool oracle = pos0 == 14336u;
            p6r2_keep_selection(pos0, R, rg.keep, 0xAB2Aull + pos0 + uint64_t(rg.keep * 100), sel, cnt,
                                oracle ? &visible : nullptr, &st);
            std::printf("\n  pos0=%u %-6s (keep %.2f): consecutive overlap %.3f, mean |sel| %.1f, mean union per tile "
                        "2/4/8 tokens: %.1f / %.1f / %.1f groups\n", pos0, rg.name, rg.keep, st.overlap, st.sel_mean,
                        st.union2, st.union4, st.union8);
            auto mk = [&](const Buf& o) {
                AttnArgs a = attn_args(f, bqg, o, pos0, R, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return a;
            };
            for (P6rSparse b : {P6rSparse::Bq2g8, P6rSparse::Bq4g8, P6rSparse::Bq32, P6rSparse::Bq8g8}) {
                auto run_a = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(oa), P6rSparse::V2); };
                auto run_b = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(ob), b); };
                const AbbaResult r = abba(run_a, run_b, 5, 1);
                char nm[128];
                std::snprintf(nm, sizeof nm, "%-6s pos0=%u v2 vs %s", rg.name, pos0, p6r_sparse_name(b));
                print_abba(nm, "v2", p6r_sparse_name(b), r);
                report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
                if (b == P6rSparse::Bq2g8 && pos0 >= 4096u) {
                    const bool ok = rg.keep >= 0.4 ? r.r_min > 1.0 : r.speedup >= 1.0;
                    gate_ok = gate_ok && ok;
                }
            }
            {
                const Qwen4NaxOpts base = N().opts();
                Qwen4NaxOpts on = base, off = base;
                on.p6r_qsa16k = false;
                on.p6r_qsa16k_v2 = true;
                off.p6r_qsa16k = false;
                off.p6r_qsa16k_v2 = false;
                auto run_a = [&](MetalCommandStream& s) { N().set_opts(on); return N().attention(s, mk(oa)); };
                auto run_b = [&](MetalCommandStream& s) { N().set_opts(off); return N().attention(s, mk(ob)); };
                const AbbaResult r = abba(run_a, run_b, 5, 1);
                N().set_opts(base);
                char nm[128];
                std::snprintf(nm, sizeof nm, "%-6s pos0=%u attention() v2 on vs off", rg.name, pos0);
                print_abba(nm, "on", "off", r);
                report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
            }
            if (oracle) {
                std::vector<uint32_t> rows;
                for (uint32_t r = 0; r < R; r += 131u) rows.push_back(r);
                rows.push_back(R - 1u);
                char tag[96];
                std::snprintf(tag, sizeof tag, "bench shape %s pos0=14336 R=2048 (sampled oracle rows)", rg.name);
                P6r2Acc acc;
                p6r2_case(f, pos0, R, qg, qgs, sel, cnt, visible, rows, P6rStrides{}, tag, &acc);
                info("%s: v2 vs FP64 oracle max_abs %.3e rel_l2 %.3e (%zu rows)", rg.name, acc.max_abs, acc.rel, acc.rows);
            }
        }
    }
    std::printf("\n  v2 promotion gate (CLEAN WIN vs bq2g8 on high + medium at pos0 >= 4096, median >= 1 on low): %s\n",
                gate_ok ? "PASS" : "FAIL");

    // bq32 -> v2 cutoff probe: 1024-row spans [2048, 3072) and [3072, 4096) (attention() keeps bq32 below
    // p6m_qsa_bq32_cutoff = 4096; the spans above are covered by the pos0 >= 4096 cells).
    std::printf("\n  -- cutoff probe: v2 vs bq32 on 1024-row spans below the 4096 cutoff --\n");
    for (uint32_t pos0 : {2048u, 3072u}) {
        const uint32_t Rc = 1024;
        KvFixture f = make_kv(pos0 + Rc, 1);
        kv_host_write(f, pos0 + Rc, f.kpool.as<uint16_t>(), f.vpool.as<uint16_t>());
        const uint32_t HD = f.H * Dh;
        Buf bqg = make_buf_from(make_qg(f, Rc)), oa = make_buf(size_t(Rc) * HD * 2), ob = make_buf(size_t(Rc) * HD * 2);
        for (const Regime& rg : regimes) {
            if (rg.keep > 0.99) continue;
            Buf sel, cnt;
            p6r2_keep_selection(pos0, Rc, rg.keep, 0xC07Full + pos0 + uint64_t(rg.keep * 100), sel, cnt, nullptr, nullptr);
            auto mk = [&](const Buf& o) {
                AttnArgs a = attn_args(f, bqg, o, pos0, Rc, f.kpool.view(), f.vpool.view(), f.pt.view());
                a.sparse = true; a.sel = sel.view(); a.sel_count = cnt.view();
                return a;
            };
            auto run_a = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(oa), P6rSparse::V2); };
            auto run_b = [&](MetalCommandStream& s) { return p6r_attn_encode(s, mk(ob), P6rSparse::Bq32); };
            const AbbaResult r = abba(run_a, run_b, 5, 1);
            char nm[128];
            std::snprintf(nm, sizeof nm, "%-6s [%u,%u) v2 vs bq32", rg.name, pos0, pos0 + Rc);
            print_abba(nm, "v2", "bq32", r);
            report(std::isfinite(r.a_us) && r.a_us > 0 && std::isfinite(r.b_us) && r.b_us > 0, "ABBA %s ran", nm);
        }
    }
}

// ---- P6R GDN ----
Status p6r_gdn_encode(MetalCommandStream& s, bool mixed, const BufferView& qkv, const BufferView& beta,
                      const BufferView& g, const BufferView& ws, const BufferView& sin, const BufferView& sout,
                      const BufferView& out, uint32_t T, uint32_t hv, uint32_t hk) {
    Qwen4NaxOpts o = N().opts();
    o.p6r_gdn_mixed = mixed;
    N().set_opts(o);
    return nax_gdn_encode(s, qkv, beta, g, ws, sin, sout, out, T, hv, hk);
}

void test_p6r_gdn() {
    std::printf("\n== P6R: qw4_gdn_prefill_nax_prep_p6r + _scan_p6r (guarded FP16 single pass, FP32 L / T / U / S, "
                "split-BF16 K'^T V_new): FP64 oracle (state {5e-3, 3e-4}), drift / range stress, resume, rollback, ABBA ==\n");
    OptsGuard og;
    const bool env_on = env_set("DYNAMO_P6R_GDN_MIXED") && !env_set("DYNAMO_NO_P6R_GDN_MIXED");
    report(N().opts().p6r_gdn_mixed == env_on,
           "Qwen4NaxKernels::init parsed DYNAMO_P6R_GDN_MIXED (p6r_gdn_mixed=%d)",
           int(N().opts().p6r_gdn_mixed));
    const Tol tol_out{2e-2, 8e-3}, tol_state{5e-3, 3e-4}, tol_state_g0{5e-4, 1e-4};

    // Input families: 0 = default (fast decay, wipes), 1 = slow decay (state integrates over ~10+ chunks: drift),
    // 2 = V x 2^14 (|S| >> 65504: FP16 guards), 3 = V x 2^-20 (tiny state: FP16 subnormal guards).
    auto make_inputs = [&](uint32_t T, uint32_t hv, uint32_t hk, int fam) {
        GdnInputs in = make_gdn_inputs(T, hv, hk, fam == 0 && T >= 64);
        if (fam == 1)
            for (auto& v : in.g) v = -std::exp(urand(-9.0f, -5.0f));
        if (fam >= 2) {
            const float sc = fam == 2 ? 16384.0f : 9.5367431640625e-07f;
            const uint32_t width = 2 * hk * kDk + hv * kDk;
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t c = 2 * hk * kDk; c < width; ++c) {
                    uint16_t& x = in.qkv[size_t(t) * width + c];
                    x = f2bf(bf2f(x) * sc);
                }
        }
        return in;
    };
    const char* fam_name[4] = {"default", "slow-decay", "V x 2^14", "V x 2^-20"};
    struct Case {
        uint32_t T, hv, hk;
        int fam;
    };
    std::vector<Case> cases;
    for (uint32_t T : {1u, 19u, 63u, 64u, 65u, 100u, 128u, 256u, 1024u, 2048u}) cases.push_back({T, 4u, 2u, 0});
    cases.push_back({65u, 32u, 16u, 0});
    cases.push_back({256u, 32u, 16u, 0});
    for (uint32_t T : {256u, 2048u}) cases.push_back({T, 4u, 2u, 1});
    cases.push_back({2048u, 4u, 2u, 2});
    cases.push_back({512u, 4u, 2u, 3});
    double worst_state = 0, worst_out = 0;
    for (const Case& c : cases) {
        const uint32_t T = c.T, Hv = c.hv, Hk = c.hk, Wd = 2 * Hk * kDk + Hv * kDk;
        const size_t SN = size_t(Hv) * kDk * kDk, ON = size_t(T) * Hv * kDk;
        GdnInputs in = make_inputs(T, Hv, Hk, c.fam);
        std::vector<float> S0(SN);
        const float s0 = c.fam == 2 ? 100.0f : (c.fam == 3 ? 1e-7f : 0.1f);
        for (auto& v : S0) v = urand(-s0, s0);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), sv = make_buf(SN * 4), ov = make_buf(ON * 2);
        Buf ws2 = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), s2 = make_buf(SN * 4), o2 = make_buf(ON * 2);
        fill_sentinel(ws);
        fill_sentinel(sv);
        fill_sentinel(ov);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(p6r_gdn_encode(s, true, bq.view(), bb.view(), bg.view(), ws.view(), bs.view(), sv.view(), ov.view(), T,
                                  Hv, Hk));
            return p6r_gdn_encode(s, false, bq.view(), bb.view(), bg.view(), ws2.view(), bs.view(), s2.view(), o2.view(),
                                  T, Hv, Hk);
        }));
        std::vector<double> S(S0.begin(), S0.end()), out;
        out.reserve(ON);
        gdn_oracle(in.qkv.data(), Wd, in.beta.data(), in.g.data(), T, Hv, Hk, S, &out);
        char nm[200];
        report(count_sentinel_u16(ov.as<uint16_t>(), ON) == 0 && count_sentinel_u32(sv.as<uint32_t>(), SN) == 0,
               "T=%u Hv=%u %s: 0 surviving sentinels (out, state)", T, Hv, fam_name[c.fam]);
        const std::vector<double> got_o = bf16_to_d(ov.as<uint16_t>(), ON), got_s = f32_to_d(sv.as<float>(), SN);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u %s p6r out vs FP64 recurrent oracle", T, Hv, fam_name[c.fam]);
        check_tol(nm, got_o, out, tol_out);
        std::snprintf(nm, sizeof nm, "T=%u Hv=%u %s p6r FP32 state vs FP64 recurrent oracle {5e-3, 3e-4}", T, Hv,
                      fam_name[c.fam]);
        check_tol(nm, got_s, S, tol_state);
        const TolResult ps = measure_tol(got_s, S, tol_state_g0), po = measure_tol(got_o, out, tol_out);
        const TolResult ls = measure_tol(f32_to_d(s2.as<float>(), SN), S, tol_state_g0);
        const TolResult lo = measure_tol(bf16_to_d(o2.as<uint16_t>(), ON), out, tol_out);
        info("T=%u Hv=%u %s: p6r state max_abs %.3e rel_l2 %.3e (%s legacy G0 {5e-4, 1e-4}) out rel_l2 %.3e | legacy "
             "split chain state max_abs %.3e rel_l2 %.3e out rel_l2 %.3e",
             T, Hv, fam_name[c.fam], ps.max_err, ps.rel, ps.ok ? "within" : "OUTSIDE", po.rel, ls.max_err, ls.rel, lo.rel);
        worst_state = std::max(worst_state, ps.rel);
        worst_out = std::max(worst_out, po.rel);
    }
    info("p6r worst state rel_l2 %.3e (target <= 3e-4), worst out rel_l2 %.3e (BF16 output floor ~1.7e-3)", worst_state,
         worst_out);

    const uint32_t Hv = 4, Hk = 2, Wd = 2 * Hk * kDk + Hv * kDk;
    const size_t SN = size_t(Hv) * kDk * kDk;
    // Aliasing (state_out == state_in) == separate buffers, bitwise; rollback == legacy explicit chain, bitwise.
    {
        const uint32_t T = 100;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g);
        Buf sa = make_buf_from(S0), sb = make_buf_from(S0), so = make_buf(SN * 4), sl = make_buf(SN * 4), sr = make_buf(SN * 4);
        Buf ws = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk)), wl = make_buf(nax_gdn_workspace_bytes(T, Hv, Hk));
        const size_t ob = size_t(T) * Hv * kDk * 2;
        Buf o1 = make_buf(ob), o2 = make_buf(ob), ol = make_buf(ob), orr = make_buf(ob);
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return p6r_gdn_encode(s, true, bq.view(), bb.view(), bg.view(), ws.view(), sa.view(), so.view(), o1.view(), T,
                                  Hv, Hk);
        }));
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            return p6r_gdn_encode(s, true, bq.view(), bb.view(), bg.view(), ws.view(), sb.view(), sb.view(), o2.view(), T,
                                  Hv, Hk);
        }));
        report(same_bytes(so.as<float>(), sb.as<float>(), SN * 4) && same_bytes(o1.as<uint8_t>(), o2.as<uint8_t>(), ob),
               "p6r: state_out aliasing state_in == separate buffers (bitwise)");
        const uint32_t nch = (T + 63u) / 64u, tp = nch * 64u;
        const Qw4NaxGdnParams p{T, nch, Hv, Hk, Wd, tp, 0, 0};
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(p6r_gdn_encode(s, false, bq.view(), bb.view(), bg.view(), ws.view(), sa.view(), sr.view(), orr.view(), T,
                                  Hv, Hk));
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnNorm), (tp * (2u * Hk + Hv) + 3u) / 4u, 1u, 128u,
                         std::array<BufferView, 2>{bq.view(), wl.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, Hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), wl.view()}, p);
            bar(s);
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScanP6p), QW4_GDN_DV / QW4_NAX_GDN_SW, Hv, QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{wl.view(), sa.view(), sl.view(), ol.view()}, p);
            return Status::Ok();
        }));
        report(same_bytes(sr.as<float>(), sl.as<float>(), SN * 4) && same_bytes(orr.as<uint8_t>(), ol.as<uint8_t>(), ob),
               "DYNAMO_NO_P6R_GDN_MIXED rollback: gdn_chunk == GdnNorm + GdnPrep + GdnScanP6p (0-bit)");
        size_t sd = 0;
        for (size_t i = 0; i < SN; ++i) sd += so.as<uint32_t>()[i] != sr.as<uint32_t>()[i];
        report(sd > 0, "p6r path is live (state differs from the legacy chain in %zu / %zu words)", sd, SN);
    }
    // 64-grid chunked resume (0-bit): cold [0,128) / [0,192) / [0,100) == [0,64) + resumed rest.
    {
        const uint32_t T = 192;
        GdnInputs in = make_gdn_inputs(T, Hv, Hk, true);
        std::vector<float> S0(SN);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs0 = make_buf_from(S0);
        const size_t ob = size_t(Hv) * kDk * 2;
        auto run_seg = [&](uint32_t t0, uint32_t n, const BufferView& sin, Buf& sout, Buf& out) -> Status {
            Buf ws = make_buf(nax_gdn_workspace_bytes(n, Hv, Hk));
            return run_frame([&](MetalCommandStream& s) {
                return p6r_gdn_encode(s, true, bq.at(uint64_t(t0) * Wd * 2, uint64_t(n) * Wd * 2),
                                      bb.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4),
                                      bg.at(uint64_t(t0) * Hv * 4, uint64_t(n) * Hv * 4), ws.view(), sin, sout.view(),
                                      out.view(), n, Hv, Hk);
            });
        };
        Buf s1 = make_buf(SN * 4), o1 = make_buf(64 * ob);
        REQUIRE_OK(run_seg(0, 64, bs0.view(), s1, o1));
        for (const uint32_t total : {128u, 192u, 100u}) {
            Buf sc = make_buf(SN * 4), oc = make_buf(total * ob);
            REQUIRE_OK(run_seg(0, total, bs0.view(), sc, oc));
            Buf s2 = make_buf(SN * 4), o2 = make_buf((total - 64u) * ob);
            REQUIRE_OK(run_seg(64, total - 64u, s1.view(), s2, o2));
            size_t od = 0, sd = 0;
            for (size_t i = 0; i < 64 * ob / 2; ++i) od += oc.as<uint16_t>()[i] != o1.as<uint16_t>()[i];
            for (size_t i = 0; i < (total - 64u) * ob / 2; ++i) od += oc.as<uint16_t>()[64 * ob / 2 + i] != o2.as<uint16_t>()[i];
            for (size_t i = 0; i < SN; ++i) sd += sc.as<uint32_t>()[i] != s2.as<uint32_t>()[i];
            report(od == 0 && sd == 0,
                   "p6r resume_grid_bitwise: cold [0,%u) == [0,64) + resumed [64,%u) (%zu out / %zu state words differ)",
                   total, total, od, sd);
        }
    }

    // Paired GPU ABBA, Qwen4 geometry Hv = 32, Hk = 16: gdn_core = gdn_chunk(skip_norm) on conv_norm-populated
    // planes (prep + scan, as the Stage-2 graph runs it), plus prep / scan alone.
    std::printf("\n  -- paired GPU ABBA, Hv=32 Hk=16, cycle 0 dropped, 6 measured cycles, ratio B / A (A = p6r, B = "
                "legacy prep + scan_p6p) --\n");
    for (uint32_t T : {2048u, 4096u}) {
        const uint32_t hv = 32, hk = 16, wd = 2u * hk * kDk + hv * kDk;
        const size_t sn = size_t(hv) * kDk * kDk;
        GdnInputs in = make_gdn_inputs(T, hv, hk, true);
        std::vector<float> S0(sn);
        for (auto& v : S0) v = urand(-0.1f, 0.1f);
        Buf bq = make_buf_from(in.qkv), bb = make_buf_from(in.beta), bg = make_buf_from(in.g), bs = make_buf_from(S0);
        Buf wa = make_buf(nax_gdn_workspace_bytes(T, hv, hk)), wb = make_buf(nax_gdn_workspace_bytes(T, hv, hk));
        Buf sa = make_buf(sn * 4), sb = make_buf(sn * 4);
        Buf oa = make_buf(size_t(T) * hv * kDk * 2), obb = make_buf(size_t(T) * hv * kDk * 2);
        const uint32_t nch = (T + 63u) / 64u;
        const Qw4NaxGdnParams p{T, nch, hv, hk, wd, nch * 64u, 0, 0};
        REQUIRE_OK(run_frame([&](MetalCommandStream& s) {
            TRY_ST(p6r_gdn_encode(s, true, bq.view(), bb.view(), bg.view(), wa.view(), bs.view(), sa.view(), oa.view(), T,
                                  hv, hk));
            return p6r_gdn_encode(s, false, bq.view(), bb.view(), bg.view(), wb.view(), bs.view(), sb.view(), obb.view(), T,
                                  hv, hk);
        }));
        auto core = [&](MetalCommandStream& s, bool mixed, const Buf& w, const Buf& so, const Buf& o) {
            Qwen4NaxOpts op = N().opts();
            op.p6r_gdn_mixed = mixed;
            N().set_opts(op);
            NaxGdnArgs ga{};
            ga.beta = bb.view(); ga.g = bg.view(); ga.workspace = w.view(); ga.state_in = bs.view();
            ga.state_out = so.view(); ga.out = o.view(); ga.tokens = T; ga.hv = hv; ga.hk = hk; ga.skip_norm = true;
            return N().gdn_chunk(s, ga);
        };
        auto core_a = [&](MetalCommandStream& s) { return core(s, true, wa, sa, oa); };
        auto core_b = [&](MetalCommandStream& s) { return core(s, false, wb, sb, obb); };
        auto prep_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrepP6r), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), wa.view()}, p);
            return Status::Ok();
        };
        auto prep_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnPrep), nch, hv, QW4_NAX_GDN_PREP_THREADS,
                         std::array<BufferView, 3>{bb.view(), bg.view(), wb.view()}, p);
            return Status::Ok();
        };
        auto scan_a = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScanP6r), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{wa.view(), bs.view(), sa.view(), oa.view()}, p);
            return Status::Ok();
        };
        auto scan_b = [&](MetalCommandStream& s) {
            p6i_dispatch(s, N().pipeline(NaxKernel::GdnScanP6p), QW4_GDN_DV / QW4_NAX_GDN_SW, hv, QW4_NAX_GDN_SCAN_THREADS,
                         std::array<BufferView, 4>{wb.view(), bs.view(), sb.view(), obb.view()}, p);
            return Status::Ok();
        };
        const AbbaResult rc = abba(core_a, core_b, 6, 2);
        const AbbaResult rp = abba(prep_a, prep_b, 6, 2);
        const AbbaResult rs = abba(scan_a, scan_b, 6, 2);
        char nm[96];
        std::snprintf(nm, sizeof nm, "gdn_core (prep+scan) T=%u Hv=32 Hk=16", T);
        print_abba(nm, "p6r", "legacy", rc);
        std::snprintf(nm, sizeof nm, "GDN prep T=%u Hv=32 Hk=16", T);
        print_abba(nm, "prep_p6r", "prep", rp);
        std::snprintf(nm, sizeof nm, "GDN scan T=%u Hv=32 Hk=16", T);
        print_abba(nm, "scan_p6r", "scan_p6p", rs);
        report(std::isfinite(rc.a_us) && rc.a_us > 0 && std::isfinite(rc.b_us) && rc.b_us > 0, "GDN p6r ABBA T=%u ran", T);
    }
}

// =========================================================================================================
// P6U (tests `p6u_bf16_1pass` (G0) and `p6u_bf16_1pass_bench` (on demand, paired ABBA)): single-K-pass exact-BF16
// routed-MoE gate_up qw4_dq_moe_nax_gate_up_gather_{bm16,bm16k1,bm32}_p6u_{i8,i4} vs the two-pass P6P gate_up
// qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4} (the production BF16 route of Qwen4Kernels::dq_moe_nax).
// =========================================================================================================
struct KOptsGuard {
    Qwen4KernelOpts saved = K().opts();
    ~KOptsGuard() { K().set_opts(saved); }
};

// p6u = false -> P6P gate_up; else the P6U gate_up forced to `bm` (16 | 17 | 32).
void p6u_set(bool p6u, uint32_t bm) {
    Qwen4KernelOpts o = K().opts();
    o.p6u_moe_nax_1pass = p6u;
    o.p6u_gu_bm = bm;
    K().set_opts(o);
}

struct P6uOut {
    std::vector<uint16_t> hs, ys;
    std::vector<uint32_t> inv, sorted;
    uint32_t nvalid = 0;
};

// Production dq_moe_nax on a 0xFF-filled workspace; hs / y_sorted / inv / sorted regions copied out.
bool p6u_run(DqMoeRun& R, const DqMoeSet& S, P6uOut* o) {
    std::memset(R.ws.as<uint8_t>(), 0xFF, size_t(R.ws.bytes()));
    BufferView ys, inv;
    const Status st = run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R.a, &ys, &inv); });
    if (!report(st.ok(), "p6u: dq_moe_nax T=%u E=%u D=%u I=%u ran (%s)", R.a.tokens, S.E, S.D, S.I, st.message.c_str())) {
        return false;
    }
    const size_t n = size_t(R.a.tokens) * R.a.top_k;
    const auto* base = R.ws.as<uint8_t>();
    const auto* hp = reinterpret_cast<const uint16_t*>(base + R.L.hs);
    const auto* yp = static_cast<const uint16_t*>(ys.host_ptr);
    const auto* ip = static_cast<const uint32_t*>(inv.host_ptr);
    const auto* sp = reinterpret_cast<const uint32_t*>(base + R.L.sorted);
    o->hs.assign(hp, hp + n * S.I);
    o->ys.assign(yp, yp + n * S.D);
    o->inv.assign(ip, ip + n);
    o->sorted.assign(sp, sp + n);
    o->nvalid = reinterpret_cast<const uint32_t*>(base + R.L.offsets)[S.E];
    return true;
}

size_t p6u_bitdiff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

struct P6uCfg {
    uint32_t E, D, I, T, xs;
    uint32_t gu_a, gu_b, dn_a, dn_b;
    uint32_t sign_mode;
    bool     hot, invalid;
};

void p6u_parity_case(const P6uCfg& c, bool bf) {
    DqMoeSet S;
    make_dq_moe(&S, c.E, c.D, c.I, c.gu_a, c.gu_b, c.dn_a, c.dn_b, bf);
    const DqMoeRoute r = make_dq_route(c.T, c.E, c.D, c.xs, c.hot, c.invalid);
    DqMoeRun R;
    setup_dq_run(&R, S, r, c.sign_mode);
    const uint32_t n = c.T * r.top_k;
    KOptsGuard og;
    P6uOut base;
    p6u_set(false, 0u);
    if (!p6u_run(R, S, &base)) return;
    // The reference must be the P6P gate_up (the documented 0-bit contract), and every valid hs row must be written.
    size_t unwritten = 0;
    for (size_t i = 0; i < size_t(base.nvalid) * c.I; ++i) unwritten += base.hs[i] == 0xFFFFu;
    char tag[160];
    std::snprintf(tag, sizeof tag, "E=%u D=%u I=%u T=%u xs=%u gu={%u,%u} dn={%u,%u} s%u %s%s%s", c.E, c.D, c.I, c.T, c.xs,
                  c.gu_a, c.gu_b, c.dn_a, c.dn_b, c.sign_mode, bf ? "bf16" : "fp16", c.hot ? " hot" : "",
                  c.invalid ? " unrouted" : "");
    report(K().dq_moe_nax_uses_p6p_gate_up() && unwritten == 0u && base.nvalid > 0u,
           "p6u ref [%s]: P6P gate_up route, %u valid rows, %zu unwritten hs words", tag, base.nvalid, unwritten);
    const bool eligible = c.D <= 2048u;
    for (uint32_t bm : {16u, 17u, 32u}) {
        p6u_set(true, bm);
        const uint32_t sel = K().dq_moe_nax_p6u_gu_bm(n, c.E, c.D);
        P6uOut o;
        if (!p6u_run(R, S, &o)) return;
        const size_t dh = p6u_bitdiff(o.hs, base.hs), dy = p6u_bitdiff(o.ys, base.ys);
        const bool idx_ok = o.inv == base.inv && o.sorted == base.sorted && o.nvalid == base.nvalid;
        report(sel == (eligible ? bm : 0u) && dh == 0u && dy == 0u && idx_ok,
               "p6u %s vs P6P [%s]: route %u, hs %zu / %zu + y_sorted %zu / %zu differing words, inv / sorted %s",
               bm == 32u ? "bm32" : (bm == 17u ? "bm16k1" : "bm16"), tag, sel, dh, o.hs.size(), dy, o.ys.size(),
               idx_ok ? "equal" : "DIFFER");
    }
}

void test_p6u_bf16_1pass() {
    std::printf("\n== P6U single-K-pass exact-BF16 MoE gate_up (bm16 / bm16k1 / bm32 _p6u) == P6P gate_up, 0-bit ==\n");
    if (!K().init_dq_nax(*g_gpu->dev).ok() || !K().dq_moe_nax_uses_p6p_gate_up()) {
        skip("dq_moe_nax P6P route unavailable (no Metal 4 NAX metallib)");
        return;
    }
    {
        KOptsGuard og;
        p6u_set(true, 0u);
        const uint32_t a16 = K().dq_moe_nax_p6u_gu_bm(128u * 8u, 256u, 2048u);
        const uint32_t a32 = K().dq_moe_nax_p6u_gu_bm(4096u * 8u, 256u, 2048u);
        report(a16 == 16u && a32 == 16u,
               "p6u pipelines resolved, auto route = measured winner bm16_p6u (T=128: %u, T=4096: %u; E=256 D=2048)",
               a16, a32);
        report(K().dq_moe_nax_p6u_gu_bm(4096u * 8u, 256u, 4096u) == 0u,
               "p6u gated off for d_model = 4096 (raw scale table KG > 16 -> P6P streamed-scale fallback)");
        p6u_set(false, 32u);
        report(K().dq_moe_nax_p6u_gu_bm(4096u * 8u, 256u, 2048u) == 0u, "p6u_moe_nax_1pass = false -> P6P route");
        Qwen4KernelOpts o = K().opts();
        o.p6u_moe_nax_1pass = true;
        o.p6p_moe_nax = false;
        K().set_opts(o);
        report(K().dq_moe_nax_p6u_gu_bm(4096u * 8u, 256u, 2048u) == 0u,
               "DYNAMO_NO_P6P_MOE_NAX rollback also drops P6U (P6K gate_up)");
    }
    {  // env rollback flag parsed by Qwen4Kernels::init
        const char* prev = std::getenv("DYNAMO_NO_P6U_MOE_NAX_1PASS");
        const std::string saved = prev != nullptr ? prev : "";
        Qwen4Kernels kon, koff;
        setenv("DYNAMO_NO_P6U_MOE_NAX_1PASS", "1", 1);
        const bool off_ok = koff.init(*g_gpu->dev).ok();
        unsetenv("DYNAMO_NO_P6U_MOE_NAX_1PASS");
        const bool on_ok = kon.init(*g_gpu->dev).ok();
        if (prev != nullptr) setenv("DYNAMO_NO_P6U_MOE_NAX_1PASS", saved.c_str(), 1);
        report(off_ok && on_ok && !koff.opts().p6u_moe_nax_1pass && kon.opts().p6u_moe_nax_1pass,
               "DYNAMO_NO_P6U_MOE_NAX_1PASS=1 -> p6u_moe_nax_1pass = false (default true)");
    }
    const P6uCfg edge[] = {
        // odd KG = 3 (two-K-group tail), x_stride > d_model, mixed i8 / i4 experts (both buckets), sign_bits mode 1
        {16u, 384u, 256u, 37u, 448u, 8u, 4u, 4u, 8u, 1u, true, true},
        // KG = 1, d_ff = 128 (one n-block), seeded signs
        {8u, 128u, 128u, 21u, 128u, 4u, 8u, 8u, 4u, 2u, true, true},
        // d_model = 4096 (KG = 32 > 16): P6U ineligible, the route must stay P6P (outputs trivially equal)
        {8u, 4096u, 256u, 19u, 4096u, 4u, 4u, 8u, 8u, 0u, false, true},
    };
    for (const P6uCfg& c : edge) {
        p6u_parity_case(c, false);
        p6u_parity_case(c, true);
    }
    // Qwen4-35B-A3B MoE dims at E = 64: M = 16 .. 2048 (ragged tails mrows < BM at every M; dense experts at M = 2048),
    // DynamoQ (gu i4 / dn i8), uniform INT8 gate_up, and mixed-bit experts.
    for (uint32_t T : {16u, 128u, 512u, 2048u}) {
        const P6uCfg dq{64u, 2048u, 512u, T, 2048u, 4u, 4u, 8u, 8u, 2u, T <= 128u, T == 16u};
        const P6uCfg i8{64u, 2048u, 512u, T, 2048u, 8u, 8u, 8u, 8u, 2u, false, false};
        const P6uCfg mx{64u, 2048u, 512u, T, 2048u, 8u, 4u, 4u, 8u, 0u, true, false};
        p6u_parity_case(dq, (T & 128u) == 0u);
        p6u_parity_case(i8, (T & 128u) != 0u);
        if (T == 128u || T == 2048u) {
            p6u_parity_case(mx, false);
            p6u_parity_case(mx, true);
        }
    }
}

// =========================================================================================================
// P6W (test `p6w_a8_gu_only` (G0)): A8 gate_up -> exact BF16 h~ -> exact BF16 down_proj
// (`qw4_dq_moe_nax_gate_up_gather_bm{16,32}_a8bf_{i8,i4}` + `dq_nax_p6p_dn_`).
// Property test against the 0xFF-poisoned workspace (guarantees both hs AND ys are 100% written & finite —
// prevents the duplicate-branch down_proj-skip bug class forever) and checks numerical agreement vs BF16 P6U.
// =========================================================================================================
void test_p6w_a8_gu_only() {
    std::printf("\n== P6W A8 gate_up-only -> exact BF16 down_proj (bm16 / bm32 a8bf) G0 + property tests ==\n");
    if (!K().init_dq_nax(*g_gpu->dev).ok() || !K().dq_moe_nax_uses_a8_gu_only(2048u, 512u)) {
        skip("dq_moe_nax P6W a8bf route unavailable (no Metal 4 NAX metallib)");
        return;
    }
    report(!K().dq_moe_nax_uses_a8_gu_only(4096u, 512u),
           "p6w_a8_gu_only gated off for d_model = 4096 (KG > 16)");
    const P6uCfg cases[] = {
        {16u, 384u, 256u, 37u, 448u, 8u, 4u, 4u, 8u, 1u, true, true},   // odd KG=3, x_stride > D, mixed i8/i4
        {8u, 128u, 128u, 21u, 128u, 4u, 8u, 8u, 4u, 2u, true, true},    // KG=1, sign_mode=2
        {64u, 2048u, 512u, 64u, 2048u, 4u, 4u, 8u, 8u, 2u, true, false},// Qwen4-35B DynamoQ (gu i4, dn i8)
        {64u, 2048u, 512u, 256u, 2048u, 8u, 8u, 8u, 8u, 2u, false, false}, // uniform i8
    };
    for (const P6uCfg& c : cases) {
        for (bool bf : {false, true}) {
            DqMoeSet S;
            make_dq_moe(&S, c.E, c.D, c.I, c.gu_a, c.gu_b, c.dn_a, c.dn_b, bf);
            const DqMoeRoute r = make_dq_route(c.T, c.E, c.D, c.xs, c.hot, c.invalid);
            DqMoeRun R;
            setup_dq_run(&R, S, r, c.sign_mode);

            // Reference: exact BF16 dq_moe_nax.
            KOptsGuard og;
            P6uOut ref;
            if (!p6u_run(R, S, &ref)) return;

            // Quantize r.xt (BF16 [T, xs]) -> per-128-block int8 x_q + float x_sx (exact recipe of wht128_i8s_prefill).
            const uint32_t KG = c.D / 128u;
            Buf xq = make_buf(size_t(c.T) * c.xs);
            Buf xsx = make_buf(size_t(c.T) * KG * sizeof(float));
            const auto* xt = r.xt.as<uint16_t>();
            auto* qp = xq.as<int8_t>();
            auto* sp = xsx.as<float>();
            for (uint32_t t = 0; t < c.T; ++t) {
                for (uint32_t b = 0; b < KG; ++b) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 128u; ++j) {
                        amax = std::max(amax, std::fabs(bf2f(xt[size_t(t) * c.xs + b * 128u + j])));
                    }
                    const float sc = amax / 127.0f;
                    sp[size_t(t) * KG + b] = sc;
                    for (uint32_t j = 0; j < 128u; ++j) {
                        const float v = bf2f(xt[size_t(t) * c.xs + b * 128u + j]);
                        const float qf = sc > 0.0f ? std::clamp(std::rint(v / sc), -127.0f, 127.0f) : 0.0f;
                        qp[size_t(t) * c.xs + b * 128u + j] = static_cast<int8_t>(qf);
                    }
                }
            }

            R.a.a8 = true;
            R.a.a8_gu_only = true;
            R.a.x_q = xq.view();
            R.a.x_sx = xsx.view();
            R.a.xq_stride = c.xs;

            for (uint32_t bm : {16u, 32u}) {
                Qwen4KernelOpts o = K().opts();
                o.p6r_a8_gu_bm = bm;
                K().set_opts(o);
                P6uOut got;
                if (!p6u_run(R, S, &got)) return;
                size_t unw_hs = 0, unw_ys = 0, nonfin = 0;
                double d2 = 0.0, n2 = 0.0, dot = 0.0, g2 = 0.0;
                for (size_t i = 0; i < size_t(got.nvalid) * c.I; ++i) unw_hs += got.hs[i] == 0xFFFFu;
                for (size_t i = 0; i < size_t(got.nvalid) * c.D; ++i) {
                    unw_ys += got.ys[i] == 0xFFFFu;
                    const float rf = bf2f(ref.ys[i]);
                    const float gf = bf2f(got.ys[i]);
                    if (!std::isfinite(gf)) ++nonfin;
                    const double df = double(gf) - double(rf);
                    d2 += df * df;
                    n2 += double(rf) * double(rf);
                    g2 += double(gf) * double(gf);
                    dot += double(rf) * double(gf);
                }
                const double rel = n2 > 0.0 ? std::sqrt(d2 / n2) : std::sqrt(d2);
                const double cos = (n2 > 0.0 && g2 > 0.0) ? (dot / std::sqrt(n2 * g2)) : 1.0;
                const bool idx_ok = got.inv == ref.inv && got.sorted == ref.sorted && got.nvalid == ref.nvalid;
                report(idx_ok && unw_hs == 0u && unw_ys == 0u && nonfin == 0u && rel < 3.5e-2 && cos > 0.999,
                       "p6w_a8_gu_only bm=%u E=%u D=%u I=%u T=%u bf=%d: unw_hs=%zu unw_ys=%zu nonfin=%zu rel=%.4e cos=%.6f",
                       bm, c.E, c.D, c.I, c.T, int(bf), unw_hs, unw_ys, nonfin, rel, cos);
            }
        }
    }
}

// Paired ABBA (`test_qwen4_nax p6u_bf16_1pass_bench`): Qwen4-35B-A3B routed MoE (E = 256, top-8, D = 2048, I = 512,
// dn = i8), uniform gate_up i8 | i4, FP16 / BF16 scales, M = 128 .. 4096. gate_up alone: P6P (B) vs bm16_p6u /
// bm16k1_p6u / bm32_p6u (A) on their own scanned tile lists; full routed MoE (scan + bucket + gate_up + down) via
// dq_moe_nax: P6P route (B) vs P6U forced 16 / 32 (A). Ratio B / A > 1 => P6U faster.
void test_p6u_bf16_1pass_bench() {
    std::printf("\n== P6U paired ABBA (within-process, cycle 0 dropped): P6U gate_up (A) vs P6P gate_up (B); B/A > 1 => "
                "P6U faster ==\n");
    if (!K().init_dq_nax(*g_gpu->dev).ok() || !K().dq_moe_nax_uses_p6p_gate_up()) {
        skip("dq_moe_nax P6P route unavailable");
        return;
    }
    auto pipes = [](const char* tag, MetalPipeline* pl) {
        for (uint32_t b = 0; b < 2u; ++b) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "qw4_dq_moe_nax_gate_up_gather_%s_%s", tag, b == 0u ? "i8" : "i4");
            if (!g_gpu->dev->get_pipeline(nm, &pl[b]).ok()) {
                report(false, "pipeline %s missing", nm);
                return false;
            }
        }
        return true;
    };
    MetalPipeline pp[2], pu16[2], pu16k1[2], pu32[2];
    if (!pipes("bm16_p6p", pp) || !pipes("bm16_p6u", pu16) || !pipes("bm16k1_p6u", pu16k1) || !pipes("bm32_p6u", pu32)) {
        return;
    }
    KOptsGuard og;
    const uint32_t E = 256, D = 2048, I = 512;
    struct Row {
        uint32_t gu, T;
        bool     bf;
        double   u16, u16k1, u32, f16, f32;
    };
    std::vector<Row> rows;
    for (uint32_t gu : {4u, 8u}) {
        for (bool bf : {false, true}) {
            DqMoeSet S;
            make_dq_moe(&S, E, D, I, gu, gu, 8, 8, bf);
            for (uint32_t T : {128u, 512u, 1024u, 2048u, 4096u}) {
                const DqMoeRoute r = make_dq_route(T, E, D, D, false, false);
                DqMoeRun R16, R32;  // BM 16 (P6O scan) / BM 32 (P6O scan | QW4_DQ_P6U_GU_BM32) gate_up tile lists
                setup_dq_run(&R16, S, r, 2);
                setup_dq_run(&R32, S, r, 2);
                BufferView ys, inv;
                p6u_set(true, 16u);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R16.a, &ys, &inv); }));
                p6u_set(true, 32u);
                REQUIRE_OK(run_frame([&](MetalCommandStream& s) { return K().dq_moe_nax(s, R32.a, &ys, &inv); }));
                auto gu_enc = [&](DqMoeRun& R, const MetalPipeline* pl) {
                    return [&R, pl, &S, &r](MetalCommandStream& s) {
                        encode_dq_gather_gu(s, R, S, r, pl);
                        return Status::Ok();
                    };
                };
                const AbbaResult a16 = abba(gu_enc(R16, pu16), gu_enc(R16, pp), 10, 4);
                const AbbaResult a16k1 = abba(gu_enc(R16, pu16k1), gu_enc(R16, pp), 10, 4);
                const AbbaResult a32 = abba(gu_enc(R32, pu32), gu_enc(R16, pp), 10, 4);
                char nm[128];
                std::snprintf(nm, sizeof nm, "gate_up T=%u gu=i%u %s", T, gu, bf ? "bf16" : "fp16");
                print_abba((std::string(nm) + " bm16_p6u").c_str(), "p6u", "p6p", a16);
                print_abba((std::string(nm) + " bm16k1_p6u").c_str(), "p6u", "p6p", a16k1);
                print_abba((std::string(nm) + " bm32_p6u").c_str(), "p6u", "p6p", a32);
                // Full routed MoE (dq_moe_nax: scan + bucket + gate_up + down), route switched at encode time.
                auto full = [&](bool on, uint32_t bm) {
                    return [&R16, on, bm](MetalCommandStream& s) {
                        p6u_set(on, bm);
                        BufferView y, iv;
                        return K().dq_moe_nax(s, R16.a, &y, &iv);
                    };
                };
                const AbbaResult f16 = abba(full(true, 16u), full(false, 0u), 8, 2);
                const AbbaResult f32 = abba(full(true, 32u), full(false, 0u), 8, 2);
                std::snprintf(nm, sizeof nm, "routed MoE T=%u gu=i%u dn=i8 %s", T, gu, bf ? "bf16" : "fp16");
                print_abba((std::string(nm) + " p6u16").c_str(), "p6u", "p6p", f16);
                print_abba((std::string(nm) + " p6u32").c_str(), "p6u", "p6p", f32);
                report(std::isfinite(a16.speedup) && std::isfinite(a32.speedup) && std::isfinite(f16.speedup) &&
                           std::isfinite(f32.speedup),
                       "p6u ABBA T=%u gu=i%u %s ran", T, gu, bf ? "bf16" : "fp16");
                rows.push_back({gu, T, bf, a16.speedup, a16k1.speedup, a32.speedup, f16.speedup, f32.speedup});
            }
        }
    }
    std::printf("\n  P6U summary (median B/A = P6P time / P6U time; > 1 => P6U faster)\n");
    std::printf("  %-4s %-5s %5s | %8s %8s %8s | %10s %10s\n", "gu", "scale", "T", "gu bm16", "gu k1", "gu bm32",
                "MoE p6u16", "MoE p6u32");
    for (const Row& w : rows) {
        std::printf("  i%-3u %-5s %5u | %8.4f %8.4f %8.4f | %10.4f %10.4f\n", w.gu, w.bf ? "bf16" : "fp16", w.T, w.u16,
                    w.u16k1, w.u32, w.f16, w.f32);
    }
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("=== dynamo Qwen4 M3.1 NAX prefill G0 suite (tests/qwen4/test_qwen4_nax) ===\n");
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
        for (int i = 1; i < argc; ++i) {
            if (is_metallib_arg(argv[i])) lib_cfg.metallib_path = argv[i];
        }
        st = load_qwen4_metallib(*gpu.dev, lib_cfg, &gpu.metallib);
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
        st = gpu.nax.init(*gpu.dev);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Qwen4NaxKernels: %zu qw4_*_nax pipelines resolved\n", kNaxKernelNames.size());

        const char* only = nullptr;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) {
                g_bench_full = true;
            } else if (!is_metallib_arg(argv[i])) {
                only = argv[i];
            }
        }
        {
            const bool env_off = env_set("DYNAMO_NO_QW4_M5_NAX_OPT");
            const Qwen4NaxOpts& o = gpu.nax.opts();
            std::printf("M5 NAX opts: m5_gather=%d m5_qsa=%d (DYNAMO_NO_QW4_M5_NAX_OPT %s)\n", int(o.m5_gather),
                        int(o.m5_qsa), env_off ? "set" : "unset");
            report(o.m5_gather == !env_off && o.m5_qsa == !env_off,
                   "Qwen4NaxKernels::init parsed DYNAMO_NO_QW4_M5_NAX_OPT (%s -> M5 opts %s)",
                   env_off ? "set" : "unset", env_off ? "off (M4 / M2 rollback)" : "on");
        }
        // `on_demand` tests only run when named explicitly (multi-GiB E = 256 benchmark shapes).
        struct T {
            const char* name;
            void (*fn)();
            bool on_demand;
        };
        const T tests[] = {
            {"dense", test_dense, false},          {"moe", test_moe, false},
            {"m5moe", test_m5_moe, false},         {"qsa", test_qsa, false},
            {"gdn", test_gdn, false},              {"attn", test_attention, false},
            {"ulong", test_attention_ulong, false}, {"bench", test_bench, false},
            {"m5bench", test_m5_bench, true},      {"dqmoe", test_dq_moe_gather, false},
            {"dqbench", test_dq_moe_bench, true},
            {"p6i_argmax16", test_p6i_argmax16, false}, {"p6i_top16", test_p6i_top16, false},
            {"p6i_q2", test_p6i_q2, false},
            {"dense16", test_dense_16x64, false},
            {"p6l_qsa_bq32", test_p6l_qsa_bq32, false},
            {"p6l_qsa_bq2g8", test_p6l_qsa_bq2g8, false},
            {"p6m_qsa_bq4g8", test_p6m_qsa_bq4g8, false},
            {"p6m_gdn_prep", test_p6m_gdn_prep, false},
            {"p6n_router", test_p6n_router, false},
            {"p6n_gdn_profile", test_p6n_gdn_profile, false},
            {"p6n_gdn", test_p6n_gdn, false},
            {"p6n_audit", test_p6n_audit, true},
            {"p6o_hc", test_p6o_hc_nax, false},
            {"p6o_hc_prof", test_p6o_hc_profile, true},
            {"p6p_gdn_profile", test_p6p_gdn_profile, false},
            {"p6p_gdn_conv_norm", test_p6p_gdn_conv_norm, false},
            {"p6p_gdn", test_p6p_gdn, false},
            {"p6q_hc", test_p6q_hc, false},
            {"p6q_bench", test_p6q_bench, true},
            {"p6q_hc_opt", test_p6q_hc_opt, false},
            {"p6q_hc_xover", test_p6q_hc_xover, true},
            {"p6r_qsa", test_p6r_qsa, false},
            {"p6r_qsa_bench", test_p6r_qsa_bench, true},
            {"p6r_qsa_v2", test_p6r_qsa_v2, false},
            {"p6r_qsa_v2_bench", test_p6r_qsa_v2_bench, true},
            {"p6r_gdn", test_p6r_gdn, false},
            {"p6u_bf16_1pass", test_p6u_bf16_1pass, false},
            {"p6u_bf16_1pass_bench", test_p6u_bf16_1pass_bench, true},
            {"p6w_a8_gu_only", test_p6w_a8_gu_only, false},
        };
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr ? std::strcmp(only, t.name) != 0 : t.on_demand) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) {
            report(false, "no test matched '%s'", only != nullptr ? only : "");
        }

        std::printf("\n=== G0 summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
        if (g_checks <= 1) {
            std::printf("FAILED (no checks ran)\n");
            g_gpu = nullptr;
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        g_gpu = nullptr;
        return g_failures == 0 ? 0 : 1;
    }
}

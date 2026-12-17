// tests/test_kernels_dq.mm — G0 property tests + microbenchmarks for the shared DynamoQ kernels (lane p6c-kernels).
//
// Spec docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §3.6 G0 and §5.3:
//   splitmix   : CPU splitmix64 known-answer vectors (Python packer twin) + seed -> SIGN_BITS expansion.
//   pack_probe : P3b — exact INT64-style CPU decode of LSB-first two's-complement int8/int4/int2 (spec §1.2 byte
//                examples, all 256 byte patterns) vs GPU readback through BOTH the STRICT GEMV (one-hot x~) and the
//                NAX GEMM (identity A, tilek = G K-offset slicing of the sub-byte device tensor, ragged N); injected
//                bugs (swapped nibble/crumb order, offset-binary, sign-magnitude) are DETECTED.
//   wht        : P3d — dyn_dq_wht{128,256}_rows 0 ULP vs the CPU unnormalized butterfly for sign_mode 0/1/2, BF16 and
//                FP32 inputs, BF16 output; sign bits at word boundaries (i = 31, 32, 63); seeded == expanded bits;
//                wrong seed detected; FP64 Sylvester oracle; H·H = b·I; R = 1..8 rows-exact.
//   gemv       : G0 + P2a + P3c — dyn_dq_gemv_{i8,i4,i2} x G {64,128} x K {128..10240} x N {16..248320} vs an FP64
//                oracle on the dequantized weights; row t of R = 1..8 == the 1-row dispatch (0-bit) for the auto and
//                every forced split_k; bf16 scales; FP32 / Residual epilogues.
//   nax        : G0 FAST — dyn_dq_gemm_nax_{i8,i4,i2} x G x A modes (BF16 x~ device-direct, FP32 x~ staged, fused
//                WHT-128 with sign_mode 0/1/2) x ragged M / N vs FP64 oracle; output bounds respected.
//   a8         : dyn_dq_wht128_i8s_prefill vs CPU (q within 1, s_x rel 1e-6) + dyn_dq_gemm_nax_a8_{i8,i4,i2} vs an
//                FP64 oracle on the GPU's own int8 activations (exact int32 chunks) and vs the unquantized oracle.
//   nax_tiles  : P6F BM=16 small-M tile (dyn_dq_gemm_nax_bm16_{i8,i4}) x G x ragged shapes x A modes x M = 1..17, 63..65
//                vs the FP64 oracle; p6f_dq_nax_bm16 gating; route() under strict_rows_exact / the G0 waiver.
//   gemv_r16   : Phase G — R = 1..16 rows-exact (R<=8 / monomorphic r6..r16 kernels / tiered wave plan), FP64 oracle,
//                FP32 / residual epilogues, [2048->248320] at R = 16.  r16_opts: DYNAMO_NO_P6G_GEMV_R16, max_gemv_rows(),
//                gemv() row + buffer-extent bounds, linear() strict chunking.  bench_r16: 2x8 vs single pass vs auto plan
//                + GEMV-2x8 vs GEMV-R16 vs NaxBm16 (ABBA x6).
//   bench_bm16 : BM=16 vs 64x64 vs <=8-row GEMV at R = 5..16 (hot + cold, within-process ABBA x6, cycle 0 dropped).
//   linear     : routed DqKernels::linear under default / DYNAMO_NO_P6C_DQ_NAX / _FUSED_WHT / _I2_NAX / A8 opt-in;
//                route selection; rows <= 8 chunk parity with 1-row decode (0-bit) under every flag.
//   gather     : dyn_dq_row_i4_gather exact rA(q * f16(s)) (+ bf16 scales, invalid ids -> 0, copies).
//   bench      : µs + effective GB/s for dyn_dq_gemv_i4 [2048->8192], [2048->2048] at R = 1, 4, 8 (hot / cold
//                weights, serial / pipelined) and dyn_dq_gemm_nax_i4 at M = 2048 (device-A vs fused WHT vs pre-pass:
//                the spec §1.3.3 <= 15% fused-overhead gate) + the A8 route. Informational (never fails on speed).
//
//   tgx        : P6O exact-R GEMV dyn_dq_gemv_{tgx,xr,xrn}_r{3..8}_{i8,i4} (TG-staged x~ | direct, native / alternate NR)
//                + the routed auto path: row t of R = 3..8 (auto 1..8) == the 1-row baseline decode, 0-bit, over the Qwen4
//                shapes x {fp16, bf16} scales x {bf16, f32, residual, hc_fuse} and edge shapes (ragged N, CPQ % LG != 0,
//                LG < 8, G = 64) x every forced split_k; untouched tail rows / hc_x checked.
//   tgx_opts   : DYNAMO_NO_P6O_DQ_GEMV_TGX env + programmatic rollback, gemv_p6o() == route table, forced-variant bounds,
//                auto == rollback == forced variants (0-bit).
//   bench_tgx  : on demand (`bench_tgx [cycles]`): paired ABBA baseline vs TGX / XR / XRN vs routed, Qwen4 shapes, R = 1..8.
//   p6p_bm128  : P6P dyn_dq_gemm_nax_bm128_{i8,i4} (BM = 128 x BN = 64, 256 threads, Bf16 A): pipelines (>= 256 threads),
//                128 x 64 / NSG = 8 cooperative-tensor layout probe (hoist4), FP64 oracle + 0-bit == 64x64 over ragged M / N,
//                fp16 (+ subnormal) / bf16 scales, KG 5..64, 6 epilogues, untouched bounds; 64-row offset invariance;
//                nax_tile() routing; gemm_nax() on / off == direct dispatches; DYNAMO_NO_P6P_DQ_NAX_BM128 / _MIN_M env.
//   bench_p6p  : on demand (`bench_p6p [cycles]`): paired ABBA 64x64 vs bm128, M = 128..2048, Qwen4 dense shapes, i8 / i4.
//   p6p_gdn_out: DYNAMO_NO_P6P_GDN_OUT env + rollback, gemv_p6p_route() routing, R=1..8 0-bit parity (fp16/bf16 scales,
//                Qwen4 + edge shapes, all epilogues, forced split_k) + linear() StrictGemv parity.
//   bench_p6p_gemv : on demand (`bench_p6p_gemv [cycles]`): paired ABBA baseline vs P6O vs P6P on Qwen4 shapes R=1..8.
//   p6q_a8     : P6Q A8 — int32 CT layout probe (hoisted epilogue taken), STRICT dyn_dq_wht128_q8_rows == CPU (0-bit q / s_x;
//                sign modes, BF16 / FP32 in, tiny scales; host check of the division-free quotient), P6Q
//                dyn_dq_gemm_nax_a8_{i8,i4} (+ no-hoist / runtime-KG / swizzle mode-bit variants) == legacy tile 0-bit
//                + FP64 own-q oracle (fp16 / bf16 scales, G 64 / 128, KG up to 64,
//                ragged M / N), BF16 / residual / hc_fuse epilogues 0-bit, BM16 rows == 64x64 rows (M = 1..17), rel L2 vs
//                FP32-activation reference < 1e-2, DYNAMO_NO_P6Q_A8_NAX env + programmatic rollback == legacy kernels,
//                DqAMode::Int8, route() unchanged.
//   bench_p6q  : on demand (`bench_p6q [cycles]`): paired ABBA BF16 NAX vs legacy A8 vs P6Q A8 (+ sub-variants, quantizers),
//                Qwen4 dense + vocab shapes, M = 16..4096, hot + cold.
//   p6r_bm16   : P6R small-M plan: DYNAMO_NO_P6R_BM16_OPT / DYNAMO_NO_P6R_I2_A8 env, A8 hoist probes, split-K BM16 (BF16
//                Bf16 / Fused / F32 A + A8) vs FP64 oracles and vs S = 1, split-K epilogues through dyn_dq_gemv_reduce,
//                hoist16 == scalar epilogue (0-bit), strict_rows_exact linear() 0-bit unchanged (P6R on vs off), plan /
//                route / rollback table, linear() !strict per plan cell vs FP64, split_k validation + auto rules.
//   p6r_i2     : INT2 A8: P6R 64x64 == legacy tile 0-bit, BM16 == 64x64 rows 0-bit, split-K, own-q FP64 oracle, epilogues,
//                rel L2 <= 5.5e-3 vs the FMT_INT2 FP64 oracle (FP32 activations), DYNAMO_NO_P6R_I2_A8 rollback.
//   bench_p6r  : on demand (`bench_p6r [cycles]`): paired ABBA, cold weights, Qwen4 dense shapes x M = 4..16: GEMV vs BF16
//                BM16 (S = 1, 2, 4) vs A8 BM16 (S = 1, 2, 4, scalar epilogue) vs Fused + pre-passes.
//   bench_p6r_i2: on demand (`bench_p6r_i2 [cycles]`): INT2 A8 P6R vs legacy A8 tile vs BF16 NAX, M = 8, 16, 512, 2048.
//
// Usage: test_kernels_dq [path/x.metallib] [test-name [cycles]]. Exit 0 pass, 1 fail, 77 no Metal 4 / NAX device.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/dq_kernels.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace dynamo;

namespace {

// =====================================================================================================================
// Reporting / harness
// =====================================================================================================================
int g_checks = 0, g_failures = 0;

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

void note(const char* fmt, ...) {
    std::printf("  [INFO] ");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
}

struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    DqKernels                           dk;
};
Gpu* g_gpu = nullptr;

DqKernels& DK() { return g_gpu->dk; }

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return mb.view(off, len); }
};

Buf make_buf(uint64_t bytes) {
    Buf b;
    const Status st = g_gpu->dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(b.mb.size));
    return b;
}

template <typename F> Status run_frame(F&& enc) {
    MetalCommandStream& s = *g_gpu->stream;
    Status st = s.begin_frame();
    if (!st.ok()) return st;
    const Status est = enc(s);
    uint64_t v = 0;
    st = s.commit(&v);
    if (!st.ok()) return st;
    st = s.wait_event(v);
    if (!st.ok()) return st;
    return est;
}

#define RUN_OK(what, ...)                                                                    \
    do {                                                                                     \
        const Status _st = run_frame([&](MetalCommandStream& s) -> Status { __VA_ARGS__ }); \
        if (!_st.ok()) {                                                                     \
            report(false, "%s: %s", what, _st.message.c_str());                              \
            return;                                                                          \
        }                                                                                    \
    } while (0)

// =====================================================================================================================
// Numeric helpers
// =====================================================================================================================
uint64_t mix64(uint64_t x) {  // independent splitmix64 (test-local RNG + cross-check of dq_splitmix64)
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s++ * 0xD6E8FEB86659FD93ull); }
    double   uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
    double   sym() { return 2.0 * uni() - 1.0; }                                    // [-1, 1)
    int      irange(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }
};

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float rA(float f) { return bf2f(f2bf(f)); }
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
uint16_t f2h(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}
float h2f(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
}
float scale_f(uint16_t raw, bool bf) { return bf ? bf2f(raw) : h2f(raw); }

// Exact sign flip.
float sign_apply(float v, bool neg) {
    uint32_t u = fbits(v) ^ (neg ? 0x80000000u : 0u);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// CPU unnormalized Sylvester butterfly, ascending strides, (lo + hi, lo - hi) — the STRICT GPU sum tree.
void cpu_wht(float* v, uint32_t b) {
    for (uint32_t h = 1; h < b; h <<= 1) {
        for (uint32_t i = 0; i < b; ++i) {
            if ((i & h) == 0) {
                const float a = v[i];
                const float c = v[i | h];
                v[i] = a + c;
                v[i | h] = a - c;
            }
        }
    }
}

// σ_i (true <=> -1) for a sign record.
struct HostSigns {
    uint32_t              mode = 0;
    uint64_t              seed = 0;
    std::vector<uint32_t> bits;  // mode 1
    bool neg(uint32_t i) const {
        if (mode == 1) return ((bits[i >> 5] >> (i & 31)) & 1u) != 0;
        if (mode == 2) return dq_seed_sign(seed, i);
        return false;
    }
};

// x~ = H_b(σ ⊙ x) for one row (FP32, STRICT order).
void cpu_rotate_row(const float* x, float* out, uint32_t K, uint32_t b, const HostSigns& sg) {
    for (uint32_t k = 0; k < K; ++k) out[k] = sign_apply(x[k], sg.neg(k));
    for (uint32_t k0 = 0; k0 < K; k0 += b) cpu_wht(out + k0, b);
}

struct Err {
    double rel_l2 = 0, max_abs = 0, worst_ratio = 0;  // worst |d| / (tol * max(1, |ref|))
};
Err compare(const std::vector<double>& ref, const std::vector<float>& got, double abs_tol_factor = 1.5e-2) {
    double num = 0, den = 0;
    Err e;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        e.worst_ratio = std::max(e.worst_ratio, std::fabs(d) / (abs_tol_factor * std::max(1.0, std::fabs(ref[i]))));
        if (!std::isfinite(got[i])) e.worst_ratio = 1e30;
    }
    e.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

// =====================================================================================================================
// Synthetic DynamoQ weights (LSB-first two's complement, row-major [n, k])
// =====================================================================================================================
struct HostW {
    uint32_t              n = 0, k = 0, bits = 4, G = 128;
    bool                  bf = false;
    std::vector<int8_t>   q;       // [n, k] decoded values
    std::vector<uint8_t>  packed;  // [n, k*bits/8]
    std::vector<uint16_t> s;       // [n, k/G]
    float                 scale(uint32_t row, uint32_t g) const { return scale_f(s[size_t(row) * (k / G) + g], bf); }
};

void pack_w(HostW& w) {
    const uint32_t per = 8 / w.bits;
    const uint32_t mask = (1u << w.bits) - 1u;
    w.packed.assign(size_t(w.n) * w.k * w.bits / 8, 0);
    for (size_t i = 0; i < size_t(w.n) * w.k; ++i) {
        const uint32_t raw = uint32_t(int32_t(w.q[i])) & mask;
        w.packed[i / per] = uint8_t(w.packed[i / per] | (raw << ((i % per) * w.bits)));
    }
}

// Independent INT64 decode oracle of the spec §1.2 formula.
int64_t ref_decode(const uint8_t* bytes, size_t idx, uint32_t bits) {
    const uint32_t per = 8 / bits;
    const int64_t raw = (bytes[idx * bits / 8] >> ((idx % per) * bits)) & ((1 << bits) - 1);
    return raw >= (int64_t(1) << (bits - 1)) ? raw - (int64_t(1) << bits) : raw;
}
// Injected bugs (P3b negative controls).
int64_t bug_swapped(const uint8_t* bytes, size_t idx, uint32_t bits) {  // MSB-first within the byte
    const uint32_t per = 8 / bits;
    const int64_t raw = (bytes[idx * bits / 8] >> ((per - 1 - idx % per) * bits)) & ((1 << bits) - 1);
    return raw >= (int64_t(1) << (bits - 1)) ? raw - (int64_t(1) << bits) : raw;
}
int64_t bug_offset(const uint8_t* bytes, size_t idx, uint32_t bits) {  // offset-binary
    const uint32_t per = 8 / bits;
    const int64_t raw = (bytes[idx * bits / 8] >> ((idx % per) * bits)) & ((1 << bits) - 1);
    return raw - (int64_t(1) << (bits - 1));
}
int64_t bug_signmag(const uint8_t* bytes, size_t idx, uint32_t bits) {  // sign-magnitude
    const uint32_t per = 8 / bits;
    const int64_t raw = (bytes[idx * bits / 8] >> ((idx % per) * bits)) & ((1 << bits) - 1);
    const int64_t mag = raw & ((int64_t(1) << (bits - 1)) - 1);
    return (raw >> (bits - 1)) ? -mag : mag;
}

HostW make_w(uint32_t n, uint32_t k, uint32_t bits, uint32_t G, uint64_t seed, bool bf = false) {
    HostW w;
    w.n = n;
    w.k = k;
    w.bits = bits;
    w.G = G;
    w.bf = bf;
    Rng r(seed);
    const int lo = -(1 << (bits - 1)), hi = (1 << (bits - 1)) - 1;
    w.q.resize(size_t(n) * k);
    for (auto& v : w.q) v = int8_t(r.irange(lo, hi));
    w.s.resize(size_t(n) * (k / G));
    const float mag = bits == 8 ? 1.0f / 8192.0f : bits == 4 ? 1.0f / 1024.0f : 1.0f / 256.0f;
    for (auto& v : w.s) {
        const float f = float((0.5 + r.uni()) * mag);
        v = bf ? f2bf(f) : f2h(f);
    }
    pack_w(w);
    return w;
}

struct DevW {
    Buf      q, s;
    DqWeight w;
};
DevW upload(const HostW& h) {
    DevW d;
    d.q = make_buf(h.packed.size());
    std::memcpy(d.q.as<void>(), h.packed.data(), h.packed.size());
    d.s = make_buf(h.s.size() * 2);
    std::memcpy(d.s.as<void>(), h.s.data(), h.s.size() * 2);
    d.w.q = d.q.view();
    d.w.scales = d.s.view();
    d.w.n = h.n;
    d.w.k = h.k;
    d.w.bits = h.bits;
    d.w.group_size = h.G;
    d.w.scale_bf16 = h.bf;
    return d;
}

// FP64 oracle on the dequantized weights: y[r, n] = Σ_g s[n,g] Σ_{k∈g} q[n,k] a[r,k] for selected rows n.
std::vector<double> oracle(const HostW& w, const std::vector<float>& a, uint32_t rows, uint32_t a_stride,
                           const std::vector<uint32_t>& ns) {
    std::vector<double> y(size_t(rows) * ns.size());
    // Blocks capture C++ objects by const copy: pass raw pointers only (no copies of the weight vectors).
    const HostW* wp = &w;
    const float* ap = a.data();
    const uint32_t* nsp = ns.data();
    const size_t nn = ns.size();
    double* yp = y.data();
    dispatch_apply(nn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
        const uint32_t KG = wp->k / wp->G;
        const uint32_t n = nsp[j];
        const int8_t* qr = wp->q.data() + size_t(n) * wp->k;
        for (uint32_t r = 0; r < rows; ++r) {
            const float* ar = ap + size_t(r) * a_stride;
            double acc = 0;
            for (uint32_t g = 0; g < KG; ++g) {
                double pg = 0;
                for (uint32_t k = g * wp->G; k < (g + 1) * wp->G; ++k) pg += double(qr[k]) * double(ar[k]);
                acc += pg * double(wp->scale(n, g));
            }
            yp[size_t(r) * nn + j] = acc;
        }
    });
    return y;
}

std::vector<uint32_t> all_rows(uint32_t n) {
    std::vector<uint32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = i;
    return v;
}
// Row subset for huge N: head, tail, and a strided middle.
std::vector<uint32_t> sample_rows(uint32_t n) {
    if (n <= 4096) return all_rows(n);
    std::vector<uint32_t> v;
    for (uint32_t i = 0; i < 512; ++i) v.push_back(i);
    for (uint32_t i = 512; i < n - 512; i += 997) v.push_back(i);
    for (uint32_t i = n - 512; i < n; ++i) v.push_back(i);
    return v;
}

std::vector<float> gather_rows(const float* y, uint32_t rows, uint32_t y_stride, const std::vector<uint32_t>& ns) {
    std::vector<float> o(size_t(rows) * ns.size());
    for (uint32_t r = 0; r < rows; ++r)
        for (size_t j = 0; j < ns.size(); ++j) o[size_t(r) * ns.size() + j] = y[size_t(r) * y_stride + ns[j]];
    return o;
}
std::vector<float> gather_rows_bf(const uint16_t* y, uint32_t rows, uint32_t y_stride, const std::vector<uint32_t>& ns) {
    std::vector<float> o(size_t(rows) * ns.size());
    for (uint32_t r = 0; r < rows; ++r)
        for (size_t j = 0; j < ns.size(); ++j) o[size_t(r) * ns.size() + j] = bf2f(y[size_t(r) * y_stride + ns[j]]);
    return o;
}

std::vector<float> rand_vec(size_t n, uint64_t seed, double scale) {
    Rng r(seed);
    std::vector<float> v(n);
    for (auto& x : v) x = float(r.sym() * scale);
    return v;
}
std::vector<uint16_t> to_bf(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f2bf(v[i]);
    return o;
}
std::vector<float> from_bf(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf2f(v[i]);
    return o;
}

template <typename T> Buf upload_vec(const std::vector<T>& v) {
    Buf b = make_buf(v.size() * sizeof(T));
    std::memcpy(b.as<void>(), v.data(), v.size() * sizeof(T));
    return b;
}

HostSigns make_signs(uint32_t mode, uint32_t K, uint64_t seed) {
    HostSigns s;
    s.mode = mode;
    s.seed = seed;
    if (mode == 1) {
        s.bits.resize((K + 31) / 32);
        dq_expand_sign_seed(seed, K, s.bits.data());
    }
    return s;
}

DqSigns dev_signs(const HostSigns& h, const Buf* bits) {
    DqSigns d;
    d.mode = h.mode;
    d.seed = h.seed;
    if (h.mode == 1 && bits != nullptr) d.bits = bits->view();
    return d;
}

const char* bits_name(uint32_t b) { return b == 8 ? "i8" : b == 4 ? "i4" : "i2"; }

// =====================================================================================================================
// splitmix
// =====================================================================================================================
void test_splitmix() {
    std::printf("\n-- splitmix64 (sign_mode 2 generator) --\n");
    // Reference SplitMix64 stream from state 0 (out_i = mix(gamma * (i + 1))): our f(x) = mix(x + gamma) => f(gamma*i).
    const uint64_t kat[4] = {0xE220A8397B1DCDAFull, 0x6E789E6AA1B965F4ull, 0x06C45D188009454Full, 0xF88BB8A8724C81ECull};
    bool ok = true;
    for (uint64_t i = 0; i < 4; ++i) ok &= dq_splitmix64(0x9E3779B97F4A7C15ull * i) == kat[i];
    report(ok, "dq_splitmix64 known-answer vectors (state 0, 4 outputs)");
    bool same = true;
    for (uint64_t x = 0; x < 100000; ++x) {
        const uint64_t v = x * 0x1234567ull ^ (x << 40);
        same &= dq_splitmix64(v) == mix64(v);
    }
    report(same, "dq_splitmix64 == independent twin on 1e5 inputs");
    std::vector<uint32_t> bits((300 + 31) / 32, 0xFFFFFFFFu);
    dq_expand_sign_seed(0xABCDEF0123456789ull, 300, bits.data());
    bool exp_ok = (bits.back() >> (300 & 31)) == 0;
    uint32_t negs = 0;
    for (uint32_t i = 0; i < 300; ++i) {
        const bool b = ((bits[i >> 5] >> (i & 31)) & 1u) != 0;
        exp_ok &= b == ((dq_splitmix64(0xABCDEF0123456789ull + i) >> 63) != 0);
        negs += b ? 1 : 0;
    }
    report(exp_ok && negs > 100 && negs < 200, "dq_expand_sign_seed: bit i == splitmix64(seed + i) >> 63, unused bits 0 (%u/300 negative)",
           negs);
}

// =====================================================================================================================
// pack_probe (P3b)
// =====================================================================================================================
void test_pack_probe() {
    std::printf("\n-- pack_probe: LSB-first two's complement int8/int4/int2 (P3b) --\n");
    {
        // Spec §1.2 silicon-verified examples.
        const uint8_t b4[2] = {0x0D, 0x70};
        const uint8_t b2[2] = {0xDF, 0x80};
        const bool ok4 = ref_decode(b4, 0, 4) == -3 && ref_decode(b4, 1, 4) == 0 && ref_decode(b4, 2, 4) == 0 &&
                         ref_decode(b4, 3, 4) == 7;
        const bool ok2 = ref_decode(b2, 0, 2) == -1 && ref_decode(b2, 1, 2) == -1 && ref_decode(b2, 2, 2) == 1 &&
                         ref_decode(b2, 3, 2) == -1 && ref_decode(b2, 4, 2) == 0 && ref_decode(b2, 7, 2) == -2;
        report(ok4 && ok2, "CPU oracle reproduces spec §1.2 examples (0x0D,0x70 -> -3,0,0,7; 0xDF,0x80 -> -1,-1,1,-1,..,-2)");
    }
    const uint32_t N = 200, K = 384;  // ragged N (1.56 NAX tiles), K = 3 x 128 = 6 x 64 chunks
    for (uint32_t bits : {8u, 4u, 2u}) {
        for (uint32_t G : {64u, 128u}) {
            // All 256 byte patterns cycled through the matrix + random rows.
            HostW w;
            w.n = N;
            w.k = K;
            w.bits = bits;
            w.G = G;
            w.packed.resize(size_t(N) * K * bits / 8);
            Rng r(0x51 + bits * 7 + G);
            for (size_t i = 0; i < w.packed.size(); ++i) w.packed[i] = i < 4096 ? uint8_t(i * 37u + (i >> 8)) : uint8_t(r.next());
            w.q.resize(size_t(N) * K);
            for (size_t i = 0; i < w.q.size(); ++i) w.q[i] = int8_t(ref_decode(w.packed.data(), i, bits));
            w.s.assign(size_t(N) * (K / G), f2h(1.0f));
            DevW d = upload(w);

            // (a) STRICT GEMV readback: x~ = identity rows, 8 one-hot rows per dispatch, out FP32.
            Buf xt = make_buf(uint64_t(K) * K * 4);
            for (uint32_t i = 0; i < K; ++i) xt.as<float>()[size_t(i) * K + i] = 1.0f;
            Buf yg = make_buf(uint64_t(K) * N * 4);
            RUN_OK("pack_probe gemv", {
                for (uint32_t k0 = 0; k0 < K; k0 += 8) {
                    DqGemvArgs g;
                    g.w = d.w;
                    g.xt = xt.at(uint64_t(k0) * K * 4, uint64_t(8) * K * 4);
                    g.y = yg.at(uint64_t(k0) * N * 4, uint64_t(8) * N * 4);
                    g.rows = 8;
                    g.split_k = 1;
                    g.out_f32 = true;
                    const Status st = DK().gemv(s, g);
                    if (!st.ok()) return st;
                }
                return Status::Ok();
            });
            size_t bad_g = 0, sw = 0, ob = 0, sm = 0, tot = 0;
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t n = 0; n < N; ++n) {
                    const float v = yg.as<float>()[size_t(k) * N + n];
                    const size_t idx = size_t(n) * K + k;
                    bad_g += v != float(ref_decode(w.packed.data(), idx, bits)) ? 1 : 0;
                    sw += v != float(bug_swapped(w.packed.data(), idx, bits)) ? 1 : 0;
                    ob += v != float(bug_offset(w.packed.data(), idx, bits)) ? 1 : 0;
                    sm += v != float(bug_signmag(w.packed.data(), idx, bits)) ? 1 : 0;
                    ++tot;
                }
            }
            report(bad_g == 0, "%s G=%u STRICT gemv one-hot readback == INT64 oracle (%zu / %zu mismatches)", bits_name(bits),
                   G, bad_g, tot);
            const bool det = (bits == 8 || sw > tot / 4) && ob > tot / 4 && sm > tot / 8;
            report(det, "%s G=%u injected bugs detected: swapped %zu, offset-binary %zu, sign-magnitude %zu of %zu",
                   bits_name(bits), G, sw, ob, sm, tot);

            // (b) NAX readback: A = identity (BF16, device-direct), y[m, n] = q[n, m] — exercises the K-offset slicing
            // (tilek = G) of the sub-byte device tensor and the ragged N tile.
            if (!DK().has_kernel(dq_nax_kernel(bits))) {
                note("%s NAX kernel unavailable in this metallib (metal4.1 TU not built) — NAX readback skipped",
                     bits_name(bits));
                continue;
            }
            Buf a = make_buf(uint64_t(K) * K * 2);
            for (uint32_t i = 0; i < K; ++i) a.as<uint16_t>()[size_t(i) * K + i] = 0x3F80;  // 1.0
            Buf yn = make_buf(uint64_t(K) * N * 4);
            RUN_OK("pack_probe nax", {
                DqGemmNaxArgs g;
                g.w = d.w;
                g.x = a.view();
                g.y = yn.view();
                g.rows = K;
                g.amode = DqAMode::Bf16;
                g.out_f32 = true;
                return DK().gemm_nax(s, g);
            });
            size_t bad_n = 0;
            for (uint32_t m = 0; m < K; ++m)
                for (uint32_t n = 0; n < N; ++n)
                    bad_n += yn.as<float>()[size_t(m) * N + n] != float(w.q[size_t(n) * K + m]) ? 1 : 0;
            report(bad_n == 0, "%s G=%u NAX identity readback (tilek=G K-slices, ragged N=%u) exact (%zu mismatches)",
                   bits_name(bits), G, N, bad_n);
        }
    }
}

// =====================================================================================================================
// wht (P3d)
// =====================================================================================================================
void test_wht() {
    std::printf("\n-- wht: dyn_dq_wht{128,256}_rows 0-ULP vs CPU butterfly (P3d) --\n");
    for (uint32_t b : {128u, 256u}) {
        for (uint32_t K : {128u, 256u, 2048u, 10240u}) {
            if (K % b) continue;
            const uint32_t R = 13;
            const std::vector<float> xf = rand_vec(size_t(R) * K, 0x77 + K + b, 3.0);
            const std::vector<uint16_t> xb = to_bf(xf);
            const std::vector<float> xr = from_bf(xb);
            Buf dxb = upload_vec(xb);
            Buf dxf = upload_vec(xf);
            for (uint32_t mode : {0u, 1u, 2u}) {
                HostSigns hs = make_signs(mode, K, 0x1234567890ABCDEFull + K);
                if (mode == 1) {  // force the word-boundary positions
                    hs.bits[0] |= 1u << 31;
                    if (K > 63) {
                        hs.bits[1] |= 1u;
                        hs.bits[1] |= 1u << 31;
                    }
                }
                Buf dbits = mode == 1 ? upload_vec(hs.bits) : make_buf(16);
                Buf yt = make_buf(uint64_t(R) * K * 4);
                Buf yt_f = make_buf(uint64_t(R) * K * 4);
                Buf yb = make_buf(uint64_t(R) * K * 2);
                RUN_OK("wht", {
                    DqWhtArgs a;
                    a.signs = dev_signs(hs, &dbits);
                    a.rows = R;
                    a.cols = K;
                    a.block = b;
                    a.x = dxb.view();
                    a.xt = yt.view();
                    Status st = DK().wht_rows(s, a);
                    if (!st.ok()) return st;
                    a.out_bf16 = true;
                    a.xt = yb.view();
                    st = DK().wht_rows(s, a);
                    if (!st.ok()) return st;
                    a.out_bf16 = false;
                    a.x_f32 = true;
                    a.x = dxf.view();
                    a.xt = yt_f.view();
                    return DK().wht_rows(s, a);
                });
                std::vector<float> ref(size_t(R) * K), ref_f(size_t(R) * K);
                for (uint32_t r = 0; r < R; ++r) {
                    cpu_rotate_row(xr.data() + size_t(r) * K, ref.data() + size_t(r) * K, K, b, hs);
                    cpu_rotate_row(xf.data() + size_t(r) * K, ref_f.data() + size_t(r) * K, K, b, hs);
                }
                size_t ulp = 0, ulp_bf = 0, ulp_f = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    ulp += fbits(yt.as<float>()[i]) != fbits(ref[i]) ? 1 : 0;
                    ulp_bf += yb.as<uint16_t>()[i] != f2bf(ref[i]) ? 1 : 0;
                    ulp_f += fbits(yt_f.as<float>()[i]) != fbits(ref_f[i]) ? 1 : 0;
                }
                report(ulp == 0 && ulp_bf == 0 && ulp_f == 0,
                       "b=%u K=%u sign_mode=%u: FP32 out %zu, BF16 out %zu, FP32 in %zu non-bitwise (of %zu)", b, K, mode,
                       ulp, ulp_bf, ulp_f, ref.size());
                if (mode == 2 && K == 2048) {
                    // seeded (mode 2) == expanded SIGN_BITS (mode 1), and a wrong seed is detected.
                    HostSigns h1 = make_signs(1, K, hs.seed);
                    HostSigns hw = make_signs(2, K, hs.seed + 1);
                    Buf b1 = upload_vec(h1.bits);
                    Buf y1 = make_buf(uint64_t(R) * K * 4), yw = make_buf(uint64_t(R) * K * 4);
                    RUN_OK("wht seeds", {
                        DqWhtArgs a;
                        a.rows = R;
                        a.cols = K;
                        a.block = b;
                        a.x = dxb.view();
                        a.signs = dev_signs(h1, &b1);
                        a.xt = y1.view();
                        Status st = DK().wht_rows(s, a);
                        if (!st.ok()) return st;
                        a.signs = dev_signs(hw, nullptr);
                        a.xt = yw.view();
                        return DK().wht_rows(s, a);
                    });
                    const bool same = std::memcmp(y1.as<void>(), yt.as<void>(), size_t(R) * K * 4) == 0;
                    size_t diff = 0;
                    for (size_t i = 0; i < ref.size(); ++i) diff += fbits(yw.as<float>()[i]) != fbits(ref[i]) ? 1 : 0;
                    report(same, "b=%u: seeded sign_mode 2 == dq_expand_sign_seed SIGN_BITS sign_mode 1 (bitwise)", b);
                    report(diff > ref.size() / 2, "b=%u: wrong seed (seed + 1) detected (%zu / %zu differ)", b, diff,
                           ref.size());
                }
                if (mode == 1 && K == 2048) {
                    // Rows-exact: each row of the 13-row pass == a 1-row pass of that row.
                    Buf y1 = make_buf(uint64_t(K) * 4);
                    bool rows_ok = true;
                    for (uint32_t t = 0; t < 8; ++t) {
                        RUN_OK("wht rows", {
                            DqWhtArgs a;
                            a.rows = 1;
                            a.cols = K;
                            a.block = b;
                            a.x = dxb.at(uint64_t(t) * K * 2, uint64_t(K) * 2);
                            a.signs = dev_signs(hs, &dbits);
                            a.xt = y1.view();
                            return DK().wht_rows(s, a);
                        });
                        rows_ok &= std::memcmp(y1.as<void>(), yt.as<float>() + size_t(t) * K, size_t(K) * 4) == 0;
                    }
                    report(rows_ok, "b=%u: R-row pass row t == 1-row pass (t = 0..7), 0-bit", b);
                    // FP64 Sylvester-matrix oracle (H[i][j] = (-1)^popcount(i & j)).
                    double worst = 0;
                    for (uint32_t r = 0; r < 2; ++r) {
                        for (uint32_t blk = 0; blk < 2; ++blk) {
                            for (uint32_t i = 0; i < b; ++i) {
                                double acc = 0, mag = 0;
                                for (uint32_t j = 0; j < b; ++j) {
                                    const uint32_t kk = blk * b + j;
                                    const double v = double(xr[size_t(r) * K + kk]) * (hs.neg(kk) ? -1.0 : 1.0);
                                    acc += (__builtin_popcount(i & j) & 1) ? -v : v;
                                    mag += std::fabs(v);
                                }
                                const double g = yt.as<float>()[size_t(r) * K + blk * b + i];
                                worst = std::max(worst, std::fabs(g - acc) / std::max(mag, 1e-30));
                            }
                        }
                    }
                    report(worst < 1e-6, "b=%u: GPU == FP64 Sylvester H_b(σ⊙x) (max |err| / Σ|x| = %.2e)", b, worst);
                }
            }
        }
        // Involution: H(H x) = b x (unnormalized) on the GPU (FP32 in -> FP32 out twice).
        {
            const uint32_t K = 2048, R = 4;
            const std::vector<float> xf = rand_vec(size_t(R) * K, 0x99 + b, 2.0);
            Buf dx = upload_vec(xf);
            Buf t1 = make_buf(uint64_t(R) * K * 4), t2 = make_buf(uint64_t(R) * K * 4);
            RUN_OK("wht involution", {
                DqWhtArgs a;
                a.rows = R;
                a.cols = K;
                a.block = b;
                a.x_f32 = true;
                a.x = dx.view();
                a.xt = t1.view();
                Status st = DK().wht_rows(s, a);
                if (!st.ok()) return st;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                a.x = t1.view();
                a.xt = t2.view();
                return DK().wht_rows(s, a);
            });
            double worst = 0;
            for (size_t i = 0; i < xf.size(); ++i)
                worst = std::max(worst, std::fabs(double(t2.as<float>()[i]) / double(b) - double(xf[i])));
            report(worst < 1e-5, "b=%u: H(H x) / b == x (max abs err %.2e)", b, worst);
        }
    }
    // FP64 CPU property: unrotate ∘ rotate == id (normalized, FP64) <= 1e-12.
    {
        const uint32_t b = 128;
        std::vector<double> x(b), y(b);
        Rng r(5);
        for (auto& v : x) v = r.sym();
        y = x;
        for (int pass = 0; pass < 2; ++pass)
            for (uint32_t h = 1; h < b; h <<= 1)
                for (uint32_t i = 0; i < b; ++i)
                    if ((i & h) == 0) {
                        const double a = y[i], c = y[i | h];
                        y[i] = a + c;
                        y[i | h] = a - c;
                    }
        double worst = 0;
        for (uint32_t i = 0; i < b; ++i) worst = std::max(worst, std::fabs(y[i] / b - x[i]));
        report(worst <= 1e-12, "FP64: (H/sqrt(b))^2 == I (max err %.2e)", worst);
    }
}

// =====================================================================================================================
// gemv (G0 + P2a + P3c)
// =====================================================================================================================
void test_gemv() {
    std::printf("\n-- gemv: dyn_dq_gemv_{i8,i4,i2} rows-exact R=1..8 + FP64 oracle (P2a, P3c) --\n");
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {2048, 8192}, {2048, 512}, {512, 2048}, {128, 16},
                            {256, 32},    {10240, 128}, {2048, 1000}, {512, 1024}};
    uint64_t seed = 1000;
    for (uint32_t bits : {8u, 4u, 2u}) {
        for (uint32_t G : {64u, 128u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n;
                ++seed;
                HostW w = make_w(N, K, bits, G, seed, /*bf=*/(seed % 5) == 0);
                DevW d = upload(w);
                const std::vector<float> xt = rand_vec(size_t(8) * K, ++seed, 8.0);
                Buf dxt = upload_vec(xt);
                const uint32_t auto_s = dq_gemv_split_k(N, K, bits);
                const uint32_t cpr = dq_gemv_chunks_per_row(K, bits);
                std::vector<uint32_t> splits = {0};
                for (uint32_t sk : {1u, 2u, 4u, 8u})
                    if (sk != auto_s && cpr % sk == 0 && (G == 128 || sk <= 2)) splits.push_back(sk);
                bool rows_ok = true;
                std::string bad_at;
                Buf part = make_buf(uint64_t(8) * 8 * N * 4);
                Buf y1 = make_buf(uint64_t(8) * N * 2);
                Buf yR = make_buf(uint64_t(8) * N * 2);
                Buf yf = make_buf(uint64_t(8) * N * 4);
                for (uint32_t sk : splits) {
                    // 1-row reference for each t.
                    for (uint32_t t = 0; t < 8; ++t) {
                        RUN_OK("gemv R=1", {
                            DqGemvArgs g;
                            g.w = d.w;
                            g.xt = dxt.at(uint64_t(t) * K * 4, uint64_t(K) * 4);
                            g.y = y1.at(uint64_t(t) * N * 2, uint64_t(N) * 2);
                            g.part = part.view();
                            g.rows = 1;
                            g.split_k = sk;
                            return DK().gemv(s, g);
                        });
                    }
                    for (uint32_t R = 2; R <= 8; ++R) {
                        std::memset(yR.as<void>(), 0xA5, size_t(8) * N * 2);
                        RUN_OK("gemv R", {
                            DqGemvArgs g;
                            g.w = d.w;
                            g.xt = dxt.view();
                            g.y = yR.view();
                            g.part = part.view();
                            g.rows = R;
                            g.split_k = sk;
                            return DK().gemv(s, g);
                        });
                        if (std::memcmp(yR.as<void>(), y1.as<void>(), size_t(R) * N * 2) != 0) {
                            rows_ok = false;
                            bad_at = "split_k=" + std::to_string(sk) + " R=" + std::to_string(R);
                        }
                    }
                }
                // FP64 oracle (R = 8, FP32 out + BF16 out).
                RUN_OK("gemv f32", {
                    DqGemvArgs g;
                    g.w = d.w;
                    g.xt = dxt.view();
                    g.y = yf.view();
                    g.part = part.view();
                    g.rows = 8;
                    g.out_f32 = true;
                    return DK().gemv(s, g);
                });
                const std::vector<uint32_t> ns = sample_rows(N);
                const std::vector<double> ref = oracle(w, xt, 8, K, ns);
                const Err ef = compare(ref, gather_rows(yf.as<float>(), 8, N, ns));
                const Err eb = compare(ref, gather_rows_bf(y1.as<uint16_t>(), 8, N, ns));
                report(rows_ok && ef.rel_l2 <= 1e-5 && eb.rel_l2 <= 2e-3 && eb.worst_ratio <= 1.0,
                       "%s G=%-3u [%5u->%6u] split auto=%u sg=%u (+%zu forced): rows-exact %s | FP32 rel_l2 %.1e | "
                       "BF16 rel_l2 %.1e max_abs %.1e%s",
                       bits_name(bits), G, K, N, auto_s, dq_gemv_sg_split(N, K, bits, auto_s), splits.size() - 1,
                       rows_ok ? "0-bit" : bad_at.c_str(), ef.rel_l2, eb.rel_l2, eb.max_abs,
                       w.bf ? " (bf16 scales)" : "");
                // Residual epilogue on one shape per (bits, G): y = rA(y0 + rA(v)), v from the FP32 run.
                if (K == 2048 && N == 2048) {
                    Buf yr = make_buf(uint64_t(8) * N * 2);
                    Rng rr(seed);
                    for (size_t i = 0; i < size_t(8) * N; ++i) yr.as<uint16_t>()[i] = f2bf(float(rr.sym()));
                    std::vector<uint16_t> y0(yr.as<uint16_t>(), yr.as<uint16_t>() + size_t(8) * N);
                    RUN_OK("gemv residual", {
                        DqGemvArgs g;
                        g.w = d.w;
                        g.xt = dxt.view();
                        g.y = yr.view();
                        g.part = part.view();
                        g.rows = 8;
                        g.residual = true;
                        return DK().gemv(s, g);
                    });
                    size_t bad = 0;
                    for (size_t i = 0; i < size_t(8) * N; ++i)
                        bad += yr.as<uint16_t>()[i] != f2bf(bf2f(y0[i]) + rA(yf.as<float>()[i])) ? 1 : 0;
                    report(bad == 0, "%s G=%u residual epilogue y = rA(y + rA(v)) exact (%zu mismatches)", bits_name(bits), G,
                           bad);
                }
            }
        }
    }
    // [2048 -> 248320] (lm_head scale, full GPU dispatch; oracle on head/tail/strided rows), i8 + i4 + i2 (G = 64).
    for (uint32_t bits : {8u, 4u, 2u}) {
        const uint32_t K = 2048, N = 248320;
        HostW w = make_w(N, K, bits, bits == 2 ? 64 : 128, 0xBEEF + bits);
        DevW d = upload(w);
        const std::vector<float> xt = rand_vec(size_t(8) * K, 0xCAFE, 8.0);
        Buf dxt = upload_vec(xt);
        Buf y1 = make_buf(uint64_t(8) * N * 2), yR = make_buf(uint64_t(8) * N * 2), yf = make_buf(uint64_t(8) * N * 4);
        Buf part = make_buf(uint64_t(8) * 8 * N * 4);
        for (uint32_t t = 0; t < 8; ++t) {
            RUN_OK("gemv lm R=1", {
                DqGemvArgs g;
                g.w = d.w;
                g.xt = dxt.at(uint64_t(t) * K * 4, uint64_t(K) * 4);
                g.y = y1.at(uint64_t(t) * N * 2, uint64_t(N) * 2);
                g.part = part.view();
                g.rows = 1;
                return DK().gemv(s, g);
            });
        }
        RUN_OK("gemv lm R=8", {
            DqGemvArgs g;
            g.w = d.w;
            g.xt = dxt.view();
            g.y = yR.view();
            g.part = part.view();
            g.rows = 8;
            Status st = DK().gemv(s, g);
            if (!st.ok()) return st;
            g.y = yf.view();
            g.out_f32 = true;
            return DK().gemv(s, g);
        });
        const bool rows_ok = std::memcmp(y1.as<void>(), yR.as<void>(), size_t(8) * N * 2) == 0;
        const std::vector<uint32_t> ns = sample_rows(N);
        const Err ef = compare(oracle(w, xt, 8, K, ns), gather_rows(yf.as<float>(), 8, N, ns));
        report(rows_ok && ef.rel_l2 <= 1e-5, "%s [2048->248320] split=%u: R=8 == 8x R=1 %s, FP32 rel_l2 %.1e (%zu rows)",
               bits_name(bits), dq_gemv_split_k(N, K, bits), rows_ok ? "0-bit" : "MISMATCH", ef.rel_l2, ns.size());
    }
}

// =====================================================================================================================
// nax (G0 FAST)
// =====================================================================================================================
void test_nax() {
    std::printf("\n-- nax: dyn_dq_gemm_nax_{i8,i4,i2} (bfloat x int{8,4b,2b} -> float) vs FP64 oracle --\n");
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {512, 2048}, {384, 200}, {2048, 520}};
    const uint32_t Ms[] = {9, 17, 64, 65, 130};
    uint64_t seed = 5000;
    for (uint32_t bits : {8u, 4u, 2u}) {
        if (!DK().has_kernel(dq_nax_kernel(bits))) {
            note("dyn_dq_gemm_nax_%s unavailable (metal4.1 TU absent) — skipped", bits_name(bits));
            continue;
        }
        for (uint32_t G : {64u, 128u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n, Mmax = 130;
                ++seed;
                HostW w = make_w(N, K, bits, G, seed, (seed % 3) == 0);
                DevW d = upload(w);
                const std::vector<float> xf = rand_vec(size_t(Mmax) * K, ++seed, 2.0);
                const std::vector<uint16_t> xb = to_bf(xf);
                const std::vector<float> xr = from_bf(xb);
                Buf dx = upload_vec(xb);
                const uint32_t sign_modes[] = {1u, 2u, 0u};
                for (uint32_t smode : sign_modes) {
                    if (smode == 0 && K == 2048 && N == 2048) continue;
                    const HostSigns hs = make_signs(smode, K, 0x5EED0000ull + seed);
                    Buf dbits = smode == 1 ? upload_vec(hs.bits) : make_buf(16);
                    std::vector<float> xt(size_t(Mmax) * K), xa(size_t(Mmax) * K);
                    for (uint32_t m = 0; m < Mmax; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
                    for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
                    const std::vector<uint32_t> ns = all_rows(N);
                    const std::vector<double> ref = oracle(w, xa, Mmax, K, ns);
                    Buf dxt = upload_vec(xt);
                    Buf dxa = upload_vec(to_bf(xt));
                    const DqAMode modes[] = {DqAMode::Fused, DqAMode::Bf16, DqAMode::F32};
                    for (DqAMode am : modes) {
                        if (smode != 1 && am != DqAMode::Fused) continue;  // device-A modes are sign-independent
                        double worst_rel = 0, worst_ratio = 0;
                        bool bounds_ok = true;
                        for (uint32_t M : Ms) {
                            Buf yf = make_buf(uint64_t(Mmax) * N * 4);
                            Buf yb = make_buf(uint64_t(Mmax) * N * 2);
                            std::memset(yb.as<void>(), 0x7B, size_t(Mmax) * N * 2);
                            RUN_OK("nax", {
                                DqGemmNaxArgs g;
                                g.w = d.w;
                                g.rows = M;
                                g.amode = am;
                                g.signs = dev_signs(hs, &dbits);
                                g.x = am == DqAMode::Fused ? dx.view() : am == DqAMode::Bf16 ? dxa.view() : dxt.view();
                                g.y = yf.view();
                                g.out_f32 = true;
                                Status st = DK().gemm_nax(s, g);
                                if (!st.ok()) return st;
                                g.y = yb.view();
                                g.out_f32 = false;
                                return DK().gemm_nax(s, g);
                            });
                            const std::vector<double> refM(ref.begin(), ref.begin() + size_t(M) * N);
                            const Err ef = compare(refM, gather_rows(yf.as<float>(), M, N, ns));
                            const Err eb = compare(refM, gather_rows_bf(yb.as<uint16_t>(), M, N, ns));
                            worst_rel = std::max({worst_rel, ef.rel_l2 * 20.0, eb.rel_l2});
                            worst_ratio = std::max(worst_ratio, eb.worst_ratio);
                            for (size_t i = size_t(M) * N; i < size_t(Mmax) * N; ++i) bounds_ok &= yb.as<uint16_t>()[i] == 0x7B7B;
                        }
                        const char* an = am == DqAMode::Fused ? "fused" : am == DqAMode::Bf16 ? "bf16x~" : "f32x~";
                        report(worst_rel <= 2e-3 && worst_ratio <= 1.0 && bounds_ok,
                               "%s G=%-3u [%4u->%4u] A=%-6s σ=%u M={9..130}: rel_l2 %.1e (FP32 x20 / BF16), max ratio %.2f, "
                               "bounds %s%s",
                               bits_name(bits), G, K, N, an, smode, worst_rel, worst_ratio, bounds_ok ? "ok" : "VIOLATED",
                               w.bf ? " (bf16 scales)" : "");
                    }
                }
            }
        }
    }
}

// =====================================================================================================================
// a8 (opt-in A8 prefill)
// =====================================================================================================================
void test_a8() {
    std::printf("\n-- a8: dyn_dq_wht128_i8s_prefill + dyn_dq_gemm_nax_a8_{i8,i4,i2} --\n");
    const uint32_t K = 2048, M = 130;
    const std::vector<float> xf = rand_vec(size_t(M) * K, 0xA8, 2.0);
    const std::vector<uint16_t> xb = to_bf(xf);
    const std::vector<float> xr = from_bf(xb);
    const HostSigns hs = make_signs(2, K, 0xA8A8A8A8ull);
    Buf dx = upload_vec(xb);
    Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4);
    RUN_OK("i8s prefill", {
        DqI8sArgs a;
        a.x = dx.view();
        a.signs = dev_signs(hs, nullptr);
        a.act.q = q.view();
        a.act.s_x = sx.view();
        a.rows = M;
        a.cols = K;
        return DK().wht_i8s_prefill(s, a);
    });
    std::vector<float> xt(size_t(M) * K);
    for (uint32_t m = 0; m < M; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
    double s_err = 0;
    int q_diff = 0;
    size_t q_ne = 0;
    bool no_m128 = true;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < K / 128; ++b) {
            float amax = 0;
            for (uint32_t i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xt[size_t(m) * K + b * 128 + i]));
            const float sref = amax / 127.0f;
            const float sg = sx.as<float>()[size_t(m) * (K / 128) + b];
            s_err = std::max(s_err, std::fabs(double(sg) - sref) / std::max(double(sref), 1e-30));
            for (uint32_t i = 0; i < 128; ++i) {
                const size_t idx = size_t(m) * K + b * 128 + i;
                const int qr = sref > 0 ? int(std::clamp(std::nearbyint(xt[idx] / sref), -127.0f, 127.0f)) : 0;
                const int qg = int(reinterpret_cast<const int8_t*>(q.as<void>())[idx]);
                q_diff = std::max(q_diff, std::abs(qg - qr));
                q_ne += qg != qr ? 1 : 0;
                no_m128 &= qg != -128;
            }
        }
    }
    report(s_err <= 1e-6 && q_diff <= 1 && no_m128,
           "wht128_i8s_prefill: s_x rel err %.1e, max |q - q_ref| = %d (%zu tie flips), -128 never produced", s_err, q_diff,
           q_ne);
    for (uint32_t bits : {8u, 4u, 2u}) {
        if (!DK().has_kernel(dq_nax_a8_kernel(bits))) {
            note("dyn_dq_gemm_nax_a8_%s unavailable (metal4.1 TU absent) — skipped", bits_name(bits));
            continue;
        }
        for (uint32_t G : {64u, 128u}) {
            for (uint32_t N : {2048u, 200u}) {
                HostW w = make_w(N, K, bits, G, 0xA80 + bits * 3 + G + N);
                DevW d = upload(w);
                Buf yf = make_buf(uint64_t(M) * N * 4);
                RUN_OK("a8 gemm", {
                    DqGemmNaxA8Args g;
                    g.w = d.w;
                    g.act.q = q.view();
                    g.act.s_x = sx.view();
                    g.y = yf.view();
                    g.rows = M;
                    g.out_f32 = true;
                    return DK().gemm_nax_a8(s, g);
                });
                // Oracle on the GPU's own quantized activations: a[m,k] = q * s_x (exact chunk sums).
                std::vector<double> ref(size_t(M) * N);
                const int8_t* qp = reinterpret_cast<const int8_t*>(q.as<void>());
                const float* sxp = sx.as<float>();
                const HostW* wp = &w;
                double* rp = ref.data();
                const uint32_t KG = K / G;
                dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
                    for (uint32_t m = 0; m < M; ++m) {
                        double acc = 0;
                        for (uint32_t g = 0; g < KG; ++g) {
                            int64_t c = 0;
                            for (uint32_t k = g * G; k < (g + 1) * G; ++k)
                                c += int64_t(wp->q[n * K + k]) * int64_t(qp[size_t(m) * K + k]);
                            acc += double(sxp[size_t(m) * (K / 128) + (g * G) / 128]) *
                                   double(wp->scale(uint32_t(n), g)) * double(c);
                        }
                        rp[size_t(m) * N + n] = acc;
                    }
                });
                const Err e = compare(ref, std::vector<float>(yf.as<float>(), yf.as<float>() + size_t(M) * N));
                // Against the unquantized (BF16-activation) oracle: lossy, loose sanity bound.
                std::vector<float> xa(xt.size());
                for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
                const Err el = compare(oracle(w, xa, M, K, all_rows(N)),
                                       std::vector<float>(yf.as<float>(), yf.as<float>() + size_t(M) * N));
                report(e.rel_l2 <= 1e-5 && el.rel_l2 <= 3e-2,
                       "a8_%s G=%-3u N=%4u M=%u: vs own-q oracle rel_l2 %.1e | vs BF16-activation oracle %.1e (lossy)",
                       bits_name(bits), G, N, M, e.rel_l2, el.rel_l2);
            }
        }
    }
}

// =====================================================================================================================
// linear (routes + rollback flags)
// =====================================================================================================================
void test_linear() {
    std::printf("\n-- linear: routed composite under default / rollback / opt-in flags --\n");
    const DqOpts saved = DK().opts();
    struct Flag {
        const char* name;
        DqOpts      o;
    };
    DqOpts def;
    DqOpts no_nax;
    no_nax.nax = false;
    DqOpts no_fused;
    no_fused.fused_wht = false;
    DqOpts no_i2;
    no_i2.i2_nax = false;
    DqOpts a8;
    a8.a8_prefill = true;
    DqOpts a8_legacy = a8;
    a8_legacy.p6q_a8_nax = false;
    const Flag flags[] = {{"default", def},
                          {"NO_P6C_DQ_NAX", no_nax},
                          {"NO_P6C_DQ_FUSED_WHT", no_fused},
                          {"NO_P6C_DQ_I2_NAX", no_i2},
                          {"P6_A8_PREFILL", a8},
                          {"A8+NO_P6Q_A8_NAX", a8_legacy}};
    const uint32_t K = 2048, N = 1024;
    for (uint32_t bits : {8u, 4u, 2u}) {
        for (uint32_t rot : {128u, 256u}) {
            HostW w = make_w(N, K, bits, bits == 2 ? 64 : 128, 0x11E + bits + rot);
            DevW d = upload(w);
            const uint32_t Mmax = 72;
            const std::vector<float> xf = rand_vec(size_t(Mmax) * K, 0x22E + bits + rot, 2.0);
            const std::vector<uint16_t> xb = to_bf(xf);
            const std::vector<float> xr = from_bf(xb);
            const HostSigns hs = make_signs(1, K, 0x3E3E + bits);
            Buf dbits = upload_vec(hs.bits);
            Buf dx = upload_vec(xb);
            std::vector<float> xt(size_t(Mmax) * K), xa(xt.size());
            for (uint32_t m = 0; m < Mmax; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, rot, hs);
            for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
            const std::vector<double> ref_t = oracle(w, xt, Mmax, K, all_rows(N));
            const std::vector<double> ref_a = oracle(w, xa, Mmax, K, all_rows(N));
            Buf ws = make_buf(DqKernels::workspace_bytes(Mmax, K, N, bits));
            // 1-row decode references (STRICT): row t alone.
            std::vector<std::vector<uint16_t>> dec(13);
            for (const Flag& f : flags) {
                DK().set_opts(f.o);
                for (uint32_t M : {1u, 5u, 8u, 13u, 64u, 72u}) {
                    const DqRoute r = DK().route(M, bits, rot);
                    Buf y = make_buf(uint64_t(Mmax) * N * 2);
                    RUN_OK("linear", {
                        DqLinearArgs a;
                        a.w = d.w;
                        a.x = dx.view();
                        a.signs = dev_signs(hs, &dbits);
                        a.rot = rot;
                        a.y = y.view();
                        a.workspace = ws.view();
                        a.rows = M;
                        return DK().linear(s, a);
                    });
                    const bool strict = r == DqRoute::StrictGemv;
                    const std::vector<double>& ref = strict ? ref_t : ref_a;
                    const Err e = compare(std::vector<double>(ref.begin(), ref.begin() + size_t(M) * N),
                                          gather_rows_bf(y.as<uint16_t>(), M, N, all_rows(N)));
                    const bool a8 = r == DqRoute::NaxA8;
                    const double tol = a8 ? 3e-2 : 2e-3;
                    // Lossy A8 (int8 activations, per-128-block amax/127): the error of each output is a sum of K
                    // quantization residuals weighted by w, i.e. it scales with the OUTPUT RMS, not with max(1, |ref|)
                    // per element. Elementwise A8 bound: max_abs <= 5 x (rel_l2 ceiling) x rms(ref) = 0.15 rms(ref)
                    // (a ~5-sigma tail of the allowed rel_l2; observed ~4.5 x 6.9e-3 ~ 0.03 rms on i8).
                    double ref_ss = 0;
                    for (size_t i = 0; i < size_t(M) * N; ++i) ref_ss += ref[i] * ref[i];
                    const double ref_rms = std::sqrt(ref_ss / double(size_t(M) * N));
                    const double a8_abs = 5.0 * tol * ref_rms;
                    const bool elem_ok = a8 ? e.max_abs <= a8_abs : e.worst_ratio <= 1.0;
                    bool parity = true;
                    if (strict) {
                        // Rows-exact chunking: every row == the 1-row decode of that row (computed once, default flags).
                        for (uint32_t t = 0; t < std::min(M, 13u); ++t) {
                            if (dec[t].empty()) {
                                Buf y1 = make_buf(uint64_t(N) * 2);
                                Buf ws1 = make_buf(DqKernels::workspace_bytes(1, K, N, bits));
                                RUN_OK("linear 1-row", {
                                    DqLinearArgs a;
                                    a.w = d.w;
                                    a.x = dx.at(uint64_t(t) * K * 2, uint64_t(K) * 2);
                                    a.signs = dev_signs(hs, &dbits);
                                    a.rot = rot;
                                    a.y = y1.view();
                                    a.workspace = ws1.view();
                                    a.rows = 1;
                                    return DK().linear(s, a);
                                });
                                dec[t].assign(y1.as<uint16_t>(), y1.as<uint16_t>() + N);
                            }
                            parity &= std::memcmp(dec[t].data(), y.as<uint16_t>() + size_t(t) * N, size_t(N) * 2) == 0;
                        }
                    }
                    const bool route_ok =
                        (M <= 8 || !f.o.nax || (bits == 2 && !f.o.i2_nax)) ? strict
                        : (f.o.a8_prefill && M >= 64 && rot == 128 && DK().has_kernel(dq_nax_a8_kernel(bits)))
                            ? r == DqRoute::NaxA8
                            : true;
                    report(e.rel_l2 <= tol && elem_ok && parity && route_ok,
                           "%s rot=%u %-20s M=%2u route=%-11s rel_l2 %.1e max_abs %.2e worst_ratio %.2f%s%.2e%s",
                           bits_name(bits), rot, f.name, M, dq_route_name(r), e.rel_l2, e.max_abs, e.worst_ratio,
                           a8 ? " | A8 bound 0.15 rms(ref) = " : " | rms(ref) ", a8 ? a8_abs : ref_rms,
                           strict ? (parity ? " | rows == 1-row decode (0-bit)" : " | ROW PARITY FAIL") : "");
                }
            }
            DK().set_opts(saved);
        }
    }
}

void test_hc_fuse() {
    std::printf("\n-- hc_fuse: fused HcWrite epilogue (GEMV R=1..8 split_k={1,4} + NAX M=72) == CPU HcWrite 0-bit --\n");
    constexpr uint32_t K = 512, N = 256, HC = 4, HCRS = HC * N;
    auto cpu_hc = [&](std::vector<uint16_t>* x, const uint16_t* y, const uint16_t* inj, uint32_t rows) {
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t st = 0; st < HC; ++st) {
                const float iv = bf2f(inj[size_t(r) * HC + st]);
                for (uint32_t n = 0; n < N; ++n) {
                    const size_t xi = size_t(r) * HCRS + size_t(st) * N + n;
                    (*x)[xi] = f2bf(bf2f((*x)[xi]) + bf2f(f2bf(bf2f(y[size_t(r) * N + n]) * iv)));
                }
            }
        }
    };
    uint64_t seed = 0x4C46555345ull;
    for (uint32_t bits : {8u, 4u, 2u}) {
        HostW w = make_w(N, K, bits, 128, ++seed);
        DevW d = upload(w);
        for (uint32_t sk : {1u, 4u}) {
            for (uint32_t R : {1u, 3u, 8u, 9u, 12u, 15u, 16u}) {
                const std::vector<float> xt = rand_vec(size_t(R) * K, ++seed, 2.0);
                std::vector<uint16_t> x0_bf(size_t(R) * HCRS), inj_bf(size_t(R) * HC);
                Rng rr(++seed);
                for (auto& v : x0_bf) v = f2bf(float(rr.sym()));
                for (auto& v : inj_bf) v = f2bf(float(rr.uni() * 2.0));
                Buf dxt = upload_vec(xt);
                Buf y_ref = make_buf(uint64_t(R) * N * 2);
                Buf y_fus = make_buf(uint64_t(R) * N * 2);
                Buf part = make_buf(uint64_t(sk) * R * N * 4);
                Buf hx = upload_vec(x0_bf);
                Buf hinj = upload_vec(inj_bf);
                RUN_OK("hc_fuse ref gemv", {
                    DqGemvArgs g;
                    g.w = d.w; g.xt = dxt.view(); g.y = y_ref.view(); g.part = part.view();
                    g.rows = R; g.split_k = sk;
                    return DK().gemv(s, g);
                });
                RUN_OK("hc_fuse gemv", {
                    DqGemvArgs g;
                    g.w = d.w; g.xt = dxt.view(); g.y = y_fus.view(); g.part = part.view();
                    g.hc_x = hx.view(); g.hc_inj = hinj.view();
                    g.rows = R; g.split_k = sk;
                    g.hc_fuse = true; g.hc_count = HC; g.hc_row_stride = HCRS; g.inj_stride = HC;
                    return DK().gemv(s, g);
                });
                std::vector<uint16_t> x_ref = x0_bf;
                cpu_hc(&x_ref, y_ref.as<uint16_t>(), inj_bf.data(), R);
                const bool same_y = std::memcmp(y_ref.as<void>(), y_fus.as<void>(), size_t(R) * N * 2) == 0;
                const bool same_x = std::memcmp(x_ref.data(), hx.as<void>(), size_t(R) * HCRS * 2) == 0;
                bool rows_x = true;
                if (R >= 9u) {  // rows-exact: row t of the R-row fused dispatch == the 1-row fused dispatch of row t
                    for (uint32_t t = 0; t < R; ++t) {
                        const std::vector<float> xt1(xt.data() + size_t(t) * K, xt.data() + size_t(t + 1) * K);
                        const std::vector<uint16_t> x1(x0_bf.data() + size_t(t) * HCRS, x0_bf.data() + size_t(t + 1) * HCRS);
                        const std::vector<uint16_t> inj1(inj_bf.data() + size_t(t) * HC, inj_bf.data() + size_t(t + 1) * HC);
                        Buf dxt1 = upload_vec(xt1);
                        Buf hx1 = upload_vec(x1);
                        Buf hinj1 = upload_vec(inj1);
                        Buf y1 = make_buf(uint64_t(N) * 2);
                        Buf part1 = make_buf(uint64_t(sk) * N * 4);
                        RUN_OK("hc_fuse 1-row gemv", {
                            DqGemvArgs g;
                            g.w = d.w; g.xt = dxt1.view(); g.y = y1.view(); g.part = part1.view();
                            g.hc_x = hx1.view(); g.hc_inj = hinj1.view();
                            g.rows = 1; g.split_k = sk;
                            g.hc_fuse = true; g.hc_count = HC; g.hc_row_stride = HCRS; g.inj_stride = HC;
                            return DK().gemv(s, g);
                        });
                        rows_x &= std::memcmp(y1.as<void>(), y_fus.as<uint16_t>() + size_t(t) * N, size_t(N) * 2) == 0;
                        rows_x &= std::memcmp(hx1.as<void>(), hx.as<uint16_t>() + size_t(t) * HCRS, size_t(HCRS) * 2) == 0;
                    }
                }
                report(same_y && same_x && rows_x, "%s gemv hc_fuse split=%u R=%u: y==ref %d, X==cpu_hc %d (0-bit)%s",
                       bits_name(bits), sk, R, int(same_y), int(same_x),
                       R >= 9u ? (rows_x ? " | rows == 1-row fused (0-bit)" : " | ROW PARITY FAIL") : "");
            }
        }
        // NAX GEMM hc_fuse at M = 72 (interior + ragged edge tile).
        if (bits != 2u || DK().has_kernel(DqKernel::NaxI2)) {
            constexpr uint32_t M = 72;
            const std::vector<uint16_t> xb = to_bf(rand_vec(size_t(M) * K, ++seed, 2.0));
            std::vector<uint16_t> x0_bf(size_t(M) * HCRS), inj_bf(size_t(M) * HC);
            Rng rr(++seed);
            for (auto& v : x0_bf) v = f2bf(float(rr.sym()));
            for (auto& v : inj_bf) v = f2bf(float(rr.uni() * 2.0));
            Buf dxb = upload_vec(xb);
            Buf y_ref = make_buf(uint64_t(M) * N * 2);
            Buf y_fus = make_buf(uint64_t(M) * N * 2);
            Buf hx = upload_vec(x0_bf);
            Buf hinj = upload_vec(inj_bf);
            RUN_OK("hc_fuse ref nax", {
                DqGemmNaxArgs g;
                g.w = d.w; g.x = dxb.view(); g.y = y_ref.view();
                g.rows = M; g.amode = DqAMode::Bf16;
                return DK().gemm_nax(s, g);
            });
            RUN_OK("hc_fuse nax", {
                DqGemmNaxArgs g;
                g.w = d.w; g.x = dxb.view(); g.y = y_fus.view();
                g.hc_x = hx.view(); g.hc_inj = hinj.view();
                g.rows = M; g.amode = DqAMode::Bf16;
                g.hc_fuse = true; g.hc_count = HC; g.hc_row_stride = HCRS; g.inj_stride = HC;
                return DK().gemm_nax(s, g);
            });
            std::vector<uint16_t> x_ref = x0_bf;
            cpu_hc(&x_ref, y_ref.as<uint16_t>(), inj_bf.data(), M);
            const bool same_y = std::memcmp(y_ref.as<void>(), y_fus.as<void>(), size_t(M) * N * 2) == 0;
            const bool same_x = std::memcmp(x_ref.data(), hx.as<void>(), size_t(M) * HCRS * 2) == 0;
            report(same_y && same_x, "%s nax M=%u hc_fuse: y==ref %d, X==cpu_hc %d (0-bit)",
                   bits_name(bits), M, int(same_y), int(same_x));
        }
    }
}

// =====================================================================================================================
// gather
// =====================================================================================================================
void test_gather() {
    std::printf("\n-- gather: dyn_dq_row_i4_gather rA(q * f16(s_r)) --\n");
    const uint32_t rows = 1000, dim = 128, T = 9, heads = 3;
    for (bool bf : {false, true}) {
        HostW w = make_w(rows, dim, 4, 128, 0x6A + (bf ? 1 : 0), bf);
        std::vector<uint16_t> sr(rows);
        Rng r(0x6B);
        for (auto& v : sr) v = bf ? f2bf(float(r.uni() * 4.0 + 1e-3)) : f2h(float(r.uni() * 4.0 + 1e-3));
        // Edge scales: fp16 subnormal 2^-24 (exact via the integer decoder) / smallest normal bf16 2^-126 (products
        // stay normal FP32, so no denormal-flush ambiguity).
        sr[3] = bf ? uint16_t(0x0080) : uint16_t(0x0001);
        std::vector<int32_t> ids(size_t(T) * heads);
        for (auto& v : ids) v = int32_t(r.next() % rows);
        ids[0] = 3;
        ids[1] = -1;
        ids[2] = int32_t(rows);  // invalid -> zeros
        ids[5] = int32_t(rows - 1);
        Buf dt = upload_vec(w.packed), ds = upload_vec(sr), di = upload_vec(ids);
        const uint32_t copies = 2, ostride = copies * heads * dim;
        Buf out = make_buf(uint64_t(T) * ostride * 2);
        RUN_OK("gather", {
            DqRowGatherArgs a;
            a.table = dt.view();
            a.scales = ds.view();
            a.ids = di.view();
            a.out = out.view();
            a.tokens = T;
            a.dim = dim;
            a.table_rows = rows;
            a.heads = heads;
            a.copies = copies;
            a.scale_bf16 = bf;
            return DK().row_i4_gather(s, a);
        });
        size_t bad = 0;
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t c = 0; c < copies; ++c)
                for (uint32_t h = 0; h < heads; ++h) {
                    const int32_t id = ids[size_t(t) * heads + h];
                    const bool valid = id >= 0 && uint32_t(id) < rows;
                    for (uint32_t k = 0; k < dim; ++k) {
                        const uint16_t want =
                            valid ? f2bf(float(w.q[size_t(id) * dim + k]) * scale_f(sr[size_t(id)], bf)) : uint16_t(0);
                        bad += out.as<uint16_t>()[size_t(t) * ostride + c * heads * dim + h * dim + k] != want ? 1 : 0;
                    }
                }
        report(bad == 0, "row_i4_gather (%s scales, %u heads, %u copies, invalid ids -> 0): %zu mismatches",
               bf ? "bf16" : "fp16", heads, copies, bad);
    }
}

// =====================================================================================================================
// bench (informational)
// =====================================================================================================================
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

template <typename F> double time_frame(F&& enc, uint32_t iters, bool* ok) {
    const Status st = run_frame(enc);
    if (!st.ok()) {
        report(false, "bench: %s", st.message.c_str());
        *ok = false;
        return 0;
    }
    return g_gpu->stream->last_gpu_duration_us() / double(iters);
}

void test_bench() {
    std::printf("\n-- bench: dyn_dq_gemv_i4 / dyn_dq_gemm_nax_i4 (informational; log macmon alongside, AGENTS.md §6) --\n");
    bool ok = true;
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 8192}, {2048, 2048}};
    for (uint32_t bits : {4u, 8u}) {
        const Shape shapes_i4[] = {{2048, 8192}, {2048, 2048}};
        const Shape shapes_i8[] = {{2048, 8192}, {4096, 2048}, {512, 2048}, {2048, 248320}};
        const Shape* sh_ptr = (bits == 4u) ? shapes_i4 : shapes_i8;
        const size_t sh_cnt = (bits == 4u) ? 2u : 4u;
        for (size_t si = 0; si < sh_cnt; ++si) {
            const Shape& sh = sh_ptr[si];
            const uint32_t K = sh.k, N = sh.n, G = 128;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            const uint64_t per = align_up(wb, 16384) + align_up(sb, 16384);
            const uint32_t copies = uint32_t(std::max<uint64_t>(N > 65536u ? 2u : 1u, (1024ull << 20) / per));  // > SLC => DRAM-bound
            Buf big = make_buf(per * copies);
            std::memset(big.as<void>(), 0x5A, size_t(per * copies));
            for (uint32_t c = 0; c < copies; ++c) {
                uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * per + align_up(wb, 16384));
                for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = 0x2C00;  // fp16 0.0625
            }
            auto weight = [&](uint32_t c) {
                DqWeight w;
                w.q = big.at(c * per, wb);
                w.scales = big.at(c * per + align_up(wb, 16384), sb);
                w.n = N;
                w.k = K;
                w.bits = bits;
                w.group_size = G;
                return w;
            };
            Buf xt = upload_vec(rand_vec(size_t(8) * K, 1, 4.0));
            Buf y = make_buf(uint64_t(8) * N * 2);
            Buf part = make_buf(uint64_t(8) * 8 * N * 4);
            const uint32_t S = dq_gemv_split_k(N, K, bits);
            const std::vector<uint32_t> rs = (N > 65536u) ? std::vector<uint32_t>{1u, 4u}
                                                          : std::vector<uint32_t>{1u, 4u, 8u};
            for (uint32_t R : rs) {
                double us[4] = {0, 0, 0, 0};  // hot serial, hot pipelined, cold serial, cold pipelined
                for (int v = 0; v < 4; ++v) {
                    const bool cold = v >= 2, serial = (v % 2) == 0;
                    const uint32_t base_it = (N > 65536u) ? 20u : 200u;
                    const uint32_t iters = cold ? std::min<uint32_t>(copies, base_it) : base_it;
                    auto enc = [&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < iters; ++i) {
                            DqGemvArgs g;
                            g.w = weight(cold ? i % copies : 0);
                            g.xt = xt.view();
                            g.y = y.view();
                            g.part = part.view();
                            g.rows = R;
                            const Status st = DK().gemv(s, g);
                            if (!st.ok()) return st;
                            if (serial || S > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    };
                    time_frame(enc, iters, &ok);  // warm-up
                    us[v] = time_frame(enc, iters, &ok);
                }
                const double bytes = double(wb + sb);
                std::printf("  [BENCH] dyn_dq_gemv_i%u [%u->%u] R=%u split=%u sg=%u: hot %.2f us (%.0f GB/s) | hot-pipelined "
                            "%.2f us (%.0f GB/s) | cold %.2f us (%.0f GB/s) | cold-pipelined %.2f us (%.0f GB/s)\n",
                            bits, K, N, R, S, dq_gemv_sg_split(N, K, bits, S), us[0], bytes / us[0] / 1e3, us[1],
                            bytes / us[1] / 1e3, us[2], bytes / us[2] / 1e3, us[3], bytes / us[3] / 1e3);
            }
        }
    }
    // NAX prefill M = 2048 (INT4 and INT8): device-A GEMM only vs fused WHT-128 vs standalone pre-pass (+ A8 route).
    for (uint32_t bits : {4u, 8u}) {
    for (const Shape& sh : shapes) {
        const uint32_t K = sh.k, N = sh.n, M = 2048;
        HostW hw = make_w(N, K, bits, 128, 77);
        DevW d = upload(hw);
        Buf x = upload_vec(to_bf(rand_vec(size_t(M) * K, 2, 2.0)));
        Buf xtb = make_buf(uint64_t(M) * K * 2);
        Buf y = make_buf(uint64_t(M) * N * 2);
        Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4);
        HostSigns hs = make_signs(1, K, 9);
        Buf dbits = upload_vec(hs.bits);
        const uint32_t iters = 20;
        auto gemm = [&](MetalCommandStream& s, DqAMode am) {
            DqGemmNaxArgs g;
            g.w = d.w;
            g.rows = M;
            g.amode = am;
            g.x = am == DqAMode::Fused ? x.view() : xtb.view();
            g.signs = dev_signs(hs, &dbits);
            g.y = y.view();
            return DK().gemm_nax(s, g);
        };
        auto rot = [&](MetalCommandStream& s) {
            DqWhtArgs a;
            a.x = x.view();
            a.xt = xtb.view();
            a.rows = M;
            a.cols = K;
            a.signs = dev_signs(hs, &dbits);
            a.out_bf16 = true;
            return DK().wht_rows(s, a);
        };
        auto loop = [&](int variant) {
            return [&, variant](MetalCommandStream& s) -> Status {
                for (uint32_t i = 0; i < iters; ++i) {
                    Status st;
                    if (variant == 0) {
                        st = gemm(s, DqAMode::Bf16);
                    } else if (variant == 1) {
                        st = gemm(s, DqAMode::Fused);
                    } else if (variant == 2) {
                        st = rot(s);
                        if (st.ok()) {
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                            st = gemm(s, DqAMode::Bf16);
                        }
                    } else if (variant == 3) {
                        st = rot(s);
                    } else {
                        DqI8sArgs ia;
                        ia.x = x.view();
                        ia.signs = dev_signs(hs, &dbits);
                        ia.act.q = q.view();
                        ia.act.s_x = sx.view();
                        ia.rows = M;
                        ia.cols = K;
                        st = DK().wht_i8s_prefill(s, ia);
                        if (st.ok()) {
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                            DqGemmNaxA8Args g;
                            g.w = d.w;
                            g.act = ia.act;
                            g.y = y.view();
                            g.rows = M;
                            st = DK().gemm_nax_a8(s, g);
                        }
                    }
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
        };
        double us[5];
        for (int v = 0; v < 5; ++v) {
            time_frame(loop(v), iters, &ok);
            us[v] = time_frame(loop(v), iters, &ok);
        }
        const double flop = 2.0 * M * N * K;
        std::printf("  [BENCH] dyn_dq_gemm_nax_i%u [%u->%u] M=%u: GEMM(bf16 x~ device-A) %.1f us (%.1f TFLOPS) | fused WHT "
                    "%.1f us (+%.1f%%) | pre-pass rot %.1f + GEMM = %.1f us (+%.1f%%) | A8 (i8s + a8_i%u) %.1f us (%.2fx)\n",
                    bits, K, N, M, us[0], flop / us[0] / 1e6, us[1], 100.0 * (us[1] / us[0] - 1.0), us[3], us[2],
                    100.0 * (us[2] / us[0] - 1.0), bits, us[4], us[2] / us[4]);
        std::printf("  [BENCH]   spec §1.3.3 gate: fused overhead must be <= 15%% and not worse than the pre-pass "
                    "(fused %.1f%% vs pre-pass %.1f%%) => %s\n",
                    100.0 * (us[1] / us[0] - 1.0), 100.0 * (us[2] / us[0] - 1.0),
                    (us[1] <= 1.15 * us[0] && us[1] <= us[2]) ? "fused OK" : "fused LOSES (consider default pre-pass)");
    }
    }
    report(ok, "bench dispatches completed (timings are informational)");
}

// =====================================================================================================================
// nax_tiles (P6F): BM=16 small-M tile (dyn_dq_gemm_nax_bm16_{i8,i4})
// =====================================================================================================================
void test_nax_tiles() {
    std::printf("\n-- nax_tiles: dyn_dq_gemm_nax_bm16_{i8,i4} vs FP64 oracle, gating, routing --\n");
    const DqOpts saved = DK().opts();
    const DqOpts def;  // p6f_dq_nax_bm16 = true, strict_rows_exact = true
    DqOpts off_bm16 = def;
    off_bm16.p6f_dq_nax_bm16 = false;
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {512, 2048}, {384, 200}, {2048, 520}};
    uint64_t seed = 9000;
    for (uint32_t bits : {8u, 4u}) {
        if (!DK().has_kernel(dq_nax_bm16_kernel(bits))) {
            report(false, "dyn_dq_gemm_nax_bm16_%s missing from the metallib", bits_name(bits));
            continue;
        }
        for (uint32_t G : {64u, 128u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n, Mmax = 65;
                ++seed;
                HostW w = make_w(N, K, bits, G, seed, (seed % 3) == 0);
                DevW d = upload(w);
                const std::vector<float> xf = rand_vec(size_t(Mmax) * K, ++seed, 2.0);
                const std::vector<uint16_t> xb = to_bf(xf);
                const std::vector<float> xr = from_bf(xb);
                Buf dx = upload_vec(xb);
                const HostSigns hs = make_signs(1, K, 0x7F000000ull + seed);
                Buf dbits = upload_vec(hs.bits);
                std::vector<float> xt(size_t(Mmax) * K), xa(size_t(Mmax) * K);
                for (uint32_t m = 0; m < Mmax; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
                for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
                const std::vector<uint32_t> ns = all_rows(N);
                const std::vector<double> ref = oracle(w, xa, Mmax, K, ns);
                Buf dxa = upload_vec(to_bf(xt));
                struct Case {
                    uint32_t    M;
                    const DqOpts* o;
                    const char* tag;
                };
                std::vector<Case> cases;
                for (uint32_t M = 1; M <= 17; ++M) cases.push_back({M, &def, "default"});
                for (uint32_t M : {63u, 64u, 65u}) cases.push_back({M, &def, "default"});
                for (uint32_t M : {5u, 8u, 16u}) cases.push_back({M, &off_bm16, "NO_BM16"});
                for (DqAMode am : {DqAMode::Bf16, DqAMode::Fused, DqAMode::F32}) {
                    double worst_rel = 0, worst_ratio = 0;
                    bool bounds_ok = true, tile_ok = true;
                    uint32_t n_bm16 = 0;
                    Buf dxt = upload_vec(xt);
                    for (const Case& c : cases) {
                        DK().set_opts(*c.o);
                        const DqKernels::NaxTile t = DK().nax_tile(c.M, bits);
                        const bool want_bm16 = c.o->p6f_dq_nax_bm16 && c.M <= kDqNaxBm16MaxRows;
                        tile_ok &= t == (want_bm16 ? DqKernels::NaxTile::Bm16 : DqKernels::NaxTile::T64x64);
                        n_bm16 += t == DqKernels::NaxTile::Bm16;
                        Buf yf = make_buf(uint64_t(Mmax) * N * 4);
                        Buf yb = make_buf(uint64_t(Mmax) * N * 2);
                        std::memset(yb.as<void>(), 0x7B, size_t(Mmax) * N * 2);
                        RUN_OK("nax_tiles", {
                            DqGemmNaxArgs g;
                            g.w = d.w;
                            g.rows = c.M;
                            g.amode = am;
                            g.signs = dev_signs(hs, &dbits);
                            g.x = am == DqAMode::Fused ? dx.view() : am == DqAMode::Bf16 ? dxa.view() : dxt.view();
                            g.y = yf.view();
                            g.out_f32 = true;
                            Status st = DK().gemm_nax(s, g);
                            if (!st.ok()) return st;
                            g.y = yb.view();
                            g.out_f32 = false;
                            return DK().gemm_nax(s, g);
                        });
                        const std::vector<double> refM(ref.begin(), ref.begin() + size_t(c.M) * N);
                        const Err ef = compare(refM, gather_rows(yf.as<float>(), c.M, N, ns));
                        const Err eb = compare(refM, gather_rows_bf(yb.as<uint16_t>(), c.M, N, ns));
                        worst_rel = std::max({worst_rel, ef.rel_l2 * 20.0, eb.rel_l2});
                        worst_ratio = std::max(worst_ratio, eb.worst_ratio);
                        for (size_t i = size_t(c.M) * N; i < size_t(Mmax) * N; ++i) bounds_ok &= yb.as<uint16_t>()[i] == 0x7B7B;
                    }
                    DK().set_opts(saved);
                    const char* an = am == DqAMode::Fused ? "fused" : am == DqAMode::Bf16 ? "bf16x~" : "f32x~";
                    report(worst_rel <= 2e-3 && worst_ratio <= 1.0 && bounds_ok && tile_ok && n_bm16 > 0,
                           "%s G=%-3u [%4u->%4u] A=%-6s M={1..17,63..65}: rel_l2 %.1e, max ratio %.2f, bounds %s, tile "
                           "gating %s (%u bm16 runs)%s",
                           bits_name(bits), G, K, N, an, worst_rel, worst_ratio, bounds_ok ? "ok" : "VIOLATED",
                           tile_ok ? "ok" : "WRONG", n_bm16, w.bf ? " (bf16 scales)" : "");
                }
            }
        }
    }
    // Routing: strict_rows_exact keeps R <= 8 on the rows-exact GEMV; BM=16 NAX only after the G0 waiver.
    {
        bool ok = true;
        for (uint32_t bits : {8u, 4u, 2u}) {
            for (uint32_t N : {2048u, 8192u}) {
                for (uint32_t R = 1; R <= 16; ++R) {
                    DqOpts o = def;
                    DK().set_opts(o);  // default: strict_rows_exact
                    ok &= (DK().route(R, bits, 128, N) == DqRoute::StrictGemv) == (R <= 8);
                    o.strict_rows_exact = false;
                    o.p6r_bm16_opt = false;  // the pre-P6R G0-waiver routes (== the DYNAMO_NO_P6R_BM16_OPT rollback)
                    DK().set_opts(o);
                    const bool nax_exp = R >= 9 || (bits != 2 && R >= dq_nax_bm16_min_rows(bits, N));
                    ok &= (DK().route(R, bits, 128, N) == DqRoute::StrictGemv) == !nax_exp;
                    o.p6f_dq_nax_bm16 = false;  // rollback flag: back to rows-exact below 9
                    DK().set_opts(o);
                    ok &= (DK().route(R, bits, 128, N) == DqRoute::StrictGemv) == (R <= 8);
                    o.p6f_dq_nax_bm16 = true;
                    o.nax = false;
                    DK().set_opts(o);
                    ok &= DK().route(R, bits, 128, N) == DqRoute::StrictGemv;
                }
            }
        }
        DK().set_opts(saved);
        report(ok, "route(): strict_rows_exact => R <= 8 STRICT GEMV; !strict_rows_exact => BM16 NAX from "
                   "dq_nax_bm16_min_rows (i4 R>=%u; i8 R>=%u wide-N / R>=%u narrow-N), i2 stays strict; NO_BM16 / NO_NAX "
                   "roll back",
               dq_nax_bm16_min_rows(4, 2048), dq_nax_bm16_min_rows(8, 8192), dq_nax_bm16_min_rows(8, 2048));
    }
    // linear() under the G0 waiver: rows 5..16 through the BM=16 tile vs the oracle on rA(x~).
    {
        const uint32_t K = 2048, N = 1024, Mmax = 16;
        for (uint32_t bits : {8u, 4u}) {
            HostW w = make_w(N, K, bits, 128, 0x6F + bits);
            DevW d = upload(w);
            const std::vector<uint16_t> xb = to_bf(rand_vec(size_t(Mmax) * K, 0x7F + bits, 2.0));
            const std::vector<float> xr = from_bf(xb);
            const HostSigns hs = make_signs(1, K, 0x8F + bits);
            Buf dbits = upload_vec(hs.bits);
            Buf dx = upload_vec(xb);
            std::vector<float> xt(size_t(Mmax) * K), xa(xt.size());
            for (uint32_t m = 0; m < Mmax; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
            for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
            const std::vector<double> ref = oracle(w, xa, Mmax, K, all_rows(N));
            Buf ws = make_buf(DqKernels::workspace_bytes(Mmax, K, N, bits));
            DqOpts o = def;
            o.strict_rows_exact = false;
            o.p6r_bm16_opt = false;  // pre-P6R G0-waiver routes (P6R plan: p6r_bm16 test)
            DK().set_opts(o);
            double worst = 0, ratio = 0;
            bool routes_ok = true;
            const uint32_t m_lo = dq_nax_bm16_min_rows(bits, N);
            for (uint32_t M = m_lo; M <= 16; ++M) {
                routes_ok &= DK().route(M, bits, 128, N) == DqRoute::NaxFused;
                Buf y = make_buf(uint64_t(Mmax) * N * 2);
                RUN_OK("linear !strict_rows_exact", {
                    DqLinearArgs a;
                    a.w = d.w;
                    a.x = dx.view();
                    a.signs = dev_signs(hs, &dbits);
                    a.y = y.view();
                    a.workspace = ws.view();
                    a.rows = M;
                    return DK().linear(s, a);
                });
                const Err e = compare(std::vector<double>(ref.begin(), ref.begin() + size_t(M) * N),
                                      gather_rows_bf(y.as<uint16_t>(), M, N, all_rows(N)));
                worst = std::max(worst, e.rel_l2);
                ratio = std::max(ratio, e.worst_ratio);
            }
            DK().set_opts(saved);
            report(worst <= 2e-3 && ratio <= 1.0 && routes_ok, "%s linear() !strict_rows_exact M=%u..16 (fused BM16): rel_l2 %.1e, "
                   "max ratio %.2f, route nax_fused %s",
                   bits_name(bits), m_lo, worst, ratio, routes_ok ? "ok" : "WRONG");
        }
    }
}

// Within-process paired ABBA over `nv` variants: each cycle runs v0..vN-1 then vN-1..v0 and averages the two; cycle 0 is
// dropped (AGENTS.md §6). Returns per-variant median / min / max of the per-cycle means.
struct AbRes {
    std::vector<double> med, lo, hi;
};
template <typename F> AbRes abba(uint32_t nv, uint32_t cycles, F&& run) {
    std::vector<std::vector<double>> samples(nv);
    for (uint32_t c = 0; c < cycles; ++c) {
        std::vector<double> acc(nv, 0.0);
        for (uint32_t v = 0; v < nv; ++v) acc[v] += run(v);
        for (uint32_t v = nv; v-- > 0;) acc[v] += run(v);
        if (c > 0) {
            for (uint32_t v = 0; v < nv; ++v) samples[v].push_back(acc[v] / 2.0);
        }
    }
    AbRes r;
    for (auto& s : samples) {
        std::sort(s.begin(), s.end());
        r.med.push_back(s[s.size() / 2]);
        r.lo.push_back(s.front());
        r.hi.push_back(s.back());
    }
    return r;
}

// BM=16 vs 64 x 64 vs the rows-exact GEMV for batched decode R = 5..16 (device-A BF16 x~, the Qwen4 `dq_linear` path).
void test_bench_bm16() {
    std::printf("\n-- bench_bm16: dyn_dq_gemm_nax_bm16 vs 64x64 vs GEMV (<=8-row chunks), R = 5..16, hot + cold weights, "
                "within-process ABBA x6 (cycle 0 dropped); log macmon alongside --\n");
    bool ok = true;
    const DqOpts saved = DK().opts();
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 8192}, {2048, 2048}};
    for (uint32_t bits : {8u, 4u}) {
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = 128;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            const uint64_t per = align_up(wb, 16384) + align_up(sb, 16384);
            const uint32_t copies = uint32_t(std::max<uint64_t>(1u, (1024ull << 20) / per));
            Buf big = make_buf(per * copies);
            std::memset(big.as<void>(), 0x5A, size_t(per * copies));
            for (uint32_t c = 0; c < copies; ++c) {
                uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * per + align_up(wb, 16384));
                for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = 0x2C00;
            }
            auto weight = [&](uint32_t c) {
                DqWeight w;
                w.q = big.at(c * per, wb);
                w.scales = big.at(c * per + align_up(wb, 16384), sb);
                w.n = N;
                w.k = K;
                w.bits = bits;
                w.group_size = G;
                return w;
            };
            Buf xt = upload_vec(rand_vec(size_t(16) * K, 1, 4.0));
            Buf xb = upload_vec(to_bf(rand_vec(size_t(16) * K, 2, 2.0)));
            Buf y = make_buf(uint64_t(16) * N * 2);
            Buf part = make_buf(uint64_t(8) * 8 * N * 4);
            const uint32_t S = dq_gemv_split_k(N, K, bits);
            double us_cold[17][3] = {}, us_hot[17][3] = {};
            for (int cold = 0; cold < 2; ++cold) {
                const uint32_t iters = cold ? std::min<uint32_t>(copies, 128u) : 128u;
                for (uint32_t R = 5; R <= 16; ++R) {
                    auto run = [&](uint32_t v) -> double {
                        DqOpts o = saved;
                        o.p6f_dq_nax_bm16 = v == 2;
                        DK().set_opts(o);
                        auto enc = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < iters; ++i) {
                                const DqWeight w = weight(cold ? i % copies : 0);
                                if (v == 0) {
                                    for (uint32_t t0 = 0; t0 < R; t0 += kMaxTokensPerStep) {
                                        const uint32_t Rr = std::min(kMaxTokensPerStep, R - t0);
                                        DqGemvArgs g;
                                        g.w = w;
                                        g.xt = xt.at(uint64_t(t0) * K * 4, uint64_t(Rr) * K * 4);
                                        g.y = y.at(uint64_t(t0) * N * 2, uint64_t(Rr) * N * 2);
                                        g.part = part.view();
                                        g.rows = Rr;
                                        const Status st = DK().gemv(s, g);
                                        if (!st.ok()) return st;
                                        if (S > 1 && t0 + Rr < R) s.stage_barrier(StageBarrier::DispatchToDispatch);
                                    }
                                } else {
                                    DqGemmNaxArgs g;
                                    g.w = w;
                                    g.rows = R;
                                    g.amode = DqAMode::Bf16;
                                    g.x = xb.view();
                                    g.y = y.view();
                                    const Status st = DK().gemm_nax(s, g);
                                    if (!st.ok()) return st;
                                }
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        time_frame(enc, iters, &ok);  // warm-up (also pages the weights in)
                        return time_frame(enc, iters, &ok);
                    };
                    DK().set_opts(saved);
                    ok &= DK().nax_tile(R, bits) == (saved.p6f_dq_nax_bm16 ? DqKernels::NaxTile::Bm16
                                                                               : DqKernels::NaxTile::T64x64);
                    const AbRes r = abba(3, 6, run);
                    for (int v = 0; v < 3; ++v) (cold ? us_cold : us_hot)[R][v] = r.med[v];
                    std::printf("  [BENCH] bm16 i%u [%u->%u] R=%2u %s: GEMV %.2f us | 64x64 %.2f us | BM16 %.2f us  => BM16 "
                                "%.2fx vs 64x64, %.2fx vs GEMV (cycle spread BM16 %.2f..%.2f us)\n",
                                bits, K, N, R, cold ? "cold" : "hot ", r.med[0], r.med[1], r.med[2], r.med[1] / r.med[2],
                                r.med[0] / r.med[2], r.lo[2], r.hi[2]);
                }
            }
            DK().set_opts(saved);
            for (int cold = 0; cold < 2; ++cold) {
                double (*us)[3] = cold ? us_cold : us_hot;
                uint32_t cross = 17;  // smallest R from which BM16 beats the GEMV at every larger R
                for (uint32_t R = 16; R >= 5; --R) {
                    if (us[R][2] < us[R][0]) cross = R; else break;
                }
                uint32_t cross64 = 17;
                for (uint32_t R = 16; R >= 5; --R) {
                    if (us[R][2] < us[R][1]) cross64 = R; else break;
                }
                std::printf("  [BENCH] bm16 i%u [%u->%u] %s: crossover BM16 < GEMV from R >= %u; BM16 < 64x64 from R >= %u "
                            "(R=8: %.2f vs GEMV %.2f vs 64x64 %.2f us; R=16: %.2f vs %.2f vs %.2f us)\n",
                            bits, K, N, cold ? "cold" : "hot ", cross, cross64, us[8][2], us[8][0], us[8][1], us[16][2],
                            us[16][0], us[16][1]);
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_bm16 dispatches completed, tile selection as expected (timings are informational)");
}

// =====================================================================================================================
// argmax_fused (P6J): dyn_dq_gemm_nax_bm16_argmax_i8 + dyn_dq_argmax_blocks (DqKernels::gemm_nax_bm16_argmax) vs
// dyn_dq_gemm_nax_bm16_i8 (FP32 logits) + argmax. G0: exact top-1 id (+ bit-exact value), incl. planted lowest-id ties,
// R = 1, 6, 8, 12, 16; then V = 248320, D = 2048: exactness + paired ABBA vs dyn_dq_gemv_i8 + argmax and vs the BM=16 GEMM +
// argmax (the three variants differ only in how the [R, V] logits become token ids).
// =====================================================================================================================
void cpu_argmax_row(const float* row, uint32_t n, uint32_t* id, float* val) {  // lowest id wins ties
    uint32_t bi = 0;
    float bv = row[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (row[i] > bv) {
            bv = row[i];
            bi = i;
        }
    }
    *id = bi;
    *val = bv;
}

struct ArgmaxBufs {
    Buf logits, scratch, rid, rval, fid, fval;
    ArgmaxBufs(uint32_t N, uint32_t maxR)
        : logits(make_buf(uint64_t(maxR) * N * 4)), scratch(make_buf(dq_nax_bm16_argmax_scratch_bytes(maxR, N))),
          rid(make_buf(maxR * 4)), rval(make_buf(maxR * 4)), fid(make_buf(maxR * 4)), fval(make_buf(maxR * 4)) {}
};

// Reference (BM=16 NAX FP32 logits -> GPU argmax) and fused, both on the same operands. Reports + returns false on error.
bool argmax_run_both(const DqWeight& w, const Buf& x, DqAMode amode, uint32_t R, ArgmaxBufs& b, bool ref_too = true) {
    if (ref_too) {
        DqGemmNaxArgs g;
        g.w = w;
        g.rows = R;
        g.amode = amode;
        g.x = x.view();
        g.y = b.logits.view();
        g.out_f32 = true;
        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
            Status e = DK().gemm_nax(s, g);
            if (!e.ok()) return e;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            return DK().argmax_f32_rows(s, b.logits.view(), R, w.n, w.n, b.rid.view(), b.rval.view());
        });
        if (!st.ok()) {
            report(false, "argmax ref R=%u: %s", R, st.message.c_str());
            return false;
        }
    }
    DqGemmNaxArgmaxArgs a;
    a.w = w;
    a.x = x.view();
    a.amode = amode;
    a.rows = R;
    a.scratch = b.scratch.view();
    a.out_id = b.fid.view();
    a.out_val = b.fval.view();
    const Status st = run_frame([&](MetalCommandStream& s) -> Status { return DK().gemm_nax_bm16_argmax(s, a); });
    if (!st.ok()) {
        report(false, "argmax fused R=%u: %s", R, st.message.c_str());
        return false;
    }
    return true;
}

// Fused vs reference vs CPU argmax over the materialized logits. Returns #rows that disagree (any source / value bits).
uint32_t argmax_mismatches(const ArgmaxBufs& b, uint32_t R, uint32_t N) {
    uint32_t bad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        uint32_t cid;
        float cv;
        cpu_argmax_row(b.logits.as<float>() + size_t(r) * N, N, &cid, &cv);
        const bool ok = b.fid.as<uint32_t>()[r] == cid && b.rid.as<uint32_t>()[r] == cid &&
                        fbits(b.fval.as<float>()[r]) == fbits(cv) && fbits(b.rval.as<float>()[r]) == fbits(cv);
        if (!ok) {
            std::printf("    row %u: fused id %u val %.9g | gpu-ref id %u val %.9g | cpu id %u val %.9g\n", r,
                        b.fid.as<uint32_t>()[r], b.fval.as<float>()[r], b.rid.as<uint32_t>()[r], b.rval.as<float>()[r],
                        cid, cv);
        }
        bad += ok ? 0u : 1u;
    }
    return bad;
}

void test_argmax_fused() {
    std::printf("\n-- argmax_fused: dyn_dq_gemm_nax_bm16_argmax_i8 + dyn_dq_argmax_blocks vs dyn_dq_gemm_nax_bm16_i8 + argmax "
                "(G0: exact top-1 incl. lowest-id ties; then V = 248320, D = 2048 ABBA) --\n");
    if (!DK().has_kernel(DqKernel::NaxBm16ArgmaxI8) || !DK().has_kernel(DqKernel::ArgmaxBlocks) ||
        !DK().has_kernel(DqKernel::NaxBm16I8)) {
        report(false, "dyn_dq_gemm_nax_bm16_argmax_i8 / dyn_dq_argmax_blocks missing from the metallib");
        return;
    }
    const DqOpts saved_opts = DK().opts();
    {
        DqOpts o = saved_opts;
        o.p6f_dq_nax_bm16 = true;  // the reference gemm_nax must be the BM=16 tile
        DK().set_opts(o);
    }
    bool tile_ok = true;
    for (uint32_t R : {1u, 6u, 8u, 12u, 16u}) tile_ok &= DK().nax_tile(R, 8) == DqKernels::NaxTile::Bm16;
    report(tile_ok, "argmax_fused reference gemm_nax resolves to dyn_dq_gemm_nax_bm16_i8 for R = 1,6,8,12,16");
    const uint32_t Rs[] = {1, 6, 8, 12, 16};

    // ---------------- G0 on a ragged N (last tile 37 columns): random + planted ties ----------------
    {
        const uint32_t K = 2048, N = 8192 + 37, G = 128;
        struct Case {
            const char* name;
            int         kind;  // 0 random | 1 hot {70, 3000, 3001, N-1} | 2 hot {N-1, N-2, 3001, 3000} | 3 all-zero weights
            bool        bf;
            DqAMode     am;
        };
        const Case cases[] = {{"random", 0, false, DqAMode::Bf16},
                              {"random bf16-scales", 0, true, DqAMode::Bf16},
                              {"random fused-A", 0, false, DqAMode::Fused},
                              {"ties {70,3000,3001,N-1} -> 70", 1, false, DqAMode::Bf16},
                              {"ties {N-1,N-2,3001,3000} -> 3000", 2, false, DqAMode::Bf16},
                              {"ties bf16-scales {70,...} -> 70", 1, true, DqAMode::Bf16},
                              {"all-zero logits -> 0", 3, false, DqAMode::Bf16},
                              {"all-zero logits fused-A -> 0", 3, false, DqAMode::Fused}};
        ArgmaxBufs b(N, 16);
        for (const Case& c : cases) {
            HostW hw = make_w(N, K, 8, G, 0xA6A6 + uint64_t(c.kind), c.bf);
            std::vector<uint32_t> hot;
            int expect = -1;
            if (c.kind == 1) hot = {70, 3000, 3001, N - 1}, expect = 70;
            if (c.kind == 2) hot = {N - 1, N - 2, 3001, 3000}, expect = 3000;
            if (c.kind == 3) {
                std::fill(hw.q.begin(), hw.q.end(), int8_t(0));
                expect = 0;
            }
            for (uint32_t n : hot) {
                for (uint32_t k = 0; k < K; ++k) hw.q[size_t(n) * K + k] = 127;
                for (uint32_t g = 0; g < K / G; ++g) hw.s[size_t(n) * (K / G) + g] = c.bf ? f2bf(1.0f / 512.0f) : f2h(1.0f / 512.0f);
            }
            pack_w(hw);
            const DevW dw = upload(hw);
            std::vector<float> xf = rand_vec(size_t(16) * K, 0x77 + uint64_t(c.kind), 1.0);
            if (!hot.empty()) {
                for (auto& v : xf) v = 1.0f + 0.5f * v;  // strictly positive => the all-127 rows dominate every row
            }
            const Buf x = upload_vec(to_bf(xf));
            uint32_t bad = 0, tie_bad = 0, lit_bad = 0;
            bool ran = true;
            for (uint32_t R : Rs) {
                if (!(ran = argmax_run_both(dw.w, x, c.am, R, b))) break;
                bad += argmax_mismatches(b, R, N);
                for (uint32_t r = 0; r < R; ++r) {
                    const float* lg = b.logits.as<float>() + size_t(r) * N;
                    for (uint32_t n : hot) tie_bad += fbits(lg[n]) != fbits(lg[hot[0]]) ? 1u : 0u;
                    lit_bad += (expect >= 0 && b.fid.as<uint32_t>()[r] != uint32_t(expect)) ? 1u : 0u;
                }
            }
            if (!ran) continue;
            report(bad == 0 && tie_bad == 0 && lit_bad == 0,
                   "argmax_fused [%u->%u] %s, R = 1,6,8,12,16: %u row mismatches (fused vs ref vs CPU), planted logits %s, %u "
                   "wrong lowest-id results",
                   K, N, c.name, bad, tie_bad == 0 ? "bit-equal" : "NOT equal", lit_bad);
        }
        // rejects: rows > 16, wrong bits
        {
            DqGemmNaxArgmaxArgs a;
            a.rows = 17;
            const HostW hw = make_w(256, K, 8, G, 1);
            const DevW dw = upload(hw);
            const Buf x = upload_vec(to_bf(rand_vec(size_t(17) * K, 3, 1.0)));
            a.w = dw.w;
            a.x = x.view();
            a.amode = DqAMode::Bf16;
            a.scratch = b.scratch.view();
            a.out_id = b.fid.view();
            a.out_val = b.fval.view();
            const Status st = run_frame([&](MetalCommandStream& ss) -> Status { return DK().gemm_nax_bm16_argmax(ss, a); });
            report(!st.ok(), "gemm_nax_bm16_argmax rejects rows = 17");
        }
    }

    // ---------------- LM-head scale: V = 248320, D = 2048 ----------------
    const uint32_t V = 248320, D = 2048, G = 128;
    Buf wq = make_buf(uint64_t(V) * D), ws = make_buf(uint64_t(V) * (D / G) * 2);
    for (uint64_t i = 0; i < uint64_t(V) * D / 8; ++i) wq.as<uint64_t>()[i] = mix64(0x1234ull + i);
    for (uint64_t i = 0; i < uint64_t(V) * (D / G); ++i) {
        ws.as<uint16_t>()[i] = f2h(float((0.5 + double(mix64(0x9999ull + i) >> 40) * (1.0 / 16777216.0)) / 8192.0));
    }
    DqWeight w;
    w.q = wq.view();
    w.scales = ws.view();
    w.n = V;
    w.k = D;
    w.bits = 8;
    w.group_size = G;
    const Buf xb = upload_vec(to_bf(rand_vec(size_t(16) * D, 0x51, 1.0)));
    ArgmaxBufs b(V, 16);
    {
        uint32_t bad = 0;
        bool ran = true;
        for (uint32_t R : {1u, 6u, 8u, 12u, 16u}) {
            if (!(ran = argmax_run_both(w, xb, DqAMode::Bf16, R, b))) break;
            bad += argmax_mismatches(b, R, V);
        }
        if (ran) report(bad == 0, "argmax_fused V=%u D=%u R = 1,6,8,12,16: %u row mismatches (fused vs BM16 GEMM + argmax vs CPU)", V, D, bad);
    }

    // ---------------- paired ABBA (cycle 0 dropped): GEMV + argmax | BM16 GEMM + argmax | fused ----------------
    std::printf("  ABBA x6 per R (cycle 0 dropped); log macmon alongside (AGENTS.md §6)\n");
    bool ok = true;
    const Buf xt = upload_vec(rand_vec(size_t(16) * D, 0x61, 1.0));
    const uint32_t S = dq_gemv_split_k(V, D, 8);
    Buf part = make_buf(S > 1 ? uint64_t(S) * 16 * V * 4 : 16);
    constexpr uint32_t kIters = 8;
    uint32_t wins_gemv = 0, wins_gemm = 0, nr = 0;
    for (uint32_t R : {6u, 8u, 12u, 16u}) {
        auto run = [&](uint32_t v) -> double {
            auto enc = [&](MetalCommandStream& s) -> Status {
                for (uint32_t i = 0; i < kIters; ++i) {
                    Status st;
                    if (v == 0) {
                        DqGemvArgs g;
                        g.w = w;
                        g.xt = xt.view();
                        g.y = b.logits.view();
                        g.part = part.view();
                        g.rows = R;
                        g.out_f32 = true;
                        st = DK().gemv(s, g);
                        if (!st.ok()) return st;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        st = DK().argmax_f32_rows(s, b.logits.view(), R, V, V, b.rid.view(), b.rval.view());
                    } else if (v == 1) {
                        DqGemmNaxArgs g;
                        g.w = w;
                        g.rows = R;
                        g.amode = DqAMode::Bf16;
                        g.x = xb.view();
                        g.y = b.logits.view();
                        g.out_f32 = true;
                        st = DK().gemm_nax(s, g);
                        if (!st.ok()) return st;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        st = DK().argmax_f32_rows(s, b.logits.view(), R, V, V, b.rid.view(), b.rval.view());
                    } else {
                        DqGemmNaxArgmaxArgs a;
                        a.w = w;
                        a.x = xb.view();
                        a.amode = DqAMode::Bf16;
                        a.rows = R;
                        a.scratch = b.scratch.view();
                        a.out_id = b.fid.view();
                        a.out_val = b.fval.view();
                        st = DK().gemm_nax_bm16_argmax(s, a);
                    }
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            time_frame(enc, kIters, &ok);  // warm-up
            return time_frame(enc, kIters, &ok);
        };
        const AbRes r = abba(3, 6, run);
        ++nr;
        wins_gemv += r.med[2] < r.med[0] ? 1u : 0u;
        wins_gemm += r.med[2] < r.med[1] ? 1u : 0u;
        std::printf("  [BENCH] lm-head argmax i8 [%u->%u] R=%2u: GEMV+argmax %.1f us | BM16 GEMM+argmax %.1f us | FUSED %.1f us "
                    "=> fused %.3fx vs GEMV (%+.1f%%), %.3fx vs BM16 GEMM (%+.1f%%) (fused cycle spread %.1f..%.1f us)\n",
                    D, V, R, r.med[0], r.med[1], r.med[2], r.med[0] / r.med[2], (r.med[0] / r.med[2] - 1.0) * 100.0,
                    r.med[1] / r.med[2], (r.med[1] / r.med[2] - 1.0) * 100.0, r.lo[2], r.hi[2]);
    }
    std::printf("  [BENCH] lm-head argmax: fused faster than GEMV+argmax on %u / %u R, than BM16 GEMM+argmax on %u / %u R\n",
                wins_gemv, nr, wins_gemm, nr);
    DK().set_opts(saved_opts);
    report(ok, "argmax_fused ABBA dispatches completed (timings are informational)");
}

// =====================================================================================================================
// Phase G: STRICT GEMV R = 1..16 (dyn_dq_gemv_{i8,i4,i2} R <= 8 | monomorphic dyn_dq_gemv_r{6,8,10,12,16}_* + the tiered
// wave plan for R = 9..16)
// =====================================================================================================================
#define CHECK_ST(expr, what)                                                \
    do {                                                                    \
        const Status _cs = (expr);                                          \
        if (!_cs.ok()) {                                                    \
            report(false, "%s: %s", what, _cs.message.c_str());             \
            return;                                                         \
        }                                                                   \
    } while (0)

struct GemvOpt {
    uint32_t rows = 1, split_k = 0;
    bool     out_f32 = false, residual = false;
    uint32_t variant = 0;  // DqGemvArgs::r16_variant: 0 auto plan | 1 smallest-fit single pass | 6|8|10|12|16 forced RMAX
};

// One frame: gemv of `o.rows` rows from x row `xrow0` into y row `yrow0` (y elements: FP32 if out_f32 else BF16).
Status gemv_rows(const DevW& d, const Buf& xt, uint32_t xrow0, const Buf& y, uint32_t yrow0, const Buf& part,
                 const GemvOpt& o) {
    const uint64_t K = d.w.k, N = d.w.n, esz = o.out_f32 ? 4 : 2;
    return run_frame([&](MetalCommandStream& s) -> Status {
        DqGemvArgs g;
        g.w = d.w;
        g.xt = xt.at(uint64_t(xrow0) * K * 4, uint64_t(o.rows) * K * 4);
        g.y = y.at(uint64_t(yrow0) * N * esz, uint64_t(o.rows) * N * esz);
        g.part = part.view();
        g.rows = o.rows;
        g.split_k = o.split_k;
        g.out_f32 = o.out_f32;
        g.residual = o.residual;
        g.r16_variant = o.variant;
        return DK().gemv(s, g);
    });
}

bool tail_untouched(const Buf& y, uint64_t row_bytes, uint32_t rows, uint32_t total_rows, uint8_t fill) {
    const uint8_t* p = y.as<uint8_t>();
    for (uint64_t i = uint64_t(rows) * row_bytes; i < uint64_t(total_rows) * row_bytes; ++i) {
        if (p[i] != fill) return false;
    }
    return true;
}

void test_gemv_r16() {
    std::printf("\n-- gemv_r16: R = 1..16 rows-exact (R<=8 kernels / monomorphic r6..r16 / tiered wave plan) + FP64 oracle --\n");
    constexpr uint32_t RM = 16;
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {2048, 8192}, {512, 2048}, {2048, 1000}, {128, 16},
                            {10240, 128}, {512, 1024},  {384, 200}};  // {384, 200}: CPQ % LG != 0 for i4 / i2
    uint64_t seed = 21000;
    for (uint32_t bits : {8u, 4u, 2u}) {
        for (uint32_t G : {64u, 128u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n;
                ++seed;
                HostW w = make_w(N, K, bits, G, seed, (seed % 5) == 0);
                DevW d = upload(w);
                const std::vector<float> xt = rand_vec(size_t(RM) * K, ++seed, 8.0);
                Buf dxt = upload_vec(xt);
                const uint32_t auto_s = dq_gemv_split_k(N, K, bits);
                const uint32_t cpr = dq_gemv_chunks_per_row(K, bits);
                std::vector<uint32_t> splits = {0};
                for (uint32_t sk : {1u, 2u, 4u, 8u})
                    if (sk != auto_s && cpr % sk == 0 && (G == 128 || sk <= 2)) splits.push_back(sk);
                Buf part = make_buf(uint64_t(8) * RM * N * 4);
                Buf y1 = make_buf(uint64_t(RM) * N * 2);
                Buf yR = make_buf(uint64_t(RM) * N * 2);
                Buf yU = make_buf(uint64_t(RM) * N * 2);
                Buf yf = make_buf(uint64_t(RM) * N * 4);
                bool rows_ok = true, uni_ok = true, tail_ok = true;
                std::string bad_at;
                for (uint32_t sk : splits) {
                    for (uint32_t t = 0; t < RM; ++t) {
                        GemvOpt o;
                        o.rows = 1;
                        o.split_k = sk;
                        CHECK_ST(gemv_rows(d, dxt, t, y1, t, part, o), "gemv R=1");
                    }
                    for (uint32_t R = 2; R <= RM; ++R) {
                        std::memset(yR.as<void>(), 0xA5, size_t(RM) * N * 2);
                        GemvOpt o;
                        o.rows = R;
                        o.split_k = sk;
                        CHECK_ST(gemv_rows(d, dxt, 0, yR, 0, part, o), "gemv R");
                        if (std::memcmp(yR.as<void>(), y1.as<void>(), size_t(R) * N * 2) != 0) {
                            rows_ok = false;
                            bad_at = "split_k=" + std::to_string(sk) + " R=" + std::to_string(R);
                        }
                        tail_ok &= tail_untouched(yR, uint64_t(N) * 2, R, RM, 0xA5);
                    }
                    // Every monomorphic kernel (6 | 8 | 10 | 12 | 16 force that RMAX, R = 1..RMAX) and the smallest-fit
                    // single pass (1); the default auto path (waves for R > 8) is the R = 2..16 loop above.
                    for (uint32_t variant : {1u, 6u, 8u, 10u, 12u, 16u}) {
                        const uint32_t rlim = variant >= 6u ? variant : RM;
                        for (uint32_t R = 1; R <= rlim; ++R) {
                            std::memset(yU.as<void>(), 0xA5, size_t(RM) * N * 2);
                            GemvOpt o;
                            o.rows = R;
                            o.split_k = sk;
                            o.variant = variant;
                            CHECK_ST(gemv_rows(d, dxt, 0, yU, 0, part, o), "gemv r16 variant");
                            if (std::memcmp(yU.as<void>(), y1.as<void>(), size_t(R) * N * 2) != 0) {
                                uni_ok = false;
                                bad_at = "r16 variant " + std::to_string(variant) + " split_k=" + std::to_string(sk) +
                                         " R=" + std::to_string(R);
                            }
                            tail_ok &= tail_untouched(yU, uint64_t(N) * 2, R, RM, 0xA5);
                        }
                    }
                }
                {
                    GemvOpt o;
                    o.rows = RM;
                    o.out_f32 = true;
                    CHECK_ST(gemv_rows(d, dxt, 0, yf, 0, part, o), "gemv f32 R=16");
                }
                const std::vector<uint32_t> ns = sample_rows(N);
                const std::vector<double> ref = oracle(w, xt, RM, K, ns);
                const Err ef = compare(ref, gather_rows(yf.as<float>(), RM, N, ns));
                const Err eb = compare(ref, gather_rows_bf(y1.as<uint16_t>(), RM, N, ns));
                report(rows_ok && uni_ok && tail_ok && ef.rel_l2 <= 1e-5 && eb.rel_l2 <= 2e-3 && eb.worst_ratio <= 1.0,
                       "%s G=%-3u [%5u->%6u] split auto=%u sg=%u (+%zu forced): R=1..16 rows-exact %s, monomorphic r6..r16 %s, tail %s | "
                       "FP32 rel_l2 %.1e | BF16 rel_l2 %.1e max_abs %.1e%s",
                       bits_name(bits), G, K, N, auto_s, dq_gemv_sg_split(N, K, bits, auto_s), splits.size() - 1,
                       rows_ok ? "0-bit" : bad_at.c_str(), uni_ok ? "0-bit" : bad_at.c_str(), tail_ok ? "ok" : "VIOLATED",
                       ef.rel_l2, eb.rel_l2, eb.max_abs, w.bf ? " (bf16 scales)" : "");
                if (K == 2048 && N == 2048) {
                    // FP32 epilogue rows-exact (R=16 vs 16 x R=1) and the residual epilogue y = rA(y0 + rA(v)).
                    Buf yf1 = make_buf(uint64_t(RM) * N * 4);
                    for (uint32_t t = 0; t < RM; ++t) {
                        GemvOpt o;
                        o.rows = 1;
                        o.out_f32 = true;
                        CHECK_ST(gemv_rows(d, dxt, t, yf1, t, part, o), "gemv f32 R=1");
                    }
                    const bool f32_ok = std::memcmp(yf.as<void>(), yf1.as<void>(), size_t(RM) * N * 4) == 0;
                    Buf yr = make_buf(uint64_t(RM) * N * 2);
                    Rng rr(seed);
                    for (size_t i = 0; i < size_t(RM) * N; ++i) yr.as<uint16_t>()[i] = f2bf(float(rr.sym()));
                    const std::vector<uint16_t> y0(yr.as<uint16_t>(), yr.as<uint16_t>() + size_t(RM) * N);
                    {
                        GemvOpt o;
                        o.rows = RM;
                        o.residual = true;
                        CHECK_ST(gemv_rows(d, dxt, 0, yr, 0, part, o), "gemv residual R=16");
                    }
                    size_t bad = 0;
                    for (size_t i = 0; i < size_t(RM) * N; ++i)
                        bad += yr.as<uint16_t>()[i] != f2bf(bf2f(y0[i]) + rA(yf.as<float>()[i])) ? 1 : 0;
                    report(f32_ok && bad == 0, "%s G=%u R=16: FP32 out == 16 x R=1 (0-bit) %d, residual epilogue exact (%zu mismatches)",
                           bits_name(bits), G, int(f32_ok), bad);
                }
            }
        }
    }
    // [2048 -> 248320] (lm_head) at R = 16.
    for (uint32_t bits : {8u, 4u, 2u}) {
        const uint32_t K = 2048, N = 248320;
        HostW w = make_w(N, K, bits, bits == 2 ? 64 : 128, 0xBEF0 + bits);
        DevW d = upload(w);
        const std::vector<float> xt = rand_vec(size_t(RM) * K, 0xCAF0, 8.0);
        Buf dxt = upload_vec(xt);
        Buf y1 = make_buf(uint64_t(RM) * N * 2), yR = make_buf(uint64_t(RM) * N * 2), yU = make_buf(uint64_t(RM) * N * 2);
        Buf yf = make_buf(uint64_t(RM) * N * 4);
        const uint32_t S = dq_gemv_split_k(N, K, bits);
        Buf part = make_buf(uint64_t(std::max(S, 1u)) * RM * N * 4);
        for (uint32_t t = 0; t < RM; ++t) {
            GemvOpt o;
            CHECK_ST(gemv_rows(d, dxt, t, y1, t, part, o), "gemv lm R=1");
        }
        {
            GemvOpt o;
            o.rows = RM;
            CHECK_ST(gemv_rows(d, dxt, 0, yR, 0, part, o), "gemv lm R=16");
            o.variant = 16;
            CHECK_ST(gemv_rows(d, dxt, 0, yU, 0, part, o), "gemv lm R=16 single-pass r16");
            o.variant = 0;
            o.out_f32 = true;
            CHECK_ST(gemv_rows(d, dxt, 0, yf, 0, part, o), "gemv lm R=16 f32");
        }
        const bool rows_ok = std::memcmp(y1.as<void>(), yR.as<void>(), size_t(RM) * N * 2) == 0;
        const bool uni_ok = std::memcmp(y1.as<void>(), yU.as<void>(), size_t(RM) * N * 2) == 0;
        const std::vector<uint32_t> ns = sample_rows(N);
        const Err ef = compare(oracle(w, xt, RM, K, ns), gather_rows(yf.as<float>(), RM, N, ns));
        report(rows_ok && uni_ok && ef.rel_l2 <= 1e-5, "%s [2048->248320] split=%u: R=16 == 16x R=1 %s, single-pass r16 %s, FP32 rel_l2 %.1e (%zu rows)",
               bits_name(bits), S, rows_ok ? "0-bit" : "MISMATCH", uni_ok ? "0-bit" : "MISMATCH", ef.rel_l2, ns.size());
    }
}

// Rollback flag, max_gemv_rows(), gemv() row bounds, linear() strict-fallback chunking.
void test_r16_opts() {
    std::printf("\n-- r16_opts: DYNAMO_NO_P6G_GEMV_R16, max_gemv_rows(), gemv() bounds, linear() strict chunking --\n");
    const DqOpts saved = DK().opts();
    {
        const char* prev = std::getenv("DYNAMO_NO_P6G_GEMV_R16");
        const std::string prev_s = prev ? prev : "";
        const bool had = prev != nullptr;
        setenv("DYNAMO_NO_P6G_GEMV_R16", "1", 1);
        const bool off1 = !dq_opts_from_env().p6g_gemv_r16;
        setenv("DYNAMO_NO_P6G_GEMV_R16", "0", 1);
        const bool on0 = dq_opts_from_env().p6g_gemv_r16;
        unsetenv("DYNAMO_NO_P6G_GEMV_R16");
        const bool onu = dq_opts_from_env().p6g_gemv_r16;
        if (had) setenv("DYNAMO_NO_P6G_GEMV_R16", prev_s.c_str(), 1);
        report(off1 && on0 && onu, "dq_opts_from_env: DYNAMO_NO_P6G_GEMV_R16=1 -> off %d, =0 -> on %d, unset -> on %d",
               int(off1), int(on0), int(onu));
    }
    DqOpts on = saved, off = saved;
    on.p6g_gemv_r16 = true;
    off.p6g_gemv_r16 = false;
    DK().set_opts(on);
    const uint32_t mr_on = DK().max_gemv_rows();
    DK().set_opts(off);
    const uint32_t mr_off = DK().max_gemv_rows();
    report(mr_on == 16 && mr_off == kMaxTokensPerStep && mr_off == 8, "max_gemv_rows(): p6g on %u (want 16), off %u (want 8)",
           mr_on, mr_off);

    // gemv() row bounds.
    {
        const uint32_t K = 512, N = 256;
        HostW w = make_w(N, K, 4, 128, 0x16B0);
        DevW d = upload(w);
        Buf dxt = upload_vec(rand_vec(size_t(20) * K, 0x16B1, 2.0));
        Buf y = make_buf(uint64_t(20) * N * 2), part = make_buf(uint64_t(8) * 20 * N * 4);
        auto try_rows = [&](bool p6g, uint32_t rows) -> bool {  // true <=> accepted
            DqOpts o = saved;
            o.p6g_gemv_r16 = p6g;
            DK().set_opts(o);
            Status got = Status::Ok();
            const Status fst = run_frame([&](MetalCommandStream& s) -> Status {
                DqGemvArgs g0;  // one valid dispatch so the frame is never empty
                g0.w = d.w;
                g0.xt = dxt.at(0, uint64_t(K) * 4);
                g0.y = y.at(0, uint64_t(N) * 2);
                g0.part = part.view();
                g0.rows = 1;
                const Status st0 = DK().gemv(s, g0);
                if (!st0.ok()) return st0;
                DqGemvArgs g;
                g.w = d.w;
                g.xt = dxt.view();
                g.y = y.view();
                g.part = part.view();
                g.rows = rows;
                got = DK().gemv(s, g);
                return Status::Ok();
            });
            if (!fst.ok()) std::printf("  [INFO] try_rows frame error: %s\n", fst.message.c_str());
            return got.ok();
        };
        bool on_ok = true, off_ok = true;
        for (uint32_t R = 1; R <= 16; ++R) on_ok &= try_rows(true, R);
        on_ok &= !try_rows(true, 17) && !try_rows(true, 0);
        for (uint32_t R = 1; R <= 8; ++R) off_ok &= try_rows(false, R);
        off_ok &= !try_rows(false, 9) && !try_rows(false, 16) && !try_rows(false, 0);
        DK().set_opts(saved);
        report(on_ok, "gemv() with p6g_gemv_r16: accepts rows 1..16, rejects 0 and 17");
        report(off_ok, "gemv() without p6g_gemv_r16: accepts rows 1..8, rejects 0, 9 and 16");
    }

    // Negative bounds: undersized xt / y at R=12 must be rejected (no unsigned underflow in slice()).
    {
        const uint32_t K = 512, N = 256, R = 12;
        HostW w = make_w(N, K, 4, 128, 0x16B2);
        DevW d = upload(w);
        Buf dxt = upload_vec(rand_vec(size_t(R) * K, 0x16B3, 2.0));
        Buf y = make_buf(uint64_t(R) * N * 2), part = make_buf(uint64_t(8) * R * N * 4);
        DqOpts o = saved;
        o.p6g_gemv_r16 = true;
        DK().set_opts(o);
        auto try_sizes = [&](uint64_t xt_bytes, uint64_t y_bytes) -> bool {  // true <=> accepted
            Status got = Status::Ok();
            const Status fst = run_frame([&](MetalCommandStream& s) -> Status {
                DqGemvArgs g0;  // valid dispatch so the frame is never empty
                g0.w = d.w;
                g0.xt = dxt.at(0, uint64_t(K) * 4);
                g0.y = y.at(0, uint64_t(N) * 2);
                g0.part = part.view();
                g0.rows = 1;
                const Status st0 = DK().gemv(s, g0);
                if (!st0.ok()) return st0;
                DqGemvArgs g;
                g.w = d.w;
                g.xt = dxt.at(0, xt_bytes);
                g.y = y.at(0, y_bytes);
                g.part = part.view();
                g.rows = R;
                got = DK().gemv(s, g);
                return Status::Ok();
            });
            if (!fst.ok()) std::printf("  [INFO] try_sizes frame error: %s\n", fst.message.c_str());
            return got.ok();
        };
        const uint64_t xt_full = uint64_t(R) * K * 4, y_full = uint64_t(R) * N * 2;
        const bool full_ok = try_sizes(xt_full, y_full);
        const bool xt_bad = !try_sizes(xt_full - 4, y_full);
        const bool y_bad = !try_sizes(xt_full, y_full - 2);
        DK().set_opts(saved);
        report(full_ok && xt_bad && y_bad, "gemv() R=12 extents: exact accepted %d, undersized xt rejected %d, undersized y rejected %d",
               int(full_ok), int(xt_bad), int(y_bad));
    }

    // linear() StrictGemv fallback (nax = false): rows == 1-row decode (0-bit) for M > 8, p6g on (single <=16 pass) / off (2 x <=8).
    {
        const uint32_t K = 2048, N = 1024, Mmax = 25;
        for (uint32_t bits : {8u, 4u, 2u}) {
            HostW w = make_w(N, K, bits, bits == 2 ? 64 : 128, 0x16C0 + bits);
            DevW d = upload(w);
            const std::vector<uint16_t> xb = to_bf(rand_vec(size_t(Mmax) * K, 0x16C1 + bits, 2.0));
            Buf dx = upload_vec(xb);
            const HostSigns hs = make_signs(1, K, 0x16C2 + bits);
            Buf dbits = upload_vec(hs.bits);
            for (uint32_t sk : {1u, 4u}) {
                DqOpts o = saved;
                o.nax = false;
                o.p6g_gemv_r16 = true;
                DK().set_opts(o);
                std::vector<uint16_t> ref(size_t(Mmax) * N);  // 1-row decode of each row
                for (uint32_t t = 0; t < Mmax; ++t) {
                    Buf y1 = make_buf(uint64_t(N) * 2);
                    Buf ws1 = make_buf(DqKernels::workspace_bytes(1, K, N, bits, sk));
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        DqLinearArgs a;
                        a.w = d.w;
                        a.x = dx.at(uint64_t(t) * K * 2, uint64_t(K) * 2);
                        a.signs = dev_signs(hs, &dbits);
                        a.y = y1.view();
                        a.workspace = ws1.view();
                        a.rows = 1;
                        a.split_k = sk;
                        return DK().linear(s, a);
                    });
                    if (!st.ok()) {
                        report(false, "linear 1-row: %s", st.message.c_str());
                        DK().set_opts(saved);
                        return;
                    }
                    std::memcpy(ref.data() + size_t(t) * N, y1.as<void>(), size_t(N) * 2);
                }
                for (bool p6g : {true, false}) {
                    o.p6g_gemv_r16 = p6g;
                    DK().set_opts(o);
                    bool all_ok = true;
                    for (uint32_t M : {9u, 12u, 15u, 16u, 25u}) {
                        Buf y = make_buf(uint64_t(Mmax) * N * 2);
                        Buf ws = make_buf(DqKernels::workspace_bytes(M, K, N, bits, sk));
                        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                            DqLinearArgs a;
                            a.w = d.w;
                            a.x = dx.view();
                            a.signs = dev_signs(hs, &dbits);
                            a.y = y.view();
                            a.workspace = ws.view();
                            a.rows = M;
                            a.split_k = sk;
                            return DK().linear(s, a);
                        });
                        if (!st.ok()) {
                            report(false, "linear M=%u: %s", M, st.message.c_str());
                            DK().set_opts(saved);
                            return;
                        }
                        const bool same = std::memcmp(y.as<void>(), ref.data(), size_t(M) * N * 2) == 0;
                        all_ok &= same && DK().route(M, bits, 128, N) == DqRoute::StrictGemv;
                    }
                    report(all_ok, "%s linear() nax=off split_k=%u p6g_gemv_r16=%d: M={9,12,15,16,25} rows == 1-row decode (0-bit)",
                           bits_name(bits), sk, int(p6g));
                }
                DK().set_opts(saved);
            }
        }
    }
    DK().set_opts(saved);
}

// Within-process paired ABBA (6 cycles, cycle 0 dropped): R<=8 with the flag off/on, 2x8 vs single-pass vs tiered auto
// plan for R = 9..16, then GEMV-2x8 vs GEMV-R16 vs NAX BM=16 over the Qwen4 shape grid. Informational (never fails on speed).
void test_bench_r16() {
    std::printf("\n-- bench_r16: R<=8 p6g off/on; R16 single-pass vs tiered auto plan; GEMV-2x8 vs GEMV-R16 vs NaxBm16 (ABBA x6, "
                "cycle 0 dropped; log macmon alongside) --\n");
    bool ok = true;
    const DqOpts saved = DK().opts();
    DqOpts base = saved;
    base.p6g_gemv_r16 = true;
    base.p6f_dq_nax_bm16 = true;
    DK().set_opts(base);

    for (uint32_t bits : {8u, 4u, 2u}) {
        const std::vector<DqKernel> ks = {dq_gemv_kernel(bits),          dq_gemv_mono_kernel(bits, 6),
                                          dq_gemv_mono_kernel(bits, 8),  dq_gemv_mono_kernel(bits, 10),
                                          dq_gemv_mono_kernel(bits, 12), dq_gemv_mono_kernel(bits, 16)};
        std::string line;
        bool resolved = true;
        for (const DqKernel k : ks) {
            MetalPipeline p;
            const bool have = DK().pipeline(k, &p).ok();
            resolved &= have;
            line += std::string(" | ") + dq_kernel_name(k) + " " + std::to_string(have ? p.max_threads_per_threadgroup : 0u);
        }
        note("%s maxTotalThreadsPerThreadgroup (128 needed; <128 => VGPR spill / occupancy loss)%s", bits_name(bits),
             line.c_str());
        ok &= resolved;  // pipelines resolved (the thread counts are informational)
    }

    const uint64_t ring_bytes = 1024ull << 20;
    Buf big = make_buf(ring_bytes);
    std::memset(big.as<void>(), 0x5A, size_t(ring_bytes));
    const uint32_t kMaxK = 4096, kMaxN = 8192, G = 128;
    Buf xt = upload_vec(rand_vec(size_t(16) * kMaxK, 1, 4.0));
    Buf xb = upload_vec(to_bf(rand_vec(size_t(16) * kMaxK, 2, 2.0)));
    Buf y = make_buf(uint64_t(16) * kMaxN * 4);
    Buf part = make_buf(uint64_t(8) * 16 * kMaxN * 4);

    struct Ring {
        uint64_t wb = 0, sb = 0, per = 0;
        uint32_t copies = 1;
    };
    auto make_ring = [&](uint32_t bits, uint32_t K, uint32_t N) {
        Ring r;
        r.wb = dq_weight_bytes(N, K, bits);
        r.sb = dq_scale_bytes(N, K, G);
        r.per = align_up(r.wb, 16384) + align_up(r.sb, 16384);
        r.copies = uint32_t(std::max<uint64_t>(1, ring_bytes / r.per));
        return r;
    };
    auto weight = [&](const Ring& r, uint32_t bits, uint32_t K, uint32_t N, uint32_t c) {
        DqWeight w;
        w.q = big.at(uint64_t(c) * r.per, r.wb);
        w.scales = big.at(uint64_t(c) * r.per + align_up(r.wb, 16384), r.sb);
        w.n = N;
        w.k = K;
        w.bits = bits;
        w.group_size = G;
        return w;
    };
    auto enc_gemv = [&](MetalCommandStream& s, const DqWeight& w, uint32_t R, uint32_t S, bool two_pass,
                        uint32_t variant) -> Status {
        const uint32_t chunk = two_pass ? kMaxTokensPerStep : R;
        for (uint32_t t0 = 0; t0 < R; t0 += chunk) {
            const uint32_t Rr = std::min(chunk, R - t0);
            DqGemvArgs g;
            g.w = w;
            g.xt = xt.at(uint64_t(t0) * w.k * 4, uint64_t(Rr) * w.k * 4);
            g.y = y.at(uint64_t(t0) * w.n * 2, uint64_t(Rr) * w.n * 2);
            g.part = part.view();
            g.rows = Rr;
            g.r16_variant = variant;
            const Status st = DK().gemv(s, g);
            if (!st.ok()) return st;
            if (S > 1 && t0 + Rr < R) s.stage_barrier(StageBarrier::DispatchToDispatch);
        }
        return Status::Ok();
    };

    // ---- Part 1: R <= 8 flag off/on; R = 9..16 2x8 vs single pass vs auto plan ----
    struct Shape {
        uint32_t k, n;
    };
    const Shape p1_shapes[] = {{2048, 8192}, {2048, 6144}, {2048, 4096}, {2048, 2048}, {4096, 8192}};
    for (uint32_t bits : {4u, 8u}) {
        for (const Shape& sh : p1_shapes) {
            const uint32_t K = sh.k, N = sh.n;
            const Ring ring = make_ring(bits, K, N);
            const uint32_t S = dq_gemv_split_k(N, K, bits);
            for (int cold = 0; cold < 2; ++cold) {
                const uint32_t iters = cold ? std::min<uint32_t>(ring.copies, 64u) : 64u;
                // (a) R <= 8: p6g_gemv_r16 off vs on (identical R <= 8 kernels) => ~0% regression expected.
                for (uint32_t R : {1u, 4u, 8u}) {
                    auto run = [&](uint32_t v) -> double {
                        DqOpts o = base;
                        o.p6g_gemv_r16 = v == 1;
                        DK().set_opts(o);
                        auto enc = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < iters; ++i) {
                                const Status st = enc_gemv(s, weight(ring, bits, K, N, cold ? i % ring.copies : 0), R, S,
                                                           false, 0);
                                if (!st.ok()) return st;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        return time_frame(enc, iters, &ok);
                    };
                    run(0);
                    run(1);
                    const AbRes r = abba(2, 6, run);
                    DK().set_opts(base);
                    std::printf("  [BENCH] r16 i%u [%u->%u] R=%2u %s: p6g off %.2f us | p6g on %.2f us => on/off %.3fx\n",
                                bits, K, N, R, cold ? "cold" : "hot ", r.med[0], r.med[1], r.med[1] / r.med[0]);
                }
                // (b) R = 9..16: 2x8 vs single pass (smallest monomorphic RMAX) vs the tiered auto plan.
                for (uint32_t R : {9u, 12u, 16u}) {
                    // variants: 0 = 2x8 (two separate <= 8-row gemv calls), 1 = single pass (smallest monomorphic RMAX),
                    // 2 = production auto plan (tiered waves, one shared part / reduce when split_k > 1).
                    const uint32_t codes[3] = {0u, 1u, 0u};
                    auto run = [&](uint32_t v) -> double {
                        auto enc = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < iters; ++i) {
                                const Status st = enc_gemv(s, weight(ring, bits, K, N, cold ? i % ring.copies : 0), R, S,
                                                           v == 0, codes[v]);
                                if (!st.ok()) return st;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        return time_frame(enc, iters, &ok);
                    };
                    for (uint32_t v = 0; v < 3; ++v) run(v);
                    const AbRes r = abba(3, 6, run);
                    std::printf("  [BENCH] r16 i%u [%u->%u] R=%2u %s: 2x8 %.2f us | single-pass r%u %.2f us (%.3fx) | auto "
                                "plan %.2f us (%.3fx) [speedup vs 2x8]\n",
                                bits, K, N, R, cold ? "cold" : "hot ", r.med[0], dq_gemv_mono_rmax(R), r.med[1],
                                r.med[0] / r.med[1], r.med[2], r.med[0] / r.med[2]);
                }
            }
        }
    }

    // ---- Part 2: GEMV-2x8 vs GEMV-R16 vs NaxBm16 over the Qwen4 shape grid ----
    struct Row {
        uint32_t bits, K, N, R;
        bool     cold;
        double   us2x8, usR16, usNax, gbs;
    };
    std::vector<Row> rows;
    for (uint32_t bits : {4u, 8u}) {
        for (uint32_t K : {2048u, 3584u, 4096u}) {
            for (uint32_t N : {2048u, 4096u, 5120u, 6144u, 8192u}) {
                const Ring ring = make_ring(bits, K, N);
                const uint32_t S = dq_gemv_split_k(N, K, bits);
                for (int cold = 0; cold < 2; ++cold) {
                    if (!cold && K != 2048) continue;  // hot only on K = 2048 (keeps the sweep short)
                    const uint32_t iters = cold ? std::min<uint32_t>(ring.copies, 64u) : 64u;
                    for (uint32_t R : {9u, 12u, 16u}) {
                        auto run = [&](uint32_t v) -> double {
                            auto enc = [&](MetalCommandStream& s) -> Status {
                                for (uint32_t i = 0; i < iters; ++i) {
                                    const DqWeight w = weight(ring, bits, K, N, cold ? i % ring.copies : 0);
                                    Status st = Status::Ok();
                                    if (v < 2) {
                                        st = enc_gemv(s, w, R, S, v == 0, 0);
                                    } else {
                                        DqGemmNaxArgs g;
                                        g.w = w;
                                        g.rows = R;
                                        g.amode = DqAMode::Bf16;
                                        g.x = xb.view();
                                        g.y = y.view();
                                        st = DK().gemm_nax(s, g);
                                    }
                                    if (!st.ok()) return st;
                                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                                }
                                return Status::Ok();
                            };
                            return time_frame(enc, iters, &ok);
                        };
                        run(0);
                        run(1);
                        run(2);
                        const AbRes r = abba(3, 6, run);
                        rows.push_back({bits, K, N, R, cold != 0, r.med[0], r.med[1], r.med[2],
                                        double(ring.wb + ring.sb) / r.med[1] / 1e3});
                    }
                }
            }
        }
    }
    std::printf("\n  [BENCH] bench_r16 summary (median us per op; GB/s = weight+scale bytes / GEMV-R16 time)\n");
    std::printf("  [BENCH] %-4s %-11s %-3s %-4s | %9s %9s %9s | %7s | %9s %12s\n", "bits", "K->N", "R", "mode", "2x8 us",
                "R16 us", "Bm16 us", "GB/s", "R16 vs 2x8", "R16 vs Bm16");
    for (const Row& r : rows) {
        char kn[32];
        std::snprintf(kn, sizeof kn, "%u->%u", r.K, r.N);
        std::printf("  [BENCH] i%-3u %-11s %-3u %-4s | %9.2f %9.2f %9.2f | %7.0f | %8.2fx %11.2fx\n", r.bits, kn, r.R,
                    r.cold ? "cold" : "hot", r.us2x8, r.usR16, r.usNax, r.gbs, r.us2x8 / r.usR16, r.usNax / r.usR16);
    }
    // Crossover per (bits, mode, R): fraction of shapes where GEMV-R16 beats the BM=16 NAX tile.
    for (uint32_t bits : {4u, 8u}) {
        for (int cold = 0; cold < 2; ++cold) {
            for (uint32_t R : {9u, 12u, 16u}) {
                uint32_t n = 0, wins = 0, wins2 = 0;
                for (const Row& r : rows) {
                    if (r.bits != bits || r.cold != (cold != 0) || r.R != R) continue;
                    ++n;
                    wins += r.usR16 < r.usNax ? 1 : 0;
                    wins2 += r.usR16 < r.us2x8 ? 1 : 0;
                }
                if (n > 0) {
                    std::printf("  [BENCH] i%u %s R=%2u: GEMV-R16 beats NaxBm16 on %u / %u shapes, beats GEMV-2x8 on %u / %u\n",
                                bits, cold ? "cold" : "hot ", R, wins, n, wins2, n);
                }
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_r16 dispatches completed, all gemv pipelines resolved (timings are informational)");
}

}  // namespace

// =====================================================================================================================
// P6H: dense NAX scale preload (DYNAMO_NO_P6H_DQ_NAX_OPT). Preloading only moves WHERE a scale is read; the per-element
// fma order is unchanged, so p6h_dq_nax_opt = true vs false must be BITWISE identical in every configuration.
// =====================================================================================================================
void test_p6h_opts() {
    std::printf("\n-- p6h_opts: DYNAMO_NO_P6H_DQ_NAX_OPT parsing, threadgroup sizing, scale-preload parity (on == off, bitwise) "
                "+ FP64 oracle --\n");
    const DqOpts saved = DK().opts();
    // env parsing
    {
        unsetenv("DYNAMO_NO_P6H_DQ_NAX_OPT");
        const bool def_on = dq_opts_from_env().p6h_dq_nax_opt;
        setenv("DYNAMO_NO_P6H_DQ_NAX_OPT", "1", 1);
        const bool off = !dq_opts_from_env().p6h_dq_nax_opt;
        unsetenv("DYNAMO_NO_P6H_DQ_NAX_OPT");
        report(def_on && off && DqOpts{}.p6h_dq_nax_opt, "DYNAMO_NO_P6H_DQ_NAX_OPT=1 clears DqOpts::p6h_dq_nax_opt (default on)");
    }
    // host threadgroup(0) sizing mirrors the shader capacities (KG * 64 floats) and stays within 32 KiB incl. tg_s0/1
    {
        const bool sz = dq_nax_tg_bytes(false, 64, 16, false) == 8192u && dq_nax_tg_bytes(false, 64, 16, true) == 4096u &&
                        dq_nax_tg_bytes(false, 64, 32, true) == 8192u && dq_nax_tg_bytes(false, 64, 4, true) == 1024u &&
                        dq_nax_tg_bytes(false, 64, 48, true) == 512u && dq_nax_tg_bytes(true, 64, 16, true) == 16384u + 512u &&
                        dq_nax_tg_bytes(true, 64, 16, false) == 16384u + 512u &&
                        dq_nax_tg_bytes(true, 16, 16, true) == 4096u + 512u && kDqModeNoP6hOpt == 16u;
        report(sz, "dq_nax_tg_bytes: Bf16 KG * 256 B (P6H) vs 8 KiB legacy; staged BM x 256 B + 512 B");
    }
    struct Shape {
        uint32_t k, n, G;
    };
    // KG = 16, 32 (<= 32), 48, 64 (<= 64 Bf16 preload), 72 (> 64 fallback loop); G = 64 and 128; ragged N
    const Shape shapes[] = {{2048, 200, 128}, {4096, 520, 128}, {6144, 136, 128}, {8192, 136, 128},
                            {9216, 72, 128},  {2048, 200, 64},  {4096, 136, 64},  {4608, 72, 64}};
    uint64_t seed = 0x6A00;
    for (uint32_t bits : {8u, 4u}) {
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = sh.G, Mmax = 150;
            ++seed;
            HostW w = make_w(N, K, bits, G, seed, (seed % 3) == 0);
            if (!w.bf) {  // every 7th fp16 scale subnormal: hardware decode must match the software decoder bitwise
                const uint16_t sub[3] = {0x0001, 0x03FF, 0x0155};
                for (size_t i = 0; i < w.s.size(); i += 7) w.s[i] = sub[(i / 7) % 3];
            }
            DevW d = upload(w);
            const std::vector<uint16_t> xb = to_bf(rand_vec(size_t(Mmax) * K, ++seed, 2.0));
            const HostSigns hs = make_signs(1, K, 0x6B000000ull + seed);
            Buf dbits = upload_vec(hs.bits);
            Buf dx = upload_vec(xb);
            Buf dxf = upload_vec(from_bf(xb));
            // x with row stride K + 16 (same values, padding = 0)
            std::vector<uint16_t> xbp(size_t(Mmax) * (K + 16), 0);
            std::vector<float> xfp(size_t(Mmax) * (K + 16), 0.0f);
            const std::vector<float> xff = from_bf(xb);
            for (uint32_t m = 0; m < Mmax; ++m)
                for (uint32_t k = 0; k < K; ++k) {
                    xbp[size_t(m) * (K + 16) + k] = xb[size_t(m) * K + k];
                    xfp[size_t(m) * (K + 16) + k] = xff[size_t(m) * K + k];
                }
            Buf dxp = upload_vec(xbp), dxfp = upload_vec(xfp);
            for (DqAMode am : {DqAMode::Bf16, DqAMode::Fused, DqAMode::F32}) {
                bool same = true, ran = true;
                for (uint32_t M : {1u, 16u, 17u, 65u, 150u}) {
                    // BF16 y | FP32 y | residual | strided y | hc_fuse (HC = 2) | strided x (K + 16)
                    for (int epi = 0; epi < 6; ++epi) {
                        constexpr uint32_t HC = 2;
                        Buf y_on = make_buf(uint64_t(Mmax) * (N + 16) * 4), y_off = make_buf(uint64_t(Mmax) * (N + 16) * 4);
                        Buf hc_on = make_buf(uint64_t(Mmax) * HC * N * 2), hc_off = make_buf(uint64_t(Mmax) * HC * N * 2);
                        Buf inj = make_buf(uint64_t(Mmax) * HC * 2);
                        for (size_t i = 0; i < size_t(Mmax) * (N + 16) * 2; ++i) {  // identical finite BF16 prefill (1.0)
                            y_on.as<uint16_t>()[i] = 0x3F80;
                            y_off.as<uint16_t>()[i] = 0x3F80;
                        }
                        for (size_t i = 0; i < size_t(Mmax) * HC * N; ++i) {
                            hc_on.as<uint16_t>()[i] = 0x3F80;
                            hc_off.as<uint16_t>()[i] = 0x3F80;
                        }
                        for (size_t i = 0; i < size_t(Mmax) * HC; ++i) inj.as<uint16_t>()[i] = 0x3F00;  // 0.5
                        for (int on = 0; on < 2; ++on) {
                            DqOpts o = saved;
                            o.p6h_dq_nax_opt = on == 1;
                            o.p6f_dq_nax_bm16 = true;
                            DK().set_opts(o);
                            Buf& y = on ? y_on : y_off;
                            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                                DqGemmNaxArgs g;
                                g.w = d.w;
                                g.rows = M;
                                g.amode = am;
                                g.signs = dev_signs(hs, &dbits);
                                if (epi == 5) {
                                    g.x = am == DqAMode::F32 ? dxfp.view() : dxp.view();
                                    g.x_stride = K + 16;
                                } else {
                                    g.x = am == DqAMode::F32 ? dxf.view() : dx.view();
                                }
                                g.y = y.view();
                                g.out_f32 = epi == 1;
                                g.residual = epi == 2;
                                if (epi == 3) g.y_stride = N + 16;
                                if (epi == 4) {
                                    g.hc_fuse = true;
                                    g.hc_count = HC;
                                    g.hc_x = (on ? hc_on : hc_off).view();
                                    g.hc_inj = inj.view();
                                }
                                return DK().gemm_nax(s, g);
                            });
                            if (!st.ok()) {
                                ran = false;
                                report(false, "p6h_opts gemm_nax: %s", st.message.c_str());
                            }
                        }
                        const size_t nb = epi == 3 ? size_t(M) * (N + 16) * 2 : size_t(M) * N * (epi == 1 ? 4 : 2);
                        same &= std::memcmp(y_on.as<void>(), y_off.as<void>(), nb) == 0;
                        if (epi == 4) {
                            same &= std::memcmp(hc_on.as<void>(), hc_off.as<void>(), size_t(M) * HC * N * 2) == 0;
                        }
                    }
                }
                DK().set_opts(saved);
                const char* an = am == DqAMode::Fused ? "fused" : am == DqAMode::Bf16 ? "bf16x~" : "f32x~";
                report(ran && same, "%s G=%-3u [%4u->%4u] KG=%2u A=%-6s M={1,16,17,65,150} y bf16|f32|residual|strided|hc_fuse|strided-x: P6H on == off bitwise%s",
                       bits_name(bits), G, K, N, K / G, an, w.bf ? " (bf16 scales)" : "");
            }
        }
    }
    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_p6h`): paired within-process ABBA, P6H on vs off, Qwen4 prefill dense shapes.
void test_bench_p6h() {
    std::printf("\n-- bench_p6h: dense NAX scale preload on vs off, within-process ABBA x6 (cycle 0 dropped); log macmon "
                "alongside --\n");
    bool ok = true;
    const DqOpts saved = DK().opts();
    for (DqKernel dk : {DqKernel::NaxI8, DqKernel::NaxI4}) {
        MetalPipeline mp;
        if (DK().pipeline(dk, &mp).ok()) {
            std::printf("  %s: maxTotalThreadsPerThreadgroup = %u\n", dq_kernel_name(dk),
                        unsigned(mp.max_threads_per_threadgroup));
        }
    }
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 2048}, {2048, 4096}, {2048, 8192}, {3584, 2048}, {4096, 2048}, {4096, 5120}, {4096, 8192}};
    for (uint32_t bits : {4u, 8u}) {
        for (uint32_t G : {128u, 64u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n;
                if (K % G != 0) continue;
                const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
                Buf big = make_buf(align_up(wb, 16384) + align_up(sb, 16384));
                std::memset(big.as<void>(), 0x5A, size_t(wb));
                uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + align_up(wb, 16384));
                for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = 0x2C00;
                DqWeight w;
                w.q = big.at(0, wb);
                w.scales = big.at(align_up(wb, 16384), sb);
                w.n = N;
                w.k = K;
                w.bits = bits;
                w.group_size = G;
                const HostSigns hs = make_signs(1, K, 0x6C00 + K);
                Buf dbits = upload_vec(hs.bits);
                Buf dx = upload_vec(to_bf(rand_vec(size_t(4096) * K, 5, 2.0)));
                Buf y = make_buf(uint64_t(4096) * N * 2);
                for (DqAMode am : {DqAMode::Bf16, DqAMode::Fused}) {
                    for (uint32_t M : {1024u, 2048u, 4096u}) {
                        const uint32_t iters = 8;
                        auto run = [&](uint32_t v) -> double {
                            DqOpts o = saved;
                            o.p6h_dq_nax_opt = v == 1;
                            DK().set_opts(o);
                            auto enc = [&](MetalCommandStream& s) -> Status {
                                for (uint32_t i = 0; i < iters; ++i) {
                                    DqGemmNaxArgs g;
                                    g.w = w;
                                    g.rows = M;
                                    g.amode = am;
                                    g.signs = dev_signs(hs, &dbits);
                                    g.x = dx.view();
                                    g.y = y.view();
                                    const Status st = DK().gemm_nax(s, g);
                                    if (!st.ok()) return st;
                                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                                }
                                return Status::Ok();
                            };
                            time_frame(enc, iters, &ok);  // warm-up
                            return time_frame(enc, iters, &ok);
                        };
                        const AbRes r = abba(2, 6, run);
                        std::printf("  [BENCH] p6h i%u G=%-3u [%u->%u] M=%u %-6s: legacy %.1f us | P6H %.1f us => %+.2f%% "
                                    "(cycle spread P6H %.1f..%.1f us)\n",
                                    bits, G, K, N, M, am == DqAMode::Fused ? "fused" : "bf16x~", r.med[0], r.med[1],
                                    100.0 * (r.med[0] / r.med[1] - 1.0), r.lo[1], r.hi[1]);
                    }
                }
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_p6h dispatches completed (timings are informational)");
}

// =====================================================================================================================
// P6K: dense NAX p0+half+hoist4 (DQ_MODE_NO_P6K_OPT = 1u << 8). Exercises BOTH ON and NO_P6K_OPT vs FP64 oracle and
// verifies parity across shapes, scale dtypes, KGs, M values, and epilogues.
// =====================================================================================================================
void test_p6k_opts() {
    std::printf("\n-- p6k_opts: DQ_MODE_NO_P6K_OPT bit, ON == NO_P6K_OPT (0-bit, i8/i4/i2) & FP64 oracle --\n");
    const uint32_t bit_check = (1u << 8);
    const bool no_collide =
        (bit_check & (kDqModeOutF32 | kDqModeResidual | kDqScaleBf16 | kDqModeHcFuse | kDqModeNoP6hOpt)) == 0u;
    report(no_collide, "DQ_MODE_NO_P6K_OPT (1u << 8) does not collide with kDqMode* / kDqScaleBf16 / kDqModeNoP6hOpt");

    struct Shape {
        uint32_t k, n, G;
    };
    // Covers KG <= 32 (odd & even: 5, 16, 32) and KG > 32 (odd & even: 35, 48, 64), G in {64, 128}, ragged N.
    const Shape shapes[] = {{640, 200, 128},  {2048, 200, 128}, {4096, 520, 128}, {4480, 136, 128},
                            {6144, 136, 128}, {2048, 2048, 128}, {2048, 200, 64},  {4096, 136, 64}};
    uint64_t seed = 0x6B00;
    for (uint32_t bits : {8u, 4u, 2u}) {
        if (bits == 2u && !DK().has_kernel(DqKernel::NaxI2)) {
            note("dyn_dq_gemm_nax_i2 unavailable (metal4.1 TU absent) — skipped");
            continue;
        }
        MetalPipeline mp;
        if (!g_gpu->dev->get_pipeline(dq_kernel_name(dq_nax_kernel(bits)), &mp).ok()) {
            report(false, "missing %s", dq_kernel_name(dq_nax_kernel(bits)));
            continue;
        }
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = sh.G, KG = K / G, Mmax = 150;
            ++seed;
            const bool use_bf16_scales = ((&sh - shapes) % 2) == 1;
            HostW w = make_w(N, K, bits, G, seed, use_bf16_scales);
            if (!w.bf) {
                const uint16_t sub[3] = {0x0001, 0x03FF, 0x0155};
                for (size_t i = 0; i < w.s.size(); i += 7) w.s[i] = sub[(i / 7) % 3];
            }
            DevW d = upload(w);
            const std::vector<float> xf = rand_vec(size_t(Mmax) * K, ++seed, 2.0);
            const std::vector<uint16_t> xb = to_bf(xf);
            const std::vector<float> xr = from_bf(xb);
            const std::vector<uint32_t> ns = all_rows(N);
            const std::vector<double> ref = oracle(w, xr, Mmax, K, ns);

            std::vector<uint16_t> xbp(size_t(Mmax) * (K + 16), 0);
            for (uint32_t m = 0; m < Mmax; ++m)
                for (uint32_t k = 0; k < K; ++k) xbp[size_t(m) * (K + 16) + k] = xb[size_t(m) * K + k];
            Buf dx = upload_vec(xb), dxp = upload_vec(xbp);
            const uint32_t tg_bytes = dq_nax_tg_bytes(false, kDqNaxBM, KG, true);

            double worst_rel = 0.0;
            size_t diff_bits = 0;
            bool ran = true, bounds_ok = true;
            for (uint32_t M : {1u, 17u, 65u, 150u}) {
                // 0: BF16 y | 1: FP32 y | 2: residual | 3: strided y | 4: hc_fuse | 5: strided x
                for (int epi = 0; epi < 6; ++epi) {
                    constexpr uint32_t HC = 2;
                    Buf y_on = make_buf(uint64_t(Mmax) * (N + 16) * 4), y_off = make_buf(uint64_t(Mmax) * (N + 16) * 4);
                    Buf hc_on = make_buf(uint64_t(Mmax) * HC * N * 2), hc_off = make_buf(uint64_t(Mmax) * HC * N * 2);
                    Buf inj = make_buf(uint64_t(Mmax) * HC * 2);
                    for (size_t i = 0; i < size_t(Mmax) * (N + 16) * 2; ++i) {
                        y_on.as<uint16_t>()[i] = 0x3F80;
                        y_off.as<uint16_t>()[i] = 0x3F80;
                    }
                    for (size_t i = 0; i < size_t(Mmax) * HC * N; ++i) {
                        hc_on.as<uint16_t>()[i] = 0x3F80;
                        hc_off.as<uint16_t>()[i] = 0x3F80;
                    }
                    for (size_t i = 0; i < size_t(Mmax) * HC; ++i) inj.as<uint16_t>()[i] = 0x3F00;
                    for (int on = 0; on < 2; ++on) {
                        DqNaxParams p{};
                        p.M = M; p.N = N; p.K = K; p.G = G;
                        p.x_stride = (epi == 5) ? (K + 16) : K;
                        p.y_stride = (epi == 3) ? (N + 16) : N;
                        p.amode = 0u;
                        p.mode = (w.bf ? kDqScaleBf16 : 0u) | (on ? 0u : (1u << 8));
                        if (epi == 1) p.mode |= kDqModeOutF32;
                        if (epi == 2) p.mode |= kDqModeResidual;
                        if (epi == 4) {
                            p.mode |= kDqModeHcFuse;
                            p.hc_count = HC;
                            p.hc_row_stride = HC * N;
                            p.inj_stride = HC;
                        }
                        Buf& y = on ? y_on : y_off;
                        Buf& hc = on ? hc_on : hc_off;
                        const BufferView bufs[7] = {d.w.q, d.w.scales, (epi == 5 ? dxp : dx).view(), dx.view(),
                                                    y.view(), hc.view(), inj.view()};
                        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                            s.dispatch_threadgroups(mp, (N + 63u) / 64u, (M + 63u) / 64u, 1u, 128u, 1u, 1u, bufs, 7u,
                                                    &p, sizeof(p), tg_bytes);
                            return Status::Ok();
                        });
                        if (!st.ok()) {
                            ran = false;
                            report(false, "p6k_opts: %s", st.message.c_str());
                        }
                    }
                    if (epi == 1) {
                        const std::vector<double> refM(ref.begin(), ref.begin() + size_t(M) * N);
                        const Err ef = compare(refM, gather_rows(y_on.as<float>(), M, N, ns));
                        worst_rel = std::max(worst_rel, ef.rel_l2 * 20.0);
                        for (size_t i = 0; i < size_t(M) * N; ++i) {
                            if (y_on.as<uint32_t>()[i] != y_off.as<uint32_t>()[i]) ++diff_bits;
                        }
                    } else if (epi == 4) {
                        for (size_t i = 0; i < size_t(M) * HC * N; ++i) {
                            if (hc_on.as<uint16_t>()[i] != hc_off.as<uint16_t>()[i]) ++diff_bits;
                        }
                    } else {
                        const uint32_t ystr = (epi == 3) ? (N + 16) : N;
                        if (epi == 0) {
                            const std::vector<double> refM(ref.begin(), ref.begin() + size_t(M) * N);
                            const Err eb = compare(refM, gather_rows_bf(y_on.as<uint16_t>(), M, N, ns));
                            worst_rel = std::max(worst_rel, eb.rel_l2);
                            for (size_t i = size_t(M) * N; i < size_t(Mmax) * N; ++i)
                                bounds_ok &= y_on.as<uint16_t>()[i] == 0x3F80;
                        }
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t n = 0; n < N; ++n) {
                                if (y_on.as<uint16_t>()[size_t(m) * ystr + n] !=
                                    y_off.as<uint16_t>()[size_t(m) * ystr + n]) {
                                    ++diff_bits;
                                }
                            }
                        }
                    }
                }
            }
            report(ran && bounds_ok && worst_rel <= 2e-3 && diff_bits == 0u,
                   "%s G=%-3u [%4u->%4u] KG=%2u P6K ON == NO_P6K_OPT (0-bit, diff=%zu) & FP64 oracle rel_l2 %.1e, "
                   "bounds %s%s",
                   bits_name(bits), G, K, N, KG, diff_bits, worst_rel, bounds_ok ? "ok" : "VIOLATED",
                   w.bf ? " (bf16)" : "");
        }
    }
}

void test_bench_p6k() {
    std::printf("\n-- bench_p6k: WHT-INT8-g128 dense NAX (DQ_A_BF16) P6K ON vs NO_P6K_OPT paired ABBA x7 (cycle 0 dropped) --\n");
    bool ok = true;
    MetalPipeline p_i8, p_i4;
    if (!g_gpu->dev->get_pipeline("dyn_dq_gemm_nax_i8", &p_i8).ok() ||
        !g_gpu->dev->get_pipeline("dyn_dq_gemm_nax_i4", &p_i4).ok()) {
        report(false, "missing dyn_dq_gemm_nax_{i8,i4}");
        return;
    }
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 8192}, {2048, 4096}, {4096, 2048}, {2048, 6144}};
    const uint32_t Ms[] = {128u, 1024u, 2048u, 4096u};
    for (uint32_t bits : {8u, 4u}) {
        MetalPipeline& mp = (bits == 8u) ? p_i8 : p_i4;
        double geo_log = 0.0;
        int n_cases = 0;
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = 128u, KG = K / G;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            Buf big = make_buf(align_up(wb, 16384) + align_up(sb, 16384));
            std::memset(big.as<void>(), 0x5A, size_t(wb));
            uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + align_up(wb, 16384));
            for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = 0x2C00;
            Buf dx = upload_vec(to_bf(rand_vec(size_t(4096) * K, 5, 2.0)));
            Buf y = make_buf(uint64_t(4096) * N * 2);
            const BufferView bufs[7] = {big.at(0, wb), big.at(align_up(wb, 16384), sb), dx.view(), dx.view(),
                                        y.view(), y.view(), y.view()};
            const uint32_t tg_bytes = dq_nax_tg_bytes(false, kDqNaxBM, KG, true);
            for (uint32_t M : Ms) {
                const uint32_t iters = (M <= 128u) ? 16u : (M <= 2048u ? 8u : 4u);
                auto run_v = [&](uint32_t v) -> double {
                    DqNaxParams p{};
                    p.M = M; p.N = N; p.K = K; p.G = G;
                    p.x_stride = K; p.y_stride = N; p.amode = 0u;
                    p.mode = (v == 0u) ? (1u << 8) : 0u;  // 0 = NO_P6K_OPT (main), 1 = P6K ON
                    auto enc = [&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < iters; ++i) {
                            s.dispatch_threadgroups(mp, (N + 63u) / 64u, (M + 63u) / 64u, 1u, 128u, 1u, 1u, bufs, 7u,
                                                    &p, sizeof(p), tg_bytes);
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    };
                    time_frame(enc, iters, &ok);
                    return time_frame(enc, iters, &ok);
                };
                const AbRes r = abba(2, 7, run_v);
                const double ratio = r.med[0] / r.med[1];
                geo_log += std::log(ratio);
                ++n_cases;
                std::printf("  [P6K i%u ABBA] [%u->%u] M=%4u | NO_P6K %7.1f us | P6K %7.1f us (%.3fx, spread %.3f..%.3f)\n",
                            bits, K, N, M, r.med[0], r.med[1], ratio, r.lo[1] > 0 ? r.lo[0] / r.hi[1] : 0.0,
                            r.hi[0] / r.lo[1]);
            }
        }
        std::printf("  [P6K i%u GEOMEAN across %d cases] %.4fx\n", bits, n_cases, std::exp(geo_log / n_cases));
    }
    report(ok, "bench_p6k dispatches completed (timings are informational)");
}

// =====================================================================================================================
// P6O TGX: dyn_dq_gemv_tgx_r{3..8}_{i8,i4} (threadgroup-staged x~, monomorphic R) — 0-bit vs the 1-row baseline decode.
// =====================================================================================================================
enum class TgxMode : uint32_t { Plain = 0, OutF32 = 1, Residual = 2, HcFuse = 3 };
const char* tgx_mode_name(TgxMode m) {
    return m == TgxMode::Plain ? "bf16" : m == TgxMode::OutF32 ? "f32" : m == TgxMode::Residual ? "residual" : "hc_fuse";
}
constexpr uint32_t kTgxHc = 4;  // hc_count of the HC_FUSE checks

// Row-sliced gemv of `rows` rows starting at row t0 (x / y / hc_x / hc_inj all sliced at t0). p6o: DqGemvArgs::p6o.
Status tgx_gemv(MetalCommandStream& s, const DevW& d, const Buf& xt, const Buf& y, const Buf& part, const Buf& hx,
                const Buf& hinj, TgxMode m, uint32_t t0, uint32_t rows, uint32_t sk, uint32_t p6o) {
    const uint64_t K = d.w.k, N = d.w.n, esz = m == TgxMode::OutF32 ? 4 : 2, HCRS = uint64_t(kTgxHc) * N;
    DqGemvArgs g;
    g.w = d.w;
    g.xt = xt.at(uint64_t(t0) * K * 4, uint64_t(rows) * K * 4);
    g.y = y.at(uint64_t(t0) * N * esz, uint64_t(rows) * N * esz);
    g.part = part.view();
    g.rows = rows;
    g.split_k = sk;
    g.out_f32 = m == TgxMode::OutF32;
    g.residual = m == TgxMode::Residual;
    g.p6o = p6o;
    if (m == TgxMode::HcFuse) {
        g.hc_fuse = true;
        g.hc_x = hx.at(uint64_t(t0) * HCRS * 2, uint64_t(rows) * HCRS * 2);
        g.hc_inj = hinj.at(uint64_t(t0) * kTgxHc * 2, uint64_t(rows) * kTgxHc * 2);
        g.hc_count = kTgxHc;
        g.hc_row_stride = uint32_t(HCRS);
        g.inj_stride = kTgxHc;
    }
    return DK().gemv(s, g);
}

const char* p6o_name(uint32_t v) {
    return v == kDqGemvP6oTgx ? "TGX" : v == kDqGemvP6oXr ? "XR" : v == kDqGemvP6oXrn ? "XRN" : v == kDqGemvP6oBase ? "base" : "auto";
}

// One (weights, mode, split) case: 8 x 1-row baseline references, then R = 3..8 forced TGX / XR / XRN (+ R = 1..8 auto) over the
// same 8-row buffers. Compares y (and hc_x) of all 8 rows: rows < R == reference, rows >= R untouched. Returns false on a
// mismatch (bad_at describes the first).
bool tgx_case(const DevW& d, const Buf& xt, TgxMode m, uint32_t sk, uint64_t seed, std::string* bad_at, uint32_t* n_cmp) {
    const uint32_t N = d.w.n, RM = 8;
    const uint64_t esz = m == TgxMode::OutF32 ? 4 : 2, ybytes = uint64_t(RM) * N * esz;
    const uint64_t hxbytes = uint64_t(RM) * kTgxHc * N * 2;
    const uint32_t S = sk == 0 ? dq_gemv_split_k(N, d.w.k, d.w.bits) : sk;
    Buf part = make_buf(uint64_t(S) * RM * N * 4);
    Buf y = make_buf(ybytes), yref = make_buf(ybytes), y0 = make_buf(ybytes);
    Buf hx = make_buf(m == TgxMode::HcFuse ? hxbytes : 16), hxref = make_buf(m == TgxMode::HcFuse ? hxbytes : 16);
    Buf hx0 = make_buf(m == TgxMode::HcFuse ? hxbytes : 16), hinj = make_buf(uint64_t(RM) * kTgxHc * 2);
    Rng rr(seed);
    if (m == TgxMode::Residual || m == TgxMode::HcFuse) {
        for (uint64_t i = 0; i < uint64_t(RM) * N; ++i) y0.as<uint16_t>()[i] = f2bf(float(rr.sym()));
    } else {
        std::memset(y0.as<void>(), 0xA5, size_t(ybytes));
    }
    if (m == TgxMode::HcFuse) {
        for (uint64_t i = 0; i < hxbytes / 2; ++i) hx0.as<uint16_t>()[i] = f2bf(float(rr.sym()));
        for (uint32_t i = 0; i < RM * kTgxHc; ++i) hinj.as<uint16_t>()[i] = f2bf(float(rr.uni() * 2.0));
    }
    auto reset = [&](const Buf& yb, const Buf& hb) {
        std::memcpy(yb.as<void>(), y0.as<void>(), size_t(ybytes));
        if (m == TgxMode::HcFuse) std::memcpy(hb.as<void>(), hx0.as<void>(), size_t(hxbytes));
    };
    reset(yref, hxref);
    const Status rs = run_frame([&](MetalCommandStream& s) -> Status {
        for (uint32_t t = 0; t < RM; ++t) {
            const Status st = tgx_gemv(s, d, xt, yref, part, hxref, hinj, m, t, 1, sk, kDqGemvP6oBase);
            if (!st.ok()) return st;
            if (S > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);  // part reuse
        }
        return Status::Ok();
    });
    if (!rs.ok()) {
        *bad_at = "ref: " + rs.message;
        return false;
    }
    bool ok = true;
    auto check = [&](uint32_t R, uint32_t p6o) {
        reset(y, hx);
        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
            return tgx_gemv(s, d, xt, y, part, hx, hinj, m, 0, R, sk, p6o);
        });
        const uint64_t rb = uint64_t(N) * esz, hb = uint64_t(kTgxHc) * N * 2;
        bool same = st.ok() && std::memcmp(y.as<void>(), yref.as<void>(), size_t(R * rb)) == 0 &&
                    std::memcmp(y.as<uint8_t>() + R * rb, y0.as<uint8_t>() + R * rb, size_t((RM - R) * rb)) == 0;
        if (m == TgxMode::HcFuse) {
            same = same && std::memcmp(hx.as<void>(), hxref.as<void>(), size_t(R * hb)) == 0 &&
                   std::memcmp(hx.as<uint8_t>() + R * hb, hx0.as<uint8_t>() + R * hb, size_t((RM - R) * hb)) == 0;
        }
        ++*n_cmp;
        if (!same && ok) {
            ok = false;
            *bad_at = std::string(p6o_name(p6o)) + " R=" + std::to_string(R) +
                      (st.ok() ? "" : " (" + st.message + ")");
        }
    };
    for (uint32_t v : {kDqGemvP6oTgx, kDqGemvP6oXr, kDqGemvP6oXrn})
        for (uint32_t R = kDqGemvP6oMinRows; R <= kDqGemvP6oMaxRows; ++R) check(R, v);
    for (uint32_t R = 1; R <= RM; ++R) check(R, kDqGemvP6oAuto);
    return ok;
}

void test_tgx() {
    std::printf("\n-- tgx: P6O dyn_dq_gemv_{tgx,xr,xrn}_r{3..8}_{i8,i4} (TG-staged x~ | direct exact-R, native / alternate NR): "
                "row t of R-row == 1-row baseline (0-bit) --\n");
    const DqOpts saved = DK().opts();
    DqOpts on = saved;
    on.p6o_dq_gemv_tgx = true;
    DK().set_opts(on);
    struct Shape {
        uint32_t n, k;  // weight [N, K]
    };
    // Qwen4 shapes (every mode x both scale dtypes, production split), then edge shapes (forced splits): ragged N
    // (N % rows_per_tg != 0), CPQ % LG != 0 ({200, 384}: i8 24 / i4 12 chunks), LG < 8, tiny N, long K, G = 64.
    const Shape qshapes[] = {{8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048}};
    const Shape eshapes[] = {{1000, 2048}, {200, 384}, {16, 128}, {1024, 512}, {128, 10240}, {2050, 1024}};
    uint64_t seed = 0x760000;
    uint32_t total_cmp = 0, total_cases = 0;
    for (uint32_t bits : {8u, 4u}) {
        for (const Shape& sh : qshapes) {
            for (bool bf : {false, true}) {
                HostW w = make_w(sh.n, sh.k, bits, 128, ++seed, bf);
                DevW d = upload(w);
                Buf xt = upload_vec(rand_vec(size_t(8) * sh.k, ++seed, 8.0));
                const uint32_t S = dq_gemv_split_k(sh.n, sh.k, bits), Q = dq_gemv_sg_split(sh.n, sh.k, bits, S);
                std::string line;
                bool all = true;
                for (TgxMode m : {TgxMode::Plain, TgxMode::OutF32, TgxMode::Residual, TgxMode::HcFuse}) {
                    std::string bad_at;
                    uint32_t n_cmp = 0;
                    const bool ok = tgx_case(d, xt, m, 0, ++seed, &bad_at, &n_cmp);
                    total_cmp += n_cmp;
                    ++total_cases;
                    all &= ok;
                    line += std::string(" ") + tgx_mode_name(m) + (ok ? " 0-bit" : " FAIL[" + bad_at + "]");
                }
                report(all, "p6o %s [N=%5u K=%5u] S=%u Q=%u tgx tg=%uB %s scales: R=3..8 TGX/XR/XRN + R=1..8 auto ==%s",
                       bits_name(bits), sh.n, sh.k, S, Q, dq_gemv_tgx_tg_bytes(sh.k, bits, S, Q, 8), bf ? "bf16" : "fp16",
                       line.c_str());
            }
        }
        for (const Shape& sh : eshapes) {
            for (uint32_t G : {128u, 64u}) {
                if (sh.k % G != 0) continue;
                const bool bf = (seed % 3) == 0;
                HostW w = make_w(sh.n, sh.k, bits, G, ++seed, bf);
                DevW d = upload(w);
                Buf xt = upload_vec(rand_vec(size_t(8) * sh.k, ++seed, 8.0));
                const uint32_t cpr = dq_gemv_chunks_per_row(sh.k, bits);
                std::vector<uint32_t> splits = {0};
                for (uint32_t sk : {1u, 2u, 4u, 8u})
                    if (cpr % sk == 0) splits.push_back(sk);
                std::string line;
                bool all = true;
                for (uint32_t sk : splits) {
                    const uint32_t S = sk == 0 ? dq_gemv_split_k(sh.n, sh.k, bits) : sk;
                    const uint32_t Q = dq_gemv_sg_split(sh.n, sh.k, bits, S);
                    const uint32_t LG = dq_gemv_lanes_per_row(cpr / S / Q);
                    // Every mode on the production split; plain + residual on the forced ones (keeps ctest fast).
                    for (TgxMode m : {TgxMode::Plain, TgxMode::OutF32, TgxMode::Residual, TgxMode::HcFuse}) {
                        if (sk != 0 && (m == TgxMode::OutF32 || m == TgxMode::HcFuse)) continue;
                        std::string bad_at;
                        uint32_t n_cmp = 0;
                        const bool ok = tgx_case(d, xt, m, sk, ++seed, &bad_at, &n_cmp);
                        total_cmp += n_cmp;
                        ++total_cases;
                        all &= ok;
                        if (!ok) line += " FAIL[S=" + std::to_string(S) + " " + tgx_mode_name(m) + " " + bad_at + "]";
                    }
                    line += " S" + std::to_string(S) + "/Q" + std::to_string(Q) + "/LG" + std::to_string(LG) +
                            ((cpr / S / Q) % LG ? "*" : "");
                }
                report(all, "p6o %s [N=%5u K=%5u] G=%-3u %s scales: R=3..8 TGX/XR/XRN + auto == 1-row (0-bit), splits%s",
                       bits_name(bits), sh.n, sh.k, G, bf ? "bf16" : "fp16", line.c_str());
            }
        }
    }
    note("tgx: %u (shape, bits, scale, G, split, mode) cases, %u R-row dispatches compared byte-for-byte (y + hc_x, "
         "incl. untouched tail rows; * = CPQ %% LG != 0)",
         total_cases, total_cmp);
    DK().set_opts(saved);
}

// Rollback flag / routing predicate / forced-variant validation.
void test_tgx_opts() {
    std::printf("\n-- tgx_opts: DYNAMO_NO_P6O_DQ_GEMV_TGX, gemv_p6o() routing, forced-variant bounds --\n");
    const DqOpts saved = DK().opts();
    struct Shape {
        uint32_t n, k;
    };
    const Shape qshapes[] = {{8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048}};
    {
        const char* prev = std::getenv("DYNAMO_NO_P6O_DQ_GEMV_TGX");
        const std::string prev_s = prev ? prev : "";
        const bool had = prev != nullptr;
        setenv("DYNAMO_NO_P6O_DQ_GEMV_TGX", "1", 1);
        const bool off1 = !dq_opts_from_env().p6o_dq_gemv_tgx;
        DqKernels dk_off;  // a fresh DqKernels::init(dev) parses the env like production
        const bool init_ok = dk_off.init(*g_gpu->dev).ok();
        bool none_routed = init_ok && !dk_off.opts().p6o_dq_gemv_tgx;
        for (uint32_t bits : {8u, 4u})
            for (uint32_t R = 1; R <= 8; ++R)
                for (const Shape& sh : qshapes) none_routed &= dk_off.gemv_p6o(bits, R, sh.n, sh.k) == kDqGemvP6oBase;
        setenv("DYNAMO_NO_P6O_DQ_GEMV_TGX", "0", 1);
        const bool on0 = dq_opts_from_env().p6o_dq_gemv_tgx;
        unsetenv("DYNAMO_NO_P6O_DQ_GEMV_TGX");
        const bool onu = dq_opts_from_env().p6o_dq_gemv_tgx;
        if (had) setenv("DYNAMO_NO_P6O_DQ_GEMV_TGX", prev_s.c_str(), 1);
        report(off1 && on0 && onu && none_routed,
               "dq_opts_from_env: DYNAMO_NO_P6O_DQ_GEMV_TGX=1 -> off %d (fresh init(dev): every (bits, R, shape) -> baseline "
               "%d), =0 -> on %d, unset -> on %d",
               int(off1), int(none_routed), int(on0), int(onu));
    }
    // Routing predicate == the route table (Qwen4 shapes x bits x R); programmatic rollback routes nothing; forced variants.
    {
        DqOpts on = saved, off = saved;
        on.p6o_dq_gemv_tgx = true;
        off.p6o_dq_gemv_tgx = false;
        bool match = true, off_none = true, forced = true;
        uint32_t n_routed = 0;
        std::string routed;
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : qshapes) {
                const uint32_t S = dq_gemv_split_k(sh.n, sh.k, bits), Q = dq_gemv_sg_split(sh.n, sh.k, bits, S);
                std::string rs;
                for (uint32_t R = 1; R <= 8; ++R) {
                    const uint32_t want = dq_gemv_p6o_route(bits, R, Q);
                    DK().set_opts(on);
                    const uint32_t got_on = DK().gemv_p6o(bits, R, sh.n, sh.k);
                    match &= got_on == want && (R >= 3 || got_on == kDqGemvP6oBase);
                    if (got_on != kDqGemvP6oBase) {
                        rs += std::string(rs.empty() ? "" : ",") + std::to_string(R) + ":" + p6o_name(got_on);
                        ++n_routed;
                    }
                    for (uint32_t f : {kDqGemvP6oBase, kDqGemvP6oTgx, kDqGemvP6oXr, kDqGemvP6oXrn}) {
                        for (bool flag : {true, false}) {
                            DK().set_opts(flag ? on : off);
                            forced &= DK().gemv_p6o(bits, R, sh.n, sh.k, 0, f) == (R >= 3 ? f : kDqGemvP6oBase);
                        }
                    }
                    DK().set_opts(off);
                    off_none &= DK().gemv_p6o(bits, R, sh.n, sh.k) == kDqGemvP6oBase;
                }
                routed += std::string(" ") + bits_name(bits) + "[" + std::to_string(sh.n) + "," + std::to_string(sh.k) +
                          "]Q" + std::to_string(Q) + ":{" + rs + "}";
            }
        }
        bool i2_never = true;
        DK().set_opts(on);
        for (uint32_t R = 1; R <= 16; ++R) {
            i2_never &= DK().gemv_p6o(2, R, 2048, 2048, 0, kDqGemvP6oXr) == kDqGemvP6oBase &&
                        DK().gemv_p6o(8, 9 + (R % 8), 2048, 2048, 0, kDqGemvP6oXr) == kDqGemvP6oBase;
        }
        DK().set_opts(saved);
        report(match && off_none && forced && i2_never,
               "gemv_p6o(): on == route table %d, p6o_dq_gemv_tgx=false -> baseline everywhere %d, forced variants honored "
               "(flag on/off) %d, i2 / R < 3 / R > 8 never %d | %u routed cells:%s",
               int(match), int(off_none), int(forced), int(i2_never), n_routed, routed.c_str());
    }
    // Forced-variant validation in gemv(): TGX / XR / XRN accept i8 + i4 R=3..8; reject R=2 / R=9 / r16_variant / i2; p6o=5.
    {
        const uint32_t K = 512, N = 256;
        HostW w8 = make_w(N, K, 8, 128, 0x7600A), w4 = make_w(N, K, 4, 128, 0x7600E), w2 = make_w(N, K, 2, 128, 0x7600B);
        DevW d8 = upload(w8), d4 = upload(w4), d2 = upload(w2);
        Buf dxt = upload_vec(rand_vec(size_t(16) * K, 0x7600C, 2.0));
        Buf y = make_buf(uint64_t(16) * N * 2), part = make_buf(uint64_t(8) * 16 * N * 4);
        auto accepted = [&](const DevW& d, uint32_t rows, uint32_t p6o, uint32_t variant) -> bool {
            Status got = Status::Ok();
            const Status fst = run_frame([&](MetalCommandStream& s) -> Status {
                DqGemvArgs g0;  // one valid dispatch so the frame is never empty
                g0.w = d8.w;
                g0.xt = dxt.at(0, uint64_t(K) * 4);
                g0.y = y.at(0, uint64_t(N) * 2);
                g0.part = part.view();
                g0.rows = 1;
                const Status st0 = DK().gemv(s, g0);
                if (!st0.ok()) return st0;
                DqGemvArgs g;
                g.w = d.w;
                g.xt = dxt.view();
                g.y = y.view();
                g.part = part.view();
                g.rows = rows;
                g.p6o = p6o;
                g.r16_variant = variant;
                got = DK().gemv(s, g);
                return Status::Ok();
            });
            if (!fst.ok()) std::printf("  [INFO] p6o accepted() frame error: %s\n", fst.message.c_str());
            return got.ok();
        };
        bool ok = true;
        for (uint32_t v : {kDqGemvP6oTgx, kDqGemvP6oXr, kDqGemvP6oXrn}) {
            for (uint32_t R = 3; R <= 8; ++R) ok &= accepted(d8, R, v, 0) && accepted(d4, R, v, 0);
            ok &= !accepted(d8, 2, v, 0) && !accepted(d8, 9, v, 0) && !accepted(d8, 6, v, 6) && !accepted(d2, 4, v, 0);
        }
        ok &= !accepted(d8, 4, 5, 0) && accepted(d2, 4, kDqGemvP6oBase, 0) && accepted(d8, 12, kDqGemvP6oAuto, 0);
        report(ok, "gemv(): p6o=TGX/XR/XRN accept i8+i4 R=3..8, reject R=2 / R=9 / r16_variant=6 / i2; p6o=5 rejected");
    }
    // Rollback 0-bit: auto (flag on) == rollback (flag off) == every forced variant, Qwen4 [8192, 2048], R = 1..8.
    {
        const uint32_t N = 8192, K = 2048;
        bool same = true;
        for (uint32_t bits : {8u, 4u}) {
            HostW w = make_w(N, K, bits, 128, 0x7600D + bits);
            DevW d = upload(w);
            Buf dxt = upload_vec(rand_vec(size_t(8) * K, 0x7600F + bits, 8.0));
            Buf ya = make_buf(uint64_t(8) * N * 2), yb = make_buf(uint64_t(8) * N * 2), part = make_buf(uint64_t(8) * 8 * N * 4);
            for (uint32_t R = 1; R <= 8; ++R) {
                for (uint32_t v = 0; v < 5; ++v) {  // 0 auto on | 1 auto off | 2.. forced TGX / XR / XRN
                    if (R < 3 && v >= 2) continue;
                    DqOpts o = saved;
                    o.p6o_dq_gemv_tgx = v != 1;
                    DK().set_opts(o);
                    const Buf& yy = v == 0 ? ya : yb;
                    std::memset(yy.as<void>(), 0xA5, size_t(8) * N * 2);
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        DqGemvArgs g;
                        g.w = d.w;
                        g.xt = dxt.view();
                        g.y = yy.view();
                        g.part = part.view();
                        g.rows = R;
                        g.p6o = v >= 2 ? v : kDqGemvP6oAuto;
                        return DK().gemv(s, g);
                    });
                    same &= st.ok();
                    if (v > 0) same &= std::memcmp(ya.as<void>(), yb.as<void>(), size_t(R) * N * 2) == 0;
                }
            }
        }
        DK().set_opts(saved);
        report(same, "[N=8192 K=2048] i8/i4 R=1..8: auto (P6O on) == rollback (p6o off) == forced TGX / XR / XRN, 0-bit");
    }
    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_tgx [cycles]`): within-process paired ABBA (cycle 0 dropped), cold weights (1 GiB ring,
// DRAM-bound), Qwen4 shapes x {i8, i4} x R = 1..8: baseline dyn_dq_gemv_{i8,i4} vs forced TGX / XR / XRN vs the routed
// auto path. Informational.
uint32_t g_bench_cycles = 8;
void test_bench_tgx() {
    std::printf("\n-- bench_tgx: baseline vs P6O TGX / XR / XRN vs routed (auto), R = 1..8, paired ABBA x%u (cycle 0 dropped); "
                "log macmon alongside --\n", g_bench_cycles);
    bool ok = true;
    const DqOpts saved = DK().opts();
    DqOpts on = saved;
    on.p6o_dq_gemv_tgx = true;
    DK().set_opts(on);
    for (uint32_t bits : {8u, 4u}) {
        std::string line;
        std::vector<DqKernel> ks = {dq_gemv_kernel(bits)};
        for (uint32_t v : {kDqGemvP6oTgx, kDqGemvP6oXr, kDqGemvP6oXrn})
            for (uint32_t R = 3; R <= 8; ++R) ks.push_back(dq_gemv_p6o_kernel(v, bits, R));
        for (const DqKernel k : ks) {
            MetalPipeline p;
            const bool have = DK().pipeline(k, &p).ok();
            ok &= have;
            line += std::string(" | ") + dq_kernel_name(k) + " " + std::to_string(have ? p.max_threads_per_threadgroup : 0u);
        }
        note("%s maxTotalThreadsPerThreadgroup%s", bits_name(bits), line.c_str());
    }
    const uint64_t ring_bytes = 1024ull << 20;
    Buf big = make_buf(ring_bytes);
    std::memset(big.as<void>(), 0x5A, size_t(ring_bytes));
    const uint32_t G = 128, kMaxK = 4096, kMaxN = 8192;
    Buf xt = upload_vec(rand_vec(size_t(8) * kMaxK, 11, 4.0));
    Buf y = make_buf(uint64_t(8) * kMaxN * 4);
    Buf part = make_buf(uint64_t(8) * 8 * kMaxN * 4);
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048}};
    std::printf("  [N, K]        bits S Q LG rpt TGs | R | base us |  TGX us  x/base |   XR us  x/base |  XRN us  x/base |"
                "  auto us  x/base | routed\n");
    for (uint32_t bits : {8u, 4u}) {
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            const uint64_t per = align_up(wb, 16384) + align_up(sb, 16384);
            const uint32_t copies = uint32_t(std::max<uint64_t>(1, ring_bytes / per));
            const uint32_t iters = std::min<uint32_t>(copies, 64u);
            const uint32_t S = dq_gemv_split_k(N, K, bits), Q = dq_gemv_sg_split(N, K, bits, S);
            const uint32_t LG = dq_gemv_lanes_per_row(dq_gemv_chunks_per_row(K, bits) / S / Q);
            const uint32_t rpt = dq_gemv_rows_per_tg(K, bits, S, Q);
            auto weight = [&](uint32_t c) {
                DqWeight w;
                w.q = big.at(uint64_t(c) * per, wb);
                w.scales = big.at(uint64_t(c) * per + align_up(wb, 16384), sb);
                w.n = N;
                w.k = K;
                w.bits = bits;
                w.group_size = G;
                return w;
            };
            for (uint32_t R = 1; R <= 8; ++R) {
                // variants (p6o codes): R >= 3: base, TGX, XR, XRN, auto; R <= 2: base, auto.
                std::vector<uint32_t> codes = {kDqGemvP6oBase};
                if (R >= 3) codes.insert(codes.end(), {kDqGemvP6oTgx, kDqGemvP6oXr, kDqGemvP6oXrn});
                codes.push_back(kDqGemvP6oAuto);
                const uint32_t nv = uint32_t(codes.size());
                auto run = [&](uint32_t v) -> double {
                    auto enc = [&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < iters; ++i) {
                            DqGemvArgs g;
                            g.w = weight(i % copies);
                            g.xt = xt.at(0, uint64_t(R) * K * 4);
                            g.y = y.at(0, uint64_t(R) * N * 2);
                            g.part = part.view();
                            g.rows = R;
                            g.p6o = codes[v];
                            const Status st = DK().gemv(s, g);
                            if (!st.ok()) return st;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    };
                    return time_frame(enc, iters, &ok);
                };
                for (uint32_t v = 0; v < nv; ++v) run(v);  // warm-up (pipelines, residency)
                const AbRes r = abba(nv, g_bench_cycles, run);
                const double base = r.med[0];
                const uint32_t rv = DK().gemv_p6o(bits, R, N, K);
                char cols[256];
                if (R >= 3) {
                    std::snprintf(cols, sizeof cols, "%7.2f %6.3fx | %7.2f %6.3fx | %7.2f %6.3fx", r.med[1], base / r.med[1],
                                  r.med[2], base / r.med[2], r.med[3], base / r.med[3]);
                } else {
                    std::snprintf(cols, sizeof cols, "      -       - |       -       - |       -       -");
                }
                std::printf("  [P6O] [%4u,%4u] %s %u %u %u %3u %3u | %u | %7.2f | %s | %7.2f %6.3fx | %s\n", N, K,
                            bits_name(bits), S, Q, LG, rpt, ((N + rpt - 1) / rpt) * S, R, base, cols, r.med[nv - 1],
                            base / r.med[nv - 1], p6o_name(rv));
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_tgx dispatches completed (timings are informational)");
}

// =====================================================================================================================
// P6P: dyn_dq_gemm_nax_bm128_{i8,i4} — BM = 128 x BN = 64, 8 simdgroups (256 threads), DQ_A_BF16 only.
// =====================================================================================================================
// Direct dispatch of the bm128 tile or the production 64 x 64 tile (P6H + P6K on) with the host's threadgroup sizing.
void p6p_dispatch(MetalCommandStream& s, const MetalPipeline& mp, bool bm128, const DqNaxParams& p,
                  const BufferView* bufs) {
    const uint32_t kg = p.K / p.G;
    if (bm128) {
        s.dispatch_threadgroups(mp, (p.N + kDqNaxBN - 1) / kDqNaxBN, (p.M + kDqNaxBm128 - 1) / kDqNaxBm128, 1u,
                                kDqNaxBm128Threads, 1u, 1u, bufs, 7u, &p, sizeof(p), dq_nax_bm128_tg_bytes(kg));
    } else {
        s.dispatch_threadgroups(mp, (p.N + kDqNaxBN - 1) / kDqNaxBN, (p.M + kDqNaxBM - 1) / kDqNaxBM, 1u, kDqNaxThreads,
                                1u, 1u, bufs, 7u, &p, sizeof(p), dq_nax_tg_bytes(false, kDqNaxBM, kg, true));
    }
}

size_t count_diff_u16(const uint16_t* a, const uint16_t* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
    return d;
}

void test_p6p_bm128() {
    std::printf("\n-- p6p_bm128: dyn_dq_gemm_nax_bm128_{i8,i4} (BM=128 x BN=64, 256 threads, Bf16 A) vs FP64 oracle, == 64x64 "
                "(0-bit), 64-row offset invariance, layout probe, routing, DYNAMO_NO_P6P_DQ_NAX_BM128 / _MIN_M --\n");
    MetalPipeline pb[2], p64[2];
    bool have = true;
    for (int i = 0; i < 2; ++i) {
        const uint32_t bits = i == 0 ? 8u : 4u;
        have &= DK().pipeline(dq_nax_bm128_kernel(bits), &pb[i]).ok() && DK().pipeline(dq_nax_kernel(bits), &p64[i]).ok();
    }
    report(have && pb[0].max_threads_per_threadgroup >= kDqNaxBm128Threads &&
               pb[1].max_threads_per_threadgroup >= kDqNaxBm128Threads,
           "bm128 pipelines present; maxTotalThreadsPerThreadgroup i8 %u i4 %u (>= 256)",
           have ? pb[0].max_threads_per_threadgroup : 0u, have ? pb[1].max_threads_per_threadgroup : 0u);
    if (!have) return;

    // (1) 128 x 64 / NSG = 8 destination layout: 32 elements per thread; does dq_nax_check_hoist4 accept it?
    {
        MetalPipeline pr;
        if (!g_gpu->dev->get_pipeline("dyn_dq_nax_bm128_layout_probe", &pr).ok()) {
            report(false, "missing dyn_dq_nax_bm128_layout_probe");
        } else {
            Buf wq = make_buf(128 * 64), xa = make_buf(128 * 128 * 2), out = make_buf(256 * 4 * 4);
            const uint32_t dummy = 0;
            const BufferView b[3] = {wq.view(), xa.view(), out.view()};
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                s.dispatch_threadgroups(pr, 1u, 1u, 1u, 256u, 1u, 1u, b, 3u, &dummy, sizeof(dummy), 0u);
                return Status::Ok();
            });
            uint32_t n_hoist = 0, n_cap32 = 0;
            const uint32_t* o = out.as<uint32_t>();
            for (uint32_t t = 0; t < 256; ++t) {
                n_hoist += o[4 * t] == 1u;
                n_cap32 += o[4 * t + 3] == 32u;
            }
            report(st.ok() && n_cap32 == 256u,
                   "bm128 layout probe: capacity 32 on %u/256 threads (64x64/NSG=4 VGPR budget); dq_nax_check_hoist4 "
                   "accepts %u/256 (t0 cols %u/%u, t31 %u/%u, t32 %u/%u, t255 %u/%u)",
                   n_cap32, n_hoist, o[1], o[2], o[4 * 31 + 1], o[4 * 31 + 2], o[4 * 32 + 1], o[4 * 32 + 2],
                   o[4 * 255 + 1], o[4 * 255 + 2]);
            if (n_hoist != 256u) note("bm128: hoist4 rejected on some threads => scalar TG-table scale loop (correct, slower)");
        }
    }

    // (2) FP64 oracle + bitwise parity with the 64 x 64 tile + 64-row offset invariance (prefix resume on the 64 grid).
    struct Shape {
        uint32_t k, n, G;
    };
    // KG 16 / 32 / 5 / 32 (G = 64), ragged N; KG 35 / 64 exercise the in-kernel device-direct fallback (never routed).
    const Shape shapes[] = {{2048, 200, 128}, {4096, 520, 128}, {640, 136, 128},
                            {2048, 136, 64},  {4480, 72, 128},  {4096, 136, 64}};
    const uint32_t Ms[] = {1u, 127u, 128u, 129u, 255u, 300u};
    constexpr uint32_t Mmax = 300, HC = 2;
    uint64_t seed = 0x6F00;
    for (int bi = 0; bi < 2; ++bi) {
        const uint32_t bits = bi == 0 ? 8u : 4u;
        for (const Shape& sh : shapes) {
            for (bool bf : {false, true}) {
                const uint32_t K = sh.k, N = sh.n, G = sh.G, KG = K / G;
                HostW w = make_w(N, K, bits, G, ++seed, bf);
                if (!w.bf) {  // fp16 subnormal scales (exact hardware fp16 -> fp32 decode)
                    const uint16_t sub[3] = {0x0001, 0x03FF, 0x0155};
                    for (size_t i = 0; i < w.s.size(); i += 7) w.s[i] = sub[(i / 7) % 3];
                }
                DevW d = upload(w);
                const std::vector<float> xf = rand_vec(size_t(Mmax) * K, ++seed, 2.0);
                const std::vector<uint16_t> xb = to_bf(xf);
                const std::vector<float> xr = from_bf(xb);
                const std::vector<uint32_t> ns = all_rows(N);
                const std::vector<double> ref = oracle(w, xr, Mmax, K, ns);
                std::vector<uint16_t> xbp(size_t(Mmax) * (K + 16), 0);
                for (uint32_t m = 0; m < Mmax; ++m)
                    for (uint32_t k = 0; k < K; ++k) xbp[size_t(m) * (K + 16) + k] = xb[size_t(m) * K + k];
                Buf dx = upload_vec(xb), dxp = upload_vec(xbp);
                double rel_f32 = 0.0, rel_bf = 0.0, ratio_bf = 0.0;
                size_t diff = 0;
                bool ran = true, bounds_ok = true;
                for (uint32_t M : Ms) {
                    // 0: BF16 y | 1: FP32 y | 2: residual | 3: strided y | 4: hc_fuse | 5: strided x
                    for (int epi = 0; epi < 6; ++epi) {
                        const uint64_t ybytes = uint64_t(Mmax) * (N + 16) * 4;
                        Buf y[2] = {make_buf(ybytes), make_buf(ybytes)};
                        Buf hc[2] = {make_buf(uint64_t(Mmax) * HC * N * 2), make_buf(uint64_t(Mmax) * HC * N * 2)};
                        Buf inj = make_buf(uint64_t(Mmax) * HC * 2);
                        Rng rr(seed + uint64_t(M) * 8 + uint64_t(epi));
                        for (size_t i = 0; i < ybytes / 2; ++i) {
                            const uint16_t v = epi == 2 ? f2bf(float(rr.sym())) : uint16_t(0x3F80);
                            y[0].as<uint16_t>()[i] = v;
                            y[1].as<uint16_t>()[i] = v;
                        }
                        for (size_t i = 0; i < size_t(Mmax) * HC * N; ++i) {
                            const uint16_t v = f2bf(float(rr.sym()));
                            hc[0].as<uint16_t>()[i] = v;
                            hc[1].as<uint16_t>()[i] = v;
                        }
                        for (size_t i = 0; i < size_t(Mmax) * HC; ++i) inj.as<uint16_t>()[i] = f2bf(float(rr.uni() * 2.0));
                        DqNaxParams p{};
                        p.M = M; p.N = N; p.K = K; p.G = G;
                        p.x_stride = (epi == 5) ? (K + 16) : K;
                        p.y_stride = (epi == 3) ? (N + 16) : N;
                        p.amode = 0u;
                        p.mode = w.bf ? kDqScaleBf16 : 0u;
                        if (epi == 1) p.mode |= kDqModeOutF32;
                        if (epi == 2) p.mode |= kDqModeResidual;
                        if (epi == 4) {
                            p.mode |= kDqModeHcFuse;
                            p.hc_count = HC;
                            p.hc_row_stride = HC * N;
                            p.inj_stride = HC;
                        }
                        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                            for (int v = 0; v < 2; ++v) {  // 0: bm128 | 1: 64 x 64
                                const BufferView bufs[7] = {d.w.q, d.w.scales, (epi == 5 ? dxp : dx).view(), dx.view(),
                                                            y[v].view(), hc[v].view(), inj.view()};
                                p6p_dispatch(s, v == 0 ? pb[bi] : p64[bi], v == 0, p, bufs);
                            }
                            return Status::Ok();
                        });
                        if (!st.ok()) {
                            ran = false;
                            report(false, "p6p_bm128: %s", st.message.c_str());
                            continue;
                        }
                        const std::vector<double> refM(ref.begin(), ref.begin() + size_t(M) * N);
                        if (epi == 1) {
                            rel_f32 = std::max(rel_f32, compare(refM, gather_rows(y[0].as<float>(), M, N, ns)).rel_l2);
                            for (size_t i = 0; i < size_t(M) * N; ++i) diff += y[0].as<uint32_t>()[i] != y[1].as<uint32_t>()[i];
                        } else {
                            const uint32_t ys = p.y_stride;
                            if (epi == 0) {
                                const Err eb = compare(refM, gather_rows_bf(y[0].as<uint16_t>(), M, N, ns));
                                rel_bf = std::max(rel_bf, eb.rel_l2);
                                ratio_bf = std::max(ratio_bf, eb.worst_ratio);
                                for (size_t i = size_t(M) * N; i < size_t(Mmax) * N; ++i)
                                    bounds_ok &= y[0].as<uint16_t>()[i] == 0x3F80;
                            }
                            // Every y element incl. the strided padding / rows >= M (must stay identical: untouched).
                            diff += count_diff_u16(y[0].as<uint16_t>(), y[1].as<uint16_t>(), size_t(Mmax) * ys);
                            if (epi == 3) {
                                for (uint32_t m = 0; m < M; ++m)
                                    for (uint32_t n = N; n < N + 16; ++n)
                                        bounds_ok &= y[0].as<uint16_t>()[size_t(m) * ys + n] == 0x3F80;
                            }
                            if (epi == 4) diff += count_diff_u16(hc[0].as<uint16_t>(), hc[1].as<uint16_t>(), size_t(Mmax) * HC * N);
                        }
                    }
                }
                // 64-row offset invariance: rows [64, 300) of an M = 300 pass == an M = 236 pass on x + 64 rows (FP32).
                size_t off_diff = 0;
                {
                    Buf ya = make_buf(uint64_t(Mmax) * N * 4), yb = make_buf(uint64_t(Mmax) * N * 4);
                    DqNaxParams pa{};
                    pa.M = Mmax; pa.N = N; pa.K = K; pa.G = G; pa.x_stride = K; pa.y_stride = N;
                    pa.mode = kDqModeOutF32 | (w.bf ? kDqScaleBf16 : 0u);
                    DqNaxParams pbp = pa;
                    pbp.M = Mmax - 64;
                    const BufferView xo = dx.at(uint64_t(64) * K * 2, uint64_t(Mmax - 64) * K * 2);
                    const BufferView ba[7] = {d.w.q, d.w.scales, dx.view(), dx.view(), ya.view(), ya.view(), ya.view()};
                    const BufferView bb[7] = {d.w.q, d.w.scales, xo, xo, yb.view(), yb.view(), yb.view()};
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        p6p_dispatch(s, pb[bi], true, pa, ba);
                        p6p_dispatch(s, pb[bi], true, pbp, bb);
                        return Status::Ok();
                    });
                    ran &= st.ok();
                    for (size_t i = 0; i < size_t(Mmax - 64) * N; ++i)
                        off_diff += ya.as<uint32_t>()[size_t(64) * N + i] != yb.as<uint32_t>()[i];
                }
                // BF16 out: one bf16 rounding (<= 2^-8 rel) => per-element ratio + a rel_l2 bound that tolerates the
                // small-sample noise of M = 1 x N = 72 (FP32 out is the tight accuracy gate).
                report(ran && bounds_ok && rel_f32 <= 1e-6 && rel_bf <= 3e-3 && ratio_bf <= 1.0 && diff == 0u &&
                           off_diff == 0u,
                       "bm128 %s G=%-3u [%4u->%3u] KG=%2u %s scales, M=1..300 x 6 epilogues: FP64 rel_l2 f32 %.1e bf16 %.1e "
                       "(max ratio %.2f), == 64x64 (diff=%zu), 64-row offset (diff=%zu), bounds %s",
                       bits_name(bits), G, K, N, KG, bf ? "bf16" : "fp16", rel_f32, rel_bf, ratio_bf, diff, off_diff,
                       bounds_ok ? "ok" : "VIOLATED");
            }
        }
    }

    // (2b) Benchmark-only mode bits are numerically inert: 64x64 BF16-scale fast path == pre-P6P BF16 route
    // (kDqModeP6pNoBf16Fast) and bm128 == bm128 without the swizzle (kDqModeP6pBm128NoSwz), 0-bit, FP32 + BF16 out.
    {
        bool inert = true;
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t bits = bi == 0 ? 8u : 4u;
            for (const Shape& sh : {Shape{2048, 200, 128}, Shape{4096, 520, 128}, Shape{2048, 136, 64}}) {
                const uint32_t K = sh.k, N = sh.n, M = 300;
                HostW w = make_w(N, K, bits, sh.G, 0x6FA0 + bits + K + N, true);
                DevW d = upload(w);
                Buf dx = upload_vec(to_bf(rand_vec(size_t(M) * K, 0x6FB0 + bits, 2.0)));
                for (uint32_t out_mode : {0u, kDqModeOutF32}) {
                    const uint64_t yb = uint64_t(M) * N * 4;
                    Buf y[4] = {make_buf(yb), make_buf(yb), make_buf(yb), make_buf(yb)};
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        for (int v = 0; v < 4; ++v) {
                            DqNaxParams p{};
                            p.M = M; p.N = N; p.K = K; p.G = sh.G; p.x_stride = K; p.y_stride = N;
                            p.mode = kDqScaleBf16 | out_mode | (v == 1 ? kDqModeP6pNoBf16Fast : 0u) |
                                     (v == 3 ? kDqModeP6pBm128NoSwz : 0u);
                            const BufferView bufs[7] = {d.w.q, d.w.scales, dx.view(), dx.view(),
                                                        y[v].view(), y[v].view(), y[v].view()};
                            p6p_dispatch(s, v < 2 ? p64[bi] : pb[bi], v >= 2, p, bufs);
                        }
                        return Status::Ok();
                    });
                    const size_t bytes = size_t(M) * N * (out_mode ? 4u : 2u);
                    inert &= st.ok() && std::memcmp(y[0].as<void>(), y[1].as<void>(), bytes) == 0 &&
                             std::memcmp(y[2].as<void>(), y[3].as<void>(), bytes) == 0 &&
                             std::memcmp(y[0].as<void>(), y[2].as<void>(), bytes) == 0;
                }
            }
        }
        report(inert, "bf16 scales M=300 i8/i4 x 3 shapes x {bf16, f32} out: 64x64 P6P fast == pre-P6P bf16 route "
                      "(kDqModeP6pNoBf16Fast) == bm128 == bm128 no-swizzle (0-bit)");
    }

    // (3) Routing predicate (nax_tile 4-arg) and gemm_nax() end-to-end == the direct dispatches.
    const DqOpts saved = DK().opts();
    {
        DqOpts on = saved;
        on.p6p_dq_nax_bm128 = true;
        on.p6p_dq_nax_bm128_min_m = kDqNaxBm128OptInM;
        on.p6h_dq_nax_opt = true;
        on.p6k_dq_nax_opt = true;
        on.p6f_dq_nax_bm16 = true;
        using NT = DqKernels::NaxTile;
        auto tile = [&](const DqOpts& o, uint32_t rows, uint32_t bits, DqAMode am, uint32_t kg) {
            DK().set_opts(o);
            return DK().nax_tile(rows, bits, am, kg);
        };
        bool r = true;
        for (uint32_t bits : {8u, 4u}) {
            r &= tile(on, 127, bits, DqAMode::Bf16, 16) == NT::T64x64 && tile(on, 128, bits, DqAMode::Bf16, 16) == NT::Bm128;
            r &= tile(on, 4096, bits, DqAMode::Bf16, 32) == NT::Bm128 && tile(on, 4096, bits, DqAMode::Bf16, 33) == NT::T64x64;
            r &= tile(on, 300, bits, DqAMode::Fused, 16) == NT::T64x64 && tile(on, 300, bits, DqAMode::F32, 16) == NT::T64x64;
            r &= tile(on, 16, bits, DqAMode::Bf16, 16) == NT::Bm16;
            DK().set_opts(on);
            r &= DK().nax_tile(300, bits) == NT::T64x64;  // the 2-arg small-M query is unchanged
            DqOpts o = on;
            o.p6p_dq_nax_bm128 = false;
            r &= tile(o, 2048, bits, DqAMode::Bf16, 16) == NT::T64x64;
            o = on;
            o.p6h_dq_nax_opt = false;
            r &= tile(o, 2048, bits, DqAMode::Bf16, 16) == NT::T64x64;
            o = on;
            o.p6k_dq_nax_opt = false;
            r &= tile(o, 2048, bits, DqAMode::Bf16, 16) == NT::T64x64;
            o = on;
            o.p6p_dq_nax_bm128_min_m = 256;
            r &= tile(o, 255, bits, DqAMode::Bf16, 16) == NT::T64x64 && tile(o, 256, bits, DqAMode::Bf16, 16) == NT::Bm128;
            o = on;
            o.p6p_dq_nax_bm128_min_m = kDqNaxBm128MinM;  // the shipped default: never routed, even at M = 2^32 - 1
            r &= tile(o, 0xFFFFFFFFu, bits, DqAMode::Bf16, 16) == NT::T64x64 && tile(o, 4096, bits, DqAMode::Bf16, 16) == NT::T64x64;
        }
        r &= tile(on, 2048, 2, DqAMode::Bf16, 16) == NT::T64x64;
        report(r, "nax_tile(rows, bits, amode, kg): Bm128 iff Bf16 && bits 8|4 && kg <= 32 && rows >= min_m && p6p && p6h && "
                  "p6k (Fused / F32 / i2 / NO_P6H / NO_P6K / NO_P6P -> 64x64; rows <= 16 -> Bm16; 2-arg query unchanged)");

        // gemm_nax(): p6p on == direct bm128, p6p off == direct 64x64 (0-bit), i8 / i4 x fp16 / bf16, ragged M / N.
        const uint32_t K = 2048, N = 200, M = 300;
        bool same = true;
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t bits = bi == 0 ? 8u : 4u;
            for (bool bf : {false, true}) {
                HostW w = make_w(N, K, bits, 128, 0x6F80 + bits + (bf ? 1 : 0), bf);
                DevW d = upload(w);
                Buf dx = upload_vec(to_bf(rand_vec(size_t(M) * K, 0x6F90 + bits, 2.0)));
                Buf yr[2] = {make_buf(uint64_t(M) * N * 2), make_buf(uint64_t(M) * N * 2)};
                Buf yd[2] = {make_buf(uint64_t(M) * N * 2), make_buf(uint64_t(M) * N * 2)};
                for (int v = 0; v < 2; ++v) {  // 0: p6p on | 1: off
                    DqOpts o = on;
                    o.p6p_dq_nax_bm128 = v == 0;
                    DK().set_opts(o);
                    DqNaxParams p{};
                    p.M = M; p.N = N; p.K = K; p.G = 128; p.x_stride = K; p.y_stride = N;
                    p.mode = bf ? kDqScaleBf16 : 0u;
                    const BufferView bufs[7] = {d.w.q, d.w.scales, dx.view(), dx.view(), yd[v].view(), yd[v].view(),
                                                yd[v].view()};
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        DqGemmNaxArgs g;
                        g.w = d.w;
                        g.x = dx.view();
                        g.y = yr[v].view();
                        g.rows = M;
                        g.amode = DqAMode::Bf16;
                        const Status gs = DK().gemm_nax(s, g);
                        if (!gs.ok()) return gs;
                        p6p_dispatch(s, v == 0 ? pb[bi] : p64[bi], v == 0, p, bufs);
                        return Status::Ok();
                    });
                    same &= st.ok() && std::memcmp(yr[v].as<void>(), yd[v].as<void>(), size_t(M) * N * 2) == 0;
                }
                same &= std::memcmp(yr[0].as<void>(), yr[1].as<void>(), size_t(M) * N * 2) == 0;
            }
        }
        report(same, "gemm_nax() Bf16 [2048->200] M=300 i8/i4 fp16/bf16: p6p on == direct bm128, off == direct 64x64, "
                     "on == off (0-bit)");
    }
    DK().set_opts(saved);

    // (4) Env: DYNAMO_NO_P6P_DQ_NAX_BM128 and DYNAMO_P6P_DQ_NAX_BM128_MIN_M (fresh init(dev) parses like production).
    {
        const char* names[2] = {"DYNAMO_NO_P6P_DQ_NAX_BM128", "DYNAMO_P6P_DQ_NAX_BM128_MIN_M"};
        std::string prev[2];
        bool had[2];
        for (int i = 0; i < 2; ++i) {
            const char* v = std::getenv(names[i]);
            had[i] = v != nullptr;
            prev[i] = v ? v : "";
        }
        unsetenv(names[1]);
        setenv(names[0], "1", 1);
        const bool off1 = !dq_opts_from_env().p6p_dq_nax_bm128;
        DqKernels dk_off;
        bool fresh_off = dk_off.init(*g_gpu->dev).ok() && !dk_off.opts().p6p_dq_nax_bm128;
        for (uint32_t bits : {8u, 4u})
            fresh_off &= dk_off.nax_tile(2048, bits, DqAMode::Bf16, 16) == DqKernels::NaxTile::T64x64;
        setenv(names[0], "0", 1);
        const bool on0 = dq_opts_from_env().p6p_dq_nax_bm128;
        unsetenv(names[0]);
        const DqOpts du = dq_opts_from_env();
        const bool onu = du.p6p_dq_nax_bm128 && du.p6p_dq_nax_bm128_min_m == kDqNaxBm128MinM;
        DqKernels dk_def;  // shipped default: the flag is on but min_m = never => 64x64 at every M (opt-in tile)
        bool fresh_on = dk_def.init(*g_gpu->dev).ok();
        for (uint32_t bits : {8u, 4u})
            fresh_on &= dk_def.nax_tile(4096, bits, DqAMode::Bf16, 16) == DqKernels::NaxTile::T64x64;
        setenv(names[1], "128", 1);  // opt in at the spec'd threshold
        DqKernels dk_on;
        fresh_on &= dk_on.init(*g_gpu->dev).ok() && dk_on.opts().p6p_dq_nax_bm128_min_m == kDqNaxBm128OptInM;
        for (uint32_t bits : {8u, 4u})
            fresh_on &= dk_on.nax_tile(128, bits, DqAMode::Bf16, 16) == DqKernels::NaxTile::Bm128 &&
                        dk_on.nax_tile(127, bits, DqAMode::Bf16, 16) == DqKernels::NaxTile::T64x64;
        bool min_ok = true;
        setenv(names[1], "256", 1);
        min_ok &= dq_opts_from_env().p6p_dq_nax_bm128_min_m == 256u;
        DqKernels dk_m;
        min_ok &= dk_m.init(*g_gpu->dev).ok() &&
                  dk_m.nax_tile(255, 8, DqAMode::Bf16, 16) == DqKernels::NaxTile::T64x64 &&
                  dk_m.nax_tile(256, 8, DqAMode::Bf16, 16) == DqKernels::NaxTile::Bm128;
        for (const char* bad_v : {"0", "abc", "12x", ""}) {
            setenv(names[1], bad_v, 1);
            min_ok &= dq_opts_from_env().p6p_dq_nax_bm128_min_m == kDqNaxBm128MinM;
        }
        for (int i = 0; i < 2; ++i) {
            if (had[i]) {
                setenv(names[i], prev[i].c_str(), 1);
            } else {
                unsetenv(names[i]);
            }
        }
        report(off1 && fresh_off && on0 && onu && fresh_on && min_ok,
               "DYNAMO_NO_P6P_DQ_NAX_BM128=1 -> off %d (fresh init(dev) -> 64x64 %d), =0 -> on %d, unset -> on + min_m never %d "
               "(fresh default: 64x64 at M=4096; MIN_M=128 opt-in: 128 -> Bm128, 127 -> 64x64 %d); MIN_M=256 honored, "
               "0 / abc / 12x / '' -> default %d",
               int(off1), int(fresh_off), int(on0), int(onu), int(fresh_on), int(min_ok));
    }
}

// On-demand (`test_kernels_dq bench_p6p [cycles]`): within-process paired ABBA (cycle 0 dropped), production Bf16 A,
// fp16 scales, hot weights: 64 x 64 (P6H + P6K) vs P6P bm128 at M = 128 / 512 / 1024 / 2048, Qwen4 dense shapes.
void test_bench_p6p() {
    std::printf("\n-- bench_p6p: dense NAX Bf16 A, 64x64 (P6K) vs BM=128 x BN=64 (P6P), paired ABBA x%u (cycle 0 dropped); log "
                "macmon alongside --\n", g_bench_cycles);
    bool ok = true;
    MetalPipeline pb[2], p64[2];
    for (int i = 0; i < 2; ++i) {
        const uint32_t bits = i == 0 ? 8u : 4u;
        if (!DK().pipeline(dq_nax_bm128_kernel(bits), &pb[i]).ok() || !DK().pipeline(dq_nax_kernel(bits), &p64[i]).ok()) {
            report(false, "missing dyn_dq_gemm_nax{,_bm128}_%s", bits_name(bits));
            return;
        }
    }
    struct Shape {
        uint32_t k, n;
    };
    const Shape shapes[] = {{2048, 8192}, {2048, 4096}, {4096, 2048}, {2048, 512}};
    const uint32_t Ms[] = {128u, 512u, 1024u, 2048u};
    constexpr uint32_t kMaxM = 2048;
    constexpr uint64_t kRing = 1ull << 30;  // cold: >= 1 GiB of weight + scale copies, rotated per dispatch
    // Variants: 0 = 64x64 (P6H + P6K, production today) | 1 = bm128 (P6P) | 2 = bm128 without the L2 swizzle |
    //           3 = 64x64 NO_P6K (DYNAMO_NO_P6K_DQ_NAX rollback) |
    //           4 = 64x64 with kDqModeP6pNoBf16Fast (bf16 scales only: the exact pre-P6P BF16-scale route).
    constexpr uint32_t kNvMax = 5;
    std::printf("  columns: us per op (median of per-cycle ABBA means) for v0 64x64-P6K | v1 bm128 | v2 bm128-noswz | "
                "v3 64x64-NO_P6K | [bf16s] v4 64x64 pre-P6P bf16 route; speedups vs v0 (min..max spread across cycles)\n");
    for (int temp = 0; temp < 2; ++temp) {  // 0: hot (one weight copy) | 1: cold (1 GiB ring)
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t bits = bi == 0 ? 8u : 4u;
            for (int sbf = 0; sbf < 2; ++sbf) {  // 0: fp16 scales | 1: bf16 scales
                const uint32_t kNv = sbf ? 5u : 4u;
                double geo[kNvMax] = {0, 0, 0, 0, 0};
                int n_cases = 0;
                for (const Shape& sh : shapes) {
                    const uint32_t K = sh.k, N = sh.n, G = 128u;
                    const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
                    const uint64_t stride = align_up(wb, 16384) + align_up(sb, 16384);
                    const uint32_t copies = temp == 0 ? 1u : uint32_t(std::max<uint64_t>(2, (kRing + stride - 1) / stride));
                    Buf big = make_buf(stride * copies);
                    std::memset(big.as<void>(), 0x5A, size_t(stride * copies));
                    for (uint32_t c = 0; c < copies; ++c) {
                        uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * stride + align_up(wb, 16384));
                        for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = sbf ? uint16_t(0x3C00) : uint16_t(0x2C00);
                    }
                    Buf dx = upload_vec(to_bf(rand_vec(size_t(kMaxM) * K, 5, 2.0)));
                    Buf y = make_buf(uint64_t(kMaxM) * N * 2);
                    uint32_t ring = 0;
                    for (uint32_t M : Ms) {
                        const uint32_t iters = M <= 512u ? 16u : 8u;
                        DqNaxParams p0{};
                        p0.M = M; p0.N = N; p0.K = K; p0.G = G; p0.x_stride = K; p0.y_stride = N;
                        p0.mode = sbf ? kDqScaleBf16 : 0u;
                        auto run_v = [&](uint32_t v) -> double {
                            DqNaxParams p = p0;
                            if (v == 2) p.mode |= kDqModeP6pBm128NoSwz;
                            if (v == 3) p.mode |= kDqModeNoP6kOpt;
                            if (v == 4) p.mode |= kDqModeP6pNoBf16Fast;
                            const bool b128 = v == 1 || v == 2;
                            auto enc = [&](MetalCommandStream& s) -> Status {
                                for (uint32_t i = 0; i < iters; ++i) {
                                    const uint64_t off = uint64_t(ring++ % copies) * stride;
                                    const BufferView bufs[7] = {big.at(off, wb), big.at(off + align_up(wb, 16384), sb),
                                                                dx.view(), dx.view(), y.view(), y.view(), y.view()};
                                    p6p_dispatch(s, b128 ? pb[bi] : p64[bi], b128, p, bufs);
                                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                                }
                                return Status::Ok();
                            };
                            return time_frame(enc, iters, &ok);
                        };
                        for (uint32_t v = 0; v < kNv; ++v) run_v(v);  // warm-up (pipelines, residency)
                        const AbRes r = abba(kNv, g_bench_cycles, run_v);
                        ++n_cases;
                        for (uint32_t v = 1; v < kNv; ++v) geo[v] += std::log(r.med[0] / r.med[v]);
                        char v4[64] = "";
                        if (sbf) {
                            std::snprintf(v4, sizeof v4, " | pre-P6P %7.1f (P6P fast %.3fx)", r.med[4], r.med[4] / r.med[0]);
                        }
                        std::printf("  [P6P %s %s %s] [%4u->%4u] M=%4u | %7.1f | %7.1f %.3fx (%.3f..%.3f) | %7.1f %.3fx | "
                                    "%7.1f %.3fx%s | v0 %.2f TOPS\n",
                                    temp ? "cold" : "hot ", bits_name(bits), sbf ? "bf16s" : "fp16s", K, N, M, r.med[0],
                                    r.med[1], r.med[0] / r.med[1], r.lo[0] / r.hi[1], r.hi[0] / r.lo[1], r.med[2],
                                    r.med[0] / r.med[2], r.med[3], r.med[0] / r.med[3], v4,
                                    2.0 * M * N * K * 1e-6 / r.med[0]);
                    }
                }
                char g4[64] = "";
                if (sbf) std::snprintf(g4, sizeof g4, " | P6P bf16 fast vs pre-P6P %.4fx", 1.0 / std::exp(geo[4] / n_cases));
                std::printf("  [P6P GEOMEAN %s %s %s, %d cases] bm128 %.4fx | bm128-noswz %.4fx | 64x64 P6K vs NO_P6K "
                            "%.4fx%s\n",
                            temp ? "cold" : "hot", bits_name(bits), sbf ? "bf16s" : "fp16s", n_cases,
                            std::exp(geo[1] / n_cases), std::exp(geo[2] / n_cases), 1.0 / std::exp(geo[3] / n_cases), g4);
            }
        }
    }
    report(ok, "bench_p6p dispatches completed (timings are informational)");
}

// P6P GDN-out & GEMV optimizations: DYNAMO_NO_P6P_GDN_OUT rollback, gemv_p6p_route(), 0-bit rows-exactness R=1..8
// across FP16/BF16 scales, Qwen4 + edge shapes, all epilogues, and linear() rollback parity.
void test_p6p_gdn_out() {
    std::printf("\n-- p6p_gdn_out: DYNAMO_NO_P6P_GDN_OUT, gemv_p6p_route(), 0-bit R=1..8 parity (fp16/bf16 scales) --\n");
    const DqOpts saved = DK().opts();
    struct Shape { uint32_t n, k; };
    const Shape qshapes[] = {{8192, 2048}, {2048, 4096}, {6144, 2048}, {4096, 2048}, {2048, 2048}};
    {
        const char* prev = std::getenv("DYNAMO_NO_P6P_GDN_OUT");
        const std::string prev_s = prev ? prev : "";
        const bool had = prev != nullptr;
        setenv("DYNAMO_NO_P6P_GDN_OUT", "1", 1);
        const bool off1 = !dq_opts_from_env().p6p_gdn_out;
        DqKernels dk_off;
        const bool init_ok = dk_off.init(*g_gpu->dev).ok();
        bool off_ok = init_ok && !dk_off.opts().p6p_gdn_out;
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : qshapes) {
                const uint32_t S = dq_gemv_split_k(sh.n, sh.k, bits), Q = dq_gemv_sg_split(sh.n, sh.k, bits, S);
                for (uint32_t R = 1; R <= 8; ++R) {
                    const auto rt = dk_off.gemv_p6p_route(bits, R, sh.n, sh.k, S);
                    const uint32_t want_p6o = R >= 3 ? dq_gemv_p6o_route(bits, R, Q) : kDqGemvP6oBase;
                    off_ok &= (want_p6o == kDqGemvP6oBase) ? !rt.exact_r : (rt.exact_r && rt.kernel == dq_gemv_p6o_kernel(want_p6o, bits, R));
                }
            }
        }
        setenv("DYNAMO_NO_P6P_GDN_OUT", "0", 1);
        const bool on0 = dq_opts_from_env().p6p_gdn_out;
        unsetenv("DYNAMO_NO_P6P_GDN_OUT");
        const bool onu = dq_opts_from_env().p6p_gdn_out;
        if (had) setenv("DYNAMO_NO_P6P_GDN_OUT", prev_s.c_str(), 1);
        report(off1 && off_ok && on0 && onu,
               "dq_opts_from_env: DYNAMO_NO_P6P_GDN_OUT=1 -> off %d (fresh init: pre-P6P routing %d), =0 -> on %d, unset -> on %d",
               int(off1), int(off_ok), int(on0), int(onu));
    }

    // Check gemv_p6p_route() expected kernels on Qwen4 shapes + P6O rollback isolation + i2/R>8 fallback.
    {
        DqOpts on = saved;
        on.p6p_gdn_out = true;
        on.p6o_dq_gemv_tgx = true;
        DK().set_opts(on);
        bool r_ok = true;
        r_ok &= DK().gemv_p6p_route(8, 1, 8192, 2048).kernel == DqKernel::GemvXru2R1I8;
        r_ok &= DK().gemv_p6p_route(8, 1, 6144, 2048).kernel == DqKernel::GemvXru2R1I8;
        r_ok &= DK().gemv_p6p_route(8, 1, 2048, 4096).kernel == DqKernel::GemvXru2R1I8;
        r_ok &= DK().gemv_p6p_route(8, 1, 2048, 2048).kernel == DqKernel::GemvXrR1I8;
        r_ok &= DK().gemv_p6p_route(8, 2, 8192, 2048).kernel == DqKernel::GemvXrR2I8;
        r_ok &= DK().gemv_p6p_route(8, 2, 6144, 2048).kernel == DqKernel::GemvXru2R2I8;
        r_ok &= DK().gemv_p6p_route(8, 2, 2048, 4096).kernel == DqKernel::GemvXrnu2R2I8;
        r_ok &= DK().gemv_p6p_route(8, 2, 2048, 2048).kernel == DqKernel::GemvXrR2I8;
        r_ok &= DK().gemv_p6p_route(8, 3, 8192, 2048).kernel == DqKernel::GemvXrnR3I8;
        r_ok &= DK().gemv_p6p_route(8, 3, 6144, 2048).kernel == DqKernel::GemvXru2R3I8;
        r_ok &= DK().gemv_p6p_route(8, 3, 2048, 4096).kernel == DqKernel::GemvI8;
        r_ok &= DK().gemv_p6p_route(8, 3, 2048, 2048).kernel == DqKernel::GemvXrR3I8;
        r_ok &= DK().gemv_p6p_route(8, 4, 8192, 2048).kernel == DqKernel::GemvXrnR4I8;
        r_ok &= DK().gemv_p6p_route(8, 4, 6144, 2048).kernel == DqKernel::GemvXrnR4I8;
        r_ok &= DK().gemv_p6p_route(8, 4, 4096, 2048).kernel == DqKernel::GemvXrR4I8;
        r_ok &= DK().gemv_p6p_route(8, 4, 2048, 4096).kernel == DqKernel::GemvXrR4I8;
        r_ok &= DK().gemv_p6p_route(4, 1, 2048, 4096).kernel == DqKernel::GemvXrnR1I4;
        r_ok &= DK().gemv_p6p_route(4, 2, 2048, 4096).kernel == DqKernel::GemvXrnR2I4;
        r_ok &= !DK().gemv_p6p_route(2, 1, 2048, 2048).exact_r;
        r_ok &= !DK().gemv_p6p_route(8, 9, 2048, 2048).exact_r;
        // With p6o off and p6p on, gemv_p6o() stays kDqGemvP6oBase while R=1..2 still use P6P and R=3..8 use base.
        DqOpts p6o_off = on;
        p6o_off.p6o_dq_gemv_tgx = false;
        DK().set_opts(p6o_off);
        r_ok &= DK().gemv_p6o(8, 4, 8192, 2048) == kDqGemvP6oBase;
        r_ok &= DK().gemv_p6p_route(8, 1, 2048, 4096).kernel == DqKernel::GemvXru2R1I8;
        r_ok &= !DK().gemv_p6p_route(8, 4, 8192, 2048).exact_r;
        report(r_ok, "gemv_p6p_route(): Qwen4 i8/i4 R=1..8 routes verified + P6O isolation + i2/R>8 fallback");
    }

    // 0-bit verification: p6p_gdn_out=true R=1..8 == p6p_gdn_out=false R=1..8 == 1-row baseline across Qwen4 & edge shapes,
    // FP16 & BF16 scales, G=64/128, all 4 epilogue modes, and forced split_k.
    {
        const Shape eshapes[] = {{1000, 2048}, {200, 384}, {16, 128}, {128, 10240}, {2050, 1024}};
        uint64_t seed = 0x884422;
        uint32_t cases = 0, cmps = 0;
        bool all_ok = true;
        auto check_shape = [&](uint32_t bits, uint32_t N, uint32_t K, uint32_t G, bool bf, uint32_t sk,
                               bool all_modes) {
            HostW w = make_w(N, K, bits, G, ++seed, bf);
            DevW d = upload(w);
            Buf xt = upload_vec(rand_vec(size_t(8) * K, ++seed, 8.0));
            const uint32_t S = sk == 0 ? dq_gemv_split_k(N, K, bits) : sk;
            for (TgxMode m : {TgxMode::Plain, TgxMode::OutF32, TgxMode::Residual, TgxMode::HcFuse}) {
                if (!all_modes && m != TgxMode::Plain && m != TgxMode::Residual) continue;
                const uint64_t esz = m == TgxMode::OutF32 ? 4 : 2, rb = uint64_t(N) * esz;
                const uint64_t hb = uint64_t(kTgxHc) * N * 2;
                Buf part = make_buf(uint64_t(S) * 8 * N * 4);
                Buf yref = make_buf(8 * rb), y0 = make_buf(8 * rb), y_on = make_buf(8 * rb), y_off = make_buf(8 * rb);
                Buf hxref = make_buf(m == TgxMode::HcFuse ? 8 * hb : 16);
                Buf hx0 = make_buf(m == TgxMode::HcFuse ? 8 * hb : 16);
                Buf hx_on = make_buf(m == TgxMode::HcFuse ? 8 * hb : 16);
                Buf hx_off = make_buf(m == TgxMode::HcFuse ? 8 * hb : 16);
                Buf hinj = make_buf(8 * kTgxHc * 2);
                Rng rr(++seed);
                if (m == TgxMode::Residual || m == TgxMode::HcFuse) {
                    for (uint64_t i = 0; i < 8 * N; ++i) y0.as<uint16_t>()[i] = f2bf(float(rr.sym()));
                } else {
                    std::memset(y0.as<void>(), 0xA5, size_t(8 * rb));
                }
                if (m == TgxMode::HcFuse) {
                    for (uint64_t i = 0; i < 8 * hb / 2; ++i) hx0.as<uint16_t>()[i] = f2bf(float(rr.sym()));
                    for (uint32_t i = 0; i < 8 * kTgxHc; ++i) hinj.as<uint16_t>()[i] = f2bf(float(rr.uni() * 2.0));
                }
                auto reset = [&](const Buf& yb, const Buf& hb_buf) {
                    std::memcpy(yb.as<void>(), y0.as<void>(), size_t(8 * rb));
                    if (m == TgxMode::HcFuse) std::memcpy(hb_buf.as<void>(), hx0.as<void>(), size_t(8 * hb));
                };
                reset(yref, hxref);
                DqOpts off = saved;
                off.p6o_dq_gemv_tgx = true;
                off.p6p_gdn_out = false;
                DqOpts on = saved;
                on.p6o_dq_gemv_tgx = true;
                on.p6p_gdn_out = true;
                DK().set_opts(off);
                const Status rst = run_frame([&](MetalCommandStream& s) -> Status {
                    for (uint32_t t = 0; t < 8; ++t) {
                        const Status st = tgx_gemv(s, d, xt, yref, part, hxref, hinj, m, t, 1, sk, kDqGemvP6oBase);
                        if (!st.ok()) return st;
                        if (S > 1) s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                });
                all_ok &= rst.ok();
                for (uint32_t R = 1; R <= 8; ++R) {
                    reset(y_on, hx_on);
                    reset(y_off, hx_off);
                    DK().set_opts(on);
                    const Status s_on = run_frame([&](MetalCommandStream& s) -> Status {
                        return tgx_gemv(s, d, xt, y_on, part, hx_on, hinj, m, 0, R, sk, kDqGemvP6oAuto);
                    });
                    DK().set_opts(off);
                    const Status s_off = run_frame([&](MetalCommandStream& s) -> Status {
                        return tgx_gemv(s, d, xt, y_off, part, hx_off, hinj, m, 0, R, sk, kDqGemvP6oAuto);
                    });
                    bool same = s_on.ok() && s_off.ok() &&
                                std::memcmp(y_on.as<void>(), yref.as<void>(), size_t(R * rb)) == 0 &&
                                std::memcmp(y_on.as<void>(), y_off.as<void>(), size_t(8 * rb)) == 0 &&
                                std::memcmp(y_on.as<uint8_t>() + R * rb, y0.as<uint8_t>() + R * rb,
                                            size_t((8 - R) * rb)) == 0;
                    if (m == TgxMode::HcFuse) {
                        same = same && std::memcmp(hx_on.as<void>(), hxref.as<void>(), size_t(R * hb)) == 0 &&
                               std::memcmp(hx_on.as<void>(), hx_off.as<void>(), size_t(8 * hb)) == 0 &&
                               std::memcmp(hx_on.as<uint8_t>() + R * hb, hx0.as<uint8_t>() + R * hb,
                                           size_t((8 - R) * hb)) == 0;
                    }
                    if (!same && all_ok) {
                        std::printf("  [FAIL] p6p_gdn_out parity bits=%u [%u,%u] G=%u bf=%d S=%u mode=%s R=%u\n",
                                    bits, N, K, G, int(bf), S, tgx_mode_name(m), R);
                    }
                    all_ok &= same;
                    ++cmps;
                }
                ++cases;
            }
        };
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : qshapes) {
                for (bool bf : {false, true}) check_shape(bits, sh.n, sh.k, 128u, bf, 0u, true);
            }
            for (const Shape& sh : eshapes) {
                for (uint32_t G : {128u, 64u}) {
                    if (sh.k % G != 0) continue;
                    const uint32_t cpr = dq_gemv_chunks_per_row(sh.k, bits);
                    check_shape(bits, sh.n, sh.k, G, (seed % 2) == 0, 0u, true);
                    for (uint32_t sk : {1u, 2u, 4u}) {
                        if (cpr % sk == 0) check_shape(bits, sh.n, sh.k, G, (seed % 2) == 0, sk, false);
                    }
                }
            }
        }
        report(all_ok, "p6p_gdn_out: %u cases, %u R=1..8 dispatches 0-bit == rollback == 1-row baseline (fp16/bf16)",
               cases, cmps);
    }

    // linear() StrictGemv R=1..8 rollback parity (p6p_gdn_out on == off, 0-bit).
    {
        bool lin_ok = true;
        uint64_t seed = 0x771133;
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : {Shape{2048, 4096}, Shape{8192, 2048}}) {
                HostW w = make_w(sh.n, sh.k, bits, 128, ++seed, bits == 4);
                DevW d = upload(w);
                HostSigns hs = make_signs(1, sh.k, ++seed);
                Buf dbits = upload_vec(hs.bits);
                Buf x = upload_vec(to_bf(rand_vec(size_t(8) * sh.k, ++seed, 2.0)));
                Buf y_on = make_buf(uint64_t(8) * sh.n * 2), y_off = make_buf(uint64_t(8) * sh.n * 2);
                Buf ws = make_buf(DqKernels::workspace_bytes(8, sh.k, sh.n, bits));
                for (uint32_t R = 1; R <= 8; ++R) {
                    DqOpts o = saved;
                    o.p6o_dq_gemv_tgx = true;
                    o.p6p_gdn_out = true;
                    DK().set_opts(o);
                    const Status s1 = run_frame([&](MetalCommandStream& s) -> Status {
                        DqLinearArgs a;
                        a.w = d.w; a.x = x.view(); a.signs = dev_signs(hs, &dbits); a.y = y_on.view();
                        a.workspace = ws.view(); a.rows = R;
                        return DK().linear(s, a);
                    });
                    o.p6p_gdn_out = false;
                    DK().set_opts(o);
                    const Status s2 = run_frame([&](MetalCommandStream& s) -> Status {
                        DqLinearArgs a;
                        a.w = d.w; a.x = x.view(); a.signs = dev_signs(hs, &dbits); a.y = y_off.view();
                        a.workspace = ws.view(); a.rows = R;
                        return DK().linear(s, a);
                    });
                    lin_ok &= s1.ok() && s2.ok() && std::memcmp(y_on.as<void>(), y_off.as<void>(), size_t(R) * sh.n * 2) == 0;
                }
            }
        }
        report(lin_ok, "linear() StrictGemv R=1..8: p6p_gdn_out on == off (0-bit)");
    }

    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_p6p_gemv [cycles]`): paired ABBA baseline vs pre-P6P (P6O) vs P6P across the
// Qwen4 shapes {8192x2048, 2048x4096, 6144x2048, 2048x2048}, i8 & i4, R=1..8, FP16 & BF16 scales.
void test_bench_p6p_gemv() {
    std::printf("\n-- bench_p6p_gemv: baseline vs P6O (p6p off) vs P6P (p6p on), Qwen4 shapes, R=1..8, ABBA x%u --\n",
                g_bench_cycles);
    bool ok = true;
    const DqOpts saved = DK().opts();
    const uint64_t ring_bytes = 1024ull << 20;
    Buf big = make_buf(ring_bytes);
    std::memset(big.as<void>(), 0x5A, size_t(ring_bytes));
    const uint32_t G = 128, kMaxK = 4096, kMaxN = 8192;
    Buf xt = upload_vec(rand_vec(size_t(8) * kMaxK, 11, 4.0));
    Buf y = make_buf(uint64_t(8) * kMaxN * 4);
    Buf part = make_buf(uint64_t(8) * 8 * kMaxN * 4);
    struct Shape { uint32_t n, k; };
    const Shape shapes[] = {{8192, 2048}, {2048, 4096}, {6144, 2048}, {2048, 2048}};
    for (bool bf : {false, true}) {
        std::printf("\n  === %s scales ===\n", bf ? "BF16" : "FP16");
        std::printf("  [N, K]       bits | R | base us | P6O us (x/base) | P6P us (x/base, x/P6O) | kernel\n");
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n;
                const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
                const uint64_t per = align_up(wb, 16384) + align_up(sb, 16384);
                const uint32_t copies = uint32_t(std::max<uint64_t>(1, ring_bytes / per));
                const uint32_t iters = std::min<uint32_t>(copies, 64u);
                auto weight = [&](uint32_t c) {
                    DqWeight w;
                    w.q = big.at(uint64_t(c) * per, wb);
                    w.scales = big.at(uint64_t(c) * per + align_up(wb, 16384), sb);
                    w.n = N; w.k = K; w.bits = bits; w.group_size = G; w.scale_bf16 = bf;
                    return w;
                };
                for (uint32_t R = 1; R <= 8; ++R) {
                    auto run = [&](uint32_t vi) -> double {
                        DqOpts o = saved;
                        o.p6o_dq_gemv_tgx = vi >= 1;
                        o.p6p_gdn_out = vi == 2;
                        DK().set_opts(o);
                        auto enc = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < iters; ++i) {
                                DqGemvArgs g;
                                g.w = weight(i % copies);
                                g.xt = xt.at(0, uint64_t(R) * K * 4);
                                g.y = y.at(0, uint64_t(R) * N * 2);
                                g.part = part.view();
                                g.rows = R;
                                const Status st = DK().gemv(s, g);
                                if (!st.ok()) return st;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        return time_frame(enc, iters, &ok);
                    };
                    for (uint32_t vi = 0; vi < 3; ++vi) run(vi);
                    const AbRes r = abba(3, g_bench_cycles, run);
                    DqOpts o_on = saved;
                    o_on.p6o_dq_gemv_tgx = true;
                    o_on.p6p_gdn_out = true;
                    DK().set_opts(o_on);
                    const auto rt = DK().gemv_p6p_route(bits, R, N, K);
                    std::printf("  [%4u,%4u] %s   | %u | %7.2f | %7.2f (%5.3fx) | %7.2f (%5.3fx, %5.3fx) | %s\n",
                                N, K, bits_name(bits), R, r.med[0], r.med[1], r.med[0] / r.med[1],
                                r.med[2], r.med[0] / r.med[2], r.med[1] / r.med[2], dq_kernel_name(rt.kernel));
                }
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_p6p_gemv dispatches completed");
}

// =====================================================================================================================
// P6Q: A8 dense NAX — dyn_dq_gemm_nax_a8_{i8,i4} (TG scale tables, hoisted epilogue, L2 swizzle, cooperative BF16
// store), dyn_dq_gemm_nax_a8_bm16_{i8,i4}, STRICT dyn_dq_wht128_q8_rows; DYNAMO_NO_P6Q_A8_NAX rollback.
// =====================================================================================================================
uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// CPU twin of dyn_dq_wht128_q8_rows on a rotated FP32 x~ [M, K]: s_x = amax / 127, q = clamp(rne(x~ / s_x), +-127).
void cpu_q8(const float* xt, uint32_t M, uint32_t K, std::vector<int8_t>* q, std::vector<float>* sx) {
    q->assign(size_t(M) * K, 0);
    sx->assign(size_t(M) * (K / 128), 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < K / 128; ++b) {
            const float* v = xt + size_t(m) * K + b * 128;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[i]));
            const float s = amax / 127.0f;
            (*sx)[size_t(m) * (K / 128) + b] = s;
            for (uint32_t i = 0; i < 128; ++i) {
                (*q)[size_t(m) * K + b * 128 + i] =
                    s > 0.0f ? int8_t(std::clamp(std::nearbyint(v[i] / s), -127.0f, 127.0f)) : int8_t(0);
            }
        }
    }
}

// LLM-like activations: ~N(0, 1) (Box-Muller) with ~1% outlier channels x 20 (heavy tail).
std::vector<float> llm_act(uint32_t M, uint32_t K, uint64_t seed) {
    Rng r(seed);
    std::vector<float> chan(K);
    for (auto& c : chan) c = r.uni() < 0.01 ? 20.0f : 1.0f;
    std::vector<float> v(size_t(M) * K);
    for (size_t i = 0; i < v.size(); ++i) {
        const double u1 = std::max(r.uni(), 1e-12), u2 = r.uni();
        v[i] = float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)) * chan[i % K];
    }
    return v;
}

DqNaxParams a8_params(const DqWeight& w, uint32_t M, uint32_t mode) {
    DqNaxParams p{};
    p.M = M;
    p.N = w.n;
    p.K = w.k;
    p.G = w.group_size;
    p.x_stride = w.k;
    p.y_stride = w.n;
    p.mode = mode | (w.scale_bf16 ? kDqScaleBf16 : 0u);
    return p;
}

// Direct A8 GEMM dispatch (BM = 64 | 16) with the host's threadgroup sizing; bufs = {w, s, q, s_x, y, hc_x, hc_inj}.
void a8_dispatch(MetalCommandStream& s, const MetalPipeline& mp, uint32_t bm, const DqNaxParams& p,
                 const BufferView* bufs, uint32_t tg_bytes = 0) {
    s.dispatch_threadgroups(mp, cdiv(p.N, kDqNaxBN), cdiv(p.M, bm), 1u, kDqNaxThreads, 1u, 1u, bufs, 7u, &p, sizeof(p),
                            tg_bytes ? tg_bytes : dq_nax_a8_tg_bytes(bm, p.K / p.G, p.G));
}

// Direct quantizer dispatch (q8 NB = nb | legacy prefill nb = 1); bufs = {x, sign bits, q, s_x}.
void q8_dispatch(MetalCommandStream& s, const MetalPipeline& mp, uint32_t nb, const DqRotParams& p,
                 const BufferView* bufs) {
    s.dispatch_threadgroups(mp, cdiv(p.rows * (p.cols / 128), 8 * nb), 1u, 1u, 256u, 1u, 1u, bufs, 4u, &p, sizeof(p), 0u);
}

DqRotParams q8_params(uint32_t M, uint32_t K, const DqSigns& sg, bool x_f32) {
    DqRotParams p;
    p.rows = M;
    p.cols = K;
    p.x_stride = K;
    p.out_stride = K;
    p.sign_mode = sg.mode;
    p.flags = x_f32 ? kDqRotInF32 : 0u;
    p.seed_lo = uint32_t(sg.seed);
    p.seed_hi = uint32_t(sg.seed >> 32);
    return p;
}

bool same_bytes(const Buf& a, const Buf& b, uint64_t bytes) { return std::memcmp(a.as<void>(), b.as<void>(), bytes) == 0; }

void test_p6q_a8() {
    std::printf("\n-- p6q_a8: P6Q A8 dense NAX (64x64 + BM16) == legacy A8 tile (0-bit), STRICT q8 quantizer == CPU (0-bit), "
                "FP64 oracles, DYNAMO_NO_P6Q_A8_NAX --\n");
    const DqOpts saved = DK().opts();
    {
        const char* ev = std::getenv("DYNAMO_NO_P6Q_A8_NAX");
        const bool env_off = ev != nullptr && ev[0] != '\0' && !(ev[0] == '0' && ev[1] == '\0');
        report(saved.p6q_a8_nax == !env_off, "env-initialized DqKernels: p6q_a8_nax = %d (DYNAMO_NO_P6Q_A8_NAX %s)",
               int(saved.p6q_a8_nax), ev ? ev : "unset");
    }
    DqOpts p6q_on = saved;  // the P6Q checks below run with P6Q on regardless of the env (rollback covered in (7))
    p6q_on.p6q_a8_nax = true;
    DK().set_opts(p6q_on);
    // ---------------- (1) int32 destination layout probe: the hoisted epilogue must be the path actually taken ----------------
    {
        MetalPipeline pr;
        if (!g_gpu->dev->get_pipeline("dyn_dq_nax_a8_layout_probe", &pr).ok()) {
            report(false, "missing dyn_dq_nax_a8_layout_probe");
        } else {
            Buf qa = make_buf(128 * 64), wq = make_buf(128 * 64), out = make_buf((128 * 40 + 128 * 10) * 4);
            const uint32_t dummy = 0;
            const BufferView b[3] = {qa.view(), wq.view(), out.view()};
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                s.dispatch_threadgroups(pr, 1u, 1u, 1u, 128u, 1u, 1u, b, 3u, &dummy, sizeof(dummy), 0u);
                return Status::Ok();
            });
            const uint32_t* o = out.as<uint32_t>();
            uint32_t n_hoist = 0;
            std::vector<int> cov(64 * 64, 0), cov16(16 * 64, 0);
            for (uint32_t t = 0; t < 128; ++t) {
                n_hoist += o[40 * t] == 1u;
                const uint32_t cap = std::min(o[40 * t + 7], 32u);
                for (uint32_t i = 0; i < cap; ++i) {
                    const uint32_t rc = o[40 * t + 8 + i], r = rc >> 16, c = rc & 0xFFFFu;
                    if (r < 64 && c < 64) ++cov[r * 64 + c];
                }
                const uint32_t* o16 = o + 128 * 40 + 10 * t;
                for (uint32_t i = 0; i < std::min(o16[0], 8u); ++i) {
                    const uint32_t rc = o16[2 + i], r = rc >> 16, c = rc & 0xFFFFu;
                    if (((o16[1] >> i) & 1u) != 0 && r < 16 && c < 64) ++cov16[r * 64 + c];
                }
            }
            const bool cover = std::all_of(cov.begin(), cov.end(), [](int v) { return v == 1; });
            const bool cover16 = std::all_of(cov16.begin(), cov16.end(), [](int v) { return v == 1; });
            report(st.ok() && n_hoist == 128 && cover && cover16,
                   "a8 int32 CT layout: 64x64 hoist (4-aligned col pairs x 4 rows) on %u/128 threads (cap %u; t0 c_lo %u "
                   "c_hi %u rows %u,%u,%u,%u; t1 rows %u,%u,%u,%u), covers 64x64 once: %s | 16x64 cap %u (t0 elem0 r%u c%u) "
                   "covers once: %s",
                   n_hoist, o[7], o[1], o[2], o[3], o[4], o[5], o[6], o[43], o[44], o[45], o[46], cover ? "yes" : "NO",
                   o[128 * 40], o[128 * 40 + 2] >> 16, o[128 * 40 + 2] & 0xFFFFu, cover16 ? "yes" : "NO");
        }
    }
    MetalPipeline pq8, pi8s;
    const bool have_q8 = DK().pipeline(DqKernel::Wht128Q8Rows, &pq8).ok() &&
                         DK().pipeline(DqKernel::Wht128I8sPrefill, &pi8s).ok();
    if (!have_q8) {
        report(false, "missing dyn_dq_wht128_q8_rows / dyn_dq_wht128_i8s_prefill");
        DK().set_opts(saved);
        return;
    }
    // ---------------- (2a) host: the quantizer's division-free quotient == the IEEE quotient (rint'ed) ----------------
    {
        // r = RN(1/s), q0 = RN(v r), two steps q' = RN(q + fma(-q, s, v) r) (tiny s: on (v 2^64, s 2^64)). Random blocks
        // (s = amax / 127, |v| <= amax) plus adversarial near-ties v = (k + 1/2) s +- a few ulps.
        Rng rng(0x9A8C);
        uint64_t n = 0, quot_diff = 0, q_diff = 0, zero_sign = 0;
        auto check = [&](float v, float s) {
            const float k = s < 0x1p-100f ? 0x1p64f : 1.0f;  // the kernel's exact tiny-s rescale
            const float ss = s * k, vs = v * k;
            const float r = 1.0f / ss;
            const float q0 = vs * r;
            const float q1 = std::fma(std::fma(-q0, ss, vs), r, q0);
            const float qm = std::fma(std::fma(-q1, ss, vs), r, q1);
            const float qd = v / s;
            ++n;
            // Values must match exactly; only the sign of a zero quotient may differ (v = -0: IEEE -0 / s = -0, the fma
            // steps give +0) — irrelevant, char(rint(+-0)) = 0.
            const bool diff = !(qm == qd);
            if (diff && quot_diff == 0) {
                note("first quotient diff: v %a s %a: division-free %a vs IEEE %a", double(v), double(s), double(qm),
                     double(qd));
            }
            quot_diff += diff;
            zero_sign += !diff && fbits(qm) != fbits(qd);
            q_diff += std::clamp(std::nearbyint(qm), -127.0f, 127.0f) != std::clamp(std::nearbyint(qd), -127.0f, 127.0f);
        };
        for (int i = 0; i < (1 << 23); ++i) {
            // 1 in 4 blocks tiny (amax 2^-135 .. 2^-95: s subnormal / below the 2^-100 rescale threshold).
            const float amax = float(std::ldexp(0.5 + rng.uni(), (i & 3) == 0 ? rng.irange(-135, -95) : rng.irange(-30, 30)));
            const float s = amax / 127.0f;
            for (int j = 0; j < 4; ++j) check(float(rng.sym()) * amax, s);
            const float k = float(rng.irange(-127, 126)) + 0.5f;
            float t = k * s;
            for (int u = 0; u < 3; ++u) t = std::nextafter(t, -INFINITY);
            for (int u = 0; u < 7; ++u, t = std::nextafter(t, INFINITY)) check(t, s);
        }
        report(quot_diff == 0 && q_diff == 0,
               "q8 division-free quotient (2-step Markstein): %llu (v, s) pairs incl. near-ties and tiny s: quotient value "
               "diffs %llu (+-0 sign only: %llu), q diffs %llu",
               (unsigned long long)n, (unsigned long long)quot_diff, (unsigned long long)zero_sign,
               (unsigned long long)q_diff);
    }
    // ---------------- (2) STRICT q8 quantizer: q and s_x bit-identical to the CPU reference ----------------
    struct QCase {
        uint32_t M, K, smode;
        bool f32, tiny;  // tiny: FP32 blocks scaled by 1e-26 .. 1e-32 => s_x on both sides of the 2^-100 IEEE guard
    };
    const QCase qcases[] = {{130, 2048, 2, false, false}, {7, 384, 1, false, false}, {33, 4096, 0, true, false},
                            {5, 640, 2, true, false},     {1, 128, 1, false, false}, {4, 640, 1, true, true}};
    for (const QCase& c : qcases) {
        std::vector<float> xf = llm_act(c.M, c.K, 0x9A + c.M + c.K);
        if (c.tiny) {
            const float f[5] = {1e-26f, 1e-28f, 1e-30f, 1e-31f, 1e-32f};
            for (size_t i = 0; i < xf.size(); ++i) xf[i] *= f[(i % c.K) / 128 % 5];
        }
        std::vector<float> xr = xf;
        Buf dx;
        if (c.f32) {
            dx = upload_vec(xf);
        } else {
            const std::vector<uint16_t> xb = to_bf(xf);
            xr = from_bf(xb);
            dx = upload_vec(xb);
        }
        const HostSigns hs = make_signs(c.smode, c.K, 0xC0FFEEull + c.K);
        Buf dbits = upload_vec(hs.bits);
        std::vector<float> xt(size_t(c.M) * c.K);
        for (uint32_t m = 0; m < c.M; ++m) cpu_rotate_row(xr.data() + size_t(m) * c.K, xt.data() + size_t(m) * c.K, c.K, 128, hs);
        std::vector<int8_t> qr;
        std::vector<float> sr;
        cpu_q8(xt.data(), c.M, c.K, &qr, &sr);
        const uint64_t qb = uint64_t(c.M) * c.K, sb = uint64_t(c.M) * (c.K / 128) * 4;
        Buf q = make_buf(qb), sx = make_buf(sb), ql = make_buf(qb), sl = make_buf(sb);
        const DqSigns dsg = dev_signs(hs, &dbits);
        RUN_OK("q8 quantizers", {
            DqI8sArgs a;
            a.x = dx.view();
            a.signs = dsg;
            a.act.q = q.view();
            a.act.s_x = sx.view();
            a.rows = c.M;
            a.cols = c.K;
            a.x_f32 = c.f32;
            const Status st = DK().wht_i8s_prefill(s, a);  // P6Q => dyn_dq_wht128_q8_rows
            if (!st.ok()) return st;
            const DqRotParams p = q8_params(c.M, c.K, dsg, c.f32);
            const BufferView bl[4] = {dx.view(), dsg.mode == 1 ? dbits.view() : dx.view(), ql.view(), sl.view()};
            q8_dispatch(s, pi8s, 1, p, bl);
            return Status::Ok();
        });
        const bool q_eq = std::memcmp(q.as<void>(), qr.data(), size_t(qb)) == 0;
        const bool s_eq = std::memcmp(sx.as<void>(), sr.data(), size_t(sb)) == 0;
        size_t legacy_flips = 0, q_ne = 0;
        int legacy_max = 0;
        for (size_t i = 0; i < size_t(qb); ++i) {
            const int d = std::abs(int(ql.as<int8_t>()[i]) - int(qr[i]));
            legacy_flips += d != 0;
            legacy_max = std::max(legacy_max, d);
            q_ne += q.as<int8_t>()[i] != qr[i];
        }
        float smin = INFINITY;
        for (float v : sr) smin = std::min(smin, v);
        report(q_eq && s_eq && (c.tiny || legacy_max <= 1),
               "q8 M=%3u K=%4u sign_mode %u %s%s: q %s (%zu diffs), s_x %s vs CPU (0-bit; min s_x %.2e) | legacy FAST "
               "i8s: %zu flips (max |dq| %d)",
               c.M, c.K, c.smode, c.f32 ? "FP32" : "BF16", c.tiny ? " tiny" : "", q_eq ? "==" : "!=", q_ne,
               s_eq ? "==" : "!=", double(smin), legacy_flips, legacy_max);
    }
    // ---------------- (3) A8 GEMM: P6Q (+ every benchmark sub-variant) == legacy tile, FP64 own-q oracle ----------------
    struct GCase {
        uint32_t n, k, m, g;
    };
    const GCase gcases[] = {{2048, 2048, 130, 128}, {200, 2048, 130, 128}, {192, 4096, 70, 128},
                            {136, 8192, 64, 128},   {256, 4096, 72, 64},   {320, 2048, 129, 64}};
    for (uint32_t bits : {8u, 4u}) {
        MetalPipeline p64, p16;
        if (!DK().pipeline(dq_nax_a8_kernel(bits), &p64).ok() || !DK().pipeline(dq_nax_a8_bm16_kernel(bits), &p16).ok()) {
            report(false, "missing dyn_dq_gemm_nax_a8{,_bm16}_%s", bits_name(bits));
            continue;
        }
        for (int sbf = 0; sbf < 2; ++sbf) {
            for (const GCase& c : gcases) {
                const uint32_t M = c.m, N = c.n, K = c.k;
                HostW w = make_w(N, K, bits, c.g, 0x6A8 + bits * 7 + N + K + c.g + sbf, sbf != 0);
                DevW d = upload(w);
                const std::vector<float> xf = llm_act(M, K, 0x51 + K + M);
                const std::vector<uint16_t> xb = to_bf(xf);
                Buf dx = upload_vec(xb), dbits = make_buf(16);
                Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4);
                RUN_OK("a8 quant", {
                    DqI8sArgs a;
                    a.x = dx.view();
                    a.act.q = q.view();
                    a.act.s_x = sx.view();
                    a.rows = M;
                    a.cols = K;
                    return DK().wht_i8s_prefill(s, a);
                });
                // Variants (out_f32): 0 legacy | 1 P6Q | 2 no-hoist | 3 runtime KG | 4 swz 0 | 5 swz 2 | 6 swz 4 |
                //                    7 no-hoist + runtime KG.
                constexpr uint32_t kNv = 8;
                const uint32_t modes[kNv] = {kDqModeNoP6qA8, 0u, kDqModeP6qA8NoHoist, kDqModeP6qA8RtKg,
                                             1u << kDqModeP6qA8SwzShift, 3u << kDqModeP6qA8SwzShift,
                                             5u << kDqModeP6qA8SwzShift, kDqModeP6qA8NoHoist | kDqModeP6qA8RtKg};
                const uint64_t yb = uint64_t(M) * N * 4;
                std::vector<Buf> ys;
                for (uint32_t v = 0; v < kNv; ++v) ys.push_back(make_buf(yb));
                RUN_OK("a8 gemm variants", {
                    for (uint32_t v = 0; v < kNv; ++v) {
                        const DqNaxParams p = a8_params(d.w, M, modes[v] | kDqModeOutF32);
                        const BufferView b[7] = {d.w.q, d.w.scales, q.view(), sx.view(), ys[v].view(), ys[v].view(),
                                                 ys[v].view()};
                        a8_dispatch(s, p64, kDqNaxBM, p, b);
                    }
                    return Status::Ok();
                });
                uint32_t n_eq = 0;
                for (uint32_t v = 1; v < kNv; ++v) n_eq += same_bytes(ys[0], ys[v], yb) ? 1u : 0u;
                // FP64 oracle on the quantized activations (exact int32 chunk sums).
                std::vector<double> ref(size_t(M) * N);
                const int8_t* qp = q.as<int8_t>();
                const float* sxp = sx.as<float>();
                const HostW* wp = &w;
                double* rp = ref.data();
                const uint32_t G = c.g, KG = K / G;
                dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
                    for (uint32_t m = 0; m < M; ++m) {
                        double acc = 0;
                        for (uint32_t g = 0; g < KG; ++g) {
                            int64_t cs = 0;
                            for (uint32_t k = g * G; k < (g + 1) * G; ++k)
                                cs += int64_t(wp->q[n * K + k]) * int64_t(qp[size_t(m) * K + k]);
                            acc += double(sxp[size_t(m) * (K / 128) + (g * G) / 128]) * double(wp->scale(uint32_t(n), g)) *
                                   double(cs);
                        }
                        rp[size_t(m) * N + n] = acc;
                    }
                });
                const Err e = compare(ref, std::vector<float>(ys[1].as<float>(), ys[1].as<float>() + size_t(M) * N));
                if (n_eq != kNv - 1) {
                    for (uint32_t v = 1; v < kNv; ++v) {
                        if (!same_bytes(ys[0], ys[v], yb)) note("variant %u differs from legacy", v);
                    }
                }
                report(n_eq == kNv - 1 && e.rel_l2 <= 1e-5,
                       "a8_%s %s G=%3u [%4u->%4u] M=%3u: P6Q / no-hoist / rt-KG / swz 0,2,4 / no-hoist+rt-KG == legacy tile 0-bit: "
                       "%u/%u | vs own-q FP64 oracle rel_l2 %.1e",
                       bits_name(bits), sbf ? "bf16s" : "fp16s", c.g, K, N, M, n_eq, kNv - 1, e.rel_l2);
            }
        }
        // ---------------- (4) epilogues: BF16 (cooperative tile store) / residual / hc_fuse == legacy, 0-bit ----------------
        {
            const uint32_t M = 130, N = 2048, K = 2048, HC = 4;
            HostW w = make_w(N, K, bits, 128, 0xE91 + bits);
            DevW d = upload(w);
            Buf dx = upload_vec(to_bf(llm_act(M, K, 0xE92)));
            Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4);
            RUN_OK("a8 quant (epilogues)", {
                DqI8sArgs a;
                a.x = dx.view();
                a.act.q = q.view();
                a.act.s_x = sx.view();
                a.rows = M;
                a.cols = K;
                return DK().wht_i8s_prefill(s, a);
            });
            const std::vector<uint16_t> y0 = to_bf(rand_vec(size_t(M) * N, 0xE93, 1.0));
            const std::vector<uint16_t> hx0 = to_bf(rand_vec(size_t(M) * HC * N, 0xE94, 1.0));
            const std::vector<uint16_t> inj = to_bf(rand_vec(size_t(M) * HC, 0xE95, 1.0));
            Buf dinj = upload_vec(inj);
            const char* names[3] = {"bf16", "residual", "hc_fuse"};
            for (int ep = 0; ep < 3; ++ep) {
                Buf y[2] = {upload_vec(y0), upload_vec(y0)};
                Buf hx[2] = {upload_vec(hx0), upload_vec(hx0)};
                RUN_OK("a8 epilogues", {
                    for (int v = 0; v < 2; ++v) {
                        DqNaxParams p = a8_params(d.w, M, (v == 0 ? kDqModeNoP6qA8 : 0u) |
                                                              (ep == 1 ? kDqModeResidual : ep == 2 ? kDqModeHcFuse : 0u));
                        p.hc_count = ep == 2 ? HC : 0u;
                        p.hc_row_stride = HC * N;
                        p.inj_stride = HC;
                        const BufferView b[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y[v].view(), hx[v].view(),
                                                 dinj.view()};
                        a8_dispatch(s, p64, kDqNaxBM, p, b);
                    }
                    return Status::Ok();
                });
                const bool eq = same_bytes(y[0], y[1], uint64_t(M) * N * 2) &&
                                same_bytes(hx[0], hx[1], uint64_t(M) * HC * N * 2);
                report(eq, "a8_%s epilogue %-8s [2048->2048] M=130 (interior + edge tiles): P6Q == legacy (y%s) 0-bit",
                       bits_name(bits), names[ep], ep == 2 ? " + hc_x" : "");
            }
        }
        // ---------------- (5) BM16: rows == the 64 x 64 P6Q rows (exact int32 chunks => 0-bit), FP32 + BF16 out ----------------
        struct BCase {
            uint32_t n, k, g;
        };
        // [K, G] = [4096, 64]: KG = 64 => two 32-group windows in the BM16 TG-table path.
        const BCase bcases[] = {{2048, 2048, 128}, {200, 2048, 128}, {200, 4096, 64}};
        for (int sbf = 0; sbf < 2; ++sbf) {
            for (const BCase& bc : bcases) {
                const uint32_t N = bc.n, K = bc.k, Mx = 17;
                HostW w = make_w(N, K, bits, bc.g, 0xB16 + bits + N + K + bc.g + sbf, sbf != 0);
                DevW d = upload(w);
                Buf dx = upload_vec(to_bf(llm_act(Mx, K, 0xB17)));
                Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
                RUN_OK("a8 quant (bm16)", {
                    DqI8sArgs a;
                    a.x = dx.view();
                    a.act.q = q.view();
                    a.act.s_x = sx.view();
                    a.rows = Mx;
                    a.cols = K;
                    return DK().wht_i8s_prefill(s, a);
                });
                uint32_t n_ok = 0, n_cases = 0;
                std::string bad_at;
                for (uint32_t M : {1u, 2u, 5u, 6u, 8u, 11u, 16u, 17u}) {
                    for (int obf = 0; obf < 2; ++obf) {
                        const uint64_t yb = uint64_t(M) * N * (obf ? 2 : 4);
                        Buf y64 = make_buf(yb), y16 = make_buf(yb), yr = make_buf(yb), y16n = make_buf(yb);
                        RUN_OK("a8 bm16", {
                            const DqNaxParams p = a8_params(d.w, M, obf ? 0u : kDqModeOutF32);
                            const DqNaxParams pn = a8_params(d.w, M, (obf ? 0u : kDqModeOutF32) | kDqModeP6qA8RtKg);
                            const BufferView b64[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y64.view(), y64.view(), y64.view()};
                            const BufferView b16[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y16.view(), y16.view(), y16.view()};
                            const BufferView b16n[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y16n.view(), y16n.view(), y16n.view()};
                            a8_dispatch(s, p64, kDqNaxBM, p, b64);
                            a8_dispatch(s, p16, kDqNaxBm16, p, b16);
                            a8_dispatch(s, p16, kDqNaxBm16, pn, b16n);  // BM16 runtime-KG loop
                            DqGemmNaxA8Args g;  // routed: BM16 for M <= 16, else 64 x 64
                            g.w = d.w;
                            g.act.q = q.view();
                            g.act.s_x = sx.view();
                            g.y = yr.view();
                            g.rows = M;
                            g.out_f32 = obf == 0;
                            return DK().gemm_nax_a8(s, g);
                        });
                        ++n_cases;
                        const bool ok = same_bytes(y64, y16, yb) && same_bytes(y64, yr, yb) && same_bytes(y64, y16n, yb) &&
                                        DK().nax_a8_tile(M, bits) == (M <= 16 ? DqKernels::NaxTile::Bm16
                                                                               : DqKernels::NaxTile::T64x64);
                        n_ok += ok ? 1u : 0u;
                        if (!ok) bad_at += " M=" + std::to_string(M) + (obf ? "/bf16" : "/f32");
                    }
                }
                report(n_ok == n_cases, "a8_bm16_%s %s G=%3u [%4u->%4u] M = 1..17: bm16 (+ rt-KG) == 64x64 P6Q rows 0-bit, "
                       "routed tile ok: %u/%u%s", bits_name(bits), sbf ? "bf16s" : "fp16s", bc.g, K, N, n_ok, n_cases,
                       bad_at.c_str());
            }
        }
    }
    // ---------------- (6) accuracy vs the FP32-activation reference (lossy A8; target rel_l2 < 1e-2) ----------------
    for (uint32_t bits : {8u, 4u}) {
        for (uint32_t K : {2048u, 4096u}) {
            const uint32_t M = 128, N = 2048;
            HostW w = make_w(N, K, bits, 128, 0xACC + bits + K);
            DevW d = upload(w);
            const std::vector<float> xf = llm_act(M, K, 0xACD + K);
            const std::vector<uint16_t> xb = to_bf(xf);
            const std::vector<float> xr = from_bf(xb);
            const HostSigns hs = make_signs(1, K, 0x5167 + K);
            Buf dbits = upload_vec(hs.bits), dx = upload_vec(xb);
            std::vector<float> xt(size_t(M) * K), xa(xt.size());
            for (uint32_t m = 0; m < M; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
            for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
            Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4), y = make_buf(uint64_t(M) * N * 4);
            RUN_OK("a8 accuracy", {
                DqI8sArgs a;
                a.x = dx.view();
                a.signs = dev_signs(hs, &dbits);
                a.act.q = q.view();
                a.act.s_x = sx.view();
                a.rows = M;
                a.cols = K;
                Status st = DK().wht_i8s_prefill(s, a);
                if (!st.ok()) return st;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                DqGemmNaxA8Args g;
                g.w = d.w;
                g.act = a.act;
                g.y = y.view();
                g.rows = M;
                g.out_f32 = true;
                return DK().gemm_nax_a8(s, g);
            });
            const std::vector<double> ref = oracle(w, xt, M, K, all_rows(N));
            const Err e = compare(ref, std::vector<float>(y.as<float>(), y.as<float>() + size_t(M) * N));
            const std::vector<double> ref_bf = oracle(w, xa, M, K, all_rows(N));
            std::vector<float> bfo(ref_bf.begin(), ref_bf.end());
            const Err eb = compare(ref, bfo);
            report(e.rel_l2 < 1e-2, "a8_%s [%u->%u] M=%u LLM-like (1%% x20 outlier channels): rel L2 vs FP32-activation "
                   "reference %.2e (< 1e-2) | BF16-activation NAX for comparison %.2e", bits_name(bits), K, N, M,
                   e.rel_l2, eb.rel_l2);
        }
    }
    // ---------------- (7) options: env parse, programmatic rollback == legacy kernels, DqAMode::Int8, route() ----------------
    {
        const char* prev = std::getenv("DYNAMO_NO_P6Q_A8_NAX");
        const std::string prev_s = prev ? prev : "";
        unsetenv("DYNAMO_NO_P6Q_A8_NAX");
        const bool def_on = dq_opts_from_env().p6q_a8_nax;
        setenv("DYNAMO_NO_P6Q_A8_NAX", "1", 1);
        const bool one_off = !dq_opts_from_env().p6q_a8_nax;
        setenv("DYNAMO_NO_P6Q_A8_NAX", "0", 1);
        const bool zero_on = dq_opts_from_env().p6q_a8_nax;
        if (prev) {
            setenv("DYNAMO_NO_P6Q_A8_NAX", prev_s.c_str(), 1);
        } else {
            unsetenv("DYNAMO_NO_P6Q_A8_NAX");
        }
        report(def_on && one_off && zero_on && DqOpts{}.p6q_a8_nax && !DqOpts{}.a8_prefill,
               "DYNAMO_NO_P6Q_A8_NAX: unset -> p6q on, =1 -> off, =0 -> on; DqOpts defaults p6q on, a8_prefill off (opt-in)");
        // Rollback (programmatic) == the legacy kernels, bit for bit; P6Q default == DqAMode::Int8 via gemm_nax().
        const uint32_t M = 130, N = 640, K = 2048;
        bool ok = true;
        std::string why;
        for (uint32_t bits : {8u, 4u}) {
            HostW w = make_w(N, K, bits, 128, 0x7B + bits);
            DevW d = upload(w);
            Buf dx = upload_vec(to_bf(llm_act(M, K, 0x7C)));
            const uint64_t qb = uint64_t(M) * K, sb = uint64_t(M) * (K / 128) * 4, yb = uint64_t(M) * N * 2;
            Buf qp = make_buf(qb), sp = make_buf(sb), qr = make_buf(qb), sr = make_buf(sb), ql = make_buf(qb), sl = make_buf(sb);
            for (uint32_t rows : {M, 12u}) {
                Buf yp = make_buf(yb), yi = make_buf(yb), yr = make_buf(yb), yl = make_buf(yb);
                DqKernels::NaxTile t_on = DqKernels::NaxTile::T64x64, t_off = DqKernels::NaxTile::Bm16;
                auto quant = [&](const Buf& q, const Buf& sx) {
                    return [&, qv = q.view(), sv = sx.view()](MetalCommandStream& s) -> Status {
                        DqI8sArgs a;
                        a.x = dx.view();
                        a.act.q = qv;
                        a.act.s_x = sv;
                        a.rows = M;
                        a.cols = K;
                        return DK().wht_i8s_prefill(s, a);
                    };
                };
                auto gemm = [&](const Buf& q, const Buf& sx, const Buf& y, bool via_int8) {
                    return [&, qv = q.view(), sv = sx.view(), yv = y.view(), via_int8](MetalCommandStream& s) -> Status {
                        if (via_int8) {
                            DqGemmNaxArgs g;
                            g.w = d.w;
                            g.x = qv;
                            g.s_x = sv;
                            g.y = yv;
                            g.rows = rows;
                            g.amode = DqAMode::Int8;
                            return DK().gemm_nax(s, g);
                        }
                        DqGemmNaxA8Args g;
                        g.w = d.w;
                        g.act.q = qv;
                        g.act.s_x = sv;
                        g.y = yv;
                        g.rows = rows;
                        return DK().gemm_nax_a8(s, g);
                    };
                };
                DqOpts on = saved;
                on.p6q_a8_nax = true;
                DqOpts off = saved;
                off.p6q_a8_nax = false;
                DK().set_opts(on);
                t_on = DK().nax_a8_tile(rows, bits);
                Status st = run_frame(quant(qp, sp));
                if (st.ok()) st = run_frame(gemm(qp, sp, yp, false));
                if (st.ok()) st = run_frame(gemm(qp, sp, yi, true));
                DK().set_opts(off);
                t_off = DK().nax_a8_tile(rows, bits);
                if (st.ok()) st = run_frame(quant(qr, sr));
                if (st.ok()) st = run_frame(gemm(qr, sr, yr, false));
                // Direct legacy kernels: FAST prefill quantizer + the legacy tile (DQ_MODE_NO_P6Q_A8), on the same inputs.
                if (st.ok()) {
                    st = run_frame([&](MetalCommandStream& s) -> Status {
                        const BufferView bq[4] = {dx.view(), dx.view(), ql.view(), sl.view()};
                        q8_dispatch(s, pi8s, 1, q8_params(M, K, DqSigns{}, false), bq);
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        MetalPipeline mp;
                        const Status pst = DK().pipeline(dq_nax_a8_kernel(bits), &mp);
                        if (!pst.ok()) return pst;
                        const BufferView b[7] = {d.w.q, d.w.scales, ql.view(), sl.view(), yl.view(), yl.view(), yl.view()};
                        a8_dispatch(s, mp, kDqNaxBM, a8_params(d.w, rows, kDqModeNoP6qA8), b);
                        return Status::Ok();
                    });
                }
                DK().set_opts(saved);
                const bool good = st.ok() && same_bytes(yp, yi, yb) && same_bytes(qr, ql, qb) && same_bytes(sr, sl, sb) &&
                                  same_bytes(yr, yl, yb) &&
                                  t_on == (rows <= 16 ? DqKernels::NaxTile::Bm16 : DqKernels::NaxTile::T64x64) &&
                                  t_off == DqKernels::NaxTile::T64x64;
                if (!good) why += std::string(" ") + bits_name(bits) + " rows=" + std::to_string(rows) + (st.ok() ? "" : " " + st.message);
                ok &= good;
            }
        }
        report(ok, "programmatic rollback: p6q off => legacy FAST quantizer + legacy 64x64 tile (0-bit), no BM16; p6q on: "
               "gemm_nax(DqAMode::Int8) == gemm_nax_a8 (0-bit), BM16 for rows <= 16%s", why.c_str());
        {
            // The fused bfloat-A argmax must reject int8 activations (it would read q bytes as bfloat).
            HostW w = make_w(256, 256, 8, 128, 0xA4);
            DevW d = upload(w);
            Buf xq = make_buf(4 * 256), scratch = make_buf(4096), oid = make_buf(16), oval = make_buf(16);
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                DqGemmNaxArgmaxArgs a;
                a.w = d.w;
                a.x = xq.view();
                a.scratch = scratch.view();
                a.out_id = oid.view();
                a.out_val = oval.view();
                a.rows = 4;
                a.amode = DqAMode::Int8;
                return DK().gemm_nax_bm16_argmax(s, a);
            });
            report(!st.ok(), "gemm_nax_bm16_argmax rejects DqAMode::Int8 (%s)", st.ok() ? "accepted!" : st.message.c_str());
        }
        // route(): A8 stays opt-in (a8_prefill) and M >= 64; p6q never changes the route.
        bool r_ok = true;
        for (int a8 = 0; a8 < 2; ++a8) {
            for (int pq = 0; pq < 2; ++pq) {
                DqOpts o = saved;
                o.a8_prefill = a8 != 0;
                o.p6q_a8_nax = pq != 0;
                DK().set_opts(o);
                r_ok &= DK().route(128, 4, 128) == (a8 ? DqRoute::NaxA8 : DqRoute::NaxFused);
                r_ok &= DK().route(63, 4, 128) == DqRoute::NaxFused;
                r_ok &= DK().route(8, 4, 128) == DqRoute::StrictGemv;
                r_ok &= DK().route(128, 4, 256) == DqRoute::NaxPrerot;
            }
        }
        DK().set_opts(saved);
        report(r_ok, "route(): NaxA8 only with a8_prefill && rows >= 64 && rot 128, independent of p6q_a8_nax");
    }
    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_p6q [cycles]`): within-process paired ABBA (cycle 0 dropped), Qwen4 dense shapes,
// M = 16 / 128 / 512 / 2048 / 4096 (vocab shapes M <= 512), hot weights (+ cold 1 GiB ring for M <= 128), fp16 scales.
void test_bench_p6q() {
    std::printf("\n-- bench_p6q: A8 (int8 x int{8,4} -> int32) P6Q vs legacy A8 vs BF16 NAX, paired ABBA x%u (cycle 0 "
                "dropped); log macmon alongside --\n", g_bench_cycles);
    bool ok = true;
    MetalPipeline pq8, pi8s, pwht;
    if (!DK().pipeline(DqKernel::Wht128Q8Rows, &pq8).ok() || !DK().pipeline(DqKernel::Wht128I8sPrefill, &pi8s).ok() ||
        !DK().pipeline(DqKernel::Wht128Rows, &pwht).ok()) {
        report(false, "bench_p6q: missing quantizer / rotation kernels");
        return;
    }
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{8192, 2048}, {2048, 4096}, {6144, 2048}, {2048, 2048}, {151936, 2048}, {248320, 2048}};
    const uint32_t Ms[] = {16u, 128u, 512u, 2048u, 4096u};
    constexpr uint32_t kMaxM = 4096, kMaxK = 4096;
    constexpr uint64_t kRing = 1ull << 30;
    // Variants: 0 BF16 NAX (Bf16 A device-direct; production tile: BM16 for M <= 16 else 64x64 P6K) | 1 A8 legacy tile
    //   (DYNAMO_NO_P6Q_A8_NAX) | 2 A8 P6Q (production: BM16 for M <= 16) | 3 P6Q no-hoist | 4 P6Q runtime KG |
    //   5 P6Q swz 0 (M > 16) or the 64x64 P6Q tile (M <= 16) | 6 q8 quantizer (P6Q) | 7 legacy FAST i8s quantizer |
    //   8 BF16 rotation pre-pass (dyn_dq_wht128_rows, BF16 out: what the BF16 path pays instead of the quantizer).
    constexpr uint32_t kNv = 9;
    Buf dx = upload_vec(to_bf(llm_act(kMaxM, kMaxK, 0xBE)));
    Buf xtb = make_buf(uint64_t(kMaxM) * kMaxK * 2);
    Buf q = make_buf(uint64_t(kMaxM) * kMaxK), sx = make_buf(uint64_t(kMaxM) * (kMaxK / 128) * 4);
    for (uint32_t bits : {8u, 4u}) {
        MetalPipeline pbf64, pbf16, pa64, pa16;
        if (!DK().pipeline(dq_nax_kernel(bits), &pbf64).ok() || !DK().pipeline(dq_nax_bm16_kernel(bits), &pbf16).ok() ||
            !DK().pipeline(dq_nax_a8_kernel(bits), &pa64).ok() || !DK().pipeline(dq_nax_a8_bm16_kernel(bits), &pa16).ok()) {
            report(false, "bench_p6q: missing GEMM kernels for %s", bits_name(bits));
            continue;
        }
        for (int temp = 0; temp < 2; ++temp) {
            double geo[kNv] = {};  // variants 3, 4: M > 16 only
            double geo_e2e = 0, geo_noswz = 0, geo_64 = 0, geo_q = 0;
            int n_cases = 0, n_big = 0, n_small = 0;
            for (const Shape& sh : shapes) {
                const uint32_t K = sh.k, N = sh.n, G = 128u, KG = K / G;
                const bool vocab = N > 100000u;
                const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
                const uint64_t stride = align_up(wb, 16384) + align_up(sb, 16384);
                const uint32_t copies = temp == 0 ? 1u : uint32_t(std::max<uint64_t>(2, (kRing + stride - 1) / stride));
                Buf big = make_buf(stride * copies);
                std::memset(big.as<void>(), 0x5A, size_t(stride * copies));
                for (uint32_t c = 0; c < copies; ++c) {
                    uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * stride + align_up(wb, 16384));
                    for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = uint16_t(0x2C00);
                }
                const uint32_t maxm = vocab ? 512u : kMaxM;
                Buf y = make_buf(uint64_t(maxm) * N * 2);
                uint32_t ring = 0;
                for (uint32_t M : Ms) {
                    if (M > maxm || (temp == 1 && M > 128u)) continue;
                    const uint64_t flop = 2ull * M * N * K;
                    const uint32_t iters = std::max<uint32_t>(2u, uint32_t(std::min<uint64_t>(32, 2000000000000ull / std::max<uint64_t>(flop, 1) / 100 + 1)));
                    const bool small = M <= kDqNaxBm16MaxRows;
                    DqNaxParams pb{};
                    pb.M = M; pb.N = N; pb.K = K; pb.G = G; pb.x_stride = K; pb.y_stride = N; pb.amode = 0;
                    const DqRotParams pr = q8_params(M, K, DqSigns{}, false);
                    DqRotParams pw = pr;
                    pw.flags = kDqRotOutBf16;
                    // Real quantized activations for this K (the GEMM timings do not depend on them).
                    const Status qst = run_frame([&](MetalCommandStream& s) -> Status {
                        const BufferView bq[4] = {dx.view(), dx.view(), q.view(), sx.view()};
                        q8_dispatch(s, pq8, kDqQ8Nb, pr, bq);  // production quantizer
                        const BufferView bw[3] = {dx.view(), dx.view(), xtb.view()};
                        s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bw, 3u, &pw, sizeof(pw), 0u);
                        return Status::Ok();
                    });
                    if (!qst.ok()) {
                        report(false, "bench_p6q quant: %s", qst.message.c_str());
                        ok = false;
                        continue;
                    }
                    auto run_v = [&](uint32_t v) -> double {
                        auto enc = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < iters; ++i) {
                                const uint64_t off = uint64_t(ring++ % copies) * stride;
                                const BufferView wv = big.at(off, wb), sv = big.at(off + align_up(wb, 16384), sb);
                                if (v == 0) {
                                    const BufferView b[7] = {wv, sv, xtb.view(), xtb.view(), y.view(), y.view(), y.view()};
                                    s.dispatch_threadgroups(small ? pbf16 : pbf64, cdiv(N, kDqNaxBN),
                                                            cdiv(M, small ? kDqNaxBm16 : kDqNaxBM), 1u, kDqNaxThreads, 1u,
                                                            1u, b, 7u, &pb, sizeof(pb), dq_nax_tg_bytes(false, kDqNaxBM, KG, true));
                                } else if (v <= 5) {
                                    uint32_t mode = 0;
                                    if (v == 1) mode = kDqModeNoP6qA8;
                                    if (v == 3) mode = kDqModeP6qA8NoHoist;
                                    if (v == 4) mode = kDqModeP6qA8RtKg;
                                    if (v == 5 && !small) mode = 1u << kDqModeP6qA8SwzShift;
                                    const DqNaxParams p = a8_params(DqWeight{wv, sv, N, K, bits, G, false}, M, mode);
                                    const BufferView b[7] = {wv, sv, q.view(), sx.view(), y.view(), y.view(), y.view()};
                                    const bool use16 = small && (v == 2 || v == 3 || v == 4);
                                    a8_dispatch(s, use16 ? pa16 : pa64, use16 ? kDqNaxBm16 : kDqNaxBM, p, b);
                                } else if (v <= 7) {
                                    const BufferView bq[4] = {dx.view(), dx.view(), q.view(), sx.view()};
                                    q8_dispatch(s, v == 6 ? pq8 : pi8s, v == 6 ? kDqQ8Nb : 1u, pr, bq);
                                } else {
                                    const BufferView bw[3] = {dx.view(), dx.view(), xtb.view()};
                                    s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bw, 3u, &pw,
                                                            sizeof(pw), 0u);
                                }
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        return time_frame(enc, iters, &ok);
                    };
                    for (uint32_t v = 0; v < kNv; ++v) run_v(v);  // warm-up (pipelines, residency)
                    const AbRes r = abba(kNv, g_bench_cycles, run_v);
                    const double* t = r.med.data();
                    ++n_cases;
                    geo[0] += std::log(t[0] / t[2]);
                    geo[1] += std::log(t[1] / t[2]);
                    geo[7] += std::log(t[7] / t[6]);
                    geo_q += std::log(t[6] / t[2]);
                    if (small) {
                        geo_64 += std::log(t[5] / t[2]);
                        ++n_small;
                    } else {
                        geo_noswz += std::log(t[5] / t[2]);
                        for (uint32_t v : {3u, 4u}) geo[v] += std::log(t[v] / t[2]);
                        ++n_big;
                    }
                    const double e2e = (t[8] + t[0]) / (t[6] + t[2]);
                    geo_e2e += std::log(e2e);
                    const double qbytes = double(M) * K * 2 + double(M) * K + double(M) * (K / 128) * 4;
                    std::printf("  [P6Q %s %s] [%4u->%6u] M=%4u | BF16 %8.1f | A8-legacy %8.1f | A8-P6Q %8.1f = %.3fx BF16 "
                                "(%.3f..%.3f), %.3fx legacy | time rel. P6Q: nohoist %.3f rtKG %.3f %s %.3f | q8 %6.1f us "
                                "(%.0f GB/s, %.1f%% of P6Q GEMM; legacy i8s %.3fx q8 time) | rot %6.1f | e2e (rot+BF16) / "
                                "(q8+P6Q) %.3fx | %.1f TOPS (BF16 %.1f)\n",
                                temp ? "cold" : "hot ", bits_name(bits), K, N, M, t[0], t[1], t[2], t[0] / t[2],
                                r.lo[0] / r.hi[2], r.hi[0] / r.lo[2], t[1] / t[2], t[3] / t[2], t[4] / t[2],
                                small ? "a8-64x64" : "noswz", t[5] / t[2], t[6], qbytes * 1e-3 / t[6], 100.0 * t[6] / t[2],
                                t[7] / t[6], t[8], e2e, double(flop) * 1e-6 / t[2], double(flop) * 1e-6 / t[0]);
                }
            }
            if (n_cases == 0) continue;
            auto gm = [](double s, int n) { return n ? std::exp(s / n) : 0.0; };
            std::printf("  [P6Q GEOMEAN %s %s, %d cases] P6Q vs BF16 NAX %.4fx | vs legacy A8 %.4fx | e2e %.4fx | q8 / P6Q "
                        "GEMM %.2f%% (geomean) | legacy i8s / q8 time %.4f | time rel. P6Q (M > 16, %d cases): nohoist %.4f "
                        "rtKG %.4f noswz %.4f | a8-64x64@M16 %.4f (%d)\n",
                        temp ? "cold" : "hot", bits_name(bits), n_cases, gm(geo[0], n_cases), gm(geo[1], n_cases),
                        gm(geo_e2e, n_cases), 100.0 * gm(geo_q, n_cases), gm(geo[7], n_cases), n_big, gm(geo[3], n_big),
                        gm(geo[4], n_big), gm(geo_noswz, n_big), gm(geo_64, n_small), n_small);
        }
    }
    report(ok, "bench_p6q dispatches completed (timings are informational)");
}

// =====================================================================================================================
// P6R (Phase R W1 lane 4): small-M plan (GEMV | BF16 BM16 | A8 BM16, +- split-K) for verify R = 4..16 and INT2 A8 on the
// P6Q 64 x 64 / BM16 tiles. Rollbacks DYNAMO_NO_P6R_BM16_OPT / DYNAMO_NO_P6R_I2_A8.
// =====================================================================================================================
bool env_flag_roundtrip(const char* name, bool (*get)(const DqOpts&)) {
    const char* prev = std::getenv(name);
    const std::string prev_s = prev ? prev : "";
    unsetenv(name);
    const bool def_on = get(dq_opts_from_env());
    setenv(name, "1", 1);
    const bool one_off = !get(dq_opts_from_env());
    setenv(name, "0", 1);
    const bool zero_on = get(dq_opts_from_env());
    if (prev) {
        setenv(name, prev_s.c_str(), 1);
    } else {
        unsetenv(name);
    }
    return def_on && one_off && zero_on;
}

bool env_set(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// ||a - b|| / ||a|| over n floats (a = reference).
double rel_l2_f(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(b[i]) - double(a[i]);
        num += d * d;
        den += double(a[i]) * double(a[i]);
        if (!std::isfinite(b[i])) return 1e30;
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Max distance in BF16 ulps (sign-magnitude ordered) between two BF16 arrays.
uint32_t max_bf_ulps(const uint16_t* a, const uint16_t* b, size_t n, size_t* n_diff) {
    uint32_t m = 0;
    size_t nd = 0;
    for (size_t i = 0; i < n; ++i) {
        auto ord = [](uint16_t u) { return (u & 0x8000u) ? -int32_t(u & 0x7FFFu) : int32_t(u); };
        const uint32_t d = uint32_t(std::abs(ord(a[i]) - ord(b[i])));
        m = std::max(m, d);
        nd += d != 0;
    }
    if (n_diff) *n_diff = nd;
    return m;
}

// FP64 oracle on the GPU's own A8 activations (exact int32 chunk sums): y = Σ_g s_x[m, g*G/128] s[n, g] Σ q q_w.
std::vector<double> oracle_q8(const HostW& w, const int8_t* q, const float* sx, uint32_t M) {
    const uint32_t N = w.n, K = w.k, G = w.G, KG = K / G;
    std::vector<double> ref(size_t(M) * N);
    const HostW* wp = &w;
    double* rp = ref.data();
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0;
            for (uint32_t g = 0; g < KG; ++g) {
                int64_t cs = 0;
                for (uint32_t k = g * G; k < (g + 1) * G; ++k) cs += int64_t(wp->q[n * K + k]) * int64_t(q[size_t(m) * K + k]);
                acc += double(sx[size_t(m) * (K / 128) + (g * G) / 128]) * double(wp->scale(uint32_t(n), g)) * double(cs);
            }
            rp[size_t(m) * N + n] = acc;
        }
    });
    return ref;
}

// A8 activations of BF16 x [M, K] (STRICT q8 quantizer through DqKernels).
bool quant_a8(const Buf& dx, const DqSigns& sg, uint32_t M, uint32_t K, const Buf& q, const Buf& sx) {
    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
        DqI8sArgs a;
        a.x = dx.view();
        a.signs = sg;
        a.act.q = q.view();
        a.act.s_x = sx.view();
        a.rows = M;
        a.cols = K;
        return DK().wht_i8s_prefill(s, a);
    });
    if (!st.ok()) report(false, "q8 quantizer: %s", st.message.c_str());
    return st.ok();
}

void test_p6r_bm16() {
    std::printf("\n-- p6r_bm16: P6R small-M plan (GEMV | BF16 BM16 | A8 BM16 +- split-K), hoist16, strict 0-bit, "
                "DYNAMO_NO_P6R_BM16_OPT --\n");
    const DqOpts saved = DK().opts();
    // ---------------- (1) env flags ----------------
    {
        const bool rt = env_flag_roundtrip("DYNAMO_NO_P6R_BM16_OPT", [](const DqOpts& o) { return o.p6r_bm16_opt; }) &&
                        env_flag_roundtrip("DYNAMO_NO_P6R_I2_A8", [](const DqOpts& o) { return o.p6r_i2_a8; });
        report(rt && DqOpts{}.p6r_bm16_opt && DqOpts{}.p6r_i2_a8 &&
                   saved.p6r_bm16_opt == !env_set("DYNAMO_NO_P6R_BM16_OPT") &&
                   saved.p6r_i2_a8 == !env_set("DYNAMO_NO_P6R_I2_A8"),
               "DYNAMO_NO_P6R_BM16_OPT / DYNAMO_NO_P6R_I2_A8: unset -> on, =1 -> off, =0 -> on; DqOpts defaults on; "
               "env-initialized DqKernels: p6r_bm16_opt = %d, p6r_i2_a8 = %d", int(saved.p6r_bm16_opt), int(saved.p6r_i2_a8));
    }
    DqOpts on = saved;
    on.nax = true;
    on.p6f_dq_nax_bm16 = true;
    on.p6q_a8_nax = true;
    on.p6r_bm16_opt = true;
    on.strict_rows_exact = false;
    on.p6u_bm16_fix = false;  // the P6R (kernel-only) table; the P6U table is covered by test_p6u_bm16
    DK().set_opts(on);
    // ---------------- (2) int32 destination layout probes: which A8 epilogues hoist ----------------
    for (uint32_t bits : {8u, 4u, 2u}) {
        MetalPipeline pr;
        const std::string name = std::string("dyn_dq_nax_a8_hoist_probe_") + bits_name(bits);
        if (!g_gpu->dev->get_pipeline(name.c_str(), &pr).ok()) {
            note("%s unavailable%s", name.c_str(), bits == 2 ? " (metal4.1 TU absent)" : "");
            if (bits != 2) report(false, "missing %s", name.c_str());
            continue;
        }
        Buf qa = make_buf(128 * 64), wq = make_buf(128 * 64), out = make_buf(256 * 4);
        const uint32_t dummy = 0;
        const BufferView b[3] = {qa.view(), wq.view(), out.view()};
        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
            s.dispatch_threadgroups(pr, 1u, 1u, 1u, 128u, 1u, 1u, b, 3u, &dummy, sizeof(dummy), 0u);
            return Status::Ok();
        });
        uint32_t h64 = 0, h16 = 0;
        for (uint32_t t = 0; t < 128; ++t) {
            h64 += out.as<uint32_t>()[2 * t];
            h16 += out.as<uint32_t>()[2 * t + 1];
        }
        // int8 x int8: the P6Q-verified 64 x 64 layout must hoist. int4 / int2: informational (the tile checks at run time
        // and falls back to the bitwise-identical scalar epilogue; bench_p6r / bench_p6r_i2 time both).
        if (bits == 8) {
            report(st.ok() && h64 == 128, "a8 hoist probe int8 x %s: 64x64 float4 hoist on %u/128 threads | 16x64 hoist16 on "
                   "%u/128 (P6R; else the scalar BM16 epilogue)", bits_name(bits), h64, h16);
        } else {
            report(st.ok(), "a8 hoist probe int8 x %s ran", bits_name(bits));
            note("a8 hoist probe int8 x %s: 64x64 float4 hoist on %u/128 threads | 16x64 hoist16 on %u/128",
                 bits_name(bits), h64, h16);
        }
    }
    // ---------------- (3) split-K BM16 kernels: vs FP64 oracles and vs the unsplit tile (all A modes, A8) ----------------
    struct SCase {
        uint32_t n, k, g;
        bool bf;
    };
    const SCase scases[] = {{2048, 2048, 128, false}, {200, 2048, 128, true}, {256, 4096, 128, false}, {320, 2048, 64, false}};
    for (uint32_t bits : {8u, 4u}) {
        if (!DK().has_kernel(dq_nax_bm16_sk_kernel(bits)) || !DK().has_kernel(dq_nax_a8_bm16_sk_kernel(bits))) {
            report(false, "missing P6R split-K kernels for %s", bits_name(bits));
            continue;
        }
        for (const SCase& c : scases) {
            const uint32_t N = c.n, K = c.k, Mx = 16;
            HostW w = make_w(N, K, bits, c.g, 0x56E + bits * 3 + N + K + c.g, c.bf);
            DevW d = upload(w);
            const std::vector<uint16_t> xb = to_bf(llm_act(Mx, K, 0x56F + K));
            const std::vector<float> xr = from_bf(xb);
            const HostSigns hs = make_signs(1, K, 0x570 + K);
            Buf dbits = upload_vec(hs.bits), dx = upload_vec(xb);
            std::vector<float> xt(size_t(Mx) * K), xa(xt.size());
            for (uint32_t m = 0; m < Mx; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
            for (size_t i = 0; i < xt.size(); ++i) xa[i] = rA(xt[i]);
            Buf dxt = upload_vec(xt), dxa = upload_vec(to_bf(xt));
            const std::vector<double> ref_bf = oracle(w, xa, Mx, K, all_rows(N));
            Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
            if (!quant_a8(dx, dev_signs(hs, &dbits), Mx, K, q, sx)) continue;
            const std::vector<double> ref_q = oracle_q8(w, q.as<int8_t>(), sx.as<float>(), Mx);
            Buf part = make_buf(uint64_t(kDqNaxBm16MaxSplit) * Mx * N * 4);
            double w_or = 0, w_sp = 0, w_a8or = 0, w_a8sp = 0;
            uint32_t n_run = 0;
            bool all_ok = true;
            std::string bad_at;
            for (uint32_t M : {1u, 4u, 5u, 8u, 12u, 16u}) {
                const uint64_t yb = uint64_t(M) * N * 4;
                const std::vector<double> rbf(ref_bf.begin(), ref_bf.begin() + size_t(M) * N);
                const std::vector<double> rq(ref_q.begin(), ref_q.begin() + size_t(M) * N);
                for (DqAMode am : {DqAMode::Bf16, DqAMode::Fused, DqAMode::F32}) {
                    Buf ys[3] = {make_buf(yb), make_buf(yb), make_buf(yb)};
                    RUN_OK("p6r bf16 split", {
                        for (uint32_t i = 0; i < 3; ++i) {
                            DqGemmNaxArgs g;
                            g.w = d.w;
                            g.x = am == DqAMode::Bf16 ? dxa.view() : am == DqAMode::F32 ? dxt.view() : dx.view();
                            g.signs = dev_signs(hs, &dbits);
                            g.y = ys[i].view();
                            g.rows = M;
                            g.amode = am;
                            g.out_f32 = true;
                            g.part = part.view();
                            g.split_k = 1u << i;  // 1 | 2 | 4
                            const Status st = DK().gemm_nax(s, g);
                            if (!st.ok()) return st;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    for (uint32_t i = 0; i < 3; ++i) {
                        const double eo = compare(rbf, std::vector<float>(ys[i].as<float>(), ys[i].as<float>() + size_t(M) * N)).rel_l2;
                        const double es = i ? rel_l2_f(ys[0].as<float>(), ys[i].as<float>(), size_t(M) * N) : 0.0;
                        w_or = std::max(w_or, eo);
                        w_sp = std::max(w_sp, es);
                        const bool ok = eo <= 1e-5 && es <= 1e-5;
                        all_ok &= ok;
                        if (!ok) bad_at += " M=" + std::to_string(M) + "/am" + std::to_string(uint32_t(am)) + "/S" + std::to_string(1u << i);
                        ++n_run;
                    }
                }
                Buf ya[3] = {make_buf(yb), make_buf(yb), make_buf(yb)};
                RUN_OK("p6r a8 split", {
                    for (uint32_t i = 0; i < 3; ++i) {
                        DqGemmNaxA8Args g;
                        g.w = d.w;
                        g.act.q = q.view();
                        g.act.s_x = sx.view();
                        g.y = ya[i].view();
                        g.rows = M;
                        g.out_f32 = true;
                        g.part = part.view();
                        g.split_k = 1u << i;
                        const Status st = DK().gemm_nax_a8(s, g);
                        if (!st.ok()) return st;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                });
                for (uint32_t i = 0; i < 3; ++i) {
                    const double eo = compare(rq, std::vector<float>(ya[i].as<float>(), ya[i].as<float>() + size_t(M) * N)).rel_l2;
                    const double es = i ? rel_l2_f(ya[0].as<float>(), ya[i].as<float>(), size_t(M) * N) : 0.0;
                    w_a8or = std::max(w_a8or, eo);
                    w_a8sp = std::max(w_a8sp, es);
                    const bool ok = eo <= 1e-5 && es <= 1e-5;
                    all_ok &= ok;
                    if (!ok) bad_at += " M=" + std::to_string(M) + "/a8/S" + std::to_string(1u << i);
                    ++n_run;
                }
            }
            report(all_ok, "%s %s G=%3u [%4u->%4u] M = 1,4,5,8,12,16 x S = 1,2,4 (%u runs): BF16 BM16 (Bf16 / Fused / F32 A) "
                   "vs rA(x~) FP64 oracle %.1e, split vs S=1 %.1e | A8 BM16 vs own-q oracle %.1e, split vs S=1 %.1e%s",
                   bits_name(bits), c.bf ? "bf16s" : "fp16s", c.g, K, N, n_run, w_or, w_sp, w_a8or, w_a8sp, bad_at.c_str());
        }
    }
    // ---------------- (4) split-K epilogues through dyn_dq_gemv_reduce: BF16 / residual / hc_fuse vs S = 1 ----------------
    for (uint32_t bits : {8u, 4u}) {
        const uint32_t M = 12, N = 2048, K = 2048, HC = 4;
        HostW w = make_w(N, K, bits, 128, 0xE51 + bits);
        DevW d = upload(w);
        Buf dx = upload_vec(to_bf(llm_act(M, K, 0xE52)));
        Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4);
        if (!quant_a8(dx, DqSigns{}, M, K, q, sx)) continue;
        const std::vector<uint16_t> y0 = to_bf(rand_vec(size_t(M) * N, 0xE53, 1.0));
        const std::vector<uint16_t> hx0 = to_bf(rand_vec(size_t(M) * HC * N, 0xE54, 1.0));
        Buf dinj = upload_vec(to_bf(rand_vec(size_t(M) * HC, 0xE55, 1.0)));
        Buf part = make_buf(uint64_t(kDqNaxBm16MaxSplit) * M * N * 4);
        uint32_t worst_y = 0, worst_h = 0;
        size_t diff_y = 0, diff_h = 0, tot = 0;
        bool st_ok = true;
        for (int a8 = 0; a8 < 2; ++a8) {
            for (int ep = 0; ep < 3; ++ep) {
                Buf y[2] = {upload_vec(y0), upload_vec(y0)};
                Buf hx[2] = {upload_vec(hx0), upload_vec(hx0)};
                const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                    for (uint32_t v = 0; v < 2; ++v) {
                        Status r = Status::Ok();
                        if (a8) {
                            DqGemmNaxA8Args g;
                            g.w = d.w;
                            g.act.q = q.view();
                            g.act.s_x = sx.view();
                            g.y = y[v].view();
                            g.rows = M;
                            g.residual = ep == 1;
                            g.hc_fuse = ep == 2;
                            g.hc_x = hx[v].view();
                            g.hc_inj = dinj.view();
                            g.hc_count = HC;
                            g.part = part.view();
                            g.split_k = v == 0 ? 1u : 2u;
                            r = DK().gemm_nax_a8(s, g);
                        } else {
                            DqGemmNaxArgs g;
                            g.w = d.w;
                            g.x = dx.view();
                            g.y = y[v].view();
                            g.rows = M;
                            g.amode = DqAMode::Fused;
                            g.residual = ep == 1;
                            g.hc_fuse = ep == 2;
                            g.hc_x = hx[v].view();
                            g.hc_inj = dinj.view();
                            g.hc_count = HC;
                            g.part = part.view();
                            g.split_k = v == 0 ? 1u : 4u;
                            r = DK().gemm_nax(s, g);
                        }
                        if (!r.ok()) return r;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                });
                st_ok &= st.ok();
                size_t nd = 0;
                worst_y = std::max(worst_y, max_bf_ulps(y[0].as<uint16_t>(), y[1].as<uint16_t>(), size_t(M) * N, &nd));
                diff_y += nd;
                tot += size_t(M) * N;
                if (ep == 2) {
                    worst_h = std::max(worst_h, max_bf_ulps(hx[0].as<uint16_t>(), hx[1].as<uint16_t>(), size_t(M) * HC * N, &nd));
                    diff_h += nd;
                }
            }
        }
        report(st_ok && worst_y <= 1 && worst_h <= 2 && diff_y * 100 <= tot,
               "%s split-K epilogues (BF16 Fused S=4, A8 S=2) [2048->2048] M=12: BF16 / residual / hc_fuse vs S=1 within "
               "%u BF16 ulp (y, %zu of %zu differ) / %u ulp (hc_x, %zu differ)",
               bits_name(bits), worst_y, diff_y, tot, worst_h, diff_h);
    }
    // ---------------- (5) BM16 A8 hoist16 == scalar epilogue (0-bit) ----------------
    for (uint32_t bits : {8u, 4u}) {
        const uint32_t N = 640, K = 4096, Mx = 16;
        for (uint32_t G : {128u, 64u}) {
            HostW w = make_w(N, K, bits, G, 0x416 + bits + G);
            DevW d = upload(w);
            Buf dx = upload_vec(to_bf(llm_act(Mx, K, 0x417)));
            Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
            if (!quant_a8(dx, DqSigns{}, Mx, K, q, sx)) continue;
            MetalPipeline p16;
            if (!DK().pipeline(dq_nax_a8_bm16_kernel(bits), &p16).ok()) {
                report(false, "missing a8 bm16 %s", bits_name(bits));
                continue;
            }
            bool eq = true;
            for (uint32_t M : {3u, 9u, 16u}) {
                const uint64_t yb = uint64_t(M) * N * 4;
                Buf yh = make_buf(yb), ys = make_buf(yb);
                RUN_OK("hoist16", {
                    const BufferView bh[7] = {d.w.q, d.w.scales, q.view(), sx.view(), yh.view(), yh.view(), yh.view()};
                    const BufferView bs[7] = {d.w.q, d.w.scales, q.view(), sx.view(), ys.view(), ys.view(), ys.view()};
                    a8_dispatch(s, p16, kDqNaxBm16, a8_params(d.w, M, kDqModeOutF32), bh);
                    a8_dispatch(s, p16, kDqNaxBm16, a8_params(d.w, M, kDqModeOutF32 | kDqModeP6qA8NoHoist), bs);
                    return Status::Ok();
                });
                eq &= same_bytes(yh, ys, yb);
            }
            report(eq, "a8_bm16_%s G=%3u [%u->%u] M = 3, 9, 16: hoist16 epilogue == scalar (NO_HOIST) epilogue, 0-bit",
                   bits_name(bits), G, K, N);
        }
    }
    // ---------------- (6) strict_rows_exact: linear() routes + bytes identical with P6R on / off (rows 1..16) ----------------
    {
        bool ok = true;
        std::string why;
        for (uint32_t bits : {8u, 4u}) {
            for (uint32_t N : {2048u, 4096u}) {
                const uint32_t K = 2048, Mx = 16;
                HostW w = make_w(N, K, bits, 128, 0x5E1 + bits + N);
                DevW d = upload(w);
                const HostSigns hs = make_signs(1, K, 0x5E2);
                Buf dbits = upload_vec(hs.bits), dx = upload_vec(to_bf(llm_act(Mx, K, 0x5E3)));
                Buf ws = make_buf(DqKernels::workspace_bytes(Mx, K, N, bits));
                for (uint32_t M = 1; M <= Mx; ++M) {
                    Buf y[2] = {make_buf(uint64_t(M) * N * 2), make_buf(uint64_t(M) * N * 2)};
                    DqRoute rt[2] = {};
                    for (int v = 0; v < 2; ++v) {
                        DqOpts o = saved;
                        o.nax = true;
                        o.p6f_dq_nax_bm16 = true;
                        o.strict_rows_exact = true;
                        o.p6r_bm16_opt = v == 1;
                        DK().set_opts(o);
                        rt[v] = DK().route(M, bits, 128, N, K);
                        RUN_OK("strict linear", {
                            DqLinearArgs a;
                            a.w = d.w;
                            a.x = dx.view();
                            a.signs = dev_signs(hs, &dbits);
                            a.y = y[v].view();
                            a.workspace = ws.view();
                            a.rows = M;
                            return DK().linear(s, a);
                        });
                    }
                    const bool good = rt[0] == rt[1] && same_bytes(y[0], y[1], uint64_t(M) * N * 2) &&
                                      rt[1] == (M <= 8 ? DqRoute::StrictGemv : DqRoute::NaxFused);
                    if (!good) why += std::string(" ") + bits_name(bits) + "/N" + std::to_string(N) + "/M" + std::to_string(M);
                    ok &= good;
                }
            }
        }
        DK().set_opts(on);
        report(ok, "strict_rows_exact: linear() rows 1..16 (i8 / i4, N = 2048 / 4096): route + BF16 bytes identical with "
               "P6R on vs off (R <= 8 STRICT GEMV, 9..16 BF16 BM16, never split / A8)%s", why.c_str());
    }
    // ---------------- (7) plan / route / rollback on the Qwen4 dense shapes ----------------
    {
        struct Shape {
            uint32_t n, k;
        };
        const Shape shapes[] = {{2048, 2048}, {4096, 2048}, {2048, 4096}, {6144, 2048}, {8192, 2048}, {12288, 2048},
                                {248320, 2048}};
        bool ok_on = true, ok_off = true, ok_strict = true;
        std::string why;
        std::string tab;
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : shapes) {
                tab += std::string("\n    ") + bits_name(bits) + " [" + std::to_string(sh.k) + "->" + std::to_string(sh.n) + "]:";
                for (uint32_t R = 1; R <= 16; ++R) {
                    // P6R on, !strict.
                    DK().set_opts(on);
                    const DqBm16Plan want = dq_p6r_bm16_plan(bits, R, sh.n, sh.k);
                    const DqBm16Plan pl = DK().bm16_plan(bits, R, sh.n, sh.k);
                    const DqRoute r = DK().route(R, bits, 128, sh.n, sh.k);
                    const DqRoute r_exp = pl.kind == DqBm16Kind::Gemv ? DqRoute::StrictGemv
                                          : pl.kind == DqBm16Kind::A8 ? DqRoute::NaxA8 : DqRoute::NaxPrerot;
                    const bool g_on = pl.kind == want.kind && pl.split_k == want.split_k && r == r_exp &&
                                      DK().nax_a8_bm16_beneficial(bits, R, sh.n, sh.k) == (pl.kind == DqBm16Kind::A8) &&
                                      DK().nax_bm16_split(false, bits, R, sh.n, sh.k) ==
                                          dq_p6r_bm16_split(false, bits, R, sh.n, sh.k) &&
                                      DK().nax_bm16_split(true, bits, R, sh.n, sh.k) ==
                                          dq_p6r_bm16_split(true, bits, R, sh.n, sh.k) &&
                                      (R >= 4 || pl.kind == DqBm16Kind::Gemv);
                    if (!g_on) why += std::string(" on:") + bits_name(bits) + "/N" + std::to_string(sh.n) + "/R" + std::to_string(R);
                    ok_on &= g_on;
                    const char* kc = pl.kind == DqBm16Kind::Gemv ? "G" : pl.kind == DqBm16Kind::A8 ? "A" : "B";
                    tab += std::string(" ") + kc + (pl.kind == DqBm16Kind::Gemv ? "" : std::to_string(pl.split_k));
                    // Rollback (p6r off, !strict): the pre-P6R choice, never split.
                    DqOpts off = on;
                    off.p6r_bm16_opt = false;
                    DK().set_opts(off);
                    const DqBm16Plan po = DK().bm16_plan(bits, R, sh.n, sh.k);
                    const bool leg_nax = R >= 9 || R >= dq_nax_bm16_min_rows(bits, sh.n);
                    const bool g_off = po.kind == (leg_nax ? DqBm16Kind::Bf16 : DqBm16Kind::Gemv) && po.split_k == 1 &&
                                       DK().route(R, bits, 128, sh.n, sh.k) ==
                                           (leg_nax ? DqRoute::NaxFused : DqRoute::StrictGemv) &&
                                       DK().nax_bm16_split(false, bits, R, sh.n, sh.k) == 1 &&
                                       DK().nax_bm16_split(true, bits, R, sh.n, sh.k) == 1 &&
                                       DK().bm16_min_rows(bits, sh.n, sh.k) == std::min(dq_nax_bm16_min_rows(bits, sh.n), 9u);
                    if (!g_off) why += std::string(" off:") + bits_name(bits) + "/N" + std::to_string(sh.n) + "/R" + std::to_string(R);
                    ok_off &= g_off;
                    // strict_rows_exact (P6R on): unchanged R <= 8 GEMV, else BF16 BM16, never split.
                    DqOpts st = on;
                    st.strict_rows_exact = true;
                    DK().set_opts(st);
                    const bool g_st = DK().route(R, bits, 128, sh.n, sh.k) ==
                                          (R <= 8 ? DqRoute::StrictGemv : DqRoute::NaxFused) &&
                                      DK().nax_bm16_split(false, bits, R, sh.n, sh.k) == 1 &&
                                      DK().nax_bm16_split(true, bits, R, sh.n, sh.k) == 1 && !DK().p6r_bm16_active();
                    ok_strict &= g_st;
                }
            }
        }
        DK().set_opts(on);
        report(ok_on && ok_off && ok_strict,
               "P6R plan: bm16_plan / route / nax_a8_bm16_beneficial / nax_bm16_split == the measured table (on, !strict) %s | "
               "DYNAMO_NO_P6R_BM16_OPT => pre-P6R routes, bm16_min_rows == min(dq_nax_bm16_min_rows, 9), no split %s | "
               "strict_rows_exact unchanged %s%s",
               ok_on ? "ok" : "WRONG", ok_off ? "ok" : "WRONG", ok_strict ? "ok" : "WRONG", why.c_str());
        std::printf("  P6R plan (R = 1..16; G = GEMV, B<S> = BF16 BM16 split S, A<S> = A8 BM16 split S):%s\n", tab.c_str());
    }
    // ---------------- (8) linear() !strict with P6R on: every plan cell R = 4..16 on Qwen4 shapes vs FP64 oracles ----------------
    {
        struct Shape {
            uint32_t n, k;
        };
        const Shape shapes[] = {{2048, 2048}, {4096, 2048}, {2048, 4096}};
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : shapes) {
                const uint32_t N = sh.n, K = sh.k, Mx = 16;
                HostW w = make_w(N, K, bits, 128, 0x11E + bits + N + K);
                DevW d = upload(w);
                const std::vector<uint16_t> xb = to_bf(llm_act(Mx, K, 0x11F + K));
                const std::vector<float> xr = from_bf(xb);
                const HostSigns hs = make_signs(1, K, 0x120 + K);
                Buf dbits = upload_vec(hs.bits), dx = upload_vec(xb);
                std::vector<float> xt(size_t(Mx) * K);
                for (uint32_t m = 0; m < Mx; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
                const std::vector<double> ref = oracle(w, xt, Mx, K, all_rows(N));
                Buf ws = make_buf(DqKernels::workspace_bytes(Mx, K, N, bits));
                double worst[3] = {0, 0, 0};
                uint32_t cnt[3] = {0, 0, 0};
                bool ok = true;
                for (uint32_t M = 4; M <= Mx; ++M) {
                    DK().set_opts(on);
                    const DqBm16Plan pl = DK().bm16_plan(bits, M, N, K);
                    Buf y = make_buf(uint64_t(M) * N * 4);
                    RUN_OK("p6r linear", {
                        DqLinearArgs a;
                        a.w = d.w;
                        a.x = dx.view();
                        a.signs = dev_signs(hs, &dbits);
                        a.y = y.view();
                        a.workspace = ws.view();
                        a.rows = M;
                        a.out_f32 = true;
                        return DK().linear(s, a);
                    });
                    const double e = compare(std::vector<double>(ref.begin(), ref.begin() + size_t(M) * N),
                                             std::vector<float>(y.as<float>(), y.as<float>() + size_t(M) * N)).rel_l2;
                    const uint32_t ki = uint32_t(pl.kind);
                    worst[ki] = std::max(worst[ki], e);
                    ++cnt[ki];
                    const double bound = pl.kind == DqBm16Kind::Gemv ? 1e-4 : pl.kind == DqBm16Kind::Bf16 ? 3e-3 : 1e-2;
                    ok &= e <= bound;
                }
                report(ok, "%s linear() !strict P6R [%u->%u] M = 4..16 vs FP32-activation FP64 oracle: GEMV %u rows-sets "
                       "worst %.1e (<= 1e-4) | BF16 BM16 %u worst %.1e (<= 3e-3) | A8 BM16 %u worst %.2e (<= 1e-2, lossy)",
                       bits_name(bits), K, N, cnt[0], worst[0], cnt[1], worst[1], cnt[2], worst[2]);
            }
        }
    }
    // ---------------- (9) argument validation + auto split rules ----------------
    {
        const uint32_t N = 2048, K = 2048;
        HostW w = make_w(N, K, 8, 128, 0x9A1);
        DevW d = upload(w);
        Buf dx = upload_vec(to_bf(rand_vec(size_t(32) * K, 0x9A2, 1.0)));
        Buf part = make_buf(uint64_t(4) * 16 * N * 4), small = make_buf(uint64_t(2) * 16 * N * 4 - 256);
        auto try_split = [&](uint32_t rows, uint32_t sk, const Buf& pb) {
            Buf y = make_buf(uint64_t(rows) * N * 2);
            return run_frame([&](MetalCommandStream& s) -> Status {
                DqGemmNaxArgs g;
                g.w = d.w;
                g.x = dx.view();
                g.y = y.view();
                g.rows = rows;
                g.amode = DqAMode::Fused;
                g.part = pb.view();
                g.split_k = sk;
                return DK().gemm_nax(s, g);
            });
        };
        const bool rej = !try_split(17, 2, part).ok() && !try_split(16, 3, part).ok() && !try_split(16, 8, part).ok() &&
                         !try_split(16, 2, small).ok() && try_split(16, 2, part).ok() && try_split(16, 4, part).ok();
        // Auto split (split_k = 0): no part => never split; p6r off / strict => never split (bitwise == S = 1).
        bool auto_ok = true;
        for (int mode = 0; mode < 3; ++mode) {
            DqOpts o = on;
            if (mode == 1) o.p6r_bm16_opt = false;
            if (mode == 2) o.strict_rows_exact = true;
            DK().set_opts(o);
            for (uint32_t M : {4u, 8u, 12u, 16u}) {
                Buf ya = make_buf(uint64_t(M) * N * 2), y1 = make_buf(uint64_t(M) * N * 2);
                const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                    DqGemmNaxArgs g;
                    g.w = d.w;
                    g.x = dx.view();
                    g.y = ya.view();
                    g.rows = M;
                    g.amode = DqAMode::Fused;
                    if (mode != 0) g.part = part.view();  // mode 0: auto without part
                    g.split_k = 0;
                    Status r = DK().gemm_nax(s, g);
                    if (!r.ok()) return r;
                    g.y = y1.view();
                    g.part = BufferView{};
                    g.split_k = 1;
                    return DK().gemm_nax(s, g);
                });
                auto_ok &= st.ok() && same_bytes(ya, y1, uint64_t(M) * N * 2) &&
                           (mode == 0 || DK().nax_bm16_split(false, 8, M, N, K) == 1);
            }
        }
        DK().set_opts(on);
        report(rej && auto_ok, "split_k validation: rejects rows > 16, S = 3 / 8, short part; accepts S = 2 / 4 | auto: no part, "
               "DYNAMO_NO_P6R_BM16_OPT or strict_rows_exact => never split (0-bit == S = 1)");
    }
    DK().set_opts(saved);
}

void test_p6r_i2() {
    std::printf("\n-- p6r_i2: INT2 A8 on the P6Q 64x64 tile + BM16 (+ split-K): == legacy tile 0-bit, FP64 oracles, "
                "DYNAMO_NO_P6R_I2_A8 --\n");
    const DqOpts saved = DK().opts();
    MetalPipeline p64, p16;
    if (!DK().pipeline(DqKernel::NaxA8I2, &p64).ok() || !DK().pipeline(DqKernel::NaxA8Bm16I2, &p16).ok() ||
        !DK().has_kernel(DqKernel::NaxA8Bm16SkI2)) {
        note("dyn_dq_gemm_nax_a8{,_bm16,_bm16_sk}_i2 unavailable (metal4.1 TU absent) — skipped");
        return;
    }
    DqOpts on = saved;
    on.p6q_a8_nax = true;
    on.p6r_i2_a8 = true;
    on.p6r_bm16_opt = true;
    DK().set_opts(on);
    // ---------------- (1) P6R 64x64 == legacy (0-bit), BM16 rows == 64x64 rows (0-bit), split, own-q oracle ----------------
    struct GCase {
        uint32_t n, k, g;
    };
    const GCase gcases[] = {{2048, 2048, 128}, {200, 2048, 128}, {192, 4096, 128}, {256, 4096, 64}, {320, 2048, 64}};
    for (int sbf = 0; sbf < 2; ++sbf) {
        for (const GCase& c : gcases) {
            const uint32_t N = c.n, K = c.k, Mx = 130;
            HostW w = make_w(N, K, 2, c.g, 0x12A + N + K + c.g + sbf, sbf != 0);
            DevW d = upload(w);
            Buf dx = upload_vec(to_bf(llm_act(Mx, K, 0x12B + K)));
            Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
            if (!quant_a8(dx, DqSigns{}, Mx, K, q, sx)) continue;
            const std::vector<double> ref = oracle_q8(w, q.as<int8_t>(), sx.as<float>(), Mx);
            Buf part = make_buf(uint64_t(kDqNaxBm16MaxSplit) * 16 * N * 4);
            uint32_t n_ok = 0, n_cases = 0;
            double w_or = 0, w_sp = 0;
            std::string bad_at;
            for (uint32_t M : {1u, 5u, 8u, 16u, 17u, 64u, 130u}) {
                const uint64_t yb = uint64_t(M) * N * 4;
                Buf yl = make_buf(yb), yp = make_buf(yb), yr = make_buf(yb), y16 = make_buf(yb), y16n = make_buf(yb);
                Buf ys2 = make_buf(yb), ys4 = make_buf(yb);
                const bool small = M <= 16;
                RUN_OK("i2 a8 variants", {
                    const BufferView bl[7] = {d.w.q, d.w.scales, q.view(), sx.view(), yl.view(), yl.view(), yl.view()};
                    const BufferView bp[7] = {d.w.q, d.w.scales, q.view(), sx.view(), yp.view(), yp.view(), yp.view()};
                    a8_dispatch(s, p64, kDqNaxBM, a8_params(d.w, M, kDqModeOutF32 | kDqModeNoP6qA8), bl);
                    a8_dispatch(s, p64, kDqNaxBM, a8_params(d.w, M, kDqModeOutF32), bp);
                    if (small) {
                        const BufferView b16[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y16.view(), y16.view(), y16.view()};
                        const BufferView b16n[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y16n.view(), y16n.view(),
                                                    y16n.view()};
                        a8_dispatch(s, p16, kDqNaxBm16, a8_params(d.w, M, kDqModeOutF32), b16);
                        a8_dispatch(s, p16, kDqNaxBm16, a8_params(d.w, M, kDqModeOutF32 | kDqModeP6qA8NoHoist), b16n);
                    }
                    DqGemmNaxA8Args g;  // routed (BM16 for M <= 16)
                    g.w = d.w;
                    g.act.q = q.view();
                    g.act.s_x = sx.view();
                    g.y = yr.view();
                    g.rows = M;
                    g.out_f32 = true;
                    Status st = DK().gemm_nax_a8(s, g);
                    if (!st.ok() || !small) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    g.part = part.view();
                    g.split_k = 2;
                    g.y = ys2.view();
                    st = DK().gemm_nax_a8(s, g);
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    g.split_k = 4;
                    g.y = ys4.view();
                    return DK().gemm_nax_a8(s, g);
                });
                ++n_cases;
                const size_t ne = size_t(M) * N;
                bool ok = same_bytes(yl, yp, yb) && DK().nax_a8_tile(M, 2) == (small ? DqKernels::NaxTile::Bm16
                                                                                      : DqKernels::NaxTile::T64x64);
                if (small) {
                    const double e2 = rel_l2_f(y16.as<float>(), ys2.as<float>(), ne);
                    const double e4 = rel_l2_f(y16.as<float>(), ys4.as<float>(), ne);
                    w_sp = std::max(w_sp, std::max(e2, e4));
                    ok &= same_bytes(yp, y16, yb) && same_bytes(y16, y16n, yb) && same_bytes(yr, y16, yb) && e2 <= 1e-5 &&
                          e4 <= 1e-5;
                } else {
                    ok &= same_bytes(yr, yp, yb);
                }
                const double eo = compare(std::vector<double>(ref.begin(), ref.begin() + ne),
                                          std::vector<float>(yp.as<float>(), yp.as<float>() + ne)).rel_l2;
                w_or = std::max(w_or, eo);
                ok &= eo <= 1e-5;
                n_ok += ok ? 1u : 0u;
                if (!ok) bad_at += " M=" + std::to_string(M);
            }
            report(n_ok == n_cases, "a8_i2 %s G=%3u [%4u->%4u] M = 1,5,8,16,17,64,130: P6R 64x64 == legacy tile 0-bit, BM16 "
                   "(hoist16 + scalar) == 64x64 rows 0-bit, routed tile ok, split S=2/4 vs S=1 %.1e, own-q oracle %.1e: %u/%u%s",
                   sbf ? "bf16s" : "fp16s", c.g, K, N, w_sp, w_or, n_ok, n_cases, bad_at.c_str());
        }
    }
    // ---------------- (2) epilogues: BF16 tile store / residual / hc_fuse: P6R == legacy (M = 130), BM16 == 64x64 (M = 12) ----------------
    {
        const uint32_t N = 2048, K = 2048, HC = 4, Mx = 130;
        HostW w = make_w(N, K, 2, 128, 0xE21);
        DevW d = upload(w);
        Buf dx = upload_vec(to_bf(llm_act(Mx, K, 0xE22)));
        Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
        if (quant_a8(dx, DqSigns{}, Mx, K, q, sx)) {
            const std::vector<uint16_t> y0 = to_bf(rand_vec(size_t(Mx) * N, 0xE23, 1.0));
            const std::vector<uint16_t> hx0 = to_bf(rand_vec(size_t(Mx) * HC * N, 0xE24, 1.0));
            Buf dinj = upload_vec(to_bf(rand_vec(size_t(Mx) * HC, 0xE25, 1.0)));
            bool all = true;
            for (uint32_t M : {Mx, 12u}) {
                for (int ep = 0; ep < 3; ++ep) {
                    Buf y[2] = {upload_vec(y0), upload_vec(y0)};
                    Buf hx[2] = {upload_vec(hx0), upload_vec(hx0)};
                    RUN_OK("i2 a8 epilogues", {
                        for (int v = 0; v < 2; ++v) {
                            // M = 130: v0 legacy 64x64, v1 P6R 64x64 | M = 12: v0 P6R 64x64, v1 BM16.
                            const uint32_t legacy = (M == Mx && v == 0) ? kDqModeNoP6qA8 : 0u;
                            DqNaxParams p = a8_params(d.w, M, legacy | (ep == 1 ? kDqModeResidual : ep == 2 ? kDqModeHcFuse : 0u));
                            p.hc_count = ep == 2 ? HC : 0u;
                            p.hc_row_stride = HC * N;
                            p.inj_stride = HC;
                            const BufferView b[7] = {d.w.q, d.w.scales, q.view(), sx.view(), y[v].view(), hx[v].view(),
                                                     dinj.view()};
                            const bool use16 = M != Mx && v == 1;
                            a8_dispatch(s, use16 ? p16 : p64, use16 ? kDqNaxBm16 : kDqNaxBM, p, b);
                        }
                        return Status::Ok();
                    });
                    all &= same_bytes(y[0], y[1], uint64_t(M) * N * 2) && same_bytes(hx[0], hx[1], uint64_t(M) * HC * N * 2);
                }
            }
            report(all, "a8_i2 epilogues BF16 / residual / hc_fuse: P6R 64x64 == legacy (M=130, interior + edge tiles) and "
                   "BM16 == P6R 64x64 (M=12), y + hc_x 0-bit");
        }
    }
    // ---------------- (3) accuracy vs the FP32-activation FP64 oracle (FMT_INT2; target rel L2 <= 5.5e-3) ----------------
    for (uint32_t K : {2048u, 4096u}) {
        for (uint32_t M : {16u, 128u}) {
            const uint32_t N = 2048;
            HostW w = make_w(N, K, 2, 128, 0xAC2 + K);
            DevW d = upload(w);
            const std::vector<uint16_t> xb = to_bf(llm_act(M, K, 0xACD + K));
            const std::vector<float> xr = from_bf(xb);
            const HostSigns hs = make_signs(1, K, 0x5167 + K);
            Buf dbits = upload_vec(hs.bits), dx = upload_vec(xb);
            std::vector<float> xt(size_t(M) * K);
            for (uint32_t m = 0; m < M; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
            Buf q = make_buf(uint64_t(M) * K), sx = make_buf(uint64_t(M) * (K / 128) * 4), y = make_buf(uint64_t(M) * N * 4);
            Buf yb = make_buf(uint64_t(M) * N * 4), dxa = upload_vec(to_bf(xt));
            if (!quant_a8(dx, dev_signs(hs, &dbits), M, K, q, sx)) continue;
            RUN_OK("i2 a8 accuracy", {
                DqGemmNaxA8Args g;
                g.w = d.w;
                g.act.q = q.view();
                g.act.s_x = sx.view();
                g.y = y.view();
                g.rows = M;
                g.out_f32 = true;
                Status st = DK().gemm_nax_a8(s, g);
                if (!st.ok()) return st;
                DqGemmNaxArgs b;  // BF16-activation NAX i2 (64 x 64) for comparison
                b.w = d.w;
                b.x = dxa.view();
                b.y = yb.view();
                b.rows = M;
                b.amode = DqAMode::Bf16;
                b.out_f32 = true;
                return DK().gemm_nax(s, b);
            });
            const std::vector<double> ref = oracle(w, xt, M, K, all_rows(N));
            const Err e = compare(ref, std::vector<float>(y.as<float>(), y.as<float>() + size_t(M) * N));
            const Err eb = compare(ref, std::vector<float>(yb.as<float>(), yb.as<float>() + size_t(M) * N));
            report(e.rel_l2 <= 5.5e-3, "a8_i2 [%u->%u] M=%u (%s) LLM-like activations: rel L2 vs FMT_INT2 FP64 oracle "
                   "(FP32 activations) %.2e (<= 5.5e-3) | BF16-activation i2 NAX %.2e", K, N, M,
                   M <= 16 ? "BM16" : "64x64", e.rel_l2, eb.rel_l2);
        }
    }
    // ---------------- (4) rollback: DYNAMO_NO_P6R_I2_A8 / DYNAMO_NO_P6Q_A8_NAX => legacy tile; DqAMode::Int8 ----------------
    {
        const uint32_t N = 640, K = 2048, Mx = 130;
        HostW w = make_w(N, K, 2, 128, 0x7B2);
        DevW d = upload(w);
        Buf dx = upload_vec(to_bf(llm_act(Mx, K, 0x7B3)));
        Buf q = make_buf(uint64_t(Mx) * K), sx = make_buf(uint64_t(Mx) * (K / 128) * 4);
        bool ok = quant_a8(dx, DqSigns{}, Mx, K, q, sx);
        std::string why;
        for (uint32_t rows : {Mx, 12u}) {
            const uint64_t yb = uint64_t(rows) * N * 2;
            Buf yl = make_buf(yb);
            RUN_OK("i2 legacy ref", {
                const BufferView b[7] = {d.w.q, d.w.scales, q.view(), sx.view(), yl.view(), yl.view(), yl.view()};
                a8_dispatch(s, p64, kDqNaxBM, a8_params(d.w, rows, kDqModeNoP6qA8), b);
                return Status::Ok();
            });
            for (int v = 0; v < 3; ++v) {  // 0 P6R on | 1 p6r_i2_a8 off | 2 p6q_a8_nax off
                DqOpts o = on;
                o.p6r_i2_a8 = v != 1;
                o.p6q_a8_nax = v != 2;
                DK().set_opts(o);
                Buf y = make_buf(yb), yi = make_buf(yb);
                const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                    DqGemmNaxA8Args g;
                    g.w = d.w;
                    g.act.q = q.view();
                    g.act.s_x = sx.view();
                    g.y = y.view();
                    g.rows = rows;
                    Status r = DK().gemm_nax_a8(s, g);
                    if (!r.ok()) return r;
                    DqGemmNaxArgs n;
                    n.w = d.w;
                    n.x = q.view();
                    n.s_x = sx.view();
                    n.y = yi.view();
                    n.rows = rows;
                    n.amode = DqAMode::Int8;
                    return DK().gemm_nax(s, n);
                });
                const DqKernels::NaxTile t = DK().nax_a8_tile(rows, 2);
                const bool bm16_exp = v == 0 && rows <= 16;
                // P6R on: 64x64 P6R == legacy (bitwise) and BM16 == 64x64 rows => every variant equals the legacy tile.
                const bool good = st.ok() && same_bytes(y, yl, yb) && same_bytes(yi, yl, yb) &&
                                  t == (bm16_exp ? DqKernels::NaxTile::Bm16 : DqKernels::NaxTile::T64x64);
                if (!good) why += " rows=" + std::to_string(rows) + "/v" + std::to_string(v) + (st.ok() ? "" : " " + st.message);
                ok &= good;
            }
        }
        DK().set_opts(saved);
        report(ok, "INT2 A8 rollback: DYNAMO_NO_P6R_I2_A8 / DYNAMO_NO_P6Q_A8_NAX => legacy tile (no BM16); P6R on: BM16 for "
               "rows <= 16; all == legacy BF16 bytes; gemm_nax(DqAMode::Int8) == gemm_nax_a8%s", why.c_str());
    }
    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_p6r [cycles]`): within-process paired ABBA (cycle 0 dropped), COLD weights (1 GiB ring:
// verify streams every layer's weights once per step), Qwen4 dense shapes x M = 4, 5, 6, 8, 12, 16, i8 / i4, fp16 scales.
// Kernel-only per route (each route's pre-pass is shared per activation group in the graph and timed separately):
//   v0 GEMV (production: P6O / P6P exact-R R <= 8, R16 plan above, dq_gemv_split_k) on FP32 x~
//   v1..v3 BF16 BM16 (Bf16 A) split 1 / 2 / 4 (+ reduce) | v4..v6 A8 BM16 split 1 / 2 / 4 (+ reduce) |
//   v7 A8 BM16 scalar epilogue (no hoist16) | v8, v9 Fused BF16 BM16 split 1 / 2 (linear()'s route, no pre-pass) |
//   v10 FP32 rotation (GEMV pre-pass) | v11 BF16 rotation (BF16 BM16 pre-pass) | v12 q8 quantizer (A8 pre-pass).
// Machine-readable rows: `P6R_CELL bits N K M t0..t12` (us per op, median of per-cycle ABBA means).
void test_bench_p6r() {
    std::printf("\n-- bench_p6r: small-M GEMV vs BF16 BM16 (+split) vs A8 BM16 (+split), cold weights, paired ABBA x%u "
                "(cycle 0 dropped); log macmon alongside --\n", g_bench_cycles);
    bool ok = true;
    const DqOpts saved = DK().opts();
    DqOpts on = saved;
    on.nax = true;
    on.p6f_dq_nax_bm16 = true;
    on.p6q_a8_nax = true;
    DK().set_opts(on);
    MetalPipeline pq8, pwht;
    if (!DK().pipeline(DqKernel::Wht128Q8Rows, &pq8).ok() || !DK().pipeline(DqKernel::Wht128Rows, &pwht).ok()) {
        report(false, "bench_p6r: missing quantizer / rotation kernels");
        DK().set_opts(saved);
        return;
    }
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{2048, 2048}, {4096, 2048}, {2048, 4096}, {6144, 2048}, {8192, 2048}, {12288, 2048},
                            {248320, 2048}};
    const uint32_t Ms[] = {4u, 5u, 6u, 8u, 12u, 16u};
    constexpr uint32_t kMaxM = 16, kMaxK = 4096, kNv = 13;
    constexpr uint64_t kRing = 1ull << 30;
    Buf dx = upload_vec(to_bf(llm_act(kMaxM, kMaxK, 0xB6)));
    Buf xt32 = make_buf(uint64_t(kMaxM) * kMaxK * 4), xtb = make_buf(uint64_t(kMaxM) * kMaxK * 2);
    Buf q = make_buf(uint64_t(kMaxM) * kMaxK), sx = make_buf(uint64_t(kMaxM) * (kMaxK / 128) * 4);
    std::printf("  columns (us / op): GEMV | BF16 BM16 S1 S2 S4 | A8 BM16 S1 S2 S4 (scalar-epi S1) | Fused S1 S2 | pre-pass: "
                "rot32 rotbf q8 | best kernel-only route\n");
    for (uint32_t bits : {8u, 4u}) {
        MetalPipeline pa16;
        if (!DK().pipeline(dq_nax_a8_bm16_kernel(bits), &pa16).ok()) {
            report(false, "bench_p6r: missing a8 bm16 %s", bits_name(bits));
            continue;
        }
        double geo_best = 0, geo_bf = 0;
        int n_cases = 0;
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = 128u;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            const uint64_t stride = align_up(wb, 16384) + align_up(sb, 16384);
            const uint32_t copies = uint32_t(std::max<uint64_t>(2, (kRing + stride - 1) / stride));
            Buf big = make_buf(stride * copies);
            std::memset(big.as<void>(), 0x5A, size_t(stride * copies));
            for (uint32_t c = 0; c < copies; ++c) {
                uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * stride + align_up(wb, 16384));
                for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = uint16_t(0x2C00);
            }
            Buf y = make_buf(uint64_t(kMaxM) * N * 2);
            Buf part = make_buf(uint64_t(8) * kMaxM * N * 4);
            uint32_t ring = 0;
            for (uint32_t M : Ms) {
                const uint32_t iters = N > 100000u ? 3u : (N >= 8192u ? 16u : 32u);
                DqRotParams pr = q8_params(M, K, DqSigns{}, false);
                DqRotParams pw = pr;
                pw.flags = kDqRotOutBf16;
                const Status qst = run_frame([&](MetalCommandStream& s) -> Status {
                    const BufferView bq[4] = {dx.view(), dx.view(), q.view(), sx.view()};
                    q8_dispatch(s, pq8, kDqQ8Nb, pr, bq);
                    const BufferView bw[3] = {dx.view(), dx.view(), xtb.view()};
                    s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bw, 3u, &pw, sizeof(pw), 0u);
                    const BufferView bf[3] = {dx.view(), dx.view(), xt32.view()};
                    s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bf, 3u, &pr, sizeof(pr), 0u);
                    return Status::Ok();
                });
                if (!qst.ok()) {
                    report(false, "bench_p6r pre-pass: %s", qst.message.c_str());
                    ok = false;
                    continue;
                }
                auto run_v = [&](uint32_t v) -> double {
                    auto enc = [&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < iters; ++i) {
                            const uint64_t off = uint64_t(ring++ % copies) * stride;
                            const DqWeight wv{big.at(off, wb), big.at(off + align_up(wb, 16384), sb), N, K, bits, G, false};
                            Status st = Status::Ok();
                            if (v == 0) {
                                DqGemvArgs g;
                                g.w = wv;
                                g.xt = xt32.view();
                                g.y = y.view();
                                g.part = part.view();
                                g.rows = M;
                                st = DK().gemv(s, g);
                            } else if (v <= 3 || v == 8 || v == 9) {
                                DqGemmNaxArgs g;
                                g.w = wv;
                                g.x = v <= 3 ? xtb.view() : dx.view();
                                g.y = y.view();
                                g.rows = M;
                                g.amode = v <= 3 ? DqAMode::Bf16 : DqAMode::Fused;
                                g.part = part.view();
                                g.split_k = v <= 3 ? (1u << (v - 1)) : (v == 8 ? 1u : 2u);
                                st = DK().gemm_nax(s, g);
                            } else if (v <= 6) {
                                DqGemmNaxA8Args g;
                                g.w = wv;
                                g.act.q = q.view();
                                g.act.s_x = sx.view();
                                g.y = y.view();
                                g.rows = M;
                                g.part = part.view();
                                g.split_k = 1u << (v - 4);
                                st = DK().gemm_nax_a8(s, g);
                            } else if (v == 7) {
                                const BufferView b[7] = {wv.q, wv.scales, q.view(), sx.view(), y.view(), y.view(), y.view()};
                                a8_dispatch(s, pa16, kDqNaxBm16, a8_params(wv, M, kDqModeP6qA8NoHoist), b);
                            } else if (v == 10) {
                                const BufferView bf[3] = {dx.view(), dx.view(), xt32.view()};
                                s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bf, 3u, &pr,
                                                        sizeof(pr), 0u);
                            } else if (v == 11) {
                                const BufferView bw[3] = {dx.view(), dx.view(), xtb.view()};
                                s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bw, 3u, &pw,
                                                        sizeof(pw), 0u);
                            } else {
                                const BufferView bq[4] = {dx.view(), dx.view(), q.view(), sx.view()};
                                q8_dispatch(s, pq8, kDqQ8Nb, pr, bq);
                            }
                            if (!st.ok()) return st;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    };
                    return time_frame(enc, iters, &ok);
                };
                for (uint32_t v = 0; v < kNv; ++v) run_v(v);  // warm-up (pipelines, residency)
                const AbRes r = abba(kNv, g_bench_cycles, run_v);
                const double* t = r.med.data();
                const uint32_t bfi = t[1] <= t[2] && t[1] <= t[3] ? 1u : (t[2] <= t[3] ? 2u : 3u);
                const uint32_t a8i = t[4] <= t[5] && t[4] <= t[6] ? 4u : (t[5] <= t[6] ? 5u : 6u);
                const double best = std::min({t[0], t[bfi], t[a8i]});
                const char* bn = best == t[0] ? "GEMV" : best == t[bfi] ? "BF16" : "A8";
                const uint32_t bs = best == t[0] ? 0u : best == t[bfi] ? (1u << (bfi - 1)) : (1u << (a8i - 4));
                geo_best += std::log(t[0] / best);
                geo_bf += std::log(t[1] / best);
                ++n_cases;
                std::printf("  [P6R cold %s] [%4u->%6u] M=%2u | GEMV %8.1f | BF16 %8.1f %8.1f %8.1f | A8 %8.1f %8.1f %8.1f "
                            "(%8.1f) | Fused %8.1f %8.1f | pre %5.1f %5.1f %5.1f | best %s S%u: %.3fx GEMV, %.3fx BF16-S1 "
                            "(A8-S1 vs BF16-S1 %.3fx, spread %.3f..%.3f)\n",
                            bits_name(bits), K, N, M, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10],
                            t[11], t[12], bn, bs, t[0] / best, t[1] / best, t[1] / t[4], r.lo[1] / r.hi[4], r.hi[1] / r.lo[4]);
                std::printf("  P6R_CELL %u %u %u %u", bits, N, K, M);
                for (uint32_t v = 0; v < kNv; ++v) std::printf(" %.2f", t[v]);
                std::printf("\n");
            }
        }
        if (n_cases > 0) {
            std::printf("  [P6R GEOMEAN cold %s, %d cases] best route vs GEMV %.4fx | vs BF16 BM16 S1 %.4fx\n", bits_name(bits),
                        n_cases, std::exp(geo_best / n_cases), std::exp(geo_bf / n_cases));
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_p6r dispatches completed (timings are informational)");
}

// On-demand (`test_kernels_dq bench_p6r_i2 [cycles]`): INT2 A8 P6R vs legacy A8 tile vs BF16 NAX i2, paired ABBA (cycle 0
// dropped), Qwen4 dense shapes, M = 8, 16, 512, 2048, hot weights (+ cold 1 GiB ring for M <= 16), fp16 scales.
//   v0 BF16 NAX i2 (Bf16 A, 64 x 64) | v1 A8 legacy tile (DYNAMO_NO_P6R_I2_A8) | v2 A8 P6R (production: BM16 for M <= 16,
//   else the P6Q-port 64 x 64) | v3 P6R 64 x 64 tile at M <= 16, scalar epilogue at M > 16 | v4 (M <= 16) BM16 split 2.
void test_bench_p6r_i2() {
    std::printf("\n-- bench_p6r_i2: INT2 A8 P6R vs legacy A8 vs BF16 NAX, paired ABBA x%u (cycle 0 dropped); log macmon "
                "alongside --\n", g_bench_cycles);
    bool ok = true;
    const DqOpts saved = DK().opts();
    DqOpts on = saved;
    on.p6q_a8_nax = true;
    on.p6r_i2_a8 = true;
    DK().set_opts(on);
    MetalPipeline pbf, pa64, pa16, pq8, pwht;
    if (!DK().pipeline(DqKernel::NaxI2, &pbf).ok() || !DK().pipeline(DqKernel::NaxA8I2, &pa64).ok() ||
        !DK().pipeline(DqKernel::NaxA8Bm16I2, &pa16).ok() || !DK().pipeline(DqKernel::Wht128Q8Rows, &pq8).ok() ||
        !DK().pipeline(DqKernel::Wht128Rows, &pwht).ok()) {
        report(false, "bench_p6r_i2: missing kernels (metal4.1 TU?)");
        DK().set_opts(saved);
        return;
    }
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{2048, 2048}, {4096, 2048}, {2048, 4096}, {6144, 2048}, {8192, 2048}};
    const uint32_t Ms[] = {8u, 16u, 512u, 2048u};
    constexpr uint32_t kMaxM = 2048, kMaxK = 4096, bits = 2;
    constexpr uint64_t kRing = 1ull << 30;
    Buf dx = upload_vec(to_bf(llm_act(kMaxM, kMaxK, 0xB2)));
    Buf xtb = make_buf(uint64_t(kMaxM) * kMaxK * 2);
    Buf q = make_buf(uint64_t(kMaxM) * kMaxK), sx = make_buf(uint64_t(kMaxM) * (kMaxK / 128) * 4);
    for (int temp = 0; temp < 2; ++temp) {
        double g_leg = 0, g_bf = 0;
        int n_cases = 0;
        for (const Shape& sh : shapes) {
            const uint32_t K = sh.k, N = sh.n, G = 128u, KG = K / G;
            const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, G);
            const uint64_t stride = align_up(wb, 16384) + align_up(sb, 16384);
            const uint32_t copies = temp == 0 ? 1u : uint32_t(std::max<uint64_t>(2, (kRing + stride - 1) / stride));
            Buf big = make_buf(stride * copies);
            std::memset(big.as<void>(), 0x5A, size_t(stride * copies));
            for (uint32_t c = 0; c < copies; ++c) {
                uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * stride + align_up(wb, 16384));
                for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = uint16_t(0x2C00);
            }
            Buf y = make_buf(uint64_t(kMaxM) * N * 2);
            Buf part = make_buf(uint64_t(kDqNaxBm16MaxSplit) * 16 * N * 4);
            uint32_t ring = 0;
            for (uint32_t M : Ms) {
                if (temp == 1 && M > 16u) continue;
                const bool small = M <= kDqNaxBm16MaxRows;
                const uint32_t nv = small ? 5u : 4u;
                const uint64_t flop = 2ull * M * N * K;
                const uint32_t iters =
                    std::max<uint32_t>(2u, uint32_t(std::min<uint64_t>(32, 2000000000000ull / std::max<uint64_t>(flop, 1) / 100 + 1)));
                const DqRotParams pr = q8_params(M, K, DqSigns{}, false);
                DqRotParams pw = pr;
                pw.flags = kDqRotOutBf16;
                const Status qst = run_frame([&](MetalCommandStream& s) -> Status {
                    const BufferView bq[4] = {dx.view(), dx.view(), q.view(), sx.view()};
                    q8_dispatch(s, pq8, kDqQ8Nb, pr, bq);
                    const BufferView bw[3] = {dx.view(), dx.view(), xtb.view()};
                    s.dispatch_threadgroups(pwht, cdiv(M * (K / 128), 8), 1u, 1u, 256u, 1u, 1u, bw, 3u, &pw, sizeof(pw), 0u);
                    return Status::Ok();
                });
                if (!qst.ok()) {
                    report(false, "bench_p6r_i2 quant: %s", qst.message.c_str());
                    ok = false;
                    continue;
                }
                DqNaxParams pb{};
                pb.M = M; pb.N = N; pb.K = K; pb.G = G; pb.x_stride = K; pb.y_stride = N; pb.amode = 0;
                auto run_v = [&](uint32_t v) -> double {
                    auto enc = [&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < iters; ++i) {
                            const uint64_t off = uint64_t(ring++ % copies) * stride;
                            const DqWeight wv{big.at(off, wb), big.at(off + align_up(wb, 16384), sb), N, K, bits, G, false};
                            const BufferView b[7] = {wv.q, wv.scales, q.view(), sx.view(), y.view(), y.view(), y.view()};
                            Status st = Status::Ok();
                            if (v == 0) {
                                const BufferView bb[7] = {wv.q, wv.scales, xtb.view(), xtb.view(), y.view(), y.view(), y.view()};
                                s.dispatch_threadgroups(pbf, cdiv(N, kDqNaxBN), cdiv(M, kDqNaxBM), 1u, kDqNaxThreads, 1u, 1u, bb,
                                                        7u, &pb, sizeof(pb), dq_nax_tg_bytes(false, kDqNaxBM, KG, true));
                            } else if (v == 1) {
                                a8_dispatch(s, pa64, kDqNaxBM, a8_params(wv, M, kDqModeNoP6qA8), b);
                            } else if (v == 2 || v == 4) {
                                DqGemmNaxA8Args g;
                                g.w = wv;
                                g.act.q = q.view();
                                g.act.s_x = sx.view();
                                g.y = y.view();
                                g.rows = M;
                                g.part = part.view();
                                g.split_k = v == 2 ? 1u : 2u;
                                st = DK().gemm_nax_a8(s, g);
                            } else {
                                a8_dispatch(s, pa64, kDqNaxBM, a8_params(wv, M, small ? 0u : kDqModeP6qA8NoHoist), b);
                            }
                            if (!st.ok()) return st;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    };
                    return time_frame(enc, iters, &ok);
                };
                for (uint32_t v = 0; v < nv; ++v) run_v(v);
                const AbRes r = abba(nv, g_bench_cycles, run_v);
                const double* t = r.med.data();
                g_leg += std::log(t[1] / t[2]);
                g_bf += std::log(t[0] / t[2]);
                ++n_cases;
                std::printf("  [P6R-I2 %s] [%4u->%5u] M=%4u | BF16-NAX %8.1f | A8-legacy %8.1f | A8-P6R %8.1f = %.3fx legacy "
                            "(%.3f..%.3f), %.3fx BF16 | time rel. P6R: %s %.3f",
                            temp ? "cold" : "hot ", K, N, M, t[0], t[1], t[2], t[1] / t[2], r.lo[1] / r.hi[2],
                            r.hi[1] / r.lo[2], t[0] / t[2], small ? "64x64" : "nohoist", t[3] / t[2]);
                if (small) std::printf(" | BM16-S2 %.3f", t[4] / t[2]);
                std::printf(" | %.2f TOPS\n", double(flop) * 1e-6 / t[2]);
            }
        }
        if (n_cases > 0) {
            std::printf("  [P6R-I2 GEOMEAN %s, %d cases] P6R vs legacy A8 %.4fx | vs BF16 NAX %.4fx\n", temp ? "cold" : "hot",
                        n_cases, std::exp(g_leg / n_cases), std::exp(g_bf / n_cases));
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_p6r_i2 dispatches completed (timings are informational)");
}

// ---------------------------------------------------------------------------------------------------------------------
// P6U: full-dispatch-chain small-M plan (kDqP6uPlan).
// ---------------------------------------------------------------------------------------------------------------------
// Chain variants: 0 GEMV | 1..3 BF16 BM16 S1 / S2 / S4 | 4..6 A8 BM16 S1 / S2 / S4.
constexpr uint32_t kP6uNv = 7;
uint32_t p6u_variant(DqBm16Plan pl) {
    const uint32_t sl = pl.split_k >= 4 ? 2u : pl.split_k == 2 ? 1u : 0u;
    return pl.kind == DqBm16Kind::Gemv ? 0u : (pl.kind == DqBm16Kind::Bf16 ? 1u : 4u) + sl;
}
DqBm16Plan p6u_variant_plan(uint32_t v) {
    if (v == 0) return {};
    return {v <= 3 ? DqBm16Kind::Bf16 : DqBm16Kind::A8, 1u << ((v - 1) % 3)};
}
std::string p6u_cell_name(DqBm16Plan pl) {
    return pl.kind == DqBm16Kind::Gemv ? std::string("kDqP6rG")
                                       : std::string(pl.kind == DqBm16Kind::A8 ? "kDqP6rA" : "kDqP6rB") + std::to_string(pl.split_k);
}
// The P6U rule (dq_kernels.hpp) on chain medians t[kP6uNv] (t <= 0: not measured) and the P6R cell `pr`:
//   cand = the P6R rule on the chains (family split S2 iff >= 1.05, S4 iff >= 1.03; NL = BF16 iff GEMV / BF16 >= 1.03;
//          A8 iff NL / A8 >= 1.03) — a NAX cand beats the fused GEMV chain by >= 3% by construction;
//   P6R GEMV cell -> cand (promotion only at >= 3%);
//   P6R NAX cell  -> cand if GEMV / P6R-chain < 1.03 (the cliff: demote) or P6R-chain / cand >= 1.03, else unchanged.
DqBm16Plan p6u_rule(const double* t, DqBm16Plan pr) {
    auto fam = [&](uint32_t v1) {  // v1 = the family's S1 variant
        uint32_t v = v1;
        if (t[v1 + 1] > 0 && t[v1] / t[v1 + 1] >= 1.05) v = v1 + 1;
        if (t[v1 + 2] > 0 && t[v] / t[v1 + 2] >= 1.03) v = v1 + 2;
        return v;
    };
    const uint32_t bf = fam(1), a8 = fam(4);
    uint32_t cand = t[0] / t[bf] >= 1.03 ? bf : 0u;
    if (t[cand] / t[a8] >= 1.03) cand = a8;
    const uint32_t vr = p6u_variant(pr);
    if (vr == 0 || t[vr] <= 0) return p6u_variant_plan(cand);
    if (t[0] / t[vr] < 1.03 || t[vr] / t[cand] >= 1.03) return p6u_variant_plan(cand);
    return pr;
}

// Buffers of one full-chain measurement (BF16 input x, every pre-pass output, y, split-K partials, HC streams).
struct P6uChainBufs {
    Buf dx, xt32, xtb, q, sx, y[2], part[2], hx, inj;
    MetalPipeline hc;
};
// Pre-pass of a route (bit mask): 1 FP32 WHT rotation (GEMV) | 2 BF16 WHT rotation (BF16 BM16) | 4 q8 quantizer (A8 BM16).
uint32_t p6u_pre_bit(uint32_t v) { return v == 0 ? 1u : v <= 3 ? 2u : 4u; }
// Encodes the pre-passes in `mask` for an [M, K] activation (no barrier). A sibling group shares them (one per act group).
Status p6u_pre(MetalCommandStream& s, P6uChainBufs& b, uint32_t mask, uint32_t M, uint32_t K) {
    for (uint32_t bit : {1u, 2u}) {
        if ((mask & bit) == 0) continue;
        DqWhtArgs wa;
        wa.x = b.dx.view();
        wa.xt = bit == 1 ? b.xt32.view() : b.xtb.view();
        wa.rows = M;
        wa.cols = K;
        wa.block = 128;
        wa.x_stride = K;
        wa.out_stride = K;
        wa.out_bf16 = bit == 2;
        const Status st = DK().wht_rows(s, wa);
        if (!st.ok()) return st;
    }
    if (mask & 4u) {
        DqI8sArgs ia;
        ia.x = b.dx.view();
        ia.act.q = b.q.view();
        ia.act.s_x = b.sx.view();
        ia.act.x_stride = K;
        ia.rows = M;
        ia.cols = K;
        ia.x_stride = K;
        return DK().wht_i8s_prefill(s, ia);
    }
    return Status::Ok();
}
// Encodes the projection of route v after its pre-pass (qwen4_graph dq_linear), output / partials in slot `slot`:
//   v0      : gemv() (production split-K + its reduce; HcWrite fused when hc)
//   v1..v3  : gemm_nax(Bf16, S) (+ barrier + reduce) [+ barrier + standalone HcWrite]
//   v4..v6  : gemm_nax_a8(S) (+ barrier + reduce) [+ barrier + standalone HcWrite]
// HcWrite: X_s <- rA(X_s + rA(y * inj_s)), hc_count = 4, d_model = N (the graph's standalone dispatch for NAX routes).
Status p6u_body(MetalCommandStream& s, P6uChainBufs& b, uint32_t v, const DqWeight& wv, uint32_t M, bool hc,
                uint32_t slot) {
    const uint32_t N = wv.n, K = wv.k, HC = 4;
    Status st = Status::Ok();
    if (v == 0) {
        DqGemvArgs g;
        g.w = wv;
        g.xt = b.xt32.view();
        g.y = b.y[slot].view();
        g.part = b.part[slot].view();
        g.rows = M;
        g.hc_fuse = hc;
        if (hc) {
            g.hc_x = b.hx.view();  // (only the slot-0 singleton chain carries an HcWrite)
            g.hc_inj = b.inj.view();
            g.hc_count = HC;
            g.hc_row_stride = HC * N;
            g.inj_stride = HC;
        }
        return DK().gemv(s, g);
    }
    if (v <= 3) {
        DqGemmNaxArgs g;
        g.w = wv;
        g.x = b.xtb.view();
        g.x_stride = K;
        g.y = b.y[slot].view();
        g.rows = M;
        g.amode = DqAMode::Bf16;
        g.part = b.part[slot].view();
        g.split_k = 1u << (v - 1);
        st = DK().gemm_nax(s, g);
    } else {
        DqGemmNaxA8Args g;
        g.w = wv;
        g.act.q = b.q.view();
        g.act.s_x = b.sx.view();
        g.act.x_stride = K;
        g.y = b.y[slot].view();
        g.rows = M;
        g.part = b.part[slot].view();
        g.split_k = 1u << (v - 4);
        st = DK().gemm_nax_a8(s, g);
    }
    if (!st.ok() || !hc) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    // Mirrors the Qwen4 HcWrite params POD (rows, d_model, hc_count, x_row_stride, y_stride, inj_stride, pad, pad).
    const uint32_t p[8] = {M, N, HC, HC * N, N, HC, 0u, 0u};
    const BufferView hb[3] = {b.hx.view(), b.y[slot].view(), b.inj.view()};
    s.dispatch_threadgroups(b.hc, cdiv(N, 256u), M, 1u, 256u, 1u, 1u, hb, 3u, p, sizeof(p), 0u);
    return Status::Ok();
}
// ONE full chain of route v: pre-pass + barrier + projection [+ HcWrite].
Status p6u_chain(MetalCommandStream& s, P6uChainBufs& b, uint32_t v, const DqWeight& wv, uint32_t M, bool hc) {
    const Status st = p6u_pre(s, b, p6u_pre_bit(v), M, wv.k);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    return p6u_body(s, b, v, wv, M, hc, 0);
}
// A sibling pair reading the same x (GDN in_proj_qkv + in_proj_z, shared-expert gate + up): the pre-passes both routes
// need + ONE barrier + both projections back to back with NO barrier between them (the graph's sibling encode; a split
// route's own pre-reduce barrier still drains everything issued before it).
Status p6u_pair(MetalCommandStream& s, P6uChainBufs& b, uint32_t v0, uint32_t v1, const DqWeight& w0, const DqWeight& w1,
                uint32_t M) {
    Status st = p6u_pre(s, b, p6u_pre_bit(v0) | p6u_pre_bit(v1), M, w0.k);
    if (!st.ok()) return st;
    s.stage_barrier(StageBarrier::DispatchToDispatch);
    st = p6u_body(s, b, v0, w0, M, false, 0);
    if (!st.ok()) return st;
    return p6u_body(s, b, v1, w1, M, false, 1);
}

// P6U plan: DYNAMO_NO_P6U_BM16_FIX round trip, P6U on == kDqP6uPlan / off == kDqP6rPlan (every Qwen4 shape x R = 1..16),
// rollback precedence (P6R off / strict / no NAX), A8-unavailable fallback, and linear(): every P6U GEMV cell == the
// strict rows-exact linear() bitwise (0-bit), every P6U NAX cell within the P6R oracle bounds.
void test_p6u_bm16() {
    std::printf("\n-- p6u_bm16: P6U full-chain small-M plan (kDqP6uPlan) vs P6R (kDqP6rPlan), DYNAMO_NO_P6U_BM16_FIX --\n");
    const DqOpts saved = DK().opts();
    // ---------------- (1) env flag ----------------
    {
        const bool rt = env_flag_roundtrip("DYNAMO_NO_P6U_BM16_FIX", [](const DqOpts& o) { return o.p6u_bm16_fix; });
        report(rt && DqOpts{}.p6u_bm16_fix && saved.p6u_bm16_fix == !env_set("DYNAMO_NO_P6U_BM16_FIX"),
               "DYNAMO_NO_P6U_BM16_FIX: unset -> on, =1 -> off, =0 -> on; DqOpts default on; env-initialized DqKernels: "
               "p6u_bm16_fix = %d", int(saved.p6u_bm16_fix));
    }
    // ---------------- (2) constexpr table invariants (mirrors the dq_kernels.mm static_asserts at run time) ----------------
    {
        bool ok = dq_p6u_splits_fit() && dq_p6u_row_class(7) == 3 && dq_p6u_row_class(16) == kDqP6uRowClasses - 1;
        for (uint32_t b = 0; b < 2; ++b) {
            for (uint32_t s = 0; s < kDqP6uShapeClasses; ++s) {
                for (uint32_t r = 0; r < kDqP6uRowClasses; ++r) {
                    const uint8_t c = kDqP6uPlan[b][s][r];
                    const uint32_t kind = c & 3u, sk = c >> 2;
                    ok &= kind <= 2u && (sk == 1u || sk == 2u || sk == 4u) && (kind != 0u || sk == 1u);
                }
            }
        }
        report(ok, "kDqP6uPlan cells well-formed (kind G | B | A, split 1 | 2 | 4, G split 1), splits fit dq_p6r_max_split, "
               "row classes R = 4, 5, 6, 7, 8, 12, 16");
    }
    // ---------------- (2b) #19616 pins: the table is the P6U rule on both runs' chain medians ----------------
    // Every measured cell where kDqP6uPlan != kDqP6rPlan, the three run-disagreement cells and the NAX cells next to the
    // new GEMV cells, with the `P6U_CELL` medians of fleetq #19616 run 1 / run 2 (us; GEMV | BF16 S1 S2 S4 | A8 S1 S2 S4;
    // -1 = split exceeds the part scratch). Properties: the P6U cell == the rule's cell where both runs agree, else the
    // P6R cell; a NAX P6U cell beats the fused-GEMV chain by >= 3% in BOTH runs; a demoted P6R NAX cell did not clear 3%
    // in either run; every measured cell that differs from kDqP6rPlan is pinned here.
    {
        struct Pin {
            uint32_t bits, n, k, R;
            double   t[2][kP6uNv];
        };
        static const Pin pins[] = {
            // i8: promotions / demotions
            {8, 2048, 2048, 7, {{22.55, 36.79, 26.27, 21.52, 30.57, 24.28, 20.61}, {22.58, 36.23, 26.10, 21.11, 30.37, 24.28, 20.14}}},
            {8, 2048, 4096, 7, {{37.03, 64.66, 44.47, 34.78, 52.36, 41.11, 33.03}, {37.32, 65.03, 45.53, 35.83, 53.86, 41.72, 33.65}}},
            {8, 248320, 2048, 6, {{1028.00, 1163.87, -1, -1, 1146.76, -1, -1}, {1033.07, 1171.33, -1, -1, 1157.04, -1, -1}}},
            {8, 512, 2048, 8, {{12.72, 34.19, 21.62, 15.23, 26.35, 18.38, 13.42}, {12.79, 34.17, 21.76, 15.38, 26.60, 18.55, 13.50}}},
            {8, 512, 2048, 12, {{13.85, 35.23, 22.02, 15.50, 27.46, 18.62, 13.95}, {13.85, 35.34, 22.34, 15.48, 27.72, 18.78, 14.05}}},
            {8, 2048, 512, 8, {{10.37, 13.32, 11.91, 10.86, 11.24, 11.02, 10.58}, {10.41, 13.41, 11.85, 10.85, 11.37, 10.96, 10.58}}},
            // i8: run disagreement (P6R GEMV stays) / kept NAX edge cells
            {8, 4096, 2048, 7, {{30.38, 41.54, 33.00, 29.43, 36.65, 31.48, 28.68}, {30.28, 42.29, 33.27, 29.52, 36.90, 32.10, 28.55}}},
            {8, 6144, 2048, 7, {{39.20, 48.98, 42.56, 39.69, 44.23, 41.43, 37.38}, {39.32, 50.85, 43.88, 40.89, 46.03, 42.36, 38.20}}},
            {8, 512, 2048, 16, {{16.44, 31.68, 21.04, 14.53, 23.71, 17.02, 13.20}, {16.35, 31.94, 21.02, 14.46, 23.89, 17.11, 13.25}}},
            {8, 2048, 512, 12, {{12.18, 14.36, 12.18, 11.12, 12.59, 11.38, 11.07}, {12.14, 14.38, 12.15, 11.17, 12.76, 11.38, 11.08}}},
            // i4: promotion / NAX -> NAX / demotions
            {4, 2048, 4096, 4, {{24.20, 57.99, 35.79, 24.65, 46.26, 29.49, 22.29}, {24.39, 57.85, 35.96, 24.68, 46.43, 29.69, 22.45}}},
            {4, 8192, 2048, 5, {{41.41, 36.08, 35.57, 36.24, 34.33, 31.65, 30.53}, {41.70, 35.95, 35.33, 36.32, 34.27, 32.31, 31.00}}},
            {4, 12288, 2048, 5, {{59.79, 43.44, -1, -1, 45.13, -1, -1}, {59.54, 43.82, -1, -1, 45.39, -1, -1}}},
            {4, 12288, 2048, 6, {{63.77, 43.09, -1, -1, 44.70, -1, -1}, {64.17, 43.74, -1, -1, 45.16, -1, -1}}},
            {4, 512, 2048, 4, {{8.79, 31.54, 20.30, 14.55, 24.80, 17.27, 12.60}, {8.79, 31.63, 20.40, 14.66, 24.85, 17.49, 12.61}}},
            {4, 512, 2048, 5, {{9.58, 31.65, 20.33, 14.61, 24.87, 17.27, 12.60}, {9.67, 32.21, 20.62, 14.71, 24.87, 17.53, 12.67}}},
            {4, 512, 2048, 6, {{10.24, 31.63, 20.53, 14.64, 25.06, 17.48, 12.46}, {10.28, 31.89, 20.58, 14.52, 25.16, 17.60, 12.67}}},
            {4, 512, 2048, 7, {{11.39, 32.04, 20.69, 14.72, 25.30, 17.64, 12.55}, {11.32, 31.93, 20.58, 14.62, 25.30, 17.63, 12.69}}},
            {4, 512, 2048, 8, {{12.48, 32.57, 21.11, 14.81, 25.39, 17.94, 12.66}, {12.39, 32.13, 21.00, 14.66, 25.45, 17.97, 12.74}}},
            {4, 2048, 512, 4, {{7.56, 12.55, 11.54, 10.36, 11.07, 10.35, 10.03}, {7.53, 12.46, 11.59, 10.37, 11.03, 10.27, 10.02}}},
            {4, 2048, 512, 5, {{8.37, 12.55, 11.57, 10.48, 11.12, 10.44, 10.07}, {8.35, 12.52, 11.51, 10.44, 11.04, 10.37, 10.05}}},
            {4, 2048, 512, 6, {{9.07, 12.56, 11.53, 11.19, 11.12, 10.40, 10.10}, {9.05, 12.53, 11.53, 10.94, 11.06, 10.38, 10.06}}},
            {4, 2048, 512, 7, {{10.05, 12.69, 11.61, 10.57, 11.20, 10.48, 10.13}, {9.97, 12.56, 11.53, 10.51, 11.16, 10.40, 10.04}}},
            // i4: run disagreement (P6R A2 stays) / kept NAX edge cells
            {4, 8192, 2048, 6, {{44.44, 35.61, 35.32, 35.96, 34.26, 31.27, 30.43}, {45.44, 36.77, 35.59, 36.29, 34.26, 31.68, 30.68}}},
            {4, 512, 2048, 12, {{17.49, 33.84, 21.53, 15.32, 26.71, 18.32, 13.49}, {17.36, 33.35, 21.20, 15.19, 26.53, 18.31, 13.41}}},
            {4, 2048, 512, 8, {{11.06, 12.65, 11.64, 10.60, 11.17, 10.45, 10.14}, {11.04, 12.63, 11.52, 10.52, 11.20, 10.40, 10.08}}},
        };
        bool ok_rule = true, ok_gain = true, ok_cover = true;
        uint32_t n_agree = 0, n_disagree = 0, n_diff = 0;
        std::string why;
        auto at_of = [](uint32_t bits, uint32_t n, uint32_t k, uint32_t R) {
            return std::string(bits_name(bits)) + "/N" + std::to_string(n) + "/K" + std::to_string(k) + "/R" + std::to_string(R);
        };
        for (const Pin& p : pins) {
            const DqBm16Plan pr = dq_p6r_bm16_plan(p.bits, p.R, p.n, p.k), pu = dq_p6u_bm16_plan(p.bits, p.R, p.n, p.k);
            const uint32_t v1 = p6u_variant(p6u_rule(p.t[0], pr)), v2 = p6u_variant(p6u_rule(p.t[1], pr));
            const uint32_t vu = p6u_variant(pu), vr = p6u_variant(pr);
            const bool rule = v1 == v2 ? vu == v1 : vu == vr;
            ++(v1 == v2 ? n_agree : n_disagree);
            bool gain = true;
            for (uint32_t r = 0; r < 2; ++r) {
                if (vu != 0) gain &= p.t[r][vu] > 0 && p.t[r][0] / p.t[r][vu] >= 1.03;
                if (vu == 0 && vr != 0) gain &= p.t[r][vr] > 0 && p.t[r][0] / p.t[r][vr] < 1.03;
            }
            if (!rule) why += " rule:" + at_of(p.bits, p.n, p.k, p.R);
            if (!gain) why += " gain:" + at_of(p.bits, p.n, p.k, p.R);
            ok_rule &= rule;
            ok_gain &= gain;
        }
        const uint32_t ns[9] = {2048, 2048, 4096, 6144, 8192, 12288, 248320, 512, 2048};
        const uint32_t ks[9] = {2048, 4096, 2048, 2048, 2048, 2048, 2048, 2048, 512};
        for (uint32_t bits : {8u, 4u}) {
            for (uint32_t s = 0; s < 9; ++s) {
                for (uint32_t R : {4u, 5u, 6u, 7u, 8u, 12u, 16u}) {
                    const DqBm16Plan pu = dq_p6u_bm16_plan(bits, R, ns[s], ks[s]), pr = dq_p6r_bm16_plan(bits, R, ns[s], ks[s]);
                    if (p6u_variant(pu) == p6u_variant(pr)) continue;
                    ++n_diff;
                    bool pinned = false;
                    for (const Pin& p : pins) pinned |= p.bits == bits && p.n == ns[s] && p.k == ks[s] && p.R == R;
                    if (!pinned) why += " unpinned:" + at_of(bits, ns[s], ks[s], R);
                    ok_cover &= pinned;
                }
            }
        }
        ok_cover &= n_diff == 19u && n_disagree == 3u;
        report(ok_rule && ok_gain && ok_cover,
               "kDqP6uPlan == P6U rule on #19616 chain medians (%zu pinned cells): rule cell where both runs agree (%u), P6R "
               "cell where they disagree (%u) %s | NAX cells >= 3%% over the fused GEMV in both runs, demoted P6R cells < 3%% "
               "%s | %u measured cells differ from kDqP6rPlan, all pinned %s%s",
               sizeof(pins) / sizeof(pins[0]), n_agree, n_disagree, ok_rule ? "ok" : "WRONG", ok_gain ? "ok" : "WRONG", n_diff,
               ok_cover ? "ok" : "WRONG", why.c_str());
    }
    DqOpts on = saved;
    on.nax = true;
    on.p6f_dq_nax_bm16 = true;
    on.p6q_a8_nax = true;
    on.p6r_bm16_opt = true;
    on.strict_rows_exact = false;
    on.p6u_bm16_fix = true;
    DqOpts off = on;
    off.p6u_bm16_fix = false;
    struct Shape {
        uint32_t n, k;
    };
    const Shape shapes[] = {{2048, 2048}, {2048, 4096}, {4096, 2048}, {6144, 2048}, {8192, 2048}, {12288, 2048},
                            {248320, 2048}, {512, 2048}, {2048, 512}};
    // ---------------- (3) plan / route / split: P6U on == kDqP6uPlan, off == kDqP6rPlan, rollback precedence ----------------
    {
        bool ok_on = true, ok_off = true, ok_prec = true, ok_fb = true, ok_i2 = true;
        uint32_t diff = 0, demoted = 0;
        std::string why, tab;
        auto route_of = [](DqBm16Plan pl) {
            return pl.kind == DqBm16Kind::Gemv ? DqRoute::StrictGemv
                   : pl.kind == DqBm16Kind::A8 ? DqRoute::NaxA8 : DqRoute::NaxPrerot;
        };
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : shapes) {
                tab += std::string("\n    ") + bits_name(bits) + " [" + std::to_string(sh.k) + "->" + std::to_string(sh.n) + "]:";
                for (uint32_t R = 1; R <= 16; ++R) {
                    const std::string at = std::string(bits_name(bits)) + "/N" + std::to_string(sh.n) + "/K" +
                                           std::to_string(sh.k) + "/R" + std::to_string(R);
                    DK().set_opts(on);
                    const DqBm16Plan want_u = dq_p6u_bm16_plan(bits, R, sh.n, sh.k);
                    const DqBm16Plan pu = DK().bm16_plan(bits, R, sh.n, sh.k);
                    const bool g_on = pu.kind == want_u.kind && pu.split_k == want_u.split_k &&
                                      DK().route(R, bits, 128, sh.n, sh.k) == route_of(pu) &&
                                      DK().nax_a8_bm16_beneficial(bits, R, sh.n, sh.k) == (pu.kind == DqBm16Kind::A8) &&
                                      DK().nax_bm16_split(false, bits, R, sh.n, sh.k) ==
                                          dq_p6u_bm16_split(false, bits, R, sh.n, sh.k) &&
                                      DK().nax_bm16_split(true, bits, R, sh.n, sh.k) ==
                                          dq_p6u_bm16_split(true, bits, R, sh.n, sh.k) &&
                                      (pu.kind == DqBm16Kind::Gemv ||
                                       DK().nax_bm16_split(pu.kind == DqBm16Kind::A8, bits, R, sh.n, sh.k) == pu.split_k) &&
                                      (R >= 4 || pu.kind == DqBm16Kind::Gemv);
                    if (!g_on) why += " on:" + at;
                    ok_on &= g_on;
                    tab += std::string(" ") + (pu.kind == DqBm16Kind::Gemv ? "G" : pu.kind == DqBm16Kind::A8 ? "A" : "B") +
                           (pu.kind == DqBm16Kind::Gemv ? "" : std::to_string(pu.split_k));
                    // DYNAMO_NO_P6U_BM16_FIX: exactly the P6R plan / splits.
                    DK().set_opts(off);
                    const DqBm16Plan want_r = dq_p6r_bm16_plan(bits, R, sh.n, sh.k);
                    const DqBm16Plan pr = DK().bm16_plan(bits, R, sh.n, sh.k);
                    const bool g_off = pr.kind == want_r.kind && pr.split_k == want_r.split_k &&
                                       DK().route(R, bits, 128, sh.n, sh.k) == route_of(pr) &&
                                       DK().nax_bm16_split(false, bits, R, sh.n, sh.k) ==
                                           dq_p6r_bm16_split(false, bits, R, sh.n, sh.k) &&
                                       DK().nax_bm16_split(true, bits, R, sh.n, sh.k) ==
                                           dq_p6r_bm16_split(true, bits, R, sh.n, sh.k);
                    if (!g_off) why += " off:" + at;
                    ok_off &= g_off;
                    diff += (pu.kind != pr.kind || pu.split_k != pr.split_k) ? 1u : 0u;
                    demoted += (pu.kind == DqBm16Kind::Gemv && pr.kind != DqBm16Kind::Gemv) ? 1u : 0u;
                    // Rollback precedence: P6R off / strict_rows_exact / NAX off => P6U on == P6U off (route, plan, split).
                    for (int c = 0; c < 3; ++c) {
                        DqOpts a = on, b = off;
                        if (c == 0) a.p6r_bm16_opt = b.p6r_bm16_opt = false;
                        if (c == 1) a.strict_rows_exact = b.strict_rows_exact = true;
                        if (c == 2) a.nax = b.nax = false;
                        DK().set_opts(a);
                        const DqBm16Plan qa = DK().bm16_plan(bits, R, sh.n, sh.k);
                        const DqRoute ra = DK().route(R, bits, 128, sh.n, sh.k);
                        const uint32_t sa = DK().nax_bm16_split(true, bits, R, sh.n, sh.k) * 8u +
                                            DK().nax_bm16_split(false, bits, R, sh.n, sh.k);
                        DK().set_opts(b);
                        const DqBm16Plan qb = DK().bm16_plan(bits, R, sh.n, sh.k);
                        const bool g = qa.kind == qb.kind && qa.split_k == qb.split_k &&
                                       ra == DK().route(R, bits, 128, sh.n, sh.k) &&
                                       sa == DK().nax_bm16_split(true, bits, R, sh.n, sh.k) * 8u +
                                                 DK().nax_bm16_split(false, bits, R, sh.n, sh.k);
                        if (!g) why += " prec" + std::to_string(c) + ":" + at;
                        ok_prec &= g;
                    }
                    // A8 unavailable (DYNAMO_NO_P6Q_A8_NAX) with P6U: an A8 cell falls back to the BF16 BM16 tile at
                    // the BF16 family's own split (as under P6R; route NaxPrerot); every other cell is unchanged.
                    DqOpts nq = on;
                    nq.p6q_a8_nax = false;
                    DK().set_opts(nq);
                    const DqBm16Plan pn = DK().bm16_plan(bits, R, sh.n, sh.k);
                    const bool g_fb = want_u.kind == DqBm16Kind::A8
                                          ? (pn.kind == DqBm16Kind::Bf16 &&
                                             pn.split_k == DK().nax_bm16_split(false, bits, R, sh.n, sh.k) &&
                                             DK().route(R, bits, 128, sh.n, sh.k) == DqRoute::NaxPrerot)
                                          : (pn.kind == pu.kind && pn.split_k == pu.split_k);
                    if (!g_fb) why += " fb:" + at;
                    ok_fb &= g_fb;
                }
            }
        }
        // INT2: P6U never changes the int2 plan / A8 split.
        for (const Shape& sh : shapes) {
            for (uint32_t R = 1; R <= 16; ++R) {
                DK().set_opts(on);
                const DqBm16Plan a = DK().bm16_plan(2, R, sh.n, sh.k);
                const uint32_t sa = DK().nax_bm16_split(true, 2, R, sh.n, sh.k);
                DK().set_opts(off);
                const DqBm16Plan b = DK().bm16_plan(2, R, sh.n, sh.k);
                ok_i2 &= a.kind == b.kind && a.split_k == b.split_k && sa == DK().nax_bm16_split(true, 2, R, sh.n, sh.k);
            }
        }
        DK().set_opts(on);
        // With every split-K kernel present the runtime on/off diff is exactly the constexpr #19616 change list.
        bool sk_all = true;
        for (uint32_t bits : {8u, 4u}) {
            sk_all &= DK().has_kernel(dq_nax_bm16_sk_kernel(bits)) && DK().has_kernel(dq_nax_a8_bm16_sk_kernel(bits));
        }
        const DqP6uDiff want_diff = dq_p6u_diff_count();
        const bool ok_diff = !sk_all || (diff == want_diff.total && demoted == want_diff.demoted);
        report(ok_on && ok_off && ok_prec && ok_fb && ok_i2 && ok_diff,
               "P6U plan: on == kDqP6uPlan (bm16_plan / route / nax_a8_bm16_beneficial / nax_bm16_split) %s | "
               "DYNAMO_NO_P6U_BM16_FIX == kDqP6rPlan %s | P6R off / strict / NAX off: P6U on == off %s | A8 off: A8 cells "
               "-> BF16 BM16 at its own split %s | int2 unchanged %s | %u cells differ from P6R (%u demoted to GEMV; "
               "constexpr %u / %u%s) %s%s",
               ok_on ? "ok" : "WRONG", ok_off ? "ok" : "WRONG", ok_prec ? "ok" : "WRONG", ok_fb ? "ok" : "WRONG",
               ok_i2 ? "ok" : "WRONG", diff, demoted, want_diff.total, want_diff.demoted,
               sk_all ? "" : ", split-K kernels absent: not compared", ok_diff ? "ok" : "WRONG", why.c_str());
        std::printf("  P6U plan (R = 1..16; G = GEMV, B<S> = BF16 BM16 split S, A<S> = A8 BM16 split S):%s\n", tab.c_str());
    }
    // ---------------- (4) linear(): P6U GEMV cells == strict rows-exact linear() 0-bit; NAX cells vs FP64 oracle ----------------
    {
        // [2048 <- 2048] / [2048 <- 4096]: the R7 / i4 R4 promotions; [512 <- 2048] / [2048 <- 512]: the demotions;
        // [12288 <- 2048]: the i4 R5 / R6 A8 S1 -> BF16 S1 change.
        const Shape lshapes[] = {{2048, 2048}, {2048, 4096}, {4096, 2048}, {512, 2048}, {2048, 512}, {12288, 2048}};
        for (uint32_t bits : {8u, 4u}) {
            for (const Shape& sh : lshapes) {
                const uint32_t N = sh.n, K = sh.k, Mx = 16;
                HostW w = make_w(N, K, bits, 128, 0x6A1 + bits + N + K);
                DevW d = upload(w);
                const std::vector<uint16_t> xb = to_bf(llm_act(Mx, K, 0x6A2 + K));
                const std::vector<float> xr = from_bf(xb);
                const HostSigns hs = make_signs(1, K, 0x6A3 + K);
                Buf dbits = upload_vec(hs.bits), dx = upload_vec(xb);
                std::vector<float> xt(size_t(Mx) * K);
                for (uint32_t m = 0; m < Mx; ++m) cpu_rotate_row(xr.data() + size_t(m) * K, xt.data() + size_t(m) * K, K, 128, hs);
                const std::vector<double> ref = oracle(w, xt, Mx, K, all_rows(N));
                Buf ws = make_buf(DqKernels::workspace_bytes(Mx, K, N, bits));
                bool ok = true;
                uint32_t n_exact = 0, n_nax = 0;
                double worst = 0;
                std::string why;
                for (uint32_t M = 1; M <= Mx; ++M) {
                    Buf y[2] = {make_buf(uint64_t(M) * N * 2), make_buf(uint64_t(M) * N * 2)};
                    Buf yf = make_buf(uint64_t(M) * N * 4);
                    DqBm16Plan pl{};
                    for (int v = 0; v < 3; ++v) {
                        DqOpts o = on;
                        // v0 P6U !strict | v1 strict rows-exact GEMV (NAX off: StrictGemv at every R <= 16) | v2 P6U FP32 y
                        o.strict_rows_exact = v == 1;
                        o.nax = v != 1;
                        DK().set_opts(o);
                        if (v == 0) pl = DK().bm16_plan(bits, M, N, K);
                        RUN_OK("p6u linear", {
                            DqLinearArgs a;
                            a.w = d.w;
                            a.x = dx.view();
                            a.signs = dev_signs(hs, &dbits);
                            a.y = v == 2 ? yf.view() : y[v].view();
                            a.workspace = ws.view();
                            a.rows = M;
                            a.out_f32 = v == 2;
                            return DK().linear(s, a);
                        });
                    }
                    if (pl.kind == DqBm16Kind::Gemv) {
                        // 0-bit GEMV fallback invariance: P6U's GEMV cells take the identical rows-exact strict path.
                        const bool same = same_bytes(y[0], y[1], uint64_t(M) * N * 2);
                        ++n_exact;
                        if (!same) why += " R" + std::to_string(M);
                        ok &= same;
                    } else {
                        const double e = compare(std::vector<double>(ref.begin(), ref.begin() + size_t(M) * N),
                                                 std::vector<float>(yf.as<float>(), yf.as<float>() + size_t(M) * N)).rel_l2;
                        worst = std::max(worst, e);
                        ++n_nax;
                        const double bound = pl.kind == DqBm16Kind::Bf16 ? 3e-3 : 1e-2;
                        if (e > bound) why += " R" + std::to_string(M) + "(nax " + std::to_string(e) + ")";
                        ok &= e <= bound;
                    }
                }
                report(ok, "%s linear() !strict P6U [%u->%u] R = 1..16: %u GEMV cells == strict rows-exact linear() 0-bit | %u "
                       "NAX cells worst rel L2 %.2e vs FP64 oracle (BF16 <= 3e-3, A8 <= 1e-2)%s",
                       bits_name(bits), K, N, n_exact, n_nax, worst, why.c_str());
            }
        }
    }
    DK().set_opts(saved);
}

// On-demand (`test_kernels_dq bench_p6u [cycles]`): COMPLETE verify-graph chain per small-M route (p6u_chain), cold weights
// (1 GiB ring), within-process paired ABBA (cycle 0 dropped), i8 / i4 x the 7 Qwen4 dense shape classes of P6R + the two
// small P6U classes ([512 <- 2048] shared-expert gate / up, [2048 <- 512] down) x R = 4, 5, 6, 7, 8, 12, 16, fp16 scales.
// HcWrite penalty on the residual writers [2048 <- 2048] / [2048 <- 4096]. Splits beyond dq_p6r_max_split (the graph's part
// scratch) are not measured.
//   Phase 1 : singleton chain medians of every route -> the P6U rule cell (machine-readable
//             `P6U_CELL bits N K R t0..t6 p6u p6r`) and paste-ready kDqP6uPlan rows.
//   Phase 1b: sibling pairs on one shared pre-pass, no barrier between the siblings (p6u_pair): GDN in_proj_qkv [8192 <- 2048]
//             + in_proj_z [4096 <- 2048], shared-expert gate + up [512 <- 2048] x 2: GG | P6R cells | P6U rule cells |
//             BF16 pair | A8 pair (each sibling at its family's best split) (`P6U_PAIR bits name R t0..t4`).
//   Phase 2 : paired ABBA of the production plans (DqKernels::bm16_plan with p6u_bm16_fix on vs off) on every singleton cell
//             and sibling pair where the compiled-in kDqP6uPlan differs from kDqP6rPlan (`P6U_AB bits N K R t_p6r t_p6u`).
void test_bench_p6u() {
    std::printf("\n-- bench_p6u: full-chain GEMV vs BF16 BM16 vs A8 BM16 (pre-pass + barriers + split-K reduce + HcWrite), "
                "cold weights, paired ABBA x%u (cycle 0 dropped); log macmon alongside --\n", g_bench_cycles);
    bool ok = true;
    const DqOpts saved = DK().opts();
    DqOpts on = saved;
    on.nax = true;
    on.p6f_dq_nax_bm16 = true;
    on.p6q_a8_nax = true;
    on.p6r_bm16_opt = true;
    on.strict_rows_exact = false;
    DK().set_opts(on);
    struct Shape {
        uint32_t n, k;
        bool hc;
    };
    // Index = the P6U shape class (dq_p6u_shape_class).
    const Shape shapes[kDqP6uShapeClasses] = {{2048, 2048, true},   {2048, 4096, true},  {4096, 2048, false},
                                              {6144, 2048, false},  {8192, 2048, false}, {12288, 2048, false},
                                              {248320, 2048, false}, {512, 2048, false},  {2048, 512, false}};
    constexpr uint32_t kNs = kDqP6uShapeClasses, kNr = kDqP6uRowClasses;
    const uint32_t Ms[kNr] = {4u, 5u, 6u, 7u, 8u, 12u, 16u};
    constexpr uint32_t kMaxM = 16, kMaxK = 4096, kMaxN = 248320, HC = 4;
    constexpr uint64_t kRing = 1ull << 30;
    P6uChainBufs b;
    b.dx = upload_vec(to_bf(llm_act(kMaxM, kMaxK, 0xB7)));
    b.xt32 = make_buf(uint64_t(kMaxM) * kMaxK * 4);
    b.xtb = make_buf(uint64_t(kMaxM) * kMaxK * 2);
    b.q = make_buf(uint64_t(kMaxM) * kMaxK);
    b.sx = make_buf(uint64_t(kMaxM) * (kMaxK / 128) * 4);
    for (uint32_t i = 0; i < 2; ++i) {
        b.y[i] = make_buf(uint64_t(kMaxM) * (i == 0 ? kMaxN : 8192u) * 2);
        b.part[i] = make_buf(uint64_t(kDqNaxBm16MaxSplit) * kMaxM * (i == 0 ? kMaxN : 8192u) * 4);
    }
    b.hx = make_buf(uint64_t(kMaxM) * HC * 2048 * 2);
    {
        std::vector<uint16_t> inj(size_t(kMaxM) * HC, uint16_t(0x3F00));  // BF16 0.5
        b.inj = upload_vec(inj);
    }
    if (!g_gpu->dev->get_pipeline("qw4_hc_write", &b.hc).ok()) {
        report(false, "bench_p6u: HcWrite kernel absent from the metallib (standalone HcWrite penalty not measurable)");
        DK().set_opts(saved);
        return;
    }
    // Phase 1 results: [bits][shape class][row class] chain medians + derived cell.
    double med[2][kNs][kNr][kP6uNv] = {};
    DqBm16Plan cell[2][kNs][kNr] = {};
    auto make_ring = [&](uint32_t bits, uint32_t N, uint32_t K, uint64_t* stride, uint32_t* copies) {
        const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, 128);
        *stride = align_up(wb, 16384) + align_up(sb, 16384);
        *copies = uint32_t(std::max<uint64_t>(2, (kRing + *stride - 1) / *stride));
        Buf big = make_buf(*stride * *copies);
        std::memset(big.as<void>(), 0x5A, size_t(*stride * *copies));
        for (uint32_t c = 0; c < *copies; ++c) {
            uint16_t* sp = reinterpret_cast<uint16_t*>(big.as<uint8_t>() + c * *stride + align_up(wb, 16384));
            for (uint64_t i = 0; i < sb / 2; ++i) sp[i] = uint16_t(0x2C00);
        }
        return big;
    };
    // Times `vs` (chain variants) on [N, K] at M rows with paired ABBA; returns medians / lo / hi in vs order.
    auto measure = [&](uint32_t bits, const Shape& sh, uint32_t M, Buf& big, uint64_t stride, uint32_t copies,
                       uint32_t& ring, const std::vector<uint32_t>& vs) {
        const uint32_t N = sh.n, K = sh.k;
        const uint64_t wb = dq_weight_bytes(N, K, bits), sb = dq_scale_bytes(N, K, 128);
        const uint32_t iters = N > 100000u ? 3u : (N >= 8192u ? 16u : 32u);
        auto run_v = [&](uint32_t i) -> double {
            auto enc = [&](MetalCommandStream& s) -> Status {
                for (uint32_t it = 0; it < iters; ++it) {
                    const uint64_t off = uint64_t(ring++ % copies) * stride;
                    const DqWeight wv{big.at(off, wb), big.at(off + align_up(wb, 16384), sb), N, K, bits, 128u, false};
                    const Status st = p6u_chain(s, b, vs[i], wv, M, sh.hc);
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            return time_frame(enc, iters, &ok);
        };
        for (uint32_t i = 0; i < vs.size(); ++i) run_v(i);  // warm-up (pipelines, residency)
        return abba(uint32_t(vs.size()), g_bench_cycles, run_v);
    };
    // Sibling pairs (Phase 1b / 2): shape classes {a, b} reading the same x.
    struct Pair {
        const char* name;
        uint32_t    a, b;
    };
    const Pair pairs[] = {{"gdn_in_qkv+z", 4u, 2u}, {"shared_gate+up", 7u, 7u}};
    // Times sibling-pair combos `cs` ({v_a, v_b}) at M rows with paired ABBA (us per pair).
    auto measure_pair = [&](uint32_t bits, const Pair& p, uint32_t M, const std::vector<std::array<uint32_t, 2>>& cs) {
        const Shape& sa = shapes[p.a];
        const Shape& sb = shapes[p.b];
        uint64_t st_a = 0, st_b = 0;
        uint32_t cp_a = 0, cp_b = 0, ring = 0;
        Buf ra = make_ring(bits, sa.n, sa.k, &st_a, &cp_a);
        Buf rb_own;
        if (p.a != p.b) rb_own = make_ring(bits, sb.n, sb.k, &st_b, &cp_b);
        const Buf& rb = p.a != p.b ? rb_own : ra;
        if (p.a == p.b) {
            st_b = st_a;
            cp_b = cp_a;
        }
        const uint64_t wa = dq_weight_bytes(sa.n, sa.k, bits), sca = dq_scale_bytes(sa.n, sa.k, 128);
        const uint64_t wb = dq_weight_bytes(sb.n, sb.k, bits), scb = dq_scale_bytes(sb.n, sb.k, 128);
        const uint32_t iters = 16;
        auto run_v = [&](uint32_t i) -> double {
            auto enc = [&](MetalCommandStream& s) -> Status {
                for (uint32_t it = 0; it < iters; ++it) {
                    const uint32_t r0 = ring++, r1 = ring++;
                    const uint64_t oa = uint64_t(r0 % cp_a) * st_a, ob = uint64_t(r1 % cp_b) * st_b;
                    const DqWeight w0{ra.at(oa, wa), ra.at(oa + align_up(wa, 16384), sca), sa.n, sa.k, bits, 128u, false};
                    const DqWeight w1{rb.at(ob, wb), rb.at(ob + align_up(wb, 16384), scb), sb.n, sb.k, bits, 128u, false};
                    const Status st = p6u_pair(s, b, cs[i][0], cs[i][1], w0, w1, M);
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            return time_frame(enc, iters, &ok);
        };
        for (uint32_t i = 0; i < cs.size(); ++i) run_v(i);
        return abba(uint32_t(cs.size()), g_bench_cycles, run_v);
    };
    std::printf("  columns (us / full chain): GEMV | BF16 S1 S2 S4 | A8 S1 S2 S4 ('-' = split exceeds the part scratch) | "
                "P6U rule cell | P6R cell | P6R chain / P6U chain\n");
    for (uint32_t bi = 0; bi < 2; ++bi) {
        const uint32_t bits = bi == 0 ? 8u : 4u;
        double geo_lo = 0, geo_hi = 0;
        int n_lo = 0, n_hi = 0;
        for (uint32_t si = 0; si < kNs; ++si) {
            const Shape& sh = shapes[si];
            const uint32_t N = sh.n, K = sh.k;
            const uint32_t cap = dq_p6r_max_split(bits, N, K);
            uint64_t stride = 0;
            uint32_t copies = 0, ring = 0;
            Buf big = make_ring(bits, N, K, &stride, &copies);
            for (uint32_t mi = 0; mi < kNr; ++mi) {
                const uint32_t M = Ms[mi];
                std::vector<uint32_t> vs;
                for (uint32_t v = 0; v < kP6uNv; ++v) {
                    if (p6u_variant_plan(v).split_k <= cap) vs.push_back(v);
                }
                const AbRes r = measure(bits, sh, M, big, stride, copies, ring, vs);
                double* t = med[bi][si][mi];
                for (uint32_t v = 0; v < kP6uNv; ++v) t[v] = -1.0;
                for (uint32_t i = 0; i < vs.size(); ++i) t[vs[i]] = r.med[i];
                const DqBm16Plan pr = dq_p6r_bm16_plan(bits, M, N, K);
                const DqBm16Plan pu = p6u_rule(t, pr);
                cell[bi][si][mi] = pu;
                const double tr = t[p6u_variant(pr)], tu = t[p6u_variant(pu)];
                const double ratio = tr > 0 && tu > 0 ? tr / tu : 0.0;
                if (M <= 7) {
                    geo_lo += std::log(ratio);
                    ++n_lo;
                } else {
                    geo_hi += std::log(ratio);
                    ++n_hi;
                }
                std::printf("  [P6U chain %s] [%4u->%6u]%s R=%2u | GEMV %8.1f | BF16", bits_name(bits), K, N, sh.hc ? " hc" : "   ", M,
                            t[0]);
                for (uint32_t v = 1; v < kP6uNv; ++v) {
                    if (v == 4) std::printf(" | A8");
                    if (t[v] > 0) {
                        std::printf(" %8.1f", t[v]);
                    } else {
                        std::printf(" %8s", "-");
                    }
                }
                std::printf(" | P6U %-8s | P6R %-8s | %.3fx\n", p6u_cell_name(pu).c_str(), p6u_cell_name(pr).c_str(), ratio);
                std::printf("  P6U_CELL %u %u %u %u", bits, N, K, M);
                for (uint32_t v = 0; v < kP6uNv; ++v) std::printf(" %.2f", t[v]);
                std::printf(" %s %s\n", p6u_cell_name(pu).c_str(), p6u_cell_name(pr).c_str());
            }
        }
        if (n_lo > 0 && n_hi > 0) {
            std::printf("  [P6U GEOMEAN %s] P6R chain / P6U-rule chain: R = 4..7 %.4fx (%d cells) | R = 8..16 %.4fx (%d cells)\n",
                        bits_name(bits), std::exp(geo_lo / n_lo), n_lo, std::exp(geo_hi / n_hi), n_hi);
        }
    }
    std::printf("  kDqP6uPlan rows (P6U rule on this run's chain medians):\n");
    for (uint32_t bi = 0; bi < 2; ++bi) {
        for (uint32_t si = 0; si < kNs; ++si) {
            std::printf("    %s{", si == 0 ? "{" : " ");
            for (uint32_t mi = 0; mi < kNr; ++mi) std::printf("%s%s", mi ? ", " : "", p6u_cell_name(cell[bi][si][mi]).c_str());
            std::printf("}%s  // %s [%u <- %u]\n", si == kNs - 1 ? "}," : ",", bi == 0 ? "i8" : "i4", shapes[si].n,
                        shapes[si].k);
        }
    }
    // ---------------- Phase 1b: sibling pairs (one shared pre-pass, no barrier between the siblings) ----------------
    std::printf("  phase 1b: sibling pairs, us / pair: GG | P6R cells | P6U-rule cells | BF16 pair | A8 pair (family best split)\n");
    for (uint32_t bi = 0; bi < 2; ++bi) {
        const uint32_t bits = bi == 0 ? 8u : 4u;
        for (const Pair& p : pairs) {
            for (uint32_t mi = 0; mi < kNr; ++mi) {
                const uint32_t M = Ms[mi];
                auto fam_best = [&](uint32_t si, uint32_t v1) {  // the family's best split by the P6U split rule
                    const double* t = med[bi][si][mi];
                    uint32_t v = v1;
                    if (t[v1 + 1] > 0 && t[v1] / t[v1 + 1] >= 1.05) v = v1 + 1;
                    if (t[v1 + 2] > 0 && t[v] / t[v1 + 2] >= 1.03) v = v1 + 2;
                    return v;
                };
                const std::vector<std::array<uint32_t, 2>> cs = {
                    {0u, 0u},
                    {p6u_variant(dq_p6r_bm16_plan(bits, M, shapes[p.a].n, shapes[p.a].k)),
                     p6u_variant(dq_p6r_bm16_plan(bits, M, shapes[p.b].n, shapes[p.b].k))},
                    {p6u_variant(cell[bi][p.a][mi]), p6u_variant(cell[bi][p.b][mi])},
                    {fam_best(p.a, 1u), fam_best(p.b, 1u)},
                    {fam_best(p.a, 4u), fam_best(p.b, 4u)}};
                const AbRes r = measure_pair(bits, p, M, cs);
                const double* t = r.med.data();
                std::printf("  [P6U pair %s] %-14s R=%2u | GG %7.1f | P6R %s+%s %7.1f | P6U %s+%s %7.1f | BF16 %7.1f | A8 %7.1f | "
                            "P6R/GG %.3f P6U/GG %.3f\n",
                            bits_name(bits), p.name, M, t[0], p6u_cell_name(p6u_variant_plan(cs[1][0])).c_str(),
                            p6u_cell_name(p6u_variant_plan(cs[1][1])).c_str(), t[1],
                            p6u_cell_name(p6u_variant_plan(cs[2][0])).c_str(),
                            p6u_cell_name(p6u_variant_plan(cs[2][1])).c_str(), t[2], t[3], t[4], t[1] / t[0], t[2] / t[0]);
                std::printf("  P6U_PAIR %u %s %u %.2f %.2f %.2f %.2f %.2f\n", bits, p.name, M, t[0], t[1], t[2], t[3], t[4]);
            }
        }
    }
    // ---------------- Phase 2: production plans P6U (compiled-in kDqP6uPlan) vs P6R, paired ABBA ----------------
    DqOpts on_u = on, on_r = on;
    on_u.p6u_bm16_fix = true;
    on_r.p6u_bm16_fix = false;
    std::printf("  phase 2: production bm16_plan P6U (p6u_bm16_fix) vs P6R (DYNAMO_NO_P6U_BM16_FIX), cells that differ:\n");
    for (uint32_t bi = 0; bi < 2; ++bi) {
        const uint32_t bits = bi == 0 ? 8u : 4u;
        double geo[2] = {0, 0};
        int cnt[2] = {0, 0}, same = 0, worse_hi = 0;
        for (uint32_t si = 0; si < kNs; ++si) {
            const Shape& sh = shapes[si];
            uint64_t stride = 0;
            uint32_t copies = 0, ring = 0;
            bool any = false;
            for (uint32_t M : Ms) {
                DK().set_opts(on_u);
                const DqBm16Plan pu = DK().bm16_plan(bits, M, sh.n, sh.k);
                DK().set_opts(on_r);
                const DqBm16Plan pr = DK().bm16_plan(bits, M, sh.n, sh.k);
                any |= p6u_variant(pu) != p6u_variant(pr);
            }
            DK().set_opts(on);
            if (!any) {
                same += int(kNr);
                continue;
            }
            Buf big = make_ring(bits, sh.n, sh.k, &stride, &copies);
            for (uint32_t M : Ms) {
                DK().set_opts(on_u);
                const DqBm16Plan pu = DK().bm16_plan(bits, M, sh.n, sh.k);
                DK().set_opts(on_r);
                const DqBm16Plan pr = DK().bm16_plan(bits, M, sh.n, sh.k);
                DK().set_opts(on);
                if (p6u_variant(pu) == p6u_variant(pr)) {
                    ++same;
                    continue;
                }
                const AbRes r = measure(bits, sh, M, big, stride, copies, ring, {p6u_variant(pr), p6u_variant(pu)});
                const double sp = r.med[0] / r.med[1];
                const int g = M <= 7 ? 0 : 1;
                geo[g] += std::log(sp);
                ++cnt[g];
                if (g == 1 && sp < 1.0) ++worse_hi;
                std::printf("  [P6U A/B %s] [%4u->%6u]%s R=%2u | P6R %-8s %8.1f | P6U %-8s %8.1f | %.3fx (spread %.3f..%.3f)\n",
                            bits_name(bits), sh.k, sh.n, sh.hc ? " hc" : "   ", M, p6u_cell_name(pr).c_str(), r.med[0],
                            p6u_cell_name(pu).c_str(), r.med[1], sp, r.lo[0] / r.hi[1], r.hi[0] / r.lo[1]);
                std::printf("  P6U_AB %u %u %u %u %.2f %.2f\n", bits, sh.n, sh.k, M, r.med[0], r.med[1]);
            }
        }
        std::printf("  [P6U A/B GEOMEAN %s] P6U vs P6R chain speedup: R = 4..7 %.4fx (%d cells) | R = 8..16 %.4fx (%d cells, %d "
                    "slower) | %d identical cells\n", bits_name(bits), cnt[0] ? std::exp(geo[0] / cnt[0]) : 1.0, cnt[0],
                    cnt[1] ? std::exp(geo[1] / cnt[1]) : 1.0, cnt[1], worse_hi, same);
        for (const Pair& p : pairs) {
            for (uint32_t M : Ms) {
                std::array<uint32_t, 2> vu{}, vr{};
                for (uint32_t j = 0; j < 2; ++j) {
                    const Shape& sh = shapes[j == 0 ? p.a : p.b];
                    DK().set_opts(on_u);
                    vu[j] = p6u_variant(DK().bm16_plan(bits, M, sh.n, sh.k));
                    DK().set_opts(on_r);
                    vr[j] = p6u_variant(DK().bm16_plan(bits, M, sh.n, sh.k));
                }
                DK().set_opts(on);
                if (vu == vr) continue;
                const AbRes r = measure_pair(bits, p, M, {vr, vu});
                std::printf("  [P6U A/B pair %s] %-14s R=%2u | P6R %s+%s %7.1f | P6U %s+%s %7.1f | %.3fx (spread %.3f..%.3f)\n",
                            bits_name(bits), p.name, M, p6u_cell_name(p6u_variant_plan(vr[0])).c_str(),
                            p6u_cell_name(p6u_variant_plan(vr[1])).c_str(), r.med[0],
                            p6u_cell_name(p6u_variant_plan(vu[0])).c_str(), p6u_cell_name(p6u_variant_plan(vu[1])).c_str(),
                            r.med[1], r.med[0] / r.med[1], r.lo[0] / r.hi[1], r.hi[0] / r.lo[1]);
                std::printf("  P6U_AB_PAIR %u %s %u %.2f %.2f\n", bits, p.name, M, r.med[0], r.med[1]);
            }
        }
    }
    DK().set_opts(saved);
    report(ok, "bench_p6u dispatches completed (timings are informational)");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== dynamo DynamoQ kernel G0 suite (tests/test_kernels_dq) ===\n");
        Gpu gpu;
        g_gpu = &gpu;
        Status st = MetalDevice::create(&gpu.dev);
        if (!st.ok()) {
            std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
            return 77;
        }
        if (!gpu.dev->caps().supports_nax) {
            std::printf("SKIP: device %s has no NAX (Apple M5+ required)\n", gpu.dev->caps().name.c_str());
            return 77;
        }
        EngineConfig cfg{};
        const char* only = nullptr;
        for (int i = 1; i < argc; ++i) {
            const size_t n = std::strlen(argv[i]);
            if (n > 9 && std::strcmp(argv[i] + n - 9, ".metallib") == 0) {
                cfg.metallib_path = argv[i];
            } else if (only != nullptr && (std::strcmp(only, "bench_tgx") == 0 || std::strcmp(only, "bench_p6p") == 0 ||
                                           std::strcmp(only, "bench_p6p_gemv") == 0 || std::strcmp(only, "bench_p6q") == 0 ||
                                           std::strcmp(only, "bench_p6r") == 0 || std::strcmp(only, "bench_p6r_i2") == 0 ||
                                           std::strcmp(only, "bench_p6u") == 0) &&
                       std::atoi(argv[i]) >= 2) {
                g_bench_cycles = uint32_t(std::atoi(argv[i]));  // `bench_tgx <cycles>` | `bench_p6p <cycles>`
            } else {
                only = argv[i];
            }
        }
        std::string path;
        st = resolve_metallib_path(cfg, "qwen4.metallib", &path);
        if (st.ok()) st = gpu.dev->load_metallib(path);
        if (st.ok()) st = MetalCommandStream::create(*gpu.dev, kMaxArgTableSlots, &gpu.stream);
        if (st.ok()) st = gpu.dk.init(*gpu.dev);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        const DqOpts o = gpu.dk.opts();
        std::printf("Device: %s | metallib: %s | opts: nax=%d fused_wht=%d i2_nax=%d a8=%d (env) | i2 NAX kernels: %s\n",
                    gpu.dev->caps().name.c_str(), path.c_str(), int(o.nax), int(o.fused_wht), int(o.i2_nax),
                    int(o.a8_prefill), gpu.dk.has_kernel(DqKernel::NaxI2) ? "present (metal4.1)" : "absent");
        struct T {
            const char* name;
            void (*fn)();
            bool on_demand = false;  // runs only when named on the command line (benchmarks)
        };
        const T tests[] = {{"splitmix", test_splitmix}, {"pack_probe", test_pack_probe}, {"wht", test_wht},
                           {"gemv", test_gemv},         {"nax", test_nax},               {"a8", test_a8},
                           {"linear", test_linear},     {"hc_fuse", test_hc_fuse},       {"gather", test_gather},
                           {"nax_tiles", test_nax_tiles}, {"bench", test_bench},
                           {"bench_bm16", test_bench_bm16}, {"argmax_fused", test_argmax_fused},
                           {"gemv_r16", test_gemv_r16},
                           {"r16_opts", test_r16_opts},     {"bench_r16", test_bench_r16},
                           {"p6h_opts", test_p6h_opts},     {"bench_p6h", test_bench_p6h, true},
                           {"p6k_opts", test_p6k_opts},     {"bench_p6k", test_bench_p6k, true},
                           {"tgx", test_tgx},               {"tgx_opts", test_tgx_opts},
                           {"bench_tgx", test_bench_tgx, true},
                           {"p6p_bm128", test_p6p_bm128},   {"bench_p6p", test_bench_p6p, true},
                           {"p6p_gdn_out", test_p6p_gdn_out},
                           {"bench_p6p_gemv", test_bench_p6p_gemv, true},
                           {"p6q_a8", test_p6q_a8},         {"bench_p6q", test_bench_p6q, true},
                           {"p6r_bm16", test_p6r_bm16},     {"p6r_i2", test_p6r_i2},
                           {"bench_p6r", test_bench_p6r, true}, {"bench_p6r_i2", test_bench_p6r_i2, true},
                           {"p6u_bm16", test_p6u_bm16},     {"bench_p6u", test_bench_p6u, true}};
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr && std::strcmp(only, t.name) != 0) continue;
            if (only == nullptr && t.on_demand) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) report(false, "no test matched '%s'", only ? only : "");
        std::printf("\n=== DynamoQ G0 summary: %d checks, %d failures ===\n", g_checks, g_failures);
        g_gpu = nullptr;
        if (g_checks < 1) {
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

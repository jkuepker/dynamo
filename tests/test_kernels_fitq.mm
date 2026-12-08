// tests/test_kernels_fitq.mm — G0 property tests for the shared FITQ / WHT / NAX kernels (lane p6b-kernels).
//
// Spec docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §5.3:
//   P2a rows_exact : R = 1..8, row t of an R-row dispatch == the 1-row dispatch (0-bit) for every code
//                    (t2, t2p5, t3, t3p5, t4, t5, t6, plain8) x shapes [2048->{2048,8192,512}], [512->2048],
//                    [2048->248320] (full GPU dispatch over all 248,320 rows; CPU oracle on row subsets incl. the tail),
//                    split-K, routed MoE gate_up (GELU-tanh, SiLU) + down + combine; prefill vs decode parity under the
//                    default flags, DYNAMO_NO_P6B_FITQ_NAX, DYNAMO_NO_P6B_FITQ_U8DIRECT and the A8 opt-in.
//   P3a unpack     : GPU tile decode == an INT64 CPU oracle re-derived from the spec decode math (MSB-first cyclic
//                    window ending at (t+1)*kS_c, t3p5 L = 24 window, per-byte-lane coarse nibble sums, fine-bit
//                    gather table) on random + adversarial words (all-0, all-1, 0x80000001, single-bit walks at word
//                    boundaries and the ring end); z_ct int8 bounds; FP64 GEMV / NAX / int8row / MoE oracles.
//   P3b negative   : the oracle is shown to DETECT LSB-first streams, swapped fine crumbs / nibbles, a broken t3p5
//                    shift, a non-cyclic window, offset-binary vs two's-complement plain8, and a missing u8direct
//                    row_sums (Δc) compensation.
//   P3c tails      : ragged M {1,7,8,9,17,33,64,65}, N (144: 16-row tail of a 128 tile), K (272: 16-col tail of a
//                    64 chunk), exact Qwen4 / DFlash2 shapes, MoE dims (D = 2048, I = 512).
//   P3d wht        : STRICT WHT b in {32,64,128,256,2048 = H_16 ⊗ H_128}: 0 ULP vs the CPU FP32 butterfly, FP64
//                    Sylvester-matrix oracle, involution, wrong-σ detection, R = 1..8 rows-exact; FAST prefill
//                    rotation (row_sums, A8 int8 + scale).
//
// Usage: test_kernels_fitq [path/x.metallib] [test-name]. Exit 0 pass, 1 fail, 77 no Metal 4 / NAX device.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/fitq_kernels.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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


struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    FitqKernels                         fk;
};
Gpu* g_gpu = nullptr;

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
    BufferView at(uint64_t off, uint64_t len) const { return mb.view(off, len); }
    BufferView from(uint64_t off) const { return mb.view(off); }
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

#define RUN_OK(what, ...)                                                                \
    do {                                                                                 \
        const Status _st = run_frame([&](MetalCommandStream& s) -> Status { __VA_ARGS__ }); \
        if (!_st.ok()) {                                                                 \
            report(false, "%s: %s", what, _st.message.c_str());                          \
            return;                                                                      \
        }                                                                                \
    } while (0)

FitqKernels& FK() { return g_gpu->fk; }

// =====================================================================================================================
// Numeric helpers
// =====================================================================================================================
uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void fill_random(void* p, size_t bytes, uint64_t seed) {
    const size_t nw = bytes / 8;
    uint64_t* w = static_cast<uint64_t*>(p);
    const size_t chunk = size_t(1) << 20;
    dispatch_apply((nw + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        const size_t lo = c * chunk, hi = std::min(nw, lo + chunk);
        for (size_t i = lo; i < hi; ++i) w[i] = splitmix(seed ^ (i * 0xD6E8FEB86659FD93ull));
    });
    for (size_t i = nw * 8; i < bytes; ++i) static_cast<uint8_t*>(p)[i] = uint8_t(splitmix(seed + i));
}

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
double rAd(double d) { return double(rA(float(d))); }
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Independent fp16 decode (ldexp form).
double f16d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? std::ldexp(double(m), -24) : e == 31 ? INFINITY : std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

// Sylvester Hadamard entry and FP64 normalized transforms.
inline double sylv(uint32_t i, uint32_t j) { return (__builtin_popcount(i & j) & 1) ? -1.0 : 1.0; }

void fwht_d(double* v, uint32_t b) {  // unnormalized butterfly (FP64 oracle)
    for (uint32_t h = 1; h < b; h <<= 1)
        for (uint32_t i = 0; i < b; i += 2 * h)
            for (uint32_t j = i; j < i + h; ++j) {
                const double a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
}

inline uint32_t sign_bit(const uint32_t* bits, uint32_t i) { return (bits[i >> 5] >> (i & 31)) & 1u; }

// x' = Ĥ_b(σ ⊙ x) in FP64, blockwise over K.
std::vector<double> rot_in_d(const uint16_t* x, const uint32_t* signs, uint32_t K, uint32_t b) {
    std::vector<double> v(K);
    for (uint32_t i = 0; i < K; ++i) v[i] = (signs && sign_bit(signs, i)) ? -double(bf2f(x[i])) : double(bf2f(x[i]));
    if (b > 1) {
        const double inv = 1.0 / std::sqrt(double(b));
        for (uint32_t base = 0; base < K; base += b) {
            fwht_d(v.data() + base, b);
            for (uint32_t i = 0; i < b; ++i) v[base + i] *= inv;
        }
    }
    return v;
}

// =====================================================================================================================
// Tolerance helpers
// =====================================================================================================================
// Spec §3.6 G0 gate (every kernel vs the FP64 oracle on the dequantized weights): rel_l2 <= 2e-3 and
// max_abs <= 1.5e-2 * max(1, |ref|); `gate()` asserts it on top of the per-element tolerance of `ok()`.
struct Cmp {
    size_t n = 0, bad = 0, nonfinite = 0, gate_bad = 0;
    double max_err = 0, num = 0, den = 0, worst_ratio = 0;
    void add(double got, double ref, double tol) {
        ++n;
        if (!std::isfinite(got)) ++nonfinite;
        const double e = std::fabs(got - ref);
        if (!(e <= 1.5e-2 * std::max(1.0, std::fabs(ref)))) ++gate_bad;
        max_err = std::max(max_err, e);
        worst_ratio = std::max(worst_ratio, e / std::max(tol, 1e-300));
        num += (got - ref) * (got - ref);
        den += ref * ref;
        if (!(e <= tol)) ++bad;
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
    bool ok(double rel_lim = 1.0) const { return n > 0 && bad == 0 && nonfinite == 0 && rel() <= rel_lim; }
    bool gate() const { return ok(2e-3) && gate_bad == 0; }
};

// =====================================================================================================================
// INT64 CPU trellis oracle — re-derived from the spec (§2.2.1, §1.2) independently of the kernel code:
//   ring of B_c = 64 * kS_c bits; stream bit x is bit 31 - (x mod 32) of word floor(x / 32) (MSB-first);
//   x_t = the L bits ending (exclusive) at bit (t+1)*kS_c, taken cyclically mod B_c (t3p5: L = 24);
//   monolithic: r = (x*K_t & 0x87878787)*0x11 + x*K_t (mod 2^32), q[4t+j] = byte j of r;
//   split: per byte lane j, coarse = lo nibble + hi nibble of byte j of (x*K0_t) [+ lo nibble of byte j of x*K1_t]
//          (q2 / q3), fine = the f fine bits of (t, j) from the fine words, q = sc*coarse + delta*fine.
// Spec constants: §2.1.1 (L, kS = kS_c + 4f bits per 4-value step, centre, unit) + the K tables of §2.2.1.
// =====================================================================================================================
struct SpecCode {
    const char* name;
    FitqCode    code;
    int         L, ks_total, f, sc, delta;
    double      centre, unit;
    bool        q2, plain;
    int         ks_c() const { return ks_total - 4 * f; }
    int         wc() const { return 2 * ks_c(); }   // B_c / 32 = 64 kS_c / 32
    int         wf() const { return 8 * f; }        // 256 values x f bits / 32
    int         w() const { return wc() + wf(); }
};

const SpecCode kSpec[8] = {
    {"t2", FitqCode::T2, 32, 8, 0, 0, 0, 126.35546875, 0.0209, false, false},
    {"t2p5", FitqCode::T2p5, 32, 10, 0, 0, 0, 126.35546875, 0.0209, false, false},
    {"t3", FitqCode::T3, 32, 12, 0, 0, 0, 126.35546875, 0.02089974470436573, false, false},
    {"t3p5", FitqCode::T3p5, 24, 14, 2, 1, 4, 21.0, 0.14546477794647217, true, false},
    {"t4", FitqCode::T4, 32, 16, 2, 1, 4, 28.5, 0.12019883841276169, false, false},
    {"t5", FitqCode::T5, 32, 20, 3, 4, 7, 114.5, 0.033017490059137344, false, false},
    {"t6", FitqCode::T6, 32, 24, 4, 4, 3, 112.5, 0.036778420209884644, false, false},
    {"plain8", FitqCode::Plain8, 0, 0, 0, 0, 0, 128.0, 1.0, false, true},
};

const uint64_t kKsyav[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
const uint64_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
const uint64_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// Fine-bit source table for f = 3 (8 steps per 3-word group): {word, bit-within-byte} for bits 0..2.
const int kFine3[8][3][2] = {
    {{0, 0}, {0, 1}, {0, 2}}, {{0, 3}, {0, 4}, {0, 5}}, {{1, 0}, {1, 1}, {1, 2}}, {{1, 3}, {1, 4}, {1, 5}},
    {{2, 0}, {2, 1}, {2, 2}}, {{2, 3}, {2, 4}, {2, 5}}, {{0, 6}, {0, 7}, {1, 6}}, {{1, 7}, {2, 6}, {2, 7}},
};

struct Neg {  // injected decode bugs (P3b negative controls)
    bool lsb_first = false, no_wrap = false, t3p5_noshift = false, swap_fine = false;
};

void oracle_tile(const SpecCode& sc, const uint32_t* tile, uint8_t* q, Neg ng = {}) {
    const int64_t ksc = sc.ks_c(), B = 64 * ksc;
    const uint32_t* wf = tile + sc.wc();
    for (int64_t t = 0; t < 64; ++t) {
        const int64_t start = (t + 1) * ksc - sc.L;
        const int nbits = (ng.t3p5_noshift && sc.L == 24) ? 32 : sc.L;
        uint64_t x = 0;
        for (int i = 0; i < nbits; ++i) {
            int64_t pos = start + i;
            uint64_t bit = 0;
            if (!(ng.no_wrap && (pos < 0 || pos >= B))) {
                pos = ((pos % B) + B) % B;
                const uint32_t w = tile[pos / 32];
                bit = ng.lsb_first ? (w >> (pos % 32)) & 1u : (w >> (31 - pos % 32)) & 1u;
            }
            x = (x << 1) | bit;
        }
        x &= 0xFFFFFFFFull;
        for (int j = 0; j < 4; ++j) {
            int64_t v;
            if (sc.f == 0) {
                const uint64_t r1 = (x * kKsyav[t & 3]) & 0xFFFFFFFFull;
                const uint64_t r = (((r1 & 0x87878787ull) * 0x11ull) + r1) & 0xFFFFFFFFull;
                v = int64_t((r >> (8 * j)) & 0xFF);
            } else {
                const uint64_t a = (x * kK0[t & 3]) & 0xFFFFFFFFull;
                int64_t cv = int64_t((a >> (8 * j)) & 15) + int64_t((a >> (8 * j + 4)) & 15);
                if (!sc.q2) cv += int64_t((((x * kK1[t & 3]) & 0xFFFFFFFFull) >> (8 * j)) & 15);
                int64_t fv = 0;
                for (int b = 0; b < sc.f; ++b) {
                    uint32_t word, bitpos;
                    if (sc.f == 2) {
                        const int64_t s = ng.swap_fine ? 3 - (t & 3) : (t & 3);
                        word = uint32_t(t >> 2);
                        bitpos = uint32_t(8 * j + 2 * s + b);
                    } else if (sc.f == 4) {
                        const int64_t h = ng.swap_fine ? 1 - (t & 1) : (t & 1);
                        word = uint32_t(t >> 1);
                        bitpos = uint32_t(8 * j + 4 * h + b);
                    } else {
                        const int64_t s = ng.swap_fine ? ((t & 7) ^ 1) : (t & 7);
                        word = uint32_t(3 * (t >> 3) + kFine3[s][b][0]);
                        bitpos = uint32_t(8 * j + kFine3[s][b][1]);
                    }
                    fv |= int64_t((wf[word] >> bitpos) & 1u) << b;
                }
                v = sc.sc * cv + sc.delta * fv;
            }
            q[4 * t + j] = uint8_t(v);
        }
    }
}

// Decoded q for rows [n0, n0 + nrows) of an [N, K] matrix (n0, nrows multiples of 16 for packed codes).
std::vector<uint8_t> oracle_rows(const SpecCode& sc, const uint8_t* streams, uint32_t K, uint32_t n0, uint32_t nrows,
                                 Neg ng = {}) {
    std::vector<uint8_t> q(size_t(nrows) * K);
    if (sc.plain) {
        std::memcpy(q.data(), streams + size_t(n0) * K, q.size());
        return q;
    }
    const uint32_t* w = reinterpret_cast<const uint32_t*>(streams);
    uint8_t tq[256];
    for (uint32_t tn = n0 / 16; tn < (n0 + nrows) / 16; ++tn) {
        for (uint32_t kt = 0; kt < K / 16; ++kt) {
            oracle_tile(sc, w + (size_t(tn) * (K / 16) + kt) * size_t(sc.w()), tq, ng);
            for (uint32_t v = 0; v < 256; ++v) {
                q[size_t(tn * 16 + v / 16 - n0) * K + kt * 16 + v % 16] = tq[v];
            }
        }
    }
    return q;
}

// FP64 GEMV oracle for one activation row: y~ and magnitude over rows [n0, n0 + nrows).
void oracle_dot(const SpecCode& sc, const std::vector<uint8_t>& q, uint32_t K, uint32_t nrows, const double* x,
                const uint16_t* s_row, uint32_t n0, double unit, std::vector<double>* yr, std::vector<double>* mag,
                bool twos_complement_plain8 = false, bool drop_offset = false) {
    yr->assign(nrows, 0.0);
    mag->assign(nrows, 0.0);
    for (uint32_t n = 0; n < nrows; ++n) {
        double acc = 0, m = 0;
        const uint8_t* qr = q.data() + size_t(n) * K;
        for (uint32_t k = 0; k < K; ++k) {
            double w = double(qr[k]) - sc.centre;
            if (twos_complement_plain8) w = double(int8_t(qr[k]));
            if (drop_offset) w = double(qr[k]);
            acc += w * x[k];
            m += std::fabs(w * x[k]);
        }
        const double s = unit * f16d(s_row[n0 + n]);
        (*yr)[n] = acc * s;
        (*mag)[n] = m * std::fabs(s);
    }
}

// Output transform over 128-blocks (rot_out = 128) of y~ (local index 0..nrows-1 == global n0 + i).
void oracle_rot_out(std::vector<double>* y, std::vector<double>* mag, const uint32_t* out_signs, uint32_t n0) {
    const size_t n = y->size();
    std::vector<double> o(n), om(n);
    const double inv = 1.0 / std::sqrt(128.0);
    for (size_t b = 0; b < n; b += 128) {
        double msum = 0;
        for (size_t j = 0; j < 128; ++j) msum += (*mag)[b + j];
        for (size_t i = 0; i < 128; ++i) {
            double acc = 0;
            for (size_t j = 0; j < 128; ++j) acc += sylv(uint32_t(i), uint32_t(j)) * (*y)[b + j];
            acc *= inv;
            if (sign_bit(out_signs, uint32_t(n0 + b + i))) acc = -acc;
            o[b + i] = acc;
            om[b + i] = msum * inv;
        }
    }
    *y = o;
    *mag = om;
}

// =====================================================================================================================
// Shared fixtures
// =====================================================================================================================
constexpr uint32_t kLmN = 248320;
// plain8 lm_head is the largest weight; + 1 MiB slack for the per-code base offsets (4096 * code) used by test_gemv.
constexpr uint64_t kWBytes = uint64_t(kLmN) * 2048 + (uint64_t(1) << 20);

struct Fixture {
    Buf w;          // random weight bytes (valid streams for every code: any bit pattern decodes)
    Buf s_row;      // fp16 [kLmN], positive normal in [0.25, 2)
    Buf out_signs;  // [kLmN / 32]
    bool ready = false;
};
Fixture* g_fx = nullptr;

Fixture& fx() {
    if (!g_fx->ready) {
        g_fx->w = make_buf(kWBytes);
        fill_random(g_fx->w.as<uint8_t>(), kWBytes, 0xF17Bull);
        g_fx->s_row = make_buf(uint64_t(kLmN) * 2);
        uint16_t* s = g_fx->s_row.as<uint16_t>();
        for (uint32_t i = 0; i < kLmN; ++i) {
            const uint64_t h = splitmix(0x5C0ull + i);
            s[i] = uint16_t(((13 + h % 3) << 10) | ((h >> 8) & 1023));
        }
        g_fx->out_signs = make_buf(kLmN / 8 + 64);
        fill_random(g_fx->out_signs.as<uint8_t>(), kLmN / 8 + 64, 0x51605ull);
        g_fx->ready = true;
    }
    return *g_fx;
}

FitqWeight weight_view(const SpecCode& sc, uint64_t woff, uint32_t n, uint32_t k, uint32_t rot_out) {
    Fixture& f = fx();
    FitqWeight w;
    w.code = sc.code;
    w.streams = f.w.at(woff, fitq_weight_bytes(sc.code, n, k));
    w.s_row = f.s_row.at(0, uint64_t(n) * 2);
    w.out_signs = f.out_signs.at(0, uint64_t((n + 31) / 32) * 4);
    w.n = n;
    w.k = k;
    w.rot_out = rot_out;
    w.unit = float(sc.unit);
    return w;
}

// =====================================================================================================================
// P3d — WHT
// =====================================================================================================================
void cpu_wht_f32(float* v, uint32_t b, float inv) {  // spec §1.3.2 order: strides ascending, (lo+hi, lo-hi)
    for (uint32_t h = 1; h < b; h <<= 1)
        for (uint32_t i = 0; i < b; i += 2 * h)
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
    for (uint32_t i = 0; i < b; ++i) v[i] = v[i] * inv;
}

void test_wht() {
    std::printf("\n-- P3d wht_bitwise: STRICT dyn_fitq_rot_{in,out}_b{32,64,128,256,2048} + FAST prefill\n");
    const uint32_t bs[] = {32, 64, 128, 256, 2048};
    const uint32_t inv_bits[] = {0x3E3504F3u, 0x3E000000u, 0x3DB504F3u, 0x3D800000u, 0x3CB504F3u};
    for (int i = 0; i < 5; ++i) {
        const float host = 1.0f / std::sqrt(float(bs[i]));
        report(fbits(host) == inv_bits[i], "1/sqrtf(%u) == shader constant 0x%08X (host 0x%08X)", bs[i], inv_bits[i],
               fbits(host));
    }
    constexpr uint32_t R = 8, K = 4096;
    Buf x = make_buf(R * K * 2), signs = make_buf(K / 8), signs2 = make_buf(K / 8), xr = make_buf(R * K * 4),
        xr1 = make_buf(R * K * 4), zr = make_buf(R * K * 4), xb = make_buf(R * K * 2), rs = make_buf(R * 4),
        yo = make_buf(R * K * 4), yb = make_buf(R * K * 2), q = make_buf(R * K), sx = make_buf(R * K / 256 * 4),
        qs = make_buf(R * K / 256 * 4), xrr = make_buf(R * K * 4);
    uint16_t* xh = x.as<uint16_t>();
    for (uint32_t i = 0; i < R * K; ++i) {
        const uint64_t h = splitmix(0xA11CEull + i);
        float v = float(int(h % 2001) - 1000) / 512.0f;
        if (((h >> 40) & 63) == 0) v *= 16.0f;  // heavy tail
        xh[i] = f2bf(v);
    }
    fill_random(signs.as<uint8_t>(), K / 8, 0x516ull);
    uint32_t* sb = signs.as<uint32_t>();
    sb[0] |= 1u << 31;  // sign bits at word boundaries i = 31, 32, 63
    sb[1] |= 1u;
    sb[1] |= 1u << 31;
    std::memcpy(signs2.as<uint8_t>(), signs.as<uint8_t>(), K / 8);
    signs2.as<uint32_t>()[1] ^= 1u;  // "wrong seed": flip σ_32
    // FP32 y~ input for rot_out
    float* yin = yo.as<float>();
    for (uint32_t i = 0; i < R * K; ++i) yin[i] = float(int(splitmix(0xB0B0ull + i) % 4097) - 2048) / 1024.0f;
    for (uint32_t bi = 0; bi < 5; ++bi) {
        const uint32_t b = bs[bi];
        const float inv = 1.0f / std::sqrt(float(b));
        auto rin = [&](MetalCommandStream& s, const Buf& sg, const Buf& out, uint32_t rows, uint32_t row0) {
            FitqRotInArgs a;
            a.x = x.from(uint64_t(row0) * K * 2);
            a.sign_bits = sg.view();
            a.x_rot = out.from(uint64_t(row0) * K * 4);
            a.rows = rows;
            a.cols = K;
            a.rot_in = b;
            return FK().rot_in(s, a);
        };
        RUN_OK("rot_in", {
            Status st = rin(s, signs, xr, R, 0);
            for (uint32_t t = 0; st.ok() && t < R; ++t) st = rin(s, signs, xr1, 1, t);
            if (st.ok()) st = rin(s, signs2, zr, R, 0);
            return st;
        });
        // 0-ULP vs the CPU FP32 butterfly (spec order), FP64 Sylvester-matrix oracle.
        size_t ulp_bad = 0, wrong_sigma = 0;
        double worst = 0;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t base = 0; base < K; base += b) {
                std::vector<float> v(b);
                std::vector<double> xs(b);
                double nrm = 0;
                for (uint32_t i = 0; i < b; ++i) {
                    const float a = bf2f(xh[r * K + base + i]);
                    v[i] = sign_bit(sb, base + i) ? -a : a;
                    xs[i] = double(v[i]);
                    nrm += xs[i] * xs[i];
                }
                cpu_wht_f32(v.data(), b, inv);
                for (uint32_t i = 0; i < b; ++i) {
                    const float g = xr.as<float>()[r * K + base + i];
                    ulp_bad += fbits(g) != fbits(v[i]);
                    wrong_sigma += fbits(zr.as<float>()[r * K + base + i]) != fbits(v[i]);
                }
                if (r < 2 && base < 2 * b) {  // FP64 Sylvester-matrix (non-butterfly) oracle on a subset
                    for (uint32_t i = 0; i < b; ++i) {
                        double acc = 0;
                        for (uint32_t j = 0; j < b; ++j) acc += sylv(i, j) * xs[j];
                        acc /= std::sqrt(double(b));
                        worst = std::max(worst, std::fabs(double(xr.as<float>()[r * K + base + i]) - acc) /
                                                    std::sqrt(nrm));
                    }
                }
            }
        }
        report(ulp_bad == 0, "rot_in b=%-4u STRICT == CPU FP32 butterfly: %zu / %u elements differ (0 ULP)", b, ulp_bad,
               R * K);
        report(worst <= 2e-6, "rot_in b=%-4u vs FP64 Sylvester-matrix oracle: max |err|/||x|| = %.2e (<= 2e-6)", b, worst);
        bool rexact = std::memcmp(xr.as<uint8_t>(), xr1.as<uint8_t>(), R * K * 4) == 0;
        for (uint32_t rr = 2; rr < R; ++rr) {
            RUN_OK("rot_in R", { return rin(s, signs, xrr, rr, 0); });
            rexact = rexact && std::memcmp(xrr.as<uint8_t>(), xr1.as<uint8_t>(), size_t(rr) * K * 4) == 0;
        }
        report(rexact, "rot_in b=%-4u rows_exact: R=2..8 rows == R=1 dispatches (0-bit)", b);
        report(wrong_sigma > 0, "rot_in b=%-4u wrong-seed σ (σ_32 flipped) detected: %zu elements differ", b, wrong_sigma);
        // rot_out STRICT: σ_out ⊙ Ĥ(y~), FP32 and BF16 outputs, 0 ULP.
        RUN_OK("rot_out", {
            FitqRotOutArgs a;
            a.y_rot = yo.view();
            a.out_signs = signs.view();
            a.out = zr.view();
            a.rows = R;
            a.cols = K;
            a.rot_out = b;
            Status st = FK().rot_out(s, a, true);
            a.out = yb.view();
            if (st.ok()) st = FK().rot_out(s, a, false);
            return st;
        });
        size_t ob = 0, obb = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t base = 0; base < K; base += b) {
                std::vector<float> v(yin + r * K + base, yin + r * K + base + b);
                cpu_wht_f32(v.data(), b, inv);
                for (uint32_t i = 0; i < b; ++i) {
                    const float ref = sign_bit(sb, base + i) ? -v[i] : v[i];
                    ob += fbits(zr.as<float>()[r * K + base + i]) != fbits(ref);
                    obb += yb.as<uint16_t>()[r * K + base + i] != f2bf(ref);
                }
            }
        report(ob == 0 && obb == 0, "rot_out b=%-4u STRICT FP32 / BF16 out == CPU (0 ULP): %zu / %zu differ", b, ob, obb);
        // Involution: rot_out(rot_in(x)) == x (no signs) within FP32 rounding; FP64 oracle <= 1e-12.
        RUN_OK("involution", {
            FitqRotInArgs a;
            a.x = x.view();
            a.x_rot = xr.view();
            a.rows = R;
            a.cols = K;
            a.rot_in = b;
            Status st = FK().rot_in(s, a);
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            FitqRotOutArgs o;
            o.y_rot = xr.view();
            o.out = zr.view();
            o.rows = R;
            o.cols = K;
            o.rot_out = b;
            if (st.ok()) st = FK().rot_out(s, o, true);
            return st;
        });
        double inv_err = 0, inv64 = 0;
        for (uint32_t r = 0; r < R; ++r)
            for (uint32_t base = 0; base < K; base += b) {
                double nrm = 0;
                std::vector<double> v(b);
                for (uint32_t i = 0; i < b; ++i) {
                    v[i] = double(bf2f(xh[r * K + base + i]));
                    nrm += v[i] * v[i];
                }
                nrm = std::sqrt(nrm) + 1e-30;
                for (uint32_t i = 0; i < b; ++i)
                    inv_err = std::max(inv_err, std::fabs(double(zr.as<float>()[r * K + base + i]) - v[i]) / nrm);
                std::vector<double> w = v;
                fwht_d(w.data(), b);
                fwht_d(w.data(), b);
                for (uint32_t i = 0; i < b; ++i) inv64 = std::max(inv64, std::fabs(w[i] / double(b) - v[i]) / nrm);
            }
        report(inv_err <= 4e-6 && inv64 <= 1e-12, "involution b=%-4u: GPU WHT(WHT(x)) err %.2e (<= 4e-6), FP64 %.2e (<= 1e-12)",
               b, inv_err, inv64);
        // FAST prefill: x_bf16 = rA(x'), row_sums = Σ rA(x').
        RUN_OK("rot_in_prefill", {
            FitqRotInArgs a;
            a.x = x.view();
            a.sign_bits = signs.view();
            a.x_bf16 = xb.view();
            a.row_sums = rs.view();
            a.rows = R;
            a.cols = K;
            a.rot_in = b;
            return FK().rot_in_prefill(s, a);
        });
        Cmp c;
        double rs_err = 0;
        for (uint32_t r = 0; r < R; ++r) {
            const std::vector<double> ref = rot_in_d(xh + r * K, sb, K, b);
            double sum = 0, sabs = 0, nrm = 0;
            for (uint32_t i = 0; i < K; ++i) nrm += ref[i] * ref[i];
            nrm = std::sqrt(nrm / K);
            for (uint32_t i = 0; i < K; ++i) {
                const double g = bf2f(xb.as<uint16_t>()[r * K + i]);
                c.add(g, ref[i], 0.0039 * std::fabs(ref[i]) + 1e-5 * nrm);
                sum += g;
                sabs += std::fabs(g);
            }
            rs_err = std::max(rs_err, std::fabs(double(rs.as<float>()[r]) - sum) / (sabs + 1e-30));
        }
        report(c.ok() && rs_err <= 2e-6, "rot_in_prefill b=%-4u FAST: bf16 x' within 2^-8 (worst %.2f of tol), row_sums "
               "== Σ rA(x') rel %.2e", b, c.worst_ratio, rs_err);
        if (b == 256 || b == 2048) {
            RUN_OK("rot_in_prefill_a8", {
                FitqRotInArgs a;
                a.x = x.view();
                a.sign_bits = signs.view();
                a.rows = R;
                a.cols = K;
                a.rot_in = b;
                FitqA8Act act;
                act.q = q.view();
                act.s_x = sx.view();
                act.qsum = qs.view();
                return FK().rot_in_prefill_a8(s, a, act);
            });
            size_t qbad = 0, qflip = 0, qsbad = 0, range_bad = 0;
            double serr = 0;
            const uint32_t nb = K / 256;
            for (uint32_t r = 0; r < R; ++r) {
                const std::vector<double> ref = rot_in_d(xh + r * K, sb, K, b);
                for (uint32_t j = 0; j < nb; ++j) {
                    double amax = 0;
                    for (uint32_t i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(ref[j * 256 + i]));
                    const double s_ref = amax / 127.0, s_g = sx.as<float>()[r * nb + j];
                    serr = std::max(serr, std::fabs(s_g - s_ref) / std::max(s_ref, 1e-30));
                    int64_t sum = 0;
                    for (uint32_t i = 0; i < 256; ++i) {
                        const int qg = q.as<int8_t>()[r * K + j * 256 + i];
                        const int qr = int(std::nearbyint(ref[j * 256 + i] / s_ref));
                        qbad += std::abs(qg - qr) > 1;
                        qflip += qg != qr;
                        range_bad += qg < -127 || qg > 127;
                        sum += qg;
                    }
                    qsbad += sum != qs.as<int32_t>()[r * nb + j];
                }
            }
            report(qbad == 0 && range_bad == 0 && qsbad == 0 && serr <= 1e-5,
                   "rot_in_prefill_a8 b=%-4u: |q - q_ref| <= 1 (%zu tie flips), q in [-127,127], qsum exact (%zu bad), "
                   "scale rel err %.2e", b, qflip, qsbad, serr);
        }
    }
}

// =====================================================================================================================
// P3a / P3b — unpack oracle
// =====================================================================================================================
void test_unpack() {
    std::printf("\n-- P3a unpack_oracle + P3b negative controls (GPU dyn_fitq_decode_* vs INT64 spec oracle)\n");
    // Constant cross-check: spec-derived geometry vs the shader/host table (FitqCodeInfo / FitqTraits).
    bool tab = true;
    for (int c = 0; c < 8; ++c) {
        const SpecCode& sc = kSpec[c];
        const FitqCodeInfo* ci = fitq_code_info(sc.code);
        tab = tab && ci != nullptr && std::fabs(ci->centre() - sc.centre) == 0.0;
        if (!sc.plain) {
            tab = tab && int(ci->wc) == sc.wc() && int(ci->wf) == sc.wf() && int(ci->L) == sc.L &&
                  int(ci->ks) == sc.ks_c() && int(ci->f) == sc.f && int(ci->sc) == sc.sc && int(ci->delta) == sc.delta;
        }
        const int qmax = sc.f == 0 ? 255 : sc.sc * (sc.q2 ? 30 : 45) + sc.delta * ((1 << sc.f) - 1);
        tab = tab && ci->q_max == qmax && ci->q_max - ci->z <= 127 && -ci->z >= -128;
    }
    report(tab, "spec table (L, kS_c, W_c, W_f, f, sc, delta, centre, q_max, z_ct int8 bounds) == FitqCodeInfo");
    constexpr uint32_t N = 128, K = 128;  // 64 tiles per code
    for (int c = 0; c < 7; ++c) {
        const SpecCode& sc = kSpec[c];
        const uint32_t W = uint32_t(sc.w()), nt = (N / 16) * (K / 16);
        Buf st = make_buf(uint64_t(nt) * W * 4), out = make_buf(uint64_t(N) * K);
        uint32_t* w = st.as<uint32_t>();
        fill_random(w, uint64_t(nt) * W * 4, 0x7E57ull + uint64_t(c));
        const uint32_t Bc = 32u * uint32_t(sc.wc());
        const uint32_t walks[] = {0, 1, 31, 32, 33, 63, 64, Bc / 2, Bc - 33, Bc - 32, Bc - 2, Bc - 1};
        for (uint32_t i = 0; i < W; ++i) {
            w[0 * W + i] = 0u;
            w[1 * W + i] = 0xFFFFFFFFu;
            w[2 * W + i] = 0x80000001u;
        }
        for (uint32_t wi = 0; wi < sizeof(walks) / sizeof(walks[0]); ++wi) {  // single-bit walks in the coarse ring
            uint32_t* t = w + (3 + wi) * W;
            std::memset(t, 0, W * 4);
            t[walks[wi] / 32] = 1u << (31 - walks[wi] % 32);
        }
        for (uint32_t fi = 0; fi < uint32_t(sc.wf()) * 32 && fi < 32 * 4; fi += 13) {  // fine-bit walks
            uint32_t* t = w + (20 + fi / 13) * W;
            std::memset(t, 0, W * 4);
            t[sc.wc() + fi / 32] = 1u << (fi % 32);
        }
        RUN_OK("decode", { return FK().decode_tiles(s, sc.code, st.view(), out.view(), N, K); });
        const std::vector<uint8_t> ref = oracle_rows(sc, st.as<uint8_t>(), K, 0, N);
        const uint8_t* g = out.as<uint8_t>();
        size_t bad = 0, range = 0;
        int qmax = 0;
        const FitqCodeInfo* ci = fitq_code_info(sc.code);
        for (size_t i = 0; i < ref.size(); ++i) {
            bad += g[i] != ref[i];
            qmax = std::max(qmax, int(g[i]));
            range += int(g[i]) > ci->q_max || int(g[i]) - ci->z < -128 || int(g[i]) - ci->z > 127;
        }
        report(bad == 0 && range == 0, "%-5s decode == INT64 oracle on %u values (random + all-0/all-1/0x80000001 + "
               "bit walks): %zu mismatches; max q %d <= %d, q - z_ct in int8", sc.name, N * K, bad, qmax, ci->q_max);
        auto neg = [&](const char* what, Neg ng) {
            const std::vector<uint8_t> nr = oracle_rows(sc, st.as<uint8_t>(), K, 0, N, ng);
            size_t d = 0;
            for (size_t i = 0; i < nr.size(); ++i) d += nr[i] != g[i];
            report(d > 0, "%-5s negative control %-34s detected: %zu / %u values differ", sc.name, what, d, N * K);
        };
        Neg a;
        a.lsb_first = true;
        neg("(LSB-first stream bit order)", a);
        Neg b;
        b.no_wrap = true;
        neg("(non-cyclic window / broken wrap)", b);
        if (sc.L == 24) {
            Neg t;
            t.t3p5_noshift = true;
            neg("(t3p5 window without >> 8)", t);
        }
        if (sc.f > 0) {
            Neg f;
            f.swap_fine = true;
            neg(sc.f == 4 ? "(swapped lo/hi fine nibbles)" : "(swapped fine crumbs)", f);
        }
    }
}

// =====================================================================================================================
// P2a / P3a / P3c — STRICT GEMV
// =====================================================================================================================
struct Shape {
    uint32_t k, n, rot_out, split;
};

void test_gemv() {
    std::printf("\n-- P2a rows_exact + P3a/P3c GEMV oracle (dyn_fitq_gemv_*, R = 1..8)\n");
    Fixture& f = fx();
    const Shape shapes[] = {{2048, 2048, 128, 1}, {2048, 8192, 128, 1}, {2048, 512, 128, 1}, {2048, 512, 128, 4},
                            {512, 2048, 128, 1},  {2048, kLmN, 1, 1},   {272, 144, 1, 1},    {256, 384, 128, 2}};
    constexpr uint32_t R = 8;
    Buf x = make_buf(R * 2048 * 4), y8 = make_buf(uint64_t(R) * kLmN * 4), y1 = make_buf(uint64_t(R) * kLmN * 4),
        part = make_buf(uint64_t(8) * R * 8192 * 4);
    float* xf = x.as<float>();
    for (uint32_t i = 0; i < R * 2048; ++i) xf[i] = float(int(splitmix(0x1234ull + i) % 4097) - 2048) / 2048.0f;
    const uint16_t* s16 = f.s_row.as<uint16_t>();
    const uint32_t* os = f.out_signs.as<uint32_t>();
    for (int c = 0; c < 8; ++c) {
        const SpecCode& sc = kSpec[c];
        for (const Shape& sh : shapes) {
            const bool f32 = sh.rot_out == 1;
            const uint32_t esz = f32 ? 4 : 2;
            const FitqWeight w = weight_view(sc, 4096 * uint64_t(c), sh.n, sh.k, sh.rot_out);
            auto mk = [&](uint32_t rows, uint32_t r0, const Buf& y) {
                FitqGemvArgs a;
                a.code = sc.code;
                a.streams = w.streams;
                a.s_row = w.s_row;
                a.out_signs = w.out_signs;
                a.x_rot = x.from(uint64_t(r0) * sh.k * 4);
                a.y = y.from(uint64_t(r0) * sh.n * esz);
                a.part = part.view();
                a.rows = rows;
                a.n = sh.n;
                a.k = sh.k;
                a.rot_out = sh.rot_out;
                a.split_k = sh.split;
                a.x_stride = sh.k;
                a.y_stride = sh.n;
                a.unit = w.unit;
                a.out_f32 = f32;
                return a;
            };
            // R = 1 reference for every row t (written at row t of y1), then every R = 2..8 against rows 0..R-1.
            RUN_OK("gemv R=1", {
                Status st = Status::Ok();
                for (uint32_t t = 0; st.ok() && t < R; ++t) {
                    if (t > 0) s.stage_barrier(StageBarrier::DispatchToDispatch);  // split-K reuses `part`
                    st = FK().gemv(s, mk(1, t, y1));
                }
                return st;
            });
            bool exact = true;
            uint32_t first_bad_r = 0;
            for (uint32_t rr = 2; rr <= R; ++rr) {
                RUN_OK("gemv R", { return FK().gemv(s, mk(rr, 0, y8)); });
                if (std::memcmp(y8.as<uint8_t>(), y1.as<uint8_t>(), size_t(rr) * sh.n * esz) != 0) {
                    if (exact) first_bad_r = rr;
                    exact = false;
                }
            }
            // FP64 oracle on sampled 128-row blocks (first, middle, last incl. the tail) for rows 0, 3, 7.
            Cmp cmp;
            const uint32_t blk = std::min(128u, sh.n);
            const uint32_t starts[] = {0, ((sh.n / 2) / 16) * 16 / blk * blk, sh.n - blk};
            for (uint32_t n0 : starts) {
                const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 4096 * uint64_t(c), sh.k, n0, blk);
                for (uint32_t r : {0u, 3u, 7u}) {
                    std::vector<double> xd(xf + r * sh.k, xf + r * sh.k + sh.k), yr, mag;
                    oracle_dot(sc, q, sh.k, blk, xd.data(), s16, n0, sc.plain ? 1.0 : double(float(sc.unit)), &yr, &mag);
                    if (!f32) oracle_rot_out(&yr, &mag, os, n0);
                    for (uint32_t i = 0; i < blk; ++i) {
                        const size_t idx = size_t(r) * sh.n + n0 + i;
                        const double g = f32 ? double(y8.as<float>()[idx]) : double(bf2f(y8.as<uint16_t>()[idx]));
                        cmp.add(g, yr[i], (f32 ? 0.0 : 0.0039 * std::fabs(yr[i])) + 2e-5 * mag[i]);
                    }
                }
            }
            char rmsg[32];
            std::snprintf(rmsg, sizeof rmsg, exact ? "0-bit" : "MISMATCH at R=%u", first_bad_r);
            report(exact && cmp.gate(), "%-6s [%4u->%6u] rot_out %-3u split %u: R=2..8 rows == R=1 %s; oracle %zu pts "
                   "rel_l2 %.2e max_err %.2e (worst %.2f of tol) %zu bad", sc.name, sh.k, sh.n, sh.rot_out, sh.split,
                   rmsg, cmp.n, cmp.rel(), cmp.max_err, cmp.worst_ratio, cmp.bad + cmp.gate_bad);
            if (sc.plain && sh.n == 2048 && sh.k == 2048) {  // P3b plain8 signedness negative control
                const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 4096 * uint64_t(c), sh.k, 0, 128);
                std::vector<double> xd(xf, xf + sh.k), yr, mag;
                oracle_dot(sc, q, sh.k, 128, xd.data(), s16, 0, 1.0, &yr, &mag, true);
                oracle_rot_out(&yr, &mag, os, 0);
                Cmp nc;
                for (uint32_t i = 0; i < 128; ++i)
                    nc.add(double(bf2f(y8.as<uint16_t>()[i])), yr[i], 0.0039 * std::fabs(yr[i]) + 2e-5 * mag[i]);
                report(nc.bad > 0, "plain8 negative control (two's-complement u8 instead of offset-binary u8 - 128) "
                       "detected: %zu / 128 outputs out of tolerance", nc.bad);
            }
        }
    }
}

// =====================================================================================================================
// P3a / P3b / P3c — FAST NAX GEMM (direct), ragged M / N / K, u8direct, A8
// =====================================================================================================================
void test_nax() {
    std::printf("\n-- P3a/P3c NAX GEMM oracle (dyn_fitq_gemm_nax_*), ragged M/N/K, u8direct Δc, A8\n");
    Fixture& f = fx();
    constexpr uint32_t MM = 65, KM = 2048;
    Buf xb = make_buf(MM * KM * 2), rs = make_buf(MM * 4), rs0 = make_buf(MM * 4), y = make_buf(MM * 256 * 4);
    uint16_t* xh = xb.as<uint16_t>();
    for (uint32_t i = 0; i < MM * KM; ++i) xh[i] = f2bf(float(int(splitmix(0xCAFEull + i) % 4001) - 2000) / 2048.0f);
    const uint16_t* s16 = f.s_row.as<uint16_t>();
    const uint32_t* os = f.out_signs.as<uint32_t>();
    const uint32_t Ms[] = {1, 7, 8, 9, 17, 33, 64, 65};
    struct NShape {
        uint32_t k, n, rot_out;
    };
    const NShape shapes[] = {{2048, 256, 128}, {272, 144, 1}};
    for (int c = 0; c < 8; ++c) {
        const SpecCode& sc = kSpec[c];
        for (const NShape& sh : shapes) {
            const bool f32 = sh.rot_out == 1;
            const FitqWeight w = weight_view(sc, 8192 * uint64_t(c), sh.n, sh.k, sh.rot_out);
            for (uint32_t m = 0; m < MM; ++m) {
                double sum = 0;
                for (uint32_t k = 0; k < sh.k; ++k) sum += bf2f(xh[m * sh.k + k]);
                rs.as<float>()[m] = float(sum);
            }
            const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 8192 * uint64_t(c), sh.k, 0, sh.n);
            std::vector<std::vector<double>> yref(MM), ymag(MM);
            for (uint32_t m = 0; m < MM; ++m) {
                std::vector<double> xd(sh.k);
                for (uint32_t k = 0; k < sh.k; ++k) xd[k] = bf2f(xh[m * sh.k + k]);
                oracle_dot(sc, q, sh.k, sh.n, xd.data(), s16, 0, sc.plain ? 1.0 : double(float(sc.unit)), &yref[m],
                           &ymag[m]);
                if (!f32) oracle_rot_out(&yref[m], &ymag[m], os, 0);
            }
            const int nu8 = (sc.plain && sh.k % 128 == 0) ? 2 : 1;
            for (int u8 = 0; u8 < nu8; ++u8) {
                Cmp cmp;
                for (uint32_t M : Ms) {
                    std::memset(y.as<uint8_t>(), 0xFF, size_t(y.mb.size));
                    RUN_OK("gemm_nax", {
                        FitqGemmNaxArgs a;
                        a.code = sc.code;
                        a.streams = w.streams;
                        a.s_row = w.s_row;
                        a.out_signs = w.out_signs;
                        a.x_bf16 = xb.view();
                        a.row_sums = rs.view();
                        a.y = y.view();
                        a.rows = M;
                        a.n = sh.n;
                        a.k = sh.k;
                        a.rot_out = sh.rot_out;
                        a.unit = w.unit;
                        a.u8_direct = u8 != 0;
                        return FK().gemm_nax(s, a, f32);
                    });
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t n = 0; n < sh.n; ++n) {
                            const size_t idx = size_t(m) * sh.n + n;
                            const double g = f32 ? double(y.as<float>()[idx]) : double(bf2f(y.as<uint16_t>()[idx]));
                            cmp.add(g, yref[m][n], (f32 ? 0.0 : 0.0039 * std::fabs(yref[m][n])) + 2e-5 * ymag[m][n]);
                        }
                }
                report(cmp.gate(), "%-6s%s [%4u->%3u] rot_out %-3u M in {1,7,8,9,17,33,64,65}: %zu pts rel_l2 %.2e max_err "
                       "%.2e (worst %.2f of tol) %zu bad", sc.name, u8 ? "_u8direct" : (sc.plain ? " (xor)  " : "         "),
                       sh.k, sh.n, sh.rot_out, cmp.n, cmp.rel(), cmp.max_err, cmp.worst_ratio, cmp.bad + cmp.gate_bad);
                if (u8 == 1) {  // P3b: missing Δc (row_sums) compensation must be detected, GPU- and oracle-side
                    RUN_OK("gemm_nax u8 nc", {
                        FitqGemmNaxArgs a;
                        a.code = sc.code;
                        a.streams = w.streams;
                        a.s_row = w.s_row;
                        a.out_signs = w.out_signs;
                        a.x_bf16 = xb.view();
                        a.row_sums = rs0.view();
                        a.y = y.view();
                        a.rows = 33;
                        a.n = sh.n;
                        a.k = sh.k;
                        a.rot_out = sh.rot_out;
                        a.unit = w.unit;
                        a.u8_direct = true;
                        return FK().gemm_nax(s, a, f32);
                    });
                    Cmp nc;
                    for (uint32_t m = 0; m < 33; ++m)
                        for (uint32_t n = 0; n < sh.n; ++n)
                            nc.add(bf2f(y.as<uint16_t>()[m * sh.n + n]), yref[m][n],
                                   0.0039 * std::fabs(yref[m][n]) + 2e-5 * ymag[m][n]);
                    std::vector<double> xd(sh.k), yr, mg;
                    for (uint32_t k = 0; k < sh.k; ++k) xd[k] = bf2f(xh[k]);
                    oracle_dot(sc, q, sh.k, sh.n, xd.data(), s16, 0, 1.0, &yr, &mg, false, true);
                    oracle_rot_out(&yr, &mg, os, 0);
                    size_t od = 0;
                    RUN_OK("gemm_nax u8", {
                        FitqGemmNaxArgs a;
                        a.code = sc.code;
                        a.streams = w.streams;
                        a.s_row = w.s_row;
                        a.out_signs = w.out_signs;
                        a.x_bf16 = xb.view();
                        a.row_sums = rs.view();
                        a.y = y.view();
                        a.rows = 1;
                        a.n = sh.n;
                        a.k = sh.k;
                        a.rot_out = sh.rot_out;
                        a.unit = w.unit;
                        a.u8_direct = true;
                        return FK().gemm_nax(s, a, f32);
                    });
                    for (uint32_t n = 0; n < sh.n; ++n)
                        od += std::fabs(double(bf2f(y.as<uint16_t>()[n])) - yr[n]) > 0.0039 * std::fabs(yr[n]) + 2e-5 * mg[n];
                    report(nc.bad > 0 && od > 0, "plain8_u8direct negative control: zeroed row_sums (missing -128 Σx') "
                           "-> %zu / %zu out of tol; oracle without Δc vs GPU -> %zu / %u differ", nc.bad, nc.n, od, sh.n);
                }
            }
        }
    }
    // A8 (opt-in): rot_in_prefill_a8 -> gemm_nax_a8 vs an oracle on the GPU's own (q, s_x).
    {
        constexpr uint32_t K = 2048, N = 256, M = 65;
        Buf x = make_buf(M * K * 2), signs = make_buf(K / 8), q = make_buf(M * K), sx = make_buf(M * K / 256 * 4),
            qs = make_buf(M * K / 256 * 4), ya = make_buf(M * N * 2);
        for (uint32_t i = 0; i < M * K; ++i) x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0xA8ull + i) % 3001) - 1500) / 700.0f);
        fill_random(signs.as<uint8_t>(), K / 8, 0xA85ull);
        for (int c = 0; c < 8; ++c) {
            const SpecCode& sc = kSpec[c];
            const FitqWeight w = weight_view(sc, 8192 * uint64_t(c), N, K, 128);
            Cmp cmp;
            for (uint32_t Mr : {9u, 64u, 65u}) {
                RUN_OK("a8", {
                    FitqRotInArgs a;
                    a.x = x.view();
                    a.sign_bits = signs.view();
                    a.rows = Mr;
                    a.cols = K;
                    a.rot_in = 2048;
                    FitqA8Act act;
                    act.q = q.view();
                    act.s_x = sx.view();
                    act.qsum = qs.view();
                    Status st = FK().rot_in_prefill_a8(s, a, act);
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    FitqGemmNaxA8Args g;
                    g.w = w;
                    g.act = act;
                    g.y = ya.view();
                    g.rows = Mr;
                    if (st.ok()) st = FK().gemm_nax_a8(s, g);
                    return st;
                });
                const std::vector<uint8_t> qw = oracle_rows(sc, f.w.as<uint8_t>() + 8192 * uint64_t(c), K, 0, N);
                for (uint32_t m : {0u, Mr / 2, Mr - 1}) {
                    std::vector<double> xd(K);
                    for (uint32_t k = 0; k < K; ++k)
                        xd[k] = double(q.as<int8_t>()[m * K + k]) * double(sx.as<float>()[m * (K / 256) + k / 256]);
                    std::vector<double> yr, mag;
                    oracle_dot(sc, qw, K, N, xd.data(), s16, 0, sc.plain ? 1.0 : double(float(sc.unit)), &yr, &mag);
                    oracle_rot_out(&yr, &mag, os, 0);
                    for (uint32_t n = 0; n < N; ++n)
                        cmp.add(bf2f(ya.as<uint16_t>()[m * N + n]), yr[n], 0.0039 * std::fabs(yr[n]) + 2e-5 * mag[n]);
                }
            }
            report(cmp.gate(), "%-6s A8 int8 x int8 -> int32 [2048->256] M in {9,64,65} vs oracle on (q, s_x): %zu pts "
                   "rel_l2 %.2e max_err %.2e (worst %.2f of tol)", sc.name, cmp.n, cmp.rel(), cmp.max_err, cmp.worst_ratio);
        }
    }
}

// =====================================================================================================================
// P3c — NAX GEMM at the exact Qwen4 projection shapes ([2048->8192], [2048->512], lm_head [2048->248320] FP32) under
// the ragged M sweep; FP64 oracle on sampled 128-row blocks (first / middle / last) for rows {0, M/2, M-1}.
// Codes: t3 (monolithic), t4 (split q3 + fine), t3p5 (split q2, L = 24), plain8 (XOR-staged and u8direct).
// =====================================================================================================================
void test_nax_shapes() {
    std::printf("\n-- P3c NAX GEMM at exact Qwen4 shapes x ragged M (dyn_fitq_gemm_nax_*, sampled-block FP64 oracle)\n");
    Fixture& f = fx();
    constexpr uint32_t MM = 65, K = 2048;
    Buf xb = make_buf(MM * K * 2), rs = make_buf(MM * 4), y = make_buf(uint64_t(MM) * kLmN * 4);
    uint16_t* xh = xb.as<uint16_t>();
    for (uint32_t i = 0; i < MM * K; ++i) xh[i] = f2bf(float(int(splitmix(0x5EA7ull + i) % 4001) - 2000) / 2048.0f);
    for (uint32_t m = 0; m < MM; ++m) {
        double sum = 0;
        for (uint32_t k = 0; k < K; ++k) sum += bf2f(xh[m * K + k]);
        rs.as<float>()[m] = float(sum);
    }
    const uint16_t* s16 = f.s_row.as<uint16_t>();
    const uint32_t* os = f.out_signs.as<uint32_t>();
    const uint32_t Ms[] = {1, 7, 8, 9, 17, 33, 64, 65};
    struct NShape {
        uint32_t n, rot_out;
    };
    const NShape shapes[] = {{8192, 128}, {512, 128}, {kLmN, 1}};
    const int codes[] = {2, 4, 3, 7};
    for (int c : codes) {
        const SpecCode& sc = kSpec[c];
        const uint64_t woff = 8192 * uint64_t(c);
        for (const NShape& sh : shapes) {
            const bool f32 = sh.rot_out == 1;
            const FitqWeight w = weight_view(sc, woff, sh.n, K, sh.rot_out);
            const uint32_t starts[] = {0, (sh.n / 2) / 128 * 128, sh.n - 128};
            std::vector<uint8_t> qb[3];
            for (int b = 0; b < 3; ++b) qb[b] = oracle_rows(sc, f.w.as<uint8_t>() + woff, K, starts[b], 128);
            for (int u8 = 0; u8 < (sc.plain ? 2 : 1); ++u8) {
                Cmp cmp;
                for (uint32_t M : Ms) {
                    RUN_OK("gemm_nax shape", {
                        FitqGemmNaxArgs a;
                        a.code = sc.code;
                        a.streams = w.streams;
                        a.s_row = w.s_row;
                        a.out_signs = w.out_signs;
                        a.x_bf16 = xb.view();
                        a.row_sums = rs.view();
                        a.y = y.view();
                        a.rows = M;
                        a.n = sh.n;
                        a.k = K;
                        a.rot_out = sh.rot_out;
                        a.unit = w.unit;
                        a.u8_direct = u8 != 0;
                        return FK().gemm_nax(s, a, f32);
                    });
                    for (uint32_t m : {0u, M / 2, M - 1}) {
                        std::vector<double> xd(K);
                        for (uint32_t k = 0; k < K; ++k) xd[k] = bf2f(xh[m * K + k]);
                        for (int b = 0; b < 3; ++b) {
                            std::vector<double> yr, mag;
                            oracle_dot(sc, qb[b], K, 128, xd.data(), s16, starts[b],
                                       sc.plain ? 1.0 : double(float(sc.unit)), &yr, &mag);
                            if (!f32) oracle_rot_out(&yr, &mag, os, starts[b]);
                            for (uint32_t i = 0; i < 128; ++i) {
                                const size_t idx = size_t(m) * sh.n + starts[b] + i;
                                const double g = f32 ? double(y.as<float>()[idx]) : double(bf2f(y.as<uint16_t>()[idx]));
                                cmp.add(g, yr[i], (f32 ? 0.0 : 0.0039 * std::fabs(yr[i])) + 2e-5 * mag[i]);
                            }
                        }
                    }
                }
                report(cmp.gate(), "%-6s%s [2048->%6u] rot_out %-3u M in {1,7,8,9,17,33,64,65}: %zu pts rel_l2 %.2e "
                       "max_err %.2e (worst %.2f of tol) %zu bad", sc.name,
                       u8 ? "_u8direct" : (sc.plain ? " (xor)  " : "         "), sh.n, sh.rot_out, cmp.n, cmp.rel(),
                       cmp.max_err, cmp.worst_ratio, cmp.bad + cmp.gate_bad);
            }
        }
    }
}

// =====================================================================================================================
// Routed linear(): prefill vs decode parity under default + rollback flags
// =====================================================================================================================
void test_linear() {
    std::printf("\n-- P2a prefill vs decode parity: FitqKernels::linear under default / DYNAMO_NO_P6B_FITQ_NAX / "
                "DYNAMO_NO_P6B_FITQ_U8DIRECT / DYNAMO_P6_A8_PREFILL\n");
    Fixture& f = fx();
    constexpr uint32_t MM = 65;
    struct L {
        int c;
        uint32_t k, n, rot_in;
    };
    const L cases[] = {{6, 2048, 2048, 2048}, {3, 2048, 2048, 2048}, {0, 2048, 2048, 2048}, {7, 2048, 2048, 2048},
                       {4, 512, 2048, 256}};
    const uint32_t Ms[] = {1, 7, 8, 9, 17, 33, 64, 65};
    Buf x = make_buf(MM * 2048 * 2), signs = make_buf(2048 / 8), y = make_buf(MM * 2048 * 2), yd = make_buf(MM * 2048 * 2),
        y1 = make_buf(2048 * 2), ws = make_buf(fitq_linear_workspace_bytes(MM, 2048, 2048, 1));
    for (uint32_t i = 0; i < MM * 2048; ++i) x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x11ull + i) % 2001) - 1000) / 400.0f);
    fill_random(signs.as<uint8_t>(), 2048 / 8, 0x1515ull);
    const uint16_t* s16 = f.s_row.as<uint16_t>();
    const uint32_t* os = f.out_signs.as<uint32_t>();
    const FitqOpts saved = FK().opts();
    struct Mode {
        const char* name;
        FitqOpts    o;
    };
    FitqOpts o_def, o_nonax, o_nou8, o_a8;
    o_nonax.nax = false;
    o_nou8.u8direct = false;
    o_a8.a8_prefill = true;
    const Mode modes[] = {{"default", o_def}, {"NO_P6B_FITQ_NAX", o_nonax}, {"NO_P6B_FITQ_U8DIRECT", o_nou8}, {"A8_PREFILL", o_a8}};
    for (const L& lc : cases) {
        const SpecCode& sc = kSpec[lc.c];
        const FitqWeight w = weight_view(sc, 65536 * uint64_t(lc.c), lc.n, lc.k, 128);
        const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 65536 * uint64_t(lc.c), lc.k, 0, 256);
        auto lin = [&](MetalCommandStream& s, uint32_t rows, uint32_t r0, const Buf& out) {
            FitqLinearArgs a;
            a.w = w;
            a.x = x.from(uint64_t(r0) * lc.k * 2);
            a.sign_in = signs.view();
            a.y = out.view();
            a.workspace = ws.view();
            a.rows = rows;
            a.rot_in = lc.rot_in;
            return FK().linear(s, a);
        };
        for (const Mode& md : modes) {
            if (md.o.a8_prefill == false && md.o.u8direct == false && !sc.plain) continue;  // u8direct only for plain8
            FK().set_opts(md.o);
            Cmp oracle_cmp, strict_cmp, a8_cmp;
            bool rows_exact = true;
            for (uint32_t M : Ms) {
                RUN_OK("linear", { return lin(s, M, 0, y); });
                // Decode reference: STRICT path for the same rows.
                FK().set_opts(o_nonax);
                RUN_OK("linear strict", { return lin(s, M, 0, yd); });
                FK().set_opts(md.o);
                const bool strict_route = M < kFitqNaxMinRows || !md.o.nax;
                if (strict_route) {
                    rows_exact = rows_exact && std::memcmp(y.as<uint8_t>(), yd.as<uint8_t>(), size_t(M) * lc.n * 2) == 0;
                    for (uint32_t t : {0u, M / 2, M - 1}) {  // row t == 1-row call (0-bit)
                        RUN_OK("linear 1-row", { return lin(s, 1, t, y1); });
                        rows_exact = rows_exact &&
                                     std::memcmp(y.as<uint16_t>() + size_t(t) * lc.n, y1.as<uint16_t>(), lc.n * 2) == 0;
                    }
                }
                const bool a8 = md.o.a8_prefill && M >= kFitqA8MinRows && md.o.nax;
                for (uint32_t m : {0u, M - 1}) {
                    std::vector<double> xr = rot_in_d(x.as<uint16_t>() + size_t(m) * lc.k, signs.as<uint32_t>(), lc.k,
                                                      lc.rot_in);
                    if (!strict_route && !a8) {  // spec §2.3.3: the NAX A operand is rA(x') (BF16), Δc uses the same values
                        for (double& v : xr) v = rAd(v);
                    }
                    std::vector<double> yr, mag;
                    oracle_dot(sc, q, lc.k, 256, xr.data(), s16, 0, sc.plain ? 1.0 : double(float(sc.unit)), &yr, &mag);
                    oracle_rot_out(&yr, &mag, os, 0);
                    for (uint32_t n = 0; n < 256; ++n) {
                        const double g = bf2f(y.as<uint16_t>()[size_t(m) * lc.n + n]);
                        (a8 ? a8_cmp : oracle_cmp).add(g, yr[n], 0.0039 * std::fabs(yr[n]) + (a8 ? 2e-2 : 4e-3) * mag[n]);
                        strict_cmp.add(g, double(bf2f(yd.as<uint16_t>()[size_t(m) * lc.n + n])),
                                       0.0079 * std::fabs(yr[n]) + (a8 ? 2e-2 : 4e-3) * mag[n]);
                    }
                }
            }
            // BF16 / FP32-activation routes: spec G0 gate vs FP64. A8 rows (M >= 64, opt-in) quantize the activations to
            // int8 (G2-tolerance route per spec §2.3.3): loose composite bound here; the A8 kernel itself is gated in
            // test_nax on its own (q, s_x).
            const bool a8_ok = a8_cmp.n == 0 || a8_cmp.ok(5e-2);
            report(rows_exact && oracle_cmp.gate() && a8_ok && strict_cmp.ok(md.o.a8_prefill ? 5e-2 : 1e-2),
                   "%-6s [%4u->%4u] rot_in %-4u %-21s M in {1..65}: STRICT rows 0-bit == 1-row %s; vs FP64 rel_l2 %.2e "
                   "(%zu bad)%s; prefill vs decode rel_l2 %.2e", sc.name, lc.k, lc.n, lc.rot_in, md.name,
                   rows_exact ? "yes" : "NO", oracle_cmp.rel(), oracle_cmp.bad + oracle_cmp.gate_bad,
                   a8_cmp.n ? (a8_ok ? "; A8 rows ok" : "; A8 rows FAIL") : "", strict_cmp.rel());
        }
    }
    FK().set_opts(saved);
}

// =====================================================================================================================
// Routed MoE: STRICT rows-exact (GELU-tanh, SiLU), FP64 oracle, NAX prefill parity + rollback
// =====================================================================================================================
void test_moe() {
    std::printf("\n-- P2a rows_exact routed MoE (dyn_fitq_moe_*), FP64 oracle, NAX grouped prefill parity + rollback\n");
    Fixture& f = fx();
    constexpr uint32_t E = 6, D = 2048, I = 512, TOPK = 4, TMAX = 40;
    const int gu_code[E] = {6, 5, 4, 3, 2, 7};
    const int dn_code[E] = {5, 6, 0, 4, 1, 2};
    Buf ws = make_buf(fitq_moe_workspace_bytes(TMAX, TOPK, D, I)), refs_gu = make_buf(E * sizeof(FitqExpertRef)),
        refs_dn = make_buf(E * sizeof(FitqExpertRef)), sgu = make_buf(D / 8), sdn = make_buf(E * I / 8),
        x = make_buf(TMAX * D * 2), ids = make_buf(TMAX * TOPK * 4), wts = make_buf(TMAX * TOPK * 2),
        out = make_buf(TMAX * D * 2), out1 = make_buf(D * 2), outn = make_buf(TMAX * D * 2), outg = make_buf(8 * D * 2), outs = make_buf(8 * D * 2);
    fill_random(sgu.as<uint8_t>(), D / 8, 0x60ull);
    fill_random(sdn.as<uint8_t>(), E * I / 8, 0xD0ull);
    FitqExpertRef hg[E], hd[E];
    const uint64_t base = 16ull << 20;
    // gate_up unit scaled (power-of-two, exact) so that gate / up pre-activations are O(1): there GELU-tanh and SiLU
    // differ materially (at |g| >> 1 both degenerate to ReLU and the activation selector would go untested).
    double gu_unit[E];
    for (uint32_t e = 0; e < E; ++e) {
        const SpecCode& g = kSpec[gu_code[e]];
        const SpecCode& d = kSpec[dn_code[e]];
        gu_unit[e] = g.plain ? 1.0 / 4096.0 : double(float(g.unit)) / 128.0;
        hg[e].streams = f.w.from(base + uint64_t(e) * (4u << 20)).gpu_addr;
        hg[e].s_row = f.s_row.from(uint64_t(e) * 2048).gpu_addr;
        hg[e].out_signs = f.out_signs.from(uint64_t(e) * 256).gpu_addr;
        hg[e].unit = float(gu_unit[e]);
        hg[e].ct = fitq_code_info(g.code)->ct;
        hd[e].streams = f.w.from(base + uint64_t(e) * (4u << 20) + (2u << 20)).gpu_addr;
        hd[e].s_row = f.s_row.from(uint64_t(e + E) * 4096).gpu_addr;
        hd[e].out_signs = f.out_signs.from(uint64_t(e + E) * 256).gpu_addr;
        hd[e].sign_in = sdn.from(uint64_t(e) * I / 8).gpu_addr;
        hd[e].unit = float(d.unit);
        hd[e].ct = fitq_code_info(d.code)->ct;
    }
    std::memcpy(refs_gu.as<uint8_t>(), hg, sizeof hg);
    std::memcpy(refs_dn.as<uint8_t>(), hd, sizeof hd);
    for (uint32_t i = 0; i < TMAX * D; ++i) x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x3E0ull + i) % 2001) - 1000) / 300.0f);
    for (uint32_t t = 0; t < TMAX; ++t) {
        uint32_t perm[E] = {0, 1, 2, 3, 4, 5};
        for (uint32_t i = E - 1; i > 0; --i) std::swap(perm[i], perm[splitmix(0x1D5ull + t * 31 + i) % (i + 1)]);
        for (uint32_t j = 0; j < TOPK; ++j) {
            ids.as<int32_t>()[t * TOPK + j] = int32_t(perm[j]);
            wts.as<uint16_t>()[t * TOPK + j] = f2bf(0.1f + float(splitmix(0x3417ull + t * 8 + j) % 800) / 1000.0f);
        }
    }
    ids.as<int32_t>()[5 * TOPK + 3] = -1;  // a dropped slot (padding) on token 5
    // FP64 oracle helpers.
    const double inv128 = 1.0 / std::sqrt(128.0);
    double gate_rms_acc = 0;
    size_t gate_rms_n = 0;
    auto expert_out = [&](const SpecCode& sc, double unit, uint64_t woff, uint32_t N, uint32_t K, const double* xin,
                          uint64_t s_off_el, uint64_t sign_off_words, std::vector<double>* y) {
        const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + woff, K, 0, N);
        std::vector<double> yr, mag;
        oracle_dot(sc, q, K, N, xin, f.s_row.as<uint16_t>() + s_off_el, 0, unit, &yr, &mag);
        y->assign(N, 0.0);
        for (uint32_t b = 0; b < N; b += 128) {
            std::vector<double> v(yr.begin() + b, yr.begin() + b + 128);
            fwht_d(v.data(), 128);
            for (uint32_t i = 0; i < 128; ++i) {
                const double o = v[i] * inv128;
                (*y)[b + i] = sign_bit(f.out_signs.as<uint32_t>() + sign_off_words, b + i) ? -o : o;
            }
        }
    };
    // bf16_acts mirrors the NAX prefill operands (spec §2.3.3): A = rA(x') for gate_up and rA(h') for down.
    // *mag (optional) = Σ_j |rA(rA(y_j)·w_j)|, the cancellation-aware magnitude used for the max_abs bound.
    auto oracle_token = [&](uint32_t t, FitqMoeActivation act, std::vector<double>* o, std::vector<double>* omag,
                            bool bf16_acts) {
        std::vector<double> xr = rot_in_d(x.as<uint16_t>() + size_t(t) * D, sgu.as<uint32_t>(), D, 2048);
        if (bf16_acts) {
            for (double& v : xr) v = rAd(v);
        }
        o->assign(D, 0.0);
        if (omag) omag->assign(D, 0.0);
        for (uint32_t j = 0; j < TOPK; ++j) {
            const int32_t e = ids.as<int32_t>()[t * TOPK + j];
            if (e < 0) continue;
            std::vector<double> gu, h(I), y;
            expert_out(kSpec[gu_code[e]], gu_unit[e], base + uint64_t(e) * (4u << 20), 2 * I, D, xr.data(),
                       uint64_t(e) * 1024, uint64_t(e) * 64, &gu);
            for (uint32_t n = 0; n < I; ++n) gate_rms_acc += gu[n] * gu[n], ++gate_rms_n;
            for (uint32_t n = 0; n < I; ++n) {
                const double g = rAd(gu[n]), u = rAd(gu[I + n]);
                const double a = act == FitqMoeActivation::SiluSwiglu
                                     ? g / (1.0 + std::exp(-g))
                                     : 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
                h[n] = rAd(rAd(a) * u);
            }
            std::vector<double> hp(I);
            for (uint32_t i = 0; i < I; ++i) hp[i] = sign_bit(sdn.as<uint32_t>() + e * (I / 32), i) ? -h[i] : h[i];
            for (uint32_t b = 0; b < I; b += 256) {
                fwht_d(hp.data() + b, 256);
                for (uint32_t i = 0; i < 256; ++i) hp[b + i] = bf16_acts ? rAd(hp[b + i] / 16.0) : hp[b + i] / 16.0;
            }
            const SpecCode& dsc = kSpec[dn_code[e]];
            expert_out(dsc, dsc.plain ? 1.0 : double(float(dsc.unit)), base + uint64_t(e) * (4u << 20) + (2u << 20), D,
                       I, hp.data(), uint64_t(e + E) * 2048, uint64_t(e + E) * 64, &y);
            const double wt = bf2f(wts.as<uint16_t>()[t * TOPK + j]);
            for (uint32_t n = 0; n < D; ++n) {
                const double term = rAd(rAd(y[n]) * wt);
                (*o)[n] += term;
                if (omag) (*omag)[n] += std::fabs(term);
            }
        }
        for (uint32_t n = 0; n < D; ++n) (*o)[n] = rAd((*o)[n]);
    };
    auto moe = [&](MetalCommandStream& s, uint32_t T, uint32_t t0, const Buf& o, FitqMoeActivation act) {
        FitqMoeRoutedArgs a;
        a.x = x.from(uint64_t(t0) * D * 2);
        a.sign_gu = sgu.view();
        a.ids = ids.from(uint64_t(t0) * TOPK * 4);
        a.weights = wts.from(uint64_t(t0) * TOPK * 2);
        a.gate_up_refs = refs_gu.view();
        a.down_refs = refs_dn.view();
        a.out = o.view();
        a.workspace = ws.view();
        a.host_gate_up = hg;
        a.host_down = hd;
        a.host_ids = ids.as<int32_t>() + size_t(t0) * TOPK;
        a.tokens = T;
        a.top_k = TOPK;
        a.n_experts = E;
        a.d_model = D;
        a.d_ff = I;
        a.rot_gu = 2048;
        a.act = act;
        return FK().moe(s, a);
    };
    const FitqOpts saved = FK().opts();
    FitqOpts o_nonax;
    o_nonax.nax = false;
    for (FitqMoeActivation act : {FitqMoeActivation::GeluTanh, FitqMoeActivation::SiluSwiglu}) {
        const char* an = act == FitqMoeActivation::GeluTanh ? "GeluTanh" : "SiluSwiglu";
        FK().set_opts(FitqOpts{});
        for (uint32_t t = 0; t < 8; ++t) {  // R = 1 reference per token -> outs row t
            RUN_OK("moe R=1", { return moe(s, 1, t, out1, act); });
            std::memcpy(outs.as<uint16_t>() + size_t(t) * D, out1.as<uint16_t>(), D * 2);
        }
        bool exact = true;
        for (uint32_t rr = 2; rr <= 8; ++rr) {  // every R = 2..8 (out holds R = 8 afterwards)
            RUN_OK("moe R", { return moe(s, rr, 0, out, act); });
            exact = exact && std::memcmp(out.as<uint8_t>(), outs.as<uint8_t>(), size_t(rr) * D * 2) == 0;
        }
        // Composite G0 bound: rel_l2 <= 2e-3 and |err| <= 1.5e-2 * max(1, Σ_j |slot term|) (cancellation-aware form of
        // the per-kernel max_abs gate: the combine sums top_k BF16-rounded slot terms).
        Cmp oc;
        for (uint32_t t : {0u, 5u, 7u}) {
            std::vector<double> ref, mag;
            oracle_token(t, act, &ref, &mag, false);
            for (uint32_t n = 0; n < D; ++n)
                oc.add(bf2f(out.as<uint16_t>()[size_t(t) * D + n]), ref[n], 1.5e-2 * std::max(1.0, mag[n]));
        }
        report(exact && oc.ok(2e-3), "MoE %-10s STRICT (gate_up %s | down %s codes, top_%u, D=%u I=%u): R=2..8 rows == R=1 "
               "%s; FP64 oracle rel_l2 %.2e max_err %.2e (gate rms %.2f)", an, "t6,t5,t4,t3p5,t3,plain8",
               "t5,t6,t2,t4,t2p5,t3", TOPK, D, I, exact ? "0-bit" : "MISMATCH", oc.rel(), oc.max_err,
               std::sqrt(gate_rms_acc / double(std::max<size_t>(gate_rms_n, 1))));
        if (act == FitqMoeActivation::GeluTanh) {
            std::memcpy(outg.as<uint8_t>(), out.as<uint8_t>(), 8 * D * 2);
        } else {  // the activation selector must matter: GELU-tanh and SiLU outputs differ on most elements
            size_t diff = 0;
            for (uint32_t i = 0; i < 8 * D; ++i) diff += outg.as<uint16_t>()[i] != out.as<uint16_t>()[i];
            report(diff > 8 * D / 2, "MoE act selector: GeluTanh vs SiluSwiglu STRICT outputs differ on %zu / %u elements",
                   diff, 8 * D);
        }
        // Prefill (T = 40): NAX grouped GEMM (default) vs STRICT rollback.
        RUN_OK("moe nax", { return moe(s, TMAX, 0, out, act); });
        FK().set_opts(o_nonax);
        RUN_OK("moe rollback", { return moe(s, TMAX, 0, outn, act); });
        bool rb_exact = true;
        for (uint32_t t : {0u, 21u, 39u}) {
            RUN_OK("moe rollback 1-row", { return moe(s, 1, t, out1, act); });
            rb_exact = rb_exact && std::memcmp(outn.as<uint16_t>() + size_t(t) * D, out1.as<uint16_t>(), D * 2) == 0;
        }
        Cmp pc, no;
        double mx = 0;
        for (uint32_t i = 0; i < TMAX * D; ++i) mx = std::max(mx, double(std::fabs(bf2f(outn.as<uint16_t>()[i]))));
        for (uint32_t i = 0; i < TMAX * D; ++i)
            pc.add(bf2f(out.as<uint16_t>()[i]), bf2f(outn.as<uint16_t>()[i]), 0.03 * mx + 0.0079 * std::fabs(bf2f(outn.as<uint16_t>()[i])));
        for (uint32_t t : {9u, 33u}) {  // NAX route vs the FP64 oracle mirroring its BF16 operands rA(x') / rA(h')
            std::vector<double> ref, mag;
            oracle_token(t, act, &ref, &mag, true);
            for (uint32_t n = 0; n < D; ++n)
                no.add(bf2f(out.as<uint16_t>()[size_t(t) * D + n]), ref[n], 1.5e-2 * std::max(1.0, mag[n]));
        }
        report(rb_exact && pc.ok(1.5e-2) && no.ok(2e-3), "MoE %-10s prefill T=%u: NAX grouped vs STRICT rollback rel_l2 "
               "%.2e; NAX vs FP64 (BF16-operand mirror) rel_l2 %.2e max_err %.2e (%zu pts, ref rms %.2e); rollback rows "
               "0-bit == 1-row %s", an, TMAX, pc.rel(), no.rel(), no.max_err, no.n,
               std::sqrt(no.den / double(std::max<size_t>(no.n, 1))), rb_exact ? "yes" : "NO");
    }
    FK().set_opts(saved);
}

// =====================================================================================================================
// int8row gathers (embed + PLE)
// =====================================================================================================================
void test_gather() {
    std::printf("\n-- int8row gather (dyn_fitq_int8row_gather / _ple_gather): exact vs CPU, padding ids, rows-exact\n");
    constexpr uint32_t ROWS = 1000, DIM = 2048, T = 6, COPIES = 4, PH = 16, PD = 128;
    Buf u8 = make_buf(ROWS * DIM), sc = make_buf(ROWS * 2), ids = make_buf(T * PH * 4), out = make_buf(T * COPIES * DIM * 2),
        out1 = make_buf(COPIES * DIM * 2), pu8 = make_buf(ROWS * PD), pout = make_buf(T * PH * PD * 2);
    fill_random(u8.as<uint8_t>(), ROWS * DIM, 0xE3Bull);
    fill_random(pu8.as<uint8_t>(), ROWS * PD, 0x9E1ull);
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint64_t h = splitmix(0x5CA1Eull + r);
        sc.as<uint16_t>()[r] = uint16_t(((8 + h % 8) << 10) | ((h >> 8) & 1023) | (r == 7 ? 0x0000 : 0));
    }
    sc.as<uint16_t>()[3] = 0x0007;  // subnormal fp16 scale (exact decode required)
    const int32_t emb_ids[T] = {0, 999, -1, 1000, 3, 7};
    std::memcpy(ids.as<int32_t>(), emb_ids, sizeof emb_ids);
    RUN_OK("gather", {
        FitqGatherArgs a;
        a.u8_table = u8.view();
        a.scales = sc.view();
        a.ids = ids.view();
        a.out = out.view();
        a.rows = T;
        a.dim = DIM;
        a.hc_streams = COPIES;
        Status st = FK().gather(s, a);
        a.ids = ids.from(5 * 4);
        a.out = out1.view();
        a.rows = 1;
        if (st.ok()) st = FK().gather(s, a);
        return st;
    });
    size_t bad = 0;
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t id = emb_ids[t];
        for (uint32_t c = 0; c < COPIES; ++c)
            for (uint32_t d = 0; d < DIM; ++d) {
                const uint16_t want = (id < 0 || id >= int32_t(ROWS))
                                          ? 0
                                          : f2bf(float(double(int(u8.as<uint8_t>()[size_t(id) * DIM + d]) - 128) *
                                                       f16d(sc.as<uint16_t>()[id])));
                bad += out.as<uint16_t>()[(size_t(t) * COPIES + c) * DIM + d] != want;
            }
    }
    const bool r1 = std::memcmp(out.as<uint16_t>() + size_t(5) * COPIES * DIM, out1.as<uint16_t>(), COPIES * DIM * 2) == 0;
    report(bad == 0 && r1, "int8row embed gather (4 hc copies, ids incl. -1 / out-of-range / subnormal scale): %zu / %u "
           "mismatches vs rA((u8-128)*f16(scale)); 1-row == 6-row row 5 %s", bad, T * COPIES * DIM, r1 ? "0-bit" : "NO");
    for (uint32_t i = 0; i < T * PH; ++i) ids.as<int32_t>()[i] = int32_t(splitmix(0x91Eull + i) % (ROWS + 2)) - 1;
    RUN_OK("ple_gather", {
        FitqGatherArgs a;
        a.u8_table = pu8.view();
        a.scales = sc.view();
        a.ids = ids.view();
        a.out = pout.view();
        a.rows = T;
        a.dim = PD;
        return FK().ple_gather(s, a, PH);
    });
    size_t pbad = 0;
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t h = 0; h < PH; ++h) {
            const int32_t id = ids.as<int32_t>()[t * PH + h];
            for (uint32_t d = 0; d < PD; ++d) {
                const uint16_t want = (id < 0 || id >= int32_t(ROWS))
                                          ? 0
                                          : f2bf(float(double(int(pu8.as<uint8_t>()[size_t(id) * PD + d]) - 128) *
                                                       f16d(sc.as<uint16_t>()[id])));
                pbad += pout.as<uint16_t>()[(size_t(t) * PH + h) * PD + d] != want;
            }
        }
    report(pbad == 0, "int8row PLE gather (16 heads x 128, random ids incl. padding): %zu / %u mismatches", pbad, T * PH * PD);
    // Offset-binary negative control: a two's-complement read of the same bytes must differ.
    size_t nc = 0;
    for (uint32_t d = 0; d < DIM; ++d)
        nc += out.as<uint16_t>()[d] != f2bf(float(double(int8_t(u8.as<uint8_t>()[d])) * f16d(sc.as<uint16_t>()[0])));
    report(nc > 0, "int8row negative control (two's complement instead of u8 - 128) detected: %zu / %u differ", nc, DIM);
}

// =====================================================================================================================
// P6b FITQ optimization property tests: coalesced plain8 GEMV, GPU NAX MoE scan/bucket, and fast MoE decode
// =====================================================================================================================
void test_p6b_opt() {
    std::printf("\n-- P6b FITQ opt: coalesced plain8 split-K, GPU moe_nax_gpu vs CPU moe_nax, fast MoE decode (0-bit)\n");
    Fixture& f = fx();
    // 1. Coalesced plain8 GEMV across K in {64, 128, 256, 2048}, split_k in {1, 2, 4, 8}, rot_out in {1, 128}.
    {
        struct P8Case { uint32_t k, n, rot_out, split; };
        const P8Case cases[] = {
            {64, 128, 128, 1},  {64, 128, 128, 2},   {64, 128, 1, 4},
            {128, 256, 128, 1}, {128, 256, 128, 8},  {256, 512, 128, 4},
            {2048, 512, 128, 4},{2048, 512, 128, 8}, {2048, 256, 1, 8},
        };
        constexpr uint32_t R = 8;
        Buf x = make_buf(R * 2048 * 4), y8 = make_buf(R * 512 * 4), y1 = make_buf(R * 512 * 4),
            part = make_buf(uint64_t(8) * R * 512 * 4);
        for (uint32_t i = 0; i < R * 2048; ++i) {
            x.as<float>()[i] = float(int(splitmix(0x9810ull + i) % 4097) - 2048) / 2048.0f;
        }
        const SpecCode& sc = kSpec[7];  // plain8
        const uint16_t* s16 = f.s_row.as<uint16_t>();
        const uint32_t* os = f.out_signs.as<uint32_t>();
        for (const P8Case& cs : cases) {
            const bool f32 = cs.rot_out == 1;
            const uint32_t esz = f32 ? 4 : 2;
            const FitqWeight w = weight_view(sc, 4096 * 7ULL, cs.n, cs.k, cs.rot_out);
            auto mk = [&](uint32_t rows, uint32_t r0, const Buf& y) {
                FitqGemvArgs a;
                a.code = sc.code; a.streams = w.streams; a.s_row = w.s_row; a.out_signs = w.out_signs;
                a.x_rot = x.from(uint64_t(r0) * cs.k * 4); a.y = y.from(uint64_t(r0) * cs.n * esz);
                a.part = part.view(); a.rows = rows; a.n = cs.n; a.k = cs.k; a.rot_out = cs.rot_out;
                a.split_k = cs.split; a.x_stride = cs.k; a.y_stride = cs.n; a.unit = w.unit; a.out_f32 = f32;
                return a;
            };
            RUN_OK("p8 R=1", {
                Status st = Status::Ok();
                for (uint32_t t = 0; st.ok() && t < R; ++t) {
                    if (t > 0) s.stage_barrier(StageBarrier::DispatchToDispatch);
                    st = FK().gemv(s, mk(1, t, y1));
                }
                return st;
            });
            bool exact = true;
            for (uint32_t rr = 2; rr <= R; ++rr) {
                RUN_OK("p8 R", { return FK().gemv(s, mk(rr, 0, y8)); });
                exact = exact && std::memcmp(y8.as<uint8_t>(), y1.as<uint8_t>(), size_t(rr) * cs.n * esz) == 0;
            }
            const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 4096 * 7ULL, cs.k, 0, cs.n);
            Cmp cmp;
            for (uint32_t r : {0u, 7u}) {
                std::vector<double> xd(x.as<float>() + size_t(r) * cs.k, x.as<float>() + size_t(r + 1) * cs.k);
                std::vector<double> yr, mag;
                oracle_dot(sc, q, cs.k, cs.n, xd.data(), s16, 0, 1.0, &yr, &mag);
                if (cs.rot_out == 128) oracle_rot_out(&yr, &mag, os, 0);
                for (uint32_t n = 0; n < cs.n; ++n) {
                    const double g = f32 ? y8.as<float>()[size_t(r) * cs.n + n] : bf2f(y8.as<uint16_t>()[size_t(r) * cs.n + n]);
                    const double tol = f32 ? (1e-4 * std::fabs(yr[n]) + 5e-5 * mag[n]) : (0.0039 * std::fabs(yr[n]) + 1e-3 * mag[n]);
                    cmp.add(g, yr[n], tol);
                }
            }
            report(exact && cmp.gate(), "plain8 coalesced [K=%4u N=%3u rot=%3u sk=%u]: R=2..8==R=1 %s; vs FP64 rel_l2 %.2e",
                   cs.k, cs.n, cs.rot_out, cs.split, exact ? "0-bit" : "MISMATCH", cmp.rel());
        }
    }

    // 2. GPU-driven moe_nax_gpu vs CPU-planned moe_nax (0-bit identical) & 3. moe_decode_fast vs oracle / 0-bit R=1..8
    {
        constexpr uint32_t E = 6, D = 2048, I = 512, TOPK = 4, TMAX = 128;
        const int gu_code[E] = {6, 5, 4, 3, 2, 7};
        const int dn_code[E] = {5, 6, 0, 4, 1, 2};
        Buf ws = make_buf(fitq_moe_workspace_bytes(TMAX, TOPK, D, I, E)),
            dec_ws = make_buf(fitq_moe_decode_ws_bytes(16, TOPK, I, 4)),
            refs_gu = make_buf(E * sizeof(FitqExpertRef)), refs_dn = make_buf(E * sizeof(FitqExpertRef)),
            sgu = make_buf(D / 8), sdn = make_buf(E * I / 8),
            x = make_buf(TMAX * D * 2), xrot = make_buf(16 * D * 4),
            ids = make_buf(TMAX * TOPK * 4), wts = make_buf(TMAX * TOPK * 2),
            hbuf = make_buf(16 * TOPK * I * 2), ybuf = make_buf(16 * TOPK * D * 2),
            out_cpu = make_buf(TMAX * D * 2), out_gpu = make_buf(TMAX * D * 2),
            out_df = make_buf(16 * D * 2), out_df1 = make_buf(D * 2), out_dfs = make_buf(16 * D * 2);
        fill_random(sgu.as<uint8_t>(), D / 8, 0x71ull);
        fill_random(sdn.as<uint8_t>(), E * I / 8, 0xD2ull);
        FitqExpertRef hg[E], hd[E];
        const uint64_t base = 16ull << 20;
        uint32_t mask_gu = 0, mask_dn = 0;
        for (uint32_t e = 0; e < E; ++e) {
            const SpecCode& g = kSpec[gu_code[e]];
            const SpecCode& d = kSpec[dn_code[e]];
            hg[e].streams = f.w.from(base + uint64_t(e) * (4u << 20)).gpu_addr;
            hg[e].s_row = f.s_row.from(uint64_t(e) * 2048).gpu_addr;
            hg[e].out_signs = f.out_signs.from(uint64_t(e) * 256).gpu_addr;
            hg[e].unit = float(g.plain ? 1.0 / 4096.0 : double(float(g.unit)) / 128.0);
            hg[e].ct = fitq_code_info(g.code)->ct;
            mask_gu |= 1u << hg[e].ct;
            hd[e].streams = f.w.from(base + uint64_t(e) * (4u << 20) + (2u << 20)).gpu_addr;
            hd[e].s_row = f.s_row.from(uint64_t(e + E) * 4096).gpu_addr;
            hd[e].out_signs = f.out_signs.from(uint64_t(e + E) * 256).gpu_addr;
            hd[e].sign_in = sdn.from(uint64_t(e) * I / 8).gpu_addr;
            hd[e].unit = float(d.unit);
            hd[e].ct = fitq_code_info(d.code)->ct;
            mask_dn |= 1u << hd[e].ct;
        }
        std::memcpy(refs_gu.as<uint8_t>(), hg, sizeof hg);
        std::memcpy(refs_dn.as<uint8_t>(), hd, sizeof hd);
        for (uint32_t i = 0; i < TMAX * D; ++i) x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x410ull + i) % 2001) - 1000) / 300.0f);
        for (uint32_t t = 0; t < TMAX; ++t) {
            uint32_t perm[E] = {0, 1, 2, 3, 4, 5};
            for (uint32_t i = E - 1; i > 0; --i) std::swap(perm[i], perm[splitmix(0x2D5ull + t * 31 + i) % (i + 1)]);
            for (uint32_t j = 0; j < TOPK; ++j) {
                ids.as<int32_t>()[t * TOPK + j] = int32_t(perm[j]);
                wts.as<uint16_t>()[t * TOPK + j] = f2bf(0.1f + float(splitmix(0x4417ull + t * 8 + j) % 800) / 1000.0f);
            }
        }
        ids.as<int32_t>()[5 * TOPK + 3] = -1;
        ids.as<int32_t>()[67 * TOPK + 1] = -1;

        const FitqOpts saved = FK().opts();
        FK().set_opts(FitqOpts{});
        for (uint32_t T : {16u, 64u, 128u}) {
            RUN_OK("moe cpu nax", {
                FitqMoeRoutedArgs a;
                a.x = x.view(); a.sign_gu = sgu.view(); a.ids = ids.view(); a.weights = wts.view();
                a.gate_up_refs = refs_gu.view(); a.down_refs = refs_dn.view(); a.out = out_cpu.view();
                a.workspace = ws.view(); a.host_gate_up = hg; a.host_down = hd; a.host_ids = ids.as<int32_t>();
                a.tokens = T; a.top_k = TOPK; a.n_experts = E; a.d_model = D; a.d_ff = I; a.rot_gu = 2048;
                a.act = FitqMoeActivation::SiluSwiglu;
                return FK().moe(s, a);
            });
            RUN_OK("moe gpu nax", {
                FitqMoeNaxGpuArgs ga;
                ga.x = x.view(); ga.sign_gu = sgu.view(); ga.ids = ids.view(); ga.weights = wts.view();
                ga.gate_up_refs = refs_gu.view(); ga.down_refs = refs_dn.view(); ga.out = out_gpu.view();
                ga.workspace = ws.view(); ga.tokens = T; ga.top_k = TOPK; ga.n_experts = E;
                ga.d_model = D; ga.d_ff = I; ga.rot_gu = 2048;
                ga.ct_mask_gu = mask_gu; ga.ct_mask_dn = mask_dn;
                ga.act = FitqMoeActivation::SiluSwiglu; ga.skip_combine = false;
                return FK().moe_nax_gpu(s, ga);
            });
            const bool bit0 = std::memcmp(out_cpu.as<uint8_t>(), out_gpu.as<uint8_t>(), size_t(T) * D * 2) == 0;
            report(bit0, "MoE prefill GPU scan+bucket T=%3u (mixed codes, -1 slot): vs CPU-planned moe_nax %s",
                   T, bit0 ? "0-bit" : "MISMATCH");
        }

        // Fast STRICT decode: split_k=1 must be 0-bit identical to legacy moe(), and split_k=4 must be 0-bit R=2..8 == R=1 + accurate vs split_k=1
        FitqOpts nonax;
        nonax.nax = false;
        FK().set_opts(nonax);
        RUN_OK("moe legacy R=8", {
            FitqMoeRoutedArgs a;
            a.x = x.view(); a.sign_gu = sgu.view(); a.ids = ids.view(); a.weights = wts.view();
            a.gate_up_refs = refs_gu.view(); a.down_refs = refs_dn.view(); a.out = out_cpu.view();
            a.workspace = ws.view(); a.host_gate_up = hg; a.host_down = hd; a.host_ids = ids.as<int32_t>();
            a.tokens = 8; a.top_k = TOPK; a.n_experts = E; a.d_model = D; a.d_ff = I; a.rot_gu = 2048;
            a.act = FitqMoeActivation::SiluSwiglu;
            return FK().moe(s, a);
        });
        auto run_fast = [&](MetalCommandStream& s, uint32_t rows, uint32_t t0, const Buf& o, uint32_t sk) {
            FitqRotInArgs ri;
            ri.x = x.from(uint64_t(t0) * D * 2); ri.sign_bits = sgu.view(); ri.x_rot = xrot.view();
            ri.rows = rows; ri.cols = D; ri.rot_in = 2048; ri.x_stride = D; ri.out_stride = D;
            Status st = FK().rot_in(s, ri);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            FitqMoeDecodeFastArgs fa;
            fa.x_rot = xrot.view(); fa.ids = ids.from(uint64_t(t0) * TOPK * 4);
            fa.weights = wts.from(uint64_t(t0) * TOPK * 2);
            fa.gate_up_refs = refs_gu.view(); fa.down_refs = refs_dn.view();
            fa.h = hbuf.view(); fa.y = ybuf.view(); fa.workspace = dec_ws.view();
            fa.rows = rows; fa.top_k = TOPK; fa.d_model = D; fa.d_ff = I; fa.x_stride = D;
            fa.split_k = sk; fa.ct_mask_gu = mask_gu; fa.ct_mask_dn = mask_dn;
            fa.act = FitqMoeActivation::SiluSwiglu;
            st = FK().moe_decode_fast(s, fa);
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            FitqMoeDecodeArgs ca;
            ca.y = ybuf.view(); ca.ids = ids.from(uint64_t(t0) * TOPK * 4); ca.out = o.view();
            ca.rows = rows; ca.top_k = TOPK; ca.d_model = D; ca.d_ff = I; ca.out_stride = D;
            return FK().moe_combine(s, ca);
        };
        RUN_OK("moe fast sk=1", { return run_fast(s, 8, 0, out_df, 1); });
        const bool sk1_exact = std::memcmp(out_cpu.as<uint8_t>(), out_df.as<uint8_t>(), 8 * D * 2) == 0;
        report(sk1_exact, "MoE fast decode sk=1 vs legacy STRICT moe() (rot_down + down_prerot + gate_up_sk): %s",
               sk1_exact ? "0-bit" : "MISMATCH");

        for (uint32_t t = 0; t < 16; ++t) {
            RUN_OK("moe fast sk=4 R=1", { return run_fast(s, 1, t, out_df1, 4); });
            std::memcpy(out_dfs.as<uint16_t>() + size_t(t) * D, out_df1.as<uint16_t>(), D * 2);
        }
        bool sk4_exact = true;
        for (uint32_t rr : {2u, 3u, 4u, 8u, 16u}) {
            RUN_OK("moe fast sk=4 R", { return run_fast(s, rr, 0, out_df, 4); });
            sk4_exact = sk4_exact && std::memcmp(out_df.as<uint8_t>(), out_dfs.as<uint8_t>(), size_t(rr) * D * 2) == 0;
        }
        Cmp fc;
        double mx = 0.0;
        for (uint32_t i = 0; i < 8 * D; ++i) mx = std::max(mx, double(std::fabs(bf2f(out_cpu.as<uint16_t>()[i]))));
        for (uint32_t i = 0; i < 8 * D; ++i) {
            const double a = bf2f(out_df.as<uint16_t>()[i]);
            const double b = bf2f(out_cpu.as<uint16_t>()[i]);
            fc.add(a, b, 0.015 * std::max(1.0, mx) + 0.008 * std::fabs(b));
        }
        report(sk4_exact && fc.ok(1e-3), "MoE fast decode grouped sk=4 R in {1..4,8,16} (>8 pairs/expert): rows==1-row %s; vs sk=1 rel_l2 %.2e (%zu bad)",
               sk4_exact ? "0-bit" : "MISMATCH", fc.rel(), fc.bad);
        FK().set_opts(saved);
    }
}

}  // namespace

// =====================================================================================================================
// Phase H — dyn_fitq_gemv_ro1_* (STRICT, rot_out == 1) and dyn_fitq_gemm_nax_bm16_* (FAST BM=16 x BN=64)
// =====================================================================================================================
void test_p6h_small_m() {
    std::printf("\n-- Phase H: dyn_fitq_gemv_ro1_* == dyn_fitq_gemv_* (0-bit, R=1..8, FP32 + BF16) and "
                "dyn_fitq_gemm_nax_bm16_* FP64 oracle, ragged M / N\n");
    Fixture& f = fx();
    const FitqOpts base = FK().opts();
    {  // ---- gemv_ro1 vs gemv: bit-identical for every packed code, split-K and ragged N
        struct S {
            uint32_t k, n, split;
        };
        const S shapes[] = {{2048, 16, 1},   {2048, 48, 1},   {2048, 64, 1},   {2048, 144, 1}, {2048, 256, 1},
                            {2048, 512, 1},  {2048, 512, 4},  {2048, 2048, 1}, {2048, 2560, 1}, {2048, 6144, 1},
                            {6144, 2048, 4}, {272, 144, 1}};
        constexpr uint32_t R = 8;
        Buf x = make_buf(R * 6144 * 4), ya = make_buf(uint64_t(R) * 6144 * 4), yb = make_buf(uint64_t(R) * 6144 * 4),
            part = make_buf(uint64_t(8) * R * 6144 * 4);
        float* xf = x.as<float>();
        for (uint32_t i = 0; i < R * 6144; ++i) xf[i] = float(int(splitmix(0x6A1ull + i) % 4097) - 2048) / 2048.0f;
        for (int c = 0; c < 7; ++c) {  // packed codes only (plain8 keeps the 8-SG kernel)
            const SpecCode& sc = kSpec[c];
            for (const S& sh : shapes) {
                const FitqWeight w = weight_view(sc, 4096 * uint64_t(c), sh.n, sh.k, 1);
                bool same = true;
                uint32_t bad_r = 0;
                for (int f32i = 0; f32i < 2; ++f32i) {
                    const bool f32 = f32i != 0;
                    const size_t esz = f32 ? 4 : 2;
                    for (uint32_t rows = 1; rows <= R; ++rows) {
                        for (int ro1 = 0; ro1 < 2; ++ro1) {
                            FitqOpts o = base;
                            o.gemv_ro1 = ro1 != 0;
                            FK().set_opts(o);
                            Buf& y = ro1 ? yb : ya;
                            std::memset(y.as<uint8_t>(), 0xFF, size_t(y.mb.size));
                            RUN_OK("gemv ro1", {
                                FitqGemvArgs a;
                                a.code = sc.code;
                                a.streams = w.streams;
                                a.s_row = w.s_row;
                                a.out_signs = w.out_signs;
                                a.x_rot = x.view();
                                a.y = y.view();
                                a.part = part.view();
                                a.rows = rows;
                                a.n = sh.n;
                                a.k = sh.k;
                                a.rot_out = 1;
                                a.split_k = sh.split;
                                a.x_stride = sh.k;
                                a.y_stride = sh.n;
                                a.unit = w.unit;
                                a.out_f32 = f32;
                                return FK().gemv(s, a);
                            });
                        }
                        if (std::memcmp(ya.as<uint8_t>(), yb.as<uint8_t>(), size_t(rows) * sh.n * esz) != 0) {
                            if (same) bad_r = rows;
                            same = false;
                        }
                    }
                }
                FK().set_opts(base);
                char msg[32];
                std::snprintf(msg, sizeof msg, same ? "0-bit" : "MISMATCH at R=%u", bad_r);
                report(same, "%-6s [%4u->%5u] split %u: gemv_ro1 == gemv R=1..8 (FP32 + BF16) %s", sc.name, sh.k, sh.n,
                       sh.split, msg);
            }
        }
    }
    {  // ---- gemm_nax_bm16 vs the FP64 oracle (same operands / tolerances as test_nax)
        constexpr uint32_t MM = 65, KM = 2048;
        Buf xb = make_buf(MM * KM * 2), rs = make_buf(MM * 4), y = make_buf(MM * 512 * 4);
        uint16_t* xh = xb.as<uint16_t>();
        for (uint32_t i = 0; i < MM * KM; ++i) xh[i] = f2bf(float(int(splitmix(0xB16ull + i) % 4001) - 2000) / 2048.0f);
        const uint16_t* s16 = f.s_row.as<uint16_t>();
        const uint32_t Ms[] = {1, 2, 4, 7, 8, 9, 15, 16, 17, 32, 33, 64, 65};
        struct NShape {
            uint32_t k, n;
        };
        const NShape shapes[] = {{2048, 64}, {2048, 256}, {2048, 512}, {272, 144}, {2048, 48}};
        for (int c = 0; c < 8; ++c) {
            const SpecCode& sc = kSpec[c];
            for (const NShape& sh : shapes) {
                const FitqWeight w = weight_view(sc, 8192 * uint64_t(c), sh.n, sh.k, 1);
                for (uint32_t m = 0; m < MM; ++m) {
                    double sum = 0;
                    for (uint32_t k = 0; k < sh.k; ++k) sum += bf2f(xh[m * sh.k + k]);
                    rs.as<float>()[m] = float(sum);
                }
                const std::vector<uint8_t> q = oracle_rows(sc, f.w.as<uint8_t>() + 8192 * uint64_t(c), sh.k, 0, sh.n);
                std::vector<std::vector<double>> yref(MM), ymag(MM);
                for (uint32_t m = 0; m < MM; ++m) {
                    std::vector<double> xd(sh.k);
                    for (uint32_t k = 0; k < sh.k; ++k) xd[k] = bf2f(xh[m * sh.k + k]);
                    oracle_dot(sc, q, sh.k, sh.n, xd.data(), s16, 0, sc.plain ? 1.0 : double(float(sc.unit)), &yref[m],
                               &ymag[m]);
                }
                Cmp cmp;
                for (uint32_t M : Ms) {
                    std::memset(y.as<uint8_t>(), 0xFF, size_t(y.mb.size));
                    RUN_OK("gemm_nax_bm16", {
                        FitqGemmNaxArgs a;
                        a.code = sc.code;
                        a.streams = w.streams;
                        a.s_row = w.s_row;
                        a.out_signs = w.out_signs;
                        a.x_bf16 = xb.view();
                        a.row_sums = rs.view();
                        a.y = y.view();
                        a.rows = M;
                        a.n = sh.n;
                        a.k = sh.k;
                        a.rot_out = 1;
                        a.unit = w.unit;
                        return FK().gemm_nax_bm16(s, a, true);
                    });
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t n = 0; n < sh.n; ++n) {
                            const size_t idx = size_t(m) * sh.n + n;
                            cmp.add(double(y.as<float>()[idx]), yref[m][n], 2e-5 * ymag[m][n]);
                        }
                }
                report(cmp.gate(), "%-6s [%4u->%3u] bm16 M in {1,2,4,7,8,9,15,16,17,32,33,64,65}: %zu pts rel_l2 %.2e "
                       "max_err %.2e (worst %.2f of tol) %zu bad", sc.name, sh.k, sh.n, cmp.n, cmp.rel(), cmp.max_err,
                       cmp.worst_ratio, cmp.bad + cmp.gate_bad);
            }
        }
    }
    // ---- opt-in paired ABBA shape bench (DYNAMO_BENCH_P6H_DF=1): the matmul stage only (activations pre-rotated)
    const char* be = std::getenv("DYNAMO_BENCH_P6H_DF");
    if (be == nullptr || std::string(be) != "1") return;
    struct BS {
        uint32_t k, n;
    };
    const BS bshapes[] = {{2048, 2048}, {2048, 2560}, {2560, 2048}, {2048, 256}, {2048, 64},
                          {2048, 512},  {2048, 6144}, {6144, 2048}, {10240, 2048}};
    const uint32_t Ts[] = {2, 4, 6, 8, 16, 64};
    constexpr uint32_t MAXM = 64, MAXK = 10240, kReps = 16;
    Buf xr = make_buf(uint64_t(8) * MAXK * 4), xbb = make_buf(uint64_t(MAXM) * MAXK * 2), rsb = make_buf(MAXM * 4),
        yb = make_buf(uint64_t(MAXM) * 6144 * 4), part = make_buf(uint64_t(8) * 8 * 6144 * 4);
    for (uint32_t i = 0; i < 8 * MAXK; ++i) xr.as<float>()[i] = float(int(splitmix(0xBE1ull + i) % 4097) - 2048) / 2048.0f;
    for (uint32_t i = 0; i < MAXM * MAXK; ++i) xbb.as<uint16_t>()[i] = f2bf(xr.as<float>()[i % (8 * MAXK)]);
    for (uint32_t m = 0; m < MAXM; ++m) rsb.as<float>()[m] = 1.0f;
    // Rotation operands: xbb is the BF16 activation source; xr / xb2+rs2 receive the rotated activations.
    Buf signs = make_buf(MAXK / 8), xb2 = make_buf(uint64_t(MAXM) * MAXK * 2), rs2 = make_buf(MAXM * 4);
    fill_random(signs.as<uint8_t>(), MAXK / 8, 0x516ull);
    const SpecCode& sc = kSpec[6];  // t6
    const char* vn[4] = {"rot+gemv", "rot+ro1", "rotp+nax64", "rotp+bm16"};
    std::printf("[bench p6h shapes] t6 rot_out=1, GPU us per (rotation + barrier + matmul + barrier) chain (median, drop "
                "warmup, ABBA-alternating), %u dependent reps/frame\n", kReps);
    for (const BS& sh : bshapes) {
        const FitqWeight w = weight_view(sc, 4096 * uint64_t(6), sh.n, sh.k, 1);
        for (uint32_t T : Ts) {
            std::vector<double> t[4];
            for (int round = 0; round < 7; ++round) {
                for (int q = 0; q < 4; ++q) {
                    const int v = (round & 1) ? 3 - q : q;
                    if (T > 8 && v < 2) continue;  // STRICT GEMV is R <= 8 only
                    FitqOpts o = base;
                    o.gemv_ro1 = (v == 1);
                    FK().set_opts(o);
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < kReps; ++i) {
                            Status e = Status::Ok();
                            {  // rotation + barrier + matmul + barrier per rep (dependent chain, as in the model)
                                FitqRotInArgs r;
                                r.x = xbb.view();
                                r.sign_bits = signs.view();
                                r.rows = T;
                                r.cols = sh.k;
                                r.rot_in = (sh.k % 2048 == 0) ? 2048 : 256;
                                r.x_stride = sh.k;
                                r.out_stride = sh.k;
                                if (v < 2) {
                                    r.x_rot = xr.view();
                                    e = FK().rot_in(s, r);
                                } else {
                                    r.x_bf16 = xb2.view();
                                    r.row_sums = rs2.view();
                                    e = FK().rot_in_prefill(s, r);
                                }
                                if (!e.ok()) return e;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            if (v < 2) {
                                FitqGemvArgs a;
                                a.code = sc.code;
                                a.streams = w.streams;
                                a.s_row = w.s_row;
                                a.out_signs = w.out_signs;
                                a.x_rot = xr.view();
                                a.y = yb.view();
                                a.part = part.view();
                                a.rows = T;
                                a.n = sh.n;
                                a.k = sh.k;
                                a.rot_out = 1;
                                a.split_k = 1;
                                a.x_stride = sh.k;
                                a.y_stride = sh.n;
                                a.unit = w.unit;
                                a.out_f32 = true;
                                e = FK().gemv(s, a);
                            } else {
                                FitqGemmNaxArgs a;
                                a.code = sc.code;
                                a.streams = w.streams;
                                a.s_row = w.s_row;
                                a.out_signs = w.out_signs;
                                a.x_bf16 = xb2.view();
                                a.row_sums = rs2.view();
                                a.y = yb.view();
                                a.rows = T;
                                a.n = sh.n;
                                a.k = sh.k;
                                a.rot_out = 1;
                                a.unit = w.unit;
                                e = (v == 2) ? FK().gemm_nax(s, a, true) : FK().gemm_nax_bm16(s, a, true);
                            }
                            if (!e.ok()) return e;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    if (!st.ok()) {
                        report(false, "bench: %s", st.message.c_str());
                        FK().set_opts(base);
                        return;
                    }
                    if (round > 0) t[v].push_back(g_gpu->stream->last_gpu_duration_us() / kReps);
                }
            }
            FK().set_opts(base);
            std::printf("[bench p6h shapes] [%5u->%5u] T=%-2u", sh.k, sh.n, T);
            for (int v = 0; v < 4; ++v) {
                if (t[v].empty()) {
                    std::printf("  %-9s    n/a", vn[v]);
                    continue;
                }
                std::sort(t[v].begin(), t[v].end());
                std::printf("  %-9s %7.1f", vn[v], t[v][t[v].size() / 2]);
            }
            std::printf("\n");
        }
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep progress visible if a dispatch crashes
        std::printf("=== dynamo FITQ kernel G0 suite (tests/test_kernels_fitq) ===\n");
        Gpu gpu;
        g_gpu = &gpu;
        Fixture fixture;
        g_fx = &fixture;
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
            } else {
                only = argv[i];
            }
        }
        std::string path;
        st = resolve_metallib_path(cfg, "qwen4.metallib", &path);
        if (st.ok()) st = gpu.dev->load_metallib(path);
        if (st.ok()) st = MetalCommandStream::create(*gpu.dev, kMaxArgTableSlots, &gpu.stream);
        if (st.ok()) st = gpu.fk.init(*gpu.dev);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        const FitqOpts o = gpu.fk.opts();
        std::printf("Device: %s | metallib: %s | opts: nax=%d u8direct=%d a8=%d (env)\n", gpu.dev->caps().name.c_str(),
                    path.c_str(), int(o.nax), int(o.u8direct), int(o.a8_prefill));
        struct T {
            const char* name;
            void (*fn)();
        };
        const T tests[] = {{"wht", test_wht},       {"unpack", test_unpack}, {"gemv", test_gemv}, {"nax", test_nax},
                           {"nax_shapes", test_nax_shapes},
                           {"linear", test_linear}, {"moe", test_moe},       {"gather", test_gather},
                           {"p6b_opt", test_p6b_opt}, {"p6h_small_m", test_p6h_small_m}};
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr && std::strcmp(only, t.name) != 0) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) report(false, "no test matched '%s'", only ? only : "");
        std::printf("\n=== FITQ G0 summary: %d checks, %d failures ===\n", g_checks, g_failures);
        g_gpu = nullptr;
        g_fx = nullptr;
        if (g_checks <= 1) {
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

// tests/test_fitq_p6v_dense_dec.mm — G0 + paired ABBA benchmarks for the Phase V FITQ dense-decode GEMV
// (shaders/common/dyn_fitq_gemv_p6v.metal, src/kernels/fitq_gemv_p6v.{hpp,mm}; lane p6v-fitq-dense-dec).
//
// Dense decode shapes [N <- K]: gdn_proj [6144 <- 2048] + [4096 <- 2048], gdn_out [2048 <- 4096] (HcWrite),
// attn_proj [4096 <- 2048], attn_o [2048 <- 2048] (HcWrite), lm_head plain8 [248320 <- 2048] (rot_out 1).
// Codes: t2, t2p5, t3, t3p5, t4, t5, t6, plain8 (random stream words are valid for every code).
//
//   gemv    : R = 2..8 rows == the R = 1 dispatch (0-bit, BF16 Store AND FP32 outputs) for every code x shape;
//             FP32 rel_l2 <= 1e-4 vs the strict FitqKernels::gemv (dyn_fitq_gemv_*, the graph's split_k rule);
//             BF16 agreement vs the strict GEMV reported.
//   hcwrite : fused HcWrite (gdn_out / attn_o) == p6v Store + CPU qw4_hc_write emulation AND == p6v Store + GPU
//             qw4_hc_write (0-bit, X and y), R = 1..8, every code; Residual epilogue == CPU on the FP32 output.
//   head    : plain8 lm_head logits rows-exact (0-bit), rel_l2 vs strict GEMV; fused argmax (R = 1..8) == p6v logits
//             + CPU argmax AND + GPU qw4_argmax (0-bit id + value); agreement with strict GEMV + qw4_argmax; tie-break
//             tests (identical dominating rows {0, 17, 124001, 248319} -> 0, then 17, then 124001; all-zero x -> 0).
//   bench   : within-process paired ABBA (A = baseline, B = p6v; cycle 0 dropped; median per-op GPU us):
//             per shape x code at R = 1 and R = 8 (baseline = FitqKernels::gemv (+ combine) [+ barrier + qw4_hc_write]),
//             a 40-layer dense decode step (30 GDN + 10 attention layers, distinct weights per layer; plain8 and a
//             code mix), and the lm_head (baseline = gemv FP32 logits + barrier + qw4_argmax).
//   tune    : (explicit only) plan sweep S x KI per shape / code.
//
// Usage: test_fitq_p6v_dense_dec [path/x.metallib] [test-name]. Exit 0 pass, 1 fail, 77 no Metal 4 / NAX device.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/fitq_gemv_p6v.hpp"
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
#include <memory>
#include <string>
#include <vector>

using namespace dynamo;

namespace {

// =====================================================================================================================
// Harness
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
    FitqGemvP6v                         pv;
    MetalPipeline                       hc_write, argmax;  // qw4_hc_write / qw4_argmax (baseline + reference)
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

#define RUN_OK(what, ...)                                                                    \
    do {                                                                                     \
        const Status _st = run_frame([&](MetalCommandStream& s) -> Status { __VA_ARGS__ }); \
        if (!_st.ok()) {                                                                     \
            report(false, "%s: %s", what, _st.message.c_str());                              \
            return;                                                                          \
        }                                                                                    \
    } while (0)

FitqKernels& FK() { return g_gpu->fk; }
FitqGemvP6v& PV() { return g_gpu->pv; }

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
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// qw4_better (greedy total order).
bool better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return !na;
    if (na) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}
void cpu_argmax(const float* row, uint32_t n, uint32_t* id, float* val) {
    float bv = std::nanf("");
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; ++i) {
        if (better(row[i], i, bv, bi)) {
            bv = row[i];
            bi = i;
        }
    }
    *id = bi;
    *val = bv;
}

struct RelL2 {
    double num = 0, den = 0, max_abs = 0;
    size_t nonfinite = 0;
    void add(double got, double ref) {
        if (!std::isfinite(got)) ++nonfinite;
        num += (got - ref) * (got - ref);
        den += ref * ref;
        max_abs = std::max(max_abs, std::fabs(got - ref));
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

// =====================================================================================================================
// Fixture
// =====================================================================================================================
struct CodeName {
    const char* name;
    FitqCode    code;
    float       unit;
};
const CodeName kCodes[8] = {
    {"t2", FitqCode::T2, 0.0209f},         {"t2p5", FitqCode::T2p5, 0.0209f},  {"t3", FitqCode::T3, 0.0209f},
    {"t3p5", FitqCode::T3p5, 0.1455f},     {"t4", FitqCode::T4, 0.1202f},      {"t5", FitqCode::T5, 0.0330f},
    {"t6", FitqCode::T6, 0.0368f},         {"plain8", FitqCode::Plain8, 1.0f},
};

struct Shape {
    const char* name;
    uint32_t    n, k;
    bool        hc;  // gdn_out / attn_o: HcWrite epilogue in the graph
};
const Shape kShapes[4] = {
    {"gdn_qkv  ", 6144, 2048, false},
    {"gdn_z/q  ", 4096, 2048, false},
    {"gdn_out  ", 2048, 4096, true},
    {"attn_o   ", 2048, 2048, true},
};

constexpr uint32_t kD = 2048, kHC = 4, kLmN = 248320, kKmax = 4096, kRmax = 8;
constexpr uint64_t kLmBytes = uint64_t(kLmN) * kD;
// Dense region: one decode step's distinct plain8 weights (30 x (6144 + 4096 + 2048 * 2) + 10 x (4096 + 2048)) x 2048.
constexpr uint64_t kDenseBytes = (30ull * (6144 + 4096 + 4096) + 10ull * (4096 + 2048)) * 2048ull + (16ull << 20);
constexpr uint64_t kWBytes = kLmBytes + kDenseBytes;

struct Fixture {
    Buf w;          // random weight bytes: [0, kLmBytes) lm_head plain8, then the dense region
    Buf s_row;      // fp16 [kLmN] in [0.25, 2)
    Buf out_signs;  // [kLmN / 32]
    Buf x;          // FP32 [8, kKmax] in [-1, 1]
    Buf hc_x0;      // pristine BF16 X [8, kHC * kD]
    Buf inj;        // BF16 [8, kHC]
    Buf ws;         // p6v workspace (zeroed; counters self-reset)
    Buf part;       // baseline split-K partials
};
Fixture* g_fx = nullptr;
constexpr uint64_t kWsSlice = 1ull << 20;  // per-site p6v workspace slice (>= any gemv / head workspace here)
constexpr uint32_t kWsSlices = 8;

void setup_fixture(Fixture& f) {
    f.w = make_buf(kWBytes);
    fill_random(f.w.as<uint8_t>(), kWBytes, 0xF17Bull);
    f.s_row = make_buf(uint64_t(kLmN) * 2);
    uint16_t* s = f.s_row.as<uint16_t>();
    for (uint32_t i = 0; i < kLmN; ++i) {
        const uint64_t h = splitmix(0x5C0ull + i);
        s[i] = uint16_t(((13 + h % 3) << 10) | ((h >> 8) & 1023));
    }
    f.out_signs = make_buf(kLmN / 8 + 64);
    fill_random(f.out_signs.as<uint8_t>(), kLmN / 8 + 64, 0x51605ull);
    f.x = make_buf(uint64_t(kRmax) * kKmax * 4);
    float* xf = f.x.as<float>();
    // Full-mantissa x' in (-1, 1): coarse lattice values (e.g. k / 2048) make every FP32 partial sum exact for plain8 /
    // split codes, so any summation order would compare bit-equal and the rows-exact / rel_l2 checks would be vacuous.
    for (uint32_t i = 0; i < kRmax * kKmax; ++i) {
        xf[i] = float(double(splitmix(0x1234ull + i) >> 11) * 0x1p-52 - 1.0);
    }
    f.hc_x0 = make_buf(uint64_t(kRmax) * kHC * kD * 2);
    uint16_t* hx = f.hc_x0.as<uint16_t>();
    for (uint32_t i = 0; i < kRmax * kHC * kD; ++i) hx[i] = f2bf(float(int(splitmix(0x77ull + i) % 2001) - 1000) / 250.0f);
    f.inj = make_buf(uint64_t(kRmax) * kHC * 2);
    uint16_t* ij = f.inj.as<uint16_t>();
    for (uint32_t i = 0; i < kRmax * kHC; ++i) ij[i] = f2bf(2.0f * float(splitmix(0x99ull + i) % 1000) / 1000.0f);
    f.ws = make_buf(kWsSlice * kWsSlices + fitq_p6v_head_workspace_bytes(kLmN));
    f.part = make_buf(uint64_t(8) * kRmax * 8192 * 4);
}

BufferView ws_slice(uint32_t i) { return g_fx->ws.at(uint64_t(i) * kWsSlice, kWsSlice); }
BufferView ws_head() { return g_fx->ws.from(kWsSlice * kWsSlices); }

// The graph's fixed per-shape split_k for the strict GEMV (qwen4_graph.cpp fq_linear, opt on).
uint32_t graph_sk(uint32_t n, uint32_t k) {
    const uint32_t kt = k / 16;
    if (n <= 1024 && kt % 8 == 0) return 8;
    if (n <= 2048 && kt % 4 == 0) return 4;
    if (n <= 4096 && kt % 2 == 0) return 2;
    return 1;
}

FitqGemvArgs base_args(const CodeName& c, const BufferView& streams, uint32_t n, uint32_t k, uint32_t rot_out,
                       const BufferView& x, const BufferView& y, uint32_t rows, bool f32, uint32_t sk) {
    FitqGemvArgs a;
    a.code = c.code;
    a.streams = streams;
    a.s_row = g_fx->s_row.at(0, uint64_t(n) * 2);
    a.out_signs = g_fx->out_signs.at(0, uint64_t((n + 31) / 32) * 4);
    a.x_rot = x;
    a.y = y;
    a.part = g_fx->part.view();
    a.rows = rows;
    a.n = n;
    a.k = k;
    a.rot_out = rot_out;
    a.split_k = sk;
    a.x_stride = k;
    a.y_stride = n;
    a.unit = c.unit;
    a.out_f32 = f32;
    return a;
}

FitqP6vGemvArgs pv_args(const CodeName& c, const BufferView& streams, uint32_t n, uint32_t k, const BufferView& x,
                        const BufferView& y, uint32_t rows, FitqEpilogueMode ep, bool f32, const BufferView& ws) {
    FitqP6vGemvArgs a;
    a.code = c.code;
    a.epilogue = ep;
    a.streams = streams;
    a.s_row = g_fx->s_row.at(0, uint64_t(n) * 2);
    a.out_signs = g_fx->out_signs.at(0, uint64_t((n + 31) / 32) * 4);
    a.x_rot = x;
    a.y = y;
    a.workspace = ws;
    a.rows = rows;
    a.n = n;
    a.k = k;
    a.x_stride = k;
    a.y_stride = n;
    a.unit = c.unit;
    a.out_f32 = f32;
    return a;
}

// qw4_hc_write (Qw4HcWriteParams, 8 x u32) / qw4_argmax (Qw4ArgmaxParams, 4 x u32) — family kernels used only as the
// baseline / reference (dispatched by name from the loaded qwen4.metallib; no family header).
void hc_write_gpu(MetalCommandStream& s, const BufferView& X, const BufferView& y, const BufferView& inj, uint32_t rows,
                  uint32_t d) {
    const uint32_t p[8] = {rows, d, kHC, kHC * d, d, kHC, 0, 0};
    const BufferView b[3] = {X, y, inj};
    s.dispatch_threadgroups(g_gpu->hc_write, (d + 255) / 256, rows, 1, 256, 1, 1, b, 3, p, sizeof p, 0);
}
void argmax_gpu(MetalCommandStream& s, const BufferView& logits, const BufferView& ids, const BufferView& vals,
                uint32_t rows, uint32_t vocab) {
    const uint32_t p[4] = {rows, vocab, vocab, 0};
    const BufferView b[3] = {logits, ids, vals};
    s.dispatch_threadgroups(g_gpu->argmax, rows, 1, 1, 1024, 1, 1, b, 3, p, sizeof p, 0);
}

// CPU qw4_hc_write_elem over rows [0, rows): X[r, s*d + n] = rA(X + rA(y * inj[r, s])).
void hc_write_cpu(uint16_t* X, const uint16_t* y, const uint16_t* inj, uint32_t rows, uint32_t d) {
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t s = 0; s < kHC; ++s) {
            const float ij = bf2f(inj[r * kHC + s]);
            for (uint32_t n = 0; n < d; ++n) {
                uint16_t& xb = X[size_t(r) * kHC * d + size_t(s) * d + n];
                const float t = rA(bf2f(y[size_t(r) * d + n]) * ij);
                xb = f2bf(bf2f(xb) + t);
            }
        }
}

// =====================================================================================================================
// gemv: rows-exact + rel_l2 vs strict
// =====================================================================================================================
void test_gemv() {
    std::printf("\n-- p6v GEMV rot_out 128: R = 2..8 == R = 1 (0-bit BF16 + FP32), rel_l2 vs strict dyn_fitq_gemv\n");
    Fixture& f = *g_fx;
    Buf y1 = make_buf(uint64_t(kRmax) * 6144 * 4), y8 = make_buf(uint64_t(kRmax) * 6144 * 4),
        yr = make_buf(uint64_t(kRmax) * 6144 * 4), yb = make_buf(uint64_t(kRmax) * 6144 * 2);
    double worst_rel = 0;
    for (const CodeName& c : kCodes) {
        for (const Shape& sh : kShapes) {
            const BufferView w = f.w.at(kLmBytes, fitq_weight_bytes(c.code, sh.n, sh.k));
            bool exact = true;
            uint32_t bad_r = 0;
            for (int f32 = 0; f32 < 2; ++f32) {
                const uint32_t esz = f32 ? 4 : 2;
                std::memset(y1.as<uint8_t>(), 0xFF, size_t(y1.mb.size));  // NaN sentinel: every output must be written
                RUN_OK("p6v R=1", {
                    for (uint32_t t = 0; t < kRmax; ++t) {
                        if (t > 0) s.stage_barrier(StageBarrier::DispatchToDispatch);  // shared workspace
                        const Status st = PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.from(uint64_t(t) * sh.k * 4),
                                                               y1.from(uint64_t(t) * sh.n * esz), 1,
                                                               FitqEpilogueMode::Store, f32 != 0, ws_slice(0)));
                        if (!st.ok()) return st;
                    }
                    return Status::Ok();
                });
                for (uint32_t R = 2; R <= kRmax; ++R) {
                    std::memset(y8.as<uint8_t>(), 0xFF, size_t(y8.mb.size));
                    RUN_OK("p6v R", {
                        return PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.view(), y8.view(), R, FitqEpilogueMode::Store,
                                                    f32 != 0, ws_slice(0)));
                    });
                    if (std::memcmp(y8.as<uint8_t>(), y1.as<uint8_t>(), size_t(R) * sh.n * esz) != 0) {
                        if (exact) bad_r = R + (f32 ? 100u : 0u);
                        exact = false;
                    }
                }
            }
            // y8 holds the FP32 R = 8 output; strict reference (FP32 + BF16) at the graph's split_k.
            const uint32_t sk = graph_sk(sh.n, sh.k);
            std::memset(yr.as<uint8_t>(), 0xFF, size_t(yr.mb.size));
            std::memset(yb.as<uint8_t>(), 0xFF, size_t(yb.mb.size));
            RUN_OK("strict f32", { return FK().gemv(s, base_args(c, w, sh.n, sh.k, 128, f.x.view(), yr.view(), kRmax, true, sk)); });
            RUN_OK("strict bf16", { return FK().gemv(s, base_args(c, w, sh.n, sh.k, 128, f.x.view(), yb.view(), kRmax, false, sk)); });
            RelL2 rl;
            for (size_t i = 0; i < size_t(kRmax) * sh.n; ++i) rl.add(y8.as<float>()[i], yr.as<float>()[i]);
            // BF16 agreement: p6v R = 8 BF16 output == strict BF16 (y1 holds the FP32 R=1 rows; recompute BF16 R = 8).
            std::memset(y8.as<uint8_t>(), 0xFF, size_t(y8.mb.size));
            RUN_OK("p6v bf16", {
                return PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.view(), y8.view(), kRmax, FitqEpilogueMode::Store, false,
                                            ws_slice(0)));
            });
            size_t same = 0;
            for (size_t i = 0; i < size_t(kRmax) * sh.n; ++i) same += y8.as<uint16_t>()[i] == yb.as<uint16_t>()[i];
            worst_rel = std::max(worst_rel, rl.rel());
            const FitqP6vPlan pl = PV().plan(c.code, sh.n, sh.k);
            char rm[48];
            std::snprintf(rm, sizeof rm, exact ? "0-bit" : "MISMATCH at R=%u%s", bad_r % 100, bad_r >= 100 ? " (f32)" : "");
            // |ref| guards against a vacuous pass (nothing written by either kernel).
            report(exact && rl.rel() <= 1e-4 && rl.nonfinite == 0 && rl.den > 0,
                   "%-6s %s[%4u<-%4u] S=%u KI=%u: R=2..8 == R=1 %s; FP32 rel_l2 %.2e max_abs %.2e |ref| %.3e vs strict "
                   "(sk=%u); BF16 == strict %.4f%%", c.name, sh.name, sh.n, sh.k, pl.split_k, pl.ksplit, rm, rl.rel(),
                   rl.max_abs, std::sqrt(rl.den), sk, 100.0 * double(same) / double(size_t(kRmax) * sh.n));
        }
    }
    std::printf("  worst FP32 rel_l2 vs strict: %.3e\n", worst_rel);
}

// =====================================================================================================================
// hcwrite: fused HcWrite == Store + qw4_hc_write (CPU + GPU), Residual == CPU
// =====================================================================================================================
void test_hcwrite() {
    std::printf("\n-- p6v fused HcWrite (gdn_out / attn_o) == p6v Store + qw4_hc_write (CPU + GPU), Residual\n");
    Fixture& f = *g_fx;
    const uint64_t xbytes = uint64_t(kRmax) * kHC * kD * 2;
    Buf ys = make_buf(uint64_t(kRmax) * kD * 2), yh = make_buf(uint64_t(kRmax) * kD * 2), Xf = make_buf(xbytes),
        Xg = make_buf(xbytes), yf = make_buf(uint64_t(kRmax) * kD * 4), yres = make_buf(uint64_t(kRmax) * kD * 2);
    std::vector<uint16_t> Xc(size_t(kRmax) * kHC * kD), r0(size_t(kRmax) * kD);
    for (size_t i = 0; i < r0.size(); ++i) r0[i] = f2bf(float(int(splitmix(0xAB0ull + i) % 2001) - 1000) / 100.0f);
    for (const CodeName& c : kCodes) {
        for (const Shape& sh : kShapes) {
            if (!sh.hc) continue;
            const BufferView w = f.w.at(kLmBytes, fitq_weight_bytes(c.code, sh.n, sh.k));
            bool ok_cpu = true, ok_gpu = true, ok_y = true;
            for (uint32_t R = 1; R <= kRmax; ++R) {
                std::memcpy(Xf.as<uint8_t>(), f.hc_x0.as<uint8_t>(), xbytes);
                std::memcpy(Xg.as<uint8_t>(), f.hc_x0.as<uint8_t>(), xbytes);
                RUN_OK("store+hc", {
                    Status st = PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.view(), ys.view(), R, FitqEpilogueMode::Store,
                                                     false, ws_slice(0)));
                    if (!st.ok()) return st;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    hc_write_gpu(s, Xg.view(), ys.view(), f.inj.view(), R, sh.n);
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                    FitqP6vGemvArgs a = pv_args(c, w, sh.n, sh.k, f.x.view(), yh.view(), R, FitqEpilogueMode::HcWrite,
                                                false, ws_slice(0));
                    a.hc_x = Xf.view();
                    a.hc_inj = f.inj.view();
                    a.hc_count = kHC;
                    return PV().gemv(s, a);
                });
                std::memcpy(Xc.data(), f.hc_x0.as<uint16_t>(), xbytes);
                hc_write_cpu(Xc.data(), ys.as<uint16_t>(), f.inj.as<uint16_t>(), R, sh.n);
                const size_t xr = size_t(R) * kHC * kD * 2;
                ok_cpu &= std::memcmp(Xc.data(), Xf.as<uint8_t>(), xr) == 0;
                ok_gpu &= std::memcmp(Xg.as<uint8_t>(), Xf.as<uint8_t>(), xr) == 0;
                ok_y &= std::memcmp(ys.as<uint8_t>(), yh.as<uint8_t>(), size_t(R) * sh.n * 2) == 0;
                ok_cpu &= std::memcmp(Xc.data() + size_t(R) * kHC * kD, f.hc_x0.as<uint16_t>() + size_t(R) * kHC * kD,
                                      xbytes - xr) == 0 &&
                          std::memcmp(Xf.as<uint8_t>() + xr, f.hc_x0.as<uint8_t>() + xr, xbytes - xr) == 0;
            }
            report(ok_cpu && ok_gpu && ok_y, "%-6s %s[%4u<-%4u] R=1..8: fused HcWrite X == CPU qw4_hc_write %s, == GPU "
                   "qw4_hc_write %s, y == Store %s", c.name, sh.name, sh.n, sh.k, ok_cpu ? "0-bit" : "MISMATCH",
                   ok_gpu ? "0-bit" : "MISMATCH", ok_y ? "0-bit" : "MISMATCH");
        }
    }
    for (int ci : {7, 4}) {  // Residual epilogue: y = rA(y0 + rA(o)) with o the FP32 Store output
        const CodeName& c = kCodes[ci];
        const Shape& sh = kShapes[3];
        const BufferView w = f.w.at(kLmBytes, fitq_weight_bytes(c.code, sh.n, sh.k));
        std::memcpy(yres.as<uint16_t>(), r0.data(), r0.size() * 2);
        RUN_OK("residual", {
            Status st = PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.view(), yf.view(), kRmax, FitqEpilogueMode::Store, true,
                                             ws_slice(0)));
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            return PV().gemv(s, pv_args(c, w, sh.n, sh.k, f.x.view(), yres.view(), kRmax, FitqEpilogueMode::Residual,
                                        false, ws_slice(0)));
        });
        size_t bad = 0;
        for (size_t i = 0; i < size_t(kRmax) * sh.n; ++i)
            bad += yres.as<uint16_t>()[i] != f2bf(bf2f(r0[i]) + rA(yf.as<float>()[i]));
        report(bad == 0, "%-6s %s Residual epilogue == rA(y0 + rA(o_fp32)): %zu mismatches", c.name, sh.name, bad);
    }
}

// =====================================================================================================================
// head: logits rows-exact, rel_l2, fused argmax, tie-break
// =====================================================================================================================
FitqP6vHeadArgs head_args(const BufferView& x, uint32_t rows, const BufferView& logits, const BufferView& ids,
                          const BufferView& vals) {
    FitqP6vHeadArgs a;
    a.streams = g_fx->w.at(0, kLmBytes);
    a.s_row = g_fx->s_row.at(0, uint64_t(kLmN) * 2);
    a.x_rot = x;
    a.logits = logits;
    a.workspace = ws_head();
    a.out_id = ids;
    a.out_val = vals;
    a.rows = rows;
    a.n = kLmN;
    a.k = kD;
    a.x_stride = kD;
    a.y_stride = kLmN;
    a.unit = 1.0f;
    return a;
}

void test_head() {
    std::printf("\n-- p6v plain8 lm_head [248320<-2048]: logits rows-exact, fused greedy argmax, tie-break\n");
    Fixture& f = *g_fx;
    const uint64_t lb = uint64_t(kRmax) * kLmN * 4;
    Buf l1 = make_buf(lb), l8 = make_buf(lb), lr = make_buf(lb), ids = make_buf(64), vals = make_buf(64),
        ids2 = make_buf(64), vals2 = make_buf(64), xt = make_buf(uint64_t(kRmax) * kD * 4);
    // x' rows with kD stride (the fixture x has kKmax stride): copy the first kD of each row.
    for (uint32_t r = 0; r < kRmax; ++r) std::memcpy(xt.as<float>() + r * kD, f.x.as<float>() + r * kKmax, kD * 4);
    RUN_OK("head R=1", {
        for (uint32_t t = 0; t < kRmax; ++t) {
            const Status st = PV().lm_head_logits(s, head_args(xt.from(uint64_t(t) * kD * 4), 1,
                                                              l1.from(uint64_t(t) * kLmN * 4), ids.view(), vals.view()));
            if (!st.ok()) return st;
        }
        return Status::Ok();
    });
    bool exact = true;
    for (uint32_t R = 2; R <= kRmax; ++R) {
        RUN_OK("head R", { return PV().lm_head_logits(s, head_args(xt.view(), R, l8.view(), ids.view(), vals.view())); });
        exact &= std::memcmp(l8.as<uint8_t>(), l1.as<uint8_t>(), size_t(R) * kLmN * 4) == 0;
    }
    FitqGemvArgs ba = base_args(kCodes[7], f.w.at(0, kLmBytes), kLmN, kD, 1, xt.view(), lr.view(), kRmax, true, 1);
    RUN_OK("strict head", { return FK().gemv(s, ba); });
    RelL2 rl;
    for (size_t i = 0; i < size_t(kRmax) * kLmN; ++i) rl.add(l8.as<float>()[i], lr.as<float>()[i]);
    report(exact && rl.rel() <= 1e-4 && rl.nonfinite == 0,
           "plain8 head logits: R=2..8 == R=1 %s; FP32 rel_l2 %.2e max_abs %.2e vs strict dyn_fitq_gemv_plain8",
           exact ? "0-bit" : "MISMATCH", rl.rel(), rl.max_abs);

    // Fused argmax vs p6v logits + CPU argmax and + GPU qw4_argmax; agreement with strict gemv + qw4_argmax.
    uint32_t agree_strict = 0;
    bool fused_ok = true;
    for (uint32_t R = 1; R <= kRmax; ++R) {
        RUN_OK("argmax", {
            Status st = PV().lm_head_logits(s, head_args(xt.view(), R, l8.view(), ids.view(), vals.view()));
            if (!st.ok()) return st;
            st = PV().lm_head_argmax(s, head_args(xt.view(), R, BufferView{}, ids.view(), vals.view()));
            if (!st.ok()) return st;
            s.stage_barrier(StageBarrier::DispatchToDispatch);
            argmax_gpu(s, l8.view(), ids2.view(), vals2.view(), R, kLmN);
            return Status::Ok();
        });
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t ci;
            float cv;
            cpu_argmax(l8.as<float>() + size_t(r) * kLmN, kLmN, &ci, &cv);
            const uint32_t gi = uint32_t(ids.as<int32_t>()[r]);
            fused_ok &= gi == ci && fbits(vals.as<float>()[r]) == fbits(cv);
            fused_ok &= uint32_t(ids2.as<int32_t>()[r]) == gi && fbits(vals2.as<float>()[r]) == fbits(vals.as<float>()[r]);
            if (R == kRmax) {
                uint32_t si;
                float sv;
                cpu_argmax(lr.as<float>() + size_t(r) * kLmN, kLmN, &si, &sv);
                agree_strict += si == gi;
            }
        }
    }
    report(fused_ok, "fused argmax R=1..8 == p6v logits + CPU argmax and == p6v logits + qw4_argmax (0-bit id + value)");
    std::printf("  info: fused argmax == strict gemv + argmax on %u / %u rows (R = 8)\n", agree_strict, kRmax);

    // Tie-break: identical dominating rows; x rows share one sign pattern so the rows dominate for every r.
    Buf xs = make_buf(uint64_t(kRmax) * kD * 4);
    for (uint32_t r = 0; r < kRmax; ++r)
        for (uint32_t k = 0; k < kD; ++k) {
            const float mag = float(1 + splitmix(0x3E5ull + r * kD + k) % 1000) / 1000.0f;
            xs.as<float>()[r * kD + k] = (splitmix(0x51Cull + k) & 1) ? mag : -mag;
        }
    uint8_t* W = f.w.as<uint8_t>();
    uint16_t* S = f.s_row.as<uint16_t>();
    const uint32_t tie_rows[4] = {0, 17, 124001, kLmN - 1};
    std::vector<uint8_t> saved(size_t(4) * kD);
    uint16_t saved_s[4];
    for (int i = 0; i < 4; ++i) {
        std::memcpy(saved.data() + size_t(i) * kD, W + size_t(tie_rows[i]) * kD, kD);
        saved_s[i] = S[tie_rows[i]];
    }
    auto set_dom = [&](uint32_t row) {
        for (uint32_t k = 0; k < kD; ++k) W[size_t(row) * kD + k] = (splitmix(0x51Cull + k) & 1) ? 255 : 0;
        S[row] = 0x3C00;  // 1.0
    };
    auto restore = [&](int i) {
        std::memcpy(W + size_t(tie_rows[i]) * kD, saved.data() + size_t(i) * kD, kD);
        S[tie_rows[i]] = saved_s[i];
    };
    auto check = [&](const Buf& x, uint32_t expect, const char* what) {
        bool ok = true;
        for (uint32_t R = 1; R <= kRmax && ok; ++R) {
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                Status e = PV().lm_head_logits(s, head_args(x.view(), R, l8.view(), ids.view(), vals.view()));
                if (!e.ok()) return e;
                e = PV().lm_head_argmax(s, head_args(x.view(), R, BufferView{}, ids.view(), vals.view()));
                if (!e.ok()) return e;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                argmax_gpu(s, l8.view(), ids2.view(), vals2.view(), R, kLmN);
                return Status::Ok();
            });
            if (!st.ok()) {
                ok = false;
                break;
            }
            for (uint32_t r = 0; r < R; ++r) {
                uint32_t ci;
                float cv;
                cpu_argmax(l8.as<float>() + size_t(r) * kLmN, kLmN, &ci, &cv);
                ok &= uint32_t(ids.as<int32_t>()[r]) == expect && ci == expect &&
                      uint32_t(ids2.as<int32_t>()[r]) == expect && fbits(vals.as<float>()[r]) == fbits(cv);
            }
        }
        report(ok, "tie-break %s: fused argmax == %u (lowest id) for every row, R = 1..8 (== CPU / qw4_argmax)", what,
               expect);
    };
    for (uint32_t r : tie_rows) set_dom(r);
    check(xs, 0, "{0, 17, 124001, 248319}");
    restore(0);
    check(xs, 17, "{17, 124001, 248319}");
    restore(1);
    check(xs, 124001, "{124001, 248319} (cross-threadgroup + tail block)");
    restore(2);
    restore(3);
    Buf xz = make_buf(uint64_t(kRmax) * kD * 4);
    check(xz, 0, "all-zero x (every logit == 0)");
}

// =====================================================================================================================
// Paired ABBA benchmarks
// =====================================================================================================================
constexpr int kCycles = 6;  // cycle 0 dropped

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ABBA: each cycle runs A, B, B, A (one frame each); returns per-variant per-op medians (cycle 0 dropped).
template <typename FA, typename FB>
bool abba(FA&& fa, FB&& fb, uint32_t ops, double* ma, double* mb) {
    std::vector<double> ta, tb;
    for (int cyc = 0; cyc < kCycles; ++cyc) {
        for (int v : {0, 1, 1, 0}) {
            const Status st = run_frame([&](MetalCommandStream& s) -> Status { return v == 0 ? fa(s) : fb(s); });
            if (!st.ok()) {
                report(false, "bench: %s", st.message.c_str());
                return false;
            }
            if (cyc > 0) (v == 0 ? ta : tb).push_back(g_gpu->stream->last_gpu_duration_us() / ops);
        }
    }
    *ma = median(ta);
    *mb = median(tb);
    return true;
}

constexpr uint32_t kReps = 16;  // dependent ops per frame (barrier after each), weights rotate over kReps copies

void bench_shapes() {
    std::printf("\n-- ABBA per shape x code (us / op, median, cycle 0 dropped; A = FitqKernels::gemv [+ hc_write], "
                "B = p6v)\n");
    Fixture& f = *g_fx;
    Buf y = make_buf(uint64_t(kRmax) * 6144 * 4), X = make_buf(uint64_t(kRmax) * kHC * kD * 2);
    std::memcpy(X.as<uint8_t>(), f.hc_x0.as<uint8_t>(), size_t(X.mb.size));
    for (const Shape& sh : kShapes) {
        double geo[2] = {0, 0};
        for (uint32_t R : {1u, 8u}) {
            double lsum = 0;
            for (const CodeName& c : kCodes) {
                const uint64_t wb = fitq_weight_bytes(c.code, sh.n, sh.k);
                const uint64_t stride = (wb + 65535) & ~uint64_t(65535);
                const uint32_t sk = graph_sk(sh.n, sh.k);
                auto A = [&](MetalCommandStream& s) -> Status {
                    for (uint32_t i = 0; i < kReps; ++i) {
                        const BufferView w = f.w.at(kLmBytes + stride * i, wb);
                        const Status st = FK().gemv(s, base_args(c, w, sh.n, sh.k, 128, f.x.view(), y.view(), R, false, sk));
                        if (!st.ok()) return st;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                        if (sh.hc) {
                            hc_write_gpu(s, X.view(), y.view(), f.inj.view(), R, sh.n);
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                    }
                    return Status::Ok();
                };
                auto B = [&](MetalCommandStream& s) -> Status {
                    for (uint32_t i = 0; i < kReps; ++i) {
                        const BufferView w = f.w.at(kLmBytes + stride * i, wb);
                        FitqP6vGemvArgs a = pv_args(c, w, sh.n, sh.k, f.x.view(), y.view(), R,
                                                    sh.hc ? FitqEpilogueMode::HcWrite : FitqEpilogueMode::Store, false,
                                                    ws_slice(0));
                        a.hc_x = X.view();
                        a.hc_inj = f.inj.view();
                        a.hc_count = kHC;
                        const Status st = PV().gemv(s, a);
                        if (!st.ok()) return st;
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                    return Status::Ok();
                };
                double ma = 0, mb = 0;
                if (!abba(A, B, kReps, &ma, &mb)) return;
                lsum += std::log(ma / mb);
                const FitqP6vPlan pl = PV().plan(c.code, sh.n, sh.k);
                std::printf("[bench p6v shape] %s[%4u<-%4u]%s R=%u %-6s A %7.1f  B %7.1f us  speedup %.2fx  (sk=%u | S=%u "
                            "KI=%u)  B %.0f GB/s\n", sh.name, sh.n, sh.k, sh.hc ? "+hc" : "   ", R, c.name, ma, mb, ma / mb,
                            sk, pl.split_k, pl.ksplit, double(wb) / (mb * 1e3));
            }
            geo[R == 1 ? 0 : 1] = std::exp(lsum / 8.0);
        }
        std::printf("[bench p6v shape] %s[%4u<-%4u] geomean speedup over 8 codes: R=1 %.2fx  R=8 %.2fx\n", sh.name, sh.n,
                    sh.k, geo[0], geo[1]);
    }
}

// One decode step's dense projections: 30 GDN layers (qkv [6144<-2048] || z [4096<-2048], out [2048<-4096] + HcWrite)
// and 10 attention layers (q [4096<-2048], o [2048<-2048] + HcWrite); distinct weights per projection.
void bench_step() {
    std::printf("\n-- ABBA dense decode step (40 layers, 110 projections, distinct weights; ms / step)\n");
    Fixture& f = *g_fx;
    struct Proj {
        uint32_t n, k;
        bool     hc, concurrent;  // concurrent: no barrier before the NEXT projection (qkv || z)
        uint64_t off;
        int      code;
    };
    Buf y = make_buf(uint64_t(kRmax) * 6144 * 4), y2 = make_buf(uint64_t(kRmax) * 6144 * 4),
        X = make_buf(uint64_t(kRmax) * kHC * kD * 2);
    std::memcpy(X.as<uint8_t>(), f.hc_x0.as<uint8_t>(), size_t(X.mb.size));
    // mix 0: all plain8 | 1: every code in rotation | 2: FITQ-5.00bpw-like (71 of 110 plain8, 39 packed t2..t6 spread).
    const char* kMixName[3] = {"plain8", "mix8", "fitq5"};
    for (int mix = 0; mix < 3; ++mix) {
        std::vector<Proj> P;
        uint64_t off = kLmBytes;
        int idx = 0;
        auto add = [&](uint32_t n, uint32_t k, bool hc, bool conc) {
            const int code = mix == 0 ? 7 : mix == 1 ? (idx * 3) % 8 : ((idx * 39) % 110 < 39 ? idx % 7 : 7);
            ++idx;
            P.push_back({n, k, hc, conc, off, code});
            off += (uint64_t(n) * k + 65535) & ~uint64_t(65535);
        };
        for (int l = 0; l < 40; ++l) {
            if (l % 4 != 3) {
                add(6144, 2048, false, true);
                add(4096, 2048, false, false);
                add(2048, 4096, true, false);
            } else {
                add(4096, 2048, false, false);
                add(2048, 2048, true, false);
            }
        }
        if (off > kWBytes) {
            report(false, "bench_step: weight region overflow");
            return;
        }
        for (uint32_t R : {1u, 8u}) {
            auto A = [&](MetalCommandStream& s) -> Status {
                for (size_t i = 0; i < P.size(); ++i) {
                    const Proj& p = P[i];
                    const CodeName& c = kCodes[p.code];
                    const uint32_t sk = graph_sk(p.n, p.k);
                    const BufferView w = f.w.at(p.off, fitq_weight_bytes(c.code, p.n, p.k));
                    const Status st = FK().gemv(s, base_args(c, w, p.n, p.k, 128, f.x.view(), p.concurrent ? y2.view() : y.view(),
                                                             R, false, sk));
                    if (!st.ok()) return st;
                    if (sk > 1 || !p.concurrent) s.stage_barrier(StageBarrier::DispatchToDispatch);
                    if (p.hc) {
                        hc_write_gpu(s, X.view(), y.view(), f.inj.view(), R, p.n);
                        s.stage_barrier(StageBarrier::DispatchToDispatch);
                    }
                }
                return Status::Ok();
            };
            auto B = [&](MetalCommandStream& s) -> Status {
                for (size_t i = 0; i < P.size(); ++i) {
                    const Proj& p = P[i];
                    const CodeName& c = kCodes[p.code];
                    const BufferView w = f.w.at(p.off, fitq_weight_bytes(c.code, p.n, p.k));
                    FitqP6vGemvArgs a = pv_args(c, w, p.n, p.k, f.x.view(), p.concurrent ? y2.view() : y.view(), R,
                                                p.hc ? FitqEpilogueMode::HcWrite : FitqEpilogueMode::Store, false,
                                                ws_slice(p.concurrent ? 1 : 0));
                    a.hc_x = X.view();
                    a.hc_inj = f.inj.view();
                    a.hc_count = kHC;
                    const Status st = PV().gemv(s, a);
                    if (!st.ok()) return st;
                    if (!p.concurrent) s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            double ma = 0, mb = 0;
            if (!abba(A, B, 1, &ma, &mb)) return;
            std::printf("[bench p6v step] %-6s R=%u  A %8.3f ms  B %8.3f ms  speedup %.2fx  (dispatches A %zu+%d hc, B %zu)\n",
                        kMixName[mix], R, ma / 1e3, mb / 1e3, ma / mb, P.size(), 40, P.size());
        }
    }
}

void bench_head() {
    std::printf("\n-- ABBA plain8 lm_head [248320<-2048] greedy (A = gemv FP32 logits + qw4_argmax, B = fused p6v)\n");
    Fixture& f = *g_fx;
    Buf l = make_buf(uint64_t(kRmax) * kLmN * 4), ids = make_buf(64), vals = make_buf(64),
        xt = make_buf(uint64_t(kRmax) * kD * 4);
    for (uint32_t r = 0; r < kRmax; ++r) std::memcpy(xt.as<float>() + r * kD, f.x.as<float>() + r * kKmax, kD * 4);
    constexpr uint32_t kHeadReps = 4;
    for (uint32_t R : {1u, 2u, 4u, 8u}) {
        auto A = [&](MetalCommandStream& s) -> Status {
            for (uint32_t i = 0; i < kHeadReps; ++i) {
                const Status st = FK().gemv(s, base_args(kCodes[7], f.w.at(0, kLmBytes), kLmN, kD, 1, xt.view(), l.view(),
                                                         R, true, 1));
                if (!st.ok()) return st;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
                argmax_gpu(s, l.view(), ids.view(), vals.view(), R, kLmN);
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return Status::Ok();
        };
        auto B = [&](MetalCommandStream& s) -> Status {
            for (uint32_t i = 0; i < kHeadReps; ++i) {
                const Status st = PV().lm_head_argmax(s, head_args(xt.view(), R, BufferView{}, ids.view(), vals.view()));
                if (!st.ok()) return st;
                s.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return Status::Ok();
        };
        double ma = 0, mb = 0;
        if (!abba(A, B, kHeadReps, &ma, &mb)) return;
        std::printf("[bench p6v head] R=%u  A %8.1f us  B %8.1f us  speedup %.2fx  B %.0f GB/s\n", R, ma, mb, ma / mb,
                    double(kLmBytes) / (mb * 1e3));
    }
}

void test_bench() {
    bench_shapes();
    bench_step();
    bench_head();
}

// Plan sweep (explicit `tune` only): S x KI per shape for a code subset, R = 1 and 8 (B-only, ABBA vs the default).
void test_tune() {
    std::printf("\n-- tune: p6v plan sweep (us / op)\n");
    Fixture& f = *g_fx;
    Buf y = make_buf(uint64_t(kRmax) * 6144 * 4);
    for (const Shape& sh : kShapes) {
        for (int ci : {0, 4, 6, 7}) {
            const CodeName& c = kCodes[ci];
            const uint64_t wb = fitq_weight_bytes(c.code, sh.n, sh.k);
            const uint64_t stride = (wb + 65535) & ~uint64_t(65535);
            for (uint32_t R : {1u, 8u}) {
                std::printf("[tune] %s[%4u<-%4u] %-6s R=%u:", sh.name, sh.n, sh.k, c.name, R);
                for (uint32_t S : {1u, 2u, 4u})
                    for (uint32_t KI : {1u, 2u, 4u}) {
                        FitqP6vPlan pl{S, KI};
                        if (!fitq_p6v_plan_ok(sh.k, pl)) continue;
                        auto B = [&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < kReps; ++i) {
                                FitqP6vGemvArgs a = pv_args(c, f.w.at(kLmBytes + stride * i, wb), sh.n, sh.k, f.x.view(),
                                                            y.view(), R, FitqEpilogueMode::Store, false, ws_slice(0));
                                a.plan = pl;
                                const Status st = PV().gemv(s, a);
                                if (!st.ok()) return st;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        };
                        double ma = 0, mb = 0;
                        if (!abba(B, B, kReps, &ma, &mb)) return;
                        std::printf("  S%uK%u %6.1f", S, KI, std::min(ma, mb));
                    }
                std::printf("\n");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== dynamo FITQ p6v dense decode suite (tests/test_fitq_p6v_dense_dec) ===\n");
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
            } else if (std::strcmp(argv[i], "--gpu") != 0) {
                only = argv[i];
            }
        }
        std::string path;
        st = resolve_metallib_path(cfg, "qwen4.metallib", &path);
        if (st.ok()) st = gpu.dev->load_metallib(path);
        if (st.ok()) st = MetalCommandStream::create(*gpu.dev, kMaxArgTableSlots, &gpu.stream);
        if (st.ok()) st = gpu.fk.init(*gpu.dev);
        if (st.ok()) st = gpu.pv.init(*gpu.dev);
        if (st.ok()) st = gpu.dev->get_pipeline("qw4_hc_write", &gpu.hc_write);
        if (st.ok()) st = gpu.dev->get_pipeline("qw4_argmax", &gpu.argmax);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Device: %s | metallib: %s | p6v env enabled: %d\n", gpu.dev->caps().name.c_str(), path.c_str(),
                    int(fitq_p6v_enabled_from_env()));
        Fixture fixture;
        g_fx = &fixture;
        setup_fixture(fixture);
        struct T {
            const char* name;
            void (*fn)();
            bool        default_on;
        };
        const T tests[] = {{"gemv", test_gemv, true},          {"hcwrite", test_hcwrite, true},
                           {"head", test_head, true},          {"bench", test_bench, true},
                           {"bench_shapes", bench_shapes, false}, {"bench_step", bench_step, false},
                           {"bench_head", bench_head, false},  {"tune", test_tune, false}};
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr ? std::strcmp(only, t.name) != 0 : !t.default_on) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) report(false, "no test matched '%s'", only ? only : "");
        std::printf("\n=== FITQ p6v summary: %d checks, %d failures ===\n", g_checks, g_failures);
        g_gpu = nullptr;
        g_fx = nullptr;
        if (g_checks < 1 && only == nullptr) {  // the default run must have run its G0 checks (bench / tune: timing only)
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

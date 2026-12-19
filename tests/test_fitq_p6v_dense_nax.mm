// tests/test_fitq_p6v_dense_nax.mm — G0 + paired ABBA bench for the Phase V FITQ dense NAX kernels
// (shaders/common/dyn_fitq_gemm_nax_p6v.metal, src/kernels/fitq_nax_p6v.{hpp,mm}; lane p6v-fitq-dense-nax).
//
//   decode   : dyn_fitq_p6v_decode_<code> == FitqKernels::decode_tiles (P3a-verified) - z_ct, plain8 == u8 ^ 0x80 (0-bit)
//   accuracy : every P6V route (Stg64, Stg16, Dev64, Dev16, A8) + Base vs the STRICT rows-exact dyn_fitq_gemv chain
//              (FP32 out) for all 8 codes, rot_out 1 | 128, rot_in 128 | 256 | 2048, ragged M / N, BF16 + FP32 stores:
//              gate rel_l2 <= 5e-3. A8 (int8 activations) is measured against the same gate; when it misses, A8 is
//              reported as opt-in only and excluded from the plan matrix (never silently relaxed).
//   hc       : fused HcWrite == (store y + standalone dyn_fitq_p6v_hc_write) bitwise, and == the CPU formula
//              X <- rA(X + rA(y * inj)) bitwise, for every route.
//   argmax   : plain8 lm_head [248320 <- 2048] fused BM=16 argmax == argmax of the same tile's FP32 logits (0-bit ids),
//              vs STRICT logits (only near-ties may differ); exact-tie lowest-id test (intra- and cross-tile ties).
//   bench    : full-dispatch-chain paired ABBA (within process, round 0 dropped) over the Qwen4 FITQ dense shapes x
//              codes {plain8, t6, t5, t4, t3} x M {4, 6, 8, 12, 16, 128, 1024, 2048} + lm_head; emits kFitqNaxP6vPlan.
//              Runs when invoked directly (the fleetq gate); skipped under ctest (DYNAMO_METALLIB_DIR set) unless
//              DYNAMO_P6V_BENCH=1; DYNAMO_P6V_BENCH=0 disables it.
//
// Usage: test_fitq_p6v_dense_nax [path/x.metallib] [test-name]. Exit 0 pass, 1 fail, 77 no Metal 4 / NAX device.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/fitq_kernels.hpp"
#include "kernels/fitq_nax_p6v.hpp"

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
    FitqNaxP6vKernels                      pk;
};
Gpu* g_gpu = nullptr;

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

FitqKernels& FK() { return g_gpu->fk; }
FitqNaxP6vKernels& PK() { return g_gpu->pk; }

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

// rel_l2 = ||got - ref|| / ||ref|| (FP64), plus non-finite / unwritten detection.
struct Cmp {
    size_t n = 0, nonfinite = 0;
    double num = 0, den = 0, max_err = 0, max_ref = 0;
    void add(double got, double ref) {
        ++n;
        if (!std::isfinite(got)) {
            ++nonfinite;
            return;
        }
        num += (got - ref) * (got - ref);
        den += ref * ref;
        max_err = std::max(max_err, std::fabs(got - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
    }
    void merge(const Cmp& o) {
        n += o.n;
        nonfinite += o.nonfinite;
        num += o.num;
        den += o.den;
        max_err = std::max(max_err, o.max_err);
        max_ref = std::max(max_ref, o.max_ref);
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
    bool ok(double lim) const { return n > 0 && nonfinite == 0 && rel() <= lim; }
};

constexpr double kRelGate = 5e-3;

// =====================================================================================================================
// Fixture: random weight bytes (every bit pattern decodes for every code), fp16 s_row, out_signs.
// =====================================================================================================================
constexpr uint32_t kLmN = 248320;
constexpr uint64_t kWBytes = uint64_t(kLmN) * 2048 + (uint64_t(1) << 20);

struct CodeDesc {
    const char* name;
    FitqCode    code;
    float       unit;
};
const CodeDesc kCodes[8] = {
    {"t2", FitqCode::T2, 0.0209f},
    {"t2p5", FitqCode::T2p5, 0.0209f},
    {"t3", FitqCode::T3, 0.02089974470436573f},
    {"t3p5", FitqCode::T3p5, 0.14546477794647217f},
    {"t4", FitqCode::T4, 0.12019883841276169f},
    {"t5", FitqCode::T5, 0.033017490059137344f},
    {"t6", FitqCode::T6, 0.036778420209884644f},
    {"plain8", FitqCode::Plain8, 1.0f},
};

struct Fixture {
    Buf  w, s_row, out_signs, signs;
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
            s[i] = uint16_t(((13 + h % 3) << 10) | ((h >> 8) & 1023));  // positive normal in [0.25, 2)
        }
        g_fx->out_signs = make_buf(kLmN / 8 + 64);
        fill_random(g_fx->out_signs.as<uint8_t>(), kLmN / 8 + 64, 0x51605ull);
        g_fx->signs = make_buf(8192 / 8);
        fill_random(g_fx->signs.as<uint8_t>(), 8192 / 8, 0x516ull);
        g_fx->ready = true;
    }
    return *g_fx;
}

FitqWeight weight_view(const CodeDesc& cd, uint64_t woff, uint32_t n, uint32_t k, uint32_t rot_out) {
    Fixture& f = fx();
    FitqWeight w;
    w.code = cd.code;
    w.streams = f.w.at(woff, fitq_weight_bytes(cd.code, n, k));
    w.s_row = f.s_row.at(0, uint64_t(n) * 2);
    w.out_signs = f.out_signs.at(0, uint64_t((n + 31) / 32) * 4);
    w.n = n;
    w.k = k;
    w.rot_out = rot_out;
    w.unit = cd.unit;
    return w;
}

void fill_x(const Buf& x, size_t count, uint64_t seed) {
    uint16_t* xh = x.as<uint16_t>();
    for (size_t i = 0; i < count; ++i) xh[i] = f2bf(float(int(splitmix(seed + i) % 4001) - 2000) / 1000.0f);
}

// =====================================================================================================================
// decode: dyn_fitq_p6v_decode_<code> vs FitqKernels::decode_tiles (packed) / u8 ^ 0x80 (plain8), 0-bit
// =====================================================================================================================
void test_decode() {
    std::printf("\n-- decode-once: dyn_fitq_p6v_decode_<code> == decode_tiles - z_ct (plain8: u8 ^ 0x80), 0-bit\n");
    constexpr uint32_t N = 272, K = 640;  // ragged K / 64 (10 tiles => 2 idle simdgroups in the last threadgroup)
    Buf out = make_buf(uint64_t(N) * K), ref = make_buf(uint64_t(N) * K);
    for (int c = 0; c < 8; ++c) {
        const CodeDesc& cd = kCodes[c];
        const FitqCodeInfo* ci = fitq_code_info(cd.code);
        const FitqWeight w = weight_view(cd, 4096 * uint64_t(c), N, K, 1);
        std::memset(out.as<uint8_t>(), 0x5A, size_t(out.mb.size));
        RUN_OK("decode_i8", { return PK().decode_i8(s, w, out.view()); });
        const uint8_t* q = nullptr;
        if (!ci->plain) {
            RUN_OK("decode_tiles", { return FK().decode_tiles(s, cd.code, w.streams, ref.view(), N, K); });
            q = ref.as<uint8_t>();
        } else {
            q = fx().w.as<uint8_t>() + 4096 * uint64_t(c);
        }
        size_t bad = 0;
        for (size_t i = 0; i < size_t(N) * K; ++i) {
            const uint8_t want = uint8_t(int(q[i]) - ci->z);
            bad += out.as<uint8_t>()[i] != want;
        }
        report(bad == 0, "%-6s [%u x %u] decode-once int8 `q - z_ct` (z = %d): %zu / %u bytes differ", cd.name, N, K,
               ci->z, bad, N * K);
    }
}

// =====================================================================================================================
// accuracy: every route vs the STRICT GEMV chain
// =====================================================================================================================
struct LinCtx {
    Buf x, y, ws, hx, inj;
    uint64_t ws_bytes = 0;
};

FitqNaxP6vLinearArgs lin_args(const FitqWeight& w, const LinCtx& c, uint32_t rows, uint32_t rot_in, bool out_f32,
                           FitqNaxP6vRoute route) {
    FitqNaxP6vLinearArgs a;
    a.w = w;
    a.x = c.x.view();
    a.sign_in = fx().signs.view();
    a.y = c.y.view();
    a.workspace = c.ws.view();
    a.rows = rows;
    a.x_stride = w.k;
    a.y_stride = w.n;
    a.rot_in = rot_in;
    a.out_f32 = out_f32;
    a.route = route;
    return a;
}

bool a8_shape_ok(uint32_t k, uint32_t rot_in) {
    return k % kFitqNaxP6vA8Block == 0 && k <= kFitqNaxP6vA8MaxK && (rot_in == 128 || rot_in == 256 || rot_in == 2048);
}

double g_a8_worst = 0.0;      // worst A8 rel_l2 over the accuracy matrix
double g_bf_worst = 0.0;      // worst BF16-activation P6V route rel_l2
bool   g_a8_eligible = false; // A8 met the 5e-3 gate everywhere => eligible for the plan

void test_accuracy() {
    std::printf("\n-- accuracy: P6V routes vs STRICT dyn_fitq_gemv chain (FP32), gate rel_l2 <= %.0e, all 8 codes\n",
                kRelGate);
    struct S {
        uint32_t k, n, rot_out, rot_in;
    };
    const S shapes[] = {{2048, 256, 128, 2048}, {2048, 336, 1, 2048}, {4096, 384, 128, 2048},
                        {512, 256, 128, 256},   {256, 144, 1, 128}};
    const uint32_t Ms[] = {1, 4, 7, 9, 16, 17, 33, 64, 65, 130};
    constexpr uint32_t MM = 130, KM = 4096, NM = 384;
    LinCtx c;
    c.x = make_buf(uint64_t(MM) * KM * 2);
    fill_x(c.x, size_t(MM) * KM, 0xACC0ull);
    c.y = make_buf(uint64_t(MM) * NM * 4);
    c.ws_bytes = fitq_nax_p6v_workspace_bytes(MM, KM, NM, 8);
    c.ws = make_buf(c.ws_bytes);
    Buf ref = make_buf(uint64_t(MM) * NM * 4);
    const FitqNaxP6vRoute routes[] = {FitqNaxP6vRoute::Base,  FitqNaxP6vRoute::Stg64,  FitqNaxP6vRoute::Stg16,
                                   FitqNaxP6vRoute::Dev64, FitqNaxP6vRoute::Dev16,  FitqNaxP6vRoute::A8};
    bool a8_all = true;
    for (int ci = 0; ci < 8; ++ci) {
        const CodeDesc& cd = kCodes[ci];
        for (const S& sh : shapes) {
            const FitqWeight w = weight_view(cd, 8192 * uint64_t(ci), sh.n, sh.k, sh.rot_out);
            RUN_OK("strict ref", {
                FitqNaxP6vLinearArgs a = lin_args(w, c, MM, sh.rot_in, true, FitqNaxP6vRoute::Gemv);
                a.y = ref.view();
                a.split_k = 1;
                return PK().linear(s, a);
            });
            const float* rf = ref.as<float>();
            for (FitqNaxP6vRoute rt : routes) {
                if (rt == FitqNaxP6vRoute::A8 && !a8_shape_ok(sh.k, sh.rot_in)) continue;
                for (int f32i = 1; f32i >= 0; --f32i) {
                    const bool f32 = f32i != 0;
                    Cmp cmp;
                    for (uint32_t M : Ms) {
                        std::memset(c.y.as<uint8_t>(), 0xFF, size_t(c.y.mb.size));  // NaN fill: unwritten => fail
                        RUN_OK("route", { return PK().linear(s, lin_args(w, c, M, sh.rot_in, f32, rt)); });
                        for (uint32_t m = 0; m < M; ++m)
                            for (uint32_t n = 0; n < sh.n; ++n) {
                                const size_t i = size_t(m) * sh.n + n;
                                const double g = f32 ? double(c.y.as<float>()[i]) : double(bf2f(c.y.as<uint16_t>()[i]));
                                cmp.add(g, double(rf[i]));
                            }
                    }
                    const bool ok = cmp.ok(kRelGate);
                    if (rt == FitqNaxP6vRoute::A8) {
                        g_a8_worst = std::max(g_a8_worst, cmp.rel());
                        a8_all = a8_all && ok;
                        std::printf("  [%s] ", ok ? "PASS" : "INFO");
                        std::printf("%-6s [%4u->%3u] rot %4u/%-3u %-5s %s M in {1..130}: rel_l2 %.2e max_err %.2e "
                                    "(max|ref| %.2e)%s\n", cd.name, sh.k, sh.n, sh.rot_in, sh.rot_out,
                                    fitq_nax_p6v_route_name(rt), f32 ? "F32 " : "BF16", cmp.rel(), cmp.max_err,
                                    cmp.max_ref, ok ? "" : "  (A8 over the gate: opt-in only)");
                        if (cmp.nonfinite != 0) report(false, "A8 non-finite outputs: %zu", cmp.nonfinite);
                        continue;
                    }
                    if (rt != FitqNaxP6vRoute::Base) g_bf_worst = std::max(g_bf_worst, cmp.rel());
                    report(ok, "%-6s [%4u->%3u] rot %4u/%-3u %-5s %s M in {1..130}: rel_l2 %.2e max_err %.2e "
                           "(max|ref| %.2e) nonfinite %zu", cd.name, sh.k, sh.n, sh.rot_in, sh.rot_out,
                           fitq_nax_p6v_route_name(rt), f32 ? "F32 " : "BF16", cmp.rel(), cmp.max_err, cmp.max_ref,
                           cmp.nonfinite);
                }
            }
        }
    }
    g_a8_eligible = a8_all;
    std::printf("  accuracy summary: worst BF16-activation P6V route rel_l2 %.2e; worst A8 rel_l2 %.2e => A8 %s\n",
                g_bf_worst, g_a8_worst, g_a8_eligible ? "ELIGIBLE for the plan" : "opt-in only (excluded from plan)");
}

// =====================================================================================================================
// hc: fused HcWrite == standalone, == CPU formula (0-bit)
// =====================================================================================================================
void test_hc() {
    std::printf("\n-- HcWrite: fused == store + standalone dyn_fitq_p6v_hc_write == CPU rA(X + rA(y * inj)), 0-bit\n");
    struct S {
        uint32_t k, n, rot_out;
    };
    const S shapes[] = {{4096, 256, 128}, {2048, 192, 1}};
    const uint32_t Ms[] = {5, 16, 33, 65};
    constexpr uint32_t MM = 65, KM = 4096, NM = 256, HC = 4;
    LinCtx c;
    c.x = make_buf(uint64_t(MM) * KM * 2);
    fill_x(c.x, size_t(MM) * KM, 0x4C0ull);
    c.y = make_buf(uint64_t(MM) * NM * 2);
    c.ws = make_buf(fitq_nax_p6v_workspace_bytes(MM, KM, NM, 8));
    Buf x0 = make_buf(uint64_t(MM) * HC * NM * 2), x1 = make_buf(uint64_t(MM) * HC * NM * 2),
        x2 = make_buf(uint64_t(MM) * HC * NM * 2), y2 = make_buf(uint64_t(MM) * NM * 2), inj = make_buf(MM * HC * 2);
    for (uint32_t i = 0; i < MM * HC * NM; ++i) x0.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x770ull + i) % 2001) - 1000) / 250.0f);
    for (uint32_t i = 0; i < MM * HC; ++i) inj.as<uint16_t>()[i] = f2bf(0.25f + float(splitmix(0x1A1ull + i) % 1000) / 500.0f);
    const FitqNaxP6vRoute routes[] = {FitqNaxP6vRoute::Gemv,  FitqNaxP6vRoute::Base,  FitqNaxP6vRoute::Stg64,
                                   FitqNaxP6vRoute::Stg16, FitqNaxP6vRoute::Dev64, FitqNaxP6vRoute::Dev16,
                                   FitqNaxP6vRoute::A8};
    const FitqNaxP6vOpts base_opts = PK().opts();
    for (int ci : {7, 6, 4, 3}) {  // plain8, t6, t4, t3p5
        const CodeDesc& cd = kCodes[ci];
        for (const S& sh : shapes) {
            const FitqWeight w = weight_view(cd, 8192 * uint64_t(ci), sh.n, sh.k, sh.rot_out);
            const size_t xbytes = size_t(MM) * HC * sh.n * 2;
            for (FitqNaxP6vRoute rt : routes) {
                size_t bad_fuse = 0, bad_cpu = 0, bad_y = 0;
                for (uint32_t M : Ms) {
                    FitqNaxP6vHc hc;
                    hc.inj = inj.view();
                    hc.hc_count = HC;
                    hc.hc_row_stride = HC * sh.n;
                    hc.inj_stride = HC;
                    for (int fuse = 1; fuse >= 0; --fuse) {
                        FitqNaxP6vOpts o = base_opts;
                        o.hc_fuse = fuse != 0;
                        PK().set_opts(o);
                        Buf& xt = fuse ? x1 : x2;
                        std::memcpy(xt.as<uint8_t>(), x0.as<uint8_t>(), xbytes);
                        hc.x = xt.view();
                        FitqNaxP6vLinearArgs a = lin_args(w, c, M, 2048, false, rt);
                        a.y = fuse ? c.y.view() : y2.view();
                        a.hc = hc;
                        RUN_OK("hc route", { return PK().linear(s, a); });
                    }
                    PK().set_opts(base_opts);
                    bad_y += std::memcmp(c.y.as<uint8_t>(), y2.as<uint8_t>(), size_t(M) * sh.n * 2) != 0;
                    bad_fuse += std::memcmp(x1.as<uint8_t>(), x2.as<uint8_t>(), xbytes) != 0;
                    for (uint32_t m = 0; m < MM; ++m)
                        for (uint32_t st = 0; st < HC; ++st)
                            for (uint32_t n = 0; n < sh.n; ++n) {
                                const size_t xi = size_t(m) * HC * sh.n + st * sh.n + n;
                                uint16_t want = x0.as<uint16_t>()[xi];
                                if (m < M) {
                                    const float yv = bf2f(c.y.as<uint16_t>()[size_t(m) * sh.n + n]);
                                    want = f2bf(bf2f(want) + rA(yv * bf2f(inj.as<uint16_t>()[m * HC + st])));
                                }
                                bad_cpu += x1.as<uint16_t>()[xi] != want;
                            }
                }
                report(bad_y == 0 && bad_fuse == 0 && bad_cpu == 0,
                       "%-6s [%4u->%3u] rot %-3u %-5s HcWrite M in {5,16,33,65}: y fused==unfused %s, X fused==unfused "
                       "%s, X == CPU formula (%zu elems differ)", cd.name, sh.k, sh.n, sh.rot_out,
                       fitq_nax_p6v_route_name(rt), bad_y ? "NO" : "0-bit", bad_fuse ? "NO" : "0-bit", bad_cpu);
            }
        }
    }
}

// =====================================================================================================================
// bigm: the prefill routes at the exact Qwen4 shapes and M = 2048 / ragged 1031 (exercises L2 swizzle levels 2..3,
// interior + edge tiles of every BM), vs the STRICT GEMV chain; the HcWrite writer also checks X == CPU formula.
// =====================================================================================================================
void test_bigm() {
    std::printf("\n-- big M: prefill routes at Qwen4 shapes, M in {1031, 2048}, vs STRICT GEMV chain (gate rel_l2 <= "
                "%.0e) + fused HcWrite == CPU formula\n", kRelGate);
    struct S {
        uint32_t k, n;
        bool     hc;
    };
    const S shapes[] = {{2048, 8192, false}, {4096, 2048, true}};
    constexpr uint32_t MM = 2048, KM = 4096, NM = 8192, HC = 4;
    LinCtx c;
    c.x = make_buf(uint64_t(MM) * KM * 2);
    fill_x(c.x, size_t(MM) * KM, 0xB16Bull);
    c.y = make_buf(uint64_t(MM) * NM * 2);
    c.ws = make_buf(fitq_nax_p6v_workspace_bytes(MM, KM, NM, 8));
    Buf ref = make_buf(uint64_t(MM) * NM * 4), x0 = make_buf(uint64_t(MM) * HC * 2048 * 2),
        x1 = make_buf(uint64_t(MM) * HC * 2048 * 2), inj = make_buf(MM * HC * 2);
    for (uint32_t i = 0; i < MM * HC * 2048; ++i) x0.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x99ull + i) % 2001) - 1000) / 250.0f);
    for (uint32_t i = 0; i < MM * HC; ++i) inj.as<uint16_t>()[i] = f2bf(0.25f + float(splitmix(0x98ull + i) % 1000) / 500.0f);
    const FitqNaxP6vRoute routes[] = {FitqNaxP6vRoute::Stg64, FitqNaxP6vRoute::Dev64, FitqNaxP6vRoute::Stg16,
                                   FitqNaxP6vRoute::Dev16};
    for (int ci : {7, 6, 5}) {  // plain8, t6, t5 (the Qwen4 FITQ dense codes)
        const CodeDesc& cd = kCodes[ci];
        for (const S& sh : shapes) {
            const FitqWeight w = weight_view(cd, 0, sh.n, sh.k, 128);
            RUN_OK("bigm strict ref", {
                FitqNaxP6vLinearArgs a = lin_args(w, c, MM, 2048, true, FitqNaxP6vRoute::Gemv);
                a.y = ref.view();
                return PK().linear(s, a);
            });
            for (FitqNaxP6vRoute rt : routes) {
                for (uint32_t M : {1031u, 2048u}) {
                    std::memset(c.y.as<uint8_t>(), 0xFF, size_t(M) * sh.n * 2);
                    const size_t xbytes = size_t(MM) * HC * sh.n * 2;
                    if (sh.hc) std::memcpy(x1.as<uint8_t>(), x0.as<uint8_t>(), xbytes);
                    RUN_OK("bigm route", {
                        FitqNaxP6vLinearArgs a = lin_args(w, c, M, 2048, false, rt);
                        if (sh.hc) {
                            a.hc.x = x1.view();
                            a.hc.inj = inj.view();
                            a.hc.hc_count = HC;
                            a.hc.hc_row_stride = HC * sh.n;
                            a.hc.inj_stride = HC;
                        }
                        return PK().linear(s, a);
                    });
                    Cmp cmp;
                    for (size_t i = 0; i < size_t(M) * sh.n; ++i)
                        cmp.add(double(bf2f(c.y.as<uint16_t>()[i])), double(ref.as<float>()[i]));
                    size_t bad_hc = 0;
                    if (sh.hc) {
                        for (uint32_t m = 0; m < MM; ++m)
                            for (uint32_t st = 0; st < HC; ++st)
                                for (uint32_t n = 0; n < sh.n; ++n) {
                                    const size_t xi = size_t(m) * HC * sh.n + st * sh.n + n;
                                    uint16_t want = x0.as<uint16_t>()[xi];
                                    if (m < M) {
                                        const float yv = bf2f(c.y.as<uint16_t>()[size_t(m) * sh.n + n]);
                                        want = f2bf(bf2f(want) + rA(yv * bf2f(inj.as<uint16_t>()[m * HC + st])));
                                    }
                                    bad_hc += x1.as<uint16_t>()[xi] != want;
                                }
                    }
                    report(cmp.ok(kRelGate) && bad_hc == 0,
                           "%-6s [%4u->%4u] %-6s M=%-4u BF16: rel_l2 %.2e max_err %.2e nonfinite %zu%s%s", cd.name,
                           sh.k, sh.n, fitq_nax_p6v_route_name(rt), M, cmp.rel(), cmp.max_err, cmp.nonfinite,
                           sh.hc ? "; fused HcWrite X == CPU formula: " : "",
                           sh.hc ? (bad_hc == 0 ? "0-bit" : "MISMATCH") : "");
                }
            }
        }
    }
}

// =====================================================================================================================
// tune (DYNAMO_P6V_TUNE=1): device-direct tile x L2 swizzle sweep at M = 2048 (full chain, paired ABBA)
// =====================================================================================================================
void test_tune() {
    const char* te = std::getenv("DYNAMO_P6V_TUNE");
    if (te == nullptr || std::string(te) != "1") {
        std::printf("\n-- tune skipped (DYNAMO_P6V_TUNE=1 enables the tile x swizzle sweep)\n");
        return;
    }
    std::printf("\n-- tune: dev64 x swizzle {auto, 0, 1, 2, 3, 4}, M = 2048, full chain GPU us (median of 6, ABBA)\n");
    struct S {
        uint32_t k, n;
    };
    const S shapes[] = {{2048, 8192}, {2048, 4096}, {4096, 2048}};
    constexpr uint32_t M = 2048;
    LinCtx c;
    c.x = make_buf(uint64_t(M) * 4096 * 2);
    fill_x(c.x, size_t(M) * 4096, 0x7E0ull);
    c.y = make_buf(uint64_t(M) * 8192 * 2);
    c.ws = make_buf(fitq_nax_p6v_workspace_bytes(M, 4096, 8192, 8));
    for (int ci : {7, 6}) {
        const CodeDesc& cd = kCodes[ci];
        for (const S& sh : shapes) {
            const FitqWeight w = weight_view(cd, 0, sh.n, sh.k, 128);
            struct V {
                FitqNaxP6vRoute rt;
                uint32_t     swz;
            };
            std::vector<V> vs;
            for (uint32_t z : {0xFFFFFFFFu, 0u, 1u, 2u, 3u, 4u}) vs.push_back({FitqNaxP6vRoute::Dev64, z});
            std::vector<std::vector<double>> t(vs.size());
            for (int round = 0; round < 7; ++round) {
                for (size_t q = 0; q < vs.size(); ++q) {
                    const size_t v = (round & 1) ? vs.size() - 1 - q : q;
                    FitqNaxP6vLinearArgs a = lin_args(w, c, M, 2048, false, vs[v].rt);
                    a.swz = vs[v].swz;
                    RUN_OK("tune", {
                        for (uint32_t i = 0; i < 4; ++i) {
                            const Status e = PK().linear(s, a);
                            if (!e.ok()) return e;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    if (round > 0) t[v].push_back(g_gpu->stream->last_gpu_duration_us() / 4);
                }
            }
            std::printf("[tune p6v] %-6s [%4u<-%4u] M=%u", cd.name, sh.n, sh.k, M);
            for (size_t v = 0; v < vs.size(); ++v) {
                std::sort(t[v].begin(), t[v].end());
                const double med = 0.5 * (t[v][2] + t[v][3]);
                if (vs[v].swz == 0xFFFFFFFFu) {
                    std::printf("  %s:auto %.1f", fitq_nax_p6v_route_name(vs[v].rt), med);
                } else {
                    std::printf(" z%u %.1f", vs[v].swz, med);
                }
            }
            std::printf("\n");
        }
    }
    report(true, "tune sweep completed (informational)");
}

// =====================================================================================================================
// argmax: plain8 lm_head greedy argmax (fused BM = 16 NAX vs FP32 logits / STRICT)
// =====================================================================================================================
uint32_t cpu_argmax(const float* v, uint32_t n) {
    uint32_t bi = 0;
    for (uint32_t i = 1; i < n; ++i)
        if (v[i] > v[bi]) bi = i;  // strict > keeps the lowest index on ties
    return bi;
}

void test_argmax() {
    std::printf("\n-- lm_head argmax: plain8 [248320 <- 2048] fused BM=16 NAX argmax (lowest id on ties)\n");
    constexpr uint32_t K = 2048, N = kLmN, MM = 16;
    const CodeDesc& cd = kCodes[7];
    const FitqWeight w = weight_view(cd, 0, N, K, 1);
    LinCtx c;
    c.x = make_buf(uint64_t(MM) * K * 2);
    fill_x(c.x, size_t(MM) * K, 0xA4Aull);
    c.y = make_buf(uint64_t(MM) * N * 4);
    c.ws = make_buf(std::max(fitq_nax_p6v_workspace_bytes(MM, K, N, 0), fitq_nax_p6v_argmax_workspace_bytes(MM, K, N)));
    Buf strict = make_buf(uint64_t(MM) * N * 4), ids_n = make_buf(MM * 4), val_n = make_buf(MM * 4),
        ids_s = make_buf(MM * 4), val_s = make_buf(MM * 4);
    auto am = [&](uint32_t rows, FitqNaxP6vRoute rt, const Buf& ids, const Buf& vals) {
        FitqNaxP6vArgmaxArgs a;
        a.w = w;
        a.x = c.x.view();
        a.sign_in = fx().signs.view();
        a.out_id = ids.view();
        a.out_val = vals.view();
        a.workspace = c.ws.view();
        a.rows = rows;
        a.x_stride = K;
        a.rot_in = 2048;
        a.route = rt;
        return a;
    };
    for (uint32_t R : {1u, 4u, 6u, 9u, 16u}) {
        RUN_OK("argmax nax", { return PK().lm_head_argmax(s, am(R, FitqNaxP6vRoute::Dev16, ids_n, val_n)); });
        RUN_OK("argmax strict", { return PK().lm_head_argmax(s, am(R, FitqNaxP6vRoute::Gemv, ids_s, val_s)); });
        RUN_OK("logits dev16", { return PK().linear(s, lin_args(w, c, R, 2048, true, FitqNaxP6vRoute::Dev16)); });
        RUN_OK("logits strict", {
            FitqNaxP6vLinearArgs a = lin_args(w, c, R, 2048, true, FitqNaxP6vRoute::Gemv);
            a.y = strict.view();
            return PK().linear(s, a);
        });
        size_t same_tile = 0, same_strict = 0, near_tie = 0, strict_ok = 0;
        double worst_gap = 0;
        for (uint32_t r = 0; r < R; ++r) {
            const float* lg = c.y.as<float>() + size_t(r) * N;
            const float* ls = strict.as<float>() + size_t(r) * N;
            const uint32_t idn = ids_n.as<uint32_t>()[r], ids = ids_s.as<uint32_t>()[r];
            same_tile += idn == cpu_argmax(lg, N) && val_n.as<float>()[r] == lg[idn];
            strict_ok += ids == cpu_argmax(ls, N) && val_s.as<float>()[r] == ls[ids];
            if (idn == ids) {
                ++same_strict;
            } else if (idn < N) {
                const double gap = double(ls[ids]) - double(ls[idn]);
                worst_gap = std::max(worst_gap, gap);
                near_tie += gap <= 5e-3 * std::fabs(double(ls[ids]));  // within the NAX tolerance of the strict max
            }
        }
        report(same_tile == R && strict_ok == R && same_strict + near_tie == R,
               "R=%-2u fused NAX argmax == argmax(own FP32 logits) %zu/%u; strict argmax == CPU argmax(strict logits) "
               "%zu/%u; NAX == strict %zu/%u (+%zu near-ties, worst strict gap %.3e)", R, same_tile, R, strict_ok, R,
               same_strict, R, near_tie, worst_gap);
    }
    // Exact ties: rows 1001, 1005 (same 64-col tile) and 3000 (another tile) identical (+1 everywhere) and maximal,
    // every other row zero weight (u8 = 128). x = const => x' = Ĥ(x) = c * sqrt(K) * e0 > 0 => the three tie at the max.
    {
        constexpr uint32_t NT = 4096;
        Buf wt = make_buf(uint64_t(NT) * K), xs = make_buf(uint64_t(MM) * K * 2), srow = make_buf(NT * 2);
        std::memset(wt.as<uint8_t>(), 128, size_t(NT) * K);
        for (uint32_t r : {1001u, 1005u, 3000u}) std::memset(wt.as<uint8_t>() + size_t(r) * K, 129, K);
        for (uint32_t i = 0; i < NT; ++i) srow.as<uint16_t>()[i] = 0x3C00;  // 1.0
        for (uint32_t i = 0; i < MM * K; ++i) xs.as<uint16_t>()[i] = f2bf(0.5f);
        FitqWeight wt_w;
        wt_w.code = FitqCode::Plain8;
        wt_w.streams = wt.view();
        wt_w.s_row = srow.view();
        wt_w.n = NT;
        wt_w.k = K;
        wt_w.rot_out = 1;
        wt_w.unit = 1.0f;
        bool ok = true;
        for (FitqNaxP6vRoute rt : {FitqNaxP6vRoute::Dev16, FitqNaxP6vRoute::Gemv}) {
            FitqNaxP6vArgmaxArgs a = am(9, rt, ids_n, val_n);
            a.w = wt_w;
            a.x = xs.view();
            a.sign_in = BufferView{};
            RUN_OK("argmax tie", { return PK().lm_head_argmax(s, a); });
            for (uint32_t r = 0; r < 9; ++r) ok = ok && ids_n.as<uint32_t>()[r] == 1001u;
            report(ok, "%-5s exact ties (rows 1001 / 1005 same tile, 3000 cross-tile): every row -> id %u (want 1001)",
                   fitq_nax_p6v_route_name(rt), ids_n.as<uint32_t>()[0]);
        }
    }
}

// =====================================================================================================================
// bench: full-dispatch-chain paired ABBA matrix -> kFitqNaxP6vPlan
// =====================================================================================================================
struct BenchShape {
    uint32_t n, k;
    bool     hc;
    const char* tag;
    uint32_t count;  // Qwen4 FITQ dense projections of this shape (2K prefill estimate)
};

void test_bench() {
    const char* be = std::getenv("DYNAMO_P6V_BENCH");
    const bool under_ctest = std::getenv("DYNAMO_METALLIB_DIR") != nullptr;
    if ((be != nullptr && std::string(be) == "0") || (under_ctest && !(be != nullptr && std::string(be) == "1"))) {
        std::printf("\n-- bench skipped (ctest / DYNAMO_P6V_BENCH=0)\n");
        return;
    }
    std::printf("\n-- bench: full-dispatch-chain paired ABBA (within process, 7 rounds, round 0 dropped, alternating "
                "order), GPU us per chain (median)\n");
    std::printf("   chain = rotation + barrier [+ decode-once] + GEMM [+ HcWrite] + barrier; rot_out 128, rot_in 2048, "
                "BF16 out; A8 %s\n", g_a8_eligible ? "eligible" : "EXCLUDED (precision gate)");
    const BenchShape shapes[] = {{8192, 2048, false, "qkv/q", 40}, {4096, 2048, false, "z", 30},
                                 {2048, 4096, true, "out/o+hc", 40}};
    const int code_idx[5] = {7, 6, 5, 4, 2};  // plain8, t6, t5, t4, t3 (plan code classes 0..4)
    const uint32_t Ms[kFitqNaxP6vRowClasses] = {4, 6, 8, 12, 16, 128, 1024, 2048};
    constexpr uint32_t MAXM = 2048, MAXK = 4096, MAXN = 8192, HC = 4;
    LinCtx c;
    c.x = make_buf(uint64_t(MAXM) * MAXK * 2);
    fill_x(c.x, size_t(MAXM) * MAXK, 0xBE0ull);
    c.y = make_buf(uint64_t(MAXM) * MAXN * 2);
    c.ws = make_buf(fitq_nax_p6v_workspace_bytes(MAXM, MAXK, MAXN, 8));
    Buf hx = make_buf(uint64_t(MAXM) * HC * 2048 * 2), inj = make_buf(uint64_t(MAXM) * HC * 2);
    for (uint32_t i = 0; i < MAXM * HC; ++i) inj.as<uint16_t>()[i] = f2bf(0.5f);
    FitqNaxP6vPlanTable plan{};
    for (auto& cc : plan)
        for (auto& ss : cc) ss.fill(uint8_t(FitqNaxP6vRoute::Gemv));
    double est_base = 0, est_plan = 0, est_a8 = 0;  // 2K dense prefill estimate (ms); est_a8: plan + A8 (info)
    const double frac[5] = {70.0 / 110.0, 34.0 / 110.0, 6.0 / 110.0, 0.0, 0.0};
    for (int cc = 0; cc < 5; ++cc) {
        const CodeDesc& cd = kCodes[code_idx[cc]];
        const bool plain = cd.code == FitqCode::Plain8;
        for (uint32_t si = 0; si < 3; ++si) {
            const BenchShape& sh = shapes[si];
            const FitqWeight w = weight_view(cd, 0, sh.n, sh.k, 128);
            for (uint32_t ri = 0; ri < kFitqNaxP6vRowClasses; ++ri) {
                const uint32_t M = Ms[ri];
                std::vector<FitqNaxP6vRoute> vs;
                vs.push_back(FitqNaxP6vRoute::Base);
                if (M <= 16) {
                    if (M > kMaxTokensPerStep) vs.push_back(FitqNaxP6vRoute::Gemv);
                    vs.push_back(FitqNaxP6vRoute::Stg16);
                    if (plain) vs.push_back(FitqNaxP6vRoute::Dev16);
                } else {
                    vs.push_back(FitqNaxP6vRoute::Stg64);
                    vs.push_back(FitqNaxP6vRoute::Dev64);
                    if (M <= 128) {
                        vs.push_back(FitqNaxP6vRoute::Stg16);
                        vs.push_back(FitqNaxP6vRoute::Dev16);
                    }
                    vs.push_back(FitqNaxP6vRoute::A8);  // always measured; pickable only when it met the accuracy gate
                }
                const double flops = 2.0 * M * sh.n * sh.k;
                const uint32_t reps = uint32_t(std::clamp(4e9 / flops, 4.0, 48.0));
                std::vector<std::vector<double>> t(vs.size());
                for (int round = 0; round < 7; ++round) {
                    for (size_t q = 0; q < vs.size(); ++q) {
                        const size_t v = (round & 1) ? vs.size() - 1 - q : q;
                        FitqNaxP6vLinearArgs a = lin_args(w, c, M, 2048, false, vs[v]);
                        if (sh.hc) {
                            a.hc.x = hx.view();
                            a.hc.inj = inj.view();
                            a.hc.hc_count = HC;
                            a.hc.hc_row_stride = HC * sh.n;
                            a.hc.inj_stride = HC;
                        }
                        const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                            for (uint32_t i = 0; i < reps; ++i) {
                                const Status e = PK().linear(s, a);
                                if (!e.ok()) return e;
                                s.stage_barrier(StageBarrier::DispatchToDispatch);
                            }
                            return Status::Ok();
                        });
                        if (!st.ok()) {
                            report(false, "bench %s %s M=%u %s: %s", cd.name, sh.tag, M, fitq_nax_p6v_route_name(vs[v]),
                                   st.message.c_str());
                            return;
                        }
                        if (round > 0) t[v].push_back(g_gpu->stream->last_gpu_duration_us() / reps);
                    }
                }
                std::vector<double> med(vs.size());
                for (size_t v = 0; v < vs.size(); ++v) {
                    std::sort(t[v].begin(), t[v].end());
                    med[v] = 0.5 * (t[v][t[v].size() / 2 - 1] + t[v][t[v].size() / 2]);
                }
                // Reference = Gemv for M <= 8 (Base == Gemv there), Base above. A P6V route wins the cell only when
                // it is >= 3% faster than the reference (M <= 8: keeps the rows-exact GEMV on near-ties).
                size_t best = 0;
                double a8_t = 0;
                for (size_t v = 1; v < vs.size(); ++v) {
                    if (vs[v] == FitqNaxP6vRoute::A8) {
                        a8_t = med[v];
                        if (!g_a8_eligible) continue;  // informational column (precision gate)
                    }
                    if (med[v] < med[best]) best = v;
                }
                FitqNaxP6vRoute pick = vs[best];
                const double ref = med[0];
                if (!(med[best] * 1.03 <= ref)) pick = M <= kMaxTokensPerStep ? FitqNaxP6vRoute::Gemv : FitqNaxP6vRoute::Base;
                if (M > kMaxTokensPerStep && M <= 16 && pick == FitqNaxP6vRoute::Base) {
                    // R = 9..16 Base is the BM=64 NAX chain; keep it only if it beats the rows-exact GEMV.
                    for (size_t v = 0; v < vs.size(); ++v)
                        if (vs[v] == FitqNaxP6vRoute::Gemv && med[v] <= ref) pick = FitqNaxP6vRoute::Gemv;
                }
                plan[cc][si][ri] = uint8_t(pick);
                double tp = 0;
                for (size_t v = 0; v < vs.size(); ++v)
                    if (vs[v] == pick) tp = med[v];
                if (pick == FitqNaxP6vRoute::Gemv && tp == 0) tp = ref;
                std::printf("[bench p6v] %-6s %-8s [%4u<-%4u] M=%-4u", cd.name, sh.tag, sh.n, sh.k, M);
                for (size_t v = 0; v < vs.size(); ++v)
                    std::printf("  %s%s %9.1f", fitq_nax_p6v_route_name(vs[v]),
                                (vs[v] == FitqNaxP6vRoute::A8 && !g_a8_eligible) ? "(info)" : "", med[v]);
                std::printf("  => %s (%.3fx vs base)\n", fitq_nax_p6v_route_name(pick), ref / tp);
                if (M == 2048 && cc < 3) {
                    est_base += sh.count * frac[cc] * ref * 1e-3;
                    est_plan += sh.count * frac[cc] * tp * 1e-3;
                    est_a8 += sh.count * frac[cc] * std::min(tp, a8_t > 0 ? a8_t : tp) * 1e-3;
                }
            }
        }
    }
    // lm_head (plain8 [248320 <- 2048], rot_out 1): FP32 logits (Gemv vs Dev16) and the greedy argmax chain.
    {
        const CodeDesc& cd = kCodes[7];
        const FitqWeight w = weight_view(cd, 0, kLmN, 2048, 1);
        LinCtx lc;
        lc.x = c.x;
        lc.y = make_buf(uint64_t(16) * kLmN * 4);
        lc.ws = make_buf(std::max(fitq_nax_p6v_workspace_bytes(16, 2048, kLmN, 0),
                                  fitq_nax_p6v_argmax_workspace_bytes(16, 2048, kLmN)));
        Buf ids = make_buf(64), vals = make_buf(64);
        std::array<uint8_t, kFitqNaxP6vRowClasses> lm{};
        lm.fill(uint8_t(FitqNaxP6vRoute::Gemv));
        for (uint32_t ri = 0; ri < 5; ++ri) {
            const uint32_t M = Ms[ri];
            // variants: 0 Gemv logits, 1 Dev16 logits, 2 Gemv argmax chain, 3 Dev16 argmax chain
            std::vector<double> t[4];
            for (int round = 0; round < 7; ++round) {
                for (int q = 0; q < 4; ++q) {
                    const int v = (round & 1) ? 3 - q : q;
                    const FitqNaxP6vRoute rt = (v & 1) ? FitqNaxP6vRoute::Dev16 : FitqNaxP6vRoute::Gemv;
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        for (uint32_t i = 0; i < 4; ++i) {
                            Status e;
                            if (v < 2) {
                                e = PK().linear(s, lin_args(w, lc, M, 2048, true, rt));
                            } else {
                                FitqNaxP6vArgmaxArgs a;
                                a.w = w;
                                a.x = lc.x.view();
                                a.sign_in = fx().signs.view();
                                a.out_id = ids.view();
                                a.out_val = vals.view();
                                a.workspace = lc.ws.view();
                                a.rows = M;
                                a.x_stride = 2048;
                                a.rot_in = 2048;
                                a.route = rt;
                                e = PK().lm_head_argmax(s, a);
                            }
                            if (!e.ok()) return e;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    if (!st.ok()) {
                        report(false, "bench lm_head M=%u: %s", M, st.message.c_str());
                        return;
                    }
                    if (round > 0) t[v].push_back(g_gpu->stream->last_gpu_duration_us() / 4);
                }
            }
            double med[4];
            for (int v = 0; v < 4; ++v) {
                std::sort(t[v].begin(), t[v].end());
                med[v] = 0.5 * (t[v][t[v].size() / 2 - 1] + t[v][t[v].size() / 2]);
            }
            plan[0][3][ri] = uint8_t(med[1] * 1.03 <= med[0] ? FitqNaxP6vRoute::Dev16 : FitqNaxP6vRoute::Gemv);
            lm[ri] = uint8_t(med[3] * 1.03 <= med[2] ? FitqNaxP6vRoute::Dev16 : FitqNaxP6vRoute::Gemv);
            std::printf("[bench p6v] plain8 lm_head  [%6u<-2048] M=%-4u logits: gemv %9.1f  dev16 %9.1f (%.3fx)  "
                        "argmax: gemv %9.1f  dev16 %9.1f (%.3fx) => logits %s, argmax %s\n", kLmN, M, med[0], med[1],
                        med[0] / med[1], med[2], med[3], med[2] / med[3],
                        fitq_nax_p6v_route_name(FitqNaxP6vRoute(plan[0][3][ri])), fitq_nax_p6v_route_name(FitqNaxP6vRoute(lm[ri])));
        }
        for (uint32_t ri = 5; ri < kFitqNaxP6vRowClasses; ++ri) plan[0][3][ri] = uint8_t(FitqNaxP6vRoute::Base);
        for (int cc = 1; cc < 5; ++cc) {  // packed vocab cells are unmeasured: conservative Gemv (R <= 16) / Base
            for (uint32_t ri = 0; ri < kFitqNaxP6vRowClasses; ++ri) {
                plan[cc][3][ri] = uint8_t(ri < 5 ? FitqNaxP6vRoute::Gemv : FitqNaxP6vRoute::Base);
            }
        }
        std::printf("[bench p6v] kFitqNaxP6vLmPlan = {");
        for (uint32_t ri = 0; ri < kFitqNaxP6vRowClasses; ++ri) {
            std::printf("%u%s", unsigned(lm[ri]), ri + 1 < kFitqNaxP6vRowClasses ? ", " : "}\n");
        }
    }
    std::printf("[bench p6v] 2K FITQ dense prefill estimate (110 projections: 40 [8192<-2048] + 30 [4096<-2048] + 40 "
                "[2048<-4096]+hc; code mix plain8 70 / t6 34 / t5 6): base %.1f ms -> plan %.1f ms (%.2fx); "
                "plan + A8 where faster (A8 %s) %.1f ms\n", est_base, est_plan, est_base / std::max(est_plan, 1e-9),
                g_a8_eligible ? "eligible" : "INFO ONLY, misses the 5e-3 gate", est_a8);
    std::printf("[bench p6v] measured kFitqNaxP6vPlan (routes: 0 base, 1 gemv, 2 stg64, 3 stg16, 4 dev64, 5 dev16, 6 a8):\n");
    const char* cn[5] = {"plain8", "t6", "t5", "t4 (+ t3p5)", "t3 (+ t2, t2p5)"};
    const char* sn[4] = {"[8192 <- 2048]", "[4096 <- 2048]", "[2048 <- 4096] (HcWrite)", "[248320 <- 2048] (FP32 logits)"};
    for (int cc = 0; cc < 5; ++cc)
        for (int si = 0; si < 4; ++si) {
            std::printf("[bench p6v]   %s{", si == 0 ? "{{" : " ");
            for (uint32_t ri = 0; ri < kFitqNaxP6vRowClasses; ++ri)
                std::printf("%u%s", unsigned(plan[cc][si][ri]), ri + 1 < kFitqNaxP6vRowClasses ? ", " : "}");
            std::printf("%s  // %s %s\n", si == 3 ? "}}," : ",", cn[cc], sn[si]);
        }
    size_t diff = 0;
    for (int cc = 0; cc < 5; ++cc)
        for (int si = 0; si < 4; ++si)
            for (uint32_t ri = 0; ri < kFitqNaxP6vRowClasses; ++ri) diff += plan[cc][si][ri] != kFitqNaxP6vPlan[cc][si][ri];
    std::printf("[bench p6v] cells differing from the compiled kFitqNaxP6vPlan: %zu / %u\n", diff,
                5u * 4u * kFitqNaxP6vRowClasses);
}

// Compile-time plan consistency (runs always).
void test_plan() {
    std::printf("\n-- plan: kFitqNaxP6vPlan routing invariants\n");
    bool ok = true;
    for (FitqCode c : {FitqCode::T2, FitqCode::T2p5, FitqCode::T3, FitqCode::T3p5, FitqCode::T4, FitqCode::T5,
                       FitqCode::T6, FitqCode::Plain8})
        for (uint32_t r = 1; r <= 3; ++r) ok = ok && fitq_nax_p6v_plan_route(c, r, 8192, 2048) == FitqNaxP6vRoute::Gemv;
    report(ok, "rows 1..3 always take the STRICT GEMV chain");
    FitqNaxP6vLinearArgs a;
    a.w.code = FitqCode::T6;
    a.w.n = 2048;
    a.w.k = 4096;
    a.w.rot_out = 128;
    a.rows = 2048;
    a.strict = true;
    report(PK().resolve_route(a) == FitqNaxP6vRoute::Gemv, "strict (rows-exact) => Gemv at any rows");
    a.strict = false;
    FitqNaxP6vOpts o = PK().opts(), off = o;
    off.enable = false;
    PK().set_opts(off);
    report(PK().resolve_route(a) == FitqNaxP6vRoute::Base, "DYNAMO_NO_P6V_FITQ_NAX => Base route");
    PK().set_opts(o);
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== dynamo Phase V FITQ dense NAX suite (tests/test_fitq_p6v_dense_nax) ===\n");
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
        if (st.ok()) st = gpu.pk.init(*gpu.dev, &gpu.fk);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        const FitqNaxP6vOpts o = gpu.pk.opts();
        std::printf("Device: %s | metallib: %s | p6v opts: enable=%d a8=%d hc_fuse=%d lm_argmax=%d (env)\n",
                    gpu.dev->caps().name.c_str(), path.c_str(), int(o.enable), int(o.a8), int(o.hc_fuse),
                    int(o.lm_argmax));
        struct T {
            const char* name;
            void (*fn)();
        };
        const T tests[] = {{"plan", test_plan},     {"decode", test_decode}, {"accuracy", test_accuracy},
                           {"hc", test_hc},         {"bigm", test_bigm},     {"argmax", test_argmax},
                           {"tune", test_tune},     {"bench", test_bench}};
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr && std::strcmp(only, t.name) != 0) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) report(false, "no test matched '%s'", only ? only : "");
        std::printf("\n=== P6V summary: %d checks, %d failures ===\n", g_checks, g_failures);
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

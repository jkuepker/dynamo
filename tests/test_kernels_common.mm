// tests/test_kernels_common.mm — G0 suite for the shared `kernels-common` module (src/kernels/, shaders/common/).
//
//   metallib   : resolve_metallib_path precedence (explicit file / dir / env) for both family libraries.
//   pipelines  : every `dyn_*` kernel of shaders/common is linked into BOTH inkling2.metallib and qwen4.metallib
//                (one representative per .metal TU builds a pipeline; every FitqKernel name is `dyn_`-prefixed).
//                The metal4.1-only 2-bit probes are SKIP (not FAIL) while dyn_nax_probe_i2.metal is unlisted in
//                DYNAMO_METAL_STD_41_SOURCES.
//   opts       : DYNAMO_NO_P6B_FITQ_NAX / DYNAMO_NO_P6B_FITQ_U8DIRECT / DYNAMO_P6_A8_PREFILL parsing.
//   nax_probe  : silicon one-hot probe (port of #105, spec §1.2 / P3b): A = e_{k_m} reads every packed B element
//                back through the NAX; exactly ONE decode candidate (element order x signedness) must match, and it
//                must be LSB-first two's complement (DynamoQMeta::pack_order == 0). Negative controls: MSB-first
//                order, offset-binary and sign-magnitude candidates are each shown to MISMATCH. Also int8 x int4b
//                -> int32 exact, bf x {i8,u8} exact, i8 x i8 exact.
//
// Usage: test_kernels_common [path/x.metallib]. Exit 0 pass, 1 failure, 77 no Metal 4 / NAX device.

#import <Foundation/Foundation.h>

#include "kernels/fitq_kernels.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace dynamo;

namespace {

int g_checks = 0, g_failures = 0, g_skips = 0;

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

uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint16_t bf_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}

struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> stream;
    FitqKernels                         fk;
};

struct Buf {
    MetalBuffer mb;
    template <typename T> T* as() const { return static_cast<T*>(mb.host_ptr); }
    BufferView view() const { return mb.view(); }
};

Buf make_buf(Gpu& g, uint64_t bytes) {
    Buf b;
    const Status st = g.dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(b.mb.size));
    return b;
}

template <typename F> Status run_frame(Gpu& g, F&& enc) {
    MetalCommandStream& s = *g.stream;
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

Status open_gpu(Gpu& g, const std::string& metallib) {
    Status st = MetalDevice::create(&g.dev);
    if (!st.ok()) return st;
    st = g.dev->load_metallib(metallib);
    if (!st.ok()) return st;
    st = MetalCommandStream::create(*g.dev, kMaxArgTableSlots, &g.stream);
    if (!st.ok()) return st;
    return g.fk.init(*g.dev);
}

// ---------------------------------------------------------------------------------------------------------------------
void test_metallib_resolution(std::string* qwen4_path, std::string* inkling_path) {
    std::printf("\n-- metallib resolution\n");
    EngineConfig cfg{};
    Status st = resolve_metallib_path(cfg, "qwen4.metallib", qwen4_path);
    report(st.ok(), "resolve qwen4.metallib -> %s", st.ok() ? qwen4_path->c_str() : st.message.c_str());
    st = resolve_metallib_path(cfg, "inkling2.metallib", inkling_path);
    report(st.ok(), "resolve inkling2.metallib -> %s", st.ok() ? inkling_path->c_str() : st.message.c_str());
    EngineConfig bad{};
    bad.metallib_path = "/nonexistent/dir/x.metallib";
    std::string out;
    st = resolve_metallib_path(bad, "qwen4.metallib", &out);
    report(!st.ok(), "explicit missing --metallib is a hard error");
    st = resolve_metallib_path(cfg, "", &out);
    report(!st.ok(), "empty metallib name rejected");
}

// ---------------------------------------------------------------------------------------------------------------------
void test_opts() {
    std::printf("\n-- FitqOpts env parsing (rollback / opt-in flags)\n");
    ::unsetenv("DYNAMO_NO_P6B_FITQ_NAX");
    ::unsetenv("DYNAMO_NO_P6B_FITQ_U8DIRECT");
    ::unsetenv("DYNAMO_P6_A8_PREFILL");
    FitqOpts o = fitq_opts_from_env();
    report(o.nax && o.u8direct && !o.a8_prefill, "defaults: nax on, u8direct on, a8 off");
    ::setenv("DYNAMO_NO_P6B_FITQ_NAX", "1", 1);
    ::setenv("DYNAMO_NO_P6B_FITQ_U8DIRECT", "1", 1);
    ::setenv("DYNAMO_P6_A8_PREFILL", "1", 1);
    o = fitq_opts_from_env();
    report(!o.nax && !o.u8direct && o.a8_prefill, "flags =1: nax off, u8direct off, a8 on");
    ::setenv("DYNAMO_NO_P6B_FITQ_NAX", "0", 1);
    o = fitq_opts_from_env();
    report(o.nax, "DYNAMO_NO_P6B_FITQ_NAX=0 keeps NAX on");
    ::unsetenv("DYNAMO_NO_P6B_FITQ_NAX");
    ::unsetenv("DYNAMO_NO_P6B_FITQ_U8DIRECT");
    ::unsetenv("DYNAMO_P6_A8_PREFILL");
}

// ---------------------------------------------------------------------------------------------------------------------
void test_pipelines(const char* family, const std::string& path) {
    std::printf("\n-- shared dyn_* kernels linked into %s\n", family);
    Gpu g;
    const Status st = open_gpu(g, path);
    if (!report(st.ok(), "%s: device + metallib + stream (%s)", family, st.ok() ? "ok" : st.message.c_str())) return;
    size_t bad_prefix = 0;
    for (size_t i = 0; i < kFitqKernelCount; ++i) {
        bad_prefix += std::strncmp(fitq_kernel_name(static_cast<FitqKernel>(i)), "dyn_", 4) != 0;
    }
    report(bad_prefix == 0, "%s: all %zu FitqKernel names carry the dyn_ prefix", family, kFitqKernelCount);
    // One representative per shaders/common TU (pipeline compile of every matmul2d kernel would dominate runtime).
    const FitqKernel reps[] = {FitqKernel::RotIn2048,       FitqKernel::RotOut128,        FitqKernel::GemvT6,
                               FitqKernel::GemvPlain8,      FitqKernel::GemvCombine,      FitqKernel::DecodeT3p5,
                               FitqKernel::MoeGateUpT5,     FitqKernel::MoeDownT6,        FitqKernel::MoeCombine,
                               FitqKernel::Int8RowGather,   FitqKernel::Int8RowPleGather, FitqKernel::RotInPrefill256,
                               FitqKernel::RotInPrefillA8_2048, FitqKernel::GemmNaxT6,    FitqKernel::GemmNaxPlain8U8Direct,
                               FitqKernel::GemmNaxA8T3,     FitqKernel::MoePrefillGateUpT6, FitqKernel::MoePrefillDownT4,
                               FitqKernel::MoePrefillCombine, FitqKernel::ProbeBfI4,      FitqKernel::ProbeI8I8};
    size_t ok = 0;
    for (FitqKernel k : reps) {
        MetalPipeline p;
        const Status ps = g.fk.pipeline(k, &p);
        ok += ps.ok();
        if (!ps.ok()) std::printf("    missing: %s (%s)\n", fitq_kernel_name(k), ps.message.c_str());
    }
    report(ok == sizeof(reps) / sizeof(reps[0]), "%s: %zu/%zu representative dyn_fitq_*/dyn_nax_probe_* pipelines built",
           family, ok, sizeof(reps) / sizeof(reps[0]));
    if (g.fk.has_kernel(FitqKernel::ProbeBfI2)) {
        report(g.fk.has_kernel(FitqKernel::ProbeBfU2) && g.fk.has_kernel(FitqKernel::ProbeI8I2),
               "%s: metal4.1 2-bit probes present", family);
    } else {
        skip("%s: dyn_nax_probe_i2.metal compiled at -std=metal4.0 (not in DYNAMO_METAL_STD_41_SOURCES) -> 2-bit probes absent",
             family);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// NAX silicon one-hot probe
// ---------------------------------------------------------------------------------------------------------------------
struct Cand {
    int order;  // 0: element k in the least-significant bits of its byte; 1: most-significant first
    int sgn;    // signed: 0 two's complement, 1 offset binary, 2 sign-magnitude
};

int64_t decode_cand(const uint8_t* row, uint32_t k, int bits, bool is_signed, Cand c) {
    const uint32_t per = 8u / uint32_t(bits);
    const unsigned byte = row[k / per];
    const int slot = int(k % per);
    const int shift = c.order == 0 ? slot * bits : 8 - bits - slot * bits;
    const int raw = int(byte >> shift) & ((1 << bits) - 1);
    if (!is_signed) return raw;
    const int half = 1 << (bits - 1);
    if (c.sgn == 0) return raw >= half ? raw - (1 << bits) : raw;
    if (c.sgn == 1) return raw - half;
    return (raw & half) ? -(raw & (half - 1)) : (raw & (half - 1));
}

void test_nax_probe(const std::string& path) {
    std::printf("\n-- NAX silicon one-hot probe (spec §1.2, P3b): pack_order == 0 (LSB-first two's complement)\n");
    Gpu g;
    Status st = open_gpu(g, path);
    if (!report(st.ok(), "device + metallib")) return;
    if (!g.dev->caps().supports_nax) {
        skip("device has no NAX");
        return;
    }
    constexpr uint32_t PM = 128, PN = 64, PK = 512;
    Buf A = make_buf(g, size_t(PM) * PK * 2), Ai = make_buf(g, size_t(PM) * PK), B = make_buf(g, size_t(PN) * PK),
        C = make_buf(g, size_t(PM) * PN * 4);
    std::vector<uint32_t> k0(PM);
    for (uint32_t m = 0; m < PM; ++m) {
        k0[m] = m < 64 ? m : PK - 64 + (m - 64);  // both ends of K (incl. byte-straddling packed offsets)
        A.as<uint16_t>()[size_t(m) * PK + k0[m]] = bf_bits(1.0f);
        Ai.as<int8_t>()[size_t(m) * PK + k0[m]] = 1;
    }
    struct Fam {
        FitqProbeFamily fam;
        const char*     name;
        int             bits;
        bool            is_signed;
        bool            int_a;
    };
    const Fam fams[] = {{FitqProbeFamily::BfI4, "bf x int4b", 4, true, false},
                        {FitqProbeFamily::BfU4, "bf x uint4b", 4, false, false},
                        {FitqProbeFamily::I8I4, "i8 x int4b", 4, true, true},
                        {FitqProbeFamily::BfI8, "bf x int8", 8, true, false},
                        {FitqProbeFamily::BfU8, "bf x uint8", 8, false, false},
                        {FitqProbeFamily::I8I8, "i8 x int8", 8, true, true},
                        {FitqProbeFamily::BfI2, "bf x int2b", 2, true, false},
                        {FitqProbeFamily::BfU2, "bf x uint2b", 2, false, false},
                        {FitqProbeFamily::I8I2, "i8 x int2b", 2, true, true}};
    for (const Fam& f : fams) {
        const FitqKernel kk = static_cast<FitqKernel>(uint32_t(FitqKernel::ProbeBfI8) + uint32_t(f.fam));
        if (!g.fk.has_kernel(kk)) {
            skip("%-12s probe kernel absent (metal4.1-only 2-bit family)", f.name);
            continue;
        }
        const size_t bbytes = size_t(PN) * PK * size_t(f.bits) / 8;
        uint8_t* bb = B.as<uint8_t>();
        for (size_t i = 0; i < bbytes; ++i) bb[i] = uint8_t(splitmix(0x5EED00ull + uint64_t(f.fam) * 977 + i) >> 17);
        // Deterministic edge bytes: 0x0D -> int4 (-3, 0); 0x70 -> (0, 7); 0xDF -> int2 (-1, -1, 1, -1); 0x80 (k=4..7).
        bb[0] = f.bits == 2 ? 0xDF : 0x0D;
        bb[1] = f.bits == 2 ? 0x80 : 0x70;
        std::memset(C.as<uint8_t>(), 0xFF, size_t(C.mb.size));
        st = run_frame(g, [&](MetalCommandStream& s) {
            return g.fk.nax_probe(s, f.fam, f.int_a ? Ai.view() : A.view(), B.view(), C.view(), PM, PN, PK);
        });
        if (!report(st.ok(), "%-12s dispatch", f.name)) continue;
        auto got = [&](uint32_t m, uint32_t n) -> double {
            return f.int_a ? double(C.as<int32_t>()[size_t(m) * PN + n]) : double(C.as<float>()[size_t(m) * PN + n]);
        };
        std::vector<Cand> cands;
        for (int ord = 0; ord < (f.bits < 8 ? 2 : 1); ++ord) {
            for (int sg = 0; sg < (f.is_signed && f.bits < 8 ? 3 : 1); ++sg) cands.push_back({ord, sg});
        }
        std::vector<size_t> mism(cands.size(), 0);
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            for (uint32_t m = 0; m < PM; ++m) {
                for (uint32_t n = 0; n < PN; ++n) {
                    const uint8_t* row = bb + size_t(n) * PK * size_t(f.bits) / 8;
                    const int64_t want = f.bits == 8 ? (f.is_signed ? int64_t(int8_t(row[k0[m]])) : int64_t(row[k0[m]]))
                                                     : decode_cand(row, k0[m], f.bits, f.is_signed, cands[ci]);
                    mism[ci] += got(m, n) != double(want);
                }
            }
        }
        size_t matching = 0;
        for (size_t ci = 0; ci < cands.size(); ++ci) matching += mism[ci] == 0;
        report(matching == 1 && mism[0] == 0, "%-12s one-hot decode: %zu/%zu candidates match; LSB-first two's complement "
               "matches all %u elements", f.name, matching, cands.size(), PM * PN);
        if (f.bits < 8) {
            for (size_t ci = 1; ci < cands.size(); ++ci) {
                static const char* sgs[] = {"two's complement", "offset-binary", "sign-magnitude"};
                report(mism[ci] > 0, "%-12s negative control (%s, %s) detected: %zu/%u elements mismatch", f.name,
                       cands[ci].order == 0 ? "LSB-first" : "MSB-first (swapped lo/hi)", sgs[cands[ci].sgn], mism[ci],
                       PM * PN);
            }
        } else if (f.is_signed) {
            // 8-bit signedness negative control: reading int8 as offset-binary must be detected.
            size_t off = 0;
            for (uint32_t m = 0; m < PM; ++m)
                for (uint32_t n = 0; n < PN; ++n) off += got(m, n) != double(int(B.as<uint8_t>()[size_t(n) * PK + k0[m]]) - 128);
            report(off > 0, "%-12s negative control (offset-binary) detected: %zu mismatches", f.name, off);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("=== dynamo kernels-common G0 suite (tests/test_kernels_common) ===\n");
        {
            std::unique_ptr<MetalDevice> probe;
            const Status st = MetalDevice::create(&probe);
            if (!st.ok()) {
                std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
                return 77;
            }
            std::printf("Device: %s (NAX %s)\n", probe->caps().name.c_str(), probe->caps().supports_nax ? "yes" : "no");
        }
        std::string qwen4_lib, inkling_lib;
        test_metallib_resolution(&qwen4_lib, &inkling_lib);
        for (int i = 1; i < argc; ++i) {
            const size_t n = std::strlen(argv[i]);
            if (n > 9 && std::strcmp(argv[i] + n - 9, ".metallib") == 0) qwen4_lib = argv[i];
        }
        test_opts();
        if (!qwen4_lib.empty()) test_pipelines("qwen4.metallib", qwen4_lib);
        if (!inkling_lib.empty()) test_pipelines("inkling2.metallib", inkling_lib);
        if (!qwen4_lib.empty()) test_nax_probe(qwen4_lib);
        std::printf("\n=== kernels-common summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
        if (g_checks <= 1) {
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

// tools/bench/bench_nax_int_quant.mm — standalone P6a host: M5 Max NAX integer / sub-byte GEMM + Sylvester WHT
// micro-benchmark with an asymmetric CPU FP64 / INT64 oracle. NOT part of the CMake build.
//
//   usage: bench_nax_int_quant <nax_int_bench.metallib> [--quick] [--only <combo-tag>]
//
// GEMM contract: C[m,n] = sum_k A[m,k] * B[n,k]; A [M,K] row-major, B [N,K] row-major ("NT"), sub-byte B packed
// along K. The sub-byte bit-packing is NOT assumed: a one-hot probe GEMM (A = e_k) reads every packed value
// back through the NAX, and the unique decode candidate (nibble/crumb order x signed/offset/sign-magnitude)
// that matches is selected and used by the oracle for everything that follows.
//
// Build (see tools/bench header comment in the commit): metal -std=metal4.1 (int2b/uint2b need Metal 4.1) and
//   clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Werror ... -framework Metal -framework Foundation

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------------------ types ---
enum Dt { BF = 0, I8, U8, I4, U4, I2, U2 };
struct DtInfo {
    const char* name;
    int bits;
    bool sgn;
};
const DtInfo kDt[7] = {{"bf16", 16, true}, {"int8", 8, true},  {"uint8", 8, false}, {"int4b", 4, true},
                       {"uint4b", 4, false}, {"int2b", 2, true}, {"uint2b", 2, false}};

struct Combo {
    const char* tag;
    int a, b;
    bool int_out;
};
const Combo kCombos[] = {
    {"bf_bf", BF, BF, false}, {"bf_i8", BF, I8, false}, {"bf_u8", BF, U8, false}, {"bf_i4", BF, I4, false},
    {"bf_u4", BF, U4, false}, {"bf_i2", BF, I2, false}, {"bf_u2", BF, U2, false}, {"i8_i8", I8, I8, true},
    {"i8_i4", I8, I4, true},  {"i8_i2", I8, I2, true},
};

struct Variant {
    int bm, bn, nsg;
};
const Variant kVariants[] = {{16, 32, 1}, {16, 64, 2}, {16, 128, 4}, {32, 64, 2},
                             {64, 64, 4}, {128, 64, 8}, {64, 128, 4}, {128, 128, 8}};
constexpr int kNumVariants = int(sizeof(kVariants) / sizeof(kVariants[0]));

struct Cand {
    int order;  // 0: element k=0 in the least-significant bits of its byte, 1: in the most-significant bits
    int sgn;    // signed types: 0 two's complement, 1 offset binary (raw - 2^(b-1)), 2 sign-magnitude
};

struct NaxParams {
    uint32_t m, n, k, swz;
};
struct WhtParams {
    uint32_t rows, d, mode, pad;
};

// -------------------------------------------------------------------------------------------- data gen ---
inline uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline uint16_t bf_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);  // only called for values exactly representable in bf16
}
inline float bf_to_f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Asymmetric (non-symmetric, non-periodic) value sets: A in [-11/8, 25/8], B(bf16) in [-17/16, 23/16].
inline uint16_t gen_a_bf(uint64_t h) { return bf_bits(float(int(h % 37u) - 11) / 8.0f); }
inline uint16_t gen_b_bf(uint64_t h) { return bf_bits(float(int(h % 41u) - 17) / 16.0f); }

template <typename F>
void par_chunks(size_t n, size_t chunk, F&& f) {
    const size_t nc = (n + chunk - 1) / chunk;
    dispatch_apply(nc, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        const size_t lo = c * chunk;
        f(lo, std::min(n, lo + chunk));
    });
}
void fill_bf16(uint16_t* p, size_t n, uint64_t seed, bool is_a) {
    par_chunks(n, size_t(1) << 20, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            const uint64_t h = splitmix(seed ^ (uint64_t(i) * 0xD6E8FEB86659FD93ull)) >> 7;
            p[i] = is_a ? gen_a_bf(h) : gen_b_bf(h);
        }
    });
}
void fill_bytes(uint8_t* p, size_t n, uint64_t seed) {
    par_chunks(n, size_t(1) << 22, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            p[i] = uint8_t(splitmix(seed ^ (uint64_t(i >> 3) * 0xD6E8FEB86659FD93ull)) >> ((i & 7u) * 8u));
        }
    });
}

// ----------------------------------------------------------------------------------------------- oracle ---
struct Operand {
    int dt;
    Cand c;
    const uint8_t* base;
    size_t K;
};
inline int64_t decode_int(const Operand& o, size_t row, size_t k) {
    const size_t e = row * o.K + k;
    switch (o.dt) {
        case I8: return int8_t(o.base[e]);
        case U8: return o.base[e];
        default: break;
    }
    const int b = kDt[o.dt].bits;
    const size_t off = e * size_t(b);
    const unsigned byte = o.base[off >> 3];
    const int slot = int(off & 7u) / b;
    const int shift = o.c.order == 0 ? slot * b : 8 - b - slot * b;
    const int raw = int(byte >> shift) & ((1 << b) - 1);
    if (!kDt[o.dt].sgn) return raw;
    const int half = 1 << (b - 1);
    if (o.c.sgn == 0) return raw >= half ? raw - (1 << b) : raw;
    if (o.c.sgn == 1) return raw - half;
    return (raw & half) ? -(raw & (half - 1)) : (raw & (half - 1));
}
inline double decode_f(const Operand& o, size_t row, size_t k) {
    if (o.dt == BF) {
        uint16_t bits;
        std::memcpy(&bits, o.base + (row * o.K + k) * 2, 2);
        return double(bf_to_f(bits));
    }
    return double(decode_int(o, row, k));
}
struct Ref {
    double f = 0, sumabs = 0;
    int64_t i = 0;
};
// k_xor: negative-control perturbation of the B index (k ^ k_xor); 0 = the real oracle.
Ref oracle(const Operand& a, const Operand& b, bool int_out, size_t m, size_t n, size_t K, size_t k_xor, bool nn) {
    Ref r;
    for (size_t k = 0; k < K; ++k) {
        const size_t kb = k ^ k_xor;
        if (int_out) {
            r.i += decode_int(a, m, k) * (nn ? decode_int(b, kb, n) : decode_int(b, n, kb));
        } else {
            const double p = decode_f(a, m, k) * (nn ? decode_f(b, kb, n) : decode_f(b, n, kb));
            r.f += p;
            r.sumabs += std::fabs(p);
        }
    }
    return r;
}

// ----------------------------------------------------------------------------------------------- Metal ---
struct Ctx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> psos;
    id<MTLComputePipelineState> pso(const std::string& name) {
        auto it = psos.find(name);
        if (it != psos.end()) return it->second;
        id<MTLComputePipelineState> p = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (f) {
            NSError* err = nil;
            p = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!p) std::fprintf(stderr, "pso %s: %s\n", name.c_str(), err.localizedDescription.UTF8String);
        }
        psos[name] = p;
        return p;
    }
};

std::string kname(const Combo& c, const Variant& v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "nax_%s_%dx%dx%d", c.tag, v.bm, v.bn, v.nsg);
    return buf;
}
uint32_t swz_for(uint32_t m, int bm) {
    uint32_t tiles_m = (m + uint32_t(bm) - 1) / uint32_t(bm), s = 0;
    while (s < 3 && (2u << s) <= tiles_m) ++s;
    return s;
}
id<MTLBuffer> mkbuf(Ctx& cx, size_t bytes) {
    id<MTLBuffer> b = [cx.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) {
        std::fprintf(stderr, "alloc %zu failed\n", bytes);
        std::exit(2);
    }
    return b;
}

// Encode `reps` back-to-back GEMM dispatches in one command buffer; returns GPU seconds per dispatch.
double run_gemm(Ctx& cx, id<MTLComputePipelineState> p, const Variant& v, id<MTLBuffer> A, id<MTLBuffer> B,
                id<MTLBuffer> C, uint32_t M, uint32_t N, uint32_t K, int reps, bool* ok) {
    NaxParams prm{M, N, K, swz_for(M, v.bm)};
    id<MTLCommandBuffer> cb = [cx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:A offset:0 atIndex:0];
    [e setBuffer:B offset:0 atIndex:1];
    [e setBuffer:C offset:0 atIndex:2];
    [e setBytes:&prm length:sizeof(prm) atIndex:3];
    const MTLSize grid = MTLSizeMake((N + uint32_t(v.bn) - 1) / uint32_t(v.bn), (M + uint32_t(v.bm) - 1) / uint32_t(v.bm), 1);
    const MTLSize tg = MTLSizeMake(size_t(v.nsg) * 32, 1, 1);
    for (int i = 0; i < reps; ++i) [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        if (ok) *ok = false;
        return 0;
    }
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
// median per-dispatch seconds over `ncb` command buffers after one warm-up.
double time_gemm(Ctx& cx, id<MTLComputePipelineState> p, const Variant& v, id<MTLBuffer> A, id<MTLBuffer> B,
                 id<MTLBuffer> C, uint32_t M, uint32_t N, uint32_t K, int ncb, double* mean_out) {
    bool ok = true;
    const double t1 = run_gemm(cx, p, v, A, B, C, M, N, K, 1, &ok);
    if (!ok || t1 <= 0) return -1;
    const int reps = std::clamp(int(std::ceil(3.0e-3 / t1)), 1, 64);
    run_gemm(cx, p, v, A, B, C, M, N, K, reps, &ok);  // warm-up
    std::vector<double> ts;
    for (int i = 0; i < ncb; ++i) ts.push_back(run_gemm(cx, p, v, A, B, C, M, N, K, reps, &ok));
    if (!ok) return -1;
    double s = 0;
    for (double t : ts) s += t;
    if (mean_out) *mean_out = s / double(ts.size());
    return median(ts);
}

// ------------------------------------------------------------------------------------- verification ---
struct VerifyStat {
    double max_abs = 0, max_rel = 0;
    size_t n = 0, bad = 0;
    double min_sens = 1.0;  // min over negative controls of the fraction of elements the wrong oracle gets wrong
};
std::vector<size_t> sample_idx(size_t total, size_t want, uint64_t seed, const std::vector<size_t>& must) {
    std::vector<size_t> r;
    for (size_t x : must)
        if (x < total) r.push_back(x);
    for (size_t i = 0; r.size() < want && i < want * 4; ++i) r.push_back(size_t(splitmix(seed + i) % total));
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}
// Compare the GPU result against the oracle on (rows x cols); `full` ignores the sampling lists.
VerifyStat verify(const Combo& c, const Cand cands[7], const uint8_t* A, const uint8_t* B, const void* C,
                  size_t N, size_t K, const std::vector<size_t>& rows, const std::vector<size_t>& cols, bool nn = false) {
    VerifyStat s;
    const Operand oa{c.a, cands[c.a], A, K};
    const Operand ob{c.b, cands[c.b], B, nn ? N : K};
    size_t distinct_swap = 0, total = 0;
    for (size_t m : rows) {
        for (size_t n : cols) {
            const Ref r = oracle(oa, ob, c.int_out, m, n, K, 0, nn);
            const Ref w = oracle(oa, ob, c.int_out, m, n, K, 1, nn);  // negative control: adjacent k swapped
            if (c.int_out) {
                const int32_t g = reinterpret_cast<const int32_t*>(C)[m * N + n];
                const double d = std::fabs(double(g) - double(r.i));
                s.max_abs = std::max(s.max_abs, d);
                if (g != r.i) ++s.bad;  // integer kernels: EXACT
                if (w.i != r.i) ++distinct_swap;
            } else {
                const float g = reinterpret_cast<const float*>(C)[m * N + n];
                const double d = std::fabs(double(g) - r.f);
                const double tol = 4.8e-7 * r.sumabs + 1e-30;  // 2^-21 of sum|a*b| (FP32 accumulate bound)
                s.max_abs = std::max(s.max_abs, d);
                s.max_rel = std::max(s.max_rel, d / std::max(r.sumabs, 1e-30));
                if (!(d <= tol)) ++s.bad;
                if (std::fabs(w.f - r.f) > 4.0 * tol) ++distinct_swap;
            }
            ++total;
            ++s.n;
        }
    }
    s.min_sens = total ? double(distinct_swap) / double(total) : 0;
    return s;
}

// ----------------------------------------------------------------------------------------------- tables ---
struct Result {
    double sec = -1;
    int variant = -1;
};

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(stderr, "usage: %s <nax_int_bench.metallib> [--quick] [--only tag]\n", argv[0]);
            return 2;
        }
        bool quick = false;
        std::string only;
        for (int i = 2; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--quick")) quick = true;
            else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        }
        Ctx cx;
        cx.dev = MTLCreateSystemDefaultDevice();
        cx.q = [cx.dev newCommandQueue];
        NSError* err = nil;
        cx.lib = [cx.dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&err];
        if (!cx.lib) {
            std::fprintf(stderr, "library load failed: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        std::printf("device: %s  maxBufferLength=%.2f GB  recommendedMaxWorkingSet=%.2f GB\n", cx.dev.name.UTF8String,
                    double(cx.dev.maxBufferLength) / 1e9, double(cx.dev.recommendedMaxWorkingSetSize) / 1e9);

        // ---------------------------------------------------------------------------------- shapes
        struct Shape {
            uint32_t k, n;
        };
        const Shape shapes[] = {{2048, 2048}, {2048, 8192}, {2048, 512}, {512, 2048}, {2048, 248320}};
        const uint32_t Ms[] = {1, 8, 16, 64, 512, 2048};
        constexpr uint32_t MMAX = 2048, KMAX = 2048, NMAX = 248320;

        // ---------------------------------------------------------------------------------- buffers
        // One byte stream per operand family, reused (prefix-sliced) by every shape; the unsigned and signed
        // views of the same bytes are distinct oracle decodes. Total ~4 GB: B16 1.02 + B8 0.51 + B4 0.25 +
        // B2 0.13 + C 2.03 + A.
        id<MTLBuffer> bA16 = mkbuf(cx, size_t(MMAX) * KMAX * 2);
        id<MTLBuffer> bA8 = mkbuf(cx, size_t(MMAX) * KMAX);
        id<MTLBuffer> bB16 = mkbuf(cx, size_t(NMAX) * KMAX * 2);
        id<MTLBuffer> bB8 = mkbuf(cx, size_t(NMAX) * KMAX);
        id<MTLBuffer> bB4 = mkbuf(cx, size_t(NMAX) * KMAX / 2);
        id<MTLBuffer> bB2 = mkbuf(cx, size_t(NMAX) * KMAX / 4);
        id<MTLBuffer> bC = mkbuf(cx, size_t(MMAX) * NMAX * 4);
        fill_bf16(static_cast<uint16_t*>(bA16.contents), size_t(MMAX) * KMAX, 0xA11CE5ull, true);
        fill_bytes(static_cast<uint8_t*>(bA8.contents), size_t(MMAX) * KMAX, 0xA8A8A8ull);
        fill_bf16(static_cast<uint16_t*>(bB16.contents), size_t(NMAX) * KMAX, 0xB16B16ull, false);
        fill_bytes(static_cast<uint8_t*>(bB8.contents), size_t(NMAX) * KMAX, 0xB8B8B8ull);
        fill_bytes(static_cast<uint8_t*>(bB4.contents), size_t(NMAX) * KMAX / 2, 0xB4B4B4ull);
        fill_bytes(static_cast<uint8_t*>(bB2.contents), size_t(NMAX) * KMAX / 4, 0xB2B2B2ull);
        std::printf("buffers filled (A16 %.0f MB, B16 %.2f GB, B8 %.2f GB, B4 %.2f GB, B2 %.2f GB, C %.2f GB)\n",
                    double(bA16.length) / 1e6, double(bB16.length) / 1e9, double(bB8.length) / 1e9,
                    double(bB4.length) / 1e9, double(bB2.length) / 1e9, double(bC.length) / 1e9);

        auto a_buf = [&](int dt) { return dt == BF ? bA16 : bA8; };
        auto b_buf = [&](int dt) {
            switch (dt) {
                case BF: return bB16;
                case I8:
                case U8: return bB8;
                case I4:
                case U4: return bB4;
                default: return bB2;
            }
        };

        // ------------------------------------------------------------------ 1. one-hot decode probe
        std::printf("\n=== 1. NAX sub-byte decode probe (one-hot A, K=512, B[N=64,K=512] random bytes) ===\n");
        Cand chosen[7];
        for (int i = 0; i < 7; ++i) chosen[i] = {0, 0};
        bool probe_ok = true;
        {
            constexpr uint32_t PM = 128, PN = 64, PK = 512;
            id<MTLBuffer> pA = mkbuf(cx, size_t(PM) * PK * 2);
            id<MTLBuffer> pAi = mkbuf(cx, size_t(PM) * PK);
            id<MTLBuffer> pB = mkbuf(cx, size_t(PN) * PK);
            id<MTLBuffer> pC = mkbuf(cx, size_t(PM) * PN * 4);
            std::vector<uint32_t> k0(PM);
            std::memset(pA.contents, 0, pA.length);
            std::memset(pAi.contents, 0, pAi.length);
            for (uint32_t m = 0; m < PM; ++m) {
                k0[m] = m < 64 ? m : PK - 64 + (m - 64);
                static_cast<uint16_t*>(pA.contents)[size_t(m) * PK + k0[m]] = bf_bits(1.0f);
                static_cast<int8_t*>(pAi.contents)[size_t(m) * PK + k0[m]] = 1;
            }
            const Variant pv{64, 64, 4};
            for (int dt = I4; dt <= U2; ++dt) {
                const Combo* cb = nullptr;
                for (const Combo& c : kCombos)
                    if (c.a == BF && c.b == dt) cb = &c;
                id<MTLComputePipelineState> p = cx.pso(kname(*cb, pv));
                if (!p) {
                    std::printf("  %-7s kernel unavailable in this metallib\n", kDt[dt].name);
                    continue;
                }
                fill_bytes(static_cast<uint8_t*>(pB.contents), size_t(PN) * PK, 0x5EEDull + uint64_t(dt));
                std::memset(pC.contents, 0xFF, pC.length);
                run_gemm(cx, p, pv, pA, pB, pC, PM, PN, PK, 1, nullptr);
                const int nsl = 8 / kDt[dt].bits;
                std::vector<Cand> ok;
                const int nsg = kDt[dt].sgn ? 3 : 1;
                for (int ord = 0; ord < 2; ++ord) {
                    for (int sg = 0; sg < nsg; ++sg) {
                        const Operand ob{dt, {ord, sg}, static_cast<const uint8_t*>(pB.contents), PK};
                        bool all = true;
                        for (uint32_t m = 0; m < PM && all; ++m)
                            for (uint32_t n = 0; n < PN && all; ++n)
                                all = double(static_cast<const float*>(pC.contents)[size_t(m) * PN + n]) ==
                                      double(decode_int(ob, n, k0[m]));
                        if (all) ok.push_back({ord, sg});
                    }
                }
                if (ok.size() != 1) {
                    std::printf("  %-7s PROBE FAIL: %zu candidates match\n", kDt[dt].name, ok.size());
                    probe_ok = false;
                    continue;
                }
                chosen[dt] = ok[0];
                static const char* sgs[] = {"two's complement", "offset binary (raw - 2^(b-1))", "sign-magnitude"};
                std::printf("  %-7s element k -> byte (k*%d/8), slot k%%%d in %s bits; %s   [%u/%u elems matched]\n",
                            kDt[dt].name, kDt[dt].bits, nsl, ok[0].order == 0 ? "LEAST-significant-first" : "MOST-significant-first",
                            kDt[dt].sgn ? sgs[ok[0].sgn] : "unsigned plain", PM * PN, PM * PN);
                // show the first byte's raw bits and the first 2*nsl decoded values (n = 0, k = 0..)
                const uint8_t* bb = static_cast<const uint8_t*>(pB.contents);
                std::printf("          row0 bytes[0..1] = 0x%02X 0x%02X -> k=0..%d: ", bb[0], bb[1], 2 * nsl - 1);
                for (int k = 0; k < 2 * nsl; ++k)
                    std::printf("%g ", double(static_cast<const float*>(pC.contents)[size_t(k) * PN]));
                std::printf("\n");
            }
            // int8 A one-hot through the int8 x sub-byte kernels must agree with the chosen decodes
            for (int dt : {I4, I2}) {
                const Combo* cb = nullptr;
                for (const Combo& c : kCombos)
                    if (c.a == I8 && c.b == dt) cb = &c;
                id<MTLComputePipelineState> p = cx.pso(kname(*cb, pv));
                if (!p) continue;
                fill_bytes(static_cast<uint8_t*>(pB.contents), size_t(PN) * PK, 0x7EEDull + uint64_t(dt));
                run_gemm(cx, p, pv, pAi, pB, pC, PM, PN, PK, 1, nullptr);
                const Operand ob{dt, chosen[dt], static_cast<const uint8_t*>(pB.contents), PK};
                size_t bad = 0;
                for (uint32_t m = 0; m < PM; ++m)
                    for (uint32_t n = 0; n < PN; ++n)
                        bad += static_cast<const int32_t*>(pC.contents)[size_t(m) * PN + n] != decode_int(ob, n, k0[m]);
                std::printf("  int8 x %-6s one-hot -> int32 : %zu/%u mismatches (exact)\n", kDt[dt].name, bad, PM * PN);
                probe_ok = probe_ok && bad == 0;
            }
        }
        if (!probe_ok) {
            std::printf("PROBE FAILED — aborting before benchmarks\n");
            return 1;
        }

        auto fill_run = [&](const Combo& c, const Variant& v, uint32_t M, uint32_t N, uint32_t K) -> bool {
            id<MTLComputePipelineState> p = cx.pso(kname(c, v));
            if (!p) return false;
            bool ok = true;
            std::memset(bC.contents, 0xA5, size_t(M) * N * 4);
            run_gemm(cx, p, v, a_buf(c.a), b_buf(c.b), bC, M, N, K, 1, &ok);
            return ok;
        };

        // ------------------------------------------------------------------ 2. full-matrix oracle
        std::printf("\n=== 2. Full-matrix CPU oracle (A bf16 in exact-bf16 FP64 dot / INT64 dot), every kernel x tile ===\n");
        std::printf("    int32 kernels: bad = count of NOT-bit-exact elements. bf16-A kernels: |g-ref| <= 2^-21 * sum|a*b|.\n");
        struct VShape {
            uint32_t k, n;
            const char* what;
        };
        const VShape vshapes[] = {{2048, 520, "aligned (K=2048, N=520: ragged N tiles)"},
                                  {1056, 328, "ragged  (K=1056 = 33*32, N=328: row stride not 128B aligned)"}};
        const uint32_t VMs[] = {1, 8, 16, 64, 100};
        size_t total_fail_required = 0;
        std::map<std::string, bool> variant_ok;  // kname -> passes aligned oracle for all VMs
        for (const VShape& vs : vshapes) {
            const bool required = vs.k == 2048;
            std::printf("\n-- verify shape: %s\n", vs.what);
            std::printf("%-6s %-10s | %8s %12s %10s %8s | %s\n", "combo", "tile", "elems", "max|err|", "max rel", "bad", "min neg-ctl sens");
            for (const Combo& c : kCombos) {
                if (!only.empty() && only != c.tag) continue;
                for (int vi = 0; vi < kNumVariants; ++vi) {
                    const Variant& v = kVariants[vi];
                    if (!cx.pso(kname(c, v))) {
                        if (vi == 0) std::printf("%-6s unavailable (kernel not in metallib)\n", c.tag);
                        break;
                    }
                    VerifyStat tot;
                    bool ran = true;
                    for (uint32_t M : VMs) {
                        if (!fill_run(c, v, M, vs.n, vs.k)) {
                            ran = false;
                            break;
                        }
                        std::vector<size_t> rows(M), cols(vs.n);
                        for (size_t i = 0; i < M; ++i) rows[i] = i;
                        for (size_t i = 0; i < vs.n; ++i) cols[i] = i;
                        const VerifyStat s = verify(c, chosen, static_cast<const uint8_t*>(a_buf(c.a).contents),
                                                    static_cast<const uint8_t*>(b_buf(c.b).contents), bC.contents,
                                                    vs.n, vs.k, rows, cols);
                        tot.n += s.n;
                        tot.bad += s.bad;
                        tot.max_abs = std::max(tot.max_abs, s.max_abs);
                        tot.max_rel = std::max(tot.max_rel, s.max_rel);
                        tot.min_sens = std::min(tot.min_sens, s.min_sens);
                    }
                    char tile[32];
                    std::snprintf(tile, sizeof(tile), "%dx%dx%d", v.bm, v.bn, v.nsg);
                    if (!ran) {
                        std::printf("%-6s %-10s | GPU ERROR\n", c.tag, tile);
                        if (required) ++total_fail_required;
                        continue;
                    }
                    const bool pass = tot.bad == 0 && tot.min_sens > 0.9;
                    std::printf("%-6s %-10s | %8zu %12.4g %10.3g %8zu | %.3f  %s\n", c.tag, tile, tot.n, tot.max_abs,
                                tot.max_rel, tot.bad, tot.min_sens, pass ? "PASS" : "FAIL");
                    if (required) {
                        variant_ok[kname(c, v)] = pass;
                        if (!pass) ++total_fail_required;
                    }
                }
            }
        }

        // ------------------------------------------------------------------ 2b. NN (B = [K,N]) layout check
        std::printf("\n=== 2b. Layout check: B stored [K,N] (N contiguous, transpose_right=false), K=1024 N=512, informational ===\n");
        size_t nn_fail = 0;
        for (const Combo& c : kCombos) {
            id<MTLComputePipelineState> p = cx.pso(std::string("nax_nn_") + c.tag);
            if (!p) continue;
            const Variant nv{64, 64, 4};
            size_t bad = 0, n = 0;
            for (uint32_t M : {16u, 100u}) {
                constexpr uint32_t NN_N = 512, NN_K = 1024;
                std::memset(bC.contents, 0xA5, size_t(M) * NN_N * 4);
                bool ok = true;
                run_gemm(cx, p, nv, a_buf(c.a), b_buf(c.b), bC, M, NN_N, NN_K, 1, &ok);
                std::vector<size_t> rows(M), cols(NN_N);
                for (size_t i = 0; i < M; ++i) rows[i] = i;
                for (size_t i = 0; i < NN_N; ++i) cols[i] = i;
                const VerifyStat s = verify(c, chosen, static_cast<const uint8_t*>(a_buf(c.a).contents),
                                            static_cast<const uint8_t*>(b_buf(c.b).contents), bC.contents, NN_N, NN_K, rows, cols, true);
                bad += ok ? s.bad : s.n;
                n += s.n;
            }
            std::printf("  nn %-6s : %zu elems, %zu bad  %s\n", c.tag, n, bad, bad == 0 ? "PASS (same bit-packing, packed along N)" : "FAIL");
            nn_fail += bad != 0;
        }

        // ------------------------------------------------------------------ 3. WHT kernels
        std::printf("\n=== 3. Sylvester WHT (D=2048, +-1 hash sign flip, 1/sqrt(W) scale) oracle ===\n");
        std::map<std::string, double> wht_sec;
        size_t wht_fail = 0;
        {
            constexpr uint32_t D = 2048;
            id<MTLBuffer> wx = mkbuf(cx, size_t(MMAX) * D * 2);
            id<MTLBuffer> wy = mkbuf(cx, size_t(MMAX) * D * 2);
            id<MTLBuffer> wq = mkbuf(cx, size_t(MMAX) * D);
            id<MTLBuffer> ws = mkbuf(cx, size_t(MMAX) * D / 128 * 4);
            // heavy-tailed asymmetric input: mostly in [-1.5, 3.4], ~1.5% x16 outliers
            {
                uint16_t* x = static_cast<uint16_t*>(wx.contents);
                for (size_t i = 0; i < size_t(MMAX) * D; ++i) {
                    const uint64_t h = splitmix(0x57A71Cull ^ (i * 0xD6E8FEB86659FD93ull));
                    float v = float(int((h >> 7) % 45u) - 13) / 8.0f;
                    if (((h >> 40) & 63u) == 0u) v *= 16.0f;
                    x[i] = bf_bits(v);
                }
            }
            for (int wk : {0, 1, 2, 3}) {  // kind 0: threadgroup-memory butterfly, kind 1: register + simd-shuffle
                const int W = 128 << (wk & 1);
                const int kind = wk >> 1;
                const size_t wthreads = kind == 0 ? 256 : 128;
                auto wtgs = [&](uint32_t rows) { return kind == 0 ? size_t(rows) * D / 256 : size_t(rows) * D / size_t(W) / 4; };
                id<MTLComputePipelineState> p = cx.pso(std::string(kind == 0 ? "nax_wht" : "nax_whtr") + std::to_string(W));
                if (!p) {
                    std::printf("WHT-%d kernel missing\n", W);
                    continue;
                }
                for (uint32_t mode : {0u, 1u}) {
                    // --- verify (all 2048 rows)
                    WhtParams prm{MMAX, D, mode, 0};
                    std::memset(wy.contents, 0, wy.length);
                    std::memset(wq.contents, 0, wq.length);
                    std::memset(ws.contents, 0, ws.length);
                    {
                        id<MTLCommandBuffer> cb = [cx.q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:p];
                        [e setBuffer:wx offset:0 atIndex:0];
                        [e setBuffer:wy offset:0 atIndex:1];
                        [e setBuffer:wq offset:0 atIndex:2];
                        [e setBuffer:ws offset:0 atIndex:3];
                        [e setBytes:&prm length:sizeof(prm) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(wtgs(MMAX), 1, 1) threadsPerThreadgroup:MTLSizeMake(wthreads, 1, 1)];
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    const uint16_t* x = static_cast<const uint16_t*>(wx.contents);
                    const uint16_t* y = static_cast<const uint16_t*>(wy.contents);
                    const int8_t* q = static_cast<const int8_t*>(wq.contents);
                    const float* sc = static_cast<const float*>(ws.contents);
                    __block std::vector<double> maxe(MMAX, 0.0), maxs(MMAX, 0.0);
                    __block std::vector<size_t> badq(MMAX, 0), bad(MMAX, 0), qdiff(MMAX, 0);
                    dispatch_apply(MMAX, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                        std::vector<double> v(W);
                        for (uint32_t b = 0; b < D / uint32_t(W); ++b) {
                            for (int i = 0; i < W; ++i) {
                                const uint32_t col = b * uint32_t(W) + uint32_t(i);
                                const double s = ((col * 0x9E3779B1u) >> 31) ? -1.0 : 1.0;
                                v[size_t(i)] = double(bf_to_f(x[r * D + col])) * s;
                            }
                            for (int h = 1; h < W; h <<= 1)
                                for (int i = 0; i < W; ++i)
                                    if (!(i & h)) {
                                        const double a = v[size_t(i)], bb = v[size_t(i | h)];
                                        v[size_t(i)] = a + bb;
                                        v[size_t(i | h)] = a - bb;
                                    }
                            const double nrm = 1.0 / std::sqrt(double(W));
                            double amax = 0;
                            for (int i = 0; i < W; ++i) {
                                v[size_t(i)] *= nrm;
                                amax = std::max(amax, std::fabs(v[size_t(i)]));
                            }
                            for (int i = 0; i < W; ++i) {
                                const size_t idx = r * D + b * uint32_t(W) + uint32_t(i);
                                if (mode == 0) {
                                    const double e = std::fabs(double(bf_to_f(y[idx])) - v[size_t(i)]);
                                    // bf16 RNE half-ulp (2^-9 rel) + FP32 butterfly noise (~1e-6 of block amax)
                                    maxe[r] = std::max(maxe[r], e / std::max(std::fabs(v[size_t(i)]), 2.5e-3 * amax));
                                    if (!(e <= 0.00391 * std::fabs(v[size_t(i)]) + 4e-6 * amax)) ++bad[r];
                                } else {
                                    const double qr = amax > 0 ? std::nearbyint(v[size_t(i)] * 127.0 / amax) : 0.0;
                                    const int dq = std::abs(int(q[idx]) - int(qr));
                                    qdiff[r] += dq != 0;
                                    if (dq > 1) ++badq[r];
                                }
                            }
                            if (mode == 1) {
                                const double sr = amax / 127.0;
                                const double es = std::fabs(double(sc[(r * D + b * uint32_t(W)) / uint32_t(W)]) - sr);
                                maxs[r] = std::max(maxs[r], sr > 0 ? es / sr : es);
                            }
                        }
                    });
                    double me = 0, ms = 0;
                    size_t nb = 0, nq = 0, nd = 0;
                    for (uint32_t r = 0; r < MMAX; ++r) {
                        me = std::max(me, maxe[r]);
                        ms = std::max(ms, maxs[r]);
                        nb += bad[r];
                        nq += badq[r];
                        nd += qdiff[r];
                    }
                    const bool pass = mode == 0 ? nb == 0 : (nq == 0 && ms < 1e-5);
                    if (!pass) ++wht_fail;
                    const char* kn = kind == 0 ? "tgmem" : "reg";
                    if (mode == 0)
                        std::printf("WHT-%d [%-5s] bf16-out : rows=%u  max rel err (bf16 half-ulp budget 3.9e-3) = %.3g  bad=%zu  %s\n", W, kn,
                                    MMAX, me, nb, pass ? "PASS" : "FAIL");
                    else
                        std::printf("WHT-%d [%-5s] int8-quant: rows=%u  |q-q_ref|>1: %zu, tie-flips(|dq|=1): %zu / %zu, max scale rel err %.3g  %s\n",
                                    W, kn, MMAX, nq, nd, size_t(MMAX) * D, ms, pass ? "PASS" : "FAIL");
                    // --- time (reps back-to-back in one command buffer)
                    for (uint32_t rows : {1u, 8u, 16u, 2048u}) {
                        WhtParams tp{rows, D, mode, 0};
                        auto run = [&](int reps) {
                            id<MTLCommandBuffer> cb = [cx.q commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            [e setComputePipelineState:p];
                            [e setBuffer:wx offset:0 atIndex:0];
                            [e setBuffer:wy offset:0 atIndex:1];
                            [e setBuffer:wq offset:0 atIndex:2];
                            [e setBuffer:ws offset:0 atIndex:3];
                            [e setBytes:&tp length:sizeof(tp) atIndex:4];
                            for (int i = 0; i < reps; ++i)
                                [e dispatchThreadgroups:MTLSizeMake(wtgs(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(wthreads, 1, 1)];
                            [e endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            return (cb.GPUEndTime - cb.GPUStartTime) / reps;
                        };
                        const double t1 = run(1);
                        const int reps = std::clamp(int(std::ceil(3.0e-3 / std::max(t1, 1e-7))), 1, 512);
                        run(reps);
                        std::vector<double> ts;
                        for (int i = 0; i < 7; ++i) ts.push_back(run(reps));
                        char key[48];
                        std::snprintf(key, sizeof(key), "%d/%d/%u/%u", kind, W, mode, rows);
                        wht_sec[key] = median(ts);
                    }
                }
            }
        }

        // ------------------------------------------------------------------ 4. benchmark
        std::printf("\n=== 4. NAX GEMM benchmark (GPU time, median of %d command buffers x adaptive reps; best tile) ===\n", quick ? 3 : 5);
        std::printf("    TFLOPS = 2*M*N*K/t (TOPS for int8 A); GB/s = (A + B + C bytes)/t; wGB/s = weight (B) bytes/t.\n");
        std::map<std::string, Result> best;  // "combo/shape/M"
        auto bkey = [](const char* tag, int si, uint32_t M) {
            char b[64];
            std::snprintf(b, sizeof(b), "%s/%d/%u", tag, si, M);
            return std::string(b);
        };
        size_t bench_fail = 0, bench_checked = 0;
        // warm the GPU clocks
        {
            const Combo& c = kCombos[0];
            const Variant& v = kVariants[6];
            id<MTLComputePipelineState> p = cx.pso(kname(c, v));
            for (int i = 0; i < 6; ++i) run_gemm(cx, p, v, bA16, bB16, bC, 2048, 2048, 2048, 20, nullptr);
        }
        const int ncb = quick ? 3 : 5;
        for (int si = 0; si < int(sizeof(shapes) / sizeof(shapes[0])); ++si) {
            const Shape& sh = shapes[si];
            for (uint32_t M : Ms) {
                for (const Combo& c : kCombos) {
                    if (!only.empty() && only != c.tag) continue;
                    Result br;
                    for (int vi = 0; vi < kNumVariants; ++vi) {
                        const Variant& v = kVariants[vi];
                        if (uint32_t(v.bm) > std::max(16u, 2u * M)) continue;
                        if (M >= 256 && v.bm < 32) continue;
                        if (M < 64 && v.bm >= 64) continue;
                        if (!cx.pso(kname(c, v))) continue;
                        // oracle spot check on this exact config (edges + hashed interior rows/cols)
                        if (!fill_run(c, v, M, sh.n, sh.k)) continue;
                        std::vector<size_t> mr = {0, size_t(M) - 1, size_t(M) / 2}, mc = {0, 1, size_t(sh.n) - 1, size_t(sh.n) - 2,
                                                                                       size_t(sh.n) / 2, size_t(sh.n) - size_t(v.bn) - 1};
                        const VerifyStat s = verify(c, chosen, static_cast<const uint8_t*>(a_buf(c.a).contents),
                                                    static_cast<const uint8_t*>(b_buf(c.b).contents), bC.contents, sh.n, sh.k,
                                                    sample_idx(M, 12, 11u + M, mr), sample_idx(sh.n, 28, 7u + sh.n, mc));
                        ++bench_checked;
                        if (s.bad != 0) {
                            ++bench_fail;
                            std::printf("  ORACLE FAIL %s tile %dx%dx%d M=%u K=%u N=%u: %zu/%zu bad\n", c.tag, v.bm, v.bn, v.nsg, M, sh.k, sh.n,
                                        s.bad, s.n);
                            continue;
                        }
                        const double t = time_gemm(cx, cx.pso(kname(c, v)), v, a_buf(c.a), b_buf(c.b), bC, M, sh.n, sh.k, ncb, nullptr);
                        if (t > 0 && (br.sec < 0 || t < br.sec)) {
                            br.sec = t;
                            br.variant = vi;
                        }
                    }
                    best[bkey(c.tag, si, M)] = br;
                }
            }
            // ---- print the tables for this shape
            std::printf("\n##### shape K=%u -> N=%u   (A [M,%u], B [%u,%u], C [M,%u]) #####\n", sh.k, sh.n, sh.k, sh.n, sh.k, sh.n);
            const char* titles[] = {"TFLOPS|TOPS (int8-A rows are TOPS)", "time per GEMM [us]", "total GB/s (A+B+C)", "weight-only GB/s (B)", "best tile BMxBNxNSG"};
            for (int tb = 0; tb < 5; ++tb) {
                std::printf("\n  [%s]\n  %-7s", titles[tb], "M");
                for (uint32_t M : Ms) std::printf(" %12u", M);
                std::printf("\n");
                for (const Combo& c : kCombos) {
                    if (!only.empty() && only != c.tag) continue;
                    std::printf("  %-7s", c.tag);
                    for (uint32_t M : Ms) {
                        const Result& r = best[bkey(c.tag, si, M)];
                        if (r.sec <= 0) {
                            std::printf(" %12s", "n/a");
                            continue;
                        }
                        const double flops = 2.0 * M * double(sh.n) * sh.k;
                        const double ba = double(M) * sh.k * (c.a == BF ? 2 : 1);
                        const double bb = double(sh.n) * sh.k * kDt[c.b].bits / 8.0;
                        const double bcc = double(M) * sh.n * 4;
                        const Variant& v = kVariants[r.variant];
                        switch (tb) {
                            case 0: std::printf(" %12.2f", flops / r.sec / 1e12); break;
                            case 1: std::printf(" %12.1f", r.sec * 1e6); break;
                            case 2: std::printf(" %12.1f", (ba + bb + bcc) / r.sec / 1e9); break;
                            case 3: std::printf(" %12.1f", bb / r.sec / 1e9); break;
                            default: {
                                char t[24];
                                std::snprintf(t, sizeof(t), "%dx%dx%d", v.bm, v.bn, v.nsg);
                                std::printf(" %12s", t);
                            }
                        }
                    }
                    std::printf("\n");
                }
            }
            std::fflush(stdout);
        }
        for (int si = 0; si < int(sizeof(shapes) / sizeof(shapes[0])); ++si)
            for (uint32_t M : Ms)
                for (const Combo& c : kCombos) {
                    const Result& r = best[bkey(c.tag, si, M)];
                    if (r.sec > 0) {
                        const Shape& sh = shapes[si];
                        std::printf("CSV,gemm,%s,%u,%u,%u,%dx%dx%d,%.3f,%.4f\n", c.tag, M, sh.k, sh.n, kVariants[r.variant].bm,
                                    kVariants[r.variant].bn, kVariants[r.variant].nsg, r.sec * 1e6,
                                    2.0 * M * double(sh.n) * sh.k / r.sec / 1e12);
                    }
                }

        // ------------------------------------------------------------------ 5. WHT overhead table
        std::printf("\n=== 5. WHT overhead (D=2048; per-dispatch GPU time with back-to-back dispatches) ===\n");
        std::printf("    %% vs GEMM = WHT time / best [2048->2048] GEMM time at the same M (bf16 x bf16 for bf16-out, int8 x int8 for int8-quant)\n");
        std::printf("%-8s %-10s %6s | %10s %12s | %12s %12s\n", "kernel", "epilogue", "rows", "time[us]", "GB/s(in+out)", "% vs bf_bf", "% vs i8_i8");
        for (int wk : {2, 3, 0, 1})
            for (uint32_t mode : {0u, 1u})
                for (uint32_t rows : {1u, 8u, 16u, 2048u}) {
                    const int W = 128 << (wk & 1);
                    const int kind = wk >> 1;
                    char key[48];
                    std::snprintf(key, sizeof(key), "%d/%d/%u/%u", kind, W, mode, rows);
                    const double t = wht_sec[key];
                    const double bytes = double(rows) * 2048 * 2 + double(rows) * 2048 * (mode == 0 ? 2 : 1) + (mode ? double(rows) * 2048 / W * 4 : 0);
                    const Result& gb = best[bkey("bf_bf", 0, rows)];
                    const Result& gi = best[bkey("i8_i8", 0, rows)];
                    std::printf("WHT-%-3d%-7s %-10s %6u | %10.2f %12.1f | %11.1f%% %11.1f%%\n", W, kind == 0 ? "[tgmem]" : "[reg]",
                                mode == 0 ? "bf16" : "int8+scale", rows, t * 1e6, bytes / t / 1e9,
                                gb.sec > 0 ? 100.0 * t / gb.sec : -1.0, gi.sec > 0 ? 100.0 * t / gi.sec : -1.0);
                    std::printf("CSV,wht,%s,%d,%u,%u,%.3f\n", kind == 0 ? "tgmem" : "reg", W, mode, rows, t * 1e6);
                }

        std::printf("\n=== SUMMARY ===\n");
        std::printf("required-shape oracle failures (kernel x tile): %zu\n", total_fail_required);
        std::printf("benchmark spot-check oracle: %zu configs checked, %zu failed\n", bench_checked, bench_fail);
        std::printf("WHT oracle failures: %zu\n", wht_fail);
        std::printf("NN-layout informational failures: %zu\n", nn_fail);
        const bool all = total_fail_required == 0 && bench_fail == 0 && wht_fail == 0;
        std::printf("RESULT: %s\n", all ? "ALL ORACLES PASS" : "ORACLE FAILURES PRESENT");
        return all ? 0 : 1;
    }
}

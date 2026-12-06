// tests/qwen4/test_qwen4_1m.mm — M3 long-context decode checks (QSA indexer + split-KV attention up to 1M tokens).
//
// Default (ctest, ~1-2 s):
//   * 64-bit address audit: every index expression of the decode path evaluated at t = 1,048,575 with KV pages
//     placed beyond the 4 GiB byte offset (which ones need ulong, chunk / split capacities);
//   * paged QSA + split-KV smoke at t ~ 6K: KV pages beyond 4 GiB in an unwired (virtual) pool, needles planted in
//     the compressed-key pool and the KV, cos vs FP64, M3 == M2 index, R = 1 vs R = 4 0-bit, high == low address.
// --test-1m: additionally live needle tests at t = 500,000 and t = 1,048,570 (R = 4) with a sparse page table
//   beyond the 4 GiB offset. Only the touched KV pages (needle groups + tail) are written; untouched pages are the
//   OS zero pages of the unwired buffer and the FP64 oracle reads the same memory.
//
// Exit code: 0 = pass, 1 = failure, 77 = no Metal 4 device.

#import <Foundation/Foundation.h>

#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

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

inline int bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7FFFu) > 0x7F80u, nb = (b & 0x7FFFu) > 0x7F80u;
    if (na || nb) return (na && nb) ? 0 : 1 << 20;
    auto ord = [](uint16_t v) { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

uint64_t g_ctr = 0x13198A2E03707344ULL;
inline uint64_t fast_u64() {
    uint64_t v = (g_ctr++) + 0x9E3779B97F4A7C15ULL;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}
inline float frand(float lo, float hi) { return lo + (hi - lo) * float(fast_u64() >> 40) * (1.0f / 16777216.0f); }

void fast_bf16(uint16_t* p, size_t n, float scale) {
    const float k = scale / 32768.0f;
    for (size_t i = 0; i < n; i += 4) {
        const uint64_t v = fast_u64();
        for (size_t j = 0; j < 4 && i + j < n; ++j) p[i + j] = f2bf(float(int16_t(uint16_t(v >> (16 * j)))) * k);
    }
}

struct Ctx {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> stream;
    Qwen4Kernels k;
};
Ctx* g = nullptr;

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
    const Status st = g->dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, &b.mb);
    if (!st.ok() || b.mb.host_ptr == nullptr) {
        std::fprintf(stderr, "alloc_shared(%" PRIu64 ") failed: %s\n", bytes, st.message.c_str());
        std::exit(1);
    }
    std::memset(b.mb.host_ptr, 0, size_t(b.mb.size));
    return b;
}

#define TRY_ST(expr)                        \
    do {                                    \
        const ::dynamo::Status _s = (expr); \
        if (!_s.ok()) return _s;            \
    } while (0)

template <typename F> Status run_frame(F&& enc) {
    MetalCommandStream& s = *g->stream;
    TRY_ST(s.begin_frame());
    const Status est = enc(s);
    uint64_t v = 0;
    TRY_ST(s.commit(&v));
    TRY_ST(s.wait_event(v));
    return est;
}

inline void bar(MetalCommandStream& s) { s.stage_barrier(StageBarrier::DispatchToDispatch); }

struct OptsGuard {
    Qwen4KernelOpts saved;
    explicit OptsGuard(const Qwen4KernelOpts& o) : saved(g->k.opts()) { g->k.set_opts(o); }
    ~OptsGuard() { g->k.set_opts(saved); }
    OptsGuard(const OptsGuard&) = delete;
    OptsGuard& operator=(const OptsGuard&) = delete;
};

Qwen4KernelOpts m2_opts() {
    Qwen4KernelOpts o;
    o.roofline_gemv = o.roofline_moe = o.parallel_qsa = o.split_kv = o.head_screen = false;
    return o;
}

// Qwen4 full-attention geometry.
constexpr uint32_t kH = 16, kHk = 2, kDh = 256, kPT = 256, kQd = 128, kIh = 4;
constexpr uint64_t kPageElems = uint64_t(kPT) * kHk * kDh;
constexpr uint64_t kPageBytes = kPageElems * 2;
constexpr uint64_t k4G = uint64_t(1) << 32;

// ---------------------------------------------------------------------------------------------------------
// 64-bit address audit
// ---------------------------------------------------------------------------------------------------------
void audit() {
    std::printf("\n== 64-bit address audit (t = 1,048,575, KV page ids beyond 2^32 elements / 8 GiB) ==\n");
    const uint64_t T = 1048576, R = 8, B = 16;
    const uint64_t P0 = k4G / kPageElems + 4;
    const uint64_t npages = T / kPT;
    const uint64_t page_max = P0 + 2 * npages + 1;
    const uint64_t kv_elem = ((page_max * kPT + (kPT - 1)) * kHk + (kHk - 1)) * kDh + kDh - 1;
    const uint64_t ng = T / 4;
    const uint64_t pool_elem = ng * kQd;
    const uint64_t score_elem = R * ng;
    const uint64_t nch = (ng + kQsaChunkGroups - 1) / kQsaChunkGroups;
    const uint64_t cand_elem = (R * kQsaMaxChunks) * kQsaBudgetGroups;
    const uint64_t part_elem = ((B * kH + kH) * kAttnMaxSplits) * kDh;
    const uint64_t nvis_sparse = 4 * kQsaBudgetGroups + 3;
    const uint64_t chunk = std::max<uint64_t>(kAttnMinChunk, (nvis_sparse + kAttnMaxSplits - 1) / kAttnMaxSplits);
    std::printf("  KV element offset max   %" PRIu64 " (%.2f x 2^32)  -> qw4_kv_addr computes in ulong\n", kv_elem,
                double(kv_elem) / double(k4G));
    std::printf("  QSA pool element max    %" PRIu64 "   scores [R=8] max %" PRIu64 "   candidates %" PRIu64 "\n",
                pool_elem, score_elem, cand_elem);
    std::printf("  split-KV partial max    %" PRIu64 "   sparse |V| <= %" PRIu64 " -> chunk %" PRIu64 ", %" PRIu64
                " splits\n", part_elem, nvis_sparse, chunk, (nvis_sparse + chunk - 1) / chunk);
    report(kv_elem > k4G, "KV addressing beyond 2^32 elements is exercised by this layout (needs 64-bit math)");
    report(nch <= kQsaMaxChunks, "QSA select: %" PRIu64 " chunks of %u groups at 1M <= %u candidate slots", nch,
           kQsaChunkGroups, kQsaMaxChunks);
    report(pool_elem < k4G && score_elem < k4G && cand_elem < k4G && part_elem < k4G,
           "per-step QSA / split scratch indices stay < 2^32 (32-bit row math is exact; pool rows use ulong anyway)");
    report(T + 16 < k4G / 4, "positions, cg(t) = (t+1)/4 and 4 * cg fit 32-bit with headroom");
}

// ---------------------------------------------------------------------------------------------------------
// Long-context case: KV pages beyond 4 GiB, needles in the QSA pool + KV, R rows at pos0.
// ---------------------------------------------------------------------------------------------------------
struct CaseResult {
    double cos = 0, max_abs = 0;
    size_t nonfinite = 0;
    bool ran = false;
};

CaseResult run_case(uint32_t pos0, uint32_t R, bool fill_all_kv, bool low_copy) {
    CaseResult res;
    const auto t_start = std::chrono::steady_clock::now();
    const uint32_t t_last = pos0 + R - 1;
    const uint32_t ng = (pos0 + R) / 4;           // cg of the last row
    const uint32_t cg0 = (pos0 + 1) / 4;           // cg of the first row
    const uint32_t npages = t_last / kPT + 1;
    std::printf("\n== t = %u..%u (R = %u): QSA index over %u groups + sparse split-KV, KV pages beyond 4 GiB ==\n", pos0,
                t_last, R, ng);

    // --- KV: one unwired virtual buffer, K page P0 + 2i, V page P0 + 2i + 1: the first KV element offset is
    //     > 2^32 (byte offset > 8 GiB), so any 32-bit element or byte arithmetic in the decode path would wrap.
    const uint64_t P0 = k4G / kPageElems + 4;
    const uint64_t big_bytes = (P0 + 2ull * npages + 2) * kPageBytes;
    MetalBuffer big;
    const Status ast = g->dev->alloc_unwired_shared(big_bytes, &big);
    if (!ast.ok() || big.host_ptr == nullptr) {
        skip("could not allocate %.2f GiB unwired KV pool (%s)", double(big_bytes) / double(1ull << 30), ast.message.c_str());
        return res;
    }
    std::vector<int> pt(npages);
    for (uint32_t i = 0; i < npages; ++i) pt[i] = int(P0 + 2ull * i);
    uint16_t* kv = static_cast<uint16_t*>(big.host_ptr);
    auto kaddr = [&](uint32_t pos, uint32_t kvh) {
        return (uint64_t(uint32_t(pt[pos / kPT])) * kPT + pos % kPT) * kHk * kDh + uint64_t(kvh) * kDh;
    };
    const BufferView kpool = big.view(0, big_bytes - kPageBytes), vpool = big.view(kPageBytes, big_bytes - kPageBytes);

    // --- indexer q (shared direction u + per-row noise) and compressed-key pool with 3 needle groups.
    std::vector<float> u(kQd);
    for (auto& v : u) v = frand(0.2f, 1.0f);
    double un = 0;
    for (float v : u) un += double(v) * v;
    un = std::sqrt(un);
    Buf iq = make_buf(uint64_t(R) * kIh * kQd * 2);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < kIh; ++h)
            for (uint32_t d = 0; d < kQd; ++d)
                iq.as<uint16_t>()[(size_t(r) * kIh + h) * kQd + d] = f2bf(u[d] + frand(-0.1f, 0.1f));
    Buf pool = make_buf(uint64_t(ng) * kQd * 2);
    fast_bf16(pool.as<uint16_t>(), size_t(ng) * kQd, 0.3f);
    const uint32_t needles[3] = {5u, cg0 / 2 + 1u, cg0 - 3u};
    for (uint32_t gN : needles)
        for (uint32_t d = 0; d < kQd; ++d) pool.as<uint16_t>()[size_t(gN) * kQd + d] = f2bf(float(4.0 * u[d] / un));

    // --- attention q / gate rows (QG layout, head stride 2 * Dh) and KV contents.
    const uint32_t qgs = kH * 2 * kDh;
    Buf qg = make_buf(uint64_t(R) * qgs * 2);
    std::vector<float> qbase(size_t(kH) * kDh);
    for (auto& v : qbase) v = frand(-1.0f, 1.0f);
    for (uint32_t r = 0; r < R; ++r)
        for (uint32_t h = 0; h < kH; ++h)
            for (uint32_t d = 0; d < kDh; ++d) {
                uint16_t* row = qg.as<uint16_t>() + size_t(r) * qgs + size_t(h) * 2 * kDh;
                row[d] = f2bf(qbase[size_t(h) * kDh + d] + frand(-0.05f, 0.05f));
                row[kDh + d] = f2bf(frand(-2.0f, 2.0f));
            }
    auto put_random = [&](uint32_t pos) {
        for (uint32_t kvh = 0; kvh < kHk; ++kvh) {
            fast_bf16(kv + kaddr(pos, kvh), kDh, 1.0f);
            fast_bf16(kv + kaddr(pos, kvh) + kPageElems, kDh, 1.0f);
        }
    };
    if (fill_all_kv) {
        for (uint32_t p = 0; p <= t_last; ++p) put_random(p);
    } else {
        for (uint32_t p = 4 * cg0; p <= t_last; ++p) put_random(p); // incomplete-group tails of every row
    }
    // Needle tokens: K aligned with the (summed) queries of the kv head's 8 query heads, random V.
    for (uint32_t gN : needles)
        for (uint32_t o = 0; o < 4; ++o) {
            const uint32_t pos = 4 * gN + o;
            for (uint32_t kvh = 0; kvh < kHk; ++kvh) {
                std::vector<double> sum(kDh, 0.0);
                double n2 = 0;
                for (uint32_t hh = 0; hh < kH / kHk; ++hh)
                    for (uint32_t d = 0; d < kDh; ++d) sum[d] += qbase[size_t(kvh * (kH / kHk) + hh) * kDh + d];
                for (double v : sum) n2 += v * v;
                for (uint32_t d = 0; d < kDh; ++d) {
                    kv[kaddr(pos, kvh) + d] = f2bf(float(40.0 * sum[d] / std::sqrt(n2)));
                    kv[kaddr(pos, kvh) + kPageElems + d] = f2bf(frand(-1.0f, 1.0f));
                }
            }
        }
    Buf ptb = make_buf(uint64_t(npages) * 4);
    std::memcpy(ptb.as<int>(), pt.data(), size_t(npages) * 4);

    // --- R-row step (M3), M2 reference, R = 1 steps.
    auto step = [&](uint32_t p0, uint32_t rows, uint32_t r0, const Buf& sc, const Buf& sel, const Buf& cnt, const Buf& out,
                    const BufferView& kp, const BufferView& vp, const Buf& ptab) {
        return run_frame([&](MetalCommandStream& s) {
            const uint32_t ngr = (p0 + rows) / 4;
            QsaIndexArgs ia{iq.from(uint64_t(r0) * kIh * kQd * 2), pool.view(), sc.view(), sel.view(), cnt.view(), rows,
                            p0, kIh, 0, kQd, ngr};
            TRY_ST(g->k.qsa_index(s, ia));
            bar(s);
            AttnArgs a{};
            a.q = qg.from(uint64_t(r0) * qgs * 2);
            a.gate = qg.from(uint64_t(r0) * qgs * 2 + kDh * 2);
            a.k_pool = kp; a.v_pool = vp; a.page_table = ptab.view(); a.sel = sel.view(); a.sel_count = cnt.view();
            a.out = out.view(); a.rows = rows; a.pos0 = p0; a.heads = kH; a.hk = kHk; a.head_dim = kDh;
            a.page_tokens = kPT; a.q_row_stride = qgs; a.q_head_stride = 2 * kDh; a.g_row_stride = qgs;
            a.g_head_stride = 2 * kDh; a.sparse = (p0 + 1) / 4 > kQsaBudgetGroups;
            return g->k.attn_decode(s, a);
        });
    };
    const uint64_t HD = uint64_t(kH) * kDh;
    Buf sc = make_buf(uint64_t(R) * ng * 4), sel = make_buf(uint64_t(R) * kQsaBudgetGroups * 4), cnt = make_buf(R * 4);
    Buf out = make_buf(R * HD * 2);
    std::memset(out.as<uint8_t>(), 0xFF, size_t(out.bytes()));
    Status st = step(pos0, R, 0, sc, sel, cnt, out, kpool, vpool, ptb);
    if (!report(st.ok(), "M3 qsa_index + split-KV attn_decode encode/run (%s)", st.ok() ? "ok" : st.message.c_str())) return res;
    Buf sc2 = make_buf(uint64_t(R) * ng * 4), sel2 = make_buf(uint64_t(R) * kQsaBudgetGroups * 4), cnt2 = make_buf(R * 4);
    Buf out2 = make_buf(R * HD * 2);
    {
        OptsGuard og(m2_opts());
        st = step(pos0, R, 0, sc2, sel2, cnt2, out2, kpool, vpool, ptb);
    }
    if (!report(st.ok(), "M2 reference run")) return res;

    // Needles selected.
    size_t missing = 0;
    for (uint32_t r = 0; r < R; ++r) {
        const int* s = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
        const uint32_t n = cnt.as<uint32_t>()[r];
        for (uint32_t gN : needles) missing += !std::binary_search(s, s + n, int(gN));
    }
    report(missing == 0, "needle groups {%u, %u, %u} selected by the exact top-512 in all %u rows (%zu missing)",
           needles[0], needles[1], needles[2], R, missing);
    report(std::memcmp(sc.as<float>(), sc2.as<float>(), size_t(R) * ng * 4) == 0 &&
               std::memcmp(sel.as<int>(), sel2.as<int>(), size_t(R) * kQsaBudgetGroups * 4) == 0 &&
               std::memcmp(cnt.as<uint32_t>(), cnt2.as<uint32_t>(), R * 4) == 0,
           "M3 parallel index (scores + selection) == M2 qw4_qsa_score / qw4_qsa_topk (0-bit)");

    // FP64 oracle over the same memory.
    std::vector<double> ref, got;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t t = pos0 + r, cg = (t + 1) / 4;
        std::vector<uint32_t> vis;
        const int* s = sel.as<int>() + size_t(r) * kQsaBudgetGroups;
        for (uint32_t i = 0; i < cnt.as<uint32_t>()[r]; ++i)
            for (uint32_t o = 0; o < 4; ++o) vis.push_back(4 * uint32_t(s[i]) + o);
        for (uint32_t p = 4 * cg; p <= t; ++p) vis.push_back(p);
        for (uint32_t h = 0; h < kH; ++h) {
            const uint32_t kvh = h / (kH / kHk);
            const uint16_t* q = qg.as<uint16_t>() + size_t(r) * qgs + size_t(h) * 2 * kDh;
            std::vector<double> sco(vis.size());
            double m = -INFINITY;
            for (size_t i = 0; i < vis.size(); ++i) {
                const uint16_t* k = kv + kaddr(vis[i], kvh);
                double d = 0;
                for (uint32_t e = 0; e < kDh; ++e) d += double(bf2f(q[e])) * bf2f(k[e]);
                sco[i] = d / 16.0;
                m = std::max(m, sco[i]);
            }
            double l = 0;
            for (auto& v : sco) l += (v = std::exp(v - m));
            for (uint32_t e = 0; e < kDh; ++e) {
                double o = 0;
                for (size_t i = 0; i < vis.size(); ++i) o += sco[i] * bf2f(kv[kaddr(vis[i], kvh) + kPageElems + e]);
                const double gv = 1.0 / (1.0 + std::exp(-double(bf2f(q[kDh + e]))));
                ref.push_back((o / l) * gv);
                got.push_back(bf2f(out.as<uint16_t>()[size_t(r) * HD + size_t(h) * kDh + e]));
            }
        }
    }
    double dot = 0, ng2 = 0, nr2 = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++res.nonfinite;
        dot += got[i] * ref[i];
        ng2 += got[i] * got[i];
        nr2 += ref[i] * ref[i];
        res.max_abs = std::max(res.max_abs, std::fabs(got[i] - ref[i]));
    }
    res.cos = dot / std::sqrt(ng2 * nr2);
    report(res.cos >= 0.999 && res.nonfinite == 0, "split-KV vs FP64: cos = %.7f (>= 0.999), max_abs = %.3e, %zu non-finite",
           res.cos, res.max_abs, res.nonfinite);
    {
        // Different fixed FP32 order than M2: both are judged against FP64.
        int mu = 0;
        size_t diff = 0;
        double e2max = 0, e3max = 0;
        for (size_t i = 0; i < size_t(R) * HD; ++i) {
            const int d = bf16_ulp(out.as<uint16_t>()[i], out2.as<uint16_t>()[i]);
            mu = std::max(mu, d);
            diff += d != 0;
            e3max = std::max(e3max, std::fabs(double(bf2f(out.as<uint16_t>()[i])) - ref[i]));
            e2max = std::max(e2max, std::fabs(double(bf2f(out2.as<uint16_t>()[i])) - ref[i]));
        }
        double mref = 0;
        for (double v : ref) mref = std::max(mref, std::fabs(v));
        const double ulp = std::ldexp(1.0, -7) * std::max(1.0, mref);
        report(e3max <= 1.25 * e2max + ulp, "split-KV max |err| vs FP64 %.3e <= 1.25x M2 attn_decode's %.3e + 1 ULP (%zu / %"
               PRIu64 " elements differ, max %d BF16 ULP)", e3max, e2max, diff, uint64_t(R) * HD, mu);
    }

    // R = 1 at pos0 + r vs the R-row step: selection + output 0-bit.
    size_t rbad = 0;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t ng1 = (pos0 + r + 1) / 4;
        Buf s1 = make_buf(uint64_t(ng1) * 4), l1 = make_buf(kQsaBudgetGroups * 4), c1 = make_buf(4), o1 = make_buf(HD * 2);
        st = step(pos0 + r, 1, r, s1, l1, c1, o1, kpool, vpool, ptb);
        if (!st.ok()) {
            report(false, "R = 1 step: %s", st.message.c_str());
            return res;
        }
        rbad += c1.as<uint32_t>()[0] != cnt.as<uint32_t>()[r];
        rbad += std::memcmp(l1.as<int>(), sel.as<int>() + size_t(r) * kQsaBudgetGroups, kQsaBudgetGroups * 4) != 0;
        rbad += std::memcmp(o1.as<uint16_t>(), out.as<uint16_t>() + size_t(r) * HD, HD * 2) != 0;
    }
    report(rbad == 0, "R = 1 at pos0 + r == R = %u rows: selection + attention output memcmp 0-bit (%zu diffs)", R, rbad);

    const uint64_t first_el = uint64_t(uint32_t(pt[0])) * kPageElems;
    const uint64_t last_off = (uint64_t(uint32_t(pt[npages - 1])) + 2) * kPageBytes;
    report(first_el > k4G, "ulong: every KV element offset >= %" PRIu64 " (> 2^32; byte offset >= %.3f GiB > 4 GiB), "
           "last page ends at %.3f GiB", first_el, double(first_el * 2) / double(1ull << 30),
           double(last_off) / double(1ull << 30));

    if (low_copy) {
        // The same KV at low addresses (dense small pool, identity page table) gives bit-identical attention.
        const uint64_t small_bytes = uint64_t(npages) * 2 * kPageBytes;
        Buf small = make_buf(small_bytes);
        std::vector<int> pts(npages);
        for (uint32_t i = 0; i < npages; ++i) {
            pts[i] = int(2 * i);
            std::memcpy(small.as<uint8_t>() + uint64_t(2 * i) * kPageBytes,
                        static_cast<uint8_t*>(big.host_ptr) + uint64_t(uint32_t(pt[i])) * kPageBytes, kPageBytes * 2);
        }
        Buf pts_b = make_buf(uint64_t(npages) * 4);
        std::memcpy(pts_b.as<int>(), pts.data(), size_t(npages) * 4);
        Buf sc3 = make_buf(uint64_t(R) * ng * 4), sel3 = make_buf(uint64_t(R) * kQsaBudgetGroups * 4), cnt3 = make_buf(R * 4);
        Buf out3 = make_buf(R * HD * 2);
        st = step(pos0, R, 0, sc3, sel3, cnt3, out3, small.at(0, small_bytes - kPageBytes),
                  small.at(kPageBytes, small_bytes - kPageBytes), pts_b);
        report(st.ok() && std::memcmp(out3.as<uint16_t>(), out.as<uint16_t>(), R * HD * 2) == 0,
               "pages beyond 4 GiB == same KV at low addresses (0-bit attention output)");
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("  [INFO] case wall time %.2f s (KV pool %.2f GiB virtual)\n", secs, double(big_bytes) / double(1ull << 30));
    res.ran = true;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        bool full = false;
        for (int i = 1; i < argc; ++i) full = full || std::strcmp(argv[i], "--test-1m") == 0;
        std::printf("=== dynamo Qwen4 M3 long-context decode test (tests/qwen4/test_qwen4_1m%s) ===\n",
                    full ? " --test-1m" : "");
        static Ctx ctx;
        g = &ctx;
        Status st = MetalDevice::create(&ctx.dev);
        if (!st.ok()) {
            std::printf("SKIP: no Metal 4 device (%s)\n", st.message.c_str());
            return 77;
        }
        std::string lib;
        st = load_qwen4_metallib(*ctx.dev, EngineConfig{}, &lib);
        if (st.ok()) st = MetalCommandStream::create(*ctx.dev, kMaxArgTableSlots, &ctx.stream);
        if (st.ok()) st = ctx.k.init(*ctx.dev);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Device: %s | metallib: %s\n", ctx.dev->caps().name.c_str(), lib.c_str());
        // This test exercises the M3 paths regardless of the rollback env flags.
        ctx.k.set_opts(Qwen4KernelOpts{});

        audit();
        run_case(6001, 4, true, true); // smoke: dense KV, needles, > 4 GiB pages, low-address twin
        if (full) {
            const CaseResult a = run_case(500000, 4, false, false);
            const CaseResult b = run_case(1048570, 4, false, false);
            std::printf("\n=== --test-1m metrics ===\n");
            std::printf("  t = 500,000   : cos %.7f  max_abs %.3e  non-finite %zu\n", a.cos, a.max_abs, a.nonfinite);
            std::printf("  t = 1,048,570 : cos %.7f  max_abs %.3e  non-finite %zu\n", b.cos, b.max_abs, b.nonfinite);
            report(a.ran && b.ran, "both 1M-class cases ran");
        }

        std::printf("\n=== summary: %d checks, %d failures, %d skipped ===\n", g_checks, g_failures, g_skips);
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        ctx.k = Qwen4Kernels{}; // release the kernels' internal scratch buffers while the device is alive
        ctx.stream.reset();
        ctx.dev.reset();
        return g_failures == 0 ? 0 : 1;
    }
}

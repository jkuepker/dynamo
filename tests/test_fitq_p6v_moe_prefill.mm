// tests/test_fitq_p6v_moe_prefill.mm — Phase V FITQ routed-MoE prefill (src/kernels/fitq_moe_prefill_p6v.*,
// shaders/common/dyn_fitq_moe_prefill_nax_p6v.metal): G0 checks + paired within-process ABBA benchmark.
//
// Geometry: Qwen4-35B-A3B MoE (E = 256 experts, top_k = 8, D = 2048, I = 512, rot_gu = 2048, rot_out = 128,
// σ_down,e block 256), random FITQ streams (every bit pattern decodes), random routing with dropped (-1) slots.
//   plan      : GPU parallel scan + bucket == the CPU fitq_build_moe_plan (sorted / row_expert / inv / offsets, 0-bit);
//               unified tile lists == the CPU adaptive-tile policy; indirect args.
//   accuracy  : p6v vs STRICT dyn_fitq_moe (rows-exact R <= 8 chunks at sampled token offsets, FP32 activations):
//               rel_l2 <= 5e-3 for the shipped configuration (Auto form, split gate_up) and the split gate_up + down
//               option, per single-code config (all 8 codes t2..t6, plain8; T = 512 and 4096), mixed t3..t6, all-8
//               mixed; ragged T, skewed routing (multi-tile experts), GELU-tanh + SiLU, explicit M32 / W8 forms and
//               tile policies; run-to-run determinism (0-bit); Phase B FitqKernels::moe_nax_gpu vs STRICT for reference.
//   bench     : paired ABBA (alternating order per cycle, cycle 0 dropped), GPU time per full routed-MoE call
//               (rot_in + plan + gate_up + rot_down + down + combine), T = 512 / 1024 / 2048 / 4096, codes mixed t3..t6
//               and all 8 codes. DYNAMO_P6V_BENCH_SWEEP=1 adds form / tile-policy / split variants.
//   profile   : (opt-in) cumulative per-stage GPU time + decode / NAX ablation (FitqMoePrefillP6vArgs::debug).
//
// Usage: test_fitq_p6v_moe_prefill [path/x.metallib] [plan|accuracy|bench|profile]. Exit 0 pass, 1 fail, 77 no
// Metal 4 / NAX device.

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>

#include "kernels/fitq_kernels.hpp"
#include "kernels/fitq_moe_prefill_p6v.hpp"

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
    FitqMoePrefillP6v                   p6v;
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

// =====================================================================================================================
// Fixture: Qwen4-35B-A3B routed-MoE geometry
// =====================================================================================================================
constexpr uint32_t E = 256, D = 2048, I = 512, TOPK = 8, TMAX = 4096;
constexpr uint64_t kSlot = 3ull << 20;  // per-expert weight slot: gate_up [1024, 2048] (<= 2 MiB) + down [2048, 512]
constexpr uint32_t kSrowPerE = 2 * I + D;  // fp16 s_row / out_signs entries per expert (gate_up 1024 + down 2048)

// Per-code trellis units (FITQ spec §2.1.1) — only the magnitude matters here.
const double kUnit[8] = {0.0209, 0.0209, 0.02089974470436573, 0.14546477794647217, 0.12019883841276169,
                         0.033017490059137344, 0.036778420209884644, 1.0};
const char* const kCodeName[8] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8"};

struct Fixture {
    Buf w, s_row, out_signs, sdn, sgu, x, wts, ids_uni, ids_skew, refs_gu, refs_dn;
    FitqExpertRef hg[E], hd[E];
    uint32_t mask_gu = 0, mask_dn = 0;
};
Fixture* g_fx = nullptr;

void make_ids(int32_t* ids, bool skew, uint64_t seed) {
    for (uint32_t t = 0; t < TMAX; ++t) {
        uint32_t chosen[TOPK];
        for (uint32_t j = 0; j < TOPK; ++j) {
            for (uint64_t k = 0;; ++k) {
                const uint64_t h = splitmix(seed + uint64_t(t) * 977 + j * 131 + k * 7919);
                // skew: slots 0..2 pick from 12 hot experts (multi-tile experts, BM = 32 runs + tails)
                const uint32_t e = (skew && j < 3) ? uint32_t(h % 12) * 21 : uint32_t(h % E);
                bool dup = false;
                for (uint32_t q = 0; q < j; ++q) dup = dup || chosen[q] == e;
                if (!dup) {
                    chosen[j] = e;
                    break;
                }
            }
            ids[t * TOPK + j] = int32_t(chosen[j]);
        }
    }
    // dropped slots (padding): never routed, inv = 0xFFFFFFFF, contribute 0 (STRICT only accepts -1, not ids >= E)
    ids[5 * TOPK + 3] = -1;
    ids[37 * TOPK + 0] = -1;
    ids[67 * TOPK + 1] = -1;
    ids[1500 * TOPK + 7] = -1;
}

Fixture& fx() {
    Fixture& f = *g_fx;
    if (f.w.mb.valid()) return f;
    f.w = make_buf(E * kSlot);
    fill_random(f.w.as<uint8_t>(), size_t(E * kSlot), 0xF17B6ull);
    f.s_row = make_buf(uint64_t(E) * kSrowPerE * 2);
    uint16_t* s = f.s_row.as<uint16_t>();
    for (uint32_t i = 0; i < E * kSrowPerE; ++i) {
        const uint64_t h = splitmix(0x5C06ull + i);
        s[i] = uint16_t(((13 + h % 3) << 10) | ((h >> 8) & 1023));  // positive normal [0.25, 2)
    }
    f.out_signs = make_buf(uint64_t(E) * kSrowPerE / 8);
    fill_random(f.out_signs.as<uint8_t>(), size_t(E) * kSrowPerE / 8, 0x51606ull);
    f.sdn = make_buf(uint64_t(E) * I / 8);
    fill_random(f.sdn.as<uint8_t>(), size_t(E) * I / 8, 0xD06ull);
    f.sgu = make_buf(D / 8);
    fill_random(f.sgu.as<uint8_t>(), D / 8, 0x606ull);
    f.x = make_buf(uint64_t(TMAX) * D * 2);
    for (uint32_t i = 0; i < TMAX * D; ++i)
        f.x.as<uint16_t>()[i] = f2bf(float(int(splitmix(0x3E6ull + i) % 2001) - 1000) / 300.0f);
    f.wts = make_buf(uint64_t(TMAX) * TOPK * 2);
    for (uint32_t i = 0; i < TMAX * TOPK; ++i)
        f.wts.as<uint16_t>()[i] = f2bf(0.1f + float(splitmix(0x3416ull + i) % 800) / 1000.0f);
    f.ids_uni = make_buf(uint64_t(TMAX) * TOPK * 4);
    f.ids_skew = make_buf(uint64_t(TMAX) * TOPK * 4);
    make_ids(f.ids_uni.as<int32_t>(), false, 0x1D6ull);
    make_ids(f.ids_skew.as<int32_t>(), true, 0x2D6ull);
    f.refs_gu = make_buf(E * sizeof(FitqExpertRef));
    f.refs_dn = make_buf(E * sizeof(FitqExpertRef));
    return f;
}

// Code assignment: gu_code(e), dn_code(e) in 0..7 (code-type index).
template <typename GU, typename DN> void set_codes(GU gu_code, DN dn_code) {
    Fixture& f = fx();
    f.mask_gu = f.mask_dn = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t cg = gu_code(e), cd = dn_code(e);
        const uint64_t srow0 = uint64_t(e) * kSrowPerE;
        FitqExpertRef g, d;
        g.streams = f.w.from(uint64_t(e) * kSlot).gpu_addr;
        g.s_row = f.s_row.from(srow0 * 2).gpu_addr;
        g.out_signs = f.out_signs.from(srow0 / 8).gpu_addr;
        g.unit = float(cg == 7 ? 1.0 / 4096.0 : double(float(kUnit[cg])) / 128.0);  // O(1) gate / up pre-activations
        g.ct = cg;
        d.streams = f.w.from(uint64_t(e) * kSlot + (2ull << 20)).gpu_addr;
        d.s_row = f.s_row.from((srow0 + 2 * I) * 2).gpu_addr;
        d.out_signs = f.out_signs.from((srow0 + 2 * I) / 8).gpu_addr;
        d.sign_in = f.sdn.from(uint64_t(e) * I / 8).gpu_addr;
        d.unit = float(kUnit[cd]);
        d.ct = cd;
        f.hg[e] = g;
        f.hd[e] = d;
        f.mask_gu |= 1u << cg;
        f.mask_dn |= 1u << cd;
    }
    std::memcpy(f.refs_gu.as<uint8_t>(), f.hg, sizeof f.hg);
    std::memcpy(f.refs_dn.as<uint8_t>(), f.hd, sizeof f.hd);
}

uint32_t hash_code(uint32_t e, uint64_t salt, uint32_t lo, uint32_t n) { return lo + uint32_t(splitmix(salt + e) % n); }
void codes_mixed() {  // t3..t6 (ct 2..6), independent gate_up / down choices
    set_codes([](uint32_t e) { return hash_code(e, 0xA1, 2, 5); }, [](uint32_t e) { return hash_code(e, 0xB2, 2, 5); });
}
void codes_all8() {  // every code t2..t6 + plain8
    set_codes([](uint32_t e) { return hash_code(e, 0xC3, 0, 8); }, [](uint32_t e) { return hash_code(e, 0xD4, 0, 8); });
}
void codes_single(uint32_t c) {
    set_codes([c](uint32_t) { return c; }, [c](uint32_t) { return c; });
}

// =====================================================================================================================
// Runners
// =====================================================================================================================
struct Ws {
    Buf base, p6v, strict;
};
Ws* g_ws = nullptr;
Ws& ws() {
    if (!g_ws->base.mb.valid()) {
        g_ws->base = make_buf(fitq_moe_workspace_bytes(TMAX, TOPK, D, I, E));
        g_ws->p6v = make_buf(fitq_moe_prefill_p6v_workspace_bytes(TMAX, TOPK, D, I, E));
        g_ws->strict = make_buf(fitq_moe_workspace_bytes(8, TOPK, D, I, E));
    }
    return *g_ws;
}

FitqMoePrefillP6vArgs p6v_args(uint32_t T, const Buf& ids, const Buf& out, FitqMoeActivation act) {
    Fixture& f = fx();
    FitqMoePrefillP6vArgs a;
    a.x = f.x.view();
    a.sign_gu = f.sgu.view();
    a.ids = ids.view();
    a.weights = f.wts.view();
    a.gate_up_refs = f.refs_gu.view();
    a.down_refs = f.refs_dn.view();
    a.out = out.view();
    a.workspace = ws().p6v.view();
    a.tokens = T;
    a.top_k = TOPK;
    a.n_experts = E;
    a.d_model = D;
    a.d_ff = I;
    a.rot_gu = 2048;
    a.act = act;
    return a;
}

Status enc_p6v(MetalCommandStream& s, const FitqMoePrefillP6vArgs& a, FitqMoePrefillP6vViews* v = nullptr) {
    return g_gpu->p6v.run(s, a, v);
}

Status enc_base(MetalCommandStream& s, uint32_t T, const Buf& ids, const Buf& out, FitqMoeActivation act) {
    Fixture& f = fx();
    FitqMoeNaxGpuArgs ga;
    ga.x = f.x.view();
    ga.sign_gu = f.sgu.view();
    ga.ids = ids.view();
    ga.weights = f.wts.view();
    ga.gate_up_refs = f.refs_gu.view();
    ga.down_refs = f.refs_dn.view();
    ga.out = out.view();
    ga.workspace = ws().base.view();
    ga.tokens = T;
    ga.top_k = TOPK;
    ga.n_experts = E;
    ga.d_model = D;
    ga.d_ff = I;
    ga.rot_gu = 2048;
    ga.ct_mask_gu = f.mask_gu;
    ga.ct_mask_dn = f.mask_dn;
    ga.act = act;
    return g_gpu->fk.moe_nax_gpu(s, ga);
}

// STRICT rows-exact reference (dyn_fitq_moe, FP32 x') for tokens [t0, t0 + 8) -> out rows t0.. (out [TMAX, D]).
Status enc_strict(MetalCommandStream& s, uint32_t t0, const Buf& ids, const Buf& out, FitqMoeActivation act) {
    Fixture& f = fx();
    FitqMoeRoutedArgs a;
    a.x = f.x.from(uint64_t(t0) * D * 2);
    a.sign_gu = f.sgu.view();
    a.ids = ids.from(uint64_t(t0) * TOPK * 4);
    a.weights = f.wts.from(uint64_t(t0) * TOPK * 2);
    a.gate_up_refs = f.refs_gu.view();
    a.down_refs = f.refs_dn.view();
    a.out = out.from(uint64_t(t0) * D * 2);
    a.workspace = ws().strict.view();
    a.host_gate_up = f.hg;
    a.host_down = f.hd;
    a.tokens = 8;
    a.top_k = TOPK;
    a.n_experts = E;
    a.d_model = D;
    a.d_ff = I;
    a.rot_gu = 2048;
    a.act = act;
    return g_gpu->fk.moe(s, a);
}

std::vector<uint32_t> sample_chunks(uint32_t T) {  // 8 chunks of 8 tokens spread over [0, T)
    std::vector<uint32_t> v;
    for (uint32_t k = 0; k < 8; ++k) v.push_back(uint32_t((uint64_t(T - 8) * k) / 7) & ~0u);
    return v;
}

struct Rel {
    double num = 0, den = 0, max_err = 0;
    size_t n = 0, nonfinite = 0;
    void add(double got, double ref) {
        ++n;
        if (!std::isfinite(got)) ++nonfinite;
        num += (got - ref) * (got - ref);
        den += ref * ref;
        max_err = std::max(max_err, std::fabs(got - ref));
    }
    double rel() const { return den > 0 ? std::sqrt(num / den) : std::sqrt(num); }
};

Rel compare_rows(const Buf& got, const Buf& ref, const std::vector<uint32_t>& chunks) {
    Rel r;
    for (uint32_t t0 : chunks)
        for (uint32_t t = t0; t < t0 + 8; ++t)
            for (uint32_t n = 0; n < D; ++n)
                r.add(bf2f(got.as<uint16_t>()[size_t(t) * D + n]), bf2f(ref.as<uint16_t>()[size_t(t) * D + n]));
    return r;
}

constexpr double kRelGate = 5e-3;  // Phase V acceptance: rel_l2 vs STRICT dyn_fitq_moe

// =====================================================================================================================
// plan: GPU scan + bucket vs CPU fitq_build_moe_plan; unified tile lists vs the CPU policy
// =====================================================================================================================
void test_plan() {
    std::printf("\n-- plan: parallel scan + bucket == CPU fitq_build_moe_plan (0-bit), unified adaptive tile lists\n");
    Fixture& f = fx();
    codes_all8();
    Buf out = make_buf(uint64_t(TMAX) * D * 2);
    struct Case {
        uint32_t T;
        bool skew;
        FitqMoePrefillP6vPolicy gu, dn;
    };
    const Case cases[] = {{9, false, {64, 16, 32}, {32, 16, 32}},     {40, false, {32, 16, 32}, {16, 0, 0}},
                          {512, false, {64, 16, 32}, {32, 0, 32}},    {1024, false, {64, 16, 32}, {64, 0, 0}},
                          {2048, true, {64, 16, 32}, {16, 16, 16}},   {4096, false, {64, 16, 32}, {32, 16, 32}}};
    for (const Case& c : cases) {
        const Buf& ids = c.skew ? f.ids_skew : f.ids_uni;
        FitqMoePrefillP6vArgs a = p6v_args(c.T, ids, out, FitqMoeActivation::SiluSwiglu);
        a.policy_gu = c.gu;
        a.policy_dn = c.dn;
        a.form_gu = c.gu.bm_main == 64 ? FitqMoePrefillP6vForm::W8 : FitqMoePrefillP6vForm::M32;
        a.form_dn = c.dn.bm_main == 64 ? FitqMoePrefillP6vForm::W8 : FitqMoePrefillP6vForm::M32;
        FitqMoePrefillP6vViews v;
        const Status st = run_frame([&](MetalCommandStream& s) { return enc_p6v(s, a, &v); });
        if (!st.ok()) {
            report(false, "plan T=%u: %s", c.T, st.message.c_str());
            return;
        }
        const uint32_t A = c.T * TOPK;
        std::vector<uint32_t> sorted(A), rexp(A), inv(A);
        std::vector<FitqMoeTile> tg(A), td(A);
        FitqMoePlan plan;
        fitq_build_moe_plan(ids.as<int32_t>(), c.T, TOPK, f.hg, f.hd, E, sorted.data(), rexp.data(), inv.data(), tg.data(),
                            td.data(), &plan);
        const uint32_t nv = plan.n_assign;
        bool ok = std::memcmp(v.sorted.host_ptr, sorted.data(), size_t(nv) * 4) == 0 &&
                  std::memcmp(v.row_expert.host_ptr, rexp.data(), size_t(nv) * 4) == 0 &&
                  std::memcmp(v.inv.host_ptr, inv.data(), size_t(A) * 4) == 0 &&
                  static_cast<const uint32_t*>(v.offsets.host_ptr)[E] == nv;
        // CPU twin of the unified adaptive tile lists
        std::vector<uint32_t> cnt(E, 0), off(E + 1, 0);
        for (uint32_t s = 0; s < nv; ++s) ++cnt[rexp[s]];
        for (uint32_t e = 0; e < E; ++e) off[e + 1] = off[e] + cnt[e];
        auto check_tiles = [&](const FitqMoePrefillP6vPolicy& pol, const BufferView& tv, uint32_t ind_count, uint32_t* n_out) {
            const uint32_t* t = static_cast<const uint32_t*>(tv.host_ptr);
            uint32_t k = 0;
            bool good = true;
            for (uint32_t e = 0; e < E; ++e) {
                for (uint32_t m0 = 0; m0 < cnt[e]; m0 += pol.bm_main) {
                    const uint32_t r = std::min(pol.bm_main, cnt[e] - m0);
                    const uint32_t bm = r <= pol.bm16_tail ? 16u : (r <= pol.bm32_tail ? 32u : pol.bm_main);
                    good = good && t[4 * k] == e && t[4 * k + 1] == off[e] + m0 && t[4 * k + 2] == r && t[4 * k + 3] == bm &&
                           r <= bm;
                    ++k;
                }
            }
            *n_out = k;
            return good && ind_count == k;
        };
        const uint32_t* ind = static_cast<const uint32_t*>(v.indirect.host_ptr);
        uint32_t ngu = 0, ndn = 0;
        const bool tok = check_tiles(c.gu, v.tiles_gu, ind[1], &ngu) && check_tiles(c.dn, v.tiles_dn, ind[4], &ndn) &&
                         ind[0] == 2 * I / 128 && ind[3] == D / 128 && ind[2] == 1 && ind[5] == 1;
        double pad_gu = 0, rows = 0;
        const uint32_t* tgv = static_cast<const uint32_t*>(v.tiles_gu.host_ptr);
        for (uint32_t k = 0; k < ngu; ++k) pad_gu += tgv[4 * k + 3], rows += tgv[4 * k + 2];
        report(ok && tok, "plan T=%4u %-7s gu {BM %u, 16<=%2u, 32<=%2u} dn {BM %u, 16<=%2u, 32<=%2u}: sorted/row_expert/inv/"
               "offsets %s (n_assign %u of %u); tiles gu %u dn %u %s (gate_up NAX row fill %.1f%%)", c.T,
               c.skew ? "skewed" : "uniform", c.gu.bm_main, c.gu.bm16_tail, c.gu.bm32_tail, c.dn.bm_main, c.dn.bm16_tail,
               c.dn.bm32_tail, ok ? "0-bit" : "MISMATCH", nv, A, ngu, ndn, tok ? "== CPU policy" : "MISMATCH",
               100.0 * rows / std::max(pad_gu, 1.0));
    }
}

// =====================================================================================================================
// accuracy: p6v vs STRICT dyn_fitq_moe (and vs Phase B moe_nax_gpu)
// =====================================================================================================================
void test_accuracy() {
    std::printf("\n-- accuracy: p6v vs STRICT dyn_fitq_moe (rel_l2 <= %.0e), every code, mixed codes, ragged T, skewed\n",
                kRelGate);
    Fixture& f = fx();
    Buf out_p = make_buf(uint64_t(TMAX) * D * 2), out_p2 = make_buf(uint64_t(TMAX) * D * 2),
        out_b = make_buf(uint64_t(TMAX) * D * 2), out_s = make_buf(uint64_t(TMAX) * D * 2);
    struct Case {
        const char* codes;
        int code;  // -1 mixed t3..t6, -2 all 8, else single code
        uint32_t T;
        bool skew;
        FitqMoeActivation act;
        FitqMoePrefillP6vPolicy pol;
        bool split_gu = true, split_dn = false;  // shipped default: split gate_up activations only
        FitqMoePrefillP6vForm form = FitqMoePrefillP6vForm::Auto;
        bool gated = true;
    };
    const FitqMoeActivation silu = FitqMoeActivation::SiluSwiglu, gelu = FitqMoeActivation::GeluTanh;
    const FitqMoePrefillP6vPolicy p32{32, 16, 32};
    const FitqMoePrefillP6vForm M32 = FitqMoePrefillP6vForm::M32, W8 = FitqMoePrefillP6vForm::W8;
    std::vector<Case> cases;
    // Gated set: the shipped configuration (Auto form, split gate_up) and the split gate_up + down option.
    auto both = [&](Case c) {
        cases.push_back(c);
        c.split_dn = true;
        cases.push_back(c);
    };
    for (int c = 0; c < 8; ++c) both({kCodeName[c], c, 512, false, silu, {}});
    for (int c = 0; c < 8; ++c) both({kCodeName[c], c, 4096, false, silu, {}});
    both({"mixed t3..t6", -1, 40, false, silu, {}});
    both({"mixed t3..t6", -1, 1024, false, silu, {}});
    both({"mixed t3..t6", -1, 2048, true, gelu, {}});
    both({"all 8 codes", -2, 9, false, silu, {}});
    both({"all 8 codes", -2, 512, false, gelu, {}});
    both({"all 8 codes", -2, 2048, true, silu, {}});
    both({"all 8 codes", -2, 4096, false, silu, {}});
    // Explicit forms / policies (incl. the task's literal BM-16 rule {16, 0, 0}).
    cases.push_back({"all 8 codes", -2, 1024, false, silu, {16, 0, 0}, true, false, M32});
    cases.push_back({"all 8 codes", -2, 1024, true, silu, p32, true, false, M32});
    cases.push_back({"all 8 codes", -2, 2048, true, gelu, {64, 16, 32}, true, false, W8});
    cases.push_back({"all 8 codes", -2, 40, false, silu, {64, 16, 32}, true, true, W8});
    // Error budget (report-only): single BF16 activations per stage (the Phase B operand format).
    cases.push_back({"all 8 codes", -2, 1024, false, silu, {}, false, false, FitqMoePrefillP6vForm::Auto, false});
    cases.push_back({"all 8 codes", -2, 1024, false, silu, {}, false, true, FitqMoePrefillP6vForm::Auto, false});
    auto form_name = [](FitqMoePrefillP6vForm fm) {
        switch (fm) {
            case FitqMoePrefillP6vForm::M32: return "M32";
            case FitqMoePrefillP6vForm::W8: return "W8";
            default: return "Auto";
        }
    };
    double worst = 0, worst_gu = 0;
    for (const Case& c : cases) {
        if (c.code >= 0) codes_single(uint32_t(c.code));
        else if (c.code == -1) codes_mixed();
        else codes_all8();
        const Buf& ids = c.skew ? f.ids_skew : f.ids_uni;
        FitqMoePrefillP6vArgs a = p6v_args(c.T, ids, out_p, c.act);
        a.policy_gu = c.pol;
        a.policy_dn = c.pol;
        a.split_gu = c.split_gu;
        a.split_dn = c.split_dn;
        a.form_gu = a.form_dn = c.form;
        const bool gated = c.gated;
        const std::vector<uint32_t> chunks = sample_chunks(c.T);
        Status st = run_frame([&](MetalCommandStream& s) { return enc_p6v(s, a); });
        if (st.ok()) {
            FitqMoePrefillP6vArgs a2 = a;
            a2.out = out_p2.view();
            st = run_frame([&](MetalCommandStream& s) { return enc_p6v(s, a2); });
        }
        if (st.ok()) st = run_frame([&](MetalCommandStream& s) { return enc_base(s, c.T, ids, out_b, c.act); });
        const FitqOpts saved = g_gpu->fk.opts();
        FitqOpts strict = saved;
        strict.nax = false;
        g_gpu->fk.set_opts(strict);
        for (uint32_t t0 : chunks) {
            if (!st.ok()) break;
            st = run_frame([&](MetalCommandStream& s) { return enc_strict(s, t0, ids, out_s, c.act); });
        }
        g_gpu->fk.set_opts(saved);
        if (!st.ok()) {
            report(false, "accuracy %s T=%u: %s", c.codes, c.T, st.message.c_str());
            return;
        }
        const bool det = std::memcmp(out_p.as<uint8_t>(), out_p2.as<uint8_t>(), size_t(c.T) * D * 2) == 0;
        const Rel rs = compare_rows(out_p, out_s, chunks);
        const Rel rb = compare_rows(out_b, out_s, chunks);
        const Rel rpb = compare_rows(out_p, out_b, chunks);
        char pol[48], what[320];
        if (c.form == FitqMoePrefillP6vForm::Auto) {
            std::snprintf(pol, sizeof pol, "-> %s", c.T * TOPK >= kFitqMoePrefillP6vW8MinRowsPerExpert * E ? "W8 BM 64" : "M32 BM 32");
        } else {
            std::snprintf(pol, sizeof pol, "BM %u/16<=%u/32<=%u", c.pol.bm_main, c.pol.bm16_tail, c.pol.bm32_tail);
        }
        std::snprintf(what, sizeof what,
                      "%-12s T=%4u %-7s %-10s %-4s %-17s split gu %d dn %d: p6v vs STRICT rel_l2 %.3e (max_err %.3e, "
                      "%zu pts); Phase B moe_nax_gpu vs STRICT %.3e; p6v vs Phase B %.3e; run-to-run %s",
                      c.codes, c.T, c.skew ? "skewed" : "uniform", c.act == gelu ? "GeluTanh" : "SiluSwiglu",
                      form_name(c.form), pol, int(c.split_gu), int(c.split_dn), rs.rel(), rs.max_err, rs.n, rb.rel(),
                      rpb.rel(), det ? "0-bit" : "DIFFERS");
        if (gated) {
            if (c.split_dn) worst = std::max(worst, rs.rel());
            else worst_gu = std::max(worst_gu, rs.rel());  // shipped default
            report(det && rs.nonfinite == 0 && rs.n > 0 && rs.rel() <= kRelGate, "%s", what);
        } else {
            report(det && rs.nonfinite == 0 && rs.n > 0, "[report-only, meets %.0e: %s] %s", kRelGate,
                   rs.rel() <= kRelGate ? "yes" : "NO", what);
        }
    }
    std::printf("  worst gated p6v vs STRICT rel_l2: shipped (split gate_up) %.3e, split gate_up + down %.3e (gate %.0e)\n",
                worst_gu, worst, kRelGate);
}

// =====================================================================================================================
// bench: paired ABBA within one process (alternating order, cycle 0 dropped)
// =====================================================================================================================
void test_bench() {
    std::printf("\n-- bench: paired ABBA, GPU us per full routed-MoE call (E=%u top_k=%u D=%u I=%u, uniform routing)\n", E,
                TOPK, D, I);
    Fixture& f = fx();
    Buf out = make_buf(uint64_t(TMAX) * D * 2);
    struct Var {
        const char* name;
        int kind;  // 0 Phase B moe_nax_gpu, 1 p6v
        FitqMoePrefillP6vPolicy pol;
        bool split = true;  // split gate_up activations
        FitqMoePrefillP6vForm form = FitqMoePrefillP6vForm::Auto;
        bool split_dn = false;
    };
    std::vector<Var> vars = {{"moe_nax_gpu", 0, {}}, {"p6v", 1, {}}};  // p6v = shipped defaults
    const char* sw = std::getenv("DYNAMO_P6V_BENCH_SWEEP");
    if (sw != nullptr && std::string(sw) == "1") {
        vars.push_back({"split_gu_dn", 1, {}, true, FitqMoePrefillP6vForm::Auto, true});
        vars.push_back({"m32", 1, {32, 16, 32}, true, FitqMoePrefillP6vForm::M32});
        vars.push_back({"w8", 1, {64, 16, 32}, true, FitqMoePrefillP6vForm::W8});
        vars.push_back({"m32_bm16rule", 1, {16, 0, 0}, true, FitqMoePrefillP6vForm::M32});
        vars.push_back({"nosplit", 1, {}, false});
    }
    constexpr uint32_t kReps = 3, kCycles = 9;
    const uint32_t Ts[] = {512, 1024, 2048, 4096};
    for (int mix = 0; mix < 2; ++mix) {
        if (mix == 0) codes_mixed();
        else codes_all8();
        for (uint32_t T : Ts) {
            std::vector<std::vector<double>> us(vars.size());
            for (uint32_t cyc = 0; cyc < kCycles; ++cyc) {
                for (size_t q = 0; q < vars.size(); ++q) {
                    const size_t vi = (cyc & 1) ? vars.size() - 1 - q : q;  // A B | B A | A B ...
                    const Var& v = vars[vi];
                    const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                        for (uint32_t r = 0; r < kReps; ++r) {
                            Status e;
                            if (v.kind == 0) {
                                e = enc_base(s, T, f.ids_uni, out, FitqMoeActivation::SiluSwiglu);
                            } else {
                                FitqMoePrefillP6vArgs a = p6v_args(T, f.ids_uni, out, FitqMoeActivation::SiluSwiglu);
                                a.policy_gu = v.pol;
                                a.policy_dn = v.pol;
                                a.split_gu = v.split;
                                a.split_dn = v.split && v.split_dn;
                                a.form_gu = a.form_dn = v.form;
                                e = enc_p6v(s, a);
                            }
                            if (!e.ok()) return e;
                            s.stage_barrier(StageBarrier::DispatchToDispatch);
                        }
                        return Status::Ok();
                    });
                    if (!st.ok()) {
                        report(false, "bench %s T=%u: %s", v.name, T, st.message.c_str());
                        return;
                    }
                    if (cyc > 0) us[vi].push_back(g_gpu->stream->last_gpu_duration_us() / kReps);
                }
            }
            std::printf("[bench p6v] %-12s T=%4u", mix == 0 ? "mixed t3..t6" : "all 8 codes", T);
            std::vector<double> med(vars.size());
            for (size_t vi = 0; vi < vars.size(); ++vi) {
                std::vector<double> t = us[vi];
                std::sort(t.begin(), t.end());
                med[vi] = t[t.size() / 2];
                std::printf("  %s %9.1f us", vars[vi].name, med[vi]);
            }
            for (size_t vi = 1; vi < vars.size(); ++vi) {
                std::vector<double> ratio;
                for (size_t c = 0; c < us[0].size(); ++c) ratio.push_back(us[0][c] / us[vi][c]);
                std::sort(ratio.begin(), ratio.end());
                std::printf("  | %s speedup %.3fx (paired median, min %.3fx max %.3fx, n=%zu)", vars[vi].name,
                            ratio[ratio.size() / 2], ratio.front(), ratio.back(), ratio.size());
            }
            std::printf("\n");
        }
    }
}

// =====================================================================================================================
// profile (opt-in: `test_fitq_p6v_moe_prefill profile`): cumulative stage times + decode / NAX ablation
// =====================================================================================================================
void test_profile() {
    std::printf("\n-- profile: cumulative GPU us per stage (median of 6 after warm-up), mixed t3..t6, uniform routing, "
                "split gate_up + down\n");
    Fixture& f = fx();
    codes_mixed();
    Buf out = make_buf(uint64_t(TMAX) * D * 2);
    constexpr uint32_t kReps = 3;
    FitqMoePrefillP6vForm form = FitqMoePrefillP6vForm::M32;
    auto time_us = [&](uint32_t T, FitqMoePrefillP6vPolicy pol, bool split, uint32_t debug) -> double {
        std::vector<double> v;
        for (int it = 0; it < 7; ++it) {
            const Status st = run_frame([&](MetalCommandStream& s) -> Status {
                for (uint32_t r = 0; r < kReps; ++r) {
                    FitqMoePrefillP6vArgs a = p6v_args(T, f.ids_uni, out, FitqMoeActivation::SiluSwiglu);
                    a.policy_gu = a.policy_dn = pol;
                    a.split_gu = a.split_dn = split;
                    a.form_gu = a.form_dn = form;
                    a.debug = debug;
                    const Status e = enc_p6v(s, a);
                    if (!e.ok()) return e;
                    s.stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            });
            if (!st.ok()) return -1.0;
            if (it > 0) v.push_back(g_gpu->stream->last_gpu_duration_us() / kReps);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const char* stage_name[7] = {"full", "rot+scan", "+bucket", "+gather", "+gate_up", "+rot_down", "+down"};
    static const char* const kForm[2] = {"M32", "W8"};
    for (uint32_t k = 0; k < 2; ++k) {
        MetalPipeline mg, md;
        const std::string sf = k == 0 ? "m32" : "w8";
        g_gpu->dev->get_pipeline("dyn_fitq_moe_prefill_nax_gu_" + sf + "_p6v", &mg);
        g_gpu->dev->get_pipeline("dyn_fitq_moe_prefill_nax_dn_" + sf + "_p6v", &md);
        std::printf("[profile] form %-3s maxTotalThreadsPerThreadgroup gu %u dn %u\n", kForm[k],
                    mg.max_threads_per_threadgroup, md.max_threads_per_threadgroup);
    }
    for (uint32_t T : {1024u, 4096u}) {
        for (uint32_t k = 0; k < 2; ++k) {
            form = static_cast<FitqMoePrefillP6vForm>(k);
            const FitqMoePrefillP6vPolicy pol = k == 1 ? FitqMoePrefillP6vPolicy{64, 16, 32} : FitqMoePrefillP6vPolicy{32, 16, 32};
            std::printf("[profile] T=%4u %-3s:", T, kForm[k]);
            for (uint32_t stop : {1u, 2u, 3u, 4u, 5u, 6u, 0u}) {
                std::printf(" %s %.0f", stage_name[stop], time_us(T, pol, true, stop << 8));
            }
            std::printf(" | GEMMs: split %.0f nosplit %.0f skipNAX %.0f skipDecode %.0f skipBoth %.0f\n",
                        time_us(T, pol, true, 0), time_us(T, pol, false, 0), time_us(T, pol, true, 1),
                        time_us(T, pol, true, 2), time_us(T, pol, true, 3));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::printf("=== dynamo Phase V FITQ MoE prefill (tests/test_fitq_p6v_moe_prefill) ===\n");
        Gpu gpu;
        g_gpu = &gpu;
        Fixture fixture;
        g_fx = &fixture;
        Ws wsp;
        g_ws = &wsp;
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
        if (st.ok()) st = gpu.p6v.init(*gpu.dev, &gpu.fk);
        if (!st.ok()) {
            std::fprintf(stderr, "FAIL: setup: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Device: %s | metallib: %s | p6v enabled (env): %d\n", gpu.dev->caps().name.c_str(), path.c_str(),
                    int(fitq_moe_prefill_p6v_enabled()));
        std::printf("Workspace @ T=%u: p6v %.1f MiB, Phase B moe_nax_gpu %.1f MiB\n", TMAX,
                    double(fitq_moe_prefill_p6v_workspace_bytes(TMAX, TOPK, D, I, E)) / 1048576.0,
                    double(fitq_moe_workspace_bytes(TMAX, TOPK, D, I, E)) / 1048576.0);
        struct T {
            const char* name;
            void (*fn)();
        };
        const T tests[] = {{"plan", test_plan}, {"accuracy", test_accuracy}, {"bench", test_bench},
                           {"profile", test_profile}};
        int ran = 0;
        for (const T& t : tests) {
            if (only != nullptr ? std::strcmp(only, t.name) != 0 : std::strcmp(t.name, "profile") == 0) continue;
            t.fn();
            ++ran;
        }
        if (ran == 0) report(false, "no test matched '%s'", only ? only : "");
        std::printf("\n=== p6v summary: %d checks, %d failures ===\n", g_checks, g_failures);
        g_gpu = nullptr;
        g_fx = nullptr;
        g_ws = nullptr;
        if (g_checks == 0 && (only == nullptr || (std::strcmp(only, "bench") != 0 && std::strcmp(only, "profile") != 0))) {
            std::printf("FAILED (no checks ran)\n");
            return 1;
        }
        std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
        return g_failures == 0 ? 0 : 1;
    }
}

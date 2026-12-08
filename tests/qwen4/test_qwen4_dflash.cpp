// tests/qwen4/test_qwen4_dflash.cpp — P6 Phase B DFlash2 / Tier-0 cascade suite (spec §2.4.5, §2.5, §5.3 P1c).
//
// CPU sections (always run; `--gpu` is accepted and ignored by them):
//   a. philox_kat: Philox4x32-10 vs the Random123 published known-answer vectors; Mode B uniform range.
//   b. mode_b_chi2 (P1c): 10^6 independent single-position Mode B trials per case; the emitted token must follow the
//      target p (chi^2 goodness of fit, bins with expected < 5 merged, p-value >= 1e-3):
//        (1) DFlash2 sparse 16-candidate q passed only as (cand_id[16], q_prob[16]) with candidates inside and
//            outside p's support and p mass outside the candidates; (2) point-mass suffix q, incl. p(d) = 0 (the
//            residual never emits d); (3) dense q (M3 MTP style); k = 3 multi-position (marginal of tokens[0] and
//            tokens[i] conditional on i accepted drafts); negative controls prove the harness rejects a wrong p.
//   c. sparse_dense_bitwise: sparse-scatter residual == dense-q residual (memcmp, identical double sums) and
//      identical mode_b_verify outcomes for both representations (also point mass == dense one-hot).
//   d. sparse_missing_probs: T > 0 DFlash2 without the retained candidate probabilities -> Unsupported; invalid
//      sparse tables / drafts outside q's support -> InvalidArgument.
//   e. target_probs: target_probs_from_logits sums to 1, matches the top-k / top-p / min-p oracle (filtered ids
//      exactly 0), applies logit_bias.
//   f. cascade_policy: SuffixCascade tier selection, stop-id truncation, max_k clamp, suffix rollback flag,
//      hysteresis cooldown wake-up and telemetry counters; env_flag_set.
// DFlash2 drafter sections:
//   g. df2_config: staged RadixArk config contract (5 layers, SWA 2048, conv k=2 g=16, selector 256 / top-16,
//      plain-w norm) + structural rejections.
//   h. df2_pairing: strict target config_sha256 pairing (BF16 keyed / unkeyed, FITQ meta), staged assets.
//   i. df2_select: top-16 candidate selector, T = 0 argmax, T > 0 retained (id, q) pairs -> sparse Mode B.
//   j. df2_gpu_tiny (P1a drafter-level): GPU vs CPU reference, rows-exact ingest (1-row == chunked), block
//      determinism, rollback / hole semantics, unfused AttnNext tap store bit copy.
//   k. df2_gpu_fitq_asset: staged BF16 + FITQ 6.00 bpw drafters load, ingest + block, FITQ ~ BF16.

#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_spec_cascade.hpp"
#include "models/qwen4/qwen4_dflash.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/fitq_container.hpp"

#include "qwen4_df_fixture.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

constexpr uint64_t kTrials    = 1000000; // P1c: 10^6 draws per case
constexpr double   kMinPValue = 1e-3;

// ---------------------------------------------------------------------------------------------------------
// Statistics helpers
// ---------------------------------------------------------------------------------------------------------
uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double u53(std::mt19937_64& g) { return double(g() >> 11) * 0x1p-53; }

// Regularized upper incomplete gamma Q(a, x) (series for x < a + 1, Lentz continued fraction otherwise).
double gamma_q(double a, double x) {
    if (!(x > 0.0)) return 1.0;
    const double lg = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 100000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
        }
        const double P = sum * std::exp(-x + a * std::log(x) - lg);
        return std::max(0.0, 1.0 - P);
    }
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / kTiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 100000; ++i) {
        const double an = -double(i) * (double(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) d = kTiny;
        c = b + an / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return std::exp(-x + a * std::log(x) - lg) * h;
}

struct Chi2 {
    double   stat           = 0.0;
    double   pvalue         = 1.0;
    uint32_t dof            = 0;
    uint64_t zero_bin_hits  = 0; // observations in bins with expected probability exactly 0
    uint64_t n              = 0;
};

// Goodness of fit of `obs` against `prob` (normalized here). Bins with prob == 0 are excluded from the statistic
// and their observations reported in zero_bin_hits (must be 0). Consecutive (ascending id) bins are merged until
// the expected count is >= 5; a trailing remainder merges into the last bin.
Chi2 chi2_gof(const std::vector<uint64_t>& obs, const std::vector<double>& prob) {
    Chi2 r{};
    double psum = 0.0;
    for (double p : prob) psum += p;
    for (uint64_t o : obs) r.n += o;
    std::vector<double> e_bins, o_bins;
    double e_acc = 0.0, o_acc = 0.0;
    bool open = false;
    for (size_t i = 0; i < obs.size(); ++i) {
        if (!(prob[i] > 0.0)) {
            r.zero_bin_hits += obs[i];
            continue;
        }
        e_acc += double(r.n) * prob[i] / psum;
        o_acc += double(obs[i]);
        open = true;
        if (e_acc >= 5.0) {
            e_bins.push_back(e_acc);
            o_bins.push_back(o_acc);
            e_acc = o_acc = 0.0;
            open = false;
        }
    }
    if (open) {
        if (e_bins.empty()) {
            e_bins.push_back(e_acc);
            o_bins.push_back(o_acc);
        } else {
            e_bins.back() += e_acc;
            o_bins.back() += o_acc;
        }
    }
    for (size_t b = 0; b < e_bins.size(); ++b) {
        const double d = o_bins[b] - e_bins[b];
        r.stat += d * d / e_bins[b];
    }
    r.dof = e_bins.size() > 1 ? uint32_t(e_bins.size() - 1) : 0u;
    r.pvalue = r.dof == 0 ? 1.0 : gamma_q(0.5 * double(r.dof), 0.5 * r.stat);
    return r;
}

std::vector<double> to_double(const float* p, uint32_t V) { return std::vector<double>(p, p + V); }

int32_t draw_index(const double* w, size_t n, double u) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += w[i];
    const double t = u * s;
    double acc = 0.0;
    int32_t last = -1;
    for (size_t i = 0; i < n; ++i) {
        if (!(w[i] > 0.0)) continue;
        acc += w[i];
        last = int32_t(i);
        if (acc > t) return last;
    }
    return last;
}

// Normalized float probabilities from positive double weights (float(w / sum)).
std::vector<float> normalize_f(const std::vector<double>& w) {
    double s = 0.0;
    for (double x : w) s += x;
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = float(w[i] / s);
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// a. Philox known-answer tests
// ---------------------------------------------------------------------------------------------------------
void section_philox_kat() {
    struct Kat {
        uint32_t ctr[4];
        uint32_t key[2];
        uint32_t expect[4];
    };
    const Kat kats[] = {
        {{0u, 0u, 0u, 0u}, {0u, 0u}, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
        {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
         {0xffffffffu, 0xffffffffu},
         {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
        {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
         {0xa4093822u, 0x299f31d0u},
         {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
    };
    int ok = 0;
    for (const Kat& k : kats) {
        Philox4 c{};
        for (int j = 0; j < 4; ++j) c.v[j] = k.ctr[j];
        const Philox4 r = philox4x32_10(c, k.key[0], k.key[1]);
        const bool eq = std::memcmp(r.v, k.expect, sizeof(r.v)) == 0;
        CHECK(eq);
        if (!eq) {
            std::fprintf(stderr, "  philox got {%08x %08x %08x %08x}\n", r.v[0], r.v[1], r.v[2], r.v[3]);
        } else {
            ++ok;
        }
    }
    // Mode B uniform: [0, 1), deterministic, purpose / position / seed separate the streams.
    bool in_range = true;
    double mean = 0.0;
    constexpr uint32_t kN = 200000;
    for (uint32_t i = 0; i < kN; ++i) {
        const double u = mode_b_uniform(0x0123456789ABCDEFULL, i, ModeBPurpose(1u + i % 3u));
        in_range = in_range && u >= 0.0 && u < 1.0;
        mean += u;
    }
    mean /= kN;
    CHECK(in_range);
    CHECK(std::fabs(mean - 0.5) < 5.0 * std::sqrt(1.0 / 12.0 / kN));
    const double a = mode_b_uniform(7, 100, ModeBPurpose::Accept);
    CHECK(a == mode_b_uniform(7, 100, ModeBPurpose::Accept));
    CHECK(a != mode_b_uniform(7, 100, ModeBPurpose::Residual));
    CHECK(a != mode_b_uniform(7, 101, ModeBPurpose::Accept));
    CHECK(a != mode_b_uniform(7ULL | (1ULL << 40), 100, ModeBPurpose::Accept)); // seed high word is keyed
    // The 53-bit uniform is built from words 0 and 1 of Philox((pos, purpose, 0, 0), (seed lo, seed hi)).
    Philox4 c{};
    c.v[0] = 100u;
    c.v[1] = 3u;
    const Philox4 r = philox4x32_10(c, 0x89ABCDEFu, 0x01234567u);
    const double ue = double((uint64_t(r.v[0] >> 5) << 26) | uint64_t(r.v[1] >> 6)) * 0x1p-53;
    CHECK(ue == mode_b_uniform(0x0123456789ABCDEFULL, 100u, ModeBPurpose::Bonus));
    std::printf("[a] philox_kat: %d/3 Random123 KAT vectors match, uniform mean %.5f\n", ok, mean);
}

// ---------------------------------------------------------------------------------------------------------
// b. mode_b_chi2 (P1c)
// ---------------------------------------------------------------------------------------------------------
struct K1Run {
    std::vector<uint64_t> counts;
    uint64_t accepted = 0;
    uint64_t errors   = 0;
};

// k = 1 Mode B trials: d ~ draw(gen) (an mt19937_64 stream independent of Philox), per-trial Philox seed.
template <class DrawFn>
K1Run run_k1(const std::vector<float>& p, const DraftQ& q, DrawFn draw, uint64_t base_seed) {
    const uint32_t V = uint32_t(p.size());
    K1Run r;
    r.counts.assign(V, 0);
    std::mt19937_64 gen(base_seed ^ 0xA5A5A5A5DEADBEEFULL);
    std::vector<float> scratch(V);
    // [k + 1 = 2, V]: row 0 = p (the position under test), row 1 = uniform bonus row (only reached on accept).
    std::vector<float> prow(size_t(2) * V, 1.0f / float(V));
    std::copy(p.begin(), p.end(), prow.begin());
    for (uint64_t t = 0; t < kTrials; ++t) {
        const int32_t d = draw(gen);
        ModeBOutcome o;
        const Status s = mode_b_verify(prow.data(), V, &d, 1, &q, splitmix64(base_seed + t), uint32_t(t % 4093u),
                                       &scratch, &o);
        if (!s.ok() || o.count != o.accepted + 1 || o.tokens[0] < 0 || uint32_t(o.tokens[0]) >= V ||
            (o.accepted == 1 && o.tokens[0] != d)) {
            if (r.errors++ == 0) std::fprintf(stderr, "  mode_b_verify: %s (count %u)\n", s.message.c_str(), o.count);
            continue;
        }
        ++r.counts[size_t(o.tokens[0])];
        r.accepted += o.accepted;
    }
    return r;
}

// Accept-rate check: P(accept) = sum_d min(p(d), q(d)) (5 sigma binomial band).
void check_accept_rate(const char* name, uint64_t accepted, double expect) {
    const double rate = double(accepted) / double(kTrials);
    const double sd   = std::sqrt(std::max(expect * (1.0 - expect), 1e-12) / double(kTrials));
    const bool ok = std::fabs(rate - expect) <= 5.0 * sd + 1e-9;
    CHECK(ok);
    if (!ok) std::fprintf(stderr, "  %s: accept rate %.6f vs expected %.6f\n", name, rate, expect);
}

void report_chi2(const char* name, const Chi2& c) {
    CHECK(c.pvalue >= kMinPValue);
    CHECK(c.zero_bin_hits == 0);
    std::printf("    %-44s chi2 %9.2f dof %3u p-value %.4f zero-bin hits %llu\n", name, c.stat, c.dof, c.pvalue,
                static_cast<unsigned long long>(c.zero_bin_hits));
}

void section_mode_b_chi2() {
    const auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 setup(20261206);
    std::uniform_real_distribution<double> uw(0.05, 1.0);

    // ---- (1) DFlash2 sparse 16-candidate q, V = 64 -----------------------------------------------------------
    {
        constexpr uint32_t V = 64;
        // p: support = ids 0..47 (ids 48..63 have p = 0 -- e.g. removed by the target's filter).
        std::vector<double> pw(V, 0.0);
        for (uint32_t i = 0; i < 48; ++i) pw[i] = uw(setup);
        const std::vector<float> p = normalize_f(pw);
        // 16 candidates: 10 inside p's support, 6 outside (p = 0); 38 support ids carry p mass outside the 16.
        const int32_t cand[16] = {3, 50, 7, 11, 58, 19, 23, 61, 29, 31, 48, 37, 41, 55, 45, 2};
        std::vector<double> qw(16);
        for (uint32_t c = 0; c < 16; ++c) qw[c] = 0.25 + uw(setup); // non-trivial mass on all 16
        const std::vector<float> qp = normalize_f(qw);
        double qmass_out = 0.0;
        for (uint32_t c = 0; c < 16; ++c) qmass_out += p[uint32_t(cand[c])] == 0.0f ? double(qp[c]) : 0.0;
        DraftQ q{};
        q.kind       = DraftQ::Kind::Sparse;
        q.cand_ids   = cand;
        q.cand_probs = qp.data();
        q.n_cand     = 16;
        const std::vector<double> qd(qp.begin(), qp.end());
        K1Run r = run_k1(p, q, [&](std::mt19937_64& g) { return cand[draw_index(qd.data(), 16, u53(g))]; }, 1000);
        CHECK(r.errors == 0);
        double acc = 0.0;
        for (uint32_t c = 0; c < 16; ++c) acc += std::min(double(p[uint32_t(cand[c])]), double(qp[c]));
        check_accept_rate("sparse16", r.accepted, acc);
        const Chi2 c = chi2_gof(r.counts, to_double(p.data(), V));
        std::printf("  [b1] sparse q (16 cand, %.0f%% q mass on p = 0 ids), accept %.4f\n", 100.0 * qmass_out,
                    double(r.accepted) / double(kTrials));
        report_chi2("sparse16 tokens[0] ~ p", c);

        // Negative controls: the same samples must FAIL against a wrong target (harness power).
        std::vector<double> wrong = to_double(p.data(), V);
        const size_t imax = size_t(std::max_element(wrong.begin(), wrong.end()) - wrong.begin());
        const double shift = 0.1 * wrong[imax];
        wrong[imax] -= shift;
        wrong[(imax + 1) % 48] += shift;
        const Chi2 neg = chi2_gof(r.counts, wrong);
        CHECK(neg.pvalue < kMinPValue);
        std::vector<double> qdense(V, 0.0); // ... and against q itself (an "always accept" sampler's law)
        for (uint32_t ci = 0; ci < 16; ++ci) qdense[uint32_t(cand[ci])] = qd[ci];
        const Chi2 neg_q = chi2_gof(r.counts, qdense);
        CHECK(neg_q.pvalue < kMinPValue);
        std::printf("    negative controls: perturbed p p-value %.3g, q p-value %.3g (both must be < 1e-3)\n",
                    neg.pvalue, neg_q.pvalue);
    }

    // ---- (2) point-mass suffix q ----------------------------------------------------------------------------
    {
        constexpr uint32_t V = 64;
        std::vector<double> pw(V, 0.0);
        for (uint32_t i = 0; i < V; ++i) pw[i] = (i % 5 == 4) ? 0.0 : uw(setup);
        pw[10] = 6.0; // a likely draft: p(d) ~ 0.2
        const std::vector<float> p = normalize_f(pw);
        DraftQ q{}; // PointMass
        // (2a) p(d) > 0
        {
            const int32_t d = 10;
            K1Run r = run_k1(p, q, [&](std::mt19937_64&) { return d; }, 2000);
            CHECK(r.errors == 0);
            check_accept_rate("pointmass", r.accepted, double(p[10]));
            std::printf("  [b2] point-mass q, p(d) = %.4f, accept %.4f\n", double(p[10]),
                        double(r.accepted) / double(kTrials));
            report_chi2("point-mass tokens[0] ~ p", chi2_gof(r.counts, to_double(p.data(), V)));
        }
        // (2b) p(d) = 0: always rejected, the residual must never emit d.
        {
            const int32_t d = 14; // 14 % 5 == 4 -> p = 0
            CHECK(p[14] == 0.0f);
            K1Run r = run_k1(p, q, [&](std::mt19937_64&) { return d; }, 3000);
            CHECK(r.errors == 0);
            CHECK(r.accepted == 0);
            CHECK(r.counts[14] == 0);
            std::printf("  [b2] point-mass q, p(d) = 0: accepted %llu, emitted d %llu times\n",
                        static_cast<unsigned long long>(r.accepted), static_cast<unsigned long long>(r.counts[14]));
            report_chi2("point-mass p(d)=0 tokens[0] ~ p", chi2_gof(r.counts, to_double(p.data(), V)));
        }
    }

    // ---- (3) dense q (M3 MTP style) -------------------------------------------------------------------------
    {
        constexpr uint32_t V = 64;
        std::vector<double> pw(V, 0.0), qw(V, 0.0);
        for (uint32_t i = 0; i < V; ++i) {
            pw[i] = (i % 7 == 0) ? 0.0 : uw(setup);
            qw[i] = (i % 3 == 0) ? 0.0 : uw(setup) * uw(setup);
        }
        const std::vector<float> p = normalize_f(pw), qv = normalize_f(qw);
        DraftQ q{};
        q.kind  = DraftQ::Kind::Dense;
        q.dense = qv.data();
        const std::vector<double> qd(qv.begin(), qv.end());
        K1Run r = run_k1(p, q, [&](std::mt19937_64& g) { return draw_index(qd.data(), V, u53(g)); }, 4000);
        CHECK(r.errors == 0);
        double acc = 0.0;
        for (uint32_t i = 0; i < V; ++i) acc += std::min(double(p[i]), double(qv[i]));
        check_accept_rate("dense", r.accepted, acc);
        std::printf("  [b3] dense q, accept %.4f\n", double(r.accepted) / double(kTrials));
        report_chi2("dense tokens[0] ~ p", chi2_gof(r.counts, to_double(p.data(), V)));
    }

    // ---- (4) k = 3 multi-position: sparse, dense, point-mass q; marginal + conditionals --------------------
    {
        constexpr uint32_t V = 48;
        constexpr uint32_t K = 3;
        std::vector<float> prow(size_t(K + 1) * V);
        std::vector<std::vector<float>> rows(K + 1);
        for (uint32_t r = 0; r <= K; ++r) {
            std::vector<double> w(V, 0.0);
            for (uint32_t i = 0; i < V; ++i) w[i] = ((i + r) % 6 == 0) ? 0.0 : uw(setup);
            w[5] += 3.0; // the point-mass draft of row 2 is likely
            rows[r] = normalize_f(w);
            std::copy(rows[r].begin(), rows[r].end(), prow.begin() + size_t(r) * V);
        }
        const int32_t cand0[16] = {1, 4, 6, 9, 12, 13, 17, 18, 20, 25, 30, 33, 36, 40, 44, 47};
        std::vector<double> q0w(16);
        for (auto& x : q0w) x = uw(setup);
        const std::vector<float> q0 = normalize_f(q0w);
        std::vector<double> q1w(V, 0.0);
        for (uint32_t i = 0; i < V; ++i) q1w[i] = (i % 4 == 1) ? 0.0 : uw(setup);
        const std::vector<float> q1 = normalize_f(q1w);
        DraftQ qs[K]{};
        qs[0].kind = DraftQ::Kind::Sparse;
        qs[0].cand_ids = cand0;
        qs[0].cand_probs = q0.data();
        qs[0].n_cand = 16;
        qs[1].kind = DraftQ::Kind::Dense;
        qs[1].dense = q1.data();
        qs[2].kind = DraftQ::Kind::PointMass;
        const std::vector<double> q0d(q0.begin(), q0.end()), q1d(q1.begin(), q1.end());

        std::vector<std::vector<uint64_t>> cnt(K + 1, std::vector<uint64_t>(V, 0));
        std::vector<uint64_t> n_acc(K + 1, 0);
        uint64_t errors = 0;
        std::mt19937_64 gen(5000);
        std::vector<float> scratch(V);
        for (uint64_t t = 0; t < kTrials; ++t) {
            int32_t d[K];
            d[0] = cand0[draw_index(q0d.data(), 16, u53(gen))];
            d[1] = draw_index(q1d.data(), V, u53(gen));
            d[2] = 5;
            ModeBOutcome o;
            const Status s = mode_b_verify(prow.data(), V, d, K, qs, splitmix64(5000 + t), uint32_t(t % 3001u),
                                           &scratch, &o);
            if (!s.ok() || o.count != o.accepted + 1 || o.accepted > K) {
                if (errors++ == 0) std::fprintf(stderr, "  k3 mode_b_verify: %s\n", s.message.c_str());
                continue;
            }
            for (uint32_t i = 0; i < o.accepted; ++i) {
                if (o.tokens[i] != d[i]) ++errors; // accepted prefix == drafts
            }
            ++n_acc[o.accepted];
            // tokens[i] is emitted iff i drafts were accepted before it (accepted >= i).
            for (uint32_t i = 0; i < o.count; ++i) ++cnt[i][size_t(o.tokens[i])];
        }
        CHECK(errors == 0);
        std::printf("  [b4] k = 3 (sparse, dense, point-mass q): accepted histogram {%llu, %llu, %llu, %llu}\n",
                    static_cast<unsigned long long>(n_acc[0]), static_cast<unsigned long long>(n_acc[1]),
                    static_cast<unsigned long long>(n_acc[2]), static_cast<unsigned long long>(n_acc[3]));
        static const char* kNames[K + 1] = {"k3 tokens[0] ~ p_0 (marginal)", "k3 tokens[1] ~ p_1 | accepted >= 1",
                                            "k3 tokens[2] ~ p_2 | accepted >= 2", "k3 tokens[3] ~ p_3 | accepted = 3"};
        for (uint32_t i = 0; i <= K; ++i) {
            uint64_t n = 0;
            for (uint64_t c : cnt[i]) n += c;
            if (i <= 1) CHECK(n >= 100000); // the required conditional must be well populated
            if (n < 20000) {
                std::printf("    %-44s skipped (only %llu samples)\n", kNames[i], static_cast<unsigned long long>(n));
                continue;
            }
            report_chi2(kNames[i], chi2_gof(cnt[i], to_double(rows[i].data(), V)));
        }
        // Negative control: tokens[1] | accepted >= 1 against p_0 instead of p_1 must fail.
        const Chi2 neg = chi2_gof(cnt[1], to_double(rows[0].data(), V));
        CHECK(neg.pvalue < kMinPValue);
        std::printf("    negative control: tokens[1] vs p_0 p-value %.3g (must be < 1e-3)\n", neg.pvalue);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[b] mode_b_chi2: done in %.2f s\n", secs);
}

// ---------------------------------------------------------------------------------------------------------
// c. sparse scatter residual == dense residual (bitwise)
// ---------------------------------------------------------------------------------------------------------
void section_sparse_dense_bitwise() {
    std::mt19937_64 g(777);
    uint32_t instances = 0, verifies = 0, mismatches = 0, errors = 0;
    for (uint32_t inst = 0; inst < 1500; ++inst) {
        const uint32_t V = (inst % 10 == 0) ? 4096u : 256u;
        constexpr uint32_t K = 3;
        std::vector<float> prow(size_t(K + 1) * V);
        for (uint32_t r = 0; r <= K; ++r) {
            std::vector<double> w(V);
            for (uint32_t i = 0; i < V; ++i) w[i] = (g() % 4 == 0) ? 0.0 : u53(g) * u53(g);
            const std::vector<float> pr = normalize_f(w);
            std::copy(pr.begin(), pr.end(), prow.begin() + size_t(r) * V);
        }
        // Per row: 16 distinct candidate ids (some with p = 0, some with q == p exactly, some with q > p).
        int32_t cid[K][16];
        std::vector<float> cpr[K];
        std::vector<float> dense[K];
        DraftQ qs_sparse[K]{}, qs_dense[K]{};
        int32_t drafts[K];
        for (uint32_t r = 0; r < K; ++r) {
            const float* p = prow.data() + size_t(r) * V;
            std::vector<int32_t> ids(V);
            std::iota(ids.begin(), ids.end(), 0);
            for (uint32_t c = 0; c < 16; ++c) std::swap(ids[c], ids[c + uint32_t(g() % (V - c))]);
            std::vector<double> w(16);
            for (uint32_t c = 0; c < 16; ++c) w[c] = 0.1 + u53(g);
            cpr[r] = normalize_f(w);
            for (uint32_t c = 0; c < 16; ++c) {
                cid[r][c] = ids[c];
                if (c == 3 && p[ids[c]] > 0.0f) cpr[r][c] = p[ids[c]]; // exact zero residual
            }
            dense[r].assign(V, 0.0f);
            for (uint32_t c = 0; c < 16; ++c) dense[r][size_t(cid[r][c])] = cpr[r][c];
            qs_sparse[r].kind = DraftQ::Kind::Sparse;
            qs_sparse[r].cand_ids = cid[r];
            qs_sparse[r].cand_probs = cpr[r].data();
            qs_sparse[r].n_cand = 16;
            qs_dense[r].kind = DraftQ::Kind::Dense;
            qs_dense[r].dense = dense[r].data();
            drafts[r] = cid[r][g() % 16];

            // Residual: sparse scatter vs dense, bitwise.
            std::vector<float> rs(V), rd(V);
            double ss = -1.0, sd = -2.0;
            const Status s1 = mode_b_residual(p, V, qs_sparse[r], drafts[r], rs.data(), &ss);
            const Status s2 = mode_b_residual(p, V, qs_dense[r], drafts[r], rd.data(), &sd);
            if (!s1.ok() || !s2.ok()) ++errors;
            if (std::memcmp(rs.data(), rd.data(), size_t(V) * sizeof(float)) != 0 ||
                std::memcmp(&ss, &sd, sizeof(double)) != 0) {
                ++mismatches;
            }
            // Point mass vs dense one-hot.
            std::vector<float> onehot(V, 0.0f);
            onehot[size_t(drafts[r])] = 1.0f;
            DraftQ pm{}, oh{};
            oh.kind = DraftQ::Kind::Dense;
            oh.dense = onehot.data();
            const Status s3 = mode_b_residual(p, V, pm, drafts[r], rs.data(), &ss);
            const Status s4 = mode_b_residual(p, V, oh, drafts[r], rd.data(), &sd);
            if (!s3.ok() || !s4.ok()) ++errors;
            if (std::memcmp(rs.data(), rd.data(), size_t(V) * sizeof(float)) != 0 ||
                std::memcmp(&ss, &sd, sizeof(double)) != 0 || rs[size_t(drafts[r])] != 0.0f) {
                ++mismatches;
            }
        }
        // Verify outcomes: identical for both representations over many seeds (k = 1 and k = 3).
        std::vector<float> scr_a, scr_b;
        for (uint32_t s = 0; s < 24; ++s) {
            const uint64_t seed = splitmix64(uint64_t(inst) * 1000 + s);
            const uint32_t pos0 = uint32_t(g() % 100000);
            for (uint32_t k : {1u, K}) {
                ModeBOutcome a, b;
                const Status sa = mode_b_verify(prow.data(), V, drafts, k, qs_sparse, seed, pos0, &scr_a, &a);
                const Status sb = mode_b_verify(prow.data(), V, drafts, k, qs_dense, seed, pos0, &scr_b, &b);
                ++verifies;
                if (!sa.ok() || !sb.ok()) {
                    ++errors;
                    continue;
                }
                if (a.count != b.count || a.accepted != b.accepted ||
                    std::memcmp(a.tokens, b.tokens, sizeof(a.tokens)) != 0) {
                    ++mismatches;
                }
            }
        }
        ++instances;
    }
    CHECK(errors == 0);
    CHECK(mismatches == 0);
    std::printf("[c] sparse_dense_bitwise: %u instances (V = 256 / 4096), %u verify pairs, %u mismatches\n",
                instances, verifies, mismatches);
}

// ---------------------------------------------------------------------------------------------------------
// d. Missing candidate probabilities / invalid sparse tables
// ---------------------------------------------------------------------------------------------------------
void section_sparse_missing_probs() {
    constexpr uint32_t V = 32;
    std::vector<float> prow(4 * V, 1.0f / V);
    const int32_t ids[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<float> probs(16, 1.0f / 16.0f);
    std::vector<float> scratch;
    ModeBOutcome o;
    const int32_t d1 = 3;

    DraftQ q{};
    q.kind = DraftQ::Kind::Sparse;
    q.cand_ids = ids;
    q.cand_probs = nullptr;
    q.n_cand = 16;
    CHECK(mode_b_verify(prow.data(), V, &d1, 1, &q, 1, 0, &scratch, &o).code == ErrorCode::Unsupported);
    q.cand_ids = nullptr;
    CHECK(mode_b_verify(prow.data(), V, &d1, 1, &q, 1, 0, &scratch, &o).code == ErrorCode::Unsupported);
    q.cand_probs = probs.data();
    CHECK(mode_b_verify(prow.data(), V, &d1, 1, &q, 1, 0, &scratch, &o).code == ErrorCode::Unsupported);
    // Never approximated: also Unsupported when the bad row is later than a row that would surely accept.
    {
        DraftQ qs[3]{};
        qs[0].kind = DraftQ::Kind::PointMass;
        qs[1].kind = DraftQ::Kind::Sparse;
        qs[1].cand_ids = ids;
        qs[1].cand_probs = probs.data();
        qs[1].n_cand = 16;
        qs[2] = qs[1];
        qs[2].cand_probs = nullptr;
        std::vector<float> sure(4 * V, 0.0f);
        for (uint32_t r = 0; r < 4; ++r) sure[r * V + 3] = 1.0f; // p_0(3) = 1: row 0 always accepts
        const int32_t d3[3] = {3, 3, 3};
        for (uint64_t seed = 0; seed < 16; ++seed) {
            CHECK(mode_b_verify(sure.data(), V, d3, 3, qs, seed, 0, &scratch, &o).code == ErrorCode::Unsupported);
        }
    }
    // mode_b_residual refuses it too.
    {
        DraftQ qn{};
        qn.kind = DraftQ::Kind::Sparse;
        qn.cand_ids = ids;
        qn.n_cand = 16;
        std::vector<float> res(V);
        double sum = 0.0;
        CHECK(mode_b_residual(prow.data(), V, qn, 3, res.data(), &sum).code == ErrorCode::Unsupported);
    }
    // InvalidArgument: draft outside q's support, duplicate / out-of-range ids, negative / NaN probabilities.
    {
        DraftQ qs{};
        qs.kind = DraftQ::Kind::Sparse;
        qs.cand_ids = ids;
        qs.cand_probs = probs.data();
        qs.n_cand = 16;
        const int32_t outside = 20;
        CHECK(mode_b_verify(prow.data(), V, &outside, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        int32_t dup[16];
        std::memcpy(dup, ids, sizeof(dup));
        dup[9] = 2;
        qs.cand_ids = dup;
        CHECK(mode_b_verify(prow.data(), V, &d1, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        int32_t oor[16];
        std::memcpy(oor, ids, sizeof(oor));
        oor[15] = int32_t(V);
        qs.cand_ids = oor;
        CHECK(mode_b_verify(prow.data(), V, &d1, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        qs.cand_ids = ids;
        std::vector<float> neg = probs;
        neg[7] = -0.01f;
        qs.cand_probs = neg.data();
        CHECK(mode_b_verify(prow.data(), V, &d1, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        neg[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK(mode_b_verify(prow.data(), V, &d1, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        std::vector<float> zq = probs;
        zq[3] = 0.0f; // draft 3 present but with q = 0
        qs.cand_probs = zq.data();
        CHECK(mode_b_verify(prow.data(), V, &d1, 1, &qs, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
        // k = 0: bonus only.
        CHECK_OK(mode_b_verify(prow.data(), V, nullptr, 0, nullptr, 9, 41, &scratch, &o));
        CHECK(o.count == 1 && o.accepted == 0 && o.tokens[0] >= 0 && o.tokens[0] < int32_t(V));
        // k > kMaxTokensPerStep is rejected.
        const int32_t many[9] = {};
        DraftQ pm[9]{};
        std::vector<float> big(10 * V, 1.0f / V);
        CHECK(mode_b_verify(big.data(), V, many, 9, pm, 1, 0, &scratch, &o).code == ErrorCode::InvalidArgument);
    }
    std::printf("[d] sparse_missing_probs: Unsupported without retained candidate probabilities, "
                "InvalidArgument on bad sparse tables\n");
}

// ---------------------------------------------------------------------------------------------------------
// e. target_probs_from_logits
// ---------------------------------------------------------------------------------------------------------
// Oracle kept set (contract §9.6 order: top-k -> top-p -> min-p on the temperature-scaled distribution).
std::vector<bool> oracle_kept(const std::vector<float>& l, const SamplingParams& sp) {
    const uint32_t V = uint32_t(l.size());
    std::vector<int32_t> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return l[size_t(a)] != l[size_t(b)] ? l[size_t(a)] > l[size_t(b)] : a < b;
    });
    uint32_t keep = V;
    if (sp.top_k > 0) keep = std::min<uint32_t>(keep, uint32_t(sp.top_k));
    const double inv_t = 1.0 / double(sp.temperature);
    std::vector<double> w(keep);
    double sum = 0.0;
    const double mx = double(l[size_t(order[0])]) * inv_t;
    for (uint32_t i = 0; i < keep; ++i) {
        w[i] = std::exp(double(l[size_t(order[i])]) * inv_t - mx);
        sum += w[i];
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        uint32_t k = 0;
        while (k < keep) {
            cum += w[k] / sum;
            ++k;
            if (cum >= double(sp.top_p)) break;
        }
        keep = std::max(1u, k);
    }
    if (sp.min_p > 0.0f) {
        uint32_t k = 0;
        while (k < keep && w[k] >= double(sp.min_p) * w[0]) ++k;
        keep = std::max(1u, k);
    }
    std::vector<bool> kept(V, false);
    for (uint32_t i = 0; i < keep; ++i) kept[size_t(order[i])] = true;
    return kept;
}

void section_target_probs() {
    constexpr uint32_t V = 512;
    std::mt19937_64 g(4242);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> base(V);
    for (auto& x : base) x = nd(g);
    SamplingFilterScratch filt;
    std::vector<float> p(V);
    struct Case {
        const char* name;
        int32_t top_k;
        float top_p;
        float min_p;
    };
    const Case cases[] = {{"none", 0, 1.0f, 0.0f},      {"top_k=10", 10, 1.0f, 0.0f},
                          {"top_p=0.6", 0, 0.6f, 0.0f}, {"min_p=0.05", 0, 1.0f, 0.05f},
                          {"top_k=50,top_p=0.9,min_p=0.01", 50, 0.9f, 0.01f}};
    for (const Case& c : cases) {
        SamplingParams sp;
        sp.temperature = 0.8f;
        sp.top_k = c.top_k;
        sp.top_p = c.top_p;
        sp.min_p = c.min_p;
        std::vector<float> l = base;
        target_probs_from_logits(l.data(), V, sp, &filt, p.data());
        const std::vector<bool> kept = oracle_kept(base, sp);
        double sum = 0.0;
        uint32_t n_kept = 0, set_mismatch = 0, ratio_bad = 0;
        int32_t top = 0;
        for (uint32_t i = 0; i < V; ++i) {
            sum += double(p[i]);
            if (base[i] > base[size_t(top)]) top = int32_t(i);
        }
        for (uint32_t i = 0; i < V; ++i) {
            if (kept[i]) ++n_kept;
            if (kept[i] != (p[i] > 0.0f)) ++set_mismatch;
            if (kept[i]) { // p_i / p_top == exp((l_i - l_top) / T)
                const double want = std::exp((double(base[i]) - double(base[size_t(top)])) / 0.8);
                const double got = double(p[i]) / double(p[size_t(top)]);
                if (std::fabs(got - want) > 1e-5 * want + 1e-30) ++ratio_bad;
            }
        }
        CHECK(std::fabs(sum - 1.0) <= 1e-6);
        CHECK(set_mismatch == 0);
        CHECK(ratio_bad == 0);
        if (c.top_k > 0) CHECK(n_kept <= uint32_t(c.top_k));
        std::printf("    %-32s kept %3u, sum - 1 = %+.2e, set mismatches %u\n", c.name, n_kept, sum - 1.0,
                    set_mismatch);
    }
    // logit_bias: lift the lowest logit to the top, remove the argmax, ignore out-of-range ids.
    {
        const int32_t lo = int32_t(std::min_element(base.begin(), base.end()) - base.begin());
        const int32_t hi = int32_t(std::max_element(base.begin(), base.end()) - base.begin());
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.logit_bias = {{lo, 100.0f},
                         {hi, -std::numeric_limits<float>::infinity()},
                         {int32_t(V) + 5, 50.0f},
                         {-1, 50.0f}};
        std::vector<float> l = base;
        target_probs_from_logits(l.data(), V, sp, &filt, p.data());
        double sum = 0.0;
        for (float x : p) sum += double(x);
        CHECK(std::fabs(sum - 1.0) <= 1e-6);
        CHECK(p[size_t(lo)] > 0.99f);
        CHECK(p[size_t(hi)] == 0.0f);
        // Bias then top-k: the lifted id is the single survivor of top_k = 1.
        sp.top_k = 1;
        l = base;
        target_probs_from_logits(l.data(), V, sp, &filt, p.data());
        CHECK(p[size_t(lo)] == 1.0f);
        std::printf("    %-32s p[lifted] = %.6f, p[removed] = %g\n", "logit_bias", double(p[size_t(lo)]),
                    double(p[size_t(hi)]));
    }
    std::printf("[e] target_probs: filters + logit_bias OK\n");
}

// ---------------------------------------------------------------------------------------------------------
// f. Tier-0 cascade policy
// ---------------------------------------------------------------------------------------------------------
std::vector<int32_t> seq(int32_t first, int32_t n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), first);
    return v;
}

std::vector<int32_t> cat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

std::unique_ptr<SuffixCascade> make_cascade(bool enabled, uint32_t max_copy_k = kSuffixMaxCopyK) {
    CascadeConfig cfg;
    cfg.stop_ids = {k35bImEndId, k35bEosId};
    cfg.max_copy_k = max_copy_k;
    std::unique_ptr<SuffixCascade> c;
    CHECK_OK(SuffixCascade::create(cfg, enabled, &c));
    return c;
}

void section_cascade_policy() {
    const std::vector<int32_t> A = seq(1000, 8);   // repeated 8-gram
    const std::vector<int32_t> C = seq(2000, 10);  // continuation after its first occurrence
    const std::vector<int32_t> F = seq(3000, 12);  // unique filler
    const std::vector<int32_t> stream = cat({A, C, F, A});

    // Repeated 8-gram -> Suffix tier copying the continuation.
    {
        auto c = make_cascade(true);
        c->ingest(stream.data(), stream.size());
        const CascadeDecision d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix);
        CHECK(d.n == 7);
        CHECK(d.n >= 2 && std::equal(d.drafts, d.drafts + d.n, C.begin()));
        CHECK(c->last_match_len() == 8);
        CHECK(d.match_len == 8);
        const CascadeDecision d3 = c->decide(3, false, false);
        CHECK(d3.tier == DraftTier::Suffix && d3.n == 3 && d3.drafts[2] == C[2]);
        // max_k clamp to kMaxTokensPerStep - 1 = 7 (even with a 16-copy config).
        auto c16 = make_cascade(true, 16);
        c16->ingest(stream.data(), stream.size());
        const CascadeDecision d16 = c16->decide(16, true, true);
        CHECK(d16.tier == DraftTier::Suffix && d16.n == 7);
        CHECK(c->decide(100, true, true).n == 7);
        CHECK(c->decide(0, true, true).tier == DraftTier::None);
        // Committed tokens extend the match: after accepting C[0..2], the next proposal continues at C[3].
        c->record_outcome(d, 3);
        c->ingest(C.data(), 3);
        const CascadeDecision dn = c->decide(7, true, true);
        CHECK(dn.tier == DraftTier::Suffix && dn.n == 7 && dn.drafts[0] == C[3]);
        CHECK(c->last_match_len() == 11);
        // Telemetry: suffix counters only for suffix-tier decisions; accepted clamped to n.
        CHECK(c->suffix_draft_tokens() == 7 && c->suffix_accepted() == 3);
        c->record_outcome(dn, 99);
        CHECK(c->suffix_draft_tokens() == 14 && c->suffix_accepted() == 10);
        CascadeDecision df{};
        df.tier = DraftTier::DFlash2;
        c->record_outcome(df, 4);
        CHECK(c->suffix_draft_tokens() == 14 && c->suffix_accepted() == 10);
        c->note_dflash2(7, 2);
        c->note_dflash2(5, 9);
        CHECK(c->dflash2_draft_tokens() == 12 && c->dflash2_accepted() == 7);
        // reset(): a new request with no repeat -> no Suffix (telemetry is cumulative).
        c->reset();
        const std::vector<int32_t> fresh = seq(5000, 40);
        c->ingest(fresh.data(), fresh.size());
        CHECK(c->decide(7, true, true).tier == DraftTier::DFlash2);
        CHECK(c->last_match_len() == 0);
        CHECK(c->suffix_draft_tokens() == 14);
    }
    // No repeat -> DFlash2 / Mtp / None.
    {
        auto c = make_cascade(true);
        const std::vector<int32_t> fresh = seq(5000, 64);
        c->ingest(fresh.data(), fresh.size());
        CHECK(c->decide(7, true, true).tier == DraftTier::DFlash2);
        CHECK(c->decide(7, true, false).tier == DraftTier::DFlash2);
        CHECK(c->decide(7, false, true).tier == DraftTier::Mtp);
        CHECK(c->decide(7, false, false).tier == DraftTier::None);
        CHECK(c->decide(7, true, true).n == 0);
    }
    // suffix_enabled = false never yields Suffix.
    {
        auto c = make_cascade(false);
        CHECK(!c->suffix_enabled());
        c->ingest(stream.data(), stream.size());
        CHECK(c->decide(7, true, true).tier == DraftTier::DFlash2);
        CHECK(c->decide(7, false, true).tier == DraftTier::Mtp);
        CHECK(c->decide(7, false, false).tier == DraftTier::None);
        CHECK(c->last_match_len() == 0);
    }
    // Stop ids: drafts never include / extend past a stop id.
    {
        // Continuation [c0, <|im_end|>, ...]: n_s = 1 < take_min and match 8 < 24 -> not Suffix.
        const std::vector<int32_t> s1 = cat({A, {2000, k35bImEndId, 2002, 2003}, F, A});
        auto c = make_cascade(true);
        c->ingest(s1.data(), s1.size());
        CascadeDecision d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::DFlash2 && d.n == 0);
        // Stop at continuation position 2: Suffix with exactly the 2 tokens before it.
        const std::vector<int32_t> s2 = cat({A, {2000, 2001, k35bEosId, 2003, 2004}, F, A});
        auto c2 = make_cascade(true);
        c2->ingest(s2.data(), s2.size());
        d = c2->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix && d.n == 2 && d.drafts[0] == 2000 && d.drafts[1] == 2001);
        bool has_stop = false;
        for (uint32_t i = 0; i < d.n; ++i) has_stop |= d.drafts[i] == k35bEosId || d.drafts[i] == k35bImEndId;
        CHECK(!has_stop);
        // Continuation starting with a stop id: nothing proposed, last_match_len() == 0.
        const std::vector<int32_t> s3 = cat({A, {k35bImEndId, 2001, 2002}, F, A});
        auto c3 = make_cascade(true);
        c3->ingest(s3.data(), s3.size());
        d = c3->decide(7, false, true);
        CHECK(d.tier == DraftTier::Mtp && c3->last_match_len() == 0);
        // Confident match (26-gram >= 24): a single token before the stop id is enough for the Suffix tier.
        const std::vector<int32_t> A26 = seq(7000, 26);
        const std::vector<int32_t> s4 = cat({A26, {2000, k35bEosId, 2002}, F, A26});
        auto c4 = make_cascade(true);
        c4->ingest(s4.data(), s4.size());
        d = c4->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix && d.n == 1 && d.drafts[0] == 2000);
        CHECK(c4->last_match_len() == 26);
    }
    // Hysteresis: two full rejects park the suffix tier; record_outcome on the other tiers ticks the cooldown.
    {
        auto c = make_cascade(true);
        c->ingest(stream.data(), stream.size());
        CascadeDecision d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix);
        c->record_outcome(d, 0);
        d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix);
        c->record_outcome(d, 0);
        d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::DFlash2); // parked for kSuffixCooldownSteps steps
        bool woke_early = false;
        for (uint32_t s = 0; s + 1 < kSuffixCooldownSteps; ++s) {
            c->record_outcome(d, 1);
            d = c->decide(7, true, true);
            woke_early |= d.tier == DraftTier::Suffix;
        }
        CHECK(!woke_early);
        c->record_outcome(d, 1);
        d = c->decide(7, true, true);
        CHECK(d.tier == DraftTier::Suffix && d.n == 7); // match 8 >= min_ngram 6 + hysteresis bonus 2
        CHECK(c->suffix_draft_tokens() == 14 && c->suffix_accepted() == 0);
    }
    // env_flag_set
    {
        const char* name = "DYNAMO_TEST_P6B_DFLASH_ENV_FLAG";
        ::unsetenv(name);
        CHECK(!env_flag_set(name));
        ::setenv(name, "", 1);
        CHECK(!env_flag_set(name));
        ::setenv(name, "0", 1);
        CHECK(!env_flag_set(name));
        ::setenv(name, "1", 1);
        CHECK(env_flag_set(name));
        ::setenv(name, "00", 1);
        CHECK(env_flag_set(name));
        ::unsetenv(name);
        CHECK(!env_flag_set(nullptr));
    }
    std::printf("[f] cascade_policy: suffix / dflash2 / mtp / none tiers, stop ids, clamp, hysteresis, telemetry\n");
}

void section_gamma_sanity() {
    // Q(dof / 2, x / 2) at the textbook chi^2 critical values.
    CHECK(std::fabs(gamma_q(0.5, 3.841459 / 2.0) - 0.05) < 1e-5);
    CHECK(std::fabs(gamma_q(5.0, 23.209251 / 2.0) - 0.01) < 1e-6);
    CHECK(std::fabs(gamma_q(12.5, 37.652484 / 2.0) - 0.05) < 1e-6);  // dof 25
    CHECK(std::fabs(gamma_q(5.0, 3.940299 / 2.0) - 0.95) < 1e-6);    // dof 10, x < a + 1: series branch
    CHECK(std::fabs(gamma_q(50.0, 124.342113 / 2.0) - 0.05) < 1e-6); // x > a + 1: continued-fraction branch
    CHECK(std::fabs(gamma_q(1.0, 3.0) - std::exp(-3.0)) < 1e-12);     // Q(1, x) = e^-x
}

// =========================================================================================================
// DFlash2 drafter module (G0 / P1a drafter-level parity). Engine-level P1a parity (off == suffix == dflash2 ==
// suffix+dflash2, tap-fuse on == off, DF_WARM on == off, both target formats) lives in test_qwen4_forward
// (`p1a_spec_parity_p6`, it owns the tiny target fixtures).
// =========================================================================================================
namespace fx = qwen4_df_fixture;

const char* kStagedRoot = "/opt/code/dynamo/.worktrees/weights";

std::string staged(const char* rel) {
    const char* env = std::getenv("DYNAMO_QWEN4_WEIGHTS_DIR");
    return std::string(env != nullptr ? env : kStagedRoot) + "/" + rel;
}

bool file_exists(const std::string& p) {
    struct stat sb {};
    return ::stat(p.c_str(), &sb) == 0;
}

bool read_all(const std::string& p, std::string* out) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (f == nullptr) return false;
    out->clear();
    char buf[65536];
    for (size_t n = 0; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) out->append(buf, n);
    std::fclose(f);
    return true;
}

std::string g_df_scratch;  // build-tree scratch dir of the tiny drafter fixtures (removed by df2_cleanup_fixtures)

std::string df_scratch_dir() {
    if (g_df_scratch.empty()) {
        char cwd[4096];
        g_df_scratch = std::string(::getcwd(cwd, sizeof cwd) != nullptr ? cwd : ".") + "/qwen4_dflash_fixture";
        ::mkdir(g_df_scratch.c_str(), 0755);
    }
    return g_df_scratch;
}

std::string make_tiny_drafter_dir(const char* name, const fx::TinyDrafterSpec& s) {
    const std::string d = df_scratch_dir() + "/" + name;
    ::mkdir(d.c_str(), 0755);
    CHECK(fx::write_tiny_drafter(d, s));
    return d;
}

fx::TinyDrafterSpec tiny_spec(const std::string& sha) {
    fx::TinyDrafterSpec s;
    s.hidden = 256;
    s.target_hidden = 256;
    s.vocab = 640;
    s.layers = 2;
    s.heads = 2;
    s.kv_heads = 1;
    s.inter = 512;
    s.rank = 16;
    s.taps = {0, 1, 2};
    s.mask_id = 639;
    s.target_sha = sha;
    s.seed = 11;
    return s;
}

// ---- g. config parsing ------------------------------------------------------------------------------------
void section_df2_config() {
    // Staged RadixArk drafter config (when present): the Qwen4 35B DFlash2 architecture contract.
    std::string js;
    const std::string cfg_path = staged("Qwen4-35B-A3B-Dflash2/config.json");
    if (read_all(cfg_path, &js)) {
        DFlash2Config c;
        CHECK_OK(parse_dflash2_config(js, &c));
        CHECK(c.hidden == 2048 && c.layers == 5 && c.heads == 16 && c.kv_heads == 2 && c.head_dim == 128);
        CHECK(c.inter == 6144 && c.vocab == 248320 && c.sliding_window == 2048 && c.block_size == 8);
        CHECK(c.conv_kernel == 2 && c.conv_groups == 16 && c.num_groups() == 128 && c.sel_rank == 256);
        CHECK(c.sel_top_k == 16 && !c.use_gemma_norm && c.is_causal && c.mask_token_id == 248077);
        CHECK(c.num_taps == kDfNumTaps);
        for (uint32_t i = 0; i < kDfNumTaps && i < c.num_taps; ++i) CHECK(c.target_layer_ids[i] == k35bTapLayers[i]);
        CHECK(format::sha256_hex(js.data(), js.size()) == k35bDrafterConfigSha256);
        std::printf("[g] staged drafter config: 5 layers, SWA 2048 (ring %u), conv k=2 g=16, selector 256/top-16, "
                    "plain-w norm\n", kDfKvRingCap);
    } else {
        std::printf("[g] staged drafter config absent (%s): synthetic configs only\n", cfg_path.c_str());
    }
    // Synthetic: valid tiny config, then every structural rejection.
    fx::TinyDrafterSpec s = tiny_spec(std::string(64, 'a'));
    DFlash2Config c;
    CHECK_OK(parse_dflash2_config(fx::df_config_json(s), &c));
    CHECK(c.hidden == 256 && c.num_taps == 3 && c.target_config_sha256 == std::string(64, 'a') && c.kp_dim() == 64);
    auto rejects = [&](const std::string& from, const std::string& to, ErrorCode want) {
        std::string j = fx::df_config_json(s);
        const size_t at = j.find(from);
        CHECK(at != std::string::npos);
        if (at == std::string::npos) return;
        j.replace(at, from.size(), to);
        DFlash2Config r;
        const Status st = parse_dflash2_config(j, &r);
        CHECK(!st.ok() && st.code == want);
    };
    rejects("\"use_gemma_norm\": false", "\"use_gemma_norm\": true", ErrorCode::Unsupported);
    rejects("\"conv_kernel_size\": 2", "\"conv_kernel_size\": 3", ErrorCode::Unsupported);
    rejects("\"selector_top_k\": 16", "\"selector_top_k\": 8", ErrorCode::Unsupported);
    rejects("\"head_dim\": 128", "\"head_dim\": 64", ErrorCode::Unsupported);
    rejects("\"is_causal\": true", "\"is_causal\": false", ErrorCode::Unsupported);
    rejects("\"sliding_window\": 2048", "\"sliding_window\": 4096", ErrorCode::Unsupported);
    rejects("\"conv_group_size\": 16", "\"conv_group_size\": 48", ErrorCode::FormatError);
    std::printf("[g] df2_config: synthetic parse + gemma-norm / conv-k / top-k / head-dim / causal / window rejections\n");
}

// ---- h. strict config_sha256 pairing (device-free; never maps the payload) ----------------------------------
void section_df2_pairing() {
    const std::string sha_a = format::sha256_hex("tiny-target-a", 13);
    const std::string sha_b = format::sha256_hex("tiny-target-b", 13);
    const std::string keyed = make_tiny_drafter_dir("pair_keyed", tiny_spec(sha_a));
    DFlash2Options o;
    o.path = keyed;
    std::string paired;
    DFlash2WeightFormat fmt = DFlash2WeightFormat::Fitq;
    o.expected_target_config_sha256 = sha_a;
    CHECK_OK(check_dflash2_pairing(o, &paired, &fmt));
    CHECK(paired == sha_a && fmt == DFlash2WeightFormat::Bf16);
    o.path = keyed + "/model.safetensors";  // the file itself resolves too
    CHECK_OK(check_dflash2_pairing(o, &paired, &fmt));
    o.expected_target_config_sha256 = sha_b;
    Status st = check_dflash2_pairing(o, &paired, &fmt);
    CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument && st.message.find("pairing") != std::string::npos);
    o.expected_target_config_sha256.clear();
    CHECK(check_dflash2_pairing(o, &paired, &fmt).code == ErrorCode::InvalidArgument);
    // BF16 drafter without any pairing key: FormatError unless the caller names the paired target explicitly.
    const std::string unkeyed = make_tiny_drafter_dir("pair_unkeyed", tiny_spec(""));
    o.path = unkeyed;
    o.expected_target_config_sha256 = sha_a;
    CHECK(check_dflash2_pairing(o, &paired, &fmt).code == ErrorCode::FormatError);
    o.bf16_paired_target_config_sha256 = sha_a;
    CHECK_OK(check_dflash2_pairing(o, &paired, &fmt));
    o.bf16_paired_target_config_sha256 = sha_b;
    CHECK(check_dflash2_pairing(o, &paired, &fmt).code == ErrorCode::InvalidArgument);

    // Staged assets: both drafter formats pair with the 35B target config.json, and that config hashes to the key.
    std::string tcfg;
    const std::string fp8_cfg = staged("Qwen4-35B-A3B-FP8/config.json");
    const std::string fitq_cfg = staged("Qwen4-35B-A3B-FITQ-5.00bpw/config.json");
    if (read_all(fp8_cfg, &tcfg)) {
        // The FP8 config.json is the base config re-serialised + quantization_config: a different byte hash that
        // canonicalises to the base key (pairing is per model, not per weight format).
        const std::string h = format::sha256_hex(tcfg.data(), tcfg.size());
        CHECK(h == k35bFp8TargetConfigSha256 && canonical_target_config_sha256(h) == k35bTargetConfigSha256);
    }
    CHECK(canonical_target_config_sha256(sha_a) == sha_a);
    if (read_all(fitq_cfg, &tcfg)) {
        const std::string h = format::sha256_hex(tcfg.data(), tcfg.size());
        std::printf("[h] FITQ target config.json sha256 %s (%s the base pairing key)\n", h.c_str(),
                    h == k35bTargetConfigSha256 ? "==" : "!=");
        CHECK(h == k35bTargetConfigSha256);
    }
    const std::string bf16_dir = staged("Qwen4-35B-A3B-Dflash2");
    if (file_exists(bf16_dir + "/model.safetensors")) {
        DFlash2Options so;
        so.path = bf16_dir;
        so.expected_target_config_sha256 = k35bTargetConfigSha256;
        CHECK_OK(check_dflash2_pairing(so, &paired, &fmt));
        CHECK(fmt == DFlash2WeightFormat::Bf16 && paired == k35bTargetConfigSha256);
        so.expected_target_config_sha256 = sha_a;
        CHECK(check_dflash2_pairing(so, &paired, &fmt).code == ErrorCode::InvalidArgument);
    }
    const std::string fitq_dir = staged("Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw");
    if (file_exists(fitq_dir)) {
        DFlash2Options so;
        so.path = fitq_dir;
        so.expected_target_config_sha256 = k35bTargetConfigSha256;
        CHECK_OK(check_dflash2_pairing(so, &paired, &fmt));
        CHECK(fmt == DFlash2WeightFormat::Fitq && paired == k35bTargetConfigSha256);
        so.expected_target_config_sha256 = sha_a;
        CHECK(check_dflash2_pairing(so, &paired, &fmt).code == ErrorCode::InvalidArgument);
    }
    std::printf("[h] df2_pairing: keyed / unkeyed BF16, mismatch -> InvalidArgument, staged BF16 + FITQ drafters "
                "pair with sha %.12s..\n", k35bTargetConfigSha256);
}

// ---- i. selector core (device-free) -------------------------------------------------------------------------
void section_df2_select() {
    constexpr uint32_t V = 96, RANK = 8, K = 3;
    uint64_t rng = 5;
    std::vector<float> logits(size_t(K) * V), sel(size_t(K) * RANK);
    for (float& x : logits) x = float(int64_t(fx::df_splitmix(&rng) % 2001) - 1000) / 250.0f;
    for (float& x : sel) x = float(int64_t(fx::df_splitmix(&rng) % 2001) - 1000) / 1000.0f;
    const std::vector<uint16_t> pred = fx::df_rand(&rng, size_t(V) * RANK, 0.5f), succ = fx::df_rand(&rng, size_t(V) * RANK, 0.5f);
    DFlash2SelectArgs a;
    a.target_logits = logits.data(); a.vocab_stride = V; a.selproj = sel.data(); a.pred_cb = pred.data();
    a.succ_cb = succ.data(); a.cb_rows = V; a.rank = RANK; a.k = K; a.anchor_tok = 7; a.anchor_pos = 100;
    DFlash2Draft g;
    CHECK_OK(dflash2_select(a, &g));
    CHECK(g.k == K && !g.has_cand_probs);
    bool top16_ok = true;
    for (uint32_t s = 0; s < K; ++s) {
        // Candidates = the top-16 target logits (distinct), draft = one of them.
        std::vector<int32_t> order(V);
        std::iota(order.begin(), order.end(), 0);
        const float* row = logits.data() + size_t(s) * V;
        std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return row[x] > row[y]; });
        std::vector<int32_t> want(order.begin(), order.begin() + 16), got(g.cand_ids[s], g.cand_ids[s] + 16);
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        top16_ok = top16_ok && want == got && std::find(got.begin(), got.end(), g.ids[s]) != got.end();
    }
    CHECK(top16_ok);
    // T > 0: all 16 (id, q) pairs retained, sum 1, the draw is in the support, deterministic in the seed; the
    // retained table drives the exact sparse Mode B (and its absence is Unsupported, never approximated).
    a.temperature = 0.8f;
    a.seed = 1234;
    DFlash2Draft t1, t2;
    CHECK_OK(dflash2_select(a, &t1));
    CHECK_OK(dflash2_select(a, &t2));
    CHECK(t1.has_cand_probs && t1.k == K);
    CHECK(std::memcmp(t1.ids, t2.ids, sizeof t1.ids) == 0 && std::memcmp(t1.cand_probs, t2.cand_probs, sizeof t1.cand_probs) == 0);
    bool probs_ok = true;
    for (uint32_t s = 0; s < t1.k; ++s) {
        double sum = 0.0;
        bool in = false;
        for (uint32_t j = 0; j < 16; ++j) {
            sum += t1.cand_probs[s][j];
            in = in || (t1.cand_ids[s][j] == t1.ids[s] && t1.cand_probs[s][j] > 0.0f);
        }
        probs_ok = probs_ok && std::fabs(sum - 1.0) < 1e-5 && in;
    }
    CHECK(probs_ok);
    std::vector<float> prows(size_t(K + 1) * V, 1.0f / V), scratch;
    DraftQ q[K];
    for (uint32_t s = 0; s < K; ++s) {
        q[s].kind = DraftQ::Kind::Sparse; q[s].n_cand = 16; q[s].cand_ids = t1.cand_ids[s]; q[s].cand_probs = t1.cand_probs[s];
    }
    ModeBOutcome mo;
    CHECK_OK(mode_b_verify(prows.data(), V, t1.ids, K, q, 99, 100, &scratch, &mo));
    CHECK(mo.count >= 1 && mo.count <= K + 1);
    q[1].cand_probs = nullptr;
    CHECK(mode_b_verify(prows.data(), V, t1.ids, K, q, 99, 100, &scratch, &mo).code == ErrorCode::Unsupported);
    // EOS ends the draft (EOS kept); bad arguments are rejected.
    a.temperature = 0.0f;
    a.eos_id = g.ids[0];
    DFlash2Draft e;
    CHECK_OK(dflash2_select(a, &e));
    CHECK(e.k == 1 && e.ids[0] == g.ids[0]);
    a.k = 8;
    CHECK(dflash2_select(a, &e).code == ErrorCode::InvalidArgument);

    // dflash2_select_top16 == dflash2_select 0-bit across T=0 / T>0 / cum_cut / eos_id.
    {
        std::vector<float> cv(size_t(K) * kDfTopK);
        std::vector<int32_t> ci(size_t(K) * kDfTopK);
        for (uint32_t s = 0; s < K; ++s) {
            std::vector<int32_t> order(V);
            std::iota(order.begin(), order.end(), 0);
            const float* row = logits.data() + size_t(s) * V;
            std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return row[x] > row[y]; });
            for (uint32_t j = 0; j < kDfTopK; ++j) {
                ci[size_t(s) * kDfTopK + j] = order[j];
                cv[size_t(s) * kDfTopK + j] = row[order[j]];
            }
        }
        for (float temp : {0.0f, 0.8f}) {
            for (float cut : {0.0f, 0.20f, 0.99f}) {
                DFlash2SelectArgs af = a;
                af.k = K; af.temperature = temp; af.seed = 4242; af.cum_cut = cut; af.eos_id = -1;
                DFlash2SelectTop16Args at{};
                at.cand_vals = cv.data(); at.cand_ids = ci.data(); at.selproj = sel.data();
                at.pred_cb = pred.data(); at.succ_cb = succ.data(); at.cb_rows = V; at.rank = RANK;
                at.k = K; at.anchor_tok = 7; at.anchor_pos = 100; at.temperature = temp; at.seed = 4242;
                at.cum_cut = cut; at.eos_id = -1;
                DFlash2Draft df_full, df_t16;
                CHECK_OK(dflash2_select(af, &df_full));
                CHECK_OK(dflash2_select_top16(at, &df_t16));
                CHECK(df_full.k == df_t16.k && df_full.has_cand_probs == df_t16.has_cand_probs &&
                      std::memcmp(df_full.ids, df_t16.ids, sizeof df_full.ids) == 0 &&
                      std::memcmp(df_full.cand_ids, df_t16.cand_ids, sizeof df_full.cand_ids) == 0 &&
                      std::memcmp(df_full.cand_probs, df_t16.cand_probs, sizeof df_full.cand_probs) == 0 &&
                      std::memcmp(df_full.draw_probs, df_t16.draw_probs, sizeof df_full.draw_probs) == 0);
            }
        }
    }
    std::printf("[i] df2_select: top-16 candidates, T=0 argmax, T>0 16 retained (id, q) pairs -> sparse Mode B, "
                "missing probs -> Unsupported, EOS stop, select_top16 == select 0-bit\n");
}

// ---- j. GPU: tiny BF16 drafter vs the CPU reference, rows-exact ingest, rollback, tap store ------------------
struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> s;
    bool ok() const { return dev != nullptr && s != nullptr; }
    Status run(const std::function<Status(MetalCommandStream&)>& enc) {
        Status st = s->begin_frame();
        if (!st.ok()) return st;
        const Status enc_st = enc(*s);  // an encode error still closes the (possibly empty) frame
        uint64_t ev = 0;
        st = s->commit(&ev);
        if (st.ok()) st = s->wait_event(ev);
        return enc_st.ok() ? st : enc_st;
    }
};

bool open_gpu(Gpu* g) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    EngineConfig ec;
    if (!load_qwen4_metallib(*g->dev, ec).ok()) return false;
    return MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok();
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        num = std::max(num, std::fabs(double(a[i]) - double(b[i])));
        den += double(b[i]) * double(b[i]);
    }
    const double rms = std::sqrt(den / double(std::max<size_t>(1, b.size())));
    return num / std::max(rms, 1e-12);
}

std::vector<float> bf_vec(const uint16_t* p, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = uint32_t(p[i]) << 16;
        std::memcpy(&v[i], &u, 4);
    }
    return v;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return ab / std::max(std::sqrt(aa * bb), 1e-30);
}

// Phase J: within-process paired ABBA of Qwen4DFlash2::encode_block(T = 8) at several context lengths, Split-KV ON vs
// OFF (the rollback DYNAMO_NO_P6J_DF_SPLITKV=1 path). Config order alternates every round (A B / B A); round 0 is
// dropped (AGENTS.md §6). The sliding window caps the attended span at 2048 + T, so every kv_len >= 4096 attends the
// same number of keys (only the ring-wrap phase differs).
void p6j_abba_drafter(Gpu& g, Qwen4DFlash2& d, const char* tag) {
    constexpr uint32_t kRows = 128, kReps = 8, kRounds = 9, kK = 7;
    const uint32_t F = d.config().fc_in();
    uint64_t rng = 0x6A5A11ull;
    const std::vector<uint16_t> taps = fx::df_rand(&rng, size_t(kRows) * F, 1.7f);
    const std::vector<uint16_t> x0 = fx::df_rand(&rng, size_t(kK + 1) * d.config().hidden, 0.05f);
    MetalBuffer tb;
    CHECK_OK(g.dev->alloc_shared(taps.size() * 2u, 16384, &tb));
    if (!tb.valid()) return;
    std::memcpy(tb.host_ptr, taps.data(), taps.size() * 2u);
    const bool saved = d.p6j_splitkv();
    for (uint32_t kv : {128u, 1024u, 4096u, 16384u, 32768u}) {
        const uint32_t lo = kv > kDfSlidingWindow ? kv - kDfSlidingWindow : 0u;
        d.reset_slot(0, lo);
        for (uint32_t pos = lo; pos < kv; pos += kRows) {
            const uint32_t rows = std::min(kRows, kv - pos);
            CHECK_OK(g.run([&](MetalCommandStream& s) {
                return d.encode_ingest(s, 0, tb.view(0, uint64_t(rows) * F * 2u), 0, rows, pos);
            }));
        }
        std::memcpy(d.x0_scratch().host_ptr, x0.data(), x0.size() * 2u);
        std::vector<double> gpu[2], wall[2];  // [0] = split OFF (rollback), [1] = split ON
        for (uint32_t round = 0; round < kRounds; ++round) {
            for (uint32_t q = 0; q < 2; ++q) {
                const uint32_t ci = (round & 1u) ? 1u - q : q;  // ABBA
                d.set_p6j_splitkv(ci == 1u);
                const auto t0 = std::chrono::steady_clock::now();
                CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                    for (uint32_t i = 0; i < kReps; ++i) {
                        const Status st = d.encode_block(s, 0, kv, kK);
                        if (!st.ok()) return st;
                    }
                    return Status::Ok();
                }));
                if (round == 0) continue;
                wall[ci].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                                   kReps);
                gpu[ci].push_back(g.s->last_gpu_duration_us() / kReps);
            }
        }
        auto med = [](std::vector<double>& v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double g0 = med(gpu[0]), g1 = med(gpu[1]), w0 = med(wall[0]), w1 = med(wall[1]);
        const uint32_t span = kv - std::max(lo, kv > 2047u ? kv - 2047u : 0u) + kK + 1u;
        std::printf("[bench p6j] %s encode_block T=8 kv_len=%-5u (span %4u): off GPU/wall %8.1f/%8.1f us, on %8.1f/%8.1f us "
                    "=> GPU %.3fx, wall %.3fx\n",
                    tag, kv, span, g0, w0, g1, w1, g1 > 0 ? g0 / g1 : 0.0, w1 > 0 ? w0 / w1 : 0.0);
    }
    d.set_p6j_splitkv(saved);
}

void section_df2_gpu_tiny(int argc, char** argv) {
    (void)argc;
    (void)argv;
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[j] df2_gpu_tiny: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    const std::string sha = format::sha256_hex("tiny-target-gpu", 15);
    const fx::TinyDrafterSpec spec = tiny_spec(sha);
    const std::string dir = make_tiny_drafter_dir("gpu_tiny", spec);
    DFlash2Options o;
    o.path = dir;
    o.slots = 2;
    o.target_hidden = spec.hidden;
    o.target_vocab = spec.vocab;
    o.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4DFlash2> d;
    CHECK_OK(Qwen4DFlash2::load(*g.dev, o, &d));
    if (!d) return;
    const DFlash2Config& c = d->config();
    CHECK(d->format() == DFlash2WeightFormat::Bf16 && d->paired_target_config_sha256() == sha);
    CHECK(c.target_hidden == spec.hidden && c.num_taps == 3 && !c.use_gemma_norm);
    // Pairing mismatch / plain-w contract at load.
    {
        DFlash2Options bad = o;
        bad.expected_target_config_sha256 = format::sha256_hex("other", 5);
        std::unique_ptr<Qwen4DFlash2> x;
        CHECK(Qwen4DFlash2::load(*g.dev, bad, &x).code == ErrorCode::InvalidArgument && !x);
        fx::TinyDrafterSpec gs = spec;
        gs.gemma_norm = true;
        DFlash2Options go = o;
        go.path = make_tiny_drafter_dir("gpu_gemma", gs);
        CHECK(Qwen4DFlash2::load(*g.dev, go, &x).code == ErrorCode::Unsupported && !x);
        DFlash2Options wh = o;
        wh.target_hidden = 512;
        CHECK(Qwen4DFlash2::load(*g.dev, wh, &x).code == ErrorCode::InvalidArgument && !x);
    }

    // Taps for N context rows.
    constexpr uint32_t N = 150, KD = 7;
    const uint32_t F = c.fc_in(), H = c.hidden, kvd = c.kv_dim();
    uint64_t rng = 77;
    const std::vector<uint16_t> taps = fx::df_rand(&rng, size_t(N) * F, 2.0f);
    MetalBuffer tb, sb, db;
    CHECK_OK(g.dev->alloc_shared(taps.size() * 2u, 16384, &tb));
    if (!tb.valid()) return;
    std::memcpy(tb.host_ptr, taps.data(), taps.size() * 2u);

    // Slot 0: two chunks (100 + 50 rows); slot 1: one row per frame. Rows-exact => identical ring bits.
    CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_ingest(s, 0, tb.view(), 0, 100, 0); }));
    CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_ingest(s, 0, tb.view(uint64_t(100) * F * 2u), 0, 50, 100); }));
    for (uint32_t r = 0; r < N; ++r) {
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_ingest(s, 1, tb.view(uint64_t(r) * F * 2u), 0, 1, r); }));
    }
    CHECK(d->kv_len(0) == N && d->kv_len(1) == N && d->valid_pos_lo(0) == 0);
    const size_t ring_elems = size_t(c.layers) * 2u * kDfKvRingCap * kvd;
    auto ring_rows = [&](uint32_t slot, uint32_t lo, uint32_t hi) {
        std::vector<uint16_t> v;
        const uint16_t* r = d->ring_host(slot);
        for (uint32_t l = 0; l < c.layers * 2u; ++l) {
            for (uint32_t p = lo; p < hi; ++p) {
                const uint16_t* row = r + size_t(l) * kDfKvRingCap * kvd + size_t(p % kDfKvRingCap) * kvd;
                v.insert(v.end(), row, row + kvd);
            }
        }
        return v;
    };
    CHECK(ring_rows(0, 0, N) == ring_rows(1, 0, N));
    (void)ring_elems;

    // CPU reference ingest: same layout, FP64 dots (tolerance, not bits).
    DFlash2RefSlot ref = d->new_ref_slot();
    CHECK_OK(d->reference_ingest(&ref, taps.data(), 0, N, 0));
    {
        std::vector<uint16_t> rr;
        for (uint32_t l = 0; l < c.layers * 2u; ++l) {
            for (uint32_t p = 0; p < N; ++p) {
                const uint16_t* row = ref.ring.data() + size_t(l) * kDfKvRingCap * kvd + size_t(p) * kvd;
                rr.insert(rr.end(), row, row + kvd);
            }
        }
        const std::vector<uint16_t> gr = ring_rows(0, 0, N);
        const double e = rel_err(bf_vec(gr.data(), gr.size()), bf_vec(rr.data(), rr.size()));
        std::printf("[j] ingest GPU vs CPU reference: max|d|/rms = %.4f\n", e);
        CHECK(e < 0.05);
    }

    // Block at anchor N (k = 7): GPU vs CPU reference, deterministic, slot-independent.
    const std::vector<uint16_t> x0 = fx::df_rand(&rng, size_t(KD + 1) * H, 1.0f);
    auto run_block = [&](uint32_t slot, std::vector<uint16_t>* hf, std::vector<float>* sp) {
        std::memcpy(d->x0_scratch().host_ptr, x0.data(), x0.size() * 2u);
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_block(s, slot, N, KD); }));
        const auto* h = static_cast<const uint16_t*>(d->hfinal().host_ptr);
        hf->assign(h, h + size_t(KD + 1) * H);
        const auto* p = static_cast<const float*>(d->selproj().host_ptr);
        sp->assign(p, p + size_t(KD + 1) * c.sel_rank);
    };
    std::vector<uint16_t> h0, h0b, h1, hr;
    std::vector<float> s0, s0b, s1, sr;
    run_block(0, &h0, &s0);
    run_block(0, &h0b, &s0b);
    run_block(1, &h1, &s1);
    CHECK(h0 == h0b && h0 == h1 && std::memcmp(s0.data(), s1.data(), s0.size() * 4u) == 0);
    CHECK(d->kv_len(0) == N);  // the block rows are scratch (kv_len stays at the anchor)
    CHECK_OK(d->reference_block(&ref, x0.data(), N, KD, &hr, &sr));
    const double eh = rel_err(bf_vec(h0.data(), h0.size()), bf_vec(hr.data(), hr.size()));
    const double es = rel_err(s0, sr);
    double rms_h = 0.0, rms_s = 0.0;
    for (float v : bf_vec(hr.data(), hr.size())) rms_h += double(v) * v;
    for (float v : sr) rms_s += double(v) * v;
    rms_h = std::sqrt(rms_h / double(std::max<size_t>(1, hr.size())));
    rms_s = std::sqrt(rms_s / double(std::max<size_t>(1, sr.size())));
    std::printf("[j] block GPU vs CPU reference: hfinal max|d|/rms = %.4f (rms %.3f), selproj = %.4f (rms %.3f)\n", eh,
                rms_h, es, rms_s);
    CHECK(eh < 0.1 && es < 0.1 && rms_h > 0.1 && rms_s > 0.01);

    // Rollback + re-ingest: kv_len semantics and rows-exact ring rewrite.
    const std::vector<uint16_t> before = ring_rows(0, 0, N);
    d->rollback(0, 120);
    CHECK(d->kv_len(0) == 120);
    CHECK(g.run([&](MetalCommandStream& s) { return d->encode_block(s, 0, 130, 3); }).code == ErrorCode::InvalidArgument);
    CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_ingest(s, 0, tb.view(uint64_t(120) * F * 2u), 0, 30, 120); }));
    CHECK(d->kv_len(0) == N && ring_rows(0, 0, N) == before);
    // Hole: ingest past kv_len => valid_pos_lo moves; a block below it is refused.
    d->reset_slot(1, 0);
    CHECK_OK(g.run([&](MetalCommandStream& s) { return d->encode_ingest(s, 1, tb.view(uint64_t(140) * F * 2u), 0, 10, 140); }));
    CHECK(d->valid_pos_lo(1) == 140 && d->kv_len(1) == N);
    CHECK(g.run([&](MetalCommandStream& s) { return d->encode_block(s, 1, 139, 2); }).code == ErrorCode::InvalidArgument);

    // Select on the GPU selproj rows (target logits synthetic).
    {
        std::vector<float> tl(size_t(KD) * c.vocab);
        for (float& v : tl) v = float(int64_t(fx::df_splitmix(&rng) % 2001) - 1000) / 300.0f;
        run_block(0, &h0, &s0);
        DFlash2Draft dr0, dr1;
        CHECK_OK(d->select(tl.data(), KD, 5, N, 0.0f, 1, 0.0f, -1, &dr0));
        CHECK_OK(d->select_rows(tl.data(), s0.data() + c.sel_rank, KD, 5, N, 0.0f, 1, 0.0f, -1, &dr1));
        CHECK(dr0.k == KD && std::memcmp(dr0.ids, dr1.ids, sizeof dr0.ids) == 0);
        CHECK_OK(d->select(tl.data(), KD, 5, N, 0.7f, 42, 0.0f, -1, &dr0));
        CHECK(dr0.has_cand_probs && dr0.k == KD);
    }

    // Unfused AttnNext tap store == raw bit copy into the strided tap layout.
    {
        constexpr uint32_t rows = 5, cols = 256, ss = 300, ds = 3 * 256;
        CHECK_OK(g.dev->alloc_shared(uint64_t(rows) * ss * 2u, 16384, &sb));
        CHECK_OK(g.dev->alloc_shared(uint64_t(rows) * ds * 2u, 16384, &db));
        if (sb.valid() && db.valid()) {
            const std::vector<uint16_t> src = fx::df_rand(&rng, size_t(rows) * ss, 3.0f);
            std::memcpy(sb.host_ptr, src.data(), src.size() * 2u);
            std::memset(db.host_ptr, 0, size_t(rows) * ds * 2u);
            CHECK_OK(g.run([&](MetalCommandStream& s) {
                return d->encode_tap_store(s, sb.view(), ss, db.view(uint64_t(cols) * 2u), ds, rows, cols);
            }));
            bool same = true;
            const auto* dp = static_cast<const uint16_t*>(db.host_ptr);
            for (uint32_t r = 0; r < rows; ++r) {
                same = same && std::memcmp(dp + size_t(r) * ds + cols, src.data() + size_t(r) * ss, cols * 2u) == 0;
                same = same && dp[size_t(r) * ds] == 0 && dp[size_t(r) * ds + 2 * cols] == 0;  // neighbours untouched
            }
            CHECK(same);
        }
    }
    uint64_t wb = 0;
    d->for_each_buffer([](const MetalBuffer& b, void* ctx) { *static_cast<uint64_t*>(ctx) += b.size; }, &wb);
    CHECK(wb >= d->weight_bytes() + 2u * d->ring_bytes_per_slot());
    std::printf("[j] df2_gpu_tiny: rows-exact ingest (1-row == chunked), block deterministic & slot-independent, "
                "rollback / hole semantics, select, tap store bit copy\n");
}

// ---- k. GPU: staged 35B drafters (BF16 safetensors + FITQ 6.00 bpw), when present ----------------------------
void section_df2_gpu_fitq_asset(int argc, char** argv) {
    (void)argc;
    (void)argv;
    const std::string bf16_dir = staged("Qwen4-35B-A3B-Dflash2");
    const std::string fitq_dir = staged("Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw");
    if (!file_exists(bf16_dir + "/model.safetensors") || !file_exists(fitq_dir)) {
        std::printf("[k] df2_gpu_fitq_asset: SKIP (staged drafters absent)\n");
        return;
    }
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[k] df2_gpu_fitq_asset: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    auto load = [&](const std::string& p, std::unique_ptr<Qwen4DFlash2>* out) {
        DFlash2Options o;
        o.path = p;
        o.slots = 1;
        o.target_hidden = 2048;
        o.target_vocab = 248320;
        o.target_tap_layers_allowed_max = 38;
        o.expected_target_config_sha256 = k35bTargetConfigSha256;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_OK(Qwen4DFlash2::load(*g.dev, o, out));
        std::printf("[k] loaded %s in %.2f s\n", p.c_str(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    };
    std::unique_ptr<Qwen4DFlash2> b, f;
    load(bf16_dir, &b);
    load(fitq_dir, &f);
    if (!b || !f) return;
    CHECK(b->format() == DFlash2WeightFormat::Bf16 && f->format() == DFlash2WeightFormat::Fitq);
    CHECK(!(b->model_fp() == f->model_fp()));
    CHECK(f->config().layers == 5 && f->config().fc_in() == 5u * 2048u && b->config().fc_in() == f->config().fc_in());
    std::printf("[k] FITQ drafter: %.1f MiB wired (BF16: %.1f MiB), ring %.1f MiB / slot\n",
                double(f->weight_bytes()) / 1048576.0, double(b->weight_bytes()) / 1048576.0,
                double(f->ring_bytes_per_slot()) / 1048576.0);
    // Same context (64 tap rows of unit-scale activations) + block through both formats.
    constexpr uint32_t N = 64, KD = 7;
    const uint32_t F = f->config().fc_in(), H = 2048;
    uint64_t rng = 2026;
    const std::vector<uint16_t> taps = fx::df_rand(&rng, size_t(N) * F, 1.7f);
    const std::vector<uint16_t> x0 = fx::df_rand(&rng, size_t(KD + 1) * H, 0.05f);
    MetalBuffer tb;
    CHECK_OK(g.dev->alloc_shared(taps.size() * 2u, 16384, &tb));
    if (!tb.valid()) return;
    std::memcpy(tb.host_ptr, taps.data(), taps.size() * 2u);
    std::vector<float> hb, hf, sb, sf;
    auto run = [&](Qwen4DFlash2& d, std::vector<float>* h, std::vector<float>* sp) {
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d.encode_ingest(s, 0, tb.view(), 0, N, 0); }));
        std::memcpy(d.x0_scratch().host_ptr, x0.data(), x0.size() * 2u);
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d.encode_block(s, 0, N, KD); }));
        *h = bf_vec(static_cast<const uint16_t*>(d.hfinal().host_ptr), size_t(KD + 1) * H);
        const auto* p = static_cast<const float*>(d.selproj().host_ptr);
        sp->assign(p, p + size_t(KD + 1) * d.config().sel_rank);
    };
    run(*b, &hb, &sb);
    run(*f, &hf, &sf);
    bool finite = true;
    for (float v : hf) finite = finite && std::isfinite(v);
    for (float v : sf) finite = finite && std::isfinite(v);
    const double ch = cosine(hb, hf), cs = cosine(sb, sf);
    std::printf("[k] FITQ 6.00 bpw vs BF16 drafter: hfinal cosine %.4f, selproj cosine %.4f\n", ch, cs);
    CHECK(finite && ch > 0.9 && cs > 0.9);

    // ---- Phase H: fused (P6H) vs unfused (DYNAMO_NO_P6H_DF_OPT=1 path) 0-bit equivalence + optional ABBA bench ----
    Qwen4DFlash2& d = *f;
    if (!d.p6h_opt()) {
        std::printf("[k] p6h A/B: SKIP (DYNAMO_NO_P6H_DF_OPT set or the fused shape gate is closed)\n");
        return;
    }
    constexpr uint32_t kSteps[] = {1, 3, 8, 5, 2, 7, 4, 6};  // verify-style 1..8-row ingests after the 64-row chunk
    uint32_t total = N;
    for (uint32_t r : kSteps) total += r;
    const std::vector<uint16_t> taps2 = fx::df_rand(&rng, size_t(total) * F, 1.7f);
    MetalBuffer tb2;
    CHECK_OK(g.dev->alloc_shared(taps2.size() * 2u, 16384, &tb2));
    if (!tb2.valid()) return;
    std::memcpy(tb2.host_ptr, taps2.data(), taps2.size() * 2u);
    auto ingest_enc = [&](MetalCommandStream& s) -> Status {
        Status st = d.encode_ingest(s, 0, tb2.view(0, uint64_t(N) * F * 2u), 0, N, 0);
        uint32_t pos = N;
        for (uint32_t r : kSteps) {
            if (!st.ok()) return st;
            st = d.encode_ingest(s, 0, tb2.view(uint64_t(pos) * F * 2u, uint64_t(r) * F * 2u), 0, r, pos);
            pos += r;
        }
        return st;
    };
    struct Cap {
        std::vector<uint16_t> h, ring;
        std::vector<float>    sp;
    };
    auto run_cap = [&](bool on, uint32_t kk, Cap* cap, bool wide16 = false) {
        d.set_p6h_wide_bm16(wide16);
        d.set_p6h_opt(on);
        CHECK(d.p6h_opt() == on);
        d.reset_slot(0, 0);
        CHECK_OK(g.run(ingest_enc));
        std::memcpy(d.x0_scratch().host_ptr, x0.data(), size_t(kk + 1) * H * 2u);
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d.encode_block(s, 0, total, kk); }));
        const auto* hp = static_cast<const uint16_t*>(d.hfinal().host_ptr);
        cap->h.assign(hp, hp + size_t(kk + 1) * H);
        const auto* sp = static_cast<const float*>(d.selproj().host_ptr);
        cap->sp.assign(sp, sp + size_t(kk + 1) * d.config().sel_rank);
        const uint16_t* rp = d.ring_host(0);
        cap->ring.assign(rp, rp + d.ring_bytes_per_slot() / 2u);
    };
    for (uint32_t kk : {7u, 4u, 1u}) {
        Cap off, on;
        run_cap(false, kk, &off);
        run_cap(true, kk, &on);
        const bool same_h = off.h.size() == on.h.size() &&
                            std::memcmp(off.h.data(), on.h.data(), off.h.size() * 2u) == 0;
        const bool same_s = off.sp.size() == on.sp.size() &&
                            std::memcmp(off.sp.data(), on.sp.data(), off.sp.size() * 4u) == 0;
        const bool same_r = off.ring.size() == on.ring.size() &&
                            std::memcmp(off.ring.data(), on.ring.data(), off.ring.size() * 2u) == 0;
        std::printf("[k] p6h fused == unfused (k=%u, 64-row + 36 verify-ingest rows): hfinal %s, selproj %s, ring %s\n",
                    kk, same_h ? "0-bit" : "DIFFERS", same_s ? "0-bit" : "DIFFERS", same_r ? "0-bit" : "DIFFERS");
        CHECK(same_h && same_s && same_r);
    }
    {  // Default configuration (gemv_ro1 + BM=16 wide ingest): deterministic and tolerance-equal to unfused.
        Cap off, w1, w2;
        run_cap(false, 7, &off);
        run_cap(true, 7, &w1, true);
        run_cap(true, 7, &w2, true);
        const bool det = w1.h == w2.h && w1.ring == w2.ring &&
                         std::memcmp(w1.sp.data(), w2.sp.data(), w1.sp.size() * 4u) == 0;
        const double c_ring = cosine(bf_vec(off.ring.data(), off.ring.size()), bf_vec(w1.ring.data(), w1.ring.size()));
        const double c_h = cosine(bf_vec(off.h.data(), off.h.size()), bf_vec(w1.h.data(), w1.h.size()));
        std::printf("[k] p6h default (ro1 + wide BM=16) vs unfused: deterministic %s, ring cosine %.6f, hfinal cosine %.6f\n",
                    det ? "yes" : "NO", c_ring, c_h);
        CHECK(det && c_ring > 0.9999 && c_h > 0.999);
    }
    d.set_p6h_wide_bm16(true);
    d.set_p6h_opt(true);

    // ---- Phase J: Split-KV on the real FITQ drafter at a >= 256-key span ----
    if (d.p6j_splitkv()) {
        constexpr uint32_t NJ = 320;  // anchor 320, T <= 8 => span 321..328 >= 256: Split-KV engaged
        const std::vector<uint16_t> tapsj = fx::df_rand(&rng, size_t(NJ) * F, 1.7f);
        MetalBuffer tbj;
        CHECK_OK(g.dev->alloc_shared(tapsj.size() * 2u, 16384, &tbj));
        if (tbj.valid()) {
            std::memcpy(tbj.host_ptr, tapsj.data(), tapsj.size() * 2u);
            auto run_j = [&](bool p6h_on, bool j_on, uint32_t kk, Cap* cap) {
                d.set_p6h_wide_bm16(false);  // strict arm: BM=64 wide ingest => bit-exact fused vs unfused
                d.set_p6h_opt(p6h_on);
                d.set_p6j_splitkv(j_on);
                CHECK(d.p6h_opt() == p6h_on && d.p6j_splitkv() == j_on);
                d.reset_slot(0, 0);
                for (uint32_t pos = 0; pos < NJ; pos += 64) {
                    CHECK_OK(g.run([&](MetalCommandStream& s) {
                        return d.encode_ingest(s, 0, tbj.view(uint64_t(pos) * F * 2u, uint64_t(64) * F * 2u), 0, 64, pos);
                    }));
                }
                std::memcpy(d.x0_scratch().host_ptr, x0.data(), size_t(kk + 1) * H * 2u);
                CHECK_OK(g.run([&](MetalCommandStream& s) { return d.encode_block(s, 0, NJ, kk); }));
                const auto* hp = static_cast<const uint16_t*>(d.hfinal().host_ptr);
                cap->h.assign(hp, hp + size_t(kk + 1) * H);
                const auto* sp = static_cast<const float*>(d.selproj().host_ptr);
                cap->sp.assign(sp, sp + size_t(kk + 1) * d.config().sel_rank);
                const uint16_t* rp = d.ring_host(0);
                cap->ring.assign(rp, rp + d.ring_bytes_per_slot() / 2u);
            };
            for (uint32_t kk : {7u, 4u, 1u}) {
                Cap fu, un, fu2, off;
                run_j(true, true, kk, &fu);    // fused: split + merge_rot2048
                run_j(false, true, kk, &un);   // unfused: split + plain merge -> att_ -> rot_in
                run_j(true, true, kk, &fu2);
                run_j(true, false, kk, &off);  // rollback: qw4_df_attn + rot2d
                const bool same = fu.h == un.h && fu.ring == un.ring &&
                                  std::memcmp(fu.sp.data(), un.sp.data(), fu.sp.size() * 4u) == 0;
                const bool det = fu.h == fu2.h && fu.ring == fu2.ring &&
                                 std::memcmp(fu.sp.data(), fu2.sp.data(), fu.sp.size() * 4u) == 0;
                const double ch = cosine(bf_vec(off.h.data(), off.h.size()), bf_vec(fu.h.data(), fu.h.size()));
                const double cr = cosine(bf_vec(off.ring.data(), off.ring.size()), bf_vec(fu.ring.data(), fu.ring.size()));
                std::printf("[k] p6j (anchor %u, k=%u, split-KV engaged): fused merge_rot2048 == unfused merge+rot_in %s, "
                            "2x repeat %s, vs rollback: hfinal cosine %.6f, ring cosine %.6f\n",
                            NJ, kk, same ? "0-bit" : "DIFFERS", det ? "0-bit" : "DIFFERS", ch, cr);
                CHECK(same && det && ch > 0.9999 && cr > 0.99999);
            }
        }
        d.set_p6j_splitkv(true);
        d.set_p6h_wide_bm16(true);
        d.set_p6h_opt(true);
    }

    // Phase J paired ABBA (always on; ~1 min): encode_block(T = 8), Split-KV ON vs DYNAMO_NO_P6J_DF_SPLITKV=1.
    p6j_abba_drafter(g, d, "FITQ");
    d.set_p6h_wide_bm16(true);
    d.set_p6h_opt(true);

    // Opt-in paired ABBA bench: DYNAMO_BENCH_P6H_DF=1 (normal ctest stays fast).
    if (const char* be = std::getenv("DYNAMO_BENCH_P6H_DF"); be != nullptr && std::string_view(be) == "1") {
        constexpr int kReps = 8;  // encodes per frame (amortises frame / commit overhead)
        struct Cfg {
            const char* name;
            bool        on, ro1, nax16, wide16;
        };
        constexpr int kCfg = 3;
        const Cfg cfgs[kCfg] = {{"unfused", false, false, false, false},
                                {"p6h-default", true, true, false, true},
                                {"block-nax16", true, true, true, true}};
        auto apply = [&](const Cfg& c) {
            d.set_p6h_wide_bm16(c.wide16);
            d.set_p6h_opt(c.on);
            d.set_p6h_gemv_ro1(c.ro1);
            d.set_p6h_nax16(c.nax16);
        };
        // Within-process paired ABBA: configs alternate forward / reverse every round; round 0 (warmup) is dropped
        // (AGENTS.md §6). Reports median wall / GPU microseconds per encode and the GPU speedup vs unfused.
        auto bench = [&](const char* name, const std::function<Status(MetalCommandStream&)>& fn) {
            std::vector<double> wall[kCfg], gpu[kCfg];
            for (int round = 0; round < 9; ++round) {
                for (int q = 0; q < kCfg; ++q) {
                    const int ci = (round & 1) ? kCfg - 1 - q : q;
                    apply(cfgs[ci]);
                    const auto t0 = std::chrono::steady_clock::now();
                    CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                        for (int i = 0; i < kReps; ++i) {
                            const Status st = fn(s);
                            if (!st.ok()) return st;
                        }
                        return Status::Ok();
                    }));
                    if (round == 0) continue;
                    wall[ci].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                                       kReps);
                    gpu[ci].push_back(g.s->last_gpu_duration_us() / kReps);
                }
            }
            auto med = [](std::vector<double>& v) {
                if (v.empty()) return 0.0;
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            double mg[kCfg], mw[kCfg];
            for (int i = 0; i < kCfg; ++i) {
                mg[i] = med(gpu[i]);
                mw[i] = med(wall[i]);
            }
            std::printf("[bench p6h] %-24s GPU/wall us:", name);
            for (int i = 0; i < kCfg; ++i) {
                std::printf("  %s %7.1f/%7.1f (%.2fx)", cfgs[i].name, mg[i], mw[i], mg[i] > 0 ? mg[0] / mg[i] : 0.0);
            }
            std::printf("\n");
        };
        apply(cfgs[0]);
        d.reset_slot(0, 0);
        CHECK_OK(g.run(ingest_enc));
        for (uint32_t kk : {7u, 5u, 3u, 1u}) {
            const std::string nm = "encode_block T=" + std::to_string(kk + 1);
            bench(nm.c_str(), [&](MetalCommandStream& s) { return d.encode_block(s, 0, total, kk); });
        }
        const std::vector<uint16_t> taps3 = fx::df_rand(&rng, size_t(128) * F, 1.7f);
        MetalBuffer tb3;
        CHECK_OK(g.dev->alloc_shared(taps3.size() * 2u, 16384, &tb3));
        if (tb3.valid()) {
            std::memcpy(tb3.host_ptr, taps3.data(), taps3.size() * 2u);
            for (uint32_t rows : {1u, 4u, 8u, 16u, 64u, 128u}) {
                const std::string nm = "encode_ingest rows=" + std::to_string(rows);
                bench(nm.c_str(), [&](MetalCommandStream& s) {
                    return d.encode_ingest(s, 0, tb3.view(0, uint64_t(rows) * F * 2u), 0, rows, 0);
                });
            }
        }
        apply(cfgs[1]);
    }
    d.set_p6h_wide_bm16(true);
}

void df2_cleanup_fixtures() {
    if (g_df_scratch.empty()) return;
    const std::string cmd = "rm -rf '" + g_df_scratch + "'";
    CHECK(std::system(cmd.c_str()) == 0);
}

} // namespace

// ---- m. Phase H fused kernels vs the unfused chains, T = 1..16, no staged weights needed ----------------------
inline uint32_t df_div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
struct DfNormP { uint32_t rows, dim, x_stride, y_stride; float eps; uint32_t p0, p1, p2; };
struct DfConvP { uint32_t T, H, gs, G, branch, has_res, p0, p1; };
struct DfSwP { uint32_t T, I, p0, p1; };
struct DfRotP { uint32_t rows, cols, x_stride, out_stride, flags, p0, p1, p2; };
struct DfFuseP {
    uint32_t T = 0, H = 0, group_size = 0, G = 0, branch = 0, has_res = 0, nsign = 0, slot_stride = 0;
    uint32_t out_stride = 0, x_stride = 0, bf16 = 0, rs_stride = 0;
    float    eps = 0.0f;
    uint32_t nblk = 1, grid_blk = 1, pad4 = 0;
};
static_assert(sizeof(DfFuseP) == 64 && sizeof(DfNormP) == 32 && sizeof(DfConvP) == 32 && sizeof(DfRotP) == 32, "ABI");

void section_df2_p6h_kernels() {
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[m] p6h kernels: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    MetalPipeline p_norm, p_conv, p_sw, p_rot, p_rn_rot, p_c1, p_c0, p_swr, p_r2d;
    CHECK_OK(g.dev->get_pipeline("qw4_df_rmsnorm", &p_norm));
    CHECK_OK(g.dev->get_pipeline("qw4_df_dyn_conv", &p_conv));
    CHECK_OK(g.dev->get_pipeline("qw4_df_swiglu", &p_sw));
    CHECK_OK(g.dev->get_pipeline("dyn_fitq_rot_in_b2048", &p_rot));
    CHECK_OK(g.dev->get_pipeline("qw4_df_rmsnorm_rot2048", &p_rn_rot));
    CHECK_OK(g.dev->get_pipeline("qw4_df_conv1_rmsnorm_rot2048", &p_c1));
    CHECK_OK(g.dev->get_pipeline("qw4_df_conv0_rot2048", &p_c0));
    CHECK_OK(g.dev->get_pipeline("qw4_df_swiglu_rot2048", &p_swr));
    CHECK_OK(g.dev->get_pipeline("qw4_df_rot2048_2d", &p_r2d));
    constexpr uint32_t H = 2048, GS = 128, G = H / GS, kMaxT = 16, kMaxI = 10240, kSlot = 16u * kMaxI;
    uint64_t rng = 0x6A11ull;
    auto mk = [&](uint64_t bytes) {
        MetalBuffer b;
        CHECK_OK(g.dev->alloc_shared(std::max<uint64_t>(bytes, 256), 256, &b));
        if (b.host_ptr != nullptr) std::memset(b.host_ptr, 0, b.size);
        return b;
    };
    auto put16 = [&](MetalBuffer& b, const std::vector<uint16_t>& v) { std::memcpy(b.host_ptr, v.data(), v.size() * 2u); };
    std::vector<MetalBuffer> sg(10);
    for (MetalBuffer& b : sg) {
        b = mk(kMaxI / 8u);
        auto* w = static_cast<uint32_t*>(b.host_ptr);
        for (uint32_t i = 0; i < kMaxI / 32u; ++i) w[i] = uint32_t(fx::df_splitmix(&rng) >> 17);
    }
    MetalBuffer w_ln = mk(H * 2), base = mk(4 * H * 2), dynb = mk(kMaxT * 4 * G * 2);
    put16(w_ln, fx::df_rand(&rng, H, 0.3f, 1.0f));
    put16(base, fx::df_rand(&rng, 4 * H, 0.5f));
    put16(dynb, fx::df_rand(&rng, size_t(kMaxT) * 4 * G, 0.5f));
    MetalBuffer xin = mk(kMaxT * (H + 64) * 2), res = mk(kMaxT * H * 2), o_in = mk(kMaxT * H * 2);
    MetalBuffer gin = mk(kMaxT * 6144 * 2), uin = mk(kMaxT * 6144 * 2), xbig = mk(kMaxT * (kMaxI + 64) * 2);
    put16(xin, fx::df_rand(&rng, size_t(kMaxT) * (H + 64), 2.0f));
    put16(res, fx::df_rand(&rng, size_t(kMaxT) * H, 2.0f));
    put16(o_in, fx::df_rand(&rng, size_t(kMaxT) * H, 2.0f));
    put16(gin, fx::df_rand(&rng, size_t(kMaxT) * 6144, 3.0f));
    put16(uin, fx::df_rand(&rng, size_t(kMaxT) * 6144, 3.0f));
    put16(xbig, fx::df_rand(&rng, size_t(kMaxT) * (kMaxI + 64), 2.0f));
    MetalBuffer y_u = mk(kMaxT * H * 2), y_f = mk(kMaxT * H * 2), n_u = mk(kMaxT * H * 2), n_f = mk(kMaxT * H * 2);
    MetalBuffer xo_u = mk(kMaxT * H * 2), xo_f = mk(kMaxT * H * 2), c_u = mk(kMaxT * H * 2), m_u = mk(kMaxT * 6144 * 2);
    MetalBuffer rot_ref = mk(10ull * kSlot * 4), rot_fus = mk(10ull * kSlot * 4), rs = mk(10 * 16 * 4);
    auto same = [](const MetalBuffer& a, const MetalBuffer& b, uint64_t bytes) {
        return std::memcmp(a.host_ptr, b.host_ptr, bytes) == 0;
    };
    auto rot_ref_run = [&](MetalCommandStream& s, const MetalBuffer& x, uint32_t x_stride, uint32_t rows, uint32_t cols,
                           const MetalBuffer& sign, uint32_t slot) {
        DfRotP p{rows, cols, x_stride, cols, 1u, 0u, 0u, 0u};
        const BufferView b[3] = {x.view(), sign.view(), rot_ref.view(uint64_t(slot) * kSlot * 4, uint64_t(rows) * cols * 4)};
        s.dispatch_threadgroups(p_rot, df_div_up(rows, 8), 1, 1, 256, 1, 1, b, 3, &p, sizeof p);
    };
    const auto bar = [](MetalCommandStream& s) { s.stage_barrier(StageBarrier::DispatchToDispatch); };
    const uint32_t Ts[] = {1, 2, 3, 4, 7, 8, 9, 12, 15, 16};
    const int fails0 = g_fail;
    // (1) rmsnorm + nsign rotations
    for (uint32_t T : Ts) {
        for (uint32_t nsign : {1u, 3u, 10u}) {
            CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                DfNormP np{T, H, H + 64, H, 1e-6f, 0, 0, 0};
                const BufferView nb[3] = {xin.view(), w_ln.view(), y_u.view()};
                s.dispatch_threadgroups(p_norm, T, 1, 1, 256, 1, 1, nb, 3, &np, sizeof np);
                bar(s);
                for (uint32_t i = 0; i < nsign; ++i) rot_ref_run(s, y_u, H, T, H, sg[i], i);
                DfFuseP fp;
                fp.T = T; fp.H = H; fp.nsign = nsign; fp.slot_stride = kSlot; fp.out_stride = H; fp.x_stride = H + 64;
                fp.rs_stride = 16; fp.eps = 1e-6f;
                BufferView b[15] = {xin.view(), w_ln.view(), y_f.view(), rot_fus.view()};
                for (uint32_t i = 0; i < 10; ++i) b[4 + i] = sg[i < nsign ? i : 0].view();
                b[14] = rs.view();
                s.dispatch_threadgroups(p_rn_rot, T, 1, 1, 256, 1, 1, b, 15, &fp, sizeof fp);
                return Status::Ok();
            }));
            bool ok = same(y_u, y_f, uint64_t(T) * H * 2);
            for (uint32_t i = 0; i < nsign; ++i) {
                ok = ok && std::memcmp(static_cast<const char*>(rot_ref.host_ptr) + uint64_t(i) * kSlot * 4,
                                       static_cast<const char*>(rot_fus.host_ptr) + uint64_t(i) * kSlot * 4,
                                       uint64_t(T) * H * 4) == 0;
            }
            CHECK(ok);
        }
    }
    // (2) conv(branch 1) + rmsnorm + rotation, with / without residual, aliased and not
    for (uint32_t T : Ts) {
        for (uint32_t has_res : {0u, 1u}) {
            for (uint32_t alias : {0u, 1u}) {
                if (alias != 0 && has_res == 0) continue;
                std::memcpy(xo_u.host_ptr, res.host_ptr, uint64_t(T) * H * 2);
                std::memcpy(xo_f.host_ptr, res.host_ptr, uint64_t(T) * H * 2);
                CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                    DfConvP cp{T, H, GS, G, 1u, has_res, 0u, 0u};
                    const MetalBuffer& rsrc = alias ? xo_u : res;
                    const BufferView cb[5] = {o_in.view(), dynb.view(), base.view(), rsrc.view(), xo_u.view()};
                    s.dispatch_threadgroups(p_conv, df_div_up(H, 256), T, 1, 256, 1, 1, cb, 5, &cp, sizeof cp);
                    bar(s);
                    DfNormP np{T, H, H, H, 1e-6f, 0, 0, 0};
                    const BufferView nb[3] = {xo_u.view(), w_ln.view(), n_u.view()};
                    s.dispatch_threadgroups(p_norm, T, 1, 1, 256, 1, 1, nb, 3, &np, sizeof np);
                    bar(s);
                    rot_ref_run(s, n_u, H, T, H, sg[0], 0);
                    DfFuseP fp;
                    fp.T = T; fp.H = H; fp.group_size = GS; fp.G = G; fp.branch = 1; fp.has_res = has_res; fp.nsign = 1;
                    fp.slot_stride = kSlot; fp.out_stride = H; fp.rs_stride = 16; fp.eps = 1e-6f;
                    const MetalBuffer& fres = alias ? xo_f : res;
                    const BufferView b[10] = {o_in.view(), dynb.view(), base.view(), fres.view(), w_ln.view(),
                                              xo_f.view(), n_f.view(), rot_fus.view(), sg[0].view(), rs.view()};
                    s.dispatch_threadgroups(p_c1, T, 1, 1, 256, 1, 1, b, 10, &fp, sizeof fp);
                    return Status::Ok();
                }));
                CHECK(same(xo_u, xo_f, uint64_t(T) * H * 2) && same(n_u, n_f, uint64_t(T) * H * 2) &&
                      std::memcmp(rot_ref.host_ptr, rot_fus.host_ptr, uint64_t(T) * H * 4) == 0);
            }
        }
    }
    // (3) conv(branch 0) + 2 / 3 rotations
    for (uint32_t T : Ts) {
        for (uint32_t nsign : {2u, 3u}) {
            CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                DfConvP cp{T, H, GS, G, 0u, 0u, 0u, 0u};
                const BufferView cb[5] = {n_u.view(), dynb.view(), base.view(), n_u.view(), c_u.view()};
                s.dispatch_threadgroups(p_conv, df_div_up(H, 256), T, 1, 256, 1, 1, cb, 5, &cp, sizeof cp);
                bar(s);
                for (uint32_t i = 0; i < nsign; ++i) rot_ref_run(s, c_u, H, T, H, sg[i], i);
                DfFuseP fp;
                fp.T = T; fp.H = H; fp.group_size = GS; fp.G = G; fp.nsign = nsign; fp.slot_stride = kSlot;
                fp.out_stride = H; fp.rs_stride = 16;
                const BufferView b[8] = {n_u.view(), dynb.view(), base.view(), rot_fus.view(), sg[0].view(),
                                         sg[nsign > 1 ? 1 : 0].view(), sg[nsign > 2 ? 2 : 0].view(), rs.view()};
                s.dispatch_threadgroups(p_c0, T, 1, 1, 256, 1, 1, b, 8, &fp, sizeof fp);
                return Status::Ok();
            }));
            bool ok = true;
            for (uint32_t i = 0; i < nsign; ++i) {
                ok = ok && std::memcmp(static_cast<const char*>(rot_ref.host_ptr) + uint64_t(i) * kSlot * 4,
                                       static_cast<const char*>(rot_fus.host_ptr) + uint64_t(i) * kSlot * 4,
                                       uint64_t(T) * H * 4) == 0;
            }
            CHECK(ok);
        }
    }
    // (4) swiglu + rotation (I = 2048 / 4096 / 6144), FP32 mode bitwise and BF16 operand mode (bits + row sums)
    for (uint32_t T : Ts) {
        for (uint32_t I : {2048u, 4096u, 6144u}) {
            for (uint32_t bf16 : {0u, 1u}) {
                CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                    DfSwP sp{T, I, 0u, 0u};
                    const BufferView sb[3] = {gin.view(), uin.view(), m_u.view()};
                    s.dispatch_threadgroups(p_sw, df_div_up(I, 256), T, 1, 256, 1, 1, sb, 3, &sp, sizeof sp);
                    bar(s);
                    rot_ref_run(s, m_u, I, T, I, sg[0], 0);
                    DfFuseP fp;
                    fp.T = T; fp.H = I; fp.nsign = 1; fp.slot_stride = kSlot; fp.out_stride = I; fp.bf16 = bf16;
                    fp.rs_stride = 16; fp.nblk = I / 2048u; fp.grid_blk = bf16 ? 1u : fp.nblk;
                    const BufferView b[5] = {gin.view(), uin.view(), rot_fus.view(), sg[0].view(), rs.view()};
                    s.dispatch_threadgroups(p_swr, fp.grid_blk, T, 1, 32, 1, 1, b, 5, &fp, sizeof fp);
                    return Status::Ok();
                }));
                CHECK(bf16 ? true : std::memcmp(rot_ref.host_ptr, rot_fus.host_ptr, uint64_t(T) * I * 4) == 0);
                if (bf16) {
                    bool ok = true;
                    const auto* rf = static_cast<const float*>(rot_ref.host_ptr);
                    const auto* xb = static_cast<const uint16_t*>(rot_fus.host_ptr);
                    const auto* rsum = static_cast<const float*>(rs.host_ptr);
                    for (uint32_t t = 0; t < T; ++t) {
                        double sum = 0.0;
                        for (uint32_t i = 0; i < I; ++i) {
                            uint32_t u;
                            std::memcpy(&u, &rf[size_t(t) * I + i], 4);
                            u += 0x7FFFu + ((u >> 16) & 1u);
                            const uint16_t want = uint16_t(u >> 16);
                            ok = ok && xb[size_t(t) * I + i] == want;
                            const uint32_t fb = uint32_t(want) << 16;
                            float v;
                            std::memcpy(&v, &fb, 4);
                            sum += v;
                        }
                        ok = ok && std::fabs(double(rsum[t]) - sum) <= 1e-4 * std::max(1.0, std::fabs(sum)) + 1e-3;
                    }
                    CHECK(ok);
                }
            }
        }
    }
    // (5) parallel rot_in_2048 (cols 2048 / 6144 / 10240, strided input), FP32 bitwise
    for (uint32_t T : Ts) {
        for (uint32_t cols : {2048u, 6144u, 10240u}) {
            CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                rot_ref_run(s, xbig, kMaxI + 64, T, cols, sg[0], 0);
                DfFuseP fp;
                fp.T = T; fp.H = cols; fp.out_stride = cols; fp.x_stride = kMaxI + 64; fp.slot_stride = kSlot;
                fp.rs_stride = 16; fp.nblk = cols / 2048u; fp.grid_blk = fp.nblk;
                const BufferView b[4] = {xbig.view(), sg[0].view(), rot_fus.view(), rs.view()};
                s.dispatch_threadgroups(p_r2d, fp.grid_blk, T, 1, 32, 1, 1, b, 4, &fp, sizeof fp);
                return Status::Ok();
            }));
            CHECK(std::memcmp(rot_ref.host_ptr, rot_fus.host_ptr, uint64_t(T) * cols * 4) == 0);
        }
    }
    std::printf("[m] p6h fused kernels == unfused chains (rmsnorm_rot x{1,3,10}, conv1_rmsnorm_rot +/-res +/-alias, "
                "conv0_rot x{2,3}, swiglu_rot I{2048,4096,6144} FP32+BF16, rot2d cols{2048,6144,10240}) for T in "
                "{1,2,3,4,7,8,9,12,15,16}: %s\n", g_fail == fails0 ? "0-bit" : "FAIL");
}

// ---- n. DYNAMO_NO_P6H_DF_OPT=1 rollback (staged FITQ drafter) -----------------------------------------------
void section_df2_p6h_rollback() {
    const std::string fitq_dir = staged("Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw");
    if (!file_exists(fitq_dir)) {
        std::printf("[n] p6h rollback: SKIP (staged FITQ drafter absent)\n");
        return;
    }
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[n] p6h rollback: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    auto load = [&](std::unique_ptr<Qwen4DFlash2>* out) {
        DFlash2Options o;
        o.path = fitq_dir;
        o.slots = 1;
        o.target_hidden = 2048;
        o.target_vocab = 248320;
        o.target_tap_layers_allowed_max = 38;
        o.expected_target_config_sha256 = k35bTargetConfigSha256;
        CHECK_OK(Qwen4DFlash2::load(*g.dev, o, out));
    };
    ::unsetenv("DYNAMO_NO_P6H_DF_OPT");
    std::unique_ptr<Qwen4DFlash2> on, off;
    load(&on);
    ::setenv("DYNAMO_NO_P6H_DF_OPT", "1", 1);
    load(&off);
    ::unsetenv("DYNAMO_NO_P6H_DF_OPT");
    if (!on || !off) return;
    CHECK(on->p6h_opt());
    CHECK(!off->p6h_opt());
    off->set_p6h_opt(true);  // the test setter must not override the env rollback
    CHECK(!off->p6h_opt());
    std::printf("[n] DYNAMO_NO_P6H_DF_OPT=1: p6h_opt() == %d (default load: %d)\n", int(off->p6h_opt()), int(on->p6h_opt()));
    // The env-rolled-back drafter and the default drafter forced off produce identical bits.
    const uint32_t F = on->config().fc_in(), H = 2048;
    uint64_t rng = 77;
    const std::vector<uint16_t> taps = fx::df_rand(&rng, size_t(24) * F, 1.7f);
    const std::vector<uint16_t> x0 = fx::df_rand(&rng, size_t(8) * H, 0.05f);
    MetalBuffer tb;
    CHECK_OK(g.dev->alloc_shared(taps.size() * 2u, 16384, &tb));
    if (!tb.valid()) return;
    std::memcpy(tb.host_ptr, taps.data(), taps.size() * 2u);
    std::vector<uint16_t> h_off, h_on;
    auto run = [&](Qwen4DFlash2& d, std::vector<uint16_t>* h) {
        CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
            Status st = d.encode_ingest(s, 0, tb.view(0, uint64_t(16) * F * 2u), 0, 16, 0);
            if (!st.ok()) return st;
            return d.encode_ingest(s, 0, tb.view(uint64_t(16) * F * 2u, uint64_t(8) * F * 2u), 0, 8, 16);
        }));
        std::memcpy(d.x0_scratch().host_ptr, x0.data(), x0.size() * 2u);
        CHECK_OK(g.run([&](MetalCommandStream& s) { return d.encode_block(s, 0, 24, 7); }));
        const auto* hp = static_cast<const uint16_t*>(d.hfinal().host_ptr);
        h->assign(hp, hp + size_t(8) * H);
    };
    run(*off, &h_off);
    on->set_p6h_wide_bm16(false);  // strict arm: BM=64 wide ingest => bit-exact vs unfused
    on->set_p6h_opt(false);
    std::vector<uint16_t> h_forced;
    run(*on, &h_forced);
    on->set_p6h_opt(true);
    run(*on, &h_on);
    CHECK(h_off == h_forced);
    CHECK(h_off == h_on);
    std::printf("[n] env-rollback == forced-off == fused (gemv_ro1, BM=64 wide): hfinal %s\n",
                (h_off == h_forced && h_off == h_on) ? "0-bit" : "DIFFERS");
    // Default arm (BM=16 wide ingest): tolerance-equal to the rolled-back drafter.
    on->set_p6h_wide_bm16(true);
    std::vector<uint16_t> h_d1, h_d2;
    run(*on, &h_d1);
    run(*on, &h_d2);
    const double cd = cosine(bf_vec(h_off.data(), h_off.size()), bf_vec(h_d1.data(), h_d1.size()));
    CHECK(h_d1 == h_d2 && cd > 0.999);
    std::printf("[n] default (BM=16 wide ingest): deterministic %s, hfinal cosine vs rollback %.6f\n",
                h_d1 == h_d2 ? "yes" : "NO", cd);
    // DYNAMO_NO_P6H_NAX_BM16=1 at load disables the wide BM=16 ingest (and stays disabled through the setters).
    ::setenv("DYNAMO_NO_P6H_NAX_BM16", "1", 1);
    std::unique_ptr<Qwen4DFlash2> nobm;
    load(&nobm);
    ::unsetenv("DYNAMO_NO_P6H_NAX_BM16");
    if (nobm) {
        CHECK(nobm->p6h_opt());
        CHECK(!nobm->p6h_wide_bm16());
        nobm->set_p6h_wide_bm16(true);
        CHECK(!nobm->p6h_wide_bm16());
        std::vector<uint16_t> h_nb;
        run(*nobm, &h_nb);
        CHECK(h_nb == h_off);  // BM=64 wide ingest + gemv_ro1 => bit-exact vs the rolled-back drafter
        std::printf("[n] DYNAMO_NO_P6H_NAX_BM16=1: p6h_wide_bm16() == %d, hfinal %s unfused\n",
                    int(nobm->p6h_wide_bm16()), h_nb == h_off ? "0-bit ==" : "DIFFERS from");
    }
}

// ---- p. Phase J: GQA Split-KV attention + merge / merge_rot2048 (kernel level, no staged weights) -----------------
struct DfSplitP {  // Qw4DfSplitParams
    uint32_t T = 0, pos0 = 0, nq = 0, nkv = 0, hd = 128, ring_cap = 0, ctx_lo = 0, n_splits = 0;
    uint32_t chunk = 0, bf16 = 0, out_stride = 0, nblk = 0, grid_blk = 0, out_f32 = 0, p1 = 0, p2 = 0;
    float    scale = 0.0f;
    uint32_t p3 = 0, p4 = 0, p5 = 0;
};
struct DfAttnP {  // Qw4DfAttnParams
    uint32_t T = 0, pos0 = 0, nq = 0, nkv = 0, hd = 128, ring_cap = 0, ctx_lo = 0, p0 = 0;
    float    scale = 0.0f;
    uint32_t p1 = 0, p2 = 0, p3 = 0;
};
static_assert(sizeof(DfSplitP) == 80 && offsetof(DfSplitP, n_splits) == 28 && offsetof(DfSplitP, chunk) == 32 &&
                  offsetof(DfSplitP, bf16) == 36 && offsetof(DfSplitP, grid_blk) == 48 &&
                  offsetof(DfSplitP, out_f32) == 52 && offsetof(DfSplitP, scale) == 64 && sizeof(DfAttnP) == 48 &&
                  offsetof(DfAttnP, scale) == 32,
              "ABI");

static uint16_t df_ra16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// FP64 oracle of causal GQA attention over the ring: out[t, hq * 128 + d].
static void df_attn_oracle(const std::vector<float>& q, const std::vector<float>& kf, const std::vector<float>& vf,
                           uint32_t T, uint32_t pos0, uint32_t nq, uint32_t nkv, uint32_t ring_cap, uint32_t ctx_lo,
                           std::vector<double>* out) {
    constexpr uint32_t hd = 128;
    const uint32_t     G = nq / nkv, kvd = nkv * hd, qd = nq * hd;
    const double       scale = double(1.0f / std::sqrt(float(hd)));
    out->assign(size_t(T) * qd, 0.0);
    std::vector<double> sc, acc(hd);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t hq = 0; hq < nq; ++hq) {
            const uint32_t hk = hq / G, n = pos0 + t - ctx_lo + 1;
            sc.resize(n);
            double mx = -INFINITY;
            for (uint32_t i = 0; i < n; ++i) {
                const float* kr = kf.data() + size_t((ctx_lo + i) % ring_cap) * kvd + size_t(hk) * hd;
                const float* qr = q.data() + size_t(t) * qd + size_t(hq) * hd;
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += double(qr[d]) * double(kr[d]);
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            double sum = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                const double e = std::exp(sc[i] - mx);
                sum += e;
                const float* vr = vf.data() + size_t((ctx_lo + i) % ring_cap) * kvd + size_t(hk) * hd;
                for (uint32_t d = 0; d < hd; ++d) acc[d] += e * double(vr[d]);
            }
            for (uint32_t d = 0; d < hd; ++d) (*out)[size_t(t) * qd + size_t(hq) * hd + d] = acc[d] / sum;
        }
    }
}

static double df_rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        num += (got[i] - ref[i]) * (got[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// Every element within one BF16 ulp (2^-7 relative; a 1-ulp rounding flip) plus an absolute floor.
static bool df_within_ulp(const std::vector<double>& got, const std::vector<double>& ref, double floor_abs) {
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        if (std::fabs(got[i] - ref[i]) > 0x1p-7 * std::max(std::fabs(got[i]), std::fabs(ref[i])) + floor_abs) return false;
    }
    return true;
}

static std::vector<double> df_to_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

void section_df2_p6j_kernels() {
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[p] p6j kernels: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    MetalPipeline p_attn, p_split, p_merge, p_merge_rot, p_r2d;
    CHECK_OK(g.dev->get_pipeline("qw4_df_attn", &p_attn));
    CHECK_OK(g.dev->get_pipeline("qw4_df_attn_split", &p_split));
    CHECK_OK(g.dev->get_pipeline("qw4_df_attn_merge", &p_merge));
    CHECK_OK(g.dev->get_pipeline("qw4_df_attn_merge_rot2048", &p_merge_rot));
    CHECK_OK(g.dev->get_pipeline("qw4_df_rot2048_2d", &p_r2d));
    CHECK(p_split.max_threads_per_threadgroup >= 256);
    constexpr uint32_t hd = 128, kMaxSplits = 16, kMaxT = 16;
    const auto bar = [](MetalCommandStream& s) { s.stage_barrier(StageBarrier::DispatchToDispatch); };
    auto mk = [&](uint64_t bytes) {
        MetalBuffer b;
        CHECK_OK(g.dev->alloc_shared(std::max<uint64_t>(bytes, 256), 256, &b));
        if (b.host_ptr != nullptr) std::memset(b.host_ptr, 0, b.size);
        return b;
    };
    uint64_t rng = 0x6A5Aull;
    int      cases = 0, bad_cases = 0;
    double   worst_f32 = 0.0, worst_old = 0.0;

    // One data set (shape, kv_len = context keys, T, ctx_lo selector), every split plan in `plans`.
    struct Plan {
        uint32_t ns, chunk;  // chunk == 0: auto = max(32, round_up(ceil(span / ns), 32))
    };
    auto run_case = [&](uint32_t nq, uint32_t nkv, uint32_t kvl, uint32_t T, uint32_t ctx_sel, bool rot_check,
                        const std::vector<Plan>& plans) {
        const uint32_t G = nq / nkv, kvd = nkv * hd, qd = nq * hd;
        const uint32_t ring_cap = (kvl + T + 64u <= 2112u) ? 2112u : kvl + T + 64u;
        const uint32_t ctx_lo = ctx_sel == 0 ? 0u : (ctx_sel == 1 ? ring_cap - kvl / 2u : 3u * ring_cap + 7u);
        const uint32_t pos0 = ctx_lo + kvl, span = pos0 + T - ctx_lo;
        const int      fails_before = g_fail;
        // Ring: NaN poison everywhere, live rows [ctx_lo, pos0 + T) get data (masking / wrap bugs show up as NaN).
        std::vector<uint16_t> kb(size_t(ring_cap) * kvd, 0x7FC0u), vb(size_t(ring_cap) * kvd, 0x7FC0u);
        const std::vector<uint16_t> kd = fx::df_rand(&rng, size_t(span) * kvd, 1.0f);
        const std::vector<uint16_t> vd = fx::df_rand(&rng, size_t(span) * kvd, 1.0f);
        for (uint32_t i = 0; i < span; ++i) {
            const size_t row = size_t((ctx_lo + i) % ring_cap) * kvd;
            std::memcpy(&kb[row], &kd[size_t(i) * kvd], size_t(kvd) * 2u);
            std::memcpy(&vb[row], &vd[size_t(i) * kvd], size_t(kvd) * 2u);
        }
        const std::vector<uint16_t> qb = fx::df_rand(&rng, size_t(T) * qd, 3.0f);
        MetalBuffer bq = mk(qb.size() * 2u), bk = mk(kb.size() * 2u), bv = mk(vb.size() * 2u);
        std::memcpy(bq.host_ptr, qb.data(), qb.size() * 2u);
        std::memcpy(bk.host_ptr, kb.data(), kb.size() * 2u);
        std::memcpy(bv.host_ptr, vb.data(), vb.size() * 2u);
        const uint64_t part_n = uint64_t(kMaxT) * nq * kMaxSplits;
        MetalBuffer pm = mk(part_n * 4), pl = mk(part_n * 4), po = mk(part_n * hd * 4);
        MetalBuffer o_old = mk(size_t(T) * qd * 2u), o_b = mk(size_t(T) * qd * 2u), o_f = mk(size_t(T) * qd * 4u);
        const std::vector<float> qf = bf_vec(qb.data(), qb.size()), kf = bf_vec(kb.data(), kb.size()),
                                 vf = bf_vec(vb.data(), vb.size());  // NaN rows are never read by the oracle
        std::vector<double> ref;
        df_attn_oracle(qf, kf, vf, T, pos0, nq, nkv, ring_cap, ctx_lo, &ref);
        const float scale = 1.0f / std::sqrt(float(hd));
        // The unsplit kernel (the rollback path) once per data set.
        {
            DfAttnP ap;
            ap.T = T; ap.pos0 = pos0; ap.nq = nq; ap.nkv = nkv; ap.ring_cap = ring_cap; ap.ctx_lo = ctx_lo; ap.scale = scale;
            CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                const BufferView b[4] = {bq.view(), bk.view(), bv.view(), o_old.view()};
                s.dispatch_threadgroups(p_attn, nq, T, 1, 128, 1, 1, b, 4, &ap, sizeof ap);
                return Status::Ok();
            }));
        }
        const std::vector<double> old_v = df_to_d(bf_vec(static_cast<const uint16_t*>(o_old.host_ptr), size_t(T) * qd));
        CHECK(df_within_ulp(old_v, ref, 5e-6));
        for (const Plan& pl_ : plans) {
            const uint32_t ns = pl_.ns;
            const uint32_t chunk = pl_.chunk != 0 ? pl_.chunk : std::max(32u, df_div_up(df_div_up(span, ns), 32u) * 32u);
            if (uint64_t(ns) * chunk < span) continue;  // plan must cover the span
            DfSplitP sp;
            sp.T = T; sp.pos0 = pos0; sp.nq = nq; sp.nkv = nkv; sp.ring_cap = ring_cap; sp.ctx_lo = ctx_lo;
            sp.n_splits = ns; sp.chunk = chunk; sp.scale = scale;
            DfSplitP spf = sp;
            spf.out_f32 = 1;
            std::memset(pm.host_ptr, 0xFF, size_t(pm.size));  // NaN poison: every (t, hq, split) slot must be written
            std::memset(pl.host_ptr, 0xFF, size_t(pl.size));
            std::memset(po.host_ptr, 0xFF, size_t(po.size));
            auto run_split = [&](MetalCommandStream& s) -> Status {
                const BufferView b[6] = {bq.view(), bk.view(), bv.view(), pm.view(), pl.view(), po.view()};
                s.dispatch_threadgroups(p_split, nkv, T, ns, G * 32u, 1, 1, b, 6, &sp, sizeof sp);
                bar(s);
                const BufferView m1[4] = {pm.view(), pl.view(), po.view(), o_b.view()};
                s.dispatch_threadgroups(p_merge, nq, T, 1, 32, 1, 1, m1, 4, &sp, sizeof sp);
                const BufferView m2[4] = {pm.view(), pl.view(), po.view(), o_f.view()};
                s.dispatch_threadgroups(p_merge, nq, T, 1, 32, 1, 1, m2, 4, &spf, sizeof spf);
                return Status::Ok();
            };
            CHECK_OK(g.run(run_split));
            const size_t nout = size_t(T) * qd;
            const std::vector<uint16_t> ob1(static_cast<const uint16_t*>(o_b.host_ptr),
                                            static_cast<const uint16_t*>(o_b.host_ptr) + nout);
            const std::vector<float> of1(static_cast<const float*>(o_f.host_ptr),
                                         static_cast<const float*>(o_f.host_ptr) + nout);
            const std::vector<float> pm1(static_cast<const float*>(pm.host_ptr),
                                         static_cast<const float*>(pm.host_ptr) + size_t(T) * nq * ns);
            const std::vector<float> po1(static_cast<const float*>(po.host_ptr),
                                         static_cast<const float*>(po.host_ptr) + size_t(T) * nq * ns * hd);
            CHECK_OK(g.run(run_split));  // 2nd run, partials NOT re-poisoned: bit-identical (no atomics, fixed trees)
            const bool rep = std::memcmp(ob1.data(), o_b.host_ptr, nout * 2u) == 0 &&
                             std::memcmp(of1.data(), o_f.host_ptr, nout * 4u) == 0 &&
                             std::memcmp(pm1.data(), pm.host_ptr, pm1.size() * 4u) == 0 &&
                             std::memcmp(po1.data(), po.host_ptr, po1.size() * 4u) == 0;
            CHECK(rep);
            bool finite = true, bf_eq = true;
            for (size_t i = 0; i < nout; ++i) {
                finite = finite && std::isfinite(of1[i]);
                bf_eq = bf_eq && ob1[i] == df_ra16(of1[i]);  // plain merge: BF16 out == rA(FP32 out), 0-bit
            }
            CHECK(finite && bf_eq);
            const std::vector<double> got_f = df_to_d(of1), got_b = df_to_d(bf_vec(ob1.data(), nout));
            const double e_f32 = df_rel_l2(got_f, ref), e_old = df_rel_l2(got_b, old_v);
            const bool   ulp_ok = df_within_ulp(got_b, ref, 5e-6) && df_within_ulp(got_b, old_v, 5e-6);
            CHECK(e_f32 <= 1e-4);   // FP32 split+merge vs FP64 oracle
            CHECK(e_old <= 5e-4);   // BF16 split+merge vs qw4_df_attn (rare 1-ulp flips only)
            CHECK(ulp_ok);
            worst_f32 = std::max(worst_f32, e_f32);
            worst_old = std::max(worst_old, e_old);
            // merge_rot2048 == plain merge -> qw4_df_rot2048_2d, 0-bit (FP32 and BF16 operand modes, both grid_blk).
            if (rot_check && qd % 2048u == 0) {
                const uint32_t nblk = qd / 2048u;
                MetalBuffer sign = mk(qd / 8u), xr_ref = mk(size_t(kMaxT) * qd * 4u), xr_new = mk(size_t(kMaxT) * qd * 4u),
                            rs_ref = mk(16 * 4), rs_new = mk(16 * 4);
                auto* sw = static_cast<uint32_t*>(sign.host_ptr);
                for (uint32_t i = 0; i < qd / 32u; ++i) sw[i] = uint32_t(fx::df_splitmix(&rng) >> 17);
                for (uint32_t bf16 : {0u, 1u}) {
                    for (uint32_t gb : {1u, nblk}) {
                        if (bf16 != 0u && gb != 1u) continue;  // BF16 mode runs all blocks of a row on one simdgroup
                        std::memset(xr_ref.host_ptr, 0xA5, size_t(xr_ref.size));
                        std::memset(xr_new.host_ptr, 0xA5, size_t(xr_new.size));
                        std::memset(rs_ref.host_ptr, 0, size_t(rs_ref.size));
                        std::memset(rs_new.host_ptr, 0, size_t(rs_new.size));
                        DfFuseP fp;
                        fp.T = T; fp.H = qd; fp.out_stride = qd; fp.x_stride = qd; fp.bf16 = bf16; fp.rs_stride = 16;
                        fp.slot_stride = kMaxT * qd; fp.nblk = nblk; fp.grid_blk = gb;
                        DfSplitP mp = sp;
                        mp.bf16 = bf16; mp.out_stride = qd; mp.nblk = nblk; mp.grid_blk = gb;
                        CHECK_OK(g.run([&](MetalCommandStream& s) -> Status {
                            const BufferView b[4] = {o_b.view(), sign.view(), xr_ref.view(), rs_ref.view()};
                            s.dispatch_threadgroups(p_r2d, gb, T, 1, 32, 1, 1, b, 4, &fp, sizeof fp);
                            const BufferView r[6] = {pm.view(), pl.view(), po.view(), sign.view(), xr_new.view(), rs_new.view()};
                            s.dispatch_threadgroups(p_merge_rot, gb, T, 1, 32, 1, 1, r, 6, &mp, sizeof mp);
                            return Status::Ok();
                        }));
                        // Whole buffers (incl. the 0xA5 sentinel past the written rows) and the BF16-mode row sums.
                        const bool eq = std::memcmp(xr_ref.host_ptr, xr_new.host_ptr, size_t(xr_ref.size)) == 0 &&
                                        std::memcmp(rs_ref.host_ptr, rs_new.host_ptr, 16 * 4) == 0;
                        CHECK(eq);
                    }
                }
            }
        }
        ++cases;
        if (g_fail != fails_before) {
            ++bad_cases;
            std::fprintf(stderr, "p6j case FAILED: nq=%u nkv=%u kv_len=%u T=%u ctx_sel=%u (ctx_lo=%u ring_cap=%u span=%u)\n",
                         nq, nkv, kvl, T, ctx_sel, ctx_lo, ring_cap, span);
        }
    };

    const std::vector<Plan> plans_all = {{2, 0}, {7, 0}, {16, 0}, {16, 32}};
    const std::vector<Plan> plans_big = {{2, 0}, {16, 0}};
    for (uint32_t kvl : {17u, 255u, 256u, 513u, 1024u, 4096u, 16384u}) {
        for (uint32_t T : {1u, 8u, 16u}) {
            for (uint32_t sel : {0u, 1u, 2u}) {
                if (sel == 2u && kvl > 1024u) continue;  // 2 full ring wraps: small spans only (oracle cost)
                run_case(16, 2, kvl, T, sel, /*rot_check=*/kvl <= 4096u || sel == 0u, kvl >= 4096u ? plans_big : plans_all);
            }
        }
    }
    // Empty-split boundary: ns = 16, chunk = 32, ctx_lo = 0, pos0 = 477: split 15 starts at key 480 = pos0 + 3, so
    // rows 0..2 have an EMPTY last split while rows 3..7 do not (kv_len = 477, T = 8, span 485 <= 512).
    run_case(16, 2, 477, 8, 0, true, {{16, 32}});
    run_case(16, 2, 477, 8, 1, true, {{16, 32}});
    // Odd chunk sizes (not multiples of the 32-key tile), tiny spans.
    run_case(16, 2, 100, 8, 1, true, {{4, 37}, {16, 7}, {2, 100}});
    // Other GQA shapes: G = 8 with qd = 4096 (two 2048-blocks => grid_blk {1, 2}), G = 4, G = 2, G = 1, nkv = 1.
    for (uint32_t kvl : {17u, 513u, 4096u}) {
        run_case(32, 4, kvl, 8, 1, true, plans_big);
        run_case(16, 4, kvl, 3, 0, true, plans_big);
        run_case(4, 2, kvl, 8, 1, false, plans_big);
        run_case(2, 2, kvl, 4, 0, false, plans_big);
        run_case(8, 1, kvl, 8, 1, true, plans_big);
    }
    std::printf("[p] p6j kernels: %d data sets (split plans x {FP64 oracle, vs qw4_df_attn, 2x repeat, merge_rot2048 == "
                "merge+rot2d x bf16 x grid_blk}), worst FP32 rel-L2 vs oracle %.2e (<= 1e-4), worst BF16 rel-L2 vs "
                "qw4_df_attn %.2e (<= 5e-4), %d failing data sets\n",
                cases, worst_f32, worst_old, bad_cases);
    CHECK(bad_cases == 0);

    // ---- planner (device-free) ----
    {
        bool ok = true;
        uint32_t min_ns = 99, max_ns = 0;
        for (uint32_t span = 1; span <= 2112 + 16; ++span) {
            for (uint32_t T : {1u, 2u, 4u, 8u, 16u}) {
                uint32_t ch = 0;
                const uint32_t ns = Qwen4DFlash2::p6j_plan_for(span, T, 2, &ch);
                uint32_t ch2 = 0;
                ok = ok && ns == Qwen4DFlash2::p6j_plan_for(span, T, 2, &ch2) && (ns == 0 || ch == ch2);
                if (span < Qwen4DFlash2::kP6jSplitMinSpan) {
                    ok = ok && ns == 0;
                } else {
                    ok = ok && ns >= 2 && ns <= 16 && ch % 32u == 0 && uint64_t(ns) * ch >= span &&
                         uint64_t(ns - 1) * ch < span;
                    min_ns = std::min(min_ns, ns);
                    max_ns = std::max(max_ns, ns);
                }
            }
        }
        uint32_t ch = 0;
        const uint32_t n8 = Qwen4DFlash2::p6j_plan_for(2056, 8, 2, &ch);
        const uint32_t n1 = Qwen4DFlash2::p6j_plan_for(2049, 1, 2, &ch);
        CHECK(ok && Qwen4DFlash2::p6j_plan_for(255, 8, 2, &ch) == 0 && Qwen4DFlash2::p6j_plan_for(256, 8, 2, &ch) >= 2);
        std::printf("[p] p6j planner: span < 256 => 0, span >= 256 => n_splits in [%u, %u], chunk %% 32 == 0; "
                    "T=8 span 2056 => %u splits (%u CTAs), T=1 span 2049 => %u splits\n",
                    min_ns, max_ns, n8, 2u * 8u * n8, n1);
    }

    // ---- kernel-level paired ABBA: [qw4_df_attn + rot2d] (rollback) vs [split + merge_rot2048], real shape ----
    {
        constexpr uint32_t nq = 16, nkv = 2, T = 8, kLayers = 5, kRounds = 9;
        const uint32_t kvd = nkv * hd, qd = nq * hd, ring_cap = 2112;
        std::vector<uint16_t> kb = fx::df_rand(&rng, size_t(ring_cap) * kvd, 1.0f),
                              vb = fx::df_rand(&rng, size_t(ring_cap) * kvd, 1.0f),
                              qb = fx::df_rand(&rng, size_t(T) * qd, 3.0f);
        MetalBuffer bq = mk(qb.size() * 2u), bk = mk(kb.size() * 2u), bv = mk(vb.size() * 2u), att = mk(size_t(T) * qd * 2u);
        std::memcpy(bq.host_ptr, qb.data(), qb.size() * 2u);
        std::memcpy(bk.host_ptr, kb.data(), kb.size() * 2u);
        std::memcpy(bv.host_ptr, vb.data(), vb.size() * 2u);
        const uint64_t part_n = uint64_t(kMaxT) * nq * kMaxSplits;
        MetalBuffer pm = mk(part_n * 4), pl = mk(part_n * 4), po = mk(part_n * hd * 4), sign = mk(qd / 8u),
                    xr = mk(size_t(kMaxT) * qd * 4u), rs = mk(16 * 4);
        auto* sw = static_cast<uint32_t*>(sign.host_ptr);
        for (uint32_t i = 0; i < qd / 32u; ++i) sw[i] = uint32_t(fx::df_splitmix(&rng) >> 17);
        for (uint32_t kv : {128u, 1024u, 4096u, 16384u, 32768u}) {
            const uint32_t ctx_lo = kv > 2047u ? kv - 2047u : 0u, pos0 = kv, span = pos0 + T - ctx_lo;
            uint32_t chunk = 0;
            const uint32_t ns = Qwen4DFlash2::p6j_plan_for(span, T, nkv, &chunk);
            DfAttnP ap;
            ap.T = T; ap.pos0 = pos0; ap.nq = nq; ap.nkv = nkv; ap.ring_cap = ring_cap; ap.ctx_lo = ctx_lo;
            ap.scale = 1.0f / std::sqrt(float(hd));
            DfSplitP sp;
            sp.T = T; sp.pos0 = pos0; sp.nq = nq; sp.nkv = nkv; sp.ring_cap = ring_cap; sp.ctx_lo = ctx_lo;
            sp.n_splits = ns; sp.chunk = chunk; sp.scale = ap.scale; sp.out_stride = qd; sp.nblk = qd / 2048u;
            sp.grid_blk = sp.nblk;
            DfFuseP fp;
            fp.T = T; fp.H = qd; fp.out_stride = qd; fp.x_stride = qd; fp.rs_stride = 16; fp.nblk = qd / 2048u;
            fp.grid_blk = fp.nblk;
            auto enc = [&](MetalCommandStream& s, bool on) -> Status {
                for (uint32_t l = 0; l < kLayers; ++l) {
                    bar(s);
                    if (on && ns != 0) {
                        const BufferView b[6] = {bq.view(), bk.view(), bv.view(), pm.view(), pl.view(), po.view()};
                        s.dispatch_threadgroups(p_split, nkv, T, ns, (nq / nkv) * 32u, 1, 1, b, 6, &sp, sizeof sp);
                        bar(s);
                        const BufferView r[6] = {pm.view(), pl.view(), po.view(), sign.view(), xr.view(), rs.view()};
                        s.dispatch_threadgroups(p_merge_rot, sp.grid_blk, T, 1, 32, 1, 1, r, 6, &sp, sizeof sp);
                    } else {
                        const BufferView b[4] = {bq.view(), bk.view(), bv.view(), att.view()};
                        s.dispatch_threadgroups(p_attn, nq, T, 1, 128, 1, 1, b, 4, &ap, sizeof ap);
                        bar(s);
                        const BufferView r[4] = {att.view(), sign.view(), xr.view(), rs.view()};
                        s.dispatch_threadgroups(p_r2d, fp.grid_blk, T, 1, 32, 1, 1, r, 4, &fp, sizeof fp);
                    }
                }
                bar(s);
                return Status::Ok();
            };
            std::vector<double> gpu[2];
            for (uint32_t round = 0; round < kRounds; ++round) {
                for (uint32_t q = 0; q < 2; ++q) {
                    const uint32_t ci = (round & 1u) ? 1u - q : q;  // ABBA: 0 = rollback, 1 = split
                    CHECK_OK(g.run([&](MetalCommandStream& s) { return enc(s, ci == 1u); }));
                    if (round != 0) gpu[ci].push_back(g.s->last_gpu_duration_us() / kLayers);
                }
            }
            auto med = [](std::vector<double>& v) {
                std::sort(v.begin(), v.end());
                return v.empty() ? 0.0 : v[v.size() / 2];
            };
            const double a = med(gpu[0]), b = med(gpu[1]);
            std::printf("[bench p6j kernel] attn+rot (16q/2kv, T=8, 128d) kv_len=%-5u span %4u n_splits %2u chunk %4u: "
                        "unsplit+rot2d %7.1f us/layer, split+merge_rot2048 %7.1f us/layer => %.2fx\n",
                        kv, span, ns, chunk, a, b, b > 0 ? a / b : 0.0);
        }
    }
}

// ---- q. Phase J: Qwen4DFlash2 integration on the tiny BF16 drafter (planner, rollback flag, 0-bit / tolerance) ---
void section_df2_p6j_drafter() {
    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("[q] p6j drafter: SKIP (no Metal 4 device / qwen4.metallib)\n");
        return;
    }
    const std::string sha = format::sha256_hex("tiny-target-p6j", 15);
    const fx::TinyDrafterSpec spec = tiny_spec(sha);
    DFlash2Options o;
    o.path = make_tiny_drafter_dir("p6j_tiny", spec);
    o.slots = 1;
    o.target_hidden = spec.hidden;
    o.target_vocab = spec.vocab;
    o.expected_target_config_sha256 = sha;
    ::unsetenv("DYNAMO_NO_P6J_DF_SPLITKV");
    std::unique_ptr<Qwen4DFlash2> d, roll;
    CHECK_OK(Qwen4DFlash2::load(*g.dev, o, &d));
    ::setenv("DYNAMO_NO_P6J_DF_SPLITKV", "1", 1);
    CHECK_OK(Qwen4DFlash2::load(*g.dev, o, &roll));
    ::unsetenv("DYNAMO_NO_P6J_DF_SPLITKV");
    if (!d || !roll) return;
    CHECK(d->p6j_splitkv());
    CHECK(!roll->p6j_splitkv());
    roll->set_p6j_splitkv(true);  // the in-process hook must not override the env rollback
    CHECK(!roll->p6j_splitkv());
    {
        uint32_t ch = 0;
        CHECK(d->p6j_plan(255, 8, &ch) == 0 && d->p6j_plan(256, 8, &ch) >= 2 && roll->p6j_plan(2056, 8, &ch) == 0);
        d->set_p6j_splitkv(false);
        CHECK(d->p6j_plan(2056, 8, &ch) == 0);
        d->set_p6j_splitkv(true);
        CHECK(d->p6j_plan(2056, 8, &ch) >= 2);
    }
    const DFlash2Config& c = d->config();
    const uint32_t F = c.fc_in(), H = c.hidden;
    constexpr uint32_t N1 = 150, N2 = 400, KD = 7;
    uint64_t rng = 0x6A5A77ull;
    const std::vector<uint16_t> taps = fx::df_rand(&rng, size_t(N2) * F, 2.0f);
    const std::vector<uint16_t> x0 = fx::df_rand(&rng, size_t(KD + 1) * H, 1.0f);
    MetalBuffer tb;
    CHECK_OK(g.dev->alloc_shared(taps.size() * 2u, 16384, &tb));
    if (!tb.valid()) return;
    std::memcpy(tb.host_ptr, taps.data(), taps.size() * 2u);
    auto ingest = [&](Qwen4DFlash2& dd, uint32_t lo, uint32_t hi) {
        for (uint32_t pos = lo; pos < hi; pos += 50) {
            CHECK_OK(g.run([&](MetalCommandStream& s) {
                return dd.encode_ingest(s, 0, tb.view(uint64_t(pos) * F * 2u, uint64_t(50) * F * 2u), 0, 50, pos);
            }));
        }
    };
    struct Out {
        std::vector<uint16_t> h;
        std::vector<float>    sp;
    };
    auto block = [&](Qwen4DFlash2& dd, uint32_t anchor, Out* out) {
        std::memcpy(dd.x0_scratch().host_ptr, x0.data(), x0.size() * 2u);
        CHECK_OK(g.run([&](MetalCommandStream& s) { return dd.encode_block(s, 0, anchor, KD); }));
        const auto* h = static_cast<const uint16_t*>(dd.hfinal().host_ptr);
        out->h.assign(h, h + size_t(KD + 1) * H);
        const auto* sp = static_cast<const float*>(dd.selproj().host_ptr);
        out->sp.assign(sp, sp + size_t(KD + 1) * c.sel_rank);
    };
    auto same = [](const Out& a, const Out& b) {
        return a.h == b.h && a.sp.size() == b.sp.size() &&
               std::memcmp(a.sp.data(), b.sp.data(), a.sp.size() * 4u) == 0;
    };
    ingest(*d, 0, N1);
    ingest(*roll, 0, N1);
    {  // span 158 < 256: Split-KV does not engage => 0-bit equal to the rollback (env and in-process)
        Out on, off, env;
        block(*d, N1, &on);
        d->set_p6j_splitkv(false);
        block(*d, N1, &off);
        d->set_p6j_splitkv(true);
        block(*roll, N1, &env);
        CHECK(same(on, off) && same(on, env));
        std::printf("[q] p6j span 158 (< 256): split-KV on == DYNAMO_NO_P6J_DF_SPLITKV=1 rollback (env and in-process): %s\n",
                    (same(on, off) && same(on, env)) ? "0-bit" : "DIFFERS");
    }
    ingest(*d, N1, N2);
    ingest(*roll, N1, N2);
    {  // span 408 >= 256: split engaged; deterministic; tolerance-equal to the rollback; env rollback == forced off
        Out on1, on2, off, env;
        block(*d, N2, &on1);
        block(*d, N2, &on2);
        d->set_p6j_splitkv(false);
        block(*d, N2, &off);
        d->set_p6j_splitkv(true);
        block(*roll, N2, &env);
        const std::vector<float> a = bf_vec(on1.h.data(), on1.h.size()), b = bf_vec(off.h.data(), off.h.size());
        const double cs = cosine(a, b), cs_sp = cosine(on1.sp, off.sp);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            num += double(a[i] - b[i]) * double(a[i] - b[i]);
            den += double(b[i]) * double(b[i]);
        }
        const double rl2 = std::sqrt(num / std::max(den, 1e-300));
        std::printf("[q] p6j span 408 (>= 256): 2x repeat %s, env rollback == forced off %s, hfinal vs rollback: cosine %.7f, "
                    "rel-L2 %.2e, selproj cosine %.7f\n",
                    same(on1, on2) ? "0-bit" : "DIFFERS", same(off, env) ? "0-bit" : "DIFFERS", cs, rl2, cs_sp);
        CHECK(same(on1, on2) && same(off, env));
        CHECK(cs > 0.9999 && rl2 < 5e-3 && cs_sp > 0.9999);
    }
    // Weight-free fallback ABBA on the tiny drafter (the staged FITQ drafter runs its own in section k).
    p6j_abba_drafter(g, *d, "tiny-BF16");
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") != 0) std::fprintf(stderr, "test_qwen4_dflash: ignoring %s\n", argv[i]);
    }
    const auto t0 = std::chrono::steady_clock::now();

    // ---- CPU sections ----
    section_gamma_sanity();
    section_philox_kat();
    section_mode_b_chi2();
    section_sparse_dense_bitwise();
    section_sparse_missing_probs();
    section_target_probs();
    section_cascade_policy();

    // ---- GPU sections (engine parity) are appended below ----
    section_df2_config();
    section_df2_pairing();
    section_df2_select();
    section_df2_gpu_tiny(argc, argv);
    section_df2_gpu_fitq_asset(argc, argv);
    section_df2_p6h_kernels();
    section_df2_p6h_rollback();
    section_df2_p6j_kernels();
    section_df2_p6j_drafter();
    df2_cleanup_fixtures();

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_qwen4_dflash: %d checks, %d failures (%.2f s)\n", g_checks, g_fail, secs);
    return g_fail == 0 ? 0 : 1;
}

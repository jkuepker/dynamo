// tests/test_wave6_research.cpp — CPU research benchmark + verification for the Armature Wave 6 primitives.
//
// Asserts only exactness / soundness properties; pruning ratios, latency, acceptance and recall are printed
// as `[bench]` lines. All data is synthetic (seeded), so the numbers describe the listed distributions only,
// not any model's real head, tokens or keys. Timings are single-thread CPU reference code.
//   1. `CertHeadIndex`: certified argmax == brute force; pruned fraction + latency at D = 2048 / 3072.
//   2. `spec_early_reject_rows`: never drops a row the greedy walk needs; rows saved.
//   3. `TokenRecyclerDrafter` / `HybridRecyclerDrafter` (+ NemoChonk's confidence gate): acceptance and a
//      round-cost speedup model.
//   4. `WhtQjlSketch`: recall@2048 over 16K / 32K keys by prefilter size.

#include "models/nemochonk/nc_trainfree.hpp"

#include "armature/cert_head.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

using namespace armature::cache;

namespace {

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

double us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void fill_normal(std::span<float> v, std::mt19937_64& rng, float sd = 1.0f) {
    std::normal_distribution<float> n(0.0f, sd);
    for (float& x : v) x = n(rng);
}

// ---- 1. CertHead --------------------------------------------------------------------------------------------
enum class Head { Gaussian, LowRank, WhtAligned };

std::vector<float> make_head(Head kind, uint32_t V, uint32_t D, std::mt19937_64& rng) {
    std::vector<float> w(size_t(V) * D);
    if (kind == Head::Gaussian) {
        fill_normal(w, rng);
    } else if (kind == Head::LowRank) {  // rank-64 structure in a random basis + 5% noise
        constexpr uint32_t kR = 64;
        std::vector<float> basis(size_t(kR) * D), coef(kR);
        fill_normal(basis, rng, 1.0f / std::sqrt(float(D)));
        for (uint32_t v = 0; v < V; ++v) {
            std::span<float> row(w.data() + size_t(v) * D, D);
            fill_normal(row, rng, 0.05f / std::sqrt(float(D)));
            fill_normal(coef, rng);
            for (uint32_t r = 0; r < kR; ++r) {
                for (uint32_t j = 0; j < D; ++j) row[j] += coef[r] * basis[size_t(r) * D + j];
            }
        }
    } else {  // best case: energy concentrated on 128 WHT coordinates
        for (uint32_t v = 0; v < V; ++v) {
            std::span<float> row(w.data() + size_t(v) * D, D);
            fill_normal(row, rng, 0.01f);
            std::normal_distribution<float> big(0.0f, 1.0f);
            for (uint32_t k = 0; k < 128; ++k) row[(k * 17u) % D] += big(rng);
            CertHeadIndex::wht128_blocks_inplace(row);  // orthonormal and self-inverse per block
        }
    }
    return w;
}

void bench_cert_head() {
    constexpr uint32_t V = 8192, kQueries = 24;
    std::mt19937_64 rng(0xCE47);
    for (const uint32_t D : {2048u, 3072u}) {
        for (const Head kind : {Head::Gaussian, Head::LowRank, Head::WhtAligned}) {
            const std::vector<float> w = make_head(kind, V, D, rng);
            CertHeadIndex idx;
            CertHeadConfig cfg{};
            cfg.principal_dim = 256;
            CHECK(idx.build_f32(w, V, D, cfg).ok());
            // "confident": hidden state aligned with one row, seeded with that row (best case).
            // "diffuse":   unrelated hidden state, no caller seeds (worst case).
            for (const bool confident : {true, false}) {
                double pruned = 0.0, cert_us = 0.0, brute_us = 0.0;
                std::vector<float> x(D);
                for (uint32_t q = 0; q < kQueries; ++q) {
                    const int32_t target = int32_t(rng() % V);
                    fill_normal(x, rng, (confident ? 0.25f : 1.0f) / std::sqrt(float(D)));
                    if (confident) {
                        const float* row  = w.data() + size_t(target) * D;
                        float        norm = 0.0f;
                        for (uint32_t j = 0; j < D; ++j) norm += row[j] * row[j];
                        for (uint32_t j = 0; j < D; ++j) x[j] += row[j] / std::sqrt(norm);
                    }
                    auto t0 = std::chrono::steady_clock::now();
                    const int32_t want = CertHeadIndex::brute_force_argmax_f32(x, w, V, D);
                    brute_us += us_since(t0);
                    const std::span<const int32_t> seeds(&target, confident ? 1u : 0u);
                    CertHeadStats st{};
                    t0 = std::chrono::steady_clock::now();
                    const int32_t got = idx.certified_argmax_f32(x, w, seeds, &st);
                    cert_us += us_since(t0);
                    CHECK(got == want);
                    pruned += st.pruned_fraction;
                }
                const char* name = kind == Head::Gaussian ? "gaussian   "
                                   : kind == Head::LowRank ? "low-rank-64"
                                                           : "wht-aligned";
                std::printf("[bench] certhead V=%u D=%u %s %-9s: pruned %5.1f%%, captured energy %.2f, "
                            "certified %7.0f us vs brute %7.0f us (%.2fx), %u/%u exact\n",
                            V, D, name, confident ? "confident" : "diffuse", 100.0 * pruned / kQueries,
                            idx.captured_energy_fraction(), cert_us / kQueries, brute_us / kQueries,
                            brute_us / cert_us, kQueries, kQueries);
            }
        }
    }
}

// ---- 2. Speculative early rejection ----------------------------------------------------------------------------
void bench_early_reject() {
    constexpr uint32_t V = 2048, D = 128, R = 4;
    std::mt19937_64 rng(0xEA12);
    std::vector<float> w(size_t(V) * D), h(size_t(R) * D);
    fill_normal(w, rng);
    for (const double p_draft : {0.3, 0.7, 0.9}) {
        uint64_t rows_full = 0, rows_active = 0;
        for (int trial = 0; trial < 300; ++trial) {
            fill_normal(h, rng);
            int32_t truth[R];
            for (uint32_t r = 0; r < R; ++r) {
                truth[r] = CertHeadIndex::brute_force_argmax_f32(std::span<const float>(h.data() + size_t(r) * D, D),
                                                                 w, V, D);
            }
            int32_t drafts[R - 1];
            std::bernoulli_distribution hit(p_draft);
            for (uint32_t r = 0; r + 1 < R; ++r) drafts[r] = hit(rng) ? truth[r] : int32_t(rng() % V);
            // Seeds: the drafts, two likely winners (recent-token stand-ins) and some noise.
            std::vector<int32_t> seeds(drafts, drafts + R - 1);
            for (uint32_t r = 0; r < 2; ++r) seeds.push_back(truth[rng() % R]);
            for (int i = 0; i < 8; ++i) seeds.push_back(int32_t(rng() % V));

            uint32_t needed = 1;  // rows the greedy accept walk reads
            while (needed < R && drafts[needed - 1] == truth[needed - 1]) ++needed;
            const uint32_t active = spec_early_reject_rows_f32(h, w, R, V, D, drafts, seeds);
            CHECK(active >= needed && active <= R);
            rows_full += R;
            rows_active += active;
        }
        std::printf("[bench] early-reject draft-hit %.1f: lm_head rows %llu -> %llu (saved %.1f%%)\n", p_draft,
                    static_cast<unsigned long long>(rows_full), static_cast<unsigned long long>(rows_active),
                    100.0 * double(rows_full - rows_active) / double(rows_full));
    }
}

// ---- 3. Train-free drafters ------------------------------------------------------------------------------------
std::vector<int32_t> make_stream(int kind, size_t n) {
    std::mt19937_64 rng(0x70CE + uint64_t(kind));
    std::vector<int32_t> s{1};
    if (kind == 0) {  // Markov chain: 85% dominant successor
        while (s.size() < n) {
            s.push_back(rng() % 100 < 85 ? (s.back() * 7 + 3) % 509 : int32_t(rng() % 509));
        }
    } else if (kind == 1) {  // templated records: fixed 24-token frame with 4 free fields
        while (s.size() < n) {
            for (int i = 0; i < 24; ++i) s.push_back(i % 6 == 5 ? int32_t(600 + rng() % 400) : 100 + i);
        }
    } else {  // no structure
        while (s.size() < n) s.push_back(int32_t(rng() % 32000));
    }
    s.resize(n);
    return s;
}

struct SpecSim {
    uint64_t rounds = 0, proposed = 0, accepted = 0, tokens = 0;
    // Round cost in units of one 1-row decode: each extra verify row adds 0.15.
    double speedup() const { return double(tokens) / (double(rounds) + 0.15 * double(proposed)); }
};

enum class Drafter { Recycler, RecyclerGated, Hybrid };

SpecSim simulate(Drafter which, const std::vector<int32_t>& stream) {
    TokenRecyclerConfig rc{};
    rc.fanout          = dynamo::nemochonk::kNcRecyclerFanout;
    rc.max_chain_k     = 3;
    rc.min_edge_weight = which == Drafter::RecyclerGated ? dynamo::nemochonk::kNcRecyclerMinWeight : 1u;
    TokenRecyclerDrafter  rec(rc);
    HybridRecyclerConfig  hc{};
    hc.recycler = rc;
    HybridRecyclerDrafter hyb(hc);
    const bool            hybrid = which == Drafter::Hybrid;

    auto commit = [&](int32_t t) {
        if (hybrid) {
            if (hyb.recycler_drafter().cursor_token() >= 0) {
                hyb.observe_verified_step(hyb.recycler_drafter().cursor_token(), t);
            }
            hyb.ingest(&t, 1);
        } else {
            if (rec.cursor_token() >= 0) rec.observe_verified_step(rec.cursor_token(), t);
            rec.ingest(&t, 1);
        }
    };

    SpecSim sim;
    commit(stream[0]);
    size_t pos = 1;
    while (pos < stream.size()) {
        int32_t  d[3] = {-1, -1, -1};
        uint32_t k    = hybrid ? hyb.propose(d, 3) : rec.propose(d, 3);
        if (which == Drafter::RecyclerGated) {
            k = dynamo::nemochonk::nc_recycler_confident_len(rec, std::span<const int32_t>(d, k));
            if (k < dynamo::nemochonk::kNcRecyclerMinDraft) k = 0;
        }
        uint32_t acc = 0;
        while (acc < k && pos + acc < stream.size() && d[acc] == stream[pos + acc]) ++acc;
        if (k > 0) {
            if (hybrid) hyb.record_outcome(k, acc);
            else rec.record_outcome(k, acc);
        }
        const size_t adv = std::min<size_t>(acc + 1u, stream.size() - pos);
        for (size_t i = 0; i < adv; ++i) commit(stream[pos + i]);
        pos += adv;
        sim.rounds += 1;
        sim.proposed += k;
        sim.accepted += acc;
        sim.tokens += adv;
    }
    CHECK(sim.accepted <= sim.proposed);
    CHECK(sim.tokens == stream.size() - 1);
    return sim;
}

void bench_drafters() {
    const char* streams[] = {"markov-85 ", "templated ", "random    "};
    const char* drafters[] = {"recycler", "recycler+gate", "hybrid"};
    for (int kind = 0; kind < 3; ++kind) {
        const std::vector<int32_t> s = make_stream(kind, 6000);
        for (const Drafter d : {Drafter::Recycler, Drafter::RecyclerGated, Drafter::Hybrid}) {
            const SpecSim r = simulate(d, s);
            std::printf("[bench] draft %s %-13s: acceptance %5.1f%% (%llu/%llu), %.2f tok/round, "
                        "model speedup %.2fx\n",
                        streams[kind], drafters[int(d)],
                        r.proposed ? 100.0 * double(r.accepted) / double(r.proposed) : 0.0,
                        static_cast<unsigned long long>(r.accepted), static_cast<unsigned long long>(r.proposed),
                        double(r.tokens) / double(r.rounds), r.speedup());
        }
    }
}

// ---- 4. WHT-QJL sketch recall ----------------------------------------------------------------------------------
void bench_sketch() {
    constexpr uint32_t D = 128, K = 2048, kQueries = 4;
    for (const uint32_t N : {16384u, 32768u}) {
        for (int kind = 0; kind < 3; ++kind) {
            std::mt19937_64 rng(0x5E7C + uint64_t(kind) * 31 + N);
            std::vector<float> keys(size_t(N) * D);
            if (kind == 0) {
                fill_normal(keys, rng);
            } else if (kind == 1) {  // 64 clusters
                std::vector<float> c(size_t(64) * D);
                fill_normal(c, rng);
                fill_normal(keys, rng, 0.5f);
                for (uint32_t i = 0; i < N; ++i) {
                    const size_t ci = rng() % 64;
                    for (uint32_t j = 0; j < D; ++j) keys[size_t(i) * D + j] += c[ci * D + j];
                }
            } else {  // rank-16 + noise
                std::vector<float> b(size_t(16) * D), a(16);
                fill_normal(b, rng);
                fill_normal(keys, rng, 0.25f);
                for (uint32_t i = 0; i < N; ++i) {
                    fill_normal(a, rng);
                    for (uint32_t r = 0; r < 16; ++r) {
                        for (uint32_t j = 0; j < D; ++j) keys[size_t(i) * D + j] += a[r] * b[size_t(r) * D + j] / 4.0f;
                    }
                }
            }
            const char* name = kind == 0 ? "gaussian" : kind == 1 ? "clustered" : "low-rank";
            for (const uint8_t bits : {uint8_t(1), uint8_t(2)}) {
                WhtQjlConfig cfg{};
                cfg.bits_per_dim = bits;
                WhtQjlSketch sk;
                CHECK(sk.encode(keys, N, D, cfg).ok());
                const uint32_t ms[] = {K, 2 * K, 4 * K};
                double recall[3]    = {};
                std::vector<float> q(D);
                for (uint32_t t = 0; t < kQueries; ++t) {
                    // Query = a perturbed key, so there is real neighbourhood structure to find.
                    const size_t src = rng() % N;
                    fill_normal(q, rng, 0.5f);
                    for (uint32_t j = 0; j < D; ++j) q[j] += keys[src * D + j];
                    auto exact = [&](int32_t i) {
                        float s = 0.0f;
                        for (uint32_t j = 0; j < D; ++j) s += q[j] * keys[size_t(i) * D + j];
                        return s;
                    };
                    const std::vector<int32_t> oracle = exact_topk_indices(N, K, exact);
                    for (int m = 0; m < 3; ++m) {
                        recall[m] += compute_recall_at_k(sk.prefilter_topk(q, ms[m], K, exact), oracle);
                    }
                    if (t == 0) {  // prefiltering everything must be exact
                        CHECK(compute_recall_at_k(sk.prefilter_topk(q, N, K, exact), oracle) == 1.0);
                    }
                }
                // Candidate sets are nested in M, so recall cannot fall as M grows.
                CHECK(recall[0] <= recall[1] && recall[1] <= recall[2]);
                std::printf("[bench] qjl N=%5u %-9s %u-bit (%2zu B/key vs %u B FP8): recall@2048 "
                            "M=2K %.3f | 4K %.3f | 8K %.3f\n",
                            N, name, bits, sk.bytes_per_key(), D, recall[0] / kQueries, recall[1] / kQueries,
                            recall[2] / kQueries);
            }
        }
    }
}

// ---- 5. Long context: 2-bit sketch -> seeded CertHead --------------------------------------------------------
// N = 16,384 keys, prefilter keeps 25%. The sketch's candidates only SEED the certified argmax, so the result must
// stay 0-ULP exact however good or bad the sketch (or an adversarial seed set) is.
void check_long_context_sketch_seeded_certhead() {
    constexpr uint32_t N = 16384, D = 128, K = 64, kQueries = 32;
    std::mt19937_64 rng(0x10C7E57);
    std::vector<float> keys(size_t(N) * D), centers(size_t(64) * D);
    fill_normal(centers, rng);
    fill_normal(keys, rng, 0.5f);
    for (uint32_t i = 0; i < N; ++i) {
        const size_t c = rng() % 64;
        for (uint32_t j = 0; j < D; ++j) keys[size_t(i) * D + j] += centers[c * D + j];
    }
    WhtQjlConfig qcfg{};
    qcfg.bits_per_dim = 2;
    WhtQjlSketch sketch;
    CHECK(sketch.encode(keys, N, D, qcfg).ok());
    CHECK(sketch.num_keys() == N && sketch.bytes_per_key() == D / 4 + 4);
    CertHeadIndex idx;
    CertHeadConfig hcfg{};
    hcfg.principal_dim = 64;
    CHECK(idx.build_f32(keys, N, D, hcfg).ok());

    double recall = 0.0, pruned = 0.0;
    std::vector<float> q(D);
    for (uint32_t t = 0; t < kQueries; ++t) {
        const size_t src = rng() % N;
        fill_normal(q, rng, 0.25f);
        for (uint32_t j = 0; j < D; ++j) q[j] += keys[src * D + j];
        auto exact = [&](int32_t i) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < D; ++j) sum += q[j] * keys[size_t(i) * D + j];
            return sum;
        };
        const std::vector<int32_t> cand = sketch.prefilter_topk(q, N / 4, K, exact);
        CHECK(cand.size() == K);
        recall += compute_recall_at_k(cand, exact_topk_indices(N, K, exact));

        float want_logit       = 0.0f;
        const int32_t want     = CertHeadIndex::brute_force_argmax_f32(q, keys, N, D, &want_logit);
        const int32_t junk[]   = {int32_t(rng() % N), int32_t(rng() % N), 0, int32_t(N - 1), 0};
        const std::span<const int32_t> seed_sets[] = {cand, junk, {}};
        for (const std::span<const int32_t> seeds : seed_sets) {
            CertHeadStats st{};
            CHECK(idx.certified_argmax_f32(q, keys, seeds, &st) == want);
            CHECK(std::bit_cast<uint32_t>(st.winner_logit) == std::bit_cast<uint32_t>(want_logit));
            CHECK(st.total_exact_dots + st.pruned_rows == N);
            if (seeds.data() == cand.data()) pruned += st.pruned_fraction;
        }
    }
    recall /= kQueries;
    pruned /= kQueries;
    CHECK(recall >= 0.95);

    // Exact tie between two rows: the lowest id must win even when only the higher one is seeded.
    std::copy_n(keys.begin() + ptrdiff_t(100) * D, D, keys.begin() + ptrdiff_t(9000) * D);
    CHECK(idx.build_f32(keys, N, D, hcfg).ok());
    for (uint32_t j = 0; j < D; ++j) q[j] = 10.0f * keys[size_t(100) * D + j];
    const int32_t tie_seed = 9000;
    CHECK(CertHeadIndex::brute_force_argmax_f32(q, keys, N, D) == 100);
    CHECK(idx.certified_argmax_f32(q, keys, std::span<const int32_t>(&tie_seed, 1)) == 100);
    std::printf("[check] long-context N=%u 2-bit qjl M=N/4: recall@%u %.3f, seeded certhead pruned %.1f%%, exact\n",
                N, K, recall, 100.0 * pruned);
}

} // namespace

int main() {
    bench_cert_head();
    bench_early_reject();
    bench_drafters();
    bench_sketch();
    check_long_context_sketch_seeded_certhead();
    std::printf("ALL test_wave6_research CHECKS PASSED\n");
    return 0;
}

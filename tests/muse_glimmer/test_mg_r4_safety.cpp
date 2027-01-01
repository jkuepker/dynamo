// tests/muse_glimmer/test_mg_r4_safety.cpp — Round 4 regression & deterministic-seed randomized property tests:
//   Adversarial NaN / +Inf / -Inf / ties / subnormal logits in `mg_append_prompt_logprobs` (strict weak ordering,
//   no NaN poisoning, exact top-k ordering, exact actual-token rank, and probability normalization).

#include "models/muse_glimmer/mg_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::muse_glimmer;

int g_failures = 0;

#define MG_R4_CHECK(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

inline float sane_ref(float v) noexcept {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

inline bool ranks_before_ref(const std::vector<float>& logits, int32_t a, int32_t b) noexcept {
    const float va = sane_ref(logits[static_cast<size_t>(a)]);
    const float vb = sane_ref(logits[static_cast<size_t>(b)]);
    return va > vb || (va == vb && a < b);
}

void verify_against_oracle(const std::vector<float>& logits, uint32_t top_k, int32_t act, const char* label) {
    const uint32_t V = static_cast<uint32_t>(logits.size());
    std::vector<int32_t> scratch;
    std::vector<LogprobEntry> got;
    mg_append_prompt_logprobs(logits.data(), V, top_k, act, &scratch, &got);

    // Full sorted reference order.
    std::vector<int32_t> ref_order(V);
    for (uint32_t i = 0; i < V; ++i) ref_order[i] = static_cast<int32_t>(i);
    std::sort(ref_order.begin(), ref_order.end(), [&](int32_t a, int32_t b) {
        return ranks_before_ref(logits, a, b);
    });

    const uint32_t K = std::min(top_k, V);
    bool act_in_top = false;
    for (uint32_t r = 0; r < K; ++r) {
        if (ref_order[r] == act) act_in_top = true;
    }
    const uint32_t expected_count = K + (act_in_top ? 0u : 1u);
    MG_R4_CHECK(got.size() == expected_count, label);
    if (got.size() != expected_count) return;

    std::set<int32_t> seen;
    for (const auto& e : got) {
        MG_R4_CHECK(!std::isnan(e.logprob), "logprob must never be NaN");
        MG_R4_CHECK(e.logprob <= 1e-5f, "logprob must be <= 0");
        MG_R4_CHECK(e.token_id >= 0 && static_cast<uint32_t>(e.token_id) < V, "token_id in vocab");
        MG_R4_CHECK(seen.insert(e.token_id).second, "no duplicate token_ids");
    }

    // Top-K exact token_id & rank match.
    for (uint32_t r = 0; r < K; ++r) {
        MG_R4_CHECK(got[r].token_id == ref_order[r], "top-k token order exact");
        MG_R4_CHECK(got[r].rank == static_cast<int32_t>(r + 1u), "top-k rank exact");
        if (r > 0u) {
            MG_R4_CHECK(got[r - 1u].logprob >= got[r].logprob - 1e-6f, "top-k logprobs non-increasing");
        }
    }

    // Actual token presence & exact rank match.
    int32_t ref_act_rank = -1;
    for (uint32_t r = 0; r < V; ++r) {
        if (ref_order[r] == act) {
            ref_act_rank = static_cast<int32_t>(r + 1u);
            break;
        }
    }
    bool found_act = false;
    for (const auto& e : got) {
        if (e.token_id == act) {
            found_act = true;
            MG_R4_CHECK(e.rank == ref_act_rank, "actual token rank matches exact oracle");
        }
    }
    MG_R4_CHECK(found_act, "actual token always emitted");

    // Check probability sum when top_k == V and at least one finite value & no +Inf.
    if (K == V) {
        bool has_finite = false, has_pos_inf = false;
        for (float x : logits) {
            if (std::isfinite(x)) has_finite = true;
            if (std::isinf(x) && x > 0.0f) has_pos_inf = true;
        }
        if (has_finite && !has_pos_inf) {
            double prob_sum = 0.0;
            for (const auto& e : got) prob_sum += std::exp(static_cast<double>(e.logprob));
            MG_R4_CHECK(std::fabs(prob_sum - 1.0) < 1e-4, "probabilities sum to 1.0 with NaNs/-Infs present");
        } else if (has_pos_inf) {
            double prob_sum = 0.0;
            for (const auto& e : got) prob_sum += std::exp(static_cast<double>(e.logprob));
            MG_R4_CHECK(std::fabs(prob_sum - 1.0) < 1e-4, "probabilities sum to 1.0 across +Inf ties");
        }
    }
}

void test_targeted_edge_cases() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float snan = std::numeric_limits<float>::signaling_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Single NaN mixed with finite values (previously poisoned lse & broke partial_sort).
    verify_against_oracle({1.0f, qnan, 3.0f, 2.0f, -5.0f, 3.0f}, 4, 1, "single_nan");
    // 2. Half NaNs (classic libc++ partial_sort crash/OOB trigger under bad comparator).
    {
        std::vector<float> v(128);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (i % 2u == 0u) ? qnan : static_cast<float>(i % 7u);
        verify_against_oracle(v, 16, 0, "half_nan_128");
        verify_against_oracle(v, 128, 3, "half_nan_full");
    }
    // 3. All NaNs (qNaN & sNaN).
    verify_against_oracle({qnan, snan, qnan, qnan, qnan}, 3, 4, "all_nan");
    verify_against_oracle({qnan, snan, qnan, qnan, qnan}, 5, 2, "all_nan_full");
    // 4. All -Inf.
    verify_against_oracle({ninf, ninf, ninf, ninf}, 2, 3, "all_ninf");
    // 5. Unique +Inf and tied +Infs mixed with NaN & finite.
    verify_against_oracle({qnan, 2.0f, pinf, ninf, -1.0f}, 5, 2, "unique_pinf");
    verify_against_oracle({qnan, pinf, 5.0f, pinf, ninf, pinf}, 6, 0, "tied_pinf");
    // 6. top_k == 0 (actual token only).
    verify_against_oracle({qnan, 1.5f, 2.5f, ninf}, 0, 0, "topk_zero_nan_act");
    verify_against_oracle({qnan, 1.5f, 2.5f, ninf}, 0, 1, "topk_zero_finite_act");
    // 7. Signed zero ties.
    verify_against_oracle({-0.0f, +0.0f, qnan, -0.0f}, 4, 3, "signed_zero_ties");

    std::printf("[PASS] test_targeted_edge_cases\n");
}

void test_adversarial_nan_inf_property() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::mt19937_64 rng(0xD47A0004ull);
    std::uniform_real_distribution<float> fdist(-20.0f, 20.0f);

    constexpr uint32_t kTrials = 1000;
    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t V     = 1u + static_cast<uint32_t>(rng() % 512u);
        const uint32_t top_k = (t % 7u == 0u) ? V : static_cast<uint32_t>(rng() % 33u);
        const int32_t  act   = static_cast<int32_t>(rng() % V);
        const uint32_t mode  = t % 5u;

        std::vector<float> logits(V);
        for (uint32_t i = 0; i < V; ++i) {
            const uint32_t r = static_cast<uint32_t>(rng() % 100u);
            if (mode == 0u && r < 40u) {
                logits[i] = qnan;
            } else if (mode == 1u && r < 20u) {
                logits[i] = (r < 10u) ? pinf : ninf;
            } else if (mode == 2u && r < 50u) {
                logits[i] = (r < 25u) ? qnan : ((r < 35u) ? ninf : pinf);
            } else if (mode == 3u) {
                // Heavy ties + NaN
                logits[i] = (r < 30u) ? qnan : static_cast<float>(static_cast<int>(r % 5u) - 2);
            } else {
                // Mostly finite with occasional NaN/-Inf
                logits[i] = (r < 5u) ? qnan : ((r < 10u) ? ninf : fdist(rng));
            }
        }
        verify_against_oracle(logits, top_k, act, "randomized_adversarial_logits");
    }
    std::printf("[PASS] test_adversarial_nan_inf_property (%u trials)\n", kTrials);
}

} // namespace

int main() {
    std::printf("=== Muse-Glimmer Round 4 Safety & Property Suite ===\n");
    test_targeted_edge_cases();
    test_adversarial_nan_inf_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== MUSE-GLIMMER ROUND 4 SAFETY SUITE PASSED ===\n");
    return 0;
}

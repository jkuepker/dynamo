// tests/nemochonk/test_nc_wave6_wire.cpp — CPU unit + randomized tests for the NemoChonk Wave 6 host policies
// (`nc_trainfree.hpp`): think-guard state / O(1) greedy override, token-recycler confidence gate, env defaults.

#include "models/nemochonk/nc_trainfree.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace dynamo::nemochonk;

namespace {

#define NC_CHECK(cond)                                                                       \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

void test_think_guard_state() {
    NcThinkGuard g;
    const std::vector<int32_t> open{3, 4, kTokThink, 50};
    const std::vector<int32_t> closed{kTokThink, 50, kTokThinkEnd, 3};
    g.start(open);
    NC_CHECK(g.in_reasoning);
    g.start(closed);
    NC_CHECK(!g.in_reasoning);
    g.start({});
    NC_CHECK(!g.in_reasoning);

    g.enabled    = true;
    g.budget     = 4;
    g.max_tokens = 100;
    bool force = true;
    NC_CHECK(g.bias(&force) == 0.0f && !force);  // not reasoning
    g.observe(kTokThink);
    NC_CHECK(g.in_reasoning && g.used == 0u);
    const float expect[] = {0.0f, 0.0f, 2.0f, 6.0f};  // 0%, 25%, 50%, 75%
    for (const float e : expect) {
        NC_CHECK(g.bias(&force) == e && !force);
        g.observe(100);
    }
    (void)g.bias(&force);
    NC_CHECK(force);
    g.observe(kTokThinkEnd);
    NC_CHECK(!g.in_reasoning && g.used == 4u);
    NC_CHECK(g.bias(&force) == 0.0f && !force);

    g.budget = 0;  // thinking disabled: close immediately
    g.observe(kTokThink);
    (void)g.bias(&force);
    NC_CHECK(force);
    g.enabled = false;
    NC_CHECK(g.bias(&force) == 0.0f && !force);
}

// The O(1) override must equal a full argmax over the biased row.
void test_think_greedy_matches_full_argmax() {
    std::mt19937 rng(0x7E57);
    std::uniform_int_distribution<int> val(-6, 6);
    constexpr int32_t V = 40;
    auto argmax = [](const std::vector<float>& row) {
        float   best = -std::numeric_limits<float>::infinity();
        int32_t id   = 0;
        for (int32_t i = 0; i < V; ++i) {
            const float v = std::isnan(row[size_t(i)]) ? -std::numeric_limits<float>::infinity() : row[size_t(i)];
            if (v > best) {
                best = v;
                id   = i;
            }
        }
        return id;
    };
    const float biases[] = {0.0f, 2.0f, 6.0f, 14.0f};
    for (int trial = 0; trial < 20000; ++trial) {
        std::vector<float> row(V);
        for (float& v : row) v = static_cast<float>(val(rng));  // small integers: many exact ties
        if (trial % 7 == 0) row[kTokThinkEnd] = std::numeric_limits<float>::quiet_NaN();
        const float        bias   = biases[trial % 4];
        std::vector<float> biased = row;
        biased[kTokThinkEnd] += bias;
        NC_CHECK(nc_think_greedy(row.data(), argmax(row), bias, false) == argmax(biased));
        NC_CHECK(nc_think_greedy(row.data(), argmax(row), bias, true) == kTokThinkEnd);
    }
}

void test_recycler_confidence_gate() {
    armature::cache::TokenRecyclerConfig cfg{};
    cfg.fanout          = kNcRecyclerFanout;
    cfg.min_edge_weight = kNcRecyclerMinWeight;
    armature::cache::TokenRecyclerDrafter r(cfg);
    int32_t drafts[3]{};
    auto confident = [&]() {
        const uint32_t n = r.propose(drafts, 3);
        return nc_recycler_confident_len(r, std::span<const int32_t>(drafts, n));
    };
    auto feed = [&](int32_t t) {
        if (r.cursor_token() >= 0) r.observe_verified_step(r.cursor_token(), t);
        r.ingest(&t, 1);
    };

    for (const int32_t t : {100, 101, 102, 103, 100}) feed(t);
    NC_CHECK(confident() == 0u);  // one observation per transition is not enough
    for (const int32_t t : {101, 102, 103, 100}) feed(t);
    NC_CHECK(confident() == 3u);
    NC_CHECK(drafts[0] == 101 && drafts[1] == 102 && drafts[2] == 103);

    // A competing continuation of similar weight drops the share below 3/4.
    for (const int32_t t : {200, 100, 200, 100}) feed(t);
    NC_CHECK(confident() == 0u);
}

void test_env_defaults() {
    ::unsetenv("DYNAMO_NC_MIN_CACHE_TOKENS");
    NC_CHECK(nc_min_cache_tokens() == kNcDefaultMinCacheTokens);
    ::setenv("DYNAMO_NC_MIN_CACHE_TOKENS", "0", 1);
    NC_CHECK(nc_min_cache_tokens() == 0u);
    ::setenv("DYNAMO_NC_MIN_CACHE_TOKENS", "64", 1);
    NC_CHECK(nc_min_cache_tokens() == 64u);
    for (const char* bad : {"", "-5", "abc", "12x"}) {
        ::setenv("DYNAMO_NC_MIN_CACHE_TOKENS", bad, 1);
        NC_CHECK(nc_min_cache_tokens() == kNcDefaultMinCacheTokens);
    }
    ::unsetenv("DYNAMO_NC_MIN_CACHE_TOKENS");

    ::unsetenv("DYNAMO_NC_TOKEN_RECYCLER");
    NC_CHECK(!nc_token_recycler_enabled());  // opt-in
    ::unsetenv("DYNAMO_NO_NC_THINK_GUARD");
    NC_CHECK(nc_think_guard_enabled());
}

} // namespace

int main() {
    test_think_guard_state();
    test_think_greedy_matches_full_argmax();
    test_recycler_confidence_gate();
    test_env_defaults();
    std::printf("ALL test_nc_wave6_wire SUITES PASSED\n");
    return 0;
}

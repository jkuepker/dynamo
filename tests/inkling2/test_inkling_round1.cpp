// tests/inkling2/test_inkling_round1.cpp — logit_bias slot capacity and admission seed materialization.

#include "models/inkling2/inkling_graph.hpp"
#include "cache/spec_host_sampling.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace dynamo;
using namespace dynamo::inkling2;

static int g_failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

int main() {
    std::mt19937 rng(0x5EED0003u);
    for (int i = 0; i < 500; ++i) {
        const size_t n = (i == 0) ? 1024u : rng() % 1400u;
        std::vector<std::pair<int32_t, float>> bias(n);
        for (auto& b : bias) b = {static_cast<int32_t>(rng() % 200000u), static_cast<float>(rng() % 200) - 100.0f};
        std::vector<int32_t> ids(kLogitBiasSlotEntries + 1u, -1);
        std::vector<float>   vals(kLogitBiasSlotEntries + 1u, 0.0f);
        const uint32_t got = inkling_copy_logit_bias(bias, ids.data(), vals.data());
        CHECK(got == std::min<size_t>(n, 1024u));
        CHECK(ids.back() == -1);
        for (uint32_t k = 0; k < got; ++k) CHECK(ids[k] == bias[k].first && vals[k] == bias[k].second);
    }

    // Once materialized at admission, every later resolve (graph step, drafter, verifier) sees the same seed.
    SamplingParams a, b;
    const uint64_t sa = cache::resolve_engine_request_seed(a, 1);
    const uint64_t sb = cache::resolve_engine_request_seed(b, 2);
    CHECK(sa != sb);
    a.seed = sa;
    a.has_seed = true;
    for (uint64_t id : {0ull, 1ull, 99ull}) CHECK(cache::resolve_engine_request_seed(a, id) == sa);

    std::printf("test_inkling_round1: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}

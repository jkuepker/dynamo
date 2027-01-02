// tests/nemochonk/test_nc_round1.cpp — DSA NAX run-length gate and stop / deliverable-count properties.

#include "models/nemochonk/nc_constants.hpp"
#include "models/nemochonk/nc_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace dynamo::nemochonk;

static int g_failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

int main() {
    // 16 one-row decodes (T == 16) stay on the batched SIMT chunk.
    const std::vector<uint32_t> ones(16, 1u);
    CHECK(!nc_dsa_should_use_nax(ones, kNcDsaNaxMinRows));

    std::mt19937 rng(0x5EED0002u);
    for (int i = 0; i < 5000; ++i) {
        std::vector<uint32_t> runs(1 + rng() % 16);
        for (auto& r : runs) r = 1 + rng() % 40;
        const uint32_t longest = *std::max_element(runs.begin(), runs.end());
        CHECK(nc_dsa_should_use_nax(runs, kNcDsaNaxMinRows) == (longest >= kNcDsaNaxMinRows));
    }

    const std::vector<int32_t> eos{2}, stops{7};
    CHECK(!nc_is_stop_token(7, 0, 4, false, eos, stops));
    CHECK(nc_is_stop_token(7, 4, 4, false, eos, stops));
    CHECK(!nc_is_stop_token(2, 9, 0, true, eos, stops));
    CHECK(nc_is_stop_token(7, 9, 0, true, eos, stops));

    // The clamp matches what one-token-at-a-time delivery would do.
    for (int i = 0; i < 20000; ++i) {
        std::vector<int32_t> toks(1 + rng() % 8);
        for (auto& t : toks) t = static_cast<int32_t>(rng() % 10);
        const uint32_t max_tok = 1 + rng() % 12, done = rng() % max_tok, min_tok = rng() % 8;
        const bool ignore = (rng() & 1u) != 0u;
        uint32_t serial = 0, gen = done;
        for (int32_t t : toks) {
            ++serial;
            if (nc_is_stop_token(t, gen, min_tok, ignore, eos, stops)) break;
            if (++gen >= max_tok) break;
        }
        CHECK(nc_deliverable_count(toks, done, max_tok, min_tok, ignore, eos, stops) == serial);
    }
    std::printf("test_nc_round1: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}

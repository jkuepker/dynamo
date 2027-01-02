// tests/test_round1_guards.cpp — deterministic-seed property tests for `src/cache/serving_guards.hpp`.

#include "../src/cache/serving_guards.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

using namespace dynamo;
using namespace dynamo::cache;

static int g_failures = 0;
#define CHECK(c)                                                            \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

int main() {
    std::mt19937 rng(0x5EED0001u);
    std::uniform_real_distribution<float> exp10(-44.0f, 1.0f);
    for (int i = 0; i < 20000; ++i) {
        const float t = std::pow(10.0f, exp10(rng));
        const float s = sanitize_temperature(t);
        CHECK(s == 0.0f || s == t);
        CHECK((s == 0.0f) == (t < kMinSamplingTemperature));
        if (t > 0.0f) CHECK(std::isfinite(safe_inv_temperature(t)));
    }
    CHECK(sanitize_temperature(std::numeric_limits<float>::denorm_min()) == 0.0f);
    CHECK(sanitize_temperature(std::numeric_limits<float>::quiet_NaN()) == 0.0f);

    GenerationRequest req;
    CHECK(reject_unsupported_json_schema(req).ok());
    req.json_schema = "{}";
    CHECK(reject_unsupported_json_schema(req).code == ErrorCode::Unsupported);

    // Homogeneous bursts keep lockstep at every size; a short prompt never waits on a long one.
    for (const uint64_t p : {1024ull, 4096ull, 16384ull}) {
        for (uint64_t others = 1; others < 16; ++others) CHECK(burst_hold_allowed(others * p, p, p, 2048));
    }
    CHECK(!burst_hold_allowed(32768, 32768, 128, 2048));
    for (int i = 0; i < 20000; ++i) {
        const uint64_t busy = 64 + rng() % 4096, mine = 1 + rng() % 70000;
        const uint64_t largest = 1 + rng() % 70000, total = largest + rng() % 200000;
        if (burst_hold_allowed(total, largest, mine, busy)) CHECK(total <= 4 * busy || largest <= 4 * mine);
        else CHECK(total > 4 * busy && largest > 4 * mine);
    }
    std::printf("test_round1_guards: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}

// tests/test_round2_guards.cpp — deterministic-seed property tests for the Round 2 serving guards.

#include "../src/cache/serving_guards.hpp"
#include "../src/cache/spec_host_sampling.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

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

static void check_temperature(float t) {
    const float s = sanitize_temperature(t);
    CHECK(s == 0.0f || (s >= kMinSamplingTemperature && s <= kMaxSamplingTemperature));
    const float inv = safe_inv_temperature(t);
    CHECK(std::isfinite(inv) && inv > 0.0f);
}

int main() {
    // Any bit pattern (NaN payloads, +-Inf, subnormals, negatives) stays finite and in range.
    std::mt19937 rng(0x5EED0201u);
    for (int i = 0; i < 200000; ++i) check_temperature(std::bit_cast<float>(static_cast<uint32_t>(rng())));
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const float t : {inf, -inf, nan, -nan, 1e38f, 0.0f, -0.0f}) check_temperature(t);
    CHECK(sanitize_temperature(inf) == kMaxSamplingTemperature);
    CHECK(sanitize_temperature(1e38f) == kMaxSamplingTemperature);
    CHECK(sanitize_temperature(nan) == 0.0f);
    CHECK(safe_inv_temperature(inf) == 1.0f / kMaxSamplingTemperature);
    CHECK(safe_inv_temperature(nan) == 1.0f / kMinSamplingTemperature);

    // deliverable_count matches a one-token-at-a-time reference loop.
    for (int i = 0; i < 20000; ++i) {
        std::vector<int32_t> toks(rng() % 17u);
        for (auto& t : toks) t = static_cast<int32_t>(rng() % 12u);
        const uint32_t generated = rng() % 8u, max_tokens = generated + 1u + rng() % 12u;
        const uint32_t prompt = 1u + rng() % 8u, max_len = prompt + generated + 1u + rng() % 12u;
        const uint32_t min_tokens = rng() % 10u;
        const auto is_stop = [&](int32_t t, uint32_t gen_after) { return t == 0 && gen_after >= min_tokens; };
        uint32_t want = 0u, gen = generated;
        for (const int32_t t : toks) {
            ++want;
            ++gen;
            if (is_stop(t, gen) || gen >= max_tokens || prompt + gen >= max_len) break;
        }
        CHECK(deliverable_count(toks, generated, max_tokens, prompt, max_len, is_stop) == want);
    }

    // KV admission: an idle engine always admits; admitted demand never exceeds the pool.
    for (int i = 0; i < 20000; ++i) {
        const uint64_t total = 1u + rng() % 64u;
        KvAdmissionLoad load;
        uint64_t held_total = 0;
        CHECK(kv_admission_allowed(total * 2u, load, total, total));
        for (int r = 0; r < 12; ++r) {
            const uint64_t want = 1u + rng() % 16u;
            const uint64_t free = total - held_total;
            if (!kv_admission_allowed(want, load, total, free)) continue;
            if (load.active > 0) CHECK(load.committed + want <= total);
            const uint64_t held = std::min<uint64_t>(rng() % (want + 1u), free);
            held_total += held;
            load.add(held, want);
            CHECK(load.outstanding <= load.committed);
        }
    }
    CHECK(kv_pages_for(0, 64) == 0u && kv_pages_for(1, 64) == 1u && kv_pages_for(65, 64) == 2u);

    // Direct InklingGraph callers: one seed per sequence, distinct across sequences (seq_id 0 included).
    SamplingParams sp;
    for (int i = 0; i < 2000; ++i) {
        const uint32_t a = i == 0 ? 0u : static_cast<uint32_t>(rng() % 4096u);
        const uint32_t b = a + 1u + static_cast<uint32_t>(rng() % 64u);
        CHECK(resolve_slot_request_seed(sp, a) == resolve_slot_request_seed(sp, a));
        CHECK(resolve_slot_request_seed(sp, a) != resolve_slot_request_seed(sp, b));
    }
    sp.has_seed = true;
    sp.seed = 1234u;
    CHECK(resolve_slot_request_seed(sp, 0u) == resolve_slot_request_seed(sp, 9u));

    if (g_failures != 0) {
        std::fprintf(stderr, "%d round-2 guard checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_round2_guards\n");
    return 0;
}

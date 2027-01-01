// tests/muse_glimmer/test_mg_r5_safety.cpp — Round 5 regression & deterministic-seed randomized property tests:
//   MuseGlimmerEngine `debug_*` hook vocab validation (`mg_check_vocab`, used by debug_forward, debug_eval_rows,
//   debug_draft, debug_decode_batch, debug_spec_batch, debug_df_ring, and eval_prompt_logprobs).

#include "models/muse_glimmer/mg_graph.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::muse_glimmer;

int g_failures = 0;

#define MG_R5_CHECK(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

void test_mg_debug_vocab_regression() {
    constexpr uint32_t kVocab = 262144u;
    const char* hooks[] = {"debug_forward",      "debug_eval_rows(prefix)", "debug_eval_rows(rows)",
                           "debug_draft(ctx)",   "debug_draft(anchor_tok)", "debug_decode_batch",
                           "debug_spec_batch",   "debug_df_ring"};

    for (const char* hook : hooks) {
        // Valid boundary tokens pass.
        const std::vector<int32_t> good = {0, 1, 42, static_cast<int32_t>(kVocab - 1u)};
        MG_R5_CHECK(mg_check_vocab(good, kVocab, hook).ok(), "valid tokens accepted");

        // Adversarial negative / OOB tokens rejected with InvalidArgument and context preserved.
        for (int32_t bad : {-1, -17, INT32_MIN, static_cast<int32_t>(kVocab),
                            static_cast<int32_t>(kVocab + 1u), INT32_MAX}) {
            const std::vector<int32_t> v = {10, bad, 20};
            const Status st = mg_check_vocab(v, kVocab, hook);
            MG_R5_CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument, "bad token rejected");
            MG_R5_CHECK(st.message.find(hook) != std::string::npos, "error message names hook");
        }
    }

    // Empty span is vacuously valid; vocab==0 rejects any non-empty span.
    const std::vector<int32_t> empty;
    MG_R5_CHECK(mg_check_vocab(empty, kVocab, "debug_forward").ok(), "empty span ok");
    const std::vector<int32_t> zero_tok = {0};
    MG_R5_CHECK(mg_check_vocab(zero_tok, 0u, "debug_forward").code == ErrorCode::InvalidArgument,
                "vocab==0 rejects token 0");
    MG_R5_CHECK(mg_check_vocab(zero_tok, 0u, nullptr).code == ErrorCode::InvalidArgument,
                "null context handled safely");

    std::printf("[PASS] test_mg_debug_vocab_regression\n");
}

void test_mg_debug_vocab_property() {
    std::mt19937_64 rng(0xB6D3B065ull);
    constexpr uint32_t kTrials = 1000u;

    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t vocab = 1u + static_cast<uint32_t>(rng() % 16384u);
        const uint32_t len   = static_cast<uint32_t>(rng() % 128u);

        std::vector<int32_t> ids(len);
        bool any_bad = false;
        for (uint32_t i = 0; i < len; ++i) {
            const uint32_t r = static_cast<uint32_t>(rng() % 35u);
            if (r == 0u) {
                ids[i] = -1 - static_cast<int32_t>(rng() % 500u);
                any_bad = true;
            } else if (r == 1u) {
                ids[i] = static_cast<int32_t>(vocab + (rng() % 500u));
                any_bad = true;
            } else if (r == 2u) {
                ids[i] = (rng() & 1u) ? INT32_MIN : INT32_MAX;
                any_bad = true;
            } else {
                ids[i] = static_cast<int32_t>(rng() % vocab);
            }
        }

        const Status st = mg_check_vocab(ids, vocab, "debug_prop");
        MG_R5_CHECK(st.code == (any_bad ? ErrorCode::InvalidArgument : ErrorCode::Ok),
                    "prop: mg_check_vocab matches exact oracle");
    }

    std::printf("[PASS] test_mg_debug_vocab_property (%u trials)\n", kTrials);
}

} // namespace

int main() {
    std::printf("=== Muse-Glimmer Round 5 Safety & Property Suite ===\n");
    test_mg_debug_vocab_regression();
    test_mg_debug_vocab_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== MUSE-GLIMMER ROUND 5 SAFETY SUITE PASSED ===\n");
    return 0;
}

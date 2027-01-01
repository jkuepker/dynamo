// tests/inkling2/test_inkling_r5_safety.cpp — Round 5 regression & deterministic-seed randomized property tests:
//   InklingEngine::submit / eval_prompt_logprobs / InklingGraph::encode_forward_48_visits upfront vocab and
//   context-length validation (targeted boundary checks + 1,000-trial randomized property test).

#include "models/inkling2/inkling_graph.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::inkling2;

int g_failures = 0;

#define INK_R5_CHECK(cond, msg)                                                                 \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

void test_inkling_validation_regression() {
    constexpr uint32_t kVocab  = 131072u;
    constexpr uint32_t kMaxLen = 4096u;

    // 1. Empty prompt rejected with InvalidArgument.
    {
        std::vector<int32_t> empty;
        INK_R5_CHECK(inkling_validate_submit_prompt(empty, kVocab, kMaxLen).code == ErrorCode::InvalidArgument,
                     "submit rejects empty prompt");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(empty, kVocab, kMaxLen).code == ErrorCode::InvalidArgument,
                     "eval_prompt_logprobs rejects empty prompt");
        INK_R5_CHECK(inkling_validate_tokens(empty, kVocab).ok(), "validate_tokens accepts empty span");
    }

    // 2. Negative & >= vocab_size_real tokens rejected with InvalidArgument.
    for (int32_t bad : {-1, -42, INT32_MIN, static_cast<int32_t>(kVocab), static_cast<int32_t>(kVocab + 1u),
                        INT32_MAX}) {
        const std::vector<int32_t> p = {0, 17, bad, static_cast<int32_t>(kVocab - 1u)};
        INK_R5_CHECK(inkling_validate_tokens(p, kVocab).code == ErrorCode::InvalidArgument,
                     "validate_tokens rejects out-of-vocab token");
        INK_R5_CHECK(inkling_validate_submit_prompt(p, kVocab, kMaxLen).code == ErrorCode::InvalidArgument,
                     "submit rejects out-of-vocab token");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(p, kVocab, kMaxLen).code == ErrorCode::InvalidArgument,
                     "eval_prompt_logprobs rejects out-of-vocab token");
    }

    // 3. Valid boundary token IDs (0 and vocab_size_real - 1).
    {
        const std::vector<int32_t> ok_toks = {0, 1, static_cast<int32_t>(kVocab - 1u)};
        INK_R5_CHECK(inkling_validate_tokens(ok_toks, kVocab).ok(), "boundary tokens valid");
        INK_R5_CHECK(inkling_validate_submit_prompt(ok_toks, kVocab, kMaxLen).ok(), "submit accepts boundary tokens");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(ok_toks, kVocab, kMaxLen).ok(),
                     "eval_prompt_logprobs accepts boundary tokens");
    }

    // 4. Context length boundaries:
    //    - submit requires size < max_model_len (at least 1 decode slot)
    //    - eval_prompt_logprobs allows size <= max_model_len and rejects size > max_model_len with ContextOverflow
    {
        std::vector<int32_t> len_minus_1(kMaxLen - 1u, 12);
        std::vector<int32_t> len_exact(kMaxLen, 12);
        std::vector<int32_t> len_plus_1(kMaxLen + 1u, 12);

        INK_R5_CHECK(inkling_validate_submit_prompt(len_minus_1, kVocab, kMaxLen).ok(),
                     "submit allows max_model_len - 1");
        INK_R5_CHECK(inkling_validate_submit_prompt(len_exact, kVocab, kMaxLen).code == ErrorCode::ContextOverflow,
                     "submit rejects max_model_len with ContextOverflow");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(len_exact, kVocab, kMaxLen).ok(),
                     "eval_prompt_logprobs allows exact max_model_len");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(len_plus_1, kVocab, kMaxLen).code == ErrorCode::ContextOverflow,
                     "eval_prompt_logprobs rejects max_model_len + 1 with ContextOverflow");
    }

    // 5. vocab_size_real == 0 rejects any non-empty prompt.
    {
        const std::vector<int32_t> p = {0};
        INK_R5_CHECK(inkling_validate_submit_prompt(p, 0u, kMaxLen).code == ErrorCode::InvalidArgument,
                     "vocab==0 rejects token 0");
        INK_R5_CHECK(inkling_validate_prompt_logprobs(p, 0u, kMaxLen).code == ErrorCode::InvalidArgument,
                     "vocab==0 rejects token 0 in plp");
    }

    std::printf("[PASS] test_inkling_validation_regression\n");
}

void test_inkling_validation_property() {
    std::mt19937_64 rng(0x1A411A65ull);
    constexpr uint32_t kTrials = 1000u;

    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t vocab   = 1u + static_cast<uint32_t>(rng() % 8192u);
        const uint32_t max_len = 2u + static_cast<uint32_t>(rng() % 256u);
        const uint32_t len     = static_cast<uint32_t>(rng() % (max_len + 16u));

        std::vector<int32_t> toks(len);
        bool any_bad = false;
        for (uint32_t i = 0; i < len; ++i) {
            const uint32_t pick = static_cast<uint32_t>(rng() % 40u);
            if (pick == 0u) {
                toks[i] = -1 - static_cast<int32_t>(rng() % 1000u);
                any_bad = true;
            } else if (pick == 1u) {
                toks[i] = static_cast<int32_t>(vocab + (rng() % 1000u));
                any_bad = true;
            } else if (pick == 2u) {
                toks[i] = (rng() & 1u) ? INT32_MIN : INT32_MAX;
                any_bad = true;
            } else {
                toks[i] = static_cast<int32_t>(rng() % vocab);
            }
        }

        // Token validator oracle
        const Status st_tok = inkling_validate_tokens(toks, vocab);
        INK_R5_CHECK(st_tok.code == (any_bad ? ErrorCode::InvalidArgument : ErrorCode::Ok),
                     "prop: inkling_validate_tokens matches oracle");

        // submit validator oracle
        const Status st_sub = inkling_validate_submit_prompt(toks, vocab, max_len);
        if (len == 0u) {
            INK_R5_CHECK(st_sub.code == ErrorCode::InvalidArgument, "prop: submit empty -> InvalidArgument");
        } else if (len >= max_len) {
            INK_R5_CHECK(st_sub.code == ErrorCode::ContextOverflow, "prop: submit >=max_len -> ContextOverflow");
        } else if (any_bad) {
            INK_R5_CHECK(st_sub.code == ErrorCode::InvalidArgument, "prop: submit bad tok -> InvalidArgument");
        } else {
            INK_R5_CHECK(st_sub.ok(), "prop: submit valid -> Ok");
        }

        // eval_prompt_logprobs validator oracle
        const Status st_plp = inkling_validate_prompt_logprobs(toks, vocab, max_len);
        if (len == 0u) {
            INK_R5_CHECK(st_plp.code == ErrorCode::InvalidArgument, "prop: plp empty -> InvalidArgument");
        } else if (len > max_len) {
            INK_R5_CHECK(st_plp.code == ErrorCode::ContextOverflow, "prop: plp >max_len -> ContextOverflow");
        } else if (any_bad) {
            INK_R5_CHECK(st_plp.code == ErrorCode::InvalidArgument, "prop: plp bad tok -> InvalidArgument");
        } else {
            INK_R5_CHECK(st_plp.ok(), "prop: plp valid -> Ok");
        }
    }

    std::printf("[PASS] test_inkling_validation_property (%u trials)\n", kTrials);
}

} // namespace

int main() {
    std::printf("=== Inkling2 Round 5 Safety & Property Suite ===\n");
    test_inkling_validation_regression();
    test_inkling_validation_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== INKLING2 ROUND 5 SAFETY SUITE PASSED ===\n");
    return 0;
}

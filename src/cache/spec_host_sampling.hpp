#pragma once

// src/cache/spec_host_sampling.hpp — Shared host-side request seed resolution, zero-allocation
// `TargetDistScratch` distribution building, and opt-in keyed Gumbel-Max compare-only speculative
// verification (`DYNAMO_SPEC_GUMBEL_KEYED=1`).
//
// Pure C++20 header (family-agnostic; zero Metal/Obj-C++ dependencies).

#include "armature/spec_sampling.hpp"
#include "dynamo/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace dynamo::cache {

// Process-latched opt-in gate for keyed Gumbel-Max compare-only speculative sampling (default OFF).
inline bool spec_gumbel_keyed_enabled() noexcept {
    static const bool kEnabled = []() noexcept -> bool {
        const char* e = std::getenv("DYNAMO_SPEC_GUMBEL_KEYED");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return kEnabled;
}

// Monotonic fallback ID for internal/direct paths where `request_id == 0` and `!sp.has_seed`.
inline uint64_t next_fallback_seed_request_id() noexcept {
    static std::atomic<uint64_t> g_fallback_id{1};
    return g_fallback_id.fetch_add(1u, std::memory_order_relaxed);
}

// Unified request seed resolution across all Dynamo engines via `armature::resolve_request_seed`:
//   - Preserves explicit `sp.has_seed == true` verbatim (including `sp.seed == 0`).
//   - Mixes process entropy with `request_id` (or a monotonic fallback ID if `request_id == 0`) when unseeded.
inline uint64_t resolve_engine_request_seed(const SamplingParams& sp, uint64_t request_id) noexcept {
    if (sp.has_seed) {
        return armature::resolve_request_seed(sp, request_id);
    }
    const uint64_t effective_id = (request_id != 0u) ? request_id : next_fallback_seed_request_id();
    return armature::resolve_request_seed(sp, effective_id);
}

// Seed for graph-level callers that pass an unseeded request: keyed by the KV slot's sequence id, so every step of a
// sequence (drafter and verifier alike) draws from one stream and sequences differ. Engines materialize a per-request
// seed (`has_seed`) at admission, which is preserved verbatim.
inline uint64_t resolve_slot_request_seed(const SamplingParams& sp, uint32_t seq_id) noexcept {
    return resolve_engine_request_seed(sp, uint64_t(seq_id) + 1u);  // +1: 0 would draw a fresh id on every call
}

enum class HostSpecSamplingMode : uint8_t {
    // Default (`DYNAMO_SPEC_GUMBEL_KEYED=0`): independent draws + zero-bias `spec_reject_step`.
    Rejection = 0,
    // Opt-in (`DYNAMO_SPEC_GUMBEL_KEYED=1`): Gumbel-Max coupled drafts + STRICT compare-only verify.
    // Coupled drafts MUST NEVER pass through `spec_reject_step`.
    KeyedGumbel = 1,
};

struct HostVerifyStepResult {
    int32_t token    = 0;
    bool    accepted = false;
};

// Reusable, zero-allocation (after `reserve(vocab_size)`) host sampler & speculative verifier.
// Single-threaded per instance (own one per engine worker loop or sequence).
class HostSpecSampler {
public:
    explicit HostSpecSampler(HostSpecSamplingMode mode = spec_gumbel_keyed_enabled()
                                                             ? HostSpecSamplingMode::KeyedGumbel
                                                             : HostSpecSamplingMode::Rejection) noexcept
        : mode_(mode) {}

    void reserve(size_t vocab_size) {
        scratch_.reserve(vocab_size);
        work_dist_.entries.reserve(vocab_size);
    }

    HostSpecSamplingMode mode() const noexcept { return mode_; }
    bool                 is_keyed_gumbel() const noexcept { return mode_ == HostSpecSamplingMode::KeyedGumbel; }

    armature::cache::TargetDistScratch& scratch() noexcept { return scratch_; }
    armature::cache::SparseDist&        work_dist() noexcept { return work_dist_; }

    // Diagnostic counters (verifiable by tests: in KeyedGumbel mode `reject_step_calls()` MUST remain 0).
    uint64_t reject_step_calls() const noexcept { return reject_step_calls_; }
    uint64_t keyed_verify_calls() const noexcept { return keyed_verify_calls_; }
    void     reset_counters() noexcept {
        reject_step_calls_  = 0;
        keyed_verify_calls_ = 0;
    }

    // Zero-allocation distribution build into caller-owned `out` (after warmup / `reserve`).
    void build_dist_into(const float* logits,
                         size_t vocab_size,
                         const SamplingParams& sp,
                         armature::cache::SparseDist& out,
                         bool zero_top_p_keeps_one = true) {
        armature::cache::build_target_dist_into(logits, vocab_size, sp, scratch_, out, zero_top_p_keeps_one);
    }

    // Zero-allocation distribution build into internal `work_dist_`.
    const armature::cache::SparseDist& build_work_dist(const float* logits,
                                                       size_t vocab_size,
                                                       const SamplingParams& sp,
                                                       bool zero_top_p_keeps_one = true) {
        build_dist_into(logits, vocab_size, sp, work_dist_, zero_top_p_keeps_one);
        return work_dist_;
    }

    // Greedy or sampled single-row decode (`spec=off` or prompt-end token).
    // In `KeyedGumbel` mode, draws via `sample_dist_keyed(p, seed, pos)` so `spec=off` matches `spec=on`.
    int32_t sample_single(const float* logits,
                          size_t vocab_size,
                          const SamplingParams& sp,
                          uint64_t seed,
                          uint64_t pos,
                          uint64_t* rng_state,
                          bool zero_top_p_keeps_one = true) {
        if (!(sp.temperature > 0.0f) && sp.logit_bias.empty()) {
            float   best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            for (size_t i = 0; i < vocab_size; ++i) {
                const float v = std::isnan(logits[i]) ? -std::numeric_limits<float>::infinity() : logits[i];
                if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
                    best_v = v;
                    best_i = static_cast<int32_t>(i);
                }
            }
            return best_i;
        }
        build_dist_into(logits, vocab_size, sp, work_dist_, zero_top_p_keeps_one);
        if (!(sp.temperature > 0.0f)) {
            return work_dist_.entries.empty() ? 0 : work_dist_.entries.front().id;
        }
        const int32_t tok = (mode_ == HostSpecSamplingMode::KeyedGumbel)
                                ? armature::cache::sample_dist_keyed(work_dist_, seed, pos)
                                : armature::cache::sample_dist(work_dist_, rng_state);
        return tok >= 0 ? tok : 0;
    }

    // Draft token proposal into reusable `out_draft_dist`.
    // In `KeyedGumbel` mode, couples the draft draw to `(seed, draft_pos)` via `sample_dist_keyed`.
    int32_t sample_draft(const float* logits,
                         size_t vocab_size,
                         const SamplingParams& draft_sp,
                         uint64_t seed,
                         uint64_t draft_pos,
                         uint64_t* rng_state,
                         bool zero_top_p_keeps_one,
                         armature::cache::SparseDist& out_draft_dist) {
        build_dist_into(logits, vocab_size, draft_sp, out_draft_dist, zero_top_p_keeps_one);
        if (mode_ == HostSpecSamplingMode::KeyedGumbel) {
            return armature::cache::sample_dist_keyed(out_draft_dist, seed, draft_pos);
        }
        return armature::cache::sample_dist(out_draft_dist, rng_state);
    }

    // Verify a single draft token at sequence position `pos` against `target_dist`.
    // STRICT COMPARE-ONLY GUARDRAIL:
    //   - `KeyedGumbel` NEVER invokes `spec_reject_step`; draws `y = sample_dist_keyed(target_dist, seed, pos)`
    //     and accepts iff `y >= 0 && y == draft_tok`.
    //   - `Rejection` invokes `armature::cache::spec_reject_step`.
    HostVerifyStepResult verify_draft_row(const armature::cache::SparseDist& target_dist,
                                          const armature::cache::SparseDist& draft_dist,
                                          int32_t draft_tok,
                                          uint64_t seed,
                                          uint64_t pos,
                                          uint64_t* rng_state) noexcept {
        if (mode_ == HostSpecSamplingMode::KeyedGumbel) {
            ++keyed_verify_calls_;
            const int32_t y  = armature::cache::sample_dist_keyed(target_dist, seed, pos);
            const bool    ok = (y >= 0 && y == draft_tok);
            return HostVerifyStepResult{y >= 0 ? y : 0, ok};
        }
        ++reject_step_calls_;
        int32_t    out_tok = 0;
        const bool ok      = armature::cache::spec_reject_step(target_dist, draft_dist, draft_tok, rng_state, &out_tok);
        return HostVerifyStepResult{out_tok >= 0 ? out_tok : 0, ok};
    }

    // Bonus token draw after all K drafts in a chain were accepted (at sequence position `pos0 + K`).
    int32_t sample_bonus_row(const armature::cache::SparseDist& target_dist,
                             uint64_t seed,
                             uint64_t pos,
                             uint64_t* rng_state) noexcept {
        if (mode_ == HostSpecSamplingMode::KeyedGumbel) {
            ++keyed_verify_calls_;
            const int32_t tok = armature::cache::sample_dist_keyed(target_dist, seed, pos);
            return tok >= 0 ? tok : 0;
        }
        const int32_t tok = armature::cache::sample_dist(target_dist, rng_state);
        return tok >= 0 ? tok : 0;
    }

    // Full-chain verification helper (delegates directly to `spec_verify_chain_keyed` in KeyedGumbel mode).
    armature::cache::KeyedVerifyResult verify_chain(const std::vector<int32_t>& draft_tokens,
                                                    const std::vector<armature::cache::SparseDist>& target_dists,
                                                    const std::vector<armature::cache::SparseDist>& draft_dists,
                                                    uint64_t seed,
                                                    uint64_t pos0,
                                                    uint64_t* rng_state) {
        if (mode_ == HostSpecSamplingMode::KeyedGumbel) {
            ++keyed_verify_calls_;
            return armature::cache::spec_verify_chain_keyed(draft_tokens, target_dists, seed, pos0);
        }
        armature::cache::KeyedVerifyResult res;
        if (target_dists.empty()) return res;
        const size_t n_check = std::min({draft_tokens.size(), target_dists.size(), draft_dists.size()});
        res.emitted.reserve(std::min(draft_tokens.size() + 1u, target_dists.size()));
        for (size_t i = 0; i < n_check; ++i) {
            const HostVerifyStepResult step =
                verify_draft_row(target_dists[i], draft_dists[i], draft_tokens[i], seed, pos0 + i, rng_state);
            res.emitted.push_back(step.token);
            if (step.accepted) {
                ++res.accepted;
            } else {
                res.committed = static_cast<uint32_t>(res.emitted.size());
                return res;
            }
        }
        if (n_check == draft_tokens.size() && target_dists.size() > draft_tokens.size()) {
            const int32_t bonus =
                sample_bonus_row(target_dists[draft_tokens.size()], seed, pos0 + draft_tokens.size(), rng_state);
            res.emitted.push_back(bonus);
        }
        res.committed = static_cast<uint32_t>(res.emitted.size());
        return res;
    }

private:
    HostSpecSamplingMode               mode_ = HostSpecSamplingMode::Rejection;
    armature::cache::TargetDistScratch scratch_;
    armature::cache::SparseDist        work_dist_;
    uint64_t                           reject_step_calls_  = 0;
    uint64_t                           keyed_verify_calls_ = 0;
};

} // namespace dynamo::cache

#pragma once

// src/models/nemochonk/nc_trainfree.hpp — CPU-only policies used by `NemoChonkEngine` around the GPU graph:
//   * `NcThinkGuard`: per-request reasoning-budget tracking + `[/THINK]` soft-landing bias.
//   * `nc_recycler_confident_len`: confidence gate that decides whether a train-free `TokenRecyclerDrafter`
//     proposal may replace the neural MTP draft. Drafts never change T = 0 output (rows-exact verify); the gate
//     only protects throughput.

#include "nc_constants.hpp"

#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"
#include "armature/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace dynamo::nemochonk {

struct NcThinkGuard {
    bool     enabled      = false;  // explicit per-request `thinking_budget` and not rolled back
    bool     in_reasoning = false;  // inside an open [THINK] block
    uint32_t used         = 0;      // reasoning tokens so far (markers excluded)
    uint32_t budget       = 0;
    uint32_t max_tokens   = 0;

    void observe(int32_t tok) noexcept {
        if (tok == kTokThink) {
            in_reasoning = true;
        } else if (tok == kTokThinkEnd) {
            in_reasoning = false;
        } else if (in_reasoning) {
            ++used;
        }
    }

    // Seeds `in_reasoning` from a prompt that ends inside an open [THINK] block.
    void start(std::span<const int32_t> prompt) noexcept {
        in_reasoning = false;
        for (size_t i = prompt.size(); i > 0; --i) {
            if (prompt[i - 1u] == kTokThinkEnd) return;
            if (prompt[i - 1u] == kTokThink) {
                in_reasoning = true;
                return;
            }
        }
    }

    // Logit bias for [/THINK] at the next position; 0 when inactive.
    float bias(bool* out_force_close) const noexcept {
        if (out_force_close != nullptr) *out_force_close = false;
        if (!enabled || !in_reasoning) return 0.0f;
        return armature::compute_think_guard_bias(used, budget, max_tokens, out_force_close);
    }
};

// Greedy argmax of `row` after adding `bias` to [/THINK] only, given the unbiased argmax `greedy_id`
// (lowest id wins ties, NaN counts as -inf). O(1): no other logit moves.
inline int32_t nc_think_greedy(const float* row, int32_t greedy_id, float bias, bool force_close) noexcept {
    if (force_close) return kTokThinkEnd;
    if (!(bias > 0.0f) || greedy_id == kTokThinkEnd) return greedy_id;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const float end  = std::isnan(row[kTokThinkEnd]) ? kNegInf : row[kTokThinkEnd] + bias;
    const float best = std::isnan(row[greedy_id]) ? kNegInf : row[greedy_id];
    return (end > best || (end == best && kTokThinkEnd < greedy_id)) ? kTokThinkEnd : greedy_id;
}

// Length of the leading run of `drafts` (proposed from `r.cursor_token()`) in which every transition is the
// strongest edge, carries >= `kNcRecyclerMinWeight` units and holds >= 3/4 of its source token's edge weight.
inline uint32_t nc_recycler_confident_len(const armature::cache::TokenRecyclerDrafter& r,
                                          std::span<const int32_t> drafts) noexcept {
    constexpr uint64_t kMinScore = uint64_t(kNcRecyclerMinWeight) *
                                   armature::cache::TokenRecyclerDrafter::kWeightUnitQ16;
    armature::cache::RecycledEdge edges[kNcRecyclerFanout];
    int32_t  prev = r.cursor_token();
    uint32_t n    = 0;
    for (const int32_t tok : drafts) {
        const uint32_t ne = r.outgoing_edges(prev, edges, kNcRecyclerFanout);
        if (ne == 0 || edges[0].next_id != tok || edges[0].score_q16 < kMinScore) break;
        uint64_t total = 0;
        for (uint32_t i = 0; i < ne; ++i) total += edges[i].score_q16;
        if (uint64_t(edges[0].score_q16) * 4u < total * 3u) break;
        prev = tok;
        ++n;
    }
    return n;
}

// Per-slot MorphSpec preset for NemoChonk-95B (`<= 1.35 MiB` L1 per slot; per-step floor `p >= 0.45`).
inline armature::cache::MorphSpecConfig nc_make_morph_spec_config() noexcept {
    armature::cache::MorphSpecConfig c = armature::cache::MorphSpecConfig::compact_slot_preset();
    c.min_chain_prob = 0.45f;
    return c;
}

// Confidence gate for bypassing serial 3-step GPU `mtp_forward` with a zero-cost `MorphSpecDrafter` chain:
//   * On `--spec suffix` (`!has_neural_mtp`), there is no neural MTP fallback, so any `len >= 1` (`p >= 0.45`) wins.
//   * On `--spec mtp` / `--spec suffix+mtp`, bypass serial GPU MTP whenever `expected_accepted >= 1.75` OR
//     `len >= 2` with per-step `p >= 0.45` (enforced by `min_chain_prob = 0.45f`, giving `E >= 0.45 + 0.45^2 = 0.6525`).
inline bool nc_morph_confident_chain(uint32_t len,
                                     uint32_t max_k,
                                     double expected_accepted,
                                     bool has_neural_mtp) noexcept {
    if (len == 0u || max_k == 0u) return false;
    if (!has_neural_mtp) return true;
    if (expected_accepted >= 1.75) return true;
    const uint32_t min_len = std::min<uint32_t>(2u, max_k);
    const double   min_exp = (min_len >= 2u) ? (0.45 + 0.45 * 0.45 - 1e-6) : (0.45 - 1e-6);
    return len >= min_len && expected_accepted >= min_exp;
}

// Round 1 strengthened cost-aware MorphSpec bypass gate:
// Compares zero-draft-cost MorphSpec chain throughput `(1 + E_morph) / verify_ms(1 + len)` against
// live neural MTP throughput `(1 + neural_acc_ema) / (neural_draft_ms + verify_ms(1 + max_k))`
// (same throughput margin criterion as `MorphSpecDrafter::should_bypass_neural`).
// Prevents weak `p=0.45` k=2 chains from replacing a stronger neural MTP drafter, while still
// allowing immediate bypass on `--spec suffix` / batch copy-only (`!has_neural_mtp`).
inline bool nc_morph_should_bypass_neural(uint32_t len,
                                          uint32_t max_k,
                                          double expected_accepted,
                                          bool has_neural_mtp,
                                          double neural_acc_ema,
                                          double verify_base_ms = 24.0,
                                          double verify_per_row_ms = 2.0,
                                          double neural_draft_ms = 6.0,
                                          double margin = 0.05) noexcept {
    if (len == 0u || max_k == 0u) return false;
    if (!has_neural_mtp) return true;
    const double e_morph  = std::isfinite(expected_accepted) ? std::max(0.0, expected_accepted) : 0.0;
    const double e_neural = std::isfinite(neural_acc_ema) ? std::max(0.0, neural_acc_ema) : 0.0;
    const double v_base   = (std::isfinite(verify_base_ms) && verify_base_ms > 0.0) ? verify_base_ms : 24.0;
    const double v_row    = (std::isfinite(verify_per_row_ms) && verify_per_row_ms >= 0.0) ? verify_per_row_ms : 2.0;
    const double d_ms     = (std::isfinite(neural_draft_ms) && neural_draft_ms >= 0.0) ? neural_draft_ms : 0.0;
    const double m        = (std::isfinite(margin) && margin >= 0.0) ? margin : 0.05;

    const double morph_step  = std::max(1e-6, v_base + v_row * double(len));
    const double neural_step = std::max(1e-6, d_ms + v_base + v_row * double(max_k));
    const double morph_tps   = (1.0 + e_morph) / morph_step;
    const double neural_tps  = (1.0 + e_neural) / neural_step;
    return morph_tps >= (1.0 + m) * neural_tps;
}

// Online step-latency model shared by all slots of the engine (single-sequence decode). Priors are the M5 Max
// BF16 measurements; `verify` adapts from every verify step, `draft` (`DraftLatencyEma`) from every MTP draft, and
// `catchup_ms_per_row` from KV-only MTP catch-up passes.
struct NcSpecLatency {
    armature::cache::VerifyLatencyCurve verify{};
    armature::cache::DraftLatencyEma    draft{};
    double                              catchup_ms_per_row = 0.35;

    NcSpecLatency() noexcept {
        verify.default_anchor_ms   = 24.0;
        verify.default_slope_ms    = 3.0;
        draft.default_base_ms      = 0.0;
        draft.default_per_depth_ms = 3.0;
    }
    void observe_verify(uint32_t rows, double ms) noexcept { verify.observe(1u, rows, ms); }
    void observe_draft(uint32_t depth, double ms) noexcept { draft.observe(depth, ms); }
    void observe_catchup(uint32_t rows, double ms) noexcept {
        if (rows == 0u || !std::isfinite(ms) || !(ms > 0.0)) return;
        const double per_row = std::clamp(ms / double(rows), 0.01, 5.0);
        catchup_ms_per_row   = 0.8 * catchup_ms_per_row + 0.2 * per_row;
    }
};

// Round 3 zero-alloc cost-aware choice between a MorphSpec chain with exact per-step conditional probabilities
// `p_chain` (`MorphSpecDrafter::propose_chain_with_probs`) and serial MTP drafting at depth `neural_depth`
// (0 = no neural drafter), pricing deferred KV-only MTP catch-up debt via `neural_catchup_ms_per_skipped_row`.
// Reuses caller's persistent `scratch` and `plan` (0 steady-state heap allocations).
inline uint32_t nc_plan_morph_depth_into(std::span<const float> p_chain,
                                         uint32_t neural_depth,
                                         double neural_rate,
                                         const NcSpecLatency& lat,
                                         armature::cache::DraftPlannerScratch* scratch,
                                         armature::cache::BatchedDraftPlan* plan,
                                         double catchup_ms_per_row = -1.0,
                                         double margin = 0.05) noexcept {
    const uint32_t len = static_cast<uint32_t>(std::min<size_t>(p_chain.size(), kMaxTrainFreeDepth));
    if (len == 0u || scratch == nullptr || plan == nullptr) return 0u;

    armature::cache::DraftSlotInput in{};
    in.p_chain = p_chain.first(len);
    if (neural_depth > 0u) {
        in.neural_ema = static_cast<float>(
            armature::cache::neural_step_prob_from_acceptance_rate(neural_rate, neural_depth));
        in.neural_max_depth = neural_depth;
    }
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms           = lat.draft.base_ms();
    cfg.neural_draft_ms_per_depth = lat.draft.per_depth_ms();
    lat.draft.apply(cfg);
    cfg.bypass_margin                     = margin;
    cfg.max_total_rows                    = 1u + kMaxTrainFreeDepth;
    cfg.max_per_slot_depth                = kMaxTrainFreeDepth;
    cfg.neural_catchup_ms_per_skipped_row = (neural_depth > 0u)
                                                ? (catchup_ms_per_row >= 0.0 ? catchup_ms_per_row : lat.catchup_ms_per_row)
                                                : 0.0;
    armature::cache::plan_batched_draft_depths_into(
        std::span<const armature::cache::DraftSlotInput>(&in, 1u), lat.verify, cfg, scratch, plan);
    if (!plan->slots.empty() && plan->slots[0].source == armature::cache::DraftSource::TrainFree) {
        return neural_depth == 0u ? std::max(std::min(plan->slots[0].depth, len), std::min(len, kMaxMtpDepth))
                                  : std::min(plan->slots[0].depth, len);
    }
    return neural_depth == 0u ? std::min(len, kMaxMtpDepth) : 0u;
}

// Round 2 cost-aware choice between a MorphSpec chain of `len` tokens (expected accepted `expected_accepted`)
// and serial MTP drafting at depth `neural_depth` (0 = no neural drafter) whose measured accepted/proposed rate
// is `neural_rate`. Returns the train-free depth to verify (<= len), or 0 to leave the step to the next drafter.
inline uint32_t nc_plan_morph_depth(uint32_t len,
                                    double expected_accepted,
                                    uint32_t neural_depth,
                                    double neural_rate,
                                    const NcSpecLatency& lat,
                                    double margin = 0.05) noexcept {
    len = std::min(len, kMaxTrainFreeDepth);
    if (len == 0u || !std::isfinite(expected_accepted) || !(expected_accepted > 0.0)) return 0u;

    float chain[kMaxTrainFreeDepth];
    const float p = static_cast<float>(
        armature::cache::neural_step_prob_from_acceptance_rate(expected_accepted / double(len), len));
    for (uint32_t i = 0u; i < len; ++i) chain[i] = p;

    armature::cache::DraftSlotInput in{};
    in.p_chain = std::span<const float>(chain, len);
    if (neural_depth > 0u) {
        in.neural_ema = static_cast<float>(
            armature::cache::neural_step_prob_from_acceptance_rate(neural_rate, neural_depth));
        in.neural_max_depth = neural_depth;
    }
    armature::cache::DraftPlannerConfig cfg{};
    cfg.neural_draft_ms           = lat.draft.base_ms();
    cfg.neural_draft_ms_per_depth = lat.draft.per_depth_ms();
    lat.draft.apply(cfg);
    cfg.bypass_margin      = margin;
    cfg.max_total_rows     = 1u + kMaxTrainFreeDepth;
    cfg.max_per_slot_depth = kMaxTrainFreeDepth;
    const auto d = armature::cache::choose_draft_source_and_depth(in, lat.verify, cfg);
    if (d.source == armature::cache::DraftSource::TrainFree) {
        // With no neural drafter to fall back on, keep the pre-R2 floor of <= 3 rows.
        return neural_depth == 0u ? std::max(std::min(d.depth, len), std::min(len, kMaxMtpDepth))
                                  : std::min(d.depth, len);
    }
    return neural_depth == 0u ? std::min(len, kMaxMtpDepth) : 0u;
}

} // namespace dynamo::nemochonk

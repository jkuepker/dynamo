#pragma once
// src/models/muse_glimmer/mg_tree_spec.hpp — flat32 verify trees (#1 chain + #2 comb), acceptance, Mode B sampling.
//
// flat32 (`#1+#2` comb, R <= 31; NO SVD S = 256 head screen — a proven acceptance regression in stator):
//   row 0            = the anchor (last committed token, position pos0)
//   rows 1 .. k      = the #1 draft chain (depth t, parent t - 1)
//   rows k + 1 .. R-1 = #2 "teeth": at depth d the runner-up candidate, child of chain row d - 1 (a leaf)
// Row r lives in KV slot pos0 + r but is RoPE'd / windowed at its logical position pos0 + depth(r); its visibility
// mask (bit j = tree row j) is its ancestor set + itself, so a chain row t sees exactly the key list of an R = 1
// decode at pos0 + t (mg_attn_decode with use_mask is bit-identical to decode for it).
//
// Greedy acceptance walks from row 0: the child whose token equals the target argmax of the current row (chain child
// first, then the tooth) is accepted; the walk ends at a leaf or a miss, and the target argmax of the last accepted
// row is the bonus token. Teeth and graft rows are the non-contiguous ones: the commit moves the KV (+ drafter tap)
// row of every accepted path row whose slot pos0 + row differs from pos0 + depth, in ascending depth.
// Greedy trees may append MorphSpec graft branches after the teeth (`mg_append_grafts`), in the rows the comb left.
//
// Mode B (T > 0, sampled_spec): full flat32 `#1+#2` comb trees (or chain-only when rolled back via
// DYNAMO_NO_MG_W7_SAMPLED_TREE=1) with deterministic point-mass proposals (top-2 argmax DFlash-2 picks / suffix
// copies), verified losslessly via `armature::cache::spec_verify_tree_sampled` (recursive residual rejection: test #1
// chain child first, remove its mass on reject, test #2 tooth child against the residual, then resample if both reject)
// — exact samples from the target distribution p (softcapped logits, logit_bias, temperature, top-k -> top-p -> min-p).

#include "mg_constants.hpp"

#include "armature/morph_spec.hpp"
#include "armature/spec_sampling.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace dynamo::muse_glimmer {

struct MgTreePlan {
    uint32_t rows  = 0;  // R (1 + chain + teeth)
    uint32_t chain = 0;  // k
    std::array<int32_t, kMaxTreeRows>  token{};
    std::array<uint32_t, kMaxTreeRows> depth{};
    std::array<int32_t, kMaxTreeRows>  parent{};
    std::array<uint32_t, kMaxTreeRows> mask{};
    std::array<int32_t, kMaxDraftK + 1> tooth{};  // tooth row at depth d (index d), -1 if none
    uint32_t graft_begin = 0;  // first graft-branch row (rows [graft_begin, rows)); 0 = none
};

// Appends up to `branches.size()` multi-token branches rooted at the anchor (greedy trees only), each truncated to
// `max_depth` and to the row budget. A branch whose first token already is a child of the anchor is skipped, so the
// branches stay disjoint. Returns the number of rows appended.
uint32_t mg_append_grafts(MgTreePlan* p, std::span<const armature::cache::MorphGraft> branches, uint32_t max_rows,
                          uint32_t max_depth, uint32_t vocab) noexcept;

// Build a flat32 plan: `chain` = #1 drafts (k <= 15), `alt` (nullable) = #2 candidate per depth (-1 = none; an alt
// equal to the chain token is skipped). Teeth are added by ascending depth while rows < max_rows (<= 31).
// Returns InvalidArgument on k == 0 / k > 15 / max_rows outside [k + 1, 31].
Status mg_build_flat32(int32_t anchor, const int32_t* chain, uint32_t k, const int32_t* alt, uint32_t max_rows,
                       MgTreePlan* out);
// Structural validity: masks = ancestors + self, parents precede children, depths consistent, teeth are leaves.
bool mg_plan_valid(const MgTreePlan& p) noexcept;

struct MgAcceptResult {
    uint32_t m = 1;                                 // committed rows (accepted drafts + 1)
    std::array<uint32_t, kMaxDraftK + 1> path{};   // tree rows of the accepted path (path[0] = 0)
    std::array<int32_t, kMaxDraftK + 1>  emit{};   // m emitted tokens (accepted drafts then the bonus)
    bool tooth = false;                             // path ends with a tooth (needs the KV fix-up)
};

// Greedy acceptance from the target argmax of every tree row (`target[r]`, r < rows).
MgAcceptResult mg_accept_greedy(const MgTreePlan& p, const int32_t* target) noexcept;

// ---- 0-bit tree early rejection ----------------------------------------------------------------------------------
// Greedy acceptance reaches row c only if the target argmax of parent(c) is token(c). If some seed column already
// beats token(c) on the parent row (higher logit, or equal logit and lower id), that argmax is not token(c): row c and
// its whole subtree are unreachable and need no lm_head. `seed_logits[r * stride + j]` is the logit of `seeds[j]` on
// row r, computed with the SAME arithmetic as the full head (softcapped). margin > 0 rejects only on
// seed > token(c) + margin. A row whose own token is not among the seeds, or any NaN comparison, rejects nothing.
// Writes the surviving rows ascending into `active` (row 0 always survives) and returns their count.
uint32_t mg_early_reject(const MgTreePlan& p, const float* seed_logits, uint32_t stride, const int32_t* seeds,
                         uint32_t n_seeds, float margin, std::array<uint32_t, kMaxTreeRows>& active) noexcept;

// ---- sampling ---------------------------------------------------------------------------------------------------
// Philox4x32-10 counter RNG (exact T > 0 reproducibility); uniform in [0, 1) with 53 random bits.
double mg_philox_uniform(uint64_t seed, uint64_t stream, uint64_t counter) noexcept;

// Distribution of one row: softcapped logits (+ logit_bias) / temperature, top-k -> top-p -> min-p. Scratch is
// sized to the vocabulary once (no per-step allocation after the first call).
struct MgSampler {
    std::vector<int32_t> ids;   // kept ids
    std::vector<double>  prob;  // normalised probabilities of `ids`
    std::vector<float>   work;  // biased logits
    uint32_t             n = 0;

    void   build(const float* logits, uint32_t vocab, const SamplingParams& sp);
    int32_t sample(double u) const noexcept;                       // inverse CDF over ids order
    double  prob_of(int32_t tok) const noexcept;                   // 0 if filtered out
    int32_t sample_excluding(int32_t tok, double u) const noexcept;  // residual of a point-mass draft at `tok`
    armature::cache::SparseDist to_sparse_dist() const;              // ascending-id SparseDist for tree verification
};

// Exact Mode B (T > 0) multi-branch tree verification over a flat32 plan (`#1` chain + `#2` comb teeth) using
// `armature::cache::spec_verify_tree_sampled` with deterministic point-mass proposals (empty `draft_dists`).
// `row_dists` holds `p.rows` target distributions (`row_dists[r]` = target distribution at tree row `r`).
// `draws` holds at least `p.rows` uniforms in [0, 1): `draws[r - 1]` decides draft row `r` (1 <= r < p.rows),
// and `draws[p.rows - 1]` samples the bonus token.
Status mg_accept_sampled_tree(const MgTreePlan& p,
                              std::span<const armature::cache::SparseDist> row_dists,
                              std::span<const double> draws,
                              MgAcceptResult* out);

// Lowest-id argmax (NaN never wins) of `n` logits with optional additive bias.
int32_t mg_argmax_biased(const float* logits, uint32_t n, const std::vector<std::pair<int32_t, float>>& bias) noexcept;

// Round 3 (D2b): dynamic per-slot row budgets for `spec_batch` (2..4 slots, total rows <= kMaxStepRows = 32).
// Runs zero-alloc `armature::cache::plan_batched_draft_depths_into` over the slots' candidate conditional
// probabilities, then distributes remaining slack rows within `max_total_rows` to high-expected-acceptance slots
// for #2 comb teeth and MorphSpec multi-grafts (high-acceptance slots reach 16..24 rows, low-acceptance stay 1..4).
struct MgSpecBatchBudget {
    std::array<uint32_t, kMaxSpecBatch> depths{};    // planned #1 chain depth per slot (<= avail[b])
    std::array<uint32_t, kMaxSpecBatch> row_caps{};  // tree row budget per slot (>= 1 + depths[b], sum <= max_total_rows)
    uint32_t                            total_rows = 0;
};

inline MgSpecBatchBudget mg_allocate_spec_batch_budgets(
    std::span<const armature::cache::DraftSlotInput> inputs,
    const armature::cache::VerifyLatencyCurve& curve,
    const armature::cache::DraftLatencyEma& draft_ema,
    armature::cache::DraftPlannerScratch* scratch,
    armature::cache::BatchedDraftPlan* plan,
    uint32_t max_total_rows = kMaxStepRows,
    bool price_neural_draft = false) noexcept {
    MgSpecBatchBudget out{};
    const uint32_t B = static_cast<uint32_t>(std::min<size_t>(inputs.size(), kMaxSpecBatch));
    if (B == 0u) return out;
    const uint32_t budget = std::max<uint32_t>(B, std::min<uint32_t>(max_total_rows, kMaxStepRows));
    for (uint32_t b = 0; b < B; ++b) out.row_caps[b] = 1u;
    out.total_rows = B;
    if (scratch == nullptr || plan == nullptr) return out;

    armature::cache::DraftPlannerConfig pc{};
    if (price_neural_draft) {
        pc.neural_draft_ms           = draft_ema.base_ms();
        pc.neural_draft_ms_per_depth = draft_ema.per_depth_ms();
        draft_ema.apply(pc);
    }
    pc.max_total_rows     = budget;
    pc.max_per_slot_depth = kMaxDraftK;
    armature::cache::plan_batched_draft_depths_into(inputs.first(B), curve, pc, scratch, plan);

    std::array<double, kMaxSpecBatch> exp_acc{};
    uint32_t used = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t d     = (b < plan->slots.size()) ? plan->slots[b].depth : 0u;
        const uint32_t cap_b = std::min<uint32_t>(kMaxDraftK, kMaxTreeRows - 1u);
        out.depths[b]        = std::min(d, cap_b);
        out.row_caps[b]      = 1u + out.depths[b];
        exp_acc[b]           = (b < plan->slots.size()) ? plan->slots[b].expected_accepted : 0.0;
        used                += out.row_caps[b];
    }
    // Distribute remaining row budget within `budget` to active slots in descending order of expected acceptance
    // so strong slots get room for #2 comb teeth + MorphSpec multi-grafts while weak slots stay at 1..4 rows.
    uint32_t slack = (budget > used) ? (budget - used) : 0u;
    std::array<uint32_t, kMaxSpecBatch> order{};
    for (uint32_t b = 0; b < B; ++b) order[b] = b;
    for (uint32_t i = 0; i < B; ++i) {
        for (uint32_t j = i + 1u; j < B; ++j) {
            if (exp_acc[order[j]] > exp_acc[order[i]] ||
                (exp_acc[order[j]] == exp_acc[order[i]] && out.depths[order[j]] > out.depths[order[i]])) {
                std::swap(order[i], order[j]);
            }
        }
    }
    for (uint32_t idx = 0; idx < B && slack > 0u; ++idx) {
        const uint32_t b = order[idx];
        if (out.depths[b] == 0u) continue;
        const uint32_t tree_max = std::min<uint32_t>(kMaxTreeRows, 1u + 2u * out.depths[b] + 8u);
        if (tree_max <= out.row_caps[b]) continue;
        const uint32_t add = std::min<uint32_t>(slack, tree_max - out.row_caps[b]);
        out.row_caps[b]   += add;
        used              += add;
        slack             -= add;
    }
    out.total_rows = used;
    return out;
}

} // namespace dynamo::muse_glimmer

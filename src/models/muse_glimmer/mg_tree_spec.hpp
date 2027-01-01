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

} // namespace dynamo::muse_glimmer

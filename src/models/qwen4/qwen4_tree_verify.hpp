// src/models/qwen4/qwen4_tree_verify.hpp — Phase D (spec §4.4): R <= 16 DFS-preorder tree verify POD,
// greedy 0-bit target parity verification, and unbiased multi-branch Mode B recursive rejection sampling (RRS).

#pragma once

#include "dynamo/types.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_spec_cascade.hpp"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace dynamo::qwen4 {

// POD tree plan for R <= kMaxTreeRows (16) verify passes. Nodes MUST be in DFS preorder (node 0 = anchor root).
struct TreePlan {
    int32_t  token_ids[kMaxTreeRows]     = {};
    int8_t   parent[kMaxTreeRows]        = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    uint32_t depth[kMaxTreeRows]         = {};
    uint32_t ancestor_mask[kMaxTreeRows] = {}; // bit j set iff j is an ancestor of i (including i itself)
    float    node_probs[kMaxTreeRows]    = {}; // drafter conditional/marginal diagnostic score (optional)
    uint32_t child_count[kMaxTreeRows]   = {};
    uint8_t  children[kMaxTreeRows][kMaxTreeRows] = {};
    uint32_t R                           = 1u; // active nodes (1..kMaxTreeRows)
    uint32_t trunk_leaf                  = 0u; // pre-selected trunk leaf whose GDN state writes directly to [1-c]
    uint8_t  is_tree                     = 0u; // 0 for linear chain, 1 when any node has child_count > 1
    uint8_t  pad_[3]                     = {};
};

static_assert(std::is_trivially_copyable_v<TreePlan>, "TreePlan must remain a trivially copyable POD");

// Validates DFS-preorder indexing, acyclic parent bounds, depth <= 15, branch points <= kMaxTreeBranchPoints (7, the
// structural maximum at R <= 16), ancestor_mask/child_count/children consistency, and trunk_leaf < R. Distinct sibling
// tokens are a drafter contract checked by tree_verify_mode_b_rrs (greedy takes the lowest matching child index).
Status validate_tree_plan(const TreePlan& plan);

// Builds a linear chain plan 0 -> 1 -> ... -> (R - 1) (`is_tree = 0`, `trunk_leaf = R - 1`).
Status build_tree_plan_linear(const int32_t* tokens, uint32_t R, TreePlan* out);

// Builds and validates a branched DFS-preorder tree plan from tokens[0..R) and parents[0..R) (parents[0] == -1).
// Automatically selects `trunk_leaf` (deepest leaf on the primary trunk, breaking ties by lowest node index).
Status build_tree_plan_branched(const int32_t* tokens, const int8_t* parents, uint32_t R, TreePlan* out);

// P6Q (dynamic Tree-MTP): builds a validated DFS-preorder plan from a tree given in ANY topological order, e.g. the
// level (breadth-first) order in which a level-batched drafter grows it: parents_lo[0] == -1, 0 <= parents_lo[i] < i.
// The children of every node are visited in ascending input index (= the drafter's preference order), so the
// first-child chain from the root lands on plan indices 0..L (contiguous: a zero-gather commit when it is accepted, and
// `trunk_leaf` = its tip whenever it is the deepest path). `cond_probs` (nullable) -> plan.node_probs (drafter
// conditional probability of each node given its parent; root ignored). `plan_index` (nullable, [R]) receives the
// input index -> plan index permutation.
Status build_tree_plan_from_level_order(const int32_t* tokens, const int8_t* parents_lo, const float* cond_probs,
                                        uint32_t R, TreePlan* out, uint8_t* plan_index = nullptr);

// Level (breadth-first) listing of a valid plan: order[level_start[d] .. level_start[d + 1]) are the plan indices at
// depth d in ascending index order. Returns the number of levels (max depth + 1), 0 for an invalid plan.
uint32_t tree_plan_level_order(const TreePlan& plan, uint8_t order[kMaxTreeRows],
                               uint32_t level_start[kMaxTreeRows + 1]);

// Root-to-u path (both inclusive) as plan indices; returns its length depth(u) + 1 (0 when u >= plan.R).
uint32_t tree_plan_path(const TreePlan& plan, uint32_t u, uint8_t path[kMaxTreeRows]);

// Expected accepted DRAFT tokens of a plan under its node_probs (conditional acceptance estimates, siblings disjoint):
// sum over non-root nodes of the product of node_probs along the root path.
double tree_plan_expected_accepted(const TreePlan& plan);

struct TreeVerifyOutcome {
    uint32_t accepted_nodes[kMaxTreeRows]  = {}; // root-to-accepted-tip node indices (accepted_nodes[0] == 0)
    int32_t  emitted_tokens[kMaxTreeRows]  = {}; // accepted draft tokens + 1 final correction/bonus token
    uint32_t chain_len                     = 0u; // accepted_nodes count (1..R); accepted drafts = chain_len - 1
    uint32_t emitted_count                 = 0u; // equals chain_len (1..R)
    bool     used_trunk_fast_flip          = false; // true iff accepted tip == plan.trunk_leaf (zero GDN replay)
};

// Greedy T = 0 verification (§4.4.4): walks from anchor 0 matching target_argmax[u] against u's children in
// order; ties across identical sibling tokens impossible in valid drafts (distinct tokens), lowest child idx first.
// Guarantees identical emitted tokens to sequential R = 1 target decoding when target_argmax comes from rows-exact G0.
Status tree_verify_greedy(const TreePlan& plan, const int32_t* target_argmax, uint32_t V, TreeVerifyOutcome* out);

// Philox4x32-10 uniform in [0, 1) keyed by `seed` with counter = (abs_pos, node_id, purpose, child_idx).
double tree_mode_b_uniform(uint64_t seed, uint32_t abs_pos, uint32_t node_id, ModeBPurpose purpose,
                           uint32_t child_idx = 0u) noexcept;

// Multi-branch unbiased Mode B recursive rejection sampling (RRS, §4.4.4).
// `p_rows`: [plan.R, V] target distributions (row u is p_{pos0 + depth(u) + 1} given anc(u)).
// `q_nodes`: array of `plan.R` draft distributions; for every branching node u with children c_0..c_{m-1},
//   the children MUST be distinct tokens within q_nodes[u]'s positive support (drawn without replacement).
//   Draft-only leaf nodes never need their q_nodes evaluated, though all pointers passed for internal nodes must validate.
// `scratch`: reusable buffer grown up to 2 * V floats (no allocation once sized).
Status tree_verify_mode_b_rrs(const TreePlan& plan, const float* p_rows, uint32_t V, const DraftQ* q_nodes,
                              uint64_t seed, uint32_t pos0, std::vector<float>* scratch, TreeVerifyOutcome* out);

} // namespace dynamo::qwen4

// src/models/qwen4/qwen4_mtp_tree.hpp — P6Q multi-branch, dynamic confidence-pruned Tree-MTP planner.
//
// One MTP draft pass per tree LEVEL: every node evaluated at depth d (the level's "rows") runs in ONE batched
// encode_mtp(n = level width) forward, and the fused head `qw4_head_q1_rr_topk_p6q` returns each row's top-B (B <= 4)
// exact Q4 logits plus a full-vocabulary probability estimate (MtpTopkRow). From those the planner grows a
// confidence-pruned tree (R <= 16 nodes incl. the root t0, depth <= 8, <= kMaxTreeBranchPoints (3) branch points,
// branching only at depth < max_branch_depth (4 levels)) and emits a validated DFS-preorder `TreePlan` for
// p6_verify_tree16_step plus the commit plan of whichever path the verifier accepts.
//
// Policy (draft-side only: the exact target verifies every node, T = 0 spec off == on; Mode B stays exact):
//   * Trunk first: the top-1 (T = 0) / first-sampled (T > 0) child chain from the root is ALWAYS extended to
//     max_depth (default 7 = the linear K = 7 chain, same number of MTP passes), so the tree's node set contains the
//     linear chain's and expected_accepted(tree) >= expected_accepted(chain) by construction.
//   * Branching: a node whose top-1 probability p1 < thresh2 (0.72) may take 2 children, p1 < thresh3 (0.45) 3
//     children (capped by DYNAMO_P6Q_MTP_TREE_WIDTH, B and the remaining budget). The leftover node budget
//     (max_nodes - trunk) is spent best-first on the candidate with the largest path probability, i.e. the largest
//     marginal gain in expected accepted tokens (sum over nodes of the root-path probability product).
//   * Mode B (T > 0): children of u are drawn WITHOUT replacement from q_u = softmax(top-B logits / T) (Philox,
//     key seed ^ kMtpTreeSeedSalt) and q_u is retained as a Sparse DraftQ, so tree_verify_mode_b_rrs is exact. The
//     number of children of u is fixed BEFORE u's children are drawn (it depends only on q_u's sorted values and on
//     other nodes), which keeps the recursive rejection sampling unbiased.
//
// Level-batched MTP contract (graph integration): level d evaluates `rows` nodes that all sit at position
// pos0 + d (siblings / cousins SHARE a position). They must NOT be batched as a causal chain: row r attends to the
// committed MTP KV plus ONLY the draft MTP KV slots in attn_mask[r] (its ancestors at levels < d, and itself), and
// takes its input hidden from row src_row[r] of level d - 1 (level 0: the target's hidden of t0 / mtp_last_x).
// Draft MTP KV slot of (level l, row r) = l * kMtpTreeMaxLevelRows + r (8 x 4 = 32 slots -> one uint32 mask).
//
// Rollback: DYNAMO_NO_P6Q_MTP_TREE=1 -> exact linear chain (width 1, R = chain_k + 1 <= 8, is_tree = 0), which the
// graph routes to the unchanged R <= 8 p6_verify_step. Tuning: DYNAMO_P6Q_MTP_TREE_WIDTH (max children per node,
// 1..3; 1 == linear chain), DYNAMO_P6Q_MTP_TREE_DEPTH (1..8), DYNAMO_P6Q_MTP_TREE_NODES (2..16),
// DYNAMO_P6Q_MTP_TREE_ROWS (max batched rows per level, 1..4), DYNAMO_P6Q_MTP_TREE_T2 / _T3 (thresholds).

#pragma once

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_spec_cascade.hpp"
#include "qwen4_tree_verify.hpp"

#include <cstdint>
#include <string>
#include <type_traits>

namespace dynamo::qwen4 {

inline constexpr uint32_t kMtpTreeMaxB         = 4u;   // top-B per MTP row (qw4_head_q1_rr_topk_p6q)
inline constexpr uint32_t kMtpTreeMaxDepth     = 8u;   // draft levels (tree depth of the deepest node)
inline constexpr uint32_t kMtpTreeMaxLevelRows = 4u;   // rows of one batched MTP pass
inline constexpr uint32_t kMtpTreeMaxWidth     = 3u;   // children per node
inline constexpr uint64_t kMtpTreeSeedSalt     = 0x6A09E667F3BCC909ULL; // Mode B child draws (independent of verify)
static_assert(kMtpTreeMaxDepth * kMtpTreeMaxLevelRows <= 32u, "draft MTP KV slots fit one uint32 attention mask");
static_assert(kMtpTreeMaxDepth < kMaxTreeRows, "tree depth fits the R <= 16 plan");

// Host mirror of the GPU Qw4HeadTopkOut (qw4_head_q1_rr_topk_p6q_stage2): 64 bytes per MTP row.
struct MtpTopkRow {
    uint32_t ids[kMtpTreeMaxB]    = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float    logits[kMtpTreeMaxB] = {};
    float    probs[kMtpTreeMaxB]  = {};  // full-vocabulary softmax estimate (T = 1)
    float    lse                  = 0.0f;
    float    margin               = 0.0f;
    float    cum_mass             = 0.0f;
    float    tail_mass            = 0.0f;
};
static_assert(sizeof(MtpTopkRow) == 64 && std::is_trivially_copyable_v<MtpTopkRow>, "MtpTopkRow == Qw4HeadTopkOut");

struct MtpTreeConfig {
    bool     enabled          = true;   // !DYNAMO_NO_P6Q_MTP_TREE
    uint32_t max_nodes        = kMaxTreeRows;  // R incl. the root
    uint32_t max_depth        = 7u;     // trunk length (== linear K = 7 chain: same MTP pass count)
    uint32_t width            = 3u;     // max children per node (DYNAMO_P6Q_MTP_TREE_WIDTH)
    uint32_t max_level_rows   = kMtpTreeMaxLevelRows;  // batched encode_mtp rows per level
    uint32_t max_branch_points = kMaxTreeBranchPoints; // validate_tree_plan cap (3)
    uint32_t max_branch_depth = 4u;     // branching only at nodes of depth < 4 ("up to 4 branching levels")
    float    thresh2          = 0.72f;  // p1 < thresh2 -> up to 2 children
    float    thresh3          = 0.45f;  // p1 < thresh3 -> up to 3 children
    float    min_child_prob   = 0.02f;  // sibling candidates below this conditional probability are dropped
    float    min_path_prob    = 0.01f;  // non-trunk nodes below this root-path probability are dropped
    uint32_t chain_k          = 7u;     // rollback linear chain length (<= kMaxTokensPerStep - 1)

    // Reads DYNAMO_NO_P6Q_MTP_TREE / DYNAMO_P6Q_MTP_TREE_{WIDTH,DEPTH,NODES,ROWS,T2,T3} once and clamps.
    static MtpTreeConfig from_env();
    // Clamps every field to its legal range (idempotent).
    void clamp() noexcept;
    // Effective shape after the rollback flag: disabled -> width 1, depth chain_k, nodes chain_k + 1, rows 1.
    MtpTreeConfig effective() const noexcept;
};

// One batched MTP draft pass (all evaluated nodes at one depth).
struct MtpTreeLevel {
    uint32_t depth = 0;                               // tree depth d of the evaluated nodes
    uint32_t pos   = 0;                               // absolute position of their tokens (pos0 + d, shared)
    uint32_t rows  = 0;                               // n of encode_mtp (1..kMtpTreeMaxLevelRows)
    uint8_t  node[kMtpTreeMaxLevelRows]     = {};     // builder (level-order) node ids
    int32_t  token[kMtpTreeMaxLevelRows]    = {};     // MTP input token of each row (the node's own token)
    int8_t   src_row[kMtpTreeMaxLevelRows]  = {-1, -1, -1, -1}; // hidden source row in level d - 1 (-1 at d = 0)
    uint32_t attn_mask[kMtpTreeMaxLevelRows] = {};    // draft MTP KV slots visible to the row (ancestors + self)
};

struct MtpTreeSchedule {
    MtpTreeLevel levels[kMtpTreeMaxDepth] = {};
    uint32_t     n_levels   = 0;   // MTP passes run (== trunk length unless the budget truncates it)
    uint32_t     total_rows = 0;   // sum of level rows
};

// Commit plan for the accepted path (target KV / GDN tape / MTP draft-slot bookkeeping).
struct MtpTreeCommit {
    uint8_t  chain[kMaxTreeRows]    = {};  // accepted plan nodes, root first (TreeVerifyOutcome::accepted_nodes)
    int8_t   mtp_slot[kMaxTreeRows] = {};  // draft MTP KV slot of chain[i] (-1: leaf, never evaluated)
    int32_t  emitted[kMaxTreeRows]  = {};  // accepted drafts + the final correction / bonus token
    uint32_t chain_len     = 0;            // accepted nodes incl. the root (accepted drafts = chain_len - 1)
    uint32_t emitted_count = 0;
    uint32_t kv_moves      = 0;            // rows with chain[i] != i (gather copies; 0 == in place)
    bool     contiguous    = true;         // kv_moves == 0: KV rows already in place (no gather pass)
    bool     trunk_fast_flip = false;      // accepted tip == plan.trunk_leaf: GDN state already final, no replay
};

struct MtpTreeResult {
    TreePlan        plan{};                        // validated DFS preorder (node_probs = conditional estimates)
    // Mode B: Sparse q of every internal plan node (the SAME FP32 probabilities its children were drawn from),
    // pointing into q_ids / q_probs below. Greedy: PointMass placeholders (tree_verify_greedy ignores q).
    // The pointers refer to THIS object: call rebind_q_nodes() after copying a result.
    DraftQ          q_nodes[kMaxTreeRows]{};
    int32_t         q_ids[kMaxTreeRows][kMtpTreeMaxB]   = {};
    float           q_probs[kMaxTreeRows][kMtpTreeMaxB] = {};
    uint32_t        q_n[kMaxTreeRows] = {};
    MtpTreeSchedule sched{};
    uint8_t         plan_of_node[kMaxTreeRows] = {}; // builder node id -> plan index
    uint8_t         node_of_plan[kMaxTreeRows] = {}; // plan index -> builder node id
    int8_t          mtp_slot[kMaxTreeRows] = {};     // plan index -> draft MTP KV slot (-1: never evaluated)
    double          expected_accepted       = 0.0; // sum of root-path probabilities (non-root nodes)
    double          expected_accepted_chain = 0.0; // same over the trunk only (the linear chain)
    uint32_t        trunk_len     = 0;             // trunk drafts (first-child chain length below the root)
    uint32_t        branch_points = 0;
    bool            greedy = true;

    void rebind_q_nodes() noexcept;
};

// Online, allocation-free level-by-level tree builder (one instance per sequence; reuse across steps).
class Qwen4MtpTree {
public:
    explicit Qwen4MtpTree(const MtpTreeConfig& cfg = MtpTreeConfig::from_env()) noexcept;

    const MtpTreeConfig& config() const noexcept { return cfg_; }

    // Starts a tree rooted at the anchor token t0 sitting at absolute position pos0. `budget_nodes` caps R (e.g. by
    // the room left in max_model_len; >= 1). temperature <= 0: greedy (top-k children); > 0: Mode B draws.
    Status begin(int32_t t0, uint32_t pos0, uint32_t budget_nodes, float temperature = 0.0f, uint64_t seed = 0u);

    // The batched pass to run next, or nullptr when the tree is complete.
    const MtpTreeLevel* next_level() const noexcept;

    // Absorbs the top-B rows of the pass returned by next_level() (rows[i] belongs to level.node[i]).
    Status add_level(const MtpTopkRow* rows, uint32_t n);

    bool done() const noexcept { return done_; }

    // Converts the grown tree into a validated DFS-preorder plan + Mode B q + schedule. Valid at any point after
    // begin() (a partially grown tree finalizes to what it has).
    Status finalize(MtpTreeResult* out) const;

    // Commit plan of a verify outcome for a plan produced by finalize().
    static Status make_commit(const MtpTreeResult& res, const TreeVerifyOutcome& tvo, MtpTreeCommit* out);

private:
    struct Node {
        int32_t  token = 0;
        int8_t   parent = -1;
        uint8_t  depth = 0;
        uint8_t  nchild = 0;
        uint8_t  child[kMtpTreeMaxWidth] = {};
        int8_t   slot = -1;        // draft MTP KV slot when evaluated
        bool     trunk = false;
        float    cond = 1.0f;      // conditional acceptance estimate given the parent
        double   path = 1.0;       // root-path product of cond
        // Mode B sparse q of this node's children (set when the node is evaluated).
        int32_t  q_ids[kMtpTreeMaxB] = {};
        float    q_probs[kMtpTreeMaxB] = {};
        uint32_t q_n = 0;
    };

    MtpTreeConfig eff_{};
    MtpTreeConfig cfg_{};
    Node          nodes_[kMaxTreeRows]{};
    uint32_t      n_nodes_ = 0;
    uint32_t      max_nodes_ = 0, max_depth_ = 0, branch_points_ = 0;
    uint32_t      pos0_ = 0;
    float         temperature_ = 0.0f;
    uint64_t      seed_ = 0;
    MtpTreeLevel  cur_{};
    MtpTreeSchedule sched_{};
    bool          done_ = true;
};

// ---------------------------------------------------------------------------------------------------------
// GPU helper for the fused top-B head (no qwen4_kernels edits): pipeline names + a 3-stage encode
//   qw4_head_q1_prep_x (per row) | barrier | qw4_head_q1_rr_topk_p6q (rows share one weight pass) | barrier
//   | qw4_head_q1_rr_topk_p6q_stage2.
// The shipped P6O default geometry: 128-row blocks, top-4 reranked rows per block, ONE Q1 scale per row.
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMtpTopkBlockRows = 128u;
inline constexpr uint32_t mtp_topk_blocks(uint32_t vocab) { return (vocab + kMtpTopkBlockRows - 1u) / kMtpTopkBlockRows; }
// Scratch bytes for `rows` activation rows.
inline constexpr uint64_t mtp_topk_xq_bytes(uint32_t d, uint32_t rows) { return uint64_t(d / 64u) * 20u * 4u * rows; }
inline constexpr uint64_t mtp_topk_blk_bytes(uint32_t vocab, uint32_t B, uint32_t rows) {
    return uint64_t(mtp_topk_blocks(vocab)) * B * 4u * rows;
}
inline constexpr uint64_t mtp_topk_lse_bytes(uint32_t vocab, uint32_t rows) {
    return uint64_t(mtp_topk_blocks(vocab)) * 8u * rows;
}

// "qw4_head_q1_rr_topk_p6q_c{d/512}_b128_k4_s0_t{B}_r{nr}" (B in {2, 4}; nr in {1, 2}; B = 2 only for nr = 1).
std::string mtp_topk_stage1_name(uint32_t d, uint32_t B, uint32_t nr);
std::string mtp_topk_stage2_name(uint32_t B);

struct MtpTopkPipelines {
    MetalPipeline prep{}, stage2{};
    MetalPipeline stage1[2]{};      // nr = 1, 2 (B = 4); stage1[0] only for B = 2
    uint32_t      d = 0, B = 0;
    bool          ok = false;
    // Resolves the pipelines from the loaded qwen4.metallib (d in {512, 1024, 2048}, B in {2, 4}).
    Status init(MetalDevice& dev, uint32_t d_model, uint32_t topb);
};

struct MtpTopkArgs {
    BufferView x;                        // BF16 [rows, d] (16-byte aligned rows)
    BufferView q1, q1_row_scales;        // Q1-g64 codes [V, d / 8] + one F16 scale per row [V] (scale_row_p6o)
    BufferView q4, q4_scales;            // Q4-g64 [V, d / 2] + F16 [V, d / 64] (same basis)
    BufferView xq;                       // U32 scratch mtp_topk_xq_bytes(d, rows)
    BufferView blk_val, blk_id, blk_lse; // scratch mtp_topk_blk_bytes / mtp_topk_blk_bytes / mtp_topk_lse_bytes
    BufferView out;                      // MtpTopkRow [rows]
    uint32_t   vocab = 0, rows = 1;
    // Activation rows per weight pass: 0 = auto = 1 (rows on grid y; fastest, fleetq #18916), 2 = opt-in shared pass
    // (measured tie). Every nr is bitwise identical per row.
    uint32_t   nr = 0;
};

// Encodes the 3-stage top-B head for `rows` activation rows (no commit).
Status encode_mtp_topk(MetalCommandStream& s, const MtpTopkPipelines& p, const MtpTopkArgs& a);

} // namespace dynamo::qwen4

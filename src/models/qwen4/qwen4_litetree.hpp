// src/models/qwen4/qwen4_litetree.hpp — Phase T (SoloSpec LiteTree): learned one-pass tree scorer
// (`Qwen4LiteTreeScorer`, pure C++20 + NEON) and throughput-optimal best-first TreePlan builder
// (`qwen4_litetree_build_plan`) for NAX-Draft-16 top-16 candidate blocks.
//
// ============================================================================================================
// MATH CONTRACT (authoritative for this file; G0-tested against an FP64 scalar oracle)
// ------------------------------------------------------------------------------------------------------------
// Provenance: the weight inventory / shapes follow the SoloSpec `OnePassScorer` tensor list (`Wh, ln_h, Wm, mlp1,
// mlp2, Wu, ln_u, Wv, M, g, gh, w_tok, cross, log_a, T, eq, bn`). The NVlabs/SoloSpec sources were NOT reachable
// when this was written, so the forward pass below is a reconstruction from those shapes, NOT a verified port:
// re-check against `serving/sglang_qwen38_onepass/head.py` before training weights against it. In particular it is
// an INFERENCE that `Wh` / `Wm` read drafter hidden rows (hfinal) while `Wu` / `Wv` / `w_tok` read token embeddings.
//
// Inputs: root token `root`; D <= max_depth drafter rows; row d (0-based) proposes tree depth d + 1:
//   cand[d, k] (k < K, ids; < 0 = invalid), lp[d, k] (log-probs), none[d] (log residual mass),
//   hid[d] BF16 [d_embed] (drafter hidden row), embed BF16 [V, d_embed].
// rms_bf16(x)_i = rA(x_i * 1 / sqrt(mean(x^2) + rms_eps))  (no weight; rA = BF16 round-to-nearest-even)
// LN_w,b(y)    = (y - mean(y)) / sqrt(var(y) + ln_eps) * w + b                 (population variance)
// Per depth d:      x_d = rms_bf16(hid[d]);   hh_d = LN_h(Wh x_d) [r];   mm_d = Wm x_d [m_h];   a_d = exp(log_a[d])
// Per token t:      e_t = rms_bf16(embed[t]); uu_t = LN_u(Wu e_t) [r];   vv_t = Wv e_t [r];     sig_t = w_tok . e_t
//                   Mu_t = M uu_t [r]
// Floors: every lp / none value entering f, cr and z_none is lpf(x) = (x >= -30) ? x : -30 (NaN / -inf pads -> -30);
//   the a_d * lp[d, k] term of z_k uses the raw lp (invalid candidates are excluded instead).
// Parent slot s in [0, K]: parent token p(d, s) = cand[d-1, s] if (d > 0 && s < K) else root (slot K = root slot).
//   plp(d, s) = lp[d-1, s] if (d > 0 && s < K) else 0.     lp[-1, *] = 0, none[-1] = 0.
// MLP feature f(d, s) [in_feat = 2K + 1 + max_depth + slots + 1 + slots + m_h]:
//   [ lp[d, 0..K) | lp[d-1, 0..K) | none[d] | onehot_maxdepth(d) | onehot_slots(s) | plp(d, s)
//     | eqv(d, s) | mm_d ]   eqv_k = [cand[d, k] == p(d, s)] (k < K), eqv_K = [s == K]
//   o(d, s) = mlp2 SiLU(mlp1 f + b1) + b2   [K + 2]
// Cross scalar: cr_d = cross . [ lp[d, 0..K) | none[d] | lp[d-1, 0..K) | none[d-1] ]   (2 * slots)
// Logits, c = cand[d, k], p = p(d, s), isr = 1 / sqrt(r):
//   z_k   = a_d * lp[d, k] + T[d, s, k] + sig_c + isr * (<g . hh_d, uu_c> + <vv_p, Mu_c>) + eq[d] * [c == p]
//           + o_k + isr * <gh . hh_d, vv_p> + o_{K+1} * cr_d                  (z_k = -inf when c invalid / lp = -inf)
//   z_none = bn[d] + a_d * lpf(none[d]) + o_K
// Invalid parent (cand[d-1, s] < 0 or >= V): every z_k = -inf and the row is {-inf x K, 0}.
// scores[d, s, k] = z_k - logsumexp(z_0 .. z_{K-1}, z_none);   none_score[d, s] = z_none - logsumexp(...).
// ============================================================================================================
//
// Best-first (SoloSpec `best_first`, heapq semantics): root popped first (cum 0). Popping node u (tree depth du, slot
// su, pop order ou) pushes each valid child k of row du (du < D) with key (-(cum_u + scores[du, su, k]), ou, k);
// smallest key pops first (=> highest cumulative log-prob, then earliest parent, then lowest rank). A pop that would
// make a parent its (max_branch_points + 1)-th branching node is discarded. Pops stop at R_cap = min(max_R, 16) nodes
// (or fixed_R). Every pop-order prefix is parent-closed, so the throughput-optimal size
//   R* = argmax_{R in [min_R, R_cap]} (1 + sum_{u=1..R-1} exp(cum[u])) / (fixed_ms + ver_ms[R])   (ties -> smaller R)
// simply truncates the pop list, which `build_tree_plan_from_level_order` converts to a validated DFS-preorder plan.

#pragma once

#include "dynamo/types.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_spec_cascade.hpp"
#include "qwen4_tree_verify.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dynamo::qwen4 {

inline constexpr uint32_t kLiteTreeMaxK = 16;      // == QW4_ND16_TOPK
inline constexpr uint32_t kLiteTreeMaxDepth = 15;  // kMaxTreeRows - 1
inline constexpr float    kLiteTreeFixedMs = 2.0f; // default per-step fixed cost (draft + host) in the R* objective
inline constexpr float    kLiteTreeLpFloor = -30.0f;

struct LiteTreeConfig {
    uint32_t d_embed = 2048;
    uint32_t max_depth = 15;
    uint32_t K = 16;
    uint32_t r = 128;
    uint32_t m_h = 32;
    uint32_t mlp_hid = 256;
    float    rms_eps = 1e-6f;
    float    ln_eps = 1e-5f;

    uint32_t slots() const noexcept { return K + 1u; }
    uint32_t in_feat() const noexcept { return 2u * K + 1u + max_depth + slots() + 1u + slots() + m_h; }
    uint32_t out_dim() const noexcept { return K + 2u; }
};

// K in 1..16, max_depth in 1..15, d_embed / r / m_h / mlp_hid positive multiples of 4, finite positive eps.
Status validate_litetree_config(const LiteTreeConfig& c);

// FP32 host weights (row-major, PyTorch `[out, in]` layout for Linear weights).
struct LiteTreeWeights {
    std::vector<float> Wh, ln_h_w, ln_h_b, Wm, mlp1_w, mlp1_b, mlp2_w, mlp2_b, Wu, ln_u_w, ln_u_b, Wv, M, g, gh,
        w_tok, cross, log_a, T, eq, bn;
};

inline constexpr uint32_t kLiteTreeNumTensors = 21;

// Tensor `i` (0 <= i < kLiteTreeNumTensors): bundle name WITHOUT the "litetree." prefix (e.g. "Wh.weight"), its
// shape (ndim <= 3) and the weights member it fills.
struct LiteTreeTensorInfo {
    const char* name = nullptr;
    uint32_t    ndim = 0;
    uint64_t    shape[3] = {0, 0, 0};
    uint64_t    elems() const noexcept {
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};
LiteTreeTensorInfo litetree_tensor_info(const LiteTreeConfig& c, uint32_t i);
std::vector<float>* litetree_tensor_slot(LiteTreeWeights& w, uint32_t i);
const std::vector<float>* litetree_tensor_slot(const LiteTreeWeights& w, uint32_t i);

// Per-call inputs (all host pointers; `embed` / `hidden` may live in shared UM Metal buffers).
struct LiteTreeInputs {
    int32_t         root_tok = 0;
    uint32_t        depth = 0;            // D rows (0..max_depth); D == 0 => root-only plan
    const int32_t*  cand_ids = nullptr;   // [D, cand_stride] (first K used)
    const float*    cand_lp = nullptr;    // [D, cand_stride]
    uint32_t        cand_stride = kLiteTreeMaxK;
    const float*    none_lp = nullptr;    // [D]
    const uint16_t* hidden = nullptr;     // BF16 [D, hidden_stride] (first d_embed used)
    uint32_t        hidden_stride = 0;    // 0 => d_embed
    const uint16_t* embed = nullptr;      // BF16 [vocab, d_embed]
    uint32_t        vocab = 0;
    // P6V Wave 3: FITQ `int8row` embed table, used iff embed == nullptr and both are non-null. Row t is read as the
    // FitqKernels::gather row (dyn_fitq_int8row_elem): e[t, j] = rA((u8[t * d_embed + j] - 128) * f16(scale[t])) with
    // exact fp16 -> fp32, an exact FP32 product and BF16 RNE (NaN -> (bits >> 16) | 0x40) => bit-identical scores /
    // plans to `embed` = the gather-materialised BF16 table.
    const uint8_t*  embed_u8 = nullptr;         // u8 [vocab, d_embed]
    const uint16_t* embed_scale_f16 = nullptr;  // fp16 [vocab]
};

struct LiteTreePlanPolicy {
    uint32_t min_R = 1u;
    uint32_t max_R = kMaxTreeRows;
    uint32_t fixed_R = 0u;                    // > 0: honour exactly min(fixed_R, nodes popped)
    uint32_t max_branch_points = kMaxTreeBranchPoints;
    float    fixed_ms = kLiteTreeFixedMs;
    float    ver_ms[kMaxTreeRows + 1] = {};   // verify-pass ms for R = 1..16 (index R); all 0 => R* = R_cap
};

struct LiteTreePlanResult {
    TreePlan plan{};
    uint32_t R = 1u;                          // == plan.R
    uint32_t popped = 1u;                     // best-first nodes popped (>= R)
    double   expected_len = 1.0;              // 1 + sum_{u<R, u>0} exp(cum_lp[u])
    double   objective = 0.0;                 // expected_len / (fixed_ms + ver_ms[R])
    // Pop (level / topological) order, [popped] entries; index 0 = root.
    int32_t  tokens_lo[kMaxTreeRows] = {};
    int8_t   parents_lo[kMaxTreeRows] = {};
    uint8_t  depth_lo[kMaxTreeRows] = {};     // tree depth (root 0)
    uint8_t  slot_lo[kMaxTreeRows] = {};      // parent slot this node occupies for ITS children (rank, root = K)
    double   cum_lp[kMaxTreeRows] = {};
    float    cond_lp[kMaxTreeRows] = {};      // scores of node given parent (root 0)
    uint8_t  plan_index[kMaxTreeRows] = {};   // pop index -> plan (DFS preorder) index, first R entries
};

// Returns children log-probs [K] for (row d, parent slot s), or nullptr on failure.
using LiteTreeRowFn = const float* (*)(void* ctx, uint32_t d, uint32_t s);

// Core planner over a lazily evaluated score source (only rows of popped parents are requested).
Status qwen4_litetree_build_plan(int32_t root_tok, const int32_t* cand_ids, uint32_t cand_stride, uint32_t depth,
                                 uint32_t K, LiteTreeRowFn row_fn, void* ctx, const LiteTreePlanPolicy& policy,
                                 LiteTreePlanResult* out);

// Dense overload: scores [depth, K + 1, K].
Status qwen4_litetree_build_plan(int32_t root_tok, const int32_t* cand_ids, uint32_t cand_stride, uint32_t depth,
                                 uint32_t K, const float* scores, const LiteTreePlanPolicy& policy,
                                 LiteTreePlanResult* out);

// T > 0 helper: storage for per-plan-node sparse draft distributions.
struct LiteTreeDraftQStore {
    int32_t ids[kMaxTreeRows][kLiteTreeMaxK] = {};
    float   probs[kMaxTreeRows][kLiteTreeMaxK] = {};
};

// Fills q_nodes[plan index] for every plan node with a candidate row (depth < D): Sparse over the row's valid
// candidates with probs = exp(scores[depth, slot, k]) renormalised over the valid children (the `none` outcome
// excluded). Nodes without a candidate row get PointMass. CAVEAT: `tree_verify_mode_b_rrs` is unbiased only when the
// children were DRAWN without replacement from q; best-first SELECTS children deterministically, so Mode B over these
// q is NOT the exact zero-bias SoloSpec/Mode B sampler (T = 0 greedy verification is unaffected).
Status qwen4_litetree_fill_draft_q(const LiteTreePlanResult& res, const int32_t* cand_ids, uint32_t cand_stride,
                                   uint32_t depth, uint32_t K, LiteTreeRowFn row_fn, void* ctx,
                                   LiteTreeDraftQStore* store, DraftQ q_nodes[kMaxTreeRows]);

class Qwen4LiteTreeScorer final {
public:
    ~Qwen4LiteTreeScorer();
    Qwen4LiteTreeScorer(const Qwen4LiteTreeScorer&) = delete;
    Qwen4LiteTreeScorer& operator=(const Qwen4LiteTreeScorer&) = delete;

    // Validates config + every weight size. `cache_entries` (0 or a power of two) sizes the direct-mapped
    // per-token projection cache (uu / vv / sig / Mu depend only on the token id: hits are bit-identical to misses).
    static Status create(const LiteTreeConfig& cfg, LiteTreeWeights weights, std::unique_ptr<Qwen4LiteTreeScorer>* out,
                         uint32_t cache_entries = 8192u);

    const LiteTreeConfig& config() const noexcept { return cfg_; }
    const LiteTreeWeights& weights() const noexcept { return w_; }

    // Gathers the unique root + candidate embedding rows, projects them (cache misses only) and the hidden rows.
    // Inputs are borrowed until the next prepare(); score rows are evaluated lazily.
    Status prepare(const LiteTreeInputs& in);
    uint32_t depth() const noexcept { return D_; }

    // Log-probs row (d < depth, s <= K): [K] children then [1] none. Memoised per prepare(). nullptr on bad (d, s).
    const float* scores_row(uint32_t d, uint32_t s);
    // Dense [depth, K + 1, K] children scores (+ optional [depth, K + 1] none scores).
    Status score_all(float* scores, float* none_scores = nullptr);

    // prepare() + best-first plan (lazy rows).
    Status build_plan(const LiteTreePlanPolicy& policy, LiteTreePlanResult* out);
    Status fill_draft_q(const LiteTreePlanResult& res, LiteTreeDraftQStore* store, DraftQ q_nodes[kMaxTreeRows]);

    static const float* row_thunk(void* ctx, uint32_t d, uint32_t s);

    void     clear_cache() noexcept;
    uint64_t cache_hits() const noexcept { return hits_; }
    uint64_t cache_misses() const noexcept { return misses_; }

private:
    Qwen4LiteTreeScorer() = default;
    const float* token_entry(int32_t id) const noexcept;
    void         compute_row(uint32_t d, uint32_t s, float* out);

    LiteTreeConfig  cfg_{};
    LiteTreeWeights w_{};
    std::vector<float> Wdep_;    // [(r + m_h), d_embed] = [Wh; Wm]
    std::vector<float> Wtok_;    // [(2r + 1), d_embed] = [Wu; Wv; w_tok]
    std::vector<float> W1T_;     // mlp1 transposed [in_feat, mlp_hid]
    std::vector<float> a_;       // [max_depth] exp(log_a)
    uint32_t entry_floats_ = 0;  // per-token entry: uu [r] | vv [r] | Mu [r] | sig | pad -> multiple of 4

    // Direct-mapped token cache.
    uint32_t              cache_cap_ = 0;
    std::vector<float>    cache_;
    std::vector<int32_t>  cache_tag_;
    std::vector<uint32_t> cache_epoch_;
    uint32_t              epoch_ = 0;
    uint64_t              hits_ = 0, misses_ = 0;

    // Per-call state.
    LiteTreeInputs        in_{};
    uint32_t              D_ = 0;
    std::vector<int32_t>  uniq_;          // unique valid ids this call
    std::vector<const float*> uniq_ptr_;  // entry pointer per unique id
    std::vector<float>    overflow_;      // entries for ids whose cache slot collides within this call
    std::vector<float>    xbuf_;          // packed rms rows for GEMM
    std::vector<uint16_t> ebuf_;          // [d_embed] BF16 row dequantised from a FITQ int8row embed (cache misses)
    std::vector<float>    ybuf_;          // GEMM outputs
    std::vector<const float*> cand_ptr_;  // [D * K] entry per candidate (nullptr invalid)
    const float*          root_ptr_ = nullptr;
    std::vector<float>    hh_g_, hh_gh_;  // [D, r] g . hh_d, gh . hh_d
    std::vector<float>    base1_;         // [D, mlp_hid] per-depth MLP partial (b1 + depth-only features)
    std::vector<float>    child_base_;    // [D, K] a_d lp + sig_c + isr <g hh_d, uu_c>
    std::vector<float>    cross_;         // [D]
    std::vector<float>    rows_;          // [D, slots, K + 1] memo
    std::vector<uint8_t>  row_done_;      // [D, slots]
    std::vector<float>    hbuf_;          // [mlp_hid] scratch
};

} // namespace dynamo::qwen4

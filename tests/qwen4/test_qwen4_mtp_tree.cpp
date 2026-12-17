// tests/qwen4/test_qwen4_mtp_tree.cpp — P6Q multi-branch dynamic confidence-pruned Tree-MTP suite.
//
// CPU sections (always run):
//   a. level_order: build_tree_plan_from_level_order on random level-order trees -> validated DFS preorder, the
//      permutation preserves tokens / parents / probabilities, the first-child chain is plan 0..L, level / path
//      helpers and tree_plan_expected_accepted agree with a direct recomputation.
//   b. planner_props: randomized Qwen4MtpTree runs against a synthetic per-path MTP oracle: validate_tree_plan,
//      R <= 16, depth <= max_depth <= 8, <= kMaxTreeBranchPoints branch points, parent / depth monotonicity, level schedule
//      (rows <= 4, shared positions, src_row / attention masks = ancestors + self), trunk == linear K = 7 chain
//      (E_tree >= E_chain per trial), Monte Carlo accepted tokens == the planner's expectation, adaptive gain vs the
//      linear chain, all-confident -> exact linear chain, commit plans.
//   c. rollback_env: DYNAMO_NO_P6Q_MTP_TREE=1 -> linear R = 8 chain (is_tree = 0); DYNAMO_P6Q_MTP_TREE_WIDTH clamps.
//   d. greedy_parity: tree_verify_greedy on planner trees emits exactly the sequential R = 1 greedy tokens.
//   e. mode_b_chi2: T > 0 planner trees (Philox draws without replacement, retained sparse q) + tree_verify_mode_b_rrs:
//      the first emitted token and the token after an accepted draft follow the target p (chi^2, 2e5 trials); a
//      negative control proves the harness rejects a wrong p.
//   e2. litetree_props (P6T, kMaxTreeBranchPoints = 7): randomized trees with EXACTLY b = 4..7 branch points (R =
//      2b + 1 .. 16, distinct sibling tokens, any depth < 16): DFS-preorder plan invariants, builder round trip,
//      single-field corruptions rejected by validate_tree_plan; tree_verify_greedy == an independent token-path
//      sequential decode (non-first siblings accepted); tree_verify_mode_b_rrs determinism / root-path outcomes,
//      p == q (dyadic) => the full first-child chain + bonus, and chi^2 unbiasedness of the first three emitted tokens
//      with siblings redrawn from q WITHOUT replacement every trial (plus a wrong-p negative control).
// GPU sections (run by default; SKIP without a Metal 4 device / qwen4.metallib):
//   f. topk_kernel (D = 2048, V = 32768 + 77): qw4_head_q1_rr_topk_p6q slot 0 == the qw4_head_q1_rr_p6o pick (id +
//      value bits) on every vector; top-4 ids / order == the full Q4-g64 logits (qw4_head_q4_gemv) on planted heads;
//      returned logits == the full Q4 logits; probability sanity + estimate error; rows-batched passes (rows 2..4,
//      NR = 1 / 2) bitwise == per-row; B = 2 == the first two B = 4 slots; an all-NaN activation reproduces the p6o
//      pick with zero probabilities.
//   g. DYNAMO_QWEN4_P6Q_BENCH=1: in-process paired ABBA (cycle 0 dropped) at V = 248320, D = 2048:
//      p6o pick vs p6q top-4 / top-2 (1 row), and rows x p6o vs ONE p6q rows-batched pass (rows = 2..4).

#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_mtp_tree.hpp"
#include "models/qwen4/qwen4_spec_cascade.hpp"
#include "models/qwen4/qwen4_tree_verify.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

uint64_t mix64(uint64_t a, uint64_t b) {
    uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

// Scoped environment override (restored on destruction).
struct EnvGuard {
    std::string name;
    std::string old;
    bool had = false;
    EnvGuard(const char* n, const char* v) : name(n) {
        const char* o = std::getenv(n);
        had = o != nullptr;
        if (had) old = o;
        if (v != nullptr) {
            setenv(n, v, 1);
        } else {
            unsetenv(n);
        }
    }
    ~EnvGuard() {
        if (had) {
            setenv(name.c_str(), old.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

// ---------------------------------------------------------------------------------------------------------
// Synthetic per-path MTP oracle: the draft distribution of a node is a deterministic function of its root path.
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t kOracleV = 1000u;     // draft ids in [0, kOracleV); "other" target tokens use ids >= kOracleV

struct OracleDist {
    int32_t ids[4] = {};
    float   probs[4] = {};
};

struct Oracle {
    double conf_mix = 0.5;  // probability a node is confident (p1 >= 0.75)
    OracleDist dist(uint64_t key) const {
        std::mt19937_64 rng(key);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        OracleDist d{};
        const bool conf = u01(rng) < conf_mix;
        double p1 = conf ? 0.75 + 0.23 * u01(rng) : 0.20 + 0.50 * u01(rng);
        double rem = 1.0 - p1;
        double p[4] = {p1, 0, 0, 0};
        for (int k = 1; k < 4; ++k) {
            p[k] = std::min(p[k - 1], rem * (0.30 + 0.50 * u01(rng)));
            rem -= p[k];
        }
        for (int k = 0; k < 4; ++k) {
            int32_t id = 0;
            bool dup = true;
            while (dup) {
                id = static_cast<int32_t>(rng() % kOracleV);
                dup = false;
                for (int j = 0; j < k; ++j) dup = dup || d.ids[j] == id;
            }
            d.ids[k] = id;
            d.probs[k] = static_cast<float>(p[k]);
        }
        return d;
    }
    static MtpTopkRow row(const OracleDist& d) {
        MtpTopkRow r{};
        float cum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            r.ids[k] = static_cast<uint32_t>(d.ids[k]);
            r.logits[k] = std::log(std::max(d.probs[k], 1e-30f)) + 7.0f;
            r.probs[k] = d.probs[k];
            cum += d.probs[k];
        }
        r.lse = 7.0f;
        r.margin = r.logits[0] - r.logits[1];
        r.cum_mass = cum;
        r.tail_mass = 1.0f - cum;
        return r;
    }
};

// Drives a planner to completion with the oracle; returns the per-plan-node path keys.
struct DriveOut {
    MtpTreeResult res;
    std::array<uint64_t, kMaxTreeRows> key{};  // by plan index
    uint32_t levels = 0;
    bool ok = false;
};

DriveOut drive(Qwen4MtpTree& t, const Oracle& o, uint64_t root_key, int32_t t0, uint32_t pos0, uint32_t budget,
               float temp = 0.0f, uint64_t seed = 0, const OracleDist* fixed = nullptr) {
    DriveOut out{};
    if (!t.begin(t0, pos0, budget, temp, seed).ok()) return out;
    // Key of an evaluated row = hash of its root-path tokens, chained through src_row (the parent's row).
    uint64_t prev_key[kMtpTreeMaxLevelRows] = {};
    uint32_t guard = 0;
    while (const MtpTreeLevel* lv = t.next_level()) {
        if (++guard > kMtpTreeMaxDepth + 1u) return out;
        MtpTopkRow rows[kMtpTreeMaxLevelRows];
        uint64_t cur_key[kMtpTreeMaxLevelRows] = {};
        for (uint32_t r = 0; r < lv->rows; ++r) {
            cur_key[r] = lv->src_row[r] < 0 ? root_key
                                            : mix64(prev_key[uint32_t(lv->src_row[r])], uint64_t(lv->token[r]));
            rows[r] = Oracle::row(fixed != nullptr ? *fixed : o.dist(cur_key[r]));
        }
        std::memcpy(prev_key, cur_key, sizeof prev_key);
        if (!t.add_level(rows, lv->rows).ok()) return out;
        ++out.levels;
    }
    if (!t.finalize(&out.res).ok()) return out;
    for (uint32_t u = 0; u < out.res.plan.R; ++u) {
        uint8_t path[kMaxTreeRows];
        const uint32_t len = tree_plan_path(out.res.plan, u, path);
        uint64_t k = root_key;
        for (uint32_t i = 1; i < len; ++i) k = mix64(k, static_cast<uint64_t>(out.res.plan.token_ids[path[i]]));
        out.key[u] = k;
    }
    out.ok = true;
    return out;
}

MtpTreeConfig base_cfg() {
    MtpTreeConfig c;  // defaults (no env)
    c.clamp();
    return c;
}

MtpTreeConfig linear_cfg() {
    MtpTreeConfig c = base_cfg();
    c.enabled = false;
    return c;
}

// ---------------------------------------------------------------------------------------------------------
// a. level-order builder
// ---------------------------------------------------------------------------------------------------------
void section_level_order() {
    std::printf("[a] level_order: level-order -> DFS-preorder TreePlan builder + helpers\n");
    std::mt19937_64 rng(0x50365141ull);
    uint32_t trials = 0;
    for (uint32_t t = 0; t < 4000; ++t) {
        const uint32_t R = 1u + uint32_t(rng() % kMaxTreeRows);
        int32_t toks[kMaxTreeRows] = {};
        int8_t pars[kMaxTreeRows] = {};
        float cond[kMaxTreeRows] = {};
        uint32_t nkids[kMaxTreeRows] = {};
        uint32_t depth[kMaxTreeRows] = {};
        uint32_t bp = 0;
        pars[0] = -1;
        toks[0] = int32_t(rng() % 5000u);
        bool ok = true;
        for (uint32_t i = 1; i < R; ++i) {
            // Level order: parent chosen among the nodes of the previous-or-same frontier (any p < i is topological).
            uint32_t p = uint32_t(rng() % i);
            if (nkids[p] == 1u && bp >= kMaxTreeBranchPoints) {
                // keep branch points <= kMaxTreeBranchPoints: attach to the most recent leaf instead
                p = i - 1u;
                if (nkids[p] == 1u) { ok = false; break; }
            }
            if (nkids[p] == 1u) ++bp;
            ++nkids[p];
            pars[i] = static_cast<int8_t>(p);
            depth[i] = depth[p] + 1u;
            toks[i] = int32_t(rng() % 5000u);
            cond[i] = float(rng() % 1000u) / 1000.0f;
        }
        if (!ok) continue;
        ++trials;
        TreePlan plan{};
        uint8_t perm[kMaxTreeRows] = {};
        const Status s = build_tree_plan_from_level_order(toks, pars, cond, R, &plan, perm);
        CHECK(s.ok());
        if (!s.ok()) continue;
        CHECK(validate_tree_plan(plan).ok());
        bool perm_ok = perm[0] == 0u;
        for (uint32_t i = 0; i < R; ++i) {
            perm_ok = perm_ok && plan.token_ids[perm[i]] == toks[i] && plan.depth[perm[i]] == depth[i];
            if (i > 0u) {
                perm_ok = perm_ok && plan.parent[perm[i]] == static_cast<int8_t>(perm[pars[i]]) &&
                          plan.node_probs[perm[i]] == cond[i];
            }
        }
        CHECK(perm_ok);
        // First-child chain from the root occupies plan 0..L.
        uint32_t u = 0, idx = 0;
        bool chain_ok = true;
        while (plan.child_count[u] > 0u) {
            u = plan.children[u][0];
            chain_ok = chain_ok && u == ++idx;
        }
        CHECK(chain_ok);
        // Levels / paths / expectation.
        uint8_t order[kMaxTreeRows];
        uint32_t ls[kMaxTreeRows + 1];
        const uint32_t nl = tree_plan_level_order(plan, order, ls);
        bool lv_ok = nl >= 1u && ls[nl] == R;
        for (uint32_t d = 0; d < nl && lv_ok; ++d) {
            for (uint32_t j = ls[d]; j < ls[d + 1]; ++j) lv_ok = lv_ok && plan.depth[order[j]] == d;
        }
        CHECK(lv_ok);
        double e = 0.0;
        bool path_ok = true;
        for (uint32_t v = 1; v < R; ++v) {
            uint8_t path[kMaxTreeRows];
            const uint32_t len = tree_plan_path(plan, v, path);
            path_ok = path_ok && len == plan.depth[v] + 1u && path[0] == 0u && path[len - 1u] == v;
            double pp = 1.0;
            for (uint32_t i = 1; i < len; ++i) {
                path_ok = path_ok && plan.parent[path[i]] == static_cast<int8_t>(path[i - 1u]);
                pp *= std::clamp(double(plan.node_probs[path[i]]), 0.0, 1.0);
            }
            e += pp;
        }
        CHECK(path_ok);
        CHECK(std::fabs(e - tree_plan_expected_accepted(plan)) < 1e-9);
    }
    // Structural rejections.
    {
        const int32_t toks[3] = {1, 2, 3};
        const int8_t bad0[3] = {0, 0, 1};
        const int8_t badp[3] = {-1, 2, 0};
        TreePlan p{};
        CHECK(!build_tree_plan_from_level_order(toks, bad0, nullptr, 3, &p).ok());
        CHECK(!build_tree_plan_from_level_order(toks, badp, nullptr, 3, &p).ok());
        CHECK(!build_tree_plan_from_level_order(toks, badp, nullptr, 0, &p).ok());
        // P6T: 4 branch points (formerly rejected by the 3-branch cap) are accepted, and so is the structural maximum
        // of 7 branch points at R = 15 / 16 (full binary tree of depth 3, plus one extra chain node).
        const int32_t t9[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        const int8_t p9[9] = {-1, 0, 0, 1, 1, 2, 2, 3, 3};
        CHECK(build_tree_plan_from_level_order(t9, p9, nullptr, 9, &p).ok());
        const int32_t t16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        const int8_t p16[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 14};
        for (uint32_t R : {15u, 16u}) {
            CHECK(build_tree_plan_from_level_order(t16, p16, nullptr, R, &p).ok());
            uint32_t bp = 0;
            for (uint32_t u = 0; u < p.R; ++u) bp += p.child_count[u] > 1u ? 1u : 0u;
            CHECK(bp == kMaxTreeBranchPoints && p.is_tree == 1u && validate_tree_plan(p).ok());
        }
    }
    std::printf("  [a] %u random level-order trees validated\n", trials);
}

// ---------------------------------------------------------------------------------------------------------
// b. planner properties + d. greedy parity (shared drive)
// ---------------------------------------------------------------------------------------------------------
bool check_result_props(const MtpTreeResult& r, const MtpTreeConfig& cfg, uint32_t budget) {
    const MtpTreeConfig e = cfg.effective();
    const TreePlan& p = r.plan;
    bool ok = validate_tree_plan(p).ok();
    ok = ok && p.R >= 1u && p.R <= kMaxTreeRows && p.R <= std::min(e.max_nodes, budget);
    uint32_t bp = 0, maxd = 0;
    for (uint32_t u = 0; u < p.R; ++u) {
        maxd = std::max(maxd, p.depth[u]);
        if (p.child_count[u] > 1u) {
            ++bp;
            ok = ok && p.depth[u] < e.max_branch_depth;
            ok = ok && p.child_count[u] <= e.width;
        }
        if (u > 0u) ok = ok && p.parent[u] >= 0 && uint32_t(p.parent[u]) < u && p.depth[u] == p.depth[p.parent[u]] + 1u;
        // Distinct sibling tokens.
        for (uint32_t i = 0; i < p.child_count[u]; ++i) {
            for (uint32_t j = 0; j < i; ++j) ok = ok && p.token_ids[p.children[u][i]] != p.token_ids[p.children[u][j]];
        }
    }
    ok = ok && bp <= kMaxTreeBranchPoints && bp == r.branch_points && maxd <= e.max_depth && maxd <= kMtpTreeMaxDepth;
    ok = ok && (p.is_tree != 0u) == (bp > 0u);
    // Trunk: plan 0..trunk_len is the first-child chain, its tip is trunk_leaf when it is the deepest path.
    uint32_t u = 0;
    for (uint32_t i = 1; i <= r.trunk_len; ++i) {
        ok = ok && p.child_count[u] >= 1u && p.children[u][0] == i;
        u = i;
    }
    ok = ok && r.expected_accepted + 1e-9 >= r.expected_accepted_chain;
    // Schedule: one level per depth, rows <= max_level_rows, every evaluated node sits at the level depth, src_row
    // points at its parent's row, attention mask == ancestors' slots + its own.
    const MtpTreeSchedule& s = r.sched;
    ok = ok && s.n_levels <= e.max_depth;
    uint32_t total = 0;
    for (uint32_t l = 0; l < s.n_levels; ++l) {
        const MtpTreeLevel& lv = s.levels[l];
        ok = ok && lv.depth == l && lv.rows >= 1u && lv.rows <= e.max_level_rows;
        total += lv.rows;
        for (uint32_t row = 0; row < lv.rows; ++row) {
            const uint32_t pi = r.plan_of_node[lv.node[row]];
            ok = ok && pi < p.R && p.depth[pi] == l && p.token_ids[pi] == lv.token[row];
            ok = ok && r.mtp_slot[pi] == int8_t(l * kMtpTreeMaxLevelRows + row);
            uint32_t mask = 0;
            uint8_t path[kMaxTreeRows];
            const uint32_t len = tree_plan_path(p, pi, path);
            for (uint32_t i = 0; i < len; ++i) {
                const int8_t sl = r.mtp_slot[path[i]];
                ok = ok && sl >= 0;
                if (sl >= 0) mask |= 1u << uint32_t(sl);
            }
            ok = ok && mask == lv.attn_mask[row];
            if (l == 0u) {
                ok = ok && lv.src_row[row] == -1 && pi == 0u;
            } else {
                const uint32_t par = uint32_t(p.parent[pi]);
                ok = ok && lv.src_row[row] >= 0 &&
                     r.mtp_slot[par] == int8_t((l - 1u) * kMtpTreeMaxLevelRows + uint32_t(lv.src_row[row]));
            }
        }
    }
    ok = ok && total == s.total_rows;
    // Every internal node was evaluated (its children came from its MTP row).
    for (uint32_t v = 0; v < p.R; ++v) {
        if (p.child_count[v] > 0u) ok = ok && r.mtp_slot[v] >= 0;
    }
    return ok;
}

void section_planner_props() {
    std::printf("[b] planner_props: randomized Qwen4MtpTree vs the linear K = 7 chain\n");
    const MtpTreeConfig tc = base_cfg();
    const MtpTreeConfig lc = linear_cfg();
    Qwen4MtpTree tree(tc), chain(lc);
    for (const double mix : {0.0, 0.5, 0.8}) {
        Oracle o;
        o.conf_mix = mix;
        std::mt19937_64 rng(0x7EE0ull + uint64_t(mix * 100));
        const uint32_t N = 3000;
        double e_tree = 0.0, e_chain = 0.0, mc_tree = 0.0, mc_chain = 0.0, mc2_tree = 0.0, mc2_chain = 0.0;
        double rows_tree = 0.0, nodes_tree = 0.0;
        uint32_t props_ok = 0, trunk_eq = 0, is_tree = 0, commit_ok = 0, budget_ok = 0;
        for (uint32_t t = 0; t < N; ++t) {
            const uint64_t key = rng();
            const uint32_t budget = (t % 7u == 0u) ? 2u + uint32_t(rng() % 14u) : kMaxTreeRows;
            DriveOut a = drive(tree, o, key, int32_t(key % kOracleV), 1000u + t, budget);
            DriveOut b = drive(chain, o, key, int32_t(key % kOracleV), 1000u + t, budget);
            CHECK(a.ok && b.ok);
            if (!a.ok || !b.ok) continue;
            props_ok += check_result_props(a.res, tc, budget) ? 1u : 0u;
            budget_ok += a.res.plan.R <= budget ? 1u : 0u;
            CHECK(b.res.plan.is_tree == 0u && b.res.plan.R <= lc.chain_k + 1u);
            // The tree's trunk == the linear chain (same tokens, same expectation).
            bool same = a.res.trunk_len == b.res.plan.R - 1u;
            for (uint32_t i = 0; same && i < b.res.plan.R; ++i) same = a.res.plan.token_ids[i] == b.res.plan.token_ids[i];
            same = same && std::fabs(a.res.expected_accepted_chain - b.res.expected_accepted) < 1e-9;
            trunk_eq += same ? 1u : 0u;
            is_tree += a.res.plan.is_tree;
            e_tree += a.res.expected_accepted;
            e_chain += b.res.expected_accepted;
            rows_tree += a.res.sched.total_rows;
            nodes_tree += a.res.plan.R;
            // Monte Carlo: calibrated target (argmax at node u ~ the oracle's distribution of u, "other" mass outside
            // the draft ids), greedy tree verify.
            for (DriveOut* d : {&a, &b}) {
                std::vector<int32_t> targ(d->res.plan.R);
                for (uint32_t u = 0; u < d->res.plan.R; ++u) {
                    const OracleDist od = o.dist(d->key[u]);
                    // The same uniform per path key -> both planners see the identical target sequence.
                    std::mt19937_64 tk(mix64(d->key[u], 0x5151));
                    const double x = std::uniform_real_distribution<double>(0.0, 1.0)(tk);
                    double acc = 0.0;
                    int32_t tok = int32_t(kOracleV + (tk() % 1000u));
                    for (int k = 0; k < 4; ++k) {
                        acc += od.probs[k];
                        if (x < acc) {
                            tok = od.ids[k];
                            break;
                        }
                    }
                    targ[u] = tok;
                }
                TreeVerifyOutcome tvo{};
                CHECK_OK(tree_verify_greedy(d->res.plan, targ.data(), 2u * kOracleV, &tvo));
                const double acc_n = double(tvo.chain_len - 1u);
                (d == &a ? mc_tree : mc_chain) += acc_n;
                (d == &a ? mc2_tree : mc2_chain) += acc_n * acc_n;
                MtpTreeCommit cm{};
                if (Qwen4MtpTree::make_commit(d->res, tvo, &cm).ok()) {
                    bool c_ok = cm.chain_len == tvo.chain_len && cm.chain[0] == 0u;
                    uint32_t moves = 0;
                    bool on_trunk = true;
                    for (uint32_t i = 0; i < cm.chain_len; ++i) {
                        moves += cm.chain[i] != i ? 1u : 0u;
                        on_trunk = on_trunk && cm.chain[i] == i;
                        if (i + 1u < cm.chain_len) c_ok = c_ok && cm.mtp_slot[i] >= 0;  // non-tip nodes were evaluated
                    }
                    c_ok = c_ok && moves == cm.kv_moves && cm.contiguous == (moves == 0u) && (!on_trunk || cm.contiguous);
                    c_ok = c_ok && cm.trunk_fast_flip == (cm.chain[cm.chain_len - 1u] == d->res.plan.trunk_leaf);
                    c_ok = c_ok && cm.emitted_count == tvo.emitted_count;
                    if (d == &a) commit_ok += c_ok ? 1u : 0u;
                }
            }
        }
        const double n = double(N);
        const double se_t = std::sqrt(std::max(0.0, mc2_tree / n - (mc_tree / n) * (mc_tree / n)) / n);
        const double se_c = std::sqrt(std::max(0.0, mc2_chain / n - (mc_chain / n) * (mc_chain / n)) / n);
        std::printf("  [b mix=%.1f] E[accepted] tree %.4f (MC %.4f +- %.4f) | linear K=7 %.4f (MC %.4f +- %.4f) | gain "
                    "%.3fx | is_tree %.1f%% | avg R %.2f, MTP rows/step %.2f (chain 7)\n",
                    mix, e_tree / n, mc_tree / n, se_t, e_chain / n, mc_chain / n, se_c, e_tree / e_chain,
                    100.0 * is_tree / n, nodes_tree / n, rows_tree / n);
        CHECK(props_ok == N);
        CHECK(budget_ok == N);
        CHECK(trunk_eq == N);
        CHECK(commit_ok == N);
        CHECK(std::fabs(mc_tree / n - e_tree / n) < 5.0 * se_t + 0.02);
        CHECK(std::fabs(mc_chain / n - e_chain / n) < 5.0 * se_c + 0.02);
        CHECK(e_tree + 1e-9 >= e_chain);
        if (mix <= 0.5) CHECK(e_tree / e_chain > 1.05);    // adaptive branching pays on uncertain drafts
        if (mix <= 0.5) CHECK(mc_tree > mc_chain);
    }
    // All-confident drafts (p1 >= 0.75 > thresh2) -> no branching: the tree IS the linear chain.
    {
        Oracle o;
        o.conf_mix = 1.0;
        std::mt19937_64 rng(0xC0F1ull);
        uint32_t lin = 0;
        for (uint32_t t = 0; t < 500; ++t) {
            const uint64_t key = rng();
            DriveOut a = drive(tree, o, key, 5, 77u, kMaxTreeRows);
            lin += (a.ok && a.res.plan.is_tree == 0u && a.res.plan.R == tc.max_depth + 1u &&
                    a.res.sched.total_rows == tc.max_depth)
                       ? 1u
                       : 0u;
        }
        std::printf("  [b] all-confident drafts: %u / 500 plans are the exact linear K = 7 chain\n", lin);
        CHECK(lin == 500u);
    }
    // API misuse.
    {
        Qwen4MtpTree t(tc);
        MtpTopkRow r{};
        CHECK(!t.begin(1, 0, 0).ok());
        CHECK(t.next_level() == nullptr);
        CHECK(!t.add_level(&r, 1).ok());
        CHECK_OK(t.begin(1, 0, 16));
        CHECK(t.next_level() != nullptr && t.next_level()->rows == 1u);
        CHECK(!t.add_level(&r, 2).ok());
        // An invalid head row (no finite candidate) ends the tree at the root.
        CHECK_OK(t.add_level(&r, 1));
        MtpTreeResult res;
        CHECK_OK(t.finalize(&res));
        CHECK(res.plan.R == 1u && t.done());
        // budget 1 -> root only, no MTP pass.
        CHECK_OK(t.begin(1, 0, 1));
        CHECK(t.next_level() == nullptr);
    }
}

// ---------------------------------------------------------------------------------------------------------
// c. rollback / tuning env
// ---------------------------------------------------------------------------------------------------------
void section_rollback_env() {
    std::printf("[c] rollback_env: DYNAMO_NO_P6Q_MTP_TREE / DYNAMO_P6Q_MTP_TREE_WIDTH\n");
    Oracle o;
    o.conf_mix = 0.0;  // maximally uncertain: a default tree always branches
    {
        EnvGuard g1("DYNAMO_NO_P6Q_MTP_TREE", "1");
        EnvGuard g2("DYNAMO_P6Q_MTP_TREE_WIDTH", "3");
        const MtpTreeConfig c = MtpTreeConfig::from_env();
        CHECK(!c.enabled);
        Qwen4MtpTree t(c);
        uint32_t lin = 0;
        for (uint32_t i = 0; i < 200; ++i) {
            DriveOut a = drive(t, o, mix64(i, 1), 3, 10u, kMaxTreeRows);
            lin += (a.ok && a.res.plan.is_tree == 0u && a.res.plan.R == 8u && a.res.sched.total_rows == 7u) ? 1u : 0u;
        }
        std::printf("  [c] DYNAMO_NO_P6Q_MTP_TREE=1: %u / 200 plans are linear R = 8 chains\n", lin);
        CHECK(lin == 200u);
    }
    {
        EnvGuard g1("DYNAMO_NO_P6Q_MTP_TREE", "0");
        EnvGuard g2("DYNAMO_P6Q_MTP_TREE_WIDTH", nullptr);
        const MtpTreeConfig c = MtpTreeConfig::from_env();
        CHECK(c.enabled && c.width == 3u);
        Qwen4MtpTree t(c);
        uint32_t br = 0;
        for (uint32_t i = 0; i < 200; ++i) {
            DriveOut a = drive(t, o, mix64(i, 2), 3, 10u, kMaxTreeRows);
            br += (a.ok && a.res.plan.is_tree != 0u) ? 1u : 0u;
        }
        CHECK(br == 200u);
    }
    for (const auto& [val, want] : std::vector<std::pair<const char*, uint32_t>>{{"1", 1u}, {"2", 2u}, {"3", 3u},
                                                                                {"9", 3u}, {"0", 1u}, {"x", 3u}}) {
        EnvGuard g1("DYNAMO_NO_P6Q_MTP_TREE", nullptr);
        EnvGuard g2("DYNAMO_P6Q_MTP_TREE_WIDTH", val);
        const MtpTreeConfig c = MtpTreeConfig::from_env();
        CHECK(c.width == want);
        Qwen4MtpTree t(c);
        uint32_t ok = 0;
        for (uint32_t i = 0; i < 50; ++i) {
            DriveOut a = drive(t, o, mix64(i, 3), 3, 10u, kMaxTreeRows);
            bool w_ok = a.ok;
            for (uint32_t u = 0; w_ok && u < a.res.plan.R; ++u) w_ok = a.res.plan.child_count[u] <= want;
            if (want == 1u) w_ok = w_ok && a.res.plan.is_tree == 0u && a.res.plan.R == 8u;
            ok += w_ok ? 1u : 0u;
        }
        CHECK(ok == 50u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// d. greedy parity: emitted tokens == sequential R = 1 greedy decoding of a deterministic target.
// ---------------------------------------------------------------------------------------------------------
void section_greedy_parity() {
    std::printf("[d] greedy_parity: tree_verify_greedy on planner trees == sequential greedy target decode\n");
    Oracle o;
    o.conf_mix = 0.3;
    Qwen4MtpTree tree(base_cfg());
    std::mt19937_64 rng(0x6EE7ull);
    uint32_t ok = 0, total_acc = 0;
    const uint32_t N = 3000;
    for (uint32_t t = 0; t < N; ++t) {
        const uint64_t key = rng();
        // Deterministic target: argmax(path) picks the oracle's k-th draft token (k = hash % 5; 4 = outside the tree).
        auto target = [&](uint64_t k) -> int32_t {
            const OracleDist od = o.dist(k);
            const uint32_t j = uint32_t(mix64(k, 0x77) % 5u);
            return j < 4u ? od.ids[j] : int32_t(kOracleV + 1u);
        };
        DriveOut a = drive(tree, o, key, 9, 500u, kMaxTreeRows);
        if (!a.ok) {
            CHECK(false);
            continue;
        }
        std::vector<int32_t> targ(a.res.plan.R);
        for (uint32_t u = 0; u < a.res.plan.R; ++u) targ[u] = target(a.key[u]);
        TreeVerifyOutcome tvo{};
        CHECK_OK(tree_verify_greedy(a.res.plan, targ.data(), 2u * kOracleV, &tvo));
        // Sequential reference.
        uint64_t k = key;
        bool same = tvo.emitted_count == tvo.chain_len;
        for (uint32_t i = 0; i < tvo.emitted_count; ++i) {
            const int32_t y = target(k);
            same = same && tvo.emitted_tokens[i] == y;
            k = mix64(k, uint64_t(y));
        }
        ok += same ? 1u : 0u;
        total_acc += tvo.chain_len - 1u;
    }
    std::printf("  [d] %u / %u trees 0-diff vs sequential greedy (avg accepted %.3f)\n", ok, N, double(total_acc) / N);
    CHECK(ok == N);
}

// ---------------------------------------------------------------------------------------------------------
// e. Mode B chi^2
// ---------------------------------------------------------------------------------------------------------
double chi2_stat(const std::vector<uint64_t>& cnt, const std::vector<double>& p, uint64_t n) {
    double c = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = p[i] * double(n);
        if (e <= 0.0) {
            if (cnt[i] > 0) return 1e30;
            continue;
        }
        const double d = double(cnt[i]) - e;
        c += d * d / e;
    }
    return c;
}

void section_mode_b_chi2() {
    std::printf("[e] mode_b_chi2: T > 0 planner trees + tree_verify_mode_b_rrs follow the target p\n");
    constexpr uint32_t V = 8;
    const std::vector<double> p = {0.05, 0.10, 0.15, 0.25, 0.05, 0.20, 0.10, 0.10};
    std::vector<float> pf(V);
    for (uint32_t i = 0; i < V; ++i) pf[i] = float(p[i]);
    // Every node drafts from q = softmax(logits) over {3, 0, 6, 1} = {0.40, 0.30, 0.20, 0.10}; the reported
    // full-vocabulary probabilities (q * 0.9) make p1 = 0.36 < thresh3 -> up to 3 children per node.
    OracleDist fixed{};
    const int32_t ids[4] = {3, 0, 6, 1};
    const double qv[4] = {0.40, 0.30, 0.20, 0.10};
    for (int k = 0; k < 4; ++k) {
        fixed.ids[k] = ids[k];
        fixed.probs[k] = float(qv[k] * 0.9);
    }
    Oracle o;
    Qwen4MtpTree tree(base_cfg());
    const uint64_t N = 200000;
    std::vector<uint64_t> c1(V, 0), c2(V, 0);
    uint64_t n2 = 0, trees = 0, accepted = 0;
    std::vector<float> rows(kMaxTreeRows * V);
    for (uint32_t r = 0; r < kMaxTreeRows; ++r) std::copy(pf.begin(), pf.end(), rows.begin() + r * V);
    std::vector<float> scratch;
    bool all_ok = true;
    for (uint64_t t = 0; t < N; ++t) {
        const uint64_t seed = 0xD1CEull * 1000003ull + t * 0x9E3779B97F4A7C15ull;
        DriveOut a = drive(tree, o, 1, 2, 300u, kMaxTreeRows, 1.0f, seed, &fixed);
        if (!a.ok) {
            all_ok = false;
            continue;
        }
        trees += a.res.plan.is_tree;
        TreeVerifyOutcome tvo{};
        const Status s = tree_verify_mode_b_rrs(a.res.plan, rows.data(), V, a.res.q_nodes, seed, 300u, &scratch, &tvo);
        if (!s.ok()) {
            all_ok = false;
            continue;
        }
        ++c1[uint32_t(tvo.emitted_tokens[0])];
        accepted += tvo.chain_len - 1u;
        if (tvo.emitted_count >= 2u) {
            ++c2[uint32_t(tvo.emitted_tokens[1])];
            ++n2;
        }
    }
    CHECK(all_ok);
    const double x1 = chi2_stat(c1, p, N), x2 = chi2_stat(c2, p, n2);
    // Wrong-p negative control: the draft q padded with zeros.
    std::vector<double> wrong(V, 0.0);
    for (int k = 0; k < 4; ++k) wrong[uint32_t(ids[k])] = qv[k];
    const double xw = chi2_stat(c1, wrong, N);
    constexpr double kCrit7 = 29.877;  // chi^2(7) upper 1e-4 quantile
    std::printf("  [e] %llu trials (%.1f%% branched, avg accepted %.3f): chi2 first token %.2f | after accept %.2f "
                "(n = %llu) | crit(7 dof, 1e-4) %.3f | wrong-p control %.1f\n",
                (unsigned long long)N, 100.0 * double(trees) / double(N), double(accepted) / double(N), x1, x2,
                (unsigned long long)n2, kCrit7, xw);
    CHECK(x1 < kCrit7);
    CHECK(x2 < kCrit7);
    CHECK(xw > 1000.0);
    CHECK(trees > N / 2u);
    // Retained q is a valid sparse distribution containing every child, for every internal node.
    DriveOut a = drive(tree, o, 1, 2, 300u, kMaxTreeRows, 0.7f, 12345u, &fixed);
    bool q_ok = a.ok;
    for (uint32_t u = 0; q_ok && u < a.res.plan.R; ++u) {
        if (a.res.plan.child_count[u] == 0u) continue;
        const DraftQ& q = a.res.q_nodes[u];
        q_ok = q.kind == DraftQ::Kind::Sparse && q.n_cand >= a.res.plan.child_count[u] && q.cand_ids == a.res.q_ids[u];
        double s = 0.0;
        for (uint32_t k = 0; q_ok && k < q.n_cand; ++k) s += q.cand_probs[k];
        q_ok = q_ok && std::fabs(s - 1.0) < 1e-5;
        for (uint32_t j = 0; q_ok && j < a.res.plan.child_count[u]; ++j) {
            q_ok = draft_q_prob(q, a.res.plan.token_ids[a.res.plan.children[u][j]], V) > 0.0f;
        }
    }
    CHECK(q_ok);
}

// ---------------------------------------------------------------------------------------------------------
// e2. P6T LiteTree: randomized R <= 16 trees with exactly 4..7 branch points.
// ---------------------------------------------------------------------------------------------------------
// Random tree in creation (topological) order with EXACTLY b branch points and R nodes (2b + 1 <= R <= 16): b leaf
// expansions into 2 children, then every remaining node either extends a random leaf (chain) or adds one more child to
// an existing branch point (<= max_kids children). Tokens are distinct among siblings (drawn from [0, tok_range)).
struct GenTree {
    uint32_t R = 0, b = 0;
    int32_t tok[kMaxTreeRows] = {};
    int8_t par[kMaxTreeRows] = {};
};

GenTree gen_tree(std::mt19937_64& rng, uint32_t b, uint32_t R, uint32_t tok_range, uint32_t max_kids) {
    GenTree g;
    g.R = R;
    g.b = b;
    uint32_t nk[kMaxTreeRows] = {};
    g.par[0] = -1;
    uint32_t n = 1;
    auto pick = [&](auto pred) -> int32_t {  // reservoir-uniform among nodes satisfying pred
        uint32_t cnt = 0;
        int32_t sel = -1;
        for (uint32_t u = 0; u < n; ++u) {
            if (pred(u) && rng() % ++cnt == 0u) sel = int32_t(u);
        }
        return sel;
    };
    auto add = [&](uint32_t p) {
        g.par[n] = static_cast<int8_t>(p);
        ++nk[p];
        ++n;
    };
    for (uint32_t k = 0; k < b; ++k) {
        const uint32_t l = uint32_t(pick([&](uint32_t u) { return nk[u] == 0u; }));
        add(l);
        add(l);
    }
    while (n < R) {
        int32_t u = -1;
        if (rng() % 3u == 0u) u = pick([&](uint32_t v) { return nk[v] >= 2u && nk[v] < max_kids; });
        if (u < 0) u = pick([&](uint32_t v) { return nk[v] == 0u; });
        add(uint32_t(u));
    }
    g.tok[0] = int32_t(rng() % tok_range);
    for (uint32_t i = 1; i < R; ++i) {
        bool dup = true;
        while (dup) {
            g.tok[i] = int32_t(rng() % tok_range);
            dup = false;
            for (uint32_t j = 1; j < i; ++j) dup = dup || (g.par[j] == g.par[i] && g.tok[j] == g.tok[i]);
        }
    }
    return g;
}

uint32_t plan_branch_points(const TreePlan& p) {
    uint32_t bp = 0;
    for (uint32_t u = 0; u < p.R; ++u) bp += p.child_count[u] > 1u ? 1u : 0u;
    return bp;
}

// Independent DFS-preorder / structure check (does not reuse validate_tree_plan): subtree of u == [u, u + size(u)).
bool plan_structure_ok(const TreePlan& p) {
    if (p.R == 0u || p.R > kMaxTreeRows || p.parent[0] != -1 || p.depth[0] != 0u) return false;
    uint32_t size[kMaxTreeRows] = {};
    for (uint32_t u = p.R; u-- > 0;) {
        size[u] += 1u;
        if (u > 0u) {
            if (p.parent[u] < 0 || uint32_t(p.parent[u]) >= u) return false;
            size[uint32_t(p.parent[u])] += size[u];
        }
    }
    for (uint32_t u = 0; u < p.R; ++u) {
        for (uint32_t v = 0; v < p.R; ++v) {
            uint32_t w = v;
            bool anc = false;
            while (true) {
                if (w == u) { anc = true; break; }
                if (w == 0u) break;
                w = uint32_t(p.parent[w]);
            }
            const bool in_range = v >= u && v < u + size[u];
            if (anc != in_range) return false;
            if (((p.ancestor_mask[v] >> u) & 1u) != (anc ? 1u : 0u)) return false;
        }
        if (u > 0u && p.depth[u] != p.depth[uint32_t(p.parent[u])] + 1u) return false;
        if (p.depth[u] >= kMaxTreeRows) return false;
        for (uint32_t i = 0; i < p.child_count[u]; ++i) {
            for (uint32_t j = 0; j < i; ++j) {
                if (p.token_ids[p.children[u][i]] == p.token_ids[p.children[u][j]]) return false;
            }
        }
    }
    // trunk_leaf: the lowest-index deepest leaf.
    uint32_t best = 0;
    for (uint32_t u = 0; u < p.R; ++u) {
        if (p.child_count[u] == 0u && p.depth[u] > p.depth[best]) best = u;
    }
    return p.trunk_leaf == best;
}

std::vector<int32_t> plan_token_path(const TreePlan& p, uint32_t u) {
    uint8_t path[kMaxTreeRows];
    const uint32_t len = tree_plan_path(p, u, path);
    std::vector<int32_t> t(len);
    for (uint32_t i = 0; i < len; ++i) t[i] = p.token_ids[path[i]];
    return t;
}

uint64_t hash_tokens(const std::vector<int32_t>& t, uint64_t salt) {
    uint64_t h = salt;
    for (int32_t v : t) h = mix64(h, uint64_t(uint32_t(v)));
    return h;
}

// Positive dyadic distribution over V (weights >= 1 summing to 2V, every probability exact in FP32 and its sum exact).
void dyadic_dist(std::mt19937_64& rng, uint32_t V, float* out) {
    std::vector<uint32_t> w(V, 1u);
    for (uint32_t k = 0; k < V; ++k) ++w[rng() % V];
    for (uint32_t i = 0; i < V; ++i) out[i] = float(w[i]) / float(2u * V);
}

// Draws m distinct tokens from q WITHOUT replacement (sequential renormalised draws).
void draw_wo_replacement(std::mt19937_64& rng, const float* q, uint32_t V, uint32_t m, int32_t* out) {
    std::vector<double> w(q, q + V);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (uint32_t j = 0; j < m; ++j) {
        double s = 0.0;
        for (double x : w) s += x;
        double r = u01(rng) * s;
        uint32_t pick = V;
        for (uint32_t i = 0; i < V; ++i) {
            if (w[i] <= 0.0) continue;
            pick = i;
            if (r < w[i]) break;
            r -= w[i];
        }
        out[j] = int32_t(pick);
        w[pick] = 0.0;
    }
}

// Rebuilds a plan from `g` with sibling tokens redrawn from q[parent] (Dense, [R][V]) without replacement.
bool plan_with_q_tokens(std::mt19937_64& rng, const GenTree& g, const std::vector<float>& qrows, uint32_t V,
                        TreePlan* plan) {
    TreePlan base{};
    if (!build_tree_plan_from_level_order(g.tok, g.par, nullptr, g.R, &base).ok()) return false;
    int32_t toks[kMaxTreeRows] = {};
    int8_t pars[kMaxTreeRows] = {};
    toks[0] = base.token_ids[0];
    pars[0] = -1;
    for (uint32_t u = 0; u < base.R; ++u) {
        int32_t drawn[kMaxTreeRows] = {};
        draw_wo_replacement(rng, qrows.data() + size_t(u) * V, V, base.child_count[u], drawn);
        for (uint32_t j = 0; j < base.child_count[u]; ++j) {
            const uint32_t c = base.children[u][j];
            toks[c] = drawn[j];
            pars[c] = base.parent[c];
        }
    }
    return build_tree_plan_branched(toks, pars, base.R, plan).ok();
}

void section_litetree_props() {
    std::printf("[e2] litetree_props: R <= 16 trees with 4..7 branch points (P6T kMaxTreeBranchPoints = %u)\n",
                kMaxTreeBranchPoints);
    static_assert(kMaxTreeBranchPoints == 7u, "P6T LiteTree raises the branch cap to the R <= 16 structural maximum");
    std::mt19937_64 rng(0x50365454ull);

    // ---- (1) plan invariants, builder round trip, corruption rejection.
    uint32_t per_b[kMaxTreeBranchPoints + 1] = {}, struct_ok = 0, rt_ok = 0, corrupt_total = 0, corrupt_rej = 0;
    uint32_t max_depth_seen = 0, n_trees = 0;
    for (uint32_t t = 0; t < 24000u; ++t) {
        const uint32_t b = 4u + uint32_t(t % 4u);
        const uint32_t R = 2u * b + 1u + uint32_t(rng() % (kMaxTreeRows - 2u * b));
        const GenTree g = gen_tree(rng, b, R, 64u, 6u);
        TreePlan plan{};
        uint8_t perm[kMaxTreeRows] = {};
        const Status s = build_tree_plan_from_level_order(g.tok, g.par, nullptr, R, &plan, perm);
        CHECK(s.ok());
        if (!s.ok()) continue;
        ++n_trees;
        bool ok = validate_tree_plan(plan).ok() && plan.R == R && plan_branch_points(plan) == b && plan.is_tree == 1u &&
                  plan_structure_ok(plan);
        for (uint32_t i = 0; i < R; ++i) {
            ok = ok && plan.token_ids[perm[i]] == g.tok[i];
            if (i > 0u) ok = ok && plan.parent[perm[i]] == static_cast<int8_t>(perm[uint32_t(g.par[i])]);
            max_depth_seen = std::max(max_depth_seen, plan.depth[i]);
        }
        if (ok) {
            ++struct_ok;
            ++per_b[b];
        }
        TreePlan p2{};
        if (build_tree_plan_branched(plan.token_ids, plan.parent, R, &p2).ok()) {
            bool same = p2.R == plan.R && p2.trunk_leaf == plan.trunk_leaf && p2.is_tree == plan.is_tree;
            for (uint32_t i = 0; i < R; ++i) {
                same = same && p2.token_ids[i] == plan.token_ids[i] && p2.parent[i] == plan.parent[i] &&
                       p2.depth[i] == plan.depth[i] && p2.ancestor_mask[i] == plan.ancestor_mask[i] &&
                       p2.child_count[i] == plan.child_count[i] &&
                       std::memcmp(p2.children[i], plan.children[i], kMaxTreeRows) == 0;
            }
            rt_ok += same ? 1u : 0u;
        }
        // Single-field corruptions.
        auto expect_reject = [&](const TreePlan& bad) {
            ++corrupt_total;
            corrupt_rej += validate_tree_plan(bad).ok() ? 0u : 1u;
        };
        const uint32_t k = 1u + uint32_t(rng() % (R - 1u));
        { TreePlan x = plan; x.ancestor_mask[k] ^= 1u << uint32_t(rng() % R); expect_reject(x); }
        { TreePlan x = plan; x.depth[k] += 1u; expect_reject(x); }
        { TreePlan x = plan; x.child_count[uint32_t(rng() % R)] += 1u; expect_reject(x); }
        { TreePlan x = plan; x.trunk_leaf = R; expect_reject(x); }
        { TreePlan x = plan; x.parent[0] = 0; expect_reject(x); }
        { TreePlan x = plan; x.R = kMaxTreeRows + 1u; expect_reject(x); }
        {
            // Preorder break: re-parent node i >= 2 to some p < i that is neither i - 1 nor an ancestor of i - 1.
            for (uint32_t i = 2; i < R; ++i) {
                int32_t bad_p = -1;
                for (uint32_t pp = 0; pp + 1u < i; ++pp) {
                    if (((plan.ancestor_mask[i - 1u] >> pp) & 1u) == 0u) {
                        bad_p = int32_t(pp);
                        break;
                    }
                }
                if (bad_p >= 0) {
                    TreePlan x = plan;
                    x.parent[i] = static_cast<int8_t>(bad_p);
                    expect_reject(x);
                    break;
                }
            }
        }
        {
            // children[][] order inconsistent with parent[] (swap the first two children of a branch point).
            for (uint32_t u = 0; u < R; ++u) {
                if (plan.child_count[u] >= 2u) {
                    TreePlan x = plan;
                    std::swap(x.children[u][0], x.children[u][1]);
                    expect_reject(x);
                    break;
                }
            }
        }
    }
    std::printf("  [e2] %u trees (b=4:%u 5:%u 6:%u 7:%u, max depth %u): invariants %u, round trip %u, corruptions "
                "rejected %u / %u\n",
                n_trees, per_b[4], per_b[5], per_b[6], per_b[7], max_depth_seen, struct_ok, rt_ok, corrupt_rej,
                corrupt_total);
    CHECK(struct_ok == n_trees && rt_ok == n_trees && corrupt_rej == corrupt_total);
    CHECK(per_b[4] > 0u && per_b[5] > 0u && per_b[6] > 0u && per_b[7] > 0u);

    // ---- (2) greedy: tree_verify_greedy == independent token-path sequential decode.
    {
        constexpr uint32_t V = 2048u;
        uint32_t ok = 0, nonfirst = 0, total_acc = 0, flips = 0;
        const uint32_t N = 20000u;
        for (uint32_t t = 0; t < N; ++t) {
            const uint32_t b = 4u + uint32_t(t % 4u);
            const uint32_t R = 2u * b + 1u + uint32_t(rng() % (kMaxTreeRows - 2u * b));
            const GenTree g = gen_tree(rng, b, R, 24u, 5u);
            TreePlan plan{};
            if (!build_tree_plan_from_level_order(g.tok, g.par, nullptr, R, &plan).ok()) {
                CHECK(false);
                continue;
            }
            // Independent model: token path -> node, target(path) picks a uniformly random child token or a miss.
            std::vector<std::pair<std::vector<int32_t>, uint32_t>> nodes;
            for (uint32_t u = 0; u < R; ++u) nodes.push_back({plan_token_path(plan, u), u});
            auto find = [&](const std::vector<int32_t>& path) -> int32_t {
                for (const auto& n : nodes) {
                    if (n.first == path) return int32_t(n.second);
                }
                return -1;
            };
            const uint64_t salt = rng();
            auto target = [&](const std::vector<int32_t>& path) -> int32_t {
                const int32_t u = find(path);
                const uint64_t h = hash_tokens(path, salt);
                std::vector<int32_t> kids;
                for (uint32_t v = 0; v < R; ++v) {
                    if (u >= 0 && plan.parent[v] == static_cast<int8_t>(u)) kids.push_back(plan.token_ids[v]);
                }
                std::sort(kids.begin(), kids.end());
                const uint32_t j = uint32_t(h % (kids.size() + 1u));
                return j < kids.size() ? kids[j] : int32_t(1000u + uint32_t(h >> 40) % 64u);
            };
            std::vector<int32_t> targ(R);
            for (uint32_t u = 0; u < R; ++u) targ[u] = target(nodes[u].first);
            TreeVerifyOutcome tvo{};
            CHECK_OK(tree_verify_greedy(plan, targ.data(), V, &tvo));
            std::vector<int32_t> path = {plan.token_ids[0]};
            std::vector<int32_t> ref;
            int32_t tip = 0;
            while (true) {
                const int32_t y = target(path);
                ref.push_back(y);
                path.push_back(y);
                const int32_t nx = find(path);
                if (nx < 0) break;
                tip = nx;
            }
            bool same = tvo.emitted_count == ref.size() && tvo.chain_len == ref.size() &&
                        tvo.accepted_nodes[tvo.chain_len - 1u] == uint32_t(tip) &&
                        tvo.used_trunk_fast_flip == (uint32_t(tip) == plan.trunk_leaf);
            for (uint32_t i = 0; same && i < tvo.emitted_count; ++i) same = tvo.emitted_tokens[i] == ref[i];
            for (uint32_t i = 1; same && i < tvo.chain_len; ++i) {
                const uint32_t c = tvo.accepted_nodes[i], p = tvo.accepted_nodes[i - 1u];
                same = plan.parent[c] == static_cast<int8_t>(p) && tvo.emitted_tokens[i - 1u] == plan.token_ids[c];
                nonfirst += (same && plan.children[p][0] != c) ? 1u : 0u;
            }
            ok += same ? 1u : 0u;
            total_acc += tvo.chain_len - 1u;
            flips += tvo.used_trunk_fast_flip ? 1u : 0u;
        }
        std::printf("  [e2] greedy: %u / %u == sequential token-path decode (avg accepted %.3f, %u non-first sibling "
                    "accepts, %u trunk fast flips)\n",
                    ok, N, double(total_acc) / N, nonfirst, flips);
        CHECK(ok == N && nonfirst > N / 10u && flips > 0u);
    }

    // ---- (3) Mode B structural properties: determinism, root-path outcome, p == q => full first-child chain.
    {
        constexpr uint32_t V = 32u;
        uint32_t ok = 0, det = 0, pq_ok = 0;
        const uint32_t N = 6000u;
        std::vector<float> scratch;
        for (uint32_t t = 0; t < N; ++t) {
            const uint32_t b = 4u + uint32_t(t % 4u);
            const uint32_t R = 2u * b + 1u + uint32_t(rng() % (kMaxTreeRows - 2u * b));
            const GenTree g = gen_tree(rng, b, R, 64u, 5u);
            std::vector<float> q(size_t(R) * V), p(size_t(R) * V);
            for (uint32_t u = 0; u < R; ++u) {
                dyadic_dist(rng, V, q.data() + size_t(u) * V);
                dyadic_dist(rng, V, p.data() + size_t(u) * V);
            }
            TreePlan plan{};
            if (!plan_with_q_tokens(rng, g, q, V, &plan) || plan_branch_points(plan) != b) {
                CHECK(false);
                continue;
            }
            std::vector<DraftQ> qn(R);
            for (uint32_t u = 0; u < R; ++u) {
                qn[u].kind = DraftQ::Kind::Dense;
                qn[u].dense = q.data() + size_t(u) * V;
            }
            const uint64_t seed = rng();
            TreeVerifyOutcome a{}, a2{};
            const bool r1 = tree_verify_mode_b_rrs(plan, p.data(), V, qn.data(), seed, 777u, &scratch, &a).ok();
            const bool r2 = tree_verify_mode_b_rrs(plan, p.data(), V, qn.data(), seed, 777u, &scratch, &a2).ok();
            CHECK(r1 && r2);
            bool same = r1 && r2 && a.chain_len == a2.chain_len && a.emitted_count == a2.emitted_count &&
                        a.used_trunk_fast_flip == a2.used_trunk_fast_flip;
            for (uint32_t i = 0; same && i < a.chain_len; ++i) same = a.accepted_nodes[i] == a2.accepted_nodes[i];
            for (uint32_t i = 0; same && i < a.emitted_count; ++i) same = a.emitted_tokens[i] == a2.emitted_tokens[i];
            det += same ? 1u : 0u;
            bool good = r1 && a.chain_len >= 1u && a.emitted_count == a.chain_len && a.accepted_nodes[0] == 0u;
            for (uint32_t i = 1; good && i < a.chain_len; ++i) {
                const uint32_t c = a.accepted_nodes[i];
                good = c < R && plan.parent[c] == static_cast<int8_t>(a.accepted_nodes[i - 1u]) &&
                       a.emitted_tokens[i - 1u] == plan.token_ids[c];
            }
            good = good && a.emitted_tokens[a.emitted_count - 1u] >= 0 &&
                   uint32_t(a.emitted_tokens[a.emitted_count - 1u]) < V &&
                   a.used_trunk_fast_flip == (a.accepted_nodes[a.chain_len - 1u] == plan.trunk_leaf);
            ok += good ? 1u : 0u;
            // p == q (exact dyadic): every first child is accepted with ratio exactly 1 => chain = first-child chain.
            TreeVerifyOutcome e{};
            const bool r3 = tree_verify_mode_b_rrs(plan, q.data(), V, qn.data(), seed, 777u, &scratch, &e).ok();
            uint32_t u = 0, n = 1;
            bool chain = r3 && e.accepted_nodes[0] == 0u;
            while (chain && plan.child_count[u] > 0u) {
                u = plan.children[u][0];
                chain = n < e.chain_len && e.accepted_nodes[n] == u && e.emitted_tokens[n - 1u] == plan.token_ids[u];
                ++n;
            }
            pq_ok += (chain && e.chain_len == n && e.emitted_count == n) ? 1u : 0u;
        }
        std::printf("  [e2] mode B: %u / %u root-path outcomes, %u deterministic, p == q full first-child chain %u\n",
                    ok, N, det, pq_ok);
        CHECK(ok == N && det == N && pq_ok == N);
    }

    // ---- (4) Mode B chi^2: identical target p at every node, per-node q, siblings redrawn from q every trial.
    {
        constexpr uint32_t V = 8u;
        const std::vector<double> pd = {0.05, 0.10, 0.15, 0.25, 0.05, 0.20, 0.10, 0.10};
        std::vector<float> prow(kMaxTreeRows * V);
        for (uint32_t r = 0; r < kMaxTreeRows; ++r) {
            for (uint32_t i = 0; i < V; ++i) prow[r * V + i] = float(pd[i]);
        }
        // Per-node draft distributions (node index u -> one of 4 shapes, all with full support).
        const float qs[4][V] = {{0.30f, 0.05f, 0.05f, 0.20f, 0.10f, 0.10f, 0.15f, 0.05f},
                                {0.05f, 0.25f, 0.20f, 0.05f, 0.15f, 0.05f, 0.05f, 0.20f},
                                {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f},
                                {0.02f, 0.08f, 0.10f, 0.40f, 0.02f, 0.30f, 0.04f, 0.04f}};
        std::vector<float> q(kMaxTreeRows * V);
        std::vector<DraftQ> qn(kMaxTreeRows);
        for (uint32_t u = 0; u < kMaxTreeRows; ++u) {
            std::copy(qs[(u * 7u + 1u) % 4u], qs[(u * 7u + 1u) % 4u] + V, q.begin() + size_t(u) * V);
            qn[u].kind = DraftQ::Kind::Dense;
            qn[u].dense = q.data() + size_t(u) * V;
        }
        const uint64_t N = 200000;
        std::vector<uint64_t> c[3] = {std::vector<uint64_t>(V, 0), std::vector<uint64_t>(V, 0),
                                      std::vector<uint64_t>(V, 0)};
        uint64_t n[3] = {0, 0, 0}, accepted = 0, nonfirst = 0;
        std::vector<float> scratch;
        bool all_ok = true;
        for (uint64_t t = 0; t < N; ++t) {
            const uint32_t b = 4u + uint32_t(t % 4u);
            const uint32_t R = 2u * b + 1u + uint32_t(rng() % (kMaxTreeRows - 2u * b));
            const GenTree g = gen_tree(rng, b, R, 8u, 3u);
            TreePlan plan{};
            if (!plan_with_q_tokens(rng, g, q, V, &plan)) {
                all_ok = false;
                continue;
            }
            TreeVerifyOutcome tvo{};
            const uint64_t seed = 0x7E57ull * 1000003ull + t * 0x9E3779B97F4A7C15ull;
            if (!tree_verify_mode_b_rrs(plan, prow.data(), V, qn.data(), seed, 4242u, &scratch, &tvo).ok()) {
                all_ok = false;
                continue;
            }
            for (uint32_t k = 0; k < 3u && k < tvo.emitted_count; ++k) {
                ++c[k][uint32_t(tvo.emitted_tokens[k])];
                ++n[k];
            }
            accepted += tvo.chain_len - 1u;
            for (uint32_t i = 1; i < tvo.chain_len; ++i) {
                nonfirst += plan.children[tvo.accepted_nodes[i - 1u]][0] != tvo.accepted_nodes[i] ? 1u : 0u;
            }
        }
        CHECK(all_ok);
        const double x0 = chi2_stat(c[0], pd, n[0]), x1 = chi2_stat(c[1], pd, n[1]), x2 = chi2_stat(c[2], pd, n[2]);
        const std::vector<double> wrong(V, 1.0 / V);
        const double xw = chi2_stat(c[0], wrong, n[0]);
        constexpr double kCrit7 = 29.877;  // chi^2(7) upper 1e-4 quantile
        std::printf("  [e2] mode B chi2 (%llu trials, avg accepted %.3f, %llu non-first sibling accepts): token 1 %.2f | "
                    "token 2 %.2f (n = %llu) | token 3 %.2f (n = %llu) | crit %.3f | wrong-p control %.1f\n",
                    (unsigned long long)N, double(accepted) / double(N), (unsigned long long)nonfirst, x0, x1,
                    (unsigned long long)n[1], x2, (unsigned long long)n[2], kCrit7, xw);
        CHECK(x0 < kCrit7 && x1 < kCrit7 && x2 < kCrit7);
        CHECK(xw > 1000.0 && n[2] > N / 20u && nonfirst > N / 20u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// f0. NAX-Draft-16 expected-throughput adaptive-K properties
// ---------------------------------------------------------------------------------------------------------
// P6T Stage 2 host wiring: SpecMode::SoloSpec name / resolution (adapter present, missing, rolled back) and the
// unchanged resolution of every pre-P6T mode under the same inputs.
void section_p6t_spec_mode() {
    std::printf("[f1] p6t_spec_mode: qwen4_spec_mode_name / resolve_spec_mode for SoloSpec\n");
    CHECK(std::string(qwen4_spec_mode_name(SpecMode::SoloSpec)) == "solospec");
    CHECK(std::string(qwen4_spec_mode_name(SpecMode::NaxDraft16)) == "nax-draft16");
    SpecResolveInputs ri{};
    ri.requested = SpecMode::SoloSpec;
    ri.drafter_available = true;
    SpecResolution r = resolve_spec_mode(ri);
    CHECK(r.effective == SpecMode::SoloSpec && !r.warn);
    ri.drafter_available = false;  // no adapter (or DYNAMO_NO_P6T_SOLOSPEC=1): suffix tier when enabled, one warning
    r = resolve_spec_mode(ri);
    CHECK(r.effective == SpecMode::SuffixOnly && r.warn && !r.message.empty());
    ri.suffix_enabled = false;
    r = resolve_spec_mode(ri);
    CHECK(r.effective == SpecMode::Off && r.warn);
    // MTP availability never turns a SoloSpec request into MTP (the adapter IS the drafter).
    ri.drafter_available = true;
    ri.mtp_available = true;
    CHECK(resolve_spec_mode(ri).effective == SpecMode::SoloSpec);
    // Pre-P6T modes resolve exactly as before with the same inputs.
    ri.requested = SpecMode::NaxDraft16;
    CHECK(resolve_spec_mode(ri).effective == SpecMode::NaxDraft16);
    ri.requested = SpecMode::Mtp;
    CHECK(resolve_spec_mode(ri).effective == SpecMode::Mtp);
    ri.requested = SpecMode::Off;
    CHECK(resolve_spec_mode(ri).effective == SpecMode::Off);
}

void section_nd16_adaptive_k() {
    std::printf("[f0] nd16_adaptive_k: clamping, boundary/NaN/Inf handling, tie-break, monotonicity, and smart tree\n");

    // Boundary & degenerate inputs.
    {
        float p0[16 * 2]{};
        float p1[16 * 2]{};
        for (uint32_t i = 0; i < 16; ++i) {
            p0[i * 2] = 0.0f;
            p0[i * 2 + 1] = 0.5f;
            p1[i * 2] = 1.0f;
            p1[i * 2 + 1] = 0.0f;
        }
        CHECK(qwen4_nd16_pick_adaptive_k(nullptr, 16u, 15u, 3u) == 3u);
        CHECK(qwen4_nd16_pick_adaptive_k(p0, 16u, 15u, 3u) == 3u);
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 16u, 15u, 3u) == 15u);
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 16u, 7u, 3u) == 7u);
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 8u, 15u, 3u) == 7u);
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 16u, 2u, 5u) == 2u);   // cap_k < min_k
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 4u, 15u, 6u) == 3u);   // block_size - 1 < min_k
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 16u, 0u, 3u) == 0u);   // cap_k == 0
        CHECK(qwen4_nd16_pick_adaptive_k(p1, 1u, 15u, 3u) == 0u);   // block_size < 2

        // NaN / +Inf / -Inf / out-of-[0, 1] clamping:
        // rows 0..2 at 2.5f -> clamped to 1.0f; row 3 NaN -> 0 cuts off at k = 3.
        float pbad[16 * 2]{};
        for (uint32_t i = 0; i < 16; ++i) pbad[i * 2] = 2.5f;
        CHECK(qwen4_nd16_pick_adaptive_k(pbad, 16u, 15u, 3u) == 15u);
        pbad[6] = std::numeric_limits<float>::quiet_NaN();
        pbad[8] = std::numeric_limits<float>::infinity();
        pbad[10] = -std::numeric_limits<float>::infinity();
        pbad[12] = -0.5f;
        CHECK(qwen4_nd16_pick_adaptive_k(pbad, 16u, 15u, 3u) == 3u);
    }

    // Strict tie-break: if k=1 and k=2 have identical expected throughput rate (or rate(2) <= rate(1)), shorter k=1 wins.
    {
        // With k=1 (denom = 2.0 + 12.6 = 14.6f) and k=2 (denom = 2.0 + 14.1 = 16.1f):
        // At p0 = 1.0f, E[tok](1) = 2.0f -> rate(1) = 2.0f / 14.6f.
        // Setting p1 so E[tok](2) = 2.0f * 16.1f / 14.6f makes rate(2) <= rate(1) in F32 (exact or 1 ULP below);
        // either way strict '>' must return 1, whereas p1 = 0.25f gives 2.25f / 16.1f > 2.0f / 14.6f -> returns 2.
        float ptie[16 * 2]{};
        const float d1 = 2.0f + 12.6f;
        const float d2 = 2.0f + 14.1f;
        ptie[0] = 1.0f;
        ptie[2] = (2.0f * d2 / d1) - 2.0f;
        CHECK(2.0f + ptie[2] > 2.0f);
        const float target_r = 2.0f / d1;
        while ((2.0f + ptie[2]) / d2 > target_r) ptie[2] = std::nextafter(ptie[2], 0.0f);
        CHECK((2.0f + ptie[2]) / d2 <= target_r);
        CHECK(qwen4_nd16_pick_adaptive_k(ptie, 16u, 2u, 1u) == 1u);
        ptie[2] = 0.25f; // strictly higher rate at k = 2
        CHECK(qwen4_nd16_pick_adaptive_k(ptie, 16u, 2u, 1u) == 2u);
    }

    // Calibrated analytic regimes + uniform probability sweep + randomized coordinate-wise monotonicity.
    {
        float p_half[16 * 2]{};
        for (uint32_t i = 0; i < 16; ++i) p_half[i * 2] = 0.5f;
        CHECK(qwen4_nd16_pick_adaptive_k(p_half, 16u, 15u, 3u) == 3u);

        float p_cliff[16 * 2]{};
        for (uint32_t i = 0; i < 16; ++i) p_cliff[i * 2] = 0.90f;
        CHECK(qwen4_nd16_pick_adaptive_k(p_cliff, 16u, 15u, 3u) == 7u); // avoids R>=9 verify cliff unless near-certain

        float p_high[16 * 2]{};
        for (uint32_t i = 0; i < 16; ++i) p_high[i * 2] = 0.998f;
        CHECK(qwen4_nd16_pick_adaptive_k(p_high, 16u, 15u, 3u) == 15u);

        float punif[16 * 2]{};
        uint32_t prev_k = 1u;
        for (int s = 0; s <= 100; ++s) {
            const float p = float(s) / 100.0f;
            for (uint32_t i = 0; i < 16; ++i) punif[i * 2] = p;
            const uint32_t k = qwen4_nd16_pick_adaptive_k(punif, 16u, 15u, 3u);
            CHECK(k >= 3u && k <= 15u);
            CHECK(k >= prev_k);
            prev_k = k;
        }

        std::mt19937_64 rng(0x4E443136ull);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        uint32_t mono_ok = 0u;
        constexpr uint32_t kTrials = 2000u;
        for (uint32_t t = 0; t < kTrials; ++t) {
            const uint32_t bs = 2u + uint32_t(rng() % 15u);    // 2..16
            const uint32_t cap_k = 1u + uint32_t(rng() % 15u); // 1..15
            const uint32_t min_k = 1u + uint32_t(rng() % 8u);  // 1..8
            float pa[16 * 2]{}, pb[16 * 2]{};
            for (uint32_t i = 0; i < 16; ++i) {
                const float a = u01(rng);
                const float b = std::clamp(a + u01(rng) * (1.0f - a), 0.0f, 1.0f);
                pa[i * 2] = a;
                pa[i * 2 + 1] = u01(rng) * (1.0f - a);
                pb[i * 2] = b;
                pb[i * 2 + 1] = u01(rng) * (1.0f - b);
            }
            const uint32_t ka = qwen4_nd16_pick_adaptive_k(pa, bs, cap_k, min_k);
            const uint32_t kb = qwen4_nd16_pick_adaptive_k(pb, bs, cap_k, min_k);
            const uint32_t lo = std::clamp<uint32_t>(min_k, 1u, cap_k);
            const uint32_t hi = std::min<uint32_t>({cap_k, bs - 1u, 15u});
            const uint32_t exp_lo = (hi <= lo) ? hi : lo;
            const bool in_bounds = ka >= exp_lo && ka <= hi && kb >= exp_lo && kb <= hi;
            if (in_bounds && kb >= ka) ++mono_ok;
        }
        std::printf("  [f0] %u / %u adaptive-K trials monotone & bounded\n", mono_ok, kTrials);
        CHECK(mono_ok == kTrials);
    }

    // Smart greedy TreePlan policy (qwen4_nd16_build_greedy_plan).
    {
        int32_t tids[16 * 2]{};
        float tprobs[16 * 2]{};
        for (uint32_t r = 0; r < 16u; ++r) {
            tids[r * 2 + 0] = int32_t(100u + r * 2u);
            tids[r * 2 + 1] = int32_t(100u + r * 2u + 1u);
            tprobs[r * 2 + 0] = 0.75f;
            tprobs[r * 2 + 1] = 0.20f; // >= 0.15f branch_thresh, < 0.28f early floor
        }
        TreePlan p{};
        // k_star <= 7: moderate secondary (0.20 < 0.28) stays strictly linear so verify delegates to p6_verify_step.
        CHECK_OK(qwen4_nd16_build_greedy_plan(42, tids, tprobs, 7u, kMaxTreeBranchPoints, 0.15f, &p));
        CHECK_OK(validate_tree_plan(p));
        CHECK(p.R == 8u && p.is_tree == 0u);

        // k_star <= 7 with late strong branch at r = 3 (0.45 >= 0.28): still linear because r > 2.
        tprobs[3 * 2 + 1] = 0.45f;
        CHECK_OK(qwen4_nd16_build_greedy_plan(42, tids, tprobs, 7u, kMaxTreeBranchPoints, 0.15f, &p));
        CHECK_OK(validate_tree_plan(p));
        CHECK(p.R == 8u && p.is_tree == 0u);

        // k_star <= 7 with strong early branch at r = 1 (0.32 >= 0.28): branches!
        tprobs[1 * 2 + 1] = 0.32f;
        CHECK_OK(qwen4_nd16_build_greedy_plan(42, tids, tprobs, 7u, kMaxTreeBranchPoints, 0.15f, &p));
        CHECK_OK(validate_tree_plan(p));
        CHECK(p.R == 8u && p.is_tree == 1u);

        // max_br == 0 forces linear even with strong early branch.
        CHECK_OK(qwen4_nd16_build_greedy_plan(42, tids, tprobs, 7u, 0u, 0.15f, &p));
        CHECK_OK(validate_tree_plan(p));
        CHECK(p.R == 8u && p.is_tree == 0u);

        // k_star >= 8 uses branch_thresh (0.15f) across rows up to kMaxTreeBranchPoints.
        tprobs[1 * 2 + 1] = 0.20f;
        tprobs[3 * 2 + 1] = 0.20f;
        CHECK_OK(qwen4_nd16_build_greedy_plan(42, tids, tprobs, 12u, kMaxTreeBranchPoints, 0.15f, &p));
        CHECK_OK(validate_tree_plan(p));
        CHECK(p.R == 13u && p.is_tree == 1u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------------------
uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

bool better(float va, uint32_t ia, float vb, uint32_t ib) {
    const bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return !na;
    if (!na && va != vb) return va > vb;
    return ia < ib;
}

struct Gpu {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> s;
    Qwen4Kernels k;
    MetalPipeline prep, p6o, s2, srow, gemv;
    MtpTopkPipelines t4, t2;
    bool ok = false;
    Status run_begin() { return s->begin_frame(); }
    Status commit() {
        uint64_t v = 0;
        Status st = s->commit(&v);
        if (!st.ok()) return st;
        return s->wait_event(v);
    }
};

bool gpu_open(Gpu* g) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    if (!load_qwen4_metallib(*g->dev, EngineConfig{}).ok()) return false;
    if (!g->k.init(*g->dev).ok()) return false;
    if (!MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok()) return false;
    g->ok = g->dev->get_pipeline("qw4_head_q1_prep_x", &g->prep).ok() &&
            g->dev->get_pipeline("qw4_head_q1_rr_p6o_c4_b128_k4_s0", &g->p6o).ok() &&
            g->dev->get_pipeline("qw4_head_q4_argmax_stage2", &g->s2).ok() &&
            g->dev->get_pipeline("qw4_head_q1_scale_row_p6o", &g->srow).ok() &&
            g->dev->get_pipeline("qw4_head_q4_gemv_c4", &g->gemv).ok() && g->t4.init(*g->dev, 2048u, 4u).ok() &&
            g->t2.init(*g->dev, 2048u, 2u).ok();
    return g->ok;
}

struct Tables {
    MetalBuffer q4, q4s, q1, q1s, q1srow, xq, bval, bid, blse, p6o_bv, p6o_bi, out, p6o_out, logits;
    uint32_t V = 0, D = 0, rows = 0;
};

bool tables_alloc(Gpu& g, uint32_t V, uint32_t D, uint32_t rows, Tables* t) {
    t->V = V;
    t->D = D;
    t->rows = rows;
    auto a = [&](uint64_t bytes, MetalBuffer* b) { return g.dev->alloc_shared(std::max<uint64_t>(bytes, 256), 16384, b).ok(); };
    const uint32_t nb = mtp_topk_blocks(V);
    return a(head_q4_bytes(V, D), &t->q4) && a(head_q4_scale_bytes(V, D), &t->q4s) && a(head_q1_bytes(V, D), &t->q1) &&
           a(head_q4_scale_bytes(V, D), &t->q1s) && a(uint64_t(V) * 2u, &t->q1srow) &&
           a(mtp_topk_xq_bytes(D, rows), &t->xq) && a(mtp_topk_blk_bytes(V, 4u, rows), &t->bval) &&
           a(mtp_topk_blk_bytes(V, 4u, rows), &t->bid) && a(mtp_topk_lse_bytes(V, rows), &t->blse) &&
           a(uint64_t(nb) * 4u * rows, &t->p6o_bv) && a(uint64_t(nb) * 4u * rows, &t->p6o_bi) &&
           a(uint64_t(rows) * sizeof(MtpTopkRow), &t->out) && a(uint64_t(rows) * 8u, &t->p6o_out) &&
           a(uint64_t(V) * 4u, &t->logits);
}

void derive_srow(Gpu& g, const Tables& t) {
    const uint32_t vg[2] = {t.V, t.D / 64u};
    const std::array<BufferView, 2> b = {t.q1s.view(), t.q1srow.view()};
    g.s->dispatch_threadgroups(g.srow, (t.V + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, b.data(), 2u, vg, sizeof vg, 0u);
}

// The shipped P6O pick of row r of x -> p6o_out[2 r] (id) / [2 r + 1] (value bits). Uses xq row r as scratch.
void encode_p6o(Gpu& g, const Tables& t, const BufferView& x, uint32_t r) {
    const uint32_t V = t.V, D = t.D, G = D / 64u, nb = mtp_topk_blocks(V);
    struct { uint32_t vocab, d, groups, n_blocks; } p1{V, D, G, 0u};
    const uint64_t xqr = uint64_t(G) * 80u;
    const BufferView xr = x.slice(uint64_t(r) * D * 2u, uint64_t(D) * 2u);
    const BufferView xq = t.xq.view(uint64_t(r) * xqr, xqr);
    const std::array<BufferView, 2> b0 = {xr, xq};
    g.s->dispatch_threadgroups(g.prep, G, 1u, 1u, 32u, 1u, 1u, b0.data(), 2u, &p1, sizeof p1, 0u);
    g.s->stage_barrier();
    p1.n_blocks = nb;
    const BufferView bv = t.p6o_bv.view(uint64_t(r) * nb * 4u, uint64_t(nb) * 4u);
    const BufferView bi = t.p6o_bi.view(uint64_t(r) * nb * 4u, uint64_t(nb) * 4u);
    const std::array<BufferView, 8> b1 = {xq, t.q1.view(), t.q1srow.view(), xr, t.q4.view(), t.q4s.view(), bv, bi};
    g.s->dispatch_threadgroups(g.p6o, nb, 1u, 1u, 256u, 1u, 1u, b1.data(), 8u, &p1, sizeof p1, 0u);
    g.s->stage_barrier();
    const std::array<BufferView, 4> b2 = {bv, bi, t.p6o_out.view(uint64_t(r) * 8u, 4u),
                                          t.p6o_out.view(uint64_t(r) * 8u + 4u, 4u)};
    g.s->dispatch_threadgroups(g.s2, 1u, 1u, 1u, 1024u, 1u, 1u, b2.data(), 4u, &p1, sizeof p1, 0u);
}

MtpTopkArgs topk_args(const Tables& t, const BufferView& x, uint32_t rows, uint32_t nr, const BufferView& out) {
    MtpTopkArgs a{};
    a.x = x;
    a.q1 = t.q1.view();
    a.q1_row_scales = t.q1srow.view();
    a.q4 = t.q4.view();
    a.q4_scales = t.q4s.view();
    a.xq = t.xq.view();
    a.blk_val = t.bval.view();
    a.blk_id = t.bid.view();
    a.blk_lse = t.blse.view();
    a.out = out;
    a.vocab = t.V;
    a.rows = rows;
    a.nr = nr;
    return a;
}

void section_topk_kernel(Gpu& g) {
    std::printf("[f] topk_kernel: qw4_head_q1_rr_topk_p6q (D = 2048) vs p6o pick and full Q4 logits\n");
    const uint32_t V = 32768u + 77u, D = 2048u, ROWS = 4u;
    Tables t;
    MetalBuffer w, xs, outs;
    const uint32_t NP = 192u, NR = 48u, NX = NP + NR + 1u;  // planted + random + all-NaN
    if (!tables_alloc(g, V, D, ROWS, &t) || !g.dev->alloc_shared(uint64_t(V) * D * 2u, 16384, &w).ok() ||
        !g.dev->alloc_shared(uint64_t(NX + 4u) * D * 2u, 16384, &xs).ok() ||
        !g.dev->alloc_shared(uint64_t(16u) * sizeof(MtpTopkRow), 16384, &outs).ok()) {
        CHECK(false);
        return;
    }
    std::mt19937_64 rng(0x50365131ull);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto* wb = static_cast<uint16_t*>(w.host_ptr);
    for (uint32_t n = 0; n < V; ++n) {
        const float rs = 0.02f * (0.6f + 0.8f * float(n % 13u) / 12.0f);
        for (uint32_t c = 0; c < D; ++c) wb[uint64_t(n) * D + c] = f2bf(nd(rng) * rs * ((c % 128u) < 8u ? 2.5f : 1.0f));
    }
    auto* xb = static_cast<uint16_t*>(xs.host_ptr);
    for (uint32_t i = 0; i < NX; ++i) {
        std::vector<float> x(D);
        for (uint32_t c = 0; c < D; ++c) x[c] = nd(rng);
        if (i < NP) {
            // 4 planted winners with logits ~ A * {1, 0.9, 0.8, 0.7} (A in [12, 16]) above the ~N(0, 1) background.
            const float A = 12.0f + 4.0f * float(i % 9u) / 8.0f;
            const float cs[4] = {1.0f, 0.9f, 0.8f, 0.7f};
            uint32_t tt[4];
            for (int k = 0; k < 4; ++k) {
                bool dup = true;
                while (dup) {
                    tt[k] = uint32_t(rng() % V);
                    dup = false;
                    for (int j = 0; j < k; ++j) dup = dup || tt[j] == tt[k];
                }
                double nrm = 0.0;
                for (uint32_t c = 0; c < D; ++c) {
                    const double v = bf2f(wb[uint64_t(tt[k]) * D + c]);
                    nrm += v * v;
                }
                const float sc = float(double(A * cs[k]) / std::max(nrm, 1e-12));
                for (uint32_t c = 0; c < D; ++c) x[c] += sc * bf2f(wb[uint64_t(tt[k]) * D + c]);
            }
        }
        for (uint32_t c = 0; c < D; ++c) xb[uint64_t(i) * D + c] = (i == NX - 1u) ? uint16_t(0x7FC0u) : f2bf(x[c]);
    }
    CHECK_OK(g.run_begin());
    HeadQ4QuantArgs q4a{w.view(), t.q4.view(), t.q4s.view(), V, D};
    CHECK_OK(g.k.head_quantize_q4_g64(*g.s, q4a));
    HeadQ1QuantArgs q1a{w.view(), t.q1.view(), t.q1s.view(), V, D};
    CHECK_OK(g.k.head_quantize_q1_g64(*g.s, q1a));
    g.s->stage_barrier();
    derive_srow(g, t);
    CHECK_OK(g.commit());

    uint32_t p6o_bits = 0, top4_exact = 0, top4_set = 0, val_bits = 0, val_close = 0, vals = 0, sane = 0;
    uint32_t rnd_top1 = 0, rnd_top4 = 0, b2_bits = 0;
    double dp_sum = 0.0, dp_max = 0.0, dcum_sum = 0.0;
    const auto* lg = static_cast<const float*>(t.logits.host_ptr);
    const auto* o = static_cast<const MtpTopkRow*>(t.out.host_ptr);
    const auto* po = static_cast<const uint32_t*>(t.p6o_out.host_ptr);
    for (uint32_t i = 0; i < NX; ++i) {
        const BufferView x = xs.view(uint64_t(i) * D * 2u, uint64_t(D) * 2u);
        CHECK_OK(g.run_begin());
        // Full Q4-g64 logits (1 row).
        const Qw4HeadQ4Params gp{V, D, D / 64u, 1u};
        const std::array<BufferView, 4> gb = {x, t.q4.view(), t.q4s.view(), t.logits.view()};
        g.s->dispatch_threadgroups(g.gemv, (V + 31u) / 32u, 1u, 1u, 256u, 1u, 1u, gb.data(), 4u, &gp, sizeof gp, 0u);
        g.s->stage_barrier();
        encode_p6o(g, t, x, 0u);
        g.s->stage_barrier();
        CHECK_OK(encode_mtp_topk(*g.s, g.t4, topk_args(t, x, 1u, 1u, t.out.view(0, sizeof(MtpTopkRow)))));
        g.s->stage_barrier();
        CHECK_OK(encode_mtp_topk(*g.s, g.t2, topk_args(t, x, 1u, 1u, outs.view(0, sizeof(MtpTopkRow)))));
        CHECK_OK(g.commit());
        const MtpTopkRow r = o[0];
        const MtpTopkRow r2 = static_cast<const MtpTopkRow*>(outs.host_ptr)[0];
        p6o_bits += (r.ids[0] != po[0] || fbits(r.logits[0]) != po[1]) ? 1u : 0u;
        b2_bits += (r2.ids[0] != r.ids[0] || r2.ids[1] != r.ids[1] || fbits(r2.logits[0]) != fbits(r.logits[0]) ||
                    fbits(r2.logits[1]) != fbits(r.logits[1]))
                       ? 1u
                       : 0u;
        if (i == NX - 1u) {  // all-NaN activation
            std::printf("  [f] all-NaN x: id %u (p6o %u) probs {%g %g %g %g} cum %g\n", r.ids[0], po[0], r.probs[0],
                        r.probs[1], r.probs[2], r.probs[3], r.cum_mass);
            CHECK(r.ids[0] == po[0] && r.cum_mass == 0.0f && r.probs[0] == 0.0f);
            continue;
        }
        // CPU top-4 of the full Q4 logits.
        std::vector<uint32_t> idx(V);
        for (uint32_t n = 0; n < V; ++n) idx[n] = n;
        std::partial_sort(idx.begin(), idx.begin() + 4, idx.end(),
                          [&](uint32_t a, uint32_t b) { return better(lg[a], a, lg[b], b); });
        bool exact = true, set = true;
        for (int k = 0; k < 4; ++k) {
            exact = exact && r.ids[k] == idx[k];
            bool in = false;
            for (int j = 0; j < 4; ++j) in = in || r.ids[j] == idx[k];
            set = set && in;
            if (r.ids[k] < V) {
                ++vals;
                const float ref = lg[r.ids[k]];
                val_bits += fbits(ref) == fbits(r.logits[k]) ? 1u : 0u;
                val_close += std::fabs(ref - r.logits[k]) <= 1e-5f * std::max(1.0f, std::fabs(ref)) ? 1u : 0u;
            }
        }
        // Exact softmax of the full Q4 logits.
        double mx = -1e300;
        for (uint32_t n = 0; n < V; ++n) mx = std::max(mx, double(lg[n]));
        double z = 0.0;
        for (uint32_t n = 0; n < V; ++n) z += std::exp(double(lg[n]) - mx);
        double pe[4], cume = 0.0;
        for (int k = 0; k < 4; ++k) {
            pe[k] = r.ids[k] < V ? std::exp(double(lg[r.ids[k]]) - mx) / z : 0.0;
            cume += pe[k];
        }
        bool ok_s = r.cum_mass >= 0.0f && r.cum_mass <= 1.0001f && std::isfinite(r.lse);
        for (int k = 0; k < 4; ++k) {
            ok_s = ok_s && r.probs[k] >= 0.0f && r.probs[k] <= 1.0001f;
            if (k > 0) ok_s = ok_s && r.probs[k] <= r.probs[k - 1] * (1.0f + 1e-5f) && !better(r.logits[k], r.ids[k], r.logits[k - 1], r.ids[k - 1]);
        }
        ok_s = ok_s && std::fabs(r.margin - (r.logits[0] - r.logits[1])) <= 1e-6f * std::max(1.0f, std::fabs(r.margin));
        sane += ok_s ? 1u : 0u;
        if (i < NP) {
            top4_exact += exact ? 1u : 0u;
            top4_set += set ? 1u : 0u;
            const double dp = std::fabs(double(r.probs[0]) - pe[0]);
            dp_sum += dp;
            dp_max = std::max(dp_max, dp);
            dcum_sum += std::fabs(double(r.cum_mass) - cume);
        } else {
            rnd_top1 += r.ids[0] == idx[0] ? 1u : 0u;
            rnd_top4 += set ? 1u : 0u;
        }
    }
    const uint32_t NV = NX - 1u;
    std::printf("  [f] slot 0 vs p6o pick (id + value bits): %u / %u differ | B = 2 vs B = 4 top-2: %u differ\n", p6o_bits,
                NX, b2_bits);
    std::printf("  [f] planted (V = %u): top-4 ids+order exact %u / %u (%.2f%%), top-4 set %u / %u | logits == full Q4: "
                "bitwise %u / %u, |rel| <= 1e-5 %u / %u\n",
                V, top4_exact, NP, 100.0 * top4_exact / NP, top4_set, NP, val_bits, vals, val_close, vals);
    std::printf("  [f] random logits: top-1 == full Q4 %u / %u, top-4 set %u / %u | sanity %u / %u\n", rnd_top1, NR,
                rnd_top4, NR, sane, NV);
    std::printf("  [f] p1 estimate vs exact full-vocab softmax (planted): mean |dp| %.4f, max %.4f; mean |dcum| %.4f\n",
                dp_sum / NP, dp_max, dcum_sum / NP);
    CHECK(p6o_bits == 0u);
    CHECK(b2_bits == 0u);
    CHECK(top4_exact * 100u >= NP * 99u);
    CHECK(val_close == vals);
    CHECK(sane == NV);
    CHECK(dp_sum / NP < 0.10);

    // Rows-batched passes (NR = 2 / 4, rows = 3 / 4) are bitwise the per-row NR = 1 results.
    {
        const uint32_t base = 3u;  // rows base..base+3 of xs (planted)
        const BufferView x4 = xs.view(uint64_t(base) * D * 2u, uint64_t(4u) * D * 2u);
        std::vector<MtpTopkRow> ref(4);
        for (uint32_t r = 0; r < 4; ++r) {
            CHECK_OK(g.run_begin());
            CHECK_OK(encode_mtp_topk(*g.s, g.t4, topk_args(t, xs.view(uint64_t(base + r) * D * 2u, uint64_t(D) * 2u), 1u,
                                                         1u, t.out.view(0, sizeof(MtpTopkRow)))));
            CHECK_OK(g.commit());
            ref[r] = o[0];
        }
        struct Case {
            uint32_t rows, nr;
        };
        uint32_t diff = 0;
        for (const Case c : {Case{4u, 1u}, Case{4u, 2u}, Case{3u, 1u}, Case{2u, 2u}, Case{3u, 2u}, Case{4u, 0u}}) {
            std::memset(t.out.host_ptr, 0xA5, t.out.size);
            CHECK_OK(g.run_begin());
            CHECK_OK(encode_mtp_topk(*g.s, g.t4, topk_args(t, x4, c.rows, c.nr, t.out.view())));
            CHECK_OK(g.commit());
            for (uint32_t r = 0; r < c.rows; ++r) diff += std::memcmp(&o[r], &ref[r], sizeof(MtpTopkRow)) != 0 ? 1u : 0u;
        }
        std::printf("  [f] rows-batched (rows 2..4, NR 1 / 2 / auto) vs per-row: %u rows differ (bitwise)\n", diff);
        CHECK(diff == 0u);
    }
    // Argument validation.
    {
        MtpTopkArgs bad = topk_args(t, xs.view(0, uint64_t(D) * 2u), 2u, 1u, t.out.view());
        CHECK(!encode_mtp_topk(*g.s, g.t4, bad).ok());  // x too small for 2 rows
        CHECK(!encode_mtp_topk(*g.s, g.t4, topk_args(t, xs.view(0, uint64_t(D) * 2u), 1u, 4u, t.out.view())).ok());
        MtpTopkPipelines none;
        CHECK(!encode_mtp_topk(*g.s, none, topk_args(t, xs.view(0, uint64_t(D) * 2u), 1u, 1u, t.out.view())).ok());
        CHECK(!none.init(*g.dev, 768u, 4u).ok());
    }
}

// ---------------------------------------------------------------------------------------------------------
// g. paired ABBA bench (DYNAMO_QWEN4_P6Q_BENCH=1)
// ---------------------------------------------------------------------------------------------------------
void section_bench(Gpu& g) {
    const char* be = std::getenv("DYNAMO_QWEN4_P6Q_BENCH");
    if (be == nullptr || be[0] != '1') {
        std::printf("[g] bench: SKIP (set DYNAMO_QWEN4_P6Q_BENCH=1)\n");
        return;
    }
    const uint32_t V = 248320u, D = 2048u, frames_picks = 6u, cycles = 9u;
    std::printf("[g] bench: paired ABBA, V = %u, D = %u, %u cycles (cycle 0 dropped), %u picks / frame\n", V, D, cycles,
                frames_picks);
    Tables t;
    MetalBuffer xs;
    if (!tables_alloc(g, V, D, 4u, &t) || !g.dev->alloc_shared(uint64_t(4u) * D * 2u, 16384, &xs).ok()) {
        CHECK(false);
        return;
    }
    std::mt19937_64 rng(0xB3A1ull);
    auto fill = [&](const MetalBuffer& b) {
        auto* p = static_cast<uint64_t*>(b.host_ptr);
        for (uint64_t i = 0; i < b.size / 8u; ++i) p[i] = rng();
    };
    fill(t.q4);
    fill(t.q1);
    for (const MetalBuffer* b : {&t.q4s, &t.q1s}) {
        auto* h = static_cast<uint16_t*>(b->host_ptr);
        for (uint64_t i = 0; i < b->size / 2u; ++i) h[i] = uint16_t(0x2000u + (rng() % 0x0800u));
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto* xb = static_cast<uint16_t*>(xs.host_ptr);
    for (uint64_t i = 0; i < uint64_t(4u) * D; ++i) xb[i] = f2bf(nd(rng));
    CHECK_OK(g.run_begin());
    derive_srow(g, t);
    CHECK_OK(g.commit());
    // One "pick" = `rows` activation rows: p6o runs rows separate single-row picks, p6q one rows-batched pass.
    // nr == 0: arm A (rows sequential p6o picks, each prep | rr | stage2); else arm B with that NR (B = 4), or the
    // B = 2 pipeline when nr == 9.
    auto frame = [&](uint32_t nr, uint32_t rows) -> double {
        if (!g.run_begin().ok()) return 0.0;
        for (uint32_t j = 0; j < frames_picks; ++j) {
            if (nr != 0u) {
                const MtpTopkPipelines& pp = nr == 9u ? g.t2 : g.t4;
                (void)encode_mtp_topk(*g.s, pp, topk_args(t, xs.view(0, uint64_t(rows) * D * 2u), rows, nr == 9u ? 1u : nr,
                                                          t.out.view()));
            } else {
                for (uint32_t r = 0; r < rows; ++r) encode_p6o(g, t, xs.view(), r);
            }
            g.s->stage_barrier();
        }
        if (!g.commit().ok()) return 0.0;
        return g.s->last_gpu_duration_us() / double(frames_picks);
    };
    struct Case {
        uint32_t rows, nr;
    };
    for (const Case cs : {Case{1u, 1u}, Case{1u, 9u}, Case{2u, 1u}, Case{2u, 2u}, Case{3u, 1u}, Case{4u, 1u},
                          Case{4u, 2u}}) {
        double sa = 0.0, sb = 0.0;
        uint32_t n = 0;
        for (uint32_t c = 0; c < cycles; ++c) {
            const double a1 = frame(0u, cs.rows), b1 = frame(cs.nr, cs.rows), b2 = frame(cs.nr, cs.rows),
                         a2 = frame(0u, cs.rows);
            if (c == 0) continue;
            sa += a1 + a2;
            sb += b1 + b2;
            n += 2u;
        }
        std::printf("    rows %u: A %u x p6o pick (c4_b128_k4_s0) %8.1f us | B p6q %s NR %u %8.1f us | B/A %.3fx "
                    "(%.1f us per row)\n",
                    cs.rows, cs.rows, sa / n, cs.nr == 9u ? "top-2" : "top-4", cs.nr == 9u ? 1u : cs.nr, sb / n,
                    (sb / n) / (sa / n), sb / n / cs.rows);
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") != 0) std::fprintf(stderr, "test_qwen4_mtp_tree: ignoring %s\n", argv[i]);
    }
    const auto t0 = std::chrono::steady_clock::now();
    section_level_order();
    section_planner_props();
    section_rollback_env();
    section_greedy_parity();
    section_mode_b_chi2();
    section_litetree_props();
    section_nd16_adaptive_k();
    section_p6t_spec_mode();
    {
        Gpu g;
        if (!gpu_open(&g)) {
            std::printf("[f] topk_kernel: SKIP (no Metal 4 device / qwen4.metallib / P6Q pipelines)\n");
        } else {
            section_topk_kernel(g);
            section_bench(g);
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_qwen4_mtp_tree: %d checks, %d failures (%.2f s)\n", g_checks, g_fail, secs);
    return g_fail == 0 ? 0 : 1;
}

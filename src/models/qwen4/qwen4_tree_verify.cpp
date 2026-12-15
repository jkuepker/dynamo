// src/models/qwen4/qwen4_tree_verify.cpp — Phase D (spec §4.4): R <= 16 tree verify validation, greedy T = 0
// parity, and exact zero-bias multi-branch Mode B recursive rejection sampling (RRS).

#include "qwen4_tree_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status invalid(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }
inline bool bad_prob(float x) noexcept { return !(x >= 0.0f) || !std::isfinite(x); }

} // namespace

Status validate_tree_plan(const TreePlan& plan) {
    if (plan.R == 0u || plan.R > kMaxTreeRows) {
        return invalid("tree_plan: R must be in [1, kMaxTreeRows]");
    }
    if (plan.parent[0] != -1) {
        return invalid("tree_plan: root node 0 must have parent == -1");
    }
    if (plan.depth[0] != 0u) {
        return invalid("tree_plan: root node 0 must have depth == 0");
    }
    if (plan.ancestor_mask[0] != 1u) {
        return invalid("tree_plan: root node 0 must have ancestor_mask == 1");
    }

    uint32_t expected_children[kMaxTreeRows] = {};
    for (uint32_t i = 1u; i < plan.R; ++i) {
        const int32_t p = plan.parent[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) {
            return invalid("tree_plan: parent must satisfy 0 <= parent[i] < i (DFS preorder)");
        }
        if (plan.depth[i] != plan.depth[p] + 1u) {
            return invalid("tree_plan: depth[i] != depth[parent[i]] + 1");
        }
        if (plan.depth[i] >= kMaxTreeRows) {
            return invalid("tree_plan: depth exceeds kMaxTreeRows - 1");
        }
        // In DFS preorder indexed 0..R-1, node i immediately follows either its parent p (first child) or
        // the end of a previous child subtree rooted at p — so p must be a strict ancestor of (i - 1).
        if (i > 1u && static_cast<uint32_t>(p) != i - 1u) {
            if ((plan.ancestor_mask[i - 1u] & (1u << static_cast<uint32_t>(p))) == 0u) {
                return invalid("tree_plan: nodes are not in valid DFS preorder");
            }
        }
        const uint32_t expected_mask = plan.ancestor_mask[p] | (1u << i);
        if (plan.ancestor_mask[i] != expected_mask) {
            return invalid("tree_plan: ancestor_mask mismatch");
        }
        expected_children[p] += 1u;
    }

    uint32_t branch_points = 0u;
    for (uint32_t u = 0u; u < plan.R; ++u) {
        if (plan.child_count[u] != expected_children[u]) {
            return invalid("tree_plan: child_count mismatch");
        }
        if (plan.child_count[u] > 1u) {
            ++branch_points;
        }
        uint32_t cursor = 0u;
        for (uint32_t v = u + 1u; v < plan.R; ++v) {
            if (static_cast<uint32_t>(plan.parent[v]) == u) {
                if (cursor >= plan.child_count[u] || plan.children[u][cursor] != v) {
                    return invalid("tree_plan: children array inconsistent with parent[]");
                }
                ++cursor;
            }
        }
        if (cursor != plan.child_count[u]) {
            return invalid("tree_plan: incomplete children array");
        }
    }
    if (branch_points > kMaxTreeBranchPoints) {
        return invalid("tree_plan: branch points exceed kMaxTreeBranchPoints (3)");
    }
    if (plan.trunk_leaf >= plan.R) {
        return invalid("tree_plan: trunk_leaf out of range");
    }
    return Status::Ok();
}

Status build_tree_plan_linear(const int32_t* tokens, uint32_t R, TreePlan* out) {
    if (out == nullptr || tokens == nullptr) return invalid("build_tree_plan_linear: null pointer");
    if (R == 0u || R > kMaxTreeRows) return invalid("build_tree_plan_linear: R out of range");
    *out = TreePlan{};
    out->R = R;
    out->trunk_leaf = R - 1u;
    out->is_tree = 0u;
    for (uint32_t i = 0u; i < R; ++i) {
        out->token_ids[i] = tokens[i];
        out->parent[i] = (i == 0u) ? int8_t(-1) : static_cast<int8_t>(i - 1u);
        out->depth[i] = i;
        out->ancestor_mask[i] = (i == 0u) ? 1u : (out->ancestor_mask[i - 1u] | (1u << i));
        if (i + 1u < R) {
            out->child_count[i] = 1u;
            out->children[i][0] = static_cast<uint8_t>(i + 1u);
        }
    }
    return Status::Ok();
}

Status build_tree_plan_branched(const int32_t* tokens, const int8_t* parents, uint32_t R, TreePlan* out) {
    if (out == nullptr || tokens == nullptr || parents == nullptr) {
        return invalid("build_tree_plan_branched: null pointer");
    }
    if (R == 0u || R > kMaxTreeRows) return invalid("build_tree_plan_branched: R out of range");
    if (parents[0] != -1) return invalid("build_tree_plan_branched: parents[0] must be -1");

    *out = TreePlan{};
    out->R = R;
    out->token_ids[0] = tokens[0];
    out->parent[0] = -1;
    out->depth[0] = 0u;
    out->ancestor_mask[0] = 1u;

    for (uint32_t i = 1u; i < R; ++i) {
        const int32_t p = parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) {
            return invalid("build_tree_plan_branched: invalid parent index");
        }
        out->token_ids[i] = tokens[i];
        out->parent[i] = static_cast<int8_t>(p);
        out->depth[i] = out->depth[p] + 1u;
        out->ancestor_mask[i] = out->ancestor_mask[p] | (1u << i);
        const uint32_t cidx = out->child_count[p];
        if (cidx >= kMaxTreeRows) return invalid("build_tree_plan_branched: too many children");
        out->children[p][cidx] = static_cast<uint8_t>(i);
        out->child_count[p] = cidx + 1u;
    }

    uint32_t best_leaf = 0u;
    bool has_branch = false;
    for (uint32_t u = 0u; u < R; ++u) {
        if (out->child_count[u] > 1u) has_branch = true;
        if (out->child_count[u] == 0u && out->depth[u] > out->depth[best_leaf]) {
            best_leaf = u;
        }
    }
    out->trunk_leaf = best_leaf;
    out->is_tree = has_branch ? 1u : 0u;
    return validate_tree_plan(*out);
}

Status build_tree_plan_from_level_order(const int32_t* tokens, const int8_t* parents_lo, const float* cond_probs,
                                        uint32_t R, TreePlan* out, uint8_t* plan_index) {
    if (out == nullptr || tokens == nullptr || parents_lo == nullptr) {
        return invalid("build_tree_plan_from_level_order: null pointer");
    }
    if (R == 0u || R > kMaxTreeRows) return invalid("build_tree_plan_from_level_order: R out of range");
    if (parents_lo[0] != -1) return invalid("build_tree_plan_from_level_order: parents_lo[0] must be -1");
    uint8_t kids[kMaxTreeRows][kMaxTreeRows] = {};
    uint32_t nkids[kMaxTreeRows] = {};
    for (uint32_t i = 1u; i < R; ++i) {
        const int32_t p = parents_lo[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) {
            return invalid("build_tree_plan_from_level_order: parents_lo[i] must satisfy 0 <= p < i");
        }
        kids[p][nkids[p]++] = static_cast<uint8_t>(i);
    }
    // Iterative DFS preorder, children in ascending input index (push in reverse).
    int32_t toks[kMaxTreeRows] = {};
    int8_t pars[kMaxTreeRows] = {};
    uint8_t perm[kMaxTreeRows] = {};
    uint8_t stack[kMaxTreeRows] = {};
    uint32_t sp = 0u, n = 0u;
    stack[sp++] = 0u;
    while (sp > 0u) {
        const uint32_t u = stack[--sp];
        perm[u] = static_cast<uint8_t>(n);
        toks[n] = tokens[u];
        pars[n] = (u == 0u) ? int8_t(-1) : static_cast<int8_t>(perm[static_cast<uint32_t>(parents_lo[u])]);
        ++n;
        for (uint32_t j = nkids[u]; j > 0u; --j) stack[sp++] = kids[u][j - 1u];
    }
    if (n != R) return invalid("build_tree_plan_from_level_order: disconnected tree");
    if (Status s = build_tree_plan_branched(toks, pars, R, out); !s.ok()) return s;
    for (uint32_t i = 0u; i < R; ++i) {
        out->node_probs[perm[i]] = (cond_probs != nullptr && i > 0u) ? cond_probs[i] : (i == 0u ? 1.0f : 0.0f);
        if (plan_index != nullptr) plan_index[i] = perm[i];
    }
    return Status::Ok();
}

uint32_t tree_plan_level_order(const TreePlan& plan, uint8_t order[kMaxTreeRows],
                               uint32_t level_start[kMaxTreeRows + 1]) {
    if (!validate_tree_plan(plan).ok()) return 0u;
    uint32_t max_d = 0u;
    for (uint32_t u = 0u; u < plan.R; ++u) max_d = std::max(max_d, plan.depth[u]);
    uint32_t n = 0u;
    for (uint32_t d = 0u; d <= max_d; ++d) {
        level_start[d] = n;
        for (uint32_t u = 0u; u < plan.R; ++u) {
            if (plan.depth[u] == d) order[n++] = static_cast<uint8_t>(u);
        }
    }
    level_start[max_d + 1u] = n;
    return max_d + 1u;
}

uint32_t tree_plan_path(const TreePlan& plan, uint32_t u, uint8_t path[kMaxTreeRows]) {
    if (u >= plan.R || plan.R > kMaxTreeRows) return 0u;
    const uint32_t len = plan.depth[u] + 1u;
    if (len > kMaxTreeRows) return 0u;
    uint32_t v = u;
    for (uint32_t i = len; i > 0u; --i) {
        path[i - 1u] = static_cast<uint8_t>(v);
        if (i > 1u) {
            if (plan.parent[v] < 0) return 0u;
            v = static_cast<uint32_t>(plan.parent[v]);
        }
    }
    return path[0] == 0u ? len : 0u;
}

double tree_plan_expected_accepted(const TreePlan& plan) {
    if (plan.R == 0u || plan.R > kMaxTreeRows) return 0.0;
    double pp[kMaxTreeRows] = {};
    pp[0] = 1.0;
    double e = 0.0;
    for (uint32_t u = 1u; u < plan.R; ++u) {
        const int32_t p = plan.parent[u];
        if (p < 0 || static_cast<uint32_t>(p) >= u) return 0.0;
        const double c = std::isfinite(plan.node_probs[u]) ? std::clamp(double(plan.node_probs[u]), 0.0, 1.0) : 0.0;
        pp[u] = pp[p] * c;
        e += pp[u];
    }
    return e;
}

Status tree_verify_greedy(const TreePlan& plan, const int32_t* target_argmax, uint32_t V, TreeVerifyOutcome* out) {
    if (out == nullptr || target_argmax == nullptr || V == 0u) {
        return invalid("tree_verify_greedy: null pointer or empty vocab");
    }
    if (Status s = validate_tree_plan(plan); !s.ok()) return s;

    *out = TreeVerifyOutcome{};
    uint32_t u = 0u;
    out->accepted_nodes[0] = 0u;
    uint32_t clen = 1u;
    uint32_t elen = 0u;

    while (true) {
        const int32_t next_tok = target_argmax[u];
        if (next_tok < 0 || static_cast<uint32_t>(next_tok) >= V) {
            return invalid("tree_verify_greedy: target argmax out of vocabulary bounds");
        }
        int32_t matched_child = -1;
        for (uint32_t j = 0u; j < plan.child_count[u]; ++j) {
            const uint32_t c = plan.children[u][j];
            if (plan.token_ids[c] == next_tok) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        out->emitted_tokens[elen++] = next_tok;
        if (matched_child < 0) {
            break;
        }
        u = static_cast<uint32_t>(matched_child);
        out->accepted_nodes[clen++] = u;
    }

    out->chain_len = clen;
    out->emitted_count = elen;
    out->used_trunk_fast_flip = (u == plan.trunk_leaf);
    return Status::Ok();
}

double tree_mode_b_uniform(uint64_t seed, uint32_t abs_pos, uint32_t node_id, ModeBPurpose purpose,
                           uint32_t child_idx) noexcept {
    Philox4 ctr{};
    ctr.v[0] = abs_pos;
    ctr.v[1] = node_id;
    ctr.v[2] = static_cast<uint32_t>(purpose);
    ctr.v[3] = child_idx;
    const Philox4 r = philox4x32_10(ctr, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint64_t a = r.v[0] >> 5;
    const uint64_t b = r.v[1] >> 6;
    return double((a << 26) | b) * 0x1p-53;
}

Status tree_verify_mode_b_rrs(const TreePlan& plan, const float* p_rows, uint32_t V, const DraftQ* q_nodes,
                              uint64_t seed, uint32_t pos0, std::vector<float>* scratch, TreeVerifyOutcome* out) {
    if (out == nullptr || p_rows == nullptr || q_nodes == nullptr || scratch == nullptr || V == 0u) {
        return invalid("tree_verify_mode_b_rrs: null argument or empty vocab");
    }
    if (Status s = validate_tree_plan(plan); !s.ok()) return s;

    // Validate all internal nodes' draft distributions and distinct child support up front before sampling.
    for (uint32_t u = 0u; u < plan.R; ++u) {
        const uint32_t m = plan.child_count[u];
        if (m == 0u) continue;
        const DraftQ& qu = q_nodes[u];
        if (qu.kind == DraftQ::Kind::PointMass && m > 1u) {
            return invalid("tree_verify_mode_b_rrs: PointMass cannot have multiple distinct children");
        }
        if (qu.kind == DraftQ::Kind::Dense && qu.dense == nullptr) {
            return invalid("tree_verify_mode_b_rrs: null dense q");
        }
        if (qu.kind == DraftQ::Kind::Sparse) {
            if (qu.cand_ids == nullptr || qu.cand_probs == nullptr) {
                return Status::Err(ErrorCode::Unsupported,
                                   "tree_mode_b: sparse q requires retained candidate ids/probs");
            }
            if (qu.n_cand == 0u || qu.n_cand > V) return invalid("tree_verify_mode_b_rrs: sparse n_cand invalid");
        }
        for (uint32_t j = 0u; j < m; ++j) {
            const uint32_t c = plan.children[u][j];
            const int32_t d = plan.token_ids[c];
            if (d < 0 || static_cast<uint32_t>(d) >= V) {
                return invalid("tree_verify_mode_b_rrs: child token id out of range");
            }
            for (uint32_t e = 0u; e < j; ++e) {
                if (plan.token_ids[plan.children[u][e]] == d) {
                    return invalid("tree_verify_mode_b_rrs: duplicate child token under same parent");
                }
            }
            const float qd = draft_q_prob(qu, d, V);
            if (!(qd > 0.0f) || !std::isfinite(qd)) {
                return invalid("tree_verify_mode_b_rrs: child draft token not in positive support of q");
            }
        }
    }

    if (scratch->size() < size_t(V) * 2u) {
        scratch->resize(size_t(V) * 2u);
    }
    float* p_res = scratch->data();
    float* q_cur = scratch->data() + V;

    *out = TreeVerifyOutcome{};
    uint32_t u = 0u;
    out->accepted_nodes[0] = 0u;
    uint32_t clen = 1u;
    uint32_t elen = 0u;

    while (true) {
        const uint32_t abs_pos = pos0 + plan.depth[u] + 1u;
        const float* pu = p_rows + size_t(u) * V;
        const uint32_t m = plan.child_count[u];
        if (m == 0u) {
            double psum = 0.0;
            for (uint32_t i = 0u; i < V; ++i) {
                if (bad_prob(pu[i])) return invalid("tree_verify_mode_b_rrs: invalid target probability");
                psum += double(pu[i]);
            }
            if (!(psum > 0.0)) return invalid("tree_verify_mode_b_rrs: zero target probability sum at leaf");
            const double ub = tree_mode_b_uniform(seed, abs_pos, u, ModeBPurpose::Bonus, 0u);
            const int32_t tok = sample_ascending(pu, V, psum, ub);
            if (tok < 0) return invalid("tree_verify_mode_b_rrs: bonus sample failed");
            out->emitted_tokens[elen++] = tok;
            break;
        }

        // Copy p_u and normalize q_u into scratch buffers; iteratively thin q^{(j)} without replacement and
        // update p_res <- norm(max(0, p_res - q^{(j)})) across rejected siblings.
        double psum = 0.0;
        for (uint32_t i = 0u; i < V; ++i) {
            if (bad_prob(pu[i])) return invalid("tree_verify_mode_b_rrs: invalid target probability");
            p_res[i] = pu[i];
            psum += double(pu[i]);
        }
        if (!(psum > 0.0)) return invalid("tree_verify_mode_b_rrs: zero target probability sum");
        if (std::abs(psum - 1.0) > 1e-12) {
            const float inv = static_cast<float>(1.0 / psum);
            for (uint32_t i = 0u; i < V; ++i) p_res[i] *= inv;
        }

        const DraftQ& qu = q_nodes[u];
        std::fill(q_cur, q_cur + V, 0.0f);
        double qsum = 0.0;
        if (qu.kind == DraftQ::Kind::PointMass) {
            const int32_t d0 = plan.token_ids[plan.children[u][0]];
            q_cur[d0] = 1.0f;
            qsum = 1.0;
        } else if (qu.kind == DraftQ::Kind::Dense) {
            for (uint32_t i = 0u; i < V; ++i) {
                const float qv = qu.dense[i];
                if (bad_prob(qv)) return invalid("tree_verify_mode_b_rrs: invalid dense q");
                q_cur[i] = qv;
                qsum += double(qv);
            }
        } else {
            for (uint32_t c = 0u; c < qu.n_cand; ++c) {
                const int32_t id = qu.cand_ids[c];
                if (id < 0 || static_cast<uint32_t>(id) >= V || bad_prob(qu.cand_probs[c])) {
                    return invalid("tree_verify_mode_b_rrs: invalid sparse q");
                }
                q_cur[id] = qu.cand_probs[c];
                qsum += double(qu.cand_probs[c]);
            }
        }
        if (!(qsum > 0.0)) return invalid("tree_verify_mode_b_rrs: zero draft distribution mass");

        int32_t accepted_child = -1;
        for (uint32_t j = 0u; j < m; ++j) {
            const uint32_t c = plan.children[u][j];
            const int32_t d = plan.token_ids[c];
            if (!(qsum > 0.0) || !(q_cur[d] > 0.0f)) {
                return invalid("tree_verify_mode_b_rrs: depleted q support for sibling");
            }
            const double qd = double(q_cur[d]) / qsum;
            const double pd = double(p_res[d]);
            const double ratio = std::min(1.0, pd / qd);
            const double ua = tree_mode_b_uniform(seed, abs_pos, u, ModeBPurpose::Accept, j);
            if (ua < ratio) {
                accepted_child = static_cast<int32_t>(c);
                out->emitted_tokens[elen++] = d;
                out->accepted_nodes[clen++] = c;
                u = c;
                break;
            }

            // Reject c: update p_res <- norm(max(0, p_res - q^{(j)})) and remove d from q for sibling j+1.
            const double inv_q = 1.0 / qsum;
            double rsum = 0.0;
            for (uint32_t i = 0u; i < V; ++i) {
                const double sub = double(q_cur[i]) * inv_q;
                const double diff = double(p_res[i]) - sub;
                const float r = (diff > 0.0) ? static_cast<float>(diff) : 0.0f;
                p_res[i] = r;
                rsum += double(r);
            }
            if (!(rsum > 0.0)) {
                // Degenerate residual fallback: sample from the pre-update residual mass uniformly over positive p_res.
                p_res[d] = 0.0f;
                rsum = 0.0;
                for (uint32_t i = 0u; i < V; ++i) rsum += double(p_res[i]);
            }
            if (rsum > 0.0) {
                const float inv_r = static_cast<float>(1.0 / rsum);
                for (uint32_t i = 0u; i < V; ++i) p_res[i] *= inv_r;
            }

            // Remove c's token d before evaluating sibling j+1 (without-replacement proposal q^{(j+1)}).
            q_cur[d] = 0.0f;
            if (j + 1u < m) {
                qsum = 0.0;
                for (uint32_t i = 0u; i < V; ++i) qsum += double(q_cur[i]);
            }
        }

        if (accepted_child < 0) {
            double rsum = 0.0;
            for (uint32_t i = 0u; i < V; ++i) rsum += double(p_res[i]);
            int32_t tok = -1;
            if (rsum > 0.0) {
                const double ur = tree_mode_b_uniform(seed, abs_pos, u, ModeBPurpose::Residual, 0u);
                tok = sample_ascending(p_res, V, rsum, ur);
            } else {
                // Fallback to raw p_u when exact equality left zero residual across every entry.
                double psum_fb = 0.0;
                for (uint32_t i = 0u; i < V; ++i) psum_fb += double(pu[i]);
                const double ur = tree_mode_b_uniform(seed, abs_pos, u, ModeBPurpose::Residual, 0u);
                tok = sample_ascending(pu, V, psum_fb, ur);
            }
            if (tok < 0) return invalid("tree_verify_mode_b_rrs: residual sample failed");
            out->emitted_tokens[elen++] = tok;
            break;
        }
    }

    out->chain_len = clen;
    out->emitted_count = elen;
    out->used_trunk_fast_flip = (u == plan.trunk_leaf);
    return Status::Ok();
}

} // namespace dynamo::qwen4

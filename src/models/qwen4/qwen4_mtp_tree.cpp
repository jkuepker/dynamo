// src/models/qwen4/qwen4_mtp_tree.cpp — P6Q multi-branch, dynamic confidence-pruned Tree-MTP planner (see header).

#include "qwen4_mtp_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dynamo::qwen4 {

namespace {

inline Status invalid(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }

bool env_u32(const char* name, uint32_t* v) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    const unsigned long x = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *v = static_cast<uint32_t>(std::min<unsigned long>(x, 0xFFFFFFFFul));
    return true;
}

bool env_f32(const char* name, float* v) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    const float x = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(x)) return false;
    *v = x;
    return true;
}

inline float clamp01(float x) noexcept { return std::isfinite(x) ? std::clamp(x, 0.0f, 1.0f) : 0.0f; }

inline uint32_t slot_of(uint32_t level, uint32_t row) noexcept { return level * kMtpTreeMaxLevelRows + row; }

// Valid (distinct id, finite logit) entries of one head row, in the kernel's order (descending logit).
struct RowCands {
    int32_t  ids[kMtpTreeMaxB] = {};
    float    logits[kMtpTreeMaxB] = {};
    float    probs[kMtpTreeMaxB] = {};
    uint32_t n = 0;
};

RowCands parse_row(const MtpTopkRow& r) {
    RowCands c{};
    for (uint32_t k = 0; k < kMtpTreeMaxB; ++k) {
        const uint32_t id = r.ids[k];
        if (id >= 0x7FFFFFFFu || !std::isfinite(r.logits[k])) continue;
        bool dup = false;
        for (uint32_t j = 0; j < c.n; ++j) dup = dup || c.ids[j] == static_cast<int32_t>(id);
        if (dup) continue;
        c.ids[c.n] = static_cast<int32_t>(id);
        c.logits[c.n] = r.logits[k];
        c.probs[c.n] = clamp01(r.probs[k]);
        ++c.n;
    }
    return c;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------
MtpTreeConfig MtpTreeConfig::from_env() {
    MtpTreeConfig c;
    c.enabled = !env_flag_set("DYNAMO_NO_P6Q_MTP_TREE");
    env_u32("DYNAMO_P6Q_MTP_TREE_WIDTH", &c.width);
    env_u32("DYNAMO_P6Q_MTP_TREE_DEPTH", &c.max_depth);
    env_u32("DYNAMO_P6Q_MTP_TREE_NODES", &c.max_nodes);
    env_u32("DYNAMO_P6Q_MTP_TREE_ROWS", &c.max_level_rows);
    env_f32("DYNAMO_P6Q_MTP_TREE_T2", &c.thresh2);
    env_f32("DYNAMO_P6Q_MTP_TREE_T3", &c.thresh3);
    c.clamp();
    return c;
}

void MtpTreeConfig::clamp() noexcept {
    max_nodes = std::clamp<uint32_t>(max_nodes, 2u, kMaxTreeRows);
    max_depth = std::clamp<uint32_t>(max_depth, 1u, std::min(kMtpTreeMaxDepth, max_nodes - 1u));
    width = std::clamp<uint32_t>(width, 1u, std::min(kMtpTreeMaxWidth, kMtpTreeMaxB));
    max_level_rows = std::clamp<uint32_t>(max_level_rows, 1u, kMtpTreeMaxLevelRows);
    max_branch_points = std::min<uint32_t>(max_branch_points, kMaxTreeBranchPoints);
    max_branch_depth = std::min<uint32_t>(max_branch_depth, max_depth);
    thresh2 = clamp01(thresh2);
    thresh3 = std::min(clamp01(thresh3), thresh2);
    min_child_prob = clamp01(min_child_prob);
    min_path_prob = clamp01(min_path_prob);
    chain_k = std::clamp<uint32_t>(chain_k, 1u, kMaxSpecK);
}

MtpTreeConfig MtpTreeConfig::effective() const noexcept {
    MtpTreeConfig e = *this;
    e.clamp();
    if (!e.enabled) {
        e.width = 1u;
        e.max_depth = e.chain_k;
        e.max_nodes = e.chain_k + 1u;
        e.max_level_rows = 1u;
    }
    if (e.width == 1u) {
        e.max_branch_points = 0u;
        e.max_level_rows = 1u;
    }
    return e;
}

void MtpTreeResult::rebind_q_nodes() noexcept {
    for (uint32_t u = 0; u < kMaxTreeRows; ++u) {
        if (q_nodes[u].kind == DraftQ::Kind::Sparse) {
            q_nodes[u].cand_ids = q_ids[u];
            q_nodes[u].cand_probs = q_probs[u];
            q_nodes[u].n_cand = q_n[u];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------------------------------------
Qwen4MtpTree::Qwen4MtpTree(const MtpTreeConfig& cfg) noexcept : cfg_(cfg) {
    cfg_.clamp();
    eff_ = cfg_.effective();
}

Status Qwen4MtpTree::begin(int32_t t0, uint32_t pos0, uint32_t budget_nodes, float temperature, uint64_t seed) {
    if (budget_nodes == 0u) return invalid("mtp_tree: budget_nodes must be >= 1");
    if (t0 < 0) return invalid("mtp_tree: negative root token");
    eff_ = cfg_.effective();
    max_nodes_ = std::min<uint32_t>({eff_.max_nodes, budget_nodes, kMaxTreeRows});
    max_depth_ = std::min<uint32_t>(eff_.max_depth, max_nodes_ - 1u);
    n_nodes_ = 1u;
    nodes_[0] = Node{};
    nodes_[0].token = t0;
    nodes_[0].trunk = true;
    branch_points_ = 0u;
    pos0_ = pos0;
    temperature_ = (std::isfinite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
    seed_ = seed;
    sched_ = MtpTreeSchedule{};
    cur_ = MtpTreeLevel{};
    done_ = max_depth_ == 0u;
    if (!done_) {
        cur_.depth = 0u;
        cur_.pos = pos0;
        cur_.rows = 1u;
        cur_.node[0] = 0u;
        cur_.token[0] = t0;
        cur_.src_row[0] = -1;
        cur_.attn_mask[0] = 1u << slot_of(0u, 0u);
    }
    return Status::Ok();
}

const MtpTreeLevel* Qwen4MtpTree::next_level() const noexcept { return done_ ? nullptr : &cur_; }

Status Qwen4MtpTree::add_level(const MtpTopkRow* rows, uint32_t n) {
    if (done_) return invalid("mtp_tree: add_level after the tree is complete");
    if (rows == nullptr || n != cur_.rows) return invalid("mtp_tree: add_level row count != scheduled level rows");
    const uint32_t L = sched_.n_levels;
    const uint32_t d = cur_.depth;
    sched_.levels[L] = cur_;
    sched_.n_levels = L + 1u;
    sched_.total_rows += n;
    const bool greedy = temperature_ <= 0.0f;

    // 1. Per row: valid candidates, retained q (Mode B), rank probabilities and the allowed child count. The child
    //    count depends only on the row's sorted values (never on draws), which keeps Mode B RRS exact.
    float rank_p[kMtpTreeMaxLevelRows][kMtpTreeMaxB] = {};
    uint32_t n_allow[kMtpTreeMaxLevelRows] = {};
    int32_t trunk_row = -1;
    for (uint32_t r = 0; r < n; ++r) {
        Node& u = nodes_[cur_.node[r]];
        u.slot = static_cast<int8_t>(slot_of(L, r));
        if (u.trunk) trunk_row = static_cast<int32_t>(r);
        const RowCands c = parse_row(rows[r]);
        u.q_n = 0u;
        if (c.n == 0u) continue;
        if (greedy) {
            for (uint32_t k = 0; k < c.n; ++k) {
                u.q_ids[k] = c.ids[k];
                u.q_probs[k] = c.probs[k];
                rank_p[r][k] = c.probs[k];
            }
            u.q_n = c.n;
        } else {
            // q = softmax(top-B logits / T), renormalised over the retained entries (descending logit order).
            double w[kMtpTreeMaxB] = {};
            double ws = 0.0;
            for (uint32_t k = 0; k < c.n; ++k) {
                w[k] = std::exp((double(c.logits[k]) - double(c.logits[0])) / double(temperature_));
                ws += w[k];
            }
            float mass = 0.0f;
            for (uint32_t k = 0; k < c.n; ++k) mass += c.probs[k];
            mass = clamp01(mass);
            uint32_t m = 0;
            for (uint32_t k = 0; k < c.n; ++k) {
                const float q = static_cast<float>(w[k] / ws);
                if (!(q > 0.0f)) continue;  // keep only the positive support
                u.q_ids[m] = c.ids[k];
                u.q_probs[m] = q;
                ++m;
            }
            float qs = 0.0f;
            for (uint32_t k = 0; k < m; ++k) qs += u.q_probs[k];
            for (uint32_t k = 0; k < m; ++k) {
                u.q_probs[k] /= qs;
                rank_p[r][k] = u.q_probs[k] * mass;
            }
            u.q_n = m;
        }
        if (u.q_n == 0u) continue;
        const float p1 = rank_p[r][0];
        uint32_t na = 1u;
        if (p1 < eff_.thresh2) na = 2u;
        if (p1 < eff_.thresh3) na = 3u;
        na = std::min({na, eff_.width, u.q_n});
        if (d >= eff_.max_branch_depth) na = 1u;
        n_allow[r] = na;
    }

    // Mode B draws (without replacement, in admission order): the k-th child of row r.
    bool drawn[kMtpTreeMaxLevelRows][kMtpTreeMaxB] = {};
    auto draw_child = [&](uint32_t r, uint32_t k, int32_t* tok, float* q_out) {
        Node& u = nodes_[cur_.node[r]];
        if (greedy) {
            *tok = u.q_ids[k];
            *q_out = rank_p[r][k];
            return;
        }
        double rem = 0.0;
        for (uint32_t j = 0; j < u.q_n; ++j) {
            if (!drawn[r][j]) rem += double(u.q_probs[j]);
        }
        const double uu = tree_mode_b_uniform(seed_ ^ kMtpTreeSeedSalt, pos0_ + d + 1u, cur_.node[r],
                                              ModeBPurpose::Accept, k) * rem;
        double acc = 0.0;
        uint32_t pick = kMtpTreeMaxB;
        for (uint32_t j = 0; j < u.q_n; ++j) {
            if (drawn[r][j]) continue;
            pick = j;  // fallback: the last undrawn entry
            acc += double(u.q_probs[j]);
            if (uu < acc) break;
        }
        if (pick >= u.q_n) pick = 0u;  // unreachable: k < n_allow <= q_n leaves an undrawn entry
        drawn[r][pick] = true;
        *tok = u.q_ids[pick];
        float mass = 0.0f;
        for (uint32_t j = 0; j < u.q_n; ++j) mass += rank_p[r][j];
        *q_out = clamp01(u.q_probs[pick] * mass);
    };

    // 2. Admission. The trunk continuation is mandatory (reserved budget); every other candidate is admitted
    //    best-first by its rank path probability while the budget (minus the future trunk reserve) allows.
    uint32_t next_k[kMtpTreeMaxLevelRows] = {};
    bool open[kMtpTreeMaxLevelRows] = {};
    for (uint32_t r = 0; r < n; ++r) open[r] = n_allow[r] > 0u;
    uint32_t level_first = n_nodes_;
    auto admit = [&](uint32_t r) {
        Node& u = nodes_[cur_.node[r]];
        const uint32_t k = next_k[r]++;
        int32_t tok = 0;
        float cond = 0.0f;
        draw_child(r, k, &tok, &cond);
        Node& c = nodes_[n_nodes_];
        c = Node{};
        c.token = tok;
        c.parent = static_cast<int8_t>(cur_.node[r]);
        c.depth = static_cast<uint8_t>(d + 1u);
        c.trunk = u.trunk && k == 0u;
        c.cond = cond;
        c.path = u.path * double(cond);
        if (u.nchild == 1u) ++branch_points_;
        u.child[u.nchild++] = static_cast<uint8_t>(n_nodes_);
        ++n_nodes_;
    };
    bool trunk_continues = false;
    if (trunk_row >= 0 && open[trunk_row] && n_nodes_ < max_nodes_) {
        admit(static_cast<uint32_t>(trunk_row));
        trunk_continues = d + 1u < max_depth_;
    }
    const uint32_t reserve = trunk_continues ? (max_depth_ - (d + 1u)) : 0u;
    while (true) {
        int32_t best = -1;
        double best_p = -1.0;
        for (uint32_t r = 0; r < n; ++r) {
            if (!open[r]) continue;
            if (next_k[r] >= n_allow[r]) {
                open[r] = false;
                continue;
            }
            const double pr = nodes_[cur_.node[r]].path * double(rank_p[r][next_k[r]]);
            if (pr > best_p) {
                best_p = pr;
                best = static_cast<int32_t>(r);
            }
        }
        if (best < 0) break;
        const uint32_t r = static_cast<uint32_t>(best);
        const uint32_t k = next_k[r];
        const Node& u = nodes_[cur_.node[r]];
        if (n_nodes_ + 1u + reserve > max_nodes_) break;  // budget exhausted for every candidate
        const bool new_branch = u.nchild == 1u;
        const bool ok = best_p >= double(eff_.min_path_prob) &&
                        (k == 0u || rank_p[r][k] >= eff_.min_child_prob) &&
                        (!new_branch || branch_points_ < eff_.max_branch_points);
        if (!ok) {
            open[r] = false;
            continue;
        }
        admit(r);
    }

    // 3. Next level: the trunk child always; other new nodes best-first by path while the batched rows and the
    //    non-trunk budget allow (an expanded node is worthwhile only if at least one more node can still be added).
    if (d + 1u >= max_depth_ || n_nodes_ == level_first) {
        done_ = true;
        return Status::Ok();
    }
    std::array<uint8_t, kMaxTreeRows> cand{};
    uint32_t nc = 0;
    for (uint32_t i = level_first; i < n_nodes_; ++i) cand[nc++] = static_cast<uint8_t>(i);
    std::stable_sort(cand.begin(), cand.begin() + nc, [&](uint8_t a, uint8_t b) {
        if (nodes_[a].trunk != nodes_[b].trunk) return nodes_[a].trunk;
        return nodes_[a].path > nodes_[b].path;
    });
    MtpTreeLevel nx{};
    nx.depth = d + 1u;
    nx.pos = pos0_ + d + 1u;
    const bool spare = n_nodes_ + reserve < max_nodes_;
    for (uint32_t i = 0; i < nc && nx.rows < eff_.max_level_rows; ++i) {
        const Node& c = nodes_[cand[i]];
        if (!c.trunk && (!spare || c.path < double(eff_.min_path_prob))) continue;
        const uint32_t row = nx.rows++;
        const int8_t pslot = nodes_[static_cast<uint32_t>(c.parent)].slot;
        const uint32_t prow = static_cast<uint32_t>(pslot) - L * kMtpTreeMaxLevelRows;
        nx.node[row] = cand[i];
        nx.token[row] = c.token;
        nx.src_row[row] = static_cast<int8_t>(prow);
        nx.attn_mask[row] = sched_.levels[L].attn_mask[prow] | (1u << slot_of(L + 1u, row));
    }
    if (nx.rows == 0u) {
        done_ = true;
        return Status::Ok();
    }
    cur_ = nx;
    return Status::Ok();
}

Status Qwen4MtpTree::finalize(MtpTreeResult* out) const {
    if (out == nullptr) return invalid("mtp_tree: null result");
    if (n_nodes_ == 0u) return invalid("mtp_tree: finalize before begin");
    *out = MtpTreeResult{};
    int32_t toks[kMaxTreeRows] = {};
    int8_t pars[kMaxTreeRows] = {};
    float cond[kMaxTreeRows] = {};
    for (uint32_t i = 0; i < n_nodes_; ++i) {
        toks[i] = nodes_[i].token;
        pars[i] = nodes_[i].parent;
        cond[i] = nodes_[i].cond;
    }
    if (Status s = build_tree_plan_from_level_order(toks, pars, cond, n_nodes_, &out->plan, out->plan_of_node);
        !s.ok()) {
        return s;
    }
    out->greedy = temperature_ <= 0.0f;
    for (uint32_t i = 0; i < n_nodes_; ++i) {
        const uint32_t pi = out->plan_of_node[i];
        out->node_of_plan[pi] = static_cast<uint8_t>(i);
        out->mtp_slot[pi] = nodes_[i].slot;
        if (!out->greedy && nodes_[i].nchild > 0u) {
            const Node& u = nodes_[i];
            for (uint32_t k = 0; k < u.q_n; ++k) {
                out->q_ids[pi][k] = u.q_ids[k];
                out->q_probs[pi][k] = u.q_probs[k];
            }
            out->q_n[pi] = u.q_n;
            out->q_nodes[pi].kind = DraftQ::Kind::Sparse;
        }
        if (nodes_[i].trunk && i > 0u) {
            out->expected_accepted_chain += nodes_[i].path;
            ++out->trunk_len;
        }
    }
    out->rebind_q_nodes();
    out->expected_accepted = tree_plan_expected_accepted(out->plan);
    out->sched = sched_;
    out->branch_points = branch_points_;
    return Status::Ok();
}

Status Qwen4MtpTree::make_commit(const MtpTreeResult& res, const TreeVerifyOutcome& tvo, MtpTreeCommit* out) {
    if (out == nullptr) return invalid("mtp_tree: null commit");
    if (tvo.chain_len == 0u || tvo.chain_len > res.plan.R || tvo.emitted_count > kMaxTreeRows) {
        return invalid("mtp_tree: verify outcome does not match the plan");
    }
    *out = MtpTreeCommit{};
    out->chain_len = tvo.chain_len;
    out->emitted_count = tvo.emitted_count;
    for (uint32_t i = 0; i < tvo.chain_len; ++i) {
        const uint32_t u = tvo.accepted_nodes[i];
        if (u >= res.plan.R || (i > 0u && res.plan.parent[u] != static_cast<int8_t>(out->chain[i - 1u]))) {
            return invalid("mtp_tree: accepted nodes are not a root path of the plan");
        }
        out->chain[i] = static_cast<uint8_t>(u);
        out->mtp_slot[i] = res.mtp_slot[u];
        out->kv_moves += (u != i) ? 1u : 0u;
    }
    if (out->chain[0] != 0u) return invalid("mtp_tree: accepted path must start at the root");
    for (uint32_t i = 0; i < tvo.emitted_count; ++i) out->emitted[i] = tvo.emitted_tokens[i];
    out->contiguous = out->kv_moves == 0u;
    out->trunk_fast_flip = tvo.chain_len > 0u && out->chain[tvo.chain_len - 1u] == res.plan.trunk_leaf;
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------
// GPU helper
// ---------------------------------------------------------------------------------------------------------
std::string mtp_topk_stage1_name(uint32_t d, uint32_t B, uint32_t nr) {
    return "qw4_head_q1_rr_topk_p6q_c" + std::to_string(d / 512u) + "_b128_k4_s0_t" + std::to_string(B) + "_r" +
           std::to_string(nr);
}

std::string mtp_topk_stage2_name(uint32_t B) { return "qw4_head_q1_rr_topk_p6q_stage2_t" + std::to_string(B); }

Status MtpTopkPipelines::init(MetalDevice& dev, uint32_t d_model, uint32_t topb) {
    ok = false;
    if ((d_model != 512u && d_model != 1024u && d_model != 2048u) || (topb != 2u && topb != 4u)) {
        return Status::Err(ErrorCode::Unsupported, "mtp_topk: d must be 512/1024/2048 and B 2 or 4");
    }
    d = d_model;
    B = topb;
    if (Status s = dev.get_pipeline("qw4_head_q1_prep_x", &prep); !s.ok()) return s;
    if (Status s = dev.get_pipeline(mtp_topk_stage2_name(B), &stage2); !s.ok()) return s;
    const uint32_t nrs[2] = {1u, 2u};
    for (uint32_t i = 0; i < (B == 4u ? 2u : 1u); ++i) {
        if (Status s = dev.get_pipeline(mtp_topk_stage1_name(d, B, nrs[i]), &stage1[i]); !s.ok()) return s;
    }
    ok = true;
    return Status::Ok();
}

Status encode_mtp_topk(MetalCommandStream& s, const MtpTopkPipelines& p, const MtpTopkArgs& a) {
    if (!p.ok) return Status::Err(ErrorCode::Unsupported, "mtp_topk: pipelines not initialised");
    const uint32_t D = p.d, G = D / 64u, rows = a.rows, V = a.vocab;
    if (rows == 0u || V == 0u) return invalid("mtp_topk: rows and vocab must be >= 1");
    const uint32_t nb = mtp_topk_blocks(V);
    if (a.x.size < uint64_t(rows) * D * 2u || a.xq.size < mtp_topk_xq_bytes(D, rows) ||
        a.blk_val.size < mtp_topk_blk_bytes(V, p.B, rows) || a.blk_id.size < mtp_topk_blk_bytes(V, p.B, rows) ||
        a.blk_lse.size < mtp_topk_lse_bytes(V, rows) || a.out.size < uint64_t(rows) * sizeof(MtpTopkRow) ||
        !a.q1.valid() || !a.q1_row_scales.valid() || !a.q4.valid() || !a.q4_scales.valid()) {
        return invalid("mtp_topk: undersized or missing buffer");
    }
    uint32_t nr = a.nr != 0u ? a.nr : 1u;
    if (nr != 1u && nr != 2u) return invalid("mtp_topk: nr must be 1 or 2");
    if (p.B != 4u) nr = 1u;
    const uint32_t ni = nr == 2u ? 1u : 0u;

    struct { uint32_t vocab, d, groups, n_blocks; } pp{V, D, G, 0u};
    const uint64_t xq_row = uint64_t(G) * 20u * 4u;
    for (uint32_t r = 0; r < rows; ++r) {
        const std::array<BufferView, 2> b0 = {a.x.slice(uint64_t(r) * D * 2u, uint64_t(D) * 2u),
                                              a.xq.slice(uint64_t(r) * xq_row, xq_row)};
        s.dispatch_threadgroups(p.prep, G, 1u, 1u, 32u, 1u, 1u, b0.data(), 2u, &pp, sizeof pp, 0u);
    }
    s.stage_barrier();
    struct { uint32_t vocab, d, groups, n_blocks, rows, p0, p1, p2; } tp{V, D, G, nb, rows, 0u, 0u, 0u};
    static_assert(sizeof(tp) == 32, "Qw4HeadQ1TopkParams layout");
    const std::array<BufferView, 9> b1 = {a.xq, a.q1, a.q1_row_scales, a.x, a.q4, a.q4_scales,
                                          a.blk_val, a.blk_id, a.blk_lse};
    s.dispatch_threadgroups(p.stage1[ni], nb, (rows + nr - 1u) / nr, 1u, 256u, 1u, 1u, b1.data(), 9u, &tp, sizeof tp,
                            0u);
    s.stage_barrier();
    const std::array<BufferView, 4> b2 = {a.blk_val, a.blk_id, a.blk_lse, a.out};
    s.dispatch_threadgroups(p.stage2, rows, 1u, 1u, 1024u, 1u, 1u, b2.data(), 4u, &tp, sizeof tp, 0u);
    return Status::Ok();
}

} // namespace dynamo::qwen4

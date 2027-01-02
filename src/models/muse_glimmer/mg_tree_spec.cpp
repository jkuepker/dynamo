// src/models/muse_glimmer/mg_tree_spec.cpp — flat32 comb plans, greedy acceptance, Philox + Mode B sampling.

#include "mg_tree_spec.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace dynamo::muse_glimmer {

Status mg_build_flat32(int32_t anchor, const int32_t* chain, uint32_t k, const int32_t* alt, uint32_t max_rows,
                       MgTreePlan* out) {
    if (out == nullptr || chain == nullptr || k == 0 || k > kMaxDraftK || max_rows < k + 1 || max_rows > kMaxTreeRows) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_build_flat32: bad chain length / row budget");
    }
    MgTreePlan p{};
    p.tooth.fill(-1);
    p.chain = k;
    p.token[0] = anchor;
    p.depth[0] = 0;
    p.parent[0] = -1;
    p.mask[0] = 1u;
    for (uint32_t t = 1; t <= k; ++t) {
        p.token[t]  = chain[t - 1];
        p.depth[t]  = t;
        p.parent[t] = static_cast<int32_t>(t - 1);
        p.mask[t]   = p.mask[t - 1] | (1u << t);
    }
    uint32_t r = k + 1;
    if (alt != nullptr) {
        for (uint32_t d = 1; d <= k && r < max_rows; ++d) {
            const int32_t a = alt[d - 1];
            if (a < 0 || a == chain[d - 1]) continue;
            p.token[r]  = a;
            p.depth[r]  = d;
            p.parent[r] = static_cast<int32_t>(d - 1);
            p.mask[r]   = p.mask[d - 1] | (1u << r);
            p.tooth[d]  = static_cast<int32_t>(r);
            ++r;
        }
    }
    p.rows = r;
    *out = p;
    return Status::Ok();
}

uint32_t mg_append_grafts(MgTreePlan* p, std::span<const armature::cache::MorphGraft> branches, uint32_t max_rows,
                          uint32_t max_depth, uint32_t vocab) noexcept {
    if (p == nullptr || p->rows == 0 || p->graft_begin != 0) return 0u;
    const uint32_t cap = std::min<uint32_t>(max_rows, kMaxTreeRows);
    const uint32_t first = p->rows;
    for (const armature::cache::MorphGraft& b : branches) {
        const uint32_t len = std::min<uint32_t>({b.length, max_depth, kMaxDraftK, armature::cache::MorphGraft::kMaxDepth});
        if (len == 0u || p->rows >= cap) continue;
        bool taken = false;
        for (uint32_t r = 1; r < p->rows; ++r) taken = taken || (p->parent[r] == 0 && p->token[r] == b.tokens[0]);
        if (taken) continue;
        uint32_t par = 0;
        for (uint32_t d = 0; d < len && p->rows < cap; ++d) {
            const int32_t t = b.tokens[d];
            if (t < 0 || static_cast<uint32_t>(t) >= vocab) break;
            const uint32_t r = p->rows++;
            p->token[r]  = t;
            p->depth[r]  = d + 1u;
            p->parent[r] = static_cast<int32_t>(par);
            p->mask[r]   = p->mask[par] | (1u << r);
            par = r;
        }
    }
    const uint32_t added = p->rows - first;
    if (added > 0u) p->graft_begin = first;
    return added;
}

bool mg_plan_valid(const MgTreePlan& p) noexcept {
    if (p.rows == 0 || p.rows > kMaxTreeRows || p.chain + 1 > p.rows || p.chain > kMaxDraftK) return false;
    if (p.parent[0] != -1 || p.depth[0] != 0 || p.mask[0] != 1u) return false;
    for (uint32_t r = 1; r < p.rows; ++r) {
        const int32_t par = p.parent[r];
        if (par < 0 || static_cast<uint32_t>(par) >= r) return false;           // parents precede children
        if (p.depth[r] != p.depth[par] + 1u) return false;
        if (p.mask[r] != (p.mask[par] | (1u << r))) return false;                // ancestors + self
        const bool chain_row = r <= p.chain;
        if (p.graft_begin != 0u && r >= p.graft_begin) {
            if (r <= p.chain || (par != 0 && static_cast<uint32_t>(par) < p.graft_begin)) return false;
            for (uint32_t c = 1; c < r; ++c) {
                if (p.parent[c] == par && p.token[c] == p.token[r]) return false;  // siblings are distinct
            }
            continue;
        }
        if (chain_row && (static_cast<uint32_t>(par) != r - 1u || p.depth[r] != r)) return false;
        if (!chain_row) {
            if (static_cast<uint32_t>(par) >= p.chain + 1u) return false;        // teeth hang off the chain
            if (p.tooth[p.depth[r]] != static_cast<int32_t>(r)) return false;
            if (p.token[r] == p.token[p.depth[r]]) return false;                 // never duplicates the chain
        }
    }
    for (uint32_t r = 0; r < p.rows; ++r) {
        for (uint32_t c = 0; c < p.rows; ++c) {
            const bool graft_parent = p.graft_begin != 0u && r >= p.graft_begin;
            if (p.parent[c] == static_cast<int32_t>(r) && r > p.chain && !graft_parent) return false;  // teeth are leaves
        }
    }
    return true;
}

MgAcceptResult mg_accept_greedy(const MgTreePlan& p, const int32_t* target) noexcept {
    MgAcceptResult a{};
    a.path[0] = 0;
    uint32_t cur = 0;
    uint32_t m = 1;
    for (;;) {
        const int32_t want = target[cur];
        int32_t next = -1;
        if (cur < p.chain && p.token[cur + 1] == want) {
            next = static_cast<int32_t>(cur + 1);
        } else if (cur <= p.chain) {
            const uint32_t d = p.depth[cur] + 1u;
            if (d <= kMaxDraftK) {
                const int32_t t = p.tooth[d];
                if (t >= 0 && static_cast<uint32_t>(t) < p.rows && p.parent[t] == static_cast<int32_t>(cur) &&
                    p.token[t] == want) {
                    next = t;
                }
            }
        }
        if (next < 0 && p.graft_begin != 0u) {
            for (uint32_t r = std::max(p.graft_begin, cur + 1u); r < p.rows; ++r) {
                if (p.parent[r] == static_cast<int32_t>(cur) && p.token[r] == want) {
                    next = static_cast<int32_t>(r);
                    break;
                }
            }
        }
        if (next < 0) break;
        a.emit[m - 1] = p.token[next];
        a.path[m] = static_cast<uint32_t>(next);
        ++m;
        cur = static_cast<uint32_t>(next);
        if (cur > p.chain) {
            a.tooth = true;  // off-chain accept: its KV rows must move to their logical slots
            if (p.graft_begin == 0u || cur < p.graft_begin) break;  // teeth are leaves
        }
    }
    a.emit[m - 1] = target[cur];
    a.m = m;
    return a;
}

uint32_t mg_early_reject(const MgTreePlan& p, const float* seed_logits, uint32_t stride, const int32_t* seeds,
                         uint32_t n_seeds, float margin, std::array<uint32_t, kMaxTreeRows>& active) noexcept {
    std::array<bool, kMaxTreeRows> alive{};
    if (p.rows == 0) return 0;
    alive[0] = true;
    active[0] = 0;
    uint32_t n = 1;
    for (uint32_t r = 1; r < p.rows && r < kMaxTreeRows; ++r) {
        const int32_t par = p.parent[r];
        if (par < 0 || static_cast<uint32_t>(par) >= r || !alive[static_cast<uint32_t>(par)]) continue;
        const float* row = seed_logits + size_t(par) * stride;
        const int32_t tok = p.token[r];
        uint32_t own = 0;
        while (own < n_seeds && seeds[own] != tok) ++own;
        bool beaten = false;
        if (own < n_seeds) {
            const float v = row[own];
            for (uint32_t j = 0; j < n_seeds && !beaten; ++j) {
                beaten = margin > 0.0f ? row[j] > v + margin : (row[j] > v || (row[j] == v && seeds[j] < tok));
            }
        }
        if (beaten) continue;
        alive[r] = true;
        active[n++] = r;
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// Philox4x32-10
// ---------------------------------------------------------------------------------------------------------------
namespace {

inline void philox4x32_10(uint32_t ctr[4], uint32_t key0, uint32_t key1) noexcept {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int i = 0; i < 10; ++i) {
        const uint64_t p0 = uint64_t(M0) * ctr[0];
        const uint64_t p1 = uint64_t(M1) * ctr[2];
        const uint32_t hi0 = uint32_t(p0 >> 32), lo0 = uint32_t(p0);
        const uint32_t hi1 = uint32_t(p1 >> 32), lo1 = uint32_t(p1);
        const uint32_t n0 = hi1 ^ ctr[1] ^ key0;
        const uint32_t n2 = hi0 ^ ctr[3] ^ key1;
        ctr[0] = n0;
        ctr[1] = lo1;
        ctr[2] = n2;
        ctr[3] = lo0;
        key0 += W0;
        key1 += W1;
    }
}

inline bool ranks_before(float x, int32_t a, float y, int32_t b) noexcept {
    const bool xn = x != x, yn = y != y;
    if (xn != yn) return yn;
    if (!xn && x != y) return x > y;
    return a < b;
}

} // namespace

double mg_philox_uniform(uint64_t seed, uint64_t stream, uint64_t counter) noexcept {
    uint32_t c[4] = {uint32_t(counter), uint32_t(counter >> 32), uint32_t(stream), uint32_t(stream >> 32)};
    philox4x32_10(c, uint32_t(seed), uint32_t(seed >> 32));
    const uint64_t bits = (uint64_t(c[0]) << 21) ^ (uint64_t(c[1]) >> 11);  // 53 bits
    return double(bits & ((uint64_t(1) << 53) - 1u)) * (1.0 / 9007199254740992.0);
}

int32_t mg_argmax_biased(const float* logits, uint32_t n, const std::vector<std::pair<int32_t, float>>& bias) noexcept {
    int32_t best = -1;
    float bv = 0.0f;
    auto value = [&](uint32_t i) {
        float v = logits[i];
        for (const auto& b : bias) {
            if (b.first == static_cast<int32_t>(i)) v += b.second;
        }
        return v;
    };
    for (uint32_t i = 0; i < n; ++i) {
        const float v = bias.empty() ? logits[i] : value(i);
        if (v != v) continue;
        if (best < 0 || v > bv) {
            best = static_cast<int32_t>(i);
            bv = v;
        }
    }
    return best < 0 ? 0 : best;
}

void MgSampler::build(const float* logits, uint32_t vocab, const SamplingParams& sp) {
    if (ids.size() < vocab) {
        ids.resize(vocab);
        prob.resize(vocab);
        work.resize(vocab);
    }
    std::copy(logits, logits + vocab, work.begin());
    for (const auto& b : sp.logit_bias) {
        if (b.first >= 0 && static_cast<uint32_t>(b.first) < vocab) work[b.first] += b.second;
    }
    // Greedy (T <= 0): a point mass at the lowest-id argmax.
    if (!(sp.temperature > 0.0f)) {
        ids[0] = mg_argmax_biased(work.data(), vocab, {});
        prob[0] = 1.0;
        n = 1;
        return;
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocab; ++i) {
        if (work[i] == work[i]) mx = std::max(mx, work[i]);
    }
    if (!std::isfinite(mx)) {  // every logit NaN / -inf: point mass at id 0 (or the +inf argmax)
        ids[0] = mg_argmax_biased(work.data(), vocab, {});
        prob[0] = 1.0;
        n = 1;
        return;
    }
    const double inv_t = 1.0 / double(sp.temperature);
    const bool use_k = sp.top_k > 0 && static_cast<uint32_t>(sp.top_k) < vocab;
    const bool use_p = sp.top_p > 0.0f && sp.top_p < 1.0f;
    // Candidate ids: every finite logit; with top-p (and no top-k) tokens whose probability ratio to the max is
    // below e^-40 (< 5e-18) are dropped before the sort (they can never reach a top_p < 1 nucleus boundary).
    uint32_t c = 0;
    for (uint32_t i = 0; i < vocab; ++i) {
        const float v = work[i];
        if (v != v || v == -std::numeric_limits<float>::infinity()) continue;
        if (use_p && !use_k && (double(v) - double(mx)) * inv_t < -40.0) continue;
        ids[c++] = static_cast<int32_t>(i);
    }
    const float* w = work.data();
    auto before = [w](int32_t a, int32_t b) { return ranks_before(w[a], a, w[b], b); };
    if (use_k && static_cast<uint32_t>(sp.top_k) < c) {
        std::nth_element(ids.begin(), ids.begin() + sp.top_k, ids.begin() + c, before);
        c = static_cast<uint32_t>(sp.top_k);
    }
    if (use_k || use_p) std::sort(ids.begin(), ids.begin() + c, before);
    double z = 0.0;
    for (uint32_t i = 0; i < c; ++i) {
        prob[i] = std::exp((double(w[ids[i]]) - double(mx)) * inv_t);
        z += prob[i];
    }
    for (uint32_t i = 0; i < c; ++i) prob[i] /= z;
    if (use_p) {
        double acc = 0.0;
        uint32_t keep = c;
        for (uint32_t i = 0; i < c; ++i) {
            acc += prob[i];
            if (acc >= double(sp.top_p)) {
                keep = i + 1;
                break;
            }
        }
        c = keep;
    }
    if (sp.min_p > 0.0f && c > 0) {
        double pmax = 0.0;
        for (uint32_t i = 0; i < c; ++i) pmax = std::max(pmax, prob[i]);
        uint32_t o = 0;
        for (uint32_t i = 0; i < c; ++i) {
            if (prob[i] >= std::min(double(sp.min_p), 1.0) * pmax) {
                ids[o] = ids[i];
                prob[o] = prob[i];
                ++o;
            }
        }
        c = o;
    }
    z = 0.0;
    for (uint32_t i = 0; i < c; ++i) z += prob[i];
    for (uint32_t i = 0; i < c; ++i) prob[i] /= z;
    n = c;
}

int32_t MgSampler::sample(double u) const noexcept {
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += prob[i];
        if (u < acc) return ids[i];
    }
    return n > 0 ? ids[n - 1] : 0;
}

double MgSampler::prob_of(int32_t tok) const noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] == tok) return prob[i];
    }
    return 0.0;
}

int32_t MgSampler::sample_excluding(int32_t tok, double u) const noexcept {
    const double rest = 1.0 - prob_of(tok);
    if (!(rest > 0.0)) return sample(u);
    double acc = 0.0;
    int32_t last = -1;
    for (uint32_t i = 0; i < n; ++i) {
        if (ids[i] == tok) continue;
        acc += prob[i] / rest;
        last = ids[i];
        if (u < acc) return ids[i];
    }
    return last >= 0 ? last : sample(u);
}

armature::cache::SparseDist MgSampler::to_sparse_dist() const {
    armature::cache::SparseDist d;
    d.entries.reserve(n);
    bool sorted = true;
    int32_t prev_id = -1;
    for (uint32_t i = 0; i < n; ++i) {
        if (!(prob[i] > 0.0)) continue;
        const int32_t id = ids[i];
        if (!d.entries.empty() && id <= prev_id) sorted = false;
        prev_id = id;
        d.entries.push_back(armature::cache::ProbEntry{id, prob[i]});
    }
    if (!sorted) {
        std::sort(d.entries.begin(), d.entries.end(),
                  [](const armature::cache::ProbEntry& a, const armature::cache::ProbEntry& b) {
                      return a.id < b.id;
                  });
    }
    return d;
}

Status mg_accept_sampled_tree(const MgTreePlan& p,
                              std::span<const armature::cache::SparseDist> row_dists,
                              std::span<const double> draws,
                              MgAcceptResult* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_accept_sampled_tree: null out");
    }
    if (!mg_plan_valid(p)) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_accept_sampled_tree: invalid tree plan");
    }
    if (row_dists.size() != p.rows) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_accept_sampled_tree: row_dists size mismatch");
    }
    if (draws.size() < p.rows) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_accept_sampled_tree: need at least p.rows draws");
    }

    const uint32_t n_nodes = p.rows - 1u;
    std::array<armature::cache::DraftTreeNode, kMaxTreeRows> nodes{};
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const uint32_t r = i + 1u;
        nodes[i].token_id   = p.token[r];
        nodes[i].parent_idx = p.parent[r] - 1;  // row 0 -> -1 (anchor child), row k -> k - 1
        nodes[i].depth      = p.depth[r];
    }

    armature::cache::SampledTreeInput input{};
    input.nodes        = std::span<const armature::cache::DraftTreeNode>(nodes.data(), n_nodes);
    input.root_target  = &row_dists[0];
    input.node_targets = row_dists.subspan(1u, n_nodes);
    input.draft_dists  = {};  // deterministic point-mass proposals (#1 chain + #2 comb teeth)

    armature::cache::SampledTreeResult res;
    Status st = armature::cache::spec_verify_tree_sampled(input, draws.subspan(0u, p.rows), &res);
    if (!st.ok()) return st;

    const uint32_t accepted = res.accepted();
    if (accepted > kMaxDraftK) {
        return Status::Err(ErrorCode::InvalidArgument, "mg_accept_sampled_tree: accepted path exceeds kMaxDraftK");
    }
    MgAcceptResult a{};
    a.path[0] = 0;
    for (uint32_t j = 0; j < accepted; ++j) {
        const uint32_t r = res.accepted_nodes[j] + 1u;
        a.path[j + 1u] = r;
        a.emit[j]      = p.token[r];
    }
    a.emit[accepted] = res.bonus_token;
    a.m              = accepted + 1u;
    a.tooth          = (accepted > 0u && a.path[accepted] > p.chain);
    *out = a;
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

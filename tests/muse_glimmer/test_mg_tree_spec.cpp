// tests/muse_glimmer/test_mg_tree_spec.cpp — flat32 verify trees (#1 chain + #2 comb, R <= 31), CPU only.
//
//   1. argument checks: k in [1, 15], max_rows in [k + 1, 31] (R = 32 is rejected: flat32 means R <= 31).
//   2. construction: chain-only plans, the full comb (k = 15 + 15 teeth = 31 rows), skipped alts (-1 / == chain),
//      row-budget truncation (shallowest teeth first).
//   3. mask validity: mask[r] = ancestors + self, so the key list of every row is exactly the R = 1 decode context of
//      its logical position; teeth are leaves (no other row sees them); mg_plan_valid rejects corrupted plans.
//   4. commit / rollback invariants: greedy acceptance over a deterministic toy LM whose per-row target is computed
//      from the row's mask == sequential greedy decode; the committed KV slots (after the #2 tooth fix-up move
//      pos0 + path[m - 1] -> pos0 + m - 1) hold exactly the decoded tokens at contiguous logical positions; every
//      other row is rolled back (seq_len = pos0 + m). Randomised over 20k plans.
//   5. suffix automaton integration (the Stage-0 drafter cascaded ahead of DFlash-2): proposals copy the earlier
//      continuation, stop strictly before a stop id, feed a valid teeth-less plan (alt = nullptr, as spec_core does)
//      that fully accepts on the copied continuation, and hysteresis parks short matches after two full rejects
//      while confident matches still propose.

#include "models/muse_glimmer/mg_tree_spec.hpp"

#include "cache/suffix_automaton.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace dynamo;
using namespace dynamo::muse_glimmer;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

uint32_t popcount(uint32_t x) {
    uint32_t n = 0;
    for (; x != 0u; x &= x - 1u) ++n;
    return n;
}

// Tokens of the rows visible to row r (mask bits in ascending row order) = the row's key list.
std::vector<int32_t> row_context(const MgTreePlan& p, uint32_t r) {
    std::vector<int32_t> v;
    for (uint32_t j = 0; j < p.rows; ++j) {
        if ((p.mask[r] >> j) & 1u) v.push_back(p.token[j]);
    }
    return v;
}

// Deterministic toy LM: next token = hash(last 3 tokens, length) mod vocab.
int32_t toy_lm(const std::vector<int32_t>& seq, uint32_t vocab) {
    uint64_t h = 1469598103934665603ull ^ seq.size();
    const size_t n = seq.size();
    for (size_t i = n >= 3 ? n - 3 : 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(seq[i])) + 0x9E3779B97F4A7C15ull;
        h *= 1099511628211ull;
        h ^= h >> 29;
    }
    return static_cast<int32_t>(h % vocab);
}

// Structural mask checks shared by every plan (beyond mg_plan_valid).
void check_masks(const MgTreePlan& p) {
    for (uint32_t r = 0; r < p.rows; ++r) {
        CHECK((p.mask[r] >> r) & 1u);                       // self
        CHECK((p.mask[r] >> (r + 1u)) == 0u || r == 31u);    // never a later row
        CHECK(popcount(p.mask[r]) == p.depth[r] + 1u);      // one row per logical position pos0 .. pos0 + depth
        if (r <= p.chain) {
            CHECK(p.mask[r] == (r == 31u ? 0xFFFFFFFFu : (2u << r) - 1u));  // R = 1 decode key list at pos0 + r
        } else {
            // tooth at depth d: chain rows 0 .. d - 1 + itself
            const uint32_t d = p.depth[r];
            CHECK(p.mask[r] == (((1u << d) - 1u) | (1u << r)));
            for (uint32_t c = 0; c < p.rows; ++c) {
                if (c != r) CHECK(((p.mask[c] >> r) & 1u) == 0u);  // a tooth is nobody's ancestor (leaf)
            }
        }
    }
}

// ---- 1. argument checks -------------------------------------------------------------------------------------------
void test_args() {
    std::vector<int32_t> chain(16, 5), alt(16, 6);
    MgTreePlan p;
    CHECK(!mg_build_flat32(1, chain.data(), 0, nullptr, 8, &p).ok());
    CHECK(!mg_build_flat32(1, chain.data(), kMaxDraftK + 1u, nullptr, kMaxTreeRows, &p).ok());
    CHECK(!mg_build_flat32(1, nullptr, 3, nullptr, 8, &p).ok());
    CHECK(!mg_build_flat32(1, chain.data(), 3, nullptr, 8, nullptr).ok());
    CHECK(!mg_build_flat32(1, chain.data(), 3, nullptr, 3, &p).ok());   // max_rows < k + 1
    CHECK(mg_build_flat32(1, chain.data(), 3, nullptr, 4, &p).ok());    // max_rows == k + 1
    CHECK(kMaxTreeRows == 31u);
    CHECK(!mg_build_flat32(1, chain.data(), 15, alt.data(), 32, &p).ok());  // flat32: R <= 31
    CHECK(mg_build_flat32(1, chain.data(), 15, alt.data(), 31, &p).ok());
    CHECK(p.rows == 31u);
}

// ---- 2./3. construction + masks -----------------------------------------------------------------------------------
void test_chain_only() {
    for (uint32_t k = 1; k <= kMaxDraftK; ++k) {
        std::vector<int32_t> chain(k);
        for (uint32_t t = 0; t < k; ++t) chain[t] = static_cast<int32_t>(100 + t);
        MgTreePlan p;
        CHECK(mg_build_flat32(7, chain.data(), k, nullptr, kMaxTreeRows, &p).ok());
        CHECK(p.rows == k + 1u && p.chain == k);
        CHECK(p.token[0] == 7 && p.parent[0] == -1 && p.depth[0] == 0u && p.mask[0] == 1u);
        for (uint32_t t = 1; t <= k; ++t) {
            CHECK(p.token[t] == chain[t - 1u] && p.depth[t] == t && p.parent[t] == static_cast<int32_t>(t - 1u));
        }
        for (uint32_t d = 0; d <= kMaxDraftK; ++d) CHECK(p.tooth[d] == -1);
        CHECK(mg_plan_valid(p));
        check_masks(p);
    }
}

void test_full_comb() {
    std::vector<int32_t> chain(15), alt(15);
    for (uint32_t t = 0; t < 15; ++t) {
        chain[t] = static_cast<int32_t>(10 + t);
        alt[t] = static_cast<int32_t>(50 + t);
    }
    MgTreePlan p;
    CHECK(mg_build_flat32(3, chain.data(), 15, alt.data(), kMaxTreeRows, &p).ok());
    CHECK(p.rows == 31u && p.chain == 15u);
    CHECK(p.tooth[0] == -1);
    for (uint32_t d = 1; d <= 15; ++d) {
        const int32_t r = p.tooth[d];
        CHECK(r == static_cast<int32_t>(15u + d));  // teeth by ascending depth
        if (r < 0) continue;
        CHECK(p.token[r] == alt[d - 1u]);
        CHECK(p.depth[r] == d);
        CHECK(p.parent[r] == static_cast<int32_t>(d - 1u));
        CHECK(p.mask[r] == (p.mask[d - 1u] | (1u << r)));
    }
    CHECK(mg_plan_valid(p));
    check_masks(p);
}

void test_skip_and_truncate() {
    const int32_t chain[6] = {10, 11, 12, 13, 14, 15};
    const int32_t alt[6] = {-1, 11, 22, -1, 24, 25};  // depth 1: none, depth 2: == chain (skipped)
    MgTreePlan p;
    CHECK(mg_build_flat32(1, chain, 6, alt, kMaxTreeRows, &p).ok());
    CHECK(p.rows == 7u + 3u);
    CHECK(p.tooth[1] == -1 && p.tooth[2] == -1 && p.tooth[4] == -1);
    CHECK(p.tooth[3] == 7 && p.tooth[5] == 8 && p.tooth[6] == 9);
    CHECK(p.token[7] == 22 && p.token[8] == 24 && p.token[9] == 25);
    CHECK(mg_plan_valid(p));
    check_masks(p);
    // row budget k + 3: only the two shallowest teeth fit
    CHECK(mg_build_flat32(1, chain, 6, alt, 6 + 3, &p).ok());
    CHECK(p.rows == 9u && p.tooth[3] == 7 && p.tooth[5] == 8 && p.tooth[6] == -1);
    CHECK(mg_plan_valid(p));
    check_masks(p);
    // row budget k + 1: no teeth at all
    CHECK(mg_build_flat32(1, chain, 6, alt, 6 + 1, &p).ok());
    CHECK(p.rows == 7u && p.tooth[3] == -1);
    CHECK(mg_plan_valid(p));
}

void test_plan_valid_negatives() {
    const int32_t chain[4] = {10, 11, 12, 13};
    const int32_t alt[4] = {20, 21, -1, -1};
    MgTreePlan base;
    CHECK(mg_build_flat32(1, chain, 4, alt, kMaxTreeRows, &base).ok());
    CHECK(base.rows == 7u && mg_plan_valid(base));
    MgTreePlan p = base;
    p.mask[3] |= 1u << 5;  // chain row sees a tooth
    CHECK(!mg_plan_valid(p));
    p = base;
    p.mask[2] &= ~1u;  // chain row loses the anchor
    CHECK(!mg_plan_valid(p));
    p = base;
    p.parent[3] = 1;  // chain row skips a level
    CHECK(!mg_plan_valid(p));
    p = base;
    p.depth[4] = 3;  // chain depth inconsistent with position
    CHECK(!mg_plan_valid(p));
    p = base;
    p.token[5] = p.token[1];  // tooth (depth 1) duplicates the chain token
    CHECK(!mg_plan_valid(p));
    p = base;
    p.tooth[1] = -1;  // tooth row not registered
    CHECK(!mg_plan_valid(p));
    p = base;
    p.parent[0] = 0;
    CHECK(!mg_plan_valid(p));
    p = base;
    p.rows = 0;
    CHECK(!mg_plan_valid(p));
    p = base;
    p.rows = kMaxTreeRows + 1u;
    CHECK(!mg_plan_valid(p));
    // a tooth given a child (teeth are leaves)
    p = base;
    const uint32_t r = p.rows;
    p.token[r] = 99;
    p.depth[r] = 2;
    p.parent[r] = 5;
    p.mask[r] = p.mask[5] | (1u << r);
    p.tooth[2] = static_cast<int32_t>(r);
    p.rows = r + 1u;
    CHECK(!mg_plan_valid(p));
}

// ---- 4. acceptance + commit / rollback ----------------------------------------------------------------------------
struct Committed {
    MgAcceptResult acc;
    std::vector<int32_t> slot_tok;   // committed KV slot tokens pos0 .. pos0 + m - 1 (after the tooth fix-up)
    std::vector<uint32_t> slot_pos;  // their logical (RoPE) positions - pos0
};

// Verify the plan against `lm` given the committed history ending right before the anchor, then commit.
Committed verify_commit(const MgTreePlan& p, const std::vector<int32_t>& hist, uint32_t vocab) {
    std::vector<int32_t> target(p.rows);
    for (uint32_t r = 0; r < p.rows; ++r) {
        std::vector<int32_t> ctx(hist);
        const std::vector<int32_t> rc = row_context(p, r);
        ctx.insert(ctx.end(), rc.begin(), rc.end());
        target[r] = toy_lm(ctx, vocab);
    }
    Committed c;
    c.acc = mg_accept_greedy(p, target.data());
    // KV: tree row r lives in slot pos0 + r at logical position pos0 + depth(r)
    std::vector<int32_t> kv_tok(p.rows);
    std::vector<uint32_t> kv_pos(p.rows);
    for (uint32_t r = 0; r < p.rows; ++r) {
        kv_tok[r] = p.token[r];
        kv_pos[r] = p.depth[r];
    }
    const uint32_t m = c.acc.m;
    if (c.acc.tooth) {  // fix-up: move the accepted tooth row to the next contiguous slot
        kv_tok[m - 1u] = kv_tok[c.acc.path[m - 1u]];
        kv_pos[m - 1u] = kv_pos[c.acc.path[m - 1u]];
    }
    c.slot_tok.assign(kv_tok.begin(), kv_tok.begin() + m);  // rollback: seq_len = pos0 + m
    c.slot_pos.assign(kv_pos.begin(), kv_pos.begin() + m);
    return c;
}

void check_commit(const MgTreePlan& p, const Committed& c, const std::vector<int32_t>& hist, uint32_t vocab) {
    const MgAcceptResult& a = c.acc;
    const uint32_t m = a.m;
    CHECK(m >= 1u && m <= p.chain + 1u);
    CHECK(a.path[0] == 0u);
    for (uint32_t i = 1; i < m; ++i) {
        const uint32_t r = a.path[i];
        CHECK(r < p.rows);
        CHECK(p.depth[r] == i);
        CHECK(p.parent[r] == static_cast<int32_t>(a.path[i - 1u]));
        CHECK(a.emit[i - 1u] == p.token[r]);
        if (i + 1u < m) CHECK(r <= p.chain);  // only the last path row may be a tooth
    }
    CHECK(a.tooth == (m > 1u && a.path[m - 1u] > p.chain));
    if (!a.tooth) {
        for (uint32_t i = 0; i < m; ++i) CHECK(a.path[i] == i);  // a chain prefix: no KV move needed
    }
    // reference: sequential greedy decode of m tokens from the anchor
    std::vector<int32_t> seq(hist);
    seq.push_back(p.token[0]);
    for (uint32_t i = 0; i < m; ++i) {
        const int32_t g = toy_lm(seq, vocab);
        CHECK(a.emit[i] == g);
        seq.push_back(g);
    }
    // maximality: the walk stopped because neither the chain child nor the tooth matched the next greedy token
    if (!a.tooth && m - 1u < p.chain) {
        const int32_t g = a.emit[m - 1u];
        CHECK(p.token[m] != g);
        const int32_t t = p.tooth[m];
        if (t >= 0) CHECK(p.token[t] != g);
    }
    // committed KV = anchor + accepted drafts at contiguous logical positions
    CHECK(c.slot_tok.size() == m);
    for (uint32_t i = 0; i < m; ++i) {
        CHECK(c.slot_pos[i] == i);
        CHECK(c.slot_tok[i] == (i == 0 ? p.token[0] : a.emit[i - 1u]));
    }
}

void test_accept_cases() {
    const uint32_t V = 64;
    const std::vector<int32_t> hist = {3, 9, 27, 17};
    const int32_t anchor = 41;
    // greedy reference continuation g[0 .. 15]
    std::vector<int32_t> g, seq(hist);
    seq.push_back(anchor);
    for (int i = 0; i < 16; ++i) {
        g.push_back(toy_lm(seq, V));
        seq.push_back(g.back());
    }
    auto wrong = [&](int32_t t) { return static_cast<int32_t>((t + 1) % static_cast<int32_t>(V)); };
    const uint32_t k = 8;
    for (uint32_t j = 0; j <= k; ++j) {  // chain correct for the first j drafts
        std::vector<int32_t> chain(k);
        for (uint32_t t = 0; t < k; ++t) chain[t] = t < j ? g[t] : wrong(g[t]);
        MgTreePlan p;
        CHECK(mg_build_flat32(anchor, chain.data(), k, nullptr, kMaxTreeRows, &p).ok());
        const Committed c = verify_commit(p, hist, V);
        CHECK(c.acc.m == j + 1u && !c.acc.tooth);
        CHECK(c.acc.emit[j] == g[j]);  // bonus = target of the last accepted row
        check_commit(p, c, hist, V);
        // with the right tooth one level below the miss: tooth accept (unless the chain was fully accepted)
        std::vector<int32_t> alt(k, -1);
        if (j < k) alt[j] = g[j];
        CHECK(mg_build_flat32(anchor, chain.data(), k, alt.data(), kMaxTreeRows, &p).ok());
        const Committed ct = verify_commit(p, hist, V);
        if (j < k) {
            CHECK(ct.acc.tooth && ct.acc.m == j + 2u);
            CHECK(ct.acc.path[j + 1u] == static_cast<uint32_t>(p.tooth[j + 1u]));
            CHECK(ct.acc.emit[j] == g[j] && ct.acc.emit[j + 1u] == g[j + 1u]);
        } else {
            CHECK(!ct.acc.tooth && ct.acc.m == k + 1u);
        }
        check_commit(p, ct, hist, V);
        // a wrong tooth changes nothing
        if (j < k) alt[j] = wrong(wrong(g[j]));
        CHECK(mg_build_flat32(anchor, chain.data(), k, alt.data(), kMaxTreeRows, &p).ok());
        const Committed cw = verify_commit(p, hist, V);
        CHECK(cw.acc.m == j + 1u && !cw.acc.tooth);
        check_commit(p, cw, hist, V);
    }
}

void test_accept_random() {
    std::mt19937 rng(1234);
    uint32_t teeth = 0, full = 0, total = 0;
    for (int it = 0; it < 20000; ++it) {
        const uint32_t V = 3u + rng() % 6u;  // tiny vocab: frequent accepts and tooth hits
        std::vector<int32_t> hist(rng() % 6u);
        for (auto& x : hist) x = static_cast<int32_t>(rng() % V);
        const int32_t anchor = static_cast<int32_t>(rng() % V);
        const uint32_t k = 1u + rng() % kMaxDraftK;
        // drafts follow the greedy continuation with probability ~0.7, alts are random (or absent)
        std::vector<int32_t> seq(hist), chain(k), alt(k);
        seq.push_back(anchor);
        for (uint32_t t = 0; t < k; ++t) {
            const int32_t gt = toy_lm(seq, V);
            chain[t] = (rng() % 10u) < 7u ? gt : static_cast<int32_t>(rng() % V);
            alt[t] = (rng() % 3u) == 0u ? -1 : static_cast<int32_t>(rng() % V);
            seq.push_back(chain[t]);  // later drafts are conditioned on the drafted prefix
        }
        const uint32_t max_rows = k + 1u + rng() % (kMaxTreeRows - k);
        MgTreePlan p;
        if (!mg_build_flat32(anchor, chain.data(), k, (rng() & 1u) ? alt.data() : nullptr, max_rows, &p).ok()) {
            CHECK(false);
            continue;
        }
        CHECK(p.rows <= max_rows && p.rows <= kMaxTreeRows);
        CHECK(mg_plan_valid(p));
        check_masks(p);
        const Committed c = verify_commit(p, hist, V);
        check_commit(p, c, hist, V);
        teeth += c.acc.tooth ? 1u : 0u;
        full += c.acc.m == k + 1u ? 1u : 0u;
        ++total;
    }
    std::printf("  random plans: %u verified, %u tooth accepts, %u full accepts\n", total, teeth, full);
    CHECK(teeth > 100u && full > 100u);
}

// ---- 5. suffix automaton integration ------------------------------------------------------------------------------
void test_suffix_integration() {
    const std::vector<int32_t> motif = {100, 101, 102, 103, 104, 105, 106, 107};
    const uint32_t L = static_cast<uint32_t>(motif.size());
    auto make = [](std::vector<int32_t> stops) {
        return cache::create_suffix_automaton(4, 24, kMaxDraftK, 16, std::move(stops));
    };
    // history = motif x 3; the anchor (last committed token, already ingested as in spec_core) is motif[7]
    std::vector<int32_t> hist;
    for (int i = 0; i < 3; ++i) hist.insert(hist.end(), motif.begin(), motif.end());
    {
        auto sa = make({});
        sa->ingest(hist.data(), hist.size());
        CHECK(sa->last_match_len() == 2u * L);
        std::vector<int32_t> d(kMaxDraftK, -1);
        const uint32_t k = sa->propose(d.data(), kMaxDraftK);
        CHECK(k == L);  // the copy runs to the end of the history (match 16 < confident 24 caps at max(4, 16))
        for (uint32_t i = 0; i < k; ++i) CHECK(d[i] == motif[i % L]);
        CHECK(sa->propose(d.data(), 3) == 3u);  // honours max_k
        if (k == 0) return;
        // spec_core: suffix drafts -> a teeth-less flat32 plan (alt only for DFlash drafts)
        MgTreePlan p;
        CHECK(mg_build_flat32(hist.back(), d.data(), k, nullptr, kMaxTreeRows, &p).ok());
        CHECK(p.rows == k + 1u && mg_plan_valid(p));
        for (uint32_t r = 0; r <= kMaxDraftK; ++r) CHECK(p.tooth[r] == -1);
        check_masks(p);
        // a target that continues the period accepts the whole copy; a miss at depth 3 rolls back the rest
        std::vector<int32_t> target(p.rows);
        for (uint32_t r = 0; r < p.rows; ++r) target[r] = motif[(p.depth[r]) % L];
        MgAcceptResult a = mg_accept_greedy(p, target.data());
        CHECK(a.m == k + 1u && !a.tooth && a.emit[k] == motif[k % L]);
        for (uint32_t i = 0; i < k; ++i) CHECK(a.emit[i] == d[i] && a.path[i + 1u] == i + 1u);
        target[3] = 7;
        a = mg_accept_greedy(p, target.data());
        CHECK(a.m == 4u && a.emit[3] == 7 && !a.tooth);
        // commit: ingest the emitted tokens, the automaton keeps matching the period
        sa->record_outcome(k, a.m - 1u);
        sa->ingest(a.emit.data(), a.m);
        CHECK(sa->propose(d.data(), kMaxDraftK) == 0u);  // ... 102 7: no earlier occurrence
    }
    {  // stop ids: proposals stop strictly before a stop token
        auto sa = make({104});
        sa->ingest(hist.data(), hist.size());
        std::vector<int32_t> d(kMaxDraftK, -1);
        const uint32_t k = sa->propose(d.data(), kMaxDraftK);
        CHECK(k == 4u);
        for (uint32_t i = 0; i < k; ++i) CHECK(d[i] == motif[i]);
        MgTreePlan p;
        CHECK(k > 0 && mg_build_flat32(hist.back(), d.data(), k, nullptr, kMaxTreeRows, &p).ok() && mg_plan_valid(p));
    }
    {  // hysteresis: two full rejects park short matches; confident (>= 24) matches still propose
        auto sa = make({});
        sa->ingest(hist.data(), hist.size());
        std::vector<int32_t> d(kMaxDraftK, -1);
        CHECK(sa->propose(d.data(), kMaxDraftK) == L);
        sa->record_outcome(L, 0);
        CHECK(sa->propose(d.data(), kMaxDraftK) == L);  // one reject is tolerated
        sa->record_outcome(L, 0);
        CHECK(sa->propose(d.data(), kMaxDraftK) == 0u);  // match 16 < 24 during the cooldown -> DFlash-2 takes over
        for (int i = 0; i < 2; ++i) sa->ingest(motif.data(), motif.size());
        CHECK(sa->last_match_len() >= 24u);
        CHECK(sa->propose(d.data(), kMaxDraftK) == L);
        sa->record_outcome(L, 2);  // an accept clears the cooldown
        CHECK(sa->propose(d.data(), kMaxDraftK) == L);
    }
}

// Greedy walk over an arbitrary parent tree (any branching factor): accepted rows, then the bonus token.
std::vector<int32_t> walk_tree(const MgTreePlan& p, const std::array<int32_t, kMaxTreeRows>& target) {
    std::vector<int32_t> out;
    uint32_t cur = 0;
    for (;;) {
        int32_t next = -1;
        for (uint32_t c = cur + 1; c < p.rows && next < 0; ++c) {
            if (p.parent[c] == static_cast<int32_t>(cur) && p.token[c] == target[cur]) next = static_cast<int32_t>(c);
        }
        if (next < 0) break;
        out.push_back(static_cast<int32_t>(next));
        cur = static_cast<uint32_t>(next);
    }
    out.push_back(target[cur]);
    return out;
}

// Early rejection is lossless: the greedy walk over surviving rows only equals the walk over all rows. 500 random
// trees (chains, combs, multi-branch), logits drawn from few levels (so exact ties are common) with NaN / -inf.
void test_early_reject() {
    std::mt19937 rng(0xEA51u);
    constexpr uint32_t V = 24;
    uint32_t saved = 0, total = 0, multi = 0;
    for (uint32_t trial = 0; trial < 500; ++trial) {
        MgTreePlan p{};
        const uint32_t kind = trial % 3u;
        if (kind < 2u) {
            const uint32_t k = 1u + rng() % kMaxDraftK;
            std::array<int32_t, kMaxDraftK> chain{}, alt{};
            for (uint32_t i = 0; i < kMaxDraftK; ++i) {
                chain[i] = static_cast<int32_t>(rng() % V);
                alt[i] = static_cast<int32_t>(rng() % V);
            }
            CHECK(mg_build_flat32(1, chain.data(), k, kind == 1u ? alt.data() : nullptr, kMaxTreeRows, &p).ok());
        } else {
            p.rows = 2u + rng() % (kMaxTreeRows - 1u);
            p.parent[0] = -1;
            for (uint32_t r = 1; r < p.rows; ++r) {
                p.parent[r] = static_cast<int32_t>(rng() % r);
                p.token[r] = static_cast<int32_t>(rng() % V);
            }
            ++multi;
        }
        const uint32_t levels = 2u + rng() % 12u;
        std::vector<float> full(size_t(p.rows) * V);
        for (uint32_t r = 0; r < p.rows; ++r) {
            for (uint32_t v = 0; v < V; ++v) full[size_t(r) * V + v] = static_cast<float>(rng() % levels);
            if (rng() % 7u == 0u) full[size_t(r) * V + rng() % V] = std::numeric_limits<float>::quiet_NaN();
            if (rng() % 7u == 0u) full[size_t(r) * V + rng() % V] = -std::numeric_limits<float>::infinity();
            // half the rows prefer one of their children, so long accepted paths occur too
            for (uint32_t c = r + 1; c < p.rows; ++c) {
                if (p.parent[c] == static_cast<int32_t>(r) && rng() % 2u == 0u) {
                    full[size_t(r) * V + static_cast<uint32_t>(p.token[c])] = 100.0f;
                    break;
                }
            }
        }
        std::array<int32_t, kMaxTreeRows> target{};
        for (uint32_t r = 0; r < p.rows; ++r) target[r] = mg_argmax_biased(full.data() + size_t(r) * V, V, {});
        // seeds: a random-order set holding every tree token plus a few others
        std::vector<int32_t> seeds;
        auto add = [&](int32_t t) {
            if (std::find(seeds.begin(), seeds.end(), t) == seeds.end()) seeds.push_back(t);
        };
        for (uint32_t r = 0; r < p.rows; ++r) add(p.token[r]);
        for (uint32_t i = rng() % 8u; i > 0; --i) add(static_cast<int32_t>(rng() % V));
        std::shuffle(seeds.begin(), seeds.end(), rng);
        const uint32_t S = static_cast<uint32_t>(seeds.size());
        std::vector<float> sl(size_t(p.rows) * S);
        for (uint32_t r = 0; r < p.rows; ++r) {
            for (uint32_t j = 0; j < S; ++j) sl[size_t(r) * S + j] = full[size_t(r) * V + static_cast<uint32_t>(seeds[j])];
        }
        for (const float margin : {0.0f, 0.5f}) {
            std::array<uint32_t, kMaxTreeRows> act{};
            const uint32_t n = mg_early_reject(p, sl.data(), S, seeds.data(), S, margin, act);
            CHECK(n >= 1u && n <= p.rows && act[0] == 0u);
            std::array<int32_t, kMaxTreeRows> pruned{};
            pruned.fill(-1);
            for (uint32_t i = 0; i < n; ++i) {
                CHECK(i == 0 || act[i] > act[i - 1]);
                pruned[act[i]] = target[act[i]];
            }
            CHECK(walk_tree(p, pruned) == walk_tree(p, target));
            if (kind < 2u) {
                const MgAcceptResult a = mg_accept_greedy(p, target.data()), b = mg_accept_greedy(p, pruned.data());
                CHECK(a.m == b.m && a.tooth == b.tooth && a.path == b.path && a.emit == b.emit);
            }
            if (margin == 0.0f) {
                saved += p.rows - n;
                total += p.rows;
            }
        }
    }
    CHECK(saved > total / 4u && multi > 100u);
    std::printf("  early reject: %u / %u rows pruned over 500 random trees\n", saved, total);
}

// ---- 6. Wave 7 Mode B (T > 0) multi-branch comb tree verification (`mg_accept_sampled_tree`) ----------------------
void test_sampled_tree_spec() {
    using armature::cache::ProbEntry;
    using armature::cache::SparseDist;

    // 6a. Argument validation
    {
        const int32_t chain[2] = {1, 2};
        const int32_t alt[2]   = {3, 4};
        MgTreePlan p{};
        CHECK(mg_build_flat32(0, chain, 2, alt, kMaxTreeRows, &p).ok());
        std::vector<SparseDist> dists(p.rows, SparseDist::deterministic(1));
        std::vector<double> draws(p.rows, 0.25);
        MgAcceptResult out{};
        CHECK(!mg_accept_sampled_tree(p, dists, draws, nullptr).ok());
        CHECK(!mg_accept_sampled_tree(p, std::span<const SparseDist>(dists.data(), p.rows - 1u), draws, &out).ok());
        CHECK(!mg_accept_sampled_tree(p, dists, std::span<const double>(draws.data(), p.rows - 1u), &out).ok());
        draws[0] = 1.0;
        CHECK(!mg_accept_sampled_tree(p, dists, draws, &out).ok());
        draws[0] = -0.1;
        CHECK(!mg_accept_sampled_tree(p, dists, draws, &out).ok());
        MgTreePlan bad = p;
        bad.rows = 0;
        draws[0] = 0.25;
        CHECK(!mg_accept_sampled_tree(bad, dists, draws, &out).ok());
    }

    // 6b. u == 0.0 zero-probability rejection guard (neither #1 chain nor #2 tooth with p == 0 may be accepted)
    {
        const int32_t chain[2] = {0, 1};
        const int32_t alt[2]   = {2, 3};
        MgTreePlan p{};
        CHECK(mg_build_flat32(5, chain, 2, alt, kMaxTreeRows, &p).ok());
        CHECK(p.rows == 5u && p.tooth[1] == 3 && p.tooth[2] == 4);

        // Root target puts 0 mass on chain[0] (0) and tooth[1] (2); only tokens 4 and 5 have mass.
        std::vector<SparseDist> dists(p.rows);
        dists[0].entries = {ProbEntry{4, 0.4}, ProbEntry{5, 0.6}};
        for (uint32_t r = 1; r < p.rows; ++r) {
            dists[r].entries = {ProbEntry{4, 0.5}, ProbEntry{5, 0.5}};
        }
        std::vector<double> zeros(p.rows, 0.0);
        MgAcceptResult acc{};
        CHECK(mg_accept_sampled_tree(p, dists, zeros, &acc).ok());
        CHECK(acc.m == 1u && !acc.tooth && acc.path[0] == 0u && acc.emit[0] == 4);

        // Chain child (0) has p == 0, tooth child (2) has p == 0.3: u == 0.0 rejects #1 and accepts #2 tooth!
        dists[0].entries = {ProbEntry{2, 0.3}, ProbEntry{4, 0.7}};
        dists[3].entries = {ProbEntry{6, 1.0}};  // row 3 = tooth[1]
        CHECK(mg_accept_sampled_tree(p, dists, zeros, &acc).ok());
        CHECK(acc.m == 2u && acc.tooth && acc.path[0] == 0u && acc.path[1] == 3u);
        CHECK(acc.emit[0] == 2 && acc.emit[1] == 6);
    }

    // 6c. Tooth-acceptance path + KV fix-up invariants across all comb depths
    {
        const int32_t chain[4] = {10, 11, 12, 13};
        const int32_t alt[4]   = {20, 21, 22, 23};
        MgTreePlan p{};
        CHECK(mg_build_flat32(1, chain, 4, alt, kMaxTreeRows, &p).ok());
        CHECK(p.rows == 9u);

        for (uint32_t d = 1; d <= 4; ++d) {
            // Force acceptance along chain rows 1..d-1, then reject chain row d, accept tooth at depth d.
            std::vector<SparseDist> dists(p.rows);
            for (uint32_t r = 0; r < p.rows; ++r) {
                dists[r].entries = {ProbEntry{10, 0.25}, ProbEntry{11, 0.25}, ProbEntry{12, 0.25}, ProbEntry{13, 0.25}};
            }
            for (uint32_t j = 1; j < d; ++j) {
                dists[j - 1u] = SparseDist::deterministic(chain[j - 1u]);
            }
            // At parent = chain row (d - 1), give 0.4 to chain[d - 1] and 0.6 to alt[d - 1].
            const int32_t c_tok = chain[d - 1u];
            const int32_t t_tok = alt[d - 1u];
            dists[d - 1u].entries = {ProbEntry{c_tok, 0.4}, ProbEntry{t_tok, 0.6}};
            const uint32_t t_row = static_cast<uint32_t>(p.tooth[d]);
            dists[t_row] = SparseDist::deterministic(99);

            std::vector<double> draws(p.rows, 0.1);
            draws[d - 1u] = 0.5;   // >= 0.4 => reject chain[d - 1] (node idx d - 1)
            draws[t_row - 1u] = 0.1;  // tooth residual prob = 0.6 / 0.6 = 1.0 => accept tooth!
            MgAcceptResult acc{};
            CHECK(mg_accept_sampled_tree(p, dists, draws, &acc).ok());
            CHECK(acc.m == d + 1u);
            CHECK(acc.tooth);
            CHECK(acc.path[0] == 0u);
            for (uint32_t j = 1; j < d; ++j) {
                CHECK(acc.path[j] == j && acc.emit[j - 1u] == chain[j - 1u]);
            }
            CHECK(acc.path[d] == t_row);
            CHECK(acc.emit[d - 1u] == t_tok);
            CHECK(acc.emit[d] == 99);

            // Simulate KV tooth fix-up move (row = acc.path[m - 1] -> slot m - 1) and check contiguous slots.
            std::vector<int32_t> kv_tok(p.rows);
            std::vector<uint32_t> kv_pos(p.rows);
            for (uint32_t r = 0; r < p.rows; ++r) {
                kv_tok[r] = p.token[r];
                kv_pos[r] = p.depth[r];
            }
            kv_tok[acc.m - 1u] = kv_tok[acc.path[acc.m - 1u]];
            kv_pos[acc.m - 1u] = kv_pos[acc.path[acc.m - 1u]];
            for (uint32_t i = 0; i < acc.m; ++i) {
                CHECK(kv_pos[i] == i);
                CHECK(kv_tok[i] == (i == 0 ? p.token[0] : acc.emit[i - 1u]));
            }
        }
    }

    // 6d. Deterministic 60,000-trial statistical distribution check: mg_accept_sampled_tree over a #1+#2 comb tree
    //     vs direct MgSampler::sample (TVD < 0.01 on depth-1 marginal and joint (t1, t2) pair distribution!).
    {
        constexpr uint32_t V = 6;
        constexpr uint32_t kTrials = 60000;
        SamplingParams sp{};
        sp.temperature = 0.85f;
        sp.top_k       = 5;
        sp.top_p       = 0.95f;
        sp.min_p       = 0.02f;

        // Distinct non-degenerate logit rows conditioned on prefix tokens so every path has a different target dist.
        const std::array<float, V> root_logits = {1.8f, 1.4f, 0.9f, 0.3f, -0.4f, -2.5f};
        auto next_logits = [&](int32_t prev_tok) {
            std::array<float, V> lg{};
            for (uint32_t v = 0; v < V; ++v) {
                lg[v] = 1.6f * std::sin(0.9f * float(prev_tok + 1) + 1.3f * float(v)) + 0.5f * float((v + prev_tok) % 3);
            }
            return lg;
        };

        // Build comb tree: chain = [0, 2, 1], alt = [1, 3, 4] (every depth has both #1 and #2).
        const int32_t chain[3] = {0, 2, 1};
        const int32_t alt[3]   = {1, 3, 4};
        MgTreePlan p{};
        CHECK(mg_build_flat32(5, chain, 3, alt, kMaxTreeRows, &p).ok());
        CHECK(p.rows == 7u);

        MgSampler sampler;
        std::vector<SparseDist> row_dists(p.rows);
        sampler.build(root_logits.data(), V, sp);
        row_dists[0] = sampler.to_sparse_dist();

        // Exact reference probabilities P(t1) and P(t1, t2) directly from MgSampler.
        std::array<double, V> p_t1{};
        for (uint32_t v = 0; v < V; ++v) p_t1[v] = sampler.prob_of(static_cast<int32_t>(v));
        std::array<std::array<double, V>, V> p_pair{};
        std::array<MgSampler, V> cond_samplers{};
        for (uint32_t t1 = 0; t1 < V; ++t1) {
            const auto lg = next_logits(static_cast<int32_t>(t1));
            cond_samplers[t1].build(lg.data(), V, sp);
            for (uint32_t t2 = 0; t2 < V; ++t2) {
                p_pair[t1][t2] = p_t1[t1] * cond_samplers[t1].prob_of(static_cast<int32_t>(t2));
            }
        }
        // Populate row_dists for draft rows 1..6 conditioned on each row's last token (toy Markov target).
        for (uint32_t r = 1; r < p.rows; ++r) {
            const auto lg = next_logits(p.token[r]);
            sampler.build(lg.data(), V, sp);
            row_dists[r] = sampler.to_sparse_dist();
        }

        // Collect empirical counts from mg_accept_sampled_tree (if m == 1, sample t2 directly via MgSampler so
        // every trial produces a (t1, t2) pair — exactly matching serving when a round emits 1 vs >=2 tokens!).
        std::array<uint64_t, V> cnt_t1{};
        std::array<std::array<uint64_t, V>, V> cnt_pair{};
        std::array<uint64_t, V> direct_t1{};
        uint64_t tooth_hits = 0, multi_hits = 0;
        uint64_t ctr_tree = 0, ctr_dir = 0;
        std::vector<double> draws(p.rows);

        MgSampler root_sampler;
        root_sampler.build(root_logits.data(), V, sp);

        for (uint32_t tr = 0; tr < kTrials; ++tr) {
            for (uint32_t r = 0; r < p.rows; ++r) {
                draws[r] = mg_philox_uniform(0x57A75ULL, 0x4D47u, ctr_tree++);
            }
            MgAcceptResult acc{};
            CHECK(mg_accept_sampled_tree(p, row_dists, draws, &acc).ok());
            CHECK(acc.m >= 1u && acc.m <= p.chain + 1u);
            const int32_t t1 = acc.emit[0];
            CHECK(t1 >= 0 && static_cast<uint32_t>(t1) < V);
            cnt_t1[static_cast<uint32_t>(t1)] += 1;
            int32_t t2 = -1;
            if (acc.m >= 2u) {
                t2 = acc.emit[1];
                multi_hits += 1;
            } else {
                t2 = cond_samplers[static_cast<uint32_t>(t1)].sample(
                    mg_philox_uniform(0x57A75ULL, 0x4D47u, ctr_tree++));
            }
            CHECK(t2 >= 0 && static_cast<uint32_t>(t2) < V);
            cnt_pair[static_cast<uint32_t>(t1)][static_cast<uint32_t>(t2)] += 1;
            if (acc.tooth) tooth_hits += 1;

            // Direct MgSampler::sample baseline
            const int32_t d1 = root_sampler.sample(mg_philox_uniform(0xD1EC7ULL, 0x4D47u, ctr_dir++));
            direct_t1[static_cast<uint32_t>(d1)] += 1;
        }

        double tvd_t1_exact = 0.0, tvd_t1_direct = 0.0, tvd_pair = 0.0;
        for (uint32_t t1 = 0; t1 < V; ++t1) {
            const double emp = double(cnt_t1[t1]) / double(kTrials);
            const double dir = double(direct_t1[t1]) / double(kTrials);
            tvd_t1_exact  += std::fabs(emp - p_t1[t1]);
            tvd_t1_direct += std::fabs(emp - dir);
            for (uint32_t t2 = 0; t2 < V; ++t2) {
                tvd_pair += std::fabs(double(cnt_pair[t1][t2]) / double(kTrials) - p_pair[t1][t2]);
            }
        }
        tvd_t1_exact  *= 0.5;
        tvd_t1_direct *= 0.5;
        tvd_pair      *= 0.5;
        std::printf("  sampled comb tree (%u trials): TVD(t1)=%.5f, TVD(vs MgSampler)=%.5f, TVD(t1,t2)=%.5f, "
                    "multi=%llu, teeth=%llu\n",
                    kTrials, tvd_t1_exact, tvd_t1_direct, tvd_pair,
                    static_cast<unsigned long long>(multi_hits),
                    static_cast<unsigned long long>(tooth_hits));
        CHECK(tvd_t1_exact < 0.01);
        CHECK(tvd_t1_direct < 0.01);
        CHECK(tvd_pair < 0.01);
        CHECK(tooth_hits > 1000u && multi_hits > 5000u);
    }
}

} // namespace

int main() {
    test_early_reject();
    test_args();
    test_chain_only();
    test_full_comb();
    test_skip_and_truncate();
    test_plan_valid_negatives();
    test_accept_cases();
    test_accept_random();
    test_suffix_integration();
    test_sampled_tree_spec();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_tree_spec: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_tree_spec: all checks passed\n");
    return 0;
}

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
    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_tree_spec: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_tree_spec: all checks passed\n");
    return 0;
}

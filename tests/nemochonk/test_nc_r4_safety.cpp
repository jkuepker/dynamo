// tests/nemochonk/test_nc_r4_safety.cpp — Round 4 regression & deterministic-seed randomized property tests:
//   1. NcStatePool: OOB slot >= max_slots_ in capture_snapshot / capture_checkpoint_snapshot,
//      negative & OOB release_page(pid), and multi-threaded concurrent alloc/release/capture/restore
//      page-conservation property test (`count(page_refs > 0) + free_pages == num_pages`).
//   2. nc_estimate_workspace_bytes / nc_estimate_per_slot_state_bytes & wired_budget_exceeded:
//      canonical sizing checks + deterministic overflow-safe property test against 128-bit oracle.
//   3. NemoChonkGraph / eval_prompt_logprobs bounds validators:
//      targeted negative/vocab/INT32_MAX/max_model_len+1/spec_record overflow checks + randomized property test.

#include "dynamo/model_registry.hpp"
#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_graph.hpp"
#include "models/nemochonk/nc_state.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace dynamo::nemochonk {

// Friend peer for targeted negative/OOB release_page & alloc_page testing without exposing internals.
struct NcStatePoolTestPeer {
    static int32_t alloc_page(NcStatePool& p) { return p.alloc_page(); }
    static void    release_page(NcStatePool& p, int32_t pid) noexcept { p.release_page(pid); }
};

} // namespace dynamo::nemochonk

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

int g_failures = 0;

#define NC_R4_CHECK(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

NcConfig make_tiny_pool_cfg() {
    NcConfig cfg{};
    cfg.num_gdp        = 1;
    cfg.num_dsa        = 1;
    cfg.has_mtp        = true;
    cfg.gdp_v_heads    = 1;
    cfg.gdp_qk_heads   = 1;
    cfg.dsa_head_dim   = 16;
    cfg.index_head_dim = 8;
    return cfg;
}

// 1a. Targeted regression tests: OOB slot pre-check & negative/OOB release_page(pid).
void test_nc_state_oob_and_release_page(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kSlots     = 4;
    constexpr uint32_t kPageTok   = 16;
    constexpr uint32_t kMaxLen    = 128;
    constexpr uint32_t kSpec      = 3;
    constexpr uint32_t kPoolPages = 24;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    for (bool snaps_on : {false, true}) {
        NcPoolOptions opts{};
        opts.factor_tape        = true;
        opts.snapshot_ram_bytes = snaps_on ? (256u << 10) : 0u;
        std::unique_ptr<NcStatePool> pool;
        NC_R4_CHECK(NcStatePool::create(dev, cfg, kSlots, kMaxLen, kPageTok, page_bytes * kPoolPages, kSpec, &pool,
                                        opts)
                        .ok(),
                    "NcStatePool::create");
        if (!pool) return;

        // OOB slots: previously read slots_[slot].seq_len BEFORE checking slot >= max_slots_!
        const std::vector<int32_t> toks(kPageTok, 7);
        const armature::cache::RecurrentEntryMeta meta{};
        for (uint32_t bad_slot : {kSlots, kSlots + 1u, 999u, UINT32_MAX}) {
            const Status s1 = pool->capture_snapshot(bad_slot, toks, meta, false);
            const Status s2 = pool->capture_checkpoint_snapshot(bad_slot, toks, meta, true);
            const Status s3 = pool->restore_snapshot(bad_slot, toks, nullptr, nullptr);
            NC_R4_CHECK(!s1.ok() && s1.code == ErrorCode::InvalidArgument, "capture_snapshot OOB slot rejected");
            NC_R4_CHECK(!s2.ok() && s2.code == ErrorCode::InvalidArgument,
                        "capture_checkpoint_snapshot OOB slot rejected");
            NC_R4_CHECK(!s3.ok() && s3.code == ErrorCode::InvalidArgument, "restore_snapshot OOB slot rejected");
        }

        // Negative & OOB release_page(pid): must be a safe no-op without wrapping to SIZE_MAX.
        const uint32_t free_before = pool->free_pages();
        for (int32_t bad_pid : {-1, -2, -1024, INT32_MIN, static_cast<int32_t>(pool->num_pages()),
                                static_cast<int32_t>(pool->num_pages() + 100u), INT32_MAX}) {
            NcStatePoolTestPeer::release_page(*pool, bad_pid);
        }
        NC_R4_CHECK(pool->free_pages() == free_before, "bad release_page calls must not alter free_pages");
        NC_R4_CHECK(pool->check_invariants(), "invariants hold after bad release_page calls");

        // Double-release of a valid page must also be a safe no-op (never push duplicate pid to free_pages_).
        const int32_t pid = NcStatePoolTestPeer::alloc_page(*pool);
        NC_R4_CHECK(pid >= 0 && pool->page_refs(pid) == 1u, "alloc_page allocates refcount 1");
        NcStatePoolTestPeer::release_page(*pool, pid);
        NcStatePoolTestPeer::release_page(*pool, pid);
        NC_R4_CHECK(pool->page_refs(pid) == 0u && pool->free_pages() == free_before,
                    "double release_page is idempotent");
        NC_R4_CHECK(pool->check_invariants(), "invariants hold after double release_page");
    }
    std::printf("[PASS] test_nc_state_oob_and_release_page\n");
}

// 1b. Multi-threaded randomized property test: concurrent alloc_page/release_page/capture/restore/decode.
void test_nc_state_concurrent_property(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kSlots     = 8;
    constexpr uint32_t kPageTok   = 16;
    constexpr uint32_t kMaxLen    = 128;
    constexpr uint32_t kSpec      = 3;
    constexpr uint32_t kPoolPages = 32;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    NcPoolOptions opts{};
    opts.factor_tape        = true;
    opts.snapshot_ram_bytes = 256u << 10;
    std::unique_ptr<NcStatePool> pool;
    NC_R4_CHECK(NcStatePool::create(dev, cfg, kSlots, kMaxLen, kPageTok, page_bytes * kPoolPages, kSpec, &pool, opts)
                    .ok(),
                "NcStatePool::create concurrent");
    if (!pool) return;

    // Assign 2 disjoint slots to each of 4 worker threads, plus concurrent raw alloc/release & snapshot traffic
    // hitting the shared page_refs_ / free_pages_ / snaps_ structures under contention.
    constexpr uint32_t kThreads    = 4;
    constexpr uint32_t kOpsPerThr  = 400;
    std::atomic<uint32_t> bad_checks{0};

    // Pre-acquire each thread's own slots so slot lifecycle ownership is clean while pool-wide page/snapshot
    // refcounts are hammered concurrently from all 4 threads!
    std::vector<uint32_t> thr_slots(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        NC_R4_CHECK(pool->acquire_any_slot(&thr_slots[t]).ok(), "acquire worker slot");
    }

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::mt19937_64 rng(0xC0FFEE1234ull + uint64_t(tid) * 0x9E3779B97F4A7C15ull);
            const uint32_t slot = thr_slots[tid];
            std::vector<int32_t> cur_toks;
            std::vector<std::vector<int32_t>> known_keys;

            for (uint32_t step = 0; step < kOpsPerThr; ++step) {
                const uint32_t op = static_cast<uint32_t>(rng() % 100u);
                if (op < 30u) {
                    // Grow sequence by 1..2 pages via ensure_writable + commit_tokens.
                    const uint32_t add = kPageTok * (1u + static_cast<uint32_t>(rng() % 2u));
                    const uint32_t len = static_cast<uint32_t>(cur_toks.size());
                    if (len + add > kMaxLen) {
                        pool->reset_slot(slot);
                        cur_toks.clear();
                    } else if (pool->ensure_writable(slot, len, len + add).ok()) {
                        const int32_t tok = static_cast<int32_t>(rng() % 4u);
                        for (uint32_t j = 0; j < add; ++j) cur_toks.push_back(tok);
                        pool->commit_tokens(slot, len + add);
                    }
                } else if (op < 55u) {
                    // Capture snapshot (both exact and checkpoint variants) or OOB probe.
                    if (!cur_toks.empty() && (cur_toks.size() % kPageTok) == 0u) {
                        const bool ckpt = (rng() % 3u) == 0u;
                        const bool pin  = (rng() % 4u) == 0u;
                        Status st = ckpt ? pool->capture_checkpoint_snapshot(slot, cur_toks, {}, pin)
                                         : pool->capture_snapshot(slot, cur_toks, {}, pin);
                        if (st.ok() && known_keys.size() < 32u) {
                            known_keys.push_back(cur_toks);
                        }
                    } else {
                        // Also hammer OOB slot capture under concurrency.
                        const std::vector<int32_t> dummy(kPageTok, 1);
                        if (pool->capture_checkpoint_snapshot(kSlots + tid, dummy, {}, false).ok()) {
                            bad_checks.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } else if (op < 75u && !known_keys.empty()) {
                    // Restore a previously captured snapshot.
                    const auto& key = known_keys[rng() % known_keys.size()];
                    const size_t hit = pool->find_snapshot(key, key.size());
                    if (hit > 0u) {
                        const std::span<const int32_t> prefix(key.data(), hit);
                        if (pool->restore_snapshot(slot, prefix, nullptr, nullptr).ok()) {
                            cur_toks.assign(prefix.begin(), prefix.end());
                        }
                    }
                } else if (op < 88u) {
                    // Concurrent negative/OOB release_page safety under active slot/snapshot churn.
                    NcStatePoolTestPeer::release_page(*pool, -1);
                    NcStatePoolTestPeer::release_page(*pool, INT32_MIN);
                    NcStatePoolTestPeer::release_page(*pool, static_cast<int32_t>(kPoolPages + 7u));
                } else if (op < 95u) {
                    // Reset slot and verify page conservation.
                    pool->reset_slot(slot);
                    cur_toks.clear();
                } else {
                    // Concurrent invariant audit & stats read.
                    if (!pool->check_invariants()) {
                        bad_checks.fetch_add(1, std::memory_order_relaxed);
                    }
                    (void)pool->snapshot_stats();
                    (void)pool->free_pages();
                }
            }
            pool->free_slot(slot);
        });
    }
    for (auto& th : workers) th.join();

    NC_R4_CHECK(bad_checks.load() == 0u, "zero invariant violations during 4-thread storm");
    NC_R4_CHECK(pool->check_invariants(), "invariants hold after concurrent storm");

    // Phase 2: direct 4-thread concurrent raw alloc_page / release_page conservation storm.
    {
        std::vector<std::thread> raw_workers;
        raw_workers.reserve(kThreads);
        for (uint32_t tid = 0; tid < kThreads; ++tid) {
            raw_workers.emplace_back([&, tid]() {
                std::mt19937_64 rng(0xFACE1234ull + uint64_t(tid) * 0x9E3779B97F4A7C15ull);
                std::vector<int32_t> held;
                for (uint32_t step = 0; step < 300u; ++step) {
                    if (held.size() < 6u && (rng() % 2u) == 0u) {
                        const int32_t pid = NcStatePoolTestPeer::alloc_page(*pool);
                        if (pid >= 0) held.push_back(pid);
                    } else if (!held.empty()) {
                        const size_t idx = static_cast<size_t>(rng() % held.size());
                        NcStatePoolTestPeer::release_page(*pool, held[idx]);
                        held.erase(held.begin() + static_cast<std::ptrdiff_t>(idx));
                    }
                    if ((step % 15u) == 0u) {
                        NcStatePoolTestPeer::release_page(*pool, -1);
                        NcStatePoolTestPeer::release_page(*pool, static_cast<int32_t>(kPoolPages + tid));
                    }
                }
                for (int32_t pid : held) NcStatePoolTestPeer::release_page(*pool, pid);
            });
        }
        for (auto& th : raw_workers) th.join();
    }
    NC_R4_CHECK(pool->check_invariants(), "invariants hold after 4-thread raw alloc_page/release_page storm");

    // Verify exact conservation: sum(page_refs > 0) + free_pages == num_pages.
    uint32_t in_use = 0;
    for (uint32_t pid = 0; pid < pool->num_pages(); ++pid) {
        if (pool->page_refs(static_cast<int32_t>(pid)) > 0u) ++in_use;
    }
    NC_R4_CHECK(in_use + pool->free_pages() == pool->num_pages(),
                "page conservation: in_use + free_pages == num_pages");

    // Reclaim every page (including snapshot-pinned pages) to prove zero pages leaked.
    uint32_t reclaimed = 0;
    std::vector<uint32_t> held;
    while (reclaimed < pool->num_pages()) {
        uint32_t s = 0;
        NC_R4_CHECK(pool->acquire_any_slot(&s).ok(), "reclaim acquire slot");
        const uint32_t pages_take = std::min<uint32_t>(kMaxLen / kPageTok, pool->num_pages() - reclaimed);
        NC_R4_CHECK(pool->ensure_capacity(s, pages_take * kPageTok).ok(), "reclaim pages");
        reclaimed += pages_take;
        held.push_back(s);
    }
    NC_R4_CHECK(pool->free_pages() == 0u && pool->check_invariants(), "all pages accounted for");
    for (uint32_t s : held) pool->free_slot(s);
    NC_R4_CHECK(pool->free_pages() == pool->num_pages() && pool->check_invariants(),
                "all pages returned to free list");
    std::printf("[PASS] test_nc_state_concurrent_property (4 threads x %u ops)\n", kOpsPerThr);
}

// 2. Wired-budget accounting & nc_estimate_workspace_bytes overflow-safe property test.
void test_workspace_and_wired_budget_property() {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const NcConfig canon_no_mtp = nc_canonical_config(false);
    const NcConfig canon_mtp    = nc_canonical_config(true);

    const uint64_t ws_no_mtp = nc_estimate_workspace_bytes(canon_no_mtp);
    const uint64_t ws_mtp    = nc_estimate_workspace_bytes(canon_mtp);
    const uint64_t per_slot  = nc_estimate_per_slot_state_bytes(canon_no_mtp);

    std::printf("[INFO] NemoChonk canonical wired estimates: ws_no_mtp=%.1f MiB, ws_mtp=%.1f MiB, per_slot=%.2f MiB\n",
                double(ws_no_mtp) / double(kMiB), double(ws_mtp) / double(kMiB), double(per_slot) / double(kMiB));

    NC_R4_CHECK(ws_no_mtp >= 700ULL * kMiB && ws_no_mtp <= 900ULL * kMiB,
                "canonical NemoChonk workspace estimate ~800 MiB");
    NC_R4_CHECK(ws_mtp > ws_no_mtp && ws_mtp <= 1150ULL * kMiB, "MTP workspace strictly larger than non-MTP");
    NC_R4_CHECK(per_slot >= 45ULL * kMiB && per_slot <= 55ULL * kMiB,
                "canonical NemoChonk per-slot GDP state ~49.1 MiB");

    // Targeted overflow checks on nc_estimate_workspace_bytes & nc_estimate_per_slot_state_bytes.
    {
        NcConfig extreme = canon_mtp;
        extreme.dim               = UINT32_MAX;
        extreme.num_residuals     = UINT32_MAX;
        extreme.gdp_qk_heads      = UINT32_MAX;
        extreme.gdp_v_heads       = UINT32_MAX;
        extreme.dsa_heads         = UINT32_MAX;
        extreme.num_experts       = UINT32_MAX;
        extreme.hidden_dim        = UINT32_MAX;
        extreme.expert_latent_dim = UINT32_MAX;
        const uint64_t ws_ov = nc_estimate_workspace_bytes(extreme, UINT32_MAX);
        const uint64_t ps_ov = nc_estimate_per_slot_state_bytes(extreme, UINT32_MAX, UINT32_MAX, 1u);
        NC_R4_CHECK(ws_ov == UINT64_MAX, "extreme NcConfig workspace saturates to UINT64_MAX");
        NC_R4_CHECK(ps_ov == UINT64_MAX, "extreme NcConfig per-slot state saturates to UINT64_MAX");
    }

    // Targeted overflow checks on wired_budget_exceeded().
    {
        bool ov = false;
        uint64_t tot = 0;
        NC_R4_CHECK(wired_budget_exceeded(100ULL << 30, 50ULL << 30, ws_no_mtp, UINT64_MAX, per_slot, &tot, &ov) &&
                        ov && tot == UINT64_MAX,
                    "max_num_seqs * per_slot overflow rejected");
        NC_R4_CHECK(wired_budget_exceeded(100ULL << 30, UINT64_MAX - 1024ULL, 2048ULL, 1ULL, 0ULL, &tot, &ov) && ov,
                    "weights + workspace overflow rejected");
        NC_R4_CHECK(!wired_budget_exceeded(100ULL << 30, 50ULL << 30, ws_no_mtp, 16ULL, per_slot, &tot, &ov) && !ov,
                    "canonical 50 GiB + 800 MiB + 16*49 MiB fits 100 GiB");
        NC_R4_CHECK(wired_budget_exceeded(51ULL << 30, 50ULL << 30, ws_no_mtp, 16ULL, per_slot, &tot, &ov) && !ov,
                    "workspace + slots pushes 50 GiB weights past 51 GiB budget");
        NC_R4_CHECK(!wired_budget_exceeded(0ULL, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, &tot, &ov),
                    "wired_budget == 0 disables guard");
    }

    // Deterministic randomized property test comparing wired_budget_exceeded against exact __uint128_t arithmetic
    // AND checking nc_estimate_workspace_bytes monotonicity & non-wraparound.
    std::mt19937_64 rng(0x20270404ull);
    for (uint32_t i = 0; i < 2000u; ++i) {
        auto rand_u64 = [&]() -> uint64_t {
            const uint32_t mode = static_cast<uint32_t>(rng() % 5u);
            if (mode == 0u) return 0u;
            if (mode == 1u) return rng() % (1ULL << 36);
            if (mode == 2u) return UINT64_MAX - (rng() % 4096u);
            if (mode == 3u) return (1ULL << 62) + (rng() % (1ULL << 30));
            return rng();
        };
        const uint64_t budget  = rand_u64();
        const uint64_t weights = rand_u64();
        const uint64_t ws      = rand_u64();
        const uint64_t seqs    = rand_u64();
        const uint64_t per     = rand_u64();

        const unsigned __int128 exact_total =
            static_cast<unsigned __int128>(weights) + static_cast<unsigned __int128>(ws) +
            static_cast<unsigned __int128>(seqs) * static_cast<unsigned __int128>(per);
        const bool want_ov  = exact_total > static_cast<unsigned __int128>(UINT64_MAX);
        const bool want_exc = (budget > 0u) && (exact_total > static_cast<unsigned __int128>(budget));

        uint64_t got_total = 0;
        bool got_ov = false;
        const bool got_exc = wired_budget_exceeded(budget, weights, ws, seqs, per, &got_total, &got_ov);
        NC_R4_CHECK(got_exc == want_exc, "wired_budget_exceeded matches 128-bit oracle");
        NC_R4_CHECK(got_ov == want_ov, "overflow flag matches 128-bit oracle");
        NC_R4_CHECK(got_total == (want_ov ? UINT64_MAX : static_cast<uint64_t>(exact_total)),
                    "total matches 128-bit saturated sum");
    }

    // Randomized monotonicity & saturation check on nc_estimate_workspace_bytes.
    for (uint32_t i = 0; i < 500u; ++i) {
        NcConfig c = canon_no_mtp;
        c.dim         = 32u * (1u + static_cast<uint32_t>(rng() % 256u));
        c.hidden_dim  = 32u * (1u + static_cast<uint32_t>(rng() % 1024u));
        c.num_experts = 1u + static_cast<uint32_t>(rng() % 512u);
        c.has_mtp     = (rng() & 1u) != 0u;
        const uint32_t t1 = 1u + static_cast<uint32_t>(rng() % 8192u);
        const uint32_t t2 = t1 + static_cast<uint32_t>(rng() % 8192u);
        const uint64_t e1 = nc_estimate_workspace_bytes(c, t1);
        const uint64_t e2 = nc_estimate_workspace_bytes(c, t2);
        NC_R4_CHECK(e1 > 0u && e2 >= e1, "nc_estimate_workspace_bytes is positive and monotonic in max_tokens");

        NcConfig c_big = c;
        c_big.dim = UINT32_MAX;
        const uint64_t e_big = nc_estimate_workspace_bytes(c_big, std::max<uint32_t>(t2, 65536u));
        NC_R4_CHECK(e_big >= e2, "extreme dim never wraps below smaller config");
    }
    std::printf("[PASS] test_workspace_and_wired_budget_property\n");
}

// 3. NemoChonkGraph / eval_prompt_logprobs bounds validation regression & randomized property tests.
void test_nc_bounds_validation_property() {
    constexpr uint32_t kVocab       = 262144;
    constexpr uint32_t kMaxModelLen = 4096;
    constexpr uint32_t kMaxTokens   = 2048;
    constexpr uint32_t kSpecCap     = 7;

    // Targeted regression checks for eval_prompt_logprobs / run_plp validator.
    {
        std::vector<int32_t> empty;
        NC_R4_CHECK(nc_validate_prompt_tokens(empty, kVocab, kMaxModelLen).code == ErrorCode::InvalidArgument,
                    "empty prompt rejected");
        for (int32_t bad : {-1, INT32_MIN, static_cast<int32_t>(kVocab), static_cast<int32_t>(kVocab + 1u),
                            INT32_MAX}) {
            const std::vector<int32_t> p = {10, 20, bad, 30};
            const Status st = nc_validate_prompt_tokens(p, kVocab, kMaxModelLen);
            NC_R4_CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument, "invalid token rejected");
        }
        std::vector<int32_t> exact_max(kMaxModelLen, 42);
        NC_R4_CHECK(nc_validate_prompt_tokens(exact_max, kVocab, kMaxModelLen).ok(), "exact max_model_len allowed");
        std::vector<int32_t> over_max(kMaxModelLen + 1u, 42);
        NC_R4_CHECK(nc_validate_prompt_tokens(over_max, kVocab, kMaxModelLen).code == ErrorCode::ContextOverflow,
                    "max_model_len + 1 returns ContextOverflow");
    }

    // Targeted regression checks for NemoChonkGraph::forward validator (including verify spec_record cap).
    {
        std::vector<int32_t> ok_verify(1u + kSpecCap, 5);
        NcSeqInput s{};
        s.slot   = 0;
        s.tokens = ok_verify;
        s.verify = true;
        uint64_t tot = 0, lg = 0;
        NC_R4_CHECK(nc_validate_forward_seq(s, 0, kVocab, kMaxModelLen, kMaxTokens, kSpecCap, &tot, &lg).ok(),
                    "verify n == 1 + spec_records_per_slot allowed");

        std::vector<int32_t> bad_verify(2u + kSpecCap, 5);
        s.tokens = bad_verify;
        tot = lg = 0;
        const Status st_ov = nc_validate_forward_seq(s, 0, kVocab, kMaxModelLen, kMaxTokens, kSpecCap, &tot, &lg);
        NC_R4_CHECK(!st_ov.ok() && st_ov.code == ErrorCode::InvalidArgument,
                    "verify n == 2 + spec_records_per_slot rejected");

        // Verify with spec_records_per_slot == 0 (spec disabled): n == 1 allowed, n == 2 rejected.
        std::vector<int32_t> two_toks = {1, 2};
        s.tokens = two_toks;
        tot = lg = 0;
        NC_R4_CHECK(nc_validate_forward_seq(s, 0, kVocab, kMaxModelLen, kMaxTokens, 0u, &tot, &lg).code ==
                        ErrorCode::InvalidArgument,
                    "verify n == 2 with 0 spec records rejected");

        // ContextOverflow when pos0 + n > max_model_len.
        s.verify = false;
        tot = lg = 0;
        NC_R4_CHECK(nc_validate_forward_seq(s, kMaxModelLen - 1u, kVocab, kMaxModelLen, kMaxTokens, kSpecCap, &tot,
                                            &lg)
                        .code == ErrorCode::ContextOverflow,
                    "pos0 + n > max_model_len returns ContextOverflow");
    }

    // Deterministic-seed randomized property test over 1500 cases.
    std::mt19937_64 rng(0xB00D51234ull);
    for (uint32_t it = 0; it < 1500u; ++it) {
        const uint32_t V       = 16u + static_cast<uint32_t>(rng() % 4096u);
        const uint32_t max_len = 8u + static_cast<uint32_t>(rng() % 256u);
        const uint32_t max_tok = 4u + static_cast<uint32_t>(rng() % 128u);
        const uint32_t spec    = static_cast<uint32_t>(rng() % 8u);
        const uint32_t pos0    = static_cast<uint32_t>(rng() % (max_len + 4u));
        const uint32_t n       = static_cast<uint32_t>(rng() % (std::max(max_tok, max_len) + 12u));
        const bool     verify  = (rng() & 1u) != 0u;

        std::vector<int32_t> toks(n);
        bool any_bad_tok = false;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t pick = static_cast<uint32_t>(rng() % 20u);
            if (pick == 0u) {
                toks[j] = -1 - static_cast<int32_t>(rng() % 100u);
                any_bad_tok = true;
            } else if (pick == 1u) {
                toks[j] = static_cast<int32_t>(V + (rng() % 100u));
                any_bad_tok = true;
            } else if (pick == 2u) {
                toks[j] = INT32_MAX;
                any_bad_tok = true;
            } else {
                toks[j] = static_cast<int32_t>(rng() % V);
            }
        }

        // Check prompt validator oracle.
        const Status pst = nc_validate_prompt_tokens(toks, V, max_len);
        if (n == 0u) {
            NC_R4_CHECK(pst.code == ErrorCode::InvalidArgument, "prop: empty prompt -> InvalidArgument");
        } else if (n > max_len) {
            NC_R4_CHECK(pst.code == ErrorCode::ContextOverflow, "prop: >max_len -> ContextOverflow");
        } else if (any_bad_tok) {
            NC_R4_CHECK(pst.code == ErrorCode::InvalidArgument, "prop: bad tok -> InvalidArgument");
        } else {
            NC_R4_CHECK(pst.ok(), "prop: valid prompt -> Ok");
        }

        // Check forward seq validator oracle.
        NcSeqInput seq{};
        seq.slot   = 0;
        seq.tokens = toks;
        seq.verify = verify;
        uint64_t tot = 0, lg = 0;
        const Status fst = nc_validate_forward_seq(seq, pos0, V, max_len, max_tok, spec, &tot, &lg);
        if (n == 0u) {
            NC_R4_CHECK(fst.ok() && tot == 0u, "prop: empty seq -> Ok");
        } else if (n > max_tok) {
            NC_R4_CHECK(fst.code == ErrorCode::InvalidArgument, "prop: >max_tokens -> InvalidArgument");
        } else if (uint64_t(pos0) + n > max_len) {
            NC_R4_CHECK(fst.code == ErrorCode::ContextOverflow, "prop: pos0+n > max_len -> ContextOverflow");
        } else if (verify && n > 1u + spec) {
            NC_R4_CHECK(fst.code == ErrorCode::InvalidArgument, "prop: verify overflow -> InvalidArgument");
        } else if (any_bad_tok) {
            NC_R4_CHECK(fst.code == ErrorCode::InvalidArgument, "prop: forward bad tok -> InvalidArgument");
        } else {
            NC_R4_CHECK(fst.ok() && tot == n, "prop: valid forward seq -> Ok");
        }
    }
    std::printf("[PASS] test_nc_bounds_validation_property (1500 trials)\n");
}

} // namespace

int main() {
    std::printf("=== NemoChonk Round 4 Safety & Property Suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_R4_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    if (dev) {
        test_nc_state_oob_and_release_page(*dev);
        test_nc_state_concurrent_property(*dev);
    }
    test_workspace_and_wired_budget_property();
    test_nc_bounds_validation_property();
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== NEMOCHONK ROUND 4 SAFETY SUITE PASSED ===\n");
    return 0;
}

// tests/nemochonk/test_nc_r5_safety.cpp — Round 5 regression & deterministic-seed randomized property tests:
//   1. NcStatePool::clear_dsa_layer_range: COW preservation on snapshot-restored slots (direct caller
//      without prior ensure_writable can NEVER corrupt shared snapshot pages), plus safe skip when the
//      page pool is completely exhausted and a page remains shared, counted by clear_dsa_cow_skips().
//   2. NcStatePool::export_prefix_snapshot_from_locked: invalid/corrupt pid (< 0 or >= num_pages_)
//      rejected with ErrorCode::BackendError (targeted + 200-trial randomized property test).
//   3. Multi-threaded concurrent ensure_capacity / free_slot / clear_dsa_layer_range / snapshot stress
//      property test verifying zero invariant violations, zero shared-snapshot corruption, and exact
//      page conservation.

#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_state.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace dynamo::nemochonk {

struct NcStatePoolTestPeer {
    static void corrupt_slot_page(NcStatePool& p, uint32_t slot, uint32_t pidx, int32_t bad_pid) {
        std::lock_guard<std::mutex> lk(p.snap_mu_);
        if (slot < p.max_slots_ && pidx < p.slots_[slot].pages.size()) {
            p.slots_[slot].pages[pidx] = bad_pid;
        }
    }
    static void restore_slot_page(NcStatePool& p, uint32_t slot, uint32_t pidx, int32_t orig_pid) {
        std::lock_guard<std::mutex> lk(p.snap_mu_);
        if (slot < p.max_slots_ && pidx < p.slots_[slot].pages.size()) {
            p.slots_[slot].pages[pidx] = orig_pid;
        }
    }
};

} // namespace dynamo::nemochonk

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

int g_failures = 0;

#define NC_R5_CHECK(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);  \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

NcConfig make_tiny_pool_cfg() {
    NcConfig cfg{};
    cfg.num_gdp        = 1;
    cfg.num_dsa        = 2;
    cfg.has_mtp        = true; // total_dsa_kv_layers() == 3
    cfg.gdp_v_heads    = 1;
    cfg.gdp_qk_heads   = 1;
    cfg.dsa_head_dim   = 16;
    cfg.index_head_dim = 8;
    return cfg;
}

void fill_slot_dsa_pattern(NcStatePool& pool,
                           const NcConfig& cfg,
                           uint32_t slot,
                           uint32_t n_tokens,
                           uint8_t base_tag) {
    const uint32_t pt     = pool.page_tokens();
    const size_t   k_row  = size_t(cfg.dsa_head_dim) * sizeof(uint16_t);
    const size_t   ik_row = size_t(cfg.index_head_dim) * sizeof(uint16_t);
    for (uint32_t d = 0; d < cfg.total_dsa_kv_layers(); ++d) {
        const NcDsaLayerView lv = pool.dsa_layer(d);
        auto* kl  = static_cast<uint8_t*>(lv.k_slab.host_ptr);
        auto* vl  = static_cast<uint8_t*>(lv.v_slab.host_ptr);
        auto* ikl = static_cast<uint8_t*>(lv.ik_slab.host_ptr);
        for (uint32_t pos = 0; pos < n_tokens; ++pos) {
            const int32_t pid = pool.slot_page_id(slot, pos / pt);
            NC_R5_CHECK(pid >= 0, "fill_slot_dsa_pattern valid pid");
            if (pid < 0) continue;
            const size_t  row = size_t(pid) * pt + (pos % pt);
            const uint8_t v_k  = static_cast<uint8_t>((base_tag + d * 17u + pos) | 1u);
            const uint8_t v_v  = static_cast<uint8_t>((base_tag + 0x40u + d * 19u + pos) | 1u);
            const uint8_t v_ik = static_cast<uint8_t>((base_tag + 0x80u + d * 23u + pos) | 1u);
            std::memset(kl + row * k_row, v_k, k_row);
            std::memset(vl + row * k_row, v_v, k_row);
            std::memset(ikl + row * ik_row, v_ik, ik_row);
        }
    }
}

bool check_slot_dsa_range_bytes(const NcStatePool& pool,
                                const NcConfig& cfg,
                                uint32_t slot,
                                uint32_t dsa_ordinal,
                                uint32_t pos_begin,
                                uint32_t pos_end,
                                bool expect_zero,
                                uint8_t base_tag) {
    const uint32_t pt     = pool.page_tokens();
    const size_t   k_row  = size_t(cfg.dsa_head_dim) * sizeof(uint16_t);
    const size_t   ik_row = size_t(cfg.index_head_dim) * sizeof(uint16_t);
    const NcDsaLayerView lv = pool.dsa_layer(dsa_ordinal);
    const auto* kl  = static_cast<const uint8_t*>(lv.k_slab.host_ptr);
    const auto* vl  = static_cast<const uint8_t*>(lv.v_slab.host_ptr);
    const auto* ikl = static_cast<const uint8_t*>(lv.ik_slab.host_ptr);

    for (uint32_t pos = pos_begin; pos < pos_end; ++pos) {
        const int32_t pid = pool.slot_page_id(slot, pos / pt);
        if (pid < 0) return false;
        const size_t  row  = size_t(pid) * pt + (pos % pt);
        const uint8_t ek   = expect_zero ? 0u : static_cast<uint8_t>((base_tag + dsa_ordinal * 17u + pos) | 1u);
        const uint8_t ev   = expect_zero ? 0u : static_cast<uint8_t>((base_tag + 0x40u + dsa_ordinal * 19u + pos) | 1u);
        const uint8_t eik  = expect_zero ? 0u : static_cast<uint8_t>((base_tag + 0x80u + dsa_ordinal * 23u + pos) | 1u);
        for (size_t i = 0; i < k_row; ++i) {
            if (kl[row * k_row + i] != ek || vl[row * k_row + i] != ev) return false;
        }
        for (size_t i = 0; i < ik_row; ++i) {
            if (ikl[row * ik_row + i] != eik) return false;
        }
    }
    return true;
}

// Both read paths of the skip counter must agree.
void check_cow_skips(const NcStatePool& pool, uint64_t want, const char* msg) {
    NC_R5_CHECK(pool.clear_dsa_cow_skips() == want, msg);
    NC_R5_CHECK(pool.snapshot_stats().clear_dsa_cow_skips == want, msg);
}

// 1a. Targeted regression: direct clear_dsa_layer_range on snapshot-restored slot performs COW and never
//     corrupts shared snapshot pages (and safely skips if pool is exhausted while still shared).
void test_clear_dsa_cow_preservation(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kSlots     = 4;
    constexpr uint32_t kPageTok   = 16;
    constexpr uint32_t kMaxLen    = 64; // 4 pages per slot
    constexpr uint32_t kPoolPages = 12;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    NcPoolOptions opts{};
    opts.factor_tape        = true;
    opts.snapshot_ram_bytes = 256u << 10;
    std::unique_ptr<NcStatePool> pool;
    NC_R5_CHECK(NcStatePool::create(dev, cfg, kSlots, kMaxLen, kPageTok, page_bytes * kPoolPages, 3u, &pool, opts).ok(),
                "NcStatePool::create");
    if (!pool) return;

    uint32_t s0 = 0, s1 = 0, s2 = 0;
    NC_R5_CHECK(pool->acquire_any_slot(&s0).ok(), "acquire s0");
    NC_R5_CHECK(pool->acquire_any_slot(&s1).ok(), "acquire s1");
    NC_R5_CHECK(pool->acquire_any_slot(&s2).ok(), "acquire s2");

    // Populate s0 with 32 tokens (2 pages) of non-zero patterns and capture snapshot.
    const uint32_t n_tok = 32;
    NC_R5_CHECK(pool->ensure_writable(s0, 0, n_tok).ok(), "ensure_writable s0");
    fill_slot_dsa_pattern(*pool, cfg, s0, n_tok, 0x21u);
    pool->commit_tokens(s0, n_tok);

    std::vector<int32_t> key(n_tok);
    for (uint32_t i = 0; i < n_tok; ++i) key[i] = static_cast<int32_t>(100 + i);
    NC_R5_CHECK(pool->capture_snapshot(s0, key, {}, /*pinned=*/true).ok(), "capture_snapshot s0");

    // Export baseline snapshot payload from s0.
    std::vector<uint8_t> snap_before(pool->prefix_snapshot_bytes(n_tok));
    NC_R5_CHECK(pool->export_prefix_snapshot(s0, n_tok, snap_before).ok(), "export baseline snapshot");

    // Restore snapshot into s1 (pages are now shared: refcount == 3 across s0, snapshot, s1).
    NC_R5_CHECK(pool->restore_snapshot(s1, key, nullptr, nullptr).ok(), "restore_snapshot s1");
    const int32_t shared_p0 = pool->slot_page_id(s0, 0);
    const int32_t shared_p1 = pool->slot_page_id(s0, 1);
    NC_R5_CHECK(pool->slot_page_id(s1, 0) == shared_p0 && pool->slot_page_id(s1, 1) == shared_p1,
                "s1 shares pages with s0 and snapshot");
    NC_R5_CHECK(pool->page_refs(shared_p0) == 3u && pool->page_refs(shared_p1) == 3u, "shared refcount == 3");

    // Direct call to clear_dsa_layer_range on s1 WITHOUT calling ensure_writable first!
    // Clear positions [4, 20) (spans both logical page 0 and page 1) on DSA layer 1.
    check_cow_skips(*pool, 0u, "no skips before any clear");
    pool->clear_dsa_layer_range(s1, 1u, 4u, 20u);
    check_cow_skips(*pool, 0u, "successful COW is not a skip");
    pool->clear_dsa_layer_range(s1, 1u, 4u, 20u);
    check_cow_skips(*pool, 0u, "private pages are not a skip");

    NC_R5_CHECK(pool->check_invariants(), "invariants hold after direct clear_dsa_layer_range COW");
    // s1 must have been given private COW pages for both logical page 0 and page 1!
    NC_R5_CHECK(pool->slot_page_id(s1, 0) != shared_p0 && pool->slot_page_id(s1, 1) != shared_p1,
                "clear_dsa_layer_range performed COW on shared pages");
    // s1 layer 1: [0, 4) preserved, [4, 20) zeroed, [20, 32) preserved; layers 0 and 2 fully preserved!
    NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, s1, 1u, 0u, 4u, false, 0x21u), "s1 layer1 [0,4) preserved");
    NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, s1, 1u, 4u, 20u, true, 0x21u), "s1 layer1 [4,20) zeroed");
    NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, s1, 1u, 20u, 32u, false, 0x21u), "s1 layer1 [20,32) preserved");
    NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, s1, 0u, 0u, 32u, false, 0x21u), "s1 layer0 preserved");
    NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, s1, 2u, 0u, 32u, false, 0x21u), "s1 layer2 preserved");

    // s0 AND snapshot must be 100% bit-identical to before!
    std::vector<uint8_t> snap_after(pool->prefix_snapshot_bytes(n_tok));
    NC_R5_CHECK(pool->export_prefix_snapshot(s0, n_tok, snap_after).ok(), "export s0 after s1 clear");
    NC_R5_CHECK(snap_after == snap_before, "s0 shared snapshot pages completely uncorrupted");

    NC_R5_CHECK(pool->restore_snapshot(s2, key, nullptr, nullptr).ok(), "restore_snapshot s2");
    std::vector<uint8_t> snap_s2(pool->prefix_snapshot_bytes(n_tok));
    NC_R5_CHECK(pool->export_prefix_snapshot(s2, n_tok, snap_s2).ok(), "export s2 restored snapshot");
    NC_R5_CHECK(snap_s2 == snap_before, "in-memory snapshot pages completely uncorrupted");

    // Edge case: exhaust ALL free pages while s0 and s2 still share pages (refcount >= 2).
    // Calling clear_dsa_layer_range on s2 must NOT corrupt s0's shared pages even when COW cannot allocate!
    pool->free_slot(s1);
    std::vector<uint32_t> drain_slots;
    while (pool->free_pages() > 0u) {
        uint32_t ds = 0;
        if (!pool->acquire_any_slot(&ds).ok()) break;
        const uint32_t take = std::min<uint32_t>(kMaxLen / kPageTok, pool->free_pages());
        if (!pool->ensure_capacity(ds, take * kPageTok).ok()) {
            pool->free_slot(ds);
            break;
        }
        drain_slots.push_back(ds);
    }
    // Now free_pages == 0 (if all slots filled) or fill via remaining capacity. Let's use a tighter pool for exact 0-free test.
    for (uint32_t ds : drain_slots) pool->free_slot(ds);
    pool->free_slot(s0);
    pool->free_slot(s2);

    // Exact 0-free-page exhaustion test: 4-page pool, 2 slots share 2 pages + 1 slot holds the other 2 pages.
    {
        std::unique_ptr<NcStatePool> tight;
        NC_R5_CHECK(NcStatePool::create(dev, cfg, 3u, 32u, kPageTok, page_bytes * 4u, 1u, &tight, opts).ok(),
                    "create tight pool (4 pages)");
        uint32_t a = 0, b = 0, c = 0;
        NC_R5_CHECK(tight->acquire_any_slot(&a).ok() && tight->acquire_any_slot(&b).ok() &&
                        tight->acquire_any_slot(&c).ok(),
                    "acquire a,b,c");
        NC_R5_CHECK(tight->ensure_writable(a, 0, 32u).ok(), "alloc 2 pages to a");
        fill_slot_dsa_pattern(*tight, cfg, a, 32u, 0x33u);
        tight->commit_tokens(a, 32u);
        NC_R5_CHECK(tight->capture_snapshot(a, key, {}, false).ok(), "capture tight snapshot");
        NC_R5_CHECK(tight->restore_snapshot(b, key, nullptr, nullptr).ok(), "restore b sharing a's 2 pages");
        NC_R5_CHECK(tight->ensure_capacity(c, 32u).ok(), "c consumes remaining 2 free pages");
        NC_R5_CHECK(tight->free_pages() == 0u, "tight pool has 0 free pages");

        // Direct clear_dsa_layer_range on b cannot allocate COW page; must skip memset so a is untouched!
        check_cow_skips(*tight, 0u, "no skips before exhausted clear");
        tight->clear_dsa_layer_range(b, 0u, 0u, 32u);
        check_cow_skips(*tight, 2u, "two shared page-spans skipped");
        tight->clear_dsa_layer_range(b, 1u, 4u, 12u);
        check_cow_skips(*tight, 3u, "partial single-page span counts once");
        tight->clear_dsa_layer_range(b, 2u, 5u, 21u);
        check_cow_skips(*tight, 5u, "range straddling two pages counts twice");
        tight->clear_dsa_layer_range(c, 0u, 0u, 32u);
        check_cow_skips(*tight, 5u, "private pages on a full pool are not a skip");
        for (uint32_t d = 0; d < cfg.total_dsa_kv_layers(); ++d) {
            NC_R5_CHECK(check_slot_dsa_range_bytes(*tight, cfg, b, d, 0u, 32u, false, 0x33u),
                        "b's still-shared pages are left as they were");
            NC_R5_CHECK(check_slot_dsa_range_bytes(*tight, cfg, a, d, 0u, 32u, false, 0x33u),
                        "a's pages intact on every layer");
        }
        NC_R5_CHECK(tight->check_invariants(), "tight pool invariants hold after skipped COW clear");
        NC_R5_CHECK(check_slot_dsa_range_bytes(*tight, cfg, a, 0u, 0u, 32u, false, 0x33u),
                    "a's shared pages remain 100% intact when COW pool is exhausted");
    }

    std::printf("[PASS] test_clear_dsa_cow_preservation\n");
}

// 1a'. Randomized skip accounting: random pool size, snapshot sharing, leftover free pages and clear range.
//      While the sibling `a` is alive, exactly (spans - free pages) shared spans are skipped; once `a` is freed
//      the snapshot is the only other owner, eviction makes the pages private and nothing is skipped.
void test_clear_dsa_cow_skip_property(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kPageTok = 16;
    constexpr uint32_t kTrials  = 200;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    NcPoolOptions opts{};
    opts.factor_tape        = true;
    opts.snapshot_ram_bytes = 256u << 10;

    std::mt19937_64 rng(0xC0D5C1B5ull);
    uint32_t trials_with_skips = 0;
    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t pool_pages = 4u + static_cast<uint32_t>(rng() % 5u);  // 4..8
        std::unique_ptr<NcStatePool> pool;
        NC_R5_CHECK(NcStatePool::create(dev, cfg, 4u, 64u, kPageTok, page_bytes * pool_pages, 1u, &pool, opts).ok(),
                    "prop: create pool");
        if (!pool) return;

        uint32_t a = 0, b = 0, c = 0, d = 0;
        NC_R5_CHECK(pool->acquire_any_slot(&a).ok() && pool->acquire_any_slot(&b).ok() &&
                        pool->acquire_any_slot(&c).ok() && pool->acquire_any_slot(&d).ok(),
                    "prop: acquire slots");
        const uint32_t n_pages = 1u + static_cast<uint32_t>(rng() % 4u);
        const uint32_t n_tok   = n_pages * kPageTok;
        const uint8_t  tag     = static_cast<uint8_t>(rng());
        std::vector<int32_t> key(n_tok);
        for (uint32_t i = 0; i < n_tok; ++i) key[i] = static_cast<int32_t>(1000 + i);
        NC_R5_CHECK(pool->ensure_writable(a, 0, n_tok).ok(), "prop: ensure_writable a");
        fill_slot_dsa_pattern(*pool, cfg, a, n_tok, tag);
        pool->commit_tokens(a, n_tok);
        NC_R5_CHECK(pool->capture_snapshot(a, key, {}, (rng() & 1u) != 0u).ok(), "prop: capture");
        NC_R5_CHECK(pool->restore_snapshot(b, key, nullptr, nullptr).ok(), "prop: restore b");

        const bool a_alive = (rng() % 4u) != 0u;
        if (!a_alive) pool->free_slot(a);

        // Drain the pool down to `leave` free pages (0 half of the time).
        const uint32_t leave = (rng() & 1u) ? 0u : static_cast<uint32_t>(rng() % 3u);
        for (uint32_t filler : {c, d}) {
            const uint32_t avail = pool->free_pages() > leave ? pool->free_pages() - leave : 0u;
            if (avail > 0u) {
                NC_R5_CHECK(pool->ensure_capacity(filler, std::min(avail, 4u) * kPageTok).ok(), "prop: drain");
            }
        }

        const uint32_t dsa   = static_cast<uint32_t>(rng() % cfg.total_dsa_kv_layers());
        const uint32_t begin = static_cast<uint32_t>(rng() % n_tok);
        const uint32_t end   = begin + 1u + static_cast<uint32_t>(rng() % (n_tok - begin));
        const uint32_t first_page  = begin / kPageTok;
        const uint32_t spans       = (end - 1u) / kPageTok - first_page + 1u;
        const uint32_t free_before = pool->free_pages();
        const uint32_t want        = a_alive && spans > free_before ? spans - free_before : 0u;

        pool->clear_dsa_layer_range(b, dsa, begin, end);
        check_cow_skips(*pool, want, "prop: skip count matches oracle");
        NC_R5_CHECK(pool->check_invariants(), "prop: invariants after clear");

        // Spans are processed in order: the first `spans - want` are zeroed, the skipped rest are untouched.
        for (uint32_t p = first_page; p < first_page + spans; ++p) {
            const uint32_t lo = std::max(begin, p * kPageTok);
            const uint32_t hi = std::min(end, (p + 1u) * kPageTok);
            const bool zeroed = p - first_page < spans - want;
            NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, b, dsa, lo, hi, zeroed, tag), "prop: b span bytes");
        }
        if (a_alive) {
            for (uint32_t l = 0; l < cfg.total_dsa_kv_layers(); ++l) {
                NC_R5_CHECK(check_slot_dsa_range_bytes(*pool, cfg, a, l, 0u, n_tok, false, tag),
                            "prop: sibling bit-identical");
            }
        }

        // Repeating the clear re-counts exactly the skipped spans.
        pool->clear_dsa_layer_range(b, dsa, begin, end);
        check_cow_skips(*pool, 2u * uint64_t{want}, "prop: repeated clear re-counts skipped spans");
        if (want > 0u) ++trials_with_skips;
    }
    NC_R5_CHECK(trials_with_skips > kTrials / 8u, "prop: exhaustion path exercised");
    std::printf("[PASS] test_clear_dsa_cow_skip_property (%u trials, %u with skips)\n", kTrials, trials_with_skips);
}

// 1b. Invalid pid guard in export_prefix_snapshot_from_locked (targeted + 200-trial randomized property test).
void test_export_invalid_pid_guard_property(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kSlots     = 2;
    constexpr uint32_t kPageTok   = 16;
    constexpr uint32_t kMaxLen    = 64;
    constexpr uint32_t kPoolPages = 8;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    std::unique_ptr<NcStatePool> pool;
    NC_R5_CHECK(NcStatePool::create(dev, cfg, kSlots, kMaxLen, kPageTok, page_bytes * kPoolPages, 1u, &pool).ok(),
                "create pool for invalid pid test");
    if (!pool) return;

    uint32_t slot = 0;
    NC_R5_CHECK(pool->acquire_any_slot(&slot).ok(), "acquire slot");
    NC_R5_CHECK(pool->ensure_capacity(slot, kMaxLen).ok(), "ensure_capacity 4 pages");
    pool->commit_tokens(slot, kMaxLen);

    std::vector<uint8_t> out(pool->prefix_snapshot_bytes(kMaxLen), 0xA5u);
    NC_R5_CHECK(pool->export_prefix_snapshot(slot, kMaxLen, out).ok(), "valid export succeeds");

    // Targeted negative & OOB pid checks (plus clear_dsa_layer_range safety on corrupt pid).
    const int32_t bad_pids[] = {-1, -2, INT32_MIN, static_cast<int32_t>(pool->num_pages()),
                                static_cast<int32_t>(pool->num_pages() + 100u), INT32_MAX};
    for (int32_t bad_pid : bad_pids) {
        const int32_t orig = pool->slot_page_id(slot, 2u);
        NcStatePoolTestPeer::corrupt_slot_page(*pool, slot, 2u, bad_pid);
        const Status st = pool->export_prefix_snapshot(slot, kMaxLen, out);
        NC_R5_CHECK(!st.ok() && st.code == ErrorCode::BackendError, "corrupt pid rejected with BackendError");
        // clear_dsa_layer_range must also safely skip corrupt pid without OOB access.
        pool->clear_dsa_layer_range(slot, 0u, 0u, kMaxLen);
        NcStatePoolTestPeer::restore_slot_page(*pool, slot, 2u, orig);
    }

    // 200-trial randomized property test injecting invalid pids at random logical pages.
    std::mt19937_64 rng(0x5A01D505ull);
    for (uint32_t t = 0; t < 200u; ++t) {
        const uint32_t n_pages = 1u + static_cast<uint32_t>(rng() % 4u);
        const uint32_t pidx    = static_cast<uint32_t>(rng() % n_pages);
        const int32_t  orig    = pool->slot_page_id(slot, pidx);
        const bool     neg     = (rng() & 1u) != 0u;
        const int32_t  bad_pid = neg ? (-1 - static_cast<int32_t>(rng() % 10000u))
                                     : static_cast<int32_t>(pool->num_pages() + (rng() % 10000u));

        std::vector<uint8_t> buf(pool->prefix_snapshot_bytes(n_pages * kPageTok), 0x5Au);
        NcStatePoolTestPeer::corrupt_slot_page(*pool, slot, pidx, bad_pid);
        const Status st = pool->export_checkpoint_prefix_snapshot(slot, n_pages * kPageTok, buf);
        NC_R5_CHECK(!st.ok() && st.code == ErrorCode::BackendError, "prop: corrupt pid rejected");
        // Verify buffer was untouched on error (validated upfront before memcpy).
        bool untouched = true;
        for (uint8_t b : buf) {
            if (b != 0x5Au) {
                untouched = false;
                break;
            }
        }
        NC_R5_CHECK(untouched, "prop: output buffer untouched when export fails on corrupt pid");
        NcStatePoolTestPeer::restore_slot_page(*pool, slot, pidx, orig);
    }

    NC_R5_CHECK(pool->check_invariants(), "invariants hold after restoring valid pids");
    std::printf("[PASS] test_export_invalid_pid_guard_property (200 trials)\n");
}

// 1c. Multi-threaded concurrent ensure_capacity / free_slot / clear_dsa_layer_range stress property test.
void test_concurrent_clear_capacity_free_property(MetalDevice& dev) {
    const NcConfig cfg = make_tiny_pool_cfg();
    constexpr uint32_t kSlots     = 8;
    constexpr uint32_t kPageTok   = 16;
    constexpr uint32_t kMaxLen    = 64;
    constexpr uint32_t kPoolPages = 32;
    const uint64_t page_bytes = uint64_t(cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;

    NcPoolOptions opts{};
    opts.factor_tape        = true;
    opts.snapshot_ram_bytes = 256u << 10;
    std::unique_ptr<NcStatePool> pool;
    NC_R5_CHECK(NcStatePool::create(dev, cfg, kSlots, kMaxLen, kPageTok, page_bytes * kPoolPages, 3u, &pool, opts).ok(),
                "create concurrent stress pool");
    if (!pool) return;

    // Seed a pinned reference snapshot whose bytes MUST survive the entire multi-threaded storm intact!
    const uint32_t ref_toks = 32u;
    std::vector<int32_t> ref_key(ref_toks);
    for (uint32_t i = 0; i < ref_toks; ++i) ref_key[i] = static_cast<int32_t>(500 + i);
    std::vector<uint8_t> ref_payload(pool->prefix_snapshot_bytes(ref_toks));
    {
        uint32_t s = 0;
        NC_R5_CHECK(pool->acquire_any_slot(&s).ok(), "acquire seed slot");
        NC_R5_CHECK(pool->ensure_writable(s, 0, ref_toks).ok(), "seed ensure_writable");
        fill_slot_dsa_pattern(*pool, cfg, s, ref_toks, 0x55u);
        pool->commit_tokens(s, ref_toks);
        NC_R5_CHECK(pool->capture_snapshot(s, ref_key, {}, /*pinned=*/true).ok(), "capture pinned seed snapshot");
        NC_R5_CHECK(pool->export_prefix_snapshot(s, ref_toks, ref_payload).ok(), "export seed payload");
        pool->free_slot(s);
    }

    constexpr uint32_t kThreads   = 4;
    constexpr uint32_t kOpsPerThr = 500;
    std::atomic<uint32_t> violations{0};

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (uint32_t tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::mt19937_64 rng(0x5EEDB005ull + uint64_t(tid) * 0x9E3779B97F4A7C15ull);
            std::vector<uint32_t> owned_slots;

            for (uint32_t step = 0; step < kOpsPerThr; ++step) {
                const uint32_t op = static_cast<uint32_t>(rng() % 100u);
                if (op < 20u && owned_slots.size() < 2u) {
                    uint32_t s = 0;
                    if (pool->acquire_any_slot(&s).ok()) owned_slots.push_back(s);
                } else if (op < 40u && !owned_slots.empty()) {
                    const uint32_t s   = owned_slots[rng() % owned_slots.size()];
                    const uint32_t len = kPageTok * (1u + static_cast<uint32_t>(rng() % 4u));
                    (void)pool->ensure_capacity(s, len);
                } else if (op < 60u && !owned_slots.empty()) {
                    // Restore pinned reference snapshot (shares ref pages!), then directly clear_dsa_layer_range!
                    const uint32_t s = owned_slots[rng() % owned_slots.size()];
                    if (pool->restore_snapshot(s, ref_key, nullptr, nullptr).ok()) {
                        const uint32_t dsa = static_cast<uint32_t>(rng() % cfg.total_dsa_kv_layers());
                        const uint32_t b   = static_cast<uint32_t>(rng() % ref_toks);
                        const uint32_t e   = b + 1u + static_cast<uint32_t>(rng() % (ref_toks - b));
                        pool->clear_dsa_layer_range(s, dsa, b, e);
                    }
                } else if (op < 78u) {
                    // Also fire clear_dsa_layer_range at arbitrary slots (including slots concurrently being freed
                    // or grown by other threads!) to stress snap_mu_ synchronization.
                    const uint32_t s   = static_cast<uint32_t>(rng() % (kSlots + 2u));
                    const uint32_t dsa = static_cast<uint32_t>(rng() % (cfg.total_dsa_kv_layers() + 1u));
                    const uint32_t b   = static_cast<uint32_t>(rng() % kMaxLen);
                    const uint32_t e   = b + static_cast<uint32_t>(rng() % (kMaxLen - b + 1u));
                    pool->clear_dsa_layer_range(s, dsa, b, e);
                } else if (op < 92u && !owned_slots.empty()) {
                    const size_t idx = static_cast<size_t>(rng() % owned_slots.size());
                    pool->free_slot(owned_slots[idx]);
                    owned_slots.erase(owned_slots.begin() + static_cast<std::ptrdiff_t>(idx));
                } else {
                    if (!pool->check_invariants()) {
                        violations.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            for (uint32_t s : owned_slots) pool->free_slot(s);
        });
    }
    for (auto& th : workers) th.join();

    NC_R5_CHECK(violations.load() == 0u, "zero invariant violations during concurrent clear/capacity/free storm");
    NC_R5_CHECK(pool->check_invariants(), "invariants hold after concurrent storm");

    // Verify the pinned reference snapshot survived 100% bit-identical!
    if (pool->find_snapshot(ref_key, ref_toks) == ref_toks) {
        uint32_t check_slot = 0;
        NC_R5_CHECK(pool->acquire_any_slot(&check_slot).ok(), "acquire check_slot");
        NC_R5_CHECK(pool->restore_snapshot(check_slot, ref_key, nullptr, nullptr).ok(), "restore ref snapshot");
        std::vector<uint8_t> got_payload(pool->prefix_snapshot_bytes(ref_toks));
        NC_R5_CHECK(pool->export_prefix_snapshot(check_slot, ref_toks, got_payload).ok(), "export ref snapshot");
        NC_R5_CHECK(got_payload == ref_payload, "pinned snapshot pages survived 4-thread clear_dsa_layer_range storm");
        pool->free_slot(check_slot);
    }

    // Verify exact page conservation: in_use + free_pages == num_pages.
    uint32_t in_use = 0;
    for (uint32_t pid = 0; pid < pool->num_pages(); ++pid) {
        if (pool->page_refs(static_cast<int32_t>(pid)) > 0u) ++in_use;
    }
    NC_R5_CHECK(in_use + pool->free_pages() == pool->num_pages(), "exact page conservation after concurrent storm");
    std::printf("[PASS] test_concurrent_clear_capacity_free_property (4 threads x %u ops)\n", kOpsPerThr);
}

} // namespace

int main() {
    std::printf("=== NemoChonk Round 5 Safety & Property Suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_R5_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    if (dev) {
        test_clear_dsa_cow_preservation(*dev);
        test_clear_dsa_cow_skip_property(*dev);
        test_export_invalid_pid_guard_property(*dev);
        test_concurrent_clear_capacity_free_property(*dev);
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== NEMOCHONK ROUND 5 SAFETY SUITE PASSED ===\n");
    return 0;
}

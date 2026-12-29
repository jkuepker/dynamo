// tests/nemochonk/test_nc_wave7_pool.cpp — 800-step randomized property test of NcStatePool's shared-page
// (copy-on-write) snapshots against a host-side shadow model. Needs Metal shared buffers but no GPU work.

#include "models/nemochonk/nc_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

#define NC_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

using Tokens = std::vector<int32_t>;

constexpr uint32_t kSlots = 4, kPageTok = 16, kMaxPages = 8, kPoolPages = 22, kSpec = 3;

uint32_t mix(uint64_t seed, uint64_t i) {
    uint64_t z = seed + (i + 1u) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>(z ^ (z >> 31));
}

void fill(void* p, size_t bytes, uint64_t seed) {
    auto* w = static_cast<uint32_t*>(p);
    for (size_t i = 0; i < bytes / 4u; ++i) w[i] = mix(seed, i);
}

bool matches(const void* p, size_t bytes, uint64_t seed) {
    const auto* w = static_cast<const uint32_t*>(p);
    for (size_t i = 0; i < bytes / 4u; ++i) {
        if (w[i] != mix(seed, i)) return false;
    }
    return true;
}

// Seeds of the content a slot (or snapshot) must hold.
struct Shadow {
    Tokens                tokens;
    std::vector<uint64_t> rows;   // per position, DSA K / V / IK
    uint64_t              ssm  = 0;
    uint64_t              conv = 0;
};

struct Harness {
    NcConfig                     cfg;
    std::unique_ptr<NcStatePool> pool;
    uint64_t                     next_seed = 1;

    template <typename F>
    bool each_row(uint32_t slot, uint32_t pos, uint64_t seed, F&& f) {
        const size_t row = size_t(pool->slot_page_id(slot, pos / kPageTok)) * kPageTok + pos % kPageTok;
        const size_t kb = cfg.dsa_head_dim * 2u, ib = cfg.index_head_dim * 2u;
        for (uint32_t d = 0; d < cfg.total_dsa_kv_layers(); ++d) {
            const NcDsaLayerView v = pool->dsa_layer(d);
            if (!f(static_cast<uint8_t*>(v.k_slab.host_ptr) + row * kb, kb, seed * 64u + d * 3u) ||
                !f(static_cast<uint8_t*>(v.v_slab.host_ptr) + row * kb, kb, seed * 64u + d * 3u + 1u) ||
                !f(static_cast<uint8_t*>(v.ik_slab.host_ptr) + row * ib, ib, seed * 64u + d * 3u + 2u)) {
                return false;
            }
        }
        return true;
    }
    void write_row(uint32_t slot, uint32_t pos, uint64_t seed) {
        (void)each_row(slot, pos, seed, [](uint8_t* p, size_t n, uint64_t s) { fill(p, n, s); return true; });
    }
    float* ssm(uint32_t slot) {
        return static_cast<float*>(pool->gdp_state_layer(0).host_ptr) +
               size_t(pool->gdp_record(slot)) * pool->gdp_state_record_stride_floats();
    }
    uint16_t* conv(int32_t rec) {
        return static_cast<uint16_t*>(pool->gdp_conv_layer(0).host_ptr) +
               size_t(rec) * pool->gdp_conv_record_stride_elems();
    }
    size_t ssm_bytes() const { return size_t(pool->gdp_state_record_stride_floats()) * 4u; }
    size_t conv_bytes() const { return size_t(pool->gdp_conv_record_stride_elems()) * 2u; }

    void write_state(uint32_t slot, Shadow& sh) {
        sh.ssm  = next_seed++;
        sh.conv = next_seed++;
        fill(ssm(slot), ssm_bytes(), sh.ssm);
        fill(conv(pool->current_record(slot)), conv_bytes(), sh.conv);
    }
    void check_slot(uint32_t slot, const Shadow& sh, const char* what) {
        NC_CHECK(pool->seq_len(slot) == sh.tokens.size(), what);
        for (uint32_t p = 0; p < sh.rows.size(); ++p) {
            NC_CHECK(each_row(slot, p, sh.rows[p],
                              [](uint8_t* q, size_t n, uint64_t s) { return matches(q, n, s); }), what);
        }
        if (!sh.tokens.empty()) {
            NC_CHECK(matches(ssm(slot), ssm_bytes(), sh.ssm), what);
            NC_CHECK(matches(conv(pool->current_record(slot)), conv_bytes(), sh.conv), what);
        }
    }
};

void run_property(MetalDevice& dev, bool tape, uint64_t seed, uint32_t steps) {
    Harness h;
    h.cfg.num_gdp         = 1;
    h.cfg.num_dsa         = 1;
    h.cfg.has_mtp         = true;
    h.cfg.gdp_v_heads     = 1;
    h.cfg.gdp_qk_heads    = 1;
    h.cfg.dsa_head_dim    = 16;
    h.cfg.index_head_dim  = 8;
    const uint64_t page_bytes = uint64_t(h.cfg.total_dsa_kv_layers()) * kPageTok * (2u * 16u + 8u) * 2u;
    NcPoolOptions opts;
    opts.factor_tape        = tape;
    opts.snapshot_ram_bytes = 260u << 10;  // about seven snapshots of 32 KiB GDP state plus conv history
    NC_CHECK(NcStatePool::create(dev, h.cfg, kSlots, kPageTok * kMaxPages, kPageTok, page_bytes * kPoolPages, kSpec,
                                 &h.pool, opts).ok(), "create");
    NcStatePool& pool = *h.pool;
    NC_CHECK(pool.num_pages() == kPoolPages, "pool size");

    std::mt19937_64 rng(seed);
    std::map<uint32_t, Shadow> live;
    std::map<Tokens, Shadow>   snaps;  // everything ever captured; the pool may have evicted any of them
    uint32_t restores = 0, captures = 0, cow = 0, ooms = 0, accepts = 0;

    auto drop = [&](uint32_t slot) {
        pool.free_slot(slot);
        live.erase(slot);
    };
    auto pick = [&]() {
        auto it = live.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(rng() % live.size()));
        return it->first;
    };

    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t op = static_cast<uint32_t>(rng() % 100u);
        if (live.empty() || (op < 10u && live.size() < kSlots)) {
            uint32_t slot = 0;
            NC_CHECK(pool.acquire_any_slot(&slot).ok(), "acquire");
            live[slot] = Shadow{};
        } else if (op < 45u) {
            // Append to the next page boundary, or a few tokens. Two page variants make shared prefixes common.
            const uint32_t slot = pick();
            Shadow&        sh   = live[slot];
            const uint32_t len  = static_cast<uint32_t>(sh.tokens.size());
            const uint32_t n    = (rng() % 4u) != 0u ? kPageTok - len % kPageTok : 1u + uint32_t(rng() % 5u);
            if (len + n > kPageTok * kMaxPages) {
                drop(slot);
            } else if (const Status st = pool.ensure_writable(slot, len, len + n); !st.ok()) {
                NC_CHECK(st.code == ErrorCode::OutOfMemory, "only page exhaustion may fail");
                NC_CHECK(pool.free_pages() == 0u && pool.snapshot_stats().entries == 0u,
                         "snapshots are evicted before a live sequence runs out of pages");
                ++ooms;
                drop(slot);
            } else {
                const int32_t variant = static_cast<int32_t>(rng() % 2u);
                for (uint32_t j = 0; j < n; ++j) {
                    NC_CHECK(pool.page_refs(pool.slot_page_id(slot, (len + j) / kPageTok)) == 1u, "private page");
                    sh.tokens.push_back(variant);
                    sh.rows.push_back(h.next_seed++);
                    h.write_row(slot, len + j, sh.rows.back());
                }
                pool.commit_tokens(slot, len + n);
                pool.replay_done(slot);
                h.write_state(slot, sh);
            }
        } else if (op < 55u) {
            // MTP writes its KV row for the last committed position late, i.e. possibly into a shared page.
            const uint32_t slot = pick();
            Shadow&        sh   = live[slot];
            if (!sh.rows.empty()) {
                const uint32_t pos    = static_cast<uint32_t>(sh.rows.size()) - 1u;
                const int32_t  before = pool.slot_page_id(slot, pos / kPageTok);
                const bool     shared = pool.page_refs(before) > 1u;
                if (pool.ensure_writable(slot, pos, pos + 1u).ok()) {
                    const int32_t after = pool.slot_page_id(slot, pos / kPageTok);
                    NC_CHECK(pool.page_refs(after) == 1u, "page is private after ensure_writable");
                    NC_CHECK((after != before) == shared, "copied exactly when shared");
                    cow += shared ? 1u : 0u;
                    sh.rows[pos] = h.next_seed++;
                    h.write_row(slot, pos, sh.rows[pos]);
                } else {
                    ++ooms;
                    drop(slot);
                }
            }
        } else if (op < 72u) {
            const uint32_t slot = pick();
            const Shadow&  sh   = live[slot];
            const bool     ok   = pool.capture_snapshot(slot, sh.tokens, {}, rng() % 4u == 0u).ok();
            NC_CHECK(ok == (!sh.tokens.empty() && sh.tokens.size() % kPageTok == 0u), "captures at page boundaries only");
            if (ok) {
                ++captures;
                snaps[sh.tokens] = sh;
                NC_CHECK(pool.find_snapshot(sh.tokens, sh.tokens.size()) == sh.tokens.size(), "new snapshot is kept");
            }
        } else if (op < 88u && !snaps.empty()) {
            // Look up a prompt that extends a known prefix, then restore whatever the pool still has.
            auto it = snaps.begin();
            std::advance(it, static_cast<std::ptrdiff_t>(rng() % snaps.size()));
            const size_t n = pool.find_snapshot(it->first, it->first.size());
            if (n > 0u) {
                uint32_t slot = 0;
                if (live.size() < kSlots) {
                    NC_CHECK(pool.acquire_any_slot(&slot).ok(), "acquire");
                } else {
                    slot = pick();
                }
                const Tokens key(it->first.begin(), it->first.begin() + static_cast<std::ptrdiff_t>(n));
                const auto   want = snaps.find(key);
                NC_CHECK(want != snaps.end(), "found an entry that was captured");
                const uint32_t free0 = pool.free_pages();
                NC_CHECK(pool.restore_snapshot(slot, key, nullptr, nullptr).ok(), "restore");
                NC_CHECK(pool.free_pages() >= free0, "restore takes no new pages");
                live[slot] = want->second;
                h.check_slot(slot, live[slot], "restored content is what was captured");
                ++restores;
            }
        } else if (op < 92u) {
            // Speculative accept: conv history swaps records, and with the tape the GDP state waits for a replay.
            const uint32_t slot = pick();
            Shadow&        sh   = live[slot];
            const uint32_t len  = static_cast<uint32_t>(sh.tokens.size());
            const uint32_t acc  = 2u + static_cast<uint32_t>(rng() % 3u);
            if (len > 0u && len + acc <= kPageTok * kMaxPages && pool.ensure_writable(slot, len, len + acc).ok()) {
                sh.conv = h.next_seed++;
                fill(h.conv(pool.spec_record(slot, acc - 2u)), h.conv_bytes(), sh.conv);
                sh.ssm = h.next_seed++;
                if (!tape) {
                    fill(static_cast<float*>(pool.gdp_state_layer(0).host_ptr) +
                             size_t(pool.spec_record(slot, acc - 2u)) * pool.gdp_state_record_stride_floats(),
                         h.ssm_bytes(), sh.ssm);
                }
                for (uint32_t j = 0; j < acc; ++j) {
                    sh.tokens.push_back(2);
                    sh.rows.push_back(h.next_seed++);
                    h.write_row(slot, len + j, sh.rows.back());
                }
                const int32_t row = pool.tape_write_row(slot, 0u);
                pool.accept_spec(slot, len + acc, acc);
                if (tape) {
                    NC_CHECK(pool.replay_count(slot) == acc - 1u && pool.replay_row0(slot) == row,
                             "accepted rows are the ones to replay");
                    NC_CHECK(!pool.capture_snapshot(slot, sh.tokens, {}, false).ok(), "no capture with replay pending");
                    fill(h.ssm(slot), h.ssm_bytes(), sh.ssm);  // stands in for the replay by the next forward
                    pool.replay_done(slot);
                }
                ++accepts;
            }
        } else if (op < 95u) {
            // SSD-tier payload round trip through another slot.
            const uint32_t slot = pick();
            const Shadow   sh   = live[slot];
            const size_t   n    = sh.tokens.size();
            const size_t   sz   = pool.prefix_snapshot_bytes(static_cast<uint32_t>(n));
            uint32_t       dst  = 0;
            if (sz > 0u && pool.acquire_any_slot(&dst).ok()) {
                std::vector<uint8_t> buf(sz);
                NC_CHECK(pool.export_prefix_snapshot(slot, static_cast<uint32_t>(n), buf).ok(), "export");
                if (pool.import_prefix_snapshot(dst, static_cast<uint32_t>(n), buf).ok()) {
                    live[dst] = sh;
                } else {
                    pool.free_slot(dst);
                }
            }
        } else {
            drop(pick());
        }

        NC_CHECK(pool.check_invariants(), "refcounts, free list and page table agree");
        const NcSnapshotStats s = pool.snapshot_stats();
        NC_CHECK(s.bytes <= opts.snapshot_ram_bytes, "snapshot budget");
        NC_CHECK(double(s.pinned_bytes) <= opts.max_pinned_fraction * double(opts.snapshot_ram_bytes), "pinned share");
        for (const auto& [slot, sh] : live) h.check_slot(slot, sh, "no live sequence was disturbed");
    }

    const NcSnapshotStats s = pool.snapshot_stats();
    std::printf("  tape=%d steps=%u captures=%u restores=%u cow_copies=%u accepts=%u evictions=%llu oom=%u\n",
                int(tape), steps, captures, restores, cow, accepts, static_cast<unsigned long long>(s.evictions), ooms);
    NC_CHECK(captures > 20u && restores > 20u && cow > 3u && accepts > 5u && s.evictions > 5u, "every path was exercised");

    while (!live.empty()) drop(live.begin()->first);
    NC_CHECK(pool.check_invariants(), "invariants after release");
    // Asking for the whole pool must reclaim every snapshot page.
    for (uint32_t left = kPoolPages; left > 0u;) {
        uint32_t slot = 0;
        NC_CHECK(pool.acquire_any_slot(&slot).ok(), "acquire");
        const uint32_t take = std::min(left, kMaxPages);
        NC_CHECK(pool.ensure_capacity(slot, take * kPageTok).ok(), "snapshot pages are reclaimable");
        left -= take;
    }
    NC_CHECK(pool.free_pages() == 0u && pool.check_invariants(), "no page leaked");
}

// Default sizing must hold every slot at full length; a budget must still be honoured.
void test_default_sizing(MetalDevice& dev) {
    NcConfig cfg;
    cfg.num_dsa        = 1;
    cfg.dsa_head_dim   = 16;
    cfg.index_head_dim = 8;
    NcPoolOptions opts;
    opts.pages_for_two_slots = true;
    std::unique_ptr<NcStatePool> pool;
    NC_CHECK(NcStatePool::create(dev, cfg, 4u, 128u, 16u, 0u, 0u, &pool, opts).ok(), "create");
    NC_CHECK(pool->num_pages() == 16u, "default covers two full-length slots");
    for (uint32_t i = 0; i < 2u; ++i) {
        uint32_t slot = 0;
        NC_CHECK(pool->acquire_any_slot(&slot).ok() && pool->ensure_capacity(slot, 128u).ok(), "two slots fit");
    }
    NC_CHECK(NcStatePool::create(dev, cfg, 1u, 128u, 16u, 0u, 0u, &pool, opts).ok(), "create one slot");
    NC_CHECK(pool->num_pages() == 8u, "one slot needs one share");
    NC_CHECK(NcStatePool::create(dev, cfg, 4u, 600u * 16u, 16u, 0u, 0u, &pool, opts).ok(), "create capped");
    NC_CHECK(pool->num_pages() == 1024u, "default is capped at 1024 pages");
    NC_CHECK(NcStatePool::create(dev, cfg, 4u, 2000u * 16u, 16u, 0u, 0u, &pool, opts).ok(), "create long");
    NC_CHECK(pool->num_pages() == 2000u, "one full-length sequence always fits");
    NC_CHECK(NcStatePool::create(dev, cfg, 4u, 128u, 16u, 0u, 0u, &pool).ok(), "create legacy");
    NC_CHECK(pool->num_pages() == 8u, "legacy sizing covers one slot");
    const uint64_t page_bytes = 16u * (2u * 16u + 8u) * 2u;
    NC_CHECK(NcStatePool::create(dev, cfg, 4u, 128u, 16u, page_bytes * 10u, 0u, &pool, opts).ok(), "create budget");
    NC_CHECK(pool->num_pages() == 10u, "explicit budget wins");
}

} // namespace

int main() {
    std::printf("=== NemoChonk Wave 7 state pool suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    test_default_sizing(*dev);
    for (uint64_t seed : {1u, 2u, 3u}) {
        run_property(*dev, true, seed, 800u);
        run_property(*dev, false, seed, 800u);
    }
    std::printf("=== NEMOCHONK WAVE 7 POOL SUITE PASSED ===\n");
    return 0;
}

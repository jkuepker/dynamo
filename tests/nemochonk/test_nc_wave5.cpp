// tests/nemochonk/test_nc_wave5.cpp — Wave 5 unit + deterministic-seed randomized property tests for NemoChonk:
//   (a) `NcStatePool` page-aligned prefix snapshot export -> reset -> scrambled-page import bit-exact round-trip
//       across GDP FP32 state, GDP BF16 conv history, and all DSA KV + Indexer K pages, plus `RecurrentPrefixCache`
//       L1 RAM + L2 `F_NOCACHE` SSD hit/pin/restore & `leading_system_tokens >= 1024` system-prompt pinning in
//       `NemoChonkEngine` (0-bit cold == L1 cached == L2 SSD reopened with MTP enabled);
//   (b) Batched MTP `c > 1` regression guard (`nc_batch_allows_mtp` property + live `c=1 -> c>1 -> c=1` engine
//       bypass & automatic resume with 0-bit greedy parity);
//   (c) `T > 0` speculative rejection sampling (`SampledWindow::nemochonk()`, `build_target_dist`, `spec_reject_step`,
//       `sample_dist`): strict `u * q < p && p > 0` zero-probability target exclusion (incl. `u == 0`), 1M-draw
//       empirical target-distribution convergence, and live `NemoChonkEngine` `T > 0` MTP support + seeded determinism.

#include "models/nemochonk/nc_graph.hpp"
#include "armature/hash.hpp"
#include "armature/recurrent_cache.hpp"
#include "armature/spec_sampling.hpp"
#include "dynamo/format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

using namespace dynamo;
using namespace dynamo::nemochonk;
namespace fs = std::filesystem;

namespace {

#define NC_CHECK(cond, msg)                                                                           \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                    \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

struct TempWorkDir {
    fs::path path;
    explicit TempWorkDir(const fs::path& p) : path(p) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempWorkDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

struct GenRunOut {
    std::vector<int32_t> tokens;
    RequestMetrics       metrics{};
    FinishReason         reason = FinishReason::None;
};

GenRunOut submit_and_wait(Engine& eng, GenerationRequest req) {
    GenRunOut out;
    std::promise<void> done;
    auto fut = done.get_future();
    Status st = eng.submit(std::move(req), [&](const TokenStreamEvent& ev) {
        for (int32_t t : ev.token_ids) out.tokens.push_back(t);
        if (ev.finish_reason != FinishReason::None) {
            out.reason  = ev.finish_reason;
            out.metrics = ev.metrics;
            done.set_value();
        }
    });
    NC_CHECK(st.ok(), st.message.c_str());
    fut.get();
    NC_CHECK(out.reason == FinishReason::Length || out.reason == FinishReason::Stop, "unexpected FinishReason");
    return out;
}

// =========================================================================================================
// Suite (a.1): NcStatePool prefix snapshot export -> reset -> scrambled-page import property test
// =========================================================================================================
void suite_state_pool_snapshot_properties(const fs::path& work) {
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");

    std::mt19937_64 rng(0x5EED20261228ULL);
    constexpr uint32_t kTrials = 48;

    for (uint32_t tr = 0; tr < kTrials; ++tr) {
        NcConfig cfg{};
        cfg.num_gdp         = 1u + static_cast<uint32_t>(rng() % 4u);
        cfg.num_dsa         = 1u + static_cast<uint32_t>(rng() % 3u);
        cfg.has_mtp         = (tr % 2u) == 0u;
        cfg.gdp_v_heads     = 2u + static_cast<uint32_t>(rng() % 3u);
        cfg.gdp_qk_heads    = 2u;
        cfg.gdp_conv_kernel = kGdpConvKernel;
        cfg.gdp_householder = kGdpMaxHouseholder;
        cfg.dsa_head_dim    = 256u;
        cfg.index_head_dim  = 128u;

        const uint32_t page_tokens = (tr % 3u == 0u) ? 16u : ((tr % 3u == 1u) ? 32u : 64u);
        const uint32_t max_slots   = 3u;
        const uint32_t max_pages   = 6u;
        const uint32_t max_len     = page_tokens * max_pages;
        const uint32_t spec_recs   = 3u;

        const uint64_t per_page = uint64_t(cfg.total_dsa_kv_layers()) * page_tokens *
                                  (2ull * cfg.dsa_head_dim + cfg.index_head_dim) * 2ull;
        std::unique_ptr<NcStatePool> pool;
        NC_CHECK(NcStatePool::create(*dev, cfg, max_slots, max_len, page_tokens,
                                     per_page * 16ull, spec_recs, &pool).ok(),
                 "NcStatePool::create");

        // Reject invalid / unaligned snapshot sizes.
        NC_CHECK(pool->prefix_snapshot_bytes(0u) == 0u, "0 tokens must return 0 bytes");
        NC_CHECK(pool->prefix_snapshot_bytes(page_tokens - 1u) == 0u, "unaligned tokens must return 0 bytes");
        NC_CHECK(pool->prefix_snapshot_bytes(max_len + page_tokens) == 0u, "overflow tokens must return 0 bytes");

        uint32_t s_src = 0, s_decoy = 0, s_dst = 0;
        NC_CHECK(pool->acquire_any_slot(&s_src).ok(), "acquire s_src");
        NC_CHECK(pool->acquire_any_slot(&s_decoy).ok(), "acquire s_decoy");
        NC_CHECK(pool->acquire_any_slot(&s_dst).ok(), "acquire s_dst");

        const uint32_t n_pages  = 1u + static_cast<uint32_t>(rng() % 4u);
        const uint32_t n_tokens = n_pages * page_tokens;
        NC_CHECK(pool->ensure_capacity(s_src, n_tokens).ok(), "ensure_capacity s_src");

        // Exercise accept_spec record swapping so `s_src`'s active `cur` record is a swapped spec record!
        const uint32_t swap_acc = 1u + static_cast<uint32_t>(rng() % 4u);
        pool->accept_spec(s_src, n_tokens, swap_acc);
        const int32_t cur_src = pool->current_record(s_src);
        NC_CHECK(cur_src >= 0, "cur_src valid");

        // Poison ALL GDP state & conv records first so any off-by-record bug fails immediately.
        const uint32_t ssm_stride  = pool->gdp_state_record_stride_floats();
        const uint32_t conv_stride = pool->gdp_conv_record_stride_elems();
        const uint32_t ssm_layer   = ssm_stride / cfg.num_gdp;
        const uint32_t conv_layer  = conv_stride / cfg.num_gdp;

        auto* ssm_all  = static_cast<float*>(pool->gdp_state_layer(0).host_ptr);
        auto* conv_all = static_cast<uint16_t*>(pool->gdp_conv_layer(0).host_ptr);
        for (uint32_t r = 0; r < pool->total_records(); ++r) {
            for (uint32_t i = 0; i < ssm_stride; ++i) ssm_all[size_t(r) * ssm_stride + i] = -777.25f;
            for (uint32_t i = 0; i < conv_stride; ++i) conv_all[size_t(r) * conv_stride + i] = 0xDEADu;
        }

        // Fill expected GDP state floats, GDP conv BF16 elements, and DSA K/V/IK page bytes for s_src.
        std::vector<float>    exp_ssm(ssm_stride);
        std::vector<uint16_t> exp_conv(conv_stride);
        for (uint32_t g = 0; g < cfg.num_gdp; ++g) {
            auto* g_ssm  = static_cast<float*>(pool->gdp_state_layer(g).host_ptr);
            auto* g_conv = static_cast<uint16_t*>(pool->gdp_conv_layer(g).host_ptr);
            for (uint32_t i = 0; i < ssm_layer; ++i) {
                const float val = float(int32_t(rng() % 200001) - 100000) * 0.00390625f;
                g_ssm[size_t(cur_src) * ssm_stride + i] = val;
                exp_ssm[size_t(g) * ssm_layer + i]      = val;
            }
            for (uint32_t i = 0; i < conv_layer; ++i) {
                const uint16_t val = static_cast<uint16_t>(rng() & 0xFFFFu);
                g_conv[size_t(cur_src) * conv_stride + i] = val;
                exp_conv[size_t(g) * conv_layer + i]      = val;
            }
        }

        const uint32_t D_layers = cfg.total_dsa_kv_layers();
        const size_t   k_pbytes = size_t(page_tokens) * cfg.dsa_head_dim * sizeof(uint16_t);
        const size_t   i_pbytes = size_t(page_tokens) * cfg.index_head_dim * sizeof(uint16_t);
        std::vector<uint8_t> exp_k(D_layers * n_pages * k_pbytes);
        std::vector<uint8_t> exp_v(D_layers * n_pages * k_pbytes);
        std::vector<uint8_t> exp_ik(D_layers * n_pages * i_pbytes);

        std::vector<int32_t> src_pids(n_pages);
        for (uint32_t p = 0; p < n_pages; ++p) {
            src_pids[p] = pool->slot_page_id(s_src, p);
            NC_CHECK(src_pids[p] >= 0, "src page id valid");
        }
        for (uint32_t d = 0; d < D_layers; ++d) {
            const NcDsaLayerView dv = pool->dsa_layer(d);
            auto* kp  = static_cast<uint8_t*>(dv.k_slab.host_ptr);
            auto* vp  = static_cast<uint8_t*>(dv.v_slab.host_ptr);
            auto* ikp = static_cast<uint8_t*>(dv.ik_slab.host_ptr);
            for (uint32_t p = 0; p < n_pages; ++p) {
                const size_t pid = static_cast<size_t>(src_pids[p]);
                for (size_t b = 0; b < k_pbytes; ++b) {
                    const uint8_t kb = static_cast<uint8_t>(rng());
                    const uint8_t vb = static_cast<uint8_t>(rng());
                    kp[pid * k_pbytes + b]                      = kb;
                    vp[pid * k_pbytes + b]                      = vb;
                    exp_k[(size_t(d) * n_pages + p) * k_pbytes + b] = kb;
                    exp_v[(size_t(d) * n_pages + p) * k_pbytes + b] = vb;
                }
                for (size_t b = 0; b < i_pbytes; ++b) {
                    const uint8_t ib = static_cast<uint8_t>(rng());
                    ikp[pid * i_pbytes + b]                      = ib;
                    exp_ik[(size_t(d) * n_pages + p) * i_pbytes + b] = ib;
                }
            }
        }

        const size_t snap_bytes = pool->prefix_snapshot_bytes(n_tokens);
        NC_CHECK(snap_bytes > 0u, "snap_bytes > 0");
        std::vector<uint8_t> snap(snap_bytes, 0u);
        NC_CHECK(pool->export_prefix_snapshot(s_src, n_tokens, snap).ok(), "export_prefix_snapshot");

        // Scramble physical page allocation: wipe s_src's old memory, reset s_src FIRST (pushing src_pids onto
        // the top of free_pages_), then allocate on s_decoy so s_decoy claims src_pids and s_dst receives
        // guaranteed disjoint physical page IDs on import!
        for (uint32_t d = 0; d < D_layers; ++d) {
            const NcDsaLayerView dv = pool->dsa_layer(d);
            for (int32_t pid : src_pids) {
                std::memset(static_cast<uint8_t*>(dv.k_slab.host_ptr) + size_t(pid) * k_pbytes, 0xAA, k_pbytes);
                std::memset(static_cast<uint8_t*>(dv.v_slab.host_ptr) + size_t(pid) * k_pbytes, 0x55, k_pbytes);
                std::memset(static_cast<uint8_t*>(dv.ik_slab.host_ptr) + size_t(pid) * i_pbytes, 0xCC, i_pbytes);
            }
        }
        pool->reset_slot(s_src);
        NC_CHECK(pool->ensure_capacity(s_decoy, n_pages * page_tokens).ok(), "decoy capacity");

        // Import into s_dst (and verify different physical page IDs!).
        NC_CHECK(pool->import_prefix_snapshot(s_dst, n_tokens, snap).ok(), "import_prefix_snapshot");
        NC_CHECK(pool->seq_len(s_dst) == n_tokens, "restored seq_len");
        NC_CHECK(pool->state_in_record(s_dst) == pool->current_record(s_dst), "restored state_valid");
        bool any_diff_pid = false;
        const auto* pt_host = static_cast<const int32_t*>(pool->page_table().host_ptr);
        for (uint32_t p = 0; p < n_pages; ++p) {
            const int32_t dpid = pool->slot_page_id(s_dst, p);
            NC_CHECK(dpid >= 0, "dst page id valid");
            NC_CHECK(pt_host[size_t(s_dst) * pool->max_pages_per_slot() + p] == dpid, "page_table entry matches");
            if (dpid != src_pids[p]) any_diff_pid = true;
        }
        NC_CHECK(any_diff_pid, "physical page scramble did not remap page IDs");

        const int32_t cur_dst = pool->current_record(s_dst);
        for (uint32_t g = 0; g < cfg.num_gdp; ++g) {
            const auto* g_ssm  = static_cast<const float*>(pool->gdp_state_layer(g).host_ptr);
            const auto* g_conv = static_cast<const uint16_t*>(pool->gdp_conv_layer(g).host_ptr);
            NC_CHECK(std::memcmp(g_ssm + size_t(cur_dst) * ssm_stride,
                                 exp_ssm.data() + size_t(g) * ssm_layer,
                                 ssm_layer * sizeof(float)) == 0,
                     "GDP FP32 state round-trip mismatch");
            NC_CHECK(std::memcmp(g_conv + size_t(cur_dst) * conv_stride,
                                 exp_conv.data() + size_t(g) * conv_layer,
                                 conv_layer * sizeof(uint16_t)) == 0,
                     "GDP BF16 conv round-trip mismatch");
        }
        for (uint32_t d = 0; d < D_layers; ++d) {
            const NcDsaLayerView dv = pool->dsa_layer(d);
            const auto* kp  = static_cast<const uint8_t*>(dv.k_slab.host_ptr);
            const auto* vp  = static_cast<const uint8_t*>(dv.v_slab.host_ptr);
            const auto* ikp = static_cast<const uint8_t*>(dv.ik_slab.host_ptr);
            for (uint32_t p = 0; p < n_pages; ++p) {
                const size_t pid = static_cast<size_t>(pool->slot_page_id(s_dst, p));
                NC_CHECK(std::memcmp(kp + pid * k_pbytes, exp_k.data() + (size_t(d) * n_pages + p) * k_pbytes, k_pbytes) == 0,
                         "DSA K page round-trip mismatch");
                NC_CHECK(std::memcmp(vp + pid * k_pbytes, exp_v.data() + (size_t(d) * n_pages + p) * k_pbytes, k_pbytes) == 0,
                         "DSA V page round-trip mismatch");
                NC_CHECK(std::memcmp(ikp + pid * i_pbytes, exp_ik.data() + (size_t(d) * n_pages + p) * i_pbytes, i_pbytes) == 0,
                         "DSA Indexer K page round-trip mismatch");
            }
        }

        // OOM rollback invariant: exhaust remaining free pages on s_decoy, then verify import into s_src
        // fails with OutOfMemory without leaking a single physical page!
        pool->free_slot(s_decoy);
        NC_CHECK(pool->acquire_any_slot(&s_decoy).ok(), "reacquire decoy");
        const uint32_t avail = pool->free_pages();
        if (avail >= n_pages) {
            const uint32_t take = avail - n_pages + 1u;
            if (take <= pool->max_pages_per_slot()) {
                NC_CHECK(pool->ensure_capacity(s_decoy, take * page_tokens).ok(), "exhaust free pages");
                const uint32_t before_oom = pool->free_pages();
                const Status oom_st = pool->import_prefix_snapshot(s_src, n_tokens, snap);
                NC_CHECK(oom_st.code == ErrorCode::OutOfMemory, "expected OutOfMemory");
                NC_CHECK(pool->free_pages() == before_oom, "OOM import leaked physical pages");
                NC_CHECK(pool->seq_len(s_src) == 0u && pool->state_in_record(s_src) == -1, "OOM import left dirty slot");
            }
        }

        // Round-trip through RecurrentPrefixCache L1 RAM -> close -> L2 SSD reopen (persisted pin!).
        if (tr < 4u) {
            const fs::path ssd_dir = work / ("rpc_pool_" + std::to_string(tr));
            armature::cache::RecurrentPrefixCacheConfig pcfg{};
            pcfg.ram_max_bytes       = 64ULL << 20;
            pcfg.ssd_dir             = ssd_dir.string();
            pcfg.ssd_max_bytes       = 128ULL << 20;
            pcfg.max_pinned_fraction = 0.50;
            pcfg.family              = "nemochonk";
            pcfg.build_fp            = armature::hash::blake3_256(&tr, sizeof(tr));

            std::vector<int32_t> key_toks(n_tokens + 5u);
            for (size_t i = 0; i < key_toks.size(); ++i) key_toks[i] = static_cast<int32_t>(10 + (i * 13) % 240);

            armature::cache::RecurrentEntryMeta meta{};
            meta.user_meta[0] = n_tokens;
            meta.extra_meta   = {1, 2, 3, 4};

            {
                armature::cache::RecurrentPrefixCache cache;
                NC_CHECK(cache.open(pcfg).ok(), "RecurrentPrefixCache::open");
                NC_CHECK(cache.put(std::span<const int32_t>(key_toks.data(), n_tokens), snap, meta, /*pinned=*/true).ok(),
                         "RecurrentPrefixCache::put");
                armature::cache::RecurrentPrefixMatch m1{};
                NC_CHECK(cache.lookup_longest(key_toks, key_toks.size() - 1u, &m1).ok(), "L1 lookup");
                NC_CHECK(m1.matched_tokens == n_tokens && m1.from_ram && m1.pinned && m1.meta == meta, "L1 match");
                NC_CHECK(m1.payload_bytes == snap.size() && std::memcmp(m1.payload.get(), snap.data(), snap.size()) == 0,
                         "L1 payload exact");
                cache.close();
            }
            {
                // Reopen from disk: L1 RAM is cold, L2 SSD holds the persisted pinned entry!
                armature::cache::RecurrentPrefixCache cache2;
                NC_CHECK(cache2.open(pcfg).ok(), "RecurrentPrefixCache::open (reopen)");
                NC_CHECK(cache2.stats().ssd_pinned_bytes > 0u, "SSD pin persisted across restart");
                armature::cache::RecurrentPrefixMatch m2{};
                NC_CHECK(cache2.lookup_longest(key_toks, key_toks.size() - 1u, &m2).ok(), "L2 SSD lookup");
                NC_CHECK(m2.matched_tokens == n_tokens && m2.from_ssd && m2.pinned && m2.meta == meta, "L2 SSD match");
                NC_CHECK(m2.payload_bytes == snap.size() && std::memcmp(m2.payload.get(), snap.data(), snap.size()) == 0,
                         "L2 SSD payload exact");
            }
        }
    }
    std::printf("[PASS] Suite (a.1): NcStatePool snapshot export/reset/import + L1/L2 RecurrentPrefixCache (%u randomized trials)\n",
                kTrials);
}

// =========================================================================================================
// Suite (b.1) & (c.1/c.2): Pure CPU property tests for batched MTP policy & T > 0 spec_reject_step
// =========================================================================================================
void suite_policy_and_spec_sampling_properties() {
    // (b.1) Exhaustive + randomized batched MTP policy test:
    //       batch_size > 1 MUST disable MTP when guard is on; batch_size == 1 MUST enable MTP when runtime_spec && spec_k > 0.
    for (uint32_t spec_k = 0; spec_k <= 7; ++spec_k) {
        for (bool rt_on : {false, true}) {
            for (uint32_t batch_sz = 0; batch_sz <= 32; ++batch_sz) {
                const bool allowed = nc_batch_allows_mtp(rt_on, spec_k, batch_sz, /*guard_enabled=*/true);
                if (!rt_on || spec_k == 0u || batch_sz == 0u) {
                    NC_CHECK(!allowed, "MTP must be off when spec disabled or batch_sz == 0");
                } else if (batch_sz == 1u) {
                    NC_CHECK(allowed, "MTP must be enabled at batch_size == 1");
                } else {
                    NC_CHECK(!allowed, "MTP must be disabled whenever batch_size > 1");
                }
                const bool unguarded = nc_batch_allows_mtp(rt_on, spec_k, batch_sz, /*guard_enabled=*/false);
                if (rt_on && spec_k > 0u && batch_sz >= 1u) {
                    NC_CHECK(unguarded, "rollback flag guard_enabled=false must allow batched MTP");
                }
            }
        }
    }

    // (c.1) Zero-probability target exclusion: u == 0 MUST NEVER admit p == 0!
    for (double q : {0.0, 1e-300, 1e-9, 0.01, 0.5, 0.99, 1.0}) {
        NC_CHECK(!armature::cache::spec_accepts(0.0, q, 0.0), "u == 0 admitted zero-probability target token!");
        NC_CHECK(!armature::cache::spec_accepts(-0.0, q, 0.0), "u == 0 admitted -0.0 target token!");
    }
    // Strict inequality boundary: when p < q and u * q == p, spec_accepts must reject (strict `<`, because u in [0, 1)).
    NC_CHECK(!armature::cache::spec_accepts(0.25, 0.50, 0.50), "u * q == p must reject under strict inequality");
    NC_CHECK(armature::cache::spec_accepts(0.50, 0.50, 0.999999), "p >= q must always accept when p > 0");

    // 200,000 randomized adversarial zero-mass trials where draft `q` proposes tokens truncated out of `p`
    // (top_k, top_p, min_p, -inf / logit_bias), verifying 0 impossible tokens are EVER emitted!
    std::mt19937_64 rng(0xBEEF12345678ULL);
    uint64_t splitmix_state = 1ULL;
    constexpr uint32_t kZeroTrials = 200000;
    for (uint32_t t = 0; t < kZeroTrials; ++t) {
        constexpr uint32_t V = 16;
        std::array<float, V> t_lg{};
        std::array<float, V> d_lg{};
        for (uint32_t i = 0; i < V; ++i) {
            t_lg[i] = float(int32_t(rng() % 2001) - 1000) * 0.01f;
            d_lg[i] = float(int32_t(rng() % 2001) - 1000) * 0.01f;
        }
        // Force tokens [6..15] to have zero target mass via top_k / min_p / -inf, while giving them huge draft mass!
        for (uint32_t i = 6; i < V; ++i) d_lg[i] += 8.0f;
        t_lg[14] = -std::numeric_limits<float>::infinity();
        t_lg[15] = std::numeric_limits<float>::quiet_NaN();

        SamplingParams tsp{};
        tsp.temperature = 0.8f;
        tsp.top_k       = 4;
        tsp.top_p       = 0.85f;
        tsp.min_p       = 0.05f;

        SamplingParams dsp{};
        dsp.temperature = 0.7f;

        const auto p = armature::cache::build_target_dist(t_lg, tsp, true);
        const auto q = armature::cache::build_target_dist(d_lg, dsp, true);
        NC_CHECK(!p.empty() && !q.empty(), "non-empty dists");

        const int32_t draft_tok = armature::cache::sample_dist(q, &splitmix_state);
        int32_t out_tok = -1;
        const bool acc = armature::cache::spec_reject_step(p, q, draft_tok, &splitmix_state, &out_tok);
        NC_CHECK(out_tok >= 0 && out_tok < int32_t(V), "out_tok in vocab range");
        NC_CHECK(p.prob_of(out_tok) > 0.0, "spec_reject_step emitted a zero-probability target token!");
        if (p.prob_of(draft_tok) == 0.0) {
            NC_CHECK(!acc, "spec_reject_step accepted a zero-probability draft token!");
        }
    }

    // (c.2) Unbiased target distribution property test: 25 randomized (p, q) pairs x 40,000 draws = 1,000,000 samples.
    constexpr uint32_t kDistConfigs = 25;
    constexpr uint32_t kDrawsPerCfg = 40000;
    double worst_tv = 0.0;
    for (uint32_t c = 0; c < kDistConfigs; ++c) {
        const uint32_t V = 10u + (c % 11u);
        std::vector<float> t_lg(V), d_lg(V);
        for (uint32_t i = 0; i < V; ++i) {
            t_lg[i] = float(int32_t(rng() % 601) - 300) * 0.01f;
            // Make draft `q` deliberately skewed / anti-correlated on odd configs to stress rejection + residual!
            d_lg[i] = ((c & 1u) != 0u) ? (-t_lg[i] * 1.5f) : (float(int32_t(rng() % 801) - 400) * 0.01f);
        }
        SamplingParams tsp{};
        tsp.temperature = 0.5f + 0.1f * float(c % 8u);
        tsp.top_k       = (c % 3u == 0u) ? int32_t(V / 2u) : 0;
        tsp.top_p       = (c % 4u == 0u) ? 0.80f : 1.0f;
        tsp.min_p       = (c % 5u == 0u) ? 0.06f : 0.0f;

        SamplingParams dsp = tsp;
        dsp.temperature    = std::max(0.2f, tsp.temperature * 0.85f);
        dsp.top_k          = 0;
        dsp.top_p          = 1.0f;
        dsp.min_p          = 0.0f;

        const auto p = armature::cache::build_target_dist(t_lg, tsp, true);
        const auto q = armature::cache::build_target_dist(d_lg, dsp, true);

        std::vector<uint32_t> counts(V, 0u);
        for (uint32_t s = 0; s < kDrawsPerCfg; ++s) {
            const int32_t dtok = armature::cache::sample_dist(q, &splitmix_state);
            int32_t       otok = -1;
            (void)armature::cache::spec_reject_step(p, q, dtok, &splitmix_state, &otok);
            NC_CHECK(otok >= 0 && static_cast<uint32_t>(otok) < V, "otok out of bounds");
            NC_CHECK(p.prob_of(otok) > 0.0, "zero-prob token sampled");
            ++counts[static_cast<size_t>(otok)];
        }
        double tv = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            const double emp = double(counts[i]) / double(kDrawsPerCfg);
            tv += 0.5 * std::abs(emp - p.prob_of(static_cast<int32_t>(i)));
        }
        worst_tv = std::max(worst_tv, tv);
        NC_CHECK(tv < 0.018, "empirical spec_reject_step distribution diverged from target p");
    }

    // Verify SampledWindow::nemochonk() causal draw/observe loop stays well-behaved across confidence regimes.
    armature::cache::SampledWindow sw(armature::cache::SampledWindowConfig::nemochonk());
    sw.start(3u);
    NC_CHECK(sw.draw(0.95), "high-confidence depth-0 draft should be drawn");
    sw.observe(1u, 12.0);
    sw.start(3u);
    NC_CHECK(!sw.draw(0.01), "near-zero confidence draft should be gated off");
    sw.observe(0u, 10.0);

    std::printf("[PASS] Suite (b.1 + c.1/c.2): Batched MTP policy + %u zero-mass trials + 1M-draw unbiased TV=%.4f\n",
                kZeroTrials, worst_tv);
}

// =========================================================================================================
// Suite (a.2, b.2, c.3): End-to-end GPU NemoChonkEngine verification on synthetic MTP bundle
// =========================================================================================================
void suite_engine_prefix_cache_batch_guard_and_sampled_mtp(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] suite_engine_prefix_cache_batch_guard_and_sampled_mtp: %s not found\n", gen_py.c_str());
        return;
    }

    const fs::path golden_dir = work / "tiny_base";
    const fs::path mtp_ckpt   = work / "tiny_mtp_ckpt";
    const fs::path mtp_bundle = work / "tiny_mtp.dynamo";
    NC_CHECK(run_cmd("python3 " + gen_py.string() + " --out " + golden_dir.string() +
                     " --seed 0 --prompt-len 16 --decode-steps 4 >/dev/null") == 0,
             "gen_nemochonk_tiny_golden.py failed");

    const std::string py_aug =
        "python3 -c '\n"
        "import json, shutil, struct\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "src = Path(\"" + (golden_dir / "checkpoint").string() + "\")\n"
        "dst = Path(\"" + mtp_ckpt.string() + "\")\n"
        "shutil.copytree(src, dst, dirs_exist_ok=True)\n"
        "p = json.loads((dst / \"params.json\").read_text())\n"
        "p[\"mtp\"] = {\"n_layers\": 1, \"depth\": 3}\n"
        "(dst / \"params.json\").write_text(json.dumps(p, indent=2))\n"
        "raw = (dst / \"consolidated.safetensors\").read_bytes()\n"
        "hlen = struct.unpack(\"<Q\", raw[:8])[0]\n"
        "hdr = json.loads(raw[8:8+hlen])\n"
        "data = raw[8+hlen:]\n"
        "tensors = {}\n"
        "for k, v in hdr.items():\n"
        "    if k == \"__metadata__\": continue\n"
        "    s, e = v[\"data_offsets\"]\n"
        "    tensors[k] = (v[\"dtype\"], v[\"shape\"], data[s:e])\n"
        "skip = (\"attention_connection\", \"ffn_connection\", \"shortcut_moe_reader\")\n"
        "for k, val in list(tensors.items()):\n"
        "    if k.startswith(\"layers.2.\") and not any(x in k for x in skip):\n"
        "        tensors[\"mtp_layers.0.\" + k[len(\"layers.2.\"):]] = val\n"
        "rng = np.random.default_rng(7)\n"
        "def bf16(a):\n"
        "    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)\n"
        "    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()\n"
        "D = p[\"dim\"]\n"
        "tensors[\"mtp_norm_e.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_norm_h.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_norm.weight\"]   = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_linear.weight\"] = (\"BF16\", [D, 2*D], bf16(rng.standard_normal((D, 2*D)) / np.sqrt(2*D)))\n"
        "nh = {\"__metadata__\": {\"format\": \"pt\"}}\n"
        "blobs = []\n"
        "off = 0\n"
        "for k in sorted(tensors):\n"
        "    dt, sh, b = tensors[k]\n"
        "    nh[k] = {\"dtype\": dt, \"shape\": sh, \"data_offsets\": [off, off + len(b)]}\n"
        "    off += len(b); blobs.append(b)\n"
        "hj = json.dumps(nh, separators=(\",\", \":\")).encode()\n"
        "hj += b\" \" * ((8 - len(hj) % 8) % 8)\n"
        "with open(dst / \"consolidated.safetensors\", \"wb\") as f:\n"
        "    f.write(struct.pack(\"<Q\", len(hj))); f.write(hj)\n"
        "    for b in blobs: f.write(b)\n"
        "'";
    NC_CHECK(run_cmd(py_aug) == 0, "augment tiny checkpoint with MTP failed");
    NC_CHECK(run_cmd("cd " + repo_root.string() +
                     " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     mtp_ckpt.string() + " -o " + mtp_bundle.string() + " >/dev/null") == 0,
             "pack_nemochonk.py failed");

    BundleInfo info;
    NC_CHECK(peek_bundle_info(mtp_bundle.string(), &info).ok(), "peek_bundle_info");

    // -----------------------------------------------------------------------------------------------------
    // (a.2) Live NemoChonkEngine RecurrentPrefixCache (L1 RAM + L2 SSD) + leading_system_tokens >= 1024 pin
    // -----------------------------------------------------------------------------------------------------
    const fs::path ssd_dir = work / "nc_ssd_cache";
    EngineConfig cfg_nocache{};
    cfg_nocache.model_path          = mtp_bundle.string();
    cfg_nocache.max_model_len       = 2048;
    cfg_nocache.max_num_seqs        = 4;
    cfg_nocache.prefill_chunk       = 512;
    cfg_nocache.kv_page_tokens      = 64;
    cfg_nocache.enable_prefix_cache = false;
    cfg_nocache.strict_rows_exact   = true;
    cfg_nocache.spec.mode           = SpecMode::Mtp;
    cfg_nocache.spec.max_draft_k    = 3;

    EngineConfig cfg_cached        = cfg_nocache;
    cfg_cached.enable_prefix_cache = true;
    cfg_cached.ram_cache_max_bytes = 64ULL << 20;
    cfg_cached.ssd_cache_dir       = ssd_dir.string();
    cfg_cached.ssd_cache_max_bytes = 128ULL << 20;

    // Build two Tekken-framed prompts sharing a 1,030-token system block (`<s>=1, [SYSTEM_PROMPT]=17, ..., [/SYSTEM_PROMPT]=18`)
    // followed by DIFFERENT `[INST]...[/INST]` user turns (`[INST]=3, [/INST]=4`), so `leading_system_tokens == 1030 >= 1024`
    // pins the 1,024-token page-aligned prefix (`16 * 64 = 1024`)!
    std::vector<int32_t> sys_prefix;
    sys_prefix.reserve(1030);
    sys_prefix.push_back(1);   // <s>
    sys_prefix.push_back(17);  // [SYSTEM_PROMPT]
    for (uint32_t i = 0; i < 1027u; ++i) {
        sys_prefix.push_back(static_cast<int32_t>(20 + (i * 7) % 200));  // avoid control ids 0..19
    }
    sys_prefix.push_back(18);  // [/SYSTEM_PROMPT] (total = 1030 tokens)

    std::vector<int32_t> prompt_a = sys_prefix;
    prompt_a.push_back(3);  // [INST]
    for (int32_t t : {31, 42, 53, 64, 75, 86, 97, 108, 119, 130}) prompt_a.push_back(t);
    prompt_a.push_back(4);  // [/INST]

    std::vector<int32_t> prompt_b = sys_prefix;
    prompt_b.push_back(3);  // [INST]
    for (int32_t t : {140, 151, 162, 173, 184, 195, 206, 217, 25, 36, 47, 58}) prompt_b.push_back(t);
    prompt_b.push_back(4);  // [/INST]

    auto make_greedy_req = [](const std::vector<int32_t>& p, uint32_t max_toks) {
        GenerationRequest r;
        r.prompt_tokens        = p;
        r.sampling.max_tokens  = max_toks;
        r.sampling.temperature = 0.0f;
        r.sampling.ignore_eos  = true;
        return r;
    };

    std::vector<int32_t> ref_b_tokens;
    {
        std::unique_ptr<NemoChonkEngine> eng_ref;
        NC_CHECK(NemoChonkEngine::create(cfg_nocache, info, &eng_ref).ok(), "create eng_ref");
        NC_CHECK(!eng_ref->server_info().ssd_cache_on, "nocache ssd_cache_on must be false");
        NC_CHECK(eng_ref->start().ok(), "start eng_ref");
        ref_b_tokens = submit_and_wait(*eng_ref, make_greedy_req(prompt_b, 16)).tokens;
        eng_ref->stop();
    }

    {
        std::unique_ptr<NemoChonkEngine> eng1;
        NC_CHECK(NemoChonkEngine::create(cfg_cached, info, &eng1).ok(), "create eng1");
        NC_CHECK(eng1->server_info().ssd_cache_on, "cached ssd_cache_on must be true");
        NC_CHECK(eng1->leading_system_tokens(prompt_a) == 1030u, "leading_system_tokens(prompt_a) == 1030");
        NC_CHECK(eng1->leading_system_tokens(prompt_b) == 1030u, "leading_system_tokens(prompt_b) == 1030");
        NC_CHECK(eng1->start().ok(), "start eng1");

        // Request A: cold miss, populates & pins the 1024-token system prefix in L1 RAM and L2 SSD!
        const GenRunOut out_a = submit_and_wait(*eng1, make_greedy_req(prompt_a, 8));
        NC_CHECK(out_a.metrics.cached_tokens == 0u, "cold request cached_tokens == 0");
        const auto st_after_a = eng1->prefix_cache_stats();
        NC_CHECK(st_after_a.ram_pinned_bytes > 0u && st_after_a.ssd_pinned_bytes > 0u,
                 "1024-token system prefix must be pinned in both L1 RAM and L2 SSD");

        // Request B: hits the pinned 1024-token system prefix in L1 RAM despite different user tail!
        const GenRunOut out_b_ram = submit_and_wait(*eng1, make_greedy_req(prompt_b, 16));
        NC_CHECK(out_b_ram.metrics.cached_tokens == 1024u, "L1 hit must restore 1024 system tokens");
        NC_CHECK(out_b_ram.tokens == ref_b_tokens, "0-bit mismatch between L1 cached and cold prefill");

        const PrometheusSnapshot pm1 = eng1->metrics_snapshot();
        NC_CHECK(pm1.prefix_cache_hits_total == 1024u, "Prometheus prefix_cache_hits_total == 1024");
        NC_CHECK(pm1.prefix_cache_queries_tot == prompt_a.size() + prompt_b.size(),
                 "Prometheus prefix_cache_queries_tot == sum of prompt lengths");
        eng1->stop();
    }

    {
        // Reopen a fresh NemoChonkEngine on the SAME ssd_cache_dir (cold L1 RAM, warm L2 SSD!).
        std::unique_ptr<NemoChonkEngine> eng2;
        NC_CHECK(NemoChonkEngine::create(cfg_cached, info, &eng2).ok(), "create eng2 (SSD reopen)");
        NC_CHECK(eng2->prefix_cache_stats().ssd_pinned_bytes > 0u, "SSD pin persisted across engine restart");
        NC_CHECK(eng2->start().ok(), "start eng2");

        const GenRunOut out_b_ssd = submit_and_wait(*eng2, make_greedy_req(prompt_b, 16));
        NC_CHECK(out_b_ssd.metrics.cached_tokens == 1024u, "L2 SSD hit must restore 1024 system tokens");
        NC_CHECK(out_b_ssd.tokens == ref_b_tokens, "0-bit mismatch between L2 SSD restored and cold prefill");

        const PrometheusSnapshot pm2 = eng2->metrics_snapshot();
        NC_CHECK(pm2.prefix_cache_hits_total == 1024u, "eng2 prefix_cache_hits_total == 1024");
        NC_CHECK(pm2.ssd_cache_hits_total == 1u && pm2.ssd_cache_read_bytes_tot > 0u,
                 "eng2 ssd_cache_hits_total and ssd_cache_read_bytes_tot must record L2 SSD restore");
        eng2->stop();
    }

    // -----------------------------------------------------------------------------------------------------
    // (b.2) Live batched MTP c > 1 bypass & automatic c == 1 resume + (c.3) live T > 0 sampled MTP
    // -----------------------------------------------------------------------------------------------------
    EngineConfig cfg_off = cfg_nocache;
    cfg_off.spec.mode    = SpecMode::Off;

    std::unique_ptr<NemoChonkEngine> eng_off, eng_mtp;
    NC_CHECK(NemoChonkEngine::create(cfg_off, info, &eng_off).ok(), "create eng_off");
    // Gate under test is the neural MTP bypass: keep draft-free MorphSpec (default ON) out of `spec_steps`.
    ::setenv("DYNAMO_NO_NC_W9_MORPH_SPEC", "1", 1);
    NC_CHECK(NemoChonkEngine::create(cfg_nocache, info, &eng_mtp).ok(), "create eng_mtp");
    ::unsetenv("DYNAMO_NO_NC_W9_MORPH_SPEC");
    NC_CHECK(eng_off->start().ok(), "start eng_off");
    NC_CHECK(eng_mtp->start().ok(), "start eng_mtp");

    const std::vector<int32_t> p1 = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<int32_t> p2 = {19, 29, 39, 49, 59, 69, 79, 89};
    const std::vector<int32_t> p3 = {15, 30, 45, 60, 75, 90, 105, 120};

    // Phase 1 (c = 1): MTP active!
    const GenRunOut solo_before = submit_and_wait(*eng_mtp, make_greedy_req(p1, 12));
    const GenRunOut solo_ref    = submit_and_wait(*eng_off, make_greedy_req(p1, 12));
    NC_CHECK(solo_before.tokens == solo_ref.tokens, "c=1 solo greedy parity");
    NC_CHECK(solo_before.metrics.spec_steps > 0u, "c=1 solo must use MTP");

    // Phase 2 (c = 3 concurrent batch admitted simultaneously: all 3 decode together for 10 steps -> c > 1 bypasses MTP,
    // then p3 continues alone at c = 1 -> MTP resumes automatically!):
    {
        eng_mtp->stop();
        const uint64_t drafts_before_batch = eng_mtp->metrics_snapshot().spec_drafts_total;
        std::array<std::promise<GenRunOut>, 3> proms;
        std::array<std::future<GenRunOut>, 3>  futs = {
            proms[0].get_future(), proms[1].get_future(), proms[2].get_future()};
        const std::array<std::vector<int32_t>, 3> batch_prompts = {p1, p2, p3};
        const std::array<uint32_t, 3>             batch_lens    = {10u, 10u, 22u};

        std::array<GenRunOut, 3> acc_outs;
        for (size_t i = 0; i < 3; ++i) {
            GenerationRequest r = make_greedy_req(batch_prompts[i], batch_lens[i]);
            Status st = eng_mtp->submit(std::move(r), [&, i](const TokenStreamEvent& ev) {
                for (int32_t t : ev.token_ids) acc_outs[i].tokens.push_back(t);
                if (ev.finish_reason != FinishReason::None) {
                    acc_outs[i].reason  = ev.finish_reason;
                    acc_outs[i].metrics = ev.metrics;
                    proms[i].set_value(acc_outs[i]);
                }
            });
            NC_CHECK(st.ok(), st.message.c_str());
        }
        NC_CHECK(eng_mtp->start().ok(), "restart eng_mtp for concurrent c=3 batch");

        const GenRunOut b0 = futs[0].get();
        const GenRunOut b1 = futs[1].get();
        const GenRunOut b2 = futs[2].get();

        // Short requests b0 & b1 decoded entirely while active_decode_seqs >= 2, so they MUST have 0 spec verify steps!
        NC_CHECK(b0.metrics.spec_steps == 0u && b1.metrics.spec_steps == 0u,
                 "c > 1 concurrent batch must bypass MTP verification on multi-seq steps");
        // Longer request b2 continued alone after b0 & b1 finished (c dropped 3 -> 1), so MTP MUST resume automatically!
        NC_CHECK(b2.metrics.spec_steps > 0u,
                 "MTP must automatically resume once concurrent batch shrinks back to c == 1");
        NC_CHECK(eng_mtp->metrics_snapshot().spec_drafts_total > drafts_before_batch,
                 "spec_drafts_total must advance after resuming c == 1");

        // All 3 requests must still be 0-bit identical to spec=off!
        NC_CHECK(b0.tokens == submit_and_wait(*eng_off, make_greedy_req(p1, 10u)).tokens, "batch req 0 0-bit parity");
        NC_CHECK(b1.tokens == submit_and_wait(*eng_off, make_greedy_req(p2, 10u)).tokens, "batch req 1 0-bit parity");
        NC_CHECK(b2.tokens == submit_and_wait(*eng_off, make_greedy_req(p3, 22u)).tokens, "batch req 2 0-bit parity");
    }

    // (c.3) Live T > 0 sampled MTP: seeded determinism, spec verify execution, and strict zero-mass exclusion!
    {
        auto make_sampled_req = [&](float temp, int32_t top_k, uint64_t seed) {
            GenerationRequest r;
            r.prompt_tokens        = p2;
            r.sampling.max_tokens  = 18;
            r.sampling.temperature = temp;
            r.sampling.top_k       = top_k;
            r.sampling.top_p       = 0.90f;
            r.sampling.ignore_eos  = true;
            r.sampling.has_seed    = true;
            r.sampling.seed        = seed;
            return r;
        };

        const GenRunOut s1 = submit_and_wait(*eng_mtp, make_sampled_req(0.75f, 16, 0xABCD1234ULL));
        const GenRunOut s2 = submit_and_wait(*eng_mtp, make_sampled_req(0.75f, 16, 0xABCD1234ULL));
        NC_CHECK(s1.tokens.size() == 18u && s1.tokens == s2.tokens, "seeded T > 0 MTP must be 100% deterministic");

        // Zero-probability target support enforcement in live engine: restrict target strictly to {7, 13} via
        // logit_bias + top_k = 2 while T = 0.9, proving no outside draft token is ever admitted!
        GenerationRequest restricted = make_sampled_req(0.90f, 2, 0x7777ULL);
        restricted.sampling.top_p = 1.0f;
        restricted.sampling.logit_bias.push_back({7, 500.0f});
        restricted.sampling.logit_bias.push_back({13, 500.0f});
        const GenRunOut sr = submit_and_wait(*eng_mtp, std::move(restricted));
        NC_CHECK(sr.tokens.size() == 18u, "restricted sampled MTP len");
        for (int32_t tok : sr.tokens) {
            NC_CHECK(tok == 7 || tok == 13, "live T > 0 MTP admitted token outside top_k=2 target support!");
        }
    }

    eng_off->stop();
    eng_mtp->stop();
    std::printf("[PASS] Suite (a.2 + b.2 + c.3): Live NemoChonkEngine L1/L2 prefix cache + system pin + c>1 MTP guard + T>0 MTP\n");
}

} // namespace

int main() {
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempWorkDir work(repo_root / ".worktrees" / ("test-nc-wave5-" + std::to_string(::getpid())));
    suite_state_pool_snapshot_properties(work.path);
    suite_policy_and_spec_sampling_properties();
    suite_engine_prefix_cache_batch_guard_and_sampled_mtp(repo_root, work.path);
    std::printf("ALL test_nc_wave5 SUITES PASSED\n");
    return 0;
}

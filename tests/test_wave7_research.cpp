// tests/test_wave7_research.cpp — CPU verification & property suite for Armature Wave 7 primitives (`3c18616`):
//   1. `spec_verify_tree_sampled`: multi-branch comb tree statistical exactness (TVD < 0.01) + `u == 0.0` guard.
//   2. `plan_cost_aware_tree`: staircase latency curve global-optimum selection + empty-tree fallback.
//   3. `DualDrafterSelector`: online regime switches + `min_dwell` & `hysteresis` guards.
//   4. `ChunkedSlabPlanner` & `plan_memory_budget`: UMA `hot_mmap_floor_bytes` budget + zero physical fragmentation.
//   5. `WhtKvCodec`: extreme-scale saturation (0 NaN/Inf up to 1e30) + byte-identical parity with `kv_pool.cpp`.
//   6. `TurboQuantCodec`: 3.69 / 2.69 bpw inner-product unbiasedness (QJL residual) & finite-norm bounds.
//   7. `Exl3RefDecoder` (`armature/exl3.hpp`): `Mcg` / `Mul1` / `Mul24` codebooks, bit-packing, `exl3_decode_matrix_fp32`.

#include "cache/cache_internal.hpp"

#include "armature/exl3.hpp"
#include "armature/kv_quant.hpp"
#include "armature/page_ledger.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace armature::cache;
using namespace armature::format;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

uint16_t f32_to_f16_bits(float f) noexcept {
    return dynamo::cache::quant::fp32_to_fp16(f);
}

float f16_bits_to_f32(uint16_t h) noexcept {
    return dynamo::cache::quant::fp16_to_fp32(h);
}

// ---- 1. spec_verify_tree_sampled -------------------------------------------------------------------------------
void test_spec_verify_tree_sampled() {
    std::printf("[1/7] spec_verify_tree_sampled (comb tree exactness + u == 0.0 guard)...\n");

    // 1a. u == 0.0 zero-probability guard and malformed-input rejection.
    {
        const std::array<DraftTreeNode, 2> nodes = {{
            DraftTreeNode{0, -1, 1},  // #1 chain child (p == 0)
            DraftTreeNode{1, -1, 1},  // #2 tooth child (p == 0)
        }};
        SparseDist root;
        root.entries = {ProbEntry{2, 0.4}, ProbEntry{3, 0.6}};
        const std::array<SparseDist, 2> node_targets = {root, root};
        SampledTreeInput in{};
        in.nodes        = nodes;
        in.root_target  = &root;
        in.node_targets = node_targets;

        const std::array<double, 3> zeros = {0.0, 0.0, 0.0};
        SampledTreeResult res{};
        CHECK(spec_verify_tree_sampled(in, zeros, &res).ok());
        CHECK(res.accepted() == 0u);
        CHECK(res.bonus_token == 2);

        // Non-empty draft distribution that assigns 0 mass to its own token must be rejected.
        std::array<SparseDist, 2> bad_drafts = {SparseDist::deterministic(3), SparseDist{}};
        in.draft_dists = bad_drafts;
        SampledTreeResult untouched = res;
        const auto st = spec_verify_tree_sampled(in, zeros, &untouched);
        CHECK(!st.ok() && st.code == armature::ErrorCode::InvalidArgument);
        CHECK(untouched.bonus_token == res.bonus_token);
    }

    // 1b. Statistical exactness over a 2-level comb tree (chain [0, 1] + teeth [2, 3]) over 100,000 trials.
    {
        constexpr uint32_t V       = 5;
        constexpr uint32_t kTrials = 100000;
        const std::array<DraftTreeNode, 4> nodes = {{
            DraftTreeNode{0, -1, 1},  // idx 0: depth-1 chain
            DraftTreeNode{1, 0, 2},   // idx 1: depth-2 chain (child of idx 0)
            DraftTreeNode{2, -1, 1},  // idx 2: depth-1 tooth (sibling of idx 0)
            DraftTreeNode{3, 0, 2},   // idx 3: depth-2 tooth (sibling of idx 1)
        }};
        auto make_dist = [&](const std::array<double, V>& p) {
            SparseDist d;
            for (uint32_t v = 0; v < V; ++v) {
                if (p[v] > 0.0) d.entries.push_back(ProbEntry{static_cast<int32_t>(v), p[v]});
            }
            return d;
        };
        const std::array<double, V> p_root = {0.32, 0.14, 0.28, 0.16, 0.10};
        const std::array<std::array<double, V>, V> p_cond = {{
            {0.10, 0.35, 0.15, 0.25, 0.15},
            {0.25, 0.10, 0.30, 0.20, 0.15},
            {0.18, 0.22, 0.12, 0.28, 0.20},
            {0.30, 0.15, 0.20, 0.10, 0.25},
            {0.12, 0.28, 0.25, 0.15, 0.20},
        }};

        const SparseDist root = make_dist(p_root);
        std::array<SparseDist, V> cond_dists{};
        for (uint32_t v = 0; v < V; ++v) cond_dists[v] = make_dist(p_cond[v]);

        const std::array<SparseDist, 4> node_targets = {
            cond_dists[0], cond_dists[1], cond_dists[2], cond_dists[3],
        };
        SampledTreeInput in{};
        in.nodes        = nodes;
        in.root_target  = &root;
        in.node_targets = node_targets;
        in.draft_dists  = {};  // deterministic point-mass proposals

        uint64_t rng = 0x5EC7BEEF12345678ULL;
        std::array<uint64_t, V> cnt1{};
        std::array<std::array<uint64_t, V>, V> cnt_pair{};
        uint64_t tooth1_hits = 0, tooth2_hits = 0;

        for (uint32_t t = 0; t < kTrials; ++t) {
            SampledTreeResult res{};
            CHECK(spec_verify_tree_sampled(in, &rng, &res).ok());
            int32_t t1 = -1, t2 = -1;
            if (res.accepted() == 0u) {
                t1 = res.bonus_token;
                t2 = sample_dist(cond_dists[static_cast<uint32_t>(t1)], &rng);
            } else if (res.accepted() == 1u) {
                t1 = nodes[res.accepted_nodes[0]].token_id;
                t2 = res.bonus_token;
                if (res.accepted_nodes[0] == 2u) ++tooth1_hits;
            } else {
                CHECK(res.accepted() == 2u);
                t1 = nodes[res.accepted_nodes[0]].token_id;
                t2 = nodes[res.accepted_nodes[1]].token_id;
                if (res.accepted_nodes[1] == 3u) ++tooth2_hits;
            }
            CHECK(t1 >= 0 && static_cast<uint32_t>(t1) < V);
            CHECK(t2 >= 0 && static_cast<uint32_t>(t2) < V);
            cnt1[static_cast<uint32_t>(t1)] += 1;
            cnt_pair[static_cast<uint32_t>(t1)][static_cast<uint32_t>(t2)] += 1;
        }

        double tvd1 = 0.0, tvd_pair = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            tvd1 += std::fabs(double(cnt1[i]) / double(kTrials) - p_root[i]);
            for (uint32_t j = 0; j < V; ++j) {
                tvd_pair += std::fabs(double(cnt_pair[i][j]) / double(kTrials) - p_root[i] * p_cond[i][j]);
            }
        }
        tvd1 *= 0.5;
        tvd_pair *= 0.5;
        std::printf("  TVD(t1)=%.5f, TVD(t1,t2)=%.5f, tooth1=%llu, tooth2=%llu\n", tvd1, tvd_pair,
                    static_cast<unsigned long long>(tooth1_hits), static_cast<unsigned long long>(tooth2_hits));
        CHECK(tvd1 < 0.01 && tvd_pair < 0.01);
        CHECK(tooth1_hits > 10000u && tooth2_hits > 2000u);
    }
}

// ---- 2. plan_cost_aware_tree -----------------------------------------------------------------------------------
void test_plan_cost_aware_tree() {
    std::printf("[2/7] plan_cost_aware_tree (staircase latency curve + empty-tree fallback)...\n");

    // Staircase latency curve (16 rows):
    //   rows 1..4:   1.00 ms  (tile 1 -> peak 3.035 tok/ms at row 4)
    //   rows 5..12:  1.50 ms  (tile 2 -> drops to 2.39 tok/ms at row 5, then climbs to ~3.7 tok/ms by row 12!)
    //   rows 13..16: 6.00 ms  (tile 3 -> huge cliff)
    TreePlannerConfig cfg{};
    cfg.t_verify_ms = {
        1.00, 1.00, 1.00, 1.00,
        1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50,
        6.00, 6.00, 6.00, 6.00,
    };
    cfg.t_draft_ms = 0.05;
    cfg.max_nodes  = 15;
    cfg.max_depth  = 8;
    cfg.batch_size = 1;

    // Chain of 8 strong tokens (p = 0.85 each) + 7 depth-1..7 runner-ups (p = 0.14 each).
    std::vector<TreeCandidate> cands;
    for (int d = 0; d < 8; ++d) {
        cands.push_back(TreeCandidate{d == 0 ? -1 : d - 1, 100 + d, std::log(0.85), 0.0});
    }
    for (int d = 0; d < 7; ++d) {
        cands.push_back(TreeCandidate{d == 0 ? -1 : d - 1, 200 + d, std::log(0.14), 0.0});
    }

    TreePlan plan{};
    CHECK(plan_cost_aware_tree(cands, cfg, &plan).ok());
    // Must jump across the row-5 cliff to the optimal plateau at rows 5..12 (specifically 12 rows = 11 nodes).
    CHECK(plan.rows_per_seq() == 12u);
    CHECK(plan.nodes.size() == 11u);
    CHECK(plan.tokens_per_ms > 1.0);
    // Verify topological order and depth cap.
    for (size_t i = 0; i < plan.nodes.size(); ++i) {
        CHECK(plan.nodes[i].parent_idx < static_cast<int32_t>(i));
        CHECK(plan.nodes[i].depth >= 1u && plan.nodes[i].depth <= cfg.max_depth);
    }

    // Compare explicitly against row-4 throughput: row 12 must strictly beat row 4.
    TreePlannerConfig cfg_cap4 = cfg;
    cfg_cap4.max_nodes         = 3;  // 4 rows
    TreePlan plan4{};
    CHECK(plan_cost_aware_tree(cands, cfg_cap4, &plan4).ok());
    CHECK(plan.tokens_per_ms > plan4.tokens_per_ms);

    // When draft latency is prohibitively high, the empty tree (1 row, 0 draft cost) must win.
    TreePlannerConfig cfg_expensive = cfg;
    cfg_expensive.t_draft_ms        = 20.0;
    TreePlan empty_plan{};
    CHECK(plan_cost_aware_tree(cands, cfg_expensive, &empty_plan).ok());
    CHECK(empty_plan.nodes.empty() && empty_plan.rows_per_seq() == 1u);
    CHECK(std::fabs(empty_plan.expected_tokens - 1.0) < 1e-12);
    CHECK(std::fabs(empty_plan.step_ms - 1.0) < 1e-12);
    std::printf("  staircase winner: %u rows (%.3f tok/ms vs 4-row %.3f tok/ms), expensive-draft -> %u row\n",
                plan.rows_per_seq(), plan.tokens_per_ms, plan4.tokens_per_ms, empty_plan.rows_per_seq());
}

// ---- 3. DualDrafterSelector ------------------------------------------------------------------------------------
void test_dual_drafter_selector() {
    std::printf("[3/7] DualDrafterSelector (regime switches + min_dwell + hysteresis)...\n");

    DualDrafterConfig cfg{};
    cfg.drafters       = 2;
    cfg.ema_alpha      = 0.25;
    cfg.hysteresis     = 0.10;
    cfg.min_dwell      = 12;
    cfg.probe_interval = 20;
    cfg.probe_window   = 4;

    DualDrafterSelector sel(cfg);
    CHECK(sel.active() == 0u && sel.switches() == 0u);

    // Regime A: arm 0 = 4.0 tok/ms, arm 1 = 2.0 tok/ms -> arm 0 stays active.
    for (int step = 0; step < 40; ++step) {
        const uint32_t d = sel.select();
        sel.observe(d, d == 0u ? 4u : 2u, 1.0);
    }
    CHECK(sel.active() == 0u && sel.switches() == 0u);

    // Regime B (below hysteresis): arm 1 is only 5% faster than arm 0 (< 10% hysteresis) -> must NOT switch.
    for (int step = 0; step < 60; ++step) {
        const uint32_t d = sel.select();
        sel.observe(d, 4u, d == 0u ? 1.0 : 0.96);
    }
    CHECK(sel.active() == 0u && sel.switches() == 0u);

    // Regime C: arm 0 drops to 1.5 tok/ms, arm 1 rises to 5.0 tok/ms -> must switch to arm 1.
    bool switched = false;
    int  dwell_checked = 0;
    for (int step = 0; step < 80; ++step) {
        const uint32_t d = sel.select();
        if (switched && dwell_checked < static_cast<int>(cfg.min_dwell)) {
            // Immediately after switching, min_dwell must prevent probing arm 0.
            CHECK(!sel.probing() && d == 1u);
            ++dwell_checked;
        }
        sel.observe(d, d == 0u ? 3u : 5u, d == 0u ? 2.0 : 1.0);
        if (!switched && sel.active() == 1u) {
            switched = true;
            CHECK(sel.switches() == 1u);
        }
    }
    CHECK(switched && dwell_checked == static_cast<int>(cfg.min_dwell));
    CHECK(sel.active() == 1u && sel.switches() == 1u);

    // Regime D: arm 0 rebounds strongly to 8.0 tok/ms -> must switch back to arm 0.
    for (int step = 0; step < 80; ++step) {
        const uint32_t d = sel.select();
        sel.observe(d, d == 0u ? 8u : 4u, 1.0);
    }
    CHECK(sel.active() == 0u && sel.switches() == 2u);
    std::printf("  regime switches=%llu, rates=(%.2f, %.2f) tok/ms\n",
                static_cast<unsigned long long>(sel.switches()), sel.rate(0), sel.rate(1));
}

// ---- 4. ChunkedSlabPlanner & plan_memory_budget ----------------------------------------------------------------
void test_slab_and_memory_budget() {
    std::printf("[4/7] ChunkedSlabPlanner & plan_memory_budget (UMA hot_mmap_floor + zero fragmentation)...\n");

    // 4a. UMA memory budget with hot_mmap_floor_bytes.
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * kMiB;

    MemoryBudgetRequest req{};
    req.total_bytes          = 128ULL * kGiB;
    req.weight_bytes         = 50ULL * kGiB;
    req.reserve_bytes        = 8ULL * kGiB;
    req.hot_mmap_floor_bytes = 24ULL * kGiB;
    req.page_bytes           = 2ULL * kMiB;
    req.state_record_bytes   = 64ULL * kMiB;
    req.max_seqs             = 8;
    req.max_snapshot_records = 16;
    req.max_spec_seqs        = 4;
    req.spec_records_per_seq = 2;
    req.min_kv_pages         = 256;
    req.kv_granule_bytes     = 64ULL * kMiB;

    MemoryBudgetPlan plan{};
    CHECK(plan_memory_budget(req, &plan).ok());
    const uint64_t sum = req.weight_bytes + req.reserve_bytes + req.hot_mmap_floor_bytes + plan.committed_bytes +
                         plan.snapshot_bytes + plan.spec_bytes + plan.kv_bytes + plan.slack_bytes;
    CHECK(sum == req.total_bytes);
    CHECK(plan.kv_bytes % req.kv_granule_bytes == 0u);
    CHECK(plan.kv_pages >= req.min_kv_pages);
    CHECK(plan.kv_bytes >= static_cast<uint64_t>(plan.kv_pages) * req.page_bytes);
    CHECK(plan.spec_seqs == 4u);

    // Raising hot_mmap_floor_bytes past remaining capacity must fail with OutOfMemory leaving plan untouched.
    MemoryBudgetRequest tight = req;
    tight.hot_mmap_floor_bytes = 70ULL * kGiB;
    MemoryBudgetPlan untouched = plan;
    const auto oom = plan_memory_budget(tight, &untouched);
    CHECK(!oom.ok() && oom.code == armature::ErrorCode::OutOfMemory);
    CHECK(untouched.kv_pages == plan.kv_pages && untouched.kv_bytes == plan.kv_bytes);

    // 4b. ChunkedSlabPlanner zero-fragmentation churn.
    ChunkedSlabConfig scfg{};
    scfg.granule_bytes   = 64ULL * kMiB;
    scfg.alignment_bytes = 2ULL * kMiB;
    scfg.max_granules    = 16;

    ChunkedSlabPlanner planner(scfg);
    std::string why;
    CHECK(planner.check_invariants(&why));
    std::vector<SlabOp> ops;

    uint32_t rA = 0, rB = 0, rC = 0, scratch = 0;
    CHECK(planner.reserve(16ULL * scfg.granule_bytes, &rA).ok());
    CHECK(planner.reserve(16ULL * scfg.granule_bytes, &rB).ok());
    CHECK(planner.reserve(16ULL * scfg.granule_bytes, &rC).ok());

    // Interleaved growth -> scratch lease -> shrink -> full refill of a single region (zero fragmentation!).
    CHECK(planner.grow(rA, 6ULL * scfg.granule_bytes, &ops).ok());
    CHECK(planner.grow(rB, 5ULL * scfg.granule_bytes, &ops).ok());
    CHECK(planner.lease_scratch(5ULL * scfg.granule_bytes, &scratch, &ops).ok());
    CHECK(planner.available_granules() == 0u);
    CHECK(planner.stats().scratch_granules == 5u);
    CHECK(planner.check_invariants(&why));

    // Over-commit must fail atomically with OutOfMemory.
    const size_t ops_before = ops.size();
    const auto st_full = planner.grow(rC, scfg.granule_bytes, &ops);
    CHECK(!st_full.ok() && st_full.code == armature::ErrorCode::OutOfMemory);
    CHECK(ops.size() == ops_before && planner.mapped_bytes(rC) == 0u);

    // Release scratch & shrink rA/rB, then grow rC to take ALL freed non-contiguous granules.
    CHECK(planner.release(scratch, &ops).ok());
    CHECK(planner.shrink(rA, 2ULL * scfg.granule_bytes, &ops).ok());
    CHECK(planner.shrink(rB, 1ULL * scfg.granule_bytes, &ops).ok());
    CHECK(planner.available_granules() == 13u);
    CHECK(planner.grow(rC, 13ULL * scfg.granule_bytes, &ops).ok());
    CHECK(planner.available_granules() == 0u);
    CHECK(planner.mapped_bytes(rC) == 13ULL * scfg.granule_bytes);
    CHECK(planner.check_invariants(&why));

    // Release everything and trim free granules down to 2.
    CHECK(planner.release(rA, &ops).ok());
    CHECK(planner.release(rB, &ops).ok());
    CHECK(planner.release(rC, &ops).ok());
    planner.trim(2, &ops);
    CHECK(planner.stats().mapped_granules == 0u && planner.stats().free_granules == 2u);
    CHECK(planner.stats().allocated_granules == 2u);
    CHECK(planner.check_invariants(&why));
    std::printf("  UMA budget: %u KV pages (%llu MiB), slab ops=%zu, invariants OK\n", plan.kv_pages,
                static_cast<unsigned long long>(plan.kv_bytes / kMiB), ops.size());
}

// ---- 5. WhtKvCodec (byte-identical to dynamo kv_pool.cpp) ------------------------------------------------------
void test_wht_kv_codec_parity() {
    std::printf("[5/7] WhtKvCodec (byte-identical parity with dynamo kv_pool.cpp + extreme scales)...\n");

    std::mt19937_64 rng(0x7747C0DEULL);
    const WhtKvCodec k8v8(WhtKvFormat::K8V8);
    const WhtKvCodec k8v4(WhtKvFormat::K8V4);

    for (uint32_t trial = 0; trial < 150; ++trial) {
        const uint32_t dim = (trial % 3 == 0) ? 128u : ((trial % 3 == 1) ? 256u : 1024u);
        std::vector<float> key(dim), val(dim);
        const float mag = (trial == 0) ? 0.0f
                          : (trial == 1) ? 1e-40f
                          : (trial == 2) ? (7.0f * 65504.0f)
                          : (trial == 3) ? (127.0f * 65504.0f)
                          : (trial == 4) ? 1e30f
                                         : std::pow(10.0f, std::uniform_real_distribution<float>(-30.0f, 30.0f)(rng));
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (uint32_t i = 0; i < dim; ++i) {
            key[i] = (rng() % 6 == 0) ? 0.0f : (u(rng) * mag);
            val[i] = (rng() % 6 == 0) ? 0.0f : (u(rng) * mag);
        }

        for (int fmt = 0; fmt < 2; ++fmt) {
            const WhtKvCodec& codec = (fmt == 0) ? k8v8 : k8v4;
            const dynamo::KVDtype dt = (fmt == 0) ? dynamo::KVDtype::WHT_KQ8B16_VQ8B32 : dynamo::KVDtype::WHT_KQ8B16_VQ4B32;
            const size_t kb = codec.key_row_bytes(dim);
            const size_t vb = codec.value_row_bytes(dim);
            CHECK(kb == static_cast<size_t>(dynamo::cache::quant::kv_row_packed_bytes(dim, dt, true)));
            CHECK(vb == static_cast<size_t>(dynamo::cache::quant::kv_row_packed_bytes(dim, dt, false)));

            std::vector<uint8_t> ak(kb), av(vb), dk(kb), dv(vb);
            CHECK(codec.encode_key(key, ak).ok());
            CHECK(codec.encode_value(val, av).ok());
            dynamo::cache::quant::quantize_kv_row(key.data(), dim, dt, true, dk.data());
            dynamo::cache::quant::quantize_kv_row(val.data(), dim, dt, false, dv.data());
            CHECK(ak == dk);
            CHECK(av == dv);

            std::vector<float> a_krec(dim), a_vrec(dim), d_krec(dim), d_vrec(dim);
            CHECK(codec.decode_key(ak, a_krec).ok());
            CHECK(codec.decode_value(av, a_vrec).ok());
            dynamo::cache::quant::dequantize_kv_row(dk.data(), dim, dt, true, d_krec.data());
            dynamo::cache::quant::dequantize_kv_row(dv.data(), dim, dt, false, d_vrec.data());
            CHECK(a_krec == d_krec);
            CHECK(a_vrec == d_vrec);
            for (uint32_t i = 0; i < dim; ++i) {
                CHECK(std::isfinite(a_krec[i]) && std::isfinite(a_vrec[i]));
            }
        }
    }
}

// ---- 6. TurboQuantCodec ----------------------------------------------------------------------------------------
void test_turboquant_codec() {
    std::printf("[6/7] TurboQuantCodec (3.69 / 2.69 bpw unbiasedness & finite-norm bounds)...\n");

    // 6a. Exact byte footprints: 3.6875 bpw (K3Qjl1_V3) and 2.6875 bpw (K2Qjl1_V2).
    {
        const double bpw3 = double(TurboQuantCodec::key_block_bytes(TurboQuantMode::K3Qjl1_V3) +
                                   TurboQuantCodec::value_block_bytes(TurboQuantMode::K3Qjl1_V3)) *
                            8.0 / 256.0;
        const double bpw2 = double(TurboQuantCodec::key_block_bytes(TurboQuantMode::K2Qjl1_V2) +
                                   TurboQuantCodec::value_block_bytes(TurboQuantMode::K2Qjl1_V2)) *
                            8.0 / 256.0;
        CHECK(std::fabs(bpw3 - 3.6875) < 1e-12);
        CHECK(std::fabs(bpw2 - 2.6875) < 1e-12);
    }

    // 6b. Inner-product unbiasedness across randomized seeds for both modes.
    constexpr uint32_t D = 256;
    std::mt19937_64 rng(0x7B00A47ULL);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> q(D), k(D), v(D);
    double exact_dot = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        q[i] = gauss(rng);
        k[i] = 0.6f * q[i] + 0.8f * gauss(rng);  // non-zero true inner product so shrinkage bias is visible
        v[i] = gauss(rng);
        exact_dot += double(q[i]) * double(k[i]);
    }

    for (TurboQuantMode mode : {TurboQuantMode::K3Qjl1_V3, TurboQuantMode::K2Qjl1_V2}) {
        constexpr uint32_t kSeeds = 400;
        double sum_res = 0.0, sum_res2 = 0.0, sum_nores = 0.0;
        for (uint32_t s = 0; s < kSeeds; ++s) {
            TurboQuantConfig cfg{};
            cfg.mode            = mode;
            cfg.seed            = 0x100000000ULL + s * 0x9E3779B97F4A7C15ULL;
            cfg.residual_rounds = 3;
            TurboQuantCodec codec(cfg);
            TurboQuantCodec::Query pq;
            CHECK(codec.prepare_query(q, &pq).ok());
            std::vector<uint8_t> ek(codec.key_row_bytes(D));
            CHECK(codec.encode_key(k, ek).ok());
            double e_res = 0.0, e_nores = 0.0;
            CHECK(codec.dot(pq, ek, &e_res, true).ok());
            CHECK(codec.dot(pq, ek, &e_nores, false).ok());
            sum_res   += e_res;
            sum_res2  += e_res * e_res;
            sum_nores += e_nores;
        }
        const double mean_res   = sum_res / double(kSeeds);
        const double mean_nores = sum_nores / double(kSeeds);
        const double var        = std::max(0.0, sum_res2 / double(kSeeds) - mean_res * mean_res);
        const double se         = std::sqrt(var / double(kSeeds));
        const double bias_res   = std::fabs(mean_res - exact_dot);
        const double bias_nores = std::fabs(mean_nores - exact_dot);
        std::printf("  %s: exact=%.3f, qjl_mean=%.3f (bias=%.3f, SE=%.3f), nores_mean=%.3f (bias=%.3f)\n",
                    mode == TurboQuantMode::K3Qjl1_V3 ? "K3Qjl1_V3 (3.69 bpw)" : "K2Qjl1_V2 (2.69 bpw)",
                    exact_dot, mean_res, bias_res, se, mean_nores, bias_nores);
        CHECK(bias_res < 4.0 * std::max(se, 1e-3) + 0.02 * std::fabs(exact_dot));
        CHECK(bias_res < bias_nores);

        // 6c. Finite-norm bounds on extreme finite inputs (zeros, subnormals, 1e30).
        TurboQuantConfig cfg{};
        cfg.mode = mode;
        TurboQuantCodec codec(cfg);
        TurboQuantCodec::Query pq;
        CHECK(codec.prepare_query(q, &pq).ok());
        for (float scale : {0.0f, 1e-38f, 1.0f, 1e30f}) {
            std::vector<float> ext_k(D), ext_v(D), rec_k(D), rec_v(D), attn_out(D);
            for (uint32_t i = 0; i < D; ++i) {
                ext_k[i] = ((i & 3u) == 0u) ? 0.0f : (scale * ((i & 1u) ? 1.0f : -1.0f));
                ext_v[i] = ((i & 3u) == 1u) ? 0.0f : (scale * ((i & 2u) ? 0.5f : -0.5f));
            }
            std::vector<uint8_t> ek(codec.key_row_bytes(D)), ev(codec.value_row_bytes(D));
            CHECK(codec.encode_key(ext_k, ek).ok());
            CHECK(codec.encode_value(ext_v, ev).ok());
            CHECK(codec.decode_key(ek, rec_k).ok());
            CHECK(codec.decode_value(ev, rec_v).ok());
            double dval = 0.0;
            CHECK(codec.dot(pq, ek, &dval, true).ok());
            CHECK(std::isfinite(dval));
            CHECK(codec.attend(pq, ek, ev, 1, 1.0 / std::sqrt(double(D)), attn_out).ok());
            for (uint32_t i = 0; i < D; ++i) {
                CHECK(std::isfinite(rec_k[i]) && std::isfinite(rec_v[i]) && std::isfinite(attn_out[i]));
            }
        }
    }
}

// ---- 7. Exl3RefDecoder (`armature/exl3.hpp`) -------------------------------------------------------------------
void test_exl3_ref_decoder() {
    std::printf("[7/7] Exl3RefDecoder (Mcg / Mul1 / Mul24 + bit-pack + exl3_decode_matrix_fp32)...\n");

    // 7a. Codebook multiplier mapping + Mul24 integer relation across all 65,536 states.
    CHECK(exl3_codebook_from_multiplier(kExl3McgMultiplier) == Exl3Codebook::Mcg);
    CHECK(exl3_codebook_from_multiplier(kExl3Mul1Multiplier) == Exl3Codebook::Mul1);
    CHECK(exl3_codebook_from_multiplier(kExl3Mul24Multiplier) == Exl3Codebook::Mul24);
    CHECK(exl3_codebook_from_multiplier(0xDEADBEEFu) == Exl3Codebook::Unknown);

    for (uint32_t s = 0; s < 65536u; ++s) {
        const uint16_t st = static_cast<uint16_t>(s);
        const float w_mcg   = exl3_mcg_decode_codeword(st, Exl3Codebook::Mcg);
        const float w_mul1  = exl3_mcg_decode_codeword(st, Exl3Codebook::Mul1);
        const float w_mul24 = exl3_mcg_decode_codeword(st, Exl3Codebook::Mul24);
        CHECK(std::isfinite(w_mcg) && std::isfinite(w_mul1) && std::isfinite(w_mul24));
        // Mcg & Mul1 decode directly to exact FP16 values.
        CHECK(f16_bits_to_f32(exl3_decode_codeword_f16(st, Exl3Codebook::Mcg)) == w_mcg);
        CHECK(f16_bits_to_f32(exl3_decode_codeword_f16(st, Exl3Codebook::Mul1)) == w_mul1);
        const int32_t q = exl3_mul24_q(st);
        CHECK(q >= -128 && q <= 127);
        CHECK(w_mul24 == static_cast<float>(q) * kExl3Mul24Alpha);
    }

    // 7b. Hadamard involution & non-pow2 rejection.
    {
        std::vector<double> bad(12, 1.0);
        CHECK(!exl3_hadamard_inplace(bad));
        std::vector<double> x(128), orig(128);
        for (size_t i = 0; i < 128; ++i) x[i] = orig[i] = std::sin(double(i) * 0.37);
        CHECK(exl3_hadamard_inplace(x));
        CHECK(exl3_hadamard_inplace(x));
        for (size_t i = 0; i < 128; ++i) CHECK(std::fabs(x[i] - orig[i]) < 1e-12);
    }

    // 7c. Tile bit-packing / state-unpacking sanity across integer and half-bit rates.
    std::mt19937_64 rng(0xE1300001ULL);
    for (float bits : {2.0f, 2.5f, 3.0f, 3.5f, 4.0f}) {
        CHECK(exl3_bits_supported(bits));
        const uint32_t words = exl3_tile_int16s(bits);
        CHECK(words == static_cast<uint32_t>(16.0f * bits));
        std::array<uint8_t, 256> chunks{};
        for (uint32_t p = 0; p < 256u; ++p) chunks[p] = static_cast<uint8_t>(rng() & 0xFFu);
        std::vector<int16_t> tile(words, 0);
        CHECK(exl3_pack_chunks(chunks, bits, tile).ok());
        std::array<uint16_t, 256> states{};
        CHECK(exl3_unpack_states(tile, bits, states).ok());
        // Verify each state ends with the low width(p) bits of chunks[p].
        for (uint32_t p = 0; p < 256u; ++p) {
            const uint32_t e_cur  = exl3_stream_end(p, bits);
            const uint32_t e_prev = p == 0u ? 0u : exl3_stream_end(p - 1u, bits);
            const uint32_t w      = e_cur - e_prev;
            const uint32_t mask   = (1u << w) - 1u;
            CHECK((states[p] & mask) == (chunks[p] & mask));
        }
    }

    // 7d. Full matrix reconstruction `exl3_decode_matrix_fp32` for Mcg, Mul1, Mul24 vs manual Hadamard reference.
    constexpr uint64_t K = 128, N = 128;
    constexpr float kBits = 3.0f;
    const uint32_t tile_words = exl3_tile_int16s(kBits);
    const std::array<int64_t, 3> shape = {static_cast<int64_t>(K / 16), static_cast<int64_t>(N / 16),
                                          static_cast<int64_t>(tile_words)};

    std::vector<int16_t> trellis((K / 16) * (N / 16) * tile_words);
    for (auto& w : trellis) w = static_cast<int16_t>(rng() & 0xFFFFu);
    std::vector<uint16_t> suh(K), svh(N);
    std::uniform_real_distribution<float> sc_dist(-1.5f, 1.5f);
    for (uint64_t i = 0; i < K; ++i) suh[i] = f32_to_f16_bits(sc_dist(rng));
    for (uint64_t j = 0; j < N; ++j) svh[j] = f32_to_f16_bits(sc_dist(rng));

    for (Exl3Codebook cb : {Exl3Codebook::Mcg, Exl3Codebook::Mul1, Exl3Codebook::Mul24}) {
        Exl3MatrixView view{};
        view.meta.in_features    = K;
        view.meta.out_features   = N;
        view.meta.bits           = kBits;
        view.meta.codebook       = cb;
        view.meta.trellis_shape  = shape;
        view.meta.suh_count      = K;
        view.meta.svh_count      = N;
        view.meta.hadamard_block = 128;
        view.trellis             = trellis;
        view.suh                 = suh;
        view.svh                 = svh;
        CHECK(exl3_validate_tensor_meta(view.meta).ok());

        std::vector<float> got(K * N, 0.0f);
        CHECK(exl3_decode_matrix_fp32(view, got).ok());

        // Manual reference: unpack all 16x16 tiles into W_q [K, N], then H_128 columns, H_128 rows, diag(suh/svh).
        std::vector<double> ref(K * N, 0.0);
        for (uint64_t tk = 0; tk < K / 16; ++tk) {
            for (uint64_t tn = 0; tn < N / 16; ++tn) {
                const size_t off = (tk * (N / 16) + tn) * tile_words;
                std::array<float, 256> tile_f32{};
                CHECK(exl3_unpack_tile16x16(std::span<const int16_t>(trellis.data() + off, tile_words),
                                            kBits, cb, tile_f32).ok());
                for (uint64_t r = 0; r < 16; ++r) {
                    for (uint64_t c = 0; c < 16; ++c) {
                        ref[(tk * 16 + r) * N + (tn * 16 + c)] = static_cast<double>(tile_f32[r * 16 + c]);
                    }
                }
            }
        }
        // Right multiply by H_128 (each row).
        for (uint64_t r = 0; r < K; ++r) {
            CHECK(exl3_hadamard_inplace(std::span<double>(ref.data() + r * N, N)));
        }
        // Left multiply by H_128 (each col).
        std::vector<double> col(K);
        for (uint64_t c = 0; c < N; ++c) {
            for (uint64_t r = 0; r < K; ++r) col[r] = ref[r * N + c];
            CHECK(exl3_hadamard_inplace(col));
            for (uint64_t r = 0; r < K; ++r) ref[r * N + c] = col[r];
        }
        double max_abs = 0.0;
        for (uint64_t r = 0; r < K; ++r) {
            const double sr = static_cast<double>(f16_bits_to_f32(suh[r]));
            for (uint64_t c = 0; c < N; ++c) {
                const double sc  = static_cast<double>(f16_bits_to_f32(svh[c]));
                const float  exp = static_cast<float>(sr * ref[r * N + c] * sc);
                max_abs = std::max(max_abs, std::fabs(double(got[r * N + c]) - double(exp)));
            }
        }
        CHECK(max_abs < 1e-5);

        // Cropped decode matches top-left submatrix.
        constexpr uint64_t cR = 100, cC = 96;
        std::vector<float> cropped(cR * cC, 0.0f);
        CHECK(exl3_decode_matrix_fp32(view, cropped, cR, cC).ok());
        for (uint64_t r = 0; r < cR; ++r) {
            for (uint64_t c = 0; c < cC; ++c) {
                CHECK(cropped[r * cC + c] == got[r * N + c]);
            }
        }

        // Non-finite suh/svh must be rejected.
        std::vector<uint16_t> bad_suh = suh;
        bad_suh[7] = 0x7C00u;  // +Inf FP16
        Exl3MatrixView bad_view = view;
        bad_view.suh = bad_suh;
        CHECK(!exl3_decode_matrix_fp32(bad_view, got).ok());
    }
}

} // namespace

int main() {
    test_spec_verify_tree_sampled();
    test_plan_cost_aware_tree();
    test_dual_drafter_selector();
    test_slab_and_memory_budget();
    test_wht_kv_codec_parity();
    test_turboquant_codec();
    test_exl3_ref_decoder();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_wave7_research: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL test_wave7_research CHECKS PASSED\n");
    return 0;
}

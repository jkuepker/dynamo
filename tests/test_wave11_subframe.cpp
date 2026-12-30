// tests/test_wave11_subframe.cpp — CPU unit & deterministic property tests for Wave 11 `armature @ c74fad5` adoption:
//   1. Unified request seed resolution (`armature::resolve_request_seed` + `resolve_engine_request_seed`):
//      10,000 unseeded IDs never collapse; explicit `has_seed=true` (including `seed == 0`) preserved verbatim.
//   2. Zero-allocation hot-path `TargetDistScratch` (`build_target_dist_into` via `HostSpecSampler`):
//      0 heap allocations (`operator new` counter) + capacity stability + bit-exact parity with `build_target_dist`.
//   3. Keyed Gumbel-Max compare-only guardrail (`DYNAMO_SPEC_GUMBEL_KEYED=1`, default OFF):
//      strictly never invokes `spec_reject_step`; exact `spec=off` vs `spec=on` parity at `T > 0` across
//      seeds, positions, chain lengths K=1..7, and multi-branch trees (`spec_verify_tree_keyed`).
//   4. `armature/kl_eval.hpp` smoke & fail-closed validation (`eval_topk_kl`, `eval_topk_kl_row`,
//      `eval_prompt_logprobs_kl`).

#include "cache/spec_host_sampling.hpp"

#include "armature/kl_eval.hpp"
#include "armature/spec_sampling.hpp"
#include "armature/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// Global allocation counter for zero-allocation hot-path verification.
thread_local bool     g_track_allocs = false;
thread_local uint64_t g_alloc_count  = 0;

int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

} // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    const std::size_t align = std::max(static_cast<std::size_t>(al), sizeof(void*));
    if (sz == 0) sz = align;
    void* p = nullptr;
    if (posix_memalign(&p, align, sz) != 0 || !p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

void operator delete(void* p, std::align_val_t) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}

namespace {

using namespace armature::cache;
using dynamo::SamplingParams;
using dynamo::cache::HostSpecSampler;
using dynamo::cache::HostSpecSamplingMode;
using dynamo::cache::HostVerifyStepResult;
using dynamo::cache::resolve_engine_request_seed;
using dynamo::cache::spec_gumbel_keyed_enabled;

// Deterministic synthetic logits generator from `(state_hash, vocab)` for reproducible tests.
void fill_synthetic_logits(uint64_t state_hash, std::vector<float>& out, float scale = 2.5f) {
    for (size_t i = 0; i < out.size(); ++i) {
        const uint64_t h = armature::splitmix64_mix(state_hash ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        const double   u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
        out[i]           = static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
    }
    // Give a few tokens higher affinity so distributions have realistic peaked structure.
    const size_t hot0 = static_cast<size_t>(armature::splitmix64_mix(state_hash + 1u) % out.size());
    const size_t hot1 = static_cast<size_t>(armature::splitmix64_mix(state_hash + 2u) % out.size());
    const size_t hot2 = static_cast<size_t>(armature::splitmix64_mix(state_hash + 3u) % out.size());
    out[hot0] += 3.2f;
    out[hot1] += 2.4f;
    out[hot2] += 1.8f;
}

uint64_t advance_context_hash(uint64_t ctx_hash, int32_t tok) noexcept {
    return armature::splitmix64_mix(ctx_hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0xD1B54A32D192ED03ULL));
}

bool dists_bit_identical(const SparseDist& a, const SparseDist& b) noexcept {
    if (a.entries.size() != b.entries.size()) return false;
    for (size_t i = 0; i < a.entries.size(); ++i) {
        if (a.entries[i].id != b.entries[i].id) return false;
        if (a.entries[i].prob != b.entries[i].prob) return false;
    }
    return true;
}

// ---- 1. Unified Request Seed Resolution ------------------------------------------------------------------------
void test_unified_seed_resolution() {
    std::printf("[1/4] Unified request seed resolution (10,000 unseeded IDs + explicit has_seed incl. 0)...\n");

    // 1a. Explicit has_seed == true MUST return sp.seed verbatim (including seed == 0).
    const std::array<uint64_t, 5> explicit_seeds = {0ULL, 1ULL, 42ULL, 0xCAFEBABE12345678ULL, UINT64_MAX};
    const std::array<uint64_t, 4> req_ids        = {0ULL, 1ULL, 777ULL, 999999ULL};
    for (uint64_t s : explicit_seeds) {
        SamplingParams sp{};
        sp.has_seed = true;
        sp.seed     = s;
        for (uint64_t rid : req_ids) {
            CHECK(armature::resolve_request_seed(sp, rid) == s);
            CHECK(resolve_engine_request_seed(sp, rid) == s);
        }
    }

    // 1b. 10,000 distinct unseeded request IDs MUST never collapse.
    {
        SamplingParams unseeded{};
        unseeded.has_seed = false;
        unseeded.seed     = 0ULL;
        std::unordered_set<uint64_t> seen;
        seen.reserve(10000);
        for (uint64_t rid = 1; rid <= 10000; ++rid) {
            const uint64_t resolved = resolve_engine_request_seed(unseeded, rid);
            CHECK(seen.insert(resolved).second);
            // Deterministic within process for same (sp, rid):
            CHECK(resolve_engine_request_seed(unseeded, rid) == resolved);
            CHECK(armature::resolve_request_seed(unseeded, rid) == resolved);
        }
        CHECK(seen.size() == 10000u);
    }

    // 1c. 10,000 unseeded internal calls with request_id == 0 MUST draw distinct monotonic fallback IDs.
    {
        SamplingParams unseeded{};
        unseeded.has_seed = false;
        std::unordered_set<uint64_t> seen;
        seen.reserve(10000);
        for (uint32_t i = 0; i < 10000u; ++i) {
            const uint64_t resolved = resolve_engine_request_seed(unseeded, 0ULL);
            CHECK(seen.insert(resolved).second);
        }
        CHECK(seen.size() == 10000u);
    }

    // 1d. Process entropy is non-zero and stable within a process; explicit 3-arg overload is pure.
    {
        const uint64_t e0 = armature::process_seed_entropy();
        const uint64_t e1 = armature::process_seed_entropy();
        CHECK(e0 != 0ULL);
        CHECK(e0 == e1);

        SamplingParams unseeded{};
        const uint64_t a = armature::resolve_request_seed(unseeded, 123ULL, 0x1111ULL);
        const uint64_t b = armature::resolve_request_seed(unseeded, 123ULL, 0x2222ULL);
        CHECK(a != b);
    }
}

// ---- 2. Zero-Allocation Hot-Path TargetDistScratch -------------------------------------------------------------
void test_zero_alloc_target_dist_scratch() {
    std::printf("[2/4] Zero-allocation hot-path TargetDistScratch (`build_target_dist_into`)...\n");

    constexpr size_t kVocab = 2048;
    std::vector<float> logits(kVocab, 0.0f);
    std::vector<float> draft_logits(kVocab, 0.0f);

    HostSpecSampler rej_sampler(HostSpecSamplingMode::Rejection);
    HostSpecSampler keyed_sampler(HostSpecSamplingMode::KeyedGumbel);
    rej_sampler.reserve(kVocab);
    keyed_sampler.reserve(kVocab);

    SparseDist draft_dist;
    draft_dist.entries.reserve(kVocab);

    // Pre-build SamplingParams variants outside the zero-alloc region so std::vector in logit_bias doesn't alloc.
    std::vector<SamplingParams> configs;
    {
        SamplingParams sp0{};
        sp0.temperature = 0.0f;
        configs.push_back(sp0);

        SamplingParams sp1{};
        sp1.temperature = 0.7f;
        sp1.top_p       = 0.9f;
        sp1.top_k       = 40;
        configs.push_back(sp1);

        SamplingParams sp2{};
        sp2.temperature = 1.1f;
        sp2.top_p       = 0.95f;
        sp2.min_p       = 0.05f;
        configs.push_back(sp2);

        SamplingParams sp3{};
        sp3.temperature = 0.8f;
        sp3.top_p       = 0.0f; // zero_top_p_keeps_one path
        sp3.logit_bias  = {{3, 1.5f}, {17, -2.0f}};
        configs.push_back(sp3);

        SamplingParams sp4{};
        sp4.temperature = 1.0f;
        sp4.top_p       = 1.0f;
        sp4.top_k       = 0;
        sp4.min_p       = 0.0f;
        configs.push_back(sp4);
    }

    // 2a. Bit-exact parity between `HostSpecSampler::build_dist_into` and allocating `build_target_dist`.
    for (size_t ci = 0; ci < configs.size(); ++ci) {
        fill_synthetic_logits(0x1000ULL + ci, logits);
        logits[5] = std::numeric_limits<float>::quiet_NaN();
        for (bool ztp : {true, false}) {
            const SparseDist ref = build_target_dist(std::span<const float>(logits), configs[ci], ztp);
            rej_sampler.build_dist_into(logits.data(), kVocab, configs[ci], draft_dist, ztp);
            CHECK(dists_bit_identical(ref, draft_dist));
        }
    }

    // 2b. Zero heap allocations & capacity stability over 200 hot-path steps across all configs.
    const size_t cap_indices_before = rej_sampler.scratch().indices.capacity();
    const size_t cap_probs_before   = rej_sampler.scratch().probs.capacity();
    const size_t cap_work_before    = rej_sampler.work_dist().entries.capacity();
    const size_t cap_draft_before   = draft_dist.entries.capacity();

    uint64_t rng = 0x5EED1234ULL;
    g_alloc_count  = 0;
    g_track_allocs = true;
    for (uint32_t step = 0; step < 200u; ++step) {
        const SamplingParams& sp = configs[step % configs.size()];
        fill_synthetic_logits(0xA000ULL + step, logits);
        fill_synthetic_logits(0xB000ULL + step, draft_logits);

        const int32_t s_tok = rej_sampler.sample_single(logits.data(), kVocab, sp, 77ULL, step, &rng, true);
        CHECK(s_tok >= 0 && static_cast<size_t>(s_tok) < kVocab);

        const int32_t d_tok = rej_sampler.sample_draft(draft_logits.data(), kVocab, sp, 77ULL, step, &rng, true, draft_dist);
        CHECK(d_tok >= 0 && static_cast<size_t>(d_tok) < kVocab);

        const SparseDist& p = rej_sampler.build_work_dist(logits.data(), kVocab, sp, true);
        const HostVerifyStepResult vr = rej_sampler.verify_draft_row(p, draft_dist, d_tok, 77ULL, step, &rng);
        CHECK(vr.token >= 0 && static_cast<size_t>(vr.token) < kVocab);
        const int32_t b_tok = rej_sampler.sample_bonus_row(p, 77ULL, step + 1u, &rng);
        CHECK(b_tok >= 0 && static_cast<size_t>(b_tok) < kVocab);

        // Also check KeyedGumbel hot path allocates 0 bytes.
        const int32_t kd_tok = keyed_sampler.sample_draft(draft_logits.data(), kVocab, sp, 77ULL, step, &rng, true, draft_dist);
        CHECK(kd_tok >= 0 && static_cast<size_t>(kd_tok) < kVocab);
        const SparseDist& kp = keyed_sampler.build_work_dist(logits.data(), kVocab, sp, true);
        const HostVerifyStepResult kvr = keyed_sampler.verify_draft_row(kp, draft_dist, kd_tok, 77ULL, step, &rng);
        CHECK(kvr.token >= 0 && static_cast<size_t>(kvr.token) < kVocab);
    }
    g_track_allocs = false;

    CHECK(g_alloc_count == 0u);
    CHECK(rej_sampler.scratch().indices.capacity() == cap_indices_before);
    CHECK(rej_sampler.scratch().probs.capacity() == cap_probs_before);
    CHECK(rej_sampler.work_dist().entries.capacity() == cap_work_before);
    CHECK(draft_dist.entries.capacity() == cap_draft_before);
}

// ---- 3. Keyed Gumbel-Max Compare-Only Guardrail & spec=off == spec=on Parity at T > 0 -------------------------
void test_keyed_gumbel_compare_only_and_parity() {
    std::printf("[3/4] Keyed Gumbel-Max compare-only guardrail + exact T > 0 spec=off == spec=on parity...\n");

    // 3a. Env gate defaults to OFF when DYNAMO_SPEC_GUMBEL_KEYED is unset or "0", and latches ON when non-zero.
    const char* env_val = std::getenv("DYNAMO_SPEC_GUMBEL_KEYED");
    if (env_val == nullptr || env_val[0] == '\0' || std::string(env_val) == "0") {
        CHECK(!spec_gumbel_keyed_enabled());
        HostSpecSampler default_sampler;
        CHECK(default_sampler.mode() == HostSpecSamplingMode::Rejection);
        CHECK(!default_sampler.is_keyed_gumbel());
    } else {
        CHECK(spec_gumbel_keyed_enabled());
        HostSpecSampler default_sampler;
        CHECK(default_sampler.mode() == HostSpecSamplingMode::KeyedGumbel);
        CHECK(default_sampler.is_keyed_gumbel());
    }

    constexpr size_t   kVocab   = 64;
    constexpr uint32_t kGenLen  = 48;
    SamplingParams     sp{};
    sp.temperature = 0.85f;
    sp.top_p       = 0.92f;
    sp.top_k       = 20;
    sp.min_p       = 0.02f;

    SamplingParams draft_sp = sp;
    draft_sp.temperature    = sp.temperature * 0.85f; // sharpened drafter (like NemoChonk SampledWindow)

    const std::array<uint64_t, 3> seeds = {0ULL, 42ULL, 0xDEADBEEFCAFEULL};
    const std::array<uint64_t, 3> pos0s = {0ULL, 17ULL, 2048ULL};
    const std::array<uint32_t, 4> ks    = {1u, 3u, 5u, 7u};

    auto target_logits_for = [&](uint64_t ctx_hash, std::vector<float>& out) {
        fill_synthetic_logits(ctx_hash, out, 2.2f);
    };
    auto draft_logits_for = [&](uint64_t ctx_hash, std::vector<float>& out) {
        fill_synthetic_logits(ctx_hash, out, 2.2f);
        // Perturb drafter slightly so it has realistic mix of accepts and rejects.
        for (size_t i = 0; i < out.size(); ++i) {
            const uint64_t h = armature::splitmix64_mix(ctx_hash ^ 0x55AAULL ^ (static_cast<uint64_t>(i) * 131ULL));
            const float    d = static_cast<float>((static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 1.4);
            out[i] += d;
        }
    };

    HostSpecSampler keyed(HostSpecSamplingMode::KeyedGumbel);
    keyed.reserve(kVocab);
    std::vector<float> t_logits(kVocab, 0.0f);
    std::vector<float> d_logits(kVocab, 0.0f);
    std::array<SparseDist, 8> draft_dists{};
    for (auto& d : draft_dists) d.entries.reserve(kVocab);

    uint64_t total_accepted = 0;
    uint64_t total_rejected = 0;

    for (uint64_t seed : seeds) {
        for (uint64_t pos0 : pos0s) {
            const uint64_t prompt_hash = armature::splitmix64_mix(seed ^ (pos0 * 31ULL) ^ 0x123456ULL);

            // Reference: spec=off (single-row decode at pos0 + t).
            std::vector<int32_t> seq_off;
            seq_off.reserve(kGenLen);
            uint64_t h_off = prompt_hash;
            uint64_t unused_rng = 0xBEEFULL;
            for (uint32_t t = 0; t < kGenLen; ++t) {
                target_logits_for(h_off, t_logits);
                const int32_t tok = keyed.sample_single(t_logits.data(), kVocab, sp, seed, pos0 + t, &unused_rng, true);
                seq_off.push_back(tok);
                h_off = advance_context_hash(h_off, tok);
            }

            for (uint32_t K : ks) {
                // Path A: Row-by-row coupled draft + verify_draft_row + sample_bonus_row (mirrors nc_graph.cpp).
                std::vector<int32_t> seq_row;
                seq_row.reserve(kGenLen + K + 1u);
                uint64_t h_cur = prompt_hash;
                uint64_t pos   = pos0;
                keyed.reset_counters();

                while (seq_row.size() < kGenLen) {
                    // Propose K coupled drafts along speculative context.
                    std::array<int32_t, 8> drafts{};
                    uint64_t h_draft = h_cur;
                    for (uint32_t j = 0; j < K; ++j) {
                        draft_logits_for(h_draft, d_logits);
                        drafts[j] = keyed.sample_draft(d_logits.data(), kVocab, draft_sp, seed, pos + j, &unused_rng,
                                                       true, draft_dists[j]);
                        h_draft = advance_context_hash(h_draft, drafts[j]);
                    }

                    // Verify K drafts + optional bonus strictly compare-only (ZERO spec_reject_step calls!).
                    uint64_t h_ver    = h_cur;
                    uint32_t accepted = 0;
                    for (uint32_t j = 0; j < K; ++j) {
                        target_logits_for(h_ver, t_logits);
                        const SparseDist& p = keyed.build_work_dist(t_logits.data(), kVocab, sp, true);
                        const HostVerifyStepResult step =
                            keyed.verify_draft_row(p, draft_dists[j], drafts[j], seed, pos + j, &unused_rng);
                        seq_row.push_back(step.token);
                        h_ver = advance_context_hash(h_ver, step.token);
                        if (step.accepted) {
                            ++accepted;
                            ++total_accepted;
                        } else {
                            ++total_rejected;
                            break;
                        }
                    }
                    if (accepted == K) {
                        target_logits_for(h_ver, t_logits);
                        const SparseDist& p_bonus = keyed.build_work_dist(t_logits.data(), kVocab, sp, true);
                        const int32_t     bonus   = keyed.sample_bonus_row(p_bonus, seed, pos + K, &unused_rng);
                        seq_row.push_back(bonus);
                        h_ver = advance_context_hash(h_ver, bonus);
                    }
                    pos += accepted + 1u;
                    h_cur = h_ver;
                }
                seq_row.resize(kGenLen);
                CHECK(seq_row == seq_off);
                CHECK(keyed.reject_step_calls() == 0u);
                CHECK(keyed.keyed_verify_calls() > 0u);

                // Path B: Full-chain `HostSpecSampler::verify_chain` (delegates directly to `spec_verify_chain_keyed`).
                std::vector<int32_t> seq_chain;
                seq_chain.reserve(kGenLen + K + 1u);
                h_cur = prompt_hash;
                pos   = pos0;
                keyed.reset_counters();
                while (seq_chain.size() < kGenLen) {
                    std::vector<int32_t>    drafts(K, 0);
                    std::vector<SparseDist> t_dists(K + 1u);
                    std::vector<SparseDist> d_dists(K);
                    uint64_t h_d = h_cur;
                    for (uint32_t j = 0; j < K; ++j) {
                        draft_logits_for(h_d, d_logits);
                        drafts[j] = keyed.sample_draft(d_logits.data(), kVocab, draft_sp, seed, pos + j, &unused_rng,
                                                       true, d_dists[j]);
                        target_logits_for(h_d, t_logits);
                        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[j], true);
                        h_d = advance_context_hash(h_d, drafts[j]);
                    }
                    target_logits_for(h_d, t_logits);
                    keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[K], true);

                    const KeyedVerifyResult res = keyed.verify_chain(drafts, t_dists, d_dists, seed, pos, &unused_rng);
                    CHECK(res.committed == res.emitted.size());
                    CHECK(res.committed == res.accepted + 1u);
                    for (int32_t tok : res.emitted) {
                        seq_chain.push_back(tok);
                        h_cur = advance_context_hash(h_cur, tok);
                    }
                    pos += res.committed;
                }
                seq_chain.resize(kGenLen);
                CHECK(seq_chain == seq_off);
                CHECK(keyed.reject_step_calls() == 0u);
                CHECK(keyed.keyed_verify_calls() > 0u);
            }
        }
    }
    // Verify the synthetic drafter genuinely exercised both accepts AND rejects.
    CHECK(total_accepted > 0u);
    CHECK(total_rejected > 0u);

    // 3b. Tree verification under keyed Gumbel-Max (`spec_verify_tree_keyed`) also matches `spec=off`.
    {
        const uint64_t seed        = 1337ULL;
        const uint64_t pos0        = 100ULL;
        const uint64_t prompt_hash = 0x9999ULL;

        std::vector<int32_t> seq_off;
        uint64_t h_off = prompt_hash;
        uint64_t unused_rng = 0;
        for (uint32_t t = 0; t < 4u; ++t) {
            target_logits_for(h_off, t_logits);
            const int32_t tok = keyed.sample_single(t_logits.data(), kVocab, sp, seed, pos0 + t, &unused_rng, true);
            seq_off.push_back(tok);
            h_off = advance_context_hash(h_off, tok);
        }

        // Build a 2-branch tree: root -> {alt_wrong, seq_off[0]} -> seq_off[1] -> alt_wrong2.
        const int32_t wrong0 = (seq_off[0] + 1) % static_cast<int32_t>(kVocab);
        const int32_t wrong2 = (seq_off[2] + 1) % static_cast<int32_t>(kVocab);
        const std::vector<DraftTreeNode> nodes = {
            DraftTreeNode{wrong0, -1, 1},      // idx 0: wrong depth-1 sibling
            DraftTreeNode{seq_off[0], -1, 1},  // idx 1: matching depth-1 child
            DraftTreeNode{seq_off[1], 1, 2},   // idx 2: matching depth-2 child of idx 1
            DraftTreeNode{wrong2, 2, 3},       // idx 3: non-matching depth-3 child of idx 2
        };
        std::vector<SparseDist> t_dists(nodes.size() + 1u);
        target_logits_for(prompt_hash, t_logits);
        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[0], true);

        const uint64_t h0 = advance_context_hash(prompt_hash, wrong0);
        target_logits_for(h0, t_logits);
        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[1], true);

        const uint64_t h1 = advance_context_hash(prompt_hash, seq_off[0]);
        target_logits_for(h1, t_logits);
        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[2], true);

        const uint64_t h2 = advance_context_hash(h1, seq_off[1]);
        target_logits_for(h2, t_logits);
        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[3], true);

        const uint64_t h3 = advance_context_hash(h2, wrong2);
        target_logits_for(h3, t_logits);
        keyed.build_dist_into(t_logits.data(), kVocab, sp, t_dists[4], true);

        const KeyedVerifyResult tres = spec_verify_tree_keyed(nodes, t_dists, seed, pos0);
        CHECK(tres.accepted == 2u);
        CHECK(tres.committed == 3u);
        CHECK(tres.emitted.size() == 3u);
        CHECK(tres.emitted[0] == seq_off[0]);
        CHECK(tres.emitted[1] == seq_off[1]);
        CHECK(tres.emitted[2] == seq_off[2]);
    }

    // 3c. Default Rejection mode routes through `spec_reject_step` (never keyed verify) and stays bit-exact.
    {
        HostSpecSampler rej(HostSpecSamplingMode::Rejection);
        rej.reserve(kVocab);
        target_logits_for(0x4242ULL, t_logits);
        draft_logits_for(0x4242ULL, d_logits);
        uint64_t rng_helper = 0x7777ULL;
        uint64_t rng_direct = 0x7777ULL;

        SparseDist d_helper, d_direct;
        const int32_t dt_h = rej.sample_draft(d_logits.data(), kVocab, draft_sp, 1ULL, 0ULL, &rng_helper, true, d_helper);
        d_direct           = build_target_dist(std::span<const float>(d_logits), draft_sp, true);
        const int32_t dt_d = sample_dist(d_direct, &rng_direct);
        CHECK(dt_h == dt_d);

        const SparseDist& p_h = rej.build_work_dist(t_logits.data(), kVocab, sp, true);
        const SparseDist  p_d = build_target_dist(std::span<const float>(t_logits), sp, true);

        const HostVerifyStepResult r_h = rej.verify_draft_row(p_h, d_helper, dt_h, 1ULL, 0ULL, &rng_helper);
        int32_t                    tok_d = 0;
        const bool                 ok_d  = spec_reject_step(p_d, d_direct, dt_d, &rng_direct, &tok_d);
        CHECK(r_h.accepted == ok_d);
        CHECK(r_h.token == tok_d);
        CHECK(rng_helper == rng_direct);
        CHECK(rej.reject_step_calls() == 1u);
        CHECK(rej.keyed_verify_calls() == 0u);
    }
}

// ---- 4. `armature/kl_eval.hpp` Smoke & Fail-Closed Tests -------------------------------------------------------
void test_kl_eval_smoke() {
    std::printf("[4/4] `armature/kl_eval.hpp` smoke & fail-closed validation...\n");

    auto make_row = [](const std::array<double, 4>& probs) {
        armature::TopKLogprobRow row;
        for (int32_t i = 0; i < 4; ++i) {
            row.entries.push_back(armature::TopKLogprobEntry{i, std::log(probs[static_cast<size_t>(i)])});
        }
        return row;
    };

    const std::vector<armature::TopKLogprobRow> ref_rows = {
        make_row({0.60, 0.25, 0.10, 0.05}),
        make_row({0.10, 0.70, 0.15, 0.05}),
        make_row({0.25, 0.25, 0.30, 0.20}),
    };

    // 4a. Identical reference == candidate -> 0 KL, 100% top-1 match.
    {
        const armature::KlEvalReport rep = armature::eval_topk_kl(ref_rows, ref_rows);
        CHECK(rep.ok());
        CHECK(rep.status == armature::KlEvalStatus::Ok);
        CHECK(rep.total_rows == 3u);
        CHECK(rep.mean_kl < 1e-12);
        CHECK(rep.peak_kl < 1e-12);
        CHECK(rep.top1_match_rate == 1.0);
        CHECK(rep.missing_support_count == 0u);
    }

    // 4b. Slightly perturbed candidate -> small positive finite KL, preserved ordering.
    {
        const std::vector<armature::TopKLogprobRow> cand_rows = {
            make_row({0.58, 0.26, 0.11, 0.05}),
            make_row({0.11, 0.68, 0.16, 0.05}),
            make_row({0.24, 0.25, 0.31, 0.20}),
        };
        const armature::KlEvalReport rep = armature::eval_topk_kl(ref_rows, cand_rows);
        CHECK(rep.ok());
        CHECK(rep.mean_kl > 0.0 && rep.mean_kl < 5e-3);
        CHECK(rep.peak_kl >= rep.p99_kl && rep.p99_kl >= rep.p95_kl && rep.p95_kl >= 0.0);
        CHECK(rep.top1_match_rate == 1.0);
        CHECK(rep.missing_support_count == 0u);
    }

    // 4c. `eval_prompt_logprobs_kl` smoke test on paired PromptLogprobsResult.
    {
        armature::PromptLogprobsResult ref_plp{};
        armature::PromptLogprobsResult cand_plp{};
        ref_plp.rows.resize(2);
        cand_plp.rows.resize(2);
        for (size_t r = 0; r < 2; ++r) {
            for (const auto& e : ref_rows[r].entries) {
                ref_plp.rows[r].push_back(armature::LogprobEntry{e.token_id, static_cast<float>(e.logprob), 0});
                cand_plp.rows[r].push_back(armature::LogprobEntry{e.token_id, static_cast<float>(e.logprob), 0});
            }
        }
        const armature::KlEvalReport rep = armature::eval_prompt_logprobs_kl(ref_plp, cand_plp);
        CHECK(rep.ok());
        CHECK(rep.total_rows == 2u);
        CHECK(rep.mean_kl < 1e-12);
    }

    // 4d. Fail-closed checks: row count mismatch, duplicate token id, NaN logprob, mass > 1.01, negative token id.
    {
        std::vector<armature::TopKLogprobRow> short_cand = {ref_rows[0]};
        CHECK(armature::eval_topk_kl(ref_rows, short_cand).status == armature::KlEvalStatus::RowCountMismatch);

        armature::TopKLogprobRow dup_row;
        dup_row.entries = {{1, std::log(0.4)}, {1, std::log(0.4)}};
        armature::KlRowMetrics m{};
        CHECK(armature::eval_topk_kl_row(dup_row.entries, ref_rows[0].entries, &m) ==
              armature::KlEvalStatus::DuplicateTokenId);

        armature::TopKLogprobRow nan_row;
        nan_row.entries = {{0, std::numeric_limits<double>::quiet_NaN()}};
        CHECK(armature::eval_topk_kl_row(ref_rows[0].entries, nan_row.entries, &m) ==
              armature::KlEvalStatus::NonFiniteLogprob);

        armature::TopKLogprobRow heavy_row;
        heavy_row.entries = {{0, std::log(0.7)}, {1, std::log(0.7)}};
        CHECK(armature::eval_topk_kl_row(heavy_row.entries, ref_rows[0].entries, &m) ==
              armature::KlEvalStatus::MassExceedsOne);

        armature::TopKLogprobRow neg_id_row;
        neg_id_row.entries = {{-1, std::log(0.5)}};
        CHECK(armature::eval_topk_kl_row(neg_id_row.entries, ref_rows[0].entries, &m) ==
              armature::KlEvalStatus::InvalidTokenId);
    }
}

} // namespace

int main() {
    test_unified_seed_resolution();
    test_zero_alloc_target_dist_scratch();
    test_keyed_gumbel_compare_only_and_parity();
    test_kl_eval_smoke();

    if (g_fail != 0) {
        std::fprintf(stderr, "test_wave11_subframe: FAILED (%d check(s) failed)\n", g_fail);
        return 1;
    }
    std::printf("test_wave11_subframe: ALL PASSED\n");
    return 0;
}

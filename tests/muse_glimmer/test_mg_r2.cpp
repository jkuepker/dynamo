// tests/muse_glimmer/test_mg_r2.cpp — Round 2 levers on the synthetic mg15_tiny pair.
//
//   1. Graft branches (host only): plan validity, disjoint first tokens, greedy acceptance down a branch.
//   2. c = 1 and c = 2..4 greedy parity off == dflash2 == suffix+dflash2 with batched drafting and grafts, and with
//      each rolled back (`DYNAMO_NO_MG_R2_{BATCH_DRAFT,MULTI_GRAFT}=1`); counters prove which path ran.
//   3. Fused q | k | v | g prompt pass vs the four separate GEMMs (`DYNAMO_NO_MG_R2_PF_FUSE=1`).

#include "models/muse_glimmer/mg_graph.hpp"
#include "models/muse_glimmer/mg_tree_spec.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/engine.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dynamo;
using namespace dynamo::muse_glimmer;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_OK(expr)                                                                                     \
    do {                                                                                                   \
        const Status _s = (expr);                                                                          \
        if (!_s.ok()) {                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
            ++g_fail;                                                                                      \
        }                                                                                                  \
    } while (0)

struct Fixture {
    fs::path dir;
    ~Fixture() {
        std::error_code ec;
        if (!dir.empty()) fs::remove_all(dir, ec);
    }
};

bool make_fixture(Fixture* fx) {
    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    fx->dir = fs::temp_directory_path() / ("mg15_tiny_r2_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
    fs::create_directories(fx->dir, ec);
    const std::string out = fx->dir.string();
    const std::string base = "cd '" + repo.string() + "' && PYTHONDONTWRITEBYTECODE=1 ";
    if (std::system((base + "python3 -m tools.eval.mg15_tiny --out '" + out + "' --no-verify >/dev/null 2>&1").c_str()) != 0) {
        const std::string cmd = base + "UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && \"$UV\" run --no-project "
                                       "--python 3.12 --with numpy python -m tools.eval.mg15_tiny --out '" + out +
                                "' --no-verify >/dev/null 2>&1";
        if (std::system(cmd.c_str()) != 0) return false;
    }
    return fs::exists(fx->dir / "assistant.dynamo");
}

// `rollback`: env flag latched by this engine only.
std::unique_ptr<MuseGlimmerEngine> make_engine(const Fixture& fx, SpecMode mode, bool strict,
                                               const char* rollback = nullptr) {
    EngineConfig ec;
    ec.model_path = (fx.dir / "target.dynamo").string();
    if (mode == SpecMode::DFlash2 || mode == SpecMode::SuffixDFlash2) ec.draft_model_path = (fx.dir / "assistant.dynamo").string();
    ec.max_model_len = 4096;
    ec.max_num_seqs = 4;
    ec.kv_page_tokens = 256;
    ec.prefill_chunk = 1024;
    ec.spec.mode = mode;
    ec.spec.suffix_min_ngram = 4;
    ec.strict_rows_exact = strict;
    ec.enable_prefix_cache = false;
    BundleInfo bi;
    if (rollback != nullptr) ::setenv(rollback, "1", 1);
    Status st = peek_bundle_info(ec.model_path, &bi);
    std::unique_ptr<MuseGlimmerEngine> e;
    if (st.ok()) st = MuseGlimmerEngine::create(ec, bi, &e);
    if (rollback != nullptr) ::unsetenv(rollback);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: engine: %s\n", st.message.c_str());
        ++g_fail;
        return nullptr;
    }
    return e;
}

std::vector<int32_t> random_ids(uint32_t n, uint32_t vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> v(n);
    for (auto& x : v) x = static_cast<int32_t>(rng() % (vocab - 32u));
    return v;
}

void check_graft_plan() {
    const int32_t chain[3] = {10, 11, 12};
    const int32_t alt[3] = {20, -1, -1};
    MgTreePlan p;
    CHECK_OK(mg_build_flat32(1, chain, 3, alt, 31, &p));
    std::array<armature::cache::MorphGraft, 4> b{};
    const auto set = [&](uint32_t i, std::initializer_list<int32_t> t) {
        for (int32_t v : t) b[i].tokens[b[i].length++] = v;
    };
    set(0, {10, 99});          // duplicates the chain's first token: skipped
    set(1, {20, 99});          // duplicates the depth-1 tooth: skipped
    set(2, {30, 31, 32, 33});  // truncated to max_depth 3
    set(3, {40, 41});
    CHECK(mg_append_grafts(&p, b, 31, 3, 1000) == 5u);
    CHECK(mg_plan_valid(p) && p.graft_begin == 5u && p.rows == 10u);

    std::array<int32_t, kMaxTreeRows> target{};
    target.fill(7);
    target[0] = 30;
    target[5] = 31;
    target[6] = 32;
    const MgAcceptResult a = mg_accept_greedy(p, target.data());
    CHECK(a.m == 4u && a.tooth && a.path[1] == 5u && a.path[3] == 7u);
    CHECK(a.emit[0] == 30 && a.emit[1] == 31 && a.emit[2] == 32 && a.emit[3] == 7);

    MgTreePlan tight;
    CHECK_OK(mg_build_flat32(1, chain, 3, nullptr, 31, &tight));
    CHECK(mg_append_grafts(&tight, b, 5, 3, 1000) == 1u && tight.rows == 5u && mg_plan_valid(tight));
}

// Round 3 (D2b): dynamic spec_batch row budgets via zero-alloc plan_batched_draft_depths_into.
void check_dyn_budget() {
    armature::cache::VerifyLatencyCurve curve;
    curve.default_anchor_ms = 14.0;
    curve.default_slot_ms = 0.5;
    curve.default_slope_ms = 0.45;
    armature::cache::DraftLatencyEma draft_ema;
    draft_ema.default_base_ms = 2.0;
    draft_ema.default_per_depth_ms = 0.0;
    draft_ema.observe(15u, 1.8);

    armature::cache::DraftPlannerScratch scratch;
    armature::cache::BatchedDraftPlan plan;
    scratch.reserve(kMaxSpecBatch, kMaxStepRows);
    plan.slots.reserve(kMaxSpecBatch);
    const size_t cap0 = plan.slots.capacity();

    // Skewed c=4 batch: slot 0 has high acceptance (p=0.92), slots 1..3 have low acceptance (p=0.08).
    std::array<float, kMaxDraftK> hi{}, lo{};
    hi.fill(0.92f);
    lo.fill(0.08f);
    std::array<armature::cache::DraftSlotInput, 4> in{};
    in[0].p_chain = hi;
    for (size_t b = 1; b < 4; ++b) in[b].p_chain = lo;

    const MgSpecBatchBudget sk = mg_allocate_spec_batch_budgets(in, curve, draft_ema, &scratch, &plan, kMaxStepRows);
    CHECK(sk.total_rows <= kMaxStepRows);
    CHECK(sk.row_caps[0] >= 16u && sk.row_caps[0] <= kMaxTreeRows);
    for (size_t b = 1; b < 4; ++b) CHECK(sk.row_caps[b] >= 1u && sk.row_caps[b] <= 4u);
    CHECK(plan.slots.capacity() == cap0);

    // Balanced c=4 batch: all slots equal high acceptance -> each gets 8 rows (= kMaxStepRows / 4).
    for (size_t b = 0; b < 4; ++b) in[b].p_chain = hi;
    const MgSpecBatchBudget eq = mg_allocate_spec_batch_budgets(in, curve, draft_ema, &scratch, &plan, kMaxStepRows);
    CHECK(eq.total_rows == kMaxStepRows);
    for (size_t b = 0; b < 4; ++b) CHECK(eq.row_caps[b] == 8u);

    // Randomized property test across B = 2..4: invariants + zero steady-state reallocations.
    std::mt19937 rng(20270304u);
    std::uniform_real_distribution<float> pd(0.0f, 1.0f);
    for (int it = 0; it < 200; ++it) {
        const uint32_t B = 2u + (rng() % 3u);
        std::array<std::array<float, kMaxDraftK>, kMaxSpecBatch> probs{};
        std::array<armature::cache::DraftSlotInput, kMaxSpecBatch> pin{};
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t len = rng() % (kMaxDraftK + 1u);
            for (uint32_t j = 0; j < len; ++j) probs[b][j] = pd(rng);
            pin[b].p_chain = std::span<const float>(probs[b].data(), len);
        }
        const MgSpecBatchBudget bud = mg_allocate_spec_batch_budgets(
            std::span<const armature::cache::DraftSlotInput>(pin.data(), B), curve, draft_ema, &scratch, &plan,
            kMaxStepRows);
        uint32_t sum = 0u;
        for (uint32_t b = 0; b < B; ++b) {
            CHECK(bud.depths[b] <= pin[b].p_chain.size());
            CHECK(bud.row_caps[b] >= 1u + bud.depths[b] && bud.row_caps[b] <= kMaxTreeRows);
            sum += bud.row_caps[b];
        }
        CHECK(sum == bud.total_rows && sum <= kMaxStepRows);
        CHECK(plan.slots.capacity() == cap0);
    }
    std::printf("  dyn_budget: skewed caps=[%u,%u,%u,%u] total=%u, balanced=[%u,%u,%u,%u] PASS\n",
                sk.row_caps[0], sk.row_caps[1], sk.row_caps[2], sk.row_caps[3], sk.total_rows,
                eq.row_caps[0], eq.row_caps[1], eq.row_caps[2], eq.row_caps[3]);
}

std::vector<std::vector<int32_t>> make_prompts(uint32_t V) {
    std::vector<std::vector<int32_t>> prompts = {random_ids(40, V, 3), random_ids(5, V, 4), random_ids(300, V, 5)};
    const std::vector<int32_t> motif = random_ids(10, V, 909);
    std::vector<int32_t> rep;
    for (int i = 0; i < 5; ++i) rep.insert(rep.end(), motif.begin(), motif.end());
    prompts.push_back(rep);
    return prompts;
}

void check_spec_parity(const Fixture& fx) {
    auto off = make_engine(fx, SpecMode::Off, true);
    if (!off) return;
    const uint32_t V = off->config().vocab, N = 64;
    const auto prompts = make_prompts(V);

    auto single = [&](MuseGlimmerEngine& e, const std::vector<int32_t>& p, bool spec, const std::vector<int32_t>* oracle,
                      uint32_t force) {
        MgDebugOptions o;
        o.greedy_tokens = N;
        o.spec = spec;
        if (oracle != nullptr) {
            o.oracle = *oracle;
            o.force_accept = force;
        }
        MgDebugResult r;
        CHECK_OK(e.debug_forward(p, o, &r));
        return r.gen_tokens;
    };
    std::vector<std::vector<int32_t>> ref;
    for (const auto& p : prompts) ref.push_back(single(*off, p, false, nullptr, 0));

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.ignore_eos = true;

    const char* rollbacks[] = {nullptr, "DYNAMO_NO_MG_R2_BATCH_DRAFT", "DYNAMO_NO_MG_R2_MULTI_GRAFT",
                               "DYNAMO_NO_MG_R3_DYN_BUDGET"};
    for (const SpecMode mode : {SpecMode::DFlash2, SpecMode::SuffixDFlash2}) {
        for (const char* rb : rollbacks) {
            auto e = make_engine(fx, mode, true, rb);
            if (!e) return;
            uint32_t bad = 0;
            for (size_t i = 0; i < prompts.size(); ++i) {
                bad += single(*e, prompts[i], true, nullptr, 0) != ref[i];
                // wrong oracle chains leave only tooth / graft rows to accept
                for (const uint32_t f : {0u, 2u}) bad += single(*e, prompts[i], true, &ref[i], f) != ref[i];
            }
            for (size_t B = 2; B <= 4; ++B) {
                const std::vector<std::vector<int32_t>> batch(prompts.begin(), prompts.begin() + static_cast<long>(B));
                std::vector<std::vector<int32_t>> got, forced;
                CHECK_OK(e->debug_spec_batch(batch, N, sp, &got));
                const std::vector<std::vector<int32_t>> truth(ref.begin(), ref.begin() + static_cast<long>(B));
                CHECK_OK(e->debug_spec_batch(batch, N, sp, &forced, &truth));
                for (size_t i = 0; i < B; ++i) bad += (got[i] != ref[i]) + (forced[i] != ref[i]);
            }
            const MgCounters k = e->debug_counters();
            std::printf("  %s %s: %u mismatches; draft frames %llu, batched blocks %llu, graft rows %llu / accepts %llu, "
                        "dyn_budget %llu (skewed %llu)\n",
                        mg_spec_mode_name(mode), rb != nullptr ? rb : "default", bad,
                        static_cast<unsigned long long>(k.df_draft_frames),
                        static_cast<unsigned long long>(k.df_batched_blocks),
                        static_cast<unsigned long long>(k.graft_rows), static_cast<unsigned long long>(k.graft_accepts),
                        static_cast<unsigned long long>(k.dyn_budget_steps),
                        static_cast<unsigned long long>(k.dyn_budget_skewed));
            CHECK(bad == 0);
            const std::string which = rb != nullptr ? rb : "";
            // With suffix mode every batched step of these prompts may be served by MorphSpec, leaving <= 1 slot that
            // needs a drafter block; the dflash2-only engine must batch.
            if (which == "DYNAMO_NO_MG_R2_BATCH_DRAFT") {
                CHECK(k.df_batched_blocks == 0u);
            } else if (mode == SpecMode::DFlash2) {
                CHECK(k.df_batched_blocks > 0u);
            }
            if (which == "DYNAMO_NO_MG_R2_MULTI_GRAFT") {
                CHECK(k.graft_rows == 0u && k.graft_accepts == 0u);
            } else {
                CHECK(k.graft_rows > 0u);
            }
            if (which == "DYNAMO_NO_MG_R3_DYN_BUDGET") {
                CHECK(k.dyn_budget_steps == 0u && k.dyn_budget_skewed == 0u);
            } else if (which.empty()) {
                CHECK(k.dyn_budget_steps > 0u);
            }
        }
    }
}

// Drives a multi-row accept through a graft branch (KV rows moved at every depth): the oracle chain is always wrong,
// and the reference continuation repeats a motif that MorphSpec has already seen in the prompt.
void check_graft_accept(const Fixture& fx) {
    auto e = make_engine(fx, SpecMode::DFlash2, true);
    if (!e) return;
    const uint32_t V = e->config().vocab, N = 96;
    SamplingParams sp;
    sp.temperature = 0.0f;
    uint64_t accepts = 0;
    for (uint32_t seed = 1; seed <= 12 && accepts == 0u; ++seed) {
        const auto motif = random_ids(1u + seed % 4u, V, 500u + seed);
        std::vector<int32_t> prompt = random_ids(20, V, seed);
        for (int r = 0; r < 12; ++r) prompt.insert(prompt.end(), motif.begin(), motif.end());
        MgDebugOptions o;
        o.greedy_tokens = N;
        MgDebugResult ref;
        CHECK_OK(e->debug_forward(prompt, o, &ref));
        o.spec = true;
        o.oracle = ref.gen_tokens;
        o.force_accept = 0;
        MgDebugResult got;
        e->debug_reset_counters();
        CHECK_OK(e->debug_forward(prompt, o, &got));
        CHECK(got.gen_tokens == ref.gen_tokens);
        accepts += e->debug_counters().graft_accepts;
    }
    std::printf("  graft accept drive: %llu steps accepted on a branch\n", static_cast<unsigned long long>(accepts));
    CHECK(accepts > 0u);
}

void check_fused_prefill(const Fixture& fx) {
    auto fused = make_engine(fx, SpecMode::Off, false, "DYNAMO_MG_R2_PF_FUSE");
    auto split = make_engine(fx, SpecMode::Off, false);
    if (!fused || !split) return;
    if (!fused->prefill_nax_enabled()) {
        std::printf("  [SKIP] fused prefill: no NAX prompt pass on this device\n");
        return;
    }
    const uint32_t V = fused->config().vocab;
    for (const uint32_t P : {128u, 200u, 1024u, 1500u}) {
        const auto ids = random_ids(P, V, 70u + P);
        MgDebugOptions o;
        o.all_logits = true;
        MgDebugResult a, b;
        CHECK_OK(fused->debug_forward(ids, o, &a));
        CHECK_OK(split->debug_forward(ids, o, &b));
        CHECK(a.logits.size() == b.logits.size() && !a.logits.empty());
        double worst = 0.0;
        for (size_t i = 0; i < a.logits.size() && i < b.logits.size(); ++i) {
            worst = std::max(worst, std::fabs(double(a.logits[i]) - double(b.logits[i])));
        }
        std::printf("  fused prefill P=%u: max |logit diff| %.6g\n", P, worst);
        CHECK(worst <= 2e-2);
    }
    CHECK(fused->debug_counters().pf_fused_layers > 0u);
    CHECK(split->debug_counters().pf_fused_layers == 0u);
}

} // namespace

int main() {
    check_graft_plan();
    check_dyn_budget();
    Fixture fx;
    if (!make_fixture(&fx)) {
        std::fprintf(stderr, "FAIL: fixture generation\n");
        return 1;
    }
    check_spec_parity(fx);
    check_graft_accept(fx);
    check_fused_prefill(fx);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_r2: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_r2: all checks passed\n");
    return 0;
}

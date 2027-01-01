// tests/muse_glimmer/test_mg_r1.cpp — Round 1 levers on the synthetic mg15_tiny pair (window 8, block 16).
//
//   1. MgSpecGate policy (host only).
//   2. Window-clipped DFlash ingest: visible drafter K / V and the block draft are 0-bit equal to full ingest for
//      prompts 17 .. 4095 rows, on two pass grids.
//   3. Strict T = 0 parity off == dflash2 == suffix+dflash2 across NAX drafter x 2-cmdbuf loop, with oracle-forced
//      partial accepts / #2 teeth (host KV fix-up); the deferred drafter ring is 0-bit equal to the eager one.
//   4. c = 4 serving: spec == off tokens.

#include "models/muse_glimmer/mg_graph.hpp"
#include "models/muse_glimmer/mg_spec_gate.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/engine.hpp"

#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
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
    fx->dir = fs::temp_directory_path() / ("mg15_tiny_r1_" + std::to_string(::getpid()));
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

std::unique_ptr<MuseGlimmerEngine> make_engine(const Fixture& fx, SpecMode mode, uint32_t grid, uint32_t seqs = 4) {
    EngineConfig ec;
    ec.model_path = (fx.dir / "target.dynamo").string();
    if (mode == SpecMode::DFlash2 || mode == SpecMode::SuffixDFlash2) ec.draft_model_path = (fx.dir / "assistant.dynamo").string();
    ec.max_model_len = 4096;
    ec.max_num_seqs = seqs;
    ec.kv_page_tokens = grid;
    ec.prefill_chunk = grid == 64 ? 64 : 1024;
    ec.ram_cache_max_bytes = 128ULL << 20;
    ec.spec.mode = mode;
    ec.spec.suffix_min_ngram = 4;
    ec.strict_rows_exact = true;
    ec.enable_prefix_cache = false;
    BundleInfo bi;
    Status st = peek_bundle_info(ec.model_path, &bi);
    std::unique_ptr<MuseGlimmerEngine> e;
    if (st.ok()) st = MuseGlimmerEngine::create(ec, bi, &e);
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

void check_gate() {
    MgSpecGate g;
    CHECK(!g.allow(4));  // no decode baseline yet
    g.record_decode(4, 40.0, 4);  // 10 ms / token
    CHECK(g.allow(4) && !g.allow(3));
    CHECK(!g.record_spec(4, 60.0, 12));  // 5 ms / token: cheaper, first probe
    CHECK(!g.record_spec(4, 60.0, 12));
    CHECK(g.allow(4));
    CHECK(g.record_spec(4, 400.0, 4));  // > 2x decode: closes at once
    uint32_t closed = 0;
    while (!g.allow(4)) ++closed;
    CHECK(closed == MgSpecGate::kWait);
    CHECK(!g.record_spec(4, 60.0, 4));   // 15 ms / token, one probe is not enough
    CHECK(g.record_spec(4, 60.0, 4));    // second probe still dearer: closes, wait doubled
    closed = 0;
    while (!g.allow(4)) ++closed;
    CHECK(closed == 2u * MgSpecGate::kWait);

    MgSpecGate w7;
    w7.set_cost_aware(false);
    CHECK(w7.allow(4));
    CHECK(!w7.record_spec(4, 1.0, 4) && !w7.record_spec(4, 1.0, 4));
    CHECK(w7.record_spec(4, 1.0, 4));  // < 3 tokens / slot over 3 frames
    CHECK(!w7.allow(4));
}

void check_window_ingest(const Fixture& fx, uint32_t grid) {
    auto e = make_engine(fx, SpecMode::DFlash2, grid, 2);
    if (!e) return;
    const uint32_t V = e->config().vocab, W = 8;
    std::vector<uint32_t> sizes = {17, 63, 64, 65, 72, 73, 127, 129, 255, 257, 1023, 1024, 1025, 1032, 1033, 2049, 4095};
    std::mt19937 rng(11);
    for (int i = 0; i < 8; ++i) sizes.push_back(17u + rng() % 4000u);
    uint64_t skipped = 0;
    uint32_t bad = 0;
    for (uint32_t P : sizes) {
        const auto ids = random_ids(P, V, P);
        MgDraftRingDebug full, clip;
        MgDraftDebug dfull, dclip;
        e->debug_set_window_ingest(false);
        CHECK_OK(e->debug_df_ring(ids, &full));
        const bool draftable = P + 16u <= 4096u;  // debug_draft needs room for one block
        if (draftable) CHECK_OK(e->debug_draft(ids, ids[0], &dfull));
        e->debug_set_window_ingest(true);
        e->debug_reset_counters();
        CHECK_OK(e->debug_df_ring(ids, &clip));
        skipped += e->debug_counters().ingest_skipped_rows;
        if (draftable) CHECK_OK(e->debug_draft(ids, ids[0], &dclip));
        CHECK(full.df_len == P && clip.df_len == P && full.first == clip.first && !clip.live.empty());
        CHECK(clip.df_lo <= clip.first && P - clip.first == W - 1u);
        bad += full.live != clip.live || dfull.picks != dclip.picks || dfull.top_ids != dclip.top_ids ||
               dfull.logits != dclip.logits;
    }
    std::printf("  window ingest (grid %u): %zu prompts, %u differ, %llu rows skipped\n", grid, sizes.size(), bad,
                static_cast<unsigned long long>(skipped));
    CHECK(bad == 0 && skipped > 0);
}

void check_spec_parity(const Fixture& fx) {
    auto off = make_engine(fx, SpecMode::Off, 256);
    auto df = make_engine(fx, SpecMode::DFlash2, 256);
    auto sdf = make_engine(fx, SpecMode::SuffixDFlash2, 256);
    if (!off || !df || !sdf) return;
    CHECK(sdf->morph_spec_enabled() && df->morph_spec_enabled() && !off->morph_spec_enabled());
    const uint32_t V = off->config().vocab, N = 48;
    std::vector<std::vector<int32_t>> prompts = {random_ids(40, V, 3), random_ids(5, V, 4), random_ids(300, V, 5)};
    const std::vector<int32_t> motif = random_ids(10, V, 909);
    std::vector<int32_t> rep;
    for (int i = 0; i < 5; ++i) rep.insert(rep.end(), motif.begin(), motif.end());
    prompts.push_back(rep);

    auto run = [&](MuseGlimmerEngine& e, const std::vector<int32_t>& p, bool spec, const std::vector<int32_t>* oracle,
                   uint32_t force, bool tooth) {
        MgDebugOptions o;
        o.greedy_tokens = N;
        o.spec = spec;
        o.collect_df_ring = spec;
        if (oracle != nullptr) {
            o.oracle = *oracle;
            o.force_accept = force;
            o.oracle_tooth = tooth;
        }
        MgDebugResult r;
        CHECK_OK(e.debug_forward(p, o, &r));
        return r;
    };
    uint32_t bad = 0, ring_bad = 0;
    for (MuseGlimmerEngine* e : {df.get(), sdf.get()}) {
        for (const bool nax : {false, true}) {
            e->debug_set_nax_draft(nax);
            for (const auto& p : prompts) {
                const auto ref = run(*off, p, false, nullptr, 0, false).gen_tokens;
                CHECK(ref.size() == N);
                for (const int f : {-1, 0, 3, 15}) {  // -1: real drafts
                    for (const bool tooth : {false, true}) {
                        if (f < 0 && tooth) continue;
                        const auto* orc = f < 0 ? nullptr : &ref;
                        e->debug_set_two_cmdbuf(false);
                        const auto eager = run(*e, p, true, orc, static_cast<uint32_t>(f), tooth);
                        e->debug_set_two_cmdbuf(true);
                        const auto lazy = run(*e, p, true, orc, static_cast<uint32_t>(f), tooth);
                        bad += (eager.gen_tokens != ref) + (lazy.gen_tokens != ref);
                        // proposal counts may differ: the MorphSpec corpus learns between the two runs
                        ring_bad += eager.df_ring.live != lazy.df_ring.live || eager.df_ring.df_len != lazy.df_ring.df_len;
                    }
                }
            }
        }
    }
    const MgCounters k = sdf->debug_counters();
    std::printf("  spec parity: %u token mismatches, %u ring mismatches; deferred %llu rows, %llu flushes, %llu fixups\n",
                bad, ring_bad, static_cast<unsigned long long>(k.df_deferred_rows),
                static_cast<unsigned long long>(k.df_flushes), static_cast<unsigned long long>(k.kv_fixups));
    CHECK(bad == 0 && ring_bad == 0);
    CHECK(k.df_deferred_rows > 0 && k.df_flushes > 0 && k.kv_fixups > 0);

    // serving, c = 4
    auto serve = [&](MuseGlimmerEngine& e) {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::vector<int32_t>> got(4);
        int done = 0;
        CHECK_OK(e.start());
        for (uint32_t i = 0; i < 4; ++i) {
            GenerationRequest rq;
            rq.request_id = 100 + i;
            rq.prompt_tokens = prompts[i];
            rq.sampling.max_tokens = 40 + 24 * i;
            rq.sampling.temperature = 0.0f;
            rq.sampling.ignore_eos = true;
            CHECK_OK(e.submit(rq, [&, i](const TokenStreamEvent& ev) {
                std::lock_guard<std::mutex> lk(mu);
                got[i].insert(got[i].end(), ev.token_ids.begin(), ev.token_ids.end());
                if (ev.finish_reason != FinishReason::None) {
                    ++done;
                    cv.notify_all();
                }
            }));
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(120), [&] { return done == 4; });
        }
        CHECK(done == 4);
        e.stop();
        std::lock_guard<std::mutex> lk(mu);
        return got;
    };
    const auto a = serve(*off);
    CHECK(serve(*df) == a);
    CHECK(serve(*sdf) == a);
}

} // namespace

int main() {
    check_gate();
    Fixture fx;
    if (!make_fixture(&fx)) {
        std::fprintf(stderr, "FAIL: fixture generation\n");
        return 1;
    }
    check_window_ingest(fx, 256);
    check_window_ingest(fx, 64);
    check_spec_parity(fx);

    ::setenv("DYNAMO_NO_MG_R1_NAX_DRAFT", "1", 1);
    auto e = make_engine(fx, SpecMode::DFlash2, 256, 2);
    CHECK(e && !e->nax_draft_enabled());
    ::unsetenv("DYNAMO_NO_MG_R1_NAX_DRAFT");

    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_r1: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_r1: all checks passed\n");
    return 0;
}

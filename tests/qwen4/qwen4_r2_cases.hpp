#pragma once
// tests/qwen4/qwen4_r2_cases.hpp — Round 2 engine cases, run by test_qwen4_nax_draft16 on its tiny target + ND16 pair
// (included after that file's CHECK macros). FP8 target => rows-exact verify, so every comparison is 0-bit.
//   1. payoff gate + prefault policy (host only, fake memory statistics)
//   2. single-pass snapshot: cold / warm / partial hit, rollback on and off
//   3. c = 2..4 batched speculative verify == spec off, forced and gated; rollbacks; busy chunk
//   4. MorphSpec: parity, repeatability, T > 0 independence from request history

#include "models/qwen4/qwen4_spec_gate.hpp"
#include "models/qwen4/qwen4_weights.hpp"

namespace r2 {

using OpenFn = std::function<Status(const EngineConfig&, std::unique_ptr<Qwen4Engine>*)>;

struct Env {
    std::string name;
    Env(const char* n, const char* v) : name(n) { ::setenv(n, v, 1); }
    ~Env() { ::unsetenv(name.c_str()); }
    Env(const Env&) = delete;
    Env& operator=(const Env&) = delete;
};

struct Out {
    std::vector<int32_t> toks;
    FinishReason fr = FinishReason::None;
    RequestMetrics m;
    std::string err;
};

inline std::vector<Out> run_all(Qwen4Engine& e, const std::vector<std::vector<int32_t>>& prompts, const SamplingParams& sp,
                                uint64_t id0) {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Out> out(prompts.size());
    size_t done = 0;
    size_t sent = 0;
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerationRequest rq;
        rq.request_id = id0 + i;
        rq.prompt_tokens = prompts[i];
        rq.sampling = sp;
        const Status s = e.submit(rq, [&, i](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(mu);
            out[i].toks.insert(out[i].toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                out[i].fr = ev.finish_reason;
                out[i].m = ev.metrics;
                out[i].err = ev.error_message;
                ++done;
                cv.notify_all();
            }
        });
        CHECK_OK(s);
        if (s.ok()) ++sent;
    }
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return done == sent; });
    return out;
}

inline SamplingParams greedy(uint32_t n) {
    SamplingParams s;
    s.temperature = 0.0f;
    s.max_tokens = n;
    s.ignore_eos = true;
    return s;
}

// Repeats a short motif so suffix / MorphSpec drafts exist; `salt` makes prompts distinct.
inline std::vector<int32_t> ids(uint32_t n, uint32_t salt, uint32_t period) {
    std::vector<int32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(((i % period) * 37u + salt * 29u + 13u) % 256u);
    return v;
}

// ---- 1. host-only policies ------------------------------------------------------------------------------------
inline int g_mem_calls = 0;
inline HostMemory mem_plenty() noexcept { return {100ull << 30, 7u, true}; }
inline HostMemory mem_low() noexcept { return {24ull << 30, 7u, true}; }  // < table + 24 GiB for any table
inline HostMemory mem_broken() noexcept { return {}; }
inline HostMemory mem_drains() noexcept { return {(++g_mem_calls <= 3 ? 100ull : 15ull) << 30, 7u, true}; }
inline HostMemory mem_swaps() noexcept { return {100ull << 30, ++g_mem_calls <= 3 ? 7u : 1000000u, true}; }

inline void test_policies(const std::string& target) {
    Qwen4SpecGate g;
    CHECK(!g.allow(2));  // no decode baseline yet
    g.record_decode(2, 20.0, 2);
    CHECK(!g.allow(3) && !g.allow(1) && !g.allow(5) && g.allow(2));
    CHECK(!g.record_spec(2, 24.0, 6) && !g.record_spec(2, 24.0, 6) && g.allow(2));  // 4 ms/token < 10
    CHECK(!g.record_spec(3, 30.0, 3));                                                // no baseline for 3 slots
    CHECK(g.record_spec(2, 90.0, 2));                                                 // > 2x: one probe closes it
    for (uint32_t i = 0; i < Qwen4SpecGate::kWait; ++i) CHECK(!g.allow(2));
    CHECK(g.allow(2));                                            // re-probe
    CHECK(!g.record_spec(2, 30.0, 2) && g.record_spec(2, 30.0, 2));  // 15 ms/token loses twice
    for (uint32_t i = 0; i < 2u * Qwen4SpecGate::kWait; ++i) CHECK(!g.allow(2));
    CHECK(g.allow(2));

    std::unique_ptr<MetalDevice> dev;
    CHECK_OK(MetalDevice::create(&dev));
    BundleInfo info;
    CHECK_OK(peek_bundle_info(target, &info));
    Qwen4Config qc;
    CHECK_OK(parse_qwen4_config(info, &qc));
    std::unique_ptr<Qwen4Weights> w;
    WeightLoadOptions wo{};
    CHECK_OK(Qwen4Weights::load(*dev, target, qc, wo, &w));
    if (!w) return;
    const HostMemory real = query_host_memory();
    CHECK(real.ok && real.available_bytes > 0);
    PrefaultPolicy pol{};
    pol.chunk_bytes = 4096;  // the tiny table is two VM pages
    const PrefaultResult full = w->auto_prefault_unwired(pol, &mem_plenty);
    CHECK(full.table_bytes > 5u * pol.chunk_bytes && full.done_bytes == full.table_bytes);
    CHECK(std::string(full.outcome) == "complete");
    for (auto* fn : {&mem_low, &mem_broken}) {
        const PrefaultResult r = w->auto_prefault_unwired(pol, fn);
        CHECK(r.done_bytes == 0 && std::string(r.outcome).rfind("skipped", 0) == 0);
    }
    for (auto* fn : {&mem_drains, &mem_swaps}) {
        g_mem_calls = 0;
        const PrefaultResult r = w->auto_prefault_unwired(pol, fn);  // call 1 = start check, 2..3 = chunks 1..2
        CHECK(r.done_bytes == 2u * pol.chunk_bytes && std::string(r.outcome).rfind("stopped", 0) == 0);
    }
    std::printf("[r2] gate + prefault policy: table=%llu bytes\n", (unsigned long long)full.table_bytes);
}

// ---- 2. single-pass snapshot ----------------------------------------------------------------------------------
inline void test_snapshot(const OpenFn& open, EngineConfig cfg) {
    cfg.max_model_len = 512;
    cfg.max_num_seqs = 2;
    cfg.prefill_chunk = 512;
    EngineConfig ref_cfg = cfg;
    ref_cfg.enable_prefix_cache = false;
    std::unique_ptr<Qwen4Engine> ref;
    CHECK_OK(open(ref_cfg, &ref));
    if (!ref) return;
    CHECK_OK(ref->start());
    for (const bool rollback : {false, true}) {
        std::unique_ptr<Env> env;
        if (rollback) env = std::make_unique<Env>("DYNAMO_NO_Q4_R2_SINGLE_PASS_SNAP", "1");
        uint32_t ok = 0, n = 0;
        uint64_t ckpt = 0, deferred = 0;
        // 143 / 144: last one-pass-per-tail and first absorbed 16-row tail; 257: 1-row tail.
        for (const uint32_t P : {127u, 128u, 129u, 143u, 144u, 150u, 255u, 256u, 257u}) {
            cfg.enable_prefix_cache = true;
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open(cfg, &e));
            if (!e) return;
            CHECK_OK(e->start());
            const uint32_t f64 = (P / 64u) * 64u, hit = f64 >= 128u ? f64 : 0u;
            const auto p = ids(P, P, 200);
            auto part = ids(f64, P, 200);
            for (uint32_t i = 0; i < 21u; ++i) part.push_back(static_cast<int32_t>((i * 11u + 5u) % 256u));
            const auto sp = greedy(24);
            const auto want = run_all(*ref, {p, part}, sp, 1);
            const auto cold = run_all(*e, {p}, sp, 10), warm = run_all(*e, {p}, sp, 11), ph = run_all(*e, {part}, sp, 12);
            const bool good = cold[0].toks == want[0].toks && warm[0].toks == want[0].toks && ph[0].toks == want[1].toks &&
                              cold[0].m.cached_tokens == 0u && ph[0].m.cached_tokens == hit &&
                              warm[0].m.cached_tokens <= hit && (hit == 0u || P == f64 || warm[0].m.cached_tokens == hit);
            if (!good) {
                std::fprintf(stderr, "r2 snapshot P=%u rollback=%d: cold=%d warm=%d part=%d cached=%u/%u/%u want hit %u\n", P,
                             int(rollback), int(cold[0].toks == want[0].toks), int(warm[0].toks == want[0].toks),
                             int(ph[0].toks == want[1].toks), cold[0].m.cached_tokens, warm[0].m.cached_tokens,
                             ph[0].m.cached_tokens, hit);
            }
            CHECK(good);
            // Same prompt through the debug path: the logits of a resumed decode are bit-identical to a cold one.
            DebugForwardOptions o;
            o.greedy_tokens = 12;
            DebugForwardResult rc, rw;
            CHECK_OK(ref->debug_forward(p, o, &rc));
            o.use_prefix_cache = true;
            CHECK_OK(e->debug_forward(p, o, &rw));
            CHECK(rw.gen_tokens == rc.gen_tokens && rw.gen_logits.size() == rc.gen_logits.size() &&
                  std::memcmp(rw.gen_logits.data(), rc.gen_logits.data(), rc.gen_logits.size() * 4u) == 0);
            const auto c = e->debug_r2_counters();
            ckpt += c.snap_checkpoints;
            deferred += c.deferred_captures;
            ok += good ? 1u : 0u;
            ++n;
            e->stop();
        }
        CHECK(rollback ? (ckpt == 0 && deferred == 0) : (ckpt > 0 && deferred > 0));
        std::printf("[r2] snapshot %s: %u/%u prompt lengths cold == warm == partial, checkpoints=%llu deferred=%llu\n",
                    rollback ? "rollback" : "single-pass", ok, n, (unsigned long long)ckpt, (unsigned long long)deferred);
    }
    ref->stop();
}

// ---- 3. batched speculative verify ----------------------------------------------------------------------------
inline void test_batch_spec(const OpenFn& open, EngineConfig off_cfg, EngineConfig nd_cfg) {
    for (EngineConfig* c : {&off_cfg, &nd_cfg}) {
        c->max_model_len = 512;
        c->max_num_seqs = 4;
        c->prefill_chunk = 512;
    }
    // Lengths cross the sparse-QSA start, the 64 grid and the 256-token KV page inside the decode.
    const std::vector<std::vector<int32_t>> prompts = {ids(40, 1, 9), ids(61, 2, 7), ids(250, 3, 11), ids(130, 4, 64)};
    const auto sp = greedy(48);
    std::unique_ptr<Qwen4Engine> off;
    CHECK_OK(open(off_cfg, &off));
    if (!off) return;
    CHECK_OK(off->start());
    const auto want = run_all(*off, prompts, sp, 1);
    // Suffix arm: a prompt whose first generated token continues an earlier copy of its tail, so the automaton drafts.
    std::vector<int32_t> planted;
    {
        const auto base = ids(40, 9, 256);
        std::vector<int32_t> q = base;
        int32_t z = run_all(*off, {q}, greedy(1), 50)[0].toks.at(0);
        for (int it = 0; it < 16 && planted.empty(); ++it) {
            q.assign(base.end() - 6, base.end());
            q.push_back(z);
            q.insert(q.end(), base.begin(), base.begin() + 11);
            q.insert(q.end(), base.begin(), base.end());
            const int32_t nz = run_all(*off, {q}, greedy(1), 51 + uint64_t(it))[0].toks.at(0);
            if (nz == z) planted = q;
            z = nz;
        }
        CHECK(!planted.empty());
    }
    const std::vector<std::vector<int32_t>> sfx_prompts = {planted, prompts[2], planted, prompts[3]};
    const auto sfx_want = run_all(*off, sfx_prompts, sp, 90);
    off->stop();
    EngineConfig sfx_cfg = nd_cfg;
    sfx_cfg.spec.mode = SpecMode::SuffixOnly;
    sfx_cfg.draft_model_path.clear();
    struct Arm {
        const char* name;
        const EngineConfig* cfg;
        uint32_t force;
        const char* env;
    };
    const Arm arms[] = {{"nd16 k=3", &nd_cfg, 3u, nullptr},
                        {"nd16 k=7", &nd_cfg, 7u, nullptr},
                        {"nd16 batch rb", &nd_cfg, 3u, "DYNAMO_NO_Q4_R3_BATCH_ND16"},
                        {"suffix k=3", &sfx_cfg, 3u, nullptr},
                        {"nd16 gated", &nd_cfg, 0u, nullptr},
                        {"nd16 no fuse", &nd_cfg, 3u, "DYNAMO_NO_P6S_ND16_FUSE"},
                        {"rollback", &nd_cfg, 3u, "DYNAMO_NO_Q4_R2_BATCH_SPEC"}};
    for (const Arm& a : arms) {
        std::unique_ptr<Env> env;
        if (a.env != nullptr) env = std::make_unique<Env>(a.env, "1");
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open(*a.cfg, &e));
        if (!e) return;
        e->debug_force_batch_spec(a.force);
        CHECK_OK(e->start());
        uint32_t ok = 0, n = 0;
        const bool sfx = a.cfg == &sfx_cfg;
        const auto &ps = sfx ? sfx_prompts : prompts;
        const auto &ws = sfx ? sfx_want : want;
        for (uint32_t B = 2; B <= 4u; ++B) {
            const auto got = run_all(*e, std::vector<std::vector<int32_t>>(ps.begin(), ps.begin() + B), sp, 100 * B);
            for (uint32_t b = 0; b < B; ++b, ++n) {
                const bool same = got[b].toks == ws[b].toks && got[b].fr == FinishReason::Length;
                if (!same) std::fprintf(stderr, "r2 batch %s B=%u slot %u differs %s\n", a.name, B, b, got[b].err.c_str());
                ok += same ? 1u : 0u;
            }
        }
        const auto c = e->debug_r2_counters();
        e->stop();
        CHECK(ok == n);
        const bool rolled = a.env != nullptr && std::string(a.env) == "DYNAMO_NO_Q4_R2_BATCH_SPEC";
        const bool batch_nd_rb = a.env != nullptr && std::string(a.env) == "DYNAMO_NO_Q4_R3_BATCH_ND16";
        if (rolled) CHECK(c.batch_spec_steps == 0 && !c.batch_spec_on);
        else if (a.force != 0u) {
            CHECK(c.batch_spec_steps > 0 && c.batch_spec_drafted > 0);
            if (!sfx) {
                CHECK(c.batch_spec_accepted > 0 && c.batch_spec_accepted < c.batch_spec_drafted);
                if (batch_nd_rb) CHECK(c.r3_batch_nd16_calls == 0 && !c.r3_batch_nd16_on);
                else CHECK(c.r3_batch_nd16_calls > 0 && c.r3_batch_nd16_slots >= 2u * c.r3_batch_nd16_calls &&
                           c.r3_batch_nd16_on);
            }
        }
        std::printf("[r2] batched verify %-13s: %u/%u requests == spec off, steps=%llu rows=%llu drafted=%llu accepted=%llu "
                    "batch_nd16=%llu(%llu)\n",
                    a.name, ok, n, (unsigned long long)c.batch_spec_steps, (unsigned long long)c.batch_spec_rows,
                    (unsigned long long)c.batch_spec_drafted, (unsigned long long)c.batch_spec_accepted,
                    (unsigned long long)c.r3_batch_nd16_calls, (unsigned long long)c.r3_batch_nd16_slots);
    }
    // Busy chunk (R3): 1024u (2048u when >= 2 prefilling), 512u under DYNAMO_NO_Q4_R3_BUSY_CHUNK=1, cfg.busy_chunk
    // under DYNAMO_NO_Q4_R2_BUSY_CHUNK=1 or strict_rows_exact.
    for (const int mode : {0, 1, 2, 3}) {
        std::unique_ptr<Env> env;
        if (mode == 1) env = std::make_unique<Env>("DYNAMO_NO_Q4_R3_BUSY_CHUNK", "1");
        if (mode == 2) env = std::make_unique<Env>("DYNAMO_NO_Q4_R2_BUSY_CHUNK", "1");
        EngineConfig c = off_cfg;
        c.busy_chunk = 2048;
        c.strict_rows_exact = (mode == 3);
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open(c, &e));
        if (e) {
            const auto rc = e->debug_r2_counters();
            const uint32_t exp_1 = (mode == 0) ? 1024u : (mode == 1 ? 512u : 2048u);
            const uint32_t exp_m = (mode == 1) ? 512u : 2048u;
            CHECK(rc.busy_chunk_rows == exp_1 && rc.busy_chunk_rows_multi == exp_m);
        }
    }
}

// DynamoQ target (R3 D1b): Fast-Verify NAX is default ON when !strict_rows_exact (matching c=1 spec_step);
// strict_rows_exact and DYNAMO_NO_Q4_R2_BATCH_SPEC_NAX=1 both force 0-bit rows-exact verify (nax_moe == 0).
inline void test_batch_spec_dynamoq(const OpenFn& open, EngineConfig off_cfg, EngineConfig nd_cfg) {
    for (EngineConfig* c : {&off_cfg, &nd_cfg}) {
        c->max_model_len = 512;
        c->max_num_seqs = 4;
        c->prefill_chunk = 512;
    }
    const std::vector<std::vector<int32_t>> prompts = {ids(40, 1, 9), ids(61, 2, 7), ids(250, 3, 11), ids(130, 4, 64)};
    const auto sp = greedy(48);
    struct Arm {
        const char* name;
        bool        strict, solo;
        bool        nax_rollback;
    };
    const Arm arms[] = {{"strict", true, false, false},
                        {"default (NAX on)", false, false, false},
                        {"default, NAX rollback", false, false, true},
                        {"default, solo spec", false, true, false}};
    for (const Arm& a : arms) {
        const bool strict = a.strict;
        std::unique_ptr<Env> env;
        if (a.nax_rollback) env = std::make_unique<Env>("DYNAMO_NO_Q4_R2_BATCH_SPEC_NAX", "1");
        off_cfg.strict_rows_exact = nd_cfg.strict_rows_exact = strict;
        std::unique_ptr<Qwen4Engine> off, e;
        CHECK_OK(open(off_cfg, &off));
        CHECK_OK(open(nd_cfg, &e));
        if (!off || !e) return;
        CHECK(e->debug_dynamoq_facts().dynamoq);
        CHECK_OK(off->start());
        std::vector<Out> want;
        for (size_t i = 0; i < prompts.size(); ++i) want.push_back(run_all(*off, {prompts[i]}, sp, 1 + i)[0]);
        off->stop();
        e->debug_force_batch_spec(7u);
        CHECK_OK(e->start());
        uint32_t same = 0, full = 0, n = 0;
        for (uint32_t B = 2; B <= 4u; ++B) {
            std::vector<Out> got;
            if (a.solo) {
                for (uint32_t b = 0; b < B; ++b) got.push_back(run_all(*e, {prompts[b]}, sp, 100 * B + b)[0]);
            } else {
                got = run_all(*e, std::vector<std::vector<int32_t>>(prompts.begin(), prompts.begin() + B), sp, 100 * B);
            }
            for (uint32_t b = 0; b < B; ++b, ++n) {
                same += got[b].toks == want[b].toks ? 1u : 0u;
                full += got[b].fr == FinishReason::Length && got[b].toks.size() == 48u ? 1u : 0u;
            }
        }
        const auto c = e->debug_r2_counters();
        const uint64_t nax_moe = e->debug_p6o_counters().batch_moe_nax;
        e->stop();
        CHECK(full == n && (a.solo ? c.batch_spec_steps == 0 : (c.batch_spec_steps > 0 && c.batch_spec_accepted > 0)));
        const bool expect_nax = !strict && !a.nax_rollback && !a.solo;
        if (expect_nax) CHECK(nax_moe > 0 && c.batch_spec_nax_on);
        else if (!a.solo) CHECK(same == n && nax_moe == 0 && !c.batch_spec_nax_on);
        std::printf("[r2] batched verify dynamoq %s: %u/%u requests == solo spec off, steps=%llu rows=%llu accepted=%llu "
                    "nax_moe_layers=%llu\n", a.name, same, n, (unsigned long long)c.batch_spec_steps,
                    (unsigned long long)c.batch_spec_rows, (unsigned long long)c.batch_spec_accepted,
                    (unsigned long long)nax_moe);
    }
}

// ---- 4. MorphSpec ---------------------------------------------------------------------------------------------
inline void test_morph(const OpenFn& open, EngineConfig off_cfg, EngineConfig nd_cfg) {
    for (EngineConfig* c : {&off_cfg, &nd_cfg}) {
        c->max_model_len = 512;
        c->max_num_seqs = 1;
        c->prefill_chunk = 512;
        c->spec.sampled_spec = true;
    }
    const std::vector<std::vector<int32_t>> prompts = {ids(60, 5, 9), ids(90, 6, 13), ids(60, 5, 9), ids(120, 7, 40)};
    const auto sp = greedy(64);
    SamplingParams hot = greedy(32);
    hot.temperature = 0.8f;
    hot.seed = 42;
    hot.has_seed = true;
    auto run = [&](const EngineConfig& cfg, bool greedy_first, std::vector<std::vector<int32_t>>* toks,
                   std::vector<int32_t>* sampled, Qwen4Engine::R2Counters* c, bool graft = false) {
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open(cfg, &e));
        if (!e) return;
        e->debug_force_morph_graft(graft);
        CHECK_OK(e->start());
        if (greedy_first) {
            for (size_t i = 0; i < prompts.size(); ++i) toks->push_back(run_all(*e, {prompts[i]}, sp, 1 + i)[0].toks);
        }
        *sampled = run_all(*e, {prompts[1]}, hot, 77)[0].toks;
        *c = e->debug_r2_counters();
        e->stop();
    };
    std::vector<std::vector<int32_t>> want, a, b, r, none, g;
    std::vector<int32_t> s_off, s_a, s_b, s_r, s_fresh, s_g;
    Qwen4Engine::R2Counters c_off, c_a, c_b, c_r, c_f, c_g;
    run(off_cfg, true, &want, &s_off, &c_off);
    run(nd_cfg, true, &a, &s_a, &c_a);
    run(nd_cfg, true, &b, &s_b, &c_b);
    run(nd_cfg, false, &none, &s_fresh, &c_f);
    run(nd_cfg, true, &g, &s_g, &c_g, /*graft=*/true);
    {
        Env env("DYNAMO_NO_Q4_R2_MORPH_SPEC", "1");
        run(nd_cfg, true, &r, &s_r, &c_r);
    }
    CHECK(a == want && b == want && r == want && g == want);
    CHECK(c_g.morph_grafts > 0 && c_g.morph_bypass_steps == 0 && s_g == s_a);
    CHECK(c_a.morph_on && !c_r.morph_on && !c_off.morph_on);
    CHECK(c_a.morph_bypass_steps > 0 && c_r.morph_bypass_steps == 0 && c_r.morph_grafts == 0);
    // A seeded T > 0 request samples the same tokens whatever ran before it, with and without MorphSpec.
    CHECK(s_a.size() == 32u && s_a == s_b && s_a == s_fresh && s_a == s_r);
    std::printf("[r2] MorphSpec: %zu greedy requests == spec off, bypass=%llu grafts=%llu; seeded T=0.8 history-free=%d\n",
                want.size(), (unsigned long long)c_a.morph_bypass_steps, (unsigned long long)c_g.morph_grafts,
                int(s_a == s_fresh));
}

} // namespace r2

// tests/muse_glimmer/test_mg_forward.cpp — Muse-Glimmer-1.5 target forward vs the FP64 oracle (tools/eval/mg15_tiny.py).
//
// The tiny fixture (4 layers [SWA, SWA, SWA, Full], H 128, I 384, Hq 4 / Hkv 2 / Dh 128, V 512, window 8) is generated
// at runtime into a temp dir (`python3 -m tools.eval.mg15_tiny --out <tmp>`, uv fallback) and removed on exit.
//   1. config: json_meta geometry incl. post_norm_eps = 1e-8, qk_scale_factor = 3.87, output_multiplier, softcap 20.
//   2. forward: per-layer hidden taps + softcapped logits of every prompt row vs the oracle; the tolerances are asserted
//      to be far below the oracle's norm traps (standard-vs-centered final norm) so the checks are not vacuous; the
//      post_norm_eps = 1e-8 trap is checked through the engine's eps sensitivity (1e-5 override) against the oracle's.
//   3. greedy rollout == oracle; NAX prompt pass ~= strict prompt pass.
//   4. rows-exact: an R-row chain verify frame == R one-row decode frames, 0-bit, R = 1..32 (strict path); a strict
//      prompt pass == decode frames, 0-bit.
//   5. batching: lockstep B = 4 / 16 decode frames == B = 1, 0-bit.
//   6. eval_prompt_logprobs: log-softmax of the softcapped oracle logits.
//   7. prefix cache: a resumed prompt (grid 32, snapshot at 64) == the cold prompt, 0-bit (logits + greedy tokens).
//   8. serving: submit() greedy == debug greedy; finish reasons; metrics.

#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_graph.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/engine.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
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

#define CHECK_OK(expr)                                                                                     \
    do {                                                                                                   \
        const Status _s = (expr);                                                                          \
        if (!_s.ok()) {                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
            ++g_fail;                                                                                      \
        }                                                                                                  \
    } while (0)

// ---- fixture (RAII temp dir) ---------------------------------------------------------------------------------------
struct Fixture {
    fs::path dir;
    bool     ok = false;
    ~Fixture() {
        std::error_code ec;
        if (!dir.empty()) fs::remove_all(dir, ec);
    }
};

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool make_fixture(const char* tag, Fixture* fx) {
    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    fx->dir = fs::temp_directory_path() / (std::string("mg15_tiny_") + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
    fs::create_directories(fx->dir, ec);
    const std::string out = fx->dir.string();
    const std::string log = out + "/gen.log";
    const std::string base = "cd '" + repo.string() + "' && PYTHONDONTWRITEBYTECODE=1 ";
    std::string cmd = base + "python3 -m tools.eval.mg15_tiny --out '" + out + "' --no-verify > '" + log + "' 2>&1";
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        cmd = base + "UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && \"$UV\" run --no-project --python 3.12 "
                     "--with numpy python -m tools.eval.mg15_tiny --out '" + out + "' --no-verify > '" + log + "' 2>&1";
        rc = std::system(cmd.c_str());
    }
    if (rc != 0 || !fs::exists(fx->dir / "target.dynamo")) {
        std::fprintf(stderr, "FAIL: fixture generation exited %d:\n%s\n", rc, read_text(log).c_str());
        return false;
    }
    fx->ok = true;
    return true;
}

template <class T>
std::vector<T> read_bin(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto n = static_cast<size_t>(f.tellg());
    std::vector<T> v(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return v;
}

double json_number(const std::string& json, const std::string& key) {
    const size_t p = json.find("\"" + key + "\"");
    if (p == std::string::npos) return std::nan("");
    const size_t c = json.find(':', p);
    return std::strtod(json.c_str() + c + 1, nullptr);
}

float bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double rel_l2(const double* ref, const float* got, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        num += (double(got[i]) - ref[i]) * (double(got[i]) - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

double max_abs(const double* ref, const float* got, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(double(got[i]) - ref[i]));
    return m;
}

std::unique_ptr<MuseGlimmerEngine> make_engine(const Fixture& fx, SpecMode mode, bool strict, uint32_t page_tokens = 256,
                                               bool prefix = false, uint32_t seqs = 4, uint32_t chunk = 2048) {
    EngineConfig ec;
    ec.prefill_chunk = chunk;
    ec.model_path = (fx.dir / "target.dynamo").string();
    if (mode == SpecMode::DFlash2 || mode == SpecMode::SuffixDFlash2) ec.draft_model_path = (fx.dir / "assistant.dynamo").string();
    ec.max_model_len = 4096;
    ec.max_num_seqs = seqs;
    ec.ram_cache_max_bytes = 256ULL << 20;
    ec.kv_page_tokens = page_tokens;
    ec.spec.mode = mode;
    ec.strict_rows_exact = strict;
    ec.enable_prefix_cache = prefix;
    ec.enable_ring_snapshots = prefix;
    BundleInfo bi;
    Status st = peek_bundle_info(ec.model_path, &bi);  // family tests link the family module, not the registry
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: peek_bundle: %s\n", st.message.c_str());
        ++g_fail;
        return nullptr;
    }
    std::unique_ptr<MuseGlimmerEngine> e;
    st = MuseGlimmerEngine::create(ec, bi, &e);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: MuseGlimmerEngine::create: %s\n", st.message.c_str());
        ++g_fail;
        return nullptr;
    }
    return e;
}

std::vector<int32_t> random_ids(uint32_t n, uint32_t vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> v(n);
    for (auto& x : v) x = static_cast<int32_t>(rng() % (vocab - 32u));  // stay below the special ids
    return v;
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    Fixture fx;
    if (!make_fixture("fwd", &fx)) return 1;
    const fs::path gd = fx.dir / "golden";
    const std::string ref_json = read_text(gd / "reference.json");
    const std::vector<int32_t> prompt = read_bin<int32_t>(gd / "prompt_ids.i32");
    const std::vector<double> o_logits = read_bin<double>(gd / "target_logits.f64");
    const std::vector<double> o_layers = read_bin<double>(gd / "target_layer_out.f64");
    const std::vector<int32_t> o_rollout = read_bin<int32_t>(gd / "target_rollout_ids.i32");
    const double trap_final = json_number(ref_json, "final_norm_standard_vs_centered_max_logit_diff");
    const double trap_eps = json_number(ref_json, "post_norm_eps_1e8_vs_1e5_max_logit_diff");
    std::printf("fixture: %s prompt=%zu final-norm trap=%.4g post-eps trap=%.4g\n", fx.dir.c_str(), prompt.size(),
                trap_final, trap_eps);

    // ---- 1. config ---------------------------------------------------------------------------------------------------
    auto eng = make_engine(fx, SpecMode::Off, true);
    if (!eng) return 1;
    const MgConfig& c = eng->config();
    CHECK(c.layers == 4 && c.hidden == 128 && c.inter == 384 && c.hq == 4 && c.hkv == 2 && c.head_dim == 128);
    CHECK(c.vocab == 512 && c.window == 8 && c.num_full == 1 && c.num_swa == 3 && c.full[3] == 1 && c.full[0] == 0);
    CHECK(c.post_eps == 1e-8f && c.rms_eps == 1e-5f && c.qk_scale == 3.87f && c.softcap == 20.0f);
    CHECK(std::fabs(c.out_mult - 0.19611613513818404f) < 1e-9f);
    CHECK(c.eos == 501 && c.eot == 503 && c.dflash_mask == 507);
    CHECK(eng->effective_spec_mode() == SpecMode::Off && !eng->drafter_loaded());
    const uint32_t P = static_cast<uint32_t>(prompt.size()), H = c.hidden, V = c.vocab, L = c.layers;
    CHECK(o_logits.size() == size_t(P) * V && o_layers.size() == size_t(L) * P * H);

    // ---- 2. forward vs the FP64 oracle ------------------------------------------------------------------------------
    const double kLogitTol = 0.04;  // max |softcapped logit| error
    const double kLayerTol = 0.03;  // rel-L2 per layer output (BF16 activations compound ~0.4% per layer)
    CHECK(kLogitTol * 4.0 < trap_final);  // the standard-vs-centered final-norm trap is far outside the tolerance
    MgDebugResult strict_res;
    eng->debug_set_prefill_nax(false);
    {
        MgDebugOptions o;
        o.all_logits = true;
        o.collect_layers = true;
        CHECK_OK(eng->debug_forward(prompt, o, &strict_res));
        CHECK(strict_res.logits.size() == size_t(P) * V);
        CHECK(strict_res.layer_h.size() == size_t(L) * P * H);
        if (strict_res.logits.size() == size_t(P) * V && strict_res.layer_h.size() == size_t(L) * P * H) {
            std::vector<float> lh(strict_res.layer_h.size());
            for (size_t i = 0; i < lh.size(); ++i) lh[i] = bf16(strict_res.layer_h[i]);
            for (uint32_t l = 0; l < L; ++l) {
                const double e = rel_l2(o_layers.data() + size_t(l) * P * H, lh.data() + size_t(l) * P * H, size_t(P) * H);
                std::printf("  layer %u hidden rel_l2 = %.3e\n", l, e);
                CHECK(e < kLayerTol);
            }
            const double la = max_abs(o_logits.data(), strict_res.logits.data(), o_logits.size());
            const double lr = rel_l2(o_logits.data(), strict_res.logits.data(), o_logits.size());
            std::printf("  logits max_abs = %.3e rel_l2 = %.3e\n", la, lr);
            CHECK(la < kLogitTol);
            float mx = 0.0f;
            for (float v : strict_res.logits) mx = std::max(mx, std::fabs(v));
            CHECK(mx <= 20.0f);
            // top-1 per row where the oracle margin is safely above the measured error (2x)
            const double margin_need = 2.0 * la;
            uint32_t confident = 0, mism = 0;
            for (uint32_t r = 0; r < P; ++r) {
                const double* o = o_logits.data() + size_t(r) * V;
                const float* g = strict_res.logits.data() + size_t(r) * V;
                uint32_t ob = 0, gb = 0;
                for (uint32_t v = 1; v < V; ++v) {
                    if (o[v] > o[ob]) ob = v;
                    if (g[v] > g[gb]) gb = v;
                }
                double second = -1e300;
                for (uint32_t v = 0; v < V; ++v) {
                    if (v != ob) second = std::max(second, o[v]);
                }
                if (o[ob] - second > margin_need) {
                    ++confident;
                    mism += ob != gb ? 1u : 0u;
                }
            }
            std::printf("  top-1: %u confident rows (margin > %.3g), %u mismatches\n", confident, margin_need, mism);
            CHECK(confident >= P / 3u);  // non-vacuous
            CHECK(mism == 0);
        }
    }
    // post_norm_eps = 1e-8: the engine's sensitivity to a 1e-5 override must be the oracle's (not 0: the default is
    // NOT 1e-5, and the knob reaches the post-attn / post-ff norms).
    {
        eng->debug_set_post_eps(1e-5f);
        MgDebugOptions o;
        o.all_logits = true;
        MgDebugResult r5;
        CHECK_OK(eng->debug_forward(prompt, o, &r5));
        eng->debug_set_post_eps(0.0f);  // back to the bundle value
        double d = 0.0;
        for (size_t i = 0; i < r5.logits.size() && i < strict_res.logits.size(); ++i) {
            d = std::max(d, double(std::fabs(r5.logits[i] - strict_res.logits[i])));
        }
        std::printf("  post_eps 1e-5 vs 1e-8: engine max diff %.4g (oracle %.4g)\n", d, trap_eps);
        CHECK(d > 0.2 * trap_eps && d < 5.0 * trap_eps);
        MgDebugResult again;
        CHECK_OK(eng->debug_forward(prompt, o, &again));
        CHECK(bitwise_equal(again.logits, strict_res.logits));  // restored + deterministic
    }

    // ---- 3. greedy rollout + NAX prompt pass --------------------------------------------------------------------
    {
        MgDebugOptions o;
        o.greedy_tokens = static_cast<uint32_t>(o_rollout.size());
        MgDebugResult r;
        CHECK_OK(eng->debug_forward(prompt, o, &r));
        CHECK(r.gen_tokens == o_rollout);
        std::printf("  rollout:");
        for (int32_t t : r.gen_tokens) std::printf(" %d", t);
        std::printf(" (oracle:");
        for (int32_t t : o_rollout) std::printf(" %d", t);
        std::printf(")\n");
    }
    {
        // 40-token prompt -> one 40-row NAX prompt pass vs strict 32 + 8 passes.
        const std::vector<int32_t> p40 = random_ids(40, V, 7);
        MgDebugOptions o;
        o.all_logits = true;
        MgDebugResult rs, rn;
        eng->debug_set_prefill_nax(false);
        CHECK_OK(eng->debug_forward(p40, o, &rs));
        eng->debug_set_prefill_nax(true);
        eng->debug_reset_counters();
        CHECK_OK(eng->debug_forward(p40, o, &rn));
        const MgCounters k = eng->debug_counters();
        if (eng->prefill_nax_enabled()) {
            CHECK(k.nax_passes == 1);
            double m = 0.0;
            for (size_t i = 0; i < rs.logits.size() && i < rn.logits.size(); ++i) {
                m = std::max(m, double(std::fabs(rs.logits[i] - rn.logits[i])));
            }
            std::printf("  NAX vs strict prompt pass: max |dlogit| = %.3e\n", m);
            CHECK(rs.logits.size() == rn.logits.size() && m < kLogitTol);
        } else {
            std::printf("  NOTE: NAX unavailable; NAX prompt pass skipped\n");
        }
        eng->debug_set_prefill_nax(false);
    }

    // ---- 4. rows-exact R = 1..32 (strict) ------------------------------------------------------------------------
    {
        eng->debug_set_fast_verify(false);
        const std::vector<int32_t> prefix = random_ids(44, V, 11);
        const std::vector<int32_t> rows_all = random_ids(32, V, 12);
        uint32_t bad = 0;
        for (uint32_t R = 1; R <= 32; ++R) {
            const std::vector<int32_t> rows(rows_all.begin(), rows_all.begin() + R);
            std::vector<float> lv, ld;
            CHECK_OK(eng->debug_eval_rows(prefix, rows, true, &lv));
            CHECK_OK(eng->debug_eval_rows(prefix, rows, false, &ld));
            if (!bitwise_equal(lv, ld)) {
                ++bad;
                std::fprintf(stderr, "  rows-exact mismatch at R = %u\n", R);
            }
        }
        CHECK(bad == 0);
        std::printf("  rows-exact R = 1..32: %u mismatches\n", bad);
        // strict prompt pass (<= 32 rows) == decode frames
        const std::vector<int32_t> p20 = random_ids(20, V, 13);
        MgDebugOptions o;
        o.all_logits = true;
        MgDebugResult rp;
        CHECK_OK(eng->debug_forward(p20, o, &rp));
        std::vector<float> ld;
        CHECK_OK(eng->debug_eval_rows({p20[0]}, std::vector<int32_t>(p20.begin() + 1, p20.end()), false, &ld));
        const std::vector<float> tail(rp.logits.begin() + V, rp.logits.end());
        CHECK(bitwise_equal(tail, ld));
    }

    // ---- 5. batching B = 4 / 16 == B = 1 -------------------------------------------------------------------------
    {
        auto e16 = make_engine(fx, SpecMode::Off, true, 256, false, 16);
        if (e16) {
            e16->debug_set_prefill_nax(false);
            std::vector<std::vector<int32_t>> prompts;
            for (uint32_t b = 0; b < 16; ++b) prompts.push_back(random_ids(5 + 3 * b, V, 100 + b));
            std::vector<MgDebugResult> solo(16), b4, b16;
            for (uint32_t b = 0; b < 16; ++b) {
                std::vector<MgDebugResult> one;
                CHECK_OK(e16->debug_decode_batch({prompts[b]}, 6, &one));
                if (!one.empty()) solo[b] = one[0];
            }
            CHECK_OK(e16->debug_decode_batch(std::vector<std::vector<int32_t>>(prompts.begin(), prompts.begin() + 4), 6, &b4));
            CHECK_OK(e16->debug_decode_batch(prompts, 6, &b16));
            uint32_t bad = 0;
            for (uint32_t b = 0; b < 16; ++b) {
                if (b < 4 && (b4.size() != 4 || b4[b].gen_tokens != solo[b].gen_tokens || !bitwise_equal(b4[b].gen_logits, solo[b].gen_logits))) ++bad;
                if (b16.size() != 16 || b16[b].gen_tokens != solo[b].gen_tokens || !bitwise_equal(b16[b].gen_logits, solo[b].gen_logits)) ++bad;
            }
            CHECK(bad == 0);
            CHECK(e16->debug_counters().max_batch == 16);
            std::printf("  batching B = 4 / 16 vs B = 1: %u mismatches\n", bad);
        }
    }

    // ---- 6. eval_prompt_logprobs --------------------------------------------------------------------------------
    {
        PromptLogprobsResult lp;
        CHECK_OK(eng->eval_prompt_logprobs(prompt, 5, &lp));
        CHECK(lp.rows.size() == P && lp.rows[0].empty());
        double worst = 0.0;
        for (uint32_t j = 1; j < P && j < lp.rows.size(); ++j) {
            const double* o = o_logits.data() + size_t(j - 1) * V;
            double mx = -1e300, z = 0.0;
            for (uint32_t v = 0; v < V; ++v) mx = std::max(mx, o[v]);
            for (uint32_t v = 0; v < V; ++v) z += std::exp(o[v] - mx);
            const double lse = mx + std::log(z);
            bool has_actual = false;
            CHECK(lp.rows[j].size() >= 5);
            for (const LogprobEntry& e : lp.rows[j]) {
                worst = std::max(worst, std::fabs(double(e.logprob) - (o[e.token_id] - lse)));
                has_actual |= e.token_id == prompt[j];
            }
            CHECK(has_actual);
            if (lp.rows[j].size() >= 2) CHECK(lp.rows[j][0].logprob >= lp.rows[j][1].logprob && lp.rows[j][0].rank == 1);
        }
        std::printf("  prompt logprobs: max |dlogprob| = %.3e\n", worst);
        CHECK(worst < 2.0 * kLogitTol);
    }

    // ---- 7. prefix cache: cold == resumed (grid 32) ---------------------------------------------------------------
    {
        const std::vector<int32_t> a = random_ids(70, V, 21);
        std::vector<int32_t> b = a;
        const std::vector<int32_t> tail = random_ids(30, V, 22);
        b.insert(b.end(), tail.begin(), tail.end());
        // Fresh engines per NAX setting: the prefix-cache build fingerprint is fixed at creation (serving salts the
        // startup NAX flag), so a strict-pass snapshot must never feed a NAX comparison.
        for (int nax = 0; nax < 2; ++nax) {
            auto ep = make_engine(fx, SpecMode::Off, true, 32, true, 4);
            auto ec = make_engine(fx, SpecMode::Off, true, 32, false, 4);
            if (!ep || !ec) break;
            {
                ep->debug_set_prefill_nax(nax != 0);
                ec->debug_set_prefill_nax(nax != 0);
                MgDebugOptions o;
                o.use_prefix_cache = true;
                o.greedy_tokens = 3;
                MgDebugResult ra, rb, rc;
                CHECK_OK(ep->debug_forward(a, o, &ra));  // cold; captures the snapshot at 64
                o.all_logits = true;
                o.greedy_tokens = 6;
                o.gen_logits = true;
                CHECK_OK(ep->debug_forward(b, o, &rb));
                o.use_prefix_cache = false;
                CHECK_OK(ec->debug_forward(b, o, &rc));
                std::printf("  prefix cache (nax=%d): cached_tokens = %u\n", nax, rb.cached_tokens);
                CHECK(ra.cached_tokens == 0);
                CHECK(rb.cached_tokens == 64);
                const size_t skip = size_t(rb.cached_tokens) * V;
                CHECK(rc.logits.size() == size_t(b.size()) * V && rb.logits.size() + skip == rc.logits.size());
                if (rb.logits.size() + skip == rc.logits.size()) {
                    const std::vector<float> cold_tail(rc.logits.begin() + static_cast<std::ptrdiff_t>(skip), rc.logits.end());
                    CHECK(bitwise_equal(cold_tail, rb.logits));
                }
                CHECK(rb.gen_tokens == rc.gen_tokens);
                CHECK(bitwise_equal(rb.gen_logits, rc.gen_logits));
            }
        }
    }

    // ---- 7b. prompt pass grid (v2 chunking): logits are independent of the pass partition, cold and resumed, 0-bit
    {
        const std::vector<int32_t> a = random_ids(330, V, 31);
        std::vector<int32_t> b = a;
        const std::vector<int32_t> tail = random_ids(271, V, 32);
        b.insert(b.end(), tail.begin(), tail.end());
        for (int nax = 0; nax < 2; ++nax) {
            std::vector<float> ref_logits;
            std::vector<int32_t> ref_tokens;
            for (const uint32_t chunk : {32u, 96u, 256u, 1024u}) {  // 32 == one kv page per pass (v1)
                auto ep = make_engine(fx, SpecMode::Off, true, 32, true, 4, chunk);
                if (!ep) break;
                CHECK(ep->server_info().prefill_chunk == chunk);
                ep->debug_set_prefill_nax(nax != 0);
                MgDebugOptions o;
                o.use_prefix_cache = true;
                o.greedy_tokens = 2;
                MgDebugResult ra, rb;
                CHECK_OK(ep->debug_forward(a, o, &ra));
                o.all_logits = true;
                o.greedy_tokens = 5;
                CHECK_OK(ep->debug_forward(b, o, &rb));
                CHECK(rb.cached_tokens == 320);
                MgDebugResult rc;
                o.use_prefix_cache = false;
                CHECK_OK(ep->debug_forward(b, o, &rc));
                if (chunk == 32u) {
                    ref_logits = rc.logits;
                    ref_tokens = rc.gen_tokens;
                }
                CHECK(bitwise_equal(rc.logits, ref_logits));
                CHECK(rc.gen_tokens == ref_tokens && rb.gen_tokens == ref_tokens);
                const size_t skip = size_t(rb.cached_tokens) * V;
                CHECK(rb.logits.size() + skip == ref_logits.size());
                if (rb.logits.size() + skip == ref_logits.size()) {
                    CHECK(std::memcmp(rb.logits.data(), ref_logits.data() + skip, rb.logits.size() * sizeof(float)) == 0);
                }
            }
        }
    }

    // ---- 8. serving -----------------------------------------------------------------------------------------------
    {
        MgDebugOptions o;
        o.greedy_tokens = 8;
        MgDebugResult ref;
        eng->debug_set_prefill_nax(true);
        CHECK_OK(eng->debug_forward(prompt, o, &ref));
        CHECK_OK(eng->start());
        CHECK(eng->is_ready());
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int32_t> got;
        FinishReason fin = FinishReason::None;
        RequestMetrics met;
        GenerationRequest req;
        req.request_id = 1;
        req.prompt_tokens = prompt;
        req.sampling.max_tokens = 8;
        req.sampling.ignore_eos = true;
        CHECK_OK(eng->submit(req, [&](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(mu);
            got.insert(got.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fin = ev.finish_reason;
                met = ev.metrics;
                cv.notify_all();
            }
        }));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(60), [&] { return fin != FinishReason::None; });
        }
        CHECK(fin == FinishReason::Length);
        CHECK(got == ref.gen_tokens);
        CHECK(met.completion_tokens == 8 && met.prompt_tokens == P);
        // T > 0 seeded: reproducible
        std::vector<int32_t> s1, s2;
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<int32_t>& dst = rep == 0 ? s1 : s2;
            FinishReason f = FinishReason::None;
            GenerationRequest rq;
            rq.request_id = 2 + rep;
            rq.prompt_tokens = prompt;
            rq.sampling.max_tokens = 10;
            rq.sampling.temperature = 0.8f;
            rq.sampling.top_p = 0.9f;
            rq.sampling.seed = 1234;
            rq.sampling.has_seed = true;
            rq.sampling.ignore_eos = true;
            CHECK_OK(eng->submit(rq, [&](const TokenStreamEvent& ev) {
                std::lock_guard<std::mutex> lk(mu);
                dst.insert(dst.end(), ev.token_ids.begin(), ev.token_ids.end());
                if (ev.finish_reason != FinishReason::None) {
                    f = ev.finish_reason;
                    cv.notify_all();
                }
            }));
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(60), [&] { return f != FinishReason::None; });
            CHECK(f == FinishReason::Length);
        }
        CHECK(s1.size() == 10 && s1 == s2);
        // stop token: the greedy continuation's 3rd token as a stop id -> finishes with Stop after it
        if (ref.gen_tokens.size() >= 3) {
            FinishReason f = FinishReason::None;
            std::vector<int32_t> s3;
            GenerationRequest rq;
            rq.request_id = 9;
            rq.prompt_tokens = prompt;
            rq.sampling.max_tokens = 8;
            rq.sampling.stop_token_ids = {ref.gen_tokens[2]};
            CHECK_OK(eng->submit(rq, [&](const TokenStreamEvent& ev) {
                std::lock_guard<std::mutex> lk(mu);
                s3.insert(s3.end(), ev.token_ids.begin(), ev.token_ids.end());
                if (ev.finish_reason != FinishReason::None) {
                    f = ev.finish_reason;
                    cv.notify_all();
                }
            }));
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::seconds(60), [&] { return f != FinishReason::None; });
            CHECK(f == FinishReason::Stop);
            const auto first_stop = std::find(ref.gen_tokens.begin(), ref.gen_tokens.end(), ref.gen_tokens[2]);
            CHECK(s3 == std::vector<int32_t>(ref.gen_tokens.begin(), first_stop + 1));
        }
        const PrometheusSnapshot ms = eng->metrics_snapshot();
        CHECK(ms.generation_tokens_total >= 18 && !ms.spec_enabled);
        const ServerInfo si = eng->server_info();
        CHECK(si.model_family == "muse_glimmer" && si.spec_mode == "off");
        eng->stop();
        CHECK(!eng->is_ready());
    }

    // ---- 9. Wave 7 batched NAX decode (non-strict, B >= 4) + strict guard -------------------------------------------
    {
        auto es = make_engine(fx, SpecMode::Off, true, 256, false, 16);
        auto en = make_engine(fx, SpecMode::Off, false, 256, false, 16);
        if (es && en) {
            es->debug_set_prefill_nax(false);
            en->debug_set_prefill_nax(false);
            const bool nax = en->fast_verify_enabled();  // NAX-capable device
            for (uint32_t B : {1u, 4u, 8u, 16u}) {
                std::vector<std::vector<int32_t>> prompts;
                for (uint32_t b = 0; b < B; ++b) prompts.push_back(random_ids(7 + 2 * b, V, 300 + b));
                std::vector<MgDebugResult> rs, rn;
                es->debug_reset_counters();
                en->debug_reset_counters();
                CHECK_OK(es->debug_decode_batch(prompts, 6, &rs));
                CHECK_OK(en->debug_decode_batch(prompts, 6, &rn));
                CHECK(es->debug_counters().nax_decode_frames == 0);  // --strict-rows-exact never takes NAX
                CHECK(en->debug_counters().nax_decode_frames == ((nax && B >= 4) ? 6u : 0u));
                if (rs.size() != B || rn.size() != B) continue;
                double worst = 0.0;
                uint32_t tok_diff = 0;
                for (uint32_t b = 0; b < B; ++b) {
                    CHECK(rs[b].gen_logits.size() == rn[b].gen_logits.size());
                    // first decode step only: later steps feed their own argmax
                    double num = 0.0, den = 0.0;
                    for (uint32_t v = 0; v < V && v < rn[b].gen_logits.size(); ++v) {
                        const double d = double(rn[b].gen_logits[v]) - double(rs[b].gen_logits[v]);
                        num += d * d;
                        den += double(rs[b].gen_logits[v]) * double(rs[b].gen_logits[v]);
                    }
                    worst = std::max(worst, std::sqrt(num / std::max(den, 1e-300)));
                    tok_diff += rs[b].gen_tokens != rn[b].gen_tokens ? 1u : 0u;
                    if (B < 4) CHECK(bitwise_equal(rs[b].gen_logits, rn[b].gen_logits));
                }
                CHECK(worst < 1e-2);
                std::printf("  decode B = %u non-strict vs strict: worst rel_l2 = %.3e, %u token-sequence diffs\n", B,
                            worst, tok_diff);
            }
        }
    }

    // ---- 10. Wave 7 batched DFlash-2 speculation, c = 2..4: T = 0 spec == off, 0-bit tokens (strict) -----------------
    {
        auto off = make_engine(fx, SpecMode::Off, true, 256, false, 4);
        for (SpecMode mode : {SpecMode::DFlash2, SpecMode::SuffixDFlash2}) {
            auto sp = make_engine(fx, mode, true, 256, false, 4);
            if (!off || !sp) continue;
            for (uint32_t c = 2; c <= 4; ++c) {
                std::vector<std::vector<int32_t>> prompts;
                for (uint32_t b = 0; b < c; ++b) {
                    // repeated motif so the suffix automaton has something to propose
                    const std::vector<int32_t> motif = random_ids(9 + b, V, 500 + b);
                    std::vector<int32_t> p;
                    for (int rep = 0; rep < 4; ++rep) p.insert(p.end(), motif.begin(), motif.end());
                    prompts.push_back(std::move(p));
                }
                SamplingParams sm;
                sm.temperature = 0.0f;
                std::vector<std::vector<int32_t>> ro, rs;
                sp->debug_reset_counters();
                CHECK_OK(off->debug_spec_batch(prompts, 48, sm, &ro));
                CHECK_OK(sp->debug_spec_batch(prompts, 48, sm, &rs));
                CHECK(ro.size() == c && ro == rs);
                const MgCounters ct = sp->debug_counters();
                CHECK(ct.spec_batch_frames > 0 && ct.spec_drafted > 0);
                std::printf("  batched spec %s c = %u: parity %s, frames %llu, drafted %llu, accepted %llu, teeth %llu\n",
                            mode == SpecMode::DFlash2 ? "dflash2" : "suffix+dflash2", c, ro == rs ? "0-bit" : "DIFF",
                            static_cast<unsigned long long>(ct.spec_batch_frames),
                            static_cast<unsigned long long>(ct.spec_drafted),
                            static_cast<unsigned long long>(ct.spec_accepted),
                            static_cast<unsigned long long>(ct.tooth_accepts));
                // oracle drafts: forced multi-token commits and tooth KV fix-ups at group row0 > 0
                std::vector<std::vector<int32_t>> rf;
                sp->debug_reset_counters();
                CHECK_OK(sp->debug_spec_batch(prompts, 48, sm, &rf, &ro));
                const MgCounters cf = sp->debug_counters();
                CHECK(ro == rf);
                CHECK(cf.spec_accepted > 0 && cf.tooth_accepts > 0 && cf.kv_fixups > 0);
                std::printf("    oracle drafts c = %u: parity %s, drafted %llu, accepted %llu, teeth %llu\n", c,
                            ro == rf ? "0-bit" : "DIFF", static_cast<unsigned long long>(cf.spec_drafted),
                            static_cast<unsigned long long>(cf.spec_accepted),
                            static_cast<unsigned long long>(cf.tooth_accepts));
            }
        }
        // serving path: 3 concurrent requests, staggered lengths (c drops 3 -> 2 -> 1 -> done)
        auto sp = make_engine(fx, SpecMode::DFlash2, true, 256, false, 4);
        if (off && sp) {
            auto serve = [&](MuseGlimmerEngine& e) {
                std::mutex mu;
                std::condition_variable cv;
                std::vector<std::vector<int32_t>> got(3);
                int done = 0;
                CHECK_OK(e.start());
                for (uint32_t i = 0; i < 3; ++i) {
                    GenerationRequest rq;
                    rq.request_id = 100 + i;
                    rq.prompt_tokens = random_ids(20 + i, V, 700 + i);
                    rq.sampling.max_tokens = 40 + 16 * i;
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
                    cv.wait_for(lk, std::chrono::seconds(60), [&] { return done == 3; });
                }
                CHECK(done == 3);
                e.stop();
                return got;
            };
            sp->debug_reset_counters();
            const auto a = serve(*off);
            const auto b = serve(*sp);
            CHECK(a == b);
            CHECK(sp->debug_counters().spec_batch_frames > 0);
            // the random tiny drafter never accepts: the payoff gate must fall back to batched decode
            CHECK(sp->debug_counters().spec_batch_backoffs > 0);
        }
    }

    // ---- 11. Wave 9 Phase 2B MorphSpecDrafter (default ON): 0-bit T = 0 spec == off -----------------
    {
        struct ScopedEnv {
            const char* k;
            ScopedEnv(const char* name, const char* val) : k(name) { ::setenv(k, val, 1); }
            ~ScopedEnv() { ::unsetenv(k); }
        };
        ::unsetenv("DYNAMO_NO_MG_W9_MORPH_SPEC");
        {
            ScopedEnv no("DYNAMO_NO_MG_W9_MORPH_SPEC", "1");
            auto disabled = make_engine(fx, SpecMode::SuffixOnly, true, 256, false, 2);
            CHECK(disabled && !disabled->morph_spec_enabled());
        }

        // default ON since Round 1
        auto off   = make_engine(fx, SpecMode::Off, true, 256, false, 4);
        auto sfx   = make_engine(fx, SpecMode::SuffixOnly, true, 256, false, 4);
        auto df2   = make_engine(fx, SpecMode::DFlash2, true, 256, false, 4);
        auto sdf2  = make_engine(fx, SpecMode::SuffixDFlash2, true, 256, false, 8);  // >4 seqs -> compact_slot_preset
        CHECK(off && sfx && df2 && sdf2);
        if (off && sfx && df2 && sdf2) {
            CHECK(sfx->morph_spec_enabled() && df2->morph_spec_enabled() && sdf2->morph_spec_enabled());
            const std::vector<int32_t> motif = random_ids(10, V, 909);
            std::vector<int32_t> p;
            for (int rep = 0; rep < 5; ++rep) p.insert(p.end(), motif.begin(), motif.end());
            p.insert(p.end(), motif.begin(), motif.begin() + 6);

            MgDebugOptions do_off, do_sp;
            do_off.greedy_tokens = do_sp.greedy_tokens = 32;
            do_sp.spec = true;
            MgDebugResult r_off;
            CHECK_OK(off->debug_forward(p, do_off, &r_off));

            // Cold pass: verifies 0-bit parity before L2 corpus has seen this prompt's random rollout, and
            // publishes [p, r_off.gen_tokens] into each engine's L2 MorphSessionCorpus.
            for (MuseGlimmerEngine* e : {sfx.get(), df2.get(), sdf2.get()}) {
                e->debug_set_early_reject(false);
                e->debug_reset_counters();
                MgDebugResult r_cold;
                CHECK_OK(e->debug_forward(p, do_sp, &r_cold));
                CHECK(r_cold.gen_tokens == r_off.gen_tokens);
                const MgCounters cc = e->debug_counters();
                CHECK(cc.morph_corpus_pubs == 1);
                if (e != sfx.get()) CHECK(cc.spec_steps > 0 && cc.morph_verify_learned > 0);
            }

            // Warm passes (early_reject = false and true): MorphSpec recalls the trajectory, proposes flat32 combs
            // (bypassing DFlash-2 on suffix+dflash2), harvests verify-oracle rows, and preserves 0-bit T = 0 parity.
            for (bool er : {false, true}) {
                for (MuseGlimmerEngine* e : {sfx.get(), df2.get(), sdf2.get()}) {
                    e->debug_set_early_reject(er);
                    e->debug_reset_counters();
                    MgDebugResult r_sp;
                    CHECK_OK(e->debug_forward(p, do_sp, &r_sp));
                    CHECK(r_sp.gen_tokens == r_off.gen_tokens);
                    const MgCounters ct = e->debug_counters();
                    CHECK(ct.spec_steps > 0 && ct.morph_verify_learned > 0 && ct.morph_corpus_pubs == 1);
                    if (e == sfx.get() || e == sdf2.get()) CHECK(ct.morph_steps > 0);
                }
            }
            // Second request exercises L2 MorphSessionCorpus + serving submit() path
            auto serve_one = [&](MuseGlimmerEngine& e) {
                std::vector<int32_t> got;
                std::mutex mu;
                std::condition_variable cv;
                bool done = false;
                CHECK_OK(e.start());
                GenerationRequest rq;
                rq.request_id = 999;
                rq.prompt_tokens = p;
                rq.sampling.max_tokens = 28;
                rq.sampling.temperature = 0.0f;
                rq.sampling.ignore_eos = true;
                CHECK_OK(e.submit(rq, [&](const TokenStreamEvent& ev) {
                    std::lock_guard<std::mutex> lk(mu);
                    got.insert(got.end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        done = true;
                        cv.notify_all();
                    }
                }));
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::seconds(60), [&] { return done; });
                }
                CHECK(done);
                e.stop();
                return got;
            };
            sfx->debug_set_early_reject(true);
            sdf2->debug_set_early_reject(true);
            const auto g_off  = serve_one(*off);
            const auto g_sfx  = serve_one(*sfx);
            const auto g_sdf2 = serve_one(*sdf2);
            CHECK(g_sfx == g_off && g_sdf2 == g_off);
            std::printf("  MorphSpec (default ON): 0-bit off == suffix == dflash2 == suffix+dflash2 "
                        "(early_reject off/on + L2 corpus)\n");
        }
    }

    // ---- 12. C2R1 GQA attention + ALU GEMV (default ON): 0-bit vs rollback, T = 0 spec == off ----------------------
    {
        const char* const kNo[] = {"DYNAMO_NO_MG_C2R1_GQA_ATTN", "DYNAMO_NO_MG_C2R1_ALU_GEMV", "DYNAMO_NO_MG_C2R2_GQA_TR2"};
        const std::vector<int32_t> ids = random_ids(48, V, 1201);
        SamplingParams sm;
        sm.temperature = 0.0f;
        for (const bool strict : {true, false}) {
            std::vector<std::vector<int32_t>> tokens;
            std::vector<std::vector<float>> logits;
            for (const bool rollback : {true, false}) {
                for (const char* k : kNo) {
                    if (rollback) ::setenv(k, "1", 1);
                    else ::unsetenv(k);
                }
                for (const SpecMode mode : {SpecMode::Off, SpecMode::DFlash2}) {
                    auto e = make_engine(fx, mode, strict, 256, false, 2);
                    if (!e) continue;
                    e->debug_set_prefill_nax(false);  // prompt pass through the decode attention kernel too
                    MgDebugOptions o;
                    o.all_logits = true;
                    MgDebugResult r;
                    CHECK_OK(e->debug_forward(ids, o, &r));
                    logits.push_back(r.logits);
                    std::vector<std::vector<int32_t>> out;
                    CHECK_OK(e->debug_spec_batch({ids, ids}, 32, sm, &out));
                    CHECK(out.size() == 2);
                    if (!out.empty()) tokens.push_back(out[0]);
                    if (mode == SpecMode::DFlash2) {
                        // oracle drafts force multi-row tree verify through the grouped kernel
                        std::vector<std::vector<int32_t>> forced;
                        e->debug_reset_counters();
                        CHECK_OK(e->debug_spec_batch({ids, ids}, 32, sm, &forced, &out));
                        CHECK(forced == out && e->debug_counters().spec_accepted > 0);
                    }
                }
            }
            // order: rollback off, rollback dflash2, new off, new dflash2
            CHECK(logits.size() == 4 && tokens.size() == 4);
            if (logits.size() == 4 && tokens.size() == 4) {
                CHECK(bitwise_equal(logits[0], logits[2]) && bitwise_equal(logits[1], logits[3]));
                CHECK(tokens[0] == tokens[2] && tokens[1] == tokens[3]);
                if (strict) CHECK(tokens[2] == tokens[3]);  // T = 0 spec == off
            }
        }
        std::printf("  C2R1/C2R2 GQA attention + ALU GEMV: compared against rollback\n");
    }

    // ---- 13. C2R2 2048-row prompt pass: rollback parity, cold == resumed across the 1024 grid, burst drain ------
    {
        ::unsetenv("DYNAMO_NO_MG_C2R2_GRID2K");
        const std::vector<int32_t> a = random_ids(1500, V, 1301);
        std::vector<int32_t> b = a;
        const std::vector<int32_t> tail = random_ids(1200, V, 1302);
        b.insert(b.end(), tail.begin(), tail.end());
        for (int nax = 0; nax < 2; ++nax) {
            std::vector<std::vector<float>> logits;
            std::vector<std::vector<int32_t>> tokens;
            for (const bool rollback : {true, false}) {
                if (rollback) ::setenv("DYNAMO_NO_MG_C2R2_GRID2K", "1", 1);
                else ::unsetenv("DYNAMO_NO_MG_C2R2_GRID2K");
                auto ep = make_engine(fx, SpecMode::Off, true, 1024, true, 4);
                if (!ep) continue;
                CHECK(ep->server_info().prefill_chunk == (rollback ? 1024u : 2048u));
                ep->debug_set_prefill_nax(nax != 0);
                MgDebugOptions o;
                o.use_prefix_cache = true;
                o.greedy_tokens = 2;
                MgDebugResult ra, resumed, cold;
                CHECK_OK(ep->debug_forward(a, o, &ra));
                o.greedy_tokens = 5;
                o.gen_logits = true;
                CHECK_OK(ep->debug_forward(b, o, &resumed));
                CHECK(resumed.cached_tokens == 1024);
                o.use_prefix_cache = false;
                CHECK_OK(ep->debug_forward(b, o, &cold));
                CHECK(resumed.gen_tokens == cold.gen_tokens && bitwise_equal(resumed.gen_logits, cold.gen_logits));
                logits.push_back(cold.gen_logits);
                tokens.push_back(cold.gen_tokens);
            }
            CHECK(logits.size() == 2);
            if (logits.size() == 2) CHECK(bitwise_equal(logits[0], logits[1]) && tokens[0] == tokens[1]);
        }

        std::vector<std::vector<int32_t>> prompts;
        for (uint32_t i = 0; i < 4; ++i) prompts.push_back(random_ids(600, V, 1310 + i));
        for (const bool rollback : {true, false}) {
            if (rollback) ::setenv("DYNAMO_NO_MG_C2R2_BURST_DRAIN", "1", 1);
            else ::unsetenv("DYNAMO_NO_MG_C2R2_BURST_DRAIN");
            auto e = make_engine(fx, SpecMode::Off, true, 32, false, 4, 32);
            if (!e) continue;
            std::vector<std::vector<int32_t>> ref;
            for (const auto& p : prompts) {
                MgDebugOptions o;
                o.greedy_tokens = 6;
                MgDebugResult r;
                CHECK_OK(e->debug_forward(p, o, &r));
                ref.push_back(r.gen_tokens);
            }
            e->debug_reset_counters();
            CHECK_OK(e->start());
            std::mutex mu;
            std::condition_variable cv;
            std::array<std::vector<int32_t>, 4> got;
            uint32_t finished = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                GenerationRequest rq;
                rq.request_id = 100 + i;
                rq.prompt_tokens = prompts[i];
                rq.sampling.max_tokens = 6;
                rq.sampling.ignore_eos = true;
                CHECK_OK(e->submit(rq, [&, i](const TokenStreamEvent& ev) {
                    std::lock_guard<std::mutex> lk(mu);
                    got[i].insert(got[i].end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        ++finished;
                        cv.notify_all();
                    }
                }));
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::seconds(120), [&] { return finished == 4; });
                CHECK(finished == 4);
            }
            e->stop();
            for (uint32_t i = 0; i < 4 && i < ref.size(); ++i) CHECK(got[i] == ref[i]);
            CHECK(rollback ? e->debug_counters().burst_drain_ticks == 0 : e->debug_counters().burst_drain_ticks > 0);
        }
        std::printf("  C2R2 2048-row pass + burst drain: compared against rollback\n");
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_forward: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_forward: all checks passed\n");
    return 0;
}

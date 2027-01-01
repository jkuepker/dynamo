// tests/muse_glimmer/test_mg_dflash.cpp — DFlash-2 assistant vs the FP64 oracle + strict T = 0 spec parity.
//
// Synthetic 2-layer DFlash-2 assistant from `python3 -m tools.eval.mg15_tiny` (window 8, taps [0, 2], block 16,
// selector rank 32), temp dir removed on exit.
//   1. config + target taps (post-layer h of layers 0 / 2) vs oracle `target_taps`.
//   2. block draft anchored at (prompt[11], 11): fc_out, per-layer x, hidden, raw logits vs the oracle. The anchor
//      (11) is beyond the window (8), so rows r >= 1 exercise the per-row non-causal SWA window
//      (`kp >= anchor || kp + W > anchor + r`); the raw (un-normed) embedding is pinned by the layer-0 match (the
//      normed embedding is ~25x larger).
//   3. candidates + selector: top-16 by raw logit, cand = softcap(raw * mult) (stator order: softcap BEFORE + d),
//      sel = cand + succ[id] . (pred[prev] * hproj) recomputed on the CPU from the bundle; picks / probs vs oracle.
//   4. mg_df_dyn_conv mode 1 with y NOT aliasing x / resid == FP64 reference; aliasing y = resid corrupts n_out.
//   5. strict T = 0 parity: off == dflash2 == suffix+dflash2 (0-bit tokens), incl. oracle-forced multi-row accepts,
//      full accepts, #2 tooth accepts (KV fix-up) and the suffix automaton; Fast-Verify engine runs; serving parity;
//      seeded Mode B (T > 0) reproducibility.

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/mg_config.hpp"
#include "models/muse_glimmer/mg_graph.hpp"

#include "format/bundle_mmap.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/metal_ctx.hpp"

#include <unistd.h>

#include <algorithm>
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

struct Fixture {
    fs::path dir;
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
    const std::string out = fx->dir.string(), log = out + "/gen.log";
    const std::string base = "cd '" + repo.string() + "' && PYTHONDONTWRITEBYTECODE=1 ";
    std::string cmd = base + "python3 -m tools.eval.mg15_tiny --out '" + out + "' --no-verify > '" + log + "' 2>&1";
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        cmd = base + "UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && \"$UV\" run --no-project --python 3.12 "
                     "--with numpy python -m tools.eval.mg15_tiny --out '" + out + "' --no-verify > '" + log + "' 2>&1";
        rc = std::system(cmd.c_str());
    }
    if (rc != 0 || !fs::exists(fx->dir / "assistant.dynamo")) {
        std::fprintf(stderr, "FAIL: fixture generation exited %d:\n%s\n", rc, read_text(log).c_str());
        return false;
    }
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

float bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

double rel_l2_bf(const double* ref, const uint16_t* got, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = bf16(got[i]);
        num += (g - ref[i]) * (g - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

std::unique_ptr<MuseGlimmerEngine> make_engine(const Fixture& fx, SpecMode mode, bool strict, uint32_t seqs = 2) {
    EngineConfig ec;
    ec.model_path = (fx.dir / "target.dynamo").string();
    if (mode == SpecMode::DFlash2 || mode == SpecMode::SuffixDFlash2) ec.draft_model_path = (fx.dir / "assistant.dynamo").string();
    ec.max_model_len = 4096;
    ec.max_num_seqs = seqs;
    ec.ram_cache_max_bytes = 128ULL << 20;
    ec.spec.mode = mode;
    ec.spec.suffix_min_ngram = 4;
    ec.strict_rows_exact = strict;
    ec.enable_prefix_cache = false;
    BundleInfo bi;
    Status st = peek_bundle_info(ec.model_path, &bi);
    std::unique_ptr<MuseGlimmerEngine> e;
    if (st.ok()) st = MuseGlimmerEngine::create(ec, bi, &e);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: engine (%s): %s\n", mg_spec_mode_name(mode), st.message.c_str());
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

std::vector<int32_t> greedy(MuseGlimmerEngine& e, const std::vector<int32_t>& p, uint32_t n, bool spec,
                            MgDebugResult* res = nullptr, const std::vector<int32_t>* oracle = nullptr,
                            uint32_t force = 0xFFFFFFFFu, bool tooth = false) {
    MgDebugOptions o;
    o.greedy_tokens = n;
    o.spec = spec;
    if (oracle != nullptr) {
        o.oracle = *oracle;
        o.force_accept = force;
        o.oracle_tooth = tooth;
    }
    MgDebugResult r;
    const Status st = e.debug_forward(p, o, &r);
    if (!st.ok()) {
        std::fprintf(stderr, "FAIL: debug_forward: %s\n", st.message.c_str());
        ++g_fail;
    }
    if (res != nullptr) *res = r;
    return r.gen_tokens;
}

// ---- 4. direct mg_df_dyn_conv mode 1 check ---------------------------------------------------------------------------
void check_dyn_conv() {
    std::unique_ptr<MetalDevice> dev;
    if (!MetalDevice::create(&dev).ok()) {
        std::fprintf(stderr, "FAIL: no Metal device\n");
        ++g_fail;
        return;
    }
    CHECK_OK(load_muse_glimmer_metallib(*dev, EngineConfig{}));
    MgKernels k;
    CHECK_OK(k.init(*dev));
    std::unique_ptr<MetalCommandStream> s;
    CHECK_OK(MetalCommandStream::create(*dev, kMaxArgTableSlots, &s));
    if (!k.ready() || !s) return;
    const uint32_t rows = 6, dim = 128, K = 2, G = dim / 16, dk = 2 * K * G;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto mk = [&](uint64_t n, float scale, MetalBuffer* b) {
        CHECK_OK(dev->alloc_shared(std::max<uint64_t>(n * 2u, 256u), 256, b));
        auto* p = static_cast<uint16_t*>(b->host_ptr);
        for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(nd(rng) * scale);
    };
    MetalBuffer x, dkp, base, resid, w, y, n_out, resid2, n2;
    mk(uint64_t(rows) * dim, 0.5f, &x);
    mk(uint64_t(rows) * dk, 0.05f, &dkp);
    mk(uint64_t(2) * K * dim, 0.15f, &base);
    mk(uint64_t(rows) * dim, 1.0f, &resid);
    mk(dim, 1.0f, &w);
    mk(uint64_t(rows) * dim, 0.0f, &y);
    mk(uint64_t(rows) * dim, 0.0f, &n_out);
    mk(uint64_t(rows) * dim, 0.0f, &n2);
    CHECK_OK(dev->alloc_shared(uint64_t(rows) * dim * 2u, 256, &resid2));
    std::memcpy(resid2.host_ptr, resid.host_ptr, uint64_t(rows) * dim * 2u);
    auto run = [&](const BufferView& yv, const BufferView& rv, const BufferView& nv) {
        DynConvArgs a{};
        a.x = x.view(); a.dkp = dkp.view(); a.base = base.view(); a.resid = rv; a.norm_w = w.view(); a.y = yv;
        a.n_out = nv; a.rows = rows; a.dim = dim; a.ktaps = K; a.branch = 1; a.res_norm = true; a.eps = 1e-5f;
        CHECK_OK(s->begin_frame());
        CHECK_OK(k.df_dyn_conv(*s, a));
        uint64_t v = 0;
        CHECK_OK(s->commit(&v));
        CHECK_OK(s->wait_event(v));
    };
    run(y.view(), resid.view(), n_out.view());     // non-aliased (the drafter's ping-pong)
    run(resid2.view(), resid2.view(), n2.view());  // aliased y = resid (forbidden)
    const auto* X = static_cast<const uint16_t*>(x.host_ptr);
    const auto* DK = static_cast<const uint16_t*>(dkp.host_ptr);
    const auto* BK = static_cast<const uint16_t*>(base.host_ptr);
    const auto* RS = static_cast<const uint16_t*>(resid.host_ptr);
    const auto* W = static_cast<const uint16_t*>(w.host_ptr);
    const auto* Y = static_cast<const uint16_t*>(y.host_ptr);
    const auto* N = static_cast<const uint16_t*>(n_out.host_ptr);
    const auto* N2 = static_cast<const uint16_t*>(n2.host_ptr);
    double y_err = 0.0, n_err = 0.0, alias_diff = 0.0;
    for (uint32_t t = 0; t < rows; ++t) {
        std::vector<double> sum(dim);
        double ss = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
            double acc = 0.0;
            for (uint32_t tap = 0; tap < K; ++tap) {
                if (t < tap) continue;
                const double xv = bf16(X[(t - tap) * dim + c]);
                acc += (bf16(BK[(1 * K + tap) * dim + c]) + bf16(DK[t * dk + (1 * K + tap) * G + c / 16])) * xv;
            }
            sum[c] = acc + bf16(RS[t * dim + c]);  // UNROUNDED acc + resid
            ss += sum[c] * sum[c];
        }
        const double inv = 1.0 / std::sqrt(ss / dim + 1e-5);
        for (uint32_t c = 0; c < dim; ++c) {
            y_err = std::max(y_err, std::fabs(bf16(Y[t * dim + c]) - sum[c]) / (std::fabs(sum[c]) + 1e-3));
            const double nref = sum[c] * inv * bf16(W[c]);
            n_err = std::max(n_err, std::fabs(bf16(N[t * dim + c]) - nref) / (std::fabs(nref) + 1e-2));
            alias_diff = std::max(alias_diff, std::fabs(double(bf16(N2[t * dim + c])) - bf16(N[t * dim + c])));
        }
    }
    std::printf("  dyn_conv mode 1: y rel err %.2e, n rel err %.2e, aliased-y n_out diff %.3e\n", y_err, n_err, alias_diff);
    CHECK(y_err < 8e-3 && n_err < 1.6e-2);
    CHECK(alias_diff > 0.0);  // aliasing y with resid really corrupts the fused norm (why the drafter ping-pongs)
}

} // namespace

int main() {
    Fixture fx;
    if (!make_fixture("dflash", &fx)) return 1;
    const fs::path gd = fx.dir / "golden";
    const std::vector<int32_t> prompt = read_bin<int32_t>(gd / "prompt_ids.i32");
    const auto o_taps = read_bin<double>(gd / "target_taps.f64");
    const auto o_fc = read_bin<double>(gd / "dflash_fc_out.f64");
    const auto o_lx = read_bin<double>(gd / "dflash_layer_out.f64");
    const auto o_hid = read_bin<double>(gd / "dflash_hidden.f64");
    const auto o_lg = read_bin<double>(gd / "dflash_logits.f64");
    const auto o_ids = read_bin<int32_t>(gd / "dflash_draft_ids.i32");
    const auto o_probs = read_bin<double>(gd / "dflash_draft_probs.f64");
    const auto o_embed_raw = read_bin<double>(gd / "target_embed_raw.f64");
    const auto o_embed_norm = read_bin<double>(gd / "target_embed_normed.f64");

    auto edf = make_engine(fx, SpecMode::DFlash2, true);
    if (!edf) return 1;
    CHECK(edf->drafter_loaded() && edf->effective_spec_mode() == SpecMode::DFlash2);
    CHECK(!edf->fast_verify_enabled());  // strict_rows_exact forces strict GEMV verify
    const MgConfig& c = edf->config();
    const uint32_t H = c.hidden, V = c.vocab, P = static_cast<uint32_t>(prompt.size());
    // drafter config straight from the bundle header
    {
        BundleInfo di;
        CHECK_OK(peek_bundle_info((fx.dir / "assistant.dynamo").string(), &di));
        MgDraftConfig d;
        CHECK_OK(parse_mg_draft_config(di.json_meta, &d));
        CHECK(d.layers == 2 && d.block_size == 16 && d.num_taps == 2 && d.taps[0] == 0 && d.taps[1] == 2);
        CHECK(d.conv_k == 2 && d.conv_group == 16 && d.sel_rank == 32 && d.sel_topk == 16 && d.mask_id == 507);
        CHECK(d.window == 8 && !d.is_causal && d.hq == 4 && d.hkv == 2);
        CHECK_OK(validate_mg_draft_pair(c, d));
    }

    // ---- 1. target taps --------------------------------------------------------------------------------------------
    {
        MgDebugOptions o;
        o.collect_layers = true;
        MgDebugResult r;
        CHECK_OK(edf->debug_forward(prompt, o, &r));
        CHECK(r.taps.size() == size_t(2) * P * H);
        if (r.taps.size() == size_t(2) * P * H) {
            for (uint32_t t = 0; t < 2; ++t) {
                std::vector<double> ref(size_t(P) * H);
                for (uint32_t p = 0; p < P; ++p) {
                    for (uint32_t d = 0; d < H; ++d) ref[size_t(p) * H + d] = o_taps[(size_t(p) * 2 + t) * H + d];
                }
                const double e = rel_l2_bf(ref.data(), r.taps.data() + size_t(t) * P * H, size_t(P) * H);
                std::printf("  tap %u rel_l2 = %.3e\n", t, e);
                CHECK(e < 0.03);
            }
        }
    }

    // ---- 2./3. block draft vs oracle --------------------------------------------------------------------------------
    MgDraftDebug dd;
    const uint32_t anchor_pos = P - 1u;
    const std::vector<int32_t> ctx(prompt.begin(), prompt.begin() + anchor_pos);
    CHECK_OK(edf->debug_draft(ctx, prompt[anchor_pos], &dd));
    const uint32_t B = 16, K = 15, Ld = 2;
    CHECK(dd.fc_out.size() == size_t(anchor_pos) * H && dd.layer_x.size() == size_t(Ld) * B * H);
    CHECK(dd.hidden.size() == size_t(B) * H && dd.logits.size() == size_t(K) * V && dd.picks.size() == K);
    if (g_fail == 0) {
        // raw vs normed embedding magnitudes: the layer-0 match below can only hold with the RAW embedding
        double nr = 0.0, nn = 0.0;
        for (uint32_t d = 0; d < H; ++d) {
            nr += o_embed_raw[size_t(anchor_pos) * H + d] * o_embed_raw[size_t(anchor_pos) * H + d];
            nn += o_embed_norm[size_t(anchor_pos) * H + d] * o_embed_norm[size_t(anchor_pos) * H + d];
        }
        CHECK(std::sqrt(nn) > 10.0 * std::sqrt(nr));
        const double e_fc = rel_l2_bf(o_fc.data(), dd.fc_out.data(), size_t(anchor_pos) * H);
        const double e_l0 = rel_l2_bf(o_lx.data(), dd.layer_x.data(), size_t(B) * H);
        const double e_l1 = rel_l2_bf(o_lx.data() + size_t(B) * H, dd.layer_x.data() + size_t(B) * H, size_t(B) * H);
        const double e_h = rel_l2_bf(o_hid.data(), dd.hidden.data(), size_t(B) * H);
        double num = 0.0, den = 0.0, la = 0.0;
        for (size_t i = 0; i < o_lg.size(); ++i) {
            num += (dd.logits[i] - o_lg[i]) * (dd.logits[i] - o_lg[i]);
            den += o_lg[i] * o_lg[i];
            la = std::max(la, std::fabs(dd.logits[i] - o_lg[i]));
        }
        const double e_lg = std::sqrt(num / den);
        std::printf("  drafter rel_l2: fc_out %.3e layer0 %.3e layer1 %.3e hidden %.3e logits %.3e (max_abs %.3e)\n",
                    e_fc, e_l0, e_l1, e_h, e_lg, la);
        CHECK(e_fc < 0.03 && e_l0 < 0.03 && e_l1 < 0.03 && e_h < 0.03 && e_lg < 0.04);
        // per-row non-causal window: row 15 must match too (its context window starts 15 rows later than row 0's)
        const double e_r15 = rel_l2_bf(o_lx.data() + size_t(B) * H + size_t(15) * H,
                                       dd.layer_x.data() + size_t(B) * H + size_t(15) * H, H);
        CHECK(e_r15 < 0.05);

        // candidates: engine ids carry oracle values within the top-16 band; cand = softcap(raw * mult)
        const double mult = c.out_mult, cap = c.softcap;
        double cand_err = 0.0;
        uint32_t band_bad = 0;
        for (uint32_t s = 0; s < K; ++s) {
            const double* row = o_lg.data() + size_t(s) * V;
            std::vector<double> sorted(row, row + V);
            std::sort(sorted.begin(), sorted.end(), std::greater<double>());
            for (uint32_t j = 0; j < kTopK; ++j) {
                const int32_t id = dd.top_ids[s * kTopK + j];
                if (id < 0 || static_cast<uint32_t>(id) >= V) {
                    ++band_bad;
                    continue;
                }
                if (row[id] < sorted[kTopK - 1] - 2.0 * la) ++band_bad;
                const double raw_engine = dd.logits[size_t(s) * V + id];
                cand_err = std::max(cand_err, std::fabs(dd.top_vals[s * kTopK + j] - cap * std::tanh(raw_engine * mult / cap)));
            }
        }
        std::printf("  top-16: %u out-of-band ids, cand (softcap(raw*mult)) err %.2e\n", band_bad, cand_err);
        CHECK(band_bad == 0 && cand_err < 1e-5);

        // selector recomputed on the CPU from the bundle codebooks + the engine's hidden rows
        BundleLoadOptions lo{};
        lo.wire_weights_on_start = false;
        std::unique_ptr<BundleMmap> abm;
        CHECK_OK(BundleMmap::load((fx.dir / "assistant.dynamo").string(), nullptr, lo, &abm));
        if (abm) {
            const auto* hp_w = static_cast<const uint16_t*>(abm->find_tensor("candidate_selector.hidden_projection.weight")->data.host_ptr);
            const auto* pred = static_cast<const uint16_t*>(abm->find_tensor("candidate_selector.predecessor_codebook")->data.host_ptr);
            const auto* succ = static_cast<const uint16_t*>(abm->find_tensor("candidate_selector.successor_codebook")->data.host_ptr);
            const uint32_t Rk = 32;
            int32_t prev = prompt[anchor_pos];
            double sel_err = 0.0, alt_err = 0.0, prob_err = 0.0;
            uint32_t pick_bad = 0, oracle_bad = 0;
            for (uint32_t s = 0; s < K; ++s) {
                std::vector<double> hp(Rk), ph(Rk);
                for (uint32_t r = 0; r < Rk; ++r) {
                    double a = 0.0;
                    for (uint32_t d = 0; d < H; ++d) a += double(bf16(dd.hidden[size_t(s + 1) * H + d])) * bf16(hp_w[size_t(r) * H + d]);
                    hp[r] = a;
                    ph[r] = double(bf16(pred[size_t(prev) * Rk + r])) * hp[r];
                }
                int32_t best = -1;
                double bv = 0.0;
                std::vector<double> selv(kTopK);
                for (uint32_t j = 0; j < kTopK; ++j) {
                    const int32_t id = dd.top_ids[s * kTopK + j];
                    double dsum = 0.0;
                    for (uint32_t r = 0; r < Rk; ++r) dsum += double(bf16(succ[size_t(id) * Rk + r])) * ph[r];
                    const double cand = dd.top_vals[s * kTopK + j];
                    selv[j] = cand + dsum;                                       // stator: softcap(cand*mult) + d
                    const double raw = dd.logits[size_t(s) * V + id];
                    const double alt = cap * std::tanh((raw * mult + dsum) / cap);  // the other order
                    sel_err = std::max(sel_err, std::fabs(selv[j] - dd.sel[s * kTopK + j]));
                    alt_err = std::max(alt_err, std::fabs(alt - dd.sel[s * kTopK + j]));
                    if (best < 0 || selv[j] > bv || (selv[j] == bv && id < best)) {
                        best = id;
                        bv = selv[j];
                    }
                }
                pick_bad += best != dd.picks[s] ? 1u : 0u;
                oracle_bad += dd.picks[s] != o_ids[s] ? 1u : 0u;
                double mx = -1e300, z = 0.0, pp = 0.0;
                for (double v : selv) mx = std::max(mx, v);
                for (uint32_t j = 0; j < kTopK; ++j) {
                    z += std::exp(selv[j] - mx);
                    if (dd.top_ids[s * kTopK + j] == dd.picks[s]) pp = std::exp(selv[j] - mx);
                }
                prob_err = std::max(prob_err, std::fabs(pp / z - o_probs[s]));
                prev = dd.picks[s];
            }
            std::printf("  selector: cpu err %.2e, other-order err %.2e, pick mismatches cpu %u oracle %u, prob err %.3e\n",
                        sel_err, alt_err, pick_bad, oracle_bad, prob_err);
            CHECK(sel_err < 1e-4);
            CHECK(alt_err > sel_err);  // the engine follows softcap(cand * mult) + d, not softcap(cand * mult + d)
            CHECK(pick_bad == 0 && oracle_bad == 0);
            CHECK(prob_err < 0.02);
        }
    }

    // ---- 4. dyn_conv mode 1 (non-aliased) ----------------------------------------------------------------------------
    check_dyn_conv();

    // ---- 5. strict T = 0 parity: off == dflash2 == suffix+dflash2 ----------------------------------------------------
    {
        auto eoff = make_engine(fx, SpecMode::Off, true);
        auto esd = make_engine(fx, SpecMode::SuffixDFlash2, true);
        if (eoff && esd) {
            std::vector<std::vector<int32_t>> prompts = {prompt, random_ids(40, V, 3), random_ids(5, V, 4)};
            // repetitive prompt: the suffix automaton must fire. The random-weight tiny target does not continue an
            // arbitrary motif (its first greedy token after motif x 4 breaks the match and its own continuations
            // never repeat a 4-gram), so make the motif self-consistent: motif[0] := the greedy token after
            // motif x 4, iterated to a fixed point. Then (motif[9..11], first) already occurs in the prompt and the
            // first spec step has a ~37-token suffix match.
            std::vector<int32_t> rep;
            bool rep_fixed = false;
            for (uint32_t seed = 9; seed < 17 && !rep_fixed; ++seed) {
                std::vector<int32_t> motif = random_ids(12, V, seed);
                for (int it = 0; it < 8 && !rep_fixed; ++it) {
                    rep.clear();
                    for (int i = 0; i < 4; ++i) rep.insert(rep.end(), motif.begin(), motif.end());
                    const auto f = greedy(*eoff, rep, 1, false);
                    if (f.empty()) break;
                    rep_fixed = f[0] == motif[0];
                    motif[0] = f[0];
                }
            }
            CHECK(rep_fixed);  // fixture precondition: the target's own continuation of `rep` repeats the motif
            prompts.push_back(rep);
            const uint32_t N = 40;
            uint32_t bad = 0;
            edf->debug_set_early_reject(true);  // opt-in: the parity loop below runs with subtree pruning on
            esd->debug_set_early_reject(true);
            edf->debug_reset_counters();
            esd->debug_reset_counters();
            for (const auto& p : prompts) {
                const auto t_off = greedy(*eoff, p, N, false);
                MgDebugResult r_df, r_sd;
                const auto t_df = greedy(*edf, p, N, true, &r_df);
                const auto t_sd = greedy(*esd, p, N, true, &r_sd);
                bad += (t_off != t_df) + (t_off != t_sd);
                CHECK(t_off.size() == N);
                // oracle-forced acceptance: full accept, partial accepts, #2 tooth accepts
                for (uint32_t f : {0u, 1u, 3u, 7u, 15u}) {
                    for (int tooth = 0; tooth < 2; ++tooth) {
                        MgDebugResult ro;
                        const auto t_or = greedy(*edf, p, N, true, &ro, &t_off, f, tooth != 0);
                        bad += t_or != t_off;
                        if (f >= 3u) CHECK(ro.spec_accepted > 0);
                        if (tooth != 0 && f < 15u) CHECK(ro.tooth_accepts > 0);
                        if (f == 15u) CHECK(ro.max_verify_rows >= 16 && ro.max_verify_rows <= 32);
                    }
                }
            }
            const MgCounters kc = esd->debug_counters();
            std::printf("  parity: %u mismatching sequences; suffix steps %llu dflash steps %llu accepted %llu/%llu\n", bad,
                        static_cast<unsigned long long>(kc.suffix_steps), static_cast<unsigned long long>(kc.dflash_steps),
                        static_cast<unsigned long long>(kc.spec_accepted), static_cast<unsigned long long>(kc.spec_drafted));
            CHECK(bad == 0);
            CHECK(kc.suffix_steps > 0 && kc.dflash_steps > 0);
            const MgCounters kd = edf->debug_counters();
            CHECK(kd.tooth_accepts > 0 && kd.kv_fixups > 0 && kd.strict_verify_frames > 0 && kd.fast_verify_frames == 0);

            // Early rejection (enabled above) actually pruned rows, and pruning off gives the same tokens.
            CHECK(kd.early_reject_steps > 0 && kd.early_reject_rows_saved > 0);
            std::printf("  early reject: %llu lm_head rows skipped in %llu verify steps\n",
                        static_cast<unsigned long long>(kd.early_reject_rows_saved),
                        static_cast<unsigned long long>(kd.early_reject_steps));
            edf->debug_set_early_reject(false);
            edf->debug_reset_counters();
            for (const auto& p : prompts) CHECK(greedy(*edf, p, N, true) == greedy(*eoff, p, N, false));
            CHECK(edf->debug_counters().early_reject_rows_saved == 0);
            edf->debug_set_early_reject(true);

            // Fast-Verify (non-strict): runs the NAX verify GEMMs for R >= 4 (bitwise parity is only promised strict)
            auto efv = make_engine(fx, SpecMode::DFlash2, false);
            if (efv) {
                const auto t_off = greedy(*eoff, prompts[1], N, false);
                const auto t_fv = greedy(*efv, prompts[1], N, true, nullptr, &t_off, 15u, false);
                uint32_t agree = 0;
                for (size_t i = 0; i < std::min(t_off.size(), t_fv.size()); ++i) agree += t_off[i] == t_fv[i];
                const MgCounters kf = efv->debug_counters();
                std::printf("  fast-verify: %u/%zu tokens agree with off; NAX verify frames %llu\n", agree, t_off.size(),
                            static_cast<unsigned long long>(kf.fast_verify_frames));
                CHECK(t_fv.size() == N);
                if (efv->fast_verify_enabled()) CHECK(kf.fast_verify_frames > 0);
            }

            // serving: greedy spec == off; seeded Mode B reproducible
            const auto ref = greedy(*eoff, prompts[0], 12, false);
            CHECK_OK(edf->start());
            std::mutex mu;
            std::condition_variable cv;
            auto run = [&](const SamplingParams& sp, std::vector<int32_t>* out) {
                FinishReason f = FinishReason::None;
                GenerationRequest rq;
                rq.prompt_tokens = prompts[0];
                rq.sampling = sp;
                CHECK_OK(edf->submit(rq, [&](const TokenStreamEvent& ev) {
                    std::lock_guard<std::mutex> lk(mu);
                    out->insert(out->end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        f = ev.finish_reason;
                        cv.notify_all();
                    }
                }));
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::seconds(60), [&] { return f != FinishReason::None; });
                return f;
            };
            SamplingParams g;
            g.max_tokens = 12;
            g.ignore_eos = true;
            std::vector<int32_t> sv;
            CHECK(run(g, &sv) == FinishReason::Length);
            CHECK(sv == ref);
            SamplingParams t = g;
            t.temperature = 0.7f;
            t.top_k = 40;
            t.seed = 77;
            t.has_seed = true;
            std::vector<int32_t> a1, a2;
            CHECK(run(t, &a1) == FinishReason::Length);
            CHECK(run(t, &a2) == FinishReason::Length);
            CHECK(a1.size() == 12 && a1 == a2);
            const PrometheusSnapshot ms = edf->metrics_snapshot();
            CHECK(ms.spec_enabled && ms.spec_drafts_total > 0 && ms.dflash2_draft_tokens_tot > 0);
            CHECK(edf->server_info().spec_mode == "dflash2");
            edf->stop();
        }
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "test_mg_dflash: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_mg_dflash: all checks passed\n");
    return 0;
}

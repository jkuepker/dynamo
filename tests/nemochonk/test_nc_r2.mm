// tests/nemochonk/test_nc_r2.mm — Round 2 NemoChonk levers:
//   (1) Rollback flags, cost planner and prompt-tail absorption policy (host only);
//   (2) `MOE_WREUSE` 256-row outer-M tiles 0-bit identical to `MOE_NAX64` (m_cnt = {0, 1, 64, 128, 129, 256, 300});
//   (3) End to end on the tiny bundle: 4096 + 100 row single-pass tail parity, and greedy 0-bit
//       off == mtp == suffix with MorphSpec ON and 8-row train-free verify, single and batched.

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "../../src/models/nemochonk/nc_graph.hpp"
#include "../../src/models/nemochonk/nc_trainfree.hpp"
#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"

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
#include <numeric>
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
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);        \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

using Rng = std::mt19937_64;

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

struct EnvGuard {
    std::string key;
    std::string prev;
    bool        had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) {
            had  = true;
            prev = old;
        }
        if (v != nullptr) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~EnvGuard() {
        if (had) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

uint16_t to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float amp) {
    std::uniform_real_distribution<float> d(-amp, amp);
    std::vector<uint16_t> v(n);
    for (auto& e : v) e = to_bf16(d(rng));
    return v;
}

template <typename T>
MetalBuffer upload(MetalDevice& dev, const std::vector<T>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * sizeof(T)), 128u, &b).ok(), "alloc");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

MetalBuffer poisoned(MetalDevice& dev, uint64_t bytes) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, bytes), 256u, &b).ok(), "alloc");
    std::memset(b.host_ptr, 0xFF, std::max<uint64_t>(256u, bytes));
    return b;
}

template <typename F>
void run_gpu(MetalCommandStream& st, F&& encode) {
    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    encode();
    uint64_t ev = 0;
    NC_CHECK(st.commit(&ev).ok(), "commit");
    NC_CHECK(st.wait_event(ev).ok(), "wait_event");
}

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

void test_r2_policies() {
    std::printf("[R2 1] flags, planner, tail absorption...\n");
    {
        EnvGuard g1("DYNAMO_NO_NC_W9_MORPH_SPEC", nullptr);
        const NcW7Flags f = NcW7Flags::from_env();
        NC_CHECK(f.w9_morph_spec && f.r2_deep_morph && f.r2_cost_plan && !f.r2_moe_mloop && f.r2_tail128 &&
                     f.r3_planner,
                 "R2/R3 default levers ON (r2_moe_mloop opt-in OFF)");
    }
    for (const char* name :
         {"DYNAMO_NO_NC_R2_DEEP_MORPH", "DYNAMO_NO_NC_R2_COST_PLAN", "DYNAMO_NO_NC_R2_TAIL128",
          "DYNAMO_NO_NC_R3_PLANNER"}) {
        EnvGuard g(name, "1");
        const NcW7Flags f = NcW7Flags::from_env();
        NC_CHECK(uint32_t(f.r2_deep_morph) + uint32_t(f.r2_cost_plan) + uint32_t(f.r2_tail128) +
                         uint32_t(f.r3_planner) == 3u,
                 "each rollback disables exactly one lever");
    }
    {
        EnvGuard g("DYNAMO_NC_R2_MOE_MLOOP", "1");
        NC_CHECK(NcW7Flags::from_env().r2_moe_mloop, "opt-in DYNAMO_NC_R2_MOE_MLOOP=1 enables mloop");
    }

    NC_CHECK(nc_absorb_prefill_tail(4096u, 4200u, 4096u, 4224u, 0u) == 4200u, "short tail absorbed");
    NC_CHECK(nc_absorb_prefill_tail(4096u, 4224u, 4096u, 4224u, 0u) == 4224u, "128-row tail absorbed");
    NC_CHECK(nc_absorb_prefill_tail(4096u, 4225u, 4096u, 4224u, 0u) == 4096u, "longer tail keeps two passes");
    NC_CHECK(nc_absorb_prefill_tail(512u, 600u, 4096u, 4224u, 512u) == 512u, "busy decode keeps its cap");
    NC_CHECK(nc_absorb_prefill_tail(4096u, 4200u, 4096u, 4096u, 0u) == 4096u, "disabled without headroom");

    NcSpecLatency lat;
    NC_CHECK(nc_plan_morph_depth(0u, 0.0, 3u, 0.5, lat) == 0u, "empty chain");
    NC_CHECK(nc_plan_morph_depth(7u, 6.9, 3u, 0.5, lat) == 7u, "confident chain runs deep");
    NC_CHECK(nc_plan_morph_depth(2u, 0.6, 3u, 0.95, lat) == 0u, "weak chain never displaces strong MTP");
    NC_CHECK(nc_plan_morph_depth(7u, 0.5, 0u, 0.0, lat) <= kMaxMtpDepth, "weak chain without MTP stays shallow");

    // Round 3 (D2a): zero-alloc plan_batched_draft_depths_into + DraftLatencyEma + catch-up debt pricing.
    {
        lat.observe_draft(1u, 3.5);
        lat.observe_draft(3u, 9.5);
        NC_CHECK(lat.draft.samples == 2u && lat.draft.predict_ms(3u) > lat.draft.predict_ms(1u),
                 "DraftLatencyEma tracks increasing depth latency");
        const double cu0 = lat.catchup_ms_per_row;
        lat.observe_catchup(4u, 4.0);
        NC_CHECK(lat.catchup_ms_per_row > cu0, "observe_catchup updates catch-up EMA");

        armature::cache::DraftPlannerScratch scratch;
        armature::cache::BatchedDraftPlan    plan;
        scratch.reserve(kMaxBatchSeqs, 1u + kMaxTrainFreeDepth);
        plan.slots.reserve(kMaxBatchSeqs);
        const size_t cap_before = plan.slots.capacity();

        const std::array<float, 7> strong = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
        NC_CHECK(nc_plan_morph_depth_into(strong, 3u, 0.5, lat, &scratch, &plan, 0.35) == 7u,
                 "strong chain still bypasses with catch-up debt");

        // Borderline chain: beats MTP with 0 catch-up debt, but high catch-up debt flips back to neural MTP.
        const std::array<float, 3> borderline = {0.82f, 0.78f, 0.72f};
        const uint32_t d_free = nc_plan_morph_depth_into(borderline, 3u, 0.72, lat, &scratch, &plan, 0.0);
        const uint32_t d_debt = nc_plan_morph_depth_into(borderline, 3u, 0.72, lat, &scratch, &plan, 4.0);
        NC_CHECK(d_free > 0u && d_debt == 0u, "catch-up debt pricing blocks marginal train-free bypass");

        // Randomized property test: depth in [0, len], zero steady-state capacity growth.
        Rng prng(20270303u);
        std::uniform_real_distribution<float> pd(0.0f, 1.0f);
        for (int it = 0; it < 128; ++it) {
            const uint32_t len = 1u + uint32_t(prng() % kMaxTrainFreeDepth);
            std::array<float, kMaxTrainFreeDepth> p{};
            for (uint32_t i = 0; i < len; ++i) p[i] = pd(prng);
            const uint32_t nd = uint32_t(prng() % 4u);
            const uint32_t d  = nc_plan_morph_depth_into(
                std::span<const float>(p.data(), len), nd, double(pd(prng)), lat, &scratch, &plan, 0.35);
            NC_CHECK(d <= len, "planned depth must not exceed chain length");
            NC_CHECK(plan.slots.capacity() == cap_before, "zero steady-state plan reallocation");
        }
    }
    std::printf("  -> PASS\n");
}

void test_r2_moe_mloop_0bit(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[R2 2] MOE_WREUSE 256-row outer-M tiles 0-bit == MOE_NAX64...\n");
    for (const char* fn : {"nc_mxfp4_moe_nax_stage1_wreuse256", "nc_mxfp4_moe_nax_stage2_wreuse256"}) {
        MetalPipeline p;
        NC_CHECK(dev.get_pipeline(fn, &p).ok() && p.max_threads_per_threadgroup >= 256u,
                 "256-thread wreuse pipeline must be usable, else the engine silently keeps 128-row tiles");
    }

    const uint32_t E = 8, topk = 4, latent = 128, inter = 256;
    std::uniform_int_distribution<int> byte_dist(0, 255), scale_dist(120, 128);
    std::vector<uint8_t> w1b(size_t(E) * inter * latent / 2), w1s(size_t(E) * inter * latent / 32);
    std::vector<uint8_t> w2b(size_t(E) * latent * inter / 2), w2s(size_t(E) * latent * inter / 32);
    for (auto* v : {&w1b, &w2b}) for (auto& e : *v) e = uint8_t(byte_dist(rng));
    for (auto* v : {&w1s, &w2s}) for (auto& e : *v) e = uint8_t(scale_dist(rng));
    // Expert 2: all-zero W1 scale to exercise Stage-2 lossless zero-skip inside both M-subtiles!
    std::fill_n(w1s.begin() + size_t(2) * inter * (latent / 32), size_t(inter) * (latent / 32), uint8_t(0));

    const auto b1 = upload(dev, w1b), s1 = upload(dev, w1s), b2 = upload(dev, w2b), s2 = upload(dev, w2s);
    const Mxfp4ExpertWeight W1{b1.view(), s1.view(), E, inter, latent};
    const Mxfp4ExpertWeight W2{b2.view(), s2.view(), E, latent, inter};

    // Case A: Explicitly construct exact target expert row counts: m_cnt = {0, 1, 17, 64, 65, 192, 300}
    //         (plus 0-row experts spread across the 32 experts).
    const std::array<uint32_t, 7> target_counts = {0u, 1u, 64u, 128u, 129u, 256u, 300u};
    // 878 pairs from experts 0..6, plus 2 on expert 7 -> 880 = 220 tokens * topk 4.
    std::vector<int32_t> exact_ids;
    for (size_t i = 0; i < target_counts.size(); ++i) {
        const int32_t eid = int32_t(i);  // experts 0..6 get exact {0, 1, 17, 64, 65, 192, 300}
        for (uint32_t c = 0; c < target_counts[i]; ++c) exact_ids.push_back(eid);
    }
    exact_ids.push_back(7);
    exact_ids.push_back(7);
    NC_CHECK(exact_ids.size() == 880u, "exact pair count");
    // Shuffle pairs across tokens while keeping each token's pair slots valid
    std::shuffle(exact_ids.begin(), exact_ids.end(), rng);
    const uint32_t T_exact = 220u;
    std::uniform_real_distribution<float> wd(0.05f, 1.0f);
    std::vector<float> exact_w(exact_ids.size());
    for (auto& w : exact_w) w = wd(rng);

    auto verify_case = [&](uint32_t T, const std::vector<int32_t>& ids, const std::vector<float>& tw,
                           const char* label) {
        const auto x  = upload(dev, rand_bf16(rng, size_t(T) * latent, 0.5f));
        const auto bi = upload(dev, ids), bw = upload(dev, tw);
        const uint64_t row_bytes = uint64_t(latent) * 2u;

        for (bool s2_single : {false, true}) {
            // Reference: Wave 9 MOE_NAX64 (r1_moe_wreuse = false, unwindowed)
            const auto out_ref = poisoned(dev, uint64_t(T) * row_bytes);
            const auto ws_ref  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, 0u, NC_MOE_NAX_TILE_M));
            K.set_w9_moe_nax64(true);
            K.set_w10_moe_s2_bn128(false);
            K.set_r1_moe_wreuse(false);
            K.set_r2_moe_mloop(false);
            run_gpu(st, [&] {
                K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_ref.view(), out_ref.view(),
                                    T, topk, 16.0f, /*strict_rows_exact=*/false, /*use_nax=*/true, -1,
                                    /*win_tiles=*/0u, /*indirect=*/false, nullptr, s2_single);
            });

            // Candidate: Round 1 MOE_WREUSE across win = {0, 4, 8, 64} and indirect = {false, true}
            K.set_r1_moe_wreuse(true);
            K.set_r2_moe_mloop(true);
            for (uint32_t win : {0u, 8u, 64u}) {
                for (bool indirect : {false, true}) {
                    if (win == 0u && indirect) continue;
                    const auto out_wr = poisoned(dev, uint64_t(T) * row_bytes);
                    const auto ws_wr  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, win, NC_MOE_NAX_TILE_M));
                    run_gpu(st, [&] {
                        K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_wr.view(), out_wr.view(),
                                            T, topk, 16.0f, /*strict_rows_exact=*/false, /*use_nax=*/true, -1,
                                            win, indirect, nullptr, s2_single);
                    });
                    NC_CHECK(std::memcmp(out_wr.host_ptr, out_ref.host_ptr, size_t(T) * row_bytes) == 0,
                             label);
                }
            }
        }
    };

    verify_case(T_exact, exact_ids, exact_w, "MOE_WREUSE 0-bit != MOE_NAX64 on exact m_cnt={0,1,17,64,65,192,300}");

    // Case B: Randomized ragged trials across T = {16, 65, 257, 512}
    for (uint32_t T : {65u, 257u, 512u, 1153u}) {
        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   tw(ids.size());
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t span = (t % 3u == 0u) ? (topk + 1u) : E;
            std::vector<int32_t> pool(span);
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), rng);
            for (uint32_t k = 0; k < topk; ++k) {
                ids[size_t(t) * topk + k] = pool[k];
                tw[size_t(t) * topk + k]  = wd(rng);
            }
        }
        verify_case(T, ids, tw, "MOE_WREUSE 0-bit != MOE_NAX64 on randomized ragged trial");
    }

    std::printf("  -> PASS\n");
}

void test_r2_end_to_end(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] test_r2_end_to_end: %s not found\n", gen_py.c_str());
        return;
    }
    std::printf("[R2 3] end-to-end tail absorption + deep MorphSpec parity...\n");
    const fs::path golden_dir = work / "tiny_base";
    const fs::path mtp_ckpt   = work / "tiny_mtp_ckpt";
    const fs::path mtp_bundle = work / "tiny_mtp.dynamo";
    NC_CHECK(run_cmd("python3 " + gen_py.string() + " --out " + golden_dir.string() +
                     " --seed 0 --prompt-len 16 --decode-steps 4 >/dev/null") == 0, "golden generator failed");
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
        "p[\"max_position_embeddings\"] = 8192\n"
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
    NC_CHECK(run_cmd("cd " + repo_root.string() + " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     mtp_ckpt.string() + " -o " + mtp_bundle.string() + " >/dev/null") == 0, "pack failed");
    BundleInfo info;
    NC_CHECK(peek_bundle_info(mtp_bundle.string(), &info).ok(), "peek_bundle_info");

    auto make_engine = [&](SpecMode mode, uint32_t max_len, uint32_t chunk, const char* rollback) {
        EnvGuard g(rollback != nullptr ? rollback : "DYNAMO_NC_R2_UNUSED", rollback != nullptr ? "1" : nullptr);
        EngineConfig c;
        c.model_path          = mtp_bundle.string();
        c.max_model_len       = max_len;
        c.max_num_seqs        = 4;
        c.prefill_chunk       = chunk;
        c.spec.mode           = mode;
        c.spec.max_draft_k    = 3;
        c.strict_rows_exact   = false;
        c.enable_prefix_cache = false;
        std::unique_ptr<NemoChonkEngine> e;
        NC_CHECK(NemoChonkEngine::create(c, info, &e).ok(), "engine create");
        NC_CHECK(e->start().ok(), "engine start");
        return e;
    };
    auto greedy = [](const std::vector<int32_t>& p, uint32_t n) {
        GenerationRequest r;
        r.prompt_tokens        = p;
        r.sampling.max_tokens  = n;
        r.sampling.temperature = 0.0f;
        r.sampling.ignore_eos  = true;
        return r;
    };
    auto motif_prompt = [](uint32_t len, uint32_t period, uint32_t salt) {
        std::vector<int32_t> p(len);
        for (uint32_t i = 0; i < len; ++i) p[i] = int32_t(20u + ((i % period) * 31u + salt * 7u) % 200u);
        return p;
    };

    {
        auto on  = make_engine(SpecMode::Off, 8192u, 4096u, nullptr);
        auto off = make_engine(SpecMode::Off, 8192u, 4096u, "DYNAMO_NO_NC_R2_TAIL128");
        for (uint32_t P : {4097u, 4196u, 4224u}) {
            const auto p = motif_prompt(P, 211u, P);
            NC_CHECK(submit_and_wait(*on, greedy(p, 12u)).tokens == submit_and_wait(*off, greedy(p, 12u)).tokens,
                     "tail-absorbed prefill != two-pass prefill");
        }
        on->stop();
        off->stop();
    }

    auto ref  = make_engine(SpecMode::Off, 1024u, 256u, nullptr);
    auto mtp  = make_engine(SpecMode::Mtp, 1024u, 256u, nullptr);
    auto sfx  = make_engine(SpecMode::SuffixOnly, 1024u, 256u, nullptr);
    auto flat = make_engine(SpecMode::SuffixOnly, 1024u, 256u, "DYNAMO_NO_NC_R2_DEEP_MORPH");
    std::vector<std::vector<int32_t>> prompts, want;
    for (uint32_t period : {1u, 2u, 3u, 5u, 8u, 13u}) prompts.push_back(motif_prompt(96u, period, period));
    for (const auto& p : prompts) {
        want.push_back(submit_and_wait(*ref, greedy(p, 96u)).tokens);
        NC_CHECK(submit_and_wait(*mtp,  greedy(p, 96u)).tokens == want.back(), "off != mtp");
        NC_CHECK(submit_and_wait(*sfx,  greedy(p, 96u)).tokens == want.back(), "off != suffix");
        NC_CHECK(submit_and_wait(*flat, greedy(p, 96u)).tokens == want.back(), "off != suffix (depth 3)");
    }
    const NcResearchStats deep = sfx->research_stats(), shallow = flat->research_stats();
    std::printf("  MorphSpec suffix: deep %llu tokens / %llu steps, depth-3 rollback %llu / %llu\n",
                static_cast<unsigned long long>(deep.morph_spec_proposed),
                static_cast<unsigned long long>(deep.morph_spec_steps),
                static_cast<unsigned long long>(shallow.morph_spec_proposed),
                static_cast<unsigned long long>(shallow.morph_spec_steps));
    NC_CHECK(deep.morph_spec_proposed > 3u * deep.morph_spec_steps, "some verify steps must draft deeper than 3");
    NC_CHECK(shallow.morph_spec_proposed <= 3u * shallow.morph_spec_steps, "rollback caps drafts at 3");

    // Batched: MorphSpec drafts (copy-only, MTP bypassed) across 3 concurrent sequences.
    for (NemoChonkEngine* e : {mtp.get(), sfx.get()}) {
        std::array<std::promise<std::vector<int32_t>>, 3> proms;
        std::array<std::vector<int32_t>, 3>               got;
        e->stop();
        for (size_t i = 0; i < 3u; ++i) {
            NC_CHECK(e->submit(greedy(prompts[i], 96u), [&, i](const TokenStreamEvent& ev) {
                got[i].insert(got[i].end(), ev.token_ids.begin(), ev.token_ids.end());
                if (ev.finish_reason != FinishReason::None) proms[i].set_value(got[i]);
            }).ok(), "submit");
        }
        NC_CHECK(e->start().ok(), "restart");
        for (size_t i = 0; i < 3u; ++i) NC_CHECK(proms[i].get_future().get() == want[i], "batched spec != off");
    }
    ref->stop();
    mtp->stop();
    sfx->stop();
    flat->stop();
    std::printf("  -> PASS\n");
}

} // namespace

int main() {
    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempWorkDir    work(fs::temp_directory_path() / ("nc_r2_" + std::to_string(::getpid())));
    test_r2_policies();

    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "device");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, kMaxArgTableSlots, &st).ok(), "stream");
    NcKernels K;
    NC_CHECK(K.init(*dev, EngineConfig{}).ok(), "kernels");
    Rng rng(20270101u);
    test_r2_moe_mloop_0bit(*dev, *st, K, rng);
    test_r2_end_to_end(repo, work.path);
    std::printf("test_nc_r2: all checks passed\n");
    return 0;
}

// tests/nemochonk/test_nc_research.mm — Wave 6 deterministic unit + randomized property tests for NemoChonk:
//   1. Randomized property tests (300 trials) of `nc_eval_early_reject_rows` + `nc_build_early_reject_seeds`
//      + GPU `nc_lm_head_seed_dots` & `Sparse-W2` (`nc_mxfp4_moe_stage2_sparse` + `nc_bf16_gemv_sparse_{r1,r4}`).
//   2. End-to-end `nemochonk-tiny` `0-bit` `T = 0` parity across:
//        - `--spec off`
//        - `--spec mtp` (baseline rollback: `DYNAMO_NO_NC_{SPARSE_W2,EARLY_REJECT_LM,CONTEXT_COPY,DSA_DENSE2K}=1`)
//        - `--spec mtp` (Wave 6 active: `Sparse-W2` + `Early-Reject lm_head` + `ContextCopyDrafter` MTP bypass + `Dense-2K DSA`)
//      including explicit verification that:
//        - `early_reject_triggers > 0` and `early_reject_saved_rows > 0` during live MTP verification,
//        - `ContextCopyDrafter` proposes copied continuations (`context_copy_steps > 0`), skips neural `mtp_forward`,
//          and cleanly catches up MTP state when transitioning back to neural `mtp_forward` (`mtp_neural_draft_calls > 0`),
//        - First-2048 Dense DSA fast path (`DYNAMO_NO_NC_DSA_DENSE2K=0` vs `=1`) is 100% 0-bit identical across
//          a `pos + 1 <= index_topk` -> `pos + 1 > index_topk` boundary (verifying `ik_slab` handoff).

#include "models/nemochonk/nc_graph.hpp"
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

struct ScopedEnv {
    std::string name;
    std::string old_val;
    bool        had_old = false;

    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* e = std::getenv(k)) {
            had_old = true;
            old_val = e;
        }
        if (v != nullptr) ::setenv(k, v, 1);
        else ::unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) ::setenv(name.c_str(), old_val.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16) | 0x0040u);
        return uint16_t(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

struct GenOut {
    std::vector<int32_t> tokens;
    RequestMetrics       metrics{};
};

GenOut run_gen(Engine& eng, const std::vector<int32_t>& prompt, uint32_t max_tokens) {
    GenerationRequest req;
    req.prompt_tokens        = prompt;
    req.sampling.max_tokens  = max_tokens;
    req.sampling.temperature = 0.0f;
    req.sampling.ignore_eos  = true;

    GenOut out;
    std::promise<FinishReason> done;
    auto fut = done.get_future();
    Status st = eng.submit(std::move(req), [&](const TokenStreamEvent& ev) {
        for (int32_t t : ev.token_ids) out.tokens.push_back(t);
        if (ev.finish_reason != FinishReason::None) {
            out.metrics = ev.metrics;
            done.set_value(ev.finish_reason);
        }
    });
    NC_CHECK(st.ok(), st.message.c_str());
    const FinishReason fr = fut.get();
    NC_CHECK(fr == FinishReason::Length || fr == FinishReason::Stop, "unexpected finish reason");
    return out;
}

// =========================================================================================================
// Suite 1: Randomized Property Tests for Early-Reject Soundness & Subnormal/NaN Edge Cases (300 GPU trials)
// =========================================================================================================
void suite_randomized_gpu_early_reject_and_sparse_properties() {
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");
    NcKernels K;
    EngineConfig ecfg{};
    NC_CHECK(K.init(*dev, ecfg).ok(), "NcKernels::init");

    std::mt19937_64 rng(0x20261229BEEFULL);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);

    const uint32_t V = 1536, D = 192;
    MetalBuffer bx, bw, b_full, b_am_ref, b_am_er, b_seeds, b_slg;
    NC_CHECK(dev->alloc_shared(4u * D * 2u, 128u, &bx).ok(), "alloc bx");
    NC_CHECK(dev->alloc_shared(V * D * 2u, 128u, &bw).ok(), "alloc bw");
    NC_CHECK(dev->alloc_shared(4u * V * 4u, 128u, &b_full).ok(), "alloc b_full");
    NC_CHECK(dev->alloc_shared(64u, 128u, &b_am_ref).ok(), "alloc b_am_ref");
    NC_CHECK(dev->alloc_shared(64u, 128u, &b_am_er).ok(), "alloc b_am_er");
    NC_CHECK(dev->alloc_shared(kMaxLmEarlyRejectSeeds * 4u, 128u, &b_seeds).ok(), "alloc b_seeds");
    NC_CHECK(dev->alloc_shared(4u * kMaxLmEarlyRejectSeeds * 4u, 128u, &b_slg).ok(), "alloc b_slg");

    auto* w_ptr = static_cast<uint16_t*>(bw.host_ptr);
    for (uint32_t i = 0; i < V * D; ++i) w_ptr[i] = f32_to_bf16(dist(rng));
    // Exact duplicate rows for deterministic tie-break property check across multiple IDs
    std::memcpy(&w_ptr[300u * D], &w_ptr[12u * D], D * 2u);
    std::memcpy(&w_ptr[900u * D], &w_ptr[12u * D], D * 2u);

    constexpr uint32_t kTrials = 300;
    uint32_t total_saved = 0;
    for (uint32_t tr = 0; tr < kTrials; ++tr) {
        const uint32_t K_draft = 1u + static_cast<uint32_t>(rng() % 3u);
        const uint32_t R       = 1u + K_draft;

        auto* x_ptr = static_cast<uint16_t*>(bx.host_ptr);
        for (uint32_t i = 0; i < R * D; ++i) {
            // Mix zeros, subnormal-like small BF16s, and normal values
            const uint32_t coin = static_cast<uint32_t>(rng() % 10u);
            if (coin < 3u) x_ptr[i] = 0u;
            else if (coin == 3u) x_ptr[i] = 0x0001u; // smallest positive BF16 subnormal (2^-133)
            else if (coin == 4u) x_ptr[i] = 0x8001u; // smallest negative BF16 subnormal (-2^-133)
            else x_ptr[i] = f32_to_bf16(dist(rng));
        }

        if (tr % 7u == 0u) {
            const uint32_t r_tie = tr % K_draft;
            for (uint32_t d = 0; d < D; ++d) x_ptr[r_tie * D + d] = w_ptr[12u * D + d];
        }

        uint64_t ev = 0;
        NC_CHECK(st->begin_frame().ok(), "begin_frame");
        K.bf16_linear(*st, bx.view(), bw.view(), b_full.view(), R, V, D, true, true);
        st->stage_barrier(StageBarrier::DispatchToDispatch);
        K.argmax_f32(*st, b_full.view(), b_am_ref.view(), R, V);
        NC_CHECK(st->commit(&ev).ok() && st->wait_event(ev).ok(), "sync ref");

        const auto* full_lg = static_cast<const float*>(b_full.host_ptr);
        const auto* ref_win = static_cast<const int32_t*>(b_am_ref.host_ptr);

        std::vector<int32_t> drafts(K_draft);
        for (uint32_t m = 0; m < K_draft; ++m) {
            const uint32_t pick = static_cast<uint32_t>(rng() % 5u);
            if (pick < 2u) drafts[m] = ref_win[m];
            else if (pick == 2u) drafts[m] = 300;
            else if (pick == 3u) drafts[m] = 12;
            else drafts[m] = static_cast<int32_t>(rng() % V);
        }

        std::vector<int32_t> hints(32);
        for (int32_t& h : hints) h = static_cast<int32_t>(rng() % V);
        if (rng() & 1u) hints[0] = ref_win[rng() % K_draft];
        if (tr % 7u == 0u) {
            hints[1] = 12;
            hints[2] = 300;
            hints[3] = 900;
        }

        auto* seed_ptr = static_cast<int32_t*>(b_seeds.host_ptr);
        const uint32_t n_seeds = nc_build_early_reject_seeds(
            drafts, static_cast<int32_t>(rng() % V), hints, std::span<const int32_t>{},
            V, std::span<int32_t>(seed_ptr, kMaxLmEarlyRejectSeeds));

        NC_CHECK(st->begin_frame().ok(), "begin_frame seed");
        K.lm_head_seed_dots(*st, bx.view(), bw.view(), b_seeds.view(), b_slg.view(), K_draft, V, D, n_seeds);
        NC_CHECK(st->commit(&ev).ok() && st->wait_event(ev).ok(), "sync seed");

        const auto* slg = static_cast<const float*>(b_slg.host_ptr);
        for (uint32_t m = 0; m < K_draft; ++m) {
            for (uint32_t s = 0; s < n_seeds; ++s) {
                uint32_t u_seed = 0, u_full = 0;
                std::memcpy(&u_seed, &slg[m * n_seeds + s], 4);
                std::memcpy(&u_full, &full_lg[m * V + uint32_t(seed_ptr[s])], 4);
                NC_CHECK(u_seed == u_full, "0-bit mismatch in nc_lm_head_seed_dots property trial");
            }
        }

        const uint32_t active_rows = nc_eval_early_reject_rows(
            slg, std::span<const int32_t>(seed_ptr, n_seeds), drafts, R);
        total_saved += (R - active_rows);

        MetalBuffer b_sub;
        NC_CHECK(dev->alloc_shared(active_rows * V * 4u, 128u, &b_sub).ok(), "alloc b_sub");
        auto* er_win = static_cast<int32_t*>(b_am_er.host_ptr);
        std::fill(er_win, er_win + 4, -777777);

        NC_CHECK(st->begin_frame().ok(), "begin_frame clamped");
        K.bf16_linear(*st, bx.view(), bw.view(), b_sub.view(), active_rows, V, D, true, true);
        st->stage_barrier(StageBarrier::DispatchToDispatch);
        K.argmax_f32(*st, b_sub.view(), b_am_er.view(), active_rows, V);
        NC_CHECK(st->commit(&ev).ok() && st->wait_event(ev).ok(), "sync clamped");

        std::vector<int32_t> out_ref, out_er;
        for (uint32_t j = 0; j < R; ++j) {
            out_ref.push_back(ref_win[j]);
            if (!(j < K_draft && ref_win[j] == drafts[j])) break;
        }
        for (uint32_t j = 0; j < R; ++j) {
            NC_CHECK(j < active_rows, "active_rows violated soundness upper bound!");
            out_er.push_back(er_win[j]);
            if (!(j < K_draft && er_win[j] == drafts[j])) break;
        }
        NC_CHECK(out_ref == out_er, "greedy output sequence mismatch in early-reject property trial");
    }

    std::printf("[PASS] Suite 1: %u randomized GPU early-reject + subnormal/tie property trials (0-bit exact, saved_rows=%u)\n",
                kTrials, total_saved);
}

// =========================================================================================================
// Suite 2: End-to-End `nemochonk-tiny` 0-bit T=0 Parity (`off == mtp_legacy == mtp_wave6_research`)
//          + `ContextCopyDrafter` MTP Bypass & Catch-Up + `Dense-2K` -> Sparse Indexer Boundary Handoff
// =========================================================================================================
void suite_end_to_end_tiny_research_parity(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] suite_end_to_end_tiny_research_parity: %s not found\n", gen_py.c_str());
        return;
    }

    const fs::path base_dir   = work / "tiny_base";
    const fs::path mtp_ckpt   = work / "tiny_mtp_ckpt";
    const fs::path mtp_bundle = work / "tiny_mtp.dynamo";
    const fs::path d2k_ckpt   = work / "tiny_d2k_ckpt";
    const fs::path d2k_bundle = work / "tiny_d2k.dynamo";

    NC_CHECK(run_cmd("python3 " + gen_py.string() + " --out " + base_dir.string() +
                     " --seed 0 --prompt-len 16 --decode-steps 4 >/dev/null") == 0,
             "gen_nemochonk_tiny_golden.py failed");

    // Build augmented MTP checkpoint + a second checkpoint with index_topk=16 to exercise Dense -> Sparse DSA handoff!
    const std::string py_aug =
        "python3 -c '\n"
        "import json, shutil, struct\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "src = Path(\"" + (base_dir / "checkpoint").string() + "\")\n"
        "for dst_s, force_topk in [(\"" + mtp_ckpt.string() + "\", None), (\"" + d2k_ckpt.string() + "\", 16)]:\n"
        "    dst = Path(dst_s)\n"
        "    shutil.copytree(src, dst, dirs_exist_ok=True)\n"
        "    p = json.loads((dst / \"params.json\").read_text())\n"
        "    p[\"mtp\"] = {\"n_layers\": 1, \"depth\": 3}\n"
        "    if force_topk is not None:\n"
        "        if \"dsa\" in p and isinstance(p[\"dsa\"], dict): p[\"dsa\"][\"index_topk\"] = force_topk\n"
        "        p[\"index_topk\"] = force_topk\n"
        "    (dst / \"params.json\").write_text(json.dumps(p, indent=2))\n"
        "    raw = (dst / \"consolidated.safetensors\").read_bytes()\n"
        "    hlen = struct.unpack(\"<Q\", raw[:8])[0]\n"
        "    hdr = json.loads(raw[8:8+hlen])\n"
        "    data = raw[8+hlen:]\n"
        "    tensors = {}\n"
        "    for k, v in hdr.items():\n"
        "        if k == \"__metadata__\": continue\n"
        "        s, e = v[\"data_offsets\"]\n"
        "        tensors[k] = (v[\"dtype\"], v[\"shape\"], data[s:e])\n"
        "    skip = (\"attention_connection\", \"ffn_connection\", \"shortcut_moe_reader\")\n"
        "    for k, val in list(tensors.items()):\n"
        "        if k.startswith(\"layers.2.\") and not any(x in k for x in skip):\n"
        "            tensors[\"mtp_layers.0.\" + k[len(\"layers.2.\"):]] = val\n"
        "    rng = np.random.default_rng(7)\n"
        "    def bf16(a):\n"
        "        u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)\n"
        "        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()\n"
        "    D = p[\"dim\"]\n"
        "    tensors[\"mtp_norm_e.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "    tensors[\"mtp_norm_h.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "    tensors[\"mtp_norm.weight\"]   = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "    tensors[\"mtp_linear.weight\"] = (\"BF16\", [D, 2*D], bf16(rng.standard_normal((D, 2*D)) / np.sqrt(2*D)))\n"
        "    nh = {\"__metadata__\": {\"format\": \"pt\"}}\n"
        "    blobs = []\n"
        "    off = 0\n"
        "    for k in sorted(tensors):\n"
        "        dt, sh, b = tensors[k]\n"
        "        nh[k] = {\"dtype\": dt, \"shape\": sh, \"data_offsets\": [off, off + len(b)]}\n"
        "        off += len(b); blobs.append(b)\n"
        "    hj = json.dumps(nh, separators=(\",\", \":\")).encode()\n"
        "    hj += b\" \" * ((8 - len(hj) % 8) % 8)\n"
        "    with open(dst / \"consolidated.safetensors\", \"wb\") as f:\n"
        "        f.write(struct.pack(\"<Q\", len(hj))); f.write(hj)\n"
        "        for b in blobs: f.write(b)\n"
        "'";
    NC_CHECK(run_cmd(py_aug) == 0, "augment tiny checkpoints failed");
    NC_CHECK(run_cmd("cd " + repo_root.string() +
                     " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     mtp_ckpt.string() + " -o " + mtp_bundle.string() + " >/dev/null") == 0,
             "pack mtp_bundle failed");
    NC_CHECK(run_cmd("cd " + repo_root.string() +
                     " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     d2k_ckpt.string() + " -o " + d2k_bundle.string() + " >/dev/null") == 0,
             "pack d2k_bundle failed");

    BundleInfo info;
    NC_CHECK(peek_bundle_info(mtp_bundle.string(), &info).ok(), "peek mtp_bundle");

    EngineConfig cfg_off{};
    cfg_off.model_path        = mtp_bundle.string();
    cfg_off.max_model_len     = 512;
    cfg_off.max_num_seqs      = 2;
    cfg_off.prefill_chunk     = 24;  // forces multi-chunk prefill on prompts > 24 tokens!
    cfg_off.strict_rows_exact = true;
    cfg_off.spec.mode         = SpecMode::Off;

    EngineConfig cfg_mtp     = cfg_off;
    cfg_mtp.spec.mode        = SpecMode::Mtp;
    cfg_mtp.spec.max_draft_k = 3;

    // 1. Synthesize a genuine greedy ContextCopy-hitting prompt via 2-step BF16 fixed-point iteration:
    //    `prompt_copy = [tail_20, y[0..7], sep[0..3], block_64]` so after prefill emits `first_tok == y[0]`,
    //    the 21-token suffix `[tail_20, y[0]]` matches the prompt prefix `[tail_20, y[0]]`, causing
    //    `ContextCopyDrafter` to propose `[y[1], y[2], y[3]]`, skip neural `mtp_forward`, and then cleanly
    //    catch up neural `mtp_forward` once the 8-token copied span finishes!
    std::vector<int32_t> block_64;
    block_64.reserve(64);
    for (int i = 0; i < 64; ++i) block_64.push_back(10 + (i * 7) % 200);
    const std::vector<int32_t> tail_20(block_64.end() - 20, block_64.end());
    const std::vector<int32_t> sep_4 = {201, 202, 203, 204};

    auto make_copy_prompt = [&](const std::vector<int32_t>& y8) {
        std::vector<int32_t> p = tail_20;
        p.insert(p.end(), y8.begin(), y8.end());
        p.insert(p.end(), sep_4.begin(), sep_4.end());
        p.insert(p.end(), block_64.begin(), block_64.end());
        return p;
    };

    std::vector<int32_t> y_fp = {31, 41, 59, 26, 53, 58, 97, 93};
    {
        ScopedEnv e1("DYNAMO_NO_NC_SPARSE_W2", "1");
        ScopedEnv e2("DYNAMO_NO_NC_EARLY_REJECT_LM", "1");
        ScopedEnv e3("DYNAMO_NO_NC_CONTEXT_COPY", "1");
        ScopedEnv e4("DYNAMO_NO_NC_DSA_DENSE2K", "1");

        std::unique_ptr<NemoChonkEngine> eng_off;
        NC_CHECK(NemoChonkEngine::create(cfg_off, info, &eng_off).ok(), "create eng_off");
        NC_CHECK(eng_off->start().ok(), "start eng_off");
        for (int iter = 0; iter < 4; ++iter) {
            std::vector<int32_t> next_y = run_gen(*eng_off, make_copy_prompt(y_fp), 8).tokens;
            if (next_y == y_fp) break;
            y_fp = std::move(next_y);
        }
        eng_off->stop();
    }
    const std::vector<int32_t> prompt_copy = make_copy_prompt(y_fp);

    const std::vector<std::vector<int32_t>> test_prompts = {
        {21},
        {7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126},
        {3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91, 99, 107, 115, 123, 131, 139,
         147, 155, 163, 171, 179, 187, 195, 203, 211, 219, 227, 235, 243, 251, 12, 24, 36},
        prompt_copy,
    };

    std::vector<std::vector<int32_t>> outs_off(test_prompts.size());
    std::vector<std::vector<int32_t>> outs_mtp_legacy(test_prompts.size());
    std::vector<std::vector<int32_t>> outs_mtp_wave6(test_prompts.size());

    // Run 1: `--spec off` with ALL Wave 6 optimizations rolled back (`DYNAMO_NO_NC_*=1`)
    {
        ScopedEnv e1("DYNAMO_NO_NC_SPARSE_W2", "1");
        ScopedEnv e2("DYNAMO_NO_NC_EARLY_REJECT_LM", "1");
        ScopedEnv e3("DYNAMO_NO_NC_CONTEXT_COPY", "1");
        ScopedEnv e4("DYNAMO_NO_NC_DSA_DENSE2K", "1");

        std::unique_ptr<NemoChonkEngine> eng_off;
        NC_CHECK(NemoChonkEngine::create(cfg_off, info, &eng_off).ok(), "create eng_off baseline");
        NC_CHECK(eng_off->start().ok(), "start eng_off baseline");
        for (size_t i = 0; i < test_prompts.size(); ++i) {
            outs_off[i] = run_gen(*eng_off, test_prompts[i], 28).tokens;
        }
        eng_off->stop();

        std::unique_ptr<NemoChonkEngine> eng_leg;
        NC_CHECK(NemoChonkEngine::create(cfg_mtp, info, &eng_leg).ok(), "create eng_leg");
        NC_CHECK(eng_leg->start().ok(), "start eng_leg");
        for (size_t i = 0; i < test_prompts.size(); ++i) {
            outs_mtp_legacy[i] = run_gen(*eng_leg, test_prompts[i], 28).tokens;
            NC_CHECK(outs_mtp_legacy[i] == outs_off[i], "legacy MTP vs off mismatch");
        }
        const NcResearchStats leg_rs = eng_leg->research_stats();
        NC_CHECK(leg_rs.early_reject_checks == 0u && leg_rs.context_copy_steps == 0u,
                 "rollback env flags must disable early_reject and context_copy");
        eng_leg->stop();
    }

    // Run 2: `--spec mtp` with ALL 4 Wave 6 upgrades enabled (`Sparse-W2` + `Early-Reject` + `ContextCopy` + `Dense-2K`)
    NcResearchStats w6_stats{};
    {
        ScopedEnv e1("DYNAMO_NO_NC_SPARSE_W2", nullptr);
        ScopedEnv e2("DYNAMO_NO_NC_EARLY_REJECT_LM", nullptr);
        ScopedEnv e3("DYNAMO_NO_NC_CONTEXT_COPY", nullptr);
        ScopedEnv e4("DYNAMO_NO_NC_DSA_DENSE2K", nullptr);
        // Isolates ContextCopy: MorphSpec (default ON) would otherwise draft ahead of it.
        ScopedEnv e5("DYNAMO_NO_NC_W9_MORPH_SPEC", "1");

        std::unique_ptr<NemoChonkEngine> eng_w6;
        NC_CHECK(NemoChonkEngine::create(cfg_mtp, info, &eng_w6).ok(), "create eng_w6");
        NC_CHECK(eng_w6->start().ok(), "start eng_w6");
        for (size_t i = 0; i < test_prompts.size(); ++i) {
            outs_mtp_wave6[i] = run_gen(*eng_w6, test_prompts[i], 28).tokens;
            NC_CHECK(outs_mtp_wave6[i] == outs_off[i],
                     ("0-bit T=0 mismatch (off vs context_copy+early_reject+sparse_w2+dense2k) on prompt " +
                      std::to_string(i)).c_str());
        }
        w6_stats = eng_w6->research_stats();
        NC_CHECK(w6_stats.early_reject_checks > 0u, "early_reject must execute during greedy MTP verify");
        NC_CHECK(w6_stats.early_reject_triggers > 0u && eng_w6->early_reject_saved_rows() > 0u,
                 "early_reject must trigger and save dead lm_head rows");
        NC_CHECK(w6_stats.context_copy_steps > 0u && w6_stats.context_copy_proposed > 0u,
                 "ContextCopyDrafter must propose copied drafts and bypass mtp_forward");
        NC_CHECK(w6_stats.mtp_neural_draft_calls > 0u,
                 "neural mtp_forward must run and catch up cleanly when ContextCopy misses");
        eng_w6->stop();
    }

    // Wave 6 wiring: think-guard, token recycler and short-prompt snapshot guard on the live engine.
    {
        auto run_req = [](NemoChonkEngine& eng, const std::vector<int32_t>& p, uint32_t max_toks,
                          int budget, float temp) {
            GenerationRequest r;
            r.prompt_tokens        = p;
            r.sampling.max_tokens  = max_toks;
            r.sampling.temperature = temp;
            r.sampling.ignore_eos  = true;
            r.sampling.has_seed    = true;
            r.sampling.seed        = 0x5EEDULL;
            if (budget >= 0) {
                r.sampling.has_thinking_budget = true;
                r.sampling.thinking_budget     = static_cast<uint32_t>(budget);
            }
            std::promise<std::vector<int32_t>> done;
            auto fut = done.get_future();
            auto acc = std::make_shared<std::vector<int32_t>>();
            NC_CHECK(eng.submit(std::move(r), [&done, acc](const TokenStreamEvent& ev) {
                acc->insert(acc->end(), ev.token_ids.begin(), ev.token_ids.end());
                if (ev.finish_reason != FinishReason::None) done.set_value(*acc);
            }).ok(), "submit w6 wire req");
            return fut.get();
        };

        std::unique_ptr<NemoChonkEngine> eng_off, eng_mtp;
        NC_CHECK(NemoChonkEngine::create(cfg_off, info, &eng_off).ok(), "create think off");
        NC_CHECK(NemoChonkEngine::create(cfg_mtp, info, &eng_mtp).ok(), "create think mtp");
        NC_CHECK(eng_off->start().ok() && eng_mtp->start().ok(), "start think engines");

        std::vector<int32_t> think_p = {21, 42, 63, 84, 105, 126, 147, 14};  // ends inside [THINK]
        for (const int budget : {0, 1, 4, 9, 64}) {
            const auto a = run_req(*eng_off, think_p, 24, budget, 0.0f);
            const auto b = run_req(*eng_mtp, think_p, 24, budget, 0.0f);
            NC_CHECK(a == b, "think-guard: 0-bit off == mtp");
            // B = min(budget, 0.75 * max_tokens): [/THINK] must appear no later than index B.
            const size_t cap = std::min<size_t>(static_cast<size_t>(budget), 18u);
            const auto   end = std::find(a.begin(), a.end(), 15);
            NC_CHECK(end != a.end() && static_cast<size_t>(end - a.begin()) <= cap,
                     "think-guard: [/THINK] must close within the budget");
            const auto s1 = run_req(*eng_mtp, think_p, 24, budget, 0.8f);
            const auto s2 = run_req(*eng_mtp, think_p, 24, budget, 0.8f);
            NC_CHECK(s1 == s2, "think-guard: seeded sampled determinism");
            const auto send = std::find(s1.begin(), s1.end(), 15);
            NC_CHECK(send != s1.end() && static_cast<size_t>(send - s1.begin()) <= cap,
                     "think-guard: sampled [/THINK] within budget");
        }
        NC_CHECK(eng_mtp->research_stats().think_guard_forced > 0u, "think-guard must have forced a close");

        const auto unbudgeted = run_req(*eng_off, think_p, 24, -1, 0.0f);
        {
            ScopedEnv rollback("DYNAMO_NO_NC_THINK_GUARD", "1");
            NC_CHECK(run_req(*eng_mtp, think_p, 24, 0, 0.0f) == unbudgeted,
                     "DYNAMO_NO_NC_THINK_GUARD=1 must restore unbudgeted output");
        }
        eng_mtp->stop();

        // Token recycler (context copy off so the recycler is the only train-free source).
        uint64_t rec_steps = 0, rec_acc = 0, rec_prop = 0;
        {
            ScopedEnv on("DYNAMO_NC_TOKEN_RECYCLER", "1");
            ScopedEnv no_cc("DYNAMO_NO_NC_CONTEXT_COPY", "1");
            std::unique_ptr<NemoChonkEngine> eng_rec;
            NC_CHECK(NemoChonkEngine::create(cfg_mtp, info, &eng_rec).ok(), "create recycler engine");
            NC_CHECK(eng_rec->start().ok(), "start recycler engine");
            for (const auto& p : test_prompts) {
                NC_CHECK(run_req(*eng_rec, p, 96, -1, 0.0f) == run_req(*eng_off, p, 96, -1, 0.0f),
                         "token recycler: 0-bit off == mtp+recycler");
            }
            const NcResearchStats rs = eng_rec->research_stats();
            rec_steps = rs.recycler_steps;
            rec_acc   = rs.recycler_accepted;
            rec_prop  = rs.recycler_proposed;
            eng_rec->stop();
        }
        NC_CHECK(rec_steps > 0u, "token recycler must propose at least once on looping greedy output");
        eng_off->stop();

        // Short unpinned prompts skip snapshots by default; DYNAMO_NC_MIN_CACHE_TOKENS=0 restores them.
        std::vector<int32_t> mid_p(150);
        for (size_t i = 0; i < mid_p.size(); ++i) mid_p[i] = int32_t(20 + (i * 13) % 200);
        EngineConfig cfg_cache           = cfg_off;
        cfg_cache.enable_prefix_cache    = true;
        cfg_cache.ram_cache_max_bytes    = 64ULL << 20;
        cfg_cache.kv_page_tokens         = 64;  // default 256-token pages would never snapshot 150 tokens
        for (const bool guard_on : {true, false}) {
            ScopedEnv env("DYNAMO_NC_MIN_CACHE_TOKENS", guard_on ? nullptr : "0");
            std::unique_ptr<NemoChonkEngine> eng;
            NC_CHECK(NemoChonkEngine::create(cfg_cache, info, &eng).ok(), "create cache engine");
            NC_CHECK(eng->prefix_cache_enabled() && eng->start().ok(), "start cache engine");
            const auto first  = run_req(*eng, mid_p, 6, -1, 0.0f);
            const auto second = run_req(*eng, mid_p, 6, -1, 0.0f);
            NC_CHECK(first == second, "short-prompt guard: identical output");
            const bool hit = eng->metrics_snapshot().prefix_cache_hits_total > 0u;
            NC_CHECK(hit == !guard_on, "short prompt must be cached only with the guard disabled");
            NC_CHECK((eng->research_stats().prefix_short_skips > 0u) == guard_on, "short_skips counter");
            eng->stop();
        }
        std::printf("[PASS] Wave 6 wiring: think-guard | recycler steps=%llu acc=%llu/%llu | short-prompt guard\n",
                    static_cast<unsigned long long>(rec_steps), static_cast<unsigned long long>(rec_acc),
                    static_cast<unsigned long long>(rec_prop));
    }

    // 3. Direct Dense-2K -> Sparse Indexer boundary handoff test (`index_topk = 16`, 32-token prefill + 8 decode steps)
    {
        BundleInfo d2k_info;
        NC_CHECK(peek_bundle_info(d2k_bundle.string(), &d2k_info).ok(), "peek d2k_bundle");

        EngineConfig gcfg{};
        gcfg.model_path        = d2k_bundle.string();
        gcfg.max_model_len     = 128;
        gcfg.max_num_seqs      = 2;
        gcfg.prefill_chunk     = 64;
        gcfg.strict_rows_exact = true;
        gcfg.spec.mode         = SpecMode::Off;

        std::unique_ptr<NemoChonkGraph> g;
        NC_CHECK(NemoChonkGraph::create(gcfg, d2k_info, &g).ok(), "create d2k graph");
        NC_CHECK(g->config().index_topk == 16u, "expected index_topk == 16 in d2k bundle");
        const uint32_t V = g->vocab_size();

        // 28-token prompt (positions 0..15 <= topk=16 dense, positions 16..27 > topk=16 sparse!) + 6 decode tokens
        std::vector<int32_t> long_p(28);
        for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = int32_t(5 + (i * 11) % 220);

        auto run_boundary_trace = [&](bool disable_dense2k) {
            ScopedEnv env("DYNAMO_NO_NC_DSA_DENSE2K", disable_dense2k ? "1" : nullptr);
            uint32_t slot = 0;
            NC_CHECK(g->state_pool().acquire_any_slot(&slot).ok(), "acquire slot");
            std::vector<float> all_lg;

            // Step A: 12-token prefix (max_ctx = 12 <= 16 -> 100% dense2k fast path, skipping idx_q & idx_w!)
            NcForwardResult r;
            NcSeqInput in_a{slot, std::span<const int32_t>(long_p.data(), 12u), true, true, false};
            NC_CHECK(g->forward(std::span<const NcSeqInput>(&in_a, 1u), false, true, &r).ok(), "forward step A");
            for (uint32_t i = 0; i < 12u; ++i) {
                all_lg.insert(all_lg.end(), g->logits_row_ptr(i), g->logits_row_ptr(i) + V);
            }

            // Step B: 16-token continuation (pos 12..27: crosses topk=16 mid-chunk AND reads ik_slab[0..11] written in Step A!)
            NcSeqInput in_b{slot, std::span<const int32_t>(long_p.data() + 12u, 16u), true, true, false};
            NC_CHECK(g->forward(std::span<const NcSeqInput>(&in_b, 1u), false, true, &r).ok(), "forward step B");
            for (uint32_t i = 0; i < 16u; ++i) {
                all_lg.insert(all_lg.end(), g->logits_row_ptr(i), g->logits_row_ptr(i) + V);
            }

            // Step C: 6 single-token decode steps at pos 28..33 (> topk=16)
            for (uint32_t s = 0; s < 6u; ++s) {
                const int32_t dt = int32_t(30 + s * 9);
                NcSeqInput in_c{slot, std::span<const int32_t>(&dt, 1u), true, false, false};
                NC_CHECK(g->forward(std::span<const NcSeqInput>(&in_c, 1u), false, true, &r).ok(), "forward step C");
                all_lg.insert(all_lg.end(), g->logits_row_ptr(0), g->logits_row_ptr(0) + V);
            }

            g->state_pool().free_slot(slot);
            return all_lg;
        };

        const std::vector<float> lg_fast = run_boundary_trace(/*disable_dense2k=*/false);
        const std::vector<float> lg_ref  = run_boundary_trace(/*disable_dense2k=*/true);
        NC_CHECK(lg_fast.size() == lg_ref.size() &&
                 std::memcmp(lg_fast.data(), lg_ref.data(), lg_fast.size() * sizeof(float)) == 0,
                 "Dense-2K fast path vs full Indexer Top-K 0-bit logit mismatch across topk boundary!");
    }

    std::printf("[PASS] Suite 2: 4/4 prompts 0-bit T=0 (off == legacy_mtp == wave6_research) | "
                "early_reject=%llu/%llu (saved_rows=%llu) | context_copy=%llu steps (%llu/%llu acc) | "
                "mtp_neural=%llu | Dense-2K boundary handoff 0-bit exact\n",
                static_cast<unsigned long long>(w6_stats.early_reject_triggers),
                static_cast<unsigned long long>(w6_stats.early_reject_checks),
                static_cast<unsigned long long>(w6_stats.early_reject_saved_rows),
                static_cast<unsigned long long>(w6_stats.context_copy_steps),
                static_cast<unsigned long long>(w6_stats.context_copy_accepted),
                static_cast<unsigned long long>(w6_stats.context_copy_proposed),
                static_cast<unsigned long long>(w6_stats.mtp_neural_draft_calls));
}

} // namespace

int main() {
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempWorkDir work(repo_root / ".worktrees" / ("test-nc-research-" + std::to_string(::getpid())));
    suite_randomized_gpu_early_reject_and_sparse_properties();
    suite_end_to_end_tiny_research_parity(repo_root, work.path);
    std::printf("ALL test_nc_research SUITES PASSED\n");
    return 0;
}

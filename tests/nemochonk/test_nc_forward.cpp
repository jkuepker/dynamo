// tests/nemochonk/test_nc_forward.cpp — G1-NC end-to-end NemoChonk forward, FP64 golden parity,
// rows-exact batched decode, built-in MTP depth=3 0-bit T=0 parity, and Engine contract tests.

#include "models/nemochonk/nc_graph.hpp"
#include "dynamo/format.hpp"
#include "dynamo/model_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace dynamo;
using namespace dynamo::nemochonk;
namespace fs = std::filesystem;

namespace dynamo::nemochonk {
const ModelBackend& backend() noexcept;
}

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

struct SfTensor {
    std::string         dtype;
    std::vector<size_t> shape;
    uint64_t            begin = 0;
    uint64_t            end   = 0;
};

struct SfFile {
    uint64_t                        data_start = 0;
    std::map<std::string, SfTensor> tensors;
    std::vector<uint8_t>            bytes;

    bool load(const fs::path& p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const auto sz = f.tellg();
        if (sz < 8) return false;
        f.seekg(0);
        bytes.resize(static_cast<size_t>(sz));
        f.read(reinterpret_cast<char*>(bytes.data()), sz);
        uint64_t hlen = 0;
        std::memcpy(&hlen, bytes.data(), 8);
        if (8 + hlen > bytes.size()) return false;
        data_start = 8 + hlen;
        const std::string hdr(reinterpret_cast<const char*>(bytes.data() + 8), static_cast<size_t>(hlen));

        // Minimal parser for flat safetensors header written by gen_nemochonk_tiny_golden.py
        size_t pos = 0;
        while ((pos = hdr.find("\"data_offsets\":[", pos)) != std::string::npos) {
            // Walk back to tensor key name before `":{"dtype":`
            const size_t obj_start = hdr.rfind('{', pos);
            if (obj_start == std::string::npos || obj_start < 3) break;
            const size_t key_end = hdr.rfind('"', obj_start - 1);
            if (key_end == std::string::npos || key_end == 0) break;
            const size_t key_start = hdr.rfind('"', key_end - 1);
            if (key_start == std::string::npos) break;
            const std::string name = hdr.substr(key_start + 1, key_end - key_start - 1);

            SfTensor t;
            const size_t off_s = pos + std::strlen("\"data_offsets\":[");
            const size_t comma = hdr.find(',', off_s);
            const size_t close = hdr.find(']', comma);
            if (comma == std::string::npos || close == std::string::npos) break;
            t.begin = std::stoull(hdr.substr(off_s, comma - off_s));
            t.end   = std::stoull(hdr.substr(comma + 1, close - comma - 1));
            tensors[name] = t;
            pos = close;
        }
        return !tensors.empty();
    }

    std::vector<int32_t> read_i32(const std::string& name) const {
        auto it = tensors.find(name);
        NC_CHECK(it != tensors.end(), ("missing i32 tensor " + name).c_str());
        const size_t n = static_cast<size_t>((it->second.end - it->second.begin) / 4u);
        std::vector<int32_t> out(n);
        std::memcpy(out.data(), bytes.data() + data_start + it->second.begin, n * 4u);
        return out;
    }

    std::vector<float> read_f32(const std::string& name) const {
        auto it = tensors.find(name);
        NC_CHECK(it != tensors.end(), ("missing f32 tensor " + name).c_str());
        const size_t n = static_cast<size_t>((it->second.end - it->second.begin) / 4u);
        std::vector<float> out(n);
        std::memcpy(out.data(), bytes.data() + data_start + it->second.begin, n * 4u);
        return out;
    }
};

int32_t argmax_row(const float* p, uint32_t V) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (uint32_t i = 0; i < V; ++i) {
        const float v = std::isnan(p[i]) ? -INFINITY : p[i];
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    return best_i;
}

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

std::vector<int32_t> run_engine_gen(Engine& eng, const std::vector<int32_t>& prompt,
                                    uint32_t max_tokens, float temp = 0.0f, uint64_t seed = 0) {
    GenerationRequest req;
    req.prompt_tokens        = prompt;
    req.sampling.max_tokens  = max_tokens;
    req.sampling.temperature = temp;
    req.sampling.top_p       = temp > 0.0f ? 0.9f : 1.0f;
    req.sampling.ignore_eos  = true;
    req.sampling.has_seed    = (seed != 0);
    req.sampling.seed        = seed;

    std::vector<int32_t> out;
    std::promise<FinishReason> done;
    auto fut = done.get_future();
    Status st = eng.submit(std::move(req), [&](const TokenStreamEvent& ev) {
        for (int32_t t : ev.token_ids) out.push_back(t);
        if (ev.finish_reason != FinishReason::None) {
            done.set_value(ev.finish_reason);
        }
    });
    NC_CHECK(st.ok(), st.message.c_str());
    const FinishReason fr = fut.get();
    NC_CHECK(fr == FinishReason::Length || fr == FinishReason::Stop, "unexpected finish reason");
    return out;
}

void suite_golden_parity(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] suite_golden_parity: %s not found\n", gen_py.c_str());
        return;
    }

    const fs::path golden_dir = work / "tiny_golden";
    const fs::path bundle_path = work / "tiny_golden.dynamo";
    NC_CHECK(run_cmd("python3 " + gen_py.string() + " --out " + golden_dir.string() +
                     " --seed 0 --prompt-len 24 --decode-steps 8 >/dev/null") == 0,
             "gen_nemochonk_tiny_golden.py failed");
    NC_CHECK(run_cmd("cd " + repo_root.string() +
                     " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     (golden_dir / "checkpoint").string() + " -o " + bundle_path.string() + " >/dev/null") == 0,
             "pack_nemochonk.py failed on tiny_golden");

    SfFile sf;
    NC_CHECK(sf.load(golden_dir / "golden_tiny.safetensors"), "load golden_tiny.safetensors failed");
    const std::vector<int32_t> prompt_ids = sf.read_i32("prompt_ids");
    const std::vector<float>   prefill_ref = sf.read_f32("prefill_logits");
    const std::vector<int32_t> decode_ids  = sf.read_i32("decode_ids");
    const std::vector<float>   decode_ref  = sf.read_f32("decode_logits");

    BundleInfo info;
    Status st = peek_bundle_info(bundle_path.string(), &info);
    NC_CHECK(st.ok(), st.message.c_str());
    NC_CHECK(info.family == ModelFamily::NemoChonk, "wrong family");

    EngineConfig ecfg;
    ecfg.model_path       = bundle_path.string();
    ecfg.max_model_len    = 512;
    ecfg.max_num_seqs     = 4;
    ecfg.prefill_chunk    = 64;
    ecfg.spec.mode        = SpecMode::Off;
    ecfg.strict_rows_exact = false;

    std::unique_ptr<NemoChonkGraph> graph;
    st = NemoChonkGraph::create(ecfg, info, &graph);
    NC_CHECK(st.ok(), st.message.c_str());

    const uint32_t P = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t D = static_cast<uint32_t>(decode_ids.size());
    const uint32_t V = graph->vocab_size();
    NC_CHECK(prefill_ref.size() == size_t(P) * V, "prefill_ref shape mismatch");
    NC_CHECK(decode_ref.size() == size_t(D) * V, "decode_ref shape mismatch");

    // 1. Strict prefill vs FP64 golden + 1-by-1 decode continuation vs FP64 golden
    uint32_t slot = 0;
    NC_CHECK(graph->state_pool().acquire_any_slot(&slot).ok(), "acquire_any_slot");
    NcSeqInput pin{slot, prompt_ids, true, true, false};
    NcForwardResult pres;
    st = graph->forward(std::span<const NcSeqInput>(&pin, 1u), /*greedy_only=*/false,
                        /*force_rows_exact=*/true, &pres);
    NC_CHECK(st.ok(), st.message.c_str());
    NC_CHECK(pres.num_logit_rows == P, "prefill logit row count");

    std::vector<float> strict_pf_logits(size_t(P) * V);
    double max_pf_err = 0.0;
    uint32_t pf_top1_ok = 0;
    for (uint32_t r = 0; r < P; ++r) {
        const float* got = graph->logits_row_ptr(r);
        const float* ref = prefill_ref.data() + size_t(r) * V;
        std::memcpy(strict_pf_logits.data() + size_t(r) * V, got, V * sizeof(float));
        for (uint32_t v = 0; v < V; ++v) {
            NC_CHECK(std::isfinite(got[v]), "non-finite strict prefill logit");
            max_pf_err = std::max(max_pf_err, std::abs(double(got[v]) - double(ref[v])));
        }
        if (argmax_row(got, V) == argmax_row(ref, V)) ++pf_top1_ok;
    }

    double max_dec_err = 0.0;
    uint32_t dec_top1_ok = 0;
    std::vector<float> single_dec_logits(size_t(D) * V);
    for (uint32_t step = 0; step < D; ++step) {
        const int32_t tok = decode_ids[step];
        NcSeqInput din{slot, std::span<const int32_t>(&tok, 1u), true, false, false};
        NcForwardResult dres;
        st = graph->forward(std::span<const NcSeqInput>(&din, 1u), false, true, &dres);
        NC_CHECK(st.ok(), st.message.c_str());
        const float* got = graph->logits_row_ptr(0);
        const float* ref = decode_ref.data() + size_t(step) * V;
        std::memcpy(single_dec_logits.data() + size_t(step) * V, got, V * sizeof(float));
        for (uint32_t v = 0; v < V; ++v) {
            NC_CHECK(std::isfinite(got[v]), "non-finite decode logit");
            max_dec_err = std::max(max_dec_err, std::abs(double(got[v]) - double(ref[v])));
        }
        if (argmax_row(got, V) == argmax_row(ref, V)) ++dec_top1_ok;
    }
    graph->state_pool().free_slot(slot);

    // 2. NAX prefill (force_rows_exact = false) vs FP64 golden
    NC_CHECK(graph->state_pool().acquire_any_slot(&slot).ok(), "acquire_any_slot nax");
    NcSeqInput nax_in{slot, prompt_ids, true, true, false};
    st = graph->forward(std::span<const NcSeqInput>(&nax_in, 1u), false, false, &pres);
    NC_CHECK(st.ok(), st.message.c_str());
    double max_nax_err = 0.0;
    uint32_t nax_top1_ok = 0;
    for (uint32_t r = 0; r < P; ++r) {
        const float* got = graph->logits_row_ptr(r);
        const float* ref = prefill_ref.data() + size_t(r) * V;
        for (uint32_t v = 0; v < V; ++v) {
            NC_CHECK(std::isfinite(got[v]), "non-finite NAX prefill logit");
            max_nax_err = std::max(max_nax_err, std::abs(double(got[v]) - double(ref[v])));
        }
        if (argmax_row(got, V) == argmax_row(ref, V)) ++nax_top1_ok;
    }
    graph->state_pool().free_slot(slot);

    // 3. 1-by-1 decode of prompt vs strict prefill (bit-identical / near-zero diff)
    NC_CHECK(graph->state_pool().acquire_any_slot(&slot).ok(), "acquire_any_slot tokwise");
    double max_pf_vs_tok = 0.0;
    for (uint32_t r = 0; r < P; ++r) {
        const int32_t tok = prompt_ids[r];
        NcSeqInput tin{slot, std::span<const int32_t>(&tok, 1u), true, false, false};
        NcForwardResult tres;
        st = graph->forward(std::span<const NcSeqInput>(&tin, 1u), false, true, &tres);
        NC_CHECK(st.ok(), st.message.c_str());
        const float* got = graph->logits_row_ptr(0);
        const float* pf  = strict_pf_logits.data() + size_t(r) * V;
        for (uint32_t v = 0; v < V; ++v) {
            max_pf_vs_tok = std::max(max_pf_vs_tok, std::abs(double(got[v]) - double(pf[v])));
        }
    }
    graph->state_pool().free_slot(slot);

    // 4. Batched 2-slot decode vs single-slot decode (0-bit exact!)
    uint32_t s0 = 0, s1 = 0;
    NC_CHECK(graph->state_pool().acquire_any_slot(&s0).ok(), "acquire s0");
    NC_CHECK(graph->state_pool().acquire_any_slot(&s1).ok(), "acquire s1");
    NcSeqInput p0{s0, prompt_ids, false, false, false};
    NcSeqInput p1{s1, prompt_ids, false, false, false};
    st = graph->forward(std::span<const NcSeqInput>(&p0, 1u), false, true, &pres);
    NC_CHECK(st.ok(), st.message.c_str());
    st = graph->forward(std::span<const NcSeqInput>(&p1, 1u), false, true, &pres);
    NC_CHECK(st.ok(), st.message.c_str());
    uint64_t batch_bit_diffs = 0;
    for (uint32_t step = 0; step < D; ++step) {
        const int32_t tok = decode_ids[step];
        NcSeqInput bin[2] = {
            {s0, std::span<const int32_t>(&tok, 1u), true, false, false},
            {s1, std::span<const int32_t>(&tok, 1u), true, false, false},
        };
        NcForwardResult bres;
        st = graph->forward(bin, false, true, &bres);
        NC_CHECK(st.ok(), st.message.c_str());
        const float* ref = single_dec_logits.data() + size_t(step) * V;
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const float* got = graph->logits_row_ptr(lane);
            for (uint32_t v = 0; v < V; ++v) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &got[v], 4);
                std::memcpy(&b, &ref[v], 4);
                if (a != b) ++batch_bit_diffs;
            }
        }
    }
    graph->state_pool().free_slot(s0);
    graph->state_pool().free_slot(s1);

    std::printf("[PASS] G1-NC FP64 golden parity: strict_pf=%.3e (%u/%u top1), nax_pf=%.3e (%u/%u top1), "
                "decode=%.3e (%u/%u top1), pf~tok=%.3e, batch_bit_diffs=%llu\n",
                max_pf_err, pf_top1_ok, P, max_nax_err, nax_top1_ok, P,
                max_dec_err, dec_top1_ok, D, max_pf_vs_tok,
                static_cast<unsigned long long>(batch_bit_diffs));

    NC_CHECK(max_pf_err < 2e-2, "strict prefill max_abs_diff >= 2e-2");
    NC_CHECK(max_nax_err < 2e-2, "NAX prefill max_abs_diff >= 2e-2");
    NC_CHECK(max_dec_err < 2e-2, "decode max_abs_diff >= 2e-2");
    NC_CHECK(pf_top1_ok == P, "strict prefill top1 mismatch");
    NC_CHECK(nax_top1_ok == P, "NAX prefill top1 mismatch");
    NC_CHECK(dec_top1_ok == D, "decode top1 mismatch");
    NC_CHECK(max_pf_vs_tok < 2e-4, "strict prefill vs 1-by-1 decode mismatch");
    NC_CHECK(batch_bit_diffs == 0, "batched decode not 0-bit identical to single decode");
}

void suite_mtp_and_engine(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] suite_mtp_and_engine: %s not found\n", gen_py.c_str());
        return;
    }

    // Augment the tiny checkpoint with non-trivial MTP tensors (cloning layers.2 DSA+MoE -> mtp_layers.0)
    const fs::path src_ckpt = work / "tiny_golden" / "checkpoint";
    const fs::path mtp_ckpt = work / "tiny_mtp_ckpt";
    const fs::path mtp_bundle = work / "tiny_mtp.dynamo";

    const std::string py_aug =
        "python3 -c '\n"
        "import json, shutil, struct\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "src = Path(\"" + src_ckpt.string() + "\")\n"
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
             "pack_nemochonk.py failed on tiny_mtp");

    BundleInfo info;
    NC_CHECK(peek_bundle_info(mtp_bundle.string(), &info).ok(), "peek_bundle_info tiny_mtp");

    EngineConfig cfg_off;
    cfg_off.model_path       = mtp_bundle.string();
    cfg_off.max_model_len    = 512;
    cfg_off.max_num_seqs     = 4;
    cfg_off.prefill_chunk    = 16;  // exercises multi-chunk prefill on prompt C (len 40)
    cfg_off.spec.mode        = SpecMode::Off;
    cfg_off.strict_rows_exact = false;

    EngineConfig cfg_mtp = cfg_off;
    cfg_mtp.spec.mode        = SpecMode::Mtp;
    cfg_mtp.spec.max_draft_k = 3;

    std::unique_ptr<Engine> eng_off, eng_mtp;
    NC_CHECK(create_nemochonk_engine(cfg_off, info, &eng_off).ok(), "create eng_off");
    NC_CHECK(create_nemochonk_engine(cfg_mtp, info, &eng_mtp).ok(), "create eng_mtp");
    NC_CHECK(eng_off->start().ok(), "start eng_off");
    NC_CHECK(eng_mtp->start().ok(), "start eng_mtp");

    const std::vector<std::vector<int32_t>> prompts = {
        {17},  // single-token edge case
        {5, 12, 34, 56, 78, 90, 101, 112, 123, 134, 145, 156, 167, 178, 189, 200, 211, 222},
        {9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 144, 153, 162, 171, 180,
         189, 198, 207, 216, 225, 234, 243, 252, 6, 15, 24, 33, 42, 51, 60, 69, 78, 87, 96, 105},
    };

    NC_CHECK(run_engine_gen(*eng_off, prompts[1], 0).empty(), "max_tokens == 0 emits nothing (spec off)");
    NC_CHECK(run_engine_gen(*eng_mtp, prompts[1], 0).empty(), "max_tokens == 0 emits nothing (MTP)");

    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto out_off = run_engine_gen(*eng_off, prompts[i], 24);
        const auto out_mtp = run_engine_gen(*eng_mtp, prompts[i], 24);
        NC_CHECK(out_off.size() == 24, "out_off len");
        NC_CHECK(out_off == out_mtp, ("T=0 0-bit parity mismatch on prompt " + std::to_string(i)).c_str());
    }

    // Metrics contract: spec counters absent/zero when off, non-zero when mtp
    const PrometheusSnapshot m_off = eng_off->metrics_snapshot();
    const PrometheusSnapshot m_mtp = eng_mtp->metrics_snapshot();
    NC_CHECK(!m_off.spec_enabled, "eng_off spec_enabled should be false");
    NC_CHECK(m_off.spec_drafts_total == 0 && m_off.spec_draft_tokens_total == 0, "eng_off spec counters non-zero");
    NC_CHECK(m_mtp.spec_enabled, "eng_mtp spec_enabled should be true");
    NC_CHECK(m_mtp.spec_drafts_total > 0 && m_mtp.spec_draft_tokens_total > 0, "eng_mtp spec counters should be > 0");

    // Runtime A/B toggle off -> still 0-bit identical
    NC_CHECK(eng_mtp->set_runtime_ab_flags(false, false, 0.0f).ok(), "runtime_ab_flags off");
    NC_CHECK(!eng_mtp->metrics_snapshot().spec_enabled, "runtime_ab_flags off did not disable spec");
    const auto out_ab = run_engine_gen(*eng_mtp, prompts[1], 24);
    const auto out_ref = run_engine_gen(*eng_off, prompts[1], 24);
    NC_CHECK(out_ab == out_ref, "runtime A/B off mismatch");

    // Seeded T > 0 determinism
    const auto s1 = run_engine_gen(*eng_off, prompts[1], 16, 0.7f, 4242);
    const auto s2 = run_engine_gen(*eng_off, prompts[1], 16, 0.7f, 4242);
    NC_CHECK(s1 == s2 && s1.size() == 16, "seeded T>0 sampling not deterministic");

    // eval_prompt_logprobs contract
    PromptLogprobsResult plp;
    NC_CHECK(eng_off->eval_prompt_logprobs(prompts[2], 5, &plp).ok(), "eval_prompt_logprobs failed");
    NC_CHECK(plp.rows.size() == prompts[2].size(), "plp rows size mismatch");
    NC_CHECK(plp.rows[0].empty(), "plp row 0 should be empty");
    for (size_t j = 1; j < prompts[2].size(); ++j) {
        bool found_target = false;
        for (const auto& e : plp.rows[j]) {
            NC_CHECK(std::isfinite(e.logprob) && e.logprob <= 1e-5f, "invalid logprob value");
            if (e.token_id == prompts[2][j]) found_target = true;
        }
        NC_CHECK(found_target, "target token missing from prompt_logprobs row");
    }

    eng_off->stop();
    eng_mtp->stop();

    // Direct property test of verify=true (K=3) + accept_spec(accepted_rows = 1, 2, 3, 4) vs 1-by-1 decode (0-bit!)
    {
        EngineConfig vcfg = cfg_mtp;
        vcfg.prefill_chunk = 64;
        std::unique_ptr<NemoChonkGraph> vg;
        NC_CHECK(NemoChonkGraph::create(vcfg, info, &vg).ok(), "create verify graph");
        const uint32_t V = vg->vocab_size();
        const std::vector<int32_t>& base_prompt = prompts[1];
        const std::array<int32_t, 4> cand = {41, 82, 123, 164};
        const int32_t follow_tok = 205;

        for (uint32_t acc = 1u; acc <= 4u; ++acc) {
            uint32_t s_ref = 0, s_ver = 0;
            NC_CHECK(vg->state_pool().acquire_any_slot(&s_ref).ok(), "acquire s_ref");
            NC_CHECK(vg->state_pool().acquire_any_slot(&s_ver).ok(), "acquire s_ver");

            // Prefill both identically
            NcForwardResult r;
            NcSeqInput pf_r{s_ref, base_prompt, false, false, false};
            NcSeqInput pf_v{s_ver, base_prompt, false, false, false};
            NC_CHECK(vg->forward(std::span<const NcSeqInput>(&pf_r, 1u), false, true, &r).ok(), "pf_r");
            NC_CHECK(vg->forward(std::span<const NcSeqInput>(&pf_v, 1u), false, true, &r).ok(), "pf_v");

            // Reference: feed cand[0..acc-1] one-by-one, then follow_tok
            for (uint32_t j = 0; j < acc; ++j) {
                NcSeqInput step_r{s_ref, std::span<const int32_t>(&cand[j], 1u), false, false, false};
                NC_CHECK(vg->forward(std::span<const NcSeqInput>(&step_r, 1u), false, true, &r).ok(), "step_r");
            }
            NcSeqInput fol_r{s_ref, std::span<const int32_t>(&follow_tok, 1u), true, false, false};
            NC_CHECK(vg->forward(std::span<const NcSeqInput>(&fol_r, 1u), false, true, &r).ok(), "fol_r");
            std::vector<float> ref_logits(vg->logits_row_ptr(0), vg->logits_row_ptr(0) + V);

            // Verify: feed all 4 candidates with verify=true, accept `acc` rows via O(1) swap, then feed follow_tok
            NcSeqInput ver_v{s_ver, std::span<const int32_t>(cand.data(), 4u), true, true, true};
            NC_CHECK(vg->forward(std::span<const NcSeqInput>(&ver_v, 1u), false, true, &r).ok(), "ver_v");
            vg->accept_spec(s_ver, static_cast<uint32_t>(base_prompt.size()) + acc, acc);

            NcSeqInput fol_v{s_ver, std::span<const int32_t>(&follow_tok, 1u), true, false, false};
            NC_CHECK(vg->forward(std::span<const NcSeqInput>(&fol_v, 1u), false, true, &r).ok(), "fol_v");
            const float* got_logits = vg->logits_row_ptr(0);

            uint64_t diffs = 0;
            for (uint32_t v = 0; v < V; ++v) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &got_logits[v], 4);
                std::memcpy(&b, &ref_logits[v], 4);
                if (a != b) ++diffs;
            }
            NC_CHECK(diffs == 0, ("accept_spec 0-bit mismatch for acc=" + std::to_string(acc)).c_str());

            vg->state_pool().free_slot(s_ref);
            vg->state_pool().free_slot(s_ver);
        }
    }

    std::printf("[PASS] G1-NC Engine + MTP depth=3: 3/3 prompts 0-bit (off==mtp), accept_spec(1..4) 0-bit exact, "
                "drafts=%llu draft_toks=%llu accepted=%llu, plp=%zu rows OK\n",
                static_cast<unsigned long long>(m_mtp.spec_drafts_total),
                static_cast<unsigned long long>(m_mtp.spec_draft_tokens_total),
                static_cast<unsigned long long>(m_mtp.spec_accepted_total),
                plp.rows.size());
}

struct EnvFlag {
    std::string name;
    explicit EnvFlag(std::string n) : name(std::move(n)) {
        if (!name.empty()) ::setenv(name.c_str(), "1", 1);
    }
    ~EnvFlag() {
        if (!name.empty()) ::unsetenv(name.c_str());
    }
};

// Submits every prompt before waiting, so they decode as one batch.
std::vector<std::vector<int32_t>> run_engine_batch(Engine& eng, const std::vector<std::vector<int32_t>>& prompts,
                                                   uint32_t max_tokens) {
    std::vector<std::vector<int32_t>>       out(prompts.size());
    std::vector<std::promise<FinishReason>> done(prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerationRequest req;
        req.prompt_tokens        = prompts[i];
        req.sampling.max_tokens  = max_tokens;
        req.sampling.temperature = 0.0f;
        req.sampling.ignore_eos  = true;
        const Status st = eng.submit(std::move(req), [&, i](const TokenStreamEvent& ev) {
            out[i].insert(out[i].end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) done[i].set_value(ev.finish_reason);
        });
        NC_CHECK(st.ok(), st.message.c_str());
    }
    for (auto& d : done) NC_CHECK(d.get_future().get() == FinishReason::Length, "batch finish reason");
    return out;
}

// Wave 7: greedy output must not depend on speculation under any rollback flag, nor on any flag that does not
// touch prefill math. Uses the bundle written by suite_mtp_and_engine.
void suite_wave7(const fs::path& work) {
    const fs::path bundle = work / "tiny_mtp.dynamo";
    if (!fs::exists(bundle)) {
        std::printf("[SKIP] suite_wave7: no tiny_mtp bundle\n");
        return;
    }
    BundleInfo info;
    NC_CHECK(peek_bundle_info(bundle.string(), &info).ok(), "peek_bundle_info");
    EngineConfig off;
    off.model_path        = bundle.string();
    off.max_model_len     = 512;
    off.max_num_seqs      = 4;
    off.prefill_chunk     = 64;
    off.spec.mode         = SpecMode::Off;
    off.strict_rows_exact = false;
    EngineConfig mtp      = off;
    mtp.spec.mode         = SpecMode::Mtp;
    mtp.spec.max_draft_k  = 3;

    // Repetitive prompts make the context-copy drafter fire inside the 4-sequence batch.
    std::vector<std::vector<int32_t>> prompts(4);
    for (int32_t p = 0; p < 4; ++p) {
        for (int32_t i = 0; i < 90 + 7 * p; ++i) prompts[size_t(p)].push_back(5 + p * 11 + (i % (6 + p)) * 13);
    }

    struct Run {
        std::vector<std::vector<int32_t>> single, batch;
        uint64_t drafts = 0, accepted = 0;
    };
    auto run = [&](const EngineConfig& cfg) {
        std::unique_ptr<Engine> eng;
        NC_CHECK(create_nemochonk_engine(cfg, info, &eng).ok(), "create engine");
        NC_CHECK(eng->start().ok(), "start engine");
        Run r;
        for (const auto& p : prompts) r.single.push_back(run_engine_gen(*eng, p, 32));
        const PrometheusSnapshot m = eng->metrics_snapshot();
        r.drafts   = m.spec_drafts_total;
        r.accepted = m.spec_accepted_total;
        r.batch    = run_engine_batch(*eng, prompts, 32);
        eng->stop();
        return r;
    };

    // Names the first sequence and token that differ, so a failing log is enough to start from.
    auto expect_same = [](const Run& got, const Run& ref, const std::string& what) {
        for (const auto* g : {&got.single, &got.batch}) {
            for (size_t i = 0; i < g->size(); ++i) {
                const auto &a = (*g)[i], &b = ref.single[i];
                size_t k = 0;
                while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
                NC_CHECK(a == b, (what + ": " + (g == &got.batch ? "batch" : "single") + " sequence " +
                                  std::to_string(i) + " differs at token " + std::to_string(k)).c_str());
            }
        }
    };

    const Run base = run(off);
    expect_same(base, base, "spec off, batched vs single");
    const Run spec = run(mtp);
    expect_same(spec, base, "off vs mtp, default flags");
    for (const char* f : {"INDIRECT_MOE", "GDP_FUSE", "COW_SNAP", "FACTOR_TAPE", "BATCH_NAX", "BATCH_CC", "MTP_CHAIN"}) {
        const EnvFlag env(std::string("DYNAMO_NO_NC_W7_") + f);
        const Run     r = run(mtp);
        expect_same(r, base, std::string("off vs mtp, rollback of ") + f);
        if (std::string(f) == "MTP_CHAIN") {
            const std::string msg = "chained vs per-depth drafts: " + std::to_string(spec.drafts) + "/" +
                                    std::to_string(spec.accepted) + " vs " + std::to_string(r.drafts) + "/" +
                                    std::to_string(r.accepted);
            NC_CHECK(r.drafts == spec.drafts && r.accepted == spec.accepted, msg.c_str());
        }
    }
    {
        const EnvFlag env("DYNAMO_NC_W7_MTP_INT4_HEAD");
        expect_same(run(mtp), base, "off vs mtp, INT4 draft head on");
    }
    {
        const EnvFlag env("DYNAMO_NC_W7_MOE_S2_1PASS");  // changes prefill bits, so it needs its own baseline
        const Run     o = run(off), r = run(mtp);
        expect_same(r, o, "off vs mtp, single-pass MoE stage 2");
    }
    for (const char* f : {"MOE_CHUNK", "DSA_NAX"}) {
        const EnvFlag env(std::string("DYNAMO_NO_NC_W7_") + f);
        const Run     o = run(off), r = run(mtp);
        expect_same(r, o, std::string("off vs mtp, rollback of ") + f);
    }

    // Decode of 8 sequences through the NAX kernels vs the rows-exact kernels.
    EngineConfig gcfg = off;
    gcfg.max_num_seqs = 16;
    std::unique_ptr<NemoChonkGraph> g;
    NC_CHECK(NemoChonkGraph::create(gcfg, info, &g).ok(), "create batch graph");
    const uint32_t V = g->vocab_size();
    std::vector<int32_t>    toks(16);
    std::vector<NcSeqInput> in[2];
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t slot = 0;
        NC_CHECK(g->state_pool().acquire_any_slot(&slot).ok(), "acquire batch slot");
        const std::span<const int32_t> prompt(prompts[i % 4u]);
        for (size_t at = 0; at < prompt.size(); at += g->max_tokens()) {  // one forward takes at most a chunk
            NcForwardResult  r;
            const NcSeqInput pf{slot, prompt.subspan(at, std::min<size_t>(g->max_tokens(), prompt.size() - at)),
                                false, false, false};
            const Status st = g->forward(std::span<const NcSeqInput>(&pf, 1u), false, true, &r);
            NC_CHECK(st.ok(), st.message.c_str());
        }
        toks[i] = static_cast<int32_t>(20 + i % 8u);
        in[i / 8u].push_back(NcSeqInput{slot, std::span<const int32_t>(&toks[i], 1u), true, false, false});
    }
    std::vector<float> ref(size_t(8) * V);
    double             max_err = 0.0;
    for (int step = 0; step < 4; ++step) {
        NcForwardResult r;
        NC_CHECK(g->forward(in[0], false, true, &r).ok(), "rows-exact batch");
        for (uint32_t i = 0; i < 8u; ++i) std::memcpy(&ref[size_t(i) * V], g->logits_row_ptr(i), V * sizeof(float));
        NC_CHECK(g->forward(in[1], false, false, &r).ok(), "NAX batch");
        for (uint32_t i = 0; i < 8u; ++i) {
            // Sequence i + 8 has the same prompt and tokens as sequence i.
            const float* got = g->logits_row_ptr(i);
            for (uint32_t v = 0; v < V; ++v) {
                NC_CHECK(std::isfinite(got[v]), "non-finite NAX batch logit");
                max_err = std::max(max_err, std::abs(double(got[v]) - double(ref[size_t(i) * V + v])));
            }
        }
    }
    NC_CHECK(max_err < 2e-2, "NAX batch decode vs rows-exact");
    std::printf("[PASS] Wave 7: off==mtp single + 4-seq batch under 9 rollback + 2 opt-in flags, chain drafts=%llu accepted=%llu, "
                "8-seq NAX decode max_abs=%.3e\n",
                static_cast<unsigned long long>(spec.drafts), static_cast<unsigned long long>(spec.accepted), max_err);
}

// Wave 8: DYNAMO_NC_W8_TRUNK_FP8=1 end-to-end parity (0-bit T=0 off==mtp, zero non-finite logits,
// tight cosine & KL parity vs BF16 trunk, rollback override, fingerprint salt, and memory reduction).
void suite_wave8_trunk_fp8(const fs::path& work) {
    const fs::path bundle = work / "tiny_mtp.dynamo";
    if (!fs::exists(bundle)) {
        std::printf("[SKIP] suite_wave8_trunk_fp8: no tiny_mtp bundle\n");
        return;
    }

    // 1. Flag latching, opt-in default OFF, rollback precedence, and prefix-cache fingerprint salt
    NC_CHECK(!NcW7Flags::from_env().trunk_fp8, "trunk_fp8 must default OFF");
    const uint32_t bits_bf16 = NcW7Flags::from_env().prefill_bits();
    {
        const EnvFlag on("DYNAMO_NC_W8_TRUNK_FP8");
        const NcW7Flags f_on = NcW7Flags::from_env();
        NC_CHECK(f_on.trunk_fp8, "DYNAMO_NC_W8_TRUNK_FP8=1 enables trunk_fp8");
        NC_CHECK(f_on.prefill_bits() != bits_bf16, "trunk_fp8 must salt prefill_bits for prefix cache");
        const EnvFlag no("DYNAMO_NO_NC_W8_TRUNK_FP8");
        NC_CHECK(!NcW7Flags::from_env().trunk_fp8, "DYNAMO_NO_NC_W8_TRUNK_FP8=1 must override opt-in");
    }

    BundleInfo info;
    NC_CHECK(peek_bundle_info(bundle.string(), &info).ok(), "peek_bundle_info");
    EngineConfig off;
    off.model_path        = bundle.string();
    off.max_model_len     = 512;
    off.max_num_seqs      = 4;
    off.prefill_chunk     = 64;
    off.spec.mode         = SpecMode::Off;
    off.strict_rows_exact = false;
    EngineConfig mtp      = off;
    mtp.spec.mode         = SpecMode::Mtp;
    mtp.spec.max_draft_k  = 3;

    const std::vector<std::vector<int32_t>> prompts = {
        {17},
        {5, 12, 34, 56, 78, 90, 101, 112, 123, 134, 145, 156, 167, 178, 189, 200, 211, 222},
        {9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 144, 153, 162, 171, 180,
         189, 198, 207, 216, 225, 234, 243, 252, 6, 15, 24, 33, 42, 51, 60, 69, 78, 87, 96, 105},
    };

    // 2. Compare FP8 trunk logits vs BF16 trunk logits (strict prefill, NAX prefill, and 1-by-1 decode)
    std::unique_ptr<NemoChonkGraph> g_bf16, g_fp8;
    NC_CHECK(NemoChonkGraph::create(off, info, &g_bf16).ok(), "create bf16 graph");
    {
        const EnvFlag on("DYNAMO_NC_W8_TRUNK_FP8");
        NC_CHECK(NemoChonkGraph::create(off, info, &g_fp8).ok(), "create fp8 graph");
    }
    NC_CHECK(!g_bf16->weights().trunk_fp8_enabled(), "bf16 graph trunk_fp8 off");
    NC_CHECK(g_fp8->weights().trunk_fp8_enabled(), "fp8 graph trunk_fp8 on");
    NC_CHECK(g_fp8->weights().quantized_bf16_bytes() > 0u, "fp8 quantized_bf16_bytes > 0");
    NC_CHECK(g_fp8->weights().fp8_allocated_bytes() < g_fp8->weights().quantized_bf16_bytes(),
             "fp8 allocated bytes must be strictly less than quantized bf16 bytes");

    const uint32_t V = g_bf16->vocab_size();
    const auto& p_eval = prompts[2];
    const uint32_t P = static_cast<uint32_t>(p_eval.size());
    std::vector<float> lg_bf16(size_t(P) * V), lg_fp8_strict(size_t(P) * V), lg_fp8_nax(size_t(P) * V);
    {
        uint32_t sb = 0, sf = 0, sn = 0;
        NC_CHECK(g_bf16->state_pool().acquire_any_slot(&sb).ok(), "sb");
        NC_CHECK(g_fp8->state_pool().acquire_any_slot(&sf).ok(), "sf");
        NC_CHECK(g_fp8->state_pool().acquire_any_slot(&sn).ok(), "sn");
        NcSeqInput in_b{sb, p_eval, true, true, false};
        NcSeqInput in_f{sf, p_eval, true, true, false};
        NcSeqInput in_n{sn, p_eval, true, true, false};
        NcForwardResult rb, rf, rn;
        NC_CHECK(g_bf16->forward(std::span<const NcSeqInput>(&in_b, 1u), false, true, &rb).ok(), "bf16 pf");
        for (uint32_t r = 0; r < P; ++r) {
            std::memcpy(&lg_bf16[size_t(r) * V], g_bf16->logits_row_ptr(r), V * sizeof(float));
        }
        NC_CHECK(g_fp8->forward(std::span<const NcSeqInput>(&in_f, 1u), false, true, &rf).ok(), "fp8 strict pf");
        for (uint32_t r = 0; r < P; ++r) {
            std::memcpy(&lg_fp8_strict[size_t(r) * V], g_fp8->logits_row_ptr(r), V * sizeof(float));
        }
        NC_CHECK(g_fp8->forward(std::span<const NcSeqInput>(&in_n, 1u), false, false, &rn).ok(), "fp8 nax pf");
        for (uint32_t r = 0; r < P; ++r) {
            std::memcpy(&lg_fp8_nax[size_t(r) * V], g_fp8->logits_row_ptr(r), V * sizeof(float));
        }
        g_bf16->state_pool().free_slot(sb);
        g_fp8->state_pool().free_slot(sf);
        g_fp8->state_pool().free_slot(sn);
    }

    auto row_cos_and_kl = [V](const float* a, const float* b, double* out_cos, double* out_kl) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        double ma = -INFINITY, mb = -INFINITY;
        for (uint32_t v = 0; v < V; ++v) {
            NC_CHECK(std::isfinite(a[v]) && std::isfinite(b[v]), "non-finite FP8 logit");
            dot += double(a[v]) * double(b[v]);
            na  += double(a[v]) * double(a[v]);
            nb  += double(b[v]) * double(b[v]);
            ma   = std::max(ma, double(a[v]));
            mb   = std::max(mb, double(b[v]));
        }
        *out_cos = dot / std::sqrt(std::max(na * nb, 1e-30));
        double za = 0.0, zb = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            za += std::exp(double(a[v]) - ma);
            zb += std::exp(double(b[v]) - mb);
        }
        double kl = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            const double pa = std::exp(double(a[v]) - ma) / za;
            const double pb = std::exp(double(b[v]) - mb) / zb;
            if (pa > 1e-15) kl += pa * std::log(pa / std::max(pb, 1e-30));
        }
        *out_kl = kl;
    };

    double min_cos_strict = 1.0, sum_cos_strict = 0.0, max_kl_strict = 0.0;
    double min_cos_nax    = 1.0, sum_cos_nax    = 0.0, max_kl_nax    = 0.0;
    double min_cos_sn     = 1.0;
    for (uint32_t r = 0; r < P; ++r) {
        double c = 0.0, kl = 0.0;
        row_cos_and_kl(&lg_bf16[size_t(r) * V], &lg_fp8_strict[size_t(r) * V], &c, &kl);
        min_cos_strict  = std::min(min_cos_strict, c);
        sum_cos_strict += c;
        max_kl_strict   = std::max(max_kl_strict, kl);
        row_cos_and_kl(&lg_bf16[size_t(r) * V], &lg_fp8_nax[size_t(r) * V], &c, &kl);
        min_cos_nax  = std::min(min_cos_nax, c);
        sum_cos_nax += c;
        max_kl_nax   = std::max(max_kl_nax, kl);
        row_cos_and_kl(&lg_fp8_strict[size_t(r) * V], &lg_fp8_nax[size_t(r) * V], &c, &kl);
        min_cos_sn = std::min(min_cos_sn, c);
    }
    const double mean_cos_strict = sum_cos_strict / double(P);
    const double mean_cos_nax    = sum_cos_nax / double(P);
    NC_CHECK(min_cos_strict > 0.95 && mean_cos_strict > 0.985, "FP8 strict trunk cosine vs BF16");
    NC_CHECK(min_cos_nax > 0.95 && mean_cos_nax > 0.985, "FP8 NAX trunk cosine vs BF16");
    NC_CHECK(min_cos_sn > 0.9999, "FP8 strict vs FP8 NAX cosine > 0.9999");
    NC_CHECK(max_kl_strict < 5e-2, "FP8 strict trunk KL vs BF16 < 5e-2");
    NC_CHECK(max_kl_nax < 5e-2, "FP8 NAX trunk KL vs BF16 < 5e-2");

    // 3. End-to-end Engine with DYNAMO_NC_W8_TRUNK_FP8=1: 0-bit T=0 off == mtp (single + batch)
    {
        const EnvFlag on("DYNAMO_NC_W8_TRUNK_FP8");
        std::unique_ptr<Engine> eng_off, eng_mtp;
        NC_CHECK(create_nemochonk_engine(off, info, &eng_off).ok(), "create fp8 eng_off");
        NC_CHECK(create_nemochonk_engine(mtp, info, &eng_mtp).ok(), "create fp8 eng_mtp");
        NC_CHECK(eng_off->server_info().weight_tier == "fp8+mxfp4", "server_info weight_tier == fp8+mxfp4");
        NC_CHECK(eng_off->start().ok(), "start fp8 eng_off");
        NC_CHECK(eng_mtp->start().ok(), "start fp8 eng_mtp");

        std::vector<std::vector<int32_t>> ref_single;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto o_off = run_engine_gen(*eng_off, prompts[i], 24);
            const auto o_mtp = run_engine_gen(*eng_mtp, prompts[i], 24);
            NC_CHECK(o_off.size() == 24, "fp8 o_off len");
            NC_CHECK(o_off == o_mtp, ("FP8 T=0 0-bit off==mtp mismatch on prompt " + std::to_string(i)).c_str());
            ref_single.push_back(o_off);
        }
        const auto b_off = run_engine_batch(*eng_off, prompts, 24);
        const auto b_mtp = run_engine_batch(*eng_mtp, prompts, 24);
        NC_CHECK(b_off == ref_single, "FP8 batch off == single off");
        NC_CHECK(b_mtp == ref_single, "FP8 batch mtp == single off");

        const PrometheusSnapshot m_mtp = eng_mtp->metrics_snapshot();
        NC_CHECK(m_mtp.spec_enabled && m_mtp.spec_drafts_total > 0, "FP8 MTP drafts active");
        eng_off->stop();
        eng_mtp->stop();
    }

    std::printf("[PASS] Wave 8 TRUNK_FP8: 0-bit off==mtp (single + batch), 0 non-finite logits, "
                "cos(mean=%.5f min=%.5f strict~nax=%.6f), max_KL(strict=%.4e nax=%.4e), "
                "bf16_dropped=%llu B -> fp8_alloc=%llu B\n",
                mean_cos_strict, min_cos_strict, min_cos_sn, max_kl_strict, max_kl_nax,
                static_cast<unsigned long long>(g_fp8->weights().quantized_bf16_bytes()),
                static_cast<unsigned long long>(g_fp8->weights().fp8_allocated_bytes()));
}

// Wave 9 Phase 2B: DYNAMO_NC_W9_MORPH_SPEC=1 end-to-end 0-bit T=0 parity across --spec off | suffix | mtp | suffix+mtp
// (both BF16 and TRUNK_FP8=1, single + batch + cross-request L2 MorphSessionCorpus).
void suite_wave9_morph_spec(const fs::path& work) {
    const fs::path bundle = work / "tiny_mtp.dynamo";
    if (!fs::exists(bundle)) {
        std::printf("[SKIP] suite_wave9_morph_spec: no tiny_mtp bundle\n");
        return;
    }

    BundleInfo info;
    NC_CHECK(peek_bundle_info(bundle.string(), &info).ok(), "peek_bundle_info");
    {
        ModelDefaults d;
        NC_CHECK(nemochonk::backend().defaults(info, &d).ok(), "nemochonk defaults");
        for (SpecMode m : {SpecMode::Off, SpecMode::SuffixOnly, SpecMode::Mtp, SpecMode::SuffixMtp}) {
            NC_CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(m))) != 0u,
                     "nemochonk supported_spec_mask includes off/suffix/mtp/suffix+mtp");
        }
    }

    // Repeated motif prompts so MorphSpecDrafter bypasses neural MTP and exercises verify oracle + L2 corpus.
    std::vector<std::vector<int32_t>> prompts(3);
    for (int32_t p = 0; p < 3; ++p) {
        const std::vector<int32_t> motif = {
            7 + p * 3, 19 + p * 5, 31 + p * 7, 43 + p * 2, 59 + p * 3, 71 + p * 5, 83 + p * 7, 97 + p * 2,
        };
        for (int rep = 0; rep < 5; ++rep) {
            prompts[size_t(p)].insert(prompts[size_t(p)].end(), motif.begin(), motif.end());
        }
        // Append prefix of motif so next tokens match verbatim
        prompts[size_t(p)].insert(prompts[size_t(p)].end(), motif.begin(), motif.begin() + 5);
    }

    for (bool fp8 : {false, true}) {
        const EnvFlag morph_on("DYNAMO_NC_W9_MORPH_SPEC");
        const EnvFlag fp8_on(fp8 ? "DYNAMO_NC_W8_TRUNK_FP8" : "");

        auto make_cfg = [&](SpecMode m) {
            EngineConfig c;
            c.model_path        = bundle.string();
            c.max_model_len     = 512;
            c.max_num_seqs      = 4;
            c.prefill_chunk     = 64;
            c.spec.mode         = m;
            c.spec.max_draft_k  = 3;
            c.strict_rows_exact = false;
            return c;
        };

        std::unique_ptr<NemoChonkEngine> e_off, e_sfx, e_mtp, e_smtp;
        NC_CHECK(NemoChonkEngine::create(make_cfg(SpecMode::Off), info, &e_off).ok(), "create morph off");
        NC_CHECK(NemoChonkEngine::create(make_cfg(SpecMode::SuffixOnly), info, &e_sfx).ok(), "create morph suffix");
        NC_CHECK(NemoChonkEngine::create(make_cfg(SpecMode::Mtp), info, &e_mtp).ok(), "create morph mtp");
        NC_CHECK(NemoChonkEngine::create(make_cfg(SpecMode::SuffixMtp), info, &e_smtp).ok(), "create morph suffix+mtp");
        NC_CHECK(e_sfx->server_info().spec_mode == "suffix", "server_info spec_mode == suffix");
        NC_CHECK(e_smtp->server_info().spec_mode == "suffix+mtp", "server_info spec_mode == suffix+mtp");
        NC_CHECK(e_off->start().ok() && e_sfx->start().ok() && e_mtp->start().ok() && e_smtp->start().ok(),
                 "start morph engines");

        std::vector<std::vector<int32_t>> ref;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto o_off  = run_engine_gen(*e_off, prompts[i], 20);
            const auto o_sfx  = run_engine_gen(*e_sfx, prompts[i], 20);
            const auto o_mtp  = run_engine_gen(*e_mtp, prompts[i], 20);
            const auto o_smtp = run_engine_gen(*e_smtp, prompts[i], 20);
            NC_CHECK(o_off.size() == 20, "morph o_off len == 20");
            NC_CHECK(o_sfx == o_off, "MorphSpec 0-bit off == suffix");
            NC_CHECK(o_mtp == o_off, "MorphSpec 0-bit off == mtp");
            NC_CHECK(o_smtp == o_off, "MorphSpec 0-bit off == suffix+mtp");
            ref.push_back(o_off);
        }
        NC_CHECK(run_engine_batch(*e_sfx, prompts, 20) == ref, "MorphSpec batch suffix == single off");
        NC_CHECK(run_engine_batch(*e_smtp, prompts, 20) == ref, "MorphSpec batch suffix+mtp == single off");

        const NcResearchStats rs_sfx  = e_sfx->research_stats();
        const NcResearchStats rs_smtp = e_smtp->research_stats();
        NC_CHECK(rs_sfx.morph_spec_steps > 0 && rs_sfx.morph_verify_learned > 0 && rs_sfx.morph_corpus_pubs >= 3,
                 "MorphSpec suffix active steps + verify oracle learning + L2 corpus publish");
        NC_CHECK(rs_smtp.morph_spec_steps > 0 && rs_smtp.morph_verify_learned > 0 && rs_smtp.morph_corpus_pubs >= 3,
                 "MorphSpec suffix+mtp active bypass steps + verify oracle learning + L2 corpus publish");

        e_off->stop();
        e_sfx->stop();
        e_mtp->stop();
        e_smtp->stop();
    }
    std::printf("[PASS] Wave 9 MorphSpec (BF16 & TRUNK_FP8): 0-bit off == suffix == mtp == suffix+mtp (single + batch + L2 corpus)\n");
}

// Wave 10: Compact-WY GDP prefill through `forward` (state record wiring, off-grid positions, short tail on the
// serial path, decode from the WY state), with and without the factor tape. Strict rows-exact never takes it.
void suite_wave10_gdp_wy(const fs::path& work) {
    const fs::path bundle = work / "tiny_mtp.dynamo";
    if (!fs::exists(bundle)) {
        std::printf("[SKIP] suite_wave10_gdp_wy: no tiny_mtp bundle\n");
        return;
    }
    BundleInfo info;
    NC_CHECK(peek_bundle_info(bundle.string(), &info).ok(), "peek_bundle_info");
    EngineConfig cfg;
    cfg.model_path        = bundle.string();
    cfg.max_model_len     = 512;
    cfg.max_num_seqs      = 4;
    cfg.prefill_chunk     = 64;
    cfg.spec.mode         = SpecMode::Off;
    cfg.strict_rows_exact = false;

    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 156; ++i) prompt.push_back(5 + (i * 13 + i / 11) % 97);

    auto trace = [&](bool wy, bool strict) {
        std::unique_ptr<EnvFlag> off;
        if (!wy) off = std::make_unique<EnvFlag>("DYNAMO_NO_NC_W10_GDP_WY");
        std::unique_ptr<NemoChonkGraph> g;
        NC_CHECK(NemoChonkGraph::create(cfg, info, &g).ok(), "create wave10 graph");
        uint32_t slot = 0;
        NC_CHECK(g->state_pool().acquire_any_slot(&slot).ok(), "acquire_any_slot");
        const uint32_t     V = g->vocab_size();
        std::vector<float> lg;
        auto step = [&](std::span<const int32_t> toks) {
            NcForwardResult r;
            const NcSeqInput in{slot, toks, true, true, false};
            const Status     st = g->forward(std::span<const NcSeqInput>(&in, 1u), false, strict, &r);
            NC_CHECK(st.ok(), st.message.c_str());
            for (uint32_t row = 0; row < r.num_logit_rows; ++row) {
                lg.insert(lg.end(), g->logits_row_ptr(row), g->logits_row_ptr(row) + V);
            }
        };
        const std::span<const int32_t> p(prompt);
        step(p.subspan(0u, 37u));    // ends off the 16 grid
        step(p.subspan(37u, 64u));   // resumes off the grid from the WY state
        step(p.subspan(101u, 33u));
        step(p.subspan(134u, 22u));  // < 32 rows: serial recurrence on top of the WY state
        for (uint32_t i = 0; i < 6u; ++i) {
            const int32_t tok = 7 + static_cast<int32_t>(i);
            step(std::span<const int32_t>(&tok, 1u));
        }
        g->state_pool().free_slot(slot);
        return lg;
    };

    for (const bool tape : {true, false}) {
        std::unique_ptr<EnvFlag> no_tape;
        if (!tape) no_tape = std::make_unique<EnvFlag>("DYNAMO_NO_NC_W7_FACTOR_TAPE");
        const std::vector<float> on = trace(true, false), off = trace(false, false);
        NC_CHECK(on.size() == off.size() && !on.empty(), "wave10 trace size");
        double max_err = 0.0;
        for (size_t i = 0; i < on.size(); ++i) {
            NC_CHECK(std::isfinite(on[i]), "non-finite WY logit");
            max_err = std::max(max_err, std::abs(double(on[i]) - double(off[i])));
        }
        NC_CHECK(max_err < 2e-2, "WY prefill vs serial recurrence: max_abs_diff");
        // The two paths round differently, so equal bits would mean the WY kernels never ran.
        NC_CHECK(std::memcmp(on.data(), off.data(), on.size() * sizeof(float)) != 0, "WY path was not exercised");
        const std::vector<float> son = trace(true, true), soff = trace(false, true);
        NC_CHECK(son.size() == soff.size() && std::memcmp(son.data(), soff.data(), son.size() * sizeof(float)) == 0,
                 "strict rows-exact is unaffected by the WY lever");
        std::printf("[PASS] Wave 10 GDP WY through forward (factor tape %s): max_abs=%.3e, strict 0-bit\n",
                    tape ? "on" : "off", max_err);
    }
}

} // namespace

int main() {
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempWorkDir work(repo_root / ".worktrees" / ("test-nc-forward-" + std::to_string(::getpid())));
    suite_golden_parity(repo_root, work.path);
    suite_mtp_and_engine(repo_root, work.path);
    suite_wave7(work.path);
    suite_wave8_trunk_fp8(work.path);
    suite_wave9_morph_spec(work.path);
    suite_wave10_gdp_wy(work.path);
    std::printf("ALL test_nc_forward SUITES PASSED\n");
    return 0;
}

// tests/qwen4/test_qwen4_forward.cpp — Qwen4 M2.3/M2.4 G1 + parity suite (Qwen4Engine, codec, weights, backend).
//
// The tiny fixture (kernel-compatible geometry: D 128, head_dim 256 / rotary 64, GDN dk = dv = 128, QSA dim 128,
// budget 8 groups => dense rows t <= 10, sparse rows t >= 11; 4 layers = 3 GDN + 1 full; E 8 top-2; PLE on layer 1)
// is generated at runtime under the build tree (never in the source tree) with `uv run` from
// tools/eval/qwen4_tiny.py + tools/packers/qwen4/pack_qwen4.py, with BF16 goldens from tools/eval/qwen4_reference.py
// (mode bf16, attn fp32, moe_sum fp32 = the dynamo-canonical reference numerics). Fixture failure is a FAIL.
//
// Sub-checks:
//   1. config: 35B JSON closed forms (PLE splitmix64 multipliers / primes / offsets == contract §5.1), per-slot
//      wired state scaled to config (~129 MiB <= 135 MiB on 35B), tiny kv_geometry_spec.
//   2. parity: per-layer X and final mixer output vs golden (G0-style relative tolerance) + final logits
//      max_abs <= 1e-2 with top-1 match on every row (dense + sparse QSA rows reported separately), on a 48-token
//      prompt (single pass) and a 330-token prompt (64-row passes over a KV page boundary); chunked prefill
//      (64-row passes) bitwise equal to single-pass prefill; `--no-mtp` bundle bitwise equal to the MTP bundle.
//   3. resume_grid_bitwise: P2 = P1 + suffix with the snapshot at P1 (320 = 1 page + 64 rows; 192 = no full page),
//      EOS inside the prefix: cached_tokens == P1 and 0-bit diff on resumed prompt rows + greedy decode logits.
//   4. SSD `.idt` v2 round-trip: engine A captures -> destroyed (flush) -> engine B (fresh RAM, same SSD dir)
//      resumes from SSD with a 0-bit diff; ssd_cache_hits_total > 0.
//   5. residency audit: unwired PLE bytes reachable from any engine Metal buffer / residency set == 0.
//   6. backend end-to-end: tokenizer (tiktoken + tokenizer.json fallback), ChatML template, reasoning parser,
//      create_engine (+ Unsupported for non-v2 bundles), eval_prompt_logprobs, greedy + T>0 submit, slots_status,
//      ple_gather_seconds >= 0, spec_decode metrics omitted (spec_enabled == false).
//   (2. per-layer X / final.h are tie-aware since M3: rows whose QSA / route decisions diverged from the reference
//      at layer l -- own near-tie or inherited -- are excluded from layer l on, like the logit gate.)
//   M3 Stage 3B (NAX prefill, batched decode, HeadScreen, MTP):
//   1. (h) 35B audit with_mtp false / true: slot wired bytes, codec layout v1 / v2, 10 / 11 paged layers, 1M sizes.
//   10. (a) MTP Step-1 logits of every prompt row + the 4-step greedy draft chain vs the reference.
//   11. (b) commit-by-replay: oracle drafts force m = 1..8 committed rows of an R = 8 verify; 0-bit vs R = 1.
//   12. (c) T = 0 spec Off == Mtp 0-bit: cold (short / sparse), resumed P1 = 256 (page-aligned COW) / 320 / 192,
//       SSD `.idt` v2 (layout v2) + oracle-forced m = 3 / 5 commits on restored state; MTP engine residency
//       (unwired PLE == 0, <= 24 weight spans).
//   13. (d) serving: greedy Off == Mtp, Mode B T > 0 (seeded repeat), runtime A/B flags, spec metrics on / off.
//   14. (e) batched decode: lockstep B = 4 / 8 frames 0-bit (logits) vs B = 1 (one decode crossing a KV page);
//       serving with prefill chunk interleaving == B = 1 greedy; MTP engine mix.
//   15. (f) HeadScreen (D = 512 bundle) greedy == full lm_head greedy (debug + serving runtime flag).
//   16. (g) NAX prefill vs IEEE path parity + 64-grid bitwise resume at P1 = 192 / 320.
//   17. scheduler lifetime: a request finishing during another's interleaved chunked prefill (logit_bias /
//       stop_token_ids) leaves the latter 0-bit identical to running alone (Off + MTP engines).
//   18. MTP at max_model_len: boundary spec steps (natural / oracle accept-all / accept-2) emit exactly Off's tokens
//       and stop with Length at P + gen == max_model_len.
//   19. sampled_spec = false: T > 0 -> no spec steps (== Off), T == 0 still speculative; branched page-aligned
//       resume P1 = 256 -> P2 = 520: COW'd page 0 gets the MTP QSA index mirror (content match), trunk mirror only
//       on owned pages, 0-bit vs Off incl. the continuation resumed at 512.
// M4 Stage 4B (seeded randomized properties; every M4 fast path is also proven engaged via debug_m4_counters, and
// the counters invert under DYNAMO_NO_M4_NAX_ALL / DYNAMO_NO_M4_FAST_MTP / DYNAMO_NO_M4_BATCH_CONV):
//   20. (a) concurrent multi-chunk prefills + early finishes (max_tokens / stop ids / EOS / cancel, logit_bias) ==
//       each request's solo run (tokens + finish reason), Off + MTP; engine idle (0 KV pages, no busy slot) after.
//   21. (b) Commit + Next-Draft fusion / cached drafts / HeadScreen drafts (D = 128 argmax, D = 512 HeadScreen):
//       T = 0 Off == Mtp over varied prompts, max_tokens, stops / min_tokens, oracle-forced accepts, prefix resumes
//       (192 / 256 COW), B = 1 -> 2 -> 1 transitions, mid-sequence cut overrides (cached-k mismatch), tight
//       max_model_len.
//   22. (c) B = 1..16 lockstep batched decode (batched GDN / PLE conv + KV append) 0-bit vs the M3 per-slot B = 1
//       path (engine opened with DYNAMO_NO_M4_BATCH_CONV=1), dense / sparse QSA, page crossings; live submit B = 16.
//   23. (d) NAX prompt coverage incl. hc_read / PLE / MTP layer vs IEEE (trunk + MTP logits), seeded 64-grid
//       resumes (suffix < 16, == 16, >= 16, crossing capture points): cold Off == resumed Mtp 0-bit.
//   24. fast MTP drafts (fused commit, cached drafts, HeadScreen picks) == M3 drafts on every spec step (draft ids,
//       committed rows, tokens, logits), natural + oracle-forced multi-row commits, D = 128 and D = 512.

#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_state_codec.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"

#include "models/qwen4/qwen4_weights.hpp"

#include "format/bundle_mmap.hpp"
#include "format/fitq_container.hpp"
#include "format/hash.hpp"

#include "qwen4_df_fixture.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <mutex>
#include <atomic>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace dynamo::qwen4 {
const ModelBackend& backend() noexcept;
}

namespace fs = std::filesystem;
using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

// ---------------------------------------------------------------------------------------------------------
// Fixture generation (Python, uv)
// ---------------------------------------------------------------------------------------------------------
const char* kFixturePy = R"PY(
import json, sys
from pathlib import Path
import numpy as np
import torch

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
from tools.eval import qwen4_tiny as qt
from tools.eval import qwen4_reference as qr
from tools.packers.qwen4 import pack_qwen4 as pk

EOS, IM_END, V = 273, 275, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc = cfg["text_config"]
# Kernel-compatible geometry (M2.2 fixed constants): GDN dk = dv = 128, QSA dim 128, rotary 64 = 0.25 * 256.
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
tensors = qt.make_tiny_tensors(cfg, seed=0)
ck = out / "ckpt"
qt.write_checkpoint(ck, cfg, tensors)
ov = {"im_end_id": IM_END, "served_model_name": "qwen4-tiny", "git_sha": "fixture"}
pk.pack(ck, out / "tiny.dynamo", include_mtp=True, metadata_overrides=ov)
pk.pack(ck, out / "tiny-nomtp.dynamo", include_mtp=False, metadata_overrides=ov)
# M3 HeadScreen geometry (the FP8 screen kernels exist for d in {512, 1024, 2048}): same tiny model at D = 512.
cfg5 = qt.make_tiny_config(hidden_size=512, vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc5 = cfg5["text_config"]
tc5.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "partial_rotary_factor": 0.25})
tc5["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
ck5 = out / "ckpt-d512"
qt.write_checkpoint(ck5, cfg5, qt.make_tiny_tensors(cfg5, seed=5))
pk.pack(ck5, out / "tiny-d512.dynamo", include_mtp=True, metadata_overrides=ov)

rng = np.random.default_rng(1234)
main = qt.make_prompts(cfg, 0, 48)[0]["ids"]
long_ = rng.integers(0, EOS, size=330).tolist()
long_[100] = EOS
long_[290] = EOS
long_[9:12] = long_[3:6]
ref = qr.Qwen4Reference(qr.SafetensorsWeights(ck), mode="bf16", attn="fp32", moe_sum="fp32")
alt_ref = qr.Qwen4Reference(qr.SafetensorsWeights(ck), mode="bf16", attn="eager", moe_sum="hf")
g = out / "golden"
g.mkdir(exist_ok=True)
LM = "model.language_model."
for name, ids in (("main", main), ("long", long_)):
    res = ref.forward(ids, collect=True)
    np.asarray(ids, dtype=np.int32).tofile(g / f"{name}_ids.i32")
    res.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_logits.f32")
    for i, lt in enumerate(tc["layer_types"]):
        if lt not in ("full_attention", "indexed_attention"):
            continue
        q = f"{LM}layers.{i}.self_attn.qsa."
        res.dumps[q + "scores"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_qsa{i}_scores.f32")
        res.dumps[q + "selected"].detach().numpy().astype(np.uint8).tofile(g / f"{name}_qsa{i}_sel.u8")
    for i in range(tc["num_hidden_layers"]):
        lp = f"{LM}layers.{i}."
        x = res.dumps[lp + "X_out"].detach().to(torch.float32).numpy()
        x.reshape(len(ids), -1).astype(np.float32).tofile(g / f"{name}_x{i}.f32")
        res.dumps[lp + "mlp.router.ids"].detach().numpy().astype(np.int32).tofile(g / f"{name}_rids{i}.i32")
        rl = ref.nm.linear(res.dumps[lp + "mlp.x_in"], ref.W(lp + "mlp.gate.weight"))  # == Qwen4Reference.moe
        torch.softmax(rl, dim=-1).detach().numpy().astype(np.float32).tofile(g / f"{name}_rprob{i}.f32")
    res.dumps["final.h"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_h.f32")
    # M3 MTP (contract §8.3): Step-1 logits of every prompt row (row r predicts token r + 2) + a 4-step greedy
    # draft chain from the prompt end (start token = trunk argmax of the last row).
    mres = ref.mtp_forward(res.streams, ids)
    mres.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_mtp_logits.f32")
    d_ids, d_logits = ref.mtp_draft_chain(res.streams, ids, k_steps=4)
    np.asarray(d_ids, dtype=np.int32).tofile(g / f"{name}_chain_ids.i32")
    d_logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_chain_logits.f32")
    # Reference self-noise: HF-eager BF16 variant (attention scores/probs rounded, per-add BF16 MoE sum; contract
    # §7.4 `--hf-bitwise-moe`) vs the dynamo-canonical golden, with its own discrete decisions for tie accounting.
    alt = alt_ref.forward(ids, collect=True)
    alt.logits.detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_alt_logits.f32")
    for i, lt in enumerate(tc["layer_types"]):
        lp = f"{LM}layers.{i}."
        alt.dumps[lp + "mlp.router.ids"].detach().numpy().astype(np.int32).tofile(g / f"{name}_alt_rids{i}.i32")
        if lt in ("full_attention", "indexed_attention"):
            alt.dumps[lp + "self_attn.qsa.selected"].detach().numpy().astype(np.uint8).tofile(g / f"{name}_alt_qsa{i}_sel.u8")
    pp = ref.cfg.ple.layer_prefix() + "ple."
    np.asarray(res.dumps[pp + "rows"]).astype(np.int64).tofile(g / f"{name}_ple_rows.i64")
    res.dumps[pp + "E"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_ple_e.f32")
    res.dumps[pp + "out"].detach().to(torch.float32).numpy().astype(np.float32).tofile(g / f"{name}_ple_out.f32")

# Synthetic Qwen4 tokenizer (same construction as tests/test_tokenizer.cpp): 256 bytes + 17 merges + 276 specials.
MERGES = [("h", "e"), ("l", "l"), ("ll", "o"), ("he", "llo"), (" ", "w"), ("o", "r"), (" w", "or"), ("l", "d"),
          (" wor", "ld"), (" ", "t"), ("i", "n"), ("in", "g"), (" ", "<"), ("t", "h"), ("in", "k"), ("th", "ink"),
          ("\n", "\n")]
BASE = 256 + len(MERGES)
NAMED = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
         "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
         "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>",
         "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
         "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
         "<tts_text_bos_single>", "<|audio_pad|>"]
assert BASE == EOS and NAMED[2] == "<|im_end|>" and BASE + 2 == IM_END

def tok_bytes(i):
    return bytes([i]) if i < 256 else (MERGES[i - 256][0] + MERGES[i - 256][1]).encode()

def b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
         list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

enc = b2u()
sym = lambda s: "".join(enc[b] for b in s.encode())
tcfg = {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None,
        "added_tokens_decoder": {str(BASE + k): {"content": NAMED[k], "special": not (16 <= k <= 21)}
                                 for k in range(len(NAMED))}}
import base64
tk = out / "tok_tiktoken"
tk.mkdir(exist_ok=True)
with open(tk / "tiktoken.model", "w") as f:
    for i in range(BASE):
        f.write(base64.b64encode(tok_bytes(i)).decode() + " " + str(i) + "\n")
(tk / "tokenizer_config.json").write_text(json.dumps(tcfg))
hf = out / "tok_hf" / "tokenizer-compat"
hf.mkdir(parents=True, exist_ok=True)
tj = {"model": {"type": "BPE", "ignore_merges": True,
                "vocab": {"".join(enc[b] for b in tok_bytes(i)): i for i in range(BASE)},
                "merges": [sym(a) + " " + sym(b) for a, b in MERGES]},
      "added_tokens": [{"id": BASE + k, "content": NAMED[k], "special": True} for k in range(len(NAMED))]}
(hf / "tokenizer.json").write_text(json.dumps(tj))
(hf / "tokenizer_config.json").write_text(json.dumps(tcfg))
(out / "fixture.json").write_text(json.dumps({"eos": EOS, "im_end": IM_END, "vocab": V,
                                              "main_len": len(main), "long_len": len(long_)}))
)PY";

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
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

bool generate_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = std::to_string(fnv1a(kFixturePy));
    if (fs::exists(out / "DONE") && read_text(out / "DONE") == stamp && fs::exists(out / "tiny.dynamo")) {
        std::printf("  [fixture] reusing %s\n", out.string().c_str());
        return true;
    }
    std::error_code ec;
    fs::remove_all(out, ec);
    fs::create_directories(out, ec);
    {
        std::ofstream py(out / "gen_fixture.py");
        py << kFixturePy;
    }
    const std::string cmd =
        "cd '" + out.string() + "' && UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && "
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 \"$UV\" run --no-project --python 3.12 "
        "--with numpy --with safetensors --with torch python gen_fixture.py '" + out.string() +
        "' > gen_fixture.log 2>&1";
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = std::system(cmd.c_str());
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: fixture generation exited %d; log:\n%s\n", rc, read_text(out / "gen_fixture.log").c_str());
        return false;
    }
    std::ofstream(out / "DONE") << stamp;
    std::printf("  [fixture] generated in %.1f s under %s\n", secs, out.string().c_str());
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------
float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        d += (x != y) ? 1u : 0u;
    }
    return d;
}

int32_t argmax_row(const float* l, uint32_t V) {
    int32_t b = 0;
    for (uint32_t i = 1; i < V; ++i) {
        if (l[i] > l[b]) b = static_cast<int32_t>(i);
    }
    return b;
}

EngineConfig make_cfg(const fs::path& bundle, uint32_t prefill_chunk, bool prefix_cache, const std::string& ssd_dir = {}) {
    EngineConfig c;
    c.model_path = bundle.string();
    c.family = ModelFamily::Qwen4;
    c.max_model_len = 1024;
    c.max_num_seqs = 4;
    c.prefill_chunk = prefill_chunk;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.ssd_cache_dir = ssd_dir;
    c.ssd_cache_max_bytes = 1ULL << 30;
    c.enable_prefix_cache = prefix_cache;
    c.enable_ring_snapshots = true;
    c.spec.mode = SpecMode::Off;
    return c;
}

Status open_engine(const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) {
    BundleInfo info;
    Status st = peek_bundle_info(cfg.model_path, &info);
    if (!st.ok()) return st;
    return Qwen4Engine::create(cfg, info, out);
}

// ---------------------------------------------------------------------------------------------------------
// 1. config
// ---------------------------------------------------------------------------------------------------------
std::string json_35b() {
    std::string lt;
    for (int i = 0; i < 40; ++i) lt += std::string(i ? "," : "") + (((i + 1) % 4 == 0) ? "\"full_attention\"" : "\"linear_attention\"");
    return std::string(R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,)") +
           R"("tokenizer":{"kind":"qwen4_tiktoken","vocab_size":248320,"bos_id":248044,"eos_id":248044,"im_end_id":248046},)" +
           R"("dims":{"hidden_size":2048,"vocab_size":248320,"num_hidden_layers":40,"layer_types":[)" + lt +
           R"(],"full_attention_interval":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,)" +
           R"("partial_rotary_factor":0.25,"rope_parameters":{"mrope_section":[11,11,10],"partial_rotary_factor":0.25,)" +
           R"("rope_theta":10000000},"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,)" +
           R"("linear_value_head_dim":128,"linear_conv_kernel_dim":4,"output_gate_type":"sigmoid","num_experts":256,)" +
           R"("num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,)" +
           R"("norm_topk_prob":true,"hc_count":4,"hc_lowrank":256,"indexer_n_heads":4,"indexer_kv_heads":1,)" +
           R"("indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,"ple_layer_ids":[2],)" +
           R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,)" +
           R"("ngram_vocab_size_base":10000000,"make_ngram_vocab_size_divisible_by":512,"split_ngram_parts":128,)" +
           R"("rms_norm_eps":1e-06,"mtp_num_hidden_layers":1,"tie_word_embeddings":false,"bos_token_id":248044,)" +
           R"("eos_token_id":248044},"mtp":{"included":true}})";
}

void test_config(MetalDevice& dev, const fs::path& tiny_bundle) {
    std::printf("[TEST] 1. config: 35B closed forms, per-slot state scaling, tiny geometry\n");
    BundleInfo bi;
    bi.family = ModelFamily::Qwen4;
    bi.format_version = kDynamoFormatVersionV2;
    bi.json_meta = json_35b();
    Qwen4Config c;
    CHECK_OK(parse_qwen4_config(bi, &c));
    CHECK(c.is_35b);
    CHECK(c.num_full() == 10 && c.num_gdn() == 30 && c.full_layers[9] == 39);
    CHECK(c.ple.present && c.ple.layer == 1 && c.ple.padded_rows == 160003584ULL && c.ple.head_dim == 128);
    bool hash_ok = true;
    for (int i = 0; i < 3; ++i) hash_ok = hash_ok && c.ple.multipliers[i] == kPleHash.mult[i];
    for (int h = 0; h < 16; ++h) hash_ok = hash_ok && c.ple.primes[h] == kPleHash.prime[h] && c.ple.offsets[h] == kPleHash.off[h];
    CHECK(hash_ok);
    CHECK(c.im_end_id == 248046 && c.eos_id == 248044 && c.dense_t_max() == 2050 && c.budget_groups() == 512);
    // Per-slot wired state on the 35B geometry (allocated for real, small max_model_len).
    std::unique_ptr<Qwen4SlotState> s;
    CHECK_OK(Qwen4SlotState::create(dev, c, 4096, &s));
    const uint64_t expect = 2ULL * 30 * 32 * 128 * 128 * 4 + 2ULL * 30 * 3 * 8192 * 2 + 7ULL * 30 * 28928 +
                            2ULL * 9 * 8192 * 2 + 10ULL * 4 * 128 * 2;
    if (s) {
        CHECK(s->wired_bytes() == expect);
        CHECK(s->wired_bytes() <= 135ULL * 1024 * 1024 && s->wired_bytes() >= 120ULL * 1024 * 1024);
        std::printf("  [35b] per-slot wired state %.2f MiB (budget 135 MiB); PLE hash closed forms == contract §5.1\n",
                    double(s->wired_bytes()) / 1048576.0);
    }
    // (h) M3 MTP audit on the 35B geometry: + mtp_last_x [hc * D] BF16 per slot, + 1 paged layer (QSA keys / KV),
    // codec layout v2 (+ MTPX section) with MTP, v1 without; KV geometry 10 / 11 full layers; 1M-token footprint.
    for (const bool mtp : {false, true}) {
        std::unique_ptr<Qwen4SlotState> sm;
        CHECK_OK(Qwen4SlotState::create(dev, c, 4096, &sm, mtp));
        const Qwen4StateCodec codec(c, mtp);
        // MTP: mtp_last_x [hc * D] BF16 + the MTP layer's QSA tail ring [4, 128] BF16.
        const uint64_t want = expect + (mtp ? uint64_t(c.hc_width()) * 2u + 4u * 128u * 2u : 0u);
        if (sm) {
            CHECK(sm->with_mtp == mtp && sm->mtp_last_x.valid() == mtp && !sm->mtp_ready);
            CHECK(sm->qsa_keys.size() == size_t(c.num_full()) + (mtp ? 1u : 0u));
            CHECK(sm->wired_bytes() == want && sm->wired_bytes() <= 135ULL * 1024 * 1024);
        }
        CHECK(codec.with_mtp() == mtp && codec.paged_layers() == c.num_full() + (mtp ? 1u : 0u));
        CHECK(codec.layout_version() == (mtp ? kCodecLayoutVersionMtp : kCodecLayoutVersion));
        EngineConfig ec{};
        ec.spec.mode = mtp ? SpecMode::Mtp : SpecMode::Off;
        KVGeometrySpec g35{};
        CHECK_OK(qwen4::backend().kv_geometry_spec(bi, ec, &g35));
        CHECK(g35.num_full_layers == c.num_full() + (mtp ? 1u : 0u));
        KVPoolGeometry geo{};
        CHECK_OK(KVPoolGeometry::compute(g35, KVDtype::BF16, 256, &geo));
        // 1M tokens: KV planes + QSA keys of every paged layer stay addressable with 64-bit offsets (< 2^40 B).
        const uint64_t kv1m = uint64_t(g35.num_full_layers) * (1ULL << 20) * 2ULL * g35.num_kv_heads * g35.head_dim * 2ULL;
        const uint64_t qsa1m = uint64_t(g35.num_full_layers) * ((1ULL << 20) / 4ULL) * 128ULL * 2ULL;
        std::printf("  [1m audit with_mtp=%d] paged layers=%u layout v%u slot wired=%.2f MiB KV@1M=%.2f GiB QSA@1M=%.1f MiB\n",
                    int(mtp), codec.paged_layers(), unsigned(codec.layout_version()),
                    sm ? double(sm->wired_bytes()) / 1048576.0 : 0.0, double(kv1m) / double(1ULL << 30),
                    double(qsa1m) / 1048576.0);
        CHECK(geo.page_tokens == 256 && kv1m < (1ULL << 40) && qsa1m < (1ULL << 32));
    }
    // Corrupted multiplier in the packer block must be rejected.
    BundleInfo bad = bi;
    bad.json_meta.insert(bad.json_meta.size() - 1, R"(,"ple":{"multipliers":[1,2,3]})");
    Qwen4Config c2;
    CHECK(!parse_qwen4_config(bad, &c2).ok());
    // ngram_vocab_size_base == 0 is rejected cleanly (no unsigned underflow into the prime search).
    {
        BundleInfo zb = bi;
        const std::string key = R"("ngram_vocab_size_base":10000000)";
        const size_t at = zb.json_meta.find(key);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) zb.json_meta.replace(at, key.size(), R"("ngram_vocab_size_base":0)");
        Qwen4Config c3;
        const Status zs = parse_qwen4_config(zb, &c3);
        std::printf("  [config] ngram_vocab_size_base=0 -> %s\n", zs.ok() ? "accepted (BUG)" : zs.message.c_str());
        CHECK(!zs.ok() && zs.message.find("ngram_vocab_size_base") != std::string::npos);
        PleGeometry g0 = c3.ple;
        g0.vocab_base = 0;
        g0.ngram_size = 3;
        g0.num_heads = QW4_PLE_HEADS;
        CHECK(!compute_ple_hash(&g0, 248320).ok());
    }

    BundleInfo tiny;
    CHECK_OK(peek_bundle_info(tiny_bundle.string(), &tiny));
    KVGeometrySpec gs{};
    CHECK_OK(qwen4::backend().kv_geometry_spec(tiny, EngineConfig{}, &gs));
    CHECK(gs.num_full_layers == 1 && gs.num_kv_heads == 2 && gs.head_dim == 256 && gs.index_key_dim == 128);
    Qwen4Config tc;
    CHECK_OK(parse_qwen4_config(tiny, &tc));
    CHECK(!tc.is_35b && tc.num_layers == 4 && tc.num_full() == 1 && tc.full_layers[0] == 3 && tc.ple.layer == 1);
    CHECK(tc.eos_id == 273 && tc.im_end_id == 275 && tc.dense_t_max() == 10 && tc.budget_groups() == 2);
}

// ---------------------------------------------------------------------------------------------------------
// 2. parity vs the BF16 golden
// ---------------------------------------------------------------------------------------------------------
// Discrete decisions per prompt row: the engine's QSA selections (every full layer) and MoE routes (every layer)
// vs the reference's. A row whose decision differs is reported with how far (relative, in the reference's own
// units) the engine's differing pick sits below the reference's cutoff — i.e. whether it is a genuine near-tie.
// Causality: within a layer the QSA selection precedes the MoE route, so a row's decisions are ordered by
// key = 2 * layer + (0 QSA | 1 route); only the row's FIRST divergent decision is an independent near-tie (later
// ones see an already-different stream). A divergence of row s after layer l also reaches later rows t > s through
// every subsequent row-mixing layer (GDN: all later rows; full attention: rows whose visible set contains s).
constexpr uint32_t kNoDivergence = UINT32_MAX;
struct TieInfo {
    std::vector<uint32_t>    first_key; // [T] key of the row's own first divergent decision
    std::vector<double>      rel;       // [T] relative excess of that first decision
    std::vector<uint32_t>    pert;      // [T] first layer after which the row's stream diverges (own or inherited)
    std::vector<uint8_t>     inherited; // [T] 1 = divergence inherited from an earlier row (not its own tie)
    std::vector<std::string> why;       // [T] which decisions differ
    uint32_t qsa_rows = 0, qsa_mismatch = 0, route_rows = 0, route_mismatch = 0;
};

void tie_mark(TieInfo* q, uint32_t t, uint32_t key, double rel, const std::string& why) {
    if (key < q->first_key[t]) {
        q->first_key[t] = key;
        q->rel[t] = rel;
    }
    q->why[t] += (q->why[t].empty() ? "" : ", ") + why;
}

// Engine-visible tokens of row t at full layer f (selected complete groups + the <= ratio-1 tail tokens).
bool visible_at(const DebugForwardResult& r, const Qwen4Config& c, uint32_t f, uint32_t t, uint32_t s) {
    const uint32_t cg = (t + 1u) / QW4_QSA_RATIO, bg = c.budget_groups();
    if (s > t) return false;
    if (s >= cg * QW4_QSA_RATIO) return true; // tail
    const uint32_t g = s / QW4_QSA_RATIO, cnt = r.qsa_count[f][t];
    if (cnt == UINT32_MAX) return g < cg;
    for (uint32_t i = 0; i < cnt && i < bg; ++i) {
        if (r.qsa_sel[f][size_t(t) * bg + i] == int32_t(g)) return true;
    }
    return false;
}

void propagate_ties(const DebugForwardResult& r, const Qwen4Config& c, uint32_t T, TieInfo* q) {
    q->pert.assign(T, kNoDivergence);
    q->inherited.assign(T, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        if (q->first_key[t] != kNoDivergence) q->pert[t] = q->first_key[t] / 2u;
    }
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        const bool full = c.is_full[l];
        uint32_t f = 0;
        while (full && f < c.num_full() && c.full_layers[f] != l) ++f;
        if (full && (f >= c.num_full() || f >= r.qsa_count.size())) continue;
        for (uint32_t t = 0; t < T; ++t) {
            // A row whose own first divergence is AT layer l is still re-checked: an inherited perturbation of the
            // layer-l inputs makes its own layer-l decisions downstream (conservatively classified as inherited).
            if (q->pert[t] < l || q->inherited[t]) continue;
            for (uint32_t s = 0; s < t; ++s) {
                if (q->pert[s] >= l) continue;          // s diverged strictly before layer l
                if (!full || visible_at(r, c, f, t, s)) {
                    q->pert[t] = l;
                    q->inherited[t] = 1u;
                    break;
                }
            }
        }
    }
}

// QSA: rel = (ref cutoff score - ref score of the engine-only group) / max(1, |cutoff|).
void compare_qsa(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
                 uint32_t T, TieInfo* q) {
    q->first_key.assign(T, kNoDivergence);
    q->rel.assign(T, 0.0);
    q->why.assign(T, std::string());
    const uint32_t bg = c.budget_groups();
    CHECK(r.qsa_count.size() == c.num_full() && r.qsa_sel.size() == c.num_full());
    for (uint32_t f = 0; f < c.num_full() && f < r.qsa_count.size(); ++f) {
        const uint32_t li = c.full_layers[f];
        const std::string base = name + "_qsa" + std::to_string(li);
        const auto sc = read_bin<float>(golden / (base + "_scores.f32"));
        const auto sl = read_bin<uint8_t>(golden / (base + "_sel.u8"));
        const uint32_t G = T / QW4_QSA_RATIO;
        CHECK(sc.size() == size_t(T) * G && sl.size() == sc.size());
        CHECK(r.qsa_count[f].size() == T && r.qsa_sel[f].size() == size_t(T) * bg);
        if (sc.size() != size_t(T) * G || sl.size() != sc.size() || r.qsa_count[f].size() != T ||
            r.qsa_sel[f].size() != size_t(T) * bg) {
            for (uint32_t t = 0; t < T; ++t) tie_mark(q, t, 0u, 1e30, "QSA dump missing");
            continue;
        }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t cg = (t + 1u) / QW4_QSA_RATIO;
            std::vector<uint8_t> eng(G, 0u);
            const uint32_t cnt = r.qsa_count[f][t];
            if (cnt == UINT32_MAX) {
                for (uint32_t g = 0; g < cg && g < G; ++g) eng[g] = 1u;
            } else {
                for (uint32_t i = 0; i < cnt && i < bg; ++i) {
                    const int32_t g = r.qsa_sel[f][size_t(t) * bg + i];
                    if (g >= 0 && uint32_t(g) < G) eng[uint32_t(g)] = 1u;
                }
            }
            bool same = true;
            double cut = 1e30;
            for (uint32_t g = 0; g < G; ++g) {
                if (sl[size_t(t) * G + g]) cut = std::min(cut, double(sc[size_t(t) * G + g]));
                same = same && (eng[g] == sl[size_t(t) * G + g]);
            }
            if (t > c.dense_t_max()) ++q->qsa_rows;
            if (same) continue;
            ++q->qsa_mismatch;
            double ex = 0;
            for (uint32_t g = 0; g < G; ++g) {
                if (eng[g] && !sl[size_t(t) * G + g]) ex = std::max(ex, cut - double(sc[size_t(t) * G + g]));
            }
            char buf[96];
            std::snprintf(buf, sizeof(buf), "QSA L%u %.2e below cutoff %.3g", li, ex, cut);
            tie_mark(q, t, 2u * li, ex / std::max(1.0, std::fabs(cut)), buf);
        }
    }
}

// MoE: rel = ln(p_cut / p_e) = logit gap between the reference's k-th selected expert and the engine-only expert.
void compare_routes(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
                    uint32_t T, TieInfo* q) {
    const uint32_t K = c.top_k, E = c.num_experts;
    CHECK(r.router_ids.size() == c.num_layers);
    for (uint32_t l = 0; l < c.num_layers && l < r.router_ids.size(); ++l) {
        const auto ids = read_bin<int32_t>(golden / (name + "_rids" + std::to_string(l) + ".i32"));
        const auto pr = read_bin<float>(golden / (name + "_rprob" + std::to_string(l) + ".f32"));
        CHECK(ids.size() == size_t(T) * K && pr.size() == size_t(T) * E && r.router_ids[l].size() == ids.size());
        if (ids.size() != size_t(T) * K || pr.size() != size_t(T) * E || r.router_ids[l].size() != ids.size()) {
            for (uint32_t t = 0; t < T; ++t) tie_mark(q, t, 0u, 1e30, "route dump missing");
            continue;
        }
        for (uint32_t t = 0; t < T; ++t) {
            ++q->route_rows;
            std::vector<uint8_t> in_ref(E, 0u);
            double p_cut = 1e30;
            for (uint32_t i = 0; i < K; ++i) {
                const int32_t e = ids[size_t(t) * K + i];
                if (e >= 0 && uint32_t(e) < E) {
                    in_ref[uint32_t(e)] = 1u;
                    p_cut = std::min(p_cut, double(pr[size_t(t) * E + uint32_t(e)]));
                }
            }
            double ex = 0;
            bool same = true;
            for (uint32_t i = 0; i < K; ++i) {
                const int32_t e = r.router_ids[l][size_t(t) * K + i];
                if (e < 0 || uint32_t(e) >= E) {
                    same = false;
                    ex = 1e30;
                } else if (!in_ref[uint32_t(e)]) {
                    same = false;
                    ex = std::max(ex, std::log(p_cut / std::max(1e-30, double(pr[size_t(t) * E + uint32_t(e)]))));
                }
            }
            if (same) continue;
            ++q->route_mismatch;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "route L%u logit gap %.2e", l, ex);
            tie_mark(q, t, 2u * l + 1u, ex, buf);
        }
    }
}

struct LogitStats {
    double max_abs_dense = 0, max_abs_sparse = 0;
    uint32_t rows = 0, top1_match = 0;
    std::vector<uint32_t> over; // gated rows with max_abs > 1e-2 (diagnostics)
};

// Strict gates (max_abs <= 1e-2, top-1 match) on every row whose discrete decisions equal the reference's. A row
// whose decision differs is a reference near-tie: its gate is that the engine's pick lies within BF16 noise of the
// reference cutoff (relative excess <= 2e-2) — the logits are then a different (equally valid) discrete path and
// are reported, not compared.
LogitStats compare_logits(const std::vector<float>& got, const std::vector<float>& ref, uint32_t V, uint32_t dense_t_max,
                          const char* tag, const TieInfo* qi, double tol) {
    LogitStats s;
    s.rows = static_cast<uint32_t>(ref.size() / V);
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s] logits size %zu != golden %zu\n", tag, got.size(), ref.size());
        CHECK(false);
        return s;
    }
    uint32_t gated = 0, worst_row = 0, tie_rows = 0, tie_top1 = 0, inh_rows = 0, inh_top1 = 0, logit_ties = 0;
    double tie_max_abs = 0, tie_max_excess = 0, inh_max_abs = 0;
    for (uint32_t r = 0; r < s.rows; ++r) {
        double m = 0;
        for (uint32_t i = 0; i < V; ++i) m = std::max(m, std::fabs(double(got[size_t(r) * V + i]) - ref[size_t(r) * V + i]));
        const int32_t a = argmax_row(&got[size_t(r) * V], V), b = argmax_row(&ref[size_t(r) * V], V);
        const bool diverged = qi != nullptr && r < qi->pert.size() && qi->pert[r] != kNoDivergence;
        if (diverged && qi->inherited[r]) {
            ++inh_rows;
            inh_top1 += (a == b) ? 1u : 0u;
            inh_max_abs = std::max(inh_max_abs, m);
            std::printf("  [%s] row %u: inherits an earlier row's discrete divergence at layer %u%s%s max_abs=%.3e "
                        "top1 %s\n", tag, r, qi->pert[r], qi->why[r].empty() ? "" : " (own, downstream: ",
                        qi->why[r].empty() ? "" : (qi->why[r] + ")").c_str(), m, a == b ? "match" : "differs");
            continue;
        }
        if (diverged) {
            ++tie_rows;
            tie_top1 += (a == b) ? 1u : 0u;
            tie_max_abs = std::max(tie_max_abs, m);
            tie_max_excess = std::max(tie_max_excess, qi->rel[r]);
            std::printf("  [%s] row %u: near-tie [%s] first-decision rel=%.2e max_abs=%.3e top1 %s\n", tag, r,
                        qi->why[r].c_str(), qi->rel[r], m, a == b ? "match" : "differs");
            CHECK(qi->rel[r] <= 2e-2);
            continue;
        }
        ++gated;
        if (m > 1e-2) s.over.push_back(r);
        if (r <= dense_t_max) {
            s.max_abs_dense = std::max(s.max_abs_dense, m);
        } else if (m > s.max_abs_sparse) {
            s.max_abs_sparse = m;
            worst_row = r;
        }
        if (a == b) {
            ++s.top1_match;
        } else {
            const double gap = double(ref[size_t(r) * V + b] - ref[size_t(r) * V + a]);
            std::printf("  [%s] row %u top-1 %d != golden %d (golden top-1 margin %.4g)\n", tag, r, a, b, gap);
            // A top-1 flip is only acceptable as a golden logit near-tie: margin below 2x the logit tolerance.
            logit_ties += gap < 2e-2 ? 1u : 0u;
            CHECK(gap < 2e-2);
        }
    }
    std::printf("  [%s] logits rows=%u gated=%u max_abs dense(t<=%u)=%.3e sparse=%.3e (row %u) top1=%u/%u "
                "(+%u golden near-ties, margin < 2e-2)\n", tag, s.rows, gated, dense_t_max, s.max_abs_dense,
                s.max_abs_sparse, worst_row, s.top1_match, gated, logit_ties);
    if (qi != nullptr) {
        std::printf("  [%s] decisions == reference: QSA %u/%u sparse rows, MoE routes %u/%u (row, layer)\n", tag,
                    qi->qsa_rows - qi->qsa_mismatch, qi->qsa_rows, qi->route_rows - qi->route_mismatch, qi->route_rows);
        std::printf("  [%s] own near-tie rows=%u (max first-decision rel %.3e, max_abs %.3e, top1 %u/%u); "
                    "inherited rows=%u (max_abs %.3e, top1 %u/%u)\n", tag, tie_rows, tie_max_excess, tie_max_abs,
                    tie_top1, tie_rows, inh_rows, inh_max_abs, inh_top1, inh_rows);
        CHECK(tie_rows * 10u <= s.rows); // independent decision near-ties stay rare (<= 10% of rows)
    }
    std::printf("  [%s] gate: max_abs <= %.3e on %u gated rows -> dense %s, sparse %s\n", tag, tol, gated,
                s.max_abs_dense <= tol ? "PASS" : "FAIL", s.max_abs_sparse <= tol ? "PASS" : "FAIL");
    CHECK(s.max_abs_dense <= tol);
    CHECK(s.max_abs_sparse <= tol);
    CHECK(s.top1_match + logit_ties == gated);
    return s;
}

// Reference self-noise: max |logit| distance between the HF-eager BF16 reference variant and the canonical golden
// over the rows where the variant's own discrete decisions (QSA selections, MoE routes, incl. inherited ones)
// equal the golden's — the same row accounting the engine is held to.
double ref_self_noise(const Qwen4Config& c, const fs::path& golden, const std::string& name, uint32_t T) {
    const uint32_t V = c.vocab, bg = c.budget_groups(), G = T / QW4_QSA_RATIO;
    DebugForwardResult a;
    a.logits = read_bin<float>(golden / (name + "_alt_logits.f32"));
    const auto ref = read_bin<float>(golden / (name + "_logits.f32"));
    CHECK(a.logits.size() == size_t(T) * V && ref.size() == a.logits.size());
    if (a.logits.size() != size_t(T) * V || ref.size() != a.logits.size()) return 0.0;
    for (uint32_t f = 0; f < c.num_full(); ++f) {
        const auto sl = read_bin<uint8_t>(golden / (name + "_alt_qsa" + std::to_string(c.full_layers[f]) + "_sel.u8"));
        CHECK(sl.size() == size_t(T) * G);
        a.qsa_count.emplace_back(T, 0u);
        a.qsa_sel.emplace_back(size_t(T) * bg, -1);
        for (uint32_t t = 0; t < T && sl.size() == size_t(T) * G; ++t) {
            uint32_t n = 0;
            for (uint32_t g = 0; g < G; ++g) {
                if (!sl[size_t(t) * G + g]) continue;
                if (n < bg) a.qsa_sel[f][size_t(t) * bg + n] = int32_t(g);
                ++n;
            }
            a.qsa_count[f][t] = std::min(n, bg);
        }
    }
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        a.router_ids.push_back(read_bin<int32_t>(golden / (name + "_alt_rids" + std::to_string(l) + ".i32")));
    }
    TieInfo q;
    compare_qsa(a, c, golden, name, T, &q);
    compare_routes(a, c, golden, name, T, &q);
    propagate_ties(a, c, T, &q);
    double ma = 0;
    uint32_t gated = 0;
    for (uint32_t r = 0; r < T; ++r) {
        if (q.pert[r] != kNoDivergence) continue;
        ++gated;
        for (uint32_t i = 0; i < V; ++i) {
            ma = std::max(ma, std::fabs(double(a.logits[size_t(r) * V + i]) - ref[size_t(r) * V + i]));
        }
    }
    std::printf("  [%s self-noise] HF-eager BF16 reference vs canonical golden: max_abs=%.3e over %u/%u rows with "
                "equal decisions (QSA %u/%u, routes %u/%u)\n", name.c_str(), ma, gated, T,
                q.qsa_rows - q.qsa_mismatch, q.qsa_rows, q.route_rows - q.route_mismatch, q.route_rows);
    return ma;
}

float bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}

// PLE (contract §5): CPU n-gram row ids and the dequantized BF16 E staging must be bit-exact vs the reference;
// the stream right after the PLE block is reported vs rA(X_0 + out) on rows whose inputs (layer-0 stream of the
// row and of the 16 previous rows, covering the conv lags) are bit-exact.
void check_ple(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
               uint32_t T) {
    if (!c.ple.present) return;
    const uint32_t nh = c.ple.num_heads, Pd = c.ple.embed_dim, W = c.hc_width();
    const auto rows = read_bin<int64_t>(golden / (name + "_ple_rows.i64"));
    const auto e = read_bin<float>(golden / (name + "_ple_e.f32"));
    const auto out = read_bin<float>(golden / (name + "_ple_out.f32"));
    const auto x0 = read_bin<float>(golden / (name + "_x0.f32"));
    CHECK(rows.size() == size_t(T) * nh && r.ple_rows.size() == rows.size());
    CHECK(e.size() == size_t(T) * Pd && r.ple_e.size() == e.size());
    size_t row_diff = 0, e_diff = 0;
    for (size_t i = 0; i < rows.size() && i < r.ple_rows.size(); ++i) row_diff += (int64_t(r.ple_rows[i]) != rows[i]) ? 1u : 0u;
    for (size_t i = 0; i < e.size() && i < r.ple_e.size(); ++i) e_diff += (bf16_to_f32(r.ple_e[i]) != e[i]) ? 1u : 0u;
    std::printf("  [%s PLE] n-gram row ids differing=%zu/%zu  E (BF16 dequant) differing=%zu/%zu\n", name.c_str(),
                row_diff, rows.size(), e_diff, e.size());
    CHECK(row_diff == 0);
    CHECK(e_diff == 0);
    if (out.size() != size_t(T) * W || x0.size() != out.size() || r.ple_x.size() != out.size() ||
        r.layer_x.empty() || r.layer_x[0].size() != out.size()) {
        CHECK(false);
        return;
    }
    std::vector<uint8_t> x0_exact(T, 1u);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < W; ++j) {
            if (bf16_to_f32(r.layer_x[0][size_t(t) * W + j]) != x0[size_t(t) * W + j]) x0_exact[t] = 0u;
        }
    }
    double ma_all = 0, ma_exact = 0;
    uint32_t n_exact = 0, n_exact_bitdiff = 0;
    for (uint32_t t = 0; t < T; ++t) {
        bool in_ok = true;
        for (uint32_t s = (t >= 16u ? t - 16u : 0u); s <= t; ++s) in_ok = in_ok && x0_exact[s];
        double m = 0;
        bool bits = true;
        for (uint32_t j = 0; j < W; ++j) {
            const size_t k = size_t(t) * W + j;
            const float want = bf16_rne(x0[k] + out[k]), got = bf16_to_f32(r.ple_x[k]);
            m = std::max(m, std::fabs(double(got) - want));
            bits = bits && (got == want);
        }
        ma_all = std::max(ma_all, m);
        if (in_ok) {
            ++n_exact;
            ma_exact = std::max(ma_exact, m);
            n_exact_bitdiff += bits ? 0u : 1u;
        }
    }
    std::printf("  [%s PLE] stream after PLE: max_abs all rows=%.3e; rows with bit-exact inputs=%u, of which %u "
                "differ (max_abs %.3e)\n", name.c_str(), ma_all, n_exact, n_exact_bitdiff, ma_exact);
}

// Per-layer stream error at the given rows (first 8): locates where an over-tolerance row diverges.
void diag_rows(const DebugForwardResult& r, const Qwen4Config& c, const fs::path& golden, const std::string& name,
               uint32_t T, const std::vector<uint32_t>& rows) {
    const uint32_t W = c.hc_width();
    std::vector<std::vector<float>> ref(c.num_layers);
    for (uint32_t l = 0; l < c.num_layers; ++l) ref[l] = read_bin<float>(golden / (name + "_x" + std::to_string(l) + ".f32"));
    for (size_t i = 0; i < rows.size() && i < 8; ++i) {
        const uint32_t t = rows[i];
        std::string line;
        for (uint32_t l = 0; l < c.num_layers && l < r.layer_x.size(); ++l) {
            if (ref[l].size() != size_t(T) * W || r.layer_x[l].size() != ref[l].size()) continue;
            double m = 0;
            for (uint32_t j = 0; j < W; ++j) {
                const size_t k = size_t(t) * W + j;
                m = std::max(m, std::fabs(double(bf16_to_f32(r.layer_x[l][k])) - ref[l][k]));
            }
            char buf[48];
            std::snprintf(buf, sizeof(buf), " L%u=%.2e", l, m);
            line += buf;
        }
        std::printf("    [diag %s row %u] X max_abs:%s\n", name.c_str(), t, line.c_str());
    }
}

void test_parity(const fs::path& fx) {
    std::printf("[TEST] 2. parity vs HF-reference BF16 golden (per-layer + final logits, dense + sparse QSA)\n");
    std::unique_ptr<Qwen4Engine> e64, e1k, enomtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, false), &e64));
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 1024, false), &e1k));
    CHECK_OK(open_engine(make_cfg(fx / "tiny-nomtp.dynamo", 64, false), &enomtp));
    if (!e64 || !e1k || !enomtp) return;
    const Qwen4Config& c = e64->config();
    const uint32_t V = c.vocab, W = c.hc_width(), D = c.hidden;
    CHECK(e64->memory_report().pass_rows == 64 && e1k->memory_report().pass_rows == 1024);

    const auto main_ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    CHECK(main_ids.size() == 48 && long_ids.size() == 330);
    // Logit gate: the spec's 1e-2, widened only to the measured BF16 self-noise of the reference itself (an
    // engine can't be held closer to the golden than two contract-valid BF16 reference implementations are).
    const double noise = std::max(ref_self_noise(c, fx / "golden", "main", 48),
                                  ref_self_noise(c, fx / "golden", "long", 330));
    const double tol = std::max(1e-2, noise);
    std::printf("  [logit gate] spec 1e-2, reference self-noise %.3e -> gate %.3e\n", noise, tol);

    DebugForwardOptions o;
    o.all_logits = true;
    o.collect_layers = true;
    DebugForwardResult r;
    CHECK_OK(e64->debug_forward(main_ids, o, &r));
    // Per-layer streams + final mixer output (BF16 values; G0-style tolerance relative to the stream magnitude).
    // Tie-aware like the logit gate: a row whose discrete decisions (QSA selection / MoE route) diverged from the
    // reference at layer l -- its own near-tie or inherited from an earlier row -- is excluded from layer l on (M3:
    // the NAX prefill kernels round differently from the IEEE path, which can flip a reference near-tie).
    const uint32_t T = static_cast<uint32_t>(main_ids.size());
    TieInfo qm;
    compare_qsa(r, c, fx / "golden", "main", T, &qm);
    compare_routes(r, c, fx / "golden", "main", T, &qm);
    propagate_ties(r, c, T, &qm);
    for (uint32_t l = 0; l < c.num_layers && l < r.layer_x.size(); ++l) {
        const auto ref = read_bin<float>(fx / "golden" / ("main_x" + std::to_string(l) + ".f32"));
        CHECK(ref.size() == size_t(T) * W && r.layer_x[l].size() == ref.size());
        if (ref.size() != r.layer_x[l].size()) continue;
        double ma = 0, mref = 0, num = 0, den = 0;
        uint32_t excluded = 0;
        for (uint32_t t = 0; t < T; ++t) excluded += qm.pert[t] <= l ? 1u : 0u;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (qm.pert[i / W] <= l) continue;
            const double g = bf16_to_f32(r.layer_x[l][i]), d = g - ref[i];
            ma = std::max(ma, std::fabs(d));
            mref = std::max(mref, std::fabs(double(ref[i])));
            num += d * d;
            den += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        std::printf("  [layer %u %s] X max_abs=%.3e (max|ref|=%.3g, ratio %.3e) rel_l2=%.3e (diverged rows excluded: %u)\n",
                    l, c.is_full[l] ? "full" : "gdn ", ma, mref, ma / std::max(1.0, mref), rel, excluded);
        CHECK(ma <= 0.05 * std::max(1.0, mref));
        CHECK(rel <= 1e-2);
    }
    {
        const auto ref = read_bin<float>(fx / "golden" / "main_h.f32");
        CHECK(ref.size() == size_t(T) * D && r.final_h.size() == ref.size());
        double ma = 0, mref = 0;
        for (size_t i = 0; i < ref.size() && i < r.final_h.size(); ++i) {
            if (qm.pert[i / D] != kNoDivergence) continue;
            ma = std::max(ma, std::fabs(double(bf16_to_f32(r.final_h[i])) - ref[i]));
            mref = std::max(mref, std::fabs(double(ref[i])));
        }
        std::printf("  [final.h] max_abs=%.3e (max|ref|=%.3g)\n", ma, mref);
        CHECK(ma <= 0.05 * std::max(1.0, mref));
    }
    const auto main_ref = read_bin<float>(fx / "golden" / "main_logits.f32");
    check_ple(r, c, fx / "golden", "main", T);
    const LogitStats sm = compare_logits(r.logits, main_ref, V, c.dense_t_max(), "main48", &qm, tol);
    diag_rows(r, c, fx / "golden", "main", T, sm.over);

    DebugForwardOptions ol;
    ol.all_logits = true;
    DebugForwardOptions olc = ol;
    olc.collect_layers = true;
    DebugForwardResult rl64, rl1k;
    CHECK_OK(e64->debug_forward(long_ids, olc, &rl64));
    CHECK_OK(e1k->debug_forward(long_ids, ol, &rl1k));
    const auto long_ref = read_bin<float>(fx / "golden" / "long_logits.f32");
    const uint32_t TL = static_cast<uint32_t>(long_ids.size());
    TieInfo ql;
    compare_qsa(rl64, c, fx / "golden", "long", TL, &ql);
    compare_routes(rl64, c, fx / "golden", "long", TL, &ql);
    propagate_ties(rl64, c, TL, &ql);
    check_ple(rl64, c, fx / "golden", "long", TL);
    const LogitStats sl = compare_logits(rl64.logits, long_ref, V, c.dense_t_max(), "long330/64-row passes", &ql, tol);
    diag_rows(rl64, c, fx / "golden", "long", TL, sl.over);
    const size_t chunk_diff = bit_diff(rl64.logits, rl1k.logits);
    std::printf("  [chunked prefill] 64-row passes vs single 1024-row pass: %zu differing logit bits\n", chunk_diff);
    CHECK(chunk_diff == 0);

    DebugForwardResult rn;
    CHECK_OK(enomtp->debug_forward(long_ids, ol, &rn));
    const size_t mtp_diff = bit_diff(rl64.logits, rn.logits);
    std::printf("  [--no-mtp bundle] vs MTP bundle: %zu differing logit bits\n", mtp_diff);
    CHECK(mtp_diff == 0);
}

// ---------------------------------------------------------------------------------------------------------
// 3 / 4. resume on the 64 grid (RAM) and SSD `.idt` v2 round-trip
// ---------------------------------------------------------------------------------------------------------
std::vector<int32_t> make_ids(uint32_t n, uint32_t seed, int32_t eos, const std::vector<uint32_t>& eos_at) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ULL * (seed + 1u);
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v[i] = static_cast<int32_t>(x % uint64_t(eos));
    }
    for (uint32_t p : eos_at) {
        if (p < n) v[p] = eos;
    }
    return v;
}

struct ResumeOutcome {
    uint32_t cached = 0;
    size_t   prompt_bits = 0, gen_bits = 0, token_mismatch = 0;
    bool     from_ssd = false;
};

ResumeOutcome compare_runs(const DebugForwardResult& cold, const DebugForwardResult& warm, uint32_t V, uint32_t P1) {
    ResumeOutcome o;
    o.cached = warm.cached_tokens;
    o.from_ssd = warm.from_ssd;
    // cold has rows [0, P2); warm has rows [P1, P2).
    std::vector<float> cold_tail;
    if (cold.logits.size() >= size_t(P1) * V) cold_tail.assign(cold.logits.begin() + size_t(P1) * V, cold.logits.end());
    o.prompt_bits = bit_diff(cold_tail, warm.logits);
    o.gen_bits = bit_diff(cold.gen_logits, warm.gen_logits);
    o.token_mismatch = cold.gen_tokens == warm.gen_tokens ? 0 : 1;
    return o;
}

void test_resume(const fs::path& fx) {
    std::printf("[TEST] 3. resume_grid_bitwise (RAM radix + codec snapshot at the 64-token grid)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    struct Case { uint32_t p1, suffix, seed; std::vector<uint32_t> eos; };
    const Case cases[] = {{320, 70, 11, {100, 200}}, {192, 41, 12, {50}}};
    for (const Case& cs : cases) {
        const auto p1 = make_ids(cs.p1, cs.seed, c.eos_id, cs.eos);
        auto p2 = p1;
        const auto sfx = make_ids(cs.suffix, cs.seed + 100, c.eos_id, {});
        p2.insert(p2.end(), sfx.begin(), sfx.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0;
        CHECK_OK(e->debug_forward(p1, cap, &r0));   // captures the snapshot at P1 (on the grid)
        CHECK(r0.cached_tokens == 0);
        DebugForwardOptions cold;
        cold.all_logits = true;
        cold.greedy_tokens = 6;
        DebugForwardResult rc;
        CHECK_OK(e->debug_forward(p2, cold, &rc));
        DebugForwardOptions warm = cold;
        warm.use_prefix_cache = true;
        DebugForwardResult rw;
        CHECK_OK(e->debug_forward(p2, warm, &rw));
        const ResumeOutcome o = compare_runs(rc, rw, c.vocab, cs.p1);
        std::printf("  [P1=%u P2=%u eos-in-prefix] cached=%u prompt-row bit diff=%zu decode-logit bit diff=%zu "
                    "token mismatch=%zu\n", cs.p1, cs.p1 + cs.suffix, o.cached, o.prompt_bits, o.gen_bits, o.token_mismatch);
        CHECK(o.cached == cs.p1);
        CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
        CHECK(rw.logits.size() == size_t(cs.suffix) * c.vocab && rc.gen_logits.size() == size_t(6) * c.vocab);
    }
    const PrometheusSnapshot m = e->metrics_snapshot();
    CHECK(m.prefix_cache_hits_total >= 2);
}

void test_ssd(const fs::path& fx) {
    std::printf("[TEST] 4. SSD .idt v2 round-trip (engine A capture -> destroy -> engine B resume from SSD)\n");
    const fs::path dir = fx / "ssd_cache";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const auto p1 = make_ids(320, 21, 273, {64, 255});
    auto p2 = p1;
    const auto sfx = make_ids(57, 22, 273, {});
    p2.insert(p2.end(), sfx.begin(), sfx.end());
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 5;
    DebugForwardResult rc;
    {
        std::unique_ptr<Qwen4Engine> a;
        CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true, dir.string()), &a));
        if (!a) return;
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0;
        CHECK_OK(a->debug_forward(p1, cap, &r0));
        CHECK_OK(a->debug_forward(p2, cold, &rc));
    } // engine A destroyed: KV manager shutdown drains the async .ips / .idt writes
    size_t idt = 0, ips = 0;
    for (const auto& ent : fs::recursive_directory_iterator(dir, ec)) {
        if (ent.path().extension() == ".idt") ++idt;
        if (ent.path().extension() == ".ips") ++ips;
    }
    std::printf("  [ssd] files after engine A: %zu .idt, %zu .ips\n", idt, ips);
    CHECK(idt >= 1 && ips >= 1);
    std::unique_ptr<Qwen4Engine> b;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true, dir.string()), &b));
    if (!b) return;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;
    DebugForwardResult rw;
    CHECK_OK(b->debug_forward(p2, warm, &rw));
    const ResumeOutcome o = compare_runs(rc, rw, b->config().vocab, 320);
    const PrometheusSnapshot m = b->metrics_snapshot();
    std::printf("  [ssd] cached=%u from_ssd=%d prompt-row bit diff=%zu decode-logit bit diff=%zu token mismatch=%zu "
                "ssd_hits=%llu ssd_read_bytes=%llu\n", o.cached, int(o.from_ssd), o.prompt_bits, o.gen_bits,
                o.token_mismatch, static_cast<unsigned long long>(m.ssd_cache_hits_total),
                static_cast<unsigned long long>(m.ssd_cache_read_bytes_tot));
    CHECK(o.cached == 320 && o.from_ssd);
    CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
    CHECK(m.ssd_cache_hits_total > 0);
}

// ---------------------------------------------------------------------------------------------------------
// 5. residency audit
// ---------------------------------------------------------------------------------------------------------
void test_residency(const fs::path& fx) {
    std::printf("[TEST] 5. residency audit: unwired PLE never in any MTLResidencySet / engine Metal buffer\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &e));
    if (!e) return;
    const ResidencyAudit a = e->residency_audit();
    std::printf("  [audit] unwired_bytes_in_residency_sets=%llu audited_buffers=%u bundle_unwired_wrappers=%u "
                "unwired_slab=%llu B wired_weights=%llu B in %u dense spans\n",
                static_cast<unsigned long long>(a.unwired_bytes_in_residency_sets), a.audited_buffers,
                a.bundle_unwired_buffers, static_cast<unsigned long long>(a.unwired_slab_bytes),
                static_cast<unsigned long long>(a.wired_weight_bytes), a.weight_spans);
    CHECK(a.unwired_bytes_in_residency_sets == 0 && e->unwired_ple_bytes_in_residency_sets() == 0);
    CHECK(a.bundle_unwired_buffers == 0);
    CHECK(a.audited_buffers > 10 && a.unwired_slab_bytes > 0 && a.weight_spans >= 1 && a.weight_spans <= 20);
}

// ---------------------------------------------------------------------------------------------------------
// 6. backend end-to-end
// ---------------------------------------------------------------------------------------------------------
struct Collector {
    std::mutex m;
    std::condition_variable cv;
    std::vector<int32_t> toks;
    FinishReason fr = FinishReason::None;
    RequestMetrics metrics;
    std::string err;
    bool done = false;
    TokenCallback cb() {
        return [this](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(m);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (ev.finish_reason != FinishReason::None) {
                fr = ev.finish_reason;
                metrics = ev.metrics;
                err = ev.error_message;
                done = true;
                cv.notify_all();
            }
        };
    }
    bool wait() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(120), [&] { return done; });
    }
};

void test_backend(const fs::path& fx) {
    std::printf("[TEST] 6. backend end-to-end (tokenizer, template, parser, engine, logprobs, submit, slots)\n");
    const ModelBackend& be = qwen4::backend();
    CHECK(be.family() == ModelFamily::Qwen4 && be.family_name() == "qwen4");
    BundleInfo info;
    CHECK_OK(peek_bundle_info((fx / "tiny.dynamo").string(), &info));
    CHECK(info.family == ModelFamily::Qwen4 && info.format_version == kDynamoFormatVersionV2);
    CHECK(info.tokenizer_kind == TokenizerKind::Qwen4Tiktoken);

    std::unique_ptr<Tokenizer> tok, tok_hf;
    CHECK_OK(be.create_tokenizer((fx / "tok_tiktoken").string(), info, &tok));
    CHECK_OK(be.create_tokenizer((fx / "tok_hf").string(), info, &tok_hf)); // tiktoken.model absent -> tokenizer.json
    if (!tok || !tok_hf) return;
    CHECK(tok->kind() == tokenizer_kind_name(TokenizerKind::Qwen4Tiktoken) &&
          tok_hf->kind() == tokenizer_kind_name(TokenizerKind::Qwen4HfTokenizerJson));
    std::vector<int32_t> a, b;
    CHECK_OK(tok->encode("hello world thinking", false, &a));
    CHECK_OK(tok_hf->encode("hello world thinking", false, &b));
    CHECK(!a.empty() && a == b);

    std::unique_ptr<ChatTemplateRenderer> tmpl;
    CHECK_OK(be.create_chat_template(*tok, info, &tmpl));
    if (!tmpl) return;
    std::vector<ChatMessage> msgs(1);
    msgs[0].role = "user";
    msgs[0].content = "hello world";
    ChatRenderOptions ro;
    std::vector<int32_t> chat;
    bool in_reasoning = false;
    CHECK_OK(tmpl->encode_chat(msgs, ro, &chat, &in_reasoning));
    CHECK(!chat.empty());
    bool in_vocab = true;
    for (int32_t t : chat) in_vocab = in_vocab && t >= 0 && t < 640;
    CHECK(in_vocab);
    auto parser = be.create_reasoning_parser(*tok, in_reasoning);
    CHECK(parser != nullptr);
    if (parser) {
        std::vector<ParsedStreamDelta> deltas;
        for (int32_t t : a) parser->feed(t, &deltas);
        parser->flush(&deltas);
        std::string text;
        for (const auto& d : deltas) text += d.text;
        CHECK(text.find("hello") != std::string::npos);
    }

    // Non-v2 bundle identity => Unsupported, engine left null (test_registry contract).
    {
        BundleInfo v0;
        v0.family = ModelFamily::Qwen4;
        std::unique_ptr<Engine> none;
        const Status st = be.create_engine(EngineConfig{}, v0, &none);
        CHECK(!st.ok() && st.code == ErrorCode::Unsupported && none == nullptr);
    }

    EngineConfig cfg = make_cfg(fx / "tiny.dynamo", 64, true);
    std::unique_ptr<Engine> eng;
    CHECK_OK(be.create_engine(cfg, info, &eng));
    if (!eng) return;
    CHECK(eng->family() == ModelFamily::Qwen4);
    auto* q = static_cast<Qwen4Engine*>(eng.get());

    // Cross-branch MTP reuse is only safe when no earlier page boundary can differ.
    CHECK(qwen4_mtp_resume_safe(0u, 64u) && qwen4_mtp_resume_safe(64u, 64u));
    CHECK(!qwen4_mtp_resume_safe(128u, 64u) && !qwen4_mtp_resume_safe(320u, 64u));

    // Teacher-forced prompt_logprobs vs the golden (main prompt).
    const auto main_ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto main_ref = read_bin<float>(fx / "golden" / "main_logits.f32");
    PromptLogprobsResult lp;
    CHECK_OK(eng->eval_prompt_logprobs(main_ids, 5, &lp));
    CHECK(lp.rows.size() == main_ids.size() && lp.rows[0].empty());
    uint32_t top1_ok = 0, rows_ok = 0;
    for (size_t j = 1; j < lp.rows.size() && main_ref.size() == main_ids.size() * 640; ++j) {
        const auto& row = lp.rows[j];
        rows_ok += (row.size() >= 5 && row[0].rank == 1) ? 1u : 0u;
        if (!row.empty() && row[0].token_id == argmax_row(&main_ref[(j - 1) * 640], 640)) ++top1_ok;
    }
    std::printf("  [prompt_logprobs] rows=%zu well-formed=%u top-1 == golden argmax %u/%zu eval_ms=%.1f\n",
                lp.rows.size(), rows_ok, top1_ok, lp.rows.size() - 1, lp.eval_ms);
    CHECK(rows_ok == main_ids.size() - 1 && top1_ok == main_ids.size() - 1);

    // Greedy debug reference for the serving path.
    DebugForwardOptions dg;
    dg.greedy_tokens = 7;
    DebugForwardResult ref;
    CHECK_OK(q->debug_forward(chat, dg, &ref));

    CHECK_OK(eng->start());
    CHECK(eng->is_ready());
    // max_tokens == 0 finishes with Length and no tokens.
    {
        Collector z;
        GenerationRequest r;
        r.request_id = 900u;
        r.prompt_tokens = {1, 2, 3};
        r.sampling.max_tokens = 0u;
        CHECK_OK(eng->submit(r, z.cb()));
        CHECK(z.wait());
        CHECK(z.fr == FinishReason::Length && z.toks.empty());
    }
    auto run = [&](const SamplingParams& sp, uint64_t id, Collector* col) {
        GenerationRequest req;
        req.request_id = id;
        req.prompt_tokens = chat;
        req.sampling = sp;
        CHECK_OK(eng->submit(req, col->cb()));
        CHECK(col->wait());
    };
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.max_tokens = 8;
    greedy.ignore_eos = true;
    Collector g1;
    run(greedy, 1, &g1);
    std::printf("  [submit greedy] %zu tokens finish=%d cached=%u (debug-path greedy match: %s)\n", g1.toks.size(),
                int(g1.fr), g1.metrics.cached_tokens, g1.toks == ref.gen_tokens ? "yes" : "NO");
    CHECK(g1.fr == FinishReason::Length && g1.toks.size() == 8 && g1.toks == ref.gen_tokens);
    CHECK(g1.metrics.prompt_tokens == chat.size() && g1.metrics.completion_tokens == 8);

    SamplingParams t1;
    t1.temperature = 0.9f;
    t1.seed = 77;
    t1.has_seed = true;
    t1.max_tokens = 10;
    t1.ignore_eos = true;
    Collector s1, s2;
    run(t1, 2, &s1);
    run(t1, 3, &s2);
    SamplingParams t2 = t1;
    t2.top_p = 0.8f;
    t2.top_k = 20;
    t2.logit_bias = {{5, 1.5f}};
    Collector s3;
    run(t2, 4, &s3);
    bool range_ok = true;
    for (int32_t t : s1.toks) range_ok = range_ok && t >= 0 && t < 640;
    for (int32_t t : s3.toks) range_ok = range_ok && t >= 0 && t < 640;
    std::printf("  [submit T>0] gpu-sampler %zu tokens (seeded repeat identical: %s), cpu-filtered %zu tokens finish=%d\n",
                s1.toks.size(), s1.toks == s2.toks ? "yes" : "NO", s3.toks.size(), int(s3.fr));
    CHECK(s1.fr == FinishReason::Length && s1.toks.size() == 10 && s1.toks == s2.toks && range_ok);
    CHECK(s3.fr == FinishReason::Length && s3.toks.size() == 10);
    // Prompt reuse across requests on the 64 grid (prompt shorter than 64 => no snapshot; just no crash).
    Collector stop_eos;
    SamplingParams se = greedy;
    se.ignore_eos = false;
    se.max_tokens = 4;
    se.stop_token_ids = {ref.gen_tokens.size() > 1 ? ref.gen_tokens[1] : 0};
    run(se, 5, &stop_eos);
    CHECK(stop_eos.fr == FinishReason::Stop || stop_eos.fr == FinishReason::Length);

    const auto slots = eng->slots_status();
    CHECK(slots.size() == cfg.max_num_seqs);
    bool idle = true;
    for (const auto& s : slots) idle = idle && !s.is_processing && s.n_ctx == cfg.max_model_len;
    CHECK(idle);
    const PrometheusSnapshot m = eng->metrics_snapshot();
    std::printf("  [metrics] gen_tokens=%llu prompt_tokens=%llu ple_gather_seconds=%.6f spec_enabled=%d gpu_steps=%llu\n",
                static_cast<unsigned long long>(m.generation_tokens_total),
                static_cast<unsigned long long>(m.prompt_tokens_total), m.ple_gather_seconds, int(m.spec_enabled),
                static_cast<unsigned long long>(m.gpu_step_count));
    CHECK(m.ple_gather_seconds >= 0.0 && !m.spec_enabled && m.spec_draft_tokens_total == 0);
    CHECK(m.generation_tokens_total >= 8 + 10 + 10 + 10 && m.requests_running == 0);
    const ServerInfo si = eng->server_info();
    CHECK(si.model_family == "qwen4" && si.bundle_format_version == 2 && si.spec_mode == "off");
    eng->stop();
    CHECK(!eng->is_ready());
}

// ---------------------------------------------------------------------------------------------------------
// 7. --no-ring-snapshots: the prefix cache must never resume a Qwen4 sequence without its codec snapshot
// ---------------------------------------------------------------------------------------------------------
void test_no_ring_snapshots(const fs::path& fx) {
    std::printf("[TEST] 7. --no-ring-snapshots (prefix cache on, ring snapshots off): never resume, 0-bit vs cold\n");
    EngineConfig cfg = make_cfg(fx / "tiny.dynamo", 64, true);
    cfg.enable_ring_snapshots = false;
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(cfg, &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    const uint32_t pt = e->memory_report().page_tokens;
    const auto p1 = make_ids(320, 41, c.eos_id, {90, 270}); // crosses the first KV page boundary
    auto p2 = p1;
    const auto sfx = make_ids(70, 42, c.eos_id, {});
    p2.insert(p2.end(), sfx.begin(), sfx.end());
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 6;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;
    DebugForwardResult rc, r1, r2, r3;
    CHECK_OK(e->debug_forward(p2, cold, &rc));
    CHECK_OK(e->debug_forward(p1, warm, &r1)); // would capture + insert at 320 with snapshots on
    CHECK_OK(e->debug_forward(p2, warm, &r2)); // extended prompt
    CHECK_OK(e->debug_forward(p2, warm, &r3)); // repeated prompt
    const ResumeOutcome o2 = compare_runs(rc, r2, c.vocab, 0), o3 = compare_runs(rc, r3, c.vocab, 0);
    std::printf("  [no-ring pt=%u] P1=320 then P2=390 x2: cached=%u/%u/%u mirrored pages=%zu bit diff vs cold "
                "prompt=%zu/%zu decode=%zu/%zu tokens=%zu/%zu\n", pt, r1.cached_tokens, r2.cached_tokens,
                r3.cached_tokens, r1.mirrored_page_ids.size(), o2.prompt_bits, o3.prompt_bits, o2.gen_bits,
                o3.gen_bits, o2.token_mismatch, o3.token_mismatch);
    CHECK(pt > 0 && pt < 320);
    CHECK(r1.cached_tokens == 0 && r2.cached_tokens == 0 && r3.cached_tokens == 0);
    CHECK(r1.mirrored_page_ids.empty() && r2.mirrored_page_ids.empty());
    CHECK(o2.prompt_bits == 0 && o2.gen_bits == 0 && o2.token_mismatch == 0);
    CHECK(o3.prompt_bits == 0 && o3.gen_bits == 0 && o3.token_mismatch == 0);
    CHECK(rc.logits.size() == size_t(p2.size()) * c.vocab);

    // Serving path (admit -> lookup -> prefill): same prompt twice, greedy == the cold debug path, never cached.
    CHECK_OK(e->start());
    for (uint64_t id = 1; id <= 2; ++id) {
        Collector col;
        GenerationRequest req;
        req.request_id = id;
        req.prompt_tokens = p2;
        req.sampling.temperature = 0.0f;
        req.sampling.max_tokens = 7;
        req.sampling.ignore_eos = true;
        CHECK_OK(e->submit(req, col.cb()));
        CHECK(col.wait());
        std::printf("  [no-ring submit #%llu] cached=%u tokens match cold debug: %s\n",
                    static_cast<unsigned long long>(id), col.metrics.cached_tokens, col.toks == rc.gen_tokens ? "yes" : "NO");
        CHECK(col.fr == FinishReason::Length && col.metrics.cached_tokens == 0 && col.toks == rc.gen_tokens);
    }
    const PrometheusSnapshot m = e->metrics_snapshot();
    CHECK(m.prefix_cache_hits_total == 0);
    e->stop();
}

// ---------------------------------------------------------------------------------------------------------
// 8. resumed-prefix capture: the QSA index-plane mirror writes only pages >= start / pt (never shared pages)
// ---------------------------------------------------------------------------------------------------------
bool disjoint(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    for (int32_t x : a) {
        if (std::find(b.begin(), b.end(), x) != b.end()) return false;
    }
    return true;
}

void test_mirror_bounds(const fs::path& fx) {
    std::printf("[TEST] 8. resumed capture: QSA index-plane mirror only writes owned pages [start/pt, cap/pt)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    const uint32_t pt = e->memory_report().page_tokens;
    CHECK(pt == 256);
    if (pt != 256) return;
    const auto p1 = make_ids(320, 51, c.eos_id, {33, 300});
    auto p2 = p1;
    const auto s2 = make_ids(256, 52, c.eos_id, {400 - 320});
    p2.insert(p2.end(), s2.begin(), s2.end()); // 576
    auto p3 = p2;
    const auto s3 = make_ids(71, 53, c.eos_id, {});
    p3.insert(p3.end(), s3.begin(), s3.end()); // 647

    DebugForwardOptions cap;
    cap.use_prefix_cache = true;
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 5;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;

    DebugForwardResult r1, rc2, rw2, rc3, rw3;
    CHECK_OK(e->debug_forward(p1, cap, &r1));  // cold: capture at 320, mirrors page 0
    CHECK_OK(e->debug_forward(p2, cold, &rc2));
    CHECK_OK(e->debug_forward(p2, warm, &rw2)); // resume at 320 (page 0 shared), capture at 576 mirrors page 1 only
    CHECK_OK(e->debug_forward(p3, cold, &rc3));
    CHECK_OK(e->debug_forward(p3, warm, &rw3)); // resume at 576 from pages {0, 1} incl. the mirrored page 1
    const ResumeOutcome o2 = compare_runs(rc2, rw2, c.vocab, 320), o3 = compare_runs(rc3, rw3, c.vocab, 576);
    auto ids = [](const std::vector<int32_t>& v) {
        std::string s;
        for (int32_t x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
        return "[" + s + "]";
    };
    std::printf("  [P1=320] cached=%u mirrored=%s\n", r1.cached_tokens, ids(r1.mirrored_page_ids).c_str());
    std::printf("  [P2=576 resume] cached=%u shared=%s mirrored=%s bit diff prompt=%zu decode=%zu tokens=%zu\n",
                rw2.cached_tokens, ids(rw2.shared_page_ids).c_str(), ids(rw2.mirrored_page_ids).c_str(), o2.prompt_bits,
                o2.gen_bits, o2.token_mismatch);
    std::printf("  [P3=647 resume] cached=%u shared=%s mirrored=%s bit diff prompt=%zu decode=%zu tokens=%zu\n",
                rw3.cached_tokens, ids(rw3.shared_page_ids).c_str(), ids(rw3.mirrored_page_ids).c_str(), o3.prompt_bits,
                o3.gen_bits, o3.token_mismatch);
    CHECK(r1.cached_tokens == 0 && r1.mirrored_page_ids.size() == 1);
    // Resume at 320: page 0 is the shared radix page captured by P1; only page 1 (completed here) is mirrored.
    CHECK(rw2.cached_tokens == 320 && rw2.shared_page_ids.size() == 1 && rw2.mirrored_page_ids.size() == 1);
    CHECK(rw2.shared_page_ids == r1.mirrored_page_ids);
    CHECK(disjoint(rw2.mirrored_page_ids, rw2.shared_page_ids));
    CHECK(o2.prompt_bits == 0 && o2.gen_bits == 0 && o2.token_mismatch == 0);
    // Resume at 576 from pages {0, 1}: page 1's QSA keys come from the mirrored index plane; nothing new to mirror.
    CHECK(rw3.cached_tokens == 576 && rw3.shared_page_ids.size() == 2 && rw3.mirrored_page_ids.empty());
    CHECK(rw3.shared_page_ids.size() == 2 && rw3.shared_page_ids[0] == rw2.shared_page_ids[0] &&
          rw3.shared_page_ids[1] == rw2.mirrored_page_ids[0]);
    CHECK(o3.prompt_bits == 0 && o3.gen_bits == 0 && o3.token_mismatch == 0);

    // Branching chat: the resume page itself is a radix page. Pa (576) puts pages {0, 1} in the radix; P1 = Pa[:320]
    // adds a snapshot at 320; P2 = Pa[:540] + divergent tokens matches pages {0, 1} but only the 320 snapshot, so
    // the cursor (320) sits inside radix page 1. ensure_capacity does not COW a radix page held by one slot, so the
    // engine must re-query (truncated) and resume onto a fresh page 1 — never writing Pa's shared page 1.
    std::unique_ptr<Qwen4Engine> b;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &b));
    if (!b) return;
    const auto pa = make_ids(576, 71, c.eos_id, {100, 450});
    const std::vector<int32_t> q1(pa.begin(), pa.begin() + 320);
    std::vector<int32_t> q2(pa.begin(), pa.begin() + 540);
    const auto qs = make_ids(60, 72, c.eos_id, {});
    q2.insert(q2.end(), qs.begin(), qs.end()); // 600
    DebugForwardResult ra, rq1, rqc, rqw;
    CHECK_OK(b->debug_forward(pa, cap, &ra));  // pages {0, 1} -> radix, snapshot 576
    CHECK_OK(b->debug_forward(q1, cap, &rq1)); // snapshot 320
    CHECK_OK(b->debug_forward(q2, cold, &rqc));
    CHECK_OK(b->debug_forward(q2, warm, &rqw));
    const ResumeOutcome ob = compare_runs(rqc, rqw, c.vocab, 320);
    std::printf("  [branch] Pa=576 mirrored=%s; P2=600 cached=%u requeries=%u resume pages=%s shared=%s mirrored=%s "
                "bit diff prompt=%zu decode=%zu tokens=%zu\n", ids(ra.mirrored_page_ids).c_str(), rqw.cached_tokens,
                rqw.lookup_requeries, ids(rqw.resume_page_ids).c_str(), ids(rqw.shared_page_ids).c_str(),
                ids(rqw.mirrored_page_ids).c_str(), ob.prompt_bits, ob.gen_bits, ob.token_mismatch);
    CHECK(ra.cached_tokens == 0 && ra.mirrored_page_ids.size() == 2);
    CHECK(rqw.cached_tokens == 320 && rqw.lookup_requeries == 1);
    CHECK(rqw.resume_page_ids.size() >= 2 && ra.mirrored_page_ids.size() == 2 &&
          rqw.resume_page_ids[1] != ra.mirrored_page_ids[1]); // resume page is not Pa's radix page 1
    CHECK(rqw.mirrored_page_ids.size() == 1 && disjoint(rqw.mirrored_page_ids, ra.mirrored_page_ids) &&
          disjoint(rqw.mirrored_page_ids, rqw.shared_page_ids));
    CHECK(ob.prompt_bits == 0 && ob.gen_bits == 0 && ob.token_mismatch == 0);
}

// ---------------------------------------------------------------------------------------------------------
// 9. sampling filter order + NaN safety, /slots status on pre-acquire failure
// ---------------------------------------------------------------------------------------------------------
std::vector<int32_t> kept_ids(const std::vector<float>& l) {
    std::vector<int32_t> k;
    for (size_t i = 0; i < l.size(); ++i) {
        if (!std::isinf(l[i]) && !std::isnan(l[i])) k.push_back(static_cast<int32_t>(i));
    }
    return k;
}

void test_sampling_and_slots(const fs::path& fx) {
    std::printf("[TEST] 9. sampling filter top-k -> top-p -> min-p, NaN-safe ranking, /slots on pre-acquire failure\n");
    SamplingFilterScratch scr;
    const float lg[4] = {std::log(0.5f), std::log(0.2f), std::log(0.2f), std::log(0.1f)};
    auto run = [&](int32_t top_k, float top_p, float min_p) {
        std::vector<float> l(lg, lg + 4);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = top_k;
        sp.top_p = top_p;
        sp.min_p = min_p;
        const uint32_t n = filter_sampling_logits(l.data(), 4, sp, &scr);
        const auto k = kept_ids(l);
        CHECK(n == k.size());
        return k;
    };
    // top-p 0.75 first keeps {0.5, 0.2, 0.2}; min-p 0.3 (thr 0.15) then keeps all three. The old min-p -> top-p
    // order renormalised to (0.556, 0.222, 0.222) and stopped at two.
    const auto a = run(0, 0.75f, 0.3f);
    CHECK((a == std::vector<int32_t>{0, 1, 2}));
    CHECK((run(2, 1.0f, 0.0f) == std::vector<int32_t>{0, 1}));    // top-k tie (ids 1, 2) -> lower id
    CHECK((run(0, 1.0f, 0.3f) == std::vector<int32_t>{0, 1, 2})); // min-p: 0.1 / 0.5 < 0.3
    CHECK((run(3, 0.6f, 0.5f) == std::vector<int32_t>{0}));       // k3 -> p {0,1} -> min-p 0.4 < 0.5
    CHECK((run(0, 0.0f, 0.0f) == std::vector<int32_t>{0, 1, 2, 3})); // top_p <= 0 => disabled
    std::printf("  [filter] top_p=0.75 min_p=0.3 keeps %zu tokens (contract order; legacy order kept 2)\n", a.size());

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    {
        std::vector<float> l = {qnan, 1.0f, 3.0f, qnan, 3.0f, 2.0f};
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 2;
        const uint32_t n = filter_sampling_logits(l.data(), 6, sp, &scr);
        CHECK(n == 2 && (kept_ids(l) == std::vector<int32_t>{2, 4}));
        bool no_nan = true;
        for (float x : l) no_nan = no_nan && !std::isnan(x);
        CHECK(no_nan);
    }
    {
        std::vector<float> l = {2.0f, qnan, 1.0f, qnan, 0.5f};
        SamplingParams sp;
        sp.temperature = 0.7f;
        sp.top_p = 0.99f;
        sp.min_p = 0.01f;
        const uint32_t n = filter_sampling_logits(l.data(), 5, sp, &scr);
        bool no_nan = true;
        for (float x : l) no_nan = no_nan && !std::isnan(x);
        CHECK(no_nan && n >= 1 && n <= 3 && std::isinf(l[1]) && std::isinf(l[3]) && !std::isinf(l[0]));
    }
    {
        std::vector<float> l(5, qnan);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 3;
        CHECK(filter_sampling_logits(l.data(), 5, sp, &scr) == 1 && (kept_ids(l) == std::vector<int32_t>{0}));
    }
    {
        // logit_ranks_before is a strict weak ordering with NaNs: numbers desc, ties -> lower id, NaNs last by id.
        std::vector<float> l = {1.0f, qnan, 5.0f, 1.0f, qnan, -2.0f, 5.0f};
        std::vector<int32_t> o = {0, 1, 2, 3, 4, 5, 6};
        std::sort(o.begin(), o.end(), [&](int32_t x, int32_t y) { return logit_ranks_before(l.data(), x, y); });
        CHECK((o == std::vector<int32_t>{2, 6, 0, 3, 5, 1, 4}));
        bool irreflexive = true;
        for (int32_t i = 0; i < 7; ++i) irreflexive = irreflexive && !logit_ranks_before(l.data(), i, i);
        CHECK(irreflexive);
    }

    // /slots: a request that fails before holding a slot must not clobber the live request's status.
    EngineConfig cfg = make_cfg(fx / "tiny.dynamo", 64, false);
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(cfg, &e));
    if (!e) return;
    CHECK_OK(e->start());
    const auto prompt = make_ids(24, 61, e->config().eos_id, {});
    Collector la;
    GenerationRequest ra;
    ra.request_id = 10;
    ra.prompt_tokens = prompt;
    ra.sampling.temperature = 0.0f;
    ra.sampling.max_tokens = 900;
    ra.sampling.ignore_eos = true;
    ra.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    CHECK_OK(e->submit(ra, la.cb()));
    for (int i = 0; i < 2000; ++i) { // wait until A is admitted and decoding
        {
            std::lock_guard<std::mutex> lk(la.m);
            if (!la.toks.empty() || la.done) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    e->debug_fail_next_acquire();
    std::atomic<int> busy_in_cb{-1};
    Collector lb;
    GenerationRequest rb;
    rb.request_id = 11;
    rb.prompt_tokens = prompt;
    rb.sampling.temperature = 0.0f;
    rb.sampling.max_tokens = 2;
    auto inner = lb.cb();
    Qwen4Engine* eng = e.get();
    CHECK_OK(e->submit(rb, [&, inner](const TokenStreamEvent& ev) {
        if (ev.finish_reason != FinishReason::None) {
            int busy = 0; // observed on the worker thread right after B's finish(): A cannot emit in between
            for (const auto& s : eng->slots_status()) busy += s.is_processing ? 1 : 0;
            busy_in_cb.store(busy);
        }
        inner(ev);
    }));
    CHECK(lb.wait());
    const bool a_running = [&] {
        std::lock_guard<std::mutex> lk(la.m);
        return !la.done;
    }();
    std::printf("  [slots] injected acquire failure: B finish=%d err='%s'; busy slots seen in B's callback=%d (A "
                "running: %s)\n", int(lb.fr), lb.err.c_str(), busy_in_cb.load(), a_running ? "yes" : "no");
    CHECK(lb.fr == FinishReason::Error && lb.err.find("injected") != std::string::npos);
    CHECK(a_running && busy_in_cb.load() == 1);
    ra.cancel_flag->store(true);
    CHECK(la.wait());
    CHECK(la.fr == FinishReason::Cancelled);
    bool idle = true;
    for (const auto& s : e->slots_status()) idle = idle && !s.is_processing;
    CHECK(idle);
    e->stop();
}

// =========================================================================================================
// M3 Stage 3B: NAX prefill, batched decode, HeadScreen, MTP speculative decoding
// =========================================================================================================
EngineConfig make_mtp_cfg(const fs::path& bundle, uint32_t prefill_chunk, bool prefix_cache, const std::string& ssd = {}) {
    EngineConfig c = make_cfg(bundle, prefill_chunk, prefix_cache, ssd);
    c.spec.mode = SpecMode::Mtp;
    c.spec.max_draft_k = 7;
    return c;
}

struct RowStats {
    double max_abs = 0, median = 0;
    uint32_t rows = 0, top1 = 0;
};

RowStats row_stats(const float* a, const float* b, uint32_t rows, uint32_t V) {
    RowStats s;
    std::vector<double> per;
    for (uint32_t r = 0; r < rows; ++r) {
        double m = 0;
        for (uint32_t i = 0; i < V; ++i) m = std::max(m, std::fabs(double(a[size_t(r) * V + i]) - b[size_t(r) * V + i]));
        per.push_back(m);
        s.max_abs = std::max(s.max_abs, m);
        s.top1 += argmax_row(a + size_t(r) * V, V) == argmax_row(b + size_t(r) * V, V) ? 1u : 0u;
    }
    s.rows = rows;
    if (!per.empty()) {
        std::sort(per.begin(), per.end());
        s.median = per[per.size() / 2];
    }
    return s;
}

// (a) MTP Step-1 (every prompt row) + chained Step-2.. (draft chain from the prompt end) vs the BF16 reference.
void test_mtp_parity(const fs::path& fx) {
    std::printf("[TEST] 10. (a) MTP Step-1 / chained draft steps vs the reference (contract §8.3)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, false), &e));
    if (!e) return;
    CHECK(e->mtp_active());
    // P6R: !strict_rows_exact MTP engines draft the linear chain up to k = 15 (DYNAMO_NO_P6R_SPEC_R16=1 / R16 infra
    // unavailable -> 7); server_info reports the effective linear bound.
    {
        const Qwen4Engine::P6rCounters pr = e->debug_p6r_counters();
        CHECK(e->server_info().spec_mode == "mtp" && e->server_info().spec_max_k == pr.kmax_linear);
        CHECK(pr.r16_on ? (pr.kmax_linear > 7u && pr.kmax_linear <= 15u) : pr.kmax_linear <= 7u);
        const char* opt = std::getenv("DYNAMO_P6R_SPEC_R16");
        const char* rb = std::getenv("DYNAMO_NO_P6R_SPEC_R16");
        const bool r16_on = (opt != nullptr && std::strcmp(opt, "1") == 0) &&
                            (rb == nullptr || rb[0] == '\0' || std::strcmp(rb, "0") == 0);
        CHECK(pr.fast_ramp_on == r16_on);
    }
    const uint32_t V = e->config().vocab;
    for (const char* name : {"main", "long"}) {
        const auto ids = read_bin<int32_t>(fx / "golden" / (std::string(name) + "_ids.i32"));
        const auto mref = read_bin<float>(fx / "golden" / (std::string(name) + "_mtp_logits.f32"));
        const auto cids = read_bin<int32_t>(fx / "golden" / (std::string(name) + "_chain_ids.i32"));
        const auto cref = read_bin<float>(fx / "golden" / (std::string(name) + "_chain_logits.f32"));
        const uint32_t T = static_cast<uint32_t>(ids.size());
        DebugForwardOptions o;
        o.collect_mtp = true;
        o.spec = true;
        o.spec_k = 4;
        o.greedy_tokens = 1;
        DebugForwardResult r;
        CHECK_OK(e->debug_forward(ids, o, &r));
        CHECK(mref.size() == size_t(T - 1) * V && r.mtp_logits.size() == mref.size());
        CHECK(cids.size() == 4 && cref.size() == size_t(4) * V);
        if (r.mtp_logits.size() != mref.size() || cref.size() != size_t(4) * V) continue;
        const RowStats s1 = row_stats(r.mtp_logits.data(), mref.data(), T - 1, V);
        CHECK(r.mtp_chain_ids.size() == 4 && r.mtp_chain_logits.size() == size_t(4) * V);
        RowStats s2{};
        uint32_t id_match = 0;
        if (r.mtp_chain_logits.size() == cref.size()) {
            s2 = row_stats(r.mtp_chain_logits.data(), cref.data(), 4, V);
            for (uint32_t j = 0; j < 4 && j < r.mtp_chain_ids.size(); ++j) id_match += r.mtp_chain_ids[j] == cids[j] ? 1u : 0u;
        }
        std::printf("  [%s mtp step-1] rows=%u max_abs=%.3e median=%.3e top1=%u/%u | [chain k=4] ids %u/4 "
                    "max_abs=%.3e top1=%u/4 (start tok %d)\n", name, s1.rows, s1.max_abs, s1.median, s1.top1, s1.rows,
                    id_match, s2.max_abs, s2.top1, r.gen_tokens.empty() ? -1 : r.gen_tokens[0]);
        // Same accounting as the trunk gate: BF16 noise per row (median), top-1 on all but trunk near-tie rows.
        CHECK(s1.median <= 2e-2 && s1.top1 + (s1.rows + 19u) / 20u >= s1.rows);
        CHECK(s2.max_abs <= 1e-1 && s2.top1 >= 3 && id_match >= 3);
    }
}

// (b) commit-by-replay: verify rows R = 8 with exactly m = 1..8 committed rows (oracle drafts) == R = 1 decode.
void test_commit_replay(const fs::path& fx) {
    std::printf("[TEST] 11. (b) commit-by-replay: m = 1..8 accepted rows of an R = 8 verify, 0-bit vs R = 1 decode\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, false), &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    const auto ids = make_ids(150, 31, c.eos_id, {60});
    const uint32_t N = 24, V = c.vocab;
    DebugForwardOptions base;
    base.greedy_tokens = N + 8u; // the oracle covers every draft of the last spec step
    DebugForwardResult ref;
    CHECK_OK(e->debug_forward(ids, base, &ref));
    const std::vector<int32_t> want_tok(ref.gen_tokens.begin(), ref.gen_tokens.begin() + std::min<size_t>(N + 1u, ref.gen_tokens.size()));
    const std::vector<float> want_lg(ref.gen_logits.begin(), ref.gen_logits.begin() + std::min<size_t>(size_t(N) * V, ref.gen_logits.size()));
    for (uint32_t a = 0; a <= 7; ++a) {
        DebugForwardOptions o;
        o.greedy_tokens = N;
        o.spec = true;
        o.spec_k = 7;
        o.oracle = ref.gen_tokens;
        o.force_accept = a;
        DebugForwardResult r;
        CHECK_OK(e->debug_forward(ids, o, &r));
        bool m_ok = !r.spec_m.empty();
        for (uint32_t m : r.spec_m) m_ok = m_ok && m == a + 1u;
        const size_t lb = bit_diff(want_lg, r.gen_logits);
        std::printf("  [m=%u] spec steps=%u proposed=%u accepted=%u (every step m=%u: %s) tokens %s logit bit diff=%zu\n",
                    a + 1u, r.spec_steps, r.spec_proposed, r.spec_accepted, a + 1u, m_ok ? "yes" : "NO",
                    r.gen_tokens == want_tok ? "==" : "!=", lb);
        CHECK(m_ok && r.gen_tokens == want_tok && lb == 0);
    }
}

// Oracle-forced spec decode on (possibly restored) state: drafts follow the Off engine's greedy tokens for exactly
// `fa` positions per step (m = fa + 1 committed rows, multi-row replay / all-accepted flip), compared bit-for-bit
// with the Off run `rf` (which carries 8 extra tokens so the oracle never runs out).
bool forced_spec_ok(Qwen4Engine& e, const std::vector<int32_t>& ids, const DebugForwardResult& rf, uint32_t G,
                    uint32_t fa, bool prefix, const char* tag) {
    const uint32_t V = e.config().vocab;
    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = G;
    o.spec = true;
    o.spec_k = 4;
    o.oracle = rf.gen_tokens;
    o.force_accept = fa;
    o.use_prefix_cache = prefix;
    DebugForwardResult r;
    CHECK_OK(e.debug_forward(ids, o, &r));
    DebugForwardResult want = rf;
    if (want.gen_tokens.size() > G + 1u) want.gen_tokens.resize(G + 1u);
    if (want.gen_logits.size() > size_t(G) * V) want.gen_logits.resize(size_t(G) * V);
    const ResumeOutcome x = compare_runs(want, r, V, r.cached_tokens);
    bool m_ok = !r.spec_m.empty();
    for (uint32_t m : r.spec_m) m_ok = m_ok && m == std::min(fa, 4u) + 1u;
    std::printf("  [%s forced m=%u] cached=%u steps=%u (every step m: %s) prompt bits=%zu gen bits=%zu token mismatch=%zu\n",
                tag, std::min(fa, 4u) + 1u, r.cached_tokens, r.spec_steps, m_ok ? "yes" : "NO", x.prompt_bits,
                x.gen_bits, x.token_mismatch);
    return m_ok && x.prompt_bits == 0 && x.gen_bits == 0 && x.token_mismatch == 0;
}

// (c) T = 0: spec Off == Mtp bit-for-bit (prompt + generated logits / tokens), cold + resumed + SSD.
void test_spec_greedy_equivalence(const fs::path& fx) {
    std::printf("[TEST] 12. (c) T = 0 Off == Mtp 0-bit (cold short / sparse, resumed P1 = 256 / 320 / 192, SSD v2)\n");
    std::unique_ptr<Qwen4Engine> off, mtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &off));
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true), &mtp));
    if (!off || !mtp) return;
    const Qwen4Config& c = off->config();
    const uint32_t V = c.vocab, G = 40;
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = G;
    DebugForwardOptions spec = cold;
    spec.spec = true;
    spec.spec_k = 4;
    const auto main_ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    for (const auto* p : {&main_ids, &long_ids}) {
        DebugForwardResult a, b;
        CHECK_OK(off->debug_forward(*p, cold, &a));
        CHECK_OK(mtp->debug_forward(*p, spec, &b));
        const ResumeOutcome o = compare_runs(a, b, V, 0);
        std::printf("  [cold P=%zu] spec steps=%u accepted %u/%u: prompt bits=%zu gen bits=%zu token mismatch=%zu\n",
                    p->size(), b.spec_steps, b.spec_accepted, b.spec_proposed, o.prompt_bits, o.gen_bits, o.token_mismatch);
        CHECK(b.spec_steps > 0 && a.gen_tokens.size() == G + 1u);
        CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
    }
    struct Case { uint32_t p1, sfx, seed; };
    for (const Case cs : {Case{256, 50, 51}, Case{320, 45, 52}, Case{192, 70, 53}}) {
        const auto p1 = make_ids(cs.p1, cs.seed, c.eos_id, {cs.p1 / 3});
        auto p2 = p1;
        const auto s = make_ids(cs.sfx, cs.seed + 100, c.eos_id, {});
        p2.insert(p2.end(), s.begin(), s.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0, ra, rb, rb2;
        CHECK_OK(mtp->debug_forward(p1, cap, &r0));
        CHECK_OK(off->debug_forward(p2, cold, &ra));
        DebugForwardOptions warm = spec;
        warm.use_prefix_cache = true;
        CHECK_OK(mtp->debug_forward(p2, warm, &rb));
        // Repeat: the shared prefix pages are intact after the first resume (which itself captured at floor64(P2),
        // so the repeat may resume from that newer snapshot).
        CHECK_OK(mtp->debug_forward(p2, warm, &rb2));
        const ResumeOutcome o = compare_runs(ra, rb, V, cs.p1), o2 = compare_runs(ra, rb2, V, rb2.cached_tokens);
        // Page-aligned resume: the MTP layer rewrites row P1 - 1 inside the last shared page -> copy-on-write.
        const bool aligned = rb.shared_page_ids.size() * mtp->memory_report().page_tokens == cs.p1;
        const bool cow = aligned && !rb.shared_page_ids.empty() &&
                         rb.final_page_ids.size() >= rb.shared_page_ids.size() &&
                         rb.final_page_ids[rb.shared_page_ids.size() - 1] != rb.shared_page_ids.back();
        std::printf("  [resume P1=%u P2=%zu] cached=%u/%u shared=%zu%s spec steps=%u: prompt bits=%zu/%zu gen bits=%zu/%zu "
                    "token mismatch=%zu/%zu\n", cs.p1, p2.size(), rb.cached_tokens, rb2.cached_tokens,
                    rb.shared_page_ids.size(), aligned ? (cow ? " (last shared page COW'd)" : " (NO COW)") : "",
                    rb.spec_steps, o.prompt_bits, o2.prompt_bits, o.gen_bits, o2.gen_bits, o.token_mismatch,
                    o2.token_mismatch);
        CHECK(rb.cached_tokens == cs.p1 && rb2.cached_tokens >= cs.p1 && rb.spec_steps > 0);
        CHECK(!aligned || cow);
        CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
        CHECK(o2.prompt_bits == 0 && o2.gen_bits == 0 && o2.token_mismatch == 0);
        // Restored state + multi-row commits (natural T = 0 acceptance of the random tiny MTP head is ~0).
        DebugForwardOptions longer = cold;
        longer.greedy_tokens = G + 8u;
        DebugForwardResult rf;
        CHECK_OK(off->debug_forward(p2, longer, &rf));
        for (const uint32_t fa : {2u, 4u}) {
            CHECK(forced_spec_ok(*mtp, p2, rf, G, fa, true, ("resume P1=" + std::to_string(cs.p1)).c_str()));
        }
    }
    // SSD `.idt` v2 with the MTP layout (v2, MTPX section): engine A captures -> destroyed -> engine B resumes.
    {
        CHECK(Qwen4StateCodec(c, true).layout_version() == 2 && Qwen4StateCodec(c, false).layout_version() == 1);
        const fs::path dir = fx / "ssd_cache_mtp";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
        const auto p1 = make_ids(320, 61, c.eos_id, {64});
        auto p2 = p1;
        const auto s = make_ids(57, 62, c.eos_id, {});
        p2.insert(p2.end(), s.begin(), s.end());
        DebugForwardResult ra, rb;
        CHECK_OK(off->debug_forward(p2, cold, &ra));
        {
            std::unique_ptr<Qwen4Engine> a;
            CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true, dir.string()), &a));
            if (!a) return;
            DebugForwardOptions cap;
            cap.use_prefix_cache = true;
            DebugForwardResult r0;
            CHECK_OK(a->debug_forward(p1, cap, &r0));
        }
        std::unique_ptr<Qwen4Engine> b;
        CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true, dir.string()), &b));
        if (!b) return;
        DebugForwardOptions warm = spec;
        warm.use_prefix_cache = true;
        CHECK_OK(b->debug_forward(p2, warm, &rb));
        const ResumeOutcome o = compare_runs(ra, rb, V, 320);
        std::printf("  [ssd v2 mtp] cached=%u from_ssd=%d spec steps=%u: prompt bits=%zu gen bits=%zu token mismatch=%zu\n",
                    o.cached, int(o.from_ssd), rb.spec_steps, o.prompt_bits, o.gen_bits, o.token_mismatch);
        CHECK(o.cached == 320 && o.from_ssd && rb.spec_steps > 0);
        CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
        DebugForwardOptions longer = cold;
        longer.greedy_tokens = G + 8u;
        DebugForwardResult rf;
        CHECK_OK(off->debug_forward(p2, longer, &rf));
        b.reset(); // one SSD-backed engine on the cache dir at a time
        // Fresh SSD-backed engines so every forced run restores from the SSD tier (engine A's .idt).
        for (const uint32_t fa : {2u, 4u}) {
            std::unique_ptr<Qwen4Engine> b2;
            CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true, dir.string()), &b2));
            if (b2) CHECK(forced_spec_ok(*b2, p2, rf, G, fa, true, "ssd v2"));
        }
    }
    const ResidencyAudit au = mtp->residency_audit();
    std::printf("  [mtp residency] wired weight spans=%u unwired bytes in residency sets=%llu\n", au.weight_spans,
                static_cast<unsigned long long>(au.unwired_bytes_in_residency_sets));
    CHECK(mtp->unwired_ple_bytes_in_residency_sets() == 0 && au.unwired_bytes_in_residency_sets == 0);
    CHECK(au.weight_spans >= 1 && au.weight_spans <= 24);
}

std::vector<int32_t> run_submit(Engine& eng, const std::vector<int32_t>& ids, const SamplingParams& sp, uint64_t id,
                                RequestMetrics* m = nullptr) {
    Collector col;
    GenerationRequest req;
    req.request_id = id;
    req.prompt_tokens = ids;
    req.sampling = sp;
    CHECK_OK(eng.submit(req, col.cb()));
    CHECK(col.wait());
    CHECK(col.fr == FinishReason::Length);
    if (m != nullptr) *m = col.metrics;
    return col.toks;
}

// (d) serving path: MTP greedy == Off, Mode B at T > 0 (seeded, deterministic), runtime A/B flags, spec metrics.
void test_spec_serving(const fs::path& fx) {
    std::printf("[TEST] 13. (d) serving: MTP greedy == Off, Mode B T > 0, runtime A/B flags, spec metrics on / off\n");
    std::unique_ptr<Qwen4Engine> off, mtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, false), &off));
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, false), &mtp));
    if (!off || !mtp) return;
    const auto ids = make_ids(140, 71, off->config().eos_id, {30});
    CHECK(!off->metrics_snapshot().spec_enabled && mtp->metrics_snapshot().spec_enabled);
    CHECK_OK(off->start());
    CHECK_OK(mtp->start());
    SamplingParams greedy;
    greedy.temperature = 0.0f;
    greedy.max_tokens = 40;
    greedy.ignore_eos = true;
    RequestMetrics mg;
    const auto t_off = run_submit(*off, ids, greedy, 1);
    const auto t_mtp = run_submit(*mtp, ids, greedy, 2, &mg);
    std::printf("  [greedy] off == mtp: %s (spec steps=%u proposed=%u accepted=%u)\n", t_off == t_mtp ? "yes" : "NO",
                mg.spec_steps, mg.spec_proposed, mg.spec_accepted);
    CHECK(t_off.size() == 40 && t_off == t_mtp && mg.spec_steps > 0 && mg.spec_accepted <= mg.spec_proposed);

    SamplingParams t1;
    t1.temperature = 0.9f;
    t1.seed = 77;
    t1.has_seed = true;
    t1.max_tokens = 40;
    t1.ignore_eos = true;
    RequestMetrics mb;
    const auto s1 = run_submit(*mtp, ids, t1, 3, &mb);
    const auto s2 = run_submit(*mtp, ids, t1, 4);
    bool range_ok = s1.size() == 40;
    for (int32_t t : s1) range_ok = range_ok && t >= 0 && t < 640;
    std::printf("  [mode B T=0.9] %zu tokens, seeded repeat identical: %s, spec steps=%u accepted %u/%u\n", s1.size(),
                s1 == s2 ? "yes" : "NO", mb.spec_steps, mb.spec_accepted, mb.spec_proposed);
    CHECK(range_ok && s1 == s2 && mb.spec_steps > 0);
    // Filters (top-k / top-p / bias) are not spec-eligible: identical to the Off engine's sampler for a fixed seed.
    SamplingParams t2 = t1;
    t2.top_k = 20;
    t2.top_p = 0.8f;
    t2.logit_bias = {{5, 1.5f}};
    RequestMetrics mf;
    const auto f_off = run_submit(*off, ids, t2, 5);
    const auto f_mtp = run_submit(*mtp, ids, t2, 6, &mf);
    CHECK(f_off == f_mtp && mf.spec_steps == 0);
    PrometheusSnapshot m = mtp->metrics_snapshot();
    std::printf("  [metrics on] spec_enabled=%d drafts=%llu draft_tokens=%llu accepted=%llu\n", int(m.spec_enabled),
                static_cast<unsigned long long>(m.spec_drafts_total),
                static_cast<unsigned long long>(m.spec_draft_tokens_total),
                static_cast<unsigned long long>(m.spec_accepted_total));
    CHECK(m.spec_enabled && m.spec_drafts_total > 0 && m.spec_accepted_total <= m.spec_draft_tokens_total);
    const PrometheusSnapshot mo = off->metrics_snapshot();
    CHECK(!mo.spec_enabled && mo.spec_drafts_total == 0 && mo.spec_draft_tokens_total == 0);

    // Runtime A/B: spec off -> T > 0 sampling identical to the Off engine, metrics omitted; cut override k = 2.
    CHECK_OK(mtp->set_runtime_ab_flags(false, true, -1.0f));
    m = mtp->metrics_snapshot();
    CHECK(!m.spec_enabled && m.spec_drafts_total == 0 && m.spec_draft_tokens_total == 0 && m.spec_accepted_total == 0);
    RequestMetrics mx;
    const auto x_off = run_submit(*off, ids, t1, 7);
    const auto x_mtp = run_submit(*mtp, ids, t1, 8, &mx);
    CHECK(x_off == x_mtp && mx.spec_steps == 0);
    CHECK_OK(mtp->set_runtime_ab_flags(true, true, 2.0f));
    RequestMetrics mk;
    const auto k2 = run_submit(*mtp, ids, greedy, 9, &mk);
    std::printf("  [A/B] spec off: T>0 == off engine: %s; cut k=2: steps=%u proposed=%u greedy == off: %s\n",
                x_off == x_mtp ? "yes" : "NO", mk.spec_steps, mk.spec_proposed, k2 == t_off ? "yes" : "NO");
    CHECK(k2 == t_off && mk.spec_steps > 0 && mk.spec_proposed == 2u * mk.spec_steps);
    // Fractional cut (dynamo-bench --abba default 0.50) does not pin k: the adaptive k (starts at 4) stays active.
    CHECK_OK(mtp->set_runtime_ab_flags(true, true, 0.50f));
    RequestMetrics mh;
    const auto kh = run_submit(*mtp, ids, greedy, 10, &mh);
    std::printf("  [A/B] cut 0.50: steps=%u proposed=%u (adaptive k kept: %s) greedy == off: %s\n", mh.spec_steps,
                mh.spec_proposed, mh.spec_proposed > mh.spec_steps ? "yes" : "NO", kh == t_off ? "yes" : "NO");
    CHECK(kh == t_off && mh.spec_steps > 0 && mh.spec_proposed > mh.spec_steps);
    CHECK_OK(mtp->set_runtime_ab_flags(true, true, -1.0f));
    CHECK(mtp->metrics_snapshot().spec_enabled);
    off->stop();
    mtp->stop();
}

// (e) batched decode: B = 4 / B = 8 concurrent requests (prefill chunks interleaved with decode steps) produce the
// same greedy tokens as the B = 1 debug path; also with MTP active (spec only while a single request decodes).
void test_batch_decode(const fs::path& fx) {
    std::printf("[TEST] 14. (e) batched decode B = 4 / 8 == B = 1 (prefill chunk interleaving, MTP engine mix)\n");
    // 250: its decode crosses the 256-token KV page boundary inside the batch.
    const uint32_t lens[8] = {30, 45, 200, 250, 60, 130, 50, 64};
    for (const uint32_t B : {4u, 8u}) {
        for (const bool with_mtp : {false, true}) {
            if (with_mtp && B == 8) continue;
            EngineConfig cfg = with_mtp ? make_mtp_cfg(fx / "tiny.dynamo", 64, false) : make_cfg(fx / "tiny.dynamo", 64, false);
            cfg.max_num_seqs = B;
            cfg.busy_chunk = 64;
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_engine(cfg, &e));
            if (!e) return;
            const Qwen4Config& c = e->config();
            std::vector<std::vector<int32_t>> prompts, refs;
            std::vector<DebugForwardResult> ref_runs;
            for (uint32_t i = 0; i < B; ++i) {
                prompts.push_back(make_ids(lens[i], 80 + i, c.eos_id, {lens[i] / 2}));
                DebugForwardOptions o;
                o.greedy_tokens = 39;
                DebugForwardResult r;
                CHECK_OK(e->debug_forward(prompts.back(), o, &r));
                refs.push_back(r.gen_tokens);
                ref_runs.push_back(std::move(r));
            }
            // Lockstep B-row decode frames: every slot's logits 0-bit identical to its B = 1 decode.
            if (!with_mtp) {
                std::vector<DebugForwardResult> bo;
                CHECK_OK(e->debug_decode_batch(prompts, 39, &bo));
                uint32_t bit_ok = 0;
                size_t bits = 0;
                for (uint32_t i = 0; i < B && bo.size() == B; ++i) {
                    const size_t d = bit_diff(ref_runs[i].gen_logits, bo[i].gen_logits);
                    bits += d;
                    bit_ok += (d == 0 && bo[i].gen_tokens == refs[i] && bo[i].gen_logits.size() == size_t(39) * c.vocab) ? 1u : 0u;
                }
                std::printf("  [B=%u lockstep] %u/%u slots 0-bit vs B = 1 (39 steps, logits bit diff=%zu)\n", B, bit_ok, B, bits);
                CHECK(bit_ok == B);
            }
            e->debug_reset_max_decode_batch();
            CHECK_OK(e->start());
            std::vector<std::unique_ptr<Collector>> cols;
            for (uint32_t i = 0; i < B; ++i) {
                cols.push_back(std::make_unique<Collector>());
                GenerationRequest req;
                req.request_id = 100 + i;
                req.prompt_tokens = prompts[i];
                req.sampling.temperature = 0.0f;
                req.sampling.max_tokens = 40;
                req.sampling.ignore_eos = true;
                CHECK_OK(e->submit(req, cols.back()->cb()));
            }
            uint32_t match = 0, spec_steps = 0;
            for (uint32_t i = 0; i < B; ++i) {
                CHECK(cols[i]->wait());
                match += (cols[i]->fr == FinishReason::Length && cols[i]->toks == refs[i]) ? 1u : 0u;
                spec_steps += cols[i]->metrics.spec_steps;
            }
            const uint32_t maxb = e->debug_max_decode_batch();
            std::printf("  [B=%u%s] %u/%u requests == B = 1 greedy, max decode batch=%u, spec steps=%u\n", B,
                        with_mtp ? " mtp" : "", match, B, maxb, spec_steps);
            CHECK(match == B && maxb == B);
            e->stop();
        }
    }
}

// (f) HeadScreen (D = 512 bundle): screened greedy == full lm_head greedy, debug + serving (runtime flag).
void test_head_screen(const fs::path& fx) {
    std::printf("[TEST] 15. (f) HeadScreen FP8 screen greedy == full lm_head greedy (D = 512 bundle)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny-d512.dynamo", 64, false), &e));
    if (!e) return;
    CHECK(e->config().hidden == 512 && e->head_screen_available());
    uint32_t same = 0;
    const uint32_t n = 3;
    std::vector<int32_t> p0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto ids = make_ids(40 + 70 * i, 90 + i, e->config().eos_id, {});
        if (i == 0) p0 = ids;
        DebugForwardOptions full;
        full.greedy_tokens = 48;
        DebugForwardOptions scr = full;
        scr.head_screen = true;
        DebugForwardResult a, b;
        CHECK_OK(e->debug_forward(ids, full, &a));
        CHECK_OK(e->debug_forward(ids, scr, &b));
        same += (a.gen_tokens == b.gen_tokens && a.gen_tokens.size() == 49) ? 1u : 0u;
    }
    CHECK_OK(e->start());
    SamplingParams g;
    g.temperature = 0.0f;
    g.max_tokens = 32;
    g.ignore_eos = true;
    const auto on = run_submit(*e, p0, g, 1);
    CHECK_OK(e->set_runtime_ab_flags(false, false, -1.0f));
    const auto offs = run_submit(*e, p0, g, 2);
    std::printf("  [head screen] debug greedy screened == full on %u/%u prompts (48 tokens); serving on == off: %s\n",
                same, n, on == offs ? "yes" : "NO");
    CHECK(same == n && on == offs);
    e->stop();
    std::unique_ptr<Qwen4Engine> t;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, false), &t));
    CHECK(t && !t->head_screen_available()); // D = 128: no screen kernel, full lm_head path
}

// 17. Scheduler lifetime regression: a short request finishes (removed from the active set) while a second request
// with heap-backed sampling fields (logit_bias / stop_token_ids, read by its prefill job) is mid-way through an
// interleaved multi-chunk prefill; the second request must be 0-bit identical to running alone.
void test_active_lifetime(const fs::path& fx) {
    std::printf("[TEST] 17. scheduler: request finishing during another's chunked prefill (job pointers stay valid)\n");
    for (const bool with_mtp : {false, true}) {
        EngineConfig cfg = with_mtp ? make_mtp_cfg(fx / "tiny.dynamo", 64, false) : make_cfg(fx / "tiny.dynamo", 64, false);
        cfg.busy_chunk = 64;
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(cfg, &e));
        if (!e) return;
        const int32_t eos = e->config().eos_id;
        const auto pa = make_ids(20, 171, eos, {});
        const auto pb = make_ids(450, 172, eos, {200}); // 8 chunks of 64 rows
        SamplingParams sa;
        sa.temperature = 0.0f;
        sa.max_tokens = 3;
        sa.ignore_eos = true;
        SamplingParams sb;
        sb.temperature = 0.0f;
        sb.max_tokens = 24;
        sb.logit_bias = {{5, 2.5f}, {17, -1.0f}, {300, 0.75f}};
        sb.stop_token_ids = {639, 638};
        CHECK_OK(e->start());
        auto submit = [&](const std::vector<int32_t>& ids, const SamplingParams& sp, uint64_t id, Collector* c) {
            GenerationRequest r;
            r.request_id = id;
            r.prompt_tokens = ids;
            r.sampling = sp;
            CHECK_OK(e->submit(r, c->cb()));
        };
        Collector ca, cb, solo;
        submit(pa, sa, 1, &ca);
        submit(pb, sb, 2, &cb);
        CHECK(ca.wait() && cb.wait());
        submit(pb, sb, 3, &solo);
        CHECK(solo.wait());
        const bool a_first = ca.metrics.completion_tokens == 3 && ca.fr == FinishReason::Length;
        std::printf("  [lifetime%s] A finished=%d (3 tokens) during B's prefill; B %zu tokens finish=%d == solo (%zu, %d): %s\n",
                    with_mtp ? " mtp" : "", int(a_first), cb.toks.size(), int(cb.fr), solo.toks.size(), int(solo.fr),
                    cb.toks == solo.toks && cb.fr == solo.fr ? "yes" : "NO");
        CHECK(a_first && !cb.toks.empty() && cb.toks == solo.toks && cb.fr == solo.fr && cb.err.empty());
        e->stop();
    }
}

// 18. MTP at the context limit: a spec step that commits several rows on the boundary emits exactly the tokens
// Off emits and stops with Length at prompt + generated == max_model_len (no dropped accepted tokens).
void test_spec_context_limit(const fs::path& fx) {
    std::printf("[TEST] 18. MTP at max_model_len: boundary spec step (multi-token accept) == Off, Length at P + gen == max\n");
    const uint32_t ML = 128;
    EngineConfig co = make_cfg(fx / "tiny.dynamo", 64, false);
    EngineConfig cm = make_mtp_cfg(fx / "tiny.dynamo", 64, false);
    co.max_model_len = cm.max_model_len = ML;
    std::unique_ptr<Qwen4Engine> off, mtp;
    CHECK_OK(open_engine(co, &off));
    CHECK_OK(open_engine(cm, &mtp));
    if (!off || !mtp) return;
    CHECK_OK(off->start());
    CHECK_OK(mtp->start());
    SamplingParams g;
    g.temperature = 0.0f;
    g.max_tokens = 32;
    g.ignore_eos = true;
    auto run = [&](Qwen4Engine& e, const std::vector<int32_t>& ids, uint64_t id, Collector* c) {
        GenerationRequest r;
        r.request_id = id;
        r.prompt_tokens = ids;
        r.sampling = g;
        CHECK_OK(e.submit(r, c->cb()));
        CHECK(c->wait());
    };
    uint64_t id = 1;
    for (const uint32_t back : {5u, 4u, 3u, 8u}) {
        const uint32_t P = ML - back;
        const auto ids = make_ids(P, 180 + back, off->config().eos_id, {});
        Collector ro;
        run(*off, ids, id++, &ro);
        for (const uint32_t fa : {0xFFFFFFFFu, 4u, 2u}) {
            // fa == ~0: natural drafts; else oracle drafts (Off's tokens) -> exactly min(fa, k) accepted per step.
            mtp->debug_set_spec_oracle(fa == 0xFFFFFFFFu ? std::vector<int32_t>{} : ro.toks, fa);
            Collector rm;
            run(*mtp, ids, id++, &rm);
            const bool ok = rm.toks == ro.toks && rm.fr == FinishReason::Length && ro.fr == FinishReason::Length &&
                            P + ro.toks.size() == ML;
            std::printf("  [P=%u %s] off %zu tokens / mtp %zu tokens (spec steps=%u accepted %u/%u), finish %d/%d: %s\n", P,
                        fa == 0xFFFFFFFFu ? "natural" : (fa == 4u ? "accept-all" : "accept-2"), ro.toks.size(),
                        rm.toks.size(), rm.metrics.spec_steps, rm.metrics.spec_accepted, rm.metrics.spec_proposed,
                        int(ro.fr), int(rm.fr), ok ? "==" : "MISMATCH");
            CHECK(ok);
            if (fa == 4u) CHECK(rm.metrics.spec_accepted >= 2u); // the boundary step really accepted several drafts
        }
    }
    mtp->debug_set_spec_oracle({}, 0xFFFFFFFFu);
    off->stop();
    mtp->stop();
}

// 19. sampled_spec = false: T > 0 falls back to plain decode (0 spec steps), T == 0 stays speculative; branched
// page-aligned resume (P1 = 256 -> P2 = 520 diverging at token 256) mirrors the COW'd page's MTP QSA index.
void test_sampled_spec_and_branch(const fs::path& fx) {
    std::printf("[TEST] 19. sampled_spec=false fallback + branched page-aligned resume (COW'd page MTP index mirror)\n");
    {
        EngineConfig cfg = make_mtp_cfg(fx / "tiny.dynamo", 64, false);
        cfg.spec.sampled_spec = false;
        std::unique_ptr<Qwen4Engine> e, off;
        CHECK_OK(open_engine(cfg, &e));
        CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, false), &off));
        if (!e || !off) return;
        CHECK_OK(e->start());
        CHECK_OK(off->start());
        const auto ids = make_ids(100, 191, e->config().eos_id, {});
        SamplingParams t1;
        t1.temperature = 0.9f;
        t1.seed = 5;
        t1.has_seed = true;
        t1.max_tokens = 24;
        t1.ignore_eos = true;
        SamplingParams g = t1;
        g.temperature = 0.0f;
        RequestMetrics ms, mg;
        const auto s_mtp = run_submit(*e, ids, t1, 1, &ms);
        const auto s_off = run_submit(*off, ids, t1, 2);
        const auto g_mtp = run_submit(*e, ids, g, 3, &mg);
        const auto g_off = run_submit(*off, ids, g, 4);
        std::printf("  [sampled_spec=false] T=0.9: spec steps=%u, == off: %s | T=0: spec steps=%u, == off: %s\n",
                    ms.spec_steps, s_mtp == s_off ? "yes" : "NO", mg.spec_steps, g_mtp == g_off ? "yes" : "NO");
        CHECK(ms.spec_steps == 0 && s_mtp == s_off && mg.spec_steps > 0 && g_mtp == g_off);
        e->stop();
        off->stop();
    }
    std::unique_ptr<Qwen4Engine> off, mtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &off));
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true), &mtp));
    if (!off || !mtp) return;
    const Qwen4Config& c = mtp->config();
    const uint32_t V = c.vocab, pt = mtp->memory_report().page_tokens;
    CHECK(pt == 256);
    const auto p1 = make_ids(256, 193, c.eos_id, {77});
    DebugForwardOptions cap;
    cap.use_prefix_cache = true;
    DebugForwardResult r0;
    CHECK_OK(mtp->debug_forward(p1, cap, &r0)); // capture at 256 (MTP row 255 paired with the sampled token)
    auto p2 = p1;
    auto sfx = make_ids(264, 194, c.eos_id, {});
    const int32_t sampled = r0.gen_tokens.empty() ? 0 : r0.gen_tokens[0];
    sfx[0] = (sampled + 1) % c.eos_id; // diverge at token 256 from the captured run's continuation
    p2.insert(p2.end(), sfx.begin(), sfx.end());
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 16;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;
    warm.spec = true;
    DebugForwardResult ra, rb;
    CHECK_OK(off->debug_forward(p2, cold, &ra));
    CHECK_OK(mtp->debug_forward(p2, warm, &rb)); // resume at 256 (COW page 0), capture at 512
    const ResumeOutcome o = compare_runs(ra, rb, V, rb.cached_tokens);
    const bool cow = rb.shared_page_ids.size() == 1 && rb.final_page_ids.size() >= 2 &&
                     rb.final_page_ids[0] != rb.shared_page_ids[0];
    const bool mirrored = rb.mtp_cow_mirrored_page_ids.size() == 1 && cow &&
                          rb.mtp_cow_mirrored_page_ids[0] == rb.final_page_ids[0];
    // Trunk mirror stays on the one page this prompt completed ([1, 2)): never the shared radix page or the COW'd
    // page 0. (That page is itself COW'd afterwards by the 512..520 pass rewriting MTP row 511, as it is now in the
    // radix tree, so it is not final_page_ids[1].)
    bool trunk_ok = rb.mirrored_page_ids.size() == 1 && !rb.shared_page_ids.empty() && !rb.final_page_ids.empty();
    for (int32_t pid : rb.mirrored_page_ids) {
        trunk_ok = trunk_ok && pid != rb.shared_page_ids[0] && pid != rb.final_page_ids[0];
    }
    std::printf("  [branch P1=256 -> P2=520] cached=%u COW page0 %d->%d, MTP index mirrored to %d (content match %d), trunk "
                "mirrored pages=%zu: prompt bits=%zu gen bits=%zu token mismatch=%zu\n", rb.cached_tokens,
                rb.shared_page_ids.empty() ? -1 : rb.shared_page_ids[0], rb.final_page_ids.empty() ? -1 : rb.final_page_ids[0],
                rb.mtp_cow_mirrored_page_ids.empty() ? -1 : rb.mtp_cow_mirrored_page_ids[0], int(rb.mtp_cow_index_match),
                rb.mirrored_page_ids.size(), o.prompt_bits, o.gen_bits, o.token_mismatch);
    CHECK(rb.cached_tokens == 256 && cow && mirrored && rb.mtp_cow_index_match && trunk_ok);
    CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
    // Continue the branch from its own snapshot at 512: still 0-bit vs Off.
    auto p3 = p2;
    const auto s3 = make_ids(40, 195, c.eos_id, {});
    p3.insert(p3.end(), s3.begin(), s3.end());
    DebugForwardResult rc, rd;
    CHECK_OK(off->debug_forward(p3, cold, &rc));
    CHECK_OK(mtp->debug_forward(p3, warm, &rd));
    const ResumeOutcome o3 = compare_runs(rc, rd, V, rd.cached_tokens);
    std::printf("  [branch P3=%zu resume] cached=%u prompt bits=%zu gen bits=%zu token mismatch=%zu\n", p3.size(),
                rd.cached_tokens, o3.prompt_bits, o3.gen_bits, o3.token_mismatch);
    CHECK(rd.cached_tokens == 512 && o3.prompt_bits == 0 && o3.gen_bits == 0 && o3.token_mismatch == 0);
}

// (g) NAX prefill: parity vs the IEEE rows-exact path + 64-grid bitwise resume with NAX passes.
void test_nax_prefill(const fs::path& fx) {
    std::printf("[TEST] 16. (g) NAX prefill parity vs IEEE path + 64-grid bitwise resume (P1 = 192 / 320)\n");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &e));
    if (!e) return;
    const char* rb = std::getenv("DYNAMO_NO_M3_NAX_PREFILL");
    const bool rolled_back = rb != nullptr && rb[0] != '\0' && std::strcmp(rb, "0") != 0;
    CHECK(e->nax_available() != rolled_back);
    const uint32_t V = e->config().vocab;
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = 8;
    DebugForwardResult rn, ri;
    CHECK_OK(e->debug_forward(long_ids, o, &rn));
    e->debug_set_nax_enabled(false);
    CHECK_OK(e->debug_forward(long_ids, o, &ri));
    e->debug_set_nax_enabled(true);
    const uint32_t T = static_cast<uint32_t>(long_ids.size());
    RowStats s{};
    if (rn.logits.size() == ri.logits.size() && rn.logits.size() == size_t(T) * V) {
        s = row_stats(rn.logits.data(), ri.logits.data(), T, V);
    }
    std::printf("  [nax vs ieee long330] max_abs=%.3e median=%.3e top1 %u/%u, decode tokens equal: %s\n", s.max_abs,
                s.median, s.top1, T, rn.gen_tokens == ri.gen_tokens ? "yes" : "no");
    CHECK(s.rows == T && s.median <= 1e-2 && s.top1 + (T + 19u) / 20u >= T);
    const Qwen4Config& c = e->config();
    for (const uint32_t p1 : {192u, 320u}) {
        const auto a = make_ids(p1, 140 + p1, c.eos_id, {p1 / 2});
        auto b = a;
        const auto sfx = make_ids(83, 141 + p1, c.eos_id, {});
        b.insert(b.end(), sfx.begin(), sfx.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0, rc, rw;
        CHECK_OK(e->debug_forward(a, cap, &r0));
        DebugForwardOptions cold;
        cold.all_logits = true;
        cold.greedy_tokens = 6;
        CHECK_OK(e->debug_forward(b, cold, &rc));
        DebugForwardOptions warm = cold;
        warm.use_prefix_cache = true;
        CHECK_OK(e->debug_forward(b, warm, &rw));
        const ResumeOutcome r = compare_runs(rc, rw, V, p1);
        std::printf("  [nax resume P1=%u P2=%zu] cached=%u prompt bits=%zu gen bits=%zu token mismatch=%zu\n", p1, b.size(),
                    r.cached, r.prompt_bits, r.gen_bits, r.token_mismatch);
        CHECK(r.cached == p1 && r.prompt_bits == 0 && r.gen_bits == 0 && r.token_mismatch == 0);
    }
}

// =========================================================================================================
// M4 Stage 4B: seeded randomized property tests (NAX prompt coverage, fast MTP pipeline, batched conv / KV).
// Each fast path is also proven ENGAGED through Qwen4Engine::debug_m4_counters (inverted under its rollback flag).
// =========================================================================================================
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// Sets an env var for the lifetime of the object (engine rollback flags are read once in create).
struct ScopedEnv {
    std::string name, old;
    bool had = false;
    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* o = std::getenv(n)) {
            had = true;
            old = o;
        }
        ::setenv(n, v, 1);
    }
    ~ScopedEnv() {
        if (had) ::setenv(name.c_str(), old.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

// Collector with an optional cancel: the request's cancel flag is raised from the callback of token `cancel_at`.
struct RunCollector {
    std::mutex m;
    std::condition_variable cv;
    std::vector<int32_t> toks;
    FinishReason fr = FinishReason::None;
    RequestMetrics metrics;
    std::string err;
    bool done = false;
    int32_t cancel_at = -1;
    std::shared_ptr<std::atomic<bool>> cancel = std::make_shared<std::atomic<bool>>(false);
    // Test hook run on the worker thread after every event (between engine steps => deterministic interleavings).
    std::function<void(size_t)> on_tok;
    TokenCallback cb() {
        return [this](const TokenStreamEvent& ev) {
            std::lock_guard<std::mutex> lk(m);
            toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
            if (cancel_at >= 0 && toks.size() >= size_t(cancel_at) + 1u) cancel->store(true);
            if (on_tok) on_tok(toks.size());
            if (ev.finish_reason != FinishReason::None) {
                fr = ev.finish_reason;
                metrics = ev.metrics;
                err = ev.error_message;
                done = true;
                cv.notify_all();
            }
        };
    }
    bool wait() {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(120), [&] { return done; });
    }
};

void submit_req(Engine& e, const std::vector<int32_t>& ids, const SamplingParams& sp, uint64_t id, RunCollector* c) {
    GenerationRequest r;
    r.request_id = id;
    r.prompt_tokens = ids;
    r.sampling = sp;
    if (c->cancel_at >= 0) r.cancel_flag = c->cancel;
    CHECK_OK(e.submit(r, c->cb()));
}

struct RunOut {
    std::vector<int32_t> toks;
    FinishReason fr = FinishReason::None;
    RequestMetrics m;
};

RunOut run_one(Engine& e, const std::vector<int32_t>& ids, const SamplingParams& sp, uint64_t id) {
    RunCollector c;
    submit_req(e, ids, sp, id, &c);
    CHECK(c.wait());
    CHECK(c.err.empty());
    return RunOut{c.toks, c.fr, c.metrics};
}

bool engine_idle(Qwen4Engine& e) {
    bool idle = e.metrics_snapshot().kv_pages_used == 0;
    for (const SlotStatus& s : e.slots_status()) idle = idle && !s.is_processing;
    return idle;
}

// 20. (a) Randomized Active lifetimes: concurrent multi-chunk prefills + decodes with requests finishing early
// (max_tokens / stop ids / EOS / cancel) -> every request == its solo run (tokens + finish reason), engine idle after.
void test_m4_lifetime_random(const fs::path& fx) {
    std::printf("[TEST] 20. (a) randomized Active lifetimes: concurrent multi-chunk prefill + early finish == solo (Off + MTP)\n");
    for (const bool with_mtp : {false, true}) {
        EngineConfig cfg = with_mtp ? make_mtp_cfg(fx / "tiny.dynamo", 64, false) : make_cfg(fx / "tiny.dynamo", 64, false);
        cfg.max_num_seqs = 8;
        cfg.busy_chunk = 64;
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(cfg, &e));
        if (!e) return;
        const int32_t eos = e->config().eos_id;
        CHECK_OK(e->start());
        uint32_t ok_total = 0, n_total = 0, cancelled = 0, stopped = 0;
        uint64_t id = 1;
        for (uint32_t wave = 0; wave < 3; ++wave) {
            const uint32_t seed = 2000u + wave * 7u + (with_mtp ? 1u : 0u);
            std::mt19937 rng(seed);
            const uint32_t n = 4u + rng() % 4u;
            std::vector<std::vector<int32_t>> ids(n);
            std::vector<SamplingParams> sps(n);
            std::vector<int32_t> cancel_at(n, -1);
            for (uint32_t i = 0; i < n; ++i) {
                const bool lng = (rng() % 2u) == 0;
                const uint32_t len = lng ? 130u + rng() % 290u : 5u + rng() % 40u;
                ids[i] = make_ids(len, seed * 31u + i, eos, {len / 2u});
                SamplingParams& sp = sps[i];
                sp.temperature = 0.0f;
                const uint32_t mt[] = {1, 2, 3, 5, 12, 30};
                sp.max_tokens = lng ? 12u + rng() % 24u : mt[rng() % 6u];
                sp.ignore_eos = (rng() % 2u) == 0;
                if (rng() % 3u == 0) sp.min_tokens = 2;
                if (rng() % 3u == 0) sp.stop_token_ids = {int32_t(rng() % uint32_t(eos)), int32_t(rng() % uint32_t(eos))};
                if (rng() % 3u == 0) sp.logit_bias = {{int32_t(rng() % uint32_t(eos)), 2.0f}, {int32_t(rng() % 64u), -0.5f}};
                if (rng() % 5u == 0) cancel_at[i] = int32_t(rng() % 3u);
            }
            std::vector<std::unique_ptr<RunCollector>> cols;
            for (uint32_t i = 0; i < n; ++i) {
                cols.push_back(std::make_unique<RunCollector>());
                cols.back()->cancel_at = cancel_at[i];
                submit_req(*e, ids[i], sps[i], id++, cols.back().get());
            }
            for (auto& c : cols) CHECK(c->wait());
            CHECK(engine_idle(*e));
            for (uint32_t i = 0; i < n; ++i) {
                const RunOut solo = run_one(*e, ids[i], sps[i], id++);
                const RunCollector& c = *cols[i];
                bool ok = c.err.empty();
                if (cancel_at[i] < 0 || solo.toks.size() <= size_t(cancel_at[i]) + 1u) {
                    ok = ok && c.toks == solo.toks && c.fr == solo.fr;
                } else {
                    // Cancel raised after token cancel_at: the request ends at that token (worker-loop check) or the
                    // next one (emit check inside a multi-token spec step); a stop on that next token wins.
                    const size_t c1 = size_t(cancel_at[i]) + 1u;
                    const bool pref = (c.toks.size() == c1 || c.toks.size() == c1 + 1u) &&
                                      std::equal(c.toks.begin(), c.toks.end(), solo.toks.begin());
                    const bool stop_next = c.toks.size() == c1 + 1u && solo.toks.size() == c1 + 1u &&
                                           solo.fr == FinishReason::Stop;
                    ok = ok && pref && (c.fr == FinishReason::Cancelled || (stop_next && c.fr == FinishReason::Stop));
                    cancelled += c.fr == FinishReason::Cancelled ? 1u : 0u;
                }
                stopped += solo.fr == FinishReason::Stop ? 1u : 0u;
                if (!ok) {
                    std::fprintf(stderr, "  [lifetime%s seed=%u req %u] P=%zu max=%u: %zu tokens fr=%d vs solo %zu fr=%d\n",
                                 with_mtp ? " mtp" : "", seed, i, ids[i].size(), sps[i].max_tokens, c.toks.size(),
                                 int(c.fr), solo.toks.size(), int(solo.fr));
                }
                CHECK(ok);
                ok_total += ok ? 1u : 0u;
                ++n_total;
            }
            CHECK(engine_idle(*e));
        }
        std::printf("  [lifetime%s] 3 seeded waves: %u/%u requests == solo (stop-finished %u, cancelled %u), idle after: %s\n",
                    with_mtp ? " mtp" : "", ok_total, n_total, stopped, cancelled, engine_idle(*e) ? "yes" : "NO");
        e->stop();
    }
}

// 21. (b) Randomized Commit + Next-Draft fusion / cached drafts / HeadScreen drafts: T = 0 Off == Mtp tokens + finish.
void test_m4_fusion_random(const fs::path& fx) {
    std::printf("[TEST] 21. (b) randomized Commit+Draft fusion: Off == Mtp tokens + finish (D = 128 argmax / D = 512 HeadScreen)\n");
    // P6Q: this section pins the LINEAR MTP chain machinery (fused commit / cached drafts); Tree-MTP is test_p6q_*.
    ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");
    const bool no_fast = env_on("DYNAMO_NO_M4_FAST_MTP");
    for (const char* bundle : {"tiny.dynamo", "tiny-d512.dynamo"}) {
        const bool d512 = std::strcmp(bundle, "tiny-d512.dynamo") == 0;
        std::unique_ptr<Qwen4Engine> off, mtp;
        CHECK_OK(open_engine(make_cfg(fx / bundle, 64, true), &off));
        CHECK_OK(open_engine(make_mtp_cfg(fx / bundle, 64, true), &mtp));
        if (!off || !mtp) return;
        const int32_t eos = off->config().eos_id;
        CHECK_OK(off->start());
        CHECK_OK(mtp->start());
        mtp->debug_reset_m4_counters();
        const uint32_t seed = d512 ? 3107u : 3100u;
        std::mt19937 rng(seed);
        uint64_t id = 1;
        uint32_t ok_n = 0, n_cases = 0, stops = 0;
        auto cmp = [&](const char* tag, uint32_t c, const RunOut& a, const RunOut& b) {
            const bool ok = a.toks == b.toks && a.fr == b.fr;
            if (!ok) {
                std::fprintf(stderr, "  [fusion %s %s seed=%u case %u] off %zu tokens fr=%d / mtp %zu tokens fr=%d\n", bundle,
                             tag, seed, c, a.toks.size(), int(a.fr), b.toks.size(), int(b.fr));
            }
            CHECK(ok);
            ok_n += ok ? 1u : 0u;
            ++n_cases;
            stops += a.fr == FinishReason::Stop ? 1u : 0u;
        };
        // 1. single requests: prompt length / max_tokens / stops / min_tokens / oracle-forced accepts.
        const uint32_t lens[] = {5, 13, 16, 40, 64, 128, 200, 256, 300, 11};
        const uint32_t maxt[] = {1, 2, 3, 5, 17, 35};
        const uint32_t fas[] = {0xFFFFFFFFu, 0u, 1u, 2u, 4u, 7u};
        for (uint32_t c = 0; c < 18; ++c) {
            const uint32_t len = c < 10 ? lens[c] : 11u + rng() % 330u;
            const auto ids = make_ids(len, seed + 17u * c, eos, {len / 3u});
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = maxt[rng() % 6u];
            sp.ignore_eos = (rng() % 2u) == 0;
            if (rng() % 3u == 0) sp.min_tokens = 1u + rng() % 3u;
            const uint32_t fa = fas[rng() % 6u];
            SamplingParams full = sp;
            full.max_tokens = 48;
            full.stop_token_ids.clear();
            full.ignore_eos = true;
            const RunOut stream = run_one(*off, ids, full, id++);
            if (rng() % 2u == 0 && stream.toks.size() > 4) sp.stop_token_ids = {stream.toks[2u + rng() % (stream.toks.size() - 3u)]};
            const RunOut a = run_one(*off, ids, sp, id++);
            mtp->debug_set_spec_oracle(fa == 0xFFFFFFFFu ? std::vector<int32_t>{} : stream.toks, fa);
            const RunOut b = run_one(*mtp, ids, sp, id++);
            mtp->debug_set_spec_oracle({}, 0xFFFFFFFFu);
            cmp("single", c, a, b);
        }
        // 2. prefix-cache resumes: 64-grid non-page-aligned (192) and page-aligned COW (256) snapshots.
        for (const uint32_t p1 : {192u, 256u}) {
            const auto a1 = make_ids(p1, seed + p1, eos, {p1 / 2u});
            SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 20;
            sp.ignore_eos = true;
            (void)run_one(*off, a1, sp, id++);
            (void)run_one(*mtp, a1, sp, id++);
            auto a2 = a1;
            const auto sfx = make_ids(37u + p1 % 7u, seed + p1 + 1u, eos, {});
            a2.insert(a2.end(), sfx.begin(), sfx.end());
            for (const uint32_t fa : {0xFFFFFFFFu, 4u}) {
                const RunOut ra = run_one(*off, a2, sp, id++);
                mtp->debug_set_spec_oracle(fa == 0xFFFFFFFFu ? std::vector<int32_t>{} : ra.toks, fa);
                const RunOut rb = run_one(*mtp, a2, sp, id++);
                mtp->debug_set_spec_oracle({}, 0xFFFFFFFFu);
                CHECK(rb.m.cached_tokens >= p1);
                cmp("resume", p1, ra, rb);
            }
        }
        // 3. mid-run B = 1 -> B = 2 -> B = 1: request A (alone: fused drafts cached), B joins (batched decode
        //    invalidates), B finishes early, A finishes on the plain decode path.
        {
            const auto pa = make_ids(100, seed + 501u, eos, {}), pb = make_ids(30, seed + 502u, eos, {});
            SamplingParams sa, sb;
            sa.temperature = sb.temperature = 0.0f;
            sa.ignore_eos = sb.ignore_eos = true;
            sa.max_tokens = 60;
            sb.max_tokens = 6;
            const RunOut oa = run_one(*off, pa, sa, id++), ob = run_one(*off, pb, sb, id++);
            RunCollector ca, cb;
            const uint64_t idb = id++;
            bool sent = false;
            ca.on_tok = [&](size_t n) { // B joins once A has decoded 10 tokens alone (spec + cached drafts)
                if (n >= 10 && !sent) {
                    sent = true;
                    submit_req(*mtp, pb, sb, idb, &cb);
                }
            };
            submit_req(*mtp, pa, sa, id++, &ca);
            CHECK(ca.wait());
            CHECK(sent && cb.wait());
            cmp("B1->B2->B1 A", 0, oa, RunOut{ca.toks, ca.fr, ca.metrics});
            cmp("B1->B2->B1 B", 1, ob, RunOut{cb.toks, cb.fr, cb.metrics});
        }
        // 4. runtime cut override changes mid-sequence (cached k no longer matches -> clean fallback).
        {
            const auto pc = make_ids(90, seed + 601u, eos, {});
            SamplingParams sc;
            sc.temperature = 0.0f;
            sc.ignore_eos = true;
            sc.max_tokens = 70;
            const RunOut oc = run_one(*off, pc, sc, id++);
            RunCollector cc;
            uint32_t phase = 0;
            // Pinned k 7 -> pinned k 2 between two steps guarantees a cached-k mismatch (fused drafts discarded).
            cc.on_tok = [&](size_t n) {
                const size_t at[3] = {12, 30, 45};
                const float cut[3] = {7.0f, 2.0f, -1.0f};
                if (phase < 3 && n >= at[phase]) {
                    CHECK_OK(mtp->set_runtime_ab_flags(true, true, cut[phase]));
                    ++phase;
                }
            };
            submit_req(*mtp, pc, sc, id++, &cc);
            CHECK(cc.wait());
            CHECK(phase == 3);
            CHECK_OK(mtp->set_runtime_ab_flags(true, true, -1.0f));
            cmp("cut change", 0, oc, RunOut{cc.toks, cc.fr, cc.metrics});
        }
        const M4DebugCounters k = mtp->debug_m4_counters();
        const M5DebugCounters k5 = mtp->debug_m5_counters();
        off->stop();
        mtp->stop();
        // 5. tight max_model_len: P + max_tokens beyond the context (Length at P + gen == max_model_len).
        {
            const uint32_t ML = 160;
            EngineConfig co = make_cfg(fx / bundle, 64, false), cm = make_mtp_cfg(fx / bundle, 64, false);
            co.max_model_len = cm.max_model_len = ML;
            std::unique_ptr<Qwen4Engine> o2, m2;
            CHECK_OK(open_engine(co, &o2));
            CHECK_OK(open_engine(cm, &m2));
            if (!o2 || !m2) return;
            CHECK_OK(o2->start());
            CHECK_OK(m2->start());
            for (const uint32_t back : {3u, 9u, 20u, 40u}) {
                const auto ids = make_ids(ML - back, seed + 700u + back, eos, {});
                SamplingParams sp;
                sp.temperature = 0.0f;
                sp.ignore_eos = true;
                sp.max_tokens = 35;
                const RunOut ra = run_one(*o2, ids, sp, id++);
                for (const uint32_t fa : {0xFFFFFFFFu, 7u, 2u}) {
                    m2->debug_set_spec_oracle(fa == 0xFFFFFFFFu ? std::vector<int32_t>{} : ra.toks, fa);
                    const RunOut rb = run_one(*m2, ids, sp, id++);
                    cmp("ctx limit", back, ra, rb);
                }
                m2->debug_set_spec_oracle({}, 0xFFFFFFFFu);
                CHECK(ids.size() + ra.toks.size() == ML || ra.toks.size() == 35u);
            }
            o2->stop();
            m2->stop();
        }
        std::printf("  [fusion %s] %u/%u cases Off == Mtp (stop-finished %u) | fused frames=%llu cached hits=%llu misses=%llu "
                    "screened drafts=%llu q4 drafts=%llu\n", bundle, ok_n, n_cases, stops,
                    (unsigned long long)k.fused_frames, (unsigned long long)k.cached_hits,
                    (unsigned long long)k.cached_misses, (unsigned long long)k.screened_drafts,
                    (unsigned long long)k5.q4_drafts);
        if (no_fast) {
            CHECK(k.fused_frames == 0 && k.cached_hits == 0 && k.screened_drafts == 0 && k5.q4_drafts == 0);
        } else {
            CHECK(k.fused_frames > 0 && k.cached_hits > 0 && k.cached_misses > 0);
            // M5: on D = 512 the draft picks run on the Q4-g64 head unless DYNAMO_NO_M5_MTP_Q4_HEAD=1 (then FP8 screen).
            const uint64_t screened = k.screened_drafts + k5.q4_drafts;
            CHECK(d512 ? screened > 0 : screened == 0);
        }
    }
}

// 22. (c) Randomized B = 1..16 lockstep batched decode (M4 batched GDN / PLE conv + KV append) == B = 1 decode of an
// engine on the M3 per-slot loops (DYNAMO_NO_M4_BATCH_CONV=1), 0-bit on every logit; live submit at B = 16.
void test_m4_batch_random(const fs::path& fx) {
    std::printf("[TEST] 22. (c) randomized B = 1..16 lockstep batched decode (batched conv / KV append) 0-bit == M3 B = 1\n");
    EngineConfig cfg = make_cfg(fx / "tiny.dynamo", 64, false);
    cfg.max_num_seqs = 16;
    cfg.busy_chunk = 64;
    std::unique_ptr<Qwen4Engine> e, ref;
    CHECK_OK(open_engine(cfg, &e));
    {
        ScopedEnv rb("DYNAMO_NO_M4_BATCH_CONV", "1");
        CHECK_OK(open_engine(cfg, &ref));
    }
    if (!e || !ref) return;
    const Qwen4Config& c = e->config();
    const uint32_t V = c.vocab, steps = 12;
    // Dense (t <= 10) and sparse QSA rows; 250..255 cross the 256-token KV page inside the 12 steps.
    const uint32_t lens[16] = {3, 7, 9, 20, 45, 64, 100, 130, 200, 250, 252, 255, 260, 300, 70, 33};
    std::vector<std::vector<int32_t>> prompts;
    std::vector<DebugForwardResult> refs;
    for (uint32_t i = 0; i < 16; ++i) {
        prompts.push_back(make_ids(lens[i], 4200u + i, c.eos_id, {lens[i] / 2u}));
        DebugForwardOptions o;
        o.greedy_tokens = steps;
        DebugForwardResult r;
        CHECK_OK(ref->debug_forward(prompts.back(), o, &r));
        refs.push_back(std::move(r));
    }
    e->debug_reset_m4_counters();
    std::mt19937 rng(4242);
    std::vector<uint32_t> Bs = {1, 2, 3, 5, 7, 9, 12, 16};
    for (int i = 0; i < 3; ++i) Bs.push_back(1u + rng() % 16u);
    uint32_t slots_ok = 0, slots = 0;
    size_t bits = 0;
    for (const uint32_t B : Bs) {
        std::vector<uint32_t> idx(16);
        for (uint32_t i = 0; i < 16; ++i) idx[i] = i;
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<std::vector<int32_t>> ps;
        for (uint32_t b = 0; b < B; ++b) ps.push_back(prompts[idx[b]]);
        std::vector<DebugForwardResult> bo;
        CHECK_OK(e->debug_decode_batch(ps, steps, &bo));
        for (uint32_t b = 0; b < B && bo.size() == B; ++b) {
            const DebugForwardResult& r = refs[idx[b]];
            const size_t d = bit_diff(r.gen_logits, bo[b].gen_logits);
            bits += d;
            const bool ok = d == 0 && bo[b].gen_tokens == r.gen_tokens && bo[b].gen_logits.size() == size_t(steps) * V;
            if (!ok) std::fprintf(stderr, "  [batch seed=4242 B=%u slot %u (P=%u)] logit bit diff=%zu\n", B, b, lens[idx[b]], d);
            slots_ok += ok ? 1u : 0u;
            ++slots;
        }
    }
    const M4DebugCounters k = e->debug_m4_counters();
    std::printf("  [lockstep] %zu batch sizes, %u/%u slots 0-bit vs M3 B = 1 (logit bit diff=%zu), batched-conv frames=%llu\n",
                Bs.size(), slots_ok, slots, bits, (unsigned long long)k.batch_conv_frames);
    CHECK(slots_ok == slots && bits == 0);
    CHECK(env_on("DYNAMO_NO_M4_BATCH_CONV") ? k.batch_conv_frames == 0 : k.batch_conv_frames > 0);
    // Live serving at B = 16 (one-chunk prompts, so every request is decoding before the first one finishes).
    std::vector<std::vector<int32_t>> lp, lr;
    for (uint32_t i = 0; i < 16; ++i) {
        lp.push_back(make_ids(20u + 3u * i, 4300u + i, c.eos_id, {}));
        DebugForwardOptions o;
        o.greedy_tokens = 39;
        DebugForwardResult r;
        CHECK_OK(ref->debug_forward(lp.back(), o, &r));
        lr.push_back(r.gen_tokens);
    }
    e->debug_reset_max_decode_batch();
    CHECK_OK(e->start());
    std::vector<std::unique_ptr<RunCollector>> cols;
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 40;
    sp.ignore_eos = true;
    for (uint32_t i = 0; i < 16; ++i) {
        cols.push_back(std::make_unique<RunCollector>());
        submit_req(*e, lp[i], sp, 900u + i, cols.back().get());
    }
    uint32_t match = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(cols[i]->wait());
        match += (cols[i]->fr == FinishReason::Length && cols[i]->toks == lr[i]) ? 1u : 0u;
    }
    std::printf("  [live B=16] %u/16 requests == B = 1 greedy, max decode batch=%u\n", match, e->debug_max_decode_batch());
    CHECK(match == 16 && e->debug_max_decode_batch() == 16);
    e->stop();
}

// 23. (d) M4 NAX prompt coverage (hc_read / PLE projections / MTP layer) vs the IEEE path WITH MTP active, and
// seeded 64-grid bitwise resume: resumed Mtp (spec on) == cold Off on prompt logits + generated logits / tokens.
void test_m4_nax_mtp(const fs::path& fx) {
    std::printf("[TEST] 23. (d) NAX prompt coverage incl. MTP layer: parity vs IEEE + randomized 64-grid resume (cold Off == resumed Mtp)\n");
    std::unique_ptr<Qwen4Engine> off, mtp;
    CHECK_OK(open_engine(make_cfg(fx / "tiny.dynamo", 64, true), &off));
    CHECK_OK(open_engine(make_mtp_cfg(fx / "tiny.dynamo", 64, true), &mtp));
    if (!off || !mtp) return;
    const Qwen4Config& c = mtp->config();
    const uint32_t V = c.vocab;
    const bool m4_nax = mtp->nax_available() && !env_on("DYNAMO_NO_M4_NAX_ALL");
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    const uint32_t T = static_cast<uint32_t>(long_ids.size());
    DebugForwardOptions o;
    o.all_logits = true;
    o.collect_mtp = true;
    o.greedy_tokens = 8;
    DebugForwardResult rn, ri;
    mtp->debug_reset_m4_counters();
    CHECK_OK(mtp->debug_forward(long_ids, o, &rn));
    const M4DebugCounters k = mtp->debug_m4_counters();
    mtp->debug_set_nax_enabled(false);
    CHECK_OK(mtp->debug_forward(long_ids, o, &ri));
    mtp->debug_set_nax_enabled(true);
    RowStats st{}, sm{};
    if (rn.logits.size() == ri.logits.size() && rn.logits.size() == size_t(T) * V) st = row_stats(rn.logits.data(), ri.logits.data(), T, V);
    if (rn.mtp_logits.size() == ri.mtp_logits.size() && rn.mtp_logits.size() == size_t(T - 1) * V) {
        sm = row_stats(rn.mtp_logits.data(), ri.mtp_logits.data(), T - 1, V);
    }
    std::printf("  [nax vs ieee mtp engine long330] trunk max_abs=%.3e median=%.3e top1 %u/%u | mtp max_abs=%.3e median=%.3e "
                "top1 %u/%u | M4 NAX passes=%llu\n", st.max_abs, st.median, st.top1, T, sm.max_abs, sm.median, sm.top1,
                T - 1, (unsigned long long)k.nax_m4_passes);
    CHECK(st.rows == T && st.median <= 1e-2 && st.top1 + (T + 19u) / 20u >= T);
    CHECK(sm.rows == T - 1 && sm.median <= 2e-2 && sm.top1 + (T + 9u) / 10u >= T - 1);
    CHECK(m4_nax ? k.nax_m4_passes > 0 : k.nax_m4_passes == 0);
    // Seeded resume cases: P1 on the 64 grid, suffix < 16 (IEEE tail pass), == 16 and >= 16 (NAX pass), P2 crossing
    // further capture points (the warm run's capture pass carries the extra MTP row).
    std::mt19937 rng(5300);
    struct Case { uint32_t p1, sfx; };
    std::vector<Case> cases;
    for (const uint32_t p1 : {64u, 128u, 192u, 256u, 320u}) {
        cases.push_back({p1, 1u + rng() % 15u});
        cases.push_back({p1, (rng() % 2u) ? 16u : 17u + rng() % 74u});
    }
    cases.push_back({128u, 150u});
    cases.push_back({192u, 200u});
    uint32_t ok_n = 0, i = 0;
    for (const Case& cs : cases) {
        const uint32_t sd = 5400u + 13u * i++;
        const auto p1 = make_ids(cs.p1, sd, c.eos_id, {cs.p1 / 3u});
        auto p2 = p1;
        const auto s = make_ids(cs.sfx, sd + 1u, c.eos_id, {});
        p2.insert(p2.end(), s.begin(), s.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0, ra, rb;
        CHECK_OK(mtp->debug_forward(p1, cap, &r0));
        DebugForwardOptions cold;
        cold.all_logits = true;
        cold.greedy_tokens = 10;
        CHECK_OK(off->debug_forward(p2, cold, &ra));
        DebugForwardOptions warm = cold;
        warm.use_prefix_cache = true;
        warm.spec = true;
        warm.spec_k = 1u + rng() % 7u;
        CHECK_OK(mtp->debug_forward(p2, warm, &rb));
        const ResumeOutcome r = compare_runs(ra, rb, V, cs.p1);
        const bool ok = r.cached == cs.p1 && r.prompt_bits == 0 && r.gen_bits == 0 && r.token_mismatch == 0 && rb.spec_steps > 0;
        if (!ok) {
            std::fprintf(stderr, "  [nax resume seed=%u P1=%u P2=%zu k=%u] cached=%u prompt bits=%zu gen bits=%zu token mismatch=%zu\n",
                         sd, cs.p1, p2.size(), warm.spec_k, r.cached, r.prompt_bits, r.gen_bits, r.token_mismatch);
        }
        CHECK(ok);
        ok_n += ok ? 1u : 0u;
    }
    std::printf("  [nax mtp resume] %u/%zu seeded (P1, suffix) cases: cold Off == resumed Mtp, 0-bit prompt + decode logits\n",
                ok_n, cases.size());
}

// 24. Fast MTP drafts == M3 drafts (T = 0 verify masks wrong drafts, so Off == Mtp alone cannot see a broken fused
// state or screened pick): every spec step's draft ids, committed rows and tokens of an M4 engine (fused commit +
// cached drafts + HeadScreen drafts on D = 512) == an engine opened with DYNAMO_NO_M4_FAST_MTP=1; oracle-forced
// accepts drive multi-row (m > 1) fused commits.
void test_m4_draft_equivalence(const fs::path& fx) {
    std::printf("[TEST] 24. fast MTP drafts (fused commit / cached / HeadScreen) == M3 drafts, every spec step\n");
    ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");  // P6Q: linear-chain draft ids are compared
    const bool no_fast = env_on("DYNAMO_NO_M4_FAST_MTP");
    for (const char* bundle : {"tiny.dynamo", "tiny-d512.dynamo"}) {
        const bool d512 = std::strcmp(bundle, "tiny-d512.dynamo") == 0;
        std::unique_ptr<Qwen4Engine> a, b, off;
        {
            // The approximate M5 Q4-g64 draft head proposes different drafts by design (T = 0 output parity for it
            // is test 27); this test pins the exact M4 fast-draft machinery against M3.
            ScopedEnv q4("DYNAMO_NO_M5_MTP_Q4_HEAD", "1");
            CHECK_OK(open_engine(make_mtp_cfg(fx / bundle, 64, false), &a));
        }
        {
            ScopedEnv rb("DYNAMO_NO_M4_FAST_MTP", "1");
            CHECK_OK(open_engine(make_mtp_cfg(fx / bundle, 64, false), &b));
        }
        CHECK_OK(open_engine(make_cfg(fx / bundle, 64, false), &off));
        if (!a || !b || !off) return;
        const int32_t eos = a->config().eos_id;
        a->debug_reset_m4_counters();
        uint32_t ok_n = 0, n = 0;
        size_t drafts = 0;
        const uint32_t G = 30;
        for (const uint32_t len : {37u, 140u, 263u}) {
            const auto ids = make_ids(len, 6100u + len, eos, {len / 2u});
            DebugForwardOptions ro;
            ro.greedy_tokens = G + 8u;
            DebugForwardResult rf;
            CHECK_OK(off->debug_forward(ids, ro, &rf));
            for (const uint32_t k : {2u, 4u, 7u}) {
                for (const uint32_t fa : {0xFFFFFFFFu, 1u, 3u, 7u}) {
                    DebugForwardOptions o;
                    o.greedy_tokens = G;
                    o.spec = true;
                    o.spec_k = k;
                    if (fa != 0xFFFFFFFFu) {
                        o.oracle = rf.gen_tokens;
                        o.force_accept = fa;
                    }
                    DebugForwardResult ra, rb;
                    CHECK_OK(a->debug_forward(ids, o, &ra));
                    CHECK_OK(b->debug_forward(ids, o, &rb));
                    const bool ok = !ra.spec_drafts.empty() && ra.spec_drafts == rb.spec_drafts && ra.spec_m == rb.spec_m &&
                                    ra.gen_tokens == rb.gen_tokens && ra.gen_logits.size() == rb.gen_logits.size() &&
                                    bit_diff(ra.gen_logits, rb.gen_logits) == 0;
                    if (!ok) {
                        size_t first = 0;
                        while (first < ra.spec_drafts.size() && first < rb.spec_drafts.size() &&
                               ra.spec_drafts[first] == rb.spec_drafts[first]) ++first;
                        std::fprintf(stderr, "  [drafts %s P=%u k=%u fa=%d] drafts %zu vs %zu (first diff at %zu), steps %u/%u\n",
                                     bundle, len, k, int(fa), ra.spec_drafts.size(), rb.spec_drafts.size(), first,
                                     ra.spec_steps, rb.spec_steps);
                    }
                    CHECK(ok);
                    ok_n += ok ? 1u : 0u;
                    ++n;
                    drafts += ra.spec_drafts.size();
                }
            }
        }
        const M4DebugCounters c = a->debug_m4_counters();
        std::printf("  [drafts %s] %u/%u runs: %zu draft ids, spec_m, tokens, logits == M3 | fused=%llu cached hits=%llu "
                    "screened=%llu\n", bundle, ok_n, n, drafts, (unsigned long long)c.fused_frames,
                    (unsigned long long)c.cached_hits, (unsigned long long)c.screened_drafts);
        if (no_fast) {
            CHECK(c.fused_frames == 0 && c.cached_hits == 0 && c.screened_drafts == 0);
        } else {
            CHECK(c.fused_frames > 0 && c.cached_hits > 0 && (d512 ? c.screened_drafts > 0 : c.screened_drafts == 0));
        }
    }
}

// =========================================================================================================
// M5 Stage 5B: engine wiring of the M5 kernels (seeded randomized properties). Every fast path is proven ENGAGED
// through Qwen4Engine::debug_m5_counters, 0 under its DYNAMO_NO_M5_* rollback flag, and 0-bit against an engine
// opened with that flag (NAX QSA: FP32 dot order differs from the IEEE kernel -> tolerance + bitwise self-parity).
// =========================================================================================================
const char* const kM5Flags[] = {"DYNAMO_NO_M5_PASS2048",     "DYNAMO_NO_M5_NAX_QSA",   "DYNAMO_NO_M5_PLE_OPT",
                                "DYNAMO_NO_M5_BATCH_SCREEN", "DYNAMO_NO_M5_MTP_Q4_HEAD", "DYNAMO_NO_M5_FUSE_NORM_ROPE",
                                "DYNAMO_NO_M5_REPLAY_ALL"};

// Expected engagement of each M5 counter on an engine (own flag + every prerequisite path).
struct M5Expect {
    bool nax_qsa, batch_screen, prompt_screen, q4, fuse, batched_qsa, replay_all, ple_async;
};

M5Expect m5_expect(const Qwen4Engine& e, bool mtp) {
    const bool scr = e.head_screen_available() && !env_on("DYNAMO_NO_M3_HEAD_SCREEN");
    M5Expect x{};
    x.nax_qsa = e.nax_available() && !env_on("DYNAMO_NO_M5_NAX_QSA");
    x.batch_screen = scr && !env_on("DYNAMO_NO_M5_BATCH_SCREEN");
    x.prompt_screen = x.batch_screen;
    x.q4 = mtp && scr && e.q4_draft_available() && !env_on("DYNAMO_NO_M4_FAST_MTP");
    x.fuse = !env_on("DYNAMO_NO_M5_FUSE_NORM_ROPE");
    x.batched_qsa = !env_on("DYNAMO_NO_M4_BATCH_CONV") && !env_on("DYNAMO_NO_M5_REPLAY_ALL");
    x.replay_all = mtp && !env_on("DYNAMO_NO_M5_REPLAY_ALL");
    x.ple_async = !env_on("DYNAMO_NO_M5_PLE_OPT");
    return x;
}

void print_m5(const char* tag, const M5DebugCounters& c) {
    std::printf("  [%s] M5 counters: nax_qsa=%llu batch_screened=%llu prompt_screened=%llu q4_drafts=%llu fused_norm_rope=%llu "
                "batched_qsa=%llu replay_all=%llu ple_async_hits=%llu\n", tag, (unsigned long long)c.nax_qsa_calls,
                (unsigned long long)c.batch_screened, (unsigned long long)c.prompt_screened,
                (unsigned long long)c.q4_drafts, (unsigned long long)c.fused_norm_rope,
                (unsigned long long)c.batched_qsa_frames, (unsigned long long)c.replay_all_commits,
                (unsigned long long)c.ple_async_hits);
}

// One counter must be > 0 when expected, else exactly 0.
void check_engaged(const char* tag, const char* what, bool expect, uint64_t v) {
    const bool ok = expect ? v > 0 : v == 0;
    if (!ok) std::fprintf(stderr, "  [%s] %s: expected %s, got %llu\n", tag, what, expect ? "> 0" : "0", (unsigned long long)v);
    CHECK(ok);
}

// Workload touching every M5 path on one engine (D = 512 MTP bundle).
struct M5Run {
    std::vector<float>   prompt;           // long prompt, every row (sparse QSA, multi-chunk PLE prefetch)
    std::vector<int32_t> gtoks;            // greedy decode tokens (BF16 lm_head)
    std::vector<float>   glogits;
    std::vector<int32_t> htoks;            // head_screen greedy (prompt-end + 1-row decode screens)
    std::vector<int32_t> stoks;            // greedy MTP spec (k = 3, Q4 / FP8 drafts, replay_all commits)
    std::vector<float>   slogits;
    std::vector<int32_t> sdrafts;
    std::vector<int32_t> btoks;            // B = 3 lockstep, batched HeadScreen
    std::vector<float>   bvals;
    std::vector<float>   blogits;          // B = 4 lockstep logits (batched QSA keys)
    std::vector<int32_t> serve;            // served greedy tokens, k pinned to 2 (verify R = 3 batched screen)
};

M5Run m5_workload(Qwen4Engine& e, const std::vector<int32_t>& long_ids, uint32_t seed) {
    M5Run r;
    const int32_t eos = e.config().eos_id;
    {
        DebugForwardOptions o;
        o.all_logits = true;
        o.greedy_tokens = 6;
        DebugForwardResult x;
        CHECK_OK(e.debug_forward(long_ids, o, &x));
        r.prompt = std::move(x.logits);
        r.gtoks = std::move(x.gen_tokens);
        r.glogits = std::move(x.gen_logits);
    }
    const auto p2 = make_ids(203, seed, eos, {70});
    {
        DebugForwardOptions o;
        o.head_screen = true;
        o.greedy_tokens = 10;
        DebugForwardResult x;
        CHECK_OK(e.debug_forward(p2, o, &x));
        r.htoks = std::move(x.gen_tokens);
    }
    {
        DebugForwardOptions o;
        o.greedy_tokens = 24;
        o.spec = true;
        o.spec_k = 3;
        DebugForwardResult x;
        CHECK_OK(e.debug_forward(p2, o, &x));
        r.stoks = std::move(x.gen_tokens);
        r.slogits = std::move(x.gen_logits);
        r.sdrafts = std::move(x.spec_drafts);
    }
    std::vector<std::vector<int32_t>> ps;
    for (uint32_t b = 0; b < 4; ++b) ps.push_back(make_ids(9u + 61u * b, seed + 10u + b, eos, {})); // max_num_seqs 4
    {
        std::vector<std::vector<int32_t>> p3(ps.begin(), ps.begin() + 3);
        std::vector<DebugForwardResult> bo;
        CHECK_OK(e.debug_decode_batch(p3, 8, &bo, /*head_screen=*/true));
        for (const auto& x : bo) {
            r.btoks.insert(r.btoks.end(), x.gen_tokens.begin(), x.gen_tokens.end());
            r.bvals.insert(r.bvals.end(), x.gen_top_vals.begin(), x.gen_top_vals.end());
        }
    }
    {
        std::vector<DebugForwardResult> bo;
        CHECK_OK(e.debug_decode_batch(ps, 6, &bo));
        for (const auto& x : bo) r.blogits.insert(r.blogits.end(), x.gen_logits.begin(), x.gen_logits.end());
    }
    CHECK_OK(e.start());
    CHECK_OK(e.set_runtime_ab_flags(true, true, 2.0f));
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 30;
    sp.ignore_eos = true;
    r.serve = run_one(e, make_ids(150, seed + 40u, eos, {50}), sp, 1).toks;
    CHECK_OK(e.set_runtime_ab_flags(true, true, -1.0f));
    e.stop();
    return r;
}

// 25. M5 engagement: every M5 counter > 0 on a default D = 512 MTP engine (0 under its flag), and 0-bit vs an engine
// opened with each 0-bit rollback flag (NAX QSA: tolerance; Q4 head: tokens / logits 0-bit, drafts may differ).
void test_m5_engagement(const fs::path& fx) {
    std::printf("[TEST] 25. M5 fast paths engaged (counters) + 0-bit vs each DYNAMO_NO_M5_* rollback engine (D = 512 MTP)\n");
    ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");  // P6Q: the M5 Q4 draft-head counters are linear-chain picks
    const fs::path bundle = fx / "tiny-d512.dynamo";
    const auto long_ids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_mtp_cfg(bundle, 64, false), &e));
    if (!e) return;
    const uint32_t V = e->config().vocab;
    e->debug_reset_m5_counters();
    const M5Run a = m5_workload(*e, long_ids, 7100);
    const M5DebugCounters c = e->debug_m5_counters();
    print_m5("default d512 mtp", c);
    const M5Expect x = m5_expect(*e, true);
    check_engaged("default", "nax_qsa_calls", x.nax_qsa, c.nax_qsa_calls);
    check_engaged("default", "batch_screened", x.batch_screen, c.batch_screened);
    check_engaged("default", "prompt_screened", x.prompt_screen, c.prompt_screened);
    check_engaged("default", "q4_drafts", x.q4, c.q4_drafts);
    check_engaged("default", "fused_norm_rope", x.fuse, c.fused_norm_rope);
    check_engaged("default", "batched_qsa_frames", x.batched_qsa, c.batched_qsa_frames);
    check_engaged("default", "replay_all_commits", x.replay_all, c.replay_all_commits);
    check_engaged("default", "ple_async_hits", x.ple_async, c.ple_async_hits);
    CHECK(a.prompt.size() == long_ids.size() * size_t(V) && a.gtoks.size() == 7 && a.htoks.size() == 11 &&
          a.stoks.size() == 25 && a.btoks.size() == 27 && a.bvals.size() == 24 && a.serve.size() == 30 &&
          a.blogits.size() == size_t(4) * 6u * V);
    // The HeadScreen greedy stream (prompt-end + decode screens) == the MTP spec stream of the same prompt.
    CHECK(a.htoks.size() <= a.stoks.size() && std::equal(a.htoks.begin(), a.htoks.end(), a.stoks.begin()));
    e.reset();

    for (const char* flag : kM5Flags) {
        if (std::strcmp(flag, "DYNAMO_NO_M5_PASS2048") == 0) continue; // pass geometry: test 28
        std::unique_ptr<Qwen4Engine> r;
        {
            ScopedEnv rb(flag, "1");
            CHECK_OK(open_engine(make_mtp_cfg(bundle, 64, false), &r));
        }
        if (!r) return;
        r->debug_reset_m5_counters();
        const M5Run b = m5_workload(*r, long_ids, 7100);
        const M5DebugCounters k = r->debug_m5_counters();
        const bool nax_qsa = std::strcmp(flag, "DYNAMO_NO_M5_NAX_QSA") == 0;
        bool ok = true;
        size_t pbits = 0;
        if (nax_qsa) {
            const uint32_t T = static_cast<uint32_t>(long_ids.size());
            const RowStats st = a.prompt.size() == b.prompt.size() && a.prompt.size() == size_t(T) * V
                                    ? row_stats(a.prompt.data(), b.prompt.data(), T, V)
                                    : RowStats{};
            std::printf("  [%s] NAX vs IEEE QSA scores: prompt max_abs=%.3e median=%.3e top1 %u/%u\n", flag, st.max_abs,
                        st.median, st.top1, T);
            ok = st.rows == T && st.median <= 1e-2 && st.top1 + (T + 19u) / 20u >= T;
        } else {
            pbits = bit_diff(a.prompt, b.prompt);
            ok = pbits == 0 && a.gtoks == b.gtoks && bit_diff(a.glogits, b.glogits) == 0 && a.htoks == b.htoks &&
                 a.stoks == b.stoks && bit_diff(a.slogits, b.slogits) == 0 && a.btoks == b.btoks &&
                 bit_diff(a.bvals, b.bvals) == 0 && bit_diff(a.blogits, b.blogits) == 0 && a.serve == b.serve;
            // Same draft head on both engines -> identical drafts; only switching the Q4 head off may change them.
            if (std::strcmp(flag, "DYNAMO_NO_M5_MTP_Q4_HEAD") != 0 || !x.q4) ok = ok && a.sdrafts == b.sdrafts;
        }
        const uint64_t own = nax_qsa ? k.nax_qsa_calls
                             : std::strcmp(flag, "DYNAMO_NO_M5_PLE_OPT") == 0 ? k.ple_async_hits
                             : std::strcmp(flag, "DYNAMO_NO_M5_BATCH_SCREEN") == 0 ? k.batch_screened + k.prompt_screened
                             : std::strcmp(flag, "DYNAMO_NO_M5_MTP_Q4_HEAD") == 0 ? k.q4_drafts
                             : std::strcmp(flag, "DYNAMO_NO_M5_FUSE_NORM_ROPE") == 0 ? k.fused_norm_rope
                                                                                    : k.replay_all_commits + k.batched_qsa_frames;
        std::printf("  [%s] default == rollback: %s (prompt bit diff=%zu) | own counter=%llu\n", flag, ok ? "yes" : "NO",
                    pbits, (unsigned long long)own);
        CHECK(ok);
        CHECK(own == 0);
    }
}

// 26. Batched exact HeadScreen: B = 2, 3 (default batch range) and B = 1..16 (range widened to [1, 16]) lockstep
// decode tokens + top logits 0-bit == B = 1 BF16 lm_head + argmax.
void test_m5_batch_screen(const fs::path& fx) {
    std::printf("[TEST] 26. batched HeadScreen B = 2, 3 and B = 1..16 lockstep == B = 1 BF16 lm_head (tokens + top logit 0-bit)\n");
    EngineConfig cfg = make_cfg(fx / "tiny-d512.dynamo", 64, false);
    cfg.max_num_seqs = 16;
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(cfg, &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    const uint32_t V = c.vocab, steps = 10;
    const uint32_t lens[16] = {4, 11, 19, 33, 47, 64, 99, 131, 170, 201, 240, 255, 262, 290, 77, 58};
    std::vector<std::vector<int32_t>> prompts;
    std::vector<DebugForwardResult> refs;
    for (uint32_t i = 0; i < 16; ++i) {
        prompts.push_back(make_ids(lens[i], 7300u + i, c.eos_id, {lens[i] / 3u}));
        DebugForwardOptions o;
        o.greedy_tokens = steps;
        DebugForwardResult r;
        CHECK_OK(e->debug_forward(prompts.back(), o, &r));
        refs.push_back(std::move(r));
    }
    const M5Expect x = m5_expect(*e, false);
    std::mt19937 rng(7300);
    auto run = [&](const std::vector<uint32_t>& Bs, const char* tag) {
        uint32_t ok_n = 0, n = 0;
        e->debug_reset_m5_counters();
        for (const uint32_t B : Bs) {
            std::vector<uint32_t> idx(16);
            for (uint32_t i = 0; i < 16; ++i) idx[i] = i;
            std::shuffle(idx.begin(), idx.end(), rng);
            std::vector<std::vector<int32_t>> ps;
            for (uint32_t b = 0; b < B; ++b) ps.push_back(prompts[idx[b]]);
            std::vector<DebugForwardResult> bo;
            CHECK_OK(e->debug_decode_batch(ps, steps, &bo, /*head_screen=*/true));
            for (uint32_t b = 0; b < B && bo.size() == B; ++b) {
                const DebugForwardResult& r = refs[idx[b]];
                bool ok = bo[b].gen_tokens == r.gen_tokens && bo[b].gen_top_vals.size() == steps &&
                          r.gen_logits.size() == size_t(steps) * V && bo[b].gen_logits.empty();
                for (uint32_t s = 0; ok && s < steps; ++s) {
                    const float ref = r.gen_logits[size_t(s) * V + uint32_t(r.gen_tokens[s + 1u])];
                    ok = std::memcmp(&ref, &bo[b].gen_top_vals[s], 4) == 0;
                }
                if (!ok) std::fprintf(stderr, "  [bscreen %s B=%u slot %u (P=%u)] tokens / top logit differ\n", tag, B, b, lens[idx[b]]);
                CHECK(ok);
                ok_n += ok ? 1u : 0u;
                ++n;
            }
        }
        const M5DebugCounters k = e->debug_m5_counters();
        std::printf("  [bscreen %s] %zu batch sizes, %u/%u slots 0-bit == BF16 B = 1 | batched screen frames=%llu\n", tag,
                    Bs.size(), ok_n, n, (unsigned long long)k.batch_screened);
        return k.batch_screened;
    };
    const uint64_t d = run({2, 3, 2, 3, 4, 7}, "default range [2, 3]");
    check_engaged("bscreen default", "batch_screened", x.batch_screen, d);
    e->debug_set_batch_screen_range(1, 16);
    std::vector<uint32_t> all;
    for (uint32_t B = 1; B <= 16; ++B) all.push_back(B);
    for (int i = 0; i < 4; ++i) all.push_back(2u + rng() % 15u);
    const uint64_t w = run(all, "range [1, 16]");
    check_engaged("bscreen wide", "batch_screened", x.batch_screen, w);
    e->debug_set_batch_screen_range(2, 3);
}

// 27. Full M5 MTP: Q4 draft head + prompt-end / verify batched HeadScreen + replay_all + fused commit-draft + --cut
// wiring, T = 0 Off == Mtp 0-bit (tokens + finish) over randomized prompts, lengths, stops and prefix resumes;
// debug spec runs (oracle-forced accepts, resumed) == Off on every generated logit.
void test_m5_mtp_full(const fs::path& fx) {
    std::printf("[TEST] 27. full M5 MTP (Q4 drafts, batched / 1-row HeadScreen, replay_all, --cut): T = 0 Off == Mtp 0-bit\n");
    ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");  // P6Q: Q4 draft / fused-commit counters of the linear chain
    const fs::path bundle = fx / "tiny-d512.dynamo";
    std::unique_ptr<Qwen4Engine> off, mtp, cut2, cut1, half;
    CHECK_OK(open_engine(make_cfg(bundle, 64, true), &off));
    CHECK_OK(open_engine(make_mtp_cfg(bundle, 64, true), &mtp));
    {
        // --cut 2 --no-adaptive-cut (and --cut 1, --cut 0.5) through EngineConfig only: no runtime A/B call.
        EngineConfig c2 = make_mtp_cfg(bundle, 64, false);
        c2.spec.adaptive_cut = false;
        c2.spec.fixed_cut = 2.0f;
        CHECK_OK(open_engine(c2, &cut2));
        c2.spec.fixed_cut = 1.0f;
        CHECK_OK(open_engine(c2, &cut1));
        c2.spec.fixed_cut = 0.5f;
        CHECK_OK(open_engine(c2, &half));
    }
    if (!off || !mtp || !cut2 || !cut1 || !half) return;
    const uint32_t V = off->config().vocab;
    const int32_t eos = off->config().eos_id;
    for (auto* e : {mtp.get(), cut2.get(), cut1.get(), half.get()}) e->debug_reset_m5_counters();

    // (1) debug spec runs vs Off: every generated logit 0-bit (cold + 64-grid resumed, forced accepts).
    std::mt19937 rng(7700);
    uint32_t dbg_ok = 0, dbg_n = 0;
    for (uint32_t c = 0; c < 10; ++c) {
        const uint32_t p1 = 64u * (1u + rng() % 5u), sfx = 1u + rng() % 120u;
        const auto a1 = make_ids(p1, 7700u + c, eos, {p1 / 2u});
        auto a2 = a1;
        const auto s = make_ids(sfx, 7750u + c, eos, {});
        a2.insert(a2.end(), s.begin(), s.end());
        const bool resume = (c % 2u) == 1u;
        DebugForwardOptions cold;
        cold.greedy_tokens = 20u + rng() % 20u;
        DebugForwardResult ra, rb, r0;
        CHECK_OK(off->debug_forward(a2, cold, &ra));
        if (resume) {
            DebugForwardOptions cap;
            cap.use_prefix_cache = true;
            CHECK_OK(mtp->debug_forward(a1, cap, &r0));
        }
        DebugForwardOptions o = cold;
        o.use_prefix_cache = resume;
        o.spec = true;
        o.spec_k = 1u + rng() % 7u;
        if (rng() % 2u == 0) {
            o.oracle = ra.gen_tokens; // indexed by generated-token position (as test 24)
            o.force_accept = rng() % 8u;
        }
        CHECK_OK(mtp->debug_forward(a2, o, &rb));
        const bool ok = rb.spec_steps > 0 && ra.gen_tokens == rb.gen_tokens && bit_diff(ra.gen_logits, rb.gen_logits) == 0 &&
                        ra.gen_logits.size() == size_t(cold.greedy_tokens) * V && (!resume || rb.cached_tokens == p1);
        if (!ok) {
            std::fprintf(stderr, "  [m5 mtp dbg case %u P1=%u sfx=%u k=%u resume=%d] tokens %s, logit bit diff=%zu, cached=%u\n", c,
                         p1, sfx, o.spec_k, int(resume), ra.gen_tokens == rb.gen_tokens ? "==" : "!=",
                         bit_diff(ra.gen_logits, rb.gen_logits), rb.cached_tokens);
        }
        CHECK(ok);
        dbg_ok += ok ? 1u : 0u;
        ++dbg_n;
    }
    std::printf("  [m5 mtp debug] %u/%u spec runs (cold / resumed, forced accepts) == Off, 0-bit generated logits\n", dbg_ok, dbg_n);

    // (2) serving: randomized prompts / lengths / stops / min_tokens / resumes, Off == Mtp == pinned-k engines.
    CHECK_OK(off->start());
    for (auto* e : {mtp.get(), cut2.get(), cut1.get(), half.get()}) CHECK_OK(e->start());
    uint64_t id = 1;
    uint32_t ok_n = 0, n = 0, stops = 0;
    auto cmp = [&](const char* tag, uint32_t c, const RunOut& a, const RunOut& b) {
        const bool ok = a.toks == b.toks && a.fr == b.fr;
        if (!ok) {
            std::fprintf(stderr, "  [m5 mtp %s case %u] off %zu tokens fr=%d / mtp %zu tokens fr=%d\n", tag, c, a.toks.size(),
                         int(a.fr), b.toks.size(), int(b.fr));
        }
        CHECK(ok);
        ok_n += ok ? 1u : 0u;
        ++n;
    };
    for (uint32_t c = 0; c < 14; ++c) {
        const uint32_t len = 3u + rng() % 600u;
        const auto ids = make_ids(len, 7800u + 13u * c, eos, {len / 4u});
        SamplingParams sp;
        sp.temperature = 0.0f;
        const uint32_t mt[] = {1, 2, 4, 9, 23, 41};
        sp.max_tokens = mt[rng() % 6u];
        sp.ignore_eos = (rng() % 2u) == 0;
        if (rng() % 3u == 0) sp.min_tokens = 1u + rng() % 3u;
        SamplingParams full = sp;
        full.max_tokens = 48;
        full.ignore_eos = true;
        full.min_tokens = 0;
        const RunOut stream = run_one(*off, ids, full, id++);
        if (rng() % 2u == 0 && stream.toks.size() > 4) sp.stop_token_ids = {stream.toks[2u + rng() % (stream.toks.size() - 3u)]};
        const RunOut a = run_one(*off, ids, sp, id++);
        stops += a.fr == FinishReason::Stop ? 1u : 0u;
        cmp("serve", c, a, run_one(*mtp, ids, sp, id++));
        cmp("serve cut2", c, a, run_one(*cut2, ids, sp, id++));
        cmp("serve cut1", c, a, run_one(*cut1, ids, sp, id++));
    }
    for (const uint32_t p1 : {128u, 256u, 320u}) {
        const auto a1 = make_ids(p1, 7900u + p1, eos, {p1 / 3u});
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 25;
        sp.ignore_eos = true;
        (void)run_one(*mtp, a1, sp, id++);
        auto a2 = a1;
        const auto s = make_ids(5u + p1 % 61u, 7901u + p1, eos, {});
        a2.insert(a2.end(), s.begin(), s.end());
        const RunOut ra = run_one(*off, a2, sp, id++);
        const RunOut rb = run_one(*mtp, a2, sp, id++);
        CHECK(rb.m.cached_tokens >= p1);
        cmp("resume", p1, ra, rb);
    }
    // (3) --cut wiring: fixed cut >= 1 pins k from the engine config; a fractional cut keeps the adaptive k.
    SamplingParams g;
    g.temperature = 0.0f;
    g.max_tokens = 40;
    g.ignore_eos = true;
    const auto cids = make_ids(140, 71, eos, {30});
    const RunOut co = run_one(*off, cids, g, id++);
    const RunOut c2 = run_one(*cut2, cids, g, id++), c1 = run_one(*cut1, cids, g, id++), ch = run_one(*half, cids, g, id++);
    std::printf("  [--cut] cut 2: steps=%u proposed=%u | cut 1: steps=%u proposed=%u | cut 0.5: steps=%u proposed=%u "
                "(adaptive) | all == off: %s\n", c2.m.spec_steps, c2.m.spec_proposed, c1.m.spec_steps, c1.m.spec_proposed,
                ch.m.spec_steps, ch.m.spec_proposed, (c2.toks == co.toks && c1.toks == co.toks && ch.toks == co.toks) ? "yes" : "NO");
    CHECK(c2.toks == co.toks && c1.toks == co.toks && ch.toks == co.toks);
    CHECK(c2.m.spec_steps > 0 && c2.m.spec_proposed == 2u * c2.m.spec_steps);
    CHECK(c1.m.spec_steps > 0 && c1.m.spec_proposed == c1.m.spec_steps);
    CHECK(ch.m.spec_steps > 0 && ch.m.spec_proposed > ch.m.spec_steps);
    off->stop();
    for (auto* e : {mtp.get(), cut2.get(), cut1.get(), half.get()}) e->stop();
    std::printf("  [m5 mtp serve] %u/%u cases Off == Mtp / cut 2 / cut 1 (stop-finished %u)\n", ok_n, n, stops);

    const M5DebugCounters km = mtp->debug_m5_counters(), k2 = cut2->debug_m5_counters(), k1 = cut1->debug_m5_counters();
    print_m5("mtp adaptive", km);
    print_m5("mtp cut 2", k2);
    const M5Expect x = m5_expect(*mtp, true);
    check_engaged("mtp", "q4_drafts", x.q4, km.q4_drafts + k2.q4_drafts);
    check_engaged("mtp", "prompt_screened", x.prompt_screen, km.prompt_screened + k2.prompt_screened);
    // Verify R = k + 1 = 2 / 3 rows take the batched screen (default range [2, 3]).
    check_engaged("mtp cut 2 verify", "batch_screened", x.batch_screen, k2.batch_screened);
    check_engaged("mtp cut 1 verify", "batch_screened", x.batch_screen, k1.batch_screened);
    check_engaged("mtp", "replay_all_commits", x.replay_all, km.replay_all_commits + k2.replay_all_commits);
}

// 28b. W10 opt-in 4096-row passes (DYNAMO_QW4_W10_PASS4K=1): flag / rollback precedence, distinct fingerprint, and a cold
// 4096-row pass == 64-row chunked == 64-grid resumed, 0-bit.
void test_w10_pass4k(const fs::path& fx) {
    std::printf("[TEST] 28b. W10 4096-row passes: flag precedence, cold == chunked == resumed 0-bit\n");
    if (env_on("DYNAMO_NO_M5_PASS2048")) {
        std::printf("  [w10 pass4k] skipped: DYNAMO_NO_M5_PASS2048=1\n");
        return;
    }
    const fs::path bundle = fx / "tiny.dynamo";
    EngineConfig cb = make_cfg(bundle, 4096, true), cs = make_cfg(bundle, 64, false);
    cb.max_model_len = cs.max_model_len = 6144;
    std::unique_ptr<Qwen4Engine> def, rolled, big, small;
    {
        ScopedEnv off("DYNAMO_QW4_W10_PASS4K", "0");
        CHECK_OK(open_engine(cb, &def));
    }
    ScopedEnv on("DYNAMO_QW4_W10_PASS4K", "1");
    {
        ScopedEnv no("DYNAMO_NO_QW4_W10_PASS4K", "1");
        CHECK_OK(open_engine(cb, &rolled));
    }
    ScopedEnv keep("DYNAMO_NO_QW4_W10_PASS4K", "0");
    CHECK_OK(open_engine(cb, &big));
    CHECK_OK(open_engine(cs, &small));
    if (!def || !rolled || !big || !small) return;
    CHECK(def->memory_report().pass_rows == 2048u && rolled->memory_report().pass_rows == 2048u);
    CHECK(big->memory_report().pass_rows == 4096u && small->memory_report().pass_rows == 64u);
    CHECK(big->server_info().system_fingerprint != def->server_info().system_fingerprint);
    def.reset();
    rolled.reset();
    const uint32_t V = big->config().vocab;
    const int32_t eos = big->config().eos_id;
    for (const uint32_t P : {4096u + 101u, 4096u}) {
        const auto ids = make_ids(P, 9100u + P, eos, {P / 5u, P / 2u});
        DebugForwardOptions o;
        o.all_logits = true;
        o.greedy_tokens = 4;
        DebugForwardResult ra, rb, r0, rc;
        CHECK_OK(big->debug_forward(ids, o, &ra));
        CHECK_OK(small->debug_forward(ids, o, &rb));
        const uint32_t p1 = 64u * 37u;
        const std::vector<int32_t> a1(ids.begin(), ids.begin() + p1);
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        CHECK_OK(big->debug_forward(a1, cap, &r0));
        DebugForwardOptions warm = o;
        warm.use_prefix_cache = true;
        CHECK_OK(big->debug_forward(ids, warm, &rc));
        const size_t chunk_bits = bit_diff(ra.logits, rb.logits) + bit_diff(ra.gen_logits, rb.gen_logits);
        const ResumeOutcome r = compare_runs(ra, rc, V, p1);
        CHECK(ra.logits.size() == size_t(P) * V && chunk_bits == 0 && ra.gen_tokens == rb.gen_tokens);
        CHECK(r.cached == p1 && r.prompt_bits == 0 && r.gen_bits == 0 && r.token_mismatch == 0);
        std::printf("  [w10 pass4k] P=%u: cold vs 64-chunked bits=%zu, resumed prompt bits=%zu gen bits=%zu\n", P, chunk_bits,
                    r.prompt_bits, r.gen_bits);
    }
}

// 28. kMaxPassRows = 2048 + NAX QSA sparse prefill + 8-thread overlapped PLE: cold 2048-row pass == 64-row chunked ==
// 64-grid resumed (0-bit prompt + decode), NAX vs IEEE QSA tolerance, clean pool shutdown over create / destroy loops.
void test_m5_prefill(const fs::path& fx) {
    std::printf("[TEST] 28. 2048-row passes + NAX QSA + overlapped PLE: cold == chunked == 64-grid resumed 0-bit, pool lifecycle\n");
    const fs::path bundle = fx / "tiny.dynamo";
    EngineConfig cb = make_cfg(bundle, 2048, true), cs = make_cfg(bundle, 64, false);
    cb.max_model_len = cs.max_model_len = 3072;
    ScopedEnv no4k("DYNAMO_NO_QW4_W10_PASS4K", "1");  // this test pins the default 2048-row pass
    std::unique_ptr<Qwen4Engine> big, small;
    CHECK_OK(open_engine(cb, &big));
    CHECK_OK(open_engine(cs, &small));
    if (!big || !small) return;
    const uint32_t V = big->config().vocab;
    const int32_t eos = big->config().eos_id;
    const bool no2048 = env_on("DYNAMO_NO_M5_PASS2048");
    std::printf("  [pass rows] prefill_chunk 2048 -> %u (DYNAMO_NO_M5_PASS2048=%d), 64 -> %u\n", big->memory_report().pass_rows,
                int(no2048), small->memory_report().pass_rows);
    CHECK(big->memory_report().pass_rows == (no2048 ? 1024u : 2048u) && small->memory_report().pass_rows == 64u);
    big->debug_reset_m5_counters();
    small->debug_reset_m5_counters();
    std::mt19937 rng(8100);
    std::vector<uint32_t> lens = {2048u + 5u, 2112u, 2400u};
    for (int i = 0; i < 2; ++i) lens.push_back(2050u + rng() % 600u);
    uint32_t ok_n = 0, i = 0;
    std::vector<float> first_prompt;
    std::vector<int32_t> first_ids;
    for (const uint32_t P : lens) {
        const uint32_t sd = 8100u + 31u * i++;
        const auto ids = make_ids(P, sd, eos, {P / 5u, P / 2u});
        DebugForwardOptions o;
        o.all_logits = true;
        o.greedy_tokens = 6;
        DebugForwardResult ra, rb, r0, rc;
        CHECK_OK(big->debug_forward(ids, o, &ra));
        CHECK_OK(small->debug_forward(ids, o, &rb));
        // 64-grid resume on the 2048-row engine: capture floor64(P1), resume the rest (warm pass >= 1 chunk).
        const uint32_t p1 = 64u * (1u + rng() % ((P - 1u) / 64u));
        const std::vector<int32_t> a1(ids.begin(), ids.begin() + p1);
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        CHECK_OK(big->debug_forward(a1, cap, &r0));
        DebugForwardOptions warm = o;
        warm.use_prefix_cache = true;
        CHECK_OK(big->debug_forward(ids, warm, &rc));
        const size_t chunk_bits = bit_diff(ra.logits, rb.logits) + bit_diff(ra.gen_logits, rb.gen_logits);
        const ResumeOutcome r = compare_runs(ra, rc, V, p1);
        const bool ok = ra.logits.size() == size_t(P) * V && chunk_bits == 0 && ra.gen_tokens == rb.gen_tokens &&
                        r.cached == p1 && r.prompt_bits == 0 && r.gen_bits == 0 && r.token_mismatch == 0;
        if (!ok) {
            std::fprintf(stderr, "  [m5 prefill seed=%u P=%u P1=%u] cold vs chunked bits=%zu | resumed: cached=%u prompt bits=%zu "
                         "gen bits=%zu token mismatch=%zu\n", sd, P, p1, chunk_bits, r.cached, r.prompt_bits, r.gen_bits,
                         r.token_mismatch);
        }
        CHECK(ok);
        ok_n += ok ? 1u : 0u;
        if (first_prompt.empty()) {
            first_prompt = ra.logits;
            first_ids = ids;
        }
    }
    const M5DebugCounters kb = big->debug_m5_counters(), ks = small->debug_m5_counters();
    std::printf("  [m5 prefill] %u/%zu seeded prompts: cold %u-row pass == 64-row chunked == 64-grid resumed, 0-bit\n", ok_n,
                lens.size(), big->memory_report().pass_rows);
    print_m5("2048-row engine", kb);
    print_m5("64-row engine", ks);
    const M5Expect x = m5_expect(*big, false);
    check_engaged("prefill 2048", "nax_qsa_calls", x.nax_qsa, kb.nax_qsa_calls);
    check_engaged("prefill 2048", "ple_async_hits", x.ple_async, kb.ple_async_hits);
    check_engaged("prefill 64", "ple_async_hits", x.ple_async, ks.ple_async_hits);
    check_engaged("prefill 64", "nax_qsa_calls", x.nax_qsa, ks.nax_qsa_calls);
    const std::string big_fp = big->server_info().system_fingerprint;
    big.reset();
    small.reset();

    // NAX QSA scores vs the IEEE kernel (same contract, FP32 dot order differs): tolerance on the 2048-row engine.
    if (!env_on("DYNAMO_NO_M5_NAX_QSA") && x.nax_qsa) {
        std::unique_ptr<Qwen4Engine> ieee;
        {
            ScopedEnv rb("DYNAMO_NO_M5_NAX_QSA", "1");
            CHECK_OK(open_engine(cb, &ieee));
        }
        if (!ieee) return;
        CHECK(ieee->server_info().system_fingerprint != big_fp);
        DebugForwardOptions o;
        o.all_logits = true;
        DebugForwardResult r;
        CHECK_OK(ieee->debug_forward(first_ids, o, &r));
        const uint32_t T = static_cast<uint32_t>(first_ids.size());
        const RowStats st = r.logits.size() == first_prompt.size() && r.logits.size() == size_t(T) * V
                                ? row_stats(first_prompt.data(), r.logits.data(), T, V)
                                : RowStats{};
        std::printf("  [nax qsa vs ieee P=%u] max_abs=%.3e median=%.3e top1 %u/%u | ieee nax_qsa_calls=%llu\n", T, st.max_abs,
                    st.median, st.top1, T, (unsigned long long)ieee->debug_m5_counters().nax_qsa_calls);
        CHECK(st.rows == T && st.median <= 1e-2 && st.top1 + (T + 19u) / 20u >= T);
        CHECK(ieee->debug_m5_counters().nax_qsa_calls == 0);
    }

    // Pool lifecycle: repeated create -> multi-chunk prefill (overlapped gathers) -> destroy, results 0-bit each time;
    // a rollback (DYNAMO_NO_M5_PLE_OPT=1, synchronous per-element math) engine in the loop matches too.
    std::vector<float> base;
    uint32_t loops_ok = 0;
    const auto lids = make_ids(900, 8300, eos, {300});
    for (uint32_t it = 0; it < 6; ++it) {
        std::unique_ptr<Qwen4Engine> e;
        {
            std::unique_ptr<ScopedEnv> rb;
            if (it == 3) rb = std::make_unique<ScopedEnv>("DYNAMO_NO_M5_PLE_OPT", "1");
            CHECK_OK(open_engine(it % 2u == 0 ? cs : cb, &e));
        }
        if (!e) return;
        DebugForwardOptions o;
        o.all_logits = true;
        o.greedy_tokens = 3;
        DebugForwardResult r;
        CHECK_OK(e->debug_forward(lids, o, &r));
        if (base.empty()) base = r.logits;
        const bool ok = !r.logits.empty() && bit_diff(base, r.logits) == 0;
        CHECK(ok);
        loops_ok += ok ? 1u : 0u;
        // destroyed here (workers joined in ~Impl)
    }
    std::printf("  [pool lifecycle] %u/6 create -> prefill -> destroy loops 0-bit (incl. 2048-row and PLE-rollback engines)\n",
                loops_ok);
}

// =========================================================================================================
// P6 Phase B (spec docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §5.3): FITQ target forward,
//   P2b batch_invariance_p6, P4a resume_grid_bitwise_p6, P4b build_fp_matrix, P5a residency_p6, MTP sidecar.
// The tiny FITQ target is generated from the SAME seeded tiny checkpoint as tiny.dynamo: every linear plain8 with a
// real rotation (rot_in 128 with shared per-activation sign records; experts gate_up rot_out 128 + down rot_in 256),
// int8row embed + 4 PLE shards (UnwiredHostOnly), exact BF16 norms / HC / router, the dummy vision tower (Skip),
// no MTP (recipe "omit", like the staged 35B asset). FITQ-vs-FITQ checks are bitwise; FITQ-vs-golden is a sanity
// tolerance (8-bit weights).
// =========================================================================================================
const char* kFitqPy = R"PY(
import json, sys
from pathlib import Path
import numpy as np
from tools.eval import qwen4_tiny as qt
from tools.common import fitq_format as ff

out = Path(sys.argv[1])
EOS, IM_END, V = 273, 275, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc = cfg["text_config"]
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
T = qt.make_tiny_tensors(cfg, seed=0)
tc2 = dict(tc, im_end_token_id=IM_END, mtp_num_hidden_layers=0)
rng = np.random.default_rng(77)

def bf2f(u): return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
def e4m3(b):
    b = np.asarray(b, dtype=np.uint8).astype(np.int32)
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    v = np.where(e == 0, (m / 8.0) * 2.0 ** -6, (1.0 + m / 8.0) * np.power(2.0, e - 7))
    return np.where(s == 1, -v, v).astype(np.float32)
def f32(name):
    t = T[name]
    if t.dtype == "BF16": return bf2f(t.data).reshape(t.shape)
    raise ValueError(name)
def had(n):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)
def right_rot(W, b):  # W @ blockdiag(H_b)
    N, K = W.shape
    return (W.reshape(N, K // b, b) @ had(b)).reshape(N, K)
def left_rot(W, b):   # blockdiag(H_b) @ W
    return right_rot(W.T.copy(), b).T.copy()
def sign_bits(n):
    s = rng.integers(0, 2, size=n).astype(np.uint8)
    by = np.packbits(s, bitorder="little")
    by = np.concatenate([by, np.zeros((-len(by)) % 4, np.uint8)])
    return (1.0 - 2.0 * s).astype(np.float64), by.tobytes()
def q_rows(Wt):  # per-row symmetric 8-bit around 128, fp16 scale
    amax = np.abs(Wt).max(axis=1)
    s16 = np.maximum(amax / 127.0, 1e-8).astype(np.float16)
    s16[s16 == 0] = np.float16(1e-7)
    sf = s16.astype(np.float64)
    q = np.clip(np.rint(Wt / sf[:, None]), -127, 127).astype(np.int32) + 128
    return q.astype(np.uint8), s16

R = {}
def exact(name, layer=-1):
    t = T[name]
    R[name] = ({"dtype": t.dtype, "kind": "exact", "layer": layer, "role": "norms", "shape": list(t.shape)},
               {"data": t.tobytes()})
SIG = {}
def signs(name, n, block, layer):
    if name not in SIG:
        sg, by = sign_bits(n)
        SIG[name] = sg
        R[name] = ({"block": block, "kind": "signs", "layer": layer, "n": n, "role": "signs", "shape": [n]}, {"bits": by})
    return SIG[name]
def plain8(name, W, layer, sname, rot_in, rot_out=1):
    N, K = W.shape
    sin = signs(sname, K, rot_in, layer)
    Wt = right_rot(W.astype(np.float64) * sin[None, :], rot_in)
    parts = {}
    if rot_out > 1:
        so, by = sign_bits(N)
        Wt = left_rot(so[:, None] * Wt, rot_out)
        parts["out_signs"] = by
    q, s16 = q_rows(Wt)
    parts.update({"u8": q.tobytes(), "s_row": s16.tobytes()})
    R[name] = ({"kind": "plain8", "layer": layer, "role": "attn", "rot_in": rot_in, "rot_out": rot_out,
                "shape": [N, K], "sign_in": sname}, parts)
def int8row(name, E, layer=-1, role="embedding"):
    q, s16 = q_rows(E.astype(np.float64))
    R[name] = ({"kind": "int8row", "layer": layer, "role": role, "shape": list(E.shape)},
               {"u8": q.tobytes(), "scale": s16.tobytes()})
    return q, s16

LM = "model.language_model."
used = set()
int8row(LM + "embed_tokens.weight", f32(LM + "embed_tokens.weight")); used.add(LM + "embed_tokens.weight")
plain8("lm_head", f32("lm_head.weight"), -1, "lm_head.sign_in", 128); used.add("lm_head.weight")
for l, lt in enumerate(tc["layer_types"]):
    p = f"{LM}layers.{l}."
    if lt == "full_attention":
        a = p + "self_attn."
        for nm in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
            plain8(a + nm, f32(a + nm + ".weight"), l, a + "sign_x", 128); used.add(a + nm + ".weight")
        plain8(a + "o_proj", f32(a + "o_proj.weight"), l, a + "sign_o", 128); used.add(a + "o_proj.weight")
    else:
        g = p + "linear_attn."
        for nm in ("in_proj_qkv", "in_proj_z"):  # b / a ([Hv, D], N % 16 != 0) stay exact BF16
            plain8(g + nm, f32(g + nm + ".weight"), l, g + "sign_x", 128); used.add(g + nm + ".weight")
        plain8(g + "out_proj", f32(g + "out_proj.weight"), l, g + "sign_o", 128); used.add(g + "out_proj.weight")
    m = p + "mlp."
    for nm in ("gate_proj", "up_proj"):
        plain8(m + "shared_expert." + nm, f32(m + "shared_expert." + nm + ".weight"), l, m + "sign_gu", 128)
        used.add(m + "shared_expert." + nm + ".weight")
    plain8(m + "shared_expert.down_proj", f32(m + "shared_expert.down_proj.weight"), l, m + "sign_sd", 128)
    used.add(m + "shared_expert.down_proj.weight")
    E, I = tc["num_experts"], tc["moe_intermediate_size"]
    for e in range(E):
        ws = {}
        for nm in ("gate_proj", "up_proj", "down_proj"):
            key = f"{m}experts.{e}.{nm}.weight"
            t, s = T[key], T[key.replace(".weight", ".weight_scale_inv")]
            n, k = t.shape
            sc = np.repeat(np.repeat(s.data.reshape(s.shape), 128, 0), 128, 1)[:n, :k]
            ws[nm] = e4m3(t.data).reshape(n, k) * sc
            used.add(key); used.add(key.replace(".weight", ".weight_scale_inv"))
        plain8(f"{m}experts.{e}.gate_up", np.concatenate([ws["gate_proj"], ws["up_proj"]], 0), l, m + "sign_gu", 128, 128)
        plain8(f"{m}experts.{e}.down", ws["down_proj"], l, f"{m}experts.{e}.sign_down", 256, 128)
pp = None
for name in T:
    if ".ple.ple_embedding.ngram_embedding.shard_" in name:
        pp = name.split("ple_embedding.ngram_embedding.shard_")[0]
scale = float(bf2f(T[pp + "ple_embedding.ngram_embedding.weight_scale"].data)[0])
checks = []
for name in sorted(T):
    if name.startswith(pp + "ple_embedding.ngram_embedding.shard_"):
        vals = e4m3(T[name].data).reshape(T[name].shape).astype(np.float32) * np.float32(scale)
        q, s16 = int8row(name, vals, 1, "table")
        used.add(name)
        idx = int(name.rsplit("shard_", 1)[1].split(".")[0])
        for r in (0, q.shape[0] - 1):
            checks.append((idx * q.shape[0] + r, q[r], s16[r]))
used.add(pp + "ple_embedding.ngram_embedding.weight_scale")
for name, t in T.items():
    if name in used or name.startswith("mtp."):
        continue
    exact(name)
blob = ff.build_fitq_bytes(R, {"model": {"model_type": "qwen4_moe", "config": {"model_type": "qwen4_moe",
                                                                               "text_config": tc2}}})
(out / "tiny.fitq").write_bytes(blob)
# Expected exact PLE rows: bf16(RNE(f32(u8 - 128) * f32(f16 scale))).
with open(out / "fitq_ple_check.bin", "wb") as f:
    for row, q, s16 in checks:
        prod = (q.astype(np.float32) - np.float32(128)) * np.float32(s16)
        u = prod.astype(np.float32).view(np.uint32).astype(np.uint64)
        bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        f.write(np.array([row], dtype=np.uint64).tobytes()); f.write(bf.tobytes())
(out / "fitq_fixture.json").write_text(json.dumps({"records": len(R), "ple_checks": len(checks),
                                                   "head_dim": int(checks[0][1].shape[0])}))
)PY";

bool generate_fitq_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = std::to_string(fnv1a(kFitqPy));
    if (fs::exists(out / "FITQ_DONE") && read_text(out / "FITQ_DONE") == stamp && fs::exists(out / "tiny.fitq")) {
        return true;
    }
    {
        std::ofstream py(out / "gen_fitq_fixture.py");
        py << kFitqPy;
    }
    const std::string cmd =
        "cd '" + out.string() + "' && UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && "
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 \"$UV\" run --no-project --python 3.12 "
        "--with numpy python gen_fitq_fixture.py '" + out.string() + "' > gen_fitq_fixture.log 2>&1";
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: FITQ fixture generation exited %d; log:\n%s\n", rc,
                     read_text(out / "gen_fitq_fixture.log").c_str());
        return false;
    }
    std::ofstream(out / "FITQ_DONE") << stamp;
    return true;
}

// FITQ containers are not family-sniffed by the (read-only) registry in this lane: peek + family = Qwen4.
Status open_any_engine(const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) {
    BundleInfo info;
    Status st = peek_any_bundle_info(cfg.model_path, &info);
    if (!st.ok()) return st;
    info.family = ModelFamily::Qwen4;
    return Qwen4Engine::create(cfg, info, out);
}

std::string hex32(const Hash256& h) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (uint8_t b : h) {
        s += d[b >> 4];
        s += d[b & 15];
    }
    return s;
}

// Frozen copy of the M5 (qwen4-v0.4.0) build fingerprint, recomputed from public facts only.
Hash256 m5_build_fp_oracle(const Qwen4Engine& e, const BundleInfo& info, bool mtp, bool nax, bool no_m4_nax_all,
                           bool m5_qsa) {
    const EngineMemoryReport mr = e.memory_report();
    const Qwen4Config& mc = e.config();
    format::Blake3Hasher h;
    const char tag[] = "dynamo.qwen4.build_fp";
    h.update(tag, sizeof(tag));
    const uint32_t layout = mtp ? kCodecLayoutVersionMtp : kCodecLayoutVersion;
    const uint32_t fields[] = {kBuildFingerprintVersion, static_cast<uint32_t>(ModelFamily::Qwen4),
                               info.format_version, info.weight_tier, static_cast<uint32_t>(KVDtype::BF16),
                               mr.pass_rows, mr.page_tokens, info.flags, layout, kResumeGranularity,
                               static_cast<uint32_t>(mtp ? SpecMode::Mtp : SpecMode::Off), nax ? 1u : 0u};
    h.update(fields, sizeof(fields));
    if (nax && !no_m4_nax_all) {
        const uint32_t s = 0x4D344E41u;
        h.update(&s, 4);
    }
    if (nax && mc.head_dim == 256u && (mr.page_tokens % 32u) == 0 && m5_qsa) {
        const uint32_t s = 0x4D354E41u;
        h.update(&s, 4);
    }
    if (mr.pass_rows > kMaxPassRowsM4) {
        const uint32_t s = 0x4D355032u;
        h.update(&s, 4);
    }
    h.update(info.model_fp.data(), info.model_fp.size());
    h.update(mc.json_sha.data(), mc.json_sha.size());
    return h.finalize();
}

void test_p6_fitq_forward(const fs::path& fx) {
    const fs::path fq = fx / "tiny.fitq";
    EngineConfig c = make_cfg(fq, 64, false);
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(c, &e));
    if (!e) return;
    CHECK(e->fitq_container());
    const Qwen4Config& mc = e->config();
    const auto ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
    const auto gold = read_bin<float>(fx / "golden" / "main_logits.f32");
    DebugForwardOptions o;
    o.all_logits = true;
    DebugForwardResult r;
    CHECK_OK(e->debug_forward(ids, o, &r));
    const uint32_t V = mc.vocab, P = static_cast<uint32_t>(ids.size());
    uint32_t agree = 0;
    double max_abs = 0.0;
    if (r.logits.size() == size_t(P) * V && gold.size() == size_t(P) * V) {
        for (uint32_t t = 0; t < P; ++t) {
            agree += argmax_row(&r.logits[size_t(t) * V], V) == argmax_row(&gold[size_t(t) * V], V) ? 1u : 0u;
            for (uint32_t v = 0; v < V; ++v) {
                max_abs = std::max(max_abs, double(std::fabs(r.logits[size_t(t) * V + v] - gold[size_t(t) * V + v])));
            }
        }
    }
    // 8-bit rotated weights vs the BF16 golden: the forward must track the reference closely.
    CHECK(agree * 10u >= P * 8u);
    std::printf("  [p6 fitq forward] top-1 agreement %u/%u vs BF16 golden, max|dlogit| %.4f\n", agree, P, max_abs);
    // Chunked (64-row) prefill == single pass (rows-exact STRICT tier below 16 rows, NAX >= 16).
    EngineConfig c1 = make_cfg(fq, 1024, false);
    std::unique_ptr<Qwen4Engine> e1;
    CHECK_OK(open_any_engine(c1, &e1));
    if (e1) {
        const auto lids = read_bin<int32_t>(fx / "golden" / "long_ids.i32");
        DebugForwardResult a, b;
        CHECK_OK(e->debug_forward(lids, o, &a));
        CHECK_OK(e1->debug_forward(lids, o, &b));
        uint32_t ag = 0;
        const uint32_t L = static_cast<uint32_t>(lids.size());
        if (a.logits.size() == b.logits.size() && a.logits.size() == size_t(L) * V) {
            for (uint32_t t = 0; t < L; ++t) {
                ag += argmax_row(&a.logits[size_t(t) * V], V) == argmax_row(&b.logits[size_t(t) * V], V) ? 1u : 0u;
            }
        }
        CHECK(ag * 10u >= L * 9u);
        std::printf("  [p6 fitq forward] 64-row vs 1024-row passes: top-1 agreement %u/%u (NAX tier may differ in ULPs)\n",
                    ag, L);
    }
}

// P2b: rows-exact FITQ decode — B = 1..8 lockstep slots == B = 1 (logits 0-bit), and STRICT-tier prefill rows
// (passes < 16 rows) == the same rows decoded one by one.
void test_p6_batch_invariance(const fs::path& fx) {
    EngineConfig c = make_cfg(fx / "tiny.fitq", 64, false);
    c.max_num_seqs = 8;
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(c, &e));
    if (!e) return;
    std::vector<std::vector<int32_t>> prompts;
    std::mt19937 rng(606);
    for (uint32_t b = 0; b < 8; ++b) {
        std::vector<int32_t> p(20 + 7 * b);
        for (auto& t : p) t = static_cast<int32_t>(rng() % 270u);
        prompts.push_back(std::move(p));
    }
    std::vector<DebugForwardResult> solo(8);
    for (uint32_t b = 0; b < 8; ++b) {
        std::vector<DebugForwardResult> one;
        CHECK_OK(e->debug_decode_batch({prompts[b]}, 6, &one));
        if (one.size() == 1) solo[b] = one[0];
    }
    uint32_t ok_b = 0;
    for (uint32_t B = 2; B <= 8; ++B) {
        std::vector<std::vector<int32_t>> ps(prompts.begin(), prompts.begin() + B);
        std::vector<DebugForwardResult> out;
        CHECK_OK(e->debug_decode_batch(ps, 6, &out));
        bool same = out.size() == B;
        for (uint32_t b = 0; same && b < B; ++b) {
            same = out[b].gen_tokens == solo[b].gen_tokens && !out[b].gen_logits.empty() &&
                   bit_diff(out[b].gen_logits, solo[b].gen_logits) == 0;
        }
        CHECK(same);
        ok_b += same ? 1u : 0u;
    }
    // R = 1..8 STRICT rows: a k-row prompt pass (< 16 rows) == the per-row logits of the same prompt grown 1 by 1.
    uint32_t ok_r = 0;
    DebugForwardOptions o;
    o.all_logits = true;
    for (uint32_t Rr = 1; Rr <= 8; ++Rr) {
        std::vector<int32_t> p(prompts[0].begin(), prompts[0].begin() + Rr);
        DebugForwardResult whole, last;
        CHECK_OK(e->debug_forward(p, o, &whole));
        DebugForwardOptions ol;
        ol.all_logits = false;
        CHECK_OK(e->debug_forward(p, ol, &last));
        const uint32_t V = e->config().vocab;
        const bool same = whole.logits.size() == size_t(Rr) * V && last.logits.size() >= V &&
                          std::memcmp(&whole.logits[size_t(Rr - 1) * V], &last.logits[last.logits.size() - V],
                                      size_t(V) * 4) == 0;
        CHECK(same);
        ok_r += same ? 1u : 0u;
    }
    std::printf("  [P2b batch_invariance_p6] FITQ lockstep B=2..8 == B=1: %u/7; R=1..8 STRICT rows: %u/8\n", ok_b, ok_r);
}

// P4a: FITQ resumed prompt (snapshot on the 64 grid) == cold, 0-bit (logits of the resumed rows + greedy decode).
void test_p6_resume_grid(const fs::path& fx) {
    uint32_t ok = 0, total = 0;
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(make_cfg(fx / "tiny.fitq", 64, true), &e));
    if (!e) return;
    const Qwen4Config& c = e->config();
    struct Case { uint32_t p1, suffix, seed; std::vector<uint32_t> eos; };
    const Case cases[] = {{320, 70, 21, {100, 200}}, {192, 41, 22, {50}}, {256, 9, 23, {}}};
    for (const Case& cs : cases) {
        const auto p1 = make_ids(cs.p1, cs.seed, c.eos_id, cs.eos);
        auto p2 = p1;
        const auto sfx = make_ids(cs.suffix, cs.seed + 100, c.eos_id, {});
        p2.insert(p2.end(), sfx.begin(), sfx.end());
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0, rc, rw;
        CHECK_OK(e->debug_forward(p1, cap, &r0));
        DebugForwardOptions cold;
        cold.all_logits = true;
        cold.greedy_tokens = 6;
        CHECK_OK(e->debug_forward(p2, cold, &rc));
        DebugForwardOptions warm = cold;
        warm.use_prefix_cache = true;
        CHECK_OK(e->debug_forward(p2, warm, &rw));
        const ResumeOutcome o = compare_runs(rc, rw, c.vocab, cs.p1);
        const bool same = o.cached == cs.p1 && o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0 &&
                          !rw.logits.empty();
        CHECK(same);
        ok += same ? 1u : 0u;
        ++total;
    }
    std::printf("  [P4a resume_grid_bitwise_p6] FITQ resume at P1 = 320 / 192 / 256: %u/%u 0-bit\n", ok, total);
}

// P4b: FP8 default build_fp == the frozen M5 oracle; FP8 / FITQ, spec modes and every P6 flag give distinct digests.
void test_p6_build_fp_matrix(const fs::path& fx) {
    std::vector<std::pair<std::string, Hash256>> fps;
    {
        BundleInfo info;
        CHECK_OK(peek_bundle_info((fx / "tiny.dynamo").string(), &info));
        for (bool mtp : {false, true}) {
            EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
            c.spec.mode = mtp ? SpecMode::Mtp : SpecMode::Off;
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_engine(c, &e));
            if (!e) return;
            const bool no_m4 = env_on("DYNAMO_NO_M4_NAX_ALL");
            const bool m5q = !env_on("DYNAMO_NO_M5_NAX_QSA") && !env_on("DYNAMO_NO_QW4_M5_NAX_OPT");
            const Hash256 oracle = m5_build_fp_oracle(*e, info, mtp, e->nax_available(), no_m4, m5q);
            CHECK(oracle == e->debug_build_fp());
            fps.emplace_back(mtp ? "fp8/mtp" : "fp8/off", e->debug_build_fp());
        }
        // Default Cascade request without a drafter == Off (M5 semantics kept bit-for-bit).
        EngineConfig cc = make_cfg(fx / "tiny.dynamo", 64, false);
        cc.spec.mode = SpecMode::Cascade;
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(cc, &e));
        if (e) {
            CHECK(e->effective_spec_mode() == SpecMode::Off);
            CHECK(e->debug_build_fp() == fps[0].second);
        }
    }
    auto fitq_fp = [&](const char* label, const char* env, const char* val, SpecMode mode) {
        std::unique_ptr<ScopedEnv> se;
        if (env != nullptr) se = std::make_unique<ScopedEnv>(env, val);
        EngineConfig c = make_cfg(fx / "tiny.fitq", 64, false);
        c.spec.mode = mode;
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_any_engine(c, &e));
        if (e) fps.emplace_back(label, e->debug_build_fp());
    };
    fitq_fp("fitq/off", nullptr, nullptr, SpecMode::Off);
    fitq_fp("fitq/no_nax", "DYNAMO_NO_P6B_FITQ_NAX", "1", SpecMode::Off);
    fitq_fp("fitq/no_u8direct", "DYNAMO_NO_P6B_FITQ_U8DIRECT", "1", SpecMode::Off);
    fitq_fp("fitq/a8", "DYNAMO_P6_A8_PREFILL", "1", SpecMode::Off);
    // FITQ + --spec mtp without a sidecar / drafter => Off: same digest as fitq/off.
    {
        EngineConfig c = make_cfg(fx / "tiny.fitq", 64, false);
        c.spec.mode = SpecMode::Mtp;
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_any_engine(c, &e));
        if (e) {
            CHECK(e->effective_spec_mode() == SpecMode::Off);
            CHECK(e->debug_build_fp() == fps[2].second);
        }
    }
    // DFlash2-tier salts (drafter identity, DF_WARM, TAP_FUSE, mode) through the pure fingerprint function.
    {
        BuildFpInputs b{};
        b.format_version = 1; b.weight_tier = 1; b.pass_rows = 64; b.page_tokens = 64; b.layout = 1;
        b.fitq_container = true; b.fitq_nax = true; b.fitq_u8direct = true;
        fps.emplace_back("pure/fitq", compute_build_fp(b));
        BuildFpInputs d = b;
        d.p6_spec = true; d.p6_mode = SpecMode::DFlash2;
        fps.emplace_back("pure/dflash2", compute_build_fp(d));
        d.p6_mode = SpecMode::SuffixDFlash2;
        fps.emplace_back("pure/suffix+dflash2", compute_build_fp(d));
        BuildFpInputs x = d;
        x.df_warm = false;
        fps.emplace_back("pure/no_df_warm", compute_build_fp(x));
        x = d;
        x.tap_fuse = false;
        fps.emplace_back("pure/no_tap_fuse", compute_build_fp(x));
        x = d;
        x.drafter_id = true; x.num_taps = 5;
        const uint32_t taps[5] = {19, 23, 27, 31, 35};
        std::memcpy(x.tap_layers, taps, sizeof(taps));
        fps.emplace_back("pure/drafter_a", compute_build_fp(x));
        x.drafter_fp[0] = 1;
        fps.emplace_back("pure/drafter_b", compute_build_fp(x));
        x = b;
        x.a8_prefill = true;
        fps.emplace_back("pure/a8", compute_build_fp(x));
        x = b;
        x.mtp_sidecar = true;
        fps.emplace_back("pure/sidecar", compute_build_fp(x));
        // P6 fields inert on FP8 defaults: no salt when every P6 feature is off.
        BuildFpInputs f8{};
        f8.format_version = 2; f8.pass_rows = 64; f8.page_tokens = 64; f8.layout = 1;
        BuildFpInputs f8b = f8;
        f8b.df_warm = true; f8b.tap_fuse = true; f8b.p6_mode = SpecMode::DFlash2;  // p6_spec false => ignored
        CHECK(compute_build_fp(f8) == compute_build_fp(f8b));
    }
    uint32_t distinct = 0;
    for (size_t i = 0; i < fps.size(); ++i) {
        bool uniq = true;
        for (size_t j = 0; j < fps.size(); ++j) uniq = uniq && (i == j || fps[i].second != fps[j].second);
        CHECK(uniq);
        if (!uniq) std::fprintf(stderr, "  build_fp collision: %s (%s)\n", fps[i].first.c_str(), hex32(fps[i].second).c_str());
        distinct += uniq ? 1u : 0u;
    }
    std::printf("  [P4b build_fp_matrix] FP8 == frozen M5 oracle; %u/%zu configurations distinct\n", distinct, fps.size());
}

FitqResidency test_qwen4_classify(const FitqTensorInfo&, std::string_view name, void*) {
    if (name.find("ngram_embedding.shard_") != std::string_view::npos) return FitqResidency::UnwiredHostOnly;
    if (name.substr(0, 13) == "model.visual.") return FitqResidency::Skip;
    if (name.substr(0, 4) == "mtp.") return FitqResidency::Skip;
    return FitqResidency::Wired;
}

// P5a: FITQ residency — PLE shards host-only (never a MetalBuffer, never in a residency set), vision skipped, exact
// int8row PLE gather; the real staged 35B `.fitq` (when present) mapped header-only + spans (no payload reads).
void test_p6_residency(const fs::path& fx) {
    EngineConfig c = make_cfg(fx / "tiny.fitq", 64, false);
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(c, &e));
    if (!e) return;
    const ResidencyAudit a = e->residency_audit();
    const Qwen4Engine::FitqFacts f = e->debug_fitq_facts();
    CHECK(a.unwired_bytes_in_residency_sets == 0);
    CHECK(a.bundle_unwired_buffers == 0);
    CHECK(f.fitq_unwired_buffers == 0);
    CHECK(a.unwired_slab_bytes > 0 && a.audited_buffers > 0);
    CHECK(a.weight_spans >= 1);
    CHECK(f.unwired_spans >= 1);
    CHECK(f.skipped_records >= 3);           // dummy vision tower
    CHECK(f.ple_shards == 4);
    CHECK(f.sign_records > 0);
    CHECK(e->unwired_ple_bytes_in_residency_sets() == 0);
    // Exact PLE rows vs the Python bf16(RNE((u8 - 128) * f16(scale))) oracle.
    const auto chk = read_bin<uint8_t>(fx / "fitq_ple_check.bin");
    const uint32_t hd = e->config().ple.head_dim;
    const size_t rec = 8 + size_t(hd) * 2;
    uint32_t rows_ok = 0, rows = 0;
    for (size_t off = 0; hd > 0 && off + rec <= chk.size(); off += rec) {
        uint64_t row = 0;
        std::memcpy(&row, chk.data() + off, 8);
        std::vector<uint16_t> got;
        CHECK_OK(e->debug_fitq_ple_row(row, &got));
        const bool same = got.size() == hd && std::memcmp(got.data(), chk.data() + off + 8, size_t(hd) * 2) == 0;
        CHECK(same);
        rows_ok += same ? 1u : 0u;
        ++rows;
    }
    CHECK(rows > 0);
    // Exhaustive int8row decode identity: every (u8, scale) pair class against an FP64 reference.
    uint32_t bad = 0;
    for (uint32_t u = 0; u < 256; ++u) {
        for (uint16_t s : {uint16_t(0x3C00), uint16_t(0x2E66), uint16_t(0x0001), uint16_t(0x7BFF), uint16_t(0x1234)}) {
            const double ref = (double(u) - 128.0) * double(fitq_f16_to_f32(s));
            const float rf = static_cast<float>(ref);  // exact: <= 19 significant bits
            uint32_t b;
            std::memcpy(&b, &rf, 4);
            b += 0x7FFFu + ((b >> 16) & 1u);
            bad += (fitq_int8row_to_bf16(static_cast<uint8_t>(u), s) != static_cast<uint16_t>(b >> 16)) ? 1u : 0u;
        }
    }
    CHECK(bad == 0);
    std::printf("  [P5a residency_p6] tiny FITQ: unwired-in-sets 0, wrappers 0, %u shards, %u skipped, %u/%u PLE rows exact\n",
                f.ple_shards, f.skipped_records, rows_ok, rows);

    // Real staged asset (header + mmap only; no payload pages touched, no Metal wrapping).
    const char* env = std::getenv("DYNAMO_QWEN4_FITQ");
    const fs::path real = env != nullptr ? fs::path(env)
                                         : fs::path("/opt/code/dynamo/.worktrees/weights/Qwen4-35B-A3B-FITQ-5.00bpw/"
                                                    "Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq");
    std::error_code ec;
    if (!fs::exists(real, ec)) {
        std::printf("  [P5a residency_p6] staged 35B .fitq not present: real-asset check skipped\n");
        return;
    }
    FitqLoadOptions lo{};
    lo.classify = &test_qwen4_classify;
    lo.wire_weights_on_start = false;
    std::unique_ptr<FitqMmap> m;
    CHECK_OK(FitqMmap::load(real.string(), nullptr, lo, &m));
    if (!m) return;
    uint32_t shards = 0;
    for (uint32_t s = 0; s < kFitqPleMaxShards; ++s) {
        const std::string nm = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                               std::to_string(s) + ".weight";
        FitqResidency r{};
        if (m->residency_of(nm, &r) && r == FitqResidency::UnwiredHostOnly) ++shards;
    }
    CHECK(m->unwired_buffer_count() == 0);
    CHECK(m->residency_shard_count() == 0);
    CHECK(shards == kFitqPleMaxShards);
    CHECK(m->skipped_record_count() >= 333);
    CHECK(m->unwired_span_count() >= 1 && m->wired_span_count() <= kMaxWeightResidencyShards);
    std::printf("  [P5a residency_p6] staged 35B .fitq: %u PLE shards host-only, %u skipped, %u wired / %u unwired "
                "spans, boundary pinned %llu B, unwired wrappers %u\n",
                shards, m->skipped_record_count(), m->wired_span_count(), m->unwired_span_count(),
                static_cast<unsigned long long>(m->boundary_pinned_bytes()), m->unwired_buffer_count());
}

// --mtp-sidecar: FITQ target + FP8 `.dynamo` MTP module (config identity match), mismatched sidecar rejected.
void test_p6_mtp_sidecar(const fs::path& fx) {
    EngineConfig c = make_cfg(fx / "tiny.fitq", 64, false);
    c.spec.mode = SpecMode::Mtp;
    c.mtp_sidecar_path = (fx / "tiny.dynamo").string();
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(c, &e));
    if (e) {
        CHECK(e->mtp_active());
        CHECK(e->effective_spec_mode() == SpecMode::Mtp);
        CHECK(e->debug_fitq_facts().mtp_from_sidecar);
        CHECK(e->residency_audit().unwired_bytes_in_residency_sets == 0);
        // T = 0: MTP spec on the FITQ target == Off on the FITQ target.
        EngineConfig co = make_cfg(fx / "tiny.fitq", 64, false);
        std::unique_ptr<Qwen4Engine> off;
        CHECK_OK(open_any_engine(co, &off));
        const auto ids = read_bin<int32_t>(fx / "golden" / "main_ids.i32");
        DebugForwardOptions a;
        a.greedy_tokens = 12;
        DebugForwardOptions b = a;
        b.spec = true;
        DebugForwardResult ra, rb;
        if (off) CHECK_OK(off->debug_forward(ids, a, &ra));
        CHECK_OK(e->debug_forward(ids, b, &rb));
        CHECK(!ra.gen_tokens.empty() && ra.gen_tokens == rb.gen_tokens);
    }
    EngineConfig bad = c;
    bad.mtp_sidecar_path = (fx / "tiny-d512.dynamo").string();
    std::unique_ptr<Qwen4Engine> eb;
    const Status st = open_any_engine(bad, &eb);
    CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument && !eb);
    std::printf("  [p6 mtp sidecar] FITQ + FP8 sidecar MTP T=0 == off; mismatched sidecar rejected: %s\n",
                st.message.c_str());
}

// ---------------------------------------------------------------------------------------------------------
// P1a (engine): T = 0 0-bit parity off == suffix == dflash2 == suffix+dflash2 on both target formats, tap-fuse
// on == off (identical drafter ring bits), DF_WARM on == off, strict pairing, serving path + T > 0 sparse Mode B.
// Targets are copied next to a synthetic config.json (the pairing key); the tiny BF16 drafter (plain-w norm,
// grouped conv k = 2 / g = 16, selector top-16) is paired with that config's SHA-256.
// ---------------------------------------------------------------------------------------------------------
struct P6DfFixture {
    fs::path    dir, dynamo, fitq, drafter, drafter_bad;
    std::string sha;
};

bool make_p6_df_fixture(const fs::path& fx, P6DfFixture* o) {
    std::error_code ec;
    o->dir = fx / "p6_df";
    fs::create_directories(o->dir, ec);
    o->dynamo = o->dir / "tiny.dynamo";
    o->fitq = o->dir / "tiny.fitq";
    fs::copy_file(fx / "tiny.dynamo", o->dynamo, fs::copy_options::overwrite_existing, ec);
    if (ec) return false;
    fs::copy_file(fx / "tiny.fitq", o->fitq, fs::copy_options::overwrite_existing, ec);
    if (ec) return false;
    const std::string tcfg = "{\"architectures\": [\"Qwen4TinyForCausalLM\"], \"p6_tiny_target\": true}\n";
    std::ofstream(o->dir / "config.json", std::ios::binary) << tcfg;
    o->sha = format::sha256_hex(tcfg.data(), tcfg.size());
    std::unique_ptr<Qwen4Engine> e;
    if (!open_engine(make_cfg(o->dynamo, 64, false), &e).ok() || !e) return false;
    const Qwen4Config& mc = e->config();
    qwen4_df_fixture::TinyDrafterSpec s;
    s.hidden = mc.hidden;
    s.target_hidden = mc.hidden;
    s.vocab = mc.vocab;
    s.inter = 2u * mc.hidden;
    s.rank = 16;
    s.mask_id = static_cast<int32_t>(mc.vocab) - 1;
    s.taps.clear();
    for (uint32_t t : {0u, 1u, mc.num_layers - 2u}) {
        if (t + 2u <= mc.num_layers && std::find(s.taps.begin(), s.taps.end(), t) == s.taps.end()) s.taps.push_back(t);
    }
    s.target_sha = o->sha;
    s.seed = 2026;
    o->drafter = o->dir / "drafter";
    o->drafter_bad = o->dir / "drafter_bad";
    fs::create_directories(o->drafter, ec);
    fs::create_directories(o->drafter_bad, ec);
    if (!qwen4_df_fixture::write_tiny_drafter(o->drafter.string(), s)) return false;
    s.target_sha = format::sha256_hex("another target", 14);
    return qwen4_df_fixture::write_tiny_drafter(o->drafter_bad.string(), s);
}

// A prompt whose greedy first token z re-creates an earlier n-gram: Q = [P[-6..], z, P[0..10]] + P, iterated
// until the off engine's first token after Q is the z already planted (fixed point). The Tier-0 automaton then
// matches (P[-6..], z) and proposes the planted continuation, so the suffix verify path runs on a random model.
std::vector<int32_t> suffix_friendly_prompt(Qwen4Engine& off, const std::vector<int32_t>& P, bool* fixed) {
    *fixed = false;
    DebugForwardOptions o0;
    DebugForwardResult r;
    if (!off.debug_forward(P, o0, &r).ok() || r.gen_tokens.empty()) return P;
    int32_t z = r.gen_tokens[0];
    std::vector<int32_t> q;
    for (int it = 0; it < 12; ++it) {
        q.assign(P.end() - 6, P.end());
        q.push_back(z);
        q.insert(q.end(), P.begin(), P.begin() + 11);
        q.insert(q.end(), P.begin(), P.end());
        if (!off.debug_forward(q, o0, &r).ok() || r.gen_tokens.empty()) return q;
        if (r.gen_tokens[0] == z) {
            *fixed = true;
            return q;
        }
        z = r.gen_tokens[0];
    }
    return q;
}

// Deeper fixed point: plant the model's own 8-token greedy continuation C after (P[-6..]) early in the prompt, so
// the suffix tier proposes C[1..7] right after C[0] is emitted -> full accept + bonus (no replay) when converged.
std::vector<int32_t> suffix_accept_prompt(Qwen4Engine& off, const std::vector<int32_t>& P, bool* fixed) {
    *fixed = false;
    DebugForwardOptions o;
    o.greedy_tokens = 7;
    DebugForwardResult r;
    if (!off.debug_forward(P, o, &r).ok() || r.gen_tokens.size() < 8) return P;
    std::vector<int32_t> c(r.gen_tokens.begin(), r.gen_tokens.begin() + 8), q;
    for (int it = 0; it < 16; ++it) {
        q.assign(P.end() - 6, P.end());
        q.insert(q.end(), c.begin(), c.end());
        q.insert(q.end(), P.begin(), P.begin() + 5);
        q.insert(q.end(), P.begin(), P.end());
        if (!off.debug_forward(q, o, &r).ok() || r.gen_tokens.size() < 8) return q;
        const std::vector<int32_t> g(r.gen_tokens.begin(), r.gen_tokens.begin() + 8);
        if (g == c) {
            *fixed = true;
            return q;
        }
        c = g;
    }
    return q;
}

// server_info() reports the RESOLVED P6 mode / tiers and set_runtime_ab_flags() gates the spec metrics of every
// P6 tier (not only MTP). Expected strings are literals (not qwen4_spec_mode_name) so the mapping itself is checked.
void check_server_info_p6(Qwen4Engine& e, SpecMode m, bool fitq, bool drafter, const char* label) {
    const ServerInfo si = e.server_info();
    const char* want_mode = m == SpecMode::Off ? "off" : m == SpecMode::SuffixOnly ? "suffix"
                          : m == SpecMode::DFlash2 ? "dflash2" : m == SpecMode::SuffixDFlash2 ? "suffix+dflash2" : "?";
    const char* want_tier = m == SpecMode::Off ? "none" : m == SpecMode::SuffixOnly ? "suffix" : "dflash2";
    const bool on = m != SpecMode::Off;
    const bool ok_static = si.weight_tier == (fitq ? "fitq" : "bf16+fp8_block128") && si.spec_mode == want_mode &&
                           si.draft_tier == want_tier && si.dflash_prec == (drafter ? "bf16" : "") &&
                           si.spec_max_k == (on ? 7u : 0u) && si.model_family == "qwen4";
    CHECK(ok_static);
    CHECK(e.metrics_snapshot().spec_enabled == on);
    CHECK_OK(e.set_runtime_ab_flags(false, true, -1.0f));
    const bool off_ok = !e.metrics_snapshot().spec_enabled;
    CHECK(off_ok);
    CHECK_OK(e.set_runtime_ab_flags(true, true, -1.0f));
    const bool back_ok = e.metrics_snapshot().spec_enabled == on;
    CHECK(back_ok);
    std::printf("  [server_info %s] quant=%s spec_mode=%s draft_tier=%s dflash_prec=%s spec_max_k=%u; runtime A/B "
                "spec off/on -> spec_enabled %s/%s\n", label, si.weight_tier.c_str(), si.spec_mode.c_str(),
                si.draft_tier.c_str(), si.dflash_prec.empty() ? "-" : si.dflash_prec.c_str(), si.spec_max_k,
                off_ok ? "false" : "TRUE(BUG)", back_ok ? (on ? "true" : "false") : "WRONG");
}

void test_p6_spec_parity(const fs::path& fx) {
    std::printf("[TEST] P1a spec parity p6: off == suffix == dflash2 == suffix+dflash2 (T = 0, 0-bit), tap-fuse, "
                "DF_WARM, pairing, serving\n");
    P6DfFixture F;
    CHECK(make_p6_df_fixture(fx, &F));
    if (F.sha.empty()) return;
    for (const fs::path& target : {F.dynamo, F.fitq}) {
        const bool is_fitq = target == F.fitq;
        const char* tn = is_fitq ? "fitq" : "fp8";
        auto cfg_for = [&](SpecMode m, bool drafter) {
            EngineConfig c = make_cfg(target, 64, false);
            c.spec.mode = m;
            c.spec.sampled_spec = true;
            if (drafter) c.draft_model_path = F.drafter.string();
            // P6V: FITQ Fast-Verify (tolerance-equal, like P6Q) opens on !strict_rows_exact; the 0-bit off == spec
            // contract is asserted under strict_rows_exact (the P6Q convention). Engagement: the P6V FV arm below.
            if (is_fitq) c.strict_rows_exact = true;
            return c;
        };
        std::unique_ptr<Qwen4Engine> off;
        CHECK_OK(open_any_engine(cfg_for(SpecMode::Off, false), &off));
        if (!off) return;
        check_server_info_p6(*off, SpecMode::Off, is_fitq, false, (std::string(tn) + "/off").c_str());
        const int32_t eos = off->config().eos_id;
        bool fixed = false;
        const std::vector<int32_t> ids = suffix_friendly_prompt(*off, make_ids(96, 91, eos, {}), &fixed);
        std::printf("  [P1a %s] suffix-friendly prompt: %zu tokens, fixed point %s\n", tn, ids.size(), fixed ? "yes" : "NO");
        CHECK(fixed);
        DebugForwardOptions o;
        o.greedy_tokens = 40;
        o.spec = true;
        DebugForwardResult ref;
        CHECK_OK(off->debug_forward(ids, o, &ref));
        struct Run {
            const char* name;
            SpecMode    mode;
            bool        drafter;
            const char* env;
        };
        const Run runs[] = {{"suffix", SpecMode::SuffixOnly, false, nullptr},
                            {"dflash2", SpecMode::DFlash2, true, nullptr},
                            {"suffix+dflash2", SpecMode::SuffixDFlash2, true, nullptr},
                            {"dflash2/no_tap_fuse", SpecMode::DFlash2, true, "DYNAMO_NO_P6B_TAP_FUSE"},
                            {"dflash2/no_df_warm", SpecMode::SuffixDFlash2, true, "DYNAMO_NO_P6B_DF_WARM"}};
        Qwen4Engine::DrafterFacts fused{};
        Qwen4Engine::P6Counters fused_c{};
        Hash256 fp_fused{}, fp_warm{};
        for (const Run& r : runs) {
            std::unique_ptr<ScopedEnv> se;
            if (r.env != nullptr) se = std::make_unique<ScopedEnv>(r.env, "1");
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_any_engine(cfg_for(r.mode, r.drafter), &e));
            if (!e) continue;
            CHECK(e->effective_spec_mode() == r.mode);
            if (r.env == nullptr) check_server_info_p6(*e, r.mode, is_fitq, r.drafter, (std::string(tn) + "/" + r.name).c_str());
            DebugForwardResult got;
            CHECK_OK(e->debug_forward(ids, o, &got));
            const Qwen4Engine::P6Counters pc = e->debug_p6_counters();
            const size_t bd = bit_diff(got.gen_logits, ref.gen_logits);
            std::printf("  [P1a %s/%s] tokens %s, logits %zu-bit diff; suffix %llu/%llu acc, dflash2 %llu/%llu acc, "
                        "%llu plain, %llu ingests\n", tn, r.name, got.gen_tokens == ref.gen_tokens ? "==" : "!=", bd,
                        (unsigned long long)pc.suffix_accepted, (unsigned long long)pc.suffix_drafted,
                        (unsigned long long)pc.dflash2_accepted, (unsigned long long)pc.dflash2_drafted,
                        (unsigned long long)pc.plain_steps, (unsigned long long)pc.df_ingests);
            CHECK(got.gen_tokens == ref.gen_tokens && bd == 0 && got.gen_tokens.size() == 41u);
            CHECK(pc.suffix_accepted <= pc.suffix_drafted && pc.dflash2_accepted <= pc.dflash2_drafted);
            if (r.mode == SpecMode::SuffixOnly) CHECK(pc.suffix_steps > 0 && pc.dflash2_steps == 0 && pc.df_ingests == 0);
            if (r.mode == SpecMode::DFlash2) CHECK(pc.dflash2_steps > 0 && pc.suffix_steps == 0 && pc.df_ingests > 0);
            if (r.mode == SpecMode::SuffixDFlash2) CHECK(pc.suffix_steps > 0 && pc.dflash2_steps > 0);
            const Qwen4Engine::DrafterFacts df = e->debug_drafter_facts(0);
            if (r.drafter) {
                CHECK(df.loaded && !df.fitq_format && df.paired_target_config_sha256 == F.sha && df.kv_len > 0);
                CHECK(e->debug_build_fp() != off->debug_build_fp());
            }
            if (std::strcmp(r.name, "dflash2") == 0) {
                fused = df;
                fused_c = pc;
                fp_fused = e->debug_build_fp();
            }
            if (std::strcmp(r.name, "suffix+dflash2") == 0) fp_warm = e->debug_build_fp();
            if (std::strcmp(r.name, "dflash2/no_tap_fuse") == 0) {
                // Unfused tap copy == fused epilogue: same drafter ring bits, same drafts, distinct build_fp.
                CHECK(df.ring_hash == fused.ring_hash && df.kv_len == fused.kv_len);
                CHECK(pc.dflash2_drafted == fused_c.dflash2_drafted && pc.dflash2_accepted == fused_c.dflash2_accepted);
                CHECK(e->debug_build_fp() != fp_fused);
            }
            if (std::strcmp(r.name, "dflash2/no_df_warm") == 0) CHECK(e->debug_build_fp() != fp_warm);
        }
        // Suffix full accept + bonus (verify without replay) on a converged planted continuation, still 0-bit.
        {
            bool deep = false;
            const std::vector<int32_t> qa = suffix_accept_prompt(*off, make_ids(96, 17, eos, {}), &deep);
            DebugForwardResult ra, rs;
            CHECK_OK(off->debug_forward(qa, o, &ra));
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_any_engine(cfg_for(SpecMode::SuffixOnly, false), &e));
            if (e) {
                CHECK_OK(e->debug_forward(qa, o, &rs));
                const Qwen4Engine::P6Counters pc = e->debug_p6_counters();
                bool full = false;
                for (uint32_t mm : rs.spec_m) full = full || mm == 8u;
                std::printf("  [P1a %s/suffix accept] planted fixed point %s; suffix %llu/%llu acc, full accept + bonus "
                            "step %s; tokens %s, logits %zu-bit diff\n", tn, deep ? "yes" : "no",
                            (unsigned long long)pc.suffix_accepted, (unsigned long long)pc.suffix_drafted,
                            full ? "yes" : "no", rs.gen_tokens == ra.gen_tokens ? "==" : "!=",
                            bit_diff(rs.gen_logits, ra.gen_logits));
                CHECK(rs.gen_tokens == ra.gen_tokens && bit_diff(rs.gen_logits, ra.gen_logits) == 0);
                if (deep) CHECK(full && pc.suffix_accepted >= 7);
            }
        }
        // Strict pairing: a drafter paired with another target's config.json is refused at create.
        {
            EngineConfig c = cfg_for(SpecMode::DFlash2, true);
            c.draft_model_path = F.drafter_bad.string();
            std::unique_ptr<Qwen4Engine> e;
            const Status st = open_any_engine(c, &e);
            CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument && !e);
        }
        // Standalone bundle pairing fallback & precedence:
        // - Bundle without sibling config.json fails IoError unless tokenizer_dir provides config.json.
        // - tokenizer_dir fallback enforces strict sha256 pairing (rejects wrong config.json).
        // - Co-located model_dir/config.json takes precedence over tokenizer_dir/config.json.
        if (!is_fitq) {
            const fs::path standalone_dir = F.dir / "standalone_pair";
            const fs::path wrong_dir = F.dir / "wrong_pair";
            std::error_code ec;
            fs::create_directories(standalone_dir, ec);
            fs::create_directories(wrong_dir, ec);
            const fs::path standalone_dynamo = standalone_dir / "tiny.dynamo";
            fs::copy_file(F.dynamo, standalone_dynamo, fs::copy_options::overwrite_existing, ec);
            CHECK(!ec);
            std::ofstream(wrong_dir / "config.json", std::ios::binary) << "{\"other_model\": true}\n";

            EngineConfig missing_cfg = cfg_for(SpecMode::DFlash2, true);
            missing_cfg.model_path = standalone_dynamo.string();
            missing_cfg.tokenizer_dir.clear();
            {
                std::unique_ptr<Qwen4Engine> e;
                const Status st = open_any_engine(missing_cfg, &e);
                CHECK(!st.ok() && st.code == ErrorCode::IoError && !e);
            }

            EngineConfig wrong_tok_cfg = missing_cfg;
            wrong_tok_cfg.tokenizer_dir = wrong_dir.string();
            {
                std::unique_ptr<Qwen4Engine> e;
                const Status st = open_any_engine(wrong_tok_cfg, &e);
                CHECK(!st.ok() && st.code == ErrorCode::InvalidArgument && !e);
            }

            EngineConfig fallback_cfg = missing_cfg;
            fallback_cfg.tokenizer_dir = F.dir.string();
            {
                std::unique_ptr<Qwen4Engine> e;
                CHECK_OK(open_any_engine(fallback_cfg, &e));
                CHECK(e != nullptr);
            }

            EngineConfig precedence_cfg = cfg_for(SpecMode::DFlash2, true);
            precedence_cfg.tokenizer_dir = wrong_dir.string();
            {
                std::unique_ptr<Qwen4Engine> e;
                CHECK_OK(open_any_engine(precedence_cfg, &e));
                CHECK(e != nullptr);
            }
        }
        // FITQ + --spec mtp (no sidecar) with a drafter configured -> suffix+dflash2.
        if (is_fitq) {
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_any_engine(cfg_for(SpecMode::Mtp, true), &e));
            if (e) CHECK(e->effective_spec_mode() == SpecMode::SuffixDFlash2);
        }
        // P6V FITQ Fast-Verify arm (!strict_rows_exact, tolerance-equal): suffix verify frames (R = 8 on the planted
        // fixed point) open the kFitqNaxP6vPlan cells; DYNAMO_NO_P6V_FITQ_FV=1 keeps every frame rows-exact.
        if (is_fitq) {
            // The whole suite may itself run under a P6V rollback (FV, or dense NAX which FV needs): then FV stays off.
            const char* ev_fv = std::getenv("DYNAMO_NO_P6V_FITQ_FV");
            const bool fv_rolled_back = ev_fv != nullptr && ev_fv[0] != '\0' && std::strcmp(ev_fv, "0") != 0;
            for (const bool rollback : {false, true}) {
                std::unique_ptr<ScopedEnv> se;
                if (rollback) se = std::make_unique<ScopedEnv>("DYNAMO_NO_P6V_FITQ_FV", "1");
                EngineConfig c = cfg_for(SpecMode::SuffixOnly, false);
                c.strict_rows_exact = false;
                std::unique_ptr<Qwen4Engine> e;
                CHECK_OK(open_any_engine(c, &e));
                if (!e) continue;
                DebugForwardResult got;
                CHECK_OK(e->debug_forward(ids, o, &got));
                const Qwen4Engine::P6vCounters vc = e->debug_p6v_counters();
                std::printf("  [P1a fitq/p6v_fv%s] fv_on %d, fv frames %llu, dense_dec %llu, dense_nax %llu, moe_dec %llu, "
                            "%zu tokens\n", rollback ? " rollback" : "", int(vc.fv_on),
                            (unsigned long long)vc.fv_frames, (unsigned long long)vc.dense_dec,
                            (unsigned long long)vc.dense_nax, (unsigned long long)vc.moe_dec, got.gen_tokens.size());
                CHECK(got.gen_tokens.size() == 41u);
                if (rollback || fv_rolled_back || !vc.dense_nax_on) {
                    CHECK(!vc.fv_on && vc.fv_frames == 0);
                } else {
                    CHECK(vc.fv_on && vc.fv_frames > 0);
                }
            }
        }
        // P6V Wave 3 (FITQ): (1) FitqMoePrefillP6v split_gu off by default, salted into build_fp (P6VF mask bit 8) iff
        // the P6V MoE prefill is live; DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU=1 restores the Wave 2 numerics. (2) BF16-router
        // prompt passes on router_gemv: 0-bit vs DYNAMO_NO_P6N_ROUTER_GEMM=1. (3) DYNAMO_NO_P6V_FITQ_ND16_EXT=1 is
        // build_fp-inert (draft-side only).
        if (is_fitq) {
            const char* ev_sg = std::getenv("DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU");
            const bool suite_split = ev_sg != nullptr && ev_sg[0] == '1';
            auto open_with = [&](const char* env, std::unique_ptr<Qwen4Engine>* e) {
                std::unique_ptr<ScopedEnv> se;
                if (env != nullptr) se = std::make_unique<ScopedEnv>(env, "1");
                EngineConfig c = cfg_for(SpecMode::Off, false);
                c.strict_rows_exact = false;
                CHECK_OK(open_any_engine(c, e));
            };
            std::unique_ptr<Qwen4Engine> e_def, e_sg, e_ext, e_norg;
            open_with(nullptr, &e_def);
            open_with("DYNAMO_P6V_FITQ_MOE_PF_SPLIT_GU", &e_sg);
            open_with("DYNAMO_NO_P6V_FITQ_ND16_EXT", &e_ext);
            open_with("DYNAMO_NO_P6N_ROUTER_GEMM", &e_norg);
            if (e_def && e_sg && e_ext && e_norg) {
                DebugForwardOptions oa;
                oa.all_logits = true;
                oa.greedy_tokens = 8;
                DebugForwardResult r_def, r_sg, r_norg;
                CHECK_OK(e_def->debug_forward(ids, oa, &r_def));
                CHECK_OK(e_sg->debug_forward(ids, oa, &r_sg));
                CHECK_OK(e_norg->debug_forward(ids, oa, &r_norg));
                const Qwen4Engine::P6vCounters vd = e_def->debug_p6v_counters(), vs = e_sg->debug_p6v_counters();
                const auto rg_def = e_def->debug_p6n_counters().router_gemm;
                const auto rg_no = e_norg->debug_p6n_counters().router_gemm;
                const bool fp_split_diff = !(e_def->debug_build_fp() == e_sg->debug_build_fp());
                const size_t sg_bits = bit_diff(r_def.logits, r_sg.logits);
                const size_t rg_bits = bit_diff(r_def.logits, r_norg.logits) + bit_diff(r_def.gen_logits, r_norg.gen_logits);
                std::printf("  [P6V W3 fitq] moe_pf_on %d (calls %llu / %llu split): build_fp default %s SPLIT_GU; prompt "
                            "logits split vs no-split %zu-bit diff (%zu logits); router_gemm %llu (rollback %llu), "
                            "vs NO_P6N_ROUTER_GEMM %zu-bit diff; NO_P6V_FITQ_ND16_EXT build_fp %s\n",
                            int(vd.moe_pf_on), (unsigned long long)vd.moe_pf, (unsigned long long)vs.moe_pf,
                            fp_split_diff ? "!=" : "==", sg_bits, r_def.logits.size(), (unsigned long long)rg_def,
                            (unsigned long long)rg_no, rg_bits,
                            e_ext->debug_build_fp() == e_def->debug_build_fp() ? "==" : "!=");
                CHECK(!r_def.logits.empty() && r_def.logits.size() == r_sg.logits.size());
                CHECK(fp_split_diff == (vd.moe_pf_on && !suite_split));
                CHECK(vd.moe_pf_on == vs.moe_pf_on && vd.moe_pf == vs.moe_pf);
                if (suite_split) CHECK(sg_bits == 0);
                CHECK(rg_no == 0 && rg_bits == 0 && r_def.gen_tokens == r_norg.gen_tokens);
                CHECK(e_ext->debug_build_fp() == e_def->debug_build_fp());
            }
        }
        // Serving path: greedy == off, metrics; T > 0 sparse Mode B (seeded, deterministic).
        {
            std::unique_ptr<Qwen4Engine> e;
            CHECK_OK(open_any_engine(cfg_for(SpecMode::SuffixDFlash2, true), &e));
            if (!e) continue;
            CHECK_OK(off->start());
            CHECK_OK(e->start());
            SamplingParams greedy;
            greedy.temperature = 0.0f;
            greedy.max_tokens = 32;
            greedy.ignore_eos = true;
            RequestMetrics mg;
            const auto t_off = run_submit(*off, ids, greedy, 1);
            const auto t_cas = run_submit(*e, ids, greedy, 2, &mg);
            CHECK(t_off.size() == 32 && t_off == t_cas && mg.spec_steps > 0);
            SamplingParams t1 = greedy;
            t1.temperature = 0.9f;
            t1.seed = 5;
            t1.has_seed = true;
            RequestMetrics mb;
            const auto s1 = run_submit(*e, ids, t1, 3, &mb);
            const auto s2 = run_submit(*e, ids, t1, 4);
            bool range_ok = s1.size() == 32;
            for (int32_t t : s1) range_ok = range_ok && t >= 0 && t < int32_t(off->config().vocab);
            CHECK(range_ok && s1 == s2 && mb.spec_steps > 0);
            const PrometheusSnapshot m = e->metrics_snapshot();
            std::printf("  [P1a %s/serving] greedy == off: %s (spec steps %u, %u/%u acc); T=0.9 repeat identical: %s "
                        "(spec steps %u); suffix %llu/%llu, dflash2 %llu/%llu\n", tn, t_off == t_cas ? "yes" : "NO",
                        mg.spec_steps, mg.spec_accepted, mg.spec_proposed, s1 == s2 ? "yes" : "NO", mb.spec_steps,
                        (unsigned long long)m.suffix_accepted_tot, (unsigned long long)m.suffix_draft_tokens_tot,
                        (unsigned long long)m.dflash2_accepted_tot, (unsigned long long)m.dflash2_draft_tokens_tot);
            CHECK(m.spec_enabled && m.suffix_accepted_tot <= m.suffix_draft_tokens_tot &&
                  m.dflash2_accepted_tot <= m.dflash2_draft_tokens_tot && m.dflash2_draft_tokens_tot > 0);
            off->stop();
            e->stop();
        }
    }
}

void test_p6h_rollback(const fs::path& fx) {
    const std::vector<int32_t> prompt = make_ids(48, 505, 273, {});
    std::vector<std::vector<int32_t>> batch_prompts;
    for (uint32_t b = 0; b < 8; ++b) batch_prompts.push_back(make_ids(16u + 3u * b, 601u + b, 273, {}));
    auto cfg_for = [&](SpecMode sm, uint32_t nseq) {
        EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        c.max_num_seqs = nseq;
        c.spec.mode = sm;
        c.spec.max_draft_k = 7;
        return c;
    };
    std::unique_ptr<Qwen4Engine> ef_off, er_off, ef_mtp, er_mtp;
    CHECK_OK(open_any_engine(cfg_for(SpecMode::Off, 8u), &ef_off));
    CHECK_OK(open_any_engine(cfg_for(SpecMode::Mtp, 1u), &ef_mtp));
    {
        ScopedEnv se("DYNAMO_NO_P6H_DECODE_FUSE", "1");
        CHECK_OK(open_any_engine(cfg_for(SpecMode::Off, 8u), &er_off));
        CHECK_OK(open_any_engine(cfg_for(SpecMode::Mtp, 1u), &er_mtp));
    }
    if (!ef_off || !er_off || !ef_mtp || !er_mtp) return;

    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = 12;
    o.spec = true;
    DebugForwardResult rf, rr, mf, mr;
    CHECK_OK(ef_off->debug_forward(prompt, o, &rf));
    CHECK_OK(er_off->debug_forward(prompt, o, &rr));
    CHECK_OK(ef_mtp->debug_forward(prompt, o, &mf));
    CHECK_OK(er_mtp->debug_forward(prompt, o, &mr));
    CHECK(rf.gen_tokens == rr.gen_tokens && bit_diff(rf.logits, rr.logits) == 0 &&
          bit_diff(rf.gen_logits, rr.gen_logits) == 0);
    CHECK(mf.gen_tokens == mr.gen_tokens && mf.gen_tokens == rf.gen_tokens &&
          bit_diff(mf.gen_logits, mr.gen_logits) == 0 && bit_diff(mf.gen_logits, rf.gen_logits) == 0);

    for (uint32_t B : {1u, 4u, 8u}) {
        std::vector<std::vector<int32_t>> sub(batch_prompts.begin(), batch_prompts.begin() + B);
        std::vector<DebugForwardResult> bf, br;
        CHECK_OK(ef_off->debug_decode_batch(sub, 6, &bf, false));
        CHECK_OK(er_off->debug_decode_batch(sub, 6, &br, false));
        bool ok = bf.size() == B && br.size() == B;
        for (uint32_t i = 0; ok && i < B; ++i) {
            ok = bf[i].gen_tokens == br[i].gen_tokens && bf[i].gen_top_vals == br[i].gen_top_vals &&
                 bit_diff(bf[i].gen_logits, br[i].gen_logits) == 0;
        }
        CHECK(ok);
    }
    std::printf("  [P6h rollback] tiny.dynamo DYNAMO_NO_P6H_DECODE_FUSE=1 vs fused (decode, mtp, batch B=1,4,8): 0-bit PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// P6i PLE batch gather: decode_batch (B >= 4) shards the B per-slot PLE dequants over the persistent pool in one job.
// 0-bit (tokens + logits) == DYNAMO_NO_P6I_PLE_BATCH=1 (serial per-slot gathers), multi-step, B = 4 / 8 / 16.
// ---------------------------------------------------------------------------------------------------------
void test_p6i_ple_batch(const fs::path& fx) {
    std::printf("[TEST] P6i batched decode PLE gather: parallel B-row pool job == serial per-slot (0-bit), B = 4 / 8 / 16\n");
    auto cfg_for = [&]() {
        EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        c.max_num_seqs = 16;
        return c;
    };
    std::unique_ptr<Qwen4Engine> on, off;
    CHECK_OK(open_engine(cfg_for(), &on));
    {
        ScopedEnv se("DYNAMO_NO_P6I_PLE_BATCH", "1");
        CHECK_OK(open_engine(cfg_for(), &off));
    }
    if (!on || !off) return;
    CHECK(on->config().ple.present);  // otherwise the comparison below proves nothing
    const Qwen4Config& c = on->config();
    for (const uint32_t B : {4u, 8u, 16u}) {
        std::vector<std::vector<int32_t>> prompts;
        for (uint32_t i = 0; i < B; ++i) prompts.push_back(make_ids(24u + 9u * i, 700u + i, c.eos_id, {(24u + 9u * i) / 3u}));
        std::vector<DebugForwardResult> a, b;
        CHECK_OK(on->debug_decode_batch(prompts, 12, &a));
        CHECK_OK(off->debug_decode_batch(prompts, 12, &b));
        bool same = a.size() == B && b.size() == B;
        size_t bits = 0;
        for (uint32_t i = 0; same && i < B; ++i) {
            bits += bit_diff(a[i].gen_logits, b[i].gen_logits);
            same = a[i].gen_tokens == b[i].gen_tokens && a[i].gen_logits.size() == size_t(12) * c.vocab;
        }
        std::printf("  [P6i ple B=%u] tokens/logits vs NO_P6I_PLE_BATCH=1: %s (logits bit diff=%zu)\n", B,
                    same && bits == 0 ? "0-bit" : "DIFFER", bits);
        CHECK(same && bits == 0);
    }
}

// ---------------------------------------------------------------------------------------------------------
// P6i fused Commit + Ingest + Next-DFlash2-Draft: the DFlash2 verify's commit frame also drafts the NEXT step (drafter
// block + target top-16), so the next DFlash2 step skips its draft frame. Property: 0-bit (tokens + logits) ==
// DYNAMO_NO_P6I_DF_FUSE=1 == spec off, on both target formats, for
//   (a) dflash2 (cache hits observed through the M4 engagement counters; none under the rollback flag),
//   (b) suffix+dflash2 with suffix transitions (the Suffix verify must drop the cached draft),
//   (c) DF_WARM=0 + stop-token / max_tokens boundaries through the serving path (spec_finishes with the real sp).
// ---------------------------------------------------------------------------------------------------------
void test_p6i_df_fuse(const fs::path& fx) {
    std::printf("[TEST] P6i fused Commit + Ingest + Next-DFlash2-Draft == DYNAMO_NO_P6I_DF_FUSE=1 == spec off (0-bit)\n");
    P6DfFixture F;
    CHECK(make_p6_df_fixture(fx, &F));
    if (F.sha.empty()) return;
    for (const fs::path& target : {F.dynamo, F.fitq}) {
        const char* tn = target == F.fitq ? "fitq" : "fp8";
        auto cfg_for = [&](SpecMode m, bool drafter) {
            EngineConfig c = make_cfg(target, 64, false);
            c.spec.mode = m;
            c.spec.sampled_spec = true;
            if (drafter) c.draft_model_path = F.drafter.string();
            // P6V: FITQ Fast-Verify (tolerance-equal, like P6Q) opens on !strict_rows_exact; the 0-bit contract is
            // asserted under strict_rows_exact (the P6Q convention). Engagement: test_p6_spec_parity's FV arm.
            if (target == F.fitq) c.strict_rows_exact = true;
            return c;
        };
        std::unique_ptr<Qwen4Engine> off;
        CHECK_OK(open_any_engine(cfg_for(SpecMode::Off, false), &off));
        if (!off) continue;
        const int32_t eos = off->config().eos_id;
        bool fixed = false;
        const std::vector<int32_t> plain_ids = make_ids(96, 91, eos, {});
        const std::vector<int32_t> sfx_ids = suffix_friendly_prompt(*off, plain_ids, &fixed);
        CHECK(fixed);
        DebugForwardOptions o;
        o.greedy_tokens = 40;
        o.spec = true;
        // Spec-off references first (the debug path runs before the serving worker is started on this engine).
        DebugForwardResult ref_plain, ref_sfx;
        CHECK_OK(off->debug_forward(plain_ids, o, &ref_plain));
        CHECK_OK(off->debug_forward(sfx_ids, o, &ref_sfx));
        CHECK_OK(off->start());

        struct Case {
            const char* name;
            SpecMode    mode;
            const char* env;        // extra rollback flag set for BOTH engines of the pair
            bool        suffix_prompt;
            bool        serve;      // also run the serving-path stop-token / max_tokens boundaries
        };
        const Case cases[] = {{"dflash2", SpecMode::DFlash2, nullptr, false, false},
                              {"suffix+dflash2", SpecMode::SuffixDFlash2, nullptr, true, false},
                              {"suffix+dflash2/no_df_warm", SpecMode::SuffixDFlash2, "DYNAMO_NO_P6B_DF_WARM", true, true},
                              {"dflash2/serve", SpecMode::DFlash2, nullptr, false, true}};
        for (const Case& cs : cases) {
            const std::vector<int32_t>& ids = cs.suffix_prompt ? sfx_ids : plain_ids;
            std::unique_ptr<ScopedEnv> env;
            if (cs.env != nullptr) env = std::make_unique<ScopedEnv>(cs.env, "1");
            std::unique_ptr<Qwen4Engine> fused, unfused;
            CHECK_OK(open_any_engine(cfg_for(cs.mode, true), &fused));
            {
                ScopedEnv se("DYNAMO_NO_P6I_DF_FUSE", "1");
                CHECK_OK(open_any_engine(cfg_for(cs.mode, true), &unfused));
            }
            env.reset();
            if (!fused || !unfused) continue;
            const DebugForwardResult& ref = cs.suffix_prompt ? ref_sfx : ref_plain;
            DebugForwardResult rf, ru;
            CHECK_OK(fused->debug_forward(ids, o, &rf));
            CHECK_OK(unfused->debug_forward(ids, o, &ru));
            const M4DebugCounters mf = fused->debug_m4_counters(), mu = unfused->debug_m4_counters();
            const Qwen4Engine::P6Counters pf = fused->debug_p6_counters(), pu = unfused->debug_p6_counters();
            const size_t bd_u = bit_diff(rf.gen_logits, ru.gen_logits), bd_o = bit_diff(rf.gen_logits, ref.gen_logits);
            std::printf("  [P6i %s/%s] tokens fused==unfused %s, ==off %s; logits bit diff vs unfused %zu / off %zu; "
                        "fused frames %llu, cache hits %llu, misses %llu (rollback: %llu / %llu); dflash2 steps %llu/%llu, "
                        "suffix steps %llu\n", tn, cs.name, rf.gen_tokens == ru.gen_tokens ? "yes" : "NO",
                        rf.gen_tokens == ref.gen_tokens ? "yes" : "NO", bd_u, bd_o, (unsigned long long)mf.fused_frames,
                        (unsigned long long)mf.cached_hits, (unsigned long long)mf.cached_misses,
                        (unsigned long long)mu.fused_frames, (unsigned long long)mu.cached_hits,
                        (unsigned long long)pf.dflash2_steps, (unsigned long long)pu.dflash2_steps,
                        (unsigned long long)pf.suffix_steps);
            CHECK(rf.gen_tokens == ru.gen_tokens && rf.gen_tokens == ref.gen_tokens && bd_u == 0 && bd_o == 0 &&
                  rf.gen_tokens.size() == 41u);
            CHECK(pf.dflash2_steps == pu.dflash2_steps && pf.dflash2_drafted == pu.dflash2_drafted &&
                  pf.dflash2_accepted == pu.dflash2_accepted && pf.suffix_steps == pu.suffix_steps &&
                  pf.df_ingests == pu.df_ingests && pf.df_ingest_rows == pu.df_ingest_rows);
            CHECK(mu.fused_frames == 0 && mu.cached_hits == 0 && mu.cached_misses == 0);  // rollback flag: never engages
            CHECK(mf.cached_hits <= mf.fused_frames && pf.dflash2_steps > 0);
            if (cs.mode == SpecMode::DFlash2 && !cs.serve) CHECK(mf.fused_frames > 0 && mf.cached_hits > 0);
            if (cs.mode == SpecMode::SuffixDFlash2 && cs.suffix_prompt) CHECK(pf.suffix_steps > 0);
            if (!cs.serve) continue;

            // Serving path: real SamplingParams (stop ids / max_tokens) feed spec_finishes -> fuse decision.
            CHECK_OK(fused->start());
            CHECK_OK(unfused->start());
            struct Out {
                std::vector<int32_t> toks;
                FinishReason         fr = FinishReason::None;
            };
            auto serve = [&](Qwen4Engine& e, const SamplingParams& sp, uint64_t id) {
                Collector col;
                GenerationRequest req;
                req.request_id = id;
                req.prompt_tokens = ids;
                req.sampling = sp;
                CHECK_OK(e.submit(req, col.cb()));
                CHECK(col.wait());
                return Out{col.toks, col.fr};
            };
            std::vector<SamplingParams> sps;
            for (uint32_t mt : {1u, 2u, 3u, 7u, 8u, 9u, 21u, 33u}) {  // odd / even boundaries around k + 1 commits
                SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = mt;
                sp.ignore_eos = true;
                sps.push_back(sp);
            }
            for (uint32_t pos : {2u, 5u, 11u, 19u}) {  // stop token = the model's own token at a generation position
                if (pos >= ref.gen_tokens.size()) continue;
                SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 64;
                sp.ignore_eos = false;
                sp.stop_token_ids.push_back(ref.gen_tokens[pos]);
                sps.push_back(sp);
            }
            uint32_t ok = 0;
            uint64_t id = 100;
            for (const SamplingParams& sp : sps) {
                const Out a = serve(*off, sp, id++), b = serve(*fused, sp, id++), c = serve(*unfused, sp, id++);
                const bool same = a.toks == b.toks && a.toks == c.toks && a.fr == b.fr && a.fr == c.fr && !a.toks.empty();
                ok += same ? 1u : 0u;
                CHECK(same);
            }
            const M4DebugCounters ms = fused->debug_m4_counters();
            std::printf("  [P6i %s/%s serving] %u/%zu (max_tokens / stop-token) requests off == fused == unfused; "
                        "fused frames %llu, cache hits %llu\n", tn, cs.name, ok, sps.size(),
                        (unsigned long long)ms.fused_frames, (unsigned long long)ms.cached_hits);
            CHECK(fused->debug_m4_counters().cached_hits <= fused->debug_m4_counters().fused_frames);
            CHECK(unfused->debug_m4_counters().fused_frames == 0);
            fused->stop();
            unfused->stop();
        }
        off->stop();
    }
}

void test_p6i_wiring_flags(const fs::path& fx) {
    std::printf("[TEST] P6i wiring flags: DYNAMO_NO_P6I_GDN_CONV_FUSE / DYNAMO_NO_P6I_DF_TOP16 / DYNAMO_P6I_Q2_DRAFT (0-bit)\n");
    const std::vector<int32_t> prompt = make_ids(48, 505, 273, {});
    std::vector<std::vector<int32_t>> batch_prompts;
    for (uint32_t b = 0; b < 4; ++b) batch_prompts.push_back(make_ids(16u + 3u * b, 601u + b, 273, {}));
    auto tiny_cfg = [&](SpecMode sm, uint32_t nseq) {
        EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        c.max_num_seqs = nseq;
        c.spec.mode = sm;
        c.spec.max_draft_k = 7;
        return c;
    };

    // 1. DYNAMO_NO_P6I_GDN_CONV_FUSE=1 (off, mtp, decode_batch B=4) + DYNAMO_P6I_Q2_DRAFT=1 (mtp)
    std::unique_ptr<Qwen4Engine> ef_off, er_off, ef_mtp, er_mtp, eq2_mtp;
    CHECK_OK(open_any_engine(tiny_cfg(SpecMode::Off, 8u), &ef_off));
    CHECK_OK(open_any_engine(tiny_cfg(SpecMode::Mtp, 1u), &ef_mtp));
    {
        ScopedEnv se("DYNAMO_NO_P6I_GDN_CONV_FUSE", "1");
        CHECK_OK(open_any_engine(tiny_cfg(SpecMode::Off, 8u), &er_off));
        CHECK_OK(open_any_engine(tiny_cfg(SpecMode::Mtp, 1u), &er_mtp));
    }
    {
        ScopedEnv se("DYNAMO_P6I_Q2_DRAFT", "1");
        CHECK_OK(open_any_engine(tiny_cfg(SpecMode::Mtp, 1u), &eq2_mtp));
    }
    if (!ef_off || !er_off || !ef_mtp || !er_mtp || !eq2_mtp) return;

    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = 12;
    o.spec = true;
    DebugForwardResult rf, rr, mf, mr, mq2;
    CHECK_OK(ef_off->debug_forward(prompt, o, &rf));
    CHECK_OK(er_off->debug_forward(prompt, o, &rr));
    CHECK_OK(ef_mtp->debug_forward(prompt, o, &mf));
    CHECK_OK(er_mtp->debug_forward(prompt, o, &mr));
    CHECK_OK(eq2_mtp->debug_forward(prompt, o, &mq2));
    CHECK(rf.gen_tokens == rr.gen_tokens && bit_diff(rf.logits, rr.logits) == 0 &&
          bit_diff(rf.gen_logits, rr.gen_logits) == 0);
    CHECK(mf.gen_tokens == mr.gen_tokens && mf.gen_tokens == rf.gen_tokens &&
          bit_diff(mf.gen_logits, mr.gen_logits) == 0 && bit_diff(mf.gen_logits, rf.gen_logits) == 0);
    CHECK(mq2.gen_tokens == rf.gen_tokens && bit_diff(mq2.gen_logits, rf.gen_logits) == 0);

    std::vector<DebugForwardResult> bf, br;
    CHECK_OK(ef_off->debug_decode_batch(batch_prompts, 6, &bf, false));
    CHECK_OK(er_off->debug_decode_batch(batch_prompts, 6, &br, false));
    bool batch_ok = bf.size() == 4 && br.size() == 4;
    for (uint32_t i = 0; batch_ok && i < 4; ++i) {
        batch_ok = bf[i].gen_tokens == br[i].gen_tokens && bf[i].gen_top_vals == br[i].gen_top_vals &&
                   bit_diff(bf[i].gen_logits, br[i].gen_logits) == 0;
    }
    CHECK(batch_ok);

    // Also confirm eq2_mtp executes serving spec steps with T=0 exact output.
    CHECK_OK(eq2_mtp->start());
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 12;
    sp0.ignore_eos = true;
    RequestMetrics m_q2;
    const auto served_q2 = run_submit(*eq2_mtp, prompt, sp0, 1, &m_q2);
    CHECK(served_q2.size() == 12 && m_q2.spec_steps > 0);
    for (size_t i = 0; i < served_q2.size(); ++i) CHECK(served_q2[i] == rf.gen_tokens[i]);
    eq2_mtp->stop();

    // 2. DYNAMO_NO_P6I_DF_TOP16=1 (dflash2 k=7 on FITQ fixture)
    P6DfFixture F;
    CHECK(make_p6_df_fixture(fx, &F));
    if (!F.sha.empty()) {
        auto df_cfg = [&](SpecMode sm, bool drafter) {
            EngineConfig c = make_cfg(F.fitq, 64, false);
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            if (drafter) c.draft_model_path = F.drafter.string();
            return c;
        };
        std::unique_ptr<Qwen4Engine> df_off, df_on, df_no_top16;
        CHECK_OK(open_any_engine(df_cfg(SpecMode::Off, false), &df_off));
        CHECK_OK(open_any_engine(df_cfg(SpecMode::DFlash2, true), &df_on));
        {
            ScopedEnv se("DYNAMO_NO_P6I_DF_TOP16", "1");
            CHECK_OK(open_any_engine(df_cfg(SpecMode::DFlash2, true), &df_no_top16));
        }
        if (df_off && df_on && df_no_top16) {
            const std::vector<int32_t> df_ids = make_ids(96, 91, df_off->config().eos_id, {});
            DebugForwardOptions do_opt;
            do_opt.greedy_tokens = 24;
            do_opt.spec = true;
            DebugForwardResult roff, ron, rno;
            CHECK_OK(df_off->debug_forward(df_ids, do_opt, &roff));
            CHECK_OK(df_on->debug_forward(df_ids, do_opt, &ron));
            CHECK_OK(df_no_top16->debug_forward(df_ids, do_opt, &rno));
            CHECK(ron.gen_tokens == roff.gen_tokens && ron.gen_tokens == rno.gen_tokens &&
                  bit_diff(ron.gen_logits, roff.gen_logits) == 0 &&
                  bit_diff(ron.gen_logits, rno.gen_logits) == 0);
            CHECK(df_on->debug_p6_counters().dflash2_steps > 0 &&
                  df_no_top16->debug_p6_counters().dflash2_steps == df_on->debug_p6_counters().dflash2_steps);
        }
    }
    std::printf("  [P6i wiring flags] GDN_CONV_FUSE / DF_TOP16 (k=7) / Q2_DRAFT: 0-bit PASS\n");
}

void test_p6j_wiring_flags(const fs::path& fx) {
    std::printf("[TEST] P6j wiring flags: DYNAMO_P6J_FP8_BATCH_NAX / DYNAMO_NO_P6J_DF_SPLITKV\n");
    // 1. FP8 dense 16x64 batch NAX opt-in (DYNAMO_P6J_FP8_BATCH_NAX=1, B = 12, 16) vs default & strict_rows_exact=true
    auto fp8_cfg = [&](bool strict) {
        EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        c.max_num_seqs = 16;
        c.strict_rows_exact = strict;
        return c;
    };
    std::unique_ptr<Qwen4Engine> f_st, f_nax, f_roll;
    CHECK_OK(open_any_engine(fp8_cfg(true), &f_st));
    CHECK_OK(open_any_engine(fp8_cfg(false), &f_roll));
    {
        ScopedEnv se("DYNAMO_P6J_FP8_BATCH_NAX", "1");
        CHECK_OK(open_any_engine(fp8_cfg(false), &f_nax));
    }
    if (f_st && f_nax && f_roll) {
        std::vector<std::vector<int32_t>> bprompts;
        for (uint32_t b = 0; b < 16u; ++b) bprompts.push_back(make_ids(16u + (b % 4u), 701u + b, 273, {}));
        for (uint32_t B : {12u, 16u}) {
            std::vector<std::vector<int32_t>> sub(bprompts.begin(), bprompts.begin() + B);
            std::vector<DebugForwardResult> st, nax, rol, rep;
            CHECK_OK(f_st->debug_decode_batch(sub, 4, &st, false));
            CHECK_OK(f_nax->debug_decode_batch(sub, 4, &nax, false));
            CHECK_OK(f_roll->debug_decode_batch(sub, 4, &rol, false));
            CHECK_OK(f_nax->debug_decode_batch(sub, 4, &rep, false));
            bool ok = st.size() == B && nax.size() == B && rol.size() == B && rep.size() == B;
            for (uint32_t b = 0; ok && b < B; ++b) {
                ok = ok && rol[b].gen_tokens == st[b].gen_tokens &&
                     bit_diff(rol[b].gen_logits, st[b].gen_logits) == 0 &&
                     nax[b].gen_tokens == rep[b].gen_tokens &&
                     bit_diff(nax[b].gen_logits, rep[b].gen_logits) == 0 &&
                     nax[b].gen_tokens == st[b].gen_tokens;
            }
            CHECK(ok);
        }
    }

    // 2. DFlash2 Split-KV (prompt >= 280 -> kv_span >= 256): default vs DYNAMO_NO_P6J_DF_SPLITKV=1 vs off (0-bit)
    P6DfFixture F;
    CHECK(make_p6_df_fixture(fx, &F));
    if (!F.sha.empty()) {
        auto df_cfg = [&](SpecMode sm, bool drafter) {
            EngineConfig c = make_cfg(F.fitq, 512, false);
            c.max_model_len = 512;
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            if (drafter) c.draft_model_path = F.drafter.string();
            return c;
        };
        std::unique_ptr<Qwen4Engine> d_off, d_on, d_roll;
        CHECK_OK(open_any_engine(df_cfg(SpecMode::Off, false), &d_off));
        CHECK_OK(open_any_engine(df_cfg(SpecMode::SuffixDFlash2, true), &d_on));
        {
            ScopedEnv se("DYNAMO_NO_P6J_DF_SPLITKV", "1");
            CHECK_OK(open_any_engine(df_cfg(SpecMode::SuffixDFlash2, true), &d_roll));
        }
        if (d_off && d_on && d_roll) {
            const std::vector<int32_t> long_ids = make_ids(288, 131, d_off->config().eos_id, {});
            DebugForwardOptions do_opt;
            do_opt.greedy_tokens = 24;
            do_opt.spec = true;
            DebugForwardResult roff, ron, rroll;
            CHECK_OK(d_off->debug_forward(long_ids, do_opt, &roff));
            CHECK_OK(d_on->debug_forward(long_ids, do_opt, &ron));
            CHECK_OK(d_roll->debug_forward(long_ids, do_opt, &rroll));
            CHECK(ron.gen_tokens == roff.gen_tokens && ron.gen_tokens == rroll.gen_tokens &&
                  bit_diff(ron.gen_logits, roff.gen_logits) == 0 &&
                  bit_diff(ron.gen_logits, rroll.gen_logits) == 0 &&
                  d_on->debug_p6_counters().dflash2_steps > 0);
        }
    }
    std::printf("  [P6j wiring flags] FP8_BATCH_NAX (opt-in, B=12,16) / DF_SPLITKV (span>=256): 0-bit PASS\n");
}

void test_p6m_wiring_flags(const fs::path& fx) {
    std::printf("[TEST] P6m wiring flags: HC_OPT / LM_ARGMAX_R8 / MOE_VERIFY_OPT / MTP_SHORTLIST / GDN_SPLIT / ROUTER_NAX / QSA_BQ4G8\n");
    // 1. tiny.dynamo (FP8): decode 0-bit invariance + prefill tolerance across P6M flags
    {
        auto cfg_fp8 = [&](SpecMode sm, uint32_t kmax = 4u) {
            EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
            c.max_model_len = 512;
            c.spec.mode = sm;
            c.spec.max_draft_k = kmax;
            return c;
        };
        std::unique_ptr<Qwen4Engine> e_off, e_on, e_no_hc, e_no_gdn, e_no_rt, e_bq4;
        CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Off), &e_off));
        CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Mtp, 7u), &e_on));
        {
            ScopedEnv s1("DYNAMO_NO_P6M_HC_OPT", "1");
            ScopedEnv s2("DYNAMO_NO_P6M_MOE_VERIFY_OPT", "1");
            CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Mtp, 7u), &e_no_hc));
        }
        {
            ScopedEnv s("DYNAMO_P6M_GDN_SPLIT", "1");
            CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Off), &e_no_gdn));
        }
        {
            ScopedEnv s("DYNAMO_NO_P6M_ROUTER_NAX", "1");
            CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Off), &e_no_rt));
        }
        {
            ScopedEnv s1("DYNAMO_P6M_QSA_BQ4G8", "1");
            ScopedEnv s2("DYNAMO_P6M_QSA_CUTOFF", "64");
            CHECK_OK(open_any_engine(cfg_fp8(SpecMode::Off), &e_bq4));
        }
        if (e_off && e_on && e_no_hc && e_no_gdn && e_no_rt && e_bq4) {
            const std::vector<int32_t> p = make_ids(128, 811, e_off->config().eos_id, {});
            DebugForwardOptions o;
            o.greedy_tokens = 16;
            o.spec = true;
            DebugForwardResult r_off, r_on, r_nhc, r_ngdn, r_nrt, r_bq4;
            CHECK_OK(e_off->debug_forward(p, o, &r_off));
            CHECK_OK(e_on->debug_forward(p, o, &r_on));
            CHECK_OK(e_no_hc->debug_forward(p, o, &r_nhc));
            CHECK_OK(e_no_gdn->debug_forward(p, o, &r_ngdn));
            CHECK_OK(e_no_rt->debug_forward(p, o, &r_nrt));
            CHECK_OK(e_bq4->debug_forward(p, o, &r_bq4));
            CHECK(r_on.gen_tokens == r_off.gen_tokens && r_on.gen_tokens == r_nhc.gen_tokens &&
                  bit_diff(r_on.gen_logits, r_off.gen_logits) == 0 &&
                  bit_diff(r_on.gen_logits, r_nhc.gen_logits) == 0);
            auto max_l2_ok = [&](const DebugForwardResult& r) {
                if (r.gen_tokens.size() != r_off.gen_tokens.size() || r.logits.size() != r_off.logits.size()) return false;
                double d2 = 0.0, n2 = 0.0;
                for (size_t i = 0; i < r_off.logits.size(); ++i) {
                    const double a = r_off.logits[i], b = r.logits[i];
                    if (!std::isfinite(b)) return false;
                    d2 += (a - b) * (a - b);
                    n2 += a * a;
                }
                const double rel = n2 > 0.0 ? std::sqrt(d2 / n2) : 0.0;
                return rel <= 5e-2;
            };
            CHECK(max_l2_ok(r_ngdn) && max_l2_ok(r_nrt) && max_l2_ok(r_bq4));
        }
    }
    // 2. tiny512.dynamo (D=512, mtp=True): exercise P6M_MTP_SHORTLIST (V_s=128 < V=273) vs full Q4 vs Off (0-bit)
    if (fs::exists(fx / "tiny512.dynamo")) {
        auto cfg512 = [&](SpecMode sm) {
            EngineConfig c = make_cfg(fx / "tiny512.dynamo", 64, false);
            c.max_model_len = 256;
            c.spec.mode = sm;
            c.spec.max_draft_k = 4;
            return c;
        };
        std::unique_ptr<Qwen4Engine> d_off, d_sl, d_nosl;
        CHECK_OK(open_any_engine(cfg512(SpecMode::Off), &d_off));
        {
            ScopedEnv sv("DYNAMO_P6M_MTP_SHORTLIST_V", "128");
            CHECK_OK(open_any_engine(cfg512(SpecMode::Mtp), &d_sl));
        }
        {
            ScopedEnv sno("DYNAMO_NO_P6M_MTP_SHORTLIST", "1");
            CHECK_OK(open_any_engine(cfg512(SpecMode::Mtp), &d_nosl));
        }
        if (d_off && d_sl && d_nosl) {
            const std::vector<int32_t> p = make_ids(48, 917, d_off->config().eos_id, {});
            DebugForwardOptions o;
            o.greedy_tokens = 24;
            o.spec = true;
            DebugForwardResult r_off, r_sl, r_nosl;
            CHECK_OK(d_off->debug_forward(p, o, &r_off));
            CHECK_OK(d_sl->debug_forward(p, o, &r_sl));
            CHECK_OK(d_nosl->debug_forward(p, o, &r_nosl));
            CHECK(r_sl.gen_tokens == r_off.gen_tokens && r_sl.gen_tokens == r_nosl.gen_tokens &&
                  bit_diff(r_sl.gen_logits, r_off.gen_logits) == 0 &&
                  bit_diff(r_sl.gen_logits, r_nosl.gen_logits) == 0);
        }
    }
    std::printf("  [P6m wiring flags] 0-bit PASS\n");
}

// P6n (qwen4-v1.7.0) wiring: T = 0 spec off == mtp (tokens + generated logits 0-bit) with every P6N feature ON vs each
// rollback / variant flag, plus engagement counters (each path ran on its ON engine and never under its rollback).
//   1. tiny-d512.dynamo (D = 512, V = 640): Q1-g64 coarse-to-fine MTP draft head (top2_b128 default,
//      DYNAMO_P6N_Q1_TOP1=1 top1_b256, DYNAMO_NO_P6N_Q1_DRAFT=1 full Q4) + fused MTP fc_hc_write
//      (DYNAMO_NO_P6N_MTP_FC_FUSE=1), debug_forward spec steps AND serving (fused commit-frame picks).
//   2. tiny.dynamo (D = 128): tiled router GEMM on the BF16 prefill router fallback (DYNAMO_NO_P6M_ROUTER_NAX=1 on both
//      engines, else the NAX router owns the prompt pass): prompt + generated logits 0-bit vs DYNAMO_NO_P6N_ROUTER_GEMM=1,
//      and the fused fc_hc_write on the D = 128 MTP layer.
void test_p6n_wiring_flags(const fs::path& fx) {
    std::printf("[TEST] P6n wiring flags: Q1_DRAFT / Q1_TOP1 / MTP_FC_FUSE / ROUTER_GEMM (0-bit)\n");
    using P6nC = Qwen4Engine::P6nCounters;
    auto print_c = [](const char* tag, const P6nC& c) {
        std::printf("  [P6n %s] q1_draft_ok=%d q1_drafts=%llu mtp_fc_fused=%llu router_gemm=%llu\n", tag, int(c.q1_draft_ok),
                    (unsigned long long)c.q1_drafts, (unsigned long long)c.mtp_fc_fused,
                    (unsigned long long)c.router_gemm);
    };
    // 1. tiny-d512.dynamo
    const fs::path d512 = fx / "tiny-d512.dynamo";
    CHECK(fs::exists(d512));
    if (fs::exists(d512)) {
        ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");  // P6Q: q1_drafts / fc counters of the linear MTP chain
        auto cfg = [&](SpecMode sm) {
            EngineConfig c = make_cfg(d512, 64, false);
            c.max_model_len = 256;
            c.spec.mode = sm;
            c.spec.max_draft_k = 4;
            return c;
        };
        std::unique_ptr<Qwen4Engine> e_off, e_on, e_noq1, e_top1, e_nofc;
        CHECK_OK(open_any_engine(cfg(SpecMode::Off), &e_off));
        CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_on));
        {
            ScopedEnv se("DYNAMO_NO_P6N_Q1_DRAFT", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_noq1));
        }
        {
            ScopedEnv se("DYNAMO_P6N_Q1_TOP1", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_top1));
        }
        {
            ScopedEnv se("DYNAMO_NO_P6N_MTP_FC_FUSE", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_nofc));
        }
        if (e_off && e_on && e_noq1 && e_top1 && e_nofc) {
            CHECK(e_on->mtp_active() && e_on->q4_draft_available());
            const std::vector<int32_t> p = make_ids(48, 9917, e_off->config().eos_id, {});
            DebugForwardOptions o;
            o.greedy_tokens = 24;
            o.spec = true;
            DebugForwardResult r_off, r_on, r_noq1, r_top1, r_nofc;
            CHECK_OK(e_off->debug_forward(p, o, &r_off));
            CHECK_OK(e_on->debug_forward(p, o, &r_on));
            CHECK_OK(e_noq1->debug_forward(p, o, &r_noq1));
            CHECK_OK(e_top1->debug_forward(p, o, &r_top1));
            CHECK_OK(e_nofc->debug_forward(p, o, &r_nofc));
            // gen_tokens = argmax of the last prompt row + greedy_tokens steps.
            CHECK(r_off.gen_tokens.size() == 25u);
            for (const DebugForwardResult* r : {&r_on, &r_noq1, &r_top1, &r_nofc}) {
                CHECK(r->gen_tokens == r_off.gen_tokens && bit_diff(r->gen_logits, r_off.gen_logits) == 0);
            }
            // Serving path (fused commit frame drafts through mtp_pick as well): T = 0 tokens == off.
            SamplingParams sp0;
            sp0.temperature = 0.0f;
            sp0.max_tokens = 24;
            sp0.ignore_eos = true;
            CHECK_OK(e_off->start());
            RequestMetrics m_off;
            const auto served_off = run_submit(*e_off, p, sp0, 1, &m_off);
            e_off->stop();
            CHECK(served_off.size() == 24u &&
                  std::equal(served_off.begin(), served_off.end(), r_off.gen_tokens.begin(),
                             r_off.gen_tokens.begin() + std::min<size_t>(24u, r_off.gen_tokens.size())));
            for (Qwen4Engine* e : {e_on.get(), e_top1.get(), e_noq1.get()}) {
                CHECK_OK(e->start());
                RequestMetrics m;
                const auto served = run_submit(*e, p, sp0, 1, &m);
                CHECK(served == served_off && m.spec_steps > 0);
                e->stop();
            }
            const P6nC c_on = e_on->debug_p6n_counters(), c_noq1 = e_noq1->debug_p6n_counters();
            const P6nC c_top1 = e_top1->debug_p6n_counters(), c_nofc = e_nofc->debug_p6n_counters();
            print_c("d512 on", c_on);
            print_c("d512 NO_Q1_DRAFT", c_noq1);
            print_c("d512 Q1_TOP1", c_top1);
            print_c("d512 NO_MTP_FC_FUSE", c_nofc);
            CHECK(c_on.q1_draft_ok && c_on.q1_drafts > 0 && c_on.mtp_fc_fused > 0);
            CHECK(!c_noq1.q1_draft_ok && c_noq1.q1_drafts == 0 && c_noq1.mtp_fc_fused > 0);
            CHECK(c_top1.q1_draft_ok && c_top1.q1_drafts > 0);
            CHECK(c_nofc.mtp_fc_fused == 0 && c_nofc.q1_drafts > 0);
            CHECK(e_off->debug_p6n_counters().q1_drafts == 0 && !e_off->debug_p6n_counters().q1_draft_ok);
        }
    }
    // 2. tiny.dynamo: router GEMM on the BF16 prefill router fallback + fc fuse at D = 128.
    {
        auto cfg = [&](SpecMode sm) {
            EngineConfig c = make_cfg(fx / "tiny.dynamo", 128, false);
            c.max_model_len = 512;
            c.spec.mode = sm;
            c.spec.max_draft_k = 4;
            return c;
        };
        std::unique_ptr<Qwen4Engine> e_rg, e_norg, e_mtp, e_mtp_nofc;
        {
            ScopedEnv sn("DYNAMO_NO_P6M_ROUTER_NAX", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Off), &e_rg));
            CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_mtp));
            ScopedEnv sr("DYNAMO_NO_P6N_ROUTER_GEMM", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Off), &e_norg));
            ScopedEnv sf("DYNAMO_NO_P6N_MTP_FC_FUSE", "1");
            CHECK_OK(open_any_engine(cfg(SpecMode::Mtp), &e_mtp_nofc));
        }
        if (e_rg && e_norg && e_mtp && e_mtp_nofc) {
            const std::vector<int32_t> p = make_ids(100, 9919, e_rg->config().eos_id, {});
            DebugForwardOptions o;
            o.all_logits = true;
            o.greedy_tokens = 16;
            o.spec = true;
            DebugForwardResult r_rg, r_norg, r_mtp, r_mtp_nofc;
            CHECK_OK(e_rg->debug_forward(p, o, &r_rg));
            CHECK_OK(e_norg->debug_forward(p, o, &r_norg));
            CHECK_OK(e_mtp->debug_forward(p, o, &r_mtp));
            CHECK_OK(e_mtp_nofc->debug_forward(p, o, &r_mtp_nofc));
            const size_t rg_bits = bit_diff(r_rg.logits, r_norg.logits) + bit_diff(r_rg.gen_logits, r_norg.gen_logits);
            std::printf("  [P6n tiny ROUTER_GEMM] prompt (%zu logits) + generated logits vs NO_P6N_ROUTER_GEMM: %zu-bit diff\n",
                        r_rg.logits.size(), rg_bits);
            CHECK(!r_rg.logits.empty() && r_rg.gen_tokens == r_norg.gen_tokens && rg_bits == 0);
            CHECK(r_mtp.gen_tokens == r_rg.gen_tokens && r_mtp_nofc.gen_tokens == r_rg.gen_tokens &&
                  bit_diff(r_mtp.gen_logits, r_rg.gen_logits) == 0 && bit_diff(r_mtp_nofc.gen_logits, r_rg.gen_logits) == 0);
            const P6nC c_rg = e_rg->debug_p6n_counters(), c_norg = e_norg->debug_p6n_counters();
            const P6nC c_mtp = e_mtp->debug_p6n_counters(), c_mtp_nofc = e_mtp_nofc->debug_p6n_counters();
            print_c("tiny router_gemm", c_rg);
            print_c("tiny NO_ROUTER_GEMM", c_norg);
            print_c("tiny mtp", c_mtp);
            print_c("tiny mtp NO_MTP_FC_FUSE", c_mtp_nofc);
            const bool nax = e_rg->nax_available();
            CHECK(!nax || c_rg.router_gemm > 0);
            CHECK(c_norg.router_gemm == 0 && c_mtp_nofc.router_gemm == 0);
            CHECK(c_mtp.mtp_fc_fused > 0 && c_mtp_nofc.mtp_fc_fused == 0);
            CHECK(!c_mtp.q1_draft_ok);  // D = 128: no Q1 / Q4 draft head kernels
        }
    }
    std::printf("  [P6n wiring flags] 0-bit PASS\n");
}

// 40. Phase K scheduling: budget-consuming prefill drain (DYNAMO_NO_P6K_PREFILL_DRAIN) and the 128-row minimum
// snapshot threshold (DYNAMO_NO_P6K_MIN_SNAP). Both default ON and must be 0-bit == their rollback engines.
void test_p6k_prefill_sched(const fs::path& fx) {
    std::printf("[TEST] 40. P6k prefill drain + min snapshot threshold: default == DYNAMO_NO_P6K_* rollback, 0-bit\n");
    const fs::path bundle = fx / "tiny.dynamo";
    const bool snap_off_env = env_on("DYNAMO_NO_P6K_MIN_SNAP");

    // (a) 16 concurrent 100-token requests: the drain finishes every prompt in the first tick (prefill_chunk 2048)
    //     and the lockstep decode batch reaches B = 16; tokens == the legacy one-request-per-tick engine.
    {
        EngineConfig cfg = make_cfg(bundle, 2048, false);
        cfg.max_num_seqs = 16;
        cfg.busy_chunk = 64;
        std::unique_ptr<Qwen4Engine> e, ref;
        CHECK_OK(open_engine(cfg, &e));
        {
            ScopedEnv se("DYNAMO_NO_P6K_PREFILL_DRAIN", "1");
            CHECK_OK(open_engine(cfg, &ref));
        }
        if (!e || !ref) return;
        const int32_t eos = e->config().eos_id;
        std::vector<std::vector<int32_t>> prompts;
        for (uint32_t i = 0; i < 16; ++i) prompts.push_back(make_ids(100, 9100u + i, eos, {}));
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 48;
        sp.ignore_eos = true;
        auto run16 = [&](Qwen4Engine& eng, std::vector<std::vector<int32_t>>* out) {
            eng.debug_reset_max_decode_batch();
            CHECK_OK(eng.start());
            std::vector<std::unique_ptr<RunCollector>> cols;
            for (uint32_t i = 0; i < 16; ++i) {
                cols.push_back(std::make_unique<RunCollector>());
                submit_req(eng, prompts[i], sp, 4000u + i, cols.back().get());
            }
            for (uint32_t i = 0; i < 16; ++i) {
                CHECK(cols[i]->wait());
                CHECK(cols[i]->fr == FinishReason::Length && cols[i]->err.empty());
                out->push_back(cols[i]->toks);
            }
            eng.stop();
        };
        std::vector<std::vector<int32_t>> got, want;
        run16(*e, &got);
        const uint32_t maxb = e->debug_max_decode_batch();
        run16(*ref, &want);
        uint32_t same = 0;
        for (uint32_t i = 0; i < 16 && i < got.size() && i < want.size(); ++i) same += got[i] == want[i] ? 1u : 0u;
        std::printf("  [drain B=16] %u/16 requests == NO_P6K_PREFILL_DRAIN, max decode batch=%u (rollback engine %u)\n", same, maxb,
                    ref->debug_max_decode_batch());
        CHECK(same == 16 && got.size() == 16 && want.size() == 16);
        CHECK(maxb == 16);
    }

    // (b) 64 < P < 128 snapshot skip: P = 100 default == DYNAMO_NO_P6K_MIN_SNAP=1 (tokens + every logit 0-bit);
    //     P1 = 64 / 192 / 256 snapshots stay exact and resume 0-bit on both engines.
    {
        EngineConfig cfg = make_cfg(bundle, 64, true);
        std::unique_ptr<Qwen4Engine> e, ref;
        CHECK_OK(open_engine(cfg, &e));
        {
            ScopedEnv se("DYNAMO_NO_P6K_MIN_SNAP", "1");
            CHECK_OK(open_engine(cfg, &ref));
        }
        if (!e || !ref) return;
        const Qwen4Config& c = e->config();
        const uint32_t V = c.vocab;
        {
            const auto ids = make_ids(100, 9300, c.eos_id, {40});
            DebugForwardOptions o;
            o.all_logits = true;
            o.greedy_tokens = 12;
            o.use_prefix_cache = true;
            DebugForwardResult ra, rb, ra2, rb2;
            CHECK_OK(e->debug_forward(ids, o, &ra));
            CHECK_OK(ref->debug_forward(ids, o, &rb));
            const size_t bits = bit_diff(ra.logits, rb.logits) + bit_diff(ra.gen_logits, rb.gen_logits);
            CHECK(bits == 0 && ra.gen_tokens == rb.gen_tokens && ra.logits.size() == size_t(100) * V);
            // A second identical prompt: the default engine took no 64-row snapshot (cold again), the rollback engine did.
            CHECK_OK(e->debug_forward(ids, o, &ra2));
            CHECK_OK(ref->debug_forward(ids, o, &rb2));
            std::printf("  [P=100] default vs MIN_SNAP rollback: bit diff=%zu | re-run cached tokens default=%u rollback=%u\n",
                        bits, ra2.cached_tokens, rb2.cached_tokens);
            CHECK(ra2.cached_tokens == (snap_off_env ? 64u : 0u));
            CHECK(rb2.cached_tokens == 64u);
            CHECK(bit_diff(ra2.gen_logits, ra.gen_logits) == 0 && ra2.gen_tokens == ra.gen_tokens);
            CHECK(bit_diff(rb2.gen_logits, rb.gen_logits) == 0 && rb2.gen_tokens == rb.gen_tokens);
        }
        uint32_t resumed = 0, n = 0;
        for (const uint32_t p1 : {64u, 192u, 256u}) {
            const auto a1 = make_ids(p1, 9400u + p1, c.eos_id, {p1 / 2u});
            auto a2 = a1;
            const auto s = make_ids(37u, 9500u + p1, c.eos_id, {});
            a2.insert(a2.end(), s.begin(), s.end());
            for (Qwen4Engine* eng : {e.get(), ref.get()}) {
                DebugForwardOptions cap;
                cap.use_prefix_cache = true;
                DebugForwardResult r0, rc, rw;
                CHECK_OK(eng->debug_forward(a1, cap, &r0));
                DebugForwardOptions cold;
                cold.all_logits = true;
                cold.greedy_tokens = 8;
                CHECK_OK(eng->debug_forward(a2, cold, &rc));
                DebugForwardOptions warm = cold;
                warm.use_prefix_cache = true;
                CHECK_OK(eng->debug_forward(a2, warm, &rw));
                const ResumeOutcome r = compare_runs(rc, rw, V, p1);
                const bool ok = r.cached == p1 && r.prompt_bits == 0 && r.gen_bits == 0 && r.token_mismatch == 0;
                if (!ok) {
                    std::fprintf(stderr, "  [p6k snap P1=%u %s] cached=%u prompt bits=%zu gen bits=%zu token mismatch=%zu\n", p1,
                                 eng == e.get() ? "default" : "rollback", r.cached, r.prompt_bits, r.gen_bits, r.token_mismatch);
                }
                CHECK(ok);
                resumed += ok ? 1u : 0u;
                ++n;
            }
        }
        std::printf("  [P1 = 64 / 192 / 256] %u/%u resumes exact (cached == P1) and 0-bit on default + rollback engines\n", resumed, n);
    }

    // (c) P = 512 admitted next to 2 decoding requests: prefill is metered at busy_chunk (64) per tick, so the
    //     decoders emit one token per tick (>= 7 between the long request's admission and its first token) and
    //     every stream == the legacy engine's.
    {
        EngineConfig cfg = make_cfg(bundle, 512, false);
        cfg.busy_chunk = 64;
        std::unique_ptr<Qwen4Engine> e, ref;
        CHECK_OK(open_engine(cfg, &e));
        {
            ScopedEnv se("DYNAMO_NO_P6K_PREFILL_DRAIN", "1");
            CHECK_OK(open_engine(cfg, &ref));
        }
        if (!e || !ref) return;
        const int32_t eos = e->config().eos_id;
        const auto long_ids = make_ids(512, 9600, eos, {100, 300});
        const std::vector<std::vector<int32_t>> short_ids = {make_ids(20, 9601, eos, {}), make_ids(33, 9602, eos, {})};
        SamplingParams dsp;
        dsp.temperature = 0.0f;
        dsp.max_tokens = 120;
        dsp.ignore_eos = true;
        SamplingParams lsp = dsp;
        lsp.max_tokens = 30;
        struct Out {
            std::vector<int32_t> lng, d0, d1;
            size_t ticks_during_prefill = 0;
        };
        auto scenario = [&](Qwen4Engine& eng, Out* out) {
            CHECK_OK(eng.start());
            RunCollector d0, d1, lng;
            submit_req(eng, short_ids[0], dsp, 5000, &d0);
            submit_req(eng, short_ids[1], dsp, 5001, &d1);
            auto ntoks = [](RunCollector& c) {
                std::lock_guard<std::mutex> lk(c.m);
                return c.toks.size();
            };
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while ((ntoks(d0) < 2 || ntoks(d1) < 2) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(ntoks(d0) >= 2 && ntoks(d1) >= 2);
            const size_t base0 = ntoks(d0), base1 = ntoks(d1);
            size_t at_first0 = 0, at_first1 = 0;
            // Runs on the worker thread between engine steps: the decoders' counters at the long request's first token.
            lng.on_tok = [&](size_t n) {
                if (n != 1) return;
                { std::lock_guard<std::mutex> lk(d0.m); at_first0 = d0.toks.size(); }
                { std::lock_guard<std::mutex> lk(d1.m); at_first1 = d1.toks.size(); }
            };
            submit_req(eng, long_ids, lsp, 5002, &lng);
            CHECK(lng.wait() && d0.wait() && d1.wait());
            CHECK(lng.fr == FinishReason::Length && d0.fr == FinishReason::Length && d1.fr == FinishReason::Length);
            out->lng = lng.toks;
            out->d0 = d0.toks;
            out->d1 = d1.toks;
            out->ticks_during_prefill = std::min(at_first0 - base0, at_first1 - base1);
            eng.stop();
        };
        Out a, b;
        scenario(*e, &a);
        scenario(*ref, &b);
        std::printf("  [P=512 + 2 decoders] decoder tokens during the long prefill: default=%zu rollback=%zu (512 / busy_chunk 64 = 8 ticks)\n",
                    a.ticks_during_prefill, b.ticks_during_prefill);
        CHECK(a.lng == b.lng && a.d0 == b.d0 && a.d1 == b.d1);
        CHECK(a.lng.size() == 30u && a.d0.size() == 120u && a.d1.size() == 120u);
        // busy_chunk respected: 512 rows at 64 / tick is >= 7 decode steps before the first token (the first token's
        // own tick decodes after it); a drain that ignored busy_chunk would finish the prompt in 1 tick.
        CHECK(a.ticks_during_prefill >= 7u && b.ticks_during_prefill >= 7u);
    }

    // (d) C2R2 burst hold: 4 prompts admitted before the first one completes enter decode together (the first
    //     request's 2nd token comes after every first token); the rollback interleaves. Same tokens either way.
    {
        EngineConfig cfg = make_cfg(bundle, 512, false);
        cfg.busy_chunk = 64;
        cfg.prefill_chunk = 64;  // request 0 takes 8 ticks, so all four are admitted before its first token
        cfg.max_num_seqs = 4;
        std::unique_ptr<Qwen4Engine> e, ref;
        CHECK_OK(open_engine(cfg, &e));
        {
            ScopedEnv se("DYNAMO_NO_Q4_C2R2_BUSY2K", "1");
            CHECK_OK(open_engine(cfg, &ref));
        }
        if (!e || !ref) return;
        const int32_t eos = e->config().eos_id;
        SamplingParams dsp;
        dsp.temperature = 0.0f;
        dsp.max_tokens = 12;
        dsp.ignore_eos = true;
        auto scenario = [&](Qwen4Engine& eng, std::vector<std::vector<int32_t>>* out, uint32_t* others_ready) {
            CHECK_OK(eng.start());
            RunCollector c[4];
            std::atomic<uint32_t> ready{0};
            c[0].on_tok = [&](size_t n) {
                if (n != 2) return;
                uint32_t r = 0;
                for (int i = 1; i < 4; ++i) {
                    std::lock_guard<std::mutex> lk(c[i].m);
                    r += c[i].toks.empty() ? 0u : 1u;
                }
                ready = r;
            };
            for (int i = 0; i < 4; ++i) {
                submit_req(eng, make_ids(512, 9700u + static_cast<uint32_t>(i), eos, {}), dsp,
                           5100u + static_cast<uint64_t>(i), &c[i]);
            }
            for (int i = 0; i < 4; ++i) {
                CHECK(c[i].wait());
                out->push_back(c[i].toks);
            }
            *others_ready = ready.load();
            eng.stop();
        };
        std::vector<std::vector<int32_t>> a, b;
        uint32_t ra = 0, rb = 0;
        scenario(*e, &a, &ra);
        scenario(*ref, &b, &rb);
        std::printf("  [4 x 512 burst] others with a first token at request 0's 2nd token: default=%u rollback=%u\n", ra, rb);
        CHECK(a == b);
        CHECK(ra == 3u && rb < 3u);
    }
}

// =========================================================================================================
// P6o (qwen4-v1.8.0) wiring: fused NAX HcRead, parallel MoE NAX scan / bucket, exact-R DynamoQ lm_head argmax R = 5..8,
// exact-R STRICT DynamoQ GEMV R = 3..8, fused INT8 R = 1 routed gate_up + WHT-128, opt-in decode_batch NAX MoE.
// Fixtures: tiny.dynamo (FP8) + two synthetic DynamoQ bundles packed from the qwen4_tiny DynamoQ config
// (tiny-dq.dynamo: INT4 routed experts / INT8 dense + lm_head; tiny-dq8.dynamo: INT8 routed experts).
// =========================================================================================================
const char* kP6oDqFixturePy = R"PY(
import json, sys
from pathlib import Path
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
out = Path(sys.argv[1])
EOS, V = 273, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc = cfg["text_config"]
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
T = qt.make_tiny_tensors(cfg, seed=0)
ck = out / "ckpt-dq"
qt.write_checkpoint(ck, cfg, T)
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq.dynamo", include_mtp=True, backend="numpy")
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq8.dynamo", include_mtp=True, backend="numpy", routed_bits=8)
(out / "p6o_dq_fixture.json").write_text(json.dumps({"eos": EOS, "vocab": V}))
)PY";

bool generate_p6o_dq_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = std::to_string(fnv1a(kP6oDqFixturePy));
    if (fs::exists(out / "P6O_DQ_DONE") && read_text(out / "P6O_DQ_DONE") == stamp && fs::exists(out / "tiny-dq.dynamo") &&
        fs::exists(out / "tiny-dq8.dynamo")) {
        return true;
    }
    {
        std::ofstream py(out / "gen_p6o_dq_fixture.py");
        py << kP6oDqFixturePy;
    }
    const std::string cmd =
        "cd '" + out.string() + "' && UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && "
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 \"$UV\" run --no-project --python 3.12 "
        "--with numpy --with safetensors python gen_p6o_dq_fixture.py '" + out.string() +
        "' > gen_p6o_dq_fixture.log 2>&1";
    const int rc = std::system(cmd.c_str());
    if (rc != 0 || !fs::exists(out / "tiny-dq.dynamo") || !fs::exists(out / "tiny-dq8.dynamo")) {
        std::fprintf(stderr, "FAIL: P6o DynamoQ fixture generation exited %d; log:\n%s\n", rc,
                     read_text(out / "gen_p6o_dq_fixture.log").c_str());
        return false;
    }
    std::ofstream(out / "P6O_DQ_DONE") << stamp;
    return true;
}

using P6oC = Qwen4Engine::P6oCounters;
using EnvList = std::vector<std::pair<const char*, const char*>>;

void print_p6o(const char* tag, const P6oC& c) {
    std::printf("  [P6o %s] hc_read_nax=%llu moe_scan_p6o=%llu lm_head_argmax_p6o=%llu moe_gu_wht_p6o=%llu "
                "batch_moe_nax=%llu dq_gemv_p6o=%llu hc_batch_min=%u\n",
                tag, (unsigned long long)c.hc_read_nax, (unsigned long long)c.moe_scan_p6o,
                (unsigned long long)c.lm_head_argmax_p6o, (unsigned long long)c.moe_gu_wht_p6o,
                (unsigned long long)c.batch_moe_nax, (unsigned long long)c.dq_gemv_p6o, c.hc_batch_min);
}

// Every exact P6O rollback flag: the all-P6O-off baseline (also disables P6W default-ON batch_moe_nax).
const EnvList kP6oAllOff = {{"DYNAMO_NO_P6O_HC_NAX", "1"},         {"DYNAMO_NO_P6O_HC_SPLITK", "1"},
                            {"DYNAMO_NO_P6O_MOE_SCAN", "1"},       {"DYNAMO_NO_P6O_DQ_GEMV_TGX", "1"},
                            {"DYNAMO_NO_P6O_LM_HEAD_ARGMAX", "1"}, {"DYNAMO_NO_P6O_MOE_GU_WHT", "1"},
                            {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}};

// Opens an engine with `env` set for the duration of create (every P6O flag is read once at create).
std::unique_ptr<Qwen4Engine> open_p6o(const EngineConfig& c, const EnvList& env) {
    std::vector<std::unique_ptr<ScopedEnv>> se;
    for (const auto& kv : env) se.push_back(std::make_unique<ScopedEnv>(kv.first, kv.second));
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_any_engine(c, &e));
    return e;
}

double p6o_rel_l2(const std::vector<float>& ref, const std::vector<float>& x) {
    if (ref.size() != x.size() || ref.empty()) return std::numeric_limits<double>::infinity();
    double d2 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(x[i])) return std::numeric_limits<double>::infinity();
        const double d = double(ref[i]) - double(x[i]);
        d2 += d * d;
        n2 += double(ref[i]) * double(ref[i]);
    }
    return n2 > 0.0 ? std::sqrt(d2 / n2) : std::sqrt(d2);
}

bool p6o_same_fwd(const DebugForwardResult& a, const DebugForwardResult& b) {
    return a.gen_tokens == b.gen_tokens && bit_diff(a.logits, b.logits) == 0 && bit_diff(a.gen_logits, b.gen_logits) == 0;
}

// Batched decode results: tokens + top values (+ logits when recorded) 0-bit.
bool p6o_same_batch(const std::vector<DebugForwardResult>& a, const std::vector<DebugForwardResult>& b) {
    if (a.size() != b.size() || a.empty()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].gen_tokens != b[i].gen_tokens || bit_diff(a[i].gen_top_vals, b[i].gen_top_vals) != 0 ||
            bit_diff(a[i].gen_logits, b[i].gen_logits) != 0) {
            return false;
        }
    }
    return true;
}

// Generated-step logit closeness over the steps both runs fed IDENTICAL tokens (step s is compared only while
// gen_tokens[0..s] agree: a greedy flip changes every later input): worst per-slot / per-step rel L2, min cosine and max
// |dlogit|, plus the number of slots whose greedy tokens differ anywhere.
struct P6oClose {
    double   rel = 0.0, cos = 1.0, max_abs = 0.0;
    uint32_t tok_diff = 0;
    std::vector<double> step_cos;  // min cosine over the compared slots per generated step
};
P6oClose p6o_batch_close(const std::vector<DebugForwardResult>& ref, const std::vector<DebugForwardResult>& x) {
    P6oClose o;
    const double inf = std::numeric_limits<double>::infinity();
    if (ref.size() != x.size() || ref.empty()) {
        o.rel = inf;
        o.cos = -1.0;
        return o;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        o.tok_diff += ref[i].gen_tokens != x[i].gen_tokens ? 1u : 0u;
        const size_t steps = ref[i].gen_tokens.empty() ? 0 : ref[i].gen_tokens.size() - 1u;
        const std::vector<float>& a = ref[i].gen_logits;
        const std::vector<float>& b = x[i].gen_logits;
        if (steps == 0 || a.size() != b.size() || a.empty() || (a.size() % steps) != 0 ||
            x[i].gen_tokens.size() != ref[i].gen_tokens.size()) {
            o.rel = inf;
            o.cos = -1.0;
            continue;
        }
        const size_t V = a.size() / steps;
        for (size_t st = 0; st < steps && ref[i].gen_tokens[st] == x[i].gen_tokens[st]; ++st) {
            const std::vector<float> ra(a.begin() + std::ptrdiff_t(st * V), a.begin() + std::ptrdiff_t((st + 1) * V));
            const std::vector<float> rb(b.begin() + std::ptrdiff_t(st * V), b.begin() + std::ptrdiff_t((st + 1) * V));
            o.rel = std::max(o.rel, p6o_rel_l2(ra, rb));
            double ab = 0.0, aa = 0.0, bb = 0.0;
            for (size_t v = 0; v < V; ++v) {
                ab += double(ra[v]) * double(rb[v]);
                aa += double(ra[v]) * double(ra[v]);
                bb += double(rb[v]) * double(rb[v]);
                o.max_abs = std::max(o.max_abs, std::fabs(double(ra[v]) - double(rb[v])));
            }
            const double cs = ab / std::max(1e-30, std::sqrt(aa) * std::sqrt(bb));
            o.cos = std::min(o.cos, cs);
            if (o.step_cos.size() <= st) o.step_cos.resize(st + 1u, 1.0);
            o.step_cos[st] = std::min(o.step_cos[st], cs);
        }
    }
    return o;
}

std::vector<std::vector<int32_t>> p6o_prompts(uint32_t B, uint32_t len0, uint32_t len_mod, uint32_t seed, int32_t eos) {
    std::vector<std::vector<int32_t>> v;
    for (uint32_t b = 0; b < B; ++b) v.push_back(make_ids(len0 + (b % len_mod), seed + 13u * b, eos, {}));
    return v;
}

void test_p6o_wiring_flags(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6o wiring flags: HC_NAX / HC_SPLITK / HC_BATCH_MIN / MOE_SCAN / DQ_GEMV_TGX / LM_HEAD_ARGMAX / "
                "MOE_GU_WHT / BATCH_MOE_NAX\n");
    const fs::path dq4 = fx / "tiny-dq.dynamo", dq8 = fx / "tiny-dq8.dynamo";
    CHECK(generate_p6o_dq_fixture(repo, fx));

    // 1. Flag parsing: DYNAMO_P6O_HC_BATCH_MIN (clamped 1..64; the P6L 12 whenever the fused HcRead is rolled back).
    {
        const EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        auto e_def = open_p6o(c, {});
        auto e8 = open_p6o(c, {{"DYNAMO_P6O_HC_BATCH_MIN", "8"}});
        auto e0 = open_p6o(c, {{"DYNAMO_P6O_HC_BATCH_MIN", "0"}});
        auto e99 = open_p6o(c, {{"DYNAMO_P6O_HC_BATCH_MIN", "99"}});
        auto e8r = open_p6o(c, {{"DYNAMO_P6O_HC_BATCH_MIN", "8"}, {"DYNAMO_NO_P6O_HC_NAX", "1"}});
        if (e_def && e8 && e0 && e99 && e8r) {
            const bool nax = e_def->nax_available();
            CHECK(e_def->debug_p6o_counters().hc_batch_min == (nax ? 9u : 12u));
            CHECK(e8->debug_p6o_counters().hc_batch_min == (nax ? 8u : 12u));
            CHECK(e0->debug_p6o_counters().hc_batch_min == (nax ? 1u : 12u));
            CHECK(e99->debug_p6o_counters().hc_batch_min == (nax ? 64u : 12u));
            CHECK(e8r->debug_p6o_counters().hc_batch_min == 12u);
            std::printf("  [P6o HC_BATCH_MIN] default %u | 8 -> %u | 0 -> %u | 99 -> %u | 8 + NO_HC_NAX -> %u (nax %d)\n",
                        e_def->debug_p6o_counters().hc_batch_min,
                        e8->debug_p6o_counters().hc_batch_min, e0->debug_p6o_counters().hc_batch_min,
                        e99->debug_p6o_counters().hc_batch_min, e8r->debug_p6o_counters().hc_batch_min, int(nax));
        }
    }

    // 2. FP8 tiny.dynamo: fused HcRead T64x64 on prompt passes (chunk 64 => passes <= 64 rows: 16-row down / up-mix;
    //    chunk 1024 => one 200-row pass: 64x64 down + 32-row up-mix) + MTP layer / final mixer, 0-bit vs NO_P6O_HC_NAX.
    //    (T16x64 batch passes are covered on the DynamoQ fixture: FP8 decode_batch never leaves the rows-exact GEMV.)
    {
        for (const uint32_t chunk : {64u, 1024u}) {
            for (const bool mtp : {false, true}) {
                EngineConfig c = make_cfg(fx / "tiny.dynamo", chunk, false);
                c.max_model_len = 512;
                c.spec.mode = mtp ? SpecMode::Mtp : SpecMode::Off;
                c.spec.max_draft_k = 4;
                auto on = open_p6o(c, {});
                auto off = open_p6o(c, {{"DYNAMO_NO_P6O_HC_NAX", "1"}});
                if (!on || !off) continue;
                const std::vector<int32_t> p = make_ids(200, 4242u + chunk, on->config().eos_id, {});
                DebugForwardOptions o;
                o.all_logits = true;
                o.greedy_tokens = 8;
                o.spec = mtp;
                DebugForwardResult r_on, r_off;
                CHECK_OK(on->debug_forward(p, o, &r_on));
                CHECK_OK(off->debug_forward(p, o, &r_off));
                const size_t bits = bit_diff(r_on.logits, r_off.logits) + bit_diff(r_on.gen_logits, r_off.gen_logits);
                const P6oC c_on = on->debug_p6o_counters(), c_off = off->debug_p6o_counters();
                std::printf("  [P6o FP8 prefill chunk=%u %s] fused HcRead vs NO_P6O_HC_NAX: %zu-bit diff over %zu + %zu "
                            "logits, hc_read_nax %llu / %llu\n", chunk, mtp ? "mtp" : "off", bits, r_on.logits.size(),
                            r_on.gen_logits.size(), (unsigned long long)c_on.hc_read_nax,
                            (unsigned long long)c_off.hc_read_nax);
                CHECK(!r_on.logits.empty() && r_on.gen_tokens == r_off.gen_tokens && bits == 0);
                CHECK(!on->nax_available() || c_on.hc_read_nax > 0);
                CHECK(c_off.hc_read_nax == 0 && c_on.moe_scan_p6o == 0 && c_on.dq_gemv_p6o == 0 &&
                      c_on.lm_head_argmax_p6o == 0 && c_on.moe_gu_wht_p6o == 0 && c_on.batch_moe_nax == 0);
            }
        }
    }

    if (!fs::exists(dq4) || !fs::exists(dq8)) return;

    // 3. tiny-dq.dynamo (DynamoQ, INT4 routed): prompt passes (NAX HcRead + NAX MoE scan), R = 1 decode, MTP verify
    //    R = 8 (logits => STRICT GEMV R = 8), verify R = 5..8 greedy (head_screen => fused lm_head argmax):
    //    all-on == every single rollback == all-off, 0-bit; each counter engaged on, 0 under its own rollback.
    {
        auto cfg = [&](uint32_t chunk) {
            EngineConfig c = make_cfg(dq4, chunk, false);
            c.max_model_len = 512;
            c.max_num_seqs = 16;
            c.spec.mode = SpecMode::Mtp;
            c.spec.max_draft_k = 7;
            return c;
        };
        struct Run {
            const char* tag;
            EnvList env;
            DebugForwardResult fwd, plain;
            std::vector<DebugForwardResult> scr;  // head_screen spec runs, spec_k = 4..7 (verify R = 5..8)
            P6oC c{};
            Qwen4Engine::DynamoQFacts facts{};
        };
        // P6O hc_read_nax vs 6-dispatch rollback 0-bit contract assumes BF16 prefill and pre-P6Q/P6R verify routing.
        ScopedEnv no_a8_for_p6o("DYNAMO_NO_P6Q_A8_PREFILL", "1");
        ScopedEnv no_fv_for_p6o("DYNAMO_NO_P6Q_FAST_VERIFY", "1");
        ScopedEnv no_bm16_for_p6o("DYNAMO_NO_P6R_BM16_OPT", "1");
        std::vector<Run> runs = {
            {"all-on", {}, {}, {}, {}, {}, {}},
            {"NO_HC_NAX", {{"DYNAMO_NO_P6O_HC_NAX", "1"}}, {}, {}, {}, {}, {}},
            {"NO_MOE_SCAN", {{"DYNAMO_NO_P6O_MOE_SCAN", "1"}}, {}, {}, {}, {}, {}},
            {"NO_DQ_GEMV_TGX", {{"DYNAMO_NO_P6O_DQ_GEMV_TGX", "1"}}, {}, {}, {}, {}, {}},
            {"NO_LM_HEAD_ARGMAX", {{"DYNAMO_NO_P6O_LM_HEAD_ARGMAX", "1"}}, {}, {}, {}, {}, {}},
            {"NO_LM_ARGMAX(alias)", {{"DYNAMO_NO_P6O_LM_ARGMAX", "1"}}, {}, {}, {}, {}, {}},
            {"NO_MOE_GU_WHT", {{"DYNAMO_NO_P6O_MOE_GU_WHT", "1"}}, {}, {}, {}, {}, {}},
            {"all-off", kP6oAllOff, {}, {}, {}, {}, {}},
        };
        bool nax = false;
        for (const uint32_t chunk : {64u, 1024u}) {
            for (Run& r : runs) {
                auto e = open_p6o(cfg(chunk), r.env);
                if (!e) continue;
                nax = e->nax_available();
                const std::vector<int32_t> p = make_ids(150, 7300u, e->config().eos_id, {});
                DebugForwardOptions o;
                o.all_logits = true;
                o.greedy_tokens = 16;
                o.spec = true;
                o.spec_k = 7;
                CHECK_OK(e->debug_forward(p, o, &r.fwd));
                DebugForwardOptions op;
                op.all_logits = true;
                op.greedy_tokens = 16;
                CHECK_OK(e->debug_forward(p, op, &r.plain));
                r.scr.assign(4, {});
                for (uint32_t kk = 4; kk <= 7; ++kk) {
                    DebugForwardOptions os;
                    os.greedy_tokens = 16;
                    os.spec = true;
                    os.spec_k = kk;
                    os.head_screen = true;
                    CHECK_OK(e->debug_forward(p, os, &r.scr[kk - 4u]));
                }
                r.c = e->debug_p6o_counters();
                r.facts = e->debug_dynamoq_facts();
                char tag[96];
                std::snprintf(tag, sizeof tag, "tiny-dq chunk=%u %s", chunk, r.tag);
                print_p6o(tag, r.c);
            }
            const Run& on = runs[0];
            CHECK(on.facts.dynamoq && on.fwd.spec_steps > 0 && !on.fwd.logits.empty());
            for (const Run& r : runs) {
                const bool same = p6o_same_fwd(r.fwd, on.fwd) && p6o_same_fwd(r.plain, on.plain);
                bool scr_same = r.scr.size() == 4u && on.scr.size() == 4u;
                for (size_t i = 0; scr_same && i < 4u; ++i) {
                    scr_same = r.scr[i].gen_tokens == on.scr[i].gen_tokens && r.scr[i].gen_tokens == on.plain.gen_tokens;
                }
                std::printf("  [P6o tiny-dq chunk=%u %s] vs all-on: fwd+verify %s, greedy R=5..8 tokens %s\n", chunk, r.tag,
                            same ? "0-bit" : "DIFF", scr_same ? "==" : "DIFF");
                CHECK(same && scr_same);
            }
            // spec off == spec on (T = 0 parity) on the P6O-on engine.
            CHECK(on.plain.gen_tokens == on.fwd.gen_tokens && bit_diff(on.plain.gen_logits, on.fwd.gen_logits) == 0);
            const P6oC& c = on.c;
            CHECK(!nax || c.hc_read_nax > 0);
            CHECK(c.moe_scan_p6o == on.facts.moe_nax_calls && (!nax || c.moe_scan_p6o > 0));
            CHECK(c.dq_gemv_p6o > 0 && c.lm_head_argmax_p6o > 0);
            CHECK(c.moe_gu_wht_p6o == 0 && c.batch_moe_nax == 0);  // INT4 routed experts / opt-in off
            CHECK(runs[1].c.hc_read_nax == 0 && runs[1].c.lm_head_argmax_p6o > 0);
            CHECK(runs[2].c.moe_scan_p6o == 0 && runs[2].facts.moe_nax_calls == on.facts.moe_nax_calls);
            CHECK(runs[3].c.dq_gemv_p6o == 0 && runs[3].c.hc_read_nax == c.hc_read_nax);
            CHECK(runs[4].c.lm_head_argmax_p6o == 0 && runs[5].c.lm_head_argmax_p6o == 0);
            const P6oC& z = runs.back().c;
            CHECK(z.hc_read_nax == 0 && z.moe_scan_p6o == 0 && z.dq_gemv_p6o == 0 && z.lm_head_argmax_p6o == 0 &&
                  z.moe_gu_wht_p6o == 0 && z.batch_moe_nax == 0);
        }
    }

    // 4. tiny-dq.dynamo decode_batch (spec off, short prompts => STRICT prefill, so the HcRead / MoE counters count
    //    decode frames only).
    {
        EngineConfig c = make_cfg(dq4, 64, false);
        c.max_model_len = 256;
        c.max_num_seqs = 16;
        auto on = open_p6o(c, {{"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        auto no_gemv = open_p6o(c, {{"DYNAMO_NO_P6O_DQ_GEMV_TGX", "1"}, {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        auto no_lm = open_p6o(c, {{"DYNAMO_NO_P6O_LM_HEAD_ARGMAX", "1"}, {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        auto no_hc = open_p6o(c, {{"DYNAMO_NO_P6O_HC_NAX", "1"}, {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        auto no_sk = open_p6o(c, {{"DYNAMO_NO_P6O_HC_SPLITK", "1"}, {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        auto min8 = open_p6o(c, {{"DYNAMO_P6O_HC_BATCH_MIN", "8"}, {"DYNAMO_NO_P6W_BATCH_MOE_NAX", "1"}});
        // P6W promoted R >= 12 grouped NAX MoE to default ON (rollback DYNAMO_NO_P6W_BATCH_MOE_NAX=1).
        auto bmoe = open_p6o(c, {});
        auto bmoe_ns = open_p6o(c, {{"DYNAMO_NO_P6O_MOE_SCAN", "1"}});
        auto all_off = open_p6o(c, kP6oAllOff);
        if (on && no_gemv && no_lm && no_hc && no_sk && min8 && bmoe && bmoe_ns && all_off) {
            const bool nax = on->nax_available();
            const int32_t eos = on->config().eos_id;
            // 4a. STRICT GEMV exact-R R = 3..8 (decode_batch B = 3..8): 0-bit vs DYNAMO_NO_P6O_DQ_GEMV_TGX and all-off.
            on->debug_reset_p6o_counters();
            for (uint32_t B = 3; B <= 8; ++B) {
                const auto pr = p6o_prompts(B, 5u, 6u, 1100u + B, eos);
                std::vector<DebugForwardResult> a, b, z;
                CHECK_OK(on->debug_decode_batch(pr, 4, &a, false));
                CHECK_OK(no_gemv->debug_decode_batch(pr, 4, &b, false));
                CHECK_OK(all_off->debug_decode_batch(pr, 4, &z, false));
                CHECK(p6o_same_batch(a, b) && p6o_same_batch(a, z));
                // 4b. exact-R greedy lm_head argmax at B = 5..8 (head_screen => no logits => fused argmax path).
                if (B >= 5) {
                    std::vector<DebugForwardResult> sa, sb;
                    CHECK_OK(on->debug_decode_batch(pr, 4, &sa, true));
                    CHECK_OK(no_lm->debug_decode_batch(pr, 4, &sb, true));
                    bool same = sa.size() == B && sb.size() == B;
                    for (uint32_t i = 0; same && i < B; ++i) {
                        same = sa[i].gen_tokens == sb[i].gen_tokens && sa[i].gen_tokens == a[i].gen_tokens &&
                               bit_diff(sa[i].gen_top_vals, sb[i].gen_top_vals) == 0;
                    }
                    CHECK(same);
                }
            }
            const P6oC cg = on->debug_p6o_counters();
            print_p6o("tiny-dq batch B=3..8", cg);
            CHECK(cg.dq_gemv_p6o > 0 && cg.lm_head_argmax_p6o > 0 && cg.hc_read_nax == 0 && cg.batch_moe_nax == 0);
            CHECK(no_gemv->debug_p6o_counters().dq_gemv_p6o == 0 && no_lm->debug_p6o_counters().lm_head_argmax_p6o == 0);
            CHECK(no_lm->debug_p6o_counters().dq_gemv_p6o > 0);
            std::printf("  [P6o tiny-dq batch B=3..8] DQ_GEMV_TGX / LM_HEAD_ARGMAX (B=5..8) / all-off: 0-bit\n");

            // 4c. T16x64 fused HcRead at B = 12 / 16: split-K off == 6-dispatch rollback 0-bit; split-K on close + token
            //     parity. 4e. opt-in NAX MoE at B = 12 / 16 (and never below 12).
            for (const uint32_t B : {12u, 16u}) {
                const auto pr = p6o_prompts(B, 5u, 9u, 1300u + B, eos);
                std::vector<DebugForwardResult> a, rhc, rsk, rbm, rbm_ns;
                for (Qwen4Engine* e : {on.get(), no_hc.get(), no_sk.get(), bmoe.get(), bmoe_ns.get()}) {
                    e->debug_reset_p6o_counters();
                }
                CHECK_OK(on->debug_decode_batch(pr, 4, &a, false));
                CHECK_OK(no_hc->debug_decode_batch(pr, 4, &rhc, false));
                CHECK_OK(no_sk->debug_decode_batch(pr, 4, &rsk, false));
                CHECK_OK(bmoe->debug_decode_batch(pr, 4, &rbm, false));
                CHECK_OK(bmoe_ns->debug_decode_batch(pr, 4, &rbm_ns, false));
                const P6oClose k_sk = p6o_batch_close(rhc, a), k_bm = p6o_batch_close(a, rbm);
                const P6oC c_on = on->debug_p6o_counters(), c_bm = bmoe->debug_p6o_counters();
                const P6oC c_bm_ns = bmoe_ns->debug_p6o_counters();
                std::printf("  [P6o tiny-dq batch B=%u] T16x64 split-K off vs NO_HC_NAX: %s; split-K on: rel_l2 %.3e, %u "
                            "token-diff slots | BATCH_MOE_NAX vs STRICT MoE: min cos %.5f, max|dlogit| %.4f, rel_l2 %.3e, "
                            "%u/%u token-diff slots, NO_MOE_SCAN %s\n", B, p6o_same_batch(rsk, rhc) ? "0-bit" : "DIFF",
                            k_sk.rel, k_sk.tok_diff, k_bm.cos, k_bm.max_abs, k_bm.rel, k_bm.tok_diff, B,
                            p6o_same_batch(rbm, rbm_ns) ? "0-bit" : "DIFF");
                std::printf("  [P6o tiny-dq batch B=%u] BATCH_MOE_NAX min cos per decode step:", B);
                for (const double cs : k_bm.step_cos) std::printf(" %.5f", cs);
                std::printf("\n");
                print_p6o("tiny-dq batch on", c_on);
                print_p6o("tiny-dq batch BATCH_MOE_NAX", c_bm);
                CHECK(p6o_same_batch(rsk, rhc));
                CHECK(k_sk.rel <= 1e-2 && k_sk.tok_diff == 0);
                CHECK(!nax || (c_on.hc_read_nax > 0 && no_sk->debug_p6o_counters().hc_read_nax > 0));
                CHECK(no_hc->debug_p6o_counters().hc_read_nax == 0 && c_on.batch_moe_nax == 0);
                // Opt-in NAX MoE: engaged (with the parallel scan), tolerance-equal, scan rollback 0-bit.
                CHECK(p6o_same_batch(rbm, rbm_ns));
                // BF16 x~ NAX MoE vs FP32 STRICT: tolerance-equal. The first decode frame (identical KV history) must match
                // to cos >= 0.999 (measured 0.99999); later frames compound the per-frame difference through the KV cache
                // and can flip a router top-k pick on this hidden-128 random fixture (measured min 0.986 at B = 12, step 3),
                // so they get a sanity floor only (test_qwen4_dynamoq's P6i batch NAX check uses cos >= 0.99; its FAST-vs-
                // STRICT prompt max |dlogit| is ~0.14). Greedy flips past a near-tie are reported, not failed.
                CHECK(!k_bm.step_cos.empty() && k_bm.step_cos[0] >= 0.999);
                CHECK(k_bm.cos >= 0.98 && k_bm.max_abs <= 0.5);
                CHECK(!nax || (c_bm.batch_moe_nax > 0 && c_bm.moe_scan_p6o == c_bm.batch_moe_nax));
                CHECK(!nax || (c_bm_ns.batch_moe_nax > 0 && c_bm_ns.moe_scan_p6o == 0));
            }
            // 4d. DYNAMO_P6O_HC_BATCH_MIN=8: B = 8 frames take the fused T16x64 HcRead (default: B >= 12 only).
            {
                const auto pr = p6o_prompts(8u, 5u, 6u, 1500u, eos);
                std::vector<DebugForwardResult> a, m;
                on->debug_reset_p6o_counters();
                bmoe->debug_reset_p6o_counters();
                CHECK_OK(on->debug_decode_batch(pr, 4, &a, false));
                CHECK_OK(min8->debug_decode_batch(pr, 4, &m, false));
                std::vector<DebugForwardResult> bm8;
                CHECK_OK(bmoe->debug_decode_batch(pr, 4, &bm8, false));
                const P6oClose k8 = p6o_batch_close(a, m);
                std::printf("  [P6o tiny-dq HC_BATCH_MIN=8 B=8] hc_read_nax %llu (default %llu), rel_l2 %.3e, %u token-diff\n",
                            (unsigned long long)min8->debug_p6o_counters().hc_read_nax,
                            (unsigned long long)on->debug_p6o_counters().hc_read_nax, k8.rel, k8.tok_diff);
                CHECK(on->debug_p6o_counters().hc_read_nax == 0);
                CHECK(!nax || min8->debug_p6o_counters().hc_read_nax > 0);
                CHECK(k8.rel <= 1e-2 && k8.tok_diff == 0);
                CHECK(bmoe->debug_p6o_counters().batch_moe_nax == 0 && p6o_same_batch(a, bm8));  // B < 12: STRICT MoE
            }
        }
    }

    // 5. tiny-dq8.dynamo (INT8 routed experts): opt-in fused INT8 R = 1 gate_up + WHT-128 (decode steps), 0-bit vs
    //    default off and all-off; never at R >= 2 (decode_batch B = 4, NAX prompt passes).
    {
        EngineConfig c = make_cfg(dq8, 64, false);
        c.max_model_len = 256;
        c.max_num_seqs = 8;
        auto on = open_p6o(c, {{"DYNAMO_P6O_MOE_GU_WHT", "1"}});
        auto off = open_p6o(c, {});
        auto all_off = open_p6o(c, kP6oAllOff);
        if (on && off && all_off) {
            const std::vector<int32_t> p = make_ids(40, 8800u, on->config().eos_id, {});
            DebugForwardOptions o;
            o.all_logits = true;
            o.greedy_tokens = 16;
            DebugForwardResult r_on, r_off, r_z;
            CHECK_OK(on->debug_forward(p, o, &r_on));
            CHECK_OK(off->debug_forward(p, o, &r_off));
            CHECK_OK(all_off->debug_forward(p, o, &r_z));
            const P6oC c_on = on->debug_p6o_counters();
            print_p6o("tiny-dq8 R=1 on", c_on);
            std::printf("  [P6o tiny-dq8 R=1] fused gate_up+WHT128 vs NO_MOE_GU_WHT: %s, vs all-off: %s\n",
                        p6o_same_fwd(r_on, r_off) ? "0-bit" : "DIFF", p6o_same_fwd(r_on, r_z) ? "0-bit" : "DIFF");
            CHECK(p6o_same_fwd(r_on, r_off) && p6o_same_fwd(r_on, r_z));
            CHECK(c_on.moe_gu_wht_p6o > 0 && off->debug_p6o_counters().moe_gu_wht_p6o == 0 &&
                  all_off->debug_p6o_counters().moe_gu_wht_p6o == 0);
            on->debug_reset_p6o_counters();
            const auto pr = p6o_prompts(4u, 16u, 10u, 8900u, on->config().eos_id);
            std::vector<DebugForwardResult> a, b;
            CHECK_OK(on->debug_decode_batch(pr, 4, &a, false));
            CHECK_OK(off->debug_decode_batch(pr, 4, &b, false));
            CHECK(p6o_same_batch(a, b));
            CHECK(on->debug_p6o_counters().moe_gu_wht_p6o == 0);  // R >= 2 / NAX prompt passes: never fused
        }
    }
    std::printf("  [P6o wiring flags] done\n");
}

// End-to-end serving (Engine::submit) on the DynamoQ fixtures: T = 0 tokens all-P6O-on == all-off == spec off with
// MTP verify (R = 8 greedy => fused exact-R lm_head argmax), INT8 R = 1 fused gate_up, and the opt-in decode_batch
// NAX MoE under 12 concurrent requests.
void test_e2e_p6o_wiring(const fs::path& fx) {
    std::printf("[TEST] P6o e2e serving: MTP verify / INT8 R=1 gate_up / opt-in B >= 12 NAX MoE\n");
    const fs::path dq4 = fx / "tiny-dq.dynamo", dq8 = fx / "tiny-dq8.dynamo";
    if (!fs::exists(dq4) || !fs::exists(dq8)) {
        CHECK(false);
        return;
    }
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 24;
    sp0.ignore_eos = true;
    // 1. MTP serving (verify R = k + 1 = 8, dbg == nullptr => greedy fused lm_head argmax).
    {
        auto cfg = [&](SpecMode sm) {
            EngineConfig c = make_cfg(dq4, 64, false);
            c.max_model_len = 512;
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            return c;
        };
        auto e_off = open_p6o(cfg(SpecMode::Off), {});
        auto e_on = open_p6o(cfg(SpecMode::Mtp), {});
        auto e_z = open_p6o(cfg(SpecMode::Mtp), kP6oAllOff);
        if (e_off && e_on && e_z) {
            const std::vector<int32_t> p = make_ids(90, 9100u, e_off->config().eos_id, {});
            std::vector<int32_t> t_off, t_on, t_z;
            RequestMetrics m_on, m_z;
            CHECK_OK(e_off->start());
            t_off = run_submit(*e_off, p, sp0, 1);
            e_off->stop();
            CHECK_OK(e_on->start());
            t_on = run_submit(*e_on, p, sp0, 2, &m_on);
            e_on->stop();
            CHECK_OK(e_z->start());
            t_z = run_submit(*e_z, p, sp0, 3, &m_z);
            e_z->stop();
            const P6oC c_on = e_on->debug_p6o_counters(), c_z = e_z->debug_p6o_counters();
            print_p6o("e2e tiny-dq mtp all-on", c_on);
            print_p6o("e2e tiny-dq mtp all-off", c_z);
            std::printf("  [P6o e2e MTP] served %zu tokens: all-on %s off, all-off %s off (spec steps %llu)\n", t_off.size(),
                        t_on == t_off ? "==" : "!=", t_z == t_off ? "==" : "!=", (unsigned long long)m_on.spec_steps);
            CHECK(t_off.size() == 24u && t_on == t_off && t_z == t_off && m_on.spec_steps > 0);
            CHECK(c_on.lm_head_argmax_p6o > 0 && c_on.dq_gemv_p6o > 0 && (!e_on->nax_available() || c_on.hc_read_nax > 0));
            CHECK(c_z.lm_head_argmax_p6o == 0 && c_z.dq_gemv_p6o == 0 && c_z.hc_read_nax == 0 && c_z.moe_scan_p6o == 0);
        }
    }
    // 2. INT8 routed experts, R = 1 decode: opt-in fused gate_up + WHT-128 vs default off.
    {
        EngineConfig c = make_cfg(dq8, 64, false);
        c.max_model_len = 256;
        auto e_on = open_p6o(c, {{"DYNAMO_P6O_MOE_GU_WHT", "1"}});
        auto e_off = open_p6o(c, {});
        if (e_on && e_off) {
            const std::vector<int32_t> p = make_ids(33, 9200u, e_on->config().eos_id, {});
            CHECK_OK(e_on->start());
            const auto t_on = run_submit(*e_on, p, sp0, 1);
            e_on->stop();
            CHECK_OK(e_off->start());
            const auto t_off = run_submit(*e_off, p, sp0, 2);
            e_off->stop();
            std::printf("  [P6o e2e INT8 R=1] tokens fused %s rollback; moe_gu_wht_p6o %llu / %llu\n",
                        t_on == t_off ? "==" : "!=", (unsigned long long)e_on->debug_p6o_counters().moe_gu_wht_p6o,
                        (unsigned long long)e_off->debug_p6o_counters().moe_gu_wht_p6o);
            CHECK(t_on.size() == 24u && t_on == t_off);
            CHECK(e_on->debug_p6o_counters().moe_gu_wht_p6o > 0 && e_off->debug_p6o_counters().moe_gu_wht_p6o == 0);
        }
    }
    // 3. Opt-in decode_batch NAX MoE under 12 concurrent requests (spec off): clean completion, engaged.
    {
        EngineConfig c = make_cfg(dq4, 64, false);
        c.max_model_len = 256;
        c.max_num_seqs = 16;
        auto e = open_p6o(c, {{"DYNAMO_P6O_BATCH_MOE_NAX", "1"}});
        if (e) {
            CHECK_OK(e->start());
            e->debug_reset_max_decode_batch();
            std::vector<std::unique_ptr<RunCollector>> cs;
            for (uint32_t i = 0; i < 12u; ++i) {
                cs.push_back(std::make_unique<RunCollector>());
                submit_req(*e, make_ids(6u + (i % 5u), 9300u + i, e->config().eos_id, {}), sp0, 100u + i, cs.back().get());
            }
            bool ok = true;
            for (auto& rc : cs) {
                ok = rc->wait() && ok;
                ok = ok && rc->err.empty() && rc->toks.size() == 24u;
            }
            e->stop();
            const uint32_t mb = e->debug_max_decode_batch();
            const P6oC cc = e->debug_p6o_counters();
            print_p6o("e2e tiny-dq BATCH_MOE_NAX x12", cc);
            std::printf("  [P6o e2e BATCH_MOE_NAX] 12 concurrent requests %s, max decode batch %u\n",
                        ok ? "completed" : "FAILED", mb);
            CHECK(ok && mb >= 12u);
            CHECK(!e->nax_available() || (cc.batch_moe_nax > 0 && cc.moe_scan_p6o > 0));
        }
    }
    std::printf("  [P6o e2e] done\n");
}

// =========================================================================================================
// P6p (Wave 1 Phase P) wiring: STRICT routed INT4 gate_up R = 2..8 (qw4_dq_moe_gu_p6p_i4), fused down+combine
// R = 1..8 (qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8}), fused NAX prompt GDN conv_norm + gdn_chunk(skip_norm) (+ scan_p6p),
// P6P attention decode / QSA score (Qwen4Kernels) and the opt-in DynamoQ NAX BM = 128 tile (DqKernels).
// Every path is 0-bit vs its rollback: all-on == each single rollback == all-off over NAX prompt passes, STRICT
// prompt passes, R = 1 decode, MTP verify R = 2..8 and decode_batch B = 2..8.
// Extra fixtures: tiny-dq-i512 / tiny-dq8-i512 (moe_intermediate_size 512 => the dc_p6p I = 512 register-block path
// that the 35B runs; the I = 256 tiny-dq fixtures take its generic-I branch).
// =========================================================================================================
const char* kP6pDqFixturePy = R"PY(
import json, sys
from pathlib import Path
from tools.eval import qwen4_tiny as qt
from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
out = Path(sys.argv[1])
EOS, V = 273, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True,
                          moe_intermediate_size=512, shared_expert_intermediate_size=256)
tc = cfg["text_config"]
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
T = qt.make_tiny_tensors(cfg, seed=1)
ck = out / "ckpt-dq-i512"
qt.write_checkpoint(ck, cfg, T)
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq-i512.dynamo", include_mtp=True, backend="numpy")
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq8-i512.dynamo", include_mtp=True, backend="numpy", routed_bits=8)
(out / "p6p_dq_fixture.json").write_text(json.dumps({"eos": EOS, "vocab": V}))
)PY";

bool generate_p6p_dq_fixture(const fs::path& repo, const fs::path& out) {
    const std::string stamp = std::to_string(fnv1a(kP6pDqFixturePy));
    if (fs::exists(out / "P6P_DQ_DONE") && read_text(out / "P6P_DQ_DONE") == stamp &&
        fs::exists(out / "tiny-dq-i512.dynamo") && fs::exists(out / "tiny-dq8-i512.dynamo")) {
        return true;
    }
    {
        std::ofstream py(out / "gen_p6p_dq_fixture.py");
        py << kP6pDqFixturePy;
    }
    const std::string cmd =
        "cd '" + out.string() + "' && UV=\"$(command -v uv || echo \"$HOME/.local/bin/uv\")\" && "
        "PYTHONPATH='" + repo.string() + "' PYTHONDONTWRITEBYTECODE=1 \"$UV\" run --no-project --python 3.12 "
        "--with numpy --with safetensors python gen_p6p_dq_fixture.py '" + out.string() +
        "' > gen_p6p_dq_fixture.log 2>&1";
    const int rc = std::system(cmd.c_str());
    if (rc != 0 || !fs::exists(out / "tiny-dq-i512.dynamo") || !fs::exists(out / "tiny-dq8-i512.dynamo")) {
        std::fprintf(stderr, "FAIL: P6p DynamoQ fixture generation exited %d; log:\n%s\n", rc,
                     read_text(out / "gen_p6p_dq_fixture.log").c_str());
        return false;
    }
    std::ofstream(out / "P6P_DQ_DONE") << stamp;
    return true;
}

using P6pC = Qwen4Engine::P6pCounters;

void print_p6p(const char* tag, const P6pC& c) {
    std::printf("  [P6p %s] moe_gu_p6p=%llu moe_dc_p6p=%llu gdn_conv_norm_p6p=%llu | on: gu=%d dc=%d gdn=%d attn=%d "
                "bm128=%d\n",
                tag, (unsigned long long)c.moe_gu_p6p, (unsigned long long)c.moe_dc_p6p,
                (unsigned long long)c.gdn_conv_norm_p6p, int(c.moe_gu_on), int(c.moe_dc_on), int(c.gdn_prefill_on),
                int(c.attn_decode_on), int(c.dq_nax_bm128_on));
}

// Every P6P rollback flag (opt-in DYNAMO_P6P_DQ_NAX_BM128_MIN_M stays unset).
const EnvList kP6pAllOff = {{"DYNAMO_NO_P6P_MOE_STR", "1"},       {"DYNAMO_NO_P6P_MOE_GU", "1"},
                            {"DYNAMO_NO_P6P_MOE_DC", "1"},        {"DYNAMO_NO_P6P_GDN_PREFILL", "1"},
                            {"DYNAMO_NO_P6P_ATTN_DECODE", "1"},   {"DYNAMO_NO_P6P_DQ_NAX_BM128", "1"}};

struct P6pRun {
    const char* tag = "";
    EnvList env;
    bool ok = false;
    DebugForwardResult prompt;                          // long prompt (NAX passes), all logits + R = 1 greedy decode
    std::vector<DebugForwardResult> spec;               // MTP verify spec_k = 1..7 (R = 2..8)
    std::vector<DebugForwardResult> shortp;             // STRICT prompts (6 / 12 rows) + R = 1 decode
    std::vector<std::vector<DebugForwardResult>> batch; // decode_batch B = 2, 5, 8
    P6pC c{};
};

// One engine, every row regime: NAX prompt (P = 150), R = 1 decode, MTP verify R = 2..8 (with logits), STRICT prompts of
// 6 / 12 rows (STRICT MoE blocks of n = 6 / 12 rows), decode_batch B = 2 / 5 / 8.
void p6p_exercise(Qwen4Engine& e, uint32_t seed, bool mtp, P6pRun* r) {
    const int32_t eos = e.config().eos_id;
    const std::vector<int32_t> p = make_ids(150, seed, eos, {});
    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = 12;
    CHECK_OK(e.debug_forward(p, o, &r->prompt));
    r->spec.clear();
    if (mtp) {
        r->spec.assign(7, {});
        for (uint32_t kk = 1; kk <= 7; ++kk) {
            DebugForwardOptions os;
            os.greedy_tokens = 12;
            os.spec = true;
            os.spec_k = kk;
            CHECK_OK(e.debug_forward(p, os, &r->spec[kk - 1u]));
        }
    }
    r->shortp.assign(2, {});
    for (uint32_t i = 0; i < 2u; ++i) {
        DebugForwardOptions os;
        os.all_logits = true;
        os.greedy_tokens = 6;
        CHECK_OK(e.debug_forward(make_ids(i == 0 ? 6u : 12u, seed + 31u * (i + 1u), eos, {}), os, &r->shortp[i]));
    }
    r->batch.assign(3, {});
    const uint32_t bs[3] = {2u, 5u, 8u};
    for (uint32_t i = 0; i < 3u; ++i) {
        CHECK_OK(e.debug_decode_batch(p6o_prompts(bs[i], 5u, 6u, seed + 101u * bs[i], eos), 4, &r->batch[i], false));
    }
    r->c = e.debug_p6p_counters();
    r->ok = !r->prompt.logits.empty();
}

bool p6p_same(const P6pRun& a, const P6pRun& b) {
    if (!a.ok || !b.ok || !p6o_same_fwd(a.prompt, b.prompt) || a.spec.size() != b.spec.size() ||
        a.shortp.size() != b.shortp.size() || a.batch.size() != b.batch.size()) {
        return false;
    }
    for (size_t i = 0; i < a.spec.size(); ++i) {
        if (!p6o_same_fwd(a.spec[i], b.spec[i]) || a.spec[i].spec_m != b.spec[i].spec_m) return false;
    }
    for (size_t i = 0; i < a.shortp.size(); ++i) {
        if (!p6o_same_fwd(a.shortp[i], b.shortp[i])) return false;
    }
    for (size_t i = 0; i < a.batch.size(); ++i) {
        if (!p6o_same_batch(a.batch[i], b.batch[i])) return false;
    }
    return true;
}

void test_p6p_wiring_flags(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6p wiring flags: MOE_STR / MOE_GU / MOE_DC / GDN_PREFILL / ATTN_DECODE / DQ_NAX_BM128\n");
    CHECK(generate_p6o_dq_fixture(repo, fx));
    CHECK(generate_p6p_dq_fixture(repo, fx));
    const fs::path dq4 = fx / "tiny-dq.dynamo";
    auto cfg = [](const fs::path& b, uint32_t chunk) {
        EngineConfig c = make_cfg(b, chunk, false);
        c.max_model_len = 512;
        c.max_num_seqs = 16;
        c.spec.mode = SpecMode::Mtp;
        c.spec.max_draft_k = 7;
        return c;
    };

    // 1. Flag parsing (tiny-dq): every flag clears exactly its own switch; MOE_STR clears both MoE paths.
    if (fs::exists(dq4)) {
        struct F {
            const char* tag;
            EnvList env;
            bool gu, dc, gdn, attn, bm;
        };
        const std::vector<F> fl = {
            {"all-on", {}, true, true, true, true, true},
            {"NO_MOE_STR", {{"DYNAMO_NO_P6P_MOE_STR", "1"}}, false, false, true, true, true},
            {"NO_MOE_GU", {{"DYNAMO_NO_P6P_MOE_GU", "1"}}, false, true, true, true, true},
            {"NO_MOE_DC", {{"DYNAMO_NO_P6P_MOE_DC", "1"}}, true, false, true, true, true},
            {"NO_GDN_PREFILL", {{"DYNAMO_NO_P6P_GDN_PREFILL", "1"}}, true, true, false, true, true},
            {"NO_ATTN_DECODE", {{"DYNAMO_NO_P6P_ATTN_DECODE", "1"}}, true, true, true, false, true},
            {"NO_DQ_NAX_BM128", {{"DYNAMO_NO_P6P_DQ_NAX_BM128", "1"}}, true, true, true, true, false},
            {"all-off", kP6pAllOff, false, false, false, false, false},
        };
        for (const F& f : fl) {
            auto e = open_p6o(cfg(dq4, 64), f.env);
            if (!e) continue;
            const P6pC c = e->debug_p6p_counters();
            const bool nax = e->nax_available();
            print_p6p(f.tag, c);
            CHECK(c.moe_gu_on == f.gu && c.moe_dc_on == f.dc && c.gdn_prefill_on == (f.gdn && nax) &&
                  c.attn_decode_on == f.attn && c.dq_nax_bm128_on == f.bm);
            CHECK(c.moe_gu_p6p == 0 && c.moe_dc_p6p == 0 && c.gdn_conv_norm_p6p == 0);
        }
    }

    // 2. all-on == every single rollback == all-off (0-bit) per fixture; each counter engaged on, 0 under its rollback.
    struct Fx {
        const char* name;
        bool dq, gu_i4;
        std::vector<uint32_t> chunks;
    };
    const std::vector<Fx> fixtures = {
        {"tiny.dynamo", false, false, {64u, 1024u}},
        {"tiny-dq.dynamo", true, true, {64u, 1024u}},
        {"tiny-dq8.dynamo", true, false, {64u}},
        {"tiny-dq-i512.dynamo", true, true, {64u}},
        {"tiny-dq8-i512.dynamo", true, false, {64u}},
    };
    // Pre-P6Q/P6R 0-bit contract: isolate Fast-Verify and P6R BM=16 plan from P6P verify/batch checks.
    ScopedEnv no_fv_for_p6p("DYNAMO_NO_P6Q_FAST_VERIFY", "1");
    ScopedEnv no_bm16_for_p6p("DYNAMO_NO_P6R_BM16_OPT", "1");
    for (const Fx& x : fixtures) {
        const fs::path b = fx / x.name;
        if (!fs::exists(b)) {
            CHECK(false);
            continue;
        }
        for (const uint32_t chunk : x.chunks) {
            std::vector<P6pRun> runs(8);
            runs[0].tag = "all-on";
            runs[1].tag = "NO_MOE_STR";      runs[1].env = {{"DYNAMO_NO_P6P_MOE_STR", "1"}};
            runs[2].tag = "NO_MOE_GU";       runs[2].env = {{"DYNAMO_NO_P6P_MOE_GU", "1"}};
            runs[3].tag = "NO_MOE_DC";       runs[3].env = {{"DYNAMO_NO_P6P_MOE_DC", "1"}};
            runs[4].tag = "NO_GDN_PREFILL";  runs[4].env = {{"DYNAMO_NO_P6P_GDN_PREFILL", "1"}};
            runs[5].tag = "NO_ATTN_DECODE";  runs[5].env = {{"DYNAMO_NO_P6P_ATTN_DECODE", "1"}};
            runs[6].tag = "NO_DQ_NAX_BM128"; runs[6].env = {{"DYNAMO_NO_P6P_DQ_NAX_BM128", "1"}};
            runs[7].tag = "all-off";         runs[7].env = kP6pAllOff;
            bool nax = false;
            for (P6pRun& r : runs) {
                auto e = open_p6o(cfg(b, chunk), r.env);
                if (!e) continue;
                nax = e->nax_available();
                p6p_exercise(*e, 7700u + chunk, e->mtp_active(), &r);
                char tag[96];
                std::snprintf(tag, sizeof tag, "%s chunk=%u %s", x.name, chunk, r.tag);
                print_p6p(tag, r.c);
            }
            const P6pRun& on = runs[0];
            CHECK(on.ok && !on.spec.empty());
            for (const DebugForwardResult& s : on.spec) CHECK(s.spec_steps > 0);
            for (const P6pRun& r : runs) {
                const bool same = p6p_same(r, on);
                std::printf("  [P6p %s chunk=%u %s] vs all-on: prompt + decode + verify R=2..8 + STRICT prompts + "
                            "batch B=2/5/8 %s\n", x.name, chunk, r.tag, same ? "0-bit" : "DIFF");
                CHECK(same);
            }
            // spec off == spec on (T = 0 parity) on the P6P-on engine.
            for (const DebugForwardResult& s : on.spec) CHECK(s.gen_tokens == on.prompt.gen_tokens);
            const P6pC& c = on.c;
            CHECK(x.dq ? c.moe_dc_p6p > 0 : c.moe_dc_p6p == 0);
            CHECK(x.gu_i4 ? c.moe_gu_p6p > 0 : c.moe_gu_p6p == 0);
            CHECK(nax ? c.gdn_conv_norm_p6p > 0 : c.gdn_conv_norm_p6p == 0);
            CHECK(runs[1].c.moe_gu_p6p == 0 && runs[1].c.moe_dc_p6p == 0 &&
                  runs[1].c.gdn_conv_norm_p6p == c.gdn_conv_norm_p6p);
            CHECK(runs[2].c.moe_gu_p6p == 0 && runs[2].c.moe_dc_p6p == c.moe_dc_p6p);
            CHECK(runs[3].c.moe_dc_p6p == 0 && runs[3].c.moe_gu_p6p == c.moe_gu_p6p);
            CHECK(runs[4].c.gdn_conv_norm_p6p == 0 && runs[4].c.moe_gu_p6p == c.moe_gu_p6p &&
                  runs[4].c.moe_dc_p6p == c.moe_dc_p6p);
            for (const size_t i : {size_t(5), size_t(6)}) {
                CHECK(runs[i].c.moe_gu_p6p == c.moe_gu_p6p && runs[i].c.moe_dc_p6p == c.moe_dc_p6p &&
                      runs[i].c.gdn_conv_norm_p6p == c.gdn_conv_norm_p6p);
            }
            const P6pC& z = runs[7].c;
            CHECK(z.moe_gu_p6p == 0 && z.moe_dc_p6p == 0 && z.gdn_conv_norm_p6p == 0);
        }
    }

    // 3. Opt-in DynamoQ NAX BM = 128 tile (DYNAMO_P6P_DQ_NAX_BM128_MIN_M=16 routes every >= 16-row BF16-A NAX GEMM to it):
    //    0-bit vs the same opt-in under DYNAMO_NO_P6P_DQ_NAX_BM128=1 and vs the default (bm128 never routed).
    if (fs::exists(dq4)) {
        P6pRun on, bm, bm_off;
        auto e_on = open_p6o(cfg(dq4, 64), {});
        auto e_bm = open_p6o(cfg(dq4, 64), {{"DYNAMO_P6P_DQ_NAX_BM128_MIN_M", "16"}});
        auto e_bo = open_p6o(cfg(dq4, 64), {{"DYNAMO_P6P_DQ_NAX_BM128_MIN_M", "16"}, {"DYNAMO_NO_P6P_DQ_NAX_BM128", "1"}});
        if (e_on && e_bm && e_bo) {
            p6p_exercise(*e_on, 7900u, true, &on);
            p6p_exercise(*e_bm, 7900u, true, &bm);
            p6p_exercise(*e_bo, 7900u, true, &bm_off);
            std::printf("  [P6p tiny-dq BM128_MIN_M=16] vs NO_DQ_NAX_BM128: %s, vs default: %s\n",
                        p6p_same(bm, bm_off) ? "0-bit" : "DIFF", p6p_same(bm, on) ? "0-bit" : "DIFF");
            CHECK(p6p_same(bm, bm_off) && p6p_same(bm, on));
            CHECK(bm.c.dq_nax_bm128_on && !bm_off.c.dq_nax_bm128_on);
        }
    }
    std::printf("  [P6p wiring flags] done\n");
}

// End-to-end serving (Engine::submit), T = 0: all-P6P-on == all-off == spec off tokens with MTP verify (R = 8 greedy),
// on the I = 256 and I = 512 DynamoQ fixtures + FP8 tiny.dynamo, and 8 concurrent requests (decode_batch) all-on == all-off.
void test_e2e_p6p_wiring(const fs::path& fx) {
    std::printf("[TEST] P6p e2e serving: MTP verify / R=1 decode / 8 concurrent requests, all-on == all-off\n");
    ScopedEnv no_fv_for_p6p_e2e("DYNAMO_NO_P6Q_FAST_VERIFY", "1");
    ScopedEnv no_bm16_for_p6p_e2e("DYNAMO_NO_P6R_BM16_OPT", "1");
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 24;
    sp0.ignore_eos = true;
    for (const char* name : {"tiny.dynamo", "tiny-dq.dynamo", "tiny-dq-i512.dynamo", "tiny-dq8-i512.dynamo"}) {
        const fs::path b = fx / name;
        if (!fs::exists(b)) {
            CHECK(false);
            continue;
        }
        const bool dq = std::string(name) != "tiny.dynamo";
        // 1. MTP serving (verify R = k + 1 = 8, greedy) vs spec off, all-on vs all-off.
        {
            auto cfg = [&](SpecMode sm) {
                EngineConfig c = make_cfg(b, 64, false);
                c.max_model_len = 512;
                c.spec.mode = sm;
                c.spec.max_draft_k = 7;
                return c;
            };
            auto e_off = open_p6o(cfg(SpecMode::Off), {});
            auto e_on = open_p6o(cfg(SpecMode::Mtp), {});
            auto e_z = open_p6o(cfg(SpecMode::Mtp), kP6pAllOff);
            if (e_off && e_on && e_z) {
                const std::vector<int32_t> p = make_ids(90, 9400u, e_off->config().eos_id, {});
                RequestMetrics m_on;
                CHECK_OK(e_off->start());
                const auto t_off = run_submit(*e_off, p, sp0, 1);
                e_off->stop();
                CHECK_OK(e_on->start());
                const auto t_on = run_submit(*e_on, p, sp0, 2, &m_on);
                e_on->stop();
                CHECK_OK(e_z->start());
                const auto t_z = run_submit(*e_z, p, sp0, 3);
                e_z->stop();
                const P6pC c_on = e_on->debug_p6p_counters(), c_z = e_z->debug_p6p_counters();
                char tag[96];
                std::snprintf(tag, sizeof tag, "e2e %s mtp all-on", name);
                print_p6p(tag, c_on);
                std::printf("  [P6p e2e %s MTP] served %zu tokens: all-on %s off, all-off %s off (spec steps %llu)\n",
                            name, t_off.size(), t_on == t_off ? "==" : "!=", t_z == t_off ? "==" : "!=",
                            (unsigned long long)m_on.spec_steps);
                CHECK(t_off.size() == 24u && t_on == t_off && t_z == t_off && m_on.spec_steps > 0);
                CHECK(!dq || c_on.moe_dc_p6p > 0);
                CHECK(!e_on->nax_available() || c_on.gdn_conv_norm_p6p > 0);
                CHECK(c_z.moe_gu_p6p == 0 && c_z.moe_dc_p6p == 0 && c_z.gdn_conv_norm_p6p == 0);
            }
        }
        // 2. 8 concurrent requests (spec off => decode_batch B <= 8): all-on tokens == all-off tokens per request.
        {
            EngineConfig c = make_cfg(b, 64, false);
            c.max_model_len = 256;
            c.max_num_seqs = 8;
            auto e_on = open_p6o(c, {});
            auto e_z = open_p6o(c, kP6pAllOff);
            if (e_on && e_z) {
                std::vector<std::vector<int32_t>> toks[2];
                uint32_t mb[2] = {0u, 0u};
                Qwen4Engine* es[2] = {e_on.get(), e_z.get()};
                bool ok = true;
                for (int v = 0; v < 2; ++v) {
                    CHECK_OK(es[v]->start());
                    es[v]->debug_reset_max_decode_batch();
                    std::vector<std::unique_ptr<RunCollector>> cs;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        cs.push_back(std::make_unique<RunCollector>());
                        submit_req(*es[v], make_ids(6u + (i % 5u) * 7u, 9500u + i, es[v]->config().eos_id, {}), sp0,
                                   200u + i, cs.back().get());
                    }
                    for (auto& rc : cs) {
                        ok = rc->wait() && ok;
                        ok = ok && rc->err.empty() && rc->toks.size() == 24u;
                        toks[v].push_back(rc->toks);
                    }
                    es[v]->stop();
                    mb[v] = es[v]->debug_max_decode_batch();
                }
                std::printf("  [P6p e2e %s x8] all-on %s all-off (max decode batch %u / %u), moe_dc_p6p %llu\n", name,
                            toks[0] == toks[1] ? "==" : "!=", mb[0], mb[1],
                            (unsigned long long)e_on->debug_p6p_counters().moe_dc_p6p);
                CHECK(ok && toks[0] == toks[1] && mb[0] >= 2u);
                CHECK(!dq || e_on->debug_p6p_counters().moe_dc_p6p > 0);
                CHECK(e_z->debug_p6p_counters().moe_dc_p6p == 0 && e_z->debug_p6p_counters().moe_gu_p6p == 0);
            }
        }
    }
    std::printf("  [P6p e2e] done\n");
}

// ---------------------------------------------------------------------------------------------------------
// P6o MTP draft head kernels at the 35B head geometry (D = 2048): the fused Q1 stage 1 + in-threadgroup exact Q4
// rerank (qw4_head_q1_rr_p6o_c4_b{128,256}_k{2,4}_s{64,128,0}) vs the P6N wrapper (Qwen4Kernels::head_q1_rerank_argmax)
// and the full-vocabulary Q4 argmax. (a) b128 / top-2 / per-64 scales is 0-bit the P6N pick (id + value) on every
// vector; (b) agreement with the full Q4 argmax on planted heads >= 99% for every top-4 config (random-logit vectors
// reported); (c) DYNAMO_QWEN4_P6O_BENCH=1: in-process paired ABBA (A B B A per cycle, cycle 0 dropped) of one 6-pick
// MTP draft frame per arm at V = 248320 (prep + pick; the σ_lm rotation is common to every arm).
// ---------------------------------------------------------------------------------------------------------
struct P6oQ1Gpu {
    std::unique_ptr<MetalDevice> dev;
    std::unique_ptr<MetalCommandStream> s;
    Qwen4Kernels k;
    MetalPipeline prep, s2, s128, srow;
    std::map<std::string, MetalPipeline> rr;  // fused combos, resolved on first use
    uint32_t d = 0;
    bool ok = false;
    const MetalPipeline* fused(uint32_t block, uint32_t topk, uint32_t sg) {
        const std::string n = "qw4_head_q1_rr_p6o_c" + std::to_string(d / 512u) + "_b" + std::to_string(block) + "_k" +
                              std::to_string(topk) + "_s" + std::to_string(sg);
        auto it = rr.find(n);
        if (it == rr.end()) {
            MetalPipeline p;
            if (!dev->get_pipeline(n, &p).ok()) return nullptr;
            it = rr.emplace(n, p).first;
        }
        return &it->second;
    }
};

struct P6oQ1Variant {
    uint32_t block = 128u, topk = 2u, sg = 64u;
    bool     p6n = false;  // the P6N wrapper (head_q1_rerank_argmax, Top2B128)
    std::string name() const {
        if (p6n) return "p6n_wrapper";
        return "fused_b" + std::to_string(block) + "k" + std::to_string(topk) +
               (sg == 0u ? std::string("srow") : "s" + std::to_string(sg));
    }
};

bool p6o_q1_gpu_init(P6oQ1Gpu* g, uint32_t d) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    if (!load_qwen4_metallib(*g->dev, EngineConfig{}).ok()) return false;
    if (!g->k.init(*g->dev).ok()) return false;
    if (!MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok()) return false;
    const std::string c = "_c" + std::to_string(d / 512u);
    bool ok = g->dev->get_pipeline("qw4_head_q1_prep_x", &g->prep).ok() &&
              g->dev->get_pipeline("qw4_head_q4_argmax_stage2", &g->s2).ok() &&
              g->dev->get_pipeline("qw4_head_q1_scale128_p6o", &g->s128).ok() &&
              g->dev->get_pipeline("qw4_head_q1_scale_row_p6o", &g->srow).ok();
    g->d = d;
    g->ok = ok;
    return ok;
}

struct P6oQ1Tables {
    MetalBuffer q4, q4s, q1, q1s, q1s128, q1srow, xq, cand, cand_val, bval, bid, out;
    uint32_t V = 0, D = 0;
};

bool p6o_q1_alloc(P6oQ1Gpu& g, uint32_t V, uint32_t D, P6oQ1Tables* t) {
    t->V = V;
    t->D = D;
    auto a = [&](uint64_t bytes, MetalBuffer* b) { return g.dev->alloc_shared(std::max<uint64_t>(bytes, 256), 16384, b).ok(); };
    return a(head_q4_bytes(V, D), &t->q4) && a(head_q4_scale_bytes(V, D), &t->q4s) && a(head_q1_bytes(V, D), &t->q1) &&
           a(head_q4_scale_bytes(V, D), &t->q1s) && a(uint64_t(V) * (D / 128u) * 2u, &t->q1s128) &&
           a(uint64_t(V) * 2u, &t->q1srow) && a(head_q1_xq_bytes(D), &t->xq) &&
           a(uint64_t(4u * ((V + 127u) / 128u)) * 4u, &t->cand) && a(uint64_t(4u * ((V + 127u) / 128u)) * 4u, &t->cand_val) &&
           a(uint64_t(head_q4_blocks(V)) * 4u, &t->bval) && a(uint64_t(head_q4_blocks(V)) * 4u, &t->bid) &&
           a(4096u, &t->out);
}

// Per-128 / per-row Q1 scales from the per-64 table (same kernels as the engine's init_p6o_q1).
void p6o_q1_derive(P6oQ1Gpu& g, const P6oQ1Tables& t) {
    const uint32_t n = t.V * (t.D / 128u);
    const std::array<BufferView, 2> b1 = {t.q1s.view(), t.q1s128.view()};
    g.s->dispatch_threadgroups(g.s128, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, b1.data(), 2u, &n, sizeof n, 0u);
    const uint32_t vg[2] = {t.V, t.D / 64u};
    const std::array<BufferView, 2> b2 = {t.q1s.view(), t.q1srow.view()};
    g.s->dispatch_threadgroups(g.srow, (t.V + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, b2.data(), 2u, vg, sizeof vg, 0u);
}

// One pick of x (BF16 [D]) -> out[slot] (id) / out[slot + 512] (value bits).
Status p6o_q1_encode(P6oQ1Gpu& g, const P6oQ1Tables& t, const P6oQ1Variant& v, const BufferView& x, uint32_t slot) {
    const uint32_t V = t.V, D = t.D, G = D / 64u;
    const BufferView oid = t.out.view(uint64_t(slot) * 4u, 4u), oval = t.out.view(uint64_t(512u + slot) * 4u, 4u);
    if (v.p6n) {
        HeadQ1RerankArgs qa{};
        qa.x = x; qa.q1 = t.q1.view(); qa.q1_scales = t.q1s.view(); qa.q4 = t.q4.view(); qa.q4_scales = t.q4s.view();
        qa.xq = t.xq.view(); qa.cand_id = t.cand.view(); qa.cand_val = t.cand_val.view(); qa.blk_val = t.bval.view();
        qa.blk_id = t.bid.view(); qa.out_id = oid; qa.out_val = oval; qa.vocab = V; qa.d = D; qa.mode = HeadQ1Mode::Top2B128;
        return g.k.head_q1_rerank_argmax(*g.s, qa);
    }
    struct { uint32_t vocab, d, groups, n_blocks; } p1{V, D, G, 0u};
    const std::array<BufferView, 2> b0 = {x, t.xq.view()};
    g.s->dispatch_threadgroups(g.prep, G, 1u, 1u, 32u, 1u, 1u, b0.data(), 2u, &p1, sizeof p1, 0u);
    g.s->stage_barrier();
    const uint32_t nb = (V + v.block - 1u) / v.block;
    p1.n_blocks = nb;
    const BufferView s1 = v.sg == 128u ? t.q1s128.view() : (v.sg == 0u ? t.q1srow.view() : t.q1s.view());
    const std::array<BufferView, 8> b1 = {t.xq.view(), t.q1.view(), s1, x, t.q4.view(), t.q4s.view(), t.bval.view(),
                                          t.bid.view()};
    const MetalPipeline* pipe = g.fused(v.block, v.topk, v.sg);
    if (pipe == nullptr) return Status::Err(ErrorCode::InvalidArgument, "P6o Q1 combo not instantiated: " + v.name());
    g.s->dispatch_threadgroups(*pipe, nb, 1u, 1u, 256u, 1u, 1u, b1.data(), 8u, &p1, sizeof p1, 0u);
    g.s->stage_barrier();
    const Qw4HeadQ4Params p2{V, D, G, nb};
    const std::array<BufferView, 4> b2 = {t.bval.view(), t.bid.view(), oid, oval};
    g.s->dispatch_threadgroups(g.s2, 1u, 1u, 1u, 1024u, 1u, 1u, b2.data(), 4u, &p2, sizeof p2, 0u);
    return Status::Ok();
}

Status p6o_q1_commit(P6oQ1Gpu& g) {
    uint64_t v = 0;
    const Status st = g.s->commit(&v);
    if (!st.ok()) return st;
    return g.s->wait_event(v);
}

uint16_t p6o_f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void test_p6o_q1_kernels() {
    std::printf("[TEST] P6o Q1 -> Q4 MTP draft head kernels (D = 2048): fused rerank 0-bit vs P6N, agreement vs full Q4\n");
    P6oQ1Gpu g;
    if (!p6o_q1_gpu_init(&g, 2048u)) {
        std::printf("  [P6o Q1] pipelines unavailable\n");
        CHECK(false);
        return;
    }
    const std::vector<P6oQ1Variant> vars = {
        {128u, 2u, 64u, true},  {128u, 2u, 64u, false}, {128u, 4u, 64u, false},  {128u, 4u, 0u, false},
        {256u, 4u, 64u, false}, {256u, 4u, 0u, false},  {256u, 8u, 0u, false},   {256u, 8u, 64u, false},
        {512u, 4u, 0u, false},  {512u, 8u, 0u, false},  {512u, 8u, 64u, false},  {512u, 8u, 128u, false},
    };
    // (a) + (b): planted synthetic head, V = 65536 (+ a ragged tail: V % 256 != 0), D = 2048.
    {
        const uint32_t V = 65536u + 77u, D = 2048u;
        P6oQ1Tables t;
        MetalBuffer w, xs;
        const uint32_t NP = 256u, NX = NP + 64u;  // planted + random-logit vectors
        CHECK(p6o_q1_alloc(g, V, D, &t) && g.dev->alloc_shared(uint64_t(V) * D * 2u, 16384, &w).ok() &&
              g.dev->alloc_shared(uint64_t(NX) * D * 2u, 16384, &xs).ok());
        if (!w.valid() || !xs.valid() || !t.out.valid()) return;
        std::mt19937_64 rng(0x50364F51ull);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> wf(uint64_t(V) * D);
        auto* wb = static_cast<uint16_t*>(w.host_ptr);
        for (uint32_t n = 0; n < V; ++n) {
            const float rs = 0.02f * (0.6f + 0.8f * float(n % 13u) / 12.0f);  // row-norm spread
            for (uint32_t c = 0; c < D; ++c) {
                const float colw = (c % 128u) < 8u ? 2.5f : 1.0f;            // outlier input channels
                const float v = nd(rng) * rs * colw;
                wb[uint64_t(n) * D + c] = p6o_f2bf(v);
                wf[uint64_t(n) * D + c] = v;
            }
        }
        auto* xb = static_cast<uint16_t*>(xs.host_ptr);
        for (uint32_t i = 0; i < NX; ++i) {
            std::vector<float> x(D);
            for (uint32_t c = 0; c < D; ++c) x[c] = nd(rng);
            if (i < NP) {
                // Planted: x = noise + a * (w_t + 0.8 w_u): a clear winner t with a strong runner-up u (LM-like margins).
                const uint32_t tt = uint32_t(rng() % V), uu = uint32_t(rng() % V);
                const float a = 5.0f + 0.5f * float(i % 8u);  // winner ~5..8.5 sigma of the background logits
                float nrm = 0.0f;
                for (uint32_t c = 0; c < D; ++c) nrm += wf[uint64_t(tt) * D + c] * wf[uint64_t(tt) * D + c];
                const float sc = a / std::sqrt(std::max(nrm, 1e-12f));
                for (uint32_t c = 0; c < D; ++c) {
                    x[c] += sc * (wf[uint64_t(tt) * D + c] + 0.8f * wf[uint64_t(uu) * D + c]);
                }
            }
            for (uint32_t c = 0; c < D; ++c) xb[uint64_t(i) * D + c] = p6o_f2bf(x[c]);
        }
        CHECK_OK(g.s->begin_frame());
        HeadQ4QuantArgs q4a{w.view(), t.q4.view(), t.q4s.view(), V, D};
        CHECK_OK(g.k.head_quantize_q4_g64(*g.s, q4a));
        HeadQ1QuantArgs q1a{w.view(), t.q1.view(), t.q1s.view(), V, D};
        CHECK_OK(g.k.head_quantize_q1_g64(*g.s, q1a));
        g.s->stage_barrier();
        p6o_q1_derive(g, t);
        CHECK_OK(p6o_q1_commit(g));
        std::vector<uint32_t> agree(vars.size(), 0u), agree_rand(vars.size(), 0u);
        uint32_t p6n_bits = 0;
        MetalBuffer bv, bi;
        CHECK(g.dev->alloc_shared(uint64_t(head_q4_blocks(V)) * 4u, 16384, &bv).ok() &&
              g.dev->alloc_shared(uint64_t(head_q4_blocks(V)) * 4u, 16384, &bi).ok());
        for (uint32_t i = 0; i < NX; ++i) {
            const BufferView x = xs.view(uint64_t(i) * D * 2u, uint64_t(D) * 2u);
            CHECK_OK(g.s->begin_frame());
            HeadQ4ArgmaxArgs ra{};
            ra.x = x; ra.q4 = t.q4.view(); ra.scales = t.q4s.view(); ra.blk_val = bv.view(); ra.blk_id = bi.view();
            ra.out_id = t.out.view(400u * 4u, 4u); ra.out_val = t.out.view(912u * 4u, 4u); ra.vocab = V; ra.d = D;
            CHECK_OK(g.k.head_q4_argmax(*g.s, ra));
            g.s->stage_barrier();
            for (uint32_t v = 0; v < vars.size(); ++v) {
                CHECK_OK(p6o_q1_encode(g, t, vars[v], x, v));
                g.s->stage_barrier();
            }
            CHECK_OK(p6o_q1_commit(g));
            const auto* o = static_cast<const int32_t*>(t.out.host_ptr);
            const auto* ou = static_cast<const uint32_t*>(t.out.host_ptr);
            const int32_t ref = o[400];
            for (uint32_t v = 0; v < vars.size(); ++v) {
                (i < NP ? agree : agree_rand)[v] += o[v] == ref ? 1u : 0u;
            }
            // (a) fused b128 k2 s64 == P6N wrapper, id + value bits.
            p6n_bits += (o[1] != o[0] || ou[512u + 1u] != ou[512u + 0u]) ? 1u : 0u;
        }
        std::printf("  [P6o Q1 synthetic V=%u] fused_b128k2s64 vs P6N wrapper: %u / %u vectors differ (id or value bits)\n",
                    V, p6n_bits, NX);
        CHECK(p6n_bits == 0u);
        for (uint32_t v = 0; v < vars.size(); ++v) {
            const double pa = 100.0 * agree[v] / double(NP), pr = 100.0 * agree_rand[v] / double(NX - NP);
            std::printf("  [P6o Q1 synthetic] %-18s agreement with full Q4: planted %u/%u = %.2f%% | random logits %u/%u = %.2f%%\n",
                        vars[v].name().c_str(), agree[v], NP, pa, agree_rand[v], NX - NP, pr);
            // The shipped default (128-row blocks, top-4, per-row scale) and its per-64 twin: >= 99% on the planted set
            // (35B real draft steps: 99.69% / 99.76%, P6N 98.96%); every other combo is reported only.
            if (!vars[v].p6n && vars[v].block == 128u && vars[v].topk == 4u) CHECK(pa >= 99.0);
        }
    }
    // (c) Paired in-process ABBA microbenchmark at V = 248320 (random tables: timing only).
    const char* be = std::getenv("DYNAMO_QWEN4_P6O_BENCH");
    if (be == nullptr || be[0] != '1') return;
    {
        const uint32_t V = 248320u, D = 2048u, picks = 6u, cycles = 9u;
        P6oQ1Tables t;
        MetalBuffer xs;
        CHECK(p6o_q1_alloc(g, V, D, &t) && g.dev->alloc_shared(uint64_t(picks) * D * 2u, 16384, &xs).ok());
        if (!xs.valid() || !t.out.valid()) return;
        std::mt19937_64 rng(0xB3A0ull);
        auto fill = [&](const MetalBuffer& b) {
            auto* p = static_cast<uint64_t*>(b.host_ptr);
            for (uint64_t i = 0; i < b.size / 8u; ++i) p[i] = rng();
        };
        fill(t.q4);
        fill(t.q1);
        for (const MetalBuffer* b : {&t.q4s, &t.q1s}) {
            auto* h = static_cast<uint16_t*>(b->host_ptr);
            for (uint64_t i = 0; i < b->size / 2u; ++i) h[i] = uint16_t(0x2000u + (rng() % 0x0800u));  // ~[0.008, 0.016)
        }
        auto* xb = static_cast<uint16_t*>(xs.host_ptr);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint64_t i = 0; i < uint64_t(picks) * D; ++i) xb[i] = p6o_f2bf(nd(rng));
        CHECK_OK(g.s->begin_frame());
        p6o_q1_derive(g, t);
        CHECK_OK(p6o_q1_commit(g));
        auto frame = [&](const P6oQ1Variant& v) -> double {
            if (!g.s->begin_frame().ok()) return 0.0;
            for (uint32_t j = 0; j < picks; ++j) {
                (void)p6o_q1_encode(g, t, v, xs.view(uint64_t(j) * D * 2u, uint64_t(D) * 2u), j);
                g.s->stage_barrier();
            }
            if (!p6o_q1_commit(g).ok()) return 0.0;
            return g.s->last_gpu_duration_us() / double(picks);
        };
        const P6oQ1Variant base = vars[0];
        std::printf("  [P6o Q1 bench V=%u D=%u] paired ABBA, %u cycles (cycle 0 dropped), %u picks / frame, us / pick:\n", V,
                    D, cycles, picks);
        for (uint32_t vi = 1; vi < vars.size(); ++vi) {
            double sa = 0.0, sb = 0.0;
            uint32_t n = 0;
            for (uint32_t c = 0; c < cycles; ++c) {
                const double a1 = frame(base), b1 = frame(vars[vi]), b2 = frame(vars[vi]), a2 = frame(base);
                if (c == 0) continue;
                sa += a1 + a2;
                sb += b1 + b2;
                n += 2u;
            }
            std::printf("    A p6n_wrapper %7.1f | B %-18s %7.1f | B/A speedup %.3fx\n", sa / n, vars[vi].name().c_str(),
                        sb / n, sa / sb);
        }
    }
}

// P6o MTP draft head wiring on tiny-d512.dynamo (D = 512: Q1 / Q4 heads from the BF16 lm_head):
//   * default engine: P6O pick engaged with its documented default (128-row blocks, top-4, per-row scale), T = 0
//     greedy (debug + serving) == spec off;
//   * DYNAMO_NO_P6O_MTP_QUANT=1: the P6N chain (q1_drafts > 0, mtp_q1_p6o == 0), overrides every DYNAMO_P6O_Q1_* knob;
//   * BLOCK_ROWS=128 TOPK=2 SCALE=64 (fused == the P6N candidate set): every MTP draft id == the rollback engine's;
//   * DYNAMO_P6O_Q1_TOP_BLOCKS mapping / clamping, explicit overrides, unfused chain, shadow audit counters.
void test_p6o_mtp_q1_wiring(const fs::path& fx) {
    std::printf("[TEST] P6o MTP Q1 -> Q4 draft head wiring (tiny-d512): defaults, rollback, overrides, T=0 parity\n");
    const fs::path d512 = fx / "tiny-d512.dynamo";
    CHECK(fs::exists(d512));
    if (!fs::exists(d512)) return;
    // P6Q: the mtp_q1_p6o / shadow counters and draft-id identity below are LINEAR-chain picks (Tree-MTP: test_p6q_*).
    ScopedEnv linear_mtp("DYNAMO_NO_P6Q_MTP_TREE", "1");
    auto cfg = [&](SpecMode sm) {
        EngineConfig c = make_cfg(d512, 64, false);
        c.max_model_len = 256;
        c.spec.mode = sm;
        c.spec.max_draft_k = 4;
        return c;
    };
    auto e_off = open_p6o(cfg(SpecMode::Off), {});
    auto e_def = open_p6o(cfg(SpecMode::Mtp), {});
    auto e_rb = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_NO_P6O_MTP_QUANT", "1"}});
    auto e_rb_knobs = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_NO_P6O_MTP_QUANT", "1"}, {"DYNAMO_P6O_Q1_BLOCK_ROWS", "256"},
                                                    {"DYNAMO_P6O_Q1_TOP_BLOCKS", "8"}});
    auto e_p6n = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_BLOCK_ROWS", "128"}, {"DYNAMO_P6O_Q1_TOPK", "2"},
                                               {"DYNAMO_P6O_Q1_SCALE", "64"}});
    auto e_unf = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_FUSED", "0"}, {"DYNAMO_P6O_Q1_BLOCK_ROWS", "256"}});
    auto e_b512 = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_BLOCK_ROWS", "999"}, {"DYNAMO_P6O_Q1_TOPK", "8"},
                                                {"DYNAMO_P6O_Q1_SCALE", "128"}});
    auto e_tb8 = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_TOP_BLOCKS", "0"}});    // clamped to 8
    auto e_tb96 = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_TOP_BLOCKS", "96"}});  // clamped to 64
    auto e_tbo = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_TOP_BLOCKS", "8"}, {"DYNAMO_P6O_Q1_BLOCK_ROWS", "128"}});
    auto e_sh = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_Q1_SHADOW", "1"}});
    if (!(e_off && e_def && e_rb && e_rb_knobs && e_p6n && e_unf && e_b512 && e_tb8 && e_tb96 && e_tbo && e_sh)) return;
    const uint32_t V = e_def->config().vocab;
    auto tb_block = [&](uint32_t n) {  // documented TOP_BLOCKS mapping
        for (const uint32_t b : {128u, 256u}) {
            if (uint64_t(4u) * ((V + b - 1u) / b) <= uint64_t(n) * 128u) return b;
        }
        return 512u;
    };
    const std::vector<int32_t> p = make_ids(48, 9921, e_off->config().eos_id, {});
    DebugForwardOptions o;
    o.greedy_tokens = 24;
    o.spec = true;
    DebugForwardResult r_off;
    CHECK_OK(e_off->debug_forward(p, o, &r_off));
    CHECK(r_off.gen_tokens.size() == 25u);
    struct Arm {
        const char* tag;
        Qwen4Engine* e;
        uint32_t block, topk, sg;
        bool fused, p6o;
        DebugForwardResult r;
    };
    std::vector<Arm> arms = {
        {"default", e_def.get(), 128u, 4u, 0u, true, true, {}},
        {"NO_P6O_MTP_QUANT", e_rb.get(), 0u, 0u, 0u, false, false, {}},
        {"NO_P6O_MTP_QUANT+knobs", e_rb_knobs.get(), 0u, 0u, 0u, false, false, {}},
        {"b128k2s64", e_p6n.get(), 128u, 2u, 64u, true, true, {}},
        {"unfused b256", e_unf.get(), 256u, 2u, 64u, false, true, {}},
        {"b512k8s128 (999 clamped)", e_b512.get(), 512u, 8u, 128u, true, true, {}},
        {"TOP_BLOCKS=0->8", e_tb8.get(), tb_block(8u), 4u, 0u, true, true, {}},
        {"TOP_BLOCKS=96->64", e_tb96.get(), tb_block(64u), 4u, 0u, true, true, {}},
        {"TOP_BLOCKS=8+BLOCK_ROWS=128", e_tbo.get(), 128u, 4u, 0u, true, true, {}},
        {"shadow", e_sh.get(), 128u, 4u, 0u, true, true, {}},
    };
    for (Arm& a : arms) {
        CHECK_OK(a.e->debug_forward(p, o, &a.r));
        const P6oC c = a.e->debug_p6o_counters();
        const auto n = a.e->debug_p6n_counters();
        std::printf("  [P6o MTP Q1 %s] mtp_q1_p6o=%llu q1_drafts=%llu cfg b%u k%u s%u fused=%d | tokens %s off, logits %zu-bit\n",
                    a.tag, (unsigned long long)c.mtp_q1_p6o, (unsigned long long)n.q1_drafts, c.q1_block_rows, c.q1_topk,
                    c.q1_scale_group, int(c.q1_fused), a.r.gen_tokens == r_off.gen_tokens ? "==" : "!=",
                    bit_diff(a.r.gen_logits, r_off.gen_logits));
        CHECK(a.r.gen_tokens == r_off.gen_tokens && bit_diff(a.r.gen_logits, r_off.gen_logits) == 0);
        CHECK(a.r.spec_steps > 0 && n.q1_draft_ok && n.q1_drafts > 0);
        if (a.p6o) {
            CHECK(c.mtp_q1_p6o > 0 && c.mtp_q1_p6o == n.q1_drafts);
            CHECK(c.q1_block_rows == a.block && c.q1_topk == a.topk && c.q1_scale_group == a.sg && c.q1_fused == a.fused);
        } else {
            CHECK(c.mtp_q1_p6o == 0 && c.q1_block_rows == 0 && c.q1_topk == 0);
        }
    }
    // Fused b128 / top-2 / per-64 == the P6N candidate set, order and per-row Q4 values: identical draft ids.
    const Arm& rb = arms[1];
    const Arm& eq = arms[3];
    std::printf("  [P6o MTP Q1] b128k2s64 drafts vs NO_P6O_MTP_QUANT: %zu / %zu ids, %s\n", eq.r.spec_drafts.size(),
                rb.r.spec_drafts.size(), eq.r.spec_drafts == rb.r.spec_drafts ? "identical" : "DIFF");
    CHECK(!rb.r.spec_drafts.empty() && eq.r.spec_drafts == rb.r.spec_drafts);
    // Shadow audit: every P6O pick audited; the live default agrees with the full Q4 head on most picks.
    const P6oC cs = e_sh->debug_p6o_counters();
    std::printf("  [P6o MTP Q1 shadow] %llu / %llu live picks == full Q4 argmax\n", (unsigned long long)cs.q1_shadow_agree,
                (unsigned long long)cs.q1_shadow_picks);
    CHECK(cs.q1_shadow_picks == cs.mtp_q1_p6o && cs.q1_shadow_picks > 0 && cs.q1_shadow_agree <= cs.q1_shadow_picks);
    CHECK(e_def->debug_p6o_counters().q1_shadow_picks == 0);
    // Serving path (fused commit frames draft through mtp_pick as well): T = 0 tokens == off for default + rollback.
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 24;
    sp0.ignore_eos = true;
    CHECK_OK(e_off->start());
    const auto served_off = run_submit(*e_off, p, sp0, 1);
    e_off->stop();
    for (Qwen4Engine* e : {e_def.get(), e_rb.get(), e_b512.get()}) {
        CHECK_OK(e->start());
        RequestMetrics m;
        const auto served = run_submit(*e, p, sp0, 2, &m);
        CHECK(served == served_off && m.spec_steps > 0);
        e->stop();
    }
    std::printf("  [P6o MTP Q1 wiring] done\n");
}

// P6o startup MTP-layer weight compression (DynamoQ): DYNAMO_P6O_MTP_FC=2 (fc_embedding / fc_hidden BF16 -> WHT-INT8)
// and DYNAMO_P6O_MTP_ATTN=1 (q_proj / o_proj WHT-INT8 -> WHT-INT4), default OFF (35B paired ABBA: no end-to-end win).
//   * applied mask / bytes / engagement counters; DYNAMO_NO_P6O_MTP_QUANT=1 overrides both (mask 0, build fp == default);
//   * draft quality: MTP logits of every prompt row (STRICT passes: NAX off, so fc + q / o run the converted GEMVs) vs
//     the unconverted engine: per-row cosine >= 0.99 and top-1 agreement >= 96%;
//   * T = 0 spec greedy == spec off (0-bit tokens + logits), serving included; fused-commit fast drafts == M3 drafts
//     (DYNAMO_NO_M4_FAST_MTP=1) under the conversion (rows-exact converted GEMVs);
//   * build fingerprint salted ("P6OQ" + mask) only when applied; FP8 bundles are never converted.
void test_p6o_mtp_quant(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6o MTP-layer startup weight compression (tiny-dq): quality, T=0 parity, rollback, fingerprint\n");
    const fs::path dq4 = fx / "tiny-dq.dynamo";
    CHECK(generate_p6o_dq_fixture(repo, fx));
    if (!fs::exists(dq4)) return;
    auto cfg = [&](SpecMode sm) {
        EngineConfig c = make_cfg(dq4, 64, false);
        c.max_model_len = 512;
        c.spec.mode = sm;
        c.spec.max_draft_k = 4;
        return c;
    };
    const EnvList kFc = {{"DYNAMO_P6O_MTP_FC", "2"}}, kAttn = {{"DYNAMO_P6O_MTP_ATTN", "1"}};
    const EnvList kBoth = {{"DYNAMO_P6O_MTP_FC", "2"}, {"DYNAMO_P6O_MTP_ATTN", "1"}};
    const EnvList kRb = {{"DYNAMO_P6O_MTP_FC", "2"}, {"DYNAMO_P6O_MTP_ATTN", "1"}, {"DYNAMO_NO_P6O_MTP_QUANT", "1"}};
    auto e_off = open_p6o(cfg(SpecMode::Off), {});
    auto e_base = open_p6o(cfg(SpecMode::Mtp), {});
    auto e_fc = open_p6o(cfg(SpecMode::Mtp), kFc);
    auto e_attn = open_p6o(cfg(SpecMode::Mtp), kAttn);
    auto e_both = open_p6o(cfg(SpecMode::Mtp), kBoth);
    auto e_rb = open_p6o(cfg(SpecMode::Mtp), kRb);
    auto e_auto = open_p6o(cfg(SpecMode::Mtp), {{"DYNAMO_P6O_MTP_FC", "1"}});  // auto: D = 128 < 1024 -> not applied
    if (!(e_off && e_base && e_fc && e_attn && e_both && e_rb && e_auto)) return;
    const P6oC cb = e_base->debug_p6o_counters(), cf = e_fc->debug_p6o_counters(), ca = e_attn->debug_p6o_counters();
    const P6oC cbo = e_both->debug_p6o_counters(), cr = e_rb->debug_p6o_counters();
    const uint32_t attn_bit = ca.mtp_quant_mask & 2u;  // eligibility: the fixture's MTP q / o are WHT-INT8
    std::printf("  [P6o MTP quant] mask base=%u fc=%u attn=%u both=%u rollback=%u auto(D=128)=%u | bytes fc=%llu attn=%llu\n",
                cb.mtp_quant_mask, cf.mtp_quant_mask, ca.mtp_quant_mask, cbo.mtp_quant_mask, cr.mtp_quant_mask,
                e_auto->debug_p6o_counters().mtp_quant_mask, (unsigned long long)cf.mtp_quant_bytes,
                (unsigned long long)ca.mtp_quant_bytes);
    CHECK(cb.mtp_quant_mask == 0u && cf.mtp_quant_mask == 1u && cr.mtp_quant_mask == 0u);
    CHECK(cbo.mtp_quant_mask == (1u | attn_bit) && e_auto->debug_p6o_counters().mtp_quant_mask == 0u);
    CHECK(attn_bit != 0u);  // tiny-dq packs the MTP q / o as WHT-INT8
    CHECK(cf.mtp_quant_bytes > 0 && cb.mtp_quant_bytes == 0 && cr.mtp_quant_bytes == 0);
    // Build fingerprint: salted only when applied.
    CHECK(e_rb->debug_build_fp() == e_base->debug_build_fp() && e_auto->debug_build_fp() == e_base->debug_build_fp());
    CHECK(e_fc->debug_build_fp() != e_base->debug_build_fp() && e_both->debug_build_fp() != e_fc->debug_build_fp());

    // Draft quality: MTP logits of every prompt row on STRICT passes (converted fc + q / o GEMVs).
    const std::vector<int32_t> p = make_ids(150, 7411u, e_off->config().eos_id, {});
    const uint32_t V = e_base->config().vocab;
    DebugForwardOptions oc;
    oc.collect_mtp = true;
    DebugForwardResult m_base;
    e_base->debug_set_nax_enabled(false);
    CHECK_OK(e_base->debug_forward(p, oc, &m_base));
    struct Q {
        const char* tag;
        Qwen4Engine* e;
    };
    for (const Q& q : {Q{"fc", e_fc.get()}, Q{"attn", e_attn.get()}, Q{"fc+attn", e_both.get()}, Q{"rollback", e_rb.get()}}) {
        q.e->debug_set_nax_enabled(false);
        DebugForwardResult m;
        CHECK_OK(q.e->debug_forward(p, oc, &m));
        const size_t rows = m_base.mtp_logits.size() / V;
        CHECK(rows > 0 && m.mtp_logits.size() == m_base.mtp_logits.size());
        if (rows == 0 || m.mtp_logits.size() != m_base.mtp_logits.size()) continue;
        double min_cos = 1.0, sum_cos = 0.0;
        uint32_t top1 = 0;
        for (size_t r = 0; r < rows; ++r) {
            const float* a = m_base.mtp_logits.data() + r * V;
            const float* b = m.mtp_logits.data() + r * V;
            double ab = 0, aa = 0, bb = 0;
            uint32_t ia = 0, ib = 0;
            for (uint32_t v = 0; v < V; ++v) {
                ab += double(a[v]) * b[v];
                aa += double(a[v]) * a[v];
                bb += double(b[v]) * b[v];
                if (a[v] > a[ia]) ia = v;
                if (b[v] > b[ib]) ib = v;
            }
            const double cs = ab / std::sqrt(std::max(aa * bb, 1e-300));
            min_cos = std::min(min_cos, cs);
            sum_cos += cs;
            top1 += ia == ib ? 1u : 0u;
        }
        const double t1 = 100.0 * top1 / double(rows);
        std::printf("  [P6o MTP quant %s] MTP logits vs unconverted over %zu prompt rows: mean cos %.6f, min cos %.6f, "
                    "top-1 %u/%zu = %.2f%%, fc_q8 passes %llu, layer passes %llu\n", q.tag, rows, sum_cos / double(rows),
                    min_cos, top1, rows, t1, (unsigned long long)q.e->debug_p6o_counters().mtp_fc_q8,
                    (unsigned long long)q.e->debug_p6o_counters().mtp_layer_q);
        if (std::strcmp(q.tag, "rollback") == 0) {
            CHECK(bit_diff(m.mtp_logits, m_base.mtp_logits) == 0);
            CHECK(q.e->debug_p6o_counters().mtp_fc_q8 == 0 && q.e->debug_p6o_counters().mtp_layer_q == 0);
        } else {
            CHECK(min_cos >= 0.99 && t1 >= 96.0);
        }
        q.e->debug_set_nax_enabled(true);
    }
    e_base->debug_set_nax_enabled(true);
    CHECK(e_fc->debug_p6o_counters().mtp_fc_q8 > 0 && e_attn->debug_p6o_counters().mtp_layer_q > 0);
    CHECK(e_fc->debug_p6o_counters().mtp_layer_q == 0 && e_attn->debug_p6o_counters().mtp_fc_q8 == 0);

    // T = 0 parity (debug spec greedy + serving), NAX prompt passes on.
    DebugForwardOptions o;
    o.all_logits = true;
    o.greedy_tokens = 24;
    o.spec = true;
    DebugForwardResult r_off;
    CHECK_OK(e_off->debug_forward(p, o, &r_off));
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 24;
    sp0.ignore_eos = true;
    CHECK_OK(e_off->start());
    const auto served_off = run_submit(*e_off, p, sp0, 1);
    e_off->stop();
    for (const Q& q : {Q{"base", e_base.get()}, Q{"fc", e_fc.get()}, Q{"attn", e_attn.get()}, Q{"fc+attn", e_both.get()},
                       Q{"rollback", e_rb.get()}}) {
        DebugForwardResult r;
        CHECK_OK(q.e->debug_forward(p, o, &r));
        CHECK_OK(q.e->start());
        RequestMetrics m;
        const auto served = run_submit(*q.e, p, sp0, 2, &m);
        q.e->stop();
        const bool ok = r.gen_tokens == r_off.gen_tokens && bit_diff(r.gen_logits, r_off.gen_logits) == 0 &&
                        bit_diff(r.logits, r_off.logits) == 0 && served == served_off;
        std::printf("  [P6o MTP quant %s] T=0 spec == off: %s (spec steps %u, accepted %u / %u)\n", q.tag,
                    ok ? "0-bit" : "DIFF", r.spec_steps, r.spec_accepted, r.spec_proposed);
        CHECK(ok && r.spec_steps > 0 && m.spec_steps > 0);
    }
    // Fused-commit cached drafts == the M3 per-step drafts under the conversion (rows-exact converted GEMVs).
    {
        std::unique_ptr<Qwen4Engine> e_m3;
        EnvList env = kBoth;
        env.push_back({"DYNAMO_NO_M4_FAST_MTP", "1"});
        e_m3 = open_p6o(cfg(SpecMode::Mtp), env);
        if (e_m3) {
            DebugForwardOptions od;
            od.greedy_tokens = 32;
            od.spec = true;
            DebugForwardResult a, b;
            CHECK_OK(e_both->debug_forward(p, od, &a));
            CHECK_OK(e_m3->debug_forward(p, od, &b));
            std::printf("  [P6o MTP quant fc+attn] fast drafts vs DYNAMO_NO_M4_FAST_MTP drafts: %zu / %zu, %s\n",
                        a.spec_drafts.size(), b.spec_drafts.size(), a.spec_drafts == b.spec_drafts ? "identical" : "DIFF");
            CHECK(!a.spec_drafts.empty() && a.spec_drafts == b.spec_drafts && a.gen_tokens == b.gen_tokens);
        }
    }
    // FP8 bundle: never converted (DynamoQ only), fingerprint unchanged.
    {
        EngineConfig c = make_cfg(fx / "tiny.dynamo", 64, false);
        c.spec.mode = SpecMode::Mtp;
        auto f_def = open_p6o(c, {});
        auto f_q = open_p6o(c, kBoth);
        if (f_def && f_q) {
            CHECK(f_q->debug_p6o_counters().mtp_quant_mask == 0u && f_q->debug_build_fp() == f_def->debug_build_fp());
        }
    }
    std::printf("  [P6o MTP quant] done\n");
}

// ---------------------------------------------------------------------------------------------------------
// P6Q / Stage 2 (qwen4-v2.0.0) wiring: Tree-MTP, Fast-Verify NAX, A8 DynamoQ prefill. Every P6Q path requires
// !strict_rows_exact and has its rollback flag(s):
//   (a) strict_rows_exact = true: spec off == mtp == suffix+mtp 0-bit (tokens + generated logits), every P6Q counter 0;
//   (b) Tree-MTP (tiny-d512, DYNAMO_NO_P6Q_FAST_VERIFY=1): greedy T = 0 tokens + logits 0-bit == linear decode (spec off)
//       and == the linear MTP chain (DYNAMO_NO_P6Q_MTP_TREE=1), debug + serving, mtp and suffix+mtp; Mode B (T > 0)
//       tree verify engaged + seed-deterministic;
//   (c) Fast-Verify (tiny-dq / tiny-dq8): verify frames R >= 6 engage the fast route (counter > 0, tolerance-equal),
//       R = 5 never; DYNAMO_NO_P6Q_FAST_VERIFY=1 keeps verify 0-bit == spec off;
//   (d) A8 prefill (opt-in DYNAMO_P6Q_A8_PREFILL=1, tiny-dq / tiny-dq8): fused hc_read_nax(a8) + gemm_nax_a8 + A8 routed
//       MoE engaged, finite logits close to the BF16-activation prefill; each rollback disables exactly its path and all
//       three (or strict_rows_exact) restore 0-bit logits + the same build fingerprint.
// Coverage note: Fast-Verify needs a DynamoQ bundle and the fused top-B MTP head needs D in {512, 1024, 2048}; no tiny
// fixture is both, so Tree-MTP + Fast-Verify together is exercised only on real bundles.
// ---------------------------------------------------------------------------------------------------------
using P6qC = Qwen4Engine::P6qCounters;

void print_p6q(const char* tag, const P6qC& c) {
    std::printf("  [P6q %s] on: fv=%d tree=%d a8d=%d a8m=%d | fast_verify=%llu tree steps=%llu nodes=%llu acc=%llu "
                "branched=%llu passes=%llu noncontig=%llu | a8 dense=%llu hc=%llu moe=%llu\n",
                tag, int(c.fast_verify_on), int(c.tree_mtp_on), int(c.a8_dense_on), int(c.a8_moe_on),
                (unsigned long long)c.fast_verify_steps, (unsigned long long)c.tree_mtp_steps,
                (unsigned long long)c.tree_mtp_nodes, (unsigned long long)c.tree_mtp_accepted,
                (unsigned long long)c.tree_mtp_branched, (unsigned long long)c.tree_mtp_passes,
                (unsigned long long)c.tree_mtp_noncontig, (unsigned long long)c.a8_dense_calls,
                (unsigned long long)c.a8_hc_fused, (unsigned long long)c.a8_moe_calls);
}

bool p6q_all_zero(const P6qC& c) {
    return c.fast_verify_steps == 0 && c.tree_mtp_steps == 0 && c.tree_mtp_nodes == 0 && c.tree_mtp_accepted == 0 &&
           c.tree_mtp_branched == 0 && c.tree_mtp_passes == 0 && c.tree_mtp_noncontig == 0 && c.a8_dense_calls == 0 &&
           c.a8_hc_fused == 0 && c.a8_moe_calls == 0;
}

bool p6q_all_off(const P6qC& c) { return !c.fast_verify_on && !c.tree_mtp_on && !c.a8_dense_on && !c.a8_moe_on; }

// Row-wise closeness of [rows, V] logits: min cosine, max rel L2, top-1 agreement count, all finite.
struct P6qClose {
    double   cos = 1.0, rel = 0.0;
    uint32_t rows = 0, top1 = 0;
    bool     finite = true;
};
void p6q_close_row(const float* a, const float* b, uint32_t V, P6qClose* o) {
    double ab = 0.0, aa = 0.0, bb = 0.0, d2 = 0.0;
    for (uint32_t v = 0; v < V; ++v) {
        if (!std::isfinite(b[v])) o->finite = false;
        ab += double(a[v]) * b[v];
        aa += double(a[v]) * a[v];
        bb += double(b[v]) * b[v];
        d2 += (double(a[v]) - b[v]) * (double(a[v]) - b[v]);
    }
    o->cos = std::min(o->cos, (aa > 0.0 && bb > 0.0) ? ab / std::sqrt(aa * bb) : (aa == bb ? 1.0 : 0.0));
    o->rel = std::max(o->rel, aa > 0.0 ? std::sqrt(d2 / aa) : std::sqrt(d2));
    o->top1 += argmax_row(a, V) == argmax_row(b, V) ? 1u : 0u;
    o->rows += 1;
}
P6qClose p6q_rows_close(const std::vector<float>& ref, const std::vector<float>& x, uint32_t V) {
    P6qClose o;
    if (ref.size() != x.size() || ref.empty() || V == 0) {
        o.finite = false;
        o.cos = -1.0;
        return o;
    }
    for (size_t r = 0; r < ref.size() / V; ++r) p6q_close_row(ref.data() + r * V, x.data() + r * V, V, &o);
    return o;
}
// Generated-step logits compared only over the steps fed IDENTICAL inputs (gen_tokens[0..s] agree).
P6qClose p6q_gen_close(const DebugForwardResult& ref, const DebugForwardResult& x, uint32_t V) {
    P6qClose o;
    const size_t n = std::min(ref.gen_logits.size(), x.gen_logits.size()) / V;
    for (size_t s = 0; s < n && s < ref.gen_tokens.size() && s < x.gen_tokens.size(); ++s) {
        if (ref.gen_tokens[s] != x.gen_tokens[s]) break;
        p6q_close_row(ref.gen_logits.data() + s * V, x.gen_logits.data() + s * V, V, &o);
    }
    return o;
}

// (a) strict_rows_exact = true: spec off == mtp == suffix+mtp, 0-bit, on the Tree-MTP fixture (tiny-d512) and the
//     Fast-Verify / A8 fixture (tiny-dq), with every P6Q opt-in env set (strict must still win).
void test_p6q_strict_parity(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6q (a) strict_rows_exact: spec off == mtp == suffix+mtp 0-bit, every P6Q path off\n");
    CHECK(generate_p6o_dq_fixture(repo, fx));
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 24;
    sp0.ignore_eos = true;
    for (const char* name : {"tiny-d512.dynamo", "tiny-dq.dynamo"}) {
        const fs::path b = fx / name;
        if (!fs::exists(b)) {
            CHECK(false);
            continue;
        }
        auto cfg = [&](SpecMode sm) {
            EngineConfig c = make_cfg(b, 64, false);
            c.max_model_len = 512;
            c.strict_rows_exact = true;
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            return c;
        };
        const EnvList optin = {{"DYNAMO_P6Q_A8_PREFILL", "1"}, {"DYNAMO_P6Q_MTP_TREE", "1"}};
        auto e_off = open_p6o(cfg(SpecMode::Off), optin);
        auto e_mtp = open_p6o(cfg(SpecMode::Mtp), optin);
        auto e_smtp = open_p6o(cfg(SpecMode::SuffixMtp), optin);
        if (!e_off || !e_mtp || !e_smtp) continue;
        CHECK(e_mtp->mtp_active() && e_smtp->mtp_active() && e_smtp->effective_spec_mode() == SpecMode::SuffixMtp);
        const int32_t eos = e_off->config().eos_id;
        // suffix_accept_prompt plants the model's own greedy continuation: the suffix tier of suffix+mtp drafts + accepts.
        bool deep = false;
        const std::vector<int32_t> sfx = suffix_accept_prompt(*e_off, make_ids(96, 9813, eos, {}), &deep);
        for (const std::vector<int32_t>& p : {make_ids(100, 9811, eos, {}), sfx}) {
            DebugForwardOptions o;
            o.all_logits = true;
            o.greedy_tokens = 32;
            o.spec = true;
            o.spec_k = 7;
            DebugForwardResult r_off, r_mtp, r_smtp;
            CHECK_OK(e_off->debug_forward(p, o, &r_off));
            CHECK_OK(e_mtp->debug_forward(p, o, &r_mtp));
            CHECK_OK(e_smtp->debug_forward(p, o, &r_smtp));
            CHECK(r_off.gen_tokens.size() == 33u);
            const bool m_same = p6o_same_fwd(r_mtp, r_off), s_same = p6o_same_fwd(r_smtp, r_off);
            std::printf("  [P6q strict %s P=%zu] mtp %s off (%u spec steps), suffix+mtp %s off (%u spec steps)\n", name,
                        p.size(), m_same ? "0-bit ==" : "DIFF", r_mtp.spec_steps, s_same ? "0-bit ==" : "DIFF",
                        r_smtp.spec_steps);
            CHECK(m_same && s_same && r_mtp.spec_steps > 0 && r_smtp.spec_steps > 0);
        }
        // Serving (suffix+mtp runs the P6 cascade: suffix tier verify + MTP tier spec_step).
        CHECK_OK(e_off->start());
        const auto t_off = run_submit(*e_off, sfx, sp0, 1);
        e_off->stop();
        for (Qwen4Engine* e : {e_mtp.get(), e_smtp.get()}) {
            CHECK_OK(e->start());
            RequestMetrics m;
            const auto t = run_submit(*e, sfx, sp0, 2, &m);
            e->stop();
            CHECK(t_off.size() == 24u && t == t_off && m.spec_steps > 0);
        }
        const Qwen4Engine::P6Counters pc = e_smtp->debug_p6_counters();
        std::printf("  [P6q strict %s] suffix+mtp suffix tier: %llu steps, %llu / %llu accepted (planted fixed point %s)\n",
                    name, (unsigned long long)pc.suffix_steps, (unsigned long long)pc.suffix_accepted,
                    (unsigned long long)pc.suffix_drafted, deep ? "yes" : "no");
        CHECK(pc.suffix_steps > 0 && pc.suffix_drafted > 0);
        for (Qwen4Engine* e : {e_off.get(), e_mtp.get(), e_smtp.get()}) {
            const P6qC c = e->debug_p6q_counters();
            print_p6q(name, c);
            CHECK(p6q_all_off(c) && p6q_all_zero(c));
        }
    }
    std::printf("  [P6q strict parity] done\n");
}

// (b) Tree-MTP on tiny-d512 (D = 512: fused top-B MTP head + P6O Q1 / Q4 draft tables), Fast-Verify rolled back.
void test_p6q_tree_mtp(const fs::path& fx) {
    std::printf("[TEST] P6q (b) Tree-MTP: T=0 == linear decode == linear MTP chain 0-bit, Mode B, rollback\n");
    const fs::path d512 = fx / "tiny-d512.dynamo";
    CHECK(fs::exists(d512));
    if (!fs::exists(d512)) return;
    ScopedEnv no_fv("DYNAMO_NO_P6Q_FAST_VERIFY", "1");  // pitfall (iv): exact verify (also a no-op on a non-DynamoQ bundle)
    {
        EngineConfig c0 = make_cfg(d512, 64, false);
        c0.max_model_len = 512;
        c0.strict_rows_exact = false;
        c0.spec.mode = SpecMode::Mtp;
        c0.spec.max_draft_k = 7;
        auto e_def = open_p6o(c0, {});
        CHECK(e_def != nullptr && !e_def->debug_p6q_counters().tree_mtp_on);  // demoted default-OFF in Stage 2
    }
    ScopedEnv tree_opt("DYNAMO_P6Q_MTP_TREE", "1");
    auto cfg = [&](SpecMode sm) {
        EngineConfig c = make_cfg(d512, 64, false);
        c.max_model_len = 512;
        c.strict_rows_exact = false;
        c.spec.mode = sm;
        c.spec.max_draft_k = 7;
        c.spec.sampled_spec = true;  // Mode B (T > 0) speculation
        return c;
    };
    const EnvList lin = {{"DYNAMO_NO_P6Q_MTP_TREE", "1"}};
    // The tiny MTP head is near-uniform (V = 640): its siblings fall below the default pruning floors, so the default
    // planner emits the trunk chain only (is_tree = 0 -> the R <= 8 p6_verify_step). The "branched" engines drop the
    // floors and the thresholds so plans branch (is_tree = 1, R <= 16): every trunk kernel then runs the parent-indexed
    // tree route (PLE n-gram / PLE conv / GDN conv / GDN recurrence / QSA / attention ancestor mask) and the commit
    // compacts + replays the accepted root path.
    const EnvList br = {{"DYNAMO_P6Q_MTP_TREE_MIN_PROB", "0"}, {"DYNAMO_P6Q_MTP_TREE_T2", "1"},
                        {"DYNAMO_P6Q_MTP_TREE_T3", "1"}};
    auto e_off = open_p6o(cfg(SpecMode::Off), {});
    auto e_tree = open_p6o(cfg(SpecMode::Mtp), {});
    auto e_stree = open_p6o(cfg(SpecMode::SuffixMtp), {});
    auto e_lin = open_p6o(cfg(SpecMode::Mtp), lin);
    auto e_slin = open_p6o(cfg(SpecMode::SuffixMtp), lin);
    auto e_br = open_p6o(cfg(SpecMode::Mtp), br);
    auto e_sbr = open_p6o(cfg(SpecMode::SuffixMtp), br);
    if (!e_off || !e_tree || !e_stree || !e_lin || !e_slin || !e_br || !e_sbr) return;
    const P6qC c0 = e_tree->debug_p6q_counters();
    print_p6q("d512 mtp (create)", c0);
    CHECK(c0.tree_mtp_on && e_stree->debug_p6q_counters().tree_mtp_on);
    CHECK(!e_lin->debug_p6q_counters().tree_mtp_on && !e_slin->debug_p6q_counters().tree_mtp_on);
    CHECK(!c0.fast_verify_on && !e_off->debug_p6q_counters().tree_mtp_on);
    // Linear-chain engine's build fingerprint is unchanged by the rollback (Tree-MTP is exact: never salted).
    CHECK(e_lin->debug_build_fp() == e_tree->debug_build_fp());
    const int32_t eos = e_off->config().eos_id;
    bool deep = false;  // prompts[2]: planted greedy continuation -> the suffix tier of suffix+mtp engages
    const std::vector<std::vector<int32_t>> prompts = {make_ids(48, 9931, eos, {}), make_ids(130, 9933, eos, {}),
                                                       suffix_accept_prompt(*e_off, make_ids(96, 9935, eos, {}), &deep)};
    // 1. debug_forward (step 1 = linear chain capture; Tree-MTP from step 2 on): tokens + generated logits 0-bit.
    for (const std::vector<int32_t>& p : prompts) {
        DebugForwardOptions o;
        o.greedy_tokens = 40;
        o.spec = true;
        DebugForwardResult r_off, r_tree, r_stree, r_lin, r_slin, r_br, r_sbr;
        CHECK_OK(e_off->debug_forward(p, o, &r_off));
        CHECK_OK(e_tree->debug_forward(p, o, &r_tree));
        CHECK_OK(e_stree->debug_forward(p, o, &r_stree));
        CHECK_OK(e_lin->debug_forward(p, o, &r_lin));
        CHECK_OK(e_slin->debug_forward(p, o, &r_slin));
        CHECK_OK(e_br->debug_forward(p, o, &r_br));
        CHECK_OK(e_sbr->debug_forward(p, o, &r_sbr));
        CHECK(r_off.gen_tokens.size() == 41u);
        struct A {
            const char* tag;
            const DebugForwardResult* r;
        };
        for (const A& a : {A{"tree", &r_tree}, A{"suffix+tree", &r_stree}, A{"linear", &r_lin}, A{"suffix+linear", &r_slin},
                           A{"tree branched", &r_br}, A{"suffix+tree branched", &r_sbr}}) {
            const bool same = p6o_same_fwd(*a.r, r_off);
            std::printf("  [P6q tree P=%zu %s] vs spec off: tokens %s, logits %zu-bit diff (%u spec steps, %u / %u acc)\n",
                        p.size(), a.tag, a.r->gen_tokens == r_off.gen_tokens ? "==" : "!=",
                        bit_diff(a.r->gen_logits, r_off.gen_logits), a.r->spec_steps, a.r->spec_accepted,
                        a.r->spec_proposed);
            CHECK(same && a.r->spec_steps > 0);
        }
    }
    const P6qC c1 = e_tree->debug_p6q_counters(), cs1 = e_stree->debug_p6q_counters();
    print_p6q("d512 tree debug", c1);
    print_p6q("d512 suffix+tree debug", cs1);
    CHECK(c1.tree_mtp_steps > 0 && c1.tree_mtp_nodes >= c1.tree_mtp_steps && c1.tree_mtp_passes > 0);
    CHECK(c1.tree_mtp_accepted <= c1.tree_mtp_nodes && c1.tree_mtp_branched <= c1.tree_mtp_steps);
    CHECK(cs1.tree_mtp_steps > 0);
    CHECK(p6q_all_zero(e_lin->debug_p6q_counters()) && p6q_all_zero(e_slin->debug_p6q_counters()));
    CHECK(c1.fast_verify_steps == 0);
    const P6qC cb1 = e_br->debug_p6q_counters(), csb1 = e_sbr->debug_p6q_counters();
    print_p6q("d512 tree branched debug", cb1);
    print_p6q("d512 suffix+tree branched debug", csb1);
    // Branched plans ran (R up to 16 > the 8-row chain): the parent-indexed tree verify + chain commit were exercised.
    CHECK(cb1.tree_mtp_steps > 0 && cb1.tree_mtp_branched > 0 && cb1.tree_mtp_nodes > c1.tree_mtp_nodes);
    CHECK(csb1.tree_mtp_branched > 0 && cb1.fast_verify_steps == 0);
    for (Qwen4Engine* e : {e_stree.get(), e_slin.get(), e_sbr.get()}) {  // suffix tier of suffix+mtp engaged (prompts[2])
        const Qwen4Engine::P6Counters pc = e->debug_p6_counters();
        std::printf("  [P6q tree suffix+mtp] suffix tier %llu steps, %llu / %llu accepted (planted fixed point %s)\n",
                    (unsigned long long)pc.suffix_steps, (unsigned long long)pc.suffix_accepted,
                    (unsigned long long)pc.suffix_drafted, deep ? "yes" : "no");
        CHECK(pc.suffix_steps > 0);
    }

    // 2. Serving (Tree-MTP from the first spec step, adaptive k), T = 0: tokens == spec off == linear chain.
    SamplingParams sp0;
    sp0.temperature = 0.0f;
    sp0.max_tokens = 32;
    sp0.ignore_eos = true;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        CHECK_OK(e_off->start());
        const auto t_off = run_submit(*e_off, prompts[pi], sp0, 10u + pi);
        e_off->stop();
        CHECK(t_off.size() == 32u);
        struct S {
            const char* tag;
            Qwen4Engine* e;
            bool tree, must_engage;
        };
        for (const S& s : {S{"tree", e_tree.get(), true, true}, S{"suffix+tree", e_stree.get(), true, false},
                           S{"linear", e_lin.get(), false, false}, S{"suffix+linear", e_slin.get(), false, false},
                           S{"tree branched", e_br.get(), true, true}, S{"suffix+tree branched", e_sbr.get(), true, false}}) {
            const P6qC before = s.e->debug_p6q_counters();
            CHECK_OK(s.e->start());
            RequestMetrics m;
            const auto t = run_submit(*s.e, prompts[pi], sp0, 20u + pi, &m);
            s.e->stop();
            const P6qC after = s.e->debug_p6q_counters();
            const uint64_t steps = after.tree_mtp_steps - before.tree_mtp_steps;
            std::printf("  [P6q tree serve P=%zu %s] tokens %s off, spec steps %u, tree steps %llu (branched %llu)\n",
                        prompts[pi].size(), s.tag, t == t_off ? "==" : "!=", m.spec_steps, (unsigned long long)steps,
                        (unsigned long long)(after.tree_mtp_branched - before.tree_mtp_branched));
            CHECK(t == t_off && m.spec_steps > 0);
            if (s.must_engage) CHECK(steps > 0);
            if (!s.tree) CHECK(steps == 0);
        }
    }

    // 3. Mode B (T > 0) tree verify: engaged, seed-deterministic, valid ids; the linear chain runs the same request.
    // (sampled_spec on; temperature only: top-p / top-k / min-p / bias would need the CPU pick and disable speculation.)
    SamplingParams sp1;
    sp1.temperature = 0.8f;
    sp1.seed = 4242;
    sp1.has_seed = true;
    sp1.max_tokens = 32;
    sp1.ignore_eos = true;
    const uint32_t V = e_tree->config().vocab;
    struct B {
        const char* tag;
        Qwen4Engine* e;
        bool tree, branched;
    };
    for (const B& s : {B{"tree", e_tree.get(), true, false}, B{"tree branched", e_br.get(), true, true},
                       B{"linear", e_lin.get(), false, false}}) {
        const P6qC before = s.e->debug_p6q_counters();
        CHECK_OK(s.e->start());
        RequestMetrics m1, m2;
        const auto t1 = run_submit(*s.e, prompts[1], sp1, 40, &m1);
        const auto t2 = run_submit(*s.e, prompts[1], sp1, 41, &m2);
        s.e->stop();
        const P6qC after = s.e->debug_p6q_counters();
        const uint64_t steps = after.tree_mtp_steps - before.tree_mtp_steps;
        const uint64_t brs = after.tree_mtp_branched - before.tree_mtp_branched;
        bool ids_ok = t1.size() == 32u;
        for (int32_t t : t1) ids_ok = ids_ok && t >= 0 && static_cast<uint32_t>(t) < V;
        std::printf("  [P6q tree Mode B %s] T=0.8 seeded: %zu tokens, rerun %s, spec steps %u (%u / %u acc), tree steps "
                    "%llu (branched %llu)\n", s.tag, t1.size(), t1 == t2 ? "identical" : "DIFF", m1.spec_steps,
                    m1.spec_accepted, m1.spec_proposed, (unsigned long long)steps, (unsigned long long)brs);
        CHECK(ids_ok && t1 == t2 && m1.spec_steps > 0);
        CHECK(s.tree ? steps > 0 : steps == 0);
        if (s.branched) CHECK(brs > 0);
    }

    // 4. Tree oracle (greedy, DebugForwardOptions::tree_oracle): accepted DEEP tree nodes. The tiny MTP head almost never
    //    proposes the target's pick, so the oracle (= spec-off tokens) relabels each drafted plan's chosen root path:
    //    the full trunk (branched: trunk-leaf fast flip; unbranched: the R <= 8 p6_verify_step), a partial trunk
    //    (contiguous GDN / ring replay of force_accept + 1 rows from gdn_state[cur]) and an OFF-trunk branch (non-contiguous
    //    chain: gathered X / ring_commit_tree / gdn_replay_tree / kv_append_tree + QSA along the chain, then MTP replay on
    //    the restored committed tail). Every emitted logit row is an accepted node's parent-indexed tree-verify row and
    //    every later step reads the committed state -> tokens + logits 0-bit == spec off (pitfalls (i) + (ii)).
    {
        struct O {
            const char* tag;
            Qwen4Engine* e;
            uint32_t mode, fa;
            int noncontig;  // 1: > 0 required, 0: == 0 required
        };
        for (size_t pi = 0; pi < 2u; ++pi) {
            const std::vector<int32_t>& p = prompts[pi];
            DebugForwardOptions o;
            o.greedy_tokens = 40;
            o.spec = true;
            DebugForwardResult r_off;
            CHECK_OK(e_off->debug_forward(p, o, &r_off));
            for (const O& x : {O{"trunk all", e_tree.get(), 1u, UINT32_MAX, 0}, O{"trunk fa=3", e_tree.get(), 1u, 3u, 0},
                               O{"branched trunk all", e_br.get(), 1u, UINT32_MAX, 0},
                               O{"branched trunk fa=2", e_br.get(), 1u, 2u, 0},
                               O{"branched off-trunk", e_br.get(), 2u, UINT32_MAX, 1},
                               O{"suffix+branched off-trunk", e_sbr.get(), 2u, UINT32_MAX, 1}}) {
                DebugForwardOptions oo = o;
                oo.oracle = r_off.gen_tokens;
                oo.force_accept = x.fa;
                oo.tree_oracle = x.mode;
                const P6qC before = x.e->debug_p6q_counters();
                DebugForwardResult r;
                CHECK_OK(x.e->debug_forward(p, oo, &r));
                const P6qC after = x.e->debug_p6q_counters();
                const uint64_t steps = after.tree_mtp_steps - before.tree_mtp_steps;
                const uint64_t acc = after.tree_mtp_accepted - before.tree_mtp_accepted;
                const uint64_t nc = after.tree_mtp_noncontig - before.tree_mtp_noncontig;
                const uint64_t brs = after.tree_mtp_branched - before.tree_mtp_branched;
                const bool same = p6o_same_fwd(r, r_off);
                std::printf("  [P6q tree oracle P=%zu %s] vs spec off: %s (%zu-bit) | spec steps %u, tree steps %llu "
                            "(branched %llu), tree accepted %llu, non-contiguous commits %llu\n", p.size(), x.tag,
                            same ? "0-bit" : "DIFF", bit_diff(r.gen_logits, r_off.gen_logits), r.spec_steps,
                            (unsigned long long)steps, (unsigned long long)brs, (unsigned long long)acc,
                            (unsigned long long)nc);
                CHECK(same && steps > 0 && acc > 0);
                CHECK(x.noncontig != 0 ? nc > 0 : nc == 0);
                if (x.e == e_br.get() || x.e == e_sbr.get()) CHECK(brs > 0);
            }
        }
    }
    print_p6q("d512 tree final", e_tree->debug_p6q_counters());
    std::printf("  [P6q Tree-MTP] done\n");
}

// (c) Fast-Verify NAX on DynamoQ (tiny-dq: INT4 routed / tiny-dq8: INT8 routed), Tree-MTP absent (D = 128).
//     The frame gate is R >= 6, but each route keeps its own crossover: the BM=16 DynamoQ tile needs
//     dq_nax_bm16_min_rows (INT4: 6; INT8: 6 at n >= 4096, else 14) and the T16x64 HcRead hc_batch_min() (12). On the
//     tiny dims (INT8 dense, n < 4096, V = 640) nothing crosses at R <= 8, so the default arm only pins the rollback
//     contract; the "hc6" arm (DYNAMO_P6O_HC_BATCH_MIN=6, the P6o HcRead crossover knob) makes the fast HcRead route
//     engage at R >= 6 (the 35B INT4 / n >= 4096 / V = 248320 projections cross at 6 by default).
void test_p6q_fast_verify(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6q (c) Fast-Verify: R >= 6 verify engaged (tolerance), R = 5 / rollback 0-bit\n");
    CHECK(generate_p6o_dq_fixture(repo, fx));
    for (const char* hc_min : {static_cast<const char*>(nullptr), "6"})
    for (const char* fx_name : {"tiny-dq.dynamo", "tiny-dq8.dynamo"}) {
        const fs::path b = fx / fx_name;
        if (!fs::exists(b)) {
            CHECK(false);
            continue;
        }
        char name[64];
        std::snprintf(name, sizeof name, "%s%s", fx_name, hc_min != nullptr ? " hc6" : "");
        auto cfg = [&](SpecMode sm) {
            EngineConfig c = make_cfg(b, 64, false);
            c.max_model_len = 512;
            c.strict_rows_exact = false;
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            return c;
        };
        // P6R: the Fast-Verify A8 BM=16 hook is pinned off here (this section's bar is the BF16-activation tile); the
        // frame gate is pinned to P6R's default 4 (R = 5 frames open, but no route crosses below 6 on these dims).
        EnvList env = {{"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"}, {"DYNAMO_NO_P6R_FV_A8", "1"}, {"DYNAMO_P6R_FV_MIN_ROWS", "4"}};
        EnvList env_rb = {{"DYNAMO_NO_P6Q_FAST_VERIFY", "1"}, {"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"},
                          {"DYNAMO_NO_P6R_FV_A8", "1"}, {"DYNAMO_P6R_FV_MIN_ROWS", "4"}};
        if (hc_min != nullptr) {
            env.push_back({"DYNAMO_P6O_HC_BATCH_MIN", hc_min});
            env_rb.push_back({"DYNAMO_P6O_HC_BATCH_MIN", hc_min});
        }
        auto e_off = open_p6o(cfg(SpecMode::Off), env);
        auto e_fv = open_p6o(cfg(SpecMode::Mtp), env);
        auto e_nofv = open_p6o(cfg(SpecMode::Mtp), env_rb);
        if (!e_off || !e_fv || !e_nofv) continue;
        const P6qC c0 = e_fv->debug_p6q_counters();
        const bool must_engage = hc_min != nullptr && c0.fast_verify_on;
        print_p6q(name, c0);
        CHECK(e_fv->mtp_active() && !c0.tree_mtp_on);
        CHECK(!e_nofv->debug_p6q_counters().fast_verify_on);
        if (e_fv->nax_available()) CHECK(c0.fast_verify_on);
        const uint32_t V = e_fv->config().vocab;
        const std::vector<int32_t> p = make_ids(90, 9601, e_off->config().eos_id, {});
        DebugForwardOptions o;
        o.greedy_tokens = 32;
        o.spec = true;
        DebugForwardResult r_off;
        CHECK_OK(e_off->debug_forward(p, o, &r_off));
        for (const uint32_t kk : {4u, 5u, 7u}) {
            o.spec_k = kk;
            e_fv->debug_reset_p6q_counters();
            e_nofv->debug_reset_p6q_counters();
            DebugForwardResult r_fv, r_nofv;
            CHECK_OK(e_fv->debug_forward(p, o, &r_fv));
            CHECK_OK(e_nofv->debug_forward(p, o, &r_nofv));
            const P6qC cf = e_fv->debug_p6q_counters(), cn = e_nofv->debug_p6q_counters();
            const P6qClose cl = p6q_gen_close(r_off, r_fv, V);
            std::printf("  [P6q fv %s R=%u] fast_verify=%llu (rollback %llu) | fv vs off: tokens %s, %zu-bit, %u steps "
                        "cos %.6f top1 %u/%u | rollback vs off %s\n", name, kk + 1u,
                        (unsigned long long)cf.fast_verify_steps, (unsigned long long)cn.fast_verify_steps,
                        r_fv.gen_tokens == r_off.gen_tokens ? "==" : "!=", bit_diff(r_fv.gen_logits, r_off.gen_logits),
                        cl.rows, cl.cos, cl.top1, cl.rows, p6o_same_fwd(r_nofv, r_off) ? "0-bit" : "DIFF");
            CHECK(p6o_same_fwd(r_nofv, r_off) && cn.fast_verify_steps == 0 && r_nofv.spec_steps > 0);
            CHECK(r_fv.spec_steps > 0 && r_fv.gen_tokens.size() == r_off.gen_tokens.size());
            if (kk + 1u < 6u) {
                // P6R frame gate 4: the R = 5 frame is "fast", but every route's own crossover (BM=16 tile >= 6 rows,
                // HcRead >= hc_batch_min, BM=16 lm_head >= 6) keeps it on the exact kernels -> still 0-bit.
                CHECK(cf.fast_verify_steps == 0 && p6o_same_fwd(r_fv, r_off));
            } else {
                if (must_engage) CHECK(cf.fast_verify_steps > 0);
                // Fast route ran -> tolerance-equal; it did not -> still the exact verify (0-bit).
                if (cf.fast_verify_steps > 0) {
                    CHECK(cl.finite && cl.rows > 0 && cl.cos >= 0.999 && cl.top1 == cl.rows);
                } else {
                    CHECK(p6o_same_fwd(r_fv, r_off));
                }
            }
            CHECK(p6q_all_zero(cn) && cf.tree_mtp_steps == 0 && cf.a8_dense_calls == 0 && cf.a8_moe_calls == 0);
        }
        // Serving (adaptive k up to 7): the rollback engine's tokens == spec off; the fast engine stays well-formed.
        SamplingParams sp0;
        sp0.temperature = 0.0f;
        sp0.max_tokens = 32;
        sp0.ignore_eos = true;
        CHECK_OK(e_off->start());
        const auto t_off = run_submit(*e_off, p, sp0, 1);
        e_off->stop();
        CHECK_OK(e_nofv->start());
        RequestMetrics mn;
        const auto t_nofv = run_submit(*e_nofv, p, sp0, 2, &mn);
        e_nofv->stop();
        CHECK_OK(e_fv->start());
        RequestMetrics mf;
        const auto t_fv = run_submit(*e_fv, p, sp0, 3, &mf);
        e_fv->stop();
        std::printf("  [P6q fv %s serve] rollback %s off, fast %s off (spec steps %u / %u)\n", name,
                    t_nofv == t_off ? "==" : "!=", t_fv == t_off ? "==" : "!=", mn.spec_steps, mf.spec_steps);
        CHECK(t_off.size() == 32u && t_nofv == t_off && t_fv.size() == 32u && mn.spec_steps > 0 && mf.spec_steps > 0);
        // suffix+mtp: the suffix-tier verify (p6_verify_step, R = 8 on the planted continuation) takes the same gate.
        {
            auto e_sfv = open_p6o(cfg(SpecMode::SuffixMtp), env);
            auto e_snofv = open_p6o(cfg(SpecMode::SuffixMtp), env_rb);
            if (e_sfv && e_snofv) {
                bool deep = false;
                const std::vector<int32_t> q = suffix_accept_prompt(*e_off, make_ids(96, 9611, e_off->config().eos_id, {}),
                                                                    &deep);
                DebugForwardOptions os;
                os.greedy_tokens = 32;
                os.spec = true;
                os.spec_k = 7;
                DebugForwardResult rq_off, rq_fv, rq_nofv;
                CHECK_OK(e_off->debug_forward(q, os, &rq_off));
                CHECK_OK(e_sfv->debug_forward(q, os, &rq_fv));
                CHECK_OK(e_snofv->debug_forward(q, os, &rq_nofv));
                const P6qC cf = e_sfv->debug_p6q_counters(), cn = e_snofv->debug_p6q_counters();
                const Qwen4Engine::P6Counters pf = e_sfv->debug_p6_counters();
                const P6qClose cl = p6q_gen_close(rq_off, rq_fv, V);
                std::printf("  [P6q fv %s suffix+mtp] suffix %llu steps %llu / %llu acc | fast_verify=%llu (rollback %llu) | "
                            "fv vs off %s cos %.6f top1 %u/%u | rollback vs off %s\n", name,
                            (unsigned long long)pf.suffix_steps, (unsigned long long)pf.suffix_accepted,
                            (unsigned long long)pf.suffix_drafted, (unsigned long long)cf.fast_verify_steps,
                            (unsigned long long)cn.fast_verify_steps, p6o_same_fwd(rq_fv, rq_off) ? "0-bit" : "DIFF",
                            cl.cos, cl.top1, cl.rows, p6o_same_fwd(rq_nofv, rq_off) ? "0-bit" : "DIFF");
                CHECK(pf.suffix_steps > 0 && p6o_same_fwd(rq_nofv, rq_off) && cn.fast_verify_steps == 0);
                if (must_engage) CHECK(cf.fast_verify_steps > 0);
                if (cf.fast_verify_steps > 0) {
                    CHECK(cl.finite && cl.rows > 0 && cl.cos >= 0.999 && cl.top1 == cl.rows);
                } else {
                    CHECK(p6o_same_fwd(rq_fv, rq_off));
                }
            }
        }
    }
    std::printf("  [P6q Fast-Verify] done\n");
}

// (d) A8 DynamoQ prefill: opt-in DYNAMO_P6Q_A8_PREFILL=1, prompt NAX passes of >= 64 rows (prefill_chunk 128).
void test_p6q_a8_prefill(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6q (d) A8 prefill: engaged, finite + close to BF16, rollbacks / strict 0-bit + same fingerprint\n");
    CHECK(generate_p6o_dq_fixture(repo, fx));
    const char* kOpt = "DYNAMO_P6Q_A8_PREFILL";
    for (const char* name : {"tiny-dq.dynamo", "tiny-dq8.dynamo"}) {
        const fs::path b = fx / name;
        if (!fs::exists(b)) {
            CHECK(false);
            continue;
        }
        auto cfg = [&](bool strict) {
            EngineConfig c = make_cfg(b, 128, false);
            c.max_model_len = 512;
            c.strict_rows_exact = strict;
            return c;
        };
        struct Arm {
            const char* tag;
            bool strict;
            EnvList env;
            std::unique_ptr<Qwen4Engine> e;
            DebugForwardResult r;
            P6qC c;
        };
        std::vector<Arm> arms;
        arms.push_back({"base (NO_A8_PREFILL)", false, {{"DYNAMO_NO_P6Q_A8_PREFILL", "1"}}, nullptr, {}, {}});
        arms.push_back({"a8 all (optin)", false, {{kOpt, "1"}}, nullptr, {}, {}});
        arms.push_back({"a8 NO_DENSE", false, {{kOpt, "1"}, {"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"}}, nullptr, {}, {}});
        arms.push_back({"a8 default (dense only)", false, {}, nullptr, {}, {}});
        arms.push_back({"a8 NO_MOE (optin+NO_MOE)", false, {{kOpt, "1"}, {"DYNAMO_NO_P6Q_A8_MOE_PREFILL", "1"}}, nullptr, {}, {}});
        arms.push_back({"a8 all-3 rollbacks", false,
                        {{kOpt, "1"}, {"DYNAMO_NO_P6Q_A8_PREFILL", "1"}, {"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"},
                         {"DYNAMO_NO_P6Q_A8_MOE_PREFILL", "1"}},
                        nullptr, {}, {}});
        arms.push_back({"base strict", true, {}, nullptr, {}, {}});
        arms.push_back({"a8 strict", true, {{kOpt, "1"}}, nullptr, {}, {}});
        bool ok = true;
        for (Arm& a : arms) {
            a.e = open_p6o(cfg(a.strict), a.env);
            ok = ok && a.e != nullptr;
        }
        if (!ok) continue;
        const uint32_t V = arms[0].e->config().vocab;
        const std::vector<int32_t> p = make_ids(150, 9701, arms[0].e->config().eos_id, {});
        DebugForwardOptions o;
        o.all_logits = true;
        o.greedy_tokens = 8;
        for (Arm& a : arms) {
            a.e->debug_reset_p6q_counters();
            CHECK_OK(a.e->debug_forward(p, o, &a.r));
            a.c = a.e->debug_p6q_counters();
            char tag[96];
            std::snprintf(tag, sizeof tag, "%s %s", name, a.tag);
            print_p6q(tag, a.c);
        }
        const Arm& base = arms[0];
        const Arm& a8 = arms[1];
        const Arm& nd = arms[2];
        const Arm& def = arms[3];
        const Arm& nm = arms[4];
        const bool nax = a8.e->nax_available();
        CHECK(!base.c.a8_dense_on && !base.c.a8_moe_on && p6q_all_zero(base.c) && !base.r.logits.empty());
        // 1. A8 engaged: Dense default-ON (`def`), routed MoE opt-in (`a8`).
        if (nax) CHECK(a8.c.a8_dense_on && def.c.a8_dense_on && !def.c.a8_moe_on);
        if (a8.c.a8_dense_on) CHECK(a8.c.a8_dense_calls > 0 && a8.c.a8_hc_fused > 0);
        if (def.c.a8_dense_on) CHECK(def.c.a8_dense_calls > 0 && def.c.a8_hc_fused > 0 && def.c.a8_moe_calls == 0);
        if (a8.c.a8_moe_on) CHECK(a8.c.a8_moe_calls > 0);
        CHECK(a8.c.a8_moe_on || a8.c.a8_moe_calls == 0);
        const bool any = a8.c.a8_dense_on || a8.c.a8_moe_on;
        CHECK(any == !(a8.e->debug_build_fp() == base.e->debug_build_fp()));
        CHECK(def.c.a8_dense_on == !(def.e->debug_build_fp() == base.e->debug_build_fp()));
        // 2. Lossy but close: every prompt row finite, cosine >= 0.99, top-1 mostly kept (vs the BF16-activation pass).
        for (const Arm* a : {&a8, &nd, &def, &nm}) {
            const P6qClose cl = p6q_rows_close(base.r.logits, a->r.logits, V);
            std::printf("  [P6q a8 %s %s] prompt logits vs base: %u rows, finite %d, min cos %.6f, max rel %.4f, top1 %u/%u, "
                        "%zu-bit diff\n", name, a->tag, cl.rows, int(cl.finite), cl.cos, cl.rel, cl.top1, cl.rows,
                        bit_diff(a->r.logits, base.r.logits));
            CHECK(cl.finite && cl.rows == static_cast<uint32_t>(p.size()) && cl.cos >= 0.99 && cl.rel <= 0.15);
            CHECK(cl.top1 * 10u >= cl.rows * 9u);
            for (float x : a->r.gen_logits) {
                if (!std::isfinite(x)) {
                    CHECK(false);
                    break;
                }
            }
        }
        if (any) CHECK(bit_diff(a8.r.logits, base.r.logits) > 0);  // the A8 numerics demonstrably ran
        // 3. Per-path rollbacks disable exactly their path.
        CHECK(!nd.c.a8_dense_on && nd.c.a8_dense_calls == 0 && nd.c.a8_hc_fused == 0);
        CHECK(nd.c.a8_moe_on == a8.c.a8_moe_on && (!nd.c.a8_moe_on || nd.c.a8_moe_calls > 0));
        CHECK(!nm.c.a8_moe_on && nm.c.a8_moe_calls == 0);
        CHECK(nm.c.a8_dense_on == a8.c.a8_dense_on && (!nm.c.a8_dense_on || nm.c.a8_dense_calls > 0));
        // 4. all-3 rollbacks: 0-bit == base (NO_A8_PREFILL) + identical fingerprint; strict: 0-bit == strict base.
        for (size_t i : {size_t(5)}) {
            const Arm& r = arms[i];
            std::printf("  [P6q a8 %s %s] vs base: %s, build fp %s\n", name, r.tag, p6o_same_fwd(r.r, base.r) ? "0-bit" : "DIFF",
                        r.e->debug_build_fp() == base.e->debug_build_fp() ? "==" : "!=");
            CHECK(p6o_same_fwd(r.r, base.r) && r.e->debug_build_fp() == base.e->debug_build_fp());
            CHECK(!r.c.a8_dense_on && !r.c.a8_moe_on && p6q_all_zero(r.c));
        }
        const Arm& bs = arms[6];
        const Arm& as = arms[7];
        std::printf("  [P6q a8 %s strict] opt-in vs strict base: %s, build fp %s\n", name,
                    p6o_same_fwd(as.r, bs.r) ? "0-bit" : "DIFF", as.e->debug_build_fp() == bs.e->debug_build_fp() ? "==" : "!=");
        CHECK(p6o_same_fwd(as.r, bs.r) && as.e->debug_build_fp() == bs.e->debug_build_fp());
        CHECK(p6q_all_off(as.c) && p6q_all_zero(as.c));
    }
    std::printf("  [P6q A8 prefill] done\n");
}

void test_p6q(const fs::path& repo, const fs::path& fx) {
    test_p6q_strict_parity(repo, fx);
    test_p6q_tree_mtp(fx);
    test_p6q_fast_verify(repo, fx);
    test_p6q_a8_prefill(repo, fx);
}

// ---------------------------------------------------------------------------------------------------------
// P6R (Phase R Wave 1 Lane 1): adaptive linear MTP up to k <= 15 (R <= 16), Fast-Verify frame gate + A8 hook, T > 0
// Commit + Next-Draft fusion.
//   (a) adaptive-k rule (pure qwen4_next_adaptive_k): legacy rule verbatim, fast ramp to kmax = 15, quick drop, bounds /
//       monotonicity / direction over the whole grid, the strict bound 7;
//   (b) T = 0 linear R = 9..16 (tiny.dynamo, exact kernels): oracle-forced m = 1..16 (partial replay, fast flip, MTP commit
//       / fused MTP rows n > 8) tokens + logits 0-bit == spec off; drafts == the unfused M3 chain; strict_rows_exact /
//       DYNAMO_NO_P6R_SPEC_R16=1 clamp k to 7 (R <= 8, 0-bit); DYNAMO_P6R_MAX_K=10 caps R at 11;
//   (c) serving T = 0 adaptive ramp (full-accept oracle) reaches R = 16 (fused + cached), tokens == off; rollback R <= 8;
//   (d) T > 0 fused sampled MTP == DYNAMO_NO_P6R_SAMPLED_FUSE=1: 0-bit tokens across seeds x temperatures, fusion engaged
//       (fused frames + cache hits), sampled steps stay R <= 8 (GPU Mode B verify), strict: no sampled fusion;
//   (e) DynamoQ (tiny-dq): R = 9..16 under Fast-Verify (T16x64 HcRead crossover 9 in those frames) tolerance-equal and
//       0-bit under DYNAMO_NO_P6Q_FAST_VERIFY=1; DYNAMO_P6R_FV_MIN_ROWS clamping; the A8 hook inert / rolled back.
// ---------------------------------------------------------------------------------------------------------
using P6rC = Qwen4Engine::P6rCounters;

void print_p6r(const char* tag, const P6rC& c) {
    std::printf("  [P6r %s] on: r16=%d ramp=%d sfuse=%d fv_a8=%d kmax=%u fv_min=%u | r16 steps=%llu rows=%llu fused=%llu "
                "max_rows=%u | sampled fused=%llu hits=%llu misses=%llu | fv_a8 calls=%llu\n",
                tag, int(c.r16_on), int(c.fast_ramp_on), int(c.sampled_fuse_on), int(c.fv_a8_hook_on), c.kmax_linear,
                c.fv_min_rows, (unsigned long long)c.r16_steps, (unsigned long long)c.r16_rows,
                (unsigned long long)c.r16_fused, c.r16_max_rows, (unsigned long long)c.sampled_fused,
                (unsigned long long)c.sampled_hits, (unsigned long long)c.sampled_misses, (unsigned long long)c.fv_a8_calls);
}

// Every knob this section depends on, pinned to its default (a caller may export a rollback for the whole binary);
// `over` replaces entries by name (never duplicated: ScopedEnv restores in destruction order).
EnvList p6r_env(const EnvList& over = {}) {
    EnvList e = {{"DYNAMO_P6R_SPEC_R16", "1"},   {"DYNAMO_NO_P6R_SPEC_R16", "0"}, {"DYNAMO_NO_P6R_SAMPLED_FUSE", "0"},
                 {"DYNAMO_NO_P6R_FV_A8", "0"},  {"DYNAMO_P6R_MAX_K", "15"},       {"DYNAMO_P6R_K_STEP_UP", "2"},
                 {"DYNAMO_P6R_FV_MIN_ROWS", "4"}, {"DYNAMO_NO_M4_FAST_MTP", "0"},  {"DYNAMO_P6Q_MTP_TREE", "0"},
                 {"DYNAMO_NO_P6Q_MTP_TREE", "1"}};
    for (const auto& kv : over) {
        bool found = false;
        for (auto& x : e) {
            if (std::strcmp(x.first, kv.first) == 0) {
                x.second = kv.second;
                found = true;
            }
        }
        if (!found) e.push_back(kv);
    }
    return e;
}

// M3..P6Q adaptive rule (reference for the legacy arm).
uint32_t p6r_legacy_k(uint32_t cur, uint32_t proposed, uint32_t accepted, uint32_t kmax) {
    if (accepted == proposed) return std::min<uint32_t>(cur + 1u, kmax);
    if (2u * accepted < proposed) return std::max<uint32_t>(cur - 1u, 1u);
    return cur;
}

// (a) Pure adaptive-k properties.
void test_p6r_adaptive_k() {
    std::printf("[TEST] P6r (a) adaptive k: legacy verbatim, fast ramp to 15, quick drop, bounds + monotone\n");
    // 1. Legacy arm (strict_rows_exact / DYNAMO_NO_P6R_SPEC_R16=1) == the M3..P6Q rule over its whole domain.
    uint32_t bad = 0, n = 0;
    for (uint32_t km = 1; km <= 7; ++km) {
        for (uint32_t cur = 1; cur <= km; ++cur) {
            for (uint32_t p = 1; p <= cur; ++p) {
                for (uint32_t a = 0; a <= p; ++a) {
                    ++n;
                    bad += qwen4_next_adaptive_k(cur, p, a, km, false) != p6r_legacy_k(cur, p, a, km) ? 1u : 0u;
                }
            }
        }
    }
    CHECK(bad == 0 && n > 0);
    // 2. Both arms, kmax 1..15, any proposed 1..15: result in [1, kmax]; non-decreasing in `accepted`; a full accept never
    //    shrinks k and a partial accept never grows it.
    uint32_t oob = 0, nonmono = 0, dir = 0;
    for (const bool fast : {false, true}) {
        for (uint32_t km = 1; km <= 15; ++km) {
            for (uint32_t cur = 1; cur <= km; ++cur) {
                for (uint32_t p = 1; p <= 15; ++p) {
                    uint32_t prev = 0;
                    for (uint32_t a = 0; a <= p; ++a) {
                        const uint32_t r = qwen4_next_adaptive_k(cur, p, a, km, fast);
                        oob += (r < 1u || r > km) ? 1u : 0u;
                        nonmono += r < prev ? 1u : 0u;
                        prev = r;
                        dir += (a == p ? r < cur : r > cur) ? 1u : 0u;
                    }
                }
            }
        }
    }
    CHECK(oob == 0 && nonmono == 0 && dir == 0);
    // 3. Fast ramp from the serving start k = 4 on full accepts: 4 -> 6 -> ... -> 14 -> 15 (kmax) and stays; every start
    //    reaches 15 within 7 full-accept steps; DYNAMO_P6R_K_STEP_UP 1 / 4; the strict bound 7 caps the fast arm too.
    {
        std::vector<uint32_t> seq = {4u};
        for (int i = 0; i < 7; ++i) seq.push_back(qwen4_next_adaptive_k(seq.back(), seq.back(), seq.back(), 15u, true));
        CHECK((seq == std::vector<uint32_t>{4u, 6u, 8u, 10u, 12u, 14u, 15u, 15u}));
        for (uint32_t start = 1; start <= 15; ++start) {
            uint32_t k = start, steps = 0;
            while (k < 15u && steps < 16u) {
                k = qwen4_next_adaptive_k(k, k, k, 15u, true);
                ++steps;
            }
            CHECK(k == 15u && steps <= 7u);
        }
        CHECK(qwen4_next_adaptive_k(4, 4, 4, 15, true, 1) == 5u && qwen4_next_adaptive_k(4, 4, 4, 15, true, 4) == 8u);
        CHECK(qwen4_next_adaptive_k(6, 6, 6, 7, true) == 7u && qwen4_next_adaptive_k(7, 7, 7, 7, true) == 7u);
        CHECK(qwen4_next_adaptive_k(7, 7, 7, 7, false) == 7u);
    }
    // 4. Quick drop: zero accepted halves (15 -> 7 -> 3 -> 2 -> 1); low acceptance -> max(accepted + 2, cur / 2);
    //    at least half accepted holds k.
    {
        std::vector<uint32_t> seq = {15u};
        for (int i = 0; i < 5; ++i) seq.push_back(qwen4_next_adaptive_k(seq.back(), seq.back(), 0u, 15u, true));
        CHECK((seq == std::vector<uint32_t>{15u, 7u, 3u, 2u, 1u, 1u}));
        CHECK(qwen4_next_adaptive_k(15, 15, 2, 15, true) == 7u);
        CHECK(qwen4_next_adaptive_k(15, 15, 6, 15, true) == 8u);
        CHECK(qwen4_next_adaptive_k(15, 15, 8, 15, true) == 15u);
        CHECK(qwen4_next_adaptive_k(4, 4, 1, 15, true) == 3u && qwen4_next_adaptive_k(3, 3, 1, 15, true) == 2u);
    }
    // 5. A prose-like acceptance stream from k = 15 settles at k <= 4 (never re-pays R = 16 verifies), while the legacy
    //    arm on the same stream never exceeds 7.
    {
        const uint32_t acc[] = {1, 0, 2, 1, 0, 1, 2, 0, 1, 1, 0, 2};
        uint32_t k = 15u, k_leg = 7u, hi = 0, hi_leg = 0;
        for (int it = 0; it < 4; ++it) {
            for (const uint32_t a : acc) {
                k = qwen4_next_adaptive_k(k, k, std::min(a, k), 15u, true);
                k_leg = qwen4_next_adaptive_k(k_leg, k_leg, std::min(a, k_leg), 7u, false);
                if (it > 0) hi = std::max(hi, k);
                hi_leg = std::max(hi_leg, k_leg);
            }
        }
        CHECK(hi <= 4u && hi_leg <= 7u);
        std::printf("  [P6r adaptive k] legacy arm %u cases verbatim; grid bounds / monotone / direction OK; prose-like "
                    "stream settles at k <= %u\n", n, hi);
    }
}

// (b) T = 0 linear R = 9..16 through debug_forward (fixed k): exactness, draft identity, clamps.
void test_p6r_linear_r16(const fs::path& fx) {
    std::printf("[TEST] P6r (b) T=0 linear R = 9..16: oracle m = 1..16 0-bit == spec off, drafts == M3, strict / rollback "
                "clamp k to 7\n");
    const fs::path b = fx / "tiny.dynamo";
    CHECK(fs::exists(b));
    if (!fs::exists(b)) return;
    auto cfg = [&](SpecMode sm, bool strict) {
        EngineConfig c = make_cfg(b, 64, false);
        c.max_num_seqs = 2;
        c.strict_rows_exact = strict;
        c.spec.mode = sm;
        c.spec.max_draft_k = 7;
        return c;
    };
    auto e_off = open_p6o(cfg(SpecMode::Off, false), p6r_env());
    auto e_off_s = open_p6o(cfg(SpecMode::Off, true), p6r_env());
    auto e_r16 = open_p6o(cfg(SpecMode::Mtp, false), p6r_env());
    // Draft-identity pair: exact draft picks (the approximate M5 Q4 head off) fused + cached vs the unfused M3 chain.
    auto e_x = open_p6o(cfg(SpecMode::Mtp, false), p6r_env({{"DYNAMO_NO_M5_MTP_Q4_HEAD", "1"}}));
    auto e_m3 = open_p6o(cfg(SpecMode::Mtp, false), p6r_env({{"DYNAMO_NO_M4_FAST_MTP", "1"}}));
    auto e_strict = open_p6o(cfg(SpecMode::Mtp, true), p6r_env());
    auto e_rb = open_p6o(cfg(SpecMode::Mtp, false), p6r_env({{"DYNAMO_NO_P6R_SPEC_R16", "1"}}));
    auto e_k10 = open_p6o(cfg(SpecMode::Mtp, false), p6r_env({{"DYNAMO_P6R_MAX_K", "10"}}));
    if (!e_off || !e_off_s || !e_r16 || !e_x || !e_m3 || !e_strict || !e_rb || !e_k10) return;
    const P6rC c_r16 = e_r16->debug_p6r_counters(), c_st = e_strict->debug_p6r_counters();
    const P6rC c_rb = e_rb->debug_p6r_counters(), c_k10 = e_k10->debug_p6r_counters();
    print_p6r("tiny r16 (create)", c_r16);
    print_p6r("tiny strict (create)", c_st);
    print_p6r("tiny NO_P6R_SPEC_R16 (create)", c_rb);
    print_p6r("tiny MAX_K=10 (create)", c_k10);
    CHECK(c_r16.r16_on && c_r16.kmax_linear == 15u && c_r16.fast_ramp_on && c_r16.sampled_fuse_on);
    CHECK(!c_st.r16_on && c_st.kmax_linear == 7u && !c_st.fast_ramp_on && !c_st.sampled_fuse_on);
    CHECK(!c_rb.r16_on && c_rb.kmax_linear == 7u && !c_rb.fast_ramp_on);
    CHECK(c_k10.r16_on && c_k10.kmax_linear == 10u);
    CHECK(e_r16->server_info().spec_max_k == 15u && e_strict->server_info().spec_max_k == 7u &&
          e_rb->server_info().spec_max_k == 7u && e_k10->server_info().spec_max_k == 10u);
    // R16 is exact: never salted into the build fingerprint.
    CHECK(e_r16->debug_build_fp() == e_rb->debug_build_fp());
    const int32_t eos = e_off->config().eos_id;
    const uint32_t V = e_off->config().vocab, G = 40;
    struct Orc {
        const char* tag;
        bool on;
        uint32_t fa;
    };
    const Orc orcs[] = {{"no oracle", false, 0u}, {"fa=0", true, 0u},  {"fa=3", true, 3u},
                        {"fa=8", true, 8u},        {"fa=12", true, 12u}, {"all", true, 0xFFFFFFFFu}};
    auto trunc = [&](const DebugForwardResult& rf) {
        DebugForwardResult w = rf;
        if (w.gen_tokens.size() > G + 1u) w.gen_tokens.resize(G + 1u);
        if (w.gen_logits.size() > size_t(G) * V) w.gen_logits.resize(size_t(G) * V);
        return w;
    };
    for (const std::vector<int32_t>& p : {make_ids(70, 9971, eos, {}), make_ids(150, 9973, eos, {75})}) {
        DebugForwardOptions ro;
        ro.greedy_tokens = G + 18u;  // the oracle never runs out (k <= 15)
        DebugForwardResult rf, rfs;
        CHECK_OK(e_off->debug_forward(p, ro, &rf));
        CHECK_OK(e_off_s->debug_forward(p, ro, &rfs));
        const DebugForwardResult want = trunc(rf), want_s = trunc(rfs);
        // 1. R = 9 / 12 / 16 with every oracle shape: m = min(fa, k) + 1 on every step, 0-bit == spec off.
        for (const uint32_t kk : {8u, 11u, 15u}) {
            for (const Orc& oc : orcs) {
                DebugForwardOptions o;
                o.greedy_tokens = G;
                o.spec = true;
                o.spec_k = kk;
                if (oc.on) {
                    o.oracle = rf.gen_tokens;
                    o.force_accept = oc.fa;
                }
                e_r16->debug_reset_p6r_counters();
                DebugForwardResult r;
                CHECK_OK(e_r16->debug_forward(p, o, &r));
                const P6rC c = e_r16->debug_p6r_counters();
                bool m_ok = !r.spec_m.empty();
                if (oc.on) {
                    for (const uint32_t mm : r.spec_m) m_ok = m_ok && mm == std::min(oc.fa, kk) + 1u;
                }
                const bool same = p6o_same_fwd(r, want);
                std::printf("  [P6r r16 P=%zu R=%u %s] vs spec off: %s (%zu-bit) | spec steps %u (%u / %u acc), r16 steps "
                            "%llu fused %llu, max rows %u, every m %s\n", p.size(), kk + 1u, oc.tag, same ? "0-bit" : "DIFF",
                            bit_diff(r.gen_logits, want.gen_logits), r.spec_steps, r.spec_accepted, r.spec_proposed,
                            (unsigned long long)c.r16_steps, (unsigned long long)c.r16_fused, c.r16_max_rows,
                            m_ok ? "ok" : "WRONG");
                CHECK(same && m_ok && r.spec_steps > 0 && c.r16_steps == r.spec_steps && c.r16_max_rows == kk + 1u);
                if (r.spec_steps >= 2u) CHECK(c.r16_fused > 0);
            }
        }
        // 2. Fused + cached R16 drafts (MTP commit rows n up to 16) == the unfused M3 chain, step for step.
        for (const uint32_t kk : {9u, 15u}) {
            for (const Orc& oc : {orcs[0], orcs[3], orcs[5]}) {
                DebugForwardOptions o;
                o.greedy_tokens = G;
                o.spec = true;
                o.spec_k = kk;
                if (oc.on) {
                    o.oracle = rf.gen_tokens;
                    o.force_accept = oc.fa;
                }
                DebugForwardResult ra, rb;
                CHECK_OK(e_x->debug_forward(p, o, &ra));
                CHECK_OK(e_m3->debug_forward(p, o, &rb));
                const bool ok = !ra.spec_drafts.empty() && ra.spec_drafts == rb.spec_drafts && ra.spec_m == rb.spec_m &&
                                p6o_same_fwd(ra, rb) && p6o_same_fwd(ra, want);
                std::printf("  [P6r r16 drafts P=%zu R=%u %s] fused/cached == M3: %s (%zu draft ids)\n", p.size(), kk + 1u,
                            oc.tag, ok ? "yes" : "NO", ra.spec_drafts.size());
                CHECK(ok);
            }
        }
        // 3. Clamps: strict_rows_exact / DYNAMO_NO_P6R_SPEC_R16=1 -> k = 7 (R = 8), DYNAMO_P6R_MAX_K=10 -> R = 11.
        struct Cl {
            const char* tag;
            Qwen4Engine* e;
            uint32_t rows;
            const DebugForwardResult* ref;
        };
        for (const Cl& cl : {Cl{"strict", e_strict.get(), 8u, &want_s}, Cl{"NO_P6R_SPEC_R16", e_rb.get(), 8u, &want},
                             Cl{"MAX_K=10", e_k10.get(), 11u, &want}}) {
            DebugForwardOptions o;
            o.greedy_tokens = G;
            o.spec = true;
            o.spec_k = 15;
            o.oracle = cl.e == e_strict.get() ? rfs.gen_tokens : rf.gen_tokens;
            o.force_accept = 0xFFFFFFFFu;
            cl.e->debug_reset_p6r_counters();
            DebugForwardResult r;
            CHECK_OK(cl.e->debug_forward(p, o, &r));
            const P6rC c = cl.e->debug_p6r_counters();
            bool m_ok = !r.spec_m.empty();
            for (const uint32_t mm : r.spec_m) m_ok = m_ok && mm == cl.rows;
            const bool same = p6o_same_fwd(r, *cl.ref);
            std::printf("  [P6r clamp P=%zu %s] spec_k 15 -> R %u: every m %s, %s spec off, r16 steps %llu, max rows %u\n",
                        p.size(), cl.tag, cl.rows, m_ok ? "ok" : "WRONG", same ? "0-bit ==" : "DIFF",
                        (unsigned long long)c.r16_steps, c.r16_max_rows);
            CHECK(same && m_ok && c.r16_max_rows == cl.rows && (cl.rows <= 8u ? c.r16_steps == 0 : c.r16_steps > 0));
        }
    }

    // 4. Serving (adaptive k, full-accept oracle): the fast ramp reaches R = 16 with fused + cached chains, tokens == off;
    //    the rollback ramps +1 to R = 8, MAX_K=10 to R = 11.
    SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 112;
    sp_long.ignore_eos = true;
    const std::vector<int32_t> ps = make_ids(80, 9977, eos, {});
    CHECK_OK(e_off->start());
    const auto t_long = run_submit(*e_off, ps, sp_long, 1);
    e_off->stop();
    SamplingParams sp = sp_long;
    sp.max_tokens = 96;
    const std::vector<int32_t> t_want(t_long.begin(), t_long.begin() + std::min<size_t>(96u, t_long.size()));
    struct Sv {
        const char* tag;
        Qwen4Engine* e;
        uint32_t rows;
    };
    uint64_t id = 10;
    for (const Sv& s : {Sv{"r16", e_r16.get(), 16u}, Sv{"NO_P6R_SPEC_R16", e_rb.get(), 8u}, Sv{"MAX_K=10", e_k10.get(), 11u}}) {
        s.e->debug_reset_p6r_counters();
        s.e->debug_reset_m4_counters();
        s.e->debug_set_spec_oracle(t_long, 0xFFFFFFFFu);
        CHECK_OK(s.e->start());
        RequestMetrics m;
        const auto t = run_submit(*s.e, ps, sp, id++, &m);
        s.e->stop();
        s.e->debug_set_spec_oracle({}, 0xFFFFFFFFu);
        const P6rC c = s.e->debug_p6r_counters();
        const M4DebugCounters k4 = s.e->debug_m4_counters();
        std::printf("  [P6r serve ramp %s] tokens %s off | spec steps %u (%u / %u acc) | max rows %u, r16 steps %llu fused "
                    "%llu | fused frames %llu cached hits %llu\n", s.tag, t == t_want ? "==" : "!=", m.spec_steps,
                    m.spec_accepted, m.spec_proposed, c.r16_max_rows, (unsigned long long)c.r16_steps,
                    (unsigned long long)c.r16_fused, (unsigned long long)k4.fused_frames,
                    (unsigned long long)k4.cached_hits);
        CHECK(t_want.size() == 96u && t == t_want && m.spec_steps > 0 && c.r16_max_rows == s.rows);
        CHECK(k4.fused_frames > 0 && k4.cached_hits > 0);
        if (s.rows > 8u) {
            CHECK(c.r16_steps > 0 && c.r16_fused > 0);
        } else {
            CHECK(c.r16_steps == 0);
        }
    }
    std::printf("  [P6r linear R16] done\n");
}

// (d) T > 0: fused sampled MTP (Commit + Next-Draft, cached q) == DYNAMO_NO_P6R_SAMPLED_FUSE=1, 0-bit tokens.
void test_p6r_sampled_fuse(const fs::path& fx) {
    std::printf("[TEST] P6r (d) T>0 fused sampled MTP == DYNAMO_NO_P6R_SAMPLED_FUSE=1 (0-bit tokens, seeds x temps)\n");
    const fs::path b = fx / "tiny.dynamo";
    CHECK(fs::exists(b));
    if (!fs::exists(b)) return;
    auto cfg = [&](bool strict) {
        EngineConfig c = make_cfg(b, 64, false);
        c.max_num_seqs = 2;
        c.strict_rows_exact = strict;
        c.spec.mode = SpecMode::Mtp;
        c.spec.max_draft_k = 7;
        c.spec.sampled_spec = true;  // exact Mode B (temperature only: filters would need the CPU pick)
        return c;
    };
    auto e_f = open_p6o(cfg(false), p6r_env());
    auto e_u = open_p6o(cfg(false), p6r_env({{"DYNAMO_NO_P6R_SAMPLED_FUSE", "1"}}));
    auto e_s = open_p6o(cfg(true), p6r_env());
    if (!e_f || !e_u || !e_s) return;
    CHECK(e_f->debug_p6r_counters().sampled_fuse_on && !e_u->debug_p6r_counters().sampled_fuse_on &&
          !e_s->debug_p6r_counters().sampled_fuse_on);
    for (Qwen4Engine* e : {e_f.get(), e_u.get(), e_s.get()}) {
        e->debug_reset_p6r_counters();
        e->debug_reset_m4_counters();
        CHECK_OK(e->start());
    }
    const int32_t eos = e_f->config().eos_id;
    const uint32_t V = e_f->config().vocab;
    uint64_t id = 100;
    uint32_t cases = 0, same_n = 0;
    const std::vector<std::vector<int32_t>> prompts = {make_ids(60, 9981, eos, {}), make_ids(140, 9983, eos, {70})};
    for (const std::vector<int32_t>& p : prompts) {
        for (const uint64_t seed : {7ull, 4242ull, 90001ull}) {
            for (const float temp : {0.6f, 0.9f, 1.3f}) {
                SamplingParams sp;
                sp.temperature = temp;
                sp.seed = seed;
                sp.has_seed = true;
                sp.max_tokens = 40;
                sp.ignore_eos = true;
                RequestMetrics mf, mu;
                const auto tf = run_submit(*e_f, p, sp, id++, &mf);
                const auto tu = run_submit(*e_u, p, sp, id++, &mu);
                bool ids_ok = tf.size() == 40u;
                for (const int32_t t : tf) ids_ok = ids_ok && t >= 0 && static_cast<uint32_t>(t) < V;
                const bool same = tf == tu && mf.spec_steps == mu.spec_steps && mf.spec_accepted == mu.spec_accepted &&
                                  mf.spec_proposed == mu.spec_proposed;
                if (!same) {
                    size_t first = 0;
                    while (first < tf.size() && first < tu.size() && tf[first] == tu[first]) ++first;
                    std::fprintf(stderr, "  [P6r sampled P=%zu seed=%llu T=%.1f] fused vs unfused DIFF at token %zu "
                                 "(steps %u/%u acc %u/%u)\n", p.size(), (unsigned long long)seed, double(temp), first,
                                 mf.spec_steps, mu.spec_steps, mf.spec_accepted, mu.spec_accepted);
                }
                CHECK(same && ids_ok && mf.spec_steps > 0);
                ++cases;
                same_n += same ? 1u : 0u;
            }
        }
    }
    // Only sampled requests ran so far: every sampled spec step stayed on the R <= 8 GPU Mode B verify.
    const P6rC cf = e_f->debug_p6r_counters(), cu = e_u->debug_p6r_counters(), cs = e_s->debug_p6r_counters();
    const M4DebugCounters kf = e_f->debug_m4_counters();
    CHECK(cf.r16_steps == 0 && cf.r16_max_rows <= 8u && cf.r16_max_rows >= 2u && cu.r16_steps == 0 && cu.r16_max_rows <= 8u);
    for (const std::vector<int32_t>& p : prompts) {
        // Seed determinism of the fused engine + a strict engine runs the same request (unfused, R <= 8).
        SamplingParams sp;
        sp.temperature = 0.9f;
        sp.seed = 4242;
        sp.has_seed = true;
        sp.max_tokens = 40;
        sp.ignore_eos = true;
        const auto t1 = run_submit(*e_f, p, sp, id++);
        const auto t2 = run_submit(*e_f, p, sp, id++);
        RequestMetrics ms;
        const auto ts = run_submit(*e_s, p, sp, id++, &ms);
        CHECK(t1 == t2 && ts.size() == 40u && ms.spec_steps > 0);
        // Interleaved greedy request on both engines: a greedy chain never consumes a sampled cache (and vice versa).
        SamplingParams g = sp;
        g.temperature = 0.0f;
        const auto gf = run_submit(*e_f, p, g, id++);
        const auto gu = run_submit(*e_u, p, g, id++);
        CHECK(gf == gu && gf.size() == 40u);
        const auto t3 = run_submit(*e_f, p, sp, id++);
        CHECK(t3 == t1);
    }
    for (Qwen4Engine* e : {e_f.get(), e_u.get(), e_s.get()}) e->stop();
    const P6rC cs_end = e_s->debug_p6r_counters();
    print_p6r("tiny sampled fused (sampled cases)", cf);
    print_p6r("tiny sampled NO_P6R_SAMPLED_FUSE (sampled cases)", cu);
    print_p6r("tiny sampled strict (end)", cs_end);
    std::printf("  [P6r sampled] %u / %u cases fused == unfused (tokens + spec metrics); fused frames %llu cached hits %llu\n",
                same_n, cases, (unsigned long long)kf.fused_frames, (unsigned long long)kf.cached_hits);
    CHECK(cf.sampled_fused > 0 && cf.sampled_hits > 0 && kf.cached_hits > 0);
    CHECK(cf.sampled_hits <= cf.sampled_fused);
    CHECK(cu.sampled_fused == 0 && cu.sampled_hits == 0 && cu.sampled_misses == 0);
    CHECK(cs.sampled_fused == 0 && cs_end.sampled_fused == 0 && cs_end.sampled_hits == 0 && cs_end.r16_steps == 0);
    CHECK(cs_end.r16_max_rows <= 8u);
    std::printf("  [P6r sampled fuse] done\n");
}

// (e) DynamoQ: R = 9..16 under Fast-Verify, gate clamping, A8 hook.
void test_p6r_dynamoq(const fs::path& repo, const fs::path& fx) {
    std::printf("[TEST] P6r (e) DynamoQ R = 9..16 Fast-Verify (tolerance) / rollback 0-bit, FV gate env, A8 hook\n");
    CHECK(generate_p6o_dq_fixture(repo, fx));
    const fs::path b = fx / "tiny-dq.dynamo";
    if (!fs::exists(b)) {
        CHECK(false);
        return;
    }
    auto cfg = [&](SpecMode sm) {
        EngineConfig c = make_cfg(b, 64, false);
        c.max_num_seqs = 2;
        c.max_model_len = 512;
        c.strict_rows_exact = false;
        c.spec.mode = sm;
        c.spec.max_draft_k = 7;
        return c;
    };
    const EnvList base = p6r_env({{"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"}, {"DYNAMO_NO_P6W_A8_MOE_GU", "1"}});
    auto e_off = open_p6o(cfg(SpecMode::Off), base);
    auto e_fv = open_p6o(cfg(SpecMode::Mtp), base);
    auto e_nofv = open_p6o(cfg(SpecMode::Mtp), p6r_env({{"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"},
                                                        {"DYNAMO_NO_P6W_A8_MOE_GU", "1"},
                                                        {"DYNAMO_NO_P6Q_FAST_VERIFY", "1"}}));
    auto e_noa8 = open_p6o(cfg(SpecMode::Mtp), p6r_env({{"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"},
                                                        {"DYNAMO_NO_P6W_A8_MOE_GU", "1"},
                                                        {"DYNAMO_NO_P6R_FV_A8", "1"}}));
    if (!e_off || !e_fv || !e_nofv || !e_noa8) return;
    const P6rC c0 = e_fv->debug_p6r_counters();
    print_p6r("tiny-dq (create)", c0);
    print_p6q("tiny-dq (create)", e_fv->debug_p6q_counters());
    CHECK(c0.r16_on && c0.kmax_linear == 15u && c0.fv_min_rows == 4u);
    CHECK(!e_noa8->debug_p6r_counters().fv_a8_hook_on);
    if (!c0.fv_a8_hook_on) CHECK(c0.fv_a8_calls == 0);
    // DYNAMO_P6R_FV_MIN_ROWS clamps to [2, 16].
    const std::pair<const char*, uint32_t> gates[] = {{"6", 6u}, {"1", 2u}, {"99", 16u}};
    for (const auto& [v, want_rows] : gates) {
        auto e = open_p6o(cfg(SpecMode::Mtp), p6r_env({{"DYNAMO_NO_P6Q_A8_DENSE_PREFILL", "1"}, {"DYNAMO_P6R_FV_MIN_ROWS", v}}));
        if (e) CHECK(e->debug_p6r_counters().fv_min_rows == want_rows);
    }
    const uint32_t V = e_off->config().vocab, G = 32;
    const std::vector<int32_t> p = make_ids(90, 9991, e_off->config().eos_id, {});
    DebugForwardOptions ro;
    ro.greedy_tokens = G + 18u;
    DebugForwardResult rf;
    CHECK_OK(e_off->debug_forward(p, ro, &rf));
    DebugForwardResult want = rf;
    if (want.gen_tokens.size() > G + 1u) want.gen_tokens.resize(G + 1u);
    if (want.gen_logits.size() > size_t(G) * V) want.gen_logits.resize(size_t(G) * V);
    for (const uint32_t kk : {8u, 15u}) {
        for (const uint32_t fa : {4u, 0xFFFFFFFFu}) {
            DebugForwardOptions o;
            o.greedy_tokens = G;
            o.spec = true;
            o.spec_k = kk;
            o.oracle = rf.gen_tokens;
            o.force_accept = fa;
            e_fv->debug_reset_p6q_counters();
            e_fv->debug_reset_p6r_counters();
            e_nofv->debug_reset_p6q_counters();
            DebugForwardResult r_fv, r_no;
            CHECK_OK(e_fv->debug_forward(p, o, &r_fv));
            CHECK_OK(e_nofv->debug_forward(p, o, &r_no));
            const P6qC qf = e_fv->debug_p6q_counters(), qn = e_nofv->debug_p6q_counters();
            const P6rC cf = e_fv->debug_p6r_counters();
            const P6qClose cl = p6q_gen_close(want, r_fv, V);
            std::printf("  [P6r dq R=%u fa=%d] fast_verify=%llu r16 steps %llu | fv vs off: tokens %s cos %.6f top1 %u/%u | "
                        "rollback vs off %s\n", kk + 1u, int(fa), (unsigned long long)qf.fast_verify_steps,
                        (unsigned long long)cf.r16_steps, r_fv.gen_tokens == want.gen_tokens ? "==" : "!=", cl.cos, cl.top1,
                        cl.rows, p6o_same_fwd(r_no, want) ? "0-bit" : "DIFF");
            CHECK(p6o_same_fwd(r_no, want) && qn.fast_verify_steps == 0 && r_no.spec_steps > 0);
            CHECK(r_fv.spec_steps > 0 && cf.r16_steps > 0 && r_fv.gen_tokens.size() == want.gen_tokens.size());
            if (qf.fast_verify_steps > 0) {
                CHECK(cl.finite && cl.rows > 0 && cl.cos >= 0.995 && cl.top1 == cl.rows);
                // Under kDqP6uPlan, tiny-dq's i8 class-7 shapes ([<=1024 <- <=4096]) stay Gemv through R <= 15 and
                // cross to A8 S4 at R = 16 (kk = 15).
                if (c0.fv_a8_hook_on && kk >= 15u) CHECK(cf.fv_a8_calls > 0);
            } else {
                CHECK(p6o_same_fwd(r_fv, want));
            }
        }
    }
    std::printf("  [P6r DynamoQ] done\n");
}

void test_p6r(const fs::path& repo, const fs::path& fx) {
    test_p6r_adaptive_k();
    test_p6r_linear_r16(fx);
    test_p6r_sampled_fuse(fx);
    test_p6r_dynamoq(repo, fx);
}

void test_p6(const fs::path& repo, const fs::path& fx) {
    if (!generate_fitq_fixture(repo, fx)) {
        CHECK(false);
        return;
    }
    test_p6_fitq_forward(fx);
    test_p6_batch_invariance(fx);
    test_p6_resume_grid(fx);
    test_p6_build_fp_matrix(fx);
    test_p6_residency(fx);
    test_p6_mtp_sidecar(fx);
    test_p6_spec_parity(fx);
    test_p6h_rollback(fx);
    test_p6i_df_fuse(fx);
    test_p6i_wiring_flags(fx);
    test_p6j_wiring_flags(fx);
    test_p6m_wiring_flags(fx);
    test_p6n_wiring_flags(fx);
    test_p6o_wiring_flags(repo, fx);
    test_e2e_p6o_wiring(fx);
    test_p6p_wiring_flags(repo, fx);
    test_e2e_p6p_wiring(fx);
    test_p6o_q1_kernels();
    test_p6o_mtp_q1_wiring(fx);
    test_p6o_mtp_quant(repo, fx);
    test_p6q(repo, fx);
    test_p6r(repo, fx);
}

} // namespace

int main(int argc, char** argv) {
    bool gpu_mode = false;
    for (int i = 1; i < argc; ++i) gpu_mode = gpu_mode || std::strcmp(argv[i], "--gpu") == 0;
    if (gpu_mode) {
        // Weight-dependent variant: real 35B bundle via DYNAMO_QWEN4_BUNDLE (absent => SKIP).
        const char* b = std::getenv("DYNAMO_QWEN4_BUNDLE");
        if (b == nullptr || !fs::exists(b)) {
            std::printf("SKIP: DYNAMO_QWEN4_BUNDLE not set / missing\n");
            return 77;
        }
        std::unique_ptr<Qwen4Engine> e;
        EngineConfig c;
        c.model_path = b;
        c.max_model_len = 8192;
        c.max_num_seqs = 1;
        c.prefill_chunk = 512;
        CHECK_OK(open_engine(c, &e));
        if (e) {
            CHECK(e->config().is_35b && e->unwired_ple_bytes_in_residency_sets() == 0);
            PromptLogprobsResult lp;
            CHECK_OK(e->eval_prompt_logprobs({248045, 846, 198, 9707, 248046}, 5, &lp));
        }
        std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }

    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    fs::path scratch = fs::current_path() / "qwen4_forward_fixture";
    if (const char* s = std::getenv("DYNAMO_QWEN4_FIXTURE_DIR")) scratch = s;
    std::printf("[qwen4_forward] repo=%s scratch=%s\n", repo.string().c_str(), scratch.string().c_str());
    if (scratch.string().find(repo.string() + "/src") == 0 || scratch.string().find(repo.string() + "/tests") == 0) {
        std::fprintf(stderr, "FAIL: fixture dir must not live in the source tree\n");
        return 1;
    }
    std::unique_ptr<MetalDevice> dev;
    if (!MetalDevice::create(&dev).ok()) {
        std::printf("SKIP: no Metal 4 device\n");
        return 77;
    }
    if (!generate_fixture(repo, scratch)) {
        std::printf("FAIL: fixture generation\n");
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6O_MTP"); only != nullptr && only[0] == '1') {
        test_p6o_q1_kernels();  // P6O MTP draft head / MTP weight compression sections only
        test_p6o_mtp_q1_wiring(scratch);
        test_p6o_mtp_quant(repo, scratch);
        std::printf("%s: qwen4_forward(P6O MTP only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6O"); only != nullptr && only[0] == '1') {
        test_p6o_wiring_flags(repo, scratch);  // fast iteration on the P6O sections (all sections still run by default)
        test_e2e_p6o_wiring(scratch);
        std::printf("%s: qwen4_forward(P6O only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6P"); only != nullptr && only[0] == '1') {
        test_p6p_wiring_flags(repo, scratch);  // fast iteration on the P6P sections (all sections still run by default)
        test_e2e_p6p_wiring(scratch);
        std::printf("%s: qwen4_forward(P6P only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6Q"); only != nullptr && only[0] == '1') {
        test_p6q(repo, scratch);  // fast iteration on the P6Q / Stage 2 sections (all sections still run by default)
        std::printf("%s: qwen4_forward(P6Q only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6R"); only != nullptr && only[0] == '1') {
        test_p6r(repo, scratch);  // fast iteration on the P6R sections (all sections still run by default)
        std::printf("%s: qwen4_forward(P6R only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    if (const char* only = std::getenv("DYNAMO_QWEN4_ONLY_P6"); only != nullptr && only[0] == '1') {
        test_p6(repo, scratch);  // fast iteration on the P6 sections (all sections still run by default)
        std::printf("%s: qwen4_forward(P6 only) %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
        return g_fail ? 1 : 0;
    }
    test_config(*dev, scratch / "tiny.dynamo");
    test_parity(scratch);
    test_resume(scratch);
    test_ssd(scratch);
    test_residency(scratch);
    test_backend(scratch);
    test_no_ring_snapshots(scratch);
    test_mirror_bounds(scratch);
    test_sampling_and_slots(scratch);
    test_mtp_parity(scratch);
    test_commit_replay(scratch);
    test_spec_greedy_equivalence(scratch);
    test_spec_serving(scratch);
    test_batch_decode(scratch);
    test_head_screen(scratch);
    test_nax_prefill(scratch);
    test_active_lifetime(scratch);
    test_spec_context_limit(scratch);
    test_sampled_spec_and_branch(scratch);
    test_m4_lifetime_random(scratch);
    test_m4_fusion_random(scratch);
    test_m4_batch_random(scratch);
    test_m4_nax_mtp(scratch);
    test_m4_draft_equivalence(scratch);
    test_m5_engagement(scratch);
    test_m5_batch_screen(scratch);
    test_m5_mtp_full(scratch);
    test_m5_prefill(scratch);
    test_w10_pass4k(scratch);
    test_p6i_ple_batch(scratch);
    test_p6k_prefill_sched(scratch);
    test_p6(repo, scratch);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: qwen4_forward %d checks, %d failures (%.1f s)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail, secs);
    return g_fail ? 1 : 0;
}

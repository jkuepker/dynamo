// src/main_serve.cpp — Native C++20 `dynamo-serve` OpenAI/SSE HTTP Server CLI (multi-family, roadmap §8.1)
//
// Startup sequence:
//   1. Parse the CLI (every v0.18.0 flag + `--family`, `--metallib-dir`, `--prefault-unwired`), recording which
//      flags the user set explicitly.
//   2. Resolve the bundle: ModelRegistry::resolve(model_path, forced_family) -> ModelBackend + BundleInfo.
//   3. Apply backend->defaults(info) to every field the user did NOT set.
//   4. Validate the request against the family (fail fast, listing the supported set).
//   5. Size the unwired RAM KV pool from KVPoolGeometry::compute(backend->kv_geometry_spec(...)) (grow-only
//      auto-size exactly as v0.18.0; explicit --ram-cache-gb only warns).
//   6. Build tokenizer / chat template / engine through the backend.
//   7. Start OpenAiApiHandler(engine, tokenizer, template, parser_factory, launch_meta) + HttpServer.
//   8. Log family, bundle version, KV geometry, spec mode and metallib location.
//
// Zero-Python, zero-GC; graceful SIGINT/SIGTERM shutdown. No family header is included here: family
// knowledge flows in through ModelBackend / ModelDefaults / BundleInfo.

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"
#include "server/server_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

void print_usage(const char* argv0) {
    fmt::print(stderr,
        "Usage: {} --model <path> [options]\n"
        "\n"
        "Model & Runtime:\n"
        "  --model <path>              Path to packed .dynamo bundle (v1 or v2), FITQ .fitq container, or HF snapshot directory (required)\n"
        "  --family <f>                auto|inkling2|qwen4|muse_glimmer|nemochonk (default: auto = from bundle header)\n"
        "  --tokenizer-dir <path>      Tokenizer directory (default: family candidates next to the bundle, then HF cache)\n"
        "  --metallib <path>           Explicit .metallib override (wins over --metallib-dir)\n"
        "  --metallib-dir <dir>        Directory holding <family>.metallib (default: build metallib dir)\n"
        "  --served-model-name <name>  Model ID reported on /v1/models (default: family default)\n"
        "  --quant <tier>              Weight tier label: native|p12|fp8-attn|turbo (default: p12)\n"
        "  --max-model-len <N>         Maximum context length in tokens (default: family default; cap 1048576)\n"
        "  --max-batch <N>             Max concurrent sequences / --max-num-seqs (default: 16)\n"
        "  --prefill-chunk <N>         Prefill chunk size (default: family default, 4096)\n"
        "  --busy-chunk <N>            Prefill chunk size while decode active (default: family default, 2048)\n"
        "  --kv-dtype <dtype>          KV cache dtype: bf16|q8|wht-q8|wht-q4 (default: family default)\n"
        "  --kv-page-tokens <N>        Tokens per paged full-attn KV block (default: 256)\n"
        "  --prefault-unwired          Pre-fault unwired slabs (e.g. Qwen4 PLE) at startup (env DYNAMO_PREFAULT_UNWIRED)\n"
        "\n"
        "Speculative Decoding:\n"
        "  --spec <mode>               off|suffix|dspark|cascade|mtp|dflash2|suffix+dflash2|suffix+mtp|nax-draft-16|solospec\n"
        "                              (legacy Inkling2 aliases: dflash|dflash-tree|dflash-chain; default: family default;\n"
        "                              modes a family does not support are rejected at startup)\n"
        "  --draft-model <path>        Drafter checkpoint override: .fitq | safetensors dir | .dynamo (DFlash2 modes)\n"
        "  --mtp-sidecar <path>        Optional MTP sidecar bundle (e.g. FP8 .dynamo) for targets without built-in MTP\n"
        "  --verify-fitq-payload       Verify the full FITQ payload SHA-256 at startup (slow; off by default)\n"
        "  --draft-tier <tier>         bf16|fp8|nvfp4 (Inkling2 only; default: bf16)\n"
        "  --spec-k <N>                Max draft tokens (<= 7 for DSpark, <= 16 for DFlash2; default: 7)\n"
        "  --dflash-model <path>       Path to incoai/Inkling-2-Mini-DFlash2 HF directory or bundle (Inkling2 only)\n"
        "  --dflash-k <N>              Max DFlash2 block-diffusion draft tokens (1..16)\n"
        "  --dflash-prec <prec>        DFlash2 weight precision: bf16|int8|mixed|int4|int4_g32 (default: int4_g32)\n"
        "  --dflash-tree [0|1]         Enable/disable DFlash2 multi-branch tree verification (env: DYNAMO_DFLASH_TREE)\n"
        "  --no-dflash-tree            Disable DFlash2 tree verification (force linear chain)\n"
        "  --spec-cut <adaptive|float> Adaptive cutoff or fixed probability threshold (default: adaptive)\n"
        "  --no-head-screen            Disable greedy FP8 unembed screen\n"
        "\n"
        "Prefix Cache (RAM + NVMe SSD):\n"
        "  --ssd-cache-dir <dir>       NVMe SSD radix/ring cache directory (empty = RAM-only)\n"
        "  --ssd-cache-gb <GiB>        Max SSD cache size in GiB (default: 64)\n"
        "  --ram-cache-gb <GiB>        Max unwired L1 RAM radix cache in GiB (default: 8, auto-sized to max_model_len)\n"
        "  --ssd-io-threads <N>        F_NOCACHE pread worker threads (default: 4)\n"
        "  --no-prefix-cache           Disable radix prefix cache\n"
        "  --no-ring-snapshots         Disable prompt-boundary recurrent/ring snapshots\n"
        "\n"
        "Kernel & Server Options:\n"
        "  --host <addr>               Listen address (default: 127.0.0.1)\n"
        "  --port <port>               Listen TCP port (default: 8080)\n"
        "  --int8-qk                   Enable opt-in INT8 QK NAX long-context prefill\n"
        "  --no-wire                   Skip startup MTLResidencySet weight wiring\n"
        "  --no-macro-fused            Use modular visit path\n"
        "  --strict-rows-exact         Enforce bitwise 1-row==R-row attention\n"
        "  -h, --help                  Show this help message\n",
        argv0);
}

bool parse_u32(std::string_view sv, uint32_t* out) {
    try {
        unsigned long v = std::stoul(std::string(sv));
        if (v > UINT32_MAX) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64(std::string_view sv, uint64_t* out) {
    try {
        *out = std::stoull(std::string(sv));
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32(std::string_view sv, float* out) {
    try {
        *out = std::stof(std::string(sv));
        return true;
    } catch (...) {
        return false;
    }
}

// Flags whose value must NOT be overwritten by ModelBackend defaults (§8.1 step 3).
struct ExplicitFlags {
    bool served_model_name = false;
    bool tokenizer_dir     = false;
    bool spec              = false;
    bool kv_dtype          = false;
    bool max_model_len     = false;
    bool prefill_chunk     = false;
    bool busy_chunk        = false;
    bool ram_cache_gb      = false;
    bool draft_tier        = false;
    bool metallib          = false;
};

const char* spec_mode_name(dynamo::SpecMode m) {
    switch (m) {
        case dynamo::SpecMode::Off:           return "off";
        case dynamo::SpecMode::SuffixOnly:    return "suffix";
        case dynamo::SpecMode::DSpark:        return "dspark";
        case dynamo::SpecMode::Cascade:       return "cascade";
        case dynamo::SpecMode::Mtp:           return "mtp";
        case dynamo::SpecMode::DFlash2:       return "dflash2";
        case dynamo::SpecMode::SuffixDFlash2: return "suffix+dflash2";
        case dynamo::SpecMode::SuffixMtp:     return "suffix+mtp";
        case dynamo::SpecMode::NaxDraft16:    return "nax-draft-16";
        case dynamo::SpecMode::SoloSpec:      return "solospec";
    }
    return "?";
}

const char* kv_dtype_name(dynamo::KVDtype d) {
    switch (d) {
        case dynamo::KVDtype::BF16:              return "bf16";
        case dynamo::KVDtype::Q8_B32:            return "q8";
        case dynamo::KVDtype::WHT_KQ8B16_VQ8B32: return "wht-q8";
        case dynamo::KVDtype::WHT_KQ8B16_VQ4B32: return "wht-q4";
        default: break;  // armature-only dtypes (FP8_E4M3 / FP4_E2M1_G16) are not supported by Dynamo
    }
    return "?";
}

std::string list_supported(uint32_t mask, bool spec) {
    std::string out;
    for (uint32_t i = 0; i < 10; ++i) { // SpecMode 0..9 (SoloSpec = 9); KVDtype 0..3 (higher bits never set)
        if ((mask & (1u << i)) == 0) continue;
        if (!out.empty()) out.append(", ");
        out.append(spec ? spec_mode_name(static_cast<dynamo::SpecMode>(i))
                        : kv_dtype_name(static_cast<dynamo::KVDtype>(i)));
    }
    return out.empty() ? std::string("(none)") : out;
}

fs::path hf_hub_dir() {
    if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
        return hub;
    }
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
        return fs::path(hf_home) / "hub";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return fs::path(home) / ".cache" / "huggingface" / "hub";
    }
    return {};
}

// A directory "looks like" a tokenizer dir if it holds any backend's tokenizer file.
bool has_tokenizer_files(const fs::path& dir) {
    std::error_code ec;
    for (const char* rel : {"tiktoken/tokenizer.model", "tokenizer.model", "tiktoken.model",
                            "tokenizer.json", "tokenizer-compat/tokenizer.json"}) {
        if (fs::exists(dir / rel, ec)) return true;
    }
    return false;
}

// ModelDefaults::tokenizer_dir_candidates: paths relative to the bundle dir first, then HF hub repo ids
// ("org/name" -> <hub>/models--org--name/snapshots/*). Falls back to the bundle dir itself.
std::string resolve_tokenizer_dir(const std::string& model_path,
                                  const std::vector<std::string>& candidates) {
    std::error_code ec;
    const fs::path mp(model_path);
    const fs::path bundle_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();
    for (const auto& cand : candidates) {
        const fs::path rel = bundle_dir / cand;
        if (fs::is_directory(rel, ec) && has_tokenizer_files(rel)) {
            return rel.string();
        }
    }
    if (has_tokenizer_files(bundle_dir)) {
        return bundle_dir.string();
    }
    const fs::path hub = hf_hub_dir();
    if (!hub.empty()) {
        for (const auto& cand : candidates) {
            const size_t slash = cand.find('/');
            if (slash == std::string::npos || cand.find('/', slash + 1) != std::string::npos) continue;
            const fs::path snaps = hub / ("models--" + cand.substr(0, slash) + "--" + cand.substr(slash + 1)) /
                                   "snapshots";
            if (!fs::is_directory(snaps, ec)) continue;
            for (const auto& entry : fs::directory_iterator(snaps, ec)) {
                if (entry.is_directory() && has_tokenizer_files(entry.path())) {
                    return entry.path().string();
                }
            }
        }
    }
    return bundle_dir.string();
}

} // namespace

int main(int argc, char** argv) {
    dynamo::EngineConfig engine_cfg;
    dynamo::server::HttpServerConfig http_cfg;
    dynamo::server::ServerLaunchMeta launch_meta;
    ExplicitFlags explicit_flags;
    dynamo::ModelFamily forced_family = dynamo::ModelFamily::Unknown;
    std::string draft_tier_name;
    bool dflash_requested = false;
    bool dflash2_literal  = false; // `--spec dflash2` given verbatim (Inkling2 keeps its legacy alias for it)
    uint32_t pending_spec_k = 0;
    bool has_pending_spec_k = false;
    // Max drafts per verify step for row-capped spec modes (1 + k <= kMaxTokensPerStep).
    constexpr uint32_t kMaxDraftK = dynamo::kMaxTokensPerStep - 1u;

    auto next_val = [&](int& i, std::string_view flag, std::string_view eq_val,
                        std::string* out) -> bool {
        if (!eq_val.empty()) {
            *out = std::string(eq_val);
            return true;
        }
        if (i + 1 >= argc) {
            fmt::print(stderr, "Error: {} requires a value\n", flag);
            return false;
        }
        *out = argv[++i];
        return true;
    };

    // ------------------------------------------------------------------------------------------------
    // 1. Parse the CLI
    // ------------------------------------------------------------------------------------------------
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        std::string_view flag = arg;
        std::string_view eq_val;
        size_t eq = arg.find('=');
        if (eq != std::string_view::npos) {
            flag = arg.substr(0, eq);
            eq_val = arg.substr(eq + 1);
        }

        std::string val;
        if (flag == "-h" || flag == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (flag == "--model") {
            if (!next_val(i, flag, eq_val, &engine_cfg.model_path)) return 2;
        } else if (flag == "--family") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "auto") {
                forced_family = dynamo::ModelFamily::Unknown;
            } else if (val == "inkling2") {
                forced_family = dynamo::ModelFamily::Inkling2;
            } else if (val == "qwen4") {
                forced_family = dynamo::ModelFamily::Qwen4;
            } else if (val == "muse_glimmer" || val == "glimmer") {
                forced_family = dynamo::ModelFamily::MuseGlimmer;
            } else if (val == "nemochonk" || val == "chonk") {
                forced_family = dynamo::ModelFamily::NemoChonk;
            } else {
                fmt::print(stderr, "Error: unknown --family (expected auto|inkling2|qwen4|muse_glimmer|nemochonk): {}\n", val);
                return 2;
            }
        } else if (flag == "--tokenizer-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.tokenizer_dir)) return 2;
            explicit_flags.tokenizer_dir = true;
        } else if (flag == "--metallib") {
            if (!next_val(i, flag, eq_val, &engine_cfg.metallib_path)) return 2;
            explicit_flags.metallib = true;
        } else if (flag == "--metallib-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.metallib_dir)) return 2;
        } else if (flag == "--served-model-name") {
            if (!next_val(i, flag, eq_val, &engine_cfg.served_model_name)) return 2;
            explicit_flags.served_model_name = true;
        } else if (flag == "--host") {
            if (!next_val(i, flag, eq_val, &http_cfg.host)) return 2;
        } else if (flag == "--port") {
            uint32_t p = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &p) || p > 65535u) {
                fmt::print(stderr, "Error: invalid --port: {}\n", val);
                return 2;
            }
            http_cfg.port = static_cast<uint16_t>(p);
        } else if (flag == "--quant") {
            if (!next_val(i, flag, eq_val, &launch_meta.quant)) return 2;
        } else if (flag == "--spec") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            explicit_flags.spec = true;
            dflash2_literal = false;
            if (val == "off" || val == "none") {
                engine_cfg.spec.mode = dynamo::SpecMode::Off;
                dflash_requested = false;
            } else if (val == "suffix" || val == "suffix-only") {
                engine_cfg.spec.mode = dynamo::SpecMode::SuffixOnly;
                dflash_requested = false;
            } else if (val == "dspark") {
                engine_cfg.spec.mode = dynamo::SpecMode::DSpark;
                dflash_requested = false;
            } else if (val == "cascade") {
                engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                dflash_requested = false;
            } else if (val == "mtp") {
                engine_cfg.spec.mode = dynamo::SpecMode::Mtp;
                dflash_requested = false;
            } else if (val == "dflash2") {
                // Standalone DFlash2 drafter (SpecMode::DFlash2). Inkling2's legacy `--spec dflash2` alias is
                // remapped after the bundle family is resolved (step 3).
                engine_cfg.spec.mode = dynamo::SpecMode::DFlash2;
                dflash_requested = false;
                dflash2_literal = true;
            } else if (val == "suffix+dflash2") {
                engine_cfg.spec.mode = dynamo::SpecMode::SuffixDFlash2;
                dflash_requested = false;
            } else if (val == "suffix+mtp") {
                engine_cfg.spec.mode = dynamo::SpecMode::SuffixMtp;
                dflash_requested = false;
            } else if (val == "nax-draft-16") {
                engine_cfg.spec.mode = dynamo::SpecMode::NaxDraft16;
                dflash_requested = false;
            } else if (val == "solospec") {
                engine_cfg.spec.mode = dynamo::SpecMode::SoloSpec;
                dflash_requested = false;
            } else if (val == "dflash" || val == "dflash-cascade") {
                engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                dflash_requested = true;
            } else if (val == "dflash-tree" || val == "dflash2-tree" || val == "tree") {
                engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                dflash_requested = true;
                launch_meta.dflash_tree = 1;
            } else if (val == "dflash-chain" || val == "dflash2-chain") {
                engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                dflash_requested = true;
                launch_meta.dflash_tree = 0;
            } else {
                fmt::print(stderr, "Error: unknown --spec mode: {}\n", val);
                return 2;
            }
        } else if (flag == "--draft-model") {
            if (!next_val(i, flag, eq_val, &engine_cfg.draft_model_path)) return 2;
        } else if (flag == "--mtp-sidecar") {
            if (!next_val(i, flag, eq_val, &engine_cfg.mtp_sidecar_path)) return 2;
        } else if (flag == "--verify-fitq-payload") {
            engine_cfg.verify_fitq_payload = true;
        } else if (flag == "--dflash-tree") {
            std::string tval = std::string(eq_val);
            if (tval.empty() && (i + 1 < argc)) {
                std::string_view peek(argv[i + 1]);
                if (peek == "0" || peek == "1" || peek == "true" || peek == "false" ||
                    peek == "on" || peek == "off" || peek == "yes" || peek == "no") {
                    tval = argv[++i];
                }
            }
            if (tval.empty() || tval == "1" || tval == "true" || tval == "on" || tval == "yes") {
                launch_meta.dflash_tree = 1;
                dflash_requested = true;
                if (engine_cfg.spec.mode == dynamo::SpecMode::Off) {
                    engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                }
                explicit_flags.spec = true;
            } else if (tval == "0" || tval == "false" || tval == "off" || tval == "no") {
                launch_meta.dflash_tree = 0;
            } else {
                fmt::print(stderr, "Error: invalid --dflash-tree value (expected 0|1): {}\n", tval);
                return 2;
            }
        } else if (flag == "--no-dflash-tree") {
            launch_meta.dflash_tree = 0;
        } else if (flag == "--dflash-model") {
            if (!next_val(i, flag, eq_val, &launch_meta.dflash_model)) return 2;
            dflash_requested = true;
            if (engine_cfg.spec.mode == dynamo::SpecMode::Off) {
                engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
            }
            explicit_flags.spec = true;
        } else if (flag == "--dflash-k") {
            uint32_t dk = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &dk) || dk == 0 || dk > 16u) {
                fmt::print(stderr, "Error: invalid --dflash-k (must be 1..16): {}\n", val);
                return 2;
            }
            launch_meta.dflash_k = dk;
            engine_cfg.spec.max_draft_k = std::min<uint32_t>(dk, kMaxDraftK);
        } else if (flag == "--dflash-prec") {
            if (!next_val(i, flag, eq_val, &val) ||
                (val != "bf16" && val != "int8" && val != "mixed" && val != "mixed32" &&
                 val != "int4" && val != "int4_g64" && val != "int4_g32" &&
                 val != "int4_g32_kp8" && val != "int4_perrow" &&
                 val != "nvfp4" && val != "nvfp4_g16")) {
                fmt::print(stderr,
                    "Error: invalid --dflash-prec (must be bf16|int8|mixed|mixed32|int4|int4_g64|int4_g32|int4_g32_kp8|int4_perrow|nvfp4|nvfp4_g16): {}\n",
                    val);
                return 2;
            }
            launch_meta.dflash_prec = val;
        } else if (flag == "--draft-tier") {
            if (!next_val(i, flag, eq_val, &draft_tier_name)) return 2;
            if (draft_tier_name != "bf16" && draft_tier_name != "fp8" &&
                draft_tier_name != "nvfp4" && draft_tier_name != "nvfp4-sidecar") {
                fmt::print(stderr, "Error: unknown --draft-tier: {}\n", draft_tier_name);
                return 2;
            }
            explicit_flags.draft_tier = true;
        } else if (flag == "--spec-k") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pending_spec_k) ||
                pending_spec_k > 16u) {
                fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n", kMaxDraftK, val);
                return 2;
            }
            has_pending_spec_k = true;
        } else if (flag == "--spec-cut") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            launch_meta.spec_cut = val;
            if (val == "adaptive") {
                engine_cfg.spec.adaptive_cut = true;
            } else {
                float c = 0.5f;
                if (!parse_f32(val, &c) || c < 0.0f || c > 1.0f) {
                    fmt::print(stderr, "Error: invalid --spec-cut: {}\n", val);
                    return 2;
                }
                engine_cfg.spec.adaptive_cut = false;
                engine_cfg.spec.fixed_cut = c;
            }
        } else if (flag == "--kv-dtype") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            explicit_flags.kv_dtype = true;
            if (val == "bf16") {
                engine_cfg.kv_dtype = dynamo::KVDtype::BF16;
            } else if (val == "q8" || val == "q8-b32") {
                engine_cfg.kv_dtype = dynamo::KVDtype::Q8_B32;
            } else if (val == "wht-q8" || val == "wht_kq8b16_vq8b32") {
                engine_cfg.kv_dtype = dynamo::KVDtype::WHT_KQ8B16_VQ8B32;
            } else if (val == "wht-q4" || val == "wht_kq8b16_vq4b32") {
                engine_cfg.kv_dtype = dynamo::KVDtype::WHT_KQ8B16_VQ4B32;
            } else {
                fmt::print(stderr, "Error: unknown --kv-dtype: {}\n", val);
                return 2;
            }
        } else if (flag == "--ssd-cache-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.ssd_cache_dir)) return 2;
            launch_meta.ssd_cache_dir = engine_cfg.ssd_cache_dir;
        } else if (flag == "--ssd-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ssd-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ssd_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
        } else if (flag == "--ram-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ram-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ram_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
            explicit_flags.ram_cache_gb = true;
        } else if (flag == "--max-model-len") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.max_model_len)) {
                fmt::print(stderr, "Error: invalid --max-model-len: {}\n", val);
                return 2;
            }
            explicit_flags.max_model_len = true;
        } else if (flag == "--max-batch" || flag == "--max-num-seqs") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.max_num_seqs)) {
                fmt::print(stderr, "Error: invalid {}: {}\n", flag, val);
                return 2;
            }
        } else if (flag == "--prefill-chunk") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.prefill_chunk)) {
                fmt::print(stderr, "Error: invalid --prefill-chunk: {}\n", val);
                return 2;
            }
            explicit_flags.prefill_chunk = true;
        } else if (flag == "--busy-chunk") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.busy_chunk)) {
                fmt::print(stderr, "Error: invalid --busy-chunk: {}\n", val);
                return 2;
            }
            explicit_flags.busy_chunk = true;
        } else if (flag == "--kv-page-tokens") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.kv_page_tokens)) {
                fmt::print(stderr, "Error: invalid --kv-page-tokens: {}\n", val);
                return 2;
            }
        } else if (flag == "--ssd-io-threads") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.ssd_io_threads)) {
                fmt::print(stderr, "Error: invalid --ssd-io-threads: {}\n", val);
                return 2;
            }
        } else if (flag == "--prefault-unwired") {
            engine_cfg.prefault_unwired = true;
        } else if (flag == "--int8-qk") {
            engine_cfg.enable_int8_qk_prefill = true;
        } else if (flag == "--no-prefix-cache") {
            engine_cfg.enable_prefix_cache = false;
        } else if (flag == "--no-ring-snapshots") {
            engine_cfg.enable_ring_snapshots = false;
        } else if (flag == "--no-wire") {
            engine_cfg.wire_weights_on_start = false;
        } else if (flag == "--no-head-screen") {
            engine_cfg.spec.enable_head_screen = false;
        } else if (flag == "--no-macro-fused") {
            engine_cfg.enable_macro_fused = false;
        } else if (flag == "--strict-rows-exact") {
            engine_cfg.strict_rows_exact = true;
        } else {
            fmt::print(stderr, "Error: unknown argument: {}\n", arg);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (engine_cfg.model_path.empty()) {
        fmt::print(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    // ------------------------------------------------------------------------------------------------
    // 2. Resolve the bundle (pread of the 4096 B header; no mmap, no Metal)
    // ------------------------------------------------------------------------------------------------
    const dynamo::ModelBackend* backend = nullptr;
    dynamo::BundleInfo info;
    dynamo::Status st = dynamo::ModelRegistry::resolve(engine_cfg.model_path, forced_family, &backend, &info);
    if (!st.ok() || backend == nullptr) {
        fmt::print(stderr, "[dynamo-serve] Failed to resolve model {}: {}\n", engine_cfg.model_path,
                   st.ok() ? std::string("no backend for bundle family") : st.message);
        return 1;
    }
    const std::string family_name(backend->family_name());
    const bool is_inkling2 = (backend->family() == dynamo::ModelFamily::Inkling2);
    engine_cfg.family = backend->family();

    // ------------------------------------------------------------------------------------------------
    // 3. Apply backend defaults to every field the user did not set
    // ------------------------------------------------------------------------------------------------
    dynamo::ModelDefaults defaults;
    st = backend->defaults(info, &defaults);
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] {} defaults failed: {}\n", family_name, st.message);
        return 1;
    }
    // Back-compat: `--spec dflash2` was historically an alias of the legacy DFlash2 cascade. A backend that does not
    // advertise the standalone SpecMode::DFlash2 keeps that alias; one that does gets the standalone mode.
    constexpr uint32_t kDFlash2Bit = 1u << static_cast<uint32_t>(dynamo::SpecMode::DFlash2);
    if (dflash2_literal && engine_cfg.spec.mode == dynamo::SpecMode::DFlash2 &&
        defaults.supported_spec_mask != 0 && (defaults.supported_spec_mask & kDFlash2Bit) == 0) {
        engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
        dflash_requested = true;
    }
    if (engine_cfg.verify_fitq_payload && info.container != dynamo::BundleContainer::Fitq) {
        fmt::print(stderr, "[dynamo-serve] Warning: --verify-fitq-payload ignored (bundle is not a FITQ container)\n");
    }
    if (!explicit_flags.served_model_name) engine_cfg.served_model_name = defaults.served_model_name;
    if (!explicit_flags.spec)              engine_cfg.spec.mode         = defaults.default_spec;
    if (!explicit_flags.kv_dtype)          engine_cfg.kv_dtype          = defaults.default_kv_dtype;
    if (!explicit_flags.max_model_len)     engine_cfg.max_model_len     = defaults.default_max_model_len;
    if (!explicit_flags.prefill_chunk)     engine_cfg.prefill_chunk     = defaults.default_prefill_chunk;
    if (!explicit_flags.busy_chunk)        engine_cfg.busy_chunk        = defaults.default_busy_chunk;
    if (!explicit_flags.tokenizer_dir) {
        engine_cfg.tokenizer_dir = resolve_tokenizer_dir(engine_cfg.model_path, defaults.tokenizer_dir_candidates);
    }

    // ------------------------------------------------------------------------------------------------
    // 4. Validate against the family (fail fast, listing the supported set)
    // ------------------------------------------------------------------------------------------------
    const auto spec_bit = 1u << static_cast<uint32_t>(engine_cfg.spec.mode);
    if (dflash_requested && !is_inkling2) {
        fmt::print(stderr, "Error: --spec dflash / --dflash-* are not supported for family {} (supported --spec: {})\n",
                   family_name, list_supported(defaults.supported_spec_mask, true));
        return 2;
    }
    if (defaults.supported_spec_mask != 0 && (defaults.supported_spec_mask & spec_bit) == 0) {
        fmt::print(stderr, "Error: --spec {} is not supported for family {} (supported: {})\n",
                   spec_mode_name(engine_cfg.spec.mode), family_name,
                   list_supported(defaults.supported_spec_mask, true));
        return 2;
    }
    const auto kv_bit = 1u << static_cast<uint32_t>(engine_cfg.kv_dtype);
    if (defaults.supported_kv_mask != 0 && (defaults.supported_kv_mask & kv_bit) == 0) {
        fmt::print(stderr, "Error: --kv-dtype {} is not supported for family {} (supported: {})\n",
                   kv_dtype_name(engine_cfg.kv_dtype), family_name,
                   list_supported(defaults.supported_kv_mask, false));
        return 2;
    }
    if (engine_cfg.max_model_len == 0 || engine_cfg.max_model_len > defaults.max_model_len_cap) {
        fmt::print(stderr, "Error: --max-model-len {} must be in 1..{} for family {}\n",
                   engine_cfg.max_model_len, defaults.max_model_len_cap, family_name);
        return 2;
    }
    if (explicit_flags.draft_tier) {
        if (!is_inkling2) {
            fmt::print(stderr, "Error: --draft-tier is not supported for family {} (Inkling2 only)\n", family_name);
            return 2;
        }
        // Inkling2 bundle-header DraftWeightTier wire values (family-scoped uint8, BundleInfo::draft_tier).
        engine_cfg.spec.draft_tier = draft_tier_name == "bf16" ? 0u : (draft_tier_name == "fp8" ? 1u : 2u);
    }

    if (has_pending_spec_k) {
        if (!dflash_requested && pending_spec_k > kMaxDraftK) {
            fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n", kMaxDraftK, pending_spec_k);
            return 2;
        }
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(pending_spec_k, kMaxDraftK);
        if (dflash_requested && launch_meta.dflash_k == 0) {
            launch_meta.dflash_k = pending_spec_k;
        }
    }

    // DFlash2 (Inkling2-only) launch environment; directory discovery lives in inkling2_backend.cpp.
    if (dflash_requested) {
        ::setenv("DYNAMO_DFLASH_MODE", "dflash", 1);
        if (!launch_meta.dflash_model.empty()) {
            ::setenv("DYNAMO_DFLASH_DIR", launch_meta.dflash_model.c_str(), 1);
        }
        if (launch_meta.dflash_k > 0) {
            std::string ks = std::to_string(launch_meta.dflash_k);
            ::setenv("DYNAMO_DFLASH_K", ks.c_str(), 1);
        }
        if (!launch_meta.dflash_prec.empty()) {
            ::setenv("DYNAMO_DFLASH_PREC", launch_meta.dflash_prec.c_str(), 1);
        }
        if (launch_meta.dflash_tree == 1) {
            ::setenv("DYNAMO_DFLASH_TREE", "1", 1);
        } else if (launch_meta.dflash_tree == 0) {
            ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
        }
    } else {
        ::unsetenv("DYNAMO_DFLASH_MODE");
        if (launch_meta.dflash_tree == 0) {
            ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
        }
    }
    if (engine_cfg.prefault_unwired) {
        ::setenv("DYNAMO_PREFAULT_UNWIRED", "1", 1);
    }

    // ------------------------------------------------------------------------------------------------
    // 5. Size KV and memory: unwired RAM KV pool from the backend geometry (grow-only, as v0.18.0)
    // ------------------------------------------------------------------------------------------------
    if (engine_cfg.kv_page_tokens == 0u) {
        engine_cfg.kv_page_tokens = dynamo::kDefaultGlobalPageTokens;
    }
    dynamo::KVGeometrySpec kv_spec;
    st = backend->kv_geometry_spec(info, engine_cfg, &kv_spec);
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] {} KV geometry failed: {}\n", family_name, st.message);
        return 1;
    }
    dynamo::KVPoolGeometry geom;
    st = dynamo::KVPoolGeometry::compute(kv_spec, engine_cfg.kv_dtype, engine_cfg.kv_page_tokens, &geom);
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] Invalid KV geometry ({} kv_dtype={} page_tokens={}): {}\n",
                   family_name, kv_dtype_name(engine_cfg.kv_dtype), engine_cfg.kv_page_tokens, st.message);
        return 2;
    }
    {
        const uint64_t page_toks = geom.page_tokens;
        const uint64_t min_pages = (static_cast<uint64_t>(engine_cfg.max_model_len) + page_toks - 1ULL) / page_toks;
        const uint64_t min_ram_bytes = geom.ram_bytes_for(engine_cfg.max_model_len);
        if (!explicit_flags.ram_cache_gb && engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            engine_cfg.ram_cache_max_bytes = min_ram_bytes;
            fmt::print(stderr,
                       "[dynamo-serve] Auto-sized unwired RAM KV pool to {:.2f} GiB ({} pages) to fit max_model_len={} (demand-paged)\n",
                       static_cast<double>(min_ram_bytes) / kGiB, min_pages, engine_cfg.max_model_len);
        } else if (explicit_flags.ram_cache_gb && engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            const uint64_t fit_pages = engine_cfg.ram_cache_max_bytes / std::max<uint64_t>(1ULL, geom.page_bytes);
            const uint64_t fit_tokens = fit_pages * page_toks;
            fmt::print(stderr,
                       "[dynamo-serve] Warning: --ram-cache-gb ({:.2f} GiB) fits at most {} tokens (< max_model_len={}); need >= {:.2f} GiB\n",
                       static_cast<double>(engine_cfg.ram_cache_max_bytes) / kGiB, fit_tokens,
                       engine_cfg.max_model_len, static_cast<double>(min_ram_bytes) / kGiB);
        }
    }

    // Startup wired-memory + workspace + per-slot wired state budget check (roadmap §8.1 / §11).
    if (defaults.per_slot_wired_state_bytes > 0 || defaults.fixed_wired_workspace_bytes > 0 ||
        engine_cfg.wire_weights_on_start) {
        std::unique_ptr<dynamo::MetalDevice> probe_dev;
        if (dynamo::MetalDevice::create(&probe_dev).ok() && probe_dev) {
            const uint64_t wired_budget = probe_dev->wired_budget_bytes();
            const uint64_t wired_weights = engine_cfg.wire_weights_on_start ? info.wired_data_bytes : 0ULL;
            const uint64_t fixed_ws = defaults.fixed_wired_workspace_bytes;
            const uint64_t per_slot_wired = defaults.per_slot_wired_state_bytes;
            const uint64_t seqs = static_cast<uint64_t>(engine_cfg.max_num_seqs);
            uint64_t total_wired = 0;
            bool overflow = false;
            if (dynamo::wired_budget_exceeded(wired_budget, wired_weights, fixed_ws, seqs, per_slot_wired,
                                              &total_wired, &overflow)) {
                const bool slot_mul_ov = (per_slot_wired > 0 && seqs > UINT64_MAX / per_slot_wired);
                const uint64_t slot_state_bytes = slot_mul_ov ? UINT64_MAX : (seqs * per_slot_wired);
                fmt::print(stderr,
                           "[dynamo-serve] Error: wired memory budget exceeded for {} "
                           "(weights={:.2f} GiB + workspace={:.2f} GiB + slots {}x{:.1f} MiB={:.2f} GiB "
                           "> wired_budget={:.2f} GiB{}). "
                           "Lower --max-num-seqs or raise iogpu.wired_limit_mb.\n",
                           family_name,
                           static_cast<double>(wired_weights) / kGiB,
                           static_cast<double>(fixed_ws) / kGiB,
                           engine_cfg.max_num_seqs,
                           static_cast<double>(per_slot_wired) / (1024.0 * 1024.0),
                           slot_mul_ov ? 0.0 : (static_cast<double>(slot_state_bytes) / kGiB),
                           static_cast<double>(wired_budget) / kGiB,
                           overflow ? ", arithmetic overflow" : "");
                return 2;
            }
        }
    }

    // ------------------------------------------------------------------------------------------------
    // 6. Build tokenizer, chat template and engine through the backend
    // ------------------------------------------------------------------------------------------------
    fmt::print(stderr, "[dynamo-serve] Loading {} tokenizer from {}\n", family_name, engine_cfg.tokenizer_dir);
    std::unique_ptr<dynamo::Tokenizer> tokenizer;
    st = backend->create_tokenizer(engine_cfg.tokenizer_dir, info, &tokenizer);
    if (!st.ok() || !tokenizer) {
        fmt::print(stderr, "[dynamo-serve] Tokenizer load failed: {}\n", st.message);
        return 1;
    }
    fmt::print(stderr, "[dynamo-serve] Tokenizer ready (vocab_real={}, eos={}, pad={})\n",
               tokenizer->vocab_size_real(), tokenizer->eos_token_id(), tokenizer->pad_token_id());

    std::unique_ptr<dynamo::ChatTemplateRenderer> chat_template;
    st = backend->create_chat_template(*tokenizer, info, &chat_template);
    if (!st.ok() || !chat_template) {
        fmt::print(stderr, "[dynamo-serve] Chat template creation failed: {}\n", st.message);
        return 1;
    }

    fmt::print(stderr, "[dynamo-serve] Initializing {} engine from {}\n", family_name, engine_cfg.model_path);
    std::unique_ptr<dynamo::Engine> engine;
    st = backend->create_engine(engine_cfg, info, &engine);
    if (!st.ok() || !engine) {
        fmt::print(stderr, "[dynamo-serve] Engine creation failed: {}\n", st.message);
        return 1;
    }

    st = engine->start();
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] Engine start failed: {}\n", st.message);
        return 1;
    }

    // ------------------------------------------------------------------------------------------------
    // 7. Start the server
    // ------------------------------------------------------------------------------------------------
    launch_meta.model_family = family_name;
    launch_meta.bundle_format_version = info.format_version;
    launch_meta.build_info = fmt::format("dynamo v2 C++20/Metal4 ({}{})", family_name,
                                         info.container == dynamo::BundleContainer::Fitq ? ", fitq" : "");

    const dynamo::Tokenizer& tok_ref = *tokenizer;
    dynamo::server::ParserFactory parser_factory = [backend, &tok_ref](bool starts_in_reasoning) {
        return backend->create_reasoning_parser(tok_ref, starts_in_reasoning);
    };
    dynamo::server::OpenAiApiHandler api(*engine, *tokenizer, *chat_template, std::move(parser_factory),
                                         launch_meta);
    dynamo::server::HttpServer server(
        http_cfg,
        [&api](const dynamo::server::HttpRequest& req,
               dynamo::server::SseWriter* writer,
               dynamo::server::HttpResponse* resp,
               bool* handled_via_writer) {
            api.handle(req, writer, resp, handled_via_writer);
        });
    api.set_active_connections_source([&server]() { return server.active_connections(); });

    st = server.start();
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] HTTP server start failed: {}\n", st.message);
        engine->stop();
        return 1;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // ------------------------------------------------------------------------------------------------
    // 8. Log
    // ------------------------------------------------------------------------------------------------
    const std::string metallib_desc =
        !engine_cfg.metallib_path.empty()
            ? engine_cfg.metallib_path
            : (engine_cfg.metallib_dir.empty() ? std::string("<build default>")
                                               : engine_cfg.metallib_dir) + "/" + defaults.metallib_name;
    fmt::print(stderr,
               "[dynamo-serve] family={} bundle={}v{} wired={:.3f} GiB unwired={:.3f} GiB "
               "kv={} x {}h x {}d ({}; {} B/token, {} tok/page) spec={} metallib={}\n",
               family_name, info.container == dynamo::BundleContainer::Fitq ? "fitq-" : "", info.format_version,
               static_cast<double>(info.wired_data_bytes) / kGiB,
               static_cast<double>(info.unwired_data_bytes) / kGiB,
               kv_spec.num_full_layers, kv_spec.num_kv_heads, kv_spec.head_dim,
               kv_dtype_name(engine_cfg.kv_dtype), geom.token_bytes, geom.page_tokens,
               dflash_requested ? "dflash" : spec_mode_name(engine_cfg.spec.mode), metallib_desc);
    fmt::print(stderr, "[dynamo-serve] Listening on http://{}:{} (model={}, max_model_len={})\n",
               http_cfg.host, server.bound_port(), engine_cfg.served_model_name,
               engine_cfg.max_model_len);

    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    fmt::print(stderr, "[dynamo-serve] Shutting down...\n");
    server.stop();
    engine->stop();
    return 0;
}

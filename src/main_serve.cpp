// src/main_serve.cpp — Native C++20 `dynamo-serve` OpenAI/SSE HTTP Server CLI
//
// Zero-Python, zero-GC serving entrypoint wiring `Tokenizer`, `Engine`, `OpenAiApiHandler`,
// and `HttpServer` with graceful SIGINT/SIGTERM shutdown.

#include "dynamo/engine.hpp"
#include "dynamo/tokenizer.hpp"
#include "server/server_internal.hpp"

#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace {

std::atomic<bool> g_shutdown_requested{false};

void handle_signal(int /*sig*/) {
    g_shutdown_requested.store(true, std::memory_order_release);
}

void print_usage(const char* argv0) {
    fmt::print(stderr,
        "Usage: {} --model <path> [options]\n"
        "\n"
        "Model & Runtime:\n"
        "  --model <path>              Path to packed .dynamo bundle or HF snapshot directory (required)\n"
        "  --tokenizer-dir <path>      Tokenizer directory (default: model dir or parent of .dynamo)\n"
        "  --metallib <path>           Path to offline-compiled dynamo.metallib\n"
        "  --served-model-name <name>  Model ID reported on /v1/models (default: inkling-2-mini)\n"
        "  --quant <tier>              Weight tier label: native|p12|fp8-attn|turbo (default: p12)\n"
        "  --max-model-len <N>         Maximum context length in tokens (default: 65536; up to 1048576)\n"
        "  --max-batch <N>             Max concurrent sequences / --max-num-seqs (default: 16)\n"
        "  --prefill-chunk <N>         Prefill chunk size (default: 4096)\n"
        "  --busy-chunk <N>            Prefill chunk size while decode active (default: 2048)\n"
        "  --kv-dtype <dtype>          KV cache dtype: bf16|q8|wht-q8|wht-q4 (default: bf16)\n"
        "  --kv-page-tokens <N>        Tokens per paged full-attn KV block (default: 256)\n"
        "\n"
        "Speculative Decoding:\n"
        "  --spec <mode>               off|suffix|dspark|cascade|dflash|dflash-tree|dflash-chain (default: cascade)\n"
        "  --draft-tier <tier>         bf16|fp8|nvfp4 (default: bf16)\n"
        "  --spec-k <N>                Max draft tokens (<= 7 for DSpark, <= 16 for DFlash2; default: 7)\n"
        "  --dflash-model <path>       Path to incoai/Inkling-2-Mini-DFlash2 HF directory or bundle\n"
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
        "  --ram-cache-gb <GiB>        Max unwired L1 RAM radix cache in GiB (default: 8, auto-sized for >64K)\n"
        "  --ssd-io-threads <N>        F_NOCACHE pread worker threads (default: 4)\n"
        "  --no-prefix-cache           Disable radix prefix cache\n"
        "  --no-ring-snapshots         Disable prompt-boundary SWA/conv ring snapshots\n"
        "\n"
        "Kernel & Server Options:\n"
        "  --host <addr>               Listen address (default: 127.0.0.1)\n"
        "  --port <port>               Listen TCP port (default: 8080)\n"
        "  --int8-qk                   Enable opt-in INT8 QK NAX long-context prefill\n"
        "  --no-wire                   Skip startup MTLResidencySet weight wiring\n"
        "  --no-macro-fused            Use modular 7-launch visit path\n"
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

} // namespace

int main(int argc, char** argv) {
    dynamo::EngineConfig engine_cfg;
    engine_cfg.prefill_chunk = 4096u;
    dynamo::server::HttpServerConfig http_cfg;
    dynamo::server::ServerLaunchMeta launch_meta;
    bool dflash_requested = false;
    bool ram_cache_gb_explicit = false;
    uint32_t pending_spec_k = 0;
    bool has_pending_spec_k = false;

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
        } else if (flag == "--tokenizer-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.tokenizer_dir)) return 2;
        } else if (flag == "--metallib") {
            if (!next_val(i, flag, eq_val, &engine_cfg.metallib_path)) return 2;
        } else if (flag == "--served-model-name") {
            if (!next_val(i, flag, eq_val, &engine_cfg.served_model_name)) return 2;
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
            } else if (val == "dflash" || val == "dflash2" || val == "dflash-cascade") {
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
        } else if (flag == "--dflash-k") {
            uint32_t dk = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &dk) || dk == 0 || dk > 16u) {
                fmt::print(stderr, "Error: invalid --dflash-k (must be 1..16): {}\n", val);
                return 2;
            }
            launch_meta.dflash_k = dk;
            engine_cfg.spec.max_draft_k = std::min<uint32_t>(dk, dynamo::kDsparkMaxDraft);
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
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "bf16") {
                engine_cfg.spec.draft_tier = dynamo::DraftWeightTier::BF16;
            } else if (val == "fp8") {
                engine_cfg.spec.draft_tier = dynamo::DraftWeightTier::FP8;
            } else if (val == "nvfp4" || val == "nvfp4-sidecar") {
                engine_cfg.spec.draft_tier = dynamo::DraftWeightTier::NVFP4_Sidecar;
            } else {
                fmt::print(stderr, "Error: unknown --draft-tier: {}\n", val);
                return 2;
            }
        } else if (flag == "--spec-k") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pending_spec_k) ||
                pending_spec_k > 16u) {
                fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n",
                           dynamo::kDsparkMaxDraft, val);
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
            ram_cache_gb_explicit = true;
        } else if (flag == "--max-model-len") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.max_model_len)) {
                fmt::print(stderr, "Error: invalid --max-model-len: {}\n", val);
                return 2;
            }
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
        } else if (flag == "--busy-chunk") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.busy_chunk)) {
                fmt::print(stderr, "Error: invalid --busy-chunk: {}\n", val);
                return 2;
            }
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

    if (has_pending_spec_k) {
        if (!dflash_requested && pending_spec_k > dynamo::kDsparkMaxDraft) {
            fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n",
                       dynamo::kDsparkMaxDraft, pending_spec_k);
            return 2;
        }
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(pending_spec_k, dynamo::kDsparkMaxDraft);
        if (dflash_requested && launch_meta.dflash_k == 0) {
            launch_meta.dflash_k = pending_spec_k;
        }
    }

    if (dflash_requested) {
        ::setenv("DYNAMO_DFLASH_MODE", "dflash", 1);
        if (launch_meta.dflash_model.empty()) {
            const char* existing_dir = std::getenv("DYNAMO_DFLASH_DIR");
            if (existing_dir && existing_dir[0] != '\0') {
                launch_meta.dflash_model = existing_dir;
            } else {
                const std::filesystem::path model_parent =
                    std::filesystem::path(engine_cfg.model_path).parent_path();
                const std::filesystem::path sibling_prequant = model_parent / "dflash2-prequant";
                const char* kPrequantDirs[] = {
                    "weights/dflash2-prequant",
                    ".worktrees/weights/dflash2-prequant",
                };
                if (!model_parent.empty() &&
                    std::filesystem::exists(sibling_prequant / "model.safetensors") &&
                    std::filesystem::exists(sibling_prequant / "config.json")) {
                    launch_meta.dflash_model = sibling_prequant.string();
                } else {
                    for (const char* pq : kPrequantDirs) {
                        std::filesystem::path p(pq);
                        if (std::filesystem::exists(p / "model.safetensors") &&
                            std::filesystem::exists(p / "config.json")) {
                            launch_meta.dflash_model = p.string();
                            break;
                        }
                    }
                }
                if (launch_meta.dflash_model.empty()) {
                    std::filesystem::path hf_hub;
                    if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
                        hf_hub = hub;
                    } else if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
                        hf_hub = std::filesystem::path(hf_home) / "hub";
                    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                        hf_hub = std::filesystem::path(home) / ".cache" / "huggingface" / "hub";
                    }
                    const std::filesystem::path default_df = hf_hub / "models--incoai--Inkling-2-Mini-DFlash2";
                    if (!hf_hub.empty() && std::filesystem::exists(default_df)) {
                        launch_meta.dflash_model = default_df.string();
                    }
                }
            }
        }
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

    if (engine_cfg.tokenizer_dir.empty()) {
        std::filesystem::path mp(engine_cfg.model_path);
        std::filesystem::path cand =
            std::filesystem::is_directory(mp) ? mp : mp.parent_path();
        if (!std::filesystem::exists(cand / "tiktoken" / "tokenizer.model") &&
            !std::filesystem::exists(cand / "tokenizer.json")) {
            std::filesystem::path hf_hub;
            if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
                hf_hub = hub;
            } else if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
                hf_hub = std::filesystem::path(hf_home) / "hub";
            } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                hf_hub = std::filesystem::path(home) / ".cache" / "huggingface" / "hub";
            }
            const std::filesystem::path snaps_dir =
                hf_hub / "models--thinkingmachines--Inkling-2-Mini" / "snapshots";
            if (!hf_hub.empty() && std::filesystem::is_directory(snaps_dir)) {
                for (const auto& entry : std::filesystem::directory_iterator(snaps_dir)) {
                    if (entry.is_directory() &&
                        (std::filesystem::exists(entry.path() / "tiktoken" / "tokenizer.model") ||
                         std::filesystem::exists(entry.path() / "tokenizer.json"))) {
                        cand = entry.path();
                        break;
                    }
                }
            }
        }
        engine_cfg.tokenizer_dir = cand.string();
    }

    fmt::print(stderr, "[dynamo-serve] Loading tokenizer from {}\n", engine_cfg.tokenizer_dir);
    std::unique_ptr<dynamo::Tokenizer> tokenizer;
    dynamo::Status st = dynamo::Tokenizer::load(engine_cfg.tokenizer_dir, &tokenizer);
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] Tokenizer load failed: {}\n", st.message);
        return 1;
    }
    fmt::print(stderr, "[dynamo-serve] Tokenizer ready (vocab_real={}, eos={}, pad={})\n",
               tokenizer->vocab_size_real(), tokenizer->eos_token_id(), tokenizer->pad_token_id());

    {
        uint64_t visit_tok_bytes = 4096ULL; // BF16 default: 2048 K + 2048 V
        switch (engine_cfg.kv_dtype) {
            case dynamo::KVDtype::BF16:              visit_tok_bytes = 4096ULL; break;
            case dynamo::KVDtype::Q8_B32:            visit_tok_bytes = 2176ULL; break;
            case dynamo::KVDtype::WHT_KQ8B16_VQ8B32: visit_tok_bytes = 2240ULL; break;
            case dynamo::KVDtype::WHT_KQ8B16_VQ4B32: visit_tok_bytes = 1728ULL; break;
        }
        const uint32_t page_toks = (engine_cfg.kv_page_tokens > 0u) ? engine_cfg.kv_page_tokens : 256u;
        const uint64_t full_page_bytes = static_cast<uint64_t>(page_toks) *
                                         static_cast<uint64_t>(dynamo::kNumFullVisits) * visit_tok_bytes;
        const uint64_t min_pages = (static_cast<uint64_t>(engine_cfg.max_model_len) + page_toks - 1ULL) / page_toks;
        const uint64_t min_ram_bytes = min_pages * full_page_bytes;
        if (!ram_cache_gb_explicit && engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            engine_cfg.ram_cache_max_bytes = min_ram_bytes;
            fmt::print(stderr,
                       "[dynamo-serve] Auto-sized unwired RAM KV pool to {:.2f} GiB ({} pages) to fit max_model_len={} (demand-paged)\n",
                       static_cast<double>(min_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                       min_pages, engine_cfg.max_model_len);
        } else if (ram_cache_gb_explicit && engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            const uint64_t fit_pages = engine_cfg.ram_cache_max_bytes / std::max<uint64_t>(1ULL, full_page_bytes);
            const uint64_t fit_tokens = fit_pages * page_toks;
            fmt::print(stderr,
                       "[dynamo-serve] Warning: --ram-cache-gb ({:.2f} GiB) fits at most {} tokens (< max_model_len={}); need >= {:.2f} GiB\n",
                       static_cast<double>(engine_cfg.ram_cache_max_bytes) / (1024.0 * 1024.0 * 1024.0),
                       fit_tokens, engine_cfg.max_model_len,
                       static_cast<double>(min_ram_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }

    fmt::print(stderr, "[dynamo-serve] Initializing engine from {}\n", engine_cfg.model_path);
    std::unique_ptr<dynamo::Engine> engine;
    st = dynamo::Engine::create(engine_cfg, &engine);
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] Engine creation failed: {}\n", st.message);
        return 1;
    }

    st = engine->start();
    if (!st.ok()) {
        fmt::print(stderr, "[dynamo-serve] Engine start failed: {}\n", st.message);
        return 1;
    }

    dynamo::server::OpenAiApiHandler api(*engine, *tokenizer, launch_meta);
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

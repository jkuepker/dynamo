// src/models/inkling2/inkling2_backend.cpp — Inkling2 `ModelBackend` singleton (roadmap §4.2, §8.1, Appendix A).
//
// `create_engine` is the v0.18.0 `Engine::create` (src/model/engine.cpp) verbatim — same device / stream /
// arena sizing / weight load / build fingerprint / KV cache / CompositeKernelRegistry order — with three M1
// seams: (1) the metallib is resolved through `resolve_metallib_path` (an explicit `metallib_path` is
// loaded exactly as before; with no explicit path or dir the device keeps the v0.18.0 lazy
// `DYNAMO_DEFAULT_METALLIB` auto-load when nothing resolves), (2) the KV cache is created together with the
// family `InklingStateCodec`, (3) DFlash2 drafter directory discovery moved here from `dynamo-serve`.
// Every method is called at startup or admission only (never per layer / per kernel).

#include "inkling2_backend.hpp"

#include "inkling2_config.hpp"
#include "inkling2_state_codec.hpp"
#include "inkling2_weights.hpp"
#include "inkling_graph.hpp"

#include "tokenizer/tokenizer_internal.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/tokenizer.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>

namespace dynamo::inkling2 {

namespace {

namespace fs = std::filesystem;

constexpr const char* kMetallibName = "inkling2.metallib";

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

bool env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

// DFlash2 is requested through `DYNAMO_DFLASH_MODE` (anything but "0"/"off"), exactly as the drafter reads it.
bool dflash_mode_requested() noexcept {
    const char* m = std::getenv("DYNAMO_DFLASH_MODE");
    return m != nullptr && std::strcmp(m, "0") != 0 && std::strcmp(m, "off") != 0;
}

class Inkling2Backend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::Inkling2; }
    std::string_view family_name() const noexcept override { return "inkling2"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::defaults: null out pointer");
        }
        if (info.family != ModelFamily::Inkling2) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::defaults: bundle is not an Inkling2 bundle");
        }
        // v0.18.0 `dynamo-serve` defaults: EngineConfig defaults except `prefill_chunk = 4096`
        // (src/main_serve.cpp v0.18.0 set it explicitly before parsing flags).
        EngineConfig v018{};
        v018.prefill_chunk = 4096u;
        ModelDefaults d;
        d.served_model_name = "inkling-2-mini";
        d.metallib_name     = kMetallibName;
        // v0.18.0 fallback order: the bundle dir itself (checked by the caller), then the HF hub snapshot of
        // `thinkingmachines/Inkling-2-Mini` (`models--thinkingmachines--Inkling-2-Mini/snapshots/*`).
        d.tokenizer_dir_candidates = {"thinkingmachines/Inkling-2-Mini"};
        d.default_spec        = v018.spec.mode; // Cascade
        d.supported_spec_mask = (1u << static_cast<uint32_t>(SpecMode::Off)) |
                                (1u << static_cast<uint32_t>(SpecMode::SuffixOnly)) |
                                (1u << static_cast<uint32_t>(SpecMode::DSpark)) |
                                (1u << static_cast<uint32_t>(SpecMode::Cascade));
        d.default_kv_dtype    = v018.kv_dtype; // BF16
        d.supported_kv_mask   = (1u << static_cast<uint32_t>(KVDtype::BF16)) |
                                (1u << static_cast<uint32_t>(KVDtype::Q8_B32)) |
                                (1u << static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ8B32)) |
                                (1u << static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ4B32));
        d.default_max_model_len = v018.max_model_len;  // 65536
        d.max_model_len_cap     = 1048576u;
        d.default_prefill_chunk = v018.prefill_chunk;  // 4096 (v0.18.0 dynamo-serve)
        d.default_busy_chunk    = v018.busy_chunk;     // 2048
        // Static wired MemoryArena sized for default prefill_chunk = 4096 (3.5 GiB).
        d.fixed_wired_workspace_bytes = 3584ULL * 1024ULL * 1024ULL;
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        (void)cfg;
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::kv_geometry_spec: null out pointer");
        }
        if (info.family != ModelFamily::Inkling2) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "inkling2::kv_geometry_spec: bundle is not an Inkling2 bundle");
        }
        *out = inkling_kv_geometry_spec(); // {8, 8, 128, 4, 64, 0, 0}
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info,
                         std::unique_ptr<Engine>* out) const override {
        if (!out) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2::create_engine: null out pointer");
        }
        if (info.family != ModelFamily::Inkling2) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "inkling2::create_engine: bundle is not an Inkling2 bundle");
        }

        // DFlash2 drafter directory discovery (v0.18.0 dynamo-serve) when DFlash2 is requested without a dir.
        if (dflash_mode_requested() && !env_set("DYNAMO_DFLASH_DIR")) {
            const std::string df_dir = discover_dflash2_dir(cfg.model_path);
            if (!df_dir.empty()) {
                ::setenv("DYNAMO_DFLASH_DIR", df_dir.c_str(), 1);
            }
        }

        InklingEngine::OwnedDeps deps{};
        Status st = MetalDevice::create(&deps.device);
        if (!st.ok()) return st;

        if (!cfg.metallib_path.empty()) {
            st = deps.device->load_metallib(cfg.metallib_path);
            if (!st.ok()) return st;
        } else {
            std::string lib_path;
            st = resolve_metallib_path(cfg, kMetallibName, &lib_path);
            if (st.ok()) {
                st = deps.device->load_metallib(lib_path);
                if (!st.ok()) return st;
            } else if (!cfg.metallib_dir.empty()) {
                return st; // explicit --metallib-dir without inkling2.metallib: fail fast
            }
            // else: v0.18.0 behaviour — the device lazily auto-loads DYNAMO_DEFAULT_METALLIB on first use.
        }

        st = MetalCommandStream::create(*deps.device, kMaxArgTableSlots, &deps.stream);
        if (!st.ok()) return st;

        // Static unified-memory scratch arena: 2 GiB (or 3 GiB when DYNAMO_MAX_CHUNK_ROWS > 2080) for packed prefill, else 1.5 GiB.
        const uint32_t env_chunk_rows = []() -> uint32_t {
            if (const char* s = std::getenv("DYNAMO_MAX_CHUNK_ROWS")) {
                return static_cast<uint32_t>(std::strtoul(s, nullptr, 10));
            }
            return 0u;
        }();
        const uint32_t eff_chunk = std::max(env_chunk_rows, cfg.prefill_chunk);
        const uint64_t arena_bytes = (eff_chunk > 2080u)
            ? (3584ULL * 1024ULL * 1024ULL)
            : ((eff_chunk >= 2048u) ? (2048ULL * 1024ULL * 1024ULL) : (1536ULL * 1024ULL * 1024ULL));
        st = MemoryArena::create(*deps.device, arena_bytes, &deps.arena);
        if (!st.ok()) return st;

        WeightLoadOptions wopts{};
        wopts.wire_weights_on_start = cfg.wire_weights_on_start;
        st = DynamoWeights::load(cfg.model_path, deps.device.get(), wopts, &deps.weights);
        if (!st.ok()) return st;

        const Hash256 build_fp = compute_build_fingerprint(deps.weights->config(), cfg);
        st = create_inkling_kv_cache(*deps.device, cfg, build_fp, &deps.codec, &deps.kv_mgr);
        if (!st.ok()) return st;

        auto reg = std::make_unique<CompositeKernelRegistry>();
        st = reg->init(*deps.device);
        if (!st.ok()) return st;
        deps.kernels = std::move(reg);

        auto eng = std::make_unique<InklingEngine>(cfg, std::move(deps));
        st = eng->init();
        if (!st.ok()) return st;

        *out = std::move(eng);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (info.tokenizer_kind != TokenizerKind::Unknown &&
            info.tokenizer_kind != TokenizerKind::InklingTiktokenO200k) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "inkling2::create_tokenizer: bundle tokenizer_kind is not InklingTiktokenO200k");
        }
        return load_inkling2_tokenizer(tokenizer_dir, out);
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        (void)info;
        return create_inkling2_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser>
    create_reasoning_parser(const Tokenizer& tok, bool starts_in_reasoning) const override {
        return create_inkling2_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

std::string discover_dflash2_dir(const std::string& model_path) {
    std::error_code ec;
    const fs::path model_parent = fs::path(model_path).parent_path();
    const fs::path sibling_prequant = model_parent / "dflash2-prequant";
    if (!model_parent.empty() &&
        fs::exists(sibling_prequant / "model.safetensors", ec) &&
        fs::exists(sibling_prequant / "config.json", ec)) {
        return sibling_prequant.string();
    }
    for (const char* pq : {"weights/dflash2-prequant", ".worktrees/weights/dflash2-prequant"}) {
        const fs::path p(pq);
        if (fs::exists(p / "model.safetensors", ec) && fs::exists(p / "config.json", ec)) {
            return p.string();
        }
    }
    const fs::path hub = hf_hub_dir();
    if (!hub.empty()) {
        const fs::path default_df = hub / "models--incoai--Inkling-2-Mini-DFlash2";
        if (fs::exists(default_df, ec)) {
            return default_df.string();
        }
    }
    return {};
}

const ModelBackend& backend() noexcept {
    static const Inkling2Backend kBackend;
    return kBackend;
}

} // namespace dynamo::inkling2

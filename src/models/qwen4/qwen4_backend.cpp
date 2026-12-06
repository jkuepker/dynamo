// src/models/qwen4/qwen4_backend.cpp — Qwen4 `ModelBackend` (M1 STUB, roadmap §4.2 / §8.1 / §8.2).
//
// M1 ships only the family identity, defaults and paged-KV geometry so `ModelRegistry`, `dynamo-serve`
// auto-detection and `/server_info` can name the family. Engine / tokenizer / template / parser creation
// return `ErrorCode::Unsupported` until M2 (engine, tokenizer) and M3 (MTP).

#include "dynamo/engine.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"

#include <memory>
#include <string>

namespace dynamo::qwen4 {

namespace {

class Qwen4Backend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::Qwen4; }
    std::string_view family_name() const noexcept override { return "qwen4"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::defaults: null out pointer");
        }
        if (info.family != ModelFamily::Qwen4) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::defaults: bundle is not a Qwen4 bundle");
        }
        ModelDefaults d;
        d.served_model_name        = "qwen4-35b-a3b";
        d.metallib_name            = "qwen4.metallib";
        d.tokenizer_dir_candidates = {".", "tokenizer", "Qwen/Qwen4-35B-A3B-FP8"};
        d.default_spec             = SpecMode::Off; // M2: off; M3: mtp
        d.supported_spec_mask      = (1u << static_cast<uint32_t>(SpecMode::Off)) |
                                     (1u << static_cast<uint32_t>(SpecMode::SuffixOnly)) |
                                     (1u << static_cast<uint32_t>(SpecMode::Mtp));
        d.default_kv_dtype         = KVDtype::BF16;
        // WHT dtypes require head_dim == 128 (Qwen4 head_dim is 256).
        d.supported_kv_mask        = (1u << static_cast<uint32_t>(KVDtype::BF16)) |
                                     (1u << static_cast<uint32_t>(KVDtype::Q8_B32));
        d.default_max_model_len    = 65536;
        d.max_model_len_cap        = 1048576;
        d.default_prefill_chunk    = 4096;
        d.default_busy_chunk       = 2048;
        // Roadmap §8.1 step 5: gdn_state[2] 2x60 MiB + 5.8 MiB tape + 8.9 MiB GDN conv + 0.4 MiB PLE conv + 20 KiB QSA tail.
        d.per_slot_wired_state_bytes = 135ULL * 1024ULL * 1024ULL;
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::kv_geometry_spec: null out pointer");
        }
        if (info.family != ModelFamily::Qwen4) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::kv_geometry_spec: bundle is not a Qwen4 bundle");
        }
        KVGeometrySpec s{};
        s.num_full_layers      = 10u + (cfg.spec.mode == SpecMode::Mtp ? 1u : 0u); // 10 full-attn layers (+1 MTP)
        s.num_kv_heads         = 2;
        s.head_dim             = 256;
        s.sink_anchor_tokens   = 0;
        s.hot_tail_tokens      = 0;
        s.index_key_dim        = 128; // QSA compressed key row (BF16), one per group
        s.index_compress_ratio = 4;
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig&, const BundleInfo&, std::unique_ptr<Engine>*) const override {
        return Status::Err(ErrorCode::Unsupported, "qwen4: engine not implemented in M1 (lands in M2)");
    }

    Status create_tokenizer(const std::string&, const BundleInfo&, std::unique_ptr<Tokenizer>*) const override {
        return Status::Err(ErrorCode::Unsupported, "qwen4: tokenizer backend not wired in M1 (lands in M2)");
    }

    Status create_chat_template(const Tokenizer&, const BundleInfo&,
                                std::unique_ptr<ChatTemplateRenderer>*) const override {
        return Status::Err(ErrorCode::Unsupported, "qwen4: chat template not wired in M1 (lands in M2)");
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer&, bool) const override {
        return nullptr; // Unsupported in M1
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const Qwen4Backend kBackend;
    return kBackend;
}

} // namespace dynamo::qwen4

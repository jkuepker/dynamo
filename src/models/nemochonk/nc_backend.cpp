// src/models/nemochonk/nc_backend.cpp — NemoChonk-Nano-95B `ModelBackend` (roadmap §4.2 / §8.1).
//
// Tokenizer / chat template / streaming `[THINK]` + `[TOOL_CALLS]` parser come directly from `armature`
// (`armature/tokenizer.hpp`).

#include "nc_config.hpp"
#include "nc_constants.hpp"

#include "tokenizer/tokenizer_internal.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"

#include <memory>
#include <string>
#include <utility>

namespace dynamo::nemochonk {

// Declared here; implemented in `nc_graph.cpp` once runtime bring-up lands (or linked directly).
Status create_nemochonk_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out);

namespace {

constexpr uint32_t spec_bit(SpecMode m) noexcept {
    return 1u << static_cast<uint32_t>(m);
}

class NemoChonkBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::NemoChonk; }
    std::string_view family_name() const noexcept override { return "nemochonk"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::defaults: null out pointer");
        if (info.family != ModelFamily::NemoChonk) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk::defaults: bundle is not a NemoChonk bundle");
        }
        ModelDefaults d;
        d.served_model_name = "nemochonk-nano-95b-a7b";
        d.metallib_name     = kNcMetallibName;
        d.tokenizer_dir_candidates = {
            ".",
            "tokenizer",
            "NemoChonk-Nano-95B-A7B-Preview",
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        };
        const bool has_mtp    = (info.flags & kNcFlagHasMtp) != 0;
        d.default_spec        = has_mtp ? SpecMode::Mtp : SpecMode::Off;
        d.supported_spec_mask = spec_bit(SpecMode::Off) | spec_bit(SpecMode::SuffixOnly) |
                                spec_bit(SpecMode::Mtp) | spec_bit(SpecMode::SuffixMtp);
        d.default_kv_dtype    = KVDtype::BF16;
        d.supported_kv_mask   = 1u << static_cast<uint32_t>(KVDtype::BF16);
        d.default_max_model_len = 65536;
        d.max_model_len_cap     = 1048576;
        // `DYNAMO_NO_NC_W10_CHUNK4K=1` restores 2048. An explicit --prefill-chunk overrides either value.
        const NcW7Flags w7 = NcW7Flags::from_env();
        d.default_prefill_chunk = w7.w10_chunk4k ? kNcPrefillChunkDefault : kNcPrefillChunkLegacy;
        d.default_busy_chunk    = 2048;
        NcConfig c = nc_canonical_config(has_mtp);
        if (!info.json_meta.empty()) {
            NcConfig parsed;
            if (parse_nc_config(info.json_meta, &parsed).ok()) c = std::move(parsed);
        }
        const uint32_t max_tokens = d.default_prefill_chunk + (w7.r2_tail128 ? kNcPrefillTailRows : 0u);
        d.fixed_wired_workspace_bytes = nc_estimate_workspace_bytes(c, max_tokens);
        d.per_slot_wired_state_bytes  = nc_estimate_per_slot_state_bytes(c, kMaxTrainFreeDepth,
                                                                         d.default_max_model_len, 256u);
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        (void)cfg;
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk::kv_geometry_spec: null out pointer");
        }
        if (info.family != ModelFamily::NemoChonk) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk::kv_geometry_spec: bundle is not a NemoChonk bundle");
        }
        KVGeometrySpec s{};
        const bool has_mtp     = (info.flags & kNcFlagHasMtp) != 0;
        s.num_full_layers      = kCanonDsaBlocks + (has_mtp ? 1u : 0u);
        s.num_kv_heads         = kCanonDsaKvHeads;
        s.head_dim             = kCanonDsaHeadDim;
        s.index_key_dim        = kCanonIndexHeadDim;
        s.index_compress_ratio = 1u;  // 1 indexer key per token
        NcConfig c;
        if (!info.json_meta.empty() && parse_nc_config(info.json_meta, &c).ok()) {
            s.num_full_layers = c.total_dsa_kv_layers() > 0 ? c.total_dsa_kv_layers() : 1u;
            s.num_kv_heads    = c.dsa_kv_heads;
            s.head_dim        = c.dsa_head_dim;
            s.index_key_dim   = c.index_head_dim;
        }
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk::create_engine: null out pointer");
        out->reset();
        if (info.family != ModelFamily::NemoChonk || info.format_version != kDynamoFormatVersionV2 ||
            info.container != BundleContainer::Dynamo) {
            return Status::Err(ErrorCode::Unsupported, "nemochonk: engine requires a NemoChonk .dynamo v2 bundle");
        }
        return create_nemochonk_engine(cfg, info, out);
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk::create_tokenizer: null out pointer");
        }
        out->reset();
        if (info.tokenizer_kind != TokenizerKind::Unknown && info.tokenizer_kind != TokenizerKind::NemoChonkTekken) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "nemochonk::create_tokenizer: bundle tokenizer_kind is not NemoChonkTekken");
        }
        return load_nemochonk_tokenizer(tokenizer_dir, out);
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        (void)info;
        return create_nemochonk_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_nemochonk_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const NemoChonkBackend kBackend;
    return kBackend;
}

} // namespace dynamo::nemochonk

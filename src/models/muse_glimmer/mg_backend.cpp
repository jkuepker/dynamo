// src/models/muse_glimmer/mg_backend.cpp — Muse-Glimmer-1.5 `ModelBackend` (roadmap §4.2 / §8.1).
//
// Engine: MuseGlimmerEngine (single-GPU Metal 4, muse_glimmer.metallib), spec modes off | suffix | dflash2 |
// suffix+dflash2 (default suffix+dflash2 with the companion `<target>-assistant.dynamo`), BF16 KV only (13 paged
// full-attention planes x Hkv 2 x Dh 128; the 39 SWA layers live in per-slot rings). Tokenizer / chat template /
// parser: src/tokenizer muse_glimmer_* (o200k + ByteLevel tokenizer.json, glimmer_1_5 template).

#include "mg_config.hpp"
#include "mg_constants.hpp"
#include "mg_graph.hpp"
#include "kernels/mg_kernels.hpp"

#include "tokenizer/tokenizer_internal.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"

#include <memory>
#include <string>
#include <utility>

namespace dynamo::muse_glimmer {

namespace {

constexpr uint32_t spec_bit(SpecMode m) noexcept {
    return 1u << static_cast<uint32_t>(m);
}

class MuseGlimmerBackend final : public ModelBackend {
public:
    ModelFamily      family() const noexcept override { return ModelFamily::MuseGlimmer; }
    std::string_view family_name() const noexcept override { return "muse_glimmer"; }

    Status defaults(const BundleInfo& info, ModelDefaults* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::defaults: null out pointer");
        if (info.family != ModelFamily::MuseGlimmer) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::defaults: bundle is not a Muse-Glimmer bundle");
        }
        ModelDefaults d;
        d.served_model_name        = "muse-glimmer-1.5-30b";
        d.metallib_name            = kMgMetallibName;
        d.tokenizer_dir_candidates = {".", "tokenizer", "Muse-Glimmer-1.5-30B-NVFP4", "meta-models/Muse-Glimmer-1.5-30B-NVFP4"};
        d.default_spec             = SpecMode::SuffixDFlash2;  // engine downgrades to suffix without the assistant
        d.supported_spec_mask      = spec_bit(SpecMode::Off) | spec_bit(SpecMode::SuffixOnly) |
                                     spec_bit(SpecMode::DFlash2) | spec_bit(SpecMode::SuffixDFlash2);
        d.default_kv_dtype         = KVDtype::BF16;
        d.supported_kv_mask        = 1u << static_cast<uint32_t>(KVDtype::BF16);
        d.default_max_model_len    = 65536;
        d.max_model_len_cap        = 1048576;
        const bool grid2k          = !mg_rollback_set(kEnvNoGrid2k);
        d.default_prefill_chunk    = grid2k ? kMaxPassGrid : kMaxKvPageTokens;  // prompt pass grid (multiple of the kv page)
        d.default_busy_chunk       = 1024;
        // Fixed wired activation / scratch workspace: ~320 MiB at a 1024-row pass; 1024 more rows add ~202 MiB of
        // target scratch and ~160 MiB of drafter taps / ingest scratch.
        d.fixed_wired_workspace_bytes = (grid2k ? 704ULL : 320ULL) * 1024ULL * 1024ULL;
        d.per_slot_wired_state_bytes  = 0;  // SWA / drafter rings are unwired (demand-paged)
        *out = std::move(d);
        return Status::Ok();
    }

    Status kv_geometry_spec(const BundleInfo& info, const EngineConfig& cfg, KVGeometrySpec* out) const override {
        (void)cfg;
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::kv_geometry_spec: null out pointer");
        if (info.family != ModelFamily::MuseGlimmer) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::kv_geometry_spec: bundle is not a Muse-Glimmer bundle");
        }
        KVGeometrySpec s{};
        s.num_full_layers = kCanonLayers / 4u;  // 13 full NoPE layers (l % 4 == 3)
        s.num_kv_heads    = kCanonHkv;
        s.head_dim        = kHeadDim;
        MgConfig c;
        if (!info.json_meta.empty() && parse_mg_config(info.json_meta, &c).ok()) {
            s.num_full_layers = c.num_full > 0 ? c.num_full : 1u;
            s.num_kv_heads    = c.hkv;
            s.head_dim        = c.head_dim;
        }
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_engine: null out pointer");
        out->reset();
        if (info.family != ModelFamily::MuseGlimmer || info.format_version != kDynamoFormatVersionV2 ||
            info.container != BundleContainer::Dynamo) {
            return Status::Err(ErrorCode::Unsupported, "muse_glimmer: engine requires a Muse-Glimmer .dynamo v2 bundle");
        }
        std::unique_ptr<MuseGlimmerEngine> e;
        Status st = MuseGlimmerEngine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_tokenizer: null out pointer");
        out->reset();
        if (info.tokenizer_kind != TokenizerKind::Unknown && info.tokenizer_kind != TokenizerKind::MuseGlimmerHfJson) {
            return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer::create_tokenizer: bundle tokenizer_kind is not Muse-Glimmer");
        }
        // The canonical 202,048-id vocabulary is enforced unless the bundle declares another size (tiny fixtures).
        bool canonical = true;
        MgConfig c;
        if (!info.json_meta.empty() && parse_mg_config(info.json_meta, &c).ok()) canonical = c.vocab == kCanonVocab;
        return load_muse_glimmer_tokenizer(tokenizer_dir, out, canonical);
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        (void)info;
        return create_muse_glimmer_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_muse_glimmer_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const MuseGlimmerBackend kBackend;
    return kBackend;
}

} // namespace dynamo::muse_glimmer

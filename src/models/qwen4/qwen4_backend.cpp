// src/models/qwen4/qwen4_backend.cpp — Qwen4 `ModelBackend` (roadmap §4.2 / §8.1 / §8.2).
//
// Engine (Qwen4Engine: batched decode, NAX prefill, MTP speculative decoding when `--spec mtp`), tokenizer (canonical
// Qwen4Tiktoken with Qwen4HfTokenizerJson fallback), ChatML template and the <think>/<tool_call> streaming parser.

#include "qwen4_config.hpp"
#include "qwen4_graph.hpp"

#include "format/json_meta.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

namespace dynamo::qwen4 {

namespace {

// The canonical tokenizer hard-asserts the 248,320-id vocabulary; synthetic (tiny) bundles declare their own size.
bool canonical_vocab(const BundleInfo& info) {
    if (info.json_meta.empty()) return true;
    format::JsonMeta m;
    if (!format::JsonMeta::parse(info.json_meta, &m).ok()) return true;
    uint64_t v = 0;
    if (!m.has("/tokenizer/vocab_size") || !m.get_u64("/tokenizer/vocab_size", &v).ok()) return true;
    return v == 248320u;
}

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
        // MTP speculative decoding by default (the engine downgrades to Off when the bundle has no MTP module or
        // DYNAMO_NO_M3_MTP is set); `--spec off` disables it.
        d.default_spec             = SpecMode::Mtp;
        // P6 Phase B: standalone DFlash2 (--draft-model) and the Tier-0 suffix cascade on top of either target format.
        d.supported_spec_mask      = (1u << static_cast<uint32_t>(SpecMode::Off)) |
                                     (1u << static_cast<uint32_t>(SpecMode::SuffixOnly)) |
                                     (1u << static_cast<uint32_t>(SpecMode::Cascade)) |
                                     (1u << static_cast<uint32_t>(SpecMode::Mtp)) |
                                     (1u << static_cast<uint32_t>(SpecMode::DFlash2)) |
                                     (1u << static_cast<uint32_t>(SpecMode::SuffixDFlash2)) |
                                     (1u << static_cast<uint32_t>(SpecMode::SuffixMtp)) |
                                     (1u << static_cast<uint32_t>(SpecMode::NaxDraft16)) |
                                     // P6T: self-speculative SoloSpec LoRA drafting (--spec solospec --draft-model <adapter>)
                                     (1u << static_cast<uint32_t>(SpecMode::SoloSpec));
        d.default_kv_dtype         = KVDtype::BF16;
        // Qwen4Engine::create supports BF16 only (WHT dtypes also require head_dim == 128; Qwen4 head_dim is 256).
        d.supported_kv_mask        = (1u << static_cast<uint32_t>(KVDtype::BF16));
        d.default_max_model_len    = 65536;
        d.max_model_len_cap        = 1048576;
        d.default_prefill_chunk    = 4096;
        d.default_busy_chunk       = 2048;
        // Fixed wired activation / scratch workspace allocated by init_scratch() (~640 MiB at 4096-row prefill).
        d.fixed_wired_workspace_bytes = 640ULL * 1024ULL * 1024ULL;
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
        // +1 paged plane for the MTP layer only when MTP is explicitly requested AND usable (bundle without JSON
        // metadata: assume the canonical bundle, which carries the MTP module). Mirrors Qwen4Engine::create.
        const char* no_mtp_env = std::getenv("DYNAMO_NO_M3_MTP");
        const bool  no_mtp = no_mtp_env != nullptr && no_mtp_env[0] != '\0' && std::string_view(no_mtp_env) != "0";
        const bool want_mtp = cfg.spec.mode == SpecMode::Mtp || cfg.spec.mode == SpecMode::SuffixMtp;
        uint32_t mtp = (want_mtp && !no_mtp) ? 1u : 0u;
        // FITQ containers ship no MTP module: the plane exists only with a --mtp-sidecar (validated at load).
        const bool fitq = info.container == BundleContainer::Fitq;
        if (fitq && cfg.mtp_sidecar_path.empty()) mtp = 0;
        KVGeometrySpec s{};
        s.num_full_layers      = 10u + mtp; // 35B: 10 full-attn layers (+1 MTP)
        s.num_kv_heads         = 2;
        s.head_dim             = 256;
        s.sink_anchor_tokens   = 0;
        s.hot_tail_tokens      = 0;
        s.index_key_dim        = 128; // QSA compressed key row (BF16), one per group
        s.index_compress_ratio = 4;
        // Config-driven geometry when the bundle carries v2 JSON metadata (e.g. tiny fixtures).
        Qwen4Config c;
        if (!info.json_meta.empty() && parse_qwen4_config(info, &c).ok()) {
            if (!fitq && !(c.mtp_included && c.mtp_layers == 1)) mtp = 0;
            s.num_full_layers = c.num_full() + mtp;
            s.num_kv_heads    = c.num_kv_heads;
            s.head_dim        = c.head_dim;
        }
        *out = s;
        return Status::Ok();
    }

    Status create_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_engine: null out pointer");
        }
        out->reset();
        const bool fitq = info.container == BundleContainer::Fitq;
        if (info.family != ModelFamily::Qwen4 ||
            (fitq ? info.format_version != 1u : info.format_version != kDynamoFormatVersionV2)) {
            return Status::Err(ErrorCode::Unsupported, "qwen4: engine requires a Qwen4 .dynamo v2 bundle or FITQ v1 container");
        }
        std::unique_ptr<Qwen4Engine> e;
        Status st = Qwen4Engine::create(cfg, info, &e);
        if (!st.ok()) return st;
        *out = std::move(e);
        return Status::Ok();
    }

    Status create_tokenizer(const std::string& tokenizer_dir, const BundleInfo& info,
                            std::unique_ptr<Tokenizer>* out) const override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_tokenizer: null out pointer");
        }
        out->reset();
        const bool canonical = canonical_vocab(info);
        const TokenizerKind kind = info.tokenizer_kind;
        if (kind != TokenizerKind::Unknown && kind != TokenizerKind::Qwen4Tiktoken &&
            kind != TokenizerKind::Qwen4HfTokenizerJson) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4::create_tokenizer: bundle tokenizer_kind is not Qwen4");
        }
        // Canonical tiktoken.model first (unless the bundle explicitly asks for tokenizer.json), then the
        // HF tokenizer.json compatibility loader.
        Status st = Status::Err(ErrorCode::IoError, "qwen4::create_tokenizer: not attempted");
        if (kind != TokenizerKind::Qwen4HfTokenizerJson) {
            st = load_qwen4_tokenizer(TokenizerKind::Qwen4Tiktoken, tokenizer_dir, out, canonical);
            if (st.ok()) return st;
        }
        Status hf = load_qwen4_tokenizer(TokenizerKind::Qwen4HfTokenizerJson, tokenizer_dir, out, canonical);
        if (hf.ok()) return hf;
        if (kind == TokenizerKind::Qwen4HfTokenizerJson) {
            Status tk = load_qwen4_tokenizer(TokenizerKind::Qwen4Tiktoken, tokenizer_dir, out, canonical);
            if (tk.ok()) return tk;
        }
        return Status::Err(hf.code, "qwen4::create_tokenizer: " + st.message + "; fallback: " + hf.message);
    }

    Status create_chat_template(const Tokenizer& tok, const BundleInfo& info,
                                std::unique_ptr<ChatTemplateRenderer>* out) const override {
        (void)info;
        return create_qwen4_chat_template(tok, out);
    }

    std::unique_ptr<ReasoningStreamParser> create_reasoning_parser(const Tokenizer& tok,
                                                                   bool starts_in_reasoning) const override {
        return create_qwen4_reasoning_parser(tok, starts_in_reasoning);
    }
};

} // namespace

const ModelBackend& backend() noexcept {
    static const Qwen4Backend kBackend;
    return kBackend;
}

} // namespace dynamo::qwen4

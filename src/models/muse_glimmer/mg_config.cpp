// src/models/muse_glimmer/mg_config.cpp — json_meta -> MgConfig / MgDraftConfig (startup-only).

#include "mg_config.hpp"

#include "format/json_meta.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace dynamo::muse_glimmer {
namespace {

Status fmt(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "muse_glimmer config: " + msg);
}

Status unsup(const std::string& msg) {
    return Status::Err(ErrorCode::Unsupported, "muse_glimmer config: " + msg);
}

#define MGC_TRY(expr)               \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

Status get_u32(const format::JsonMeta& m, const std::string& p, uint32_t* out) {
    uint64_t v = 0;
    MGC_TRY(m.get_u64(p, &v));
    if (v > 0xFFFFFFFFull) return fmt(p + " out of range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status get_i32(const format::JsonMeta& m, const std::string& p, int32_t* out) {
    int64_t v = 0;
    MGC_TRY(m.get_i64(p, &v));
    if (v < -2147483647ll || v > 2147483647ll) return fmt(p + " out of range");
    *out = static_cast<int32_t>(v);
    return Status::Ok();
}

Status get_f32(const format::JsonMeta& m, const std::string& p, float* out) {
    double v = 0.0;
    MGC_TRY(m.get_double(p, &v));
    if (!std::isfinite(v)) return fmt(p + " is not finite");
    *out = static_cast<float>(v);
    return Status::Ok();
}

// Optional i32 (missing => keep default).
Status opt_i32(const format::JsonMeta& m, const std::string& p, int32_t* out) {
    if (!m.has(p)) return Status::Ok();
    return get_i32(m, p, out);
}

Status parse_doc(std::string_view json, format::JsonMeta* m, const char* want_kind) {
    if (json.empty()) return fmt("bundle has no json_meta");
    MGC_TRY(format::JsonMeta::parse(json, m));
    std::string s;
    MGC_TRY(m->get_string("/schema", &s));
    if (s != format::kBundleJsonSchemaV2) return fmt("schema '" + s + "' is not dynamo.bundle/v2");
    MGC_TRY(m->get_string("/family", &s));
    if (format::model_family_from_name(s) != ModelFamily::MuseGlimmer) return fmt("family '" + s + "' is not muse_glimmer");
    MGC_TRY(m->get_string("/bundle_kind", &s));
    if (s != want_kind) return fmt(std::string("bundle_kind '") + s + "' (expected '" + want_kind + "')");
    return Status::Ok();
}

void push_unique(std::vector<int32_t>* v, int32_t id) {
    if (id < 0) return;
    if (std::find(v->begin(), v->end(), id) == v->end()) v->push_back(id);
}

} // namespace

Status mg_bundle_kind(std::string_view json_meta, std::string* out) {
    format::JsonMeta m;
    MGC_TRY(format::JsonMeta::parse(json_meta, &m));
    return m.get_string("/bundle_kind", out);
}

Status parse_mg_config(std::string_view json_meta, MgConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_mg_config: null out");
    format::JsonMeta m;
    MGC_TRY(parse_doc(json_meta, &m, "target"));
    MgConfig c;
    const std::string d = "/dims/";
    MGC_TRY(get_u32(m, d + "vocab_size", &c.vocab));
    MGC_TRY(get_u32(m, d + "hidden_size", &c.hidden));
    MGC_TRY(get_u32(m, d + "intermediate_size", &c.inter));
    MGC_TRY(get_u32(m, d + "num_hidden_layers", &c.layers));
    MGC_TRY(get_u32(m, d + "num_attention_heads", &c.hq));
    MGC_TRY(get_u32(m, d + "num_key_value_heads", &c.hkv));
    MGC_TRY(get_u32(m, d + "head_dim", &c.head_dim));
    MGC_TRY(get_u32(m, d + "sliding_window", &c.window));
    MGC_TRY(get_u32(m, d + "max_position_embeddings", &c.max_positions));
    MGC_TRY(get_f32(m, d + "rms_norm_eps", &c.rms_eps));
    MGC_TRY(get_f32(m, d + "post_norm_eps", &c.post_eps));
    MGC_TRY(get_f32(m, d + "qk_scale_factor", &c.qk_scale));
    MGC_TRY(get_f32(m, d + "output_multiplier", &c.out_mult));
    MGC_TRY(get_f32(m, d + "final_logit_softcapping", &c.softcap));
    MGC_TRY(get_f32(m, d + "rope_theta", &c.rope_theta));

    if (c.layers == 0 || c.layers > kMaxLayers) return unsup("num_hidden_layers must be 1.." + std::to_string(kMaxLayers));
    if (c.head_dim != kHeadDim) return unsup("head_dim must be 128");
    if (c.hidden == 0 || c.hidden % 128u != 0) return unsup("hidden_size must be a positive multiple of 128");
    if (c.inter == 0 || c.inter % 64u != 0) return unsup("intermediate_size must be a positive multiple of 64");
    if (c.hq == 0 || c.hkv == 0 || c.hq % c.hkv != 0) return unsup("num_attention_heads % num_key_value_heads != 0");
    if (c.vocab == 0 || c.window == 0) return fmt("vocab_size / sliding_window must be > 0");
    if (!(c.rms_eps > 0.0f) || !(c.post_eps > 0.0f) || !(c.out_mult > 0.0f) || c.softcap < 0.0f || !(c.rope_theta > 0.0f)) {
        return fmt("non-positive eps / output_multiplier / rope_theta or negative softcap");
    }

    c.full_index.fill(-1);
    c.swa_index.fill(-1);
    for (uint32_t l = 0; l < c.layers; ++l) {
        std::string lt;
        MGC_TRY(m.get_string(d + "layer_types/" + std::to_string(l), &lt));
        if (lt == "full_attention") {
            c.full[l] = 1;
            c.full_index[l] = static_cast<int16_t>(c.num_full++);
        } else if (lt == "sliding_attention") {
            c.full[l] = 0;
            c.swa_index[l] = static_cast<int16_t>(c.num_swa++);
        } else {
            return fmt("unknown layer_types[" + std::to_string(l) + "] '" + lt + "'");
        }
        // Full layers are NoPE: layer_rope_theta (when present) must say 0 there and the global theta elsewhere.
        const std::string tp = d + "layer_rope_theta/" + std::to_string(l);
        if (m.has(tp)) {
            float th = 0.0f;
            MGC_TRY(get_f32(m, tp, &th));
            if ((c.full[l] != 0) != (th == 0.0f)) return fmt("layer_rope_theta[" + std::to_string(l) + "] inconsistent with layer_types");
        }
    }
    if (m.has(d + "layer_types/" + std::to_string(c.layers))) return fmt("layer_types longer than num_hidden_layers");

    const std::string t = "/tokenizer/";
    MGC_TRY(get_i32(m, t + "eos_id", &c.eos));
    MGC_TRY(opt_i32(m, t + "bos_id", &c.bos));
    MGC_TRY(opt_i32(m, t + "eom_id", &c.eom));
    MGC_TRY(opt_i32(m, t + "eot_id", &c.eot));
    MGC_TRY(opt_i32(m, t + "pad_id", &c.pad));
    MGC_TRY(opt_i32(m, t + "start_id", &c.start));
    MGC_TRY(opt_i32(m, t + "message_id", &c.message));
    MGC_TRY(opt_i32(m, t + "dflash_mask_id", &c.dflash_mask));
    push_unique(&c.stop_ids, c.eos);
    for (uint32_t i = 0; i < 64; ++i) {
        const std::string p = t + "stop_ids/" + std::to_string(i);
        if (!m.has(p)) break;
        int32_t v = -1;
        MGC_TRY(get_i32(m, p, &v));
        push_unique(&c.stop_ids, v);
    }
    push_unique(&c.stop_ids, c.eot);
    for (int32_t id : c.stop_ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= c.vocab) return fmt("stop id " + std::to_string(id) + " outside the vocabulary");
    }
    *out = std::move(c);
    return Status::Ok();
}

Status parse_mg_draft_config(std::string_view json_meta, MgDraftConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_mg_draft_config: null out");
    format::JsonMeta m;
    MGC_TRY(parse_doc(json_meta, &m, "dflash2_assistant"));
    MgDraftConfig c;
    const std::string d = "/dims/";
    MGC_TRY(get_u32(m, d + "vocab_size", &c.vocab));
    MGC_TRY(get_u32(m, d + "hidden_size", &c.hidden));
    MGC_TRY(get_u32(m, d + "intermediate_size", &c.inter));
    MGC_TRY(get_u32(m, d + "num_hidden_layers", &c.layers));
    MGC_TRY(get_u32(m, d + "num_attention_heads", &c.hq));
    MGC_TRY(get_u32(m, d + "num_key_value_heads", &c.hkv));
    MGC_TRY(get_u32(m, d + "head_dim", &c.head_dim));
    MGC_TRY(get_u32(m, d + "sliding_window", &c.window));
    MGC_TRY(get_f32(m, d + "rms_norm_eps", &c.eps));
    MGC_TRY(get_f32(m, d + "rope_theta", &c.rope_theta));
    if (m.has(d + "is_causal")) MGC_TRY(m.get_bool(d + "is_causal", &c.is_causal));

    const std::string f = "/dflash_config/";
    MGC_TRY(get_u32(m, f + "block_size", &c.block_size));
    MGC_TRY(get_i32(m, f + "mask_token_id", &c.mask_id));
    MGC_TRY(get_u32(m, f + "conv_kernel_size", &c.conv_k));
    MGC_TRY(get_u32(m, f + "conv_group_size", &c.conv_group));
    MGC_TRY(get_u32(m, f + "selector_rank", &c.sel_rank));
    MGC_TRY(get_u32(m, f + "selector_top_k", &c.sel_topk));
    for (uint32_t i = 0;; ++i) {
        const std::string p = f + "target_layer_ids/" + std::to_string(i);
        if (!m.has(p)) break;
        if (i >= kMaxTaps) return unsup("more than " + std::to_string(kMaxTaps) + " target_layer_ids");
        MGC_TRY(get_u32(m, p, &c.taps[i]));
        c.num_taps = i + 1;
    }

    if (c.layers == 0 || c.layers > kMaxDraftLayers) return unsup("drafter num_hidden_layers must be 1.." + std::to_string(kMaxDraftLayers));
    if (c.head_dim != kHeadDim) return unsup("drafter head_dim must be 128");
    if (c.hidden == 0 || c.hidden % 128u != 0 || c.inter == 0 || c.inter % 64u != 0) return unsup("drafter hidden / intermediate size");
    if (c.hq == 0 || c.hkv == 0 || c.hq % c.hkv != 0) return unsup("drafter heads");
    if (c.is_causal) return unsup("causal DFlash-2 drafters are not supported (is_causal must be false)");
    if (c.block_size < 2 || c.block_size > kMaxBlock) return unsup("block_size must be 2..16");
    if (c.conv_k != 1 && c.conv_k != 2) return unsup("conv_kernel_size must be 1 or 2");
    if (c.conv_group != 16) return unsup("conv_group_size must be 16");
    if (c.sel_topk != kTopK) return unsup("selector_top_k must be 16");
    if (c.sel_rank == 0 || c.sel_rank > kMaxSelRank || c.sel_rank % 8u != 0) return unsup("selector_rank must be 8..256 (multiple of 8)");
    if (c.num_taps == 0) return fmt("empty dflash_config.target_layer_ids");
    if (c.window == 0 || c.vocab == 0) return fmt("drafter sliding_window / vocab_size must be > 0");
    if (c.mask_id < 0 || static_cast<uint32_t>(c.mask_id) >= c.vocab) return fmt("mask_token_id outside the vocabulary");
    if ((uint64_t(c.num_taps) * c.hidden) % 64u != 0) return unsup("fc input width must be a multiple of 64");
    *out = c;
    return Status::Ok();
}

Status validate_mg_draft_pair(const MgConfig& t, const MgDraftConfig& d) {
    if (d.hidden != t.hidden) return unsup("drafter hidden_size != target hidden_size");
    if (d.vocab != t.vocab) return unsup("drafter vocab_size != target vocab_size");
    for (uint32_t i = 0; i < d.num_taps; ++i) {
        if (d.taps[i] >= t.layers) return unsup("drafter target_layer_ids[" + std::to_string(i) + "] >= target layers");
        for (uint32_t j = 0; j < i; ++j) {
            if (d.taps[j] >= d.taps[i]) return unsup("drafter target_layer_ids must be strictly increasing");
        }
    }
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

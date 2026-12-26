// src/models/nemochonk/nc_config.cpp — NemoChonk pattern & `.dynamo` v2 json_meta parser.

#include "nc_config.hpp"

#include "format/json_meta.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace dynamo::nemochonk {
namespace {

Status fmt(const std::string& m) { return Status::Err(ErrorCode::FormatError, "nemochonk config: " + m); }
Status unsup(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "nemochonk config: " + m); }

#define NCC_TRY(expr)               \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

Status get_u32(const format::JsonMeta& m, const std::string& p, uint32_t* out) {
    uint64_t v = 0;
    NCC_TRY(m.get_u64(p, &v));
    if (v > 0xFFFFFFFFull) return fmt(p + " out of uint32 range");
    *out = static_cast<uint32_t>(v);
    return Status::Ok();
}

Status get_i32(const format::JsonMeta& m, const std::string& p, int32_t* out) {
    int64_t v = 0;
    NCC_TRY(m.get_i64(p, &v));
    if (v < -2147483647ll || v > 2147483647ll) return fmt(p + " out of int32 range");
    *out = static_cast<int32_t>(v);
    return Status::Ok();
}

Status get_f32(const format::JsonMeta& m, const std::string& p, float* out) {
    double v = 0.0;
    NCC_TRY(m.get_double(p, &v));
    if (!std::isfinite(v)) return fmt(p + " is not finite");
    *out = static_cast<float>(v);
    return Status::Ok();
}

void push_unique(std::vector<int32_t>* v, int32_t id) {
    if (id < 0) return;
    if (std::find(v->begin(), v->end(), id) == v->end()) v->push_back(id);
}

} // namespace

Status parse_nc_pattern(std::string_view pattern,
                        std::vector<NcBlockSpec>* out_blocks,
                        uint32_t* out_gdp,
                        uint32_t* out_dsa,
                        uint32_t* out_dense,
                        uint32_t* out_moe) {
    if (out_blocks == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "parse_nc_pattern: null out_blocks");
    }
    if (pattern.empty()) return fmt("hybrid_layer_pattern is empty");
    out_blocks->clear();
    uint32_t n_gdp = 0, n_dsa = 0, n_dense = 0, n_moe = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(pattern.size()); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            NcBlockSpec b{};
            b.block_idx      = static_cast<uint32_t>(out_blocks->size());
            b.mixer_sublayer = i;
            b.mixer          = (ch == 'M') ? NcMixerKind::Gdp : NcMixerKind::Dsa;
            b.mixer_ordinal  = (ch == 'M') ? n_gdp++ : n_dsa++;
            out_blocks->push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (out_blocks->empty()) {
                return fmt("hybrid_layer_pattern: FFN char at index " + std::to_string(i) + " before any mixer");
            }
            NcBlockSpec& b = out_blocks->back();
            if (b.has_ffn()) {
                return fmt("hybrid_layer_pattern: double FFN attached to mixer block " + std::to_string(b.block_idx));
            }
            b.ffn_sublayer = static_cast<int32_t>(i);
            b.ffn          = (ch == '-') ? NcFfnKind::Dense : NcFfnKind::Moe;
            b.ffn_ordinal  = (ch == '-') ? n_dense++ : n_moe++;
        } else {
            return fmt(std::string("hybrid_layer_pattern: unexpected char '") + ch + "' at " + std::to_string(i));
        }
    }
    if (out_blocks->empty()) return fmt("hybrid_layer_pattern has no mixer blocks");
    if (out_blocks->size() > kMaxBlocks) return unsup("hybrid_layer_pattern exceeds kMaxBlocks");
    if (out_gdp)   *out_gdp   = n_gdp;
    if (out_dsa)   *out_dsa   = n_dsa;
    if (out_dense) *out_dense = n_dense;
    if (out_moe)   *out_moe   = n_moe;
    return Status::Ok();
}

Status NcConfig::validate() const {
    if (dim == 0 || (dim % 32u) != 0) return unsup("dim must be a positive multiple of 32");
    if (vocab_size == 0) return fmt("vocab_size must be > 0");
    if (blocks.empty() || n_layers != hybrid_layer_pattern.size()) {
        return fmt("n_layers does not match hybrid_layer_pattern length");
    }
    if (num_residuals == 0 || num_residuals > kMaxResiduals) return unsup("num_residuals must be in [1, 8]");
    if (!(max_forget >= 0.0f && max_forget <= 1.0f)) return fmt("max_forget must be in [0, 1]");
    if (!(rms_norm_eps > 0.0f) || !(l2_eps > 0.0f) || !(indexer_norm_eps > 0.0f)) {
        return fmt("norm eps must be > 0");
    }
    if (num_gdp > 0) {
        if (gdp_qk_heads == 0 || gdp_qk_heads != gdp_v_heads) return unsup("GDP requires n_qk_heads == n_v_heads > 0");
        if (gdp_qk_head_dim != kGdpDk || gdp_v_head_dim != kGdpDv) return unsup("GDP requires dk=128, dv=64");
        if (gdp_conv_kernel != kGdpConvKernel) return unsup("GDP requires conv_kernel_size=4");
        if (gdp_householder == 0 || gdp_householder > kGdpMaxHouseholder) {
            return unsup("GDP requires num_householder in [1, 3]");
        }
    }
    if (num_dsa > 0 || has_mtp) {
        if (dsa_heads == 0 || dsa_kv_heads != 1u) return unsup("DSA requires n_heads > 0 and n_kv_heads == 1 (MQA)");
        if (dsa_head_dim != 128u && dsa_head_dim != 256u) return unsup("DSA requires head_dim in {128, 256}");
        if (index_heads == 0 || index_heads > kIdxMaxHeads) return unsup("DSA indexer heads must be in [1, 8]");
        if (index_head_dim == 0 || (index_head_dim % 8u) != 0 || index_head_dim > kIdxMaxHeadDim) {
            return unsup("DSA indexer head_dim must be multiple of 8 and <= 256");
        }
        if (index_topk == 0) return fmt("DSA index_topk must be > 0");
    }
    if (num_dense > 0 && (hidden_dim == 0 || (hidden_dim % 32u) != 0)) {
        return unsup("dense hidden_dim must be a positive multiple of 32");
    }
    if ((num_dense > 0 || num_moe > 0 || has_mtp) && !(tanh_clamp_scale > 0.0f)) {
        return fmt("squared_relu_tanh_clamp_scale must be > 0");
    }
    if (num_moe > 0 || has_mtp) {
        if (num_experts == 0 || num_experts > kRouterMaxExperts) return unsup("MoE num_experts must be in [1, 512]");
        if (moe_topk == 0 || moe_topk > std::min(num_experts, kRouterMaxTopk)) return unsup("MoE topk invalid");
        if (expert_hidden_dim == 0 || (expert_hidden_dim % kMxfp4Block) != 0 || expert_hidden_dim > kMoeMaxDim) {
            return unsup("MoE expert_hidden_dim must be multiple of 32 and <= 4096");
        }
        if (expert_latent_dim == 0 || (expert_latent_dim % kMxfp4Block) != 0 || expert_latent_dim > kMoeMaxDim) {
            return unsup("MoE expert_latent_dim must be multiple of 32 and <= 4096");
        }
        if (shared_hidden_dim == 0 || (shared_hidden_dim % 32u) != 0) {
            return unsup("MoE shared_hidden_dim must be a positive multiple of 32");
        }
    }
    if (has_mtp && (mtp_depth == 0 || mtp_depth > kMaxMtpDepth)) {
        return unsup("MTP depth must be in [1, 3]");
    }
    for (int32_t id : stop_ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
            return fmt("stop token id " + std::to_string(id) + " outside vocab");
        }
    }
    return Status::Ok();
}

Status parse_nc_config(std::string_view json_meta, NcConfig* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "parse_nc_config: null out");
    if (json_meta.empty()) return fmt("bundle has no json_meta");

    format::JsonMeta m;
    NCC_TRY(format::JsonMeta::parse(json_meta, &m));
    std::string s;
    NCC_TRY(m.get_string("/schema", &s));
    if (s != format::kBundleJsonSchemaV2) return fmt("schema '" + s + "' is not dynamo.bundle/v2");
    NCC_TRY(m.get_string("/family", &s));
    if (format::model_family_from_name(s) != ModelFamily::NemoChonk) {
        return fmt("family '" + s + "' is not nemochonk");
    }

    NcConfig c{};
    const std::string d = "/dims/";
    NCC_TRY(get_u32(m, d + "dim", &c.dim));
    NCC_TRY(get_u32(m, d + "vocab_size", &c.vocab_size));
    NCC_TRY(get_u32(m, d + "n_layers", &c.n_layers));
    NCC_TRY(m.get_string(d + "hybrid_layer_pattern", &c.hybrid_layer_pattern));
    NCC_TRY(parse_nc_pattern(c.hybrid_layer_pattern, &c.blocks, &c.num_gdp, &c.num_dsa, &c.num_dense, &c.num_moe));

    if (m.has(d + "hidden_dim")) NCC_TRY(get_u32(m, d + "hidden_dim", &c.hidden_dim));
    if (m.has(d + "max_position_embeddings")) {
        NCC_TRY(get_u32(m, d + "max_position_embeddings", &c.max_position_embeddings));
    }
    if (m.has(d + "rms_norm_eps")) NCC_TRY(get_f32(m, d + "rms_norm_eps", &c.rms_norm_eps));
    if (m.has(d + "l2_eps")) NCC_TRY(get_f32(m, d + "l2_eps", &c.l2_eps));
    if (m.has(d + "squared_relu_tanh_clamp_scale")) {
        NCC_TRY(get_f32(m, d + "squared_relu_tanh_clamp_scale", &c.tanh_clamp_scale));
    }

    NCC_TRY(get_u32(m, d + "num_residuals", &c.num_residuals));
    NCC_TRY(get_f32(m, d + "wide_residual_max_forget", &c.max_forget));

    if (c.num_gdp > 0) {
        const std::string g = d + "gdp/";
        NCC_TRY(get_u32(m, g + "n_qk_heads", &c.gdp_qk_heads));
        NCC_TRY(get_u32(m, g + "n_v_heads", &c.gdp_v_heads));
        NCC_TRY(get_u32(m, g + "qk_head_dim", &c.gdp_qk_head_dim));
        NCC_TRY(get_u32(m, g + "v_head_dim", &c.gdp_v_head_dim));
        NCC_TRY(get_u32(m, g + "conv_kernel_size", &c.gdp_conv_kernel));
        NCC_TRY(get_u32(m, g + "num_householder", &c.gdp_householder));
    }

    if (c.num_dsa > 0 || m.has(d + "dsa")) {
        const std::string a = d + "dsa/";
        NCC_TRY(get_u32(m, a + "n_heads", &c.dsa_heads));
        NCC_TRY(get_u32(m, a + "n_kv_heads", &c.dsa_kv_heads));
        NCC_TRY(get_u32(m, a + "head_dim", &c.dsa_head_dim));
        NCC_TRY(get_u32(m, a + "index_n_heads", &c.index_heads));
        NCC_TRY(get_u32(m, a + "index_head_dim", &c.index_head_dim));
        NCC_TRY(get_u32(m, a + "index_topk", &c.index_topk));
        if (m.has(a + "indexer_norm_eps")) NCC_TRY(get_f32(m, a + "indexer_norm_eps", &c.indexer_norm_eps));
    }

    if (c.num_moe > 0 || m.has(d + "moe")) {
        const std::string e = d + "moe/";
        NCC_TRY(get_u32(m, e + "num_experts", &c.num_experts));
        NCC_TRY(get_u32(m, e + "topk", &c.moe_topk));
        NCC_TRY(get_f32(m, e + "routed_scale", &c.routed_scale));
        NCC_TRY(get_u32(m, e + "expert_hidden_dim", &c.expert_hidden_dim));
        NCC_TRY(get_u32(m, e + "expert_latent_dim", &c.expert_latent_dim));
        if (m.has(e + "shared_hidden_dim")) {
            NCC_TRY(get_u32(m, e + "shared_hidden_dim", &c.shared_hidden_dim));
        } else {
            c.shared_hidden_dim = c.expert_hidden_dim;
        }
        if (m.has(e + "router_bias_space")) {
            std::string rbs;
            NCC_TRY(m.get_string(e + "router_bias_space", &rbs));
            c.router_bias_on_logits = (rbs == "logits" || rbs == "logit");
        }
    }

    if (m.has(d + "has_mtp")) {
        NCC_TRY(m.get_bool(d + "has_mtp", &c.has_mtp));
    }
    if (m.has(d + "mtp_depth")) {
        NCC_TRY(get_u32(m, d + "mtp_depth", &c.mtp_depth));
    }

    const std::string t = "/tokenizer/";
    if (m.has(t + "eos_id")) {
        NCC_TRY(get_i32(m, t + "eos_id", &c.eos_id));
    }
    push_unique(&c.stop_ids, c.eos_id);
    for (uint32_t i = 0; i < 64; ++i) {
        const std::string p = t + "stop_ids/" + std::to_string(i);
        if (!m.has(p)) break;
        int32_t id = -1;
        NCC_TRY(get_i32(m, p, &id));
        push_unique(&c.stop_ids, id);
    }

    NCC_TRY(c.validate());
    *out = std::move(c);
    return Status::Ok();
}

} // namespace dynamo::nemochonk

// src/models/muse_glimmer/mg_weights.cpp — target / DFlash-2 assistant tensor resolution (startup-only).

#include "mg_weights.hpp"

#include <cmath>
#include <initializer_list>
#include <string>

namespace dynamo::muse_glimmer {
namespace {

Status fmt(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "muse_glimmer weights: " + msg);
}

#define MGW_TRY(expr)               \
    do {                            \
        const Status _s = (expr);   \
        if (!_s.ok()) return _s;    \
    } while (0)

std::string shape_str(const DynamoTensorDesc& d) {
    std::string s = "[";
    for (uint32_t i = 0; i < d.ndim && i < 4; ++i) {
        if (i) s += ", ";
        s += std::to_string(d.shape[i]);
    }
    return s + "]";
}

Status load_bundle(const std::string& path, MetalDevice* dev, const BundleLoadOptions& opts,
                   std::unique_ptr<BundleMmap>* bm) {
    MGW_TRY(BundleMmap::load(path, dev, opts, bm));
    const BundleInfo& bi = (*bm)->info();
    if (bi.family != ModelFamily::MuseGlimmer || bi.format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "muse_glimmer weights: " + path + " is not a Muse-Glimmer .dynamo v2 bundle");
    }
    return Status::Ok();
}

} // namespace

Status mg_find_nvfp4(const BundleMmap& bm, const std::string& name, uint32_t n, uint32_t k, NvFp4Weight* out) {
    const TensorEntry* t = bm.find_tensor(name);
    if (t == nullptr) return fmt("missing tensor " + name);
    const DynamoTensorDesc& d = t->desc;
    if (d.quant_kind != static_cast<uint16_t>(QuantKind::NVFP4_G16) ||
        d.dtype != static_cast<uint16_t>(DType::FP4_E2M1_PACKED) || d.group_size != 16) {
        return fmt(name + " is not FP4_E2M1_PACKED / NVFP4_G16 / group 16");
    }
    if (d.ndim != 2 || d.shape[0] != n || d.shape[1] != k) {
        return fmt(name + " shape " + shape_str(d) + " != [" + std::to_string(n) + ", " + std::to_string(k) + "]");
    }
    const uint64_t wbytes = uint64_t(n) * (k / 2u);
    const uint64_t sbytes = uint64_t(n) * (k / 16u);
    if (d.byte_length != wbytes || d.aux_bytes != sbytes || !t->data.valid() || !t->aux.valid() ||
        t->data.size < wbytes || t->aux.size < sbytes) {
        return fmt(name + " payload / scale byte lengths do not match [" + std::to_string(n) + ", " + std::to_string(k) + "]");
    }
    if (!std::isfinite(d.scalar_scale) || d.scalar_scale == 0.0f) return fmt(name + " weight_scale_2 is zero / non-finite");
    out->w      = t->data;
    out->s      = t->aux;
    out->gscale = d.scalar_scale;
    out->n      = n;
    out->k      = k;
    return Status::Ok();
}

Status mg_find_bf16(const BundleMmap& bm, const std::string& name, std::initializer_list<uint64_t> shape,
                    BufferView* out) {
    const TensorEntry* t = bm.find_tensor(name);
    if (t == nullptr) return fmt("missing tensor " + name);
    const DynamoTensorDesc& d = t->desc;
    if (d.dtype != static_cast<uint16_t>(DType::BF16) || d.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
        return fmt(name + " is not a dense BF16 tensor");
    }
    if (d.ndim != shape.size()) return fmt(name + " rank " + std::to_string(d.ndim) + " != " + std::to_string(shape.size()));
    uint64_t numel = 1;
    uint32_t i = 0;
    for (uint64_t s : shape) {
        if (d.shape[i] != s) return fmt(name + " shape " + shape_str(d) + " mismatch at dim " + std::to_string(i));
        numel *= s;
        ++i;
    }
    if (d.byte_length != numel * 2u || !t->data.valid() || t->data.size < numel * 2u) return fmt(name + " byte length");
    *out = t->data.slice(0, numel * 2u);
    return Status::Ok();
}

Status MgWeights::load(const std::string& path, MetalDevice* dev, const BundleLoadOptions& opts, const MgConfig& c,
                       std::unique_ptr<MgWeights>* out) {
    std::unique_ptr<MgWeights> w(new MgWeights());
    MGW_TRY(load_bundle(path, dev, opts, &w->bm_));
    const BundleMmap& bm = *w->bm_;
    const uint32_t H = c.hidden, Q = c.q_dim(), KV = c.kv_dim(), I = c.inter;
    MGW_TRY(mg_find_nvfp4(bm, "embed_tokens.weight", c.vocab, H, &w->embed));
    MGW_TRY(mg_find_nvfp4(bm, "lm_head.weight", c.vocab, H, &w->lm_head));
    MGW_TRY(mg_find_bf16(bm, "norm.weight", {H}, &w->final_norm));
    w->layers.resize(c.layers);
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        MgLayerWeights& L = w->layers[l];
        MGW_TRY(mg_find_bf16(bm, p + "input_layernorm.weight", {H}, &L.in_norm));
        MGW_TRY(mg_find_bf16(bm, p + "post_attention_layernorm.weight", {H}, &L.post_attn_norm));
        MGW_TRY(mg_find_bf16(bm, p + "pre_feedforward_layernorm.weight", {H}, &L.pre_ff_norm));
        MGW_TRY(mg_find_bf16(bm, p + "post_feedforward_layernorm.weight", {H}, &L.post_ff_norm));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.q_proj.weight", Q, H, &L.q));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.k_proj.weight", KV, H, &L.k));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.v_proj.weight", KV, H, &L.v));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.gate_proj.weight", Q, H, &L.g));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.o_proj.weight", H, Q, &L.o));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.gate_proj.weight", I, H, &L.gate));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.up_proj.weight", I, H, &L.up));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.down_proj.weight", H, I, &L.down));
    }
    *out = std::move(w);
    return Status::Ok();
}

Status MgDraftWeights::load(const std::string& path, MetalDevice* dev, const BundleLoadOptions& opts,
                            const MgDraftConfig& c, std::unique_ptr<MgDraftWeights>* out) {
    std::unique_ptr<MgDraftWeights> w(new MgDraftWeights());
    MGW_TRY(load_bundle(path, dev, opts, &w->bm_));
    const BundleMmap& bm = *w->bm_;
    const uint32_t H = c.hidden, Q = c.q_dim(), KV = c.kv_dim(), I = c.inter, R = c.sel_rank, V = c.vocab;
    MGW_TRY(mg_find_nvfp4(bm, "fc.weight", H, c.num_taps * H, &w->fc));
    MGW_TRY(mg_find_bf16(bm, "hidden_norm.weight", {H}, &w->hidden_norm));
    MGW_TRY(mg_find_bf16(bm, "norm.weight", {H}, &w->norm));
    MGW_TRY(mg_find_bf16(bm, "candidate_selector.hidden_projection.weight", {R, H}, &w->sel_hproj));
    MGW_TRY(mg_find_bf16(bm, "candidate_selector.predecessor_codebook", {V, R}, &w->sel_pred));
    MGW_TRY(mg_find_bf16(bm, "candidate_selector.successor_codebook", {V, R}, &w->sel_succ));
    w->layers.resize(c.layers);
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        MgDraftLayerWeights& L = w->layers[l];
        MGW_TRY(mg_find_bf16(bm, p + "input_layernorm.weight", {H}, &L.in_norm));
        MGW_TRY(mg_find_bf16(bm, p + "post_attention_layernorm.weight", {H}, &L.post_attn_norm));
        MGW_TRY(mg_find_bf16(bm, p + "self_attn.q_norm.weight", {kHeadDim}, &L.q_norm));
        MGW_TRY(mg_find_bf16(bm, p + "self_attn.k_norm.weight", {kHeadDim}, &L.k_norm));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.q_proj.weight", Q, H, &L.q));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.k_proj.weight", KV, H, &L.k));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.v_proj.weight", KV, H, &L.v));
        MGW_TRY(mg_find_nvfp4(bm, p + "self_attn.o_proj.weight", H, Q, &L.o));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.gate_proj.weight", I, H, &L.gate));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.up_proj.weight", I, H, &L.up));
        MGW_TRY(mg_find_nvfp4(bm, p + "mlp.down_proj.weight", H, I, &L.down));
        MGW_TRY(mg_find_bf16(bm, p + "attention_conv.base_kernel", {2, c.conv_k, H}, &L.attn_conv_base));
        MGW_TRY(mg_find_bf16(bm, p + "attention_conv.kernel_projection.weight", {c.kp_dim(), H}, &L.attn_conv_kp));
        MGW_TRY(mg_find_bf16(bm, p + "mlp_conv.base_kernel", {2, c.conv_k, H}, &L.mlp_conv_base));
        MGW_TRY(mg_find_bf16(bm, p + "mlp_conv.kernel_projection.weight", {c.kp_dim(), H}, &L.mlp_conv_kp));
    }
    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

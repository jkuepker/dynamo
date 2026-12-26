// src/models/nemochonk/nc_weights.cpp — NemoChonk `.dynamo` v2 tensor resolution & strict validation.

#include "nc_weights.hpp"

#include <initializer_list>
#include <string>

namespace dynamo::nemochonk {
namespace {

Status fmt(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "nemochonk weights: " + msg);
}

#define NCW_TRY(expr)               \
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

Status find_dense(const BundleMmap& bm,
                  const std::string& name,
                  DType want_dt,
                  uint64_t elem_bytes,
                  std::initializer_list<uint64_t> shape,
                  BufferView* out) {
    const TensorEntry* t = bm.find_tensor(name);
    if (t == nullptr) return fmt("missing tensor " + name);
    const DynamoTensorDesc& d = t->desc;
    if (d.dtype != static_cast<uint16_t>(want_dt) || d.quant_kind != static_cast<uint16_t>(QuantKind::None)) {
        return fmt(name + " has unexpected dtype/quant_kind");
    }
    if (d.ndim != shape.size()) {
        return fmt(name + " rank " + std::to_string(d.ndim) + " != " + std::to_string(shape.size()));
    }
    uint64_t numel = 1;
    uint32_t i = 0;
    for (uint64_t s : shape) {
        if (d.shape[i] != s) {
            return fmt(name + " shape " + shape_str(d) + " mismatch at dim " + std::to_string(i));
        }
        numel *= s;
        ++i;
    }
    const uint64_t bytes = numel * elem_bytes;
    if (d.byte_length != bytes || !t->data.valid() || t->data.size < bytes) {
        return fmt(name + " byte length mismatch");
    }
    *out = t->data.slice(0, bytes);
    return Status::Ok();
}

Status find_bf16(const BundleMmap& bm, const std::string& name, std::initializer_list<uint64_t> shape, BufferView* out) {
    return find_dense(bm, name, DType::BF16, 2u, shape, out);
}

Status find_f32(const BundleMmap& bm, const std::string& name, std::initializer_list<uint64_t> shape, BufferView* out) {
    return find_dense(bm, name, DType::F32, 4u, shape, out);
}

Status find_mxfp4_experts(const BundleMmap& bm,
                          const std::string& name,
                          uint32_t E,
                          uint32_t N,
                          uint32_t K,
                          Mxfp4ExpertWeight* out) {
    const TensorEntry* t = bm.find_tensor(name);
    if (t == nullptr) return fmt("missing tensor " + name);
    const DynamoTensorDesc& d = t->desc;
    if (d.dtype != static_cast<uint16_t>(DType::FP4_E2M1_PACKED) || d.quant_kind != kQuantMxfp4G32 ||
        d.group_size != kMxfp4Block) {
        return fmt(name + " is not MXFP4_G32 (FP4_E2M1_PACKED, quant_kind=20, group=32)");
    }
    if (d.ndim != 3 || d.shape[0] != E || d.shape[1] != N || d.shape[2] != K) {
        return fmt(name + " shape " + shape_str(d) + " != [" + std::to_string(E) + ", " +
                   std::to_string(N) + ", " + std::to_string(K) + "]");
    }
    const uint64_t bbytes = uint64_t(E) * N * (K / 2u);
    const uint64_t sbytes = uint64_t(E) * N * (K / kMxfp4Block);
    if (d.byte_length != bbytes || d.aux_bytes != sbytes || !t->data.valid() || !t->aux.valid() ||
        t->data.size < bbytes || t->aux.size < sbytes) {
        return fmt(name + " payload/scale byte length mismatch");
    }
    out->blocks      = t->data.slice(0, bbytes);
    out->scales      = t->aux.slice(0, sbytes);
    out->num_experts = E;
    out->n           = N;
    out->k           = K;
    return Status::Ok();
}

Status load_dsa_and_indexer(const BundleMmap& bm, const std::string& p, const NcConfig& c, NcBlockWeights* bw) {
    const uint32_t D = c.dim, Q = c.dsa_q_dim(), KV = c.dsa_kv_dim();
    const uint32_t IH = c.index_heads, IHD = c.index_head_dim;
    NCW_TRY(find_bf16(bm, p + "attention.wq.weight", {Q, D}, &bw->dsa_wq));
    NCW_TRY(find_bf16(bm, p + "attention.wk.weight", {KV, D}, &bw->dsa_wk));
    NCW_TRY(find_bf16(bm, p + "attention.wv.weight", {KV, D}, &bw->dsa_wv));
    NCW_TRY(find_bf16(bm, p + "attention.wo.weight", {D, Q}, &bw->dsa_wo));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.q_input_norm.weight", {D}, &bw->idx_q_norm_w));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.q_input_norm.bias", {D}, &bw->idx_q_norm_b));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.wq_b.weight", {IH * IHD, D}, &bw->idx_wq_b));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.wk.weight", {IHD, D}, &bw->idx_wk));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.k_norm.weight", {IHD}, &bw->idx_k_norm_w));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.k_norm.bias", {IHD}, &bw->idx_k_norm_b));
    NCW_TRY(find_bf16(bm, p + "attention.indexer.weights_proj.weight", {IH, D}, &bw->idx_weights_proj));
    return Status::Ok();
}

Status load_shortcut_moe(const BundleMmap& bm, const std::string& p, const NcConfig& c, bool has_wide_conn,
                         NcBlockWeights* bw) {
    const uint32_t D = c.dim, E = c.num_experts, I = c.expert_hidden_dim, L = c.expert_latent_dim;
    const uint32_t S = c.shared_hidden_dim;
    if (has_wide_conn) {
        NCW_TRY(find_f32(bm, p + "shortcut_moe_reader.read_logit", {c.num_residuals}, &bw->shortcut_read_logit));
    }
    NCW_TRY(find_bf16(bm, p + "shortcut_moe_pre_norm.weight", {D}, &bw->shortcut_pre_norm));
    NCW_TRY(find_bf16(bm, p + "gate.weight", {E, D}, &bw->moe_gate));
    NCW_TRY(find_f32(bm, p + "router_biases", {E}, &bw->moe_router_bias));
    NCW_TRY(find_bf16(bm, p + "routed_expert_down_proj.weight", {L, D}, &bw->moe_down_proj));
    NCW_TRY(find_bf16(bm, p + "routed_expert_norm.weight", {L}, &bw->moe_expert_norm));
    NCW_TRY(find_bf16(bm, p + "routed_expert_up_proj.weight", {D, L}, &bw->moe_up_proj));
    NCW_TRY(find_mxfp4_experts(bm, p + "experts.w1", E, I, L, &bw->experts_w1));
    NCW_TRY(find_mxfp4_experts(bm, p + "experts.w2", E, L, I, &bw->experts_w2));
    NCW_TRY(find_bf16(bm, p + "shared_experts.w1.weight", {S, D}, &bw->shared_w1));
    NCW_TRY(find_bf16(bm, p + "shared_experts.w2.weight", {D, S}, &bw->shared_w2));
    return Status::Ok();
}

} // namespace

Status NcWeights::load(const std::string& path,
                       MetalDevice* dev,
                       const BundleLoadOptions& opts,
                       const NcConfig& c,
                       std::unique_ptr<NcWeights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NcWeights::load: null out");
    std::unique_ptr<NcWeights> w(new NcWeights());
    NCW_TRY(BundleMmap::load(path, dev, opts, &w->bm_));
    const BundleMmap& bm = *w->bm_;
    if (bm.info().family != ModelFamily::NemoChonk || bm.info().format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "nemochonk weights: " + path + " is not a NemoChonk .dynamo v2 bundle");
    }

    const uint32_t D = c.dim, V = c.vocab_size, R = c.num_residuals;
    NCW_TRY(find_bf16(bm, "tok_embeddings.weight", {V, D}, &w->embed));
    NCW_TRY(find_bf16(bm, "output.weight", {V, D}, &w->output));
    NCW_TRY(find_bf16(bm, "norm.weight", {D}, &w->final_norm));
    NCW_TRY(find_f32(bm, "wide_residual_readout.read_logit", {R}, &w->readout_logit));

    w->blocks.resize(c.blocks.size());
    for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
        const NcBlockSpec& sp = c.blocks[bi];
        NcBlockWeights& bw    = w->blocks[bi];
        bw.spec = sp;
        const std::string mp = "layers." + std::to_string(sp.mixer_sublayer) + ".";

        NCW_TRY(find_f32(bm, mp + "attention_connection.reader.read_logit", {R}, &bw.attn_wr.read_logit));
        NCW_TRY(find_f32(bm, mp + "attention_connection.writer.write_logit", {R}, &bw.attn_wr.write_logit));
        NCW_TRY(find_f32(bm, mp + "attention_connection.writer.discount.retention_logit", {R},
                         &bw.attn_wr.retention_logit));
        NCW_TRY(find_bf16(bm, mp + "attention_norm.weight", {D}, &bw.att_norm));

        if (sp.is_gdp()) {
            const uint32_t NH = c.gdp_v_heads, HR = c.gdp_householder, K = c.gdp_conv_kernel;
            const uint32_t QD = c.gdp_q_dim(), KD = c.gdp_k_dim(), VD = c.gdp_v_dim(), OD = c.gdp_o_dim();
            NCW_TRY(find_bf16(bm, mp + "attention.wq.weight", {QD, D}, &bw.gdp_wq));
            NCW_TRY(find_bf16(bm, mp + "attention.wk.weight", {KD, D}, &bw.gdp_wk));
            NCW_TRY(find_bf16(bm, mp + "attention.wv.weight", {VD, D}, &bw.gdp_wv));
            NCW_TRY(find_bf16(bm, mp + "attention.wo_gate.weight", {OD, D}, &bw.gdp_wo_gate));
            NCW_TRY(find_bf16(bm, mp + "attention.w_decay.weight", {NH, D}, &bw.gdp_w_decay));
            NCW_TRY(find_bf16(bm, mp + "attention.w_beta.weight", {NH * HR, D}, &bw.gdp_w_beta));
            NCW_TRY(find_bf16(bm, mp + "attention.q_conv1d.weight", {QD, K}, &bw.gdp_q_conv));
            NCW_TRY(find_bf16(bm, mp + "attention.k_conv1d.weight", {KD, K}, &bw.gdp_k_conv));
            NCW_TRY(find_bf16(bm, mp + "attention.v_conv1d.weight", {VD, K}, &bw.gdp_v_conv));
            NCW_TRY(find_f32(bm, mp + "attention.decay.A_log", {NH}, &bw.gdp_a_log));
            NCW_TRY(find_f32(bm, mp + "attention.decay.dt_bias", {NH}, &bw.gdp_dt_bias));
            // o_norm is either per-channel [NH * dv] (real checkpoint) or shared [dv].
            const TensorEntry* on = bm.find_tensor(mp + "attention.o_norm.weight");
            if (on != nullptr && on->desc.shape[0] == c.gdp_v_head_dim) {
                bw.gdp_o_norm_per_channel = false;
                NCW_TRY(find_bf16(bm, mp + "attention.o_norm.weight", {c.gdp_v_head_dim}, &bw.gdp_o_norm));
            } else {
                bw.gdp_o_norm_per_channel = true;
                NCW_TRY(find_bf16(bm, mp + "attention.o_norm.weight", {OD}, &bw.gdp_o_norm));
            }
            NCW_TRY(find_bf16(bm, mp + "attention.wo.weight", {D, OD}, &bw.gdp_wo));
        } else {
            NCW_TRY(load_dsa_and_indexer(bm, mp, c, &bw));
        }

        if (!sp.has_ffn()) continue;
        const std::string fp = "layers." + std::to_string(sp.ffn_weight_sublayer()) + ".";
        NCW_TRY(find_f32(bm, fp + "ffn_connection.reader.read_logit", {R}, &bw.ffn_wr.read_logit));
        NCW_TRY(find_f32(bm, fp + "ffn_connection.writer.write_logit", {R}, &bw.ffn_wr.write_logit));
        NCW_TRY(find_f32(bm, fp + "ffn_connection.writer.discount.retention_logit", {R},
                         &bw.ffn_wr.retention_logit));
        NCW_TRY(find_bf16(bm, fp + "ffn_norm.weight", {D}, &bw.ffn_norm));
        if (sp.is_dense()) {
            NCW_TRY(find_bf16(bm, fp + "ffn.ffn.w1.weight", {c.hidden_dim, D}, &bw.dense_w1));
            NCW_TRY(find_bf16(bm, fp + "ffn.ffn.w2.weight", {D, c.hidden_dim}, &bw.dense_w2));
        } else {
            NCW_TRY(load_shortcut_moe(bm, fp, c, /*has_wide_conn=*/true, &bw));
        }
    }

    if (c.has_mtp) {
        w->mtp.valid = true;
        NCW_TRY(find_bf16(bm, "mtp_norm_e.weight", {D}, &w->mtp.norm_e));
        NCW_TRY(find_bf16(bm, "mtp_norm_h.weight", {D}, &w->mtp.norm_h));
        NCW_TRY(find_bf16(bm, "mtp_norm.weight", {D}, &w->mtp.norm));
        NCW_TRY(find_bf16(bm, "mtp_linear.weight", {D, 2u * D}, &w->mtp.linear));
        const std::string mp = "mtp_layers.0.";
        NCW_TRY(find_bf16(bm, mp + "attention_norm.weight", {D}, &w->mtp.blk.att_norm));
        NCW_TRY(find_bf16(bm, mp + "ffn_norm.weight", {D}, &w->mtp.blk.ffn_norm));
        NCW_TRY(load_dsa_and_indexer(bm, mp, c, &w->mtp.blk));
        NCW_TRY(load_shortcut_moe(bm, mp, c, /*has_wide_conn=*/false, &w->mtp.blk));
    }

    *out = std::move(w);
    return Status::Ok();
}

} // namespace dynamo::nemochonk

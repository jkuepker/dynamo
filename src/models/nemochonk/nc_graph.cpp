// src/models/nemochonk/nc_graph.cpp — NemoChonk Metal 4 / NAX forward graph + `NemoChonkEngine`.
//
// Scheduling contract (exact 0-bit `off == mtp` parity at T = 0):
//   * Every decode / MTP-verify step runs with `force_rows_exact = true` (IEEE-strict GEMV + SIMT MoE +
//     exact MQA/GDP) and is never mixed with prefill chunks.
//   * Prefill chunks (T > 4) use M5 NAX (`nc_bf16_gemm_nax_*` + `nc_mxfp4_moe_nax_*`) unless
//     `strict_rows_exact` or `DYNAMO_NO_NC_{PREFILL,MOE}_NAX=1` is set.
//   * Built-in MTP (`--spec mtp`, depth K = 1..3): greedy decode slots verify [anchor, d_0 .. d_{K-1}],
//     commit accepted rows in O(1) via `accept_spec`, run MTP catch-up + K - 1 chained draft steps.

#include "nc_graph.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace dynamo::nemochonk {
namespace {

using Clock = std::chrono::steady_clock;

inline uint64_t align256(uint64_t n) noexcept { return (n + 255ull) & ~255ull; }

inline double ms_since(Clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint64_t splitmix64(uint64_t* state) noexcept {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double rand_unit(uint64_t* rng) noexcept {
    return double(splitmix64(rng) >> 11) * (1.0 / double(1ULL << 53));
}

int32_t sample_logits_host(const float* logits, uint32_t V, const SamplingParams& sp, uint64_t* rng) {
    auto sane = [](float v) noexcept { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; };

    const bool has_bias = !sp.logit_bias.empty();
    if (!(sp.temperature > 0.0f)) {
        if (!has_bias) {
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_i = 0;
            for (uint32_t i = 0; i < V; ++i) {
                const float v = sane(logits[i]);
                if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
                    best_v = v;
                    best_i = static_cast<int32_t>(i);
                }
            }
            return best_i;
        }
    }

    std::vector<float> buf(logits, logits + V);
    for (float& v : buf) v = sane(v);
    for (const auto& [tid, bias] : sp.logit_bias) {
        if (tid >= 0 && static_cast<uint32_t>(tid) < V) buf[static_cast<size_t>(tid)] += bias;
    }

    if (!(sp.temperature > 0.0f)) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_i = 0;
        for (uint32_t i = 0; i < V; ++i) {
            if (buf[i] > best_v || (buf[i] == best_v && static_cast<int32_t>(i) < best_i)) {
                best_v = buf[i];
                best_i = static_cast<int32_t>(i);
            }
        }
        return best_i;
    }

    const float inv_t = 1.0f / sp.temperature;
    float mx = -std::numeric_limits<float>::infinity();
    for (float& v : buf) {
        v *= inv_t;
        if (v > mx) mx = v;
    }

    std::vector<uint32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0u);
    uint32_t keep = V;
    if (sp.top_k > 0 && static_cast<uint32_t>(sp.top_k) < V) {
        keep = static_cast<uint32_t>(sp.top_k);
        std::nth_element(idx.begin(), idx.begin() + keep, idx.end(),
                         [&](uint32_t a, uint32_t b) { return buf[a] > buf[b] || (buf[a] == buf[b] && a < b); });
    }
    std::sort(idx.begin(), idx.begin() + keep,
              [&](uint32_t a, uint32_t b) { return buf[a] > buf[b] || (buf[a] == buf[b] && a < b); });

    std::vector<double> probs(keep);
    double sum = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        probs[i] = std::exp(double(buf[idx[i]] - mx));
        sum += probs[i];
    }
    if (!(sum > 0.0)) return static_cast<int32_t>(idx[0]);
    for (double& p : probs) p /= sum;

    // min_p filter
    uint32_t active = keep;
    if (sp.min_p > 0.0f && active > 1u) {
        const double thresh = double(sp.min_p) * probs[0];
        uint32_t n = 1u;
        while (n < active && probs[n] >= thresh) ++n;
        active = n;
    }
    // top_p filter
    if (sp.top_p < 1.0f && sp.top_p > 0.0f && active > 1u) {
        double cum = 0.0;
        uint32_t n = 0;
        for (; n < active; ++n) {
            cum += probs[n];
            if (cum >= double(sp.top_p)) {
                ++n;
                break;
            }
        }
        active = std::max<uint32_t>(1u, n);
    }

    double renorm = 0.0;
    for (uint32_t i = 0; i < active; ++i) renorm += probs[i];
    const double u = rand_unit(rng) * renorm;
    double acc = 0.0;
    for (uint32_t i = 0; i < active; ++i) {
        acc += probs[i];
        if (u <= acc) return static_cast<int32_t>(idx[i]);
    }
    return static_cast<int32_t>(idx[active - 1u]);
}

void append_logprob_entries(const float* lg, uint32_t V, uint32_t top_k, int32_t target,
                            std::vector<LogprobEntry>* out) {
    auto sane = [](float v) noexcept { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; };
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, double(sane(lg[i])));
    double s = 0.0;
    for (uint32_t i = 0; i < V; ++i) s += std::exp(double(sane(lg[i])) - mx);
    const double lse = mx + std::log(s);

    const uint32_t k = std::min<uint32_t>(top_k, V);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        const float va = sane(lg[a]), vb = sane(lg[b]);
        return va > vb || (va == vb && a < b);
    });
    bool have_target = false;
    for (uint32_t i = 0; i < k; ++i) {
        LogprobEntry e;
        e.token_id = idx[i];
        e.logprob  = static_cast<float>(double(sane(lg[idx[i]])) - lse);
        e.rank     = static_cast<int32_t>(i + 1u);
        if (idx[i] == target) have_target = true;
        out->push_back(e);
    }
    if (!have_target && target >= 0 && static_cast<uint32_t>(target) < V) {
        const float vt = sane(lg[target]);
        int32_t rank = 1;
        for (uint32_t i = 0; i < V; ++i) {
            const float v = sane(lg[i]);
            if (v > vt || (v == vt && static_cast<int32_t>(i) < target)) ++rank;
        }
        LogprobEntry e;
        e.token_id = target;
        e.logprob  = static_cast<float>(double(vt) - lse);
        e.rank     = rank;
        out->push_back(e);
    }
}

#define NCG_TRY(expr)              \
    do {                           \
        const Status _s = (expr);  \
        if (!_s.ok()) return _s;   \
    } while (0)

} // namespace

// =========================================================================================================
// NemoChonkGraph
// =========================================================================================================
Status NemoChonkGraph::create(const EngineConfig& cfg,
                              const BundleInfo& info,
                              std::unique_ptr<NemoChonkGraph>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::create: null out");
    if (info.family != ModelFamily::NemoChonk || info.format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkGraph: requires NemoChonk .dynamo v2 bundle");
    }

    std::unique_ptr<NemoChonkGraph> g(new NemoChonkGraph());
    g->ecfg_  = cfg;
    g->binfo_ = info;
    NCG_TRY(parse_nc_config(info.json_meta, &g->cfg_));

    NCG_TRY(MetalDevice::create(&g->dev_));
    NCG_TRY(MetalCommandStream::create(*g->dev_, 16u, &g->stream_));
    NCG_TRY(g->kernels_.init(*g->dev_, cfg));

    BundleLoadOptions bopts{};
    bopts.wire_weights_on_start = cfg.wire_weights_on_start;
    bopts.prefault_unwired      = cfg.prefault_unwired;
    NCG_TRY(NcWeights::load(cfg.model_path, g->dev_.get(), bopts, g->cfg_, &g->weights_));

    const bool want_mtp = (cfg.spec.mode == SpecMode::Mtp);
    if (want_mtp && !g->weights_->mtp.valid) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkGraph: --spec mtp requested but bundle has no MTP tensors");
    }
    g->mtp_enabled_ = want_mtp && g->weights_->mtp.valid;
    if (g->mtp_enabled_) {
        const uint32_t cfg_k = cfg.spec.max_draft_k > 0 ? cfg.spec.max_draft_k : g->cfg_.mtp_depth;
        g->mtp_depth_ = std::clamp<uint32_t>(cfg_k, 1u, std::min(kMaxMtpDepth, g->cfg_.mtp_depth));
    }

    const uint32_t max_slots     = std::clamp<uint32_t>(cfg.max_num_seqs, 1u, kMaxBatchSeqs);
    const uint32_t max_model_len = std::min<uint32_t>(cfg.max_model_len, g->cfg_.max_position_embeddings);
    const uint32_t page_tokens   = cfg.kv_page_tokens > 0 ? cfg.kv_page_tokens : 256u;
    g->max_tokens_      = std::max<uint32_t>(16u, std::min<uint32_t>(cfg.prefill_chunk, max_model_len));
    g->max_logits_rows_ = std::max<uint32_t>(64u, max_slots * (1u + g->mtp_depth_));
    g->moe_chunk_rows_  = std::min<uint32_t>(g->max_tokens_, 256u);
    g->idx_chunk_rows_  = std::min<uint32_t>(g->max_tokens_, 64u);
    g->idx_stride_      = max_model_len;

    NCG_TRY(NcStatePool::create(*g->dev_, g->cfg_, max_slots, max_model_len, page_tokens,
                                cfg.ram_cache_max_bytes, g->mtp_depth_, &g->pool_));
    NCG_TRY(g->alloc_workspace());
    *out = std::move(g);
    return Status::Ok();
}

Status NemoChonkGraph::alloc_workspace() {
    auto alloc = [&](uint64_t bytes, MetalBuffer* buf) -> Status {
        return dev_->alloc_shared(align256(std::max<uint64_t>(256u, bytes)), 128u, buf);
    };
    const uint64_t T = max_tokens_;
    const uint64_t D = cfg_.dim;
    const uint64_t S = cfg_.num_residuals;

    NCG_TRY(alloc(T * S * D * 2u, &ws_streams_));
    NCG_TRY(alloc(T * D * 2u, &ws_x_norm_));
    NCG_TRY(alloc(T * D * 2u, &ws_sc_norm_));
    NCG_TRY(alloc(T * D * 2u, &ws_ffn_norm_));
    NCG_TRY(alloc(T * D * 2u, &ws_mix_out_));
    NCG_TRY(alloc(T * D * 2u, &ws_routed_out_));
    NCG_TRY(alloc(T * D * 2u, &ws_shared_out_));

    if (cfg_.num_gdp > 0) {
        NCG_TRY(alloc(T * cfg_.gdp_q_dim() * 2u, &ws_gdp_q_));
        NCG_TRY(alloc(T * cfg_.gdp_k_dim() * 2u, &ws_gdp_k_));
        NCG_TRY(alloc(T * cfg_.gdp_v_dim() * 2u, &ws_gdp_v_));
        NCG_TRY(alloc(T * cfg_.gdp_conv_channels() * 2u, &ws_gdp_qkv_));
        NCG_TRY(alloc(T * cfg_.gdp_o_dim() * 2u, &ws_gdp_gate_));
        NCG_TRY(alloc(T * cfg_.gdp_v_heads * 2u, &ws_gdp_dec_));
        NCG_TRY(alloc(T * cfg_.gdp_v_heads * cfg_.gdp_householder * 2u, &ws_gdp_beta_));
        NCG_TRY(alloc(T * cfg_.gdp_o_dim() * 2u, &ws_gdp_o_));
    }

    if (cfg_.num_dsa > 0 || mtp_enabled_) {
        NCG_TRY(alloc(T * cfg_.dsa_q_dim() * 2u, &ws_dsa_q_));
        NCG_TRY(alloc(T * cfg_.dsa_kv_dim() * 2u, &ws_dsa_k_));
        NCG_TRY(alloc(T * cfg_.dsa_kv_dim() * 2u, &ws_dsa_v_));
        NCG_TRY(alloc(T * cfg_.dsa_q_dim() * 2u, &ws_dsa_o_));
        NCG_TRY(alloc(T * D * 2u, &ws_idx_qn_));
        NCG_TRY(alloc(T * cfg_.index_heads * cfg_.index_head_dim * 2u, &ws_idx_q_));
        NCG_TRY(alloc(T * cfg_.index_head_dim * 2u, &ws_idx_k_));
        NCG_TRY(alloc(T * cfg_.index_heads * 2u, &ws_idx_w_));
        NCG_TRY(dev_->alloc_unwired_shared(
            align256(uint64_t(idx_chunk_rows_) * idx_stride_ * 4u), &ws_idx_scores_));
        NCG_TRY(alloc(uint64_t(idx_chunk_rows_) * cfg_.index_topk * 4u, &ws_idx_topk_));
    }

    const uint64_t max_ffn_h = std::max<uint64_t>(cfg_.hidden_dim, cfg_.shared_hidden_dim);
    if (max_ffn_h > 0) {
        NCG_TRY(alloc(T * max_ffn_h * 2u, &ws_ffn_h_));
    }

    if (cfg_.num_moe > 0 || mtp_enabled_) {
        NCG_TRY(alloc(T * cfg_.num_experts * 4u, &ws_router_lg_));
        NCG_TRY(alloc(T * cfg_.moe_topk * 4u, &ws_topk_ids_));
        NCG_TRY(alloc(T * cfg_.moe_topk * 4u, &ws_topk_w_));
        NCG_TRY(alloc(T * cfg_.expert_latent_dim * 2u, &ws_moe_z_));
        NCG_TRY(alloc(T * cfg_.expert_latent_dim * 2u, &ws_moe_y_));
        const uint64_t mbytes = nc_moe_workspace_bytes(moe_chunk_rows_, cfg_.moe_topk,
                                                       cfg_.expert_hidden_dim, cfg_.expert_latent_dim,
                                                       cfg_.num_experts);
        NCG_TRY(dev_->alloc_unwired_shared(align256(mbytes), &ws_moe_scratch_));
    }

    NCG_TRY(alloc(T * D * 2u, &ws_h_final_));
    NCG_TRY(alloc(uint64_t(max_logits_rows_) * D * 2u, &ws_logit_in_));
    NCG_TRY(dev_->alloc_unwired_shared(align256(uint64_t(max_logits_rows_) * cfg_.vocab_size * 4u), &ws_logits_));
    NCG_TRY(alloc(uint64_t(max_logits_rows_) * 4u, &ws_argmax_));

    if (mtp_enabled_) {
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_en_));
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_hn_));
        NCG_TRY(alloc(T * 2u * D * 2u, &ws_mtp_cat_));
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_x0_));
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_h1_));
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_h2_));
        NCG_TRY(alloc(T * D * 2u, &ws_mtp_hnext_));
    }

    NCG_TRY(alloc(T * 4u, &desc_tok_ids_));
    NCG_TRY(alloc(T * 4u, &desc_tok_pos_));
    NCG_TRY(alloc(T * 4u, &desc_tok_slot_));
    NCG_TRY(alloc(T * 4u, &desc_tok_state_out_));
    NCG_TRY(alloc((uint64_t(kMaxBatchSeqs) + 1u) * 4u, &desc_cu_seqlens_));
    NCG_TRY(alloc(uint64_t(kMaxBatchSeqs) * 4u, &desc_seq_state_in_));
    NCG_TRY(alloc(std::max<uint64_t>(T, max_logits_rows_) * 4u, &desc_src_code_));
    NCG_TRY(alloc(uint64_t(max_logits_rows_) * 4u, &desc_draft_code_));
    return Status::Ok();
}

void NemoChonkGraph::encode_dsa_block(const NcBlockWeights& bw,
                                      uint32_t dsa_ordinal,
                                      BufferView x_in,
                                      BufferView out_buf,
                                      uint32_t T,
                                      uint32_t max_ctx,
                                      bool exact_rows) {
    MetalCommandStream& st = *stream_;
    const uint32_t D = cfg_.dim, Q = cfg_.dsa_q_dim(), KV = cfg_.dsa_kv_dim();
    const uint32_t IH = cfg_.index_heads, IHD = cfg_.index_head_dim;

    // Q, K, V + Indexer K & weights_proj + Indexer Q LayerNorm
    kernels_.bf16_linear(st, x_in, bw.dsa_wq, ws_dsa_q_.view(), T, Q, D, false, exact_rows);
    kernels_.bf16_linear(st, x_in, bw.dsa_wk, ws_dsa_k_.view(), T, KV, D, false, exact_rows);
    kernels_.bf16_linear(st, x_in, bw.dsa_wv, ws_dsa_v_.view(), T, KV, D, false, exact_rows);
    kernels_.bf16_linear(st, x_in, bw.idx_wk, ws_idx_k_.view(), T, IHD, D, false, exact_rows);
    kernels_.bf16_linear(st, x_in, bw.idx_weights_proj, ws_idx_w_.view(), T, IH, D, false, exact_rows);
    kernels_.layernorm_bf16(st, x_in, bw.idx_q_norm_w, bw.idx_q_norm_b, ws_idx_qn_.view(),
                            T, D, cfg_.indexer_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Indexer Q projection & K LayerNorm (in-place)
    kernels_.bf16_linear(st, ws_idx_qn_.view(), bw.idx_wq_b, ws_idx_q_.view(), T, IH * IHD, D, false, exact_rows);
    kernels_.layernorm_bf16(st, ws_idx_k_.view(), bw.idx_k_norm_w, bw.idx_k_norm_b, ws_idx_k_.view(),
                            T, IHD, cfg_.indexer_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Write K, V, IK into paged DSA pool
    const NcDsaLayerView kv = pool_->dsa_layer(dsa_ordinal);
    kernels_.dsa_kv_write(st, ws_dsa_k_.view(), ws_dsa_v_.view(), ws_idx_k_.view(),
                          kv.k_slab, kv.v_slab, kv.ik_slab, pool_->page_table(),
                          desc_tok_slot_.view(), desc_tok_pos_.view(), T,
                          pool_->max_pages_per_slot(), pool_->page_tokens(),
                          cfg_.dsa_head_dim, IHD, pool_->num_pages(), pool_->num_slots());
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    const float ascale = 1.0f / std::sqrt(float(cfg_.dsa_head_dim));
    const float wscale = 1.0f / std::sqrt(float(IH * IHD));

    if (max_ctx <= cfg_.index_topk) {
        // Exact dense MQA over [0, pos_t]
        kernels_.dsa_sparse_mqa(st, ws_dsa_q_.view(), kv.k_slab, kv.v_slab, pool_->page_table(),
                                desc_tok_slot_.view(), desc_tok_pos_.view(), BufferView{}, ws_dsa_o_.view(),
                                T, pool_->max_pages_per_slot(), pool_->page_tokens(),
                                cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk,
                                ascale, pool_->num_pages(), pool_->num_slots());
    } else {
        // Sparse top-K MQA in chunks of `idx_chunk_rows_`
        for (uint32_t r0 = 0; r0 < T; r0 += idx_chunk_rows_) {
            const uint32_t rn = std::min(idx_chunk_rows_, T - r0);
            const BufferView qi_s = ws_idx_q_.view(uint64_t(r0) * IH * IHD * 2u, uint64_t(rn) * IH * IHD * 2u);
            const BufferView wi_s = ws_idx_w_.view(uint64_t(r0) * IH * 2u, uint64_t(rn) * IH * 2u);
            const BufferView q_s  = ws_dsa_q_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u);
            const BufferView o_s  = ws_dsa_o_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u);
            const BufferView sl_s = desc_tok_slot_.view(uint64_t(r0) * 4u, uint64_t(rn) * 4u);
            const BufferView po_s = desc_tok_pos_.view(uint64_t(r0) * 4u, uint64_t(rn) * 4u);

            kernels_.dsa_indexer_topk(st, qi_s, wi_s, kv.ik_slab, pool_->page_table(), sl_s, po_s,
                                      ws_idx_scores_.view(), idx_stride_, ws_idx_topk_.view(), rn,
                                      pool_->max_pages_per_slot(), pool_->page_tokens(),
                                      IH, IHD, cfg_.index_topk, wscale, pool_->num_pages(), pool_->num_slots());
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.dsa_sparse_mqa(st, q_s, kv.k_slab, kv.v_slab, pool_->page_table(), sl_s, po_s,
                                    ws_idx_topk_.view(), o_s, rn,
                                    pool_->max_pages_per_slot(), pool_->page_tokens(),
                                    cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk,
                                    ascale, pool_->num_pages(), pool_->num_slots());
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.bf16_linear(st, ws_dsa_o_.view(), bw.dsa_wo, out_buf, T, D, Q, false, exact_rows);
}

void NemoChonkGraph::encode_shortcut_moe(const NcBlockWeights& bw,
                                         BufferView sc_norm_in,
                                         BufferView ffn_norm_in,
                                         BufferView routed_out,
                                         BufferView shared_out,
                                         uint32_t T,
                                         bool exact_rows) {
    MetalCommandStream& st = *stream_;
    const uint32_t D = cfg_.dim, E = cfg_.num_experts, K = cfg_.moe_topk;
    const uint32_t L = cfg_.expert_latent_dim, S = cfg_.shared_hidden_dim;

    // Router logits (FP32) + down_proj (latent) + shared_w1 (independent!)
    kernels_.bf16_linear(st, sc_norm_in, bw.moe_gate, ws_router_lg_.view(), T, E, D, true, exact_rows);
    kernels_.bf16_linear(st, sc_norm_in, bw.moe_down_proj, ws_moe_z_.view(), T, L, D, false, exact_rows);
    kernels_.bf16_linear(st, ffn_norm_in, bw.shared_w1, ws_ffn_h_.view(), T, S, D, false, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.moe_router_topk(st, ws_router_lg_.view(), bw.moe_router_bias, ws_topk_ids_.view(), ws_topk_w_.view(),
                             T, E, K, cfg_.routed_scale, cfg_.router_bias_on_logits);
    kernels_.clamped_relu2_bf16(st, ws_ffn_h_.view(), ws_ffn_h_.view(), T * S, cfg_.tanh_clamp_scale);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Shared expert down proj
    kernels_.bf16_linear(st, ws_ffn_h_.view(), bw.shared_w2, shared_out, T, D, S, false, exact_rows);

    // Routed MXFP4 experts in chunks of `moe_chunk_rows_`
    for (uint32_t r0 = 0; r0 < T; r0 += moe_chunk_rows_) {
        const uint32_t rn = std::min(moe_chunk_rows_, T - r0);
        const BufferView z_s   = ws_moe_z_.view(uint64_t(r0) * L * 2u, uint64_t(rn) * L * 2u);
        const BufferView y_s   = ws_moe_y_.view(uint64_t(r0) * L * 2u, uint64_t(rn) * L * 2u);
        const BufferView id_s  = ws_topk_ids_.view(uint64_t(r0) * K * 4u, uint64_t(rn) * K * 4u);
        const BufferView w_s   = ws_topk_w_.view(uint64_t(r0) * K * 4u, uint64_t(rn) * K * 4u);
        kernels_.mxfp4_moe_forward(st, z_s, bw.experts_w1, bw.experts_w2, id_s, w_s,
                                   ws_moe_scratch_.view(), y_s, rn, K, cfg_.tanh_clamp_scale,
                                   exact_rows, /*use_nax=*/true);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    kernels_.rmsnorm_bf16(st, ws_moe_y_.view(), bw.moe_expert_norm, ws_moe_y_.view(), T, L, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.bf16_linear(st, ws_moe_y_.view(), bw.moe_up_proj, routed_out, T, D, L, false, exact_rows);
}

Status NemoChonkGraph::forward(std::span<const NcSeqInput> seqs,
                               bool greedy_only,
                               bool force_rows_exact,
                               NcForwardResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: null out");
    *out = NcForwardResult{};
    if (seqs.empty()) return Status::Ok();
    if (seqs.size() > kMaxBatchSeqs) {
        return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: too many seqs");
    }

    // 1. Validate & populate CPU-side unified descriptor arrays
    uint32_t total_tokens = 0;
    uint32_t max_ctx      = 0;
    std::vector<NcLogitRow> logit_rows;
    std::vector<int32_t>    logit_src_codes;

    auto* p_tok_ids   = static_cast<int32_t*>(desc_tok_ids_.host_ptr);
    auto* p_tok_pos   = static_cast<int32_t*>(desc_tok_pos_.host_ptr);
    auto* p_tok_slot  = static_cast<int32_t*>(desc_tok_slot_.host_ptr);
    auto* p_tok_sout  = static_cast<int32_t*>(desc_tok_state_out_.host_ptr);
    auto* p_cu        = static_cast<int32_t*>(desc_cu_seqlens_.host_ptr);
    auto* p_sin       = static_cast<int32_t*>(desc_seq_state_in_.host_ptr);

    for (uint32_t si = 0; si < static_cast<uint32_t>(seqs.size()); ++si) {
        const NcSeqInput& s = seqs[si];
        if (s.tokens.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(s.tokens.size());
        if (total_tokens + n > max_tokens_) {
            return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: exceeds max_tokens");
        }
        const uint32_t pos0 = pool_->seq_len(s.slot);
        NCG_TRY(pool_->ensure_capacity(s.slot, pos0 + n));

        p_cu[si]  = static_cast<int32_t>(total_tokens);
        p_sin[si] = pool_->state_in_record(s.slot);

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t t = total_tokens + j;
            p_tok_ids[t]  = s.tokens[j];
            p_tok_pos[t]  = static_cast<int32_t>(pos0 + j);
            p_tok_slot[t] = static_cast<int32_t>(s.slot);
            if (s.verify) {
                p_tok_sout[t] = (j == 0u) ? pool_->current_record(s.slot)
                                          : pool_->spec_record(s.slot, j - 1u);
            } else {
                p_tok_sout[t] = (j + 1u == n) ? pool_->current_record(s.slot) : -1;
            }
            if (s.all_logits || (s.want_logits && j + 1u == n)) {
                logit_rows.push_back(NcLogitRow{si, j});
                logit_src_codes.push_back(static_cast<int32_t>(t));
            }
        }
        total_tokens += n;
        max_ctx = std::max(max_ctx, pos0 + n);
    }
    p_cu[seqs.size()] = static_cast<int32_t>(total_tokens);

    if (total_tokens == 0) return Status::Ok();
    if (logit_rows.size() > max_logits_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: exceeds max_logits_rows");
    }

    const uint32_t T          = total_tokens;
    const uint32_t num_seqs   = static_cast<uint32_t>(seqs.size());
    const bool     exact_rows = force_rows_exact || ecfg_.strict_rows_exact || (T <= kExactMaxRows);
    const uint32_t D          = cfg_.dim;
    const uint32_t S          = cfg_.num_residuals;
    const uint32_t R_logits   = static_cast<uint32_t>(logit_rows.size());
    if (R_logits > 0) {
        std::memcpy(desc_src_code_.host_ptr, logit_src_codes.data(), R_logits * sizeof(int32_t));
    }

    MetalCommandStream& st = *stream_;
    NCG_TRY(st.begin_frame());

    // Embed -> 3-stream wide residual init
    kernels_.embed_gather(st, desc_tok_ids_.view(), weights_->embed, ws_x_norm_.view(), T, D, cfg_.vocab_size);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.wide_init(st, ws_x_norm_.view(), ws_streams_.view(), T, S, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // 40 hybrid blocks
    for (const NcBlockWeights& bw : weights_->blocks) {
        const NcBlockSpec& sp = bw.spec;
        // Pre-mixer reads (CRITICAL: Shortcut MoE reads pre-mixer streams!)
        kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.attn_wr.read_logit, bw.att_norm,
                                   ws_x_norm_.view(), T, S, D, cfg_.rms_norm_eps);
        if (sp.is_moe()) {
            kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.shortcut_read_logit, bw.shortcut_pre_norm,
                                       ws_sc_norm_.view(), T, S, D, cfg_.rms_norm_eps);
        }
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        // Mixer: GDP or DSA
        if (sp.is_gdp()) {
            const uint32_t NH = cfg_.gdp_v_heads, HR = cfg_.gdp_householder;
            const uint32_t QD = cfg_.gdp_q_dim(), KD = cfg_.gdp_k_dim(), VD = cfg_.gdp_v_dim(), OD = cfg_.gdp_o_dim();
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_wq, ws_gdp_q_.view(), T, QD, D, false, exact_rows);
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_wk, ws_gdp_k_.view(), T, KD, D, false, exact_rows);
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_wv, ws_gdp_v_.view(), T, VD, D, false, exact_rows);
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_wo_gate, ws_gdp_gate_.view(), T, OD, D, false, exact_rows);
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_decay, ws_gdp_dec_.view(), T, NH, D, false, exact_rows);
            kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_beta, ws_gdp_beta_.view(), T, NH * HR, D, false, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.pack_qkv_bf16(st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                   ws_gdp_qkv_.view(), T, QD, KD, VD);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.gdp_conv1d_silu_split(st, ws_gdp_qkv_.view(), bw.gdp_q_conv, bw.gdp_k_conv, bw.gdp_v_conv,
                                           ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                           pool_->gdp_conv_layer(sp.mixer_ordinal),
                                           pool_->gdp_conv_record_stride_elems(),
                                           desc_cu_seqlens_.view(), desc_seq_state_in_.view(),
                                           desc_tok_state_out_.view(),
                                           T, num_seqs, QD, KD, VD, cfg_.gdp_conv_kernel);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.gdp_householder_step(st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                          ws_gdp_dec_.view(), ws_gdp_beta_.view(), bw.gdp_a_log, bw.gdp_dt_bias,
                                          pool_->gdp_state_layer(sp.mixer_ordinal),
                                          pool_->gdp_state_record_stride_floats(),
                                          desc_cu_seqlens_.view(), desc_seq_state_in_.view(),
                                          desc_tok_state_out_.view(), ws_gdp_o_.view(),
                                          T, num_seqs, NH, HR, cfg_.l2_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.gdp_gated_rmsnorm(st, ws_gdp_o_.view(), ws_gdp_gate_.view(), bw.gdp_o_norm,
                                       ws_gdp_o_.view(), T, NH, cfg_.gdp_v_head_dim,
                                       bw.gdp_o_norm_per_channel, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.bf16_linear(st, ws_gdp_o_.view(), bw.gdp_wo, ws_mix_out_.view(), T, D, OD, false, exact_rows);
        } else {
            encode_dsa_block(bw, sp.mixer_ordinal, ws_x_norm_.view(), ws_mix_out_.view(), T, max_ctx, exact_rows);
        }
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        // Mixer wide-residual write
        kernels_.wide_write(st, ws_streams_.view(), ws_mix_out_.view(), BufferView{},
                            bw.attn_wr.write_logit, bw.attn_wr.retention_logit, cfg_.max_forget, T, S, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        // FFN: None | Dense | Shortcut Latent MoE
        if (sp.is_dense()) {
            const uint32_t H = cfg_.hidden_dim;
            kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.ffn_wr.read_logit, bw.ffn_norm,
                                       ws_ffn_norm_.view(), T, S, D, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.bf16_linear(st, ws_ffn_norm_.view(), bw.dense_w1, ws_ffn_h_.view(), T, H, D, false, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.clamped_relu2_bf16(st, ws_ffn_h_.view(), ws_ffn_h_.view(), T * H, cfg_.tanh_clamp_scale);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.bf16_linear(st, ws_ffn_h_.view(), bw.dense_w2, ws_routed_out_.view(), T, D, H, false, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.wide_write(st, ws_streams_.view(), ws_routed_out_.view(), BufferView{},
                                bw.ffn_wr.write_logit, bw.ffn_wr.retention_logit, cfg_.max_forget, T, S, D);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (sp.is_moe()) {
            kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.ffn_wr.read_logit, bw.ffn_norm,
                                       ws_ffn_norm_.view(), T, S, D, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            encode_shortcut_moe(bw, ws_sc_norm_.view(), ws_ffn_norm_.view(),
                                ws_routed_out_.view(), ws_shared_out_.view(), T, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.wide_write(st, ws_streams_.view(), ws_routed_out_.view(), ws_shared_out_.view(),
                                bw.ffn_wr.write_logit, bw.ffn_wr.retention_logit, cfg_.max_forget, T, S, D);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    }

    // Final readout + RMSNorm -> ws_h_final_ [T, D]
    kernels_.wide_read_rmsnorm(st, ws_streams_.view(), weights_->readout_logit, weights_->final_norm,
                               ws_h_final_.view(), T, S, D, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    if (R_logits > 0) {
        kernels_.gather_rows_bf16(st, ws_h_final_.view(), T, BufferView{}, 0u,
                                  desc_src_code_.view(), ws_logit_in_.view(), R_logits, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        // LM head: always exact rows-exact GEMV when force_rows_exact or R_logits <= 4
        kernels_.bf16_linear(st, ws_logit_in_.view(), weights_->output, ws_logits_.view(),
                             R_logits, cfg_.vocab_size, D, /*out_f32=*/true,
                             exact_rows || (R_logits <= kExactMaxRows));
        if (greedy_only) {
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.argmax_f32(st, ws_logits_.view(), ws_argmax_.view(), R_logits, cfg_.vocab_size);
        }
    }

    uint64_t ev = 0;
    NCG_TRY(st.commit(&ev));
    NCG_TRY(st.wait_event(ev));

    // Commit non-verify sequence lengths (verify sequences commit via accept_spec)
    for (const NcSeqInput& s : seqs) {
        if (!s.verify && !s.tokens.empty()) {
            pool_->commit_tokens(s.slot, pool_->seq_len(s.slot) + static_cast<uint32_t>(s.tokens.size()));
        }
    }

    last_trunk_rows_ = T;
    last_logit_rows_ = R_logits;
    out->num_tokens     = T;
    out->num_logit_rows = R_logits;
    out->rows           = std::move(logit_rows);
    return Status::Ok();
}

Status NemoChonkGraph::mtp_forward(std::span<const NcMtpSeq> seqs, std::span<int32_t> out_drafts) {
    if (!mtp_enabled_ || !weights_->mtp.valid) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkGraph::mtp_forward: MTP disabled");
    }
    if (seqs.empty()) return Status::Ok();

    auto* p_tok_ids  = static_cast<int32_t*>(desc_tok_ids_.host_ptr);
    auto* p_tok_pos  = static_cast<int32_t*>(desc_tok_pos_.host_ptr);
    auto* p_tok_slot = static_cast<int32_t*>(desc_tok_slot_.host_ptr);
    auto* p_h_code   = static_cast<int32_t*>(desc_src_code_.host_ptr);

    uint32_t T = 0;
    uint32_t max_ctx = 0;
    std::vector<uint32_t> draft_rows;
    std::vector<uint32_t> next_prev_last(seqs.size(), 0u);

    for (uint32_t si = 0; si < static_cast<uint32_t>(seqs.size()); ++si) {
        const NcMtpSeq& s = seqs[si];
        if (s.tokens.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(s.tokens.size());
        if (T + n > max_tokens_) {
            return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: exceeds max_tokens");
        }
        NCG_TRY(pool_->ensure_capacity(s.slot, s.pos0 + n));
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t t = T + j;
            p_tok_ids[t]  = s.tokens[j];
            p_tok_pos[t]  = static_cast<int32_t>(s.pos0 + j);
            p_tok_slot[t] = static_cast<int32_t>(s.slot);
            if (s.h_row >= 0) {
                p_h_code[t] = s.h_row + static_cast<int32_t>(j);
            } else {
                const uint32_t prev_r = (s.prev_seq < mtp_prev_last_.size()) ? mtp_prev_last_[s.prev_seq] : 0u;
                p_h_code[t] = -static_cast<int32_t>(prev_r) - 1;
            }
        }
        next_prev_last[si] = T + n - 1u;
        if (s.want_draft) draft_rows.push_back(T + n - 1u);
        T += n;
        max_ctx = std::max(max_ctx, s.pos0 + n);
    }
    if (T == 0) return Status::Ok();
    if (out_drafts.size() < draft_rows.size()) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: out_drafts too small");
    }

    const uint32_t D = cfg_.dim;
    const uint32_t R_draft = static_cast<uint32_t>(draft_rows.size());
    if (R_draft > max_logits_rows_) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: exceeds max_logits_rows");
    }
    if (R_draft > 0) {
        auto* p_dc = static_cast<int32_t*>(desc_draft_code_.host_ptr);
        for (uint32_t i = 0; i < R_draft; ++i) p_dc[i] = static_cast<int32_t>(draft_rows[i]);
    }
    const bool exact_rows = ecfg_.strict_rows_exact || (T <= kExactMaxRows);
    const NcMtpWeights& mw = weights_->mtp;
    MetalCommandStream& st = *stream_;

    NCG_TRY(st.begin_frame());

    // en = rmsnorm(embed[tok], norm_e), hn = rmsnorm(h, norm_h)
    kernels_.embed_gather(st, desc_tok_ids_.view(), weights_->embed, ws_mtp_en_.view(), T, D, cfg_.vocab_size);
    kernels_.gather_rows_bf16(st, ws_h_final_.view(), last_trunk_rows_, ws_mtp_hnext_.view(), last_mtp_rows_,
                              desc_src_code_.view(), ws_mtp_hn_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.rmsnorm_bf16(st, ws_mtp_en_.view(), mw.norm_e, ws_mtp_en_.view(), T, D, cfg_.rms_norm_eps);
    kernels_.rmsnorm_bf16(st, ws_mtp_hn_.view(), mw.norm_h, ws_mtp_hn_.view(), T, D, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // x0 = [en | hn] @ mtp_linear^T
    kernels_.mtp_concat_bf16(st, ws_mtp_en_.view(), ws_mtp_hn_.view(), ws_mtp_cat_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.bf16_linear(st, ws_mtp_cat_.view(), mw.linear, ws_mtp_x0_.view(), T, D, 2u * D, false, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Single-stream DSA: h1 = x0 + DSA(rmsnorm(x0, att_norm))
    kernels_.rmsnorm_bf16(st, ws_mtp_x0_.view(), mw.blk.att_norm, ws_x_norm_.view(), T, D, cfg_.rms_norm_eps);
    kernels_.rmsnorm_bf16(st, ws_mtp_x0_.view(), mw.blk.shortcut_pre_norm, ws_sc_norm_.view(), T, D, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    encode_dsa_block(mw.blk, cfg_.num_dsa, ws_x_norm_.view(), ws_mix_out_.view(), T, max_ctx, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.add_bf16(st, ws_mtp_x0_.view(), ws_mix_out_.view(), ws_mtp_h1_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Single-stream Shortcut MoE: h2 = h1 + routed(sc_norm) + shared(rmsnorm(h1, ffn_norm))
    kernels_.rmsnorm_bf16(st, ws_mtp_h1_.view(), mw.blk.ffn_norm, ws_ffn_norm_.view(), T, D, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    encode_shortcut_moe(mw.blk, ws_sc_norm_.view(), ws_ffn_norm_.view(),
                        ws_routed_out_.view(), ws_shared_out_.view(), T, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.add3_bf16(st, ws_mtp_h1_.view(), ws_routed_out_.view(), ws_shared_out_.view(), ws_mtp_h2_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // h_next = rmsnorm(h2, mtp_norm)
    kernels_.rmsnorm_bf16(st, ws_mtp_h2_.view(), mw.norm, ws_mtp_hnext_.view(), T, D, cfg_.rms_norm_eps);

    // Fused draft logits & greedy argmax in the same command buffer (1 GPU sync per MTP step)
    if (R_draft > 0) {
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        kernels_.gather_rows_bf16(st, ws_mtp_hnext_.view(), T, BufferView{}, 0u,
                                  desc_draft_code_.view(), ws_logit_in_.view(), R_draft, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        kernels_.bf16_linear(st, ws_logit_in_.view(), weights_->output, ws_logits_.view(),
                             R_draft, cfg_.vocab_size, D, /*out_f32=*/true, true);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        kernels_.argmax_f32(st, ws_logits_.view(), ws_argmax_.view(), R_draft, cfg_.vocab_size);
    }

    uint64_t ev = 0;
    NCG_TRY(st.commit(&ev));
    NCG_TRY(st.wait_event(ev));

    if (R_draft > 0) {
        const auto* ids = static_cast<const int32_t*>(ws_argmax_.host_ptr);
        for (uint32_t i = 0; i < R_draft; ++i) out_drafts[i] = ids[i];
    }

    last_mtp_rows_ = T;
    mtp_prev_last_ = std::move(next_prev_last);
    return Status::Ok();
}

const float* NemoChonkGraph::logits_row_ptr(uint32_t row) const noexcept {
    if (row >= last_logit_rows_ || ws_logits_.host_ptr == nullptr) return nullptr;
    return static_cast<const float*>(ws_logits_.host_ptr) + static_cast<size_t>(row) * cfg_.vocab_size;
}

const int32_t* NemoChonkGraph::greedy_ids_ptr() const noexcept {
    return static_cast<const int32_t*>(ws_argmax_.host_ptr);
}

// =========================================================================================================
// NemoChonkEngine (continuous-batching GPU worker thread)
// =========================================================================================================
struct PendingReq {
    GenerationRequest req;
    TokenCallback     cb;
};

struct PlpJob {
    const std::vector<int32_t>* tokens = nullptr;
    uint32_t                    top_k  = 20;
    PromptLogprobsResult*       out    = nullptr;
    std::promise<Status>        done;
};

struct ActiveSeq {
    bool              active      = false;
    uint32_t          slot        = 0;
    uint64_t          order       = 0;
    GenerationRequest req;
    TokenCallback     cb;
    bool              prefilling  = true;
    uint32_t          prefill_pos = 0;
    uint32_t          completion  = 0;
    int32_t           anchor      = 0;
    std::array<int32_t, 1u + kMaxMtpDepth> vin{};
    uint32_t          ndraft      = 0;
    uint64_t          rng         = 0;
    bool              first_done  = false;
    RequestMetrics    m{};
    Clock::time_point t_admit{};
    Clock::time_point t_first{};
};

struct NemoChonkEngine::Impl {
    EngineConfig                    ecfg;
    BundleInfo                      binfo;
    std::unique_ptr<NemoChonkGraph> graph;
    std::vector<int32_t>            eos_ids;
    uint32_t                        spec_k = 0;
    std::atomic<bool>               runtime_spec{false};
    std::atomic<bool>               ready{false};

    mutable std::mutex              life_mu;
    mutable std::mutex              mu;
    std::mutex                      gpu_mu;
    std::condition_variable         cv;
    bool                            running  = false;
    bool                            stop_req = false;
    std::thread                     worker;

    std::deque<PendingReq>              queue;
    std::deque<std::shared_ptr<PlpJob>> plp_jobs;
    std::vector<ActiveSeq>              seqs;
    std::vector<SlotStatus>             slot_view;
    uint64_t                            next_order = 1;
    std::atomic<uint64_t>               next_id{1};

    ServerInfo server_info{};

    // Prometheus counters
    std::atomic<uint64_t> active_cnt{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> gen_tokens_total{0};
    std::atomic<uint64_t> spec_draft_tokens{0};
    std::atomic<uint64_t> spec_accepted{0};
    std::atomic<uint64_t> spec_drafts{0};
    std::atomic<uint64_t> kv_pages_total{0};
    std::atomic<uint64_t> kv_pages_free{0};
    std::atomic<uint64_t> gpu_step_ns{0};
    std::atomic<uint64_t> gpu_steps{0};

    bool cancelled(const ActiveSeq& s) const noexcept {
        return s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed);
    }

    bool is_stop(const ActiveSeq& s, int32_t tok) const noexcept {
        if (!s.req.sampling.ignore_eos && s.completion >= s.req.sampling.min_tokens) {
            for (int32_t e : eos_ids) {
                if (e == tok) return true;
            }
        }
        for (int32_t e : s.req.sampling.stop_token_ids) {
            if (e == tok) return true;
        }
        return false;
    }

    bool spec_greedy(const ActiveSeq& s) const noexcept {
        return spec_k > 0u && runtime_spec.load(std::memory_order_relaxed) &&
               !(s.req.sampling.temperature > 0.0f) && s.req.sampling.logit_bias.empty();
    }

    void publish_slots() {
        std::lock_guard<std::mutex> lk(mu);
        for (uint32_t i = 0; i < seqs.size(); ++i) {
            const ActiveSeq& s = seqs[i];
            SlotStatus& v = slot_view[i];
            v.id             = i;
            v.is_processing  = s.active;
            v.n_ctx          = ecfg.max_model_len;
            v.prompt_tokens  = s.active ? s.m.prompt_tokens : 0u;
            v.cached_tokens  = s.active ? s.m.cached_tokens : 0u;
            v.decoded_tokens = s.active ? s.completion : 0u;
        }
        kv_pages_free.store(graph->state_pool().free_pages(), std::memory_order_relaxed);
    }

    void finish_seq(ActiveSeq& s, FinishReason r, const int32_t* toks, uint32_t n, const std::string& err) {
        TokenStreamEvent ev;
        if (toks != nullptr && n > 0) ev.token_ids.assign(toks, toks + n);
        ev.finish_reason      = r;
        ev.error_message      = err;
        s.m.completion_tokens = s.completion;
        if (s.first_done) s.m.decode_ms = ms_since(s.t_first);
        else s.m.prompt_ms = ms_since(s.t_admit);
        ev.metrics = s.m;
        TokenCallback cb = std::move(s.cb);

        s.active = false;
        s.req    = GenerationRequest{};
        active_cnt.fetch_sub(1u, std::memory_order_release);
        graph->state_pool().free_slot(s.slot);
        publish_slots();
        if (cb) cb(ev);
    }

    void accept_token(ActiveSeq& s, int32_t tok, uint32_t committed_len = ~0u) {
        if (!s.first_done) {
            s.first_done  = true;
            s.t_first     = Clock::now();
            s.m.prompt_ms = std::chrono::duration<double, std::milli>(s.t_first - s.t_admit).count();
        }
        if (is_stop(s, tok)) {
            finish_seq(s, FinishReason::Stop, nullptr, 0u, "");
            return;
        }
        ++s.completion;
        gen_tokens_total.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t ctx_len = (committed_len != ~0u) ? committed_len : graph->state_pool().seq_len(s.slot);
        if (s.completion >= s.req.sampling.max_tokens || ctx_len + 1u >= ecfg.max_model_len) {
            finish_seq(s, FinishReason::Length, &tok, 1u, "");
            return;
        }
        s.anchor = tok;
        if (s.cb) {
            TokenStreamEvent ev;
            ev.token_ids.push_back(tok);
            s.cb(ev);
        }
    }

    struct MtpJob {
        ActiveSeq*           s     = nullptr;
        uint32_t             pos0  = 0;
        std::vector<int32_t> toks;
        int32_t              h_row = 0;
        bool                 want  = true;
    };

    void run_mtp(std::vector<MtpJob>& jobs) {
        if (jobs.empty() || spec_k == 0u || !runtime_spec.load(std::memory_order_relaxed)) return;
        std::vector<NcMtpSeq> req(jobs.size());
        uint32_t n_want = 0;
        for (size_t i = 0; i < jobs.size(); ++i) {
            req[i].slot       = jobs[i].s->slot;
            req[i].pos0       = jobs[i].pos0;
            req[i].tokens     = jobs[i].toks;
            req[i].h_row      = jobs[i].h_row;
            req[i].want_draft = jobs[i].want;
            if (jobs[i].want) ++n_want;
        }
        std::vector<int32_t> drafts(n_want, 0);
        Status st = graph->mtp_forward(req, drafts);
        if (!st.ok()) {
            for (auto& j : jobs) j.s->ndraft = 0;
            return;
        }

        std::vector<ActiveSeq*> live;
        std::vector<uint32_t>   prev_idx;
        std::vector<uint32_t>   last_pos;
        uint32_t di = 0;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (!jobs[i].want) continue;
            ActiveSeq* s = jobs[i].s;
            s->vin[1]  = drafts[di++];
            s->ndraft  = 1u;
            live.push_back(s);
            prev_idx.push_back(static_cast<uint32_t>(i));
            last_pos.push_back(jobs[i].pos0 + static_cast<uint32_t>(jobs[i].toks.size()) - 1u);
        }

        for (uint32_t depth = 1u; depth < spec_k && !live.empty(); ++depth) {
            std::vector<int32_t>    one_tok(live.size(), 0);
            std::vector<NcMtpSeq>   creq;
            std::vector<ActiveSeq*> nlive;
            std::vector<uint32_t>   nprev;
            std::vector<uint32_t>   npos;
            for (size_t i = 0; i < live.size(); ++i) {
                const uint32_t p = last_pos[i] + 1u;
                if (p + 2u >= ecfg.max_model_len) continue;
                one_tok[i] = live[i]->vin[depth];
                NcMtpSeq ms{};
                ms.slot       = live[i]->slot;
                ms.pos0       = p;
                ms.tokens     = std::span<const int32_t>(&one_tok[i], 1u);
                ms.h_row      = -1;
                ms.prev_seq   = prev_idx[i];
                ms.want_draft = true;
                nprev.push_back(static_cast<uint32_t>(creq.size()));
                creq.push_back(ms);
                nlive.push_back(live[i]);
                npos.push_back(p);
            }
            if (creq.empty()) break;
            std::vector<int32_t> cd(creq.size(), 0);
            st = graph->mtp_forward(creq, cd);
            if (!st.ok()) break;
            for (size_t i = 0; i < nlive.size(); ++i) {
                nlive[i]->vin[1u + depth] = cd[i];
                nlive[i]->ndraft          = depth + 1u;
            }
            live     = std::move(nlive);
            prev_idx = std::move(nprev);
            last_pos = std::move(npos);
        }
    }

    Status run_plp(const std::vector<int32_t>& tokens, uint32_t top_k, PromptLogprobsResult* out) {
        const auto t0 = Clock::now();
        uint32_t slot = 0;
        NCG_TRY(graph->state_pool().acquire_any_slot(&slot));
        struct Guard {
            NcStatePool& p;
            uint32_t s;
            ~Guard() { p.free_slot(s); }
        } guard{graph->state_pool(), slot};

        const uint32_t n = static_cast<uint32_t>(tokens.size());
        out->prompt_token_ids = tokens;
        out->rows.clear();
        out->rows.resize(n);
        const uint32_t chunk = std::min(graph->max_tokens(), graph->max_logits_rows());
        uint32_t pos = 0;
        while (pos < n) {
            const uint32_t cn = std::min(chunk, n - pos);
            NcSeqInput in{};
            in.slot       = slot;
            in.tokens     = std::span<const int32_t>(tokens.data() + pos, cn);
            in.all_logits = true;
            NcForwardResult res;
            NCG_TRY(graph->forward(std::span<const NcSeqInput>(&in, 1u), false, ecfg.strict_rows_exact, &res));
            for (uint32_t j = 0; j < cn; ++j) {
                const uint32_t next_idx = pos + j + 1u;
                if (next_idx < n) {
                    const float* lg = graph->logits_row_ptr(j);
                    append_logprob_entries(lg, graph->vocab_size(), top_k, tokens[next_idx], &out->rows[next_idx]);
                }
            }
            pos += cn;
        }
        out->eval_ms = ms_since(t0);
        return Status::Ok();
    }

    void step_once() {
        // 1. Drain cancellations & admit waiting requests
        {
            std::lock_guard<std::mutex> lk(mu);
            while (!queue.empty()) {
                uint32_t slot = 0;
                if (!graph->state_pool().acquire_any_slot(&slot).ok()) break;
                PendingReq pr = std::move(queue.front());
                queue.pop_front();
                ActiveSeq& s = seqs[slot];
                s            = ActiveSeq{};
                s.active     = true;
                s.slot       = slot;
                s.order      = next_order++;
                s.req        = std::move(pr.req);
                s.cb         = std::move(pr.cb);
                s.t_admit    = Clock::now();
                s.m.prompt_tokens = static_cast<uint32_t>(s.req.prompt_tokens.size());
                s.rng        = s.req.sampling.has_seed ? s.req.sampling.seed : (s.req.request_id ^ 0xC0FFEEULL);
                active_cnt.fetch_add(1u, std::memory_order_relaxed);
                prompt_tokens_total.fetch_add(s.req.prompt_tokens.size(), std::memory_order_relaxed);
            }
        }

        for (ActiveSeq& s : seqs) {
            if (s.active && cancelled(s)) {
                finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "cancelled");
            }
        }

        // 2. Decode / verify step over all decoding slots (ALWAYS rows-exact!)
        std::vector<ActiveSeq*> dec_who;
        std::vector<NcSeqInput> dec_in;
        std::vector<uint32_t>   dec_base_len;
        bool                    all_greedy = true;

        for (ActiveSeq& s : seqs) {
            if (!s.active || s.prefilling) continue;
            const bool do_spec = spec_greedy(s) && s.ndraft > 0u;
            const uint32_t base_len = graph->state_pool().seq_len(s.slot);
            if (do_spec && base_len + 1u + s.ndraft <= ecfg.max_model_len) {
                s.vin[0] = s.anchor;
                NcSeqInput in{};
                in.slot       = s.slot;
                in.tokens     = std::span<const int32_t>(s.vin.data(), 1u + s.ndraft);
                in.all_logits = true;
                in.verify     = true;
                dec_who.push_back(&s);
                dec_in.push_back(in);
                dec_base_len.push_back(base_len);
            } else {
                s.vin[0] = s.anchor;
                s.ndraft = 0;
                NcSeqInput in{};
                in.slot        = s.slot;
                in.tokens      = std::span<const int32_t>(s.vin.data(), 1u);
                in.want_logits = true;
                in.verify      = false;
                dec_who.push_back(&s);
                dec_in.push_back(in);
                dec_base_len.push_back(base_len);
                if (s.req.sampling.temperature > 0.0f || !s.req.sampling.logit_bias.empty()) {
                    all_greedy = false;
                }
            }
        }

        if (!dec_who.empty()) {
            const auto t0 = Clock::now();
            NcForwardResult res;
            Status st = graph->forward(dec_in, all_greedy, /*force_rows_exact=*/true, &res);
            gpu_step_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                std::memory_order_relaxed);
            gpu_steps.fetch_add(1u, std::memory_order_relaxed);

            if (!st.ok()) {
                for (ActiveSeq* s : dec_who) {
                    if (s->active) finish_seq(*s, FinishReason::Error, nullptr, 0u, st.message);
                }
            } else {
                std::vector<MtpJob> mtp_jobs;
                uint32_t row_cursor = 0;
                uint32_t h_cursor   = 0;

                for (size_t i = 0; i < dec_who.size(); ++i) {
                    ActiveSeq& s = *dec_who[i];
                    const uint32_t n_in = static_cast<uint32_t>(dec_in[i].tokens.size());
                    if (dec_in[i].verify) {
                        const int32_t* gids = graph->greedy_ids_ptr();
                        const uint32_t K    = s.ndraft;
                        uint32_t accepted   = 1u;  // anchor always emits g_0
                        std::vector<int32_t> emitted;
                        emitted.reserve(1u + K);
                        for (uint32_t j = 0; j < 1u + K; ++j) {
                            const int32_t tok = all_greedy
                                                    ? gids[row_cursor + j]
                                                    : sample_logits_host(graph->logits_row_ptr(row_cursor + j),
                                                                         graph->vocab_size(), s.req.sampling, &s.rng);
                            emitted.push_back(tok);
                            if (j < K && tok == s.vin[1u + j]) {
                                ++accepted;
                            } else {
                                break;
                            }
                        }
                        spec_drafts.fetch_add(1u, std::memory_order_relaxed);
                        spec_draft_tokens.fetch_add(K, std::memory_order_relaxed);
                        spec_accepted.fetch_add(accepted - 1u, std::memory_order_relaxed);
                        s.m.spec_steps    += 1u;
                        s.m.spec_proposed += K;
                        s.m.spec_accepted += (accepted - 1u);
                        graph->accept_spec(s.slot, dec_base_len[i] + accepted, accepted);
                        s.ndraft = 0;

                        for (uint32_t j = 0; j < accepted && s.active; ++j) {
                            accept_token(s, emitted[j], dec_base_len[i] + j + 1u);
                        }
                        if (s.active && spec_greedy(s)) {
                            MtpJob mj{};
                            mj.s     = &s;
                            mj.pos0  = dec_base_len[i];
                            mj.toks  = std::move(emitted);
                            mj.h_row = static_cast<int32_t>(h_cursor);
                            mj.want  = true;
                            mtp_jobs.push_back(std::move(mj));
                        }
                    } else {
                        const int32_t tok = all_greedy
                                                ? graph->greedy_ids_ptr()[row_cursor]
                                                : sample_logits_host(graph->logits_row_ptr(row_cursor),
                                                                     graph->vocab_size(), s.req.sampling, &s.rng);
                        accept_token(s, tok, dec_base_len[i] + 1u);
                        if (s.active && spec_greedy(s)) {
                            MtpJob mj{};
                            mj.s     = &s;
                            mj.pos0  = dec_base_len[i];
                            mj.toks  = {tok};
                            mj.h_row = static_cast<int32_t>(h_cursor);
                            mj.want  = true;
                            mtp_jobs.push_back(std::move(mj));
                        }
                    }
                    row_cursor += n_in;
                    h_cursor   += n_in;
                }
                if (!mtp_jobs.empty()) run_mtp(mtp_jobs);
            }
            publish_slots();
        }

        // 3. At most one chunked-prefill step (oldest prefilling slot)
        ActiveSeq* pf = nullptr;
        for (ActiveSeq& s : seqs) {
            if (s.active && s.prefilling && (pf == nullptr || s.order < pf->order)) {
                pf = &s;
            }
        }
        if (pf != nullptr) {
            const uint32_t plen  = static_cast<uint32_t>(pf->req.prompt_tokens.size());
            const uint32_t rem   = plen - pf->prefill_pos;
            const uint32_t chunk = std::min(rem, graph->max_tokens());
            const bool     last  = (pf->prefill_pos + chunk == plen);
            const uint32_t pos0  = pf->prefill_pos;

            NcSeqInput in{};
            in.slot        = pf->slot;
            in.tokens      = std::span<const int32_t>(pf->req.prompt_tokens.data() + pos0, chunk);
            in.want_logits = last;
            const bool greedy_pf = last && !(pf->req.sampling.temperature > 0.0f) && pf->req.sampling.logit_bias.empty();

            const auto t0 = Clock::now();
            NcForwardResult res;
            Status st = graph->forward(std::span<const NcSeqInput>(&in, 1u), greedy_pf,
                                       ecfg.strict_rows_exact, &res);
            gpu_step_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                std::memory_order_relaxed);
            gpu_steps.fetch_add(1u, std::memory_order_relaxed);

            if (!st.ok()) {
                finish_seq(*pf, FinishReason::Error, nullptr, 0u, st.message);
            } else {
                pf->prefill_pos += chunk;
                int32_t first_tok = 0;
                if (last) {
                    pf->prefilling = false;
                    first_tok = greedy_pf
                                    ? graph->greedy_ids_ptr()[0]
                                    : sample_logits_host(graph->logits_row_ptr(0), graph->vocab_size(),
                                                         pf->req.sampling, &pf->rng);
                    accept_token(*pf, first_tok, plen);
                }

                // MTP catch-up on prefill chunk (shifted tokens: prompt[pos0+1 .. pos0+chunk-1], plus first_tok on last)
                if (pf->active && spec_greedy(*pf)) {
                    MtpJob mj{};
                    mj.s     = pf;
                    mj.pos0  = pos0;
                    mj.h_row = 0;
                    mj.want  = last;
                    mj.toks.reserve(chunk);
                    for (uint32_t j = 0; j < chunk; ++j) {
                        const uint32_t nxt = pos0 + j + 1u;
                        if (nxt < plen) {
                            mj.toks.push_back(pf->req.prompt_tokens[nxt]);
                        } else if (last) {
                            mj.toks.push_back(first_tok);
                        }
                    }
                    if (!mj.toks.empty()) {
                        std::vector<MtpJob> jobs;
                        jobs.push_back(std::move(mj));
                        run_mtp(jobs);
                    }
                }
            }
            publish_slots();
        }
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<PlpJob> plp;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return stop_req || !queue.empty() || !plp_jobs.empty() ||
                           active_cnt.load(std::memory_order_relaxed) > 0u;
                });
                if (stop_req) return;
                if (!plp_jobs.empty()) {
                    plp = std::move(plp_jobs.front());
                    plp_jobs.pop_front();
                }
            }
            std::lock_guard<std::mutex> g(gpu_mu);
            if (plp) {
                plp->done.set_value(run_plp(*plp->tokens, plp->top_k, plp->out));
            } else {
                step_once();
            }
        }
    }
};

Status NemoChonkEngine::create(const EngineConfig& cfg,
                               const BundleInfo& info,
                               std::unique_ptr<NemoChonkEngine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NemoChonkEngine::create: null out");
    if (cfg.spec.mode != SpecMode::Off && cfg.spec.mode != SpecMode::Mtp) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkEngine supports --spec off | mtp");
    }

    std::unique_ptr<NemoChonkEngine> e(new NemoChonkEngine());
    e->impl_ = std::make_unique<Impl>();
    Impl& m = *e->impl_;
    m.ecfg  = cfg;
    m.binfo = info;
    NCG_TRY(NemoChonkGraph::create(cfg, info, &m.graph));

    m.spec_k = m.graph->mtp_enabled() ? m.graph->mtp_depth() : 0u;
    m.runtime_spec.store(m.spec_k > 0u, std::memory_order_relaxed);
    m.eos_ids = m.graph->config().stop_ids;
    if (m.eos_ids.empty()) m.eos_ids.push_back(kTokEos);

    const uint32_t nslots = m.graph->state_pool().num_slots();
    m.seqs.resize(nslots);
    m.slot_view.resize(nslots);
    m.kv_pages_total.store(m.graph->state_pool().num_pages(), std::memory_order_relaxed);
    m.kv_pages_free.store(m.graph->state_pool().free_pages(), std::memory_order_relaxed);

    m.server_info.model_id              = cfg.served_model_name.empty() ? "nemochonk-nano-95b-a7b" : cfg.served_model_name;
    m.server_info.model_root            = cfg.model_path;
    m.server_info.system_fingerprint    = "dynamo-nemochonk-metal4";
    m.server_info.weight_tier           = "bf16+mxfp4";
    m.server_info.draft_tier            = m.spec_k > 0u ? "mtp" : "none";
    m.server_info.kv_dtype              = "bf16";
    m.server_info.spec_mode             = m.spec_k > 0u ? "mtp" : "off";
    m.server_info.model_family          = "nemochonk";
    m.server_info.bundle_format_version = info.format_version;
    m.server_info.max_model_len         = cfg.max_model_len;
    m.server_info.max_num_seqs          = nslots;
    m.server_info.prefill_chunk         = m.graph->max_tokens();
    m.server_info.busy_chunk            = m.graph->max_tokens();
    m.server_info.spec_max_k            = m.spec_k;
    m.server_info.ssd_cache_on          = false;

    m.publish_slots();
    m.ready.store(true, std::memory_order_release);
    *out = std::move(e);
    return Status::Ok();
}

NemoChonkEngine::~NemoChonkEngine() {
    stop();
}

Status NemoChonkEngine::start() {
    std::lock_guard<std::mutex> life(impl_->life_mu);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->running) return Status::Ok();
        impl_->stop_req = false;
        impl_->running  = true;
    }
    impl_->worker = std::thread(&Impl::worker_loop, impl_.get());
    return Status::Ok();
}

void NemoChonkEngine::stop() {
    if (!impl_) return;
    std::lock_guard<std::mutex> life(impl_->life_mu);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->running) return;
        impl_->stop_req = true;
    }
    impl_->cv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
    std::deque<PendingReq>              queued;
    std::deque<std::shared_ptr<PlpJob>> jobs;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        queued.swap(impl_->queue);
        jobs.swap(impl_->plp_jobs);
        impl_->running = false;
    }
    {
        std::lock_guard<std::mutex> g(impl_->gpu_mu);
        for (ActiveSeq& s : impl_->seqs) {
            if (s.active) impl_->finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "engine stopped");
        }
    }
    for (auto& pr : queued) {
        if (pr.cb) {
            TokenStreamEvent ev;
            ev.finish_reason = FinishReason::Cancelled;
            ev.error_message = "engine stopped";
            ev.metrics.prompt_tokens = static_cast<uint32_t>(pr.req.prompt_tokens.size());
            pr.cb(ev);
        }
    }
    for (auto& j : jobs) j->done.set_value(Status::Err(ErrorCode::Cancelled, "Engine stopped"));
}

bool NemoChonkEngine::is_ready() const noexcept {
    return impl_ && impl_->ready.load(std::memory_order_acquire);
}

Status NemoChonkEngine::submit(GenerationRequest req, TokenCallback on_event) {
    if (!is_ready()) return Status::Err(ErrorCode::Busy, "NemoChonkEngine not ready");
    if (req.prompt_tokens.empty()) return Status::Err(ErrorCode::InvalidArgument, "prompt_tokens cannot be empty");
    if (req.prompt_tokens.size() >= impl_->ecfg.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "prompt_tokens exceeds max_model_len");
    }
    const uint32_t V = impl_->graph->vocab_size();
    for (int32_t t : req.prompt_tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= V) {
            return Status::Err(ErrorCode::InvalidArgument, "prompt token id out of vocab range");
        }
    }
    if (req.request_id == 0) req.request_id = impl_->next_id.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(PendingReq{std::move(req), std::move(on_event)});
    }
    impl_->cv.notify_one();
    return Status::Ok();
}

Status NemoChonkEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                             uint32_t top_k,
                                             PromptLogprobsResult* out) {
    if (!is_ready()) return Status::Err(ErrorCode::Busy, "NemoChonkEngine not ready");
    if (out == nullptr || prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: invalid args");
    }
    std::shared_ptr<PlpJob> job;
    std::future<Status>     fut;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->running && !impl_->stop_req) {
            job         = std::make_shared<PlpJob>();
            job->tokens = &prompt_tokens;
            job->top_k  = top_k;
            job->out    = out;
            fut         = job->done.get_future();
            impl_->plp_jobs.push_back(job);
        }
    }
    if (job) {
        impl_->cv.notify_one();
        return fut.get();
    }
    std::lock_guard<std::mutex> g(impl_->gpu_mu);
    return impl_->run_plp(prompt_tokens, top_k, out);
}

Status NemoChonkEngine::set_runtime_ab_flags(bool spec_enabled, bool /*head_screen*/, float /*cut*/) {
    impl_->runtime_spec.store(spec_enabled && impl_->spec_k > 0u, std::memory_order_relaxed);
    return Status::Ok();
}

PrometheusSnapshot NemoChonkEngine::metrics_snapshot() const {
    PrometheusSnapshot s{};
    s.requests_running = impl_->active_cnt.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        s.requests_waiting = impl_->queue.size();
    }
    s.prompt_tokens_total     = impl_->prompt_tokens_total.load(std::memory_order_relaxed);
    s.generation_tokens_total = impl_->gen_tokens_total.load(std::memory_order_relaxed);
    s.spec_enabled            = impl_->runtime_spec.load(std::memory_order_relaxed);
    if (s.spec_enabled) {
        s.spec_draft_tokens_total = impl_->spec_draft_tokens.load(std::memory_order_relaxed);
        s.spec_accepted_total     = impl_->spec_accepted.load(std::memory_order_relaxed);
        s.spec_drafts_total       = impl_->spec_drafts.load(std::memory_order_relaxed);
    }
    const uint64_t total  = impl_->kv_pages_total.load(std::memory_order_relaxed);
    const uint64_t freep  = impl_->kv_pages_free.load(std::memory_order_relaxed);
    s.kv_pages_total      = total;
    s.kv_pages_used       = total >= freep ? total - freep : 0u;
    s.gpu_step_seconds_sum = double(impl_->gpu_step_ns.load(std::memory_order_relaxed)) * 1e-9;
    s.gpu_step_count       = impl_->gpu_steps.load(std::memory_order_relaxed);
    return s;
}

std::vector<SlotStatus> NemoChonkEngine::slots_status() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->slot_view;
}

ServerInfo NemoChonkEngine::server_info() const {
    return impl_->server_info;
}

Status create_nemochonk_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) {
    std::unique_ptr<NemoChonkEngine> e;
    Status st = NemoChonkEngine::create(cfg, info, &e);
    if (!st.ok()) return st;
    *out = std::move(e);
    return Status::Ok();
}

} // namespace dynamo::nemochonk

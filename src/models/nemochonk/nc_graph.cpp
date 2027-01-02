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
#include "nc_trainfree.hpp"

#include "armature/hash.hpp"
#include "armature/recurrent_cache.hpp"
#include "armature/spec_sampling.hpp"
#include "cache/serving_guards.hpp"
#include "cache/spec_host_sampling.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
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

Hash256 compute_nc_cache_fingerprint(const EngineConfig& cfg,
                                     const BundleInfo& info,
                                     uint32_t page_tokens,
                                     bool mtp_enabled,
                                     const NcW7Flags& w7) noexcept {
    armature::hash::Blake3Hasher h;
    h.update(std::string_view("dynamo.nemochonk.recurrent_prefix.v1"));
    h.update_u32(static_cast<uint32_t>(info.family));
    h.update_u32(info.format_version);
    h.update_u32(info.weight_tier);
    h.update_u32(info.draft_tier);
    h.update_u32(info.flags);
    h.update(info.model_fp);
    h.update_u32(static_cast<uint32_t>(info.json_meta.size()));
    h.update(std::string_view(info.json_meta));
    h.update_u32(static_cast<uint32_t>(cfg.kv_dtype));
    h.update_u32(page_tokens);
    h.update_u32(mtp_enabled ? 1u : 0u);
    h.update_u32(cfg.strict_rows_exact ? 1u : 0u);
    h.update_u32(nc_prefill_nax_enabled() ? 1u : 0u);
    h.update_u32(nc_moe_nax_enabled() ? 1u : 0u);
    h.update_u32(w7.prefill_bits());
    return h.finalize();
}

void init_nc_chat_template(const EngineConfig& cfg,
                           std::unique_ptr<Tokenizer>* out_tok,
                           std::unique_ptr<ChatTemplateRenderer>* out_tmpl) {
    namespace fs = std::filesystem;
    std::unique_ptr<Tokenizer> tok;
    if (!cfg.tokenizer_dir.empty()) {
        (void)load_nemochonk_tokenizer(cfg.tokenizer_dir, &tok);
    }
    if (!tok && !cfg.model_path.empty()) {
        std::error_code ec;
        const fs::path base = fs::is_directory(cfg.model_path, ec) ? fs::path(cfg.model_path)
                                                                   : fs::path(cfg.model_path).parent_path();
        for (const char* rel : {".", "tokenizer", "NemoChonk-Nano-95B-A7B-Preview"}) {
            if (load_nemochonk_tokenizer((base / rel).string(), &tok).ok() && tok) break;
        }
    }
    if (!tok) {
        // Minimal Tekken v15 fallback preserving exact control token ranks (<s>=1, [SYSTEM_PROMPT]=17,
        // [/SYSTEM_PROMPT]=18, [AVAILABLE_TOOLS]=5, [/AVAILABLE_TOOLS]=6) when no tekken.json is on disk.
        static constexpr std::string_view kFallbackTekkenJson =
            R"({"config":{"pattern":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+","default_num_special_tokens":20,"default_vocab_size":21,"version":"v15"},"vocab":[{"rank":0,"token_bytes":"YQ=="}],"special_tokens":[{"rank":0,"token_str":"<unk>"},{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"},{"rank":3,"token_str":"[INST]"},{"rank":4,"token_str":"[/INST]"},{"rank":5,"token_str":"[AVAILABLE_TOOLS]"},{"rank":6,"token_str":"[/AVAILABLE_TOOLS]"},{"rank":7,"token_str":"[TOOL_RESULTS]"},{"rank":8,"token_str":"[/TOOL_RESULTS]"},{"rank":9,"token_str":"[TOOL_CALLS]"},{"rank":10,"token_str":"[IMG]"},{"rank":11,"token_str":"<pad>"},{"rank":14,"token_str":"[THINK]"},{"rank":15,"token_str":"[/THINK]"},{"rank":16,"token_str":"[ARGS]"},{"rank":17,"token_str":"[SYSTEM_PROMPT]"},{"rank":18,"token_str":"[/SYSTEM_PROMPT]"}]})";
        (void)load_nemochonk_tokenizer_from_json(kFallbackTekkenJson, &tok);
    }
    if (tok) {
        std::unique_ptr<ChatTemplateRenderer> tmpl;
        if (create_nemochonk_chat_template(*tok, &tmpl).ok() && tmpl) {
            *out_tok  = std::move(tok);
            *out_tmpl = std::move(tmpl);
        }
    }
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
    g->w7_ = NcW7Flags::from_env();
    g->prof_.enable(nc_profile_enabled());

    NCG_TRY(MetalDevice::create(&g->dev_));
    NCG_TRY(MetalCommandStream::create(*g->dev_, 24u, &g->stream_));
    NCG_TRY(g->kernels_.init(*g->dev_, cfg));

    BundleLoadOptions bopts{};
    bopts.wire_weights_on_start = cfg.wire_weights_on_start;
    bopts.prefault_unwired      = cfg.prefault_unwired;
    NCG_TRY(NcWeights::load(cfg.model_path, g->dev_.get(), bopts, g->cfg_, &g->weights_, g->w7_.trunk_fp8));

    const bool want_mtp = (cfg.spec.mode == SpecMode::Mtp || cfg.spec.mode == SpecMode::SuffixMtp);
    if (want_mtp && !g->weights_->mtp.valid) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkGraph: --spec mtp requested but bundle has no MTP tensors");
    }
    g->mtp_enabled_ = want_mtp && g->weights_->mtp.valid;
    if (g->mtp_enabled_) {
        const uint32_t cfg_k = cfg.spec.max_draft_k > 0 ? cfg.spec.max_draft_k : g->cfg_.mtp_depth;
        g->mtp_depth_ = std::clamp<uint32_t>(cfg_k, 1u, std::min(kMaxMtpDepth, g->cfg_.mtp_depth));
    }
    const bool want_suffix_only = (cfg.spec.mode == SpecMode::SuffixOnly);
    g->spec_depth_ = g->mtp_enabled_
        ? g->mtp_depth_
        : (want_suffix_only
               ? std::clamp<uint32_t>(cfg.spec.max_draft_k > 0 ? cfg.spec.max_draft_k : kMaxMtpDepth, 1u, kMaxMtpDepth)
               : 0u);

    const uint32_t max_slots     = std::clamp<uint32_t>(cfg.max_num_seqs, 1u, kMaxBatchSeqs);
    const uint32_t max_model_len = std::min<uint32_t>(cfg.max_model_len, g->cfg_.max_position_embeddings);
    const uint32_t page_tokens   = cfg.kv_page_tokens > 0 ? cfg.kv_page_tokens : 256u;
    g->prefill_base_    = std::max<uint32_t>(16u, std::min<uint32_t>(cfg.prefill_chunk, max_model_len));
    // Room for a templated prompt's short tail on top of a 4096-row chunk (unwired per-row scratch only).
    const bool tail128  = g->w7_.r2_tail128 && !cfg.strict_rows_exact && g->prefill_base_ >= kNcPrefillChunkDefault;
    g->max_tokens_      = tail128 ? std::min<uint32_t>(g->prefill_base_ + kNcPrefillTailRows, max_model_len)
                                  : g->prefill_base_;
    // Train-free chains may run deeper than MTP, on one sequence at a time. An explicit smaller draft cap wins.
    g->verify_depth_ = (g->w7_.r2_deep_morph && g->spec_depth_ == kMaxMtpDepth) ? kMaxTrainFreeDepth
                                                                                : g->spec_depth_;
    g->max_logits_rows_ =
        std::max<uint32_t>(64u, max_slots * (1u + g->spec_depth_) + (g->verify_depth_ - g->spec_depth_));
    g->moe_exact_rows_  = std::min<uint32_t>(g->max_tokens_, kNcMoeChunkRowsLegacy);
    g->moe_chunk_rows_  = g->moe_exact_rows_;
    if (g->w7_.moe_chunk) {
        // The MoE bucket must grow with the tail, or the tail rows cost a second expert sweep.
        const uint32_t chunk_cap = g->w7_.w9_moe_chunk4k
            ? kNcMoeChunkRowsW9 + (tail128 ? kNcPrefillTailRows : 0u)
            : kNcMoeChunkRowsW7;
        const uint32_t tile_m    = g->kernels_.moe_nax_tile_m(g->cfg_.expert_latent_dim, g->cfg_.expert_hidden_dim);
        g->moe_chunk_rows_ = std::min<uint32_t>(g->max_tokens_, chunk_cap);
        g->moe_win_tiles_  = nc_moe_window_tiles(kNcMoeInterWindowBytes, g->cfg_.expert_hidden_dim, tile_m);
    }
    g->idx_chunk_rows_  = std::min<uint32_t>(g->max_tokens_, 64u);
    g->idx_topk_rows_   = g->w7_.dsa_nax ? std::min<uint32_t>(g->max_tokens_, kNcDsaNaxChunkRows)
                                         : g->idx_chunk_rows_;
    g->idx_stride_      = max_model_len;

    NcPoolOptions popts{};
    popts.factor_tape         = g->w7_.factor_tape;
    popts.pages_for_two_slots = g->w7_.cow_snap;
    if (g->w7_.cow_snap && cfg.enable_prefix_cache && nc_prefix_cache_enabled()) {
        // Shared DSA pages already live in the pool budget; this bounds only the private GDP copies.
        popts.snapshot_ram_bytes = cfg.ram_cache_max_bytes / 2u;
    }
    NCG_TRY(NcStatePool::create(*g->dev_, g->cfg_, max_slots, max_model_len, page_tokens,
                                cfg.ram_cache_max_bytes, g->verify_depth_, &g->pool_, popts));
    NCG_TRY(g->alloc_workspace());
    const bool want_draft_int4 = g->w7_.trunk_fp8
        ? (g->w7_.w9_fp8_draft_head && !nc_env_flag_disabled("DYNAMO_NO_NC_W7_MTP_INT4_HEAD"))
        : g->w7_.mtp_int4;
    if (g->mtp_enabled_ && want_draft_int4) NCG_TRY(g->build_draft_head());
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
        if (w7_.w10_gdp_wy && cfg_.gdp_householder == 3u && cfg_.gdp_qk_head_dim == 128u &&
            cfg_.gdp_v_head_dim == 64u && T >= kNcGdpWyMinRows) {
            const uint64_t chunks = nc_gdp_wy_max_chunks(max_tokens_, kMaxBatchSeqs);
            NCG_TRY(dev_->alloc_unwired_shared(align256(chunks * cfg_.gdp_v_heads * NC_GDP_WY_REC_BYTES), &ws_gdp_wy_));
            NCG_TRY(alloc(chunks * 8u, &desc_gdp_wy_chunks_));
            NCG_TRY(alloc(uint64_t(kMaxBatchSeqs) * 16u, &desc_gdp_wy_seqs_));
        }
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
        NCG_TRY(alloc(uint64_t(idx_topk_rows_) * cfg_.index_topk * 4u, &ws_idx_topk_));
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
        const uint32_t moe_tm = kernels_.moe_nax_tile_m(cfg_.expert_latent_dim, cfg_.expert_hidden_dim);
        const uint64_t mbytes = std::max(
            nc_moe_workspace_bytes(moe_exact_rows_, cfg_.moe_topk, cfg_.expert_hidden_dim,
                                   cfg_.expert_latent_dim, cfg_.num_experts),
            nc_moe_workspace_bytes(moe_chunk_rows_, cfg_.moe_topk, cfg_.expert_hidden_dim,
                                   cfg_.expert_latent_dim, cfg_.num_experts, moe_win_tiles_, moe_tm));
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

    desc_chain0_      = std::max(max_tokens_, max_logits_rows_);
    desc_draft_meta0_ = desc_chain0_ + kMaxMtpDepth * kMaxBatchSeqs;
    const uint64_t desc_n = uint64_t(desc_draft_meta0_) + max_logits_rows_;
    NCG_TRY(alloc(desc_n * 4u, &desc_tok_ids_));
    NCG_TRY(alloc(desc_n * 4u, &desc_tok_pos_));
    NCG_TRY(alloc(desc_n * 4u, &desc_tok_slot_));
    NCG_TRY(alloc(T * 4u, &desc_tok_state_out_));
    NCG_TRY(alloc((uint64_t(kMaxBatchSeqs) + 1u) * 4u, &desc_cu_seqlens_));
    NCG_TRY(alloc(uint64_t(kMaxBatchSeqs) * 4u, &desc_seq_state_in_));
    NCG_TRY(alloc(desc_n * 4u, &desc_src_code_));
    NCG_TRY(alloc(desc_n * 4u, &desc_draft_code_));
    NCG_TRY(alloc(uint64_t(kMaxBatchSeqs) * 4u, &desc_ssm_in_));
    NCG_TRY(alloc(T * 4u, &desc_ssm_out_));
    NCG_TRY(alloc(T * 4u, &desc_tok_tape_));
    NCG_TRY(alloc(uint64_t(kMaxBatchSeqs) * 8u, &desc_replay_));
    NCG_TRY(alloc(uint64_t(kMaxLmEarlyRejectSeeds) * 4u, &desc_seed_ids_));
    NCG_TRY(alloc(uint64_t(kExactMaxRows) * kMaxLmEarlyRejectSeeds * 4u, &ws_seed_logits_));
    NCG_TRY(alloc(256u, &ws_active_rows_));
    return Status::Ok();
}

Status NemoChonkGraph::build_draft_head() {
    const uint32_t V = cfg_.vocab_size, D = cfg_.dim;
    if (D % 32u != 0u) return Status::Ok();
    if (weights_->output.is_fp8 && !w7_.w9_fp8_draft_head) return Status::Ok();
    NCG_TRY(dev_->alloc_unwired_shared(align256(uint64_t(V) * D / 2u), &draft_blocks_));
    NCG_TRY(dev_->alloc_unwired_shared(align256(uint64_t(V) * (D / 32u) * 2u), &draft_scales_));
    uint64_t ev = 0;
    NCG_TRY(stream_->begin_frame());
    if (weights_->output.is_fp8) {
        kernels_.draft_head_quantize_fp8(*stream_, weights_->output.data, weights_->output.scales,
                                         draft_blocks_.view(), draft_scales_.view(), V, D);
    } else {
        kernels_.draft_head_quantize(*stream_, weights_->output.data, draft_blocks_.view(), draft_scales_.view(), V, D);
    }
    NCG_TRY(stream_->commit(&ev));
    return stream_->wait_event(ev);
}

void NemoChonkGraph::encode_dsa_kv_only(const NcBlockWeights& bw,
                                        uint32_t dsa_ordinal,
                                        BufferView x_in,
                                        uint32_t T,
                                        bool exact_rows) {
    MetalCommandStream& st = *stream_;
    const uint32_t D = cfg_.dim, KV = cfg_.dsa_kv_dim(), IHD = cfg_.index_head_dim;

    kernels_.linear(st, x_in, bw.dsa_wk, ws_dsa_k_.view(), T, KV, D, false, exact_rows);
    kernels_.linear(st, x_in, bw.dsa_wv, ws_dsa_v_.view(), T, KV, D, false, exact_rows);
    kernels_.linear(st, x_in, bw.idx_wk, ws_idx_k_.view(), T, IHD, D, false, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.layernorm_bf16(st, ws_idx_k_.view(), bw.idx_k_norm_w, bw.idx_k_norm_b, ws_idx_k_.view(),
                            T, IHD, cfg_.indexer_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    const NcDsaLayerView kv = pool_->dsa_layer(dsa_ordinal);
    kernels_.dsa_kv_write(st, ws_dsa_k_.view(), ws_dsa_v_.view(), ws_idx_k_.view(),
                          kv.k_slab, kv.v_slab, kv.ik_slab, pool_->page_table(),
                          desc_rows(desc_tok_slot_), desc_rows(desc_tok_pos_), T,
                          pool_->max_pages_per_slot(), pool_->page_tokens(),
                          cfg_.dsa_head_dim, IHD, pool_->num_pages(), pool_->num_slots());
    st.stage_barrier(StageBarrier::DispatchToDispatch);
}

void NemoChonkGraph::encode_dsa_block(const NcBlockWeights& bw,
                                      uint32_t dsa_ordinal,
                                      BufferView x_in,
                                      BufferView out_buf,
                                      uint32_t T,
                                      uint32_t max_ctx,
                                      bool exact_rows,
                                      bool write_kv) {
    MetalCommandStream& st = *stream_;
    const uint32_t D = cfg_.dim, Q = cfg_.dsa_q_dim(), KV = cfg_.dsa_kv_dim();
    const uint32_t IH = cfg_.index_heads, IHD = cfg_.index_head_dim;

    // First-2048 Dense DSA Fast Path (`DYNAMO_NO_NC_DSA_DENSE2K=1` rollback):
    //   Any leading rows with `pos + 1 <= index_topk` attend densely over `[0..pos]` (0-bit identical) and
    //   skip the query-only Lightning Indexer Q/weights projections + Top-K radix selection kernel completely!
    //   (Indexer K `idx_wk` + `idx_k_norm` is ALWAYS computed and written to `ik_slab` for future `pos >= topk`.)
    const bool  dense2k = nc_dsa_dense2k_enabled();
    const auto* p_pos   = static_cast<const int32_t*>(desc_tok_pos_.host_ptr) + desc_off_;
    uint32_t r_sparse0 = 0u;
    if (dense2k) {
        if (max_ctx <= cfg_.index_topk) {
            r_sparse0 = T;
        } else {
            while (r_sparse0 < T &&
                   (p_pos[r_sparse0] < 0 || static_cast<uint32_t>(p_pos[r_sparse0]) + 1u <= cfg_.index_topk)) {
                ++r_sparse0;
            }
        }
    }
    const uint32_t T_sp = T - r_sparse0;

    // Q (+ K, V, Indexer K when `write_kv`) + Indexer weights_proj & Q LayerNorm (only on sparse rows T_sp > 0)
    kernels_.linear(st, x_in, bw.dsa_wq, ws_dsa_q_.view(), T, Q, D, false, exact_rows);
    if (write_kv) {
        kernels_.linear(st, x_in, bw.dsa_wk, ws_dsa_k_.view(), T, KV, D, false, exact_rows);
        kernels_.linear(st, x_in, bw.dsa_wv, ws_dsa_v_.view(), T, KV, D, false, exact_rows);
        kernels_.linear(st, x_in, bw.idx_wk, ws_idx_k_.view(), T, IHD, D, false, exact_rows);
    }
    if (T_sp > 0u) {
        const BufferView x_sp  = x_in.slice(uint64_t(r_sparse0) * D * 2u, uint64_t(T_sp) * D * 2u);
        const BufferView w_sp  = ws_idx_w_.view(uint64_t(r_sparse0) * IH * 2u, uint64_t(T_sp) * IH * 2u);
        const BufferView qn_sp = ws_idx_qn_.view(uint64_t(r_sparse0) * D * 2u, uint64_t(T_sp) * D * 2u);
        kernels_.bf16_linear(st, x_sp, bw.idx_weights_proj, w_sp, T_sp, IH, D, false, exact_rows);
        kernels_.layernorm_bf16(st, x_sp, bw.idx_q_norm_w, bw.idx_q_norm_b, qn_sp,
                                T_sp, D, cfg_.indexer_norm_eps);
    }
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Indexer Q projection (sparse rows only) & K LayerNorm (in-place, all rows when `write_kv`)
    if (T_sp > 0u) {
        const BufferView qn_sp = ws_idx_qn_.view(uint64_t(r_sparse0) * D * 2u, uint64_t(T_sp) * D * 2u);
        const BufferView q_sp  = ws_idx_q_.view(uint64_t(r_sparse0) * IH * IHD * 2u, uint64_t(T_sp) * IH * IHD * 2u);
        kernels_.linear(st, qn_sp, bw.idx_wq_b, q_sp, T_sp, IH * IHD, D, false, exact_rows);
    }
    const NcDsaLayerView kv = pool_->dsa_layer(dsa_ordinal);
    if (write_kv) {
        kernels_.layernorm_bf16(st, ws_idx_k_.view(), bw.idx_k_norm_w, bw.idx_k_norm_b, ws_idx_k_.view(),
                                T, IHD, cfg_.indexer_norm_eps);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        // Write K, V, IK into paged DSA pool
        kernels_.dsa_kv_write(st, ws_dsa_k_.view(), ws_dsa_v_.view(), ws_idx_k_.view(),
                              kv.k_slab, kv.v_slab, kv.ik_slab, pool_->page_table(),
                              desc_rows(desc_tok_slot_), desc_rows(desc_tok_pos_), T,
                              pool_->max_pages_per_slot(), pool_->page_tokens(),
                              cfg_.dsa_head_dim, IHD, pool_->num_pages(), pool_->num_slots());
        st.stage_barrier(StageBarrier::DispatchToDispatch);
    } else if (T_sp > 0u) {
        st.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    const float ascale = 1.0f / std::sqrt(float(cfg_.dsa_head_dim));
    const float wscale = 1.0f / std::sqrt(float(IH * IHD));

    bool nax = !exact_rows && w7_.dsa_nax && nc_prefill_nax_enabled() && T >= kNcDsaNaxMinRows &&
               NcKernels::dsa_nax_supported(cfg_.dsa_head_dim, IHD, pool_->page_tokens());
    if (nax) {
        const auto* p_slot = static_cast<const int32_t*>(desc_tok_slot_.host_ptr) + desc_off_;
        bool        any_long = false;
        for (uint32_t a = 0u; a < T && !any_long;) {
            uint32_t b = a + 1u;
            while (b < T && p_slot[b] == p_slot[a] && p_pos[b] == p_pos[b - 1u] + 1) ++b;
            const uint32_t run = b - a;
            any_long = nc_dsa_should_use_nax(std::span<const uint32_t>(&run, 1u), kNcDsaNaxMinRows);
            a = b;
        }
        nax = any_long;
    }
    prof_.mark(st, NcPhase::DsaProj);

    if (r_sparse0 > 0u && !nax) {
        // Exact dense MQA over [0, pos_t] without Indexer Top-K selection
        const BufferView q_d  = ws_dsa_q_.view(0u, uint64_t(r_sparse0) * Q * 2u);
        const BufferView o_d  = ws_dsa_o_.view(0u, uint64_t(r_sparse0) * Q * 2u);
        const BufferView sl_d = desc_rows(desc_tok_slot_);
        const BufferView po_d = desc_rows(desc_tok_pos_);
        kernels_.dsa_sparse_mqa(st, q_d, kv.k_slab, kv.v_slab, pool_->page_table(),
                                sl_d, po_d, BufferView{}, o_d,
                                r_sparse0, pool_->max_pages_per_slot(), pool_->page_tokens(),
                                cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk,
                                ascale, pool_->num_pages(), pool_->num_slots());
    }

    // Sparse top-K MQA in chunks of `idx_chunk_rows_` for remaining rows [r_sparse0, T)
    auto simt_chunk = [&](uint32_t r0, uint32_t rn) {
        const BufferView qi_s = ws_idx_q_.view(uint64_t(r0) * IH * IHD * 2u, uint64_t(rn) * IH * IHD * 2u);
        const BufferView wi_s = ws_idx_w_.view(uint64_t(r0) * IH * 2u, uint64_t(rn) * IH * 2u);
        const BufferView q_s  = ws_dsa_q_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u);
        const BufferView o_s  = ws_dsa_o_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u);
        const BufferView sl_s = desc_rows(desc_tok_slot_, r0);
        const BufferView po_s = desc_rows(desc_tok_pos_, r0);

        bool chunk_all_dense = dense2k;
        if (chunk_all_dense) {
            for (uint32_t k = 0u; k < rn; ++k) {
                const int32_t pos_k = p_pos[r0 + k];
                if (pos_k >= 0 && static_cast<uint32_t>(pos_k) + 1u > cfg_.index_topk) {
                    chunk_all_dense = false;
                    break;
                }
            }
        }
        if (chunk_all_dense) {
            kernels_.dsa_sparse_mqa(st, q_s, kv.k_slab, kv.v_slab, pool_->page_table(), sl_s, po_s,
                                    BufferView{}, o_s, rn,
                                    pool_->max_pages_per_slot(), pool_->page_tokens(),
                                    cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk,
                                    ascale, pool_->num_pages(), pool_->num_slots());
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        } else {
            kernels_.dsa_indexer_topk(st, qi_s, wi_s, kv.ik_slab, pool_->page_table(), sl_s, po_s,
                                      ws_idx_scores_.view(), idx_stride_, ws_idx_topk_.view(), rn,
                                      pool_->max_pages_per_slot(), pool_->page_tokens(),
                                      IH, IHD, cfg_.index_topk, wscale, pool_->num_pages(), pool_->num_slots());
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_.mark(st, NcPhase::DsaIdx);

            kernels_.dsa_sparse_mqa(st, q_s, kv.k_slab, kv.v_slab, pool_->page_table(), sl_s, po_s,
                                    ws_idx_topk_.view(), o_s, rn,
                                    pool_->max_pages_per_slot(), pool_->page_tokens(),
                                    cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk,
                                    ascale, pool_->num_pages(), pool_->num_slots());
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        }
    };
    if (!nax) {
        for (uint32_t r0 = r_sparse0; r0 < T; r0 += idx_chunk_rows_) {
            simt_chunk(r0, std::min(idx_chunk_rows_, T - r0));
        }
    } else {
        // Split into runs (one slot, consecutive positions), then at the dense / top-K boundary.
        const auto*    p_slot  = static_cast<const int32_t*>(desc_tok_slot_.host_ptr) + desc_off_;
        const uint64_t sc_elem = uint64_t(idx_chunk_rows_) * idx_stride_;
        for (uint32_t a = 0u; a < T;) {
            uint32_t b = a + 1u;
            while (b < T && p_slot[b] == p_slot[a] && p_pos[b] == p_pos[b - 1u] + 1) ++b;
            const uint32_t slot = static_cast<uint32_t>(p_slot[a]);
            const uint32_t pos0 = static_cast<uint32_t>(p_pos[a]);
            if (b - a < kNcDsaNaxMinRows) {
                for (uint32_t r0 = a; r0 < b; r0 += idx_chunk_rows_) simt_chunk(r0, std::min(idx_chunk_rows_, b - r0));
                a = b;
                continue;
            }
            const uint32_t n_dense = pos0 >= cfg_.index_topk ? 0u : std::min(b - a, cfg_.index_topk - pos0);
            auto attend = [&](uint32_t r0, uint32_t rn, BufferView topk) {
                kernels_.mqa_prefill_nax(st, ws_dsa_q_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u),
                                         kv.k_slab, kv.v_slab, pool_->page_table(), topk,
                                         ws_dsa_o_.view(uint64_t(r0) * Q * 2u, uint64_t(rn) * Q * 2u), rn,
                                         pool_->max_pages_per_slot(), pool_->page_tokens(),
                                         cfg_.dsa_heads, cfg_.dsa_head_dim, cfg_.index_topk, ascale,
                                         pool_->num_pages(), pool_->num_slots(), slot, pos0 + (r0 - a));
                st.stage_barrier(StageBarrier::DispatchToDispatch);
                prof_.mark(st, NcPhase::DsaAttn);
            };
            if (n_dense > 0u) attend(a, n_dense, BufferView{});
            for (uint32_t r0 = a + n_dense; r0 < b;) {
                // Scores are packed to this chunk's context length, so short contexts get more rows per chunk.
                const uint32_t want   = std::min(idx_topk_rows_, b - r0);
                const uint32_t stride = (pos0 + (r0 - a) + want + 63u) & ~63u;
                const uint32_t rn     = std::max<uint32_t>(1u, static_cast<uint32_t>(
                                            std::min<uint64_t>(want, sc_elem / stride)));
                kernels_.dsa_indexer_topk_nax(
                    st, ws_idx_q_.view(uint64_t(r0) * IH * IHD * 2u, uint64_t(rn) * IH * IHD * 2u),
                    ws_idx_w_.view(uint64_t(r0) * IH * 2u, uint64_t(rn) * IH * 2u), kv.ik_slab, pool_->page_table(),
                    desc_rows(desc_tok_slot_, r0),
                    desc_rows(desc_tok_pos_, r0),
                    ws_idx_scores_.view(), stride, ws_idx_topk_.view(), rn,
                    pool_->max_pages_per_slot(), pool_->page_tokens(), IH, IHD, cfg_.index_topk, wscale,
                    pool_->num_pages(), pool_->num_slots(), slot, pos0 + (r0 - a));
                st.stage_barrier(StageBarrier::DispatchToDispatch);
                prof_.mark(st, NcPhase::DsaIdx);
                attend(r0, rn, ws_idx_topk_.view());
                r0 += rn;
            }
            a = b;
        }
    }
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    prof_.mark(st, NcPhase::DsaAttn);
    kernels_.linear(st, ws_dsa_o_.view(), bw.dsa_wo, out_buf, T, D, Q, false, exact_rows);
    prof_.mark(st, NcPhase::DsaOut);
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
    kernels_.linear(st, sc_norm_in, bw.moe_down_proj, ws_moe_z_.view(), T, L, D, false, exact_rows);
    kernels_.linear(st, ffn_norm_in, bw.shared_w1, ws_ffn_h_.view(), T, S, D, false, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.moe_router_topk(st, ws_router_lg_.view(), bw.moe_router_bias, ws_topk_ids_.view(), ws_topk_w_.view(),
                             T, E, K, cfg_.routed_scale, cfg_.router_bias_on_logits);
    kernels_.clamped_relu2_bf16(st, ws_ffn_h_.view(), ws_ffn_h_.view(), T * S, cfg_.tanh_clamp_scale);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // Shared expert down proj (post-clamped_relu2 activation-sparse W2 fast path)
    kernels_.linear_relu2_sparse(st, ws_ffn_h_.view(), bw.shared_w2, shared_out, T, D, S, false, exact_rows);

    // Routed MXFP4 experts. Only the grouped NAX path can use a bounded `inter`, so rows-exact work
    // (and a tail too short for NAX) keeps the smaller chunk whose `inter` holds every pair.
    // Batch decode keeps the SIMT kernels too: a few rows over hundreds of experts leave NAX tiles nearly empty.
    const bool     moe_exact = exact_rows || moe_force_simt_;
    const bool     moe_nax = NcKernels::moe_nax_eligible(T, L, cfg_.expert_hidden_dim, moe_exact);
    const uint32_t chunk   = moe_nax ? moe_chunk_rows_ : moe_exact_rows_;
    for (uint32_t r0 = 0; r0 < T; r0 += chunk) {
        const uint32_t rn = std::min(chunk, T - r0);
        const BufferView z_s   = ws_moe_z_.view(uint64_t(r0) * L * 2u, uint64_t(rn) * L * 2u);
        const BufferView y_s   = ws_moe_y_.view(uint64_t(r0) * L * 2u, uint64_t(rn) * L * 2u);
        const BufferView id_s  = ws_topk_ids_.view(uint64_t(r0) * K * 4u, uint64_t(rn) * K * 4u);
        const BufferView w_s   = ws_topk_w_.view(uint64_t(r0) * K * 4u, uint64_t(rn) * K * 4u);
        kernels_.mxfp4_moe_forward(st, z_s, bw.experts_w1, bw.experts_w2, id_s, w_s,
                                   ws_moe_scratch_.view(), y_s, rn, K, cfg_.tanh_clamp_scale,
                                   moe_exact, /*use_nax=*/true, /*sparse_w2_override=*/-1,
                                   moe_win_tiles_, w7_.indirect_moe, prof_.enabled() ? &prof_ : nullptr,
                                   w7_.moe_s2_1pass);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
    }

    kernels_.rmsnorm_bf16(st, ws_moe_y_.view(), bw.moe_expert_norm, ws_moe_y_.view(), T, L, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.linear(st, ws_moe_y_.view(), bw.moe_up_proj, routed_out, T, D, L, false, exact_rows);
    prof_.mark(st, NcPhase::MoeOut);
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

    // 0. Upfront bounds validation BEFORE mutating pool pages or encoding Metal work.
    {
        uint64_t check_total_tokens = 0;
        uint64_t check_logit_rows   = 0;
        const uint32_t max_len      = pool_->max_model_len();
        const uint32_t spec_cap     = pool_->spec_records_per_slot();
        for (const NcSeqInput& s : seqs) {
            if (s.tokens.empty()) continue;
            if (!pool_->slot_active(s.slot)) {
                return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: inactive or invalid slot");
            }
            const uint32_t pos0 = pool_->seq_len(s.slot);
            NCG_TRY(nc_validate_forward_seq(s, pos0, cfg_.vocab_size, max_len, max_tokens_, spec_cap,
                                            &check_total_tokens, &check_logit_rows));
        }
        if (check_logit_rows > max_logits_rows_) {
            return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: exceeds max_logits_rows");
        }
        if (check_total_tokens == 0) return Status::Ok();
    }

    // 1. Populate CPU-side unified descriptor arrays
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
    auto* p_ssm_in    = static_cast<int32_t*>(desc_ssm_in_.host_ptr);
    auto* p_ssm_out   = static_cast<int32_t*>(desc_ssm_out_.host_ptr);
    auto* p_tape      = static_cast<int32_t*>(desc_tok_tape_.host_ptr);
    auto* p_replay    = static_cast<int32_t*>(desc_replay_.host_ptr);
    const bool tape   = pool_->factor_tape();
    bool any_tape_row = false;

    for (uint32_t si = 0; si < static_cast<uint32_t>(seqs.size()); ++si) {
        const NcSeqInput& s = seqs[si];
        if (s.tokens.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(s.tokens.size());
        if (total_tokens + n > max_tokens_) {
            return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: exceeds max_tokens");
        }
        const uint32_t pos0 = pool_->seq_len(s.slot);
        NCG_TRY(pool_->ensure_writable(s.slot, pos0, pos0 + n));

        p_cu[si]  = static_cast<int32_t>(total_tokens);
        p_sin[si] = pool_->state_in_record(s.slot);
        if (tape) {
            p_ssm_in[si]           = pool_->gdp_in_record(s.slot);
            p_replay[si * 2u]      = pool_->replay_row0(s.slot);
            p_replay[si * 2u + 1u] = static_cast<int32_t>(pool_->replay_count(s.slot));
        }

        const bool has_ckpt = !s.verify && s.checkpoint_tokens > 0u && s.checkpoint_tokens < n;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t t = total_tokens + j;
            p_tok_ids[t]  = s.tokens[j];
            p_tok_pos[t]  = static_cast<int32_t>(pos0 + j);
            p_tok_slot[t] = static_cast<int32_t>(s.slot);
            if (s.verify) {
                p_tok_sout[t] = (j == 0u) ? pool_->current_record(s.slot)
                                          : pool_->spec_record(s.slot, j - 1u);
            } else {
                const bool is_ckpt = has_ckpt && (j + 1u == s.checkpoint_tokens);
                p_tok_sout[t] = (j + 1u == n) ? pool_->current_record(s.slot)
                                              : (is_ckpt ? pool_->checkpoint_conv_record() : -1);
            }
            if (tape) {
                // Row 0 of a verify step is always accepted; later rows only log their factors.
                const bool commits = s.verify ? (j == 0u) : (j + 1u == n);
                const bool is_ckpt = has_ckpt && (j + 1u == s.checkpoint_tokens);
                p_ssm_out[t] = commits ? pool_->gdp_record(s.slot)
                                       : (is_ckpt ? pool_->checkpoint_ssm_record() : -1);
                p_tape[t]    = (s.verify && j > 0u) ? pool_->tape_write_row(s.slot, j - 1u) : -1;
                any_tape_row = any_tape_row || p_tape[t] >= 0;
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

    // W10 Compact-WY GDP prefill (+ R1 mid-pass prefix-cache checkpoint dump on exact 16-row WY boundary).
    uint32_t gdp_wy_chunks = 0u, gdp_wy_seqs = 0u;
    uint32_t wy_ckpt_chunk = 0u, wy_ckpt_seq = 0u;
    int32_t  wy_ckpt_rec   = -1;
    if (ws_gdp_wy_.valid() && !exact_rows && T >= kNcGdpWyMinRows && nc_prefill_nax_enabled()) {
        std::array<NcGdpWySeqRun, kMaxBatchSeqs> runs{};
        std::array<uint32_t, kMaxBatchSeqs>      run_ckpt{};
        uint32_t row0     = 0u;
        uint32_t n_ckpts  = 0u;
        bool     eligible = true;
        for (const NcSeqInput& s : seqs) {
            if (s.tokens.empty()) continue;
            eligible = eligible && !s.verify && (!tape || pool_->replay_count(s.slot) == 0u);
            const uint32_t n = static_cast<uint32_t>(s.tokens.size());
            const uint32_t ck = (s.checkpoint_tokens > 0u && s.checkpoint_tokens < n) ? s.checkpoint_tokens : 0u;
            if (ck > 0u) ++n_ckpts;
            run_ckpt[gdp_wy_seqs] = ck;
            runs[gdp_wy_seqs++] = NcGdpWySeqRun{row0, n, pool_->seq_len(s.slot),
                                                tape ? pool_->gdp_in_record(s.slot) : pool_->state_in_record(s.slot),
                                                tape ? pool_->gdp_record(s.slot) : pool_->current_record(s.slot)};
            row0 += n;
        }
        if (eligible && n_ckpts <= 1u) {
            auto* wy_chunks_ptr = static_cast<uint32_t*>(desc_gdp_wy_chunks_.host_ptr);
            auto* wy_seqs_ptr   = static_cast<int32_t*>(desc_gdp_wy_seqs_.host_ptr);
            gdp_wy_chunks = nc_gdp_wy_build_chunks(
                std::span<const NcGdpWySeqRun>(runs.data(), gdp_wy_seqs),
                wy_chunks_ptr, wy_seqs_ptr);
            for (uint32_t ri = 0u; ri < gdp_wy_seqs; ++ri) {
                if (run_ckpt[ri] == 0u) continue;
                const uint32_t c0 = static_cast<uint32_t>(wy_seqs_ptr[4u * ri]);
                const uint32_t cn = static_cast<uint32_t>(wy_seqs_ptr[4u * ri + 1u]);
                uint32_t acc = 0u;
                bool matched = false;
                for (uint32_t ci = c0; ci < c0 + cn; ++ci) {
                    acc += wy_chunks_ptr[2u * ci + 1u];
                    if (acc == run_ckpt[ri]) {
                        wy_ckpt_chunk = ci + 1u;
                        wy_ckpt_rec   = pool_->checkpoint_ssm_record();
                        wy_ckpt_seq   = ri;
                        matched       = true;
                        break;
                    }
                }
                if (!matched) {
                    gdp_wy_chunks = 0u;
                    wy_ckpt_chunk = 0u;
                    wy_ckpt_rec   = -1;
                    break;
                }
            }
        }
    }

    MetalCommandStream& st = *stream_;
    NCG_TRY(st.begin_frame());

    prof_.begin(/*prefill=*/R_logits != T);
    moe_force_simt_ = (T == num_seqs);  // one row per sequence: decode, not prefill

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

        prof_.mark(st, NcPhase::Residual);

        // Mixer: GDP or DSA
        if (sp.is_gdp()) {
            const uint32_t NH = cfg_.gdp_v_heads, HR = cfg_.gdp_householder;
            const uint32_t QD = cfg_.gdp_q_dim(), KD = cfg_.gdp_k_dim(), VD = cfg_.gdp_v_dim(), OD = cfg_.gdp_o_dim();
            if (w7_.gdp_fuse && !exact_rows && T > kExactMaxRows && nc_prefill_nax_enabled() && D % 8u == 0u) {
                const NcGdpProjParams gp{T, D, QD, KD, VD, OD, NH, NH * HR};
                if (bw.gdp_wq.is_fp8) {
                    kernels_.fp8_gdp_proj_fused(
                        st, ws_x_norm_.view(),
                        {bw.gdp_wq.data, bw.gdp_wk.data, bw.gdp_wv.data, bw.gdp_wo_gate.data},
                        {bw.gdp_wq.scales, bw.gdp_wk.scales, bw.gdp_wv.scales, bw.gdp_wo_gate.scales},
                        ws_gdp_qkv_.view(), ws_gdp_gate_.view(), gp);
                    kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_decay, ws_gdp_dec_.view(), T, NH, D, false, exact_rows);
                    kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_beta, ws_gdp_beta_.view(), T, NH * HR, D, false, exact_rows);
                } else {
                    kernels_.gdp_proj_fused(
                        st, ws_x_norm_.view(),
                        {bw.gdp_wq.data, bw.gdp_wk.data, bw.gdp_wv.data, bw.gdp_wo_gate.data, bw.gdp_w_decay, bw.gdp_w_beta},
                        ws_gdp_qkv_.view(), ws_gdp_gate_.view(), ws_gdp_dec_.view(), ws_gdp_beta_.view(), gp);
                }
                st.stage_barrier(StageBarrier::DispatchToDispatch);
            } else {
                kernels_.linear(st, ws_x_norm_.view(), bw.gdp_wq, ws_gdp_q_.view(), T, QD, D, false, exact_rows);
                kernels_.linear(st, ws_x_norm_.view(), bw.gdp_wk, ws_gdp_k_.view(), T, KD, D, false, exact_rows);
                kernels_.linear(st, ws_x_norm_.view(), bw.gdp_wv, ws_gdp_v_.view(), T, VD, D, false, exact_rows);
                kernels_.linear(st, ws_x_norm_.view(), bw.gdp_wo_gate, ws_gdp_gate_.view(), T, OD, D, false, exact_rows);
                kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_decay, ws_gdp_dec_.view(), T, NH, D, false, exact_rows);
                kernels_.bf16_linear(st, ws_x_norm_.view(), bw.gdp_w_beta, ws_gdp_beta_.view(), T, NH * HR, D, false, exact_rows);
                st.stage_barrier(StageBarrier::DispatchToDispatch);

                kernels_.pack_qkv_bf16(st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                       ws_gdp_qkv_.view(), T, QD, KD, VD);
                st.stage_barrier(StageBarrier::DispatchToDispatch);
            }
            prof_.mark(st, NcPhase::GdpProj);

            kernels_.gdp_conv1d_silu_split(st, ws_gdp_qkv_.view(), bw.gdp_q_conv, bw.gdp_k_conv, bw.gdp_v_conv,
                                           ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                           pool_->gdp_conv_layer(sp.mixer_ordinal),
                                           pool_->gdp_conv_record_stride_elems(),
                                           desc_cu_seqlens_.view(), desc_seq_state_in_.view(),
                                           desc_tok_state_out_.view(),
                                           T, num_seqs, QD, KD, VD, cfg_.gdp_conv_kernel);
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            if (gdp_wy_chunks > 0u) {
                kernels_.gdp_wy_prefill(st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(), ws_gdp_dec_.view(),
                                        ws_gdp_beta_.view(), bw.gdp_a_log, bw.gdp_dt_bias,
                                        pool_->gdp_state_layer(sp.mixer_ordinal),
                                        pool_->gdp_state_record_stride_floats(), desc_gdp_wy_chunks_.view(),
                                        desc_gdp_wy_seqs_.view(), ws_gdp_wy_.view(), ws_gdp_o_.view(),
                                        gdp_wy_chunks, gdp_wy_seqs, NH, cfg_.l2_eps,
                                        wy_ckpt_chunk, wy_ckpt_rec, wy_ckpt_seq);
            } else if (tape) {
                kernels_.gdp_householder_step_tape(
                    st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(), ws_gdp_dec_.view(),
                    ws_gdp_beta_.view(), bw.gdp_a_log, bw.gdp_dt_bias, pool_->gdp_state_layer(sp.mixer_ordinal),
                    pool_->gdp_state_record_stride_floats(), desc_cu_seqlens_.view(), desc_ssm_in_.view(),
                    desc_ssm_out_.view(), ws_gdp_o_.view(), pool_->tape_layer(sp.mixer_ordinal),
                    desc_replay_.view(), pool_->tape_row_elems(), T, num_seqs, NH, HR, cfg_.l2_eps);
                if (any_tape_row) {
                    // Runs alongside the step: it writes the bank the step is not replaying.
                    kernels_.gdp_tape_write(st, ws_gdp_k_.view(), ws_gdp_v_.view(), ws_gdp_dec_.view(),
                                            ws_gdp_beta_.view(), pool_->tape_layer(sp.mixer_ordinal),
                                            desc_tok_tape_.view(), pool_->tape_row_elems(), T, NH, HR);
                }
            } else {
                kernels_.gdp_householder_step(st, ws_gdp_q_.view(), ws_gdp_k_.view(), ws_gdp_v_.view(),
                                              ws_gdp_dec_.view(), ws_gdp_beta_.view(), bw.gdp_a_log, bw.gdp_dt_bias,
                                              pool_->gdp_state_layer(sp.mixer_ordinal),
                                              pool_->gdp_state_record_stride_floats(),
                                              desc_cu_seqlens_.view(), desc_seq_state_in_.view(),
                                              desc_tok_state_out_.view(), ws_gdp_o_.view(),
                                              T, num_seqs, NH, HR, cfg_.l2_eps);
            }
            st.stage_barrier(StageBarrier::DispatchToDispatch);

            kernels_.gdp_gated_rmsnorm(st, ws_gdp_o_.view(), ws_gdp_gate_.view(), bw.gdp_o_norm,
                                       ws_gdp_o_.view(), T, NH, cfg_.gdp_v_head_dim,
                                       bw.gdp_o_norm_per_channel, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_.mark(st, NcPhase::GdpScan);

            kernels_.linear(st, ws_gdp_o_.view(), bw.gdp_wo, ws_mix_out_.view(), T, D, OD, false, exact_rows);
            prof_.mark(st, NcPhase::GdpOut);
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
            prof_.mark(st, NcPhase::Residual);
            kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.ffn_wr.read_logit, bw.ffn_norm,
                                       ws_ffn_norm_.view(), T, S, D, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.linear(st, ws_ffn_norm_.view(), bw.dense_w1, ws_ffn_h_.view(), T, H, D, false, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.clamped_relu2_bf16(st, ws_ffn_h_.view(), ws_ffn_h_.view(), T * H, cfg_.tanh_clamp_scale);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            kernels_.linear_relu2_sparse(st, ws_ffn_h_.view(), bw.dense_w2, ws_routed_out_.view(),
                                         T, D, H, false, exact_rows);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_.mark(st, NcPhase::DenseMlp);
            kernels_.wide_write(st, ws_streams_.view(), ws_routed_out_.view(), BufferView{},
                                bw.ffn_wr.write_logit, bw.ffn_wr.retention_logit, cfg_.max_forget, T, S, D);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
        } else if (sp.is_moe()) {
            kernels_.wide_read_rmsnorm(st, ws_streams_.view(), bw.ffn_wr.read_logit, bw.ffn_norm,
                                       ws_ffn_norm_.view(), T, S, D, cfg_.rms_norm_eps);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            prof_.mark(st, NcPhase::Residual);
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
    prof_.mark(st, NcPhase::Residual);

    uint32_t active_logit_rows = R_logits;
    const bool can_early_reject =
        nc_early_reject_lm_enabled() &&
        greedy_only &&
        seqs.size() == 1u &&
        seqs[0].verify &&
        !seqs[0].no_early_reject &&
        R_logits >= 2u &&
        R_logits <= kExactMaxRows &&
        R_logits == static_cast<uint32_t>(seqs[0].tokens.size());

    bool used_device_early_reject = false;
    if (R_logits > 0) {
        kernels_.gather_rows_bf16(st, ws_h_final_.view(), T, BufferView{}, 0u,
                                  desc_src_code_.view(), ws_logit_in_.view(), R_logits, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        if (can_early_reject) {
            const uint32_t K_draft = R_logits - 1u;
            const std::span<const int32_t> draft_ids = seqs[0].tokens.subspan(1u, K_draft);
            auto* seed_ptr = static_cast<int32_t*>(desc_seed_ids_.host_ptr);
            const uint32_t num_seeds = nc_build_early_reject_seeds(
                draft_ids, seqs[0].tokens[0], seqs[0].seed_hints, cfg_.stop_ids, cfg_.vocab_size,
                std::span<int32_t>(seed_ptr, kMaxLmEarlyRejectSeeds));

            if (num_seeds > 0u) {
                const bool use_dev_er = weights_->output.is_fp8
                    ? w7_.w9_no_sync_reject
                    : (w7_.w9_no_sync_reject && w7_.r1_bf16_nosync_er);
                if (use_dev_er) {
                    // Wave 9 (FP8) + Round 1 (BF16) zero-sync device-side early-reject: evaluates `ws_active_rows_`
                    // on-device and predicates `lm_head` + `argmax_f32` in the same command buffer (0 mid-verify CPU sync!).
                    used_device_early_reject = true;
                    kernels_.lm_head_seed_dots(st, ws_logit_in_.view(), weights_->output,
                                               desc_seed_ids_.view(), ws_seed_logits_.view(),
                                               K_draft, cfg_.vocab_size, D, num_seeds);
                    st.stage_barrier(StageBarrier::DispatchToDispatch);
                    kernels_.fp8_early_reject_eval(st, ws_seed_logits_.view(), desc_seed_ids_.view(),
                                                   ws_active_rows_.view(), draft_ids, num_seeds, R_logits);
                    st.stage_barrier(StageBarrier::DispatchToDispatch);
                    if (weights_->output.is_fp8) {
                        kernels_.fp8_lm_head_active(st, ws_logit_in_.view(), weights_->output.data,
                                                    weights_->output.scales, ws_logits_.view(),
                                                    ws_active_rows_.view(), R_logits, cfg_.vocab_size, D);
                    } else {
                        kernels_.bf16_lm_head_active(st, ws_logit_in_.view(), weights_->output.data,
                                                     ws_logits_.view(), ws_active_rows_.view(),
                                                     R_logits, cfg_.vocab_size, D);
                    }
                    if (greedy_only) {
                        st.stage_barrier(StageBarrier::DispatchToDispatch);
                        kernels_.argmax_f32_active(st, ws_logits_.view(), ws_argmax_.view(),
                                                   ws_active_rows_.view(), R_logits, cfg_.vocab_size);
                    }
                } else {
                    kernels_.lm_head_seed_dots(st, ws_logit_in_.view(), weights_->output,
                                               desc_seed_ids_.view(), ws_seed_logits_.view(),
                                               K_draft, cfg_.vocab_size, D, num_seeds);
                    uint64_t ev_seed = 0;
                    NCG_TRY(st.commit(&ev_seed));
                    NCG_TRY(st.wait_event(ev_seed));

                    const auto* seed_lg = static_cast<const float*>(ws_seed_logits_.host_ptr);
                    active_logit_rows = nc_eval_early_reject_rows(
                        seed_lg, std::span<const int32_t>(seed_ptr, num_seeds), draft_ids, R_logits);
                    ++early_reject_checks_;
                    if (active_logit_rows < R_logits) {
                        ++early_reject_triggers_;
                        early_reject_saved_rows_ += (R_logits - active_logit_rows);
                    }

                    NCG_TRY(st.begin_frame());
                }
            }
        }

        if (!used_device_early_reject) {
            // LM head: always exact rows-exact GEMV when force_rows_exact or active_logit_rows <= 4
            kernels_.linear(st, ws_logit_in_.view(), weights_->output, ws_logits_.view(),
                            active_logit_rows, cfg_.vocab_size, D, /*out_f32=*/true,
                            exact_rows || (active_logit_rows <= kExactMaxRows));
            if (greedy_only) {
                st.stage_barrier(StageBarrier::DispatchToDispatch);
                kernels_.argmax_f32(st, ws_logits_.view(), ws_argmax_.view(), active_logit_rows, cfg_.vocab_size);
            }
        }
    }

    uint64_t ev = 0;
    NCG_TRY(st.commit(&ev));
    NCG_TRY(st.wait_event(ev));

    if (used_device_early_reject) {
        const uint32_t dev_rows = *static_cast<const uint32_t*>(ws_active_rows_.host_ptr);
        active_logit_rows = std::clamp<uint32_t>(dev_rows, 1u, R_logits);
        ++early_reject_checks_;
        if (active_logit_rows < R_logits) {
            ++early_reject_triggers_;
            early_reject_saved_rows_ += (R_logits - active_logit_rows);
        }
    }

    NCG_TRY(prof_.take_status());
    prof_.finish(st, NcPhase::LmHead, T);

    // Commit non-verify sequence lengths (verify sequences commit via accept_spec)
    for (const NcSeqInput& s : seqs) {
        if (!s.tokens.empty()) pool_->replay_done(s.slot);
        if (!s.verify && !s.tokens.empty()) {
            pool_->commit_tokens(s.slot, pool_->seq_len(s.slot) + static_cast<uint32_t>(s.tokens.size()));
        }
    }

    if (logit_rows.size() > active_logit_rows) {
        logit_rows.resize(active_logit_rows);
    }
    last_trunk_rows_ = T;
    last_logit_rows_ = active_logit_rows;
    out->num_tokens     = T;
    out->num_logit_rows = active_logit_rows;
    out->rows           = std::move(logit_rows);
    return Status::Ok();
}

void NemoChonkGraph::encode_mtp_step(BufferView tok_ids, uint32_t T, uint32_t prev_rows, uint32_t max_ctx,
                                     uint32_t R_draft, BufferView argmax_out, bool exact_rows, bool kv_only_draft) {
    const uint32_t D = cfg_.dim;
    const NcMtpWeights& mw = weights_->mtp;
    MetalCommandStream& st = *stream_;

    // en = rmsnorm(embed[tok], norm_e), hn = rmsnorm(h, norm_h)
    kernels_.embed_gather(st, tok_ids, weights_->embed, ws_mtp_en_.view(), T, D, cfg_.vocab_size);
    kernels_.gather_rows_bf16(st, ws_h_final_.view(), last_trunk_rows_, ws_mtp_hnext_.view(), prev_rows,
                              desc_rows(desc_src_code_), ws_mtp_hn_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    kernels_.rmsnorm_bf16(st, ws_mtp_en_.view(), mw.norm_e, ws_mtp_en_.view(), T, D, cfg_.rms_norm_eps);
    kernels_.rmsnorm_bf16(st, ws_mtp_hn_.view(), mw.norm_h, ws_mtp_hn_.view(), T, D, cfg_.rms_norm_eps);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    // x0 = [en | hn] @ mtp_linear^T
    kernels_.mtp_concat_bf16(st, ws_mtp_en_.view(), ws_mtp_hn_.view(), ws_mtp_cat_.view(), T, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    kernels_.linear(st, ws_mtp_cat_.view(), mw.linear, ws_mtp_x0_.view(), T, D, 2u * D, false, exact_rows);
    st.stage_barrier(StageBarrier::DispatchToDispatch);

    if (kv_only_draft) {
        // Round 1 0-Bit KV-Only MTP Prefill (`DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF=1` rollback):
        //   `mtp_layers.0` has 1 layer, so non-drafting rows only ever contribute their MTP DSA KV + Indexer K
        //   cache entries. Write KV + IK for all `T` rows, then run DSA MQA + 512-expert MoE + draft head ONLY
        //   on the `R_draft` drafting rows (skipping 100% of dead compute when `R_draft == 0`!).
        kernels_.rmsnorm_bf16(st, ws_mtp_x0_.view(), mw.blk.att_norm, ws_x_norm_.view(), T, D, cfg_.rms_norm_eps);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        encode_dsa_kv_only(mw.blk, cfg_.num_dsa, ws_x_norm_.view(), T, exact_rows);
        if (R_draft == 0u) return;

        // Compact the `R_draft` drafting rows of `x0` and `att_norm(x0)` into dead `ws_mtp_en_` / `ws_mtp_hn_`.
        kernels_.gather_rows_bf16(st, ws_mtp_x0_.view(), T, BufferView{}, 0u,
                                  desc_rows(desc_draft_code_), ws_mtp_en_.view(), R_draft, D);
        kernels_.gather_rows_bf16(st, ws_x_norm_.view(), T, BufferView{}, 0u,
                                  desc_rows(desc_draft_code_), ws_mtp_hn_.view(), R_draft, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        kernels_.rmsnorm_bf16(st, ws_mtp_en_.view(), mw.blk.shortcut_pre_norm, ws_sc_norm_.view(),
                              R_draft, D, cfg_.rms_norm_eps);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        const bool     draft_exact = ecfg_.strict_rows_exact || (R_draft <= kExactMaxRows);
        const uint32_t saved_off   = desc_off_;
        desc_off_ = desc_draft_meta0_;
        encode_dsa_block(mw.blk, cfg_.num_dsa, ws_mtp_hn_.view(), ws_mix_out_.view(),
                         R_draft, max_ctx, draft_exact, /*write_kv=*/false);
        desc_off_ = saved_off;
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        kernels_.add_bf16(st, ws_mtp_en_.view(), ws_mix_out_.view(), ws_mtp_h1_.view(), R_draft, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        kernels_.rmsnorm_bf16(st, ws_mtp_h1_.view(), mw.blk.ffn_norm, ws_ffn_norm_.view(),
                              R_draft, D, cfg_.rms_norm_eps);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        encode_shortcut_moe(mw.blk, ws_sc_norm_.view(), ws_ffn_norm_.view(),
                            ws_routed_out_.view(), ws_shared_out_.view(), R_draft, draft_exact);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        kernels_.add3_bf16(st, ws_mtp_h1_.view(), ws_routed_out_.view(), ws_shared_out_.view(),
                           ws_mtp_h2_.view(), R_draft, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);

        // `ws_mtp_hnext_[0..R_draft-1]` now holds the compacted drafting hidden states directly!
        kernels_.rmsnorm_bf16(st, ws_mtp_h2_.view(), mw.norm, ws_mtp_hnext_.view(), R_draft, D, cfg_.rms_norm_eps);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        if (draft_blocks_.valid()) {
            kernels_.draft_head_gemv(st, ws_mtp_hnext_.view(), draft_blocks_.view(), draft_scales_.view(),
                                     ws_logits_.view(), R_draft, cfg_.vocab_size, D);
        } else {
            kernels_.linear(st, ws_mtp_hnext_.view(), weights_->output, ws_logits_.view(),
                            R_draft, cfg_.vocab_size, D, /*out_f32=*/true, true);
        }
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        kernels_.argmax_f32(st, ws_logits_.view(), argmax_out, R_draft, cfg_.vocab_size);
        return;
    }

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
                                  desc_rows(desc_draft_code_), ws_logit_in_.view(), R_draft, D);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        if (draft_blocks_.valid()) {
            kernels_.draft_head_gemv(st, ws_logit_in_.view(), draft_blocks_.view(), draft_scales_.view(),
                                     ws_logits_.view(), R_draft, cfg_.vocab_size, D);
        } else {
            kernels_.linear(st, ws_logit_in_.view(), weights_->output, ws_logits_.view(),
                            R_draft, cfg_.vocab_size, D, /*out_f32=*/true, true);
        }
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        kernels_.argmax_f32(st, ws_logits_.view(), argmax_out, R_draft, cfg_.vocab_size);
    }
}

Status NemoChonkGraph::mtp_forward(std::span<const NcMtpSeq> seqs, std::span<int32_t> out_drafts,
                                   uint32_t chain_depth) {
    if (!mtp_enabled_ || !weights_->mtp.valid) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkGraph::mtp_forward: MTP disabled");
    }
    if (seqs.empty()) return Status::Ok();
    if (chain_depth == 0u || chain_depth > kMaxMtpDepth) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: bad chain depth");
    }
    if (seqs.size() > kMaxMtpSeqs) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: exceeds kMaxMtpSeqs");
    }

    auto* p_tok_ids  = static_cast<int32_t*>(desc_tok_ids_.host_ptr);
    auto* p_tok_pos  = static_cast<int32_t*>(desc_tok_pos_.host_ptr);
    auto* p_tok_slot = static_cast<int32_t*>(desc_tok_slot_.host_ptr);
    auto* p_h_code   = static_cast<int32_t*>(desc_src_code_.host_ptr);

    uint32_t T = 0;
    uint32_t max_ctx = 0;
    std::array<uint32_t, kMaxMtpSeqs> draft_rows{};
    uint32_t n_draft_rows = 0u;
    std::array<uint32_t, kMaxMtpSeqs> next_prev_last{};

    for (uint32_t si = 0; si < static_cast<uint32_t>(seqs.size()); ++si) {
        const NcMtpSeq& s = seqs[si];
        if (s.tokens.empty()) continue;
        const uint32_t n = static_cast<uint32_t>(s.tokens.size());
        if (T + n > max_tokens_) {
            return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: exceeds max_tokens");
        }
        NCG_TRY(pool_->ensure_writable(s.slot, s.pos0, s.pos0 + n + (s.want_draft ? chain_depth - 1u : 0u)));
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t t = T + j;
            p_tok_ids[t]  = s.tokens[j];
            p_tok_pos[t]  = static_cast<int32_t>(s.pos0 + j);
            p_tok_slot[t] = static_cast<int32_t>(s.slot);
            if (s.from_staged_h) {
                p_h_code[t] = -static_cast<int32_t>(s.staged_h_row0 + j) - 1;
            } else if (s.h_row >= 0) {
                p_h_code[t] = s.h_row + static_cast<int32_t>(j);
            } else {
                const uint32_t prev_r = (s.prev_seq < mtp_prev_last_len_) ? mtp_prev_last_[s.prev_seq] : 0u;
                p_h_code[t] = -static_cast<int32_t>(prev_r) - 1;
            }
        }
        next_prev_last[si] = T + n - 1u;
        if (s.want_draft) draft_rows[n_draft_rows++] = T + n - 1u;
        T += n;
        max_ctx = std::max(max_ctx, s.pos0 + n);
    }
    if (T == 0) return Status::Ok();
    if (n_draft_rows == 0u) chain_depth = 1u;
    if (out_drafts.size() < size_t(n_draft_rows) * chain_depth) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: out_drafts too small");
    }

    const uint32_t R_draft = n_draft_rows;
    if (R_draft * chain_depth > max_logits_rows_ || (chain_depth > 1u && R_draft > kMaxBatchSeqs)) {
        return Status::Err(ErrorCode::InvalidArgument, "mtp_forward: exceeds max_logits_rows");
    }
    const bool kv_only_draft = w7_.r1_kv_only_mtp_pf && (R_draft < T);
    if (R_draft > 0) {
        auto* p_dc = static_cast<int32_t*>(desc_draft_code_.host_ptr);
        for (uint32_t i = 0; i < R_draft; ++i) {
            p_dc[i] = static_cast<int32_t>(draft_rows[i]);
            if (kv_only_draft) {
                p_tok_pos[desc_draft_meta0_ + i]  = p_tok_pos[draft_rows[i]];
                p_tok_slot[desc_draft_meta0_ + i] = p_tok_slot[draft_rows[i]];
            }
        }
    }
    if (kv_only_draft) {
        uint32_t di = 0u;
        for (uint32_t si = 0u; si < static_cast<uint32_t>(seqs.size()); ++si) {
            if (!seqs[si].tokens.empty() && seqs[si].want_draft) {
                next_prev_last[si] = di++;
            } else {
                next_prev_last[si] = 0u;
            }
        }
    }
    const bool exact_rows = ecfg_.strict_rows_exact || (T <= kExactMaxRows);
    moe_force_simt_ = false;
    MetalCommandStream& st = *stream_;
    prof_.begin(/*prefill=*/T > R_draft * kExactMaxRows);

    NCG_TRY(st.begin_frame());
    encode_mtp_step(desc_tok_ids_.view(), T, last_mtp_rows_, max_ctx, R_draft, ws_argmax_.view(),
                    exact_rows, kv_only_draft);

    // Later depths: one row per drafting sequence. Only positions and row indices come from the CPU; token ids
    // are the previous depth's argmax and hidden rows are the previous depth's output.
    for (uint32_t depth = 1u; depth < chain_depth; ++depth) {
        st.stage_barrier(StageBarrier::DispatchToDispatch);
        const uint32_t off = desc_chain0_ + (depth - 1u) * kMaxBatchSeqs;
        auto* p_dc = static_cast<int32_t*>(desc_draft_code_.host_ptr);
        for (uint32_t i = 0; i < R_draft; ++i) {
            const uint32_t src = draft_rows[i];
            p_tok_pos[off + i]  = p_tok_pos[src] + static_cast<int32_t>(depth);
            p_tok_slot[off + i] = p_tok_slot[src];
            const uint32_t h_src = (depth == 1u && !kv_only_draft) ? src : i;
            p_h_code[off + i]    = -static_cast<int32_t>(h_src) - 1;
            p_dc[off + i]        = static_cast<int32_t>(i);
        }
        desc_off_ = off;
        const uint32_t d_prev_rows = (depth == 1u && !kv_only_draft) ? T : R_draft;
        encode_mtp_step(ws_argmax_.view(uint64_t(depth - 1u) * R_draft * 4u), R_draft, d_prev_rows,
                        max_ctx + depth, R_draft, ws_argmax_.view(uint64_t(depth) * R_draft * 4u),
                        ecfg_.strict_rows_exact || (R_draft <= kExactMaxRows), /*kv_only_draft=*/false);
        desc_off_ = 0u;
    }

    uint64_t ev = 0;
    NCG_TRY(st.commit(&ev));
    NCG_TRY(st.wait_event(ev));
    NCG_TRY(prof_.take_status());
    prof_.finish(st, NcPhase::LmHead, 0u);

    if (R_draft > 0) {
        const auto* ids = static_cast<const int32_t*>(ws_argmax_.host_ptr);
        for (uint32_t i = 0; i < R_draft * chain_depth; ++i) out_drafts[i] = ids[i];
    }

    last_logit_rows_ = R_draft;
    last_mtp_rows_   = (chain_depth > 1u || kv_only_draft) ? R_draft : T;
    if (chain_depth > 1u) {
        mtp_prev_last_len_ = 0u;  // row i now belongs to drafting sequence i
    } else {
        mtp_prev_last_len_ = static_cast<uint32_t>(seqs.size());
        std::copy_n(next_prev_last.begin(), mtp_prev_last_len_, mtp_prev_last_.begin());
    }
    return Status::Ok();
}

const float* NemoChonkGraph::logits_row_ptr(uint32_t row) const noexcept {
    if (row >= last_logit_rows_ || ws_logits_.host_ptr == nullptr) return nullptr;
    return static_cast<const float*>(ws_logits_.host_ptr) + static_cast<size_t>(row) * cfg_.vocab_size;
}

const int32_t* NemoChonkGraph::greedy_ids_ptr() const noexcept {
    return static_cast<const int32_t*>(ws_argmax_.host_ptr);
}

std::span<const uint8_t> NemoChonkGraph::trunk_hidden_row_bytes(uint32_t row) const noexcept {
    const size_t row_bytes = size_t(cfg_.dim) * sizeof(uint16_t);
    if (row >= last_trunk_rows_ || ws_h_final_.host_ptr == nullptr) return {};
    return {static_cast<const uint8_t*>(ws_h_final_.host_ptr) + size_t(row) * row_bytes, row_bytes};
}

void NemoChonkGraph::stage_mtp_prev_hidden_rows(std::span<const uint8_t> bf16_rows,
                                                uint32_t num_rows,
                                                uint32_t dst_row0) noexcept {
    const size_t row_bytes = size_t(cfg_.dim) * sizeof(uint16_t);
    if (ws_mtp_hnext_.host_ptr == nullptr || num_rows == 0u ||
        dst_row0 + num_rows > max_tokens_ ||
        bf16_rows.size() != size_t(num_rows) * row_bytes) {
        return;
    }
    std::memcpy(static_cast<uint8_t*>(ws_mtp_hnext_.host_ptr) + size_t(dst_row0) * row_bytes,
                bf16_rows.data(), bf16_rows.size());
    last_mtp_rows_ = std::max<uint32_t>(last_mtp_rows_, dst_row0 + num_rows);
    if (dst_row0 == 0u && num_rows == 1u) {
        mtp_prev_last_[0] = 0u;
        if (mtp_prev_last_len_ == 0u) mtp_prev_last_len_ = 1u;
    }
}

void NemoChonkGraph::stage_mtp_prev_hidden(std::span<const uint8_t> bf16_row) noexcept {
    stage_mtp_prev_hidden_rows(bf16_row, 1u, 0u);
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
    std::array<int32_t, 1u + kMaxTrainFreeDepth> vin{};
    uint32_t          ndraft      = 0;
    uint64_t          seed        = 0;
    uint64_t          rng         = 0;
    bool              first_done  = false;
    RequestMetrics    m{};
    Clock::time_point t_admit{};
    Clock::time_point t_first{};

    // Prefix cache checkpoint targets & MTP boundary hidden carry
    uint32_t             sys_snap_target   = 0;
    uint32_t             full_snap_target  = 0;
    bool                 has_pending_mtp_h = false;
    std::vector<uint8_t> pending_mtp_h;
    uint32_t             mtp_kv_pos        = 0;

    // Sampled (T > 0) MTP speculative rejection sampling state
    armature::cache::SampledWindow                          sampled_win{armature::cache::SampledWindowConfig::nemochonk()};
    std::array<armature::cache::SparseDist, kMaxMtpDepth>   draft_dists{};
    double                                                  last_draft_ms          = 0.0;
    bool                                                    round_used_sampled_win = false;

    // ContextCopyDrafter (`DYNAMO_NO_NC_CONTEXT_COPY=1`) + recent seed hints + skipped-MTP catch-up queue
    std::unique_ptr<armature::cache::ContextCopyDrafter>    context_copy;
    bool                                                    draft_from_context_copy = false;
    uint32_t                                                cc_proposed             = 0;
    std::vector<int32_t>                                    recent_seeds;
    uint32_t                                                mtp_catchup_pos0        = 0;
    std::vector<int32_t>                                    mtp_catchup_toks;
    std::vector<uint8_t>                                    mtp_catchup_h;

    // Opt-in token-recycling drafter (`DYNAMO_NC_TOKEN_RECYCLER=1`), MorphSpec (`DYNAMO_NC_W9_MORPH_SPEC=1`), and think guard
    std::unique_ptr<armature::cache::TokenRecyclerDrafter>  recycler;
    bool                                                    draft_from_recycler     = false;
    uint32_t                                                recycler_cooldown       = 0;
    armature::cache::MorphSpecDrafter*                      morph                   = nullptr;
    bool                                                    draft_from_morph        = false;
    std::vector<int32_t>                                    morph_all_tokens;
    double                                                  neural_mtp_ema          = 1.5;
    bool                                                    has_neural_mtp_ema      = false;
    double                                                  verify_ms_ema           = 30.0;
    armature::cache::MtpAcceptanceEma                       neural_rate;  // MTP accepted / proposed
    bool                                                    copy_proven             = false; // last copy round 100%
    double                                                  neural_draft_ms_ema     = 6.0;
    NcThinkGuard                                            think;
};

struct NemoChonkEngine::Impl {
    EngineConfig                           ecfg;
    BundleInfo                             binfo;
    std::unique_ptr<NemoChonkGraph>        graph;
    std::unique_ptr<Tokenizer>             tok;
    std::unique_ptr<ChatTemplateRenderer>  chat_tmpl;
    armature::cache::RecurrentPrefixCache  prefix_cache;
    bool                                   prefix_cache_on = false;
    std::vector<uint8_t>                   snap_staging;
    std::vector<int32_t>                   eos_ids;
    uint32_t                               spec_k = 0;
    uint32_t                               verify_k = 0;  // train-free depth limit (>= spec_k)
    bool                                   morph_spec_on = false;
    NcSpecLatency                          spec_latency;
    armature::cache::DraftPlannerScratch   planner_scratch;
    armature::cache::BatchedDraftPlan      planner_plan;
    std::shared_ptr<const armature::cache::MorphVocabTable> morph_vocab;
    std::shared_ptr<armature::cache::MorphSessionCorpus>    morph_corpus;
    std::vector<std::unique_ptr<armature::cache::MorphSpecDrafter>> slot_morph;
    std::atomic<bool>                      runtime_spec{false};
    std::atomic<bool>                      ready{false};

    mutable std::mutex              life_mu;
    mutable std::mutex              mu;
    std::mutex                      gpu_mu;
    std::condition_variable         cv;
    bool                            running  = false;
    bool                            stop_req = false;
    std::thread                     worker;

    std::deque<PendingReq>              queue;
    std::vector<ActiveSeq*>             dec_who;       // per-step scratch (worker thread only)
    std::vector<NcSeqInput>             dec_in;
    std::vector<uint32_t>               dec_base_len;
    std::deque<std::shared_ptr<PlpJob>> plp_jobs;
    std::vector<ActiveSeq>              seqs;
    std::vector<SlotStatus>             slot_view;
    uint64_t                            next_order = 1;
    std::atomic<uint64_t>               next_id{1};
    dynamo::cache::HostSpecSampler      host_sampler{};

    ServerInfo server_info{};

    // Prometheus counters
    std::atomic<uint64_t> active_cnt{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> gen_tokens_total{0};
    std::atomic<uint64_t> prefix_hits_toks{0};
    std::atomic<uint64_t> prefix_queries_toks{0};
    std::atomic<uint64_t> ssd_hits{0};
    std::atomic<uint64_t> ssd_read_bytes{0};
    std::atomic<uint64_t> ssd_read_ns{0};
    std::atomic<uint64_t> spec_draft_tokens{0};
    std::atomic<uint64_t> spec_accepted{0};
    std::atomic<uint64_t> spec_drafts{0};
    std::atomic<uint64_t> kv_pages_total{0};
    std::atomic<uint64_t> kv_pages_free{0};
    std::atomic<uint64_t> gpu_step_ns{0};
    std::atomic<uint64_t> gpu_steps{0};

    // Research telemetry counters
    std::atomic<uint64_t> context_copy_steps{0};
    std::atomic<uint64_t> context_copy_proposed{0};
    std::atomic<uint64_t> context_copy_accepted{0};
    std::atomic<uint64_t> mtp_neural_draft_calls{0};
    std::atomic<uint64_t> recycler_steps{0};
    std::atomic<uint64_t> recycler_proposed{0};
    std::atomic<uint64_t> recycler_accepted{0};
    std::atomic<uint64_t> prefix_short_skips{0};
    std::atomic<uint64_t> think_guard_forced{0};
    std::atomic<uint64_t> morph_spec_steps{0};
    std::atomic<uint64_t> morph_spec_proposed{0};
    std::atomic<uint64_t> morph_spec_accepted{0};
    std::atomic<uint64_t> morph_verify_learned{0};
    std::atomic<uint64_t> morph_corpus_pubs{0};
    uint32_t              min_cache_tokens = kNcDefaultMinCacheTokens;

    // Greedy / sampled choice for one logits row with the think-guard applied (zero-alloc via `host_sampler`).
    int32_t pick_token(ActiveSeq& s, const NcThinkGuard& tg, uint32_t row, bool gpu_greedy, uint64_t pos) {
        bool        force = false;
        const float bias  = tg.bias(&force);
        if (force) return kTokThinkEnd;
        const bool  ztp = s.sampled_win.config().zero_top_p_keeps_one;
        const auto& sp  = s.req.sampling;
        if (!(sp.temperature > 0.0f) && sp.logit_bias.empty()) {
            const float*  lg = graph->logits_row_ptr(row);
            const int32_t g  = gpu_greedy ? graph->greedy_ids_ptr()[row]
                                          : host_sampler.sample_single(lg, graph->vocab_size(), sp, s.seed, pos, &s.rng, ztp);
            return nc_think_greedy(lg, g, bias, false);
        }
        if (bias > 0.0f) {
            SamplingParams biased = sp;
            biased.logit_bias.push_back({kTokThinkEnd, bias});
            return host_sampler.sample_single(graph->logits_row_ptr(row), graph->vocab_size(), biased, s.seed, pos, &s.rng, ztp);
        }
        return host_sampler.sample_single(graph->logits_row_ptr(row), graph->vocab_size(), sp, s.seed, pos, &s.rng, ztp);
    }

    // Zero-allocation exact target distribution for one row of a sampled (T > 0) verify step, think-guard included.
    void target_dist_into(const ActiveSeq& s,
                          const NcThinkGuard& tg,
                          uint32_t row,
                          armature::cache::SparseDist& out) {
        bool        force = false;
        const float bias  = tg.bias(&force);
        const bool  ztp   = s.sampled_win.config().zero_top_p_keeps_one;
        if (force) {
            out.entries.clear();
            out.entries.push_back(armature::cache::ProbEntry{kTokThinkEnd, 1.0});
            return;
        }
        const float*   lg = graph->logits_row_ptr(row);
        const uint32_t V  = graph->vocab_size();
        if (bias > 0.0f) {
            SamplingParams biased = s.req.sampling;
            biased.logit_bias.push_back({kTokThinkEnd, bias});
            host_sampler.build_dist_into(lg, V, biased, out, ztp);
            return;
        }
        host_sampler.build_dist_into(lg, V, s.req.sampling, out, ztp);
    }

    void record_recent_seed(ActiveSeq& s, int32_t tok) noexcept {
        if (tok < 0 || static_cast<uint32_t>(tok) >= graph->vocab_size()) return;
        auto it = std::find(s.recent_seeds.begin(), s.recent_seeds.end(), tok);
        if (it != s.recent_seeds.end()) {
            s.recent_seeds.erase(it);
        }
        s.recent_seeds.insert(s.recent_seeds.begin(), tok);
        if (s.recent_seeds.size() > 48u) {
            s.recent_seeds.resize(48u);
        }
    }

    void init_seq_context_copy(ActiveSeq& s) {
        s.recent_seeds.clear();
        s.recent_seeds.reserve(48u);
        const size_t plen = s.req.prompt_tokens.size();
        const size_t tail0 = (plen > 48u) ? (plen - 48u) : 0u;
        for (size_t i = tail0; i < plen; ++i) {
            record_recent_seed(s, s.req.prompt_tokens[i]);
        }

        std::vector<int32_t> stops = s.req.sampling.stop_token_ids;
        if (!s.req.sampling.ignore_eos) {
            stops.insert(stops.end(), eos_ids.begin(), eos_ids.end());
        }
        // Sampled requests never take a MorphSpec draft: its shared corpus would make a seed depend on history.
        s.neural_rate.reset(0.5f);
        if (morph_spec_on && !seq_is_sampled(s) && s.slot < slot_morph.size() && slot_morph[s.slot] != nullptr) {
            s.morph = slot_morph[s.slot].get();
            s.morph->reset();
            s.morph->set_stop_ids(stops);
            s.morph_all_tokens = s.req.prompt_tokens;
            if (!s.req.prompt_tokens.empty()) {
                s.morph->ingest_prompt(s.req.prompt_tokens);
            }
        }
        // Keep `ContextCopyDrafter` initialized even when MorphSpec is active so it serves as fallback when
        // MorphSpec declines (e.g., weak chain below neural MTP EMA or cooldown).
        if (nc_context_copy_enabled() || s.morph == nullptr) {
            armature::cache::ContextCopyConfig cc_cfg{};
            cc_cfg.min_proposal_tokens = 1u;
            s.context_copy = std::make_unique<armature::cache::ContextCopyDrafter>(cc_cfg, stops);
            if (!s.req.prompt_tokens.empty()) {
                s.context_copy->ingest(s.req.prompt_tokens.data(), s.req.prompt_tokens.size());
            }
        }
        if (nc_token_recycler_enabled() && spec_k > 0u && !seq_is_sampled(s)) {
            armature::cache::TokenRecyclerConfig rc_cfg{};
            rc_cfg.fanout          = kNcRecyclerFanout;
            rc_cfg.max_chain_k     = kMaxMtpDepth;
            rc_cfg.min_edge_weight = kNcRecyclerMinWeight;
            s.recycler = std::make_unique<armature::cache::TokenRecyclerDrafter>(rc_cfg, stops);
            s.recycler->ingest(s.req.prompt_tokens.data(), s.req.prompt_tokens.size());
        }
    }

    void init_seq_think_guard(ActiveSeq& s) {
        const SamplingParams& sp = s.req.sampling;
        s.think.enabled    = sp.has_thinking_budget && nc_think_guard_enabled();
        s.think.budget     = sp.thinking_budget;
        s.think.max_tokens = sp.max_tokens;
        s.think.start(s.req.prompt_tokens);
    }

    struct MtpJob {
        ActiveSeq*           s            = nullptr;
        uint32_t             pos0         = 0;
        std::vector<int32_t> toks;
        int32_t              h_row        = 0;
        bool                 want         = true;
        uint32_t             catchup_pos0 = 0;
        std::vector<int32_t> catchup_toks;
        std::vector<uint8_t> catchup_h;
    };

    size_t mtp_catchup_cap() const noexcept {
        const uint32_t max_mt = graph->max_tokens();
        return std::min<uint32_t>(kMaxMtpCatchupRows, (max_mt > kExactMaxRows) ? (max_mt - kExactMaxRows) : 1u);
    }

    // Moves the session's queued catch-up rows into `j`.
    static void take_mtp_catchup(ActiveSeq& s, MtpJob& j) {
        j.catchup_pos0 = s.mtp_catchup_pos0;
        j.catchup_toks = std::move(s.mtp_catchup_toks);
        j.catchup_h    = std::move(s.mtp_catchup_h);
        s.mtp_catchup_toks.clear();
        s.mtp_catchup_h.clear();
    }

    // A job that did not run still owes the MTP layer its rows: queue them again (catch-up first, then the job's
    // own rows, whose trunk hidden states are still resident) so the MTP KV gets no zero-filled hole.
    void restore_mtp_job(MtpJob& j) {
        if (j.s == nullptr || !j.s->active) return;
        const size_t row_bytes = size_t(graph->config().dim) * sizeof(uint16_t);
        append_mtp_catchup(*j.s, j.catchup_pos0, j.catchup_toks, j.catchup_h);
        if (!j.toks.empty() && j.h_row >= 0) {
            const auto first = graph->trunk_hidden_row_bytes(static_cast<uint32_t>(j.h_row));
            if (!first.empty()) {
                append_mtp_catchup(*j.s, j.pos0, j.toks, {first.data(), j.toks.size() * row_bytes});
            }
        }
        j.s->ndraft                 = 0;
        j.s->round_used_sampled_win = false;
        j.s->last_draft_ms          = 0.0;
    }

    // Reserves the MTP KV rows of one job, dropping its draft first if only the draft rows do not fit.
    bool reserve_mtp_job(MtpJob& j) {
        auto&          pool  = graph->state_pool();
        const bool     catch_up = !j.catchup_toks.empty();
        const uint32_t begin = catch_up ? j.catchup_pos0 : j.pos0;
        const uint32_t end   = j.toks.empty() ? j.catchup_pos0 + static_cast<uint32_t>(j.catchup_toks.size())
                                              : j.pos0 + static_cast<uint32_t>(j.toks.size());
        if (j.want && !j.toks.empty() && pool.ensure_writable(j.s->slot, begin, end + spec_k - 1u).ok()) return true;
        if (!pool.ensure_writable(j.s->slot, begin, end).ok()) return false;
        j.want = false;
        return true;
    }

    void append_mtp_catchup(ActiveSeq& s,
                            uint32_t pos0,
                            std::span<const int32_t> toks,
                            std::span<const uint8_t> h_rows) {
        nc_append_mtp_catchup(s.mtp_catchup_pos0, s.mtp_catchup_toks, s.mtp_catchup_h, pos0, toks, h_rows,
                              size_t(graph->config().dim) * sizeof(uint16_t), mtp_catchup_cap());
    }

    // Fills `s.vin[1..]` from a train-free drafter (MorphSpec with neural-EMA cost gate, ContextCopy fallback,
    // then opt-in token recycler). Returns false when neural MTP should draft instead.
    bool try_trainfree_draft(ActiveSeq& s, bool allow_neural_mtp = true) {
        if (seq_is_sampled(s) || !seq_can_spec(s) || spec_k == 0u) return false;
        const uint32_t cur_len = graph->state_pool().seq_len(s.slot);
        if (cur_len + 2u > ecfg.max_model_len) return false;
        const uint32_t room  = ecfg.max_model_len - cur_len - 1u;
        const uint32_t max_k = std::min<uint32_t>(spec_k, room);
        if (max_k == 0u) return false;
        // Deeper than MTP only when this is the sole sequence (the 8-row verify is rows-exact either way).
        const uint32_t deep_k = count_effective_concurrent_seqs() <= 1u ? std::min<uint32_t>(verify_k, room) : max_k;

        int32_t  drafts[kMaxTrainFreeDepth]{};
        uint32_t k             = 0u;
        bool     from_recycler = false;
        bool     from_morph    = false;
        const bool has_neural  = allow_neural_mtp && graph->mtp_enabled();
        if (s.morph != nullptr) {
            double exp_acc = 0.0;
            const double margin = double(s.morph->config().neural_bypass_margin);
            if (graph->w7_flags().r2_cost_plan && graph->w7_flags().r3_planner) {
                float probs[kMaxTrainFreeDepth]{};
                const uint32_t mk = s.morph->propose_chain_with_probs(
                    std::span<int32_t>(drafts, deep_k), std::span<float>(probs, deep_k), &exp_acc);
                k = nc_plan_morph_depth_into(
                    std::span<const float>(probs, mk), has_neural ? max_k : 0u, double(s.neural_rate.value()),
                    spec_latency, &planner_scratch, &planner_plan, spec_latency.catchup_ms_per_row, margin);
            } else if (graph->w7_flags().r2_cost_plan) {
                const uint32_t mk = s.morph->propose_chain(std::span<int32_t>(drafts, deep_k), &exp_acc);
                k = nc_plan_morph_depth(mk, exp_acc, has_neural ? max_k : 0u, double(s.neural_rate.value()),
                                        spec_latency, margin);
            } else {
                const uint32_t mk = s.morph->propose_chain(std::span<int32_t>(drafts, deep_k), &exp_acc);
                const double v_base = std::max(0.5, s.verify_ms_ema * 0.80);
                const double v_row  = std::max(0.05, (s.verify_ms_ema * 0.20) / double(std::max<uint32_t>(1u, spec_k)));
                if (nc_morph_should_bypass_neural(mk, max_k, exp_acc, has_neural, s.neural_mtp_ema,
                                                  v_base, v_row, s.neural_draft_ms_ema, margin)) {
                    k = mk;
                }
            }
            from_morph = k > 0u;
        }
        if (k == 0u && nc_context_copy_enabled() && s.context_copy) {
            // A copy chain has no calibrated confidence: go deep only right after a fully accepted one.
            k = s.context_copy->propose(drafts, s.copy_proven ? deep_k : max_k);
        }
        if (k == 0u && s.recycler) {
            if (s.recycler_cooldown > 0u) {
                --s.recycler_cooldown;
                return false;
            }
            const uint32_t n = s.recycler->propose(drafts, max_k);
            k = nc_recycler_confident_len(*s.recycler, std::span<const int32_t>(drafts, n));
            if (k < std::min(kNcRecyclerMinDraft, max_k)) return false;
            from_recycler = true;
        }
        if (k == 0u) return false;

        const uint32_t V = graph->vocab_size();
        for (uint32_t j = 0u; j < k; ++j) {
            if (drafts[j] < 0 || static_cast<uint32_t>(drafts[j]) >= V) return false;
        }
        for (uint32_t j = 0u; j < k; ++j) {
            s.vin[1u + j] = drafts[j];
        }
        s.ndraft                  = k;
        s.draft_from_morph        = from_morph;
        s.draft_from_context_copy = !from_recycler && !from_morph;
        s.draft_from_recycler     = from_recycler;
        s.cc_proposed             = k;
        s.round_used_sampled_win  = false;
        s.last_draft_ms           = 0.0;
        if (from_morph) {
            morph_spec_steps.fetch_add(1u, std::memory_order_relaxed);
            morph_spec_proposed.fetch_add(k, std::memory_order_relaxed);
        } else if (from_recycler) {
            recycler_steps.fetch_add(1u, std::memory_order_relaxed);
            recycler_proposed.fetch_add(k, std::memory_order_relaxed);
        } else {
            context_copy_steps.fetch_add(1u, std::memory_order_relaxed);
            context_copy_proposed.fetch_add(k, std::memory_order_relaxed);
        }
        return true;
    }

    bool cancelled(const ActiveSeq& s) const noexcept {
        return s.req.cancel_flag && s.req.cancel_flag->load(std::memory_order_relaxed);
    }

    bool is_stop(const ActiveSeq& s, int32_t tok) const noexcept {
        return nc_is_stop_token(tok, s.completion, s.req.sampling.min_tokens, s.req.sampling.ignore_eos,
                                eos_ids, s.req.sampling.stop_token_ids);
    }

    bool seq_is_sampled(const ActiveSeq& s) const noexcept {
        return s.req.sampling.temperature > 0.0f;
    }

    bool seq_can_spec(const ActiveSeq& s) const noexcept {
        if (spec_k == 0u || !runtime_spec.load(std::memory_order_relaxed)) return false;
        if (!seq_is_sampled(s)) {
            return s.req.sampling.logit_bias.empty();
        }
        return ecfg.spec.sampled_spec && nc_sampled_mtp_enabled();
    }

    uint32_t count_effective_concurrent_seqs() const noexcept {
        uint32_t active_n = 0;
        for (const ActiveSeq& s : seqs) {
            if (s.active) ++active_n;
        }
        uint32_t queued_n = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            queued_n = static_cast<uint32_t>(queue.size());
        }
        return std::min<uint32_t>(static_cast<uint32_t>(seqs.size()), active_n + queued_n);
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

        if (s.morph != nullptr && morph_corpus != nullptr) {
            if (r == FinishReason::Length && toks != nullptr && n > 0u) {
                s.morph_all_tokens.insert(s.morph_all_tokens.end(), toks, toks + n);
            }
            if ((r == FinishReason::Stop || r == FinishReason::Length) && !s.morph_all_tokens.empty()) {
                morph_corpus->publish_sequence(s.morph_all_tokens);
                morph_corpus_pubs.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        s.active = false;
        s.req    = GenerationRequest{};
        s.pending_mtp_h.clear();
        s.context_copy.reset();
        s.recent_seeds.clear();
        s.mtp_catchup_toks.clear();
        s.mtp_catchup_h.clear();
        s.draft_from_context_copy = false;
        s.draft_from_recycler     = false;
        s.draft_from_morph        = false;
        s.copy_proven             = false;
        s.morph                   = nullptr;
        s.morph_all_tokens.clear();
        s.recycler.reset();
        s.cc_proposed             = 0u;
        for (auto& d : s.draft_dists) d.entries.clear();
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
        if (tok == kTokThinkEnd) {
            bool force = false;
            (void)s.think.bias(&force);
            if (force) think_guard_forced.fetch_add(1u, std::memory_order_relaxed);
        }
        s.think.observe(tok);
        s.m.reasoning_tokens = s.think.used;
        const uint32_t ctx_len = (committed_len != ~0u) ? committed_len : graph->state_pool().seq_len(s.slot);
        if (s.completion >= s.req.sampling.max_tokens || ctx_len + 1u >= ecfg.max_model_len) {
            finish_seq(s, FinishReason::Length, &tok, 1u, "");
            return;
        }
        s.anchor = tok;
        if (s.morph != nullptr) {
            s.morph->ingest_committed(std::span<const int32_t>(&tok, 1u));
            s.morph_all_tokens.push_back(tok);
        }
        if (s.context_copy) {
            s.context_copy->ingest(&tok, 1u);
        }
        record_recent_seed(s, tok);
        if (s.recycler) {
            if (s.recycler->cursor_token() >= 0) {
                s.recycler->observe_verified_step(s.recycler->cursor_token(), tok);
            }
            s.recycler->ingest(&tok, 1u);
        }
        if (s.cb) {
            TokenStreamEvent ev;
            ev.token_ids.push_back(tok);
            s.cb(ev);
        }
    }


    void run_mtp(std::vector<MtpJob>& jobs) {
        if (jobs.empty() || !graph->mtp_enabled()) return;
        const bool can_draft = spec_k > 0u && runtime_spec.load(std::memory_order_relaxed);
        const auto t_mtp0    = Clock::now();
        const size_t row_bytes = size_t(graph->config().dim) * sizeof(uint16_t);

        // An exhausted page pool skips only the job that cannot grow, not the whole MTP batch.
        std::erase_if(jobs, [&](MtpJob& j) {
            if (!can_draft) j.want = false;
            if (reserve_mtp_job(j)) return false;
            restore_mtp_job(j);
            return true;
        });

        uint32_t total_cur_toks = 0u;
        for (const auto& j : jobs) total_cur_toks += static_cast<uint32_t>(j.toks.size());
        uint32_t staged_budget = (graph->max_tokens() > total_cur_toks) ? (graph->max_tokens() - total_cur_toks) : 0u;

        std::vector<NcMtpSeq> req;
        req.reserve(jobs.size() * 2u);
        std::vector<uint32_t> job_req_idx(jobs.size(), 0u);
        uint32_t n_want        = 0u;
        uint32_t staged_cursor = 0u;

        for (size_t i = 0; i < jobs.size(); ++i) {
            MtpJob& j = jobs[i];

            if (!j.catchup_toks.empty()) {
                if (j.catchup_toks.size() > staged_budget) {
                    const size_t drop = j.catchup_toks.size() - staged_budget;
                    j.catchup_toks.erase(j.catchup_toks.begin(),
                                         j.catchup_toks.begin() + static_cast<std::ptrdiff_t>(drop));
                    j.catchup_h.erase(j.catchup_h.begin(),
                                      j.catchup_h.begin() + static_cast<std::ptrdiff_t>(drop * row_bytes));
                    j.catchup_pos0 += static_cast<uint32_t>(drop);
                }
            }

            const bool has_catchup = !j.catchup_toks.empty() &&
                                     (j.catchup_h.size() == j.catchup_toks.size() * row_bytes);
            const uint32_t first_mtp_pos = has_catchup ? j.catchup_pos0 : j.pos0;
            if (first_mtp_pos > j.s->mtp_kv_pos &&
                graph->state_pool().ensure_writable(j.s->slot, j.s->mtp_kv_pos, first_mtp_pos).ok()) {
                graph->state_pool().clear_dsa_layer_range(
                    j.s->slot, graph->config().num_dsa, j.s->mtp_kv_pos, first_mtp_pos);
            }
            if (has_catchup) {
                const uint32_t c_rows = static_cast<uint32_t>(j.catchup_toks.size());
                graph->stage_mtp_prev_hidden_rows(j.catchup_h, c_rows, staged_cursor);
                NcMtpSeq pseq{};
                pseq.slot          = j.s->slot;
                pseq.pos0          = j.catchup_pos0;
                pseq.tokens        = j.catchup_toks;
                pseq.h_row         = -1;
                pseq.want_draft    = false;
                pseq.from_staged_h = true;
                pseq.staged_h_row0 = staged_cursor;
                req.push_back(pseq);
                staged_cursor += c_rows;
                staged_budget -= c_rows;
            }
            if (!j.toks.empty()) {
                NcMtpSeq mseq{};
                mseq.slot       = j.s->slot;
                mseq.pos0       = j.pos0;
                mseq.tokens     = j.toks;
                mseq.h_row      = j.h_row;
                mseq.want_draft = j.want;
                job_req_idx[i]  = static_cast<uint32_t>(req.size());
                req.push_back(mseq);
                if (j.want) ++n_want;
            }
        }
        if (req.empty()) return;
        if (n_want > 0u) {
            mtp_neural_draft_calls.fetch_add(1u, std::memory_order_relaxed);
        }

        // All-greedy rounds can draft every depth in one command buffer. Sampled sequences need CPU-side
        // distributions between depths, and sequences at the context limit stop early, so both use the loop below.
        bool chain = graph->w7_flags().mtp_chain && spec_k > 1u && n_want > 0u;
        for (const MtpJob& j : jobs) {
            if (!j.want || j.toks.empty()) continue;
            const uint32_t last = j.pos0 + static_cast<uint32_t>(j.toks.size()) - 1u;
            if (seq_is_sampled(*j.s) || last + spec_k + 1u >= ecfg.max_model_len) chain = false;
        }
        const uint32_t depth_now = chain ? spec_k : 1u;
        std::vector<int32_t> drafts(size_t(n_want) * depth_now, 0);
        Status st = graph->mtp_forward(req, drafts, depth_now);
        if (!st.ok()) {
            for (auto& j : jobs) restore_mtp_job(j);
            return;
        }

        for (auto& j : jobs) {
            if (!j.toks.empty()) {
                j.s->mtp_kv_pos = j.pos0 + static_cast<uint32_t>(j.toks.size());
            } else if (!j.catchup_toks.empty()) {
                j.s->mtp_kv_pos = j.catchup_pos0 + static_cast<uint32_t>(j.catchup_toks.size());
            }
        }
        if (n_want == 0u) {
            uint32_t catchup_rows = 0u;
            for (const auto& r : req) catchup_rows += static_cast<uint32_t>(r.tokens.size());
            if (catchup_rows > 0u) spec_latency.observe_catchup(catchup_rows, ms_since(t_mtp0));
            return;
        }

        if (chain) {
            const double draft_ms = ms_since(t_mtp0);
            uint32_t     i        = 0;
            for (MtpJob& j : jobs) {
                if (!j.want || j.toks.empty()) continue;
                for (uint32_t d = 0; d < spec_k; ++d) j.s->vin[1u + d] = drafts[size_t(d) * n_want + i];
                j.s->ndraft                 = spec_k;
                j.s->round_used_sampled_win = false;
                j.s->last_draft_ms          = draft_ms;
                ++i;
            }
            return;
        }

        const uint32_t V = graph->vocab_size();
        std::vector<ActiveSeq*> live;
        std::vector<uint32_t>   prev_idx;
        std::vector<uint32_t>   last_pos;
        uint32_t di = 0;

        for (size_t i = 0; i < jobs.size(); ++i) {
            if (!jobs[i].want || jobs[i].toks.empty()) continue;
            ActiveSeq* s = jobs[i].s;
            s->ndraft                 = 0;
            s->round_used_sampled_win = false;
            const uint32_t cur_last   = jobs[i].pos0 + static_cast<uint32_t>(jobs[i].toks.size()) - 1u;

            if (!seq_is_sampled(*s)) {
                s->vin[1] = drafts[di];
                s->ndraft = 1u;
                live.push_back(s);
                prev_idx.push_back(job_req_idx[i]);
                last_pos.push_back(cur_last);
            } else {
                const float* d_lg = graph->logits_row_ptr(di);
                s->sampled_win.start(spec_k);
                s->round_used_sampled_win = true;
                const double conf = armature::cache::untempered_max_prob(std::span<const float>(d_lg, V));
                if (s->sampled_win.draw(conf)) {
                    SamplingParams dsp = s->req.sampling;
                    dsp.temperature    = std::max(
                        1e-6f,
                        static_cast<float>(s->sampled_win.draft_temperature(double(s->req.sampling.temperature))));
                    const bool    ztp  = s->sampled_win.config().zero_top_p_keeps_one;
                    const int32_t dtok = host_sampler.sample_draft(
                        d_lg, V, dsp, s->seed, static_cast<uint64_t>(cur_last) + 1u, &s->rng, ztp, s->draft_dists[0]);
                    if (dtok >= 0) {
                        s->vin[1] = dtok;
                        s->ndraft = 1u;
                        live.push_back(s);
                        prev_idx.push_back(job_req_idx[i]);
                        last_pos.push_back(cur_last);
                    }
                }
            }
            ++di;
        }

        for (uint32_t depth = 1u; depth < spec_k && !live.empty(); ++depth) {
            std::vector<int32_t>    one_tok(live.size(), 0);
            std::vector<NcMtpSeq>   creq;
            std::vector<ActiveSeq*> clive;
            std::vector<uint32_t>   cpos;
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
                creq.push_back(ms);
                clive.push_back(live[i]);
                cpos.push_back(p);
            }
            if (creq.empty()) break;
            std::vector<int32_t> cd(creq.size(), 0);
            st = graph->mtp_forward(creq, cd);
            if (!st.ok()) break;

            std::vector<ActiveSeq*> nlive;
            std::vector<uint32_t>   nprev;
            std::vector<uint32_t>   npos;
            for (size_t i = 0; i < clive.size(); ++i) {
                ActiveSeq* s = clive[i];
                if (!seq_is_sampled(*s)) {
                    s->vin[1u + depth] = cd[i];
                    s->ndraft          = depth + 1u;
                    nlive.push_back(s);
                    nprev.push_back(static_cast<uint32_t>(i));
                    npos.push_back(cpos[i]);
                } else {
                    const float* d_lg = graph->logits_row_ptr(static_cast<uint32_t>(i));
                    const double conf = armature::cache::untempered_max_prob(std::span<const float>(d_lg, V));
                    if (s->sampled_win.draw(conf)) {
                        SamplingParams dsp = s->req.sampling;
                        dsp.temperature    = std::max(
                            1e-6f,
                            static_cast<float>(s->sampled_win.draft_temperature(double(s->req.sampling.temperature))));
                        const bool    ztp  = s->sampled_win.config().zero_top_p_keeps_one;
                        const int32_t dtok = host_sampler.sample_draft(
                            d_lg, V, dsp, s->seed, static_cast<uint64_t>(cpos[i]) + 1u, &s->rng, ztp,
                            s->draft_dists[depth]);
                        if (dtok >= 0) {
                            s->vin[1u + depth] = dtok;
                            s->ndraft          = depth + 1u;
                            nlive.push_back(s);
                            nprev.push_back(static_cast<uint32_t>(i));
                            npos.push_back(cpos[i]);
                        }
                    }
                }
            }
            live     = std::move(nlive);
            prev_idx = std::move(nprev);
            last_pos = std::move(npos);
        }

        const double draft_ms = ms_since(t_mtp0);
        for (auto& j : jobs) {
            if (j.want) j.s->last_draft_ms = draft_ms;
        }
    }

    Status run_plp(const std::vector<int32_t>& tokens, uint32_t top_k, PromptLogprobsResult* out) {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "run_plp: null out");
        }
        NCG_TRY(nc_validate_prompt_tokens(tokens, graph->vocab_size(), graph->state_pool().max_model_len()));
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

    void note_prefix_hit(ActiveSeq& s, uint32_t n, armature::cache::RecurrentEntryMeta meta) {
        s.prefill_pos     = n;
        s.m.cached_tokens = n;
        s.mtp_kv_pos      = n - 1u;
        if (graph->mtp_enabled() && meta.extra_meta.size() == size_t(graph->config().dim) * sizeof(uint16_t)) {
            s.pending_mtp_h     = std::move(meta.extra_meta);
            s.has_pending_mtp_h = true;
        }
        prefix_hits_toks.fetch_add(n, std::memory_order_relaxed);
    }

    void admit_seq_prefix_cache(ActiveSeq& s) {
        const uint32_t plen = static_cast<uint32_t>(s.req.prompt_tokens.size());
        const uint32_t pt   = graph->state_pool().page_tokens();
        if (!prefix_cache_on || plen == 0u || pt == 0u) return;

        const size_t raw_sys = chat_tmpl ? chat_tmpl->leading_system_tokens(s.req.prompt_tokens) : 0u;
        if (raw_sys >= kMinPinnedSystemTokens && plen > pt) {
            const uint32_t cand = static_cast<uint32_t>((std::min<size_t>(raw_sys, plen - 1u) / pt) * pt);
            if (cand >= kMinPinnedSystemTokens && cand < plen) s.sys_snap_target = cand;
        }
        if (plen > pt) {
            const uint32_t full = ((plen - 1u) / pt) * pt;
            if (min_cache_tokens > 0u && full < min_cache_tokens) {
                prefix_short_skips.fetch_add(1u, std::memory_order_relaxed);
            } else {
                s.full_snap_target = full;
            }
        }

        prefix_queries_toks.fetch_add(plen, std::memory_order_relaxed);
        if (plen <= pt) return;

        NcStatePool& pool = graph->state_pool();
        const std::span<const int32_t> prompt(s.req.prompt_tokens);
        size_t l1 = pool.snapshots_enabled() ? pool.find_snapshot(prompt, plen - 1u) : 0u;
        if (l1 > 0u && prefix_cache.is_open()) {
            // Read L2 only for a longer prefix than L1 already has.
            for (size_t n = ((plen - 1u) / pt) * pt; n > l1; n -= pt) {
                if (prefix_cache.contains(prompt.first(n))) {
                    l1 = 0u;
                    break;
                }
            }
        }
        if (l1 > 0u) {
            armature::cache::RecurrentEntryMeta meta;
            bool pinned = false;
            if (pool.restore_snapshot(s.slot, prompt.first(l1), &meta, &pinned).ok()) {
                note_prefix_hit(s, static_cast<uint32_t>(l1), std::move(meta));
                if (l1 == s.sys_snap_target && !pinned) {
                    (void)pool.pin_snapshot(prompt.first(l1));
                    if (prefix_cache.is_open()) (void)prefix_cache.pin(prompt.first(l1));
                }
                return;
            }
        }
        if (!prefix_cache.is_open()) return;

        armature::cache::RecurrentPrefixMatch match{};
        Status lst = prefix_cache.lookup_longest(s.req.prompt_tokens, plen - 1u, &match);
        if (!lst.ok() || match.matched_tokens == 0u || (match.matched_tokens % pt) != 0u ||
            match.matched_tokens >= plen) {
            return;
        }

        const uint32_t m_toks = static_cast<uint32_t>(match.matched_tokens);
        if (!graph->state_pool().import_prefix_snapshot(s.slot, m_toks, match.bytes()).ok()) {
            graph->state_pool().reset_slot(s.slot);
            return;
        }

        if (pool.snapshots_enabled()) {
            (void)pool.capture_snapshot(s.slot, prompt.first(m_toks), match.meta,
                                        match.pinned || m_toks == s.sys_snap_target);
        }
        note_prefix_hit(s, m_toks, std::move(match.meta));

        if (s.sys_snap_target > 0u && m_toks == s.sys_snap_target && !match.pinned) {
            (void)prefix_cache.pin(std::span<const int32_t>(s.req.prompt_tokens.data(), s.sys_snap_target));
        }

        if (match.from_ssd) {
            ssd_hits.fetch_add(1u, std::memory_order_relaxed);
            ssd_read_bytes.fetch_add(match.ssd_bytes, std::memory_order_relaxed);
            ssd_read_ns.fetch_add(static_cast<uint64_t>(match.ssd_secs * 1e9), std::memory_order_relaxed);
            s.m.ssd_read_bytes = match.ssd_bytes;
            s.m.ssd_load_ms    = match.ssd_secs * 1e3;
        }
    }

    void maybe_capture_prefix_snapshot_at(ActiveSeq& s,
                                          uint32_t pos_done,
                                          bool from_checkpoint,
                                          std::span<const uint8_t> h_meta) {
        if (!prefix_cache_on) return;
        const bool is_sys  = (s.sys_snap_target > 0u && pos_done == s.sys_snap_target);
        const bool is_full = (s.full_snap_target > 0u && pos_done == s.full_snap_target);
        if (!is_sys && !is_full) return;

        armature::cache::RecurrentEntryMeta meta{};
        meta.user_meta[0] = pos_done;
        meta.user_meta[1] = graph->mtp_enabled() ? 1u : 0u;
        if (graph->mtp_enabled() && !h_meta.empty() &&
            h_meta.size() <= armature::cache::kRecurrentMaxExtraMetaBytes) {
            meta.extra_meta.assign(h_meta.begin(), h_meta.end());
        }
        const std::span<const int32_t> toks(s.req.prompt_tokens.data(), pos_done);
        if (graph->state_pool().snapshots_enabled()) {
            if (from_checkpoint) {
                (void)graph->state_pool().capture_checkpoint_snapshot(s.slot, toks, meta, /*pinned=*/is_sys);
            } else {
                (void)graph->state_pool().capture_snapshot(s.slot, toks, meta, /*pinned=*/is_sys);
            }
        }
        if (!prefix_cache.is_open()) return;

        // Serialize the DSA pages only for the tiers that need bytes (SSD, or the rollback RAM tier).
        const size_t nbytes = graph->state_pool().prefix_snapshot_bytes(pos_done);
        if (nbytes == 0u) return;
        snap_staging.resize(nbytes);
        const Status est = from_checkpoint
            ? graph->state_pool().export_checkpoint_prefix_snapshot(s.slot, pos_done, snap_staging)
            : graph->state_pool().export_prefix_snapshot(s.slot, pos_done, snap_staging);
        if (!est.ok()) return;

        (void)prefix_cache.put(toks, snap_staging, meta, /*pinned=*/is_sys);
    }

    void maybe_capture_prefix_snapshot(ActiveSeq& s, uint32_t pos_done) {
        const std::span<const uint8_t> h_meta =
            s.has_pending_mtp_h ? std::span<const uint8_t>(s.pending_mtp_h) : std::span<const uint8_t>{};
        maybe_capture_prefix_snapshot_at(s, pos_done, /*from_checkpoint=*/false, h_meta);
    }

    // Context copy costs no draft forward, so it can also run with a few concurrent sequences, where neural MTP
    // is bypassed. It stops where NAX batch decode starts: verify rows need the rows-exact kernels.
    bool batch_allows_copy_only(uint32_t n) const noexcept {
        const NcW7Flags& f = graph->w7_flags();
        return f.batch_cc && spec_k > 0u && n > 1u && runtime_spec.load(std::memory_order_relaxed) &&
               (!f.batch_nax || ecfg.strict_rows_exact || n < kNcBatchNaxMinSeqs);
    }

    bool kv_headroom_for(size_t prompt_len) const {
        const NcStatePool& pool = graph->state_pool();
        const uint64_t     pt   = pool.page_tokens();
        dynamo::cache::KvAdmissionLoad load;
        for (const ActiveSeq& s : seqs) {
            if (!s.active) continue;
            const uint64_t rows = uint64_t(s.req.prompt_tokens.size()) + s.completion + 1u;
            load.add(dynamo::cache::kv_pages_for(pool.seq_len(s.slot), pt), dynamo::cache::kv_pages_for(rows, pt));
        }
        return dynamo::cache::kv_admission_allowed(dynamo::cache::kv_pages_for(uint64_t(prompt_len) + 1u, pt), load,
                                                   pool.num_pages(), pool.free_pages());
    }

    void step_once() {
        // 1. Drain cancellations & admit waiting requests
        std::vector<uint32_t>   newly_admitted;
        std::vector<PendingReq> empty_budget;  // max_tokens == 0: finished without a slot
        {
            std::lock_guard<std::mutex> lk(mu);
            while (!queue.empty()) {
                if (queue.front().req.sampling.max_tokens == 0) {
                    empty_budget.push_back(std::move(queue.front()));
                    queue.pop_front();
                    continue;
                }
                // Strict FIFO: a request the page pool cannot hold next to the running ones keeps waiting.
                if (!kv_headroom_for(queue.front().req.prompt_tokens.size())) break;
                uint32_t slot = 0;
                if (!graph->state_pool().acquire_any_slot(&slot).ok()) break;
                PendingReq pr = std::move(queue.front());
                queue.pop_front();
                ActiveSeq& s      = seqs[slot];
                s                 = ActiveSeq{};
                s.active          = true;
                s.slot            = slot;
                s.order           = next_order++;
                s.req             = std::move(pr.req);
                s.cb              = std::move(pr.cb);
                s.t_admit         = Clock::now();
                s.m.prompt_tokens = static_cast<uint32_t>(s.req.prompt_tokens.size());
                s.seed            = dynamo::cache::resolve_engine_request_seed(s.req.sampling, s.req.request_id);
                s.rng             = s.seed;
                active_cnt.fetch_add(1u, std::memory_order_relaxed);
                prompt_tokens_total.fetch_add(s.req.prompt_tokens.size(), std::memory_order_relaxed);
                newly_admitted.push_back(slot);
            }
        }
        for (PendingReq& pr : empty_budget) {
            prompt_tokens_total.fetch_add(pr.req.prompt_tokens.size(), std::memory_order_relaxed);
            TokenStreamEvent ev;
            ev.finish_reason         = FinishReason::Length;
            ev.metrics.prompt_tokens = static_cast<uint32_t>(pr.req.prompt_tokens.size());
            if (pr.cb) pr.cb(ev);
        }
        for (uint32_t slot : newly_admitted) {
            if (seqs[slot].active) {
                init_seq_context_copy(seqs[slot]);
                init_seq_think_guard(seqs[slot]);
                admit_seq_prefix_cache(seqs[slot]);
            }
        }
        if (!newly_admitted.empty()) publish_slots();

        for (ActiveSeq& s : seqs) {
            if (s.active && cancelled(s)) {
                finish_seq(s, FinishReason::Cancelled, nullptr, 0u, "cancelled");
            }
        }

        // 2. Decode / verify step over all decoding slots (rows-exact, except plain decode of large batches)
        const uint32_t active_batch_seqs = count_effective_concurrent_seqs();
        const bool     guard_on          = nc_batch_mtp_guard_enabled();
        const bool     batch_allows_mtp  = nc_batch_allows_mtp(
            runtime_spec.load(std::memory_order_relaxed), spec_k, active_batch_seqs, guard_on);

        dec_who.clear();
        dec_in.clear();
        dec_base_len.clear();
        bool                    all_greedy = true;

        for (ActiveSeq& s : seqs) {
            if (!s.active || s.prefilling) continue;
            const bool     can_spec = seq_can_spec(s) &&
                (batch_allows_mtp || (batch_allows_copy_only(active_batch_seqs) &&
                                      (s.draft_from_context_copy || s.draft_from_recycler || s.draft_from_morph)));
            const bool     do_spec  = can_spec && s.ndraft > 0u;
            const uint32_t base_len = graph->state_pool().seq_len(s.slot);
            // Reserve this slot's KV rows before joining the batch, so an exhausted page pool fails only this
            // request instead of the whole `forward`. A draft that does not fit falls back to a 1-row step.
            bool spec_fits = do_spec && base_len + 1u + s.ndraft <= ecfg.max_model_len;
            if (spec_fits) {
                spec_fits = graph->state_pool().ensure_writable(s.slot, base_len, base_len + 1u + s.ndraft).ok();
            }
            if (!spec_fits && base_len < ecfg.max_model_len) {
                const Status cap = graph->state_pool().ensure_writable(s.slot, base_len, base_len + 1u);
                if (!cap.ok()) {
                    finish_seq(s, FinishReason::Error, nullptr, 0u, cap.message);
                    continue;
                }
            }
            if (spec_fits) {
                s.vin[0] = s.anchor;
                NcSeqInput in{};
                in.slot       = s.slot;
                in.tokens     = std::span<const int32_t>(s.vin.data(), 1u + s.ndraft);
                in.all_logits = true;
                in.verify     = true;
                in.seed_hints = s.recent_seeds;
                in.no_early_reject =
                    s.think.enabled &&
                    (s.think.in_reasoning ||
                     std::find(in.tokens.begin() + 1, in.tokens.end(), kTokThink) != in.tokens.end());
                dec_who.push_back(&s);
                dec_in.push_back(in);
                dec_base_len.push_back(base_len);
                if (seq_is_sampled(s) || !s.req.sampling.logit_bias.empty()) {
                    all_greedy = false;
                }
            } else {
                if (!can_spec) s.round_used_sampled_win = false;
                s.draft_from_context_copy = false;
                s.draft_from_recycler     = false;
                s.draft_from_morph        = false;
                s.cc_proposed             = 0u;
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
                if (seq_is_sampled(s) || !s.req.sampling.logit_bias.empty()) {
                    all_greedy = false;
                }
            }
        }

        if (!dec_who.empty()) {
            const auto t0 = Clock::now();
            NcForwardResult res;
            const bool any_verify = std::any_of(dec_in.begin(), dec_in.end(),
                                                [](const NcSeqInput& in) { return in.verify; });
            const bool batch_nax  = graph->w7_flags().batch_nax && !ecfg.strict_rows_exact && !any_verify &&
                                    dec_in.size() >= kNcBatchNaxMinSeqs;
            Status st = graph->forward(dec_in, all_greedy, /*force_rows_exact=*/!batch_nax, &res);
            const auto   dt     = Clock::now() - t0;
            const double dec_ms = std::chrono::duration<double, std::milli>(dt).count();
            gpu_step_ns.fetch_add(
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count()),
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
                    ActiveSeq&     s    = *dec_who[i];
                    const uint32_t n_in = static_cast<uint32_t>(dec_in[i].tokens.size());

                    if (dec_in[i].verify) {
                        const uint32_t K        = s.ndraft;
                        uint32_t       accepted = 1u;
                        std::vector<int32_t> emitted;
                        emitted.reserve(1u + K);

                        // Guard state advances along the accepted draft prefix, row by row.
                        NcThinkGuard tg = s.think;
                        if (!seq_is_sampled(s)) {
                            for (uint32_t j = 0; j < 1u + K; ++j) {
                                const int32_t tok =
                                    pick_token(s, tg, row_cursor + j, all_greedy, static_cast<uint64_t>(dec_base_len[i]) + j);
                                tg.observe(tok);
                                emitted.push_back(tok);
                                if (j < K && tok == s.vin[1u + j]) {
                                    ++accepted;
                                } else {
                                    break;
                                }
                            }
                        } else {
                            for (uint32_t j = 0; j < K; ++j) {
                                target_dist_into(s, tg, row_cursor + j, host_sampler.work_dist());
                                const dynamo::cache::HostVerifyStepResult vres = host_sampler.verify_draft_row(
                                    host_sampler.work_dist(), s.draft_dists[j], s.vin[1u + j], s.seed,
                                    static_cast<uint64_t>(dec_base_len[i]) + j, &s.rng);
                                tg.observe(vres.token);
                                emitted.push_back(vres.token);
                                if (vres.accepted) {
                                    ++accepted;
                                } else {
                                    break;
                                }
                            }
                            if (accepted == 1u + K) {
                                target_dist_into(s, tg, row_cursor + K, host_sampler.work_dist());
                                const int32_t btok = host_sampler.sample_bonus_row(
                                    host_sampler.work_dist(), s.seed, static_cast<uint64_t>(dec_base_len[i]) + K, &s.rng);
                                emitted.push_back(btok);
                            }
                            if (s.round_used_sampled_win) {
                                s.sampled_win.observe(accepted - 1u, dec_ms + s.last_draft_ms);
                                s.round_used_sampled_win = false;
                            }
                        }

                        // Nothing past the first stop token / token budget counts as accepted or enters history.
                        accepted = nc_deliverable_count(
                            std::span<const int32_t>(emitted.data(), accepted), s.completion,
                            s.req.sampling.max_tokens, s.req.sampling.min_tokens, s.req.sampling.ignore_eos,
                            eos_ids, s.req.sampling.stop_token_ids);
                        emitted.resize(accepted);

                        if (!seq_is_sampled(s) && s.morph != nullptr) {
                            const uint64_t learned_before = s.morph->stats().verify_rows_learned;
                            if (all_greedy && !dec_in[i].no_early_reject) {
                                const uint32_t valid_rows = (dec_who.size() == 1u)
                                    ? std::min<uint32_t>(1u + K, res.num_logit_rows)
                                    : (1u + K);
                                const uint64_t valid_mask = (valid_rows >= 64u) ? ~0ULL : ((1ULL << valid_rows) - 1ULL);
                                std::array<int32_t, 1u + kMaxTrainFreeDepth> row_argmax{};
                                for (uint32_t r = 0; r < valid_rows; ++r) {
                                    row_argmax[r] = graph->greedy_ids_ptr()[row_cursor + r];
                                }
                                s.morph->observe_verify_greedy(
                                    std::span<const int32_t>(s.vin.data() + 1, K),
                                    std::span<const int32_t>(row_argmax.data(), 1u + K),
                                    accepted - 1u,
                                    valid_mask);
                            } else {
                                const uint64_t valid_mask = (accepted >= 64u) ? ~0ULL : ((1ULL << accepted) - 1ULL);
                                s.morph->observe_verify_greedy(
                                    std::span<const int32_t>(s.vin.data() + 1, K),
                                    emitted,
                                    accepted - 1u,
                                    valid_mask);
                            }
                            morph_verify_learned.fetch_add(
                                s.morph->stats().verify_rows_learned - learned_before, std::memory_order_relaxed);
                        }

                        const bool was_neural_mtp =
                            !s.draft_from_morph && !s.draft_from_context_copy && !s.draft_from_recycler;
                        if (dec_ms > 0.0) {
                            s.verify_ms_ema = 0.8 * s.verify_ms_ema + 0.2 * dec_ms;
                            if (dec_who.size() == 1u) spec_latency.observe_verify(1u + K, dec_ms);
                        }
                        if (was_neural_mtp && K > 0u) {
                            s.neural_rate.observe(K, accepted - 1u);
                            spec_latency.observe_draft(K, s.last_draft_ms);
                        }
                        if (s.draft_from_context_copy) s.copy_proven = accepted == 1u + K;
                        if (was_neural_mtp && K > 0u) {
                            const double acc_d = double(accepted - 1u);
                            s.neural_mtp_ema = s.has_neural_mtp_ema ? (0.8 * s.neural_mtp_ema + 0.2 * acc_d) : acc_d;
                            s.has_neural_mtp_ema = true;
                            if (s.last_draft_ms > 0.0) {
                                s.neural_draft_ms_ema = 0.8 * s.neural_draft_ms_ema + 0.2 * s.last_draft_ms;
                            }
                        }

                        if (s.draft_from_morph) {
                            if (s.morph != nullptr) {
                                s.morph->record_outcome(s.cc_proposed, accepted - 1u);
                            }
                            morph_spec_accepted.fetch_add(accepted - 1u, std::memory_order_relaxed);
                            s.draft_from_morph = false;
                            s.cc_proposed      = 0u;
                        } else if (s.morph != nullptr) {
                            s.morph->record_outcome(0u, 0u);
                        }
                        if (s.draft_from_context_copy) {
                            if (s.context_copy) {
                                s.context_copy->record_outcome(s.cc_proposed, accepted - 1u);
                            }
                            context_copy_accepted.fetch_add(accepted - 1u, std::memory_order_relaxed);
                            s.draft_from_context_copy = false;
                            s.cc_proposed             = 0u;
                        }
                        if (s.draft_from_recycler) {
                            recycler_accepted.fetch_add(accepted - 1u, std::memory_order_relaxed);
                            if (accepted == 1u) s.recycler_cooldown = kNcRecyclerCooldown;
                            s.draft_from_recycler = false;
                            s.cc_proposed         = 0u;
                        }

                        spec_drafts.fetch_add(1u, std::memory_order_relaxed);
                        spec_draft_tokens.fetch_add(K, std::memory_order_relaxed);
                        spec_accepted.fetch_add(accepted - 1u, std::memory_order_relaxed);
                        s.m.spec_steps    += 1u;
                        s.m.spec_proposed += K;
                        s.m.spec_accepted += (accepted - 1u);
                        graph->accept_spec(s.slot, dec_base_len[i] + accepted, accepted);
                        s.ndraft        = 0;
                        s.last_draft_ms = 0.0;

                        for (uint32_t j = 0; j < accepted && s.active; ++j) {
                            accept_token(s, emitted[j], dec_base_len[i] + j + 1u);
                        }
                        if (s.active && graph->mtp_enabled()) {
                            const size_t row_bytes = size_t(graph->config().dim) * sizeof(uint16_t);
                            const auto   h0        = graph->trunk_hidden_row_bytes(h_cursor);
                            const std::span<const uint8_t> h_span(h0.data(), size_t(accepted) * row_bytes);
                            const uint32_t cur_batch = count_effective_concurrent_seqs();
                            const bool can_mtp_now = seq_can_spec(s) &&
                                nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k, cur_batch, guard_on);
                            if ((can_mtp_now || (seq_can_spec(s) && batch_allows_copy_only(cur_batch))) &&
                                try_trainfree_draft(s, can_mtp_now)) {
                                // Train-free hit: bypass neural mtp_forward and queue catch-up rows!
                                append_mtp_catchup(s, dec_base_len[i], emitted, h_span);
                            } else if (can_mtp_now) {
                                MtpJob mj{};
                                mj.s            = &s;
                                mj.pos0         = dec_base_len[i];
                                mj.toks         = std::move(emitted);
                                mj.h_row        = static_cast<int32_t>(h_cursor);
                                mj.want         = true;
                                take_mtp_catchup(s, mj);
                                mtp_jobs.push_back(std::move(mj));
                            } else {
                                append_mtp_catchup(s, dec_base_len[i], emitted, h_span);
                            }
                        } else if (s.active && spec_k > 0u) {
                            const uint32_t cur_batch = count_effective_concurrent_seqs();
                            const bool can_sfx = seq_can_spec(s) &&
                                (nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k, cur_batch, guard_on) ||
                                 batch_allows_copy_only(cur_batch));
                            if (can_sfx) (void)try_trainfree_draft(s, /*allow_neural_mtp=*/false);
                        }
                    } else {
                        if (s.round_used_sampled_win) {
                            s.sampled_win.observe(0u, dec_ms + s.last_draft_ms);
                            s.round_used_sampled_win = false;
                        }
                        s.last_draft_ms = 0.0;
                        if (s.morph != nullptr) s.morph->record_outcome(0u, 0u);
                        const int32_t tok =
                            pick_token(s, s.think, row_cursor, all_greedy, static_cast<uint64_t>(dec_base_len[i]));
                        accept_token(s, tok, dec_base_len[i] + 1u);
                        if (s.active && graph->mtp_enabled()) {
                            const auto h_span = graph->trunk_hidden_row_bytes(h_cursor);
                            const uint32_t cur_batch = count_effective_concurrent_seqs();
                            const bool can_mtp_now = seq_can_spec(s) &&
                                nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k, cur_batch, guard_on);
                            if ((can_mtp_now || (seq_can_spec(s) && batch_allows_copy_only(cur_batch))) &&
                                try_trainfree_draft(s, can_mtp_now)) {
                                append_mtp_catchup(s, dec_base_len[i], std::span<const int32_t>(&tok, 1u), h_span);
                            } else if (can_mtp_now) {
                                MtpJob mj{};
                                mj.s            = &s;
                                mj.pos0         = dec_base_len[i];
                                mj.toks         = {tok};
                                mj.h_row        = static_cast<int32_t>(h_cursor);
                                mj.want         = true;
                                take_mtp_catchup(s, mj);
                                mtp_jobs.push_back(std::move(mj));
                            } else {
                                append_mtp_catchup(s, dec_base_len[i], std::span<const int32_t>(&tok, 1u), h_span);
                            }
                        } else if (s.active && spec_k > 0u) {
                            const uint32_t cur_batch = count_effective_concurrent_seqs();
                            const bool can_sfx = seq_can_spec(s) &&
                                (nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k, cur_batch, guard_on) ||
                                 batch_allows_copy_only(cur_batch));
                            if (can_sfx) (void)try_trainfree_draft(s, /*allow_neural_mtp=*/false);
                        }
                    }
                    row_cursor += n_in;
                    h_cursor   += n_in;
                }

                const uint32_t rem_batch_seqs = count_effective_concurrent_seqs();
                if (!mtp_jobs.empty() &&
                    nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k, rem_batch_seqs, guard_on)) {
                    run_mtp(mtp_jobs);
                } else {
                    for (MtpJob& j : mtp_jobs) restore_mtp_job(j);
                }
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
            const uint32_t pos0  = pf->prefill_pos;
            const uint32_t rem   = plen - pos0;
            const uint32_t reserve_prev =
                (graph->mtp_enabled() && pf->has_pending_mtp_h && graph->max_tokens() > 1u) ? 1u : 0u;
            // A running decode waits for this whole chunk, so it is held to `busy_chunk` while any is active.
            const bool decoding = std::any_of(seqs.begin(), seqs.end(),
                                              [](const ActiveSeq& s) { return s.active && !s.prefilling; });
            const uint32_t busy_cap = decoding ? ecfg.busy_chunk : 0u;
            uint32_t chunk = nc_prefill_chunk_tokens(pos0, rem, graph->prefill_base(), reserve_prev, busy_cap,
                                                     graph->w7_flags().w10_gdp_wy);
            chunk = nc_absorb_prefill_tail(chunk, rem, graph->prefill_base(), graph->max_tokens(), busy_cap);
            // Round 1 single-pass 4K prefix checkpoint (`DYNAMO_NO_NC_R1_SINGLE_PASS4K=1` rollback):
            //   Instead of clamping `[0..4096)` down to `3840 + 256` (two 47 GB expert sweeps before token 1),
            //   write a mid-pass GDP SSM+Conv checkpoint at `mid_snap_target` inside ONE forward pass and defer
            //   prefix-snapshot capture/export until after token 1!
            uint32_t mid_snap_target = 0u;
            if (prefix_cache_on) {
                const bool sys_in  = (pf->sys_snap_target > pos0 && pos0 + chunk > pf->sys_snap_target);
                const bool full_in = (pf->full_snap_target > pos0 && pos0 + chunk > pf->full_snap_target);
                const bool two_targets = sys_in && full_in && (pf->sys_snap_target != pf->full_snap_target);
                if (!graph->w7_flags().r1_single_pass4k || two_targets) {
                    if (sys_in)  chunk = pf->sys_snap_target - pos0;
                    if (full_in && pos0 + chunk > pf->full_snap_target) chunk = pf->full_snap_target - pos0;
                } else if (sys_in || full_in) {
                    const uint32_t target = sys_in ? pf->sys_snap_target : pf->full_snap_target;
                    const uint32_t pt     = graph->state_pool().page_tokens();
                    const bool wy_ok      = ecfg.strict_rows_exact || !graph->w7_flags().w10_gdp_wy ||
                                            (target % NC_GDP_WY_CHUNK == 0u);
                    if (pt > 0u && (target % pt == 0u) && wy_ok) {
                        mid_snap_target = target;
                    } else {
                        chunk = target - pos0;
                    }
                }
            }
            const bool last = (pos0 + chunk == plen);

            NcSeqInput in{};
            in.slot              = pf->slot;
            in.tokens            = std::span<const int32_t>(pf->req.prompt_tokens.data() + pos0, chunk);
            in.want_logits       = last;
            in.checkpoint_tokens = (mid_snap_target > pos0) ? (mid_snap_target - pos0) : 0u;
            const bool greedy_pf = last && !seq_is_sampled(*pf) && pf->req.sampling.logit_bias.empty();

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
                std::vector<uint8_t> mid_snap_h;
                if (mid_snap_target > pos0 && graph->mtp_enabled()) {
                    const auto h_ck = graph->trunk_hidden_row_bytes(mid_snap_target - pos0 - 1u);
                    mid_snap_h.assign(h_ck.begin(), h_ck.end());
                }

                if (!last) {
                    std::vector<uint8_t> next_pending_h;
                    if (graph->mtp_enabled()) {
                        const auto h_last = graph->trunk_hidden_row_bytes(chunk - 1u);
                        next_pending_h.assign(h_last.begin(), h_last.end());

                        MtpJob mj{};
                        mj.s     = pf;
                        mj.pos0  = pos0;
                        mj.h_row = 0;
                        mj.want  = false;
                        if (pf->has_pending_mtp_h && pos0 > 0u) {
                            append_mtp_catchup(*pf, pos0 - 1u,
                                               std::span<const int32_t>(&pf->req.prompt_tokens[pos0], 1u),
                                               pf->pending_mtp_h);
                        }
                        take_mtp_catchup(*pf, mj);
                        if (chunk > 1u) {
                            mj.toks.reserve(chunk - 1u);
                            for (uint32_t j = 0; j + 1u < chunk; ++j) {
                                mj.toks.push_back(pf->req.prompt_tokens[pos0 + j + 1u]);
                            }
                        }
                        if (!mj.catchup_toks.empty() || !mj.toks.empty()) {
                            std::vector<MtpJob> jobs;
                            jobs.push_back(std::move(mj));
                            run_mtp(jobs);
                        }
                        pf->pending_mtp_h     = std::move(next_pending_h);
                        pf->has_pending_mtp_h = !pf->pending_mtp_h.empty();
                    }
                    if (mid_snap_target > 0u) {
                        maybe_capture_prefix_snapshot_at(*pf, mid_snap_target, /*from_checkpoint=*/true, mid_snap_h);
                    }
                    maybe_capture_prefix_snapshot(*pf, pf->prefill_pos);
                } else {
                    pf->prefilling = false;
                    const int32_t first_tok =
                        pick_token(*pf, pf->think, 0u, greedy_pf, static_cast<uint64_t>(plen) - 1u);
                    const bool finishes_on_first =
                        is_stop(*pf, first_tok) ||
                        (pf->completion + 1u >= pf->req.sampling.max_tokens) ||
                        (plen + 1u >= ecfg.max_model_len);

                    if (mid_snap_target > 0u && finishes_on_first) {
                        // Slot will be freed inside `accept_token` -> populate MTP KV & capture checkpoint first.
                        if (graph->mtp_enabled()) {
                            MtpJob mj{};
                            mj.s     = pf;
                            mj.pos0  = pos0;
                            mj.h_row = 0;
                            mj.want  = false;
                            if (pf->has_pending_mtp_h && pos0 > 0u) {
                                append_mtp_catchup(*pf, pos0 - 1u,
                                                   std::span<const int32_t>(&pf->req.prompt_tokens[pos0], 1u),
                                                   pf->pending_mtp_h);
                                pf->has_pending_mtp_h = false;
                                pf->pending_mtp_h.clear();
                            }
                            take_mtp_catchup(*pf, mj);
                            for (uint32_t j = 0u; pos0 + j + 1u < mid_snap_target; ++j) {
                                mj.toks.push_back(pf->req.prompt_tokens[pos0 + j + 1u]);
                            }
                            if (!mj.catchup_toks.empty() || !mj.toks.empty()) {
                                std::vector<MtpJob> jobs;
                                jobs.push_back(std::move(mj));
                                run_mtp(jobs);
                            }
                        }
                        maybe_capture_prefix_snapshot_at(*pf, mid_snap_target, /*from_checkpoint=*/true, mid_snap_h);
                        mid_snap_target = 0u;
                    }

                    accept_token(*pf, first_tok, plen);

                    if (pf->active && graph->mtp_enabled()) {
                        const uint32_t cur_batch_seqs = count_effective_concurrent_seqs();
                        const bool want_draft = seq_can_spec(*pf) &&
                            nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k,
                                                cur_batch_seqs, nc_batch_mtp_guard_enabled());
                        if (pf->has_pending_mtp_h && pos0 > 0u) {
                            append_mtp_catchup(*pf, pos0 - 1u,
                                               std::span<const int32_t>(&pf->req.prompt_tokens[pos0], 1u),
                                               pf->pending_mtp_h);
                            pf->has_pending_mtp_h = false;
                            pf->pending_mtp_h.clear();
                        }
                        std::vector<int32_t> pf_mtp_toks;
                        pf_mtp_toks.reserve(chunk);
                        for (uint32_t j = 0; j < chunk; ++j) {
                            const uint32_t nxt = pos0 + j + 1u;
                            if (nxt < plen) pf_mtp_toks.push_back(pf->req.prompt_tokens[nxt]);
                            else pf_mtp_toks.push_back(first_tok);
                        }
                        const bool copy_only = seq_can_spec(*pf) && batch_allows_copy_only(cur_batch_seqs);
                        const bool tf_hit    = (want_draft || copy_only) && try_trainfree_draft(*pf, want_draft);
                        if (tf_hit && mid_snap_target == 0u) {
                            const size_t row_bytes = size_t(graph->config().dim) * sizeof(uint16_t);
                            const auto   h0        = graph->trunk_hidden_row_bytes(0u);
                            append_mtp_catchup(*pf, pos0, pf_mtp_toks,
                                               std::span<const uint8_t>(h0.data(), size_t(chunk) * row_bytes));
                        } else {
                            MtpJob mj{};
                            mj.s            = pf;
                            mj.pos0         = pos0;
                            mj.h_row        = 0;
                            mj.want         = tf_hit ? false : want_draft;
                            mj.toks         = std::move(pf_mtp_toks);
                            take_mtp_catchup(*pf, mj);
                            if (!mj.catchup_toks.empty() || !mj.toks.empty()) {
                                std::vector<MtpJob> jobs;
                                jobs.push_back(std::move(mj));
                                run_mtp(jobs);
                            }
                        }
                    } else if (pf->active && spec_k > 0u) {
                        const uint32_t cur_batch_seqs = count_effective_concurrent_seqs();
                        const bool can_sfx = seq_can_spec(*pf) &&
                            (nc_batch_allows_mtp(runtime_spec.load(std::memory_order_relaxed), spec_k,
                                                 cur_batch_seqs, nc_batch_mtp_guard_enabled()) ||
                             batch_allows_copy_only(cur_batch_seqs));
                        if (can_sfx) (void)try_trainfree_draft(*pf, /*allow_neural_mtp=*/false);
                    }
                    if (mid_snap_target > 0u && pf->active) {
                        maybe_capture_prefix_snapshot_at(*pf, mid_snap_target, /*from_checkpoint=*/true, mid_snap_h);
                    }
                    pf->has_pending_mtp_h = false;
                    pf->pending_mtp_h.clear();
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
    if (cfg.spec.mode != SpecMode::Off && cfg.spec.mode != SpecMode::SuffixOnly &&
        cfg.spec.mode != SpecMode::Mtp && cfg.spec.mode != SpecMode::SuffixMtp) {
        return Status::Err(ErrorCode::Unsupported, "NemoChonkEngine supports --spec off | suffix | mtp | suffix+mtp");
    }

    std::unique_ptr<NemoChonkEngine> e(new NemoChonkEngine());
    e->impl_ = std::make_unique<Impl>();
    Impl& m = *e->impl_;
    m.ecfg  = cfg;
    m.binfo = info;
    NCG_TRY(NemoChonkGraph::create(cfg, info, &m.graph));

    m.spec_k = m.graph->spec_depth();
    m.verify_k = m.graph->verify_depth();
    m.runtime_spec.store(m.spec_k > 0u, std::memory_order_relaxed);
    m.eos_ids = m.graph->config().stop_ids;
    if (m.eos_ids.empty()) m.eos_ids.push_back(kTokEos);

    init_nc_chat_template(cfg, &m.tok, &m.chat_tmpl);
    m.morph_spec_on = m.graph->w7_flags().w9_morph_spec;

    const bool want_ssd    = !cfg.ssd_cache_dir.empty() && cfg.ssd_cache_max_bytes > 0u;
    const bool want_prefix = cfg.enable_prefix_cache && nc_prefix_cache_enabled() &&
                             (cfg.ram_cache_max_bytes > 0u || want_ssd);
    bool ssd_cache_active = false;
    m.min_cache_tokens = nc_min_cache_tokens();
    if (want_prefix) {
        armature::cache::RecurrentPrefixCacheConfig pcfg{};
        const bool cow           = m.graph->state_pool().snapshots_enabled();
        pcfg.ram_max_bytes       = cow ? 0u : cfg.ram_cache_max_bytes;  // L1 lives in the state pool
        pcfg.ssd_dir             = want_ssd ? cfg.ssd_cache_dir : std::string{};
        pcfg.ssd_max_bytes       = want_ssd ? cfg.ssd_cache_max_bytes : 0u;
        pcfg.max_pinned_fraction = 0.50;
        pcfg.min_unpinned_tokens = nc_min_cache_tokens();
        pcfg.family              = "nemochonk";
        pcfg.build_fp            = compute_nc_cache_fingerprint(
            cfg, info, m.graph->state_pool().page_tokens(), m.graph->mtp_enabled(), m.graph->w7_flags());
        if (!cow || want_ssd) NCG_TRY(m.prefix_cache.open(pcfg));
        m.prefix_cache_on = cow || m.prefix_cache.is_open();
        ssd_cache_active  = m.prefix_cache.is_open() && want_ssd;
    }

    const uint32_t nslots = m.graph->state_pool().num_slots();
    m.seqs.resize(nslots);
    m.slot_view.resize(nslots);
    if (m.morph_spec_on && m.spec_k > 0u) {
        if (m.tok && m.tok->vocab_size_real() > 32u && m.tok->vocab_size_real() <= m.graph->vocab_size()) {
            m.morph_vocab = armature::cache::MorphVocabTable::from_tokenizer(*m.tok, m.eos_ids);
        }
        m.morph_corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
            armature::cache::MorphSpecConfig::default_preset(), m.morph_vocab);
        const armature::cache::MorphSpecConfig mcfg = nc_make_morph_spec_config();
        m.slot_morph.resize(nslots);
        for (uint32_t i = 0; i < nslots; ++i) {
            m.slot_morph[i] = std::make_unique<armature::cache::MorphSpecDrafter>(
                mcfg, m.eos_ids, m.morph_vocab, m.morph_corpus);
        }
    }
    m.kv_pages_total.store(m.graph->state_pool().num_pages(), std::memory_order_relaxed);
    m.kv_pages_free.store(m.graph->state_pool().free_pages(), std::memory_order_relaxed);
    m.host_sampler.reserve(m.graph->vocab_size());
    m.planner_scratch.reserve(kMaxBatchSeqs, 1u + kMaxTrainFreeDepth);
    m.planner_plan.slots.reserve(kMaxBatchSeqs);

    m.server_info.model_id              = cfg.served_model_name.empty() ? "nemochonk-nano-95b-a7b" : cfg.served_model_name;
    m.server_info.model_root            = cfg.model_path;
    m.server_info.system_fingerprint    = "dynamo-nemochonk-metal4";
    m.server_info.weight_tier           = m.graph->w7_flags().trunk_fp8 ? "fp8+mxfp4" : "bf16+mxfp4";
    m.server_info.draft_tier            = m.graph->mtp_enabled() ? "mtp" : (m.spec_k > 0u ? "suffix" : "none");
    m.server_info.kv_dtype              = "bf16";
    m.server_info.spec_mode             = (m.spec_k == 0u) ? "off"
                                        : (cfg.spec.mode == SpecMode::SuffixOnly) ? "suffix"
                                        : (cfg.spec.mode == SpecMode::SuffixMtp)  ? "suffix+mtp"
                                                                                  : "mtp";
    m.server_info.model_family          = "nemochonk";
    m.server_info.bundle_format_version = info.format_version;
    m.server_info.max_model_len         = cfg.max_model_len;
    m.server_info.max_num_seqs          = nslots;
    m.server_info.prefill_chunk         = m.graph->prefill_base();
    m.server_info.busy_chunk            = cfg.busy_chunk != 0u ? std::min(cfg.busy_chunk, m.graph->prefill_base())
                                                               : m.graph->prefill_base();
    m.server_info.spec_max_k            = m.spec_k;
    m.server_info.ssd_cache_on          = ssd_cache_active;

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
    if (nc_profile_enabled()) {
        if (impl_->graph) impl_->graph->profiler().print(stderr);
        const NcResearchStats rs = research_stats();
        std::fprintf(stderr,
                     "[nc-profile] early_reject: triggers=%llu/%llu saved_rows=%llu | "
                     "context_copy: steps=%llu accepted=%llu/%llu | morph_spec: steps=%llu accepted=%llu/%llu "
                     "learned=%llu pubs=%llu | recycler: steps=%llu accepted=%llu/%llu | "
                     "mtp_neural_calls=%llu | short_skips=%llu think_forced=%llu\n",
                     static_cast<unsigned long long>(rs.early_reject_triggers),
                     static_cast<unsigned long long>(rs.early_reject_checks),
                     static_cast<unsigned long long>(rs.early_reject_saved_rows),
                     static_cast<unsigned long long>(rs.context_copy_steps),
                     static_cast<unsigned long long>(rs.context_copy_accepted),
                     static_cast<unsigned long long>(rs.context_copy_proposed),
                     static_cast<unsigned long long>(rs.morph_spec_steps),
                     static_cast<unsigned long long>(rs.morph_spec_accepted),
                     static_cast<unsigned long long>(rs.morph_spec_proposed),
                     static_cast<unsigned long long>(rs.morph_verify_learned),
                     static_cast<unsigned long long>(rs.morph_corpus_pubs),
                     static_cast<unsigned long long>(rs.recycler_steps),
                     static_cast<unsigned long long>(rs.recycler_accepted),
                     static_cast<unsigned long long>(rs.recycler_proposed),
                     static_cast<unsigned long long>(rs.mtp_neural_draft_calls),
                     static_cast<unsigned long long>(rs.prefix_short_skips),
                     static_cast<unsigned long long>(rs.think_guard_forced));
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
    if (const Status js = dynamo::cache::reject_unsupported_json_schema(req); !js.ok()) return js;
    req.sampling.temperature = dynamo::cache::sanitize_temperature(req.sampling.temperature);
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
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: invalid args");
    }
    const Status val_st = nc_validate_prompt_tokens(prompt_tokens, impl_->graph->vocab_size(),
                                                    impl_->graph->state_pool().max_model_len());
    if (!val_st.ok()) return val_st;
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

armature::RuntimeAbFlags NemoChonkEngine::runtime_ab_flags() const {
    // No head screen and no draft cut in this backend (set_runtime_ab_flags ignores both).
    return {impl_->runtime_spec.load(std::memory_order_relaxed), /*head_screen_enabled=*/false,
            /*cut_override=*/-1.0f};
}

armature::cache::MorphSessionCorpus* NemoChonkEngine::morph_corpus() noexcept { return impl_->morph_corpus.get(); }

PrometheusSnapshot NemoChonkEngine::metrics_snapshot() const {
    PrometheusSnapshot s{};
    s.requests_running = impl_->active_cnt.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        s.requests_waiting = impl_->queue.size();
    }
    s.prompt_tokens_total      = impl_->prompt_tokens_total.load(std::memory_order_relaxed);
    s.generation_tokens_total  = impl_->gen_tokens_total.load(std::memory_order_relaxed);
    s.prefix_cache_hits_total  = impl_->prefix_hits_toks.load(std::memory_order_relaxed);
    s.prefix_cache_queries_tot = impl_->prefix_queries_toks.load(std::memory_order_relaxed);
    s.ssd_cache_hits_total     = impl_->ssd_hits.load(std::memory_order_relaxed);
    s.ssd_cache_read_bytes_tot = impl_->ssd_read_bytes.load(std::memory_order_relaxed);
    s.ssd_cache_read_secs_tot  = double(impl_->ssd_read_ns.load(std::memory_order_relaxed)) * 1e-9;
    s.spec_enabled             = impl_->runtime_spec.load(std::memory_order_relaxed);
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

bool NemoChonkEngine::prefix_cache_enabled() const noexcept {
    return impl_ && impl_->prefix_cache_on;
}

armature::cache::RecurrentPrefixStats NemoChonkEngine::prefix_cache_stats() const {
    armature::cache::RecurrentPrefixStats r{};
    if (!impl_ || !impl_->prefix_cache_on) return r;
    if (impl_->prefix_cache.is_open()) r = impl_->prefix_cache.stats();
    if (impl_->graph->state_pool().snapshots_enabled()) {
        // The RAM tier is the state pool's shared-page snapshots; the armature cache only runs the SSD tier.
        const NcSnapshotStats l1 = impl_->graph->state_pool().snapshot_stats();
        r.ram_hits         = l1.hits;
        r.ram_entries      = l1.entries;
        r.ram_bytes        = l1.bytes;
        r.ram_pinned_bytes = l1.pinned_bytes;
        r.ram_evictions    = l1.evictions;
        r.entries          = std::max(r.entries, l1.entries);
    }
    return r;
}

size_t NemoChonkEngine::leading_system_tokens(std::span<const int32_t> prompt_ids) const noexcept {
    return (impl_ && impl_->chat_tmpl) ? impl_->chat_tmpl->leading_system_tokens(prompt_ids) : 0u;
}

NcResearchStats NemoChonkEngine::research_stats() const noexcept {
    NcResearchStats r{};
    if (!impl_) return r;
    if (impl_->graph) {
        r.early_reject_checks     = impl_->graph->early_reject_checks();
        r.early_reject_triggers   = impl_->graph->early_reject_triggers();
        r.early_reject_saved_rows = impl_->graph->early_reject_saved_rows();
    }
    r.context_copy_steps     = impl_->context_copy_steps.load(std::memory_order_relaxed);
    r.context_copy_proposed  = impl_->context_copy_proposed.load(std::memory_order_relaxed);
    r.context_copy_accepted  = impl_->context_copy_accepted.load(std::memory_order_relaxed);
    r.mtp_neural_draft_calls = impl_->mtp_neural_draft_calls.load(std::memory_order_relaxed);
    r.recycler_steps         = impl_->recycler_steps.load(std::memory_order_relaxed);
    r.recycler_proposed      = impl_->recycler_proposed.load(std::memory_order_relaxed);
    r.recycler_accepted      = impl_->recycler_accepted.load(std::memory_order_relaxed);
    r.prefix_short_skips     = impl_->prefix_short_skips.load(std::memory_order_relaxed);
    r.think_guard_forced     = impl_->think_guard_forced.load(std::memory_order_relaxed);
    r.morph_spec_steps       = impl_->morph_spec_steps.load(std::memory_order_relaxed);
    r.morph_spec_proposed    = impl_->morph_spec_proposed.load(std::memory_order_relaxed);
    r.morph_spec_accepted    = impl_->morph_spec_accepted.load(std::memory_order_relaxed);
    r.morph_verify_learned   = impl_->morph_verify_learned.load(std::memory_order_relaxed);
    r.morph_corpus_pubs      = impl_->morph_corpus_pubs.load(std::memory_order_relaxed);
    return r;
}

uint64_t NemoChonkEngine::early_reject_saved_rows() const noexcept {
    return (impl_ && impl_->graph) ? impl_->graph->early_reject_saved_rows() : 0u;
}

uint64_t NemoChonkEngine::early_reject_triggers() const noexcept {
    return (impl_ && impl_->graph) ? impl_->graph->early_reject_triggers() : 0u;
}

Status create_nemochonk_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out) {
    std::unique_ptr<NemoChonkEngine> e;
    Status st = NemoChonkEngine::create(cfg, info, &e);
    if (!st.ok()) return st;
    *out = std::move(e);
    return Status::Ok();
}

} // namespace dynamo::nemochonk

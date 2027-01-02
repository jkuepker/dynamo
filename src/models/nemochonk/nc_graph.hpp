#pragma once

// src/models/nemochonk/nc_graph.hpp — Single-GPU Metal 4 / NAX forward graph and `dynamo::Engine`
// implementation for NemoChonk-Nano-95B-A7B-Preview (+ built-in MTP depth=3).

#include "nc_config.hpp"
#include "nc_constants.hpp"
#include "nc_state.hpp"
#include "nc_weights.hpp"
#include "kernels/nc_kernels.hpp"

#include "armature/recurrent_cache.hpp"
#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace dynamo::nemochonk {

struct NcSeqInput {
    uint32_t                 slot        = 0;
    std::span<const int32_t> tokens;
    bool                     want_logits = true;   // last token logits
    bool                     all_logits  = false;  // all tokens logits (prompt_logprobs / golden check)
    bool                     verify      = false;  // speculative verify (writes row j>=1 into spec record j-1)
    std::span<const int32_t> seed_hints{};         // optional recent token IDs for early-reject lm_head seeds
    bool                     no_early_reject = false;  // host will bias logits, so unbiased pruning is unsound
    uint32_t                 checkpoint_tokens = 0;    // R1: if 0 < k < tokens.size(), dump GDP state after row k-1
};

struct NcLogitRow {
    uint32_t seq   = 0;
    uint32_t token = 0;
};

struct NcForwardResult {
    uint32_t                num_tokens     = 0;
    uint32_t                num_logit_rows = 0;
    std::vector<NcLogitRow> rows;
};

struct NcMtpSeq {
    uint32_t                 slot          = 0;
    uint32_t                 pos0          = 0;
    std::span<const int32_t> tokens;
    int32_t                  h_row         = 0;   // >= 0: row in last trunk h_final; < 0: previous mtp_hnext[prev_seq]
    uint32_t                 prev_seq      = 0;
    bool                     want_draft    = true;
    bool                     from_staged_h = false;
    uint32_t                 staged_h_row0 = 0;
};

struct NcResearchStats {
    uint64_t early_reject_checks     = 0;
    uint64_t early_reject_triggers   = 0;
    uint64_t early_reject_saved_rows = 0;
    uint64_t context_copy_steps      = 0;
    uint64_t context_copy_proposed   = 0;
    uint64_t context_copy_accepted   = 0;
    uint64_t mtp_neural_draft_calls  = 0;
    uint64_t recycler_steps          = 0;
    uint64_t recycler_proposed       = 0;
    uint64_t recycler_accepted       = 0;
    uint64_t prefix_short_skips      = 0;  // unpinned prompts below `DYNAMO_NC_MIN_CACHE_TOKENS`
    uint64_t think_guard_forced      = 0;  // [/THINK] forced by an exhausted thinking budget
    uint64_t morph_spec_steps        = 0;  // MorphSpecDrafter bypass steps (`DYNAMO_NC_W9_MORPH_SPEC=1`)
    uint64_t morph_spec_proposed     = 0;
    uint64_t morph_spec_accepted     = 0;
    uint64_t morph_verify_learned    = 0;  // Target verify rows harvested by MorphSpecDrafter
    uint64_t morph_corpus_pubs       = 0;  // Completed sequences published to engine L2 MorphSessionCorpus
};

// Upfront validation helpers shared by NemoChonkEngine::eval_prompt_logprobs, Impl::run_plp, and
// NemoChonkGraph::forward (also exercised directly by unit & property tests).
inline Status nc_validate_prompt_tokens(std::span<const int32_t> tokens,
                                        uint32_t vocab_size,
                                        uint32_t max_model_len) {
    if (tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk: prompt tokens cannot be empty");
    }
    if (tokens.size() > max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "nemochonk: prompt exceeds max_model_len");
    }
    for (int32_t tok : tokens) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk: token id out of vocab range");
        }
    }
    return Status::Ok();
}

inline Status nc_validate_forward_seq(const NcSeqInput& s,
                                      uint32_t pos0,
                                      uint32_t vocab_size,
                                      uint32_t max_model_len,
                                      uint32_t max_tokens,
                                      uint32_t spec_records_per_slot,
                                      uint64_t* inout_total_tokens,
                                      uint64_t* inout_logit_rows) {
    if (s.tokens.empty()) return Status::Ok();
    const uint64_t n = static_cast<uint64_t>(s.tokens.size());
    const uint64_t prev_total = inout_total_tokens ? *inout_total_tokens : 0ULL;
    if (n > max_tokens || prev_total > max_tokens - n) {
        return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: exceeds max_tokens");
    }
    if (static_cast<uint64_t>(pos0) + n > max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "NemoChonkGraph::forward: exceeds max_model_len");
    }
    const uint64_t max_verify_n = 1ULL + static_cast<uint64_t>(spec_records_per_slot);
    if (s.verify && n > max_verify_n) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "NemoChonkGraph::forward: verify rows exceed 1 + spec_records_per_slot");
    }
    for (int32_t tok : s.tokens) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument, "NemoChonkGraph::forward: token id out of vocab range");
        }
    }
    if (inout_total_tokens) *inout_total_tokens = prev_total + n;
    if (inout_logit_rows) {
        if (s.all_logits) *inout_logit_rows += n;
        else if (s.want_logits) *inout_logit_rows += 1ULL;
    }
    return Status::Ok();
}

// Stop test for one sampled token. `min_tokens` suppresses EOS and `stop_token_ids` alike; `ignore_eos`
// applies to the model's EOS ids only.
inline bool nc_is_stop_token(int32_t tok,
                             uint32_t generated,
                             uint32_t min_tokens,
                             bool ignore_eos,
                             std::span<const int32_t> eos_ids,
                             std::span<const int32_t> stop_ids) noexcept {
    if (generated < min_tokens) return false;
    if (!ignore_eos) {
        for (int32_t e : eos_ids) {
            if (e == tok) return true;
        }
    }
    for (int32_t e : stop_ids) {
        if (e == tok) return true;
    }
    return false;
}

// Leading tokens of a verified run that will actually be delivered: through the first stop token, and never
// past the remaining `max_tokens` budget.
inline uint32_t nc_deliverable_count(std::span<const int32_t> toks,
                                     uint32_t generated,
                                     uint32_t max_tokens,
                                     uint32_t min_tokens,
                                     bool ignore_eos,
                                     std::span<const int32_t> eos_ids,
                                     std::span<const int32_t> stop_ids) noexcept {
    uint32_t n = 0u;
    for (int32_t tok : toks) {
        const uint32_t done = generated + n;
        ++n;
        if (nc_is_stop_token(tok, done, min_tokens, ignore_eos, eos_ids, stop_ids) || done + 1u >= max_tokens) break;
    }
    return n;
}

// MTP catch-up queue: one contiguous run of rows [pos0, pos0 + toks.size()) with one trunk hidden row each.
// Appending a run that does not continue it restarts the queue; only the newest `max_rows` rows are kept.
inline void nc_append_mtp_catchup(uint32_t& q_pos0,
                                  std::vector<int32_t>& q_toks,
                                  std::vector<uint8_t>& q_h,
                                  uint32_t pos0,
                                  std::span<const int32_t> toks,
                                  std::span<const uint8_t> h_rows,
                                  size_t row_bytes,
                                  size_t max_rows) {
    if (toks.empty() || h_rows.size() != toks.size() * row_bytes) return;
    if (!q_toks.empty() && q_pos0 + static_cast<uint32_t>(q_toks.size()) != pos0) {
        q_toks.clear();
        q_h.clear();
    }
    if (q_toks.empty()) q_pos0 = pos0;
    q_toks.insert(q_toks.end(), toks.begin(), toks.end());
    q_h.insert(q_h.end(), h_rows.begin(), h_rows.end());
    if (q_toks.size() > max_rows) {
        const size_t drop = q_toks.size() - max_rows;
        q_toks.erase(q_toks.begin(), q_toks.begin() + static_cast<std::ptrdiff_t>(drop));
        q_h.erase(q_h.begin(), q_h.begin() + static_cast<std::ptrdiff_t>(drop * row_bytes));
        q_pos0 += static_cast<uint32_t>(drop);
    }
}

class NemoChonkGraph final {
public:
    static Status create(const EngineConfig& cfg,
                         const BundleInfo& info,
                         std::unique_ptr<NemoChonkGraph>* out);

    // Run one forward step over `seqs`. `force_rows_exact` forces IEEE-strict GEMV + SIMT MoE
    // (used for every decode / verify step so `off == mtp` is 0-bit identical).
    Status forward(std::span<const NcSeqInput> seqs,
                   bool greedy_only,
                   bool force_rows_exact,
                   NcForwardResult* out);

    // Built-in MTP forward (catch-up or chained 1-row draft). Writes greedy draft ids for want_draft seqs.
    // `chain_depth` > 1 also drafts depths 2 .. chain_depth greedily in the same command buffer, feeding each
    // depth's argmax and hidden state to the next on the GPU. `out_drafts` is [chain_depth, wanting seqs].
    Status mtp_forward(std::span<const NcMtpSeq> seqs, std::span<int32_t> out_drafts, uint32_t chain_depth = 1u);

    // Commit accepted rows of a verify step in O(1) (no state copy).
    void accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept {
        pool_->accept_spec(slot, new_len, accepted_rows);
    }

    // Accessors for logits / greedy ids / trunk hidden states from the last forward() or mtp_forward()
    const float*             logits_row_ptr(uint32_t row) const noexcept;
    const int32_t*           greedy_ids_ptr() const noexcept;
    std::span<const uint8_t> trunk_hidden_row_bytes(uint32_t row) const noexcept;
    void                     stage_mtp_prev_hidden(std::span<const uint8_t> bf16_row) noexcept;
    void                     stage_mtp_prev_hidden_rows(std::span<const uint8_t> bf16_rows,
                                                        uint32_t num_rows,
                                                        uint32_t dst_row0 = 0u) noexcept;
    uint32_t                 vocab_size() const noexcept { return cfg_.vocab_size; }
    uint32_t       max_tokens() const noexcept { return max_tokens_; }
    uint32_t       max_logits_rows() const noexcept { return max_logits_rows_; }
    bool           mtp_enabled() const noexcept { return mtp_enabled_; }
    uint32_t       mtp_depth() const noexcept { return mtp_depth_; }
    uint32_t       spec_depth() const noexcept { return spec_depth_; }
    // Deepest train-free draft a single sequence may verify (`spec_depth()` unless R2 deep drafting is on).
    uint32_t       verify_depth() const noexcept { return verify_depth_; }
    // Regular prefill chunk; `max_tokens()` adds the tail a templated prompt may carry on top of it.
    uint32_t       prefill_base() const noexcept { return prefill_base_; }
    const NcConfig& config() const noexcept { return cfg_; }
    const NcWeights& weights() const noexcept { return *weights_; }
    NcStatePool&    state_pool() noexcept { return *pool_; }
    const NcStatePool& state_pool() const noexcept { return *pool_; }

    // Speculative Prefix Early-Rejection `lm_head` telemetry
    uint64_t early_reject_checks() const noexcept { return early_reject_checks_; }
    uint64_t early_reject_triggers() const noexcept { return early_reject_triggers_; }
    uint64_t early_reject_saved_rows() const noexcept { return early_reject_saved_rows_; }
    const NcProfiler& profiler() const noexcept { return prof_; }
    const NcW7Flags&  w7_flags() const noexcept { return w7_; }
    void              set_r1_kv_only_mtp_pf(bool on) noexcept { w7_.r1_kv_only_mtp_pf = on; }
    void              set_r1_bf16_nosync_er(bool on) noexcept { w7_.r1_bf16_nosync_er = on; }
    void     reset_research_stats() noexcept {
        early_reject_checks_     = 0;
        early_reject_triggers_   = 0;
        early_reject_saved_rows_ = 0;
    }

private:
    NemoChonkGraph() = default;

    Status alloc_workspace();
    Status build_draft_head();
    // Encodes one MTP block pass over the T descriptor rows at `desc_off_`, reading token ids from `tok_ids` and
    // writing R_draft greedy ids to `argmax_out`. `prev_rows` = valid rows of ws_mtp_hnext_ on entry.
    void encode_mtp_step(BufferView tok_ids, uint32_t T, uint32_t prev_rows, uint32_t max_ctx,
                         uint32_t R_draft, BufferView argmax_out, bool exact_rows, bool kv_only_draft = false);
    BufferView desc_rows(const MetalBuffer& b, uint32_t row0 = 0u) const noexcept {
        return b.view(uint64_t(desc_off_ + row0) * 4u);
    }
    void encode_dsa_kv_only(const NcBlockWeights& bw,
                            uint32_t dsa_ordinal,
                            BufferView x_in,
                            uint32_t T,
                            bool exact_rows);
    void encode_dsa_block(const NcBlockWeights& bw,
                          uint32_t dsa_ordinal,
                          BufferView x_in,
                          BufferView out_buf,
                          uint32_t T,
                          uint32_t max_ctx,
                          bool exact_rows,
                          bool write_kv = true);
    void encode_shortcut_moe(const NcBlockWeights& bw,
                             BufferView sc_norm_in,
                             BufferView ffn_norm_in,
                             BufferView routed_out,
                             BufferView shared_out,
                             uint32_t T,
                             bool exact_rows);

    NcConfig                             cfg_;
    EngineConfig                         ecfg_;
    BundleInfo                           binfo_;
    std::unique_ptr<MetalDevice>         dev_;
    std::unique_ptr<MetalCommandStream>  stream_;
    std::unique_ptr<NcWeights>           weights_;
    std::unique_ptr<NcStatePool>         pool_;
    NcKernels                            kernels_;
    NcW7Flags                            w7_;
    NcProfiler                           prof_;

    uint32_t max_tokens_      = 2048;
    uint32_t max_logits_rows_ = 64;
    uint32_t moe_chunk_rows_  = 256;   // NAX path
    uint32_t moe_exact_rows_  = 256;   // rows-exact path (`inter` indexed by pair)
    uint32_t moe_win_tiles_   = 0;     // 0: unbounded `inter`
    uint32_t idx_chunk_rows_  = 64;
    uint32_t idx_topk_rows_   = 64;    // rows held by ws_idx_topk_
    uint32_t idx_stride_      = 2048;
    bool     mtp_enabled_     = false;
    uint32_t mtp_depth_       = 0;
    uint32_t spec_depth_      = 0;
    uint32_t verify_depth_    = 0;
    uint32_t prefill_base_    = 0;

    // Pre-allocated activation workspace (zero runtime allocations)
    MetalBuffer ws_streams_;
    MetalBuffer ws_x_norm_;
    MetalBuffer ws_sc_norm_;
    MetalBuffer ws_ffn_norm_;
    MetalBuffer ws_mix_out_;
    MetalBuffer ws_routed_out_;
    MetalBuffer ws_shared_out_;

    // GDP scratch
    MetalBuffer ws_gdp_q_, ws_gdp_k_, ws_gdp_v_, ws_gdp_qkv_;
    MetalBuffer ws_gdp_gate_, ws_gdp_dec_, ws_gdp_beta_, ws_gdp_o_;
    // W10 Compact-WY GDP prefill: factor records (allocated only when the lever is on) + per-step chunk tables.
    MetalBuffer ws_gdp_wy_, desc_gdp_wy_chunks_, desc_gdp_wy_seqs_;

    // DSA + Indexer scratch
    MetalBuffer ws_dsa_q_, ws_dsa_k_, ws_dsa_v_, ws_dsa_o_;
    MetalBuffer ws_idx_qn_, ws_idx_q_, ws_idx_k_, ws_idx_w_;
    MetalBuffer ws_idx_scores_, ws_idx_topk_;

    // Dense / Shared FFN + MoE scratch
    MetalBuffer ws_ffn_h_;
    MetalBuffer ws_router_lg_, ws_topk_ids_, ws_topk_w_;
    MetalBuffer ws_moe_z_, ws_moe_y_, ws_moe_scratch_;

    // Final + Logits + MTP scratch
    MetalBuffer ws_h_final_;
    MetalBuffer ws_logit_in_;
    MetalBuffer ws_logits_;
    MetalBuffer ws_argmax_;
    MetalBuffer ws_mtp_en_, ws_mtp_hn_, ws_mtp_cat_, ws_mtp_x0_, ws_mtp_h1_, ws_mtp_h2_, ws_mtp_hnext_;

    // Step descriptors (CPU-written unified memory, zero H2D copy)
    MetalBuffer desc_tok_ids_, desc_tok_pos_, desc_tok_slot_, desc_tok_state_out_;
    MetalBuffer desc_cu_seqlens_, desc_seq_state_in_, desc_src_code_, desc_draft_code_;
    MetalBuffer desc_seed_ids_, ws_seed_logits_, ws_active_rows_;

    uint32_t last_trunk_rows_   = 0;
    uint32_t last_mtp_rows_     = 0;
    uint32_t last_logit_rows_   = 0;
    static constexpr size_t             kMaxMtpSeqs = 4u * kMaxBatchSeqs;
    std::array<uint32_t, kMaxMtpSeqs>   mtp_prev_last_{};
    uint32_t                            mtp_prev_last_len_ = 0;

    // Row descriptors past `desc_chain0_` belong to chained MTP depths, which share one command buffer.
    bool     moe_force_simt_  = false;
    uint32_t desc_off_        = 0;
    uint32_t desc_chain0_     = 0;
    uint32_t desc_draft_meta0_ = 0;

    // Factor-tape descriptors and the INT4 draft head (absent when its flag is off)
    MetalBuffer desc_ssm_in_, desc_ssm_out_, desc_tok_tape_, desc_replay_;
    MetalBuffer draft_blocks_, draft_scales_;

    uint64_t early_reject_checks_     = 0;
    uint64_t early_reject_triggers_   = 0;
    uint64_t early_reject_saved_rows_ = 0;
};

class NemoChonkEngine final : public Engine {
public:
    static Status create(const EngineConfig& cfg,
                         const BundleInfo& info,
                         std::unique_ptr<NemoChonkEngine>* out);

    ~NemoChonkEngine() override;

    ModelFamily family() const noexcept override { return ModelFamily::NemoChonk; }
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;

    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;
    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override;
    armature::RuntimeAbFlags             runtime_ab_flags() const override;
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override;

    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // Prefix-cache & research whitebox diagnostics for unit & property tests.
    bool                                  prefix_cache_enabled() const noexcept;
    armature::cache::RecurrentPrefixStats prefix_cache_stats() const;
    size_t                                leading_system_tokens(std::span<const int32_t> prompt_ids) const noexcept;
    NcResearchStats                       research_stats() const noexcept;
    uint64_t                              early_reject_saved_rows() const noexcept;
    uint64_t                              early_reject_triggers() const noexcept;

private:
    struct Impl;
    NemoChonkEngine() = default;
    std::unique_ptr<Impl> impl_;
};

Status create_nemochonk_engine(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Engine>* out);

} // namespace dynamo::nemochonk

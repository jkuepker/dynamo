#pragma once

// src/models/inkling2/inkling_graph.hpp — Exact 48-Visit `inkling2_loop` Forward Graph,
// Composite KernelRegistry (auto-wiring Workers 2, 3, and 4), and InklingEngine Facade.
// M1: moved verbatim into `namespace dynamo::inkling2`; `InklingEngine` is `final` and reports
// `ModelFamily::Inkling2`. INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`).

#include "dynamo/engine.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "dflash_drafter.hpp"
#include "dspark_drafter.hpp"
#include "inkling2_config.hpp"
#include "inkling2_state_codec.hpp"
#include "inkling2_weights.hpp"
#include "kernels/inkling2_kernels.hpp"
#include "sampler.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace dynamo::inkling2 {

// Upfront vocab & length validation helpers shared by InklingEngine and InklingGraph.
inline Status inkling_validate_tokens(std::span<const int32_t> tokens, uint32_t vocab_size_real) {
    for (int32_t t : tokens) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size_real) {
            return Status::Err(ErrorCode::InvalidArgument, "inkling2: token id out of vocab range");
        }
    }
    return Status::Ok();
}

inline Status inkling_validate_submit_prompt(std::span<const int32_t> prompt_tokens,
                                             uint32_t vocab_size_real,
                                             uint32_t max_model_len) {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "Empty prompt_tokens");
    }
    if (prompt_tokens.size() >= max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "Prompt length exceeds max_model_len");
    }
    return inkling_validate_tokens(prompt_tokens, vocab_size_real);
}

inline Status inkling_validate_prompt_logprobs(std::span<const int32_t> prompt_tokens,
                                               uint32_t vocab_size_real,
                                               uint32_t max_model_len) {
    if (prompt_tokens.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "eval_prompt_logprobs: empty prompt");
    }
    if (prompt_tokens.size() > max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "eval_prompt_logprobs: prompt exceeds max_model_len");
    }
    return inkling_validate_tokens(prompt_tokens, vocab_size_real);
}

struct BatchAttnDecodeDispatch;
struct BatchAttnPrefillDispatch;

// Composite KernelRegistry composing Worker 2 (MoeDispatcher), Worker 3 (AttnDispatcher),
// and Worker 4 (DSparkDrafter + GpuSampler). Auto-wires on Phase 2 merge via __has_include!
class CompositeKernelRegistry final : public KernelRegistry {
public:
    CompositeKernelRegistry();
    ~CompositeKernelRegistry() override;

    Status init(MetalDevice& device) override;

    // Worker 2
    void encode_in_proj(MetalCommandStream& s, const InProjDispatch& p) override;
    void encode_wo_proj(MetalCommandStream& s, const WoProjDispatch& p) override;
    void encode_moe(MetalCommandStream& s, const MoeExpertDispatch& p) override;
    void encode_moe_fused_tail(MetalCommandStream& s, const MoeFusedTailDispatch& p) override;
    void encode_head_screen_greedy(MetalCommandStream& s, const HeadScreenDispatch& p) override;
    void encode_lm_head_full(MetalCommandStream& s, const LmHeadFullDispatch& p) override;

    // Worker 3
    void encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p) override;
    void encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p) override;
    void encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p) override;
    void encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p) override;
    void encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p) override;
    void encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p) override;
    void encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p) override;

    // Worker 4
    void encode_dspark_ingest(MetalCommandStream& s, const DSparkIngestDispatch& p) override;
    void encode_dspark_draft(MetalCommandStream& s, const DSparkBlockAndMarkovDispatch& p) override;
    void encode_sample_or_verify(MetalCommandStream& s, const SamplerDispatch& p) override;
    void encode_prompt_logprobs(MetalCommandStream& s, const PromptLogprobsTopKDispatch& p) override;

    DSparkDrafter&  dspark() noexcept { return dspark_; }
    DFlash2Drafter& dflash() noexcept { return dflash_; }
    const DFlash2Drafter& dflash() const noexcept { return dflash_; }
    GpuSampler&     sampler() noexcept { return sampler_; }

    // Phase 10 Tree Speculation hooks forwarded to AttnDispatcher & MoeDispatcher
    bool has_tree_support() const noexcept;
    void set_tree_topology(const int8_t parent[16],
                           const uint32_t pos_lane[16],
                           const uint32_t ancestor_mask[16],
                           uint32_t R);
    void clear_tree_topology();
    void encode_tree_commit_compact(MetalCommandStream& s,
                                    const SequenceKVState& slot,
                                    const KVCacheManager& kv_mgr,
                                    uint32_t pos0,
                                    uint32_t kv_page_tokens,
                                    const uint32_t win_lanes[16],
                                    uint32_t win_len,
                                    uint32_t num_cand_rows);

    // v0.12.0 Batched Decode & Packed Multi-Stream Prefill Attention hooks forwarded to AttnDispatcher
    void encode_attn_decode_batch(MetalCommandStream& s, const BatchAttnDecodeDispatch& p);
    bool supports_batch_attn_prefill(const BatchAttnPrefillDispatch& p) const noexcept;
    void encode_attn_prefill_nax_batch(MetalCommandStream& s, const BatchAttnPrefillDispatch& p);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    DSparkDrafter         dspark_;
    DFlash2Drafter        dflash_;
    GpuSampler            sampler_;
};

// Diagnostics recorded by InklingGraph during forward passes (for unit verification & telemetry).
struct ForwardTraceStats {
    uint32_t visits_executed       = 0;
    uint32_t full_visits_executed  = 0;
    uint32_t local_visits_executed = 0;
    uint32_t loop_restarts         = 0;
    uint32_t prelude_saves         = 0;
    uint32_t macro_fused_visits    = 0;
    uint32_t prefill_nax_visits    = 0;
    uint32_t head_screen_calls     = 0;
    uint32_t full_lm_head_calls    = 0;
    uint32_t dspark_taps_exported  = 0;
    std::array<uint32_t, 4> tap_visit_ids = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
};

struct SpecStepOutcome {
    std::vector<int32_t> emitted_tokens;
    uint32_t             draft_proposed = 0;
    uint32_t             draft_accepted = 0;
    bool                 used_suffix    = false;
    bool                 used_dspark    = false;
    bool                 eos_hit        = false;
    double               step_ms        = 0.0;
};

// Per-slot `logit_bias` capacity; matches the server's 1024-entry request cap.
inline constexpr uint32_t kLogitBiasSlotEntries = 1024u;

inline uint32_t inkling_copy_logit_bias(const std::vector<std::pair<int32_t, float>>& bias,
                                        int32_t* ids,
                                        float* vals) noexcept {
    const uint32_t n = static_cast<uint32_t>(bias.size() < kLogitBiasSlotEntries ? bias.size() : kLogitBiasSlotEntries);
    for (uint32_t i = 0u; i < n; ++i) {
        ids[i]  = bias[i].first;
        vals[i] = bias[i].second;
    }
    return n;
}

// Exact 48-visit `inkling2_loop` graph executor driving all 5 serving modes:
//   (a) chunked prefill (chunk=2048), (b) 1-row macro-fused decode,
//   (c) K+1 speculative verify with open_verify/commit_open zero-rollback cursor,
//   (d) continuous batched decode (max_batch=16), and
//   (e) teacher-forced prompt_logprobs extraction (top-K + actual token).
class InklingGraph {
public:
    InklingGraph(const EngineConfig& cfg,
                 const DynamoWeights& weights,
                 MetalDevice& device,
                 MetalCommandStream& stream,
                 KernelRegistry& kernels,
                 KVCacheManager& kv_mgr,
                 MemoryArena& arena,
                 InklingStateCodec* codec = nullptr);
    ~InklingGraph() = default;

    Status init();

    // Execute 48-visit forward pass for `tokens[0..num_tokens-1]` starting at `pos0`.
    // Populates `tap_bufs_[0..3]` for `[5, 23, 41, 48]` and `h_final_` (`[num_tokens, 2304]`).
    Status encode_forward_48_visits(SequenceKVState& slot,
                                    const int32_t* tokens,
                                    uint32_t num_tokens,
                                    uint32_t pos0,
                                    bool open_verify,
                                    bool export_dspark_taps,
                                    ForwardTraceStats* out_trace = nullptr,
                                    bool force_exact_rows = false,
                                    const DFlashTreePlan* tree_plan = nullptr,
                                    uint32_t tap_dst_row_offset = 0u,
                                    uint32_t tap_src_row_start = 0u);

    // (a) Chunked prefill over `tokens[start_pos .. total_len)` in chunks of `cfg_.prefill_chunk`.
    // Samples first generated token on the final chunk and ingests committed prompt taps into DSpark.
    Status run_chunked_prefill(SequenceKVState& slot,
                               const int32_t* all_tokens,
                               uint32_t total_len,
                               uint32_t start_pos,
                               const SamplingParams& sampling,
                               const BufferView& grammar_mask,
                               uint32_t generated_so_far,
                               int32_t* out_first_token,
                               bool* out_eos,
                               ForwardTraceStats* out_trace = nullptr);

    // Single chunked prefill step `[pos .. pos + chunk_len)` for continuous-batch interleaving.
    // Populates `out_first_token` & `out_eos` when `pos + chunk_len == total_len`.
    Status run_prefill_step(SequenceKVState& slot,
                            const int32_t* all_tokens,
                            uint32_t total_len,
                            uint32_t pos,
                            uint32_t chunk_len,
                            const SamplingParams& sampling,
                            const BufferView& grammar_mask,
                            uint32_t generated_so_far,
                            bool export_dspark_taps,
                            int32_t* out_first_token,
                            bool* out_eos,
                            ForwardTraceStats* out_trace = nullptr);

    // Packed multi-stream chunked prefill sharing 48-visit model/MoE weights across `B=2..16`
    // streams (`sum(chunk_lens) <= max_chunk_rows_`, each `chunk_lens[b] <= 2048`).
    Status run_packed_prefill_step(SequenceKVState* const* slots,
                                   const int32_t* const* all_tokens,
                                   const uint32_t* total_lens,
                                   const uint32_t* positions,
                                   const uint32_t* chunk_lens,
                                   const SamplingParams* const* samplings,
                                   const uint32_t* generated_counts,
                                   const bool* export_dspark_flags,
                                   uint32_t num_streams,
                                   int32_t* out_first_tokens,
                                   bool* out_eos_flags,
                                   ForwardTraceStats* out_trace = nullptr);

    // (b) 1-row macro-fused decode step (uses HeadScreen on greedy 1-row when eligible).
    Status run_decode_step(SequenceKVState& slot,
                           int32_t input_token,
                           uint32_t pos,
                           const SamplingParams& sampling,
                           const BufferView& grammar_mask,
                           uint32_t generated_so_far,
                           int32_t* out_next_token,
                           bool* out_eos,
                           ForwardTraceStats* out_trace = nullptr,
                           bool capture_dspark_taps = true,
                           std::function<void()> on_gpu_in_flight = nullptr);

    // (c) K+1 Speculative verify step using `open_verify` / `commit_open` zero-rollback cursor
    // and mandatory softcap-30 sampler / rejection verification.
    Status run_spec_verify_step(SequenceKVState& slot,
                                int32_t anchor_token,
                                uint32_t pos0,
                                const int32_t* draft_ids,
                                const float* draft_probs, // nullptr for Greedy or SampledSpec::Match
                                uint32_t draft_k,
                                const SamplingParams& sampling,
                                const BufferView& grammar_mask,
                                uint32_t generated_so_far,
                                SpecStepOutcome* out_outcome,
                                ForwardTraceStats* out_trace = nullptr,
                                bool defer_dspark_ingest = false,
                                bool capture_dspark_taps = true,
                                std::function<void()> on_gpu_in_flight = nullptr,
                                bool defer_pending_tap_flush = false);

    // (d) Continuous batched decode across `B <= max_num_seqs` active sequences (1 token each).
    Status run_batched_decode_step(SequenceKVState* const* slots,
                                   const int32_t* input_tokens,
                                   const uint32_t* positions,
                                   const SamplingParams* const* samplings,
                                   const uint32_t* generated_counts,
                                   uint32_t batch_size,
                                   int32_t* out_next_tokens,
                                   bool* out_eos_flags,
                                   ForwardTraceStats* out_trace = nullptr,
                                   std::function<void()> on_gpu_in_flight = nullptr,
                                   uint32_t capture_dspark_mask = 0u);

    // (e) Teacher-forced `prompt_logprobs` extraction (top-K + actual token after softcap-30).
    Status eval_prompt_logprobs(SequenceKVState& slot,
                                const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out);

    // Trigger Stage-1 DSpark MTP7 drafting for `anchor_token` at `anchor_pos`.
    Status run_dspark_draft(SequenceKVState& slot,
                            int32_t anchor_token,
                            uint32_t anchor_pos,
                            uint32_t max_k,
                            float cum_cut,
                            float step_tau,
                            float temperature,
                            uint64_t rng_seed,
                            int32_t* out_draft_ids,
                            float* out_draft_probs,
                            uint32_t* out_draft_k);

    // Batched B=1..4 single-CB DSpark drafting (`B * (max_k_stride + 1) <= 16`).
    Status run_batched_dspark_draft(SequenceKVState* const* slots,
                                    const int32_t* anchor_tokens,
                                    const uint32_t* anchor_positions,
                                    const uint32_t* max_ks,
                                    uint32_t batch_size,
                                    float cum_cut,
                                    float step_tau,
                                    float temperature,
                                    uint64_t rng_seed,
                                    uint32_t out_stride,
                                    int32_t* out_draft_ids,
                                    float* out_draft_probs,
                                    uint32_t* out_draft_ks,
                                    std::function<void()> on_gpu_in_flight = nullptr);

    // Native Metal 4 Block-Diffusion DFlash2 drafting (solo K<=15 & batched B=2..4).
    Status run_dflash_draft(SequenceKVState& slot,
                            int32_t anchor_token,
                            uint32_t anchor_pos,
                            uint32_t max_k,
                            float temperature,
                            uint64_t rng_seed,
                            bool ignore_eos,
                            int32_t* out_draft_ids,
                            float* out_draft_probs,
                            uint32_t* out_draft_k,
                            std::function<void()> on_gpu_in_flight = nullptr);

    // Phase 10 Adaptive Multi-Branch DFlash2 Tree Drafting & Lossless Tree Verification.
    Status run_dflash_draft_tree(SequenceKVState& slot,
                                 int32_t anchor_token,
                                 uint32_t anchor_pos,
                                 uint32_t max_k,
                                 const DFlashTreeConfig& tree_cfg,
                                 float temperature,
                                 uint64_t rng_seed,
                                 bool ignore_eos,
                                 DFlashTreePlan* out_plan,
                                 int32_t* out_trunk_ids,
                                 float* out_trunk_probs,
                                 uint32_t* out_trunk_k,
                                 std::function<void()> on_gpu_in_flight = nullptr);

    Status run_tree_verify_step(SequenceKVState& slot,
                                const DFlashTreePlan& plan,
                                uint32_t pos0,
                                const SamplingParams& sampling,
                                const BufferView& grammar_mask,
                                uint32_t generated_so_far,
                                SpecStepOutcome* out_outcome,
                                ForwardTraceStats* out_trace = nullptr,
                                bool defer_dspark_ingest = false,
                                bool capture_dspark_taps = true,
                                std::function<void()> on_gpu_in_flight = nullptr);

    Status run_batched_dflash_draft(SequenceKVState* const* slots,
                                    const int32_t* anchor_tokens,
                                    const uint32_t* anchor_positions,
                                    uint32_t max_k,
                                    uint32_t batch_size,
                                    float temperature,
                                    uint64_t rng_seed,
                                    uint32_t ignore_eos_mask,
                                    uint32_t out_stride,
                                    int32_t* out_draft_ids,
                                    float* out_draft_probs,
                                    uint32_t* out_draft_ks,
                                    std::function<void()> on_gpu_in_flight = nullptr,
                                    const float* per_stream_temps = nullptr,
                                    const uint64_t* per_stream_seeds = nullptr,
                                    float* out_draft_cums = nullptr);

    void reset_dflash_slot(uint32_t slot_idx, uint32_t valid_pos_lo = 0u) noexcept;

    // Batched speculative verification for `B=2..16` streams (`sum(1 + draft_ks[b]) <= 64`).
    Status run_batched_spec_verify_step(SequenceKVState* const* slots,
                                        const int32_t* anchor_tokens,
                                        const uint32_t* positions,
                                        const int32_t* flat_draft_ids,
                                        const uint32_t* draft_ks,
                                        const SamplingParams* const* samplings,
                                        const uint32_t* generated_counts,
                                        uint32_t batch_size,
                                        SpecStepOutcome* out_outcomes,
                                        ForwardTraceStats* out_trace = nullptr,
                                        bool defer_dspark_ingest = true,
                                        uint32_t capture_dspark_mask = 0u,
                                        std::function<void()> on_gpu_in_flight = nullptr,
                                        const float* flat_draft_probs = nullptr,
                                        const uint32_t* cand_row_offsets = nullptr);

    // Ingest committed target taps `[0..num_commit)` from `tap_bufs_` (at `tap_row_offset`) into DSpark ctx_kv & f_rnn.
    void encode_commit_dspark_taps(SequenceKVState& slot,
                                   uint32_t pos0,
                                   uint32_t num_commit,
                                   uint32_t tap_row_offset = 0u);
    void clear_pending_dspark_taps() noexcept { pending_taps_.clear(); }
    void clear_pending_dspark_tap_for_slot(const SequenceKVState* slot) noexcept;
    bool has_pending_dspark_tap_for_slot(const SequenceKVState* slot) const noexcept;
    bool has_batched_dspark() const noexcept;
    bool has_dflash() const noexcept { return use_dflash_; }
    const char* dflash_prec_name() const noexcept;
    bool dflash_only() const noexcept { return dflash_only_; }
    bool dflash_tree_enabled() const noexcept { return dflash_tree_enabled_; }
    bool dflash_tree_enabled_for_temp(float temperature) const noexcept {
        return dflash_tree_enabled_ && (dflash_tree_force_on_ || temperature > 0.0f);
    }
    uint32_t dflash_k() const noexcept { return dflash_k_; }
    bool has_drafter() const noexcept { return use_dflash_ || weights_.dspark().loaded; }

    // Runtime A/B toggle support (`dynamo-bench` within-process paired ABBA).
    void set_head_screen_enabled(bool enabled) noexcept { head_screen_enabled_ = enabled; }
    bool head_screen_enabled() const noexcept { return head_screen_enabled_; }

    const BufferView& tap_buffer(uint32_t idx) const noexcept { return tap_bufs_[idx]; }

private:
    void encode_embed_norm(const BufferView& tok_ids_view, uint32_t num_tokens, const BufferView& out_x0);
    bool can_use_head_screen(const SamplingParams& sp,
                             const BufferView& grammar_mask,
                             uint32_t generated_so_far) const noexcept;
    void encode_head_and_sample(const BufferView& h_rows,
                                uint32_t num_rows,
                                uint32_t pos0,
                                const SamplingParams& sp,
                                uint32_t seq_id,
                                const BufferView& grammar_mask,
                                uint32_t generated_so_far,
                                bool is_verify_step,
                                const BufferView& draft_ids_view,
                                const BufferView& draft_probs_view,
                                ForwardTraceStats* trace);
    void flush_pending_dspark_taps_in_frame(SequenceKVState* active_slot) noexcept;
    Status run_batched_step_impl(SequenceKVState* const* slots,
                                 const int32_t* flat_input_tokens,
                                 const uint32_t* positions,
                                 const uint32_t* row_counts,
                                 uint32_t total_rows,
                                 uint32_t num_streams,
                                 bool is_verify,
                                 const int32_t* flat_draft_ids,
                                 const SamplingParams* const* samplings,
                                 const uint32_t* generated_counts,
                                 int32_t* out_next_tokens,
                                 bool* out_eos_flags,
                                 SpecStepOutcome* out_spec_outcomes,
                                 ForwardTraceStats* out_trace,
                                 bool defer_dspark_ingest,
                                 uint32_t capture_dspark_mask,
                                 std::function<void()> on_gpu_in_flight,
                                 const float* flat_draft_probs = nullptr,
                                 const uint32_t* cand_row_offsets = nullptr);

    EngineConfig         cfg_;
    const DynamoWeights& weights_;
    MetalDevice&         device_;
    MetalCommandStream&  stream_;
    KernelRegistry&      kernels_;
    KVCacheManager&      kv_mgr_;
    MemoryArena&         arena_;
    InklingStateCodec*   codec_ = nullptr; // family ring state (DSpark L1 growth); nullptr => none

    // v0.18.0 `KVCacheManager::ensure_capacity` / `open_verify` semantics: generic pages, then the family's
    // DSpark L1 growth (formerly inside the cache).
    Status ensure_kv_capacity(SequenceKVState& slot, uint32_t target_len);
    Status open_kv_verify(SequenceKVState& slot, uint32_t candidate_rows);

    bool          initialized_         = false;
    bool          head_screen_enabled_ = true;
    uint32_t      max_chunk_rows_      = 2048;
    MetalPipeline pl_embed_norm_;
    MetalPipeline pl_rmsnorm_;
    bool          has_embed_pipeline_  = false;

    MetalPipeline pl_batch_loop_msg_pre_;
    MetalPipeline pl_batch_visit_prep_;
    MetalPipeline pl_batch_mix_route_part_;
    MetalPipeline pl_batch_loop_down_;
    MetalPipeline pl_batch_loop_gf_y_;
    MetalPipeline pl_batch_loop_norm_;
    MetalPipeline pl_batch_loop_gf_y_norm_;
    MetalPipeline pl_batch_route_union_;
    MetalPipeline pl_batch_route_logits_nc_;
    MetalPipeline pl_batch_topk_only_;
    MetalPipeline pl_batch_route_nax_sk_m16_;
    MetalPipeline pl_batch_route_nax_sk_m32_;
    MetalPipeline pl_batch_route_nax_sk_m64_;
    MetalPipeline pl_batch_topk_sk_;
    MetalPipeline pl_batch_loop_down_nax_sk_m16_;
    MetalPipeline pl_batch_loop_down_nax_sk_m32_;
    MetalPipeline pl_batch_loop_down_nax_sk_m64_;
    MetalPipeline pl_batch_loop_gf_y_nax_sk_;
    MetalPipeline pl_batch_loop_norm_288_;
    MetalPipeline pl_batch_loop_norm_route_nax_sk_m16_;
    MetalPipeline pl_batch_loop_gf_y_nax_bn64_m16_;
    MetalPipeline pl_batch_loop_gf_y_nax_bn64_m32_;
    MetalPipeline pl_batch_visit_prep_288_;
    MetalPipeline pl_batch_conv_next_mix_;
    MetalPipeline pl_batch_conv_next_mix_fast_;
    MetalPipeline pl_batch_embed_l0_norm_;
    MetalPipeline pl_batch_loop_msg_pre_288_;
    MetalPipeline pl_batch_visit_prep_288_copy_;
    MetalPipeline pl_batch_conv_next_mix_v090_;
    MetalPipeline pl_batch_topk_sk_nowrite_;
    MetalPipeline pl_batch_route_bn32_sk_m16_;
    MetalPipeline pl_batch_route_bn32_sk_m32_;
    MetalPipeline pl_batch_route_bn32_sk_m64_;
    MetalPipeline pl_batch_loop_norm_route_bn32_sk_m16_;
    MetalPipeline pl_batch_loop_norm_route_bn32_sk_m32_;
    MetalPipeline pl_batch_loop_norm_route_bn32_sk_m64_;
    MetalPipeline pl_batch_loop_gf_y_nax_bn64_half_m16_;
    MetalPipeline pl_batch_loop_gf_y_nax_bn64_half_m32_;
    MetalPipeline pl_batch_loop_norm_288_half_;
    MetalPipeline pl_batch_inproj_aux_fp8_nax_m16_;
    MetalPipeline pl_batch_inproj_aux_fp8_nax_m32_;
    MetalPipeline pl_batch_inproj_aux_fp8_nax_m64_;
    MetalPipeline pl_r8_loop_prep_pair_;
    MetalPipeline pl_r8_ctrl_down_exact_;
    MetalPipeline pl_r8_loop_gf_exact_;
    MetalPipeline pl_r8_loop_norm_256_;
    MetalPipeline pl_r8_sconv_mlp_norm_exact_;
    MetalPipeline pl_r8_route_exact_;
    MetalPipeline pl_r8_topk_union_exact_;
    MetalPipeline pl_batch_attn_m1_h24_;
    MetalPipeline pl_batch_attn_m1_g3_;
    MetalPipeline pl_batch_attn_mr2_g3_;
    MetalPipeline pl_batch_attn_mr3_g3_;
    MetalPipeline pl_batch_attn_mr4_g3_;
    MetalPipeline pl_batch_attn_mr6_g3_;
    MetalPipeline pl_batch_attn_m1_wht_g3_;
    MetalPipeline pl_batch_attn_mr2_wht_g3_;
    MetalPipeline pl_batch_attn_mr3_wht_g3_;
    MetalPipeline pl_batch_attn_mr4_wht_g3_;
    MetalPipeline pl_batch_attn_mr6_wht_g3_;
    MetalPipeline pl_packed_sconv_ring_write_;
    MetalPipeline pl_packed_save_rows_;
    MetalPipeline pl_packed_scatter_rows_;
    MetalPipeline pl_packed_fix_mix_route_;
    MetalPipeline pl_packed_fix_route_nax_topk_;
    MetalPipeline pl_packed_fix_conv_next_mix_;
    MetalPipeline pl_v010_loop_norm_route_bn16_sk_z_;
    MetalPipeline pl_v010_msg_pre_norm_288_;
    MetalPipeline pl_v010_mix_route_part_slim_;
    MetalPipeline pl_v010_conv_next_mix_slim_;
    MetalPipeline pl_v010_visit_prep_slim_;
    MetalPipeline pl_v010_loop_down_nax_sk_split_m16_;
    MetalPipeline pl_v010_loop_down_nax_sk_split_m32_;
    MetalPipeline pl_v010_loop_down_nax_sk_split_m64_;
    MetalPipeline pl_v010_loop_gf_y_nax_bn64_direct_bf16_m16_;
    MetalPipeline pl_v010_loop_gf_y_nax_bn64_direct_bf16_m32_;
    MetalPipeline pl_v011_pk_loop_msg_coeffs_;
    MetalPipeline pl_v011_pk_visit_prep_u_;
    MetalPipeline pl_v011_pk_mix_route_part_;
    MetalPipeline pl_v011_pk_conv_next_mix_;
    MetalPipeline pl_v011_pk_ctrl_down_dequant_;
    MetalPipeline pl_v011_pk_loop_down_implicit_;
    MetalPipeline pl_v011_pk_loop_gf_y_implicit_;
    MetalPipeline pl_v011_pk_loop_gf_y_implicit_bf16_;
    MetalPipeline pl_v011_pk_loop_norm_y_half_;
    MetalPipeline pl_v011_pk_route_nax_topk_;
    MetalPipeline pl_v011_pk_loop_norm_route_nax_topk_;
    MetalPipeline pl_v012_pk_loop_msg_coeffs_hybrid_;
    MetalPipeline pl_v012_pk_loop_down_implicit_b01_;
    MetalPipeline pl_v012_pk_loop_gf_y_implicit_bf16_b01_;
    MetalPipeline pl_v012_pk_mix_route_part_;
    MetalPipeline pl_v012_pk_conv_next_mix_;
    MetalPipeline pl_v012_pk_visit_prep_u_;
    MetalPipeline pl_v013_pk_loop_full_route_msgu_;
    MetalPipeline pl_v011_p12_decode_bf16_;
    MetalPipeline pl_v011_loop_down_nax_sk_direct_bf16_m16_;
    MetalPipeline pl_v011_loop_down_nax_sk_direct_bf16_m32_;
    MetalPipeline pl_v011_loop_down_nax_sk_direct_bf16_m64_;
    MetalPipeline pl_v012_loop_norm_route_bn16_sk_m16_;
    MetalPipeline pl_v012_inproj_aux_fp8_nax_direct_m16_;
    // v0.13.0 Fast-Batch Dispatch Collapse pipelines (`R <= 8`, -94d, strict 0-bit-diff!)
    MetalPipeline pl_v013_batch_precomp_h_msg_;
    MetalPipeline pl_v013_batch_mix_route_down_m1_;
    MetalPipeline pl_v013_batch_mix_route_down_m2_;
    MetalPipeline pl_v013_batch_conv_next_mix_down_m1_;
    MetalPipeline pl_v013_batch_conv_next_mix_down_m2_;
    MetalPipeline pl_v013_batch_visit_prep_down_m1_;
    MetalPipeline pl_v013_batch_visit_prep_down_m2_;
    MetalPipeline pl_v013_loop_gf_y_bf16_h_m16_;
    MetalPipeline pl_v013_batch_mix_route_base_1disp_m1_;
    MetalPipeline pl_v013_batch_mix_route_base_1disp_m2_;
    // v0.14.0 Packed Prefill cm/mr 0-bit-diff high-throughput pipeline
    MetalPipeline pl_v014_pk_loop_down_implicit_b01_s3_m32_;
    // v0.14.0 Fast-Batch R=8..64 glue collapse pipelines
    MetalPipeline pl_v014_inproj_aux_fp8_nax_direct_m32_;
    MetalPipeline pl_v014_loop_gf_y_nax_bn64_dual_m16_;
    // v0.15.0 Fast-Batch R=17..64 (B=16) uint4 + 1-pass Q=3 pipelines
    MetalPipeline pl_v015_conv_next_mix_slim_u4_;
    MetalPipeline pl_v015_loop_norm_288_f32_u4_;
    // v0.16.0 Fast-Batch R=16..64 (B=16) 1-pass uint4 MixRoute pipeline
    MetalPipeline pl_v016_mix_route_part_slim_u4_;
    // v0.16.0 Packed Prefill looped MixRoute strict 0-bit-diff pipeline
    MetalPipeline pl_v016_pk_loop_full_route_msgu_;
    // v0.17.0 Fast-Batch R=25..64 (B=16) Left-Only NAX Down (`DYNAMO_NO_V017_BATCH_OPT=1`)
    MetalPipeline pl_v017_loop_down_nax_sk_left_bf16_m32_;
    MetalPipeline pl_v017_loop_down_nax_sk_left_bf16_m64_;
    MetalBuffer   ctrl_bf16_buf_;
    struct CachedCtrlViews {
        QuantWeightView down;
        QuantWeightView gain;
        QuantWeightView forget;
    };
    std::array<std::array<CachedCtrlViews, 4>, 16> ctrl_bf16_cache_{};
    bool          has_batch_pipelines_        = false;
    bool          has_packed_fix_pipelines_   = false;
    bool          has_v011_packed_opt_        = false;
    bool          has_v012_packed_opt_        = false;
    bool          has_v013_packed_fuse_       = false;
    bool          has_v014_packed_opt_        = false;
    bool          has_v016_packed_opt_        = false;
    bool          has_batch_v011_opt_         = false;
    bool          has_batch_v012_opt_         = false;
    bool          has_v013_batch_opt_         = false;
    bool          has_v014_batch_opt_         = false;
    bool          has_v015_batch_opt_         = false;
    bool          has_v016_batch_opt_         = false;
    bool          has_v017_batch_opt_         = false;
    bool          has_ctrl_bf16_cache_        = false;
    bool          has_batch_v010_opt_         = false;
    bool          has_batch_loop_fused_norm_  = false;
    bool          has_batch_route_split_      = false;
    bool          has_batch_route_nax_        = false;
    bool          has_batch_loop_nax_         = false;
    bool          has_batch_v080_opt_         = false;
    bool          has_batch_v090_opt_         = false;
    bool          has_batch_inproj_aux_v090_  = false;
    bool          has_batch_visit_prep_288_   = false;
    bool          has_batch_conv_next_fast_   = false;
    bool          has_r8_exact_opt_           = false;
    bool          has_batch_attn_h24_         = false;
    bool          has_batch_attn_g3_          = false;
    bool          has_batch_attn_mr2_g3_      = false;
    bool          has_batch_attn_mr3_g3_      = false;
    bool          has_batch_attn_mr4_g3_      = false;
    bool          has_batch_attn_mr6_g3_      = false;
    bool          has_batch_attn_m1_wht_g3_   = false;
    bool          has_batch_attn_mr2_wht_g3_  = false;
    bool          has_batch_attn_mr3_wht_g3_  = false;
    bool          has_batch_attn_mr4_wht_g3_  = false;
    bool          has_batch_attn_mr6_wht_g3_  = false;
    bool          batch_weights_supported_    = false;
    CompositeKernelRegistry* comp_kernels_    = nullptr;
    std::vector<BufferView>  batch_conv_attn_views_;
    std::vector<BufferView>  batch_conv_mlp_views_;

    MetalBuffer   batch_pair_buf_;
    MetalBuffer   batch_dest_buf_;
    MetalBuffer   batch_h_buf_;
    MetalBuffer   batch_y_ws_;
    MetalBuffer   batch_ss_ws_;
    MetalBuffer   batch_route_logits_;
    MetalBuffer   batch_ctr_;
    MetalBuffer   batch_dummy_;
    MetalBuffer   batch_attn_descs_;
    MetalBuffer   batch_attn_wht_descs_;
    MetalBuffer   batch_msgs_norm_buf_;
    MetalBuffer   batch_h_msg_buf_;
    MetalBuffer   batch_h_bf16_buf_;
    MetalBuffer   batch_ctrl_wr_ptrs_;
    MetalBuffer   batch_conv_attn_ptrs_;
    MetalBuffer   batch_conv_mlp_ptrs_;
    MetalBuffer   packed_dummy_conv_ring_;
    MetalBuffer   packed_saved_partial_;
    MetalBuffer   packed_fix_msg_;
    MetalBuffer   packed_fix_x0_;
    MetalBuffer   packed_fix_x1_;
    MetalBuffer   packed_fix_x2_;
    MetalBuffer   packed_fix_ids_;
    MetalBuffer   packed_fix_wts_;

    struct PendingTapEntry {
        SequenceKVState* slot           = nullptr;
        uint32_t         pos0           = 0;
        uint32_t         num_commit     = 0;
        uint32_t         tap_row_offset = 0;
    };
    std::vector<PendingTapEntry> pending_taps_;

    // Pre-allocated workspace slices from static MemoryArena (zero runtime allocations!)
    BufferView blocks_buf_;          // [4, max_chunk_rows, 2304] BF16
    BufferView partial_buf_;         // [max_chunk_rows, 2304] BF16
    BufferView prelude_partial_buf_; // [max_chunk_rows, 2304] BF16
    BufferView pass_msgs_buf_;       // [12, 4, max_chunk_rows, 2304] F32
    BufferView h_final_buf_;         // [max_chunk_rows, 2304] BF16
    BufferView tap_bufs_[4];         // [max_chunk_rows, 2304] BF16 for taps {5, 23, 41, 48}

    BufferView scratch_x_q_, scratch_x_k_, scratch_x_v_; // [max_chunk_rows, 2304] BF16
    BufferView scratch_q_, scratch_r_, scratch_gate_, scratch_sink_;
    BufferView scratch_k_, scratch_v_, scratch_k_taps_, scratch_v_taps_;
    BufferView scratch_attn_gated_, scratch_attn_proj_, scratch_attn_conv_;
    BufferView scratch_split_kv_, scratch_prefill_ws_;
    BufferView scratch_mlp_in_, scratch_expert_ids_, scratch_expert_wts_;
    BufferView scratch_union_table_, scratch_indirect_grid_, scratch_tg_counter_;
    BufferView scratch_moe_mid_, scratch_half_x_, scratch_moe_out_;

    // Head, Sampler, DSpark & Feedback Ring unified-memory buffers
    BufferView token_ids_in_;         // [max_chunk_rows] I32
    BufferView logits_buf_;           // [max_plp_rows, 200058] F32
    BufferView head_screen_cands_;    // [65] I32
    BufferView head_screen_out_id_;   // [1] I32
    BufferView head_screen_out_max_;  // [1] F32
    BufferView bias_ids_buf_;         // [slots x kLogitBiasSlotEntries] I32
    BufferView bias_vals_buf_;        // [slots x kLogitBiasSlotEntries] F32
    BufferView draft_ids_buf_;        // [16] I32
    BufferView draft_probs_buf_;      // [16] F32
    BufferView draft_k_buf_;          // [16] U32
    BufferView anchor_embed_buf_;     // [16, 2304] BF16
    BufferView dflash_mask_tok_buf_;  // [16] I32
    BufferView dflash_mask_embed_buf_;// [2304] BF16
    bool       use_dflash_           = false;
    bool       dflash_only_          = false;
    bool       dflash_tree_enabled_  = false;
    bool       dflash_tree_force_on_ = false;
    uint32_t   dflash_k_             = 7u;
    BufferView feedback_ring_;        // [64] TokenFeedbackSlot (64 B each)
    BufferView plp_prompt_ids_;       // [max_plp_rows] I32
    BufferView plp_out_ids_;          // [max_plp_rows, 65] I32
    BufferView plp_out_logprobs_;     // [max_plp_rows, 65] F32
    BufferView plp_out_ranks_;        // [max_plp_rows, 65] I32

    uint32_t feedback_cursor_  = 0;
    uint32_t max_plp_rows_     = 256;
    uint64_t split_kv_per_seq_ = 0;
};

// Concrete Engine implementation connecting InklingGraph + SuffixAutomaton + DSpark cascade + KVCacheManager.
class InklingEngine final : public Engine {
public:
    // Member order == destruction order (reverse): kernels, kv_mgr, codec (outlives kv_mgr), weights, ...
    struct OwnedDeps {
        std::unique_ptr<MetalDevice>        device;
        std::unique_ptr<MetalCommandStream> stream;
        std::unique_ptr<MemoryArena>        arena;
        std::unique_ptr<DynamoWeights>      weights;
        std::unique_ptr<InklingStateCodec>  codec;   // family ring state; must outlive kv_mgr
        std::unique_ptr<KVCacheManager>     kv_mgr;
        std::unique_ptr<KernelRegistry>     kernels;
    };

    InklingEngine(EngineConfig cfg, OwnedDeps deps);
    ~InklingEngine() override;

    Status init();

    ModelFamily family() const noexcept override { return ModelFamily::Inkling2; }

    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override { return ready_.load(std::memory_order_acquire); }

    Status submit(GenerationRequest req, TokenCallback on_event) override;

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override;

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override;
    armature::RuntimeAbFlags runtime_ab_flags() const override {
        return {ab_spec_enabled_.load(std::memory_order_relaxed),
                ab_head_screen_enabled_.load(std::memory_order_relaxed),
                ab_cut_override_.load(std::memory_order_relaxed)};
    }

    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    InklingGraph& graph() noexcept { return *graph_; }

    // v0.11.0: Clamp marginal Suffix proposals (draft_k in {8,9,10}) down to kDsparkMaxDraft (7, R=8 macro)
    // to eliminate the R=9..11 verify cliff; preserve >=11 for long verbatim suffix runs.
    // Rollback: DYNAMO_NO_V011_SUFFIX_R8_CLAMP=1.
    static uint32_t clamp_suffix_draft_k(uint32_t draft_k) noexcept;

private:
    struct QueuedRequest {
        GenerationRequest req;
        TokenCallback     cb;
    };
    struct ActiveSequence;

    void worker_loop();
    void admit_requests(std::vector<ActiveSequence>& active,
                        std::vector<bool>& slot_used,
                        uint32_t max_batch);
    void finish_sequence(std::vector<ActiveSequence>& active,
                         size_t idx,
                         std::vector<bool>& slot_used,
                         FinishReason reason,
                         std::string err_msg,
                         std::vector<int32_t> final_tokens = {});
    void step_prefill_seq(std::vector<ActiveSequence>& active,
                          size_t idx,
                          std::vector<bool>& slot_used,
                          uint32_t chunk_cap,
                          bool allow_dspark);
    void step_prefill_packed(std::vector<ActiveSequence>& active,
                             const std::vector<size_t>& chosen_idxs,
                             const std::vector<uint32_t>& want_lens,
                             std::vector<bool>& slot_used,
                             const std::vector<bool>& allow_dspark_flags);
    void step_solo_decode(std::vector<ActiveSequence>& active,
                          size_t idx,
                          std::vector<bool>& slot_used,
                          bool allow_cascade);
    void step_batched_decode(std::vector<ActiveSequence>& active,
                             const std::vector<size_t>& decode_idxs,
                             std::vector<bool>& slot_used,
                             bool preserve_dspark = false);
    void step_batched_spec_decode(std::vector<ActiveSequence>& active,
                                  const std::vector<size_t>& decode_idxs,
                                  std::vector<bool>& slot_used);
    void flush_deferred_emits();
    void capture_pending_snapshot_locked(ActiveSequence& seq);
    void ensure_sam_ingested_locked(ActiveSequence& seq);

    struct DeferredEmit {
        TokenCallback        cb;
        std::vector<int32_t> tokens;
    };
    std::vector<DeferredEmit> deferred_emits_;

    EngineConfig                  cfg_;
    OwnedDeps                     deps_;
    std::unique_ptr<InklingGraph> graph_;

    std::atomic<bool> ready_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    // Runtime A/B flags (mutex-free atomics for paired ABBA sweeps)
    std::atomic<bool>  ab_spec_enabled_{true};
    std::atomic<bool>  ab_head_screen_enabled_{true};
    std::atomic<float> ab_cut_override_{-1.0f};

    AdaptiveSpecState adaptive_spec_;

    mutable std::mutex      exec_mu_; // Serializes GPU graph/slot-0 access between worker_loop & eval_prompt_logprobs
    mutable std::mutex      queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<QueuedRequest> pending_;
    std::thread             worker_thread_;
    uint32_t                batch_probe_step_ = 0;
    std::atomic<uint64_t>   next_req_id_{1};

    // Live slot & Prometheus counters
    mutable std::mutex      state_mu_;
    std::vector<SlotStatus> slots_;
    PrometheusSnapshot      metrics_;
};

// Update per-sequence EMA draft length K cleanly inside [k_min, k_max].
uint32_t next_adaptive_draft_k(float* k_ema,
                               uint32_t k_used,
                               uint32_t proposed,
                               uint32_t accepted,
                               uint32_t k_min,
                               uint32_t k_max) noexcept;

} // namespace dynamo::inkling2

#pragma once

// src/model/sampler.hpp — Deterministic GPU Sampler, Speculative Rejection Verify & Prompt Logprobs
// Implements Worker 4's `encode_sample_or_verify` and `encode_prompt_logprobs` contracts.
// Mandatory `30.0f * tanh(x / 30.0f)` softcap applied before any T>0 draw, rejection test, or log-softmax.

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <string>

#include "kernels/inkling2_kernels.hpp"

// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric changes).
namespace dynamo::inkling2 {

// Exact POD matching Metal `DynamoTreeVerifyMeta`.
struct TreeVerifyMeta {
    int32_t  token_ids[16]{};
    uint32_t depth[16]{};
    float    node_probs[16]{};
    uint32_t child_count[16]{};
    int32_t  children[16 * 16]{};
};

// Exact POD matching Metal `DynamoTreeVerifyOutput`.
struct TreeVerifyOutput {
    int32_t  emitted_tokens[16]{};
    uint32_t win_lanes[16]{};
    uint32_t num_emitted  = 0u;
    uint32_t num_accepted = 0u;
    uint32_t win_len      = 0u;
    uint32_t eos_hit      = 0u;
};

// Per-stream parameters for heterogeneous batched Mode B + Greedy verification (`B <= 16, R_total <= 64`).
struct BatchedModeBStreamParams {
    uint32_t row_offset   = 0u;
    uint32_t row_count    = 1u;
    uint32_t pos0         = 0u;
    uint32_t cand_row_off = UINT32_MAX; // UINT32_MAX => 1-pt flat_draft_probs
    float    temperature  = 0.0f;       // 0.0f => exact greedy verify in the same mixed batch
    float    min_p        = 0.0f;
    float    top_p        = 1.0f;
    int32_t  top_k        = 0;
    uint64_t philox_seed  = 0ULL;
    bool     ignore_eos   = false;
};

class GpuSampler {
public:
    GpuSampler() = default;
    ~GpuSampler() = default;

    Status init(MetalDevice& device, uint32_t max_verify_rows = 64, uint32_t max_prompt_logprobs_chunk = 256);

    // KernelRegistry Worker-4 methods:
    void encode_sample_or_verify(MetalCommandStream& s, const SamplerDispatch& p);
    void encode_sample_or_verify_masked(MetalCommandStream& s,
                                        const SamplerDispatch& p,
                                        uint32_t row_ignore_eos_mask);
    void encode_sample_or_verify_mode_b(MetalCommandStream& s,
                                        const SamplerDispatch& p,
                                        uint32_t row_ignore_eos_mask,
                                        const BufferView& cand_ids,
                                        const BufferView& cand_probs,
                                        uint32_t cand_stride,
                                        uint32_t row_offset = 0u);
    // Exact lossless multi-branch tree verification (T=0 greedy & T>0 zero-bias Mode B).
    void encode_verify_tree(MetalCommandStream& s,
                            const SamplerDispatch& p,
                            uint32_t row_ignore_eos_mask,
                            const TreeVerifyMeta& meta,
                            const BufferView& cand_ids,
                            const BufferView& cand_probs,
                            uint32_t cand_stride,
                            const BufferView& out_tree_view = BufferView{});
    void encode_prompt_logprobs(MetalCommandStream& s, const PromptLogprobsTopKDispatch& p);

    // Fast 2-launch batched greedy argmax across `batch_size <= max_verify_rows_` rows (no prep copy).
    void encode_batched_greedy(MetalCommandStream& s,
                               const BufferView& logits,
                               uint32_t batch_size,
                               float softcap,
                               uint64_t ignore_eos_mask,
                               BufferView* out_sampled_ids);

    // Fast 3-launch batched greedy speculative verify across B streams (`sum(row_count) <= max_verify_rows_`).
    void encode_batched_greedy_verify(MetalCommandStream& s,
                                      const BufferView& logits,
                                      uint32_t total_rows,
                                      uint32_t num_streams,
                                      const uint32_t* row_offsets,
                                      const uint32_t* row_counts,
                                      const uint32_t* pos0s,
                                      float softcap,
                                      uint64_t row_ignore_eos_mask,
                                      uint32_t stream_ignore_eos_mask,
                                      const BufferView& flat_draft_ids,
                                      const BufferView& out_feedback_slots);

    // Fast batched heterogeneous zero-bias Mode B + mixed Greedy speculative verify (`B <= 16, R_total <= 64`).
    void encode_batched_mode_b_verify(MetalCommandStream& s,
                                      const BufferView& logits,
                                      uint32_t total_rows,
                                      uint32_t num_streams,
                                      const BatchedModeBStreamParams* streams,
                                      float softcap,
                                      uint64_t row_ignore_eos_mask,
                                      const BufferView& flat_draft_ids,
                                      const BufferView& flat_draft_probs,
                                      const BufferView& cand_ids,
                                      const BufferView& cand_probs,
                                      uint32_t cand_stride,
                                      const BufferView& out_feedback_slots);

    bool has_verify_batch() const noexcept { return has_verify_batch_; }
    bool has_verify_mode_b_batch() const noexcept { return has_verify_mode_b_batch_; }
    bool has_verify_ext() const noexcept { return has_verify_ext_; }
    bool has_verify_tree() const noexcept { return has_verify_tree_; }
    BufferView verify_ext_tokens() const noexcept { return scratch_verify_ext_tokens_.view(); }
    BufferView tree_verify_output_view() const noexcept { return scratch_tree_verify_out_.view(); }
    TreeVerifyOutput read_tree_verify_output() const noexcept;

    uint32_t max_verify_rows() const noexcept { return max_verify_rows_; }
    bool is_initialized() const noexcept { return initialized_; }

private:
    static constexpr uint32_t kNumReduceChunks = 64;
    static constexpr uint32_t kTreeMetaSlots   = 64;

    void encode_prepare_and_pick(MetalCommandStream& s,
                                 const SamplerDispatch& p,
                                 uint32_t R,
                                 uint32_t row_ignore_eos_mask,
                                 bool need_softmax_stats);

    bool     initialized_              = false;
    uint32_t max_verify_rows_          = 64;
    uint32_t max_plp_chunk_            = 256;
    uint32_t tree_meta_cursor_         = 0;

    // Metal 4 pipelines from shaders/sampler.metal
    MetalPipeline pl_prep_logits_;
    MetalPipeline pl_apply_bias_;
    MetalPipeline pl_softmax_s1_;
    MetalPipeline pl_softmax_s2_;
    MetalPipeline pl_filter_logits_;
    MetalPipeline pl_pick_s1_;
    MetalPipeline pl_pick_s2_;
    MetalPipeline pl_verify_emit_;
    MetalPipeline pl_verify_emit_ext_;
    MetalPipeline pl_verify_mode_b_;
    MetalPipeline pl_verify_tree_mode_b_;
    MetalPipeline pl_verify_emit_batch_;
    MetalPipeline pl_softmax_batch_s1_;
    MetalPipeline pl_filter_batch_;
    MetalPipeline pl_pick_batch_s1_;
    MetalPipeline pl_verify_mode_b_batch_;
    MetalPipeline pl_plp_s1_;
    MetalPipeline pl_plp_s2_;
    bool          has_verify_batch_        = false;
    bool          has_verify_mode_b_batch_ = false;
    bool          has_verify_ext_          = false;
    bool          has_verify_mode_b_       = false;
    bool          has_verify_tree_         = false;

    // Pre-allocated static scratch buffers (zero runtime allocations!)
    MetalBuffer scratch_work_logits_;       // [max_verify_rows, 200058] F32
    MetalBuffer scratch_part_max_;          // [max_verify_rows, 64] F32
    MetalBuffer scratch_part_sum_;          // [max_verify_rows, 64] F32
    MetalBuffer scratch_row_max_;           // [max_verify_rows] F32
    MetalBuffer scratch_row_sum_;           // [max_verify_rows] F32
    MetalBuffer scratch_part_vals_;         // [max_verify_rows, 64] F32
    MetalBuffer scratch_part_ids_;          // [max_verify_rows, 64] I32
    MetalBuffer scratch_sampled_ids_;       // [max_verify_rows] I32
    MetalBuffer scratch_verify_ext_tokens_; // [max_verify_rows] I32
    MetalBuffer scratch_tree_verify_meta_;  // [1] TreeVerifyMeta
    MetalBuffer scratch_tree_verify_out_;   // [1] TreeVerifyOutput

    // Scratch for chunked PromptLogprobsTopKDispatch
    MetalBuffer scratch_plp_s1_ids_;    // [max_plp_chunk, 64 * 64] I32
    MetalBuffer scratch_plp_s1_vals_;   // [max_plp_chunk, 64 * 64] F32
    MetalBuffer scratch_plp_s1_max_;    // [max_plp_chunk, 64] F32
    MetalBuffer scratch_plp_s1_sum_;    // [max_plp_chunk, 64] F32
    MetalBuffer scratch_plp_s1_better_; // [max_plp_chunk, 64] U32
};

// CPU exact reference math helpers (used for unit verification & fallback cross-checking)
namespace sampler_ref {

float softcap_30(float x, float cap = kFinalLogitSoftcap) noexcept;
std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr,
                                      std::array<uint32_t, 2> key) noexcept;
float philox_gumbel(uint32_t token_id, uint32_t pos, uint32_t stream_tag, uint64_t seed) noexcept;
float philox_uniform(uint32_t pos, uint32_t lane_idx, uint64_t seed) noexcept;

// Standalone Metal 4 GPU test runner (implemented in sampler.mm, zero global MetalDevice::create symbols)
// Executes real GPU unit tests for shaders/sampler.metal and shaders/dspark_ops.metal from `metallib_path`.
Status run_gpu_kernel_selftests(const std::string& metallib_path);

} // namespace sampler_ref

} // namespace dynamo::inkling2

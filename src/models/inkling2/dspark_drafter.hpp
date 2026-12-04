#pragma once

// src/model/dspark_drafter.hpp — Complete GPU-Resident DSpark MTP7 Drafter & Adaptive cut(r)
// Implements Worker 4's `encode_dspark_ingest` and `encode_dspark_draft` contracts from kernels.hpp.

#include "dynamo/engine.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "inkling2_weights.hpp"
#include "kernels/inkling2_kernels.hpp"

#include <cstdint>

// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric/dispatch-order changes).
namespace dynamo::inkling2 {

struct DSparkBatchedDraftDispatch {
    uint32_t        B = 0;                 // 1..4 concurrent streams
    BufferView      draft_kv_k[4][3]{};
    BufferView      draft_kv_v[4][3]{};
    BufferView      f_rnn_ring[4]{};
    BufferView      anchor_embeds[4]{};
    int32_t         anchor_tokens[4]{};
    uint32_t        anchor_pos[4]{};
    uint32_t        max_k[4]{};
    BufferView      mask_embed{};
    QuantWeightView draft_unembed{};
    BufferView      markov_w1{};
    BufferView      rnn_proj_w{};
    BufferView      rnn_proj_b{};
    BufferView      fold_w{};
    BufferView      fold_b{};
    BufferView      out_draft_ids{};       // [B * max_k_stride] I32
    BufferView      out_draft_probs{};     // [B * max_k_stride] F32
    BufferView      out_draft_k{};         // [B] U32
    uint32_t        max_k_stride = 0;      // max(max_k[0..B-1]) <= 7
    float           cum_cut      = 0.50f;
    float           step_tau     = 0.0f;
    float           temperature  = 0.0f;
    uint64_t        rng_seed     = 0ULL;
};

class DSparkDrafter {
public:
    DSparkDrafter() = default;
    ~DSparkDrafter() = default;

    // Load DSpark Metal 4 compute pipelines and allocate static GPU scratch buffers once.
    Status init(MetalDevice& device, uint32_t max_model_len = 65536);

    // Bind loaded DSpark MTP7 weights (from DynamoWeights::dspark()) and pack Q8 fold_w.
    void bind_weights(const DSparkWeights* weights);

    // Optional zero-RAM-cost target FP8 unembed (HeadScreen screen_fp8 + screen_scale,
    // or FP8_PerRow unembed) for fast draft lm_head projection.
    void bind_target_fp8_unembed(const QuantWeightView& fp8_unembed) noexcept;

    // Set anchor token ID (`prev_0 = a`) for Markov RNN step 0 before encode_dspark_draft().
    void set_anchor_token_id(int32_t token_id) noexcept;

    // Configure persistent draft KV capacities (L0/L2 ring cap >= 1048, L1 unbounded linear cap).
    void set_kv_capacities(uint32_t local_ring_cap, uint32_t full_linear_cap) noexcept {
        local_kv_cap_ = local_ring_cap;
        full_kv_cap_  = full_linear_cap;
    }

    uint32_t local_kv_capacity() const noexcept { return local_kv_cap_; }
    uint32_t full_kv_capacity() const noexcept { return full_kv_cap_; }

    // KernelRegistry Worker-4 methods:
    void encode_dspark_ingest(MetalCommandStream& s, const DSparkIngestDispatch& p);
    void encode_dspark_draft(MetalCommandStream& s, const DSparkBlockAndMarkovDispatch& p);

    // Batched B=1..4 single-CB DSpark draft (`B * (max_k + 1) <= 16`).
    void encode_dspark_draft_batched(MetalCommandStream& s, const DSparkBatchedDraftDispatch& p);
    bool has_batched_dspark() const noexcept { return has_batched_dspark_; }

    bool is_initialized() const noexcept { return initialized_; }

private:
    void encode_quant_gemv(MetalCommandStream& s,
                           const BufferView& x,
                           const QuantWeightView& w,
                           const BufferView& residual,
                           const BufferView& out,
                           uint32_t M,
                           bool out_f32,
                           bool add_residual);
    void encode_dspark_unembed(MetalCommandStream& s,
                               const BufferView& h_proposals,
                               const QuantWeightView& draft_unembed,
                               uint32_t M_rows,
                               bool out_f32_logits);

    MetalDevice*         device_      = nullptr;
    bool                 initialized_ = false;
    const DSparkWeights* weights_     = nullptr;

    // Fallback KV capacities when BufferView::size is unavailable (normally derived directly from draft_kv_k[i].size):
    // L0 & L2 local ring cap (1024 context + 16 margin = 1040 >= 1024+8); L1 UNBOUNDED linear cap.
    uint32_t local_kv_cap_ = kSlidingWindow + 16u;
    uint32_t full_kv_cap_  = 65536 + kDsparkBlockSize;

    // Metal 4 pipelines from shaders/dspark_ops.metal
    MetalPipeline pl_fuse_taps_norm_;
    MetalPipeline pl_gemv_bf16_;
    MetalPipeline pl_gemv_fp8_;
    MetalPipeline pl_gemv_nvfp4_;
    MetalPipeline pl_gemv_nvfp4_fast_;
    MetalPipeline pl_gemv_nvfp4_nax_m16_bn32_;
    MetalPipeline pl_gemv_nvfp4_nax_m32_;
    MetalPipeline pl_gemv_p12_;
    MetalPipeline pl_ctx_kv_rope_;
    MetalPipeline pl_build_block_in_;
    MetalPipeline pl_rmsnorm_;
    MetalPipeline pl_qk_rope_block_;
    MetalPipeline pl_block_attn_;
    MetalPipeline pl_block_attn_kvsplit_;
    MetalPipeline pl_block_attn_kvred_;
    MetalPipeline pl_silu_mul_;
    MetalPipeline pl_markov_pre_ctx_;
    MetalPipeline pl_top64_stage1_;
    MetalPipeline pl_top64_stage2_;
    MetalPipeline pl_markov_rnn_;
    MetalPipeline pl_markov_rnn_par_;
    MetalPipeline pl_markov_fold_;
    MetalPipeline pl_markov_pick_;
    MetalPipeline pl_markov_full_q8_s1_;
    MetalPipeline pl_markov_full_q8_s2_;

    // Phase 6 Sub-1ms DSpark pipelines (optional graceful fallback if not in mock metallib)
    MetalPipeline pl_gemv_nvfp4_v2_m8_;
    MetalPipeline pl_gemv_nvfp4_v2_m16_;
    MetalPipeline pl_gemv_nvfp4_swiglu_v2_m8_;
    MetalPipeline pl_gemv_nvfp4_swiglu_v2_m16_;
    MetalPipeline pl_unembed_fp8_simt_;
    MetalPipeline pl_unembed_fp8_nax_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_h2_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_h2_bn16_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_h2_pipe_;
    MetalPipeline pl_gemv_nvfp4_nax_bn64_h2_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_swiglu_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_h2_swiglu_;
    MetalPipeline pl_gemv_nvfp4_simt_m4_;
    MetalPipeline pl_gemv_nvfp4_simt_m7_;
    MetalPipeline pl_gemv_nvfp4_simt_p2_m7_;
    MetalPipeline pl_gemv_nvfp4_simt_m8_;
    MetalPipeline pl_gemv_nvfp4_simt_m16_;
    MetalPipeline pl_gemv_nvfp4_simt_swiglu_m8_;
    MetalPipeline pl_gemv_nvfp4_nax_k4_h2_bk256_;
    MetalPipeline pl_top64_stage1_bf16_;
    MetalPipeline pl_top64_stage2_fast_;
    MetalPipeline pl_markov_rollout_fused_;
    MetalPipeline pl_markov_fold_pick_;
    MetalPipeline pl_markov_rnn_par_batch_;
    MetalPipeline pl_markov_full_q8_batch_s1_;
    MetalPipeline pl_markov_full_q8_batch_s2_;
    bool          has_p6_pipelines_       = false;
    bool          has_unembed_fp8_nax_    = false;
    bool          has_k4_h2_              = false;
    bool          has_bn16_h2_            = false;
    bool          has_k4_h2_pipe_         = false;
    bool          has_k4_h2_swiglu_       = false;
    bool          has_simt_nvfp4_         = false;
    bool          has_bk256_h2_           = false;
    bool          has_top64_s2_fast_      = false;
    bool          has_batched_dspark_     = false;
    bool          has_full_q8_batch_      = false;
    QuantWeightView target_fp8_unembed_{};
    MetalBuffer   scratch_anchor_pos_buf_;
    MetalBuffer   scratch_max_k_buf_;

    // Static pre-allocated scratch buffers (zero runtime allocations in serving hot path!)
    static constexpr uint32_t kIngestChunkRows  = 256;
    static constexpr uint32_t kTop64NumChunks   = 64;
    static constexpr uint32_t kAttnMaxSplits    = 16;
    static constexpr uint32_t kFullQ8NumChunks  = 512;
    static constexpr uint32_t kMaxBatchStreams  = 4;
    static constexpr uint32_t kMaxBatchBlockRows = 16;

    MetalBuffer scratch_ctx_taps_[3];  // [kIngestChunkRows, 2304] BF16
    MetalBuffer scratch_kv_tmp_;       // [kIngestChunkRows, 2048] BF16
    MetalBuffer scratch_x_block_;      // [8, 2304] BF16
    MetalBuffer scratch_norm_block_;   // [8, 2304] BF16
    MetalBuffer scratch_qkv_block_;    // [8, 5120] BF16
    MetalBuffer scratch_q_rot_;        // [8, 24, 128] BF16
    MetalBuffer scratch_attn_out_;     // [8, 3072] BF16
    MetalBuffer scratch_attn_split_ml_;// [16, 8, 24] float2
    MetalBuffer scratch_attn_split_acc_;// [16, 8, 24, 128] float
    MetalBuffer scratch_mlp_gu_;       // [8, 18432] BF16
    MetalBuffer scratch_mlp_mid_;      // [8, 9216] BF16
    MetalBuffer scratch_markov_ctx_;   // [7, 768] F32
    MetalBuffer scratch_base_logits_;  // [7, 200058] F32 (or BF16 in Q8 full-vocab path)
    MetalBuffer scratch_s1_ids_;       // [7, kTop64NumChunks * 64] I32
    MetalBuffer scratch_s1_vals_;      // [7, kTop64NumChunks * 64] F32
    MetalBuffer scratch_cand_ids_;     // [7, 64] I32
    MetalBuffer scratch_cand_base_;    // [7, 64] F32
    MetalBuffer scratch_rnn_state_[2]; // Ping-pong [256] BF16 for race-free dspark_markov_rnn_par
    MetalBuffer scratch_rnn_lat_;      // [256] BF16
    MetalBuffer scratch_folded_logits_;// [64] F32
    MetalBuffer scratch_running_cum_;  // [1] F32
    MetalBuffer scratch_anchor_id_;    // [1] I32
    MetalBuffer scratch_q8_part_stats_;// [512] float4
    MetalBuffer scratch_q8_part_vid_;  // [512] int32_t

    // Pre-quantized symmetric per-row Q8 fold_w [vocab, 256] int8 + float2(scale, fold_b)[vocab]
    bool        has_q8_fold_          = false;
    uint64_t    q8_fold_src_gpu_addr_ = 0;
    uint64_t    q8_fold_b_gpu_addr_   = 0;
    uint32_t    q8_fold_vocab_        = 0;
    MetalBuffer fold_w_q8_;
    MetalBuffer fold_meta_;
};

} // namespace dynamo::inkling2

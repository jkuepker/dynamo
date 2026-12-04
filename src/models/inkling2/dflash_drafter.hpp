#pragma once

// src/model/dflash_drafter.hpp — Native Metal 4.0 Block-Diffusion DFlash2 Speculative Drafter
//
// Directly loads HuggingFace `incoai/Inkling-2-Mini-DFlash2` (`config.json` + `model.safetensors`),
// executes the 5-layer grouped dynamic conv + non-causal sliding-window-2048 block pass in a
// single Metal 4 command buffer via cooperative NAX (`bfloat x int8_t` / `bfloat x bfloat`),
// and performs exact `CandidateSelector` (`after_correction` softcap-30) path selection.

#include "dynamo/format.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/inkling2_kernels.hpp"

// M1: moved verbatim into `namespace dynamo::inkling2` (pure move; no numeric/dispatch-order changes).
namespace dynamo::inkling2 {

struct DFlashConfig {
    uint32_t hidden_size        = 2304;
    uint32_t num_layers         = 5;
    uint32_t num_q_heads        = 32;
    uint32_t num_kv_heads       = 8;
    uint32_t head_dim           = 128;
    uint32_t intermediate_size  = 6912;
    uint32_t vocab_size_padded  = 201024;
    uint32_t vocab_size_real    = kVocabSizeReal; // 200058
    uint32_t block_size         = 8;              // 1 anchor + 7 draft masks (configurable via env)
    uint32_t conv_group_size    = 16;
    uint32_t conv_kernel_size   = 2;
    uint32_t sliding_window     = 2048;
    uint32_t mask_token_id      = 200056;
    uint32_t selector_rank      = 256;
    uint32_t selector_top_k     = 16;
    float    rms_norm_eps       = 1e-6f;
    float    rope_theta         = 10000.0f;
    float    softcap            = 30.0f;
    bool     after_correction   = true;
    std::array<uint32_t, 4> target_layer_ids = {5u, 23u, 41u, 48u};
};

struct DFlashIngestDispatch {
    BufferView tap_bufs[4]; // [N_new, 2304] BF16 from visits {5, 23, 41, 48}
    uint32_t   slot_idx   = 0;
    uint32_t   pos0       = 0;
    uint32_t   num_commit = 1;
};

struct DFlashBatchedIngestDispatch {
    BufferView tap_bufs[4];       // Shared [R_tot, 2304] BF16 tap buffers from batched verify
    uint32_t   num_streams = 0;   // <= 16
    uint32_t   slot_idxs[16]{};   // kv_slots_ index per stream
    uint32_t   pos0[16]{};        // starting KV position per stream
    uint32_t   num_commit[16]{};  // committed rows per stream (sum <= 64)
    uint32_t   tap_row_off[16]{}; // starting row offset inside tap_bufs[0..3] per stream
};

struct DFlashDraftDispatch {
    BufferView      anchor_embed;     // [1, 2304] BF16
    BufferView      mask_embed;       // [2304] BF16
    QuantWeightView draft_unembed;    // Target NVFP4 draft sidecar, FP8 Screen/PerRow, or exact unembed
    BufferView      out_draft_ids;    // [max_k] I32
    BufferView      out_draft_probs;  // [max_k] F32
    BufferView      out_draft_k;      // [1] U32
    uint32_t        slot_idx    = 0;
    uint32_t        anchor_pos  = 0;
    int32_t         anchor_tok  = 0;
    uint32_t        max_k       = 7;  // block_size - 1 (up to 15)
    float           temperature = 0.0f;
    uint64_t        rng_seed    = 0ULL;
    bool            ignore_eos  = false;
};

struct DFlashBatchedDraftDispatch {
    BufferView      anchor_embeds;    // [B, 2304] BF16 contiguous
    BufferView      mask_embed;       // [2304] BF16
    QuantWeightView draft_unembed;
    BufferView      out_draft_ids;    // [B, max_k] I32
    BufferView      out_draft_probs;  // [B, max_k] F32
    BufferView      out_draft_k;      // [B] U32
    uint32_t        B           = 0;  // 1..16
    uint32_t        max_k       = 0;  // B * (max_k + 1) <= 64
    uint32_t        slot_idxs[16]{};
    uint32_t        anchor_pos[16]{};
    int32_t         anchor_tok[16]{};
    float           temperature     = 0.0f;
    uint64_t        rng_seed        = 0ULL;
    uint32_t        ignore_eos_mask = 0u;
    // v0.5.0 per-stream sampling parameters for heterogeneous batched Mode B (B=2..16).
    bool            use_per_stream_sampling = false;
    float           stream_temp[16]{};
    uint64_t        stream_seed[16]{};
};

struct DFlashTreeConfig {
    uint32_t max_tree_rows    = 8u;
    bool     tree_enabled     = true;
    float    tau_branch_top1  = 0.75f;
    float    tau_alt          = 0.18f;
    float    tau_alt3         = 0.22f;
    float    tau_branch_path  = 0.14f;
    float    tau_branch_path3 = 0.14f;
    float    tau_ext_step     = 0.45f;
    float    tau_ext_path     = 0.08f;
    uint32_t max_branch_s     = 3u;
    uint32_t max_branch_depth = 2u;
};

// Exact POD matching Metal `DFlashTreeOutput`.
struct DFlashTreeOutput {
    int32_t  token_ids[16]{};
    int32_t  parent[16]{};
    uint32_t depth[16]{};
    uint32_t ancestor_mask[16]{};
    float    node_probs[16]{};
    uint32_t R       = 1u;
    uint32_t is_tree = 0u;
    uint32_t child_count[16]{};
    int32_t  children[16 * 16]{};
};

struct DFlashTreePlan {
    int32_t  token_ids[16]{};
    int8_t   parent[16]{-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
    uint32_t depth[16]{};
    uint32_t pos_lane[16]{};
    uint32_t ancestor_mask[16]{};
    float    node_probs[16]{};
    uint32_t child_count[16]{};
    int32_t  children[16 * 16]{};
    uint32_t R       = 1u;
    uint32_t trunk_k = 0u;
    bool     is_tree = false;
};

class DFlash2Drafter {
public:
    static constexpr uint32_t kMaxLayers     = 8;
    static constexpr uint32_t kMaxBlockRows  = 96; // anchor + draft tokens across solo K<=15 or B<=16 K<=5 (M_tot<=96)
    static constexpr uint32_t kMaxLargeIngestRows = 4864; // v0.15.0 batched large-prompt ingest cap (c=16 waves!)
    static constexpr uint32_t kKvRingCap     = 2176; // >= sliding_window(2048) + kMaxBlockRows(96), 64-aligned
    static constexpr uint32_t kTop16Chunks   = 64;
    static constexpr uint32_t kMaxSplits     = 16;

    DFlash2Drafter() = default;
    ~DFlash2Drafter() = default;

    Status load_and_init(const std::string& model_dir,
                         MetalDevice& device,
                         uint32_t max_seqs);

    bool is_ready() const noexcept { return ready_; }
    void set_target_weight_tier(WeightTier tier) noexcept { target_weight_tier_ = tier; }
    const DFlashConfig& config() const noexcept { return cfg_; }
    bool use_int8_weights() const noexcept { return mlp_prec_ != DFlashWeightPrec::BF16; }
    bool use_int4_weights() const noexcept {
        return ((mlp_prec_ == DFlashWeightPrec::INT4_G64 || mlp_prec_ == DFlashWeightPrec::INT4_G32) && has_int4_g64_nax_) ||
               (mlp_prec_ == DFlashWeightPrec::INT4_PERROW && has_int4_nax_);
    }
    bool use_int4_g64_weights() const noexcept {
        return (mlp_prec_ == DFlashWeightPrec::INT4_G64 || mlp_prec_ == DFlashWeightPrec::INT4_G32) && has_int4_g64_nax_;
    }
    bool has_int4_head() const noexcept { return int4_head_w_.view().valid() && int4_head_sc_.view().valid(); }
    bool use_embed_norm() const noexcept { return use_embed_norm_; }
    uint32_t shortlist_vocab() const noexcept { return shortlist_vocab_; }
    bool loaded_nvfp4_qat() const noexcept { return loaded_nvfp4_qat_; }
    const char* prec_name() const noexcept {
        switch (mlp_prec_) {
            case DFlashWeightPrec::NVFP4_G16:  return "nvfp4_g16";
            case DFlashWeightPrec::INT4_G32:   return "int4_g32";
            case DFlashWeightPrec::INT4_G64:   return "int4_g64";
            case DFlashWeightPrec::INT4_PERROW:return "int4_perrow";
            case DFlashWeightPrec::INT8:       return "int8";
            case DFlashWeightPrec::BF16:       return "bf16";
        }
        return "unknown";
    }

    // Set target unembed options (FP8 Screen/PerRow & NVFP4 draft sidecar) once loaded.
    void bind_target_heads(const QuantWeightView& fp8_unembed,
                           const QuantWeightView& nvfp4_unembed,
                           const QuantWeightView& exact_unembed) noexcept;

    // Set pre-embedded mask token [2304] BF16 (either raw embed[mask] or embed_norm(embed[mask])).
    void set_mask_embed(const BufferView& mask_embed) noexcept { mask_embed_ = mask_embed; }
    const BufferView& mask_embed() const noexcept { return mask_embed_; }

    // Ensure per-sequence KV rings exist for `slot_idx`, or reset `valid_pos_lo` for new seq / prefix-hit.
    Status ensure_slot_kv(uint32_t slot_idx);
    void   reset_slot(uint32_t slot_idx, uint32_t valid_pos_lo = 0u) noexcept;
    bool   supports_head_kind(QuantKind qk) const noexcept;

    // Lookup raw BF16 embeddings (`token_ids[num_tokens] -> out_embeds[num_tokens, H]`).
    void encode_lookup_embed(MetalCommandStream& s,
                             const BufferView& tok_ids,
                             uint32_t num_tokens,
                             const BufferView& embed_table,
                             const BufferView& out_embeds);

    // Encode DFlash2 tap ingest (`tap_bufs -> fc -> hidden_norm -> 5x k_proj/v_proj -> RoPE -> ring KV`).
    void encode_ingest(MetalCommandStream& s, const DFlashIngestDispatch& p);

    // Encode batched multi-stream DFlash2 tap ingest (`sum(num_commit) <= 64`, or `<= 4864` in v0.15.0!).
    void encode_ingest_batch(MetalCommandStream& s, const DFlashBatchedIngestDispatch& p);
    bool has_batch_ingest() const noexcept { return has_batch_ingest_; }
    bool has_large_batch_ingest() const noexcept { return has_v015_large_batch_ingest_; }
    BufferView slot_kv_slab_view(uint32_t slot_idx) const noexcept {
        return (slot_idx < kv_slots_.size() && kv_slots_[slot_idx].allocated)
            ? kv_slots_[slot_idx].kv_slab.view()
            : BufferView{};
    }

    // Encode full DFlash2 block-diffusion draft pass + unembed + CandidateSelector in ONE CB!
    void encode_draft(MetalCommandStream& s, const DFlashDraftDispatch& p);

    // Encode B=1..16 concurrent DFlash2 block-diffusion passes sharing one weight pass (`B*(K+1) <= 64`)!
    void encode_draft_batched(MetalCommandStream& s, const DFlashBatchedDraftDispatch& p);

    // Encode solo DFlash2 block-diffusion pass + adaptive multi-branch tree selection in ONE CB!
    void encode_draft_tree(MetalCommandStream& s,
                           const DFlashDraftDispatch& p,
                           const DFlashTreeConfig& tree_cfg);

    // Compact DFlash2 tap buffers [0..3] from winning lanes `win_lanes[0..win_len-1]` -> `0..win_len-1`.
    void encode_compact_taps(MetalCommandStream& s,
                             const BufferView tap_bufs[4],
                             const uint32_t win_lanes[16],
                             uint32_t win_len);

    // Effective unembed view chosen per DYNAMO_DFLASH_HEAD (`nvfp4` | `fp8` | `exact`).
    QuantWeightView select_head_weight() const noexcept;

    bool       has_cand_probs() const noexcept { return has_cand_probs_; }
    bool       has_cand_probs_batch() const noexcept { return has_cand_probs_batch_; }
    bool       has_tree_build() const noexcept { return has_tree_build_; }
    bool       has_compact_taps() const noexcept { return has_compact_taps_; }
    BufferView cand_ids_view()  const noexcept { return scratch_cand_ids_.view(); }
    BufferView cand_probs_view()const noexcept { return scratch_cand_probs_.view(); }
    const float* last_draft_cums() const noexcept {
        return static_cast<const float*>(scratch_draft_cum_.host_ptr);
    }
    BufferView tree_out_view()  const noexcept { return scratch_tree_out_.view(); }
    BufferView tree_cand_ids_view()   const noexcept { return scratch_tree_cand_ids_.view(); }
    BufferView tree_cand_probs_view() const noexcept { return scratch_tree_cand_probs_.view(); }
    uint32_t   cand_stride()    const noexcept { return cfg_.selector_top_k; }
    DFlashTreePlan read_tree_plan(uint32_t pos0, uint32_t trunk_k) const noexcept;

private:
    enum class DFlashWeightPrec : uint8_t { INT4_G64 = 0, INT4_PERROW = 1, INT8 = 2, BF16 = 3, INT4_G32 = 4, NVFP4_G16 = 5 };

    struct ConvWeights {
        MetalBuffer kp_w;      // [2*K*G, H] INT4_G64([G,4,H]), INT8 or BF16
        MetalBuffer kp_sc;     // [H/64, 4*G] (INT4_G64) or [2*K*G] F32
        MetalBuffer base_bf16; // [2, K, H] BF16
    };
    struct LayerWeights {
        MetalBuffer ln1;        // [H] BF16
        MetalBuffer ln2;        // [H] BF16
        MetalBuffer q_norm;     // [hd] BF16
        MetalBuffer k_norm;     // [hd] BF16
        MetalBuffer qkv_w;      // [(n_q + 2*n_kv)*hd, H] NVFP4_G16, INT4, INT8 or BF16
        MetalBuffer qkv_sc;     // scales F32 (or U8 FP8 E4M3 [N, K/16] for NVFP4_G16)
        MetalBuffer o_w;        // [H, n_q*hd] NVFP4_G16, INT4, INT8 or BF16
        MetalBuffer o_sc;       // scales F32 (or U8 FP8 E4M3 [N, K/16] for NVFP4_G16)
        MetalBuffer gu_w;       // [2*I, H] NVFP4_G16, INT4, INT8 or BF16 (gate | up)
        MetalBuffer gu_sc;      // scales F32 (or U8 FP8 E4M3 [2*I, H/16] for NVFP4_G16)
        MetalBuffer down_w;     // [H, I] NVFP4_G16, INT4, INT8 or BF16
        MetalBuffer down_sc;    // scales F32 (or U8 FP8 E4M3 [H, I/16] for NVFP4_G16)
        float       qkv_sc2[3] = {1.0f, 1.0f, 1.0f}; // ModelOpt NVFP4 scale_2 for q, k, v
        float       o_sc2      = 1.0f;
        float       gu_sc2[2]  = {1.0f, 1.0f};       // ModelOpt NVFP4 scale_2 for gate, up
        float       down_sc2   = 1.0f;
        ConvWeights aconv;
        ConvWeights mconv;
    };
    struct SlotKV {
        bool        allocated    = false;
        uint32_t    valid_pos_lo = 0u;
        MetalBuffer kv_slab; // [num_layers, 2, kKvRingCap, kv_dim] BF16
        std::vector<BufferView> k; // [num_layers] views into kv_slab
        std::vector<BufferView> v; // [num_layers] views into kv_slab
    };

    void encode_linear(MetalCommandStream& s,
                       const BufferView& x,
                       const MetalBuffer& w,
                       const MetalBuffer& sc,
                       const BufferView& residual,
                       const BufferView& out,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       DFlashWeightPrec prec,
                       bool out_f32 = false,
                       bool add_residual = false,
                       uint32_t w_row_offset = 0,
                       uint32_t w_row_total = 0,
                       const float* sc2 = nullptr,
                       uint32_t seg0_n = 0,
                       uint32_t seg1_n = 0);

    void encode_draft_batched_impl(MetalCommandStream& s,
                                   const DFlashBatchedDraftDispatch& p,
                                   const DFlashTreeConfig* tree_cfg);

    void encode_ingest_batch_large(MetalCommandStream& s,
                                   const DFlashBatchedIngestDispatch& p);

    void encode_unembed_head(MetalCommandStream& s,
                             const BufferView& h_rows,
                             const QuantWeightView& w_head,
                             uint32_t M_rows);

    MetalDevice*     device_       = nullptr;
    DFlashConfig     cfg_{};
    bool             ready_        = false;
    DFlashWeightPrec fc_prec_      = DFlashWeightPrec::INT8;
    DFlashWeightPrec kp_prec_      = DFlashWeightPrec::INT8;
    DFlashWeightPrec qkvo_prec_    = DFlashWeightPrec::INT8;
    DFlashWeightPrec mlp_prec_     = DFlashWeightPrec::INT8;
    bool             use_embed_norm_ = true;
    uint32_t         max_seqs_     = 16;
    float            step_tau_      = 0.65f;
    float            cum_cut_       = 0.32f;
    float            b4_step_tau_   = 0.50f; // v0.8.0 cross-validated winner for B=2..4 (F_{s-1}-measurable)
    float            b4_cum_cut_    = 0.35f;
    float            b16_step_tau_  = 0.50f; // v0.8.0 cross-validated winner for B=5..16 (F_{s-1}-measurable)
    float            b16_cum_cut_   = 0.35f;
    uint32_t         min_draft_k_   = 1u;
    bool             batch_policy_legacy_ = false;
    bool             min_k_env_set_ = false;
    bool             tau_env_set_   = false;
    bool             cut_env_set_   = false;
    bool             b16_tau_env_set_ = false;
    bool             b16_cut_env_set_ = false;
    WeightTier       target_weight_tier_ = WeightTier::Native;

    // Weights
    MetalBuffer fc_w_;            // [H, 4*H] INT8 or BF16
    MetalBuffer fc_sc_;           // [H] F32
    MetalBuffer hidden_norm_w_;   // [H] BF16
    MetalBuffer final_norm_w_;    // [H] BF16
    MetalBuffer sel_proj_w_;      // [rank, H] BF16
    MetalBuffer sel_pred_cb_;     // [vocab_padded, rank] BF16
    MetalBuffer sel_succ_cb_;     // [vocab_padded, rank] BF16
    std::vector<LayerWeights> layers_;

    MetalBuffer int4_head_w_;     // [int4_head_rows_, H/2] INT4 (G64 / G128_H / per-row)
    MetalBuffer int4_head_sc_;    // scales for int4_head_w_
    uint32_t    int4_head_mode_ = 0u; // 0=off, 1=g64_f32, 2=g128_h, 3=perrow_f32
    uint32_t    int4_head_rows_ = 0u; // active row count (shortlist_vocab_ or vocab_size_real)

    // Optional vocab shortlist (`df2-vocab-32k.u32`) + gathered FP8 unembed rows
    uint32_t              shortlist_vocab_  = 0u;
    bool                  has_shortlist_fp8_= false;
    bool                  loaded_nvfp4_qat_ = false;
    std::vector<uint32_t> shortlist_host_;
    MetalBuffer           shortlist_ids_;     // [shortlist_vocab_] U32 LUT -> global token ID
    MetalBuffer           shortlist_fp8_w_;   // [shortlist_vocab_, H] FP8 E4M3
    MetalBuffer           shortlist_fp8_sc_;  // [shortlist_vocab_] F32 (when per-row scaled)
    QuantWeightView       shortlist_fp8_head_{};

    QuantWeightView target_fp8_head_{};
    QuantWeightView target_nvfp4_head_{};
    QuantWeightView target_exact_head_{};
    BufferView      mask_embed_{};

    std::vector<SlotKV> kv_slots_;

    // Metal 4 pipelines
    MetalPipeline pl_lookup_embed_;
    MetalPipeline pl_concat_taps_;
    MetalPipeline pl_build_block_in_;
    MetalPipeline pl_build_and_norm_;
    MetalPipeline pl_rmsnorm_;
    MetalPipeline pl_dyn_conv_;
    MetalPipeline pl_dyn_conv_res_norm_;
    MetalPipeline pl_kp_dyn_conv_g64_;
    MetalPipeline pl_kp_dyn_conv_int8_;
    MetalPipeline pl_concat_fc_g64_;
    MetalPipeline pl_lin_int4_g64_;
    MetalPipeline pl_lin_int4_bn64_;
    MetalPipeline pl_lin_int4_;
    MetalPipeline pl_lin_int8_;
    MetalPipeline pl_lin_int8_m64_;
    MetalPipeline pl_lin_bf16_;
    MetalPipeline pl_lin_nvfp4_;
    MetalPipeline pl_lin_nvfp4_m32_;
    MetalPipeline pl_lin_nvfp4_m48_;
    MetalPipeline pl_lin_nvfp4_m64_;
    MetalPipeline pl_swiglu_int4_g64_;
    MetalPipeline pl_swiglu_int4_slim_;
    MetalPipeline pl_swiglu_int4_;
    MetalPipeline pl_swiglu_int8_;
    MetalPipeline pl_swiglu_bf16_;
    MetalPipeline pl_swiglu_nvfp4_;
    MetalPipeline pl_swiglu_nvfp4_m32_;
    MetalPipeline pl_swiglu_nvfp4_m48_;
    MetalPipeline pl_swiglu_nvfp4_m64_;
    MetalPipeline pl_pcn_ss_nvfp4_;
    MetalPipeline pl_pcn_ss_nvfp4_m32_;
    MetalPipeline pl_pcn_ss_nvfp4_m48_;
    MetalPipeline pl_pcn_ss_nvfp4_m64_;
    MetalPipeline pl_concat_taps_gather_;
    MetalPipeline pl_write_kv_all5_batch_;
    bool          has_nvfp4_body_   = false;
    bool          has_nvfp4_multi_m_= false;
    bool          has_batch_ingest_ = false;
    bool          has_int4_nax_     = false;
    bool          has_int4_g64_nax_ = false;
    bool          has_kp_int8_      = false;
    bool          has_batch_kernels_= false;
    bool          has_attn_nax_     = false;
    bool          has_pass2_fused_  = false;
    bool          has_attn_q16_     = false;
    bool          has_p9_body_      = false;
    MetalPipeline pl_qk_rope_ring_;
    MetalPipeline pl_write_kv_all5_;
    MetalPipeline pl_qk_rope_batch_;
    MetalPipeline pl_qkv_rope_int8_;
    MetalPipeline pl_qkv_rope_int4_;
    MetalPipeline pl_proj_conv_norm_int8_;
    MetalPipeline pl_proj_conv_norm_int4_;
    MetalPipeline pl_pcn_ss_int4_;
    MetalPipeline pl_pcn_ss_int8_;
    MetalPipeline pl_ln_kp_int4_g4_;
    MetalPipeline pl_ln_kp_int8_g4_;
    MetalPipeline pl_final_norm_pack_;
    MetalPipeline pl_attn_s1_;
    MetalPipeline pl_attn_comb_;
    MetalPipeline pl_attn_single_batch_;
    MetalPipeline pl_attn_s1_batch_;
    MetalPipeline pl_attn_single_nax_;
    MetalPipeline pl_attn_s1_nax_;
    MetalPipeline pl_attn_fused_nax_;
    MetalPipeline pl_attn_single_nax_q16_;
    MetalPipeline pl_attn_fused_nax_q16_;
    MetalPipeline pl_attn_single_nax_q16_v2_;
    MetalPipeline pl_attn_fused_nax_q16_v2_;
    MetalPipeline pl_lin_nvfp4_msplit64_;
    MetalPipeline pl_swiglu_nvfp4_msplit64_;
    MetalPipeline pl_pcn_ss_nvfp4_msplit64_;
    MetalPipeline pl_ln_kp_int8_direct16_;
    MetalPipeline pl_final_norm_pack_dual_;
    MetalPipeline pl_top16_fused_remap_;
    MetalPipeline pl_concat_fc_int8_;
    MetalPipeline pl_ingest_kv_all5_nvfp4_;
    MetalPipeline pl_build_ln1_kp0_int8_h16_;
    MetalPipeline pl_ln_kp_int8_direct16_half_;
    MetalPipeline pl_lin_nvfp4_h16_;
    MetalPipeline pl_lin_nvfp4_h64_;
    MetalPipeline pl_attn_single_nax_q16_v2_half_;
    MetalPipeline pl_attn_fused_nax_q16_v2_half_;
    MetalPipeline pl_swiglu_nvfp4_h16_;
    MetalPipeline pl_swiglu_nvfp4_h64_;
    MetalPipeline pl_pcn_ss_nvfp4_h16_;
    MetalPipeline pl_pcn_ss_nvfp4_h64_bn16_;
    MetalPipeline pl_rmsnorm_to_half_;
    MetalPipeline pl_ingest_kv_proj_nvfp4_all5_h16_;
    MetalPipeline pl_top16_remap_cand_fused_;
    bool          has_attn_q16_v2_    = false;
    bool          has_nvfp4_msplit64_ = false;
    bool          has_v080_fp16_body_ = false;
    MetalPipeline pl_ln_kp_int8_db16_half_;
    MetalPipeline pl_ln_kp_int8_msplit32_half_;
    MetalPipeline pl_ln_kp_int8_msplit64_half_;
    MetalPipeline pl_qkv_rope_nvfp4_h16_;
    MetalPipeline pl_qkv_rope_nvfp4_h32_;
    MetalPipeline pl_attn_single_nax_q32_v2_half_;
    MetalPipeline pl_attn_fused_nax_q32_v2_half_;
    MetalPipeline pl_attn_single_nax_q16_v2_3tg_half_;
    MetalPipeline pl_attn_fused_nax_q16_v2_3tg_half_;
    MetalPipeline pl_lin_nvfp4_h16_bk256_;
    MetalPipeline pl_lin_nvfp4_h32_;
    MetalPipeline pl_swiglu_nvfp4_h16_bk256_;
    MetalPipeline pl_swiglu_nvfp4_h32_;
    MetalPipeline pl_pcn_ss_nvfp4_h32_bn16_;
    MetalPipeline pl_swiglu_nvfp4_db_h16_;
    MetalPipeline pl_swiglu_nvfp4_db_h32_;
    MetalPipeline pl_swiglu_nvfp4_db_h64_;
    MetalPipeline pl_pcn_ss_nvfp4_db_h16_bn16_;
    MetalPipeline pl_pcn_ss_nvfp4_db_h32_bn32_;
    MetalPipeline pl_pcn_ss_nvfp4_db_h64_bn32_;
    MetalPipeline pl_build_ln1_kp0_int8_8sg_bk512_h16_;
    MetalPipeline pl_ln_kp_int8_8sg_bk512_half_;
    MetalPipeline pl_pcn_ss_nvfp4_db256_h16_;
    MetalPipeline pl_pcn_ss_nvfp4_db256_h64_bn16_;
    MetalPipeline pl_lin_nvfp4_db128_h16_;
    MetalPipeline pl_lin_nvfp4_db128_h64_;
    MetalPipeline pl_swiglu_nvfp4_db128_h16_;
    MetalPipeline pl_swiglu_nvfp4_db128_h64_;
    MetalPipeline pl_v011_pcn_ss_nvfp4_simt_m8_;
    MetalPipeline pl_v011_qk_rope_batch_;
    bool          has_v011_df_opt_    = false;
    // v0.12.0 DFlash2 kernels (Section 17)
    MetalPipeline pl_v012_ln_kp_int8_6sg_bk384_half_;
    MetalPipeline pl_v012_top16_s2_remap_cand_batch_;
    MetalPipeline pl_v012_concat_fc_int8_m64_;
    bool          has_v012_df_opt_    = false;
    // v0.13.0 DFlash2 fused & tuned kernels (Section 18 — verified ABBA wins, strict 0-diff!)
    MetalPipeline pl_v013_attn_single_q16_v2_3tg_half_;
    MetalPipeline pl_v013_attn_fused_q16_v2_3tg_half_;
    MetalPipeline pl_v013_topk16_s1_fast_bf16_;
    MetalPipeline pl_v013_top16_s2_remap_cand_batch_;
    MetalPipeline pl_v013_build_ln1_kp0_int8_nax_u16_half_;
    MetalPipeline pl_unembed_fp8_nax_direct_m16_sg4_;
    bool          has_v013_df_fuse_   = false;
    // v0.14.0 DFlash2 nvfp4_g16 QAT kernels (ABBA-proven, strict 0-diff!)
    MetalPipeline pl_v014_pcn_ss_nvfp4_simt_m8_lg8_;
    MetalPipeline pl_v014_swiglu_nvfp4_h16_3tg_;
    MetalPipeline pl_v014_linear_nvfp4_h16_u4_;
    MetalPipeline pl_v014_swiglu_nvfp4_h64_u4_;
    MetalPipeline pl_v014_linear_nvfp4_h64_u4_;
    MetalPipeline pl_v014_pcn_ss_nvfp4_h64_bn16_u4_;
    MetalPipeline pl_v014_unembed_fp8_nax_direct_m64_static_;
    MetalPipeline pl_v014_unembed_fp8_simt_m8_p1_;
    bool          has_v014_df_opt_    = false;
    // v0.15.0 DFlash2 large-prompt batched ingest kernels (total_rows <= 4864, 12d L2-hot, strict 0-bit-diff!)
    MetalPipeline pl_v015_concat_fc_int8_t32x64w2_batch_;
    MetalPipeline pl_v015_linear_nax_int8_t32x64w2_swz_;
    MetalPipeline pl_v015_write_kv_1layer_batch_large_;
    bool          has_v015_large_batch_ingest_ = false;
    // v0.16.0 DFlash2 fused 3-dispatch large-prompt batched ingest (0-bit-diff across all 5 layers K & V!)
    MetalPipeline pl_v016_concat_fc_int8_t32x128w4_esg_;
    MetalPipeline pl_v016_rmsnorm_rope_bf16_;
    MetalPipeline pl_v016_kv_fused_all5_t32x128w4_esg_rc_;
    bool          has_v016_large_batch_ingest_ = false;
    // v0.16.0 Sub-1.0ms DFlash2 draft kernels (uint4-x SIMT m8 PCN & Unembed + adaptive attn tail, strict 0-diff!)
    MetalPipeline pl_v016_pcn_ss_nvfp4_simt_m8_lg8_u4_;
    MetalPipeline pl_v016_unembed_fp8_simt_m8_1r_u4_;
    bool          has_v016_df_opt_ = false;
    // v0.17.0 Dynamic B=4..16 DFlash2 batch spec (M_tot <= 96, K <= 5, F_{s-1} cum_conf export & 1x-weight 6-SG M=96!)
    MetalPipeline pl_v017_pcn_ss_nvfp4_m64_bn32_;
    MetalPipeline pl_v017_linear_nvfp4_m96_6sg_;
    MetalPipeline pl_v017_swiglu_nvfp4_m96_6sg_;
    MetalPipeline pl_v017_unembed_fp8_nax_direct_m96_6sg_;
    MetalPipeline pl_v017_top16_s2_remap_cand_batch_;
    bool          has_v017_batch_spec_ = false;
    // v0.17.0 Sub-1.0ms DFlash2 M<=8 Kernels (`DYNAMO_NO_V017_DFLASH_OPT=1`)
    MetalPipeline pl_v017_attn_simt_gqa4_m8_half_;
    MetalPipeline pl_v017_pcn_ss_nvfp4_simt_m8_lg8_u4_;
    MetalPipeline pl_v017_unembed_fp8_simt_m8_1r_u4_;
    bool          has_v017_df_opt_ = false;
    MetalPipeline pl_v015_ln_kp_int8_8sg_bk768_;
    MetalPipeline pl_v015_pcn_ss_nvfp4_h64_m32_bn32_;
    MetalPipeline pl_v015_swiglu_nvfp4_m32_k2_;
    MetalPipeline pl_v015_attn_single_q16_v2_3tg_half_;
    MetalPipeline pl_v015_attn_fused_q16_v2_3tg_half_;
    bool          has_v015_df_opt_ = false;
    MetalPipeline pl_concat_fc_int8_ss_;
    MetalPipeline pl_ingest_kv_norm_rope_all5_nvfp4_h16_;
    MetalPipeline pl_ingest_kv_norm_proj_all5_nvfp4_h16_;
    bool          has_v090_fp16_body_ = false;
    bool          has_v090_ingest_    = false;
    MetalPipeline pl_attn_comb_batch_;
    MetalPipeline pl_quant_fp8_int4_g64_;
    MetalPipeline pl_quant_fp8_int4_g128_h_;
    MetalPipeline pl_quant_fp8_int4_pr_;
    MetalPipeline pl_head_int4_g128_h_;
    MetalPipeline pl_head_int4_pr_bn64_;
    MetalPipeline pl_quant_fp8_uint2_g128_h_;
    MetalPipeline pl_head_uint2_g128_h_;
    MetalPipeline pl_top64_fp8_refine_fused_;
    MetalPipeline pl_proj_conv_res_ss_int4_bn32_;
    MetalPipeline pl_swiglu_int4_bn16_dual_;
    MetalPipeline pl_proj_conv_res_ss_int4_bk256_;
    MetalPipeline pl_ln_kp_int8_bk256_;
    MetalPipeline pl_head_uint2_bn16_bk256_;
    MetalPipeline pl_head_uint2_bn32_bk256_;
    MetalPipeline pl_head_uint2_bn64_4sg_;
    MetalPipeline pl_head_uint2_bn32_k64_2x2_;
    MetalPipeline pl_head_uint2_simt_m8_;
    MetalPipeline pl_head_uint2_bn64_k128_;
    MetalPipeline pl_head_uint2_bn64_k128_2x2_;
    MetalPipeline pl_build_ln1_kp0_int8_;
    MetalPipeline pl_qkv_rope_splitk2_;
    MetalPipeline pl_quant_fp8_int4_g256_h_;
    MetalPipeline pl_head_int4_g256_h_;
    MetalPipeline pl_head_int4_g128_2x64_;
    MetalPipeline pl_swiglu_int4_bn32_dual_;
    MetalPipeline pl_lin_int4_bn16_bk256_;
    MetalPipeline pl_top16_s1_;
    MetalPipeline pl_top16_s2_;
    MetalPipeline pl_top16_fused_;
    MetalPipeline pl_cand_select_;
    MetalPipeline pl_cand_select_probs_;
    MetalPipeline pl_cand_select_probs_batch_;
    MetalPipeline pl_tree_build_;
    MetalPipeline pl_compact_taps_;
    MetalPipeline pl_remap_shortlist_;
    bool          has_cand_probs_       = false;
    bool          has_cand_probs_batch_ = false;
    bool          has_tree_build_       = false;
    bool          has_compact_taps_     = false;

    MetalBuffer   ingest_kv_w_;        // [5 * 2 * kv_dim, H] packed K/V projections across 5 layers
    MetalBuffer   ingest_kv_sc_;       // scales for ingest_kv_w_
    MetalBuffer   ingest_kv_nvfp4_w_;  // [5 * 2 * kv_dim, H/2] packed NVFP4 K/V for 1-dispatch ingest
    MetalBuffer   ingest_kv_nvfp4_sc_; // [5 * 2 * kv_dim, H/16] E4M3 scales for ingest_kv_nvfp4_w_
    float         ingest_kv_nvfp4_sc2_[10]{};
    bool          has_packed_ingest_kv_ = false;
    bool          ingest_kv_is_int8_    = false;
    bool          has_int8_m64_         = false;
    MetalBuffer   scratch_ss_ws_;      // [16 * 72] F32 partial sum-sq for fused O/Down norm
    MetalBuffer   scratch_fused_ctr_;  // [256] U32 atomic counters for fused attn/proj/top16

    // Target head unembed pipelines reused for DFlash2 (FP8 NAX & NVFP4 SIMT/NAX)
    MetalPipeline pl_unembed_fp8_nax_;
    MetalPipeline pl_unembed_fp8_nax_m32_;
    MetalPipeline pl_unembed_fp8_nax_m48_;
    MetalPipeline pl_unembed_fp8_nax_m64_;
    MetalPipeline pl_unembed_fp8_nax_direct_m16_;
    MetalPipeline pl_unembed_fp8_nax_direct_m32_;
    MetalPipeline pl_unembed_fp8_nax_direct_m64_;
    bool          has_fp8_nax_direct_ = false;
    MetalPipeline pl_unembed_fp8_simt_;
    MetalPipeline pl_unembed_nvfp4_nax_;
    MetalPipeline pl_unembed_nvfp4_simt_m4_;
    MetalPipeline pl_unembed_nvfp4_simt_m7_;
    MetalPipeline pl_unembed_nvfp4_simt_p2_m7_;
    MetalPipeline pl_unembed_nvfp4_simt_m8_;
    MetalPipeline pl_unembed_nvfp4_simt_m16_;
    MetalPipeline pl_gemv_p12_;
    bool          has_fp8_nax_   = false;
    bool          has_nvfp4_nax_ = false;
    bool          has_nvfp4_simt_ = false;
    bool          has_p12_        = false;

    // Pre-allocated scratch buffers (zero runtime allocation during decode!)
    static constexpr uint32_t kIngestChunkRows = 256;
    MetalBuffer scratch_taps_cat_;     // [kIngestChunkRows, 4*H] BF16
    MetalBuffer scratch_h_ctx_;        // [kIngestChunkRows, H] BF16
    MetalBuffer scratch_kv_ingest_;    // [num_layers * kIngestChunkRows, 2*kv_dim] BF16

    MetalBuffer scratch_x_[2];         // [kMaxBlockRows, H] BF16
    MetalBuffer scratch_n_;            // [kMaxBlockRows, H] BF16
    MetalBuffer scratch_dyn_;          // [kMaxBlockRows, 576] BF16
    MetalBuffer scratch_c_;            // [kMaxBlockRows, H] BF16
    MetalBuffer scratch_qkv_;          // [kMaxBlockRows, 6144] BF16
    MetalBuffer scratch_q_rot_;        // [kMaxBlockRows, 4096] BF16
    MetalBuffer scratch_attn_ml_;      // [kMaxSplits * 32 * kMaxBlockRows] F32x2
    MetalBuffer scratch_attn_acc_;     // [kMaxSplits * 32 * kMaxBlockRows * 128] F32
    MetalBuffer scratch_attn_out_;     // [kMaxBlockRows, 4096] BF16
    MetalBuffer scratch_o_out_;        // [kMaxBlockRows, H] BF16
    MetalBuffer scratch_mlp_mid_;      // [kMaxBlockRows, 6912] BF16
    MetalBuffer scratch_h_final_;      // [kMaxBlockRows, H] BF16
    MetalBuffer scratch_h_final_half_; // [kMaxBlockRows, H] FP16 (range-guarded 2^k scaled for direct FP8 NAX!)
    MetalBuffer scratch_h_final_scales_; // [kMaxBlockRows] F32 row scales for scratch_h_final_half_
    bool        h_final_half_ready_ = false;
    MetalBuffer scratch_sel_proj_;     // [kMaxBlockRows, 256] F32
    MetalBuffer scratch_base_logits_;  // [kMaxBlockRows, kVocabSizeReal] F32 (handles exact/FP8/NVFP4)
    MetalBuffer scratch_s1_ids_;       // [kMaxBlockRows, kTop16Chunks * 16] I32
    MetalBuffer scratch_s1_vals_;      // [kMaxBlockRows, kTop16Chunks * 16] F32
    MetalBuffer scratch_cand_ids_;       // [kMaxBlockRows, 16] I32
    MetalBuffer scratch_cand_base_;      // [kMaxBlockRows, 16] F32
    MetalBuffer scratch_cand_probs_;     // [kMaxBlockRows, 16] F32
    MetalBuffer scratch_tree_out_;       // [1] DFlashTreeOutput
    MetalBuffer scratch_tree_cand_ids_;  // [16, 16] I32
    MetalBuffer scratch_tree_cand_probs_;// [16, 16] F32
    MetalBuffer scratch_anchor_id_;      // [1] I32
    MetalBuffer scratch_draft_cum_;      // [16, 16] F32 (F_{s-1}-measurable running cum_conf per stream/step)
};

} // namespace dynamo::inkling2

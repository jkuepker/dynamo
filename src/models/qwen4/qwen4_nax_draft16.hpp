// src/models/qwen4/qwen4_nax_draft16.hpp — Phase D (spec §4.2-§4.5): hardware-aligned BM=16 dense
// WHT-INT4 speculative drafter (`Qwen4NaxDraft16`).

#pragma once

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/bundle_mmap.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_litetree.hpp"
#include "qwen4_tree_verify.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace dynamo::qwen4 {

struct NaxDraft16Config {
    uint32_t layers            = kNd16NumLayers;
    uint32_t hidden            = kNd16Hidden;
    uint32_t heads             = kNd16NumQHeads;
    uint32_t kv_heads          = kNd16NumKVHeads;
    uint32_t head_dim          = kNd16HeadDim;
    uint32_t inter             = kNd16Intermediate;
    uint32_t block_size        = kNd16BlockSize;
    uint32_t shortlist_size    = kNd16DefaultShortlist;
    uint32_t sliding_window    = kNd16SlidingWindow;
    float    rope_theta        = kNd16RopeTheta;
    float    rms_eps           = kNd16RmsEps;
    uint32_t num_taps          = kNd16TapCount;
    std::array<uint32_t, kDfMaxTaps> tap_layers = {19, 23, 27, 31, 35};
    bool     pre_mixer         = true;
    uint32_t target_hidden     = kNd16Hidden;
    uint32_t pre_mixer_streams = kNd16PreMixerStreams;
    int32_t  mask_token_id     = 0;
    std::string target_config_sha256;

    // NAX-Draft-16 v2 / DFlash2-NAX extensions (all default to exact v1 behaviour when absent from /drafter/).
    bool     direct_kv_ingest = false; // ingest = fc -> hidden_norm -> per-layer k/v proj + k_norm/RoPE only
    bool     use_group_rms    = true;  // grouped RMSNorm of taps before fc (JSON default: !direct_kv_ingest)
    bool     has_dyn_conv     = false; // dynamic 2-tap grouped causal conv around attention / MLP (block pass)
    uint32_t conv_group_size  = 16u;   // channels per dynamic-conv group (G = hidden / conv_group_size)
    uint32_t conv_kp_dim      = 512u;  // kernel_projection rows (== 4 * G)
    uint32_t output_row_offset = 0u;   // 0 = v1 rows [0..R-1]; 1 = DFlash2 masked diffusion rows [1..R-1] -> idx [0..R-2]

    // Phase T / SoloSpec extensions (all optional; absent == exact v1 / v2 behaviour).
    uint32_t carry_topk = 0u;          // /drafter/carry_topk: Prediction Carry candidates per row (0..8, 0 = off)
    float    carry_beta = 0.0f;        // /drafter/carry_beta: blend weight in [0, 1] (0 = off)
    bool     has_litetree = false;     // top-level /litetree object present (+ litetree.* tensors in the bundle)
    LiteTreeConfig     litetree{};     // /litetree/{d_embed,max_depth,K,r,m_h,mlp_hid,rms_eps,ln_eps}
    LiteTreePlanPolicy litetree_policy{}; // /litetree/{min_R,max_R,fixed_R,max_branch_points,fixed_ms,ver_ms[0..16]}

    uint32_t conv_groups() const noexcept { return conv_group_size ? hidden / conv_group_size : 0u; }

    uint32_t fusion_chunks() const noexcept {
        return num_taps + (pre_mixer ? pre_mixer_streams : 0u);
    }
    uint32_t fusion_in() const noexcept { return fusion_chunks() * target_hidden; }
    uint32_t ring_cap() const noexcept { return sliding_window + 64u; }
    uint32_t q_dim() const noexcept { return heads * head_dim; }
    uint32_t kv_dim() const noexcept { return kv_heads * head_dim; }
};

struct NaxDraft16Options {
    std::string path;
    uint32_t    slots = 1u;
    std::string expected_target_config_sha256; // Required unless allow_unpaired_for_test is true
    bool        allow_unpaired_for_test = false;
    uint32_t    residency_shard = kRuntimeShardFirst + kRuntimeShardCount - 1u;
    bool        wire_weights    = true;
};

// Pure-header/JSON pairing validation (mirrors DFlash2 pairing gate).
Status check_nd16_pairing(const NaxDraft16Options& opts, std::string* paired_sha = nullptr);

class Qwen4NaxDraft16 final {
public:
    ~Qwen4NaxDraft16();
    Qwen4NaxDraft16(const Qwen4NaxDraft16&) = delete;
    Qwen4NaxDraft16& operator=(const Qwen4NaxDraft16&) = delete;

    // Loads a `.dynamo` v2 drafter bundle (kQw4FlagDrafterBundle) and resolves qw4_nd16_* Metal pipelines.
    static Status load(MetalDevice& dev, const NaxDraft16Options& opts, std::unique_ptr<Qwen4NaxDraft16>* out);

    // Allocates an un-packed synthetic benchmark instance in RAM at explicit geometry (used by --bench / unit tests).
    static Status create_synthetic_for_bench(MetalDevice& dev, const NaxDraft16Config& cfg, bool wire_weights,
                                             std::unique_ptr<Qwen4NaxDraft16>* out, uint32_t slots = 1u);

    static constexpr uint32_t kNd16MaxBatchSlots = 4u;

    const NaxDraft16Config& config() const noexcept { return cfg_; }
    const Hash256&          model_fp() const noexcept { return model_fp_; }
    const std::string&      paired_target_config_sha256() const noexcept { return paired_sha_; }
    uint32_t                slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    uint64_t                weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t                ring_bytes_per_slot() const noexcept;
    uint64_t                scratch_bytes() const noexcept { return scratch_bytes_; }
    void                    for_each_buffer(void (*fn)(const MetalBuffer&, void*), void* ctx) const;

    uint32_t slot_kv_len(uint32_t slot) const noexcept;
    uint32_t slot_valid_pos_lo(uint32_t slot) const noexcept;
    void     reset_slot(uint32_t slot, uint32_t pos = 0u) noexcept;

    // Host accessors to scratch & LUT views (caller-visible on shared UM buffers).
    BufferView      x0_scratch() const noexcept { return x0_.view(); }
    BufferView      hfinal_view() const noexcept { return hfinal_.view(); }
    BufferView      logits_view() const noexcept { return logits_.view(); }
    BufferView      top_ids_view() const noexcept { return top_ids_.view(); }
    BufferView      top_probs_view() const noexcept { return top_probs_.view(); }
    const uint32_t* shortlist_lut_host() const noexcept {
        return static_cast<const uint32_t*>(shortlist_lut_.host_ptr);
    }
    const float*    logits_host() const noexcept { return static_cast<const float*>(logits_.host_ptr); }
    const int32_t*  top_ids_host() const noexcept { return static_cast<const int32_t*>(top_ids_.host_ptr); }
    const float*    top_probs_host() const noexcept { return static_cast<const float*>(top_probs_.host_ptr); }
    const int32_t*  batch_slot_top_ids_host(uint32_t b, uint32_t rows = 0u) const noexcept {
        const uint32_t r = rows ? rows : cfg_.block_size;
        return top_ids_host() + (size_t(b) * r + cfg_.output_row_offset) * 2u;
    }
    const float*    batch_slot_top_probs_host(uint32_t b, uint32_t rows = 0u) const noexcept {
        const uint32_t r = rows ? rows : cfg_.block_size;
        return top_probs_host() + (size_t(b) * r + cfg_.output_row_offset) * 2u;
    }

    // Phase T / SoloSpec: drafter hidden rows, top-16 shortlist outputs and Prediction Carry staging.
    // hfinal_host(): BF16 [rows, H] residual stream after the last layer (pre final norm) of the last encode_block;
    // output row i (top_* row i) corresponds to hfinal row i + output_row_offset (`hfinal_out_host()`).
    const uint16_t* hfinal_host() const noexcept { return static_cast<const uint16_t*>(hfinal_.host_ptr); }
    const uint16_t* hfinal_out_host() const noexcept {
        return hfinal_host() + size_t(cfg_.output_row_offset) * cfg_.hidden;
    }
    BufferView      top_k_ids_view() const noexcept { return top_k_ids_.view(); }
    BufferView      top_k_lp_view() const noexcept { return top_k_lp_.view(); }
    BufferView      none_lp_view() const noexcept { return none_lp_.view(); }
    BufferView      carry_ids_view() const noexcept { return carry_ids_.view(); }
    BufferView      carry_weights_view() const noexcept { return carry_w_.view(); }
    const int32_t*  top_k_ids_host() const noexcept { return static_cast<const int32_t*>(top_k_ids_.host_ptr); } // I32 [B, 16]
    const float*    top_k_lp_host() const noexcept { return static_cast<const float*>(top_k_lp_.host_ptr); }    // F32 [B, 16]
    const float*    none_lp_host() const noexcept { return static_cast<const float*>(none_lp_.host_ptr); }      // F32 [B]
    int32_t*        carry_ids_host() noexcept { return static_cast<int32_t*>(carry_ids_.host_ptr); }            // I32 [B, 8]
    float*          carry_weights_host() noexcept { return static_cast<float*>(carry_w_.host_ptr); }            // F32 [B, 8]

    // When enabled, encode_block dispatches qw4_nd16_shortlist_topk (top_ids / top_probs stay bit-identical to top2)
    // instead of qw4_nd16_shortlist_top2. Default: on iff the bundle carries /litetree or carry_topk > 0
    // (DYNAMO_NO_P6T_LITETREE=1 and DYNAMO_NO_P6T_PRED_CARRY=1 drop the respective reason). The top-16 / carry
    // buffers exist only for such SoloSpec bundles: on legacy v1 / v2 bundles the top_k / carry host accessors return
    // nullptr, set_shortlist_topk(true) is a no-op and encode_embed_carry returns Unsupported.
    void set_shortlist_topk(bool on) noexcept { topk_enabled_ = on && top_k_ids_.valid(); }
    bool shortlist_topk_enabled() const noexcept { return topk_enabled_; }

    // Bundle LiteTree scorer (nullptr when the bundle has no /litetree or DYNAMO_NO_P6T_LITETREE=1).
    Qwen4LiteTreeScorer*       litetree() noexcept { return litetree_enabled_ ? litetree_.get() : nullptr; }
    const Qwen4LiteTreeScorer* litetree() const noexcept { return litetree_enabled_ ? litetree_.get() : nullptr; }
    // Prediction Carry effective setting (false when carry_topk == 0, carry_beta == 0 or DYNAMO_NO_P6T_PRED_CARRY=1).
    bool carry_enabled() const noexcept { return carry_enabled_; }

    // Copies `n` rows of the current top-16 outputs (rows src_row0 .. src_row0 + n - 1) into carry rows
    // 1 .. n (row 0 = anchor, untouched): the first `k_carry` (<= 8) candidates, weights = exp(lp) renormalised over
    // those k_carry entries (invalid / -inf entries get id -1, weight 0). Returns the carry_rows to pass to
    // encode_embed_carry (n), or 0 on invalid arguments.
    uint32_t stage_carry_from_topk(uint32_t src_row0, uint32_t n, uint32_t k_carry) noexcept;

    // Encodes qw4_nd16_embed_carry into `x0_out` (default x0_scratch()): row 0 = embed[anchor], rows 1..carry_rows
    // blend carry rows (carry_ids_host / carry_weights_host) with embed[mask_token_id], remaining rows =
    // embed[mask_token_id] (bit-identical to the legacy embed_rows path when carry_rows == 0 or beta == 0).
    // `embed` BF16 [vocab, hidden]; rows in 1..block_size; carry_rows <= rows - 1; k_carry <= 8; beta in [0, 1].
    // DYNAMO_NO_P6T_PRED_CARRY=1 forces carry_rows = 0.
    Status encode_embed_carry(MetalCommandStream& s, const BufferView& embed, uint32_t vocab, int32_t anchor_tok,
                              uint32_t rows, uint32_t carry_rows, uint32_t k_carry, float beta,
                              const BufferView* x0_out = nullptr) const;

    // P6V Wave 3: encode_embed_carry over a FITQ `int8row` embed table (qw4_nd16_embed_carry_fitq). Every embedding
    // row is read as the FitqKernels::gather row rA((u8[t, :] - 128) * f16(scales_f16[t])), so the output is
    // bit-identical to encode_embed_carry on the gather-materialised BF16 table (and, for carry_rows == 0 / beta == 0
    // / k_carry == 0, to embed_rows([anchor, MASK x (rows - 1)]) on FITQ). `u8_table` u8 [vocab, hidden],
    // `scales_f16` fp16 [vocab]; same argument contract / DYNAMO_NO_P6T_PRED_CARRY handling as encode_embed_carry.
    Status encode_embed_carry_fitq(MetalCommandStream& s, const BufferView& u8_table, const BufferView& scales_f16,
                                   uint32_t vocab, int32_t anchor_tok, uint32_t rows, uint32_t carry_rows,
                                   uint32_t k_carry, float beta, const BufferView* x0_out = nullptr) const;

    // Encodes context tap ingest into `slot` starting at `pos0` (`rows <= kNd16MaxIngestRows`).
    // `taps` is BF16 [rows, fusion_in] (row stride `tap_row_stride_elems`, 0 = dense `fusion_in`).
    Status encode_ingest(MetalCommandStream& s, uint32_t slot, const BufferView& taps, uint32_t tap_row_stride_elems,
                         uint32_t rows, uint32_t pos0);

    // Encodes block/tree forward (`1 <= rows <= kNd16BlockSize`) starting from `x0` BF16 [rows, hidden].
    // When `anc_mask == nullptr`, uses lower-triangular causal mask (`anc_mask[r] = (1u << (r + 1)) - 1`).
    // When `depths == nullptr`, uses `depth[r] = r`.
    // When `fused_shortlist_top2` is true (greedy T=0 with !topk_enabled_), fuses shortlist_head + block top-2/sum_exp
    // without materializing full FP32 `logits_` (rollback: DYNAMO_NO_P6W_ND16_OPT=1).
    // When `use_a8` is true (and !DYNAMO_NO_P6W_ND16_A8), runs int8 x int4 -> int32 NAX + split-K S=4 across all block
    // GEMMs (preserves 0-bit target parity; default false so CPU-oracle unit tests stay exact-BF16).
    Status encode_block(MetalCommandStream& s, uint32_t slot, const BufferView& x0, uint32_t pos0, uint32_t rows,
                        const uint32_t* anc_mask = nullptr, const uint8_t* depths = nullptr,
                        bool fused_shortlist_top2 = false, bool use_a8 = false);

    // Round 3 (D1a): multi-slot batched block forward (`1 <= n_slots <= kNd16MaxBatchSlots`, each `rows` in
    // `output_row_offset + 1 .. cfg_.block_size`, `M_total = n_slots * rows <= 64`). Sweeps all WHT-INT4 weights
    // ONCE across `n_slots` NAX `BM=16` M-tiles (zero extra TG SRAM); per-slot QK-norm/RoPE/KV-append & attention
    // run over disjoint slices of the batched projection buffers. Results for slot `b` live at
    // `batch_slot_top_ids_host(b, rows)` / `batch_slot_top_probs_host(b, rows)` (`rows - output_row_offset` rows).
    Status encode_block_batch(MetalCommandStream& s, const uint32_t* slot_ids, const uint32_t* pos0s, uint32_t n_slots,
                              const BufferView& x0_batch, uint32_t rows, bool fused_shortlist_top2 = true,
                              bool use_a8 = false);

    // Runs `encode_block` on `x0` (`cfg_.block_size` rows), synchronizes GPU, reads top-2 candidates per row,
    // and emits a validated DFS-preorder `TreePlan` (`R <= 16`, `<= min(max_branches, 3)` branch points).
    Status propose_tree(MetalCommandStream& s, uint32_t slot, const BufferView& x0, int32_t anchor_tok,
                        uint32_t pos0, uint32_t max_branches, float branch_prob_thresh, TreePlan* out_plan,
                        bool manage_frame = true);

    // Pure CPU DFS-preorder TreePlan builder shared by `propose_tree` and the fused p6 step. `tids` / `tprobs` are the
    // drafter's per-row top-2 candidates, exactly as left in `top_ids` / `top_probs` by `encode_block` (I32 / F32
    // [rows, 2]; only rows 0 .. max_k - 2 are read: row r holds the candidates for plan depth r + 1).
    // `max_k` = number of plan nodes requested (1..block_size); at most `min(max_branches, 3)` branch points.
    // The plan has R == max_k nodes except when a late branch row falls on the trimmed trunk end (then R < max_k).
    Status build_plan_from_top2(int32_t anchor_tok, uint32_t max_k, uint32_t max_branches, float branch_prob_thresh,
                                const int32_t* tids, const float* tprobs, TreePlan* out_plan) const;

    // Encodes strided BF16 tap copy (e.g. X_39 pre-mixer streams into sc.taps).
    Status encode_tap_copy(MetalCommandStream& s, const BufferView& src, uint32_t src_stride, const BufferView& dst,
                           uint32_t dst_stride, uint32_t rows, uint32_t cols) const;

    // Direct GEMM kernel dispatch helper (exposed cleanly for G0 kernel unit tests & microbenchmarks).
    Status encode_gemm_nax_i4(MetalCommandStream& s, const BufferView& w, const BufferView& scales,
                              const BufferView& x, const BufferView& sign_bits, const BufferView& y, uint32_t M,
                              uint32_t N, uint32_t K, uint32_t x_stride, uint32_t y_stride, uint32_t mode,
                              uint32_t amode, uint32_t sign_mode, uint64_t seed) const;

private:
    Qwen4NaxDraft16() = default;

    struct Nd16Linear {
        BufferView w;
        BufferView s;
        BufferView sign_bits;
        uint32_t   N          = 0;
        uint32_t   K          = 0;
        uint32_t   sign_mode  = 0;
        uint64_t   sign_seed  = 0;
        bool       scale_bf16 = false;
        bool       identity_a = false;
    };

    struct Layer {
        BufferView in_norm;   // BF16 [H]
        Nd16Linear q_proj;
        Nd16Linear k_proj;
        Nd16Linear v_proj;
        Nd16Linear o_proj;
        BufferView q_norm;    // BF16 [hd]
        BufferView k_norm;    // BF16 [hd]
        BufferView post_norm; // BF16 [H]
        Nd16Linear gate_proj;
        Nd16Linear up_proj;
        Nd16Linear down_proj;
        bool       qkv_shared_rot = false;
        bool       kv_shared_rot  = false; // k_proj / v_proj share one input rotation (direct KV ingest)
        bool       gu_shared_rot  = false;
        // has_dyn_conv only: BF16 [2, 2, H] base kernels + WHT-INT4 kernel_projection [conv_kp_dim, H].
        BufferView a_base;
        Nd16Linear a_kp;
        BufferView m_base;
        Nd16Linear m_kp;
    };

    struct Slot {
        MetalBuffer ring_k;   // BF16 [layers * ring_cap * kv_dim]
        MetalBuffer ring_v;   // BF16 [layers * ring_cap * kv_dim]
        uint32_t    kv_len       = 0;
        uint32_t    valid_pos_lo = 0;
    };

    enum PipeIdx : size_t {
        PipeGroupRms = 0,
        PipeRmsNorm,
        PipeQkRopeKv,
        PipeAttn,
        PipeSwiglu,
        PipeAddRes,
        PipeShortlistTop2,
        PipeGemmNaxI4,
        PipeWht128Rows,
        PipeGemmNaxI4Sg32,
        PipeGemmNaxI4Sg128,
        PipeCopyStrided,
        PipeDynConv,
        PipeShortlistTopK,
        PipeEmbedCarry,
        PipeEmbedCarryFitq,
        PipeRmsNormWht128,
        PipeDynConvWht128,
        PipeSwigluWht128,
        PipeShortlistNaxTop2,
        PipeShortlistTop2Reduce,
        PipeWht128Q8Rows,
        PipeRmsNormWht128Q8,
        PipeDynConvWht128Q8,
        PipeSwigluWht128Q8,
        PipeSkReduce,
        PipeGemmNaxA8I4Sg32,
        PipeGemmNaxA8I4Sg128,
        PipeGemmNaxA8I4Sk,
        PipeShortlistNaxA8Top2,
        PipeCount,
    };

    Status init_pipelines_and_scratch(MetalDevice& dev, uint32_t slots, uint32_t residency_shard, bool wire_weights);
    Status encode_wht128_rows(MetalCommandStream& s, const BufferView& x, const BufferView& sign_bits,
                              const BufferView& out, uint32_t rows, uint32_t cols, uint32_t x_stride,
                              uint32_t out_stride, uint32_t sign_mode, uint64_t seed) const;
    Status encode_wht128_q8_rows(MetalCommandStream& s, const BufferView& x, const BufferView& sign_bits,
                                 const BufferView& q_out, const BufferView& sx_out, uint32_t rows, uint32_t cols,
                                 uint32_t x_stride, uint32_t out_stride, uint32_t sign_mode, uint64_t seed) const;
    Status encode_gemm_prerot(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x_rot,
                              const BufferView& y, uint32_t M, uint32_t x_stride, uint32_t y_stride,
                              uint32_t extra_mode = 0u) const;
    Status encode_gemm_a8_prerot(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x_q,
                                 const BufferView& x_sx, const BufferView& y, uint32_t M, uint32_t x_stride,
                                 uint32_t y_stride, uint32_t extra_mode = 0u, bool allow_sk = false) const;
    Status encode_linear(MetalCommandStream& s, const Nd16Linear& lin, const BufferView& x, const BufferView& y,
                         uint32_t M, uint32_t x_stride, uint32_t y_stride, uint32_t extra_mode = 0u) const;
    Status encode_rmsnorm(MetalCommandStream& s, const BufferView& x, const BufferView& w, const BufferView& y,
                          uint32_t rows, uint32_t dim, uint32_t x_stride, uint32_t y_stride) const;
    Status encode_dyn_conv(MetalCommandStream& s, const BufferView& x, const BufferView& dyn, const BufferView& base,
                           uint32_t branch, const BufferView* res, const BufferView& out, uint32_t rows,
                           uint32_t block_rows = 0u) const;
    Status encode_layer_pass(MetalCommandStream& s, uint32_t l, Slot& sl, const BufferView& x_inout, uint32_t pos0,
                             uint32_t rows, bool in_block, const uint32_t* anc_mask, const uint8_t* depths,
                             bool use_a8 = false) const;
    Status encode_layer_pass_multi(MetalCommandStream& s, uint32_t l, const uint32_t* slot_ids, const uint32_t* pos0s,
                                   uint32_t n_slots, const BufferView& x_inout, uint32_t rows_per_slot, bool in_block,
                                   const uint32_t* anc_mask, const uint8_t* depths, bool use_a8 = false) const;

    NaxDraft16Config cfg_;
    // DYNAMO_NO_P6G_ND16_ALIGN=1 (read at construction): legacy slot-reuse rule (only a forward pos0 jump drops ring K/V).
    bool             legacy_align_ = [] {
        const char* e = std::getenv("DYNAMO_NO_P6G_ND16_ALIGN");
        return e != nullptr && e[0] == '1';
    }();
    // DYNAMO_NO_P6W_ND16_OPT=1: rollback fused rmsnorm/dyn_conv/swiglu WHT-128 and fused shortlist_nax_top2.
    bool             no_p6w_nd16_opt_ = [] {
        const char* e = std::getenv("DYNAMO_NO_P6W_ND16_OPT");
        return e != nullptr && e[0] == '1';
    }();
    // DYNAMO_NO_P6W_ND16_A8=1: rollback int8 x int4 -> int32 NAX block GEMMs.
    bool             no_p6w_nd16_a8_ = [] {
        const char* e = std::getenv("DYNAMO_NO_P6W_ND16_A8");
        return e != nullptr && e[0] == '1';
    }();
    // DYNAMO_NO_P6W_ND16_SK=1: rollback split-K S=4 on small-N A8 block GEMMs.
    bool             no_p6w_nd16_sk_ = [] {
        const char* e = std::getenv("DYNAMO_NO_P6W_ND16_SK");
        return e != nullptr && e[0] == '1';
    }();
    Hash256          model_fp_{};
    std::string      paired_sha_;

    std::unique_ptr<BundleMmap> bundle_;
    std::vector<MetalBuffer>    synthetic_bufs_; // populated only by create_synthetic_for_bench
    uint64_t                    weight_bytes_  = 0;
    uint64_t                    scratch_bytes_ = 0;

    Nd16Linear         fc_;
    BufferView         hidden_norm_;
    std::vector<Layer> layers_;
    BufferView         final_norm_;
    Nd16Linear         shortlist_head_;
    BufferView         shortlist_lut_; // U32 [V_s]

    std::array<MetalPipeline, PipeCount> pipes_{};
    std::vector<Slot>                    slots_;
    uint32_t                             max_blk_rows_ = 0u;

    // Shared runtime buffers
    MetalBuffer              inv_freq_;  // F32 [hd/2]
    MetalBuffer              x0_;        // BF16 [block_size, H]
    MetalBuffer              fused_;     // BF16 [max(max_ingest, block_size), fusion_in]
    MetalBuffer              rot_buf_;   // BF16 [max_rows, max(fusion_in, H, I)] (also aliases A8 int8 q_out)
    MetalBuffer              rot_sx_;    // F32  [max_rows, max(fusion_in, H, I) / 128] (A8 per-128-block scales)
    MetalBuffer              sk_part_;   // F32  [4, block_size, max(H, conv_kp_dim)] (A8 split-K partials)
    MetalBuffer              hfinal_;    // BF16 [max(max_ingest, block_size), H]
    MetalBuffer              norm_buf_;  // BF16 [max_rows, H]
    MetalBuffer              q_buf_;     // BF16 [max_rows, nq * hd]
    MetalBuffer              k_buf_;     // BF16 [max_rows, nkv * hd]
    MetalBuffer              v_buf_;     // BF16 [max_rows, nkv * hd]
    MetalBuffer              attn_out_;  // BF16 [max_rows, nq * hd]
    MetalBuffer              gate_buf_;  // BF16 [max_rows, inter]
    MetalBuffer              up_buf_;    // BF16 [max_rows, inter]
    MetalBuffer              block_k_;   // BF16 [layers * block_size * kv_dim]
    MetalBuffer              block_v_;   // BF16 [layers * block_size * kv_dim]
    MetalBuffer              logits_;    // F32  [block_size, shortlist_size]
    MetalBuffer              top_ids_;   // I32  [block_size, 2]
    MetalBuffer              top_probs_; // F32  [block_size, 2]
    // has_dyn_conv only (allocated after every v1 buffer; absent otherwise).
    MetalBuffer              dyn_buf_;   // BF16 [max_rows, conv_kp_dim]
    MetalBuffer              conv_buf_;  // BF16 [max_rows, H]
    MetalBuffer              tmp_out_;   // BF16 [max_rows, H]
    // Phase T / SoloSpec (only for /litetree or carry_topk > 0 bundles, allocated after every v1 / v2 buffer).
    MetalBuffer              top_k_ids_; // I32  [block_size, 16]
    MetalBuffer              top_k_lp_;  // F32  [block_size, 16]
    MetalBuffer              none_lp_;   // F32  [block_size]
    MetalBuffer              carry_ids_; // I32  [block_size, 8]
    MetalBuffer              carry_w_;   // F32  [block_size, 8]
    std::vector<MetalBuffer> all_runtime_bufs_;

    std::unique_ptr<Qwen4LiteTreeScorer> litetree_;
    bool topk_enabled_     = false;
    bool litetree_enabled_ = false;
    bool carry_enabled_    = false;
    bool carry_env_off_    = false; // DYNAMO_NO_P6T_PRED_CARRY=1
    void apply_p6t_flags() noexcept;
};

} // namespace dynamo::qwen4

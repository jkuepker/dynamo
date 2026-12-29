#pragma once

// src/models/nemochonk/kernels/nc_kernels.hpp — NemoChonk Metal 4 / NAX kernel pipeline cache & dispatchers.
// Pure C++20 header (implementation in nc_kernels.mm). Monomorphic `final` class, zero hot-path allocations.

#include "../nc_constants.hpp"
#include "../nc_weights.hpp"

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include "../../../../shaders/nemochonk/nc_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>

namespace dynamo::nemochonk {

// Resolve `nemochonk.metallib` (EngineConfig overrides -> $DYNAMO_METALLIB_DIR -> build dir) and load it.
Status load_nemochonk_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path = nullptr);

enum class NcKernel : uint32_t {
    EmbedGather = 0,
    WideInit,
    WideReadRmsNorm,
    WideWrite,
    RmsNormBf16,
    LayerNormBf16,
    PackQkvBf16,
    GdpConv1dSiluSplit,
    GdpHouseholderStep,
    GdpGatedRmsNorm,
    Bf16GemvR1,
    Bf16GemvR4,
    Bf16GemvSparseR1,
    Bf16GemvSparseR4,
    LmHeadSeedDots,
    ArgmaxF32,
    ClampedRelu2Bf16,
    MoeRouterTopk,
    Mxfp4MoeStage1,
    Mxfp4MoeStage2,
    Mxfp4MoeStage2Sparse,
    Mxfp4MoeReduce,
    DsaKvWrite,
    DsaIdxScores,
    DsaIdxSelect,
    DsaSparseMqa,
    MtpConcatBf16,
    AddBf16,
    Add3Bf16,
    GatherRowsBf16,
    Bf16GemmNax64x64,
    Bf16GemmNax16x64,
    Mxfp4MoeBucket,
    Mxfp4MoeNaxStage1,
    Mxfp4MoeNaxStage2,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(NcKernel::Count)> kNcKernelNames = {
    "nc_embed_gather",
    "nc_wide_init",
    "nc_wide_read_rmsnorm",
    "nc_wide_write",
    "nc_rmsnorm_bf16",
    "nc_layernorm_bf16",
    "nc_pack_qkv_bf16",
    "nc_gdp_conv1d_silu_split",
    "nc_gdp_householder_step",
    "nc_gdp_gated_rmsnorm",
    "nc_bf16_gemv_r1",
    "nc_bf16_gemv_r4",
    "nc_bf16_gemv_sparse_r1",
    "nc_bf16_gemv_sparse_r4",
    "nc_lm_head_seed_dots",
    "nc_argmax_f32",
    "nc_clamped_relu2_bf16",
    "nc_moe_router_topk",
    "nc_mxfp4_moe_stage1",
    "nc_mxfp4_moe_stage2",
    "nc_mxfp4_moe_stage2_sparse",
    "nc_mxfp4_moe_reduce",
    "nc_dsa_kv_write",
    "nc_dsa_idx_scores",
    "nc_dsa_idx_select",
    "nc_dsa_sparse_mqa",
    "nc_mtp_concat_bf16",
    "nc_add_bf16",
    "nc_add3_bf16",
    "nc_gather_rows_bf16",
    "nc_bf16_gemm_nax_64x64",
    "nc_bf16_gemm_nax_16x64",
    "nc_mxfp4_moe_bucket",
    "nc_mxfp4_moe_nax_stage1",
    "nc_mxfp4_moe_nax_stage2",
};

inline constexpr uint64_t nc_align256(uint64_t n) noexcept { return (n + 255ull) & ~255ull; }

inline constexpr uint32_t nc_moe_max_tiles(uint32_t num_tokens, uint32_t topk, uint32_t num_experts) noexcept {
    const uint32_t P = num_tokens * topk;
    return P / NC_MOE_NAX_TILE_M + (P < num_experts ? P : num_experts);
}

// Grouped NAX MoE workspace layout (256 B aligned regions):
//   inter F32 [P, n_inter] | part F32 [P, k_in] | offs U32 [E + 1] | sorted U32 [P] |
//   tiles uint2 [max_tiles] | meta U32 [4]
inline constexpr uint64_t nc_moe_workspace_bytes(uint32_t num_tokens, uint32_t topk,
                                                 uint32_t n_inter, uint32_t k_in, uint32_t num_experts) noexcept {
    const uint64_t P  = uint64_t(num_tokens) * topk;
    const uint64_t mt = nc_moe_max_tiles(num_tokens, topk, num_experts);
    return nc_align256(P * n_inter * 4u) +
           nc_align256(P * k_in * 4u) +
           nc_align256((uint64_t(num_experts) + 1u) * 4u) +
           nc_align256(P * 4u) +
           nc_align256(mt * 8u) +
           nc_align256(16u);
}

// Exact greedy token comparator matching `nc_argmax_f32`: NaN -> -inf, lowest token id wins ties.
inline bool nc_logit_beats(float score_c, int32_t id_c, float score_d, int32_t id_d) noexcept {
    const float vc = std::isnan(score_c) ? -std::numeric_limits<float>::infinity() : score_c;
    const float vd = std::isnan(score_d) ? -std::numeric_limits<float>::infinity() : score_d;
    return (vc > vd) || (vc == vd && id_c < id_d);
}

// Build `<= out_seeds.size()` (`<= 64`) unique valid seed token IDs in `[0, vocab_size)`:
//   1. `draft_ids[0..K-1]` (mandatory so each draft's exact logit is evaluated on its verify row),
//   2. `anchor` + caller-provided `hint_ids` (recent output / prompt tokens),
//   3. `stop_ids` + Tekken v15 high-frequency ASCII / top-merge BPE ranks & low ranks.
uint32_t nc_build_early_reject_seeds(std::span<const int32_t> draft_ids,
                                     int32_t anchor,
                                     std::span<const int32_t> hint_ids,
                                     std::span<const int32_t> stop_ids,
                                     uint32_t vocab_size,
                                     std::span<int32_t> out_seeds) noexcept;

// Given `seed_logits` `[K, S]` (`K = draft_ids.size()`, `S = seed_ids.size()`) computed by
// `nc_lm_head_seed_dots`, find the first verify row `m*` (`0 <= m* < K`) where any seed token `c`
// beats `draft_ids[m*]`. Returns clamped `active_rows = m* + 1` (`1 <= active_rows <= total_rows`).
uint32_t nc_eval_early_reject_rows(const float* seed_logits,
                                   std::span<const int32_t> seed_ids,
                                   std::span<const int32_t> draft_ids,
                                   uint32_t total_rows) noexcept;

class NcKernels final {
public:
    NcKernels() = default;

    Status init(MetalDevice& dev, const EngineConfig& cfg);
    bool   ready() const noexcept { return ready_; }
    const std::string& metallib_path() const noexcept { return metallib_path_; }

    void embed_gather(MetalCommandStream& st, BufferView tok_ids, BufferView embed, BufferView out,
                      uint32_t num_tokens, uint32_t dim, uint32_t vocab_size) const;

    void wide_init(MetalCommandStream& st, BufferView embed, BufferView streams,
                   uint32_t num_tokens, uint32_t num_streams, uint32_t dim) const;

    void wide_read_rmsnorm(MetalCommandStream& st, BufferView streams, BufferView read_logit, BufferView norm_w,
                           BufferView out, uint32_t num_tokens, uint32_t num_streams, uint32_t dim, float eps) const;

    void wide_write(MetalCommandStream& st, BufferView streams, BufferView update, BufferView extra,
                    BufferView write_logit, BufferView retention_logit, float max_forget,
                    uint32_t num_tokens, uint32_t num_streams, uint32_t dim) const;

    void rmsnorm_bf16(MetalCommandStream& st, BufferView x, BufferView w, BufferView out,
                      uint32_t num_tokens, uint32_t dim, float eps) const;

    void layernorm_bf16(MetalCommandStream& st, BufferView x, BufferView w, BufferView b, BufferView out,
                        uint32_t num_tokens, uint32_t dim, float eps) const;

    void pack_qkv_bf16(MetalCommandStream& st, BufferView q, BufferView k, BufferView v, BufferView out,
                       uint32_t num_tokens, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim) const;

    void gdp_conv1d_silu_split(MetalCommandStream& st, BufferView in_qkv, BufferView w_q, BufferView w_k,
                               BufferView w_v, BufferView out_q, BufferView out_k, BufferView out_v,
                               BufferView conv_state, uint32_t state_stride_elems,
                               BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                               uint32_t num_tokens, uint32_t num_seqs,
                               uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, uint32_t conv_k) const;

    void gdp_householder_step(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                              BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                              BufferView ssm_state, uint32_t state_stride_floats,
                              BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                              BufferView out, uint32_t num_tokens, uint32_t num_seqs,
                              uint32_t num_heads, uint32_t num_householder, float l2_eps) const;

    void gdp_gated_rmsnorm(MetalCommandStream& st, BufferView x, BufferView gate, BufferView weight,
                           BufferView out, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                           bool per_channel, float eps) const;

    // Linear projection: rows-exact GEMV when strict_rows_exact || rows <= 4 || !use_nax; else NAX GEMM.
    void bf16_linear(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                     uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                     bool strict_rows_exact, bool use_nax = true,
                     uint32_t x_stride = 0, uint32_t y_stride = 0) const;

    // Post-`clamped_relu2` W2 BF16 projection: uses zero-skip `nc_bf16_gemv_sparse_{r1,r4}` on GEMV steps
    // (0-bit identical to `bf16_linear`), controlled by `DYNAMO_NO_NC_SPARSE_W2=1` (`sparse_override`: -1=env, 0=off, 1=on).
    void bf16_linear_relu2_sparse(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                                  uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                                  bool strict_rows_exact, bool use_nax = true,
                                  uint32_t x_stride = 0, uint32_t y_stride = 0,
                                  int sparse_override = -1) const;

    // Zero-memory speculative early-reject seed logits: `out_seed_logits` `[rows, num_seeds]` (0-bit == `bf16_linear`).
    void lm_head_seed_dots(MetalCommandStream& st, BufferView x, BufferView w,
                           BufferView seed_ids, BufferView out_seed_logits,
                           uint32_t rows, uint32_t vocab_size, uint32_t k, uint32_t num_seeds,
                           uint32_t x_stride = 0) const;

    void argmax_f32(MetalCommandStream& st, BufferView logits, BufferView out_ids,
                    uint32_t rows, uint32_t vocab, uint32_t stride = 0) const;

    void clamped_relu2_bf16(MetalCommandStream& st, BufferView in_x, BufferView out_y,
                            uint32_t num_elems, float clamp_scale) const;

    void moe_router_topk(MetalCommandStream& st, BufferView logits_f32, BufferView biases_f32,
                         BufferView out_ids, BufferView out_w, uint32_t num_tokens, uint32_t num_experts,
                         uint32_t topk, float routed_scale, bool bias_on_logits) const;

    // Shortcut Latent MoE (inserts internal stage barriers between stage1, stage2, and reduce).
    // `sparse_w2_override`: -1 uses `DYNAMO_NO_NC_SPARSE_W2`, 0 forces dense Stage-2, 1 forces sparse Stage-2.
    void mxfp4_moe_forward(MetalCommandStream& st, BufferView x_bf16,
                           const Mxfp4ExpertWeight& w1, const Mxfp4ExpertWeight& w2,
                           BufferView topk_ids, BufferView topk_w, BufferView workspace, BufferView out_bf16,
                           uint32_t num_tokens, uint32_t topk, float clamp_scale,
                           bool strict_rows_exact, bool use_nax = true,
                           int sparse_w2_override = -1) const;

    void dsa_kv_write(MetalCommandStream& st, BufferView k, BufferView v, BufferView ik,
                      BufferView k_slab, BufferView v_slab, BufferView ik_slab,
                      BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                      uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                      uint32_t kv_head_dim, uint32_t idx_head_dim, uint32_t num_pages, uint32_t num_slots) const;

    // Runs score pass + stage_barrier + exact radix top-K select.
    void dsa_indexer_topk(MetalCommandStream& st, BufferView q_idx, BufferView w_idx, BufferView ik_slab,
                          BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                          BufferView scores_scratch, uint32_t scores_stride, BufferView out_topk,
                          uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                          uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk,
                          float weights_scale, uint32_t num_pages, uint32_t num_slots) const;

    void dsa_sparse_mqa(MetalCommandStream& st, BufferView q, BufferView k_slab, BufferView v_slab,
                        BufferView page_table, BufferView tok_slot, BufferView tok_pos, BufferView topk_pos,
                        BufferView out_bf16, uint32_t num_tokens, uint32_t max_pages_per_slot,
                        uint32_t page_tokens, uint32_t num_q_heads, uint32_t kv_head_dim, uint32_t topk,
                        float attn_scale, uint32_t num_pages, uint32_t num_slots) const;

    void mtp_concat_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView out,
                         uint32_t rows, uint32_t dim) const;

    void add_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView out,
                  uint32_t rows, uint32_t dim) const;

    void add3_bf16(MetalCommandStream& st, BufferView a, BufferView b, BufferView c, BufferView out,
                   uint32_t rows, uint32_t dim) const;

    void gather_rows_bf16(MetalCommandStream& st, BufferView src0, uint32_t src0_rows,
                          BufferView src1, uint32_t src1_rows, BufferView src_code, BufferView dst,
                          uint32_t rows, uint32_t dim) const;

private:
    const MetalPipeline& pipe(NcKernel k) const noexcept { return pipes_[static_cast<size_t>(k)]; }

    std::array<MetalPipeline, static_cast<size_t>(NcKernel::Count)> pipes_{};
    MetalBuffer dummy_;
    std::string metallib_path_;
    bool        ready_ = false;
};

} // namespace dynamo::nemochonk

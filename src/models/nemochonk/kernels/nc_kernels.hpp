#pragma once

// src/models/nemochonk/kernels/nc_kernels.hpp — NemoChonk Metal 4 / NAX kernel pipeline cache & dispatchers.
// Pure C++20 header (implementation in nc_kernels.mm). Monomorphic `final` class, zero hot-path allocations.

#include "../nc_constants.hpp"
#include "../nc_profile.hpp"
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
    Mxfp4MoeNaxStage1W7,
    Mxfp4MoeNaxStage2W7,
    GdpProjFusedNax64x64,
    GdpProjFusedNax16x64,
    DsaScoreNax,
    MqaPrefillNaxDenseHd256,
    MqaPrefillNaxDenseHd128,
    MqaPrefillNaxSparseHd256,
    MqaPrefillNaxSparseHd128,
    GdpHouseholderStepTape,
    GdpTapeWrite,
    DraftHeadQuantize,
    DraftHeadQuantizeFp8,
    DraftHeadGemv,
    Fp8GemvR1,
    Fp8GemvR4,
    Fp8GemvR4W8,
    Fp8GemvLmHeadR4,
    Fp8GemvLmHeadR4W8,
    Fp8GemvSparseR1,
    Fp8GemvSparseR4,
    Fp8LmHeadSeedDots,
    Fp8EarlyRejectEval,
    ArgmaxF32Active,
    Fp8GemmNax64x64,
    Fp8GemmNax16x64,
    Fp8GemmNaxReuse128x64,
    Fp8GdpProjFusedNax64x64,
    Fp8GdpProjFusedNax16x64,
    Fp8GdpProjFusedNaxReuse128x64,
    Mxfp4MoeNaxStage1Split,
    Mxfp4MoeNaxStage1Bn128,
    Mxfp4MoeNaxStage2Bn128,
    Bf16GemmNaxReuse128x64,
    GdpProjFusedNaxReuse128x64,
    GdpWyPrepNax,
    GdpWyScanNax,
    Bf16GemvLmHeadR4,
    Mxfp4MoeNaxStage1Wreuse,
    Mxfp4MoeNaxStage2Wreuse,
    Mxfp4MoeNaxStage1Wreuse256,
    Mxfp4MoeNaxStage2Wreuse256,
    DsaSparseMqa4,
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
    "nc_mxfp4_moe_nax_stage1_w7",
    "nc_mxfp4_moe_nax_stage2_w7",
    "nc_gdp_proj_fused_nax_64x64",
    "nc_gdp_proj_fused_nax_16x64",
    "nc_dsa_score_nax",
    "nc_mqa_prefill_nax_dense_hd256",
    "nc_mqa_prefill_nax_dense_hd128",
    "nc_mqa_prefill_nax_sparse_hd256",
    "nc_mqa_prefill_nax_sparse_hd128",
    "nc_gdp_householder_step_tape",
    "nc_gdp_tape_write",
    "nc_draft_head_quantize",
    "nc_draft_head_quantize_fp8",
    "nc_draft_head_gemv",
    "nc_fp8_gemv_r1",
    "nc_fp8_gemv_r4",
    "nc_fp8_gemv_r4_w8",
    "nc_fp8_gemv_lm_head_r4",
    "nc_fp8_gemv_lm_head_r4_w8",
    "nc_fp8_gemv_sparse_r1",
    "nc_fp8_gemv_sparse_r4",
    "nc_fp8_lm_head_seed_dots",
    "nc_fp8_early_reject_eval",
    "nc_argmax_f32_active",
    "nc_fp8_gemm_nax_64x64",
    "nc_fp8_gemm_nax_16x64",
    "nc_fp8_gemm_nax_reuse_128x64",
    "nc_fp8_gdp_proj_fused_nax_64x64",
    "nc_fp8_gdp_proj_fused_nax_16x64",
    "nc_fp8_gdp_proj_fused_nax_reuse_128x64",
    "nc_mxfp4_moe_nax_stage1_split",
    "nc_mxfp4_moe_nax_stage1_bn128",
    "nc_mxfp4_moe_nax_stage2_bn128",
    "nc_bf16_gemm_nax_reuse_128x64",
    "nc_gdp_proj_fused_nax_reuse_128x64",
    "nc_gdp_wy_prep_nax",
    "nc_gdp_wy_scan_nax",
    "nc_bf16_gemv_lm_head_r4",
    "nc_mxfp4_moe_nax_stage1_wreuse",
    "nc_mxfp4_moe_nax_stage2_wreuse",
    "nc_mxfp4_moe_nax_stage1_wreuse256",
    "nc_mxfp4_moe_nax_stage2_wreuse256",
    "nc_dsa_sparse_mqa4",
};

inline constexpr uint64_t nc_align256(uint64_t n) noexcept { return (n + 255ull) & ~255ull; }

inline constexpr uint32_t nc_moe_max_tiles(uint32_t num_tokens, uint32_t topk, uint32_t num_experts,
                                           uint32_t tile_m = NC_MOE_NAX_TILE_M) noexcept {
    const uint32_t tm = (tile_m != 0u) ? tile_m : NC_MOE_NAX_TILE_M_W7;
    const uint32_t P  = num_tokens * topk;
    return P / tm + (P < num_experts ? P : num_experts);
}

// Tiles per bounded `inter` window for a byte budget (each tile holds `tile_m` 4-byte rows of n_inter).
inline constexpr uint32_t nc_moe_window_tiles(uint64_t budget_bytes, uint32_t n_inter,
                                              uint32_t tile_m = NC_MOE_NAX_TILE_M) noexcept {
    const uint32_t tm = (tile_m != 0u) ? tile_m : NC_MOE_NAX_TILE_M_W7;
    const uint64_t t  = budget_bytes / (uint64_t(tm) * n_inter * 4u);
    return t == 0u ? 1u : static_cast<uint32_t>(t);
}

// Grouped NAX MoE workspace layout (256 B aligned regions):
//   inter F32/ushort2 [R, n_inter] | part F32 [P, k_in] | offs U32 [E + 1] | sorted U32 [P] |
//   tiles uint2 [max_tiles] | meta U32 [4] | ind U32 [6 * num_windows]
// R = P when `win_tiles == 0`, else min(win_tiles, max_tiles) * tile_m. Reserves metadata for both BM=32 and BM=64.
inline constexpr uint64_t nc_moe_workspace_bytes(uint32_t num_tokens, uint32_t topk,
                                                 uint32_t n_inter, uint32_t k_in, uint32_t num_experts,
                                                 uint32_t win_tiles = 0u,
                                                 uint32_t tile_m = NC_MOE_NAX_TILE_M) noexcept {
    const uint32_t tm    = (tile_m != 0u) ? tile_m : NC_MOE_NAX_TILE_M_W7;
    const uint64_t P     = uint64_t(num_tokens) * topk;
    const uint64_t mt    = nc_moe_max_tiles(num_tokens, topk, num_experts, tm);
    const uint64_t mt_32 = nc_moe_max_tiles(num_tokens, topk, num_experts, NC_MOE_NAX_TILE_M_W7);
    const uint64_t mt_hi = mt > mt_32 ? mt : mt_32;
    const uint64_t R     = win_tiles == 0u ? P : (win_tiles < mt ? win_tiles : mt) * tm;
    const uint64_t nw    = win_tiles == 0u ? 0u : (mt_hi + win_tiles - 1u) / win_tiles;
    return nc_align256(R * n_inter * 4u) +
           nc_align256(P * k_in * 4u) +
           nc_align256((uint64_t(num_experts) + 1u) * 4u) +
           nc_align256(P * 4u) +
           nc_align256(mt_hi * 8u) +
           nc_align256(16u) +
           nc_align256(nw * 32u);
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

// One sequence's run of rows inside a forward step, as seen by the Compact-WY GDP prefill.
struct NcGdpWySeqRun {
    uint32_t row0;     // first row of the run
    uint32_t tokens;
    uint32_t pos0;     // absolute position of `row0`
    int32_t  rec_in;   // GDP state record read (-1 = zero state)
    int32_t  rec_out;  // GDP state record written after the last row (-1 = none)
};

// Upper bound of the chunk count of `num_tokens` rows split over `num_seqs` runs.
inline constexpr uint32_t nc_gdp_wy_max_chunks(uint32_t num_tokens, uint32_t num_seqs) noexcept {
    return num_tokens / NC_GDP_WY_CHUNK + 2u * num_seqs;
}

// Cuts each run at absolute multiples of 16 positions. `chunks` receives {first row, tokens} pairs and `seqs`
// {first chunk, chunks, rec_in, rec_out} quads (one per run, in order). Returns the chunk count.
inline uint32_t nc_gdp_wy_build_chunks(std::span<const NcGdpWySeqRun> runs, uint32_t* chunks, int32_t* seqs) noexcept {
    uint32_t nc = 0u;
    for (size_t s = 0; s < runs.size(); ++s) {
        const NcGdpWySeqRun& r     = runs[s];
        const uint32_t       first = nc;
        for (uint32_t done = 0u; done < r.tokens;) {
            const uint32_t room = NC_GDP_WY_CHUNK - ((r.pos0 + done) % NC_GDP_WY_CHUNK);
            const uint32_t n    = room < r.tokens - done ? room : r.tokens - done;
            chunks[2u * nc]      = r.row0 + done;
            chunks[2u * nc + 1u] = n;
            ++nc;
            done += n;
        }
        seqs[4u * s]      = static_cast<int32_t>(first);
        seqs[4u * s + 1u] = static_cast<int32_t>(nc - first);
        seqs[4u * s + 2u] = r.rec_in;
        seqs[4u * s + 3u] = r.rec_out;
    }
    return nc;
}

class NcKernels final {
public:
    NcKernels() = default;

    Status init(MetalDevice& dev, const EngineConfig& cfg);
    bool   ready() const noexcept { return ready_; }
    const std::string& metallib_path() const noexcept { return metallib_path_; }

    // Latched Wave 9 kernel levers (initialized from DYNAMO_NO_NC_W9_* in init(), mutable for unit A/B tests).
    bool w9_fp8_r4() const noexcept { return w9_fp8_r4_; }
    void set_w9_fp8_r4(bool on) noexcept { w9_fp8_r4_ = on; }
    bool w9_gdp_nax_reuse() const noexcept { return w9_gdp_nax_reuse_; }
    void set_w9_gdp_nax_reuse(bool on) noexcept { w9_gdp_nax_reuse_ = on; }
    bool w9_moe_nax64() const noexcept { return w9_moe_nax64_; }
    void set_w9_moe_nax64(bool on) noexcept { w9_moe_nax64_ = on; }
    // Latched Wave 10 levers (DYNAMO_NO_NC_W10_*), mutable for unit A/B tests.
    bool w10_moe_s2_bn128() const noexcept { return w10_moe_s2_bn128_; }
    void set_w10_moe_s2_bn128(bool on) noexcept { w10_moe_s2_bn128_ = on; }
    bool w10_moe_s1_bn128() const noexcept { return w10_moe_s1_bn128_; }
    void set_w10_moe_s1_bn128(bool on) noexcept { w10_moe_s1_bn128_ = on; }
    bool w10_bf16_reuse() const noexcept { return w10_bf16_reuse_; }
    void set_w10_bf16_reuse(bool on) noexcept { w10_bf16_reuse_ = on; }
    // C2R2 4-head grouped DSA MQA (default ON, DYNAMO_NO_NC_C2R2_MQA4=1): bit-identical to the 1-head kernel.
    bool dsa_mqa4() const noexcept { return dsa_mqa4_; }
    void set_dsa_mqa4(bool on) noexcept { dsa_mqa4_ = on; }
    // Latched Round 1 kernel levers (DYNAMO_NO_NC_R1_*), mutable for unit A/B tests.
    bool r1_moe_wreuse() const noexcept { return r1_moe_wreuse_; }
    void set_r1_moe_wreuse(bool on) noexcept { r1_moe_wreuse_ = on; }
    bool r2_moe_mloop() const noexcept { return r2_moe_mloop_; }
    void set_r2_moe_mloop(bool on) noexcept { r2_moe_mloop_ = on; }
    uint32_t moe_nax_tile_m(uint32_t k_in, uint32_t n_inter) const noexcept {
        return (w9_moe_nax64_ && (k_in % 64u == 0u) && (n_inter % 64u == 0u)) ? NC_MOE_NAX_TILE_M : NC_MOE_NAX_TILE_M_W7;
    }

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

    // `gdp_householder_step` that first replays `seq_replay` (int2 {first tape row, count} per sequence).
    void gdp_householder_step_tape(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                                   BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                                   BufferView ssm_state, uint32_t state_stride_floats,
                                   BufferView cu_seqlens, BufferView seq_state_in, BufferView tok_state_out,
                                   BufferView out, BufferView tape, BufferView seq_replay, uint32_t tape_stride,
                                   uint32_t num_tokens, uint32_t num_seqs,
                                   uint32_t num_heads, uint32_t num_householder, float l2_eps) const;
    // Compact-WY GDP prefill (NAX): prep over all (chunk, head), barrier, then the per-sequence scan.
    // `chunks` / `seqs` come from `nc_gdp_wy_build_chunks`; `workspace` holds num_chunks * num_heads records of
    // NC_GDP_WY_REC_BYTES. Requires 3 reflections, dk = 128, dv = 64 and no factor-tape replay pending.
    void gdp_wy_prefill(MetalCommandStream& st, BufferView q, BufferView k, BufferView v,
                        BufferView decay, BufferView beta, BufferView a_log, BufferView dt_bias,
                        BufferView ssm_state, uint32_t state_stride_floats, BufferView chunks, BufferView seqs,
                        BufferView workspace, BufferView out, uint32_t num_chunks, uint32_t num_seqs,
                        uint32_t num_heads, float l2_eps,
                        uint32_t ckpt_chunk = 0u, int32_t ckpt_rec = -1, uint32_t ckpt_seq = 0u) const;
    void gdp_tape_write(MetalCommandStream& st, BufferView k, BufferView v, BufferView decay, BufferView beta,
                        BufferView tape, BufferView tok_tape, uint32_t tape_stride,
                        uint32_t num_tokens, uint32_t num_heads, uint32_t num_householder) const;

    // INT4 group-32 `lm_head` copy for MTP drafting (k % 32 == 0).
    void draft_head_quantize(MetalCommandStream& st, BufferView w, BufferView blocks, BufferView scales,
                             uint32_t n, uint32_t k) const;
    void draft_head_quantize_fp8(MetalCommandStream& st, BufferView w_fp8, BufferView row_scale,
                                 BufferView blocks, BufferView scales, uint32_t n, uint32_t k) const;
    void draft_head_gemv(MetalCommandStream& st, BufferView x, BufferView blocks, BufferView scales, BufferView y,
                         uint32_t rows, uint32_t n, uint32_t k) const;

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

    // Wave 8 per-row FP8 E4M3 linear projection: rows-exact GEMV when strict_rows_exact || rows <= 4 || !use_nax;
    // else NAX GEMM (16x64 / 64x64 / tile-reuse 128x64).
    void fp8_linear(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale, BufferView y,
                    uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                    bool strict_rows_exact, bool use_nax = true,
                    uint32_t x_stride = 0, uint32_t y_stride = 0) const;

    // Post-`clamped_relu2` W2 FP8 projection (0-bit identical to `fp8_linear` on GEMV steps).
    void fp8_linear_relu2_sparse(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                                 BufferView y, uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                                 bool strict_rows_exact, bool use_nax = true,
                                 uint32_t x_stride = 0, uint32_t y_stride = 0,
                                 int sparse_override = -1) const;

    // Early-reject seed logits for FP8 `lm_head` (0-bit identical to `fp8_linear`).
    void fp8_lm_head_seed_dots(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                               BufferView seed_ids, BufferView out_seed_logits,
                               uint32_t rows, uint32_t vocab_size, uint32_t k, uint32_t num_seeds,
                               uint32_t x_stride = 0) const;

    // Wave 9 zero-sync device-side early-reject evaluation + device-predicated FP8 LM head & argmax.
    void fp8_early_reject_eval(MetalCommandStream& st, BufferView seed_logits, BufferView seed_ids,
                               BufferView out_active_rows, std::span<const int32_t> draft_ids,
                               uint32_t num_seeds, uint32_t total_rows) const;
    void fp8_lm_head_active(MetalCommandStream& st, BufferView x, BufferView w_fp8, BufferView row_scale,
                            BufferView y, BufferView d_active_rows,
                            uint32_t max_rows, uint32_t n, uint32_t k,
                            uint32_t x_stride = 0, uint32_t y_stride = 0) const;
    void bf16_lm_head_active(MetalCommandStream& st, BufferView x, BufferView w, BufferView y,
                             BufferView d_active_rows, uint32_t max_rows, uint32_t n, uint32_t k,
                             uint32_t x_stride = 0, uint32_t y_stride = 0) const;
    void argmax_f32_active(MetalCommandStream& st, BufferView logits, BufferView out_ids,
                           BufferView d_active_rows, uint32_t max_rows, uint32_t vocab, uint32_t stride = 0) const;

    // Fused 4 FP8 GDP input projections (wq, wk, wv, wo_gate); writes packed q|k|v and gate.
    void fp8_gdp_proj_fused(MetalCommandStream& st, BufferView x,
                            const std::array<BufferView, 4>& w_fp8,
                            const std::array<BufferView, 4>& row_scales,
                            BufferView out_qkv, BufferView out_gate,
                            const NcGdpProjParams& p) const;

    // Monomorphic wrappers dispatching BF16 or FP8 based on `NcLinearWeight::is_fp8`.
    void linear(MetalCommandStream& st, BufferView x, const NcLinearWeight& w, BufferView y,
                uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                bool strict_rows_exact, bool use_nax = true,
                uint32_t x_stride = 0, uint32_t y_stride = 0) const {
        if (w.is_fp8) {
            fp8_linear(st, x, w.data, w.scales, y, rows, n, k, out_f32, strict_rows_exact, use_nax, x_stride, y_stride);
        } else {
            bf16_linear(st, x, w.data, y, rows, n, k, out_f32, strict_rows_exact, use_nax, x_stride, y_stride);
        }
    }

    void linear_relu2_sparse(MetalCommandStream& st, BufferView x, const NcLinearWeight& w, BufferView y,
                             uint32_t rows, uint32_t n, uint32_t k, bool out_f32,
                             bool strict_rows_exact, bool use_nax = true,
                             uint32_t x_stride = 0, uint32_t y_stride = 0,
                             int sparse_override = -1) const {
        if (w.is_fp8) {
            fp8_linear_relu2_sparse(st, x, w.data, w.scales, y, rows, n, k, out_f32, strict_rows_exact, use_nax,
                                    x_stride, y_stride, sparse_override);
        } else {
            bf16_linear_relu2_sparse(st, x, w.data, y, rows, n, k, out_f32, strict_rows_exact, use_nax,
                                     x_stride, y_stride, sparse_override);
        }
    }

    void lm_head_seed_dots(MetalCommandStream& st, BufferView x, const NcLinearWeight& w,
                           BufferView seed_ids, BufferView out_seed_logits,
                           uint32_t rows, uint32_t vocab_size, uint32_t k, uint32_t num_seeds,
                           uint32_t x_stride = 0) const {
        if (w.is_fp8) {
            fp8_lm_head_seed_dots(st, x, w.data, w.scales, seed_ids, out_seed_logits, rows, vocab_size, k, num_seeds,
                                  x_stride);
        } else {
            lm_head_seed_dots(st, x, w.data, seed_ids, out_seed_logits, rows, vocab_size, k, num_seeds, x_stride);
        }
    }

    void argmax_f32(MetalCommandStream& st, BufferView logits, BufferView out_ids,
                    uint32_t rows, uint32_t vocab, uint32_t stride = 0) const;

    void clamped_relu2_bf16(MetalCommandStream& st, BufferView in_x, BufferView out_y,
                            uint32_t num_elems, float clamp_scale) const;

    void moe_router_topk(MetalCommandStream& st, BufferView logits_f32, BufferView biases_f32,
                         BufferView out_ids, BufferView out_w, uint32_t num_tokens, uint32_t num_experts,
                         uint32_t topk, float routed_scale, bool bias_on_logits) const;

    // Shortcut Latent MoE (inserts internal stage barriers between stage1, stage2, and reduce).
    // `sparse_w2_override`: -1 uses `DYNAMO_NO_NC_SPARSE_W2`, 0 forces dense Stage-2, 1 forces sparse Stage-2.
    // `s2_single_pass`: the NAX Stage-2 rounds `inter` to BF16 instead of using the hi + lo split.
    void mxfp4_moe_forward(MetalCommandStream& st, BufferView x_bf16,
                           const Mxfp4ExpertWeight& w1, const Mxfp4ExpertWeight& w2,
                           BufferView topk_ids, BufferView topk_w, BufferView workspace, BufferView out_bf16,
                           uint32_t num_tokens, uint32_t topk, float clamp_scale,
                           bool strict_rows_exact, bool use_nax = true,
                           int sparse_w2_override = -1,
                           uint32_t win_tiles = 0u, bool indirect = false,
                           NcProfiler* prof = nullptr, bool s2_single_pass = false) const;

    // True when `mxfp4_moe_forward` takes the grouped NAX path (the only one that supports windows).
    static bool moe_nax_eligible(uint32_t num_tokens, uint32_t k_in, uint32_t n_inter,
                                 bool strict_rows_exact) noexcept {
        return !strict_rows_exact && nc_moe_nax_enabled() && num_tokens >= 16u &&
               (k_in % 32u == 0u) && (n_inter % 32u == 0u);
    }

    // Six GDP input projections in one NAX dispatch; q | k | v are written packed ([rows, q + k + v]).
    // Bit-identical to six `bf16_linear` NAX calls + `pack_qkv_bf16`. Weight order: q, k, v, gate, decay, beta.
    void gdp_proj_fused(MetalCommandStream& st, BufferView x, const std::array<BufferView, 6>& w,
                        BufferView out_qkv, BufferView out_gate, BufferView out_decay, BufferView out_beta,
                        const NcGdpProjParams& p) const;

    // NAX prefill DSA over a run: rows of `slot` at consecutive positions pos0 + r.
    static bool dsa_nax_supported(uint32_t kv_head_dim, uint32_t idx_head_dim, uint32_t page_tokens) noexcept {
        return (kv_head_dim == 128u || kv_head_dim == 256u) && idx_head_dim % 8u == 0u && page_tokens % 64u == 0u;
    }
    void dsa_indexer_topk_nax(MetalCommandStream& st, BufferView q_idx, BufferView w_idx, BufferView ik_slab,
                              BufferView page_table, BufferView tok_slot, BufferView tok_pos,
                              BufferView scores_scratch, uint32_t scores_stride, BufferView out_topk,
                              uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                              uint32_t idx_n_heads, uint32_t idx_head_dim, uint32_t topk,
                              float weights_scale, uint32_t num_pages, uint32_t num_slots,
                              uint32_t slot, uint32_t pos0) const;
    // `topk_pos` invalid: attend over [0, pos]; valid: attend over each row's `topk` positions.
    void mqa_prefill_nax(MetalCommandStream& st, BufferView q, BufferView k_slab, BufferView v_slab,
                         BufferView page_table, BufferView topk_pos, BufferView out_bf16,
                         uint32_t num_tokens, uint32_t max_pages_per_slot, uint32_t page_tokens,
                         uint32_t num_q_heads, uint32_t kv_head_dim, uint32_t topk,
                         float attn_scale, uint32_t num_pages, uint32_t num_slots,
                         uint32_t slot, uint32_t pos0) const;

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
    bool        ready_            = false;
    bool        w9_fp8_r4_        = true;
    bool        w9_gdp_nax_reuse_ = true;
    bool        w9_moe_nax64_     = true;
    bool        w10_moe_s2_bn128_ = true;
    bool        w10_moe_s1_bn128_ = true;
    bool        w10_bf16_reuse_   = true;
    bool        r1_moe_wreuse_    = true;
    bool        r2_moe_mloop_     = true;
    bool        dsa_mqa4_         = true;
};

} // namespace dynamo::nemochonk

#pragma once

// src/models/qwen4/kernels/qwen4_kernels.hpp — Qwen4 Metal 4 kernel pipeline cache + dispatch wrappers.
//
// INTERNAL to `src/models/qwen4/` (+ `tests/qwen4/`). Nothing outside the family may include it.
// Shaders: `shaders/qwen4/qw4_*.metal` -> `qwen4.metallib` (all IEEE-strict `-fno-fast-math`).
// Math contract: docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7 (G0: tests/qwen4/test_qwen4_kernels.mm).
//
// Hot-path rules (AGENTS.md §2.1): `Qwen4Kernels` is `final`, no virtuals, no std::function, no per-dispatch
// heap allocation (buffer lists are stack arrays, params are inline bytes copied into the stream's constant
// slab). Pipelines are resolved once in `init()`, which fails if ANY kernel is missing.
//
// Encoding rules:
//   * Each method encodes one or more dispatches into the caller's open frame (`begin_frame()` .. `commit()`).
//   * Composite ops (hc_read, moe_layer, gdn_chunk, ple_layer) insert `stage_barrier()` between their own
//     dependent dispatches. Between two ops, the CALLER inserts a barrier whenever the second consumes or
//     overwrites a buffer touched by the first (Metal 4 has no automatic hazard tracking).
//   * Optional buffers are only written when their enabling flag is set (invalid views bind to a shared zeroed
//     dummy buffer that must never be written).
//   * All BF16 tensors are raw uint16 bit patterns. Strides are in ELEMENTS; 0 means "dense".

#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "models/qwen4/qwen4_constants.hpp"

#include "../../../../shaders/qwen4/qw4_common.h"
#include "../../../../shaders/qwen4/qw4_dq_moe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace dynamo::qwen4 {

inline constexpr const char* kQwen4MetallibName = "qwen4.metallib";

// Contract §1.1 / §5.1 constants used by the dispatchers' defaults.
inline constexpr float    kRmsEps          = 1e-6f;
inline constexpr int32_t  kPleEosId        = 248044;   // <|endoftext|> (NOT <|im_end|>)
inline constexpr float    kPleScalarScale  = 0.005126953125f; // BF16 0x3BA8 = 21 * 2^-12
inline constexpr uint32_t kPleShardRows    = 1250028;
inline constexpr uint32_t kQsaBudgetGroups = 512;      // indexer_budget 2048 / compress_ratio 4
inline constexpr float    kRopeTheta       = 1.0e7f;

// PLE n-gram hash constants (contract §5.1); asserted against the checkpoint I64 buffers at load.
inline constexpr Qw4PleHashConsts kPleHash = {
    {23703573157769ULL, 20109073645365ULL, 8052911324071ULL, 0ULL},
    {10000019u, 10000079u, 10000103u, 10000121u, 10000139u, 10000141u, 10000169u, 10000189u,
     10000223u, 10000229u, 10000247u, 10000253u, 10000261u, 10000271u, 10000303u, 10000339u},
    {0u, 10000019u, 20000098u, 30000201u, 40000322u, 50000461u, 60000602u, 70000771u,
     80000960u, 90001183u, 100001412u, 110001659u, 120001912u, 130002173u, 140002444u, 150002747u},
};

// inv_freq[i] = 1 / (theta ^ (2i / 64)) in FP32 (same expression as torch's default rope init).
void rope_inv_freq_fp32(float theta, float* out32);

// CPU n-gram row ids (contract §5.2–§5.3; same closed form as `qw4_ple_ngram_ids`). `ctx` = history before
// ids[0] (initially {EOS, EOS}); writes rows * 16 ids.
void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const Qw4PleHashConsts& hc, uint32_t* out);

// Resolve `qwen4.metallib` (EngineConfig overrides -> $DYNAMO_METALLIB_DIR -> DYNAMO_DEFAULT_METALLIB_DIR)
// and load it into `dev`. `out_path` (optional) receives the resolved file.
Status load_qwen4_metallib(MetalDevice& dev, const EngineConfig& cfg, std::string* out_path = nullptr);

// ---------------------------------------------------------------------------------------------------------
// Kernel table
// ---------------------------------------------------------------------------------------------------------
enum class Kernel : uint32_t {
    Bf16Gemv = 0,
    Fp8b128Gemv,
    MoeRoute,
    MoeUnion,
    MoeGateUp,
    MoeDown,
    Swiglu,
    MoeCombine,
    RmsNorm,
    RmsNormGated,
    HcLowrankAct,
    HcMix,
    HcWrite,
    EmbedHcInit,
    Rope64,
    GdnConv,
    RingCommit,
    GdnGates,
    GdnRecurrent,
    GdnReplay,
    GdnChunkPrep,
    GdnChunkScan,
    QsaCompress,
    QsaTailCommit,
    QsaScore,
    QsaTopk,
    KvAppend,
    AttnDecode,
    AttnRef,
    PleNgramIds,
    PleGather,
    PleGate,
    PleConv,
    Argmax,
    Sample,
    SpecVerifyModeB,
    PhiloxFill,
    // ---- M3 decode optimisation (appended; M2 kernels above stay the rollback / ABBA baseline) ----
    Bf16GemvRfR1,
    Bf16GemvRfR2,
    Bf16GemvRfR4,
    Bf16GemvRfR8,
    Bf16GemvRfR16,
    Bf16GemvRfUa,
    MoeUnionRf,
    MoeGateUpRfR1,
    MoeGateUpRfR4,
    MoeGateUpRfR8,
    MoeGateUpRfR16,
    MoeDownCombineRfR1,
    MoeDownCombineRfR4,
    MoeDownCombineRfR8,
    MoeDownCombineRfR16,
    E4m3Probe,
    QsaScoreRf,
    QsaSelectChunk,
    QsaSelectMerge,
    AttnSplit,
    AttnMerge,
    GdnRecurrentBatch,
    HeadQuantizeFp8,
    HeadScreenFp8C1,
    HeadScreenFp8C2,
    HeadScreenFp8C4,
    HeadScreenCollect,
    HeadScreenCompact,
    HeadGather,
    HeadArgmax,
    Bf16GemvRfR4N1,
    Bf16GemvRfR8N1,
    MtpQsaCompress,     // M3 MTP layer (qw4_norm_hc.metal)
    // ---- M4 decode optimisation (appended; M3 kernels above stay the rollback / ABBA baseline) ----
    Bf16GemvRfR1S4,     // 40-core small-N R = 1 (4 simdgroups, 1 output each)
    Bf16GemvRfR1N2,     // wide-N R = 1 NR = 2 candidate (ABBA vs NR = 4 rf_r1)
    HcUpMixR1,
    HcUpMixR4,
    HcUpMixR8,
    HcUpMixR16,
    HcUpMixUa,
    MoeGateUpRfT4,      // zero-spill tile-of-4 gate/up (R = 2..16)
    MoeDownRf,          // 2D-parallel zero-spill routed down (R = 2..16) -> qw4_moe_combine
    MoeDownCombineRfR1N1, // R = 1 NR = 1 candidate (ABBA vs NR = 2 rf_r1)
    GdnConvBatch,
    PleConvBatch,
    KvAppendBatch,
    // ---- M5 decode optimisation (appended; M4 kernels above stay the rollback / ABBA baseline) ----
    Bf16GemvRfR16S1,    // tiny-N (N <= 32) 2D row tiles, 1 simdgroup / threadgroup
    Bf16GemvRfR4S1,     // tiny-N candidate with 4-row tiles (more threadgroups)
    Bf16GemvRfR16Tgx,   // threadgroup-staged x candidate (R = 8..16)
    HeadScreenFp8BatchC1,
    HeadScreenFp8BatchC2,
    HeadScreenFp8BatchC4,
    HeadScreenCollectBatch,
    HeadScreenCompactBatch,
    HeadGatherBatch,
    HeadArgmaxBatch,
    HeadQuantizeQ4G64,
    HeadQ4ArgmaxStage1C1,
    HeadQ4ArgmaxStage1C2,
    HeadQ4ArgmaxStage1C4,
    HeadQ4ArgmaxStage2,
    RmsNormRope64,
    QsaCompressBatch,
    QsaTailCommitBatch,
    QsaTailCommitAll,
    GdnReplayAll,
    RingCommitAll,
    // ---- P6 Phase B: AttnNext tap-store epilogue variants (DFlash2 targets only; DYNAMO_NO_P6B_TAP_FUSE=1 ->
    // the plain kernels above + qw4_df_tap_store) ----
    HcMixTap,
    HcUpMixR1Tap,
    HcUpMixR4Tap,
    HcUpMixR8Tap,
    HcUpMixR16Tap,
    HcUpMixUaTap,
    HeadQuantizeQ4G64Plain8,
    HeadQ4GemvC1,
    HeadQ4GemvC2,
    HeadQ4GemvC4,
    LogitsTop16Stage1,
    LogitsTop16Stage2,
    // ---- P6 Phase C: DynamoQ rows-exact routed MoE (qw4_dq_moe.metal, STRICT) ----
    DqMoePlan,
    DqMoeGateUpI8,
    DqMoeGateUpI4,
    DqMoeGateUpI2,
    DqMoeDownI8,
    DqMoeDownI4,
    DqMoeDownI2,
    DqHeadQuantizeQ4G64I8,
    // ---- Stage E-3: 0-bit WHT-128 fusions ----
    RmsNormGatedWht128,
    SwigluWht128,
    // ---- Stage E-4: fused routed down + combine + shared_down + HcWrite ----
    DqMoeDownCombineI8,
    DqMoeDownCombineI4,
    // ---- P6 Phase F: R=1 MoE down_combine & DynamoQ Q4 HeadScreen ----
    DqMoeDownCombineR1I8,
    DqMoeDownCombineR1I4,
    DqHeadQ4ErrI8,
    DqHeadScreenQ4C1,
    DqHeadScreenQ4C2,
    DqHeadScreenQ4C4,
    DqHeadGatherI8,
    // ---- Phase H: Decode fusion ----
    DqLmHeadArgmaxI8,
    DqLmHeadArgmaxStage2,
    GdnRecurrentGates,
    GdnRecurrentBatchGates,
    AttnDecodeWht128,
    AttnMergeWht128,
    // ---- Phase I: GDN conv+recurrent+gates, rmsnorm+wht128, Q4 top-16, Q2-g64 MTP draft head ----
    GdnConvRecurrentGates,
    GdnConvRecurrentBatchGates,
    RmsNormWht128,
    HeadQ4Top16Stage1C1,
    HeadQ4Top16Stage1C2,
    HeadQ4Top16Stage1C4,
    HeadQuantizeQ2Bf16,
    HeadQuantizeQ2DqI8,
    HeadQ2ArgmaxStage1C1,
    HeadQ2ArgmaxStage1C2,
    HeadQ2ArgmaxStage1C4,
    // ---- Phase J ----
    HcMixWht128,
    HcMixTapWht128,
    // ---- Phase K ----
    RmsNormV8,
    HcDownInjGemvR4,
    HcDownInjGemvR8,
    // ---- Phase M ----
    HcDownInjGemvP6mR1S1,
    HcDownInjGemvP6mR1S4,
    HcDownInjGemvP6mR2S4,
    HcUpMixP6mR8,
    HcUpMixP6mR8Tap,
    HeadQ4ShortlistBuild,
    HeadQ4ShortlistArgmaxStage1C1,
    HeadQ4ShortlistArgmaxStage1C2,
    HeadQ4ShortlistArgmaxStage1C4,
    DqLmHeadArgmaxI8P6mR1,
    DqLmHeadArgmaxI8P6mR2,
    DqLmHeadArgmaxI8P6mR4,
    DqLmHeadArgmaxI8P6mR6,
    DqLmHeadArgmaxI8P6mR8,
    DqMoeDownCombineP6mI8,
    DqMoeDownCombineP6mI4,
    // ---- Phase N ----
    HeadQuantizeQ1G64Bf16,
    DqHeadQuantizeQ1G64,
    HeadQ1PrepX,
    HeadQ1Top2Stage1C1,     // top-2 per 128-row block (default draft head)
    HeadQ1Top2Stage1C2,
    HeadQ1Top2Stage1C4,
    HeadQ1Top1Stage1C1,     // top-1 per 256-row block (DYNAMO_P6N_Q1_TOP1=1)
    HeadQ1Top1Stage1C2,
    HeadQ1Top1Stage1C4,
    HeadQ4RerankStage2C1S1,
    HeadQ4RerankStage2C2S1,
    HeadQ4RerankStage2C4S1,
    MtpFcHcWriteR1,
    MtpFcHcWriteR1N2,
    RouterGemmBf16P6n,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(Kernel::Count)> kKernelNames = {
    "qw4_bf16_gemv",      "qw4_fp8b128_gemv",   "qw4_moe_route",       "qw4_moe_union",
    "qw4_moe_gate_up",    "qw4_moe_down",       "qw4_swiglu",          "qw4_moe_combine",
    "qw4_rmsnorm",        "qw4_rmsnorm_gated",  "qw4_hc_lowrank_act",  "qw4_hc_mix",
    "qw4_hc_write",       "qw4_embed_hc_init",  "qw4_rope64",          "qw4_gdn_conv",
    "qw4_ring_commit",    "qw4_gdn_gates",      "qw4_gdn_recurrent",   "qw4_gdn_replay",
    "qw4_gdn_chunk_prep", "qw4_gdn_chunk_scan", "qw4_qsa_compress",    "qw4_qsa_tail_commit",
    "qw4_qsa_score",      "qw4_qsa_topk",       "qw4_kv_append",       "qw4_attn_decode",
    "qw4_attn_ref",       "qw4_ple_ngram_ids",  "qw4_ple_gather",      "qw4_ple_gate",
    "qw4_ple_conv",       "qw4_argmax",         "qw4_sample",          "qw4_spec_verify_mode_b",
    "qw4_philox_fill",
    // M3
    "qw4_bf16_gemv_rf_r1",        "qw4_bf16_gemv_rf_r2",        "qw4_bf16_gemv_rf_r4",
    "qw4_bf16_gemv_rf_r8",        "qw4_bf16_gemv_rf_r16",       "qw4_bf16_gemv_rf_ua",
    "qw4_moe_union_rf",
    "qw4_moe_gate_up_rf_r1",      "qw4_moe_gate_up_rf_r4",      "qw4_moe_gate_up_rf_r8",
    "qw4_moe_gate_up_rf_r16",
    "qw4_moe_down_combine_rf_r1", "qw4_moe_down_combine_rf_r4", "qw4_moe_down_combine_rf_r8",
    "qw4_moe_down_combine_rf_r16",
    "qw4_e4m3_probe",
    "qw4_qsa_score_rf",           "qw4_qsa_select_chunk",       "qw4_qsa_select_merge",
    "qw4_attn_split",             "qw4_attn_merge",
    "qw4_gdn_recurrent_batch",
    "qw4_head_quantize_fp8",
    "qw4_head_screen_fp8_c1",     "qw4_head_screen_fp8_c2",     "qw4_head_screen_fp8_c4",
    "qw4_head_screen_collect",    "qw4_head_screen_compact",
    "qw4_head_gather",            "qw4_head_argmax",
    "qw4_bf16_gemv_rf_r4n1",      "qw4_bf16_gemv_rf_r8n1",
    "qw4_mtp_qsa_compress",
    // M4
    "qw4_bf16_gemv_rf_r1_s4",     "qw4_bf16_gemv_rf_r1n2",
    "qw4_hc_up_mix_r1",           "qw4_hc_up_mix_r4",           "qw4_hc_up_mix_r8",
    "qw4_hc_up_mix_r16",          "qw4_hc_up_mix_ua",
    "qw4_moe_gate_up_rf_t4",      "qw4_moe_down_rf",            "qw4_moe_down_combine_rf_r1n1",
    "qw4_gdn_conv_batch",         "qw4_ple_conv_batch",         "qw4_kv_append_batch",
    // M5 (same order as the enumerators)
    "qw4_bf16_gemv_rf_r16_s1",    "qw4_bf16_gemv_rf_r4_s1",     "qw4_bf16_gemv_rf_r16_tgx",
    "qw4_head_screen_fp8_batch_c1", "qw4_head_screen_fp8_batch_c2", "qw4_head_screen_fp8_batch_c4",
    "qw4_head_screen_collect_batch", "qw4_head_screen_compact_batch",
    "qw4_head_gather_batch",      "qw4_head_argmax_batch",
    "qw4_head_quantize_q4_g64",
    "qw4_head_q4_argmax_stage1_c1", "qw4_head_q4_argmax_stage1_c2", "qw4_head_q4_argmax_stage1_c4",
    "qw4_head_q4_argmax_stage2",
    "qw4_rmsnorm_rope64",
    "qw4_qsa_compress_batch",     "qw4_qsa_tail_commit_batch",  "qw4_qsa_tail_commit_all",
    "qw4_gdn_replay_all",         "qw4_ring_commit_all",
    // P6 Phase B (same order as the enumerators)
    "qw4_hc_mix_tap",
    "qw4_hc_up_mix_r1_tap",       "qw4_hc_up_mix_r4_tap",       "qw4_hc_up_mix_r8_tap",
    "qw4_hc_up_mix_r16_tap",      "qw4_hc_up_mix_ua_tap",
    "qw4_head_quantize_q4_g64_plain8",
    "qw4_head_q4_gemv_c1",        "qw4_head_q4_gemv_c2",        "qw4_head_q4_gemv_c4",
    "qw4_logits_top16_stage1",    "qw4_logits_top16_stage2",
    // P6 Phase C (same order as the enumerators)
    "qw4_dq_moe_plan",
    "qw4_dq_moe_gate_up_i8",      "qw4_dq_moe_gate_up_i4",      "qw4_dq_moe_gate_up_i2",
    "qw4_dq_moe_down_i8",         "qw4_dq_moe_down_i4",         "qw4_dq_moe_down_i2",
    "qw4_dq_head_quantize_q4_g64_i8",
    // ---- Stage E-3 ----
    "qw4_rmsnorm_gated_wht128",
    "qw4_swiglu_wht128",
    // ---- Stage E-4 ----
    "qw4_dq_moe_down_combine_i8",
    "qw4_dq_moe_down_combine_i4",
    // ---- P6 Phase F ----
    "qw4_dq_moe_down_combine_r1_i8",
    "qw4_dq_moe_down_combine_r1_i4",
    "qw4_dq_head_q4_err_i8",
    "qw4_dq_head_screen_q4_c1",
    "qw4_dq_head_screen_q4_c2",
    "qw4_dq_head_screen_q4_c4",
    "qw4_dq_head_gather_i8",
    // ---- Phase H ----
    "qw4_dq_lm_head_argmax_i8",
    "qw4_dq_lm_head_argmax_stage2",
    "qw4_gdn_recurrent_gates",
    "qw4_gdn_recurrent_batch_gates",
    "qw4_attn_decode_wht128",
    "qw4_attn_merge_wht128",
    // ---- Phase I ----
    "qw4_gdn_conv_recurrent_gates",
    "qw4_gdn_conv_recurrent_batch_gates",
    "qw4_rmsnorm_wht128",
    "qw4_head_q4_top16_stage1_c1",
    "qw4_head_q4_top16_stage1_c2",
    "qw4_head_q4_top16_stage1_c4",
    "qw4_head_quantize_q2_bf16",
    "qw4_head_quantize_q2_dq_i8",
    "qw4_head_q2_argmax_stage1_c1",
    "qw4_head_q2_argmax_stage1_c2",
    "qw4_head_q2_argmax_stage1_c4",
    // ---- Phase J ----
    "qw4_hc_mix_wht128",
    "qw4_hc_mix_tap_wht128",
    // ---- Phase K ----
    "qw4_rmsnorm_v8",
    "qw4_hc_down_inj_gemv_r4",
    "qw4_hc_down_inj_gemv_r8",
    // ---- Phase M ----
    "qw4_hc_down_inj_gemv_p6m_r1_s1",
    "qw4_hc_down_inj_gemv_p6m_r1_s4",
    "qw4_hc_down_inj_gemv_p6m_r2_s4",
    "qw4_hc_up_mix_p6m_r8",
    "qw4_hc_up_mix_p6m_r8_tap",
    "qw4_head_q4_shortlist_build",
    "qw4_head_q4_shortlist_argmax_stage1_c1",
    "qw4_head_q4_shortlist_argmax_stage1_c2",
    "qw4_head_q4_shortlist_argmax_stage1_c4",
    "qw4_dq_lm_head_argmax_i8_p6m_r1",
    "qw4_dq_lm_head_argmax_i8_p6m_r2",
    "qw4_dq_lm_head_argmax_i8_p6m_r4",
    "qw4_dq_lm_head_argmax_i8_p6m_r6",
    "qw4_dq_lm_head_argmax_i8_p6m_r8",
    "qw4_dq_moe_down_combine_p6m_i8",
    "qw4_dq_moe_down_combine_p6m_i4",
    // ---- Phase N ----
    "qw4_head_quantize_q1_g64_bf16",
    "qw4_dq_head_quantize_q1_g64",
    "qw4_head_q1_prep_x",
    "qw4_head_q1_top2_stage1_c1_b128",
    "qw4_head_q1_top2_stage1_c2_b128",
    "qw4_head_q1_top2_stage1_c4_b128",
    "qw4_head_q1_topk_stage1_c1_b256",
    "qw4_head_q1_topk_stage1_c2_b256",
    "qw4_head_q1_topk_stage1_c4_b256",
    "qw4_head_q4_rerank_stage2_c1_s1",
    "qw4_head_q4_rerank_stage2_c2_s1",
    "qw4_head_q4_rerank_stage2_c4_s1",
    "qw4_mtp_fc_hc_write_r1",
    "qw4_mtp_fc_hc_write_r1n2",
    "qw4_router_gemm_bf16_p6n",
};
constexpr bool kernel_name_is(Kernel k, const char* s) {
    const char* n = kKernelNames[static_cast<size_t>(k)];
    if (n == nullptr) return false;
    for (; *n != '\0' && *s != '\0'; ++n, ++s) {
        if (*n != *s) return false;
    }
    return *n == *s;
}
static_assert(kernel_name_is(Kernel::KvAppendBatch, "qw4_kv_append_batch") &&
                  kernel_name_is(Kernel::Bf16GemvRfR16S1, "qw4_bf16_gemv_rf_r16_s1") &&
                  kernel_name_is(Kernel::Bf16GemvRfR16Tgx, "qw4_bf16_gemv_rf_r16_tgx") &&
                  kernel_name_is(Kernel::HeadScreenFp8BatchC4, "qw4_head_screen_fp8_batch_c4") &&
                  kernel_name_is(Kernel::HeadArgmaxBatch, "qw4_head_argmax_batch") &&
                  kernel_name_is(Kernel::HeadQ4ArgmaxStage2, "qw4_head_q4_argmax_stage2") &&
                  kernel_name_is(Kernel::RmsNormRope64, "qw4_rmsnorm_rope64") &&
                  kernel_name_is(Kernel::QsaTailCommitAll, "qw4_qsa_tail_commit_all") &&
                  kernel_name_is(Kernel::RingCommitAll, "qw4_ring_commit_all") &&
                  kernel_name_is(Kernel::HcMixTap, "qw4_hc_mix_tap") &&
                  kernel_name_is(Kernel::HcUpMixUaTap, "qw4_hc_up_mix_ua_tap") &&
                  kernel_name_is(Kernel::LogitsTop16Stage2, "qw4_logits_top16_stage2") &&
                  kernel_name_is(Kernel::DqMoePlan, "qw4_dq_moe_plan") &&
                  kernel_name_is(Kernel::DqMoeGateUpI2, "qw4_dq_moe_gate_up_i2") &&
                  kernel_name_is(Kernel::DqMoeDownI2, "qw4_dq_moe_down_i2") &&
                  kernel_name_is(Kernel::DqHeadQuantizeQ4G64I8, "qw4_dq_head_quantize_q4_g64_i8") &&
                  kernel_name_is(Kernel::DqMoeDownCombineR1I8, "qw4_dq_moe_down_combine_r1_i8") &&
                  kernel_name_is(Kernel::DqHeadGatherI8, "qw4_dq_head_gather_i8") &&
                  kernel_name_is(Kernel::DqLmHeadArgmaxI8, "qw4_dq_lm_head_argmax_i8") &&
                  kernel_name_is(Kernel::DqLmHeadArgmaxStage2, "qw4_dq_lm_head_argmax_stage2") &&
                  kernel_name_is(Kernel::GdnRecurrentGates, "qw4_gdn_recurrent_gates") &&
                  kernel_name_is(Kernel::GdnRecurrentBatchGates, "qw4_gdn_recurrent_batch_gates") &&
                  kernel_name_is(Kernel::AttnDecodeWht128, "qw4_attn_decode_wht128") &&
                  kernel_name_is(Kernel::AttnMergeWht128, "qw4_attn_merge_wht128") &&
                  kernel_name_is(Kernel::GdnConvRecurrentGates, "qw4_gdn_conv_recurrent_gates") &&
                  kernel_name_is(Kernel::HeadQ2ArgmaxStage1C4, "qw4_head_q2_argmax_stage1_c4") &&
                  kernel_name_is(Kernel::HcMixWht128, "qw4_hc_mix_wht128") &&
                  kernel_name_is(Kernel::HcMixTapWht128, "qw4_hc_mix_tap_wht128") &&
                  kernel_name_is(Kernel::RmsNormV8, "qw4_rmsnorm_v8") &&
                  kernel_name_is(Kernel::HcDownInjGemvR4, "qw4_hc_down_inj_gemv_r4") &&
                  kernel_name_is(Kernel::HcDownInjGemvR8, "qw4_hc_down_inj_gemv_r8") &&
                  kernel_name_is(Kernel::DqMoeDownCombineP6mI4, "qw4_dq_moe_down_combine_p6m_i4") &&
                  kernel_name_is(Kernel::HeadQuantizeQ1G64Bf16, "qw4_head_quantize_q1_g64_bf16") &&
                  kernel_name_is(Kernel::HeadQ1PrepX, "qw4_head_q1_prep_x") &&
                  kernel_name_is(Kernel::HeadQ1Top2Stage1C4, "qw4_head_q1_top2_stage1_c4_b128") &&
                  kernel_name_is(Kernel::HeadQ1Top1Stage1C4, "qw4_head_q1_topk_stage1_c4_b256") &&
                  kernel_name_is(Kernel::HeadQ4RerankStage2C4S1, "qw4_head_q4_rerank_stage2_c4_s1") &&
                  kernel_name_is(Kernel::MtpFcHcWriteR1N2, "qw4_mtp_fc_hc_write_r1n2") &&
                  kernel_name_is(Kernel::RouterGemmBf16P6n, "qw4_router_gemm_bf16_p6n"),
              "M5 / P6 / P6h..P6n kernel enumerators must stay appended in kKernelNames order");

// Every Kernel enumerator has a name (a short initializer list would leave trailing nullptrs).
constexpr bool kernel_names_complete() {
    for (const char* n : kKernelNames) {
        if (n == nullptr) return false;
    }
    return true;
}
static_assert(kernel_names_complete(), "kKernelNames must name every Kernel enumerator");

// ---------------------------------------------------------------------------------------------------------
// M3 decode-optimisation switches (AGENTS.md §7 rollback flags). `init()` reads the env flags once; tests and
// benchmarks flip them at runtime (`set_opts`) for within-process paired ABBA against the M2 baseline.
//   DYNAMO_NO_QW4_ROOFLINE_GEMV=1  -> M2 qw4_bf16_gemv            (roofline GEMV is bit-identical to it)
//   DYNAMO_NO_QW4_ROOFLINE_MOE=1   -> M2 union / gate_up / down / combine (roofline MoE is bit-identical)
//   DYNAMO_NO_QW4_PARALLEL_QSA=1   -> M2 qw4_qsa_score / qw4_qsa_topk (parallel index is bit-identical)
//   DYNAMO_NO_QW4_SPLIT_KV=1       -> M2 qw4_attn_decode           (split-KV: different but fixed FP32 order)
//   DYNAMO_NO_QW4_HEAD_SCREEN=1    -> full BF16 lm_head GEMV + qw4_argmax in head_screen_argmax()
// M4 (each bit-identical to the M3 path it replaces; =1 restores the exact M3 dispatch sequence):
//   DYNAMO_NO_QW4_M4_SMALL_N=1     -> M3 R = 1 GEMV variant selection (no 4-simdgroup small-N / wide-N NR change)
//   DYNAMO_NO_QW4_M4_MOE_2D=1      -> M3 MoE: rf gate_up RMAX = 8 / 16 + 1D down_combine for R >= 2
//   DYNAMO_NO_QW4_M4_HC_FUSE=1     -> M3 hc_read: rmsnorm | GEMV d, inj_raw | lowrank_act | GEMV u | hc_mix
// M5 (each 0-bit identical to the M4 path it replaces; =1 restores the exact M4 dispatch sequence):
//   DYNAMO_NO_QW4_M5_GEMV_2D=1        -> M4 host loop of <= 16-row roofline GEMV dispatches (no 2D row tiles,
//                                        no tiny-N r4_s1 tiles, r16 instead of the threadgroup-staged r16_tgx)
//   DYNAMO_NO_QW4_M5_BATCH_SCREEN=1   -> head_screen_argmax_batch = R x per-row head_screen_argmax
//   DYNAMO_NO_QW4_M5_Q4_DRAFT=1       -> engine switch: never use the approximate Q4-g64 MTP draft head (the
//                                        head_q4_* API itself has no exact fallback without the BF16 lm_head)
//   DYNAMO_NO_QW4_M5_FUSE_NORM_ROPE=1 -> rmsnorm_rope64 = rmsnorm | barrier | rope64 (in place on y)
//   DYNAMO_NO_QW4_M5_REPLAY_ALL=1     -> gdn_replay_all / ring_commit_all / qsa_tail_commit_all = per-layer calls
//   (no M5 flag) qsa_topk rows > 8 on the parallel select: reverted only by DYNAMO_NO_QW4_PARALLEL_QSA=1, which
//   sends every row count to the serial qw4_qsa_topk (selection is 0-bit identical either way).
// ---------------------------------------------------------------------------------------------------------
struct Qwen4KernelOpts {
    bool roofline_gemv = true;
    bool roofline_moe  = true;
    bool parallel_qsa  = true;
    bool split_kv      = true;
    bool head_screen   = true;
    bool m4_small_n    = true;
    bool m4_moe_2d     = true;
    bool m4_hc_fuse    = true;
    bool m5_gemv_2d        = true;
    bool m5_batch_screen   = true;
    bool m5_q4_draft       = true;
    bool m5_fuse_norm_rope = true;
    bool m5_replay_all     = true;
    bool p6c_dq_moe_direct128 = true;  // !DYNAMO_NO_P6C_DQ_MOE_DIRECT128
    bool p6f_moe_dc_r1        = true;  // !DYNAMO_NO_P6F_MOE_DC_R1
    // Kernel kill-switch (!DYNAMO_NO_P6F_DQ_HEAD_SCREEN) for direct dq_head_screen_argmax calls; Qwen4Engine
    // defaults Q4-g64 HeadScreen OFF and enables it only with opt-in DYNAMO_P6F_DQ_HEAD_SCREEN=1.
    bool p6f_dq_head_screen   = true;
    // head_screen_argmax_batch routing (every route is 0-bit identical; see the M5 table in qwen4_kernels.mm):
    // R < lo -> 1-row head_screen_argmax, lo <= R <= hi -> batched screen, R > hi -> full BF16 lm_head + argmax.
    // The batched screen is ALU-bound beyond R = 3 (loses to BF16 at R >= 4 even with every row screened), and any
    // fallback row adds a full BF16 W pass, so a model with a high per-row fallback rate should lower _hi.
    // Tests widen it to [1, 16] to exercise the batched kernels at every R.
    uint32_t m5_batch_screen_lo = 2;
    uint32_t m5_batch_screen_hi = 3;
    bool     p6h_decode_fuse    = true;  // !DYNAMO_NO_P6H_DECODE_FUSE
    bool     p6h_dq_nax_opt     = true;  // !DYNAMO_NO_P6H_DQ_NAX_OPT
    bool     p6h_dq_moe_zcg     = false; // DYNAMO_P6H_DQ_MOE_ZCG=1 opt-in (16 KiB 2-TG/core wins +25% at 4K)
    bool     p6j_dq_moe_prefill = true;  // !DYNAMO_NO_P6J_DQ_MOE_PREFILL (BM=32xBN=128 MoE down)
    bool     p6k_decode_fuse    = true;  // !DYNAMO_NO_P6K_DECODE_FUSE (Phase K decode fusions, each 0-bit exact)
    bool     p6k_dq_moe_zcg16   = true;  // !DYNAMO_NO_P6K_DQ_MOE_ZCG16 (BM=16xBN=128 zero-copy gather gate_up)
    bool     p6m_hc_opt         = true;  // !DYNAMO_NO_P6M_HC_OPT (p6m down_inj + R=5..8 TG-cached up_mix)
    bool     p6m_lm_argmax_r8   = true;  // !DYNAMO_NO_P6M_LM_ARGMAX_R8 (single-pass 128T argmax R=1..8)
    bool     p6m_moe_verify_opt = true;  // !DYNAMO_NO_P6M_MOE_VERIFY_OPT (plan-free 68B TG down_combine_p6m)
    bool     p6m_moe_nax_down   = true;  // !DYNAMO_NO_P6M_MOE_NAX_DOWN (float4-hoisted bm32_bn128 down)
    // P6o (each 0-bit identical to the path it replaces; the P6O pipelines resolve OPTIONALLY: a miss keeps the old path).
    //   p6o_moe_scan       : !DYNAMO_NO_P6O_MOE_SCAN         -> dq_moe_nax: parallel qw4_dq_moe_nax_{scan,bucket}_p6o
    //                        (P6K gate_up route only, n_experts <= 1024) instead of the 1-thread scan_p6k + bucket
    //   p6o_lm_head_argmax : !DYNAMO_NO_P6O_LM_HEAD_ARGMAX   -> dq_lm_head_argmax R = 5..8: exact-R p6o_r{5,6,7,8}
    //                        (alias DYNAMO_NO_P6O_LM_ARGMAX)    instead of the predicated p6m_r6 / p6m_r8 bodies
    //   p6o_moe_gu_wht     : !DYNAMO_NO_P6O_MOE_GU_WHT       -> INT8 R = 1 routed gate_up: ONE qw4_dq_moe_gu_wht128_p6o_i8
    //                        dispatch instead of gu_nowht_q1_i8 | barrier | moe_wht128 (engine-dispatched)
    //   p6o_hc_decode      : !DYNAMO_NO_P6O_HC_DECODE        -> rows-exact HcRead / GDN-out decode kernels, R = 1..8
    //                        (HcRead routes also need p6m_hc_opt): exact-R load-unrolled qw4_hc_down_inj_gemv_p6o_r<R>
    //                        (with inject it replaces 2 bf16_gemv at R = 1 / the p6m row tiles at R = 2..8; without
    //                        inject the W_dn bf16_gemv), butterfly-epilogue qw4_hc_up_mix_p6o_r<R>{,_tap} (hc = 4,
    //                        rank = 256) and qw4_rmsnorm_gated_wht128_p6o (rows <= 8, 2 heads / threadgroup)
    bool     p6o_moe_scan       = true;
    bool     p6o_lm_head_argmax = true;
    bool     p6o_moe_gu_wht     = true;
    bool     p6o_hc_decode      = true;
    // P6p (0-bit identical to the split-KV / QSA score paths they replace; rollback DYNAMO_NO_P6P_ATTN_DECODE=1):
    //   p6p_attn_decode : dense multi-row KV-sharing attn_split, sparse group-amortized + row-inner swizzled
    //                     attn_split, uniform max_splits tuning, and vectorized multi-row qw4_qsa_score_p6p.
    bool     p6p_attn_decode    = true;
    // P6p MoE NAX prefill (0-bit identical; rollback DYNAMO_NO_P6P_MOE_NAX=1; pipelines resolve OPTIONALLY, a miss
    // keeps the old kernel). Both use a raw fp16 / bf16 [KG][128] scale table staged by one coalesced block load
    // per (tile, pass) with the format as a template parameter:
    //   p6p_moe_nax : dq_moe_nax gate_up runs qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4} (p0-only, compile-time
    //                 KG = 16 at d_model = 2048; P6K BM 16 route only) instead of qw4_dq_moe_nax_gate_up_gather_bm16_*,
    //                 and the routed down runs qw4_dq_moe_nax_down_bm32_bn128_p6p_{i8,i4} (compile-time KG = 4 at
    //                 d_ff = 512; P6M down route only) instead of qw4_dq_moe_nax_down_p6m_bm32_bn128_{i8,i4}.
    bool     p6p_moe_nax        = true;
    // P6q routed MoE NAX (pipelines resolve OPTIONALLY in init_dq_nax; a miss keeps the P6P / production route):
    //   p6q_a8_moe_nax : !DYNAMO_NO_P6Q_A8_MOE_NAX -> dq_moe_nax with DqMoeNaxArgs::a8 (caller opt-in) runs the native
    //                    A8 kernels qw4_dq_moe_nax_gate_up_gather_bm16_a8_{i8,i4} (int8 x_q / x_sx -> int8 hs_q / hs_sx)
    //                    + qw4_dq_moe_nax_down_bm32_bn128_a8_{i8,i4}. LOSSY: rel L2 ~1.24e-2 vs BF16 NAX on Gaussian
    //                    (WHT-like) x~ — does NOT meet the < 1e-2 target; do not enable in the engine by default.
    //                    Off / unavailable => the BF16 route on DqMoeNaxArgs::xt (bit-identical to a8 = false).
    //   (P6q fast-verify R = 5..16 MoE was a measured loser vs moe_str and is not shipped; see the shader header.)
    bool     p6q_a8_moe_nax     = true;
    // P6r (pipelines resolve OPTIONALLY; a miss keeps the previous route, which is also what each rollback selects):
    //   p6r_a8_moe_v2  : !DYNAMO_NO_P6R_A8_MOE_V2 -> the A8 dq_moe_nax gate_up runs the single-K-pass
    //                    qw4_dq_moe_nax_gate_up_gather_bm{16,32}_a8v2_{i8,i4} (hs_q / hs_sx / y 0-bit == P6Q: same
    //                    epilogue chain, exact int32 K-groups). Accuracy is P6Q's (~1.24e-2 vs BF16 on Gaussian x~:
    //                    the floor of two per-128 int8 stages, see the shader header) — still opt-in for the engine.
    //   p6r_a8_gu_bm   : V2 gate_up tile rows: 0 = auto (BM 32 when n_assign >= 32 x n_experts, else BM 16), 16 | 32
    //                    forced (ABBA knob). BM 32 runs scan_p6k with DQ_MODE_NO_P6K_OPT (BM 32 gate_up tiles).
    //   p6r_sh_a8      : !DYNAMO_NO_P6R_SH_A8 -> dq_shared_nax(a8 = true) takes the A8 route (else BF16 x~ route).
    //   p6r_moe_i2_opt : !DYNAMO_NO_P6R_MOE_I2_OPT -> INT2 stream MoE: dq_moe_gate_up_p6r_i2 (qw4_dq_moe_gu_p6r_i2*) and
    //                    dq_moe_down_combine(bits = 2) (qw4_dq_moe_dc_p6r_i2*), 0-bit == the INT2 R = 1 chain.
    //   p6r_gu_i2_nro  : output rows per LG-lane slot of qw4_dq_moe_gu_p6r_i2 (2 = default, 1 = the gu_p6p twin).
    //   p6r_dc_i2_nrd  : output rows per LG-lane slot of qw4_dq_moe_dc_p6r_i2* (1 = default, 2 = `_n2`).
    bool     p6r_a8_moe_v2      = true;
    uint32_t p6r_a8_gu_bm       = 0;
    bool     p6r_sh_a8          = true;
    bool     p6r_moe_i2_opt     = true;
    uint32_t p6r_gu_i2_nro      = 2;
    uint32_t p6r_dc_i2_nrd      = 1;
    // Wave 2 / Lane 2B: !DYNAMO_NO_P6R_FAST_SAMPLER -> sample_and_probs / spec_verify_mode_b take the multi-threadgroup
    // (64 vocab chunks per row) IEEE-strict route when the caller passes a big enough `scratch` (see
    // Qwen4Kernels::sampler_mtg_eligible). Off / no scratch => the 1-TG qw4_sample_and_probs / qw4_spec_verify_mode_b.
    bool     p6r_fast_sampler   = true;
    // P6R uniform-INT2 grouped NAX MoE prefill (!DYNAMO_NO_P6R_MOE_NAX_I2 -> bfloat x int2b_format on P6P BM16/BM32).
    bool     p6r_moe_nax_i2     = true;
    // P6T (OPT-IN: DYNAMO_P6T_GDN_TREE_FUSE=1 and !DYNAMO_NO_P6T_GDN_TREE_FUSE): routing hint for the engine — a tree /
    // R = 9..16 verify GDN layer may run the single-dispatch qw4_gdn_conv_recurrent_tree_p6t
    // (Qwen4Kernels::gdn_conv_recurrent_tree_ready()), 0-bit == the 4-dispatch chain. MEASURED LOSER (0.91..0.99x,
    // see gdn_conv_recurrent_tree below), hence default OFF; the wrappers themselves are not gated.
    bool     p6t_gdn_tree_fuse  = false;
    // P6U single-K-pass exact-BF16 routed-MoE gate_up (pipelines resolve OPTIONALLY in init_dq_nax; a miss keeps P6P):
    //   p6u_moe_nax_1pass : !DYNAMO_NO_P6U_MOE_NAX_1PASS -> the BF16 dq_moe_nax gate_up (P6P route, d_model <= 2048)
    //                       runs qw4_dq_moe_nax_gate_up_gather_{bm16,bm16k1,bm32}_p6u_{i8,i4} (gate + up from ONE staged
    //                       x~ K-group; hs / y 0-bit == the two-pass P6P gate_up) where it measured faster
    //                       (dq_moe_nax_p6u_gu_bm). Off => qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4}.
    //   p6u_gu_bm         : 0 = auto (= BM 16 at every size: the measured winner, gate_up 1.02x..1.08x / routed MoE
    //                       1.02x..1.05x vs P6P at T >= 1024), 16 | 17 (= BM 16, one K-group per barrier) | 32 forced
    //                       (ABBA / parity knobs; BM 32 = measured loser on gu i4, 0.78x..0.99x). BM 32 runs
    //                       scan_p6o | QW4_DQ_P6U_GU_BM32 (scan_p6k | DQ_MODE_NO_P6K_OPT without P6O) for BM 32 lists.
    bool     p6u_moe_nax_1pass  = true;
    uint32_t p6u_gu_bm          = 0;
};

// P6T qw4_gdn_conv_recurrent_tree_p6t inline params (defined in shaders/qwen4/qw4_gdn_tree_fuse.metal; layout mirrored
// here and pinned by the static_asserts below: 32-bit scalars only, 64 B).
struct Qw4GdnConvRecurrentTreeParams {
    uint32_t rows;            // R (1..16)
    uint32_t hv;
    uint32_t hk;
    uint32_t x_stride;        // elements between rows of mixed (>= C)
    uint32_t a_stride;
    uint32_t b_stride;
    uint32_t write_tape;
    uint32_t tape_row_bytes;
    uint32_t tape_mixed_off;
    uint32_t trunk_leaf;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t parent_packed[4];
};
static_assert(sizeof(Qw4GdnConvRecurrentTreeParams) == 64, "Qw4GdnConvRecurrentTreeParams ABI");
static_assert(offsetof(Qw4GdnConvRecurrentTreeParams, trunk_leaf) == 36, "Qw4GdnConvRecurrentTreeParams ABI");
static_assert(offsetof(Qw4GdnConvRecurrentTreeParams, parent_packed) == 48, "Qw4GdnConvRecurrentTreeParams ABI");

// P6T qw4_gdn_conv_gates_tree_p6t inline params (shaders/qwen4/qw4_gdn_tree_fuse.metal; 64 B).
struct Qw4GdnConvGatesTreeParams {
    uint32_t rows;
    uint32_t channels;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t hv;
    uint32_t a_stride;
    uint32_t b_stride;
    uint32_t write_tape;
    uint32_t tape_row_bytes;
    uint32_t tape_mixed_off;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t parent_packed[4];
};
static_assert(sizeof(Qw4GdnConvGatesTreeParams) == 64, "Qw4GdnConvGatesTreeParams ABI");
static_assert(offsetof(Qw4GdnConvGatesTreeParams, tape_mixed_off) == 36, "Qw4GdnConvGatesTreeParams ABI");
static_assert(offsetof(Qw4GdnConvGatesTreeParams, parent_packed) == 48, "Qw4GdnConvGatesTreeParams ABI");

inline constexpr uint32_t kQsaChunkGroups  = 4096;  // groups per qw4_qsa_select_chunk threadgroup
inline constexpr uint32_t kQsaMaxChunks    = 64;    // 64 * 4096 groups = 1,048,576 tokens
inline constexpr uint32_t kAttnMaxSplits   = 64;    // split slots per (row, head)
inline constexpr uint32_t kAttnMinChunk    = 64;    // keys per split lower bound
inline constexpr uint32_t kHeadScreenCap   = 64;    // C_cap
inline constexpr uint32_t kHeadScreenChunks = 64;   // collect threadgroups

// GDN replay-tape row size (bytes): k [Hk*128] + v [Hv*128] BF16, g + beta [Hv] F32, mixed_qkv BF16.
constexpr uint32_t gdn_tape_row_bytes(uint32_t hk, uint32_t hv) {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u + (2u * hk * 128u + hv * 128u) * 2u;
}
constexpr uint32_t gdn_tape_mixed_off(uint32_t hk, uint32_t hv) {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u;
}
static_assert(gdn_tape_row_bytes(16, 32) == 28928, "contract §4.4.1: 28,928 B/row/layer");

// ---------------------------------------------------------------------------------------------------------
// Dispatch argument structs (POD views)
// ---------------------------------------------------------------------------------------------------------

// y[r, n] = rA(W[n, :] . x[r, :]) (or FP32 when out_f32). Any row count; split into <= 8-row dispatches.
struct Bf16GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w;              // BF16 [n, k]
    BufferView y;              // BF16 | F32 [rows, y_stride]
    BufferView hc_x;           // BF16 [rows, hc_row_stride] (hc_fuse only)
    BufferView hc_inj;         // BF16 [rows, inj_stride]    (hc_fuse only)
    uint32_t   rows          = 1;
    uint32_t   n             = 0;
    uint32_t   k             = 0;
    uint32_t   x_stride      = 0;
    uint32_t   y_stride      = 0;
    bool       out_f32       = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0; // 0 => hc_count * n
    uint32_t   inj_stride    = 0; // 0 => hc_count
    // M4 fused HC low-rank activation epilogue (BF16 out, !hc_fuse; divisor hc_count in 1..8):
    //   0 none | 1 hc_down: y = rA(silu(rA(rA(dot) / hc))) | 2 hc_inj: y = 2 * rA(sigmoid(rA(rA(dot) / hc)))
    uint32_t   hc_act        = 0;
};

// Generic FP8_Block128 GEMV (W E4M3 [n, k], S F32 [n/128, k/128]). Any row count.
struct Fp8GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w;              // U8 [n, k]
    BufferView scale;          // F32 [n/128, k/128]
    BufferView y;              // BF16 | F32
    uint32_t   rows     = 1;
    uint32_t   n        = 0;
    uint32_t   k        = 0;
    uint32_t   x_stride = 0;
    uint32_t   y_stride = 0;
    bool       out_f32  = false;
};

struct MoeRouteArgs {
    BufferView logits;         // BF16 [rows, logit_stride] = rA(W_gate . x)
    BufferView ids;            // I32 [rows, top_k]  (selection order: value desc, id asc)
    BufferView weights;        // BF16 [rows, top_k] = rA(v / sum v)
    BufferView probs;          // F32 [rows, n_experts] (full softmax)
    uint32_t   rows         = 1;
    uint32_t   n_experts    = 256;
    uint32_t   top_k        = 8;
    uint32_t   logit_stride = 0;
};

struct MoeUnionArgs {
    BufferView ids;            // I32 [rows, top_k]
    BufferView union_ids;      // I32 [rows * top_k] ascending, -1 padded
    BufferView union_count;    // U32 [1]
    uint32_t   rows      = 1;
    uint32_t   top_k     = 8;
    uint32_t   n_experts = 256;
};

struct MoeExpertWeights {
    BufferView w_gate;         // U8 [E, I, D]
    BufferView s_gate;         // F32 [E, I/128, D/128]
    BufferView w_up;           // U8 [E, I, D]
    BufferView s_up;           // F32 [E, I/128, D/128]
    BufferView w_down;         // U8 [E, D, I]
    BufferView s_down;         // F32 [E, D/128, I/128]
    uint32_t   n_experts = 256;
    uint32_t   d_model   = 2048;
    uint32_t   d_ff      = 512;
};

struct MoeGateUpArgs {
    BufferView       x;           // BF16 [rows, x_stride]
    BufferView       ids;         // I32 [rows, top_k]
    BufferView       union_ids;   // I32 [rows * top_k]
    BufferView       union_count; // U32 [1]
    BufferView       h;           // BF16 [rows, top_k, d_ff]
    MoeExpertWeights ew;
    uint32_t         rows     = 1;
    uint32_t         top_k    = 8;
    uint32_t         x_stride = 0;
};

struct MoeDownArgs {
    BufferView       h;           // BF16 [rows, top_k, d_ff]
    BufferView       ids;
    BufferView       weights;     // BF16 [rows, top_k]
    BufferView       union_ids;
    BufferView       union_count;
    BufferView       y;           // BF16 [rows, top_k, d_model]
    MoeExpertWeights ew;
    uint32_t         rows  = 1;
    uint32_t         top_k = 8;
};

struct SwigluArgs {
    BufferView g, u, h;           // BF16
    uint32_t   rows     = 1;
    uint32_t   n        = 0;
    uint32_t   g_stride = 0;
    uint32_t   u_stride = 0;
    uint32_t   h_stride = 0;
};

struct MoeCombineArgs {
    BufferView y_experts;         // BF16 [rows, top_k, d_model]
    BufferView ids;               // I32 [rows, top_k]
    BufferView shared;            // BF16 [rows, shared_stride] (has_shared)
    BufferView shared_gate;       // BF16 [rows, gate_stride]   (has_shared) = rA(w_sgate . x)
    BufferView out;               // BF16 [rows, out_stride]
    BufferView hc_x;              // BF16 [rows, hc_row_stride] (hc_fuse)
    BufferView hc_inj;            // BF16 [rows, inj_stride]    (hc_fuse)
    uint32_t   rows          = 1;
    uint32_t   top_k         = 8;
    uint32_t   d_model       = 2048;
    uint32_t   shared_stride = 0;
    uint32_t   gate_stride   = 1;
    uint32_t   out_stride    = 0;
    bool       has_shared    = true;
    bool       hf_bitwise    = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0;
    uint32_t   inj_stride    = 0;
};

// Full sparse-MoE block for <= 8 rows: router GEMV -> route -> union -> experts -> shared expert -> combine.
struct MoeLayerArgs {
    BufferView       x;               // BF16 [rows, d_model]
    BufferView       w_router;        // BF16 [E, D]
    MoeExpertWeights experts;
    BufferView       w_sh_gate;       // BF16 [I_s, D]
    BufferView       w_sh_up;         // BF16 [I_s, D]
    BufferView       w_sh_down;       // BF16 [D, I_s]
    BufferView       w_sh_gate_scalar;// BF16 [1, D] (shared_expert_gate)
    uint32_t         shared_ff = 512;
    // scratch
    BufferView logits;      // BF16 [rows, E]
    BufferView ids;         // I32 [rows, k]
    BufferView weights;     // BF16 [rows, k]
    BufferView probs;       // F32 [rows, E]
    BufferView union_ids;   // I32 [rows * k]
    BufferView union_count; // U32 [1]
    BufferView h;           // BF16 [rows, k, I]
    BufferView y_experts;   // BF16 [rows, k, D]
    BufferView sh_g;        // BF16 [rows, I_s]
    BufferView sh_u;        // BF16 [rows, I_s]
    BufferView sh_h;        // BF16 [rows, I_s]
    BufferView sh_out;      // BF16 [rows, D]
    BufferView sh_gate;     // BF16 [rows]
    // output
    BufferView out;         // BF16 [rows, D]
    BufferView hc_x;        // BF16 [rows, hc * D] (hc_fuse)
    BufferView hc_inj;      // BF16 [rows, hc]     (hc_fuse)
    uint32_t   rows       = 1;
    uint32_t   top_k      = 8;
    bool       hf_bitwise = false;
    bool       hc_fuse    = false;
    uint32_t   hc_count   = 4;
};

struct RmsNormArgs {
    BufferView x, w, y;            // BF16
    uint32_t   rows         = 1;
    uint32_t   n_seg        = 1;
    uint32_t   seg_len      = 0;
    uint32_t   x_row_stride = 0;   // 0 => n_seg * x_seg_stride
    uint32_t   x_seg_stride = 0;   // 0 => seg_len
    uint32_t   y_row_stride = 0;
    uint32_t   y_seg_stride = 0;
    uint32_t   w_len        = 0;   // 0 => seg_len
    bool       add_one      = true;
    float      eps          = kRmsEps;
};

struct GatedNormArgs {
    BufferView x, z, w, y;         // BF16 x/z/y [rows, heads * dim], w [dim]
    uint32_t   rows         = 1;
    uint32_t   heads        = 32;
    uint32_t   dim          = 128;
    uint32_t   x_row_stride = 0;
    uint32_t   z_row_stride = 0;
    uint32_t   y_row_stride = 0;
    float      eps          = kRmsEps;
};

// HcRead (contract §3.2) or the final mixer (has_inj = false).
struct HcReadArgs {
    BufferView x;          // BF16 [rows, hc * D] streams
    BufferView w_norm;     // BF16 [hc * D] (1 + w, grouped per stream)
    BufferView w_down;     // BF16 [rank, hc * D]
    BufferView w_up;       // BF16 [hc * D, rank]
    BufferView w_inj;      // BF16 [hc, hc * D] (has_inj)
    BufferView normed;     // scratch BF16 [rows, hc * D]
    BufferView d;          // scratch BF16 [rows, rank]
    BufferView a;          // scratch BF16 [rows, rank]
    BufferView u;          // scratch BF16 [rows, hc * D]
    BufferView inj_raw;    // scratch BF16 [rows, hc] (has_inj)
    BufferView x_in;       // out BF16 [rows, D]
    BufferView inj;        // out BF16 [rows, hc] (has_inj)
    uint32_t   rows     = 1;
    uint32_t   d_model  = 2048;
    uint32_t   hc_count = 4;
    uint32_t   rank     = 256;
    float      eps      = kRmsEps;
    bool       has_inj  = true;
    // P6 AttnNext tap epilogue: when valid, x_in rows are also stored to tap [rows, tap_stride] (BF16, same bits)
    // by the *_tap variant of the final HcRead stage.
    BufferView tap;
    uint32_t   tap_stride = 0;
};

// M4 fused HcRead tail (qw4_hc_up_mix): x_in = hc_mix(N, rA(W_up . a)) without the u round trip.
// Bit-identical to bf16_gemv(w_up, a -> u) + hc_mix(normed, u -> x_in). Any row count (<= 16-row dispatches).
struct HcUpMixArgs {
    BufferView a;          // BF16 [rows, a_stride] activated low-rank vector
    BufferView w_up;       // BF16 [hc * D, rank]
    BufferView normed;     // BF16 [rows, n_row_stride] hc_norm(X)
    BufferView x_in;       // out BF16 [rows, out_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   rank         = 256;  // % 8 == 0
    uint32_t   a_stride     = 0;    // 0 => rank
    uint32_t   n_row_stride = 0;    // 0 => hc * D
    uint32_t   out_stride   = 0;    // 0 => D
    BufferView tap;                 // P6: optional tap copy of x_in [rows, tap_stride]
    uint32_t   tap_stride   = 0;
};

// qw4_hc_lowrank_act standalone (M3 hc_read stage 3): a = rA(silu(rA(d / hc))), inj = 2 rA(sigmoid(rA(raw / hc))).
struct HcLowrankActArgs {
    BufferView d;          // BF16 [rows, d_stride]
    BufferView a;          // BF16 [rows, a_stride]
    BufferView inj_raw;    // BF16 [rows, inj_in_stride]  (has_inj)
    BufferView inj;        // BF16 [rows, inj_out_stride] (has_inj)
    uint32_t   rows           = 1;
    uint32_t   rank           = 256;
    uint32_t   hc_count       = 4;
    uint32_t   d_stride       = 0;  // 0 => rank
    uint32_t   a_stride       = 0;  // 0 => rank
    uint32_t   inj_in_stride  = 0;  // 0 => hc_count
    uint32_t   inj_out_stride = 0;  // 0 => hc_count
    bool       has_inj        = true;
};

// qw4_hc_mix standalone (M3 hc_read stage 5): x_in = rA((sum_s rA(rA(sigmoid(u_s)) * N_s)) / hc).
struct HcMixArgs {
    BufferView normed;     // BF16 [rows, n_row_stride]
    BufferView u;          // BF16 [rows, u_row_stride]
    BufferView x_in;       // BF16 [rows, out_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   n_row_stride = 0;    // 0 => hc * D
    uint32_t   u_row_stride = 0;    // 0 => hc * D
    uint32_t   out_stride   = 0;    // 0 => D
    BufferView tap;                 // P6: optional tap copy of x_in [rows, tap_stride]
    uint32_t   tap_stride   = 0;
};

// Phase J: IEEE-strict fused qw4_hc_mix(_tap)_wht128 (0-bit == qw4_hc_mix + dyn_dq_wht128_rows on contiguous views).
struct HcMixWhtArgs {
    BufferView normed;     // BF16 [rows, hc_count * d_model]
    BufferView u;          // BF16 [rows, hc_count * d_model]
    BufferView sign_bits;  // U32 [d_model / 32] (sign_mode == 1)
    BufferView x_in;       // BF16 [rows, d_model]
    BufferView xt;         // F32 | BF16 [rows, d_model]
    BufferView tap;        // optional BF16 [rows, tap_stride]
    uint32_t   rows       = 1;
    uint32_t   d_model    = 2048;  // % 128 == 0
    uint32_t   hc_count   = 4;
    uint32_t   sign_mode  = 2;
    uint64_t   seed       = 0;
    bool       out_bf16   = false;
    uint32_t   tap_stride = 0;     // 0 => d_model; must be >= d_model and % 4 == 0 when tap valid
};

struct HcWriteArgs {
    BufferView x;          // BF16 [rows, x_row_stride] in/out
    BufferView y;          // BF16 [rows, y_stride]
    BufferView inj;        // BF16 [rows, inj_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   x_row_stride = 0;
    uint32_t   y_stride     = 0;
    uint32_t   inj_stride   = 0;
};

struct EmbedArgs {
    BufferView ids;        // I32 [rows]
    BufferView embed;      // BF16 [vocab, D]
    BufferView x;          // BF16 [rows, x_row_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   vocab        = 0;
    uint32_t   x_row_stride = 0;
};

struct RopeArgs {
    BufferView x;          // BF16
    BufferView positions;  // I32 [3, pos_stride] (T, H, W)
    BufferView inv_freq;   // F32 [32]
    BufferView y;          // BF16 (may equal x)
    uint32_t   rows          = 1;
    uint32_t   heads         = 1;
    uint32_t   head_dim      = 256;
    uint32_t   x_row_stride  = 0;
    uint32_t   x_head_stride = 0;
    uint32_t   y_row_stride  = 0;
    uint32_t   y_head_stride = 0;
    uint32_t   pos_stride    = 0;  // 0 => rows
    uint32_t   sec_h         = 11;
    uint32_t   sec_w         = 10;
};

struct GdnConvArgs {
    BufferView mixed;      // BF16 [rows, x_stride] pre-conv
    BufferView state_in;   // BF16 [3, C]
    BufferView w;          // BF16 [C, 4] (checkpoint [C, 1, 4])
    BufferView y;          // BF16 [rows, y_stride]
    BufferView state_out;  // BF16 [3, C] (!= state_in)
    BufferView tape;       // U8 [rows - 1, tape_row_bytes] (write_tape)
    uint32_t   rows           = 1;
    uint32_t   channels       = 8192;
    uint32_t   x_stride       = 0;
    uint32_t   y_stride       = 0;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
    uint32_t   tape_mixed_off = 0;
};

struct RingCommitArgs {
    BufferView old_state;  // BF16 [lags, C]
    BufferView rows;       // U8 source rows
    BufferView new_state;  // BF16 [lags, C] (!= old_state)
    uint32_t   lags          = 3;
    uint32_t   channels      = 8192;
    uint32_t   accepted      = 1;
    uint32_t   src_row_bytes = 0;
    uint32_t   src_off_bytes = 0;
};

struct GdnGatesArgs {
    BufferView a, b;           // BF16 [rows, *_stride]
    BufferView a_log, dt_bias; // BF16 [hv]
    BufferView beta, g;        // F32 [rows, hv]
    uint32_t   rows     = 1;
    uint32_t   hv       = 32;
    uint32_t   a_stride = 0;
    uint32_t   b_stride = 0;
};

struct GdnRecurrentArgs {
    BufferView qkv;        // BF16 [rows, qkv_stride] post-conv (q | k | v)
    BufferView beta, g;    // F32 [rows, hv]
    BufferView state_in;   // F32 [hv, 128, 128]
    BufferView state_out;  // F32 [hv, 128, 128] (may alias state_in: each thread owns its own entries)
    BufferView out;        // BF16 [rows, hv, 128] (write_out)
    BufferView tape;       // U8 [rows - 1, tape_row_bytes] (write_tape)
    uint32_t   rows           = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   qkv_stride     = 0;  // 0 => 2*hk*128 + hv*128
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;  // 0 => gdn_tape_row_bytes(hk, hv)
};

// Phase H: GDN recurrent with inline gate computation (0-bit == gdn_gates + gdn_recurrent).
struct GdnRecurrentGatesArgs {
    BufferView qkv, a, b, a_log, dt_bias, state_in, state_out, out, tape;
    uint32_t   rows           = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   qkv_stride     = 0;
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
    uint32_t   a_stride       = 0;
    uint32_t   b_stride       = 0;
};

// Phase I: GDN depthwise conv4 + recurrent + gates fused (0-bit == gdn_conv + gdn_recurrent_gates).
struct GdnConvRecurrentGatesArgs {
    BufferView mixed, conv_state_in, conv_w, conv_state_out;
    BufferView a, b, a_log, dt_bias, state_in, state_out, out, tape;
    uint32_t   rows           = 1;  // 1..8
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   x_stride       = 0;  // 0 => 2*hk*128 + hv*128
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;  // 0 => gdn_tape_row_bytes(hk, hv)
    uint32_t   tape_mixed_off = 0;  // 0 => gdn_tape_mixed_off(hk, hv)
    uint32_t   a_stride       = 0;
    uint32_t   b_stride       = 0;
};

struct GdnConvRecurrentBatchGatesArgs {
    BufferView slots, conv_w, a, b, a_log, dt_bias; // slots: Qw4GdnConvBatchGatesSlot [batch]
    uint32_t   batch      = 1; // 1..16
    uint32_t   rows       = 1;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   x_stride   = 0; // 0 => 2*hk*128 + hv*128
    bool       write_out  = true;
    uint32_t   a_stride   = 0;
    uint32_t   b_stride   = 0;
};

struct GdnReplayArgs {
    BufferView tape;       // U8 [accepted, tape_row_bytes]
    BufferView state_in;   // F32 committed
    BufferView state_out;  // F32
    uint32_t   accepted       = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   tape_row_bytes = 0;
};

struct GdnChunkArgs {
    BufferView qkv;        // BF16 [tokens, qkv_stride] post-conv
    BufferView beta, g;    // F32 [tokens, hv]
    BufferView work;       // F32 scratch [n_chunks, hv, QW4_GDN_WORK_FLOATS]
    BufferView state_in;   // F32 [hv, 128, 128]
    BufferView state_out;  // F32 (may alias state_in)
    BufferView out;        // BF16 [tokens, hv, 128]
    uint32_t   tokens     = 0;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0;
};
inline constexpr uint64_t gdn_chunk_work_bytes(uint32_t tokens, uint32_t hv) {
    return uint64_t((tokens + QW4_GDN_CHUNK - 1) / QW4_GDN_CHUNK) * hv * QW4_GDN_WORK_FLOATS * 4ull;
}

struct QsaCompressArgs {
    BufferView k_rows;     // BF16 [rows, k_stride] raw indexer k for positions pos0..pos0+rows-1
    BufferView tail;       // BF16 [4, 128] committed tail ring
    BufferView w_norm;     // BF16 [128] k_layernorm
    BufferView inv_freq;   // F32 [32]
    BufferView pool;       // BF16 [G, 128]
    uint32_t   pos0     = 0;
    uint32_t   rows     = 1;
    uint32_t   k_stride = 0;
    float      eps      = kRmsEps;
    uint32_t   pos_offset = 0;  // M3: logical position of row r = pos0 + pos_offset + r (MTP compresses at p + 1)
};

struct QsaTailCommitArgs {
    BufferView k_rows;     // BF16 [accepted, k_stride]
    BufferView tail;       // BF16 [4, 128]
    uint32_t   pos0     = 0;
    uint32_t   accepted = 1;
    uint32_t   k_stride = 0;
    uint32_t   pos_offset = 0;  // M3: tail slot of row i = (pos0 + pos_offset + i) % 4
};

struct QsaScoreArgs {
    BufferView q;          // BF16 [rows, q_row_stride]
    BufferView pool;       // BF16 [G, 128]
    BufferView scores;     // F32 [rows, score_stride]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   n_heads       = 4;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 128;
    uint32_t   score_stride  = 0;  // 0 => cg(pos0 + rows - 1)
};

struct QsaTopkArgs {
    BufferView scores;     // F32 [rows, score_stride]
    BufferView sel;        // I32 [rows, sel_stride]
    BufferView sel_count;  // U32 [rows]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   budget_groups = kQsaBudgetGroups;
    uint32_t   score_stride  = 0;
    uint32_t   sel_stride    = 0;  // 0 => budget_groups
};

struct KvAppendArgs {
    BufferView k, v;           // BF16 [rows, *_row_stride]
    BufferView page_table;     // I32
    BufferView k_pool, v_pool; // BF16 paged pools
    uint32_t   rows         = 1;
    uint32_t   pos0         = 0;
    uint32_t   hk           = 2;
    uint32_t   head_dim     = 256;
    uint32_t   page_tokens  = 256;
    uint32_t   k_row_stride = 0;
    uint32_t   v_row_stride = 0;
};

struct AttnArgs {
    BufferView q;              // BF16 (after q_norm + rope)
    BufferView gate;           // BF16 output gate
    BufferView k_pool, v_pool; // BF16 paged
    BufferView page_table;     // I32
    BufferView sel;            // I32 [rows, sel_stride]  (sparse)
    BufferView sel_count;      // U32 [rows]              (sparse)
    BufferView out;            // BF16
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   heads         = 16;
    uint32_t   hk            = 2;
    uint32_t   head_dim      = 256;
    uint32_t   page_tokens   = 256;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 0;
    uint32_t   g_row_stride  = 0;
    uint32_t   g_head_stride = 0;
    uint32_t   o_row_stride  = 0;
    uint32_t   o_head_stride = 0;
    bool       sparse        = false;
    uint32_t   sel_stride    = kQsaBudgetGroups;
    float      scale         = 0.0f; // 0 => 1 / sqrt(head_dim)
};

// Phase H: WHT-128 epilogue options for AttnDecodeWht128 / AttnMergeWht128.
struct AttnWhtArgs {
    BufferView x_rot;
    BufferView sign_bits;
    uint32_t   rot_stride = 0;
    uint32_t   sign_mode  = 0;
    uint64_t   sign_seed  = 0;
};

struct PleIdsArgs {
    BufferView ids;        // I32 [rows]
    BufferView consts;     // Qw4PleHashConsts
    BufferView row_ids;    // U32 [rows, 16]
    uint32_t   rows = 1;
    int32_t    eos  = kPleEosId;
    int32_t    ctx0 = kPleEosId;
    int32_t    ctx1 = kPleEosId;
};

struct PleGatherArgs {
    BufferView table;      // U8 [table_rows, head_dim]
    BufferView row_ids;    // U32 [rows, n_heads]
    BufferView e;          // BF16 [rows, out_stride]
    uint32_t   rows       = 1;
    uint32_t   n_heads    = 16;
    uint32_t   head_dim   = 128;
    uint32_t   out_stride = 0;
    float      scale      = kPleScalarScale;
};

struct PleGateArgs {
    BufferView k, q, v, g;     // BF16
    uint32_t   rows     = 1;
    uint32_t   hc_count = 4;
    uint32_t   d_model  = 2048;
    uint32_t   k_stride = 0;
    uint32_t   q_stride = 0;
    uint32_t   v_stride = 0;
    uint32_t   g_stride = 0;
};

struct PleConvArgs {
    BufferView gn;         // BF16 [rows, gn_stride]
    BufferView ring_in;    // BF16 [9, C]
    BufferView w;          // BF16 [C, 4]
    BufferView g;          // BF16 [rows, g_stride]
    BufferView x;          // BF16 [rows, x_stride] in/out
    BufferView ple_out;    // BF16 (write_ple)
    BufferView ring_out;   // BF16 [9, C] (!= ring_in)
    uint32_t   rows       = 1;
    uint32_t   channels   = 8192;
    uint32_t   gn_stride  = 0;
    uint32_t   g_stride   = 0;
    uint32_t   x_stride   = 0;
    bool       write_ple  = false;
    uint32_t   ple_stride = 0;
};

// Full PLE block (contract §5.5) for <= 8 rows: X <- rA(X + PLE(X, E)).
struct PleLayerArgs {
    BufferView e;          // BF16 [rows, D] gathered n-gram embedding
    BufferView x;          // BF16 [rows, hc * D] streams (in/out)
    BufferView w_key;      // BF16 [hc * D, D]
    BufferView w_value;    // BF16 [D, D]
    BufferView w_norm_key, w_norm_query, w_norm_conv; // BF16 [hc * D]
    BufferView w_conv;     // BF16 [hc * D, 4]
    BufferView ring_in;    // BF16 [9, hc * D]
    BufferView ring_out;   // BF16 [9, hc * D]
    // scratch
    BufferView kp, kn, qn, v, g, gn; // BF16
    BufferView ple_out;    // optional BF16 [rows, hc * D]
    uint32_t   rows     = 1;
    uint32_t   d_model  = 2048;
    uint32_t   hc_count = 4;
    float      eps      = kRmsEps;
};

struct ArgmaxArgs {
    BufferView logits;     // F32 [rows, stride]
    BufferView ids;        // I32 [rows]
    BufferView vals;       // F32 [rows]
    uint32_t   rows   = 1;
    uint32_t   vocab  = 0;
    uint32_t   stride = 0;
};

struct SampleArgs {
    BufferView logits;     // F32 [rows, stride]
    BufferView ids;        // I32 [rows]
    uint32_t   rows        = 1;
    uint32_t   vocab       = 0;
    uint32_t   stride      = 0;
    uint64_t   seed        = 0;
    uint32_t   pos0        = 0;
    float      temperature = 1.0f;
    float      softcap     = 0.0f; // Qwen4: no final softcap
};

// P6R qw4_sample_and_probs (IEEE-strict, one dispatch, rows x 1024 threads): ids == Qwen4Kernels::sample (0-bit, same
// Philox / softcap / inv_temp = 1 / temperature) AND the draft distribution q = softmax(softcap(l) / temperature) in
// FP32 (|q - FP64 softmax| <= 1e-6; NaN / +-inf logits -> 0, a row with any +inf or no finite logit -> all 0).
// Wave 2 multi-TG route (`scratch` >= Qwen4Kernels::sample_scratch_bytes(rows), vocab >= kSampleMtgMinVocab, opts
// p6r_fast_sampler): same q contract (|dq| <= 1e-6; q = fl(exp((c - m_chunk) / T) * g_chunk), not bit-identical to
// the 1-TG q), and ids are an exact CDF-inversion draw from that q (48-bit Philox uniform, double-float prefix scans),
// NOT bit-identical to qw4_sample. A dead row (any +inf / no finite logit) draws the lowest +inf index, else -1.
// Chunk statistics | barrier | {q write, draw} (3 dispatches); the scratch must not be shared with un-barriered
// concurrent calls.
inline constexpr uint32_t kSampleProbsMaxRows = 16;
inline constexpr uint32_t kSampleMtgChunks    = 64;    // vocab chunks (threadgroups) per row
inline constexpr uint32_t kSampleMtgMinVocab  = 4096;  // smaller vocabularies keep the 1-TG kernels
// Scratch bytes per (sequence, row): 64 chunk-stat records + 64 chunk-mass records (16 B each) + 2 selection records.
inline constexpr uint64_t kSampleMtgBytesPerRow = uint64_t(kSampleMtgChunks) * 16u * 2u + 32u;
struct SampleAndProbsArgs {
    BufferView logits;       // F32 [rows, logit_stride]
    BufferView ids;          // I32 [rows]
    BufferView q_probs;      // F32 [rows, q_stride] (must not overlap logits)
    uint32_t   rows         = 1;  // 1..kSampleProbsMaxRows
    uint32_t   vocab        = 0;
    uint32_t   logit_stride = 0;  // 0 => vocab
    uint32_t   q_stride     = 0;  // 0 => vocab
    uint64_t   seed         = 0;
    uint32_t   pos0         = 0;
    float      temperature  = 1.0f;
    float      softcap      = 0.0f;
    BufferView scratch{};         // optional multi-TG scratch (>= Qwen4Kernels::sample_scratch_bytes(rows)); {} => 1-TG
};

// qw4_spec_verify_mode_b: rows = K + 1 (1..kSampleProbsMaxRows). Wave 2 multi-TG route when `scratch` >=
// Qwen4Kernels::sample_scratch_bytes(rows, n_seq) (+ vocab >= kSampleMtgMinVocab, opts p6r_fast_sampler): the accept /
// reject chain uses the 1-TG Philox counters and rule (decisions equal except within FP32 rounding of the boundary);
// the residual / bonus token is an exact CDF-inversion draw (not the 1-TG Gumbel-max id). Three dispatches (two when
// rows == 1).
struct ModeBArgs {
    BufferView logits;     // F32 [n_seq, rows, logit_stride] target logits (K + 1 rows)
    BufferView q_probs;    // F32 [n_seq, rows - 1, q_stride] draft distributions
    BufferView drafts;     // I32 [n_seq, rows - 1]
    BufferView tokens;     // I32 [n_seq, rows]
    BufferView count;      // U32 [n_seq]
    uint32_t   rows         = 2;
    uint32_t   vocab        = 0;
    uint32_t   logit_stride = 0;
    uint32_t   q_stride     = 0;
    uint64_t   seed         = 0;
    uint32_t   pos0         = 0;
    float      temperature  = 1.0f;
    float      softcap      = 0.0f;
    uint32_t   n_seq        = 1;
    BufferView scratch{};   // optional multi-TG scratch (>= Qwen4Kernels::sample_scratch_bytes(rows, n_seq)); {} => 1-TG
};

struct PhiloxArgs {
    BufferView out;        // U32x4 [count]
    uint32_t   count  = 0;
    uint64_t   key    = 0;
    uint32_t   ctr_x0 = 0;
    uint32_t   ctr_y  = 0;
    uint32_t   ctr_z  = 0;
    uint32_t   ctr_w  = 0;
};

// ---------------------------------------------------------------------------------------------------------
// M3 argument structs
// ---------------------------------------------------------------------------------------------------------

// Fused routed-expert down projection + w_k + combine (+ shared expert + HcWrite): replaces moe_down +
// moe_combine with bit-identical output and no y_experts round trip. rows <= 16.
struct MoeDownCombineArgs {
    BufferView       h;             // BF16 [rows, top_k, d_ff]
    BufferView       ids;           // I32 [rows, top_k]
    BufferView       weights;       // BF16 [rows, top_k]
    BufferView       union_ids;     // I32 [rows * top_k]
    BufferView       union_count;   // U32 [1]
    BufferView       shared;        // BF16 [rows, shared_stride] (has_shared)
    BufferView       shared_gate;   // BF16 [rows, gate_stride]   (has_shared)
    BufferView       out;           // BF16 [rows, out_stride]
    BufferView       hc_x;          // BF16 [rows, hc_row_stride] (hc_fuse)
    BufferView       hc_inj;        // BF16 [rows, inj_stride]    (hc_fuse)
    MoeExpertWeights ew;
    uint32_t         rows          = 1;
    uint32_t         top_k         = 8;
    uint32_t         shared_stride = 0;
    uint32_t         gate_stride   = 1;
    uint32_t         out_stride    = 0;
    bool             has_shared    = true;
    bool             hf_bitwise    = false;
    bool             hc_fuse       = false;
    uint32_t         hc_count      = 4;
    uint32_t         hc_row_stride = 0;
    uint32_t         inj_stride    = 0;
};

// Full QSA indexer step (score -> barrier -> exact top-budget) for rows <= 8, any context up to 1M tokens.
struct QsaIndexArgs {
    BufferView q;              // BF16 [rows, q_row_stride] indexer queries (after RoPE)
    BufferView pool;           // BF16 [G, 128] compressed keys
    BufferView scores;         // F32 [rows, score_stride] scratch
    BufferView sel;            // I32 [rows, sel_stride]
    BufferView sel_count;      // U32 [rows]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   n_heads       = 4;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 128;
    uint32_t   score_stride  = 0;  // 0 => cg(pos0 + rows - 1)
    uint32_t   budget_groups = kQsaBudgetGroups;
    uint32_t   sel_stride    = 0;  // 0 => budget_groups
};

// Batched attention decode: B <= 16 slots, one query row each, every slot with its own page table, position,
// selection mode and QSA selection (Qw4AttnSlot GPU descriptors). Split-KV only (no M2 equivalent).
struct AttnBatchArgs {
    BufferView q;              // BF16 [B, q_row_stride]
    BufferView gate;           // BF16 [B, g_row_stride]
    BufferView k_pool, v_pool; // BF16 paged pools (shared by all slots)
    BufferView slots;          // Qw4AttnSlot [B]
    BufferView out;            // BF16 [B, o_row_stride]
    uint32_t   batch         = 1;
    uint32_t   heads         = 16;
    uint32_t   hk            = 2;
    uint32_t   head_dim      = 256;
    uint32_t   page_tokens   = 256;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 0;
    uint32_t   g_row_stride  = 0;
    uint32_t   g_head_stride = 0;
    uint32_t   o_row_stride  = 0;
    uint32_t   o_head_stride = 0;
    float      scale         = 0.0f;
};

// Batched GDN decode: B <= 16 independent sequences (Qw4GdnBatchSlot GPU descriptors), each bit-identical to
// a gdn_recurrent call with the same rows (no tape).
struct GdnRecurrentBatchArgs {
    BufferView slots;          // Qw4GdnBatchSlot [batch]
    uint32_t   batch      = 1;
    uint32_t   rows       = 1; // rows per slot
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0; // 0 => 2*hk*128 + hv*128
    bool       write_out  = true;
};

struct GdnRecurrentBatchGatesArgs {
    BufferView slots, a, b, a_log, dt_bias;
    uint32_t   batch      = 1;
    uint32_t   rows       = 1;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0;
    bool       write_out  = true;
    uint32_t   a_stride   = 0;
    uint32_t   b_stride   = 0;
};

// ---------------------------------------------------------------------------------------------------------
// M4 argument structs (batched decode descriptors: one launch for B <= 16 slots, each slot bit-identical to
// the single-slot call; the slot buffers' pointers must be resident and must not alias as documented).
// ---------------------------------------------------------------------------------------------------------
struct GdnConvBatchArgs {
    BufferView w;              // BF16 [channels, 4] shared conv weight
    BufferView slots;          // Qw4GdnConvBatchSlot [batch] (per slot: mixed, state_in, y, state_out != state_in)
    uint32_t   batch    = 1;   // 1..16
    uint32_t   rows     = 1;   // rows per slot
    uint32_t   channels = 8192;
    uint32_t   x_stride = 0;   // 0 => channels
    uint32_t   y_stride = 0;   // 0 => channels
};

struct PleConvBatchArgs {
    BufferView w;              // BF16 [channels, 4] shared conv weight
    BufferView slots;          // Qw4PleConvBatchSlot [batch] (per slot: gn, ring_in, g, x, ring_out != ring_in, ple_out)
    uint32_t   batch      = 1; // 1..16
    uint32_t   rows       = 1;
    uint32_t   channels   = 8192;
    uint32_t   gn_stride  = 0; // 0 => channels
    uint32_t   g_stride   = 0;
    uint32_t   x_stride   = 0;
    bool       write_ple  = false;
    uint32_t   ple_stride = 0;
};

struct KvAppendBatchArgs {
    BufferView k_pool, v_pool; // BF16 paged pools (shared by all slots, 64-bit addressing)
    BufferView slots;          // Qw4KvAppendBatchSlot [batch] (per slot: k, v, page_table, pos0, rows)
    uint32_t   batch        = 1; // 1..16
    uint32_t   rows         = 1; // max rows per slot (slot rows 0 => rows)
    uint32_t   hk           = 2;
    uint32_t   head_dim     = 256;
    uint32_t   page_tokens  = 256;
    uint32_t   k_row_stride = 0; // 0 => hk * head_dim
    uint32_t   v_row_stride = 0;
};

// Startup quantisation of the BF16 lm_head into the FP8 screen operand (+ rigorous per-row error bound).
struct HeadQuantArgs {
    BufferView w;              // BF16 [vocab, d]
    BufferView q;              // U8 [vocab, d]
    BufferView scale;          // F32 [vocab]
    BufferView err;            // F32 [vocab]
    uint32_t   vocab = 0;
    uint32_t   d     = 0;
};

inline constexpr uint32_t head_screen_blocks(uint32_t vocab) { return (vocab + 31u) / 32u; }

// Exact greedy lm_head for one row: FP8 screen -> candidates (<= 64) -> exact BF16 re-evaluation -> argmax.
// out_id / out_val are bit-identical to bf16_gemv(out_f32) + argmax over the full vocabulary.
struct HeadScreenArgs {
    BufferView x;              // BF16 [d] final normed hidden state
    BufferView w;              // BF16 [vocab, d] lm_head
    BufferView q, scale, err;  // head_quantize_fp8 outputs
    // scratch
    BufferView hi;             // F32 [vocab]
    BufferView blk;            // U32 [head_screen_blocks(vocab)]
    BufferView cand;           // U32 [kHeadScreenChunks, kHeadScreenCap]
    BufferView ccnt;           // U32 [kHeadScreenChunks]
    BufferView list;           // U32 [kHeadScreenCap]
    BufferView hdr;            // U32 [4] {count, fallback, n_candidates, 0}
    BufferView indirect;       // U32 [3] indirect threadgroup counts
    BufferView z;              // F32 [vocab] gathered logits (vocab entries on the fallback path)
    // outputs
    BufferView out_id;         // I32 [1]
    BufferView out_val;        // F32 [1]
    BufferView out_info;       // U32 [2] {fallback, n_candidates} (screen path only)
    uint32_t   vocab          = 0;
    uint32_t   d              = 0;
    bool       force_fallback = false;
};

// ---------------------------------------------------------------------------------------------------------
// M5 argument structs
// ---------------------------------------------------------------------------------------------------------

// Exact greedy lm_head for R = 1..16 rows in ONE FP8 weight pass (qw4_head_screen_fp8_batch -> collect -> compact
// -> strict gather -> strict argmax). Row r's out_id / out_val are bit-identical to bf16_gemv(out_f32) + argmax
// (and to a 1-row head_screen_argmax) on x row r. Every scratch buffer is the 1-row layout repeated per row.
// Routing by R (Qwen4KernelOpts::m5_batch_screen_lo / _hi): small R may take the 1-row screen, large R the full
// BF16 lm_head + argmax (z = all logits; out_info is then NOT written). Results are identical on every route.
struct HeadScreenBatchArgs {
    BufferView x;              // BF16 [rows, x_stride] final normed hidden states (16-byte aligned)
    BufferView w;              // BF16 [vocab, d] lm_head
    BufferView q, scale, err;  // head_quantize_fp8 outputs
    // scratch
    BufferView hi;             // F32 [rows, vocab]
    BufferView blk;            // U32 [rows, head_screen_blocks(vocab)]
    BufferView cand;           // U32 [rows, kHeadScreenChunks, kHeadScreenCap]
    BufferView ccnt;           // U32 [rows, kHeadScreenChunks]
    BufferView list;           // U32 [rows, kHeadScreenCap]
    BufferView hdr;            // U32 [rows, 4]
    BufferView indirect;       // U32 [3] (one gather launch for all rows)
    BufferView z;              // F32 [rows, vocab]
    // outputs
    BufferView out_id;         // I32 [rows]
    BufferView out_val;        // F32 [rows]
    BufferView out_info;       // U32 [rows, 2] {fallback, n_candidates} (screen paths only)
    uint32_t   rows           = 1;
    uint32_t   vocab          = 0;
    uint32_t   d              = 0;
    uint32_t   x_stride       = 0;  // 0 => d (% 8 == 0)
    bool       force_fallback = false;
};

// Approximate Q4-g64 MTP draft head (symmetric signed 4-bit, one F16 scale per 64 columns). Byte sizes use 64-bit
// arithmetic: V * D = 508,559,360 elements at Qwen4 geometry would overflow a naive 32-bit byte product.
inline constexpr uint64_t head_q4_bytes(uint32_t vocab, uint32_t d) { return uint64_t(vocab) * d / 2u; }
inline constexpr uint64_t head_q4_scale_bytes(uint32_t vocab, uint32_t d) { return uint64_t(vocab) * (d / 64u) * 2u; }
inline constexpr uint64_t head_q4_total_bytes(uint32_t vocab, uint32_t d) {
    return head_q4_bytes(vocab, d) + head_q4_scale_bytes(vocab, d);
}
inline constexpr uint32_t head_q4_blocks(uint32_t vocab) { return (vocab + 63u) / 64u; }
static_assert(head_q4_bytes(248320, 2048) == 254279680ull && head_q4_scale_bytes(248320, 2048) == 15892480ull &&
                  head_q4_total_bytes(248320, 2048) == 270172160ull,
              "Q4-g64 lm_head footprint at Qwen4 geometry (270.2 MB)");

struct HeadQ4QuantArgs {
    BufferView w;              // BF16 [vocab, d]
    BufferView q4;             // U8 [vocab, d / 2]      (head_q4_bytes)
    BufferView scales;         // F16 [vocab, d / 64]    (head_q4_scale_bytes)
    uint32_t   vocab = 0;
    uint32_t   d     = 0;      // % 64 == 0
};

// Greedy draft token of ONE row from the Q4-g64 head (lowest id on ties, NaN loses). No V-sized logit buffer.
struct HeadQ4ArgmaxArgs {
    BufferView x;              // BF16 [d] (16-byte aligned)
    BufferView q4, scales;     // head_quantize_q4_g64 outputs
    BufferView blk_val;        // F32 [head_q4_blocks(vocab)] scratch
    BufferView blk_id;         // U32 [head_q4_blocks(vocab)] scratch
    BufferView out_id;         // I32 [1]
    BufferView out_val;        // F32 [1] approximate logit
    uint32_t   vocab = 0;
    uint32_t   d     = 0;      // 512 / 1024 / 2048
};

struct HeadQ4ShortlistBuildArgs {
    BufferView q4_src, sc_src, ids, q4_dst, sc_dst;
    uint32_t   vocab     = 0;
    uint32_t   d         = 0;
    uint32_t   shortlist = 0;
};

struct HeadQ4ShortlistArgmaxArgs {
    BufferView x;                      // BF16 [d]
    BufferView q4, scales, ids;        // contiguous [shortlist, d/2], [shortlist, d/64], U32 [shortlist]
    BufferView blk_val, blk_id;        // >= head_q4_blocks(shortlist)
    BufferView out_id, out_val;        // I32 [1], F32 [1]
    uint32_t   vocab     = 0;
    uint32_t   d         = 0;          // 512 / 1024 / 2048
    uint32_t   shortlist = 0;
};

// Approximate Q4-g64 draft head from FITQ plain8 (u8 - 128) * unit * f16(s_row[n]).
struct HeadQ4Plain8QuantArgs {
    BufferView w_u8;     // U8 [vocab, d]
    BufferView s_row;    // F16 [vocab]
    BufferView q4;       // U8 [vocab, d / 2]
    BufferView scales;   // F16 [vocab, d / 64]
    uint32_t   vocab = 0;
    uint32_t   d     = 0;
    float      unit  = 1.0f;
};

// Multi-row (1..7) Q4-g64 GEMV outputting F32 logits [rows, vocab] in one pass.
struct HeadQ4GemvArgs {
    BufferView x;        // BF16 [rows, d]
    BufferView q4, scales;
    BufferView logits;   // F32 [rows, vocab]
    uint32_t   rows  = 1; // 1..7
    uint32_t   vocab = 0;
    uint32_t   d     = 0; // 512 / 1024 / 2048
};

inline constexpr uint32_t top16_blocks(uint32_t vocab) {
    return vocab <= 262144u ? (vocab == 0u ? 1u : std::min<uint32_t>(256u, (vocab + 1023u) / 1024u)) : 256u;
}

// Exact GPU top-16 extraction on F32 logits [rows, vocab] (NaN skipped, ties -> lowest id).
struct LogitsTop16Args {
    BufferView logits;   // F32 [rows, vocab]
    BufferView blk_val;  // F32 [rows * top16_blocks(vocab) * 16]
    BufferView blk_id;   // U32 [rows * top16_blocks(vocab) * 16]
    BufferView out_val;  // F32 [rows, 16]
    BufferView out_id;   // I32 [rows, 16]
    uint32_t   rows  = 1;
    uint32_t   vocab = 0;
};

// Fused rmsnorm + rope64 (0-bit == rmsnorm(x -> y) | barrier | rope64(y -> y in place)). y may alias x exactly.
struct RmsNormRopeArgs {
    BufferView x, w, y;        // BF16
    BufferView positions;      // I32 [3, pos_stride] (T, H, W)
    BufferView inv_freq;       // F32 [32]
    uint32_t   rows         = 1;
    uint32_t   heads        = 1;   // n_seg
    uint32_t   head_dim     = 256; // seg_len, 64..256
    uint32_t   x_row_stride = 0;   // 0 => heads * x_seg_stride
    uint32_t   x_seg_stride = 0;   // 0 => head_dim
    uint32_t   y_row_stride = 0;   // 0 => heads * y_seg_stride
    uint32_t   y_seg_stride = 0;   // 0 => head_dim
    uint32_t   w_len        = 0;   // 0 => head_dim
    bool       add_one      = true;
    float      eps          = kRmsEps;
    uint32_t   pos_stride   = 0;   // 0 => rows
    uint32_t   sec_h        = 11;
    uint32_t   sec_w        = 10;
};

// Batched QSA key maintenance: B <= 16 slots (Qw4QsaBatchSlot), each == one qsa_compress / qsa_tail_commit call.
struct QsaCompressBatchArgs {
    BufferView slots;          // Qw4QsaBatchSlot [batch]
    BufferView w_norm;         // BF16 [128] k_layernorm (shared)
    BufferView inv_freq;       // F32 [32]
    uint32_t   batch    = 1;   // 1..16
    uint32_t   rows     = 1;   // max rows per slot (slot rows 0 => rows)
    uint32_t   k_stride = 0;   // 0 => 128
    float      eps      = kRmsEps;
};

struct QsaTailCommitBatchArgs {
    BufferView slots;          // Qw4QsaBatchSlot [batch] (pool unused)
    uint32_t   batch    = 1;
    uint32_t   rows     = 1;   // max accepted rows per slot (slot rows 0 => rows)
    uint32_t   k_stride = 0;
};

// Multi-layer MTP commit-replay (commit frame 3). Layer l's views are the base views offset by l * stride
// (bytes); layer l must be bit-identical to the single-layer call on those offsets.
struct GdnReplayAllArgs {
    BufferView tape;           // U8 layer l at l * tape_layer_stride: [accepted, tape_row_bytes]
    BufferView state_in;       // F32 layer l at l * state_layer_stride: [hv, 128, 128]
    BufferView state_out;      // F32 (same layout; state_in or disjoint)
    uint32_t   layers             = 1;
    uint32_t   tape_layer_stride  = 0;
    uint32_t   state_layer_stride = 0; // 0 => hv * 128 * 128 * 4
    uint32_t   accepted           = 1;
    uint32_t   hv                 = 32;
    uint32_t   hk                 = 16;
    uint32_t   tape_row_bytes     = 0; // 0 => gdn_tape_row_bytes(hk, hv)
};

struct RingCommitAllArgs {
    BufferView old_state;      // BF16 layer l at l * state_layer_stride: [lags, C]
    BufferView rows;           // U8 layer l at l * rows_layer_stride
    BufferView new_state;      // BF16 (same layout as old_state; must not overlap it)
    uint32_t   layers             = 1;
    uint32_t   state_layer_stride = 0; // 0 => lags * C * 2
    uint32_t   rows_layer_stride  = 0;
    uint32_t   lags               = 3;
    uint32_t   channels           = 8192;
    uint32_t   accepted           = 1;
    uint32_t   src_row_bytes      = 0;
    uint32_t   src_off_bytes      = 0;
};

struct QsaTailCommitAllArgs {
    BufferView k_rows;         // BF16 layer l at l * k_layer_stride: [accepted, k_stride]
    BufferView tail;           // BF16 layer l at l * tail_layer_stride: [4, 128]
    uint32_t   layers            = 1;
    uint32_t   k_layer_stride    = 0;  // bytes
    uint32_t   tail_layer_stride = 0;  // bytes, 0 => 4 * 128 * 2
    uint32_t   pos0              = 0;
    uint32_t   accepted          = 1;
    uint32_t   k_stride          = 0;  // 0 => 128
    uint32_t   pos_offset        = 0;
};

// ---------------------------------------------------------------------------------------------------------
// P6 Phase C: DynamoQ rows-exact routed MoE (qw4_dq_moe.metal). Every buffer referenced by `refs` (expert weights
// + scales) must be resident (weight residency shards / ephemeral shared allocations).
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDqBucketMaskI8 = 1u;
inline constexpr uint32_t kDqBucketMaskI4 = 2u;
inline constexpr uint32_t kDqBucketMaskI2 = 4u;

struct DqMoeArgs {
    BufferView refs;           // Qw4DqExpertRef [n_experts]
    BufferView ids;            // I32 [rows * top_k] routed expert ids (-1 / out of range = skipped pair)
    BufferView weights;        // BF16 [rows * top_k] routing weights
    BufferView xt;             // F32 [rows, x_stride] pre-rotated x~ = H_128(σ_gu ⊙ x) (act group "moe_in")
    BufferView plan;           // U8 [QW4_DQ_PLAN_BYTES] (caller-owned; used when P > 64 or flags & USE_PLAN)
                               // all views must be resident (weight residency shards / wired arena / ephemeral)
    BufferView ht;             // F32 [rows * top_k, d_ff] h~ workspace
    BufferView ye;             // BF16 [rows * top_k, d_model] y_e = rA(rA(W''_d h~) * w) (pair-major; -> moe_combine)
    BufferView sign_bits;      // σ_dn SIGN_BITS (sign_mode 1 only)
    uint32_t   rows      = 1;  // 1..16 with rows * top_k <= 128
    uint32_t   top_k     = 8;
    uint32_t   d_model   = 0;
    uint32_t   d_ff      = 0;
    uint32_t   x_stride  = 0;  // 0 => d_model
    uint32_t   n_experts = 0;
    uint32_t   sign_mode = 2;  // σ_dn
    uint64_t   seed      = 0;  // σ_dn sign seed (expert_down act group)
    uint32_t   bucket_mask = kDqBucketMaskI8 | kDqBucketMaskI4 | kDqBucketMaskI2; // bit-width buckets present
    uint32_t   bucket_mask_gu = 0;  // 0 => use bucket_mask
    uint32_t   bucket_mask_dn = 0;  // 0 => use bucket_mask
    uint32_t   flags     = 0;  // QW4_DQ_MOE_FLAG_* (tests only)
};

// DynamoQ FAST grouped NAX MoE prefill (qw4_dq_moe_prefill_nax.metal for INT8/INT4, -std=metal4.0;
// qw4_dq_moe_prefill_nax_i2.metal for uniform INT2, -std=metal4.1; G = 128). Mixed INT2 + INT4/8 layers still take
// the STRICT dq_moe path. Outputs y_sorted BF16 [n_assign, D] + inv U32 [n_assign] (views into `workspace`).
inline constexpr uint32_t kDqMoeNaxKernelCount = 17;
inline constexpr std::array<const char*, kDqMoeNaxKernelCount> kDqMoeNaxKernelNames = {
    "qw4_dq_moe_nax_scan",           "qw4_dq_moe_nax_bucket",         "qw4_dq_moe_nax_gather",
    "qw4_dq_moe_nax_gate_up_i8",     "qw4_dq_moe_nax_gate_up_i4",     "qw4_dq_moe_nax_down_i8",
    "qw4_dq_moe_nax_down_i4",        "qw4_dq_moe_nax_gate_up_gather_i8", "qw4_dq_moe_nax_gate_up_gather_i4",
    "qw4_dq_moe_nax_scan_p6j",       "qw4_dq_moe_nax_down_bm32_bn128_i8", "qw4_dq_moe_nax_down_bm32_bn128_i4",
    "qw4_dq_moe_nax_scan_p6k",       "qw4_dq_moe_nax_gate_up_gather_bm16_i8", "qw4_dq_moe_nax_gate_up_gather_bm16_i4",
    "qw4_dq_moe_nax_down_p6m_bm32_bn128_i8", "qw4_dq_moe_nax_down_p6m_bm32_bn128_i4",
};

struct DqMoeNaxArgs {
    BufferView refs;           // Qw4DqExpertRef [n_experts]
    BufferView ids;            // I32 [tokens * top_k]
    BufferView weights;        // BF16 [tokens * top_k]
    BufferView xt;             // BF16 [tokens, x_stride] pre-rotated x~ = H_128(σ_gu ⊙ x)
    BufferView sign_bits;      // σ_dn SIGN_BITS (sign_mode 1 only)
    BufferView workspace;      // >= dq_moe_nax_workspace_bytes(...)
    uint32_t   tokens      = 0;
    uint32_t   top_k       = 8;
    uint32_t   d_model     = 0;
    uint32_t   d_ff        = 0;
    uint32_t   x_stride    = 0;  // 0 => d_model
    uint32_t   n_experts   = 0;
    uint32_t   sign_mode   = 2;
    uint64_t   seed        = 0;
    uint32_t   bucket_mask = kDqBucketMaskI8 | kDqBucketMaskI4;  // or uniform kDqBucketMaskI2 (BF16 only)
    uint32_t   bucket_mask_gu = 0;  // 0 => use bucket_mask
    uint32_t   bucket_mask_dn = 0;  // 0 => use bucket_mask
    // P6q native A8 (int8 activations; LOSSY, FAST tier). Used only when dq_moe_nax_uses_a8(d_model, d_ff); otherwise
    // the call runs the BF16 route on `xt` (which therefore stays REQUIRED, the rollback input).
    // P6w a8_gu_only: A8 int8 x {i8, i4} on routed gate_up ONLY, writing exact BF16 h~ into the exact BF16 down_proj
    // (eliminates post-SwiGLU h~ outlier quantization while keeping the gate_up A8 speedup).
    bool       a8         = false;
    bool       a8_gu_only = false;
    BufferView x_q;            // INT8 [tokens, xq_stride] x~ quantized per 128-block (dyn_dq_wht128_i8s_prefill recipe)
    BufferView x_sx;           // F32  [tokens, d_model / 128] per-block scales (max|x~| / 127)
    uint32_t   xq_stride = 0;  // 0 => d_model (bytes, % 16 == 0)
};

struct DqMoeNaxLayout {
    uint64_t offsets, counts, tiles_gu, tiles_dn, ind_gu, ind_dn, inv, sorted, xs, hs, ys, total;
    uint32_t max_tiles;
};
DqMoeNaxLayout dq_moe_nax_layout(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model,
                                 uint32_t d_ff) noexcept;
inline uint64_t dq_moe_nax_workspace_bytes(uint32_t tokens, uint32_t top_k, uint32_t n_experts, uint32_t d_model,
                                           uint32_t d_ff) noexcept {
    return dq_moe_nax_layout(tokens, top_k, n_experts, d_model, d_ff).total;
}

// P6R shared expert on the grouped NAX MoE prefill kernels (one "expert", top_k = 1, identity routing, weight 1.0):
// y[t] = rA(W_dn h~[t]) (BF16 [tokens, d_model], token order) == the UN-gated shared-expert output m_sho (the combine
// applies rA(sigmoid(gate)) * y). a8 (and opts().p6r_sh_a8, dq_shared_nax_uses_a8) => the A8 kernels on x_q / x_sx
// (the routed experts' int8 x~: same moe_in act group), h~ quantized in the gate_up epilogue with σ = the shared down's
// signs (sign_mode / seed below); else the BF16 route on xt. Lossy like every A8 tier (see Qwen4KernelOpts::p6r_*).
struct DqSharedNaxArgs {
    BufferView ref;            // Qw4DqExpertRef [1]: gate / up [d_ff, d_model], down [d_model, d_ff], G = 128
    BufferView consts;         // >= dq_shared_nax_consts_bytes(tokens), filled once by dq_shared_nax_fill_consts
    BufferView xt;             // BF16 [tokens, x_stride] x~ (BF16 route / rollback; REQUIRED)
    BufferView x_q;            // INT8 [tokens, xq_stride] (a8)
    BufferView x_sx;           // F32 [tokens, d_model / 128] (a8)
    BufferView sign_bits;      // σ of the shared down act group (sign_mode 1 only)
    BufferView workspace;      // >= dq_moe_nax_workspace_bytes(tokens, 1, 1, d_model, d_ff)
    uint32_t   tokens    = 0;
    uint32_t   d_model   = 0;
    uint32_t   d_ff      = 0;
    uint32_t   x_stride  = 0;  // 0 => d_model
    uint32_t   xq_stride = 0;  // 0 => d_model
    uint32_t   bits_gu   = 8;  // 8 | 4 (the ref's bits_gu)
    uint32_t   bits_dn   = 8;  // 8 | 4 (the ref's bits_dn)
    uint32_t   sign_mode = 2;
    uint64_t   seed      = 0;
    bool       a8        = false;
};
// consts = I32 zeros [tokens] (expert ids) at 0, BF16 1.0 [tokens] (weights) at dq_shared_nax_weights_off(tokens).
inline uint64_t dq_shared_nax_weights_off(uint32_t tokens) noexcept {
    return (uint64_t(tokens) * 4u + 255u) & ~uint64_t(255u);
}
inline uint64_t dq_shared_nax_consts_bytes(uint32_t tokens) noexcept {
    return dq_shared_nax_weights_off(tokens) + uint64_t(tokens) * 2u;
}
void dq_shared_nax_fill_consts(void* host_ptr, uint32_t tokens) noexcept;

// DynamoQ WHT-INT8 lm_head -> Q4-g64 draft / HeadScreen operand (rotated basis).
struct DqHeadQ4QuantArgs {
    BufferView q;              // INT8 [vocab, d]
    BufferView s;              // F16 | BF16 [vocab, d / group_size]
    BufferView q4;             // U8 [vocab, d / 2]
    BufferView scales;         // F16 [vocab, d / 64]
    BufferView err;            // optional F32 [vocab] L2 error bound for exact HeadScreen
    uint32_t   vocab      = 0;
    uint32_t   d          = 0;
    uint32_t   group_size = 128;
    bool       scale_bf16 = false;
};

// Exact greedy DynamoQ WHT-INT8 lm_head for one row: Q4-g64 screen -> candidates (<= 64) -> IEEE-strict INT8 gather
// -> argmax. out_id / out_val are bit-identical to dyn_dq_gemv_i8 (S=1, Q=1) + qw4_argmax over the full vocabulary.
struct DqHeadScreenArgs {
    BufferView xt;             // FP32 [d] pre-rotated hidden state H_128(σ_lm ⊙ x)
    BufferView wq, ws;         // INT8 [vocab, d], F16|BF16 [vocab, d / group_size]
    BufferView q4, scales, err;// dq_head_quantize_q4_g64 (with err) outputs
    // scratch
    BufferView hi;             // F32 [vocab]
    BufferView blk;            // U32 [head_screen_blocks(vocab)]
    BufferView cand;           // U32 [kHeadScreenChunks, kHeadScreenCap]
    BufferView ccnt;           // U32 [kHeadScreenChunks]
    BufferView list;           // U32 [kHeadScreenCap]
    BufferView hdr;            // U32 [4] {count, fallback, n_candidates, 0}
    BufferView indirect;       // U32 [3] indirect threadgroup counts
    BufferView z;              // F32 [vocab] gathered logits
    // outputs
    BufferView out_id;         // I32 [1]
    BufferView out_val;        // F32 [1]
    BufferView out_info;       // U32 [2] {fallback, n_candidates}
    uint32_t   vocab          = 0;
    uint32_t   d              = 0;      // 512 / 1024 / 2048
    uint32_t   group_size     = 128;    // 64 | 128
    bool       scale_bf16     = false;
    bool       force_fallback = false;
};

// Phase H: Fused greedy DynamoQ WHT-INT8 lm_head + argmax (R = 1..4).
struct DqLmHeadArgmaxArgs {
    BufferView w, scales, xt;   // INT8 [n, k], F16|BF16 [n, k / group_size], FP32 [rows, x_stride]
    BufferView scratch;         // >= dq_lm_head_argmax_scratch_bytes(rows, n)
    BufferView out_id, out_val; // I32 [rows], F32 [rows]
    uint32_t   rows       = 1;  // 1..4
    uint32_t   n          = 0;
    uint32_t   k          = 0;
    uint32_t   group_size = 128;
    uint32_t   x_stride   = 0;   // 0 => k
    bool       scale_bf16 = false;
};

// Phase I: IEEE-strict fused RMSNorm + WHT-128 (0-bit == rmsnorm + dyn_dq_wht128_rows).
struct RmsNormWhtArgs {
    BufferView x, w, sign_bits, out; // BF16 x/w, U32 sign_bits (sign_mode==1), FP32 or BF16 out
    uint32_t   rows         = 1;
    uint32_t   n_seg        = 1;
    uint32_t   seg_len      = 0;     // multiple of 128
    uint32_t   x_row_stride = 0;
    uint32_t   x_seg_stride = 0;
    uint32_t   y_row_stride = 0;
    uint32_t   y_seg_stride = 0;
    uint32_t   w_len        = 0;
    bool       add_one      = true;
    float      eps          = kRmsEps;
    uint32_t   sign_mode    = 2;
    uint64_t   seed         = 0;
    bool       out_bf16     = false;
};

// Phase I: fused Q4-g64 GEMV + block top-16 Stage 1 -> existing LogitsTop16Stage2 (R = 1..7, vocab <= 262144).
struct HeadQ4Top16Args {
    BufferView x, q4, scales; // BF16 [rows, d], U8 [vocab, d/2], F16 [vocab, d/64]
    BufferView blk_val, blk_id, out_val, out_id; // same views as LogitsTop16Args
    uint32_t   rows  = 1;
    uint32_t   vocab = 0;
    uint32_t   d     = 0;     // 512 / 1024 / 2048
};

// Phase I: Q2-g64 MTP draft head (143.0 MB at Qwen4 248320x2048 vs 270.2 MB Q4-g64).
inline constexpr uint64_t head_q2_bytes(uint32_t vocab, uint32_t d) { return uint64_t(vocab) * d / 4u; }
inline constexpr uint64_t head_q2_total_bytes(uint32_t vocab, uint32_t d) {
    return head_q2_bytes(vocab, d) + head_q4_scale_bytes(vocab, d);
}
static_assert(head_q2_bytes(248320, 2048) == 127139840ull && head_q2_total_bytes(248320, 2048) == 143032320ull,
              "Q2-g64 lm_head footprint at Qwen4 geometry (143.0 MB)");

struct HeadQ2QuantArgs {
    BufferView w, q2, scales; // BF16 [vocab, d], U8 [vocab, d/4], F16 [vocab, d/64]
    uint32_t   vocab = 0;
    uint32_t   d     = 0;
};

struct DqHeadQ2QuantArgs {
    BufferView q, s, q2, scales; // INT8 [vocab, d], F16|BF16 [vocab, d/group_size], Q2 outputs
    uint32_t   vocab      = 0;
    uint32_t   d          = 0;
    uint32_t   group_size = 128;
    bool       scale_bf16 = false;
};

struct HeadQ2ArgmaxArgs {
    BufferView x, q2, scales, blk_val, blk_id, out_id, out_val;
    uint32_t   vocab = 0;
    uint32_t   d     = 0; // 512 / 1024 / 2048
};

// Phase N: coarse-to-fine full-vocabulary MTP draft head. Q1-g64 sign code (bit = sign of w clear, LSB-first) + one
// F16 mean|w| per 64 columns (79.5 MB + 15.9 MB at 248320 x 2048) screens every row with a popcount dot; the
// per-block winners are reranked IN PLACE with the exact Q4-g64 row code (head_quantize_q4_g64 table, same basis)
// and reduced by the unchanged qw4_head_q4_argmax_stage2. Whenever the full-vocab Q4 argmax row survives stage 1 the
// draft is 0-bit the full Q4 argmax; a draft is only a proposal (the verify frame decides every emitted token).
inline constexpr uint64_t head_q1_bytes(uint32_t vocab, uint32_t d) { return uint64_t(vocab) * d / 8u; }
inline constexpr uint32_t kHeadQ1XqWords = 20u;  // per 64-group of x: 16 bit-plane words, s_x, C, bad, 0
inline constexpr uint64_t head_q1_xq_bytes(uint32_t d) { return uint64_t(d / 64u) * kHeadQ1XqWords * 4u; }
static_assert(head_q1_bytes(248320, 2048) == 63569920ull && head_q4_scale_bytes(248320, 2048) == 15892480ull,
              "Q1-g64 lm_head footprint at Qwen4 geometry (63.6 MB codes + 15.9 MB scales)");

enum class HeadQ1Mode : uint32_t {
    Top2B128 = 0,  // default: top-2 per 128-row block, 2 * ceil(V / 128) candidates (100% planted recall)
    Top1B256 = 1,  // DYNAMO_P6N_Q1_TOP1=1: top-1 per 256-row block, ceil(V / 256) candidates
};
inline constexpr uint32_t head_q1_cands(uint32_t vocab, HeadQ1Mode m) {
    return m == HeadQ1Mode::Top1B256 ? (vocab + 255u) / 256u : 2u * ((vocab + 127u) / 128u);
}
// Scratch bound valid for both modes.
inline constexpr uint32_t head_q1_max_cands(uint32_t vocab) { return 2u * ((vocab + 127u) / 128u); }
// Rerank threadgroups (qw4_head_q4_rerank_stage2_c*_s1: 8 candidates per threadgroup) == stage-2 inputs.
inline constexpr uint32_t head_q1_rerank_blocks(uint32_t n_cand) { return (n_cand + 7u) / 8u; }
static_assert(head_q1_max_cands(248320) == 3880u && head_q1_rerank_blocks(3880u) <= head_q4_blocks(248320),
              "Q1 rerank stage-2 blocks fit the Q4 draft-head blk scratch");

struct HeadQ1QuantArgs {
    BufferView w;              // BF16 [vocab, d] (16-byte aligned)
    BufferView q1;             // U8 [vocab, d / 8]   (head_q1_bytes, 8-byte aligned)
    BufferView scales;         // F16 [vocab, d / 64] (head_q4_scale_bytes)
    uint32_t   vocab = 0;
    uint32_t   d     = 0;      // % 64 == 0
};

// DynamoQ WHT-INT8 lm_head -> Q1-g64 in the SAME rotated basis (consumers rotate x with σ_lm first).
struct DqHeadQ1QuantArgs {
    BufferView q;              // INT8 [vocab, d] (16-byte aligned)
    BufferView s;              // F16 | BF16 [vocab, d / group_size]
    BufferView q1;             // U8 [vocab, d / 8]
    BufferView scales;         // F16 [vocab, d / 64]
    uint32_t   vocab      = 0;
    uint32_t   d          = 0; // % 64 == 0 and % group_size == 0
    uint32_t   group_size = 128; // 64 | 128
    bool       scale_bf16 = false;
};

// prep_x | stage 1 (Q1 block winners) | exact Q4 rerank | stage 2 -> ONE row's draft id / approximate logit.
struct HeadQ1RerankArgs {
    BufferView x;                  // BF16 [d] (16-byte aligned; rotated for a DynamoQ head)
    BufferView q1, q1_scales;      // head_quantize_q1_g64 / dq_head_quantize_q1_g64 outputs
    BufferView q4, q4_scales;      // head_quantize_q4_g64 / dq_head_quantize_q4_g64 outputs (same basis)
    BufferView xq;                 // U32 [d / 64, kHeadQ1XqWords] scratch (head_q1_xq_bytes)
    BufferView cand_id, cand_val;  // U32 / F32 [head_q1_cands(vocab, mode)] scratch
    BufferView blk_val, blk_id;    // F32 / U32 [head_q1_rerank_blocks(n_cand)] scratch
    BufferView out_id;             // I32 [1]
    BufferView out_val;            // F32 [1] approximate (Q4) logit
    uint32_t   vocab = 0;
    uint32_t   d     = 0;          // 512 / 1024 / 2048
    HeadQ1Mode mode  = HeadQ1Mode::Top2B128;
};

// Phase N fused MTP input projection (qw4_mtp_fc_hc_write_r1 / _r1n2, IEEE-strict, 0-bit):
//   mehat[r] = rA(fc_e . men[r]);  X[r, s] = qw4_hc_write_elem(rA(fc_h . mn[r * hc + s]), mehat[r], inj[r, s])
// == bf16_gemv(fc_e) + bf16_gemv(fc_h, n * hc rows) + hc_write, in ONE dispatch.
struct MtpFcHcWriteArgs {
    BufferView men;            // BF16 [rows, x_stride]       normed embedding rows
    BufferView mn;             // BF16 [rows * hc, x_stride]  normed hidden streams
    BufferView fc_e;           // BF16 [d, d] fc_embedding
    BufferView fc_h;           // BF16 [d, d] fc_hidden
    BufferView x;              // out BF16 [rows, x_row_stride] HC streams
    BufferView mehat;          // out BF16 [rows, d] (dense)
    BufferView inj;            // BF16 [rows, inj_stride]
    uint32_t   rows         = 1;   // 1..8
    uint32_t   d_model      = 0;   // % 8 == 0
    uint32_t   hc_count     = 4;   // 1..4
    uint32_t   x_stride     = 0;   // 0 => d_model (% 8 == 0)
    uint32_t   x_row_stride = 0;   // 0 => hc_count * d_model
    uint32_t   inj_stride   = 0;   // 0 => hc_count
};
constexpr uint64_t dq_lm_head_argmax_scratch_bytes(uint32_t rows, uint32_t n) noexcept {
    const uint64_t blks = (n + 31u) / 32u;
    const uint64_t bsz = (uint64_t(rows) * blks * 4u + 255u) & ~255ull;
    return 2u * bsz;
}

// Stage E-3: 0-bit WHT-128 fused epilogue kernels.
struct RmsNormGatedWhtArgs {
    BufferView x, z, w;        // BF16: [rows, heads*128], [rows, heads*128], [128]
    BufferView sign_bits;      // U32 [(heads*128)/32] when sign_mode == 1
    BufferView out;            // FP32 or BF16 [rows, out_stride]
    uint32_t   rows         = 1;
    uint32_t   heads        = 32;
    uint32_t   x_row_stride = 0;
    uint32_t   z_row_stride = 0;
    uint32_t   out_stride   = 0;
    uint32_t   sign_mode    = 2;
    uint64_t   seed         = 0;
    bool       out_bf16     = false;
    float      eps          = kRmsEps;
};

struct SwigluWhtArgs {
    BufferView g, u;           // BF16 [rows, n]
    BufferView sign_bits;      // U32 [n/32] when sign_mode == 1
    BufferView out;            // FP32 or BF16 [rows, out_stride]
    uint32_t   rows         = 1;
    uint32_t   n            = 0;  // multiple of 128
    uint32_t   g_stride     = 0;
    uint32_t   u_stride     = 0;
    uint32_t   out_stride   = 0;
    uint32_t   sign_mode    = 2;
    uint64_t   seed         = 0;
    bool       out_bf16     = false;
};

// Stage E-4: fused DynamoQ down + combine + optional shared expert + HcWrite (0-bit == dq_moe_down + moe_combine).
struct DqMoeDownCombineArgs {
    BufferView refs;             // Qw4DqExpertRef [n_experts]
    BufferView ht;               // FP32 [rows * top_k, d_ff]
    BufferView ids;              // I32 [rows * top_k]
    BufferView weights;          // BF16 [rows * top_k]
    BufferView shared;           // BF16 [rows, shared_stride] (when has_shared_buf)
    BufferView sh_q;             // U8 [d_model, sh_d_ff * bits / 8] (when has_shared_dq)
    BufferView sh_s;             // F16 | BF16 [d_model, sh_d_ff / sh_group] (when has_shared_dq)
    BufferView sh_ht;            // FP32 [rows, sh_d_ff] (when has_shared_dq)
    BufferView shared_gate;      // BF16 [rows, gate_stride] (when has_shared_buf || has_shared_dq)
    BufferView out;              // BF16 [rows, out_stride]
    BufferView hc_x;             // BF16 [rows, hc_row_stride] (when hc_fuse)
    BufferView hc_inj;           // BF16 [rows, inj_stride] (when hc_fuse)
    uint32_t   bits          = 8;  // 8 | 4
    uint32_t   rows          = 1;
    uint32_t   top_k         = 8;
    uint32_t   d_model       = 0;
    uint32_t   d_ff          = 0;
    uint32_t   n_experts     = 0;
    uint32_t   out_stride    = 0;
    uint32_t   shared_stride = 0;
    uint32_t   gate_stride   = 1;
    uint32_t   sh_d_ff       = 0;
    uint32_t   sh_group      = 128;
    uint32_t   sh_bits       = 0;      // has_shared_dq: shared down bits (0 => bits; may differ only when bits == 2)
    bool       sh_bf16       = false;
    bool       has_shared_buf = false;
    bool       has_shared_dq  = false;
    bool       hf_bitwise    = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0;
    uint32_t   inj_stride    = 0;
};

struct MtpTopkArgs;  // P6Q fused top-B MTP draft head args (models/qwen4/qwen4_mtp_tree.hpp)

// ---------------------------------------------------------------------------------------------------------
// Pipeline cache + dispatchers
// ---------------------------------------------------------------------------------------------------------
class Qwen4Kernels final {
public:
    Status init(MetalDevice& dev);
    bool   ready() const noexcept { return ready_; }
    const MetalPipeline& pipeline(Kernel k) const noexcept { return pipes_[static_cast<size_t>(k)]; }

    // Dense / FP8 GEMV
    Status bf16_gemv(MetalCommandStream& s, const Bf16GemvArgs& a) const;
    Status fp8b128_gemv(MetalCommandStream& s, const Fp8GemvArgs& a) const;

    // MoE
    Status moe_route(MetalCommandStream& s, const MoeRouteArgs& a) const;
    Status moe_union(MetalCommandStream& s, const MoeUnionArgs& a) const;
    Status moe_gate_up(MetalCommandStream& s, const MoeGateUpArgs& a) const;
    Status moe_down(MetalCommandStream& s, const MoeDownArgs& a) const;
    Status swiglu(MetalCommandStream& s, const SwigluArgs& a) const;
    Status moe_combine(MetalCommandStream& s, const MoeCombineArgs& a) const;
    Status moe_layer(MetalCommandStream& s, const MoeLayerArgs& a) const;

    // Norms / HC / RoPE
    Status rmsnorm(MetalCommandStream& s, const RmsNormArgs& a) const;
    Status rmsnorm_gated(MetalCommandStream& s, const GatedNormArgs& a) const;
    Status hc_read(MetalCommandStream& s, const HcReadArgs& a) const;
    Status hc_write(MetalCommandStream& s, const HcWriteArgs& a) const;
    Status embed_hc_init(MetalCommandStream& s, const EmbedArgs& a) const;
    Status rope64(MetalCommandStream& s, const RopeArgs& a) const;

    // Gated DeltaNet
    Status gdn_conv(MetalCommandStream& s, const GdnConvArgs& a) const;
    Status ring_commit(MetalCommandStream& s, const RingCommitArgs& a) const;
    Status gdn_gates(MetalCommandStream& s, const GdnGatesArgs& a) const;
    Status gdn_recurrent(MetalCommandStream& s, const GdnRecurrentArgs& a) const;
    Status gdn_replay(MetalCommandStream& s, const GdnReplayArgs& a) const;
    Status gdn_chunk(MetalCommandStream& s, const GdnChunkArgs& a) const;

    // QSA + attention
    Status qsa_compress(MetalCommandStream& s, const QsaCompressArgs& a) const;
    Status qsa_tail_commit(MetalCommandStream& s, const QsaTailCommitArgs& a) const;
    Status qsa_score(MetalCommandStream& s, const QsaScoreArgs& a) const;
    Status qsa_topk(MetalCommandStream& s, const QsaTopkArgs& a) const;
    Status kv_append(MetalCommandStream& s, const KvAppendArgs& a) const;
    Status attn_decode(MetalCommandStream& s, const AttnArgs& a) const;
    Status attn_ref(MetalCommandStream& s, const AttnArgs& a) const;

    // PLE
    Status ple_ngram_ids(MetalCommandStream& s, const PleIdsArgs& a) const;
    Status ple_gather(MetalCommandStream& s, const PleGatherArgs& a) const;
    Status ple_gate(MetalCommandStream& s, const PleGateArgs& a) const;
    Status ple_conv(MetalCommandStream& s, const PleConvArgs& a) const;
    Status ple_layer(MetalCommandStream& s, const PleLayerArgs& a) const;

    // Sampling
    Status argmax(MetalCommandStream& s, const ArgmaxArgs& a) const;
    Status sample(MetalCommandStream& s, const SampleArgs& a) const;
    // P6R: fused draw + exact draft probabilities (see SampleAndProbsArgs). Optional pipeline resolved in init(): when
    // sample_and_probs_ready() is false the call fails (callers keep qw4_sample + the CPU softmax).
    Status sample_and_probs(MetalCommandStream& s, const SampleAndProbsArgs& a) const;
    bool   sample_and_probs_ready() const noexcept { return p6r_sample_probs_ok_; }
    Status spec_verify_mode_b(MetalCommandStream& s, const ModeBArgs& a) const;
    // Wave 2 multi-TG sampler scratch: rows (K + 1 for Mode B) x n_seq x kSampleMtgBytesPerRow. The default covers
    // sample_and_probs at 16 rows and a 1-sequence Mode B with K <= 15 (33,280 B).
    static constexpr uint64_t sample_scratch_bytes(uint32_t max_rows = kSampleProbsMaxRows,
                                                   uint32_t max_seqs = 1) noexcept {
        return uint64_t(max_rows > 0u ? max_rows : 1u) * uint64_t(max_seqs > 0u ? max_seqs : 1u) *
               kSampleMtgBytesPerRow;
    }
    bool sampler_mtg_ready() const noexcept { return p6r_mtg_ok_; }
    // True when a call with this shape and scratch takes the multi-TG route (pipelines resolved, opts
    // p6r_fast_sampler, rows 1..16, vocab >= kSampleMtgMinVocab, scratch valid / 16-B aligned / large enough).
    bool sampler_mtg_eligible(uint32_t rows, uint32_t vocab, uint32_t n_seq, const BufferView& scratch) const noexcept;
    Status philox_fill(MetalCommandStream& s, const PhiloxArgs& a) const;

    // ---- M3 decode optimisation ----
    // Runtime switches (initialised from the DYNAMO_NO_QW4_* env flags in init()).
    const Qwen4KernelOpts& opts() const noexcept { return opts_; }
    void set_opts(const Qwen4KernelOpts& o) noexcept { opts_ = o; }

    // Batched / verify BF16 GEMV over any row count (16-row roofline dispatches; K % 8 tails allowed).
    Status bf16_gemv_batch(MetalCommandStream& s, const Bf16GemvArgs& a) const;
    Status moe_down_combine(MetalCommandStream& s, const MoeDownCombineArgs& a) const;
    // E4M3 decode probe (G0): out_m2 / out_m3 F32 [256].
    Status e4m3_probe(MetalCommandStream& s, const BufferView& out_m2, const BufferView& out_m3) const;
    Status qsa_index(MetalCommandStream& s, const QsaIndexArgs& a) const;
    Status attn_decode_batch(MetalCommandStream& s, const AttnBatchArgs& a) const;
    Status gdn_recurrent_batch(MetalCommandStream& s, const GdnRecurrentBatchArgs& a) const;
    Status head_quantize_fp8(MetalCommandStream& s, const HeadQuantArgs& a) const;
    Status head_screen_argmax(MetalCommandStream& s, const HeadScreenArgs& a) const;
    // MTP layer QSA compression: groups over the cache index (a.pos0 = cache row of k_rows[0]), compressed key
    // roped at 4g + rope_offset. a.pos_offset must be 0.
    Status mtp_qsa_compress(MetalCommandStream& s, const QsaCompressArgs& a, uint32_t rope_offset) const;

    // ---- M4 decode optimisation ----
    Status hc_up_mix(MetalCommandStream& s, const HcUpMixArgs& a) const;
    Status hc_lowrank_act(MetalCommandStream& s, const HcLowrankActArgs& a) const;
    Status hc_mix(MetalCommandStream& s, const HcMixArgs& a) const;
    Status hc_mix_wht128(MetalCommandStream& s, const HcMixWhtArgs& a) const;
    Status gdn_conv_batch(MetalCommandStream& s, const GdnConvBatchArgs& a) const;
    Status ple_conv_batch(MetalCommandStream& s, const PleConvBatchArgs& a) const;
    Status kv_append_batch(MetalCommandStream& s, const KvAppendBatchArgs& a) const;
    // Test / paired-ABBA hooks: dispatch ONE specific roofline variant (same validation as the auto path).
    //   bf16_gemv_pinned: any Bf16GemvRf* kernel (rows <= that variant's RMAX, aligned unless Bf16GemvRfUa).
    //   moe_down_combine_pinned: any MoeDownCombineRf* kernel (rows <= that variant's RMAX).
    Status bf16_gemv_pinned(MetalCommandStream& s, const Bf16GemvArgs& a, Kernel k) const;
    Status moe_down_combine_pinned(MetalCommandStream& s, const MoeDownCombineArgs& a, Kernel k) const;

    // ---- M5 decode optimisation ----
    // bf16_gemv_pinned with opts().m5_gemv_2d dispatches ONE 2D grid (row tiles of the variant's RMAX) instead of
    // the host loop. Exact batched greedy lm_head (R = 1..16):
    Status head_screen_argmax_batch(MetalCommandStream& s, const HeadScreenBatchArgs& a) const;
    // Approximate Q4-g64 MTP draft head (engine gate: opts().m5_q4_draft).
    Status head_quantize_q4_g64(MetalCommandStream& s, const HeadQ4QuantArgs& a) const;
    Status head_q4_argmax(MetalCommandStream& s, const HeadQ4ArgmaxArgs& a) const;
    Status head_q4_shortlist_build(MetalCommandStream& s, const HeadQ4ShortlistBuildArgs& a) const;
    Status head_q4_shortlist_argmax(MetalCommandStream& s, const HeadQ4ShortlistArgmaxArgs& a) const;
    // P6b DFlash2 fast draft head + GPU top-16.
    Status head_quantize_q4_g64_plain8(MetalCommandStream& s, const HeadQ4Plain8QuantArgs& a) const;
    Status head_q4_gemv(MetalCommandStream& s, const HeadQ4GemvArgs& a) const;
    Status logits_top16(MetalCommandStream& s, const LogitsTop16Args& a) const;
    // 0-bit fusions / batched descriptors.
    Status rmsnorm_rope64(MetalCommandStream& s, const RmsNormRopeArgs& a) const;
    Status qsa_compress_batch(MetalCommandStream& s, const QsaCompressBatchArgs& a) const;
    Status qsa_tail_commit_batch(MetalCommandStream& s, const QsaTailCommitBatchArgs& a) const;
    Status gdn_replay_all(MetalCommandStream& s, const GdnReplayAllArgs& a) const;
    Status ring_commit_all(MetalCommandStream& s, const RingCommitAllArgs& a) const;
    Status qsa_tail_commit_all(MetalCommandStream& s, const QsaTailCommitAllArgs& a) const;

    // ---- P6 Phase C: DynamoQ ----
    // dq_moe = gate_up (per present bucket, direct grid.y = P, one pair per threadgroup) | barrier | down (direct);
    // P > 64 with a plan view (or flags & USE_PLAN): plan | barrier | gate_up | barrier | down. Identical results.
    // Writes y_e [P, D] only; the caller runs moe_combine (+ shared expert + HcWrite) after a barrier.
    Status dq_moe_plan(MetalCommandStream& s, const DqMoeArgs& a) const;
    Status dq_moe_gate_up(MetalCommandStream& s, const DqMoeArgs& a) const;
    Status dq_moe_down(MetalCommandStream& s, const DqMoeArgs& a) const;
    Status dq_moe(MetalCommandStream& s, const DqMoeArgs& a) const;
    uint32_t dq_moe_gate_up_threads() const noexcept;  // resolved gate_up width (1024 expected; tests / bench report)
    Status dq_head_quantize_q4_g64(MetalCommandStream& s, const DqHeadQ4QuantArgs& a) const;
    Status dq_head_screen_argmax(MetalCommandStream& s, const DqHeadScreenArgs& a) const;
    Status dq_lm_head_argmax(MetalCommandStream& s, const DqLmHeadArgmaxArgs& a) const;
    Status gdn_recurrent_gates(MetalCommandStream& s, const GdnRecurrentGatesArgs& a) const;
    Status gdn_recurrent_batch_gates(MetalCommandStream& s, const GdnRecurrentBatchGatesArgs& a) const;
    Status attn_decode_wht128(MetalCommandStream& s, const AttnArgs& a, const AttnWhtArgs& w) const;
    Status attn_decode_batch_wht128(MetalCommandStream& s, const AttnBatchArgs& a, const AttnWhtArgs& w) const;
    Status rmsnorm_gated_wht128(MetalCommandStream& s, const RmsNormGatedWhtArgs& a) const;
    Status swiglu_wht128(MetalCommandStream& s, const SwigluWhtArgs& a) const;
    Status dq_moe_down_combine(MetalCommandStream& s, const DqMoeDownCombineArgs& a) const;
    // ---- Phase I ----
    Status gdn_conv_recurrent_gates(MetalCommandStream& s, const GdnConvRecurrentGatesArgs& a) const;
    Status gdn_conv_recurrent_batch_gates(MetalCommandStream& s, const GdnConvRecurrentBatchGatesArgs& a) const;
    Status rmsnorm_wht128(MetalCommandStream& s, const RmsNormWhtArgs& a) const;
    Status head_q4_top16(MetalCommandStream& s, const HeadQ4Top16Args& a) const;
    Status head_quantize_q2_bf16(MetalCommandStream& s, const HeadQ2QuantArgs& a) const;
    Status dq_head_quantize_q2(MetalCommandStream& s, const DqHeadQ2QuantArgs& a) const;
    Status head_q2_argmax(MetalCommandStream& s, const HeadQ2ArgmaxArgs& a) const;
    // ---- Phase N ----
    // Q1-g64 draft-head quantisers (BF16 lm_head / DynamoQ rotated INT8 lm_head) and the full coarse-to-fine pick:
    // prep_x | barrier | Q1 stage 1 | barrier | Q4 rerank (_s1) | barrier | qw4_head_q4_argmax_stage2.
    Status head_quantize_q1_g64(MetalCommandStream& s, const HeadQ1QuantArgs& a) const;
    Status dq_head_quantize_q1_g64(MetalCommandStream& s, const DqHeadQ1QuantArgs& a) const;
    Status head_q1_rerank_argmax(MetalCommandStream& s, const HeadQ1RerankArgs& a) const;
    // Fused MTP fc_embedding + fc_hidden + HcWrite (rows == 1: _r1n2, rows 2..8: _r1; both 0-bit).
    Status mtp_fc_hc_write(MetalCommandStream& s, const MtpFcHcWriteArgs& a) const;
    // IEEE-strict register-tiled BF16 GEMM (8 x 16 tile / 128-thread threadgroup), 0-bit == bf16_gemv for every
    // (row, output) and every epilogue (out_f32 / BF16 / hc_fuse / hc_act). Needs K % 8 == 0, x_stride % 8 == 0 and
    // 16-byte aligned x / w. Any row count >= 1 (ABBA-measured for the M = 16..4096, N = 256 router).
    Status router_gemm_bf16_p6n(MetalCommandStream& s, const Bf16GemvArgs& a) const;
    // FAST NAX MoE prefill pipelines resolve lazily and OUTSIDE the all-or-nothing Kernel table (a miss only
    // disables this path; the FP8 / FITQ engines never call it).
    Status init_dq_nax(MetalDevice& dev);
    bool   dq_nax_ready() const noexcept { return dq_nax_ready_; }
    // scan | barrier | bucket | barrier | gather | barrier | gate_up (per bucket, indirect) | barrier | down.
    // The caller barriers, then runs Qwen4NaxKernels::moe_combine_inv(y_sorted, inv, ...).
    Status dq_moe_nax(MetalCommandStream& s, const DqMoeNaxArgs& a, BufferView* y_sorted, BufferView* inv) const;
    // ---- P6o routing queries (engine engagement counters / tests; each mirrors the dispatcher's decision) ----
    // dq_moe_nax runs qw4_dq_moe_nax_{scan,bucket}_p6o for this expert count (0-bit == scan_p6k + bucket).
    bool dq_moe_nax_uses_p6o_scan(uint32_t n_experts) const noexcept;
    // dq_moe_nax runs the P6P gate_up qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4} (0-bit == the P6K BM 16 gate_up).
    bool dq_moe_nax_uses_p6p_gate_up() const noexcept;
    // P6p: dq_moe_nax runs the P6P routed down qw4_dq_moe_nax_down_bm32_bn128_p6p_{i8,i4} (0-bit == the P6M down).
    bool dq_moe_nax_uses_p6p_down() const noexcept;
    // P6r: uniform-INT2 grouped NAX MoE prefill (qw4_dq_moe_prefill_nax_i2.metal, metal4.1 int2b_format).
    bool dq_moe_nax_i2_ready() const noexcept;
    // P6q: dq_moe_nax(a.a8 = true) runs the native A8 gate_up + A8 down on the P6K BM 16 gate_up + P6J BM 32 down tile
    // route (d_model <= 2048, d_ff <= 1024).
    bool dq_moe_nax_uses_a8(uint32_t d_model, uint32_t d_ff) const noexcept;
    bool dq_moe_nax_uses_a8_gu_only(uint32_t d_model, uint32_t d_ff) const noexcept;
    // P6r: tile rows of the V2 A8 gate_up dq_moe_nax(a8) runs for this routing size (16 | 32), 0 = P6Q gate_up (V2
    // rolled back / unavailable).
    uint32_t dq_moe_nax_a8_v2_bm(uint32_t n_assign, uint32_t n_experts) const noexcept;
    // P6u: gate_up variant the BF16 dq_moe_nax (a8 = false, non-INT2) runs for this routing size: 0 = P6P / earlier
    // route (P6U rolled back / unavailable / d_model > 2048 / not on the measured win range), 16 = bm16_p6u,
    // 17 = bm16k1_p6u (BM 16, one K-group per barrier), 32 = bm32_p6u.
    uint32_t dq_moe_nax_p6u_gu_bm(uint32_t n_assign, uint32_t n_experts, uint32_t d_model) const noexcept;
    // P6r shared expert on the NAX MoE prefill kernels (see DqSharedNaxArgs). y = the workspace's y_sorted view.
    Status dq_shared_nax(MetalCommandStream& s, const DqSharedNaxArgs& a, BufferView* y) const;
    bool   dq_shared_nax_uses_a8(uint32_t d_model, uint32_t d_ff) const noexcept;
    // P6r INT2 stream MoE (DynamoQ-Q3 decode / verify; rollback DYNAMO_NO_P6R_MOE_I2_OPT=1):
    //   dq_moe_gate_up_p6r_i2: uniform-INT2 gate_up layer (bucket_mask_gu == INT2) -> qw4_dq_moe_gu_p6r_i2{,_n1} into
    //     BF16 h [P, d_ff] | barrier | qw4_dq_moe_wht128 -> a.ht (FP32 h~) — 0-bit == qw4_dq_moe_gu_nowht_q1_i2 +
    //     qw4_dq_moe_wht128 (== qw4_dq_moe_gate_up_i2). `h` must not overlap x~ / h~.
    //   dq_moe_down_combine(bits = 2) -> qw4_dq_moe_dc_p6r_i2{,_sh4,_sh8}{,_n2} (0-bit == qw4_dq_moe_down_i2 +
    //     qw4_moe_combine with SHARED_BUF; SHARED_DQ with sh_bits 2 | 4 | 8, LG of the shared row == routed LG).
    bool   dq_moe_i2_uses_p6r() const noexcept;
    Status dq_moe_gate_up_p6r_i2(MetalCommandStream& s, const DqMoeArgs& a, const BufferView& h) const;
    // dq_lm_head_argmax(rows) runs the exact-R qw4_dq_lm_head_argmax_i8_p6o_r<rows> body (rows 5..8).
    bool dq_lm_head_argmax_uses_p6o(uint32_t rows) const noexcept;
    // qw4_dq_moe_gu_wht128_p6o_i8 (INT8 only; i4 / R >= 2 measured losers are never exposed): == qw4_dq_moe_gu_nowht_q1_i8
    // | barrier | qw4_dq_moe_wht128 in ONE dispatch, grid (d_ff / 128, P, 1) x dq_moe_gu_wht_p6o_threads(), buffers
    // 0 refs | 1 x~ F32 | 2 ids | 3 σ_dn SIGN_BITS (sign_mode 1) | 4 h~ F32 [P, d_ff] | 5 Qw4DqMoeParams. nullptr when
    // opts().p6o_moe_gu_wht is off or the pipeline is unavailable / below 512 threads.
    const MetalPipeline* dq_moe_gu_wht_p6o_i8() const noexcept;
    uint32_t             dq_moe_gu_wht_p6o_threads() const noexcept { return p6o_gu_wht_threads_; }
    // p6o_hc_decode routes (each 0-bit identical to the p6o-off dispatch it replaces):
    //   hc_read(a) runs qw4_hc_down_inj_gemv_p6o_r<rows> for W_dn (+ W_inj) (m4 fused HcRead, rows 1..8);
    //   hc_up_mix(a) runs qw4_hc_up_mix_p6o_r<rows>{,_tap} (rows 1..8, hc_count 4, rank 256, aligned);
    //   rmsnorm_gated_wht128(a) runs qw4_rmsnorm_gated_wht128_p6o (rows 1..8, 8-byte aligned x / z / w, row strides
    //   % 4 == 0; it LOSES at rows >= 64).
    bool hc_read_uses_p6o(const HcReadArgs& a) const noexcept;
    bool hc_up_mix_uses_p6o(const HcUpMixArgs& a) const noexcept;
    bool rmsnorm_gated_wht128_uses_p6o(const RmsNormGatedWhtArgs& a) const noexcept;

    // ---- P6 Phase D: R <= 16 tree verify GDN / PLE / Ring helpers ----
    static constexpr uint32_t kTree16KernelCount = 11;
    static constexpr std::array<const char*, kTree16KernelCount> kTree16KernelNames = {
        "qw4_gdn_conv_tree",     "qw4_gdn_recurrent_tree", "qw4_gdn_replay_tree",
        "qw4_ring_commit_tree",  "qw4_ple_conv_tree",      "qw4_qsa_compress_tree",
        "qw4_qsa_score_tree",    "qw4_attn_split_tree",    "qw4_attn_decode_tree",
        "qw4_kv_append_tree",    "qw4_gather_rows_bf16",
    };
    struct GdnConvTreeArgs {
        BufferView mixed, state_in, w, y;
        uint32_t rows = 1, channels = 0, x_stride = 0, y_stride = 0;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct GdnRecurrentTreeArgs {
        BufferView qkv, beta, g, state_in, out, state_out, tape;
        uint32_t rows = 1, hv = 32, hk = 16, qkv_stride = 0, tape_row_bytes = 0, trunk_leaf = 0;
        bool write_tape = false;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct GdnReplayTreeArgs {
        BufferView tape, state_in, state_out;
        uint32_t chain_len = 1, hv = 32, hk = 16, tape_row_bytes = 0;
        std::array<uint8_t, kMaxTreeRows> chain = {};
    };
    struct RingCommitTreeArgs {
        BufferView old_state, rows, new_state;
        uint32_t lags = 0, channels = 0, accepted = 1, src_row_bytes = 0, src_off_bytes = 0;
        std::array<uint8_t, kMaxTreeRows> chain = {};
    };
    struct PleConvTreeArgs {
        BufferView gn, ring_in, w, g, x, ple_out;
        uint32_t rows = 1, channels = 0, gn_stride = 0, g_stride = 0, x_stride = 0, ple_stride = 0;
        bool write_ple = false;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct QsaCompressTreeArgs {
        BufferView k_rows, tail, w, inv_freq, virt_pool;
        uint32_t rows = 1, pos0 = 0, k_stride = 0;
        float eps = 1e-6f;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct QsaScoreTreeArgs {
        BufferView q, pool, virt_pool, scores;
        uint32_t rows = 1, pos0 = 0, n_heads = 0, q_row_stride = 0, q_head_stride = 0, score_stride = 0;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct AttnDecodeTreeArgs {
        BufferView q, gate, k_pool, v_pool, page_table, sel, sel_count, tree_k, tree_v, slots, out;
        uint32_t rows = 1, pos0 = 0, heads = 0, hk = 0, head_dim = 0, page_tokens = 0, budget_groups = 0;
        uint32_t q_row_stride = 0, q_head_stride = 0, g_row_stride = 0, g_head_stride = 0, o_row_stride = 0,
                 o_head_stride = 0, sel_stride = 0;
        float scale = 0.0f;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    struct KvAppendTreeArgs {
        BufferView tree_k, tree_v, page_table, k_pool, v_pool;
        uint32_t accepted = 1, pos0 = 0, hk = 0, head_dim = 0, page_tokens = 0, k_row_stride = 0, v_row_stride = 0;
        std::array<uint8_t, kMaxTreeRows> chain = {};
    };
    struct GatherRowsArgs {
        BufferView src, dst;
        uint32_t accepted = 1, cols = 0, src_stride = 0, dst_stride = 0;
        std::array<uint8_t, kMaxTreeRows> chain = {};
    };
    // P6T fused tree GDN layer (qw4_gdn_conv_recurrent_tree_p6t, shaders/qwen4/qw4_gdn_tree_fuse.metal, IEEE-strict):
    // ONE dispatch, grid (4, hv) x 128, for R = 1..16 DFS-preorder nodes (any parent[] with parent[0] = -1 and
    // 0 <= parent[i] < i; the linear R = 9..16 route passes parent[i] = i - 1). Bitwise == gdn_conv_tree(mixed ->
    // conv_out) + strided copy(raw mixed rows 0..R-1 -> tape @ tape_mixed_off) + gdn_gates | barrier |
    // gdn_recurrent_tree(conv_out, beta, g): out [R, hv, 128], state_out (= node trunk_leaf's state; must not alias
    // state_in) and, with write_tape, tape rows 0..R-1 (k | v | g | beta | raw mixed). conv_state_in is only read (the
    // ring commit stays qw4_ring_commit_tree from the tape). C = 2 hk 128 + hv 128 (the default x_stride).
    // MEASURED LOSER (fleetq #19546, paired ABBA, 30 layers, Hk 16 / Hv 32, tape on; base / cand): linear
    // R = 8 / 9 / 12 / 16: 0.933 / 0.899 / 0.919 / 0.949x; trees R = 8 2bp 0.952x, R = 12 4bp 0.975x, R = 16 3bp
    // 0.990x, R = 16 7bp 0.995x. Diagnosis (fleetq #19550 breakdown arms): gdn_recurrent_tree is ~85-90% of the chain and
    // the whole parallel 3-dispatch prologue only ~150-165 us / 30 layers at R = 16, so fusion is capped near ~1.1x; the
    // fused kernel instead runs 0.81-0.94x vs gdn_recurrent_tree ALONE — its in-threadgroup conv (q / k recomputed by all
    // 4 slices x (Hv / Hk) heads = 8x redundant, serial on the critical path of only 128 threadgroups) costs MORE than
    // the parallel prologue it removes. Recommendation: do NOT fuse conv into the recurrence; keep the 4-dispatch chain
    // (the split prologue gdn_conv_gates_tree below is neutral, ~1.00x). Opt-in only (opts().p6t_gdn_tree_fuse).
    struct GdnConvRecurrentTreeArgs {
        BufferView mixed, conv_state_in, conv_w, a, b, a_log, dt_bias, state_in, state_out, out, tape;
        uint32_t rows = 1, hv = 32, hk = 16, x_stride = 0, a_stride = 0, b_stride = 0, tape_row_bytes = 0,
                 tape_mixed_off = 0, trunk_leaf = 0;
        bool write_tape = false;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    Status init_tree16(MetalDevice& dev);
    bool   tree16_ready() const noexcept { return tree16_ready_; }
    // Pipeline resolved (optional, by init_tree16) AND not rolled back (DYNAMO_NO_P6T_GDN_TREE_FUSE=1).
    bool   gdn_conv_recurrent_tree_ready() const noexcept {
        return tree16_ready_ && p6t_gdn_tree_fuse_ok_ && opts_.p6t_gdn_tree_fuse;
    }
    Status gdn_conv_recurrent_tree(MetalCommandStream& s, const GdnConvRecurrentTreeArgs& a) const;
    // P6T parallel tree prologue (qw4_gdn_conv_gates_tree_p6t): ONE dispatch, grid (ceil(C / 256), R) x 256, 0-bit ==
    // gdn_conv_tree(mixed -> y) + strided copy(raw mixed rows 0..R-1 -> tape @ tape_mixed_off, write_tape only) +
    // gdn_gates(a, b -> beta, g). The caller barriers and runs the unchanged gdn_recurrent_tree. MEASURED NEUTRAL
    // (fleetq #19550: split2 vs 4-dispatch 0.92..1.06x, prologue-only 1-dispatch vs 3-dispatch 0.94..1.03x — un-barriered
    // dispatches in one encoder are nearly free); not worth wiring unless a later ABBA shows >= 1.05x.
    struct GdnConvGatesTreeArgs {
        BufferView mixed, conv_state_in, conv_w, y, a, b, a_log, dt_bias, beta, g, tape;
        uint32_t rows = 1, channels = 0, hv = 32, x_stride = 0, y_stride = 0, a_stride = 0, b_stride = 0,
                 tape_row_bytes = 0, tape_mixed_off = 0;
        bool write_tape = false;
        std::array<int8_t, kMaxTreeRows> parent = {};
    };
    bool   gdn_conv_gates_tree_ready() const noexcept { return tree16_ready_ && p6t_conv_gates_ok_; }
    Status gdn_conv_gates_tree(MetalCommandStream& s, const GdnConvGatesTreeArgs& a) const;
    Status gdn_conv_tree(MetalCommandStream& s, const GdnConvTreeArgs& a) const;
    Status gdn_recurrent_tree(MetalCommandStream& s, const GdnRecurrentTreeArgs& a) const;
    Status gdn_replay_tree(MetalCommandStream& s, const GdnReplayTreeArgs& a) const;
    Status ring_commit_tree(MetalCommandStream& s, const RingCommitTreeArgs& a) const;
    Status ple_conv_tree(MetalCommandStream& s, const PleConvTreeArgs& a) const;
    Status qsa_compress_tree(MetalCommandStream& s, const QsaCompressTreeArgs& a) const;
    Status qsa_score_tree(MetalCommandStream& s, const QsaScoreTreeArgs& a) const;
    Status attn_decode_tree(MetalCommandStream& s, const AttnDecodeTreeArgs& a) const;
    Status kv_append_tree(MetalCommandStream& s, const KvAppendTreeArgs& a) const;
    Status gather_rows_bf16(MetalCommandStream& s, const GatherRowsArgs& a) const;

    // ---- P6Q Tree-MTP fused top-B MTP draft head (qw4_head_q1_rr_topk_p6q, shaders/qwen4/qw4_head_screen.metal) ----
    // Thin dispatcher over qwen4_mtp_tree.hpp's MtpTopkPipelines / encode_mtp_topk (prep x | Q1 block screen + exact
    // Q4 rerank top-B | stage 2). Optional: a missing pipeline / unsupported d leaves mtp_topk_ready() false and the
    // graph keeps the linear MTP chain. d_model in {512, 1024, 2048}, topb in {2, 4}.
    Status init_mtp_topk(MetalDevice& dev, uint32_t d_model, uint32_t topb);
    bool   mtp_topk_ready() const noexcept { return mtp_topk_ready_; }
    uint32_t mtp_topk_b() const noexcept { return mtp_topk_b_; }
    Status head_q1_rr_topk_p6q(MetalCommandStream& s, const MtpTopkArgs& a) const;

private:
    Status dq_moe_check(const DqMoeArgs& a) const;
    Status attn_common(MetalCommandStream& s, const AttnArgs& a, Kernel k, const AttnWhtArgs* w = nullptr) const;
    Status gemv_rf(MetalCommandStream& s, const Bf16GemvArgs& a) const;
    Status gemv_rf_dispatch(MetalCommandStream& s, const Bf16GemvArgs& a, uint32_t r0, uint32_t rr, Kernel kk) const;
    Status qsa_select_rows(MetalCommandStream& s, const BufferView& scores, const BufferView& sel,
                           const BufferView& sel_count, uint32_t rows, uint32_t pos0, uint32_t budget, uint32_t ss,
                           uint32_t sls, uint32_t nch) const;
    Status down_combine_dispatch(MetalCommandStream& s, const MoeDownCombineArgs& a, Kernel kk) const;
    Status hc_read_fused(MetalCommandStream& s, const HcReadArgs& a) const;
    Status attn_split(MetalCommandStream& s, const AttnArgs* a, const AttnBatchArgs* b,
                      const AttnWhtArgs* w = nullptr) const;
    bool   split_ok(const AttnArgs& a) const noexcept;

    std::array<MetalPipeline, static_cast<size_t>(Kernel::Count)> pipes_{};
    bool ready_ = false;
    std::array<MetalPipeline, kDqMoeNaxKernelCount> dq_nax_pipes_{};
    bool dq_nax_ready_ = false;
    // P6o optional pipelines (outside the all-or-nothing tables: a miss only disables that P6O route).
    MetalPipeline dq_nax_p6o_scan_{}, dq_nax_p6o_bucket_{};   // init_dq_nax
    bool          dq_nax_p6o_ready_ = false;
    std::array<MetalPipeline, 2> dq_nax_p6p_gu_{};  // qw4_dq_moe_nax_gate_up_gather_bm16_p6p_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6p_dn_{};  // qw4_dq_moe_nax_down_bm32_bn128_p6p_{i8,i4} (init_dq_nax)
    bool                         dq_nax_p6p_gu_ok_ = false, dq_nax_p6p_dn_ok_ = false;
    std::array<MetalPipeline, 2> dq_nax_p6q_a8_gu_{};  // qw4_dq_moe_nax_gate_up_gather_bm16_a8_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6q_a8_dn_{};  // qw4_dq_moe_nax_down_bm32_bn128_a8_{i8,i4} (init_dq_nax)
    bool                         dq_nax_p6q_a8_ok_ = false;
    std::array<MetalPipeline, 2> dq_nax_p6r_a8_gu16_{};  // qw4_dq_moe_nax_gate_up_gather_bm16_a8v2_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6r_a8_gu32_{};  // qw4_dq_moe_nax_gate_up_gather_bm32_a8v2_{i8,i4} (init_dq_nax)
    bool                         dq_nax_p6r_a8_ok_ = false;
    std::array<MetalPipeline, 2> dq_nax_p6w_a8bf_gu16_{}; // qw4_dq_moe_nax_gate_up_gather_bm16_a8bf_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6w_a8bf_gu32_{}; // qw4_dq_moe_nax_gate_up_gather_bm32_a8bf_{i8,i4} (init_dq_nax)
    bool                         dq_nax_p6w_a8bf_ok_ = false;
    std::array<MetalPipeline, 2> dq_nax_p6u_gu16_{};    // qw4_dq_moe_nax_gate_up_gather_bm16_p6u_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6u_gu16k1_{};  // qw4_dq_moe_nax_gate_up_gather_bm16k1_p6u_{i8,i4} (init_dq_nax)
    std::array<MetalPipeline, 2> dq_nax_p6u_gu32_{};    // qw4_dq_moe_nax_gate_up_gather_bm32_p6u_{i8,i4} (init_dq_nax)
    bool                         dq_nax_p6u_ok_ = false;
    MetalPipeline                dq_nax_p6r_i2_gu_{}, dq_nax_p6r_i2_dn_{}; // qw4_dq_moe_nax_{gate_up_gather_bm16,down_bm32_bn128}_p6p_i2
    bool                         dq_nax_p6r_i2_ok_ = false;
    std::array<MetalPipeline, 2> p6r_gu_i2_{};  // qw4_dq_moe_gu_p6r_i2_n1 (NRO 1), qw4_dq_moe_gu_p6r_i2 (NRO 2) (init)
    std::array<MetalPipeline, 6> p6r_dc_i2_{};  // qw4_dq_moe_dc_p6r_i2{,_n2,_sh4,_sh4_n2,_sh8,_sh8_n2} (init)
    MetalPipeline                p6r_wht128_{}; // qw4_dq_moe_wht128 (init)
    bool                         p6r_i2_ok_ = false;
    std::array<MetalPipeline, 4> p6o_lm_pipes_{};            // qw4_dq_lm_head_argmax_i8_p6o_r{5,6,7,8} (init)
    std::array<bool, 4>          p6o_lm_ok_{};
    MetalPipeline p6o_gu_wht_i8_{};                          // qw4_dq_moe_gu_wht128_p6o_i8 (init)
    uint32_t      p6o_gu_wht_threads_ = 0;                   // 1024 | 512 | 0 (unavailable)
    std::array<MetalPipeline, 8> p6o_hc_dn_{};               // qw4_hc_down_inj_gemv_p6o_r{1..8} (init)
    std::array<MetalPipeline, 8> p6o_hc_up_{}, p6o_hc_up_tap_{}; // qw4_hc_up_mix_p6o_r{1..8}{,_tap} (init)
    bool          p6o_hc_ok_ = false;                         // all 24 HcRead pipelines resolved
    MetalPipeline p6o_gnw_{};                                 // qw4_rmsnorm_gated_wht128_p6o (init)
    bool          p6o_gnw_ok_ = false;
    // P6p attention / QSA decode pipelines (init).
    std::array<MetalPipeline, QW4_MAX_ROWS> p6p_qsa_score_{}; // qw4_qsa_score_p6p_r{1..8}
    MetalPipeline                           p6p_attn_mr_{};   // qw4_attn_split_mr_p6p (BR = 2)
    MetalPipeline                           p6p_attn_swz_{};  // qw4_attn_split_swz_p6p
    bool          p6p_attn_ok_ = false;
    // P6R optional pipelines (init; a miss only disables that route).
    MetalPipeline p6r_sample_probs_{};                        // qw4_sample_and_probs
    bool          p6r_sample_probs_ok_ = false;
    // Wave 2 multi-TG sampler: chunk_stats, sample q, sample pick, Mode B chain + mass, Mode B pick (all-or-nothing).
    std::array<MetalPipeline, 5> p6r_mtg_{};
    bool                         p6r_mtg_ok_ = false;
    std::array<MetalPipeline, kTree16KernelCount> tree16_pipes_{};
    bool tree16_ready_ = false;
    MetalPipeline p6t_gdn_tree_fuse_{};  // qw4_gdn_conv_recurrent_tree_p6t (optional, init_tree16)
    bool          p6t_gdn_tree_fuse_ok_ = false;
    MetalPipeline p6t_conv_gates_{};     // qw4_gdn_conv_gates_tree_p6t (optional, init_tree16)
    bool          p6t_conv_gates_ok_ = false;
    std::array<MetalPipeline, 4> mtp_topk_pipes_{};  // P6Q: prep, stage 2, stage 1 (nr = 1), stage 1 (nr = 2)
    uint32_t mtp_topk_d_ = 0, mtp_topk_b_ = 0;
    bool     mtp_topk_ready_ = false;
    Qwen4KernelOpts opts_{};
    // Internal 2-slot scratch rings (adjacent un-barriered calls never share a slot).
    MetalBuffer attn_part_[2];      // split-KV partials: o F32 [16, 16, 64, 256] + (m, l) F32 [16, 16, 64, 2]
    MetalBuffer qsa_cand_[2];       // QSA candidates: key + g U32 [8, 64, 512] + count U32 [8, 64]
    mutable uint32_t attn_ring_ = 0;
    mutable uint32_t qsa_ring_  = 0;
};

static_assert(Qwen4Kernels::sample_scratch_bytes() == 33280u && Qwen4Kernels::sample_scratch_bytes(16) <= 64u * 1024u,
              "default multi-TG sampler scratch fits 64 KiB");

} // namespace dynamo::qwen4

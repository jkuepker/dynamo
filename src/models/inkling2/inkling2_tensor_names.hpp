#pragma once

// src/models/inkling2/inkling2_tensor_names.hpp — Canonical Inkling2 tensor names inside `.dynamo` bundles.
//
// Moved verbatim from v0.18.0 `include/dynamo/format.hpp` (roadmap Appendix A). The Inkling packers
// (`tools/packers/inkling2/pack_weights.py`) MUST emit exactly these names; `inkling2_weights` resolves
// them once at load into POD layer structs (never looked up in the hot path).
//
// INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`).
//
// Bundle flags (`kFlag*`) referenced below are `inkling2::DynamoBundleFlags` (inkling2_constants.hpp).
//
// ============================================================================
// Canonical Tensor Names inside Inkling2 `.dynamo` Bundles
// ============================================================================
// Global / Embeddings / Output:
//   "embed.weight"                         [200058, 2304] BF16 (padding trimmed)
//   "embed_norm.weight"                    [2304] BF16
//   "norm.weight"                          [2304] BF16
//   "unembed.weight"                       [200058, 2304] BF16 | P12_CODES (aux=P12_AUX) | FP8_E4M3 (aux=F32[V] scales)
//   "unembed.screen_fp8"                   [200058, 2304] FP8_E4M3 (when kFlagHasHeadScreen)
//   "unembed.screen_scale"                 [200058] F32
//   "unembed.screen_err_l2"                [200058] F32 (rigorous Cauchy-Schwarz + ULP error bound)
//
// AttnRes & Cross-Pass Queries (pre-scaled by D^(-0.5) when kFlagPreScaledQueries):
//   "attn_res.attn_queries.{0..22}"        [1, 2304] (local) or [3, 2304] (full idx 4,10,16,22) F32
//   "attn_res.mlp_queries.{0..23}"         [2304] F32
//   "attn_res.output_query"                [2304] F32
//   "layers.{6..17}.loop_msg_queries"      [4, 2304] F32 (order: attn/q, k, v, mlp)
//
// Per-Layer Attention (L in 0..23):
//   Native / P12 tiers (unified stacked in_proj in vLLM order q|r|gate|sink|k|v[|k_taps|v_taps]):
//     "layers.{L}.attn.in_proj.weight"     [8600|8664, 2304] BF16 | P12_CODES (aux=P12_AUX)
//   FP8Attn / Turbo tiers (kFlagSplitSensitiveAttn — independent scales, no shared-scale collapse):
//     "layers.{L}.attn.in_proj_main.weight"[8192, 2304] (q|gate|k|v) FP8_PerRow | NVFP4_AWQ_GPTQ
//     "layers.{L}.attn.in_proj_main.scale" [8192] F32 (FP8) or [8192, 144] FP8_E4M3 (NVFP4)
//     "layers.{L}.attn.in_proj_main.amax"  [4] F32 (NVFP4 subtensor amax for q,gate,k,v)
//     "layers.{L}.attn.wr_du.weight"       [384, 2304] FP8_PerRow | P12_CODES | BF16
//     "layers.{L}.attn.sink_proj.weight"   [24, 2304]  FP8_PerRow | P12_CODES | BF16
//     "layers.{F}.attn.kv_taps.weight"     [64, 2304]  BF16 | P12_CODES | FP8_PerRow (k_taps[32]|v_taps[32])
//   Shared across all tiers:
//     "layers.{L}.attn.wo_ud.weight"       [2304, 3072] BF16 | P12_CODES | FP8_PerRow | NVFP4_AWQ_GPTQ
//     "layers.{L}.attn.wo_ud.scale"        (companion scale if FP8/NVFP4)
//     "layers.{L}.attn.wo_ud.amax"         (companion F32 amax if NVFP4)
//     "layers.{L}.attn.q_l2_clip"          [24, 128] BF16
//     "layers.{L}.attn.rel_l2_clip"        [24, 16]  BF16
//     "layers.{L}.attn.rel_proj_t"         [1024, 16] BF16 (transposed from [16, 1024]!)
//     "layers.{S}.attn.norm"               [2304] BF16 (AWQ scales folded when kFlagAwqFoldedIntoNorm)
//     "layers.{F}.attn.{q,k,v}_norm"       [2304] BF16
//     "layers.{S}.attn.{k,v}_sconv"        [4, 1024] BF16 lag-major (lag 0 = current; reversed from checkpoint tap 3)
//     "layers.{F}.attn.{k,v}_sconv_static" [4, 1024] BF16 lag-major (lag 0 = current)
//     "layers.{L}.attn_sconv"              [4, 2304] BF16 lag-major (lag 0 = current; reversed from checkpoint tap 3)
//     "layers.{L}.mlp_sconv"               [4, 2304] BF16 lag-major (lag 0 = current; reversed from checkpoint tap 3)
//     "layers.{L}.mlp_norm"                [2304] BF16
//
// Loop Controllers (L in 6..17, s in {attn, k, v, mlp}):
//   "layers.{L}.ctrl.{s}.down"             [64, 4608]   BF16 | P12_CODES | FP8_PerRow
//   "layers.{L}.ctrl.{s}.gain"             [2304, 64]   BF16 | P12_CODES | FP8_PerRow
//   "layers.{L}.ctrl.{s}.forget"           [2304, 64]   BF16 | P12_CODES | FP8_PerRow
//
// MoE Router & Pre-Deinterleaved Experts (L in 0..23):
//   "layers.{L}.mlp.router.weight"         [128, 2304] BF16 (never 4-bit!)
//   "layers.{L}.mlp.router.bias"           [128] F32 (selection-only)
//   "layers.{L}.mlp.expert_perm"           [128] U32 (optional, when kFlagHotExpertSorted)
//   NVFP4 layers (L0-19, or L0-23 when kFlagCodaNvfp4):
//     "layers.{L}.mlp.w13.weight"          [128, 2304, 1152] FP4_E2M1_PACKED (de-interleaved gate|up)
//     "layers.{L}.mlp.w13.scale"           [128, 2304, 144]  FP8_E4M3
//     "layers.{L}.mlp.w13.amax"            [128] F32 (scalar_scale = 2688.0f)
//     "layers.{L}.mlp.w2.weight"           [128, 2304, 576]  FP4_E2M1_PACKED
//     "layers.{L}.mlp.w2.scale"            [128, 2304, 72]   FP8_E4M3
//     "layers.{L}.mlp.w2.amax"             [128] F32 (scalar_scale = 2688.0f)
//   MXFP8 layers (L20-23 default):
//     "layers.{L}.mlp.w13.weight"          [128, 2304, 2304] FP8_E4M3 (de-interleaved gate|up)
//     "layers.{L}.mlp.w13.scale"           [128, 2304, 72]   UE8M0
//     "layers.{L}.mlp.w2.weight"           [128, 2304, 1152] FP8_E4M3
//     "layers.{L}.mlp.w2.scale"            [128, 2304, 36]   UE8M0
//
// DSpark MTP7 Drafter (when kFlagHasDSpark):
//   "mtp.fuse_alpha"                       [4, 4] F32 (softmaxed fuse_weight)
//   "mtp.mask_embed"                       [2304] BF16
//   "mtp.norm"                             [2304] BF16
//   "mtp.layers.{0..2}.{input_norm,post_attn_norm,dflare_norm}" [2304] BF16
//   "mtp.layers.{0..2}.attn.{q_norm,k_norm,k_norm_ctx}"         [128] BF16
//   "mtp.layers.{0..2}.attn.{qkv,ctx_kv,o_proj}.weight"         (BF16 | FP8_PerRow | NVFP4_AWQ_GPTQ per draft_tier)
//   "mtp.layers.{0..2}.mlp.{gate_up,down}.weight"               (BF16 | FP8_PerRow | NVFP4_AWQ_GPTQ per draft_tier)
//   "mtp.markov.dflare_norm"               [2304] BF16
//   "mtp.markov.w1"                        [200058, 256] BF16
//   "mtp.markov.rnn_proj.weight"           [768, 5120] BF16 (cols: state[256]|w1[256]|h[2304]|f_rnn[2304])
//   "mtp.markov.rnn_proj.bias"             [768] BF16
//   "mtp.markov.fold_w"                    [200058, 256] BF16 (unembed @ hidden_out.weight, when kFlagHasFoldedMarkov)
//   "mtp.markov.fold_b"                    [200058] F32       (unembed @ hidden_out.bias, when kFlagHasFoldedMarkov)
//   Optional sub-1ms Q4/NVFP4 draft lm_head sidecar (draft_tier == NVFP4_Sidecar):
//     "mtp.draft_unembed.weight"           [200058, 1152] FP4_E2M1_PACKED
//     "mtp.draft_unembed.scale"            [200058, 144]  FP8_E4M3
//     "mtp.draft_unembed.amax"             [200058] F32 (or [1] F32; scalar_scale = 2688.0f)
//
// Notation: {L} = any layer 0..23, {S} = SWA (local) layer, {F} = full-attention layer {5, 11, 17, 23}.

namespace dynamo::inkling2::tensor_names {

// Fixed (non-templated) global tensor names. Per-layer names are formatted once at load from the
// catalog above.
inline constexpr const char* kEmbedWeight         = "embed.weight";
inline constexpr const char* kEmbedNormWeight     = "embed_norm.weight";
inline constexpr const char* kNormWeight          = "norm.weight";
inline constexpr const char* kUnembedWeight       = "unembed.weight";
inline constexpr const char* kUnembedScreenFp8    = "unembed.screen_fp8";
inline constexpr const char* kUnembedScreenScale  = "unembed.screen_scale";
inline constexpr const char* kUnembedScreenErrL2  = "unembed.screen_err_l2";
inline constexpr const char* kAttnResOutputQuery  = "attn_res.output_query";
inline constexpr const char* kMtpFuseAlpha        = "mtp.fuse_alpha";
inline constexpr const char* kMtpMaskEmbed        = "mtp.mask_embed";
inline constexpr const char* kMtpNorm             = "mtp.norm";
inline constexpr const char* kMtpMarkovDflareNorm = "mtp.markov.dflare_norm";
inline constexpr const char* kMtpMarkovW1         = "mtp.markov.w1";
inline constexpr const char* kMtpMarkovRnnProjW   = "mtp.markov.rnn_proj.weight";
inline constexpr const char* kMtpMarkovRnnProjB   = "mtp.markov.rnn_proj.bias";
inline constexpr const char* kMtpMarkovFoldW      = "mtp.markov.fold_w";
inline constexpr const char* kMtpMarkovFoldB      = "mtp.markov.fold_b";
inline constexpr const char* kMtpDraftUnembedW    = "mtp.draft_unembed.weight";
inline constexpr const char* kMtpDraftUnembedS    = "mtp.draft_unembed.scale";
inline constexpr const char* kMtpDraftUnembedAmax = "mtp.draft_unembed.amax";

} // namespace dynamo::inkling2::tensor_names

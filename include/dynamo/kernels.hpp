#pragma once

// include/dynamo/kernels.hpp — Frozen Step-0 Metal 4 Kernel Dispatch Contracts
//
// Owned by Step-0; implemented in:
//   - Worker 2 (`kernels-moe-gemm`):  shaders/{common,nvfp4_moe,mxfp8_moe,nax_gemm,dense_proj,lm_head_screen}.metal
//                                     + src/kernels/moe_dispatch.mm
//   - Worker 3 (`kernels-attn-loop`): shaders/{attn_decode,attn_prefill_nax,short_conv,attnres_blend,router_norm}.metal
//                                     + src/kernels/attn_dispatch.mm
//   - Worker 4 (`model-and-dspark`):  shaders/{dspark_ops,sampler}.metal
//
// CRITICAL HARDWARE & NUMERICS RULES:
//   1. Metal 4 NAX (`mpp::tensor_ops::matmul2d`) pairs `fp4_e2m1`/`fp8_e4m3` ONLY with `half`/`fp4`/`fp8`
//      — NEVER `bfloat` (`MacOSX27.2.sdk/MPPTensorOpsMatMul2d.h:52-83`). Prefill NAX kernels cast activations
//      to `half` (or FP8/FP4), accumulate in `f32`, and store `bf16`.
//   2. `exact_rows = true` (G0 invariant) guarantees row `t` of an `R`-row verify pass (`R = 1..8`) is
//      bit-identical to a 1-row decode step at `pos0 + t`. P12 MUST stay active up to `R = 8`.
//   3. NVFP4 global scale MUST preserve exact converter ULP order: `(amax * 2688.0f / denom) / 2688.0f`.
//   4. Sampled (`T > 0`) verify/decode MUST apply `30.0 * tanh(x / 30.0)` softcap BEFORE temperature/top-p!

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstdint>

namespace dynamo {

// Quantized weight handle passed into dispatchers (wraps any tier: BF16, P12, FP8, NVFP4, MXFP8).
struct QuantWeightView {
    BufferView data;         // Main weight payload (BF16, P12_CODES, FP8_E4M3, or FP4_E2M1_PACKED)
    BufferView scales;       // Block scales (FP8_E4M3 g16, UE8M0 g32, F32 per-row, or P12_AUX)
    BufferView amax;         // Per-expert / per-subtensor F32 amax (NVFP4 only)
    QuantKind  quant_kind    = QuantKind::None;
    uint32_t   rows          = 0;
    uint32_t   cols          = 0;
    uint16_t   group_size    = 0;
    float      outer_denom   = kNvfp4OuterDenom; // 2688.0f for NVFP4
};

// ============================================================================
// 1. Dense Projections (`in_proj`, `wo_ud`) & Unembed / Exact FP8 HeadScreen
// ============================================================================
struct InProjDispatch {
    // 3 attention input streams: on local p==0 visits, x_q == x_k == x_v (single normed input).
    // On full visits & looped visits (p >= 1), x_q, x_k, x_v are distinct [T, 2304] BF16 buffers.
    BufferView      x_q;
    BufferView      x_k;
    BufferView      x_v;
    QuantWeightView w_unified;   // Native / P12: stacked [8600|8664, 2304] (q|r|gate|sink|k|v[|k_taps|v_taps])
    // Tier 2a/2b split sensitive tensors (used when split_sensitive == true):
    QuantWeightView w_main;      // [8192, 2304] (q|gate|k|v)
    QuantWeightView w_r;         // [384, 2304]
    QuantWeightView w_sink;      // [24, 2304]
    QuantWeightView w_kv_taps;   // [64, 2304] (full layers only)
    BufferView      out_q;       // [T, 3072] BF16
    BufferView      out_r;       // [T, 384]  BF16
    BufferView      out_gate;    // [T, 3072] BF16
    BufferView      out_sink;    // [T, 24]   BF16 (or F32)
    BufferView      out_k;       // [T, 1024] BF16
    BufferView      out_v;       // [T, 1024] BF16
    BufferView      out_k_taps;  // [T, 32]   BF16 (full layers only)
    BufferView      out_v_taps;  // [T, 32]   BF16 (full layers only)
    uint32_t        num_rows        = 1;
    bool            is_full_layer   = false;
    bool            split_sensitive = false;
    bool            exact_rows      = true;  // True for R=1..8 decode/verify; False allows NAX GEMM (T>=16)
};

struct WoProjDispatch {
    BufferView      attn_out;     // [T, 3072] BF16 (already gated or fused w/ sigmoid(gate))
    BufferView      gate;         // Optional [T, 3072] BF16 if fuse_gate == true
    QuantWeightView w_o;          // [2304, 3072] BF16 | P12 | FP8_PerRow | NVFP4
    BufferView      out_proj;     // [T, 2304] BF16
    uint32_t        num_rows    = 1;
    bool            fuse_gate   = false;
    bool            exact_rows  = true;
};

struct HeadScreenDispatch {
    // Exact greedy 1-row FP8 Cauchy-Schwarz + Higham Lemma 3.1 screening + exact BF16/P12 rescoring.
    // MUST ONLY be invoked on greedy 1-row steps (R == 1, T == 0). See kernel-math-contracts.md §2.3.
    BufferView      hidden;          // [1, 2304] BF16 (post final norm)
    BufferView      screen_fp8;      // [200058, 2304] FP8_E4M3
    BufferView      screen_scale;    // [200058] F32 (or tensor scalar)
    BufferView      screen_err_l2;   // [200058] F32 rigorous FP64-computed beta[n] bound
    QuantWeightView unembed_exact;   // [200058, 2304] BF16 | P12
    BufferView      scratch_cands;   // cand[C_cap=64] + cnt[1] (INT32_MAX triggers full exact fallback)
    BufferView      out_token_id;    // [1] I32 exact greedy argmax (lowest-id tie-break)
    BufferView      out_max_logit;   // [1] F32
    uint32_t        max_candidates = 64; // C_cap = 64 (mean ~12.1 candidates/token on Inkling-2)
};

struct LmHeadFullDispatch {
    BufferView      hidden;          // [R, 2304] BF16
    QuantWeightView unembed;         // [200058, 2304] BF16 | P12 | FP8_PerRow | NVFP4 (draft sidecar)
    BufferView      out_logits;      // [R, 200058] F32 (pre-softcap raw logits!)
    uint32_t        num_rows    = 1;
    bool            exact_rows  = true;
};

// ============================================================================
// 2. Attention, Short Convolutions & Asymmetric WHT-128 KV Append
// ============================================================================
struct AttnDecodeFusedDispatch {
    // Multi-row / tree KV-sharing GQA Split-K attention (`ink_attn_gqa_splitk`, R = 1..16):
    //   - Loads EACH KV tile [bk=32, Dh=128] ONCE per KV head hk in 0..7 and scores ALL `3 * R`
    //     query vectors simultaneously (10x-22x faster verify attn vs intarsiaml rows_exact!).
    //   - Supports open-verify non-mutating scratch append (`open_verify = true`, MLX-Serve commitOpen).
    //   - Supports linear/tree verify masks via `ancestor_mask[16]` + `pos_lane[16]`.
    //   - Pre-transposed `rel_proj_t`, exact per-query sink init (m=sink, l=1), log-pos tau(pos),
    //     optional WHT-128 Q rotation, and fused sigmoid(gate) output.
    BufferView q_raw, r_raw, gate, sink, k_raw, v_raw;
    BufferView k_taps, v_taps;           // Full visits only
    BufferView q_l2_scale, rel_l2_scale; // [24,128], [24,16] BF16
    BufferView rel_proj_t;               // [1024, 16] BF16 (pre-transposed!)
    BufferView k_sconv_w, v_sconv_w;     // [4, 1024] BF16 lag-major (lag 0 = current) for BOTH static & dynamic!
    BufferView conv_ring_k, conv_ring_v; // Per-visit conv history rings
    BufferView kv_cache_k, kv_cache_v;   // SWA ring OR full paged block slab
    BufferView kv_scales_k, kv_scales_v; // Non-null when kv_dtype != BF16
    BufferView kv_hot_bf16;              // [0..4) anchor + hot-64 BF16 tail when kv_dtype != BF16
    BufferView page_table;               // I32 block IDs for full visits (empty for SWA)
    BufferView out_gated;                // [R, 3072] BF16 (ready for wo_ud)
    BufferView scratch_split_kv;         // Split-KV partial reductions for long full contexts
    uint32_t   visit_idx     = 0;        // 0..47
    uint32_t   pos0          = 0;        // Base committed token position of lane 0
    uint32_t   num_rows      = 1;        // 1..16 (decode or linear/tree verify)
    uint32_t   ring_capacity = 1040;     // 1024 + kRingMargin(16)
    uint32_t   page_tokens   = 256;
    uint32_t   ancestor_mask[16] = {};   // Bitmask of visible lanes among 0..R-1 (0 = default causal chain)
    uint32_t   pos_lane[16]      = {};   // Per-lane absolute position (if 0, defaults to pos0 + lane)
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       is_full_visit = false;
    bool       open_verify   = false;    // Non-mutating open-verify write into [pos0 .. pos0+R)
    bool       exact_rows    = false;    // True forces 1-row identical reduction; False uses KV-sharing GQA Split-K
};

struct AttnPrefillNaxDispatch {
    // Chunked prefill (T = 17..2048): short-conv + Q/K/V/R postproc + KV write + NAX flash SDPA
    // with on-the-fly rank-16 rel-pos bias (rel_mode=1, saves 4.72 GB scratch), per-token sink,
    // log-pos tau(pos), gate, and optional `--int8-qk` NAX INT8 Q*K^T (+14.1% long prefill!).
    BufferView q_raw, r_raw, gate, sink, k_raw, v_raw;
    BufferView k_taps, v_taps;
    BufferView q_l2_scale, rel_l2_scale, rel_proj_t;
    BufferView k_sconv_w, v_sconv_w;
    BufferView conv_ring_k, conv_ring_v;
    BufferView kv_cache_k, kv_cache_v, kv_scales_k, kv_scales_v, kv_hot_bf16, page_table;
    BufferView out_gated;                // [T, 3072] BF16
    BufferView scratch;                  // Workspace for Q/K/V/R transformed + tile scratch
    uint32_t   visit_idx     = 0;
    uint32_t   pos0          = 0;
    uint32_t   num_tokens    = 0;        // T <= 2048
    uint32_t   ring_capacity = 1040;
    uint32_t   page_tokens   = 256;
    KVDtype    kv_dtype      = KVDtype::BF16;
    bool       is_full_visit = false;
    bool       int8_qk       = false;    // Opt-in --int8-qk NAX prefill attention
    bool       rel_on_the_fly = true;    // rel_mode=1: avoid materializing [H, T, 1024] bias table
};

// ============================================================================
// 2b. 4-Launch Macro-Fused Visit Dispatches (545 -> ~196 launches/step!)
// ============================================================================
// Launch 1 (`ink_visit_prep_inproj`): AttnRes + LoopBlend + RMSNorm (+ GroupSums) in TG SRAM
//   -> dense in_proj -> K/V sconv -> Q/K/R L2-clip & V-RMS -> in-place/open-verify KV write!
struct VisitPrepInProjDispatch {
    BufferView      blocks;          // [num_blocks, R, 2304] BF16
    BufferView      partial;         // [R, 2304] BF16
    BufferView      attn_q;          // [1|3, 2304] F32 (pre-scaled)
    BufferView      msgs_qkv;        // [3, R, 2304] F32 (valid if looped_pass)
    QuantWeightView ctrl_down[3];
    QuantWeightView ctrl_gain[3];
    QuantWeightView ctrl_forget[3];
    BufferView      norm_w[3];       // 1 on local p==0, 3 on full/looped
    InProjDispatch  in_proj;         // Embedded weight + output views
    BufferView      out_tap;         // Optional [R, 2304] BF16 for visits {5, 23, 41}
    uint32_t        visit_idx      = 0;
    uint32_t        num_blocks     = 0;
    bool            is_layer0      = false;
    bool            looped_pass    = false;
    bool            export_tap     = false;
    bool            compute_group_sums = false; // Producer-fused XS[D/16] for quantized GEMVs
};

// Launch 3 (`ink_wo_postnorm_route`): wo_ud + attn_sconv + last-TG finisher running
//   mlp_attnres + LoopBlend_mlp + mlp_norm + InkRoute top-8 + GPU expert union U_real(R) + IndirectGrid!
struct WoPostNormRouteDispatch {
    WoProjDispatch        wo;
    BufferView            attn_sconv_w;
    BufferView            attn_conv_ring;
    BufferView            blocks;
    BufferView            partial;
    BufferView            mlp_query;
    BufferView            msg_mlp;
    QuantWeightView       ctrl_down, ctrl_gain, ctrl_forget;
    BufferView            mlp_norm_w;
    BufferView            router_w;
    BufferView            router_bias;
    BufferView            out_attn_conv;
    BufferView            out_mlp_in;
    BufferView            out_expert_ids;      // [R, 8] I32
    BufferView            out_expert_wts;      // [R, 8] F32
    BufferView            out_union_table;     // Unique (expert_id, uint8_t row_mask) pairs
    BufferView            out_indirect_grid;   // MTLDispatchThreadgroupsIndirectArguments for Launch 4!
    BufferView            scratch_tg_counter;  // Atomic last-TG barrier counter (reset in-kernel)
    uint32_t              num_blocks     = 0;
    uint32_t              pos0           = 0;
    bool                  is_block_first = false;
    bool                  looped_pass    = false;
    bool                  open_verify    = false;
};

// Launch 4 (`ink_moe_w13_situ` + `ink_moe_w2_tail` with TAIL=1):
//   Dispatched indirectly over ONLY U_real(R) active experts; TAIL=1 fuses top-8 combine
//   + mlp_sconv (K=4) + exact parenthesized block residual update in one launch!
struct MoeFusedTailDispatch {
    BufferView      mlp_in;
    BufferView      expert_ids;
    BufferView      expert_wts;
    BufferView      union_table;
    uint64_t        indirect_grid_gpu_addr = 0; // Bound to dispatchThreadgroupsWithIndirectBuffer
    QuantWeightView w13;                        // Pre-deinterleaved gate[0..1152) | up[1152..2304)
    QuantWeightView w2;
    BufferView      scratch_mid;                // [R, 8, 1152] BF16 SiTU activations
    BufferView      mlp_sconv_w;                // [4, 2304] BF16 lag-major (lag 0 = current, TAIL=1)
    BufferView      mlp_conv_ring;              // Per-visit conv ring (TAIL=1)
    BufferView      attn_out;                   // [R, 2304] BF16 (TAIL=1)
    BufferView      blocks;                     // Updated in-place if is_block_first
    BufferView      partial;                    // Updated in-place: bf((partial + attn_out) + mc)
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            open_verify    = false;
    bool            fuse_tail      = true;      // TAIL=1: fuse w2 + combine + mlp_sconv + resid
};

// ============================================================================
// 3. Fused AttnRes, Loop Controllers, Short-Conv & MoE Router
// ============================================================================
struct LoopMsgPreDispatch {
    // Computes all 12x4 = 48 cross-pass message mixes at pass 1 / pass 2 restart in ONE dispatch!
    BufferView bank0;           // [T, 2304] BF16 (P(L6..11) from pass p-1)
    BufferView bank1;           // [T, 2304] BF16 (P(L12..17) from pass p-1)
    BufferView loop_msg_q;      // [12, 4, 2304] F32 (pre-scaled by D^(-0.5))
    BufferView out_msgs;        // [12, 4, T, 2304] F32
    uint32_t   num_rows = 1;
};

struct MixRouteFusedDispatch {
    // Fuses: attn_sconv(attn_proj) -> block-boundary AttnRes(blocks, partial, mlp_q)
    //        -> optional pass 1/2 MLP controller blend -> RMSNorm(mlp_norm)
    //        -> sigmoid router GEMV + selection-only f32 bias + top-8 renorm (* 8.0)!
    BufferView      attn_proj;      // [T, 2304] BF16
    BufferView      attn_sconv_w;   // [4, 2304] BF16 lag-major (lag 0 = current)
    BufferView      attn_conv_ring; // Per-visit conv history
    BufferView      blocks;         // [num_blocks, T, 2304] BF16
    BufferView      partial;        // [T, 2304] BF16
    BufferView      mlp_query;      // [2304] F32 (pre-scaled)
    BufferView      msg_mlp;        // [T, 2304] F32 (valid if looped_pass)
    QuantWeightView ctrl_down;      // [64, 4608] (valid if looped_pass)
    QuantWeightView ctrl_gain;      // [2304, 64]
    QuantWeightView ctrl_forget;    // [2304, 64]
    BufferView      mlp_norm_w;     // [2304] BF16
    BufferView      router_w;       // [128, 2304] BF16
    BufferView      router_bias;    // [128] F32 (selection-only!)
    BufferView      out_attn_conv;  // [T, 2304] BF16 (saved for partial update)
    BufferView      out_mlp_in;     // [T, 2304] BF16
    BufferView      out_expert_ids; // [T, 8] I32 (ties -> lower id)
    BufferView      out_expert_wts; // [T, 8] F32 (gamma_k = 8.0 * sig / sum_sig)
    uint32_t        num_blocks   = 0;
    uint32_t        num_rows     = 1;
    uint32_t        pos0         = 0;
    bool            is_block_first = false; // L % 6 == 0
    bool            looped_pass    = false; // pass >= 1
    bool            exact_rows     = true;
};

struct ConvNextMixFusedDispatch {
    // Fuses: mlp_sconv(moe_out) -> block partial update (exact parenthesization!)
    //        -> optional DSpark tap export -> next-visit AttnRes + optional pass 1/2
    //        attn/k/v controller blends + attn input RMSNorm(s)!
    BufferView      moe_out;        // [T, 2304] BF16
    BufferView      mlp_sconv_w;    // [4, 2304] BF16 lag-major (lag 0 = current)
    BufferView      mlp_conv_ring;  // Per-visit conv history
    BufferView      attn_out;       // [T, 2304] BF16
    BufferView      blocks;         // [max_blocks, T, 2304] BF16 (updated in-place if is_block_first)
    BufferView      partial;        // [T, 2304] BF16 (updated in-place)
    BufferView      next_attn_q;    // [1|3, 2304] F32 (or output_query on final visit v47)
    BufferView      next_msgs_qkv;  // [3, T, 2304] F32 (if next_looped)
    QuantWeightView ctrl_down[3];   // attn, k, v controllers (if next_looped)
    QuantWeightView ctrl_gain[3];
    QuantWeightView ctrl_forget[3];
    BufferView      next_norm_w[3]; // 1 on local p==0; 3 on full or looped
    BufferView      out_x_q;        // [T, 2304] BF16 (or final normed h on visit 47)
    BufferView      out_x_k;        // [T, 2304] BF16
    BufferView      out_x_v;        // [T, 2304] BF16
    BufferView      out_tap;        // Optional [T, 2304] BF16 when visit writes DSpark tap {5,23,41,48}
    uint32_t        num_blocks     = 0;
    uint32_t        num_rows       = 1;
    uint32_t        pos0           = 0;
    bool            is_block_first = false;
    bool            next_is_full   = false;
    bool            next_is_looped = false;
    bool            is_final_visit = false;
    bool            export_tap     = false;
    bool            exact_rows     = true;
};

// ============================================================================
// 4. MoE Experts: 1-Row SIMT, R=2..8 `ink_moe_verify_union`, and T>=16 NAX GEMM
// ============================================================================
struct MoeExpertDispatch {
    BufferView      mlp_in;          // [T, 2304] BF16
    BufferView      expert_ids;      // [T, 8] I32
    BufferView      expert_wts;      // [T, 8] F32 (multiplies SiTU BEFORE w2!)
    QuantWeightView w13;             // [128, 2304, ...] pre-deinterleaved gate[0..1152) | up[1152..2304)
    QuantWeightView w2;              // [128, 2304, ...]
    BufferView      scratch_union;   // On-device unique (expert_id, uint8_t row_mask) table + indirect args
    BufferView      scratch_mid;     // [T, 8, 1152] BF16 intermediate SiTU activations
    BufferView      scratch_half_x;  // Optional [T, 2304] F16 cast buffer for NAX FP4/FP8 prefill!
    BufferView      out_moe;         // [T, 2304] BF16 (f32 sum over 8 experts -> single bf16 round)
    uint32_t        num_rows   = 1;  // R=1: SIMT GEMV; R=2..8: ink_moe_verify_union; T>=16: NAX half x fp4/fp8
    bool            exact_rows = true;
};

// ============================================================================
// 5. DSpark MTP7 Drafter & GPU Sampler / Rejection / Prompt Logprobs
// ============================================================================
struct DSparkIngestDispatch {
    BufferView tap_bufs[4];          // [N_new, 2304] BF16 from visits {5, 23, 41, 48}
    BufferView fuse_alpha;           // [4, 4] F32
    BufferView dflare_norms[4];      // 3 layers + markov_head.dflare_norm [2304] BF16
    QuantWeightView ctx_kv_proj[3];  // [2048, 2304] (k_proj_ctx | v_proj_ctx)
    BufferView k_norm_ctx[3];        // [128] BF16
    BufferView draft_kv_k[3];        // Persistent draft KV cache (L0,2 window 1024; L1 linear!)
    BufferView draft_kv_v[3];
    BufferView f_rnn_ring;           // [64, 2304] BF16 ring (pos % 64)
    uint32_t   pos0        = 0;
    uint32_t   num_commit  = 1;      // Only newly committed rows!
};

struct DSparkBlockAndMarkovDispatch {
    BufferView      anchor_embed;    // [1, 2304] BF16 (embed_norm(embed[anchor]))
    BufferView      mask_embed;      // [2304] BF16
    BufferView      draft_kv_k[3];   // L0,2: [P-1024..P) + 8 block keys; L1: [0..P) + 8 block keys!
    BufferView      draft_kv_v[3];
    BufferView      f_rnn_ring;      // Read f_rnn[(P - 1) % 64]
    QuantWeightView draft_unembed;   // Shared target lm_head OR 259 MB NVFP4 draft sidecar
    BufferView      markov_w1;       // [200058, 256] BF16
    BufferView      rnn_proj_w;      // [768, 5120] BF16
    BufferView      rnn_proj_b;      // [768] BF16
    BufferView      fold_w;          // [200058, 256] BF16 (evaluated ONLY on top-64 base candidates!)
    BufferView      fold_b;          // [200058] F32
    BufferView      out_draft_ids;   // [7] I32 proposed draft token IDs
    BufferView      out_draft_probs; // [7] F32 top-1 / sampled probs (for cut(r) & T>0 rejection)
    BufferView      out_draft_k;     // [1] U32 actual truncated draft count after cumprod >= cut
    uint32_t        anchor_pos  = 0;
    uint32_t        max_k       = 7;
    float           cum_cut     = 0.50f;
    float           step_tau    = 0.0f;
    float           temperature = 0.0f;
    uint64_t        rng_seed    = 0;
};

struct SamplerDispatch {
    BufferView logits;               // [R, 200058] F32 pre-softcap logits
    BufferView logit_bias_ids;       // Optional [M] I32
    BufferView logit_bias_vals;      // Optional [M] F32
    BufferView grammar_mask;         // Optional [ceil(200058/32)] U32 allowed token bitset
    BufferView draft_ids;            // Optional [R-1] I32 for verify accept/reject
    BufferView draft_probs;          // Optional [R-1] F32 for T>0 probabilistic rejection
    BufferView out_feedback_slot;    // TokenFeedbackSlot in unified-memory ring buffer
    uint32_t   num_rows          = 1;
    uint32_t   bias_count        = 0;
    uint32_t   pos0              = 0;
    float      temperature       = 0.0f; // 0 = greedy argmax (lowest-id tie-break)
    float      top_p             = 1.0f;
    int32_t    top_k             = 0;
    float      min_p             = 0.0f;
    float      softcap           = kFinalLogitSoftcap; // MUST apply 30*tanh(x/30) before T>0!
    uint64_t   philox_seed       = 0;
    bool       ignore_eos        = false;
    bool       is_verify_step    = false;
};

struct PromptLogprobsTopKDispatch {
    BufferView logits;               // [T, 200058] F32 pre-softcap
    BufferView prompt_ids;           // [T] I32 (so actual prompt[j] logprob is always included!)
    BufferView out_topk_ids;         // [T, K+1] I32
    BufferView out_topk_logprobs;    // [T, K+1] F32 (raw temperature-1.0 log-softmax after softcap-30!)
    BufferView out_topk_ranks;       // [T, K+1] I32
    uint32_t   num_tokens = 0;
    uint32_t   top_k      = 20;
};

// Unified kernel registry implemented across Workers 2, 3, and 4.
class KernelRegistry {
public:
    virtual ~KernelRegistry() = default;

    virtual Status init(MetalDevice& device) = 0;

    // Worker 2 (src/kernels/moe_dispatch.mm)
    virtual void encode_in_proj(MetalCommandStream& s, const InProjDispatch& p) = 0;
    virtual void encode_wo_proj(MetalCommandStream& s, const WoProjDispatch& p) = 0;
    virtual void encode_moe(MetalCommandStream& s, const MoeExpertDispatch& p) = 0;
    virtual void encode_moe_fused_tail(MetalCommandStream& s, const MoeFusedTailDispatch& p) = 0;
    virtual void encode_head_screen_greedy(MetalCommandStream& s, const HeadScreenDispatch& p) = 0;
    virtual void encode_lm_head_full(MetalCommandStream& s, const LmHeadFullDispatch& p) = 0;

    // Worker 3 (src/kernels/attn_dispatch.mm)
    virtual void encode_visit_prep_inproj(MetalCommandStream& s, const VisitPrepInProjDispatch& p) = 0;
    virtual void encode_attn_decode_fused(MetalCommandStream& s, const AttnDecodeFusedDispatch& p) = 0;
    virtual void encode_attn_prefill_nax(MetalCommandStream& s, const AttnPrefillNaxDispatch& p) = 0;
    virtual void encode_wo_postnorm_route(MetalCommandStream& s, const WoPostNormRouteDispatch& p) = 0;
    virtual void encode_loop_msg_pre(MetalCommandStream& s, const LoopMsgPreDispatch& p) = 0;
    virtual void encode_mix_route_fused(MetalCommandStream& s, const MixRouteFusedDispatch& p) = 0;
    virtual void encode_conv_next_mix_fused(MetalCommandStream& s, const ConvNextMixFusedDispatch& p) = 0;

    // Worker 4 (src/model/dspark_drafter.cpp & sampler.mm)
    virtual void encode_dspark_ingest(MetalCommandStream& s, const DSparkIngestDispatch& p) = 0;
    virtual void encode_dspark_draft(MetalCommandStream& s, const DSparkBlockAndMarkovDispatch& p) = 0;
    virtual void encode_sample_or_verify(MetalCommandStream& s, const SamplerDispatch& p) = 0;
    virtual void encode_prompt_logprobs(MetalCommandStream& s, const PromptLogprobsTopKDispatch& p) = 0;
};

} // namespace dynamo

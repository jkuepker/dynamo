#pragma once
// shaders/qwen4/qw4_common.h — Qwen4 (`qw4_*`) shared kernel ABI + IEEE-strict numerics helpers.
//
// Dual-use header:
//   * Metal (`__METAL_VERSION__`): included by every `shaders/qwen4/qw4_*.metal` (all `-fno-fast-math`).
//   * C++/ObjC++: included by `src/models/qwen4/kernels/qwen4_kernels.hpp` so that the inline-constant
//     parameter structs below have ONE definition shared by host and GPU (layout pinned by static_assert).
//
// Parameter-struct rules (ABI rule #2 of `src/metal/command_stream.mm`: inline bytes land at
// `[[buffer(num_buffers)]]`): only 32-bit scalars (`qw4_u32` / `qw4_i32` / `qw4_f32`), explicit padding,
// sizes multiple of 16 B. No bool, no vector types, no 64-bit fields in inline params.
//
// Numerics contract: docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7.
//   * BF16 is carried as raw `ushort` bit patterns; `qw4_f2bf` is IEEE round-to-nearest-even (`rA`).
//   * All accumulation is FP32 with explicit `fma` chains and fixed `simd_shuffle_xor` trees, so every
//     per-row result is independent of the row count R (rows-exact, R = 1..8).
//   * Transcendentals use `precise::`.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint  qw4_u32;
typedef int   qw4_i32;
typedef float qw4_f32;
typedef ulong qw4_u64;
#define QW4_NS_BEGIN
#define QW4_NS_END
#else
#include <cstddef>
#include <cstdint>
#define QW4_NS_BEGIN namespace dynamo::qwen4 {
#define QW4_NS_END }
#endif

QW4_NS_BEGIN

#ifndef __METAL_VERSION__
typedef uint32_t qw4_u32;
typedef int32_t  qw4_i32;
typedef float    qw4_f32;
typedef uint64_t qw4_u64;
#endif

// ---------------------------------------------------------------------------------------------------------
// Fixed geometry (contract §1.1). Everything else is a runtime parameter so G0 can use reduced shapes.
// ---------------------------------------------------------------------------------------------------------
#define QW4_MAX_ROWS        8u     // kMaxTokensPerStep (rows-exact decode / verify)
#define QW4_MAX_BATCH       16u    // batched decode slots (B = 1..16) for the M3 roofline / batch kernels
#define QW4_GDN_DK          128u   // GatedDeltaNet d_k
#define QW4_GDN_DV          128u   // GatedDeltaNet d_v
#define QW4_GDN_CONV_K      4u     // causal conv taps
#define QW4_GDN_CHUNK       64u    // chunked WY/UT grid (absolute 64-token grid)
#define QW4_QSA_DIM         128u   // indexer head dim
#define QW4_QSA_RATIO       4u     // indexer compress ratio (tokens per group)
#define QW4_ROT_DIM         64u    // partial rotary dims (0.25 * 256)
#define QW4_ROT_PAIRS       32u    // NeoX half-split pairs (d, d + 32)
#define QW4_ATTN_MAX_HEAD_DIM 256u // attention head dim (<= 256, multiple of 32)
#define QW4_PLE_CONV_LAGS   9u     // (K - 1) * dilation = 3 * 3 rows of PLE conv state
#define QW4_PLE_DILATION    3u
#define QW4_PLE_HEADS       16u    // 8 bigram + 8 trigram heads
#define QW4_PLE_HEAD_DIM    128u

// GDN chunk-scan scratch per (chunk, v_head), in floats:
//   khat[64][128] | qhat[64][128] | U[64][128] | W[64][128] | Aqk[64][64] | gamma[64]
#define QW4_GDN_WORK_KHAT   0u
#define QW4_GDN_WORK_QHAT   8192u
#define QW4_GDN_WORK_U      16384u
#define QW4_GDN_WORK_W      24576u
#define QW4_GDN_WORK_AQK    32768u
#define QW4_GDN_WORK_GAMMA  36864u
#define QW4_GDN_WORK_FLOATS 36928u

// ---------------------------------------------------------------------------------------------------------
// Inline-constant parameter structs (one per kernel family).
// ---------------------------------------------------------------------------------------------------------

// qw4_bf16_gemv / qw4_fp8b128_gemv: y[r, n] = rA(sum_k W[n, k] * x[r, k])  (W row-major [N, K])
struct Qw4GemvParams {
    qw4_u32 n;              // output features N
    qw4_u32 k;              // input features K (bf16: % 8 == 0; fp8b128: % 128 == 0)
    qw4_u32 rows;           // R = 1..8
    qw4_u32 x_stride;       // elements between input rows
    qw4_u32 y_stride;       // elements between output rows
    qw4_u32 out_f32;        // 1: y is F32 (e.g. logits), 0: BF16
    qw4_u32 hc_fuse;        // 1: fused HcWrite epilogue X_s <- rA(X_s + rA(y * inj_s)) (BF16 out only)
    qw4_u32 hc_count;       // streams (4)
    qw4_u32 hc_row_stride;  // elements between rows of X [R, hc, N]
    qw4_u32 inj_stride;     // elements between rows of inj [R, hc] (BF16)
    qw4_u32 hc_act;         // M4 fused HC low-rank epilogue (BF16 out, !hc_fuse; divisor = hc_count):
                            //   0 none | 1 hc_down: y = rA(silu(rA(rA(dot) / hc)))
                            //          | 2 hc_inj:  y = 2 * rA(sigmoid(rA(rA(dot) / hc)))  (== qw4_hc_lowrank_act)
    qw4_u32 _pad1;
};

// qw4_moe_route: softmax_fp32(rA logits) -> top-k (value desc, id asc) -> w = rA(v / sum(v))
struct Qw4RouteParams {
    qw4_u32 rows;
    qw4_u32 n_experts;      // E <= 1024
    qw4_u32 top_k;          // k <= 16
    qw4_u32 logit_stride;   // elements between rows of the BF16 logits
};

// qw4_moe_union: sorted unique experts of an R-row step
struct Qw4MoeUnionParams {
    qw4_u32 rows;
    qw4_u32 top_k;
    qw4_u32 n_experts;
    qw4_u32 _pad0;
};

// qw4_moe_gate_up / qw4_moe_down (FP8_Block128 routed experts over the union rows)
struct Qw4MoeExpertParams {
    qw4_u32 rows;
    qw4_u32 top_k;
    qw4_u32 d_model;        // D (% 128 == 0)
    qw4_u32 d_ff;           // I (% 128 == 0)
    qw4_u32 x_stride;       // elements between rows of x (gate_up input)
    qw4_u32 n_experts;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_swiglu: h = rA(rA(silu(g)) * u)
struct Qw4SwigluParams {
    qw4_u32 rows;
    qw4_u32 n;
    qw4_u32 g_stride;
    qw4_u32 u_stride;
    qw4_u32 h_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_moe_combine: out = rA(sum_{experts asc id} y_e + rA(sigma_s * s))
struct Qw4MoeCombineParams {
    qw4_u32 rows;
    qw4_u32 top_k;
    qw4_u32 d_model;
    qw4_u32 hf_bitwise;     // 1: HF eager per-add BF16 rounding (index_add_ order)
    qw4_u32 has_shared;
    qw4_u32 shared_stride;  // elements between rows of the shared expert output s
    qw4_u32 gate_stride;    // elements between rows of the shared gate logit (BF16)
    qw4_u32 out_stride;
    qw4_u32 hc_fuse;
    qw4_u32 hc_count;
    qw4_u32 hc_row_stride;
    qw4_u32 inj_stride;
};

// qw4_rmsnorm: Qwen4MoeTextRMSNorm (add_one = 1 => (1.0f + float(w)) in FP32) over segments of seg_len
struct Qw4RmsNormParams {
    qw4_u32 rows;
    qw4_u32 n_seg;          // segments per row (groups / heads)
    qw4_u32 seg_len;        // statistics width (group size / head dim)
    qw4_u32 x_row_stride;
    qw4_u32 x_seg_stride;
    qw4_u32 y_row_stride;
    qw4_u32 y_seg_stride;
    qw4_u32 w_len;          // weight length (multiple of seg_len); segment j uses w[(j % (w_len/seg_len)) * seg_len]
    qw4_u32 add_one;        // 1: (1 + w) zero-centred gain, 0: plain w
    qw4_f32 eps;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_rmsnorm_gated: RMSNormGated (plain w, sigmoid gate, 3 BF16 roundings)
struct Qw4GatedNormParams {
    qw4_u32 rows;
    qw4_u32 heads;
    qw4_u32 dim;            // 128
    qw4_u32 x_row_stride;
    qw4_u32 z_row_stride;
    qw4_u32 y_row_stride;
    qw4_f32 eps;
    qw4_u32 _pad0;
};

// qw4_hc_lowrank_act: a = rA(silu(rA(d / hc))),  inj_s = 2 * rA(sigmoid(rA(raw_s / hc)))
struct Qw4HcActParams {
    qw4_u32 rows;
    qw4_u32 rank;
    qw4_u32 hc_count;
    qw4_u32 d_stride;
    qw4_u32 a_stride;
    qw4_u32 inj_in_stride;
    qw4_u32 inj_out_stride;
    qw4_u32 has_inj;
};

// qw4_hc_mix: M = rA(sigmoid(u)), P_s = rA(M_s * N_s), x_in = rA((P_0 + .. + P_{hc-1}) / hc)
struct Qw4HcMixParams {
    qw4_u32 rows;
    qw4_u32 d_model;
    qw4_u32 hc_count;
    qw4_u32 n_row_stride;
    qw4_u32 u_row_stride;
    qw4_u32 out_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_hc_write: X_s <- rA(X_s + rA(y * inj_s))
struct Qw4HcWriteParams {
    qw4_u32 rows;
    qw4_u32 d_model;
    qw4_u32 hc_count;
    qw4_u32 x_row_stride;
    qw4_u32 y_stride;
    qw4_u32 inj_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_embed_hc_init: X[r, s, :] = embed[ids[r], :] for every stream s (bit copies)
struct Qw4EmbedParams {
    qw4_u32 rows;
    qw4_u32 d_model;
    qw4_u32 hc_count;
    qw4_u32 vocab;
    qw4_u32 x_row_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_rope64: partial interleaved mRoPE on dims 0..63 (NeoX pairs (d, d + 32)), passthrough rest
struct Qw4RopeParams {
    qw4_u32 rows;
    qw4_u32 heads;
    qw4_u32 head_dim;
    qw4_u32 x_row_stride;
    qw4_u32 x_head_stride;
    qw4_u32 y_row_stride;
    qw4_u32 y_head_stride;
    qw4_u32 pos_stride;     // positions buffer is I32 [3, pos_stride] (T, H, W axes)
    qw4_u32 sec_h;          // mrope_section[1] (11): slot i uses H iff i % 3 == 1 && i < 3 * sec_h
    qw4_u32 sec_w;          // mrope_section[2] (10): slot i uses W iff i % 3 == 2 && i < 3 * sec_w
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_gdn_conv: causal depthwise conv (K = 4) + SiLU over pre-conv mixed_qkv
struct Qw4GdnConvParams {
    qw4_u32 rows;
    qw4_u32 channels;
    qw4_u32 x_stride;
    qw4_u32 y_stride;
    qw4_u32 write_tape;     // 1: copy pre-conv rows r <= R-2 into tape.mixed
    qw4_u32 tape_row_bytes;
    qw4_u32 tape_mixed_off; // byte offset of mixed_qkv inside a tape row
    qw4_u32 _pad0;
};

// qw4_ring_commit: new[i] = (old[0..L) ++ rows[0..accepted))[accepted + i], i = 0..L-1
struct Qw4RingCommitParams {
    qw4_u32 lags;           // L (3 for GDN conv, 9 for PLE conv)
    qw4_u32 channels;
    qw4_u32 accepted;       // rows of the step that are committed
    qw4_u32 src_row_bytes;  // byte stride between source rows
    qw4_u32 src_off_bytes;  // byte offset of the BF16 channel vector inside a source row
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_gdn_gates: beta = rA(sigmoid(b)), g = -exp(A_log) * softplus(a + dt_bias)
struct Qw4GdnGatesParams {
    qw4_u32 rows;
    qw4_u32 hv;
    qw4_u32 a_stride;
    qw4_u32 b_stride;
};

// qw4_gdn_recurrent / qw4_gdn_replay
struct Qw4GdnParams {
    qw4_u32 rows;           // recurrent: R; replay: accepted rows (j + 1)
    qw4_u32 hv;             // value heads (32)
    qw4_u32 hk;             // q/k heads (16); v head j uses q/k head j / (hv / hk)
    qw4_u32 qkv_stride;     // elements between rows of post-conv qkv [q | k | v]
    qw4_u32 write_out;
    qw4_u32 write_tape;     // record (k, v, g, beta) for rows r <= R - 2
    qw4_u32 tape_row_bytes;
    qw4_u32 _pad0;
};

// qw4_gdn_chunk_prep / qw4_gdn_chunk_scan (C = 64 absolute grid)
struct Qw4GdnChunkParams {
    qw4_u32 tokens;         // valid tokens in this call (the call starts on the 64-grid)
    qw4_u32 n_chunks;       // ceil(tokens / 64)
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 qkv_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_qsa_compress: kbar = rA(mean(raw k of 4 tokens)); khat = rope64(k_layernorm(kbar), 4g)
// Logical position of row r = pos0 + pos_offset + r (pos_offset = 0: M2 behaviour; MTP compresses at p + 1).
struct Qw4QsaCompressParams {
    qw4_u32 pos0;           // absolute position of row 0 (before pos_offset)
    qw4_u32 rows;
    qw4_u32 g_lo;           // first group completing in this step (= (pos0 + pos_offset) / 4)
    qw4_u32 k_stride;       // elements between raw-k rows
    qw4_f32 eps;
    qw4_u32 pos_offset;     // logical position offset added to pos0 (default 0)
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_mtp_qsa_compress (M3 MTP layer, contract §8.3): groups by CACHE index c (pos0 = first cache row, no
// pos_offset), but the compressed key is roped at the group's first MTP position 4g + rope_offset (= 4g + 1:
// MTP cache row c sits at position c + 1). Everything else is bit-identical to qw4_qsa_compress.
struct Qw4MtpQsaCompressParams {
    qw4_u32 pos0;           // cache index of row 0
    qw4_u32 rows;
    qw4_u32 g_lo;           // first group completing in this step (= pos0 / 4)
    qw4_u32 k_stride;       // elements between raw-k rows
    qw4_f32 eps;
    qw4_u32 rope_offset;    // RoPE position of group g = 4g + rope_offset
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_qsa_tail_commit: tail[p % 4] = raw k of the accepted rows (in order), p = pos0 + pos_offset + i
struct Qw4QsaTailParams {
    qw4_u32 pos0;
    qw4_u32 accepted;
    qw4_u32 k_stride;
    qw4_u32 pos_offset;     // logical position offset (default 0)
};

// qw4_qsa_score: score[t, g] = sum_h ReLU(q_h . khat_g) / sqrt(128), g < cg(t) = (t + 1) / 4
struct Qw4QsaScoreParams {
    qw4_u32 rows;
    qw4_u32 pos0;
    qw4_u32 n_heads;        // 4
    qw4_u32 q_row_stride;
    qw4_u32 q_head_stride;
    qw4_u32 score_stride;
    qw4_u32 n_groups;       // columns written = cg(pos0 + rows - 1)
    qw4_u32 _pad0;
};

// qw4_qsa_topk: exact top-min(budget_groups, cg) by (score desc, g asc); output ascending group ids
struct Qw4QsaTopkParams {
    qw4_u32 rows;
    qw4_u32 pos0;
    qw4_u32 budget_groups;  // budget / ratio = 512
    qw4_u32 score_stride;
    qw4_u32 sel_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_kv_append: paged BF16 KV write (64-bit addressing)
struct Qw4KvAppendParams {
    qw4_u32 rows;
    qw4_u32 pos0;
    qw4_u32 hk;
    qw4_u32 head_dim;
    qw4_u32 page_tokens;
    qw4_u32 k_row_stride;
    qw4_u32 v_row_stride;
    qw4_u32 _pad0;
};

// qw4_attn_decode / qw4_attn_ref
struct Qw4AttnParams {
    qw4_u32 rows;
    qw4_u32 pos0;           // query row r sits at absolute position pos0 + r
    qw4_u32 heads;          // H (16)
    qw4_u32 hk;             // KV heads (2); query head h reads KV head h / (H / Hk)
    qw4_u32 head_dim;       // <= 256, multiple of 32
    qw4_u32 page_tokens;
    qw4_u32 q_row_stride;
    qw4_u32 q_head_stride;
    qw4_u32 g_row_stride;   // output gate (from the interleaved q_proj)
    qw4_u32 g_head_stride;
    qw4_u32 o_row_stride;
    qw4_u32 o_head_stride;
    qw4_u32 sparse;         // 1: visible set = selected groups + tail (qw4_qsa_topk output)
    qw4_u32 sel_stride;
    qw4_f32 scale;          // softmax scale (1 / sqrt(head_dim))
    qw4_u32 _pad0;
};

// qw4_ple_ngram_ids
struct Qw4PleIdsParams {
    qw4_u32 rows;
    qw4_i32 eos;
    qw4_i32 ctx0;           // history h[t-2] before row 0
    qw4_i32 ctx1;           // history h[t-1] before row 0
};

// qw4_ple_gather: E[r, 128h + d] = rA(e4m3(table[row_h, d]) * scale)
struct Qw4PleGatherParams {
    qw4_u32 rows;
    qw4_u32 n_heads;
    qw4_u32 head_dim;
    qw4_u32 out_stride;
    qw4_f32 scale;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// qw4_ple_gate: g_s = rA(rA(sum rA(K*Q)) / sqrt(D)); G_s = rA(sigmoid(sign(g) sqrt(max(|g|,1e-6))) * v)
struct Qw4PleGateParams {
    qw4_u32 rows;
    qw4_u32 hc_count;
    qw4_u32 d_model;
    qw4_u32 k_stride;
    qw4_u32 q_stride;
    qw4_u32 v_stride;
    qw4_u32 g_stride;
    qw4_f32 sqrt_d;
};

// qw4_ple_conv: C = rA(silu(sum_j w_j Gn[t - 3 (3 - j)])); PLE = rA(G + C); X <- rA(X + PLE)
struct Qw4PleConvParams {
    qw4_u32 rows;
    qw4_u32 channels;
    qw4_u32 gn_stride;
    qw4_u32 g_stride;
    qw4_u32 x_stride;
    qw4_u32 write_ple;
    qw4_u32 ple_stride;
    qw4_u32 _pad0;
};

// qw4_argmax
struct Qw4ArgmaxParams {
    qw4_u32 rows;
    qw4_u32 vocab;
    qw4_u32 stride;
    qw4_u32 _pad0;
};

// qw4_sample (temperature + Philox4x32-10 Gumbel-max categorical)
struct Qw4SampleParams {
    qw4_u32 rows;
    qw4_u32 vocab;
    qw4_u32 stride;
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 pos0;
    qw4_f32 inv_temp;
    qw4_f32 softcap;        // Qwen4: 0 (no final softcap)
};

// qw4_spec_verify_mode_b (zero-bias rejection sampling, one threadgroup per sequence)
struct Qw4ModeBParams {
    qw4_u32 rows;           // R = K + 1 target rows (K draft tokens)
    qw4_u32 vocab;
    qw4_u32 logit_stride;   // elements between target rows
    qw4_u32 q_stride;       // elements between draft-prob rows
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 pos0;
    qw4_f32 inv_temp;
    qw4_f32 softcap;        // Qwen4: 0
    qw4_u32 n_seq;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_philox_fill: out[i] = Philox4x32-10(ctr = (ctr_x0 + i, ctr_y, ctr_z, ctr_w), key)
struct Qw4PhiloxParams {
    qw4_u32 count;
    qw4_u32 key_lo;
    qw4_u32 key_hi;
    qw4_u32 ctr_x0;
    qw4_u32 ctr_y;
    qw4_u32 ctr_z;
    qw4_u32 ctr_w;
    qw4_u32 _pad0;
};

// =========================================================================================================
// M3 decode-optimisation structs (roofline GEMV / MoE, parallel QSA index, split-KV attention, batched GDN,
// FP8 HeadScreen). Device-pointer members are `device T*` in Metal and raw 64-bit GPU addresses on the host.
// =========================================================================================================
#ifdef __METAL_VERSION__
#define QW4_DPTR(T) device T*
#else
#define QW4_DPTR(T) qw4_u64
#endif

// qw4_moe_down_combine_rf: fused y_e = rA(rA(Wd_e . h) * w_k) + ascending-expert FP32 combine + shared + HcWrite
struct Qw4MoeDownCombineParams {
    qw4_u32 rows;           // R / B = 1..16
    qw4_u32 top_k;
    qw4_u32 d_model;
    qw4_u32 d_ff;
    qw4_u32 n_experts;
    qw4_u32 hf_bitwise;
    qw4_u32 has_shared;
    qw4_u32 shared_stride;
    qw4_u32 gate_stride;
    qw4_u32 out_stride;
    qw4_u32 hc_fuse;
    qw4_u32 hc_count;
    qw4_u32 hc_row_stride;
    qw4_u32 inj_stride;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// qw4_qsa_select_chunk / qw4_qsa_select_merge: exact top-budget over per-chunk candidates.
struct Qw4QsaSelectParams {
    qw4_u32 rows;
    qw4_u32 pos0;
    qw4_u32 budget_groups;  // 512
    qw4_u32 score_stride;   // elements between score rows
    qw4_u32 sel_stride;     // elements between output rows
    qw4_u32 chunk;          // groups per chunk (QW4_QSA_CHUNK)
    qw4_u32 n_chunks;       // chunk slots per row in the candidate scratch
    qw4_u32 direct;         // 1: single chunk per row -> chunk kernel writes the final selection
};

// qw4_attn_split / qw4_attn_merge: split-KV FlashDecoding (fixed split partition per visible-set size).
struct Qw4AttnSplitParams {
    qw4_u32 rows;           // R (verify rows) or B (batched slots)
    qw4_u32 pos0;           // non-batched: query row r sits at pos0 + r
    qw4_u32 heads;
    qw4_u32 hk;
    qw4_u32 head_dim;
    qw4_u32 page_tokens;
    qw4_u32 q_row_stride;
    qw4_u32 q_head_stride;
    qw4_u32 g_row_stride;
    qw4_u32 g_head_stride;
    qw4_u32 o_row_stride;
    qw4_u32 o_head_stride;
    qw4_u32 sparse;         // non-batched: selection mode for every row
    qw4_u32 sel_stride;
    qw4_f32 scale;
    qw4_u32 batched;        // 1: per-row Qw4AttnSlot descriptors (page table, selection, position)
    qw4_u32 max_splits;     // split slots per (row, head) in the partial scratch
    qw4_u32 min_chunk;      // keys per split lower bound (split size = max(min_chunk, ceil(nvis / max_splits)))
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// Per-slot descriptor for batched attention decode (device buffer, one per row).
struct Qw4AttnSlot {
    QW4_DPTR(const int)  page_table;  // I32 page ids
    QW4_DPTR(const int)  sel;         // I32 selected groups (sparse)
    QW4_DPTR(const uint) sel_count;   // U32 [1] (sparse)
    qw4_u32              t;           // query position (0-based)
    qw4_u32              sparse;      // 1: QSA-selected groups + tail, 0: dense causal {0..t}
};

// Per-slot descriptor for qw4_gdn_recurrent_batch (device buffer, one per slot).
struct Qw4GdnBatchSlot {
    QW4_DPTR(const ushort) qkv;       // BF16 [rows, qkv_stride] post-conv q | k | v
    QW4_DPTR(const float)  beta;      // F32 [rows, hv]
    QW4_DPTR(const float)  g;         // F32 [rows, hv]
    QW4_DPTR(const float)  state_in;  // F32 [hv, 128, 128]
    QW4_DPTR(float)        state_out; // F32 [hv, 128, 128] (may alias state_in)
    QW4_DPTR(ushort)       out;       // BF16 [rows, hv, 128]
};

// qw4_head_quantize_fp8: per-row E4M3 + row scale + rigorous screen error coefficient.
struct Qw4HeadQuantParams {
    qw4_u32 vocab;
    qw4_u32 d;
    qw4_f32 gemv_gamma;     // unit-roundoff bound of the exact BF16 GEMV order (qw4_bf16_gemv)
    qw4_f32 screen_gamma;   // unit-roundoff bound of the FP8 screen dot (any order)
};

// qw4_head_screen_fp8 / qw4_head_screen_collect / qw4_head_screen_compact / qw4_head_gather / argmax
struct Qw4HeadScreenParams {
    qw4_u32 vocab;
    qw4_u32 d;
    qw4_u32 cand_cap;       // 64
    qw4_u32 n_blocks;       // screen threadgroups (per-block max-lo keys)
    qw4_u32 n_chunks;       // collect threadgroups
    qw4_u32 force_fallback; // test hook: always take the full-vocabulary exact path
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

// =========================================================================================================
// M4 decode-optimisation structs (fused HC read, batched conv / KV append descriptors).
// =========================================================================================================

// qw4_hc_up_mix: x_in[r, d] = rA( (sum_{s asc} rA(rA(sigmoid(rA(W_up[s*D + d] . a[r]))) * N[r, s*D + d])) / hc )
// (== qw4_bf16_gemv(W_up, a -> u) + qw4_hc_mix(N, u -> x_in), without the u round trip)
struct Qw4HcUpMixParams {
    qw4_u32 rows;           // <= 16 per dispatch
    qw4_u32 d_model;        // D
    qw4_u32 hc_count;       // streams (4), <= 8
    qw4_u32 rank;           // low rank K of W_up [hc * D, rank] (% 8 == 0)
    qw4_u32 a_stride;       // elements between rows of a
    qw4_u32 n_row_stride;   // elements between rows of N (normed streams)
    qw4_u32 out_stride;     // elements between rows of x_in
    qw4_u32 _pad0;
};

// Per-slot descriptor for qw4_gdn_conv_batch (device buffer, one per slot). Params: Qw4GdnConvParams
// (write_tape = 0). state_out must not alias state_in.
struct Qw4GdnConvBatchSlot {
    QW4_DPTR(const ushort) mixed;     // BF16 [rows, x_stride] pre-conv
    QW4_DPTR(const ushort) state_in;  // BF16 [3, C]
    QW4_DPTR(ushort)       y;         // BF16 [rows, y_stride]
    QW4_DPTR(ushort)       state_out; // BF16 [3, C]
};

// Per-slot descriptor for qw4_ple_conv_batch (device buffer, one per slot). Params: Qw4PleConvParams.
// ring_out must not alias ring_in; ple_out is written only when write_ple != 0.
struct Qw4PleConvBatchSlot {
    QW4_DPTR(const ushort) gn;        // BF16 [rows, gn_stride]
    QW4_DPTR(const ushort) ring_in;   // BF16 [9, C]
    QW4_DPTR(const ushort) g;         // BF16 [rows, g_stride]
    QW4_DPTR(ushort)       x;         // BF16 [rows, x_stride] in/out
    QW4_DPTR(ushort)       ring_out;  // BF16 [9, C]
    QW4_DPTR(ushort)       ple_out;   // BF16 [rows, ple_stride] (write_ple)
};

// Per-slot descriptor for qw4_kv_append_batch (device buffer, one per slot). Params: Qw4KvAppendParams
// (pos0 unused: per slot). rows = 0 => params.rows (clamped to params.rows).
struct Qw4KvAppendBatchSlot {
    QW4_DPTR(const ushort) k;          // BF16 [rows, k_row_stride]
    QW4_DPTR(const ushort) v;          // BF16 [rows, v_row_stride]
    QW4_DPTR(const int)    page_table; // I32 page ids
    qw4_u32                pos0;       // absolute position of the slot's row 0
    qw4_u32                rows;       // 0 => params.rows
};

// =========================================================================================================
// M5 decode-optimisation structs (batched exact HeadScreen, Q4-g64 MTP draft head, fused norm + RoPE, batched
// QSA key maintenance, multi-layer MTP commit-replay).
// =========================================================================================================

// qw4_head_screen_fp8_batch / _collect_batch / _compact_batch / qw4_head_gather_batch / qw4_head_argmax_batch:
// R <= 16 rows screened in one weight pass; every per-row buffer is the 1-row layout at row offset r.
struct Qw4HeadScreenBatchParams {
    qw4_u32 vocab;
    qw4_u32 d;
    qw4_u32 cand_cap;       // 64
    qw4_u32 n_blocks;       // screen threadgroups (32 vocab rows each, == head_screen_blocks(vocab))
    qw4_u32 n_chunks;       // collect threadgroups per row (<= 64)
    qw4_u32 force_fallback; // test hook: every row takes the exact full-vocabulary path
    qw4_u32 rows;           // R = 1..16
    qw4_u32 x_stride;       // elements between x rows (% 8 == 0)
};

// qw4_head_quantize_q4_g64 / qw4_head_q4_argmax_stage1 / _stage2 / qw4_head_q4_gemv (approximate draft head).
struct Qw4HeadQ4Params {
    qw4_u32 vocab;
    qw4_u32 d;              // % 64 == 0 (quantize), 512 / 1024 / 2048 (argmax / gemv)
    qw4_u32 groups;         // d / 64 scales per row
    qw4_u32 n_blocks;       // stage-1 threadgroups (stage 2 input count) | rows for gemv
};

// qw4_head_quantize_q4_g64_plain8: FITQ plain8 u8 [V, D] + F16 s_row [V] + unit -> Q4-g64.
struct Qw4HeadQ4Plain8Params {
    qw4_u32 vocab;
    qw4_u32 d;
    qw4_u32 groups;
    qw4_f32 unit;
};

// qw4_logits_top16_stage1 / _stage2: exact per-row top-16 extraction on [rows, vocab] FP32 logits.
struct Qw4Top16Params {
    qw4_u32 vocab;
    qw4_u32 rows;
    qw4_u32 n_blocks;
    qw4_u32 _pad0;
};

// qw4_rmsnorm_rope64: qw4_rmsnorm (Qw4RmsNormParams fields) followed by qw4_rope64 on the BF16 norm output.
struct Qw4RmsNormRopeParams {
    qw4_u32 rows;
    qw4_u32 n_seg;          // heads
    qw4_u32 seg_len;        // head_dim (64..256)
    qw4_u32 x_row_stride;
    qw4_u32 x_seg_stride;
    qw4_u32 y_row_stride;
    qw4_u32 y_seg_stride;
    qw4_u32 w_len;
    qw4_u32 add_one;
    qw4_f32 eps;
    qw4_u32 pos_stride;     // positions buffer is I32 [3, pos_stride]
    qw4_u32 sec_h;
    qw4_u32 sec_w;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// Per-slot descriptor for qw4_qsa_compress_batch / qw4_qsa_tail_commit_batch (device buffer, one per slot):
// one qw4_qsa_compress / qw4_qsa_tail_commit call each (rows = 0 => params.rows).
struct Qw4QsaBatchSlot {
    QW4_DPTR(const ushort) k_rows;     // BF16 [rows, k_stride] raw indexer k
    QW4_DPTR(ushort)       tail;       // BF16 [4, 128] committed tail ring
    QW4_DPTR(ushort)       pool;       // BF16 [G, 128] compressed keys (compress only)
    qw4_u32                pos0;
    qw4_u32                rows;       // compress: step rows; tail commit: accepted rows (0 => params.rows)
    qw4_u32                pos_offset; // logical position offset (see Qw4QsaCompressParams)
    qw4_u32                _pad0;
};

struct Qw4QsaBatchParams {
    qw4_u32 batch;          // 1..16 slots
    qw4_u32 rows;           // default / max rows per slot
    qw4_u32 k_stride;       // elements between raw-k rows
    qw4_f32 eps;
};

// qw4_gdn_replay_all: one qw4_gdn_replay per layer l (grid z), byte offsets l * *_layer_stride.
struct Qw4GdnReplayAllParams {
    qw4_u32 rows;           // accepted rows replayed
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 tape_row_bytes;
    qw4_u32 layers;
    qw4_u32 tape_layer_stride;  // bytes
    qw4_u32 state_layer_stride; // bytes (% 4 == 0)
    qw4_u32 _pad0;
};

// qw4_ring_commit_all: one qw4_ring_commit per layer l (grid z).
struct Qw4RingCommitAllParams {
    qw4_u32 lags;
    qw4_u32 channels;
    qw4_u32 accepted;
    qw4_u32 src_row_bytes;
    qw4_u32 src_off_bytes;
    qw4_u32 layers;
    qw4_u32 state_layer_stride; // bytes (% 2 == 0), old and new state
    qw4_u32 rows_layer_stride;  // bytes, source rows
};

// qw4_qsa_tail_commit_all: one qw4_qsa_tail_commit per layer l (grid x).
struct Qw4QsaTailAllParams {
    qw4_u32 pos0;
    qw4_u32 accepted;
    qw4_u32 k_stride;
    qw4_u32 pos_offset;
    qw4_u32 layers;
    qw4_u32 k_layer_stride;     // bytes (% 2 == 0)
    qw4_u32 tail_layer_stride;  // bytes (% 2 == 0)
    qw4_u32 _pad0;
};

// =========================================================================================================
// Phase D tree verify (R <= 16 nodes in DFS preorder, packed int8_t parents / node chain).
// =========================================================================================================

// qw4_gdn_conv_tree: parent_packed[0..3] holds 16 int8_t parent ids (node 0 = -1).
struct Qw4GdnConvTreeParams {
    qw4_u32 rows;
    qw4_u32 channels;
    qw4_u32 x_stride;
    qw4_u32 y_stride;
    qw4_u32 parent_packed[4];
};

// qw4_gdn_recurrent_tree: single-launch DFS-preorder verify with in-kernel ancestor re-replay on branches.
struct Qw4GdnTreeParams {
    qw4_u32 rows;
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 qkv_stride;
    qw4_u32 tape_row_bytes;
    qw4_u32 trunk_leaf;
    qw4_u32 write_tape;
    qw4_u32 _pad0;
    qw4_u32 parent_packed[4];
};

// qw4_gdn_replay_tree: commit replay of accepted chain chain_packed[0..3] (length rows <= 16).
struct Qw4GdnReplayTreeParams {
    qw4_u32 rows;           // accepted chain length (1..16)
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 tape_row_bytes;
    qw4_u32 chain_packed[4];
};

// qw4_ring_commit_tree: commit ring lags along accepted chain chain_packed[0..3] (length accepted <= 16).
struct Qw4RingCommitTreeParams {
    qw4_u32 lags;
    qw4_u32 channels;
    qw4_u32 accepted;
    qw4_u32 src_row_bytes;
    qw4_u32 src_off_bytes;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
    qw4_u32 chain_packed[4];
};

// qw4_ple_conv_tree: dilation-3 PLE conv over R <= 16 tree nodes using parent_packed[0..3].
struct Qw4PleConvTreeParams {
    qw4_u32 rows;
    qw4_u32 channels;
    qw4_u32 gn_stride;
    qw4_u32 g_stride;
    qw4_u32 x_stride;
    qw4_u32 ple_stride;
    qw4_u32 write_ple;
    qw4_u32 _pad0;
    qw4_u32 parent_packed[4];
};

// Shared tree routing table (272 B) for R <= 16 branched tree verify kernels:
//   depth_packed[4]   = 16 uint8_t depths (depth[0] == 0)
//   path_packed[64]   = 16 * 16 uint8_t node indices (path[r][d] = node at depth d on root -> r)
struct Qw4TreeRouting {
    qw4_u32 depth_packed[4];
    qw4_u32 path_packed[64];
};

struct Qw4QsaCompressTreeParams {
    qw4_u32        rows;
    qw4_u32        pos0;
    qw4_u32        k_stride;
    float          eps;
    Qw4TreeRouting rt;
};

struct Qw4QsaScoreTreeParams {
    qw4_u32        rows;
    qw4_u32        pos0;
    qw4_u32        n_groups;
    qw4_u32        n_heads;
    qw4_u32        q_row_stride;
    qw4_u32        q_head_stride;
    qw4_u32        score_stride;
    qw4_u32        _pad0;
    Qw4TreeRouting rt;
};

struct Qw4AttnSplitTreeParams {
    Qw4AttnSplitParams base;
    Qw4TreeRouting     rt;
};

struct Qw4AttnDecodeTreeParams {
    Qw4AttnParams  base;
    qw4_u32        budget_groups;
    qw4_u32        _pad0;
    qw4_u32        _pad1;
    qw4_u32        _pad2;
    Qw4TreeRouting rt;
};

struct Qw4KvAppendTreeParams {
    qw4_u32 accepted;
    qw4_u32 pos0;
    qw4_u32 hk;
    qw4_u32 head_dim;
    qw4_u32 page_tokens;
    qw4_u32 k_row_stride;
    qw4_u32 v_row_stride;
    qw4_u32 _pad0;
    qw4_u32 chain_packed[4];
};

struct Qw4GatherRowsParams {
    qw4_u32 accepted;
    qw4_u32 cols;
    qw4_u32 src_stride;
    qw4_u32 dst_stride;
    qw4_u32 chain_packed[4];
};

// PLE hash constants (device buffer, not inline params): multipliers, per-head primes and offsets.
struct Qw4PleHashConsts {
    qw4_u64 mult[4];        // [0..2] used
    qw4_u32 prime[16];
    qw4_u32 off[16];
};

// =========================================================================================================
// Phase I ABI structs (GDN conv4+recurrent+gates, rmsnorm+wht128, Q4 top-16, Q2-g64 MTP draft head)
// =========================================================================================================
struct Qw4GdnConvRecurrentGatesParams {
    qw4_u32 rows;
    qw4_u32 hv;
    qw4_u32 hk;
    qw4_u32 x_stride;       // elements between rows of mixed (default C = 2*hk*128 + hv*128)
    qw4_u32 write_out;
    qw4_u32 write_tape;
    qw4_u32 tape_row_bytes;
    qw4_u32 tape_mixed_off; // byte offset of mixed_qkv inside a tape row
    qw4_u32 a_stride;
    qw4_u32 b_stride;
    qw4_u32 a_row_step;     // batch step in elements for `a` (rows * a_stride)
    qw4_u32 b_row_step;     // batch step in elements for `b` (rows * b_stride)
};

struct Qw4GdnConvBatchGatesSlot {
    QW4_DPTR(const ushort) mixed;          // BF16 [rows, x_stride] pre-conv
    QW4_DPTR(const ushort) conv_state_in;  // BF16 [3, C]
    QW4_DPTR(ushort)       conv_state_out; // BF16 [3, C] (must not alias conv_state_in)
    QW4_DPTR(const float)  state_in;       // F32 [hv, 128, 128]
    QW4_DPTR(float)        state_out;      // F32 [hv, 128, 128] (may alias state_in)
    QW4_DPTR(ushort)       out;            // BF16 [rows, hv, 128]
};

struct Qw4RmsNormWhtParams {
    qw4_u32 rows;
    qw4_u32 n_seg;
    qw4_u32 seg_len;
    qw4_u32 x_row_stride;
    qw4_u32 x_seg_stride;
    qw4_u32 y_row_stride;
    qw4_u32 y_seg_stride;
    qw4_u32 w_len;
    qw4_u32 add_one;
    qw4_f32 eps;
    qw4_u32 sign_mode;
    qw4_u32 flags; // bit 0: OUT_BF16
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

struct Qw4HeadQ4Top16Params {
    qw4_u32 vocab;
    qw4_u32 d;         // 512 / 1024 / 2048
    qw4_u32 rows;      // 1..7
    qw4_u32 n_blocks;  // top16_blocks(vocab) <= 256
};

struct Qw4HeadQ2Params {
    qw4_u32 vocab;
    qw4_u32 d;         // % 64 == 0 (quantize), 512 / 1024 / 2048 (argmax)
    qw4_u32 groups;    // d / 64
    qw4_u32 n_blocks;  // stage-1 threadgroups (stage 2 input count)
};

struct Qw4HeadQ2DqParams {
    qw4_u32 vocab;
    qw4_u32 d;           // % 64 == 0
    qw4_u32 groups;      // d / 64
    qw4_u32 group_size;  // DynamoQ scale group (64 | 128)
    qw4_u32 scale_bf16;  // 1: scales are bf16, 0: fp16
    qw4_u32 pad0;
    qw4_u32 pad1;
    qw4_u32 pad2;
};

static_assert(sizeof(Qw4GemvParams) == 48, "Qw4GemvParams layout");
static_assert(sizeof(Qw4RouteParams) == 16, "Qw4RouteParams layout");
static_assert(sizeof(Qw4MoeUnionParams) == 16, "Qw4MoeUnionParams layout");
static_assert(sizeof(Qw4MoeExpertParams) == 32, "Qw4MoeExpertParams layout");
static_assert(sizeof(Qw4SwigluParams) == 32, "Qw4SwigluParams layout");
static_assert(sizeof(Qw4MoeCombineParams) == 48, "Qw4MoeCombineParams layout");
static_assert(sizeof(Qw4RmsNormParams) == 48, "Qw4RmsNormParams layout");
static_assert(sizeof(Qw4GatedNormParams) == 32, "Qw4GatedNormParams layout");
static_assert(sizeof(Qw4HcActParams) == 32, "Qw4HcActParams layout");
static_assert(sizeof(Qw4HcMixParams) == 32, "Qw4HcMixParams layout");
static_assert(sizeof(Qw4HcWriteParams) == 32, "Qw4HcWriteParams layout");
static_assert(sizeof(Qw4EmbedParams) == 32, "Qw4EmbedParams layout");
static_assert(sizeof(Qw4RopeParams) == 48, "Qw4RopeParams layout");
static_assert(sizeof(Qw4GdnConvParams) == 32, "Qw4GdnConvParams layout");
static_assert(sizeof(Qw4RingCommitParams) == 32, "Qw4RingCommitParams layout");
static_assert(sizeof(Qw4GdnGatesParams) == 16, "Qw4GdnGatesParams layout");
static_assert(sizeof(Qw4GdnParams) == 32, "Qw4GdnParams layout");
static_assert(sizeof(Qw4GdnChunkParams) == 32, "Qw4GdnChunkParams layout");
static_assert(sizeof(Qw4QsaCompressParams) == 32, "Qw4QsaCompressParams layout");
static_assert(sizeof(Qw4MtpQsaCompressParams) == 32, "Qw4MtpQsaCompressParams layout");
static_assert(sizeof(Qw4QsaTailParams) == 16, "Qw4QsaTailParams layout");
static_assert(sizeof(Qw4QsaScoreParams) == 32, "Qw4QsaScoreParams layout");
static_assert(sizeof(Qw4QsaTopkParams) == 32, "Qw4QsaTopkParams layout");
static_assert(sizeof(Qw4KvAppendParams) == 32, "Qw4KvAppendParams layout");
static_assert(sizeof(Qw4AttnParams) == 64, "Qw4AttnParams layout");
static_assert(sizeof(Qw4PleIdsParams) == 16, "Qw4PleIdsParams layout");
static_assert(sizeof(Qw4PleGatherParams) == 32, "Qw4PleGatherParams layout");
static_assert(sizeof(Qw4PleGateParams) == 32, "Qw4PleGateParams layout");
static_assert(sizeof(Qw4PleConvParams) == 32, "Qw4PleConvParams layout");
static_assert(sizeof(Qw4ArgmaxParams) == 16, "Qw4ArgmaxParams layout");
static_assert(sizeof(Qw4SampleParams) == 32, "Qw4SampleParams layout");
static_assert(sizeof(Qw4ModeBParams) == 48, "Qw4ModeBParams layout");
static_assert(sizeof(Qw4PhiloxParams) == 32, "Qw4PhiloxParams layout");
static_assert(sizeof(Qw4PleHashConsts) == 160, "Qw4PleHashConsts layout");
static_assert(sizeof(Qw4MoeDownCombineParams) == 64, "Qw4MoeDownCombineParams layout");
static_assert(sizeof(Qw4QsaSelectParams) == 32, "Qw4QsaSelectParams layout");
static_assert(sizeof(Qw4AttnSplitParams) == 80, "Qw4AttnSplitParams layout");
static_assert(sizeof(Qw4AttnSlot) == 32, "Qw4AttnSlot layout");
static_assert(sizeof(Qw4GdnBatchSlot) == 48, "Qw4GdnBatchSlot layout");
static_assert(sizeof(Qw4HeadQuantParams) == 16, "Qw4HeadQuantParams layout");
static_assert(sizeof(Qw4HeadScreenParams) == 32, "Qw4HeadScreenParams layout");
static_assert(sizeof(Qw4HcUpMixParams) == 32, "Qw4HcUpMixParams layout");
static_assert(sizeof(Qw4GdnConvBatchSlot) == 32, "Qw4GdnConvBatchSlot layout");
static_assert(sizeof(Qw4PleConvBatchSlot) == 48, "Qw4PleConvBatchSlot layout");
static_assert(sizeof(Qw4KvAppendBatchSlot) == 32, "Qw4KvAppendBatchSlot layout");
static_assert(sizeof(Qw4HeadScreenBatchParams) == 32, "Qw4HeadScreenBatchParams layout");
static_assert(sizeof(Qw4HeadQ4Params) == 16, "Qw4HeadQ4Params layout");
static_assert(sizeof(Qw4RmsNormRopeParams) == 64, "Qw4RmsNormRopeParams layout");
static_assert(sizeof(Qw4QsaBatchSlot) == 40, "Qw4QsaBatchSlot layout");
static_assert(sizeof(Qw4QsaBatchParams) == 16, "Qw4QsaBatchParams layout");
static_assert(sizeof(Qw4GdnReplayAllParams) == 32, "Qw4GdnReplayAllParams layout");
static_assert(sizeof(Qw4RingCommitAllParams) == 32, "Qw4RingCommitAllParams layout");
static_assert(sizeof(Qw4QsaTailAllParams) == 32, "Qw4QsaTailAllParams layout");
static_assert(sizeof(Qw4GdnConvTreeParams) == 32, "Qw4GdnConvTreeParams layout");
static_assert(sizeof(Qw4GdnTreeParams) == 48, "Qw4GdnTreeParams layout");
static_assert(sizeof(Qw4GdnReplayTreeParams) == 32, "Qw4GdnReplayTreeParams layout");
static_assert(sizeof(Qw4RingCommitTreeParams) == 48, "Qw4RingCommitTreeParams layout");
static_assert(sizeof(Qw4PleConvTreeParams) == 48, "Qw4PleConvTreeParams layout");
static_assert(sizeof(Qw4TreeRouting) == 272, "Qw4TreeRouting layout");
static_assert(sizeof(Qw4QsaCompressTreeParams) == 288, "Qw4QsaCompressTreeParams layout");
static_assert(sizeof(Qw4QsaScoreTreeParams) == 304, "Qw4QsaScoreTreeParams layout");
static_assert(sizeof(Qw4AttnSplitTreeParams) == 352, "Qw4AttnSplitTreeParams layout");
static_assert(sizeof(Qw4AttnDecodeTreeParams) == 352, "Qw4AttnDecodeTreeParams layout");
static_assert(sizeof(Qw4KvAppendTreeParams) == 48, "Qw4KvAppendTreeParams layout");
static_assert(sizeof(Qw4GatherRowsParams) == 32, "Qw4GatherRowsParams layout");
static_assert(sizeof(Qw4GdnConvRecurrentGatesParams) == 48, "Qw4GdnConvRecurrentGatesParams layout");
static_assert(sizeof(Qw4GdnConvBatchGatesSlot) == 48, "Qw4GdnConvBatchGatesSlot layout");
static_assert(sizeof(Qw4RmsNormWhtParams) == 64, "Qw4RmsNormWhtParams layout");
static_assert(sizeof(Qw4HeadQ4Top16Params) == 16, "Qw4HeadQ4Top16Params layout");
static_assert(sizeof(Qw4HeadQ2Params) == 16, "Qw4HeadQ2Params layout");
static_assert(sizeof(Qw4HeadQ2DqParams) == 32, "Qw4HeadQ2DqParams layout");

// Phase J: qw4_hc_mix_wht128 / qw4_hc_mix_tap_wht128
struct Qw4HcMixWhtParams {
    qw4_u32 rows;
    qw4_u32 d_model;
    qw4_u32 hc_count;
    qw4_u32 sign_mode;
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 out_bf16;
    qw4_u32 _pad0;  // tap_stride (0 -> d_model) for qw4_hc_mix_tap_wht128
};
static_assert(sizeof(Qw4HcMixWhtParams) == 32, "Qw4HcMixWhtParams layout");
#ifndef __METAL_VERSION__
static_assert(offsetof(Qw4GdnConvBatchGatesSlot, conv_state_out) == 16 &&
                  offsetof(Qw4GdnConvBatchGatesSlot, state_in) == 24 &&
                  offsetof(Qw4GdnConvBatchGatesSlot, out) == 40,
              "Qw4GdnConvBatchGatesSlot offsets");
static_assert(offsetof(Qw4RmsNormWhtParams, eps) == 36 && offsetof(Qw4RmsNormWhtParams, flags) == 44,
              "Qw4RmsNormWhtParams offsets");
static_assert(offsetof(Qw4HcMixWhtParams, sign_mode) == 12 && offsetof(Qw4HcMixWhtParams, out_bf16) == 24 &&
                  offsetof(Qw4HcMixWhtParams, _pad0) == 28,
              "Qw4HcMixWhtParams offsets");
static_assert(offsetof(Qw4QsaBatchSlot, pool) == 16 && offsetof(Qw4QsaBatchSlot, pos0) == 24 &&
                  offsetof(Qw4QsaBatchSlot, rows) == 28 && offsetof(Qw4QsaBatchSlot, pos_offset) == 32,
              "Qw4QsaBatchSlot offsets");
static_assert(offsetof(Qw4RmsNormRopeParams, eps) == 36 && offsetof(Qw4RmsNormRopeParams, sec_w) == 48,
              "Qw4RmsNormRopeParams offsets");
static_assert(offsetof(Qw4AttnSlot, t) == 24 && offsetof(Qw4AttnSlot, sparse) == 28, "Qw4AttnSlot offsets");
static_assert(offsetof(Qw4GdnBatchSlot, state_out) == 32 && offsetof(Qw4GdnBatchSlot, out) == 40,
              "Qw4GdnBatchSlot offsets");
static_assert(offsetof(Qw4GemvParams, hc_act) == 40, "Qw4GemvParams hc_act offset");
static_assert(offsetof(Qw4GdnConvBatchSlot, y) == 16 && offsetof(Qw4GdnConvBatchSlot, state_out) == 24,
              "Qw4GdnConvBatchSlot offsets");
static_assert(offsetof(Qw4PleConvBatchSlot, x) == 24 && offsetof(Qw4PleConvBatchSlot, ring_out) == 32 &&
                  offsetof(Qw4PleConvBatchSlot, ple_out) == 40,
              "Qw4PleConvBatchSlot offsets");
static_assert(offsetof(Qw4KvAppendBatchSlot, page_table) == 16 && offsetof(Qw4KvAppendBatchSlot, pos0) == 24 &&
                  offsetof(Qw4KvAppendBatchSlot, rows) == 28,
              "Qw4KvAppendBatchSlot offsets");
#endif

QW4_NS_END

// =========================================================================================================
// Metal-only numerics helpers
// =========================================================================================================
#ifdef __METAL_VERSION__

// ---- BF16 (raw ushort) ----------------------------------------------------------------------------------
static inline float qw4_bf2f(ushort b) {
    return as_type<float>(uint(b) << 16);
}

// IEEE round-to-nearest-even FP32 -> BF16 (NaN stays NaN, quietened).
static inline ushort qw4_f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// rA(x): BF16 rounding point of the HF reference (contract §0.1).
static inline float qw4_rA(float f) {
    return qw4_bf2f(qw4_f2bf(f));
}

// 8 BF16 packed in a uint4 (element 2i = low half of word i).
static inline void qw4_unpack8(uint4 q, thread float* f) {
    f[0] = as_type<float>(q.x << 16); f[1] = as_type<float>(q.x & 0xFFFF0000u);
    f[2] = as_type<float>(q.y << 16); f[3] = as_type<float>(q.y & 0xFFFF0000u);
    f[4] = as_type<float>(q.z << 16); f[5] = as_type<float>(q.z & 0xFFFF0000u);
    f[6] = as_type<float>(q.w << 16); f[7] = as_type<float>(q.w & 0xFFFF0000u);
}

// 4 BF16 packed in a uint2.
static inline void qw4_unpack4(uint2 q, thread float* f) {
    f[0] = as_type<float>(q.x << 16); f[1] = as_type<float>(q.x & 0xFFFF0000u);
    f[2] = as_type<float>(q.y << 16); f[3] = as_type<float>(q.y & 0xFFFF0000u);
}

// ---- FP8 E4M3 (float8_e4m3fn) exact decode --------------------------------------------------------------
// bias 7, no infinities, 0x7F / 0xFF = NaN, subnormals m * 2^-9. Result is exact in FP32.
static inline float qw4_e4m3_to_f32(uint v) {
    const uint s = (v >> 7) & 1u;
    const uint e = (v >> 3) & 0xFu;
    const uint m = v & 7u;
    float mag;
    if (e == 15u && m == 7u) {
        mag = as_type<float>(0x7FC00000u);
    } else if (e == 0u) {
        mag = float(m) * 0x1p-9f;
    } else {
        mag = as_type<float>(((e + 120u) << 23) | (m << 20));
    }
    return s != 0u ? -mag : mag;
}

// ---- IEEE-strict activations ------------------------------------------------------------------------------
static inline float qw4_sigmoid(float x) {
    return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

// torch silu: x / (1 + exp(-x))
static inline float qw4_silu(float x) {
    return precise::divide(x, 1.0f + precise::exp(-x));
}

// Accurate log1p (Goldberg): MSL has no log1p.
static inline float qw4_log1p(float x) {
    const float w = 1.0f + x;
    if (w == 1.0f) {
        return x;
    }
    return precise::divide(precise::log(w) * x, w - 1.0f);
}

// torch softplus (beta = 1, threshold = 20)
static inline float qw4_softplus(float u) {
    return (u > 20.0f) ? u : qw4_log1p(precise::exp(u));
}

// ---- Fixed-order reductions --------------------------------------------------------------------------------
// Butterfly xor tree (16, 8, 4, 2, 1): every lane ends with the same bits (IEEE add is commutative), and the
// order depends only on the lane assignment, never on R / pos0.
static inline float qw4_simd_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

static inline float qw4_simd_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

// Fixed-order threadgroup sums. `red` holds one float per simdgroup. Two barriers (safe to call repeatedly).
static inline float qw4_tg_sum128(float v, threadgroup float* red, uint sg, uint lane) {
    v = qw4_simd_sum(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = ((red[0] + red[1]) + red[2]) + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

static inline float qw4_tg_sum256(float v, threadgroup float* red, uint sg, uint lane) {
    v = qw4_simd_sum(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = red[0];
    for (uint i = 1u; i < 8u; ++i) {
        s += red[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// RoPE pair (contract §6.2): theta = float(p) * inv_freq (single FP32 multiply), cos/sin rounded to BF16,
// HF rounding rA(rA(x1 c) + rA(-x2 s)), rA(rA(x2 c) + rA(x1 s)). Returns BF16 bits.
static inline void qw4_rope_pair(float x1, float x2, float theta, thread ushort& y1, thread ushort& y2) {
    const float c = qw4_rA(precise::cos(theta));
    const float s = qw4_rA(precise::sin(theta));
    y1 = qw4_f2bf(qw4_rA(x1 * c) + qw4_rA(-x2 * s));
    y2 = qw4_f2bf(qw4_rA(x2 * c) + qw4_rA(x1 * s));
}

// HcWrite element update: X_s <- rA(X_s + rA(y * inj_s)) (contract §3.2). Shared by every fused epilogue.
static inline ushort qw4_hc_write_elem(ushort x_bits, float y, float inj) {
    const float t = qw4_rA(y * inj);
    return qw4_f2bf(qw4_bf2f(x_bits) + t);
}

// M4 GEMV `hc_act` epilogue on the BF16 GEMV output bits `yb` (line-for-line qw4_hc_lowrank_act):
//   act 1 (hc_down): a   = rA(silu(rA(d / hc)))
//   act 2 (hc_inj):  inj = 2 * rA(sigmoid(rA(raw / hc)))
static inline ushort qw4_hc_act_bits(ushort yb, uint act, uint hc_count) {
    const float hc = float(hc_count);
    const float q = qw4_rA(precise::divide(qw4_bf2f(yb), hc));
    if (act == 1u) {
        return qw4_f2bf(qw4_silu(q));
    }
    return qw4_f2bf(2.0f * qw4_rA(qw4_sigmoid(q)));
}

// ---- Philox4x32-10 (Random123) ----------------------------------------------------------------------------
static inline uint4 qw4_philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint kM0 = 0xD2511F53u;
    constexpr uint kM1 = 0xCD9E8D57u;
    constexpr uint kW0 = 0x9E3779B9u;
    constexpr uint kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint hi0 = mulhi(kM0, ctr.x);
        const uint lo0 = kM0 * ctr.x;
        const uint hi1 = mulhi(kM1, ctr.z);
        const uint lo1 = kM1 * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

// Uniform strictly inside (0, 1): 24-bit lattice (x >> 8) * 2^-24 + 2^-25 (never rounds to 0 or 1).
static inline float qw4_u01(uint x) {
    return float(x >> 8) * 0x1p-24f + 0x1p-25f;
}

// Gumbel(0, 1) noise from a strictly interior uniform.
static inline float qw4_gumbel(uint x) {
    return -precise::log(-precise::log(qw4_u01(x)));
}

// Monotone FP32 -> uint key (larger float => larger key); NaN maps to the -inf key.
// Integer-only NaN test, so the helper is identical (and warning-free) in `-ffast-math` screen TUs.
static inline uint qw4_order_key(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        u = 0xFF800000u; // -inf
    }
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

// Integer-only IEEE classification (valid under -ffast-math, where isnan / isfinite may fold away).
static inline bool qw4_bits_isnan(float f) {
    return (as_type<uint>(f) & 0x7FFFFFFFu) > 0x7F800000u;
}
static inline bool qw4_bits_isfinite(float f) {
    return (as_type<uint>(f) & 0x7F800000u) != 0x7F800000u;
}

// ---- FP8 E4M3 x4 exact decode (16-byte lanes of the M3 roofline kernels) ---------------------------------
// Branch-free per byte: normal codes build the FP32 bit pattern directly, subnormal codes are m * 2^-9
// (an exact FP32 multiply producing a normal float, so FP32 denormal flushing can never affect it).
// 0x7F / 0xFF decode to NaN exactly like qw4_e4m3_to_f32 (bit-identical for all 256 codes, G0-tested).
static inline float qw4_e4m3_fast(uint v) {
    const uint e = (v >> 3) & 0xFu;
    const uint m = v & 7u;
    const float nrm = as_type<float>(((e + 120u) << 23) | (m << 20));
    const float sub = float(m) * 0x1p-9f;
    float mag = (e != 0u) ? nrm : sub;
    mag = (e == 15u && m == 7u) ? as_type<float>(0x7FC00000u) : mag;
    return as_type<float>(as_type<uint>(mag) | ((v & 0x80u) << 24));
}

static inline void qw4_e4m3x4(uint w, thread float* f) {
    f[0] = qw4_e4m3_fast(w & 0xFFu);
    f[1] = qw4_e4m3_fast((w >> 8) & 0xFFu);
    f[2] = qw4_e4m3_fast((w >> 16) & 0xFFu);
    f[3] = qw4_e4m3_fast(w >> 24);
}

#endif // __METAL_VERSION__

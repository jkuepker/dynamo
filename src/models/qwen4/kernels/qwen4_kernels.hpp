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

#include "../../../../shaders/qwen4/qw4_common.h"

#include <array>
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
};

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
};

struct QsaTailCommitArgs {
    BufferView k_rows;     // BF16 [accepted, k_stride]
    BufferView tail;       // BF16 [4, 128]
    uint32_t   pos0     = 0;
    uint32_t   accepted = 1;
    uint32_t   k_stride = 0;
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
    Status spec_verify_mode_b(MetalCommandStream& s, const ModeBArgs& a) const;
    Status philox_fill(MetalCommandStream& s, const PhiloxArgs& a) const;

private:
    Status attn_common(MetalCommandStream& s, const AttnArgs& a, Kernel k) const;

    std::array<MetalPipeline, static_cast<size_t>(Kernel::Count)> pipes_{};
    bool ready_ = false;
};

} // namespace dynamo::qwen4

#pragma once
// shaders/qwen4/qw4_nd16.h — Qwen4 NAX-Draft-16 (`qw4_nd16_*`) shared kernel ABI & parameter structs (spec §4.2-§4.5).
// Dual-use header included by qw4_nd16_ops.metal (STRICT), qw4_nd16_nax.metal (FAST), and qwen4_nax_draft16.cpp.
// Parameter-struct ABI rules: strictly 32-bit scalars (qw4_u32 / qw4_f32), explicit padding, multiple of 16 B.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint  qw4_nd16_u32;
typedef float qw4_nd16_f32;
#define QW4_ND16_NS_BEGIN
#define QW4_ND16_NS_END
#else
#include <cstdint>
#define QW4_ND16_NS_BEGIN namespace dynamo::qwen4 {
#define QW4_ND16_NS_END }
#endif

QW4_ND16_NS_BEGIN

#ifndef __METAL_VERSION__
typedef uint32_t qw4_nd16_u32;
typedef float    qw4_nd16_f32;
#endif

// NAX-Draft-16 GEMM mode bits (combinable in Qw4Nd16NaxParams::mode)
#define QW4_ND16_MODE_BF16      0u
#define QW4_ND16_MODE_OUT_F32   (1u << 0)
#define QW4_ND16_MODE_RESIDUAL  (1u << 1)
#define QW4_ND16_MODE_SCALE_BF16 (1u << 2)

// NAX-Draft-16 A operand staging mode (Qw4Nd16NaxParams::amode)
#define QW4_ND16_A_BF16         0u // device BF16 (no rotation; e.g. QAT/identity test or prerotated)
#define QW4_ND16_A_FUSED        1u // fused in-register WHT-128 (+ optional sign flip) during A-staging

// Tile geometry for qw4_nd16_gemm_nax_i4 (BM=16 hardware wave, BN=64, GK=128)
#define QW4_ND16_BM        16u
#define QW4_ND16_BN        64u
#define QW4_ND16_GK        128u
#define QW4_ND16_SG_BN     32u
#define QW4_ND16_SG128_BN  128u

// qw4_nd16_wht128_rows: pre-rotates [rows, cols] BF16 -> [rows, out_stride] BF16 with WHT-128 (+ optional sign flip).
struct Qw4Nd16WhtParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 cols;
    qw4_nd16_u32 x_stride;
    qw4_nd16_u32 out_stride;
    qw4_nd16_u32 sign_mode; // 0 none | 1 sign_bits | 2 seeded
    qw4_nd16_u32 seed_lo;
    qw4_nd16_u32 seed_hi;
    qw4_nd16_u32 _pad0;
};

// qw4_nd16_group_rms: grouped RMSNorm over 9 chunks of 2048 dims (no learned weight), §4.3.
struct Qw4Nd16GroupRmsParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 n_chunks;   // 9
    qw4_nd16_u32 chunk_dim;  // 2048
    qw4_nd16_f32 eps;        // 1e-6f
};

// qw4_nd16_rmsnorm: plain-w or (1 + w) RMSNorm over [rows, dim].
struct Qw4Nd16RmsNormParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 dim;
    qw4_nd16_u32 x_stride;
    qw4_nd16_u32 y_stride;
    qw4_nd16_f32 eps;
    qw4_nd16_u32 add_one;    // 0 for plain w (§4.2)
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
};

// qw4_nd16_qk_rope_kv: per-head q_norm/k_norm + NeoX RoPE (full head_dim = 128) + KV write.
// store_mode == 0: writes ring_k/ring_v at (pos0 + r) % ring_cap (committed ingest).
// store_mode == 1: writes block_k/block_v at row r with pos = pos0 + depth(r) (block/tree draft).
struct Qw4Nd16QkRopeKvParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 nq;         // 16
    qw4_nd16_u32 nkv;        // 2
    qw4_nd16_u32 hd;         // 128
    qw4_nd16_u32 pos0;
    qw4_nd16_u32 ring_cap;   // 2112
    qw4_nd16_u32 store_mode; // 0 = ring (linear), 1 = block_kv (uses depth_packed)
    qw4_nd16_f32 eps;
    qw4_nd16_u32 depth_packed[4]; // 16 uint8_t depths when store_mode == 1 (all <= 15)
};

// qw4_nd16_attn: GQA attention over committed ring [ctx_lo, pos0) plus optional block rows mask anc_mask[r].
// When in_block == 0 (ingest): row r attends ring positions [ctx_lo, pos0 + r].
// When in_block == 1 (block/tree draft): row r attends ring positions [ctx_lo, pos0) AND block rows b with
// ((anc_mask[r] >> b) & 1u) != 0 in exact causal order.
struct Qw4Nd16AttnParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 pos0;
    qw4_nd16_u32 nq;
    qw4_nd16_u32 nkv;
    qw4_nd16_u32 hd;
    qw4_nd16_u32 ring_cap;
    qw4_nd16_u32 ctx_lo;
    qw4_nd16_u32 in_block;
    qw4_nd16_f32 scale;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
    qw4_nd16_u32 _pad2;
    qw4_nd16_u32 anc_mask[16];
};

// qw4_nd16_swiglu: out[r, i] = rA(silu(g[r, i]) * u[r, i]).
struct Qw4Nd16SwigluParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 dim;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
};

// qw4_nd16_add_res: y[r, d] = rA(bf(y[r, d]) + bf(x[r, d])).
struct Qw4Nd16AddResParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 dim;
    qw4_nd16_u32 x_stride;
    qw4_nd16_u32 y_stride;
};

// qw4_nd16_gemm_nax_i4: BM=16, BN=64, GK=128 bfloat x int4b_format NAX GEMM.
struct Qw4Nd16NaxParams {
    qw4_nd16_u32 M;
    qw4_nd16_u32 N;
    qw4_nd16_u32 K;
    qw4_nd16_u32 x_stride;
    qw4_nd16_u32 y_stride;
    qw4_nd16_u32 mode;
    qw4_nd16_u32 amode;
    qw4_nd16_u32 sign_mode; // 0 none | 1 sign_bits | 2 seeded
    qw4_nd16_u32 seed_lo;
    qw4_nd16_u32 seed_hi;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
};

// qw4_nd16_shortlist_top2: exact top-2 over shortlist V_s logits per row, mapped through shortlist_lut[V_s].
struct Qw4Nd16ShortlistParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 V_s;
    qw4_nd16_u32 logits_stride;
    qw4_nd16_u32 _pad0;
};

// qw4_nd16_shortlist_topk (Phase T / SoloSpec LiteTree): exact top-16 per row over the full V_s shortlist, using the
// SAME Qw4Nd16ShortlistParams as top2. Order: logit descending, lowest shortlist index first on ties (NaN skipped).
//   top_k_ids [rows, 16] = int(lut[idx]) (-1 pad when a row holds < 16 non-NaN logits)
//   top_k_lp  [rows, 16] = (v - mx) - log(Z), Z = sum_c exp(v_c - mx) over the shortlist (-inf pad)
//   none_lp   [rows]     = log(max(1e-7, 1 - sum_{c<16} exp(top_k_lp[r, c])))
//   top_ids / top_probs [rows, 2]: bit-identical to qw4_nd16_shortlist_top2 (same mx, same strided sum + tree reduce)
//   for every row with a finite max. Degenerate rows (V_s == 0, all NaN, max == +/-inf) are NaN-free: probs 0,
//   top_k_lp -inf, none_lp 0, ids = lut of the non-NaN candidates (index order) or -1.
#define QW4_ND16_TOPK 16u
#define QW4_ND16_NONE_FLOOR 1e-7f

// qw4_nd16_embed_carry (Phase T / SoloSpec Prediction Carry): builds x0 BF16 [rows, H] from BF16 embed [V, H]:
//   row 0:                 embed[anchor_tok]                                       (exact copy)
//   rows 1 .. carry_rows:  rA(fma(beta, acc, (1 - beta) * embed[mask_id]))       acc = fma-chain over c = 0..k_carry-1
//                          of carry_w[r, c] * embed[carry_id[r, c]] (ids outside [0, V) skipped)
//                          -> exact embed[mask_id] copy when beta == 0 or the sum of carry_w[r, c] over VALID
//                             ids (0 <= id < V, in c order) == 0
//   rows > carry_rows:     embed[mask_id]                                          (exact copy)
// carry_id I32 / carry_w F32 are [rows, carry_stride] (row r indexed by x0 row; row 0 unused).
// Grid (ceil(H / 256), rows) x 256.
#define QW4_ND16_CARRY_MAX 8u
struct Qw4Nd16EmbedCarryParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 H;
    qw4_nd16_u32 V;
    qw4_nd16_u32 anchor_tok;
    qw4_nd16_u32 mask_id;
    qw4_nd16_u32 carry_rows;   // <= rows - 1
    qw4_nd16_u32 k_carry;      // <= QW4_ND16_CARRY_MAX
    qw4_nd16_u32 carry_stride; // >= k_carry (runtime: QW4_ND16_CARRY_MAX)
    qw4_nd16_f32 beta;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
    qw4_nd16_u32 _pad2;
};

// qw4_nd16_copy_strided: copies BF16 [rows, cols] from src(stride=src_stride) to dst(stride=dst_stride).
struct Qw4Nd16CopyParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 cols;
    qw4_nd16_u32 src_stride;
    qw4_nd16_u32 dst_stride;
};

// qw4_nd16_dyn_conv (DFlash2-NAX): grouped dynamic causal 2-tap conv of one branch (+ optional residual).
// x/out BF16 [rows, H]; dyn BF16 [rows, 4 * G]; base BF16 [2, 2, H]; channel ch uses dyn group g = ch / group_size.
struct Qw4Nd16DynConvParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 H;
    qw4_nd16_u32 group_size;
    qw4_nd16_u32 G;          // H / group_size (dyn row stride is 4 * G)
    qw4_nd16_u32 branch;     // 0 | 1
    qw4_nd16_u32 has_res;    // 1: acc += res[t, ch]
    qw4_nd16_u32 block_rows; // 0: single block; >0: per-slot block size (no tap across slot boundary)
    qw4_nd16_u32 pad1;
};

// P6W fused ND16 kernels (rollback DYNAMO_NO_P6W_ND16_OPT=1):
// 1. qw4_nd16_rmsnorm_wht128: RMSNorm + optional y store + WHT-128 -> rot_out (0-bit == rmsnorm + wht128_rows).
struct Qw4Nd16RmsNormWhtParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 dim;
    qw4_nd16_u32 x_stride;
    qw4_nd16_u32 y_stride;
    qw4_nd16_u32 rot_stride;
    qw4_nd16_f32 eps;
    qw4_nd16_u32 add_one;
    qw4_nd16_u32 write_y;    // 1: also write normalized BF16 y; 0: rot_out only
    qw4_nd16_u32 sign_mode;
    qw4_nd16_u32 seed_lo;
    qw4_nd16_u32 seed_hi;
    qw4_nd16_u32 _pad0;
};

// 2. qw4_nd16_dyn_conv_wht128: branch-0 dyn_conv + WHT-128 -> rot_out (0-bit == dyn_conv + wht128_rows).
struct Qw4Nd16DynConvWhtParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 H;
    qw4_nd16_u32 group_size;
    qw4_nd16_u32 G;
    qw4_nd16_u32 branch;
    qw4_nd16_u32 rot_stride;
    qw4_nd16_u32 sign_mode;
    qw4_nd16_u32 seed_lo;
    qw4_nd16_u32 seed_hi;
    qw4_nd16_u32 block_rows; // 0: single block; >0: per-slot block size (no tap across slot boundary)
    qw4_nd16_u32 _pad1;
    qw4_nd16_u32 _pad2;
};

// 3. qw4_nd16_swiglu_wht128: SwiGLU + WHT-128 -> rot_out (0-bit == swiglu + wht128_rows).
struct Qw4Nd16SwigluWhtParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 dim;
    qw4_nd16_u32 rot_stride;
    qw4_nd16_u32 sign_mode;
    qw4_nd16_u32 seed_lo;
    qw4_nd16_u32 seed_hi;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
};

// 4. qw4_nd16_shortlist_nax_top2 + qw4_nd16_shortlist_top2_reduce: fused sg128 shortlist GEMM + block top-2 / sum_exp.
// Each (row, block) writes one 32-byte summary into the existing logits_ buffer (n_blocks = ceil(V_s / 128)).
struct Qw4Nd16ShortlistBlock {
    qw4_nd16_f32 v0;
    qw4_nd16_f32 v1;
    qw4_nd16_f32 sum_exp;
    qw4_nd16_u32 i0;
    qw4_nd16_u32 i1;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
    qw4_nd16_u32 _pad2;
};

struct Qw4Nd16ShortlistReduceParams {
    qw4_nd16_u32 rows;
    qw4_nd16_u32 V_s;
    qw4_nd16_u32 n_blocks;
    qw4_nd16_u32 _pad0;
};

// 5. qw4_nd16_sk_reduce: reduces split-K FP32 partials [S, M, N] -> BF16/F32/RESIDUAL y [M, y_stride].
struct Qw4Nd16SkReduceParams {
    qw4_nd16_u32 M;
    qw4_nd16_u32 N;
    qw4_nd16_u32 S;
    qw4_nd16_u32 y_stride;
    qw4_nd16_u32 mode;
    qw4_nd16_u32 _pad0;
    qw4_nd16_u32 _pad1;
    qw4_nd16_u32 _pad2;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(Qw4Nd16GroupRmsParams) == 16, "Qw4Nd16GroupRmsParams layout");
static_assert(sizeof(Qw4Nd16RmsNormParams) == 32, "Qw4Nd16RmsNormParams layout");
static_assert(sizeof(Qw4Nd16QkRopeKvParams) == 48, "Qw4Nd16QkRopeKvParams layout");
static_assert(sizeof(Qw4Nd16AttnParams) == 112, "Qw4Nd16AttnParams layout");
static_assert(sizeof(Qw4Nd16SwigluParams) == 16, "Qw4Nd16SwigluParams layout");
static_assert(sizeof(Qw4Nd16AddResParams) == 16, "Qw4Nd16AddResParams layout");
static_assert(sizeof(Qw4Nd16NaxParams) == 48, "Qw4Nd16NaxParams layout");
static_assert(sizeof(Qw4Nd16ShortlistParams) == 16, "Qw4Nd16ShortlistParams layout");
static_assert(sizeof(Qw4Nd16WhtParams) == 32, "Qw4Nd16WhtParams layout");
static_assert(sizeof(Qw4Nd16CopyParams) == 16, "Qw4Nd16CopyParams layout");
static_assert(sizeof(Qw4Nd16DynConvParams) == 32, "Qw4Nd16DynConvParams layout");
static_assert(sizeof(Qw4Nd16EmbedCarryParams) == 48, "Qw4Nd16EmbedCarryParams layout");
static_assert(sizeof(Qw4Nd16RmsNormWhtParams) == 48, "Qw4Nd16RmsNormWhtParams layout");
static_assert(sizeof(Qw4Nd16DynConvWhtParams) == 48, "Qw4Nd16DynConvWhtParams layout");
static_assert(sizeof(Qw4Nd16SwigluWhtParams) == 32, "Qw4Nd16SwigluWhtParams layout");
static_assert(sizeof(Qw4Nd16ShortlistBlock) == 32, "Qw4Nd16ShortlistBlock layout");
static_assert(sizeof(Qw4Nd16ShortlistReduceParams) == 16, "Qw4Nd16ShortlistReduceParams layout");
static_assert(sizeof(Qw4Nd16SkReduceParams) == 32, "Qw4Nd16SkReduceParams layout");
#endif

QW4_ND16_NS_END

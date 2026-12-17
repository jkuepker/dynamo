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
    qw4_nd16_u32 pad0;
    qw4_nd16_u32 pad1;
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
#endif

QW4_ND16_NS_END

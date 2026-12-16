#pragma once
// shaders/qwen4/qw4_dq_moe.h — Qwen4 DynamoQ (P6 Phase C, spec §3.2-§3.4) routed-MoE kernel ABI.
//
// Dual-use header (same rules as qw4_common.h): included by shaders/qwen4/qw4_dq_moe*.metal and by
// src/models/qwen4/kernels/qwen4_kernels.hpp so that the parameter structs / expert table have ONE definition.
// Inline params: 32-bit scalars only, explicit padding, sizes multiple of 16 B.

#include "qw4_common.h"

QW4_NS_BEGIN

// ---------------------------------------------------------------------------------------------------------
// Fixed geometry of the STRICT rows-exact decode kernels (qw4_dq_moe.metal)
// ---------------------------------------------------------------------------------------------------------
#define QW4_DQ_MOE_MAX_PAIRS   128u  // P = R * top_k (row, slot) pairs per call (B = 16 x top-8)
#define QW4_DQ_MOE_GROUP_ROWS  8u    // pairs sharing one expert fetch (Rv = 8)
#define QW4_DQ_MOE_BUCKETS     3u    // bit-width buckets: 0 = INT8, 1 = INT4, 2 = INT2
#define QW4_DQ_MOE_GU_THREADS  1024u // gate_up threadgroup (32 simdgroups): one 128-wide h block, 1 row per slot
#define QW4_DQ_MOE_GU_MIN_THREADS 256u  // gate_up fallback floor (>= 8 simdgroups finish the <= 8 pairs' WHT)
#define QW4_DQ_MOE_DN_THREADS  1024u // down threadgroup (32 simdgroups): 1 row per LG-lane slot, 128 rows / TG at LG 8
#define QW4_DQ_MOE_DN_MIN_THREADS 256u  // down fallback floor (host picks 1024 -> 512 -> 256 by pipeline limit)
#define QW4_DQ_MOE_DIRECT_MAX_PAIRS 128u  // dq_moe default: one threadgroup per pair up to P <= 128 (rollback: DYNAMO_NO_P6C_DQ_MOE_DIRECT128=1 -> 64)
#define QW4_DQ_MOE_LG_MAX      8u    // lanes per weight row: 8 x 16 B = one 128-B line per row per step
#define QW4_DQ_MOE_BLOCK       128u  // gate_up output block == WHT-128 block of the down input

// Expert table entry (device buffer, one per routed expert): device addresses of the three DynamoQ matrices
// (kLayoutNaxNativePacked [N, K] LSB-first two's complement) and their group scales [N, K/G].
//   gate [I, D] | up [I, D] (act group "moe_in", shared σ_gu) | down [D, I] (act group "expert_down", shared σ_dn)
struct Qw4DqExpertRef {
    QW4_DPTR(const uchar)  gate_q;
    QW4_DPTR(const uchar)  up_q;
    QW4_DPTR(const uchar)  down_q;
    QW4_DPTR(const ushort) gate_s;     // fp16 | bf16 [I, D / group_gu]
    QW4_DPTR(const ushort) up_s;
    QW4_DPTR(const ushort) down_s;     // fp16 | bf16 [D, I / group_dn]
    qw4_u32 bits_gu;                   // 8 | 4 | 2 (gate == up)
    qw4_u32 bits_dn;                   // 8 | 4 | 2
    qw4_u32 group_gu;                  // 64 | 128
    qw4_u32 group_dn;                  // 64 | 128
    qw4_u32 scale_flags;               // bit 0: gate/up scales bf16, bit 1: down scales bf16
    qw4_u32 _pad0;
};
#define QW4_DQ_SCALE_GU_BF16 1u
#define QW4_DQ_SCALE_DN_BF16 2u

// qw4_dq_moe_plan / qw4_dq_moe_gate_up_* / qw4_dq_moe_down_*
struct Qw4DqMoeParams {
    qw4_u32 rows;        // R (P = rows * top_k <= 128)
    qw4_u32 top_k;
    qw4_u32 d_model;     // D (% 128 == 0)
    qw4_u32 d_ff;        // I (% 128 == 0)
    qw4_u32 x_stride;    // gate_up: x~ FP32 row stride (elements, % 4 == 0)
    qw4_u32 n_pairs;     // P
    qw4_u32 sign_mode;   // σ_dn of the fused down-input WHT-128: 0 none | 1 SIGN_BITS | 2 seeded
    qw4_u32 seed_lo;     // σ_dn sign_seed [31:0]
    qw4_u32 seed_hi;     // σ_dn sign_seed [63:32]
    qw4_u32 n_experts;
    qw4_u32 flags;       // QW4_DQ_MOE_FLAG_* (tests only; 0 in production)
    qw4_u32 _pad1;
};
#define QW4_DQ_MOE_FLAG_NO_WHT 1u    // gate_up stores the pre-rotation h (FP32 copy of the BF16 value) instead of h~
#define QW4_DQ_MOE_FLAG_USE_PLAN 2u  // gate_up / down serve qw4_dq_moe_plan groups (else one threadgroup per pair)
#define QW4_DQ_MOE_FLAG_FORCE_DIRECT 4u  // host only (DqMoeArgs.flags): never use the plan kernel, any P

// Plan workspace (qw4_dq_moe_plan outputs; byte offsets inside one caller-owned buffer, 256-B aligned):
//   pairs     u32   [128]                  valid pairs sorted ascending by (expert, pair)
//   groups_gu uint4 [3 * 128]              {expert, pair_offset, count <= 8, bits} per bucket
//   groups_dn uint4 [3 * 128]
//   ind_gu    u32   [3 * 3]                threadgroup grids {x, n_groups, 1} per bucket (USE_PLAN reads n_groups)
//   ind_dn    u32   [3 * 3]
#define QW4_DQ_PLAN_PAIRS_OFF   0u
#define QW4_DQ_PLAN_GU_OFF      512u
#define QW4_DQ_PLAN_DN_OFF      (512u + 3u * 128u * 16u)
#define QW4_DQ_PLAN_IND_GU_OFF  (512u + 6u * 128u * 16u)
#define QW4_DQ_PLAN_IND_DN_OFF  (QW4_DQ_PLAN_IND_GU_OFF + 256u)
#define QW4_DQ_PLAN_BYTES       (QW4_DQ_PLAN_IND_DN_OFF + 256u)

// ---------------------------------------------------------------------------------------------------------
// FAST NAX grouped prefill (qw4_dq_moe_prefill_nax.metal)
// ---------------------------------------------------------------------------------------------------------
#define QW4_DQ_NAX_BM    32u   // assignment rows per tile (one expert per tile)
#define QW4_DQ_NAX_GU_BN 128u  // gate_up output columns per tile (one WHT-128 block of h)
#define QW4_DQ_NAX_DN_BN 64u   // down output columns per tile
#define QW4_DQ_NAX_BN    QW4_DQ_NAX_GU_BN

// Phase J: BM=32 x BN=128 NAX grouped MoE down prefill (additive; existing BM=32 / BN=64 ABI unchanged).
// Paired ABBA at E=256 K=8 D=2048 I=512 T=512..2048: BM=64x128 & BM=64x64 regressed (0.45x-0.87x);
// BM=32x128 won 1.25x-1.46x (32 floats/CT, 4.125 KiB TG, half the hs reads and half the TGs).
#define QW4_DQ_NAX_DN_BM     32u   // down assignment rows per tile (one expert per tile)
#define QW4_DQ_NAX_DN_BN_128 128u  // down output columns per tile
#define QW4_DQ_NAX_GU_BM_16  16u   // Phase K: BM=16 gate_up zero-copy gather tile rows

// P6K rollback (DYNAMO_NO_P6K_DQ_NAX=1): carried in Qw4DqMoeNaxParams::bucket (bit 8).
#ifndef DQ_MODE_NO_P6K_OPT
#define DQ_MODE_NO_P6K_OPT (1u << 8)
#endif
// P6R uniform-INT2 NAX prefill: scan_p6o maps bits_{gu,dn} == 2u into bucket 1 (tiles_gu[1] / tiles_dn[1]).
#define QW4_DQ_P6R_I2_BUCKET (1u << 24)

struct Qw4DqMoeNaxParams {
    qw4_u32 n_assign;    // tokens * top_k
    qw4_u32 top_k;
    qw4_u32 d_model;     // D
    qw4_u32 d_ff;        // I
    qw4_u32 tokens;
    qw4_u32 n_experts;
    qw4_u32 max_tiles;   // tile capacity per bucket
    qw4_u32 x_stride;    // gather: BF16 x~ row stride (elements)
    qw4_u32 sign_mode;   // σ_dn (fused down-input WHT-128)
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 bucket;      // gate_up / down: bit-width bucket (0 INT8, 1 INT4) | optional DQ_MODE_NO_P6K_OPT (bit 8)
};

// qw4_dq_head_quantize_q4_g64_i8: DynamoQ WHT-INT8 lm_head [V, D] (group scales [V, D / group]) -> Q4-g64 draft head
// (same U8 q4 [V, D / 2] + F16 scale [V, D / 64] layout as qw4_head_quantize_q4_g64; still in the ROTATED basis).
struct Qw4DqHeadQ4Params {
    qw4_u32 vocab;
    qw4_u32 d;           // D (% 128 == 0)
    qw4_u32 groups;      // D / 64
    qw4_u32 group_size;  // DynamoQ scale group (64 | 128)
    qw4_u32 scale_bf16;  // 1: scales are bf16, 0: fp16
    qw4_f32 gemv_gamma;   // unit-roundoff bound for dyn_dq_gemv_i8 / qw4_dq_head_gather_i8
    qw4_f32 screen_gamma; // unit-roundoff bound for qw4_dq_head_screen_q4
    qw4_u32 _pad2;
};

// qw4_rmsnorm_gated_wht128 / qw4_swiglu_wht128 (Stage E-3 0-bit WHT-128 fusions)
struct Qw4GatedNormWhtParams {
    qw4_u32 rows;
    qw4_u32 heads;
    qw4_u32 x_row_stride;
    qw4_u32 z_row_stride;
    qw4_u32 out_stride;
    qw4_u32 sign_mode;
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 flags;      // bit 0: out_bf16 (default FP32)
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    float   eps;
};

struct Qw4SwigluWhtParams {
    qw4_u32 rows;
    qw4_u32 n;
    qw4_u32 g_stride;
    qw4_u32 u_stride;
    qw4_u32 out_stride;
    qw4_u32 sign_mode;
    qw4_u32 seed_lo;
    qw4_u32 seed_hi;
    qw4_u32 flags;      // bit 0: out_bf16 (default FP32)
    qw4_u32 _pad0;
    qw4_u32 _pad1;
    qw4_u32 _pad2;
};

// Stage E-4: fused qw4_dq_moe_down_combine_{i8,i4} (+ optional shared-expert down + HcWrite)
#define QW4_DQ_DC_HAS_SHARED_BUF 1u
#define QW4_DQ_DC_HAS_SHARED_DQ  2u
#define QW4_DQ_DC_SH_BF16        4u
#define QW4_DQ_DC_HC_FUSE        8u
#define QW4_DQ_DC_HF_BITWISE    16u

struct Qw4DqMoeDownCombineParams {
    qw4_u32 rows;
    qw4_u32 top_k;
    qw4_u32 d_model;
    qw4_u32 d_ff;
    qw4_u32 n_experts;
    qw4_u32 out_stride;
    qw4_u32 shared_stride;
    qw4_u32 gate_stride;
    qw4_u32 hc_count;
    qw4_u32 hc_row_stride;
    qw4_u32 inj_stride;
    qw4_u32 flags;      // QW4_DQ_DC_*
    qw4_u32 sh_d_ff;    // shared expert d_ff (HAS_SHARED_DQ)
    qw4_u32 sh_group;   // shared expert group size 64 | 128 (HAS_SHARED_DQ)
    qw4_u32 _pad0;
    qw4_u32 _pad1;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(Qw4DqHeadQ4Params) == 32, "Qw4DqHeadQ4Params size");
static_assert(sizeof(Qw4GatedNormWhtParams) == 48, "Qw4GatedNormWhtParams size");
static_assert(sizeof(Qw4SwigluWhtParams) == 48, "Qw4SwigluWhtParams size");
static_assert(sizeof(Qw4DqMoeDownCombineParams) == 64, "Qw4DqMoeDownCombineParams size");
static_assert(sizeof(Qw4DqExpertRef) == 72, "Qw4DqExpertRef must be 72 B on host and GPU");
static_assert(QW4_DQ_NAX_DN_BM <= QW4_DQ_NAX_BM, "QW4_DQ_NAX_DN_BM must be <= QW4_DQ_NAX_BM for max_tiles");
static_assert(QW4_DQ_NAX_GU_BM_16 == 16u, "QW4_DQ_NAX_GU_BM_16 must be 16");
static_assert((DQ_MODE_NO_P6K_OPT & 0xFFu) == 0u, "DQ_MODE_NO_P6K_OPT must not collide with bucket/mode low bits");
static_assert((QW4_DQ_P6R_I2_BUCKET & 0xFFFFFFu) == 0u, "QW4_DQ_P6R_I2_BUCKET must not collide with P6O bucket flags");
static_assert(offsetof(Qw4DqExpertRef, bits_gu) == 48 && offsetof(Qw4DqExpertRef, scale_flags) == 64,
              "Qw4DqExpertRef layout");
static_assert(sizeof(Qw4DqMoeParams) == 48, "Qw4DqMoeParams size");
static_assert(sizeof(Qw4DqMoeNaxParams) == 48, "Qw4DqMoeNaxParams size");
#endif

QW4_NS_END

#pragma once
// shaders/nemochonk/nc_common.h — Dual-use Metal 4 / C++20 parameter ABI & IEEE-strict numerics helpers
// for NemoChonk-Nano-95B-A7B-Preview (`nc_*` kernels).
//
// Parameter-struct ABI rules (`src/metal/command_stream.mm`):
//   * Only 32-bit scalars (nc_u32 / nc_i32 / nc_f32), explicit padding, sizes multiple of 16 B.
//   * Inline bytes land at `[[buffer(num_buffers)]]`.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint  nc_u32;
typedef int   nc_i32;
typedef float nc_f32;
#define NC_NS_BEGIN
#define NC_NS_END
#else
#include <cstddef>
#include <cstdint>
#define NC_NS_BEGIN namespace dynamo::nemochonk {
#define NC_NS_END }
#endif

NC_NS_BEGIN

#ifndef __METAL_VERSION__
typedef uint32_t nc_u32;
typedef int32_t  nc_i32;
typedef float    nc_f32;
#endif

#define NC_MAX_RESIDUALS     8u
#define NC_GDP_DK            128u
#define NC_GDP_DV            64u
#define NC_GDP_CONV_K        4u
#define NC_ROUTER_MAX_E      512u
#define NC_ROUTER_MAX_TOPK   32u
#define NC_IDX_MAX_HEADS     8u
#define NC_MOE_NAX_TILE_M        64u
#define NC_MOE_NAX_TILE_M_W7     32u
#define NC_MOE_NAX_TILE_M_WREUSE 128u
#define NC_MOE_NAX_TILE_M_MLOOP  256u
#define NC_MAX_LM_SEEDS          64u

// W10 Compact-WY GDP prefill (`nc_gdp_wy_prefill_nax.metal`): dk = 128, dv = 64, 3 reflections only.
#define NC_GDP_WY_CHUNK      16u
#define NC_GDP_WY_M          48u      // sub-steps per chunk
#define NC_GDP_WY_GATES_OFF  12288u   // record: T_hi [64][48] | T_lo [64][48] BF16, then G [16], rk [48], rq [16] F32
#define NC_GDP_WY_REC_BYTES  12800u   // per (chunk, head)

// ---------------------------------------------------------------------------------------------------------
// Inline-constant parameter structs (all multiples of 16 bytes)
// ---------------------------------------------------------------------------------------------------------

struct NcEmbedParams {
    nc_u32 num_tokens;
    nc_u32 dim;
    nc_u32 vocab_size;
    nc_u32 _pad0;
};

struct NcWideParams {
    nc_u32 num_tokens;
    nc_u32 num_streams;
    nc_u32 dim;
    nc_u32 has_extra;
    nc_f32 eps;
    nc_f32 max_forget;
    nc_u32 _pad0;
    nc_u32 _pad1;
};

struct NcNormParams {
    nc_u32 num_tokens;
    nc_u32 dim;
    nc_f32 eps;
    nc_u32 _pad0;
};

struct NcPackQkvParams {
    nc_u32 num_tokens;
    nc_u32 q_dim;
    nc_u32 k_dim;
    nc_u32 v_dim;
};

struct NcGdpConvParams {
    nc_u32 num_tokens;
    nc_u32 num_seqs;
    nc_u32 q_dim;
    nc_u32 k_dim;
    nc_u32 v_dim;
    nc_u32 conv_k;
    nc_u32 state_stride_elems;  // BF16 elements per record (aligned)
    nc_u32 _pad0;
};

struct NcGdpStepParams {
    nc_u32 num_tokens;
    nc_u32 num_seqs;
    nc_u32 num_heads;
    nc_u32 num_householder;
    nc_u32 state_stride_floats; // F32 elements per record (aligned)
    nc_f32 l2_eps;
    nc_u32 tape_stride;         // W7: BF16 elements per factor-tape row (k | v | decay | beta)
    nc_u32 _pad1;
};

struct NcGdpGateNormParams {
    nc_u32 num_tokens;
    nc_u32 num_heads;
    nc_u32 head_dim;
    nc_u32 per_channel;         // 1: weight [nh * hd], 0: weight [hd]
    nc_f32 eps;
    nc_u32 _pad0;
    nc_u32 _pad1;
    nc_u32 _pad2;
};

struct NcGemvParams {
    nc_u32 n;
    nc_u32 k;
    nc_u32 rows;
    nc_u32 x_stride;
    nc_u32 y_stride;
    nc_u32 out_f32;             // 1: F32 output, 0: BF16 output
    nc_u32 _pad0;
    nc_u32 _pad1;
};

struct NcArgmaxParams {
    nc_u32 rows;
    nc_u32 vocab;
    nc_u32 stride;
    nc_u32 _pad0;
};

struct NcActParams {
    nc_u32 num_elems;
    nc_f32 clamp_scale;
    nc_u32 _pad0;
    nc_u32 _pad1;
};

struct NcRouterParams {
    nc_u32 num_tokens;
    nc_u32 num_experts;
    nc_u32 topk;
    nc_u32 bias_on_logits;
    nc_f32 routed_scale;
    nc_u32 _pad0;
    nc_u32 _pad1;
    nc_u32 _pad2;
};

struct NcMoeParams {
    nc_u32 num_tokens;
    nc_u32 num_experts;
    nc_u32 topk;
    nc_u32 k_in;                // latent (768)
    nc_u32 n_inter;             // expert_hidden (4096)
    nc_f32 clamp_scale;
    nc_u32 max_tiles;           // grouped NAX tile table capacity
    nc_u32 win_tiles;           // W7: tiles per bounded `inter` window (0 = `inter` indexed by pair)
    nc_u32 win_base;            // W7: first tile of this window
    nc_u32 s2_single;           // W7: NAX stage 2 rounds `inter` to BF16 (no low half)
    nc_u32 tile_m;              // W9: M-tile rows (64 for BM=64 NAX, 32 for W7 BM=32 NAX; 0 -> 32)
    nc_u32 bn128_mask;          // W10: bit 0 = stage 1, bit 1 = stage 2 use 128-wide N tiles (sizes indirect args)
};

// W10 Compact-WY GDP prefill (+ R1 mid-pass prefix-cache checkpoint dump)
struct NcGdpWyParams {
    nc_u32 num_chunks;
    nc_u32 num_seqs;
    nc_u32 num_heads;
    nc_u32 state_stride_floats;
    nc_f32 l2_eps;
    nc_u32 ckpt_chunk;          // R1: 1-based chunk index (ci + 1 == ckpt_chunk) to dump S (0 = none)
    nc_i32 ckpt_rec;            // R1: state record index for mid-pass checkpoint (-1 = none)
    nc_u32 ckpt_seq;            // R1: sequence index (tg.z == ckpt_seq) that writes checkpoint
};

// W7 fused GDP input projections: six [n_i, k] weights share one X; q | k | v land in one packed row.
struct NcGdpProjParams {
    nc_u32 rows;
    nc_u32 k;
    nc_u32 n_q;
    nc_u32 n_k;
    nc_u32 n_v;
    nc_u32 n_gate;
    nc_u32 n_decay;
    nc_u32 n_beta;
};

struct NcDsaKvWriteParams {
    nc_u32 num_tokens;
    nc_u32 max_pages_per_slot;
    nc_u32 page_tokens;
    nc_u32 kv_head_dim;
    nc_u32 idx_head_dim;
    nc_u32 num_pages;
    nc_u32 num_slots;
    nc_u32 _pad0;
};

struct NcDsaIdxParams {
    nc_u32 num_tokens;
    nc_u32 scores_stride;
    nc_u32 max_pages_per_slot;
    nc_u32 page_tokens;
    nc_u32 idx_n_heads;
    nc_u32 idx_head_dim;
    nc_u32 topk;
    nc_u32 num_pages;
    nc_u32 num_slots;
    nc_f32 weights_scale;
    nc_u32 run_pos0;            // NAX only: position of row 0 (rows are one slot, consecutive positions)
    nc_u32 run_slot;            // NAX only: slot shared by every row
};

struct NcDsaMqaParams {
    nc_u32 num_tokens;
    nc_u32 max_pages_per_slot;
    nc_u32 page_tokens;
    nc_u32 num_q_heads;
    nc_u32 kv_head_dim;
    nc_u32 topk;
    nc_u32 use_topk;            // 1: topk_pos buffer is valid (still dense when pos + 1 <= topk)
    nc_u32 num_pages;
    nc_u32 num_slots;
    nc_f32 attn_scale;
    nc_u32 run_pos0;            // NAX only: position of row 0 (rows are one slot, consecutive positions)
    nc_u32 run_slot;            // NAX only: slot shared by every row
};

struct NcMtpUtilParams {
    nc_u32 rows;
    nc_u32 dim;
    nc_u32 src0_rows;
    nc_u32 src1_rows;
};

struct NcLmSeedParams {
    nc_u32 vocab_size;
    nc_u32 k;
    nc_u32 rows;
    nc_u32 x_stride;
    nc_u32 num_seeds;
    nc_u32 _pad0;
    nc_u32 _pad1;
    nc_u32 _pad2;
};

struct NcEarlyRejectParams {
    nc_u32 num_drafts;
    nc_u32 num_seeds;
    nc_u32 total_rows;
    nc_u32 _pad0;
    nc_i32 draft_ids[4];
};

#ifndef __METAL_VERSION__
static_assert(sizeof(NcEmbedParams) % 16 == 0);
static_assert(sizeof(NcWideParams) % 16 == 0);
static_assert(sizeof(NcNormParams) % 16 == 0);
static_assert(sizeof(NcPackQkvParams) % 16 == 0);
static_assert(sizeof(NcGdpConvParams) % 16 == 0);
static_assert(sizeof(NcGdpStepParams) % 16 == 0);
static_assert(sizeof(NcGdpGateNormParams) % 16 == 0);
static_assert(sizeof(NcGemvParams) % 16 == 0);
static_assert(sizeof(NcArgmaxParams) % 16 == 0);
static_assert(sizeof(NcActParams) % 16 == 0);
static_assert(sizeof(NcRouterParams) % 16 == 0);
static_assert(sizeof(NcMoeParams) % 16 == 0);
static_assert(sizeof(NcGdpWyParams) % 16 == 0);
static_assert(sizeof(NcGdpProjParams) % 16 == 0);
static_assert(sizeof(NcDsaKvWriteParams) % 16 == 0);
static_assert(sizeof(NcDsaIdxParams) % 16 == 0);
static_assert(sizeof(NcDsaMqaParams) % 16 == 0);
static_assert(sizeof(NcMtpUtilParams) % 16 == 0);
static_assert(sizeof(NcLmSeedParams) % 16 == 0);
static_assert(sizeof(NcEarlyRejectParams) % 16 == 0);
#endif

NC_NS_END

// ---------------------------------------------------------------------------------------------------------
// Metal device-side IEEE-strict numerics helpers
// ---------------------------------------------------------------------------------------------------------
#ifdef __METAL_VERSION__

static inline float nc_bf2f(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline ushort nc_f2bf(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) {
            return ushort((u >> 16) | 0x0040u);
        }
        return ushort(u >> 16);
    }
    const uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return ushort(u >> 16);
}

static inline void nc_unpack8(uint4 v, thread float out[8]) {
    out[0] = nc_bf2f(ushort(v.x & 0xFFFFu));
    out[1] = nc_bf2f(ushort(v.x >> 16));
    out[2] = nc_bf2f(ushort(v.y & 0xFFFFu));
    out[3] = nc_bf2f(ushort(v.y >> 16));
    out[4] = nc_bf2f(ushort(v.z & 0xFFFFu));
    out[5] = nc_bf2f(ushort(v.z >> 16));
    out[6] = nc_bf2f(ushort(v.w & 0xFFFFu));
    out[7] = nc_bf2f(ushort(v.w >> 16));
}

static inline float nc_simd_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

static inline uint nc_simd_or_u32(uint v) {
    v |= simd_shuffle_xor(v, 16u);
    v |= simd_shuffle_xor(v, 8u);
    v |= simd_shuffle_xor(v, 4u);
    v |= simd_shuffle_xor(v, 2u);
    v |= simd_shuffle_xor(v, 1u);
    return v;
}

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

static inline float nc_silu(float x) {
    return x / (1.0f + precise::exp(-x));
}

static inline float nc_softplus(float x) {
    if (x >= 20.0f) return x;
    return precise::log(1.0f + precise::exp(x));
}

static inline float nc_clamped_relu2_f32(float x, float c) {
    if (x <= 0.0f) return 0.0f;
    const float t = c * precise::tanh(x / c);
    return t * t;
}

constant float kNcE2m1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// 256-entry byte-pair OCP MXFP4 E2M1 LUT (`Morrowmake/fitq #111`):
//   kNcE2m1PairLut[byte] == float2(kNcE2m1Lut[byte & 0xFu], kNcE2m1Lut[byte >> 4]),
//   preserving IEEE-754 -0.0f at nibble 0x8 for 100% 0-bit parity with dual 16-entry lookups.
#define NC_E2M1_PAIR_ROW(hi_val)                                                                     \
    float2( 0.0f, (hi_val)), float2( 0.5f, (hi_val)), float2( 1.0f, (hi_val)), float2( 1.5f, (hi_val)), \
    float2( 2.0f, (hi_val)), float2( 3.0f, (hi_val)), float2( 4.0f, (hi_val)), float2( 6.0f, (hi_val)), \
    float2(-0.0f, (hi_val)), float2(-0.5f, (hi_val)), float2(-1.0f, (hi_val)), float2(-1.5f, (hi_val)), \
    float2(-2.0f, (hi_val)), float2(-3.0f, (hi_val)), float2(-4.0f, (hi_val)), float2(-6.0f, (hi_val))

constant float2 kNcE2m1PairLut[256] = {
    NC_E2M1_PAIR_ROW( 0.0f), NC_E2M1_PAIR_ROW( 0.5f), NC_E2M1_PAIR_ROW( 1.0f), NC_E2M1_PAIR_ROW( 1.5f),
    NC_E2M1_PAIR_ROW( 2.0f), NC_E2M1_PAIR_ROW( 3.0f), NC_E2M1_PAIR_ROW( 4.0f), NC_E2M1_PAIR_ROW( 6.0f),
    NC_E2M1_PAIR_ROW(-0.0f), NC_E2M1_PAIR_ROW(-0.5f), NC_E2M1_PAIR_ROW(-1.0f), NC_E2M1_PAIR_ROW(-1.5f),
    NC_E2M1_PAIR_ROW(-2.0f), NC_E2M1_PAIR_ROW(-3.0f), NC_E2M1_PAIR_ROW(-4.0f), NC_E2M1_PAIR_ROW(-6.0f)
};

#undef NC_E2M1_PAIR_ROW

// Literal UE8M0 -> F32: u8=0 -> 0.0f, u8=255 -> +inf, 1..254 -> 2^(u8 - 127).
static inline float nc_ue8m0_to_f32(uchar s) {
    return as_type<float>(uint(s) << 23);
}

// 256-entry OCP FP8 E4M3FN -> F32 LUT (0x7F / 0xFF map safely to 0.0f; quantizer saturates to [-448, 448]).
#define NC_E4M3_F32_ROW(scale)                                                               \
    (1.0f * (scale)), (1.125f * (scale)), (1.25f * (scale)), (1.375f * (scale)),             \
    (1.5f * (scale)), (1.625f * (scale)), (1.75f * (scale)), (1.875f * (scale))

constant float kNcE4m3Lut[256] = {
    // Positive subnormals (e = 0)
    0.0f, 0x1p-9f, 0x1p-8f, 0x1.8p-8f, 0x1p-7f, 0x1.4p-7f, 0x1.8p-7f, 0x1.cp-7f,
    // Positive normals (e = 1..14)
    NC_E4M3_F32_ROW(0x1p-6f), NC_E4M3_F32_ROW(0x1p-5f), NC_E4M3_F32_ROW(0x1p-4f), NC_E4M3_F32_ROW(0x1p-3f),
    NC_E4M3_F32_ROW(0x1p-2f), NC_E4M3_F32_ROW(0x1p-1f), NC_E4M3_F32_ROW(0x1p0f),  NC_E4M3_F32_ROW(0x1p1f),
    NC_E4M3_F32_ROW(0x1p2f),  NC_E4M3_F32_ROW(0x1p3f),  NC_E4M3_F32_ROW(0x1p4f),  NC_E4M3_F32_ROW(0x1p5f),
    NC_E4M3_F32_ROW(0x1p6f),  NC_E4M3_F32_ROW(0x1p7f),
    // Positive e = 15 (m = 0..6 -> 256..448, m = 7 -> 0.0f)
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    // Negative subnormals (e = 0)
    -0.0f, -0x1p-9f, -0x1p-8f, -0x1.8p-8f, -0x1p-7f, -0x1.4p-7f, -0x1.8p-7f, -0x1.cp-7f,
    // Negative normals (e = 1..14)
    NC_E4M3_F32_ROW(-0x1p-6f), NC_E4M3_F32_ROW(-0x1p-5f), NC_E4M3_F32_ROW(-0x1p-4f), NC_E4M3_F32_ROW(-0x1p-3f),
    NC_E4M3_F32_ROW(-0x1p-2f), NC_E4M3_F32_ROW(-0x1p-1f), NC_E4M3_F32_ROW(-0x1p0f),  NC_E4M3_F32_ROW(-0x1p1f),
    NC_E4M3_F32_ROW(-0x1p2f),  NC_E4M3_F32_ROW(-0x1p3f),  NC_E4M3_F32_ROW(-0x1p4f),  NC_E4M3_F32_ROW(-0x1p5f),
    NC_E4M3_F32_ROW(-0x1p6f),  NC_E4M3_F32_ROW(-0x1p7f),
    // Negative e = 15 (m = 0..6 -> -256..-448, m = 7 -> 0.0f)
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

#undef NC_E4M3_F32_ROW

// 256-entry OCP FP8 E4M3FN -> exact BF16 bits LUT (every finite E4M3 value is exact in BF16).
#define NC_E4M3_BF16_ROW(s, e)                                                                  \
    ushort((s) | (((e) + 120u) << 7) | 0x00u), ushort((s) | (((e) + 120u) << 7) | 0x10u),       \
    ushort((s) | (((e) + 120u) << 7) | 0x20u), ushort((s) | (((e) + 120u) << 7) | 0x30u),       \
    ushort((s) | (((e) + 120u) << 7) | 0x40u), ushort((s) | (((e) + 120u) << 7) | 0x50u),       \
    ushort((s) | (((e) + 120u) << 7) | 0x60u), ushort((s) | (((e) + 120u) << 7) | 0x70u)

constant ushort kNcE4m3Bf16Lut[256] = {
    0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
    NC_E4M3_BF16_ROW(0x0000u,  1u), NC_E4M3_BF16_ROW(0x0000u,  2u),
    NC_E4M3_BF16_ROW(0x0000u,  3u), NC_E4M3_BF16_ROW(0x0000u,  4u),
    NC_E4M3_BF16_ROW(0x0000u,  5u), NC_E4M3_BF16_ROW(0x0000u,  6u),
    NC_E4M3_BF16_ROW(0x0000u,  7u), NC_E4M3_BF16_ROW(0x0000u,  8u),
    NC_E4M3_BF16_ROW(0x0000u,  9u), NC_E4M3_BF16_ROW(0x0000u, 10u),
    NC_E4M3_BF16_ROW(0x0000u, 11u), NC_E4M3_BF16_ROW(0x0000u, 12u),
    NC_E4M3_BF16_ROW(0x0000u, 13u), NC_E4M3_BF16_ROW(0x0000u, 14u),
    0x4380u, 0x4390u, 0x43A0u, 0x43B0u, 0x43C0u, 0x43D0u, 0x43E0u, 0x0000u,
    0x8000u, 0xBB00u, 0xBB80u, 0xBBC0u, 0xBC00u, 0xBC20u, 0xBC40u, 0xBC60u,
    NC_E4M3_BF16_ROW(0x8000u,  1u), NC_E4M3_BF16_ROW(0x8000u,  2u),
    NC_E4M3_BF16_ROW(0x8000u,  3u), NC_E4M3_BF16_ROW(0x8000u,  4u),
    NC_E4M3_BF16_ROW(0x8000u,  5u), NC_E4M3_BF16_ROW(0x8000u,  6u),
    NC_E4M3_BF16_ROW(0x8000u,  7u), NC_E4M3_BF16_ROW(0x8000u,  8u),
    NC_E4M3_BF16_ROW(0x8000u,  9u), NC_E4M3_BF16_ROW(0x8000u, 10u),
    NC_E4M3_BF16_ROW(0x8000u, 11u), NC_E4M3_BF16_ROW(0x8000u, 12u),
    NC_E4M3_BF16_ROW(0x8000u, 13u), NC_E4M3_BF16_ROW(0x8000u, 14u),
    0xC380u, 0xC390u, 0xC3A0u, 0xC3B0u, 0xC3C0u, 0xC3D0u, 0xC3E0u, 0x0000u
};

#undef NC_E4M3_BF16_ROW

// LUT-free branchless OCP E2M1 nibble -> exact IEEE FP32 (0x8 -> -0.0f; matches kNcE2m1Lut[0..15] bit-for-bit).
static inline float nc_e2m1_to_f32_fast(uint n) {
    const uint e   = (n >> 1) & 3u;
    const uint m   = n & 1u;
    const uint sgn = (n & 8u) << 28;
    const uint sub = select(0u, 0x3F000000u, m != 0u);
    const uint nrm = ((e + 126u) << 23) | (m << 22);
    return as_type<float>(sgn | select(nrm, sub, e == 0u));
}

// LUT-free branchless OCP FP8 E4M3FN byte -> exact BF16 bits (matches kNcE4m3Bf16Lut[0..255] bit-for-bit:
//   0x00 -> 0x0000 (+0.0), 0x80 -> 0x8000 (-0.0), subnormals 0x01..0x07 / 0x81..0x87, 0x7F / 0xFF -> 0x0000 (+0.0)).
static inline ushort nc_e4m3_to_bf16_bits(uint b) {
    const uint sign   = (b & 0x80u) << 8;
    const uint ab     = b & 0x7Fu;
    const uint norm   = (ab << 4) + 0x3C00u;
    const uint sub_nz = 0x3B00u + (((0xBA986400u >> ((ab & 7u) << 2)) & 0xFu) << 5);
    const uint sub    = select(0u, sub_nz, ab != 0u);
    const uint mag    = select(norm, sub, ab < 8u);
    return ushort(select(sign | mag, 0u, ab == 0x7Fu));
}

// LUT-free branchless OCP FP8 E4M3FN byte -> exact IEEE FP32 (matches kNcE4m3Lut[0..255] bit-for-bit).
static inline float nc_e4m3_to_f32_fast(uint b) {
    const uint sign   = (b & 0x80u) << 24;
    const uint ab     = b & 0x7Fu;
    const uint norm   = (ab << 20) + 0x3C000000u;
    const uint sub_nz = 0x3B000000u + (((0xBA986400u >> ((ab & 7u) << 2)) & 0xFu) << 21);
    const uint sub    = select(0u, sub_nz, ab != 0u);
    const uint mag    = select(norm, sub, ab < 8u);
    return as_type<float>(select(sign | mag, 0u, ab == 0x7Fu));
}

// SWAR LUT-free decode of 2 packed OCP FP8 E4M3FN bytes (bits 0..15 of `w16`) -> 2 packed BF16 ushorts (`bf0 | (bf1 << 16)`),
// matching `uint(kNcE4m3Bf16Lut[b0]) | (uint(kNcE4m3Bf16Lut[b1]) << 16)` bit-for-bit across all 65,536 byte pairs.
static inline uint nc_e4m3x2_to_bf16x2(uint w16) {
    const uint p        = (w16 & 0x000000FFu) | ((w16 & 0x0000FF00u) << 8);
    const uint sign     = (p & 0x00800080u) << 8;
    const uint ab       = p & 0x007F007Fu;
    const uint norm     = (ab << 4) + 0x3C003C00u;
    const uint m0       = ab & 7u;
    const uint m1       = (ab >> 16) & 7u;
    const uint sub0     = select(0u, 0x3B00u + (((0xBA986400u >> (m0 << 2)) & 0xFu) << 5), m0 != 0u);
    const uint sub1     = select(0u, 0x3B00u + (((0xBA986400u >> (m1 << 2)) & 0xFu) << 5), m1 != 0u);
    const uint sub      = sub0 | (sub1 << 16);
    const uint sub_bit  = ((ab + 0x00780078u) ^ 0x00800080u) & 0x00800080u;
    const uint sub_mask = (sub_bit >> 7) * 0xFFFFu;
    const uint nan_bit  = (ab + 0x00010001u) & 0x00800080u;
    const uint nan_mask = (nan_bit >> 7) * 0xFFFFu;
    const uint mag      = (norm & ~sub_mask) | (sub & sub_mask);
    return (sign | mag) & ~nan_mask;
}

static inline void nc_unpack_e4m3_4(uint w32, thread float out[4]) {
    out[0] = nc_e4m3_to_f32_fast(w32 & 0xFFu);
    out[1] = nc_e4m3_to_f32_fast((w32 >> 8) & 0xFFu);
    out[2] = nc_e4m3_to_f32_fast((w32 >> 16) & 0xFFu);
    out[3] = nc_e4m3_to_f32_fast(w32 >> 24);
}

static inline void nc_unpack4_bf16(uint2 v, thread float out[4]) {
    out[0] = nc_bf2f(ushort(v.x & 0xFFFFu));
    out[1] = nc_bf2f(ushort(v.x >> 16));
    out[2] = nc_bf2f(ushort(v.y & 0xFFFFu));
    out[3] = nc_bf2f(ushort(v.y >> 16));
}

static inline void nc_unpack_e4m3_16(uint4 v, thread float out[16]) {
    nc_unpack_e4m3_4(v.x, &out[0]);
    nc_unpack_e4m3_4(v.y, &out[4]);
    nc_unpack_e4m3_4(v.z, &out[8]);
    nc_unpack_e4m3_4(v.w, &out[12]);
}

// IEEE F32 -> sortable uint32 order key: NaN -> 0 (ranks below every finite/-inf), -0 == +0.
static inline uint nc_float_okey(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> lowest
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u; // -0 == +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#endif // __METAL_VERSION__

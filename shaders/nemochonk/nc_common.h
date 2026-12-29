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
#define NC_MOE_NAX_TILE_M    32u
#define NC_MAX_LM_SEEDS      64u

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
    nc_u32 _pad1;
    nc_u32 _pad2;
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
static_assert(sizeof(NcGdpProjParams) % 16 == 0);
static_assert(sizeof(NcDsaKvWriteParams) % 16 == 0);
static_assert(sizeof(NcDsaIdxParams) % 16 == 0);
static_assert(sizeof(NcDsaMqaParams) % 16 == 0);
static_assert(sizeof(NcMtpUtilParams) % 16 == 0);
static_assert(sizeof(NcLmSeedParams) % 16 == 0);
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

// IEEE F32 -> sortable uint32 order key: NaN -> 0 (ranks below every finite/-inf), -0 == +0.
static inline uint nc_float_okey(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> lowest
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u; // -0 == +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

#endif // __METAL_VERSION__

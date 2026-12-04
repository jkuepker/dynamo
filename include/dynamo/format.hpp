#pragma once

// include/dynamo/format.hpp — Frozen Step-0 `.dynamo` v1 Binary Mmap Weight Bundle Specification
//
// Designed for zero-copy `mmap` + Metal `newBufferWithBytesNoCopy` on Apple M5 Max:
//   - File layout (all little-endian):
//       [0 .. 4095]                        DynamoHeader (4096 B)
//       [table_offset .. +table_bytes]     DynamoTensorDesc[num_tensors] (256 B each)
//       [json_meta_offset .. +json_bytes]  Optional UTF-8 JSON metadata (config, calibration, perms)
//       [data_offset .. total_file_bytes]  16 KiB-aligned payload; every tensor 128 B-aligned
//   - Supports ALL 4 weight tiers (`Native`, `P12`, `FP8Attn`, `Turbo`) and ALL 3 DSpark tiers
//     (`BF16`, `FP8`, `NVFP4_Sidecar`), plus exact FP8 `HeadScreen`, pre-deinterleaved `w13`,
//     pre-transposed `rel_proj_t`, and pre-folded DSpark Markov head.
//
// Python packer (`tools/pack_weights.py`) MUST match these exact structs, offsets, and tensor names.

#include "dynamo/types.hpp"

#include <cstdint>
#include <cstring>

namespace dynamo {

inline constexpr char     kDynamoMagic[8]      = {'D', 'Y', 'N', 'A', 'M', 'O', '0', '1'};
inline constexpr uint32_t kDynamoFormatVersion = 1;
inline constexpr uint64_t kDynamoHeaderBytes   = 4096;
inline constexpr uint64_t kDynamoPageAlign     = 16384; // 16 KiB Apple Silicon vm_page_size
inline constexpr uint64_t kDynamoTensorAlign   = 128;   // 128 B Metal cacheline / uint4 / NAX alignment
inline constexpr size_t   kDynamoNameMax       = 128;

// Feature flags in DynamoHeader::flags
enum DynamoBundleFlags : uint32_t {
    kFlagNone               = 0,
    kFlagDeinterleavedW13   = 1u << 0, // w13 stored [E, 2304, ...] with [0..1152)=gate, [1152..2304)=up
    kFlagTransposedRelProj  = 1u << 1, // rel_proj_t stored [1024, 16] BF16 (coalesced 32 B/dist load)
    kFlagHasHeadScreen      = 1u << 2, // unembed.screen_fp8 + screen_scale + screen_err_l2 present
    kFlagHasDSpark          = 1u << 3, // mtp.* tensors packed in bundle
    kFlagHasFoldedMarkov    = 1u << 4, // mtp.markov.fold_w [200058,256] + fold_b [200058] pre-computed
    kFlagHotExpertSorted    = 1u << 5, // expert indices 0..127 permuted by frequency (router+w13+w2 together)
    kFlagAwqFoldedIntoNorm  = 1u << 6, // Tier 2b: AWQ smooth scales folded offline into attn_norm
    kFlagNaxHalfReady       = 1u << 7, // FP4/FP8 tensors satisfy Metal 4 NAX `half` operand tile constraints
    kFlagPreScaledQueries   = 1u << 8, // AttnRes & cross-pass queries pre-multiplied by D^(-0.5)
    kFlagSplitSensitiveAttn = 1u << 9, // Tier 2a/2b: in_proj split into in_proj_main [8192] + wr_du/sink/kv_taps
    kFlagCodaNvfp4          = 1u << 10,// Tier 2b+: L20-23 coda experts quantized to calibrated NVFP4
    kFlagLagMajorSConv      = 1u << 11,// All sconv weights stored lag-major [4, C] (lag 0 = current) for coalesced loads
};

// Per-tensor quantization descriptor in DynamoTensorDesc::quant_kind
enum class QuantKind : uint16_t {
    None             = 0,  // Dense F32 / BF16 / F16
    NVFP4_G16        = 1,  // 2x E2M1 per U8 + F8_E4M3 1x16 scales + F32 amax (eff scale: (amax*2688/den)/2688)
    MXFP8_G32        = 2,  // F8_E4M3 + UE8M0 1x32 scales (bias 127)
    P12_Lossless     = 3,  // Lossless 12.016 bpw BF16: codes [N,3K/2] U8 (plane A/B) + aux [N+1+E] U32
    FP8_PerRow       = 4,  // F8_E4M3 + F32 per-row scale [N] (no shared multi-tensor scale collapse)
    FP8_HeadScreen   = 5,  // F8_E4M3 [V,D] + F32 scale [V] + F32 rigorous L2 error bound [V]
    NVFP4_AWQ_GPTQ   = 6,  // Calibrated NVFP4 (same decode math as NVFP4_G16, per-row or per-tensor amax)
    Affine4_G64      = 7,  // Compat: MLX/oQ4e 4-bit affine g64 (if imported)
    Affine8_G64      = 8,  // Compat: MLX/oQ4e 8-bit affine g64 (if imported)
    EXL3_MCG_K2      = 9,  // EXL3 2-bpw single-codebook mcg trellis (16x16 tiles, 64 B/tile, H128 suh/svh)
    EXL3_MCG_K3      = 10, // EXL3 3-bpw single-codebook mcg trellis (16x16 tiles, 96 B/tile, H128 suh/svh)
};

// Layout flags in DynamoTensorDesc::layout_flags
enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor         = 0,
    kLayoutTransposed       = 1u << 0,
    kLayoutDeinterleavedGU  = 1u << 1, // [0..I)=gate, [I..2I)=up
    kLayoutP12PlaneAB       = 1u << 2, // 8-elem chunks: W0,W1 plane A [8c..8c+8), W2 plane B [K+4c..K+4c+4)
    kLayoutNaxTileSwizzled  = 1u << 3, // Swizzled for Metal 4 mpp::tensor_ops::matmul2d (half x fp4/fp8)
};

#pragma pack(push, 1)

struct DynamoModelDims {
    uint32_t vocab_size_padded;    // 201024
    uint32_t vocab_size_real;      // 200058
    uint32_t hidden_size;          // 2304
    uint32_t num_layers;           // 24
    uint32_t core_start;           // 6
    uint32_t core_end;             // 18
    uint32_t num_passes;           // 3
    uint32_t num_q_heads;          // 24
    uint32_t num_kv_heads;         // 8
    uint32_t head_dim;             // 128
    uint32_t d_rel;                // 16
    uint32_t rel_extent;           // 1024
    uint32_t sliding_window;       // 1024
    uint32_t sconv_kernel;         // 4
    uint32_t attn_res_block_size;  // 6
    uint32_t num_experts;          // 128
    uint32_t top_k_experts;        // 8
    uint32_t intermediate_size;    // 1152
    uint32_t gate_rank;            // 64
    uint32_t local_layer_mask;     // kLocalLayerMask
    uint32_t nvfp4_layer_mask;     // kNvfp4LayerMask (or all 24 if kFlagCodaNvfp4)
    uint32_t mxfp8_layer_mask;     // kMxfp8LayerMask (or 0 if kFlagCodaNvfp4)
    uint32_t dspark_num_layers;    // 3
    uint32_t dspark_intermediate;  // 9216
    uint32_t dspark_markov_rank;   // 256
    uint32_t dspark_local_mask;    // (1<<0)|(1<<2)
    uint32_t dspark_tap_visits[4]; // {5, 23, 41, 48}
    float    rms_norm_eps;         // 1e-6
    float    qk_l2_clip;           // 22.627417
    float    rel_l2_clip;          // 8.0
    float    log_scaling_n_floor;  // 8192.0
    float    log_scaling_alpha;    // 0.1
    float    mlp_gate_softcap;     // 4.0
    float    mlp_up_softcap;       // 25.0
    float    route_scale;          // 8.0
    float    final_logit_softcap;  // 30.0
    float    dspark_rope_theta;    // 1e6
    uint32_t reserved[8];
};
static_assert(sizeof(DynamoModelDims) == 192, "DynamoModelDims size frozen at 192 B");

struct DynamoHeader {
    char            magic[8];              // "DYNAMO01"
    uint32_t        format_version;        // kDynamoFormatVersion (1)
    uint32_t        header_size;           // 4096
    uint8_t         weight_tier;           // WeightTier
    uint8_t         draft_tier;            // DraftWeightTier
    uint16_t        reserved_u16;
    uint32_t        flags;                 // DynamoBundleFlags bitmask
    uint32_t        num_tensors;           // Count of DynamoTensorDesc entries
    uint32_t        tensor_desc_size;      // 256
    uint64_t        table_offset;          // 4096
    uint64_t        table_bytes;           // num_tensors * 256
    uint64_t        json_meta_offset;      // Offset of optional UTF-8 JSON metadata
    uint64_t        json_meta_bytes;       // Length of JSON metadata (0 if none)
    uint64_t        data_offset;           // Aligned to kDynamoPageAlign (16384)
    uint64_t        data_bytes;            // Aligned to kDynamoPageAlign (16384)
    uint64_t        total_file_bytes;      // data_offset + data_bytes
    uint8_t         model_fp_blake3[32];   // Fingerprint salting SSD KV cache keys
    uint8_t         source_sha256[32];     // Source safetensors / snapshot hash
    DynamoModelDims dims;                  // 192 B
    uint8_t         padding[4096 - (8 + 4 + 4 + 1 + 1 + 2 + 4 + 4 + 4 + 8*7 + 32 + 32 + 192)];
};
static_assert(sizeof(DynamoHeader) == 4096, "DynamoHeader size frozen at 4096 B");

struct DynamoTensorDesc {
    char     name[kDynamoNameMax]; // NUL-terminated canonical tensor name
    uint16_t dtype;                // DType
    uint16_t quant_kind;           // QuantKind
    uint8_t  ndim;                 // 1..4
    uint8_t  layout_flags;         // TensorLayoutFlags
    uint16_t group_size;           // 0, 16, 32, or 64
    uint64_t shape[4];             // Logical/storage dimensions; unused dims = 0
    uint64_t data_offset;          // Byte offset relative to DynamoHeader::data_offset (% 128 == 0)
    uint64_t byte_length;          // Exact payload byte length
    uint64_t aux_offset;           // Optional companion offset relative to data_offset (0 if unused)
    uint64_t aux_bytes;            // Companion length (0 if unused; e.g. P12 aux or scales)
    float    scalar_scale;         // e.g. outer_scale_denom = 2688.0f (or 1.0f)
    uint32_t reserved_u32;
    uint64_t checksum_xxh64;       // Optional XXH64 over payload (0 if unchecked)
    uint8_t  reserved[40];
};
static_assert(sizeof(DynamoTensorDesc) == 256, "DynamoTensorDesc size frozen at 256 B");

#pragma pack(pop)

// ============================================================================
// Canonical Tensor Names inside `.dynamo` Bundles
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

inline bool validate_dynamo_header(const DynamoHeader& h) noexcept {
    if (std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) != 0) return false;
    if (h.format_version != kDynamoFormatVersion) return false;
    if (h.header_size != kDynamoHeaderBytes) return false;
    if (h.tensor_desc_size != sizeof(DynamoTensorDesc)) return false;
    if ((h.data_offset % kDynamoPageAlign) != 0) return false;
    if (h.total_file_bytes < h.data_offset + h.data_bytes) return false;
    return true;
}

} // namespace dynamo

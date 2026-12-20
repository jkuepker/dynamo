#pragma once

// include/dynamo/format.hpp — Frozen `.dynamo` v1/v2 Binary Mmap Weight Bundle Specification
// (roadmap §4.1, §5). Family identity + byte-frozen on-disk structs, family-agnostic.
//
// File layout (all little-endian):
//   [0 .. 4095]                              DynamoHeader (4096 B)
//   [table_offset .. +table_bytes]           DynamoTensorDesc[num_tensors] (256 B each)
//   [json_meta_offset .. +json_meta_bytes]   UTF-8 JSON metadata (structured "dynamo.bundle/v2" in v2)
//   [data_offset .. +data_bytes]             WIRED slab   (16 KiB aligned; tensors 128 B aligned)
//   [unwired_data_offset .. +unwired_bytes]  UNWIRED slab (v2 only; 16 KiB aligned; after wired slab)
//
// Compatibility (AGENTS.md §2.4): magic stays "DYNAMO01"; `format_version` discriminates. Every v1
// bundle decodes as ModelFamily::Inkling2 with unwired_data_bytes = 0 and is NEVER repacked. v2 only
// claims v1 reserved/padding bytes, proven below by static_assert(sizeof) + static_assert(offsetof).
//
// Family-scoped values (weight_tier, draft_tier, flags, DynamoModelDims contents, tensor names) are
// interpreted only by the owning backend (`src/models/<family>/`), e.g. `inkling2_constants.hpp`
// (WeightTier, DraftWeightTier, DynamoBundleFlags) and `inkling2_tensor_names.hpp`.
//
// Python packer (`tools/common/dynamo_format.py`) MUST match these exact structs and offsets.

#include "dynamo/types.hpp"  // Status, Hash256, ModelFamily (re-exported here, roadmap §4.1)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace dynamo {

// ============================================================================
// Family identity (roadmap §4.1)
// ============================================================================
// `enum class ModelFamily : uint16_t { Unknown = 0, Inkling2 = 1, Qwen4 = 2 }` is defined in
// `dynamo/types.hpp` (so `EngineConfig::family` can default to Unknown) and re-exported here.
static_assert(sizeof(ModelFamily) == 2, "ModelFamily occupies DynamoHeader bytes 18..19");

enum class TokenizerKind : uint8_t {
    Unknown              = 0,
    InklingTiktokenO200k = 1,  // tiktoken/tokenizer.model, o200k regex + 60 specials split out
    Qwen4Tiktoken        = 2,  // tiktoken.model
    Qwen4HfTokenizerJson = 3,  // tokenizer-compat/tokenizer.json (BPE merges + added_tokens)
    MuseGlimmerHfJson    = 4,  // Muse Glimmer 1.5 tokenizer.json (o200k + ByteLevel)
};

// ============================================================================
// Header constants
// ============================================================================
inline constexpr char     kDynamoMagic[8]        = {'D', 'Y', 'N', 'A', 'M', 'O', '0', '1'}; // unchanged in v2
inline constexpr uint32_t kDynamoFormatVersionV1 = 1;
inline constexpr uint32_t kDynamoFormatVersionV2 = 2;
inline constexpr uint64_t kDynamoHeaderBytes     = 4096;
inline constexpr uint64_t kDynamoTensorDescBytes = 256;
inline constexpr uint64_t kDynamoPageAlign       = 16384; // 16 KiB Apple Silicon vm_page_size
inline constexpr uint64_t kDynamoTensorAlign     = 128;   // 128 B Metal cacheline / uint4 / NAX alignment
inline constexpr size_t   kDynamoNameMax         = 128;

// ============================================================================
// Per-tensor quantization descriptor in DynamoTensorDesc::quant_kind (0..10 unchanged from v1)
// ============================================================================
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
    FP8_Block128     = 11, // data F8_E4M3 [N, K]; aux F32 weight_scale_inv [N/128, K/128] (multiplicative);
                           // w[n,k] = float(fp8[n,k]) * scale_inv[n/128, k/128]   (group_size = 128)
                           // Qwen4: ROUTED MoE EXPERTS ONLY (trunk + mtp.layers.0). N % 128 == K % 128 == 0
                           // is asserted (gate/up [512,2048] -> aux [4,16]; down [2048,512] -> aux [16,4]).
    FP8_Embedding    = 12, // data F8_E4M3 [rows, dim]; ONE per-tensor scalar scale in scalar_scale; aux_bytes = 0
                           // E[r, d] = bf16_rne(float(fp8[r, d]) * scalar_scale); gathered, never GEMM'd
                           // Qwen4 PLE: [160,003,584, 128], scalar_scale = 0.005126953125f (BF16 0x3BA8)
    DynamoQ_WHT_Int8 = 13, // data I8  [N, K] two's complement; aux F16|BF16 group scales [N, K/G]; DynamoQMeta
    DynamoQ_WHT_Int4 = 14, // data I4_PACKED [N, K/2 B];         aux scales [N, K/G];          DynamoQMeta
    DynamoQ_WHT_Int2 = 15, // data I2_PACKED [N, K/4 B];         aux scales [N, K/G];          DynamoQMeta
    DynamoQ_Row_Int4 = 16, // gathered tables (PLE/embeddings): data I4_PACKED [R, d/2]; aux F16 scale [R]; no rot
    Fitq_Packed      = 17, // .fitq -> .dynamo passthrough: data = streams, aux = s_row || out_signs; FitqMeta
    Fitq_Plain8      = 18, // .fitq -> .dynamo passthrough plain8; FitqMeta
    Fitq_Int8Row     = 19, // .fitq -> .dynamo passthrough int8row; FitqMeta
};

// Layout flags in DynamoTensorDesc::layout_flags
enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor         = 0,
    kLayoutTransposed       = 1u << 0,
    kLayoutDeinterleavedGU  = 1u << 1, // [0..I)=gate, [I..2I)=up
    kLayoutP12PlaneAB       = 1u << 2, // 8-elem chunks: W0,W1 plane A [8c..8c+8), W2 plane B [K+4c..K+4c+4)
    kLayoutNaxTileSwizzled  = 1u << 3, // Swizzled for Metal 4 mpp::tensor_ops::matmul2d (half x fp4/fp8)
    kLayoutNaxNativePacked  = 1u << 4, // Row-major [N,K] packed in native Metal 4 int4b/int2b LSB-first order
};

// Per-tensor flags in DynamoTensorDesc::tensor_flags (v2 only; forced to 0 when format_version == 1).
enum TensorFlags : uint32_t {
    kTensorNone      = 0,
    kTensorUnwired   = 1u << 0,  // data_offset/aux_offset relative to unwired_data_offset (not data_offset)
    kTensorMtpModule = 1u << 1,  // belongs to the built-in MTP drafter (resolved only if spec == Mtp)
    // bits 2..31 reserved (0)
};

#pragma pack(push, 1)

// 192 B model-dimension block embedded in DynamoHeader at offset 152.
// INKLING2 DIMS BLOCK: written by the Inkling2 packers (values in comments are Inkling-2-Mini's) and
// interpreted only by `src/models/inkling2/`. Every other family writes ALL-ZERO bytes here and reads
// its dims from the bundle JSON metadata (roadmap §5.6–§5.7).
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
    uint32_t local_layer_mask;     // inkling2::kLocalLayerMask
    uint32_t nvfp4_layer_mask;     // inkling2::kNvfp4LayerMask (or all 24 if kFlagCodaNvfp4)
    uint32_t mxfp8_layer_mask;     // inkling2::kMxfp8LayerMask (or 0 if kFlagCodaNvfp4)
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

struct DynamoHeader {                        // offset  v1 meaning             v2 meaning
    char            magic[8];                //    0    "DYNAMO01"             same
    uint32_t        format_version;          //    8    1                      2
    uint32_t        header_size;             //   12    4096                   same
    uint8_t         weight_tier;             //   16    WeightTier             family-scoped tier
    uint8_t         draft_tier;              //   17    DraftWeightTier        family-scoped tier
    uint16_t        model_family;            //   18    reserved_u16 (IGNORED) ModelFamily (!= 0)
    uint32_t        flags;                   //   20    DynamoBundleFlags      family-scoped flags
    uint32_t        num_tensors;             //   24
    uint32_t        tensor_desc_size;        //   28    256
    uint64_t        table_offset;            //   32
    uint64_t        table_bytes;             //   40
    uint64_t        json_meta_offset;        //   48
    uint64_t        json_meta_bytes;         //   56
    uint64_t        data_offset;             //   64    payload                WIRED slab offset
    uint64_t        data_bytes;              //   72    payload                WIRED slab bytes
    uint64_t        total_file_bytes;        //   80
    uint8_t         model_fp_blake3[32];     //   88
    uint8_t         source_sha256[32];       //  120
    DynamoModelDims dims;                    //  152..343  Inkling2 dims       Inkling2 dims; ALL-ZERO otherwise
    // ---- v2 fields carved from v1 padding. NEVER read when format_version == 1. ----
    uint64_t        unwired_data_offset;     //  344    (padding)              UNWIRED slab offset (0 if none)
    uint64_t        unwired_data_bytes;      //  352    (padding)              UNWIRED slab bytes  (0 if none)
    uint8_t         tokenizer_kind;          //  360    (padding)              TokenizerKind (!= 0)
    uint8_t         v2_reserved[7];          //  361    (padding)              must be 0
    uint8_t         padding[4096 - 368];     //  368..4095                     must be 0
};
// v1 padding was 4096 - (8+4+4+1+1+2+4+4+4+8*7+32+32+192) = 4096 - 344 = 3752 B starting at 344.
// v2 consumes 8+8+1+7 = 24 B, leaving 4096 - 368 = 3728 B starting at 368. Both sum to 4096.
static_assert(sizeof(DynamoModelDims) == 192,                     "dims frozen");
static_assert(sizeof(DynamoHeader) == 4096,                       "header frozen at 4096 B");
static_assert(sizeof(DynamoHeader) == kDynamoHeaderBytes,         "header frozen at 4096 B");
static_assert(offsetof(DynamoHeader, format_version)      ==   8, "v1 layout");
static_assert(offsetof(DynamoHeader, header_size)         ==  12, "v1 layout");
static_assert(offsetof(DynamoHeader, weight_tier)         ==  16, "v1 layout");
static_assert(offsetof(DynamoHeader, draft_tier)          ==  17, "v1 layout");
static_assert(offsetof(DynamoHeader, model_family)        ==  18, "v1 reserved_u16 slot");
static_assert(offsetof(DynamoHeader, flags)               ==  20, "v1 layout");
static_assert(offsetof(DynamoHeader, num_tensors)         ==  24, "v1 layout");
static_assert(offsetof(DynamoHeader, tensor_desc_size)    ==  28, "v1 layout");
static_assert(offsetof(DynamoHeader, table_offset)        ==  32, "v1 layout");
static_assert(offsetof(DynamoHeader, json_meta_offset)    ==  48, "v1 layout");
static_assert(offsetof(DynamoHeader, data_offset)         ==  64, "v1 layout");
static_assert(offsetof(DynamoHeader, data_bytes)          ==  72, "v1 layout");
static_assert(offsetof(DynamoHeader, total_file_bytes)    ==  80, "v1 layout");
static_assert(offsetof(DynamoHeader, model_fp_blake3)     ==  88, "v1 layout");
static_assert(offsetof(DynamoHeader, source_sha256)       == 120, "v1 layout");
static_assert(offsetof(DynamoHeader, dims)                == 152, "v1 layout");
static_assert(offsetof(DynamoHeader, unwired_data_offset) == 344, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, unwired_data_bytes)  == 352, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, tokenizer_kind)      == 360, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, v2_reserved)         == 361, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, padding)             == 368, "v2 padding start");

struct DynamoTensorDesc {        // offset
    char     name[kDynamoNameMax]; //   0  NUL-terminated canonical tensor name
    uint16_t dtype;              // 128  DType
    uint16_t quant_kind;         // 130  QuantKind
    uint8_t  ndim;               // 132  1..4
    uint8_t  layout_flags;       // 133  TensorLayoutFlags
    uint16_t group_size;         // 134  0/16/32/64; 128 for FP8_Block128
    uint64_t shape[4];           // 136  Logical/storage dimensions; unused dims = 0
    uint64_t data_offset;        // 168  relative to the tensor's slab (128 B aligned)
    uint64_t byte_length;        // 176  Exact payload byte length
    uint64_t aux_offset;         // 184  same slab as data (0 if unused)
    uint64_t aux_bytes;          // 192  0 => no companion (e.g. P12 aux or scales)
    float    scalar_scale;       // 200  e.g. NVFP4 outer_scale_denom = 2688.0f, FP8_Embedding scale (or 1.0f)
    uint32_t tensor_flags;       // 204  v1: reserved_u32 (IGNORED); v2: TensorFlags
    uint64_t checksum_xxh64;     // 208  Optional XXH64 over payload (0 if unchecked)
    uint8_t  reserved[40];       // 216
};
static_assert(sizeof(DynamoTensorDesc) == 256,                    "descriptor frozen");
static_assert(sizeof(DynamoTensorDesc) == kDynamoTensorDescBytes, "descriptor frozen");
static_assert(offsetof(DynamoTensorDesc, dtype)          == 128,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, quant_kind)     == 130,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, ndim)           == 132,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, group_size)     == 134,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, shape)          == 136,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, data_offset)    == 168,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, byte_length)    == 176,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, aux_offset)     == 184,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, aux_bytes)      == 192,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, scalar_scale)   == 200,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, tensor_flags)   == 204,  "v1 reserved_u32 slot");
static_assert(offsetof(DynamoTensorDesc, checksum_xxh64) == 208,  "v1 layout");
static_assert(offsetof(DynamoTensorDesc, reserved)       == 216,  "v1 layout");

#pragma pack(pop)

// ============================================================================
// Phase B/C reserved[40] per-tensor overlays (READ ONLY when quant_kind in [13..19])
// ============================================================================
inline constexpr uint32_t kDynamoQMetaMagic = 0x314D5144u; // 'DQM1'
inline constexpr uint32_t kFitqMetaMagic    = 0x314D5146u; // 'FQM1'

inline constexpr uint8_t kDynamoQFlagSymmetric     = 1u << 0;
inline constexpr uint8_t kDynamoQFlagWeightHasInvB = 1u << 1;
inline constexpr uint8_t kDynamoQFlagSharedActRot  = 1u << 2;

#pragma pack(push, 1)
struct DynamoQMeta {
    uint32_t magic;              // +0  (216) 'DQM1' = 0x314D5144
    uint8_t  meta_version;       // +4  (220) 1
    uint8_t  bits;               // +5  (221) 8 | 4 | 2
    uint8_t  scale_dtype;        // +6  (222) DType::F16 (2) | DType::BF16 (1)
    uint8_t  rot_in_log2;        // +7  (223) 7 (WHT-128) | 8 (WHT-256) | 0 (Row_Int4)
    uint8_t  rot_out_log2;       // +8  (224) 0 in v1
    uint8_t  sign_mode;          // +9  (225) 0 none | 1 SIGN_BITS tensor | 2 seeded generator
    uint8_t  pack_order;         // +10 (226) 0 = LSB-first
    uint8_t  flags;              // +11 (227) bit0 symmetric, bit1 weight_has_1_over_b, bit2 shared_act_rot
    uint64_t sign_seed;          // +12 (228) sign_mode 2 seed
    uint32_t sign_tensor_index;  // +20 (236) sign_mode 1 tensor index (else 0xFFFFFFFF)
    uint32_t act_group_id;       // +24 (240) load-time activation rotation dedup key
    float    calib_dkl;          // +28 (244) diagnostic solver delta-KL21
    uint8_t  reserved[8];        // +32 (248..255) must be 0
};

struct FitqMeta {
    uint32_t magic;              // +0  (216) 'FQM1' = 0x314D5146
    uint8_t  meta_version;       // +4  (220) 1
    uint8_t  code;               // +5  (221) FitqCode
    uint16_t rot_in;             // +6  (222) e.g. 2048 | 256 | 0
    uint16_t rot_out;            // +8  (224) e.g. 128 | 1 | 0
    uint16_t reserved_u16;       // +10 (226) must be 0
    float    unit;               // +12 (228) FITQ trellis unit scalar
    uint32_t sign_tensor_index;  // +16 (232) index into tensor table (else 0xFFFFFFFF)
    uint8_t  reserved[20];       // +20 (236..255) must be 0
};
#pragma pack(pop)

static_assert(sizeof(DynamoQMeta) == 40, "DynamoQMeta must fill reserved[40] exactly");
static_assert(sizeof(FitqMeta) == 40,    "FitqMeta must fill reserved[40] exactly");
static_assert(offsetof(DynamoTensorDesc, reserved) == 216, "overlay anchor frozen");
static_assert(offsetof(DynamoTensorDesc, reserved) + sizeof(DynamoQMeta) == sizeof(DynamoTensorDesc), "ends at 256");
static_assert(offsetof(DynamoQMeta, sign_seed) == 12 && offsetof(DynamoQMeta, reserved) == 32, "overlay layout");

inline DynamoQMeta dynamoq_meta(const DynamoTensorDesc& d) noexcept {
    DynamoQMeta m{};
    std::memcpy(&m, d.reserved, sizeof(m));
    return m;
}

inline FitqMeta fitq_meta(const DynamoTensorDesc& d) noexcept {
    FitqMeta m{};
    std::memcpy(&m, d.reserved, sizeof(m));
    return m;
}

// ============================================================================
// Decoded bundle identity & FITQ v1.0 descriptors (family-agnostic)
// ============================================================================
enum class BundleContainer : uint8_t {
    Dynamo = 0,
    Fitq   = 1,
};

enum class FitqCode : uint8_t {
    Unknown  = 0,
    T2       = 1,
    T2p5     = 2,
    T3       = 3,
    T3p5     = 4,
    T4       = 5,
    T5       = 6,
    T6       = 7,
    Plain8   = 8,
    Int8Row  = 9,
    Bf16     = 10,
    I64      = 11,
    SignBits = 12,
};

enum class FitqRecordKind : uint8_t {
    Unknown = 0,
    Packed  = 1,
    Plain8  = 2,
    Int8Row = 3,
    Exact   = 4,
    Signs   = 5,
};

enum class FitqResidency : uint8_t {
    Wired           = 0,
    UnwiredHostOnly = 1,
    Skip            = 2,
};

struct FitqPartSlice {
    uint64_t    rel_offset = 0;       // Relative to payload data_start (16 + header_len)
    uint64_t    byte_length = 0;
    const void* host_ptr    = nullptr;
};

struct FitqTensorInfo {
    FitqRecordKind kind       = FitqRecordKind::Unknown;
    FitqCode       code       = FitqCode::Unknown;
    uint32_t       rows       = 0;
    uint32_t       cols       = 0;
    uint32_t       rot_in     = 0;
    uint32_t       rot_out    = 0;
    uint32_t       sign_block = 0;    // Non-zero for Signs records (e.g. 256, 2048)
    float          unit       = 1.0f;
    char           role[32]   = {};   // Optional generic FITQ JSON role tag (e.g. "table", "vision")
    char           sign_in[kDynamoNameMax] = {}; // Optional shared input sign record name
    FitqPartSlice  primary{};         // Packed: streams | Plain8: u8 | Int8Row: u8 | Exact: data | Signs: bits
    FitqPartSlice  s_row{};           // Packed/Plain8: fp16 [rows] | Int8Row: scale fp16 [rows]
    FitqPartSlice  out_signs{};       // Packed/Plain8 (when rot_out > 1): bit-packed out_signs
};

struct FitqLoadOptions {
    using ClassifyFn = FitqResidency (*)(const FitqTensorInfo& info, std::string_view name, void* ctx);
    ClassifyFn classify            = nullptr;
    void*      classify_ctx        = nullptr;
    bool       skip_vision         = true;
    bool       verify_payload      = false;
    bool       wire_weights_on_start = true;
    bool       prefault_unwired    = false;
};

struct BundleInfo {
    std::string     path;
    ModelFamily     family              = ModelFamily::Unknown;
    uint32_t        format_version      = 0;  // 1 | 2 (or 1 when container == Fitq)
    TokenizerKind   tokenizer_kind      = TokenizerKind::Unknown;
    BundleContainer container           = BundleContainer::Dynamo;
    uint8_t         weight_tier         = 0;  // family-scoped enum value
    uint8_t         draft_tier          = 0;  // family-scoped enum value
    uint32_t        flags               = 0;  // family-scoped bundle flags
    uint64_t      wired_data_offset   = 0, wired_data_bytes = 0;
    uint64_t      unwired_data_offset = 0, unwired_data_bytes = 0;
    uint64_t      total_file_bytes    = 0;
    Hash256       model_fp{};
    std::string   json_meta;                // UTF-8 (may be empty for v1)
};

// Validate a raw header and decode its family identity + slab geometry (roadmap §5.5).
// Implemented in `src/format/bundle_header.cpp`.
//   - Common checks (exactly the v1 validator, never stricter for v1): magic, header_size == 4096,
//     tensor_desc_size == 256, data_offset % 16 KiB == 0, total_file_bytes >= data_offset + data_bytes.
//   - v1: family = Inkling2, tokenizer_kind = InklingTiktokenO200k, unwired slab = {0, 0};
//     bytes 18..19 and 344..4095 are ignored.
//   - v2: model_family != 0, tokenizer_kind != 0, wired size 16 KiB aligned, unwired slab aligned,
//     non-overlapping (after the wired slab) and in bounds.
//   - Any other format_version => ErrorCode::Unsupported.
// On success fills every BundleInfo field except `path` and `json_meta` (set by the caller, e.g.
// ModelRegistry::peek_bundle, which reads the JSON meta separately).
Status decode_bundle_header(const DynamoHeader& h, BundleInfo* out);
Status validate_dynamoq_meta(const DynamoTensorDesc& d, uint32_t num_tensors);

} // namespace dynamo

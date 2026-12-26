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
//
// The byte-frozen on-disk structs (header, tensor descriptor, dims, DynamoQMeta, FitqMeta), the quantization /
// layout / tensor-flag values and the FITQ code enums are owned by `armature/format.hpp` (shared with the other
// engines, with its own byte-exact static_asserts); the names below are thin aliases so every `dynamo::` call
// site keeps compiling unchanged. Dynamo-only policy stays here: `ModelFamily` / `TokenizerKind` enums,
// `BundleInfo`, the Dynamo-flavored `decode_bundle_header` adapter (DYNAMO01 only) and `validate_dynamoq_meta`.
//
// Contract-change note: the types are now `armature::format` types, so unqualified calls to
// `decode_bundle_header(hdr, nullptr)` are ambiguous via ADL (cast the null to `BundleInfo*`).

#include "armature/format.hpp"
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
    NemoChonkTekken      = 5,  // Mistral Tekken v15 tekken.json (262,144 ids)
};

// ============================================================================
// Header constants
// ============================================================================
using armature::format::kDynamoMagic;  // "DYNAMO01", unchanged in v2
inline constexpr uint32_t kDynamoFormatVersionV1 = armature::format::kFormatVersionV1;
inline constexpr uint32_t kDynamoFormatVersionV2 = armature::format::kFormatVersionV2;
inline constexpr uint64_t kDynamoHeaderBytes     = armature::format::kHeaderBytes;
inline constexpr uint64_t kDynamoTensorDescBytes = armature::format::kTensorDescBytes;
inline constexpr uint64_t kDynamoPageAlign       = armature::format::kPageAlign;    // 16 KiB Apple Silicon vm_page_size
inline constexpr uint64_t kDynamoTensorAlign     = armature::format::kTensorAlign;  // 128 B Metal cacheline / uint4 / NAX alignment
inline constexpr size_t   kDynamoNameMax         = armature::format::kNameMax;

// ============================================================================
// Per-tensor quantization descriptor in DynamoTensorDesc::quant_kind (0..10 unchanged from v1)
// ============================================================================
// Ids 0..12 are shared with STATOR01; 13..19 are DYNAMO01-specific (DynamoQ_* 13..16, Fitq_* 17..19):
//   FP8_Block128 (11): data F8_E4M3 [N, K]; aux F32 weight_scale_inv [N/128, K/128] (multiplicative); group_size 128.
//     Qwen4: ROUTED MoE EXPERTS ONLY. FP8_Embedding (12): ONE per-tensor scalar scale in scalar_scale; aux_bytes = 0.
//   DynamoQ_WHT_Int{8,4,2}: DynamoQMeta overlay, aux group scales [N, K/G]. DynamoQ_Row_Int4: gathered tables, no rot.
//   Fitq_{Packed,Plain8,Int8Row}: `.fitq` -> `.dynamo` passthrough, FitqMeta overlay.
using QuantKind = armature::format::DynamoQuantKind;

// Layout flags in DynamoTensorDesc::layout_flags
enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor         = armature::format::kLayoutRowMajor,
    kLayoutTransposed       = armature::format::kLayoutTransposed,
    kLayoutDeinterleavedGU  = armature::format::kLayoutDeinterleavedGU,  // [0..I)=gate, [I..2I)=up
    kLayoutP12PlaneAB       = armature::format::kLayoutP12PlaneAB,       // 8-elem chunks: W0,W1 plane A, W2 plane B
    kLayoutNaxTileSwizzled  = armature::format::kLayoutNaxTileSwizzled,  // Swizzled for Metal 4 matmul2d (half x fp4/fp8)
    kLayoutNaxNativePacked  = armature::format::kLayoutDynamoNaxNativePacked,  // native Metal 4 int4b/int2b LSB-first
};

// Per-tensor flags in DynamoTensorDesc::tensor_flags (v2 only; forced to 0 when format_version == 1).
enum TensorFlags : uint32_t {
    kTensorNone      = armature::format::kTensorNone,
    kTensorUnwired   = armature::format::kTensorUnwired,    // offsets relative to unwired_data_offset
    kTensorMtpModule = armature::format::kTensorMtpModule,  // belongs to the built-in MTP drafter (spec == Mtp)
    // bits 2..31 reserved (0)
};

// Byte-frozen on-disk structs (static_asserted in armature/format.hpp).
//   DynamoModelDims: 192 B dims block at header offset 152. INKLING2 DIMS BLOCK: written by the Inkling2 packers and
//     interpreted only by `src/models/inkling2/`; every other family writes ALL-ZERO bytes here and reads its dims
//     from the bundle JSON metadata (roadmap §5.6–§5.7).
//   DynamoHeader: 4096 B. v2 claims only v1 padding bytes 344..367 (unwired slab, tokenizer_kind, v2_reserved).
//   DynamoTensorDesc: 256 B; `reserved[40]` @ 216 overlays DynamoQMeta / FitqMeta for quant_kind 13..19.
using DynamoModelDims  = armature::format::BundleModelDims;
using DynamoHeader     = armature::format::BundleHeader;
using DynamoTensorDesc = armature::format::BundleTensorDesc;

// ============================================================================
// Phase B/C reserved[40] per-tensor overlays (READ ONLY when quant_kind in [13..19])
// ============================================================================
using armature::format::kDynamoQMetaMagic;  // 'DQM1'
using armature::format::kFitqMetaMagic;     // 'FQM1'

inline constexpr uint8_t kDynamoQFlagSymmetric     = 1u << 0;
inline constexpr uint8_t kDynamoQFlagWeightHasInvB = 1u << 1;
inline constexpr uint8_t kDynamoQFlagSharedActRot  = 1u << 2;

using DynamoQMeta = armature::format::DynamoQMeta;
using FitqMeta    = armature::format::FitqMeta;

// Same entities as the armature accessors (a distinct dynamo overload would be ambiguous through ADL).
using armature::format::dynamoq_meta;
using armature::format::fitq_meta;
using armature::format::validate_fitq_meta;

// ============================================================================
// Decoded bundle identity & FITQ v1.0 descriptors (family-agnostic)
// ============================================================================
enum class BundleContainer : uint8_t {
    Dynamo = 0,
    Fitq   = 1,
};

// On-disk FITQ code / record-kind values (T2..T6 = 1..7, Plain8 = 8, Int8Row = 9, Bf16 = 10, I64 = 11,
// SignBits = 12) are owned by armature::format.
using FitqCode       = armature::format::FitqCode;
using FitqRecordKind = armature::format::FitqRecordKind;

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

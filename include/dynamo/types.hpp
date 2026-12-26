#pragma once

// include/dynamo/types.hpp — Frozen v2 family-agnostic fundamental enums & config structs.
//
// Pure C++20 header — compiles cleanly in both .cpp and Objective-C++ .mm translation units.
//
// FAMILY ISOLATION RULE (AGENTS.md §2.3): this header carries ZERO model-family constants
// (vocab, head_dim, layer counts, special token ids, visit helpers, weight tiers). Those live in
// `namespace dynamo::inkling2` (`src/models/inkling2/inkling2_constants.hpp`) and
// `namespace dynamo::qwen4` (`src/models/qwen4/`). Geometry flows in via `KVPoolGeometry`,
// `BundleInfo`, and `Tokenizer::special_ids()`.

#include "armature/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dynamo {

// Shared pure-C++20 core value types provided by `armature` (third_party/armature).
using Hash256        = armature::Hash256;
using KVDtype        = armature::KVDtype;
using FinishReason   = armature::FinishReason;
using ErrorCode      = armature::ErrorCode;
using Status         = armature::Status;
using SamplingParams = armature::SamplingParams;
using RequestMetrics = armature::RequestMetrics;

// ============================================================================
// Engine-wide generic limits
// ============================================================================
// Maximum rows of one rows-exact decode / verify step (anchor + drafts). G0 rows-exact invariant
// holds for R = 1..kMaxTokensPerStep in every family (Inkling P12 R<=8, Qwen4 MTP R = 1 + k <= 8).
// Sole exception: Inkling's migrated R = 12 tree verify (family-internal).
inline constexpr uint32_t kMaxTokensPerStep = 8;

// ============================================================================
// Model family identity (on-disk value of DynamoHeader::model_family in `.dynamo` v2).
// Re-exported by `dynamo/format.hpp` (roadmap §4.1); defined here so EngineConfig can default it.
// ============================================================================
enum class ModelFamily : uint16_t {
    Unknown     = 0,  // auto-detect (EngineConfig) / invalid (bundle)
    Inkling2    = 1,  // thinkingmachines/Inkling-2-Mini (`inkling2_loop`); every `.dynamo` v1 bundle
    Qwen4       = 2,  // Qwen/Qwen4-35B-A3B-FP8 (`.dynamo` v2 only)
    MuseGlimmer = 3,  // meta-models/Muse-Glimmer-1.5-30B-NVFP4 (`.dynamo` v2 only)
    NemoChonk   = 4,  // mistralai/NemoChonk-Nano-95B-A7B-Preview (`.dynamo` v2 only)
};

// ============================================================================
// Core Enums
// ============================================================================
enum class DType : uint16_t {
    F32             = 0,
    BF16            = 1,
    F16             = 2,
    U8              = 3,
    I8              = 4,
    I32             = 5,
    U32             = 6,
    U64             = 7,
    FP8_E4M3        = 8,   // float8_e4m3fn
    FP8_E5M2        = 9,
    UE8M0           = 10,  // unsigned 8-bit exponent (bias 127) for MXFP8 1x32
    FP4_E2M1_PACKED = 11,  // 2x E2M1 nibbles packed per U8 (low=even col, high=odd col)
    P12_CODES       = 12,  // Lossless 12-bit BF16 plane A/B stream (3*K/2 bytes per row)
    P12_AUX         = 13,  // U32 row descriptors ((start_n<<8)|b_n) + escape coords ((col<<16)|bf16)
    I4_PACKED       = 14,  // 2 elements / byte, LSB-first two's complement (Metal 4 int4b_format)
    I2_PACKED       = 15,  // 4 elements / byte, LSB-first two's complement (Metal 4.1 int2b_format)
    SIGN_BITS       = 16,  // u32 words, bit (i & 31) of word i >> 5 set <=> sigma_i = -1
    U4_PACKED       = 17,  // 2 elements / byte, LSB-first unsigned (Metal 4 uint4b_format)
};

enum class SpecMode : uint8_t {
    Off        = 0,
    SuffixOnly = 1,  // Stage 0: <5 us CPU Suffix-Automaton prompt lookup
    DSpark     = 2,  // Inkling2 Stage 1: DSpark MTP7 only
    Cascade    = 3,  // Inkling2 Stage 0 Suffix-Automaton -> Stage 1 DSpark MTP7
    Mtp        = 4,  // Qwen4 built-in 1-layer MTP drafter (M3)
    DFlash2    = 5,  // Qwen4 standalone DFlash2 block-8 drafter
    SuffixDFlash2 = 6, // Stage 0 Suffix-Automaton -> Stage 1 DFlash2
    SuffixMtp  = 7,  // Stage 0 Suffix-Automaton -> Stage 1 MTP
    NaxDraft16 = 8,  // Phase D custom BM=16 NAX drafter
    SoloSpec   = 9,  // Phase T Qwen4 self-speculative row-selective LoRA (+ LiteTree) drafter
};

// ============================================================================
// Runtime Configuration & Sampling Structs
// (FinishReason / ErrorCode / Status / SamplingParams / RequestMetrics are aliased from `armature` above;
//  `ErrorCode::BackendError` (== 5) is the former `MetalError`.)
// ============================================================================

struct SpecConfig {
    SpecMode mode                   = SpecMode::Cascade; // Backend ModelDefaults::default_spec overrides when not explicit
    uint8_t  draft_tier             = 0;      // Family-scoped draft weight tier (e.g. inkling2::DraftWeightTier)
    uint32_t max_draft_k            = 7;      // Drafts per verify step; 1 + max_draft_k <= kMaxTokensPerStep
    bool     adaptive_cut           = true;   // cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)
    float    fixed_cut              = 0.50f;  // used if adaptive_cut == false
    float    per_step_tau           = 0.0f;   // 0.0 = disabled (use cumulative cut)
    bool     sampled_spec           = true;   // exact T>0 rejection sampling (zero-bias Mode B)
    bool     use_open_verify        = true;   // MLX-Serve commitOpen zero-rollback cursor
    uint32_t suffix_min_ngram       = 6;      // Stage-0 Suffix Automaton min match (TensorFold)
    uint32_t suffix_confident_match = 24;
    uint32_t suffix_max_k           = 16;
    uint32_t suffix_cooldown_steps  = 16;     // Cooldown after consecutive full reject
    bool     enable_head_screen     = true;   // greedy 1-row exact FP8 screen (C_cap=64) where supported
};

struct EngineConfig {
    std::string model_path;            // Path to packed `.dynamo` bundle (or Inkling HF checkpoint dir)
    ModelFamily family                 = ModelFamily::Unknown; // Unknown = auto-detect from bundle header
    std::string tokenizer_dir;         // Tokenizer directory (empty => ModelDefaults::tokenizer_dir_candidates)
    std::string metallib_path;         // Explicit `.metallib` override (`--metallib`); wins over metallib_dir
    std::string metallib_dir;          // Directory holding `<family>.metallib` (`--metallib-dir`; empty => build default)
    std::string served_model_name;     // Empty => ModelDefaults::served_model_name
    std::string ssd_cache_dir;         // Empty = RAM-only prefix cache
    uint64_t    ssd_cache_max_bytes    = 64ULL * 1024 * 1024 * 1024; // 64 GiB default NVMe SSD cache cap
    uint64_t    ram_cache_max_bytes    = 8ULL * 1024 * 1024 * 1024;  // 8 GiB unwired L1 RAM radix tier
    uint32_t    max_model_len          = 65536;
    uint32_t    max_num_seqs           = 16;
    uint32_t    prefill_chunk          = 2048;  // Multiple of 64 (Qwen4 DeltaNet absolute chunk grid)
    uint32_t    busy_chunk             = 2048;  // Multiple of 64
    uint32_t    kv_page_tokens         = 256;   // 1:1 with SSD Global Pages (.ips)
    uint32_t    ssd_io_threads         = 4;     // 4-8 F_NOCACHE + F_RDAHEAD=0 pread workers
    KVDtype     kv_dtype               = KVDtype::BF16;
    SpecConfig  spec                   = {};
    bool        wire_weights_on_start  = true;  // Sharded <=24 MTLResidencySets; eliminates 160-220 ms stall
    bool        prefault_unwired       = false; // Pre-fault unwired slabs (e.g. Qwen4 PLE) at startup
    bool        enable_prefix_cache    = true;
    bool        enable_ring_snapshots  = true;  // Prompt-boundary recurrent/ring snapshots for exact chat reuse
    bool        enable_int8_qk_prefill = false; // Opt-in --int8-qk NAX long-context prefill
    bool        enable_macro_fused     = true;  // Macro-fused layer path (fallback: modular path)
    bool        strict_rows_exact      = false; // True enforces bitwise 1-row==R-row; False unlocks KV-sharing GQA Split-K
    std::string draft_model_path;               // Explicit drafter checkpoint override (--draft-model)
    std::string mtp_sidecar_path;               // Optional MTP sidecar bundle (--mtp-sidecar)
    bool        verify_fitq_payload    = false; // Verify full FITQ payload SHA-256 at startup (--verify-fitq-payload)
};

} // namespace dynamo

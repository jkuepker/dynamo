#pragma once

// src/models/inkling2/inkling2_constants.hpp — Inkling-2-Mini (`inkling2_loop`) architectural constants,
// weight tiers, bundle flags, special token ids, and visit-schedule helpers.
//
// Moved verbatim (values unchanged) from v0.18.0 `include/dynamo/types.hpp`, `include/dynamo/format.hpp`,
// and `include/dynamo/kv_cache.hpp` into `namespace dynamo::inkling2` (roadmap Appendix A, M1.3).
//
// INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`). `include/dynamo/` and
// `src/{metal,format,kernels,cache,tokenizer,server}/` must NEVER include this header (AGENTS.md §2.3).

#include <array>
#include <cstdint>

namespace dynamo::inkling2 {

// ============================================================================
// Exact Inkling-2-Mini (`inkling2_loop`) Architectural Constants
// ============================================================================
inline constexpr uint32_t kHiddenSize          = 2304;
inline constexpr uint32_t kNumLayers           = 24;
inline constexpr uint32_t kCoreStart           = 6;
inline constexpr uint32_t kCoreEnd             = 18;   // exclusive: layers 6..17
inline constexpr uint32_t kNumCoreLayers       = 12;
inline constexpr uint32_t kNumPasses           = 3;
inline constexpr uint32_t kNumVisits           = 48;   // 6 prelude + 12*3 core + 6 coda
inline constexpr uint32_t kNumFullLayers       = 4;    // {5, 11, 17, 23}
inline constexpr uint32_t kNumFullVisits       = 8;    // {5, 11, 17, 23, 29, 35, 41, 47}
inline constexpr uint32_t kNumLocalVisits      = 40;
inline constexpr uint32_t kNumLoopedVisits     = 24;   // visits 18..41 (passes 1 & 2)

inline constexpr uint32_t kNumQHeads           = 24;
inline constexpr uint32_t kNumKVHeads          = 8;
inline constexpr uint32_t kGqaRatio            = 3;
inline constexpr uint32_t kHeadDim             = 128;
inline constexpr uint32_t kQDim                = kNumQHeads * kHeadDim;   // 3072
inline constexpr uint32_t kKVDim               = kNumKVHeads * kHeadDim;  // 1024

inline constexpr uint32_t kDRel                = 16;
inline constexpr uint32_t kRDim                = kNumQHeads * kDRel;      // 384
inline constexpr uint32_t kRelExtent           = 1024;
inline constexpr uint32_t kSlidingWindow       = 1024;
inline constexpr uint32_t kSConvKernel         = 4;
inline constexpr uint32_t kSConvHistory        = kSConvKernel - 1;        // 3
inline constexpr uint32_t kDynTapDim           = kNumKVHeads * kSConvKernel; // 32

// Canonical stacked `in_proj` row counts (vLLM / intarsiaml slice order):
//   Local  [8600] = q(3072) | r(384) | gate(3072) | sink(24) | k(1024) | v(1024)
//   Global [8664] = local + k_taps(32) | v_taps(32)
inline constexpr uint32_t kInProjLocalRows     = 8600;
inline constexpr uint32_t kInProjGlobalRows    = 8664;
inline constexpr uint32_t kInProjMainRows      = 8192; // q(3072) | gate(3072) | k(1024) | v(1024) (Tier 2a/2b split)

inline constexpr uint32_t kGateRank            = 64;
inline constexpr uint32_t kAttnResBlockLayers  = 6;
inline constexpr uint32_t kMaxAttnResSources   = 5;    // up to 4 blocks + running partial

inline constexpr uint32_t kNumExperts          = 128;
inline constexpr uint32_t kTopKExperts         = 8;
inline constexpr uint32_t kIntermediateSize    = 1152;
inline constexpr uint32_t kW13Rows             = 2 * kIntermediateSize;   // 2304 (de-interleaved: gate[0..1152), up[1152..2304))

inline constexpr uint32_t kVocabSizePadded     = 201024;
inline constexpr uint32_t kVocabSizeReal       = 200058;

// Exact numeric constants (MUST NOT be altered for lossless / G2 fidelity)
inline constexpr float    kRmsNormEps          = 1e-6f;
inline constexpr float    kSrcEps              = 1e-6f;  // AttnRes, controller pair-RMS, L2-clip denominator
inline constexpr float    kQkL2Clip            = 22.627416997969522f; // 16 * sqrt(2)
inline constexpr float    kRelL2Clip           = 8.0f;
inline constexpr uint32_t kLogScalingNFloor    = 8192;
inline constexpr float    kLogScalingAlpha     = 0.1f;
inline constexpr float    kMlpGateSoftcap      = 4.0f;
inline constexpr float    kMlpUpSoftcap        = 25.0f;
inline constexpr float    kRouteScale          = 8.0f;
inline constexpr float    kFinalLogitSoftcap   = 30.0f;
inline constexpr float    kNvfp4OuterDenom     = 2688.0f; // 6 * 448

// Bitmasks over 24 physical layers
inline constexpr uint32_t kFullLayerMask       = (1u << 5) | (1u << 11) | (1u << 17) | (1u << 23);
inline constexpr uint32_t kLocalLayerMask      = ((1u << kNumLayers) - 1u) & ~kFullLayerMask;
inline constexpr uint32_t kNvfp4LayerMask      = (1u << 20) - 1u;         // layers 0..19
inline constexpr uint32_t kMxfp8LayerMask      = 0x00F00000u;             // layers 20..23

// ============================================================================
// DSpark MTP7 Drafter Constants
// ============================================================================
inline constexpr uint32_t kDsparkNumLayers     = 3;
inline constexpr uint32_t kDsparkIntermediate  = 9216;
inline constexpr uint32_t kDsparkBlockSize     = 8;    // [anchor, mask_1..mask_7]
inline constexpr uint32_t kDsparkMaxDraft      = 7;
inline constexpr uint32_t kDsparkMarkovRank    = 256;
inline constexpr uint32_t kDsparkMarkovTopK    = 64;   // Top-64 candidate-only Markov fold (-717 MB/round)
inline constexpr float    kDsparkRopeTheta     = 1000000.0f;
inline constexpr uint32_t kDsparkLocalWindow   = 1024; // Layers 0 & 2 see 1024+8; Layer 1 is UNBOUNDED!
inline constexpr uint32_t kDsparkLocalMask     = (1u << 0) | (1u << 2);
inline constexpr uint32_t kDsparkFRnnRingLen   = 64;
inline constexpr std::array<uint32_t, 4> kDsparkTapVisits = {5, 23, 41, 48};

// ============================================================================
// Inkling KV-cache / prefix-resume constants (were in v0.18.0 `include/dynamo/kv_cache.hpp`)
// ============================================================================
inline constexpr uint32_t kMinPrefillPassRows  = 17;   // Bitwise backoff: suffix >= 17 rows uses prefill kernels
inline constexpr uint32_t kMaxResumeBackoff    = 16;   // == kRingMargin: backoff stays inside the ring margin
inline constexpr uint32_t kSinkAnchorTokens    = 4;    // [0..4) kept BF16 when KV quant is enabled
inline constexpr uint32_t kHotTailTokens       = 64;   // Recent 64 tokens kept BF16 before slab flush

// ============================================================================
// Inkling-2-Mini Special Token IDs (0..199997 BPE, 199998..200057 specials)
// ============================================================================
inline constexpr int32_t kTokPad                  = 199999; // <|endoftext|>
inline constexpr int32_t kTokMsgUser              = 200000; // <|message_user|>
inline constexpr int32_t kTokMsgModel             = 200001; // <|message_model|>
inline constexpr int32_t kTokMsgSystem            = 200002; // <|message_system|>
inline constexpr int32_t kTokMsgTool              = 200003; // <|message_tool|>
inline constexpr int32_t kTokContentText          = 200004; // <|content_text|>
inline constexpr int32_t kTokContentImage         = 200005; // <|content_image|>
inline constexpr int32_t kTokEos                  = 200006; // <|content_model_end_sampling|> (ONLY stop token)
inline constexpr int32_t kTokContentThinking      = 200008; // <|content_thinking|>
inline constexpr int32_t kTokEndMessage           = 200010; // <|end_message|> (block delimiter, NOT stop!)
inline constexpr int32_t kTokContentToolError     = 200022; // <|content_tool_error|>
inline constexpr int32_t kTokContentXml           = 200024; // <|content_xml|>
inline constexpr int32_t kTokBeginOfText          = 200028; // <|begin_of_text|> (unused)
inline constexpr int32_t kTokInvokeToolJson       = 200049; // <|content_invoke_tool_json|>
inline constexpr int32_t kTokImagePlaceholder     = 200054; // <|unused_200054|>
inline constexpr int32_t kTokInvokeToolText       = 200057; // <|content_invoke_tool_text|>

// ============================================================================
// Family-scoped bundle enums (DynamoHeader::weight_tier / draft_tier / flags; BundleInfo carries raw values)
// ============================================================================
enum class WeightTier : uint8_t {
    Native  = 0,  // Official verbatim NVFP4 L0-19 + MXFP8 L20-23 + BF16 dense/unembed
    P12     = 1,  // Default lossless turbo: P12 (12.016 bpw) on in_proj/wo/unembed/ctrl + FP8 HeadScreen
    FP8Attn = 2,  // Tier 2a: Per-row FP8 on main attn/unembed, P12 ctrl, BF16/P12 sensitive (wr/sink/router)
    Turbo   = 3,  // Tier 2b: AWQ+GPTQ NVFP4 main attn (+ opt NVFP4 L20-23) + Per-row FP8 sensitive/head/ctrl
    EXL3    = 4,  // EXL3 2.5 bpw mcg trellis MoE experts + Per-row FP8 dense/unembed
};

enum class DraftWeightTier : uint8_t {
    BF16          = 0,  // Lossless BF16 DSpark body (532.8 MB) + shared target lm_head
    FP8           = 1,  // FP8 DSpark body (271.7 MB) + FP8 lm_head
    NVFP4_Sidecar = 2,  // Sub-1ms Q4/NVFP4 DSpark body (154.5 MB) + NVFP4 draft lm_head (259.4 MB)
};

// Feature flags in DynamoHeader::flags (Inkling2 bundles)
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

// ============================================================================
// Visit Schedule Helpers (48 Visits = 6 prelude + 12x3 core + 6 coda)
// ============================================================================
constexpr uint32_t visit_layer(uint32_t v) noexcept {
    if (v < 6) return v;
    if (v < 42) return 6u + ((v - 6u) % 12u);
    return 18u + (v - 42u);
}

constexpr uint32_t visit_pass(uint32_t v) noexcept {
    if (v < 6 || v >= 42) return 0u;
    return (v - 6u) / 12u;
}

constexpr bool is_full_layer(uint32_t layer) noexcept {
    return (layer < kNumLayers) && (((kFullLayerMask >> layer) & 1u) != 0u);
}

constexpr bool is_full_visit(uint32_t v) noexcept {
    return is_full_layer(visit_layer(v));
}

constexpr bool is_core_layer(uint32_t layer) noexcept {
    return layer >= kCoreStart && layer < kCoreEnd;
}

constexpr bool is_looped_visit(uint32_t v) noexcept {
    return v >= 18u && v < 42u; // passes 1 and 2 of layers 6..17
}

// Returns 0..7 for full visits {5, 11, 17, 23, 29, 35, 41, 47}, or UINT32_MAX if SWA.
constexpr uint32_t full_visit_index(uint32_t v) noexcept {
    if (!is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (is_full_visit(i)) ++idx;
    }
    return idx;
}

// Returns 0..39 for SWA visits, or UINT32_MAX if full.
constexpr uint32_t local_visit_index(uint32_t v) noexcept {
    if (is_full_visit(v)) return UINT32_MAX;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < v; ++i) {
        if (!is_full_visit(i)) ++idx;
    }
    return idx;
}

// Compile-time proofs of the visit schedule (v0.18.0 invariants).
static_assert(full_visit_index(47) == kNumFullVisits - 1u, "8 full visits {5,...,47}");
static_assert(local_visit_index(46) == kNumLocalVisits - 1u, "40 SWA visits");
static_assert(kDsparkMaxDraft + 1u == 8u, "DSpark verify rows == generic kMaxTokensPerStep (8)");

} // namespace dynamo::inkling2

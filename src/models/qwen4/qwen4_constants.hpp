#pragma once

// src/models/qwen4/qwen4_constants.hpp — Qwen4 family constants (namespace dynamo::qwen4).
//
// FAMILY ISOLATION (AGENTS.md §2.3): every Qwen4-specific number lives here (or in the kernel header for the
// kernel-geometry constants). Shared code never sees them. The 35B values are the contract §1.1 numbers and are
// asserted against the bundle JSON metadata at load; every other (e.g. tiny test) geometry is config-driven.

#include "dynamo/kv_cache.hpp"

#include <cstdint>

namespace dynamo::qwen4 {

// ---------------------------------------------------------------------------------------------------------
// Bundle / codec identity
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kFamilyConfigVersion   = 1;   // JSON "family_config_version"
inline constexpr uint16_t kCodecLayoutVersion    = 1;   // RecurrentStateCodec::layout_version (bump on any change)
inline constexpr uint16_t kCodecLayoutVersionMtp = 2;   // with_mtp slots: + MTP paged layer, QSAT/PKVS +1 layer, MTPX
inline constexpr uint32_t kResumeGranularity     = 64;  // absolute GDN chunk grid (contract §4.5, roadmap §6.6)
inline constexpr uint32_t kBuildFingerprintVersion = 1; // salts the BLAKE3 build fingerprint

// Snapshot section tags (RecurrentStateSnapshot / `.idt` v2 payload). Offsets are 16 KiB aligned.
inline constexpr uint32_t kTagGdnState  = snapshot_tag('G', 'D', 'N', 'S'); // F32 [L_gdn, Hv, 128, 128]
inline constexpr uint32_t kTagGdnConv   = snapshot_tag('G', 'D', 'N', 'C'); // BF16 [L_gdn, 3, C_gdn]
inline constexpr uint32_t kTagQsaTail   = snapshot_tag('Q', 'S', 'A', 'T'); // BF16 [L_full, 4, 128]
inline constexpr uint32_t kTagPleConv   = snapshot_tag('P', 'L', 'E', 'C'); // BF16 [9, hc*D] ++ I32 ple_ngram_ctx[2]
inline constexpr uint32_t kTagPartialKv = snapshot_tag('P', 'K', 'V', 'S'); // per full layer: K rows, V rows, QSA keys
inline constexpr uint32_t kTagMtpX      = snapshot_tag('M', 'T', 'P', 'X'); // BF16 mtp_last_x [hc*D] ++ U32 [4] flags

// ---------------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B-FP8 contract §1.1 dimensions (asserted when the bundle claims the 35B geometry)
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t k35bHidden          = 2048;
inline constexpr uint32_t k35bVocab           = 248320;
inline constexpr uint32_t k35bLayers          = 40;
inline constexpr uint32_t k35bFullLayers      = 10;
inline constexpr uint32_t k35bHeads           = 16;
inline constexpr uint32_t k35bKvHeads         = 2;
inline constexpr uint32_t k35bHeadDim         = 256;
inline constexpr uint32_t k35bLinKHeads       = 16;
inline constexpr uint32_t k35bLinVHeads       = 32;
inline constexpr uint32_t k35bExperts         = 256;
inline constexpr uint32_t k35bTopK            = 8;
inline constexpr uint32_t k35bMoeInter        = 512;
inline constexpr uint32_t k35bSharedInter     = 512;
inline constexpr uint32_t k35bHcCount         = 4;
inline constexpr uint32_t k35bHcLowrank       = 256;
inline constexpr uint32_t k35bIndexerHeads    = 4;
inline constexpr uint32_t k35bIndexerBudget   = 2048;
inline constexpr int32_t  k35bEosId           = 248044;  // <|endoftext|>
inline constexpr int32_t  k35bImEndId         = 248046;  // <|im_end|>
inline constexpr uint64_t k35bPlePaddedRows   = 160003584ULL;

// PLE hashing constants (contract §5.1)
inline constexpr uint64_t kSplitmixGamma = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kSplitmixM1    = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kSplitmixM2    = 0x94D049BB133111EBULL;
inline constexpr uint64_t kPlePrime1     = 10007ULL;
inline constexpr uint64_t kDefaultPleSeed = 1234ULL;

// ---------------------------------------------------------------------------------------------------------
// Engine limits
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxDecodeBatch       = 16;   // B <= 16 concurrent decode slots (one batched frame, M3)
inline constexpr uint32_t kMaxSpecK             = 7;    // MTP draft chain length k in 1..7 (verify rows R = k + 1 <= 8)
                                                        // (strict / legacy bound; P6R linear: kMaxSpecKLinearR16)
inline constexpr uint32_t kNaxMinRows           = 16;   // prompt passes with >= 16 rows use the NAX prefill kernels
inline constexpr uint32_t kMaxPassRows          = 2048; // activation scratch rows per prefill pass (multiple of 64, M5)
inline constexpr uint32_t kMaxPassRowsW10       = 4096; // opt-in DYNAMO_QW4_W10_PASS4K=1
inline constexpr uint32_t kMaxPassRowsM4        = 1024; // DYNAMO_NO_M5_PASS2048=1 rollback cap (M4 pass rows)
inline constexpr uint32_t kPleWorkerThreads     = 8;    // M5 persistent PLE gather pool (prompt passes >= 64 rows)
inline constexpr uint32_t kPleParallelMinRows   = 64;   // PLE gathers below this stay on the calling thread
inline constexpr uint32_t kGdnChunkCallTokens   = 512;  // gdn_chunk tokens per dispatch (bounds the work scratch)
inline constexpr uint32_t kQsaRowBlock          = 64;   // QSA score/topk/sparse-attention query rows per block
inline constexpr uint32_t kLogitRowBlock        = 64;   // lm_head rows per frame for prompt_logprobs
inline constexpr uint32_t kMoeRowBlock          = 8;    // moe_layer composite row cap (QW4_MAX_ROWS)
inline constexpr uint32_t kWeightShardCount     = 20;   // residency shards 0..19 hold weights
inline constexpr uint32_t kRuntimeShardFirst    = 20;   // shards 20..23 hold scratch / slot state / PLE staging
inline constexpr uint32_t kRuntimeShardCount    = 4;
inline constexpr uint32_t kPleStagingBuffers    = 2;    // double-buffered wired PLE staging ring
inline constexpr uint32_t kGdnTapeRows          = 7;    // replay tape rows (R <= 8 verify: rows - 1 tape rows)

// ---------------------------------------------------------------------------------------------------------
// P6 Phase B (spec docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §2.2-§2.6)
// ---------------------------------------------------------------------------------------------------------
// Family-scoped weight tier (BundleInfo::weight_tier). FP8 `.dynamo` v2 bundles keep 0; FITQ containers are 1.
enum class WeightTier : uint8_t {
    Fp8Block128 = 0,
    Fitq        = 1,
    DynamoQ     = 2,
};

// build_fp salts (§2.6, §3.5). Each is hashed ONLY when its feature is active, so the M5 FP8 fingerprint is unchanged.
inline constexpr uint32_t kSaltP6FitqContainer = 0x50364643u; // "P6FC": BundleContainer::Fitq
inline constexpr uint32_t kSaltP6FitqNax       = 0x5036464Eu; // "P6FN": FITQ NAX prefill (absent: DYNAMO_NO_P6B_FITQ_NAX)
inline constexpr uint32_t kSaltP6FitqU8Direct  = 0x50364655u; // "P6FU": plain8 u8-direct NAX variant
inline constexpr uint32_t kSaltP6A8            = 0x50364138u; // "P6A8": DYNAMO_P6_A8_PREFILL opt-in
inline constexpr uint32_t kSaltP6Spec          = 0x50365350u; // "P6SP": a P6 spec mode (DFlash2 / cascade) is active
inline constexpr uint32_t kSaltP6DfNoWarm      = 0x5036444Eu; // "P6DN": DYNAMO_NO_P6B_DF_WARM (drafter rings cold)
inline constexpr uint32_t kSaltP6TapUnfused    = 0x50365455u; // "P6TU": DYNAMO_NO_P6B_TAP_FUSE (unfused tap copy)
inline constexpr uint32_t kSaltP6DrafterId     = 0x5036444Bu; // "P6DK": drafter identity (model_fp + taps + mode)
inline constexpr uint32_t kSaltP6MtpSidecar    = 0x5036534Du; // "P6SM": MTP module loaded from an FP8 sidecar

// Rollback / opt-in flags owned by this lane (AGENTS.md §7). Stage-1 FITQ flags are parsed by FitqKernels.
inline constexpr const char* kEnvNoSuffix   = "DYNAMO_NO_P6B_SUFFIX";
inline constexpr const char* kEnvNoDFlash2  = "DYNAMO_NO_P6B_DFLASH2";
inline constexpr const char* kEnvNoDfWarm   = "DYNAMO_NO_P6B_DF_WARM";
inline constexpr const char* kEnvNoTapFuse  = "DYNAMO_NO_P6B_TAP_FUSE";

// Tier-0 SuffixAutomaton cascade defaults (§2.5).
inline constexpr uint32_t kSuffixMinNgram       = 6;
inline constexpr uint32_t kSuffixConfidentMatch = 24;
inline constexpr uint32_t kSuffixMaxCopyK       = 7;    // min(16, kMaxTokensPerStep - 1)
inline constexpr uint32_t kSuffixCooldownSteps  = 16;
inline constexpr uint32_t kSuffixTakeMin        = 2;    // n_s >= 2 (or last_match_len >= 24) => suffix tier

// Standalone Qwen4 DFlash2 drafter (§2.4).
inline constexpr uint32_t kDfMaxTaps       = 8;
inline constexpr uint32_t kDfNumTaps       = 5;      // target_layer_ids = {19, 23, 27, 31, 35}
inline constexpr uint32_t kDfSlidingWindow = 2048;
inline constexpr uint32_t kDfKvRingCap     = 2112;   // 2048 + 64 rows per (slot, layer, K|V)
inline constexpr uint32_t kDfMaxBlock      = 8;      // block_size (1 anchor + 7 masks)
inline constexpr uint32_t kDfTopK          = 16;     // candidate_selector top_k (K_sel)
inline constexpr uint32_t kDfHeadDim       = 128;
inline constexpr uint32_t kDfConvGroup     = 16;
inline constexpr uint32_t kDfMaxIngestRows = 64;     // drafter ingest chunk rows (taps captured per pass)
inline constexpr uint32_t k35bTapLayers[kDfNumTaps] = {19, 23, 27, 31, 35};

// FITQ PLE int8row table (§2.2.3 item 4): 128 shards of 1,250,028 rows each on the 35B asset.
inline constexpr uint32_t kFitqPleMaxShards = 128;

// ---------------------------------------------------------------------------------------------------------
// P6 Phase C: DynamoQ (spec §3.1-§3.5)
// ---------------------------------------------------------------------------------------------------------
// Family-scoped bundle flag (DynamoHeader::flags) written by tools/packers/qwen4/dynamoq/pack_dynamoq.py.
inline constexpr uint32_t kQw4FlagDynamoQ = 1u << 4;
// build_fp salts (hashed ONLY when the bundle is DynamoQ: FP8 / FITQ fingerprints are byte-identical to before).
inline constexpr uint32_t kSaltP6DynamoQ      = 0x50364451u; // "P6DQ": weight_tier == DynamoQ
inline constexpr uint32_t kSaltP6DqNoNax      = 0x5036514Eu; // "P6QN": DYNAMO_NO_P6C_DQ_NAX / _I2_NAX (STRICT prefill)
inline constexpr uint32_t kSaltP6DqNoFusedWht = 0x50365157u; // "P6QW": DYNAMO_NO_P6C_DQ_FUSED_WHT (prerot A operand)
inline constexpr uint32_t kSaltP6DqNoSharedRot = 0x50365152u; // "P6QR": DYNAMO_NO_P6C_DQ_SHARED_ROT (per-call routing)
// Rollback flag owned by this lane (the other DYNAMO_NO_P6C_DQ_* flags are parsed by DqKernels::init).
inline constexpr const char* kEnvNoDqSharedRot = "DYNAMO_NO_P6C_DQ_SHARED_ROT";
// DynamoQ routed-MoE decode plan bound: P = R * top_k (row, slot) pairs per qw4_dq_moe call (16 rows x top-8).
inline constexpr uint32_t kDqMoeMaxPairs = 128;

// ---------------------------------------------------------------------------------------------------------
// P6 Phase D: NAX-Draft-16 hardware-aligned BM=16 dense drafter + R <= 16 tree verify (spec §4.1-§4.6)
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxTreeRows          = 16;   // R <= 16 tree verify exception (AGENTS.md §4)
inline constexpr uint32_t kGdnTreeTapeRows      = 16;   // 16 rows in tree verify GDN tape buffer
// P6T LiteTree: <= 7 branch points, depth <= 15. A tree with b branch points has >= 2b + 1 nodes, so 7 is the
// structural maximum at R <= 16 (the cap no longer rejects any well-formed R <= 16 tree). The pre-P6T bound is kept as
// kMaxTreeBranchPointsLegacy for planners that must reproduce pre-P6T trees bit-for-bit (DYNAMO_NO_P6T_LITETREE=1).
inline constexpr uint32_t kMaxTreeBranchPoints       = 7;
inline constexpr uint32_t kMaxTreeBranchPointsLegacy = 3;
static_assert(2u * kMaxTreeBranchPoints + 1u <= kMaxTreeRows, "kMaxTreeBranchPoints must be reachable at R <= 16");
static_assert(kMaxTreeBranchPointsLegacy <= kMaxTreeBranchPoints, "legacy branch cap must stay inside the P6T cap");
inline constexpr const char* kEnvNoP6tLiteTree    = "DYNAMO_NO_P6T_LITETREE";     // planners: legacy 3-branch cap
inline constexpr const char* kEnvNoP6tGdnTreeFuse = "DYNAMO_NO_P6T_GDN_TREE_FUSE"; // 4-dispatch GDN tree verify
inline constexpr const char* kEnvNoP6tVerifyR16   = "DYNAMO_NO_P6T_VERIFY_R16";    // dc_p6p capped at R <= 8
inline constexpr uint32_t kNd16BlockSize        = 16;   // 1 anchor + 15 mask/tree nodes = 1 NAX BM=16 tile wave
inline constexpr uint32_t kNd16NumLayers        = 4;
inline constexpr uint32_t kNd16Hidden           = 2048;
inline constexpr uint32_t kNd16NumQHeads        = 16;
inline constexpr uint32_t kNd16NumKVHeads       = 2;
inline constexpr uint32_t kNd16HeadDim          = 128;
inline constexpr uint32_t kNd16Intermediate     = 5632;
inline constexpr uint32_t kNd16TapCount         = 5;    // AttnNext_{19,23,27,31,35}
inline constexpr uint32_t kNd16PreMixerStreams  = 4;    // X_39[s=0..3]
inline constexpr uint32_t kNd16FusionChunks     = kNd16TapCount + kNd16PreMixerStreams; // 9 chunks of 2048
inline constexpr uint32_t kNd16FusionIn         = kNd16FusionChunks * kNd16Hidden;       // 18432
inline constexpr uint32_t kNd16GroupSize        = 128;
inline constexpr uint32_t kNd16SlidingWindow    = 2048;
inline constexpr uint32_t kNd16KvRingCap        = 2112; // 2048 + 64
inline constexpr uint32_t kNd16MaxIngestRows    = 256;
inline constexpr uint32_t kNd16DefaultShortlist = 65536;
inline constexpr uint32_t kNd16CompactShortlist = 32768;
inline constexpr uint32_t kNd16NumSpecials      = 33;   // Chat specials 248044..248076 always included
inline constexpr float    kNd16RopeTheta        = 1.0e7f;
inline constexpr float    kNd16RmsEps           = 1.0e-6f;

// Family-scoped drafter bundle flag (DynamoHeader::flags) written by tools/train/nax_draft16/pack_nd16.py.
inline constexpr uint32_t kQw4FlagDrafterBundle = 1u << 5;

// build_fp salts for Phase D (hashed ONLY when NAX-Draft-16 is active).
inline constexpr uint32_t kSaltP6dNaxDraft16    = 0x50364E36u; // "P6N6": SpecMode::NaxDraft16 active
inline constexpr uint32_t kSaltP6dNoTree16      = 0x50364E54u; // "P6NT": DYNAMO_NO_P6D_TREE16=1 linear trunk fallback
inline constexpr uint32_t kSaltP6dNoTreeBranch  = 0x50364E42u; // "P6NB": DYNAMO_NO_P6D_TREE_BRANCH=1 linear R=16
inline constexpr const char* kEnvNoTree16       = "DYNAMO_NO_P6D_TREE16";
inline constexpr const char* kEnvNoTreeBranch   = "DYNAMO_NO_P6D_TREE_BRANCH";

// ---------------------------------------------------------------------------------------------------------
// P6 Phase R Wave 1 Lane 1: adaptive linear MTP up to K <= 15 (R <= 16), Fast-Verify threshold, T > 0 fusion
// ---------------------------------------------------------------------------------------------------------
// Linear MTP chain (`--spec mtp` / the MTP tier of `suffix+mtp`) draft length bound when !strict_rows_exact and not
// rolled back: R = k + 1 <= 16 verify rows. R = 9..16 verify through the Phase D linear tree16 route (TreePlan with
// parent[i] = i - 1, is_tree = 0: the ancestor mask == causal), so it needs the 16-row tree infra (GDN tape / kept
// indexer keys / KV stash). kMaxSpecK (7) stays the strict / legacy bound (rows-exact R <= 8 contract, codecs and
// every R <= 8 kernel / DraftQ array); the suffix tier itself stays <= kSuffixMaxCopyK (SuffixCascade clamps to 7).
inline constexpr uint32_t kMaxSpecKLinearR16 = 15;
inline constexpr uint32_t kMaxSpecRowsLinearR16 = kMaxSpecKLinearR16 + 1u;
static_assert(kMaxSpecKLinearR16 >= kMaxSpecK, "P6R linear bound must contain the legacy bound");
static_assert(kMaxSpecRowsLinearR16 <= kMaxTreeRows, "P6R linear R <= 16 verify rides the tree16 infra");
static_assert(kMaxSpecRowsLinearR16 <= kGdnTreeTapeRows, "P6R R <= 16 verify needs a 16-row GDN replay tape");
static_assert(kMaxSpecRowsLinearR16 <= kMaxDecodeBatch, "P6R Fast-Verify BM=16 tile serves R <= 16 rows");
// T > 0 (exact Mode B) MTP draft bound: the GPU Mode B verify (Qwen4Kernels::spec_verify_mode_b) serves R <= 8 rows,
// so sampled speculation keeps k <= 7 (sc.qprobs is sized for exactly this many draft rows). Stage 2 hook: raise to
// kMaxSpecKLinearR16 once the Mode B verify / Lane 2 sample_and_probs serve R <= 16.
inline constexpr uint32_t kMaxSpecKSampled = kMaxSpecK;
static_assert(kMaxSpecKSampled <= kMaxSpecKLinearR16, "sampled bound must stay inside the linear bound");
// Fast-Verify default frame gate (verify rows R >= this; each route keeps its own crossover). P6Q shipped 6;
// 4 regressed live 35B Rust decode (-12.6% in Stage 2 ablation #19210), so keep default 6 (DYNAMO_P6R_FV_MIN_ROWS=4 opt-in).
inline constexpr uint32_t kP6rFastVerifyMinRows = 6;
// T16x64 NAX HcRead crossover inside R = 9..16 linear verify frames (Phase Q: SP=2 small-pass up-mix 1.873x at M = 9).
inline constexpr uint32_t kP6rR16HcBatchMin = 9;
// Adaptive-k ramp step on a fully accepted step (linear R16 rule; DYNAMO_P6R_K_STEP_UP, clamped 1..4).
inline constexpr uint32_t kP6rKStepUp = 2;

// Rollback / opt-in / tuning flags owned by this lane (AGENTS.md §7).
inline constexpr const char* kEnvP6rSpecR16       = "DYNAMO_P6R_SPEC_R16";         // opt-in linear k <= 15 (R <= 16), fast ramp
inline constexpr const char* kEnvNoP6rSpecR16     = "DYNAMO_NO_P6R_SPEC_R16";      // linear k <= 7 (R <= 8), legacy ramp
inline constexpr const char* kEnvP6rMaxK          = "DYNAMO_P6R_MAX_K";            // 1..15 (default 15)
inline constexpr const char* kEnvP6rKStepUp       = "DYNAMO_P6R_K_STEP_UP";        // 1..4 (default 2)
inline constexpr const char* kEnvP6rFvMinRows     = "DYNAMO_P6R_FV_MIN_ROWS";      // 2..16 (default 6)
inline constexpr const char* kEnvNoP6rFvA8        = "DYNAMO_NO_P6R_FV_A8";         // Fast-Verify A8 BM=16 hook off
inline constexpr const char* kEnvNoP6rSampledFuse = "DYNAMO_NO_P6R_SAMPLED_FUSE";  // T > 0 Commit + Next-Draft off
inline constexpr const char* kEnvNoP6rSampledQ4Draft = "DYNAMO_NO_P6R_SAMPLED_Q4_DRAFT"; // T > 0 MTP Q4-g64 draft logits off

// C2R2 4K straggler fix (DYNAMO_NO_Q4_C2R2_BUSY2K=1 rolls back; only the exact value "1").
inline constexpr const char* kEnvNoQ4C2r2Busy2k = "DYNAMO_NO_Q4_C2R2_BUSY2K";
inline constexpr uint32_t    kQ4BusyChunkRows   = 2048; // busy pass cap (never the 4096-row idle prefill chunk)

// Prompt rows between decode steps: 2048 while >= 2 requests are prefilling, or (busy2k) while the last one still has
// >= 2048 rows left; else 1024. Never above the configured busy_chunk.
constexpr uint32_t q4_busy_chunk_cap(uint32_t busy_chunk, uint32_t live_pre_count, uint32_t remaining_rows,
                                     bool busy2k) noexcept {
    const bool wide = live_pre_count >= 2u || (busy2k && live_pre_count == 1u && remaining_rows >= kQ4BusyChunkRows);
    const uint32_t cap = wide ? kQ4BusyChunkRows : kQ4BusyChunkRows / 2u;
    return busy_chunk < cap ? busy_chunk : cap;
}

} // namespace dynamo::qwen4

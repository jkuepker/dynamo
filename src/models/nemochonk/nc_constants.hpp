#pragma once

// src/models/nemochonk/nc_constants.hpp — NemoChonk-Nano-95B-A7B-Preview constants, bundle wire flags,
// and rollback env helpers (namespace dynamo::nemochonk). Pure C++20.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace dynamo::nemochonk {

// ---- metallib & bundle wire conventions -------------------------------------------------------------------
inline constexpr const char* kNcMetallibName = "nemochonk.metallib";

// Weight tiers in DynamoHeader::weight_tier (family-scoped).
inline constexpr uint8_t kNcWeightTierBf16Mxfp4 = 0;  // native BF16 trunk + OCP MXFP4 routed experts
inline constexpr uint8_t kNcWeightTierFp8Mxfp4  = 1;  // reserved (future FP8 trunk + MXFP4 experts)

// Bundle flags in DynamoHeader::flags (family-scoped).
inline constexpr uint32_t kNcFlagHasMtp = 1u << 0;  // bundle includes mtp_norm_* / mtp_linear / mtp_layers.0.*

// Family-local QuantKind wire id for OCP MXFP4 (E2M1 nibbles + UE8M0 block-32 scales in aux).
// Matches QuantKind.MXFP4_G32 = 20 in tools/common/dynamo_format.py.
inline constexpr uint16_t kQuantMxfp4G32 = 20u;
inline constexpr uint32_t kMxfp4Block    = 32u;

// ---- canonical NemoChonk-Nano-95B-A7B-Preview geometry (reference values; runtime reads NcConfig) ----------
inline constexpr std::string_view kCanonHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr uint32_t kCanonSublayers      = 72;
inline constexpr uint32_t kCanonBlocks         = 40;
inline constexpr uint32_t kCanonGdpBlocks      = 32;
inline constexpr uint32_t kCanonDsaBlocks      = 8;
inline constexpr uint32_t kCanonMoeBlocks      = 28;
inline constexpr uint32_t kCanonDenseFfn       = 4;

inline constexpr uint32_t kCanonDim            = 3072;
inline constexpr uint32_t kCanonVocab          = 262144;
inline constexpr uint32_t kCanonHiddenDim      = 12288;
inline constexpr uint32_t kCanonNumResiduals   = 3;
inline constexpr float    kCanonMaxForget      = 0.1f;
inline constexpr float    kCanonRmsEps         = 1e-5f;
inline constexpr float    kCanonL2Eps          = 1e-6f;
inline constexpr float    kCanonIndexerLnEps   = 1e-6f;
inline constexpr float    kCanonTanhClamp      = 16.0f;

// GDP (Gated DeltaProduct, rank-3 Householder)
inline constexpr uint32_t kCanonGdpHeads       = 24;
inline constexpr uint32_t kGdpDk               = 128;
inline constexpr uint32_t kGdpDv               = 64;
inline constexpr uint32_t kGdpConvKernel       = 4;
inline constexpr uint32_t kGdpMaxHouseholder   = 3;

// DSA (sparse MQA, NoPE) + Lightning Indexer
inline constexpr uint32_t kCanonDsaHeads       = 16;
inline constexpr uint32_t kCanonDsaKvHeads     = 1;
inline constexpr uint32_t kCanonDsaHeadDim     = 256;
inline constexpr uint32_t kCanonIndexHeads     = 4;
inline constexpr uint32_t kCanonIndexHeadDim   = 128;
inline constexpr uint32_t kCanonIndexTopk      = 2048;
inline constexpr uint32_t kIdxMaxHeads         = 8;
inline constexpr uint32_t kIdxMaxHeadDim       = 256;

// Shortcut Latent MoE
inline constexpr uint32_t kCanonNumExperts     = 512;
inline constexpr uint32_t kCanonMoeTopk        = 10;
inline constexpr float    kCanonRoutedScale    = 3.16f;
inline constexpr uint32_t kCanonExpertHidden   = 4096;
inline constexpr uint32_t kCanonExpertLatent   = 768;
inline constexpr uint32_t kCanonSharedHidden   = 4096;
inline constexpr uint32_t kRouterMaxExperts    = 512;
inline constexpr uint32_t kRouterMaxTopk       = 32;
inline constexpr uint32_t kMoeMaxDim           = 4096;

// Built-in MTP & decode / verify invariants
inline constexpr uint32_t kCanonMtpDepth           = 3;
inline constexpr uint32_t kMaxMtpDepth             = 3;
inline constexpr uint32_t kExactMaxRows            = 4;   // 1 anchor + <= 3 MTP drafts (rows-exact)
inline constexpr uint32_t kMaxBatchSeqs            = 16;
inline constexpr uint32_t kMaxResiduals            = 8;
inline constexpr uint32_t kMaxBlocks               = 64;
inline constexpr uint32_t kMaxLmEarlyRejectSeeds   = 64;
inline constexpr uint32_t kMaxMtpCatchupRows       = 32;

// Tekken v15 fixed EOS fallback & prefix-cache pinning floor
inline constexpr int32_t  kTokEos                = 2;
inline constexpr uint32_t kMinPinnedSystemTokens = 1024u;

// Tekken v15 reasoning markers
inline constexpr int32_t  kTokThink              = 14;   // [THINK]
inline constexpr int32_t  kTokThinkEnd           = 15;   // [/THINK]

// Unpinned prompt prefixes shorter than this are not snapshotted (`DYNAMO_NC_MIN_CACHE_TOKENS`, 0 disables).
inline constexpr uint32_t kNcDefaultMinCacheTokens = 512u;

// Opt-in online token-recycling drafter (`DYNAMO_NC_TOKEN_RECYCLER=1`).
inline constexpr uint32_t kNcRecyclerFanout        = 4;
inline constexpr uint32_t kNcRecyclerMinWeight     = 8;   // ~two verified observations of a transition
inline constexpr uint32_t kNcRecyclerMinDraft      = 2;   // shorter proposals stay with neural MTP
inline constexpr uint32_t kNcRecyclerCooldown      = 16;  // draft rounds skipped after a fully rejected proposal

// Rollback & diagnostic env helpers
inline bool nc_env_flag_disabled(const char* name) noexcept {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

inline bool nc_profile_enabled() noexcept {
    return nc_env_flag_disabled("DYNAMO_NC_PROFILE");
}

inline bool nc_prefill_nax_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_PREFILL_NAX");
}

inline bool nc_moe_nax_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_MOE_NAX");
}

inline bool nc_prefix_cache_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_PREFIX_CACHE");
}

inline bool nc_batch_mtp_guard_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_BATCH_MTP_GUARD");
}

inline bool nc_sampled_mtp_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_SAMPLED_MTP");
}

inline bool nc_sparse_w2_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_SPARSE_W2");
}

inline bool nc_early_reject_lm_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_EARLY_REJECT_LM");
}

inline bool nc_context_copy_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_CONTEXT_COPY");
}

inline bool nc_dsa_dense2k_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_DSA_DENSE2K");
}

inline bool nc_token_recycler_enabled() noexcept {
    return nc_env_flag_disabled("DYNAMO_NC_TOKEN_RECYCLER");  // set and not "0"
}

inline bool nc_think_guard_enabled() noexcept {
    return !nc_env_flag_disabled("DYNAMO_NO_NC_THINK_GUARD");
}

// Unset, empty or non-numeric values keep the default.
inline uint32_t nc_min_cache_tokens() noexcept {
    const char* e = std::getenv("DYNAMO_NC_MIN_CACHE_TOKENS");
    if (e == nullptr || *e < '0' || *e > '9') return kNcDefaultMinCacheTokens;
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    if (*end != '\0') return kNcDefaultMinCacheTokens;
    return v > 0xFFFFFFFFul ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
}

// Batched MTP policy: on Apple M5 Max (`nc95b-v1.0.0`), c=4 MTP is 29.7 tok/s vs 32.8 tok/s spec-off
// (and 43.8 tok/s c=1 MTP). Bypass MTP drafting & verification whenever active_decode_seqs > 1
// (unless DYNAMO_NO_NC_BATCH_MTP_GUARD=1), automatically resuming when concurrency returns to 1.
constexpr bool nc_batch_allows_mtp(bool runtime_spec_enabled,
                                   uint32_t spec_k,
                                   uint32_t active_decode_seqs,
                                   bool guard_enabled = true) noexcept {
    if (!runtime_spec_enabled || spec_k == 0u || active_decode_seqs == 0u) return false;
    return !guard_enabled || (active_decode_seqs == 1u);
}

} // namespace dynamo::nemochonk

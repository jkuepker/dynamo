#pragma once

// src/models/nemochonk/nc_constants.hpp — NemoChonk-Nano-95B-A7B-Preview constants, bundle wire flags,
// and rollback env helpers (namespace dynamo::nemochonk). Pure C++20.

#include <cstdint>
#include <span>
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
inline constexpr uint32_t kMaxTrainFreeDepth       = 7;   // single-seq train-free drafts (1 anchor + 7 = 8 rows)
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

// Wave 7 rollback flags, read once when the graph is created (not per step).
struct NcW7Flags {
    bool moe_chunk    = true;  // 1024-row MoE bucketing with a bounded `inter` window
    bool indirect_moe = true;  // stage-1 / stage-2 launches sized by the bucket kernel
    bool dsa_nax      = true;  // NAX indexer scores + attention for prefill rows
    bool gdp_fuse     = true;  // one dispatch for the six GDP input projections (prefill)
    bool cow_snap     = true;  // L1 prefix snapshots share refcounted DSA pages
    bool factor_tape  = true;  // verify rows log Householder factors instead of cloning GDP state
    bool batch_nax    = true;  // NAX decode at >= kNcBatchNaxMinSeqs sequences
    bool batch_cc     = true;  // context-copy speculation with 2 .. kNcBatchNaxMinSeqs - 1 sequences
    bool mtp_chain    = true;  // greedy MTP depths in one command buffer
    bool mtp_int4     = false; // INT4 lm_head copy for drafting (opt-in on BF16 trunk)
    bool moe_s2_1pass = false; // stage 2 without the low BF16 half of `inter` (opt-in: changes prefill bits)
    bool trunk_fp8    = false; // Wave 8: load-time per-row FP8 E4M3 trunk + lm_head (opt-in, default OFF)

    // Wave 9 rollback flags (all default ON; disabled via DYNAMO_NO_NC_W9_*=1).
    bool w9_fp8_r4         = true; // 16 KiB tg_x + NR=4 + LUT-free bit-manip FP8 GEMV r4
    bool w9_fp8_draft_head = true; // INT4-g32 draft head built from FP8 `output` when `trunk_fp8` is ON
    bool w9_no_sync_reject = true; // device-side `d_active_rows` early-reject (no mid-verify CPU sync)
    bool w9_gdp_nax_reuse  = true; // 128x64 double-buffered reuse + SWAR decode for fused FP8 GDP NAX
    bool w9_moe_chunk4k    = true; // 4096-row MoE NAX bucketing (falls back to 1024 when disabled)
    bool w9_moe_nax64      = true; // double-buffered BM=64, BN=64, BK=64 MoE NAX (falls back to W7 BM=32)
    bool w9_morph_spec     = true;  // MorphSpecDrafter + L2 MorphSessionCorpus, greedy requests only

    // Wave 10 prefill levers: CHUNK4K & GDP_WY default ON (disabled via DYNAMO_NO_NC_W10_*=1);
    // MOE_S2_BN128, MOE_S1_BN128, and BF16_REUSE pruned to opt-in default OFF after M5 Max A/B.
    bool w10_chunk4k      = true;  // 4096-token prefill chunk by default (an explicit --prefill-chunk still wins)
    bool w10_moe_s2_bn128 = false; // opt-in DYNAMO_NC_W10_MOE_S2_BN128=1: split hi/lo BF16 inter + 128-wide S2
    bool w10_moe_s1_bn128 = false; // opt-in DYNAMO_NC_W10_MOE_S1_BN128=1: 128-wide S1 (with split-plane path)
    bool w10_bf16_reuse   = false; // opt-in DYNAMO_NC_W10_BF16_REUSE=1: 128x64 weight-tile reuse for BF16 NAX
    bool w10_gdp_wy       = true;  // chunk-parallel Compact-WY GDP prefill (never with strict rows-exact)

    // Round 1 levers (all default ON, latched once at init; rollback via DYNAMO_NO_NC_R1_*=1).
    bool r1_kv_only_mtp_pf = true; // KV-only MTP prefill on non-drafting rows (0-bit MTP KV)
    bool r1_single_pass4k  = true; // mid-pass GDP checkpoint at snap target + deferred post-token-1 export
    bool r1_moe_wreuse     = true; // BM=128 (2x64) MXFP4 MoE W-tile decode-once + packed windows (0-bit == NAX64)
    bool r1_bf16_nosync_er = true; // zero-sync device-side `ws_active_rows_` early-reject on BF16 lm_head

    // Round 2 levers (default ON, latched once at init; rollback via DYNAMO_NO_NC_R2_*=1).
    bool r2_deep_morph = true;  // single-seq train-free chains up to kMaxTrainFreeDepth on the rows-exact verify
    bool r2_cost_plan  = true;  // armature cost-aware MorphSpec-vs-MTP planner with measured step latencies
    bool r2_moe_mloop  = false; // OPT-IN (DYNAMO_NC_R2_MOE_MLOOP=1): 32 KiB TG SRAM regressed M5 Max 4K PF -4.5%
    bool r2_tail128    = true;  // a <= 128-row prompt tail above the prefill chunk runs in the same pass

    // Round 3 levers (default ON, latched once at init; rollback via DYNAMO_NO_NC_R3_*=1).
    bool r3_planner    = true;  // zero-alloc armature 490ee97 planner + DraftLatencyEma + catch-up debt + chain probs

    // Both names are true when set and not "0"; the NO_ form wins.
    static bool opt_in(const char* on, const char* off) noexcept {
        return nc_env_flag_disabled(on) && !nc_env_flag_disabled(off);
    }

    static NcW7Flags from_env() noexcept {
        NcW7Flags f;
        f.moe_chunk    = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_MOE_CHUNK");
        f.indirect_moe = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_INDIRECT_MOE");
        f.dsa_nax      = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_DSA_NAX");
        f.gdp_fuse     = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_GDP_FUSE");
        f.cow_snap     = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_COW_SNAP");
        f.factor_tape  = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_FACTOR_TAPE");
        f.batch_nax    = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_BATCH_NAX");
        f.batch_cc     = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_BATCH_CC");
        f.mtp_chain    = !nc_env_flag_disabled("DYNAMO_NO_NC_W7_MTP_CHAIN");
        f.mtp_int4     = opt_in("DYNAMO_NC_W7_MTP_INT4_HEAD", "DYNAMO_NO_NC_W7_MTP_INT4_HEAD");
        f.moe_s2_1pass = opt_in("DYNAMO_NC_W7_MOE_S2_1PASS", "DYNAMO_NO_NC_W7_MOE_S2_1PASS");
        f.trunk_fp8    = opt_in("DYNAMO_NC_W8_TRUNK_FP8", "DYNAMO_NO_NC_W8_TRUNK_FP8");

        f.w9_fp8_r4         = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_FP8_R4");
        f.w9_fp8_draft_head = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_FP8_DRAFT_HEAD");
        f.w9_no_sync_reject = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_NO_SYNC_REJECT");
        f.w9_gdp_nax_reuse  = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_GDP_NAX_REUSE");
        f.w9_moe_chunk4k    = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_MOE_CHUNK4K");
        f.w9_moe_nax64      = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_MOE_NAX64");
        f.w9_morph_spec     = !nc_env_flag_disabled("DYNAMO_NO_NC_W9_MORPH_SPEC");
        f.w10_chunk4k       = !nc_env_flag_disabled("DYNAMO_NO_NC_W10_CHUNK4K");
        f.w10_moe_s2_bn128  = opt_in("DYNAMO_NC_W10_MOE_S2_BN128", "DYNAMO_NO_NC_W10_MOE_S2_BN128");
        f.w10_moe_s1_bn128  = opt_in("DYNAMO_NC_W10_MOE_S1_BN128", "DYNAMO_NO_NC_W10_MOE_S1_BN128");
        f.w10_bf16_reuse    = opt_in("DYNAMO_NC_W10_BF16_REUSE", "DYNAMO_NO_NC_W10_BF16_REUSE");
        f.w10_gdp_wy        = !nc_env_flag_disabled("DYNAMO_NO_NC_W10_GDP_WY");

        f.r1_kv_only_mtp_pf = !nc_env_flag_disabled("DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF");
        f.r1_single_pass4k  = !nc_env_flag_disabled("DYNAMO_NO_NC_R1_SINGLE_PASS4K");
        f.r1_moe_wreuse     = !nc_env_flag_disabled("DYNAMO_NO_NC_R1_MOE_WREUSE");
        f.r1_bf16_nosync_er = !nc_env_flag_disabled("DYNAMO_NO_NC_R1_BF16_NOSYNC_ER");

        f.r2_deep_morph = !nc_env_flag_disabled("DYNAMO_NO_NC_R2_DEEP_MORPH");
        f.r2_cost_plan  = !nc_env_flag_disabled("DYNAMO_NO_NC_R2_COST_PLAN");
        f.r2_moe_mloop  = opt_in("DYNAMO_NC_R2_MOE_MLOOP", "DYNAMO_NO_NC_R2_MOE_MLOOP");
        f.r2_tail128    = !nc_env_flag_disabled("DYNAMO_NO_NC_R2_TAIL128");
        f.r3_planner    = !nc_env_flag_disabled("DYNAMO_NO_NC_R3_PLANNER");
        return f;
    }

    // Flags that can change prefill bits, for the prefix-cache fingerprint.
    uint32_t prefill_bits() const noexcept {
        return (moe_chunk ? 1u : 0u) | (dsa_nax ? 2u : 0u) | (moe_s2_1pass ? 4u : 0u) |
               (trunk_fp8 ? 8u : 0u) | (w9_gdp_nax_reuse ? 16u : 0u) |
               (w9_moe_chunk4k ? 32u : 0u) | (w9_moe_nax64 ? 64u : 0u) |
               (w10_chunk4k ? 128u : 0u) | (w10_moe_s2_bn128 ? 256u : 0u) | (w10_moe_s1_bn128 ? 512u : 0u) |
               (w10_bf16_reuse ? 1024u : 0u) | (w10_gdp_wy ? 2048u : 0u) | (r2_tail128 ? 4096u : 0u);
    }
};

inline constexpr uint32_t kNcPrefillChunkDefault = 4096u;
inline constexpr uint32_t kNcPrefillChunkLegacy  = 2048u;
inline constexpr uint32_t kNcGdpWyMinRows        = 32u;  // shorter steps stay on the serial recurrence
inline constexpr uint32_t kNcPrefillTailRows     = 128u; // templated-prompt tail absorbed into one pass

// Chunk size of the next prefill forward. `cap` is the largest chunk the workspace takes; `busy_cap` bounds the
// stall seen by running decodes (0 = no decode running). With `align_gdp`, later chunks leave room for the MTP
// hidden row whether or not MTP is on, and every non-final chunk ends on the 16-position WY grid, so spec on and
// spec off cut a prompt at the same places.
inline constexpr uint32_t nc_prefill_chunk_tokens(uint32_t pos0, uint32_t rem, uint32_t cap, uint32_t reserve,
                                                  uint32_t busy_cap, bool align_gdp) noexcept {
    uint32_t c = cap - reserve;
    if (align_gdp && pos0 != 0u && cap >= 64u) c = cap - 16u;
    if (busy_cap != 0u && busy_cap < c) c = busy_cap;
    if (rem <= c) return rem;
    if (align_gdp) {
        const uint32_t over = (pos0 + c) % 16u;
        if (c > over) c -= over;
    }
    return c;
}

inline constexpr uint32_t kNcMoeChunkRowsLegacy = 256u;
inline constexpr uint32_t kNcMoeChunkRowsW7     = 1024u;
inline constexpr uint32_t kNcMoeChunkRowsW9     = 4096u;
inline constexpr uint64_t kNcMoeInterWindowBytes = 64ull << 20;  // F32 stage-1 output bound
inline constexpr uint32_t kNcDsaNaxMinRows      = 16u;   // shorter runs stay on the SIMT kernels

// NAX DSA pays off only when at least one sequence contributes a long run; a batch of 1-row decodes with
// T >= `min_rows` must stay on the batched SIMT chunk instead of one dispatch + barrier per sequence.
inline constexpr bool nc_dsa_should_use_nax(std::span<const uint32_t> run_lengths, uint32_t min_rows) noexcept {
    for (uint32_t n : run_lengths) {
        if (n >= min_rows) return true;
    }
    return false;
}
inline constexpr uint32_t kNcBatchNaxMinSeqs    = 8u;
inline constexpr uint32_t kNcDsaNaxChunkRows    = 256u;  // rows per top-K select dispatch

// Unset, empty or non-numeric values keep the default.
inline uint32_t nc_min_cache_tokens() noexcept {
    const char* e = std::getenv("DYNAMO_NC_MIN_CACHE_TOKENS");
    if (e == nullptr || *e < '0' || *e > '9') return kNcDefaultMinCacheTokens;
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    if (*end != '\0') return kNcDefaultMinCacheTokens;
    return v > 0xFFFFFFFFul ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
}

// A prompt remainder at most `tail` rows past the regular chunk is prefilled in one pass (no decode waiting).
// `max_rows` is the largest forward the workspace takes. The cut does not depend on whether speculation is on.
inline constexpr uint32_t nc_absorb_prefill_tail(uint32_t chunk, uint32_t rem, uint32_t base, uint32_t max_rows,
                                                 uint32_t busy_cap) noexcept {
    if (busy_cap != 0u || max_rows <= base || rem <= chunk) return chunk;
    return rem <= max_rows ? rem : chunk;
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

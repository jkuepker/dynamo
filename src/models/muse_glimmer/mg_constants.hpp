#pragma once
// src/models/muse_glimmer/mg_constants.hpp — Muse-Glimmer-1.5 runtime limits, canonical 30B geometry and env flags.
//
// Family-scoped (AGENTS.md §2.3): nothing here leaks into include/dynamo/. Kernel-side constants (eps, qk scale,
// softcap, ...) live in kernels/mg_kernels.hpp; the runtime always takes the bundle's json_meta values (the tiny
// G0 fixture uses a reduced geometry) and only uses the kCanon* values below for audits / defaults.
// Contract: docs/plans/2026-12-19-muse-glimmer-15-dynamo.md.

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace dynamo::muse_glimmer {

// Strict decimal env value: digits only (no sign, space, prefix or suffix), in uint32 range; else nullopt.
inline std::optional<uint32_t> mg_parse_u32(const char* v) noexcept {
    if (v == nullptr) return std::nullopt;
    const std::string_view s(v);
    uint32_t n = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size()) return std::nullopt;
    return n;
}

// DYNAMO_MG_C2R1_GQA_HT: only the built kernel widths override the row-count policy; anything else is 0 (no override).
inline uint32_t mg_parse_gqa_ht_cap(const char* v) noexcept {
    const uint32_t n = mg_parse_u32(v).value_or(0u);
    return (n == 2u || n == 4u || n == 8u || n == 16u) ? n : 0u;
}

// ---- canonical Muse-Glimmer-1.5-30B (contract §1, §6) ------------------------------------------------------------
inline constexpr uint32_t kCanonVocab        = 202048;
inline constexpr uint32_t kCanonHidden       = 6656;
inline constexpr uint32_t kCanonInter        = 19968;
inline constexpr uint32_t kCanonLayers       = 52;
inline constexpr uint32_t kCanonHq           = 32;
inline constexpr uint32_t kCanonHkv          = 2;
inline constexpr uint32_t kCanonWindow       = 2048;
inline constexpr uint32_t kCanonDraftLayers  = 5;
inline constexpr uint32_t kCanonDraftHkv     = 8;
inline constexpr int32_t  kCanonDflashMaskId = 201818;

// ---- runtime limits ----------------------------------------------------------------------------------------------
inline constexpr uint32_t kHeadDim        = 128;  // Dh (MG_HEAD_DIM): target + DFlash-2
inline constexpr uint32_t kMaxLayers      = 64;   // target layers (52 real)
inline constexpr uint32_t kMaxDraftLayers = 8;    // DFlash-2 layers (5 real)
inline constexpr uint32_t kMaxTaps        = 8;    // DFlash-2 target_layer_ids (5 real)
inline constexpr uint32_t kMaxBatch       = 16;   // decode slots per frame (B = 1..16)
inline constexpr uint32_t kMaxStepRows    = 32;   // rows-exact GEMV / attention decode (MG_MAX_ROWS)
inline constexpr uint32_t kMaxTreeRows    = 31;   // flat32 verify (#1 chain + #2 comb teeth), R <= 31
inline constexpr uint32_t kMaxBlock       = 16;   // DFlash-2 block_size (anchor + 15 masks)
inline constexpr uint32_t kMaxSpecBatch   = 4;    // batched speculative step (2..4 slots, <= kMaxStepRows rows in total)
inline constexpr uint32_t kMaxDraftK      = 15;   // drafts per spec step (block_size - 1)
inline constexpr uint32_t kTopK           = 16;   // DFlash-2 selector_top_k (MG_TOPK)
inline constexpr uint32_t kMaxSelRank     = 256;  // DFlash-2 selector_rank (MG_SEL_MAX_RANK)
inline constexpr uint32_t kNaxMinRows     = 32;   // prompt passes with >= 32 rows use the NAX GEMM / attention path
inline constexpr uint32_t kFastVerifyMinR = 4;    // verify frames with R >= 4 rows use the NAX bf16 GEMM (Fast-Verify)
inline constexpr uint32_t kMaxPassGrid    = 2048; // largest prompt pass
inline constexpr uint32_t kMaxKvPageTokens = 1024; // largest resume grid (kv_page_tokens); also the C2R2 rollback pass cap
inline constexpr uint32_t kSpecRowMargin  = 32;   // ring slack for in-flight verify / block rows
inline constexpr uint32_t kLogitRowBlock  = 32;   // lm_head rows per GEMV block (eval_prompt_logprobs / all-rows)

// Tree early rejection: lm_head columns scored before the full vocabulary (>= the <= 31 distinct tree tokens).
inline constexpr uint32_t kMaxSeeds = 64;
// Softcapped-logit margin a seed must win by on the NAX verify path (not guaranteed column-position independent).
// The strict GEMV path is rows/column exact and uses the exact argmax tie rule (margin 0).
inline constexpr float kNaxRejectMargin = 1.0f / 1024.0f;

// Prefix-cache codec layout (MgStateCodec): v1 = one unrolled SWA ring section per sliding layer group.
inline constexpr uint16_t kCodecLayoutVersion = 1;

// ---- rollback / profiling env flags (value "1" / any non-"0" non-empty string enables) ----------------------------
inline constexpr const char* kEnvNoFastVerify = "DYNAMO_NO_MG_FAST_VERIFY";  // strict GEMV verify for every R
inline constexpr const char* kEnvNoPrefillNax = "DYNAMO_NO_MG_PREFILL_NAX";  // strict GEMV prompt passes
inline constexpr const char* kEnvNoFusedQkvg  = "DYNAMO_NO_MG_FUSED_QKVG";   // separate q / k / v / g GEMVs
inline constexpr const char* kEnvNoV2Prefill  = "DYNAMO_NO_MG_V2_PREFILL";    // prompt pass == one kv page (v1)
// Tree early rejection is lossless but OPT-IN: on MG15-30B it saves ~30 ms of lm_head and costs ~115 ms of extra
// GPU round trip per 96 tokens (lm_head is only ~1.5% of the profile). NO_ overrides the opt-in.
inline constexpr const char* kEnvEarlyReject   = "DYNAMO_MG_EARLY_REJECT_LM";
inline constexpr const char* kEnvNoEarlyReject = "DYNAMO_NO_MG_EARLY_REJECT_LM";
// Round 2 rollbacks (latched at engine init).
inline constexpr const char* kEnvNoBatchDraft = "DYNAMO_NO_MG_R2_BATCH_DRAFT";  // one draft command buffer per slot
inline constexpr const char* kEnvNoMultiGraft = "DYNAMO_NO_MG_R2_MULTI_GRAFT";  // no MorphSpec branch grafts
// Fused q|k|v|g BM128 is OPT-IN (32 KiB TG SRAM regressed M5 Max 4K PF -5.5%). NO_ overrides the opt-in.
inline constexpr const char* kEnvPfFuse       = "DYNAMO_MG_R2_PF_FUSE";
inline constexpr const char* kEnvNoPfFuse     = "DYNAMO_NO_MG_R2_PF_FUSE";      // four separate q / k / v / g GEMMs
// Round 3 opt-in (latched at engine init; empirical R3 A/B #21564 showed truncation hurt c=4 1K hot streaks).
inline constexpr const char* kEnvDynBudget    = "DYNAMO_MG_R3_DYN_BUDGET";      // opt-in dynamic spec_batch row caps
inline constexpr const char* kEnvNoDynBudget  = "DYNAMO_NO_MG_R3_DYN_BUDGET";   // override opt-in -> uniform row_cap
// Round 1 rollbacks (latched at engine init).
inline constexpr const char* kEnvNoWindowIngest = "DYNAMO_NO_MG_R1_WINDOW_INGEST";  // ingest all rows, AllToAll taps
inline constexpr const char* kEnvNoNaxDraft     = "DYNAMO_NO_MG_R1_NAX_DRAFT";      // SIMT GEMV drafter block
inline constexpr const char* kEnvNo2CmdBuf      = "DYNAMO_NO_MG_R1_2CMDBUF";        // eager commit + ingest cmdbuf
inline constexpr const char* kEnvNoC4Fix        = "DYNAMO_NO_MG_R1_C4_FIX";         // Wave 7 batched-spec gate
inline constexpr const char* kEnvNoMorphSpec    = "DYNAMO_NO_MG_W9_MORPH_SPEC";     // suffix-automaton drafts
inline constexpr const char* kEnvProfile      = "DYNAMO_MG_PROFILE";         // per-phase timing breakdown

// Campaign 2 R2 rollbacks (strict {0,1}: only the exact value "1" rolls back; latched at engine / kernel init).
inline constexpr const char* kEnvNoGrid2k     = "DYNAMO_NO_MG_C2R2_GRID2K";       // prompt passes <= 1024 rows
inline constexpr const char* kEnvNoBurstDrain = "DYNAMO_NO_MG_C2R2_BURST_DRAIN";  // interleave decode with burst prefills
inline constexpr const char* kEnvGqaTr2       = "DYNAMO_MG_C2R2_GQA_TR2";         // opt-in (default OFF after M5 Max bench): 2 rows x 4 heads/TG
inline constexpr const char* kEnvNoGqaTr2     = "DYNAMO_NO_MG_C2R2_GQA_TR2";      // kill switch: one row per attention threadgroup

inline bool mg_rollback_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Per-phase profile buckets (DYNAMO_MG_PROFILE=1).
enum class Phase : uint32_t {
    Embed = 0,
    AttnProj,   // input norm + q / k / v / g projections
    Attn,       // QK norm / RoPE / KV append / attention / gate / o_proj / post-attn norm
    Mlp,        // gate / up / down + post-ff norm
    LmHead,     // final norm + lm_head + softcap + argmax / readback
    Draft,      // DFlash-2 ingest + block draft + selector
    Verify,     // tree verify bookkeeping (accept / commit / KV fix-up)
    Count
};
inline constexpr const char* kPhaseNames[static_cast<uint32_t>(Phase::Count)] = {
    "embed", "attn_proj", "attn", "mlp", "lm_head", "dflash2_draft", "verify",
};

} // namespace dynamo::muse_glimmer

#pragma once

// src/models/inkling2/inkling2_config.hpp — Inkling2 model configuration, 48-visit schedule, enum names and
// build/system fingerprints (migrated from v0.18.0 `src/model/model_config.hpp`; roadmap Appendix B).
//
// INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`).
//
// v2 changes vs v0.18.0 (roadmap §6.4, AGENTS.md §2.5):
//   - `compute_build_fingerprint` additionally salts model_family, bundle format_version and the Inkling
//     snapshot codec `layout_version` (+ `mtp_kv_paged = 0`), so families/layouts never share SSD entries.
//   - BLAKE3 / XXH64 / hex moved to `src/format/hash.hpp` (`dynamo::format`); `model_detail::` and
//     `hex_encode` below are thin aliases kept so v0.18.0 call sites/tests are unchanged.

#include "inkling2_constants.hpp"

#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::inkling2 {

// Snapshot codec layout version (sectioned SWA/CONV/DSPK/HOTB payload). Salted into the build fingerprint and
// written into every RecurrentStateSnapshot / `.idt` header by the cache. Bump on ANY payload layout change.
inline constexpr uint16_t kSnapshotLayoutVersion = 1;

// Complete static descriptor of one visit v in 0..num_visits-1 (48 for Inkling-2-Mini).
struct VisitScheduleEntry {
    uint32_t visit_idx           = 0;
    uint32_t layer_idx           = 0;
    uint32_t pass_idx            = 0;
    uint32_t full_visit_idx      = UINT32_MAX; // 0..7 if full, UINT32_MAX if SWA
    uint32_t local_visit_idx     = UINT32_MAX; // 0..39 if SWA, UINT32_MAX if full
    uint32_t num_blocks_entering = 0;          // AttnRes stored blocks entering this visit
    int32_t  dspark_tap_slot     = -1;         // 0, 1, 2 for taps {5, 23, 41}; -1 otherwise
    bool     is_full             = false;
    bool     is_looped           = false;      // pass_idx > 0 (core passes 1 & 2)
    bool     is_block_first      = false;      // layer_idx % attn_res_block_size == 0
    bool     is_prelude_save     = false;      // layer_idx == core_start && pass_idx == 0 (v06)
    bool     is_loop_restart     = false;      // layer_idx == core_start && pass_idx > 0 (v18, v30)
    bool     is_nvfp4_experts    = false;
    bool     is_mxfp8_experts    = false;
};

struct ModelConfig {
    DynamoModelDims dims           = {};
    WeightTier      weight_tier    = WeightTier::Native;
    DraftWeightTier draft_tier     = DraftWeightTier::BF16;
    uint32_t        bundle_flags   = kFlagNone;
    uint32_t        format_version = kDynamoFormatVersionV1; // `.dynamo` header format_version (1 for Inkling)
    Hash256         model_fp       = {};
    Hash256         source_sha256  = {};

    uint32_t num_visits            = kNumVisits;
    uint32_t num_full_visits       = kNumFullVisits;
    uint32_t num_local_visits      = kNumLocalVisits;
    uint32_t gqa_ratio             = kGqaRatio;

    std::vector<VisitScheduleEntry> visits;

    bool has_flag(DynamoBundleFlags flag) const noexcept {
        return (bundle_flags & static_cast<uint32_t>(flag)) != 0u;
    }

    bool has_dspark() const noexcept { return has_flag(kFlagHasDSpark); }
    bool has_head_screen() const noexcept { return has_flag(kFlagHasHeadScreen); }
    bool has_folded_markov() const noexcept { return has_flag(kFlagHasFoldedMarkov); }
    bool split_sensitive_attn() const noexcept { return has_flag(kFlagSplitSensitiveAttn); }

    static DynamoModelDims default_inkling2_dims() noexcept;
    static Status from_header(const DynamoHeader& hdr,
                              bool require_exact_inkling2_dims,
                              ModelConfig* out);
};

// v0.18.0 `validate_dynamo_header` checks (never stricter for v1), accepting `.dynamo` v1 and v2 bundles whose
// family is Inkling2 (v1 always is; bytes 18..19 are ignored for v1).
bool is_valid_inkling2_header(const DynamoHeader& h) noexcept;

// Enum string helpers for /server_info, system_fingerprint, and logging.
const char* weight_tier_name(WeightTier tier) noexcept;
const char* draft_tier_name(DraftWeightTier tier) noexcept;
const char* kv_dtype_name(KVDtype dtype) noexcept;
const char* spec_mode_name(SpecMode mode) noexcept;

// Build fingerprint salting SSD KV cache keys (roadmap §6.4):
//   BLAKE3(model_fp || model_family || format_version || weight_tier || draft_tier || kv_dtype || int8_qk ||
//          prefill_chunk || kv_page_tokens || flags || codec layout_version || mtp_kv_paged(0)).
Hash256 compute_build_fingerprint(const ModelConfig& model_cfg, const EngineConfig& eng_cfg) noexcept;
std::string hex_encode(const uint8_t* data, size_t len);
// User-visible `system_fingerprint` contract string (unchanged from v0.18.0).
std::string build_system_fingerprint(const ModelConfig& model_cfg,
                                     const EngineConfig& eng_cfg,
                                     std::string_view git_sha = "dev");

namespace model_detail {

// v0.18.0 names, now backed by the shared `src/format/hash.hpp` implementations.
Hash256 blake3_hash(const void* data, size_t len) noexcept;
uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed = 0) noexcept;

} // namespace model_detail

} // namespace dynamo::inkling2

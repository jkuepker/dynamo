#pragma once

// src/model/model_config.hpp — Internal model configuration, 48-visit schedule & BLAKE3/XXH64 helpers.
// Owned exclusively by Module 4 (model-and-dspark).

#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo {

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

// Enum string helpers for /server_info, system_fingerprint, and logging.
const char* weight_tier_name(WeightTier tier) noexcept;
const char* draft_tier_name(DraftWeightTier tier) noexcept;
const char* kv_dtype_name(KVDtype dtype) noexcept;
const char* spec_mode_name(SpecMode mode) noexcept;

// Build fingerprint salting SSD KV cache keys (BLAKE3 over model_fp + tier + kv_dtype + chunk + flags).
Hash256 compute_build_fingerprint(const ModelConfig& model_cfg, const EngineConfig& eng_cfg) noexcept;
std::string hex_encode(const uint8_t* data, size_t len);
std::string build_system_fingerprint(const ModelConfig& model_cfg,
                                     const EngineConfig& eng_cfg,
                                     std::string_view git_sha = "dev");

namespace model_detail {

// Self-contained RFC-exact BLAKE3-256 hash (internal to Module 4, zero symbol collision).
Hash256 blake3_hash(const void* data, size_t len) noexcept;

// Self-contained standard XXH64 (seed 0) for verifying DynamoTensorDesc::checksum_xxh64.
uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed = 0) noexcept;

} // namespace model_detail

} // namespace dynamo

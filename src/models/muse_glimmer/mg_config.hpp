#pragma once
// src/models/muse_glimmer/mg_config.hpp — Muse-Glimmer-1.5 target + DFlash-2 assistant geometry from `.dynamo` v2
// json_meta ("dynamo.bundle/v2", written by tools/packers/muse_glimmer/pack_muse_glimmer.py).
//
// Every value comes from the bundle (the G0 tiny fixture uses H = 128, Hq = 4, window 8, ...); nothing is
// hard-coded to the 30B geometry. Parsing is startup-only.

#include "mg_constants.hpp"

#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::muse_glimmer {

struct MgConfig {
    uint32_t vocab = 0, hidden = 0, inter = 0, layers = 0;
    uint32_t hq = 0, hkv = 0, head_dim = 0, window = 0;
    uint32_t max_positions = 0;
    float    rms_eps = 1e-5f, post_eps = 1e-8f, qk_scale = 3.87f;
    float    out_mult = 0.19611613513818404f, softcap = 20.0f, rope_theta = 500000.0f;
    std::array<uint8_t, kMaxLayers> full{};        // 1: full NoPE attention over the paged pool (l % 4 == 3)
    std::array<int16_t, kMaxLayers> full_index{};  // paged-plane index of full layer l (-1 for SWA)
    std::array<int16_t, kMaxLayers> swa_index{};   // ring-plane index of SWA layer l (-1 for full)
    uint32_t num_full = 0, num_swa = 0;
    // Special ids (tokenizer block).
    int32_t bos = -1, eos = -1, eom = -1, eot = -1, pad = -1, start = -1, message = -1, dflash_mask = -1;
    std::vector<int32_t> stop_ids;  // EOS + stop ids (deduplicated)

    uint32_t q_dim() const noexcept { return hq * head_dim; }
    uint32_t kv_dim() const noexcept { return hkv * head_dim; }
    bool     is_canonical() const noexcept {
        return vocab == kCanonVocab && hidden == kCanonHidden && layers == kCanonLayers && hq == kCanonHq &&
               hkv == kCanonHkv && window == kCanonWindow;
    }
};

struct MgDraftConfig {
    uint32_t vocab = 0, hidden = 0, inter = 0, layers = 0;
    uint32_t hq = 0, hkv = 0, head_dim = 0, window = 0;
    float    eps = 1e-5f, rope_theta = 500000.0f;
    bool     is_causal = false;
    uint32_t block_size = 16;
    int32_t  mask_id = -1;
    std::array<uint32_t, kMaxTaps> taps{};
    uint32_t num_taps = 0;
    uint32_t conv_k = 2, conv_group = 16, sel_rank = 256, sel_topk = 16;

    uint32_t q_dim() const noexcept { return hq * head_dim; }
    uint32_t kv_dim() const noexcept { return hkv * head_dim; }
    uint32_t kp_dim() const noexcept { return 2u * conv_k * (hidden / conv_group); }  // kernel_projection rows
    uint32_t k_rows() const noexcept { return block_size - 1u; }                       // draft rows per block
};

// Parse + validate the target json_meta (bundle_kind "target").
Status parse_mg_config(std::string_view json_meta, MgConfig* out);
// Parse + validate the assistant json_meta (bundle_kind "dflash2_assistant").
Status parse_mg_draft_config(std::string_view json_meta, MgDraftConfig* out);
// Cross-check a drafter against its target (hidden / vocab / tap layers / kernel limits).
Status validate_mg_draft_pair(const MgConfig& t, const MgDraftConfig& d);

// Bundle json_meta "bundle_kind" ("target" | "dflash2_assistant").
Status mg_bundle_kind(std::string_view json_meta, std::string* out);

} // namespace dynamo::muse_glimmer

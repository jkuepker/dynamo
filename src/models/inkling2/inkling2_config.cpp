// src/models/inkling2/inkling2_config.cpp — ModelConfig validation, 48-visit schedule generation,
// family/format/layout-salted build fingerprint (migrated from v0.18.0 `src/model/config.cpp`).
//
// The visit-schedule generator and dims validation are moved verbatim; BLAKE3/XXH64 now come from
// `src/format/hash.hpp` (byte-identical algorithms, roadmap Appendix B).

#include "inkling2_config.hpp"

#include "format/hash.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>

namespace dynamo::inkling2 {

namespace model_detail {

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    return format::blake3_hash(data, len);
}

uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed) noexcept {
    return format::xxh64_hash(data, len, seed);
}

} // namespace model_detail

bool is_valid_inkling2_header(const DynamoHeader& h) noexcept {
    if (std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) != 0) return false;
    if (h.format_version == kDynamoFormatVersionV2) {
        if (h.model_family != static_cast<uint16_t>(ModelFamily::Inkling2)) return false;
    } else if (h.format_version != kDynamoFormatVersionV1) {
        return false;
    }
    if (h.header_size != kDynamoHeaderBytes) return false;
    if (h.tensor_desc_size != sizeof(DynamoTensorDesc)) return false;
    if ((h.data_offset % kDynamoPageAlign) != 0) return false;
    if (h.total_file_bytes < h.data_offset + h.data_bytes) return false;
    return true;
}

DynamoModelDims ModelConfig::default_inkling2_dims() noexcept {
    DynamoModelDims d{};
    d.vocab_size_padded    = kVocabSizePadded;
    d.vocab_size_real      = kVocabSizeReal;
    d.hidden_size          = kHiddenSize;
    d.num_layers           = kNumLayers;
    d.core_start           = kCoreStart;
    d.core_end             = kCoreEnd;
    d.num_passes           = kNumPasses;
    d.num_q_heads          = kNumQHeads;
    d.num_kv_heads         = kNumKVHeads;
    d.head_dim             = kHeadDim;
    d.d_rel                = kDRel;
    d.rel_extent           = kRelExtent;
    d.sliding_window       = kSlidingWindow;
    d.sconv_kernel         = kSConvKernel;
    d.attn_res_block_size  = kAttnResBlockLayers;
    d.num_experts          = kNumExperts;
    d.top_k_experts        = kTopKExperts;
    d.intermediate_size    = kIntermediateSize;
    d.gate_rank            = kGateRank;
    d.local_layer_mask     = kLocalLayerMask;
    d.nvfp4_layer_mask     = kNvfp4LayerMask;
    d.mxfp8_layer_mask     = kMxfp8LayerMask;
    d.dspark_num_layers    = kDsparkNumLayers;
    d.dspark_intermediate  = kDsparkIntermediate;
    d.dspark_markov_rank   = kDsparkMarkovRank;
    d.dspark_local_mask    = kDsparkLocalMask;
    for (size_t i = 0; i < 4; ++i) {
        d.dspark_tap_visits[i] = kDsparkTapVisits[i];
    }
    d.rms_norm_eps         = kRmsNormEps;
    d.qk_l2_clip           = kQkL2Clip;
    d.rel_l2_clip          = kRelL2Clip;
    d.log_scaling_n_floor  = static_cast<float>(kLogScalingNFloor);
    d.log_scaling_alpha    = kLogScalingAlpha;
    d.mlp_gate_softcap     = kMlpGateSoftcap;
    d.mlp_up_softcap       = kMlpUpSoftcap;
    d.route_scale          = kRouteScale;
    d.final_logit_softcap  = kFinalLogitSoftcap;
    d.dspark_rope_theta    = kDsparkRopeTheta;
    return d;
}

Status ModelConfig::from_header(const DynamoHeader& hdr,
                                bool require_exact_inkling2_dims,
                                ModelConfig* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "ModelConfig::from_header: null out pointer");
    }
    if (!is_valid_inkling2_header(hdr)) {
        return Status::Err(ErrorCode::FormatError, "Invalid DynamoHeader magic/version/alignment");
    }
    if (hdr.weight_tier > static_cast<uint8_t>(WeightTier::EXL3)) {
        return Status::Err(ErrorCode::FormatError, "Unknown WeightTier in DynamoHeader");
    }
    if (hdr.draft_tier > static_cast<uint8_t>(DraftWeightTier::NVFP4_Sidecar)) {
        return Status::Err(ErrorCode::FormatError, "Unknown DraftWeightTier in DynamoHeader");
    }

    const DynamoModelDims& d = hdr.dims;
    if (d.num_layers == 0 || d.num_layers > 32) {
        return Status::Err(ErrorCode::FormatError, "Invalid num_layers in DynamoModelDims");
    }
    if (d.attn_res_block_size == 0) {
        return Status::Err(ErrorCode::FormatError, "attn_res_block_size must be > 0");
    }
    if (d.core_start >= d.core_end || d.core_end > d.num_layers) {
        return Status::Err(ErrorCode::FormatError, "Invalid core_start/core_end bounds");
    }
    if ((d.core_start % d.attn_res_block_size) != 0 ||
        (d.core_end - d.core_start) != 2u * d.attn_res_block_size) {
        return Status::Err(ErrorCode::FormatError,
                           "Core loop bounds must align with 2x attn_res_block_size");
    }
    if (d.num_passes == 0 || d.num_kv_heads == 0 || (d.num_q_heads % d.num_kv_heads) != 0) {
        return Status::Err(ErrorCode::FormatError, "Invalid GQA head configuration or num_passes");
    }
    if (d.vocab_size_real == 0 || d.vocab_size_real > d.vocab_size_padded) {
        return Status::Err(ErrorCode::FormatError, "Invalid vocab_size_real/vocab_size_padded");
    }
    if (d.num_experts == 0 || d.top_k_experts == 0 || d.top_k_experts > d.num_experts) {
        return Status::Err(ErrorCode::FormatError, "Invalid MoE expert counts");
    }

    const uint32_t all_layer_mask =
        (d.num_layers == 32) ? 0xFFFFFFFFu : ((1u << d.num_layers) - 1u);
    if ((d.nvfp4_layer_mask & d.mxfp8_layer_mask) != 0u) {
        return Status::Err(ErrorCode::FormatError, "nvfp4_layer_mask overlaps mxfp8_layer_mask");
    }
    if (((d.nvfp4_layer_mask | d.mxfp8_layer_mask) & all_layer_mask) != all_layer_mask) {
        return Status::Err(ErrorCode::FormatError, "Expert quantization masks do not cover all layers");
    }

    if (require_exact_inkling2_dims) {
        if (d.hidden_size != kHiddenSize || d.num_layers != kNumLayers ||
            d.core_start != kCoreStart || d.core_end != kCoreEnd ||
            d.num_passes != kNumPasses || d.num_q_heads != kNumQHeads ||
            d.num_kv_heads != kNumKVHeads || d.head_dim != kHeadDim ||
            d.vocab_size_real != kVocabSizeReal || d.sconv_kernel != kSConvKernel ||
            d.num_experts != kNumExperts || d.top_k_experts != kTopKExperts ||
            d.intermediate_size != kIntermediateSize) {
            return Status::Err(ErrorCode::FormatError,
                               "DynamoModelDims mismatch with Inkling-2-Mini specification");
        }
        if (d.dspark_local_mask != kDsparkLocalMask) {
            return Status::Err(ErrorCode::FormatError,
                               "DSpark local_mask MUST be (1<<0)|(1<<2) (Layer 1 unbounded!)");
        }
    }

    ModelConfig cfg{};
    cfg.dims           = d;
    cfg.weight_tier    = static_cast<WeightTier>(hdr.weight_tier);
    cfg.draft_tier     = static_cast<DraftWeightTier>(hdr.draft_tier);
    cfg.bundle_flags   = hdr.flags;
    cfg.format_version = hdr.format_version;
    std::memcpy(cfg.model_fp.data(), hdr.model_fp_blake3, cfg.model_fp.size());
    std::memcpy(cfg.source_sha256.data(), hdr.source_sha256, cfg.source_sha256.size());
    cfg.gqa_ratio = d.num_q_heads / d.num_kv_heads;

    const uint32_t prelude_len = d.core_start;
    const uint32_t core_len    = d.core_end - d.core_start;
    const uint32_t coda_len    = d.num_layers - d.core_end;
    cfg.num_visits = prelude_len + core_len * d.num_passes + coda_len;

    cfg.visits.clear();
    cfg.visits.reserve(cfg.num_visits);

    uint32_t full_counter  = 0;
    uint32_t local_counter = 0;
    uint32_t current_blocks = 0; // Mirrors exact blocks.size() entering each visit
    uint32_t prelude_blocks = 0;

    auto push_visit = [&](uint32_t layer, uint32_t pass) {
        const uint32_t v = static_cast<uint32_t>(cfg.visits.size());
        const bool is_local = ((d.local_layer_mask >> layer) & 1u) != 0u;
        const bool is_full  = !is_local;
        const bool is_first = (layer % d.attn_res_block_size) == 0u;

        if (layer == d.core_start && pass == 0u) {
            prelude_blocks = current_blocks;
        } else if (layer == d.core_start && pass > 0u) {
            current_blocks = prelude_blocks; // Exact prelude restart!
        }

        VisitScheduleEntry e{};
        e.visit_idx           = v;
        e.layer_idx           = layer;
        e.pass_idx            = pass;
        e.is_full             = is_full;
        e.full_visit_idx      = is_full ? full_counter++ : UINT32_MAX;
        e.local_visit_idx     = is_local ? local_counter++ : UINT32_MAX;
        e.num_blocks_entering = current_blocks;
        e.is_looped           = (pass > 0u);
        e.is_block_first      = is_first;
        e.is_prelude_save     = (layer == d.core_start && pass == 0u);
        e.is_loop_restart     = (layer == d.core_start && pass > 0u);
        e.is_nvfp4_experts    = ((d.nvfp4_layer_mask >> layer) & 1u) != 0u;
        e.is_mxfp8_experts    = ((d.mxfp8_layer_mask >> layer) & 1u) != 0u;
        e.dspark_tap_slot     = -1;
        for (int t = 0; t < 3; ++t) {
            if (d.dspark_tap_visits[t] == v) {
                e.dspark_tap_slot = t;
            }
        }
        cfg.visits.push_back(e);

        // At the end of a `first` layer (`L % 6 == 0`), `blocks.push(partial)` executes.
        if (is_first) {
            ++current_blocks;
        }
    };

    for (uint32_t l = 0; l < d.core_start; ++l) {
        push_visit(l, 0);
    }
    for (uint32_t p = 0; p < d.num_passes; ++p) {
        for (uint32_t l = d.core_start; l < d.core_end; ++l) {
            push_visit(l, p);
        }
    }
    for (uint32_t l = d.core_end; l < d.num_layers; ++l) {
        push_visit(l, 0);
    }

    cfg.num_full_visits  = full_counter;
    cfg.num_local_visits = local_counter;

    *out = std::move(cfg);
    return Status::Ok();
}

const char* weight_tier_name(WeightTier tier) noexcept {
    switch (tier) {
        case WeightTier::Native:  return "native";
        case WeightTier::P12:     return "p12";
        case WeightTier::FP8Attn: return "fp8_attn";
        case WeightTier::Turbo:   return "turbo";
        case WeightTier::EXL3:    return "exl3";
    }
    return "unknown";
}

const char* draft_tier_name(DraftWeightTier tier) noexcept {
    switch (tier) {
        case DraftWeightTier::BF16:          return "bf16";
        case DraftWeightTier::FP8:           return "fp8";
        case DraftWeightTier::NVFP4_Sidecar: return "nvfp4_sidecar";
    }
    return "unknown";
}

const char* kv_dtype_name(KVDtype dtype) noexcept {
    switch (dtype) {
        case KVDtype::BF16:              return "bf16";
        case KVDtype::Q8_B32:            return "q8_b32";
        case KVDtype::WHT_KQ8B16_VQ8B32: return "wht_kq8b16_vq8b32";
        case KVDtype::WHT_KQ8B16_VQ4B32: return "wht_kq8b16_vq4b32";
        default: break;  // armature-only dtypes (FP8_E4M3 / FP4_E2M1_G16) are not supported by Inkling2
    }
    return "unknown";
}

const char* spec_mode_name(SpecMode mode) noexcept {
    switch (mode) {
        case SpecMode::Off:           return "off";
        case SpecMode::SuffixOnly:    return "suffix";
        case SpecMode::DSpark:        return "dspark";
        case SpecMode::Cascade:       return "cascade";
        case SpecMode::Mtp:           return "mtp";
        case SpecMode::DFlash2:       return "dflash2";
        case SpecMode::SuffixDFlash2: return "suffix+dflash2";
        case SpecMode::SuffixMtp:     return "suffix+mtp";
        case SpecMode::NaxDraft16:    return "nax-draft-16";
        case SpecMode::SoloSpec:      return "solospec";
    }
    return "unknown";
}

Hash256 compute_build_fingerprint(const ModelConfig& model_cfg, const EngineConfig& eng_cfg) noexcept {
#pragma pack(push, 1)
    struct BuildFpInput {
        uint8_t  model_fp[32];
        uint16_t model_family;     // v2 salt: ModelFamily::Inkling2
        uint32_t format_version;   // v2 salt: bundle `.dynamo` format_version
        uint8_t  weight_tier;
        uint8_t  draft_tier;
        uint8_t  kv_dtype;
        uint8_t  int8_qk;
        uint32_t prefill_chunk;
        uint32_t kv_page_tokens;
        uint32_t bundle_flags;
        uint16_t layout_version;   // v2 salt: snapshot codec layout version
        uint8_t  mtp_kv_paged;     // v2 salt: always 0 for Inkling2
    } in{};
#pragma pack(pop)
    static_assert(sizeof(BuildFpInput) == 32 + 2 + 4 + 4 + 4 + 4 + 4 + 2 + 1, "packed fingerprint input");
    std::memcpy(in.model_fp, model_cfg.model_fp.data(), 32);
    in.model_family   = static_cast<uint16_t>(ModelFamily::Inkling2);
    in.format_version = model_cfg.format_version;
    in.weight_tier    = static_cast<uint8_t>(model_cfg.weight_tier);
    in.draft_tier     = static_cast<uint8_t>(model_cfg.draft_tier);
    in.kv_dtype       = static_cast<uint8_t>(eng_cfg.kv_dtype);
    in.int8_qk        = eng_cfg.enable_int8_qk_prefill ? 1u : 0u;
    in.prefill_chunk  = eng_cfg.prefill_chunk;
    in.kv_page_tokens = eng_cfg.kv_page_tokens;
    in.bundle_flags   = model_cfg.bundle_flags;
    in.layout_version = kSnapshotLayoutVersion;
    in.mtp_kv_paged   = 0u;
    return format::blake3_hash(&in, sizeof(in));
}

std::string hex_encode(const uint8_t* data, size_t len) {
    return format::hex_encode(data, len);
}

std::string build_system_fingerprint(const ModelConfig& model_cfg,
                                     const EngineConfig& eng_cfg,
                                     std::string_view git_sha) {
    std::ostringstream oss;
    oss << "dynamo-" << git_sha
        << "-" << weight_tier_name(model_cfg.weight_tier)
        << "-" << spec_mode_name(eng_cfg.spec.mode)
        << "-" << hex_encode(model_cfg.model_fp.data(), 4);
    return oss.str();
}

} // namespace dynamo::inkling2

// src/model/config.cpp — ModelConfig validation, 48-visit schedule generation,
// build fingerprint salting, and self-contained BLAKE3-256 / XXH64.

#include "model_config.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>

namespace dynamo {

namespace model_detail {

namespace {

inline constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

inline constexpr uint8_t kBlake3MsgPerm[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
};

inline constexpr uint32_t kChunkStart = 1u << 0;
inline constexpr uint32_t kChunkEnd   = 1u << 1;
inline constexpr uint32_t kParent     = 1u << 2;
inline constexpr uint32_t kRoot       = 1u << 3;
inline constexpr size_t   kBlockLen   = 64;
inline constexpr size_t   kChunkLen   = 1024;

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void g_round(uint32_t s[16], size_t a, size_t b, size_t c, size_t d,
                    uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void blake3_round(uint32_t s[16], const uint32_t m[16]) noexcept {
    g_round(s, 0, 4, 8,  12, m[0],  m[1]);
    g_round(s, 1, 5, 9,  13, m[2],  m[3]);
    g_round(s, 2, 6, 10, 14, m[4],  m[5]);
    g_round(s, 3, 7, 11, 15, m[6],  m[7]);
    g_round(s, 0, 5, 10, 15, m[8],  m[9]);
    g_round(s, 1, 6, 11, 12, m[10], m[11]);
    g_round(s, 2, 7, 8,  13, m[12], m[13]);
    g_round(s, 3, 4, 9,  14, m[14], m[15]);
}

inline void blake3_compress(const uint32_t cv[8],
                            const uint32_t block_words[16],
                            uint64_t counter,
                            uint32_t block_len,
                            uint32_t flags,
                            uint32_t out[16]) noexcept {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
        static_cast<uint32_t>(counter),
        static_cast<uint32_t>(counter >> 32),
        block_len,
        flags,
    };
    uint32_t m[16];
    std::memcpy(m, block_words, sizeof(m));

    for (int r = 0; r < 7; ++r) {
        blake3_round(s, m);
        if (r < 6) {
            uint32_t next_m[16];
            for (int i = 0; i < 16; ++i) {
                next_m[i] = m[kBlake3MsgPerm[i]];
            }
            std::memcpy(m, next_m, sizeof(m));
        }
    }

    for (int i = 0; i < 8; ++i) {
        out[i]     = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

struct Blake3Output {
    uint32_t input_cv[8];
    uint32_t block_words[16];
    uint64_t counter;
    uint32_t block_len;
    uint32_t flags;

    void chaining_value(uint32_t out[8]) const noexcept {
        uint32_t full[16];
        blake3_compress(input_cv, block_words, counter, block_len, flags, full);
        std::memcpy(out, full, 8 * sizeof(uint32_t));
    }

    Hash256 root_hash() const noexcept {
        uint32_t full[16];
        blake3_compress(input_cv, block_words, 0, block_len, flags | kRoot, full);
        Hash256 h{};
        for (int i = 0; i < 8; ++i) {
            store_le32(&h[static_cast<size_t>(i) * 4], full[i]);
        }
        return h;
    }
};

inline Blake3Output parent_output(const uint32_t left[8], const uint32_t right[8]) noexcept {
    Blake3Output out{};
    std::memcpy(out.input_cv, kBlake3IV, sizeof(out.input_cv));
    std::memcpy(out.block_words, left, 8 * sizeof(uint32_t));
    std::memcpy(out.block_words + 8, right, 8 * sizeof(uint32_t));
    out.counter   = 0;
    out.block_len = kBlockLen;
    out.flags     = kParent;
    return out;
}

inline Blake3Output chunk_output(const uint8_t* chunk, size_t len, uint64_t chunk_counter) noexcept {
    uint32_t cv[8];
    std::memcpy(cv, kBlake3IV, sizeof(cv));
    uint32_t blocks_compressed = 0;

    size_t pos = 0;
    while (len - pos > kBlockLen) {
        uint32_t words[16];
        for (int i = 0; i < 16; ++i) {
            words[i] = load_le32(chunk + pos + static_cast<size_t>(i) * 4);
        }
        uint32_t fl = (blocks_compressed == 0) ? kChunkStart : 0u;
        uint32_t out16[16];
        blake3_compress(cv, words, chunk_counter, kBlockLen, fl, out16);
        std::memcpy(cv, out16, 8 * sizeof(uint32_t));
        ++blocks_compressed;
        pos += kBlockLen;
    }

    uint8_t tail[kBlockLen] = {};
    const size_t rem = len - pos;
    if (rem > 0) {
        std::memcpy(tail, chunk + pos, rem);
    }
    Blake3Output out{};
    std::memcpy(out.input_cv, cv, sizeof(cv));
    for (int i = 0; i < 16; ++i) {
        out.block_words[i] = load_le32(tail + static_cast<size_t>(i) * 4);
    }
    out.counter   = chunk_counter;
    out.block_len = static_cast<uint32_t>(rem);
    out.flags     = ((blocks_compressed == 0) ? kChunkStart : 0u) | kChunkEnd;
    return out;
}

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline constexpr uint64_t kXxhPrime1 = 11400714785074694791ULL;
inline constexpr uint64_t kXxhPrime2 = 14029467366897019727ULL;
inline constexpr uint64_t kXxhPrime3 = 1609587929392839161ULL;
inline constexpr uint64_t kXxhPrime4 = 9650029242287828579ULL;
inline constexpr uint64_t kXxhPrime5 = 2870177450012600261ULL;

inline uint64_t xxh_round(uint64_t acc, uint64_t input) noexcept {
    acc += input * kXxhPrime2;
    acc = rotl64(acc, 31);
    acc *= kXxhPrime1;
    return acc;
}

inline uint64_t xxh_merge_round(uint64_t acc, uint64_t val) noexcept {
    val = xxh_round(0, val);
    acc ^= val;
    acc = acc * kXxhPrime1 + kXxhPrime4;
    return acc;
}

} // namespace

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    if (len <= kChunkLen) {
        return chunk_output(bytes, len, 0).root_hash();
    }

    std::array<std::array<uint32_t, 8>, 54> cv_stack{};
    size_t stack_len = 0;
    uint64_t chunk_counter = 0;
    size_t offset = 0;

    while (len - offset > kChunkLen) {
        Blake3Output co = chunk_output(bytes + offset, kChunkLen, chunk_counter);
        std::array<uint32_t, 8> new_cv{};
        co.chaining_value(new_cv.data());
        ++chunk_counter;
        offset += kChunkLen;

        uint64_t total_chunks = chunk_counter;
        while ((total_chunks & 1ULL) == 0ULL) {
            Blake3Output po = parent_output(cv_stack[stack_len - 1].data(), new_cv.data());
            --stack_len;
            po.chaining_value(new_cv.data());
            total_chunks >>= 1;
        }
        cv_stack[stack_len++] = new_cv;
    }

    Blake3Output out = chunk_output(bytes + offset, len - offset, chunk_counter);
    while (stack_len > 0) {
        std::array<uint32_t, 8> right_cv{};
        out.chaining_value(right_cv.data());
        out = parent_output(cv_stack[stack_len - 1].data(), right_cv.data());
        --stack_len;
    }
    return out.root_hash();
}

uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    uint64_t h64 = 0;

    if (len >= 32) {
        const uint8_t* const limit = end - 32;
        uint64_t v1 = seed + kXxhPrime1 + kXxhPrime2;
        uint64_t v2 = seed + kXxhPrime2;
        uint64_t v3 = seed + 0;
        uint64_t v4 = seed - kXxhPrime1;
        do {
            v1 = xxh_round(v1, load_le64(p));      p += 8;
            v2 = xxh_round(v2, load_le64(p));      p += 8;
            v3 = xxh_round(v3, load_le64(p));      p += 8;
            v4 = xxh_round(v4, load_le64(p));      p += 8;
        } while (p <= limit);

        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = xxh_merge_round(h64, v1);
        h64 = xxh_merge_round(h64, v2);
        h64 = xxh_merge_round(h64, v3);
        h64 = xxh_merge_round(h64, v4);
    } else {
        h64 = seed + kXxhPrime5;
    }

    h64 += static_cast<uint64_t>(len);

    while (p + 8 <= end) {
        uint64_t k1 = xxh_round(0, load_le64(p));
        p += 8;
        h64 ^= k1;
        h64 = rotl64(h64, 27) * kXxhPrime1 + kXxhPrime4;
    }
    if (p + 4 <= end) {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        h64 ^= static_cast<uint64_t>(v) * kXxhPrime1;
        h64 = rotl64(h64, 23) * kXxhPrime2 + kXxhPrime3;
        p += 4;
    }
    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p++) * kXxhPrime5;
        h64 = rotl64(h64, 11) * kXxhPrime1;
    }

    h64 ^= h64 >> 33;
    h64 *= kXxhPrime2;
    h64 ^= h64 >> 29;
    h64 *= kXxhPrime3;
    h64 ^= h64 >> 32;
    return h64;
}

} // namespace model_detail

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
    if (!validate_dynamo_header(hdr)) {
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
    cfg.dims         = d;
    cfg.weight_tier  = static_cast<WeightTier>(hdr.weight_tier);
    cfg.draft_tier   = static_cast<DraftWeightTier>(hdr.draft_tier);
    cfg.bundle_flags = hdr.flags;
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
    }
    return "unknown";
}

const char* spec_mode_name(SpecMode mode) noexcept {
    switch (mode) {
        case SpecMode::Off:        return "off";
        case SpecMode::SuffixOnly: return "suffix";
        case SpecMode::DSpark:     return "dspark";
        case SpecMode::Cascade:    return "cascade";
    }
    return "unknown";
}

Hash256 compute_build_fingerprint(const ModelConfig& model_cfg, const EngineConfig& eng_cfg) noexcept {
    struct BuildFpInput {
        uint8_t  model_fp[32];
        uint32_t bundle_flags;
        uint8_t  weight_tier;
        uint8_t  draft_tier;
        uint8_t  kv_dtype;
        uint8_t  int8_qk;
        uint32_t prefill_chunk;
        uint32_t kv_page_tokens;
    } in{};
    std::memcpy(in.model_fp, model_cfg.model_fp.data(), 32);
    in.bundle_flags   = model_cfg.bundle_flags;
    in.weight_tier    = static_cast<uint8_t>(model_cfg.weight_tier);
    in.draft_tier     = static_cast<uint8_t>(model_cfg.draft_tier);
    in.kv_dtype       = static_cast<uint8_t>(eng_cfg.kv_dtype);
    in.int8_qk        = eng_cfg.enable_int8_qk_prefill ? 1u : 0u;
    in.prefill_chunk  = eng_cfg.prefill_chunk;
    in.kv_page_tokens = eng_cfg.kv_page_tokens;
    return model_detail::blake3_hash(&in, sizeof(in));
}

std::string hex_encode(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[data[i] >> 4];
        out[i * 2 + 1] = kHex[data[i] & 0x0Fu];
    }
    return out;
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

} // namespace dynamo

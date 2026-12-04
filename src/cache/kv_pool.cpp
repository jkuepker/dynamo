// src/cache/kv_pool.cpp — Paged Global KV Pool, Asymmetric WHT-128 Quantizer,
// Per-Sequence SWA/Conv/DSpark Rings, Open-Verify Zero-Rollback Cursor, and KVCacheManagerImpl.

#include "cache_internal.hpp"
#include "kv_pool_views.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dynamo::cache {

// ============================================================================
// 1. Exact KV Geometry & Byte Sizing
// ============================================================================
KVPoolGeometry KVPoolGeometry::compute(KVDtype dtype, uint32_t page_toks) noexcept {
    KVPoolGeometry g{};
    g.kv_dtype       = dtype;
    g.page_tokens    = (page_toks > 0) ? page_toks : kDefaultGlobalPageTokens;
    g.swa_ring_cap   = kSlidingWindow + kRingMargin; // 1040
    g.conv_ring_rows = kSConvHistory + kRingMargin;  // 19
    g.conv_row_elems = kKVDim + kKVDim + kHiddenSize + kHiddenSize; // 6656

    // Per-token per-visit K+V plane bytes (8 KV heads x 128 head_dim = 1024 elems each for K and V):
    switch (dtype) {
        case KVDtype::BF16:
            g.k_data_tok_bytes  = kKVDim * sizeof(uint16_t); // 2048 B
            g.v_data_tok_bytes  = kKVDim * sizeof(uint16_t); // 2048 B
            g.k_scale_tok_bytes = 0;
            g.v_scale_tok_bytes = 0;
            break;
        case KVDtype::Q8_B32:
            g.k_data_tok_bytes  = kKVDim;                               // 1024 B
            g.v_data_tok_bytes  = kKVDim;                               // 1024 B
            g.k_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t);  // 64 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t);  // 64 B
            break;
        case KVDtype::WHT_KQ8B16_VQ8B32:
            g.k_data_tok_bytes  = kKVDim;                               // 1024 B
            g.v_data_tok_bytes  = kKVDim;                               // 1024 B
            g.k_scale_tok_bytes = (kKVDim / 16ULL) * sizeof(uint16_t);  // 128 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t);  // 64 B
            break;
        case KVDtype::WHT_KQ8B16_VQ4B32:
            g.k_data_tok_bytes  = kKVDim;                               // 1024 B
            g.v_data_tok_bytes  = kKVDim / 2ULL;                        // 512 B (2x int4)
            g.k_scale_tok_bytes = (kKVDim / 16ULL) * sizeof(uint16_t);  // 128 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t);  // 64 B
            break;
    }

    g.visit_token_bytes      = g.k_data_tok_bytes + g.v_data_tok_bytes +
                               g.k_scale_tok_bytes + g.v_scale_tok_bytes;
    g.full_token_bytes       = static_cast<uint64_t>(kNumFullVisits) * g.visit_token_bytes;
    g.global_page_bytes      = static_cast<uint64_t>(g.page_tokens) * g.full_token_bytes;
    g.global_page_disk_bytes = align_up(g.global_page_bytes, kSsdFileAlign);

    g.dspark_l1_init_cap    = 4096u + kRingMargin;
    g.swa_rings_bytes       = static_cast<uint64_t>(kNumLocalVisits) * g.swa_ring_cap * g.visit_token_bytes;
    g.conv_rings_bytes      = static_cast<uint64_t>(kNumVisits) * g.conv_ring_rows * g.conv_row_elems * sizeof(uint16_t);
    g.dspark_kv_rings_bytes = (2ULL * g.swa_ring_cap + g.dspark_l1_init_cap) * (2ULL * kKVDim * sizeof(uint16_t));
    g.dspark_f_rnn_bytes    = static_cast<uint64_t>(kDsparkFRnnRingLen) * kHiddenSize * sizeof(uint16_t);
    g.full_hot_bf16_bytes   = static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
                              (2ULL * kKVDim * sizeof(uint16_t));
    g.max_snapshot_bytes    = align_up(g.swa_rings_bytes + g.conv_rings_bytes +
                                       g.dspark_kv_rings_bytes + g.dspark_f_rnn_bytes +
                                       g.full_hot_bf16_bytes + g.global_page_bytes,
                                       kSsdFileAlign);
    return g;
}

// ============================================================================
// 2. Asymmetric WHT-128 & Block Quantization Codec
// ============================================================================
namespace quant {

void wht128_inplace(float x[128]) noexcept {
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + len + j];
                x[i + j]       = u + v;
                x[i + len + j] = u - v;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
    for (size_t i = 0; i < 128; ++i) {
        x[i] *= kInvSqrt128;
    }
}

uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t fp32_to_fp16(float f) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t out = 0;
    std::memcpy(&out, &h, sizeof(out));
    return out;
#else
    return fp32_to_bf16(f);
#endif
}

float fp16_to_fp32(uint16_t h_bits) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE) || defined(__aarch64__)
    __fp16 h;
    std::memcpy(&h, &h_bits, sizeof(h));
    return static_cast<float>(h);
#else
    return bf16_to_fp32(h_bits);
#endif
}

namespace {

void quantize_q8_blocks(const float* in, uint32_t num_elems, uint32_t block_size,
                        int8_t* out_codes, uint16_t* out_scales) noexcept {
    uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * block_size;
        float amax = 0.0f;
        for (uint32_t i = 0; i < block_size; ++i) {
            float a = std::fabs(blk[i]);
            if (a > amax) amax = a;
        }
        uint16_t s_fp16 = fp32_to_fp16(amax / 127.0f);
        out_scales[b] = s_fp16;
        float s_f32 = fp16_to_fp32(s_fp16);
        float inv = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        int8_t* q_blk = out_codes + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            float scaled = std::rint(blk[i] * inv);
            scaled = std::clamp(scaled, -127.0f, 127.0f);
            q_blk[i] = static_cast<int8_t>(scaled);
        }
    }
}

void dequantize_q8_blocks(const int8_t* in_codes, const uint16_t* in_scales,
                          uint32_t num_elems, uint32_t block_size,
                          float* out) noexcept {
    uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        float s = fp16_to_fp32(in_scales[b]);
        const int8_t* q_blk = in_codes + b * block_size;
        float* dst_blk = out + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            dst_blk[i] = static_cast<float>(q_blk[i]) * s;
        }
    }
}

void quantize_q4_b32(const float* in, uint32_t num_elems,
                     uint8_t* out_packed, uint16_t* out_scales) noexcept {
    constexpr uint32_t kBlock = 32;
    uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * kBlock;
        float amax = 0.0f;
        for (uint32_t i = 0; i < kBlock; ++i) {
            float a = std::fabs(blk[i]);
            if (a > amax) amax = a;
        }
        uint16_t s_fp16 = fp32_to_fp16(amax / 7.0f);
        out_scales[b] = s_fp16;
        float s_f32 = fp16_to_fp32(s_fp16);
        float inv = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        uint8_t* p_blk = out_packed + b * (kBlock / 2);
        for (uint32_t i = 0; i < kBlock; i += 2) {
            int q0 = static_cast<int>(std::clamp(std::rint(blk[i] * inv), -8.0f, 7.0f)) + 8;
            int q1 = static_cast<int>(std::clamp(std::rint(blk[i + 1] * inv), -8.0f, 7.0f)) + 8;
            p_blk[i / 2] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

void dequantize_q4_b32(const uint8_t* in_packed, const uint16_t* in_scales,
                       uint32_t num_elems, float* out) noexcept {
    constexpr uint32_t kBlock = 32;
    uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        float s = fp16_to_fp32(in_scales[b]);
        const uint8_t* p_blk = in_packed + b * (kBlock / 2);
        float* dst_blk = out + b * kBlock;
        for (uint32_t i = 0; i < kBlock; i += 2) {
            uint8_t byte = p_blk[i / 2];
            int q0 = static_cast<int>(byte & 0xFu) - 8;
            int q1 = static_cast<int>((byte >> 4) & 0xFu) - 8;
            dst_blk[i]     = static_cast<float>(q0) * s;
            dst_blk[i + 1] = static_cast<float>(q1) * s;
        }
    }
}

} // namespace

void quantize_kv_row(const float in_f32[kKVDim],
                     KVDtype dtype,
                     bool is_key,
                     uint8_t* out_packed) noexcept {
    if (dtype == KVDtype::BF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out_packed);
        for (uint32_t i = 0; i < kKVDim; ++i) {
            dst[i] = fp32_to_bf16(in_f32[i]);
        }
        return;
    }

    float work[kKVDim];
    std::memcpy(work, in_f32, sizeof(work));

    if (is_key && (dtype == KVDtype::WHT_KQ8B16_VQ8B32 || dtype == KVDtype::WHT_KQ8B16_VQ4B32)) {
        for (uint32_t h = 0; h < kNumKVHeads; ++h) {
            wht128_inplace(work + h * kHeadDim);
        }
    }

    if (dtype == KVDtype::Q8_B32) {
        auto* codes  = reinterpret_cast<int8_t*>(out_packed);
        auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
        quantize_q8_blocks(work, kKVDim, 32, codes, scales);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ8B32) {
        uint32_t blk = is_key ? 16u : 32u;
        auto* codes  = reinterpret_cast<int8_t*>(out_packed);
        auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
        quantize_q8_blocks(work, kKVDim, blk, codes, scales);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ4B32) {
        if (is_key) {
            auto* codes  = reinterpret_cast<int8_t*>(out_packed);
            auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
            quantize_q8_blocks(work, kKVDim, 16, codes, scales);
        } else {
            auto* packed = out_packed;
            auto* scales = reinterpret_cast<uint16_t*>(out_packed + (kKVDim / 2));
            quantize_q4_b32(work, kKVDim, packed, scales);
        }
    }
}

void dequantize_kv_row(const uint8_t* in_packed,
                       KVDtype dtype,
                       bool is_key,
                       float out_f32[kKVDim]) noexcept {
    if (dtype == KVDtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(in_packed);
        for (uint32_t i = 0; i < kKVDim; ++i) {
            out_f32[i] = bf16_to_fp32(src[i]);
        }
        return;
    }

    if (dtype == KVDtype::Q8_B32) {
        const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
        const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
        dequantize_q8_blocks(codes, scales, kKVDim, 32, out_f32);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ8B32) {
        uint32_t blk = is_key ? 16u : 32u;
        const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
        const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
        dequantize_q8_blocks(codes, scales, kKVDim, blk, out_f32);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ4B32) {
        if (is_key) {
            const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
            const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
            dequantize_q8_blocks(codes, scales, kKVDim, 16, out_f32);
        } else {
            const auto* packed = in_packed;
            const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + (kKVDim / 2));
            dequantize_q4_b32(packed, scales, kKVDim, out_f32);
        }
    }

    if (is_key && (dtype == KVDtype::WHT_KQ8B16_VQ8B32 || dtype == KVDtype::WHT_KQ8B16_VQ4B32)) {
        for (uint32_t h = 0; h < kNumKVHeads; ++h) {
            wht128_inplace(out_f32 + h * kHeadDim);
        }
    }
}

} // namespace quant

// ============================================================================
// 3. KVCacheManagerImpl (Paged Global Pool + SWA/Conv/DSpark Rings + Radix + SSD)
// ============================================================================
struct SlotInternal {
    bool             in_use              = false;
    bool             buffers_allocated   = false;
    uint32_t         slot_index          = 0;
    SequenceKVState  state{};

    // Open-verify non-mutating cursor state (MLX-Serve commitOpen pattern)
    bool             open_verify_active  = false;
    uint32_t         open_base_len       = 0;
    uint32_t         open_candidate_rows = 0;
    uint32_t         dspark_l1_cap       = 0;

    // Backing MetalBuffers owned by this slot
    MetalBuffer      page_table_buf;
    MetalBuffer      hot_bf16_buf;
    MetalBuffer      swa_rings_buf;
    MetalBuffer      swa_snapshot_buf;
    MetalBuffer      conv_rings_buf;
    MetalBuffer      dspark_kv_buf;
    MetalBuffer      dspark_frnn_buf;

    // Track which page hashes are currently pinned by this slot
    std::vector<Hash256> pinned_page_hashes;
};

struct PhysicalPage {
    int32_t  page_id    = -1;
    uint32_t ref_count  = 0;
    bool     in_radix   = false;
    Hash256  radix_hash{};
};

class KVCacheManagerImpl final : public KVCacheManager {
public:
    KVCacheManagerImpl(MetalDevice& device,
                       const EngineConfig& cfg,
                       const Hash256& build_fp)
        : device_(device),
          cfg_(cfg),
          build_fp_(build_fp),
          geom_(KVPoolGeometry::compute(cfg.kv_dtype, cfg.kv_page_tokens)),
          max_pages_per_seq_((cfg.max_model_len + geom_.page_tokens - 1u) / geom_.page_tokens),
          radix_(build_fp, geom_.page_tokens,
                 std::min<uint64_t>(cfg.ram_cache_max_bytes > 0 ? (cfg.ram_cache_max_bytes / 2ULL)
                                                                : (512ULL * 1024 * 1024),
                                    512ULL * 1024 * 1024)) {}

    ~KVCacheManagerImpl() override {
        ssd_.shutdown();
    }

    Status init() {
        uint32_t num_slots = std::max<uint32_t>(1u, cfg_.max_num_seqs);
        slots_.resize(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i) {
            slots_[i].slot_index     = i;
            slots_[i].state.kv_dtype = cfg_.kv_dtype;
        }

        uint64_t page_pool_budget = cfg_.ram_cache_max_bytes;
        if (page_pool_budget == 0) {
            page_pool_budget = 2ULL * 1024 * 1024 * 1024;
        }
        uint64_t computed_pages = page_pool_budget / std::max<uint64_t>(1ULL, geom_.global_page_bytes);
        total_pages_ = static_cast<uint32_t>(std::clamp<uint64_t>(computed_pages, 4ULL, 65536ULL));

        pages_.resize(total_pages_);
        free_pages_.reserve(total_pages_);
        for (uint32_t i = 0; i < total_pages_; ++i) {
            pages_[i].page_id = static_cast<int32_t>(i);
            // Push in reverse so page 0 is popped first (demand-paged friendly!)
            free_pages_.push_back(static_cast<int32_t>(total_pages_ - 1u - i));
        }

        // Allocate contiguous visit-major global page slab [8, total_pages_, Hk=8, page_tokens, Dh=128] (+ scales)
        uint64_t slab_bytes = static_cast<uint64_t>(total_pages_) * geom_.global_page_bytes;
        Status st = device_.alloc_unwired_shared(slab_bytes, &full_pool_slab_);
        if (!st.ok()) return st;

        // Pre-allocate slot buffers during Engine::create so single-wave c=4 / c=16 requests
        // (such as localeval speed sweeps) avoid lazy 2.4 GiB MTLBuffer allocation & page-fault latency.
        const uint32_t prealloc_slots = (total_pages_ >= 256u)
                                            ? std::min<uint32_t>(num_slots, 16u)
                                            : ((total_pages_ >= 64u) ? std::min<uint32_t>(num_slots, 2u) : 1u);
        for (uint32_t s_idx = 0; s_idx < prealloc_slots; ++s_idx) {
            st = ensure_slot_buffers_allocated_locked(slots_[s_idx]);
            if (!st.ok()) return st;
        }

        if (cfg_.enable_prefix_cache && cfg_.enable_ring_snapshots) {
            const char* dflash_env = std::getenv("DYNAMO_DFLASH_MODE");
            const char* dflash_dir = std::getenv("DYNAMO_DFLASH_DIR");
            const bool explicit_off = (dflash_env != nullptr) &&
                (std::strcmp(dflash_env, "0") == 0 || std::strcmp(dflash_env, "off") == 0);
            const bool is_dflash = (dflash_env != nullptr && !explicit_off) ||
                (dflash_env == nullptr && dflash_dir != nullptr && dflash_dir[0] != '\0');
            const bool need_dspark = !is_dflash &&
                                     (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
            const uint32_t dspark_prewarm_rows = std::min<uint32_t>(cfg_.max_model_len, 16384u) + kRingMargin;
            const uint64_t dspark_est = need_dspark
                ? ((2ULL * geom_.swa_ring_cap + dspark_prewarm_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
                   geom_.dspark_f_rnn_bytes)
                : 0ULL;
            const uint64_t tail_est = align_up(
                geom_.swa_rings_bytes + geom_.conv_rings_bytes + dspark_est + geom_.full_hot_bf16_bytes,
                kSsdFileAlign);
            if (v010_snap_opt_enabled()) {
                if (cfg_.ram_cache_max_bytes == 0 || cfg_.ram_cache_max_bytes >= (512ULL * 1024 * 1024)) {
                    // Pre-fault 3x full-ring slabs + 4x 64 MiB short-prompt slabs so steady-state
                    // captures across any mix of short (<=300 tok) and long (>=1040 tok) prompts
                    // NEVER call posix_memalign or trigger XNU vm_map_lock page-fault storms.
                    AlignedBuffer::prewarm(tail_est, 3u);
                    AlignedBuffer::prewarm(64ULL * 1024 * 1024, 4u);
                } else {
                    AlignedBuffer::prewarm(tail_est, 1u);
                }
            } else {
                AlignedBuffer::prewarm(tail_est, 2u);
            }
        }

        if (!cfg_.ssd_cache_dir.empty() && cfg_.enable_prefix_cache) {
            st = ssd_.init(cfg_.ssd_cache_dir, build_fp_,
                           cfg_.ssd_cache_max_bytes, cfg_.ssd_io_threads);
            if (!st.ok()) return st;

            // Pre-warm AlignedBuffer freelist and pre-fault first 64 physical pages across all 8 full-visit planes
            AlignedBuffer::prewarm(geom_.global_page_bytes, 8);

            if (full_pool_slab_.host_ptr != nullptr) {
                auto* base = static_cast<uint8_t*>(full_pool_slab_.host_ptr);
                const uint32_t warm_pages = std::min<uint32_t>(total_pages_, 64u);
                const uint64_t ptoks = geom_.page_tokens;
                const uint64_t npages = total_pages_;
                const uint64_t visit_pool_bytes = npages * ptoks * geom_.visit_token_bytes;
                const uint64_t plane_tok_bytes[4] = {
                    geom_.k_data_tok_bytes,
                    geom_.v_data_tok_bytes,
                    geom_.k_scale_tok_bytes,
                    geom_.v_scale_tok_bytes,
                };
                for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
                    uint64_t plane_base = static_cast<uint64_t>(fv) * visit_pool_bytes;
                    for (int p = 0; p < 4; ++p) {
                        uint64_t chunk_bytes = ptoks * plane_tok_bytes[p];
                        if (chunk_bytes == 0) continue;
                        uint64_t plane_warm = static_cast<uint64_t>(warm_pages) * chunk_bytes;
                        for (uint64_t off = 0; off < plane_warm; off += kSsdFileAlign) {
                            base[plane_base + off] = 0;
                        }
                        plane_base += npages * chunk_bytes;
                    }
                }
            }
        }
        return Status::Ok();
    }

    Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) override {
        if (out_slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: out_slot is null");
        }
        std::lock_guard<std::mutex> lock(mu_);

        auto it = seq_to_slot_.find(seq_id);
        if (it != seq_to_slot_.end()) {
            *out_slot = &slots_[it->second].state;
            return Status::Ok();
        }

        SlotInternal* chosen = nullptr;
        for (auto& s : slots_) {
            if (!s.in_use) {
                chosen = &s;
                break;
            }
        }
        if (chosen == nullptr) {
            return Status::Err(ErrorCode::Busy, "No free KV sequence slots available");
        }

        Status st = ensure_slot_buffers_allocated_locked(*chosen);
        if (!st.ok()) return st;

        chosen->in_use              = true;
        chosen->open_verify_active  = false;
        chosen->open_base_len       = 0;
        chosen->open_candidate_rows = 0;
        chosen->state.seq_id        = seq_id;
        chosen->state.seq_len       = 0;
        chosen->state.snapshot_len  = 0;
        chosen->state.kv_dtype      = cfg_.kv_dtype;
        chosen->state.full_page_ids.clear();
        chosen->pinned_page_hashes.clear();

        if (chosen->state.full_page_table_gpu.host_ptr != nullptr) {
            std::memset(chosen->state.full_page_table_gpu.host_ptr, 0xFF,
                        static_cast<size_t>(chosen->state.full_page_table_gpu.size));
        }

        seq_to_slot_[seq_id] = chosen->slot_index;
        *out_slot = &chosen->state;
        return Status::Ok();
    }

    void release_slot(uint32_t seq_id) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return;

        SlotInternal& s = slots_[it->second];
        release_slot_pages_locked(s);
        s.in_use              = false;
        s.open_verify_active  = false;
        s.open_base_len       = 0;
        s.open_candidate_rows = 0;
        s.state.seq_id        = 0;
        s.state.seq_len       = 0;
        s.state.snapshot_len  = 0;
        seq_to_slot_.erase(it);
    }

    Status ensure_capacity(SequenceKVState& slot, uint32_t target_len) override {
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow,
                               "ensure_capacity: target_len exceeds max_model_len");
        }
        std::unique_lock<std::mutex> lock(mu_);
        uint32_t needed_pages = (target_len + geom_.page_tokens - 1u) / geom_.page_tokens;

        // Copy-On-Write (COW) any shared tail page that will be written at or after slot.seq_len
        if (!slot.full_page_ids.empty()) {
            uint32_t active_write_page = slot.seq_len / geom_.page_tokens;
            if (active_write_page < slot.full_page_ids.size()) {
                for (size_t idx = active_write_page; idx < slot.full_page_ids.size(); ++idx) {
                    int32_t pid = slot.full_page_ids[idx];
                    if (pid >= 0 && static_cast<size_t>(pid) < pages_.size() &&
                        pages_[pid].ref_count > 1) {
                        int32_t cow_pid = -1;
                        Status st = alloc_physical_page_locked(&cow_pid);
                        if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                            lock.unlock();
                            ssd_.flush_pending();
                            lock.lock();
                            pid = slot.full_page_ids[idx];
                            if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() ||
                                pages_[pid].ref_count <= 1) {
                                continue;
                            }
                            st = alloc_physical_page_locked(&cow_pid);
                        }
                        if (!st.ok()) return st;

                        copy_physical_page_locked(pid, cow_pid);
                        decrement_page_ref_locked(pid);
                        slot.full_page_ids[idx] = cow_pid;
                    }
                }
            }
        }

        while (slot.full_page_ids.size() < needed_pages) {
            int32_t pid = -1;
            Status st = alloc_physical_page_locked(&pid);
            if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                lock.unlock();
                ssd_.flush_pending();
                lock.lock();
                st = alloc_physical_page_locked(&pid);
            }
            if (!st.ok()) return st;
            slot.full_page_ids.push_back(pid);
        }

        // Ensure DSpark Layer 1 (UNBOUNDED linear full attention) has capacity for target_len + kRingMargin
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr && s_int->dspark_l1_cap > 0 && (target_len + kRingMargin) > s_int->dspark_l1_cap) {
            Status dst = grow_dspark_l1_locked(*s_int, target_len + kRingMargin);
            if (!dst.ok()) return dst;
        }

        sync_page_table_to_gpu_locked(slot);
        return Status::Ok();
    }

    Status lookup_and_restore(SequenceKVState& slot,
                              MetalCommandStream& stream,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              PrefixMatch* out_match) override {
        if (out_match == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: out_match is null");
        }
        *out_match = PrefixMatch{};

        if (!cfg_.enable_prefix_cache || token_ids == nullptr || num_tokens <= kMinPrefillPassRows) {
            return Status::Ok();
        }

        RadixLookupResult r = radix_.lookup(token_ids, num_tokens,
                                            ssd_.is_enabled() ? &ssd_ : nullptr,
                                            cfg_.enable_ring_snapshots);
        if (r.effective_resume == 0) {
            return Status::Ok();
        }

        uint32_t pages_to_restore = std::min<uint32_t>(
            r.matched_full_pages,
            (r.effective_resume + geom_.page_tokens - 1u) / geom_.page_tokens);

        std::vector<int32_t>       restored_page_ids(pages_to_restore, -1);
        std::vector<Hash256>       ssd_hashes_to_load;
        std::vector<size_t>        ssd_page_indices;

        {
            std::unique_lock<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            if (s_int != nullptr) {
                release_slot_pages_locked(*s_int);
            }

            for (uint32_t i = 0; i < pages_to_restore; ++i) {
                int32_t ram_pid = (i < r.ram_page_ids.size()) ? r.ram_page_ids[i] : -1;
                if (ram_pid >= 0 && static_cast<size_t>(ram_pid) < pages_.size() &&
                    pages_[ram_pid].in_radix && pages_[ram_pid].radix_hash == r.page_hashes[i]) {
                    pages_[ram_pid].ref_count += 1;
                    radix_.add_page_ref(r.page_hashes[i]);
                    if (s_int != nullptr) {
                        s_int->pinned_page_hashes.push_back(r.page_hashes[i]);
                    }
                    restored_page_ids[i] = ram_pid;
                    out_match->from_ram  = true;
                } else {
                    int32_t new_pid = -1;
                    Status st = alloc_physical_page_locked(&new_pid);
                    if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                        lock.unlock();
                        ssd_.flush_pending();
                        lock.lock();
                        st = alloc_physical_page_locked(&new_pid);
                    }
                    if (!st.ok()) return st;
                    restored_page_ids[i] = new_pid;

                    ssd_hashes_to_load.push_back(r.page_hashes[i]);
                    ssd_page_indices.push_back(i);
                    out_match->from_ssd = true;
                }
            }
        }

        if (!ssd_hashes_to_load.empty()) {
            const size_t n_ssd = ssd_page_indices.size();
            const size_t num_runners = std::min<size_t>(8, n_ssd);
            std::vector<AlignedBuffer> runner_bufs(num_runners);
            for (size_t r_idx = 0; r_idx < num_runners; ++r_idx) {
                Status st = AlignedBuffer::allocate(geom_.global_page_bytes, &runner_bufs[r_idx]);
                if (!st.ok()) return st;
            }

            auto t_batch0 = std::chrono::steady_clock::now();
            std::vector<Status> statuses(n_ssd);
            std::atomic<size_t> next_k{0};
            std::atomic<uint64_t> bytes_acc{0};
            std::mutex sc_mu;
            std::condition_variable sc_cv;

            auto run_read_and_scatter = [&](size_t runner_id) {
                uint8_t* stage_ptr = runner_bufs[runner_id].ptr;
                while (true) {
                    size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                    if (k >= n_ssd) break;
                    uint64_t b = 0;
                    Status st = ssd_.read_global_page(
                        ssd_hashes_to_load[k],
                        geom_.page_tokens,
                        cfg_.kv_dtype,
                        stage_ptr,
                        geom_.global_page_bytes,
                        &b,
                        nullptr);
                    statuses[k] = st;
                    if (st.ok()) {
                        bytes_acc.fetch_add(b, std::memory_order_relaxed);
                        size_t idx  = ssd_page_indices[k];
                        int32_t pid = restored_page_ids[idx];
                        scatter_contiguous_to_physical_page_locked(stage_ptr, pid);
                    }
                }
            };

            size_t active = num_runners;
            for (size_t h = 1; h < num_runners; ++h) {
                ssd_.enqueue_priority_read([&, h]() {
                    run_read_and_scatter(h);
                    std::lock_guard<std::mutex> lk(sc_mu);
                    if (--active == 0) sc_cv.notify_all();
                });
            }
            run_read_and_scatter(0);
            {
                std::unique_lock<std::mutex> lk(sc_mu);
                --active;
                sc_cv.wait(lk, [&]() { return active == 0; });
            }

            auto t_batch1 = std::chrono::steady_clock::now();
            double load_ms = std::chrono::duration<double, std::milli>(t_batch1 - t_batch0).count();

            for (size_t k = 0; k < n_ssd; ++k) {
                if (!statuses[k].ok()) {
                    std::lock_guard<std::mutex> lock(mu_);
                    SlotInternal* s_int = find_slot_locked(slot.seq_id);
                    if (s_int != nullptr) release_slot_pages_locked(*s_int);
                    *out_match = PrefixMatch{};
                    return Status::Ok();
                }
            }

            out_match->ssd_read_bytes += bytes_acc.load(std::memory_order_relaxed);
            out_match->ssd_load_ms    += load_ms;

            // Ensure RadixPrefixTree has PageNode entries hydrated in RAM across fresh Engine restarts
            radix_.insert_pages(token_ids, pages_to_restore, restored_page_ids.data(), /*on_ssd=*/true);

            std::lock_guard<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            for (size_t k = 0; k < ssd_page_indices.size(); ++k) {
                size_t idx  = ssd_page_indices[k];
                int32_t pid = restored_page_ids[idx];
                pages_[pid].in_radix   = true;
                pages_[pid].radix_hash = ssd_hashes_to_load[k];
                radix_.mark_page_in_ram(ssd_hashes_to_load[k], pid);
                radix_.add_page_ref(ssd_hashes_to_load[k]);
                if (s_int != nullptr) {
                    s_int->pinned_page_hashes.push_back(ssd_hashes_to_load[k]);
                }
            }
        }

        std::shared_ptr<LeafRingSnapshotData> snap_ptr;
        if (r.has_leaf_snapshot) {
            if (r.leaf_in_ram) {
                snap_ptr = radix_.get_ram_leaf_snapshot(r.leaf_entry_hash);
                if (snap_ptr != nullptr) {
                    out_match->from_ram = true;
                }
            }
            if (snap_ptr == nullptr && r.leaf_on_ssd && ssd_.is_enabled()) {
                auto loaded = std::make_shared<LeafRingSnapshotData>();
                uint64_t tail_bytes = 0;
                double   tail_ms    = 0.0;
                Status st = ssd_.read_leaf_tail(r.leaf_entry_hash, cfg_.kv_dtype,
                                                loaded.get(), &tail_bytes, &tail_ms);
                if (st.ok()) {
                    snap_ptr = loaded;
                    out_match->from_ssd        = true;
                    out_match->ssd_read_bytes += tail_bytes;
                    out_match->ssd_load_ms    += tail_ms;
                    radix_.insert_leaf_snapshot(token_ids, r.snapshot_len, snap_ptr, true);
                } else if (cfg_.enable_ring_snapshots) {
                    std::lock_guard<std::mutex> lock(mu_);
                    SlotInternal* s_int = find_slot_locked(slot.seq_id);
                    if (s_int != nullptr) release_slot_pages_locked(*s_int);
                    *out_match = PrefixMatch{};
                    return Status::Ok();
                }
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            slot.full_page_ids = restored_page_ids;
        }
        slot.seq_len = r.effective_resume;
        Status cap_st = ensure_capacity(slot, r.effective_resume);
        if (!cap_st.ok()) return cap_st;

        if (snap_ptr != nullptr) {
            Status st = restore_leaf_ring_snapshot(slot, geom_, stream, *snap_ptr, r.effective_resume);
            if (!st.ok()) return st;
            slot.snapshot_len            = snap_ptr->prompt_len;
            out_match->has_leaf_snapshot = true;
            out_match->has_dspark_state  = snap_ptr->has_dspark_state;
        }

        out_match->matched_tokens        = r.effective_resume;
        out_match->raw_matched           = r.raw_matched_tokens;
        out_match->matched_full_page_ids = slot.full_page_ids;
        return Status::Ok();
    }

    Status capture_prompt_snapshot(SequenceKVState& slot,
                                   MetalCommandStream& stream,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len) override {
        if (token_ids == nullptr || prompt_len == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: empty prompt");
        }
        if (!cfg_.enable_prefix_cache) {
            return Status::Ok();
        }

        uint32_t full_pages = prompt_len / geom_.page_tokens;
        std::vector<Hash256> page_hashes;
        std::vector<int32_t> page_ids_snapshot;
        bool all_already_in_radix = true;
        uint32_t active_slots_now = 1;

        {
            std::lock_guard<std::mutex> lock(mu_);
            active_slots_now = static_cast<uint32_t>(seq_to_slot_.size());
            if (slot.full_page_ids.size() < full_pages) {
                full_pages = static_cast<uint32_t>(slot.full_page_ids.size());
            }
            page_ids_snapshot.assign(slot.full_page_ids.begin(),
                                     slot.full_page_ids.begin() + full_pages);
            for (uint32_t i = 0; i < full_pages; ++i) {
                int32_t pid = page_ids_snapshot[i];
                if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() || !pages_[pid].in_radix) {
                    all_already_in_radix = false;
                    break;
                }
            }
        }

        // During high-concurrency batching bursts (c >= 4 active sequences), skip synchronous
        // 197 MiB per-slot LeafRingSnapshot CPU copies and L2 SSD staging that would thrash the
        // 512 MiB (2-entry) L1 snapshot cap and stall TTFT by ~250-300 ms across 16 slots.
        // Also skip radix_.insert_pages when ring snapshots are enabled so zero unmatchable
        // orphan pages are inserted into radix_ without a corresponding leaf snapshot.
        const bool high_concurrency_burst = (active_slots_now >= 4u);
        if (high_concurrency_burst && cfg_.enable_ring_snapshots) {
            return Status::Ok();
        }
        const bool skip_redundant_tail =
            (slot.snapshot_len > 0 && prompt_len >= slot.snapshot_len &&
             (prompt_len - slot.snapshot_len) < kMinPrefillPassRows);

        std::shared_ptr<LeafRingSnapshotData> snap;
        if (cfg_.enable_ring_snapshots && !skip_redundant_tail) {
            if (v010_snap_opt_enabled()) {
                // Pre-evict LRU RAM snapshots BEFORE allocating the new snapshot's AlignedBuffer
                // so evicted pre-faulted buffers immediately return to the free-list pool!
                const uint64_t expected_bytes = compute_leaf_ring_snapshot_bytes(slot, geom_, prompt_len);
                const uint64_t bucket_bytes   = AlignedBuffer::bucket_capacity(expected_bytes);
                radix_.evict_ram_snapshots_for_incoming(bucket_bytes);
            }
            snap = std::make_shared<LeafRingSnapshotData>();
            Status st = capture_leaf_ring_snapshot(slot, geom_, stream, token_ids,
                                                   prompt_len, build_fp_, snap.get());
            if (!st.ok()) return st;

            slot.snapshot_len = prompt_len;
            radix_.insert_leaf_snapshot(token_ids, prompt_len, snap, false);
        }

        if (full_pages > 0 && !all_already_in_radix) {
            radix_.insert_pages(token_ids, full_pages, page_ids_snapshot.data(),
                                false, &page_hashes);
            {
                std::lock_guard<std::mutex> lock(mu_);
                SlotInternal* s_int = find_slot_locked(slot.seq_id);
                for (uint32_t i = 0; i < full_pages; ++i) {
                    int32_t pid = page_ids_snapshot[i];
                    if (pid >= 0 && static_cast<size_t>(pid) < pages_.size()) {
                        if (!pages_[pid].in_radix) {
                            pages_[pid].in_radix   = true;
                            pages_[pid].radix_hash = page_hashes[i];
                            radix_.add_page_ref(page_hashes[i]);
                            if (s_int != nullptr) {
                                s_int->pinned_page_hashes.push_back(page_hashes[i]);
                            }
                        }
                    }
                }
            }

            if (ssd_.is_enabled() && !high_concurrency_burst) {
                const uint32_t ptoks  = geom_.page_tokens;
                const KVDtype  dt     = cfg_.kv_dtype;
                const uint64_t pbytes = geom_.global_page_bytes;
                for (uint32_t i = 0; i < full_pages; ++i) {
                    Hash256 ph = page_hashes[i];
                    if (ssd_.has_global_page(ph)) {
                        radix_.mark_page_on_ssd(ph);
                    } else if (ssd_.try_claim_async_write(ph)) {
                        int32_t pid = page_ids_snapshot[i];
                        bool pinned = false;
                        {
                            std::lock_guard<std::mutex> lock(mu_);
                            if (pid >= 0 && static_cast<size_t>(pid) < pages_.size() &&
                                full_pool_slab_.host_ptr != nullptr) {
                                pages_[pid].ref_count += 1;
                                radix_.add_page_ref(ph);
                                pinned = true;
                            }
                        }
                        if (pinned) {
                            if (!ssd_.try_enqueue_async_write(pbytes, [this, ph, pid, ptoks, dt, pbytes]() {
                                    AlignedBuffer page_copy;
                                    Status alloc_st = AlignedBuffer::allocate(pbytes, &page_copy);
                                    if (alloc_st.ok()) {
                                        gather_physical_page_to_contiguous_locked(pid, page_copy.ptr);
                                    }
                                    {
                                        std::lock_guard<std::mutex> lock(mu_);
                                        radix_.release_page_ref(ph);
                                        decrement_page_ref_locked(pid);
                                    }
                                    if (alloc_st.ok() &&
                                        ssd_.write_global_page(ph, ptoks, dt, page_copy.ptr, pbytes).ok()) {
                                        radix_.mark_page_on_ssd(ph);
                                    } else {
                                        ssd_.release_async_write_claim(ph);
                                    }
                                })) {
                                {
                                    std::lock_guard<std::mutex> lock(mu_);
                                    radix_.release_page_ref(ph);
                                    decrement_page_ref_locked(pid);
                                }
                                ssd_.release_async_write_claim(ph);
                            }
                        } else {
                            ssd_.release_async_write_claim(ph);
                        }
                    }
                }
            }
        }

        if (snap != nullptr && ssd_.is_enabled() && !high_concurrency_burst) {
            Hash256 eh = snap->entry_hash;
            if (ssd_.has_leaf_tail(eh)) {
                radix_.mark_leaf_on_ssd(eh);
            } else if (ssd_.try_claim_async_write(eh)) {
                uint64_t snap_bytes = snap->payload.size;
                if (!ssd_.try_enqueue_async_write(snap_bytes, [this, snap, eh]() {
                        if (ssd_.write_leaf_tail(*snap).ok()) {
                            radix_.mark_leaf_on_ssd(eh);
                        } else {
                            ssd_.release_async_write_claim(eh);
                        }
                    })) {
                    ssd_.release_async_write_claim(eh);
                }
            }
        }

        return Status::Ok();
    }

    Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) override {
        if (candidate_rows == 0 || candidate_rows > kRingMargin) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "open_verify: candidate_rows must be in [1, kRingMargin(16)]");
        }
        uint32_t target_len = slot.seq_len + candidate_rows;
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow,
                               "open_verify: seq_len + candidate_rows exceeds max_model_len");
        }

        Status st = ensure_capacity(slot, target_len);
        if (!st.ok()) return st;

        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = true;
            s_int->open_base_len       = slot.seq_len;
            s_int->open_candidate_rows = candidate_rows;
        }
        return Status::Ok();
    }

    void commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr && s_int->open_verify_active) {
            uint32_t delta = std::min(accepted_plus_bonus, s_int->open_candidate_rows);
            slot.seq_len               = s_int->open_base_len + delta;
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        } else {
            slot.seq_len += accepted_plus_bonus;
        }
    }

    void truncate(SequenceKVState& slot, uint32_t new_len) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        }
        if (new_len < slot.seq_len) {
            slot.seq_len = new_len;
            uint32_t keep_pages = (new_len + geom_.page_tokens - 1u) / geom_.page_tokens;
            while (slot.full_page_ids.size() > keep_pages) {
                int32_t pid = slot.full_page_ids.back();
                slot.full_page_ids.pop_back();
                decrement_page_ref_locked(pid);
            }
            sync_page_table_to_gpu_locked(slot);
        }
    }

    uint32_t pages_used() const noexcept override {
        return pages_used_.load(std::memory_order_relaxed);
    }

    uint32_t pages_total() const noexcept override {
        return total_pages_;
    }

    uint64_t ssd_hits_total() const noexcept override {
        return ssd_.hits_total();
    }

    uint64_t ssd_read_bytes_total() const noexcept override {
        return ssd_.read_bytes_total();
    }

    double ssd_read_seconds_total() const noexcept override {
        return ssd_.read_seconds_total();
    }

    SsdStore& ssd_store() noexcept { return ssd_; }
    RadixPrefixTree& radix_tree() noexcept { return radix_; }
    const KVPoolGeometry& geometry() const noexcept { return geom_; }
    const MetalBuffer& full_pool_slab() const noexcept { return full_pool_slab_; }

private:
    SlotInternal* find_slot_locked(uint32_t seq_id) noexcept {
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return nullptr;
        return &slots_[it->second];
    }

    Status ensure_slot_buffers_allocated_locked(SlotInternal& s) {
        if (s.buffers_allocated) return Status::Ok();

        uint64_t page_table_bytes = align_up(static_cast<uint64_t>(max_pages_per_seq_) * sizeof(int32_t), 128ULL);
        Status st = device_.alloc_shared(page_table_bytes, 128ULL, &s.page_table_buf);
        if (!st.ok()) return st;

        st = device_.alloc_shared(geom_.full_hot_bf16_bytes, 128ULL, &s.hot_bf16_buf);
        if (!st.ok()) return st;

        st = device_.alloc_shared(geom_.swa_rings_bytes, 128ULL, &s.swa_rings_buf);
        if (!st.ok()) return st;

        st = device_.alloc_shared(geom_.conv_rings_bytes, 128ULL, &s.conv_rings_buf);
        if (!st.ok()) return st;

        const char* dflash_env = std::getenv("DYNAMO_DFLASH_MODE");
        const char* dflash_dir = std::getenv("DYNAMO_DFLASH_DIR");
        const bool explicit_off = (dflash_env != nullptr) &&
            (std::strcmp(dflash_env, "0") == 0 || std::strcmp(dflash_env, "off") == 0);
        const bool is_dflash = (dflash_env != nullptr && !explicit_off) ||
            (dflash_env == nullptr && dflash_dir != nullptr && dflash_dir[0] != '\0');
        const bool need_dspark = !is_dflash &&
                                 (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
        if (need_dspark) {
            uint32_t init_l1_cap = std::min<uint32_t>(cfg_.max_model_len, 4096u) + kRingMargin;
            uint64_t dspark_kv_bytes = (2ULL * geom_.swa_ring_cap + init_l1_cap) * (2ULL * kKVDim * sizeof(uint16_t));
            st = device_.alloc_shared(dspark_kv_bytes, 128ULL, &s.dspark_kv_buf);
            if (!st.ok()) return st;
            s.dspark_l1_cap = init_l1_cap;

            st = device_.alloc_shared(geom_.dspark_f_rnn_bytes, 128ULL, &s.dspark_frnn_buf);
            if (!st.ok()) return st;
        } else {
            s.dspark_l1_cap = 0;
        }

        // Pre-touch 1 byte per 16 KiB hardware page so restore_leaf_ring_snapshot never hits page-fault storms
        auto prefault_buf = [](const MetalBuffer& mb) noexcept {
            if (mb.host_ptr != nullptr && mb.size > 0) {
                auto* p = static_cast<uint8_t*>(mb.host_ptr);
                for (uint64_t off = 0; off < mb.size; off += kSsdFileAlign) {
                    p[off] = 0;
                }
            }
        };
        prefault_buf(s.hot_bf16_buf);
        prefault_buf(s.swa_rings_buf);
        prefault_buf(s.conv_rings_buf);

        s.state.full_page_table_gpu = s.page_table_buf.view();
        s.state.full_hot_bf16       = s.hot_bf16_buf.view();
        s.state.swa_kv_rings        = s.swa_rings_buf.view();
        s.state.swa_ring_snapshot   = BufferView{};
        s.state.conv_rings          = s.conv_rings_buf.view();
        s.state.dspark_kv_rings     = s.dspark_kv_buf.valid() ? s.dspark_kv_buf.view() : BufferView{};
        s.state.dspark_f_rnn_ring   = s.dspark_frnn_buf.valid() ? s.dspark_frnn_buf.view() : BufferView{};
        s.buffers_allocated         = true;
        return Status::Ok();
    }

    Status grow_dspark_l1_locked(SlotInternal& s, uint32_t required_l1_cap) {
        uint32_t max_cap = cfg_.max_model_len + kRingMargin;
        uint32_t new_cap = std::max(required_l1_cap, s.dspark_l1_cap * 2u);
        new_cap = std::min(new_cap, std::max(required_l1_cap, max_cap));

        constexpr uint64_t kRowBytes = kKVDim * sizeof(uint16_t); // 2048 B
        const uint64_t l0_l2_bytes = 4ULL * geom_.swa_ring_cap * kRowBytes; // L0 K,V + L2 K,V (8,519,680 B)
        const uint64_t new_total   = l0_l2_bytes + 2ULL * new_cap * kRowBytes;

        MetalBuffer new_buf;
        Status st = device_.alloc_shared(new_total, 128ULL, &new_buf);
        if (!st.ok()) return st;

        if (s.dspark_kv_buf.host_ptr != nullptr && new_buf.host_ptr != nullptr) {
            const auto* src = static_cast<const uint8_t*>(s.dspark_kv_buf.host_ptr);
            auto*       dst = static_cast<uint8_t*>(new_buf.host_ptr);
            // Copy L0 K,V and L2 K,V rings verbatim
            std::memcpy(dst, src, static_cast<size_t>(l0_l2_bytes));
            // Copy active L1 K and L1 V linear rows [0 .. old_cap)
            uint64_t copy_rows = std::min<uint64_t>(s.state.seq_len, s.dspark_l1_cap);
            if (copy_rows > 0) {
                std::memcpy(dst + l0_l2_bytes,
                            src + l0_l2_bytes,
                            static_cast<size_t>(copy_rows * kRowBytes));
                std::memcpy(dst + l0_l2_bytes + static_cast<uint64_t>(new_cap) * kRowBytes,
                            src + l0_l2_bytes + static_cast<uint64_t>(s.dspark_l1_cap) * kRowBytes,
                            static_cast<size_t>(copy_rows * kRowBytes));
            }
        }

        s.dspark_kv_buf           = std::move(new_buf);
        s.dspark_l1_cap           = new_cap;
        s.state.dspark_kv_rings   = s.dspark_kv_buf.view();
        return Status::Ok();
    }

    Status alloc_physical_page_locked(int32_t* out_pid) {
        int32_t pid = -1;
        if (!free_pages_.empty()) {
            pid = free_pages_.back();
            free_pages_.pop_back();
        } else {
            Hash256 evict_hash{};
            int32_t evict_pid = -1;
            if (radix_.select_evictable_ram_page(&evict_hash, &evict_pid) &&
                evict_pid >= 0 && static_cast<size_t>(evict_pid) < pages_.size() &&
                pages_[evict_pid].ref_count == 0) {
                radix_.mark_page_evicted_from_ram(evict_hash);
                pages_[evict_pid].in_radix = false;
                pid = evict_pid;
            }
        }

        if (pid < 0) {
            return Status::Err(ErrorCode::OutOfMemory, "KV global page pool exhausted");
        }

        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count == 0 && !pg.in_radix) {
            pages_used_.fetch_add(1, std::memory_order_relaxed);
        }
        pg.ref_count = 1;
        pg.in_radix  = false;
        *out_pid     = pid;
        return Status::Ok();
    }

    void decrement_page_ref_locked(int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= pages_.size()) return;
        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count > 0) {
            pg.ref_count -= 1;
            if (pg.ref_count == 0 && !pg.in_radix) {
                free_pages_.push_back(pid);
                pages_used_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }

    void release_slot_pages_locked(SlotInternal& s) noexcept {
        for (const auto& h : s.pinned_page_hashes) {
            radix_.release_page_ref(h);
        }
        s.pinned_page_hashes.clear();

        for (int32_t pid : s.state.full_page_ids) {
            decrement_page_ref_locked(pid);
        }
        s.state.full_page_ids.clear();
    }

    void sync_page_table_to_gpu_locked(SequenceKVState& slot) noexcept {
        if (slot.full_page_table_gpu.host_ptr == nullptr) return;
        auto* dst = static_cast<int32_t*>(slot.full_page_table_gpu.host_ptr);
        uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(slot.full_page_ids.size()),
                                            max_pages_per_seq_);
        if (count > 0) {
            std::memcpy(dst, slot.full_page_ids.data(), count * sizeof(int32_t));
        }
    }

    // Gather physical page `pid` across the 8 full visits of `full_pool_slab_` into contiguous `dst`
    void gather_physical_page_to_contiguous_locked(int32_t pid, uint8_t* dst) const noexcept {
        if (full_pool_slab_.host_ptr == nullptr || dst == nullptr) return;
        const auto* base = static_cast<const uint8_t*>(full_pool_slab_.host_ptr);
        const uint64_t ptoks = geom_.page_tokens;
        const uint64_t npages = total_pages_;
        const uint64_t visit_pool_bytes = npages * ptoks * geom_.visit_token_bytes;

        const uint64_t plane_tok_bytes[4] = {
            geom_.k_data_tok_bytes,
            geom_.v_data_tok_bytes,
            geom_.k_scale_tok_bytes,
            geom_.v_scale_tok_bytes,
        };

        uint64_t dst_off = 0;
        for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
            uint64_t plane_base = static_cast<uint64_t>(fv) * visit_pool_bytes;
            for (int p = 0; p < 4; ++p) {
                uint64_t chunk_bytes = ptoks * plane_tok_bytes[p];
                if (chunk_bytes == 0) continue;
                uint64_t src_off = plane_base + static_cast<uint64_t>(pid) * chunk_bytes;
                std::memcpy(dst + dst_off, base + src_off, static_cast<size_t>(chunk_bytes));
                dst_off += chunk_bytes;
                plane_base += npages * chunk_bytes;
            }
        }
    }

    // Scatter contiguous `.ips` page buffer `src` into physical page `pid` across the 8 full visits
    void scatter_contiguous_to_physical_page_locked(const uint8_t* src, int32_t pid) noexcept {
        if (full_pool_slab_.host_ptr == nullptr || src == nullptr) return;
        auto* base = static_cast<uint8_t*>(full_pool_slab_.host_ptr);
        const uint64_t ptoks = geom_.page_tokens;
        const uint64_t npages = total_pages_;
        const uint64_t visit_pool_bytes = npages * ptoks * geom_.visit_token_bytes;

        const uint64_t plane_tok_bytes[4] = {
            geom_.k_data_tok_bytes,
            geom_.v_data_tok_bytes,
            geom_.k_scale_tok_bytes,
            geom_.v_scale_tok_bytes,
        };

        uint64_t src_off = 0;
        for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
            uint64_t plane_base = static_cast<uint64_t>(fv) * visit_pool_bytes;
            for (int p = 0; p < 4; ++p) {
                uint64_t chunk_bytes = ptoks * plane_tok_bytes[p];
                if (chunk_bytes == 0) continue;
                uint64_t dst_off = plane_base + static_cast<uint64_t>(pid) * chunk_bytes;
                std::memcpy(base + dst_off, src + src_off, static_cast<size_t>(chunk_bytes));
                src_off += chunk_bytes;
                plane_base += npages * chunk_bytes;
            }
        }
    }

    // Copy physical page `src_pid` to `dst_pid` across the 8 full visits (for COW)
    void copy_physical_page_locked(int32_t src_pid, int32_t dst_pid) noexcept {
        if (full_pool_slab_.host_ptr == nullptr || src_pid == dst_pid) return;
        auto* base = static_cast<uint8_t*>(full_pool_slab_.host_ptr);
        const uint64_t ptoks = geom_.page_tokens;
        const uint64_t npages = total_pages_;
        const uint64_t visit_pool_bytes = npages * ptoks * geom_.visit_token_bytes;

        const uint64_t plane_tok_bytes[4] = {
            geom_.k_data_tok_bytes,
            geom_.v_data_tok_bytes,
            geom_.k_scale_tok_bytes,
            geom_.v_scale_tok_bytes,
        };

        for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
            uint64_t plane_base = static_cast<uint64_t>(fv) * visit_pool_bytes;
            for (int p = 0; p < 4; ++p) {
                uint64_t chunk_bytes = ptoks * plane_tok_bytes[p];
                if (chunk_bytes == 0) continue;
                uint64_t s_off = plane_base + static_cast<uint64_t>(src_pid) * chunk_bytes;
                uint64_t d_off = plane_base + static_cast<uint64_t>(dst_pid) * chunk_bytes;
                std::memcpy(base + d_off, base + s_off, static_cast<size_t>(chunk_bytes));
                plane_base += npages * chunk_bytes;
            }
        }
    }

    MetalDevice&       device_;
    EngineConfig       cfg_;
    Hash256            build_fp_{};
    KVPoolGeometry     geom_{};
    uint32_t           max_pages_per_seq_ = 256;
    uint32_t           total_pages_       = 0;
    MetalBuffer        full_pool_slab_;

    mutable std::mutex                      mu_;
    std::vector<SlotInternal>               slots_;
    std::unordered_map<uint32_t, uint32_t>  seq_to_slot_;
    std::vector<PhysicalPage>               pages_;
    std::vector<int32_t>                    free_pages_;
    std::atomic<uint32_t>                   pages_used_{0};

    RadixPrefixTree                         radix_;
    SsdStore                                ssd_;
};

void flush_kv_cache_async_writes(KVCacheManager& mgr) {
    static_cast<KVCacheManagerImpl&>(mgr).ssd_store().flush_async_writes();
}

} // namespace dynamo::cache

namespace dynamo {

Status KVCacheManager::create(MetalDevice& device,
                              const EngineConfig& cfg,
                              const Hash256& build_fp,
                              std::unique_ptr<KVCacheManager>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "KVCacheManager::create: out is null");
    }
    auto mgr = std::make_unique<cache::KVCacheManagerImpl>(device, cfg, build_fp);
    Status st = mgr->init();
    if (!st.ok()) return st;
    *out = std::move(mgr);
    return Status::Ok();
}

VisitKVViews get_visit_kv_views(const KVCacheManager& mgr,
                                const SequenceKVState& slot,
                                uint32_t visit_idx) {
    VisitKVViews v{};
    if (visit_idx >= kNumVisits) return v;

    const auto& impl = static_cast<const cache::KVCacheManagerImpl&>(mgr);
    const cache::KVPoolGeometry& g = impl.geometry();

    // 1. Conv rings per visit v in 0..47: 4 contiguous [19, C] BF16 buffers (252,928 B/visit)
    constexpr uint64_t kConvKBytes    = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvVBytes    = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvAttnBytes = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvMlpBytes  = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvVisitBytes = kConvKBytes + kConvVBytes + kConvAttnBytes + kConvMlpBytes;

    if (slot.conv_rings.valid()) {
        uint64_t conv_base = static_cast<uint64_t>(visit_idx) * kConvVisitBytes;
        v.conv_ring_k    = slot.conv_rings.slice(conv_base, kConvKBytes);
        v.conv_ring_v    = slot.conv_rings.slice(conv_base + kConvKBytes, kConvVBytes);
        v.conv_ring_attn = slot.conv_rings.slice(conv_base + kConvKBytes + kConvVBytes, kConvAttnBytes);
        v.conv_ring_mlp  = slot.conv_rings.slice(conv_base + kConvKBytes + kConvVBytes + kConvAttnBytes, kConvMlpBytes);
    }

    // 2. Full visit vs SWA local visit
    if (is_full_visit(visit_idx)) {
        uint32_t fv = full_visit_index(visit_idx);
        const MetalBuffer& slab = impl.full_pool_slab();
        if (slab.valid() && fv < kNumFullVisits) {
            uint64_t n_tok = static_cast<uint64_t>(impl.pages_total()) * g.page_tokens;
            uint64_t k_bytes  = n_tok * g.k_data_tok_bytes;
            uint64_t v_bytes  = n_tok * g.v_data_tok_bytes;
            uint64_t ks_bytes = n_tok * g.k_scale_tok_bytes;
            uint64_t vs_bytes = n_tok * g.v_scale_tok_bytes;
            uint64_t fv_base  = static_cast<uint64_t>(fv) * (k_bytes + v_bytes + ks_bytes + vs_bytes);

            v.kv_cache_k = slab.view(fv_base, k_bytes);
            v.kv_cache_v = slab.view(fv_base + k_bytes, v_bytes);
            if (ks_bytes > 0) {
                v.kv_scales_k = slab.view(fv_base + k_bytes + v_bytes, ks_bytes);
            }
            if (vs_bytes > 0) {
                v.kv_scales_v = slab.view(fv_base + k_bytes + v_bytes + ks_bytes, vs_bytes);
            }
        }
        if (slot.full_hot_bf16.valid() && fv < kNumFullVisits) {
            uint64_t hot_visit_bytes = static_cast<uint64_t>(kSinkAnchorTokens + kHotTailTokens) *
                                       (2ULL * kKVDim * sizeof(uint16_t));
            v.kv_hot_bf16 = slot.full_hot_bf16.slice(static_cast<uint64_t>(fv) * hot_visit_bytes, hot_visit_bytes);
        }
        v.page_table = slot.full_page_table_gpu;
    } else {
        uint32_t lv = local_visit_index(visit_idx);
        if (slot.swa_kv_rings.valid() && lv < kNumLocalVisits) {
            uint64_t cap      = g.swa_ring_cap;
            uint64_t k_bytes  = cap * g.k_data_tok_bytes;
            uint64_t v_bytes  = cap * g.v_data_tok_bytes;
            uint64_t ks_bytes = cap * g.k_scale_tok_bytes;
            uint64_t vs_bytes = cap * g.v_scale_tok_bytes;
            uint64_t lv_base  = static_cast<uint64_t>(lv) * (k_bytes + v_bytes + ks_bytes + vs_bytes);

            v.kv_cache_k = slot.swa_kv_rings.slice(lv_base, k_bytes);
            v.kv_cache_v = slot.swa_kv_rings.slice(lv_base + k_bytes, v_bytes);
            if (ks_bytes > 0) {
                v.kv_scales_k = slot.swa_kv_rings.slice(lv_base + k_bytes + v_bytes, ks_bytes);
            }
            if (vs_bytes > 0) {
                v.kv_scales_v = slot.swa_kv_rings.slice(lv_base + k_bytes + v_bytes + ks_bytes, vs_bytes);
            }
        }
    }

    return v;
}

DSparkKVViews get_dspark_kv_views(const SequenceKVState& slot) {
    DSparkKVViews dv{};
    constexpr uint64_t kRingCap       = kSlidingWindow + kRingMargin; // 1040 (for L0 & L2)
    constexpr uint64_t kRowBytes      = kKVDim * sizeof(uint16_t);    // 2048 B
    constexpr uint64_t kRingPlaneBytes = kRingCap * kRowBytes;        // 2,129,920 B
    constexpr uint64_t kL0L2TotalBytes = 4ULL * kRingPlaneBytes;      // 8,519,680 B

    dv.dspark_ring_cap = static_cast<uint32_t>(kRingCap);
    if (slot.dspark_kv_rings.valid() && slot.dspark_kv_rings.size >= kL0L2TotalBytes) {
        // Layer 0 (1040-row ring)
        dv.kv_k[0] = slot.dspark_kv_rings.slice(0, kRingPlaneBytes);
        dv.kv_v[0] = slot.dspark_kv_rings.slice(kRingPlaneBytes, kRingPlaneBytes);
        // Layer 2 (1040-row ring)
        dv.kv_k[2] = slot.dspark_kv_rings.slice(2ULL * kRingPlaneBytes, kRingPlaneBytes);
        dv.kv_v[2] = slot.dspark_kv_rings.slice(3ULL * kRingPlaneBytes, kRingPlaneBytes);
        // Layer 1 (UNBOUNDED linear full-attention buffer!)
        uint64_t rem_bytes = slot.dspark_kv_rings.size - kL0L2TotalBytes;
        uint32_t l1_cap    = static_cast<uint32_t>(rem_bytes / (2ULL * kRowBytes));
        uint64_t l1_plane  = static_cast<uint64_t>(l1_cap) * kRowBytes;
        dv.dspark_l1_cap   = l1_cap;
        if (l1_plane > 0) {
            dv.kv_k[1] = slot.dspark_kv_rings.slice(kL0L2TotalBytes, l1_plane);
            dv.kv_v[1] = slot.dspark_kv_rings.slice(kL0L2TotalBytes + l1_plane, l1_plane);
        }
    }
    dv.f_rnn_ring = slot.dspark_f_rnn_ring;
    return dv;
}

} // namespace dynamo

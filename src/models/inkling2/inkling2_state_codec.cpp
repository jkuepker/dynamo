// src/models/inkling2/inkling2_state_codec.cpp — Inkling2 per-slot ring state, KV views and the
// `RecurrentStateCodec` for canonicalized prompt-boundary leaf ring snapshots
// (40 SWA-1024 rings + 48x4 Short-Conv rings + DSpark ctx_kv/f_rnn + full_hot_bf16).
//
// M1 pure move of v0.18.0 `src/cache/ring_snapshot.cpp` + the ring parts of `src/cache/kv_pool.cpp`:
// every unroll/reroll, GCD fan-out (worker counts, QoS classes, thresholds) and rollback flag is unchanged.
// The only difference is the container: payload regions are now `RecurrentStateSnapshot` sections
// (SWA | CONV | DSPK | HOTB) at 16 KiB-aligned offsets instead of back-to-back regions; section bytes are
// byte-identical to the v0.18.0 regions.

#include "inkling2_state_codec.hpp"

#include "inkling2_config.hpp"

#include "cache/kv_pool_views.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace dynamo::inkling2 {

// The build fingerprint salts `kSnapshotLayoutVersion`; the codec reports `kStateCodecLayoutVersion`.
// They must move together so a layout bump always invalidates SSD leaf snapshots.
static_assert(kStateCodecLayoutVersion == kSnapshotLayoutVersion,
              "codec layout_version must equal the fingerprint-salted snapshot layout version");

namespace {

constexpr uint64_t align_16k(uint64_t v) noexcept {
    return (v + kSsdFileAlign - 1ULL) & ~(kSsdFileAlign - 1ULL);
}

// v0.18.0 `cache::v010_snap_opt_enabled()` (rollback `DYNAMO_NO_V010_SNAP_OPT=1`), identical semantics.
bool v010_snap_opt_enabled() noexcept {
    static const bool kDisabled = []() -> bool {
        const char* e = std::getenv("DYNAMO_NO_V010_SNAP_OPT");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return !kDisabled;
}

// Helper to unroll a 2D ring `[ring_cap, row_bytes]` at `prompt_len` (taking `active_rows <= ring_cap`
// ending at `prompt_len - 1`) into a canonical chronological array `[active_rows, row_bytes]`
// where row `r` corresponds to absolute token position `(prompt_len - active_rows) + r`.
void unroll_ring_2d(const uint8_t* src_ring,
                    uint32_t ring_cap,
                    uint32_t prompt_len,
                    uint32_t active_rows,
                    uint64_t row_bytes,
                    uint8_t* dst_canonical) noexcept {
    if (active_rows == 0 || row_bytes == 0 || ring_cap == 0) return;
    uint32_t start_pos  = prompt_len - active_rows;
    uint32_t src_idx    = start_pos % ring_cap;
    uint32_t first_rows = std::min(active_rows, ring_cap - src_idx);
    std::memcpy(dst_canonical,
                src_ring + static_cast<uint64_t>(src_idx) * row_bytes,
                static_cast<size_t>(static_cast<uint64_t>(first_rows) * row_bytes));
    uint32_t rem_rows = active_rows - first_rows;
    if (rem_rows > 0) {
        std::memcpy(dst_canonical + static_cast<uint64_t>(first_rows) * row_bytes,
                    src_ring,
                    static_cast<size_t>(static_cast<uint64_t>(rem_rows) * row_bytes));
    }
}

// Inverse of `unroll_ring_2d`: writes canonical chronological rows `[0 .. rows_to_restore - 1]`
// (starting at `start_pos = prompt_len - active_rows`) back into `[ring_cap, row_bytes]` at `pos % ring_cap`.
void reroll_ring_2d(const uint8_t* src_canonical,
                    uint32_t ring_cap,
                    uint32_t prompt_len,
                    uint32_t active_rows,
                    uint32_t rows_to_restore,
                    uint64_t row_bytes,
                    uint8_t* dst_ring) noexcept {
    if (active_rows == 0 || rows_to_restore == 0 || row_bytes == 0 || ring_cap == 0) return;
    uint32_t start_pos  = prompt_len - active_rows;
    uint32_t limit      = std::min(active_rows, rows_to_restore);
    uint32_t dst_idx    = start_pos % ring_cap;
    uint32_t first_rows = std::min(limit, ring_cap - dst_idx);
    std::memcpy(dst_ring + static_cast<uint64_t>(dst_idx) * row_bytes,
                src_canonical,
                static_cast<size_t>(static_cast<uint64_t>(first_rows) * row_bytes));
    uint32_t rem_rows = limit - first_rows;
    if (rem_rows > 0) {
        std::memcpy(dst_ring,
                    src_canonical + static_cast<uint64_t>(first_rows) * row_bytes,
                    static_cast<size_t>(static_cast<uint64_t>(rem_rows) * row_bytes));
    }
}

// Per-capture byte plan (v0.18.0 region sizes) + 16 KiB-aligned section offsets.
struct SnapshotPlan {
    uint32_t swa_rows          = 0;
    bool     has_dspark        = false;
    uint32_t dspark_local_rows = 0;
    uint32_t dspark_l1_rows    = 0;
    uint64_t swa_bytes         = 0;
    uint64_t conv_bytes        = 0;
    uint64_t dspark_bytes      = 0;
    uint64_t hot_bytes         = 0;
    uint64_t swa_off           = 0;
    uint64_t conv_off          = 0;
    uint64_t dspark_off        = 0;
    uint64_t hot_off           = 0;
    uint64_t total_bytes       = 0; // aligned end of the last section
};

SnapshotPlan plan_snapshot(const SequenceKVState& slot,
                           const InklingSlotState& rs,
                           const InklingRingGeometry& geom,
                           uint32_t prompt_len) noexcept {
    SnapshotPlan p{};
    if (prompt_len == 0) return p;
    p.swa_rows                = std::min<uint32_t>(prompt_len, geom.swa_ring_cap);
    const DSparkKVViews dv    = get_dspark_kv_views(slot);
    p.has_dspark              = rs.dspark_kv_rings.valid() && rs.dspark_f_rnn_ring.valid() && dv.dspark_l1_cap > 0;
    p.dspark_local_rows       = p.has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_ring_cap) : 0u;
    p.dspark_l1_rows          = p.has_dspark ? std::min<uint32_t>(prompt_len, dv.dspark_l1_cap) : 0u;

    p.swa_bytes    = static_cast<uint64_t>(kNumLocalVisits) * p.swa_rows * geom.visit_token_bytes;
    p.conv_bytes   = rs.conv_rings.valid() ? geom.conv_rings_bytes : 0ULL;
    p.dspark_bytes = p.has_dspark
        ? ((2ULL * p.dspark_local_rows + p.dspark_l1_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
           geom.dspark_f_rnn_bytes)
        : 0ULL;
    p.hot_bytes    = slot.full_hot_bf16.valid() ? geom.full_hot_bf16_bytes : 0ULL;

    p.swa_off     = 0;
    p.conv_off    = p.swa_off + align_16k(p.swa_bytes);
    p.dspark_off  = p.conv_off + align_16k(p.conv_bytes);
    p.hot_off     = p.dspark_off + align_16k(p.dspark_bytes);
    p.total_bytes = p.hot_off + align_16k(p.hot_bytes);
    return p;
}

const SnapshotSectionDesc* find_section(const RecurrentStateSnapshot& snap, uint32_t tag) noexcept {
    const uint32_t n = std::min<uint32_t>(snap.num_sections, kMaxSnapshotSections);
    for (uint32_t i = 0; i < n; ++i) {
        if (snap.sections[i].tag == tag) return &snap.sections[i];
    }
    return nullptr;
}

} // namespace

// ============================================================================
// Geometry, policy & views
// ============================================================================
InklingRingGeometry InklingRingGeometry::compute(KVDtype kv_dtype) noexcept {
    InklingRingGeometry g{};
    g.kv_dtype = kv_dtype;
    switch (kv_dtype) {
        case KVDtype::BF16:
            g.k_data_tok_bytes  = kKVDim * sizeof(uint16_t);            // 2048 B
            g.v_data_tok_bytes  = kKVDim * sizeof(uint16_t);            // 2048 B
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
        default:
            break;  // armature-only dtypes (FP8_E4M3 / FP4_E2M1_G16) are not supported by Inkling2
    }
    g.visit_token_bytes  = g.k_data_tok_bytes + g.v_data_tok_bytes + g.k_scale_tok_bytes + g.v_scale_tok_bytes;
    g.swa_rings_bytes     = static_cast<uint64_t>(kNumLocalVisits) * g.swa_ring_cap * g.visit_token_bytes;
    g.conv_rings_bytes    = static_cast<uint64_t>(kNumVisits) * g.conv_ring_rows * g.conv_row_elems * sizeof(uint16_t);
    g.dspark_f_rnn_bytes  = static_cast<uint64_t>(kDsparkFRnnRingLen) * kHiddenSize * sizeof(uint16_t);
    g.full_hot_bf16_bytes = static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
                            (2ULL * kKVDim * sizeof(uint16_t));
    return g;
}

KVGeometrySpec inkling_kv_geometry_spec() noexcept {
    KVGeometrySpec s{};
    s.num_full_layers      = kNumFullVisits;     // 8 paged full-attention planes (full *visits*)
    s.num_kv_heads         = kNumKVHeads;        // 8
    s.head_dim             = kHeadDim;           // 128
    s.sink_anchor_tokens   = kSinkAnchorTokens;  // 4
    s.hot_tail_tokens      = kHotTailTokens;     // 64
    s.index_key_dim        = 0;
    s.index_compress_ratio = 0;
    return s;
}

bool inkling_need_dspark_rings(const EngineConfig& cfg) noexcept {
    const char* dflash_env = std::getenv("DYNAMO_DFLASH_MODE");
    const char* dflash_dir = std::getenv("DYNAMO_DFLASH_DIR");
    const bool explicit_off = (dflash_env != nullptr) &&
        (std::strcmp(dflash_env, "0") == 0 || std::strcmp(dflash_env, "off") == 0);
    const bool is_dflash = (dflash_env != nullptr && !explicit_off) ||
        (dflash_env == nullptr && dflash_dir != nullptr && dflash_dir[0] != '\0');
    return !is_dflash && (cfg.spec.mode == SpecMode::DSpark || cfg.spec.mode == SpecMode::Cascade);
}

bool is_inkling_turn_boundary_token(int32_t token_id) noexcept {
    return token_id == kTokEndMessage || token_id == kTokEos ||
           token_id == kTokMsgUser || token_id == kTokMsgModel ||
           token_id == kTokMsgSystem || token_id == kTokMsgTool;
}

std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens) {
    std::vector<uint32_t> boundaries;
    if (token_ids == nullptr || num_tokens == 0) return boundaries;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        if (token_ids[i] == kTokEndMessage || token_ids[i] == kTokEos) {
            boundaries.push_back(i + 1u);
        }
    }
    return boundaries;
}

VisitKVViews get_visit_kv_views(const KVCacheManager& mgr,
                                const SequenceKVState& slot,
                                uint32_t visit_idx) {
    VisitKVViews v{};
    if (visit_idx >= kNumVisits) return v;

    const InklingSlotState* rs = slot_state(slot);

    // 1. Conv rings per visit v in 0..47: 4 contiguous [19, C] BF16 buffers (252,928 B/visit)
    constexpr uint64_t kConvKBytes    = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvVBytes    = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvAttnBytes = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvMlpBytes  = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvVisitBytes = kConvKBytes + kConvVBytes + kConvAttnBytes + kConvMlpBytes;

    if (rs != nullptr && rs->conv_rings.valid()) {
        uint64_t conv_base = static_cast<uint64_t>(visit_idx) * kConvVisitBytes;
        v.conv_ring_k    = rs->conv_rings.slice(conv_base, kConvKBytes);
        v.conv_ring_v    = rs->conv_rings.slice(conv_base + kConvKBytes, kConvVBytes);
        v.conv_ring_attn = rs->conv_rings.slice(conv_base + kConvKBytes + kConvVBytes, kConvAttnBytes);
        v.conv_ring_mlp  = rs->conv_rings.slice(conv_base + kConvKBytes + kConvVBytes + kConvAttnBytes, kConvMlpBytes);
    }

    // 2. Full visit vs SWA local visit
    if (is_full_visit(visit_idx)) {
        uint32_t fv = full_visit_index(visit_idx);
        if (fv < kNumFullVisits) {
            // Paged plane `fv` of the generic pool (v0.18.0 visit-major K|V|Ks|Vs slab slices).
            const FullLayerKVViews fl = get_full_layer_kv_views(mgr, slot, fv);
            v.kv_cache_k = fl.kv_cache_k;
            v.kv_cache_v = fl.kv_cache_v;
            if (fl.kv_scales_k.size > 0) {
                v.kv_scales_k = fl.kv_scales_k;
            }
            if (fl.kv_scales_v.size > 0) {
                v.kv_scales_v = fl.kv_scales_v;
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
        if (rs != nullptr && rs->swa_kv_rings.valid() && lv < kNumLocalVisits) {
            const InklingRingGeometry g = InklingRingGeometry::compute(rs->kv_dtype);
            uint64_t cap      = g.swa_ring_cap;
            uint64_t k_bytes  = cap * g.k_data_tok_bytes;
            uint64_t v_bytes  = cap * g.v_data_tok_bytes;
            uint64_t ks_bytes = cap * g.k_scale_tok_bytes;
            uint64_t vs_bytes = cap * g.v_scale_tok_bytes;
            uint64_t lv_base  = static_cast<uint64_t>(lv) * (k_bytes + v_bytes + ks_bytes + vs_bytes);

            v.kv_cache_k = rs->swa_kv_rings.slice(lv_base, k_bytes);
            v.kv_cache_v = rs->swa_kv_rings.slice(lv_base + k_bytes, v_bytes);
            if (ks_bytes > 0) {
                v.kv_scales_k = rs->swa_kv_rings.slice(lv_base + k_bytes + v_bytes, ks_bytes);
            }
            if (vs_bytes > 0) {
                v.kv_scales_v = rs->swa_kv_rings.slice(lv_base + k_bytes + v_bytes + ks_bytes, vs_bytes);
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
    const InklingSlotState* rs = slot_state(slot);
    if (rs == nullptr) return dv;
    if (rs->dspark_kv_rings.valid() && rs->dspark_kv_rings.size >= kL0L2TotalBytes) {
        // Layer 0 (1040-row ring)
        dv.kv_k[0] = rs->dspark_kv_rings.slice(0, kRingPlaneBytes);
        dv.kv_v[0] = rs->dspark_kv_rings.slice(kRingPlaneBytes, kRingPlaneBytes);
        // Layer 2 (1040-row ring)
        dv.kv_k[2] = rs->dspark_kv_rings.slice(2ULL * kRingPlaneBytes, kRingPlaneBytes);
        dv.kv_v[2] = rs->dspark_kv_rings.slice(3ULL * kRingPlaneBytes, kRingPlaneBytes);
        // Layer 1 (UNBOUNDED linear full-attention buffer!)
        uint64_t rem_bytes = rs->dspark_kv_rings.size - kL0L2TotalBytes;
        uint32_t l1_cap    = static_cast<uint32_t>(rem_bytes / (2ULL * kRowBytes));
        uint64_t l1_plane  = static_cast<uint64_t>(l1_cap) * kRowBytes;
        dv.dspark_l1_cap   = l1_cap;
        if (l1_plane > 0) {
            dv.kv_k[1] = rs->dspark_kv_rings.slice(kL0L2TotalBytes, l1_plane);
            dv.kv_v[1] = rs->dspark_kv_rings.slice(kL0L2TotalBytes + l1_plane, l1_plane);
        }
    }
    dv.f_rnn_ring = rs->dspark_f_rnn_ring;
    return dv;
}

// ============================================================================
// InklingStateCodec — slot ring state lifecycle (v0.18.0 kv_pool.cpp slot buffers)
// ============================================================================
InklingStateCodec::InklingStateCodec(MetalDevice& device, const EngineConfig& cfg)
    : device_(device), cfg_(cfg), geom_(InklingRingGeometry::compute(cfg.kv_dtype)) {}

InklingStateCodec::~InklingStateCodec() = default;

Status InklingStateCodec::create(MetalDevice& device,
                                 const EngineConfig& cfg,
                                 std::unique_ptr<InklingStateCodec>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "InklingStateCodec::create: null out pointer");
    }
    out->reset(new InklingStateCodec(device, cfg));
    return Status::Ok();
}

InklingSlotState* InklingStateCodec::state_for_locked(uint32_t seq_id) {
    auto& p = states_[seq_id];
    if (!p) {
        p = std::make_unique<InklingSlotState>();
        p->seq_id = seq_id;
    }
    return p.get();
}

Status InklingStateCodec::allocate_buffers(InklingSlotState& s) {
    if (s.buffers_allocated) return Status::Ok();
    s.kv_dtype = geom_.kv_dtype;

    Status st = device_.alloc_shared(geom_.swa_rings_bytes, 128ULL, &s.swa_rings_buf);
    if (!st.ok()) return st;

    st = device_.alloc_shared(geom_.conv_rings_bytes, 128ULL, &s.conv_rings_buf);
    if (!st.ok()) return st;

    if (inkling_need_dspark_rings(cfg_)) {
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

    // Pre-touch 1 byte per 16 KiB hardware page so snapshot restore never hits page-fault storms
    auto prefault_buf = [](const MetalBuffer& mb) noexcept {
        if (mb.host_ptr != nullptr && mb.size > 0) {
            auto* p = static_cast<uint8_t*>(mb.host_ptr);
            for (uint64_t off = 0; off < mb.size; off += kSsdFileAlign) {
                p[off] = 0;
            }
        }
    };
    prefault_buf(s.swa_rings_buf);
    prefault_buf(s.conv_rings_buf);

    s.swa_kv_rings      = s.swa_rings_buf.view();
    s.conv_rings        = s.conv_rings_buf.view();
    s.dspark_kv_rings   = s.dspark_kv_buf.valid() ? s.dspark_kv_buf.view() : BufferView{};
    s.dspark_f_rnn_ring = s.dspark_frnn_buf.valid() ? s.dspark_frnn_buf.view() : BufferView{};
    s.buffers_allocated = true;
    return Status::Ok();
}

Status InklingStateCodec::grow_dspark_l1(InklingSlotState& s, uint32_t seq_len, uint32_t required_l1_cap) {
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
        uint64_t copy_rows = std::min<uint64_t>(seq_len, s.dspark_l1_cap);
        if (copy_rows > 0) {
            std::memcpy(dst + l0_l2_bytes,
                        src + l0_l2_bytes,
                        static_cast<size_t>(copy_rows * kRowBytes));
            std::memcpy(dst + l0_l2_bytes + static_cast<uint64_t>(new_cap) * kRowBytes,
                        src + l0_l2_bytes + static_cast<uint64_t>(s.dspark_l1_cap) * kRowBytes,
                        static_cast<size_t>(copy_rows * kRowBytes));
        }
    }

    s.dspark_kv_buf   = std::move(new_buf);
    s.dspark_l1_cap   = new_cap;
    s.dspark_kv_rings = s.dspark_kv_buf.view();
    return Status::Ok();
}

Status InklingStateCodec::attach(SequenceKVState& slot) {
    std::lock_guard<std::mutex> lock(mu_);
    InklingSlotState* s = state_for_locked(slot.seq_id);
    Status st = allocate_buffers(*s);
    if (!st.ok()) return st;
    slot.family = s;
    return Status::Ok();
}

Status InklingStateCodec::preallocate(uint32_t count) {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t s_idx = 0; s_idx < count; ++s_idx) {
        Status st = allocate_buffers(*state_for_locked(s_idx));
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

Status InklingStateCodec::ensure_dspark_capacity(SequenceKVState& slot, uint32_t target_len) {
    InklingSlotState* s = slot_state(slot);
    // Ensure DSpark Layer 1 (UNBOUNDED linear full attention) has capacity for target_len + kRingMargin
    if (s != nullptr && s->dspark_l1_cap > 0 && (target_len + kRingMargin) > s->dspark_l1_cap) {
        return grow_dspark_l1(*s, slot.seq_len, target_len + kRingMargin);
    }
    return Status::Ok();
}

// ============================================================================
// InklingStateCodec — RecurrentStateCodec
// ============================================================================
bool InklingStateCodec::is_snapshot_boundary(int32_t token_id) const noexcept {
    // v0.18.0 `find_inkling_turn_boundaries`: a snapshot boundary follows every <|end_message|> / EOS.
    return token_id == kTokEndMessage || token_id == kTokEos;
}

uint64_t InklingStateCodec::snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept {
    const InklingSlotState* rs = slot_state(slot);
    if (rs == nullptr) {
        // Cache prewarm probe (`prompt_len` = max_model_len): v0.18.0 `tail_est`, bit-for-bit.
        const bool need_dspark = inkling_need_dspark_rings(cfg_);
        const uint32_t dspark_prewarm_rows = std::min<uint32_t>(prompt_len, 16384u) + kRingMargin;
        const uint64_t dspark_est = need_dspark
            ? ((2ULL * geom_.swa_ring_cap + dspark_prewarm_rows) * (2ULL * kKVDim * sizeof(uint16_t)) +
               geom_.dspark_f_rnn_bytes)
            : 0ULL;
        return align_16k(geom_.swa_rings_bytes + geom_.conv_rings_bytes + dspark_est + geom_.full_hot_bf16_bytes);
    }
    if (prompt_len == 0) return 0ULL;
    return plan_snapshot(slot, *rs, geom_, prompt_len).total_bytes;
}

Status InklingStateCodec::capture(const SequenceKVState& slot,
                                  MetalCommandStream& stream,
                                  uint32_t prompt_len,
                                  RecurrentStateSnapshot* out_snap) {
    const InklingSlotState* rs = slot_state(slot);
    if (out_snap == nullptr || prompt_len == 0 || rs == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::capture: invalid arguments");
    }
    const InklingRingGeometry& geom = geom_;
    const SnapshotPlan plan = plan_snapshot(slot, *rs, geom, prompt_len);

    const uint32_t swa_rows          = plan.swa_rows;
    const DSparkKVViews dv           = get_dspark_kv_views(slot);
    const uint32_t dspark_local_rows = plan.dspark_local_rows;
    const uint32_t dspark_l1_rows    = plan.dspark_l1_rows;
    const uint64_t swa_bytes         = plan.swa_bytes;
    const uint64_t conv_bytes        = plan.conv_bytes;
    const uint64_t dspark_bytes      = plan.dspark_bytes;
    const uint64_t hot_bytes         = plan.hot_bytes;
    const uint64_t total_bytes       = swa_bytes + conv_bytes + dspark_bytes + hot_bytes; // v0.18.0 fan-out gate

    out_snap->prompt_len     = prompt_len;
    out_snap->family         = ModelFamily::Inkling2;
    out_snap->layout_version = kStateCodecLayoutVersion;
    out_snap->num_sections   = 0;
    auto add_section = [&](uint32_t tag, uint32_t flags, uint64_t off, uint64_t bytes) noexcept {
        if (bytes == 0) return;
        out_snap->sections[out_snap->num_sections++] = SnapshotSectionDesc{tag, flags, off, bytes};
    };
    add_section(kSectionSwa, swa_rows, plan.swa_off, swa_bytes);
    add_section(kSectionConv, 0u, plan.conv_off, conv_bytes);
    add_section(kSectionDspark, dspark_l1_rows, plan.dspark_off, dspark_bytes);
    add_section(kSectionHot, 0u, plan.hot_off, hot_bytes);

    Status st = cache::AlignedBuffer::allocate(plan.total_bytes, &out_snap->payload);
    if (!st.ok()) return st;

    uint8_t* payload = out_snap->payload.ptr;
    // Zero inter-section alignment padding so persisted payloads are deterministic.
    auto zero_pad = [&](uint64_t off, uint64_t bytes) noexcept {
        const uint64_t end = align_16k(off + bytes);
        if (end > off + bytes) std::memset(payload + off + bytes, 0, static_cast<size_t>(end - (off + bytes)));
    };
    zero_pad(plan.swa_off, swa_bytes);
    zero_pad(plan.conv_off, conv_bytes);
    zero_pad(plan.dspark_off, dspark_bytes);
    zero_pad(plan.hot_off, hot_bytes);

    uint8_t* const dst_swa_base  = payload + plan.swa_off;
    uint8_t* const dst_conv_base = payload + plan.conv_off;
    uint8_t* const dst_dsp_base  = payload + plan.dspark_off;
    uint8_t* const dst_hot_base  = payload + plan.hot_off;

    const uint64_t plane_tok_bytes[4] = {
        geom.k_data_tok_bytes,
        geom.v_data_tok_bytes,
        geom.k_scale_tok_bytes,
        geom.v_scale_tok_bytes,
    };
    const uint64_t src_visit_bytes  = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;
    const uint64_t dst_visit_bytes  = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
    const uint32_t swa_start_idx    = (prompt_len - swa_rows) % geom.swa_ring_cap;
    const bool     contiguous_plane = (swa_start_idx == 0 && swa_rows == geom.swa_ring_cap);

    auto copy_swa_range = [&](uint32_t lv_begin, uint32_t lv_end) noexcept {
        if (swa_bytes == 0 || rs->swa_kv_rings.host_ptr == nullptr) return;
        const auto* src_swa = static_cast<const uint8_t*>(rs->swa_kv_rings.host_ptr);
        uint8_t*    dst_swa = dst_swa_base;
        for (uint32_t lv = lv_begin; lv < lv_end; ++lv) {
            const uint8_t* s_v = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
            uint8_t*       d_v = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
            if (contiguous_plane) {
                std::memcpy(d_v, s_v, static_cast<size_t>(dst_visit_bytes));
                continue;
            }
            for (int p = 0; p < 4; ++p) {
                if (plane_tok_bytes[p] == 0) continue;
                const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                    unroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes,
                                   geom.swa_ring_cap,
                                   prompt_len,
                                   swa_rows,
                                   head_row_bytes,
                                   d_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes);
                }
                s_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
                d_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
            }
        }
    };

    const uint32_t rr          = geom.conv_ring_rows; // 19
    const uint32_t active_conv = std::min<uint32_t>(prompt_len, rr);
    const uint64_t stream_row_bytes[4] = {
        kKVDim * sizeof(uint16_t),      // k: 2048 B
        kKVDim * sizeof(uint16_t),      // v: 2048 B
        kHiddenSize * sizeof(uint16_t), // attn: 4608 B
        kHiddenSize * sizeof(uint16_t), // mlp: 4608 B
    };
    const uint64_t conv_visit_bytes = static_cast<uint64_t>(rr) *
        (stream_row_bytes[0] + stream_row_bytes[1] + stream_row_bytes[2] + stream_row_bytes[3]);

    auto copy_conv_range = [&](uint32_t v_begin, uint32_t v_end) noexcept {
        if (conv_bytes == 0 || rs->conv_rings.host_ptr == nullptr) return;
        const auto* src_conv = static_cast<const uint8_t*>(rs->conv_rings.host_ptr);
        uint8_t*    dst_conv = dst_conv_base;
        uint64_t off = static_cast<uint64_t>(v_begin) * conv_visit_bytes;
        const uint32_t pad_rows = rr - active_conv;
        for (uint32_t v = v_begin; v < v_end; ++v) {
            for (int s = 0; s < 4; ++s) {
                const uint64_t rbytes = stream_row_bytes[s];
                const uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                if (pad_rows > 0) {
                    std::memset(dst_conv + off, 0, static_cast<size_t>(pad_rows * rbytes));
                }
                unroll_ring_2d(src_conv + off,
                               rr,
                               prompt_len,
                               active_conv,
                               rbytes,
                               dst_conv + off + static_cast<uint64_t>(pad_rows) * rbytes);
                off += sbytes;
            }
        }
    };

    auto copy_dspark_part = [&](uint32_t part_id) noexcept {
        if (dspark_bytes == 0 || rs->dspark_kv_rings.host_ptr == nullptr ||
            rs->dspark_f_rnn_ring.host_ptr == nullptr) {
            return;
        }
        const auto* src_frnn = static_cast<const uint8_t*>(rs->dspark_f_rnn_ring.host_ptr);
        uint8_t*    dst_dsp  = dst_dsp_base;
        constexpr uint64_t kDsparkRowBytes = kKVDim * sizeof(uint16_t); // 2048 B
        const BufferView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
        if (part_id < 4u) {
            const auto* s_p = static_cast<const uint8_t*>(local_planes[part_id].host_ptr);
            uint8_t*    d_p = dst_dsp + static_cast<uint64_t>(part_id) * dspark_local_rows * kDsparkRowBytes;
            unroll_ring_2d(s_p, dv.dspark_ring_cap, prompt_len, dspark_local_rows, kDsparkRowBytes, d_p);
        } else if (part_id == 4u) {
            if (dspark_l1_rows > 0) {
                uint8_t* dst_l1_k = dst_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
                std::memcpy(dst_l1_k, dv.kv_k[1].host_ptr, static_cast<size_t>(dspark_l1_rows * kDsparkRowBytes));
            }
        } else if (part_id == 5u) {
            if (dspark_l1_rows > 0) {
                uint8_t* dst_l1_v = dst_dsp + (4ULL * dspark_local_rows + dspark_l1_rows) * kDsparkRowBytes;
                std::memcpy(dst_l1_v, dv.kv_v[1].host_ptr, static_cast<size_t>(dspark_l1_rows * kDsparkRowBytes));
            }
        } else if (part_id == 6u) {
            uint8_t* dst_frnn = dst_dsp + (4ULL * dspark_local_rows + 2ULL * dspark_l1_rows) * kDsparkRowBytes;
            const uint32_t frnn_cap    = kDsparkFRnnRingLen; // 64
            const uint32_t active_frnn = std::min<uint32_t>(prompt_len, frnn_cap);
            const uint64_t frnn_rbytes = kHiddenSize * sizeof(uint16_t);
            const uint32_t pad_frnn    = frnn_cap - active_frnn;
            if (pad_frnn > 0) {
                std::memset(dst_frnn, 0, static_cast<size_t>(pad_frnn * frnn_rbytes));
            }
            unroll_ring_2d(src_frnn,
                           frnn_cap,
                           prompt_len,
                           active_frnn,
                           frnn_rbytes,
                           dst_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes);
        }
    };

    auto copy_hot_slice = [&](size_t w, size_t n_workers) noexcept {
        if (hot_bytes == 0 || slot.full_hot_bf16.host_ptr == nullptr) return;
        const uint64_t chunk = hot_bytes / n_workers;
        const uint64_t beg   = static_cast<uint64_t>(w) * chunk;
        const uint64_t end   = (w + 1u == n_workers) ? hot_bytes : (beg + chunk);
        if (end > beg) {
            std::memcpy(dst_hot_base + beg,
                        static_cast<const uint8_t*>(slot.full_hot_bf16.host_ptr) + beg,
                        static_cast<size_t>(end - beg));
        }
    };

#if defined(__APPLE__)
    const char* no_v017_http_env = std::getenv("DYNAMO_NO_V017_HTTP_OPT");
    const bool  use_v017_snap    = v010_snap_opt_enabled() &&
                                   !(no_v017_http_env != nullptr && no_v017_http_env[0] != '\0' &&
                                     std::strcmp(no_v017_http_env, "0") != 0);
    if (use_v017_snap && total_bytes >= (4ULL * 1024 * 1024)) {
        // v0.17.0: Balanced 16-worker USER_INTERACTIVE fan-out across 80 (visit, half-plane) SWA slices,
        // 48 conv visits (3/worker), evenly split DSpark L1/local planes, and full_hot_bf16 slices.
        constexpr size_t kWorkers = 16u;
        auto copy_swa_chunk = [&](size_t w) noexcept {
            if (swa_bytes == 0 || rs->swa_kv_rings.host_ptr == nullptr) return;
            const auto* src_swa = static_cast<const uint8_t*>(rs->swa_kv_rings.host_ptr);
            uint8_t*    dst_swa = dst_swa_base;
            // Split 40 local visits x 2 halves (4 heads each) = 80 balanced chunks -> exact 5 chunks/worker!
            const uint32_t c_beg = static_cast<uint32_t>(w) * 5u;
            const uint32_t c_end = c_beg + 5u;
            for (uint32_t cid = c_beg; cid < c_end; ++cid) {
                const uint32_t lv    = cid >> 1u;
                const uint32_t h_beg = (cid & 1u) * (kNumKVHeads / 2u);
                const uint32_t h_end = h_beg + (kNumKVHeads / 2u);
                const uint8_t* s_v   = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
                uint8_t*       d_v   = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
                if (contiguous_plane) {
                    const uint64_t half_b = dst_visit_bytes >> 1u;
                    const uint64_t off_b  = (cid & 1u) ? half_b : 0ULL;
                    const uint64_t len_b  = (cid & 1u) ? (dst_visit_bytes - half_b) : half_b;
                    std::memcpy(d_v + off_b, s_v + off_b, static_cast<size_t>(len_b));
                    continue;
                }
                for (int p = 0; p < 4; ++p) {
                    if (plane_tok_bytes[p] == 0) continue;
                    const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                    for (uint32_t kvh = h_beg; kvh < h_end; ++kvh) {
                        unroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes,
                                       geom.swa_ring_cap,
                                       prompt_len,
                                       swa_rows,
                                       head_row_bytes,
                                       d_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes);
                    }
                    s_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
                    d_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                }
            }
        };
        auto copy_dspark_chunk = [&](size_t w) noexcept {
            if (dspark_bytes == 0 || rs->dspark_kv_rings.host_ptr == nullptr ||
                rs->dspark_f_rnn_ring.host_ptr == nullptr) {
                return;
            }
            if (w < 4u) {
                copy_dspark_part(static_cast<uint32_t>(w));
            } else if (w == 4u) {
                copy_dspark_part(6u);
            }
            if (dspark_l1_rows > 0u) {
                constexpr uint64_t kDsparkRowBytes = kKVDim * sizeof(uint16_t);
                uint8_t* dst_dsp = dst_dsp_base;
                const uint64_t l1_bytes = static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
                const uint64_t chunk    = l1_bytes / kWorkers;
                const uint64_t beg      = static_cast<uint64_t>(w) * chunk;
                const uint64_t end      = (w + 1u == kWorkers) ? l1_bytes : (beg + chunk);
                if (end > beg) {
                    uint8_t* dst_l1_k = dst_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
                    uint8_t* dst_l1_v = dst_dsp + (4ULL * dspark_local_rows + dspark_l1_rows) * kDsparkRowBytes;
                    std::memcpy(dst_l1_k + beg, static_cast<const uint8_t*>(dv.kv_k[1].host_ptr) + beg, static_cast<size_t>(end - beg));
                    std::memcpy(dst_l1_v + beg, static_cast<const uint8_t*>(dv.kv_v[1].host_ptr) + beg, static_cast<size_t>(end - beg));
                }
            }
        };
        struct ParallelCtx17 {
            decltype(copy_swa_chunk)*    swa_fn;
            decltype(copy_conv_range)*   conv_fn;
            decltype(copy_dspark_chunk)* dsp_fn;
            decltype(copy_hot_slice)*    hot_fn;
        } pctx{&copy_swa_chunk, &copy_conv_range, &copy_dspark_chunk, &copy_hot_slice};
        dispatch_apply_f(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &pctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<ParallelCtx17*>(raw);
                             (*c->swa_fn)(w);
                             const uint32_t cb = static_cast<uint32_t>(w) * 3u;
                             const uint32_t ce = std::min<uint32_t>(kNumVisits, cb + 3u);
                             (*c->conv_fn)(cb, ce);
                             (*c->dsp_fn)(w);
                             (*c->hot_fn)(w, kWorkers);
                         });
    } else if (v010_snap_opt_enabled() && total_bytes >= (4ULL * 1024 * 1024)) {
        // Single 10-worker GCD parallel fan-out across SWA (4 visits/w), Conv (4-5 visits/w),
        // DSpark planes (w=0..6), and full_hot_bf16 (1/10 slice/w) to saturate M5 Max P-core UMEM BW.
        constexpr size_t kWorkers = 10u;
        struct ParallelCtx {
            decltype(copy_swa_range)*   swa_fn;
            decltype(copy_conv_range)*  conv_fn;
            decltype(copy_dspark_part)* dsp_fn;
            decltype(copy_hot_slice)*   hot_fn;
        } pctx{&copy_swa_range, &copy_conv_range, &copy_dspark_part, &copy_hot_slice};
        dispatch_apply_f(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &pctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<ParallelCtx*>(raw);
                             const uint32_t sb = static_cast<uint32_t>(w) * 4u;
                             const uint32_t se = std::min<uint32_t>(kNumLocalVisits, sb + 4u);
                             (*c->swa_fn)(sb, se);
                             const uint32_t cb = static_cast<uint32_t>((w * kNumVisits) / kWorkers);
                             const uint32_t ce = static_cast<uint32_t>(((w + 1u) * kNumVisits) / kWorkers);
                             (*c->conv_fn)(cb, ce);
                             if (w < 7u) (*c->dsp_fn)(static_cast<uint32_t>(w));
                             (*c->hot_fn)(w, kWorkers);
                         });
    } else if (swa_bytes >= (16ULL * 1024 * 1024)) {
        struct Ctx { decltype(copy_swa_range)* fn; } ctx{&copy_swa_range};
        dispatch_apply_f(4, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
                         [](void* raw, size_t chunk_idx) {
                             auto* c = static_cast<Ctx*>(raw);
                             uint32_t b = static_cast<uint32_t>(chunk_idx) * 10u;
                             uint32_t e = std::min<uint32_t>(kNumLocalVisits, b + 10u);
                             (*c->fn)(b, e);
                         });
        copy_conv_range(0, kNumVisits);
        for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
        copy_hot_slice(0, 1);
    } else {
        copy_swa_range(0, kNumLocalVisits);
        copy_conv_range(0, kNumVisits);
        for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
        copy_hot_slice(0, 1);
    }
#else
    copy_swa_range(0, kNumLocalVisits);
    copy_conv_range(0, kNumVisits);
    for (uint32_t pid = 0; pid < 7u; ++pid) copy_dspark_part(pid);
    copy_hot_slice(0, 1);
#endif

    (void)stream;
    return Status::Ok();
}

Status InklingStateCodec::restore(SequenceKVState& slot,
                                  MetalCommandStream& stream,
                                  const RecurrentStateSnapshot& snap,
                                  uint32_t resume_len) {
    (void)stream;
    if (slot.family == nullptr) {
        // Not yet attached (e.g. restore issued right after acquire_slot): bind the slot's ring state now.
        Status ast = attach(slot);
        if (!ast.ok()) return ast;
    }
    InklingSlotState* rs = slot_state(slot);
    if (rs == nullptr || !snap.payload.valid() || snap.prompt_len == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: invalid snapshot or no attached slot state");
    }
    if (snap.family != ModelFamily::Inkling2 || snap.layout_version != kStateCodecLayoutVersion) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: snapshot family / layout_version mismatch");
    }
    if (resume_len == 0 || resume_len > snap.prompt_len ||
        (snap.prompt_len - resume_len) > kRingMargin) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: resume_len outside [prompt_len - kRingMargin, prompt_len]");
    }

    const InklingRingGeometry& geom = geom_;
    const SnapshotSectionDesc* sec_swa  = find_section(snap, kSectionSwa);
    const SnapshotSectionDesc* sec_conv = find_section(snap, kSectionConv);
    const SnapshotSectionDesc* sec_dsp  = find_section(snap, kSectionDspark);
    const SnapshotSectionDesc* sec_hot  = find_section(snap, kSectionHot);
    const uint64_t payload_cap = snap.payload.size;
    for (const SnapshotSectionDesc* s : {sec_swa, sec_conv, sec_dsp, sec_hot}) {
        if (s != nullptr && (s->offset + s->bytes > payload_cap || (s->offset % kSsdFileAlign) != 0)) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "InklingStateCodec::restore: section outside payload");
        }
    }
    const uint64_t snap_swa_bytes    = sec_swa  ? sec_swa->bytes  : 0ULL;
    const uint64_t snap_conv_bytes   = sec_conv ? sec_conv->bytes : 0ULL;
    const uint64_t snap_dspark_bytes = sec_dsp  ? sec_dsp->bytes  : 0ULL;
    const uint64_t snap_hot_bytes    = sec_hot  ? sec_hot->bytes  : 0ULL;

    const uint32_t swa_rows = std::min<uint32_t>(snap.prompt_len, geom.swa_ring_cap);
    if (sec_swa != nullptr &&
        (sec_swa->flags != swa_rows ||
         snap_swa_bytes != static_cast<uint64_t>(kNumLocalVisits) * swa_rows * geom.visit_token_bytes)) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: SWA section does not match the ring geometry");
    }
    if (sec_conv != nullptr && snap_conv_bytes != geom.conv_rings_bytes) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: CONV section does not match the ring geometry");
    }
    if (sec_hot != nullptr && snap_hot_bytes != geom.full_hot_bf16_bytes) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "InklingStateCodec::restore: HOTB section does not match the ring geometry");
    }
    if (sec_dsp != nullptr) {
        const uint64_t local_rows = std::min<uint32_t>(snap.prompt_len, kSlidingWindow + kRingMargin);
        if (snap_dspark_bytes != (2ULL * local_rows + sec_dsp->flags) * (2ULL * kKVDim * sizeof(uint16_t)) +
                                     geom.dspark_f_rnn_bytes) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "InklingStateCodec::restore: DSPK section does not match the ring geometry");
        }
    }

    // v0.18.0 ran `ensure_capacity(slot, effective_resume)` (incl. DSpark L1 growth) before the restore;
    // the generic cache now grows pages only, so the codec grows its own DSpark L1 here.
    Status gst = ensure_dspark_capacity(slot, resume_len);
    if (!gst.ok()) return gst;

    const uint8_t* src_base = snap.payload.ptr;
    const uint32_t backoff  = snap.prompt_len - resume_len;
    const uint32_t swa_restore_rows = (swa_rows > backoff) ? (swa_rows - backoff) : 0u;

    // 1. Restore 40 SWA-1024 visits into swa_kv_rings at exact (pos % 1040) ring slots
    const uint64_t plane_tok_bytes[4] = {
        geom.k_data_tok_bytes,
        geom.v_data_tok_bytes,
        geom.k_scale_tok_bytes,
        geom.v_scale_tok_bytes,
    };
    const uint64_t src_visit_bytes = static_cast<uint64_t>(swa_rows) * geom.visit_token_bytes;
    const uint64_t dst_visit_bytes = static_cast<uint64_t>(geom.swa_ring_cap) * geom.visit_token_bytes;
    const uint8_t* const src_swa_base = src_base + (sec_swa ? sec_swa->offset : 0ULL);

    auto restore_swa_range = [&](uint32_t lv_begin, uint32_t lv_end) noexcept {
        if (snap_swa_bytes == 0 || rs->swa_kv_rings.host_ptr == nullptr) return;
        const uint8_t* src_swa = src_swa_base;
        auto*          dst_swa = static_cast<uint8_t*>(rs->swa_kv_rings.host_ptr);
        for (uint32_t lv = lv_begin; lv < lv_end; ++lv) {
            const uint8_t* s_v = src_swa + static_cast<uint64_t>(lv) * src_visit_bytes;
            uint8_t*       d_v = dst_swa + static_cast<uint64_t>(lv) * dst_visit_bytes;
            for (int p = 0; p < 4; ++p) {
                if (plane_tok_bytes[p] == 0) continue;
                const uint64_t head_row_bytes = plane_tok_bytes[p] / kNumKVHeads;
                for (uint32_t kvh = 0; kvh < kNumKVHeads; ++kvh) {
                    reroll_ring_2d(s_v + static_cast<uint64_t>(kvh) * swa_rows * head_row_bytes,
                                   geom.swa_ring_cap,
                                   snap.prompt_len,
                                   swa_rows,
                                   swa_restore_rows,
                                   head_row_bytes,
                                   d_v + static_cast<uint64_t>(kvh) * geom.swa_ring_cap * head_row_bytes);
                }
                s_v += static_cast<uint64_t>(swa_rows) * plane_tok_bytes[p];
                d_v += static_cast<uint64_t>(geom.swa_ring_cap) * plane_tok_bytes[p];
            }
        }
    };

#if defined(__APPLE__)
    if (v010_snap_opt_enabled() && snap_swa_bytes >= (4ULL * 1024 * 1024)) {
        struct RestoreCtx { decltype(restore_swa_range)* fn; } rctx{&restore_swa_range};
        dispatch_apply_f(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &rctx,
                         [](void* raw, size_t w) {
                             auto* c = static_cast<RestoreCtx*>(raw);
                             const uint32_t b = static_cast<uint32_t>(w) * 5u;
                             const uint32_t e = std::min<uint32_t>(kNumLocalVisits, b + 5u);
                             (*c->fn)(b, e);
                         });
    } else {
        restore_swa_range(0, kNumLocalVisits);
    }
#else
    restore_swa_range(0, kNumLocalVisits);
#endif

    // 2. Restore 48x4 Short-Conv causal rings into conv_rings at exact (pos % 19) ring slots
    if (snap_conv_bytes > 0 && rs->conv_rings.host_ptr != nullptr) {
        const uint8_t* src_conv = src_base + sec_conv->offset;
        auto*          dst_conv = static_cast<uint8_t*>(rs->conv_rings.host_ptr);

        const uint32_t rr = geom.conv_ring_rows; // 19
        const uint32_t active_conv = std::min<uint32_t>(snap.prompt_len, rr);
        const uint32_t restore_conv = (active_conv > backoff) ? (active_conv - backoff) : 0u;
        const uint32_t pad_rows = rr - active_conv;
        const uint64_t stream_row_bytes[4] = {
            kKVDim * sizeof(uint16_t),
            kKVDim * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
            kHiddenSize * sizeof(uint16_t),
        };

        uint64_t off = 0;
        for (uint32_t v = 0; v < kNumVisits; ++v) {
            for (int s = 0; s < 4; ++s) {
                uint64_t rbytes = stream_row_bytes[s];
                uint64_t sbytes = static_cast<uint64_t>(rr) * rbytes;
                reroll_ring_2d(src_conv + off + static_cast<uint64_t>(pad_rows) * rbytes,
                               rr,
                               snap.prompt_len,
                               active_conv,
                               restore_conv,
                               rbytes,
                               dst_conv + off);
                off += sbytes;
            }
        }
    }

    // 3. Restore DSpark persistent state (L0 & L2 1040-row rings + L1 UNBOUNDED linear + 64-row f_rnn ring)
    if (snap_dspark_bytes > 0 &&
        rs->dspark_kv_rings.host_ptr != nullptr &&
        rs->dspark_f_rnn_ring.host_ptr != nullptr) {
        const DSparkKVViews dv   = get_dspark_kv_views(slot);
        const uint8_t* src_dsp   = src_base + sec_dsp->offset;
        auto*          dst_frnn  = static_cast<uint8_t*>(rs->dspark_f_rnn_ring.host_ptr);

        const uint32_t dspark_local_rows    = std::min<uint32_t>(snap.prompt_len, dv.dspark_ring_cap);
        const uint32_t dspark_local_restore = (dspark_local_rows > backoff) ? (dspark_local_rows - backoff) : 0u;
        const uint32_t dspark_l1_rows       = sec_dsp->flags;
        const uint32_t dspark_l1_restore    = std::min({dspark_l1_rows, resume_len, dv.dspark_l1_cap});
        constexpr uint64_t kDsparkRowBytes  = kKVDim * sizeof(uint16_t);

        const BufferView local_planes[4] = {dv.kv_k[0], dv.kv_v[0], dv.kv_k[2], dv.kv_v[2]};
        for (uint64_t p = 0; p < 4; ++p) {
            const uint8_t* s_p = src_dsp + p * dspark_local_rows * kDsparkRowBytes;
            auto*          d_p = static_cast<uint8_t*>(local_planes[p].host_ptr);
            reroll_ring_2d(s_p, dv.dspark_ring_cap, snap.prompt_len,
                           dspark_local_rows, dspark_local_restore, kDsparkRowBytes, d_p);
        }

        const uint8_t* src_l1_k = src_dsp + 4ULL * dspark_local_rows * kDsparkRowBytes;
        const uint8_t* src_l1_v = src_l1_k + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
        if (dspark_l1_restore > 0 && dv.kv_k[1].host_ptr != nullptr && dv.kv_v[1].host_ptr != nullptr) {
            std::memcpy(dv.kv_k[1].host_ptr, src_l1_k, static_cast<size_t>(dspark_l1_restore * kDsparkRowBytes));
            std::memcpy(dv.kv_v[1].host_ptr, src_l1_v, static_cast<size_t>(dspark_l1_restore * kDsparkRowBytes));
        }

        const uint8_t* src_frnn = src_l1_v + static_cast<uint64_t>(dspark_l1_rows) * kDsparkRowBytes;
        const uint32_t frnn_cap     = kDsparkFRnnRingLen; // 64
        const uint32_t active_frnn  = std::min<uint32_t>(snap.prompt_len, frnn_cap);
        const uint32_t restore_frnn = (active_frnn > backoff) ? (active_frnn - backoff) : 0u;
        const uint32_t pad_frnn     = frnn_cap - active_frnn;
        const uint64_t frnn_rbytes  = kHiddenSize * sizeof(uint16_t);
        reroll_ring_2d(src_frnn + static_cast<uint64_t>(pad_frnn) * frnn_rbytes,
                       frnn_cap,
                       snap.prompt_len,
                       active_frnn,
                       restore_frnn,
                       frnn_rbytes,
                       dst_frnn);
    }

    // 4. Restore full_hot_bf16
    if (snap_hot_bytes > 0 && slot.full_hot_bf16.host_ptr != nullptr &&
        slot.full_hot_bf16.size >= snap_hot_bytes) {
        std::memcpy(slot.full_hot_bf16.host_ptr,
                    src_base + sec_hot->offset,
                    static_cast<size_t>(snap_hot_bytes));
    }

    return Status::Ok();
}

// ============================================================================
// Engine helper: codec + generic KV cache manager (v0.18.0 KVCacheManager::create + slot pre-allocation)
// ============================================================================
Status create_inkling_kv_cache(MetalDevice& device,
                               const EngineConfig& cfg,
                               const Hash256& build_fp,
                               std::unique_ptr<InklingStateCodec>* out_codec,
                               std::unique_ptr<KVCacheManager>* out_mgr) {
    if (out_codec == nullptr || out_mgr == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "create_inkling_kv_cache: null out pointer");
    }
    KVPoolGeometry geom{};
    Status st = KVPoolGeometry::compute(inkling_kv_geometry_spec(), cfg.kv_dtype, cfg.kv_page_tokens, &geom);
    if (!st.ok()) return st;

    std::unique_ptr<InklingStateCodec> codec;
    st = InklingStateCodec::create(device, cfg, &codec);
    if (!st.ok()) return st;

    std::unique_ptr<KVCacheManager> mgr;
    st = KVCacheManager::create(device, cfg, geom, codec.get(), build_fp, &mgr);
    if (!st.ok()) return st;

    // Pre-allocate slot ring buffers during engine creation so single-wave c=4 / c=16 requests
    // (such as localeval speed sweeps) avoid lazy 2.4 GiB MTLBuffer allocation & page-fault latency.
    const uint32_t num_slots   = std::max<uint32_t>(1u, cfg.max_num_seqs);
    const uint32_t total_pages = mgr->pages_total();
    const uint32_t prealloc_slots = (total_pages >= 256u)
                                        ? std::min<uint32_t>(num_slots, 16u)
                                        : ((total_pages >= 64u) ? std::min<uint32_t>(num_slots, 2u) : 1u);
    st = codec->preallocate(prealloc_slots);
    if (!st.ok()) return st;

    // Replace the manager first so a previous manager is destroyed while its codec is still alive.
    *out_mgr   = std::move(mgr);
    *out_codec = std::move(codec);
    return Status::Ok();
}

} // namespace dynamo::inkling2

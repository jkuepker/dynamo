#pragma once

// src/models/inkling2/inkling2_state_codec.hpp — Inkling2 family-owned per-slot ring state + recurrent-state
// codec (roadmap §6.2–§6.3, Appendix B).
//
// Moved verbatim out of the v0.18.0 cache (`src/cache/kv_pool.cpp` slot buffers / `get_visit_kv_views` /
// `get_dspark_kv_views` / DSpark L1 growth, and `src/cache/ring_snapshot.cpp`):
//   - 40 SWA-1024 rings (1040-row, K|V|Ks|Vs planes per local visit), 48 x 4 short-conv rings (19 rows),
//     DSpark L0/L2 1040-row rings + UNBOUNDED linear L1 + 64-row f_rnn ring — now `InklingSlotState`.
//   - Leaf ring snapshot capture/restore byte logic (incl. v0.10 / v0.17 GCD fan-outs and their
//     `DYNAMO_NO_V010_SNAP_OPT` / `DYNAMO_NO_V017_HTTP_OPT` rollbacks) — now `InklingStateCodec` emitting
//     sectioned `RecurrentStateSnapshot`s: SWA | CONV | DSPK | HOTB (DFLH reserved), 16 KiB-aligned offsets.
// The generic cache owns only the paged full-attention pool, `full_page_table_gpu` and `full_hot_bf16`.
//
// INTERNAL to `src/models/inkling2/` (+ `tests/inkling2/`).

#include "inkling2_constants.hpp"

#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace dynamo::inkling2 {

// Snapshot section tags (little-endian FourCC) and codec layout version (salted into the build fingerprint).
inline constexpr uint32_t kSectionSwa    = snapshot_tag('S', 'W', 'A', ' ');
inline constexpr uint32_t kSectionConv   = snapshot_tag('C', 'O', 'N', 'V');
inline constexpr uint32_t kSectionDspark = snapshot_tag('D', 'S', 'P', 'K');
inline constexpr uint32_t kSectionDflash = snapshot_tag('D', 'F', 'L', 'H'); // reserved (DFlash2 state not snapshotted)
inline constexpr uint32_t kSectionHot    = snapshot_tag('H', 'O', 'T', 'B');
inline constexpr uint16_t kStateCodecLayoutVersion = 1;

// v0.18.0 `cache::KVPoolGeometry` ring fields (the paged-pool fields now live in the generic KVPoolGeometry).
struct InklingRingGeometry {
    KVDtype  kv_dtype          = KVDtype::BF16;
    uint32_t swa_ring_cap      = kSlidingWindow + kRingMargin;          // 1040
    uint32_t conv_ring_rows    = kSConvHistory + kRingMargin;           // 19
    uint32_t conv_row_elems    = 2u * kKVDim + 2u * kHiddenSize;        // 6656 (k | v | attn | mlp)
    uint64_t k_data_tok_bytes  = 0;
    uint64_t v_data_tok_bytes  = 0;
    uint64_t k_scale_tok_bytes = 0;
    uint64_t v_scale_tok_bytes = 0;
    uint64_t visit_token_bytes = 0;  // K + V + Ks + Vs per token per visit
    uint64_t swa_rings_bytes     = 0;  // 40 x 1040 x visit_token_bytes
    uint64_t conv_rings_bytes    = 0;  // 48 x 19 x 6656 x 2
    uint64_t dspark_f_rnn_bytes  = 0;  // 64 x 2304 x 2
    uint64_t full_hot_bf16_bytes = 0;  // 8 x (4 + 64) x 2 x 1024 x 2

    static InklingRingGeometry compute(KVDtype kv_dtype) noexcept;
};

// Family-owned per-slot ring state (bound to `SequenceKVState::family`; static_cast by the engine).
struct InklingSlotState final : FamilySlotState {
    uint32_t seq_id            = 0;
    KVDtype  kv_dtype          = KVDtype::BF16; // dtype the SWA rings were sized for (codec EngineConfig)
    bool     buffers_allocated = false;
    uint32_t dspark_l1_cap     = 0;   // 0 => no DSpark rings (DFlash2 / no DSpark spec mode)

    MetalBuffer swa_rings_buf;
    MetalBuffer conv_rings_buf;
    MetalBuffer dspark_kv_buf;
    MetalBuffer dspark_frnn_buf;

    BufferView swa_kv_rings;      // [40 visits][K|V|Ks|Vs planes][8 heads][1040 rows]
    BufferView conv_rings;        // [48 visits][k|v|attn|mlp][19 rows][C] BF16
    BufferView dspark_kv_rings;   // L0 K|V, L2 K|V (1040-row rings) | L1 K|V (dspark_l1_cap linear rows)
    BufferView dspark_f_rnn_ring; // [64, 2304] BF16
};

inline InklingSlotState* slot_state(SequenceKVState& slot) noexcept {
    return static_cast<InklingSlotState*>(slot.family);
}
inline const InklingSlotState* slot_state(const SequenceKVState& slot) noexcept {
    return static_cast<const InklingSlotState*>(slot.family);
}

// Per-visit and DSpark BufferView slicers matching the locked kernel stride layout (#45, #46, #48, #60).
struct VisitKVViews {
    BufferView kv_cache_k, kv_cache_v;        // SWA: [8,1040,128]; Full: [num_pages,8,page_tokens,128]
    BufferView kv_scales_k, kv_scales_v;      // half scales when kv_dtype != BF16
    BufferView kv_hot_bf16;                   // Full only: [68,2,8,128] BF16
    BufferView page_table;                    // Full only: I32[max_pages]
    BufferView conv_ring_k, conv_ring_v;      // [19, 1024] BF16
    BufferView conv_ring_attn, conv_ring_mlp; // [19, 2304] BF16
};

struct DSparkKVViews {
    BufferView kv_k[kDsparkNumLayers];        // L0,L2: [1040, 8, 128] BF16 ring; L1: [dspark_l1_cap, 8, 128] BF16 linear!
    BufferView kv_v[kDsparkNumLayers];        // L0,L2: [1040, 8, 128] BF16 ring; L1: [dspark_l1_cap, 8, 128] BF16 linear!
    BufferView f_rnn_ring;                    // [64, 2304] BF16
    uint32_t   dspark_ring_cap = kSlidingWindow + kRingMargin; // 1040 (for L0 & L2)
    uint32_t   dspark_l1_cap   = 0;           // Unbounded linear capacity (for L1)
};

// Full visits slice the generic pool via `get_full_layer_kv_views` (src/cache/kv_pool_views.hpp); SWA and
// conv rings come from the slot's `InklingSlotState` (empty views when no family state is attached).
VisitKVViews  get_visit_kv_views(const KVCacheManager& mgr, const SequenceKVState& slot, uint32_t visit_idx);
DSparkKVViews get_dspark_kv_views(const SequenceKVState& slot);

// v0.18.0 DSpark ring policy: DSpark rings exist only when DFlash2 is not selected and the spec mode is
// DSpark / Cascade (`DYNAMO_DFLASH_MODE` / `DYNAMO_DFLASH_DIR` read exactly as before).
bool inkling_need_dspark_rings(const EngineConfig& cfg) noexcept;

// v0.18.0 `find_inkling_turn_boundaries` / boundary predicate (radix snapshot boundaries).
bool is_inkling_turn_boundary_token(int32_t token_id) noexcept;
std::vector<uint32_t> find_inkling_turn_boundaries(const int32_t* token_ids, uint32_t num_tokens);

// One per Inkling engine (owned by it; must outlive the KVCacheManager it is handed to).
class InklingStateCodec final : public RecurrentStateCodec {
public:
    static Status create(MetalDevice& device, const EngineConfig& cfg, std::unique_ptr<InklingStateCodec>* out);
    ~InklingStateCodec() override;

    InklingStateCodec(const InklingStateCodec&) = delete;
    InklingStateCodec& operator=(const InklingStateCodec&) = delete;

    // RecurrentStateCodec
    ModelFamily family() const noexcept override { return ModelFamily::Inkling2; }
    uint16_t    layout_version() const noexcept override { return kStateCodecLayoutVersion; }
    uint32_t    resume_granularity() const noexcept override { return 1u; }
    uint32_t    max_resume_backoff() const noexcept override { return kMaxResumeBackoff; }   // 16
    uint32_t    min_pass_rows() const noexcept override { return kMinPrefillPassRows; }      // 17
    bool        is_snapshot_boundary(int32_t token_id) const noexcept override;
    // `slot.family == nullptr` (cache prewarm probe, prompt_len = max_model_len) returns the v0.18.0 `tail_est`.
    uint64_t    snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override;
    Status      capture(const SequenceKVState& slot, MetalCommandStream& stream, uint32_t prompt_len,
                        RecurrentStateSnapshot* out) override;
    Status      restore(SequenceKVState& slot, MetalCommandStream& stream, const RecurrentStateSnapshot& snap,
                        uint32_t resume_len) override;

    // Family hooks (admission / step boundary only — never inside layer loops).
    // Bind `slot.family` to the persistent per-`seq_id` ring state, allocating it on first use.
    Status attach(SequenceKVState& slot);
    // v0.18.0 Engine::create slot pre-allocation (`seq_id` 0..count-1).
    Status preallocate(uint32_t count);
    // v0.18.0 `ensure_capacity` DSpark L1 growth: grow when `target_len + kRingMargin > dspark_l1_cap`.
    Status ensure_dspark_capacity(SequenceKVState& slot, uint32_t target_len);

    const InklingRingGeometry& geometry() const noexcept { return geom_; }

private:
    InklingStateCodec(MetalDevice& device, const EngineConfig& cfg);

    InklingSlotState* state_for_locked(uint32_t seq_id);
    Status            allocate_buffers(InklingSlotState& s);
    Status            grow_dspark_l1(InklingSlotState& s, uint32_t seq_len, uint32_t required_l1_cap);

    MetalDevice&        device_;
    EngineConfig        cfg_;
    InklingRingGeometry geom_;
    std::mutex          mu_;
    std::unordered_map<uint32_t, std::unique_ptr<InklingSlotState>> states_; // key == seq_id (engine slot index)
};

// Inkling2 paged full-attention geometry: {8 full visits, 8 KV heads, 128 head_dim, 4 sink, 64 hot, 0, 0}.
KVGeometrySpec inkling_kv_geometry_spec() noexcept;

// Create the Inkling ring-state codec + generic KV cache manager (v0.18.0 `KVCacheManager::create` +
// slot pre-allocation policy). `codec` must outlive `mgr`.
Status create_inkling_kv_cache(MetalDevice& device,
                               const EngineConfig& cfg,
                               const Hash256& build_fp,
                               std::unique_ptr<InklingStateCodec>* out_codec,
                               std::unique_ptr<KVCacheManager>* out_mgr);

} // namespace dynamo::inkling2

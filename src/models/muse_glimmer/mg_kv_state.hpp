#pragma once
// src/models/muse_glimmer/mg_kv_state.hpp — Muse-Glimmer per-slot KV state, prefix-cache codec and KV bounds checks.
//
// KV layout (BF16, element (page, slot, kvh, d) = ((page * page_tokens + slot) * Hkv + kvh) * 128 + d, the
// mg_kv_append / mg_attn_* addressing of shaders/muse_glimmer/mg_common.h):
//   * Full NoPE layers (l % 4 == 3): the family-agnostic paged pool (KVCacheManager, `num_full` planes, page_tokens
//     tokens per page, unwired + demand-paged, radix / SSD shared). The cache treats a BF16 page as opaque bytes, so
//     the token-major in-page order above is private to this family.
//   * SWA layers: a per-slot RING of C slots per layer (MgSlotState::swa_k / swa_v, unwired). The kernels address it
//     as ONE page of C tokens through an all-zero page table: slot = pos % C. C >= window - 1 + the largest pass /
//     verify / block row count, so a pass never overwrites a key one of its own rows still reads.
//   * DFlash-2 drafter context (when a drafter is loaded): a second ring of Cd slots per drafter layer (Hkv_d heads)
//     holding the context K / V ingested from the target taps; block rows are written at anchor .. anchor + B - 1 and
//     overwritten by the next ingest.
//
// Prefix cache (MgStateCodec, layout v1): snapshots are captured ONLY on the absolute pass grid G = page_tokens (the
// resume granularity), so restored full pages are always whole and the only family state is the SWA ring. The single
// section "MSWA" holds, for every SWA layer, K then V of the last min(N, window) positions UNROLLED in position order.
// The drafter ring is not snapshotted: a resumed slot starts drafting with a context hole below the resume point
// (df_lo), which only affects acceptance, never the target's output.
//
// Bounds safety (MgKernels only checks `.valid()` on pools / page tables): every dispatch that touches KV goes
// through the host-side checks below first (ring capacity vs rows, paged coverage + page ids in range).

#include "mg_config.hpp"
#include "mg_constants.hpp"

#include "dynamo/kv_cache.hpp"
#include "dynamo/metal_ctx.hpp"

#include <cstdint>
#include <memory>

namespace dynamo::muse_glimmer {

struct MgRingGeometry {
    uint32_t window       = 0;  // target sliding window
    uint32_t capacity     = 0;  // SWA ring slots C (multiple of 32: NAX attention prefill)
    uint32_t num_swa      = 0;  // SWA layers
    uint32_t kv_dim       = 0;  // Hkv * 128
    uint32_t max_rows     = 0;  // largest rows written + read by one pass (prompt pass grid / verify / block)
    uint32_t table_len    = 0;  // zero page-table entries (covers max_model_len + spec slack)
    // DFlash-2 drafter context ring (0 = no drafter).
    uint32_t df_window    = 0;
    uint32_t df_capacity  = 0;
    uint32_t df_layers    = 0;
    uint32_t df_kv_dim    = 0;

    uint64_t swa_plane_bytes() const noexcept { return uint64_t(capacity) * kv_dim * 2u; }   // one layer, K or V
    uint64_t df_plane_bytes() const noexcept { return uint64_t(df_capacity) * df_kv_dim * 2u; }
};

// Ring geometry for `max_model_len` with prompt passes of <= `pass_rows` rows (the resume grid).
Status mg_ring_geometry(const MgConfig& c, const MgDraftConfig* d, uint32_t max_model_len, uint32_t pass_rows,
                        MgRingGeometry* out);

struct MgSlotState final : FamilySlotState {
    MgRingGeometry geom{};
    MetalBuffer    swa_k, swa_v;  // BF16 [num_swa][C][Hkv][128]
    MetalBuffer    df_k, df_v;    // BF16 [df_layers][Cd][Hkv_d][128]
    MetalBuffer    zero_table;    // I32 [table_len] all zero (ring = page 0)
    // DFlash-2 drafter context bookkeeping: positions [df_lo, df_len) are ingested.
    uint32_t df_lo  = 0;
    uint32_t df_len = 0;
    // Deferred drafter ingest: accepted tap rows [num_taps][df_pend_cap][H] of positions df_pend_pos0 ..
    // df_pend_pos0 + df_pend_rows - 1, ingested only when the drafter context is next needed.
    MetalBuffer df_pend;
    uint32_t    df_pend_cap = 0, df_pend_rows = 0, df_pend_pos0 = 0;
    // One past the last position the drafter context covers once pending rows are ingested.
    uint32_t df_end() const noexcept { return df_pend_rows > 0 ? df_pend_pos0 + df_pend_rows : df_len; }

    static Status create(MetalDevice& dev, const MgRingGeometry& g, std::unique_ptr<MgSlotState>* out);
    void          reset() noexcept;  // cold admission (ring contents are dead below every new write)

    BufferView swa_k_plane(uint32_t swa_idx) const noexcept {
        return swa_k.view(uint64_t(swa_idx) * geom.swa_plane_bytes(), geom.swa_plane_bytes());
    }
    BufferView swa_v_plane(uint32_t swa_idx) const noexcept {
        return swa_v.view(uint64_t(swa_idx) * geom.swa_plane_bytes(), geom.swa_plane_bytes());
    }
    BufferView df_k_plane(uint32_t l) const noexcept {
        return df_k.view(uint64_t(l) * geom.df_plane_bytes(), geom.df_plane_bytes());
    }
    BufferView df_v_plane(uint32_t l) const noexcept {
        return df_v.view(uint64_t(l) * geom.df_plane_bytes(), geom.df_plane_bytes());
    }
    BufferView table() const noexcept { return zero_table.view(); }
    uint64_t   bytes() const noexcept { return swa_k.size + swa_v.size + df_k.size + df_v.size + zero_table.size; }
};

// ---- host-side KV bounds checks (Finding 4) ---------------------------------------------------------------------
// A pass / verify / block that writes `rows` new positions ending at `end_pos` (exclusive) and reads back `window`
// positions fits the ring iff window - 1 + rows <= capacity and end_pos stays inside the zero table.
bool mg_ring_fits(uint32_t capacity, uint32_t table_len, uint32_t window, uint32_t rows, uint32_t end_pos) noexcept;
// Paged full-attention coverage: positions [0, end_pos) map to allocated, in-range physical pages.
bool mg_paged_fits(const SequenceKVState& kv, uint32_t page_tokens, uint32_t pages_total, uint32_t end_pos) noexcept;

// ---- prefix-cache codec ------------------------------------------------------------------------------------------
class MgStateCodec final : public RecurrentStateCodec {
public:
    MgStateCodec(const MgConfig& cfg, const MgRingGeometry& g, uint32_t grid) noexcept;

    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
    uint16_t    layout_version() const noexcept override { return kCodecLayoutVersion; }
    uint32_t    resume_granularity() const noexcept override { return grid_; }
    uint32_t    max_resume_backoff() const noexcept override { return 0; }
    uint32_t    min_pass_rows() const noexcept override { return 0; }
    bool        is_snapshot_boundary(int32_t token_id) const noexcept override;
    uint64_t    snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override;
    Status      capture(const SequenceKVState& slot, MetalCommandStream& stream, uint32_t prompt_len,
                        RecurrentStateSnapshot* out) override;
    Status      restore(SequenceKVState& slot, MetalCommandStream& stream, const RecurrentStateSnapshot& snap,
                        uint32_t resume_len) override;

    // Unrolled rows captured for a prompt of `n` tokens.
    uint32_t rows_for(uint32_t n) const noexcept { return n < geom_.window ? n : geom_.window; }

private:
    int32_t        eos_ = -1, eot_ = -1, eom_ = -1;
    MgRingGeometry geom_{};
    uint32_t       grid_ = 1;
};

inline constexpr uint32_t kTagSwaRing = snapshot_tag('M', 'S', 'W', 'A');

} // namespace dynamo::muse_glimmer

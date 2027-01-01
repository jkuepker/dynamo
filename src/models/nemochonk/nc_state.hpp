#pragma once

// src/models/nemochonk/nc_state.hpp — Single-GPU Apple Silicon persistent state pool for NemoChonk:
//   * Unwired GDP FP32 recurrent state + BF16 conv history with per-slot committed + private spec verify records
//     (O(1) accept swap, zero copies on accept/reject).
//   * Unwired paged BF16 DSA KV + Lightning Indexer K pool (8 trunk DSA + 1 MTP DSA layer).
//   * Zero runtime allocations while serving.

#include "nc_config.hpp"

#include "armature/recurrent_cache.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace dynamo::nemochonk {

struct NcDsaLayerView {
    BufferView k_slab;      // BF16 [num_pages, page_tokens, kv_head_dim]
    BufferView v_slab;      // BF16 [num_pages, page_tokens, kv_head_dim]
    BufferView ik_slab;     // BF16 [num_pages, page_tokens, idx_head_dim]
};

struct NcPoolOptions {
    // Verify rows j >= 1 log their GDP factors to a tape instead of writing full state records; the rows that
    // are accepted are replayed into the slot's single state record by the next forward step.
    bool     factor_tape         = false;
    // > 0 enables in-memory prefix snapshots that share DSA pages. Bounds the private bytes they hold.
    uint64_t snapshot_ram_bytes  = 0;
    double   max_pinned_fraction = 0.5;  // of snapshot_ram_bytes and of the page pool
    // Without a KV budget, size the pool for two full-length sequences (at most 1024 pages, but never less
    // than one full-length sequence) instead of for one.
    bool     pages_for_two_slots = false;
};

struct NcSnapshotStats {
    uint64_t hits         = 0;
    uint64_t entries      = 0;
    uint64_t bytes        = 0;  // private bytes (GDP state + metadata); shared pages are not included
    uint64_t pinned_bytes = 0;
    uint64_t evictions    = 0;
    uint64_t clear_dsa_cow_skips = 0;  // see NcStatePool::clear_dsa_cow_skips()
};

class NcStatePool final {
public:
    static Status create(MetalDevice& dev,
                         const NcConfig& cfg,
                         uint32_t max_slots,
                         uint32_t max_model_len,
                         uint32_t page_tokens,
                         uint64_t kv_budget_bytes,
                         uint32_t spec_records_per_slot,
                         std::unique_ptr<NcStatePool>* out,
                         const NcPoolOptions& opts = {});

    uint32_t num_slots() const noexcept { return max_slots_; }
    uint32_t max_model_len() const noexcept { return max_model_len_; }
    uint32_t spec_records_per_slot() const noexcept { return spec_per_slot_; }
    uint32_t num_pages() const noexcept { return num_pages_; }
    uint32_t free_pages() const noexcept;
    uint32_t page_tokens() const noexcept { return page_tokens_; }
    uint32_t max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
    uint32_t total_records() const noexcept { return total_records_; }
    uint32_t gdp_state_record_stride_floats() const noexcept { return gdp_state_rec_floats_; }
    uint32_t gdp_conv_record_stride_elems() const noexcept { return gdp_conv_rec_elems_; }

    // Slot lifecycle
    Status   acquire_any_slot(uint32_t* out_slot);
    void     free_slot(uint32_t slot) noexcept;
    void     reset_slot(uint32_t slot) noexcept;
    bool     slot_active(uint32_t slot) const noexcept;
    uint32_t seq_len(uint32_t slot) const noexcept;

    // KV capacity
    Status   ensure_capacity(uint32_t slot, uint32_t target_len);
    // `ensure_capacity(slot, pos_end)`, plus a private copy of any shared page overlapping [pos_begin, pos_end).
    // Required before the GPU or CPU writes those positions.
    Status   ensure_writable(uint32_t slot, uint32_t pos_begin, uint32_t pos_end);

    // Recurrent record indices for a forward step
    int32_t  state_in_record(uint32_t slot) const noexcept;
    int32_t  current_record(uint32_t slot) const noexcept;
    int32_t  spec_record(uint32_t slot, uint32_t j) const noexcept;
    // Dedicated unwired mid-pass prefix-cache checkpoint record (1 record total, zero wired UMA bloat).
    int32_t  checkpoint_ssm_record() const noexcept { return ckpt_ssm_rec_; }
    int32_t  checkpoint_conv_record() const noexcept { return ckpt_conv_rec_; }

    // Factor tape (see NcPoolOptions::factor_tape). GDP state then lives in one record per slot; conv history
    // still uses the swapped records above.
    bool       factor_tape() const noexcept { return opts_.factor_tape; }
    int32_t    gdp_record(uint32_t slot) const noexcept;     // record holding the slot's GDP state
    int32_t    gdp_in_record(uint32_t slot) const noexcept;  // same, or -1 before the first token
    int32_t    tape_write_row(uint32_t slot, uint32_t j) const noexcept;  // for verify row j + 1
    int32_t    replay_row0(uint32_t slot) const noexcept;
    uint32_t   replay_count(uint32_t slot) const noexcept;
    void       replay_done(uint32_t slot) noexcept;          // a completed forward step consumed the replay
    uint32_t   tape_row_elems() const noexcept { return tape_row_elems_; }
    BufferView tape_layer(uint32_t gdp_ordinal) const noexcept;

    // State commit / O(1) spec accept
    void     commit_tokens(uint32_t slot, uint32_t new_len) noexcept;
    void     accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept;

    // Page-aligned prefix snapshot export / import for `armature::cache::RecurrentPrefixCache`.
    // `n_tokens` must be > 0, <= max_model_len, and an exact multiple of `page_tokens()`.
    size_t   prefix_snapshot_bytes(uint32_t n_tokens) const noexcept;
    Status   export_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const;
    Status   export_checkpoint_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const;
    Status   import_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<const uint8_t> data);

    // In-memory snapshots: private copy of the GDP + conv record, shared references to the DSA pages.
    // Evicted least-recently-used first (unpinned before pinned) when over budget or when pages run out.
    bool     snapshots_enabled() const noexcept { return opts_.snapshot_ram_bytes > 0u; }
    // `tokens.size()` must be page-aligned and equal to the slot's committed length.
    Status   capture_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                              const armature::cache::RecurrentEntryMeta& meta, bool pinned);
    // Mid-pass checkpoint variant: reads GDP SSM/Conv from the checkpoint record; `tokens.size() <= seq_len`.
    Status   capture_checkpoint_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                                         const armature::cache::RecurrentEntryMeta& meta, bool pinned);
    // Longest stored prefix of `tokens` with at most `max_match` tokens (0 = none).
    size_t   find_snapshot(std::span<const int32_t> tokens, size_t max_match) const;
    // Resets `slot` and restores the snapshot of exactly `tokens`.
    Status   restore_snapshot(uint32_t slot, std::span<const int32_t> tokens,
                              armature::cache::RecurrentEntryMeta* meta, bool* pinned);
    bool     pin_snapshot(std::span<const int32_t> tokens);
    NcSnapshotStats snapshot_stats() const;
    uint32_t page_refs(int32_t page_id) const noexcept;
    // Audits refcounts, free list and page table against slots and snapshots (tests).
    bool     check_invariants() const;

    // Zeroes `[pos_begin, pos_end)` in `dsa_ordinal` (K, V, IK) for `slot`'s allocated pages.
    void     clear_dsa_layer_range(uint32_t slot, uint32_t dsa_ordinal, uint32_t pos_begin, uint32_t pos_end) noexcept;
    // Page spans `clear_dsa_layer_range` left un-zeroed because the page was shared and no COW page was free.
    uint64_t clear_dsa_cow_skips() const noexcept;
    int32_t  slot_page_id(uint32_t slot, uint32_t logical_page) const noexcept;

    // Kernel views
    BufferView     gdp_state_layer(uint32_t gdp_ordinal) const noexcept;
    BufferView     gdp_conv_layer(uint32_t gdp_ordinal) const noexcept;
    NcDsaLayerView dsa_layer(uint32_t dsa_ordinal) const noexcept;
    BufferView     page_table() const noexcept { return page_table_buf_.view(); }

private:
    NcStatePool() = default;

    struct Slot {
        bool                 active      = false;
        bool                 state_valid = false;
        uint32_t             seq_len     = 0;
        int32_t              cur         = 0;
        std::vector<int32_t> spec;
        std::vector<int32_t> pages;
        uint32_t             tape_bank = 0;  // bank holding the rows still to be replayed
        uint32_t             replay    = 0;
    };

    struct Snapshot {
        std::vector<int32_t>                tokens;
        std::vector<uint8_t>                state;
        std::vector<int32_t>                pages;
        armature::cache::RecurrentEntryMeta meta;
        bool                                pinned = false;
        uint64_t                            tick   = 0;
        uint64_t bytes() const noexcept {
            return state.size() + tokens.size() * sizeof(int32_t) + meta.extra_meta.size();
        }
    };

    size_t state_bytes() const noexcept;
    void   copy_state_out(const Slot& s, uint32_t slot, uint8_t* dst) const noexcept;
    void   copy_state_records_out(int32_t ssm_rec, int32_t conv_rec, uint8_t* dst) const noexcept;
    void   copy_state_in(const Slot& s, uint32_t slot, const uint8_t* src) noexcept;
    Status export_prefix_snapshot_from_locked(uint32_t slot, uint32_t n_tokens, int32_t ssm_rec, int32_t conv_rec,
                                              bool exact_len, std::span<uint8_t> out) const;
    Status capture_snapshot_from_locked(uint32_t slot, std::span<const int32_t> tokens, int32_t ssm_rec,
                                        int32_t conv_rec, bool exact_len,
                                        const armature::cache::RecurrentEntryMeta& meta, bool pinned);
    void   copy_page(int32_t src, int32_t dst) noexcept;
    int32_t* page_row(uint32_t slot) const noexcept;
    int32_t current_record_locked(uint32_t slot) const noexcept;
    int32_t gdp_record_locked(uint32_t slot) const noexcept;
    Status  ensure_capacity_locked(uint32_t slot, uint32_t target_len);
    void    commit_tokens_locked(uint32_t slot, uint32_t new_len) noexcept;
    void    reset_slot_locked(uint32_t slot) noexcept;
    int32_t alloc_page_locked();  // evicts snapshots when the free list is empty; -1 when exhausted
    void    release_page_locked(int32_t pid) noexcept;
    int32_t alloc_page();
    void    release_page(int32_t pid) noexcept;
    bool    evict_one_locked(const Snapshot* keep) noexcept;
    void    erase_snapshot_locked(size_t i) noexcept;
    void    enforce_pin_share_locked(const Snapshot* keep) noexcept;
    Snapshot* find_exact_locked(std::span<const int32_t> tokens) noexcept;

    void release_pages_locked(Slot& s) noexcept;

    friend struct NcStatePoolTestPeer;

    uint32_t max_slots_          = 0;
    uint32_t max_model_len_      = 0;
    uint32_t page_tokens_        = 256;
    uint32_t max_pages_per_slot_ = 0;
    uint32_t num_pages_          = 0;
    uint32_t spec_per_slot_      = 0;
    uint32_t total_records_      = 0;
    int32_t  ckpt_ssm_rec_       = -1;
    int32_t  ckpt_conv_rec_      = -1;

    uint32_t num_gdp_             = 0;
    uint32_t num_dsa_total_       = 0;
    uint32_t dsa_head_dim_        = 256;
    uint32_t idx_head_dim_        = 128;

    uint32_t gdp_state_layer_floats_ = 0;
    uint32_t gdp_state_rec_floats_   = 0;
    uint32_t gdp_conv_layer_elems_   = 0;
    uint32_t gdp_conv_rec_elems_     = 0;

    uint64_t k_layer_bytes_  = 0;
    uint64_t ik_layer_bytes_ = 0;

    MetalBuffer gdp_state_buf_;
    MetalBuffer gdp_conv_buf_;
    MetalBuffer k_slab_buf_;
    MetalBuffer v_slab_buf_;
    MetalBuffer ik_slab_buf_;
    MetalBuffer page_table_buf_;

    std::vector<Slot>    slots_;
    std::vector<int32_t> free_pages_;
    std::vector<uint32_t> page_refs_;

    NcPoolOptions opts_;
    MetalBuffer   tape_buf_;
    uint32_t      tape_row_elems_    = 0;
    uint64_t      tape_layer_bytes_  = 0;

    // Mutated only by the engine worker; the mutex lets other threads read stats.
    mutable std::mutex                     snap_mu_;
    std::vector<std::unique_ptr<Snapshot>> snaps_;
    uint64_t                               snap_bytes_     = 0;
    uint64_t                               snap_tick_      = 0;
    uint64_t                               snap_hits_      = 0;
    uint64_t                               snap_evictions_ = 0;
    uint64_t                               clear_dsa_cow_skips_ = 0;
};

} // namespace dynamo::nemochonk

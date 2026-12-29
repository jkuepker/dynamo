#pragma once

// src/models/nemochonk/nc_state.hpp — Single-GPU Apple Silicon persistent state pool for NemoChonk:
//   * Unwired GDP FP32 recurrent state + BF16 conv history with per-slot committed + private spec verify records
//     (O(1) accept swap, zero copies on accept/reject).
//   * Unwired paged BF16 DSA KV + Lightning Indexer K pool (8 trunk DSA + 1 MTP DSA layer).
//   * Zero runtime allocations while serving.

#include "nc_config.hpp"

#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace dynamo::nemochonk {

struct NcDsaLayerView {
    BufferView k_slab;      // BF16 [num_pages, page_tokens, kv_head_dim]
    BufferView v_slab;      // BF16 [num_pages, page_tokens, kv_head_dim]
    BufferView ik_slab;     // BF16 [num_pages, page_tokens, idx_head_dim]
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
                         std::unique_ptr<NcStatePool>* out);

    uint32_t num_slots() const noexcept { return max_slots_; }
    uint32_t num_pages() const noexcept { return num_pages_; }
    uint32_t free_pages() const noexcept { return static_cast<uint32_t>(free_pages_.size()); }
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

    // Recurrent record indices for a forward step
    int32_t  state_in_record(uint32_t slot) const noexcept;
    int32_t  current_record(uint32_t slot) const noexcept;
    int32_t  spec_record(uint32_t slot, uint32_t j) const noexcept;

    // State commit / O(1) spec accept
    void     commit_tokens(uint32_t slot, uint32_t new_len) noexcept;
    void     accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept;

    // Page-aligned prefix snapshot export / import for `armature::cache::RecurrentPrefixCache`.
    // `n_tokens` must be > 0, <= max_model_len, and an exact multiple of `page_tokens()`.
    size_t   prefix_snapshot_bytes(uint32_t n_tokens) const noexcept;
    Status   export_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<uint8_t> out) const;
    Status   import_prefix_snapshot(uint32_t slot, uint32_t n_tokens, std::span<const uint8_t> data);

    // Zeroes `[pos_begin, pos_end)` in `dsa_ordinal` (K, V, IK) for `slot`'s allocated pages.
    void     clear_dsa_layer_range(uint32_t slot, uint32_t dsa_ordinal, uint32_t pos_begin, uint32_t pos_end) noexcept;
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
    };

    void release_pages(Slot& s) noexcept;

    uint32_t max_slots_          = 0;
    uint32_t max_model_len_      = 0;
    uint32_t page_tokens_        = 256;
    uint32_t max_pages_per_slot_ = 0;
    uint32_t num_pages_          = 0;
    uint32_t spec_per_slot_      = 0;
    uint32_t total_records_      = 0;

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
};

} // namespace dynamo::nemochonk

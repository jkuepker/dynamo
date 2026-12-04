#pragma once

// src/cache/kv_pool_views.hpp — Per-visit and DSpark BufferView slicers matching
// the locked kernel stride layout (#45, #46, #48, #60).

#include "dynamo/kv_cache.hpp"

namespace dynamo {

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

VisitKVViews  get_visit_kv_views(const KVCacheManager& mgr, const SequenceKVState& slot, uint32_t visit_idx);
DSparkKVViews get_dspark_kv_views(const SequenceKVState& slot);

} // namespace dynamo

// src/cache/radix_tree.cpp — Dynamo adapter over `armature::cache::RadixPrefixTree` (content-addressed BLAKE3
// radix tree, codec-parameterized resume alignment (roadmap §6.5), ref-counting, two-tier RAM/SSD LRU eviction).
// The tree algorithm lives in third_party/armature; this file only maps dynamo's `RecurrentStateSnapshot` RAM
// charge and `ResumePolicy` / `SsdStore` onto it.

#include "cache_internal.hpp"

#include <algorithm>

namespace dynamo::cache {

namespace {

// RAM charge of a leaf snapshot: payload size, or the pooled slab capacity when the v0.10 slab pool is active
// (`DYNAMO_NO_V010_SNAP_OPT=1` restores the exact payload size). 0 => not a usable RAM payload.
inline uint64_t snapshot_ram_charge(const std::shared_ptr<RecurrentStateSnapshot>& snap) noexcept {
    if (snap == nullptr || !snap->payload.valid()) return 0ULL;
    if (v010_snap_opt_enabled() && snap->payload.capacity >= AlignedBuffer::kPoolMinBytes) {
        return std::max(snap->payload.size, snap->payload.capacity);
    }
    return snap->payload.size;
}

} // namespace

void RadixPrefixTree::insert_leaf_snapshot(const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           std::shared_ptr<RecurrentStateSnapshot> ram_snap,
                                           bool on_ssd) {
    const uint64_t charge = snapshot_ram_charge(ram_snap);
    // A snapshot without a usable payload is SSD-only as far as the tree is concerned.
    std::shared_ptr<void> payload;
    if (charge > 0) payload = std::move(ram_snap);
    tree_.insert_leaf_snapshot(token_ids, prompt_len, std::move(payload), charge, on_ssd);
}

std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids, uint32_t num_tokens,
                                               const ResumePolicy& policy) {
    if (policy.codec == nullptr) return {};
    return ::armature::cache::find_snapshot_boundaries(token_ids, num_tokens, policy.to_armature());
}

RadixLookupResult RadixPrefixTree::lookup(const int32_t* token_ids,
                                          uint32_t num_tokens,
                                          const SsdStore* ssd,
                                          bool require_snapshot,
                                          const ResumePolicy& policy) const {
    const ::armature::cache::SsdStore* inner =
        (ssd != nullptr && ssd->is_enabled()) ? &ssd->armature_store() : nullptr;
    return tree_.lookup(token_ids, num_tokens, inner, require_snapshot, policy.to_armature());
}

} // namespace dynamo::cache

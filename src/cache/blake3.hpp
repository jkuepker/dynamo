#pragma once

// src/cache/blake3.hpp — Forwards the BLAKE3 core and the content-addressed cache-key helpers to `armature`
// (`armature/hash.hpp`, `armature/cache.hpp`). Dynamo's historical helper names are kept so `kv_pool.cpp` and
// the tests compile unchanged; the keys themselves are armature's (`hash_prefix_page` / `hash_leaf_entry`),
// which is what `armature::cache::RadixPrefixTree` chains.

#include "armature/hash.hpp"
#include "dynamo/kv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace dynamo::cache {

using Blake3Hasher = armature::hash::Blake3Hasher;
using armature::cache::blake3_hash;
using armature::cache::hash_to_hex;

// Chained page hash. armature seeds the chain with `build_fp` (so two builds never alias); callers keep
// starting from an all-zero `parent_hash` for page 0, which is mapped onto that seed here.
inline Hash256 compute_page_hash(const Hash256& parent_hash,
                                 const int32_t* page_tokens,
                                 uint32_t page_token_count,
                                 const Hash256& build_fp) noexcept {
    const bool is_root = std::all_of(parent_hash.begin(), parent_hash.end(),
                                     [](uint8_t b) noexcept { return b == 0; });
    return armature::cache::hash_prefix_page(is_root ? build_fp : parent_hash, page_tokens, page_token_count);
}

// Prompt-boundary leaf tail entry hash over `token_ids[0..prompt_len)` salted with `build_fp`.
inline Hash256 compute_leaf_tail_hash(const int32_t* token_ids,
                                      uint32_t prompt_len,
                                      const Hash256& build_fp) noexcept {
    return armature::cache::hash_leaf_entry(build_fp, token_ids, prompt_len);
}

inline bool hex_to_hash(std::string_view hex, Hash256* out) noexcept {
    return out != nullptr && armature::hash::from_hex(hex, *out);
}

} // namespace dynamo::cache

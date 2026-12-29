// src/format/hash.cpp — Thin forwarding definitions over `armature::hash`.

#include "format/hash.hpp"

#include <span>

namespace dynamo::format {

Hash256 blake3_hash(const void* data, size_t len) noexcept {
    return armature::hash::blake3_256(data, len);
}

uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed) noexcept {
    return armature::hash::xxh64(data, len, seed);
}

std::string hex_encode(const uint8_t* data, size_t len) {
    return armature::hash::to_hex_lower(std::span<const uint8_t>(data, data == nullptr ? 0 : len));
}

std::string hex_encode(const Hash256& h) {
    return armature::hash::to_hex_lower(h);
}

} // namespace dynamo::format

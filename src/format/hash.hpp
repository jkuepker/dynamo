#pragma once

// src/format/hash.hpp — Thin forwarding wrapper over `armature/hash.hpp` for `.dynamo` bundles
// (model_fp_blake3, DynamoTensorDesc::checksum_xxh64) plus lowercase hex encoding.
//
// Family-agnostic (AGENTS.md §2.3).

#include "armature/hash.hpp"
#include "dynamo/types.hpp"  // Hash256

#include <cstddef>
#include <cstdint>
#include <string>

namespace dynamo::format {

using Blake3Hasher = armature::hash::Blake3Hasher;

// One-shot BLAKE3-256 of `data[0..len)` (len == 0 allowed; `data` may then be nullptr).
Hash256 blake3_hash(const void* data, size_t len) noexcept;

// Standard XXH64 (`seed` defaults to 0, as used for DynamoTensorDesc::checksum_xxh64).
uint64_t xxh64_hash(const void* data, size_t len, uint64_t seed = 0) noexcept;

// Lowercase hex encoding ("0123456789abcdef"), 2 characters per byte.
std::string hex_encode(const uint8_t* data, size_t len);
std::string hex_encode(const Hash256& h);

} // namespace dynamo::format

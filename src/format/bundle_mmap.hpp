#pragma once

// src/format/bundle_mmap.hpp — Generic zero-copy `.dynamo` v1/v2 bundle loader (roadmap §5.5–§5.6).
//
// Two file descriptors, two mappings:
//   - WIRED slab   [data_offset, +data_bytes): fd opened with F_NOCACHE + F_RDAHEAD=0, one read-only mmap,
//     split into <= kMaxWeightResidencyShards 16 KiB-aligned shards (no tensor straddles a shard), each
//     wrapped with `wrap_mmap_readonly`, added to a queue-bound MTLResidencySet shard, committed and warmed
//     (absorbs the 160-220 ms first-use wiring stall at startup, as in v0.18.0).
//   - UNWIRED slab [unwired_data_offset, +unwired_data_bytes) (v2 only): a SECOND fd opened WITHOUT
//     F_NOCACHE (the unified buffer cache keeps hot pages, reclaimable under pressure), mmap(PROT_READ,
//     MAP_PRIVATE), madvise(MADV_RANDOM) unless prefault requested, wrapped with `wrap_mmap_readonly` when a
//     device is given — and NEVER added to a residency shard, never warmed, never counted as wired.
//
// Family weight resolution (`src/models/<family>/`) builds its POD layer structs from `find_tensor` at load.
// This file never includes a family header and never uses a family constant (AGENTS.md §2.3).

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace dynamo {

// Weight residency shards: 20 of the device's kMaxResidencyShards (24); 4 are reserved for arenas/runtime.
inline constexpr uint32_t kMaxWeightResidencyShards = 20;
static_assert(kMaxWeightResidencyShards <= kMaxResidencyShards, "weight shards must fit the residency budget");

struct TensorEntry {
    DynamoTensorDesc desc = {};      // v1: desc.tensor_flags forced to 0
    BufferView       data;           // payload view (host_ptr always set; buffer set when a device was given)
    BufferView       aux;            // companion view (empty when aux_bytes == 0)
    bool             unwired = false; // lives in the unwired slab (kTensorUnwired)
};

struct BundleLoadOptions {
    bool verify_xxh64_checksums = false; // verify every non-zero DynamoTensorDesc::checksum_xxh64 at load
    bool require_nonzero_blake3 = false; // reject an all-zero model_fp_blake3
    bool wire_weights_on_start  = true;  // add wired shards to MTLResidencySets, commit, and warm them
    bool prefault_unwired       = false; // pre-fault the unwired slab instead of madvise(MADV_RANDOM)
};

class BundleMmap {
public:
    ~BundleMmap();

    BundleMmap(const BundleMmap&) = delete;
    BundleMmap& operator=(const BundleMmap&) = delete;
    BundleMmap(BundleMmap&&) = delete;
    BundleMmap& operator=(BundleMmap&&) = delete;

    // Load and validate a `.dynamo` bundle. `device` may be nullptr (CPU-only inspection / unit tests): views
    // then carry only `host_ptr` and nothing is wrapped or wired.
    static Status load(const std::string& path,
                       MetalDevice* device,
                       const BundleLoadOptions& opts,
                       std::unique_ptr<BundleMmap>* out);

    const DynamoHeader&             header() const noexcept { return header_; }
    const BundleInfo&               info() const noexcept { return info_; }
    std::string_view                json_metadata() const noexcept { return info_.json_meta; }
    const TensorEntry*              find_tensor(std::string_view name) const noexcept;
    const std::vector<TensorEntry>& tensors() const noexcept { return tensors_; }

    // Wired shard buffers (each one MTLResidencySet shard when wire_weights_on_start; 0 without a device).
    uint32_t residency_shard_count() const noexcept { return static_cast<uint32_t>(wired_buffers_.size()); }
    // Unwired MetalBuffer wrappers (never in a residency set; 0 without a device or unwired slab).
    uint32_t unwired_buffer_count() const noexcept { return static_cast<uint32_t>(unwired_buffers_.size()); }
    uint64_t wired_mapped_bytes() const noexcept { return wired_.len; }
    uint64_t unwired_mapped_bytes() const noexcept { return unwired_.len; }
    const void* wired_data_ptr() const noexcept { return wired_.ptr; }
    const void* unwired_data_ptr() const noexcept { return unwired_.ptr; }

private:
    BundleMmap() = default;

    struct Span {
        uint64_t    start = 0;  // relative to the slab, 16 KiB aligned
        uint64_t    end   = 0;  // relative to the slab, 16 KiB aligned (clamped to the slab length)
        MetalBuffer buffer;     // valid only when a device was given
    };

    struct Slab {
        int               fd  = -1;
        void*             ptr = nullptr;
        uint64_t          len = 0;
        std::vector<Span> spans;
    };

    struct NameHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };

    void       release() noexcept;
    Status     build_spans(Slab& slab, bool unwired, MetalDevice* device, uint32_t max_spans);
    BufferView slice(const Slab& slab, uint64_t rel_offset, uint64_t byte_len) const noexcept;

    DynamoHeader             header_ = {};
    BundleInfo               info_;
    Slab                     wired_;
    Slab                     unwired_;
    std::vector<MetalBuffer> wired_buffers_;
    std::vector<MetalBuffer> unwired_buffers_;
    std::vector<TensorEntry> tensors_;
    std::unordered_map<std::string, size_t, NameHash, std::equal_to<>> index_;
};

// pread() of the 4096 B header + JSON metadata only (no mmap, no Metal): decode_bundle_header, then fill
// `path` and `json_meta` and validate v2 JSON metadata (§5.7). Used by ModelRegistry::peek_bundle.
Status peek_bundle_info(const std::string& path, BundleInfo* out);

} // namespace dynamo

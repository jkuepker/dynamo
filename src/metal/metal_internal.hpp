#pragma once

// src/metal/metal_internal.hpp — Internal Objective-C++20 definitions shared exclusively
// across src/metal/{device.mm, residency.mm, memory_arena.mm, command_stream.mm}.
// NEVER included outside src/metal/.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dynamo {

class ResidencyManager;

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    if (alignment <= 1) return value;
    const uint64_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

inline constexpr bool is_pow2_u64(uint64_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

struct MetalBufferImpl {
    id<MTLBuffer>     mtl_buffer   = nil;
    ResidencyManager* residency    = nullptr;
    uint64_t          alloc_bytes  = 0;
    int32_t           shard_idx    = -1;   // -1 = in ephemeral (unwired) set; 0..23 = persistent wired shard
    bool              unwired_only = false; // True for alloc_unwired_shared (forbidden in persistent shards)

    ~MetalBufferImpl();
};

struct MetalPipelineImpl {
    id<MTLComputePipelineState> pso = nil;
    std::string                 name;
};

struct MetalResidencyImpl {
    std::array<id<MTLResidencySet>, kMaxResidencyShards> shards{};
    std::array<bool, kMaxResidencyShards>                shard_dirty{};
    std::array<uint64_t, kMaxResidencyShards>            shard_bytes{};
    id<MTLResidencySet>                                  ephemeral_set = nil;
    bool                                                 ephemeral_dirty = false;
};

// Manages <=24 persistent wired queue residency shards (for model weights + static arena)
// plus 1 unwired per-CB ephemeral residency set (for dynamic L1/SSD staging & unit-test buffers).
class ResidencyManager {
public:
    ResidencyManager() = default;
    ~ResidencyManager();

    ResidencyManager(const ResidencyManager&) = delete;
    ResidencyManager& operator=(const ResidencyManager&) = delete;

    Status init(id<MTLDevice> device, uint64_t wired_budget_bytes);

    // Register newly created buffer in ephemeral residency (no requestResidency / zero idle wiring).
    void register_ephemeral(MetalBufferImpl* buf);

    // Called from ~MetalBufferImpl() to remove buffer from ephemeral or persistent shard.
    void unregister_buffer(MetalBufferImpl* buf) noexcept;

    // Move buffer from ephemeral set into persistent wired shard [0..kMaxResidencyShards-1].
    Status add_to_shard(uint32_t shard_idx, const MetalBuffer& buf);

    // Commit pending shard mutations and call requestResidency on non-empty shards.
    Status commit_shards();

    // Sync any newly committed non-empty shards onto a MTL4CommandQueue (up to 24 shards; queue cap is 32).
    void sync_queue_residency(id<MTL4CommandQueue> queue, uint64_t* stream_seen_gen,
                              uint32_t* stream_attached_mask);

    // Commit ephemeral set if dirty and attach via [cb useResidencySet:] so unwired buffers have valid GPU VAs.
    void attach_ephemeral_to_command_buffer(id<MTL4CommandBuffer> cb);

    uint64_t wired_bytes() const noexcept {
        return total_wired_bytes_.load(std::memory_order_relaxed);
    }

private:
    mutable std::mutex         mu_;
    id<MTLDevice>              device_             = nil;
    uint64_t                   wired_budget_bytes_ = 0;
    std::atomic<uint64_t>      total_wired_bytes_{0};
    uint64_t                   committed_gen_      = 1;
    uint32_t                   active_shard_mask_  = 0;
    MetalResidencyImpl         state_;
    std::unordered_set<void*>  ephemeral_ptrs_;
    std::array<std::unordered_set<void*>, kMaxResidencyShards> shard_ptrs_{};
};

class ConcreteMetalDevice final : public MetalDevice {
public:
    ConcreteMetalDevice() = default;
    ~ConcreteMetalDevice() override;

    Status init();

    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override;
    uint64_t wired_budget_bytes() const noexcept override { return wired_budget_bytes_; }

    Status load_metallib(const std::string& path) override;
    Status get_pipeline(std::string_view fn_name, MetalPipeline* out) override;

    Status alloc_shared(uint64_t bytes, uint64_t alignment, MetalBuffer* out) override;
    Status alloc_unwired_shared(uint64_t bytes, MetalBuffer* out) override;
    Status alloc_private(uint64_t bytes, uint64_t alignment, MetalBuffer* out) override;
    Status wrap_mmap_readonly(void* page_aligned_ptr, uint64_t bytes, MetalBuffer* out) override;

    Status warmup_wire_buffer(const BufferView& buf) override;

    Status add_to_residency_shard(uint32_t shard_idx, const MetalBuffer& buf) override;
    Status commit_residency_shards() override;

    // Internal accessors for src/metal/*.mm
    id<MTLDevice>     mtl_device() const noexcept { return device_; }
    ResidencyManager& residency() noexcept { return *residency_; }

private:
    Status try_autoload_default_metallib_locked();

    id<MTLDevice>                          device_             = nil;
    DeviceCapabilities                     caps_{};
    uint64_t                               wired_budget_bytes_ = 0;
    std::unique_ptr<ResidencyManager>      residency_;

    mutable std::shared_mutex              lib_mu_;
    std::vector<id<MTLLibrary>>            libraries_;
    std::unordered_map<std::string, MetalPipeline> pipeline_cache_;
};

} // namespace dynamo

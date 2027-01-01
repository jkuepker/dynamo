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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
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

// Acquire-release synchronization between Metal 4 commit feedback handlers and wait_event().
// Guarantees that an async MTL4CommitFeedback error for frame `seq` is observed by `wait_event(seq)`
// before it returns, preventing a GPU fault from leaking into a subsequent request.
// Uses a 64-slot sliding bitmap (`completed_mask`) anchored at `contiguous_feedback_seq` (with an
// overflow set for rare >64-frame skew) so out-of-order GCD callback `N+1` before `N` can NEVER wake
// `wait_for_feedback(N)` early and miss frame `N`'s GPU fault.
struct StreamTelemetry {
    std::atomic<double>          last_gpu_duration_us{0.0};
    std::atomic<uint64_t>        committed_seq{0};
    std::atomic<uint64_t>        contiguous_feedback_seq{0};
    std::atomic<uint64_t>        waited_seq{0};
    std::atomic<bool>            has_gpu_error{false};
    std::mutex                   err_mu;
    std::string                  last_error_msg;
    mutable std::mutex           fb_mu;
    uint64_t                     completed_mask{0};
    std::unordered_set<uint64_t> overflow_delivered;
    std::condition_variable      fb_cv;

    void mark_committed(uint64_t seq) noexcept {
        uint64_t prev = committed_seq.load(std::memory_order_relaxed);
        while (prev < seq && !committed_seq.compare_exchange_weak(prev, seq, std::memory_order_release)) {}
    }

    bool is_delivered_locked(uint64_t seq) const noexcept {
        const uint64_t base = contiguous_feedback_seq.load(std::memory_order_acquire);
        if (seq <= base) return true;
        const uint64_t offset = seq - base - 1u;
        if (offset < 64u) {
            return (completed_mask & (uint64_t{1} << offset)) != 0u;
        }
        return overflow_delivered.find(seq) != overflow_delivered.end();
    }

    bool is_delivered(uint64_t seq) const noexcept {
        if (seq == 0u) return true;
        if (contiguous_feedback_seq.load(std::memory_order_acquire) >= seq) return true;
        std::lock_guard<std::mutex> lk(fb_mu);
        return is_delivered_locked(seq);
    }

    void deliver_feedback(uint64_t seq, bool has_error, const std::string& error_msg, double duration_us) {
        if (has_error) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!last_error_msg.empty()) {
                last_error_msg += "; ";
            }
            last_error_msg += error_msg;
            has_gpu_error.store(true, std::memory_order_release);
        }
        if (duration_us > 0.0) {
            last_gpu_duration_us.store(duration_us, std::memory_order_relaxed);
        }
        if (seq > 0u) {
            std::lock_guard<std::mutex> lk(fb_mu);
            uint64_t base = contiguous_feedback_seq.load(std::memory_order_relaxed);
            if (seq > base) {
                const uint64_t offset = seq - base - 1u;
                if (offset < 64u) {
                    completed_mask |= (uint64_t{1} << offset);
                } else {
                    overflow_delivered.insert(seq);
                }
                while ((completed_mask & uint64_t{1}) != 0u) {
                    ++base;
                    completed_mask >>= 1;
                    if (!overflow_delivered.empty()) {
                        const uint64_t newly_in_window = base + 64u;
                        if (overflow_delivered.erase(newly_in_window) > 0u) {
                            completed_mask |= (uint64_t{1} << 63);
                        }
                    }
                }
                contiguous_feedback_seq.store(base, std::memory_order_release);
            }
        }
        fb_cv.notify_all();
    }

    bool wait_for_feedback(uint64_t event_value, uint64_t timeout_ms) noexcept {
        if (event_value == 0) return true;
        const uint64_t committed = committed_seq.load(std::memory_order_acquire);
        const uint64_t target = (event_value < committed) ? event_value : committed;
        if (target == 0) return true;
        if (contiguous_feedback_seq.load(std::memory_order_acquire) >= target) return true;
        for (int i = 0; i < 16; ++i) {
            if (contiguous_feedback_seq.load(std::memory_order_acquire) >= target) return true;
            std::this_thread::yield();
        }
        std::unique_lock<std::mutex> lk(fb_mu);
        return fb_cv.wait_until(
            lk,
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms),
            [&]() { return is_delivered_locked(target); });
    }

    Status consume_gpu_error() {
        if (!has_gpu_error.load(std::memory_order_acquire)) {
            return Status::Ok();
        }
        std::lock_guard<std::mutex> lk(err_mu);
        if (has_gpu_error.exchange(false, std::memory_order_acq_rel)) {
            std::string msg = std::move(last_error_msg);
            last_error_msg.clear();
            return Status::Err(ErrorCode::BackendError, "GPU execution error: " + msg);
        }
        return Status::Ok();
    }
};

struct MetalBufferImpl {
    id<MTLBuffer>     mtl_buffer              = nil;
    ResidencyManager* residency               = nullptr;
    uint64_t          alloc_bytes             = 0;
    int32_t           shard_idx               = -1;    // -1 = in ephemeral set; 0..23 = persistent wired shard
    bool              unwired_only            = false; // True for alloc_unwired_shared (forbidden in persistent shards)
    bool              counted_ephemeral_wired = false; // True iff alloc_bytes is accounted in ephemeral_wired_bytes_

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

    // Pre-check whether `additional_bytes` of wired-eligible memory fit within `wired_budget_bytes_`.
    Status check_wired_budget(uint64_t additional_bytes) const;

    // Register newly created buffer in ephemeral residency. Wired-eligible buffers (!unwired_only)
    // are accounted against `wired_budget_bytes_` and rejected with OutOfMemory if over budget.
    Status register_ephemeral(MetalBufferImpl* buf);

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
        return total_wired_bytes_.load(std::memory_order_acquire);
    }

    uint64_t ephemeral_wired_bytes() const noexcept {
        return ephemeral_wired_bytes_.load(std::memory_order_acquire);
    }

    uint64_t total_wired_residency_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_wired_bytes_.load(std::memory_order_relaxed) +
               ephemeral_wired_bytes_.load(std::memory_order_relaxed);
    }

    void set_wired_budget_bytes_for_test(uint64_t budget_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        wired_budget_bytes_ = budget_bytes;
    }

private:
    mutable std::mutex         mu_;
    id<MTLDevice>              device_             = nil;
    uint64_t                   wired_budget_bytes_ = 0;
    std::atomic<uint64_t>      total_wired_bytes_{0};
    std::atomic<uint64_t>      ephemeral_wired_bytes_{0};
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

    // Internal accessors for src/metal/*.mm and unit tests
    id<MTLDevice>     mtl_device() const noexcept { return device_; }
    ResidencyManager& residency() noexcept { return *residency_; }
    void              set_wired_budget_bytes_for_test(uint64_t budget_bytes) noexcept {
        wired_budget_bytes_ = budget_bytes;
        if (residency_) residency_->set_wired_budget_bytes_for_test(budget_bytes);
    }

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

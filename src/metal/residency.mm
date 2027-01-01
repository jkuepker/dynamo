// src/metal/residency.mm — Sharded wired MTLResidencySet manager + unwired ephemeral residency
// for Apple M5 Max Metal 4 (`MTL4CommandQueue` + `MTL4CommandBuffer`).

#include "metal_internal.hpp"

namespace dynamo {

MetalBufferImpl::~MetalBufferImpl() {
    if (residency != nullptr && mtl_buffer != nil) {
        residency->unregister_buffer(this);
    }
    mtl_buffer = nil;
}

ResidencyManager::~ResidencyManager() {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
            if (state_.shards[i] != nil) {
                if ((active_shard_mask_ & (1u << i)) != 0u) {
                    [state_.shards[i] endResidency];
                }
                [state_.shards[i] removeAllAllocations];
                [state_.shards[i] commit];
                state_.shards[i] = nil;
            }
            shard_ptrs_[i].clear();
        }
        if (state_.ephemeral_set != nil) {
            [state_.ephemeral_set removeAllAllocations];
            [state_.ephemeral_set commit];
            state_.ephemeral_set = nil;
        }
        ephemeral_ptrs_.clear();
        total_wired_bytes_.store(0, std::memory_order_relaxed);
        ephemeral_wired_bytes_.store(0, std::memory_order_relaxed);
    }
}

Status ResidencyManager::init(id<MTLDevice> device, uint64_t wired_budget_bytes) {
    if (device == nil) {
        return Status::Err(ErrorCode::InvalidArgument, "ResidencyManager::init received nil MTLDevice");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        device_ = device;
        wired_budget_bytes_ = wired_budget_bytes;

        NSError* err = nil;
        MTLResidencySetDescriptor* eph_desc = [[MTLResidencySetDescriptor alloc] init];
        eph_desc.label = @"dynamo.residency.ephemeral";
        eph_desc.initialCapacity = 128;
        state_.ephemeral_set = [device_ newResidencySetWithDescriptor:eph_desc error:&err];
        if (state_.ephemeral_set == nil) {
            std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
            return Status::Err(ErrorCode::BackendError, "Failed to create ephemeral MTLResidencySet: " + msg);
        }

        for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = [NSString stringWithFormat:@"dynamo.residency.shard.%u", i];
            desc.initialCapacity = 32;
            err = nil;
            state_.shards[i] = [device_ newResidencySetWithDescriptor:desc error:&err];
            if (state_.shards[i] == nil) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
                return Status::Err(ErrorCode::BackendError,
                                   "Failed to create MTLResidencySet shard " + std::to_string(i) + ": " + msg);
            }
            state_.shard_dirty[i] = false;
            state_.shard_bytes[i] = 0;
        }
    }
    return Status::Ok();
}

Status ResidencyManager::check_wired_budget(uint64_t additional_bytes) const {
    if (additional_bytes == 0) return Status::Ok();
    std::lock_guard<std::mutex> lock(mu_);
    if (wired_budget_bytes_ == 0) return Status::Ok();
    const uint64_t cur_shard = total_wired_bytes_.load(std::memory_order_relaxed);
    const uint64_t cur_eph   = ephemeral_wired_bytes_.load(std::memory_order_relaxed);
    const uint64_t cur_total = (cur_shard > UINT64_MAX - cur_eph) ? UINT64_MAX : (cur_shard + cur_eph);
    if (additional_bytes > wired_budget_bytes_ || cur_total > wired_budget_bytes_ - additional_bytes) {
        return Status::Err(ErrorCode::OutOfMemory,
                           "Wired allocation (" + std::to_string(additional_bytes) +
                               " B) plus current wired residency (" + std::to_string(cur_total) +
                               " B) exceeds wired_budget_bytes (" + std::to_string(wired_budget_bytes_) + " B)");
    }
    return Status::Ok();
}

Status ResidencyManager::register_ephemeral(MetalBufferImpl* buf) {
    if (buf == nullptr || buf->mtl_buffer == nil) return Status::Ok();
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        if (buf->shard_idx >= 0) {
            return Status::Ok();
        }
        void* key = (__bridge void*)buf->mtl_buffer;
        if (!buf->unwired_only && wired_budget_bytes_ > 0 && ephemeral_ptrs_.find(key) == ephemeral_ptrs_.end()) {
            const uint64_t cur_shard = total_wired_bytes_.load(std::memory_order_relaxed);
            const uint64_t cur_eph   = ephemeral_wired_bytes_.load(std::memory_order_relaxed);
            const uint64_t cur_total = (cur_shard > UINT64_MAX - cur_eph) ? UINT64_MAX : (cur_shard + cur_eph);
            if (buf->alloc_bytes > wired_budget_bytes_ || cur_total > wired_budget_bytes_ - buf->alloc_bytes) {
                return Status::Err(ErrorCode::OutOfMemory,
                                   "Ephemeral wired buffer (" + std::to_string(buf->alloc_bytes) +
                                       " B) plus current wired residency (" + std::to_string(cur_total) +
                                       " B) exceeds wired_budget_bytes (" + std::to_string(wired_budget_bytes_) +
                                       " B)");
            }
        }
        buf->residency = this;
        buf->shard_idx = -1;
        if (ephemeral_ptrs_.insert(key).second) {
            [state_.ephemeral_set addAllocation:buf->mtl_buffer];
            state_.ephemeral_dirty = true;
            if (!buf->unwired_only) {
                buf->counted_ephemeral_wired = true;
                ephemeral_wired_bytes_.fetch_add(buf->alloc_bytes, std::memory_order_relaxed);
            }
        }
    }
    return Status::Ok();
}

void ResidencyManager::unregister_buffer(MetalBufferImpl* buf) noexcept {
    if (buf == nullptr || buf->mtl_buffer == nil) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        void* key = (__bridge void*)buf->mtl_buffer;
        if (buf->shard_idx < 0) {
            if (ephemeral_ptrs_.erase(key) > 0) {
                if (state_.ephemeral_set != nil) {
                    [state_.ephemeral_set removeAllocation:buf->mtl_buffer];
                    state_.ephemeral_dirty = true;
                }
                if (buf->counted_ephemeral_wired) {
                    const uint64_t prev = ephemeral_wired_bytes_.load(std::memory_order_relaxed);
                    ephemeral_wired_bytes_.store(prev >= buf->alloc_bytes ? (prev - buf->alloc_bytes) : 0,
                                                 std::memory_order_relaxed);
                    buf->counted_ephemeral_wired = false;
                }
            }
        } else {
            const uint32_t s = static_cast<uint32_t>(buf->shard_idx);
            if (s < kMaxResidencyShards && shard_ptrs_[s].erase(key) > 0) {
                if (state_.shards[s] != nil) {
                    [state_.shards[s] removeAllocation:buf->mtl_buffer];
                    state_.shard_dirty[s] = true;
                }
                if (state_.shard_bytes[s] >= buf->alloc_bytes) {
                    state_.shard_bytes[s] -= buf->alloc_bytes;
                } else {
                    state_.shard_bytes[s] = 0;
                }
                const uint64_t prev = total_wired_bytes_.load(std::memory_order_relaxed);
                total_wired_bytes_.store(prev >= buf->alloc_bytes ? (prev - buf->alloc_bytes) : 0,
                                         std::memory_order_relaxed);
            }
            buf->shard_idx = -1;
        }
        buf->residency = nullptr;
    }
}

Status ResidencyManager::add_to_shard(uint32_t shard_idx, const MetalBuffer& buf) {
    if (shard_idx >= kMaxResidencyShards) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Residency shard index " + std::to_string(shard_idx) +
                               " exceeds kMaxResidencyShards (" + std::to_string(kMaxResidencyShards) + ")");
    }
    if (!buf.valid() || buf.impl->mtl_buffer == nil) {
        return Status::Err(ErrorCode::InvalidArgument, "Cannot add invalid MetalBuffer to residency shard");
    }
    if (buf.impl->unwired_only) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Buffer created with alloc_unwired_shared cannot be wired into persistent residency shards");
    }

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        MetalBufferImpl* impl = buf.impl.get();
        void* key = (__bridge void*)impl->mtl_buffer;

        // Idempotent if already in the requested shard.
        if (impl->shard_idx == static_cast<int32_t>(shard_idx)) {
            return Status::Ok();
        }
        if (impl->shard_idx >= 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "MetalBuffer is already assigned to residency shard " +
                                   std::to_string(impl->shard_idx));
        }

        const uint64_t cur_shard = total_wired_bytes_.load(std::memory_order_relaxed);
        const uint64_t cur_eph   = ephemeral_wired_bytes_.load(std::memory_order_relaxed);
        const uint64_t cur_total = (cur_shard > UINT64_MAX - cur_eph) ? UINT64_MAX : (cur_shard + cur_eph);
        const uint64_t delta     = impl->counted_ephemeral_wired ? 0ULL : impl->alloc_bytes;
        if (wired_budget_bytes_ > 0 &&
            (delta > wired_budget_bytes_ || cur_total > wired_budget_bytes_ - delta)) {
            return Status::Err(ErrorCode::OutOfMemory,
                               "Wiring buffer (" + std::to_string(impl->alloc_bytes) +
                                   " B) exceeds wired_budget_bytes (" + std::to_string(wired_budget_bytes_) + " B)");
        }

        // Add to persistent shard and increment total_wired_bytes_ BEFORE decrementing
        // ephemeral_wired_bytes_ so concurrent readers of `wired_bytes() + ephemeral_wired_bytes()`
        // never observe a transient under-report dip.
        shard_ptrs_[shard_idx].insert(key);
        [state_.shards[shard_idx] addAllocation:impl->mtl_buffer];
        state_.shard_dirty[shard_idx] = true;
        state_.shard_bytes[shard_idx] += impl->alloc_bytes;
        impl->shard_idx = static_cast<int32_t>(shard_idx);
        impl->residency = this;
        total_wired_bytes_.store(cur_shard + impl->alloc_bytes, std::memory_order_release);

        // Remove from ephemeral set since persistent queue residency now covers it.
        if (ephemeral_ptrs_.erase(key) > 0 && state_.ephemeral_set != nil) {
            [state_.ephemeral_set removeAllocation:impl->mtl_buffer];
            state_.ephemeral_dirty = true;
        }
        if (impl->counted_ephemeral_wired) {
            ephemeral_wired_bytes_.store(cur_eph >= impl->alloc_bytes ? (cur_eph - impl->alloc_bytes) : 0,
                                         std::memory_order_release);
            impl->counted_ephemeral_wired = false;
        }
    }
    return Status::Ok();
}

Status ResidencyManager::commit_shards() {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        bool any_changed = false;
        for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
            if (!state_.shard_dirty[i]) continue;
            [state_.shards[i] commit];
            state_.shard_dirty[i] = false;
            any_changed = true;

            const bool has_allocs = !shard_ptrs_[i].empty();
            const uint32_t bit = (1u << i);
            if (has_allocs && (active_shard_mask_ & bit) == 0u) {
                [state_.shards[i] requestResidency];
                active_shard_mask_ |= bit;
            } else if (!has_allocs && (active_shard_mask_ & bit) != 0u) {
                [state_.shards[i] endResidency];
                active_shard_mask_ &= ~bit;
            }
        }
        if (state_.ephemeral_dirty && state_.ephemeral_set != nil) {
            [state_.ephemeral_set commit];
            state_.ephemeral_dirty = false;
        }
        if (any_changed) {
            ++committed_gen_;
        }
    }
    return Status::Ok();
}

void ResidencyManager::sync_queue_residency(id<MTL4CommandQueue> queue,
                                            uint64_t* stream_seen_gen,
                                            uint32_t* stream_attached_mask) {
    if (queue == nil || stream_seen_gen == nullptr || stream_attached_mask == nullptr) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        // Auto-commit any dirty shards so callers never hit unmapped GPU addresses.
        for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
            if (!state_.shard_dirty[i]) continue;
            [state_.shards[i] commit];
            state_.shard_dirty[i] = false;
            const uint32_t bit = (1u << i);
            if (!shard_ptrs_[i].empty()) {
                if ((active_shard_mask_ & bit) == 0u) {
                    [state_.shards[i] requestResidency];
                    active_shard_mask_ |= bit;
                }
            } else if ((active_shard_mask_ & bit) != 0u) {
                [state_.shards[i] endResidency];
                active_shard_mask_ &= ~bit;
            }
            ++committed_gen_;
        }

        if (*stream_seen_gen == committed_gen_) return;

        const uint32_t prev_mask = *stream_attached_mask;
        const uint32_t to_add    = active_shard_mask_ & ~prev_mask;
        const uint32_t to_remove = prev_mask & ~active_shard_mask_;

        if (to_remove != 0u) {
            id<MTLResidencySet> rem_sets[kMaxResidencyShards];
            NSUInteger rem_count = 0;
            for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
                if ((to_remove & (1u << i)) != 0u) {
                    rem_sets[rem_count++] = state_.shards[i];
                }
            }
            if (rem_count > 0) {
                [queue removeResidencySets:rem_sets count:rem_count];
            }
        }

        if (to_add != 0u) {
            id<MTLResidencySet> add_sets[kMaxResidencyShards];
            NSUInteger add_count = 0;
            for (uint32_t i = 0; i < kMaxResidencyShards; ++i) {
                if ((to_add & (1u << i)) != 0u) {
                    add_sets[add_count++] = state_.shards[i];
                }
            }
            if (add_count > 0) {
                [queue addResidencySets:add_sets count:add_count];
            }
        }

        *stream_attached_mask = active_shard_mask_;
        *stream_seen_gen = committed_gen_;
    }
}

void ResidencyManager::attach_ephemeral_to_command_buffer(id<MTL4CommandBuffer> cb) {
    if (cb == nil) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(mu_);
        if (state_.ephemeral_set == nil) return;
        if (state_.ephemeral_dirty) {
            [state_.ephemeral_set commit];
            state_.ephemeral_dirty = false;
        }
        if (!ephemeral_ptrs_.empty()) {
            [cb useResidencySet:state_.ephemeral_set];
        }
    }
}

} // namespace dynamo

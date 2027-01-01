// src/metal/command_stream.mm — Unified Metal 4 Compute/Blit/Indirect Command Stream
//
// Implements `MetalCommandStream` (`include/dynamo/metal_ctx.hpp`) on Apple M5 Max:
//   - `MTL4CommandQueue` with queue-bound sharded `MTLResidencySet`s (`<=24` shards)
//   - Triple-buffered `MTL4CommandAllocator` ring + reusable `MTL4CommandBuffer`s
//   - SINGLE `MTL4ComputeCommandEncoder` per frame mixing Compute + Blit + Indirect Dispatch
//   - Intra-pass `StageBarrier` (`barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:`)
//   - `MTL4ArgumentTable` (`<=31` raw 64-bit `MTLGPUAddress` slots) enforcing locked shader ABI (#39):
//       1) `buffers[0..num_buffers-1]` -> `[[buffer(0)]] .. [[buffer(num_buffers-1)]]`
//       2) `inline_params` (`inline_bytes > 0`) -> 64 B-aligned constant slab at `[[buffer(num_buffers)]]`
//       3) `threadgroup_mem_bytes > 0` -> 16 B-aligned `[[threadgroup(0)]]`
//       4) Invalid optional `!buffers[i].valid()` -> resident zeroed dummy buffer (never null GPU VA)
//   - In-stream `MTLSharedEvent` frame completion & async NVMe IO wait/signal + `MTL4CommitFeedback` timing.

#include "metal_internal.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <thread>
#include <time.h>

namespace dynamo {

namespace {

inline constexpr uint64_t kInlineConstSlabBytes  = 2ULL * 1024ULL * 1024ULL; // 2 MiB per ring slot (>8K dispatches)
inline constexpr uint64_t kInlineConstAlign      = 64ULL;                    // 64 B constant address alignment
inline constexpr uint64_t kDummyZeroBytes        = kDynamoPageAlign;         // 16 KiB zeroed guard buffer
inline constexpr uint64_t kWaitTimeoutMs         = 30000ULL;                 // 30 s per wait slice
inline constexpr uint64_t kFeedbackWaitTimeoutMs = 500ULL;                   // bounded wait for MTL4CommitFeedback

struct AllocatorRingSlot {
    id<MTL4CommandAllocator> allocator            = nil;
    id<MTL4CommandBuffer>    cmd_buf              = nil;
    MetalBuffer              inline_slab;
    std::vector<MetalBuffer> overflow_slabs;
    uint64_t                 inline_offset        = 0;
    uint64_t                 inflight_event_value = 0;
};

class ConcreteMetalCommandStream final : public MetalCommandStream {
public:
    ConcreteMetalCommandStream() = default;
    ~ConcreteMetalCommandStream() override {
        @autoreleasepool {
            if (in_frame_) {
                if (enc_ != nil) {
                    [enc_ endEncoding];
                    enc_ = nil;
                }
                in_frame_ = false;
            }
            const uint64_t last_sig = next_signal_value_.load(std::memory_order_acquire);
            if (last_sig > 0 && frame_event_ != nil) {
                (void)[frame_event_ waitUntilSignaledValue:last_sig timeoutMS:5000];
            }
            for (auto& s : ring_) {
                s.overflow_slabs.clear();
                s.inline_slab = MetalBuffer{};
                s.cmd_buf = nil;
                s.allocator = nil;
            }
            dummy_zero_buf_ = MetalBuffer{};
            arg_table_ = nil;
            enc_ = nil;
            io_event_ = nil;
            frame_event_ = nil;
            queue_ = nil;
        }
    }

    Status init(MetalDevice& device, uint32_t max_arg_buffers) {
        cdev_ = dynamic_cast<ConcreteMetalDevice*>(&device);
        if (cdev_ == nullptr || cdev_->mtl_device() == nil) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "MetalCommandStream::create requires a valid ConcreteMetalDevice");
        }
        if (max_arg_buffers > kMaxArgTableSlots) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "max_arg_buffers (" + std::to_string(max_arg_buffers) +
                                   ") exceeds Metal 4 limit (" + std::to_string(kMaxArgTableSlots) + ")");
        }

        telemetry_ = std::make_shared<StreamTelemetry>();
        id<MTLDevice> dev = cdev_->mtl_device();

        @autoreleasepool {
            NSError* err = nil;
            MTL4CommandQueueDescriptor* q_desc = [[MTL4CommandQueueDescriptor alloc] init];
            q_desc.label = @"dynamo.mtl4.queue";
            queue_ = [dev newMTL4CommandQueueWithDescriptor:q_desc error:&err];
            if (queue_ == nil) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
                return Status::Err(ErrorCode::BackendError, "newMTL4CommandQueueWithDescriptor failed: " + msg);
            }

            MTL4ArgumentTableDescriptor* at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
            at_desc.label = @"dynamo.mtl4.arg_table";
            // Always provision all 31 hardware buffer slots so fused kernels up to 31 slots never fault.
            at_desc.maxBufferBindCount = kMaxArgTableSlots;
            at_desc.maxTextureBindCount = 0;
            at_desc.maxSamplerStateBindCount = 0;
            at_desc.initializeBindings = YES;
            at_desc.supportAttributeStrides = NO;

            err = nil;
            arg_table_ = [dev newArgumentTableWithDescriptor:at_desc error:&err];
            if (arg_table_ == nil) {
                std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
                return Status::Err(ErrorCode::BackendError, "newArgumentTableWithDescriptor failed: " + msg);
            }

            frame_event_ = [dev newSharedEvent];
            io_event_ = [dev newSharedEvent];
            if (frame_event_ == nil || io_event_ == nil) {
                return Status::Err(ErrorCode::BackendError, "Failed to create MTLSharedEvent instances");
            }
            frame_event_.label = @"dynamo.event.frame";
            io_event_.label = @"dynamo.event.io";
            frame_event_.signaledValue = 0;
            io_event_.signaledValue = 0;

            // Allocate zeroed dummy guard buffer for optional `!valid()` BufferViews (ABI Rule #4).
            Status st = device.alloc_shared(kDummyZeroBytes, kDynamoPageAlign, &dummy_zero_buf_);
            if (!st.ok()) return st;
            std::memset(dummy_zero_buf_.host_ptr, 0, static_cast<size_t>(kDummyZeroBytes));
            (void)device.add_to_residency_shard(0, dummy_zero_buf_);

            for (uint32_t slot = 0; slot < kMaxArgTableSlots; ++slot) {
                [arg_table_ setAddress:static_cast<MTLGPUAddress>(dummy_zero_buf_.gpu_addr) atIndex:slot];
            }

            // Initialize triple-buffered command allocators, reusable command buffers, and constant slabs.
            for (uint32_t i = 0; i < kCommandAllocatorRing; ++i) {
                MTL4CommandAllocatorDescriptor* ca_desc = [[MTL4CommandAllocatorDescriptor alloc] init];
                ca_desc.label = [NSString stringWithFormat:@"dynamo.mtl4.allocator.%u", i];
                err = nil;
                ring_[i].allocator = [dev newCommandAllocatorWithDescriptor:ca_desc error:&err];
                if (ring_[i].allocator == nil) {
                    std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
                    return Status::Err(ErrorCode::BackendError, "newCommandAllocatorWithDescriptor failed: " + msg);
                }

                ring_[i].cmd_buf = [dev newCommandBuffer];
                if (ring_[i].cmd_buf == nil) {
                    return Status::Err(ErrorCode::BackendError, "MTLDevice newCommandBuffer failed");
                }
                ring_[i].cmd_buf.label = [NSString stringWithFormat:@"dynamo.mtl4.cb.%u", i];

                st = device.alloc_shared(kInlineConstSlabBytes, kDynamoPageAlign, &ring_[i].inline_slab);
                if (!st.ok()) return st;
                (void)device.add_to_residency_shard(0, ring_[i].inline_slab);
            }

            st = device.commit_residency_shards();
            if (!st.ok()) return st;
            cdev_->residency().sync_queue_residency(queue_, &seen_residency_gen_, &attached_shard_mask_);
        }
        return Status::Ok();
    }

    Status begin_frame() override {
        if (in_frame_) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "MetalCommandStream::begin_frame called while frame is already open");
        }

        const uint32_t slot_idx = static_cast<uint32_t>(frame_index_ % kCommandAllocatorRing);
        AllocatorRingSlot& slot = ring_[slot_idx];

        // Ensure all GPU commands backed by this allocator slot have completed before resetting it.
        if (slot.inflight_event_value > 0) {
            Status st = wait_event(slot.inflight_event_value);
            if (!st.ok()) return st;
            slot.inflight_event_value = 0;
        }

        @autoreleasepool {
            slot.overflow_slabs.clear();
            slot.inline_offset = 0;
            [slot.allocator reset];

            cdev_->residency().sync_queue_residency(queue_, &seen_residency_gen_, &attached_shard_mask_);

            [slot.cmd_buf beginCommandBufferWithAllocator:slot.allocator];
            cdev_->residency().attach_ephemeral_to_command_buffer(slot.cmd_buf);

            enc_ = [slot.cmd_buf computeCommandEncoder];
            if (enc_ == nil) {
                [slot.cmd_buf endCommandBuffer];
                [slot.allocator reset];
                return Status::Err(ErrorCode::BackendError,
                                   "MTL4CommandBuffer computeCommandEncoder returned nil");
            }
            enc_.label = @"dynamo.mtl4.unified_compute_encoder";
            [enc_ setArgumentTable:arg_table_];

            active_slot_ = slot_idx;
            dispatches_in_frame_ = 0;
            last_pso_ = nil;
            frame_error_ = Status::Ok();
            in_frame_ = true;
        }
        return Status::Ok();
    }

    void wait_io_event_on_gpu(uint64_t io_event_value) override {
        if (io_event_value == 0) return;
        if (in_frame_) {
            has_pending_io_wait_ = true;
            pending_io_wait_value_ = std::max(pending_io_wait_value_, io_event_value);
        } else {
            @autoreleasepool {
                [queue_ waitForEvent:io_event_ value:io_event_value];
            }
        }
    }

    void signal_io_event_from_cpu(uint64_t io_event_value) override {
        @autoreleasepool {
            if (io_event_ != nil && io_event_.signaledValue < io_event_value) {
                io_event_.signaledValue = io_event_value;
            }
        }
    }

    void set_arg_address(uint32_t slot, uint64_t gpu_addr) override {
        if (slot >= kMaxArgTableSlots || arg_table_ == nil) return;
        const uint64_t safe_addr = (gpu_addr != 0) ? gpu_addr : dummy_zero_buf_.gpu_addr;
        [arg_table_ setAddress:static_cast<MTLGPUAddress>(safe_addr) atIndex:slot];
    }

    void dispatch_threadgroups(
        const MetalPipeline& pipeline,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z,
        const BufferView* buffers, uint32_t num_buffers,
        const void* inline_params, uint32_t inline_bytes,
        uint32_t threadgroup_mem_bytes) override {
        if (!in_frame_ || enc_ == nil || !frame_error_.ok() || !pipeline.valid() || pipeline.impl->pso == nil) return;
        if (grid_x == 0 || grid_y == 0 || grid_z == 0 || tg_x == 0 || tg_y == 0 || tg_z == 0) return;

        if (!bind_dispatch_state(pipeline, buffers, num_buffers, inline_params, inline_bytes, threadgroup_mem_bytes)) {
            return;
        }

        [enc_ dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
             threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
        ++dispatches_in_frame_;
    }

    void dispatch_threadgroups_indirect(
        const MetalPipeline& pipeline,
        uint64_t indirect_args_gpu_addr,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        const BufferView* buffers, uint32_t num_buffers,
        const void* inline_params, uint32_t inline_bytes,
        uint32_t threadgroup_mem_bytes) override {
        if (!in_frame_ || enc_ == nil || !frame_error_.ok() || !pipeline.valid() || pipeline.impl->pso == nil) return;
        if (indirect_args_gpu_addr == 0 || tg_x == 0 || tg_y == 0 || tg_z == 0) return;

        if (!bind_dispatch_state(pipeline, buffers, num_buffers, inline_params, inline_bytes, threadgroup_mem_bytes)) {
            return;
        }

        [enc_ dispatchThreadgroupsWithIndirectBuffer:static_cast<MTLGPUAddress>(indirect_args_gpu_addr)
                               threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
        ++dispatches_in_frame_;
    }

    void stage_barrier(StageBarrier barrier) override {
        if (!in_frame_ || enc_ == nil || !frame_error_.ok()) return;
        MTLStages after_stages  = MTLStageDispatch;
        MTLStages before_stages = MTLStageDispatch;

        switch (barrier) {
            case StageBarrier::DispatchToDispatch:
                after_stages  = MTLStageDispatch;
                before_stages = MTLStageDispatch;
                break;
            case StageBarrier::BlitToDispatch:
                after_stages  = MTLStageBlit;
                before_stages = MTLStageDispatch;
                break;
            case StageBarrier::DispatchToBlit:
                after_stages  = MTLStageDispatch;
                before_stages = MTLStageBlit;
                break;
            case StageBarrier::AllToAll:
                after_stages  = (MTLStageDispatch | MTLStageBlit);
                before_stages = (MTLStageDispatch | MTLStageBlit);
                break;
        }

        [enc_ barrierAfterEncoderStages:after_stages
                    beforeEncoderStages:before_stages
                      visibilityOptions:MTL4VisibilityOptionDevice];
    }

    void copy_buffer(const BufferView& src, const BufferView& dst, uint64_t bytes) override {
        if (!in_frame_ || enc_ == nil || !frame_error_.ok() || bytes == 0) return;
        if (!src.valid() || !dst.valid()) return;
        if (src.buffer->mtl_buffer == nil || dst.buffer->mtl_buffer == nil) return;

        const uint64_t safe_bytes = std::min({bytes, src.size, dst.size});
        if (safe_bytes == 0) return;

        [enc_ copyFromBuffer:src.buffer->mtl_buffer
                sourceOffset:static_cast<NSUInteger>(src.offset)
                    toBuffer:dst.buffer->mtl_buffer
           destinationOffset:static_cast<NSUInteger>(dst.offset)
                        size:static_cast<NSUInteger>(safe_bytes)];
    }

    void fill_buffer(const BufferView& dst, uint64_t bytes, uint8_t value) override {
        if (!in_frame_ || enc_ == nil || !frame_error_.ok() || bytes == 0 || !dst.valid()) return;
        if (dst.buffer->mtl_buffer == nil) return;

        const uint64_t safe_bytes = std::min(bytes, dst.size);
        if (safe_bytes == 0) return;

        [enc_ fillBuffer:dst.buffer->mtl_buffer
                   range:NSMakeRange(static_cast<NSUInteger>(dst.offset),
                                     static_cast<NSUInteger>(safe_bytes))
                   value:value];
    }

    Status commit(uint64_t* out_signal_value) override {
        if (!in_frame_ || enc_ == nil) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "MetalCommandStream::commit called without an active frame");
        }

        if (!frame_error_.ok()) {
            @autoreleasepool {
                AllocatorRingSlot& slot = ring_[active_slot_];
                [enc_ endEncoding];
                enc_ = nil;
                last_pso_ = nil;
                [slot.cmd_buf endCommandBuffer];
                in_frame_ = false;
                has_pending_io_wait_ = false;
                pending_io_wait_value_ = 0;
            }
            if (out_signal_value != nullptr) {
                *out_signal_value = 0;
            }
            Status err = std::move(frame_error_);
            frame_error_ = Status::Ok();
            return err;
        }

        @autoreleasepool {
            AllocatorRingSlot& slot = ring_[active_slot_];
            [enc_ endEncoding];
            enc_ = nil;
            last_pso_ = nil;

            // Re-sync queue & ephemeral residency in case buffers/overflow slabs were allocated mid-frame.
            cdev_->residency().sync_queue_residency(queue_, &seen_residency_gen_, &attached_shard_mask_);
            cdev_->residency().attach_ephemeral_to_command_buffer(slot.cmd_buf);

            [slot.cmd_buf endCommandBuffer];
            in_frame_ = false;

            if (has_pending_io_wait_) {
                [queue_ waitForEvent:io_event_ value:pending_io_wait_value_];
                has_pending_io_wait_ = false;
                pending_io_wait_value_ = 0;
            }

            const uint64_t sig = next_signal_value_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            slot.inflight_event_value = sig;
            ++frame_index_;

            std::shared_ptr<StreamTelemetry> telem = telemetry_;
            const uint64_t fb_seq = sig;
            if (telem) {
                telem->mark_committed(fb_seq);
            }
            MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                if (telem == nullptr) return;
                bool has_err = false;
                std::string err_msg;
                double dur_us = 0.0;
                if (feedback != nil) {
                    if (feedback.error != nil) {
                        has_err = true;
                        err_msg = std::string([[feedback.error localizedDescription] UTF8String]);
                    }
                    const double start_s = static_cast<double>(feedback.GPUStartTime);
                    const double end_s   = static_cast<double>(feedback.GPUEndTime);
                    if (end_s >= start_s && end_s > 0.0) {
                        dur_us = (end_s - start_s) * 1.0e6;
                    }
                }
                telem->deliver_feedback(fb_seq, has_err, err_msg, dur_us);
            }];

            id<MTL4CommandBuffer> cbs[1] = {slot.cmd_buf};
            [queue_ commit:cbs count:1 options:opts];
            [queue_ signalEvent:frame_event_ value:sig];

            if (out_signal_value != nullptr) {
                *out_signal_value = sig;
            }
        }
        return Status::Ok();
    }

    Status wait_event(uint64_t event_value) override {
        if (event_value == 0) return Status::Ok();
        auto record_waited = [&]() {
            if (telemetry_) {
                uint64_t prev = telemetry_->waited_seq.load(std::memory_order_relaxed);
                while (prev < event_value &&
                       !telemetry_->waited_seq.compare_exchange_weak(prev, event_value, std::memory_order_release)) {}
            }
        };
        if (completed_event_value() >= event_value) {
            record_waited();
            wait_for_feedback(event_value);
            return check_gpu_error();
        }

        @autoreleasepool {
            const BOOL signaled = [frame_event_ waitUntilSignaledValue:event_value timeoutMS:kWaitTimeoutMs];
            if (!signaled && completed_event_value() < event_value) {
                Status err_st = check_gpu_error();
                if (!err_st.ok()) return err_st;
                return Status::Err(ErrorCode::BackendError,
                                   "Timed out waiting for Metal 4 frame MTLSharedEvent value " +
                                       std::to_string(event_value));
            }
        }
        record_waited();
        wait_for_feedback(event_value);
        return check_gpu_error();
    }

    uint64_t completed_event_value() const noexcept override {
        if (frame_event_ == nil) return 0;
        uint64_t cur = cached_completed_val_.load(std::memory_order_acquire);
        const uint64_t next_sig = next_signal_value_.load(std::memory_order_acquire);
        if (cur >= next_sig) {
            return cur;
        }
        const uint64_t live = static_cast<uint64_t>(frame_event_.signaledValue);
        while (live > cur &&
               !cached_completed_val_.compare_exchange_weak(
                   cur, live, std::memory_order_acq_rel, std::memory_order_acquire)) {}
        return std::max(cur, live);
    }

    double last_gpu_duration_us() const noexcept override {
        if (!telemetry_) return 0.0;
        const uint64_t target = telemetry_->waited_seq.load(std::memory_order_acquire);
        if (target > 0) {
            wait_for_feedback(target);
        }
        return telemetry_->last_gpu_duration_us.load(std::memory_order_relaxed);
    }

    uint32_t dispatches_in_current_frame() const noexcept override {
        return dispatches_in_frame_;
    }

private:
    void wait_for_feedback(uint64_t event_value) const noexcept {
        if (telemetry_) {
            (void)telemetry_->wait_for_feedback(event_value, kFeedbackWaitTimeoutMs);
        }
    }

    Status check_gpu_error() {
        return telemetry_ ? telemetry_->consume_gpu_error() : Status::Ok();
    }

    uint64_t stage_inline_constants(const void* data, uint32_t bytes) {
        AllocatorRingSlot& slot = ring_[active_slot_];
        const uint64_t aligned_len = align_up_u64(bytes, kInlineConstAlign);

        if (slot.inline_offset + aligned_len <= slot.inline_slab.size) {
            uint8_t* dst = static_cast<uint8_t*>(slot.inline_slab.host_ptr) + slot.inline_offset;
            std::memcpy(dst, data, bytes);
            const uint64_t gpu_va = slot.inline_slab.gpu_addr + slot.inline_offset;
            slot.inline_offset += aligned_len;
            return gpu_va;
        }

        // Rare overflow path for ultra-large frames (>2 MiB inline params in a single step).
        const uint64_t chunk_bytes = std::max<uint64_t>(kInlineConstSlabBytes,
                                                        align_up_u64(aligned_len, kDynamoPageAlign));
        MetalBuffer extra;
        Status alloc_st = cdev_->alloc_shared(chunk_bytes, kDynamoPageAlign, &extra);
        if (!alloc_st.ok()) {
            if (frame_error_.ok()) {
                frame_error_ = Status::Err(
                    alloc_st.code == ErrorCode::Ok ? ErrorCode::OutOfMemory : alloc_st.code,
                    "MetalCommandStream: inline constant overflow allocation failed (" +
                        std::to_string(chunk_bytes) + " B): " + alloc_st.message);
            }
            return 0;
        }
        std::memcpy(extra.host_ptr, data, bytes);
        const uint64_t gpu_va = extra.gpu_addr;
        // Promote extra chunk to active slab for subsequent dispatches in this frame.
        slot.overflow_slabs.push_back(std::move(slot.inline_slab));
        slot.inline_slab = std::move(extra);
        slot.inline_offset = aligned_len;
        return gpu_va;
    }

    bool bind_dispatch_state(
        const MetalPipeline& pipeline,
        const BufferView* buffers, uint32_t num_buffers,
        const void* inline_params, uint32_t inline_bytes,
        uint32_t threadgroup_mem_bytes) {
        if (!frame_error_.ok()) return false;

        const uint32_t capped_bufs = std::min(num_buffers, kMaxArgTableSlots);
        uint64_t param_addr = 0;
        if (inline_params != nullptr && inline_bytes > 0 && capped_bufs < kMaxArgTableSlots) {
            param_addr = stage_inline_constants(inline_params, inline_bytes);
            if (param_addr == 0) {
                return false;
            }
        }

        id<MTLComputePipelineState> pso = pipeline.impl->pso;
        if (last_pso_ != pso) {
            [enc_ setComputePipelineState:pso];
            last_pso_ = pso;
        }

        for (uint32_t i = 0; i < capped_bufs; ++i) {
            const uint64_t addr = (buffers != nullptr && buffers[i].valid() && buffers[i].gpu_addr != 0)
                                      ? buffers[i].gpu_addr
                                      : dummy_zero_buf_.gpu_addr;
            [arg_table_ setAddress:static_cast<MTLGPUAddress>(addr) atIndex:i];
        }

        if (param_addr != 0) {
            [arg_table_ setAddress:static_cast<MTLGPUAddress>(param_addr) atIndex:capped_bufs];
        }

        if (threadgroup_mem_bytes > 0) {
            const NSUInteger tg_len = static_cast<NSUInteger>(align_up_u64(threadgroup_mem_bytes, 16));
            [enc_ setThreadgroupMemoryLength:tg_len atIndex:0];
        }
        return true;
    }

    ConcreteMetalDevice*                              cdev_                 = nullptr;
    id<MTL4CommandQueue>                              queue_                = nil;
    id<MTL4ArgumentTable>                             arg_table_            = nil;
    id<MTL4ComputeCommandEncoder>                     enc_                  = nil;
    id<MTLComputePipelineState>                       last_pso_             = nil;
    id<MTLSharedEvent>                                frame_event_          = nil;
    id<MTLSharedEvent>                                io_event_             = nil;
    MetalBuffer                                       dummy_zero_buf_;
    std::array<AllocatorRingSlot, kCommandAllocatorRing> ring_{};

    uint64_t                                          seen_residency_gen_   = 0;
    uint32_t                                          attached_shard_mask_  = 0;
    uint32_t                                          active_slot_          = 0;
    uint64_t                                          frame_index_          = 0;
    std::atomic<uint64_t>                             next_signal_value_{0};
    mutable std::atomic<uint64_t>                     cached_completed_val_{0};
    uint32_t                                          dispatches_in_frame_  = 0;
    bool                                              in_frame_             = false;
    bool                                              has_pending_io_wait_  = false;
    uint64_t                                          pending_io_wait_value_ = 0;
    Status                                            frame_error_          = Status::Ok();
    std::shared_ptr<StreamTelemetry>                  telemetry_;
};

} // namespace

Status MetalCommandStream::create(MetalDevice& device,
                                  uint32_t max_arg_buffers,
                                  std::unique_ptr<MetalCommandStream>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "MetalCommandStream::create: out is null");
    }
    auto stream = std::make_unique<ConcreteMetalCommandStream>();
    Status st = stream->init(device, max_arg_buffers);
    if (!st.ok()) {
        return st;
    }
    *out = std::move(stream);
    return Status::Ok();
}

} // namespace dynamo

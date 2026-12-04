#pragma once

// include/dynamo/metal_ctx.hpp — Frozen Step-0 Pure-C++20 Interface to Metal 4 Runtime (src/metal/*.mm)
//
// Zero Objective-C / <Metal/Metal.h> leakage: every .cpp file can include this header cleanly.
// Backed by Metal 4 Host APIs (MTL4CommandQueue, MTL4CommandAllocator, MTL4CommandBuffer,
// MTL4ComputeCommandEncoder, MTL4ArgumentTable, MTLResidencySet, MTLSharedEvent) in src/metal/.

#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace dynamo {

// Opaque handles implemented in src/metal/*.mm
struct MetalBufferImpl;
struct MetalPipelineImpl;
struct MetalResidencyImpl;

struct BufferView {
    MetalBufferImpl* buffer   = nullptr;
    uint64_t         offset   = 0;
    uint64_t         size     = 0;
    void*            host_ptr = nullptr; // Non-null for StorageModeShared / no-copy mmap buffers
    uint64_t         gpu_addr = 0;       // MTLBuffer.gpuAddress + offset (for MTL4ArgumentTable / GPU pointers)

    bool valid() const noexcept { return buffer != nullptr && size > 0; }

    BufferView slice(uint64_t rel_offset, uint64_t len) const noexcept {
        return BufferView{
            buffer,
            offset + rel_offset,
            len,
            host_ptr ? static_cast<uint8_t*>(host_ptr) + rel_offset : nullptr,
            gpu_addr ? (gpu_addr + rel_offset) : 0,
        };
    }
};

struct MetalBuffer {
    std::shared_ptr<MetalBufferImpl> impl;
    uint64_t size     = 0;
    void*    host_ptr = nullptr;
    uint64_t gpu_addr = 0;

    bool valid() const noexcept { return impl != nullptr && size > 0; }

    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept {
        uint64_t actual = (len == UINT64_MAX) ? (size - off) : len;
        return BufferView{
            impl.get(),
            off,
            actual,
            host_ptr ? static_cast<uint8_t*>(host_ptr) + off : nullptr,
            gpu_addr ? (gpu_addr + off) : 0,
        };
    }
};

struct MetalPipeline {
    std::shared_ptr<MetalPipelineImpl> impl;
    uint32_t max_threads_per_threadgroup = 0;
    uint32_t thread_execution_width      = 32; // Apple GPU SIMD width = 32
    bool valid() const noexcept { return impl != nullptr; }
};

struct DeviceCapabilities {
    std::string name;
    uint64_t    recommended_working_set_bytes = 0;
    uint64_t    max_buffer_length             = 0;
    bool        supports_metal4               = false;
    bool        supports_nax                  = false; // Apple M5+ GPU Neural Accelerators
    bool        supports_bfloat16             = false;
};

inline constexpr uint32_t kMaxArgTableSlots      = 31; // Metal 4 MTL4ArgumentTable buffer bind cap
inline constexpr uint32_t kMaxResidencyShards    = 24; // <=24 queue-bound MTLResidencySet shards (prevents IOGPUMemory panics)
inline constexpr uint32_t kCommandAllocatorRing  = 3;  // Triple-buffered MTL4CommandAllocator ring

// Intra-pass stage barriers for single unified MTL4ComputeCommandEncoder (Compute + Blit + Indirect).
enum class StageBarrier : uint8_t {
    DispatchToDispatch = 0, // MTLStageDispatch -> MTLStageDispatch (MTL4VisibilityOptionDevice, ~1.03 us)
    BlitToDispatch     = 1, // MTLStageBlit     -> MTLStageDispatch
    DispatchToBlit     = 2, // MTLStageDispatch -> MTLStageBlit
    AllToAll           = 3, // Full compute + blit visibility barrier
};

// Metal 4 execution context: owns MTLDevice, MTLLibrary, pipeline cache, and sharded residency sets.
class MetalDevice {
public:
    virtual ~MetalDevice() = default;

    static Status create(std::unique_ptr<MetalDevice>* out);

    virtual const DeviceCapabilities& caps() const noexcept = 0;
    virtual uint64_t current_allocated_bytes() const noexcept = 0;
    virtual uint64_t wired_budget_bytes() const noexcept = 0; // Respects sysctl iogpu.wired_limit_mb

    // Load offline-compiled Metal 4.0 `.metallib` (zero JIT shader compilation at startup).
    virtual Status load_metallib(const std::string& path) = 0;

    // Retrieve (or specialize via function constants) a compute pipeline by shader function name.
    virtual Status get_pipeline(std::string_view fn_name, MetalPipeline* out) = 0;

    // Allocate unified-memory shared buffer (16 KiB or 128 B aligned; eligible for wired residency).
    virtual Status alloc_shared(uint64_t bytes, uint64_t alignment, MetalBuffer* out) = 0;

    // Allocate UNWIRED 16 KiB page-aligned buffer for dynamic L1 RAM / SSD staging pools
    // (excluded from wired MTLResidencySet shards to prevent macOS IOGPUMemory kernel panics).
    virtual Status alloc_unwired_shared(uint64_t bytes, MetalBuffer* out) = 0;

    // Allocate GPU-private buffer (e.g., private scratch if preferred).
    virtual Status alloc_private(uint64_t bytes, uint64_t alignment, MetalBuffer* out) = 0;

    // Zero-copy wrap a 16 KiB-aligned read-only mmap region (`newBufferWithBytesNoCopy`).
    // Caller opens fd with F_NOCACHE and keeps mmap alive until the returned MetalBuffer is destroyed.
    virtual Status wrap_mmap_readonly(void* page_aligned_ptr, uint64_t bytes, MetalBuffer* out) = 0;

    // Touch mapped weight buffer on GPU at startup to absorb the 160-220 ms macOS page-wiring stall.
    virtual Status warmup_wire_buffer(const BufferView& buf) = 0;

    // Pin a weight/arena buffer into sharded queue-bound MTLResidencySet (`shard_idx < kMaxResidencyShards`).
    virtual Status add_to_residency_shard(uint32_t shard_idx, const MetalBuffer& buf) = 0;
    virtual Status commit_residency_shards() = 0;
};

// Single-unified-encoder Metal 4 compute stream:
//   - MTL4CommandQueue (with queue-bound <=24 MTLResidencySets)
//   - Triple-buffered MTL4CommandAllocator ring + MTL4CommandBuffer
//   - SINGLE MTL4ComputeCommandEncoder per forward step mixing Compute + Blit + Indirect!
//   - MTL4ArgumentTable (<=31 raw 64-bit MTLGPUAddress slots; zero per-op ObjC retain/hazard tax)
//   - In-stream MTLSharedEvent signal/wait (for lock-free UM token ring & layer-pipelined SSD IO!)
class MetalCommandStream {
public:
    virtual ~MetalCommandStream() = default;

    static Status create(MetalDevice& device, uint32_t max_arg_buffers, std::unique_ptr<MetalCommandStream>* out);

    // Begin a new command buffer / unified MTL4ComputeCommandEncoder frame (single CB per step!).
    virtual Status begin_frame() = 0;

    // Queue-level GPU wait on an external MTLSharedEvent (e.g., NVMe pread threads finishing prelude visits 0..5).
    virtual void wait_io_event_on_gpu(uint64_t io_event_value) = 0;
    virtual void signal_io_event_from_cpu(uint64_t io_event_value) = 0;

    // Direct raw 64-bit GPU address poke into MTL4ArgumentTable slot [0..30].
    virtual void set_arg_address(uint32_t slot, uint64_t gpu_addr) = 0;

    // Encode a compute dispatch binding `buffers[0..num_buffers-1]` into MTL4ArgumentTable and inline bytes.
    virtual void dispatch_threadgroups(
        const MetalPipeline& pipeline,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z,
        const BufferView* buffers, uint32_t num_buffers,
        const void* inline_params, uint32_t inline_bytes,
        uint32_t threadgroup_mem_bytes = 0) = 0;

    // Indirect dispatch via raw MTLGPUAddress (`dispatchThreadgroupsWithIndirectBuffer:MTLGPUAddress`).
    virtual void dispatch_threadgroups_indirect(
        const MetalPipeline& pipeline,
        uint64_t indirect_args_gpu_addr,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        const BufferView* buffers, uint32_t num_buffers,
        const void* inline_params, uint32_t inline_bytes,
        uint32_t threadgroup_mem_bytes = 0) = 0;

    // Intra-pass Metal 4 barrier inside the SAME MTL4ComputeCommandEncoder (zero encoder switch!).
    virtual void stage_barrier(StageBarrier barrier = StageBarrier::DispatchToDispatch) = 0;

    // In-encoder blit copy/fill (`MTL4ComputeCommandEncoder` natively supports blit without ending encoder!).
    virtual void copy_buffer(const BufferView& src, const BufferView& dst, uint64_t bytes) = 0;
    virtual void fill_buffer(const BufferView& dst, uint64_t bytes, uint8_t value) = 0;

    // Commit current frame and signal monotonically increasing MTLSharedEvent value.
    virtual Status commit(uint64_t* out_signal_value = nullptr) = 0;

    // Wait on CPU until `event_value` completes on GPU (returns immediately if already complete).
    virtual Status wait_event(uint64_t event_value) = 0;

    // Non-blocking check for lock-free streaming token-ring polling.
    virtual uint64_t completed_event_value() const noexcept = 0;

    // Profiling telemetry for the most recently completed command buffer.
    virtual double   last_gpu_duration_us() const noexcept = 0;
    virtual uint32_t dispatches_in_current_frame() const noexcept = 0;
};

// Pre-allocated static unified-memory arena (zero runtime malloc/Metal alloc during serving!).
class MemoryArena {
public:
    virtual ~MemoryArena() = default;

    static Status create(MetalDevice& device, uint64_t capacity_bytes, std::unique_ptr<MemoryArena>* out);

    // Bump-allocate a 128 B-aligned sub-view from the static arena.
    virtual Status alloc(uint64_t bytes, uint64_t alignment, BufferView* out) = 0;
    virtual void   reset() noexcept = 0; // Reset transient scratch offset between passes
    virtual uint64_t used_bytes() const noexcept = 0;
    virtual uint64_t capacity_bytes() const noexcept = 0;
};

// Lock-free unified-memory token feedback ring buffer (GPU writes verified token IDs, CPU streams SSE).
struct alignas(64) TokenFeedbackSlot {
    int32_t  token_ids[kDsparkMaxDraft + 1]; // Up to 8 accepted+bonus tokens per verify step
    uint32_t num_emitted;                    // 1..8
    uint32_t seq_id;
    uint32_t step_index;
    uint32_t flags;                          // bit 0 = EOS hit, bit 1 = ready
    uint64_t gpu_timestamp_ns;
};
static_assert(sizeof(TokenFeedbackSlot) == 64, "TokenFeedbackSlot fits in one 64 B cache line");

} // namespace dynamo

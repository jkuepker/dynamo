// src/metal/memory_arena.mm — Static pre-allocated unified-memory bump arena
// (128 B tensor-aligned sub-allocations, zero runtime malloc/MTLBuffer churn).

#include "metal_internal.hpp"

namespace dynamo {

namespace {

class ConcreteMemoryArena final : public MemoryArena {
public:
    ConcreteMemoryArena() = default;
    ~ConcreteMemoryArena() override = default;

    Status init(MetalDevice& device, uint64_t capacity_bytes) {
        if (capacity_bytes == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::create: capacity_bytes must be > 0");
        }
        const uint64_t aligned_cap = align_up_u64(capacity_bytes, kDynamoPageAlign);
        Status st = device.alloc_shared(aligned_cap, kDynamoPageAlign, &backing_);
        if (!st.ok()) {
            return st;
        }
        // Trim logical size to requested capacity while keeping 16 KiB backing page alignment.
        capacity_ = capacity_bytes;
        offset_ = 0;

        // Wire static scratch arena into shard 0 if within wired budget (idempotent).
        Status wire_st = device.add_to_residency_shard(0, backing_);
        if (wire_st.ok()) {
            (void)device.commit_residency_shards();
        }
        return Status::Ok();
    }

    Status alloc(uint64_t bytes, uint64_t alignment, BufferView* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::alloc: out is null");
        }
        if (bytes == 0) {
            *out = BufferView{};
            return Status::Ok();
        }
        const uint64_t eff_align = (alignment == 0) ? kDynamoTensorAlign : alignment;
        if (!is_pow2_u64(eff_align)) {
            return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::alloc: alignment must be a power of 2");
        }

        const uint64_t start = align_up_u64(offset_, eff_align);
        if (start > capacity_ || bytes > (capacity_ - start)) {
            return Status::Err(ErrorCode::OutOfMemory,
                               "MemoryArena exhausted: requested " + std::to_string(bytes) +
                                   " B at offset " + std::to_string(start) +
                                   " / capacity " + std::to_string(capacity_) + " B");
        }

        offset_ = start + bytes;
        *out = backing_.view(start, bytes);
        return Status::Ok();
    }

    void reset() noexcept override { offset_ = 0; }

    uint64_t used_bytes() const noexcept override { return offset_; }

    uint64_t capacity_bytes() const noexcept override { return capacity_; }

private:
    MetalBuffer backing_;
    uint64_t    capacity_ = 0;
    uint64_t    offset_   = 0;
};

} // namespace

Status MemoryArena::create(MetalDevice& device, uint64_t capacity_bytes, std::unique_ptr<MemoryArena>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "MemoryArena::create: out is null");
    }
    auto arena = std::make_unique<ConcreteMemoryArena>();
    Status st = arena->init(device, capacity_bytes);
    if (!st.ok()) {
        return st;
    }
    *out = std::move(arena);
    return Status::Ok();
}

} // namespace dynamo

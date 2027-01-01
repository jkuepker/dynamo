// src/metal/device.mm — Metal 4 Device initialization, capability detection (M5 NAX / Metal 4),
// offline `.metallib` loader & thread-safe pipeline cache, buffer allocators, and startup wiring.

#include "metal_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/sysctl.h>

namespace dynamo {

namespace {

uint64_t query_iogpu_wired_limit_bytes(uint64_t recommended_working_set) noexcept {
    uint64_t wired_mb = 0;
    size_t len = sizeof(wired_mb);
    uint32_t wired_mb_u32 = 0;
    size_t len32 = sizeof(wired_mb_u32);

    if (sysctlbyname("iogpu.wired_limit_mb", &wired_mb, &len, nullptr, 0) == 0 && wired_mb > 0) {
        const uint64_t sysctl_bytes = wired_mb * 1024ULL * 1024ULL;
        return recommended_working_set > 0 ? std::min(recommended_working_set, sysctl_bytes) : sysctl_bytes;
    }
    if (sysctlbyname("iogpu.wired_limit_mb", &wired_mb_u32, &len32, nullptr, 0) == 0 && wired_mb_u32 > 0) {
        const uint64_t sysctl_bytes = static_cast<uint64_t>(wired_mb_u32) * 1024ULL * 1024ULL;
        return recommended_working_set > 0 ? std::min(recommended_working_set, sysctl_bytes) : sysctl_bytes;
    }
    return recommended_working_set;
}

// Parse Apple GPU architecture generation (e.g. "applegpu_g17s" -> gen=17, suffix='s')
// matching MLX 0.32.4's `is_nax_available()` check alongside MTLGPUFamilyApple10.
bool detect_nax_support(id<MTLDevice> dev) noexcept {
    if ([dev supportsFamily:MTLGPUFamilyApple10]) {
        return true;
    }
    MTLArchitecture* arch_obj = dev.architecture;
    if (arch_obj == nil || arch_obj.name == nil) {
        return false;
    }
    const std::string arch([[arch_obj name] UTF8String]);
    if (arch.empty()) return false;

    int gen = 0;
    for (size_t i = 0; i < arch.size(); ++i) {
        if (arch[i] == 'g' && i + 1 < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i + 1]))) {
            gen = std::atoi(arch.c_str() + i + 1);
            if (gen >= 10) break;
        }
    }
    const char suffix = arch.back();
    const int min_gen = (suffix == 'p') ? 18 : 17;
    return gen >= min_gen;
}

} // namespace

ConcreteMetalDevice::~ConcreteMetalDevice() {
    @autoreleasepool {
        {
            std::unique_lock<std::shared_mutex> lock(lib_mu_);
            pipeline_cache_.clear();
            libraries_.clear();
        }
        residency_.reset();
        device_ = nil;
    }
}

Status MetalDevice::create(std::unique_ptr<MetalDevice>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "MetalDevice::create: out is null");
    }
    auto dev = std::make_unique<ConcreteMetalDevice>();
    Status st = dev->init();
    if (!st.ok()) {
        return st;
    }
    *out = std::move(dev);
    return Status::Ok();
}

Status ConcreteMetalDevice::init() {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* all_devices = MTLCopyAllDevices();
        if (all_devices != nil && [all_devices count] > 0) {
            device_ = [all_devices objectAtIndex:0];
        } else {
            device_ = MTLCreateSystemDefaultDevice();
        }
        if (device_ == nil) {
            return Status::Err(ErrorCode::BackendError,
                               "No Metal GPU device available (headless or restricted session)");
        }

        caps_.name = device_.name ? std::string([device_.name UTF8String]) : "Apple GPU";
        caps_.recommended_working_set_bytes = static_cast<uint64_t>(device_.recommendedMaxWorkingSetSize);
        caps_.max_buffer_length = static_cast<uint64_t>(device_.maxBufferLength);
        caps_.supports_metal4 = static_cast<bool>([device_ supportsFamily:MTLGPUFamilyMetal4]);
        caps_.supports_bfloat16 = static_cast<bool>([device_ supportsFamily:MTLGPUFamilyMetal3] ||
                                                    [device_ supportsFamily:MTLGPUFamilyApple8]);
        caps_.supports_nax = detect_nax_support(device_);

        if (!caps_.supports_metal4) {
            return Status::Err(ErrorCode::Unsupported,
                               "Device '" + caps_.name + "' does not support MTLGPUFamilyMetal4");
        }

        // Verify we can instantiate a Metal 4 command queue cleanly.
        id<MTL4CommandQueue> probe_q = [device_ newMTL4CommandQueue];
        if (probe_q == nil) {
            return Status::Err(ErrorCode::BackendError,
                               "Device '" + caps_.name + "' failed newMTL4CommandQueue()");
        }
        probe_q = nil;

        wired_budget_bytes_ = query_iogpu_wired_limit_bytes(caps_.recommended_working_set_bytes);
        residency_ = std::make_unique<ResidencyManager>();
        Status st = residency_->init(device_, wired_budget_bytes_);
        if (!st.ok()) {
            return st;
        }
    }
    return Status::Ok();
}

uint64_t ConcreteMetalDevice::current_allocated_bytes() const noexcept {
    if (device_ == nil) return 0;
    return static_cast<uint64_t>(device_.currentAllocatedSize);
}

Status ConcreteMetalDevice::try_autoload_default_metallib_locked() {
#ifdef DYNAMO_DEFAULT_METALLIB
    NSString* def_path = [NSString stringWithUTF8String:DYNAMO_DEFAULT_METALLIB];
    if ([[NSFileManager defaultManager] fileExistsAtPath:def_path]) {
        NSURL* url = [NSURL fileURLWithPath:def_path];
        NSError* err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithURL:url error:&err];
        if (lib != nil) {
            libraries_.push_back(lib);
            return Status::Ok();
        }
    }
#endif
    return Status::Err(ErrorCode::IoError, "No .metallib loaded; call load_metallib() first");
}

Status ConcreteMetalDevice::load_metallib(const std::string& path) {
    @autoreleasepool {
        std::string resolved = path;
        if (resolved.empty()) {
#ifdef DYNAMO_DEFAULT_METALLIB
            resolved = DYNAMO_DEFAULT_METALLIB;
#else
            return Status::Err(ErrorCode::InvalidArgument, "load_metallib called with empty path");
#endif
        }

        NSString* ns_path = [NSString stringWithUTF8String:resolved.c_str()];
        if (ns_path == nil || ![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
            return Status::Err(ErrorCode::IoError, "Metallib file does not exist: " + resolved);
        }

        NSURL* url = [NSURL fileURLWithPath:ns_path];
        NSError* err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithURL:url error:&err];
        if (lib == nil) {
            std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
            return Status::Err(ErrorCode::BackendError,
                               "Failed to load metallib '" + resolved + "': " + msg);
        }

        std::unique_lock<std::shared_mutex> lock(lib_mu_);
        libraries_.push_back(lib);
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::get_pipeline(std::string_view fn_name, MetalPipeline* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "get_pipeline: out is null");
    }
    if (fn_name.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "get_pipeline: empty function name");
    }

    const std::string key(fn_name);
    {
        std::shared_lock<std::shared_mutex> rlock(lib_mu_);
        auto it = pipeline_cache_.find(key);
        if (it != pipeline_cache_.end()) {
            *out = it->second;
            return Status::Ok();
        }
    }

    @autoreleasepool {
        std::unique_lock<std::shared_mutex> wlock(lib_mu_);
        auto it = pipeline_cache_.find(key);
        if (it != pipeline_cache_.end()) {
            *out = it->second;
            return Status::Ok();
        }

        if (libraries_.empty()) {
            Status st = try_autoload_default_metallib_locked();
            if (!st.ok()) return st;
        }

        NSString* ns_fn = [NSString stringWithUTF8String:key.c_str()];
        id<MTLFunction> fn = nil;
        // Search most-recently loaded library first so unit tests can override or extend kernels.
        for (auto rit = libraries_.rbegin(); rit != libraries_.rend(); ++rit) {
            fn = [*rit newFunctionWithName:ns_fn];
            if (fn != nil) break;
        }
        if (fn == nil) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "Shader function '" + key + "' not found in loaded metallib(s)");
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            std::string msg = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
            return Status::Err(ErrorCode::BackendError,
                               "Failed to build MTLComputePipelineState for '" + key + "': " + msg);
        }

        MetalPipeline pipe;
        pipe.impl = std::make_shared<MetalPipelineImpl>();
        pipe.impl->pso = pso;
        pipe.impl->name = key;
        pipe.max_threads_per_threadgroup = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
        pipe.thread_execution_width = static_cast<uint32_t>(pso.threadExecutionWidth);

        pipeline_cache_.emplace(key, pipe);
        *out = pipe;
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::alloc_shared(uint64_t bytes, uint64_t alignment, MetalBuffer* out) {
    if (out == nullptr || bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc_shared: invalid size or null output");
    }
    const uint64_t eff_align = (alignment == 0) ? kDynamoTensorAlign : alignment;
    if (!is_pow2_u64(eff_align)) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc_shared: alignment must be a power of 2");
    }
    if (bytes > caps_.max_buffer_length) {
        return Status::Err(ErrorCode::OutOfMemory, "alloc_shared exceeds MTLDevice maxBufferLength");
    }

    @autoreleasepool {
        id<MTLBuffer> mtl_buf = nil;
        uint64_t alloc_len = align_up_u64(bytes, std::max<uint64_t>(eff_align, 256));
        if (eff_align > kDynamoPageAlign) {
            alloc_len = align_up_u64(bytes, eff_align);
        } else if (eff_align == kDynamoPageAlign) {
            alloc_len = align_up_u64(bytes, kDynamoPageAlign);
        }
        Status budget_st = residency_->check_wired_budget(alloc_len);
        if (!budget_st.ok()) {
            return budget_st;
        }

        if (eff_align > kDynamoPageAlign) {
            void* raw_ptr = nullptr;
            if (posix_memalign(&raw_ptr, static_cast<size_t>(eff_align), static_cast<size_t>(alloc_len)) != 0 ||
                raw_ptr == nullptr) {
                return Status::Err(ErrorCode::OutOfMemory, "alloc_shared: posix_memalign failed");
            }
            std::memset(raw_ptr, 0, static_cast<size_t>(std::min<uint64_t>(alloc_len, kDynamoPageAlign)));
            mtl_buf = [device_ newBufferWithBytesNoCopy:raw_ptr
                                                 length:static_cast<NSUInteger>(alloc_len)
                                                options:MTLResourceStorageModeShared
                                            deallocator:^(void* p, NSUInteger) {
                                                std::free(p);
                                            }];
            if (mtl_buf == nil) {
                std::free(raw_ptr);
                return Status::Err(ErrorCode::OutOfMemory, "alloc_shared: newBufferWithBytesNoCopy failed");
            }
        } else {
            mtl_buf = [device_ newBufferWithLength:static_cast<NSUInteger>(alloc_len)
                                           options:MTLResourceStorageModeShared];
            if (mtl_buf == nil) {
                return Status::Err(ErrorCode::OutOfMemory, "alloc_shared: newBufferWithLength failed");
            }
            // Fallback to posix_memalign if a small allocation didn't satisfy page alignment.
            if ((reinterpret_cast<uintptr_t>([mtl_buf contents]) % eff_align) != 0 ||
                ([mtl_buf gpuAddress] % eff_align) != 0) {
                mtl_buf = nil;
                const uint64_t page_len = align_up_u64(bytes, kDynamoPageAlign);
                budget_st = residency_->check_wired_budget(page_len);
                if (!budget_st.ok()) {
                    return budget_st;
                }
                void* raw_ptr = nullptr;
                if (posix_memalign(&raw_ptr, static_cast<size_t>(kDynamoPageAlign),
                                   static_cast<size_t>(page_len)) != 0 ||
                    raw_ptr == nullptr) {
                    return Status::Err(ErrorCode::OutOfMemory, "alloc_shared: fallback posix_memalign failed");
                }
                mtl_buf = [device_ newBufferWithBytesNoCopy:raw_ptr
                                                     length:static_cast<NSUInteger>(page_len)
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void* p, NSUInteger) {
                                                    std::free(p);
                                                }];
                if (mtl_buf == nil) {
                    std::free(raw_ptr);
                    return Status::Err(ErrorCode::OutOfMemory,
                                       "alloc_shared: fallback newBufferWithBytesNoCopy failed");
                }
                alloc_len = page_len;
            }
        }

        auto impl = std::make_shared<MetalBufferImpl>();
        impl->mtl_buffer = mtl_buf;
        impl->alloc_bytes = alloc_len;
        impl->unwired_only = false;
        Status reg_st = residency_->register_ephemeral(impl.get());
        if (!reg_st.ok()) {
            return reg_st;
        }

        out->impl = std::move(impl);
        out->size = bytes;
        out->host_ptr = [mtl_buf contents];
        out->gpu_addr = static_cast<uint64_t>([mtl_buf gpuAddress]);
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::alloc_unwired_shared(uint64_t bytes, MetalBuffer* out) {
    if (out == nullptr || bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc_unwired_shared: invalid size or null output");
    }
    const uint64_t page_len = align_up_u64(bytes, kDynamoPageAlign);
    if (page_len > caps_.max_buffer_length) {
        return Status::Err(ErrorCode::OutOfMemory, "alloc_unwired_shared exceeds MTLDevice maxBufferLength");
    }

    @autoreleasepool {
        void* raw_ptr = nullptr;
        if (posix_memalign(&raw_ptr, static_cast<size_t>(kDynamoPageAlign), static_cast<size_t>(page_len)) != 0 ||
            raw_ptr == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "alloc_unwired_shared: 16 KiB posix_memalign failed");
        }

        id<MTLBuffer> mtl_buf = [device_ newBufferWithBytesNoCopy:raw_ptr
                                                           length:static_cast<NSUInteger>(page_len)
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:^(void* p, NSUInteger) {
                                                          std::free(p);
                                                      }];
        if (mtl_buf == nil) {
            std::free(raw_ptr);
            return Status::Err(ErrorCode::OutOfMemory, "alloc_unwired_shared: newBufferWithBytesNoCopy failed");
        }

        auto impl = std::make_shared<MetalBufferImpl>();
        impl->mtl_buffer = mtl_buf;
        impl->alloc_bytes = page_len;
        impl->unwired_only = true;
        Status reg_st = residency_->register_ephemeral(impl.get());
        if (!reg_st.ok()) {
            return reg_st;
        }

        out->impl = std::move(impl);
        out->size = bytes;
        out->host_ptr = raw_ptr;
        out->gpu_addr = static_cast<uint64_t>([mtl_buf gpuAddress]);
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::alloc_private(uint64_t bytes, uint64_t alignment, MetalBuffer* out) {
    if (out == nullptr || bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc_private: invalid size or null output");
    }
    const uint64_t eff_align = (alignment == 0) ? kDynamoTensorAlign : alignment;
    if (!is_pow2_u64(eff_align)) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc_private: alignment must be a power of 2");
    }
    const uint64_t alloc_len = align_up_u64(bytes, std::max<uint64_t>(eff_align, 256));
    if (alloc_len > caps_.max_buffer_length) {
        return Status::Err(ErrorCode::OutOfMemory, "alloc_private exceeds MTLDevice maxBufferLength");
    }
    Status budget_st = residency_->check_wired_budget(alloc_len);
    if (!budget_st.ok()) {
        return budget_st;
    }

    @autoreleasepool {
        id<MTLBuffer> mtl_buf = [device_ newBufferWithLength:static_cast<NSUInteger>(alloc_len)
                                                     options:MTLResourceStorageModePrivate];
        if (mtl_buf == nil) {
            return Status::Err(ErrorCode::OutOfMemory, "alloc_private: newBufferWithLength failed");
        }

        auto impl = std::make_shared<MetalBufferImpl>();
        impl->mtl_buffer = mtl_buf;
        impl->alloc_bytes = alloc_len;
        impl->unwired_only = false;
        Status reg_st = residency_->register_ephemeral(impl.get());
        if (!reg_st.ok()) {
            return reg_st;
        }

        out->impl = std::move(impl);
        out->size = bytes;
        out->host_ptr = nullptr;
        out->gpu_addr = static_cast<uint64_t>([mtl_buf gpuAddress]);
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::wrap_mmap_readonly(void* page_aligned_ptr, uint64_t bytes, MetalBuffer* out) {
    if (out == nullptr || page_aligned_ptr == nullptr || bytes == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "wrap_mmap_readonly: null pointer or zero length");
    }
    if ((reinterpret_cast<uintptr_t>(page_aligned_ptr) % kDynamoPageAlign) != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "wrap_mmap_readonly: pointer is not 16 KiB (kDynamoPageAlign) aligned");
    }
    if ((bytes % kDynamoPageAlign) != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "wrap_mmap_readonly: byte length must be a multiple of 16 KiB (kDynamoPageAlign)");
    }
    if (bytes > caps_.max_buffer_length) {
        return Status::Err(ErrorCode::OutOfMemory, "wrap_mmap_readonly exceeds MTLDevice maxBufferLength");
    }
    Status budget_st = residency_->check_wired_budget(bytes);
    if (!budget_st.ok()) {
        return budget_st;
    }

    @autoreleasepool {
        // Caller owns the mmap lifetime until MetalBuffer is destroyed -> deallocator:nil.
        id<MTLBuffer> mtl_buf = [device_ newBufferWithBytesNoCopy:page_aligned_ptr
                                                           length:static_cast<NSUInteger>(bytes)
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
        if (mtl_buf == nil) {
            return Status::Err(ErrorCode::BackendError,
                               "wrap_mmap_readonly: newBufferWithBytesNoCopy returned nil");
        }

        auto impl = std::make_shared<MetalBufferImpl>();
        impl->mtl_buffer = mtl_buf;
        impl->alloc_bytes = bytes;
        impl->unwired_only = false;
        Status reg_st = residency_->register_ephemeral(impl.get());
        if (!reg_st.ok()) {
            return reg_st;
        }

        out->impl = std::move(impl);
        out->size = bytes;
        out->host_ptr = page_aligned_ptr;
        out->gpu_addr = static_cast<uint64_t>([mtl_buf gpuAddress]);
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::warmup_wire_buffer(const BufferView& buf) {
    if (!buf.valid() || buf.buffer->mtl_buffer == nil) {
        return Status::Err(ErrorCode::InvalidArgument, "warmup_wire_buffer: invalid BufferView");
    }

    // 1. Sequential CPU fault-in across 16 KiB pages if host-visible (mmap / StorageModeShared).
    if (buf.host_ptr != nullptr) {
        madvise(buf.host_ptr, static_cast<size_t>(buf.size), MADV_WILLNEED);
        const volatile uint8_t* p = static_cast<const volatile uint8_t*>(buf.host_ptr);
        uint8_t acc = 0;
        for (uint64_t off = 0; off < buf.size; off += kDynamoPageAlign) {
            acc ^= p[off];
        }
        acc ^= p[buf.size - 1];
        (void)acc;
    }

    // 2. Commit residency shards and execute a lightweight Metal 4 GPU blit touch across the buffer
    //    so IOGPU populates and wires the GPU page tables up front (eliminating the 160-220 ms first-token stall).
    Status st = commit_residency_shards();
    if (!st.ok()) return st;

    @autoreleasepool {
        id<MTL4CommandQueue> q = [device_ newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [device_ newCommandAllocator];
        id<MTL4CommandBuffer> cb = [device_ newCommandBuffer];
        id<MTLBuffer> sink = [device_ newBufferWithLength:kDynamoPageAlign options:MTLResourceStorageModeShared];
        id<MTLSharedEvent> ev = [device_ newSharedEvent];
        if (q == nil || alloc == nil || cb == nil || sink == nil || ev == nil) {
            return Status::Err(ErrorCode::BackendError, "warmup_wire_buffer: failed to allocate Metal 4 warmup objects");
        }

        uint64_t seen_gen = 0;
        uint32_t mask = 0;
        residency_->sync_queue_residency(q, &seen_gen, &mask);

        MTLResidencySetDescriptor* sink_desc = [[MTLResidencySetDescriptor alloc] init];
        sink_desc.initialCapacity = 2;
        NSError* err = nil;
        id<MTLResidencySet> sink_set = [device_ newResidencySetWithDescriptor:sink_desc error:&err];
        if (sink_set != nil) {
            [sink_set addAllocation:sink];
            [sink_set addAllocation:buf.buffer->mtl_buffer];
            [sink_set commit];
        }

        [cb beginCommandBufferWithAllocator:alloc];
        if (sink_set != nil) {
            [cb useResidencySet:sink_set];
        }
        residency_->attach_ephemeral_to_command_buffer(cb);

        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return Status::Err(ErrorCode::BackendError, "warmup_wire_buffer: computeCommandEncoder failed");
        }

        // Sample 64-byte reads spaced every 4 MiB (plus head & tail) through the GPU DMA unit.
        constexpr uint64_t kWarmupStride = 4ULL * 1024ULL * 1024ULL;
        const uint64_t probe_len = std::min<uint64_t>(64, buf.size);
        uint32_t slot = 0;
        for (uint64_t rel = 0; rel < buf.size; rel += kWarmupStride) {
            const uint64_t copy_len = std::min<uint64_t>(probe_len, buf.size - rel);
            const uint64_t dst_off = (static_cast<uint64_t>(slot) * 64ULL) % (kDynamoPageAlign - 64ULL);
            [enc copyFromBuffer:buf.buffer->mtl_buffer
                   sourceOffset:static_cast<NSUInteger>(buf.offset + rel)
                       toBuffer:sink
              destinationOffset:static_cast<NSUInteger>(dst_off)
                           size:static_cast<NSUInteger>(copy_len)];
            ++slot;
        }
        // Always touch the final bytes of the view as well.
        const uint64_t tail_rel = (buf.size > probe_len) ? (buf.size - probe_len) : 0;
        [enc copyFromBuffer:buf.buffer->mtl_buffer
               sourceOffset:static_cast<NSUInteger>(buf.offset + tail_rel)
                   toBuffer:sink
          destinationOffset:0
                       size:static_cast<NSUInteger>(probe_len)];

        [enc endEncoding];
        [cb endCommandBuffer];

        id<MTL4CommandBuffer> cbs[1] = {cb};
        [q commit:cbs count:1];
        [q signalEvent:ev value:1];

        if (![ev waitUntilSignaledValue:1 timeoutMS:30000]) {
            return Status::Err(ErrorCode::BackendError, "warmup_wire_buffer: timed out waiting for GPU warmup");
        }
    }
    return Status::Ok();
}

Status ConcreteMetalDevice::add_to_residency_shard(uint32_t shard_idx, const MetalBuffer& buf) {
    return residency_->add_to_shard(shard_idx, buf);
}

Status ConcreteMetalDevice::commit_residency_shards() {
    return residency_->commit_shards();
}

} // namespace dynamo

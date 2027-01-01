// tests/test_metal_runtime.mm — Comprehensive compile-time & M5 Max GPU verification suite
// for Module 1 (`dynamo_metal`: MetalDevice, ResidencyManager, MemoryArena, MetalCommandStream).

#import <Foundation/Foundation.h>

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "metal/metal_internal.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK_TRUE(cond, msg)                                                                  \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_STATUS(st)                                                                       \
    do {                                                                                       \
        const ::dynamo::Status _s = (st);                                                      \
        if (!_s.ok()) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: Status(%d): %s\n", __FILE__, __LINE__,         \
                         static_cast<int>(_s.code), _s.message.c_str());                       \
            return false;                                                                      \
        }                                                                                      \
    } while (0)

struct ScaleBiasParams {
    float    scale;
    float    bias;
    uint32_t count;
    uint32_t has_bonus;
};

struct IndirectGridParams {
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
    uint32_t add_val;
};

struct FeedbackParams {
    uint32_t step;
    uint32_t seq_id;
    int32_t  base_tok;
    uint32_t num_emitted;
};

constexpr const char* kTestMetalShaderSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct ScaleBiasParams {
    float    scale;
    float    bias;
    uint     count;
    uint     has_bonus;
};

struct IndirectGridParams {
    uint gx;
    uint gy;
    uint gz;
    uint add_val;
};

struct alignas(64) TokenFeedbackSlotGPU {
    int   token_ids[8];
    uint  num_emitted;
    uint  seq_id;
    uint  step_index;
    uint  flags;
    ulong gpu_timestamp_ns;
    ulong _pad_to_64b;
};
static_assert(sizeof(TokenFeedbackSlotGPU) == 64, "TokenFeedbackSlotGPU must match C++ alignas(64) stride");

struct FeedbackParams {
    uint step;
    uint seq_id;
    int  base_tok;
    uint num_emitted;
};

// Tests ABI Rules #1-#4:
//   buffer(0) = src, buffer(1) = optional bonus (may be invalid -> dummy zero buffer),
//   buffer(2) = dst, buffer(3) = inline_params, threadgroup(0) = dynamic TG SRAM.
kernel void k_scale_bias_tg(
    device const float*       src        [[buffer(0)]],
    device const float*       opt_bonus  [[buffer(1)]],
    device float*             dst        [[buffer(2)]],
    constant ScaleBiasParams& p          [[buffer(3)]],
    threadgroup float*        tg_scratch [[threadgroup(0)]],
    uint                      tid        [[thread_position_in_grid]],
    uint                      lid        [[thread_position_in_threadgroup]])
{
    // Unconditional read of opt_bonus[0] when has_bonus == 0 verifies that invalid BufferViews
    // safely bind to the resident zeroed dummy guard buffer without faulting!
    const float bonus = (p.has_bonus != 0u) ? opt_bonus[tid] : opt_bonus[0];
    if (tid < p.count) {
        tg_scratch[lid] = src[tid] * p.scale + p.bias + bonus;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.count) {
        dst[tid] = tg_scratch[lid];
    }
}

kernel void k_write_indirect_grid(
    device uint*                 indirect_grid [[buffer(0)]],
    constant IndirectGridParams& p             [[buffer(1)]],
    uint                         tid           [[thread_position_in_grid]])
{
    if (tid == 0u) {
        indirect_grid[0] = p.gx;
        indirect_grid[1] = p.gy;
        indirect_grid[2] = p.gz;
    }
}

kernel void k_indirect_accumulate(
    device atomic_uint*          counter [[buffer(0)]],
    constant IndirectGridParams& p       [[buffer(1)]],
    uint                         tgid    [[threadgroup_position_in_grid]],
    uint                         lid     [[thread_position_in_threadgroup]])
{
    if (lid == 0u) {
        atomic_fetch_add_explicit(counter, p.add_val + tgid, memory_order_relaxed);
    }
}

kernel void k_emit_token_feedback(
    device TokenFeedbackSlotGPU* ring [[buffer(0)]],
    constant FeedbackParams&     p    [[buffer(1)]],
    uint                         tid  [[thread_position_in_grid]])
{
    if (tid == 0u) {
        device TokenFeedbackSlotGPU& slot = ring[p.step];
        for (uint i = 0; i < 8u; ++i) {
            slot.token_ids[i] = (i < p.num_emitted) ? (p.base_tok + int(i)) : -1;
        }
        slot.num_emitted = p.num_emitted;
        slot.seq_id = p.seq_id;
        slot.step_index = p.step;
        slot.flags = 0x2u;
        slot.gpu_timestamp_ns = ulong(p.step + 1u) * 1000ul;
    }
}

// M5 Max Metal 4 NAX 64x32x64 bfloat*bfloat -> float smoke kernel.
// tensor<device T, dextents<int32_t, 2>> order: extent(0) = contiguous inner dim, extent(1) = outer dim.
// C[m, n] = sum_k A[m, k] * B[n, k] (A is [M=64, K=64] row-major, B is [N=32, K=64] row-major, transpose_right=true).
kernel void k_nax_bf16_64x32x64(
    device bfloat* A_ptr [[buffer(0)]],
    device bfloat* B_ptr [[buffer(1)]],
    device float*  C_ptr [[buffer(2)]],
    uint2          tgid  [[threadgroup_position_in_grid]])
{
    if (tgid.x > 0u || tgid.y > 0u) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(64, 64));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(64, 32));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64,  // M
        32,  // N
        64,  // K
        false, // transpose_left
        true,  // transpose_right (B has K=64 contiguous)
        false  // relaxed_precision = false (FP32 accumulate)
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            c_coop[i] = 0.0f;
        }
    }
    op.run(tA, tB, c_coop);

    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(32, 64));
    c_coop.store(tC);
}
)METAL";

std::string run_capture(const std::string& cmd) {
    std::string out;
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    pclose(pipe);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return out;
}

bool compile_test_metallib(const std::filesystem::path& dir, std::string* out_metallib_path) {
    std::filesystem::create_directories(dir);
    const auto metal_src = dir / "test_runtime_kernels.metal";
    const auto air_path  = dir / "test_runtime_kernels.air";
    const auto lib_path  = dir / "test_runtime_kernels.metallib";

    {
        std::ofstream ofs(metal_src, std::ios::binary | std::ios::trunc);
        CHECK_TRUE(ofs.good(), "Failed to write test_runtime_kernels.metal");
        ofs.write(kTestMetalShaderSrc, static_cast<std::streamsize>(std::strlen(kTestMetalShaderSrc)));
    }

    const std::string sdk     = run_capture("xcrun --sdk macosx --show-sdk-path");
    const std::string metalc  = run_capture("xcrun --sdk macosx -f metal");
    const std::string mtllib  = run_capture("xcrun --sdk macosx -f metallib");
    CHECK_TRUE(!sdk.empty() && !metalc.empty() && !mtllib.empty(),
               "xcrun --sdk macosx failed to locate SDK / metal / metallib");

    const std::string cmd_air = "\"" + metalc + "\" -std=metal4.0 -isysroot \"" + sdk +
                                "\" -O3 -fno-fast-math -c \"" + metal_src.string() +
                                "\" -o \"" + air_path.string() + "\"";
    CHECK_TRUE(std::system(cmd_air.c_str()) == 0, "Metal 4.0 offline .air compile failed");

    const std::string cmd_lib = "\"" + mtllib + "\" \"" + air_path.string() +
                                "\" -o \"" + lib_path.string() + "\"";
    CHECK_TRUE(std::system(cmd_lib.c_str()) == 0, "metallib offline link failed");

    *out_metallib_path = lib_path.string();
    return true;
}

uint16_t float_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool test_device_and_residency(dynamo::MetalDevice& dev) {
    const auto& caps = dev.caps();
    std::printf("[INFO] MetalDevice: '%s' | recWorkingSet=%.2f GiB | maxBuf=%.2f GiB | wiredBudget=%.2f GiB | "
                "metal4=%d | nax=%d | bf16=%d\n",
                caps.name.c_str(),
                static_cast<double>(caps.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(caps.max_buffer_length) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(dev.wired_budget_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<int>(caps.supports_metal4),
                static_cast<int>(caps.supports_nax),
                static_cast<int>(caps.supports_bfloat16));

    CHECK_TRUE(caps.supports_metal4, "M5 Max must support Metal 4");
    CHECK_TRUE(caps.supports_bfloat16, "M5 Max must support BF16");
    CHECK_TRUE(caps.supports_nax, "M5 Max must support NAX Neural Accelerators");
    CHECK_TRUE(dev.wired_budget_bytes() > 0, "wired_budget_bytes() must be positive");

    // Shared buffer alignment & sharded residency checks
    dynamo::MetalBuffer shared_page;
    CHECK_STATUS(dev.alloc_shared(20000, dynamo::kDynamoPageAlign, &shared_page));
    CHECK_TRUE(shared_page.valid(), "shared_page valid");
    CHECK_TRUE((reinterpret_cast<uintptr_t>(shared_page.host_ptr) % dynamo::kDynamoPageAlign) == 0,
               "16 KiB host_ptr alignment");
    CHECK_TRUE((shared_page.gpu_addr % dynamo::kDynamoPageAlign) == 0, "16 KiB gpu_addr alignment");

    CHECK_STATUS(dev.add_to_residency_shard(2, shared_page));
    // Idempotent re-add to same shard must succeed
    CHECK_STATUS(dev.add_to_residency_shard(2, shared_page));
    // Re-add to a different shard must fail cleanly
    CHECK_TRUE(!dev.add_to_residency_shard(3, shared_page).ok(), "Duplicate cross-shard add rejected");
    // Out-of-range shard >= 24 must fail cleanly
    dynamo::MetalBuffer tmp_buf;
    CHECK_STATUS(dev.alloc_shared(4096, 128, &tmp_buf));
    CHECK_TRUE(!dev.add_to_residency_shard(dynamo::kMaxResidencyShards, tmp_buf).ok(),
               "Shard >= kMaxResidencyShards rejected");
    CHECK_STATUS(dev.commit_residency_shards());

    // Unwired buffer guardrail: must be 16 KiB aligned for F_NOCACHE pread and FORBIDDEN in wired shards!
    dynamo::MetalBuffer unwired;
    CHECK_STATUS(dev.alloc_unwired_shared(32768, &unwired));
    CHECK_TRUE(unwired.valid(), "unwired valid");
    CHECK_TRUE((reinterpret_cast<uintptr_t>(unwired.host_ptr) % dynamo::kDynamoPageAlign) == 0,
               "unwired 16 KiB host_ptr aligned");
    CHECK_TRUE(!dev.add_to_residency_shard(1, unwired).ok(),
               "alloc_unwired_shared must be rejected from wired residency shards");

    CHECK_TRUE(dev.current_allocated_bytes() > 0, "current_allocated_bytes() tracks live allocations");
    return true;
}

bool test_arena(dynamo::MetalDevice& dev) {
    std::unique_ptr<dynamo::MemoryArena> arena;
    CHECK_STATUS(dynamo::MemoryArena::create(dev, 1024 * 1024, &arena));
    CHECK_TRUE(arena->capacity_bytes() == 1024 * 1024, "Arena capacity matches");
    CHECK_TRUE(arena->used_bytes() == 0, "Arena starts empty");

    dynamo::BufferView a, b, c;
    CHECK_STATUS(arena->alloc(100, 128, &a));
    CHECK_STATUS(arena->alloc(300, 256, &b));
    CHECK_STATUS(arena->alloc(512, 4096, &c));
    CHECK_TRUE(a.valid() && b.valid() && c.valid(), "Arena views valid");
    CHECK_TRUE((a.gpu_addr % 128) == 0, "Arena 128 B align");
    CHECK_TRUE((b.gpu_addr % 256) == 0 && b.offset >= 256, "Arena 256 B align");
    CHECK_TRUE((c.gpu_addr % 4096) == 0 && c.offset >= 4096, "Arena 4096 B align");

    dynamo::BufferView sub = c.slice(128, 256);
    CHECK_TRUE(sub.gpu_addr == c.gpu_addr + 128 && sub.size == 256, "BufferView::slice exact");

    // Exhaustion check
    dynamo::BufferView huge;
    CHECK_TRUE(arena->alloc(2 * 1024 * 1024, 128, &huge).code == dynamo::ErrorCode::OutOfMemory,
               "Arena overflow returns OutOfMemory");

    arena->reset();
    CHECK_TRUE(arena->used_bytes() == 0, "Arena reset restores offset to 0");
    return true;
}

bool test_mmap_and_unified_stream(dynamo::MetalDevice& dev, const std::filesystem::path& tmp_dir) {
    // 1. Create a 64 KiB F_NOCACHE file, mmap read-only, wrap zero-copy, and run warmup_wire_buffer.
    constexpr uint64_t kMmapBytes = 4 * dynamo::kDynamoPageAlign; // 64 KiB
    constexpr uint32_t kNumFloats = 1024;
    const auto bin_path = tmp_dir / "weights_nocache_test.bin";

    {
        std::vector<float> init_data(kMmapBytes / sizeof(float), 0.0f);
        for (uint32_t i = 0; i < kNumFloats; ++i) {
            init_data[i] = static_cast<float>(i) * 0.5f - 10.0f;
        }
        std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
        CHECK_TRUE(ofs.good(), "Create mmap test file");
        ofs.write(reinterpret_cast<const char*>(init_data.data()), static_cast<std::streamsize>(kMmapBytes));
    }

    const int fd = ::open(bin_path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK_TRUE(fd >= 0, "open mmap test file");
    (void)::fcntl(fd, F_NOCACHE, 1);
    (void)::fcntl(fd, F_RDAHEAD, 0);

    void* mapped = ::mmap(nullptr, static_cast<size_t>(kMmapBytes), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    CHECK_TRUE(mapped != MAP_FAILED, "mmap succeeded");

    // Verify unaligned pointer & unaligned size are rejected
    dynamo::MetalBuffer bad_mmap;
    CHECK_TRUE(!dev.wrap_mmap_readonly(static_cast<uint8_t*>(mapped) + 128, kMmapBytes, &bad_mmap).ok(),
               "Unaligned mmap pointer rejected");
    CHECK_TRUE(!dev.wrap_mmap_readonly(mapped, kMmapBytes - 128, &bad_mmap).ok(),
               "Non-page-multiple mmap length rejected");

    dynamo::MetalBuffer mmap_buf;
    CHECK_STATUS(dev.wrap_mmap_readonly(mapped, kMmapBytes, &mmap_buf));
    CHECK_STATUS(dev.add_to_residency_shard(4, mmap_buf));
    CHECK_STATUS(dev.warmup_wire_buffer(mmap_buf.view()));

    // 2. Load pipelines (including cache hit check)
    dynamo::MetalPipeline p_scale, p_scale_cached, p_ind_write, p_ind_acc, p_feedback, p_nax;
    CHECK_STATUS(dev.get_pipeline("k_scale_bias_tg", &p_scale));
    CHECK_STATUS(dev.get_pipeline("k_scale_bias_tg", &p_scale_cached));
    CHECK_TRUE(p_scale.impl == p_scale_cached.impl && p_scale.thread_execution_width == 32,
               "Pipeline cache hit & SIMD width == 32");
    CHECK_STATUS(dev.get_pipeline("k_write_indirect_grid", &p_ind_write));
    CHECK_STATUS(dev.get_pipeline("k_indirect_accumulate", &p_ind_acc));
    CHECK_STATUS(dev.get_pipeline("k_emit_token_feedback", &p_feedback));
    CHECK_STATUS(dev.get_pipeline("k_nax_bf16_64x32x64", &p_nax));

    // 3. Create unified MetalCommandStream + Arena + Private + Unwired buffers
    std::unique_ptr<dynamo::MetalCommandStream> stream;
    CHECK_STATUS(dynamo::MetalCommandStream::create(dev, dynamo::kMaxArgTableSlots, &stream));

    std::unique_ptr<dynamo::MemoryArena> arena;
    CHECK_STATUS(dynamo::MemoryArena::create(dev, 2 * 1024 * 1024, &arena));

    dynamo::MetalBuffer priv_src, unwired_dst;
    CHECK_STATUS(dev.alloc_private(kNumFloats * sizeof(float), 256, &priv_src));
    CHECK_STATUS(dev.alloc_unwired_shared(dynamo::kDynamoPageAlign, &unwired_dst));

    dynamo::BufferView out_a, out_b, bonus_buf, indirect_args, indirect_counter;
    CHECK_STATUS(arena->alloc(kNumFloats * sizeof(float), 256, &out_a));
    CHECK_STATUS(arena->alloc(kNumFloats * sizeof(float), 256, &out_b));
    CHECK_STATUS(arena->alloc(kNumFloats * sizeof(float), 256, &bonus_buf));
    CHECK_STATUS(arena->alloc(32, 128, &indirect_args));
    CHECK_STATUS(arena->alloc(16, 128, &indirect_counter));

    float* bonus_ptr = static_cast<float*>(bonus_buf.host_ptr);
    for (uint32_t i = 0; i < kNumFloats; ++i) {
        bonus_ptr[i] = 1.25f;
    }

    // 4. Execute a SINGLE unified Metal 4 frame mixing:
    //    fill_buffer + copy_buffer (mmap -> private) + BlitToDispatch barrier
    //    + 2 back-to-back compute dispatches with distinct inline_params (and invalid BufferView{})
    //    + GPU-generated indirect grid + DispatchToDispatch barrier + dispatch_threadgroups_indirect
    //    + DispatchToBlit barrier + copy_buffer (arena -> unwired_dst)!
    CHECK_STATUS(stream->begin_frame());

    stream->fill_buffer(indirect_counter, 16, 0x00);
    stream->copy_buffer(mmap_buf.view(0, kNumFloats * sizeof(float)), priv_src.view(),
                        kNumFloats * sizeof(float));
    stream->stage_barrier(dynamo::StageBarrier::BlitToDispatch);

    // Dispatch 1: opt_bonus is INVALID BufferView{} -> must bind zeroed dummy buffer cleanly!
    const ScaleBiasParams params1{2.0f, 3.0f, kNumFloats, 0u};
    const dynamo::BufferView bufs1[3] = {priv_src.view(), dynamo::BufferView{}, out_a};
    stream->dispatch_threadgroups(p_scale, 4, 1, 1, 256, 1, 1,
                                  bufs1, 3, &params1, sizeof(params1), 256 * sizeof(float));

    // Intra-pass barrier before Dispatch 2 reads out_a and applies DIFFERENT inline_params + valid bonus!
    stream->stage_barrier(dynamo::StageBarrier::DispatchToDispatch);
    const ScaleBiasParams params2{0.5f, -1.0f, kNumFloats, 1u};
    const dynamo::BufferView bufs2[3] = {out_a, bonus_buf, out_b};
    stream->dispatch_threadgroups(p_scale, 4, 1, 1, 256, 1, 1,
                                  bufs2, 3, &params2, sizeof(params2), 256 * sizeof(float));

    // GPU-driven Indirect Dispatch inside the SAME encoder:
    const IndirectGridParams ind_p{5u, 1u, 1u, 10u};
    const dynamo::BufferView ind_w_bufs[1] = {indirect_args};
    stream->dispatch_threadgroups(p_ind_write, 1, 1, 1, 32, 1, 1,
                                  ind_w_bufs, 1, &ind_p, sizeof(ind_p), 0);

    stream->stage_barrier(dynamo::StageBarrier::DispatchToDispatch);

    const dynamo::BufferView ind_acc_bufs[1] = {indirect_counter};
    stream->dispatch_threadgroups_indirect(p_ind_acc, indirect_args.gpu_addr, 64, 1, 1,
                                           ind_acc_bufs, 1, &ind_p, sizeof(ind_p), 0);

    // Copy final compute result into unwired L1/SSD-style buffer without switching encoders!
    stream->stage_barrier(dynamo::StageBarrier::DispatchToBlit);
    stream->copy_buffer(out_b, unwired_dst.view(0, kNumFloats * sizeof(float)),
                        kNumFloats * sizeof(float));

    CHECK_TRUE(stream->dispatches_in_current_frame() == 4u, "4 compute dispatches recorded in frame");

    uint64_t sig = 0;
    CHECK_STATUS(stream->commit(&sig));
    CHECK_TRUE(sig == 1u, "First frame signals event value 1");
    CHECK_STATUS(stream->wait_event(sig));
    CHECK_TRUE(stream->completed_event_value() >= sig, "completed_event_value() reflects signaled frame");

    // Verify numerical outputs of chained unified-encoder operations:
    const float* got = static_cast<const float*>(unwired_dst.host_ptr);
    for (uint32_t i = 0; i < kNumFloats; ++i) {
        const float x   = static_cast<float>(i) * 0.5f - 10.0f;
        const float y1  = x * 2.0f + 3.0f;
        const float exp = y1 * 0.5f - 1.0f + 1.25f;
        if (std::fabs(got[i] - exp) > 1e-5f) {
            std::fprintf(stderr, "[FAIL] Mismatch at i=%u: got=%f expected=%f\n", i, got[i], exp);
            mmap_buf = dynamo::MetalBuffer{};
            ::munmap(mapped, static_cast<size_t>(kMmapBytes));
            return false;
        }
    }

    // Expected indirect sum over tgid=0..4: (10+0) + (10+1) + (10+2) + (10+3) + (10+4) = 60
    const uint32_t ind_sum = *static_cast<const uint32_t*>(indirect_counter.host_ptr);
    CHECK_TRUE(ind_sum == 60u, "GPU indirect dispatch executed exact dynamic grid (sum == 60)");

    // 5. Test Triple MTL4CommandAllocator Ring Wrap-Around (10 back-to-back pipelined frames)
    //    + Lock-free TokenFeedbackSlot ring + Async IO MTLSharedEvent wait!
    constexpr uint32_t kTotalSteps = 10;
    dynamo::BufferView feedback_ring;
    CHECK_STATUS(arena->alloc(kTotalSteps * sizeof(dynamo::TokenFeedbackSlot), 128, &feedback_ring));
    std::memset(feedback_ring.host_ptr, 0, kTotalSteps * sizeof(dynamo::TokenFeedbackSlot));

    // Launch background thread simulating NVMe pread worker signaling IO event after 15 ms
    std::thread io_worker([&stream]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        stream->signal_io_event_from_cpu(42);
    });

    uint64_t last_sig = 0;
    for (uint32_t step = 0; step < kTotalSteps; ++step) {
        CHECK_STATUS(stream->begin_frame());
        if (step == 0) {
            stream->wait_io_event_on_gpu(42);
        }
        const FeedbackParams fp{step, 7u, static_cast<int32_t>(1000 + step * 10), 4u};
        const dynamo::BufferView fbufs[1] = {feedback_ring};
        stream->dispatch_threadgroups(p_feedback, 1, 1, 1, 32, 1, 1,
                                      fbufs, 1, &fp, sizeof(fp), 0);
        CHECK_STATUS(stream->commit(&last_sig));
    }

    io_worker.join();
    CHECK_STATUS(stream->wait_event(last_sig));
    CHECK_TRUE(stream->completed_event_value() == last_sig, "All 10 pipelined frames signaled");

    const auto* slots = static_cast<const dynamo::TokenFeedbackSlot*>(feedback_ring.host_ptr);
    for (uint32_t step = 0; step < kTotalSteps; ++step) {
        CHECK_TRUE(slots[step].num_emitted == 4u && slots[step].seq_id == 7u && slots[step].step_index == step,
                   "TokenFeedbackSlot metadata intact across allocator ring wrap-around");
        CHECK_TRUE(slots[step].token_ids[0] == static_cast<int32_t>(1000 + step * 10) &&
                       slots[step].token_ids[3] == static_cast<int32_t>(1000 + step * 10 + 3),
                   "TokenFeedbackSlot token_ids intact");
    }

    // 6. Test M5 Max Metal 4 NAX `mpp::tensor_ops::matmul2d` (64x64 * 32x64^T -> 64x32 float)
    dynamo::BufferView nax_a, nax_b, nax_c;
    CHECK_STATUS(arena->alloc(64 * 64 * sizeof(uint16_t), 256, &nax_a));
    CHECK_STATUS(arena->alloc(32 * 64 * sizeof(uint16_t), 256, &nax_b));
    CHECK_STATUS(arena->alloc(64 * 32 * sizeof(float),    256, &nax_c));

    auto* a_bf16 = static_cast<uint16_t*>(nax_a.host_ptr);
    auto* b_bf16 = static_cast<uint16_t*>(nax_b.host_ptr);
    for (int m = 0; m < 64; ++m) {
        for (int k = 0; k < 64; ++k) {
            a_bf16[m * 64 + k] = float_to_bf16_rne(0.125f * static_cast<float>((m + k) % 13 - 6));
        }
    }
    for (int n = 0; n < 32; ++n) {
        for (int k = 0; k < 64; ++k) {
            b_bf16[n * 64 + k] = float_to_bf16_rne(0.25f * static_cast<float>((n * 3 + k) % 11 - 5));
        }
    }

    CHECK_STATUS(stream->begin_frame());
    stream->fill_buffer(nax_c, 64 * 32 * sizeof(float), 0);
    stream->stage_barrier(dynamo::StageBarrier::BlitToDispatch);
    const dynamo::BufferView nax_bufs[3] = {nax_a, nax_b, nax_c};
    stream->dispatch_threadgroups(p_nax, 1, 1, 1, 128, 1, 1, nax_bufs, 3, nullptr, 0, 0);
    CHECK_STATUS(stream->commit(&last_sig));
    CHECK_STATUS(stream->wait_event(last_sig));

    const float* c_out = static_cast<const float*>(nax_c.host_ptr);
    float max_err = 0.0f;
    for (int m = 0; m < 64; ++m) {
        for (int n = 0; n < 32; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < 64; ++k) {
                ref += bf16_to_float(a_bf16[m * 64 + k]) * bf16_to_float(b_bf16[n * 64 + k]);
            }
            const float diff = std::fabs(c_out[m * 32 + n] - ref);
            if (diff > max_err) max_err = diff;
        }
    }
    std::printf("[INFO] NAX 64x32x64 bfloat->float max_err = %.6g | last_gpu_duration_us = %.2f us\n",
                static_cast<double>(max_err), stream->last_gpu_duration_us());
    CHECK_TRUE(max_err == 0.0f || max_err < 1e-5f, "M5 Max NAX matmul2d matches exact BF16->FP32 reference");

    // Release MetalBuffer wrapping mmap BEFORE munmap!
    mmap_buf = dynamo::MetalBuffer{};
    ::munmap(mapped, static_cast<size_t>(kMmapBytes));
    return true;
}

// Round 4 Item 2a: Verify acquire-release feedback synchronization prevents async GPU errors
// from slipping past wait_event(k) and poisoning request k + 1.
bool test_r4_wait_event_feedback_sync() {
    std::mt19937_64 rng(0x4F00D004ull);
    constexpr uint32_t kFrames = 150;
    auto telem = std::make_shared<dynamo::StreamTelemetry>();

    uint32_t injected_errors = 0;
    uint32_t caught_errors   = 0;

    for (uint32_t frame = 1; frame <= kFrames; ++frame) {
        const bool inject_err = (rng() % 5u) == 0u;
        const uint32_t delay_us = static_cast<uint32_t>(rng() % 400u);
        const std::string expected_msg = "injected_gpu_fault_frame_" + std::to_string(frame);
        if (inject_err) ++injected_errors;

        telem->mark_committed(frame);

        // Simulate Metal 4 async MTL4CommitFeedback arriving AFTER MTLSharedEvent signals.
        std::thread fb_thread([telem, frame, inject_err, delay_us, expected_msg]() {
            if (delay_us > 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
            telem->deliver_feedback(frame, inject_err, inject_err ? expected_msg : "", 123.5);
        });

        const bool synced = telem->wait_for_feedback(frame, 1000u);
        CHECK_TRUE(synced, "wait_for_feedback must observe async feedback completion");
        CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) >= frame,
                   "contiguous_feedback_seq >= event_value after wait_for_feedback");

        const dynamo::Status st = telem->consume_gpu_error();
        fb_thread.join();

        if (inject_err) {
            CHECK_TRUE(!st.ok() && st.code == dynamo::ErrorCode::BackendError,
                       "async GPU error delivered on exact failing frame");
            CHECK_TRUE(st.message.find(expected_msg) != std::string::npos,
                       "GPU error message matches exact failing frame");
            ++caught_errors;
        } else {
            CHECK_TRUE(st.ok(), "clean frame must never inherit an error from a previous frame");
        }
    }
    CHECK_TRUE(injected_errors > 10u && caught_errors == injected_errors,
               "every injected async GPU error caught on its exact frame");

    // Verify wait_for_feedback is bounded when a feedback callback never arrives (timeout without hang).
    telem->mark_committed(kFrames + 1u);
    const auto t0 = std::chrono::steady_clock::now();
    const bool timed_out = !telem->wait_for_feedback(kFrames + 1u, 15u);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK_TRUE(timed_out && elapsed_ms >= 10 && elapsed_ms < 500, "bounded timeout on missing feedback");

    std::printf("[PASS] test_r4_wait_event_feedback_sync (%u frames, %u errors caught)\n", kFrames, caught_errors);
    return true;
}

// Round 4 Items 2b + 2c: Ephemeral wired-budget accounting (shared/private/shard transfer/unwired bypass)
// + stage_inline_constants overflow failure propagates OutOfMemory instead of silently using dummy_zero_buf_!
bool test_r4_wired_budget_and_inline_overflow(dynamo::MetalDevice& dev) {
    auto* cdev = dynamic_cast<dynamo::ConcreteMetalDevice*>(&dev);
    CHECK_TRUE(cdev != nullptr, "ConcreteMetalDevice downcast");

    const uint64_t orig_budget = dev.wired_budget_bytes();
    struct BudgetRestorer {
        dynamo::ConcreteMetalDevice* d;
        uint64_t b;
        ~BudgetRestorer() { d->set_wired_budget_bytes_for_test(b); }
    } restorer{cdev, orig_budget};

    // --- 2c. Ephemeral wired accounting + deterministic randomized property test ---
    const uint64_t base_wired = cdev->residency().total_wired_residency_bytes();
    constexpr uint64_t kHeadroom = 16ULL * 1024ULL * 1024ULL; // 16 MiB tight test budget above baseline
    const uint64_t tight_budget = base_wired + kHeadroom;
    cdev->set_wired_budget_bytes_for_test(tight_budget);

    {
        // Unwired shared buffer MUST NOT consume wired budget even if larger than headroom!
        dynamo::MetalBuffer unwired_big;
        CHECK_STATUS(dev.alloc_unwired_shared(kHeadroom + 4ULL * 1024ULL * 1024ULL, &unwired_big));
        CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == base_wired,
                   "alloc_unwired_shared does not consume wired budget");

        // Shared buffer within headroom succeeds & updates ephemeral_wired_bytes.
        dynamo::MetalBuffer b1;
        CHECK_STATUS(dev.alloc_shared(6ULL * 1024ULL * 1024ULL, dynamo::kDynamoPageAlign, &b1));
        CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == base_wired + 6ULL * 1024ULL * 1024ULL,
                   "alloc_shared accounted in ephemeral wired residency");

        // Promoting to persistent shard transfers bytes without double-counting!
        const uint64_t before_promote = cdev->residency().total_wired_residency_bytes();
        const uint64_t shard_before   = cdev->residency().wired_bytes();
        CHECK_STATUS(dev.add_to_residency_shard(5, b1));
        CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == before_promote,
                   "add_to_residency_shard does not double-count ephemeral wired bytes");
        CHECK_TRUE(cdev->residency().wired_bytes() == shard_before + 6ULL * 1024ULL * 1024ULL,
                   "add_to_residency_shard adds bytes to persistent wired_bytes");

        // Private buffer exceeding remaining 10 MiB headroom must fail with OutOfMemory.
        dynamo::MetalBuffer over_priv;
        const dynamo::Status st_priv = dev.alloc_private(12ULL * 1024ULL * 1024ULL, dynamo::kDynamoPageAlign, &over_priv);
        CHECK_TRUE(!st_priv.ok() && st_priv.code == dynamo::ErrorCode::OutOfMemory,
                   "alloc_private exceeding wired budget returns OutOfMemory");

        // Shared buffer exceeding remaining 10 MiB headroom must fail with OutOfMemory.
        dynamo::MetalBuffer over_sh;
        const dynamo::Status st_sh = dev.alloc_shared(12ULL * 1024ULL * 1024ULL, dynamo::kDynamoPageAlign, &over_sh);
        CHECK_TRUE(!st_sh.ok() && st_sh.code == dynamo::ErrorCode::OutOfMemory,
                   "alloc_shared exceeding wired budget returns OutOfMemory");
    }
    CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == base_wired,
               "freeing buffers restores exact baseline wired residency");

    // Randomized property test over 250 steps: shared/private/unwired allocs, shard promotions, frees.
    {
        struct LiveBuf {
            dynamo::MetalBuffer buf;
            uint64_t            wired_bytes = 0;
            bool                in_shard    = false;
        };
        std::vector<LiveBuf> live;
        uint64_t shadow_wired = base_wired;
        std::mt19937_64 rng(0x5A1E2027ull);

        for (uint32_t step = 0; step < 250u; ++step) {
            const uint32_t op = static_cast<uint32_t>(rng() % 100u);
            if (op < 45u && live.size() < 24u) {
                const uint64_t pages = 1u + (rng() % 256u); // 16 KiB .. 4 MiB
                const uint64_t bytes = pages * dynamo::kDynamoPageAlign;
                const uint32_t kind  = static_cast<uint32_t>(rng() % 3u);
                dynamo::MetalBuffer mb;
                dynamo::Status st = dynamo::Status::Ok();
                if (kind == 0u) {
                    st = dev.alloc_shared(bytes, dynamo::kDynamoPageAlign, &mb);
                } else if (kind == 1u) {
                    st = dev.alloc_private(bytes, dynamo::kDynamoPageAlign, &mb);
                } else {
                    st = dev.alloc_unwired_shared(bytes, &mb);
                }
                const bool wired = (kind != 2u);
                const bool should_fit = !wired || (shadow_wired + bytes <= tight_budget);
                CHECK_TRUE(st.ok() == should_fit, "property: alloc matches exact wired budget oracle");
                if (st.ok()) {
                    if (wired) shadow_wired += bytes;
                    live.push_back(LiveBuf{std::move(mb), wired ? bytes : 0u, false});
                } else {
                    CHECK_TRUE(st.code == dynamo::ErrorCode::OutOfMemory, "property: rejection code is OutOfMemory");
                }
            } else if (op < 70u && !live.empty()) {
                const size_t idx = static_cast<size_t>(rng() % live.size());
                if (live[idx].wired_bytes > 0u && !live[idx].in_shard) {
                    const uint32_t shard = static_cast<uint32_t>(rng() % dynamo::kMaxResidencyShards);
                    CHECK_STATUS(dev.add_to_residency_shard(shard, live[idx].buf));
                    live[idx].in_shard = true;
                }
            } else if (!live.empty()) {
                const size_t idx = static_cast<size_t>(rng() % live.size());
                shadow_wired -= live[idx].wired_bytes;
                live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
            }
            CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == shadow_wired,
                       "property: total_wired_residency_bytes == shadow_wired");
            CHECK_TRUE(shadow_wired <= tight_budget, "property: wired residency never exceeds budget");
        }
        live.clear();
        CHECK_TRUE(cdev->residency().total_wired_residency_bytes() == base_wired,
                   "property: all wired bytes reclaimed after clear");
    }

    // --- 2b. stage_inline_constants overflow failure must NOT silently bind dummy_zero_buf_ ---
    cdev->set_wired_budget_bytes_for_test(orig_budget);
    std::unique_ptr<dynamo::MetalCommandStream> stream;
    CHECK_STATUS(dynamo::MetalCommandStream::create(dev, dynamo::kMaxArgTableSlots, &stream));

    dynamo::MetalPipeline p_scale;
    CHECK_STATUS(dev.get_pipeline("k_scale_bias_tg", &p_scale));

    dynamo::MetalBuffer src_buf, dst_buf;
    CHECK_STATUS(dev.alloc_shared(256 * sizeof(float), 256, &src_buf));
    CHECK_STATUS(dev.alloc_shared(256 * sizeof(float), 256, &dst_buf));
    auto* src_f = static_cast<float*>(src_buf.host_ptr);
    auto* dst_f = static_cast<float*>(dst_buf.host_ptr);
    for (uint32_t i = 0; i < 256u; ++i) {
        src_f[i] = 2.0f;
        dst_f[i] = 777.0f; // sentinel: must NOT be overwritten when overflow fails!
    }

    // Tighten wired budget to 512 KiB headroom so a 2 MiB inline-constant overflow slab MUST fail with OutOfMemory.
    const uint64_t stream_wired = cdev->residency().total_wired_residency_bytes();
    cdev->set_wired_budget_bytes_for_test(stream_wired + 512ULL * 1024ULL);

    CHECK_STATUS(stream->begin_frame());
    const dynamo::BufferView bufs[3] = {src_buf.view(), dynamo::BufferView{}, dst_buf.view()};
    const ScaleBiasParams params{3.0f, 5.0f, 256u, 0u};
    // Inline slab is 2 MiB = 32768 * 64 B aligned slots; dispatch 32770 times to trigger overflow.
    for (uint32_t i = 0; i < 32770u; ++i) {
        stream->dispatch_threadgroups(p_scale, 1, 1, 1, 256, 1, 1, bufs, 3, &params, sizeof(params),
                                      256 * sizeof(float));
    }
    uint64_t fail_sig = 999u;
    const dynamo::Status ov_st = stream->commit(&fail_sig);
    CHECK_TRUE(!ov_st.ok() && ov_st.code == dynamo::ErrorCode::OutOfMemory,
               "inline constant overflow allocation failure propagates OutOfMemory on commit()");
    CHECK_TRUE(fail_sig == 0u, "failed frame does not signal an event");
    // Because the failed frame was aborted without committing, the sentinel in dst_buf must be completely untouched!
    for (uint32_t i = 0; i < 256u; ++i) {
        CHECK_TRUE(dst_f[i] == 777.0f, "aborted overflow frame never executed kernel with zeroed constants");
    }

    // Restore budget and confirm the command stream recovers cleanly on the very next frame!
    cdev->set_wired_budget_bytes_for_test(orig_budget);
    CHECK_STATUS(stream->begin_frame());
    stream->dispatch_threadgroups(p_scale, 1, 1, 1, 256, 1, 1, bufs, 3, &params, sizeof(params), 256 * sizeof(float));
    uint64_t ok_sig = 0u;
    CHECK_STATUS(stream->commit(&ok_sig));
    CHECK_TRUE(ok_sig > 0u, "recovered frame signals valid event");
    CHECK_STATUS(stream->wait_event(ok_sig));
    for (uint32_t i = 0; i < 256u; ++i) {
        CHECK_TRUE(std::fabs(dst_f[i] - 11.0f) < 1e-5f, "recovered frame computes exact 2*3 + 5 == 11");
    }

    std::printf("[PASS] test_r4_wired_budget_and_inline_overflow\n");
    return true;
}

// Round 5 Item 3a: StreamTelemetry out-of-order deliver_feedback regression + 200-trial random permutation
// property test (proving N+1 delivered before N NEVER wakes wait_for_feedback(N) early or misses N's fault!).
bool test_r5_stream_telemetry_out_of_order() {
    // --- Targeted regression: deliver_feedback(2) BEFORE deliver_feedback(1, err) ---
    {
        auto telem = std::make_shared<dynamo::StreamTelemetry>();
        telem->mark_committed(1);
        telem->mark_committed(2);

        // Out-of-order: frame 2 completes cleanly BEFORE frame 1 faults!
        telem->deliver_feedback(2, false, "", 50.0);
        CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == 0u,
                   "contiguous_feedback_seq must stay 0 when only seq 2 arrived");
        CHECK_TRUE(telem->is_delivered(2) && !telem->is_delivered(1),
                   "bitmap records seq 2 delivered and seq 1 still pending");

        // wait_for_feedback(1) MUST NOT wake early on seq 2!
        CHECK_TRUE(!telem->wait_for_feedback(1, 15u),
                   "wait_for_feedback(1) must block (timeout) when only seq 2 arrived");
        // wait_for_feedback(2) DOES wake because seq 2 itself is marked delivered.
        CHECK_TRUE(telem->wait_for_feedback(2, 15u),
                   "wait_for_feedback(2) wakes when seq 2 itself is delivered");

        // Now deliver frame 1's GPU fault asynchronously while main thread waits on frame 1.
        std::thread fault_thr([telem]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            telem->deliver_feedback(1, true, "frame1_gpu_fault_r5", 90.0);
        });
        CHECK_TRUE(telem->wait_for_feedback(1, 1000u),
                   "wait_for_feedback(1) wakes once seq 1 is delivered");
        fault_thr.join();

        CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == 2u,
                   "contiguous_feedback_seq advances to 2 once gap at 1 fills");
        const dynamo::Status st = telem->consume_gpu_error();
        CHECK_TRUE(!st.ok() && st.code == dynamo::ErrorCode::BackendError &&
                       st.message.find("frame1_gpu_fault_r5") != std::string::npos,
                   "frame 1 GPU fault caught without being missed due to out-of-order seq 2");
        CHECK_TRUE(telem->consume_gpu_error().ok(), "error cleared after consume_gpu_error");
    }

    // --- Overflow window (>64 frames skew) targeted regression ---
    {
        auto telem = std::make_shared<dynamo::StreamTelemetry>();
        constexpr uint64_t kSkew = 72u;
        telem->mark_committed(kSkew);
        for (uint64_t s = kSkew; s >= 2u; --s) {
            telem->deliver_feedback(s, false, "", 10.0);
            CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == 0u,
                       "contiguous stays 0 while seq 1 missing (even >64 skew)");
            CHECK_TRUE(telem->is_delivered(s) && !telem->is_delivered(1),
                       "overflow & bitmap track delivered seqs accurately");
        }
        telem->deliver_feedback(1u, true, "skew_frame1_err", 12.0);
        CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == kSkew,
                   "contiguous advances across all 72 frames once seq 1 arrives");
        CHECK_TRUE(!telem->consume_gpu_error().ok(), "skew frame 1 error observed");
    }

    // --- 200-trial deterministic-seed randomized permutation delivery property test ---
    std::mt19937_64 rng(0x5E05C0DEull);
    constexpr uint32_t kTrials = 200u;
    for (uint32_t trial = 0; trial < kTrials; ++trial) {
        const uint32_t N = 2u + static_cast<uint32_t>(rng() % 78u); // 2..79 (exercises both 64-bit mask & overflow)
        std::vector<uint64_t> perm(N);
        for (uint32_t i = 0; i < N; ++i) perm[i] = i + 1u;
        std::shuffle(perm.begin(), perm.end(), rng);

        // Pick a target frame to wait on concurrently from a waiter thread, and a random fault frame.
        const uint64_t target_seq = 1u + (rng() % N);
        const uint64_t fault_seq  = (trial % 2u == 0u) ? target_seq : (1u + (rng() % N));
        const bool     has_fault  = (trial % 3u != 0u);

        auto telem = std::make_shared<dynamo::StreamTelemetry>();
        telem->mark_committed(N);

        std::vector<bool> oracle_delivered(N + 1u, false);
        std::atomic<bool> target_actually_delivered{false};
        std::atomic<bool> early_wakeup{false};
        std::atomic<bool> waiter_saw_true{false};

        std::thread waiter([&]() {
            const bool ok = telem->wait_for_feedback(target_seq, 2000u);
            waiter_saw_true.store(ok, std::memory_order_release);
            if (!target_actually_delivered.load(std::memory_order_acquire)) {
                early_wakeup.store(true, std::memory_order_release);
            }
        });

        for (uint32_t idx = 0; idx < N; ++idx) {
            const uint64_t seq = perm[idx];
            if (seq == target_seq) {
                // Brief yield before delivering target so waiter thread is parked in wait_for_feedback.
                std::this_thread::yield();
                target_actually_delivered.store(true, std::memory_order_release);
            }
            const bool err_here = has_fault && (seq == fault_seq);
            telem->deliver_feedback(seq, err_here, err_here ? ("perm_err_" + std::to_string(seq)) : "", 5.0);
            oracle_delivered[seq] = true;

            // Compute exact maximal contiguous prefix oracle.
            uint64_t want_contig = 0;
            while (want_contig < N && oracle_delivered[want_contig + 1u]) {
                ++want_contig;
            }
            CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == want_contig,
                       "prop: contiguous_feedback_seq matches exact maximal contiguous prefix");
            CHECK_TRUE(telem->is_delivered(seq), "prop: delivered seq marked delivered");
        }

        waiter.join();
        CHECK_TRUE(waiter_saw_true.load(), "prop: waiter completed without timeout");
        CHECK_TRUE(!early_wakeup.load(), "prop: waiter NEVER woke before target_seq was delivered");
        CHECK_TRUE(telem->contiguous_feedback_seq.load(std::memory_order_acquire) == N,
                   "prop: contiguous_feedback_seq == N after full permutation");

        const dynamo::Status err_st = telem->consume_gpu_error();
        if (has_fault) {
            CHECK_TRUE(!err_st.ok() && err_st.code == dynamo::ErrorCode::BackendError,
                       "prop: injected GPU fault always observed");
        } else {
            CHECK_TRUE(err_st.ok(), "prop: fault-free trial reports Ok");
        }
    }

    std::printf("[PASS] test_r5_stream_telemetry_out_of_order (%u random permutation trials)\n", kTrials);
    return true;
}

// Round 5 Item 3c: Multi-threaded completed_event_value() monotonicity test.
bool test_r5_completed_event_monotonicity(dynamo::MetalDevice& dev) {
    std::unique_ptr<dynamo::MetalCommandStream> stream;
    CHECK_STATUS(dynamo::MetalCommandStream::create(dev, dynamo::kMaxArgTableSlots, &stream));

    dynamo::MetalPipeline p_scale;
    CHECK_STATUS(dev.get_pipeline("k_scale_bias_tg", &p_scale));

    dynamo::MetalBuffer src_buf, dst_buf;
    CHECK_STATUS(dev.alloc_shared(256 * sizeof(float), 256, &src_buf));
    CHECK_STATUS(dev.alloc_shared(256 * sizeof(float), 256, &dst_buf));
    const dynamo::BufferView bufs[3] = {src_buf.view(), dynamo::BufferView{}, dst_buf.view()};
    const ScaleBiasParams params{1.0f, 1.0f, 256u, 0u};

    constexpr uint64_t kFrames = 60u;
    std::atomic<bool> done{false};
    std::atomic<uint32_t> regressions{0};
    std::atomic<uint64_t> total_reads{0};

    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) {
        readers.emplace_back([&]() {
            uint64_t prev = 0;
            while (!done.load(std::memory_order_acquire)) {
                const uint64_t cur = stream->completed_event_value();
                if (cur < prev || cur > kFrames) {
                    regressions.fetch_add(1, std::memory_order_relaxed);
                }
                prev = cur;
                total_reads.fetch_add(1, std::memory_order_relaxed);
            }
            const uint64_t final_v = stream->completed_event_value();
            if (final_v < prev || final_v > kFrames) {
                regressions.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    uint64_t last_sig = 0;
    for (uint64_t f = 0; f < kFrames; ++f) {
        CHECK_STATUS(stream->begin_frame());
        stream->dispatch_threadgroups(p_scale, 1, 1, 1, 256, 1, 1, bufs, 3, &params, sizeof(params),
                                      256 * sizeof(float));
        CHECK_STATUS(stream->commit(&last_sig));
    }
    CHECK_STATUS(stream->wait_event(last_sig));
    done.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();

    CHECK_TRUE(regressions.load() == 0u, "completed_event_value is strictly monotonic across concurrent readers");
    CHECK_TRUE(stream->completed_event_value() == kFrames, "final completed_event_value == kFrames");
    CHECK_TRUE(total_reads.load() > 0u, "concurrent readers actively polled completed_event_value");

    std::printf("[PASS] test_r5_completed_event_monotonicity (%llu frames, %llu concurrent reads)\n",
                static_cast<unsigned long long>(kFrames),
                static_cast<unsigned long long>(total_reads.load()));
    return true;
}

// Round 5 Item 4: ResidencyManager::register_ephemeral shard-corruption zero-leak regression +
// add_to_shard concurrent non-dip property test.
bool test_r5_residency_shard_and_nondip(dynamo::MetalDevice& dev) {
    auto* cdev = dynamic_cast<dynamo::ConcreteMetalDevice*>(&dev);
    CHECK_TRUE(cdev != nullptr, "ConcreteMetalDevice downcast");
    auto& res = cdev->residency();

    const uint64_t base_shard = res.wired_bytes();
    const uint64_t base_eph   = res.ephemeral_wired_bytes();
    const uint64_t base_total = res.total_wired_residency_bytes();

    // --- Targeted regression: add_to_shard -> register_ephemeral -> destroy must NOT corrupt shard or leak ---
    {
        dynamo::MetalBuffer b;
        constexpr uint64_t kBytes = 4ULL * 1024ULL * 1024ULL;
        CHECK_STATUS(dev.alloc_shared(kBytes, dynamo::kDynamoPageAlign, &b));
        CHECK_STATUS(res.add_to_shard(7u, b));
        CHECK_TRUE(b.impl->shard_idx == 7, "buffer assigned to shard 7");
        CHECK_TRUE(res.wired_bytes() == base_shard + kBytes, "wired_bytes includes shard buffer");
        CHECK_TRUE(res.ephemeral_wired_bytes() == base_eph, "ephemeral_wired_bytes excludes shard buffer");

        // Re-registering an already-sharded buffer as ephemeral MUST be a safe no-op!
        CHECK_STATUS(res.register_ephemeral(b.impl.get()));
        CHECK_TRUE(b.impl->shard_idx == 7, "register_ephemeral did NOT overwrite shard_idx to -1");
        CHECK_TRUE(res.wired_bytes() == base_shard + kBytes, "wired_bytes unchanged after register_ephemeral");
        CHECK_TRUE(res.ephemeral_wired_bytes() == base_eph, "ephemeral_wired_bytes not double-counted");
        CHECK_TRUE(res.total_wired_residency_bytes() == base_total + kBytes, "total wired bytes exact");
    }
    // After buffer destruction: both counters must return to exact baseline (zero leak!).
    CHECK_TRUE(res.wired_bytes() == base_shard, "zero wired_bytes leak after destroy");
    CHECK_TRUE(res.ephemeral_wired_bytes() == base_eph, "zero ephemeral_wired_bytes leak after destroy");
    CHECK_TRUE(res.total_wired_residency_bytes() == base_total, "zero total wired leak after destroy");

    // --- Concurrent non-dip property test during add_to_shard promotions ---
    {
        std::mt19937_64 rng(0xD1DF00D5ull);
        constexpr uint32_t kIters = 120u;
        std::atomic<uint64_t> expected_min_wired{base_total};
        std::atomic<bool> stop{false};
        std::atomic<uint32_t> dip_count{0};
        std::atomic<uint64_t> samples{0};

        // Reader continuously samples both lock-free (ephemeral first, then wired — matching release order)
        // and locked total_wired_residency_bytes(), asserting zero transient under-report dips!
        std::thread reader([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                const uint64_t min_w = expected_min_wired.load(std::memory_order_acquire);
                const uint64_t eph   = res.ephemeral_wired_bytes();
                const uint64_t sh    = res.wired_bytes();
                const uint64_t sum   = eph + sh;
                const uint64_t locked_tot = res.total_wired_residency_bytes();
                if (sum < min_w || locked_tot < min_w) {
                    dip_count.fetch_add(1, std::memory_order_relaxed);
                }
                samples.fetch_add(1, std::memory_order_relaxed);
            }
        });

        std::vector<dynamo::MetalBuffer> live;
        live.reserve(kIters);
        uint64_t running_total = base_total;

        for (uint32_t it = 0; it < kIters; ++it) {
            const uint64_t pages = 1u + (rng() % 4u); // 16 KiB .. 64 KiB (<= 8 MiB total across 120 buffers)
            const uint64_t bytes = pages * dynamo::kDynamoPageAlign;
            const uint32_t shard = static_cast<uint32_t>(rng() % dynamo::kMaxResidencyShards);

            dynamo::MetalBuffer b;
            CHECK_STATUS(dev.alloc_shared(bytes, dynamo::kDynamoPageAlign, &b));
            live.push_back(std::move(b));
            running_total += bytes;
            // Monotonically non-decreasing while reader is active (nothing freed until reader joins):
            // true wired residency is strictly >= running_total throughout add_to_shard!
            expected_min_wired.store(running_total, std::memory_order_release);

            // Promote to shard: concurrent reader MUST NEVER observe eph + sh < running_total!
            CHECK_STATUS(res.add_to_shard(shard, live.back()));
            // Also poke register_ephemeral while sharded to verify idempotence under concurrency.
            CHECK_STATUS(res.register_ephemeral(live.back().impl.get()));
        }

        stop.store(true, std::memory_order_release);
        reader.join();
        live.clear();

        CHECK_TRUE(dip_count.load() == 0u, "zero transient under-report dips observed during add_to_shard");
        CHECK_TRUE(samples.load() > 0u, "concurrent non-dip reader sampled residency");
        CHECK_TRUE(res.total_wired_residency_bytes() == base_total, "zero leak after non-dip property storm");
    }

    std::printf("[PASS] test_r5_residency_shard_and_nondip\n");
    return true;
}

} // namespace

int main() {
    @autoreleasepool {
        std::unique_ptr<dynamo::MetalDevice> dev;
        const dynamo::Status st = dynamo::MetalDevice::create(&dev);
        if (!st.ok()) {
            std::fprintf(stderr, "[FAIL] MetalDevice::create failed (%d): %s\n",
                         static_cast<int>(st.code), st.message.c_str());
            return 1;
        }

        const auto tmp_dir = std::filesystem::temp_directory_path() /
                             ("dynamo_metal_runtime_test_" + std::to_string(::getpid()));
        std::string metallib_path;
        if (!compile_test_metallib(tmp_dir, &metallib_path)) {
            std::filesystem::remove_all(tmp_dir);
            return 1;
        }

        const dynamo::Status lib_st = dev->load_metallib(metallib_path);
        if (!lib_st.ok()) {
            std::fprintf(stderr, "[FAIL] load_metallib failed: %s\n", lib_st.message.c_str());
            std::filesystem::remove_all(tmp_dir);
            return 1;
        }

        const bool ok = test_device_and_residency(*dev) &&
                        test_arena(*dev) &&
                        test_mmap_and_unified_stream(*dev, tmp_dir) &&
                        test_r4_wait_event_feedback_sync() &&
                        test_r4_wired_budget_and_inline_overflow(*dev) &&
                        test_r5_stream_telemetry_out_of_order() &&
                        test_r5_completed_event_monotonicity(*dev) &&
                        test_r5_residency_shard_and_nondip(*dev);

        std::filesystem::remove_all(tmp_dir);
        if (!ok) {
            return 1;
        }
        std::printf("[PASS] All dynamo_metal Metal 4 + NAX runtime tests passed!\n");
        return 0;
    }
}

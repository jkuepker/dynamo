// tests/test_cache.cpp — Comprehensive CPU + NVMe Unit Tests for Module 5 (`kv-ssd-cache`):
//   1. BLAKE3 determinism & official RFC test vectors (single/multi-chunk Merkle tree)
//   2. Asymmetric WHT-128 & block-quantized KV codec + KVPoolGeometry + per-visit BufferView slicers
//   3. `open_verify(k)` / `commit_open(n_accepted)` zero-rollback cursor & `truncate` invariants
//   4. Mandatory `min_pass_rows >= 17` bitwise prefix backoff math across `rem = 0..20` & Ring Snapshot unroll/reroll
//   5. Real 16 KiB `F_NOCACHE` + `F_RDAHEAD=0` NVMe SSD write/read/checksum/LRU-eviction roundtrip + throughput
//   6. Two-Tier RAM + SSD Radix Prefix Tree longest-prefix match, Copy-On-Write (COW), and RAM->SSD demotion
//   7. 16-stream Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`) lifecycle & Prometheus stress test

#include "../src/cache/blake3.hpp"
#include "../src/cache/cache_internal.hpp"
#include "../src/cache/kv_pool_views.hpp"
#include "../src/cache/scheduler.hpp"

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
#include <string>
#include <unistd.h>
#include <vector>

namespace dynamo {
struct MetalBufferImpl {
    void*    ptr  = nullptr;
    uint64_t size = 0;
    bool     owns = false;

    ~MetalBufferImpl() {
        if (owns && ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};
} // namespace dynamo

namespace {

using namespace dynamo;
using namespace dynamo::cache;

#define TEST_ASSERT(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);\
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

// Local anonymous-namespace MetalDevice & MetalCommandStream test shim
// (zero symbol collision when linked alongside `dynamo_metal` on `main`!).
class TestMetalDevice final : public MetalDevice {
public:
    TestMetalDevice() {
        caps_.name                          = "Apple M5 Max (Test Unified Memory Shim)";
        caps_.recommended_working_set_bytes = 96ULL * 1024 * 1024 * 1024;
        caps_.max_buffer_length             = 32ULL * 1024 * 1024 * 1024;
        caps_.supports_metal4               = true;
        caps_.supports_nax                  = true;
        caps_.supports_bfloat16             = true;
    }

    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override {
        return allocated_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t wired_budget_bytes() const noexcept override {
        return 64ULL * 1024 * 1024 * 1024;
    }

    Status load_metallib(const std::string&) override { return Status::Ok(); }
    Status get_pipeline(std::string_view, MetalPipeline*) override { return Status::Ok(); }

    Status alloc_shared(uint64_t bytes, uint64_t alignment, MetalBuffer* out) override {
        if (out == nullptr || bytes == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "alloc_shared invalid args");
        }
        uint64_t align = std::max<uint64_t>(alignment, kSsdFileAlign);
        uint64_t sz    = align_up(bytes, align);
        void* raw      = nullptr;
        if (::posix_memalign(&raw, static_cast<size_t>(align), static_cast<size_t>(sz)) != 0 || raw == nullptr) {
            return Status::Err(ErrorCode::OutOfMemory, "posix_memalign failed");
        }
        auto impl  = std::make_shared<MetalBufferImpl>();
        impl->ptr  = raw;
        impl->size = sz;
        impl->owns = true;

        out->impl     = std::move(impl);
        out->size     = bytes;
        out->host_ptr = raw;
        out->gpu_addr = reinterpret_cast<uint64_t>(raw);
        allocated_bytes_.fetch_add(sz, std::memory_order_relaxed);
        return Status::Ok();
    }

    Status alloc_unwired_shared(uint64_t bytes, MetalBuffer* out) override {
        return alloc_shared(bytes, kSsdFileAlign, out);
    }

    Status alloc_private(uint64_t bytes, uint64_t alignment, MetalBuffer* out) override {
        return alloc_shared(bytes, alignment, out);
    }

    Status wrap_mmap_readonly(void* page_aligned_ptr, uint64_t bytes, MetalBuffer* out) override {
        auto impl     = std::make_shared<MetalBufferImpl>();
        impl->ptr     = page_aligned_ptr;
        impl->size    = bytes;
        impl->owns    = false;
        out->impl     = std::move(impl);
        out->size     = bytes;
        out->host_ptr = page_aligned_ptr;
        out->gpu_addr = reinterpret_cast<uint64_t>(page_aligned_ptr);
        return Status::Ok();
    }

    Status warmup_wire_buffer(const BufferView&) override { return Status::Ok(); }
    Status add_to_residency_shard(uint32_t, const MetalBuffer&) override { return Status::Ok(); }
    Status commit_residency_shards() override { return Status::Ok(); }

private:
    DeviceCapabilities    caps_{};
    std::atomic<uint64_t> allocated_bytes_{0};
};

class TestMetalCommandStream final : public MetalCommandStream {
public:
    Status begin_frame() override { return Status::Ok(); }
    void wait_io_event_on_gpu(uint64_t) override {}
    void signal_io_event_from_cpu(uint64_t) override {}
    void set_arg_address(uint32_t, uint64_t) override {}
    void dispatch_threadgroups(const MetalPipeline&, uint32_t, uint32_t, uint32_t,
                               uint32_t, uint32_t, uint32_t, const BufferView*, uint32_t,
                               const void*, uint32_t, uint32_t) override {}
    void dispatch_threadgroups_indirect(const MetalPipeline&, uint64_t,
                                        uint32_t, uint32_t, uint32_t, const BufferView*, uint32_t,
                                        const void*, uint32_t, uint32_t) override {}
    void stage_barrier(StageBarrier) override {}

    void copy_buffer(const BufferView& src, const BufferView& dst, uint64_t bytes) override {
        if (src.host_ptr != nullptr && dst.host_ptr != nullptr && bytes > 0) {
            std::memcpy(dst.host_ptr, src.host_ptr, static_cast<size_t>(bytes));
        }
    }

    void fill_buffer(const BufferView& dst, uint64_t bytes, uint8_t value) override {
        if (dst.host_ptr != nullptr && bytes > 0) {
            std::memset(dst.host_ptr, value, static_cast<size_t>(bytes));
        }
    }

    Status commit(uint64_t* out_signal_value) override {
        uint64_t v = ++ev_;
        if (out_signal_value) *out_signal_value = v;
        return Status::Ok();
    }

    Status wait_event(uint64_t) override { return Status::Ok(); }
    uint64_t completed_event_value() const noexcept override { return ev_; }
    double last_gpu_duration_us() const noexcept override { return 10.0; }
    uint32_t dispatches_in_current_frame() const noexcept override { return 0; }

private:
    uint64_t ev_ = 0;
};

// ============================================================================
// Test 1: Official BLAKE3 Test Vectors & Chained Key Determinism
// ============================================================================
void test_blake3_vectors() {
    std::printf("[TEST 1] Verifying BLAKE3 official RFC test vectors & determinism...\n");

    // Official BLAKE3 test vector for empty input (len = 0)
    Hash256 h0 = blake3_hash(nullptr, 0);
    std::string hex0 = hash_to_hex(h0);
    TEST_ASSERT(hex0 == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
                "BLAKE3 empty string vector mismatch");

    // Official BLAKE3 test pattern: byte[i] = i % 251
    std::vector<uint8_t> pattern(4096);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>(i % 251);
    }

    // len = 1 (0x00)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1)) ==
                "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
                "BLAKE3 1-byte vector mismatch");

    // len = 64 (1 full block)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 64)) ==
                "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
                "BLAKE3 64-byte vector mismatch");

    // len = 65 (2 blocks)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 65)) ==
                "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
                "BLAKE3 65-byte vector mismatch");

    // len = 1024 (1 full chunk)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1024)) ==
                "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
                "BLAKE3 1024-byte vector mismatch");

    // len = 1025 (2 chunks -> exercises Merkle tree parent node compression!)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 1025)) ==
                "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
                "BLAKE3 1025-byte multi-chunk Merkle vector mismatch");

    // len = 2048 (2 full chunks)
    TEST_ASSERT(hash_to_hex(blake3_hash(pattern.data(), 2048)) ==
                "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
                "BLAKE3 2048-byte vector mismatch");

    // Incremental vs one-shot equivalence for 4096 bytes
    Hash256 oneshot = blake3_hash(pattern.data(), 4096);
    Blake3Hasher inc;
    size_t pos = 0;
    size_t step = 17;
    while (pos < 4096) {
        size_t take = std::min(step, 4096 - pos);
        inc.update(pattern.data() + pos, take);
        pos += take;
        step = (step * 3 + 7) % 313 + 1;
    }
    TEST_ASSERT(inc.finalize() == oneshot, "Incremental BLAKE3 must match one-shot");

    // Hex roundtrip
    Hash256 decoded{};
    TEST_ASSERT(hex_to_hash(hash_to_hex(oneshot), &decoded) && decoded == oneshot,
                "hex_to_hash roundtrip failed");

    std::printf("  -> PASS (all official BLAKE3 single & multi-chunk vectors exact)\n");
}

// ============================================================================
// Test 2: Asymmetric WHT-128 & Block-Quantized KV Codec + Geometry & Views
// ============================================================================
void test_wht128_and_kv_geometry() {
    std::printf("[TEST 2] Verifying WHT-128 orthogonality, asymmetric KV quant, and geometry...\n");

    // 1. Check WHT-128 self-inverse and inner-product preservation: (H q) . (H k) == q . k
    float q[128], k[128], q_rot[128], k_rot[128];
    float dot_orig = 0.0f;
    for (int i = 0; i < 128; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f;
        // Inject a large channel outlier into K (simulating post-sconv key outlier before WHT)
        k[i] = (i == 13) ? 14.0f : (std::cos(static_cast<float>(i) * 0.53f) * 0.8f);
        q_rot[i] = q[i];
        k_rot[i] = k[i];
        dot_orig += q[i] * k[i];
    }

    quant::wht128_inplace(q_rot);
    quant::wht128_inplace(k_rot);

    float dot_rot = 0.0f;
    for (int i = 0; i < 128; ++i) {
        dot_rot += q_rot[i] * k_rot[i];
    }
    TEST_ASSERT(std::fabs(dot_orig - dot_rot) < 1e-4f,
                "WHT-128 must preserve Euclidean inner product dot(H q, H k) == dot(q, k)");

    // Apply WHT-128 a second time to verify self-inverse: H(H(k)) == k
    quant::wht128_inplace(k_rot);
    for (int i = 0; i < 128; ++i) {
        TEST_ASSERT(std::fabs(k_rot[i] - k[i]) < 1e-5f,
                    "WHT-128 must be self-inverse");
    }

    // 2. Test KVPoolGeometry across all 4 KVDtypes and 64 / 256 page sizes
    auto g_bf16_256 = KVPoolGeometry::compute(KVDtype::BF16, 256);
    TEST_ASSERT(g_bf16_256.full_token_bytes == 32768ULL, "BF16 full_token_bytes must be 32 KiB");
    TEST_ASSERT(g_bf16_256.global_page_bytes == 8ULL * 1024 * 1024, "BF16 256-tok page must be 8 MiB");
    TEST_ASSERT(g_bf16_256.swa_rings_bytes == 170393600ULL, "BF16 SWA rings must be 162.5 MiB");
    TEST_ASSERT(g_bf16_256.conv_rings_bytes == 12140544ULL, "Conv rings must be 11.58 MiB (12,140,544 B)");

    auto g_bf16_64 = KVPoolGeometry::compute(KVDtype::BF16, 64);
    TEST_ASSERT(g_bf16_64.global_page_bytes == 2ULL * 1024 * 1024, "BF16 64-tok page must be 2 MiB");

    auto g_wht_q4 = KVPoolGeometry::compute(KVDtype::WHT_KQ8B16_VQ4B32, 256);
    TEST_ASSERT(g_wht_q4.full_token_bytes == 13824ULL, "WHT_KQ8B16_VQ4B32 full_token_bytes must be 13.5 KiB");
    TEST_ASSERT(g_wht_q4.global_page_bytes == 3538944ULL, "WHT_KQ8B16_VQ4B32 256-tok page must be 3.54 MB");
    TEST_ASSERT((g_wht_q4.global_page_bytes % kSsdFileAlign) == 0, "Global page must be 16 KiB aligned");

    // 3. Test quantize_kv_row / dequantize_kv_row across all 4 KVDtypes
    float k_row[kKVDim], v_row[kKVDim], k_rec[kKVDim], v_rec[kKVDim];
    for (uint32_t i = 0; i < kKVDim; ++i) {
        k_row[i] = ((i % 128) == 7) ? 9.5f : std::sin(static_cast<float>(i) * 0.11f);
        v_row[i] = std::cos(static_cast<float>(i) * 0.19f); // Unit-RMS smooth V
    }
    uint8_t packed_k[4096], packed_v[4096];

    for (KVDtype dt : {KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
        quant::quantize_kv_row(k_row, dt, /*is_key=*/true, packed_k);
        quant::dequantize_kv_row(packed_k, dt, /*is_key=*/true, k_rec);

        quant::quantize_kv_row(v_row, dt, /*is_key=*/false, packed_v);
        quant::dequantize_kv_row(packed_v, dt, /*is_key=*/false, v_rec);

        double err_k = 0.0, norm_k = 0.0, err_v = 0.0, norm_v = 0.0;
        for (uint32_t i = 0; i < kKVDim; ++i) {
            double dk = static_cast<double>(k_rec[i]) - k_row[i];
            double dv = static_cast<double>(v_rec[i]) - v_row[i];
            err_k  += dk * dk;
            norm_k += static_cast<double>(k_row[i]) * k_row[i];
            err_v  += dv * dv;
            norm_v += static_cast<double>(v_row[i]) * v_row[i];
        }
        double rel_k = std::sqrt(err_k / norm_k);
        double rel_v = std::sqrt(err_v / norm_v);
        TEST_ASSERT(rel_k < 0.015, "Key relative L2 quant error exceeded threshold");
        double v_tol = (dt == KVDtype::WHT_KQ8B16_VQ4B32) ? 0.12 : 0.015;
        TEST_ASSERT(rel_v < v_tol, "Value relative L2 quant error exceeded threshold");
    }

    std::printf("  -> PASS (WHT-128 exact, all 4 KVDtypes verified)\n");
}

// ============================================================================
// Test 3: `open_verify(k)` / `commit_open(n_accepted)` Zero-Rollback Cursor
// ============================================================================
void test_open_verify_zero_rollback() {
    std::printf("[TEST 3] Verifying open_verify / commit_open O(1) zero-rollback invariants...\n");

    TestMetalDevice dev;
    EngineConfig cfg{};
    cfg.max_num_seqs        = 4;
    cfg.kv_page_tokens      = 64;
    cfg.ram_cache_max_bytes = 64ULL * 1024 * 1024; // 64 MiB
    cfg.kv_dtype            = KVDtype::WHT_KQ8B16_VQ8B32;

    Hash256 fp = blake3_hash("test-fp-open-verify", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");

    SequenceKVState* slot = nullptr;
    TEST_ASSERT(mgr->acquire_slot(101, &slot).ok() && slot != nullptr, "acquire_slot failed");

    // Verify per-visit KV views across all 48 visits (40 SWA + 8 full) and DSpark views
    for (uint32_t v = 0; v < kNumVisits; ++v) {
        VisitKVViews vv = get_visit_kv_views(*mgr, *slot, v);
        TEST_ASSERT(vv.kv_cache_k.valid() && vv.kv_cache_v.valid(), "kv_cache_k/v must be valid");
        TEST_ASSERT(vv.kv_scales_k.valid() && vv.kv_scales_v.valid(), "kv_scales_k/v must be valid for WHT_KQ8B16_VQ8B32");
        TEST_ASSERT(vv.conv_ring_k.valid() && vv.conv_ring_v.valid() &&
                    vv.conv_ring_attn.valid() && vv.conv_ring_mlp.valid(),
                    "conv rings must be valid");
        if (is_full_visit(v)) {
            TEST_ASSERT(vv.kv_hot_bf16.valid() && vv.page_table.valid(), "full visit hot_bf16/page_table must be valid");
        }
    }
    DSparkKVViews dv = get_dspark_kv_views(*slot);
    for (uint32_t l = 0; l < kDsparkNumLayers; ++l) {
        TEST_ASSERT(dv.kv_k[l].valid() && dv.kv_v[l].valid(), "DSpark kv_k/v must be valid");
    }
    TEST_ASSERT(dv.dspark_ring_cap == 1040, "DSpark L0/L2 ring cap must be 1040");
    TEST_ASSERT(dv.dspark_l1_cap >= 4096 + kRingMargin, "DSpark L1 initial linear cap must be >= 4112");
    TEST_ASSERT(dv.f_rnn_ring.valid(), "DSpark f_rnn_ring must be valid");

    // Simulate committed length P = 60 (near 64-token page boundary!)
    TEST_ASSERT(mgr->ensure_capacity(*slot, 60).ok(), "ensure_capacity(60) failed");
    slot->seq_len = 60;
    TEST_ASSERT(slot->full_page_ids.size() == 1, "60 tokens should use 1 64-tok page");

    // Reject invalid candidate_rows (0 or > kRingMargin=16)
    TEST_ASSERT(!mgr->open_verify(*slot, 0).ok(), "open_verify(0) must fail");
    TEST_ASSERT(!mgr->open_verify(*slot, kRingMargin + 1).ok(), "open_verify(17) must fail");

    // Open verify for R = 8 rows ([60..68), crossing the 64-tok page boundary):
    // Must pre-allocate page 2 WITHOUT advancing slot->seq_len!
    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) failed");
    TEST_ASSERT(slot->seq_len == 60, "open_verify MUST NOT advance committed seq_len!");
    TEST_ASSERT(slot->full_page_ids.size() == 2, "open_verify crossing page boundary must pre-allocate page 2");

    // Case A: 0 accepted tokens (full speculative rejection / rollback):
    mgr->commit_open(*slot, 0);
    TEST_ASSERT(slot->seq_len == 60, "commit_open(0) must leave seq_len at 60 with 0.00ms rollback");

    // Case B: Open verify R = 8 again, accept 1 bonus token (0 drafts accepted -> accepted_plus_bonus = 1):
    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) #2 failed");
    TEST_ASSERT(slot->seq_len == 60, "seq_len still 60 during open_verify");
    mgr->commit_open(*slot, 1);
    TEST_ASSERT(slot->seq_len == 61, "commit_open(1) must advance seq_len to 61");

    // Case C: Open verify R = 7, accept 5 drafts + 1 bonus = 6 tokens (crosses 64-tok boundary to 67):
    TEST_ASSERT(mgr->open_verify(*slot, 7).ok(), "open_verify(7) failed");
    mgr->commit_open(*slot, 6);
    TEST_ASSERT(slot->seq_len == 67, "commit_open(6) must advance seq_len to 67");

    // Case D: Truncate back to 50 tokens -> frees page 2!
    mgr->truncate(*slot, 50);
    TEST_ASSERT(slot->seq_len == 50, "truncate(50) must rewind seq_len to 50");
    TEST_ASSERT(slot->full_page_ids.size() == 1, "truncate(50) must release trailing page");

    mgr->release_slot(101);
    std::printf("  -> PASS (open_verify / commit_open / truncate invariants exact)\n");
}

// ============================================================================
// Test 4: `min_pass_rows >= 17` Backoff Math (rem=0..20) & Ring Snapshot Roundtrip
// ============================================================================
void test_min_pass_rows_backoff_and_ring_snapshot() {
    std::printf("[TEST 4] Verifying min_pass_rows >= 17 backoff math (rem=0..20) & Ring Snapshots...\n");

    const uint32_t snap_len = 1024;
    // Test rem = 0 .. 20 where prompt_len = snap_len + rem
    for (uint32_t rem = 0; rem <= 20; ++rem) {
        uint32_t prompt_len = snap_len + rem;
        uint32_t resume     = align_resume_len_bitwise(prompt_len, snap_len, snap_len);

        if (rem == 0) {
            // rem = 0 requires a 17-token backoff, which exceeds kRingMargin = 16 -> returns 0 (cold prefill)
            TEST_ASSERT(resume == 0, "rem=0 (17-token backoff > kRingMargin=16) must return 0");
            continue;
        }

        TEST_ASSERT(resume > 0, "resume must be > 0 for snap_len=1024, rem=1..20");
        uint32_t actual_suffix = prompt_len - resume;
        TEST_ASSERT(actual_suffix >= kMinPrefillPassRows,
                    "Uncached suffix after align_resume_len_bitwise MUST always be >= 17 rows!");

        if (rem < kMinPrefillPassRows) {
            uint32_t expected_backoff = kMinPrefillPassRows - rem; // 1..16 (within kRingMargin=16!)
            TEST_ASSERT(expected_backoff <= kRingMargin, "backoff must be within kRingMargin=16");
            TEST_ASSERT(resume == snap_len - expected_backoff, "resume must equal snap_len - (17 - rem)");
            TEST_ASSERT(actual_suffix == 17u, "backed-off suffix must be exactly 17 tokens");
        } else {
            // rem >= 17: zero backoff needed!
            TEST_ASSERT(resume == snap_len, "rem >= 17 must require 0 backoff");
            TEST_ASSERT(actual_suffix == rem, "rem >= 17 suffix must equal rem");
        }
    }

    // Outside ring margin check: if candidate_resume is already > 16 below snapshot_len, must return 0
    TEST_ASSERT(align_resume_len_bitwise(1030, 1007, 1024) == 0,
                "Resume outside [snapshot_len - 16, snapshot_len] must fall back to 0");
    // Prompt shorter than or equal to 17 tokens must return 0 (cold prefill)
    TEST_ASSERT(align_resume_len_bitwise(17, 10, 10) == 0,
                "prompt_len <= 17 must return 0");

    // Test canonical Leaf Ring Snapshot unroll & reroll roundtrip with wraparound (prompt_len = 1500 > 1040)
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs        = 2;
    cfg.kv_page_tokens      = 256;
    cfg.ram_cache_max_bytes = 64ULL * 1024 * 1024;
    cfg.kv_dtype            = KVDtype::BF16;

    Hash256 fp = blake3_hash("test-ring-snap", 14);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");

    SequenceKVState* slot_src = nullptr;
    SequenceKVState* slot_dst = nullptr;
    TEST_ASSERT(mgr->acquire_slot(1, &slot_src).ok(), "acquire slot_src failed");
    TEST_ASSERT(mgr->acquire_slot(2, &slot_dst).ok(), "acquire slot_dst failed");

    const uint32_t N = 1500; // Wraps 1040 SWA/DSpark-L0/L2 rings, 19 conv ring, and 64 f_rnn ring, while DSpark L1 stays linear!
    KVPoolGeometry geom = KVPoolGeometry::compute(cfg.kv_dtype, cfg.kv_page_tokens);
    DSparkKVViews dv_src = get_dspark_kv_views(*slot_src);
    DSparkKVViews dv_dst = get_dspark_kv_views(*slot_dst);

    // Stamp deterministic position-dependent patterns into slot_src's SWA, conv, DSpark (L0 ring + L1 linear), and hot_bf16
    auto* swa_u32     = static_cast<uint32_t*>(slot_src->swa_kv_rings.host_ptr);
    auto* conv_u16    = static_cast<uint16_t*>(slot_src->conv_rings.host_ptr);
    auto* dkv_l0_u32  = static_cast<uint32_t*>(dv_src.kv_k[0].host_ptr);
    auto* dkv_l1_u32  = static_cast<uint32_t*>(dv_src.kv_k[1].host_ptr);
    auto* frnn_u16    = static_cast<uint16_t*>(slot_src->dspark_f_rnn_ring.host_ptr);
    auto* hot_u32     = static_cast<uint32_t*>(slot_src->full_hot_bf16.host_ptr);

    const uint64_t head_row_u32   = (kHeadDim * sizeof(uint16_t)) / sizeof(uint32_t); // 64 u32s
    const uint64_t dspark_row_u32 = (kKVDim * sizeof(uint16_t)) / sizeof(uint32_t);   // 512 u32s

    // Populate SWA and DSpark L0 ring for positions [N - 1040 .. N - 1] at (pos % 1040)
    for (uint32_t pos = N - geom.swa_ring_cap; pos < N; ++pos) {
        uint32_t r = pos % geom.swa_ring_cap;
        swa_u32[r * head_row_u32]       = 0xA0000000u ^ pos;
        dkv_l0_u32[r * dspark_row_u32]  = 0xD0000000u ^ pos;
    }
    // Populate DSpark L1 LINEARLY for ALL positions [0 .. N - 1] (no mod 1040!)
    for (uint32_t pos = 0; pos < N; ++pos) {
        dkv_l1_u32[pos * dspark_row_u32] = 0xE1000000u ^ pos;
    }
    // Populate Conv ring for positions [N - 19 .. N - 1] at (pos % 19)
    for (uint32_t pos = N - geom.conv_ring_rows; pos < N; ++pos) {
        uint32_t r = pos % geom.conv_ring_rows;
        conv_u16[r * kKVDim] = static_cast<uint16_t>(pos & 0xFFFFu);
    }
    // Populate DSpark f_rnn ring for positions [N - 64 .. N - 1] at (pos % 64)
    for (uint32_t pos = N - kDsparkFRnnRingLen; pos < N; ++pos) {
        uint32_t r = pos % kDsparkFRnnRingLen;
        frnn_u16[r * kHiddenSize] = static_cast<uint16_t>((pos * 7u) & 0xFFFFu);
    }
    for (size_t i = 0; i < geom.full_hot_bf16_bytes / sizeof(uint32_t); ++i) {
        hot_u32[i] = static_cast<uint32_t>(0x55AA0000u ^ i);
    }

    std::vector<int32_t> prompt_toks(N);
    for (uint32_t i = 0; i < N; ++i) prompt_toks[i] = static_cast<int32_t>(i + 10);

    LeafRingSnapshotData snap{};
    auto t_cap0 = std::chrono::steady_clock::now();
    TEST_ASSERT(capture_leaf_ring_snapshot(*slot_src, geom, stream, prompt_toks.data(), N, fp, &snap).ok(),
                "capture_leaf_ring_snapshot failed");
    double cap_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cap0).count();
    double cap_gbs = (static_cast<double>(snap.total_payload_bytes()) / 1e9) / (cap_ms * 1e-3);
    std::printf("  [perf] capture_leaf_ring_snapshot (%llu MiB): %.2f ms (%.2f GB/s)\n",
                static_cast<unsigned long long>(snap.total_payload_bytes() / (1024 * 1024)), cap_ms, cap_gbs);
    TEST_ASSERT(snap.swa_rows == 1040 && snap.dspark_ctx_rows == N,
                "Snapshot must capture 1040 SWA rows and all N=1500 linear DSpark L1 rows!");

    // Reject 17-token backoff (> kRingMargin=16)
    TEST_ASSERT(!restore_leaf_ring_snapshot(*slot_dst, geom, stream, snap, N - 17u).ok(),
                "restore_leaf_ring_snapshot must reject backoff > kRingMargin(16)");

    // Restore into slot_dst with a 10-token backoff (`resume_len = 1490`, simulating `rem = 7 < 17`)
    const uint32_t resume_len = N - 10u; // 1490
    TEST_ASSERT(restore_leaf_ring_snapshot(*slot_dst, geom, stream, snap, resume_len).ok(),
                "restore_leaf_ring_snapshot with 10-token backoff failed");

    const auto* dst_swa_u32    = static_cast<const uint32_t*>(slot_dst->swa_kv_rings.host_ptr);
    const auto* dst_conv_u16   = static_cast<const uint16_t*>(slot_dst->conv_rings.host_ptr);
    const auto* dst_dkv_l0_u32 = static_cast<const uint32_t*>(dv_dst.kv_k[0].host_ptr);
    const auto* dst_dkv_l1_u32 = static_cast<const uint32_t*>(dv_dst.kv_k[1].host_ptr);
    const auto* dst_frnn_u16   = static_cast<const uint16_t*>(slot_dst->dspark_f_rnn_ring.host_ptr);
    const auto* dst_hot_u32    = static_cast<const uint32_t*>(slot_dst->full_hot_bf16.host_ptr);

    // Every visible SWA & DSpark-L0 key at resume_len = 1490 ([1490 - 1024 .. 1489]) must match slot_src bit-for-bit!
    for (uint32_t pos = resume_len - kSlidingWindow; pos < resume_len; ++pos) {
        uint32_t r = pos % geom.swa_ring_cap;
        TEST_ASSERT(dst_swa_u32[r * head_row_u32] == (0xA0000000u ^ pos),
                    "Restored SWA ring mismatch at backed-off cursor");
        TEST_ASSERT(dst_dkv_l0_u32[r * dspark_row_u32] == (0xD0000000u ^ pos),
                    "Restored DSpark L0 ring mismatch at backed-off cursor");
    }
    // Every DSpark L1 linear key [0 .. resume_len - 1] (including pos < 460 older than 1040!) must match bit-for-bit!
    for (uint32_t pos = 0; pos < resume_len; ++pos) {
        TEST_ASSERT(dst_dkv_l1_u32[pos * dspark_row_u32] == (0xE1000000u ^ pos),
                    "Restored DSpark L1 unbounded linear KV mismatch!");
    }
    // Every causal conv history row at resume_len = 1490 ([1487, 1488, 1489]) must match slot_src bit-for-bit!
    for (uint32_t pos = resume_len - kSConvHistory; pos < resume_len; ++pos) {
        uint32_t r = pos % geom.conv_ring_rows;
        TEST_ASSERT(dst_conv_u16[r * kKVDim] == static_cast<uint16_t>(pos & 0xFFFFu),
                    "Restored Short-Conv history mismatch at backed-off cursor");
    }
    // DSpark f_rnn at (resume_len - 1) % 64 must match!
    for (uint32_t pos = resume_len - 40; pos < resume_len; ++pos) {
        uint32_t r = pos % kDsparkFRnnRingLen;
        TEST_ASSERT(dst_frnn_u16[r * kHiddenSize] == static_cast<uint16_t>((pos * 7u) & 0xFFFFu),
                    "Restored DSpark f_rnn ring mismatch");
    }
    TEST_ASSERT(std::memcmp(dst_hot_u32, hot_u32, static_cast<size_t>(geom.full_hot_bf16_bytes)) == 0,
                "Restored full_hot_bf16 mismatch");

    mgr->release_slot(1);
    mgr->release_slot(2);
    std::printf("  -> PASS (min_pass_rows>=17 backoff math & wrap-around Ring Snapshot restore bit-exact)\n");
}

// ============================================================================
// Test 5: Real 16 KiB `F_NOCACHE` + `F_RDAHEAD=0` NVMe SSD Store & Throughput
// ============================================================================
void test_ssd_store_nocache_and_throughput(const std::string& ssd_test_dir) {
    std::printf("[TEST 5] Verifying 16 KiB F_NOCACHE + F_RDAHEAD=0 NVMe SSD roundtrip, checksum & LRU...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    Hash256 build_fp = blake3_hash("dynamo-m5-max-ssd-test", 22);
    const uint64_t page_bytes = 8ULL * 1024 * 1024; // 8 MiB (256-tok BF16 Global Page)
    const uint64_t disk_page_bytes = kSsdFileAlign + page_bytes; // 16 KiB header + 8 MiB payload

    // Allow quota for at most 4 pages (so writing 6 pages forces 2 LRU evictions!)
    const uint64_t quota_bytes = 4ULL * disk_page_bytes + (200ULL * 1024 * 1024);

    SsdStore ssd;
    TEST_ASSERT(ssd.init(ssd_test_dir, build_fp, quota_bytes, /*io_threads=*/4).ok(),
                "SsdStore::init failed");

    // 1. Write 4 x 8 MiB Global Pages (32 MiB) and measure parallel 4-worker F_NOCACHE read throughput
    std::vector<Hash256> page_hashes(4);
    std::vector<AlignedBuffer> write_bufs(4);
    std::vector<AlignedBuffer> read_bufs(4);
    std::vector<void*> read_ptrs(4);

    auto t_w0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) {
        page_hashes[i] = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &write_bufs[i]).ok(), "alloc write_buf failed");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &read_bufs[i]).ok(), "alloc read_buf failed");
        read_ptrs[i] = read_bufs[i].ptr;

        auto* u64_ptr = reinterpret_cast<uint64_t*>(write_bufs[i].ptr);
        for (size_t k = 0; k < page_bytes / sizeof(uint64_t); ++k) {
            u64_ptr[k] = (static_cast<uint64_t>(i) << 48) ^ (k * 0x9E3779B97F4A7C15ULL);
        }

        TEST_ASSERT(ssd.write_global_page(page_hashes[i], 256, KVDtype::BF16,
                                          write_bufs[i].ptr, page_bytes).ok(),
                    "write_global_page failed");
        TEST_ASSERT(ssd.has_global_page(page_hashes[i]), "has_global_page should be true");
    }
    auto t_w1 = std::chrono::steady_clock::now();
    double write_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
    double write_gbs = (static_cast<double>(4ULL * disk_page_bytes) / 1e9) / (write_ms * 1e-3);

    uint64_t total_read_bytes = 0;
    double   batch_read_ms    = 0.0;
    TEST_ASSERT(ssd.read_global_pages_batch(page_hashes, 256, KVDtype::BF16,
                                            read_ptrs, page_bytes,
                                            &total_read_bytes, &batch_read_ms).ok(),
                "read_global_pages_batch failed");
    TEST_ASSERT(total_read_bytes == 4ULL * disk_page_bytes, "total_read_bytes mismatch");
    double read_gbs = (static_cast<double>(total_read_bytes) / 1e9) / (batch_read_ms * 1e-3);

    for (int i = 0; i < 4; ++i) {
        TEST_ASSERT(std::memcmp(write_bufs[i].ptr, read_bufs[i].ptr, static_cast<size_t>(page_bytes)) == 0,
                    "Parallel F_NOCACHE pread payload mismatch vs written page");
    }

    // 2. Test full 174.1 MiB Leaf Ring Snapshot (.idt) write & F_NOCACHE read roundtrip
    LeafRingSnapshotData tail_out{};
    tail_out.entry_hash       = blake3_hash("leaf-tail-16k", 13);
    tail_out.build_fp         = build_fp;
    tail_out.prompt_len       = 4096;
    tail_out.swa_rows         = 1040;
    tail_out.dspark_ctx_rows  = 1040;
    tail_out.kv_dtype         = KVDtype::BF16;
    tail_out.has_dspark_state = true;
    tail_out.swa_bytes        = 170393600ULL; // 162.5 MiB
    tail_out.conv_bytes       = 12140544ULL;  // 11.58 MiB
    tail_out.dspark_bytes     = 13074432ULL;  // 12.47 MiB
    tail_out.hot_bf16_bytes   = 2228224ULL;   // 2.125 MiB
    uint64_t tail_total       = tail_out.total_payload_bytes();

    TEST_ASSERT(AlignedBuffer::allocate(tail_total, &tail_out.payload).ok(), "alloc tail payload failed");
    auto* tail_u64 = reinterpret_cast<uint64_t*>(tail_out.payload.ptr);
    for (size_t k = 0; k < tail_total / sizeof(uint64_t); k += 512) {
        tail_u64[k] = 0xCAFEBABE00000000ULL ^ k;
    }

    auto t_tw0 = std::chrono::steady_clock::now();
    TEST_ASSERT(ssd.write_leaf_tail(tail_out).ok(), "write_leaf_tail failed");
    auto t_tw1 = std::chrono::steady_clock::now();
    double tail_write_ms = std::chrono::duration<double, std::milli>(t_tw1 - t_tw0).count();

    LeafRingSnapshotData tail_in{};
    uint64_t tail_read_bytes = 0;
    double   tail_read_ms    = 0.0;
    TEST_ASSERT(ssd.read_leaf_tail(tail_out.entry_hash, KVDtype::BF16,
                                   &tail_in, &tail_read_bytes, &tail_read_ms).ok(),
                "read_leaf_tail failed");
    TEST_ASSERT(tail_in.prompt_len == 4096 && tail_in.swa_rows == 1040, "read_leaf_tail metadata mismatch");
    TEST_ASSERT(std::memcmp(tail_out.payload.ptr, tail_in.payload.ptr, static_cast<size_t>(tail_total)) == 0,
                "174.1 MiB Leaf Tail F_NOCACHE roundtrip payload mismatch");
    double tail_read_gbs = (static_cast<double>(tail_read_bytes) / 1e9) / (tail_read_ms * 1e-3);

    // 3. Test BLAKE3 payload corruption detection on .ips file
    std::string corrupt_path = ssd.page_path(page_hashes[3]);
    {
        int fd = ::open(corrupt_path.c_str(), O_RDWR);
        TEST_ASSERT(fd >= 0, "open corrupt_path failed");
        uint8_t bad_byte = 0xFF;
        TEST_ASSERT(::pwrite(fd, &bad_byte, 1, static_cast<off_t>(kSsdFileAlign + 128)) == 1,
                    "pwrite corruption failed");
        ::close(fd);
    }
    Status bad_st = ssd.read_global_page(page_hashes[3], 256, KVDtype::BF16, read_bufs[3].ptr, page_bytes);
    TEST_ASSERT(!bad_st.ok() && bad_st.code == ErrorCode::FormatError,
                "Corrupted .ips payload MUST fail BLAKE3 checksum with FormatError!");

    // 4. Test LRU quota enforcement: shrink quota via a new store or write additional pages past quota_bytes
    for (int i = 4; i < 8; ++i) {
        Hash256 h = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(ssd.write_global_page(h, 256, KVDtype::BF16, write_bufs[0].ptr, page_bytes).ok(),
                    "write_global_page for eviction test failed");
    }
    TEST_ASSERT(ssd.current_disk_bytes() <= quota_bytes, "SsdStore disk usage must never exceed max_bytes quota");
    TEST_ASSERT(ssd.evictions_total() >= 1, "LRU eviction must trigger when quota exceeded");
    TEST_ASSERT(ssd.hits_total() == 5, "Prometheus ssd_hits_total must equal 4 pages + 1 leaf tail");

    // 5. Test bounded background async writer thread pool (memory cap + flush_pending)
    ssd.set_max_pending_write_bytes(16ULL * 1024 * 1024); // 16 MiB cap for backpressure test
    std::atomic<uint32_t> async_ran{0};
    // Oversized 32 MiB job (> 16 MiB cap) must be rejected immediately without blocking
    TEST_ASSERT(!ssd.try_enqueue_async_write(32ULL * 1024 * 1024, [&]() { async_ran.fetch_add(1); }),
                "try_enqueue_async_write exceeding max_pending_write_bytes must return false");
    TEST_ASSERT(ssd.dropped_writes_total() == 1, "dropped_writes_total must increment on cap rejection");
    // Valid 8 MiB job within cap must succeed and drain via flush_pending()
    TEST_ASSERT(ssd.try_enqueue_async_write(8ULL * 1024 * 1024, [&]() { async_ran.fetch_add(1); }),
                "try_enqueue_async_write within cap must succeed");
    ssd.flush_pending();
    TEST_ASSERT(async_ran.load() == 1 && ssd.pending_write_bytes() == 0,
                "flush_pending() must drain queued async write jobs and reset pending_write_bytes to 0");
    ssd.set_max_pending_write_bytes(SsdStore::kDefaultMaxPendingWriteBytes);

    ssd.shutdown();
    std::filesystem::remove_all(ssd_test_dir, ec);

    std::printf("  -> PASS (32 MiB 4-thread batch read: %.2f ms [%.2f GB/s], write: %.2f ms [%.2f GB/s]; "
                "189 MiB .idt tail read: %.2f ms [%.2f GB/s], write: %.2f ms)\n",
                batch_read_ms, read_gbs, write_ms, write_gbs,
                tail_read_ms, tail_read_gbs, tail_write_ms);
}

// ============================================================================
// Test 6: Two-Tier RAM + SSD Radix Prefix Tree, COW, and RAM->SSD Demotion
// ============================================================================
void test_two_tier_radix_and_cow(const std::string& ssd_test_dir) {
    std::printf("[TEST 6] Verifying Two-Tier RAM + SSD Radix Prefix Tree, COW & RAM eviction -> SSD restore...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs         = 4;
    cfg.kv_page_tokens       = 64;
    // Size RAM pool to hold only 4 physical global pages (4 * 2 MiB = 8 MiB) so page eviction is exercised!
    cfg.ram_cache_max_bytes  = 4ULL * (2ULL * 1024 * 1024);
    cfg.ssd_cache_dir        = ssd_test_dir;
    cfg.ssd_cache_max_bytes  = 512ULL * 1024 * 1024;
    cfg.ssd_io_threads       = 4;
    cfg.kv_dtype             = KVDtype::BF16;
    cfg.enable_prefix_cache  = true;
    cfg.enable_ring_snapshots = true;

    Hash256 fp = blake3_hash("test-two-tier-radix", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");
    TEST_ASSERT(mgr->pages_total() == 4, "Pool should have exactly 4 physical RAM pages");

    // 1. Sequence 1 prefills a 128-token prompt (2 full pages of 64 tokens) and captures snapshot
    std::vector<int32_t> promptA(128);
    for (uint32_t i = 0; i < 128; ++i) promptA[i] = static_cast<int32_t>(1000 + i);
    promptA[127] = kTokEndMessage; // Inkling turn boundary `<|end_message|>`

    SequenceKVState* slot1 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(1, &slot1).ok(), "acquire slot1 failed");
    TEST_ASSERT(mgr->ensure_capacity(*slot1, 128).ok(), "ensure_capacity(128) failed");
    slot1->seq_len = 128;

    // Stamp distinctive data into slot1's global pages and SWA/conv rings
    VisitKVViews v_full0 = get_visit_kv_views(*mgr, *slot1, 5); // First full visit (v=5)
    auto* full_k_u32 = static_cast<uint32_t*>(v_full0.kv_cache_k.host_ptr);
    int32_t p0_id = slot1->full_page_ids[0];
    int32_t p1_id = slot1->full_page_ids[1];
    const uint64_t page_k_u32 = (64ULL * kKVDim * sizeof(uint16_t)) / sizeof(uint32_t);
    full_k_u32[static_cast<uint64_t>(p0_id) * page_k_u32 + 0] = 0x11112222u;
    full_k_u32[static_cast<uint64_t>(p1_id) * page_k_u32 + 0] = 0x33334444u;
    static_cast<uint32_t*>(slot1->swa_kv_rings.host_ptr)[0]    = 0x77778888u;

    TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, promptA.data(), 128).ok(),
                "capture_prompt_snapshot(promptA) failed");

    // 2. Sequence 2 arrives with multi-turn continuation of promptA: 128 + 10 = 138 tokens!
    // Since rem = 10 < 17, `align_resume_len_bitwise(138, 128, 128)` must back off by `17 - 10 = 7` tokens
    // to `matched_tokens = 121`! And because 121 lands inside page 1 ([64..128)), when Sequence 2 calls
    // `ensure_capacity(*slot2, 138)` to write the 17 suffix tokens [121..138), page 0 ([0..64)) stays
    // zero-copy SHARED between slot1 and slot2, while page 1 ([64..128)) undergoes Copy-On-Write (COW)!
    std::vector<int32_t> promptA_turn2 = promptA;
    for (int i = 0; i < 10; ++i) promptA_turn2.push_back(2000 + i);

    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(2, &slot2).ok(), "acquire slot2 failed");
    PrefixMatch match2{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, promptA_turn2.data(),
                                        static_cast<uint32_t>(promptA_turn2.size()), &match2).ok(),
                "lookup_and_restore(promptA_turn2) failed");

    TEST_ASSERT(match2.raw_matched == 128, "raw_matched must be 128");
    TEST_ASSERT(match2.matched_tokens == 121, "matched_tokens after min_pass_rows>=17 backoff must be 121 (138 - 17)");
    TEST_ASSERT(match2.from_ram && match2.has_leaf_snapshot, "Turn 2 must hit L1 RAM + Leaf Ring Snapshot");
    TEST_ASSERT(slot2->full_page_ids[0] == p0_id, "Full page 0 [0..64) must be zero-copy shared with slot1!");
    TEST_ASSERT(slot2->full_page_ids[1] != p1_id, "Tail page 1 [64..128) containing resume=121 must be COW'd!");
    // Verify COW preserved page 1's existing contents
    int32_t cow_p1_id = slot2->full_page_ids[1];
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(cow_p1_id) * page_k_u32 + 0] == 0x33334444u,
                "COW page 1 must preserve original KV data");
    TEST_ASSERT(static_cast<uint32_t*>(slot2->swa_kv_rings.host_ptr)[0] == 0x77778888u,
                "Restored SWA ring data must match slot1");

    mgr->release_slot(1);
    mgr->release_slot(2);

    // 3. Allocate 4 pages immediately BEFORE manual flush_kv_cache_async_writes to verify that
    //    in-flight async SSD write pins keep Radix PageNode.ref_count and PhysicalPage.ref_count
    //    synchronized and auto-drain on OOM without false OutOfMemory!
    std::vector<int32_t> promptB(256);
    for (uint32_t i = 0; i < 256; ++i) promptB[i] = static_cast<int32_t>(5000 + i);
    SequenceKVState* slot3 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(3, &slot3).ok(), "acquire slot3 failed");
    TEST_ASSERT(mgr->ensure_capacity(*slot3, 256).ok(), "ensure_capacity(256) failed (should evict unpinned promptA RAM pages)");
    mgr->release_slot(3);
    flush_kv_cache_async_writes(*mgr);

    // 4. Now query `promptA_turn2` again: L1 RAM pages were evicted, so it must transparently restore from L2 NVMe SSD!
    SequenceKVState* slot4 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(4, &slot4).ok(), "acquire slot4 failed");
    PrefixMatch match_ssd{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot4, stream, promptA_turn2.data(),
                                        static_cast<uint32_t>(promptA_turn2.size()), &match_ssd).ok(),
                "lookup_and_restore from L2 SSD failed");
    TEST_ASSERT(match_ssd.matched_tokens == 121, "L2 SSD restore must match 121 tokens after backoff");
    TEST_ASSERT(match_ssd.from_ssd && match_ssd.ssd_read_bytes > 0, "L2 SSD restore must report from_ssd and ssd_read_bytes > 0");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[0]) * page_k_u32 + 0] == 0x11112222u,
                "Page 0 restored from L2 NVMe SSD must match original data bit-for-bit!");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[1]) * page_k_u32 + 0] == 0x33334444u,
                "Page 1 restored from L2 NVMe SSD must match original data bit-for-bit!");

    mgr->release_slot(4);
    mgr.reset();

    // 5. Destroy and recreate a fresh KVCacheManager pointing at the same ssd_test_dir (100% empty L1 RAM & RadixTree)
    //    and verify that persisted .ips Global Pages + .idt Leaf Ring Snapshot hydrate cleanly across restarts!
    std::unique_ptr<KVCacheManager> mgr_restart;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr_restart).ok(), "KVCacheManager::create (restart) failed");
    SequenceKVState* slot_restart = nullptr;
    TEST_ASSERT(mgr_restart->acquire_slot(1, &slot_restart).ok(), "acquire slot_restart failed");
    PrefixMatch match_restart{};
    TEST_ASSERT(mgr_restart->lookup_and_restore(*slot_restart, stream, promptA_turn2.data(),
                                                static_cast<uint32_t>(promptA_turn2.size()), &match_restart).ok(),
                "lookup_and_restore across fresh Engine/KVCacheManager restart failed");
    TEST_ASSERT(match_restart.matched_tokens == 121 && match_restart.from_ssd && match_restart.has_leaf_snapshot &&
                match_restart.ssd_read_bytes > 0 && mgr_restart->ssd_hits_total() == 3,
                "Fresh restart L2 SSD hydration must restore 2 global pages + 1 leaf tail snapshot (121 tokens)");
    VisitKVViews v_restart0 = get_visit_kv_views(*mgr_restart, *slot_restart, 5);
    const auto* restart_k_u32 = static_cast<const uint32_t*>(v_restart0.kv_cache_k.host_ptr);
    TEST_ASSERT(restart_k_u32[static_cast<uint64_t>(slot_restart->full_page_ids[0]) * page_k_u32 + 0] == 0x11112222u,
                "Fresh restart L2 SSD Page 0 data mismatch");
    TEST_ASSERT(restart_k_u32[static_cast<uint64_t>(slot_restart->full_page_ids[1]) * page_k_u32 + 0] == 0x33334444u,
                "Fresh restart L2 SSD Page 1 data mismatch");
    TEST_ASSERT(static_cast<const uint32_t*>(slot_restart->swa_kv_rings.host_ptr)[0] == 0x77778888u,
                "Fresh restart L2 SSD Leaf Ring Snapshot SWA data mismatch");
    mgr_restart->release_slot(1);
    mgr_restart.reset();

    // 6. Tight-budget RAM-only LeafRingSnapshot re-insert regression test (verifying zero UAF on overwrite + eviction)
    {
        Hash256 tight_fp = blake3_hash("tight-leaf-budget", 17);
        RadixPrefixTree tight_radix(tight_fp, /*page_tokens=*/64, /*max_ram_snapshot_bytes=*/64ULL * 1024);
        std::vector<int32_t> p1(64, 111);
        std::vector<int32_t> p2(64, 222);

        auto make_snap = [&](const std::vector<int32_t>& toks) {
            auto s = std::make_shared<LeafRingSnapshotData>();
            s->entry_hash = compute_leaf_tail_hash(toks.data(), static_cast<uint32_t>(toks.size()), tight_fp);
            s->build_fp   = tight_fp;
            s->prompt_len = static_cast<uint32_t>(toks.size());
            TEST_ASSERT(AlignedBuffer::allocate(32ULL * 1024, &s->payload).ok(), "tight snap alloc failed");
            return s;
        };

        // Insert p1 (32 KiB) and p2 (32 KiB) -> total 64 KiB == max_ram_snapshot_bytes
        tight_radix.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), /*on_ssd=*/false);
        tight_radix.insert_leaf_snapshot(p2.data(), 64, make_snap(p2), /*on_ssd=*/false);
        TEST_ASSERT(tight_radix.ram_snapshot_bytes_used() == 64ULL * 1024, "tight_radix should hold 64 KiB");

        // Re-insert p1 (which has the oldest tick and !on_ssd) with a new 32 KiB snapshot;
        // must overwrite cleanly without UAF or double-subtraction!
        tight_radix.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), /*on_ssd=*/false);
        TEST_ASSERT(tight_radix.ram_snapshot_bytes_used() == 64ULL * 1024,
                    "Re-inserting oldest RAM-only leaf snapshot must preserve exact budget");
        TEST_ASSERT(tight_radix.get_ram_leaf_snapshot(
                        compute_leaf_tail_hash(p1.data(), 64, tight_fp)) != nullptr,
                    "Re-inserted p1 snapshot must remain valid in RAM");
    }

    std::filesystem::remove_all(ssd_test_dir, ec);
    std::printf("  -> PASS (L1 RAM sharing, COW tail protection, L1 eviction -> L2 SSD restore, and fresh restart L2 hydration verified)\n");
}

// ============================================================================
// Test 7: 16-Stream Continuous Batching Scheduler (`max_batch=16`, `busy_chunk=2048`)
// ============================================================================
void test_scheduler_16_streams() {
    std::printf("[TEST 7] Verifying 16-stream Continuous Batching Scheduler (max_batch=16, busy_chunk=2048)...\n");

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 16;
    cfg.prefill_chunk         = 2048;
    cfg.busy_chunk            = 2048;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1024ULL * 1024 * 1024; // 1 GiB (128 pages of 8 MiB)
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false; // Fast pure-page cache for 16-stream stress test
    cfg.spec.mode             = SpecMode::Cascade;

    Hash256 fp = blake3_hash("test-scheduler-16", 17);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");

    ContinuousBatchScheduler sched(cfg, *mgr, stream);

    // Enqueue 20 requests (16 will enter active slots immediately; 4 will wait in queue)
    // Requests 0..3 have 4096-token prompts (requiring 2 x 2048 chunks); Requests 4..19 have 512-token prompts.
    constexpr uint32_t kTotalReqs = 20;
    std::vector<uint32_t> tokens_received(kTotalReqs, 0);
    std::vector<FinishReason> finish_reasons(kTotalReqs, FinishReason::None);
    std::vector<RequestMetrics> final_metrics(kTotalReqs);

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        GenerationRequest req{};
        req.request_id = r + 1;
        uint32_t plen  = (r < 4) ? 4096u : 512u;
        req.prompt_tokens.resize(plen);
        for (uint32_t i = 0; i < plen; ++i) {
            // Share first 256 tokens across all requests so prefix cache hits!
            req.prompt_tokens[i] = (i < 256) ? static_cast<int32_t>(100 + i)
                                             : static_cast<int32_t>((r + 1) * 10000 + i);
        }
        req.sampling.max_tokens = 12;

        TEST_ASSERT(sched.enqueue(std::move(req), [&, r](const TokenStreamEvent& ev) {
            tokens_received[r] += static_cast<uint32_t>(ev.token_ids.size());
            if (ev.finish_reason != FinishReason::None) {
                finish_reasons[r] = ev.finish_reason;
                final_metrics[r]  = ev.metrics;
            }
        }).ok(), "sched.enqueue failed");
    }

    TEST_ASSERT(sched.num_waiting() == 20 && sched.num_running() == 0, "Initial waiting count must be 20");

    uint32_t step_count = 0;
    bool observed_16_running = false;
    bool observed_busy_chunk_cap = false;

    while (sched.has_work()) {
        SchedulerStepPlan plan{};
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule_next_step failed");
        TEST_ASSERT(!plan.empty(), "plan must not be empty while sched.has_work() is true");

        if (sched.num_running() == 16) {
            observed_16_running = true;
        }

        // Verify busy_chunk=2048 enforcement whenever decode_tasks is non-empty!
        if (!plan.decode_tasks.empty() && !plan.prefill_tasks.empty()) {
            uint32_t total_prefill_this_step = 0;
            for (const auto& pt : plan.prefill_tasks) {
                total_prefill_this_step += pt.chunk_tokens;
            }
            TEST_ASSERT(total_prefill_this_step <= cfg.busy_chunk,
                        "When decode tasks are active, total prefill tokens per step MUST NOT exceed busy_chunk=2048!");
            observed_busy_chunk_cap = true;
        }

        // Execute prefill tasks
        for (const auto& pt : plan.prefill_tasks) {
            int32_t first_tok = pt.is_final_chunk ? 9001 : -1;
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, first_tok).ok(),
                        "complete_prefill_chunk failed");
        }

        // Execute decode tasks (using speculative bursts of 3 tokens: 2 accepted drafts + 1 bonus)
        for (const auto& dt : plan.decode_tasks) {
            int32_t burst[3] = {9002, 9003, 9004};
            TEST_ASSERT(sched.commit_decode_tokens(dt.slot_id, burst, 3,
                                                   /*spec_proposed=*/4, /*spec_accepted=*/2,
                                                   /*from_suffix_automaton=*/(step_count % 2 == 0)).ok(),
                        "commit_decode_tokens failed");
        }

        sched.record_gpu_step_time(0.008);
        step_count += 1;
        TEST_ASSERT(step_count < 200, "Scheduler loop exceeded maximum expected steps");
    }

    TEST_ASSERT(observed_16_running, "Must observe all 16 concurrent slots running simultaneously");
    TEST_ASSERT(observed_busy_chunk_cap, "Must observe busy_chunk=2048 cap during interleaved prefill+decode");

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        TEST_ASSERT(tokens_received[r] == 12, "Every request must generate exactly max_tokens=12 tokens");
        TEST_ASSERT(finish_reasons[r] == FinishReason::Length, "Every request must finish with FinishReason::Length");
        if (r < 16) {
            TEST_ASSERT(final_metrics[r].cached_tokens == 0,
                        "Initial 16 cold requests admitted at step 0 must report cached_tokens=0");
        } else {
            TEST_ASSERT(final_metrics[r].cached_tokens == 256,
                        "Requests 16..19 admitted after batch-0 prefill must report cached_tokens=256!");
        }
    }

    PrometheusSnapshot prom = sched.metrics_snapshot();
    TEST_ASSERT(prom.requests_running == 0 && prom.requests_waiting == 0,
                "All requests must be complete (0 running, 0 waiting)");
    TEST_ASSERT(prom.generation_tokens_total == kTotalReqs * 12ULL,
                "generation_tokens_total must equal 20 * 12 = 240");
    TEST_ASSERT(prom.prefix_cache_hits_total == 4 && prom.prefix_cache_queries_tot == 20,
                "prefix_cache_hits_total must be 4/20 (for requests 16..19)");
    TEST_ASSERT(prom.spec_enabled && prom.spec_draft_tokens_total > 0 && prom.spec_accepted_total > 0,
                "Speculative decoding Prometheus counters must be populated");

    auto slots = sched.slots_status();
    TEST_ASSERT(slots.size() == 16, "slots_status must return 16 slots");
    for (const auto& s : slots) {
        TEST_ASSERT(!s.is_processing, "All 16 slots must be idle at end of stress test");
    }

    std::printf("  -> PASS (20 requests across 16 concurrent slots completed in %u steps; busy_chunk=2048 & /metrics verified)\n",
                step_count);
}

// ============================================================================
// Test 8: v0.10.0 Pre-Faulted Slab Pool Reuse, Pre-Eviction & Fast Parallel Capture
// ============================================================================
void test_v010_snapshot_slab_pool_and_speed() {
    std::printf("[TEST 8] Verifying v0.10.0 pre-faulted snapshot slab pool recycling, pre-eviction & warm hits...\n");

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1024ULL * 1024 * 1024; // 1 GiB -> 512 MiB RAM snapshot budget
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;
    cfg.spec.mode             = SpecMode::Off; // No DSpark rings (matches DFlash2 layout: ~176 MiB full ring)

    Hash256 fp = blake3_hash("test-v010-snap-pool", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, fp, &mgr).ok(), "KVCacheManager::create failed");

    // 1. Capture 5 distinct 128-token prompts followed by 5 distinct 1040-token prompts:
    //    must exercise pre-eviction & zero-page-fault slab reuse across short -> long transitions!
    double max_128_ms = 0.0, min_128_ms = 1e9;
    std::vector<int32_t> last_128(128);
    for (int rep = 0; rep < 5; ++rep) {
        SequenceKVState* slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(static_cast<uint32_t>(10 + rep), &slot).ok(), "acquire_slot(128) failed");
        TEST_ASSERT(mgr->ensure_capacity(*slot, 128).ok(), "ensure_capacity(128) failed");
        slot->seq_len = 128;
        std::vector<int32_t> toks(128);
        for (uint32_t i = 0; i < 128; ++i) toks[i] = 10000 * (rep + 1) + static_cast<int32_t>(i);
        auto t0 = std::chrono::steady_clock::now();
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot, stream, toks.data(), 128).ok(),
                    "capture_prompt_snapshot(128) failed");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        max_128_ms = std::max(max_128_ms, ms);
        min_128_ms = std::min(min_128_ms, ms);
        last_128 = std::move(toks);
        mgr->release_slot(static_cast<uint32_t>(10 + rep));
    }

    double max_1040_ms = 0.0, min_1040_ms = 1e9;
    std::vector<int32_t> last_1040(1040);
    for (int rep = 0; rep < 5; ++rep) {
        SequenceKVState* slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(static_cast<uint32_t>(20 + rep), &slot).ok(), "acquire_slot(1040) failed");
        TEST_ASSERT(mgr->ensure_capacity(*slot, 1040).ok(), "ensure_capacity(1040) failed");
        slot->seq_len = 1040;
        static_cast<uint32_t*>(slot->swa_kv_rings.host_ptr)[0] = 0x13579BDFu ^ static_cast<uint32_t>(rep);
        std::vector<int32_t> toks(1040);
        for (uint32_t i = 0; i < 1040; ++i) toks[i] = 50000 * (rep + 1) + static_cast<int32_t>(i);
        auto t0 = std::chrono::steady_clock::now();
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot, stream, toks.data(), 1040).ok(),
                    "capture_prompt_snapshot(1040) failed");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        max_1040_ms = std::max(max_1040_ms, ms);
        min_1040_ms = std::min(min_1040_ms, ms);
        last_1040 = std::move(toks);
        mgr->release_slot(static_cast<uint32_t>(20 + rep));
    }

    // 2. Verify warm prefix-cache hit on the most recent 1040-token prompt (+20 continuation tokens)!
    std::vector<int32_t> cont = last_1040;
    for (int i = 0; i < 20; ++i) cont.push_back(999000 + i);
    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(99, &slot2).ok(), "acquire_slot(99) failed");
    PrefixMatch match{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, cont.data(),
                                        static_cast<uint32_t>(cont.size()), &match).ok(),
                "lookup_and_restore(cont) failed");
    TEST_ASSERT(match.matched_tokens == 1040 && match.from_ram && match.has_leaf_snapshot,
                "Warm prefix-cache hit after slab recycling must match exact 1040 tokens");
    TEST_ASSERT(static_cast<const uint32_t*>(slot2->swa_kv_rings.host_ptr)[0] == (0x13579BDFu ^ 4u),
                "Restored SWA ring data after slab recycling mismatch");

    mgr->release_slot(99);
    std::printf("  -> PASS (5x128-tok snap: min=%.2fms max=%.2fms; 5x1040-tok snap: min=%.2fms max=%.2fms; "
                "warm 1040-tok hit exact, pool_free=%zu)\n",
                min_128_ms, max_128_ms, min_1040_ms, max_1040_ms, AlignedBuffer::pooled_entry_count());
}

} // namespace

int main() {
    std::printf("=== Dynamo Module 5 (`kv-ssd-cache`) Unit & NVMe Integration Test Suite ===\n");
    std::string ssd_dir;
    if (const char* env_dir = std::getenv("DYNAMO_TEST_SSD_DIR"); env_dir && env_dir[0] != '\0') {
        ssd_dir = env_dir;
    } else {
        ssd_dir = (std::filesystem::temp_directory_path() / "dynamo_test_ssd").string();
    }

    test_blake3_vectors();
    test_wht128_and_kv_geometry();
    test_open_verify_zero_rollback();
    test_min_pass_rows_backoff_and_ring_snapshot();
    test_ssd_store_nocache_and_throughput(ssd_dir);
    test_two_tier_radix_and_cow(ssd_dir);
    test_scheduler_16_streams();
    test_v010_snapshot_slab_pool_and_speed();

    std::printf("=== ALL 8 `test_cache` SUITES PASSED CLEANLY ===\n");
    return 0;
}

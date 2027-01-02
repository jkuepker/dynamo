// tests/test_cache.cpp — CPU + NVMe unit tests for `src/cache/` (roadmap §6, v2 family-agnostic cache):
//   1. BLAKE3 determinism & official RFC test vectors
//   2. WHT-128 / block-quantized KV codec + every row of the §6.1 `KVPoolGeometry` table
//      (Inkling2 BF16 / Q8 / WHT-Q8 / WHT-Q4, Qwen4, Qwen4 + QSA keys, Qwen4 + paged MTP) + rejection rules
//   3. Mock `RecurrentStateCodec` (opaque sectioned snapshots, codec-parameterized resume policy)
//   4. `open_verify` / `commit_open` / `truncate` zero-rollback cursor + per-layer BufferView slicers
//   5. v2 SSD headers (`.ips` / `.idt`, format_version 2, identity mismatch == cache MISS), F_NOCACHE I/O, LRU
//   6. `RadixPrefixTree` lookup with Inkling2-like and Qwen4-like resume policies + tight-budget re-insert
//   7. Two-tier manager flow (RAM share + COW, RAM->SSD restore, restart hydration) and Qwen4 grid snapshots
//   8. 16-stream continuous batching `Scheduler` lifecycle & Prometheus counters
//   9. Pre-faulted snapshot slab pool reuse

#include "../src/cache/blake3.hpp"
#include "../src/cache/cache_internal.hpp"
#include "../src/cache/kv_pool_views.hpp"
#include "../src/cache/scheduler.hpp"
#include "../src/cache/suffix_automaton.hpp"

#include "armature/kv_quant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <thread>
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

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024;
constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;

// Local anonymous-namespace MetalDevice & MetalCommandStream test shim
// (zero symbol collision when linked alongside `dynamo_metal`).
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
        std::memset(raw, 0, static_cast<size_t>(sz));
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
// §6.1 geometry specs (backend `KVGeometrySpec`s used throughout)
// ============================================================================
KVGeometrySpec inkling2_spec() {
    KVGeometrySpec s{};
    s.num_full_layers    = 8;
    s.num_kv_heads       = 8;
    s.head_dim           = 128;
    s.sink_anchor_tokens = 4;
    s.hot_tail_tokens    = 64;
    return s;
}

KVGeometrySpec qwen4_spec(bool qsa, bool mtp) {
    KVGeometrySpec s{};
    s.num_full_layers = mtp ? 11u : 10u;
    s.num_kv_heads    = 2;
    s.head_dim        = 256;
    if (qsa) {
        s.index_key_dim        = 128;
        s.index_compress_ratio = 4;
    }
    return s;
}

KVPoolGeometry make_geom(const KVGeometrySpec& spec, KVDtype dt, uint32_t page_tokens) {
    KVPoolGeometry g{};
    Status st = KVPoolGeometry::compute(spec, dt, page_tokens, &g);
    TEST_ASSERT(st.ok(), "KVPoolGeometry::compute failed");
    return g;
}

// ============================================================================
// Mock family slot state + mock RecurrentStateCodec (opaque sectioned snapshots)
// ============================================================================
constexpr uint32_t kTagRing = snapshot_tag('R', 'I', 'N', 'G');
constexpr uint32_t kTagMeta = snapshot_tag('M', 'E', 'T', 'A');
constexpr int32_t  kBoundaryTok = 77777;

struct MockSlotState final : FamilySlotState {
    explicit MockSlotState(uint64_t ring_bytes = 64 * kKiB) : ring(ring_bytes, 0) {}
    std::vector<uint8_t> ring;    // stands in for Inkling SWA rings / Qwen4 GDN state
    uint32_t             restored_resume = 0;
    uint32_t             captures        = 0;
};

class MockCodec final : public RecurrentStateCodec {
public:
    MockCodec(ModelFamily fam, uint16_t layout, uint32_t granularity, uint32_t backoff, uint32_t min_rows)
        : fam_(fam), layout_(layout), gran_(granularity), backoff_(backoff), min_rows_(min_rows) {}

    static MockCodec inkling2() { return MockCodec(ModelFamily::Inkling2, 1, 1, kRingMargin, 17); }
    static MockCodec qwen4()    { return MockCodec(ModelFamily::Qwen4, 1, 64, 0, 0); }

    ModelFamily family() const noexcept override { return fam_; }
    uint16_t layout_version() const noexcept override { return layout_; }
    uint32_t resume_granularity() const noexcept override { return gran_; }
    uint32_t max_resume_backoff() const noexcept override { return backoff_; }
    uint32_t min_pass_rows() const noexcept override { return min_rows_; }
    bool is_snapshot_boundary(int32_t tok) const noexcept override { return tok == kBoundaryTok; }

    uint64_t ring_bytes_of(const SequenceKVState& slot) const noexcept {
        auto* st = static_cast<const MockSlotState*>(slot.family);
        return st != nullptr ? st->ring.size() : 0;
    }

    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t) const noexcept override {
        return align_up(ring_bytes_of(slot), kSsdFileAlign) + kSsdFileAlign;
    }

    Status capture(const SequenceKVState& slot, MetalCommandStream&, uint32_t prompt_len,
                   RecurrentStateSnapshot* out) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mock capture");
        SnapshotSectionDesc d[2]{};
        d[0] = {kTagRing, 0, 0, st->ring.size()};
        d[1] = {kTagMeta, 0, 0, sizeof(uint32_t)};
        Status s = layout_snapshot_sections(d, 2, out);
        if (!s.ok()) return s;
        std::memcpy(out->payload.ptr + out->sections[0].offset, st->ring.data(), st->ring.size());
        std::memcpy(out->payload.ptr + out->sections[1].offset, &prompt_len, sizeof(prompt_len));
        st->captures += 1;
        return Status::Ok();
    }

    Status restore(SequenceKVState& slot, MetalCommandStream&, const RecurrentStateSnapshot& snap,
                   uint32_t resume_len) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr) return Status::Err(ErrorCode::InvalidArgument, "mock restore: no family state");
        const SnapshotSectionDesc* ring = find_snapshot_section(snap, kTagRing);
        if (ring == nullptr || ring->bytes != st->ring.size()) {
            return Status::Err(ErrorCode::FormatError, "mock restore: ring section mismatch");
        }
        std::memcpy(st->ring.data(), snap.payload.ptr + ring->offset, st->ring.size());
        st->restored_resume = resume_len;
        return Status::Ok();
    }

private:
    ModelFamily fam_;
    uint16_t    layout_;
    uint32_t    gran_, backoff_, min_rows_;
};

// Bind a fresh MockSlotState to `slot` (the family engine owns it in production).
MockSlotState* bind_state(SequenceKVState* slot, std::vector<std::unique_ptr<MockSlotState>>& owner,
                          uint64_t ring_bytes = 64 * kKiB) {
    owner.push_back(std::make_unique<MockSlotState>(ring_bytes));
    slot->family = owner.back().get();
    return owner.back().get();
}

// ============================================================================
// Test 1: Official BLAKE3 Test Vectors & Chained Key Determinism
// ============================================================================
void test_blake3_vectors() {
    std::printf("[TEST 1] Verifying BLAKE3 official RFC test vectors & determinism...\n");

    Hash256 h0 = blake3_hash("", 0);
    TEST_ASSERT(hash_to_hex(h0) == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
                "BLAKE3 empty-input vector mismatch");

    std::vector<uint8_t> pattern(2048);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i % 251);

    Hash256 oneshot = blake3_hash(pattern.data(), pattern.size());
    Blake3Hasher inc;
    inc.update(pattern.data(), 1000);
    inc.update(pattern.data() + 1000, pattern.size() - 1000);
    TEST_ASSERT(inc.finalize() == oneshot, "Incremental BLAKE3 must match one-shot");

    Hash256 decoded{};
    TEST_ASSERT(hex_to_hash(hash_to_hex(oneshot), &decoded) && decoded == oneshot,
                "hex roundtrip must be lossless");
    TEST_ASSERT(blake3_hash(pattern.data(), 1024) != blake3_hash(pattern.data(), 1025),
                "BLAKE3 must be length-sensitive");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 2: WHT-128 / quant codec + every §6.1 KVPoolGeometry row
// ============================================================================
void test_wht128_and_quant() {
    std::printf("[TEST 2a] Verifying WHT-128 orthogonality & block-quantized KV rows...\n");

    float q[128], k[128], q_rot[128], k_rot[128];
    float dot_orig = 0.0f;
    for (int i = 0; i < 128; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.5f;
        k[i] = (i == 13) ? 14.0f : (std::cos(static_cast<float>(i) * 0.53f) * 0.8f);
        q_rot[i] = q[i];
        k_rot[i] = k[i];
        dot_orig += q[i] * k[i];
    }
    quant::wht128_inplace(q_rot);
    quant::wht128_inplace(k_rot);
    float dot_rot = 0.0f;
    for (int i = 0; i < 128; ++i) dot_rot += q_rot[i] * k_rot[i];
    TEST_ASSERT(std::fabs(dot_orig - dot_rot) < 1e-4f, "WHT-128 must preserve inner products");
    quant::wht128_inplace(k_rot);
    for (int i = 0; i < 128; ++i) {
        TEST_ASSERT(std::fabs(k_rot[i] - k[i]) < 1e-5f, "WHT-128 must be self-inverse");
    }

    constexpr uint32_t kElems = 1024; // Inkling2: 8 heads x 128
    std::vector<float> k_row(kElems), v_row(kElems), k_rec(kElems), v_rec(kElems);
    for (uint32_t i = 0; i < kElems; ++i) {
        k_row[i] = ((i % 128) == 7) ? 9.5f : std::sin(static_cast<float>(i) * 0.11f);
        v_row[i] = std::cos(static_cast<float>(i) * 0.19f);
    }
    std::vector<uint8_t> packed_k(4096), packed_v(4096);
    for (KVDtype dt : {KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
        quant::quantize_kv_row(k_row.data(), kElems, dt, true, packed_k.data());
        quant::dequantize_kv_row(packed_k.data(), kElems, dt, true, k_rec.data());
        quant::quantize_kv_row(v_row.data(), kElems, dt, false, packed_v.data());
        quant::dequantize_kv_row(packed_v.data(), kElems, dt, false, v_rec.data());

        double err_k = 0, norm_k = 0, err_v = 0, norm_v = 0;
        for (uint32_t i = 0; i < kElems; ++i) {
            const double dk = static_cast<double>(k_rec[i]) - k_row[i];
            const double dv = static_cast<double>(v_rec[i]) - v_row[i];
            err_k += dk * dk; norm_k += static_cast<double>(k_row[i]) * k_row[i];
            err_v += dv * dv; norm_v += static_cast<double>(v_row[i]) * v_row[i];
        }
        TEST_ASSERT(std::sqrt(err_k / norm_k) < 0.015, "Key relative L2 quant error exceeded threshold");
        const double v_tol = (dt == KVDtype::WHT_KQ8B16_VQ4B32) ? 0.12 : 0.015;
        TEST_ASSERT(std::sqrt(err_v / norm_v) < v_tol, "Value relative L2 quant error exceeded threshold");

        // Packed row bytes agree with the §6.1 per-row formulas.
        KVRowBytes rb{};
        TEST_ASSERT(kv_row_bytes(dt, kElems, &rb), "kv_row_bytes");
        TEST_ASSERT(quant::kv_row_packed_bytes(kElems, dt, true) == rb.k_data + rb.k_scale, "K packed bytes");
        TEST_ASSERT(quant::kv_row_packed_bytes(kElems, dt, false) == rb.v_data + rb.v_scale, "V packed bytes");
    }
    std::printf("  -> PASS\n");
}

void test_kv_quant_extreme_scale_property() {
    std::printf("[TEST 2c] Property test: Q4/Q8/WHT scale saturation (0 NaN/Inf up to 1e30) + WhtKvCodec parity...\n");
    std::mt19937_64 rng(0x5CA1E700ULL);
    const armature::cache::WhtKvCodec wht_k8v8(armature::cache::WhtKvFormat::K8V8);
    const armature::cache::WhtKvCodec wht_k8v4(armature::cache::WhtKvFormat::K8V4);

    // Targeted boundary cases: exact FP16 overflow edges for Q4 (7 * 65504) and Q8 (127 * 65504), zeros, subnormals.
    const std::vector<float> magnitudes = {
        0.0f, 1e-40f, 1e-38f, 1e-7f, 1.0f, 7.0f * 65504.0f, 7.0f * 65536.0f,
        127.0f * 65504.0f, 127.0f * 65536.0f, 1e8f, 1e15f, 1e22f, 1e30f
    };

    for (uint32_t trial = 0; trial < 120; ++trial) {
        const uint32_t elems = (trial % 3 == 0) ? 128u : ((trial % 3 == 1) ? 256u : 512u);
        std::vector<float> k_in(elems), v_in(elems);
        const float mag = (trial < magnitudes.size())
                              ? magnitudes[trial]
                              : std::pow(10.0f, std::uniform_real_distribution<float>(-38.0f, 30.0f)(rng));
        std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
        for (uint32_t i = 0; i < elems; ++i) {
            // Mix exact zeros with huge elements in the same 32-element block (the exact 0 * +Inf = NaN trigger!).
            k_in[i] = (rng() % 5 == 0) ? 0.0f : (unit(rng) * mag);
            v_in[i] = (rng() % 5 == 0) ? 0.0f : (unit(rng) * mag);
        }
        // Guarantee at least one peak element per block on boundary trials.
        if (trial < magnitudes.size() && mag > 0.0f) {
            k_in[0] = mag;
            k_in[1] = 0.0f;
            v_in[0] = mag;
            v_in[1] = 0.0f;
        }

        for (KVDtype dt : {KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
            const size_t kb = static_cast<size_t>(quant::kv_row_packed_bytes(elems, dt, true));
            const size_t vb = static_cast<size_t>(quant::kv_row_packed_bytes(elems, dt, false));
            std::vector<uint8_t> pk(kb, 0xA5), pv(vb, 0xA5);
            std::vector<float> dk(elems, 0.0f), dv(elems, 0.0f);
            quant::quantize_kv_row(k_in.data(), elems, dt, true, pk.data());
            quant::dequantize_kv_row(pk.data(), elems, dt, true, dk.data());
            quant::quantize_kv_row(v_in.data(), elems, dt, false, pv.data());
            quant::dequantize_kv_row(pv.data(), elems, dt, false, dv.data());

            for (uint32_t i = 0; i < elems; ++i) {
                TEST_ASSERT(std::isfinite(dk[i]), "dequantized key must never be NaN or Inf");
                TEST_ASSERT(std::isfinite(dv[i]), "dequantized value must never be NaN or Inf");
            }

            // Byte-exact parity with armature::cache::WhtKvCodec for both WHT formats.
            if (dt == KVDtype::WHT_KQ8B16_VQ8B32 || dt == KVDtype::WHT_KQ8B16_VQ4B32) {
                const auto& codec = (dt == KVDtype::WHT_KQ8B16_VQ8B32) ? wht_k8v8 : wht_k8v4;
                TEST_ASSERT(codec.key_row_bytes(elems) == kb, "WhtKvCodec key_row_bytes parity");
                TEST_ASSERT(codec.value_row_bytes(elems) == vb, "WhtKvCodec value_row_bytes parity");
                std::vector<uint8_t> arm_k(kb, 0), arm_v(vb, 0);
                std::vector<float> arm_dk(elems, 0.0f), arm_dv(elems, 0.0f);
                TEST_ASSERT(codec.encode_key(k_in, arm_k).ok(), "WhtKvCodec::encode_key");
                TEST_ASSERT(codec.encode_value(v_in, arm_v).ok(), "WhtKvCodec::encode_value");
                TEST_ASSERT(arm_k == pk, "WhtKvCodec key bytes must be byte-identical to kv_pool.cpp");
                TEST_ASSERT(arm_v == pv, "WhtKvCodec value bytes must be byte-identical to kv_pool.cpp");
                TEST_ASSERT(codec.decode_key(arm_k, arm_dk).ok(), "WhtKvCodec::decode_key");
                TEST_ASSERT(codec.decode_value(arm_v, arm_dv).ok(), "WhtKvCodec::decode_value");
                TEST_ASSERT(arm_dk == dk, "WhtKvCodec decoded key must match kv_pool.cpp");
                TEST_ASSERT(arm_dv == dv, "WhtKvCodec decoded value must match kv_pool.cpp");
            }
        }
    }
    std::printf("  -> PASS (120 randomized + boundary trials, 0 NaN/Inf, byte-exact WhtKvCodec parity)\n");
}

struct GeomRow {
    const char* name;
    KVGeometrySpec spec;
    KVDtype  dtype;
    uint64_t layer_token_bytes;  // B / layer·tok
    uint64_t token_bytes;        // B / tok
    uint64_t page_bytes_256;     // 256-token page
    uint64_t pool_1m_bytes;      // 1,048,576 tokens
};

void test_geometry_table() {
    std::printf("[TEST 2b] Asserting every row of the §6.1 KVPoolGeometry table...\n");

    const uint64_t kTokens1M = 1048576ULL;
    const GeomRow rows[] = {
        {"Inkling2 BF16",   inkling2_spec(),            KVDtype::BF16,              4096, 32768, 8 * kMiB,            32 * kGiB},
        {"Inkling2 Q8_B32", inkling2_spec(),            KVDtype::Q8_B32,            2176, 17408, 17408ULL * 256,      17 * kGiB},
        {"Inkling2 WHT-Q8", inkling2_spec(),            KVDtype::WHT_KQ8B16_VQ8B32, 2240, 17920, 17920ULL * 256,      17 * kGiB + 512 * kMiB},
        {"Inkling2 WHT-Q4", inkling2_spec(),            KVDtype::WHT_KQ8B16_VQ4B32, 1728, 13824, 3538944ULL,          13 * kGiB + 512 * kMiB},
        {"Qwen4 BF16",      qwen4_spec(false, false),   KVDtype::BF16,              2048, 20480, 5 * kMiB,            20 * kGiB},
        {"Qwen4 + QSA",     qwen4_spec(true, false),    KVDtype::BF16,              2112, 21120, 5406720ULL,          20 * kGiB + 640 * kMiB},
        {"Qwen4 + MTP",     qwen4_spec(true, true),     KVDtype::BF16,              2112, 23232, 5947392ULL,          22 * kGiB + 704 * kMiB},
    };

    for (const GeomRow& r : rows) {
        KVPoolGeometry g{};
        Status st = KVPoolGeometry::compute(r.spec, r.dtype, 256, &g);
        if (!st.ok()) std::fprintf(stderr, "row '%s' failed: %s\n", r.name, st.message.c_str());
        TEST_ASSERT(st.ok(), "KVPoolGeometry::compute must accept the §6.1 row");
        TEST_ASSERT(g.page_tokens == 256, r.name);
        TEST_ASSERT(g.kv_dtype == r.dtype, r.name);
        TEST_ASSERT(g.layer_token_bytes == r.layer_token_bytes, r.name);
        TEST_ASSERT(g.token_bytes == r.token_bytes, r.name);
        TEST_ASSERT(g.token_bytes == g.layer_token_bytes * r.spec.num_full_layers, r.name);
        TEST_ASSERT(g.page_bytes == r.page_bytes_256, r.name);
        TEST_ASSERT(g.page_bytes == g.token_bytes * 256, r.name);
        TEST_ASSERT(g.page_disk_bytes == align_up(r.page_bytes_256, kSsdFileAlign), r.name);
        TEST_ASSERT(g.page_disk_bytes % kSsdFileAlign == 0, r.name);
        TEST_ASSERT(g.ram_bytes_for(static_cast<uint32_t>(kTokens1M)) == r.pool_1m_bytes, r.name);
        TEST_ASSERT(g.ram_bytes_for(1) == g.page_bytes, "ram_bytes_for rounds up to whole pages");
        TEST_ASSERT(g.ram_bytes_for(257) == 2 * g.page_bytes, "ram_bytes_for rounds up to whole pages");
        std::printf("  %-16s %5llu B/layer·tok %6llu B/tok  page %8llu B  1M %.4f GiB\n", r.name,
                    static_cast<unsigned long long>(g.layer_token_bytes),
                    static_cast<unsigned long long>(g.token_bytes),
                    static_cast<unsigned long long>(g.page_bytes),
                    static_cast<double>(g.ram_bytes_for(static_cast<uint32_t>(kTokens1M))) / static_cast<double>(kGiB));
    }

    // Spot-check exact table figures quoted in the roadmap.
    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::BF16, 256).ram_bytes_for(1048576) == 32 * kGiB, "32.00 GiB BF16");
    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::WHT_KQ8B16_VQ4B32, 256).ram_bytes_for(1048576) ==
                    13 * kGiB + 512 * kMiB, "13.50 GiB WHT-Q4");
    TEST_ASSERT(make_geom(qwen4_spec(true, false), KVDtype::BF16, 256).page_bytes == 330 * kSsdFileAlign,
                "Qwen4 QSA page = 330 x 16 KiB (SSD aligned)");
    TEST_ASSERT(make_geom(qwen4_spec(true, true), KVDtype::BF16, 256).token_bytes -
                    make_geom(qwen4_spec(true, false), KVDtype::BF16, 256).token_bytes == 2112,
                "MTP adds 2,048 B KV + 64 B QSA = 2,112 B/tok");
    // QSA keys per layer-page: 64 groups x 128 x 2 B = 16 KiB.
    TEST_ASSERT(KVPlaneLayout::from(make_geom(qwen4_spec(true, false), KVDtype::BF16, 256))
                    .plane_page_bytes[kPlaneIndex] == 16 * kKiB, "QSA index plane = 16 KiB per layer-page");
    // 64-token pages (used by the small tests below).
    TEST_ASSERT(make_geom(inkling2_spec(), KVDtype::BF16, 64).page_bytes == 2 * kMiB, "BF16 64-tok page = 2 MiB");

    // Rejection rules.
    KVPoolGeometry bad{};
    TEST_ASSERT(KVPoolGeometry::compute(qwen4_spec(false, false), KVDtype::WHT_KQ8B16_VQ4B32, 256, &bad).code ==
                    ErrorCode::Unsupported, "Qwen4 (head_dim 256) must reject WHT dtypes");
    TEST_ASSERT(KVPoolGeometry::compute(qwen4_spec(false, false), KVDtype::WHT_KQ8B16_VQ8B32, 256, &bad).code ==
                    ErrorCode::Unsupported, "Qwen4 (head_dim 256) must reject WHT-Q8");
    TEST_ASSERT(!KVPoolGeometry::compute(qwen4_spec(true, false), KVDtype::BF16, 250, &bad).ok(),
                "page_tokens % index_compress_ratio != 0 must be rejected");
    TEST_ASSERT(!KVPoolGeometry::compute(inkling2_spec(), KVDtype::BF16, 0, &bad).ok(), "page_tokens == 0");
    TEST_ASSERT(!KVPoolGeometry::compute(inkling2_spec(), KVDtype::BF16, 256, nullptr).ok(), "out == nullptr");
    KVGeometrySpec empty{};
    TEST_ASSERT(!KVPoolGeometry::compute(empty, KVDtype::BF16, 256, &bad).ok(), "empty spec");
    KVGeometrySpec ratio_only = qwen4_spec(false, false);
    ratio_only.index_compress_ratio = 4;
    TEST_ASSERT(!KVPoolGeometry::compute(ratio_only, KVDtype::BF16, 256, &bad).ok(),
                "index_compress_ratio without index_key_dim");

    std::printf("  -> PASS (7 table rows byte-exact + rejection rules)\n");
}

// ============================================================================
// Test 3: Mock RecurrentStateCodec + sectioned snapshot helpers + resume policy
// ============================================================================
void test_codec_and_snapshot_helpers() {
    std::printf("[TEST 3] Verifying RecurrentStateCodec contract, sectioned snapshots & resume math...\n");

    MockCodec ink = MockCodec::inkling2();
    MockCodec qw  = MockCodec::qwen4();
    ResumePolicy pi = ResumePolicy::from(&ink);
    ResumePolicy pq = ResumePolicy::from(&qw);
    TEST_ASSERT(pi.granularity == 1 && pi.max_backoff == 16 && pi.min_pass_rows == 17, "Inkling2 policy");
    TEST_ASSERT(pq.granularity == 64 && pq.max_backoff == 0 && pq.min_pass_rows == 0, "Qwen4 policy");
    TEST_ASSERT(pq.floor_to_grid(200) == 192 && pq.floor_to_grid(63) == 0 && pi.floor_to_grid(200) == 200, "grid");
    TEST_ASSERT(pi.is_boundary(kBoundaryTok) && !pi.is_boundary(1), "boundary oracle");

    // Boundary scan: snapshot candidates sit just past boundary tokens (grid-floored).
    std::vector<int32_t> toks(300, 5);
    toks[99]  = kBoundaryTok;   // -> 100 (Inkling2) / 64 (Qwen4)
    toks[199] = kBoundaryTok;   // -> 200 / 192
    auto bi = find_snapshot_boundaries(toks.data(), 300, pi);
    auto bq = find_snapshot_boundaries(toks.data(), 300, pq);
    TEST_ASSERT(std::find(bi.begin(), bi.end(), 100u) != bi.end() && std::find(bi.begin(), bi.end(), 200u) != bi.end(),
                "Inkling2 boundaries at 100 and 200");
    TEST_ASSERT(std::find(bq.begin(), bq.end(), 64u) != bq.end() && std::find(bq.begin(), bq.end(), 192u) != bq.end(),
                "Qwen4 boundaries floored to 64 / 192");

    // min_pass_rows >= 17 backoff math for rem = 0..20 (Inkling2, v0.18.0-identical).
    const uint32_t snap_len = 1024;
    for (uint32_t rem = 0; rem <= 20; ++rem) {
        const uint32_t prompt_len = snap_len + rem;
        const uint32_t resume = align_resume_len_bitwise(prompt_len, snap_len, snap_len, kRingMargin, 17);
        if (rem == 0) {
            TEST_ASSERT(resume == 0, "rem=0 needs a 17-row backoff > kRingMargin -> cold");
            continue;
        }
        TEST_ASSERT(prompt_len - resume >= 17, "uncached suffix must be >= 17 rows");
        if (rem < 17) {
            TEST_ASSERT(resume == snap_len - (17 - rem) && prompt_len - resume == 17, "backoff 17 - rem");
        } else {
            TEST_ASSERT(resume == snap_len, "no backoff for rem >= 17");
        }
    }
    TEST_ASSERT(align_resume_len_bitwise(1030, 1007, 1024, kRingMargin, 17) == 0, "outside ring margin -> cold");
    TEST_ASSERT(align_resume_len_bitwise(17, 10, 10, kRingMargin, 17) == 0, "prompt <= 17 -> cold");
    // Qwen4 (0, 0): resume exactly at the snapshot, never backs off.
    TEST_ASSERT(align_resume_len_bitwise(1030, 1024, 1024, 0, 0) == 1024, "Qwen4 resumes exactly at snapshot");
    TEST_ASSERT(align_resume_len_bitwise(1024, 1024, 1024, 0, 0) == 0,
                "Qwen4 prompt ending exactly at the snapshot cannot back off -> cold");

    // Sectioned snapshot layout: 16 KiB-aligned offsets, bounds validated, find by tag.
    RecurrentStateSnapshot snap{};
    SnapshotSectionDesc d[3] = {{kTagRing, 7, 0, 100}, {kTagMeta, 0, 0, 20000}, {snapshot_tag('P', 'K', 'V', '0'), 0, 0, 1}};
    TEST_ASSERT(layout_snapshot_sections(d, 3, &snap).ok(), "layout_snapshot_sections");
    TEST_ASSERT(snap.num_sections == 3 && snapshot_sections_valid(snap), "sections valid");
    for (uint32_t i = 0; i < 3; ++i) {
        TEST_ASSERT(snap.sections[i].offset % kSsdFileAlign == 0, "section offset 16 KiB aligned");
    }
    TEST_ASSERT(snap.sections[1].offset >= snap.sections[0].offset + 100, "sections do not overlap");
    TEST_ASSERT(snap.payload_bytes() >= snap.sections[2].offset + 1, "payload covers last section");
    const SnapshotSectionDesc* f = find_snapshot_section(snap, kTagRing);
    TEST_ASSERT(f != nullptr && f->flags == 7 && f->bytes == 100, "find_snapshot_section");
    TEST_ASSERT(find_snapshot_section(snap, snapshot_tag('N', 'O', 'P', 'E')) == nullptr, "absent tag");
    TEST_ASSERT(!layout_snapshot_sections(d, kMaxSnapshotSections + 1, &snap).ok(), "too many sections rejected");
    snap.sections[1].bytes = snap.payload_bytes() + 1;
    TEST_ASSERT(!snapshot_sections_valid(snap), "out-of-bounds section detected");

    // Codec capture -> restore roundtrip through the opaque snapshot.
    TestMetalCommandStream stream;
    SequenceKVState a{}, b{};
    MockSlotState sa(32 * kKiB), sb(32 * kKiB);
    a.family = &sa; b.family = &sb;
    for (size_t i = 0; i < sa.ring.size(); ++i) sa.ring[i] = static_cast<uint8_t>(i * 31 + 7);
    RecurrentStateSnapshot cap{};
    TEST_ASSERT(ink.capture(a, stream, 1234, &cap).ok(), "mock capture");
    TEST_ASSERT(cap.payload_bytes() <= ink.snapshot_bytes(a, 1234), "snapshot_bytes upper-bounds payload");
    TEST_ASSERT(ink.restore(b, stream, cap, 1230).ok() && sb.ring == sa.ring && sb.restored_resume == 1230,
                "mock restore must reproduce captured state bit-exactly");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 4: open_verify / commit_open / truncate + per-layer views
// ============================================================================
void test_open_verify_and_views() {
    std::printf("[TEST 4] Verifying open_verify / commit_open O(1) zero-rollback & per-layer views...\n");

    TestMetalDevice dev;
    EngineConfig cfg{};
    cfg.max_num_seqs        = 4;
    cfg.kv_page_tokens      = 64;
    cfg.ram_cache_max_bytes = 64 * kMiB;
    cfg.kv_dtype            = KVDtype::WHT_KQ8B16_VQ8B32;

    KVPoolGeometry geom = make_geom(inkling2_spec(), cfg.kv_dtype, cfg.kv_page_tokens);
    MockCodec codec = MockCodec::inkling2();
    Hash256 fp = blake3_hash("test-fp-open-verify", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "KVCacheManager::create failed");
    TEST_ASSERT(kv_pool_geometry(*mgr).page_bytes == geom.page_bytes, "kv_pool_geometry round-trips");

    // armature-only KV dtypes pass `KVPoolGeometry::compute` but must be rejected by the manager (Unsupported).
    for (KVDtype unsupported : {KVDtype::FP8_E4M3, KVDtype::FP4_E2M1_G16}) {
        KVPoolGeometry ug{};
        ug.spec      = inkling2_spec();
        ug.kv_dtype  = unsupported;
        ug.page_tokens = cfg.kv_page_tokens;
        ug.page_bytes  = 1ULL << 20;
        std::unique_ptr<KVCacheManager> umgr;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, ug, &codec, fp, &umgr).code == ErrorCode::Unsupported,
                    "KVCacheManager::create must reject armature-only KVDtypes with Unsupported");
        TEST_ASSERT(!umgr, "no manager on rejected dtype");
    }

    SequenceKVState* slot = nullptr;
    TEST_ASSERT(mgr->acquire_slot(101, &slot).ok() && slot != nullptr, "acquire_slot failed");
    TEST_ASSERT(slot->kv_dtype == cfg.kv_dtype, "slot kv_dtype");

    // Inkling2 quantized KV: sink (4) + hot tail (64) BF16 rows over 8 layers x (K+V) x 1024 elems x 2 B.
    TEST_ASSERT(slot->full_hot_bf16.valid() && slot->full_hot_bf16.size == 8ULL * 68 * (2 * 1024 * 2),
                "full_hot_bf16 = 8 layers x 68 rows x 4 KiB (2.125 MiB)");
    TEST_ASSERT(slot->full_page_table_gpu.valid(), "page table valid");

    const KVPlaneLayout L = KVPlaneLayout::from(geom);
    const uint64_t npages = mgr->pages_total();
    for (uint32_t l = 0; l < geom.spec.num_full_layers; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(*mgr, *slot, l);
        TEST_ASSERT(v.kv_cache_k.valid() && v.kv_cache_v.valid(), "kv_cache_k/v valid");
        TEST_ASSERT(v.kv_scales_k.valid() && v.kv_scales_v.valid(), "scales valid for WHT-Q8");
        TEST_ASSERT(!v.index_keys.valid(), "Inkling2 has no QSA index keys");
        TEST_ASSERT(v.kv_hot_bf16.valid() && v.page_table.valid(), "hot_bf16 / page_table valid");
        TEST_ASSERT(v.kv_cache_k.size == npages * L.plane_page_bytes[kPlaneK], "K plane covers whole pool");
        TEST_ASSERT(v.kv_scales_k.size == npages * L.plane_page_bytes[kPlaneKScale], "K scale plane size");
        TEST_ASSERT(v.kv_hot_bf16.size == slot->full_hot_bf16.size / 8, "per-layer hot slice");
    }
    TEST_ASSERT(!get_full_layer_kv_views(*mgr, *slot, 8).kv_cache_k.valid(), "out-of-range layer -> empty views");

    TEST_ASSERT(mgr->ensure_capacity(*slot, 60).ok(), "ensure_capacity(60) failed");
    slot->seq_len = 60;
    TEST_ASSERT(slot->full_page_ids.size() == 1, "60 tokens should use 1 64-tok page");

    TEST_ASSERT(!mgr->open_verify(*slot, 0).ok(), "open_verify(0) must fail");
    TEST_ASSERT(!mgr->open_verify(*slot, kRingMargin + 1).ok(), "open_verify(17) must fail");

    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) failed");
    TEST_ASSERT(slot->seq_len == 60, "open_verify MUST NOT advance committed seq_len");
    TEST_ASSERT(slot->full_page_ids.size() == 2, "open_verify crossing page boundary must pre-allocate page 2");

    mgr->commit_open(*slot, 0);
    TEST_ASSERT(slot->seq_len == 60, "commit_open(0) leaves seq_len at 60");

    TEST_ASSERT(mgr->open_verify(*slot, 8).ok(), "open_verify(8) #2 failed");
    mgr->commit_open(*slot, 1);
    TEST_ASSERT(slot->seq_len == 61, "commit_open(1) advances seq_len to 61");

    TEST_ASSERT(mgr->open_verify(*slot, 7).ok(), "open_verify(7) failed");
    mgr->commit_open(*slot, 6);
    TEST_ASSERT(slot->seq_len == 67, "commit_open(6) advances seq_len to 67");

    mgr->truncate(*slot, 50);
    TEST_ASSERT(slot->seq_len == 50, "truncate(50) rewinds seq_len");
    TEST_ASSERT(slot->full_page_ids.size() == 1, "truncate(50) releases trailing page");

    mgr->release_slot(101);

    // BF16 KV: no scales and no hot tail even with sink/hot spec set.
    EngineConfig cfg_bf = cfg;
    cfg_bf.kv_dtype = KVDtype::BF16;
    KVPoolGeometry g_bf = make_geom(inkling2_spec(), KVDtype::BF16, 64);
    std::unique_ptr<KVCacheManager> mgr_bf;
    TEST_ASSERT(KVCacheManager::create(dev, cfg_bf, g_bf, &codec, fp, &mgr_bf).ok(), "create BF16");
    SequenceKVState* sbf = nullptr;
    TEST_ASSERT(mgr_bf->acquire_slot(1, &sbf).ok(), "acquire BF16 slot");
    FullLayerKVViews vbf = get_full_layer_kv_views(*mgr_bf, *sbf, 0);
    TEST_ASSERT(vbf.kv_cache_k.valid() && !vbf.kv_scales_k.valid() && !sbf->full_hot_bf16.valid(),
                "BF16: no scales, no hot tail");

    // Qwen4 + QSA + paged MTP: 11 layers, index key plane present, 16 KiB per layer-page at 256 tok.
    EngineConfig cfg_q = cfg;
    cfg_q.kv_dtype = KVDtype::BF16;
    cfg_q.kv_page_tokens = 256;
    cfg_q.ram_cache_max_bytes = 64 * kMiB;
    KVPoolGeometry g_q = make_geom(qwen4_spec(true, true), KVDtype::BF16, 256);
    MockCodec codec_q = MockCodec::qwen4();
    std::unique_ptr<KVCacheManager> mgr_q;
    TEST_ASSERT(KVCacheManager::create(dev, cfg_q, g_q, &codec_q, fp, &mgr_q).ok(), "create Qwen4");
    SequenceKVState* sq = nullptr;
    TEST_ASSERT(mgr_q->acquire_slot(1, &sq).ok(), "acquire Qwen4 slot");
    TEST_ASSERT(!sq->full_hot_bf16.valid(), "Qwen4 has no sink/hot tail");
    for (uint32_t l = 0; l < 11; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(*mgr_q, *sq, l);
        TEST_ASSERT(v.kv_cache_k.valid() && v.kv_cache_v.valid() && v.index_keys.valid() && !v.kv_scales_k.valid(),
                    "Qwen4 layer views");
        TEST_ASSERT(v.index_keys.size == mgr_q->pages_total() * 16 * kKiB, "index plane = 16 KiB per page");
    }
    TEST_ASSERT(mgr_q->pages_total() == (64 * kMiB) / g_q.page_bytes, "pool pages = budget / page_bytes");
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 5: SSD store v2 headers, identity mismatch == MISS, F_NOCACHE I/O, LRU, async writer
// ============================================================================
RecurrentStateSnapshot make_snapshot(MockCodec& codec, const Hash256& entry, const Hash256& fp, uint32_t prompt_len,
                                     uint8_t seed) {
    TestMetalCommandStream stream;
    SequenceKVState slot{};
    MockSlotState st(48 * kKiB);
    slot.family = &st;
    for (size_t i = 0; i < st.ring.size(); ++i) st.ring[i] = static_cast<uint8_t>(i + seed);
    RecurrentStateSnapshot s{};
    TEST_ASSERT(codec.capture(slot, stream, prompt_len, &s).ok(), "capture");
    s.entry_hash     = entry;
    s.build_fp       = fp;
    s.prompt_len     = prompt_len;
    s.family         = codec.family();
    s.layout_version = codec.layout_version();
    return s;
}

void test_ssd_store_v2(const std::string& ssd_test_dir) {
    std::printf("[TEST 5] Verifying SsdStore v2 headers, identity-mismatch MISS, F_NOCACHE I/O, LRU...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    Hash256 build_fp = blake3_hash("dynamo-m1-ssd-test", 18);
    const KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    const uint64_t page_bytes = geom.page_bytes;                // 8 MiB
    const uint64_t disk_page_bytes = kSsdFileAlign + geom.page_disk_bytes;
    const uint64_t quota_bytes = 4ULL * disk_page_bytes + (2 * kMiB);

    MockCodec codec = MockCodec::inkling2();
    SsdStoreIdentity ident{};
    ident.family         = codec.family();
    ident.layout_version = codec.layout_version();
    ident.spec           = geom.spec;

    SsdStore ssd;
    TEST_ASSERT(ssd.init(ssd_test_dir, build_fp, quota_bytes, 4, ident).ok(), "SsdStore::init failed");
    TEST_ASSERT(ssd.is_enabled() && ssd.identity().family == ModelFamily::Inkling2, "identity stored");

    std::vector<Hash256> page_hashes(4);
    std::vector<AlignedBuffer> write_bufs(4), read_bufs(4);
    std::vector<void*> read_ptrs(4);
    for (int i = 0; i < 4; ++i) {
        page_hashes[i] = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &write_bufs[i]).ok(), "alloc write_buf");
        TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &read_bufs[i]).ok(), "alloc read_buf");
        read_ptrs[i] = read_bufs[i].ptr;
        auto* u64_ptr = reinterpret_cast<uint64_t*>(write_bufs[i].ptr);
        for (size_t k = 0; k < page_bytes / sizeof(uint64_t); ++k) {
            u64_ptr[k] = (static_cast<uint64_t>(i) << 48) ^ (k * 0x9E3779B97F4A7C15ULL);
        }
        TEST_ASSERT(ssd.write_global_page(page_hashes[i], 256, KVDtype::BF16, write_bufs[i].ptr, page_bytes).ok(),
                    "write_global_page failed");
        TEST_ASSERT(ssd.has_global_page(page_hashes[i]), "has_global_page");
    }

    // .ips header v2: magic, version, family in the old reserved slot, geometry fields.
    {
        int fd = ::open(ssd.page_path(page_hashes[0]).c_str(), O_RDONLY);
        TEST_ASSERT(fd >= 0, "open .ips");
        AlignedBuffer hb;
        TEST_ASSERT(AlignedBuffer::allocate(kSsdFileAlign, &hb).ok(), "alloc hdr buf");
        TEST_ASSERT(::pread(fd, hb.ptr, kSsdFileAlign, 0) == static_cast<ssize_t>(kSsdFileAlign), "read .ips hdr");
        ::close(fd);
        SsdGlobalPageHeader h{};
        std::memcpy(&h, hb.ptr, sizeof(h));
        TEST_ASSERT(std::memcmp(h.magic, kSsdGlobalPageMagic, 4) == 0, ".ips magic IDKP");
        TEST_ASSERT(h.format_version == kSsdFormatVersionV2, ".ips format_version 2");
        TEST_ASSERT(h.page_tokens == 256 && h.kv_dtype == static_cast<uint8_t>(KVDtype::BF16), ".ips page/dtype");
        TEST_ASSERT(h.num_full_layers == 8 && h.kv_heads == 8 && h.head_dim == 128, ".ips geometry fields");
        TEST_ASSERT(h.model_family == static_cast<uint16_t>(ModelFamily::Inkling2), ".ips model_family");
        TEST_ASSERT(h.payload_bytes % kSsdFileAlign == 0 && h.payload_bytes >= page_bytes, ".ips payload_bytes");
    }

    uint64_t total_read_bytes = 0;
    double   batch_read_ms    = 0.0;
    TEST_ASSERT(ssd.read_global_pages_batch(page_hashes, 256, KVDtype::BF16, read_ptrs, page_bytes,
                                            &total_read_bytes, &batch_read_ms).ok(), "batch read");
    TEST_ASSERT(total_read_bytes == 4ULL * disk_page_bytes, "total_read_bytes");
    for (int i = 0; i < 4; ++i) {
        TEST_ASSERT(std::memcmp(write_bufs[i].ptr, read_bufs[i].ptr, static_cast<size_t>(page_bytes)) == 0,
                    "F_NOCACHE pread payload mismatch");
    }

    // .idt v2 leaf tail via opaque sectioned snapshot.
    Hash256 entry = blake3_hash("leaf-tail-v2", 12);
    RecurrentStateSnapshot tail_out = make_snapshot(codec, entry, build_fp, 4096, 3);
    TEST_ASSERT(ssd.write_leaf_tail(tail_out).ok(), "write_leaf_tail");
    TEST_ASSERT(ssd.has_leaf_tail(entry), "has_leaf_tail");
    {
        int fd = ::open(ssd.tail_path(entry).c_str(), O_RDONLY);
        TEST_ASSERT(fd >= 0, "open .idt");
        AlignedBuffer hb;
        TEST_ASSERT(AlignedBuffer::allocate(kSsdFileAlign, &hb).ok(), "alloc hdr buf");
        TEST_ASSERT(::pread(fd, hb.ptr, kSsdFileAlign, 0) == static_cast<ssize_t>(kSsdFileAlign), "read .idt hdr");
        ::close(fd);
        SsdLeafTailHeaderV2 h{};
        std::memcpy(&h, hb.ptr, sizeof(h));
        TEST_ASSERT(std::memcmp(h.magic, kSsdLeafTailMagic, 4) == 0, ".idt magic IDKT");
        TEST_ASSERT(h.format_version == 2 && h.prompt_len == 4096, ".idt version / prompt_len");
        TEST_ASSERT(h.model_family == static_cast<uint16_t>(ModelFamily::Inkling2) && h.layout_version == 1,
                    ".idt family / layout_version");
        TEST_ASSERT(h.num_sections == 2 && h.sections[0].tag == kTagRing && h.sections[1].tag == kTagMeta,
                    ".idt section table");
        TEST_ASSERT(h.payload_bytes == align_up(tail_out.payload_bytes(), kSsdFileAlign), ".idt payload_bytes");
    }
    RecurrentStateSnapshot tail_in{};
    uint64_t tail_bytes = 0;
    double tail_ms = 0.0;
    TEST_ASSERT(ssd.read_leaf_tail(entry, &tail_in, &tail_bytes, &tail_ms).ok(), "read_leaf_tail");
    TEST_ASSERT(tail_in.prompt_len == 4096 && tail_in.num_sections == 2 && tail_in.family == ModelFamily::Inkling2 &&
                tail_in.layout_version == 1, "tail metadata roundtrip");
    TEST_ASSERT(std::memcmp(tail_out.payload.ptr, tail_in.payload.ptr, static_cast<size_t>(tail_out.payload_bytes())) == 0,
                "leaf tail payload roundtrip");
    TEST_ASSERT(snapshot_sections_valid(tail_in), "read-back sections valid");
    TEST_ASSERT(ssd.tail_prompt_lengths().size() == 1 && ssd.tail_prompt_lengths()[0] == 4096, "tail_prompt_lengths");

    // Identity mismatch == cache MISS (format error), never wrong-family data.
    {
        SsdStore other;
        SsdStoreIdentity bad = ident;
        bad.layout_version = 2;
        // Same dir + build_fp but a different codec layout: init must succeed, the old tail must MISS.
        if (other.init(ssd_test_dir, build_fp, quota_bytes, 1, bad).ok()) {
            RecurrentStateSnapshot miss{};
            Status st = other.read_leaf_tail(entry, &miss);
            TEST_ASSERT(!st.ok(), "layout_version mismatch must be a cache miss");
            other.shutdown();
        }
        SsdStore other_family;
        SsdStoreIdentity bad2 = ident;
        bad2.family = ModelFamily::Qwen4;
        if (other_family.init(ssd_test_dir, build_fp, quota_bytes, 1, bad2).ok()) {
            RecurrentStateSnapshot miss{};
            TEST_ASSERT(!other_family.read_leaf_tail(entry, &miss).ok(), "model_family mismatch must be a cache miss");
            AlignedBuffer tmp;
            TEST_ASSERT(AlignedBuffer::allocate(page_bytes, &tmp).ok(), "alloc");
            TEST_ASSERT(!other_family.read_global_page(page_hashes[0], 256, KVDtype::BF16, tmp.ptr, page_bytes).ok(),
                        "model_family mismatch on .ips must be a cache miss");
            other_family.shutdown();
        }
    }
    // Wrong dtype / page_tokens expectation also misses.
    TEST_ASSERT(!ssd.read_global_page(page_hashes[1], 256, KVDtype::Q8_B32, read_bufs[1].ptr, page_bytes).ok(),
                "dtype mismatch is a miss");
    TEST_ASSERT(!ssd.read_global_page(page_hashes[1], 64, KVDtype::BF16, read_bufs[1].ptr, page_bytes).ok(),
                "page_tokens mismatch is a miss");

    // BLAKE3 payload corruption detection on .ips.
    {
        int fd = ::open(ssd.page_path(page_hashes[3]).c_str(), O_RDWR);
        TEST_ASSERT(fd >= 0, "open corrupt_path");
        uint8_t bad_byte = 0xFF;
        TEST_ASSERT(::pwrite(fd, &bad_byte, 1, static_cast<off_t>(kSsdFileAlign + 128)) == 1, "corrupt pwrite");
        ::close(fd);
    }
    Status bad_st = ssd.read_global_page(page_hashes[3], 256, KVDtype::BF16, read_bufs[3].ptr, page_bytes);
    TEST_ASSERT(!bad_st.ok() && bad_st.code == ErrorCode::FormatError, "corruption must fail with FormatError");

    // LRU quota enforcement.
    for (int i = 4; i < 8; ++i) {
        Hash256 h = blake3_hash(&i, sizeof(i));
        TEST_ASSERT(ssd.write_global_page(h, 256, KVDtype::BF16, write_bufs[0].ptr, page_bytes).ok(), "evict write");
    }
    TEST_ASSERT(ssd.current_disk_bytes() <= quota_bytes, "disk usage must never exceed quota");
    TEST_ASSERT(ssd.evictions_total() >= 1, "LRU eviction must trigger");

    // Bounded async writer.
    ssd.set_max_pending_write_bytes(16 * kMiB);
    std::atomic<uint32_t> async_ran{0};
    TEST_ASSERT(!ssd.try_enqueue_async_write(32 * kMiB, [&]() { async_ran.fetch_add(1); }), "oversized rejected");
    TEST_ASSERT(ssd.dropped_writes_total() == 1, "dropped_writes_total");
    TEST_ASSERT(ssd.try_enqueue_async_write(8 * kMiB, [&]() { async_ran.fetch_add(1); }), "in-cap accepted");
    ssd.flush_pending();
    TEST_ASSERT(async_ran.load() == 1 && ssd.pending_write_bytes() == 0, "flush_pending drains");
    ssd.set_max_pending_write_bytes(SsdStore::kDefaultMaxPendingWriteBytes);

    ssd.shutdown();
    std::filesystem::remove_all(ssd_test_dir, ec);
    std::printf("  -> PASS (batch read %.2f ms, tail read %.2f ms)\n", batch_read_ms, tail_ms);
}

// ============================================================================
// Test 6: RadixPrefixTree with Inkling2-like and Qwen4-like resume policies
// ============================================================================
void test_radix_tree_policies() {
    std::printf("[TEST 6] Verifying RadixPrefixTree lookup under Inkling2 / Qwen4 resume policies...\n");

    MockCodec ink = MockCodec::inkling2();
    MockCodec qw  = MockCodec::qwen4();
    const Hash256 fp = blake3_hash("radix-policy", 12);

    // --- Inkling2 (granularity 1, backoff 16, min_pass_rows 17), 64-token pages ---
    {
        RadixPrefixTree tree(fp, 64, 64 * kMiB);
        std::vector<int32_t> prompt(128);
        for (uint32_t i = 0; i < 128; ++i) prompt[i] = static_cast<int32_t>(1000 + i);
        const int32_t pids[2] = {0, 1};
        tree.insert_pages(prompt.data(), 2, pids, false);
        auto snap = std::make_shared<RecurrentStateSnapshot>(make_snapshot(ink, compute_leaf_tail_hash(prompt.data(), 128, fp),
                                                                           fp, 128, 1));
        tree.insert_leaf_snapshot(prompt.data(), 128, snap, false);

        std::vector<int32_t> turn2 = prompt;
        for (int i = 0; i < 10; ++i) turn2.push_back(2000 + i);
        RadixLookupResult r = tree.lookup(turn2.data(), 138, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(r.matched_full_pages == 2 && r.raw_matched_tokens == 128, "raw match 128 tokens / 2 pages");
        TEST_ASSERT(r.has_leaf_snapshot && r.leaf_in_ram && r.snapshot_len == 128, "leaf snapshot hit");
        TEST_ASSERT(r.effective_resume == 121, "rem 10 < 17 -> backoff 7 -> resume 121");
        TEST_ASSERT(r.all_pages_in_ram && r.ram_page_ids.size() == 2 && r.ram_page_ids[0] == 0 && r.ram_page_ids[1] == 1,
                    "RAM page ids");

        // 17+ uncached rows: resume exactly at the snapshot.
        std::vector<int32_t> turn3 = prompt;
        for (int i = 0; i < 40; ++i) turn3.push_back(3000 + i);
        RadixLookupResult r3 = tree.lookup(turn3.data(), 168, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(r3.effective_resume == 128, "rem >= 17 -> no backoff");

        // Diverging suffix inside page 1 -> only page 0 matches and no snapshot is usable (cold).
        std::vector<int32_t> div = prompt;
        div[100] = -5;
        RadixLookupResult rd = tree.lookup(div.data(), 128, nullptr, true, ResumePolicy::from(&ink));
        TEST_ASSERT(rd.matched_full_pages <= 1 && !rd.has_leaf_snapshot && rd.effective_resume == 0,
                    "divergent prompt must not resume from the snapshot");
    }

    // --- Qwen4 (granularity 64, backoff 0, min_pass_rows 0): resume exactly at the grid snapshot ---
    {
        RadixPrefixTree tree(fp, 64, 64 * kMiB);
        std::vector<int32_t> prompt(192);
        for (uint32_t i = 0; i < 192; ++i) prompt[i] = static_cast<int32_t>(500 + i);
        const int32_t pids[3] = {4, 5, 6};
        tree.insert_pages(prompt.data(), 3, pids, false);
        auto snap = std::make_shared<RecurrentStateSnapshot>(make_snapshot(qw, compute_leaf_tail_hash(prompt.data(), 192, fp),
                                                                           fp, 192, 2));
        tree.insert_leaf_snapshot(prompt.data(), 192, snap, false);

        std::vector<int32_t> turn2 = prompt;
        for (int i = 0; i < 5; ++i) turn2.push_back(9000 + i);
        RadixLookupResult r = tree.lookup(turn2.data(), 197, nullptr, true, ResumePolicy::from(&qw));
        TEST_ASSERT(r.has_leaf_snapshot && r.snapshot_len == 192, "Qwen4 leaf hit at grid length");
        TEST_ASSERT(r.effective_resume == 192, "Qwen4 resumes exactly at 192 (no backoff, 5 suffix rows)");
        TEST_ASSERT(r.effective_resume % 64 == 0, "resume stays on the 64-token grid");

        // A prompt that ends inside the grid cell must resume at the floored snapshot only if one exists there.
        std::vector<int32_t> shorter(prompt.begin(), prompt.begin() + 150);
        RadixLookupResult rs = tree.lookup(shorter.data(), 150, nullptr, true, ResumePolicy::from(&qw));
        TEST_ASSERT(rs.effective_resume % 64 == 0, "any Qwen4 resume is grid aligned");
        TEST_ASSERT(!rs.has_leaf_snapshot || rs.snapshot_len <= 150, "never uses a snapshot beyond the prompt");
    }

    // --- Tight-budget RAM-only snapshot re-insert (no UAF / double-subtraction) ---
    {
        Hash256 tight_fp = blake3_hash("tight-leaf-budget", 17);
        RadixPrefixTree tight(tight_fp, 64, 64 * kKiB);
        std::vector<int32_t> p1(64, 111), p2(64, 222);
        auto make_snap = [&](const std::vector<int32_t>& toks) {
            auto s = std::make_shared<RecurrentStateSnapshot>();
            s->entry_hash = compute_leaf_tail_hash(toks.data(), static_cast<uint32_t>(toks.size()), tight_fp);
            s->build_fp   = tight_fp;
            s->prompt_len = static_cast<uint32_t>(toks.size());
            TEST_ASSERT(AlignedBuffer::allocate(32 * kKiB, &s->payload).ok(), "tight snap alloc");
            return s;
        };
        tight.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), false);
        tight.insert_leaf_snapshot(p2.data(), 64, make_snap(p2), false);
        TEST_ASSERT(tight.ram_snapshot_bytes_used() == 64 * kKiB, "tight tree holds 64 KiB");
        tight.insert_leaf_snapshot(p1.data(), 64, make_snap(p1), false);
        TEST_ASSERT(tight.ram_snapshot_bytes_used() == 64 * kKiB, "re-insert preserves exact budget");
        TEST_ASSERT(tight.get_ram_leaf_snapshot(compute_leaf_tail_hash(p1.data(), 64, tight_fp)) != nullptr,
                    "re-inserted snapshot remains valid");
    }
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 7: Two-tier manager flow (Inkling2-like) + Qwen4 grid snapshots
// ============================================================================
void test_two_tier_manager(const std::string& ssd_test_dir) {
    std::printf("[TEST 7] Verifying two-tier manager: RAM share + COW, RAM->SSD restore, restart hydration...\n");

    std::error_code ec;
    std::filesystem::remove_all(ssd_test_dir, ec);

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.kv_page_tokens        = 64;
    cfg.ram_cache_max_bytes   = 4ULL * (2 * kMiB);   // exactly 4 physical pages -> eviction is exercised
    cfg.ssd_cache_dir         = ssd_test_dir;
    cfg.ssd_cache_max_bytes   = 512 * kMiB;
    cfg.ssd_io_threads        = 4;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 64);
    MockCodec codec = MockCodec::inkling2();
    std::vector<std::unique_ptr<MockSlotState>> states;
    Hash256 fp = blake3_hash("test-two-tier-radix", 19);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");
    TEST_ASSERT(mgr->pages_total() == 4, "pool should have exactly 4 physical pages");

    const KVPlaneLayout L = KVPlaneLayout::from(geom);
    const uint64_t page_k_u32 = L.plane_page_bytes[kPlaneK] / sizeof(uint32_t);

    std::vector<int32_t> promptA(128);
    for (uint32_t i = 0; i < 128; ++i) promptA[i] = static_cast<int32_t>(1000 + i);
    promptA[127] = kBoundaryTok;

    SequenceKVState* slot1 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(1, &slot1).ok(), "acquire slot1");
    MockSlotState* st1 = bind_state(slot1, states);
    TEST_ASSERT(mgr->ensure_capacity(*slot1, 128).ok(), "ensure_capacity(128)");
    slot1->seq_len = 128;

    FullLayerKVViews v0 = get_full_layer_kv_views(*mgr, *slot1, 0);
    auto* full_k_u32 = static_cast<uint32_t*>(v0.kv_cache_k.host_ptr);
    const int32_t p0_id = slot1->full_page_ids[0];
    const int32_t p1_id = slot1->full_page_ids[1];
    full_k_u32[static_cast<uint64_t>(p0_id) * page_k_u32] = 0x11112222u;
    full_k_u32[static_cast<uint64_t>(p1_id) * page_k_u32] = 0x33334444u;
    for (size_t i = 0; i < st1->ring.size(); ++i) st1->ring[i] = static_cast<uint8_t>(0xA5 ^ i);

    TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, promptA.data(), 128).ok(), "capture(promptA)");
    TEST_ASSERT(st1->captures == 1 && slot1->snapshot_len == 128, "codec captured once at prompt boundary");

    std::vector<int32_t> turn2 = promptA;
    for (int i = 0; i < 10; ++i) turn2.push_back(2000 + i);

    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(2, &slot2).ok(), "acquire slot2");
    MockSlotState* st2 = bind_state(slot2, states);
    PrefixMatch m2{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &m2).ok(),
                "lookup_and_restore(turn2)");
    TEST_ASSERT(m2.raw_matched == 128, "raw_matched 128");
    TEST_ASSERT(m2.matched_tokens == 121, "matched_tokens after codec min_pass_rows backoff = 121");
    TEST_ASSERT(m2.from_ram && m2.has_leaf_snapshot && m2.snapshot_len == 128, "L1 RAM + leaf snapshot hit");
    TEST_ASSERT(slot2->full_page_ids[0] == p0_id, "page 0 zero-copy shared");
    TEST_ASSERT(slot2->full_page_ids[1] != p1_id, "page 1 (holds resume=121) COW'd");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot2->full_page_ids[1]) * page_k_u32] == 0x33334444u,
                "COW preserves KV data");
    TEST_ASSERT(st2->ring == st1->ring && st2->restored_resume == 121, "codec restore reproduces ring bit-exactly");
    mgr->release_slot(1);
    mgr->release_slot(2);

    // Force RAM eviction, then restore from L2 SSD.
    std::vector<int32_t> promptB(256);
    for (uint32_t i = 0; i < 256; ++i) promptB[i] = static_cast<int32_t>(5000 + i);
    SequenceKVState* slot3 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(3, &slot3).ok(), "acquire slot3");
    TEST_ASSERT(mgr->ensure_capacity(*slot3, 256).ok(), "ensure_capacity(256) evicts unpinned RAM pages");
    mgr->release_slot(3);
    flush_kv_cache_async_writes(*mgr);

    SequenceKVState* slot4 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(4, &slot4).ok(), "acquire slot4");
    MockSlotState* st4 = bind_state(slot4, states);
    PrefixMatch mssd{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot4, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mssd).ok(),
                "lookup_and_restore from SSD");
    TEST_ASSERT(mssd.matched_tokens == 121, "SSD restore matches 121");
    TEST_ASSERT(mssd.from_ssd && mssd.ssd_read_bytes > 0, "from_ssd / ssd_read_bytes");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[0]) * page_k_u32] == 0x11112222u,
                "page 0 restored from SSD bit-for-bit");
    TEST_ASSERT(full_k_u32[static_cast<uint64_t>(slot4->full_page_ids[1]) * page_k_u32] == 0x33334444u,
                "page 1 restored from SSD bit-for-bit");
    TEST_ASSERT(st4->ring == st1->ring, "ring restored via SSD .idt snapshot");
    mgr->release_slot(4);
    mgr.reset();

    // Fresh manager over the same directory: persisted .ips + .idt hydrate cleanly.
    std::unique_ptr<KVCacheManager> mgr2;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr2).ok(), "create (restart)");
    SequenceKVState* slot_r = nullptr;
    TEST_ASSERT(mgr2->acquire_slot(1, &slot_r).ok(), "acquire restart slot");
    MockSlotState* str = bind_state(slot_r, states);
    PrefixMatch mr{};
    TEST_ASSERT(mgr2->lookup_and_restore(*slot_r, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mr).ok(),
                "lookup after restart");
    TEST_ASSERT(mr.matched_tokens == 121 && mr.from_ssd && mr.has_leaf_snapshot && mr.ssd_read_bytes > 0 &&
                mgr2->ssd_hits_total() == 3, "restart hydrates 2 pages + 1 leaf tail");
    TEST_ASSERT(str->ring == st1->ring, "restart ring restored");
    mgr2->release_slot(1);
    mgr2.reset();

    // A codec with a different layout_version must not consume the old .idt / .ips (cache MISS -> cold).
    {
        MockCodec codec_v2(ModelFamily::Inkling2, 2, 1, kRingMargin, 17);
        std::unique_ptr<KVCacheManager> mgr3;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec_v2, fp, &mgr3).ok(), "create layout v2");
        SequenceKVState* s = nullptr;
        TEST_ASSERT(mgr3->acquire_slot(1, &s).ok(), "acquire");
        bind_state(s, states);
        PrefixMatch mm{};
        TEST_ASSERT(mgr3->lookup_and_restore(*s, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &mm).ok(),
                    "lookup under new layout_version");
        TEST_ASSERT(mm.matched_tokens == 0 && !mm.has_leaf_snapshot, "layout_version mismatch == cold miss");
        mgr3->release_slot(1);
    }

    // ---- Qwen4-like: grid snapshots only on 64-token boundaries, resume exactly at the snapshot ----
    {
        EngineConfig cq = cfg;
        cq.ssd_cache_dir.clear();
        cq.kv_page_tokens      = 256;
        cq.ram_cache_max_bytes = 256 * kMiB;
        KVPoolGeometry gq = make_geom(qwen4_spec(true, false), KVDtype::BF16, 256);
        MockCodec qw = MockCodec::qwen4();
        std::unique_ptr<KVCacheManager> mq;
        TEST_ASSERT(KVCacheManager::create(dev, cq, gq, &qw, fp, &mq).ok(), "create Qwen4 manager");
        SequenceKVState* s = nullptr;
        TEST_ASSERT(mq->acquire_slot(1, &s).ok(), "acquire");
        MockSlotState* sq = bind_state(s, states);
        std::vector<int32_t> pr(512);
        for (uint32_t i = 0; i < 512; ++i) pr[i] = static_cast<int32_t>(7000 + i);
        TEST_ASSERT(mq->ensure_capacity(*s, 512).ok(), "ensure 512");
        s->seq_len = 512;
        TEST_ASSERT(mq->capture_prompt_snapshot(*s, stream, pr.data(), 500).ok(), "capture off-grid (skipped)");
        TEST_ASSERT(sq->captures == 0 && s->snapshot_len == 0, "off-grid length (500) takes no snapshot");
        TEST_ASSERT(mq->capture_prompt_snapshot(*s, stream, pr.data(), 512).ok(), "capture on grid");
        TEST_ASSERT(sq->captures == 1 && s->snapshot_len == 512, "grid length (512) snapshots");
        mq->release_slot(1);

        std::vector<int32_t> cont = pr;
        for (int i = 0; i < 5; ++i) cont.push_back(8000 + i);
        SequenceKVState* s2 = nullptr;
        TEST_ASSERT(mq->acquire_slot(2, &s2).ok(), "acquire 2");
        bind_state(s2, states);
        PrefixMatch pm{};
        TEST_ASSERT(mq->lookup_and_restore(*s2, stream, cont.data(), 517, &pm).ok(), "Qwen4 lookup");
        TEST_ASSERT(pm.matched_tokens == 512 && pm.has_leaf_snapshot && pm.snapshot_len == 512,
                    "Qwen4 resumes exactly at the grid snapshot (no backoff)");
        mq->release_slot(2);
    }

    std::filesystem::remove_all(ssd_test_dir, ec);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 8: 16-stream Continuous Batching Scheduler
// ============================================================================
void test_scheduler_16_streams() {
    std::printf("[TEST 8] Verifying 16-stream Continuous Batching Scheduler (max_batch=16, busy_chunk=2048)...\n");

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 16;
    cfg.prefill_chunk         = 2048;
    cfg.busy_chunk            = 2048;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1 * kGiB;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false; // pure-page cache for the 16-stream stress test
    cfg.spec.mode             = SpecMode::Cascade;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    MockCodec codec = MockCodec::inkling2();
    Hash256 fp = blake3_hash("test-scheduler-16", 17);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");

    SchedulerFamilyHooks hooks = SchedulerFamilyHooks::from_codec(&codec, {});
    TEST_ASSERT(hooks.min_pass_rows == 17 && hooks.resume_granularity == 1, "hooks from codec");
    ContinuousBatchScheduler sched(cfg, *mgr, stream, hooks);

    constexpr uint32_t kTotalReqs = 20;
    std::vector<uint32_t> tokens_received(kTotalReqs, 0);
    std::vector<FinishReason> finish_reasons(kTotalReqs, FinishReason::None);
    std::vector<RequestMetrics> final_metrics(kTotalReqs);

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        GenerationRequest req{};
        req.request_id = r + 1;
        const uint32_t plen = (r < 4) ? 4096u : 512u;
        req.prompt_tokens.resize(plen);
        for (uint32_t i = 0; i < plen; ++i) {
            req.prompt_tokens[i] = (i < 256) ? static_cast<int32_t>(100 + i) : static_cast<int32_t>((r + 1) * 10000 + i);
        }
        req.sampling.max_tokens = 12;
        TEST_ASSERT(sched.enqueue(std::move(req), [&, r](const TokenStreamEvent& ev) {
            tokens_received[r] += static_cast<uint32_t>(ev.token_ids.size());
            if (ev.finish_reason != FinishReason::None) {
                finish_reasons[r] = ev.finish_reason;
                final_metrics[r]  = ev.metrics;
            }
        }).ok(), "enqueue failed");
    }
    TEST_ASSERT(sched.num_waiting() == 20 && sched.num_running() == 0, "initial waiting count 20");

    uint32_t step_count = 0;
    bool observed_16_running = false, observed_busy_cap = false;
    while (sched.has_work()) {
        SchedulerStepPlan plan{};
        TEST_ASSERT(sched.schedule_next_step(&plan).ok(), "schedule_next_step failed");
        TEST_ASSERT(!plan.empty(), "plan must not be empty while has_work()");
        if (sched.num_running() == 16) observed_16_running = true;

        if (!plan.decode_tasks.empty() && !plan.prefill_tasks.empty()) {
            uint32_t total_prefill = 0;
            for (const auto& pt : plan.prefill_tasks) total_prefill += pt.chunk_tokens;
            TEST_ASSERT(total_prefill <= cfg.busy_chunk, "busy_chunk cap while decoding");
            observed_busy_cap = true;
        }
        for (const auto& pt : plan.prefill_tasks) {
            // Non-final chunks must never leave a remainder in [1, min_pass_rows).
            if (!pt.is_final_chunk) {
                const uint32_t rem = pt.prompt_len - (pt.chunk_start + pt.chunk_tokens);
                TEST_ASSERT(rem == 0 || rem >= hooks.min_pass_rows, "no short non-final remainder (min_pass_rows)");
            }
            int32_t first_tok = pt.is_final_chunk ? 9001 : -1;
            TEST_ASSERT(sched.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, first_tok).ok(),
                        "complete_prefill_chunk failed");
        }
        for (const auto& dt : plan.decode_tasks) {
            int32_t burst[3] = {9002, 9003, 9004};
            TEST_ASSERT(sched.commit_decode_tokens(dt.slot_id, burst, 3, 4, 2, (step_count % 2 == 0)).ok(),
                        "commit_decode_tokens failed");
        }
        sched.record_gpu_step_time(0.008);
        step_count += 1;
        TEST_ASSERT(step_count < 200, "scheduler exceeded maximum expected steps");
    }
    TEST_ASSERT(observed_16_running, "must observe 16 concurrent slots");
    TEST_ASSERT(observed_busy_cap, "must observe busy_chunk cap during interleaved prefill+decode");

    for (uint32_t r = 0; r < kTotalReqs; ++r) {
        TEST_ASSERT(tokens_received[r] == 12, "each request generates max_tokens=12");
        TEST_ASSERT(finish_reasons[r] == FinishReason::Length, "each request finishes with Length");
        if (r < 16) {
            TEST_ASSERT(final_metrics[r].cached_tokens == 0, "first 16 cold requests report cached_tokens=0");
        } else {
            TEST_ASSERT(final_metrics[r].cached_tokens == 256, "requests 16..19 hit the shared 256-token page");
        }
    }
    PrometheusSnapshot prom = sched.metrics_snapshot();
    TEST_ASSERT(prom.requests_running == 0 && prom.requests_waiting == 0, "all requests complete");
    TEST_ASSERT(prom.generation_tokens_total == kTotalReqs * 12ULL, "generation_tokens_total = 240");
    TEST_ASSERT(prom.prefix_cache_hits_total == 4 && prom.prefix_cache_queries_tot == 20, "prefix cache hits 4/20");
    TEST_ASSERT(prom.spec_enabled && prom.spec_draft_tokens_total > 0 && prom.spec_accepted_total > 0,
                "spec counters populated");
    auto slots = sched.slots_status();
    TEST_ASSERT(slots.size() == 16, "slots_status returns 16 slots");
    for (const auto& s : slots) TEST_ASSERT(!s.is_processing, "all slots idle at end");

    // Qwen4-like hooks: non-final chunk ends land on the absolute 64-token grid.
    MockCodec qw = MockCodec::qwen4();
    SchedulerFamilyHooks hq = SchedulerFamilyHooks::from_codec(&qw, {151645});
    TEST_ASSERT(hq.resume_granularity == 64 && hq.min_pass_rows == 0 && hq.eos_token_ids.size() == 1, "Qwen4 hooks");
    {
        EngineConfig cq = cfg;
        cq.max_num_seqs = 2;
        cq.kv_page_tokens = 256;
        cq.ram_cache_max_bytes = 512 * kMiB;
        cq.prefill_chunk = 2048;
        KVPoolGeometry gq = make_geom(qwen4_spec(true, false), KVDtype::BF16, 256);
        std::unique_ptr<KVCacheManager> mq;
        TEST_ASSERT(KVCacheManager::create(dev, cq, gq, &qw, fp, &mq).ok(), "create Qwen4");
        ContinuousBatchScheduler sq(cq, *mq, stream, hq);
        GenerationRequest req{};
        req.request_id = 1;
        req.prompt_tokens.resize(5000);
        for (uint32_t i = 0; i < 5000; ++i) req.prompt_tokens[i] = static_cast<int32_t>(300 + i);
        req.sampling.max_tokens = 2;
        TEST_ASSERT(sq.enqueue(std::move(req), [](const TokenStreamEvent&) {}).ok(), "enqueue Qwen4");
        uint32_t guard = 0;
        while (sq.has_work() && guard++ < 50) {
            SchedulerStepPlan plan{};
            TEST_ASSERT(sq.schedule_next_step(&plan).ok(), "schedule Qwen4");
            for (const auto& pt : plan.prefill_tasks) {
                if (!pt.is_final_chunk) {
                    TEST_ASSERT(((pt.chunk_start + pt.chunk_tokens) % 64) == 0, "non-final chunk ends on 64-grid");
                }
                TEST_ASSERT(sq.complete_prefill_chunk(pt.slot_id, pt.chunk_tokens, pt.is_final_chunk ? 1 : -1).ok(),
                            "complete chunk");
            }
            for (const auto& dt : plan.decode_tasks) {
                int32_t t = 5;
                TEST_ASSERT(sq.commit_decode_tokens(dt.slot_id, &t, 1).ok(), "decode");
            }
        }
        TEST_ASSERT(!sq.has_work(), "Qwen4 request completes");
    }
    std::printf("  -> PASS (20 requests / 16 slots in %u steps)\n", step_count);
}

// ============================================================================
// Test 9: Pre-faulted snapshot slab pool reuse & warm hits
// ============================================================================
void test_snapshot_slab_pool() {
    std::printf("[TEST 9] Verifying pre-faulted snapshot slab pool recycling & warm hits...\n");

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.kv_page_tokens        = 256;
    cfg.ram_cache_max_bytes   = 1 * kGiB;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = true;

    KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 256);
    MockCodec codec = MockCodec::inkling2();
    std::vector<std::unique_ptr<MockSlotState>> states;
    Hash256 fp = blake3_hash("test-slab-pool", 14);
    std::unique_ptr<KVCacheManager> mgr;
    TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "create failed");

    std::vector<int32_t> last(1040);
    MockSlotState* last_state = nullptr;
    for (int rep = 0; rep < 5; ++rep) {
        const uint32_t len = (rep < 3) ? 128u : 1040u;
        SequenceKVState* slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(static_cast<uint32_t>(10 + rep), &slot).ok(), "acquire");
        MockSlotState* st = bind_state(slot, states, 2 * kMiB);
        for (size_t i = 0; i < st->ring.size(); ++i) st->ring[i] = static_cast<uint8_t>(i * 13 + rep);
        TEST_ASSERT(mgr->ensure_capacity(*slot, len).ok(), "ensure_capacity");
        slot->seq_len = len;
        std::vector<int32_t> toks(len);
        for (uint32_t i = 0; i < len; ++i) toks[i] = 50000 * (rep + 1) + static_cast<int32_t>(i);
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot, stream, toks.data(), len).ok(), "capture");
        if (len == 1040) { last = toks; last_state = st; }
        mgr->release_slot(static_cast<uint32_t>(10 + rep));
    }

    std::vector<int32_t> cont = last;
    for (int i = 0; i < 20; ++i) cont.push_back(999000 + i);
    SequenceKVState* slot2 = nullptr;
    TEST_ASSERT(mgr->acquire_slot(99, &slot2).ok(), "acquire 99");
    MockSlotState* st2 = bind_state(slot2, states, 2 * kMiB);
    PrefixMatch match{};
    TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, cont.data(), static_cast<uint32_t>(cont.size()), &match).ok(),
                "lookup_and_restore");
    TEST_ASSERT(match.matched_tokens == 1040 && match.from_ram && match.has_leaf_snapshot, "warm hit at 1040");
    TEST_ASSERT(st2->ring == last_state->ring, "restored ring after slab recycling matches");
    mgr->release_slot(99);
    std::printf("  -> PASS (pool_free=%zu)\n", AlignedBuffer::pooled_entry_count());
}

// ============================================================================
// Test 11: `in_radix` partial-page COW when ref_count == 1 (Qwen4 & Inkling2)
// ============================================================================
void test_in_radix_partial_page_cow() {
    std::printf("[TEST 11] Verifying `in_radix` partial-page COW when ref_count == 1 (Qwen4 & Inkling2)...\n");

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    std::vector<std::unique_ptr<MockSlotState>> states;
    const Hash256 fp = blake3_hash("test-in-radix-cow", 17);

    // 1. Qwen4-like: 256-token page, 64-token snapshot grid, partial-page resume after writer released.
    //    Turn 1 captures an on-grid snapshot at 320 tokens (inside page 1); Turn 2 reaches 520 tokens
    //    (off-grid -> inserts pages 0 and 1 into radix without a new snapshot) and releases slot1.
    //    Slot 2 matches 2 full pages [p0, p1] with effective_resume = 320 -> p1 has ref_count == 1 and
    //    in_radix == true and MUST be COW'd before mutation.
    {
        EngineConfig cfg{};
        cfg.max_num_seqs          = 4;
        cfg.kv_page_tokens        = 256;
        cfg.ram_cache_max_bytes   = 256 * kMiB;
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = true;

        KVPoolGeometry geom = make_geom(qwen4_spec(true, false), KVDtype::BF16, 256);
        MockCodec qw = MockCodec::qwen4();
        std::unique_ptr<KVCacheManager> mgr;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &qw, fp, &mgr).ok(), "create Qwen4 mgr");

        const KVPlaneLayout L = KVPlaneLayout::from(geom);
        const uint64_t page_k_u32 = L.plane_page_bytes[kPlaneK] / sizeof(uint32_t);
        const uint64_t tok64_u32  = (64ULL * L.plane_page_bytes[kPlaneK]) / (256ULL * sizeof(uint32_t));

        std::vector<int32_t> promptA(520);
        for (uint32_t i = 0; i < 520; ++i) promptA[i] = static_cast<int32_t>(10000 + i);

        SequenceKVState* slot1 = nullptr;
        TEST_ASSERT(mgr->acquire_slot(1, &slot1).ok(), "acquire slot1");
        bind_state(slot1, states);
        TEST_ASSERT(mgr->ensure_capacity(*slot1, 520).ok(), "ensure_capacity(520)");
        slot1->seq_len = 320;
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, promptA.data(), 320).ok(), "capture grid 320");

        slot1->seq_len = 520;
        FullLayerKVViews v0 = get_full_layer_kv_views(*mgr, *slot1, 0);
        auto* k_u32 = static_cast<uint32_t*>(v0.kv_cache_k.host_ptr);
        const int32_t p0_id = slot1->full_page_ids[0];
        const int32_t p1_id = slot1->full_page_ids[1];
        k_u32[static_cast<uint64_t>(p0_id) * page_k_u32]             = 0x11112222u;
        k_u32[static_cast<uint64_t>(p1_id) * page_k_u32]             = 0x33334444u;
        k_u32[static_cast<uint64_t>(p1_id) * page_k_u32 + tok64_u32] = 0xCAFEBABEu; // token 320 (= 256 + 64)
        TEST_ASSERT(mgr->capture_prompt_snapshot(*slot1, stream, promptA.data(), 520).ok(), "capture off-grid 520");
        mgr->release_slot(1);  // p0_id, p1_id now have ref_count == 0, in_radix == true

        // Slot 2 shares pages 0..1 (512 tokens) + suffix, resumes at snapshot 320 (mid-page 1).
        std::vector<int32_t> promptB(promptA.begin(), promptA.begin() + 512);
        for (int i = 0; i < 16; ++i) promptB.push_back(90000 + i);

        SequenceKVState* slot2 = nullptr;
        TEST_ASSERT(mgr->acquire_slot(2, &slot2).ok(), "acquire slot2");
        bind_state(slot2, states);
        PrefixMatch m2{};
        TEST_ASSERT(mgr->lookup_and_restore(*slot2, stream, promptB.data(),
                                            static_cast<uint32_t>(promptB.size()), &m2).ok(),
                    "lookup_and_restore(promptB)");
        TEST_ASSERT(m2.matched_tokens == 320 && m2.from_ram, "resumed at 320 from RAM");
        TEST_ASSERT(slot2->full_page_ids.size() == 2, "restored pages 0 and 1");
        TEST_ASSERT(slot2->full_page_ids[0] == p0_id, "page 0 stays zero-copy shared");
        TEST_ASSERT(slot2->full_page_ids[1] != p1_id,
                    "partial-page in_radix page 1 MUST COW even when ref_count == 1");
        const int32_t cow_pid = slot2->full_page_ids[1];
        TEST_ASSERT(k_u32[static_cast<uint64_t>(cow_pid) * page_k_u32] == 0x33334444u,
                    "COW preserves prefix KV data in page 1");
        // Mutate token 320 in slot2's private COW page + open_verify.
        TEST_ASSERT(mgr->open_verify(*slot2, 4).ok(), "open_verify on COW page");
        TEST_ASSERT(slot2->full_page_ids[1] == cow_pid, "COW page stays private");
        k_u32[static_cast<uint64_t>(cow_pid) * page_k_u32 + tok64_u32] = 0xDEADBEEFu;
        mgr->commit_open(*slot2, 4);
        mgr->release_slot(2);

        // Slot 3 looks up promptA (520 tokens): p1_id must still be intact.
        SequenceKVState* slot3 = nullptr;
        TEST_ASSERT(mgr->acquire_slot(3, &slot3).ok(), "acquire slot3");
        bind_state(slot3, states);
        PrefixMatch m3{};
        TEST_ASSERT(mgr->lookup_and_restore(*slot3, stream, promptA.data(),
                                            static_cast<uint32_t>(promptA.size()), &m3).ok(),
                    "lookup_and_restore(promptA)");
        TEST_ASSERT(m3.matched_tokens == 320 && slot3->full_page_ids[0] == p0_id,
                    "page 0 remains zero-copy shared");
        TEST_ASSERT(k_u32[static_cast<uint64_t>(p1_id) * page_k_u32 + tok64_u32] == 0xCAFEBABEu,
                    "radix page p1_id MUST NOT be corrupted by slot2");

        // Truncate inside an in_radix page 0 + ensure_capacity must also COW before write.
        mgr->truncate(*slot3, 128);
        TEST_ASSERT(mgr->ensure_capacity(*slot3, 200).ok(), "ensure_capacity after truncate");
        TEST_ASSERT(slot3->full_page_ids[0] != p0_id, "truncate + ensure_capacity COWs in_radix page 0");
        k_u32[static_cast<uint64_t>(slot3->full_page_ids[0]) * page_k_u32] = 0x0BADF00Du;
        TEST_ASSERT(k_u32[static_cast<uint64_t>(p0_id) * page_k_u32] == 0x11112222u,
                    "truncate COW protects original radix page 0");
        mgr->release_slot(3);
    }

    // 2. Inkling2-like: 64-token page, min_pass_rows=17 backoff after writer released (ref_count == 1).
    //    Also exercises calling capture_prompt_snapshot AFTER COW on a tight pool across repeated cycles
    //    to prove neither the original radix page nor the COW copy is orphaned or leaked.
    {
        EngineConfig cfg{};
        cfg.max_num_seqs          = 4;
        cfg.kv_page_tokens        = 64;
        cfg.ram_cache_max_bytes   = 4ULL * (2 * kMiB); // exactly 4 physical pages (Inkling2 BF16 64-tok = 2 MiB)
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = true;

        KVPoolGeometry geom = make_geom(inkling2_spec(), KVDtype::BF16, 64);
        MockCodec ink = MockCodec::inkling2();
        std::unique_ptr<KVCacheManager> mgr;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &ink, fp, &mgr).ok(), "create Inkling2 mgr");
        TEST_ASSERT(mgr->pages_total() == 4, "tight 4-page pool");

        const KVPlaneLayout L = KVPlaneLayout::from(geom);
        const uint64_t page_k_u32 = L.plane_page_bytes[kPlaneK] / sizeof(uint32_t);

        std::vector<int32_t> promptA(128);
        for (uint32_t i = 0; i < 128; ++i) promptA[i] = static_cast<int32_t>(30000 + i);
        promptA[127] = kBoundaryTok;

        SequenceKVState* s1 = nullptr;
        TEST_ASSERT(mgr->acquire_slot(1, &s1).ok(), "acquire s1");
        bind_state(s1, states);
        TEST_ASSERT(mgr->ensure_capacity(*s1, 128).ok(), "ensure_capacity(128)");
        s1->seq_len = 128;
        FullLayerKVViews v0 = get_full_layer_kv_views(*mgr, *s1, 0);
        auto* k_u32 = static_cast<uint32_t*>(v0.kv_cache_k.host_ptr);
        const int32_t p0_id = s1->full_page_ids[0];
        const int32_t p1_id = s1->full_page_ids[1];
        k_u32[static_cast<uint64_t>(p0_id) * page_k_u32] = 0x12345678u;
        k_u32[static_cast<uint64_t>(p1_id) * page_k_u32] = 0x87654321u;
        TEST_ASSERT(mgr->capture_prompt_snapshot(*s1, stream, promptA.data(), 128).ok(), "capture 128");
        mgr->release_slot(1);  // ref_count == 0 on p0_id, p1_id

        std::vector<int32_t> turn2 = promptA;
        for (int i = 0; i < 10; ++i) turn2.push_back(40000 + i);
        for (int cyc = 0; cyc < 10; ++cyc) {
            SequenceKVState* s2 = nullptr;
            TEST_ASSERT(mgr->acquire_slot(2, &s2).ok(), "acquire s2");
            bind_state(s2, states);
            PrefixMatch m2{};
            TEST_ASSERT(mgr->lookup_and_restore(*s2, stream, turn2.data(), static_cast<uint32_t>(turn2.size()), &m2).ok(),
                        "lookup backoff");
            TEST_ASSERT(m2.matched_tokens == 121, "Inkling2 backoff to 121");
            TEST_ASSERT(s2->full_page_ids[0] == p0_id, "page 0 stays zero-copy shared");
            TEST_ASSERT(s2->full_page_ids[1] != p1_id, "page 1 COWs even when ref_count == 1");
            k_u32[static_cast<uint64_t>(s2->full_page_ids[1]) * page_k_u32] = 0xAAAAAAAAu;
            TEST_ASSERT(mgr->ensure_capacity(*s2, 138).ok(), "ensure_capacity(138)");
            s2->seq_len = 138;
            TEST_ASSERT(mgr->capture_prompt_snapshot(*s2, stream, turn2.data(), 138).ok(),
                        "capture_prompt_snapshot after COW must not orphan p1_id");
            mgr->release_slot(2);
            // Only p0_id and p1_id remain in radix; the COW copy MUST be freed back to free_pages_.
            TEST_ASSERT(mgr->pages_used() == 2, "no leaked/orphaned pages after COW + capture + release");
        }

        // Verify all 4 pages are reclaimable (evictable) by allocating 4 fresh pages for slot 3.
        SequenceKVState* s3 = nullptr;
        TEST_ASSERT(mgr->acquire_slot(3, &s3).ok(), "acquire s3");
        bind_state(s3, states);
        TEST_ASSERT(mgr->ensure_capacity(*s3, 256).ok(), "all 4 physical pages remain reclaimable (0 orphans)");
        TEST_ASSERT(mgr->pages_used() == 4, "4/4 pages usable");
        mgr->release_slot(3);
        TEST_ASSERT(mgr->pages_used() == 0, "all 4 pages returned to free list");
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 12: Deterministic Randomized Property-Test Harness (SplitMix64)
// ============================================================================
namespace proptest {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}

    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint32_t uniform(uint32_t bound) noexcept {
        return bound == 0 ? 0u : static_cast<uint32_t>(next() % bound);
    }

    uint32_t range(uint32_t lo, uint32_t hi) noexcept {
        return lo + uniform(hi - lo + 1u);
    }
};

uint64_t mix64(uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Incremental prefix hash per token position so any shared prefix [0..pos] produces
// the exact same KV signature, and any divergence at or before `pos` changes it.
std::vector<uint64_t> compute_prefix_sigs(const std::vector<int32_t>& tokens) {
    std::vector<uint64_t> sigs(tokens.size());
    uint64_t acc = 0x243F6A8885A308D3ULL;
    for (size_t i = 0; i < tokens.size(); ++i) {
        acc = mix64(acc ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        sigs[i] = acc;
    }
    return sigs;
}

uint64_t expected_kv_word(uint64_t prefix_sig, uint32_t layer, uint32_t head, bool is_v) noexcept {
    uint64_t x = prefix_sig ^ (static_cast<uint64_t>(layer) * 0x9E3779B97F4A7C15ULL)
                            ^ (static_cast<uint64_t>(head) * 0xBF58476D1CE4E5B9ULL)
                            ^ (is_v ? 0x5555555555555555ULL : 0xAAAAAAAAAAAAAAAAULL);
    return mix64(x);
}

uint64_t expected_qsa_word(uint64_t prefix_sig_at_group_end, uint32_t layer, uint32_t group_idx) noexcept {
    uint64_t x = prefix_sig_at_group_end ^ (static_cast<uint64_t>(layer) * 0xD6E8FEB86659FD93ULL)
                                         ^ (static_cast<uint64_t>(group_idx) * 0xA0761D6478BD642FULL);
    return mix64(x);
}

// Write deterministic KV payloads for tokens [start_pos, end_pos) into `slot`.
void write_kv_range(const KVCacheManager& mgr,
                    const SequenceKVState& slot,
                    const KVPoolGeometry& geom,
                    const KVPlaneLayout& layout,
                    const std::vector<int32_t>& tokens,
                    uint32_t start_pos,
                    uint32_t end_pos) {
    if (start_pos >= end_pos) return;
    const std::vector<uint64_t> sigs = compute_prefix_sigs(tokens);
    const uint32_t pt = geom.page_tokens;
    const uint32_t hk = geom.spec.num_kv_heads;
    const uint64_t tok_bytes = static_cast<uint64_t>(geom.spec.head_dim) * 2ULL; // BF16
    const uint64_t head_stride_bytes = static_cast<uint64_t>(pt) * tok_bytes;
    const uint32_t ratio = geom.spec.index_compress_ratio;
    const uint64_t qsa_row_bytes = static_cast<uint64_t>(geom.spec.index_key_dim) * 2ULL;

    for (uint32_t l = 0; l < geom.spec.num_full_layers; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(mgr, slot, l);
        auto* k_base = static_cast<uint8_t*>(v.kv_cache_k.host_ptr);
        auto* v_base = static_cast<uint8_t*>(v.kv_cache_v.host_ptr);
        auto* qsa_base = v.index_keys.valid() ? static_cast<uint8_t*>(v.index_keys.host_ptr) : nullptr;

        for (uint32_t pos = start_pos; pos < end_pos; ++pos) {
            const int32_t pid = slot.full_page_ids[pos / pt];
            const uint32_t t_in_page = pos % pt;
            const uint64_t k_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneK];
            const uint64_t v_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneV];

            for (uint32_t h = 0; h < hk; ++h) {
                const uint64_t elem_off = static_cast<uint64_t>(h) * head_stride_bytes + static_cast<uint64_t>(t_in_page) * tok_bytes;
                const uint64_t wk = expected_kv_word(sigs[pos], l, h, false);
                const uint64_t wv = expected_kv_word(sigs[pos], l, h, true);
                std::memcpy(k_base + k_page_off + elem_off, &wk, sizeof(wk));
                std::memcpy(v_base + v_page_off + elem_off, &wv, sizeof(wv));
            }

            if (qsa_base != nullptr && ratio > 0 && ((pos + 1u) % ratio) == 0u) {
                const uint32_t g_in_page = t_in_page / ratio;
                const uint64_t qsa_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneIndex];
                const uint64_t wq = expected_qsa_word(sigs[pos], l, pos / ratio);
                std::memcpy(qsa_base + qsa_page_off + static_cast<uint64_t>(g_in_page) * qsa_row_bytes,
                            &wq, sizeof(wq));
            }
        }
    }
}

void verify_kv_tokens_exact(const KVCacheManager& mgr,
                            const std::vector<int32_t>& page_ids,
                            const KVPoolGeometry& geom,
                            const KVPlaneLayout& layout,
                            const std::vector<int32_t>& tokens,
                            uint32_t len,
                            const char* ctx) {
    if (len == 0) return;
    const std::vector<uint64_t> sigs = compute_prefix_sigs(tokens);
    const uint32_t pt = geom.page_tokens;
    const uint32_t hk = geom.spec.num_kv_heads;
    const uint64_t tok_bytes = static_cast<uint64_t>(geom.spec.head_dim) * 2ULL;
    const uint64_t head_stride_bytes = static_cast<uint64_t>(pt) * tok_bytes;
    const uint32_t ratio = geom.spec.index_compress_ratio;
    const uint64_t qsa_row_bytes = static_cast<uint64_t>(geom.spec.index_key_dim) * 2ULL;

    // Use slot-independent pool views via a dummy SequenceKVState (only layer K/V/index_keys planes are read).
    SequenceKVState dummy{};
    for (uint32_t l = 0; l < geom.spec.num_full_layers; ++l) {
        FullLayerKVViews v = get_full_layer_kv_views(mgr, dummy, l);
        const auto* k_base = static_cast<const uint8_t*>(v.kv_cache_k.host_ptr);
        const auto* v_base = static_cast<const uint8_t*>(v.kv_cache_v.host_ptr);
        const auto* qsa_base = v.index_keys.valid() ? static_cast<const uint8_t*>(v.index_keys.host_ptr) : nullptr;

        for (uint32_t pos = 0; pos < len; ++pos) {
            const uint32_t p_idx = pos / pt;
            TEST_ASSERT(p_idx < page_ids.size(), ctx);
            const int32_t pid = page_ids[p_idx];
            TEST_ASSERT(pid >= 0, ctx);
            const uint32_t t_in_page = pos % pt;
            const uint64_t k_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneK];
            const uint64_t v_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneV];

            for (uint32_t h = 0; h < hk; ++h) {
                const uint64_t elem_off = static_cast<uint64_t>(h) * head_stride_bytes + static_cast<uint64_t>(t_in_page) * tok_bytes;
                uint64_t got_k = 0, got_v = 0;
                std::memcpy(&got_k, k_base + k_page_off + elem_off, sizeof(got_k));
                std::memcpy(&got_v, v_base + v_page_off + elem_off, sizeof(got_v));
                TEST_ASSERT(got_k == expected_kv_word(sigs[pos], l, h, false), ctx);
                TEST_ASSERT(got_v == expected_kv_word(sigs[pos], l, h, true), ctx);
            }

            if (qsa_base != nullptr && ratio > 0 && ((pos + 1u) % ratio) == 0u) {
                const uint32_t g_in_page = t_in_page / ratio;
                const uint64_t qsa_page_off = static_cast<uint64_t>(pid) * layout.plane_page_bytes[kPlaneIndex];
                uint64_t got_qsa = 0;
                std::memcpy(&got_qsa, qsa_base + qsa_page_off + static_cast<uint64_t>(g_in_page) * qsa_row_bytes,
                            sizeof(got_qsa));
                TEST_ASSERT(got_qsa == expected_qsa_word(sigs[pos], l, pos / ratio), ctx);
            }
        }
    }
}

constexpr uint32_t kTagPart = snapshot_tag('P', 'A', 'R', 'T');

// Codec that also captures/restores partial-page KV rows [base .. prompt_len) like the
// production Inkling2/Qwen4 codecs, so mid-page resumes without a full page in radix are exact.
class ProptestCodec final : public RecurrentStateCodec {
public:
    ProptestCodec(ModelFamily fam, uint32_t granularity, uint32_t backoff, uint32_t min_rows,
                  const KVPoolGeometry& geom, const KVPlaneLayout& layout)
        : fam_(fam), gran_(granularity), backoff_(backoff), min_rows_(min_rows), geom_(geom), layout_(layout) {}

    void set_manager(const KVCacheManager* mgr) noexcept { mgr_ = mgr; }

    ModelFamily family() const noexcept override { return fam_; }
    uint16_t layout_version() const noexcept override { return 1; }
    uint32_t resume_granularity() const noexcept override { return gran_; }
    uint32_t max_resume_backoff() const noexcept override { return backoff_; }
    uint32_t min_pass_rows() const noexcept override { return min_rows_; }
    bool is_snapshot_boundary(int32_t tok) const noexcept override { return tok == kBoundaryTok; }

    uint64_t partial_payload_bytes(uint32_t partial_rows) const noexcept {
        if (partial_rows == 0) return 0;
        const uint32_t hk = geom_.spec.num_kv_heads;
        const uint64_t tok_bytes = static_cast<uint64_t>(geom_.spec.head_dim) * 2ULL;
        const uint64_t kv_bytes = static_cast<uint64_t>(geom_.spec.num_full_layers) * hk * partial_rows * tok_bytes * 2ULL;
        const uint32_t ratio = geom_.spec.index_compress_ratio;
        const uint64_t qsa_groups = (ratio > 0) ? (partial_rows / ratio) : 0ULL;
        const uint64_t qsa_bytes = static_cast<uint64_t>(geom_.spec.num_full_layers) * qsa_groups *
                                   static_cast<uint64_t>(geom_.spec.index_key_dim) * 2ULL;
        return sizeof(uint32_t) * 2ULL + kv_bytes + qsa_bytes;
    }

    uint64_t snapshot_bytes(const SequenceKVState& slot, uint32_t prompt_len) const noexcept override {
        auto* st = static_cast<const MockSlotState*>(slot.family);
        const uint64_t ring_b = (st != nullptr) ? st->ring.size() : (4ULL * kKiB);
        const uint32_t partial_rows = prompt_len % geom_.page_tokens;
        return align_up(ring_b, kSsdFileAlign) + align_up(partial_payload_bytes(partial_rows), kSsdFileAlign) + kSsdFileAlign;
    }

    Status capture(const SequenceKVState& slot, MetalCommandStream&, uint32_t prompt_len,
                   RecurrentStateSnapshot* out) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr || out == nullptr || mgr_ == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "proptest capture");
        }
        const uint32_t pt = geom_.page_tokens;
        const uint32_t p_idx = prompt_len / pt;
        const uint32_t partial_rows = prompt_len % pt;
        const bool has_partial = (partial_rows > 0 && p_idx < slot.full_page_ids.size());

        SnapshotSectionDesc d[3]{};
        uint32_t n_sec = 2;
        d[0] = {kTagRing, 0, 0, st->ring.size()};
        d[1] = {kTagMeta, 0, 0, sizeof(uint32_t)};
        if (has_partial) {
            d[2] = {kTagPart, 0, 0, partial_payload_bytes(partial_rows)};
            n_sec = 3;
        }
        Status s = layout_snapshot_sections(d, n_sec, out);
        if (!s.ok()) return s;
        std::memcpy(out->payload.ptr + out->sections[0].offset, st->ring.data(), st->ring.size());
        std::memcpy(out->payload.ptr + out->sections[1].offset, &prompt_len, sizeof(prompt_len));

        if (has_partial) {
            uint8_t* dst = out->payload.ptr + out->sections[2].offset;
            const uint32_t base = p_idx * pt;
            std::memcpy(dst, &base, sizeof(base));
            dst += sizeof(base);
            std::memcpy(dst, &partial_rows, sizeof(partial_rows));
            dst += sizeof(partial_rows);

            const int32_t pid = slot.full_page_ids[p_idx];
            const uint32_t hk = geom_.spec.num_kv_heads;
            const uint64_t tok_bytes = static_cast<uint64_t>(geom_.spec.head_dim) * 2ULL;
            const uint64_t head_stride = static_cast<uint64_t>(pt) * tok_bytes;
            const uint64_t row_copy = static_cast<uint64_t>(partial_rows) * tok_bytes;
            const uint32_t ratio = geom_.spec.index_compress_ratio;
            const uint32_t qsa_groups = (ratio > 0) ? (partial_rows / ratio) : 0u;
            const uint64_t qsa_row_bytes = static_cast<uint64_t>(geom_.spec.index_key_dim) * 2ULL;

            for (uint32_t l = 0; l < geom_.spec.num_full_layers; ++l) {
                FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, l);
                const auto* k_base = static_cast<const uint8_t*>(v.kv_cache_k.host_ptr) +
                                     static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneK];
                const auto* v_base = static_cast<const uint8_t*>(v.kv_cache_v.host_ptr) +
                                     static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneV];
                for (uint32_t h = 0; h < hk; ++h) {
                    std::memcpy(dst, k_base + static_cast<uint64_t>(h) * head_stride, static_cast<size_t>(row_copy));
                    dst += row_copy;
                    std::memcpy(dst, v_base + static_cast<uint64_t>(h) * head_stride, static_cast<size_t>(row_copy));
                    dst += row_copy;
                }
                if (qsa_groups > 0 && v.index_keys.valid()) {
                    const auto* q_base = static_cast<const uint8_t*>(v.index_keys.host_ptr) +
                                         static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneIndex];
                    const uint64_t qbytes = static_cast<uint64_t>(qsa_groups) * qsa_row_bytes;
                    std::memcpy(dst, q_base, static_cast<size_t>(qbytes));
                    dst += qbytes;
                }
            }
        }
        st->captures += 1;
        return Status::Ok();
    }

    Status restore(SequenceKVState& slot, MetalCommandStream&, const RecurrentStateSnapshot& snap,
                   uint32_t resume_len) override {
        auto* st = static_cast<MockSlotState*>(slot.family);
        if (st == nullptr || mgr_ == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "proptest restore");
        }
        const SnapshotSectionDesc* ring = find_snapshot_section(snap, kTagRing);
        if (ring == nullptr || ring->bytes != st->ring.size()) {
            return Status::Err(ErrorCode::FormatError, "proptest restore: ring mismatch");
        }
        std::memcpy(st->ring.data(), snap.payload.ptr + ring->offset, st->ring.size());

        const SnapshotSectionDesc* part = find_snapshot_section(snap, kTagPart);
        if (part != nullptr) {
            const uint8_t* src = snap.payload.ptr + part->offset;
            uint32_t base = 0, partial_rows = 0;
            std::memcpy(&base, src, sizeof(base));
            src += sizeof(base);
            std::memcpy(&partial_rows, src, sizeof(partial_rows));
            src += sizeof(partial_rows);

            const uint32_t pt = geom_.page_tokens;
            const uint32_t p_idx = base / pt;
            if (resume_len > base && p_idx < slot.full_page_ids.size()) {
                const uint32_t copy_rows = std::min<uint32_t>(resume_len - base, partial_rows);
                const int32_t pid = slot.full_page_ids[p_idx];
                const uint32_t hk = geom_.spec.num_kv_heads;
                const uint64_t tok_bytes = static_cast<uint64_t>(geom_.spec.head_dim) * 2ULL;
                const uint64_t head_stride = static_cast<uint64_t>(pt) * tok_bytes;
                const uint64_t stored_row_copy = static_cast<uint64_t>(partial_rows) * tok_bytes;
                const uint64_t restore_row_copy = static_cast<uint64_t>(copy_rows) * tok_bytes;
                const uint32_t ratio = geom_.spec.index_compress_ratio;
                const uint32_t stored_qsa_groups = (ratio > 0) ? (partial_rows / ratio) : 0u;
                const uint32_t restore_qsa_groups = (ratio > 0) ? (copy_rows / ratio) : 0u;
                const uint64_t qsa_row_bytes = static_cast<uint64_t>(geom_.spec.index_key_dim) * 2ULL;

                for (uint32_t l = 0; l < geom_.spec.num_full_layers; ++l) {
                    FullLayerKVViews v = get_full_layer_kv_views(*mgr_, slot, l);
                    auto* k_base = static_cast<uint8_t*>(v.kv_cache_k.host_ptr) +
                                   static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneK];
                    auto* v_base = static_cast<uint8_t*>(v.kv_cache_v.host_ptr) +
                                   static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneV];
                    for (uint32_t h = 0; h < hk; ++h) {
                        std::memcpy(k_base + static_cast<uint64_t>(h) * head_stride, src, static_cast<size_t>(restore_row_copy));
                        src += stored_row_copy;
                        std::memcpy(v_base + static_cast<uint64_t>(h) * head_stride, src, static_cast<size_t>(restore_row_copy));
                        src += stored_row_copy;
                    }
                    if (stored_qsa_groups > 0 && v.index_keys.valid()) {
                        auto* q_base = static_cast<uint8_t*>(v.index_keys.host_ptr) +
                                       static_cast<uint64_t>(pid) * layout_.plane_page_bytes[kPlaneIndex];
                        if (restore_qsa_groups > 0) {
                            std::memcpy(q_base, src, static_cast<size_t>(static_cast<uint64_t>(restore_qsa_groups) * qsa_row_bytes));
                        }
                        src += static_cast<uint64_t>(stored_qsa_groups) * qsa_row_bytes;
                    }
                }
            }
        }
        st->restored_resume = resume_len;
        return Status::Ok();
    }

private:
    ModelFamily           fam_;
    uint32_t              gran_, backoff_, min_rows_;
    KVPoolGeometry        geom_;
    KVPlaneLayout         layout_;
    const KVCacheManager* mgr_ = nullptr;
};

struct LiveSlotTruth {
    uint32_t             seq_id       = 0;
    SequenceKVState*     slot         = nullptr;
    MockSlotState*       mock         = nullptr;
    std::vector<int32_t> tokens;
    uint32_t             snapshot_len = 0;
};

struct RadixPageTruth {
    int32_t              pid = -1;
    Hash256              hash{};
    std::vector<int32_t> tokens; // full prefix tokens[0 .. (page_idx + 1) * page_tokens)
};

struct ReferenceModel {
    const KVPoolGeometry&    geom;
    const KVPlaneLayout&     layout;
    const Hash256&           build_fp;
    const RecurrentStateCodec& codec;

    std::unordered_map<uint32_t, LiveSlotTruth>              live_slots;
    std::unordered_map<Hash256, RadixPageTruth, Hash256Hasher> radix_by_hash;
    std::unordered_map<int32_t, Hash256>                     radix_pid_to_hash;
    std::unordered_map<Hash256, std::vector<uint8_t>, Hash256Hasher> snapshots_by_hash;

    void evict_pid_if_in_radix(int32_t pid) {
        auto it = radix_pid_to_hash.find(pid);
        if (it != radix_pid_to_hash.end()) {
            radix_by_hash.erase(it->second);
            radix_pid_to_hash.erase(it);
        }
    }

    // After ensure_capacity (even if it returned OOM partway), any pid in `slot.full_page_ids`
    // that was not already at that index in `old_pages` was freshly allocated by `alloc_physical_page_locked`,
    // which may have evicted that pid from RAM radix.
    void sync_after_ensure_capacity(const SequenceKVState& slot, const std::vector<int32_t>& old_pages) {
        for (size_t i = 0; i < slot.full_page_ids.size(); ++i) {
            const int32_t pid = slot.full_page_ids[i];
            if (i >= old_pages.size() || pid != old_pages[i]) {
                evict_pid_if_in_radix(pid);
            }
        }
    }

    // Assert Invariant #2: before writing [write_start, write_end), no page in
    // [write_start / page_tokens .. (write_end - 1) / page_tokens] is in_radix or shared.
    void assert_writable_pages_exclusive(const SequenceKVState& slot, uint32_t write_start, uint32_t write_end) const {
        if (write_start >= write_end) return;
        const uint32_t first_idx = write_start / geom.page_tokens;
        const uint32_t last_idx  = (write_end - 1u) / geom.page_tokens;
        for (uint32_t idx = first_idx; idx <= last_idx; ++idx) {
            TEST_ASSERT(idx < slot.full_page_ids.size(), "writable page index in bounds");
            const int32_t pid = slot.full_page_ids[idx];
            TEST_ASSERT(pid >= 0, "writable pid valid");
            TEST_ASSERT(radix_pid_to_hash.count(pid) == 0,
                        "Invariant 2: writable page MUST NOT be in_radix");
            uint32_t refs = 0;
            for (const auto& [sid, st] : live_slots) {
                (void)sid;
                for (int32_t other_pid : st.slot->full_page_ids) {
                    if (other_pid == pid) refs += 1;
                }
            }
            TEST_ASSERT(refs == 1, "Invariant 2: writable page MUST have ref_count == 1 (exclusive)");
        }
    }

    void record_capture(LiveSlotTruth& st, const std::vector<int32_t>& tokens, uint32_t prompt_len) {
        const uint32_t pt = geom.page_tokens;
        uint32_t full_pages = prompt_len / pt;
        if (st.slot->full_page_ids.size() < full_pages) {
            full_pages = static_cast<uint32_t>(st.slot->full_page_ids.size());
        }

        const bool skip_redundant_tail =
            (st.snapshot_len > 0 && prompt_len >= st.snapshot_len &&
             (prompt_len - st.snapshot_len) < codec.min_pass_rows());
        const uint32_t gran = std::max<uint32_t>(1u, codec.resume_granularity());
        const bool on_grid = ((prompt_len / gran) * gran) == prompt_len;
        if (!skip_redundant_tail && on_grid) {
            st.snapshot_len = prompt_len;
            const Hash256 eh = compute_leaf_tail_hash(tokens.data(), prompt_len, build_fp);
            snapshots_by_hash[eh] = st.mock->ring;
        }

        if (full_pages == 0) return;

        bool all_already_in_radix = true;
        for (uint32_t i = 0; i < full_pages; ++i) {
            const int32_t pid = st.slot->full_page_ids[i];
            if (pid < 0 || radix_pid_to_hash.count(pid) == 0) {
                all_already_in_radix = false;
                break;
            }
        }
        if (all_already_in_radix) return;

        Hash256 parent_hash{};
        for (uint32_t i = 0; i < full_pages; ++i) {
            const int32_t* blk = tokens.data() + static_cast<size_t>(i) * pt;
            const Hash256 ph = compute_page_hash(parent_hash, blk, pt, build_fp);
            parent_hash = ph;
            const int32_t pid = st.slot->full_page_ids[i];
            if (pid < 0 || radix_pid_to_hash.count(pid) != 0) continue;
            if (radix_by_hash.count(ph) != 0) continue;

            RadixPageTruth rpt{};
            rpt.pid = pid;
            rpt.hash = ph;
            rpt.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(i + 1u) * pt);
            radix_by_hash.emplace(ph, std::move(rpt));
            radix_pid_to_hash.emplace(pid, ph);
        }
    }

    // Assert Invariant #1 (pages_used exactness) and Invariant #3 (0-bit exact KV contents)
    // across every live slot and every live RAM radix page.
    void verify_all(const KVCacheManager& mgr) const {
        std::unordered_set<int32_t> live_pids;
        for (const auto& [sid, st] : live_slots) {
            (void)sid;
            const uint32_t expected_pages = (st.tokens.size() == 0)
                ? 0u
                : static_cast<uint32_t>((st.tokens.size() + geom.page_tokens - 1u) / geom.page_tokens);
            TEST_ASSERT(st.slot->seq_len == st.tokens.size(), "slot seq_len matches ground truth");
            TEST_ASSERT(st.slot->full_page_ids.size() >= expected_pages, "slot page count covers ground truth");
            for (int32_t pid : st.slot->full_page_ids) {
                TEST_ASSERT(pid >= 0, "live slot pid valid");
                live_pids.insert(pid);
            }
            verify_kv_tokens_exact(mgr, st.slot->full_page_ids, geom, layout,
                                   st.tokens, static_cast<uint32_t>(st.tokens.size()),
                                   "Invariant 3: live slot KV 0-bit identical to ground truth");
        }

        for (const auto& [h, rpt] : radix_by_hash) {
            (void)h;
            live_pids.insert(rpt.pid);
            const uint32_t n_pages = static_cast<uint32_t>(rpt.tokens.size() / geom.page_tokens);
            // Verify only the final page of `rpt.tokens` stored at `rpt.pid`.
            const uint32_t start_tok = (n_pages - 1u) * geom.page_tokens;
            const std::vector<uint64_t> sigs = compute_prefix_sigs(rpt.tokens);
            const uint32_t pt = geom.page_tokens;
            const uint32_t hk = geom.spec.num_kv_heads;
            const uint64_t tok_bytes = static_cast<uint64_t>(geom.spec.head_dim) * 2ULL;
            const uint64_t head_stride_bytes = static_cast<uint64_t>(pt) * tok_bytes;
            const uint32_t ratio = geom.spec.index_compress_ratio;
            const uint64_t qsa_row_bytes = static_cast<uint64_t>(geom.spec.index_key_dim) * 2ULL;
            SequenceKVState dummy{};
            for (uint32_t l = 0; l < geom.spec.num_full_layers; ++l) {
                FullLayerKVViews v = get_full_layer_kv_views(mgr, dummy, l);
                const auto* k_base = static_cast<const uint8_t*>(v.kv_cache_k.host_ptr);
                const auto* v_base = static_cast<const uint8_t*>(v.kv_cache_v.host_ptr);
                const auto* qsa_base = v.index_keys.valid() ? static_cast<const uint8_t*>(v.index_keys.host_ptr) : nullptr;
                const uint64_t k_page_off = static_cast<uint64_t>(rpt.pid) * layout.plane_page_bytes[kPlaneK];
                const uint64_t v_page_off = static_cast<uint64_t>(rpt.pid) * layout.plane_page_bytes[kPlaneV];
                for (uint32_t t = 0; t < pt; ++t) {
                    const uint32_t pos = start_tok + t;
                    for (uint32_t h_idx = 0; h_idx < hk; ++h_idx) {
                        const uint64_t elem_off = static_cast<uint64_t>(h_idx) * head_stride_bytes + static_cast<uint64_t>(t) * tok_bytes;
                        uint64_t got_k = 0, got_v = 0;
                        std::memcpy(&got_k, k_base + k_page_off + elem_off, sizeof(got_k));
                        std::memcpy(&got_v, v_base + v_page_off + elem_off, sizeof(got_v));
                        TEST_ASSERT(got_k == expected_kv_word(sigs[pos], l, h_idx, false),
                                    "Invariant 3: radix page K 0-bit identical");
                        TEST_ASSERT(got_v == expected_kv_word(sigs[pos], l, h_idx, true),
                                    "Invariant 3: radix page V 0-bit identical");
                    }
                    if (qsa_base != nullptr && ratio > 0 && ((pos + 1u) % ratio) == 0u) {
                        const uint32_t g_in_page = t / ratio;
                        const uint64_t qsa_page_off = static_cast<uint64_t>(rpt.pid) * layout.plane_page_bytes[kPlaneIndex];
                        uint64_t got_qsa = 0;
                        std::memcpy(&got_qsa, qsa_base + qsa_page_off + static_cast<uint64_t>(g_in_page) * qsa_row_bytes,
                                    sizeof(got_qsa));
                        TEST_ASSERT(got_qsa == expected_qsa_word(sigs[pos], l, pos / ratio),
                                    "Invariant 3: radix page QSA 0-bit identical");
                    }
                }
            }
        }

        TEST_ASSERT(mgr.pages_used() == live_pids.size(),
                    "Invariant 1: pages_used() MUST equal exact live unique physical page count");
        TEST_ASSERT(mgr.pages_used() <= mgr.pages_total(), "pages_used() <= pages_total()");
    }
};

std::vector<int32_t> build_random_prompt(SplitMix64& rng,
                                         const std::vector<std::vector<int32_t>>& corpus,
                                         uint32_t page_tokens,
                                         uint32_t max_len,
                                         bool is_qwen4) {
    const uint32_t min_len = is_qwen4 ? 65u : 20u;
    const uint32_t target_len = rng.range(min_len, max_len);
    std::vector<int32_t> out;
    out.reserve(target_len);

    if (!corpus.empty() && rng.uniform(4) != 0) {
        const auto& base = corpus[rng.uniform(static_cast<uint32_t>(corpus.size()))];
        uint32_t prefix_len = 0;
        const uint32_t kind = rng.uniform(4);
        if (kind == 0) {
            // Full or near-full reuse (triggers Inkling backoff or Qwen4 grid match).
            prefix_len = static_cast<uint32_t>(base.size());
        } else if (kind == 1) {
            // Mid-page cut (forces COW of in_radix tail page on resume or truncate).
            prefix_len = rng.range(1u, static_cast<uint32_t>(base.size()));
            if (is_qwen4 && prefix_len >= 64u) {
                prefix_len = (prefix_len / 64u) * 64u + rng.range(1u, 15u);
            }
        } else if (kind == 2) {
            // Page-aligned or 64-grid cut.
            const uint32_t grid = is_qwen4 ? 64u : page_tokens;
            const uint32_t max_g = static_cast<uint32_t>(base.size()) / grid;
            prefix_len = (max_g > 0) ? rng.range(1u, max_g) * grid : static_cast<uint32_t>(base.size());
        } else {
            prefix_len = static_cast<uint32_t>(base.size()) / 2u;
        }
        prefix_len = std::min<uint32_t>(prefix_len, target_len);
        prefix_len = std::min<uint32_t>(prefix_len, static_cast<uint32_t>(base.size()));
        out.insert(out.end(), base.begin(), base.begin() + prefix_len);
    }

    while (out.size() < target_len) {
        int32_t tok = static_cast<int32_t>(1000u + rng.uniform(50000u));
        if (!is_qwen4 && rng.uniform(32) == 0) {
            tok = kBoundaryTok;
        }
        out.push_back(tok);
    }
    return out;
}

} // namespace proptest

void test_kv_cache_proptest() {
    constexpr uint32_t kNumTraces   = 300;
    constexpr uint32_t kStepsPerTr  = 32;
    std::printf("[TEST 12] Running %u randomized SplitMix64 KV cache property traces (%u steps each)...\n",
                kNumTraces, kStepsPerTr);

    TestMetalDevice dev;
    TestMetalCommandStream stream;
    proptest::SplitMix64 rng(0xD1A30CACE1234567ULL);
    uint64_t total_steps = 0;

    for (uint32_t tr = 0; tr < kNumTraces; ++tr) {
        const bool is_qwen4 = (tr % 2u) == 1u;
        const bool qsa = is_qwen4 && ((tr % 4u) == 1u);
        const uint32_t num_pages = rng.range(4u, 8u);
        const uint32_t page_tokens = is_qwen4 ? ((tr % 4u == 3u) ? 64u : 128u) : 64u;
        const uint32_t max_len = num_pages * page_tokens;

        KVGeometrySpec spec = is_qwen4 ? qwen4_spec(qsa, false) : inkling2_spec();
        KVPoolGeometry geom = make_geom(spec, KVDtype::BF16, page_tokens);
        KVPlaneLayout layout = KVPlaneLayout::from(geom);
        proptest::ProptestCodec codec(
            is_qwen4 ? ModelFamily::Qwen4 : ModelFamily::Inkling2,
            is_qwen4 ? 64u : 1u,
            is_qwen4 ? 0u : kRingMargin,
            is_qwen4 ? 0u : 17u,
            geom, layout);

        EngineConfig cfg{};
        cfg.max_num_seqs          = 3; // < 4 so capture_prompt_snapshot never hits high_concurrency_burst skip
        cfg.max_model_len         = max_len;
        cfg.kv_page_tokens        = page_tokens;
        cfg.ram_cache_max_bytes   = static_cast<uint64_t>(num_pages) * geom.page_bytes;
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = true;

        const Hash256 fp = blake3_hash(&tr, sizeof(tr));
        std::unique_ptr<KVCacheManager> mgr;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, fp, &mgr).ok(), "proptest create mgr");
        codec.set_manager(mgr.get());
        TEST_ASSERT(mgr->pages_total() == num_pages, "proptest tight pool size");

        std::vector<std::unique_ptr<MockSlotState>> mock_owners;
        proptest::ReferenceModel ref{geom, layout, fp, codec, {}, {}, {}, {}};
        std::vector<std::vector<int32_t>> corpus;
        uint32_t next_seq_id = 1;

        for (uint32_t step = 0; step < kStepsPerTr; ++step) {
            ++total_steps;
            const uint32_t op = rng.uniform(10);

            if (ref.live_slots.empty() || (ref.live_slots.size() < cfg.max_num_seqs && op < 4u)) {
                // Acquire + lookup_and_restore + optional ensure_capacity/write + optional capture
                const uint32_t sid = next_seq_id++;
                SequenceKVState* slot = nullptr;
                TEST_ASSERT(mgr->acquire_slot(sid, &slot).ok(), "acquire_slot");
                MockSlotState* mst = bind_state(slot, mock_owners, 4 * kKiB);
                for (size_t i = 0; i < mst->ring.size(); ++i) {
                    mst->ring[i] = static_cast<uint8_t>((sid * 17u + i * 31u + tr) & 0xFFu);
                }

                std::vector<int32_t> prompt = proptest::build_random_prompt(rng, corpus, page_tokens, max_len, is_qwen4);
                PrefixMatch pm{};
                const Status lkup_st = mgr->lookup_and_restore(*slot, stream, prompt.data(),
                                                               static_cast<uint32_t>(prompt.size()), &pm);
                if (lkup_st.code == ErrorCode::OutOfMemory) {
                    // Pool exhausted during partial-page COW inside lookup_and_restore; release cleanly.
                    mgr->release_slot(sid);
                    ref.verify_all(*mgr);
                    continue;
                }
                TEST_ASSERT(lkup_st.ok(), "lookup_and_restore ok");

                proptest::LiveSlotTruth st{};
                st.seq_id = sid;
                st.slot   = slot;
                st.mock   = mst;

                if (pm.matched_tokens > 0) {
                    // Sync any COW eviction from lookup_and_restore's internal ensure_capacity.
                    Hash256 parent_hash{};
                    for (size_t i = 0; i < slot->full_page_ids.size(); ++i) {
                        if ((i + 1u) * page_tokens > prompt.size()) {
                            ref.evict_pid_if_in_radix(slot->full_page_ids[i]);
                            continue;
                        }
                        const Hash256 ph = compute_page_hash(parent_hash, prompt.data() + i * page_tokens, page_tokens, fp);
                        parent_hash = ph;
                        auto it = ref.radix_by_hash.find(ph);
                        if (it == ref.radix_by_hash.end() || it->second.pid != slot->full_page_ids[i]) {
                            ref.evict_pid_if_in_radix(slot->full_page_ids[i]);
                        }
                    }
                    st.tokens.assign(prompt.begin(), prompt.begin() + pm.matched_tokens);
                    st.snapshot_len = pm.snapshot_len;
                    if (pm.has_leaf_snapshot) {
                        const Hash256 eh = compute_leaf_tail_hash(prompt.data(), pm.snapshot_len, fp);
                        auto sit = ref.snapshots_by_hash.find(eh);
                        if (sit != ref.snapshots_by_hash.end()) {
                            TEST_ASSERT(mst->ring == sit->second, "restored ring matches captured snapshot");
                        }
                    }
                    ref.live_slots.emplace(sid, st);
                    ref.verify_all(*mgr);
                } else {
                    ref.live_slots.emplace(sid, st);
                }

                // Extend from matched_tokens to target_len (or partial prefix)
                auto& live_st = ref.live_slots.at(sid);
                const uint32_t cur_len = slot->seq_len;
                uint32_t target_len = static_cast<uint32_t>(prompt.size());
                if (cur_len < target_len && rng.uniform(3) == 0) {
                    target_len = rng.range(cur_len + 1u, target_len);
                }
                if (target_len > cur_len) {
                    const std::vector<int32_t> old_pages = slot->full_page_ids;
                    const Status cap_st = mgr->ensure_capacity(*slot, target_len);
                    ref.sync_after_ensure_capacity(*slot, old_pages);
                    if (cap_st.ok()) {
                        ref.assert_writable_pages_exclusive(*slot, cur_len, target_len);
                        proptest::write_kv_range(*mgr, *slot, geom, layout, prompt, cur_len, target_len);
                        slot->seq_len = target_len;
                        live_st.tokens.assign(prompt.begin(), prompt.begin() + target_len);
                        if (rng.uniform(2) == 0) {
                            TEST_ASSERT(mgr->capture_prompt_snapshot(*slot, stream, live_st.tokens.data(), target_len).ok(),
                                        "capture_prompt_snapshot");
                            ref.record_capture(live_st, live_st.tokens, target_len);
                        }
                        if (corpus.size() < 12) {
                            corpus.push_back(live_st.tokens);
                        } else if (rng.uniform(3) == 0) {
                            corpus[rng.uniform(static_cast<uint32_t>(corpus.size()))] = live_st.tokens;
                        }
                    } else {
                        mgr->release_slot(sid);
                        ref.live_slots.erase(sid);
                    }
                }
            } else if (op < 6u) {
                // Extend an existing live slot (either direct ensure_capacity or open_verify + commit/abort)
                auto it = ref.live_slots.begin();
                std::advance(it, rng.uniform(static_cast<uint32_t>(ref.live_slots.size())));
                auto& live_st = it->second;
                SequenceKVState* slot = live_st.slot;
                const uint32_t cur_len = slot->seq_len;
                if (cur_len < max_len) {
                    const bool use_open_verify = (rng.uniform(3) == 0);
                    const uint32_t max_delta = std::min<uint32_t>(
                        use_open_verify ? kRingMargin : (page_tokens + 16u), max_len - cur_len);
                    const uint32_t delta = rng.range(1u, max_delta);
                    const uint32_t target_len = cur_len + delta;

                    std::vector<int32_t> new_tokens = live_st.tokens;
                    for (uint32_t i = 0; i < delta; ++i) {
                        int32_t tok = static_cast<int32_t>(2000u + rng.uniform(50000u));
                        if (!is_qwen4 && rng.uniform(24) == 0) tok = kBoundaryTok;
                        new_tokens.push_back(tok);
                    }

                    const std::vector<int32_t> old_pages = slot->full_page_ids;
                    const Status st = use_open_verify
                        ? mgr->open_verify(*slot, delta)
                        : mgr->ensure_capacity(*slot, target_len);
                    ref.sync_after_ensure_capacity(*slot, old_pages);

                    if (st.ok()) {
                        ref.assert_writable_pages_exclusive(*slot, cur_len, target_len);
                        proptest::write_kv_range(*mgr, *slot, geom, layout, new_tokens, cur_len, target_len);
                        if (use_open_verify) {
                            const uint32_t accept = rng.range(0u, delta);
                            if (accept > 0) {
                                mgr->commit_open(*slot, accept);
                                live_st.tokens.assign(new_tokens.begin(), new_tokens.begin() + cur_len + accept);
                            } else if (cur_len > 0) {
                                mgr->truncate(*slot, cur_len - 1u);
                                live_st.tokens.resize(cur_len - 1u);
                            } else {
                                mgr->commit_open(*slot, 1u);
                                live_st.tokens.assign(new_tokens.begin(), new_tokens.begin() + 1u);
                            }
                        } else {
                            slot->seq_len = target_len;
                            live_st.tokens = std::move(new_tokens);
                        }
                    } else {
                        const uint32_t sid = live_st.seq_id;
                        mgr->release_slot(sid);
                        ref.live_slots.erase(sid);
                    }
                }
            } else if (op < 8u) {
                // Truncate a live slot (including mid-in_radix-page truncation) and optionally rewrite
                auto it = ref.live_slots.begin();
                std::advance(it, rng.uniform(static_cast<uint32_t>(ref.live_slots.size())));
                auto& live_st = it->second;
                SequenceKVState* slot = live_st.slot;
                if (slot->seq_len > 0) {
                    const uint32_t new_len = rng.range(0u, slot->seq_len - 1u);
                    mgr->truncate(*slot, new_len);
                    live_st.tokens.resize(new_len);
                    // Immediately test COW after truncating inside an in_radix page
                    if (new_len < max_len && rng.uniform(2) == 0) {
                        const uint32_t delta = rng.range(1u, std::min<uint32_t>(page_tokens, max_len - new_len));
                        const uint32_t target_len = new_len + delta;
                        std::vector<int32_t> new_tokens = live_st.tokens;
                        for (uint32_t i = 0; i < delta; ++i) {
                            new_tokens.push_back(static_cast<int32_t>(70000u + rng.uniform(30000u)));
                        }
                        const std::vector<int32_t> old_pages = slot->full_page_ids;
                        const Status cap_st = mgr->ensure_capacity(*slot, target_len);
                        ref.sync_after_ensure_capacity(*slot, old_pages);
                        if (cap_st.ok()) {
                            ref.assert_writable_pages_exclusive(*slot, new_len, target_len);
                            proptest::write_kv_range(*mgr, *slot, geom, layout, new_tokens, new_len, target_len);
                            slot->seq_len = target_len;
                            live_st.tokens = std::move(new_tokens);
                        } else {
                            const uint32_t sid = live_st.seq_id;
                            mgr->release_slot(sid);
                            ref.live_slots.erase(sid);
                        }
                    }
                }
            } else if (op == 8u) {
                // Capture prompt snapshot on a live slot
                auto it = ref.live_slots.begin();
                std::advance(it, rng.uniform(static_cast<uint32_t>(ref.live_slots.size())));
                auto& live_st = it->second;
                if (live_st.slot->seq_len > 0) {
                    const uint32_t cap_len = (rng.uniform(2) == 0)
                        ? live_st.slot->seq_len
                        : rng.range(1u, live_st.slot->seq_len);
                    // Mutate mock ring slightly before capture so snapshot content is distinct
                    live_st.mock->ring[0] ^= static_cast<uint8_t>((step + 1u) & 0xFFu);
                    TEST_ASSERT(mgr->capture_prompt_snapshot(*live_st.slot, stream,
                                                             live_st.tokens.data(), cap_len).ok(),
                                "capture_prompt_snapshot");
                    ref.record_capture(live_st, live_st.tokens, cap_len);
                }
            } else {
                // Release a random live slot
                auto it = ref.live_slots.begin();
                std::advance(it, rng.uniform(static_cast<uint32_t>(ref.live_slots.size())));
                const uint32_t sid = it->first;
                mgr->release_slot(sid);
                ref.live_slots.erase(it);
            }

            ref.verify_all(*mgr);
        }

        // Drain all remaining live slots and verify 100% of physical pages are reclaimable.
        while (!ref.live_slots.empty()) {
            const uint32_t sid = ref.live_slots.begin()->first;
            mgr->release_slot(sid);
            ref.live_slots.erase(ref.live_slots.begin());
            ref.verify_all(*mgr);
        }

        SequenceKVState* drain_slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(999999u, &drain_slot).ok(), "acquire drain slot");
        bind_state(drain_slot, mock_owners, 4 * kKiB);
        TEST_ASSERT(mgr->ensure_capacity(*drain_slot, max_len).ok(),
                    "all physical pages must be reclaimable (zero leaks/orphans)");
        TEST_ASSERT(mgr->pages_used() == num_pages, "all num_pages usable");
        mgr->release_slot(999999u);
        TEST_ASSERT(mgr->pages_used() == 0, "all physical pages returned to free list");
    }

    std::printf("  -> PASS (%u traces, %llu steps, 0 leaks, 0 COW/radix corruptions)\n",
                kNumTraces, static_cast<unsigned long long>(total_steps));
}

// ============================================================================
// Test 13: Tier-0 SuffixAutomaton cascade property test
//          (last_match_len / propose / record_outcome hysteresis / stop ids / reset)
// ============================================================================
void test_suffix_automaton_cascade() {
    constexpr uint32_t kTraces = 64, kSteps = 400, kMinN = 6, kConf = 24, kMaxCopy = 7, kCool = 16;
    constexpr int32_t  kStopA = 248046, kStopB = 248044;
    std::printf("[TEST 13] Running %u SuffixAutomaton cascade property traces (%u steps each)...\n", kTraces, kSteps);

    // Deterministic anchors.
    {
        auto sam = create_suffix_automaton(kMinN, kConf, kMaxCopy, kCool, {kStopA, kStopB});
        int32_t buf[16] = {};
        TEST_ASSERT(sam->last_match_len() == 0, "empty automaton: no match");
        std::vector<int32_t> h;
        for (int32_t i = 0; i < 40; ++i) h.push_back(100 + i);
        for (int32_t i = 0; i < 30; ++i) h.push_back(100 + i); // 30-token repeat
        sam->ingest(h.data(), h.size());
        TEST_ASSERT(sam->propose(buf, 7) == 7 && buf[0] == 130, "confident match proposes 7 continuation tokens");
        TEST_ASSERT(sam->last_match_len() == 30, "last_match_len == exact suffix match length");
        sam->reset();
        TEST_ASSERT(sam->last_match_len() == 0 && sam->propose(buf, 7) == 0, "reset clears match");

        // Stop id directly after the match => nothing proposed, match length reported as 0.
        std::vector<int32_t> s = {1, 2, 3, 4, 5, 6, kStopA, 9, 1, 2, 3, 4, 5, 6};
        sam->ingest(s.data(), s.size());
        TEST_ASSERT(sam->propose(buf, 7) == 0 && sam->last_match_len() == 0, "stop id right after match");

        // Two consecutive full rejects park a short match; last_match_len follows.
        sam->reset();
        std::vector<int32_t> m = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6};
        sam->ingest(m.data(), m.size());
        TEST_ASSERT(sam->last_match_len() == 6, "short match active");
        sam->record_outcome(3, 0);
        TEST_ASSERT(sam->last_match_len() == 6, "single reject keeps match");
        sam->record_outcome(3, 0);
        TEST_ASSERT(sam->last_match_len() == 0 && sam->propose(buf, 7) == 0, "cooldown parks drafter");
        sam->record_outcome(3, 2);
        TEST_ASSERT(sam->last_match_len() == 6, "accept clears hysteresis");
    }

    proptest::SplitMix64 rng(0x5AFF1C5A70CADE13ULL);
    for (uint32_t trace = 0; trace < kTraces; ++trace) {
        const uint32_t alphabet = rng.range(2, 12);
        auto sam = create_suffix_automaton(kMinN, kConf, kMaxCopy, kCool, {kStopA, kStopB});
        std::vector<int32_t> hist;
        auto gen = [&]() -> int32_t {
            const uint32_t r = rng.uniform(100);
            if (r < 3) return rng.uniform(2) ? kStopA : kStopB;
            if (r < 55 && hist.size() > 40) { // copy a recent token to create long matches
                const size_t back = rng.uniform(static_cast<uint32_t>(std::min<size_t>(hist.size() - 1, 30)));
                return hist[hist.size() - 1 - back];
            }
            return static_cast<int32_t>(rng.uniform(alphabet));
        };
        // Reference model of the hysteresis state machine.
        uint32_t rejects = 0, cool = 0, bonus = 0;
        for (uint32_t step = 0; step < kSteps; ++step) {
            const uint32_t op = rng.uniform(100);
            if (op < 50) {
                const uint32_t cnt = rng.range(1, 5);
                std::vector<int32_t> chunk;
                for (uint32_t i = 0; i < cnt; ++i) {
                    chunk.push_back(gen());
                    hist.push_back(chunk.back());
                }
                sam->ingest(chunk.data(), chunk.size());
            } else if (op < 90) {
                int32_t buf[16];
                std::fill(std::begin(buf), std::end(buf), -12345);
                const uint32_t max_k = rng.range(0, 8);
                const uint32_t n  = sam->propose(buf, max_k);
                const size_t   lm = sam->last_match_len();
                TEST_ASSERT(n <= max_k && n <= kMaxCopy, "propose within max_k / max_copy_k");
                TEST_ASSERT(sam->propose(buf, max_k) == n, "propose is const / idempotent");
                TEST_ASSERT(sam->last_match_len() == lm, "last_match_len stable across propose");
                // Brute-force longest earlier suffix match length.
                size_t best = 0;
                std::vector<size_t> match_len_at(hist.size(), 0);
                for (size_t e = 0; e + 1 < hist.size(); ++e) {
                    size_t l = 0;
                    while (l <= e && hist[e - l] == hist[hist.size() - 1 - l]) ++l;
                    match_len_at[e] = l;
                    best = std::max(best, l);
                }
                // The drafter may pick any earlier occurrence of the longest suffix (tie-break is
                // implementation-defined): some maximal occurrence must continue with the draft.
                bool draft_ok = (n == 0);
                for (size_t e = 0; e + 1 < hist.size() && !draft_ok; ++e) {
                    if (best == 0 || match_len_at[e] != best || e + n >= hist.size()) continue;
                    draft_ok = std::equal(buf, buf + n, hist.begin() + static_cast<std::ptrdiff_t>(e + 1));
                }
                TEST_ASSERT(draft_ok, "draft equals continuation of a longest earlier match");
                for (uint32_t i = 0; i < n; ++i) {
                    TEST_ASSERT(buf[i] != kStopA && buf[i] != kStopB, "never propose a stop id");
                }
                if (n > 0) TEST_ASSERT(lm > 0, "n > 0 requires last_match_len > 0");
                if (lm > 0) {
                    TEST_ASSERT(lm == best, "last_match_len == brute-force longest suffix match");
                    TEST_ASSERT(lm >= kMinN + bonus, "active match respects raised minimum");
                    TEST_ASSERT(!(cool > 0 && lm < kConf), "no short match active during cooldown");
                }
                if (best < kMinN) TEST_ASSERT(n == 0 && lm == 0, "match below min_ngram never proposes");
                if (cool > 0 && best < kConf) TEST_ASSERT(n == 0 && lm == 0, "cooldown parks short matches");
            } else if (op < 97) {
                const uint32_t proposed = rng.uniform(3) == 0 ? 0u : rng.range(1, 7);
                const uint32_t accepted = (proposed == 0 || rng.uniform(2)) ? 0u : rng.range(1, proposed);
                sam->record_outcome(proposed, accepted);
                if (proposed == 0) {
                    if (cool > 0) --cool;
                } else if (accepted == 0) {
                    if (++rejects >= 2) {
                        cool  = kCool;
                        bonus = std::min<uint32_t>(bonus + 2u, 6u);
                    }
                } else {
                    rejects = 0;
                    cool    = 0;
                    bonus   = 0;
                }
            } else if (rng.uniform(3) == 0) {
                sam->reset();
                hist.clear();
                rejects = cool = bonus = 0;
                int32_t buf[8];
                TEST_ASSERT(sam->last_match_len() == 0 && sam->propose(buf, 7) == 0, "reset invariance");
            }
        }
        // Reset invariance: a reused slot behaves exactly like a fresh one.
        sam->reset();
        auto fresh = create_suffix_automaton(kMinN, kConf, kMaxCopy, kCool, {kStopA, kStopB});
        std::vector<int32_t> probe;
        for (int i = 0; i < 80; ++i) probe.push_back(static_cast<int32_t>(rng.uniform(4)));
        sam->ingest(probe.data(), probe.size());
        fresh->ingest(probe.data(), probe.size());
        int32_t b1[8], b2[8];
        const uint32_t n1 = sam->propose(b1, 7), n2 = fresh->propose(b2, 7);
        TEST_ASSERT(n1 == n2 && std::equal(b1, b1 + n1, b2) && sam->last_match_len() == fresh->last_match_len(),
                    "reused slot == fresh slot after reset()");
    }
    std::printf("  -> PASS (%u traces)\n", kTraces);
}

// ============================================================================
// 14-18. Global KV page pool accounting & concurrency property tests
//        (backported from stator 88f993a & 45fad99: pages_used double-count,
//         publish_radix_page_locked colliding prefixes, async SSD ownership)
// ============================================================================
namespace pool_prop {

constexpr uint32_t kPoolPageTokens = 64;

struct Rng {
    uint64_t s = 0x5EED123456789ABCULL;
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    uint32_t uniform_u32(uint32_t lo, uint32_t hi) noexcept {
        return lo + static_cast<uint32_t>(next() % (static_cast<uint64_t>(hi - lo) + 1ULL));
    }
};

std::unique_ptr<KVCacheManager> make_pool_mgr(TestMetalDevice& dev, uint32_t pool_pages,
                                              const std::string& ssd_dir = std::string(),
                                              uint64_t ssd_max_bytes = 64ULL * 1024 * 1024) {
    KVGeometrySpec gs{};
    gs.num_full_layers = 1;
    gs.num_kv_heads    = 2;
    gs.head_dim        = 32;
    KVPoolGeometry geom{};
    if (!KVPoolGeometry::compute(gs, KVDtype::BF16, kPoolPageTokens, &geom).ok()) return nullptr;

    EngineConfig cfg{};
    cfg.max_num_seqs          = 4;
    cfg.max_model_len         = kPoolPageTokens * pool_pages;
    cfg.kv_page_tokens        = kPoolPageTokens;
    cfg.ram_cache_max_bytes   = geom.page_bytes * pool_pages;
    cfg.kv_dtype              = KVDtype::BF16;
    cfg.enable_prefix_cache   = true;
    cfg.enable_ring_snapshots = false;
    cfg.ssd_cache_dir         = ssd_dir;
    cfg.ssd_cache_max_bytes   = ssd_max_bytes;
    cfg.ssd_io_threads        = 4;
    std::unique_ptr<KVCacheManager> mgr;
    if (!KVCacheManager::create(dev, cfg, geom, nullptr, blake3_hash("prop-kv-pool", 12), &mgr).ok()) return nullptr;
    return mgr;
}

std::vector<int32_t> pool_prompt(uint32_t id, uint32_t pages) {
    std::vector<int32_t> toks(pages * kPoolPageTokens + 1u);
    for (uint32_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(id * 100000u + i);
    return toks;
}

Status prefill_cold(KVCacheManager& mgr, TestMetalCommandStream& stream, SequenceKVState& slot,
                    const std::vector<int32_t>& toks) {
    const uint32_t len = static_cast<uint32_t>(toks.size());
    Status st = mgr.ensure_capacity(slot, len);
    if (!st.ok()) return st;
    slot.seq_len = len;
    return mgr.capture_prompt_snapshot(slot, stream, toks.data(), len);
}

bool pool_consistent(const KVCacheManager& mgr) {
    const KVPoolPageStats s = kv_pool_page_stats(mgr);
    const bool ok = s.pages_used <= s.total_pages && s.pages_used + s.free_pages == s.total_pages &&
                    s.live_pages == s.pages_used && s.radix_pages == s.radix_tree_ram_pages;
    if (!ok) {
        std::fprintf(stderr, "  pool: total=%u free=%u used=%u radix=%u referenced=%u live=%u tree=%u\n",
                     s.total_pages, s.free_pages, s.pages_used, s.radix_pages, s.referenced_pages, s.live_pages,
                     s.radix_tree_ram_pages);
    }
    return ok;
}

bool pool_idle_consistent(const KVCacheManager& mgr) {
    const KVPoolPageStats s = kv_pool_page_stats(mgr);
    return pool_consistent(mgr) && s.referenced_pages == 0u && s.pages_used == s.radix_pages &&
           s.free_pages + s.radix_pages == s.total_pages;
}

bool pool_fully_allocatable(KVCacheManager& mgr) {
    SequenceKVState* slot = nullptr;
    if (!mgr.acquire_slot(999999u, &slot).ok()) return false;
    const Status st = mgr.ensure_capacity(*slot, mgr.pages_total() * kPoolPageTokens);
    const bool ok = st.ok() && mgr.pages_used() == mgr.pages_total() && pool_consistent(mgr);
    mgr.release_slot(999999u);
    return ok;
}

} // namespace pool_prop

void test_kv_pool_eviction_accounting() {
    std::printf("[TEST 14] KV pool pages_used <= total_pages under heavy eviction churn...\n");
    pool_prop::Rng rng{0xA11CE001ULL};
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    auto mgr = pool_prop::make_pool_mgr(dev, 6);
    TEST_ASSERT(mgr != nullptr, "create mgr");

    for (uint32_t round = 0; round < 500; ++round) {
        SequenceKVState* slot = nullptr;
        TEST_ASSERT(mgr->acquire_slot(round + 1u, &slot).ok(), "acquire_slot");
        const std::vector<int32_t> toks = pool_prop::pool_prompt(round + 1u, rng.uniform_u32(1, 4));
        TEST_ASSERT(pool_prop::prefill_cold(*mgr, stream, *slot, toks).ok(), "unique prefill must always fit");
        TEST_ASSERT(mgr->pages_used() <= mgr->pages_total(), "pages_used <= total_pages while held");
        TEST_ASSERT(pool_prop::pool_consistent(*mgr), "pool accounting while held");
        mgr->release_slot(round + 1u);
        TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "idle pool accounting after release");
    }
    TEST_ASSERT(pool_prop::pool_fully_allocatable(*mgr), "whole pool allocatable after churn");
    std::printf("  -> PASS (500 eviction rounds)\n");
}

void test_kv_pool_colliding_prefix() {
    std::printf("[TEST 15] KV pool colliding prefix inserts never orphan pages or exhaust the pool...\n");
    pool_prop::Rng rng{0xB0B00002ULL};
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    auto mgr = pool_prop::make_pool_mgr(dev, 12);
    TEST_ASSERT(mgr != nullptr, "create mgr");

    for (uint32_t round = 0; round < 200; ++round) {
        const std::vector<int32_t> toks = pool_prop::pool_prompt(1u + rng.uniform_u32(0, 1), 2);
        SequenceKVState* a = nullptr;
        SequenceKVState* b = nullptr;
        TEST_ASSERT(mgr->acquire_slot(1, &a).ok() && mgr->acquire_slot(2, &b).ok(), "acquire a, b");
        TEST_ASSERT(pool_prop::prefill_cold(*mgr, stream, *a, toks).ok(), "prefill a");
        TEST_ASSERT(pool_prop::prefill_cold(*mgr, stream, *b, toks).ok(), "prefill b");
        const uint32_t len = static_cast<uint32_t>(toks.size());
        TEST_ASSERT(mgr->capture_prompt_snapshot(*a, stream, toks.data(), len).ok(), "recapture a");
        TEST_ASSERT(mgr->capture_prompt_snapshot(*b, stream, toks.data(), len).ok(), "recapture b");
        TEST_ASSERT(pool_prop::pool_consistent(*mgr), "accounting with both holders live");

        const uint32_t first = 1u + rng.uniform_u32(0, 1);
        mgr->release_slot(first);
        TEST_ASSERT(pool_prop::pool_consistent(*mgr), "accounting with one holder released");
        mgr->release_slot(3u - first);
        TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "idle pool accounting after colliding inserts");
    }
    TEST_ASSERT(pool_prop::pool_fully_allocatable(*mgr), "whole pool allocatable after colliding inserts");

    auto fresh = pool_prop::make_pool_mgr(dev, 8);
    TEST_ASSERT(fresh != nullptr, "create mgr");
    const std::vector<int32_t> toks = pool_prop::pool_prompt(7, 1);
    SequenceKVState* a = nullptr;
    SequenceKVState* b = nullptr;
    TEST_ASSERT(fresh->acquire_slot(1, &a).ok() && fresh->acquire_slot(2, &b).ok(), "acquire a, b");
    TEST_ASSERT(pool_prop::prefill_cold(*fresh, stream, *a, toks).ok() &&
                pool_prop::prefill_cold(*fresh, stream, *b, toks).ok(), "prefill");
    const int32_t canonical = a->full_page_ids[0];
    TEST_ASSERT(b->full_page_ids[0] != canonical, "live duplicate is never stolen from its holder");
    fresh->release_slot(1);
    fresh->release_slot(2);
    SequenceKVState* c = nullptr;
    TEST_ASSERT(fresh->acquire_slot(3, &c).ok(), "acquire c");
    PrefixMatch m{};
    TEST_ASSERT(fresh->lookup_and_restore(*c, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m).ok(),
                "restore c");
    TEST_ASSERT(m.from_ram && !c->full_page_ids.empty() && c->full_page_ids[0] == canonical, "canonical page hit");
    fresh->release_slot(3);
    TEST_ASSERT(pool_prop::pool_idle_consistent(*fresh), "idle pool accounting");
    std::printf("  -> PASS (200 colliding rounds on a 12-page pool)\n");
}

void test_kv_pool_randomized_churn() {
    std::printf("[TEST 16] KV pool randomized multi-slot churn (shared/unique prefixes, truncate, COW)...\n");
    pool_prop::Rng rng{0xCAFEF00DULL};
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    for (uint32_t trial = 0; trial < 20; ++trial) {
        auto mgr = pool_prop::make_pool_mgr(dev, rng.uniform_u32(6, 16));
        TEST_ASSERT(mgr != nullptr, "create mgr");
        SequenceKVState* slots[4] = {};
        std::vector<int32_t> prompts[4];
        uint32_t next_unique = 1000;

        for (uint32_t step = 0; step < 400; ++step) {
            const uint32_t i = rng.uniform_u32(0, 3);
            bool drop = false;
            if (slots[i] == nullptr) {
                TEST_ASSERT(mgr->acquire_slot(i + 1u, &slots[i]).ok(), "acquire_slot");
                const uint32_t id = rng.uniform_u32(0, 2) == 0 ? next_unique++ : rng.uniform_u32(1, 3);
                prompts[i] = pool_prop::pool_prompt(id, rng.uniform_u32(1, 3));
                const uint32_t len = static_cast<uint32_t>(prompts[i].size());
                Status st = Status::Ok();
                if (rng.uniform_u32(0, 1) == 0) {
                    PrefixMatch m{};
                    st = mgr->lookup_and_restore(*slots[i], stream, prompts[i].data(), len, &m);
                }
                if (st.ok()) st = pool_prop::prefill_cold(*mgr, stream, *slots[i], prompts[i]);
                TEST_ASSERT(st.ok() || st.code == ErrorCode::OutOfMemory, "prefill status");
                drop = !st.ok();
            } else {
                const uint32_t action = rng.uniform_u32(0, 3);
                const uint32_t len = static_cast<uint32_t>(prompts[i].size());
                if (action == 0) {
                    if (slots[i]->seq_len >= len) {
                        TEST_ASSERT(mgr->capture_prompt_snapshot(*slots[i], stream, prompts[i].data(), len).ok(),
                                    "recapture");
                    }
                } else if (action == 1) {
                    mgr->truncate(*slots[i], rng.uniform_u32(0, slots[i]->seq_len));
                } else if (action == 2) {
                    const Status st = mgr->ensure_capacity(*slots[i], slots[i]->seq_len + 1u);
                    TEST_ASSERT(st.ok() || st.code == ErrorCode::OutOfMemory ||
                                st.code == ErrorCode::ContextOverflow, "grow status");
                } else {
                    drop = true;
                }
            }
            if (drop) {
                mgr->release_slot(i + 1u);
                slots[i] = nullptr;
            }
            TEST_ASSERT(pool_prop::pool_consistent(*mgr), "pool accounting after every operation");
        }
        for (uint32_t i = 0; i < 4; ++i) mgr->release_slot(i + 1u);
        TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "idle pool accounting");
        TEST_ASSERT(pool_prop::pool_fully_allocatable(*mgr), "no pages lost");
    }
    std::printf("  -> PASS (20 trials x 400 ops)\n");
}

void test_kv_pool_concurrent_ssd_restore(const std::string& ssd_base) {
    std::printf("[TEST 17] KV pool concurrent SSD restores of one prefix do not orphan pages...\n");
    const std::string dir = ssd_base + "_prop_kv_pool_ssd";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    const std::vector<int32_t> toks = pool_prop::pool_prompt(42, 4);
    const uint32_t len = static_cast<uint32_t>(toks.size());
    {
        auto writer = pool_prop::make_pool_mgr(dev, 12, dir);
        TEST_ASSERT(writer != nullptr, "create writer");
        SequenceKVState* s = nullptr;
        TEST_ASSERT(writer->acquire_slot(1, &s).ok(), "acquire writer slot");
        TEST_ASSERT(pool_prop::prefill_cold(*writer, stream, *s, toks).ok(), "seed SSD");
        writer->release_slot(1);
        flush_kv_cache_async_writes(*writer);
        TEST_ASSERT(pool_prop::pool_idle_consistent(*writer), "idle after SSD writeback");
    }
    uint32_t double_cold = 0;
    for (uint32_t iter = 0; iter < 64; ++iter) {
        auto mgr = pool_prop::make_pool_mgr(dev, 12, dir);
        TEST_ASSERT(mgr != nullptr, "create reader");
        SequenceKVState* s[2] = {};
        TEST_ASSERT(mgr->acquire_slot(1, &s[0]).ok() && mgr->acquire_slot(2, &s[1]).ok(), "acquire readers");
        std::atomic<uint32_t> ready{0};
        Status st[2];
        PrefixMatch m[2];
        auto restore = [&](uint32_t k) {
            ready.fetch_add(1);
            while (ready.load() < 2u) std::this_thread::yield();
            TestMetalCommandStream local;
            st[k] = mgr->lookup_and_restore(*s[k], local, toks.data(), len, &m[k]);
        };
        std::thread t(restore, 1u);
        restore(0u);
        t.join();
        TEST_ASSERT(st[0].ok() && st[1].ok(), "restore status");
        TEST_ASSERT(m[0].matched_tokens > 0 && m[1].matched_tokens > 0, "both restored");
        if (m[0].from_ssd && m[1].from_ssd) ++double_cold;
        mgr->release_slot(1);
        mgr->release_slot(2);
        TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "idle pool accounting after concurrent restore");
    }
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS (64 races, %u with both readers cold)\n", double_cold);
}

void test_kv_pool_concurrent_prefill_evict(const std::string& ssd_base) {
    std::printf("[TEST 18] KV pool concurrent colliding/unique prefills under eviction + SSD writeback...\n");
    const std::string dir = ssd_base + "_prop_kv_pool_concurrent_ssd";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    TestMetalDevice dev;
    auto mgr = pool_prop::make_pool_mgr(dev, 12, dir);
    TEST_ASSERT(mgr != nullptr, "create mgr");

    constexpr uint32_t kThreads = 3;
    constexpr uint32_t kIters   = 40;
    std::atomic<uint32_t> failures{0};
    std::atomic<uint32_t> ooms{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            TestMetalCommandStream local;
            for (uint32_t iter = 0; iter < kIters; ++iter) {
                const uint32_t seq_id = t * 1000u + iter + 1u;
                SequenceKVState* s = nullptr;
                if (!mgr->acquire_slot(seq_id, &s).ok()) {
                    failures.fetch_add(1);
                    return;
                }
                const uint32_t prompt_id = (iter % 2u == 0u) ? (1u + ((iter / 2u) % 2u)) : (1000u + seq_id);
                const std::vector<int32_t> toks = pool_prop::pool_prompt(prompt_id, 2);
                const Status st = pool_prop::prefill_cold(*mgr, local, *s, toks);
                if (!st.ok()) {
                    if (st.code == ErrorCode::OutOfMemory) {
                        ooms.fetch_add(1);
                    } else {
                        failures.fetch_add(1);
                    }
                }
                if (mgr->pages_used() > mgr->pages_total()) {
                    failures.fetch_add(1);
                }
                mgr->release_slot(seq_id);
            }
        });
    }
    for (auto& th : threads) th.join();
    flush_kv_cache_async_writes(*mgr);
    TEST_ASSERT(failures.load() == 0u, "zero failures / bounds violations under concurrency");
    TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "idle pool accounting after concurrent prefill/evict");
    TEST_ASSERT(pool_prop::pool_fully_allocatable(*mgr), "whole pool allocatable after concurrent prefill/evict");
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS (3 threads x 40 prefills, %u transient OOMs)\n", ooms.load());
}

// A page evicted by the SSD quota must be persisted again by a later capture (write claim released on success).
void test_ssd_evicted_page_is_repersisted(const std::string& ssd_base) {
    std::printf("[TEST 19] SSD-quota-evicted pages are re-persisted on recapture...\n");
    const std::string dir = ssd_base + "_r1_repersist";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    pool_prop::Rng rng{0x5EED0019ULL};
    constexpr uint64_t kQuota = 48ULL * 1024;  // two page files
    const std::vector<int32_t> a = pool_prop::pool_prompt(7001, 1);
    {
        auto mgr = pool_prop::make_pool_mgr(dev, 2, dir, kQuota);
        TEST_ASSERT(mgr != nullptr, "create writer");
        uint32_t seq = 0;
        auto run = [&](const std::vector<int32_t>& toks) {
            SequenceKVState* s = nullptr;
            TEST_ASSERT(mgr->acquire_slot(++seq, &s).ok(), "acquire");
            TEST_ASSERT(pool_prop::prefill_cold(*mgr, stream, *s, toks).ok(), "prefill");
            mgr->release_slot(seq);
            flush_kv_cache_async_writes(*mgr);
        };
        run(a);
        const uint32_t others = rng.uniform_u32(4, 8);
        for (uint32_t i = 0; i < others; ++i) run(pool_prop::pool_prompt(8000 + i, 1));
        run(a);
    }
    auto reader = pool_prop::make_pool_mgr(dev, 2, dir, kQuota);
    TEST_ASSERT(reader != nullptr, "create reader");
    SequenceKVState* s = nullptr;
    PrefixMatch m{};
    TEST_ASSERT(reader->acquire_slot(1, &s).ok(), "acquire reader");
    TEST_ASSERT(reader->lookup_and_restore(*s, stream, a.data(), static_cast<uint32_t>(a.size()), &m).ok(), "lookup");
    TEST_ASSERT(m.from_ssd && m.matched_tokens == pool_prop::kPoolPageTokens, "evicted page was written again");
    reader->release_slot(1);
    std::filesystem::remove_all(dir, ec);
    std::printf("  -> PASS\n");
}

// RAM pressure while a page's NVMe write is in flight must wait for the write, never evict the radix node
// out from under it (which would lose the on-SSD mark).
void test_ssd_write_outlives_ram_pressure(const std::string& ssd_base) {
    std::printf("[TEST 21] delayed async SSD write holds its radix page against RAM eviction...\n");
    pool_prop::Rng rng{0x5EED0021ULL};
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    for (uint32_t round = 0; round < 4; ++round) {
        const std::string dir = ssd_base + "_r2_inflight_" + std::to_string(round);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        const std::vector<int32_t> a = pool_prop::pool_prompt(9000u + rng.uniform_u32(0, 500), 1);
        {
            std::promise<void> gate;
            std::shared_future<void> open = gate.get_future().share();
            auto mgr = pool_prop::make_pool_mgr(dev, 4, dir);
            TEST_ASSERT(mgr != nullptr, "create writer");
            set_kv_cache_ssd_write_hook(*mgr, [open] { open.wait(); });
            SequenceKVState* s = nullptr;
            TEST_ASSERT(mgr->acquire_slot(1, &s).ok(), "acquire");
            TEST_ASSERT(pool_prop::prefill_cold(*mgr, stream, *s, a).ok(), "prefill");
            mgr->release_slot(1);

            SequenceKVState* big = nullptr;
            TEST_ASSERT(mgr->acquire_slot(2, &big).ok(), "acquire big");
            auto grow = std::async(std::launch::async, [&] {
                return mgr->ensure_capacity(*big, mgr->pages_total() * pool_prop::kPoolPageTokens);
            });
            const bool blocked = grow.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout;
            gate.set_value();
            TEST_ASSERT(blocked, "the in-flight page is not reclaimable before its write lands");
            TEST_ASSERT(grow.get().ok(), "allocation succeeds once the writers drain");
            mgr->release_slot(2);
            flush_kv_cache_async_writes(*mgr);
        }
        auto reader = pool_prop::make_pool_mgr(dev, 4, dir);
        TEST_ASSERT(reader != nullptr, "create reader");
        SequenceKVState* r = nullptr;
        PrefixMatch m{};
        TEST_ASSERT(reader->acquire_slot(1, &r).ok(), "acquire reader");
        TEST_ASSERT(reader->lookup_and_restore(*r, stream, a.data(), static_cast<uint32_t>(a.size()), &m).ok(), "lookup");
        TEST_ASSERT(m.from_ssd && m.matched_tokens == pool_prop::kPoolPageTokens, "delayed page reached the SSD");
        reader->release_slot(1);
        std::filesystem::remove_all(dir, ec);
    }
    std::printf("  -> PASS\n");
}

// A resume that fails after pages were pinned must leave the slot empty and the pool unpinned.
void test_failed_restore_rolls_back_slot() {
    std::printf("[TEST 20] Failed codec restore rolls back pins and page ids...\n");
    TestMetalDevice dev;
    TestMetalCommandStream stream;
    pool_prop::Rng rng{0x5EED0020ULL};
    for (uint32_t round = 0; round < 32; ++round) {
        const uint32_t pages = rng.uniform_u32(1, 3);
        KVGeometrySpec gs{};
        gs.num_full_layers = 1;
        gs.num_kv_heads    = 2;
        gs.head_dim        = 32;
        KVPoolGeometry geom{};
        TEST_ASSERT(KVPoolGeometry::compute(gs, KVDtype::BF16, 64, &geom).ok(), "geometry");
        EngineConfig cfg{};
        cfg.max_num_seqs          = 4;
        cfg.max_model_len         = 64 * 16;
        cfg.kv_page_tokens        = 64;
        cfg.ram_cache_max_bytes   = geom.page_bytes * 16;
        cfg.kv_dtype              = KVDtype::BF16;
        cfg.enable_prefix_cache   = true;
        cfg.enable_ring_snapshots = true;
        MockCodec codec = MockCodec::qwen4();
        std::vector<std::unique_ptr<MockSlotState>> states;
        std::unique_ptr<KVCacheManager> mgr;
        TEST_ASSERT(KVCacheManager::create(dev, cfg, geom, &codec, blake3_hash("r1-rollback", 11), &mgr).ok(), "create");
        const std::vector<int32_t> toks = pool_prop::pool_prompt(100 + round, pages);
        const uint32_t len = pages * 64;

        SequenceKVState* w = nullptr;
        TEST_ASSERT(mgr->acquire_slot(1, &w).ok(), "acquire writer");
        bind_state(w, states);
        TEST_ASSERT(mgr->ensure_capacity(*w, len).ok(), "capacity");
        w->seq_len = len;
        TEST_ASSERT(mgr->capture_prompt_snapshot(*w, stream, toks.data(), len).ok(), "capture");
        mgr->release_slot(1);

        SequenceKVState* r = nullptr;
        TEST_ASSERT(mgr->acquire_slot(2, &r).ok(), "acquire reader");
        r->family = nullptr;  // makes the codec restore fail
        PrefixMatch m{};
        TEST_ASSERT(!mgr->lookup_and_restore(*r, stream, toks.data(), static_cast<uint32_t>(toks.size()), &m).ok(),
                    "restore must fail");
        TEST_ASSERT(r->seq_len == 0 && r->snapshot_len == 0 && r->full_page_ids.empty(), "slot left empty");
        TEST_ASSERT(m.matched_tokens == 0, "no match reported");
        TEST_ASSERT(pool_prop::pool_idle_consistent(*mgr), "no leaked pins");
        mgr->release_slot(2);
    }
    std::printf("  -> PASS (32 rounds)\n");
}

} // namespace

int main() {
    std::printf("=== Dynamo v2 `src/cache` Unit & NVMe Integration Test Suite ===\n");
    std::string ssd_dir;
    if (const char* env_dir = std::getenv("DYNAMO_TEST_SSD_DIR"); env_dir && env_dir[0] != '\0') {
        ssd_dir = env_dir;
    } else {
        ssd_dir = (std::filesystem::temp_directory_path() / "dynamo_test_ssd").string();
    }

    test_blake3_vectors();
    test_wht128_and_quant();
    test_kv_quant_extreme_scale_property();
    test_geometry_table();
    test_codec_and_snapshot_helpers();
    test_open_verify_and_views();
    test_ssd_store_v2(ssd_dir);
    test_radix_tree_policies();
    test_two_tier_manager(ssd_dir);
    test_scheduler_16_streams();
    test_snapshot_slab_pool();
    test_in_radix_partial_page_cow();
    test_kv_cache_proptest();
    test_suffix_automaton_cascade();
    test_kv_pool_eviction_accounting();
    test_kv_pool_colliding_prefix();
    test_kv_pool_randomized_churn();
    test_kv_pool_concurrent_ssd_restore(ssd_dir);
    test_kv_pool_concurrent_prefill_evict(ssd_dir);
    test_ssd_evicted_page_is_repersisted(ssd_dir);
    test_failed_restore_rolls_back_slot();
    test_ssd_write_outlives_ram_pressure(ssd_dir);

    std::printf("=== ALL 20 `test_cache` SUITES PASSED CLEANLY ===\n");
    return 0;
}

// tests/test_format.cpp — `.dynamo` v1/v2 format module (`dynamo_format`) unit tests:
//   1. Frozen byte layout (static_assert sizeof/offsetof of DynamoHeader / DynamoTensorDesc / BundleInfo enums)
//   2. BLAKE3-256 official vectors + incremental equivalence, XXH64, hex encoding
//   3. decode_bundle_header: v1 compat (ignored bytes 18..19 / 344..4095), v2 identity & slab validation,
//      alignment / overlap / bounds / overflow rejection, unsupported versions
//   4. Synthetic v1 bundle load (tensor_flags forced 0) and v2 bundle load with wired + unwired slabs:
//      unwired slab is mapped from a second fd, wrapped, and NEVER added to a residency shard / warmed
//   5. Loader rejections (tensor alignment / bounds / unwired without slab / reserved flags / XXH64 / JSON)
//   6. Real v1 Inkling2 bundle header + CPU-only load + XXH64 spot checks (SKIP if not present)

#include "format/bundle_mmap.hpp"
#include "format/hash.hpp"
#include "format/json_meta.hpp"

#include <algorithm>
#include <cstddef>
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

namespace {

using namespace dynamo;

#define TEST_ASSERT(cond, msg)                                                               \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// 1. Frozen layout
// ============================================================================
static_assert(sizeof(DynamoHeader) == 4096, "header frozen");
static_assert(sizeof(DynamoModelDims) == 192, "dims frozen");
static_assert(offsetof(DynamoHeader, magic) == 0, "v1 layout");
static_assert(offsetof(DynamoHeader, format_version) == 8, "v1 layout");
static_assert(offsetof(DynamoHeader, header_size) == 12, "v1 layout");
static_assert(offsetof(DynamoHeader, weight_tier) == 16, "v1 layout");
static_assert(offsetof(DynamoHeader, draft_tier) == 17, "v1 layout");
static_assert(offsetof(DynamoHeader, model_family) == 18, "v1 reserved_u16 slot");
static_assert(offsetof(DynamoHeader, flags) == 20, "v1 layout");
static_assert(offsetof(DynamoHeader, num_tensors) == 24, "v1 layout");
static_assert(offsetof(DynamoHeader, tensor_desc_size) == 28, "v1 layout");
static_assert(offsetof(DynamoHeader, table_offset) == 32, "v1 layout");
static_assert(offsetof(DynamoHeader, table_bytes) == 40, "v1 layout");
static_assert(offsetof(DynamoHeader, json_meta_offset) == 48, "v1 layout");
static_assert(offsetof(DynamoHeader, json_meta_bytes) == 56, "v1 layout");
static_assert(offsetof(DynamoHeader, data_offset) == 64, "v1 layout");
static_assert(offsetof(DynamoHeader, data_bytes) == 72, "v1 layout");
static_assert(offsetof(DynamoHeader, total_file_bytes) == 80, "v1 layout");
static_assert(offsetof(DynamoHeader, model_fp_blake3) == 88, "v1 layout");
static_assert(offsetof(DynamoHeader, source_sha256) == 120, "v1 layout");
static_assert(offsetof(DynamoHeader, dims) == 152, "v1 layout");
static_assert(offsetof(DynamoHeader, unwired_data_offset) == 344, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, unwired_data_bytes) == 352, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, tokenizer_kind) == 360, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, v2_reserved) == 361, "v2 field in v1 padding");
static_assert(offsetof(DynamoHeader, padding) == 368, "v2 padding start");
static_assert(sizeof(DynamoHeader::padding) == 4096 - 368, "v2 padding size");

static_assert(sizeof(DynamoTensorDesc) == 256, "descriptor frozen");
static_assert(offsetof(DynamoTensorDesc, name) == 0, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, dtype) == 128, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, quant_kind) == 130, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, ndim) == 132, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, layout_flags) == 133, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, group_size) == 134, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, shape) == 136, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, data_offset) == 168, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, byte_length) == 176, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, aux_offset) == 184, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, aux_bytes) == 192, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, scalar_scale) == 200, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, tensor_flags) == 204, "v1 reserved_u32 slot");
static_assert(offsetof(DynamoTensorDesc, checksum_xxh64) == 208, "v1 layout");
static_assert(offsetof(DynamoTensorDesc, reserved) == 216, "v1 layout");

static_assert(sizeof(ModelFamily) == 2 && sizeof(TokenizerKind) == 1, "on-disk enum widths");
static_assert(static_cast<uint16_t>(ModelFamily::Inkling2) == 1 && static_cast<uint16_t>(ModelFamily::Qwen4) == 2,
              "ModelFamily on-disk values frozen");
static_assert(static_cast<uint16_t>(QuantKind::FP8_Block128) == 11 && static_cast<uint16_t>(QuantKind::FP8_Embedding) == 12,
              "v2 QuantKind values");
static_assert(kTensorUnwired == 1u && kTensorMtpModule == 2u, "TensorFlags bits");

// ============================================================================
// Recording MetalDevice shim
// ============================================================================
struct Range {
    uintptr_t lo = 0;
    uintptr_t hi = 0;  // exclusive
};

class RecordingDevice final : public MetalDevice {
public:
    RecordingDevice() {
        caps_.name              = "test-format-shim";
        caps_.max_buffer_length = 64ULL << 30;
    }
    const DeviceCapabilities& caps() const noexcept override { return caps_; }
    uint64_t current_allocated_bytes() const noexcept override { return 0; }
    uint64_t wired_budget_bytes() const noexcept override { return 64ULL << 30; }
    Status load_metallib(const std::string&) override { return Status::Ok(); }
    Status get_pipeline(std::string_view, MetalPipeline*) override { return Status::Ok(); }
    Status alloc_shared(uint64_t, uint64_t, MetalBuffer*) override {
        return Status::Err(ErrorCode::Unsupported, "shim");
    }
    Status alloc_unwired_shared(uint64_t, MetalBuffer*) override {
        return Status::Err(ErrorCode::Unsupported, "shim");
    }
    Status alloc_private(uint64_t, uint64_t, MetalBuffer*) override {
        return Status::Err(ErrorCode::Unsupported, "shim");
    }
    Status wrap_mmap_readonly(void* ptr, uint64_t bytes, MetalBuffer* out) override {
        // Non-null opaque impl handle with a no-op deleter (MetalBufferImpl stays an incomplete type here).
        out->impl     = std::shared_ptr<MetalBufferImpl>(reinterpret_cast<MetalBufferImpl*>(ptr),
                                                         [](MetalBufferImpl*) {});
        out->size     = bytes;
        out->host_ptr = ptr;
        out->gpu_addr = reinterpret_cast<uint64_t>(ptr);
        wrapped.push_back({reinterpret_cast<uintptr_t>(ptr), reinterpret_cast<uintptr_t>(ptr) + bytes});
        return Status::Ok();
    }
    Status warmup_wire_buffer(const BufferView& buf) override {
        warmed.push_back({reinterpret_cast<uintptr_t>(buf.host_ptr),
                          reinterpret_cast<uintptr_t>(buf.host_ptr) + buf.size});
        return Status::Ok();
    }
    Status add_to_residency_shard(uint32_t shard_idx, const MetalBuffer& buf) override {
        if (shard_idx >= kMaxResidencyShards) return Status::Err(ErrorCode::InvalidArgument, "shard idx");
        resident.push_back({reinterpret_cast<uintptr_t>(buf.host_ptr),
                            reinterpret_cast<uintptr_t>(buf.host_ptr) + buf.size});
        return Status::Ok();
    }
    Status commit_residency_shards() override {
        ++commits;
        return Status::Ok();
    }

    std::vector<Range> wrapped, warmed, resident;
    uint32_t           commits = 0;

private:
    DeviceCapabilities caps_{};
};

bool overlaps(const Range& a, const Range& b) {
    return a.lo < b.hi && b.lo < a.hi;
}

// ============================================================================
// Synthetic bundle writer
// ============================================================================
constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

DynamoTensorDesc make_desc(const char* name, uint64_t off, uint64_t len, uint32_t flags = 0,
                           uint64_t aux_off = 0, uint64_t aux_len = 0) {
    DynamoTensorDesc d{};
    std::snprintf(d.name, sizeof(d.name), "%s", name);
    d.dtype        = static_cast<uint16_t>(DType::BF16);
    d.quant_kind   = static_cast<uint16_t>(QuantKind::None);
    d.ndim         = 1;
    d.shape[0]     = len / 2;
    d.data_offset  = off;
    d.byte_length  = len;
    d.aux_offset   = aux_off;
    d.aux_bytes    = aux_len;
    d.scalar_scale = 1.0f;
    d.tensor_flags = flags;
    return d;
}

struct SynthBundle {
    DynamoHeader                  hdr{};
    std::vector<DynamoTensorDesc> descs;
    std::string                   json;
    std::vector<uint8_t>          wired;    // payload; padded to 16 KiB
    std::vector<uint8_t>          unwired;  // payload; padded to 16 KiB (v2 only)
};

// Fills table / json / slab geometry fields from content, leaving identity fields to the caller.
void layout(SynthBundle& b) {
    DynamoHeader& h    = b.hdr;
    std::memcpy(h.magic, kDynamoMagic, sizeof(kDynamoMagic));
    h.header_size      = 4096;
    h.tensor_desc_size = 256;
    h.num_tensors      = static_cast<uint32_t>(b.descs.size());
    h.table_offset     = 4096;
    h.table_bytes      = b.descs.size() * sizeof(DynamoTensorDesc);
    h.json_meta_offset = b.json.empty() ? 0 : h.table_offset + h.table_bytes;
    h.json_meta_bytes  = b.json.size();
    h.data_offset      = align_up(h.table_offset + h.table_bytes + b.json.size(), kDynamoPageAlign);
    b.wired.resize(align_up(std::max<size_t>(b.wired.size(), 1), kDynamoPageAlign), 0);
    h.data_bytes       = b.wired.size();
    if (!b.unwired.empty()) {
        b.unwired.resize(align_up(b.unwired.size(), kDynamoPageAlign), 0);
        h.unwired_data_offset = h.data_offset + h.data_bytes;
        h.unwired_data_bytes  = b.unwired.size();
        h.total_file_bytes    = h.unwired_data_offset + h.unwired_data_bytes;
    } else {
        h.total_file_bytes = h.data_offset + h.data_bytes;
    }
}

void write_bundle(const std::string& path, const SynthBundle& b) {
    std::vector<uint8_t> file(static_cast<size_t>(b.hdr.total_file_bytes), 0);
    std::memcpy(file.data(), &b.hdr, sizeof(DynamoHeader));
    if (!b.descs.empty()) {
        std::memcpy(file.data() + b.hdr.table_offset, b.descs.data(), b.descs.size() * sizeof(DynamoTensorDesc));
    }
    if (!b.json.empty()) {
        std::memcpy(file.data() + b.hdr.json_meta_offset, b.json.data(), b.json.size());
    }
    std::memcpy(file.data() + b.hdr.data_offset, b.wired.data(), b.wired.size());
    if (!b.unwired.empty()) {
        std::memcpy(file.data() + b.hdr.unwired_data_offset, b.unwired.data(), b.unwired.size());
    }
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    TEST_ASSERT(os.good(), "open synthetic bundle for write");
    os.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    TEST_ASSERT(os.good(), "write synthetic bundle");
}

void fill_pattern(std::vector<uint8_t>& v, size_t off, size_t len, uint8_t seed) {
    if (v.size() < off + len) v.resize(off + len, 0);
    for (size_t i = 0; i < len; ++i) v[off + i] = static_cast<uint8_t>(seed + i * 7u);
}

const char* kQwen4Json =
    R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,)"
    R"("source":{"hf_repo":"Qwen/Qwen4-35B-A3B-FP8","revision":"abc"},"served_model_name":"qwen4-35b-a3b",)"
    R"("tokenizer":{"kind":"qwen4_tiktoken","vocab_size":248320},"dims":{"hidden_size":2048},)"
    R"("unknown_future_key":[1,2,3]})";

// v2 bundle: wired {"w.a" 4 KiB, "w.mtp" 256 B MTP + aux}, unwired {"ple.table" 32 KiB}.
SynthBundle make_v2_bundle(const char* json = kQwen4Json) {
    SynthBundle b;
    b.hdr.format_version = kDynamoFormatVersionV2;
    b.hdr.model_family   = static_cast<uint16_t>(ModelFamily::Qwen4);
    b.hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4Tiktoken);
    b.hdr.weight_tier    = 3;
    b.hdr.flags          = 0x11;
    for (size_t i = 0; i < 32; ++i) b.hdr.model_fp_blake3[i] = static_cast<uint8_t>(0xA0 + i);
    fill_pattern(b.wired, 0, 4096, 0x11);
    fill_pattern(b.wired, 4096, 256, 0x22);
    fill_pattern(b.wired, 4096 + 256, 128, 0x33);
    fill_pattern(b.unwired, 0, 32768, 0x44);
    b.descs.push_back(make_desc("w.a", 0, 4096));
    b.descs.push_back(make_desc("w.mtp", 4096, 256, kTensorMtpModule, 4096 + 256, 128));
    b.descs.push_back(make_desc("ple.table", 0, 32768, kTensorUnwired));
    b.json = json;
    layout(b);
    for (auto& d : b.descs) {
        const auto& slab = (d.tensor_flags & kTensorUnwired) ? b.unwired : b.wired;
        d.checksum_xxh64 = format::xxh64_hash(slab.data() + d.data_offset, static_cast<size_t>(d.byte_length));
    }
    return b;
}

// v1 bundle with garbage in bytes 18..19, 344..4095 and tensor_flags — all must be ignored.
SynthBundle make_v1_bundle() {
    SynthBundle b;
    b.hdr.format_version      = kDynamoFormatVersionV1;
    b.hdr.model_family        = 0xBEEF;            // v1 reserved_u16: IGNORED
    b.hdr.unwired_data_offset = 0x123456789ULL;    // v1 padding: IGNORED
    b.hdr.unwired_data_bytes  = 0xDEADBEEFULL;     // v1 padding: IGNORED
    b.hdr.tokenizer_kind      = 0x7F;              // v1 padding: IGNORED
    b.hdr.v2_reserved[3]      = 0x55;
    b.hdr.padding[100]        = 0x66;
    b.hdr.dims.hidden_size    = 1234;              // opaque to dynamo_format
    fill_pattern(b.wired, 0, 8192, 0x5A);
    fill_pattern(b.wired, 8192, 640, 0x6B);
    b.descs.push_back(make_desc("t0", 0, 8192, /*flags garbage*/ 0xFFFFFFFFu));
    b.descs.push_back(make_desc("t1", 8192, 600, 0, 8192 + 600, 40));  // v1: aux offset not 128-aligned is OK
    b.json = R"({"legacy":"inkling v1 free-form meta"})";
    layout(b);
    return b;
}

// ============================================================================
// Tests
// ============================================================================
void test_hashes() {
    std::printf("[TEST 1] BLAKE3-256 / XXH64 / hex...\n");
    using format::blake3_hash;
    using format::hex_encode;

    TEST_ASSERT(hex_encode(blake3_hash(nullptr, 0)) ==
                    "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "BLAKE3 empty");
    std::vector<uint8_t> pattern(1 << 16);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i % 251);
    struct Vec { size_t len; const char* hex; };
    const Vec vecs[] = {
        {1,    "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
        {64,   "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
        {65,   "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
        {1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
    };
    for (const auto& v : vecs) {
        TEST_ASSERT(hex_encode(blake3_hash(pattern.data(), v.len)) == v.hex, "BLAKE3 official vector");
    }
    // Incremental == one-shot across odd split points and many chunks (Merkle stack depth > 1).
    for (size_t total : {size_t(0), size_t(63), size_t(1024), size_t(3073), size_t(8192), size_t(40000), pattern.size()}) {
        const Hash256 one = blake3_hash(pattern.data(), total);
        format::Blake3Hasher inc;
        size_t pos = 0, step = 17;
        while (pos < total) {
            const size_t take = std::min(step, total - pos);
            inc.update(pattern.data() + pos, take);
            pos += take;
            step = (step * 3 + 7) % 1500 + 1;
        }
        TEST_ASSERT(inc.finalize() == one, "incremental BLAKE3 == one-shot");
    }

    TEST_ASSERT(format::xxh64_hash(nullptr, 0) == 0xEF46DB3751D8E999ULL, "XXH64 empty seed 0");
    TEST_ASSERT(format::xxh64_hash("", 0, 0) == 0xEF46DB3751D8E999ULL, "XXH64 empty seed 0 (non-null)");
    // Self-consistency: length/seed/content sensitivity on every tail path (>=32, 8, 4, 1 byte steps).
    const uint64_t a = format::xxh64_hash(pattern.data(), 45);
    TEST_ASSERT(a == format::xxh64_hash(pattern.data(), 45), "XXH64 deterministic");
    TEST_ASSERT(a != format::xxh64_hash(pattern.data(), 44), "XXH64 length-sensitive");
    TEST_ASSERT(a != format::xxh64_hash(pattern.data(), 45, 1), "XXH64 seed-sensitive");

    const uint8_t bytes[3] = {0x00, 0xAB, 0xFF};
    TEST_ASSERT(hex_encode(bytes, 3) == "00abff", "hex_encode");
    std::printf("  -> PASS\n");
}

void test_decode_header() {
    std::printf("[TEST 2] decode_bundle_header v1/v2 validation...\n");

    // ---- v1: ignored bytes, Inkling2 identity, unwired = {0,0} ----
    SynthBundle v1 = make_v1_bundle();
    BundleInfo bi{};
    bi.path = "keep-me";
    Status st = decode_bundle_header(v1.hdr, &bi);
    TEST_ASSERT(st.ok(), "v1 header must decode");
    TEST_ASSERT(bi.family == ModelFamily::Inkling2, "v1 => Inkling2");
    TEST_ASSERT(bi.tokenizer_kind == TokenizerKind::InklingTiktokenO200k, "v1 => o200k tokenizer");
    TEST_ASSERT(bi.format_version == 1, "format_version");
    TEST_ASSERT(bi.unwired_data_offset == 0 && bi.unwired_data_bytes == 0, "v1 never has an unwired slab");
    TEST_ASSERT(bi.wired_data_offset == v1.hdr.data_offset && bi.wired_data_bytes == v1.hdr.data_bytes, "v1 wired");
    TEST_ASSERT(bi.path == "keep-me", "decode preserves caller path");

    // v1 is never stricter: data_bytes need not be 16 KiB-multiple at the header stage.
    {
        DynamoHeader h = v1.hdr;
        h.data_bytes -= 128;
        TEST_ASSERT(decode_bundle_header(h, &bi).ok(), "v1 header accepts unaligned data_bytes");
    }

    // ---- v2 ----
    SynthBundle v2 = make_v2_bundle();
    st = decode_bundle_header(v2.hdr, &bi);
    TEST_ASSERT(st.ok(), "v2 header must decode");
    TEST_ASSERT(bi.family == ModelFamily::Qwen4 && bi.tokenizer_kind == TokenizerKind::Qwen4Tiktoken, "v2 identity");
    TEST_ASSERT(bi.weight_tier == 3 && bi.flags == 0x11, "family-scoped raw fields");
    TEST_ASSERT(bi.unwired_data_offset == v2.hdr.unwired_data_offset &&
                bi.unwired_data_bytes == v2.hdr.unwired_data_bytes, "v2 unwired slab");
    TEST_ASSERT(bi.model_fp[0] == 0xA0 && bi.model_fp[31] == 0xA0 + 31, "model_fp copied");
    TEST_ASSERT(bi.total_file_bytes == v2.hdr.total_file_bytes, "total_file_bytes");

    auto expect_fail = [&](DynamoHeader h, ErrorCode code, const char* what) {
        BundleInfo tmp{};
        const Status s = decode_bundle_header(h, &tmp);
        if (s.ok() || s.code != code) {
            std::fprintf(stderr, "  expected failure '%s' got code=%d msg=%s\n", what,
                         static_cast<int>(s.code), s.message.c_str());
        }
        TEST_ASSERT(!s.ok() && s.code == code, what);
    };

    { DynamoHeader h = v2.hdr; h.magic[7] = '2';             expect_fail(h, ErrorCode::FormatError, "bad magic"); }
    { DynamoHeader h = v1.hdr; h.header_size = 4095;         expect_fail(h, ErrorCode::FormatError, "bad header_size"); }
    { DynamoHeader h = v1.hdr; h.tensor_desc_size = 255;     expect_fail(h, ErrorCode::FormatError, "bad desc size"); }
    { DynamoHeader h = v1.hdr; h.data_offset += 128;         expect_fail(h, ErrorCode::FormatError, "v1 data_offset align"); }
    { DynamoHeader h = v1.hdr; h.total_file_bytes -= 1;      expect_fail(h, ErrorCode::FormatError, "v1 wired bounds"); }
    { DynamoHeader h = v1.hdr; h.format_version = 3;         expect_fail(h, ErrorCode::Unsupported, "unsupported v3"); }
    { DynamoHeader h = v1.hdr; h.format_version = 0;         expect_fail(h, ErrorCode::Unsupported, "unsupported v0"); }
    {   // uint64 overflow: data_offset + data_bytes wraps below total_file_bytes
        DynamoHeader h = v1.hdr;
        h.data_bytes = UINT64_MAX - h.data_offset + 1;  // offset + bytes == 0 (mod 2^64): naive check passes
        TEST_ASSERT(h.data_bytes != 0 && h.data_offset + h.data_bytes <= h.total_file_bytes, "overflow setup");
        expect_fail(h, ErrorCode::FormatError, "wired bounds overflow");
    }
    { DynamoHeader h = v2.hdr; h.model_family = 0;           expect_fail(h, ErrorCode::FormatError, "v2 family 0"); }
    { DynamoHeader h = v2.hdr; h.tokenizer_kind = 0;         expect_fail(h, ErrorCode::FormatError, "v2 tokenizer 0"); }
    { DynamoHeader h = v2.hdr; h.data_bytes -= 128; h.unwired_data_offset -= 0; expect_fail(h, ErrorCode::FormatError, "v2 wired size align"); }
    { DynamoHeader h = v2.hdr; h.v2_reserved[0] = 1;         expect_fail(h, ErrorCode::FormatError, "v2 reserved nonzero"); }
    { DynamoHeader h = v2.hdr; h.unwired_data_offset += 128; expect_fail(h, ErrorCode::FormatError, "unwired offset align"); }
    { DynamoHeader h = v2.hdr; h.unwired_data_bytes += 128;  expect_fail(h, ErrorCode::FormatError, "unwired size align"); }
    {   // unwired slab overlapping the wired slab
        DynamoHeader h = v2.hdr;
        h.unwired_data_offset = h.data_offset + h.data_bytes - kDynamoPageAlign;
        expect_fail(h, ErrorCode::FormatError, "slabs overlap");
    }
    {   // unwired slab before the wired slab
        DynamoHeader h = v2.hdr;
        h.unwired_data_offset = 0;
        expect_fail(h, ErrorCode::FormatError, "unwired before wired");
    }
    { DynamoHeader h = v2.hdr; h.total_file_bytes -= kDynamoPageAlign; expect_fail(h, ErrorCode::FormatError, "unwired bounds"); }
    {   // unwired overflow
        DynamoHeader h = v2.hdr;
        h.unwired_data_bytes = UINT64_MAX - kDynamoPageAlign + 1;
        expect_fail(h, ErrorCode::FormatError, "unwired bounds overflow");
    }
    { DynamoHeader h = v2.hdr; h.unwired_data_bytes = 0;     expect_fail(h, ErrorCode::FormatError, "stray unwired offset"); }
    {   // v2 without an unwired slab is valid
        DynamoHeader h = v2.hdr;
        h.unwired_data_offset = 0;
        h.unwired_data_bytes  = 0;
        h.total_file_bytes    = h.data_offset + h.data_bytes;
        TEST_ASSERT(decode_bundle_header(h, &bi).ok() && bi.unwired_data_bytes == 0, "v2 w/o unwired slab");
    }
    // DynamoHeader is armature::format::BundleHeader, so ADL also finds armature's overload: type the null.
    TEST_ASSERT(!decode_bundle_header(v2.hdr, static_cast<BundleInfo*>(nullptr)).ok(), "null out");
    std::printf("  -> PASS\n");
}

void test_json_meta() {
    std::printf("[TEST 3] JSON metadata (simdjson=%s)...\n", format::json_meta_backend_available() ? "yes" : "no");
    BundleInfo v1{};
    v1.format_version = 1;
    v1.family         = ModelFamily::Inkling2;
    TEST_ASSERT(format::validate_bundle_json_meta("", v1).ok(), "v1: empty meta OK");
    TEST_ASSERT(format::validate_bundle_json_meta("{not json", v1).ok(), "v1: never parsed");

    BundleInfo v2{};
    v2.format_version = 2;
    v2.family         = ModelFamily::Qwen4;
    if (!format::json_meta_backend_available()) {
        TEST_ASSERT(format::validate_bundle_json_meta(kQwen4Json, v2).code == ErrorCode::Unsupported,
                    "no simdjson => Unsupported");
        std::printf("  -> PASS (simdjson unavailable; v2 JSON validation reports Unsupported)\n");
        return;
    }
    TEST_ASSERT(format::validate_bundle_json_meta(kQwen4Json, v2).ok(), "valid v2 meta");

    auto expect_key = [&](const std::string& json, const char* key) {
        const Status s = format::validate_bundle_json_meta(json, v2);
        TEST_ASSERT(!s.ok() && s.code == ErrorCode::FormatError, "v2 meta must fail");
        if (s.message.find(key) == std::string::npos) {
            std::fprintf(stderr, "  message '%s' lacks key '%s'\n", s.message.c_str(), key);
        }
        TEST_ASSERT(s.message.find(key) != std::string::npos, "error message names the key");
    };
    expect_key("", "schema");
    expect_key(R"({"family":"qwen4","family_config_version":1,"tokenizer":{"kind":"x"}})", "schema");
    expect_key(R"({"schema":"dynamo.bundle/v3","family":"qwen4","family_config_version":1,"tokenizer":{"kind":"x"}})", "schema");
    expect_key(R"({"schema":"dynamo.bundle/v2","family_config_version":1,"tokenizer":{"kind":"x"}})", "family");
    expect_key(R"({"schema":"dynamo.bundle/v2","family":"inkling2","family_config_version":1,"tokenizer":{"kind":"x"}})", "family");
    expect_key(R"({"schema":"dynamo.bundle/v2","family":"qwen4","tokenizer":{"kind":"x"}})", "family_config_version");
    expect_key(R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1})", "tokenizer");
    expect_key(R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,"tokenizer":{}})", "tokenizer/kind");
    TEST_ASSERT(!format::validate_bundle_json_meta("{bad json", v2).ok(), "parse error");

    format::JsonMeta m;
    TEST_ASSERT(format::JsonMeta::parse(kQwen4Json, &m).ok() && m.valid(), "JsonMeta::parse");
    uint64_t vocab = 0;
    std::string kind, dims;
    double fcv = 0.0;
    TEST_ASSERT(m.get_u64("/tokenizer/vocab_size", &vocab).ok() && vocab == 248320, "get_u64");
    TEST_ASSERT(m.get_string("/tokenizer/kind", &kind).ok() && kind == "qwen4_tiktoken", "get_string");
    TEST_ASSERT(m.get_double("/family_config_version", &fcv).ok() && fcv == 1.0, "get_double widens ints");
    TEST_ASSERT(m.get_object_json("/dims", &dims).ok() && dims == R"({"hidden_size":2048})", "get_object_json");
    const Status miss = m.get_u64("/dims/num_layers", &vocab);
    TEST_ASSERT(!miss.ok() && miss.message.find("/dims/num_layers") != std::string::npos, "missing key named");
    TEST_ASSERT(!m.get_u64("/tokenizer/kind", &vocab).ok(), "type mismatch");
    TEST_ASSERT(format::model_family_from_name("qwen4") == ModelFamily::Qwen4 &&
                format::model_family_name(ModelFamily::Inkling2) == "inkling2", "family names");
    std::printf("  -> PASS\n");
}

void test_v1_load(const std::string& dir) {
    std::printf("[TEST 4] synthetic v1 bundle load (ignored bytes, tensor_flags forced 0)...\n");
    SynthBundle b = make_v1_bundle();
    const std::string path = dir + "/v1.dynamo";
    write_bundle(path, b);

    BundleInfo peek{};
    TEST_ASSERT(peek_bundle_info(path, &peek).ok(), "peek v1");
    TEST_ASSERT(peek.family == ModelFamily::Inkling2 && peek.path == path && !peek.json_meta.empty(), "peek fields");

    RecordingDevice dev;
    std::unique_ptr<BundleMmap> m;
    const Status st = BundleMmap::load(path, &dev, BundleLoadOptions{}, &m);
    if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok() && m != nullptr, "v1 load");
    TEST_ASSERT(m->info().family == ModelFamily::Inkling2 && m->info().unwired_data_bytes == 0, "v1 info");
    TEST_ASSERT(m->unwired_mapped_bytes() == 0 && m->unwired_buffer_count() == 0, "v1 has no unwired mapping");
    TEST_ASSERT(m->wired_mapped_bytes() == b.hdr.data_bytes, "wired mapped bytes");
    TEST_ASSERT(m->json_metadata() == b.json, "v1 JSON passthrough");
    const TensorEntry* t0 = m->find_tensor("t0");
    const TensorEntry* t1 = m->find_tensor("t1");
    TEST_ASSERT(t0 && t1 && !m->find_tensor("t2"), "find_tensor");
    TEST_ASSERT(t0->desc.tensor_flags == 0 && !t0->unwired, "v1 tensor_flags forced to 0");
    TEST_ASSERT(t0->data.valid() && std::memcmp(t0->data.host_ptr, b.wired.data(), 8192) == 0, "t0 payload");
    TEST_ASSERT(t1->aux.valid() && t1->aux.size == 40 &&
                std::memcmp(t1->aux.host_ptr, b.wired.data() + 8792, 40) == 0, "t1 aux payload");
    TEST_ASSERT(m->residency_shard_count() >= 1 && m->residency_shard_count() <= kMaxWeightResidencyShards,
                "shard count");
    TEST_ASSERT(dev.resident.size() == m->residency_shard_count() && dev.warmed.size() == dev.resident.size() &&
                dev.wrapped.size() == dev.resident.size() && dev.commits == 1, "wrap/residency/warmup counts");

    // CPU-only (device == nullptr): host_ptr-only views, nothing wrapped.
    std::unique_ptr<BundleMmap> cpu;
    TEST_ASSERT(BundleMmap::load(path, nullptr, BundleLoadOptions{}, &cpu).ok(), "CPU-only load");
    TEST_ASSERT(cpu->residency_shard_count() == 0, "no shards without device");
    const TensorEntry* c0 = cpu->find_tensor("t0");
    TEST_ASSERT(c0 && c0->data.buffer == nullptr && c0->data.host_ptr != nullptr && c0->data.size == 8192,
                "host_ptr-only view");
    std::printf("  -> PASS\n");
}

void test_v2_load(const std::string& dir) {
    std::printf("[TEST 5] synthetic v2 bundle with wired + unwired slabs...\n");
    if (!format::json_meta_backend_available()) {
        std::printf("  -> SKIP (simdjson unavailable; v2 loads require JSON validation)\n");
        return;
    }
    SynthBundle b = make_v2_bundle();
    const std::string path = dir + "/v2.dynamo";
    write_bundle(path, b);

    RecordingDevice dev;
    BundleLoadOptions opts{};
    opts.verify_xxh64_checksums = true;
    opts.require_nonzero_blake3 = true;
    std::unique_ptr<BundleMmap> m;
    Status st = BundleMmap::load(path, &dev, opts, &m);
    if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "v2 load");
    TEST_ASSERT(m->info().family == ModelFamily::Qwen4, "v2 family");
    TEST_ASSERT(m->wired_mapped_bytes() == b.hdr.data_bytes, "wired bytes");
    TEST_ASSERT(m->unwired_mapped_bytes() == b.hdr.unwired_data_bytes, "unwired bytes");
    TEST_ASSERT(m->unwired_buffer_count() >= 1, "unwired slab wrapped when a device is given");

    const TensorEntry* wa  = m->find_tensor("w.a");
    const TensorEntry* mtp = m->find_tensor("w.mtp");
    const TensorEntry* ple = m->find_tensor("ple.table");
    TEST_ASSERT(wa && mtp && ple, "find_tensor");
    TEST_ASSERT(!wa->unwired && !mtp->unwired && ple->unwired, "unwired flag");
    TEST_ASSERT(mtp->desc.tensor_flags == kTensorMtpModule, "v2 tensor_flags preserved");
    TEST_ASSERT(std::memcmp(wa->data.host_ptr, b.wired.data(), 4096) == 0, "wired payload");
    TEST_ASSERT(std::memcmp(mtp->aux.host_ptr, b.wired.data() + 4096 + 256, 128) == 0, "wired aux");
    TEST_ASSERT(ple->data.valid() && std::memcmp(ple->data.host_ptr, b.unwired.data(), 32768) == 0,
                "unwired payload is addressed relative to unwired_data_offset");

    // The unwired mapping is never resident and never warmed.
    const Range unwired_range{reinterpret_cast<uintptr_t>(m->unwired_data_ptr()),
                              reinterpret_cast<uintptr_t>(m->unwired_data_ptr()) + m->unwired_mapped_bytes()};
    const Range wired_range{reinterpret_cast<uintptr_t>(m->wired_data_ptr()),
                            reinterpret_cast<uintptr_t>(m->wired_data_ptr()) + m->wired_mapped_bytes()};
    TEST_ASSERT(!overlaps(unwired_range, wired_range), "distinct mappings");
    for (const auto& r : dev.resident) {
        TEST_ASSERT(!overlaps(r, unwired_range), "unwired slab must NEVER be added to a residency shard");
        TEST_ASSERT(r.lo >= wired_range.lo && r.hi <= wired_range.hi, "resident shard inside wired slab");
    }
    for (const auto& r : dev.warmed) {
        TEST_ASSERT(!overlaps(r, unwired_range), "unwired slab must NEVER be warmed");
    }
    bool unwired_wrapped = false;
    for (const auto& r : dev.wrapped) unwired_wrapped |= overlaps(r, unwired_range);
    TEST_ASSERT(unwired_wrapped, "unwired slab wrapped via wrap_mmap_readonly");
    TEST_ASSERT(dev.resident.size() == m->residency_shard_count(), "resident == wired shard count");
    m.reset();

    // Unwired fd must not carry F_NOCACHE: load with prefault and without a device as well.
    opts.prefault_unwired      = true;
    opts.wire_weights_on_start = false;
    TEST_ASSERT(BundleMmap::load(path, nullptr, opts, &m).ok(), "v2 CPU-only prefault load");
    TEST_ASSERT(m->find_tensor("ple.table")->data.host_ptr != nullptr, "unwired host_ptr view");
    std::printf("  -> PASS\n");
}

void test_load_rejections(const std::string& dir) {
    std::printf("[TEST 6] loader rejections...\n");
    const std::string path = dir + "/bad.dynamo";
    auto expect_load_fail = [&](const SynthBundle& b, const char* needle, const char* what) {
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;
        const Status st = BundleMmap::load(path, nullptr, opts, &m);
        if (st.ok() || st.message.find(needle) == std::string::npos) {
            std::fprintf(stderr, "  '%s': ok=%d msg=%s\n", what, st.ok() ? 1 : 0, st.message.c_str());
        }
        TEST_ASSERT(!st.ok() && st.message.find(needle) != std::string::npos, what);
    };

    { SynthBundle b = make_v1_bundle(); b.descs[0].data_offset = 64; expect_load_fail(b, "128 B aligned", "v1 data align"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1].byte_length = b.hdr.data_bytes; expect_load_fail(b, "exceeds", "v1 bounds"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1].aux_bytes = UINT64_MAX; expect_load_fail(b, "aux exceeds", "aux overflow"); }
    { SynthBundle b = make_v1_bundle(); b.descs[1] = b.descs[0]; expect_load_fail(b, "duplicate", "duplicate name"); }
    { SynthBundle b = make_v1_bundle(); b.descs[0].name[0] = '\0'; expect_load_fail(b, "tensor name", "empty name"); }
    { SynthBundle b = make_v1_bundle(); b.hdr.table_bytes -= 256; expect_load_fail(b, "table_bytes", "table bytes"); }
    {   // v1 never sees an unwired slab even when padding claims one: an "unwired" tensor flag is ignored
        SynthBundle b = make_v1_bundle();
        b.descs[0].tensor_flags = kTensorUnwired;
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        TEST_ASSERT(BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m).ok() &&
                    !m->find_tensor("t0")->unwired, "v1 kTensorUnwired ignored");
    }
    {   // XXH64 mismatch detected when verification is on
        SynthBundle b = make_v1_bundle();
        b.descs[0].checksum_xxh64 = 0x1234;
        expect_load_fail(b, "XXH64", "xxh64 mismatch");
        b.descs[0].checksum_xxh64 = format::xxh64_hash(b.wired.data(), 8192);
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.verify_xxh64_checksums = true;
        TEST_ASSERT(BundleMmap::load(path, nullptr, opts, &m).ok(), "xxh64 match passes");
    }
    {   // require_nonzero_blake3
        SynthBundle b = make_v1_bundle();
        write_bundle(path, b);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions opts{};
        opts.require_nonzero_blake3 = true;
        TEST_ASSERT(!BundleMmap::load(path, nullptr, opts, &m).ok(), "all-zero model_fp rejected");
    }
    {   // truncated file
        SynthBundle b = make_v1_bundle();
        write_bundle(path, b);
        TEST_ASSERT(::truncate(path.c_str(), static_cast<off_t>(b.hdr.total_file_bytes - kDynamoPageAlign)) == 0,
                    "truncate");
        std::unique_ptr<BundleMmap> m;
        const Status st = BundleMmap::load(path, nullptr, BundleLoadOptions{}, &m);
        TEST_ASSERT(!st.ok() && st.message.find("truncated") != std::string::npos, "truncated file");
    }
    {   // missing file
        std::unique_ptr<BundleMmap> m;
        const Status st = BundleMmap::load(dir + "/does-not-exist.dynamo", nullptr, BundleLoadOptions{}, &m);
        TEST_ASSERT(!st.ok() && st.code == ErrorCode::IoError, "missing file => IoError");
    }

    if (format::json_meta_backend_available()) {
        { SynthBundle b = make_v2_bundle(); b.descs[0].aux_offset = 64; b.descs[0].aux_bytes = 64;
          expect_load_fail(b, "aux_offset not 128", "v2 aux align"); }
        { SynthBundle b = make_v2_bundle(); b.descs[2].byte_length = b.hdr.unwired_data_bytes + 128;
          expect_load_fail(b, "exceeds", "unwired tensor bounds"); }
        { SynthBundle b = make_v2_bundle(); b.descs[0].tensor_flags = 1u << 5;
          expect_load_fail(b, "reserved tensor_flags", "reserved flags"); }
        {   // wired tensor addressed past the wired slab (would land in the unwired slab) is rejected
            SynthBundle b = make_v2_bundle();
            b.descs[0].data_offset = b.hdr.data_bytes;
            expect_load_fail(b, "exceeds", "wired tensor into unwired slab");
        }
        {   // unwired tensor in a bundle without an unwired slab
            SynthBundle b = make_v2_bundle();
            b.unwired.clear();
            b.hdr.unwired_data_offset = 0;
            b.hdr.unwired_data_bytes  = 0;
            layout(b);
            expect_load_fail(b, "without an unwired slab", "unwired w/o slab");
        }
        {   // JSON family mismatch with the header
            SynthBundle b = make_v2_bundle(
                R"({"schema":"dynamo.bundle/v2","family":"inkling2","family_config_version":1,"tokenizer":{"kind":"t"}})");
            expect_load_fail(b, "family", "json family mismatch");
        }
        {   // missing required JSON key is named
            SynthBundle b = make_v2_bundle(R"({"schema":"dynamo.bundle/v2","family":"qwen4","tokenizer":{"kind":"t"}})");
            expect_load_fail(b, "family_config_version", "json missing key");
            BundleInfo bi{};
            const Status st = peek_bundle_info(path, &bi);
            TEST_ASSERT(!st.ok() && st.message.find("family_config_version") != std::string::npos,
                        "peek_bundle_info validates v2 JSON");
        }
        {   // xxh64 mismatch on an unwired tensor
            SynthBundle b = make_v2_bundle();
            b.descs[2].checksum_xxh64 ^= 1;
            expect_load_fail(b, "XXH64", "unwired xxh64");
        }
    }
    std::printf("  -> PASS\n");
}

void test_many_shards(const std::string& dir) {
    std::printf("[TEST 7] wired sharding never exceeds kMaxWeightResidencyShards & never splits a tensor...\n");
    // 48 tensors of 48 MiB-ish logical size would be too big for a test file; instead shrink the per-shard
    // target by using a device that reports a tiny max_buffer_length (forces one span per tensor run).
    class TinyBufDevice final : public MetalDevice {
    public:
        TinyBufDevice() { caps_.max_buffer_length = 2 * kDynamoPageAlign; }
        const DeviceCapabilities& caps() const noexcept override { return caps_; }
        uint64_t current_allocated_bytes() const noexcept override { return 0; }
        uint64_t wired_budget_bytes() const noexcept override { return 0; }
        Status load_metallib(const std::string&) override { return Status::Ok(); }
        Status get_pipeline(std::string_view, MetalPipeline*) override { return Status::Ok(); }
        Status alloc_shared(uint64_t, uint64_t, MetalBuffer*) override { return Status::Ok(); }
        Status alloc_unwired_shared(uint64_t, MetalBuffer*) override { return Status::Ok(); }
        Status alloc_private(uint64_t, uint64_t, MetalBuffer*) override { return Status::Ok(); }
        Status wrap_mmap_readonly(void* p, uint64_t bytes, MetalBuffer* out) override {
            out->impl     = std::shared_ptr<MetalBufferImpl>(reinterpret_cast<MetalBufferImpl*>(p), [](MetalBufferImpl*) {});
            out->size     = bytes;
            out->host_ptr = p;
            return Status::Ok();
        }
        Status warmup_wire_buffer(const BufferView&) override { return Status::Ok(); }
        Status add_to_residency_shard(uint32_t idx, const MetalBuffer&) override {
            return idx < kMaxWeightResidencyShards ? Status::Ok() : Status::Err(ErrorCode::InvalidArgument, "idx");
        }
        Status commit_residency_shards() override { return Status::Ok(); }

    private:
        DeviceCapabilities caps_{};
    };

    SynthBundle b;
    b.hdr.format_version = 1;
    for (uint32_t i = 0; i < 12; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "blk.%u", i);
        fill_pattern(b.wired, i * kDynamoPageAlign, 1000, static_cast<uint8_t>(i));
        b.descs.push_back(make_desc(name, i * kDynamoPageAlign, 1000));
    }
    layout(b);
    const std::string path = dir + "/shards.dynamo";
    write_bundle(path, b);
    TinyBufDevice dev;
    std::unique_ptr<BundleMmap> m;
    const Status st = BundleMmap::load(path, &dev, BundleLoadOptions{}, &m);
    if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "sharded load");
    TEST_ASSERT(m->residency_shard_count() > 1 && m->residency_shard_count() <= kMaxWeightResidencyShards,
                "multiple shards, within budget");
    for (uint32_t i = 0; i < 12; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "blk.%u", i);
        const TensorEntry* t = m->find_tensor(name);
        TEST_ASSERT(t && t->data.valid() && std::memcmp(t->data.host_ptr, b.wired.data() + i * kDynamoPageAlign, 1000) == 0,
                    "every tensor resolves inside one shard");
    }
    std::printf("  -> PASS (%u shards)\n", m->residency_shard_count());
}

void test_real_v1_bundle() {
    const char* env = std::getenv("DYNAMO_TEST_V1_BUNDLE");
    const std::string path = (env && env[0]) ? env : "/opt/code/inkling-2-mini-dynamo/.worktrees/weights/inkling2-p12.dynamo";
    std::printf("[TEST 8] real v1 bundle %s...\n", path.c_str());
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::printf("  -> SKIP (not readable)\n");
        return;
    }
    ::close(fd);

    BundleInfo bi{};
    Status st = peek_bundle_info(path, &bi);
    if (!st.ok()) std::fprintf(stderr, "  peek: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "real v1 peek");
    TEST_ASSERT(bi.format_version == 1 && bi.family == ModelFamily::Inkling2 &&
                bi.tokenizer_kind == TokenizerKind::InklingTiktokenO200k && bi.unwired_data_bytes == 0,
                "real v1 identity");

    BundleLoadOptions opts{};
    opts.wire_weights_on_start = false;
    std::unique_ptr<BundleMmap> m;
    st = BundleMmap::load(path, nullptr, opts, &m);
    if (!st.ok()) std::fprintf(stderr, "  load: %s\n", st.message.c_str());
    TEST_ASSERT(st.ok(), "real v1 CPU-only load (never stricter than v0.18.0)");
    TEST_ASSERT(m->wired_mapped_bytes() == m->header().data_bytes && m->unwired_mapped_bytes() == 0, "real slabs");

    // XXH64 ground truth: verify the smallest checksummed tensors (<= 16 tensors, <= 512 MiB read in total).
    std::vector<const TensorEntry*> with_sum;
    for (const auto& t : m->tensors()) {
        if (t.desc.checksum_xxh64 != 0 && t.desc.byte_length > 0) with_sum.push_back(&t);
    }
    std::sort(with_sum.begin(), with_sum.end(),
              [](const TensorEntry* a, const TensorEntry* b) { return a->desc.byte_length < b->desc.byte_length; });
    uint32_t checked = 0;
    uint64_t budget  = 512ULL << 20;
    for (const TensorEntry* tp : with_sum) {
        const TensorEntry& t = *tp;
        if (checked >= 16 || t.desc.byte_length > budget) break;
        budget -= t.desc.byte_length;
        const uint64_t got = format::xxh64_hash(t.data.host_ptr, static_cast<size_t>(t.desc.byte_length));
        if (got != t.desc.checksum_xxh64) {
            std::fprintf(stderr, "  xxh64 mismatch on %s: got %016llx want %016llx\n", t.desc.name,
                         static_cast<unsigned long long>(got), static_cast<unsigned long long>(t.desc.checksum_xxh64));
        }
        TEST_ASSERT(got == t.desc.checksum_xxh64, "XXH64 matches packer checksum");
        ++checked;
    }
    std::printf("  -> PASS (%zu tensors, %.2f GiB wired, %zu carry XXH64, %u verified)\n", m->tensors().size(),
                static_cast<double>(m->wired_mapped_bytes()) / double(1ULL << 30), with_sum.size(), checked);
}

// ============================================================================
// P5b — frozen_layout_p6
// ============================================================================
static_assert(sizeof(DynamoQMeta) == 40 && sizeof(FitqMeta) == 40, "overlays fill reserved[40]");
static_assert(offsetof(DynamoQMeta, magic) == 0 && offsetof(DynamoQMeta, meta_version) == 4 && offsetof(DynamoQMeta, bits) == 5 &&
                  offsetof(DynamoQMeta, scale_dtype) == 6 && offsetof(DynamoQMeta, rot_in_log2) == 7 &&
                  offsetof(DynamoQMeta, rot_out_log2) == 8 && offsetof(DynamoQMeta, sign_mode) == 9 &&
                  offsetof(DynamoQMeta, pack_order) == 10 && offsetof(DynamoQMeta, flags) == 11 &&
                  offsetof(DynamoQMeta, sign_seed) == 12 && offsetof(DynamoQMeta, sign_tensor_index) == 20 &&
                  offsetof(DynamoQMeta, act_group_id) == 24 && offsetof(DynamoQMeta, calib_dkl) == 28 &&
                  offsetof(DynamoQMeta, reserved) == 32,
              "DynamoQMeta layout");
static_assert(offsetof(FitqMeta, magic) == 0 && offsetof(FitqMeta, meta_version) == 4 && offsetof(FitqMeta, code) == 5 &&
                  offsetof(FitqMeta, rot_in) == 6 && offsetof(FitqMeta, rot_out) == 8 && offsetof(FitqMeta, reserved_u16) == 10 &&
                  offsetof(FitqMeta, unit) == 12 && offsetof(FitqMeta, sign_tensor_index) == 16 && offsetof(FitqMeta, reserved) == 20,
              "FitqMeta layout");
static_assert(kDynamoQMetaMagic == 0x314D5144u && kFitqMetaMagic == 0x314D5146u, "overlay magics");
static_assert(static_cast<uint16_t>(QuantKind::DynamoQ_WHT_Int8) == 13 && static_cast<uint16_t>(QuantKind::DynamoQ_Row_Int4) == 16 &&
                  static_cast<uint16_t>(QuantKind::Fitq_Packed) == 17 && static_cast<uint16_t>(QuantKind::Fitq_Int8Row) == 19,
              "QuantKind 13..19 append-only");
static_assert(static_cast<uint16_t>(DType::F32) == 0 && static_cast<uint16_t>(DType::SIGN_BITS) == 16 &&
                  static_cast<uint16_t>(DType::U4_PACKED) == 17,
              "DType 0..17");
static_assert(kLayoutNaxNativePacked == (1u << 4), "kLayoutNaxNativePacked");

// Runs the Python packer and returns "<tag> <hex>" lines; empty when python3 is unavailable.
std::vector<std::string> python_meta_golden() {
    namespace fs = std::filesystem;
    const fs::path script = fs::path(__FILE__).parent_path().parent_path() / "tools" / "common" / "fitq_format.py";
    const std::string cmd = "python3 -I '" + script.string() + "' --emit-meta-golden 2>/dev/null";
    std::vector<std::string> lines;
    FILE* p = ::popen(cmd.c_str(), "r");
    if (!p) return lines;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p)) {
        std::string s(buf);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) lines.push_back(s);
    }
    if (::pclose(p) != 0) lines.clear();
    return lines;
}

std::string hex_of(const void* d, size_t n) {
    return format::hex_encode(static_cast<const uint8_t*>(d), n);
}

void test_frozen_layout_p6(const std::string& dir) {
    std::printf("[TEST 9] frozen_layout_p6 (overlays never read for quant_kind <= 12; Python == C++ overlays)...\n");

    // (a) v1 + v2 descriptors carrying 0xDEADBEEF garbage in reserved[40] with quant_kind 0..12 load unchanged.
    auto garbage = [](SynthBundle& b) {
        uint16_t qk = 0;
        for (auto& d : b.descs) {
            for (size_t i = 0; i < sizeof(d.reserved); ++i) d.reserved[i] = static_cast<uint8_t>(0xDEADBEEFu >> (8 * (i & 3)));
            d.quant_kind = qk++ % 13;  // every value 0..12 gets exercised across the descriptors below
        }
    };
    SynthBundle v1 = make_v1_bundle();
    v1.descs.push_back(make_desc("t2", 8192 + 640, 0));  // zero-length: keeps quant_kind sweep going
    garbage(v1);
    layout(v1);
    write_bundle(dir + "/p6_v1.dynamo", v1);
    {
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions o{};
        o.wire_weights_on_start = false;
        Status st = BundleMmap::load(dir + "/p6_v1.dynamo", nullptr, o, &m);
        if (!st.ok()) std::fprintf(stderr, "  v1 load: %s\n", st.message.c_str());
        TEST_ASSERT(st.ok(), "v1 bundle with reserved[40] garbage loads unchanged");
        TEST_ASSERT(m->info().family == ModelFamily::Inkling2 && m->tensors().size() == 3, "v1 identity");
        for (const auto& t : m->tensors()) {
            TEST_ASSERT(static_cast<uint8_t>(t.desc.reserved[0]) == 0xEF && t.desc.reserved[39] == static_cast<uint8_t>(0xDE),
                        "reserved[40] preserved, never rejected or interpreted");
        }
    }
    if (format::json_meta_backend_available()) {
        SynthBundle v2 = make_v2_bundle();
        garbage(v2);
        layout(v2);
        for (auto& d : v2.descs) {
            const auto& slab = (d.tensor_flags & kTensorUnwired) ? v2.unwired : v2.wired;
            d.checksum_xxh64 = format::xxh64_hash(slab.data() + d.data_offset, static_cast<size_t>(d.byte_length));
        }
        write_bundle(dir + "/p6_v2.dynamo", v2);
        std::unique_ptr<BundleMmap> m;
        BundleLoadOptions o{};
        o.wire_weights_on_start   = false;
        o.verify_xxh64_checksums  = true;
        Status st = BundleMmap::load(dir + "/p6_v2.dynamo", nullptr, o, &m);
        if (!st.ok()) std::fprintf(stderr, "  v2 load: %s\n", st.message.c_str());
        TEST_ASSERT(st.ok(), "v2 bundle with reserved[40] garbage loads unchanged");
        TEST_ASSERT(m->info().family == ModelFamily::Qwen4 && m->find_tensor("ple.table")->unwired, "v2 identity");
        for (const auto& t : m->tensors()) {
            TEST_ASSERT(t.desc.quant_kind <= 12 && static_cast<uint8_t>(t.desc.reserved[1]) == 0xBE, "v2 reserved[40] preserved");
        }
    } else {
        std::printf("  (v2 load skipped: simdjson unavailable)\n");
    }

    // (b) Python-packed overlays == C++ views, byte for byte.
    const auto gold = python_meta_golden();
    if (gold.empty()) {
        std::printf("  -> overlay parity SKIP (python3 unavailable)\n");
        return;
    }
    TEST_ASSERT(gold.size() == 6, "six golden overlays from fitq_format.py");
    auto cpp_dq = [](uint8_t bits, uint8_t sdt, uint8_t rin, uint8_t rout, uint8_t sm, uint8_t flags, uint64_t seed, uint32_t sidx,
                     uint32_t grp, float dkl) {
        DynamoQMeta m{};
        m.magic = kDynamoQMetaMagic; m.meta_version = 1; m.bits = bits; m.scale_dtype = sdt; m.rot_in_log2 = rin;
        m.rot_out_log2 = rout; m.sign_mode = sm; m.pack_order = 0; m.flags = flags; m.sign_seed = seed;
        m.sign_tensor_index = sidx; m.act_group_id = grp; m.calib_dkl = dkl;
        return m;
    };
    auto cpp_fq = [](FitqCode code, uint16_t rin, uint16_t rout, float unit, uint32_t sidx) {
        FitqMeta m{};
        m.magic = kFitqMetaMagic; m.meta_version = 1; m.code = static_cast<uint8_t>(code); m.rot_in = rin; m.rot_out = rout;
        m.unit = unit; m.sign_tensor_index = sidx;
        return m;
    };
    const DynamoQMeta dq[3] = {cpp_dq(4, 2, 7, 0, 1, 0x5, 0, 1234, 77, 0.125f), cpp_dq(8, 1, 8, 0, 2, 0x2, 0x0123456789ABCDEFULL, 0xFFFFFFFFu, 3, -1.5f),
                               cpp_dq(2, 2, 0, 0, 0, 0, 0, 0xFFFFFFFFu, 0, 0.0f)};
    const FitqMeta fq[3] = {cpp_fq(FitqCode::T6, 2048, 128, 0.036778420209884644f, 42), cpp_fq(FitqCode::Plain8, 256, 1, 1.0f, 0xFFFFFFFFu),
                            cpp_fq(FitqCode::Int8Row, 0, 0, 1.0f, 0xFFFFFFFFu)};
    for (int i = 0; i < 3; ++i) {
        TEST_ASSERT(gold[static_cast<size_t>(i)] == "dq" + std::to_string(i) + " " + hex_of(&dq[i], sizeof(DynamoQMeta)), "DynamoQMeta Python == C++");
        TEST_ASSERT(gold[static_cast<size_t>(3 + i)] == "fq" + std::to_string(i) + " " + hex_of(&fq[i], sizeof(FitqMeta)), "FitqMeta Python == C++");
    }
    // C++ view of a descriptor whose reserved[40] holds the Python bytes.
    DynamoTensorDesc d{};
    for (size_t i = 0; i < 40; ++i) {
        const std::string h = gold[3].substr(4 + 2 * i, 2);
        d.reserved[i] = static_cast<uint8_t>(std::stoul(h, nullptr, 16));
    }
    const FitqMeta view = fitq_meta(d);
    TEST_ASSERT(view.magic == kFitqMetaMagic && view.code == static_cast<uint8_t>(FitqCode::T6) && view.rot_in == 2048 &&
                    view.rot_out == 128 && view.sign_tensor_index == 42 && view.unit == 0.036778420209884644f,
                "fitq_meta(desc) decodes the Python overlay");
    std::printf("  -> PASS\n");
}

void write_dq_meta(DynamoTensorDesc& d, const DynamoQMeta& m) {
    std::memcpy(d.reserved, &m, sizeof(m));
}

DynamoTensorDesc make_valid_dq_desc(QuantKind qk, uint64_t n = 512, uint64_t k = 2048, uint16_t g = 128) {
    DynamoTensorDesc d{};
    std::snprintf(d.name, sizeof(d.name), "dq.test.%u", static_cast<unsigned>(qk));
    d.quant_kind   = static_cast<uint16_t>(qk);
    d.ndim         = 2;
    d.layout_flags = kLayoutNaxNativePacked;
    d.shape[0]     = n;
    d.shape[1]     = k;
    d.scalar_scale = 1.0f;

    DynamoQMeta m{};
    m.magic             = kDynamoQMetaMagic;
    m.meta_version      = 1;
    m.scale_dtype       = static_cast<uint8_t>(DType::F16);
    m.rot_out_log2      = 0;
    m.sign_mode         = 2;
    m.pack_order        = 0;
    m.flags             = kDynamoQFlagSymmetric | kDynamoQFlagWeightHasInvB;
    m.sign_seed         = 0x0123456789ABCDEFULL;
    m.sign_tensor_index = 0xFFFFFFFFu;
    m.act_group_id      = 7;
    m.calib_dkl         = 0.015625f;

    switch (qk) {
        case QuantKind::DynamoQ_WHT_Int8:
            d.dtype       = static_cast<uint16_t>(DType::I8);
            d.group_size  = g;
            d.byte_length = n * k;
            d.aux_bytes   = n * (k / g) * 2;
            m.bits        = 8;
            m.rot_in_log2 = 7;
            break;
        case QuantKind::DynamoQ_WHT_Int4:
            d.dtype       = static_cast<uint16_t>(DType::I4_PACKED);
            d.group_size  = g;
            d.byte_length = n * (k / 2);
            d.aux_bytes   = n * (k / g) * 2;
            m.bits        = 4;
            m.rot_in_log2 = 7;
            break;
        case QuantKind::DynamoQ_WHT_Int2:
            d.dtype       = static_cast<uint16_t>(DType::I2_PACKED);
            d.group_size  = g;
            d.byte_length = n * (k / 4);
            d.aux_bytes   = n * (k / g) * 2;
            m.bits        = 2;
            m.rot_in_log2 = 7;
            break;
        case QuantKind::DynamoQ_Row_Int4:
            d.dtype       = static_cast<uint16_t>(DType::I4_PACKED);
            d.group_size  = 0;
            d.byte_length = n * (k / 2);
            d.aux_bytes   = n * 2;
            m.bits        = 4;
            m.rot_in_log2 = 0;
            m.sign_mode   = 0;
            m.flags       = kDynamoQFlagSymmetric;
            m.sign_seed   = 0;
            break;
        default:
            break;
    }
    write_dq_meta(d, m);
    return d;
}

void test_validate_dynamoq_meta() {
    std::printf("[TEST 10] validate_dynamoq_meta (4 DynamoQ kinds, non-DynamoQ ignore, 40B Python parity)...\n");

    auto expect_ok = [](const DynamoTensorDesc& d, uint32_t nt, const char* what) {
        const Status st = validate_dynamoq_meta(d, nt);
        if (!st.ok()) {
            std::fprintf(stderr, "  unexpected failure '%s': code=%d msg=%s\n", what,
                         static_cast<int>(st.code), st.message.c_str());
        }
        TEST_ASSERT(st.ok(), what);
    };
    auto expect_err = [](const DynamoTensorDesc& d, uint32_t nt, const char* what) {
        const Status st = validate_dynamoq_meta(d, nt);
        if (st.ok() || st.code != ErrorCode::FormatError) {
            std::fprintf(stderr, "  expected FormatError '%s': ok=%d code=%d msg=%s\n", what,
                         st.ok() ? 1 : 0, static_cast<int>(st.code), st.message.c_str());
        }
        TEST_ASSERT(!st.ok() && st.code == ErrorCode::FormatError, what);
    };

    // 1. quant_kind <= 12 (and >= 17) never inspects reserved[40] or DynamoQ shape invariants.
    for (uint16_t qk : {uint16_t(0), uint16_t(1), uint16_t(2), uint16_t(3), uint16_t(4), uint16_t(5), uint16_t(6),
                        uint16_t(7), uint16_t(8), uint16_t(9), uint16_t(10), uint16_t(11), uint16_t(12),
                        uint16_t(17), uint16_t(18), uint16_t(19), uint16_t(20), uint16_t(0xFFFFu)}) {
        DynamoTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "legacy.%u", static_cast<unsigned>(qk));
        d.quant_kind  = qk;
        d.ndim        = 1;
        d.shape[0]    = 0;
        d.byte_length = 777;
        for (size_t i = 0; i < sizeof(d.reserved); ++i) {
            d.reserved[i] = static_cast<uint8_t>(0xDEADBEEFu >> (8 * (i & 3)));
        }
        expect_ok(d, 0, "non-DynamoQ quant_kind ignores reserved[40] garbage");
    }

    // 2. Exact 40-byte binary parity against a known Python-packed `DynamoQMeta` byte vector:
    //    pack_dynamoq_meta(bits=4, scale_dtype=2, rot_in_log2=7, rot_out_log2=0, sign_mode=2,
    //                      pack_order=0, flags=0x07, sign_seed=0x0123456789ABCDEF,
    //                      sign_tensor_index=0xFFFFFFFF, act_group_id=0x11223344, calib_dkl=0.125)
    const uint8_t kKnownPyDqVec[40] = {
        0x44, 0x51, 0x4D, 0x31,                          // magic 'DQM1' = 0x314D5144
        0x01,                                            // meta_version = 1
        0x04,                                            // bits = 4
        0x02,                                            // scale_dtype = F16 (2)
        0x07,                                            // rot_in_log2 = 7
        0x00,                                            // rot_out_log2 = 0
        0x02,                                            // sign_mode = 2
        0x00,                                            // pack_order = 0
        0x07,                                            // flags = 0x07
        0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01,  // sign_seed = 0x0123456789ABCDEF
        0xFF, 0xFF, 0xFF, 0xFF,                          // sign_tensor_index = 0xFFFFFFFF
        0x44, 0x33, 0x22, 0x11,                          // act_group_id = 0x11223344
        0x00, 0x00, 0x00, 0x3E,                          // calib_dkl = 0.125f (IEEE-754 0x3E000000)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // reserved[8]
    };
    {
        DynamoTensorDesc d = make_valid_dq_desc(QuantKind::DynamoQ_WHT_Int4, 256, 1024, 128);
        std::memcpy(d.reserved, kKnownPyDqVec, sizeof(kKnownPyDqVec));
        const DynamoQMeta decoded = dynamoq_meta(d);
        TEST_ASSERT(std::memcmp(&decoded, kKnownPyDqVec, 40) == 0, "40B binary roundtrip matches known Python vector");
        TEST_ASSERT(decoded.magic == kDynamoQMetaMagic && decoded.meta_version == 1 && decoded.bits == 4 &&
                        decoded.scale_dtype == static_cast<uint8_t>(DType::F16) && decoded.rot_in_log2 == 7 &&
                        decoded.rot_out_log2 == 0 && decoded.sign_mode == 2 && decoded.pack_order == 0 &&
                        decoded.flags == 0x07 && decoded.sign_seed == 0x0123456789ABCDEFULL &&
                        decoded.sign_tensor_index == 0xFFFFFFFFu && decoded.act_group_id == 0x11223344u &&
                        decoded.calib_dkl == 0.125f,
                    "known Python vector decodes to exact DynamoQMeta fields");
        expect_ok(d, 10, "known Python vector validates cleanly");
    }

    // 3. Valid configurations across all 4 DynamoQ kinds.
    for (QuantKind qk : {QuantKind::DynamoQ_WHT_Int8, QuantKind::DynamoQ_WHT_Int4, QuantKind::DynamoQ_WHT_Int2}) {
        for (uint16_t g : {uint16_t(64), uint16_t(128)}) {
            for (uint8_t rin : {uint8_t(7), uint8_t(8)}) {
                for (DType sdt : {DType::F16, DType::BF16}) {
                    DynamoTensorDesc d = make_valid_dq_desc(qk, 64, 256, g);
                    DynamoQMeta m      = dynamoq_meta(d);
                    m.rot_in_log2      = rin;
                    m.scale_dtype      = static_cast<uint8_t>(sdt);

                    // sign_mode 0
                    m.sign_mode         = 0;
                    m.sign_tensor_index = 0xFFFFFFFFu;
                    write_dq_meta(d, m);
                    expect_ok(d, 0, "WHT valid sign_mode=0");

                    // sign_mode 1
                    m.sign_mode         = 1;
                    m.sign_tensor_index = 4;
                    write_dq_meta(d, m);
                    expect_ok(d, 5, "WHT valid sign_mode=1");

                    // sign_mode 2
                    m.sign_mode         = 2;
                    m.sign_tensor_index = 0xFFFFFFFFu;
                    write_dq_meta(d, m);
                    expect_ok(d, 5, "WHT valid sign_mode=2");
                }
            }
        }
    }
    {
        DynamoTensorDesc row = make_valid_dq_desc(QuantKind::DynamoQ_Row_Int4, 65536, 128);
        expect_ok(row, 1, "DynamoQ_Row_Int4 valid [65536, 128]");
        DynamoTensorDesc row_min = make_valid_dq_desc(QuantKind::DynamoQ_Row_Int4, 1, 2);
        expect_ok(row_min, 0, "DynamoQ_Row_Int4 valid [1, 2]");
    }

    // 4. Common overlay & shape rejections.
    {
        const DynamoTensorDesc base = make_valid_dq_desc(QuantKind::DynamoQ_WHT_Int4);
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.magic = kFitqMetaMagic; write_dq_meta(d, m); expect_err(d, 8, "bad magic"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.meta_version = 0; write_dq_meta(d, m); expect_err(d, 8, "meta_version 0"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.meta_version = 2; write_dq_meta(d, m); expect_err(d, 8, "meta_version 2"); }
        for (size_t i = 0; i < 8; ++i) {
            DynamoTensorDesc d = base;
            DynamoQMeta m      = dynamoq_meta(d);
            m.reserved[i]      = 1;
            write_dq_meta(d, m);
            expect_err(d, 8, "nonzero DynamoQMeta::reserved byte");
        }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.pack_order = 1; write_dq_meta(d, m); expect_err(d, 8, "pack_order != 0"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.flags = 0; write_dq_meta(d, m); expect_err(d, 8, "flags missing symmetric"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.flags = kDynamoQFlagWeightHasInvB; write_dq_meta(d, m); expect_err(d, 8, "flags without symmetric bit"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.rot_out_log2 = 7; write_dq_meta(d, m); expect_err(d, 8, "rot_out_log2 != 0"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.scale_dtype = static_cast<uint8_t>(DType::F32); write_dq_meta(d, m); expect_err(d, 8, "scale_dtype F32"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.scale_dtype = static_cast<uint8_t>(DType::FP8_E4M3); write_dq_meta(d, m); expect_err(d, 8, "scale_dtype FP8"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 0; m.sign_tensor_index = 0; write_dq_meta(d, m); expect_err(d, 8, "sign_mode 0 with index"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 2; m.sign_tensor_index = 0; write_dq_meta(d, m); expect_err(d, 8, "sign_mode 2 with index"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 1; m.sign_tensor_index = 0xFFFFFFFFu; write_dq_meta(d, m); expect_err(d, 8, "sign_mode 1 NO_INDEX"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 1; m.sign_tensor_index = 8; write_dq_meta(d, m); expect_err(d, 8, "sign_mode 1 index == num_tensors"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 1; m.sign_tensor_index = 0; write_dq_meta(d, m); expect_err(d, 0, "sign_mode 1 empty table"); }
        { DynamoTensorDesc d = base; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 3; write_dq_meta(d, m); expect_err(d, 8, "sign_mode 3"); }
        { DynamoTensorDesc d = base; d.ndim = 1; expect_err(d, 8, "ndim 1"); }
        { DynamoTensorDesc d = base; d.ndim = 3; expect_err(d, 8, "ndim 3"); }
        { DynamoTensorDesc d = base; d.shape[0] = 0; expect_err(d, 8, "N == 0"); }
        { DynamoTensorDesc d = base; d.shape[1] = 0; expect_err(d, 8, "K == 0"); }
    }

    // 5. Kind-specific rejections + 64-bit overflow wrap-around rejections.
    {
        const DynamoTensorDesc b8 = make_valid_dq_desc(QuantKind::DynamoQ_WHT_Int8);
        { DynamoTensorDesc d = b8; DynamoQMeta m = dynamoq_meta(d); m.bits = 4; write_dq_meta(d, m); expect_err(d, 8, "Int8 bits=4"); }
        { DynamoTensorDesc d = b8; d.dtype = static_cast<uint16_t>(DType::U8); expect_err(d, 8, "Int8 dtype=U8"); }
        { DynamoTensorDesc d = b8; DynamoQMeta m = dynamoq_meta(d); m.rot_in_log2 = 0; write_dq_meta(d, m); expect_err(d, 8, "Int8 rot_in_log2=0"); }
        { DynamoTensorDesc d = b8; DynamoQMeta m = dynamoq_meta(d); m.rot_in_log2 = 6; write_dq_meta(d, m); expect_err(d, 8, "Int8 rot_in_log2=6"); }
        { DynamoTensorDesc d = b8; d.group_size = 32; expect_err(d, 8, "Int8 group_size=32"); }
        { DynamoTensorDesc d = b8; d.shape[1] = 192; d.byte_length = d.shape[0] * 192; expect_err(d, 8, "Int8 K % 128 != 0"); }
        { DynamoTensorDesc d = b8; d.byte_length -= 1; expect_err(d, 8, "Int8 bad byte_length"); }
        { DynamoTensorDesc d = b8; d.aux_bytes -= 2; expect_err(d, 8, "Int8 bad aux_bytes"); }
        { DynamoTensorDesc d = b8; d.shape[0] = (1ULL << 56); d.shape[1] = 256; d.byte_length = 0; d.aux_bytes = (1ULL << 58); expect_err(d, 8, "Int8 N*K overflow"); }
    }
    {
        const DynamoTensorDesc b4 = make_valid_dq_desc(QuantKind::DynamoQ_WHT_Int4);
        { DynamoTensorDesc d = b4; DynamoQMeta m = dynamoq_meta(d); m.bits = 8; write_dq_meta(d, m); expect_err(d, 8, "Int4 bits=8"); }
        { DynamoTensorDesc d = b4; d.dtype = static_cast<uint16_t>(DType::U4_PACKED); expect_err(d, 8, "Int4 dtype=U4_PACKED"); }
        { DynamoTensorDesc d = b4; DynamoQMeta m = dynamoq_meta(d); m.rot_in_log2 = 9; write_dq_meta(d, m); expect_err(d, 8, "Int4 rot_in_log2=9"); }
        { DynamoTensorDesc d = b4; d.group_size = 256; expect_err(d, 8, "Int4 group_size=256"); }
        { DynamoTensorDesc d = b4; d.shape[1] = 192; d.byte_length = d.shape[0] * 96; expect_err(d, 8, "Int4 K % 128 != 0"); }
        { DynamoTensorDesc d = b4; d.byte_length = b4.shape[0] * b4.shape[1]; expect_err(d, 8, "Int4 bad byte_length"); }
        { DynamoTensorDesc d = b4; d.aux_bytes += 2; expect_err(d, 8, "Int4 bad aux_bytes"); }
        { DynamoTensorDesc d = b4; d.shape[0] = (1ULL << 57); d.shape[1] = 256; d.byte_length = 0; expect_err(d, 8, "Int4 N*(K/2) overflow"); }
    }
    {
        const DynamoTensorDesc b2 = make_valid_dq_desc(QuantKind::DynamoQ_WHT_Int2);
        { DynamoTensorDesc d = b2; DynamoQMeta m = dynamoq_meta(d); m.bits = 4; write_dq_meta(d, m); expect_err(d, 8, "Int2 bits=4"); }
        { DynamoTensorDesc d = b2; d.dtype = static_cast<uint16_t>(DType::I4_PACKED); expect_err(d, 8, "Int2 dtype=I4_PACKED"); }
        { DynamoTensorDesc d = b2; DynamoQMeta m = dynamoq_meta(d); m.rot_in_log2 = 0; write_dq_meta(d, m); expect_err(d, 8, "Int2 rot_in_log2=0"); }
        { DynamoTensorDesc d = b2; d.group_size = 0; expect_err(d, 8, "Int2 group_size=0"); }
        { DynamoTensorDesc d = b2; d.shape[1] = 192; d.byte_length = d.shape[0] * 48; expect_err(d, 8, "Int2 K % 128 != 0"); }
        { DynamoTensorDesc d = b2; d.byte_length += 1; expect_err(d, 8, "Int2 bad byte_length"); }
        { DynamoTensorDesc d = b2; d.aux_bytes = 0; expect_err(d, 8, "Int2 bad aux_bytes"); }
        { DynamoTensorDesc d = b2; d.shape[0] = (1ULL << 58); d.shape[1] = 256; d.byte_length = 0; expect_err(d, 8, "Int2 N*(K/4) overflow"); }
    }
    {
        const DynamoTensorDesc br = make_valid_dq_desc(QuantKind::DynamoQ_Row_Int4, 1024, 128);
        { DynamoTensorDesc d = br; DynamoQMeta m = dynamoq_meta(d); m.bits = 8; write_dq_meta(d, m); expect_err(d, 8, "Row_Int4 bits=8"); }
        { DynamoTensorDesc d = br; d.dtype = static_cast<uint16_t>(DType::I8); expect_err(d, 8, "Row_Int4 dtype=I8"); }
        { DynamoTensorDesc d = br; DynamoQMeta m = dynamoq_meta(d); m.rot_in_log2 = 7; write_dq_meta(d, m); expect_err(d, 8, "Row_Int4 rot_in_log2=7"); }
        { DynamoTensorDesc d = br; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 1; m.sign_tensor_index = 0; write_dq_meta(d, m); expect_err(d, 8, "Row_Int4 sign_mode=1"); }
        { DynamoTensorDesc d = br; DynamoQMeta m = dynamoq_meta(d); m.sign_mode = 2; m.sign_tensor_index = 0xFFFFFFFFu; write_dq_meta(d, m); expect_err(d, 8, "Row_Int4 sign_mode=2"); }
        { DynamoTensorDesc d = br; DynamoQMeta m = dynamoq_meta(d); m.scale_dtype = static_cast<uint8_t>(DType::BF16); write_dq_meta(d, m); expect_err(d, 8, "Row_Int4 scale_dtype=BF16"); }
        { DynamoTensorDesc d = br; d.shape[1] = 127; d.byte_length = 1024 * 63; expect_err(d, 8, "Row_Int4 odd K"); }
        { DynamoTensorDesc d = br; d.byte_length -= 1; expect_err(d, 8, "Row_Int4 bad byte_length"); }
        { DynamoTensorDesc d = br; d.aux_bytes = 1024 * 4; expect_err(d, 8, "Row_Int4 bad aux_bytes"); }
        { DynamoTensorDesc d = br; d.shape[0] = (1ULL << 63); d.shape[1] = 2; d.byte_length = (1ULL << 63); d.aux_bytes = 0; expect_err(d, 8, "Row_Int4 N*2 aux overflow"); }
    }
    std::printf("  -> PASS\n");
}

std::string scratch_dir(const char* argv0) {
    if (const char* e = std::getenv("DYNAMO_TEST_SCRATCH_DIR"); e && e[0]) return e;
    std::filesystem::path p(argv0 ? argv0 : "");
    std::filesystem::path base = p.has_parent_path() ? p.parent_path() : std::filesystem::current_path();
    return (base / "test_format_scratch").string();
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::printf("=== dynamo_format (`.dynamo` v1/v2) test suite ===\n");
    const std::string dir = scratch_dir(argv[0]);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    TEST_ASSERT(!ec, "create scratch dir");

    test_hashes();
    test_decode_header();
    test_json_meta();
    test_v1_load(dir);
    test_v2_load(dir);
    test_load_rejections(dir);
    test_many_shards(dir);
    test_real_v1_bundle();
    test_frozen_layout_p6(dir);
    test_validate_dynamoq_meta();

    std::filesystem::remove_all(dir, ec);
    std::printf("=== ALL test_format SUITES PASSED ===\n");
    return 0;
}

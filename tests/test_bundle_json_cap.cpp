// tests/test_bundle_json_cap.cpp — deterministic-seed property tests: peek_bundle_info (the header + JSON stage shared
// with BundleMmap::load) rejects oversized JSON metadata and malformed v1 / v2 layouts BEFORE sizing json_meta.

#include "format/bundle_mmap.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <new>
#include <random>
#include <string>
#include <unistd.h>

namespace {
size_t g_max_alloc = 0;  // largest single operator new request since the last reset
}

void* operator new(std::size_t n) {
    g_max_alloc = std::max(g_max_alloc, n);
    if (void* p = std::malloc(n != 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace dynamo;

constexpr uint64_t kCap = armature::format::kMaxJsonMetaBytes;
constexpr uint64_t kAlign = 16384;

int g_failures = 0;

#define R3_CHECK(cond, msg)                                                                          \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg).c_str(), #cond); \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

uint64_t align_up(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

DynamoHeader base_header(uint32_t version, uint64_t json_bytes) {
    DynamoHeader h{};
    std::memcpy(h.magic, kDynamoMagic, sizeof(kDynamoMagic));
    h.format_version   = version;
    h.header_size      = 4096;
    h.tensor_desc_size = 256;
    h.table_offset     = 4096;
    h.json_meta_offset = json_bytes > 0 ? 4096 : 0;
    h.json_meta_bytes  = json_bytes;
    h.data_offset      = align_up(4096 + json_bytes);
    h.data_bytes       = kAlign;
    h.total_file_bytes = h.data_offset + h.data_bytes;
    if (version != 1) {
        h.model_family   = static_cast<uint16_t>(ModelFamily::Qwen4);
        h.tokenizer_kind = 2;
    }
    return h;
}

// Sparse file of total_file_bytes (never more than kMaxFile) holding only the header.
Status peek(const std::string& path, const DynamoHeader& h) {
    constexpr uint64_t kMaxFile = 2 * kCap;
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    const uint64_t size = std::clamp<uint64_t>(h.total_file_bytes, 4096, kMaxFile);
    if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(size)) != 0 ||
        ::pwrite(fd, &h, sizeof(h), 0) != static_cast<ssize_t>(sizeof(h))) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
    ::close(fd);
    BundleInfo info{};
    g_max_alloc = 0;
    return peek_bundle_info(path, &info);
}

void expect_layout_reject(const std::string& path, const DynamoHeader& h, const std::string& what) {
    const Status st = peek(path, h);
    R3_CHECK(!st.ok() && st.code == ErrorCode::FormatError, what + ": " + st.message);
    R3_CHECK(st.message.find("validate_bundle_layout") != std::string::npos, what + ": " + st.message);
    R3_CHECK(g_max_alloc < (1u << 20), what + ": allocated " + std::to_string(g_max_alloc));
}

}  // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("dynamo_json_cap_" + std::to_string(::getpid()) + ".dynamo")).string();
    std::mt19937_64 rng(0x5EC3B001ull);

    for (uint32_t version : {1u, 2u}) {
        const std::string v = "v" + std::to_string(version);
        // Over the cap: fitting below data_offset (file really is that large), and reaching past data_offset.
        for (int t = 0; t < 24; ++t) {
            const uint64_t n = kCap + 1 + (t == 0 ? 0 : rng() % (1u << 20));
            DynamoHeader h = base_header(version, n);
            expect_layout_reject(path, h, v + " json > cap, below data_offset");
            h = base_header(version, 16);
            h.json_meta_bytes = t % 2 ? n : ~0ull - (rng() % 8192);
            expect_layout_reject(path, h, v + " json > cap, past data_offset");
        }
        // Other malformed layouts.
        for (int t = 0; t < 200; ++t) {
            const uint64_t json = 1 + rng() % 4000;
            DynamoHeader h = base_header(version, json);
            const char* what = "";
            switch (t % 6) {
                case 0: what = "table_bytes mismatch"; h.num_tensors = 1 + uint32_t(rng() % 8); break;
                case 1: what = "json inside header"; h.json_meta_offset = rng() % 4096; break;
                case 2: what = "json past data_offset"; h.json_meta_offset = h.data_offset - json + 1 + rng() % 4096; break;
                case 3: what = "json offset wraps"; h.json_meta_offset = ~0ull - rng() % json; break;
                case 4:
                    what = "table overlaps json";
                    h.num_tensors = 1;
                    h.table_bytes = 256;
                    h.table_offset = 4096 + rng() % json;
                    break;
                default:
                    what = "table overlaps data";
                    h.num_tensors = 4;
                    h.table_bytes = 1024;
                    h.table_offset = h.data_offset - rng() % 1024;
                    break;
            }
            expect_layout_reject(path, h, v + " " + what);
        }
    }

    // Controls: valid v1 layouts load, including JSON exactly at the cap; a valid v2 header passes the layout gate.
    for (uint64_t n : {uint64_t{0}, uint64_t{1}, uint64_t{4096}, kCap}) {
        const Status st = peek(path, base_header(1, n));
        R3_CHECK(st.ok(), "v1 json=" + std::to_string(n) + ": " + st.message);
    }
    const Status v2 = peek(path, base_header(2, 64));
    R3_CHECK(v2.message.find("validate_bundle_layout") == std::string::npos, "v2 control: " + v2.message);

    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "=== test_bundle_json_cap FAILED (%d) ===\n", g_failures);
        return 1;
    }
    std::printf("=== test_bundle_json_cap PASSED ===\n");
    return 0;
}

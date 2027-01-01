// tests/muse_glimmer/test_mg_r3_safety.cpp — security regression & deterministic-seed property tests:
//   MgStateCodec::restore section bounds (no uint64 wrap of offset + bytes) and the strict unsigned env parser.

#include "models/muse_glimmer/mg_constants.hpp"
#include "models/muse_glimmer/mg_kv_state.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::muse_glimmer;

int g_failures = 0;

#define MG_R3_CHECK(cond, msg)                                                                 \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void test_env_parser() {
    MG_R3_CHECK(!mg_parse_u32(nullptr).has_value() && mg_parse_gqa_ht_cap(nullptr) == 0u, "unset");
    for (const char* bad : {"", "-1", "-0", "+4", " 4", "4 ", "4x", "x4", "0x10", "1e1", "4.0", "4,8",
                            "4294967296", "18446744073709551616", "99999999999999999999"}) {
        MG_R3_CHECK(!mg_parse_u32(bad).has_value(), bad);
        MG_R3_CHECK(mg_parse_gqa_ht_cap(bad) == 0u, bad);
    }
    MG_R3_CHECK(mg_parse_u32("0") == 0u && mg_parse_u32("4294967295") == 4294967295u, "range ends");
    for (uint32_t ht : {2u, 4u, 8u, 16u}) {
        MG_R3_CHECK(mg_parse_gqa_ht_cap(std::to_string(ht).c_str()) == ht, "valid HT");
    }
    for (const char* other : {"0", "1", "3", "5", "12", "32", "4294967295"}) {
        MG_R3_CHECK(mg_parse_gqa_ht_cap(other) == 0u, other);
    }

    std::mt19937_64 rng(0x5EC3B002ull);
    const std::string alphabet = "00112345678899999- +xXe.";
    for (int t = 0; t < 4000; ++t) {
        std::string s(rng() % 13, '0');
        for (char& c : s) c = alphabet[rng() % alphabet.size()];
        bool digits = !s.empty();
        uint64_t v = 0;
        for (char c : s) {
            digits = digits && c >= '0' && c <= '9';
            if (digits) v = v * 10 + uint64_t(c - '0');
        }
        const bool ok = digits && v <= 0xFFFFFFFFull;
        const auto got = mg_parse_u32(s.c_str());
        MG_R3_CHECK(got.has_value() == ok && (!ok || *got == v), s.c_str());
        const uint32_t ht = (ok && (v == 2 || v == 4 || v == 8 || v == 16)) ? uint32_t(v) : 0u;
        MG_R3_CHECK(mg_parse_gqa_ht_cap(s.c_str()) == ht, s.c_str());
    }
    std::printf("[PASS] test_env_parser\n");
}

int test_restore_bounds() {
    std::unique_ptr<MetalDevice> dev;
    if (!MetalDevice::create(&dev).ok()) return 77;
    std::unique_ptr<MetalCommandStream> stream;
    if (!MetalCommandStream::create(*dev, 16, &stream).ok()) return 77;

    MgRingGeometry g;
    g.window = 64;
    g.capacity = 96;
    g.num_swa = 2;
    g.kv_dim = 256;
    g.max_rows = 32;
    g.table_len = 64;
    std::unique_ptr<MgSlotState> st;
    MG_R3_CHECK(MgSlotState::create(*dev, g, &st).ok(), "slot state");
    if (!st) return 1;

    MgStateCodec codec(MgConfig{}, g, 32);
    SequenceKVState slot;
    slot.family = st.get();
    slot.seq_len = 128;

    std::mt19937_64 rng(0x5EC3B003ull);
    const size_t ring = st->swa_k.size;
    auto* kr = static_cast<uint8_t*>(st->swa_k.host_ptr);
    auto* vr = static_cast<uint8_t*>(st->swa_v.host_ptr);
    for (size_t i = 0; i < ring; ++i) {
        kr[i] = uint8_t(rng());
        vr[i] = uint8_t(rng());
    }
    RecurrentStateSnapshot snap;
    MG_R3_CHECK(codec.capture(slot, *stream, 128, &snap).ok(), "capture");
    MG_R3_CHECK(codec.restore(slot, *stream, snap, 128).ok(), "untouched snapshot restores");

    const SnapshotSectionDesc good = snap.sections[0];
    const uint64_t size = snap.payload.size;
    const std::vector<uint8_t> k_before(kr, kr + ring), v_before(vr, vr + ring);
    st->df_lo = st->df_len = 7;
    for (int t = 0; t < 600; ++t) {
        SnapshotSectionDesc d = good;
        switch (t % 6) {
            case 0: d.offset = ~0ull - d.bytes + 1u; break;  // offset + bytes == 0
            case 1: d.offset = ~0ull - rng() % d.bytes; break;  // wraps into the payload
            case 2: d.offset = size - d.bytes + 1u + rng() % 65536u; break;
            case 3: d.offset = size + 1u + rng() % 65536u; break;
            case 4: d.bytes = ~0ull - rng() % 65536u; break;
            default: d.bytes += 1u + rng() % 65536u; break;
        }
        snap.sections[0] = d;
        const Status s = codec.restore(slot, *stream, snap, 128);
        MG_R3_CHECK(!s.ok(), "bad section rejected");
    }
    MG_R3_CHECK(std::memcmp(kr, k_before.data(), ring) == 0 && std::memcmp(vr, v_before.data(), ring) == 0,
                "rejected restores leave the rings untouched");
    MG_R3_CHECK(st->df_lo == 7 && st->df_len == 7, "rejected restores leave drafter bookkeeping untouched");

    // a payload shorter than the section is rejected too
    snap.sections[0] = good;
    for (int t = 0; t < 100; ++t) {
        snap.payload.size = rng() % (good.offset + good.bytes);
        if (snap.payload.size == 0) continue;
        MG_R3_CHECK(!codec.restore(slot, *stream, snap, 128).ok(), "short payload rejected");
    }
    snap.payload.size = size;
    MG_R3_CHECK(codec.restore(slot, *stream, snap, 128).ok(), "restored snapshot is valid again");
    std::printf("[PASS] test_restore_bounds\n");
    return 0;
}

}  // namespace

int main() {
    test_env_parser();
    const int rc = test_restore_bounds();
    if (g_failures != 0 || rc == 1) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    return rc;
}

// tests/test_format_fitq.cpp — FITQ v1.0 container, code table, dual-fd residency (spec §5.3 P5a).
//
//   code_table      kFitqCodeSpecs / FitqTraits vs an independent copy of the reference values
//   container       valid synthetic .fitq (all 7 codes, plain8, int8row, exact, signs) + corruption matrix
//   open_any        magic sniffing: "DYNAMO01" / "FITQ" / garbage, peek_any_bundle_info
//   dual_fd         synthetic cases (i)-(vi) + span/waste limits + debug_fd_policy() (device == nullptr and a real
//                   MetalDevice when one exists)
//   real_assets     the two staged .fitq files (skipped only when absent)
//   grep_gate       src/format/fitq_* contains no family tensor-name literals

#include "dynamo/metal_ctx.hpp"
#include "format/fitq_codes.hpp"
#include "format/fitq_container.hpp"
#include "format/hash.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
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

constexpr uint64_t kPg = 16384;

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

#define EXPECT_OK(st)                                                                                     \
    do {                                                                                                  \
        const Status _s = (st);                                                                           \
        if (!_s.ok()) std::fprintf(stderr, "  unexpected error: %s\n", _s.message.c_str());               \
        TEST_ASSERT(_s.ok(), "expected Ok: " #st);                                                        \
    } while (0)

#define EXPECT_FORMAT_ERR(st, needle)                                                                     \
    do {                                                                                                  \
        const Status _s = (st);                                                                           \
        if (_s.ok() || _s.code != ErrorCode::FormatError || !contains(_s.message, needle)) {              \
            std::fprintf(stderr, "  got code=%d msg='%s'\n", static_cast<int>(_s.code), _s.message.c_str()); \
        }                                                                                                 \
        TEST_ASSERT(!_s.ok() && _s.code == ErrorCode::FormatError && contains(_s.message, needle),        \
                    "expected FormatError containing '" needle "': " #st);                                \
    } while (0)

// ============================================================================
// 1. Code table
// ============================================================================
void test_code_table() {
    std::printf("[TEST 1] FITQ code table vs reference values...\n");
    struct Ref {
        const char* name;
        uint32_t L, kS, W;
        int32_t centre256;
        uint32_t kS_c, f_bits;
        bool is_q2;
        uint32_t sc, delta, W_c, W_f;
    };
    static const Ref ref[7] = {
        {"t2", 32, 8, 16, 32347, 0, 0, false, 0, 0, 16, 0},   {"t2p5", 32, 10, 20, 32347, 0, 0, false, 0, 0, 20, 0},
        {"t3", 32, 12, 24, 32347, 0, 0, false, 0, 0, 24, 0},  {"t3p5", 24, 14, 28, 5376, 6, 2, true, 1, 4, 12, 16},
        {"t4", 32, 16, 32, 7296, 8, 2, false, 1, 4, 16, 16},  {"t5", 32, 20, 40, 29312, 8, 3, false, 4, 7, 16, 24},
        {"t6", 32, 24, 48, 28800, 8, 4, false, 4, 3, 16, 32},
    };
    for (uint32_t i = 0; i < 7; ++i) {
        const auto& s = format::kFitqCodeSpecs[i];
        const Ref&  r = ref[i];
        TEST_ASSERT(std::strcmp(s.name, r.name) == 0 && s.V == 4 && s.L == r.L && s.kS == r.kS && s.W == r.W &&
                        s.centre256 == r.centre256 && s.kS_c == r.kS_c && s.f_bits == r.f_bits && s.is_q2 == r.is_q2 &&
                        s.sc == r.sc && s.delta == r.delta && s.W_c == r.W_c && s.W_f == r.W_f,
                    "code spec equals reference");
        TEST_ASSERT(static_cast<uint32_t>(s.code) == i + 1 && format::fitq_code_from_name(r.name) == s.code, "code enum mapping");
        TEST_ASSERT(s.W == s.W_c + s.W_f && format::fitq_ring_words(s, 256) == s.W, "W = W_c + W_f; ring words");
        if (s.is_split()) {
            TEST_ASSERT(s.coarse_ring_bits() == 64 * s.kS_c, "B_c = 64 * kS_c");
        }
        TEST_ASSERT(s.bpw() == static_cast<double>(r.kS) / 4.0, "bits per weight");
        TEST_ASSERT(format::fitq_code_spec(s.code) == &s, "spec lookup");
    }
    TEST_ASSERT(format::kFitqKSyav[0] == 0x229C08B7u && format::kFitqKSyav[3] == 0xEF93FDEDu, "K_syav");
    TEST_ASSERT(format::kFitqK0[0] == 0xA4B0A0D3u && format::kFitqK0[3] == 0xED744423u, "K0");
    TEST_ASSERT(format::kFitqK1[0] == 0xCA260199u && format::kFitqK1[3] == 0x6764AA37u, "K1");
    TEST_ASSERT(format::fitq_code_spec(FitqCode::Plain8) == nullptr && format::fitq_code_spec(FitqCode::Unknown) == nullptr,
                "non-trellis codes have no spec");
    // SHA-256 known answers.
    TEST_ASSERT(format::sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    TEST_ASSERT(format::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    std::string long_msg(1000, 'a');
    TEST_ASSERT(format::sha256_hex(long_msg.data(), long_msg.size()) ==
                    "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
                "sha256 1000 x 'a' (multi-block)");
    std::printf("  -> PASS\n");
}

// ============================================================================
// 2. Synthetic .fitq builder
// ============================================================================
std::vector<uint8_t> pattern(uint32_t seed, size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(seed * 131u + i * 7u + (i >> 9) * 13u);
    return v;
}

std::vector<uint8_t> f16_ones(size_t count) {
    std::vector<uint8_t> v(count * 2);
    for (size_t i = 0; i < count; ++i) {
        v[2 * i]     = 0x00;
        v[2 * i + 1] = 0x3C;  // fp16 1.0
    }
    return v;
}

struct SPart {
    std::string          name;
    uint64_t             off = 0;  // relative to data_start
    std::vector<uint8_t> data;
};

struct SRec {
    std::string        name;
    std::string        tail;  // JSON members (no braces, no "parts")
    std::vector<SPart> parts; // code-point order by construction
};

struct BuildOpts {
    bool        page_align       = true;  // data_start % 16 KiB == 0 (header filler)
    bool        tamper_signature = false;
    bool        tamper_weights   = false;  // wrong weights_sha256, signature recomputed consistently
    std::string meta_extra;                // e.g. ,"model":{"model_type":"x"}
    uint64_t    poison_gap_off   = UINT64_MAX;  // payload offset of a gap byte to make non-zero
    uint64_t    sha_tamper_rec   = UINT64_MAX;  // index of a record whose tensor_sha256 is made wrong (consistently signed)
};

struct Built {
    uint64_t data_start = 0, header_bytes = 0, file_bytes = 0;
    std::vector<SRec> recs;
};

uint64_t align64(uint64_t v) { return (v + 63) / 64 * 64; }

struct Placer {
    uint64_t cur = 0;
    void put(SRec& r) {
        for (auto& p : r.parts) {
            p.off = cur;
            cur   = align64(cur + p.data.size());
        }
    }
    void skip_to(uint64_t off) { cur = std::max(cur, off); }
};

SRec exact_rec(const std::string& name, const std::string& role, size_t nbytes, uint32_t seed) {
    SRec r;
    r.name  = name;
    r.tail  = "\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"" + role + "\",\"shape\":[" + std::to_string(nbytes / 2) + "]";
    r.parts = {{"data", 0, pattern(seed, nbytes)}};
    return r;
}

SRec table_rec(const std::string& name, uint32_t R, uint32_t d, uint32_t seed) {
    SRec r;
    r.name  = name;
    r.tail  = "\"kind\":\"int8row\",\"layer\":-1,\"role\":\"table\",\"shape\":[" + std::to_string(R) + "," + std::to_string(d) + "]";
    r.parts = {{"scale", 0, f16_ones(R)}, {"u8", 0, pattern(seed, static_cast<size_t>(R) * d)}};
    return r;
}

SRec signs_rec(const std::string& name, uint32_t n, uint32_t block, uint32_t seed = 0) {
    SRec r;
    r.name = name;
    r.tail = "\"block\":" + std::to_string(block) + ",\"kind\":\"signs\",\"layer\":-1,\"n\":" + std::to_string(n) +
             ",\"role\":\"signs\",\"shape\":[" + std::to_string(n) + "]";
    std::vector<uint8_t> bits(4 * ((n + 31) / 32), 0);
    if (seed != 0) {
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = static_cast<uint8_t>(seed * 17u + i * 5u);
        if (n % 32 != 0) {  // clear the unused high bits of the last word
            const uint32_t keep = (1u << (n % 32)) - 1u;
            uint32_t       w    = 0;
            std::memcpy(&w, bits.data() + bits.size() - 4, 4);
            w &= keep;
            std::memcpy(bits.data() + bits.size() - 4, &w, 4);
        }
    }
    r.parts = {{"bits", 0, std::move(bits)}};
    return r;
}

SRec packed_rec(const std::string& name, const char* code, uint32_t N, uint32_t K, uint32_t rot_in, uint32_t rot_out,
                const std::string& sign_in, uint32_t seed) {
    const format::FitqCodeSpec* sp = format::fitq_code_spec(format::fitq_code_from_name(code));
    char centre[64];
    std::snprintf(centre, sizeof(centre), "%.8f", sp->centre());
    SRec r;
    r.name = name;
    r.tail = "\"L\":" + std::to_string(sp->L) + ",\"V\":4,\"centre\":" + centre + ",\"code\":\"" + code +
             "\",\"effort\":\"1x\",\"kS\":" + std::to_string(sp->kS) + ",\"kind\":\"packed\",\"layer\":0,\"role\":\"experts\"" +
             ",\"rot_in\":" + std::to_string(rot_in) + ",\"rot_out\":" + std::to_string(rot_out) + ",\"shape\":[" +
             std::to_string(N) + "," + std::to_string(K) + "],\"sign_in\":" +
             (sign_in.empty() ? std::string("null") : "\"" + sign_in + "\"") + ",\"unit\":0.25";
    if (rot_out > 1) {
        std::vector<uint8_t> os(4 * ((N + 31) / 32), 0);
        r.parts.push_back({"out_signs", 0, std::move(os)});
    }
    r.parts.push_back({"s_row", 0, f16_ones(N)});
    r.parts.push_back({"streams", 0, pattern(seed, static_cast<size_t>(N / 16) * (K / 16) * sp->W * 4)});
    return r;
}

SRec plain8_rec(const std::string& name, uint32_t N, uint32_t K, uint32_t rot_in, const std::string& sign_in, uint32_t seed) {
    SRec r;
    r.name = name;
    r.tail = "\"kind\":\"plain8\",\"layer\":0,\"role\":\"attn\",\"rot_in\":" + std::to_string(rot_in) +
             ",\"rot_out\":1,\"shape\":[" + std::to_string(N) + "," + std::to_string(K) + "],\"sign_in\":" +
             (sign_in.empty() ? std::string("null") : "\"" + sign_in + "\"");
    r.parts = {{"s_row", 0, f16_ones(N)}, {"u8", 0, pattern(seed, static_cast<size_t>(N) * K)}};
    return r;
}

Built build_fitq(const std::string& path, std::vector<SRec> recs, const BuildOpts& bo = {}) {
    std::sort(recs.begin(), recs.end(), [](const SRec& a, const SRec& b) { return a.name < b.name; });
    uint64_t payload_end = 0;
    std::string T = "{", R = "{";
    for (size_t i = 0; i < recs.size(); ++i) {
        const SRec& r = recs[i];
        format::Sha256 h;
        std::string    parts = "{";
        for (size_t k = 0; k < r.parts.size(); ++k) {
            h.update(r.parts[k].data.data(), r.parts[k].data.size());
            payload_end = std::max<uint64_t>(payload_end, r.parts[k].off + r.parts[k].data.size());
            if (k) parts += ",";
            parts += "\"" + r.parts[k].name + "\":[" + std::to_string(r.parts[k].off) + "," + std::to_string(r.parts[k].data.size()) + "]";
        }
        parts += "}";
        std::string sha = h.final_hex();
        if (i == bo.sha_tamper_rec) sha[0] = (sha[0] == '0') ? '1' : '0';
        if (i) { T += ","; R += ","; }
        T += "\"" + r.name + "\":\"" + sha + "\"";
        R += "\"" + r.name + "\":{" + r.tail + ",\"parts\":" + parts + "}";
    }
    T += "}";
    R += "}";
    const std::string weights_preimage = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
    std::string       weights          = format::sha256_hex(weights_preimage.data(), weights_preimage.size());
    if (bo.tamper_weights) weights[5] = (weights[5] == '0') ? '1' : '0';

    // filler < 0: none; otherwise a `,"z":"<filler x 'z'>"` member (7 + filler chars) inside meta.
    auto header_for = [&](int64_t filler) {
        std::string z;
        if (filler >= 0) z = ",\"z\":\"" + std::string(static_cast<size_t>(filler), 'z') + "\"";
        return std::string("{\"format\":\"FITQ\",\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}") +
               bo.meta_extra + ",\"signature\":\"" + std::string(64, '0') + "\",\"snapshot\":\"1.0\",\"tensor_sha256\":" + T +
               ",\"weights_sha256\":\"" + weights + "\"" + z + "},\"tensors\":" + R + ",\"version\":1}";
    };
    std::string hdr = header_for(-1);
    if (bo.page_align) {
        // Make 16 + len a multiple of 16 KiB so absolute pages == payload pages (pad = 0).
        const uint64_t base   = 16 + hdr.size();
        const uint64_t target = (base + 7 + kPg - 1) / kPg * kPg;
        hdr = header_for(static_cast<int64_t>(target - base - 7));
        TEST_ASSERT((16 + hdr.size()) % kPg == 0, "page-aligned data_start");
    }
    const std::string marker = "\"signature\":\"";
    const size_t      sig_at = hdr.find(marker) + marker.size();
    std::string       sig    = format::sha256_hex(hdr.data(), hdr.size());  // signature field is all-zero here
    if (bo.tamper_signature) sig[3] = (sig[3] == '0') ? '1' : '0';
    hdr.replace(sig_at, 64, sig);
    const uint64_t H_total = (16 + hdr.size() + 63) / 64 * 64;
    std::string    padded  = hdr + std::string(H_total - 16 - hdr.size(), ' ');

    std::vector<uint8_t> file(static_cast<size_t>(H_total + payload_end), 0);
    std::memcpy(file.data(), "FITQ", 4);
    const uint32_t ver = 1;
    std::memcpy(file.data() + 4, &ver, 4);
    const uint64_t H = padded.size();
    std::memcpy(file.data() + 8, &H, 8);
    std::memcpy(file.data() + 16, padded.data(), padded.size());
    for (const auto& r : recs) {
        for (const auto& p : r.parts) std::memcpy(file.data() + H_total + p.off, p.data.data(), p.data.size());
    }
    if (bo.poison_gap_off != UINT64_MAX) file[static_cast<size_t>(H_total + bo.poison_gap_off)] = 0x5A;
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    TEST_ASSERT(os.good(), "open synthetic .fitq for write");
    os.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    TEST_ASSERT(os.good(), "write synthetic .fitq");
    Built b;
    b.data_start   = H_total;
    b.header_bytes = H;
    b.file_bytes   = file.size();
    b.recs         = std::move(recs);
    return b;
}

void patch_file(const std::string& path, uint64_t off, const void* bytes, size_t n) {
    const int fd = ::open(path.c_str(), O_WRONLY);
    TEST_ASSERT(fd >= 0, "open for patch");
    TEST_ASSERT(::pwrite(fd, bytes, n, static_cast<off_t>(off)) == static_cast<ssize_t>(n), "patch write");
    ::close(fd);
}

std::string read_file(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
}

const SRec* find_srec(const Built& b, const std::string& name) {
    for (const auto& r : b.recs) {
        if (r.name == name) return &r;
    }
    return nullptr;
}

// Every part of every non-skipped record: rel offset / length / host bytes equal the builder's.
void check_parts_exact(const Built& b, const FitqMmap& m, const std::vector<std::string>& skipped = {}) {
    for (const auto& r : b.recs) {
        const bool is_skip = std::find(skipped.begin(), skipped.end(), r.name) != skipped.end();
        const FitqTensorInfo* info = m.find_fitq_tensor(r.name);
        if (is_skip) {
            TEST_ASSERT(info == nullptr && m.find_tensor(r.name) == nullptr, "skipped record not exposed");
            continue;
        }
        TEST_ASSERT(info != nullptr, "record exposed");
        const FitqPartSlice* slices[3] = {&info->primary, &info->s_row, &info->out_signs};
        size_t used = 0;
        for (const auto& p : r.parts) {
            const FitqPartSlice* s = nullptr;
            for (const FitqPartSlice* c : slices) {
                if (c->rel_offset == p.off && c->byte_length == p.data.size()) s = c;
            }
            TEST_ASSERT(s != nullptr && s->host_ptr != nullptr, "part slice present with host pointer");
            TEST_ASSERT(std::memcmp(s->host_ptr, p.data.data(), p.data.size()) == 0, "part host bytes exact");
            ++used;
        }
        TEST_ASSERT(used == r.parts.size(), "all parts mapped");
    }
}

// ============================================================================
// 3. Container
// ============================================================================
void test_container(const std::string& dir) {
    std::printf("[TEST 2] container parse / integrity / corruption matrix...\n");
    const std::string p = dir + "/valid.fitq";
    std::vector<SRec> recs;
    uint32_t          seed = 1;
    for (const char* c : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        recs.push_back(packed_rec(std::string("w.") + c, c, 16, 32, 1, 1, "", seed++));
    }
    recs.push_back(packed_rec("w.rot", "t4", 32, 32, 16, 16, "sg.in", seed++));
    recs.push_back(signs_rec("sg.in", 32, 16, 3));
    recs.push_back(plain8_rec("w.p8", 16, 16, 1, "", seed++));
    recs.push_back(table_rec("tbl", 8, 32, seed++));
    recs.push_back(exact_rec("ex.bf16", "norms", 64, seed++));
    {
        Placer pl;
        for (auto& r : recs) pl.put(r);
    }
    BuildOpts bo;
    bo.meta_extra = ",\"model\":{\"config\":{\"model_type\":\"synth_moe\"},\"config_sha256\":\"" + std::string(64, 'a') + "\"}";
    const Built b = build_fitq(p, recs, bo);

    FitqContainer c;
    FitqContainerOptions co;
    co.verify_payload = true;
    EXPECT_OK(FitqContainer::open(p, co, &c));
    TEST_ASSERT(c.records().size() == recs.size() && c.data_start() == b.data_start && c.data_start() % 64 == 0, "geometry");
    TEST_ASSERT(c.meta().model_type == "synth_moe" && c.meta().model_config_sha256 == std::string(64, 'a'), "model_type falls back to config");
    TEST_ASSERT(c.meta().names_layers == "l" && c.meta().snapshot == "1.0" && !c.meta().has_drafter, "meta strings");
    const FitqRecord* t6 = c.find("w.t6");
    TEST_ASSERT(t6 && t6->kind == FitqRecordKind::Packed && t6->code == FitqCode::T6 && t6->unit == 0.25f && !t6->is_unknown, "t6 record");
    const FitqRecord* rot = c.find("w.rot");
    TEST_ASSERT(rot && rot->rot_in == 16 && rot->rot_out == 16 && rot->sign_in == "sg.in" && rot->out_signs >= 0, "rotated record");
    TEST_ASSERT(c.find("tbl")->kind == FitqRecordKind::Int8Row && c.find("sg.in")->signs_block == 16, "int8row / signs");

    // Corruption matrix (each case isolated; later checks must not pre-empt the one under test).
    auto reload = [&](const std::string& path, bool verify) {
        FitqContainer cc;
        FitqContainerOptions o;
        o.verify_payload = verify;
        return FitqContainer::open(path, o, &cc);
    };
    {
        BuildOpts o = bo;
        o.tamper_signature = true;
        build_fitq(dir + "/bad_sig.fitq", recs, o);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_sig.fitq", false), "meta.signature mismatch");
    }
    {
        BuildOpts o = bo;
        o.tamper_weights = true;
        build_fitq(dir + "/bad_w.fitq", recs, o);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_w.fitq", false), "meta.weights_sha256 mismatch");
    }
    {
        std::filesystem::copy_file(p, dir + "/bad_h.fitq", std::filesystem::copy_options::overwrite_existing);
        const uint64_t H1 = b.header_bytes + 1;  // (16 + H) % 64 != 0
        patch_file(dir + "/bad_h.fitq", 8, &H1, 8);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_h.fitq", false), "invalid header length");
    }
    {
        std::filesystem::copy_file(p, dir + "/bad_magic.fitq", std::filesystem::copy_options::overwrite_existing);
        patch_file(dir + "/bad_magic.fitq", 0, "FITX", 4);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_magic.fitq", false), "bad magic");
        std::filesystem::copy_file(p, dir + "/bad_ver.fitq", std::filesystem::copy_options::overwrite_existing);
        const uint32_t v2 = 2;
        patch_file(dir + "/bad_ver.fitq", 4, &v2, 4);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_ver.fitq", false), "unsupported container version");
    }
    {  // truncated payload
        std::filesystem::copy_file(p, dir + "/trunc.fitq", std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(dir + "/trunc.fitq", b.file_bytes - 64);
        EXPECT_FORMAT_ERR(reload(dir + "/trunc.fitq", false), "file size");
    }
    {  // non-zero pad bits in a signs record: only the payload pass sees them
        std::vector<SRec> r2 = recs;
        SRec s = signs_rec("sg.bad", 40, 8);
        s.parts[0].data[7] = 0x80;  // bit 63 (>= n = 40) set
        r2.push_back(s);
        Placer pl2;
        for (auto& r : r2) pl2.put(r);
        build_fitq(dir + "/bad_pad.fitq", r2, bo);
        EXPECT_OK(reload(dir + "/bad_pad.fitq", false));
        EXPECT_FORMAT_ERR(reload(dir + "/bad_pad.fitq", true), "non-zero unused sign bits");
    }
    {  // payload byte flip: verify_payload (off by default) catches it
        std::filesystem::copy_file(p, dir + "/flip.fitq", std::filesystem::copy_options::overwrite_existing);
        const SRec* ex = find_srec(b, "ex.bf16");
        const uint8_t flipped = static_cast<uint8_t>(ex->parts[0].data[5] ^ 0xFF);
        patch_file(dir + "/flip.fitq", b.data_start + ex->parts[0].off + 5, &flipped, 1);
        EXPECT_OK(reload(dir + "/flip.fitq", false));
        EXPECT_FORMAT_ERR(reload(dir + "/flip.fitq", true), "tensor_sha256 mismatch");
        FitqLoadOptions lo;
        lo.verify_payload = true;
        std::unique_ptr<FitqMmap> mm;
        EXPECT_FORMAT_ERR(FitqMmap::load(dir + "/flip.fitq", nullptr, lo, &mm), "tensor_sha256 mismatch");
    }
    {  // zero-gap rule (payload pass)
        std::vector<SRec> r2 = {exact_rec("a", "x", 100, 1), exact_rec("b", "x", 64, 2)};
        Placer pl;
        for (auto& r : r2) pl.put(r);
        BuildOpts o;
        o.poison_gap_off = 120;  // a: [0,100) pads to 128 -> bytes 100..127 are gap
        build_fitq(dir + "/gap.fitq", r2, o);
        EXPECT_OK(reload(dir + "/gap.fitq", false));
        EXPECT_FORMAT_ERR(reload(dir + "/gap.fitq", true), "non-zero gap byte");
    }
    {  // zero scale rejected by the payload pass
        std::vector<SRec> r2 = {table_rec("t", 4, 16, 1)};
        r2[0].parts[0].data.assign(8, 0);
        Placer pl;
        pl.put(r2[0]);
        build_fitq(dir + "/zero_scale.fitq", r2, bo);
        EXPECT_OK(reload(dir + "/zero_scale.fitq", false));
        EXPECT_FORMAT_ERR(reload(dir + "/zero_scale.fitq", true), "zero or non-finite");
    }
    {  // record-level rules
        std::vector<SRec> r2 = {packed_rec("x", "t3", 16, 16, 1, 1, "", 1)};
        r2[0].tail.replace(r2[0].tail.find("\"kS\":12"), 7, "\"kS\":13");
        Placer pl;
        pl.put(r2[0]);
        build_fitq(dir + "/bad_ks.fitq", r2, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_ks.fitq", false), "redundant code constants mismatch");

        std::vector<SRec> r3 = {packed_rec("x", "t3", 16, 16, 1, 1, "", 1)};
        r3[0].parts[1].data.resize(r3[0].parts[1].data.size() - 4);  // streams too short
        pl = Placer{};
        pl.put(r3[0]);
        build_fitq(dir + "/bad_streams.fitq", r3, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_streams.fitq", false), "streams / s_row size mismatch");

        std::vector<SRec> r4 = {packed_rec("x", "t4", 32, 32, 16, 1, "nope", 1)};  // sign_in names no record
        pl = Placer{};
        pl.put(r4[0]);
        build_fitq(dir + "/bad_sign_in.fitq", r4, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_sign_in.fitq", false), "does not name a signs record");

        std::vector<SRec> r5 = {packed_rec("x", "t4", 32, 32, 16, 1, "sg", 1), signs_rec("sg", 32, 8, 1)};  // block != rot_in
        pl = Placer{};
        for (auto& r : r5) pl.put(r);
        build_fitq(dir + "/bad_sign_blk.fitq", r5, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/bad_sign_blk.fitq", false), "(n, block) mismatch");

        std::vector<SRec> r6 = {exact_rec("x", "x", 64, 1)};
        r6[0].parts[0].off = 32;  // not 64 B aligned
        build_fitq(dir + "/unaligned.fitq", r6, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/unaligned.fitq", false), "not 64 B aligned");

        std::vector<SRec> r7 = {exact_rec("a", "x", 256, 1), exact_rec("b", "x", 256, 2)};
        r7[0].parts[0].off = 0;
        r7[1].parts[0].off = 128;  // overlaps a
        build_fitq(dir + "/overlap.fitq", r7, bo);
        EXPECT_FORMAT_ERR(reload(dir + "/overlap.fitq", false), "overlapping parts");
    }
    {  // forward-compat: unknown kind / unknown code are flagged, not rejected; they resolve to Skip
        std::vector<SRec> r2 = {exact_rec("ok", "x", 64, 1)};
        SRec f;
        f.name  = "future";
        f.tail  = "\"kind\":\"packedrow\",\"layer\":-1,\"role\":\"x\",\"shape\":[4,32]";
        f.parts = {{"scale", 0, f16_ones(4)}, {"streams", 0, pattern(9, 64)}};
        r2.push_back(f);
        Placer pl;
        for (auto& r : r2) pl.put(r);
        build_fitq(dir + "/future.fitq", r2, bo);
        FitqContainer cc;
        EXPECT_OK(FitqContainer::open(dir + "/future.fitq", {}, &cc));
        TEST_ASSERT(cc.find("future")->is_unknown && !cc.find("ok")->is_unknown, "unknown record flagged");
        std::unique_ptr<FitqMmap> mm;
        EXPECT_OK(FitqMmap::load(dir + "/future.fitq", nullptr, {}, &mm));
        TEST_ASSERT(mm->find_tensor("future") == nullptr && mm->skipped_record_count() == 1, "unknown record is Skip");
    }
    std::printf("  -> PASS\n");
}

// ============================================================================
// 4. open_any_bundle / peek_any_bundle_info
// ============================================================================
void write_min_dynamo_v1(const std::string& path) {
    DynamoHeader h{};
    std::memcpy(h.magic, kDynamoMagic, sizeof(kDynamoMagic));
    h.format_version   = kDynamoFormatVersionV1;
    h.header_size      = 4096;
    h.tensor_desc_size = 256;
    h.table_offset     = 4096;
    h.data_offset      = 16384;
    h.data_bytes       = 16384;
    h.total_file_bytes = 32768;
    std::vector<uint8_t> file(32768, 0);
    std::memcpy(file.data(), &h, sizeof(h));
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    os.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
}

void test_open_any(const std::string& dir) {
    std::printf("[TEST 3] open_any_bundle / peek_any_bundle_info sniffing...\n");
    const std::string fq = dir + "/any.fitq", dq = dir + "/any.dynamo", junk = dir + "/junk.bin";
    BuildOpts bo;
    bo.meta_extra = ",\"model\":{\"model_type\":\"synth_moe\"}";
    std::vector<SRec> recs = {exact_rec("a", "x", 128, 1), table_rec("t", 4, 64, 2)};
    Placer pl;
    for (auto& r : recs) pl.put(r);
    const Built b = build_fitq(fq, recs, bo);
    write_min_dynamo_v1(dq);
    { std::ofstream os(junk, std::ios::binary); os << "NOTABUNDLE-0123456789"; }

    std::unique_ptr<WeightSource> ws;
    EXPECT_OK(open_any_bundle(fq, &ws));
    TEST_ASSERT(ws->container() == BundleContainer::Fitq && ws->fitq_bundle() != nullptr && ws->dynamo_bundle() == nullptr, "fitq sniffed");
    TEST_ASSERT(ws->find_tensor("a") != nullptr && ws->find_fitq_tensor("a") != nullptr && ws->unwired_buffer_count() == 0, "fitq lookups");
    const BundleInfo bi = ws->info();  // copy: `ws` is re-opened below
    TEST_ASSERT(bi.container == BundleContainer::Fitq && bi.format_version == 1 && bi.family == ModelFamily::Unknown, "fitq identity");
    TEST_ASSERT(bi.total_file_bytes == b.file_bytes && bi.wired_data_offset == b.data_start && bi.path == fq, "fitq geometry");
    TEST_ASSERT(bi.unwired_data_bytes == ws->unwired_mapped_bytes() && bi.wired_data_bytes == ws->wired_mapped_bytes() &&
                    bi.unwired_data_bytes > 0,
                "span byte sums");
    TEST_ASSERT(std::string(ws->json_metadata()) == bi.json_meta && bi.json_meta.front() == '{' && bi.json_meta.back() == '}', "header JSON");
    {  // model_fp = BLAKE3("dynamo.fitq.model_fp\0" || signature || weights_sha256)  (21 + 64 + 64 = 149 B)
        FitqContainer c;
        EXPECT_OK(FitqContainer::open(fq, {}, &c));
        std::string fp("dynamo.fitq.model_fp", 20);
        fp.push_back('\0');
        TEST_ASSERT(fp.size() == 21, "domain tag incl. NUL");
        fp += c.meta().signature + c.meta().weights_sha256;
        TEST_ASSERT(fp.size() == 149, "model_fp preimage length");
        TEST_ASSERT(bi.model_fp == format::blake3_hash(fp.data(), fp.size()), "model_fp");
        TEST_ASSERT(c.meta().model_type == "synth_moe", "model_type exposed as a string");
    }

    EXPECT_OK(open_any_bundle(dq, &ws));
    TEST_ASSERT(ws->container() == BundleContainer::Dynamo && ws->dynamo_bundle() != nullptr && ws->fitq_bundle() == nullptr, "dynamo sniffed");
    TEST_ASSERT(ws->info().family == ModelFamily::Inkling2 && ws->info().container == BundleContainer::Dynamo &&
                    ws->find_fitq_tensor("a") == nullptr,
                "dynamo identity");
    EXPECT_FORMAT_ERR(open_any_bundle(junk, &ws), "unrecognized bundle magic");
    TEST_ASSERT(open_any_bundle(dir + "/missing.bin", &ws).code == ErrorCode::IoError, "missing file is IoError");

    BundleInfo pi{};
    EXPECT_OK(peek_any_bundle_info(fq, &pi));
    TEST_ASSERT(pi.container == BundleContainer::Fitq && pi.model_fp == bi.model_fp && pi.json_meta == bi.json_meta &&
                    pi.wired_data_bytes == bi.wired_data_bytes && pi.unwired_data_bytes == bi.unwired_data_bytes,
                "peek == load identity (fitq)");
    EXPECT_OK(peek_any_bundle_info(dq, &pi));
    TEST_ASSERT(pi.container == BundleContainer::Dynamo && pi.family == ModelFamily::Inkling2, "peek dynamo");
    EXPECT_FORMAT_ERR(peek_any_bundle_info(junk, &pi), "unrecognized bundle magic");
    std::printf("  -> PASS\n");
}

// ============================================================================
// 5. dual_fd
// ============================================================================
void check_fd_policy(const FitqMmap& m, bool expect_unwired) {
    const FitqFdPolicyDebug& d = m.debug_fd_policy();
    TEST_ASSERT(d.wired_fd_opened && d.wired_f_nocache_set && d.wired_f_rdahead_zero_set, "wired fd: F_NOCACHE + F_RDAHEAD=0");
    TEST_ASSERT(d.wired_fcntl_calls.size() == 2 && d.wired_fcntl_calls[0] == std::make_pair(static_cast<int>(F_NOCACHE), 1) &&
                    d.wired_fcntl_calls[1] == std::make_pair(static_cast<int>(F_RDAHEAD), 0),
                "wired fd fcntl calls");
    TEST_ASSERT(!d.unwired_f_nocache_set && !d.unwired_f_rdahead_zero_set && d.unwired_fcntl_calls.empty(),
                "unwired fd: neither F_NOCACHE nor F_RDAHEAD");
    if (expect_unwired) {
        TEST_ASSERT(d.unwired_fd_opened && d.distinct_open_fds && d.wired_fd != d.unwired_fd, "two distinct open fds");
        TEST_ASSERT(d.wired_dev == d.unwired_dev && d.wired_ino == d.unwired_ino, "same (dev, ino)");
    } else {
        TEST_ASSERT(!d.unwired_fd_opened, "no unwired fd without host-only parts");
    }
    TEST_ASSERT(m.unwired_buffer_count() == 0, "unwired_buffer_count == 0");
    TEST_ASSERT(m.residency_shard_count() <= kMaxWeightResidencyShards, "residency shards <= 20");
}

// Wired -> unwired (first page shared) -> wired (last page shared)           [case (i)]
Built build_case_i(const std::string& path) {
    std::vector<SRec> recs = {exact_rec("w1", "norms", 1000, 1), table_rec("u", 4, 12800, 2), exact_rec("w2", "norms", 1000, 3)};
    Placer pl;
    for (auto& r : recs) pl.put(r);
    return build_fitq(path, recs);
}

void test_dual_fd(const std::string& dir) {
    std::printf("[TEST 4] dual_fd synthetic cases (i)-(vi) + limits...\n");
    std::unique_ptr<MetalDevice> dev;
    const bool have_device = MetalDevice::create(&dev).ok() && dev != nullptr;
    std::printf("  (MetalDevice %s)\n", have_device ? "available" : "unavailable: CPU-only variants only");

    // ---- (i) unwired span sharing its first and last 16 KiB page with wired parts --------------------------------
    {
        const std::string p = dir + "/case_i.fitq";
        const Built b = build_case_i(p);
        std::unique_ptr<FitqMmap> m;
        EXPECT_OK(FitqMmap::load(p, nullptr, {}, &m));
        TEST_ASSERT(m->unwired_span_count() == 1 && m->wired_span_count() == 2, "(i) spans");
        TEST_ASSERT(m->boundary_pinned_bytes() == 2 * kPg, "(i) two shared boundary pages");
        TEST_ASSERT(m->residency_shard_count() == 0 && m->wired_spans().size() == 2, "(i) device == nullptr: nothing wrapped");
        check_parts_exact(b, *m);
        const TensorEntry* u = m->find_tensor("u");
        TEST_ASSERT(u && u->unwired && (u->desc.tensor_flags & kTensorUnwired) && !u->data.valid() && u->data.host_ptr, "(i) unwired view is host-only");
        TEST_ASSERT(!m->find_tensor("w1")->unwired && m->find_tensor("w1")->data.host_ptr != nullptr, "(i) wired view");
        check_fd_policy(*m, true);
        const FitqMappedSpan& us = m->unwired_spans()[0];
        TEST_ASSERT(us.file_offset == b.data_start + 0 && us.length == 4 * kPg, "(i) unwired span [page 0, page 4)");
        TEST_ASSERT(m->wired_waste_bytes() == 0, "(i) no skip waste");
        TEST_ASSERT(m->wired_mapped_bytes() == 2 * kPg && m->unwired_mapped_bytes() == 4 * kPg, "(i) mapped byte sums");
        TEST_ASSERT(m->info().wired_data_bytes == 2 * kPg && m->info().unwired_data_bytes == 4 * kPg &&
                        m->info().unwired_data_offset == us.file_offset,
                    "(i) BundleInfo = summed span bytes");

        // Callback classification wins over the role tag and sees generic record info only.
        struct Ctx { int calls = 0; };
        Ctx ctx;
        FitqLoadOptions lo;
        lo.classify     = [](const FitqTensorInfo&, std::string_view, void* c) -> FitqResidency {
            ++static_cast<Ctx*>(c)->calls;
            return FitqResidency::Wired;
        };
        lo.classify_ctx = &ctx;
        std::unique_ptr<FitqMmap> m2;
        EXPECT_OK(FitqMmap::load(p, nullptr, lo, &m2));
        TEST_ASSERT(ctx.calls == 3 && m2->unwired_span_count() == 0 && m2->boundary_pinned_bytes() == 0 && m2->wired_span_count() == 1,
                    "(i) classify callback overrides the role tag");
        TEST_ASSERT(!m2->debug_fd_policy().unwired_fd_opened, "(i) no unwired fd when nothing is host-only");
        // Role path with skip_vision = false keeps vision records wired.
        FitqLoadOptions lo2;
        lo2.skip_vision = false;
        std::unique_ptr<FitqMmap> m3;
        EXPECT_OK(FitqMmap::load(p, nullptr, lo2, &m3));
        TEST_ASSERT(m3->unwired_span_count() == 1, "(i) role path unchanged");

        if (have_device) {
            FitqLoadOptions wo;
            wo.wire_weights_on_start = true;
            std::unique_ptr<FitqMmap> md;
            EXPECT_OK(FitqMmap::load(p, dev.get(), wo, &md));
            TEST_ASSERT(md->residency_shard_count() == 2 && md->unwired_buffer_count() == 0, "(i) device: wired spans wrapped, unwired never");
            TEST_ASSERT(md->find_tensor("w1")->data.valid() && !md->find_tensor("u")->data.valid() &&
                            md->find_tensor("u")->data.host_ptr != nullptr,
                        "(i) device: wired views carry buffers, unwired host-only");
            check_parts_exact(b, *md);
            check_fd_policy(*md, true);
        }
    }

    // ---- (ii) K = 2: a small wired table between PLE-like shards --------------------------------------------------
    {
        const std::string p = dir + "/case_ii.fitq";
        std::vector<SRec> recs = {exact_rec("w1", "norms", 1000, 1), table_rec("ua", 4, 12800, 2), exact_rec("wsmall", "norms", 64, 3),
                                  table_rec("ub", 4, 12800, 4), exact_rec("w2", "norms", 1000, 5)};
        Placer pl;
        for (auto& r : recs) pl.put(r);
        const Built b = build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_OK(FitqMmap::load(p, nullptr, {}, &m));
        TEST_ASSERT(m->unwired_span_count() == 2 && m->wired_span_count() == 3, "(ii) K = 2 unwired spans, 3 wired spans");
        // shared pages: U_a first (w1), U_a last == U_b first (wsmall, counted once), U_b last (w2)
        TEST_ASSERT(m->boundary_pinned_bytes() == 3 * kPg, "(ii) three distinct shared pages");
        check_parts_exact(b, *m);
        TEST_ASSERT(m->find_tensor("ua")->unwired && m->find_tensor("ub")->unwired && !m->find_tensor("wsmall")->unwired, "(ii) classes");
        check_fd_policy(*m, true);
    }

    // ---- (iii) wired -> skip boundary page ------------------------------------------------------------------------
    {
        const std::string p = dir + "/case_iii.fitq";
        std::vector<SRec> recs = {exact_rec("w1", "norms", 1000, 1), exact_rec("vis", "vision", 3 * kPg, 2), exact_rec("w2", "norms", 1000, 3)};
        Placer pl;
        for (auto& r : recs) pl.put(r);
        const Built b = build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_OK(FitqMmap::load(p, nullptr, {}, &m));
        TEST_ASSERT(m->unwired_span_count() == 0 && m->wired_span_count() == 2, "(iii) spans");
        TEST_ASSERT(m->boundary_pinned_bytes() == 2 * kPg, "(iii) wired->skip and skip->wired boundary pages");
        TEST_ASSERT(m->skipped_record_count() == 1 && m->find_tensor("vis") == nullptr, "(iii) skipped tensor omitted");
        FitqResidency r{};
        TEST_ASSERT(m->residency_of("vis", &r) && r == FitqResidency::Skip, "(iii) residency_of(skip)");
        // skip bytes inside the two wired spans: tail of page 0 (16384 - 1024) + head of page 3 (up to w2)
        const uint64_t vis_off = find_srec(b, "vis")->parts[0].off;  // 1024: page 0 tail + page 3 head are skipped bytes
        TEST_ASSERT(vis_off == 1024 && m->wired_waste_bytes() == (kPg - 1024) + vis_off, "(iii) wired_waste_bytes");
        TEST_ASSERT(!m->debug_fd_policy().unwired_fd_opened, "(iii) skipped bytes are never mapped by fd_u");
        check_parts_exact(b, *m, {"vis"});
        check_fd_policy(*m, false);
        FitqLoadOptions lo;
        lo.skip_vision = false;  // vision wired again
        std::unique_ptr<FitqMmap> m2;
        EXPECT_OK(FitqMmap::load(p, nullptr, lo, &m2));
        TEST_ASSERT(m2->find_tensor("vis") != nullptr && m2->boundary_pinned_bytes() == 0 && m2->wired_span_count() == 1, "(iii) skip_vision=false");
    }

    // ---- (iv) byte overlap between residency classes ---------------------------------------------------------------
    {
        const std::string p = dir + "/case_iv.fitq";
        std::vector<SRec> recs = {exact_rec("w", "norms", 4096, 1), table_rec("u", 4, 4096, 2)};
        recs[0].parts[0].off = 0;
        recs[1].parts[0].off = 2048;   // scale
        recs[1].parts[1].off = 2112;   // u8: overlaps the tail of "w"
        build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "fitq_to_dynamo.py");
        EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "interleaved residency classes");
    }

    // ---- (v) wired part nested inside the byte range (interior pages) of an unwired part ----------------------------
    {
        const std::string p = dir + "/case_v.fitq";
        std::vector<SRec> recs = {table_rec("u", 4, 4 * kPg, 1), exact_rec("w", "norms", 64, 2)};
        recs[0].parts[0].off = 0;
        recs[0].parts[1].off = 64;
        recs[1].parts[0].off = 64 + kPg + 64;  // inside u8's interior page 1
        build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "fitq_to_dynamo.py");
    }

    // ---- (vi) K = 9 unwired spans -----------------------------------------------------------------------------------
    for (uint32_t k : {8u, 9u}) {
        const std::string p = dir + "/case_vi_" + std::to_string(k) + ".fitq";
        std::vector<SRec> recs;
        Placer pl;
        for (uint32_t i = 0; i < k; ++i) {
            recs.push_back(table_rec("u" + std::to_string(i), 4, 3 * kPg, i + 1));
            recs.push_back(exact_rec("w" + std::to_string(i), "norms", 64, i + 50));
        }
        for (auto& r : recs) pl.put(r);
        build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        if (k == 8) {
            EXPECT_OK(FitqMmap::load(p, nullptr, {}, &m));
            TEST_ASSERT(m->unwired_span_count() == 8, "(vi) K = 8 is allowed");
        } else {
            EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "fitq_to_dynamo.py");
            EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "K=9");
        }
    }

    // ---- span / waste limits ------------------------------------------------------------------------------------------
    {   // 21 wired atoms separated by > 1 MiB of skipped bytes each: 21 spans, nothing can be merged
        const std::string p = dir + "/case_21_spans.fitq";
        std::vector<SRec> recs;
        Placer pl;
        for (uint32_t i = 0; i < 21; ++i) {
            recs.push_back(exact_rec("w" + std::to_string(100 + i), "norms", 64, i));
            recs.push_back(exact_rec("v" + std::to_string(100 + i), "vision", (1u << 20) + 2 * kPg, i + 100));
        }
        for (auto& r : recs) pl.put(r);
        build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "fitq_to_dynamo.py");
        EXPECT_FORMAT_ERR(FitqMmap::load(p, nullptr, {}, &m), "wired spans");
    }
    {   // 21 atoms with 48 KiB skip gaps: merging a few cheapest gaps (<= 1 MiB of waste) fits 20 spans
        const std::string p = dir + "/case_merge.fitq";
        std::vector<SRec> recs;
        Placer pl;
        for (uint32_t i = 0; i < 21; ++i) {
            recs.push_back(exact_rec("w" + std::to_string(100 + i), "norms", 64, i));
            recs.push_back(exact_rec("v" + std::to_string(100 + i), "vision", 3 * kPg, i + 100));
        }
        for (auto& r : recs) pl.put(r);
        const Built b = build_fitq(p, recs);
        std::unique_ptr<FitqMmap> m;
        EXPECT_OK(FitqMmap::load(p, nullptr, {}, &m));
        TEST_ASSERT(m->wired_span_count() <= kMaxWeightResidencyShards, "merge path: <= 20 spans");
        TEST_ASSERT(m->wired_waste_bytes() > 0 && m->wired_waste_bytes() <= (1u << 20), "merge path: waste within 1 MiB");
        std::vector<std::string> skipped;
        for (const auto& r : b.recs) if (r.name[0] == 'v') skipped.push_back(r.name);
        check_parts_exact(b, *m, skipped);
    }
    {   // classify callback returning garbage is rejected
        const std::string p = dir + "/case_i.fitq";
        FitqLoadOptions lo;
        lo.classify = [](const FitqTensorInfo&, std::string_view, void*) { return static_cast<FitqResidency>(9); };
        std::unique_ptr<FitqMmap> m;
        TEST_ASSERT(FitqMmap::load(p, nullptr, lo, &m).code == ErrorCode::InvalidArgument, "bad classify result");
        // a resident record depending on a skipped sign_in is rejected
        const std::string q = dir + "/case_sign_skip.fitq";
        std::vector<SRec> recs = {packed_rec("w", "t4", 32, 32, 16, 1, "sg", 1), signs_rec("sg", 32, 16, 1)};
        Placer pl;
        for (auto& r : recs) pl.put(r);
        build_fitq(q, recs);
        FitqLoadOptions lo2;
        lo2.classify = [](const FitqTensorInfo& i, std::string_view, void*) {
            return i.kind == FitqRecordKind::Signs ? FitqResidency::Skip : FitqResidency::Wired;
        };
        EXPECT_FORMAT_ERR(FitqMmap::load(q, nullptr, lo2, &m), "skipped sign_in");
    }
    std::printf("  -> PASS\n");
}

// ============================================================================
// 6. Real staged assets
// ============================================================================
const char* kReal35B = "/opt/code/dynamo/.worktrees/weights/Qwen4-35B-A3B-FITQ-5.00bpw/Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq";
const char* kRealDraft = "/opt/code/dynamo/.worktrees/weights/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq";

bool file_exists(const char* p) { return ::access(p, R_OK) == 0; }

// Test-local classifier keyed on generic shape/role (no family names): 1,250,028 x 128 int8row tables are
// host-only, vision-role records are skipped.
FitqResidency real_classify(const FitqTensorInfo& i, std::string_view, void*) {
    if (i.kind == FitqRecordKind::Int8Row && i.rows == 1250028 && i.cols == 128) return FitqResidency::UnwiredHostOnly;
    if (std::strcmp(i.role, "vision") == 0) return FitqResidency::Skip;
    return FitqResidency::Wired;
}

void spot_check_bytes(const char* path, const FitqMmap& m) {
    const int fd = ::open(path, O_RDONLY);
    TEST_ASSERT(fd >= 0, "open real asset for spot check");
    const uint64_t ds = m.container().data_start();
    size_t checked = 0;
    const auto& infos = m.fitq_tensors();
    for (size_t i = 0; i < infos.size(); i += 97) {
        for (const FitqPartSlice* s : {&infos[i].primary, &infos[i].s_row, &infos[i].out_signs}) {
            if (s->byte_length == 0) continue;
            const size_t n = static_cast<size_t>(std::min<uint64_t>(s->byte_length, 4096));
            std::vector<uint8_t> ref(n);
            TEST_ASSERT(::pread(fd, ref.data(), n, static_cast<off_t>(ds + s->rel_offset)) == static_cast<ssize_t>(n), "pread");
            TEST_ASSERT(s->host_ptr != nullptr && std::memcmp(ref.data(), s->host_ptr, n) == 0, "real part host bytes == file bytes");
            ++checked;
        }
    }
    ::close(fd);
    TEST_ASSERT(checked > 100, "spot check coverage");
}

void test_real_assets() {
    std::printf("[TEST 5] real staged FITQ assets...\n");
    if (!file_exists(kReal35B)) {
        std::printf("  -> SKIP 35B (absent: %s)\n", kReal35B);
    } else {
        std::unique_ptr<MetalDevice> dev;
        const bool have_device = MetalDevice::create(&dev).ok() && dev != nullptr;
        for (int variant = 0; variant < 2; ++variant) {  // 0: generic role tags (no callback); 1: test-local callback
            FitqLoadOptions lo;
            lo.wire_weights_on_start = false;
            if (variant == 1) lo.classify = real_classify;
            std::unique_ptr<FitqMmap> m;
            EXPECT_OK(FitqMmap::load(kReal35B, nullptr, lo, &m));  // zero repacking
            const FitqMetaSummary& meta = m->meta();
            TEST_ASSERT(meta.model_type == "qwen4_moe" && !meta.has_drafter && meta.activation_route == "a8", "meta strings");
            TEST_ASSERT(m->container().records().size() == 32196 && m->container().header_bytes() == 14671280 &&
                            m->container().data_start() == 14671296,
                        "35B geometry");
            uint64_t n_kind[6] = {};
            for (const auto& r : m->container().records()) ++n_kind[static_cast<uint8_t>(r.kind)];
            TEST_ASSERT(n_kind[static_cast<uint8_t>(FitqRecordKind::Packed)] == 20520 && n_kind[static_cast<uint8_t>(FitqRecordKind::Signs)] == 10361 &&
                            n_kind[static_cast<uint8_t>(FitqRecordKind::Exact)] == 1004 && n_kind[static_cast<uint8_t>(FitqRecordKind::Int8Row)] == 240 &&
                            n_kind[static_cast<uint8_t>(FitqRecordKind::Plain8)] == 71,
                        "35B record kinds");
            TEST_ASSERT(m->boundary_pinned_bytes() == 3 * kPg, "35B: three boundary pages == 48 KiB");
            TEST_ASSERT(m->unwired_span_count() == 1 && m->wired_span_count() >= 2 && m->wired_span_count() <= kMaxWeightResidencyShards,
                        "35B: K = 1 unwired span, <= 20 wired spans");
            TEST_ASSERT(m->unwired_buffer_count() == 0 && m->residency_shard_count() == 0, "35B: nothing wrapped without a device");
            TEST_ASSERT(m->skipped_record_count() == 333, "35B: 222 + 111 vision records skipped");
            TEST_ASSERT(m->wired_waste_bytes() <= (1u << 20), "35B: skip waste within tolerance");
            // PLE shards: 128 host-only int8row tables; wired text-only footprint ~ 21.35 GiB.
            uint64_t n_unwired = 0;
            for (const auto& t : m->tensors()) n_unwired += t.unwired ? 1 : 0;
            TEST_ASSERT(n_unwired == 128, "35B: 128 host-only PLE shard tables");
            const double wired_gib = static_cast<double>(m->plan().wired_part_bytes) / double(1ULL << 30);
            TEST_ASSERT(wired_gib > 21.3 && wired_gib < 21.4, "35B: wired text-only footprint 21.35 GiB");
            check_fd_policy(*m, true);
            spot_check_bytes(kReal35B, *m);
            std::printf("  35B variant %d: %u wired spans (%.2f GiB mapped), %u unwired span (%.2f GiB), pinned %llu B, waste %llu B\n", variant,
                        m->wired_span_count(), static_cast<double>(m->wired_mapped_bytes()) / double(1ULL << 30), m->unwired_span_count(),
                        static_cast<double>(m->unwired_mapped_bytes()) / double(1ULL << 30),
                        static_cast<unsigned long long>(m->boundary_pinned_bytes()), static_cast<unsigned long long>(m->wired_waste_bytes()));
        }
        if (have_device) {  // wrap (not wire) the wired spans: residency shards <= 20, unwired never wrapped
            FitqLoadOptions lo;
            lo.wire_weights_on_start = false;
            std::unique_ptr<FitqMmap> m;
            EXPECT_OK(FitqMmap::load(kReal35B, dev.get(), lo, &m));
            TEST_ASSERT(m->residency_shard_count() == m->wired_span_count() && m->residency_shard_count() <= kMaxWeightResidencyShards &&
                            m->unwired_buffer_count() == 0,
                        "35B + device: <= 20 wrapped shards, unwired_buffer_count == 0");
            check_fd_policy(*m, true);
        }
    }
    if (!file_exists(kRealDraft)) {
        std::printf("  -> SKIP drafter (absent: %s)\n", kRealDraft);
    } else {
        FitqLoadOptions lo;
        lo.verify_payload        = true;  // 455 MB: full tensor_sha256 / gap / scale / pad-bit verification on real bytes
        lo.wire_weights_on_start = false;
        std::unique_ptr<FitqMmap> m;
        EXPECT_OK(FitqMmap::load(kRealDraft, nullptr, lo, &m));
        uint64_t n[6] = {};
        for (const auto& r : m->container().records()) ++n[static_cast<uint8_t>(r.kind)];
        TEST_ASSERT(m->container().records().size() == 128 && n[static_cast<uint8_t>(FitqRecordKind::Packed)] == 47 &&
                        n[static_cast<uint8_t>(FitqRecordKind::Signs)] == 47 && n[static_cast<uint8_t>(FitqRecordKind::Exact)] == 34,
                    "drafter: 47 packed + 47 signs + 34 exact");
        TEST_ASSERT(m->container().header_bytes() == 43248 && m->container().data_start() == 43264, "drafter geometry");
        TEST_ASSERT(m->meta().has_drafter && m->meta().drafter_target_model_type == "qwen4_moe" && m->meta().model_type.empty() &&
                        m->meta().drafter_target_config_sha256 == "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
                    "drafter pairing metadata");
        TEST_ASSERT(m->unwired_span_count() == 0 && m->boundary_pinned_bytes() == 0 && m->skipped_record_count() == 0, "drafter: K = 0");
        TEST_ASSERT(m->unwired_buffer_count() == 0 && !m->debug_fd_policy().unwired_fd_opened, "drafter: no unwired fd");
        check_fd_policy(*m, false);
        for (const auto& r : m->container().records()) {
            if (r.kind != FitqRecordKind::Packed) continue;
            TEST_ASSERT(r.code == FitqCode::T6 && r.rot_in == 2048 && r.rot_out == 1 && r.out_signs < 0, "drafter packed: t6, rot 2048/1");
        }
        BundleInfo bi{};
        EXPECT_OK(peek_any_bundle_info(kRealDraft, &bi));
        TEST_ASSERT(bi.container == BundleContainer::Fitq && bi.total_file_bytes == 455691776 && bi.model_fp == m->info().model_fp, "drafter peek");
    }
    std::printf("  -> PASS\n");
}

// ============================================================================
// 7. Grep gate (AGENTS.md §2.3)
// ============================================================================
void test_grep_gate() {
    std::printf("[TEST 6] family-isolation grep gate over src/format/fitq_*...\n");
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(__FILE__).parent_path().parent_path() / "src" / "format";
    TEST_ASSERT(fs::is_directory(dir), "locate src/format");
    // Needles assembled at runtime so this file never embeds them literally.
    const std::vector<std::string> needles = {std::string("\"layers") + ".", std::string("\"model") + ".visual", std::string("ngram") + "_embedding"};
    size_t files = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string fn = e.path().filename().string();
        if (fn.rfind("fitq_", 0) != 0) continue;
        ++files;
        const std::string text = read_file(e.path().string());
        for (const auto& n : needles) {
            if (text.find(n) != std::string::npos) std::fprintf(stderr, "  forbidden literal '%s' in %s\n", n.c_str(), fn.c_str());
            TEST_ASSERT(text.find(n) == std::string::npos, "no family tensor-name literal in src/format/fitq_*");
        }
    }
    TEST_ASSERT(files >= 4, "scanned fitq_codes.hpp, fitq_container.{hpp,cpp}, fitq_mmap.mm");
    std::printf("  -> PASS (%zu files)\n", files);
}

std::string scratch_dir(const char* argv0) {
    if (const char* e = std::getenv("DYNAMO_TEST_SCRATCH_DIR"); e && e[0]) return std::string(e) + "/fitq";
    std::filesystem::path p(argv0 ? argv0 : "");
    std::filesystem::path base = p.has_parent_path() ? p.parent_path() : std::filesystem::current_path();
    return (base / "test_format_fitq_scratch").string();
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    std::printf("=== dynamo_format FITQ v1.0 test suite ===\n");
    const std::string dir = scratch_dir(argv[0]);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    TEST_ASSERT(!ec, "create scratch dir");

    test_code_table();
    test_container(dir);
    test_open_any(dir);
    test_dual_fd(dir);
    test_real_assets();
    test_grep_gate();

    std::filesystem::remove_all(dir, ec);
    std::printf("=== ALL test_format_fitq SUITES PASSED ===\n");
    return 0;
}

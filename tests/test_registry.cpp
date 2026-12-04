// tests/test_registry.cpp — ModelRegistry: find (explicit switch), peek_bundle on synthetic `.dynamo` v1 / v2
// headers and HF directories (`config.json` model_type), resolve() forced-family mismatch rejection, and the
// family backend identities / KV geometry specs (roadmap §4.2, §5.5, §8.1).

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/types.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dynamo;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

DynamoHeader make_header(uint32_t format_version, ModelFamily family, TokenizerKind tok, uint64_t json_bytes) {
    DynamoHeader h{};
    std::memcpy(h.magic, kDynamoMagic, sizeof(kDynamoMagic));
    h.format_version   = format_version;
    h.header_size      = static_cast<uint32_t>(kDynamoHeaderBytes);
    h.tensor_desc_size = 256;
    h.num_tensors      = 0;
    h.table_offset     = kDynamoHeaderBytes;
    h.table_bytes      = 0;
    h.json_meta_offset = json_bytes > 0 ? kDynamoHeaderBytes : 0;
    h.json_meta_bytes  = json_bytes;
    h.data_offset      = 16384;
    h.data_bytes       = 16384;
    h.total_file_bytes = 32768;
    if (format_version == kDynamoFormatVersionV2) {
        h.model_family   = static_cast<uint16_t>(family);
        h.tokenizer_kind = static_cast<uint8_t>(tok);
    } else {
        h.model_family = 0xBEEF; // v1: reserved_u16, must be ignored
    }
    return h;
}

void write_bundle(const fs::path& p, const DynamoHeader& h, const std::string& json) {
    std::vector<char> bytes(static_cast<size_t>(h.total_file_bytes), 0);
    std::memcpy(bytes.data(), &h, sizeof(h));
    if (!json.empty()) std::memcpy(bytes.data() + h.json_meta_offset, json.data(), json.size());
    std::ofstream out(p, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream out(p, std::ios::binary);
    out << s;
}

} // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / ("dynamo_test_registry_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    // ---- find(): explicit switch, singletons, identities ----
    {
        const ModelBackend* ink = ModelRegistry::find(ModelFamily::Inkling2);
        const ModelBackend* qw  = ModelRegistry::find(ModelFamily::Qwen4);
        CHECK(ink != nullptr);
        CHECK(qw != nullptr);
        CHECK(ModelRegistry::find(ModelFamily::Unknown) == nullptr);
        CHECK(ModelRegistry::find(static_cast<ModelFamily>(99)) == nullptr);
        CHECK(ink == ModelRegistry::find(ModelFamily::Inkling2));
        if (ink) {
            CHECK(ink->family() == ModelFamily::Inkling2);
            CHECK(ink->family_name() == "inkling2");
            BundleInfo bi;
            bi.family = ModelFamily::Inkling2;
            KVGeometrySpec s{};
            CHECK(ink->kv_geometry_spec(bi, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 8 && s.num_kv_heads == 8 && s.head_dim == 128);
            CHECK(s.sink_anchor_tokens == 4 && s.hot_tail_tokens == 64);
            CHECK(s.index_key_dim == 0 && s.index_compress_ratio == 0);
            ModelDefaults d;
            CHECK(ink->defaults(bi, &d).ok());
            CHECK(d.served_model_name == "inkling-2-mini");
            CHECK(d.metallib_name == "inkling2.metallib");
            CHECK(!d.tokenizer_dir_candidates.empty());
            BundleInfo wrong;
            wrong.family = ModelFamily::Qwen4;
            CHECK(!ink->kv_geometry_spec(wrong, EngineConfig{}, &s).ok());
        }
        if (qw) {
            CHECK(qw->family() == ModelFamily::Qwen4);
            CHECK(qw->family_name() == "qwen4");
            BundleInfo bi;
            bi.family = ModelFamily::Qwen4;
            KVGeometrySpec s{};
            CHECK(qw->kv_geometry_spec(bi, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 10 && s.num_kv_heads == 2 && s.head_dim == 256);
            CHECK(s.index_key_dim == 128 && s.index_compress_ratio == 4);
            ModelDefaults d;
            CHECK(qw->defaults(bi, &d).ok());
            CHECK(d.served_model_name == "qwen4-35b-a3b");
            CHECK(d.metallib_name == "qwen4.metallib");
            std::unique_ptr<Engine> eng;
            const Status st = qw->create_engine(EngineConfig{}, bi, &eng);
            CHECK(!st.ok() && st.code == ErrorCode::Unsupported);
            CHECK(eng == nullptr);
        }
    }

    // ---- peek_bundle(): synthetic v1 (always Inkling2; bytes 18..19 ignored) ----
    const fs::path v1 = tmp / "v1.dynamo";
    write_bundle(v1, make_header(kDynamoFormatVersionV1, ModelFamily::Unknown, TokenizerKind::Unknown, 0), "");
    {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(v1.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::Inkling2);
        CHECK(info.format_version == kDynamoFormatVersionV1);
        CHECK(info.tokenizer_kind == TokenizerKind::InklingTiktokenO200k);
        CHECK(info.unwired_data_bytes == 0);
        CHECK(info.path == v1.string());
    }

    // ---- peek_bundle(): synthetic v2 Qwen4 with JSON metadata ----
    const std::string json = R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1})";
    const fs::path v2 = tmp / "v2.dynamo";
    write_bundle(v2, make_header(kDynamoFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, json.size()),
                 json);
    {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(v2.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::Qwen4);
        CHECK(info.format_version == kDynamoFormatVersionV2);
        CHECK(info.tokenizer_kind == TokenizerKind::Qwen4Tiktoken);
        CHECK(info.json_meta == json);
    }

    // ---- peek_bundle(): bad magic / truncated / missing ----
    {
        DynamoHeader bad = make_header(kDynamoFormatVersionV1, ModelFamily::Unknown, TokenizerKind::Unknown, 0);
        bad.magic[0] = 'X';
        const fs::path badp = tmp / "bad.dynamo";
        write_bundle(badp, bad, "");
        BundleInfo info;
        CHECK(!ModelRegistry::peek_bundle(badp.string(), &info).ok());

        const fs::path shortp = tmp / "short.dynamo";
        write_text(shortp, "DYNAMO01");
        CHECK(!ModelRegistry::peek_bundle(shortp.string(), &info).ok());
        CHECK(!ModelRegistry::peek_bundle((tmp / "missing.dynamo").string(), &info).ok());
    }

    // ---- peek_bundle(): directory config.json model_type ----
    {
        const fs::path dir = tmp / "hf_inkling";
        fs::create_directories(dir);
        write_text(dir / "config.json", "{\n  \"architectures\": [\"Inkling2Loop\"],\n  \"model_type\": \"inkling2_loop\"\n}\n");
        BundleInfo info;
        CHECK(ModelRegistry::peek_bundle(dir.string(), &info).ok());
        CHECK(info.family == ModelFamily::Inkling2);
        CHECK(info.tokenizer_kind == TokenizerKind::InklingTiktokenO200k);

        const fs::path other = tmp / "hf_other";
        fs::create_directories(other);
        write_text(other / "config.json", R"({"model_type": "llama"})");
        CHECK(!ModelRegistry::peek_bundle(other.string(), &info).ok());

        const fs::path empty = tmp / "hf_empty";
        fs::create_directories(empty);
        CHECK(!ModelRegistry::peek_bundle(empty.string(), &info).ok());
    }

    // ---- resolve(): auto, matching force, mismatch rejection ----
    {
        const ModelBackend* be = nullptr;
        BundleInfo info;
        CHECK(ModelRegistry::resolve(v1.string(), ModelFamily::Unknown, &be, &info).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::Inkling2));
        CHECK(ModelRegistry::resolve(v1.string(), ModelFamily::Inkling2, &be, &info).ok());

        be = nullptr;
        const Status mm = ModelRegistry::resolve(v1.string(), ModelFamily::Qwen4, &be, &info);
        CHECK(!mm.ok() && mm.code == ErrorCode::InvalidArgument);
        CHECK(be == nullptr);

        CHECK(ModelRegistry::resolve(v2.string(), ModelFamily::Unknown, &be, &info).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::Qwen4));
        const Status mm2 = ModelRegistry::resolve(v2.string(), ModelFamily::Inkling2, &be, &info);
        CHECK(!mm2.ok() && mm2.code == ErrorCode::InvalidArgument);
    }

    fs::remove_all(tmp, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_registry: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_registry: all checks passed\n");
    return 0;
}

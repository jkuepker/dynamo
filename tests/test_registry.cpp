// tests/test_registry.cpp — ModelRegistry: find (explicit switch), peek_bundle on synthetic `.dynamo` v1 / v2
// headers and HF directories (`config.json` model_type), resolve() forced-family mismatch rejection, and the
// family backend identities / KV geometry specs (roadmap §4.2, §5.5, §8.1).

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/types.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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

int run_bench_info(const fs::path& bench_bin, const fs::path& model_path) {
    const pid_t pid = ::fork();
    if (pid == 0) {
        std::string bin_s = bench_bin.string();
        std::string mod_s = model_path.string();
        char* const argv[] = {
            bin_s.data(),
            const_cast<char*>("--model"),
            mod_s.data(),
            const_cast<char*>("--mode"),
            const_cast<char*>("info"),
            nullptr,
        };
        ::execv(bin_s.c_str(), argv);
        ::_exit(127);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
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
            CHECK(d.default_spec == SpecMode::Mtp);
            CHECK(d.default_kv_dtype == KVDtype::BF16);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::Off))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::SuffixOnly))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::Mtp))) != 0);
            CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(SpecMode::DSpark))) == 0);
            CHECK((d.supported_kv_mask & (1u << static_cast<uint32_t>(KVDtype::BF16))) != 0);
            CHECK((d.supported_kv_mask & (1u << static_cast<uint32_t>(KVDtype::Q8_B32))) != 0);
            CHECK((d.supported_kv_mask & (1u << static_cast<uint32_t>(KVDtype::WHT_KQ8B16_VQ4B32))) == 0);
            CHECK(d.default_max_model_len == 65536u);
            CHECK(d.max_model_len_cap == 1048576u);
            CHECK(d.per_slot_wired_state_bytes == 135ULL * 1024ULL * 1024ULL);
            EngineConfig mtp_cfg{};
            mtp_cfg.spec.mode = SpecMode::Mtp;
            CHECK(qw->kv_geometry_spec(bi, mtp_cfg, &s).ok());
            CHECK(s.num_full_layers == 11);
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

        // Overflow-safe JSON metadata range check: offset + bytes wraps uint64_t below file size.
        DynamoHeader wrap = make_header(kDynamoFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        wrap.json_meta_offset = std::numeric_limits<uint64_t>::max() - 16ULL;
        const fs::path wrapp = tmp / "wrap_json.dynamo";
        {
            std::vector<char> bytes(static_cast<size_t>(wrap.total_file_bytes), 0);
            std::memcpy(bytes.data(), &wrap, sizeof(wrap));
            std::ofstream out(wrapp, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        const Status wrap_st = ModelRegistry::peek_bundle(wrapp.string(), &info);
        CHECK(!wrap_st.ok() && wrap_st.code == ErrorCode::FormatError);

        // JSON metadata before header end or overlapping wired data_offset must also fail.
        DynamoHeader pre_hdr = make_header(kDynamoFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        pre_hdr.json_meta_offset = 128;
        const fs::path pre_p = tmp / "pre_json.dynamo";
        write_bundle(pre_p, pre_hdr, std::string(64, ' '));
        const Status pre_st = ModelRegistry::peek_bundle(pre_p.string(), &info);
        CHECK(!pre_st.ok() && pre_st.code == ErrorCode::FormatError);

        DynamoHeader overlap = make_header(kDynamoFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 64);
        overlap.json_meta_offset = overlap.data_offset - 32;
        const fs::path ov_p = tmp / "overlap_json.dynamo";
        write_bundle(ov_p, overlap, std::string(64, ' '));
        const Status ov_st = ModelRegistry::peek_bundle(ov_p.string(), &info);
        CHECK(!ov_st.ok() && ov_st.code == ErrorCode::FormatError);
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

    // ---- dynamo-bench --mode info: kTensorUnwired slab bounds ----
    const fs::path bench_bin = fs::path(argv[0]).parent_path() / "dynamo-bench";
    if (fs::exists(bench_bin)) {
        auto write_unwired_bundle = [&](const fs::path& p, uint64_t unwired_off_rel, uint64_t unwired_len,
                                        uint64_t wired_off_rel, uint64_t wired_len) {
            DynamoHeader h = make_header(kDynamoFormatVersionV2, ModelFamily::Qwen4, TokenizerKind::Qwen4Tiktoken, 0);
            h.num_tensors         = 2;
            h.table_offset        = kDynamoHeaderBytes;
            h.table_bytes         = 2 * sizeof(DynamoTensorDesc);
            h.data_offset         = 16384;
            h.data_bytes          = 16384;
            h.unwired_data_offset = 32768;
            h.unwired_data_bytes  = 16384;
            h.total_file_bytes    = 49152;
            std::vector<DynamoTensorDesc> descs(2);
            std::snprintf(descs[0].name, kDynamoNameMax, "wired.w");
            descs[0].data_offset  = wired_off_rel;
            descs[0].byte_length  = wired_len;
            descs[0].tensor_flags = kTensorNone;
            std::snprintf(descs[1].name, kDynamoNameMax, "unwired.ple");
            descs[1].data_offset  = unwired_off_rel;
            descs[1].byte_length  = unwired_len;
            descs[1].tensor_flags = kTensorUnwired;

            std::vector<char> bytes(static_cast<size_t>(h.total_file_bytes), 0);
            std::memcpy(bytes.data(), &h, sizeof(h));
            std::memcpy(bytes.data() + h.table_offset, descs.data(), descs.size() * sizeof(DynamoTensorDesc));
            std::ofstream out(p, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        };

        const fs::path ok_unwired = tmp / "ok_unwired.dynamo";
        write_unwired_bundle(ok_unwired, 0, 128, 0, 128);
        CHECK(run_bench_info(bench_bin, ok_unwired) == 0);

        // Unwired tensor overflows unwired_data_bytes: must fail.
        const fs::path bad_unwired = tmp / "bad_unwired.dynamo";
        write_unwired_bundle(bad_unwired, 16384 - 128, 256, 0, 128);
        CHECK(run_bench_info(bench_bin, bad_unwired) != 0);

        // Wired tensor bleeds past data_bytes into unwired slab: must fail.
        const fs::path bad_wired = tmp / "bad_wired.dynamo";
        write_unwired_bundle(bad_wired, 0, 128, 16384 - 128, 256);
        CHECK(run_bench_info(bench_bin, bad_wired) != 0);

        // v1 bundle: tensor_flags is reserved_u32 (ignored) and must validate against data_offset/data_bytes.
        {
            DynamoHeader h1 = make_header(kDynamoFormatVersionV1, ModelFamily::Unknown, TokenizerKind::Unknown, 0);
            h1.num_tensors      = 1;
            h1.table_offset     = kDynamoHeaderBytes;
            h1.table_bytes      = sizeof(DynamoTensorDesc);
            h1.data_offset      = 16384;
            h1.data_bytes       = 16384;
            h1.total_file_bytes = 32768;
            DynamoTensorDesc td{};
            std::snprintf(td.name, kDynamoNameMax, "v1.w");
            td.data_offset  = 0;
            td.byte_length  = 128;
            td.tensor_flags = 0xFFFFFFFFu; // v1 reserved_u32: must NOT be treated as kTensorUnwired
            std::vector<char> bytes(static_cast<size_t>(h1.total_file_bytes), 0);
            std::memcpy(bytes.data(), &h1, sizeof(h1));
            std::memcpy(bytes.data() + h1.table_offset, &td, sizeof(td));
            const fs::path v1_info = tmp / "v1_info.dynamo";
            std::ofstream out(v1_info, std::ios::binary);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            out.close();
            CHECK(run_bench_info(bench_bin, v1_info) == 0);
        }
    } else {
        std::fprintf(stderr, "NOTE: dynamo-bench not found at %s; skipping run_info_mode subprocess checks\n",
                     bench_bin.c_str());
    }

    fs::remove_all(tmp, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_registry: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_registry: all checks passed\n");
    return 0;
}

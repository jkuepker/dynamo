// tests/test_registry.cpp — ModelRegistry: find (explicit switch), peek_bundle on synthetic `.dynamo` v1 / v2
// headers and HF directories (`config.json` model_type), resolve() forced-family mismatch rejection, and the
// family backend identities / KV geometry specs (roadmap §4.2, §5.5, §8.1).

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kv_cache.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/types.hpp"
#include "format/fitq_container.hpp"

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

const char* family_label_for_test(ModelFamily f) {
    return f == ModelFamily::Qwen4 ? "qwen4" : (f == ModelFamily::Inkling2 ? "inkling2" : "unknown");
}

// Minimal valid FITQ v1.0 container (one 64 B exact record) with caller-supplied `meta` members, e.g.
// `,"model":{"model_type":"qwen4_moe"}`. Header-only checks (signature + weights_sha256) are consistent.
void write_fitq(const fs::path& p, const std::string& meta_extra) {
    std::vector<uint8_t> payload(64);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(i * 7u + 3u);
    const std::string sha = format::sha256_hex(payload.data(), payload.size());
    const std::string T   = "{\"w.exact\":\"" + sha + "\"}";
    const std::string R   = "{\"w.exact\":{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{\"data\":[0,64]},"
                            "\"role\":\"x\",\"shape\":[32]}}";
    const std::string preimage = "{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}";
    const std::string weights  = format::sha256_hex(preimage.data(), preimage.size());
    std::string hdr = "{\"format\":\"FITQ\",\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\","
                      "\"layers\":\"l\"}" + meta_extra + ",\"signature\":\"" + std::string(64, '0') +
                      "\",\"snapshot\":\"1.0\",\"tensor_sha256\":" + T + ",\"weights_sha256\":\"" + weights +
                      "\"},\"tensors\":" + R + ",\"version\":1}";
    const std::string marker = "\"signature\":\"";
    const size_t      sig_at = hdr.find(marker) + marker.size();
    hdr.replace(sig_at, 64, format::sha256_hex(hdr.data(), hdr.size()));
    const uint64_t H_total = (16 + hdr.size() + 63) / 64 * 64;
    const std::string padded = hdr + std::string(H_total - 16 - hdr.size(), ' ');
    std::vector<uint8_t> file(static_cast<size_t>(H_total + payload.size()), 0);
    std::memcpy(file.data(), "FITQ", 4);
    const uint32_t ver = 1;
    std::memcpy(file.data() + 4, &ver, 4);
    const uint64_t H = padded.size();
    std::memcpy(file.data() + 8, &H, 8);
    std::memcpy(file.data() + 16, padded.data(), padded.size());
    std::memcpy(file.data() + H_total, payload.data(), payload.size());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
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
            CHECK(d.fixed_wired_workspace_bytes == 3584ULL * 1024ULL * 1024ULL);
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
            CHECK(d.supported_kv_mask == (1u << static_cast<uint32_t>(KVDtype::BF16)));
            CHECK(d.default_max_model_len == 65536u);
            CHECK(d.max_model_len_cap == 1048576u);
            CHECK(d.fixed_wired_workspace_bytes == 640ULL * 1024ULL * 1024ULL);
            CHECK(d.per_slot_wired_state_bytes == 135ULL * 1024ULL * 1024ULL);
            EngineConfig mtp_cfg{};
            mtp_cfg.spec.mode = SpecMode::Mtp;
            CHECK(qw->kv_geometry_spec(bi, mtp_cfg, &s).ok());
            CHECK(s.num_full_layers == 11);
            std::unique_ptr<Engine> eng;
            const Status st = qw->create_engine(EngineConfig{}, bi, &eng);
            CHECK(!st.ok() && st.code == ErrorCode::Unsupported);
            CHECK(eng == nullptr);
            // supported_kv_mask must agree with Qwen4Engine::create for every KVDtype:
            // non-BF16 dtypes are rejected immediately with Unsupported ("kv_dtype bf16 only"),
            // while BF16 passes the kv_dtype gate (failing only on empty json_meta).
            BundleInfo bi_v2 = bi;
            bi_v2.format_version = kDynamoFormatVersionV2;
            bi_v2.container      = BundleContainer::Dynamo;
            for (KVDtype dt : {KVDtype::BF16, KVDtype::Q8_B32, KVDtype::WHT_KQ8B16_VQ8B32, KVDtype::WHT_KQ8B16_VQ4B32}) {
                EngineConfig kv_cfg{};
                kv_cfg.kv_dtype = dt;
                std::unique_ptr<Engine> kv_eng;
                const Status kst = qw->create_engine(kv_cfg, bi_v2, &kv_eng);
                CHECK(!kst.ok() && kv_eng == nullptr);
                const bool advertised = (d.supported_kv_mask & (1u << static_cast<uint32_t>(dt))) != 0u;
                const bool kv_rejected =
                    (kst.code == ErrorCode::Unsupported && kst.message.find("kv_dtype") != std::string::npos);
                CHECK(advertised != kv_rejected);
            }
        }
        // Muse-Glimmer-1.5 (Wave 2): explicit switch entry, identity, defaults, KV geometry.
        const ModelBackend* mg = ModelRegistry::find(ModelFamily::MuseGlimmer);
        CHECK(mg != nullptr);
        CHECK(mg == ModelRegistry::find(ModelFamily::MuseGlimmer));
        CHECK(mg != qw && mg != ink);
        if (mg) {
            CHECK(mg->family() == ModelFamily::MuseGlimmer);
            CHECK(mg->family_name() == "muse_glimmer");
            BundleInfo bi;
            bi.family = ModelFamily::MuseGlimmer;
            KVGeometrySpec s{};
            CHECK(mg->kv_geometry_spec(bi, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 13 && s.num_kv_heads == 2 && s.head_dim == 128);
            CHECK(s.index_key_dim == 0 && s.index_compress_ratio == 0);
            ModelDefaults d;
            CHECK(mg->defaults(bi, &d).ok());
            CHECK(d.metallib_name == "muse_glimmer.metallib");
            CHECK(d.served_model_name == "muse-glimmer-1.5-30b");
            CHECK(!d.tokenizer_dir_candidates.empty());
            CHECK(d.default_spec == SpecMode::SuffixDFlash2);
            for (SpecMode m : {SpecMode::Off, SpecMode::SuffixOnly, SpecMode::DFlash2, SpecMode::SuffixDFlash2}) {
                CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(m))) != 0);
            }
            for (SpecMode m : {SpecMode::Mtp, SpecMode::DSpark, SpecMode::SuffixMtp, SpecMode::NaxDraft16}) {
                CHECK((d.supported_spec_mask & (1u << static_cast<uint32_t>(m))) == 0);
            }
            CHECK(d.default_kv_dtype == KVDtype::BF16);
            CHECK(d.supported_kv_mask == (1u << static_cast<uint32_t>(KVDtype::BF16)));
            CHECK(d.max_model_len_cap == 1048576u);
            BundleInfo wrong;
            wrong.family = ModelFamily::Qwen4;
            CHECK(!mg->kv_geometry_spec(wrong, EngineConfig{}, &s).ok());
            CHECK(!mg->defaults(wrong, &d).ok());
            // A non-v2 / peeked-only info is rejected before any Metal work.
            std::unique_ptr<Engine> eng;
            const Status st = mg->create_engine(EngineConfig{}, bi, &eng);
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
    // peek_any_bundle_info validates the v2 JSON schema (schema, family == header family, family_config_version,
    // tokenizer.kind) in addition to the 4096 B header.
    const std::string json =
        R"({"schema":"dynamo.bundle/v2","family":"qwen4","family_config_version":1,"tokenizer":{"kind":"qwen4_tiktoken"}})";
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

    // ---- peek_bundle() / resolve(): synthetic v2 Muse-Glimmer (header + JSON metadata) ----
    const std::string mg_json =
        R"({"schema":"dynamo.bundle/v2","family":"muse_glimmer","family_config_version":1,"bundle_kind":"target",)"
        R"("tokenizer":{"kind":"muse_glimmer_hf_json"}})";
    const fs::path v2mg = tmp / "v2_mg.dynamo";
    write_bundle(v2mg, make_header(kDynamoFormatVersionV2, ModelFamily::MuseGlimmer, TokenizerKind::MuseGlimmerHfJson,
                                   mg_json.size()),
                 mg_json);
    {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(v2mg.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::MuseGlimmer);
        CHECK(info.format_version == kDynamoFormatVersionV2);
        CHECK(info.tokenizer_kind == TokenizerKind::MuseGlimmerHfJson);
        CHECK(info.json_meta == mg_json);
        const ModelBackend* be = nullptr;
        BundleInfo ri;
        CHECK(ModelRegistry::resolve(v2mg.string(), ModelFamily::Unknown, &be, &ri).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::MuseGlimmer));
        CHECK(ri.family == ModelFamily::MuseGlimmer);
        be = nullptr;
        CHECK(ModelRegistry::resolve(v2mg.string(), ModelFamily::MuseGlimmer, &be, &ri).ok() && be != nullptr);
        be = nullptr;
        const Status mm = ModelRegistry::resolve(v2mg.string(), ModelFamily::Qwen4, &be, &ri);
        CHECK(!mm.ok() && mm.code == ErrorCode::InvalidArgument && be == nullptr);
        // Without "dims" the backend falls back to the canonical 30B geometry.
        if (const ModelBackend* mg = ModelRegistry::find(ModelFamily::MuseGlimmer)) {
            KVGeometrySpec s{};
            CHECK(mg->kv_geometry_spec(ri, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 13 && s.num_kv_heads == 2 && s.head_dim == 128);
            // Header-only bundle (no tensors / payload): engine creation fails cleanly, never crashes.
            EngineConfig ec;
            ec.model_path = v2mg.string();
            std::unique_ptr<Engine> eng;
            CHECK(!mg->create_engine(ec, ri, &eng).ok());
            CHECK(eng == nullptr);
        }
        // The v0.18.0 shim resolves the same backend (and fails cleanly on the header-only bundle).
        EngineConfig ec;
        ec.model_path = v2mg.string();
        std::unique_ptr<Engine> eng;
        CHECK(!Engine::create(ec, &eng).ok() && eng == nullptr);
    }

    // ---- peek_bundle() / resolve(): synthetic v2 NemoChonk (header + JSON metadata) ----
    const std::string nc_json =
        R"({"schema":"dynamo.bundle/v2","family":"nemochonk","family_config_version":1,)"
        R"("tokenizer":{"kind":"hf_bpe_nemochonk"}})";
    const fs::path v2nc = tmp / "v2_nc.dynamo";
    write_bundle(v2nc, make_header(kDynamoFormatVersionV2, ModelFamily::NemoChonk, TokenizerKind::NemoChonkTekken,
                                   nc_json.size()),
                 nc_json);
    {
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(v2nc.string(), &info);
        CHECK(st.ok());
        CHECK(info.family == ModelFamily::NemoChonk);
        CHECK(info.format_version == kDynamoFormatVersionV2);
        CHECK(info.tokenizer_kind == TokenizerKind::NemoChonkTekken);
        CHECK(info.json_meta == nc_json);
        const ModelBackend* be = nullptr;
        BundleInfo ri;
        CHECK(ModelRegistry::resolve(v2nc.string(), ModelFamily::Unknown, &be, &ri).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::NemoChonk));
        CHECK(ri.family == ModelFamily::NemoChonk);
        be = nullptr;
        CHECK(ModelRegistry::resolve(v2nc.string(), ModelFamily::NemoChonk, &be, &ri).ok() && be != nullptr);
        be = nullptr;
        const Status mm = ModelRegistry::resolve(v2nc.string(), ModelFamily::Qwen4, &be, &ri);
        CHECK(!mm.ok() && mm.code == ErrorCode::InvalidArgument && be == nullptr);
        if (const ModelBackend* nc = ModelRegistry::find(ModelFamily::NemoChonk)) {
            ModelDefaults nd;
            CHECK(nc->defaults(ri, &nd).ok());
            CHECK(nd.fixed_wired_workspace_bytes >= (700ULL << 20));
            CHECK(nd.per_slot_wired_state_bytes >= (45ULL << 20));
            KVGeometrySpec s{};
            CHECK(nc->kv_geometry_spec(ri, EngineConfig{}, &s).ok());
            CHECK(s.num_full_layers == 8 && s.num_kv_heads == 1 && s.head_dim == 256 && s.index_key_dim == 128);
            EngineConfig ec;
            ec.model_path = v2nc.string();
            std::unique_ptr<Engine> eng;
            CHECK(!nc->create_engine(ec, ri, &eng).ok());
            CHECK(eng == nullptr);
        }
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

    // ---- peek_bundle() / resolve(): FITQ containers (synthetic header fixtures) ----
    {
        const fs::path fq = tmp / "qwen4.fitq";
        write_fitq(fq, R"(,"model":{"model_type":"qwen4_moe"})");
        BundleInfo info;
        const Status st = ModelRegistry::peek_bundle(fq.string(), &info);
        CHECK(st.ok());
        CHECK(info.container == BundleContainer::Fitq);
        CHECK(info.family == ModelFamily::Qwen4);
        CHECK(info.format_version == 1);  // FITQ container version; disambiguated by `container`
        CHECK(info.path == fq.string());
        CHECK(!info.json_meta.empty());

        // nested meta.model.config.model_type is honoured too
        const fs::path fq_cfg = tmp / "qwen4_cfg.fitq";
        write_fitq(fq_cfg, R"(,"model":{"config":{"model_type":"qwen4_moe"}})");
        BundleInfo info_cfg;
        CHECK(ModelRegistry::peek_bundle(fq_cfg.string(), &info_cfg).ok());
        CHECK(info_cfg.container == BundleContainer::Fitq && info_cfg.family == ModelFamily::Qwen4);

        const ModelBackend* be = nullptr;
        BundleInfo          ri;
        CHECK(ModelRegistry::resolve(fq.string(), ModelFamily::Unknown, &be, &ri).ok());
        CHECK(be == ModelRegistry::find(ModelFamily::Qwen4));
        CHECK(ri.container == BundleContainer::Fitq && ri.family == ModelFamily::Qwen4);
        be = nullptr;
        CHECK(ModelRegistry::resolve(fq.string(), ModelFamily::Qwen4, &be, &ri).ok() && be != nullptr);
        be = nullptr;
        const Status mm = ModelRegistry::resolve(fq.string(), ModelFamily::Inkling2, &be, &ri);
        CHECK(!mm.ok() && mm.code == ErrorCode::InvalidArgument && be == nullptr);

        // Unsupported model_type => Unsupported (never silently mapped); missing model_type => FormatError.
        const fs::path fq_llama = tmp / "llama.fitq";
        write_fitq(fq_llama, R"(,"model":{"model_type":"llama"})");
        BundleInfo bad;
        const Status un = ModelRegistry::peek_bundle(fq_llama.string(), &bad);
        CHECK(!un.ok() && un.code == ErrorCode::Unsupported);
        be = nullptr;
        CHECK(!ModelRegistry::resolve(fq_llama.string(), ModelFamily::Unknown, &be, &bad).ok() && be == nullptr);
        const fs::path fq_none = tmp / "no_model_type.fitq";
        write_fitq(fq_none, "");
        const Status nm = ModelRegistry::peek_bundle(fq_none.string(), &bad);
        CHECK(!nm.ok());

        // Corrupt FITQ magic is neither `.dynamo` nor FITQ.
        const fs::path fq_magic = tmp / "badmagic.fitq";
        fs::copy_file(fq, fq_magic);
        {
            std::fstream f(fq_magic, std::ios::in | std::ios::out | std::ios::binary);
            f.write("FITX", 4);
        }
        CHECK(!ModelRegistry::peek_bundle(fq_magic.string(), &bad).ok());
    }

    // ---- real staged FITQ asset (skipped cleanly when absent) ----
    {
        const fs::path real = "/opt/code/dynamo/.worktrees/weights/Qwen4-35B-A3B-FITQ-5.00bpw/"
                              "Qwen4-35B-A3B-FITQ-5.00bpw-Morrowmake.fitq";
        std::error_code rec;
        if (fs::is_regular_file(real, rec)) {
            BundleInfo info;
            const Status st = ModelRegistry::peek_bundle(real.string(), &info);
            CHECK(st.ok());
            if (st.ok()) {
                CHECK(info.container == BundleContainer::Fitq);
                CHECK(info.family == ModelFamily::Qwen4);
                CHECK(info.wired_data_bytes > 0);
                CHECK(info.total_file_bytes > 0);
                std::printf("real FITQ asset OK: container=fitq family=%s wired=%llu B unwired=%llu B file=%llu B\n",
                            family_label_for_test(info.family),
                            static_cast<unsigned long long>(info.wired_data_bytes),
                            static_cast<unsigned long long>(info.unwired_data_bytes),
                            static_cast<unsigned long long>(info.total_file_bytes));
            }
            const ModelBackend* be = nullptr;
            BundleInfo          ri;
            CHECK(ModelRegistry::resolve(real.string(), ModelFamily::Unknown, &be, &ri).ok());
            CHECK(be == ModelRegistry::find(ModelFamily::Qwen4));
            CHECK(!ModelRegistry::resolve(real.string(), ModelFamily::Inkling2, &be, &ri).ok());
        } else {
            std::fprintf(stderr, "NOTE: staged FITQ asset not found at %s; skipping real-asset checks\n", real.c_str());
        }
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

    if (const ModelBackend* mg = ModelRegistry::find(ModelFamily::MuseGlimmer)) {
        BundleInfo mg_bi;
        mg_bi.family = ModelFamily::MuseGlimmer;
        ModelDefaults mg_d;
        CHECK(mg->defaults(mg_bi, &mg_d).ok());
        CHECK(mg_d.fixed_wired_workspace_bytes == 704ULL * 1024ULL * 1024ULL);
        CHECK(mg_d.default_prefill_chunk == 2048u);
        ::setenv("DYNAMO_NO_MG_C2R2_GRID2K", "1", 1);
        CHECK(mg->defaults(mg_bi, &mg_d).ok());
        CHECK(mg_d.fixed_wired_workspace_bytes == 320ULL * 1024ULL * 1024ULL);
        CHECK(mg_d.default_prefill_chunk == 1024u);
        ::unsetenv("DYNAMO_NO_MG_C2R2_GRID2K");
    }

    fs::remove_all(tmp, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_registry: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_registry: all checks passed\n");
    return 0;
}

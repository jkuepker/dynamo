// src/models/registry.cpp — `ModelRegistry` (explicit switch, no static self-registration) and the v0.18.0
// `Engine::create` compatibility shim (roadmap §4.2, §8.1).
//
// `peek_bundle` is startup-only and header-only (no payload mmap, no Metal): `peek_any_bundle_info` sniffs the
// container magic. `DYNAMO01` => frozen `decode_bundle_header` (v1 => Inkling2, v2 => header family). `FITQ` =>
// family-agnostic `BundleInfo` (family Unknown) whose `meta.model_type` is mapped to a `ModelFamily` HERE by an
// explicit table (`src/format/` never interprets `model_type`, AGENTS.md §2.3). A directory resolves through
// `config.json` `model_type` (Inkling-only, as in v0.18.0).

#include "inkling2/inkling2_backend.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/model_registry.hpp"
#include "format/fitq_container.hpp"

#include <sys/stat.h>

#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>

namespace dynamo {

namespace qwen4 {
const ModelBackend& backend() noexcept; // src/models/qwen4/qwen4_backend.cpp
} // namespace qwen4

namespace muse_glimmer {
const ModelBackend& backend() noexcept; // src/models/muse_glimmer/mg_backend.cpp
} // namespace muse_glimmer

namespace nemochonk {
const ModelBackend& backend() noexcept; // src/models/nemochonk/nc_backend.cpp
} // namespace nemochonk

namespace {

const char* family_label(ModelFamily f) noexcept {
    switch (f) {
        case ModelFamily::Unknown:     return "unknown";
        case ModelFamily::Inkling2:    return "inkling2";
        case ModelFamily::Qwen4:       return "qwen4";
        case ModelFamily::MuseGlimmer: return "muse_glimmer";
        case ModelFamily::NemoChonk:   return "nemochonk";
    }
    return "unknown";
}

// FITQ `meta.model.model_type` -> family. Explicit table; extend here when a family gains a FITQ producer.
ModelFamily family_for_fitq_model_type(const std::string& model_type) noexcept {
    if (model_type == "qwen4_moe") return ModelFamily::Qwen4;
    return ModelFamily::Unknown;
}

// Minimal extraction of the top-level `"model_type": "<str>"` value (startup-only; no JSON dependency).
bool extract_model_type(const std::string& json, std::string* out) {
    const std::string key = "\"model_type\"";
    size_t pos = json.find(key);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + key.size());
    if (pos == std::string::npos) return false;
    pos = json.find_first_not_of(" \t\r\n", pos + 1);
    if (pos == std::string::npos || json[pos] != '"') return false;
    const size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    *out = json.substr(pos + 1, end - pos - 1);
    return true;
}

Status peek_directory(const std::string& dir, BundleInfo* out) {
    const std::string cfg_path = dir + "/config.json";
    std::ifstream in(cfg_path, std::ios::binary);
    if (!in) {
        return Status::Err(ErrorCode::IoError, "peek_bundle: directory has no config.json: " + dir);
    }
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string model_type;
    if (!extract_model_type(json, &model_type)) {
        return Status::Err(ErrorCode::FormatError, "peek_bundle: config.json has no model_type: " + cfg_path);
    }
    // Directory models are Inkling-only (v0.18.0): `inkling2_loop` (and any `inkling*` alias).
    if (model_type.rfind("inkling", 0) != 0) {
        return Status::Err(ErrorCode::Unsupported,
                           "peek_bundle: unsupported config.json model_type '" + model_type +
                               "' (directories are Inkling2-only; pack a .dynamo bundle)");
    }
    BundleInfo info;
    info.path           = dir;
    info.family         = ModelFamily::Inkling2;
    info.format_version = 0; // not a .dynamo bundle
    info.tokenizer_kind = TokenizerKind::InklingTiktokenO200k;
    *out = std::move(info);
    return Status::Ok();
}

} // namespace

Status ModelRegistry::peek_bundle(const std::string& path, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "peek_bundle: null out pointer");
    }
    struct stat sb{};
    if (::stat(path.c_str(), &sb) != 0) {
        return Status::Err(ErrorCode::IoError, "peek_bundle: cannot stat " + path);
    }
    if (S_ISDIR(sb.st_mode)) {
        return peek_directory(path, out);
    }

    BundleInfo info;
    Status st = peek_any_bundle_info(path, &info);
    if (!st.ok()) return st;
    if (info.container == BundleContainer::Fitq) {
        // The format layer leaves family Unknown; map meta.model.model_type (else meta.model.config.model_type).
        FitqContainer        c;
        FitqContainerOptions co;
        co.allow_overlap = true;  // same options as peek_fitq_info
        st = FitqContainer::open(path, co, &c);
        if (!st.ok()) return st;
        const std::string& model_type = c.meta().model_type;
        if (model_type.empty()) {
            return Status::Err(ErrorCode::FormatError,
                               "peek_bundle: FITQ container has no meta.model.model_type: " + path);
        }
        info.family = family_for_fitq_model_type(model_type);
        if (info.family == ModelFamily::Unknown) {
            return Status::Err(ErrorCode::Unsupported,
                               "peek_bundle: unsupported FITQ model_type '" + model_type + "' (" + path + ")");
        }
    }
    info.path = path;
    *out = std::move(info);
    return Status::Ok();
}

const ModelBackend* ModelRegistry::find(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::Inkling2:    return &inkling2::backend();
        case ModelFamily::Qwen4:       return &qwen4::backend();
        case ModelFamily::MuseGlimmer: return &muse_glimmer::backend();
        case ModelFamily::NemoChonk:   return &nemochonk::backend();
        case ModelFamily::Unknown:     return nullptr;
    }
    return nullptr;
}

Status ModelRegistry::resolve(const std::string& path, ModelFamily forced,
                              const ModelBackend** out_backend, BundleInfo* out_info) {
    if (out_backend == nullptr || out_info == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "ModelRegistry::resolve: null out pointer");
    }
    *out_backend = nullptr;
    BundleInfo info;
    Status st = peek_bundle(path, &info);
    if (!st.ok()) return st;
    if (forced != ModelFamily::Unknown && forced != info.family) {
        return Status::Err(ErrorCode::InvalidArgument,
                           std::string("ModelRegistry::resolve: --family ") + family_label(forced) +
                               " does not match bundle family " + family_label(info.family) + " (" + path + ")");
    }
    const ModelBackend* be = find(info.family);
    if (be == nullptr) {
        return Status::Err(ErrorCode::Unsupported,
                           std::string("ModelRegistry::resolve: no backend for family ") + family_label(info.family));
    }
    *out_backend = be;
    *out_info    = std::move(info);
    return Status::Ok();
}

// v0.18.0 compatibility shim: resolve the bundle family, then delegate to the family backend.
Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "Engine::create: null out pointer");
    }
    const ModelBackend* backend = nullptr;
    BundleInfo info;
    Status st = ModelRegistry::resolve(cfg.model_path, cfg.family, &backend, &info);
    if (!st.ok()) return st;
    return backend->create_engine(cfg, info, out);
}

} // namespace dynamo

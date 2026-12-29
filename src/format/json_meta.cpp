// src/format/json_meta.cpp — Thin adapter over `armature::format::BundleJsonMeta` and
// `armature::format::validate_bundle_json_meta` (roadmap §5.7).

#include "format/json_meta.hpp"

#include "armature/bundle_json_meta.hpp"

#include <string>
#include <utility>

namespace dynamo::format {

bool json_meta_backend_available() noexcept {
#if defined(DYNAMO_HAS_SIMDJSON)
    return true;
#else
    return false;
#endif
}

std::string_view model_family_name(ModelFamily family) noexcept {
    switch (family) {
        case ModelFamily::Inkling2:    return armature::families::kInkling2;
        case ModelFamily::Qwen4:       return armature::families::kQwen4;
        case ModelFamily::MuseGlimmer: return armature::families::kMuseGlimmer;
        case ModelFamily::NemoChonk:   return armature::families::kNemoChonk;
        case ModelFamily::Unknown:     return "";
    }
    return "";
}

ModelFamily model_family_from_name(std::string_view name) noexcept {
    const std::string_view canon = armature::format::canonical_family_name(name);
    if (canon == armature::families::kInkling2)    return ModelFamily::Inkling2;
    if (canon == armature::families::kQwen4)       return ModelFamily::Qwen4;
    if (canon == armature::families::kMuseGlimmer) return ModelFamily::MuseGlimmer;
    if (canon == armature::families::kNemoChonk)   return ModelFamily::NemoChonk;
    return ModelFamily::Unknown;
}

// ---------------------------------------------------------------------------------------------
// JsonMeta
// ---------------------------------------------------------------------------------------------
struct JsonMeta::Impl {
    armature::format::BundleJsonMeta meta;
};

JsonMeta::JsonMeta() = default;
JsonMeta::~JsonMeta() = default;
JsonMeta::JsonMeta(JsonMeta&&) noexcept = default;
JsonMeta& JsonMeta::operator=(JsonMeta&&) noexcept = default;

bool JsonMeta::valid() const noexcept {
    return impl_ != nullptr && impl_->meta.valid();
}

Status JsonMeta::parse(std::string_view json, JsonMeta* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "JsonMeta::parse: null out");
    }
#if defined(DYNAMO_HAS_SIMDJSON)
    armature::format::BundleJsonMeta meta;
    Status st = armature::format::BundleJsonMeta::parse_document(json, &meta);
    if (!st.ok()) return st;
    auto impl  = std::make_unique<Impl>();
    impl->meta = std::move(meta);
    out->impl_ = std::move(impl);
    return Status::Ok();
#else
    (void)json;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

bool JsonMeta::has(std::string_view pointer) const noexcept {
#if defined(DYNAMO_HAS_SIMDJSON)
    return impl_ != nullptr && impl_->meta.has(pointer);
#else
    (void)pointer;
    return false;
#endif
}

bool JsonMeta::is_object(std::string_view pointer) const noexcept {
#if defined(DYNAMO_HAS_SIMDJSON)
    return impl_ != nullptr && impl_->meta.is_object(pointer);
#else
    (void)pointer;
    return false;
#endif
}

Status JsonMeta::get_string(std::string_view pointer, std::string* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_string(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_u64(std::string_view pointer, uint64_t* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_u64(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_i64(std::string_view pointer, int64_t* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_i64(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_double(std::string_view pointer, double* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_double(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_bool(std::string_view pointer, bool* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_bool(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

Status JsonMeta::get_object_json(std::string_view pointer, std::string* out) const {
#if defined(DYNAMO_HAS_SIMDJSON)
    if (!impl_ || out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "JsonMeta: not parsed");
    return impl_->meta.get_object_json(pointer, out);
#else
    (void)pointer; (void)out;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

// ---------------------------------------------------------------------------------------------
// v2 validation
// ---------------------------------------------------------------------------------------------
Status validate_bundle_json_meta(std::string_view json, const BundleInfo& info) {
    if (info.format_version == kDynamoFormatVersionV1) {
        return Status::Ok();  // v1: optional, unchanged, never parsed
    }
    if (info.format_version != kDynamoFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: unsupported format_version");
    }
#if defined(DYNAMO_HAS_SIMDJSON)
    armature::format::BundleInfo a{};
    a.flavor         = armature::format::BundleFlavor::Dynamo;
    a.format_version = info.format_version;
    a.family         = std::string(model_family_name(info.family));
    a.family_wire    = static_cast<uint16_t>(info.family);
    return armature::format::validate_bundle_json_meta(json, a);
#else
    (void)json;
    return Status::Err(ErrorCode::Unsupported, "bundle JSON metadata: built without simdjson");
#endif
}

} // namespace dynamo::format

// src/format/bundle_header.cpp — `.dynamo` v1/v2 header validation & family-identity decode (roadmap §5.5).
//
// v1 (`format_version == 1`) runs EXACTLY the v0.18.0 header checks — never stricter — so every existing
// Inkling bundle keeps loading without repacking. Bytes 18..19 (reserved_u16) and 344..4095 (padding) are
// IGNORED for v1. v2 claims only those bytes and adds identity / slab-geometry validation.

#include "dynamo/format.hpp"

#include <cstring>
#include <string>

namespace dynamo {

namespace {

Status format_error(const std::string& msg) {
    return Status::Err(ErrorCode::FormatError, "decode_bundle_header: " + msg);
}

// Overflow-safe `offset + bytes <= limit`.
constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= limit - offset;
}

bool all_zero(const uint8_t* p, size_t n) noexcept {
    uint8_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc |= p[i];
    return acc == 0;
}

} // namespace

Status decode_bundle_header(const DynamoHeader& h, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "decode_bundle_header: null out");
    }

    // ---- Common checks (the v1 validator, verbatim semantics) ----
    if (std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) != 0) {
        return format_error("bad magic (expected \"DYNAMO01\")");
    }
    if (h.header_size != kDynamoHeaderBytes || h.tensor_desc_size != kDynamoTensorDescBytes) {
        return format_error("bad sizes (header_size must be 4096, tensor_desc_size 256)");
    }
    if ((h.data_offset % kDynamoPageAlign) != 0) {
        return format_error("wired slab align (data_offset % 16 KiB != 0)");
    }
    if (!range_within(h.data_offset, h.data_bytes, h.total_file_bytes)) {
        return format_error("wired slab bounds (data_offset + data_bytes > total_file_bytes)");
    }

    BundleInfo info{};
    info.path             = out->path;       // caller-owned fields are preserved
    info.json_meta        = out->json_meta;
    info.format_version   = h.format_version;
    info.weight_tier      = h.weight_tier;
    info.draft_tier       = h.draft_tier;
    info.flags            = h.flags;
    info.total_file_bytes = h.total_file_bytes;
    std::memcpy(info.model_fp.data(), h.model_fp_blake3, info.model_fp.size());

    switch (h.format_version) {
        case kDynamoFormatVersionV1:
            // Bytes 18..19 and 344..4095 are ignored: every v1 bundle is Inkling2 with no unwired slab.
            info.family              = ModelFamily::Inkling2;
            info.tokenizer_kind      = TokenizerKind::InklingTiktokenO200k;
            info.wired_data_offset   = h.data_offset;
            info.wired_data_bytes    = h.data_bytes;
            info.unwired_data_offset = 0;
            info.unwired_data_bytes  = 0;
            break;

        case kDynamoFormatVersionV2: {
            if (h.model_family == 0 || h.tokenizer_kind == 0) {
                return format_error("v2 identity (model_family and tokenizer_kind must be non-zero)");
            }
            if ((h.data_bytes % kDynamoPageAlign) != 0) {
                return format_error("wired size align (data_bytes % 16 KiB != 0)");
            }
            if (!all_zero(h.v2_reserved, sizeof(h.v2_reserved))) {
                return format_error("v2_reserved bytes 361..367 must be zero");
            }
            if (h.unwired_data_bytes != 0) {
                if ((h.unwired_data_offset % kDynamoPageAlign) != 0 ||
                    (h.unwired_data_bytes % kDynamoPageAlign) != 0) {
                    return format_error("unwired align (offset/bytes % 16 KiB != 0)");
                }
                // Wired end cannot overflow: range_within(data_offset, data_bytes, total) held above.
                if (h.unwired_data_offset < h.data_offset + h.data_bytes) {
                    return format_error("slabs overlap (unwired slab must start after the wired slab)");
                }
                if (!range_within(h.unwired_data_offset, h.unwired_data_bytes, h.total_file_bytes)) {
                    return format_error("unwired bounds (unwired_data_offset + unwired_data_bytes > total_file_bytes)");
                }
            } else if (h.unwired_data_offset != 0) {
                return format_error("unwired_data_offset must be 0 when unwired_data_bytes == 0");
            }
            info.family              = static_cast<ModelFamily>(h.model_family);  // registry rejects unknown
            info.tokenizer_kind      = static_cast<TokenizerKind>(h.tokenizer_kind);
            info.wired_data_offset   = h.data_offset;
            info.wired_data_bytes    = h.data_bytes;
            info.unwired_data_offset = h.unwired_data_offset;
            info.unwired_data_bytes  = h.unwired_data_bytes;
            break;
        }

        default:
            return Status::Err(ErrorCode::Unsupported,
                               "decode_bundle_header: unsupported format_version " +
                                   std::to_string(h.format_version));
    }

    *out = std::move(info);
    return Status::Ok();
}

} // namespace dynamo

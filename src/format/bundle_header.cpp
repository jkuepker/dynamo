// src/format/bundle_header.cpp — `.dynamo` v1/v2 header validation & family-identity decode (roadmap §5.5).
//
// Header validation and slab-geometry decode are `armature::format::decode_bundle_header` (shared with every
// engine; v1 runs EXACTLY the v0.18.0 header checks — never stricter — and ignores bytes 18..19 and 344..4095;
// v2 claims only those bytes and adds identity / slab-geometry validation). This file is the Dynamo-flavored
// adapter: DYNAMO01 only (armature also accepts STATOR01) and mapping onto the closed `ModelFamily` /
// `TokenizerKind` enums from the RAW wire values.

#include "dynamo/format.hpp"

#include <cstring>
#include <string>

namespace dynamo {

Status decode_bundle_header(const DynamoHeader& h, BundleInfo* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "decode_bundle_header: null out");
    }
    // armature accepts STATOR01 as well; a Stator bundle is not loadable by Dynamo.
    if (std::memcmp(h.magic, kDynamoMagic, sizeof(kDynamoMagic)) != 0) {
        return Status::Err(ErrorCode::FormatError, "decode_bundle_header: bad magic (expected \"DYNAMO01\")");
    }

    armature::format::BundleInfo a;
    Status st = armature::format::decode_bundle_header(h, &a);
    if (!st.ok()) return st;

    BundleInfo info{};
    info.path             = out->path;       // caller-owned fields are preserved
    info.json_meta        = out->json_meta;
    info.format_version   = a.format_version;
    info.weight_tier      = a.weight_tier;
    info.draft_tier       = a.draft_tier;
    info.flags            = a.flags;
    info.total_file_bytes = a.total_file_bytes;
    info.model_fp         = a.model_fp;  // dynamo::Hash256 == armature::Hash256
    info.wired_data_offset  = a.wired_data_offset;
    info.wired_data_bytes    = a.wired_data_bytes;
    info.unwired_data_offset = a.unwired_data_offset;
    info.unwired_data_bytes  = a.unwired_data_bytes;
    // Raw wire values only: armature's family STRING table is stator-numbered (3 = deepseek_v41, 4 = muse_glimmer)
    // while DYNAMO01 uses ModelFamily 3 = MuseGlimmer, and dynamo 4 = MuseGlimmerHfJson. v1 is synthesized by
    // armature as family_wire 1 (Inkling2) / tokenizer_kind_raw 1 (InklingTiktokenO200k). The registry rejects
    // unknown family / tokenizer values.
    info.family         = static_cast<ModelFamily>(a.family_wire);
    info.tokenizer_kind = static_cast<TokenizerKind>(a.tokenizer_kind_raw);

    *out = std::move(info);
    return Status::Ok();
}

} // namespace dynamo

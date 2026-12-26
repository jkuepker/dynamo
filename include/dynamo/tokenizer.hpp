#pragma once

// include/dynamo/tokenizer.hpp — Multi-backend native C++20 tokenizer, chat-template renderer,
// streaming reasoning/tool parser & JSON-Schema grammar contract (roadmap §7), provided by
// `armature::tokenizer` (third_party/armature). This header only aliases the shared CPU types into
// `namespace dynamo` and keeps the on-disk `TokenizerKind` <-> armature string-ID mapping.
//
// Backends by TokenizerKind: `InklingTiktokenO200k` (200,058 real ids; specials split out of ranks; no
// auto-BOS/EOS), `Qwen4Tiktoken` (canonical, 248,320 ids), `Qwen4HfTokenizerJson` (compatibility),
// `MuseGlimmerHfJson`.
//
// INVARIANTS (enforced by armature, covered by tests/test_tokenizer.cpp):
//   1. `encode(text, allow_special = false)` == tiktoken `encode_ordinary`.
//   2. `ChatTemplateRenderer::encode_chat` is injection-safe and segment-level.
//   3. Parser boundaries are decided BY TOKEN ID (from `special_ids()`); incomplete UTF-8 is buffered and
//      empty SSE deltas are never emitted.
//   4. Family-specific ids are only reachable via `Tokenizer::special_ids()` / `special_token_id()`.

#include "armature/tokenizer.hpp"
#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <string>
#include <string_view>

namespace dynamo {

using ToolCallSpec          = armature::ToolCallSpec;
using ChatMessage           = armature::ChatMessage;
using ToolDeclaration       = armature::ToolDeclaration;
using SpecialTokenIds       = armature::SpecialTokenIds;
using TokenizerLoadSpec     = armature::TokenizerLoadSpec;   // `kind` is an armature string ID (see below)
using Tokenizer             = armature::Tokenizer;
using ChatRenderOptions     = armature::ChatRenderOptions;
using ChatTemplateRenderer  = armature::ChatTemplateRenderer;
using DeltaChannel          = armature::DeltaChannel;
using ParsedStreamDelta     = armature::ParsedStreamDelta;
using ReasoningStreamParser = armature::StreamDeltaParser;
using StreamDeltaParser     = armature::StreamDeltaParser;
using JsonSchemaGrammar     = armature::JsonSchemaGrammar;

// On-disk `TokenizerKind` (format.hpp) -> armature tokenizer string ID (usable in `TokenizerLoadSpec::kind`).
inline std::string tokenizer_kind_name(TokenizerKind kind) {
    switch (kind) {
        case TokenizerKind::InklingTiktokenO200k: return std::string(armature::tokenizers::kTiktokenO200k);
        case TokenizerKind::Qwen4Tiktoken:        return std::string(armature::tokenizers::kTiktokenQwen4);
        case TokenizerKind::Qwen4HfTokenizerJson: return std::string(armature::tokenizers::kHfBpeQwen4);
        case TokenizerKind::MuseGlimmerHfJson:    return std::string(armature::tokenizers::kHfBpeMuseGlimmer);
        case TokenizerKind::NemoChonkTekken:      return std::string(armature::tokenizers::kHfBpeNemoChonk);
        case TokenizerKind::Unknown:              return {};
    }
    return {};
}

inline TokenizerKind tokenizer_kind_from_name(std::string_view name) noexcept {
    if (name == armature::tokenizers::kTiktokenO200k)    return TokenizerKind::InklingTiktokenO200k;
    if (name == armature::tokenizers::kTiktokenQwen4)    return TokenizerKind::Qwen4Tiktoken;
    if (name == armature::tokenizers::kHfBpeQwen4)       return TokenizerKind::Qwen4HfTokenizerJson;
    if (name == armature::tokenizers::kHfBpeMuseGlimmer) return TokenizerKind::MuseGlimmerHfJson;
    if (name == armature::tokenizers::kHfBpeNemoChonk)   return TokenizerKind::NemoChonkTekken;
    return TokenizerKind::Unknown;
}

} // namespace dynamo

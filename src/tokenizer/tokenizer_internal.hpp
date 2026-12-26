#pragma once

// src/tokenizer/tokenizer_internal.hpp — Re-exports `armature`'s internal tokenizer factories and
// JSON/UTF-8 helpers into `namespace dynamo` for family backends (`src/models/<family>/*_backend.cpp`),
// the server bridge, and contract tests. All tokenizer implementation TUs live in `third_party/armature`.
//
// Not part of the frozen public headers in `include/dynamo/`. Pure C++20 / simdjson-free.
//
// FAMILY ISOLATION (AGENTS.md §2.3): no family constant appears here; family-specific ids are resolved by
// armature's loader/template/parser files from the bound `Tokenizer`.

#include "dynamo/tokenizer.hpp"
#include "../../third_party/armature/src/tokenizer/tokenizer_internal.hpp"

#include <memory>
#include <string>

// Forward-declare armature's internal namespaces so the aliases below are valid even when a TU does not
// include the corresponding `bpe_core.hpp` / `*_specials.hpp` header.
namespace armature {
namespace bpe {}
namespace dsv41_tok {}
namespace muse_glimmer_tok {}
namespace nemochonk_tok {}
namespace qwen4_tok {}
namespace inkling2_tok {}
} // namespace armature

namespace dynamo {

namespace bpe              = armature::bpe;
namespace muse_glimmer_tok = armature::muse_glimmer_tok;
namespace nemochonk_tok    = armature::nemochonk_tok;
namespace qwen4_tok        = armature::qwen4_tok;
namespace inkling2_tok     = armature::inkling2_tok;

using armature::load_inkling2_tokenizer;
using armature::create_inkling2_chat_template;
using armature::create_inkling2_reasoning_parser;

using armature::load_qwen4_tokenizer;
inline Status load_qwen4_tokenizer(TokenizerKind kind,
                                   const std::string& path,
                                   std::unique_ptr<Tokenizer>* out,
                                   bool require_canonical_vocab = true) {
    return armature::load_qwen4_tokenizer(tokenizer_kind_name(kind), path, out, require_canonical_vocab);
}
using armature::create_qwen4_chat_template;
using armature::create_qwen4_reasoning_parser;

using armature::load_muse_glimmer_tokenizer;
using armature::create_muse_glimmer_chat_template;
using armature::create_muse_glimmer_reasoning_parser;

using armature::load_nemochonk_tokenizer;
using armature::load_nemochonk_tokenizer_from_json;
using armature::tekken_pretokenize;
using armature::create_nemochonk_chat_template;
using armature::create_nemochonk_reasoning_parser;

namespace detail {
using armature::detail::format_python_float;
using armature::detail::append_json_string;
using armature::detail::sanitize_utf8;
using armature::detail::drain_utf8_buffer;
using armature::detail::canonicalize_json;
using armature::detail::canonicalize_tool_args_json;
using armature::detail::ByteFeedable;
using armature::detail::VocabFastView;
} // namespace detail

} // namespace dynamo

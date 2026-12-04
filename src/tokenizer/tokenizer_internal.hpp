#pragma once

// Internal declarations shared within src/tokenizer/ and src/server/openai_api.cpp.
// Not part of the frozen public Step-0 headers in include/dynamo/.

#include "dynamo/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo::detail {

// Format a double using Python/Jinja str(float) rules:
//   - For `thinking_effort`: callers handle 0.0 -> "0" explicitly.
//   - Shortest round-trip decimal; scientific notation with 2-digit exponent for |x| < 1e-4 or |x| >= 1e16.
//   - Adds ".0" if the formatted value has neither '.' nor 'e'/'E' (matching Python float repr).
std::string format_python_float(double val);

// Append valid UTF-8 RFC 8259 JSON string literal (including surrounding quotes, ensure_ascii=false).
// Invalid UTF-8 byte sequences are replaced with U+FFFD so emitted JSON is always valid UTF-8.
void append_json_string(std::string_view s, std::string* out);

// Replace any invalid UTF-8 byte sequences with U+FFFD (\xEF\xBF\xBD).
std::string sanitize_utf8(std::string_view s);

// Parse raw JSON and re-serialize compactly (separators=(",",":"), ensure_ascii=false).
// If `sort_keys_recursive` is true, sorts object keys at every depth (matching Jinja `tojson(sort_keys=true)`).
Status canonicalize_json(std::string_view raw_json,
                         bool sort_keys_recursive,
                         std::string* out_json);

// Parse raw JSON (must be a JSON object) and serialize with top-level keys sorted case-sensitively
// while preserving nested object insertion order (matching chat_template.jinja lines 115-120).
Status canonicalize_tool_args_json(std::string_view raw_json,
                                   std::string* out_json);

// Exact Inkling-2-Mini `chat_template.jinja` string renderer.
Status render_chat_template_impl(const std::vector<ChatMessage>& messages,
                                 const ChatRenderOptions& opts,
                                 std::string* out_rendered);

// Safe prompt-injection-proof Inkling chat encoder: emits framing special token IDs directly
// and encodes message body text with `allow_special = false` (matching vLLM render_inkling2_messages
// and HF AutoTokenizer token-for-token on all non-adversarial prompts).
Status encode_chat_messages(const Tokenizer& tokenizer,
                            const std::vector<ChatMessage>& messages,
                            const ChatRenderOptions& opts,
                            std::vector<int32_t>* out_ids);

// Optional fast-path interface exposed by TiktokenTokenizer for JsonSchemaGrammar.
struct VocabFastView {
    virtual ~VocabFastView() = default;
    virtual uint32_t num_bpe_tokens() const noexcept = 0;
    virtual std::string_view raw_token_bytes(int32_t id) const noexcept = 0;
};

} // namespace dynamo::detail

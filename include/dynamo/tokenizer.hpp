#pragma once

// include/dynamo/tokenizer.hpp — Frozen v2 multi-backend tokenizer, chat-template renderer, streaming
// reasoning/tool parser & JSON-Schema grammar contract (roadmap §7).
//
// Implemented in `src/tokenizer/` (`dynamo_tokenizer`):
//   - Backends by TokenizerKind: `InklingTiktokenO200k` (200,058 real ids; specials split out of ranks; no
//     auto-BOS/EOS), `Qwen4Tiktoken` (canonical, 248,320 ids), `Qwen4HfTokenizerJson` (compatibility).
//   - Templates: `templates/inkling2_template.cpp` (v0.18.0 verbatim), `templates/qwen4_template.cpp` (ChatML).
//   - Parsers:   `parsers/inkling2_parser.cpp` (v0.18.0 verbatim), `parsers/qwen4_parser.cpp` (<think>/<tool_call>).
//
// INVARIANTS:
//   1. `encode(text, allow_special = false)` == tiktoken `encode_ordinary`: special-token LITERALS inside the
//      text are encoded as plain BPE.
//   2. `ChatTemplateRenderer::encode_chat` is injection-safe and segment-level: control segments (framing
//      specials) are emitted as ids; data segments (user/tool/model text) are encoded independently with
//      `encode_ordinary`; no cross-segment merges.
//   3. Parser boundaries are decided BY TOKEN ID (from `special_ids()`), never by re-encoded text; incomplete
//      UTF-8 is buffered and empty SSE deltas are never emitted.
//   4. Family-specific ids (EOS, think/tool delimiters, turn boundaries) are only reachable via
//      `Tokenizer::special_ids()` / `special_token_id()` — shared code never hard-codes them.

#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json; // Parsed object canonicalized to sorted compact JSON
};

struct ChatMessage {
    std::string               role;              // "system" | "developer" | "user" | "assistant" | "tool"
    std::string               content;
    std::string               reasoning_content; // Optional assistant reasoning history
    std::string               name;              // Optional tool or assistant name
    std::string               tool_call_id;      // For role == "tool"
    std::vector<ToolCallSpec> tool_calls;        // For role == "assistant"
};

struct ToolDeclaration {
    std::string type = "function";
    std::string name;
    std::string description;
    std::string parameters_json; // JSON object string
};

// Family special-token ids resolved by the tokenizer backend at load (-1 = not present).
struct SpecialTokenIds {
    int32_t bos = -1, eos = -1, pad = -1;
    std::vector<int32_t> stop_ids;                     // any => FinishReason::Stop
    int32_t think_begin = -1, think_end = -1;          // Qwen4 <think> 248068, </think> 248069
    int32_t tool_call_begin = -1, tool_call_end = -1;  // Qwen4 <tool_call> 248058, </tool_call> 248059
    std::vector<int32_t> turn_boundary_ids;            // fed to RecurrentStateCodec
};

struct TokenizerLoadSpec {
    TokenizerKind kind = TokenizerKind::Unknown;
    std::string   dir;  // tokenizer directory (backend-specific files: tiktoken/, tiktoken.model, tokenizer.json, ...)
};

// Native C++20 byte-level BPE tokenizer (hand-written pre-tokenizers; no regex engine in the hot path).
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Construct the backend selected by `spec.kind` from `spec.dir`.
    static Status load(const TokenizerLoadSpec& spec, std::unique_ptr<Tokenizer>* out);

    virtual TokenizerKind          kind() const noexcept = 0;
    virtual uint32_t               vocab_size_real() const noexcept = 0;   // 200058 | 248320 (248,044 BPE + 276 special/reserved)
    virtual const SpecialTokenIds& special_ids() const noexcept = 0;
    virtual int32_t                eos_token_id() const noexcept = 0;      // kept for v0.18.0 call sites
    virtual int32_t                pad_token_id() const noexcept = 0;

    // allow_special=false == tiktoken encode_ordinary: special-token LITERALS in the text are plain BPE.
    // allow_special=true recognizes `<|...|>` / added-token literals as their control ids.
    virtual Status encode(std::string_view text,
                          bool allow_special,
                          std::vector<int32_t>* out_ids) const = 0;

    // Decode full token sequence to UTF-8 string.
    virtual std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const = 0;

    // Decode a single token piece (used for `/v1/completions` `prompt_logprobs.decoded_token` and streaming).
    virtual std::string token_piece(int32_t token_id) const = 0;

    // Exact id of a special/added-token literal (e.g. "<think>"), or nullopt if not a special token.
    virtual std::optional<int32_t> special_token_id(std::string_view literal) const = 0;
};

struct ChatRenderOptions {                                // superset of v0.18.0
    // Inkling: named string ("none","minimal","low","medium","high","xhigh","max") or float in [0.0, 0.99].
    // Qwen4: reads reasoning_effort_str (off|low|medium|high|...) through THINKING_MAPPING.
    std::optional<std::string>   reasoning_effort_str;
    std::optional<double>        reasoning_effort_num;
    std::optional<bool>          enable_thinking;          // Qwen4: (None, None) effort => "high"; false == "off"
    bool                         add_generation_prompt = true; // Inkling template ignores (emits none)
    std::vector<ToolDeclaration> tools;
};

// Family chat template (created by ModelBackend::create_chat_template; bound to one Tokenizer).
class ChatTemplateRenderer {
public:
    virtual ~ChatTemplateRenderer() = default;

    // Render the prompt text exactly as the reference template would.
    virtual Status render(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& opts,
                          std::string* out_rendered) const = 0;

    // Injection-safe, segment-level: control segments (framing specials) emitted as ids; data segments
    // (user/tool/model text) encoded independently with encode_ordinary (allow_special=false); no
    // cross-segment merges. `out_starts_in_reasoning` reports whether the generation prompt leaves the model
    // inside a reasoning block (Qwen4 thinking on: true).
    virtual Status encode_chat(const std::vector<ChatMessage>& messages,
                               const ChatRenderOptions& opts,
                               std::vector<int32_t>* out_ids,
                               bool* out_starts_in_reasoning) const = 0;
};

// Streaming output channels for OpenAI SSE deltas.
enum class DeltaChannel : uint8_t {
    None      = 0, // Control token swallowed (do NOT emit empty SSE chunk!)
    Reasoning = 1, // delta.reasoning_content
    Content   = 2, // delta.content
    ToolCall  = 3, // delta.tool_calls
};

struct ParsedStreamDelta {
    DeltaChannel channel = DeltaChannel::None;
    std::string  text;           // Valid UTF-8 piece (buffers incomplete multi-byte UTF-8 sequences!)
    ToolCallSpec tool_call;      // Populated when channel == ToolCall (complete invocation)
    bool         is_reasoning_token = false;
};

// Streaming state machine splitting family control tokens into SSE delta channels.
// Created once per request at admission (ModelBackend::create_reasoning_parser or the default factory).
class ReasoningStreamParser {
public:
    virtual ~ReasoningStreamParser() = default;

    // Selects the parser for `tokenizer.kind()`. `starts_in_reasoning` is the initial state reported by
    // ChatTemplateRenderer::encode_chat (Qwen4 prompt prefills `<think>`).
    static std::unique_ptr<ReasoningStreamParser> create(const Tokenizer& tokenizer,
                                                         bool starts_in_reasoning = false);

    virtual void reset() = 0;

    // Feed one generated token ID; appends 0 or more complete UTF-8 / tool deltas to `out_deltas`.
    virtual void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) = 0;

    // Flush any pending buffered bytes on stream termination.
    virtual void flush(std::vector<ParsedStreamDelta>* out_deltas) = 0;
};

// JSON-Schema constrained decoding grammar for OpenAI `response_format: {type: "json_schema", ...}`.
class JsonSchemaGrammar {
public:
    virtual ~JsonSchemaGrammar() = default;

    static Status compile(const Tokenizer& tokenizer,
                          std::string_view json_schema,
                          std::unique_ptr<JsonSchemaGrammar>* out);

    // Fill bitset of `ceil(tokenizer.vocab_size_real() / 32)` uint32_t words (1 = allowed, 0 = masked -inf).
    virtual void compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const = 0;

    // Advance grammar state after a token is sampled (only on content channel, NOT inside thinking block!).
    virtual void advance(int32_t token_id) = 0;
    virtual bool is_terminated() const noexcept = 0;
};

} // namespace dynamo

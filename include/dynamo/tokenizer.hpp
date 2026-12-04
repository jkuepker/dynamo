#pragma once

// include/dynamo/tokenizer.hpp — Frozen Step-0 Native Tiktoken, Inkling Chat Template,
// Streaming Reasoning/Tool Parser & JSON-Schema Grammar Contract
//
// Owned by Step-0; implemented by Worker 6 (`src/tokenizer/`).
//
// CRITICAL INKLING-2-MINI TOKENIZER & TEMPLATE INVARIANTS (verified from snapshot b85c3cfa):
//   1. Real vocab is `200,058` ids: `0..199997` BPE + 60 specials `199998..200057`.
//      Ids `200058..201023` are pure padding; NO auto-BOS or auto-EOS is added.
//      `tiktoken/tokenizer.model` lists specials as ordinary ranks — loader MUST split them out!
//   2. `chat_template.jinja` emits NO generation prompt (model emits `<|message_model|>` itself).
//      EOS is ONLY `200006` (`<|content_model_end_sampling|>`); `200010` (`<|end_message|>`) is a block delimiter!
//   3. Effort map: {"none":0.0, "minimal":0.1, "low":0.2, "medium":0.7, "high":0.9, "xhigh":0.99, "max":0.99},
//      default `0.9`. Emitted once before first non-system message as:
//      `<|message_system|><|content_text|>Thinking effort level: <num><|end_message|>`
//      where `0.0` formats as `"0"` and floats preserve exact Python/Jinja repr (NEVER truncate `0.125` -> `"0.12"`!).
//   4. Tool declarations and invocations sort JSON keys with compact separators `( ",", ":" )`.

#include "dynamo/types.hpp"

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
    std::string               role;              // "system" | "user" | "assistant" | "tool"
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

struct ChatRenderOptions {
    // Either named string ("none","minimal","low","medium","high","xhigh","max") or float in [0.0, 0.99].
    std::optional<std::string> reasoning_effort_str;
    std::optional<double>      reasoning_effort_num;
    std::vector<ToolDeclaration> tools;
};

// Native C++20 byte-level BPE tokenizer (`o200k`-style regex + 60 Inkling special tokens).
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Loads from checkpoint directory (`tokenizer.json` and/or `tiktoken/tokenizer.model` + `tokenizer_config.json`).
    static Status load(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out);

    virtual uint32_t vocab_size_real() const noexcept = 0;   // 200058
    virtual int32_t  eos_token_id() const noexcept = 0;      // 200006
    virtual int32_t  pad_token_id() const noexcept = 0;      // 199999

    // Encode text (`allow_special == true` recognizes `<|...|>` control tokens from chat template).
    virtual Status encode(std::string_view text,
                          bool allow_special,
                          std::vector<int32_t>* out_ids) const = 0;

    // Decode full token sequence to UTF-8 string.
    virtual std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const = 0;

    // Decode a single token piece (used for `/v1/completions` `prompt_logprobs.decoded_token` and streaming).
    virtual std::string token_piece(int32_t token_id) const = 0;

    // Exact Inkling `chat_template.jinja` renderer (must match HuggingFace AutoTokenizer 100% token-for-token).
    virtual Status render_chat_template(const std::vector<ChatMessage>& messages,
                                        const ChatRenderOptions& opts,
                                        std::string* out_rendered) const = 0;
};

// Streaming state machine splitting Inkling's control tokens into OpenAI SSE delta channels.
enum class DeltaChannel : uint8_t {
    None      = 0, // Control token swallowed (do NOT emit empty SSE chunk!)
    Reasoning = 1, // delta.reasoning_content (`<|content_thinking|>...<|end_message|>`)
    Content   = 2, // delta.content (`<|content_text|>...<|end_message|>`)
    ToolCall  = 3, // delta.tool_calls (`<|content_invoke_tool_json|>...<|end_message|>`)
};

struct ParsedStreamDelta {
    DeltaChannel channel = DeltaChannel::None;
    std::string  text;           // Valid UTF-8 piece (buffers incomplete multi-byte UTF-8 sequences!)
    ToolCallSpec tool_call;      // Populated when channel == ToolCall (complete JSON invocation)
    bool         is_reasoning_token = false;
};

class ReasoningStreamParser {
public:
    virtual ~ReasoningStreamParser() = default;

    static std::unique_ptr<ReasoningStreamParser> create(const Tokenizer& tokenizer);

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

    // Fill bitset of length `ceil(kVocabSizeReal / 32)` uint32_t words (1 = allowed, 0 = masked -inf).
    virtual void compute_allowed_mask(uint32_t* out_bitset, size_t num_words) const = 0;

    // Advance grammar state after a token is sampled (only on content channel, NOT inside thinking block!).
    virtual void advance(int32_t token_id) = 0;
    virtual bool is_terminated() const noexcept = 0;
};

} // namespace dynamo

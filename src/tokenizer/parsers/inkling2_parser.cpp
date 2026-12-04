// src/tokenizer/reasoning_parser.cpp — Streaming Inkling-2-Mini Reasoning & Tool Call Parser
//
// Matches `tokenizer_config.json` `response_template`:
//   - Strips control tokens cleanly (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
//     `<|content_tool_error|>`, `<|content_invoke_tool_text|>`, `<|content_invoke_tool_json|>`,
//     `<|end_message|>`, `<|content_model_end_sampling|>`, EOS 200006, and all other specials 199998..200057).
//   - Buffers incomplete multi-byte UTF-8 sequences across BPE token boundaries and emits only valid UTF-8.
//   - Routes blocks to DeltaChannel::Reasoning, DeltaChannel::Content, and DeltaChannel::ToolCall.
//   - Accurately flags `is_reasoning_token` on every generated token inside thinking blocks.

#include "dynamo/tokenizer.hpp"
#include "tokenizer_internal.hpp"

#include <simdjson.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dynamo {
namespace {

constexpr int32_t kFirstSpecialId = 199998;

// Determine expected byte length of a UTF-8 leading byte (0 if invalid leading byte).
inline size_t utf8_expected_len(uint8_t b0) noexcept {
    if (b0 < 0x80u) return 1;
    if (b0 >= 0xC2u && b0 <= 0xDFu) return 2;
    if (b0 >= 0xE0u && b0 <= 0xEFu) return 3;
    if (b0 >= 0xF0u && b0 <= 0xF4u) return 4;
    return 0;
}

// Validate a 2..4 byte UTF-8 sequence starting at `p` (assuming `avail >= expected_len`).
inline bool utf8_valid_seq(const uint8_t* p, size_t len) noexcept {
    if (len == 1) return p[0] < 0x80u;
    if (len == 2) {
        return (p[0] >= 0xC2u && p[0] <= 0xDFu) && ((p[1] & 0xC0u) == 0x80u);
    }
    if (len == 3) {
        if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return false;
        if (p[0] == 0xE0u && p[1] < 0xA0u) return false; // overlong
        if (p[0] == 0xEDu && p[1] >= 0xA0u) return false; // surrogate
        return true;
    }
    if (len == 4) {
        if ((p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u || (p[3] & 0xC0u) != 0x80u) return false;
        if (p[0] == 0xF0u && p[1] < 0x90u) return false; // overlong
        if (p[0] == 0xF4u && p[1] > 0x8Fu) return false; // > U+10FFFF
        return true;
    }
    return false;
}

// Check whether `avail` bytes (`1 <= avail < expected`) can still be a valid prefix of a UTF-8 sequence.
inline bool utf8_valid_prefix(const uint8_t* p, size_t avail, size_t expected) noexcept {
    if (avail == 0 || avail >= expected) return false;
    if (avail >= 2) {
        if ((p[1] & 0xC0u) != 0x80u) return false;
        if (expected == 3) {
            if (p[0] == 0xE0u && p[1] < 0xA0u) return false;
            if (p[0] == 0xEDu && p[1] >= 0xA0u) return false;
        } else if (expected == 4) {
            if (p[0] == 0xF0u && p[1] < 0x90u) return false;
            if (p[0] == 0xF4u && p[1] > 0x8Fu) return false;
        }
    }
    if (avail >= 3 && (p[2] & 0xC0u) != 0x80u) return false;
    return true;
}

// Extract maximal emit-ready UTF-8 string from `buf`, leaving only an incomplete valid UTF-8 tail
// in `buf` (unless `final_flush == true`, in which case invalid trailing bytes become U+FFFD).
std::string drain_utf8_buffer(std::string* buf, bool final_flush) {
    std::string out;
    if (buf->empty()) return out;
    out.reserve(buf->size());

    const uint8_t* data = reinterpret_cast<const uint8_t*>(buf->data());
    const size_t n = buf->size();
    size_t i = 0;

    while (i < n) {
        const uint8_t b0 = data[i];
        size_t exp = utf8_expected_len(b0);
        if (exp == 0) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (exp == 1) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        const size_t avail = n - i;
        if (avail < exp) {
            if (!final_flush && utf8_valid_prefix(data + i, avail, exp)) {
                break; // Keep valid incomplete UTF-8 suffix in buffer for next token.
            }
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (utf8_valid_seq(data + i, exp)) {
            out.append(buf->data() + i, exp);
            i += exp;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }

    if (i == n) {
        buf->clear();
    } else if (i > 0) {
        buf->erase(0, i);
    }
    return out;
}

class InklingReasoningStreamParser final : public ReasoningStreamParser {
public:
    explicit InklingReasoningStreamParser(const Tokenizer& tokenizer)
        : tokenizer_(tokenizer),
          fast_view_(dynamic_cast<const detail::VocabFastView*>(&tokenizer)) {}

    void reset() override {
        state_ = State::Idle;
        utf8_buf_.clear();
        header_buf_.clear();
        pending_tool_name_.clear();
        tool_json_buf_.clear();
        tool_call_seq_ = 0;
    }

    void feed(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;

        // 1. Handle Inkling control/special tokens directly by ID.
        if (is_control_or_special(token_id)) {
            handle_control_token(token_id, out_deltas);
            return;
        }

        // 2. Ordinary BPE token bytes.
        std::string owned_piece;
        std::string_view piece;
        if (fast_view_) {
            piece = fast_view_->raw_token_bytes(token_id);
        } else {
            owned_piece = tokenizer_.token_piece(token_id);
            piece = owned_piece;
        }

        switch (state_) {
            case State::InHeader: {
                // Author / tool name between `<|message_model|>` and `<|content_*|>`.
                if (header_buf_.size() < 256) {
                    header_buf_.append(piece);
                }
                // Swallowed; do not emit content or reasoning delta.
                return;
            }
            case State::InThinking: {
                utf8_buf_.append(piece);
                std::string text = drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false);
                ParsedStreamDelta d;
                d.is_reasoning_token = true;
                if (!text.empty()) {
                    d.channel = DeltaChannel::Reasoning;
                    d.text = std::move(text);
                } else {
                    // Still record reasoning token count even when waiting for rest of multi-byte UTF-8!
                    d.channel = DeltaChannel::None;
                }
                out_deltas->push_back(std::move(d));
                return;
            }
            case State::Idle:
            case State::InContent: {
                // If model emitted ordinary text without an explicit opener, safely stream as Content.
                if (state_ == State::Idle) {
                    state_ = State::InContent;
                }
                utf8_buf_.append(piece);
                std::string text = drain_utf8_buffer(&utf8_buf_, /*final_flush=*/false);
                if (!text.empty()) {
                    ParsedStreamDelta d;
                    d.channel = DeltaChannel::Content;
                    d.text = std::move(text);
                    d.is_reasoning_token = false;
                    out_deltas->push_back(std::move(d));
                }
                return;
            }
            case State::InToolJson: {
                tool_json_buf_.append(piece);
                return;
            }
        }
    }

    void flush(std::vector<ParsedStreamDelta>* out_deltas) override {
        if (!out_deltas) return;
        close_active_block(out_deltas);
        state_ = State::Idle;
        header_buf_.clear();
    }

private:
    enum class State : uint8_t {
        Idle,
        InHeader,
        InThinking,
        InContent,
        InToolJson,
    };

    bool is_control_or_special(int32_t token_id) const noexcept {
        if (token_id == tokenizer_.eos_token_id() || token_id == tokenizer_.pad_token_id()) {
            return true;
        }
        return token_id >= kFirstSpecialId;
    }

    void close_active_block(std::vector<ParsedStreamDelta>* out_deltas) {
        if (state_ == State::InThinking) {
            std::string rem = drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true);
            if (!rem.empty()) {
                ParsedStreamDelta d;
                d.channel = DeltaChannel::Reasoning;
                d.text = std::move(rem);
                d.is_reasoning_token = false; // token already counted on feed()
                out_deltas->push_back(std::move(d));
            }
        } else if (state_ == State::InContent) {
            std::string rem = drain_utf8_buffer(&utf8_buf_, /*final_flush=*/true);
            if (!rem.empty()) {
                ParsedStreamDelta d;
                d.channel = DeltaChannel::Content;
                d.text = std::move(rem);
                d.is_reasoning_token = false;
                out_deltas->push_back(std::move(d));
            }
        } else if (state_ == State::InToolJson) {
            emit_tool_call(out_deltas);
        }
        utf8_buf_.clear();
        tool_json_buf_.clear();
        pending_tool_name_.clear();
    }

    void emit_tool_call(std::vector<ParsedStreamDelta>* out_deltas) {
        if (tool_json_buf_.empty() && pending_tool_name_.empty()) {
            return;
        }
        std::string name = pending_tool_name_;
        std::string args_json = "{}";
        bool parsed_ok = false;

        if (!tool_json_buf_.empty()) {
            thread_local simdjson::dom::parser parser;
            simdjson::padded_string padded(tool_json_buf_.data(), tool_json_buf_.size());
            simdjson::dom::element root;
            if (parser.parse(padded).get(root) == simdjson::SUCCESS) {
                simdjson::dom::object obj;
                if (root.get_object().get(obj) == simdjson::SUCCESS) {
                    std::string_view nsv;
                    if (obj["name"].get_string().get(nsv) == simdjson::SUCCESS && !nsv.empty()) {
                        name = std::string(nsv);
                    }
                    simdjson::dom::element args_el;
                    bool has_args = (obj["args"].get(args_el) == simdjson::SUCCESS);
                    if (!has_args) {
                        has_args = (obj["arguments"].get(args_el) == simdjson::SUCCESS);
                    }
                    if (has_args) {
                        std::string_view asv;
                        if (args_el.get_string().get(asv) == simdjson::SUCCESS) {
                            args_json = std::string(asv);
                        } else {
                            std::string raw_args = simdjson::minify(args_el);
                            std::string canon;
                            if (detail::canonicalize_json(raw_args, /*sort_keys_recursive=*/false, &canon).ok()) {
                                args_json = std::move(canon);
                            } else {
                                args_json = std::move(raw_args);
                            }
                        }
                    }
                    parsed_ok = !name.empty();
                }
            }
        }

        if (parsed_ok || !name.empty()) {
            ParsedStreamDelta d;
            d.channel = DeltaChannel::ToolCall;
            d.tool_call.id = "call_" + std::to_string(tool_call_seq_++);
            d.tool_call.name = std::move(name);
            d.tool_call.arguments_json = parsed_ok ? std::move(args_json)
                                                   : detail::sanitize_utf8(tool_json_buf_);
            d.is_reasoning_token = false;
            out_deltas->push_back(std::move(d));
        } else if (!tool_json_buf_.empty()) {
            // Fallback: malformed JSON with no tool name -> emit as sanitized Content so nothing is lost.
            ParsedStreamDelta d;
            d.channel = DeltaChannel::Content;
            d.text = detail::sanitize_utf8(tool_json_buf_);
            d.is_reasoning_token = false;
            out_deltas->push_back(std::move(d));
        }
    }

    void handle_control_token(int32_t token_id, std::vector<ParsedStreamDelta>* out_deltas) {
        if (token_id == kTokMsgModel || token_id == kTokMsgUser ||
            token_id == kTokMsgSystem || token_id == kTokMsgTool) {
            close_active_block(out_deltas);
            header_buf_.clear();
            state_ = State::InHeader;
            return;
        }
        if (token_id == kTokContentThinking) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            header_buf_.clear();
            state_ = State::InThinking;
            return;
        }
        if (token_id == kTokContentText ||
            token_id == kTokContentToolError ||
            token_id == kTokInvokeToolText) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            header_buf_.clear();
            state_ = State::InContent;
            return;
        }
        if (token_id == kTokInvokeToolJson) {
            if (state_ != State::InHeader) {
                close_active_block(out_deltas);
            }
            pending_tool_name_ = detail::sanitize_utf8(header_buf_);
            header_buf_.clear();
            tool_json_buf_.clear();
            state_ = State::InToolJson;
            return;
        }
        if (token_id == kTokEndMessage || token_id == kTokEos ||
            token_id == tokenizer_.eos_token_id()) {
            close_active_block(out_deltas);
            header_buf_.clear();
            state_ = State::Idle;
            return;
        }
        // Any other special/unused control token: silently swallow.
    }

    const Tokenizer&             tokenizer_;
    const detail::VocabFastView* fast_view_ = nullptr;
    State                        state_ = State::Idle;
    std::string                  utf8_buf_;
    std::string                  header_buf_;
    std::string                  pending_tool_name_;
    std::string                  tool_json_buf_;
    uint32_t                     tool_call_seq_ = 0;
};

} // namespace

std::unique_ptr<ReasoningStreamParser> ReasoningStreamParser::create(const Tokenizer& tokenizer) {
    return std::make_unique<InklingReasoningStreamParser>(tokenizer);
}

} // namespace dynamo

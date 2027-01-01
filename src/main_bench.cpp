// src/main_bench.cpp — `dynamo-bench` CLI for info, speed sweeps, paired ABBA A/Bs,
// KL21 golden logit dumps, SSD prefix cache microbenchmarks & G0 smoke verification.

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/tokenizer.hpp"
#include "dynamo/types.hpp"
#include "format/fitq_container.hpp"   // family-agnostic FITQ container
#include "kernels/fitq_kernels.hpp"    // family-agnostic shared FITQ/WHT/NAX kernels (nax-probe mode)
// The ONE family header here: `--mode nd16-rollout-dump` is a Qwen4 NAX-Draft-16 training-data tool
// (Qwen4Engine::dump_nd16_rollout, reached through family() == Qwen4 + static_cast; no RTTI, no Metal types).
#include "models/qwen4/qwen4_graph.hpp"
#include "server/cli_parse.hpp"
#include "bench_metrics.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Bench-local mirrors of Inkling2 bundle wire values (dynamo-bench never includes family headers;
// values are the frozen `.dynamo` v1 header encodings, family-scoped via BundleInfo::family).
namespace bench_wire {
constexpr int32_t  kTokMsgUser          = 200000; // Inkling2 <|message_user|>
constexpr int32_t  kTokContentText      = 200004; // Inkling2 <|content_text|>
constexpr uint32_t kFlagHasHeadScreen   = 1u << 2;
constexpr uint32_t kFlagHasDSpark       = 1u << 3;
constexpr uint32_t kFlagHasFoldedMarkov = 1u << 4;
constexpr uint32_t kFlagLagMajorSConv   = 1u << 11;
constexpr uint32_t kFlagQw4DynamoQ      = 1u << 4;
constexpr uint32_t kMaxDraftK           = dynamo::kMaxTokensPerStep - 1u; // == Inkling2 kDsparkMaxDraft (7)
} // namespace bench_wire

const char* weight_tier_name(dynamo::ModelFamily f, uint8_t t) {
    if (f == dynamo::ModelFamily::Qwen4) {
        switch (t) {
            case 0: return "fp8";
            case 1: return "fitq";
            case 2: return "dynamoq";
            default: break;
        }
        return "unknown";
    }
    if (f == dynamo::ModelFamily::MuseGlimmer) {
        switch (t) {
            case 0: return "nvfp4";
            case 1: return "nvfp4";  // pack_muse_glimmer.py WEIGHT_TIER_NVFP4 = 1
            default: break;
        }
        return "unknown";
    }
    if (f == dynamo::ModelFamily::NemoChonk) {
        switch (t) {
            case 0: return "bf16+mxfp4";
            case 1: return "fp8+mxfp4";
            default: break;
        }
        return "unknown";
    }
    switch (t) {
        case 0: return "native";
        case 1: return "p12";
        case 2: return "fp8_attn";
        case 3: return "turbo";
        case 4: return "exl3";
        default: break;
    }
    return "unknown";
}

const char* draft_tier_name(uint8_t t) {
    switch (t) {
        case 0: return "bf16";
        case 1: return "fp8";
        case 2: return "nvfp4_sidecar";
        default: break;
    }
    return "unknown";
}

constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= (limit - offset);
}

const char* family_name(dynamo::ModelFamily f) {
    switch (f) {
        case dynamo::ModelFamily::Inkling2:    return "inkling2";
        case dynamo::ModelFamily::Qwen4:       return "qwen4";
        case dynamo::ModelFamily::MuseGlimmer: return "muse_glimmer";
        case dynamo::ModelFamily::NemoChonk:   return "nemochonk";
        case dynamo::ModelFamily::Unknown:     return "unknown";
    }
    return "unknown";
}

dynamo::KVDtype parse_kv_dtype(const std::string& s) {
    if (s == "bf16") return dynamo::KVDtype::BF16;
    if (s == "q8" || s == "q8_b32") return dynamo::KVDtype::Q8_B32;
    if (s == "wht_q8" || s == "wht-q8" || s == "wht_kq8b16_vq8b32") return dynamo::KVDtype::WHT_KQ8B16_VQ8B32;
    if (s == "wht_q4" || s == "wht-q4" || s == "wht_q8_q4" || s == "wht-q8-q4" ||
        s == "wht128" || s == "wht-128" || s == "wht_kq8b16_vq4b32") {
        return dynamo::KVDtype::WHT_KQ8B16_VQ4B32;
    }
    throw std::invalid_argument("Unknown --kv-dtype: " + s);
}

dynamo::SpecMode parse_spec_mode(const std::string& s,
                                 bool* out_is_dflash = nullptr,
                                 int* out_dflash_tree = nullptr) {
    if (out_is_dflash) *out_is_dflash = false;
    if (s == "off" || s == "none") return dynamo::SpecMode::Off;
    if (s == "suffix" || s == "suffix-only") return dynamo::SpecMode::SuffixOnly;
    if (s == "dspark") return dynamo::SpecMode::DSpark;
    if (s == "cascade") return dynamo::SpecMode::Cascade;
    if (s == "mtp") return dynamo::SpecMode::Mtp;
    // Qwen4 (P6b) modes — names match `spec_mode_name` (main_serve.cpp) / spec §2.5.
    if (s == "dflash2") return dynamo::SpecMode::DFlash2;
    if (s == "suffix+dflash2") return dynamo::SpecMode::SuffixDFlash2;
    if (s == "suffix+mtp") return dynamo::SpecMode::SuffixMtp;
    if (s == "nax-draft-16") return dynamo::SpecMode::NaxDraft16;
    if (s == "solospec") return dynamo::SpecMode::SoloSpec;
    // Legacy Inkling2 DFlash (Cascade + DYNAMO_DFLASH_MODE env). `dflash2` itself is now the Qwen4 SpecMode above.
    if (s == "dflash" || s == "dflash-cascade") {
        if (out_is_dflash) *out_is_dflash = true;
        return dynamo::SpecMode::Cascade;
    }
    if (s == "dflash-tree" || s == "dflash2-tree" || s == "tree") {
        if (out_is_dflash) *out_is_dflash = true;
        if (out_dflash_tree) *out_dflash_tree = 1;
        return dynamo::SpecMode::Cascade;
    }
    if (s == "dflash-chain" || s == "dflash2-chain") {
        if (out_is_dflash) *out_is_dflash = true;
        if (out_dflash_tree) *out_dflash_tree = 0;
        return dynamo::SpecMode::Cascade;
    }
    throw std::invalid_argument("Unknown --spec: " + s);
}

uint8_t parse_draft_tier(const std::string& s) {
    if (s == "bf16") return 0u;          // Inkling2 DraftWeightTier::BF16
    if (s == "fp8") return 1u;           // Inkling2 DraftWeightTier::FP8
    if (s == "nvfp4_sidecar") return 2u; // Inkling2 DraftWeightTier::NVFP4_Sidecar
    throw std::invalid_argument("Unknown --draft-tier: " + s);
}

// Strict CLI value parsing: any malformed value throws, and main() reports it and exits non-zero.
[[noreturn]] void bad_value(const char* flag, const std::string& v, const char* expected) {
    throw std::invalid_argument(std::string("Invalid value for ") + flag + ": '" + v + "' (expected " + expected + ")");
}

uint32_t cli_u32(const char* flag, const std::string& v) {
    uint32_t out = 0;
    if (!dynamo::cli::parse_u32(v, &out)) bad_value(flag, v, "an unsigned 32-bit integer");
    return out;
}

uint64_t cli_u64(const char* flag, const std::string& v) {
    uint64_t out = 0;
    if (!dynamo::cli::parse_u64(v, &out)) bad_value(flag, v, "an unsigned 64-bit integer");
    return out;
}

float cli_f32(const char* flag, const std::string& v) {
    float out = 0.0f;
    if (!dynamo::cli::parse_f32(v, &out)) bad_value(flag, v, "a finite decimal number");
    return out;
}

uint64_t cli_gib_bytes(const char* flag, const std::string& v) {
    uint64_t out = 0;
    if (!dynamo::cli::parse_gib_f64_to_bytes(v, &out)) bad_value(flag, v, "a non-negative GiB count below 2^34");
    return out;
}

std::vector<uint32_t> cli_u32_list(const char* flag, const std::string& v) {
    std::vector<uint32_t> out;
    if (!dynamo::cli::parse_u32_list(v, &out)) bad_value(flag, v, "comma-separated unsigned integers, no spaces");
    return out;
}

std::vector<int32_t> cli_i32_list(const char* flag, const std::string& v) {
    std::vector<int32_t> out;
    if (!dynamo::cli::parse_i32_list(v, &out)) bad_value(flag, v, "comma-separated 32-bit integers, no spaces");
    return out;
}

// ---- Minimal single-line JSON scanner for `--prompts-file` JSONL (string escapes incl. \uXXXX + surrogate pairs). ----
void json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

void json_append_utf8(std::string* out, uint32_t cp) {
    if (cp < 0x80u) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_read_hex4(const std::string& s, size_t i, uint32_t* out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4; ++k) {
        const char c = s[i + k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
        else return false;
    }
    *out = v;
    return true;
}

// `i` must point at the opening quote; on success `i` is one past the closing quote.
bool json_parse_string(const std::string& s, size_t& i, std::string* out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out->clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c != '\\') {
            out->push_back(c);
            continue;
        }
        if (i >= s.size()) return false;
        const char e = s[i++];
        switch (e) {
            case '"': out->push_back('"'); break;
            case '\\': out->push_back('\\'); break;
            case '/': out->push_back('/'); break;
            case 'b': out->push_back('\b'); break;
            case 'f': out->push_back('\f'); break;
            case 'n': out->push_back('\n'); break;
            case 'r': out->push_back('\r'); break;
            case 't': out->push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_read_hex4(s, i, &cp)) return false;
                i += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    uint32_t lo = 0;
                    if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u' && json_read_hex4(s, i + 2, &lo) &&
                        lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        i += 6;
                    } else {
                        cp = 0xFFFDu;  // lone high surrogate
                    }
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    cp = 0xFFFDu;      // lone low surrogate
                }
                json_append_utf8(out, cp);
                break;
            }
            default: return false;
        }
    }
    return false;  // unterminated
}

bool json_skip_value(const std::string& s, size_t& i, int depth = 0) {
    if (depth > 64) return false;
    json_skip_ws(s, i);
    if (i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') {
        std::string tmp;
        return json_parse_string(s, i, &tmp);
    }
    if (c == '{' || c == '[') {
        const char close = (c == '{') ? '}' : ']';
        ++i;
        json_skip_ws(s, i);
        if (i < s.size() && s[i] == close) { ++i; return true; }
        while (i < s.size()) {
            if (c == '{') {
                std::string key;
                json_skip_ws(s, i);
                if (!json_parse_string(s, i, &key)) return false;
                json_skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
            }
            if (!json_skip_value(s, i, depth + 1)) return false;
            json_skip_ws(s, i);
            if (i >= s.size()) return false;
            if (s[i] == ',') { ++i; continue; }
            if (s[i] == close) { ++i; return true; }
            return false;
        }
        return false;
    }
    // number / true / false / null
    const size_t b = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\t' &&
           s[i] != '\r' && s[i] != '\n') ++i;
    return i > b;
}

bool json_parse_int_array(const std::string& s, size_t& i, std::vector<int32_t>* out) {
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    out->clear();
    json_skip_ws(s, i);
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (i < s.size()) {
        json_skip_ws(s, i);
        const size_t b = i;
        while (i < s.size() && (s[i] == '-' || (s[i] >= '0' && s[i] <= '9'))) ++i;
        if (i == b) return false;
        int32_t id = 0;
        if (!dynamo::cli::parse_i32(std::string_view(s).substr(b, i - b), &id)) return false;
        out->push_back(id);
        json_skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == ',') { ++i; continue; }
        if (s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

// One batch-prompt record: either pre-tokenized ids or text that still needs the tokenizer.
struct BatchPrompt {
    bool has_tokens = false;
    std::vector<int32_t> tokens;
    std::string text;
};

// Parses one JSON object line: "tokens"/"prompt_tokens" (int array) wins over "prompt"/"text" (string).
bool parse_prompt_json_line(const std::string& line, BatchPrompt* out) {
    size_t i = 0;
    json_skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    bool have_text = false;
    json_skip_ws(line, i);
    if (i < line.size() && line[i] == '}') return false;
    while (i < line.size()) {
        std::string key;
        json_skip_ws(line, i);
        if (!json_parse_string(line, i, &key)) return false;
        json_skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') return false;
        ++i;
        json_skip_ws(line, i);
        if ((key == "tokens" || key == "prompt_tokens") && i < line.size() && line[i] == '[') {
            if (!json_parse_int_array(line, i, &out->tokens)) return false;
            out->has_tokens = true;
        } else if ((key == "prompt" || key == "text") && i < line.size() && line[i] == '"') {
            std::string v;
            if (!json_parse_string(line, i, &v)) return false;
            if (key == "prompt" || !have_text) out->text = std::move(v);  // "prompt" takes precedence over "text"
            have_text = true;
        } else {
            if (!json_skip_value(line, i)) return false;
        }
        json_skip_ws(line, i);
        if (i >= line.size()) return false;
        if (line[i] == ',') { ++i; continue; }
        return line[i] == '}' && (out->has_tokens || have_text);
    }
    return false;
}

// `--prompt-tokens-file` line: JSON int array, or whitespace/comma separated ids.
bool parse_token_line(const std::string& line, std::vector<int32_t>* out) {
    size_t i = 0;
    json_skip_ws(line, i);
    if (i < line.size() && line[i] == '[') return json_parse_int_array(line, i, out);
    out->clear();
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == ',' || line[i] == '\r')) ++i;
        if (i >= line.size()) break;
        const size_t b = i;
        if (line[i] == '-') ++i;
        while (i < line.size() && line[i] >= '0' && line[i] <= '9') ++i;
        if (i == b || (i == b + 1 && line[b] == '-')) return false;
        int32_t id = 0;
        if (!dynamo::cli::parse_i32(std::string_view(line).substr(b, i - b), &id)) return false;
        out->push_back(id);
    }
    return !out->empty();
}

std::vector<int32_t> make_synthetic_prompt(uint32_t n_tokens, uint64_t seed) {
    std::vector<int32_t> ids;
    ids.reserve(n_tokens);
    ids.push_back(bench_wire::kTokMsgUser);
    ids.push_back(bench_wire::kTokContentText);
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (uint32_t i = 2; i < n_tokens; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t tok = static_cast<int32_t>(100 + ((x >> 32) % 50000ULL));
        ids.push_back(tok);
    }
    return ids;
}

// Minimal pure-C++20 `.safetensors` reader extracting `ids_0`, `ids_1`, ... (I32) from golden bundles.
std::vector<std::vector<int32_t>> read_golden_prompt_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open golden safetensors: " + path);
    }
    uint64_t hlen = 0;
    in.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
    if (!in || hlen == 0 || hlen > (64ULL << 20)) {
        throw std::runtime_error("Invalid safetensors header length in " + path);
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    in.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!in) {
        throw std::runtime_error("Truncated safetensors header in " + path);
    }
    const uint64_t base = sizeof(hlen) + hlen;
    const uint64_t file_bytes = std::filesystem::file_size(path);

    std::vector<std::vector<int32_t>> prompts;
    for (uint32_t idx = 0;; ++idx) {
        const std::string key = "\"ids_" + std::to_string(idx) + "\"";
        const size_t kpos = hdr.find(key);
        if (kpos == std::string::npos) {
            break;
        }
        const size_t opos = hdr.find("\"data_offsets\"", kpos);
        const size_t br_open = hdr.find('[', opos);
        const size_t comma = hdr.find(',', br_open);
        const size_t br_close = hdr.find(']', comma);
        if (opos == std::string::npos || br_open == std::string::npos ||
            comma == std::string::npos || br_close == std::string::npos) {
            throw std::runtime_error("Malformed data_offsets for " + key);
        }
        // JSON permits whitespace around array elements; parse_u64 does not.
        const auto offset_at = [&hdr, &key](size_t from, size_t to) {
            std::string_view sv = std::string_view(hdr).substr(from, to - from);
            const size_t first = sv.find_first_not_of(" \t\r\n");
            sv = first == std::string_view::npos
                     ? std::string_view{}
                     : sv.substr(first, sv.find_last_not_of(" \t\r\n") - first + 1);
            uint64_t v = 0;
            if (!dynamo::cli::parse_u64(sv, &v)) {
                throw std::runtime_error("Malformed data_offsets for " + key);
            }
            return v;
        };
        const uint64_t a = offset_at(br_open + 1, comma);
        const uint64_t b = offset_at(comma + 1, br_close);
        if (b < a || (b - a) % sizeof(int32_t) != 0 || !range_within(base, b, file_bytes)) {
            throw std::runtime_error("Out-of-range data_offsets for " + key);
        }
        const size_t count = static_cast<size_t>((b - a) / sizeof(int32_t));
        std::vector<int32_t> ids(count);
        in.seekg(static_cast<std::streamoff>(base + a));
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(b - a));
        if (!in) {
            throw std::runtime_error("Truncated tensor payload for " + key);
        }
        prompts.push_back(std::move(ids));
    }
    if (prompts.empty()) {
        throw std::runtime_error("No ids_0.. tensors found in " + path);
    }
    return prompts;
}

struct RunOutcome {
    dynamo::RequestMetrics metrics{};
    Clock::time_point first_tok_tp{};
    Clock::time_point second_tok_tp{};
    Clock::time_point end_tp{};
    bool has_first_tok_tp = false;
    bool has_second_tok_tp = false;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    uint32_t generated_tokens = 0;
    std::vector<int32_t> token_ids;
    dynamo::FinishReason finish = dynamo::FinishReason::None;
    std::string error;
};

struct SpecTelemetry {
    uint32_t spec_proposed = 0;
    uint32_t spec_accepted = 0;
    uint32_t spec_steps = 0;
    double avg_draft_k = 0.0;
    double avg_accept = 0.0;
    double effective_tok_per_step = 1.0;
};

SpecTelemetry compute_spec_telemetry(uint32_t proposed, uint32_t accepted, uint32_t steps) {
    SpecTelemetry st;
    st.spec_proposed = proposed;
    st.spec_accepted = accepted;
    st.spec_steps = steps;
    if (steps > 0) {
        st.avg_draft_k = static_cast<double>(proposed) / static_cast<double>(steps);
        st.avg_accept = static_cast<double>(accepted) / static_cast<double>(steps);
        st.effective_tok_per_step =
            static_cast<double>(accepted + steps) / static_cast<double>(steps);
    }
    return st;
}

RunOutcome run_sync_request(dynamo::Engine& engine,
                            uint64_t req_id,
                            std::vector<int32_t> prompt_tokens,
                            const dynamo::SamplingParams& sampling) {
    dynamo::GenerationRequest req;
    req.request_id = req_id;
    req.prompt_tokens = std::move(prompt_tokens);
    req.sampling = sampling;
    req.stream = true;

    std::promise<RunOutcome> done_promise;
    auto done_future = done_promise.get_future();

    const auto t_start = Clock::now();
    std::atomic<bool> saw_first{false};
    std::atomic<bool> saw_second{false};
    auto ttft_ms = std::make_shared<std::atomic<double>>(0.0);
    auto first_tp_ns = std::make_shared<std::atomic<int64_t>>(0);
    auto second_tp_ns = std::make_shared<std::atomic<int64_t>>(0);
    auto gen_cnt = std::make_shared<std::atomic<uint32_t>>(0);
    auto completed = std::make_shared<std::atomic<bool>>(false);
    auto tok_mu = std::make_shared<std::mutex>();
    auto collected_tokens = std::make_shared<std::vector<int32_t>>();

    const dynamo::Status st = engine.submit(
        std::move(req),
        [&, t_start, ttft_ms, first_tp_ns, second_tp_ns, gen_cnt, completed, tok_mu, collected_tokens](
            const dynamo::TokenStreamEvent& ev) {
            if (!ev.token_ids.empty()) {
                const auto now_tp = Clock::now();
                const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           now_tp.time_since_epoch())
                                           .count();
                const uint32_t prev_cnt = gen_cnt->fetch_add(static_cast<uint32_t>(ev.token_ids.size()));
                bool expected = false;
                if (saw_first.compare_exchange_strong(expected, true)) {
                    const double ms = std::chrono::duration<double, std::milli>(now_tp - t_start).count();
                    first_tp_ns->store(now_ns);
                    ttft_ms->store(ms);
                }
                if (prev_cnt + static_cast<uint32_t>(ev.token_ids.size()) >= 2u) {
                    bool exp2 = false;
                    if (saw_second.compare_exchange_strong(exp2, true)) {
                        second_tp_ns->store(now_ns);
                    }
                }
                std::lock_guard<std::mutex> lk(*tok_mu);
                collected_tokens->insert(collected_tokens->end(), ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != dynamo::FinishReason::None) {
                bool was_done = completed->exchange(true);
                if (!was_done) {
                    const auto end_tp = Clock::now();
                    RunOutcome out;
                    out.metrics = ev.metrics;
                    out.end_tp = end_tp;
                    out.has_first_tok_tp = saw_first.load();
                    out.has_second_tok_tp = saw_second.load();
                    if (out.has_first_tok_tp) {
                        out.first_tok_tp = Clock::time_point(std::chrono::nanoseconds(first_tp_ns->load()));
                    } else {
                        out.first_tok_tp = end_tp;
                    }
                    if (out.has_second_tok_tp) {
                        out.second_tok_tp = Clock::time_point(std::chrono::nanoseconds(second_tp_ns->load()));
                    } else {
                        out.second_tok_tp = out.first_tok_tp;
                    }
                    out.total_ms = std::chrono::duration<double, std::milli>(end_tp - t_start).count();
                    out.ttft_ms = out.has_first_tok_tp ? ttft_ms->load() : out.total_ms;
                    out.generated_tokens = std::max(ev.metrics.completion_tokens, gen_cnt->load());
                    {
                        std::lock_guard<std::mutex> lk(*tok_mu);
                        out.token_ids = *collected_tokens;
                    }
                    const double p_ms = (ev.metrics.prompt_ms > 0.0) ? ev.metrics.prompt_ms : out.ttft_ms;
                    const double d_ms = (ev.metrics.decode_ms > 0.0)
                                            ? ev.metrics.decode_ms
                                            : std::max(0.0, out.total_ms - out.ttft_ms);
                    const uint32_t new_prompt =
                        (ev.metrics.prompt_tokens > ev.metrics.cached_tokens)
                            ? (ev.metrics.prompt_tokens - ev.metrics.cached_tokens)
                            : static_cast<uint32_t>(0);
                    out.prefill_tok_s = (p_ms > 0.0 && new_prompt > 0) ? (1000.0 * new_prompt / p_ms) : 0.0;
                    out.decode_tok_s = (d_ms > 0.0 && out.generated_tokens > 1)
                                           ? (1000.0 * static_cast<double>(out.generated_tokens - 1) / d_ms)
                                           : (out.total_ms > 0.0 && out.generated_tokens > 0
                                                  ? 1000.0 * out.generated_tokens / out.total_ms
                                                  : 0.0);
                    out.finish = ev.finish_reason;
                    out.error = ev.error_message;
                    done_promise.set_value(std::move(out));
                }
            }
        });

    if (!st.ok()) {
        RunOutcome fail;
        fail.finish = dynamo::FinishReason::Error;
        fail.error = st.message;
        return fail;
    }
    return done_future.get();
}

int run_info_mode(const std::string& model_path) {
    if (!std::filesystem::exists(model_path)) {
        std::cerr << "Model file not found: " << model_path << "\n";
        return 2;
    }
    const uint64_t fsize = std::filesystem::file_size(model_path);
    std::ifstream in(model_path, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open " << model_path << "\n";
        return 2;
    }
    dynamo::DynamoHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    dynamo::BundleInfo binfo;
    if (!in || !dynamo::decode_bundle_header(hdr, &binfo).ok()) {
        std::cerr << "Invalid .dynamo header in " << model_path << "\n";
        return 3;
    }
    if (hdr.total_file_bytes != fsize) {
        std::cerr << "Size mismatch: header=" << hdr.total_file_bytes << " actual=" << fsize << "\n";
        return 3;
    }

    std::vector<dynamo::DynamoTensorDesc> descs(hdr.num_tensors);
    in.seekg(static_cast<std::streamoff>(hdr.table_offset));
    in.read(reinterpret_cast<char*>(descs.data()),
            static_cast<std::streamsize>(hdr.num_tensors * sizeof(dynamo::DynamoTensorDesc)));
    if (!in) {
        std::cerr << "Failed reading tensor descriptor table\n";
        return 3;
    }

    uint64_t aligned_ok = 0;
    for (const auto& d : descs) {
        const bool is_unwired = (binfo.format_version >= dynamo::kDynamoFormatVersionV2) &&
                                ((d.tensor_flags & dynamo::kTensorUnwired) != 0);
        const uint64_t slab_offset = is_unwired ? hdr.unwired_data_offset : hdr.data_offset;
        const uint64_t slab_bytes  = is_unwired ? hdr.unwired_data_bytes  : hdr.data_bytes;
        if ((d.data_offset % dynamo::kDynamoTensorAlign) != 0 ||
            !range_within(d.data_offset, d.byte_length, slab_bytes) ||
            !range_within(slab_offset + d.data_offset, d.byte_length, fsize)) {
            std::cerr << "Invalid tensor offset/bounds: " << d.name << "\n";
            return 3;
        }
        if (d.aux_bytes > 0 && ((d.aux_offset % dynamo::kDynamoTensorAlign) != 0 ||
                                !range_within(d.aux_offset, d.aux_bytes, slab_bytes) ||
                                !range_within(slab_offset + d.aux_offset, d.aux_bytes, fsize))) {
            std::cerr << "Invalid aux offset/bounds: " << d.name << "\n";
            return 3;
        }
        ++aligned_ok;
    }

    const uint32_t h_d = hdr.dims.hidden_size;
    const uint32_t h_l = hdr.dims.num_layers;
    const uint32_t h_p = hdr.dims.num_passes;
    const uint32_t h_e = hdr.dims.num_experts;
    const uint32_t h_k = hdr.dims.top_k_experts;
    const uint32_t h_v = hdr.dims.vocab_size_real;
    std::cout << "DYNAMO INFO PASS\n"
              << "  file:         " << model_path << " (" << (static_cast<double>(fsize) / 1e9) << " GB)\n"
              << "  weight_tier:  " << weight_tier_name(binfo.family, hdr.weight_tier) << "\n"
              << "  draft_tier:   " << draft_tier_name(hdr.draft_tier) << "\n"
              << "  tensors:      " << aligned_ok << " / " << hdr.num_tensors << " aligned\n"
              << "  flags:        0x" << std::hex << hdr.flags << std::dec;
    if (binfo.family == dynamo::ModelFamily::Qwen4) {
        std::cout << " [dynamoq=" << ((hdr.flags & bench_wire::kFlagQw4DynamoQ) ? 1 : 0) << "]\n";
    } else {
        std::cout << " [head_screen=" << ((hdr.flags & bench_wire::kFlagHasHeadScreen) ? 1 : 0)
                  << " dspark=" << ((hdr.flags & bench_wire::kFlagHasDSpark) ? 1 : 0)
                  << " folded_markov=" << ((hdr.flags & bench_wire::kFlagHasFoldedMarkov) ? 1 : 0)
                  << " lag_major_sconv=" << ((hdr.flags & bench_wire::kFlagLagMajorSConv) ? 1 : 0) << "]\n";
    }
    std::cout << "  dims:         D=" << h_d << " L=" << h_l
              << " passes=" << h_p << " experts=" << h_e
              << " topk=" << h_k << " vocab=" << h_v << "\n"
              << "  family:       " << family_name(binfo.family) << "\n"
              << "  format:       v" << binfo.format_version << "\n"
              << "  wired_bytes:  " << binfo.wired_data_bytes << "\n"
              << "  unwired_bytes: " << binfo.unwired_data_bytes << "\n";
    return 0;
}

bool file_is_fitq(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    in.read(magic, sizeof(magic));
    return in.gcount() == 4 && std::memcmp(magic, "FITQ", 4) == 0;
}

const char* fitq_code_name(dynamo::FitqCode c) {
    switch (c) {
        case dynamo::FitqCode::T2: return "t2";
        case dynamo::FitqCode::T2p5: return "t2p5";
        case dynamo::FitqCode::T3: return "t3";
        case dynamo::FitqCode::T3p5: return "t3p5";
        case dynamo::FitqCode::T4: return "t4";
        case dynamo::FitqCode::T5: return "t5";
        case dynamo::FitqCode::T6: return "t6";
        case dynamo::FitqCode::Plain8: return "plain8";
        case dynamo::FitqCode::Int8Row: return "int8row";
        case dynamo::FitqCode::Bf16: return "bf16";
        case dynamo::FitqCode::I64: return "i64";
        case dynamo::FitqCode::SignBits: return "signbits";
        case dynamo::FitqCode::Unknown: break;
    }
    return "unknown";
}

// `--mode info` for FITQ containers: header-only parse + integrity (+ payload checks with --verify-fitq-payload),
// default (role-tag) residency plan, host-only mapping (no Metal device).
int run_info_fitq(const std::string& model_path, bool verify_payload) {
    dynamo::FitqLoadOptions lo{};
    lo.verify_payload = verify_payload;
    lo.wire_weights_on_start = false;
    std::unique_ptr<dynamo::FitqMmap> fm;
    const dynamo::Status st = dynamo::FitqMmap::load(model_path, nullptr, lo, &fm);
    if (!st.ok() || !fm) {
        std::cerr << "Invalid FITQ container " << model_path << ": " << st.message << "\n";
        return 3;
    }
    const dynamo::BundleInfo& bi = fm->info();
    const dynamo::FitqMetaSummary& meta = fm->meta();
    const auto& plan = fm->plan();
    std::map<std::string, uint32_t> by_code;
    for (const auto& t : fm->fitq_tensors()) ++by_code[fitq_code_name(t.code)];
    std::ostringstream codes;
    for (const auto& kv : by_code) codes << (codes.tellp() > 0 ? " " : "") << kv.first << "=" << kv.second;

    std::cout << "DYNAMO INFO PASS\n"
              << "  file:         " << model_path << " (" << (static_cast<double>(bi.total_file_bytes) / 1e9) << " GB)\n"
              << "  container:    " << (bi.container == dynamo::BundleContainer::Fitq ? "fitq" : "dynamo") << "\n"
              << "  format:       fitq v1.0 (format_version=" << bi.format_version << ")\n"
              << "  model_type:   " << (meta.model_type.empty() ? "(none)" : meta.model_type) << "\n"
              << "  family:       " << family_name(bi.family) << " (registry-mapped from model_type)\n"
              << "  drafter:      " << (meta.has_drafter ? "yes" : "no") << (meta.partial ? " (partial)" : "") << "\n"
              << "  verify:       signature+weights_sha256 ok; payload " << (verify_payload ? "VERIFIED" : "not verified (--verify-fitq-payload)") << "\n"
              << "  records:      " << fm->container().records().size() << " (tensors mapped: " << fm->tensors().size()
              << ", skipped: " << fm->skipped_record_count() << ")\n"
              << "  codes:        " << codes.str() << "\n"
              << "  wired:        " << fm->wired_span_count() << " span(s), " << fm->wired_mapped_bytes() << " bytes"
              << " (tensor payload " << plan.wired_part_bytes << " B)\n"
              << "  unwired:      " << fm->unwired_span_count() << " span(s), " << fm->unwired_mapped_bytes() << " bytes"
              << " (tensor payload " << plan.unwired_part_bytes << " B)\n"
              << "  skipped:      " << fm->skipped_record_count() << " tensor(s), " << plan.skip_part_bytes << " bytes ("
              << plan.skip_span_count << " run(s))\n"
              << "  boundary_pinned_bytes: " << fm->boundary_pinned_bytes() << "\n"
              << "  wired_waste_bytes:     " << fm->wired_waste_bytes() << "\n"
              << "  unwired_buffer_count:  " << fm->unwired_buffer_count() << "\n"
              << "  residency_shards:      " << fm->residency_shard_count() << "\n";
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// `--mode nax-probe`: silicon one-hot oracle (port of tests/test_kernels_common.mm::test_nax_probe, spec §1.2 / P3b).
// A = e_{k_m} reads packed B[n, k_m] back through the NAX. LSB-first two's complement must match every output element;
// every alternative decode (MSB-first / offset-binary / sign-magnitude) must mismatch (negative controls).
// ---------------------------------------------------------------------------------------------------------------------
uint64_t probe_splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

struct ProbeCand {
    int order;  // 0: LSB-first; 1: MSB-first
    int sgn;    // 0 two's complement, 1 offset binary, 2 sign-magnitude
};

int64_t probe_decode(const uint8_t* row, uint32_t k, int bits, bool is_signed, ProbeCand c) {
    const uint32_t per = 8u / static_cast<uint32_t>(bits);
    const unsigned byte = row[k / per];
    const int slot = static_cast<int>(k % per);
    const int shift = c.order == 0 ? slot * bits : 8 - bits - slot * bits;
    const int raw = static_cast<int>(byte >> shift) & ((1 << bits) - 1);
    if (!is_signed) return raw;
    const int half = 1 << (bits - 1);
    if (c.sgn == 0) return raw >= half ? raw - (1 << bits) : raw;
    if (c.sgn == 1) return raw - half;
    return (raw & half) ? -(raw & (half - 1)) : (raw & (half - 1));
}

struct ProbeRow {
    std::string name, metallib = "-", pipeline = "-", silicon = "-", oracle = "-", detail;
    enum class Result { Pass, Skip, Fail } result = Result::Fail;
};

int run_nax_probe(const dynamo::EngineConfig& cfg_in) {
    using namespace dynamo;
    std::unique_ptr<MetalDevice> dev;
    Status st = MetalDevice::create(&dev);
    if (!st.ok() || !dev) {
        std::cerr << "nax-probe: no Metal device: " << st.message << "\n";
        return 4;
    }

    // Locate a metallib: explicit --metallib / $DYNAMO_METALLIB_PATH, else <family>.metallib via resolve_metallib_path.
    // The probe kernels live in shaders/common, so they are present in every family library.
    EngineConfig cfg = cfg_in;
    if (cfg.metallib_path.empty()) {
        if (const char* env = std::getenv("DYNAMO_METALLIB_PATH"); env && env[0] != '\0') cfg.metallib_path = env;
    }
    std::string lib;
    std::string lib_err;
    for (const char* name : {"qwen4.metallib", "inkling2.metallib", "muse_glimmer.metallib"}) {
        std::string p;
        const Status rs = resolve_metallib_path(cfg, name, &p);
        if (rs.ok() && std::filesystem::exists(p)) {
            lib = p;
            break;
        }
        lib_err = rs.ok() ? ("missing " + p) : rs.message;
    }
    if (lib.empty()) {
        std::cerr << "nax-probe: cannot locate a metallib (" << lib_err << ")\n";
        return 4;
    }
    st = dev->load_metallib(lib);
    if (!st.ok()) {
        std::cerr << "nax-probe: load_metallib(" << lib << ") failed: " << st.message << "\n";
        return 4;
    }
    std::unique_ptr<MetalCommandStream> stream;
    st = MetalCommandStream::create(*dev, kMaxArgTableSlots, &stream);
    if (!st.ok()) {
        std::cerr << "nax-probe: command stream failed: " << st.message << "\n";
        return 4;
    }
    FitqKernels fk;
    st = fk.init(*dev);
    if (!st.ok()) {
        std::cerr << "nax-probe: FitqKernels::init failed: " << st.message << "\n";
        return 4;
    }

    std::cout << "NAX PROBE\n"
              << "  device:   " << dev->caps().name << " (metal4=" << (dev->caps().supports_metal4 ? "yes" : "no")
              << " nax=" << (dev->caps().supports_nax ? "yes" : "no") << ")\n"
              << "  metallib: " << lib << "\n";

    struct Fam {
        FitqProbeFamily fam;
        const char*     name;
        int             bits;
        bool            is_signed;
        bool            int_a;
    };
    const Fam fams[] = {{FitqProbeFamily::BfI8, "bf x int8", 8, true, false},
                        {FitqProbeFamily::BfU8, "bf x uint8", 8, false, false},
                        {FitqProbeFamily::BfI4, "bf x int4b", 4, true, false},
                        {FitqProbeFamily::BfU4, "bf x uint4b", 4, false, false},
                        {FitqProbeFamily::I8I8, "i8 x int8", 8, true, true},
                        {FitqProbeFamily::I8I4, "i8 x int4b", 4, true, true},
                        {FitqProbeFamily::BfI2, "bf x int2b", 2, true, false},
                        {FitqProbeFamily::BfU2, "bf x uint2b", 2, false, false},
                        {FitqProbeFamily::I8I2, "i8 x int2b", 2, true, true}};

    constexpr uint32_t PM = 128, PN = 64, PK = 512;
    auto alloc = [&](uint64_t bytes, MetalBuffer* out) -> bool {
        const Status as = dev->alloc_shared(std::max<uint64_t>(bytes, 16), 256, out);
        if (!as.ok() || out->host_ptr == nullptr) return false;
        std::memset(out->host_ptr, 0, static_cast<size_t>(out->size));
        return true;
    };
    MetalBuffer A, Ai, B, C;
    if (!alloc(uint64_t(PM) * PK * 2, &A) || !alloc(uint64_t(PM) * PK, &Ai) || !alloc(uint64_t(PN) * PK, &B) ||
        !alloc(uint64_t(PM) * PN * 4, &C)) {
        std::cerr << "nax-probe: buffer allocation failed\n";
        return 4;
    }
    std::vector<uint32_t> k0(PM);
    for (uint32_t m = 0; m < PM; ++m) {
        k0[m] = m < 64 ? m : PK - 64 + (m - 64);  // both ends of K (incl. byte-straddling packed offsets)
        const float one = 1.0f;
        uint32_t u = 0;
        std::memcpy(&u, &one, 4);
        static_cast<uint16_t*>(A.host_ptr)[size_t(m) * PK + k0[m]] = static_cast<uint16_t>(u >> 16);
        static_cast<int8_t*>(Ai.host_ptr)[size_t(m) * PK + k0[m]] = 1;
    }

    std::vector<ProbeRow> rows;
    for (const Fam& f : fams) {
        ProbeRow r;
        const FitqKernel kk = static_cast<FitqKernel>(uint32_t(FitqKernel::ProbeBfI8) + uint32_t(f.fam));
        r.name = fitq_kernel_name(kk);
        r.detail = f.name;
        const bool present = fk.has_kernel(kk);
        r.metallib = present ? "present" : "absent";
        if (!present) {
            // 2-bit probes need `-std=metal4.1`; absence is only legal for them.
            r.result = f.bits == 2 ? ProbeRow::Result::Skip : ProbeRow::Result::Fail;
            r.detail += f.bits == 2 ? " (metal4.1-only 2-bit family not in this metallib)" : " (REQUIRED kernel missing)";
            rows.push_back(std::move(r));
            continue;
        }
        MetalPipeline pipe;
        const Status ps = fk.pipeline(kk, &pipe);
        r.pipeline = ps.ok() ? "ok" : "FAIL";
        if (!ps.ok()) {
            r.detail += ": " + ps.message;
            rows.push_back(std::move(r));
            continue;
        }
        if (!dev->caps().supports_nax) {
            r.result = ProbeRow::Result::Skip;
            r.detail += " (device has no NAX)";
            rows.push_back(std::move(r));
            continue;
        }
        const size_t bbytes = size_t(PN) * PK * size_t(f.bits) / 8;
        uint8_t* bb = static_cast<uint8_t*>(B.host_ptr);
        for (size_t i = 0; i < bbytes; ++i) bb[i] = static_cast<uint8_t>(probe_splitmix(0x5EED00ull + uint64_t(f.fam) * 977 + i) >> 17);
        bb[0] = f.bits == 2 ? 0xDF : 0x0D;  // edge bytes: int4 (-3, 0) / int2 (-1,-1,1,-1)
        bb[1] = f.bits == 2 ? 0x80 : 0x70;
        std::memset(C.host_ptr, 0xFF, static_cast<size_t>(C.size));

        Status es = stream->begin_frame();
        if (es.ok()) {
            es = fk.nax_probe(*stream, f.fam, f.int_a ? Ai.view() : A.view(), B.view(), C.view(), PM, PN, PK);
            uint64_t v = 0;
            const Status cs = stream->commit(&v);
            const Status ws = cs.ok() ? stream->wait_event(v) : cs;
            if (es.ok()) es = ws;
        }
        r.silicon = es.ok() ? "ok" : "FAIL";
        if (!es.ok()) {
            r.detail += ": " + es.message;
            rows.push_back(std::move(r));
            continue;
        }

        auto got = [&](uint32_t m, uint32_t n) -> double {
            return f.int_a ? double(static_cast<const int32_t*>(C.host_ptr)[size_t(m) * PN + n])
                           : double(static_cast<const float*>(C.host_ptr)[size_t(m) * PN + n]);
        };
        std::vector<ProbeCand> cands;
        for (int ord = 0; ord < (f.bits < 8 ? 2 : 1); ++ord) {
            for (int sg = 0; sg < (f.is_signed && f.bits < 8 ? 3 : 1); ++sg) cands.push_back({ord, sg});
        }
        std::vector<size_t> mism(cands.size(), 0);
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            for (uint32_t m = 0; m < PM; ++m) {
                for (uint32_t n = 0; n < PN; ++n) {
                    const uint8_t* row = bb + size_t(n) * PK * size_t(f.bits) / 8;
                    const int64_t want = f.bits == 8 ? (f.is_signed ? int64_t(int8_t(row[k0[m]])) : int64_t(row[k0[m]]))
                                                     : probe_decode(row, k0[m], f.bits, f.is_signed, cands[ci]);
                    mism[ci] += got(m, n) != double(want) ? 1u : 0u;
                }
            }
        }
        size_t matching = 0;
        for (size_t ci = 0; ci < cands.size(); ++ci) matching += mism[ci] == 0 ? 1u : 0u;
        size_t ctl_detected = 0;
        for (size_t ci = 1; ci < cands.size(); ++ci) ctl_detected += mism[ci] > 0 ? 1u : 0u;
        const bool ok = mism[0] == 0 && matching == 1;
        r.oracle = ok ? "PASS" : "FAIL";
        r.result = ok ? ProbeRow::Result::Pass : ProbeRow::Result::Fail;
        std::ostringstream d;
        d << f.name << ": LSB-first " << (f.is_signed ? "two's-complement " : "") << "mismatch=" << mism[0] << "/"
          << (PM * PN);
        if (cands.size() > 1) d << ", neg-controls detected " << ctl_detected << "/" << (cands.size() - 1);
        r.detail = d.str();
        rows.push_back(std::move(r));
    }

    size_t w_name = 4;
    for (const auto& r : rows) w_name = std::max(w_name, r.name.size());
    auto line = [&](const std::string& a, const std::string& b, const std::string& c, const std::string& d,
                    const std::string& e, const std::string& f) {
        std::cout << "  " << std::left << std::setw(static_cast<int>(w_name)) << a << "  " << std::setw(8) << b << "  "
                  << std::setw(8) << c << "  " << std::setw(8) << d << "  " << std::setw(7) << e << "  " << f << "\n";
    };
    std::cout << "\n";
    line("PROBE", "METALLIB", "PIPELINE", "SILICON", "ORACLE", "DETAIL");
    size_t n_pass = 0, n_skip = 0, n_fail = 0;
    for (const auto& r : rows) {
        std::string oracle = r.oracle;
        if (r.result == ProbeRow::Result::Skip) oracle = "SKIP";
        line(r.name, r.metallib, r.pipeline, r.silicon, oracle, r.detail);
        switch (r.result) {
            case ProbeRow::Result::Pass: ++n_pass; break;
            case ProbeRow::Result::Skip: ++n_skip; break;
            case ProbeRow::Result::Fail: ++n_fail; break;
        }
    }
    std::cout << "\nNAX PROBE SUMMARY: total=" << rows.size() << " pass=" << n_pass << " skip=" << n_skip
              << " fail=" << n_fail << " -> " << (n_fail == 0 ? "PASS" : "FAIL") << "\n";
    return n_fail == 0 ? 0 : 1;
}

struct BenchCli {
    std::string mode = "speed";
    dynamo::EngineConfig engine_cfg{};
    bool dflash_requested = false;
    bool spec_explicit = false; // --spec / --dflash-tree / --dflash-model given (else the backend's default_spec)
    std::string dflash_model;
    uint32_t dflash_k = 0;
    std::string dflash_prec;
    int dflash_tree = -1; // -1 = auto/env, 0 = chain, 1 = tree
    std::vector<uint32_t> sizes = {128, 1024, 4096, 16384};
    bool sizes_explicit = false;
    bool ram_cache_explicit = false;
    std::vector<uint32_t> concurrency = {1};
    uint32_t gen_tokens = 128;
    uint32_t reps = 3;
    bool abba = false;
    uint32_t cycles = 6;
    uint32_t abba_prompt_tokens = 512;
    bool arm_a_spec = false;
    bool arm_b_spec = true;
    bool arm_a_screen = true;
    bool arm_b_screen = true;
    float arm_a_cut = 0.50f;
    float arm_b_cut = 0.50f;
    float temperature = 0.0f;
    uint64_t seed = 42;
    std::string golden_path;
    std::vector<int32_t> prompt_ids;
    uint32_t top_k = 20;
    bool top_k_explicit = false;
    std::string out_dir;
    uint32_t tap_prompt_len = 256;
    std::string prompts_file;        // tap-dump batch: JSONL / txt text prompts (needs --tokenizer-dir) or token lines
    std::string prompt_tokens_file;  // tap-dump batch: one token-id sequence per line
    uint32_t max_prompt_tokens = 0;  // tap-dump batch: truncate each prompt to this many tokens (0 = no limit)
    uint32_t min_prompt_tokens = 0;  // tap-dump batch: skip prompts shorter than this (0 = 17 so a 16-row block fits)
    uint32_t max_prompt_count = 0;   // gen-dump: stop after this many prompts (0 = all)
    bool skip_existing = false;     // tap-dump batch: keep shards that already have a manifest.json (resume)
    std::string json_out;
    // `--arm-{a,b}-spec <mode>` named SpecMode (applied to engine_cfg.spec.mode; A/B toggles spec on/off only).
    bool arm_mode_set = false;
    dynamo::SpecMode arm_mode = dynamo::SpecMode::Off;
    // `--spec <mode>` as given (for arm-vs-flag conflict detection) and the raw `--spec-k` request (for the clamp note).
    bool spec_flag_set = false;
    dynamo::SpecMode spec_flag_mode = dynamo::SpecMode::Off;
    uint32_t spec_k_requested = 0;
};

void print_usage() {
    std::cout << "Usage: dynamo-bench --model <path.dynamo|path.fitq> [options]\n"
              << "  --mode info|speed|golden-dump|ssd-bench|g0|nax-probe|tap-dump   (default: speed)\n"
              << "      info       header/geometry of a .dynamo or .fitq bundle (no Metal); FITQ shows residency plan\n"
              << "      nax-probe  silicon NAX one-hot oracle for every dyn_nax_probe* kernel (no --model needed;\n"
              << "                 metallib: --metallib | --metallib-dir | $DYNAMO_METALLIB_PATH | $DYNAMO_METALLIB_DIR)\n"
              << "      tap-dump   dump target hidden taps + top-K logits for drafter distillation (--out <dir>)\n"
              << "  --tokenizer-dir <dir>  --metallib <path>  --metallib-dir <dir>  --ssd-cache-dir <dir>\n"
              << "  --kv-dtype bf16|q8|wht_q8|wht_q4\n"
              << "  --spec off|suffix|dspark|cascade|mtp|dflash2|suffix+dflash2|suffix+mtp|nax-draft-16|solospec\n"
              << "         (legacy Inkling2 DFlash aliases: dflash|dflash-cascade|dflash2-tree|dflash2-chain)\n"
              << "  --draft-model <.fitq|safetensors dir|.dynamo>  --mtp-sidecar <path>  --verify-fitq-payload\n"
              << "  --family auto|inkling2|qwen4  --prefault-unwired\n"
              << "  --draft-tier bf16|fp8|nvfp4_sidecar  --cut <f>  --no-adaptive-cut\n"
              << "  --sizes 128,1024,4096,16384  --concurrency 1,4,16  --gen 128  --reps 3  --temp 0.0  --seed 42\n"
              << "  --abba --cycles 6 --abba-prompt 512 --arm-a-spec 0|1|<spec-mode> --arm-b-spec 0|1|<spec-mode>\n"
              << "  --arm-a-screen 0|1 --arm-b-screen 0|1 --arm-a-cut <f> --arm-b-cut <f>\n"
              << "  --golden <top20.safetensors> --prompt-ids 1,2,3 --top-k 20 --out <dir> --prompt-len 256\n"
              << "  tap-dump batch (one engine load, shards <out>/shard_0000, shard_0001, ...):\n"
              << "      --prompts-file <jsonl|txt>   JSONL {\"prompt\"|\"text\": str} or {\"tokens\"|\"prompt_tokens\": [ids]};\n"
              << "                                   non-JSON lines are text prompts (text needs --tokenizer-dir)\n"
              << "      --prompt-tokens-file <path>  one token-id sequence per line (JSON array or space/comma separated)\n"
              << "      --max-prompt-tokens N  --min-prompt-tokens N (default 17)   truncate / skip by length\n"
              << "      --skip-existing              keep shards that already have manifest.json (resume a run)\n"
              << "  --mode gen-dump --prompts-file <jsonl> --out <tokens.jsonl> --gen N --max-prompts N [--tokenizer-dir d]\n"
              << "      greedy generation per chat prompt (cut after the first assistant marker); the token file is\n"
              << "      timing-free so `cmp` of a spec-off vs spec-on run proves 0-bit T=0 parity\n"
              << "  --mode nd16-rollout-dump --spec nax-draft-16 --draft-model <nd16.dynamo> --prompts-file <jsonl|txt>\n"
              << "      --out <dir> --gen N [--tokenizer-dir d] [--max-prompt-tokens N] [--min-prompt-tokens N]\n"
              << "      [--skip-existing]   Qwen4: greedy ND16 rollouts -> <out>/shard_NNNN/ (nd16_rollout_v1, LiteTree\n"
              << "      training data for tools/train/solospec/train_litetree.py; shard index == input line index)\n"
              << "  --int8-qk  --no-macro-fused  --strict-rows-exact  --json-out <file.json>\n";
}

bool parse_bool_arg(const std::string& v) {
    return v == "1" || v == "true" || v == "on" || v == "yes";
}

// `--arm-{a,b}-spec`: classic 0|1 booleans, or any `--spec` mode name (on iff the mode != off). A named non-off mode
// also selects the engine SpecMode; both arms naming different modes is rejected (A/B can only toggle spec on/off).
bool parse_arm_spec(const std::string& v, BenchCli* c) {
    if (v == "0" || v == "1" || v == "true" || v == "false" || v == "on" || v == "yes" || v == "no") {
        return parse_bool_arg(v);
    }
    bool legacy_dflash = false;
    const dynamo::SpecMode m = parse_spec_mode(v, &legacy_dflash);  // throws on unknown names
    if (legacy_dflash) {
        throw std::invalid_argument("--arm-{a,b}-spec: legacy Inkling DFlash alias '" + v + "' needs --spec " + v);
    }
    if (m != dynamo::SpecMode::Off) {
        if (c->arm_mode_set && c->arm_mode != m) {
            throw std::invalid_argument("--arm-a-spec/--arm-b-spec name different spec modes; A/B toggles on/off only");
        }
        c->arm_mode_set = true;  // applied to engine_cfg after all flags are parsed (order-independent)
        c->arm_mode = m;
    }
    return m != dynamo::SpecMode::Off;
}

BenchCli parse_cli(int argc, char** argv) {
    BenchCli c;
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string("Missing value for ") + flag);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            std::exit(0);
        } else if (a == "--model") {
            c.engine_cfg.model_path = need(i, "--model");
        } else if (a == "--family") {
            const std::string f = need(i, "--family");
            if (f == "auto") c.engine_cfg.family = dynamo::ModelFamily::Unknown;
            else if (f == "inkling2") c.engine_cfg.family = dynamo::ModelFamily::Inkling2;
            else if (f == "qwen4") c.engine_cfg.family = dynamo::ModelFamily::Qwen4;
            else if (f == "muse_glimmer" || f == "glimmer") c.engine_cfg.family = dynamo::ModelFamily::MuseGlimmer;
            else if (f == "nemochonk" || f == "chonk") c.engine_cfg.family = dynamo::ModelFamily::NemoChonk;
            else throw std::invalid_argument("Unknown --family: " + f);
        } else if (a == "--prefault-unwired") {
            c.engine_cfg.prefault_unwired = true;
            ::setenv("DYNAMO_PREFAULT_UNWIRED", "1", 1);
        } else if (a == "--mode") {
            c.mode = need(i, "--mode");
        } else if (a == "--tokenizer-dir") {
            c.engine_cfg.tokenizer_dir = need(i, "--tokenizer-dir");
        } else if (a == "--metallib") {
            c.engine_cfg.metallib_path = need(i, "--metallib");
        } else if (a == "--ssd-cache-dir") {
            c.engine_cfg.ssd_cache_dir = need(i, "--ssd-cache-dir");
        } else if (a == "--ssd-cache-gb") {
            c.engine_cfg.ssd_cache_max_bytes = cli_gib_bytes("--ssd-cache-gb", need(i, "--ssd-cache-gb"));
        } else if (a == "--ram-cache-gb") {
            c.engine_cfg.ram_cache_max_bytes = cli_gib_bytes("--ram-cache-gb", need(i, "--ram-cache-gb"));
            c.ram_cache_explicit = true;
        } else if (a == "--kv-dtype") {
            c.engine_cfg.kv_dtype = parse_kv_dtype(need(i, "--kv-dtype"));
        } else if (a == "--spec") {
            bool is_df = false;
            c.engine_cfg.spec.mode = parse_spec_mode(need(i, "--spec"), &is_df, &c.dflash_tree);
            c.dflash_requested = is_df;
            c.spec_explicit = true;
            c.spec_flag_set = true;
            c.spec_flag_mode = c.engine_cfg.spec.mode;
        } else if (a == "--dflash-tree") {
            c.spec_explicit = true;
            std::string tval = "1";
            if (i + 1 < argc) {
                const std::string peek = argv[i + 1];
                if (peek == "0" || peek == "1" || peek == "true" || peek == "false" ||
                    peek == "on" || peek == "off" || peek == "yes" || peek == "no") {
                    tval = argv[++i];
                }
            }
            c.dflash_tree = parse_bool_arg(tval) ? 1 : 0;
            if (c.dflash_tree == 1) {
                c.dflash_requested = true;
                if (c.engine_cfg.spec.mode == dynamo::SpecMode::Off) {
                    c.engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
                }
            }
        } else if (a == "--no-dflash-tree") {
            c.dflash_tree = 0;
        } else if (a == "--dflash-model") {
            c.dflash_model = need(i, "--dflash-model");
            c.dflash_requested = true;
            c.spec_explicit = true;
            if (c.engine_cfg.spec.mode == dynamo::SpecMode::Off) {
                c.engine_cfg.spec.mode = dynamo::SpecMode::Cascade;
            }
        } else if (a == "--dflash-k") {
            c.dflash_k = cli_u32("--dflash-k", need(i, "--dflash-k"));
            if (c.dflash_k == 0 || c.dflash_k > 16u) {
                throw std::invalid_argument("--dflash-k must be in 1..16");
            }
            c.engine_cfg.spec.max_draft_k = std::min<uint32_t>(c.dflash_k, bench_wire::kMaxDraftK);
        } else if (a == "--dflash-prec") {
            c.dflash_prec = need(i, "--dflash-prec");
            if (c.dflash_prec != "bf16" && c.dflash_prec != "int8" &&
                c.dflash_prec != "mixed" && c.dflash_prec != "mixed32" &&
                c.dflash_prec != "int4" && c.dflash_prec != "int4_g64" &&
                c.dflash_prec != "int4_g32" && c.dflash_prec != "int4_g32_kp8" &&
                c.dflash_prec != "int4_perrow" && c.dflash_prec != "nvfp4" &&
                c.dflash_prec != "nvfp4_g16") {
                throw std::invalid_argument(
                    "--dflash-prec must be bf16|int8|mixed|mixed32|int4|int4_g64|int4_g32|int4_g32_kp8|int4_perrow|nvfp4|nvfp4_g16");
            }
        } else if (a == "--draft-tier") {
            c.engine_cfg.spec.draft_tier = parse_draft_tier(need(i, "--draft-tier"));
        } else if (a == "--spec-k") {
            uint32_t sk = cli_u32("--spec-k", need(i, "--spec-k"));
            if (sk > 16u) throw std::invalid_argument("--spec-k must be in 0..16");
            c.spec_k_requested = sk;
            // EngineConfig contract (types.hpp SpecConfig): 1 + max_draft_k <= kMaxTokensPerStep (rows-exact verify,
            // R <= 8). Qwen4 tree rows R <= 16 (nax-draft-16) are family-internal and never widen max_draft_k.
            c.engine_cfg.spec.max_draft_k = std::min<uint32_t>(sk, bench_wire::kMaxDraftK);
            if (c.dflash_k == 0) c.dflash_k = sk;
        } else if (a == "--cut") {
            c.engine_cfg.spec.fixed_cut = cli_f32("--cut", need(i, "--cut"));
        } else if (a == "--no-adaptive-cut") {
            c.engine_cfg.spec.adaptive_cut = false;
        } else if (a == "--per-step-tau") {
            c.engine_cfg.spec.per_step_tau = cli_f32("--per-step-tau", need(i, "--per-step-tau"));
        } else if (a == "--prefill-chunk") {
            c.engine_cfg.prefill_chunk = cli_u32("--prefill-chunk", need(i, "--prefill-chunk"));
        } else if (a == "--busy-chunk") {
            c.engine_cfg.busy_chunk = cli_u32("--busy-chunk", need(i, "--busy-chunk"));
        } else if (a == "--max-model-len") {
            c.engine_cfg.max_model_len = cli_u32("--max-model-len", need(i, "--max-model-len"));
        } else if (a == "--max-num-seqs") {
            c.engine_cfg.max_num_seqs = cli_u32("--max-num-seqs", need(i, "--max-num-seqs"));
        } else if (a == "--int8-qk") {
            c.engine_cfg.enable_int8_qk_prefill = true;
        } else if (a == "--no-macro-fused") {
            c.engine_cfg.enable_macro_fused = false;
        } else if (a == "--strict-rows-exact") {
            c.engine_cfg.strict_rows_exact = true;
        } else if (a == "--no-wire") {
            c.engine_cfg.wire_weights_on_start = false;
        } else if (a == "--no-prefix-cache") {
            c.engine_cfg.enable_prefix_cache = false;
        } else if (a == "--no-head-screen") {
            c.engine_cfg.spec.enable_head_screen = false;
        } else if (a == "--sizes") {
            c.sizes = cli_u32_list("--sizes", need(i, "--sizes"));
            c.sizes_explicit = true;
        } else if (a == "--concurrency") {
            c.concurrency = cli_u32_list("--concurrency", need(i, "--concurrency"));
        } else if (a == "--gen") {
            c.gen_tokens = cli_u32("--gen", need(i, "--gen"));
        } else if (a == "--reps") {
            c.reps = cli_u32("--reps", need(i, "--reps"));
        } else if (a == "--temp") {
            c.temperature = cli_f32("--temp", need(i, "--temp"));
        } else if (a == "--seed") {
            c.seed = cli_u64("--seed", need(i, "--seed"));
        } else if (a == "--abba") {
            c.abba = true;
        } else if (a == "--cycles") {
            c.cycles = cli_u32("--cycles", need(i, "--cycles"));
        } else if (a == "--abba-prompt") {
            c.abba_prompt_tokens = cli_u32("--abba-prompt", need(i, "--abba-prompt"));
        } else if (a == "--arm-a-spec") {
            c.arm_a_spec = parse_arm_spec(need(i, "--arm-a-spec"), &c);
        } else if (a == "--arm-b-spec") {
            c.arm_b_spec = parse_arm_spec(need(i, "--arm-b-spec"), &c);
        } else if (a == "--draft-model") {
            c.engine_cfg.draft_model_path = need(i, "--draft-model");
        } else if (a == "--mtp-sidecar") {
            c.engine_cfg.mtp_sidecar_path = need(i, "--mtp-sidecar");
        } else if (a == "--verify-fitq-payload") {
            c.engine_cfg.verify_fitq_payload = true;
        } else if (a == "--metallib-dir") {
            c.engine_cfg.metallib_dir = need(i, "--metallib-dir");
        } else if (a == "--arm-a-screen") {
            c.arm_a_screen = parse_bool_arg(need(i, "--arm-a-screen"));
        } else if (a == "--arm-b-screen") {
            c.arm_b_screen = parse_bool_arg(need(i, "--arm-b-screen"));
        } else if (a == "--arm-a-cut") {
            c.arm_a_cut = cli_f32("--arm-a-cut", need(i, "--arm-a-cut"));
        } else if (a == "--arm-b-cut") {
            c.arm_b_cut = cli_f32("--arm-b-cut", need(i, "--arm-b-cut"));
        } else if (a == "--golden") {
            c.golden_path = need(i, "--golden");
        } else if (a == "--prompt-ids") {
            c.prompt_ids = cli_i32_list("--prompt-ids", need(i, "--prompt-ids"));
        } else if (a == "--top-k") {
            c.top_k = cli_u32("--top-k", need(i, "--top-k"));
            c.top_k_explicit = true;
        } else if (a == "--out") {
            c.out_dir = need(i, "--out");
        } else if (a == "--prompt-len") {
            c.tap_prompt_len = cli_u32("--prompt-len", need(i, "--prompt-len"));
        } else if (a == "--prompts-file") {
            c.prompts_file = need(i, "--prompts-file");
        } else if (a == "--prompt-tokens-file") {
            c.prompt_tokens_file = need(i, "--prompt-tokens-file");
        } else if (a == "--max-prompts") {
            c.max_prompt_count = cli_u32("--max-prompts", need(i, "--max-prompts"));
        } else if (a == "--skip-existing") {
            c.skip_existing = true;
        } else if (a == "--max-prompt-tokens") {
            c.max_prompt_tokens = cli_u32("--max-prompt-tokens", need(i, "--max-prompt-tokens"));
        } else if (a == "--min-prompt-tokens") {
            c.min_prompt_tokens = cli_u32("--min-prompt-tokens", need(i, "--min-prompt-tokens"));
        } else if (a == "--json-out") {
            c.json_out = need(i, "--json-out");
        } else {
            throw std::invalid_argument("Unknown flag: " + a);
        }
    }
    if (c.engine_cfg.model_path.empty() && c.mode != "nax-probe") {
        throw std::invalid_argument("--model is required (except for --mode nax-probe)");
    }
    // Resolve `--arm-{a,b}-spec <mode>` against `--spec` independent of flag order: `--spec off|<same mode>` is fine
    // (arms then toggle that mode), a different non-off `--spec` mode is a conflict, never a silent override.
    if (c.arm_mode_set) {
        if (c.spec_flag_set && c.spec_flag_mode != dynamo::SpecMode::Off && c.spec_flag_mode != c.arm_mode) {
            throw std::invalid_argument("--arm-{a,b}-spec names a spec mode different from --spec; "
                                        "A/B toggles one mode on/off");
        }
        c.engine_cfg.spec.mode = c.arm_mode;
        c.spec_explicit = true;
    }
    if (c.spec_k_requested > bench_wire::kMaxDraftK && !c.dflash_requested) {
        std::cerr << "note: --spec-k " << c.spec_k_requested << " clamped to " << bench_wire::kMaxDraftK
                  << " (EngineConfig spec.max_draft_k contract: 1 + k <= kMaxTokensPerStep; tree R <= 16 rows are "
                     "family-internal)\n";
    }
    if (c.dflash_requested) {
        ::setenv("DYNAMO_DFLASH_MODE", "dflash", 1);
        if (c.dflash_model.empty()) {
            const char* existing_dir = std::getenv("DYNAMO_DFLASH_DIR");
            if (existing_dir && existing_dir[0] != '\0') {
                c.dflash_model = existing_dir;
            } else {
                const std::filesystem::path model_parent =
                    std::filesystem::path(c.engine_cfg.model_path).parent_path();
                const std::filesystem::path sibling_prequant = model_parent / "dflash2-prequant";
                const char* kPrequantDirs[] = {
                    "weights/dflash2-prequant",
                    ".worktrees/weights/dflash2-prequant",
                };
                if (!model_parent.empty() &&
                    std::filesystem::exists(sibling_prequant / "model.safetensors") &&
                    std::filesystem::exists(sibling_prequant / "config.json")) {
                    c.dflash_model = sibling_prequant.string();
                } else {
                    for (const char* pq : kPrequantDirs) {
                        std::filesystem::path p(pq);
                        if (std::filesystem::exists(p / "model.safetensors") &&
                            std::filesystem::exists(p / "config.json")) {
                            c.dflash_model = p.string();
                            break;
                        }
                    }
                }
                if (c.dflash_model.empty()) {
                    std::filesystem::path hf_hub;
                    if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
                        hf_hub = hub;
                    } else if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
                        hf_hub = std::filesystem::path(hf_home) / "hub";
                    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                        hf_hub = std::filesystem::path(home) / ".cache" / "huggingface" / "hub";
                    }
                    const std::filesystem::path default_df = hf_hub / "models--incoai--Inkling-2-Mini-DFlash2";
                    if (!hf_hub.empty() && std::filesystem::exists(default_df)) {
                        c.dflash_model = default_df.string();
                    }
                }
            }
        }
        if (!c.dflash_model.empty()) {
            ::setenv("DYNAMO_DFLASH_DIR", c.dflash_model.c_str(), 1);
        }
        if (c.dflash_k > 0) {
            std::string ks = std::to_string(c.dflash_k);
            ::setenv("DYNAMO_DFLASH_K", ks.c_str(), 1);
        }
        if (!c.dflash_prec.empty()) {
            ::setenv("DYNAMO_DFLASH_PREC", c.dflash_prec.c_str(), 1);
        }
        if (c.dflash_tree == 1) {
            ::setenv("DYNAMO_DFLASH_TREE", "1", 1);
        } else if (c.dflash_tree == 0) {
            ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
        }
    } else {
        ::unsetenv("DYNAMO_DFLASH_MODE");
        if (c.dflash_tree == 0) {
            ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
        }
    }
    uint32_t max_conc = 1u;
    for (uint32_t conc : c.concurrency) {
        if (conc > c.engine_cfg.max_num_seqs) {
            c.engine_cfg.max_num_seqs = conc;
        }
        max_conc = std::max(max_conc, conc);
    }
    if (c.mode == "ssd-bench") {
        if (!c.sizes_explicit) {
            c.sizes = {16384};
        }
        if (c.engine_cfg.ssd_cache_dir.empty()) {
            c.engine_cfg.ssd_cache_dir = ".worktrees/ssd-bench-cache";
        }
    }
    uint32_t max_sz = 0u;
    for (uint32_t sz : c.sizes) {
        max_sz = std::max(max_sz, sz);
    }
    if (max_sz > 0u) {
        const uint64_t wide_ctx = ((uint64_t{max_sz} + c.gen_tokens + 255u) / 256u) * 256u + 256u;
        if (wide_ctx > UINT32_MAX) {
            throw std::invalid_argument("--sizes + --gen exceeds the 32-bit context length");
        }
        const uint32_t needed_ctx = static_cast<uint32_t>(wide_ctx);
        if (needed_ctx > c.engine_cfg.max_model_len) {
            c.engine_cfg.max_model_len = needed_ctx;
        }
        const uint32_t page_toks = std::max<uint32_t>(64u, c.engine_cfg.kv_page_tokens);
        const uint64_t pages_per_seq = (static_cast<uint64_t>(needed_ctx) + page_toks - 1ULL) / page_toks;
        const uint64_t min_pages = pages_per_seq * static_cast<uint64_t>(max_conc) + 16ULL;
        const uint64_t approx_page_bytes = static_cast<uint64_t>(page_toks) * 32768ULL; // 8 MiB at 256 toks BF16
        const uint64_t min_ram_bytes = min_pages * approx_page_bytes;
        if (!c.ram_cache_explicit && c.engine_cfg.ram_cache_max_bytes < min_ram_bytes) {
            c.engine_cfg.ram_cache_max_bytes = min_ram_bytes;
        }
    }
    return c;
}

void write_json_file(const std::string& path, const std::string& body) {
    if (path.empty()) return;
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p);
    if (!out) {
        throw std::runtime_error("Cannot open output JSON path: " + path);
    }
    out << body;
}

int run_speed_abba(dynamo::Engine& engine, const BenchCli& cli) {
    dynamo::SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed = cli.seed;
    sp.has_seed = true;
    sp.max_tokens = cli.gen_tokens;
    sp.min_tokens = cli.gen_tokens;
    sp.ignore_eos = true;

    std::ostringstream json;
    json << "{\n  \"mode\": \"abba\",\n  \"abba_records\": [\n";
    uint64_t req_id = 1;
    bool first = true;

    const char arms[4] = {'A', 'B', 'B', 'A'};
    for (uint32_t cyc = 0; cyc < cli.cycles; ++cyc) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
            const char arm = arms[slot];
            const bool spec_on = (arm == 'A') ? cli.arm_a_spec : cli.arm_b_spec;
            const bool screen_on = (arm == 'A') ? cli.arm_a_screen : cli.arm_b_screen;
            const float cut_val = (arm == 'A') ? cli.arm_a_cut : cli.arm_b_cut;

            const dynamo::Status flag_st = engine.set_runtime_ab_flags(spec_on, screen_on, cut_val);
            if (!flag_st.ok()) {
                std::cerr << "set_runtime_ab_flags failed: " << flag_st.message << "\n";
                return 4;
            }
            // Fresh token salt per call keeps prefix cache misses uniform across A and B unless tested explicitly.
            auto prompt = make_synthetic_prompt(cli.abba_prompt_tokens, cli.seed + req_id * 17ULL);
            const RunOutcome r = run_sync_request(engine, req_id++, std::move(prompt), sp);
            if (r.finish == dynamo::FinishReason::Error) {
                std::cerr << "ABBA request failed: " << r.error << "\n";
                return 5;
            }
            const SpecTelemetry st = compute_spec_telemetry(
                r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);
            std::cout << "cycle=" << cyc << (cyc == 0 ? " (warmup)" : "")
                      << " arm=" << arm
                      << " ttft=" << std::fixed << std::setprecision(2) << r.ttft_ms << "ms"
                      << " prefill=" << std::setprecision(1) << r.prefill_tok_s << "tok/s"
                      << " decode=" << r.decode_tok_s << "tok/s"
                      << " spec_proposed=" << st.spec_proposed
                      << " spec_accepted=" << st.spec_accepted
                      << " spec_steps=" << st.spec_steps
                      << " avg_draft_k=" << std::setprecision(2) << st.avg_draft_k
                      << " avg_accept=" << st.avg_accept
                      << " effective_tok_per_step=" << st.effective_tok_per_step
                      << " accept_len=" << st.effective_tok_per_step << "\n";

            if (!first) json << ",\n";
            first = false;
            json << "    {\"cycle\":" << cyc
                 << ",\"arm\":\"" << arm << "\""
                 << ",\"regime\":\"" << (cyc == 0 ? "burst" : "sustained") << "\""
                 << ",\"ttft_ms\":" << r.ttft_ms
                 << ",\"decode_ms\":" << r.metrics.decode_ms
                 << ",\"prefill_tok_s\":" << r.prefill_tok_s
                 << ",\"decode_tok_s\":" << r.decode_tok_s
                 << ",\"generated_tokens\":" << r.generated_tokens
                 << ",\"spec_proposed\":" << st.spec_proposed
                 << ",\"spec_accepted\":" << st.spec_accepted
                 << ",\"spec_steps\":" << st.spec_steps
                 << ",\"avg_draft_k\":" << st.avg_draft_k
                 << ",\"avg_accept\":" << st.avg_accept
                 << ",\"effective_tok_per_step\":" << st.effective_tok_per_step
                 << ",\"accept_len\":" << st.effective_tok_per_step << "}";
        }
    }
    json << "\n  ]\n}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

int run_speed_sweep(dynamo::Engine& engine, const BenchCli& cli) {
    dynamo::SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed = cli.seed;
    sp.has_seed = true;
    sp.max_tokens = cli.gen_tokens;
    sp.min_tokens = cli.gen_tokens;
    sp.ignore_eos = true;

    std::ostringstream json;
    json << "{\n  \"mode\": \"speed\",\n  \"runs\": [\n";
    std::ostringstream summary_json;
    summary_json << "  \"burst_vs_sustained\": [\n";
    std::ostringstream conc_json;
    conc_json << "  \"concurrency_runs\": [\n";

    uint64_t req_id = 1;
    bool first = true;
    bool first_sum = true;
    bool first_conc = true;

    const bool run_single =
        std::find(cli.concurrency.begin(), cli.concurrency.end(), 1u) != cli.concurrency.end();

    if (run_single) {
        for (const uint32_t sz : cli.sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            double burst_ttft_ms = 0.0;
            double burst_prefill_tok_s = 0.0;
            double burst_decode_tok_s = 0.0;
            double sust_ttft_sum = 0.0;
            double sust_prefill_sum = 0.0;
            double sust_decode_sum = 0.0;
            uint32_t sust_cnt = 0;
            uint64_t tot_proposed = 0;
            uint64_t tot_accepted = 0;
            uint64_t tot_steps = 0;

            // Run 1 warmup + `reps` measured trials; trial 1 captures burst, trials >= 2 track sustained.
            for (uint32_t rep = 0; rep <= cli.reps; ++rep) {
                auto prompt = make_synthetic_prompt(sz, cli.seed + req_id * 101ULL);
                const RunOutcome r = run_sync_request(engine, req_id++, std::move(prompt), sp);
                if (r.finish == dynamo::FinishReason::Error) {
                    std::cerr << "Speed request failed (size=" << sz << "): " << r.error << "\n";
                    return 5;
                }
                const bool is_warmup = (rep == 0);
                const char* regime = (rep <= 1) ? "burst" : "sustained";
                const SpecTelemetry st = compute_spec_telemetry(
                    r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);

                std::cout << "size=" << sz << " rep=" << rep << (is_warmup ? " (warmup)" : "")
                          << " [" << regime << "]"
                          << " ttft=" << std::fixed << std::setprecision(2) << r.ttft_ms << "ms"
                          << " prefill=" << std::setprecision(1) << r.prefill_tok_s << "tok/s"
                          << " decode=" << r.decode_tok_s << "tok/s"
                          << " spec_acc=" << st.spec_accepted << "/" << st.spec_proposed
                          << " spec_steps=" << st.spec_steps
                          << " avg_draft_k=" << std::setprecision(2) << st.avg_draft_k
                          << " avg_accept=" << st.avg_accept
                          << " effective_tok_per_step=" << st.effective_tok_per_step << "\n";

                if (!is_warmup) {
                    if (rep == 1) {
                        burst_ttft_ms = r.ttft_ms;
                        burst_prefill_tok_s = r.prefill_tok_s;
                        burst_decode_tok_s = r.decode_tok_s;
                    } else {
                        sust_ttft_sum += r.ttft_ms;
                        sust_prefill_sum += r.prefill_tok_s;
                        sust_decode_sum += r.decode_tok_s;
                        ++sust_cnt;
                    }
                    tot_proposed += st.spec_proposed;
                    tot_accepted += st.spec_accepted;
                    tot_steps += st.spec_steps;

                    if (!first) json << ",\n";
                    first = false;
                    json << "    {\"prompt_tokens\":" << sz
                         << ",\"concurrency\":1"
                         << ",\"rep\":" << rep
                         << ",\"regime\":\"" << regime << "\""
                         << ",\"ttft_ms\":" << r.ttft_ms
                         << ",\"prefill_tok_s\":" << r.prefill_tok_s
                         << ",\"decode_tok_s\":" << r.decode_tok_s
                         << ",\"generated_tokens\":" << r.generated_tokens
                         << ",\"spec_proposed\":" << st.spec_proposed
                         << ",\"spec_accepted\":" << st.spec_accepted
                         << ",\"spec_steps\":" << st.spec_steps
                         << ",\"avg_draft_k\":" << st.avg_draft_k
                         << ",\"avg_accept\":" << st.avg_accept
                         << ",\"effective_tok_per_step\":" << st.effective_tok_per_step << "}";
                }
            }

            const double sust_ttft_ms = (sust_cnt > 0) ? (sust_ttft_sum / sust_cnt) : burst_ttft_ms;
            const double sust_prefill_tok_s =
                (sust_cnt > 0) ? (sust_prefill_sum / sust_cnt) : burst_prefill_tok_s;
            const double sust_decode_tok_s =
                (sust_cnt > 0) ? (sust_decode_sum / sust_cnt) : burst_decode_tok_s;
            const SpecTelemetry agg_st = compute_spec_telemetry(
                static_cast<uint32_t>(tot_proposed),
                static_cast<uint32_t>(tot_accepted),
                static_cast<uint32_t>(tot_steps));

            std::cout << "SUMMARY size=" << sz
                      << " burst_ttft=" << std::fixed << std::setprecision(2) << burst_ttft_ms << "ms"
                      << " sustained_ttft=" << sust_ttft_ms << "ms"
                      << " burst_prefill=" << std::setprecision(1) << burst_prefill_tok_s << "tok/s"
                      << " sustained_prefill=" << sust_prefill_tok_s << "tok/s"
                      << " burst_decode=" << burst_decode_tok_s << "tok/s"
                      << " sustained_decode=" << sust_decode_tok_s << "tok/s"
                      << " avg_draft_k=" << std::setprecision(2) << agg_st.avg_draft_k
                      << " avg_accept=" << agg_st.avg_accept
                      << " effective_tok_per_step=" << agg_st.effective_tok_per_step << "\n";

            if (!first_sum) summary_json << ",\n";
            first_sum = false;
            summary_json << "    {\"prompt_tokens\":" << sz
                         << ",\"burst_ttft_ms\":" << burst_ttft_ms
                         << ",\"sustained_ttft_ms\":" << sust_ttft_ms
                         << ",\"burst_prefill_tok_s\":" << burst_prefill_tok_s
                         << ",\"sustained_prefill_tok_s\":" << sust_prefill_tok_s
                         << ",\"burst_decode_tok_s\":" << burst_decode_tok_s
                         << ",\"sustained_decode_tok_s\":" << sust_decode_tok_s
                         << ",\"spec_proposed\":" << agg_st.spec_proposed
                         << ",\"spec_accepted\":" << agg_st.spec_accepted
                         << ",\"spec_steps\":" << agg_st.spec_steps
                         << ",\"avg_draft_k\":" << agg_st.avg_draft_k
                         << ",\"avg_accept\":" << agg_st.avg_accept
                         << ",\"effective_tok_per_step\":" << agg_st.effective_tok_per_step << "}";
        }
    }

    // Concurrent sweeps for c > 1 (e.g., --concurrency 1,4,16).
    for (const uint32_t conc : cli.concurrency) {
        if (conc <= 1) continue;
        for (const uint32_t sz : cli.sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            for (uint32_t rep = 1; rep <= cli.reps; ++rep) {
                std::vector<std::future<RunOutcome>> futs;
                futs.reserve(conc);
                const auto batch_t0 = Clock::now();
                for (uint32_t s = 0; s < conc; ++s) {
                    const uint64_t rid = req_id++;
                    auto prompt = make_synthetic_prompt(sz, cli.seed + rid * 131ULL);
                    futs.push_back(std::async(std::launch::async, [&engine, rid, prompt = std::move(prompt), sp]() mutable {
                        return run_sync_request(engine, rid, std::move(prompt), sp);
                    }));
                }
                std::vector<dynamo::bench::StreamDecodeSample> samples;
                samples.reserve(conc);
                uint64_t total_proposed = 0;
                uint64_t total_accepted = 0;
                uint64_t total_steps = 0;
                for (auto& f : futs) {
                    const RunOutcome r = f.get();
                    if (r.finish == dynamo::FinishReason::Error) {
                        std::cerr << "Concurrent speed request failed (conc=" << conc << " size=" << sz
                                  << "): " << r.error << "\n";
                        return 5;
                    }
                    dynamo::bench::StreamDecodeSample s{};
                    s.first_tok_ms =
                        std::chrono::duration<double, std::milli>(r.first_tok_tp - batch_t0).count();
                    s.second_tok_ms =
                        std::chrono::duration<double, std::milli>(r.second_tok_tp - batch_t0).count();
                    s.has_second_tok = r.has_second_tok_tp;
                    s.end_ms =
                        std::chrono::duration<double, std::milli>(r.end_tp - batch_t0).count();
                    s.decode_ms = (r.metrics.decode_ms > 0.0)
                                      ? r.metrics.decode_ms
                                      : std::max(0.0, r.total_ms - r.ttft_ms);
                    s.ttft_ms = r.ttft_ms;
                    s.decode_tok_s = r.decode_tok_s;
                    s.generated_tokens = r.generated_tokens;
                    samples.push_back(s);
                    total_proposed += r.metrics.spec_proposed;
                    total_accepted += r.metrics.spec_accepted;
                    total_steps += r.metrics.spec_steps;
                }
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - batch_t0).count();
                const auto bm = dynamo::bench::compute_concurrent_batch_metrics(samples, wall_ms);
                const auto msnap = engine.metrics_snapshot();
                const SpecTelemetry cst = compute_spec_telemetry(
                    static_cast<uint32_t>(total_proposed),
                    static_cast<uint32_t>(total_accepted),
                    static_cast<uint32_t>(total_steps));

                std::cout << "concurrency=" << conc << " size=" << sz << " rep=" << rep
                          << " mean_ttft=" << std::fixed << std::setprecision(2) << bm.mean_ttft_ms << "ms"
                          << " max_ttft=" << bm.max_ttft_ms << "ms"
                          << " steady_win=" << bm.steady_decode_window_ms << "ms"
                          << " decode_win=" << bm.decode_window_ms << "ms"
                          << " wall=" << bm.wall_ms << "ms"
                          << " steady_c=" << bm.steady_eff_active_c
                          << " eff_c=" << bm.eff_active_decode_c
                          << " steady_stream=" << std::setprecision(1) << bm.steady_stream_decode_tok_s << "tok/s"
                          << " steady_agg=" << bm.steady_agg_decode_tok_s << "tok/s"
                          << " stream_decode=" << bm.mean_stream_decode_tok_s << "tok/s"
                          << " agg_decode=" << bm.agg_decode_tok_s << "tok/s"
                          << " e2e_tok_s=" << bm.e2e_gen_tok_s << "tok/s"
                          << " kv_pages=" << msnap.kv_pages_used << "/" << msnap.kv_pages_total
                          << " ssd_hits=" << msnap.ssd_cache_hits_total
                          << " ssd_read_bytes=" << msnap.ssd_cache_read_bytes_tot
                          << " spec_acc=" << cst.spec_accepted << "/" << cst.spec_proposed
                          << " spec_steps=" << cst.spec_steps
                          << " avg_draft_k=" << std::setprecision(2) << cst.avg_draft_k
                          << " avg_accept=" << cst.avg_accept
                          << " effective_tok_per_step=" << cst.effective_tok_per_step << "\n";

                if (!first_conc) conc_json << ",\n";
                first_conc = false;
                conc_json << "    {\"concurrency\":" << conc
                          << ",\"prompt_tokens\":" << sz
                          << ",\"rep\":" << rep
                          << ",\"wall_ms\":" << bm.wall_ms
                          << ",\"decode_window_ms\":" << bm.decode_window_ms
                          << ",\"steady_decode_window_ms\":" << bm.steady_decode_window_ms
                          << ",\"eff_active_decode_c\":" << bm.eff_active_decode_c
                          << ",\"steady_eff_active_c\":" << bm.steady_eff_active_c
                          << ",\"mean_ttft_ms\":" << bm.mean_ttft_ms
                          << ",\"max_ttft_ms\":" << bm.max_ttft_ms
                          << ",\"mean_stream_decode_tok_s\":" << bm.mean_stream_decode_tok_s
                          << ",\"weighted_stream_decode_tok_s\":" << bm.weighted_stream_decode_tok_s
                          << ",\"agg_decode_tok_s\":" << bm.agg_decode_tok_s
                          << ",\"steady_stream_decode_tok_s\":" << bm.steady_stream_decode_tok_s
                          << ",\"steady_agg_decode_tok_s\":" << bm.steady_agg_decode_tok_s
                          << ",\"e2e_gen_tok_s\":" << bm.e2e_gen_tok_s
                          << ",\"kv_pages_used\":" << msnap.kv_pages_used
                          << ",\"kv_pages_total\":" << msnap.kv_pages_total
                          << ",\"ssd_cache_hits_total\":" << msnap.ssd_cache_hits_total
                          << ",\"ssd_cache_read_bytes_total\":" << msnap.ssd_cache_read_bytes_tot
                          << ",\"total_generated_tokens\":" << bm.total_generated_tokens
                          << ",\"total_decode_tokens\":" << bm.total_decode_tokens
                          << ",\"spec_proposed\":" << cst.spec_proposed
                          << ",\"spec_accepted\":" << cst.spec_accepted
                          << ",\"spec_steps\":" << cst.spec_steps
                          << ",\"avg_draft_k\":" << cst.avg_draft_k
                          << ",\"avg_accept\":" << cst.avg_accept
                          << ",\"effective_tok_per_step\":" << cst.effective_tok_per_step << "}";
            }
        }
    }

    summary_json << "\n  ]";
    conc_json << "\n  ]";
    json << "\n  ],\n" << summary_json.str() << ",\n" << conc_json.str() << "\n}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

int run_golden_dump(dynamo::Engine& engine, const BenchCli& cli) {
    std::vector<std::vector<int32_t>> prompts;
    if (!cli.golden_path.empty()) {
        prompts = read_golden_prompt_ids(cli.golden_path);
    } else if (!cli.prompt_ids.empty()) {
        prompts.push_back(cli.prompt_ids);
    } else {
        std::cerr << "Specify --golden <path> or --prompt-ids 1,2,3 for golden-dump\n";
        return 2;
    }

    std::ostringstream json;
    json << "{\n  \"golden\": \"" << json_escape(cli.golden_path) << "\",\n  \"prompts\": [\n";
    for (size_t i = 0; i < prompts.size(); ++i) {
        dynamo::PromptLogprobsResult res;
        const dynamo::Status st = engine.eval_prompt_logprobs(prompts[i], cli.top_k, &res);
        if (!st.ok()) {
            std::cerr << "eval_prompt_logprobs failed on prompt " << i << ": " << st.message << "\n";
            return 5;
        }
        std::cout << "prompt_" << i << " tokens=" << res.prompt_token_ids.size()
                  << " eval_ms=" << std::fixed << std::setprecision(2) << res.eval_ms << "\n";

        if (i > 0) json << ",\n";
        json << "    {\"name\":\"prompt_" << i << "\",\"row_offset\":1,\"eval_ms\":" << res.eval_ms
             << ",\"rows\":[\n";
        for (size_t r = 0; r < res.rows.size(); ++r) {
            if (r > 0) json << ",\n";
            if (res.rows[r].empty()) {
                json << "      null";
            } else {
                json << "      {";
                for (size_t k = 0; k < res.rows[r].size(); ++k) {
                    if (k > 0) json << ",";
                    json << "\"" << res.rows[r][k].token_id << "\":" << std::setprecision(7)
                         << res.rows[r][k].logprob;
                }
                json << "}";
            }
        }
        json << "\n    ]}";
    }
    json << "\n  ]\n}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

int run_ssd_bench(std::unique_ptr<dynamo::Engine>& engine, const BenchCli& cli) {
    dynamo::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 16;
    sp.min_tokens = 16;
    sp.ignore_eos = true;

    const std::vector<uint32_t> bench_sizes =
        cli.sizes.empty() ? std::vector<uint32_t>{16384u} : cli.sizes;

    std::ostringstream json;
    json << "{\n  \"mode\": \"ssd-bench\",\n  \"ssd_cache_dir\": \""
         << json_escape(cli.engine_cfg.ssd_cache_dir) << "\",\n  \"records\": [\n";
    bool first_rec = true;

    for (size_t idx = 0; idx < bench_sizes.size(); ++idx) {
        const uint32_t plen = bench_sizes[idx];

        // Start from a clean SSD cache directory and a fresh Engine so Pass (a) is 100% cold (L1 + L2 empty).
        if (engine) {
            engine->stop();
            engine.reset();
        }
        if (!cli.engine_cfg.ssd_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(cli.engine_cfg.ssd_cache_dir, ec);
            std::filesystem::create_directories(cli.engine_cfg.ssd_cache_dir, ec);
        }
        {
            const dynamo::Status c_st = dynamo::Engine::create(cli.engine_cfg, &engine);
            if (!c_st.ok() || !engine) {
                std::cerr << "SSD bench Engine::create (cold) failed: " << c_st.message << "\n";
                return 4;
            }
            const dynamo::Status s_st = engine->start();
            if (!s_st.ok()) {
                std::cerr << "SSD bench Engine::start (cold) failed: " << s_st.message << "\n";
                return 4;
            }
            // Warm up Metal PSOs and scratch arena via a 2-token logprobs pass (does not touch Radix or SSD cache).
            dynamo::PromptLogprobsResult warmup_plp;
            (void)engine->eval_prompt_logprobs({1, 2}, 1, &warmup_plp);
        }

        auto prompt = make_synthetic_prompt(plen, cli.seed + 99991ULL + idx * 7919ULL);

        // (a) Cold prefill TTFT (empty L1 RAM, empty L2 NVMe SSD).
        const RunOutcome cold = run_sync_request(*engine, 1, prompt, sp);
        if (cold.finish == dynamo::FinishReason::Error || cold.token_ids.size() < 2) {
            std::cerr << "SSD bench cold pass failed: " << cold.error
                      << " (tokens=" << cold.token_ids.size() << ")\n";
            return 5;
        }

        // Form continuation prompt = exact `plen` prefix + greedy first token from cold pass (`plen + 1` tokens).
        // Under greedy decoding (`temperature = 0`), the first generated token for `warm_prompt` at position
        // `plen + 1` must bitwise-equal `cold.token_ids[1]`.
        std::vector<int32_t> warm_prompt = prompt;
        warm_prompt.push_back(cold.token_ids[0]);

        // (b) L1 RAM warm TTFT (same Engine instance -> hits L1 RAM prefix + ring snapshot).
        const RunOutcome l1_warm = run_sync_request(*engine, 2, warm_prompt, sp);
        if (l1_warm.finish == dynamo::FinishReason::Error || l1_warm.token_ids.empty()) {
            std::cerr << "SSD bench L1 RAM warm pass failed: " << l1_warm.error << "\n";
            return 5;
        }

        // (c) L2 NVMe SSD warm TTFT: destroy & recreate a fresh Engine pointing at the same `--ssd-cache-dir`
        // so L1 RAM is 100% empty and it MUST reload the 256-tok Global Pages (`.ips`) + 174 MiB Leaf Ring
        // Snapshot (`.idt`) from disk via `F_NOCACHE + F_RDAHEAD=0` `pread`!
        engine->stop();
        engine.reset();

        const dynamo::Status c2_st = dynamo::Engine::create(cli.engine_cfg, &engine);
        if (!c2_st.ok() || !engine) {
            std::cerr << "SSD bench Engine::create (L2 SSD restart) failed: " << c2_st.message << "\n";
            return 4;
        }
        const dynamo::Status s2_st = engine->start();
        if (!s2_st.ok()) {
            std::cerr << "SSD bench Engine::start (L2 SSD restart) failed: " << s2_st.message << "\n";
            return 4;
        }
        {
            // Warm up Metal PSOs and scratch arena on the fresh Engine without touching Radix/L1 prefix cache.
            dynamo::PromptLogprobsResult warmup_plp;
            (void)engine->eval_prompt_logprobs({1, 2}, 1, &warmup_plp);
        }

        const RunOutcome l2_warm = run_sync_request(*engine, 1, warm_prompt, sp);
        if (l2_warm.finish == dynamo::FinishReason::Error || l2_warm.token_ids.empty()) {
            std::cerr << "SSD bench L2 NVMe SSD warm pass failed: " << l2_warm.error << "\n";
            return 5;
        }

        const auto snap = engine->metrics_snapshot();
        const double gb_s = (l2_warm.metrics.ssd_load_ms > 0.0 && l2_warm.metrics.ssd_read_bytes > 0)
                                ? (static_cast<double>(l2_warm.metrics.ssd_read_bytes) / 1e9) /
                                      (l2_warm.metrics.ssd_load_ms / 1e3)
                                : 0.0;

        const int32_t expected_tok = cold.token_ids[1];
        const int32_t l1_first_tok = l1_warm.token_ids[0];
        const int32_t l2_first_tok = l2_warm.token_ids[0];
        const bool first_tok_match = (expected_tok == l1_first_tok) && (expected_tok == l2_first_tok);
        const bool full_seq_match = (l1_warm.token_ids == l2_warm.token_ids);

        // (d) Cold prefill baseline with `--ssd-cache-dir ""` to measure async SSD write overhead (< 2%).
        engine->stop();
        engine.reset();
        dynamo::EngineConfig nossd_cfg = cli.engine_cfg;
        nossd_cfg.ssd_cache_dir.clear();
        const dynamo::Status c3_st = dynamo::Engine::create(nossd_cfg, &engine);
        if (!c3_st.ok() || !engine) {
            std::cerr << "SSD bench Engine::create (no-ssd baseline) failed: " << c3_st.message << "\n";
            return 4;
        }
        const dynamo::Status s3_st = engine->start();
        if (!s3_st.ok()) {
            std::cerr << "SSD bench Engine::start (no-ssd baseline) failed: " << s3_st.message << "\n";
            return 4;
        }
        {
            dynamo::PromptLogprobsResult warmup_plp;
            (void)engine->eval_prompt_logprobs({1, 2}, 1, &warmup_plp);
        }
        const RunOutcome cold_nossd = run_sync_request(*engine, 1, prompt, sp);
        if (cold_nossd.finish == dynamo::FinishReason::Error || cold_nossd.token_ids.empty()) {
            std::cerr << "SSD bench cold no-ssd baseline failed: " << cold_nossd.error << "\n";
            return 5;
        }

        const double cold_snapshot_ms = std::max(0.0, cold.ttft_ms - cold.metrics.prompt_ms);
        const double cold_nossd_snapshot_ms = std::max(0.0, cold_nossd.ttft_ms - cold_nossd.metrics.prompt_ms);
        const double async_ssd_stage_delta_ms = cold_snapshot_ms - cold_nossd_snapshot_ms;
        const double async_ssd_stage_overhead_pct =
            (cold.ttft_ms > 0.0) ? (100.0 * std::max(0.0, async_ssd_stage_delta_ms) / cold.ttft_ms) : 0.0;
        const double cold_vs_nossd_overhead_pct =
            (cold_nossd.ttft_ms > 0.0) ? (100.0 * (cold.ttft_ms - cold_nossd.ttft_ms) / cold_nossd.ttft_ms) : 0.0;

        std::cout << "SSD BENCH [Tier Summary] tokens=" << plen
                  << " (a) cold_ttft=" << std::fixed << std::setprecision(2) << cold.ttft_ms << "ms"
                  << " (cold_nossd_ttft=" << cold_nossd.ttft_ms << "ms"
                  << ", ssd_overhead=" << std::setprecision(2) << cold_vs_nossd_overhead_pct << "%"
                  << ", stage_tax=" << std::setprecision(3) << async_ssd_stage_overhead_pct << "%)"
                  << " (b) l1_ram_warm_ttft=" << std::setprecision(2) << l1_warm.ttft_ms
                  << "ms (l1_cached=" << l1_warm.metrics.cached_tokens << ")"
                  << " (c) l2_ssd_warm_ttft=" << l2_warm.ttft_ms
                  << "ms (l2_cached=" << l2_warm.metrics.cached_tokens << ")\n";

        std::cout << "SSD BENCH tokens=" << plen
                  << " cold_ttft=" << std::fixed << std::setprecision(2) << cold.ttft_ms << "ms"
                  << " cold_nossd_ttft=" << cold_nossd.ttft_ms << "ms"
                  << " cold_ssd_overhead_pct=" << cold_vs_nossd_overhead_pct << "%"
                  << " async_stage_tax_pct=" << std::setprecision(3) << async_ssd_stage_overhead_pct << "%"
                  << " l1_warm_ttft=" << std::setprecision(2) << l1_warm.ttft_ms << "ms"
                  << " warm_ttft=" << l2_warm.ttft_ms << "ms"
                  << " cached_tokens=" << l2_warm.metrics.cached_tokens
                  << " ssd_load_ms=" << l2_warm.metrics.ssd_load_ms
                  << " ssd_bytes=" << l2_warm.metrics.ssd_read_bytes
                  << " ssd_gb_s=" << gb_s
                  << " total_ssd_hits=" << snap.ssd_cache_hits_total
                  << " cold_tok1=" << expected_tok
                  << " l1_tok0=" << l1_first_tok
                  << " l2_tok0=" << l2_first_tok
                  << " greedy_match=" << (first_tok_match ? 1 : 0)
                  << " seq_match=" << (full_seq_match ? 1 : 0) << "\n";

        if (!first_rec) json << ",\n";
        first_rec = false;
        json << "    {\"prompt_tokens\":" << plen
             << ",\"cold_ttft_ms\":" << cold.ttft_ms
             << ",\"cold_nossd_ttft_ms\":" << cold_nossd.ttft_ms
             << ",\"cold_prompt_gpu_ms\":" << cold.metrics.prompt_ms
             << ",\"cold_snapshot_stage_ms\":" << cold_snapshot_ms
             << ",\"cold_ssd_overhead_pct\":" << cold_vs_nossd_overhead_pct
             << ",\"async_ssd_stage_tax_pct\":" << async_ssd_stage_overhead_pct
             << ",\"l1_ram_warm_ttft_ms\":" << l1_warm.ttft_ms
             << ",\"l1_cached_tokens\":" << l1_warm.metrics.cached_tokens
             << ",\"l2_ssd_warm_ttft_ms\":" << l2_warm.ttft_ms
             << ",\"l2_cached_tokens\":" << l2_warm.metrics.cached_tokens
             << ",\"ssd_load_ms\":" << l2_warm.metrics.ssd_load_ms
             << ",\"ssd_bytes\":" << l2_warm.metrics.ssd_read_bytes
             << ",\"ssd_gb_s\":" << gb_s
             << ",\"total_ssd_hits\":" << snap.ssd_cache_hits_total
             << ",\"expected_first_token\":" << expected_tok
             << ",\"l1_first_token\":" << l1_first_tok
             << ",\"l2_first_token\":" << l2_first_tok
             << ",\"greedy_first_token_match\":" << (first_tok_match ? "true" : "false")
             << ",\"full_sequence_match\":" << (full_seq_match ? "true" : "false") << "}";

        if (l2_warm.metrics.cached_tokens == 0 ||
            l2_warm.metrics.ssd_read_bytes == 0 ||
            l2_warm.metrics.ssd_load_ms <= 0.0 ||
            snap.ssd_cache_hits_total == 0 ||
            !first_tok_match) {
            std::cerr << "SSD BENCH VERIFICATION FAILED: cached_tokens=" << l2_warm.metrics.cached_tokens
                      << " ssd_bytes=" << l2_warm.metrics.ssd_read_bytes
                      << " ssd_load_ms=" << l2_warm.metrics.ssd_load_ms
                      << " total_ssd_hits=" << snap.ssd_cache_hits_total
                      << " first_tok_match=" << (first_tok_match ? 1 : 0) << "\n";
            return 6;
        }
    }
    json << "\n  ]\n}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

int run_g0_smoke(dynamo::Engine& engine) {
    dynamo::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 16;
    sp.min_tokens = 1;
    auto prompt = make_synthetic_prompt(32, 7);
    const RunOutcome r = run_sync_request(engine, 1, std::move(prompt), sp);
    if (r.finish == dynamo::FinishReason::Error || r.generated_tokens == 0) {
        std::cerr << "G0 smoke generation failed: " << r.error << "\n";
        return 5;
    }
    const auto info = engine.server_info();
    const auto snap = engine.metrics_snapshot();
    std::cout << "G0 SMOKE PASS model=" << info.model_id
              << " tier=" << info.weight_tier
              << " draft=" << info.draft_tier
              << " gen=" << r.generated_tokens
              << " decode_tok_s=" << std::fixed << std::setprecision(1) << r.decode_tok_s
              << " gpu_steps=" << snap.gpu_step_count << "\n";
    return 0;
}

// Batch tap-dump: ONE engine load, many prompts -> `<out>/shard_%04zu/`. `Engine::dump_taps` acquires a fresh KV/DeltaNet
// slot per call and releases it before returning, so no state leaks between prompts. A bad prompt (too long, tokenizer
// error, engine error) is reported, its partial shard removed, and the batch continues; rc != 0 only if no shard
// succeeded or a hard I/O error occurs.
int run_tap_dump_batch(dynamo::Engine& engine, const BenchCli& cli) {
    if (!cli.prompts_file.empty() && !cli.prompt_tokens_file.empty()) {
        std::cerr << "--prompts-file and --prompt-tokens-file are mutually exclusive\n";
        return 2;
    }
    const bool tokens_only = cli.prompts_file.empty();
    const std::string& in_path = tokens_only ? cli.prompt_tokens_file : cli.prompts_file;
    std::ifstream in(in_path);
    if (!in) {
        std::cerr << "tap-dump batch: cannot open " << in_path << "\n";
        return 2;
    }
    const uint32_t top_k = cli.top_k_explicit ? cli.top_k : 64u;
    const size_t min_tokens = cli.min_prompt_tokens > 0 ? cli.min_prompt_tokens : 17u;

    std::unique_ptr<dynamo::Tokenizer> tokenizer;  // created lazily on the first text prompt
    auto ensure_tokenizer = [&]() -> bool {
        if (tokenizer) return true;
        if (cli.engine_cfg.tokenizer_dir.empty()) {
            std::cerr << "tap-dump batch: text prompts need --tokenizer-dir <dir> (or use token-id prompts)\n";
            return false;
        }
        dynamo::BundleInfo binfo;
        dynamo::Status st = dynamo::ModelRegistry::peek_bundle(cli.engine_cfg.model_path, &binfo);
        const dynamo::ModelBackend* be = st.ok() ? dynamo::ModelRegistry::find(binfo.family) : nullptr;
        if (be == nullptr) {
            std::cerr << "tap-dump batch: cannot resolve model backend for tokenizer: " << st.message << "\n";
            return false;
        }
        st = be->create_tokenizer(cli.engine_cfg.tokenizer_dir, binfo, &tokenizer);
        if (!st.ok() || !tokenizer) {
            std::cerr << "tap-dump batch: tokenizer load failed: " << st.message << "\n";
            tokenizer.reset();
            return false;
        }
        return true;
    };

    const std::filesystem::path out_root(cli.out_dir);
    std::error_code ec;
    std::filesystem::create_directories(out_root, ec);
    if (ec) {
        std::cerr << "tap-dump batch: create_directories(" << cli.out_dir << ") failed: " << ec.message() << "\n";
        return 5;
    }

    const auto t_all = Clock::now();
    size_t line_no = 0, ok_shards = 0, skipped = 0, failed = 0, total_tokens = 0;
    std::string line;
    while (std::getline(in, line)) {
        const size_t shard_idx = line_no++;  // shard index == 0-based line index, so reruns / gaps stay aligned
        // Strip CR and skip blank lines (blank lines do not consume a shard index).
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        size_t first = 0;
        while (first < line.size() && (line[first] == ' ' || line[first] == '\t')) ++first;
        if (first == line.size()) { --line_no; continue; }

        char shard_name[32];
        std::snprintf(shard_name, sizeof(shard_name), "shard_%04zu", shard_idx);
        const std::filesystem::path shard_dir = out_root / shard_name;
        if (cli.skip_existing && std::filesystem::exists(shard_dir / "manifest.json")) {
            ++skipped;
            continue;
        }

        std::vector<int32_t> prompt;
        bool parsed = false;
        if (tokens_only) {
            parsed = parse_token_line(line, &prompt);
        } else if (line[first] == '{') {
            BatchPrompt bp;
            if (parse_prompt_json_line(line, &bp)) {
                if (bp.has_tokens) {
                    prompt = std::move(bp.tokens);
                    parsed = true;
                } else if (ensure_tokenizer()) {
                    parsed = tokenizer->encode(bp.text, true, &prompt).ok();
                } else {
                    return 2;
                }
            }
        } else if (ensure_tokenizer()) {
            parsed = tokenizer->encode(line, true, &prompt).ok();
        } else {
            return 2;
        }
        if (!parsed) {
            std::cerr << "[tap-dump " << shard_name << "] FAILED to parse/tokenize input line " << (shard_idx + 1) << "\n";
            ++failed;
            continue;
        }
        if (cli.max_prompt_tokens > 0 && prompt.size() > cli.max_prompt_tokens) prompt.resize(cli.max_prompt_tokens);
        const bool neg = std::any_of(prompt.begin(), prompt.end(), [](int32_t t) { return t < 0; });
        if (neg || prompt.size() < min_tokens) {
            std::cerr << "[tap-dump " << shard_name << "] skipped: "
                      << (neg ? "negative token id" : "fewer than min-prompt-tokens") << " (tokens=" << prompt.size()
                      << ")\n";
            ++skipped;
            continue;
        }

        const auto t0 = Clock::now();
        const dynamo::Status st = engine.dump_taps(prompt, top_k, shard_dir.string());
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!st.ok()) {
            std::cerr << "[tap-dump " << shard_name << "] FAILED tokens=" << prompt.size() << ": " << st.message << "\n";
            std::filesystem::remove_all(shard_dir, ec);  // never leave a half-written shard for the trainer
            ++failed;
            continue;
        }
        ++ok_shards;
        total_tokens += prompt.size();
        std::cout << "[tap-dump " << shard_name << "] tokens=" << prompt.size() << " elapsed_ms=" << std::fixed
                  << std::setprecision(1) << ms << " tok_s="
                  << (ms > 0.0 ? 1000.0 * static_cast<double>(prompt.size()) / ms : 0.0) << std::endl;
    }
    const double total_s = std::chrono::duration<double>(Clock::now() - t_all).count();
    std::cout << "TAP DUMP BATCH " << (ok_shards > 0 ? "PASS" : "FAIL") << " shards_ok=" << ok_shards
              << " skipped=" << skipped << " failed=" << failed << " tokens=" << total_tokens << " top_k=" << top_k
              << " elapsed_s=" << std::fixed << std::setprecision(1) << total_s << " tok_s="
              << (total_s > 0.0 ? static_cast<double>(total_tokens) / total_s : 0.0) << " out=" << cli.out_dir << "\n";
    if (ok_shards == 0 && skipped == 0) return 5;
    return failed > 0 && ok_shards == 0 ? 5 : 0;
}

// `--mode gen-dump`: greedy (or `--temp`) generation over a prompt file; writes the generated token ids per prompt
// (`--out <tokens.jsonl>`, deterministic: no timing) so a spec-off run can be diffed 0-bit against a spec-on run, and
// prints per-prompt decode tok/s + speculative acceptance. Chat prompts are cut right after the first
// `<|im_start|>assistant\n` so the model writes its own answer (the distribution a drafter actually drafts).
int run_gen_dump(dynamo::Engine& engine, const BenchCli& cli) {
    if (cli.prompts_file.empty() || cli.out_dir.empty()) {
        std::cerr << "--mode gen-dump requires --prompts-file <jsonl> and --out <tokens.jsonl>\n";
        return 2;
    }
    std::ifstream in(cli.prompts_file);
    if (!in) {
        std::cerr << "gen-dump: cannot open " << cli.prompts_file << "\n";
        return 2;
    }
    std::unique_ptr<dynamo::Tokenizer> tokenizer;
    if (cli.engine_cfg.tokenizer_dir.empty()) {
        std::cerr << "gen-dump: --tokenizer-dir is required\n";
        return 2;
    }
    {
        dynamo::BundleInfo binfo;
        dynamo::Status st = dynamo::ModelRegistry::peek_bundle(cli.engine_cfg.model_path, &binfo);
        const dynamo::ModelBackend* be = st.ok() ? dynamo::ModelRegistry::find(binfo.family) : nullptr;
        if (be == nullptr || !(st = be->create_tokenizer(cli.engine_cfg.tokenizer_dir, binfo, &tokenizer)).ok()) {
            std::cerr << "gen-dump: tokenizer load failed: " << st.message << "\n";
            return 2;
        }
    }
    std::ofstream tok_out(cli.out_dir, std::ios::trunc);
    if (!tok_out) {
        std::cerr << "gen-dump: cannot write " << cli.out_dir << "\n";
        return 2;
    }
    const std::string marker = "<|im_start|>assistant\n";
    dynamo::SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed = cli.seed;
    sp.has_seed = true;
    sp.max_tokens = cli.gen_tokens;
    sp.min_tokens = cli.gen_tokens;
    const size_t max_prompts = cli.max_prompt_count > 0 ? cli.max_prompt_count : SIZE_MAX;

    std::string line;
    size_t n = 0;
    uint64_t sum_prop = 0, sum_acc = 0, sum_steps = 0, sum_gen = 0;
    double sum_decode_ms = 0.0;
    uint64_t req_id = 1;
    while (n < max_prompts && std::getline(in, line)) {
        BatchPrompt bp;
        if (line.empty() || !parse_prompt_json_line(line, &bp) || bp.has_tokens) continue;
        const size_t cut = bp.text.find(marker);
        if (cut != std::string::npos) bp.text.resize(cut + marker.size());
        std::vector<int32_t> prompt;
        if (!tokenizer->encode(bp.text, true, &prompt).ok() || prompt.empty()) continue;
        if (cli.max_prompt_tokens > 0 && prompt.size() > cli.max_prompt_tokens) prompt.resize(cli.max_prompt_tokens);
        const size_t plen = prompt.size();
        const RunOutcome r = run_sync_request(engine, req_id++, std::move(prompt), sp);
        if (r.finish == dynamo::FinishReason::Error) {
            std::cerr << "gen-dump prompt " << n << " failed: " << r.error << "\n";
            return 5;
        }
        const SpecTelemetry st =
            compute_spec_telemetry(r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);
        tok_out << "{\"i\":" << n << ",\"prompt_tokens\":" << plen << ",\"tokens\":[";
        for (size_t k = 0; k < r.token_ids.size(); ++k) tok_out << (k ? "," : "") << r.token_ids[k];
        tok_out << "]}\n";
        std::cout << "[gen-dump " << n << "] prompt=" << plen << " gen=" << r.generated_tokens << std::fixed
                  << std::setprecision(1) << " decode=" << r.decode_tok_s << "tok/s" << std::setprecision(2)
                  << " accept_len=" << st.effective_tok_per_step << " spec_acc=" << st.spec_accepted << "/"
                  << st.spec_proposed << " steps=" << st.spec_steps << "\n";
        if (n > 0) {  // prompt 0 is warmup for decode-speed aggregation
            sum_prop += st.spec_proposed;
            sum_acc += st.spec_accepted;
            sum_steps += st.spec_steps;
            sum_gen += r.generated_tokens;
            sum_decode_ms += r.decode_tok_s > 0.0 ? 1000.0 * static_cast<double>(r.generated_tokens - 1) / r.decode_tok_s : 0.0;
        }
        ++n;
    }
    const SpecTelemetry agg = compute_spec_telemetry(static_cast<uint32_t>(sum_prop), static_cast<uint32_t>(sum_acc),
                                                     static_cast<uint32_t>(sum_steps));
    std::cout << "GEN DUMP PASS prompts=" << n << " gen_tokens=" << sum_gen << std::fixed << std::setprecision(1)
              << " agg_decode_tok_s=" << (sum_decode_ms > 0.0 ? 1000.0 * static_cast<double>(sum_gen) / sum_decode_ms : 0.0)
              << std::setprecision(3) << " avg_accept=" << agg.avg_accept
              << " effective_tok_per_step=" << agg.effective_tok_per_step << " out=" << cli.out_dir << "\n";
    return n > 0 ? 0 : 5;
}

// `--mode nd16-rollout-dump` (P6T): ONE engine load, one `nd16_rollout_v1` shard per prompt line
// (`<out>/shard_%04zu/`, index == 0-based line index like tap-dump batch, so `--skip-existing` reruns stay aligned).
// A prompt that fails (tokenizer, engine error) or whose generation took no ND16 spec step is reported, its partial
// shard removed, and the batch continues; rc != 0 only if no shard was written or skipped.
int run_nd16_rollout_dump(dynamo::Engine& engine, const BenchCli& cli) {
    if (cli.prompts_file.empty() || cli.out_dir.empty()) {
        std::cerr << "--mode nd16-rollout-dump requires --prompts-file <jsonl|txt> and --out <dir>\n";
        return 2;
    }
    if (engine.family() != dynamo::ModelFamily::Qwen4) {
        std::cerr << "--mode nd16-rollout-dump: Qwen4 bundles only\n";
        return 2;
    }
    auto& q4 = static_cast<dynamo::qwen4::Qwen4Engine&>(engine);
    std::ifstream in(cli.prompts_file);
    if (!in) {
        std::cerr << "nd16-rollout-dump: cannot open " << cli.prompts_file << "\n";
        return 2;
    }
    const uint32_t gen = cli.gen_tokens;
    const size_t min_tokens = cli.min_prompt_tokens > 0 ? cli.min_prompt_tokens : 1u;
    std::unique_ptr<dynamo::Tokenizer> tokenizer;  // created lazily on the first text prompt
    auto ensure_tokenizer = [&]() -> bool {
        if (tokenizer) return true;
        if (cli.engine_cfg.tokenizer_dir.empty()) {
            std::cerr << "nd16-rollout-dump: text prompts need --tokenizer-dir <dir> (or use token-id prompts)\n";
            return false;
        }
        dynamo::BundleInfo binfo;
        dynamo::Status st = dynamo::ModelRegistry::peek_bundle(cli.engine_cfg.model_path, &binfo);
        const dynamo::ModelBackend* be = st.ok() ? dynamo::ModelRegistry::find(binfo.family) : nullptr;
        if (be == nullptr || !(st = be->create_tokenizer(cli.engine_cfg.tokenizer_dir, binfo, &tokenizer)).ok() ||
            !tokenizer) {
            std::cerr << "nd16-rollout-dump: tokenizer load failed: " << st.message << "\n";
            tokenizer.reset();
            return false;
        }
        return true;
    };
    const std::filesystem::path out_root(cli.out_dir);
    std::error_code ec;
    std::filesystem::create_directories(out_root, ec);
    if (ec) {
        std::cerr << "nd16-rollout-dump: create_directories(" << cli.out_dir << ") failed: " << ec.message() << "\n";
        return 5;
    }

    const auto t_all = Clock::now();
    size_t line_no = 0, ok_shards = 0, skipped = 0, failed = 0, total_samples = 0, total_gen = 0;
    uint64_t total_steps = 0, total_acc = 0;
    std::string line;
    while (std::getline(in, line)) {
        const size_t shard_idx = line_no++;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        size_t first = 0;
        while (first < line.size() && (line[first] == ' ' || line[first] == '\t')) ++first;
        if (first == line.size()) { --line_no; continue; }

        char shard_name[32];
        std::snprintf(shard_name, sizeof(shard_name), "shard_%04zu", shard_idx);
        const std::filesystem::path shard_dir = out_root / shard_name;
        if (cli.skip_existing && std::filesystem::exists(shard_dir / "manifest.json")) {
            ++skipped;
            continue;
        }
        std::vector<int32_t> prompt;
        bool parsed = false;
        if (line[first] == '{') {
            BatchPrompt bp;
            if (parse_prompt_json_line(line, &bp)) {
                if (bp.has_tokens) {
                    prompt = std::move(bp.tokens);
                    parsed = true;
                } else if (ensure_tokenizer()) {
                    parsed = tokenizer->encode(bp.text, true, &prompt).ok();
                } else {
                    return 2;
                }
            }
        } else if (ensure_tokenizer()) {
            parsed = tokenizer->encode(line, true, &prompt).ok();
        } else {
            return 2;
        }
        if (!parsed || prompt.empty()) {
            std::cerr << "[nd16-rollout " << shard_name << "] FAILED to parse/tokenize input line " << (shard_idx + 1)
                      << "\n";
            ++failed;
            continue;
        }
        if (cli.max_prompt_tokens > 0 && prompt.size() > cli.max_prompt_tokens) prompt.resize(cli.max_prompt_tokens);
        const bool neg = std::any_of(prompt.begin(), prompt.end(), [](int32_t t) { return t < 0; });
        if (neg || prompt.size() < min_tokens) {
            std::cerr << "[nd16-rollout " << shard_name << "] skipped: "
                      << (neg ? "negative token id" : "fewer than min-prompt-tokens") << " (tokens=" << prompt.size()
                      << ")\n";
            ++skipped;
            continue;
        }
        const auto t0 = Clock::now();
        dynamo::qwen4::Qwen4Engine::Nd16RolloutStats rs{};
        const dynamo::Status st = q4.dump_nd16_rollout(prompt, gen, shard_dir.string(), &rs);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (!st.ok()) {
            std::filesystem::remove_all(shard_dir, ec);  // never leave a half-written shard for the trainer
            if (st.code == dynamo::ErrorCode::Unsupported && rs.prompt_tokens > 0) {
                std::cerr << "[nd16-rollout " << shard_name << "] skipped: " << st.message << "\n";
                ++skipped;
                continue;
            }
            std::cerr << "[nd16-rollout " << shard_name << "] FAILED tokens=" << prompt.size() << ": " << st.message
                      << "\n";
            ++failed;
            continue;
        }
        ++ok_shards;
        total_samples += rs.samples;
        total_gen += rs.gen_tokens;
        total_steps += rs.spec_steps;
        total_acc += rs.spec_accepted;
        std::cout << "[nd16-rollout " << shard_name << "] prompt=" << rs.prompt_tokens << " gen=" << rs.gen_tokens
                  << " samples=" << rs.samples << " depth=" << rs.depth << " accept_len=" << std::fixed
                  << std::setprecision(2)
                  << (rs.spec_steps > 0 ? 1.0 + double(rs.spec_accepted) / double(rs.spec_steps) : 0.0)
                  << " elapsed_ms=" << std::setprecision(1) << ms << std::endl;
    }
    const double total_s = std::chrono::duration<double>(Clock::now() - t_all).count();
    std::cout << "ND16 ROLLOUT DUMP " << (ok_shards > 0 || skipped > 0 ? "PASS" : "FAIL") << " shards_ok=" << ok_shards
              << " skipped=" << skipped << " failed=" << failed << " samples=" << total_samples
              << " gen_tokens=" << total_gen << " avg_accept_len=" << std::fixed << std::setprecision(3)
              << (total_steps > 0 ? 1.0 + double(total_acc) / double(total_steps) : 0.0) << " elapsed_s="
              << std::setprecision(1) << total_s << " out=" << cli.out_dir << "\n";
    return (ok_shards > 0 || skipped > 0) ? 0 : 5;
}

int run_tap_dump(dynamo::Engine& engine, const BenchCli& cli) {
    if (cli.out_dir.empty()) {
        std::cerr << "--mode tap-dump requires --out <dir>\n";
        return 2;
    }
    if (!cli.prompts_file.empty() || !cli.prompt_tokens_file.empty()) {
        return run_tap_dump_batch(engine, cli);
    }
    std::vector<int32_t> prompt;
    if (!cli.prompt_ids.empty()) {
        prompt = cli.prompt_ids;
    } else {
        if (cli.tap_prompt_len == 0) {
            std::cerr << "--prompt-len must be > 0\n";
            return 2;
        }
        prompt = make_synthetic_prompt(cli.tap_prompt_len, cli.seed);
    }
    const uint32_t top_k = cli.top_k_explicit ? cli.top_k : 64u;
    const auto t0 = Clock::now();
    const dynamo::Status st = engine.dump_taps(prompt, top_k, cli.out_dir);
    if (!st.ok()) {
        std::cerr << "tap-dump failed: " << st.message << "\n";
        return 5;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::cout << "TAP DUMP PASS tokens=" << prompt.size()
              << " top_k=" << top_k
              << " elapsed_ms=" << std::fixed << std::setprecision(2) << ms
              << " out=" << cli.out_dir << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        BenchCli cli = parse_cli(argc, argv);
        if (cli.mode == "info") {
            if (std::filesystem::exists(cli.engine_cfg.model_path) && file_is_fitq(cli.engine_cfg.model_path)) {
                return run_info_fitq(cli.engine_cfg.model_path, cli.engine_cfg.verify_fitq_payload);
            }
            return run_info_mode(cli.engine_cfg.model_path);
        }
        if (cli.mode == "nax-probe") {
            return run_nax_probe(cli.engine_cfg);
        }
        if (!cli.spec_explicit) {
            // Same resolution as dynamo-serve (main_serve.cpp): the backend's default_spec when no spec flag was
            // given (Inkling2: Cascade == the EngineConfig default; Qwen4: Mtp).
            dynamo::BundleInfo binfo;
            if (dynamo::ModelRegistry::peek_bundle(cli.engine_cfg.model_path, &binfo).ok()) {
                const dynamo::ModelBackend* be = dynamo::ModelRegistry::find(binfo.family);
                dynamo::ModelDefaults defs;
                if (be != nullptr && be->defaults(binfo, &defs).ok()) cli.engine_cfg.spec.mode = defs.default_spec;
            }
        }

        std::unique_ptr<dynamo::Engine> engine;
        const dynamo::Status c_st = dynamo::Engine::create(cli.engine_cfg, &engine);
        if (!c_st.ok() || !engine) {
            std::cerr << "Engine::create failed: " << c_st.message << "\n";
            return 4;
        }
        const dynamo::Status s_st = engine->start();
        if (!s_st.ok()) {
            std::cerr << "Engine::start failed: " << s_st.message << "\n";
            return 4;
        }

        int rc = 0;
        if (cli.mode == "speed") {
            rc = cli.abba ? run_speed_abba(*engine, cli) : run_speed_sweep(*engine, cli);
        } else if (cli.mode == "golden-dump") {
            rc = run_golden_dump(*engine, cli);
        } else if (cli.mode == "ssd-bench") {
            rc = run_ssd_bench(engine, cli);
        } else if (cli.mode == "g0") {
            rc = run_g0_smoke(*engine);
        } else if (cli.mode == "tap-dump") {
            rc = run_tap_dump(*engine, cli);
        } else if (cli.mode == "gen-dump") {
            rc = run_gen_dump(*engine, cli);
        } else if (cli.mode == "nd16-rollout-dump") {
            rc = run_nd16_rollout_dump(*engine, cli);
        } else {
            std::cerr << "Unknown --mode: " << cli.mode << "\n";
            rc = 2;
        }
        if (engine) {
            engine->stop();
        }
        return rc;
    } catch (const std::exception& ex) {
        std::cerr << "dynamo-bench error: " << ex.what() << "\n";
        return 2;
    }
}

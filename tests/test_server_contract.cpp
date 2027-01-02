// tests/test_server_contract.cpp — Module 6 (`dynamo_server`) OpenAI / localeval / Prometheus contract suite.
//
// Fully hermetic (no checkpoint): a byte-level MockTokenizer (ids 0..255 = bytes, Inkling control literals as
// specials), a recording MockChatTemplate, a recording ParserFactory (wrapping the real Inkling2 parser) and a
// MockEngine drive a live HttpServer on an ephemeral port. Verifies:
//   1. Prometheus serializer: v0.18.0 `vllm:*` lines byte-identical, `vllm:spec_decode_*` omitted when spec is
//      off, `dynamo_model_info{family,format}` appended last (v2).
//   2. Every v0.18.0 endpoint: /health, /v1/models (max_model_len), /metrics, /slots, /server_info (+ DFlash2
//      env surfacing), /props, /version, /v1/chat/completions (SSE + non-streaming, tool calls, cached_tokens,
//      usage/timings, response_format grammar validation, logit_bias), /v1/completions (list[int] prompt_logprobs),
//      keep-alive reuse and 16-way concurrency.
//   3. v2 additions: `model_family` / `bundle_format_version` on /server_info and /props (engine value, else
//      launch-meta fallback), `build_info` default, template-driven `encode_chat` + `ChatRenderOptions`
//      forwarding (`enable_thinking`), ParserFactory receives `starts_in_reasoning`, fallback when the factory is
//      empty.
//   4. Optional live `localeval` client check when DYNAMO_LOCALEVAL_PYTHON is set.

#include "dynamo/engine.hpp"
#include "dynamo/tokenizer.hpp"
#include "server/server_internal.hpp"
#include "tokenizer/tokenizer_internal.hpp"

#include "armature/cache_handles.hpp"
#include "armature/morph_spec.hpp"

#include <fmt/format.h>
#include <simdjson.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fmt::print(stderr, "FAIL [{}:{}]: {}\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define CHECK_EQ(a, b)                                                                   \
    do {                                                                                 \
        auto _va = (a);                                                                  \
        auto _vb = (b);                                                                  \
        if (!(_va == _vb)) {                                                             \
            fmt::print(stderr, "FAIL [{}:{}]: {} != {} (got '{}' vs '{}')\n",            \
                       __FILE__, __LINE__, #a, #b, _va, _vb);                            \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

// ============================================================================
// Byte-level MockTokenizer (no VocabFastView: exercises every generic fallback path)
// ============================================================================
constexpr int32_t kFirstSpecial = 1000;
const std::vector<std::string> kSpecials = {
    "<|endoftext|>", "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
    "<|content_text|>", "<|content_model_end_sampling|>", "<|content_thinking|>", "<|end_message|>",
    "<|content_tool_error|>", "<|content_xml|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
};

class MockTokenizer final : public dynamo::Tokenizer {
public:
    MockTokenizer() {
        ids_.eos = id_of("<|content_model_end_sampling|>");
        ids_.pad = id_of("<|endoftext|>");
        ids_.stop_ids = {ids_.eos};
    }
    std::string kind() const override { return dynamo::tokenizer_kind_name(dynamo::TokenizerKind::InklingTiktokenO200k); }
    uint32_t vocab_size_real() const noexcept override {
        return static_cast<uint32_t>(kFirstSpecial + static_cast<int32_t>(kSpecials.size()));
    }
    const dynamo::SpecialTokenIds& special_ids() const noexcept override { return ids_; }
    int32_t eos_token_id() const noexcept override { return ids_.eos; }
    int32_t pad_token_id() const noexcept override { return ids_.pad; }

    dynamo::Status encode(std::string_view text, bool allow_special, std::vector<int32_t>* out) const override {
        out->clear();
        size_t i = 0;
        while (i < text.size()) {
            if (allow_special) {
                bool matched = false;
                for (size_t k = 0; k < kSpecials.size(); ++k) {
                    if (text.substr(i, kSpecials[k].size()) == kSpecials[k]) {
                        out->push_back(kFirstSpecial + static_cast<int32_t>(k));
                        i += kSpecials[k].size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            out->push_back(static_cast<uint8_t>(text[i++]));
        }
        return dynamo::Status::Ok();
    }
    std::string decode(const int32_t* ids, size_t n, bool skip_special) const override {
        std::string out;
        for (size_t i = 0; i < n; ++i) {
            if (skip_special && ids[i] >= kFirstSpecial) continue;
            out += token_piece(ids[i]);
        }
        return out;
    }
    std::string token_piece(int32_t id) const override {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        if (id >= 256 && id < kFirstSpecial) return fmt::format("<t{}>", id);  // filler, never produced by encode
        if (id >= kFirstSpecial && static_cast<uint32_t>(id) < vocab_size_real()) {
            return kSpecials[static_cast<size_t>(id - kFirstSpecial)];
        }
        return {};
    }
    std::optional<int32_t> special_token_id(std::string_view lit) const override {
        for (size_t k = 0; k < kSpecials.size(); ++k) {
            if (kSpecials[k] == lit) return kFirstSpecial + static_cast<int32_t>(k);
        }
        return std::nullopt;
    }
    static int32_t id_of(std::string_view lit) {
        for (size_t k = 0; k < kSpecials.size(); ++k) {
            if (kSpecials[k] == lit) return kFirstSpecial + static_cast<int32_t>(k);
        }
        return -1;
    }

private:
    dynamo::SpecialTokenIds ids_;
};

const int32_t kMsgModel     = MockTokenizer::id_of("<|message_model|>");
const int32_t kContentText  = MockTokenizer::id_of("<|content_text|>");
const int32_t kContentThink = MockTokenizer::id_of("<|content_thinking|>");
const int32_t kEndMessage   = MockTokenizer::id_of("<|end_message|>");
const int32_t kInvokeJson   = MockTokenizer::id_of("<|content_invoke_tool_json|>");
const int32_t kEos          = MockTokenizer::id_of("<|content_model_end_sampling|>");

// ============================================================================
// Recording MockChatTemplate: "<role>:<content>\n" per message as bytes.
// ============================================================================
class MockChatTemplate final : public dynamo::ChatTemplateRenderer {
public:
    explicit MockChatTemplate(const dynamo::Tokenizer& tok) : tok_(tok) {}

    dynamo::Status render(const std::vector<dynamo::ChatMessage>& msgs, const dynamo::ChatRenderOptions&,
                          std::string* out) const override {
        out->clear();
        for (const auto& m : msgs) *out += m.role + ":" + m.content + "\n";
        return dynamo::Status::Ok();
    }
    dynamo::Status encode_chat(const std::vector<dynamo::ChatMessage>& msgs, const dynamo::ChatRenderOptions& opts,
                               std::vector<int32_t>* out_ids, bool* out_starts) const override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            last_opts_ = opts;
            last_msgs_ = msgs;
            ++calls_;
        }
        if (opts.reasoning_effort_str && *opts.reasoning_effort_str == "bogus") {
            return dynamo::Status::Err(dynamo::ErrorCode::InvalidArgument, "Unknown reasoning_effort: bogus");
        }
        std::string text;
        (void)render(msgs, opts, &text);
        if (out_starts) *out_starts = starts_in_reasoning_.load();
        return tok_.encode(text, false, out_ids);
    }
    void set_starts_in_reasoning(bool v) { starts_in_reasoning_.store(v); }
    dynamo::ChatRenderOptions last_opts() const { std::lock_guard<std::mutex> l(mu_); return last_opts_; }
    std::vector<dynamo::ChatMessage> last_msgs() const { std::lock_guard<std::mutex> l(mu_); return last_msgs_; }
    int calls() const { std::lock_guard<std::mutex> l(mu_); return calls_; }

private:
    const dynamo::Tokenizer&                 tok_;
    std::atomic<bool>                        starts_in_reasoning_{false};
    mutable std::mutex                       mu_;
    mutable dynamo::ChatRenderOptions        last_opts_;
    mutable std::vector<dynamo::ChatMessage> last_msgs_;
    mutable int                              calls_ = 0;
};

// Recording ParserFactory state (factory wraps the real Inkling2 parser over the mock tokenizer).
struct FactoryLog {
    std::mutex        mu;
    int               calls = 0;
    std::vector<bool> starts;
};

// ============================================================================
// Minimal blocking HTTP/1.1 test client (keep-alive + chunked decoding)
// ============================================================================
struct RawHttpResponse {
    int         status = 0;
    std::string headers_raw;
    std::string body; // de-chunked if Transfer-Encoding: chunked
    std::vector<std::string> sse_events;
};

int connect_local(uint16_t port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, std::string_view data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool read_http_response(int fd, RawHttpResponse* out, std::string* leftover) {
    std::string buf = std::move(*leftover);
    leftover->clear();
    char tmp[4096];

    size_t hdr_end = std::string::npos;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
    }

    out->headers_raw = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = out->headers_raw.find(' ');
    if (sp1 == std::string::npos) return false;
    out->status = std::atoi(out->headers_raw.c_str() + sp1 + 1);

    std::string hdr_lower = out->headers_raw;
    std::transform(hdr_lower.begin(), hdr_lower.end(), hdr_lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    const bool is_chunked = (hdr_lower.find("transfer-encoding: chunked") != std::string::npos);
    if (is_chunked) {
        out->body.clear();
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                buf.append(tmp, static_cast<size_t>(n));
            }
            size_t chunk_sz = std::stoull(buf.substr(0, crlf), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (chunk_sz == 0) {
                while (buf.size() < 2) {
                    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (n <= 0) break;
                    buf.append(tmp, static_cast<size_t>(n));
                }
                if (buf.size() >= 2) buf.erase(0, 2);
                break;
            }
            while (buf.size() < chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                buf.append(tmp, static_cast<size_t>(n));
            }
            out->body.append(buf.data(), chunk_sz);
            buf.erase(0, chunk_sz + 2);
        }
        *leftover = std::move(buf);
    } else {
        size_t content_len = 0;
        size_t cl_pos = hdr_lower.find("content-length:");
        if (cl_pos != std::string::npos) {
            content_len = std::stoull(hdr_lower.substr(cl_pos + 15));
        }
        while (buf.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        out->body = buf.substr(0, content_len);
        buf.erase(0, content_len);
        *leftover = std::move(buf);
    }

    if (hdr_lower.find("text/event-stream") != std::string::npos) {
        std::istringstream iss(out->body);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) == 0) {
                std::string payload = line.substr(5);
                if (!payload.empty() && payload[0] == ' ') payload.erase(0, 1);
                out->sse_events.push_back(std::move(payload));
            }
        }
    }
    return true;
}

RawHttpResponse http_request(uint16_t port, std::string_view method, std::string_view path,
                             std::string_view body = "", std::string_view extra_headers = "") {
    RawHttpResponse resp;
    int fd = connect_local(port);
    if (fd < 0) return resp;
    std::string req = fmt::format(
        "{} {} HTTP/1.1\r\n"
        "Host: 127.0.0.1:{}\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: {}\r\n{}"
        "Connection: close\r\n\r\n{}",
        method, path, port, body.size(), extra_headers, body);
    if (send_all(fd, req)) {
        std::string leftover;
        read_http_response(fd, &resp, &leftover);
    }
    ::close(fd);
    return resp;
}

// ============================================================================
// MockEngine
// ============================================================================
class MockEngine : public dynamo::Engine {
public:
    dynamo::ModelFamily family() const noexcept override { return dynamo::ModelFamily::Inkling2; }
    dynamo::Status start() override { return dynamo::Status::Ok(); }
    void stop() override {}
    bool is_ready() const noexcept override { return ready_.load(); }

    void set_ready(bool r) { ready_.store(r); }
    void set_spec_enabled(bool e) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.spec_enabled = e;
        info_.spec_mode = e ? "cascade" : "off";
    }
    // Spec mode by CLI name (`dflash2`, `suffix+dflash2`, ...); "off" disables spec counters.
    void set_spec_mode(const std::string& mode) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.spec_enabled = (mode != "off");
        info_.spec_mode = mode;
    }
    void set_cached_tokens(uint32_t c) {
        std::lock_guard<std::mutex> lock(mu_);
        cached_tokens_next_ = c;
    }
    void set_next_output_tokens(std::vector<int32_t> toks, dynamo::FinishReason fr) {
        std::lock_guard<std::mutex> lock(mu_);
        next_output_tokens_ = std::move(toks);
        next_finish_reason_ = fr;
    }
    void set_family_info(std::string fam, uint32_t ver) {
        std::lock_guard<std::mutex> lock(mu_);
        info_.model_family = std::move(fam);
        info_.bundle_format_version = ver;
    }
    void set_auto_tune_json(std::string json) {
        std::lock_guard<std::mutex> lock(mu_);
        info_.auto_tune_json = std::move(json);
    }
    // Never produce tokens; finish only once the server raises the request's cancel flag.
    void set_hang_until_cancel(bool v) { hang_.store(v); }
    int cancels_seen() const { return cancels_->load(); }
    dynamo::GenerationRequest last_request() const {
        std::lock_guard<std::mutex> lock(mu_);
        return last_req_;
    }

    dynamo::Status submit(dynamo::GenerationRequest req, dynamo::TokenCallback on_event) override {
        std::vector<int32_t> out_toks;
        dynamo::FinishReason fr = dynamo::FinishReason::Stop;
        uint32_t cached = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            last_req_ = req;
            out_toks = next_output_tokens_;
            fr = next_finish_reason_;
            cached = cached_tokens_next_;
            metrics_.prompt_tokens_total += req.prompt_tokens.size();
            metrics_.generation_tokens_total += out_toks.size();
            metrics_.prefix_cache_queries_tot += req.prompt_tokens.size();
            metrics_.prefix_cache_hits_total += cached;
            if (metrics_.spec_enabled) {
                metrics_.spec_draft_tokens_total += 12;
                metrics_.spec_accepted_total += 9;
                metrics_.spec_drafts_total += 3;
                metrics_.dflash2_draft_tokens_tot += 8;
                metrics_.dflash2_accepted_tot += 5;
            }
        }
        if (hang_.load()) {
            std::thread([on_event = std::move(on_event), cancel = req.cancel_flag, seen = cancels_]() {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (cancel && !cancel->load() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                if (cancel && cancel->load()) seen->fetch_add(1);
                dynamo::TokenStreamEvent ev;
                ev.finish_reason = dynamo::FinishReason::Cancelled;
                on_event(ev);
            }).detach();
            return dynamo::Status::Ok();
        }
        // Dispatch asynchronously on a short-lived thread to exercise real async SSE streaming.
        std::thread([req_prompt_n = static_cast<uint32_t>(req.prompt_tokens.size()),
                     out_toks = std::move(out_toks), fr, cached,
                     on_event = std::move(on_event), cancel = req.cancel_flag]() {
            for (size_t i = 0; i < out_toks.size(); ++i) {
                if (cancel && cancel->load()) break;
                dynamo::TokenStreamEvent ev;
                ev.token_ids.push_back(out_toks[i]);
                if (i + 1 == out_toks.size()) {
                    ev.finish_reason = fr;
                    ev.metrics.prompt_tokens = req_prompt_n;
                    ev.metrics.cached_tokens = cached;
                    ev.metrics.completion_tokens = static_cast<uint32_t>(out_toks.size());
                    ev.metrics.prompt_ms = 12.5;
                    ev.metrics.decode_ms = 40.0;
                }
                on_event(ev);
            }
            if (out_toks.empty()) {
                dynamo::TokenStreamEvent ev;
                ev.finish_reason = fr;
                ev.metrics.prompt_tokens = req_prompt_n;
                ev.metrics.cached_tokens = cached;
                on_event(ev);
            }
        }).detach();
        return dynamo::Status::Ok();
    }

    dynamo::Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                        dynamo::PromptLogprobsResult* out) override {
        out->prompt_token_ids = prompt_tokens;
        out->rows.clear();
        out->rows.resize(prompt_tokens.size());
        out->eval_ms = 5.25;
        for (size_t j = 1; j < prompt_tokens.size(); ++j) {
            auto& row = out->rows[j];
            bool saw_actual = false;
            for (uint32_t r = 0; r < top_k; ++r) {
                int32_t tid = static_cast<int32_t>(r);
                row.push_back({tid, -0.1f * static_cast<float>(r + 1), static_cast<int32_t>(r + 1)});
                if (tid == prompt_tokens[j]) saw_actual = true;
            }
            if (!saw_actual) row.push_back({prompt_tokens[j], -8.5f, static_cast<int32_t>(top_k + 5)});
        }
        return dynamo::Status::Ok();
    }

    dynamo::Status set_runtime_ab_flags(bool spec_enabled, bool, float) override {
        set_spec_enabled(spec_enabled);
        return dynamo::Status::Ok();
    }
    dynamo::PrometheusSnapshot metrics_snapshot() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return metrics_;
    }
    std::vector<dynamo::SlotStatus> slots_status() const override {
        return {{0, false, 65536, 0, 0, 0}, {1, false, 65536, 0, 0, 0}};
    }
    dynamo::ServerInfo server_info() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return info_;
    }

private:
    std::atomic<bool> ready_{true};
    std::atomic<bool> hang_{false};
    std::shared_ptr<std::atomic<int>> cancels_ = std::make_shared<std::atomic<int>>(0);
    mutable std::mutex mu_;
    dynamo::GenerationRequest last_req_;
    std::vector<int32_t> next_output_tokens_;
    dynamo::FinishReason next_finish_reason_ = dynamo::FinishReason::Stop;
    uint32_t cached_tokens_next_ = 0;
    dynamo::PrometheusSnapshot metrics_ = [] {
        dynamo::PrometheusSnapshot s;
        s.spec_enabled = false;
        s.kv_pages_total = 1024;
        return s;
    }();
    dynamo::ServerInfo info_ = [] {
        dynamo::ServerInfo i;
        i.model_id = "inkling-2-mini";
        i.model_root = "/models/inkling-2-mini-p12.dynamo";
        i.system_fingerprint = "dynamo-test-p12-plain";
        i.git_sha = "f9b5f89";
        i.weight_tier = "p12";
        i.draft_tier = "bf16";
        i.kv_dtype = "bf16";
        i.spec_mode = "off";
        i.model_family = "inkling2";
        i.bundle_format_version = 1;
        i.max_model_len = 65536;
        i.max_num_seqs = 16;
        i.prefill_chunk = 2048;
        i.busy_chunk = 2048;
        i.spec_max_k = 7;
        i.ssd_cache_on = false;
        return i;
    }();
};

// A backend with every optional hook: full A/B flag state, a MorphSessionCorpus and (optionally) its own
// cache-handle registry.
class WowEngine final : public MockEngine {
public:
    dynamo::Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override {
        {
            std::lock_guard<std::mutex> lock(flags_mu_);
            flags_ = {spec_enabled, head_screen_enabled, cut_override};
            sets_.push_back(flags_);
        }
        set_spec_enabled(spec_enabled);
        // Fails after applying, like a partial multi-replica update.
        if (spec_enabled && fail_next_enable_.exchange(false)) {
            return dynamo::Status::Err(dynamo::ErrorCode::BackendError, "injected enable failure");
        }
        return dynamo::Status::Ok();
    }
    armature::RuntimeAbFlags runtime_ab_flags() const override {
        std::lock_guard<std::mutex> lock(flags_mu_);
        return flags_;
    }
    armature::cache::MorphSessionCorpus*  morph_corpus() noexcept override { return &corpus_; }
    armature::cache::CacheHandleRegistry* cache_handles() noexcept override { return own_handles_; }

    void use_own_handles(armature::cache::CacheHandleRegistry* reg) { own_handles_ = reg; }
    void fail_next_enable() { fail_next_enable_.store(true); }
    std::vector<armature::RuntimeAbFlags> take_sets() {
        std::lock_guard<std::mutex> lock(flags_mu_);
        return std::exchange(sets_, {});
    }

private:
    mutable std::mutex                    flags_mu_;
    armature::RuntimeAbFlags              flags_{false, true, -1.0f};
    std::vector<armature::RuntimeAbFlags> sets_;
    std::atomic<bool>                     fail_next_enable_{false};
    armature::cache::MorphSessionCorpus   corpus_;
    armature::cache::CacheHandleRegistry* own_handles_ = nullptr;
};

// A handler + live server over `engine`; members are destroyed server-first.
struct LiveApi {
    MockTokenizer                    tok;
    MockChatTemplate                 tmpl{tok};
    dynamo::server::OpenAiApiHandler api;
    dynamo::server::HttpServer       server;

    static dynamo::server::ServerLaunchMeta meta(const std::string& ssd_dir) {
        dynamo::server::ServerLaunchMeta m;
        m.ssd_cache_dir = ssd_dir;
        return m;
    }
    static dynamo::server::HttpServerConfig any_port() {
        dynamo::server::HttpServerConfig c;
        c.port = 0;
        return c;
    }
    explicit LiveApi(dynamo::Engine& engine, const std::string& ssd_dir = {})
        : api(engine, tok, tmpl, dynamo::server::ParserFactory{}, meta(ssd_dir)),
          server(any_port(), [this](const dynamo::server::HttpRequest& req, dynamo::server::SseWriter* writer,
                                    dynamo::server::HttpResponse* resp,
                                    bool* handled) { api.handle(req, writer, resp, handled); }) {
        CHECK(server.start().ok());
    }
    ~LiveApi() { server.stop(); }

    RawHttpResponse operator()(std::string_view method, std::string_view path, std::string_view body = "",
                               std::string_view headers = "") {
        return http_request(server.bound_port(), method, path, body, headers);
    }
};

// ============================================================================
// Test 1: Prometheus serializer (pure function)
// ============================================================================
void test_prometheus_serializer() {
    fmt::print("[TEST] Prometheus serializer: vllm:* order, spec_decode omission, dynamo_model_info...\n");
    dynamo::PrometheusSnapshot s;
    s.requests_running = 2;
    s.prompt_tokens_total = 123;
    s.ssd_cache_read_secs_tot = 1.5;
    s.spec_enabled = false;
    const std::string base = dynamo::server::format_prometheus_metrics(s);
    CHECK(base.find("spec_decode") == std::string::npos);
    CHECK(base.find("dynamo_model_info") == std::string::npos);  // v0.18.0 output unchanged
    CHECK(base.rfind("# HELP vllm:num_requests_running ", 0) == 0);
    CHECK(base.find("vllm:num_requests_running 2\n") != std::string::npos);
    CHECK(base.find("vllm:prompt_tokens_total 123\n") != std::string::npos);
    CHECK(base.find("dynamo_ssd_cache_read_seconds_total 1.500000\n") != std::string::npos);
    const char* order[] = {"vllm:num_requests_running ", "vllm:num_requests_waiting ", "vllm:prompt_tokens_total ",
                           "vllm:generation_tokens_total ", "vllm:prefix_cache_hits_total ",
                           "vllm:prefix_cache_queries_total ", "dynamo_suffix_draft_tokens_total ",
                           "dynamo_kv_blocks_total ", "dynamo_gpu_step_count_total "};
    size_t last = 0;
    for (const char* name : order) {
        const size_t pos = base.find(std::string("\n") + name);
        CHECK(pos != std::string::npos && pos >= last);
        last = pos;
    }
    CHECK(base.find("dynamo_ple_gather_seconds") == std::string::npos); // omitted when ple_gather_seconds < 0.0

    const std::string v1 = dynamo::server::format_prometheus_metrics(s, "inkling2", 1);
    CHECK(v1.rfind(base, 0) == 0);  // v2 output == v0.18.0 output + appended info gauge
    CHECK_EQ(v1.substr(base.size()),
             std::string("# HELP dynamo_model_info Served model family and .dynamo bundle format version.\n"
                         "# TYPE dynamo_model_info gauge\n"
                         "dynamo_model_info{family=\"inkling2\",format=\"v1\"} 1\n"));
    CHECK(dynamo::server::format_prometheus_metrics(s, "", 2).find(
              "dynamo_model_info{family=\"unknown\",format=\"v2\"} 1\n") != std::string::npos);
    dynamo::PrometheusSnapshot s_qw = s;
    s_qw.ple_gather_seconds = 0.25;
    const std::string qw_off = dynamo::server::format_prometheus_metrics(s_qw, "qwen4", 2);
    CHECK(qw_off.find("spec_decode") == std::string::npos);
    CHECK(qw_off.find("# HELP dynamo_ple_gather_seconds Total seconds spent gathering unwired embedding rows on CPU\n") != std::string::npos);
    CHECK(qw_off.find("dynamo_ple_gather_seconds 0.250000\n") != std::string::npos);
    CHECK(qw_off.find("dynamo_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);

    s.spec_enabled = true;
    s.spec_draft_tokens_total = 7;
    const std::string spec = dynamo::server::format_prometheus_metrics(s, "qwen4", 2);
    CHECK(spec.find("vllm:spec_decode_num_draft_tokens_total 7\n") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_accepted_tokens_total ") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_drafts_total ") != std::string::npos);
    CHECK(spec.find("dynamo_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);
    CHECK(spec.find("vllm:spec_decode_num_drafts_total ") < spec.find("dynamo_suffix_draft_tokens_total "));

    // dynamo_dflash2_* follow the same absent_is_off contract as vllm:spec_decode_*: omitted when spec is off,
    // even with non-zero internal counters; emitted with HELP/TYPE counter lines when spec is on.
    dynamo::PrometheusSnapshot d;
    d.dflash2_draft_tokens_tot = 40;
    d.dflash2_accepted_tot     = 25;
    d.spec_enabled             = false;
    for (const std::string& off : {dynamo::server::format_prometheus_metrics(d),
                                   dynamo::server::format_prometheus_metrics(d, "qwen4", 1)}) {
        CHECK(off.find("dflash2") == std::string::npos);
        CHECK(off.find("spec_decode") == std::string::npos);
    }
    d.spec_enabled = true;
    const std::string on = dynamo::server::format_prometheus_metrics(d, "qwen4", 1);
    CHECK(on.find("# HELP dynamo_dflash2_draft_tokens_total ") != std::string::npos);
    CHECK(on.find("# TYPE dynamo_dflash2_draft_tokens_total counter\n") != std::string::npos);
    CHECK(on.find("\ndynamo_dflash2_draft_tokens_total 40\n") != std::string::npos);
    CHECK(on.find("# HELP dynamo_dflash2_accepted_tokens_total ") != std::string::npos);
    CHECK(on.find("# TYPE dynamo_dflash2_accepted_tokens_total counter\n") != std::string::npos);
    CHECK(on.find("\ndynamo_dflash2_accepted_tokens_total 25\n") != std::string::npos);
    CHECK(on.find("dynamo_model_info{family=\"qwen4\",format=\"v1\"} 1\n") != std::string::npos);
}

// ============================================================================
// Test 1b: dynamo-serve CLI surface (`--spec` modes, `--draft-model`, `--mtp-sidecar`, `--verify-fitq-payload`)
// ============================================================================
// No model is passed, so a successful parse stops at "--model is required" (exit 2) without touching Metal.
std::pair<int, std::string> run_serve(const std::string& bin, const std::string& args) {
    const std::string cmd = "'" + bin + "' " + args + " 2>&1";
    std::string out;
    FILE* p = ::popen(cmd.c_str(), "r");
    if (!p) return {-1, out};
    char buf[512];
    while (size_t n = std::fread(buf, 1, sizeof(buf), p)) out.append(buf, n);
    const int rc = ::pclose(p);
    return {WIFEXITED(rc) ? WEXITSTATUS(rc) : -1, out};
}

void test_serve_cli(const std::filesystem::path& serve_bin) {
    fmt::print("[TEST] dynamo-serve CLI: --spec modes, --draft-model, --mtp-sidecar, --verify-fitq-payload...\n");
    if (!std::filesystem::exists(serve_bin)) {
        fmt::print(stderr, "NOTE: {} not found; skipping CLI surface checks\n", serve_bin.string());
        return;
    }
    const std::string bin = serve_bin.string();
    auto help = run_serve(bin, "--help");
    CHECK_EQ(help.first, 0);
    for (const char* tok : {"off|suffix|dspark|cascade|mtp|dflash2|suffix+dflash2|suffix+mtp|nax-draft-16",
                            "--draft-model", "--mtp-sidecar", "--verify-fitq-payload", ".fitq"}) {
        CHECK(help.second.find(tok) != std::string::npos);
    }
    for (const char* mode : {"off", "suffix", "dspark", "cascade", "mtp", "dflash2", "suffix+dflash2",
                             "suffix+mtp", "nax-draft-16"}) {
        auto r = run_serve(bin, std::string("--spec ") + mode +
                                    " --draft-model /nonexistent/d.fitq --mtp-sidecar /nonexistent/m.dynamo"
                                    " --verify-fitq-payload");
        CHECK_EQ(r.first, 2);
        CHECK(r.second.find("--model is required") != std::string::npos);
        CHECK(r.second.find("unknown --spec mode") == std::string::npos);
        CHECK(r.second.find("unknown argument") == std::string::npos);
    }
    auto bad = run_serve(bin, "--spec bogus");
    CHECK_EQ(bad.first, 2);
    CHECK(bad.second.find("unknown --spec mode: bogus") != std::string::npos);
    CHECK_EQ(run_serve(bin, "--draft-model").first, 2);   // missing value
    CHECK_EQ(run_serve(bin, "--mtp-sidecar").first, 2);
}

// ============================================================================
// Test 2: Full end-to-end HTTP/SSE server contract
// ============================================================================
void test_http_server_contract() {
    fmt::print("[TEST] Full HTTP/1.1 & SSE OpenAI / localeval server contract (mock engine/tokenizer/template)...\n");
    MockTokenizer tok;
    MockChatTemplate tmpl(tok);
    FactoryLog flog;
    MockEngine engine;

    dynamo::server::ServerLaunchMeta meta;
    meta.quant = "p12";
    meta.spec_cut = "adaptive";
    meta.ssd_cache_dir = "/tmp/dynamo-ssd-test";
    CHECK_EQ(meta.build_info, std::string("dynamo v2 C++20/Metal4"));
    meta.model_family = "qwen4";        // launch-meta fallback: only used when the engine leaves it empty
    meta.bundle_format_version = 2;

    dynamo::server::ParserFactory factory = [&tok, &flog](bool starts) {
        std::lock_guard<std::mutex> lock(flog.mu);
        ++flog.calls;
        flog.starts.push_back(starts);
        return dynamo::create_inkling2_reasoning_parser(tok, starts);
    };
    dynamo::server::OpenAiApiHandler api(engine, tok, tmpl, factory, meta);
    dynamo::server::HttpServerConfig hcfg;
    hcfg.host = "127.0.0.1";
    hcfg.port = 0;
    dynamo::server::HttpServer server(
        hcfg,
        [&api](const dynamo::server::HttpRequest& req, dynamo::server::SseWriter* writer,
               dynamo::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    api.set_active_connections_source([&server]() { return server.active_connections(); });
    CHECK(server.start().ok());
    const uint16_t port = server.bound_port();
    CHECK(port > 0);
    fmt::print("  [server] Bound test server on 127.0.0.1:{}\n", port);

    simdjson::dom::parser jp;

    // 2a. GET /health (503 while loading -> 200 ok when ready)
    engine.set_ready(false);
    CHECK_EQ(http_request(port, "GET", "/health").status, 503);
    engine.set_ready(true);
    {
        auto r = http_request(port, "GET", "/health");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["status"].get_string().value()), "ok");
    }

    // 2b. GET /v1/models (mandatory max_model_len)
    {
        auto r = http_request(port, "GET", "/v1/models");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto m0 = el["data"].get_array().value().at(0);
        CHECK_EQ(std::string(m0["id"].get_string().value()), "inkling-2-mini");
        CHECK_EQ(std::string(m0["owned_by"].get_string().value()), "dynamo");
        CHECK_EQ(m0["max_model_len"].get_uint64().value(), 65536u);
    }

    // 2c/2d. GET /metrics: spec_decode absent when off, present when on; dynamo_model_info last.
    engine.set_spec_enabled(false);
    {
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.headers_raw.find("text/plain; version=0.0.4") != std::string::npos);
        for (const char* name : {"vllm:num_requests_running ", "vllm:num_requests_waiting ",
                                 "vllm:prompt_tokens_total ", "vllm:generation_tokens_total ",
                                 "vllm:prefix_cache_hits_total ", "vllm:prefix_cache_queries_total ",
                                 "dynamo_kv_blocks_total "}) {
            CHECK(r.body.find(name) != std::string::npos);
        }
        CHECK(r.body.find("spec_decode") == std::string::npos);
        const std::string info_line = "dynamo_model_info{family=\"inkling2\",format=\"v1\"} 1\n";
        CHECK(r.body.size() >= info_line.size() &&
              r.body.compare(r.body.size() - info_line.size(), info_line.size(), info_line) == 0);
    }
    engine.set_spec_enabled(true);
    {
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("vllm:spec_decode_num_draft_tokens_total ") != std::string::npos);
        CHECK(r.body.find("vllm:spec_decode_num_accepted_tokens_total ") != std::string::npos);
        CHECK(r.body.find("vllm:spec_decode_num_drafts_total ") != std::string::npos);
    }
    engine.set_spec_enabled(false);

    // 2d'. dynamo_dflash2_*: absent whenever spec is off (absent_is_off), present for every DFlash2 spec mode.
    {
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("dflash2") == std::string::npos);
        CHECK(r.body.find("spec_decode") == std::string::npos);
    }
    for (const char* mode : {"dflash2", "suffix+dflash2"}) {
        engine.set_spec_mode(mode);
        auto r = http_request(port, "GET", "/metrics");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("# HELP dynamo_dflash2_draft_tokens_total ") != std::string::npos);
        CHECK(r.body.find("# TYPE dynamo_dflash2_draft_tokens_total counter\n") != std::string::npos);
        CHECK(r.body.find("\ndynamo_dflash2_draft_tokens_total ") != std::string::npos);
        CHECK(r.body.find("# HELP dynamo_dflash2_accepted_tokens_total ") != std::string::npos);
        CHECK(r.body.find("# TYPE dynamo_dflash2_accepted_tokens_total counter\n") != std::string::npos);
        CHECK(r.body.find("\ndynamo_dflash2_accepted_tokens_total ") != std::string::npos);
        CHECK(r.body.find("vllm:spec_decode_num_draft_tokens_total ") != std::string::npos);
        auto si = http_request(port, "GET", "/server_info");
        simdjson::dom::element el;
        CHECK(jp.parse(si.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["spec_method"].get_string().value()), std::string(mode));
    }
    engine.set_spec_enabled(false);

    // 2e. GET /slots, /server_info, /props, /version
    {
        auto r = http_request(port, "GET", "/slots");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(el.get_array().value().size(), 2u);
    }
    {
        auto r = http_request(port, "GET", "/server_info");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["quant"].get_string().value()), "p12");
        CHECK_EQ(el["max_model_len"].get_uint64().value(), 65536u);
        CHECK_EQ(std::string(el["spec_method"].get_string().value()), "off");
        CHECK_EQ(std::string(el["ssd_cache_dir"].get_string().value()), "/tmp/dynamo-ssd-test");
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "inkling2");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 1u);
    }
    {
        ::setenv("DYNAMO_DFLASH_MODE", "dflash", 1);
        ::setenv("DYNAMO_DFLASH_DIR", "/tmp/models--incoai--Inkling-2-Mini-DFlash2", 1);
        ::setenv("DYNAMO_DFLASH_K", "12", 1);
        auto r = http_request(port, "GET", "/server_info");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["spec_method"].get_string().value()), "dflash");
        CHECK_EQ(std::string(el["draft_tier"].get_string().value()), "dflash2");
        CHECK_EQ(el["spec_k"].get_uint64().value(), 12u);
        CHECK_EQ(std::string(el["dflash_model"].get_string().value()), "/tmp/models--incoai--Inkling-2-Mini-DFlash2");
        CHECK_EQ(el["dflash_tree"].get_bool().value(), true);

        ::setenv("DYNAMO_DFLASH_TREE", "0", 1);
        auto r_chain = http_request(port, "GET", "/server_info");
        simdjson::dom::element el_chain;
        CHECK(jp.parse(r_chain.body).get(el_chain) == simdjson::SUCCESS);
        CHECK_EQ(el_chain["dflash_tree"].get_bool().value(), false);

        ::setenv("DYNAMO_DFLASH_TREE", "1", 1);
        auto r_tree = http_request(port, "GET", "/server_info");
        simdjson::dom::element el_tree;
        CHECK(jp.parse(r_tree.body).get(el_tree) == simdjson::SUCCESS);
        CHECK_EQ(el_tree["dflash_tree"].get_bool().value(), true);

        ::unsetenv("DYNAMO_DFLASH_TREE");
        ::unsetenv("DYNAMO_DFLASH_MODE");
        ::unsetenv("DYNAMO_DFLASH_DIR");
        ::unsetenv("DYNAMO_DFLASH_K");
    }
    {
        auto r = http_request(port, "GET", "/props");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(el["n_ctx"].get_uint64().value(), 65536u);
        CHECK_EQ(el["total_slots"].get_uint64().value(), 16u);
        CHECK_EQ(std::string(el["build_info"].get_string().value()), "dynamo v2 C++20/Metal4");
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "inkling2");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 1u);
    }
    // Launch-meta fallback when the engine does not report family / version.
    engine.set_family_info("", 0);
    {
        simdjson::dom::element el;
        auto r = http_request(port, "GET", "/server_info");
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "qwen4");
        CHECK_EQ(el["bundle_format_version"].get_uint64().value(), 2u);
        auto p = http_request(port, "GET", "/props");
        CHECK(jp.parse(p.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(std::string(el["model_family"].get_string().value()), "qwen4");
        auto m = http_request(port, "GET", "/metrics");
        CHECK(m.body.find("dynamo_model_info{family=\"qwen4\",format=\"v2\"} 1\n") != std::string::npos);
    }
    engine.set_family_info("inkling2", 1);
    {
        auto r = http_request(port, "GET", "/version");
        CHECK_EQ(r.status, 200);
        CHECK(r.body.find("\"git_sha\":\"f9b5f89\"") != std::string::npos);
    }

    // 2f. POST /v1/chat/completions (streaming SSE with every localeval optional param)
    {
        std::vector<int32_t> mock_toks;
        auto push_t = [&](std::string_view s) {
            std::vector<int32_t> v;
            CHECK(tok.encode(s, false, &v).ok());
            mock_toks.insert(mock_toks.end(), v.begin(), v.end());
        };
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentThink);
        push_t("Step 1.");
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentText);
        push_t(R"({"answer":"A"})");
        mock_toks.push_back(kEndMessage);
        engine.set_next_output_tokens(mock_toks, dynamo::FinishReason::Length);
        engine.set_cached_tokens(0);

        const std::string req_body = fmt::format(R"({{
            "model": "inkling-2-mini",
            "messages": [{{"role": "user", "content": "Pick A"}}],
            "max_tokens": 64, "min_tokens": 10, "temperature": 0.0, "top_p": 1.0, "top_k": 40,
            "min_p": 0.05, "seed": 42, "ignore_eos": true,
            "logit_bias": {{"{}": -100.0, "99999999": 5.0}},
            "stream": true, "stream_options": {{"include_usage": true}},
            "reasoning_effort": "none",
            "response_format": {{"type": "json_schema", "json_schema": {{"name": "Choice",
                "schema": {{"type": "object", "properties": {{"answer": {{"type": "string", "enum": ["A", "B"]}}}},
                           "required": ["answer"]}}}}}}
        }})", kEos);

        const int calls_before = flog.calls;
        auto r = http_request(port, "POST", "/v1/chat/completions", req_body);
        CHECK_EQ(r.status, 200);
        CHECK(!r.sse_events.empty());
        CHECK(!r.sse_events.empty() && r.sse_events.back() == "[DONE]");

        auto captured = engine.last_request();
        CHECK_EQ(captured.sampling.max_tokens, 64u);
        CHECK_EQ(captured.sampling.min_tokens, 10u);
        CHECK(captured.sampling.ignore_eos);
        CHECK(captured.sampling.has_seed);
        CHECK_EQ(captured.sampling.seed, 42u);
        CHECK_EQ(captured.sampling.top_k, 40);
        CHECK_EQ(captured.sampling.logit_bias.size(), 1u);  // out-of-vocab key dropped (vocab_size_real)
        CHECK(!captured.sampling.logit_bias.empty() && captured.sampling.logit_bias[0].first == kEos);
        CHECK(!captured.json_schema.empty());

        // Prompt came from ChatTemplateRenderer::encode_chat with the parsed options.
        std::vector<int32_t> want_prompt;
        CHECK(tok.encode("user:Pick A\n", false, &want_prompt).ok());
        CHECK(captured.prompt_tokens == want_prompt);
        CHECK(tmpl.last_opts().reasoning_effort_str.value_or("") == "none");
        CHECK(!tmpl.last_opts().enable_thinking.has_value());
        CHECK_EQ(flog.calls, calls_before + 1);
        CHECK(!flog.starts.empty() && flog.starts.back() == false);

        std::string acc_reason, acc_content, fin_reason, fp;
        bool saw_usage = false, saw_empty_delta_before_tok1 = false, saw_any_content = false;
        uint64_t cached_toks = 999, reason_toks = 0;
        for (const auto& ev_str : r.sse_events) {
            if (ev_str == "[DONE]") break;
            simdjson::dom::element ev;
            CHECK(jp.parse(ev_str).get(ev) == simdjson::SUCCESS);
            if (ev["system_fingerprint"].is_string()) fp = std::string(ev["system_fingerprint"].get_string().value());
            auto choices = ev["choices"].get_array().value();
            if (choices.size() > 0) {
                auto ch = choices.at(0);
                auto d = ch["delta"].get_object().value();
                std::string_view sv;
                bool has_c = (d["content"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty());
                if (has_c) acc_content.append(sv);
                bool has_rz = (d["reasoning_content"].get_string().get(sv) == simdjson::SUCCESS && !sv.empty());
                if (has_rz) acc_reason.append(sv);
                bool has_fin = (ch["finish_reason"].get_string().get(sv) == simdjson::SUCCESS);
                if (has_fin) fin_reason = std::string(sv);
                if (!has_c && !has_rz && !has_fin && !saw_any_content) saw_empty_delta_before_tok1 = true;
                if (has_c || has_rz) saw_any_content = true;
            }
            simdjson::dom::object u;
            if (ev["usage"].get_object().get(u) == simdjson::SUCCESS) {
                saw_usage = true;
                cached_toks = u["prompt_tokens_details"]["cached_tokens"].get_uint64().value();
                reason_toks = u["completion_tokens_details"]["reasoning_tokens"].get_uint64().value();
                CHECK(ev["timings"]["predicted_per_second"].get_double().value() > 0.0);
            }
        }
        CHECK(!saw_empty_delta_before_tok1);
        CHECK_EQ(acc_reason, "Step 1.");
        CHECK_EQ(acc_content, R"({"answer":"A"})");
        CHECK_EQ(fin_reason, "length");
        CHECK(saw_usage);
        CHECK_EQ(cached_toks, 0u);
        CHECK(reason_toks > 0u);
        CHECK_EQ(fp, "dynamo-test-p12-plain");
    }

    // 2g. POST /v1/chat/completions (non-streaming + tool calls + cached_tokens > 0 + enable_thinking forwarding)
    {
        std::vector<int32_t> mock_toks;
        auto push_t = [&](std::string_view s) {
            std::vector<int32_t> v;
            CHECK(tok.encode(s, false, &v).ok());
            mock_toks.insert(mock_toks.end(), v.begin(), v.end());
        };
        mock_toks.push_back(kMsgModel);
        push_t("calc");
        mock_toks.push_back(kInvokeJson);
        push_t(R"({"name":"calc","args":{"x":7}})");
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kEos);
        engine.set_next_output_tokens(mock_toks, dynamo::FinishReason::Stop);
        engine.set_cached_tokens(12);

        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"inkling-2-mini","messages":[{"role":"user","content":"Compute 7"}],
                                  "stream":false,"chat_template_kwargs":{"enable_thinking":false},
                                  "tools":[{"type":"function","function":{"name":"calc","description":"d",
                                            "parameters":{"type":"object"}}}]})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto ch0 = el["choices"].get_array().value().at(0);
        CHECK_EQ(std::string(ch0["finish_reason"].get_string().value()), "tool_calls");
        auto tc0 = ch0["message"]["tool_calls"].get_array().value().at(0);
        CHECK_EQ(std::string(tc0["function"]["name"].get_string().value()), "calc");
        CHECK_EQ(std::string(tc0["function"]["arguments"].get_string().value()), R"({"x":7})");
        CHECK_EQ(el["usage"]["prompt_tokens_details"]["cached_tokens"].get_uint64().value(), 12u);

        const auto opts = tmpl.last_opts();
        CHECK(opts.enable_thinking.has_value() && !*opts.enable_thinking);  // forwarded, not rewritten
        CHECK(!opts.reasoning_effort_str.has_value());
        CHECK_EQ(opts.tools.size(), 1u);
        CHECK(!opts.tools.empty() && opts.tools[0].name == "calc");
    }

    // 2h. Template errors surface as HTTP 400.
    {
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"bogus"})");
        CHECK_EQ(r.status, 400);
        auto bad_schema = http_request(port, "POST", "/v1/chat/completions",
                                       R"({"model":"m","messages":[{"role":"user","content":"x"}],
                                           "response_format":{"type":"bogus"}})");
        CHECK_EQ(bad_schema.status, 400);
    }

    // 2i. starts_in_reasoning from encode_chat reaches the ParserFactory: un-opened tokens stream as reasoning.
    {
        tmpl.set_starts_in_reasoning(true);
        std::vector<int32_t> mock_toks;
        CHECK(tok.encode("thinking", false, &mock_toks).ok());
        mock_toks.push_back(kEndMessage);
        mock_toks.push_back(kMsgModel);
        mock_toks.push_back(kContentText);
        for (char c : std::string("done")) mock_toks.push_back(static_cast<uint8_t>(c));
        mock_toks.push_back(kEos);
        engine.set_next_output_tokens(mock_toks, dynamo::FinishReason::Stop);
        engine.set_cached_tokens(0);
        auto r = http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[{"role":"user","content":"q"}],"stream":false})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto msg = el["choices"].get_array().value().at(0)["message"];
        CHECK_EQ(std::string(msg["reasoning_content"].get_string().value()), "thinking");
        CHECK_EQ(std::string(msg["content"].get_string().value()), "done");
        CHECK(!flog.starts.empty() && flog.starts.back() == true);
        tmpl.set_starts_in_reasoning(false);
    }

    // 2j. POST /v1/completions with raw token-id list[int] + prompt_logprobs (localeval accuracy).
    {
        auto r = http_request(port, "POST", "/v1/completions",
                              R"({"model":"inkling-2-mini","prompt":[40,125,310,999],"max_tokens":1,
                                  "temperature":0,"prompt_logprobs":20})");
        CHECK_EQ(r.status, 200);
        simdjson::dom::element el;
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        auto ch0 = el["choices"].get_array().value().at(0);
        auto ptids = ch0["prompt_token_ids"].get_array().value();
        CHECK_EQ(ptids.size(), 4u);
        CHECK_EQ(ptids.at(0).get_int64().value(), 40);
        CHECK_EQ(ptids.at(3).get_int64().value(), 999);
        auto plp = ch0["prompt_logprobs"].get_array().value();
        CHECK_EQ(plp.size(), 4u);
        CHECK(plp.at(0).is_null());
        auto row3 = plp.at(3).get_object().value();
        CHECK(row3["0"]["logprob"].is_double());
        CHECK_EQ(row3["0"]["rank"].get_int64().value(), 1);
        CHECK(row3["0"]["decoded_token"].is_string());
        CHECK(row3["999"]["logprob"].is_double());
        CHECK_EQ(row3["999"]["rank"].get_int64().value(), 25);

        // Token ids >= vocab_size_real() are rejected.
        auto oov = http_request(port, "POST", "/v1/completions",
                                R"({"model":"m","prompt":[1,5000000],"max_tokens":1,"prompt_logprobs":1})");
        CHECK_EQ(oov.status, 400);
    }

    // 2k. Keep-alive reuse (2 requests over 1 TCP connection) + 16-stream concurrency.
    {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        std::string leftover;
        for (int i = 0; i < 2; ++i) {
            CHECK(send_all(fd, fmt::format("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: keep-alive\r\n\r\n",
                                           port)));
            RawHttpResponse r;
            CHECK(read_http_response(fd, &r, &leftover));
            CHECK_EQ(r.status, 200);
        }
        ::close(fd);
    }
    {
        engine.set_next_output_tokens({kMsgModel, kContentText, 40, kEndMessage, kEos}, dynamo::FinishReason::Stop);
        engine.set_cached_tokens(0);
        std::atomic<int> ok_count{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 16; ++t) {
            threads.emplace_back([&, t]() {
                std::string body = fmt::format(
                    R"({{"model":"inkling-2-mini","messages":[{{"role":"user","content":"Stream {}"}}],"stream":true,"stream_options":{{"include_usage":true}}}})",
                    t);
                auto r = http_request(port, "POST", "/v1/chat/completions", body);
                if (r.status == 200 && !r.sse_events.empty() && r.sse_events.back() == "[DONE]") ok_count.fetch_add(1);
            });
        }
        for (auto& th : threads) th.join();
        CHECK_EQ(ok_count.load(), 16);
    }

    // Streaming pipeline overhead at c=1/4/16 (64 output tokens per stream).
    {
        std::vector<int32_t> stream_toks = {kMsgModel, kContentThink};
        for (int i = 0; i < 30; ++i) stream_toks.push_back(65 + (i % 26));
        stream_toks.push_back(kEndMessage);
        stream_toks.push_back(kMsgModel);
        stream_toks.push_back(kContentText);
        for (int i = 0; i < 28; ++i) stream_toks.push_back(97 + (i % 26));
        stream_toks.push_back(kEndMessage);
        stream_toks.push_back(kEos);
        engine.set_next_output_tokens(stream_toks, dynamo::FinishReason::Stop);
        for (int conc : {1, 4, 16}) {
            auto t0 = std::chrono::steady_clock::now();
            std::atomic<int> ok_c{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < conc; ++t) {
                ths.emplace_back([&, t]() {
                    std::string body = fmt::format(
                        R"({{"model":"inkling-2-mini","messages":[{{"role":"user","content":"Bench stream {}"}}],"stream":true,"stream_options":{{"include_usage":true}}}})",
                        t);
                    auto r = http_request(port, "POST", "/v1/chat/completions", body);
                    if (r.status == 200 && !r.sse_events.empty() && r.sse_events.back() == "[DONE]") ok_c.fetch_add(1);
                });
            }
            for (auto& th : ths) th.join();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK_EQ(ok_c.load(), conc);
            fmt::print("  [perf] HTTP/SSE c={:>2} (64 toks/stream): {:.2f} ms total ({:.3f} ms/tok)\n", conc, ms,
                       ms / (conc * 64.0));
        }
    }

    // 2l. Optional live `localeval` client/protocol/accuracy contract (DYNAMO_LOCALEVAL_PYTHON).
    const char* localeval_py = std::getenv("DYNAMO_LOCALEVAL_PYTHON");
    if (localeval_py && localeval_py[0] != '\0' && std::filesystem::exists(localeval_py)) {
        std::vector<int32_t> live = {kMsgModel, kContentThink};
        for (char c : std::string("Quick thought.")) live.push_back(static_cast<uint8_t>(c));
        live.push_back(kEndMessage);
        live.push_back(kMsgModel);
        live.push_back(kContentText);
        for (char c : std::string("Final answer is 42.")) live.push_back(static_cast<uint8_t>(c));
        live.push_back(kEndMessage);
        live.push_back(kEos);
        engine.set_next_output_tokens(live, dynamo::FinishReason::Stop);
        engine.set_cached_tokens(0);
        engine.set_spec_enabled(false);
        const std::string cmd = fmt::format(
            "{} -c '"
            "from localeval.config import Target; "
            "from localeval import client, protocol, accuracy, recipe; "
            "t = Target(name=\"dynamo-test\", url=\"http://127.0.0.1:{}/v1\", model=\"inkling-2-mini\", thinking_style=\"reasoning_effort\"); "
            "mi = client.model_info(t); "
            "assert mi[\"reachable\"] and mi[\"max_model_len\"] == 65536, mi; "
            "act = client.server_activity(t); "
            "assert act[\"state\"] == \"idle\" and act[\"source\"] == \"/metrics\", act; "
            "li = recipe.server_launch_info(t); "
            "assert \"server_info\" in li and \"llamacpp_props\" in li, li; "
            "c = client.Client(t, pin_sampling=True, eos_ids=[{}]); "
            "res = c.chat([{{\"role\":\"user\",\"content\":\"What is 6*7?\"}}], max_tokens=32, temperature=0.0, force_tokens=True, thinking=\"off\"); "
            "assert res.ok and not c.dropped, (res.error, c.dropped); "
            "assert res.text == \"Final answer is 42.\" and res.reasoning == \"Quick thought.\", (res.text, res.reasoning); "
            "code, body = client._get(t.root_url + \"/metrics\", {{}}); "
            "eng_p, cnt_p = protocol.read_counters(protocol.parse_prometheus(body)); "
            "assert eng_p == \"vllm\" and cnt_p[\"draft\"] == 0.0, (eng_p, cnt_p); "
            "sc = accuracy.fetch(t, [40, 125, 310], k=20); "
            "assert len(sc.rows) == 3 and sc.rows[0] is None and sc.token_ids == [40, 125, 310]; "
            "print(\"LOCALEVAL_LIVE_CONTRACT_OK\")'",
            localeval_py, port, kEos);
        CHECK_EQ(std::system(cmd.c_str()), 0);
    } else {
        fmt::print("  [skip] live localeval check (set DYNAMO_LOCALEVAL_PYTHON)\n");
    }

    server.stop();
}

// ============================================================================
// Test 3: empty ParserFactory falls back to ReasoningStreamParser::create(tokenizer, starts)
// ============================================================================
void test_empty_parser_factory() {
    fmt::print("[TEST] Empty ParserFactory falls back to ReasoningStreamParser::create...\n");
    MockTokenizer tok;
    MockChatTemplate tmpl(tok);
    MockEngine engine;
    dynamo::server::OpenAiApiHandler api(engine, tok, tmpl, dynamo::server::ParserFactory{}, {});
    std::vector<int32_t> toks = {kMsgModel, kContentThink, 'r', kEndMessage, kMsgModel, kContentText, 'c', kEos};
    engine.set_next_output_tokens(toks, dynamo::FinishReason::Stop);

    dynamo::server::HttpServerConfig hcfg;
    hcfg.port = 0;
    dynamo::server::HttpServer server(
        hcfg,
        [&api](const dynamo::server::HttpRequest& req, dynamo::server::SseWriter* writer,
               dynamo::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    CHECK(server.start().ok());
    auto r = http_request(server.bound_port(), "POST", "/v1/chat/completions",
                          R"({"model":"m","messages":[{"role":"user","content":"q"}],"stream":false})");
    CHECK_EQ(r.status, 200);
    simdjson::dom::parser jp;
    simdjson::dom::element el;
    CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
    auto msg = el["choices"].get_array().value().at(0)["message"];
    CHECK_EQ(std::string(msg["reasoning_content"].get_string().value()), "r");
    CHECK_EQ(std::string(msg["content"].get_string().value()), "c");
    server.stop();
}

// ============================================================================
// Test 4: Armature Wave 6 features reach dynamo::Engine through the bridge
// ============================================================================
void test_wave6_bridge() {
    fmt::print("[TEST] Wave 6 bridge: thinking_budget, reasoning_tokens, JSON metrics, chat cache, disconnect...\n");
    MockTokenizer tok;
    std::unique_ptr<dynamo::ChatTemplateRenderer> tmpl;
    CHECK(dynamo::create_inkling2_chat_template(tok, &tmpl).ok());  // segmented: goes through IncrementalChatCache
    MockEngine engine;
    dynamo::server::OpenAiApiHandler api(engine, tok, *tmpl, dynamo::server::ParserFactory{}, {});
    dynamo::server::HttpServerConfig hcfg;
    hcfg.port = 0;
    dynamo::server::HttpServer server(
        hcfg,
        [&api](const dynamo::server::HttpRequest& req, dynamo::server::SseWriter* writer,
               dynamo::server::HttpResponse* resp, bool* handled) { api.handle(req, writer, resp, handled); });
    CHECK(server.start().ok());
    const uint16_t port = server.bound_port();
    simdjson::dom::parser jp;
    simdjson::dom::element el;

    // thinking_budget shapes reach SamplingParams.
    engine.set_next_output_tokens({kContentText, 'c', kEos}, dynamo::FinishReason::Stop);
    auto chat = [&](const std::string& extra) {
        return http_request(port, "POST", "/v1/chat/completions",
                            R"({"model":"m","messages":[{"role":"user","content":"q"}])" + extra + "}");
    };
    CHECK_EQ(chat("").status, 200);
    CHECK(!engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(chat(R"(,"thinking_budget":32)").status, 200);
    CHECK(engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(engine.last_request().sampling.thinking_budget, 32u);
    CHECK_EQ(chat(R"(,"thinking":{"type":"enabled","budget_tokens":7})").status, 200);
    CHECK_EQ(engine.last_request().sampling.thinking_budget, 7u);
    CHECK_EQ(chat(R"(,"thinking":{"type":"disabled"})").status, 200);
    CHECK(engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(engine.last_request().sampling.thinking_budget, 0u);

    // Multi-turn prompt ids from the server match a direct (uncached) encode.
    std::vector<dynamo::ChatMessage> msgs(1);
    msgs[0].role = "user";
    msgs[0].content = "first question";
    std::string body_msgs = R"({"role":"user","content":"first question"})";
    for (int turn = 0; turn < 3; ++turn) {
        CHECK_EQ(http_request(port, "POST", "/v1/chat/completions",
                              R"({"model":"m","messages":[)" + body_msgs + "]}").status, 200);
        std::vector<int32_t> direct;
        bool starts = false;
        CHECK(tmpl->encode_chat(msgs, dynamo::ChatRenderOptions{}, &direct, &starts).ok());
        CHECK(engine.last_request().prompt_tokens == direct);
        dynamo::ChatMessage a;
        a.role = "assistant";
        a.content = "answer";
        dynamo::ChatMessage u;
        u.role = "user";
        u.content = "follow up";
        msgs.push_back(a);
        msgs.push_back(u);
        body_msgs += R"(,{"role":"assistant","content":"answer"},{"role":"user","content":"follow up"})";
    }

    // usage.completion_tokens_details.reasoning_tokens (non-streaming and include_usage stream).
    engine.set_next_output_tokens({kMsgModel, kContentThink, 'r', 's', kEndMessage, kMsgModel, kContentText, 'c', kEos},
                                  dynamo::FinishReason::Stop);
    {
        auto r = chat("");
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK(el["usage"]["completion_tokens_details"]["reasoning_tokens"].get_uint64().value() > 0u);
        auto s = chat(R"(,"stream":true,"stream_options":{"include_usage":true})");
        CHECK(s.body.find("\"completion_tokens_details\":{\"reasoning_tokens\":") != std::string::npos);
    }

    // JSON metrics keep the dynamo_ prefix and omit spec counters when spec is off.
    for (const bool spec : {false, true}) {
        engine.set_spec_mode(spec ? "dflash2" : "off");
        for (const bool via_accept : {false, true}) {
            auto r = via_accept ? http_request(port, "GET", "/metrics", "", "Accept: application/json\r\n")
                                : http_request(port, "GET", "/metrics?format=json");
            CHECK_EQ(r.status, 200);
            CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
            CHECK(r.body.find("\"dynamo_kv_blocks_total\"") != std::string::npos);
            CHECK(r.body.find("\"dynamo_model_info\"") != std::string::npos);
            CHECK_EQ(r.body.find("spec_decode") != std::string::npos, spec);
            CHECK_EQ(r.body.find("dflash2_draft_tokens_total") != std::string::npos, spec);
        }
    }

    // Closing the socket mid-request raises the engine's cancel flag (stream and non-stream).
    engine.set_hang_until_cancel(true);
    for (const bool stream : {false, true}) {
        const int before = engine.cancels_seen();
        const std::string body = fmt::format(
            R"({{"model":"m","messages":[{{"role":"user","content":"q"}}],"stream":{}}})", stream);
        const int fd = connect_local(port);
        CHECK(fd >= 0);
        CHECK(send_all(fd, fmt::format("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                                       "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                                       body.size(), body)));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        ::close(fd);
        for (int i = 0; i < 400 && engine.cancels_seen() == before; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK_EQ(engine.cancels_seen(), before + 1);
    }
    server.stop();
}

// ============================================================================
// Wow Moments through the bridge (X-Ray, auto-tune, trace, corpus, cache handles, verify-parity)
// ============================================================================
bool contains(const std::string& hay, std::string_view needle) { return hay.find(needle) != std::string::npos; }

void test_wow_observability() {
    fmt::print("[TEST] Wow bridge: /xray, /server_info auto_tune, x-armature-trace, thinking_budget...\n");
    WowEngine engine;
    LiveApi   http(engine);
    simdjson::dom::parser  jp;
    simdjson::dom::element el;

    {
        const auto r = http("GET", "/xray");
        CHECK_EQ(r.status, 200);
        CHECK(contains(r.headers_raw, "Content-Type: text/html; charset=utf-8"));
        CHECK(contains(r.headers_raw, "Cache-Control: no-store"));
        CHECK(contains(r.body, "<!DOCTYPE html>"));
        CHECK(!contains(r.body, "http://"));
        CHECK(!contains(r.body, "https://"));
    }

    // Planned by the bridge: host memory is real, unknown model sizes are reported rather than guessed.
    {
        const auto r = http("GET", "/server_info");
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK(el["auto_tune"]["os_reserve_bytes"].get_uint64().value() > 0u);
        CHECK(!el["auto_tune"]["zero_swap_safe"].get_bool().value());
        CHECK_EQ(el["auto_tune"]["kv_budget_bytes"].get_uint64().value(), 0u);
        CHECK(!el["auto_tune"]["warning"].get_string().value().empty());
        CHECK(el["dflash_tree"].error() == simdjson::SUCCESS);
        CHECK(el["metal_toolchain"].error() == simdjson::SUCCESS);
    }
    // An engine-provided plan wins.
    engine.set_auto_tune_json(R"({"max_num_seqs":3})");
    {
        const auto r = http("GET", "/server_info");
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        CHECK_EQ(el["auto_tune"]["max_num_seqs"].get_uint64().value(), 3u);
        CHECK(el["auto_tune"]["os_reserve_bytes"].error() != simdjson::SUCCESS);
        CHECK(el["metal_toolchain"].error() == simdjson::SUCCESS);
    }

    engine.set_next_output_tokens({kContentText, 'c', kEos}, dynamo::FinishReason::Stop);
    constexpr std::string_view kTrace = "x-armature-trace: live\r\n";
    for (const bool spec : {false, true}) {
        engine.set_spec_enabled(spec);
        for (const bool stream : {false, true}) {
            const std::string body = fmt::format(
                R"({{"model":"m","messages":[{{"role":"user","content":"q"}}],"stream":{}}})", stream);
            const auto plain = http("POST", "/v1/chat/completions", body);
            CHECK_EQ(plain.status, 200);
            CHECK(!contains(plain.body, "armature_trace"));

            const auto r = http("POST", "/v1/chat/completions", body, kTrace);
            CHECK_EQ(r.status, 200);
            CHECK(contains(r.body, "\"armature_trace\":{"));
            if (stream) CHECK(!r.sse_events.empty() && r.sse_events.back() == "[DONE]");
            for (const char* key : {"\"spec_proposed\"", "\"spec_accepted\"", "\"spec_steps\"", "\"spec_accept_rate\""}) {
                CHECK_EQ(contains(r.body, key), spec);
            }
        }
    }

    auto chat = [&](std::string_view extra) {
        return http("POST", "/v1/chat/completions",
                    fmt::format(R"({{"model":"m","messages":[{{"role":"user","content":"q"}}]{}}})", extra));
    };
    CHECK_EQ(chat(R"(,"thinking_budget":64)").status, 200);
    CHECK(engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(engine.last_request().sampling.thinking_budget, 64u);
    CHECK_EQ(chat(R"(,"thinking_budget":0)").status, 200);
    CHECK(engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(engine.last_request().sampling.thinking_budget, 0u);
    CHECK_EQ(chat(R"(,"thinking_budget":-1)").status, 200);
    CHECK(!engine.last_request().sampling.has_thinking_budget);
    CHECK_EQ(chat(R"(,"thinking_budget":-2)").status, 400);
    CHECK_EQ(chat(R"(,"thinking_budget":1000001)").status, 400);
}

void test_wow_corpus() {
    fmt::print("[TEST] Wow bridge: /v1/corpus/* into the engine's live MorphSessionCorpus...\n");
    WowEngine engine;
    LiveApi   http(engine);
    armature::cache::MorphSessionCorpus& corpus = *engine.morph_corpus();
    simdjson::dom::parser  jp;
    simdjson::dom::element el;

    auto stats = http("GET", "/v1/corpus/stats");
    CHECK(jp.parse(stats.body).get(el) == simdjson::SUCCESS);
    CHECK(el["enabled"].get_bool().value());
    CHECK_EQ(el["published_sequences"].get_uint64().value(), 0u);

    const std::string texts = R"({"texts":["int main() { return 0; }","def f(x): return x"]})";
    CHECK_EQ(http("POST", "/v1/corpus/ingest", texts).status, 200);
    CHECK_EQ(corpus.published_sequences(), 2u);
    const uint64_t tokens = corpus.published_tokens();
    CHECK(tokens > 0u);

    const auto capsule = http("POST", "/v1/corpus/capsule/export", texts);
    CHECK_EQ(capsule.status, 200);
    CHECK(contains(capsule.headers_raw, "application/octet-stream"));
    CHECK_EQ(corpus.published_sequences(), 2u);  // export publishes nothing
    CHECK_EQ(http("POST", "/v1/corpus/capsule/import", capsule.body).status, 200);
    CHECK_EQ(corpus.published_sequences(), 4u);
    CHECK_EQ(corpus.published_tokens(), 2u * tokens);

    std::string corrupt = capsule.body;
    CHECK(!corrupt.empty());
    if (!corrupt.empty()) corrupt.back() = static_cast<char>(corrupt.back() ^ 1);
    CHECK_EQ(http("POST", "/v1/corpus/capsule/import", corrupt).status, 400);
    stats = http("GET", "/v1/corpus/stats");
    CHECK(jp.parse(stats.body).get(el) == simdjson::SUCCESS);
    CHECK_EQ(el["published_sequences"].get_uint64().value(), 4u);

    // Default hooks: a backend without a corpus.
    MockEngine bare;
    LiveApi    none(bare);
    stats = none("GET", "/v1/corpus/stats");
    CHECK(jp.parse(stats.body).get(el) == simdjson::SUCCESS);
    CHECK(!el["enabled"].get_bool().value());
    CHECK_EQ(none("POST", "/v1/corpus/ingest", texts).status, 501);
}

void test_wow_cache_handles() {
    fmt::print("[TEST] Wow bridge: /v1/cache/* (bridge registry, persistence, engine override)...\n");
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / fmt::format("dynamo_wow_handles_{}", ::getpid());
    fs::remove_all(dir);

    WowEngine engine;
    const std::string pin = R"({"name":"agents/repo@v1","prompt":"hello world","note":"n"})";
    auto names = [](LiveApi& http) {
        simdjson::dom::parser    jp;
        simdjson::dom::element   el;
        std::vector<std::string> out;
        const auto r = http("GET", "/v1/cache/handles");
        CHECK_EQ(r.status, 200);
        CHECK(jp.parse(r.body).get(el) == simdjson::SUCCESS);
        for (simdjson::dom::element h : el["handles"].get_array()) {
            out.emplace_back(h["name"].get_string().value());
        }
        return out;
    };
    const std::vector<std::string> pinned{"agents/repo@v1"};

    {
        LiveApi http(engine, dir.string());
        CHECK(names(http).empty());
        CHECK_EQ(http("POST", "/v1/cache/pin", pin).status, 200);
        CHECK(names(http) == pinned);
        CHECK_EQ(http("POST", "/v1/cache/pin", R"({"name":"../x","prompt":"p"})").status, 400);
    }
    CHECK(fs::exists(dir / "handles.manifest"));
    {
        LiveApi http(engine, dir.string());  // reload
        CHECK(names(http) == pinned);
        CHECK_EQ(http("DELETE", "/v1/cache/agents/repo@v1").status, 200);
        CHECK_EQ(http("DELETE", "/v1/cache/agents/repo@v1").status, 404);
    }
    {
        LiveApi http(engine, dir.string());
        CHECK(names(http).empty());
    }
    // A corrupt manifest is quarantined and serving continues.
    if (std::FILE* f = std::fopen((dir / "handles.manifest").c_str(), "wb")) {
        std::fputs("not a manifest", f);
        std::fclose(f);
    }
    {
        LiveApi http(engine, dir.string());
        CHECK(names(http).empty());
        CHECK(fs::exists(dir / "handles.manifest.corrupt"));
        CHECK_EQ(http("POST", "/v1/cache/pin", pin).status, 200);
    }
    // An unusable directory (a regular file) leaves the registry in memory.
    {
        LiveApi http(engine, (dir / "handles.manifest").string());
        CHECK_EQ(http("POST", "/v1/cache/pin", pin).status, 200);
        CHECK(names(http) == pinned);
    }
    // An engine-owned registry takes precedence over the bridge's.
    {
        armature::cache::CacheHandleRegistry own;
        engine.use_own_handles(&own);
        LiveApi http(engine);
        CHECK_EQ(http("POST", "/v1/cache/pin", pin).status, 200);
        CHECK(own.get("agents/repo@v1").has_value());
        engine.use_own_handles(nullptr);
        CHECK(names(http).empty());
    }
    fs::remove_all(dir);
}

void test_wow_verify_parity() {
    fmt::print("[TEST] Wow bridge: /v1/debug/verify-parity restores the exact A/B flags...\n");
    WowEngine engine;
    LiveApi   http(engine);
    engine.set_next_output_tokens({kContentText, 'c', kEos}, dynamo::FinishReason::Stop);
    const std::string body = R"({"messages":[{"role":"user","content":"q"}],"max_tokens":8})";
    auto is = [](const armature::RuntimeAbFlags& f, bool spec) {
        return f.spec_enabled == spec && !f.head_screen_enabled && f.cut_override == 0.42f;
    };
    for (const bool prior_spec : {false, true}) {
        for (const bool fail : {false, true}) {
            CHECK(engine.set_runtime_ab_flags(prior_spec, false, 0.42f).ok());
            (void)engine.take_sets();
            if (fail) engine.fail_next_enable();
            const auto r = http("POST", "/v1/debug/verify-parity", body);
            if (fail) {
                CHECK(r.status >= 500);
            } else {
                CHECK_EQ(r.status, 200);
                CHECK(contains(r.body, "\"parity\":true"));
                CHECK(contains(r.body, "\"ab_toggle_supported\":true"));
            }
            const auto sets = engine.take_sets();
            CHECK_EQ(sets.size(), 3u);  // off, on, restore
            if (sets.size() == 3u) {
                CHECK(is(sets[0], false));
                CHECK(is(sets[1], true));
                CHECK(is(sets[2], prior_spec));
            }
            CHECK(is(engine.runtime_ab_flags(), prior_spec));
        }
    }

    // Default hook: spec state follows the metrics snapshot.
    MockEngine bare;
    bare.set_spec_enabled(true);
    CHECK(bare.runtime_ab_flags().spec_enabled);
    CHECK(bare.runtime_ab_flags().head_screen_enabled);
}

} // namespace

int main(int /*argc*/, char** argv) {
    test_prometheus_serializer();
    test_serve_cli(std::filesystem::path(argv[0]).parent_path() / "dynamo-serve");
    test_http_server_contract();
    test_empty_parser_factory();
    test_wave6_bridge();
    test_wow_observability();
    test_wow_corpus();
    test_wow_cache_handles();
    test_wow_verify_parity();
    if (g_failures == 0) {
        fmt::print("ALL SERVER CONTRACT TESTS PASSED!\n");
        return 0;
    }
    fmt::print(stderr, "{} TEST ASSERTION(S) FAILED!\n", g_failures);
    return 1;
}

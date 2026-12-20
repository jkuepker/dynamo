#pragma once

// src/server/server_internal.hpp — Thin Dynamo server bridge over `armature::server`
// (HTTP/1.1 + SSE transport, OpenAI/localeval API router, Prometheus serializer).

#include "dynamo/engine.hpp"
#include "dynamo/tokenizer.hpp"
#include "../../third_party/armature/src/server/server_internal.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace dynamo::server {

using ParserFactory    = armature::server::ParserFactory;
using HttpRequest      = armature::server::HttpRequest;
using HttpResponse     = armature::server::HttpResponse;
using SseWriter        = armature::server::SseWriter;
using RequestHandler   = armature::server::RequestHandler;
using HttpServerConfig = armature::HttpServerConfig;
using HttpServer       = armature::server::HttpServer;

// Redacted launch metadata surfaced on `GET /server_info` and `GET /props`.
struct ServerLaunchMeta {
    std::string quant           = "p12";
    std::string spec_cut        = "adaptive";
    std::string ssd_cache_dir;
    std::string dflash_model;
    uint32_t    dflash_k        = 0;
    std::string dflash_prec;
    int         dflash_tree     = -1; // -1 = auto/env, 0 = chain, 1 = tree
    std::string metal_toolchain = "metal4.0";
    std::string build_info      = "dynamo v2 C++20/Metal4";   // dynamo-serve appends " (<family>)"
    // v2 (roadmap §8.2): fallbacks when Engine::server_info() leaves them empty / 0.
    std::string model_family;               // "inkling2" | "qwen4" (ModelBackend::family_name())
    uint32_t    bundle_format_version = 0;  // `.dynamo` header format_version (1 | 2)
};

// Format Prometheus text exposition (`vllm:*` + `dynamo_*`), delegating to `armature::format_prometheus_metrics`
// with `metric_prefix = "dynamo"`. Omits `vllm:spec_decode_*` and `dynamo_dflash2_*` when `snap.spec_enabled == false`
// (localeval `absent_is_off`).
std::string format_prometheus_metrics(const PrometheusSnapshot& snap);

// Same as above, plus the v2 info gauge `dynamo_model_info{family="<family>",format="v<N>"} 1` appended last
// (`family` empty => "unknown").
std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version);

// OpenAI & localeval-compliant HTTP/SSE API router delegating to `armature::server::OpenAiApiHandler`.
class OpenAiApiHandler {
public:
    // `tokenizer` and `chat_template` must outlive the handler. An empty `parser_factory` (or one returning
    // nullptr) falls back to `StreamDeltaParser::create(tokenizer, starts_in_reasoning)`.
    OpenAiApiHandler(Engine& engine,
                     const Tokenizer& tokenizer,
                     const ChatTemplateRenderer& chat_template,
                     ParserFactory parser_factory,
                     ServerLaunchMeta launch_meta = {});
    ~OpenAiApiHandler();

    OpenAiApiHandler(const OpenAiApiHandler&) = delete;
    OpenAiApiHandler& operator=(const OpenAiApiHandler&) = delete;

    void set_active_connections_source(std::function<uint32_t()> fn);

    void handle(const HttpRequest& req,
                SseWriter* writer,
                HttpResponse* out_resp,
                bool* handled_via_writer);

private:
    std::unique_ptr<armature::Engine>                   adapter_;
    std::unique_ptr<armature::server::OpenAiApiHandler> impl_;
};

} // namespace dynamo::server

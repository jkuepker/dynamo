// src/server/dynamo_server_bridge.cpp — Thin adapter mounting `dynamo::Engine` onto `armature::server`
// (HTTP/1.1 + SSE, OpenAI/localeval API, Prometheus). Preserves the `dynamo_*` metric prefix and every
// pre-adoption `GET /server_info` / `GET /props` / `GET /metrics` field.

#include "server_internal.hpp"

#include "armature/auto_tune.hpp"
#include "armature/cache_handles.hpp"

#include <sys/sysctl.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dynamo::server {
namespace {

std::string family_to_string(ModelFamily f) {
    switch (f) {
        case ModelFamily::Inkling2:    return std::string(armature::families::kInkling2);
        case ModelFamily::Qwen4:       return std::string(armature::families::kQwen4);
        case ModelFamily::MuseGlimmer: return std::string(armature::families::kMuseGlimmer);
        case ModelFamily::NemoChonk:   return std::string(armature::families::kNemoChonk);
        case ModelFamily::Unknown:     return {};
    }
    return {};
}

armature::ExtraMetric make_counter(const char* name, const char* help, uint64_t v) {
    armature::ExtraMetric m;
    m.name    = name;
    m.type    = "counter";
    m.help    = help;
    m.is_int  = true;
    m.int_val = v;
    return m;
}

armature::PrometheusSnapshot to_armature_metrics(const PrometheusSnapshot& s) {
    armature::PrometheusSnapshot out;
    out.metric_prefix            = "dynamo";
    out.requests_running         = s.requests_running;
    out.requests_waiting         = s.requests_waiting;
    out.prompt_tokens_total      = s.prompt_tokens_total;
    out.generation_tokens_total  = s.generation_tokens_total;
    out.prefix_cache_hits_total  = s.prefix_cache_hits_total;
    out.prefix_cache_queries_tot = s.prefix_cache_queries_tot;
    out.spec_enabled             = s.spec_enabled;
    out.spec_draft_tokens_total  = s.spec_draft_tokens_total;
    out.spec_accepted_total      = s.spec_accepted_total;
    out.spec_drafts_total        = s.spec_drafts_total;
    out.suffix_draft_tokens_tot  = s.suffix_draft_tokens_tot;
    out.suffix_accepted_tot      = s.suffix_accepted_tot;
    out.ssd_cache_hits_total     = s.ssd_cache_hits_total;
    out.ssd_cache_read_bytes_tot = s.ssd_cache_read_bytes_tot;
    out.ssd_cache_read_secs_tot  = s.ssd_cache_read_secs_tot;
    out.kv_pages_used            = s.kv_pages_used;
    out.kv_pages_total           = s.kv_pages_total;
    out.gpu_step_seconds_sum     = s.gpu_step_seconds_sum;
    out.gpu_step_count           = s.gpu_step_count;
    out.ple_gather_seconds       = s.ple_gather_seconds;

    // Standalone DFlash2 drafter counters follow the same `absent_is_off` contract as `vllm:spec_decode_*`:
    // omitted entirely when spec is off (even with non-zero internal counters).
    if (s.spec_enabled) {
        out.extra_metrics.push_back(make_counter("dflash2_draft_tokens_total",
                                                 "Standalone DFlash2 drafter proposed tokens.",
                                                 s.dflash2_draft_tokens_tot));
        out.extra_metrics.push_back(make_counter("dflash2_accepted_tokens_total",
                                                 "Standalone DFlash2 drafter accepted tokens.",
                                                 s.dflash2_accepted_tot));
    }
    return out;
}

// Physical unified memory; 0 when the OS will not say (no plan is made up in that case).
uint64_t host_memory_bytes() noexcept {
    uint64_t bytes = 0;
    size_t   len   = sizeof(bytes);
    return ::sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) == 0 ? bytes : 0;
}

class DynamoEngineAdapter final : public armature::Engine {
public:
    DynamoEngineAdapter(dynamo::Engine& eng, ServerLaunchMeta meta)
        : eng_(eng), meta_(std::move(meta)), host_mem_bytes_(host_memory_bytes()) {
        if (!meta_.ssd_cache_dir.empty()) {
            // A corrupt manifest is quarantined and the registry stays open; any other error leaves it in memory.
            const Status st = server_cache_handles_.open(meta_.ssd_cache_dir);
            if (!st.ok()) {
                std::fprintf(stderr, "dynamo: warning: cache handles: %s\n", st.message.c_str());
            }
        }
    }

    std::string family() const override { return family_to_string(eng_.family()); }
    Status      start() override { return eng_.start(); }
    void        stop() override { eng_.stop(); }
    bool        is_ready() const noexcept override { return eng_.is_ready(); }

    Status submit(GenerationRequest req, TokenCallback on_event) override {
        return eng_.submit(std::move(req), std::move(on_event));
    }

    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                uint32_t top_k,
                                PromptLogprobsResult* out) override {
        return eng_.eval_prompt_logprobs(prompt_tokens, top_k, out);
    }

    Status set_runtime_ab_flags(bool spec_enabled,
                                bool head_screen_enabled,
                                float cut_override) override {
        return eng_.set_runtime_ab_flags(spec_enabled, head_screen_enabled, cut_override);
    }

    armature::RuntimeAbFlags runtime_ab_flags() const override { return eng_.runtime_ab_flags(); }

    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override { return eng_.morph_corpus(); }

    armature::cache::CacheHandleRegistry* cache_handles() noexcept override {
        armature::cache::CacheHandleRegistry* own = eng_.cache_handles();
        return own != nullptr ? own : &server_cache_handles_;
    }

    armature::PrometheusSnapshot metrics_snapshot() const override {
        return to_armature_metrics(eng_.metrics_snapshot());
    }

    std::vector<SlotStatus> slots_status() const override {
        return eng_.slots_status();
    }

    armature::ServerInfo server_info() const override {
        const ServerInfo src = eng_.server_info();
        const char* env_dflash_mode = std::getenv("DYNAMO_DFLASH_MODE");
        const char* env_dflash_dir  = std::getenv("DYNAMO_DFLASH_DIR");
        const char* env_dflash_k    = std::getenv("DYNAMO_DFLASH_K");
        const char* env_dflash_prec = std::getenv("DYNAMO_DFLASH_PREC");
        const char* env_dflash_tree = std::getenv("DYNAMO_DFLASH_TREE");

        const bool info_has_dflash = (src.spec_mode == "dflash" ||
                                      src.spec_mode == "dflash-tree" ||
                                      src.spec_mode == "dflash-chain" ||
                                      src.spec_mode == "dflash-tree-cascade" ||
                                      src.spec_mode == "dflash-cascade");
        const bool is_dflash = (env_dflash_mode && std::string_view(env_dflash_mode) == "dflash") ||
                               !meta_.dflash_model.empty() ||
                               info_has_dflash;

        bool dflash_tree_on = false;
        if (is_dflash) {
            if (meta_.dflash_tree >= 0) {
                dflash_tree_on = (meta_.dflash_tree != 0);
            } else if (env_dflash_tree && env_dflash_tree[0] != '\0') {
                const std::string_view tv(env_dflash_tree);
                dflash_tree_on = (tv != "0" && tv != "false" && tv != "off" && tv != "no");
            } else if (src.spec_mode == "dflash-chain") {
                dflash_tree_on = false;
            } else {
                dflash_tree_on = true;
            }
        }

        const std::string dflash_dir = !meta_.dflash_model.empty()
                                           ? meta_.dflash_model
                                           : (env_dflash_dir ? std::string(env_dflash_dir) : std::string());
        const std::string dflash_prec = !src.dflash_prec.empty()
                                            ? src.dflash_prec
                                            : (!meta_.dflash_prec.empty()
                                                   ? meta_.dflash_prec
                                                   : (env_dflash_prec ? std::string(env_dflash_prec)
                                                                      : std::string("int4_g32")));
        uint32_t eff_spec_k = src.spec_max_k;
        if (meta_.dflash_k > 0) {
            eff_spec_k = meta_.dflash_k;
        } else if (is_dflash && env_dflash_k && env_dflash_k[0] != '\0') {
            eff_spec_k = static_cast<uint32_t>(std::strtoul(env_dflash_k, nullptr, 10));
        }

        armature::ServerInfo out;
        out.model_id              = src.model_id;
        out.model_root            = src.model_root;
        out.system_fingerprint    = src.system_fingerprint;
        out.git_sha               = src.git_sha;
        out.weight_tier           = src.weight_tier;
        out.draft_tier            = is_dflash ? std::string("dflash2") : src.draft_tier;
        out.kv_dtype              = src.kv_dtype;
        out.spec_mode             = is_dflash ? std::string("dflash") : src.spec_mode;
        out.model_family          = src.model_family;
        out.owned_by              = "dynamo";
        out.bundle_format_version = src.bundle_format_version;
        out.max_model_len         = src.max_model_len;
        out.max_num_seqs          = src.max_num_seqs;
        out.prefill_chunk         = src.prefill_chunk;
        out.busy_chunk            = src.busy_chunk;
        out.spec_max_k            = eff_spec_k;
        out.tp_size               = 1;
        out.dp_size               = 1;
        out.ep_size               = 1;
        out.ssd_cache_on          = src.ssd_cache_on;
        out.auto_tune_json        = src.auto_tune_json;
        if (out.auto_tune_json.empty() && src.max_model_len > 0 && host_mem_bytes_ > 0) {
            // The engine contract carries no weight or per-token KV sizes, so those stay 0 (unknown): the plan
            // reports the OS reserve, `zero_swap_safe: false` and a warning instead of guessed budgets.
            armature::AutoTuneProbe probe;
            probe.device_kind             = armature::AutoTuneDeviceKind::MetalUma;
            probe.total_mem_bytes         = host_mem_bytes_;
            probe.requested_max_model_len = src.max_model_len;
            out.auto_tune_json = armature::format_auto_tune_json(armature::plan_auto_tune(probe));
        }

        // Dynamo-specific fields emitted verbatim on `/server_info` (pre-adoption keys preserved).
        if (!dflash_dir.empty()) {
            out.extra_fields.push_back({"dflash_model", dflash_dir, false});
        }
        if (is_dflash) {
            out.extra_fields.push_back({"dflash_prec", dflash_prec, false});
        }
        out.extra_fields.push_back({"dflash_tree", dflash_tree_on ? "true" : "false", true});
        out.extra_fields.push_back({"metal_toolchain", meta_.metal_toolchain, false});
        return out;
    }

private:
    dynamo::Engine&  eng_;
    ServerLaunchMeta meta_;
    const uint64_t   host_mem_bytes_;
    armature::cache::CacheHandleRegistry server_cache_handles_;
};

armature::ServerLaunchMeta to_armature_meta(const ServerLaunchMeta& m) {
    armature::ServerLaunchMeta out;
    out.quant                 = m.quant;
    out.spec_cut              = m.spec_cut;
    out.ssd_cache_dir         = m.ssd_cache_dir;
    out.build_info            = m.build_info;
    out.model_family          = m.model_family;
    out.bundle_format_version = m.bundle_format_version;
    return out;
}

} // namespace

std::string format_prometheus_metrics(const PrometheusSnapshot& snap) {
    return armature::format_prometheus_metrics(to_armature_metrics(snap));
}

std::string format_prometheus_metrics(const PrometheusSnapshot& snap,
                                      std::string_view model_family,
                                      uint32_t bundle_format_version) {
    std::string out = format_prometheus_metrics(snap);
    // v2 additive info gauge (roadmap §8.2), appended last so every v0.18.0 line keeps its order.
    // Label values are backend family names / small integers: no escaping needed beyond the guard below.
    std::string family(model_family.empty() ? std::string_view("unknown") : model_family);
    for (char& c : family) {
        if (c == '"' || c == '\\' || c == '\n') c = '_';
    }
    out.append("# HELP dynamo_model_info Served model family and .dynamo bundle format version.\n"
               "# TYPE dynamo_model_info gauge\n"
               "dynamo_model_info{family=\"");
    out.append(family);
    out.append("\",format=\"v");
    out.append(std::to_string(bundle_format_version));
    out.append("\"} 1\n");
    return out;
}

OpenAiApiHandler::OpenAiApiHandler(Engine& engine,
                                   const Tokenizer& tokenizer,
                                   const ChatTemplateRenderer& chat_template,
                                   ParserFactory parser_factory,
                                   ServerLaunchMeta launch_meta)
    : adapter_(std::make_unique<DynamoEngineAdapter>(engine, launch_meta)),
      impl_(std::make_unique<armature::server::OpenAiApiHandler>(
          *adapter_, tokenizer, chat_template, std::move(parser_factory), to_armature_meta(launch_meta))) {}

OpenAiApiHandler::~OpenAiApiHandler() = default;

void OpenAiApiHandler::set_active_connections_source(std::function<uint32_t()> fn) {
    impl_->set_active_connections_source(std::move(fn));
}

void OpenAiApiHandler::handle(const HttpRequest& req,
                              SseWriter* writer,
                              HttpResponse* out_resp,
                              bool* handled_via_writer) {
    impl_->handle(req, writer, out_resp, handled_via_writer);
}

} // namespace dynamo::server

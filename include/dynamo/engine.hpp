#pragma once

// include/dynamo/engine.hpp — Frozen Step-0 Inference Engine, Spec Cascade & `localeval` Contract
//
// Connects Worker 4 (`src/model/`), Worker 5 (`src/cache/scheduler.cpp`), and Worker 6 (`src/server/`).
// Exposes 100% of fields required by `localeval` (`speed`, `quality`, `suite`, `accuracy`, `agent`):
//   - Streaming token deltas with exact `cached_tokens`, `prompt_tokens`, `completion_tokens`, `timings`
//   - Teacher-forced `/v1/completions` `prompt_logprobs` (KL21 accuracy gate)
//   - Prometheus gauges & conditional spec counters (`vllm:*` compatible + `dynamo_*` telemetry)
//   - `/slots` status & `/server_info` redacted launch metadata
//   - Stage-0 Suffix Automaton + Stage-1 DSpark MTP7 adaptive confidence controller

#include "dynamo/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dynamo {

struct GenerationRequest {
    uint64_t             request_id     = 0;
    std::vector<int32_t> prompt_tokens;
    SamplingParams       sampling;
    std::string          json_schema;        // Non-empty enables constrained JSON grammar mask
    bool                 stream         = true;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct TokenStreamEvent {
    std::vector<int32_t> token_ids;          // 1..16 newly accepted tokens emitted this step
    FinishReason         finish_reason = FinishReason::None;
    RequestMetrics       metrics;            // Populated on final event (finish_reason != None)
    std::string          error_message;
};

using TokenCallback = std::function<void(const TokenStreamEvent&)>;

// Teacher-forced `POST /v1/completions` (`prompt_logprobs: K`) result for `localeval accuracy` KL21 gate.
struct LogprobEntry {
    int32_t token_id = 0;
    float   logprob  = 0.0f; // Raw temperature-1.0 log-softmax after final_logit_softcap=30
    int32_t rank     = 0;    // 1-based rank
};

struct PromptLogprobsResult {
    std::vector<int32_t>                  prompt_token_ids;
    // Length == prompt_token_ids.size(); index 0 is empty (serialized as JSON `null`).
    // Index j >= 1 holds top-K entries PLUS the actual prompt_token_ids[j] entry if outside top-K.
    std::vector<std::vector<LogprobEntry>> rows;
    double                                 eval_ms = 0.0;
};

// Snapshot serialized verbatim by `GET /metrics` (src/server/metrics.cpp).
// NOTE: When `spec_enabled == false`, server MUST OMIT `vllm:spec_decode_*` lines so `localeval`'s
// `ENGINES["vllm"]` (`absent_is_off: True`) classifies the lane as `plain` and claims `lane-counters`!
struct PrometheusSnapshot {
    // vLLM-compatible gauges & counters read by localeval client.py / protocol.py / agent.py:
    uint64_t requests_running         = 0; // vllm:num_requests_running
    uint64_t requests_waiting         = 0; // vllm:num_requests_waiting
    uint64_t prompt_tokens_total      = 0; // vllm:prompt_tokens_total
    uint64_t generation_tokens_total  = 0; // vllm:generation_tokens_total
    uint64_t prefix_cache_hits_total  = 0; // vllm:prefix_cache_hits_total
    uint64_t prefix_cache_queries_tot = 0; // vllm:prefix_cache_queries_total

    // Speculative decoding counters (emit vllm:spec_decode_* ONLY when spec_enabled == true):
    bool     spec_enabled             = false;
    uint64_t spec_draft_tokens_total  = 0; // vllm:spec_decode_num_draft_tokens_total
    uint64_t spec_accepted_total      = 0; // vllm:spec_decode_num_accepted_tokens_total
    uint64_t spec_drafts_total        = 0; // vllm:spec_decode_num_drafts_total (verify passes)

    // Dynamo-specific internal telemetry (`dynamo_*` prefix — never collides with localeval ENGINES):
    uint64_t suffix_draft_tokens_tot  = 0; // Stage-0 Suffix-Automaton proposed tokens
    uint64_t suffix_accepted_tot      = 0; // Stage-0 Suffix-Automaton accepted tokens
    uint64_t dflash2_draft_tokens_tot = 0; // Standalone DFlash2 proposed tokens
    uint64_t dflash2_accepted_tot     = 0; // Standalone DFlash2 accepted tokens
    uint64_t ssd_cache_hits_total     = 0;
    uint64_t ssd_cache_read_bytes_tot = 0;
    double   ssd_cache_read_secs_tot  = 0.0;
    uint64_t kv_pages_used            = 0;
    uint64_t kv_pages_total           = 0;
    double   gpu_step_seconds_sum     = 0.0;
    uint64_t gpu_step_count           = 0;
    double   ple_gather_seconds       = -1.0; // < 0 => omitted; >= 0 => emitted as dynamo_ple_gather_seconds
};

// Per-slot snapshot serialized by `GET /slots` (llama.cpp-compatible idle check backup).
struct SlotStatus {
    uint32_t id             = 0;
    bool     is_processing  = false;
    uint32_t n_ctx          = 0;
    uint32_t prompt_tokens  = 0;
    uint32_t cached_tokens  = 0;
    uint32_t decoded_tokens = 0;
};

// Redacted server metadata for `GET /server_info`, `GET /v1/models`, and `system_fingerprint`.
struct ServerInfo {
    std::string model_id;
    std::string model_root;
    std::string system_fingerprint;
    std::string git_sha;
    std::string weight_tier;
    std::string draft_tier;
    std::string kv_dtype;
    std::string spec_mode;
    std::string dflash_prec;
    std::string model_family;               // v2: "inkling2" | "qwen4" (ModelBackend::family_name())
    uint32_t    bundle_format_version = 0;  // v2: `.dynamo` header format_version (1 | 2)
    uint32_t    max_model_len  = 65536;
    uint32_t    max_num_seqs   = 16;
    uint32_t    prefill_chunk  = 2048;
    uint32_t    busy_chunk     = 2048;
    uint32_t    spec_max_k     = 7;
    bool        ssd_cache_on   = false;
};

// Stage-0 <5 us CPU Suffix-Automaton / Context-Copy Prompt-Lookup Drafter.
class SuffixAutomaton {
public:
    virtual ~SuffixAutomaton() = default;

    static std::unique_ptr<SuffixAutomaton> create(uint32_t min_ngram = 6,
                                                   uint32_t confident_match = 24,
                                                   uint32_t max_copy_k = 16,
                                                   uint32_t cooldown_steps = 16);

    virtual void reset() = 0;
    virtual void ingest(const int32_t* tokens, size_t count) = 0;

    // Proposes up to `max_k` continuation tokens if current suffix (>= min_ngram) appears earlier.
    // Returns number of proposed tokens (0 if no match or parked by hysteresis).
    virtual uint32_t propose(int32_t* out_draft_ids, uint32_t max_k) const = 0;

    // Feedback from verify step to enable hysteresis (if copy fails twice consecutively, raise min_ngram).
    virtual void record_outcome(uint32_t proposed, uint32_t accepted) = 0;

    // Length of longest active suffix match (0 when none / unimplemented).
    virtual size_t last_match_len() const noexcept { return 0; }
};

// Online adaptive confidence cutoff controller (`cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)`).
struct AdaptiveSpecState {
    double   t1_ms_ema      = 10.0; // Estimated 1-row step time
    double   row_slope_r    = 0.16; // Normalized marginal verify cost (dT_v / dK) / T_1
    float    current_cut    = 0.50f;
    uint64_t samples        = 0;

    void update(uint32_t verify_rows, double verify_ms) noexcept;
    float recommended_cut(const SpecConfig& cfg) const noexcept;
};

// Top-level inference engine facade owned by Worker 4/5 and called by Worker 6 HTTP server & Worker 7 bench CLI.
class Engine {
public:
    virtual ~Engine() = default;

    // v0.18.0 compatibility shim (src/models/registry.cpp): ModelRegistry::resolve(cfg.model_path, cfg.family)
    // -> ModelBackend::create_engine(cfg, info, out).
    static Status create(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

    // Model family served by this engine (concrete engines are `final`; never called in hot loops).
    virtual ModelFamily family() const noexcept = 0;

    // Start / stop background GPU scheduler thread.
    virtual Status start() = 0;
    virtual void   stop() = 0;
    virtual bool   is_ready() const noexcept = 0;

    // Submit async streaming chat/completion generation request.
    virtual Status submit(GenerationRequest req, TokenCallback on_event) = 0;

    // Teacher-forced `prompt_logprobs` evaluation for `POST /v1/completions` (KL21 gate).
    virtual Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens,
                                        uint32_t top_k,
                                        PromptLogprobsResult* out) = 0;

    // Offline distillation tap + top-k teacher logit capture (`dynamo-bench --mode tap-dump`).
    virtual Status dump_taps(const std::vector<int32_t>& prompt_tokens,
                             uint32_t top_k,
                             const std::string& out_dir) {
        (void)prompt_tokens; (void)top_k; (void)out_dir;
        return Status::Err(ErrorCode::Unsupported, "dump_taps not supported by this backend");
    }

    // Direct synchronous single-prompt benchmark hook (for `dynamo-bench` paired ABBA & runtime flag toggles).
    virtual Status set_runtime_ab_flags(bool spec_enabled,
                                        bool head_screen_enabled,
                                        float cut_override) = 0;

    virtual PrometheusSnapshot      metrics_snapshot() const = 0;
    virtual std::vector<SlotStatus> slots_status() const = 0;
    virtual ServerInfo              server_info() const = 0;
};

} // namespace dynamo

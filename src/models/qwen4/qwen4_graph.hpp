#pragma once

// src/models/qwen4/qwen4_graph.hpp — `Qwen4Engine final`: the monomorphic Qwen4 forward graph + scheduler (M2).
//
// Forward (contract §0–§7): embed -> 4-stream HC -> [PLE before layer ple_layer's attention HC] ->
//   per layer { HcRead -> GDN (chunked WY/UT for prompt rows, recurrent for generated rows) or gated full
//   attention with the QSA indexer (attn_ref for prompt rows, attn_decode for generated rows) -> HcWrite fused in
//   the out projection -> HcRead -> sparse MoE (8-row blocks, HcWrite fused in combine) } -> final mixer -> lm_head.
// Prompt passes run on the absolute 64-token grid (resume granularity 64); every pass boundary except the prompt
// end is a multiple of 64, and the prompt is split at floor64(P) where the prefix snapshot is captured.
// Decode: B <= 16 slots, one R = 1 step per slot (sequential), speculative decoding off (M3).
//
// Hot-path rules (AGENTS.md §2.1): no virtual calls, std::function, per-layer heap allocation or string lookups
// inside a pass (weights resolved to POD views at load, scratch preallocated, KV views cached per pass).
// Pure C++ header (no Metal / ObjC types).

#include "qwen4_config.hpp"
#include "qwen4_weights.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace dynamo::qwen4 {

// Test-only synchronous forward hook (G1 / parity / resume suites). Runs on the caller thread under the engine's
// execution lock; never used by the serving path.
struct DebugForwardOptions {
    bool     use_prefix_cache = false; // lookup_and_restore before the prompt + capture at floor64(P)
    bool     all_logits       = false; // logits of every evaluated prompt row (else only the last prompt row)
    bool     collect_layers   = false; // per-layer X (after the MoE HcWrite) + final mixer output for prompt rows
    uint32_t greedy_tokens    = 0;     // greedy R = 1 decode steps after the prompt (logits of each recorded)
};

struct DebugForwardResult {
    uint32_t cached_tokens = 0;              // resume cursor from the prefix cache (0 = cold)
    uint32_t first_row     = 0;              // first evaluated prompt row (== cached_tokens)
    bool     from_ram      = false;
    bool     from_ssd      = false;
    std::vector<float>    logits;            // [rows, V] F32 (all_logits) or [1, V] (last prompt row)
    std::vector<std::vector<uint16_t>> layer_x; // [L][rows * hc * D] BF16 (collect_layers)
    std::vector<uint16_t> final_h;           // [rows, D] BF16 (collect_layers)
    // QSA selection actually used per full layer (collect_layers): qsa_count[f][t] = #selected groups of row t
    // (UINT32_MAX = dense path: every complete group visible), qsa_sel[f][t * budget_groups + i] (qsa_topk order).
    std::vector<std::vector<uint32_t>> qsa_count;
    std::vector<std::vector<int32_t>>  qsa_sel;
    std::vector<std::vector<int32_t>>  router_ids; // [L][rows * top_k] routed expert ids (collect_layers)
    std::vector<uint32_t> ple_rows;          // [rows, ple heads] CPU n-gram row ids (collect_layers)
    std::vector<uint16_t> ple_e;             // [rows, ple embed_dim] BF16 dequantized staging (collect_layers)
    std::vector<uint16_t> ple_x;             // [rows, hc * D] BF16 stream right after the PLE block (collect_layers)
    std::vector<int32_t>  gen_tokens;        // first token = argmax of the last prompt row, then greedy steps
    std::vector<float>    gen_logits;        // [greedy_tokens, V] logits of each decode step
};

struct EngineMemoryReport {
    uint64_t slot_wired_bytes    = 0; // one Qwen4SlotState (wired part)
    uint64_t scratch_bytes       = 0;
    uint32_t pass_rows           = 0;
    uint32_t slots               = 0;
};

class Qwen4Engine final : public Engine {
public:
    // Returns Unsupported for anything but a Qwen4 `.dynamo` v2 bundle (e.g. a peeked v0 / v1 header).
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<Qwen4Engine>* out);
    ~Qwen4Engine() override;

    ModelFamily family() const noexcept override { return ModelFamily::Qwen4; }
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;
    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override;
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override;
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // ---- test hooks ----------------------------------------------------------------------------------------
    Status             debug_forward(const std::vector<int32_t>& ids, const DebugForwardOptions& opts,
                                     DebugForwardResult* out);
    ResidencyAudit     residency_audit() const;
    uint64_t           unwired_ple_bytes_in_residency_sets() const;
    const Qwen4Config& config() const noexcept;
    EngineMemoryReport memory_report() const noexcept;

    struct Impl;

private:
    Qwen4Engine();
    std::unique_ptr<Impl> impl_;
};

} // namespace dynamo::qwen4

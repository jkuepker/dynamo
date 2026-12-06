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
    std::vector<int32_t>  shared_page_ids;   // radix-shared full pages restored by the lookup ([0, cached / pt))
    std::vector<int32_t>  mirrored_page_ids; // pool pages whose QSA index plane this prompt wrote at capture
    std::vector<int32_t>  resume_page_ids;   // every slot page right after the lookup (incl. the resume page)
    uint32_t              lookup_requeries = 0; // lookups repeated to get an exclusive (non-radix) resume page
    std::vector<int32_t>  gen_tokens;        // first token = argmax of the last prompt row, then greedy steps
    std::vector<float>    gen_logits;        // [greedy_tokens, V] logits of each decode step
};

// CPU sampling-filter scratch: sized to the vocabulary once per engine (no per-step heap allocation).
struct SamplingFilterScratch {
    std::vector<int32_t> order; // [V] token ids, filtered prefix sorted by (logit desc, id asc)
    std::vector<double>  prob;  // [V] temperature-scaled unnormalised probabilities of the sorted prefix
};

// Total order used for every logit ranking: numbers by value descending, ties -> lower id, NaN after every number
// (NaN vs NaN -> lower id). A strict weak ordering even with NaN logits.
inline bool logit_ranks_before(const float* l, int32_t a, int32_t b) noexcept {
    const float x = l[a], y = l[b];
    const bool xn = x != x, yn = y != y;
    if (xn != yn) return yn;
    if (!xn && x != y) return x > y;
    return a < b;
}

// T > 0 sampling filter (contract §9.6 / roadmap §9.10 order): top-k -> top-p -> min-p, on the temperature-scaled
// distribution. top-p accumulates the top-k-renormalised probabilities in rank order and keeps the smallest prefix
// reaching top_p (0 < top_p < 1, else disabled); min-p keeps p_i >= min_p * p_max (the ratio is invariant under the
// top-k / top-p renormalisation and p_max always survives). NaN logits are never kept. Excluded logits are set to
// -inf in place; returns the number kept (>= 1; if every logit is NaN, only id 0 is kept, at logit 0).
uint32_t filter_sampling_logits(float* logits, uint32_t V, const SamplingParams& sp, SamplingFilterScratch* scratch);

struct EngineMemoryReport {
    uint64_t slot_wired_bytes    = 0; // one Qwen4SlotState (wired part)
    uint64_t scratch_bytes       = 0;
    uint32_t pass_rows           = 0;
    uint32_t slots               = 0;
    uint32_t page_tokens         = 0; // KV page tokens (radix sharing granularity)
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
    // Fault injection: the next slot acquisition (serving admit or debug hook) fails with Busy.
    void               debug_fail_next_acquire() noexcept;

    struct Impl;

private:
    Qwen4Engine();
    std::unique_ptr<Impl> impl_;
};

} // namespace dynamo::qwen4

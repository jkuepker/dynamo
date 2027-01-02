#pragma once
// src/models/muse_glimmer/mg_graph.hpp — `MuseGlimmerEngine final`: Muse-Glimmer-1.5 forward graph + scheduler.
//
// Forward (contract §3): normed NVFP4 embed -> 52 x { centered input norm -> fused q / k / v / gate GEMV ->
// weightless QK norm (Q * 3.87) -> NeoX RoPE (SWA layers) / NoPE (full) -> KV append -> attention (SWA-2048 ring /
// paged full) -> sigmoid gate -> o_proj -> h += centered post-attn norm (eps 1e-8) -> centered pre-ff norm -> SwiGLU
// MLP -> h += centered post-ff norm (eps 1e-8) } -> STANDARD final norm -> lm_head -> 20 * tanh(x * mult / 20).
//
// One "frame" = one command buffer over 1..16 row groups (one group per slot): GEMVs / norms run over all rows
// (rows-exact, R <= 32), KV append + attention run per group (each group has its own page tables / ring). Prompt
// passes follow the absolute grid G = kv_page_tokens (the prefix-cache resume granularity): a pass never crosses a
// grid point, passes of >= 32 rows use the NAX bf16 GEMM + NAX attention prefill (DYNAMO_NO_MG_PREFILL_NAX=1 ->
// strict 32-row sub-passes), so a resumed prompt runs exactly the passes of a cold one (cold == resumed, 0-bit).
// Decode: B <= 16 slots in one rows-exact frame (0-bit identical to B = 1). With B == 1 and a spec mode, one
// speculative step = (DFlash-2 block draft | suffix-automaton copy) -> flat32 verify (R <= 31; Fast-Verify NAX GEMMs
// for R >= 4 unless strict_rows_exact / DYNAMO_NO_MG_FAST_VERIFY=1) -> accept -> KV fix-up + drafter ingest.
//
// Hot-path rules (AGENTS.md §2.1): no virtual calls (besides the Metal stream), no std::function, no heap allocation
// or string lookups inside a frame (weights are POD views, scratch is preallocated, groups live in fixed arrays).

#include "mg_config.hpp"
#include "mg_constants.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/format.hpp"
#include "dynamo/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace dynamo::muse_glimmer {

// Drafter context ring (all pending rows ingested): K then V bytes per layer for positions [first, df_len).
struct MgDraftRingDebug {
    uint32_t             df_lo = 0, df_len = 0, first = 0;
    std::vector<uint8_t> live;
};

// Test-only synchronous hooks (run on the caller thread under the engine's execution lock).
struct MgDebugOptions {
    bool     use_prefix_cache = false;   // lookup_and_restore + grid capture (like serving)
    bool     all_logits       = false;   // softcapped logits of every evaluated prompt row
    bool     collect_layers   = false;   // per-layer h + drafter taps of the evaluated prompt rows
    uint32_t greedy_tokens    = 0;       // generated tokens (the first = argmax of the last prompt row)
    bool     spec             = false;   // generate with the engine's effective spec mode (B = 1 spec steps)
    bool     gen_logits       = false;   // record the logits behind every generated token (non-spec / R = 1 steps)
    bool     collect_df_ring  = false;   // dump the visible drafter context after the last step
    // Draft oracle (spec only): drafts at depth d follow oracle[gen + d - 1] for d <= force_accept and are wrong after;
    // oracle_tooth puts the oracle token of depth force_accept + 1 into that depth's #2 tooth (chain gets a wrong one).
    std::vector<int32_t> oracle;
    uint32_t force_accept = 0xFFFFFFFFu;
    bool     oracle_tooth = false;
};

struct MgDebugResult {
    uint32_t              cached_tokens = 0;
    std::vector<float>    logits;      // [rows, V] (all_logits) or [1, V]: softcapped
    std::vector<uint16_t> layer_h;     // [L][rows][H] BF16 (collect_layers)
    std::vector<uint16_t> taps;        // [num_taps][rows][H] BF16 (collect_layers, drafter loaded)
    std::vector<int32_t>  gen_tokens;
    std::vector<float>    gen_logits;  // [gen, V] (gen_logits, non-spec)
    MgDraftRingDebug      df_ring;     // collect_df_ring
    uint32_t spec_steps = 0, spec_proposed = 0, spec_accepted = 0, tooth_accepts = 0, max_verify_rows = 0;
};

struct MgDraftDebug {
    std::vector<int32_t>  picks;      // [B - 1] selector picks
    std::vector<int32_t>  top_ids;    // [B - 1, 16]
    std::vector<float>    top_vals;   // [B - 1, 16] softcap(raw * mult)
    std::vector<float>    sel;        // [B - 1, 16] selector logits
    std::vector<float>    logits;     // [B - 1, V] raw drafter logits
    std::vector<uint16_t> layer_x;    // [L][B][H]
    std::vector<uint16_t> hidden;     // [B][H]
    std::vector<uint16_t> fc_out;     // [ctx rows][H] (rows of the last ingest only)
};

struct MgCounters {
    uint64_t prompt_passes = 0, nax_passes = 0, strict_passes = 0;
    uint64_t decode_frames = 0, max_batch = 0;
    uint64_t nax_decode_frames = 0;  // Wave 7: batched decode frames on the NAX bf16 GEMM
    uint64_t spec_batch_frames = 0;  // Wave 7: multi-group (2..4 slot) verify frames
    uint64_t spec_batch_backoffs = 0;  // Wave 7: low acceptance -> batched decode instead for a while
    uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0, tooth_accepts = 0;
    uint64_t suffix_steps = 0, dflash_steps = 0, fast_verify_frames = 0, strict_verify_frames = 0;
    uint64_t ingest_rows = 0, kv_fixups = 0;
    uint64_t ingest_skipped_rows = 0;                  // prompt rows below the drafter window
    uint64_t burst_drain_ticks = 0;                    // ticks that held decode for same-burst prompts
    uint64_t df_deferred_rows = 0, df_flushes = 0;     // 2-cmdbuf loop: rows held back / ingests of them
    uint64_t early_reject_steps = 0, early_reject_rows_saved = 0;  // verify steps that skipped >= 1 lm_head row
    uint64_t morph_steps = 0, morph_teeth_grafted = 0, morph_verify_learned = 0, morph_corpus_pubs = 0;
    uint64_t df_draft_frames = 0, df_batched_blocks = 0;  // draft command buffers / blocks that shared one
    uint64_t graft_rows = 0, graft_accepts = 0;           // MorphSpec branch rows verified / steps accepted on one
    uint64_t pf_fused_layers = 0;                         // layer passes that took the fused q | k | v | g kernel
    uint64_t dyn_budget_steps = 0, dyn_budget_skewed = 0; // Round 3: dynamic spec_batch row budgets / skewed steps
};

class MuseGlimmerEngine final : public Engine {
public:
    static Status create(const EngineConfig& cfg, const BundleInfo& info, std::unique_ptr<MuseGlimmerEngine>* out);
    ~MuseGlimmerEngine() override;

    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
    Status start() override;
    void   stop() override;
    bool   is_ready() const noexcept override;
    Status submit(GenerationRequest req, TokenCallback on_event) override;
    Status eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                PromptLogprobsResult* out) override;
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override;
    armature::RuntimeAbFlags             runtime_ab_flags() const override;
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override;
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // ---- test hooks -------------------------------------------------------------------------------------------
    Status debug_forward(const std::vector<int32_t>& ids, const MgDebugOptions& opts, MgDebugResult* out);
    // Prefill `prefix`, then evaluate `rows` (rows[0] at position |prefix|) either as ONE causal chain verify frame
    // (as_verify, R = |rows| <= 32, masks = chains) or as |rows| R = 1 decode frames. logits: [|rows|, V].
    Status debug_eval_rows(const std::vector<int32_t>& prefix, const std::vector<int32_t>& rows, bool as_verify,
                           std::vector<float>* logits);
    // Prefill `ctx` (taps ingested), then draft one block anchored at (anchor_tok, |ctx|).
    Status debug_draft(const std::vector<int32_t>& ctx, int32_t anchor_tok, MgDraftDebug* out);
    // Lockstep greedy decode of B <= 16 prompts (one decode frame per step): tokens + logits per prompt.
    Status debug_decode_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t steps,
                              std::vector<MgDebugResult>* out);
    // Lockstep speculative generation of 2..4 prompts (n_tokens each, one batched spec step or decode per tick).
    Status debug_spec_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t n_tokens,
                            const SamplingParams& sp, std::vector<std::vector<int32_t>>* out,
                            // oracle drafts from these continuations (forced accept depths / teeth rotate per step)
                            const std::vector<std::vector<int32_t>>* oracle_truth = nullptr);

    Status debug_df_ring(const std::vector<int32_t>& ids, MgDraftRingDebug* out);
    void   debug_set_window_ingest(bool on) noexcept;
    void   debug_set_two_cmdbuf(bool on) noexcept;
    void   debug_set_nax_draft(bool on) noexcept;  // no-op without a drafter / NAX
    bool   nax_draft_enabled() const noexcept;

    const MgConfig& config() const noexcept;
    SpecMode        effective_spec_mode() const noexcept;
    bool            drafter_loaded() const noexcept;
    bool            fast_verify_enabled() const noexcept;
    bool            prefill_nax_enabled() const noexcept;
    bool            morph_spec_enabled() const noexcept;
    const Hash256&  build_fp() const noexcept;
    MgCounters      debug_counters() const noexcept;
    void            debug_reset_counters() noexcept;
    void            debug_set_fast_verify(bool on) noexcept;  // still requires NAX + !strict_rows_exact
    void            debug_set_prefill_nax(bool on) noexcept;  // still requires NAX
    void            debug_set_early_reject(bool on) noexcept;
    void            debug_set_post_eps(float eps) noexcept;   // norm-trap sensitivity probe (tests only)
    std::string     profile_report() const;                    // DYNAMO_MG_PROFILE=1 per-phase breakdown

    struct Impl;

private:
    MuseGlimmerEngine();
    std::unique_ptr<Impl> impl_;
};

// CLI / server_info name of a spec mode ("off" | "suffix" | "dflash2" | "suffix+dflash2").
const char* mg_spec_mode_name(SpecMode m) noexcept;
// Requested -> effective spec mode (Cascade = "family default" -> suffix+dflash2 / suffix). Unsupported modes fail.
Status mg_resolve_spec_mode(SpecMode requested, bool drafter_available, SpecMode* out);
// Sibling companion drafter path: "<dir>/<stem>-assistant.dynamo" for "<dir>/<stem>.dynamo".
std::string mg_default_assistant_path(const std::string& target_path);

// NaN/+-Inf-safe top-k + actual-token prompt logprobs extractor (strict weak ordering; never emits NaN).
void mg_append_prompt_logprobs(const float* logits,
                               uint32_t vocab_size,
                               uint32_t top_k,
                               int32_t actual_token,
                               std::vector<int32_t>* order_scratch,
                               std::vector<LogprobEntry>* out);

// Vocab range validator shared by MuseGlimmerEngine::eval_prompt_logprobs and all debug_* hooks.
inline Status mg_check_vocab(std::span<const int32_t> ids, uint32_t vocab_size, const char* ctx) {
    for (int32_t t : ids) {
        if (t < 0 || static_cast<uint32_t>(t) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument,
                               std::string(ctx != nullptr ? ctx : "muse_glimmer") + ": token outside vocab");
        }
    }
    return Status::Ok();
}

} // namespace dynamo::muse_glimmer

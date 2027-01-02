#pragma once

// src/models/qwen4/qwen4_graph.hpp — `Qwen4Engine final`: the monomorphic Qwen4 forward graph + scheduler (M2).
//
// Forward (contract §0–§7): embed -> 4-stream HC -> [PLE before layer ple_layer's attention HC] ->
//   per layer { HcRead -> GDN (chunked WY/UT for prompt rows, recurrent for generated rows) or gated full
//   attention with the QSA indexer (attn_ref for prompt rows, attn_decode for generated rows) -> HcWrite fused in
//   the out projection -> HcRead -> sparse MoE (8-row blocks, HcWrite fused in combine) } -> final mixer -> lm_head.
// Prompt passes run on the absolute 64-token grid (resume granularity 64); every pass boundary except the prompt
// end is a multiple of 64, and the prompt is split at floor64(P) where the prefix snapshot is captured.
// Prompt passes of >= 16 rows use the Metal 4 NAX kernels (dense GEMM / grouped MoE / chunked GDN / attention).
// Decode: B <= 16 slots in one rows-exact frame (0-bit identical to B = 1); B == 1 with MTP active runs the
// speculative path (MTP draft chain -> R = k + 1 verify -> commit-by-replay), 0-bit identical to Off at T = 0.
// P6Q (qwen4-v2.0.0, !strict_rows_exact only): A8 Dense DynamoQ prefill is default-ON (fused hc_read_nax A8 ->
// gemm_nax_a8; rollbacks DYNAMO_NO_P6Q_A8_PREFILL / _A8_DENSE_PREFILL=1), A8 routed-MoE prefill is opt-in
// DYNAMO_P6Q_A8_MOE_PREFILL=1 / DYNAMO_P6Q_A8_PREFILL=1 (dropped GSM8K-25 96% -> 92% in Stage 2; rollback _MOE=1),
// Fast-Verify (DynamoQ verify frames R >= 4 (P6R; DYNAMO_P6R_FV_MIN_ROWS, P6Q shipped 6) on the BM=16 NAX tile, each
// route keeping its own crossover; DYNAMO_NO_P6Q_FAST_VERIFY=1), and Tree-MTP is opt-in
// DYNAMO_P6Q_MTP_TREE=1 (demoted default-OFF after Stage 2 ABBA; linear chain is default, DYNAMO_NO_P6Q_MTP_TREE=1).
// P6R (!strict_rows_exact only): the linear MTP chain drafts k <= 15 (DYNAMO_P6R_MAX_K; rollback
// DYNAMO_NO_P6R_SPEC_R16=1 -> k <= 7). R = 9..16 verify frames run the Phase D tree16 route on a LINEAR plan (causal)
// with Fast-Verify + full Commit + Next-Draft fusion; T > 0 (exact Mode B, k <= 7) gets Commit + Next-Draft fusion too
// (cached drafts + draft distributions keyed on (S, t0, k, T, seed); DYNAMO_NO_P6R_SAMPLED_FUSE=1 -> unfused, 0-bit
// identical tokens).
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

struct TreePlan;

// Test-only synchronous forward hook (G1 / parity / resume suites). Runs on the caller thread under the engine's
// execution lock; never used by the serving path.
struct DebugForwardOptions {
    bool     use_prefix_cache = false; // lookup_and_restore before the prompt + capture at floor64(P)
    bool     all_logits       = false; // logits of every evaluated prompt row (else only the last prompt row)
    bool     collect_layers   = false; // per-layer X (after the MoE HcWrite) + final mixer output for prompt rows
    uint32_t greedy_tokens    = 0;     // greedy tokens generated after the prompt (logits of each recorded)
    bool     spec             = false; // greedy MTP speculative steps (when MTP is active) instead of R = 1 steps
    uint32_t spec_k           = 0;     // draft length per spec step (0 = 4; clamped to 1..kmax: 7, or <= 15 with P6R)
    std::vector<int32_t> oracle;       // test draft injection: expected generated tokens after the first one
    uint32_t force_accept     = 0xFFFFFFFFu; // with oracle: drafts 1..force_accept follow it, later drafts are wrong
    // P6Q Tree-MTP oracle (greedy, with oracle): 0 = the oracle drives the LINEAR chain (Tree-MTP skipped); 1 = Tree-MTP
    // plan, the trunk (first-child chain) is relabelled from the oracle (depths 1..force_accept follow it, deeper trunk
    // nodes are wrong); 2 = the oracle path runs through an OFF-trunk child of the shallowest branch point (the trunk
    // sibling there is wrong) -> a non-contiguous accepted chain. Sibling tokens stay unique (swap).
    uint32_t tree_oracle      = 0;
    bool     collect_mtp      = false; // MTP logits of every prompt warm row (mtp_logits)
    bool     head_screen      = false; // non-spec steps take the HeadScreen greedy path (gen_logits then empty);
                                       // M5: the prompt-end pick too (logits then empty unless all_logits)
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
    std::vector<int32_t>  mtp_cow_mirrored_page_ids; // COW'd page below the resume cursor: MTP-layer index mirrored
    bool                  mtp_cow_index_match = false; // its pool MTP index plane == the slot's MTP QSA keys (end)
    std::vector<int32_t>  resume_page_ids;   // every slot page right after the lookup (incl. the resume page)
    std::vector<int32_t>  final_page_ids;    // every slot page at the end (after copy-on-write of shared pages)
    uint32_t              lookup_requeries = 0; // lookups repeated to get an exclusive (non-radix) resume page
    std::vector<int32_t>  gen_tokens;        // first token = argmax of the last prompt row, then greedy steps
    std::vector<float>    gen_logits;        // [greedy_tokens, V] logits of each decode step
    std::vector<float>    gen_top_vals;      // debug_decode_batch: greedy top logit of each step (argmax / screen value)
    // MTP (spec / collect_mtp)
    uint32_t              spec_steps = 0, spec_proposed = 0, spec_accepted = 0;
    std::vector<uint32_t> spec_m;            // committed rows per spec step (accepted + 1)
    std::vector<float>    mtp_logits;        // [warm rows, V] MTP logits of prompt rows c = first..P-2 (collect_mtp)
    std::vector<int32_t>  mtp_chain_ids;     // draft ids of the first spec step
    std::vector<float>    mtp_chain_logits;  // [k, V] MTP step logits of the first spec step
    std::vector<int32_t>  spec_drafts;       // MTP draft ids of every spec step (before any oracle override)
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

// Build fingerprint (roadmap §6.6, P6 spec §2.6 / §5.3 P4b): BLAKE3 over model identity + every knob that changes
// resumed numerics. The M5 field block is hashed exactly as M5 did; every P6 salt is appended ONLY when its feature
// is active, so an FP8 bundle with default flags and a non-DFlash2 spec mode keeps the M5 fingerprint byte-for-byte.
struct BuildFpInputs {
    // ---- M5 block (unchanged order) ----
    uint32_t    format_version = 0;
    uint32_t    weight_tier    = 0;
    uint32_t    pass_rows      = 0;       // I.R
    uint32_t    page_tokens    = 0;
    uint32_t    bundle_flags   = 0;
    uint32_t    layout         = 0;       // codec layout version
    SpecMode    m5_mode        = SpecMode::Off; // M5 semantics: Mtp when MTP is active, else Off
    bool        nax_ready      = false;
    bool        m4_nax         = false;   // nax_ready && !DYNAMO_NO_M4_NAX_ALL
    bool        m5_nax_qsa     = false;
    Hash256     model_fp{};
    std::string json_sha;
    // ---- P6 (each salted only when active) ----
    bool        fitq_container = false;   // "P6FC"
    bool        fitq_nax       = false;   // "P6FN" (FITQ only; off under DYNAMO_NO_P6B_FITQ_NAX)
    bool        fitq_u8direct  = false;   // "P6FU" (FITQ only; off under DYNAMO_NO_P6B_FITQ_U8DIRECT)
    bool        a8_prefill     = false;   // "P6A8" (FITQ only; DYNAMO_P6_A8_PREFILL)
    bool        mtp_sidecar    = false;   // "P6SM" + sidecar model_fp
    Hash256     sidecar_fp{};
    bool        p6_spec        = false;   // "P6SP" + effective P6 SpecMode (DFlash2-containing modes only)
    SpecMode    p6_mode        = SpecMode::Off;
    bool        df_warm        = true;    // "P6DN" when false (DYNAMO_NO_P6B_DF_WARM)
    bool        tap_fuse       = true;    // "P6TU" when false (DYNAMO_NO_P6B_TAP_FUSE)
    bool        drafter_id     = false;   // "P6DK" + drafter model_fp + tap layers + tap mode
    Hash256     drafter_fp{};
    uint32_t    tap_layers[8] = {};
    uint32_t    num_taps       = 0;
    uint32_t    tap_mode       = 0;       // 0 = AttnNext
    // ---- P6 Phase C DynamoQ (salted ONLY for DynamoQ bundles: FP8 / FITQ fingerprints are unchanged) ----
    bool        dynamoq          = false; // "P6DQ"
    bool        dq_no_nax        = false; // "P6QN": STRICT prefill (DYNAMO_NO_P6C_DQ_NAX / no NAX)
    bool        dq_no_i2_nax     = false; // "P6QN" + 2: INT2 prefill on STRICT (DYNAMO_NO_P6C_DQ_I2_NAX / no metal4.1)
    bool        dq_no_fused_wht  = false; // "P6QW": DYNAMO_NO_P6C_DQ_FUSED_WHT
    bool        dq_no_shared_rot = false; // "P6QR": DYNAMO_NO_P6C_DQ_SHARED_ROT
    bool        dq_a8_prefill    = false; // "P6A8": DYNAMO_P6_A8_PREFILL on a DynamoQ bundle
    // ---- P6 Phase D NAX-Draft-16 (salted ONLY when active: M5 / B / C fingerprints are unchanged) ----
    bool        p6_nd16           = false; // "P6N6": SpecMode::NaxDraft16 active
    bool        p6_no_tree16      = false; // "P6NT": DYNAMO_NO_P6D_TREE16=1
    bool        p6_no_tree_branch = false; // "P6NB": DYNAMO_NO_P6D_TREE_BRANCH=1
    // ---- P6o (salted ONLY when != 0: every earlier fingerprint is unchanged) ----
    uint32_t    p6o_mtp_quant     = 0;     // "P6OQ" + applied MTP weight-compression mask (1 fc Q8 | 2 attn q/o Q4)
    // ---- P6Q (salted ONLY when active: DynamoQ, !strict_rows_exact, not rolled back; every earlier fp unchanged) ----
    bool        p6q_a8_dense      = false; // "P6QD": A8 dense prefill (hc_read_nax a8 -> DqKernels::gemm_nax_a8)
    bool        p6q_a8_moe        = false; // "P6QM": A8 routed-MoE NAX prefill (DqMoeNaxArgs::a8)
    bool        p6w_a8_moe_gu     = false; // "P6WG": P6W A8 routed-MoE gate_up-only -> BF16 down_proj
    // ---- P6V FITQ (salted ONLY when != 0, FITQ bundles only: every earlier fingerprint is unchanged) ----
    // "P6VF" + mask of the live P6V paths that change prompt-pass numerics: 1 dense STRICT GEMV (FitqGemvP6v: other FP32
    // association; < 16-row / no-NAX prompt passes) | 2 dense NAX (FitqNaxP6vKernels plan) | 4 routed-MoE NAX prefill
    // (FitqMoePrefillP6v). The routed-MoE decode (FitqMoeP6v) is 0-bit vs the chain it replaces and is never salted.
    uint32_t    p6v_fitq          = 0;
};
inline constexpr uint32_t kP6vFpDenseDec = 1u, kP6vFpDenseNax = 2u, kP6vFpMoePf = 4u;
Hash256 compute_build_fp(const BuildFpInputs& in);

// P6 spec-mode resolution (§2.4.6 / §2.5): what a requested SpecMode becomes for a given bundle + drafter setup.
struct SpecResolveInputs {
    SpecMode requested         = SpecMode::Off;
    bool     fitq_container    = false;
    bool     mtp_available     = false;   // bundle (or a matching sidecar) carries a usable 1-layer MTP module
    bool     drafter_available = false;   // a paired DFlash2 drafter is configured and not rolled back
    bool     suffix_enabled    = true;    // !DYNAMO_NO_P6B_SUFFIX
};
struct SpecResolution {
    SpecMode    effective = SpecMode::Off;
    bool        warn      = false;        // one startup warning (e.g. --spec mtp on a FITQ bundle without sidecar)
    std::string message;
};
SpecResolution resolve_spec_mode(const SpecResolveInputs& in);

// CLI / server_info name of a speculative mode ("off", "suffix", "mtp", "dflash2", "suffix+dflash2", "suffix+mtp", ...).
const char* qwen4_spec_mode_name(SpecMode m) noexcept;

// Adaptive MTP draft length after a spec step that proposed `proposed` drafts at adaptive length `cur` and accepted
// `accepted` of them. Result in [1, kmax] (kmax >= 1).
//   legacy (fast_ramp = false; strict_rows_exact / DYNAMO_NO_P6R_SPEC_R16=1): +1 on a full accept, -1 when fewer than
//          half of the drafts survive, else unchanged (the M3..P6Q rule, verbatim).
//   P6R   (fast_ramp = true): full accept -> min(cur + step_up, kmax) (easy code / math / copied spans climb to
//          k = 10..15 within a few steps); fewer than half accepted -> min(cur - 1, max(accepted + 2, cur / 2)) (zero
//          accepted halves: 15 -> 7 -> 3 -> 2 -> 1; hard prose settles around k = 2..4 instead of paying R = 16 verify
//          rows for 1-2 accepted drafts); otherwise unchanged. Monotone non-decreasing in `accepted`.
uint32_t qwen4_next_adaptive_k(uint32_t cur, uint32_t proposed, uint32_t accepted, uint32_t kmax, bool fast_ramp,
                               uint32_t step_up = 2) noexcept;

// Expected-throughput optimal draft length k* in [min_k, cap_k] for NAX-Draft-16 given top-2 shortlist
// probabilities [block_size, 2] (rollback DYNAMO_NO_P6S_ND16_ADAPTIVE_K=1, bounds DYNAMO_P6S_ND16_{MIN,MAX}_K).
// `ver_ms` (optional, [kMaxTreeRows + 1] indexed by R): the verify-frame cost table; nullptr = the DynamoQ / FP8 M5 Max
// table (qwen4_nd16_ver_ms(false)).
uint32_t qwen4_nd16_pick_adaptive_k(const float* top_probs_2col, uint32_t block_size, uint32_t cap_k,
                                    uint32_t min_k = 3u, const float* ver_ms = nullptr);
// M5 Max ND16 verify-frame cost (ms) per R = 0..kMaxTreeRows: `fitq` = the FITQ (P6V Fast-Verify) table.
const float* qwen4_nd16_ver_ms(bool fitq) noexcept;

// Builds a smart greedy TreePlan from ND16 top-2 shortlist candidates (k_star <= 7 prefers linear unless an early
// branch r <= 2 meets max(branch_thresh, 0.28f); k_star >= 8 allows up to max_br branches at branch_thresh).
Status qwen4_nd16_build_greedy_plan(int32_t t0, const int32_t* tids, const float* tprobs, uint32_t k_star,
                                    uint32_t max_br, float branch_thresh, TreePlan* out_plan);

struct EngineMemoryReport {
    uint64_t slot_wired_bytes    = 0; // one Qwen4SlotState (wired part)
    uint64_t scratch_bytes       = 0;
    uint32_t pass_rows           = 0;
    uint32_t slots               = 0;
    uint32_t page_tokens         = 0; // KV page tokens (radix sharing granularity)
};

// M4 engagement counters (tests): prove each M4 fast path actually ran (parity alone cannot tell a working path
// from one that silently fell back). Every counter stays 0 under its DYNAMO_NO_M4_* rollback flag.
struct M4DebugCounters {
    uint64_t nax_m4_passes     = 0; // prompt passes (trunk or MTP) with M4 NAX coverage (hc_read / PLE / MTP)
    uint64_t batch_conv_frames = 0; // decode_batch frames using batched GDN / PLE conv + KV append
    uint64_t screened_drafts   = 0; // MTP draft picks through HeadScreen (greedy)
    uint64_t fused_frames      = 0; // Commit + Next-Draft fused frames
    uint64_t cached_hits       = 0; // spec steps that consumed cached drafts (draft frame skipped)
    uint64_t cached_misses     = 0; // cached drafts discarded (S / t0 / k mismatch, non-greedy, chain capture)
};

// M5 engagement counters (tests): every counter stays 0 under its DYNAMO_NO_M5_* rollback flag.
struct M5DebugCounters {
    uint64_t nax_qsa_calls      = 0; // sparse-prefill QSA score blocks on the NAX qsa_score (DYNAMO_NO_M5_NAX_QSA)
    uint64_t batch_screened     = 0; // R >= 2 greedy lm_heads through head_screen_argmax_batch (verify / decode_batch)
    uint64_t prompt_screened    = 0; // prompt-end greedy picks through the 1-row HeadScreen (DYNAMO_NO_M5_BATCH_SCREEN)
    uint64_t q4_drafts          = 0; // MTP draft picks through the Q4-g64 draft head (DYNAMO_NO_M5_MTP_Q4_HEAD)
    uint64_t fused_norm_rope    = 0; // attention layers using rmsnorm_rope64 (DYNAMO_NO_M5_FUSE_NORM_ROPE)
    uint64_t batched_qsa_frames = 0; // decode_batch frames with batched QSA compress / tail commit (DYNAMO_NO_M5_REPLAY_ALL)
    uint64_t replay_all_commits = 0; // spec commit frames with the multi-layer replay / commits (DYNAMO_NO_M5_REPLAY_ALL)
    uint64_t ple_async_hits     = 0; // prompt passes consuming an overlapped PLE prefetch (DYNAMO_NO_M5_PLE_OPT)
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
    Status dump_taps(const std::vector<int32_t>& prompt_tokens, uint32_t top_k, const std::string& out_dir) override;
    Status set_runtime_ab_flags(bool spec_enabled, bool head_screen_enabled, float cut_override) override;
    armature::RuntimeAbFlags             runtime_ab_flags() const override;
    armature::cache::MorphSessionCorpus* morph_corpus() noexcept override;
    PrometheusSnapshot      metrics_snapshot() const override;
    std::vector<SlotStatus> slots_status() const override;
    ServerInfo              server_info() const override;

    // ---- test hooks ----------------------------------------------------------------------------------------
    Status             debug_forward(const std::vector<int32_t>& ids, const DebugForwardOptions& opts,
                                     DebugForwardResult* out);
    // Batched greedy decode of B <= 16 prompts in lockstep (one decode_batch frame per step): per prompt,
    // gen_tokens (first = argmax of the last prompt row) + gen_top_vals [steps] + gen_logits [steps, V].
    // head_screen (M5): the frames take the greedy HeadScreen path (batched for 2 <= B <= screen range hi);
    // gen_logits then stay empty.
    Status             debug_decode_batch(const std::vector<std::vector<int32_t>>& prompts, uint32_t steps,
                                          std::vector<DebugForwardResult>* out, bool head_screen = false);
    ResidencyAudit     residency_audit() const;
    uint64_t           unwired_ple_bytes_in_residency_sets() const;
    const Qwen4Config& config() const noexcept;
    EngineMemoryReport memory_report() const noexcept;
    // Fault injection: the next slot acquisition (serving admit or debug hook) fails with Busy.
    void               debug_fail_next_acquire() noexcept;
    // M3: NAX prefill toggle (parity tests), availability of NAX / MTP / HeadScreen, largest decode batch seen.
    void               debug_set_nax_enabled(bool on) noexcept;
    // Serving-path draft oracle (tests): spec steps draft oracle[gen + j - 1] for j <= force_accept, wrong tokens
    // after (oracle = the expected generated tokens incl. the first). Empty oracle disables it.
    void               debug_set_spec_oracle(std::vector<int32_t> oracle, uint32_t force_accept);
    bool               nax_available() const noexcept;
    bool               mtp_active() const noexcept;
    bool               head_screen_available() const noexcept;
    uint32_t           debug_max_decode_batch() const noexcept;
    void               debug_reset_max_decode_batch() noexcept;
    // M4: engagement counters of the M4 fast paths (see M4DebugCounters).
    M4DebugCounters    debug_m4_counters() const noexcept;
    void               debug_reset_m4_counters() noexcept;
    // M5: engagement counters of the M5 fast paths (see M5DebugCounters), Q4 draft head availability, and the
    // head_screen_argmax_batch routing range (Qwen4KernelOpts::m5_batch_screen_lo / _hi; every route is 0-bit).
    M5DebugCounters    debug_m5_counters() const noexcept;
    void               debug_reset_m5_counters() noexcept;
    bool               q4_draft_available() const noexcept;
    void               debug_set_batch_screen_range(uint32_t lo, uint32_t hi);
    // P6: build fingerprint, effective spec mode (after resolve_spec_mode + availability), FITQ container, the
    // weight loader's FITQ facts (shared sign records, skipped records, unwired spans, FitqMmap unwired wrappers)
    // and the P6 spec counters (suffix / DFlash2 proposals + acceptances, drafter tap ingests).
    const Hash256&     debug_build_fp() const noexcept;
    SpecMode           effective_spec_mode() const noexcept;
    bool               fitq_container() const noexcept;
    struct FitqFacts {
        uint32_t sign_records = 0, skipped_records = 0, unwired_spans = 0, fitq_unwired_buffers = 0;
        uint32_t ple_shards = 0;
        uint64_t ple_rows_per_shard = 0;
        bool     mtp_from_sidecar = false;
    };
    FitqFacts          debug_fitq_facts() const noexcept;
    // Exact FITQ PLE row (host gather) for spot checks: BF16 [head_dim].
    Status             debug_fitq_ple_row(uint64_t row, std::vector<uint16_t>* out) const;
    // P6 Phase C DynamoQ facts (tests): bundle tier, validated DynamoQ tensors, DynamoQ MoE layers, INT8 lm_head,
    // rotated Q4 draft head, PLE Row_Int4 table rows, MTP expert format.
    struct DynamoQFacts {
        bool     dynamoq = false;
        uint32_t dq_tensors = 0, dq_moe_layers = 0;
        uint32_t lm_head_bits = 0;          // 0: BF16 lm_head
        bool     q4_rotated_head = false;
        uint64_t ple_rows = 0;
        bool     mtp_present = false, mtp_fp8_experts = false;
        uint64_t moe_nax_calls = 0;         // grouped NAX MoE prefill calls (qw4_dq_moe_prefill_nax)
        uint64_t moe_strict_calls = 0;      // rows-exact qw4_dq_moe blocks
    };
    DynamoQFacts       debug_dynamoq_facts() const noexcept;
    // Exact DynamoQ PLE row (host gather): BF16 [head_dim].
    Status             debug_dynamoq_ple_row(uint64_t row, std::vector<uint16_t>* out) const;
    struct P6Counters {
        uint64_t suffix_steps = 0, suffix_drafted = 0, suffix_accepted = 0;
        uint64_t dflash2_steps = 0, dflash2_drafted = 0, dflash2_accepted = 0;
        uint64_t df_ingests = 0, df_ingest_rows = 0, plain_steps = 0;
    };
    P6Counters         debug_p6_counters() const noexcept;
    // P6n engagement (tests): Q1 coarse-to-fine draft head quantised / picks, fused MTP fc_hc_write dispatches,
    // tiled router GEMM dispatches (rows >= 16).
    struct P6nCounters {
        bool     q1_draft_ok = false;
        uint64_t q1_drafts = 0, mtp_fc_fused = 0, router_gemm = 0;
    };
    P6nCounters        debug_p6n_counters() const noexcept;
    // P6o engagement (tests): every counter stays 0 under its rollback / when its opt-in is off.
    //   hc_read_nax        : fused NAX HcRead calls (Qwen4NaxKernels::hc_read_nax)           DYNAMO_NO_P6O_HC_NAX
    //   moe_scan_p6o       : DynamoQ NAX MoE calls on the parallel scan / bucket            DYNAMO_NO_P6O_MOE_SCAN
    //   lm_head_argmax_p6o : exact-R R = 5..8 greedy DynamoQ lm_head argmax dispatches      DYNAMO_NO_P6O_LM_HEAD_ARGMAX
    //   moe_gu_wht_p6o     : INT8 R = 1 fused routed gate_up + WHT-128 dispatches           DYNAMO_NO_P6O_MOE_GU_WHT
    //   batch_moe_nax      : decode_batch DynamoQ MoE layers on the grouped NAX MoE (opt-in DYNAMO_P6O_BATCH_MOE_NAX=1)
    //   dq_gemv_p6o        : STRICT DynamoQ GEMV dispatches routed to a P6O exact-R kernel   DYNAMO_NO_P6O_DQ_GEMV_TGX
    //   hc_batch_min       : decode_batch rows threshold of the NAX HcRead (DYNAMO_P6O_HC_BATCH_MIN; 12 when rolled back)
    //   mtp_q1_p6o         : MTP draft picks through the P6O Q1 -> Q4 pick (q1_* = its config; 0 when inactive)
    //                                                                                      DYNAMO_NO_P6O_MTP_QUANT
    //   q1_shadow_*        : DYNAMO_P6O_Q1_SHADOW=1 audit: picks / live picks equal to the full-vocabulary Q4 argmax
    //   mtp_quant_mask     : applied MTP weight compression (1 fc WHT-INT8 | 2 attn q / o WHT-INT4), wired bytes added;
    //   mtp_fc_q8 / mtp_layer_q : MTP passes through the converted fc / layer views   DYNAMO_P6O_MTP_FC / _ATTN
    struct P6oCounters {
        uint64_t hc_read_nax = 0, moe_scan_p6o = 0, lm_head_argmax_p6o = 0, moe_gu_wht_p6o = 0;
        uint64_t batch_moe_nax = 0, dq_gemv_p6o = 0;
        uint32_t hc_batch_min = 0;
        uint64_t mtp_q1_p6o = 0;
        uint32_t q1_block_rows = 0, q1_topk = 0, q1_scale_group = 0;
        bool     q1_fused = false;
        uint64_t q1_shadow_picks = 0, q1_shadow_agree = 0;
        uint32_t mtp_quant_mask = 0;
        uint64_t mtp_quant_bytes = 0, mtp_fc_q8 = 0, mtp_layer_q = 0;
    };
    P6oCounters        debug_p6o_counters() const noexcept;
    void               debug_reset_p6o_counters() noexcept;
    // P6p engagement (tests): every counter stays 0 under its rollback. All P6P paths are 0-bit vs their rollback.
    //   moe_gu_p6p        : STRICT routed INT4 gate_up R = 2..8 on qw4_dq_moe_gu_p6p_i4          DYNAMO_NO_P6P_MOE_GU
    //   moe_dc_p6p        : STRICT fused down+combine R = 1..8 on qw4_dq_moe_dc_p6p_{i8,i4,i4_sh8} DYNAMO_NO_P6P_MOE_DC
    //                       (DYNAMO_NO_P6P_MOE_STR=1 disables both MoE paths)
    //   gdn_conv_norm_p6p : NAX prompt GDN layers on the fused conv_norm + gdn_chunk(skip_norm)  DYNAMO_NO_P6P_GDN_PREFILL
    //   *_on              : effective switches after the env flags (+ pipeline / NAX availability for the graph paths;
    //                       attn_decode / dq_nax_bm128 mirror Qwen4KernelOpts::p6p_attn_decode / DqOpts::p6p_dq_nax_bm128)
    struct P6pCounters {
        uint64_t moe_gu_p6p = 0, moe_dc_p6p = 0, gdn_conv_norm_p6p = 0;
        bool     moe_gu_on = false, moe_dc_on = false, gdn_prefill_on = false;
        bool     attn_decode_on = false, dq_nax_bm128_on = false;
    };
    P6pCounters        debug_p6p_counters() const noexcept;
    void               debug_reset_p6p_counters() noexcept;
    // P6Q / Stage 2 (qwen4-v2.0.0) engagement (tests). Every P6Q path requires !strict_rows_exact; each counter stays 0
    // under its rollback.
    //   fast_verify_steps : verify frames (R >= the P6R frame gate, default 4; P6Q: 6) where a fast-verify route ran
    //                       (BM=16 NAX DynamoQ projection / lm_head,
    //                       T16x64 NAX HcRead)                                          DYNAMO_NO_P6Q_FAST_VERIFY
    //   tree_mtp_steps    : Tree-MTP spec steps (level-batched MTP drafting + p6_verify_tree16_step)
    //   tree_mtp_nodes    : drafted tree nodes (R - 1 per step); tree_mtp_branched: steps whose plan branched
    //   tree_mtp_accepted : accepted drafts                                               DYNAMO_NO_P6Q_MTP_TREE
    //   tree_mtp_passes   : MTP draft passes of the tree steps (one n = 1 MTP layer pass per evaluated node)
    //   tree_mtp_noncontig: tree commits whose accepted root path is NOT plan rows 0..m-1 (off-trunk: gathered chain)
    //   (A8 is opt-in: DYNAMO_P6Q_A8_PREFILL=1; the A8 counters stay 0 without it)
    //   a8_dense_calls    : DynamoQ dense prefill projections on DqKernels::gemm_nax_a8   DYNAMO_NO_P6Q_A8_DENSE_PREFILL
    //   a8_hc_fused       : hc_read_nax(a8 = true) calls producing the A8 activations in the up-mix epilogue
    //   a8_moe_calls      : routed-MoE NAX prefill calls on the native A8 kernels       DYNAMO_NO_P6Q_A8_MOE_PREFILL
    //                       (DYNAMO_NO_P6Q_A8_PREFILL=1 disables both A8 paths)
    //   *_on              : effective switches (env flags + strict_rows_exact + bundle / pipeline availability)
    struct P6qCounters {
        uint64_t fast_verify_steps = 0;
        uint64_t tree_mtp_steps = 0, tree_mtp_nodes = 0, tree_mtp_accepted = 0, tree_mtp_branched = 0;
        uint64_t tree_mtp_passes = 0, tree_mtp_noncontig = 0;
        uint64_t a8_dense_calls = 0, a8_hc_fused = 0, a8_moe_calls = 0;
        bool     fast_verify_on = false, tree_mtp_on = false, a8_dense_on = false, a8_moe_on = false;
    };
    P6qCounters        debug_p6q_counters() const noexcept;
    void               debug_reset_p6q_counters() noexcept;
    // P6R (Phase R Wave 1 Lane 1) engagement (tests). Every P6R path requires !strict_rows_exact; counters stay 0 under
    // their rollback.
    //   r16_steps / r16_rows : linear MTP spec steps verified with R = 9..16 rows (tree16 linear route) / their rows
    //   r16_fused            : R = 9..16 spec steps whose commit frame also drafted the next chain (Commit + Next-Draft)
    //   r16_max_rows         : largest linear verify R seen (spec_step, any R)
    //   sampled_fused        : T > 0 spec steps whose commit frame sampled the next chain (+ cached its distributions)
    //   sampled_hits / _misses: T > 0 spec steps that consumed / discarded such a cache
    //   kmax_linear          : effective linear MTP bound (7 strict / rolled back / DYNAMO_P6R_MAX_K <= 7, else <= 15)
    //   fv_min_rows          : Fast-Verify frame gate (DYNAMO_P6R_FV_MIN_ROWS; default 4)
    //   fv_a8_calls          : Fast-Verify DynamoQ projections on the A8 BM=16 NAX tile (hook; DYNAMO_NO_P6R_FV_A8=1)
    //   *_on                 : effective switches (env + strict_rows_exact + availability)
    struct P6rCounters {
        uint64_t r16_steps = 0, r16_rows = 0, r16_fused = 0;
        uint32_t r16_max_rows = 0;
        uint64_t sampled_fused = 0, sampled_hits = 0, sampled_misses = 0;
        uint64_t fv_a8_calls = 0;
        uint32_t kmax_linear = 0, fv_min_rows = 0;
        bool     r16_on = false, fast_ramp_on = false, sampled_fuse_on = false, fv_a8_hook_on = false;
    };
    P6rCounters        debug_p6r_counters() const noexcept;
    void               debug_reset_p6r_counters() noexcept;
    // DFlash2 drafter state of one ring slot (tests): identity + a BLAKE3 of the ring rows visible to the next anchor.
    struct DrafterFacts {
        bool        loaded = false;
        bool        fitq_format = false;
        std::string paired_target_config_sha256;
        Hash256     model_fp{};
        uint32_t    num_taps = 0, kv_len = 0, valid_pos_lo = 0;
        Hash256     ring_hash{};
    };
    DrafterFacts       debug_drafter_facts(uint32_t slot) const;
    // P6T Stage 2 engagement (tests / A-B). Every T = 0 output is 0-bit vs the rollbacks (drafts / plans only).
    //   litetree_plans / _fallbacks : ND16 greedy plans from the LiteTree scorer / scorer misses that kept the top-2 planner
    //                                 (DYNAMO_NO_P6T_LITETREE=1)
    //   carry_blocks / carry_rows   : ND16 draft blocks (rows) embedded with Prediction Carry   (DYNAMO_NO_P6T_PRED_CARRY=1)
    //   solospec_*                  : SoloSpec self-speculative steps / drafts / accepted        (DYNAMO_NO_P6T_SOLOSPEC=1)
    //   *_on                        : effective switches (env + bundle / adapter availability)
    struct P6tCounters {
        uint64_t litetree_plans = 0, litetree_fallbacks = 0, carry_blocks = 0, carry_rows = 0;
        uint64_t solospec_steps = 0, solospec_drafted = 0, solospec_accepted = 0;
        bool     litetree_on = false, carry_on = false, solospec_on = false, verify_r16_on = false;
    };
    P6tCounters        debug_p6t_counters() const noexcept;
    // P6V FITQ engagement (tests / A-B). Every counter stays 0 under its rollback (FitqOpts::p6v_*):
    //   dense_dec   : STRICT dense GEMV dispatches on FitqGemvP6v (hc_fused: with the fused HcWrite epilogue)
    //   lm_argmax   : greedy plain8 lm_head argmax chunks on FitqGemvP6v (lm_logits: FP32 logits chunks)
    //   dense_nax   : dense NAX projections on a P6V Stg / Dev route (nax_hc_fused: with the fused HcWrite)
    //   lm_nax      : greedy plain8 lm_head BM=16 NAX argmax calls (FitqNaxP6vKernels::lm_head_argmax, Dev16)
    //   moe_dec     : routed-MoE decode / verify row blocks on FitqMoeP6v
    //   moe_pf      : routed-MoE NAX prefill calls on FitqMoePrefillP6v
    //   fv_frames   : FITQ verify frames with Fast-Verify open (Fwd::batch_nax)
    //   *_on        : effective switches after env + bundle / pipeline availability (create)
    struct P6vCounters {
        uint64_t dense_dec = 0, hc_fused = 0, lm_argmax = 0, lm_logits = 0, dense_nax = 0, nax_hc_fused = 0;
        uint64_t lm_nax = 0, moe_dec = 0, moe_pf = 0, fv_frames = 0;
        bool     dense_dec_on = false, dense_nax_on = false, moe_dec_on = false, moe_pf_on = false, fv_on = false;
    };
    P6vCounters        debug_p6v_counters() const noexcept;
    // Round 2 / Round 3 engagement (tests / A-B); each stays 0 under its DYNAMO_NO_Q4_R{2,3}_* rollback.
    struct R2Counters {
        uint64_t snap_checkpoints = 0;   // prompt checkpoints staged without an extra pass
        uint64_t deferred_captures = 0;  // snapshot exports queued until after the request
        uint64_t batch_spec_steps = 0, batch_spec_rows = 0, batch_spec_drafted = 0, batch_spec_accepted = 0;
        uint64_t batch_spec_gate_closed = 0;
        uint64_t morph_bypass_steps = 0, morph_grafts = 0;
        uint64_t r3_batch_nd16_calls = 0, r3_batch_nd16_slots = 0;
        uint32_t busy_chunk_rows = 0, busy_chunk_rows_multi = 0;
        bool     batch_spec_on = false, batch_spec_nax_on = false, morph_on = false, r3_batch_nd16_on = false;
    };
    R2Counters         debug_r2_counters() const noexcept;
    // Test hook: k > 0 drafts up to k tokens per slot on every feasible 2..4-slot tick (no payoff gate / planner).
    void               debug_force_batch_spec(uint32_t k) noexcept;
    // Test hook: never bypass ND16 and always graft the top MorphSpec branch (no verify-cost check).
    void               debug_force_morph_graft(bool on) noexcept;
    // Test hook: number of slots currently held in the deferred snapshot queue.
    size_t             debug_deferred_count() const;

    // P6T `dynamo-bench --mode nd16-rollout-dump`: greedy NAX-Draft-16 spec generation of `gen_tokens` tokens (the
    // prompt-end pick included) on a fresh slot; every ND16 spec step S records (root_tok, top_k_ids [D, 16],
    // top_k_lp [D, 16], none_lp [D], hfinal_bf16 [D, H]) and, once generation ends, target_tokens[d] =
    // full_seq[S + 1 + d] (-1 past the end) — no extra verify passes. Writes one `nd16_rollout_v1` shard (manifest.json
    // + root_tok.bin, cand_ids.bin, cand_lp.bin, none_lp.bin, hfinal_bf16.bin, target_tokens.bin; the exact layout read
    // by tools/train/solospec/train_litetree.py) into `shard_dir`. D = min(block_size - 1, output rows, 15), fixed per
    // engine. Requires the effective spec mode nax-draft-16; a prompt whose generation took no ND16 step returns
    // Unsupported without writing anything. Legacy (non-SoloSpec) drafter bundles get their top-16 on the CPU from the
    // shortlist logits (same contract as qw4_nd16_shortlist_topk).
    struct Nd16RolloutStats {
        uint32_t prompt_tokens = 0, gen_tokens = 0, samples = 0, depth = 0, k = 0, d_embed = 0;
        uint32_t spec_steps = 0, spec_accepted = 0;
    };
    Status             dump_nd16_rollout(const std::vector<int32_t>& prompt_tokens, uint32_t gen_tokens,
                                         const std::string& shard_dir, Nd16RolloutStats* stats = nullptr);

    struct Impl;

private:
    Qwen4Engine();
    std::unique_ptr<Impl> impl_;
};

// Round 4: pure decision policy for finish() deferred-snapshot queuing & bounding.
// When fr == FinishReason::Error, any pending deferred snapshot MUST be discarded and the slot
// released immediately; otherwise cap_pending queues up to max_deferred_queued slots.
struct DeferredSnapDecision {
    bool   queue_deferred      = false;
    bool   discard_staged      = false;
    size_t max_deferred_queued = 1;
};

inline constexpr DeferredSnapDecision qwen4_finish_deferred_policy(bool cap_pending,
                                                                   FinishReason fr,
                                                                   size_t num_slots) noexcept {
    DeferredSnapDecision d{};
    d.max_deferred_queued = (num_slots / 2u > 1u) ? (num_slots / 2u) : 1u;
    if (cap_pending && fr != FinishReason::Error) {
        d.queue_deferred = true;
        d.discard_staged = false;
    } else {
        d.queue_deferred = false;
        d.discard_staged = cap_pending || (fr == FinishReason::Error);
    }
    return d;
}

// MTP row `k * page_tokens - 1` is paired with token `k * page_tokens`, which the hash of the page holding that row
// does not cover: a radix page may carry the row written by a branch that continued differently. A resume at `start`
// rewrites only row `start - 1`, so MTP rows restored from the cache are trustworthy only when no other page boundary
// lies below `start`. Past that the sequence runs without the MTP layer (T = 0 output is unaffected: the trunk
// verifies every token).
inline constexpr bool qwen4_mtp_resume_safe(uint32_t start, uint32_t page_tokens) noexcept {
    return start <= page_tokens;
}

} // namespace dynamo::qwen4

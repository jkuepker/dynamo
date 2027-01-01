#pragma once

// src/models/qwen4/qwen4_spec_cascade.hpp — P6 Phase B CPU speculative-decoding policy + exact Mode B oracle.
//
// Spec: docs/plans/2026-12-06-dynamo-quant-fitq-dflash-spec.md §2.4.5 (T > 0 Mode B, sparse-q retention contract)
// and §2.5 (Tier-0 SuffixAutomaton cascade). Pure C++20 (no Metal / ObjC).
//
//   * Philox4x32-10 (Random123) + the Mode B uniform stream: key = (seed lo, seed hi),
//     counter = (absolute position, purpose, 0, 0), purpose in {Accept = 1, Residual = 2, Bonus = 3}.
//     NOTE: this CPU counter layout is NOT the one used by the M3 GPU kernel `qw4_spec_verify_mode_b`
//     ((pos + r, b, 0, tag) and per-element variants), so CPU and GPU Mode B streams are not bit-compatible.
//   * Zero-bias Mode B (AGENTS.md §4): accept d iff u < min(1, p(d) / q(d)); on the first reject resample from
//     norm(max(0, p - q)) with one fixed ascending-id reduction; if every draft is accepted sample the bonus from
//     the last target row. q is a point mass (suffix drafts), a sparse 16-candidate distribution (DFlash2: the
//     SAME FP32 probabilities used for the draw are retained) or a dense [V] vector (M3 MTP). The sparse scatter
//     residual is bitwise equal to the dense residual of the scattered q.
//   * Tier-0 cascade: SuffixAutomaton -> DFlash2 -> MTP -> plain step, decided per decode step (B = 1).

#include "qwen4_constants.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace armature::cache {
class MorphSpecDrafter;
}

namespace dynamo::qwen4 {

struct SamplingFilterScratch; // qwen4_graph.hpp

// True iff the environment variable is set, non-empty and not exactly "0".
bool env_flag_set(const char* name) noexcept;

// ---------------------------------------------------------------------------------------------------------
// Philox4x32-10 + Mode B uniforms
// ---------------------------------------------------------------------------------------------------------
struct Philox4 {
    uint32_t v[4];
};

// Random123 Philox4x32-10: M0 = 0xD2511F53, M1 = 0xCD9E8D57, Weyl W0 = 0x9E3779B9, W1 = 0xBB67AE85, 10 rounds.
Philox4 philox4x32_10(Philox4 ctr, uint32_t key0, uint32_t key1) noexcept;

enum class ModeBPurpose : uint32_t { Accept = 1, Residual = 2, Bonus = 3 };

// 53-bit uniform in [0, 1): ((out[0] >> 5) * 2^26 + (out[1] >> 6)) * 2^-53 of
// Philox4x32-10(ctr = (abs_pos, purpose, 0, 0), key = (seed lo, seed hi)).
double mode_b_uniform(uint64_t seed, uint32_t abs_pos, ModeBPurpose purpose) noexcept;

// ---------------------------------------------------------------------------------------------------------
// Draft distribution of one proposed position (sparse-q retention contract, spec §2.4.5)
// ---------------------------------------------------------------------------------------------------------
struct DraftQ {
    enum class Kind : uint8_t { PointMass, Sparse, Dense } kind = Kind::PointMass;
    const int32_t* cand_ids   = nullptr; // Sparse: [n_cand] distinct ids (DFlash2: K_sel = kDfTopK = 16)
    const float*   cand_probs = nullptr; // Sparse: [n_cand] FP32 probabilities, the SAME ones used for the draw, sum 1
    uint32_t       n_cand     = 0;
    const float*   dense      = nullptr; // Dense: [V] (M3 MTP style)
};

// q(draft): PointMass -> 1 iff draft is the point (the caller's draft), Sparse -> the retained probability of the
// candidate equal to `draft` (0 if absent), Dense -> dense[draft]. Returns 0 for out-of-range ids / missing data.
float draft_q_prob(const DraftQ& q, int32_t draft, uint32_t V);

// Residual of one position: out = p, then out[i] = max(0, p[i] - q[i]) on q's support (Sparse: scatter over the
// candidates in ascending candidate order; PointMass: out[draft] = 0; Dense: every i). Every written element goes
// through the same float clamp, so Sparse is bitwise equal to Dense with the candidates scattered into a zero [V]
// vector. *out_sum = sum of out in double, ascending id order. InvalidArgument on duplicate / out-of-range
// candidate ids, negative / NaN q probabilities or a missing pointer; Unsupported for Sparse without retained
// candidate ids / probabilities.
Status mode_b_residual(const float* p, uint32_t V, const DraftQ& q, int32_t draft, float* out_resid,
                       double* out_sum);

// Inverse-CDF draw in ascending id order: the first i with w[i] > 0 and (double) prefix sum > u * sum. Never returns
// an id with w == 0 (rounding past the end returns the last id with w > 0). Returns -1 if no weight is > 0.
int32_t sample_ascending(const float* w, uint32_t V, double sum, double u);

struct ModeBOutcome {
    int32_t  tokens[9] = {};
    uint32_t count     = 0; // emitted tokens (accepted drafts + 1 residual / bonus token)
    uint32_t accepted  = 0; // accepted drafts
};

// Exact zero-bias Mode B verify of k <= kMaxTokensPerStep drafts.
//   p_rows: [k + 1, V] target probabilities (temperature-scaled + filtered, sum 1); row i is the target
//           distribution of absolute position pos0 + i + 1, drafts[i] (i < k) its proposal drawn from q[i].
//   Accept draft i iff mode_b_uniform(seed, pos0 + i + 1, Accept) < min(1, p_i(d_i) / q_i(d_i)) (double).
//   First reject: sample the residual norm(max(0, p_i - q_i)) with the Residual uniform of that position and stop.
//   Degenerate residual (sum == 0, i.e. p_i == q_i where p_i > 0): unreachable in exact arithmetic (the accept
//   probability is then 1), so the fallback samples p_i itself with the same Residual uniform.
//   All accepted: bonus from p_k with mode_b_uniform(seed, pos0 + k + 1, Bonus).
// Errors (checked for every row before any draw): Unsupported when a Sparse q lacks cand_ids / cand_probs
// ("DFlash2 T > 0 requires the 16 retained candidate probabilities" -- never approximated); InvalidArgument for
// bad arguments, q_i(d_i) <= 0 (the draft must be in its q's support) or invalid sparse candidates.
// `scratch` (grown to V floats; no allocation once sized) holds the residual.
Status mode_b_verify(const float* p_rows, uint32_t V, const int32_t* drafts, uint32_t k, const DraftQ* q,
                     uint64_t seed, uint32_t pos0, std::vector<float>* scratch, ModeBOutcome* out);

// Target probabilities of one row: logits += logit_bias (in place, ids out of range ignored), then
// filter_sampling_logits (top-k -> top-p -> min-p, in place), then p = softmax(l / T) over the kept ids (double,
// ascending id order; -inf -> 0) stored as float. Requires sp.temperature > 0 (else p_out = one-hot of the
// filter's single survivor, i.e. the greedy pick).
void target_probs_from_logits(float* logits_inout, uint32_t V, const SamplingParams& sp,
                              SamplingFilterScratch* scratch, float* p_out);

// ---------------------------------------------------------------------------------------------------------
// Tier-0 cascade policy (spec §2.5)
// ---------------------------------------------------------------------------------------------------------
struct CascadeConfig {
    uint32_t             min_ngram       = kSuffixMinNgram;
    uint32_t             confident_match = kSuffixConfidentMatch;
    uint32_t             max_copy_k      = kSuffixMaxCopyK;
    uint32_t             cooldown_steps  = kSuffixCooldownSteps;
    uint32_t             take_min        = kSuffixTakeMin;
    std::vector<int32_t> stop_ids;       // Qwen4 35B: {k35bImEndId, k35bEosId} (passed in from the engine)
};

enum class DraftTier : uint8_t { None = 0, Suffix = 1, DFlash2 = 2, Mtp = 3, NaxDraft16 = 4 };

struct CascadeDecision {
    DraftTier tier      = DraftTier::None;
    uint32_t  n         = 0;  // Suffix: proposed drafts in `drafts`; other tiers: 0 (the caller drafts)
    int32_t   drafts[8] = {};
    size_t    match_len = 0;  // SuffixAutomaton::last_match_len() at decision time
};

// One per slot; not thread-safe. The only virtual calls are the SuffixAutomaton boundary.
class SuffixCascade {
public:
    // suffix_enabled = false (DYNAMO_NO_P6B_SUFFIX=1, read by the engine): never the Suffix tier, no automaton.
    static Status create(const CascadeConfig& cfg, bool suffix_enabled, std::unique_ptr<SuffixCascade>* out);
    ~SuffixCascade();
    SuffixCascade(const SuffixCascade&)            = delete;
    SuffixCascade& operator=(const SuffixCascade&) = delete;

    void reset();                                 // new request (telemetry counters are kept)
    void ingest(const int32_t* toks, size_t n);   // prompt + every committed token

    // max_k is clamped to kMaxTokensPerStep - 1 = 7 (and to cfg.max_copy_k for the suffix proposal).
    // Suffix if n_s >= take_min or (n_s > 0 and last_match_len() >= confident_match); else DFlash2 if available;
    // else Mtp if available; else None.
    CascadeDecision decide(uint32_t max_k, bool dflash2_available, bool mtp_available) const;

    // Call after EVERY verify / plain step. Suffix tier: SuffixAutomaton::record_outcome(n, accepted) + suffix
    // telemetry. Any other tier: SuffixAutomaton::record_outcome(0, 0), which only ticks the automaton's
    // hysteresis cooldown (spec §2.5 calls suffix.record_outcome after every verify; without the tick a parked
    // suffix tier would never wake up). DFlash2 telemetry is fed separately through note_dflash2().
    void record_outcome(const CascadeDecision& d, uint32_t accepted);

    // R2 MorphSpec (greedy requests): `m` (engine-owned, one per slot, already reset) replaces the suffix automaton for
    // this request. Call before the first ingest().
    void attach_morph(armature::cache::MorphSpecDrafter* m) noexcept;
    armature::cache::MorphSpecDrafter* morph() const noexcept { return morph_; }

    // Train-free chain of <= max_k tokens with per-step conditional acceptance estimates; 0 when nothing is worth
    // proposing. MorphSpec supplies calibrated probabilities; the suffix automaton passes the decide() take rule and
    // gets a fixed estimate by match length.
    uint32_t propose_train_free(int32_t* toks, float* probs, uint32_t max_k) const;
    // Outcome of a train-free chain (proposed > 0), or a tick of the hysteresis cooldown (0, 0).
    void     record_train_free(uint32_t proposed, uint32_t accepted);

    // Neural drafter acceptance: EMA of accepted tokens at the verified depth -> per-step conditional probability.
    void  note_neural(uint32_t depth, uint32_t accepted) noexcept;
    float neural_step_prob() const noexcept;

    size_t last_match_len() const noexcept;
    bool   suffix_enabled() const noexcept { return drafter_ != nullptr; }

    // telemetry (dynamo_suffix_* / dynamo_dflash2_* counters)
    uint64_t suffix_draft_tokens() const noexcept { return suffix_draft_tokens_; }
    uint64_t suffix_accepted() const noexcept { return suffix_accepted_; }
    uint64_t dflash2_draft_tokens() const noexcept { return dflash2_draft_tokens_; }
    uint64_t dflash2_accepted() const noexcept { return dflash2_accepted_; }
    void     note_dflash2(uint32_t proposed, uint32_t accepted) noexcept;

private:
    SuffixCascade() = default;

    CascadeConfig                    cfg_;
    std::unique_ptr<SuffixAutomaton> suffix_;
    armature::cache::MorphSpecDrafter* morph_ = nullptr;
    SuffixAutomaton*                 drafter_ = nullptr;  // suffix_.get() or morph_
    double                           neural_depth_    = 0.0;
    double                           neural_accepted_ = 0.0;
    uint64_t                         suffix_draft_tokens_  = 0;
    uint64_t                         suffix_accepted_      = 0;
    uint64_t                         dflash2_draft_tokens_ = 0;
    uint64_t                         dflash2_accepted_     = 0;
};

} // namespace dynamo::qwen4

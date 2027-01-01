// src/models/qwen4/qwen4_spec_cascade.cpp — Philox4x32-10, exact zero-bias Mode B (point-mass / sparse / dense q)
// and the Tier-0 SuffixAutomaton cascade policy. See qwen4_spec_cascade.hpp.

#include "qwen4_spec_cascade.hpp"

#include "qwen4_graph.hpp"

#include "cache/suffix_automaton.hpp"

#include "armature/morph_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <string>

namespace dynamo::qwen4 {

namespace {

// The one residual expression used by every q representation: max(0, p - q) in FP32. For q == 0.0f this is
// bit-identical to the copy `p > 0 ? p : 0` (p - 0.0f == p exactly, -0.0f / NaN / negatives -> +0.0f), which is
// what makes the sparse scatter residual memcmp-equal to the dense one.
inline float resid_clamp(float p, float qv) noexcept {
    float r = p - qv;
    r = r > 0.0f ? r : 0.0f;
    return r;
}

inline bool bad_prob(float x) noexcept { return !(x >= 0.0f) || !std::isfinite(x); }

Status invalid(const char* msg) { return Status::Err(ErrorCode::InvalidArgument, msg); }

Status unsupported_sparse() {
    return Status::Err(ErrorCode::Unsupported,
                       "mode_b: DFlash2 T > 0 requires the 16 retained candidate probabilities (sparse q without "
                       "cand_ids / cand_probs)");
}

// Structural validation of one draft distribution (no O(V) work for Dense).
Status validate_q(const DraftQ& q, uint32_t V) {
    switch (q.kind) {
    case DraftQ::Kind::PointMass:
        return Status::Ok();
    case DraftQ::Kind::Dense:
        if (q.dense == nullptr) return invalid("mode_b: dense q without data");
        return Status::Ok();
    case DraftQ::Kind::Sparse:
        if (q.cand_ids == nullptr || q.cand_probs == nullptr) return unsupported_sparse();
        if (q.n_cand == 0 || q.n_cand > V) return invalid("mode_b: sparse q candidate count out of range");
        for (uint32_t c = 0; c < q.n_cand; ++c) {
            const int32_t id = q.cand_ids[c];
            if (id < 0 || static_cast<uint32_t>(id) >= V) return invalid("mode_b: sparse q candidate id out of range");
            if (bad_prob(q.cand_probs[c])) return invalid("mode_b: sparse q probability negative / NaN / inf");
            for (uint32_t e = 0; e < c; ++e) {
                if (q.cand_ids[e] == id) return invalid("mode_b: duplicate sparse q candidate id");
            }
        }
        return Status::Ok();
    }
    return invalid("mode_b: unknown q kind");
}

// Ascending-id double sum of a probability row; false on a negative / NaN / inf entry.
bool row_sum(const float* w, uint32_t V, double* out) noexcept {
    double s = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        if (bad_prob(w[i])) return false;
        s += double(w[i]);
    }
    *out = s;
    return true;
}

} // namespace

bool env_flag_set(const char* name) noexcept {
    if (name == nullptr) return false;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    return !(v[0] == '0' && v[1] == '\0');
}

// ---------------------------------------------------------------------------------------------------------
// Philox4x32-10 (Random123); mirrors qw4_philox4x32_10 in shaders/qwen4/qw4_common.h.
// ---------------------------------------------------------------------------------------------------------
Philox4 philox4x32_10(Philox4 ctr, uint32_t key0, uint32_t key1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    uint32_t c0 = ctr.v[0], c1 = ctr.v[1], c2 = ctr.v[2], c3 = ctr.v[3];
    for (int r = 0; r < 10; ++r) {
        const uint64_t prod0 = uint64_t(kM0) * uint64_t(c0);
        const uint64_t prod1 = uint64_t(kM1) * uint64_t(c2);
        const uint32_t hi0 = uint32_t(prod0 >> 32), lo0 = uint32_t(prod0);
        const uint32_t hi1 = uint32_t(prod1 >> 32), lo1 = uint32_t(prod1);
        const uint32_t n0 = hi1 ^ c1 ^ key0;
        const uint32_t n2 = hi0 ^ c3 ^ key1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
        key0 += kW0;
        key1 += kW1;
    }
    Philox4 out{};
    out.v[0] = c0;
    out.v[1] = c1;
    out.v[2] = c2;
    out.v[3] = c3;
    return out;
}

double mode_b_uniform(uint64_t seed, uint32_t abs_pos, ModeBPurpose purpose) noexcept {
    Philox4 ctr{};
    ctr.v[0] = abs_pos;
    ctr.v[1] = static_cast<uint32_t>(purpose);
    ctr.v[2] = 0u;
    ctr.v[3] = 0u;
    const Philox4 r = philox4x32_10(ctr, static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint64_t a = r.v[0] >> 5; // 27 bits
    const uint64_t b = r.v[1] >> 6; // 26 bits
    return double((a << 26) | b) * 0x1p-53;
}

// ---------------------------------------------------------------------------------------------------------
// Mode B
// ---------------------------------------------------------------------------------------------------------
float draft_q_prob(const DraftQ& q, int32_t draft, uint32_t V) {
    if (draft < 0 || static_cast<uint32_t>(draft) >= V) return 0.0f;
    switch (q.kind) {
    case DraftQ::Kind::PointMass:
        return 1.0f;
    case DraftQ::Kind::Dense:
        return q.dense != nullptr ? q.dense[draft] : 0.0f;
    case DraftQ::Kind::Sparse:
        if (q.cand_ids == nullptr || q.cand_probs == nullptr) return 0.0f;
        for (uint32_t c = 0; c < q.n_cand; ++c) {
            if (q.cand_ids[c] == draft) return q.cand_probs[c];
        }
        return 0.0f;
    }
    return 0.0f;
}

Status mode_b_residual(const float* p, uint32_t V, const DraftQ& q, int32_t draft, float* out_resid,
                       double* out_sum) {
    if (p == nullptr || out_resid == nullptr || out_sum == nullptr || V == 0) {
        return invalid("mode_b_residual: null argument / empty vocabulary");
    }
    if (Status s = validate_q(q, V); !s.ok()) return s;
    switch (q.kind) {
    case DraftQ::Kind::PointMass:
        if (draft < 0 || static_cast<uint32_t>(draft) >= V) return invalid("mode_b_residual: draft out of range");
        for (uint32_t i = 0; i < V; ++i) out_resid[i] = resid_clamp(p[i], 0.0f);
        out_resid[draft] = resid_clamp(p[draft], 1.0f);
        break;
    case DraftQ::Kind::Sparse:
        for (uint32_t i = 0; i < V; ++i) out_resid[i] = resid_clamp(p[i], 0.0f);
        for (uint32_t c = 0; c < q.n_cand; ++c) {
            const int32_t id = q.cand_ids[c];
            out_resid[id] = resid_clamp(p[id], q.cand_probs[c]);
        }
        break;
    case DraftQ::Kind::Dense:
        for (uint32_t i = 0; i < V; ++i) {
            const float qv = q.dense[i];
            if (qv != qv || qv < 0.0f) return invalid("mode_b_residual: dense q probability negative / NaN");
            out_resid[i] = resid_clamp(p[i], qv);
        }
        break;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < V; ++i) sum += double(out_resid[i]);
    *out_sum = sum;
    return Status::Ok();
}

int32_t sample_ascending(const float* w, uint32_t V, double sum, double u) {
    if (w == nullptr || V == 0) return -1;
    const double target = u * sum;
    double  acc  = 0.0;
    int32_t last = -1;
    for (uint32_t i = 0; i < V; ++i) {
        const float wi = w[i];
        if (!(wi > 0.0f)) continue;
        acc += double(wi);
        last = static_cast<int32_t>(i);
        if (acc > target) return last;
    }
    return last; // rounding ran past the end (or u * sum >= the accumulated total): last positive-weight id
}

Status mode_b_verify(const float* p_rows, uint32_t V, const int32_t* drafts, uint32_t k, const DraftQ* q,
                     uint64_t seed, uint32_t pos0, std::vector<float>* scratch, ModeBOutcome* out) {
    if (out == nullptr) return invalid("mode_b_verify: null outcome");
    *out = ModeBOutcome{};
    if (p_rows == nullptr || V == 0 || scratch == nullptr) return invalid("mode_b_verify: null argument");
    if (k > kMaxTokensPerStep) return invalid("mode_b_verify: k > kMaxTokensPerStep");
    if (k > 0 && (drafts == nullptr || q == nullptr)) return invalid("mode_b_verify: null drafts / q");

    // Validate every row before drawing anything: a missing sparse candidate table is Unsupported whether or not
    // the row would be reached.
    for (uint32_t i = 0; i < k; ++i) {
        if (q[i].kind == DraftQ::Kind::Sparse && (q[i].cand_ids == nullptr || q[i].cand_probs == nullptr)) {
            return unsupported_sparse();
        }
    }
    for (uint32_t i = 0; i < k; ++i) {
        if (Status s = validate_q(q[i], V); !s.ok()) return s;
        const int32_t d = drafts[i];
        if (d < 0 || static_cast<uint32_t>(d) >= V) return invalid("mode_b_verify: draft id out of range");
        const float qd = draft_q_prob(q[i], d, V);
        if (!(qd > 0.0f) || !std::isfinite(qd)) {
            return invalid("mode_b_verify: draft outside the support of its q (q(d) must be > 0)");
        }
    }

    for (uint32_t i = 0; i < k; ++i) {
        const float*  p_i = p_rows + size_t(i) * V;
        const int32_t d   = drafts[i];
        const uint32_t abs_pos = pos0 + i + 1u;
        const double pd = double(p_i[d]);
        const double qd = double(draft_q_prob(q[i], d, V));
        if (!(pd >= 0.0) || !std::isfinite(pd)) return invalid("mode_b_verify: target probability negative / NaN");
        const double ratio = std::min(1.0, pd / qd);
        const double u     = mode_b_uniform(seed, abs_pos, ModeBPurpose::Accept);
        if (u < ratio) {
            out->tokens[out->count++] = d;
            ++out->accepted;
            continue;
        }
        // First reject: residual norm(max(0, p_i - q_i)).
        if (scratch->size() < V) scratch->resize(V);
        double rsum = 0.0;
        if (Status s = mode_b_residual(p_i, V, q[i], d, scratch->data(), &rsum); !s.ok()) return s;
        const double ur = mode_b_uniform(seed, abs_pos, ModeBPurpose::Residual);
        int32_t tok = -1;
        if (rsum > 0.0) {
            tok = sample_ascending(scratch->data(), V, rsum, ur);
        } else {
            // Degenerate residual (p_i <= q_i everywhere, i.e. p_i == q_i): exact arithmetic would have accepted
            // with probability 1; fall back to sampling p_i itself.
            double psum = 0.0;
            if (!row_sum(p_i, V, &psum)) return invalid("mode_b_verify: target row negative / NaN");
            tok = sample_ascending(p_i, V, psum, ur);
        }
        if (tok < 0) return invalid("mode_b_verify: target row has no positive probability");
        out->tokens[out->count++] = tok;
        return Status::Ok();
    }

    // Every draft accepted: bonus token from p_k.
    const float* p_k = p_rows + size_t(k) * V;
    double psum = 0.0;
    if (!row_sum(p_k, V, &psum)) return invalid("mode_b_verify: bonus row negative / NaN");
    const int32_t tok = sample_ascending(p_k, V, psum, mode_b_uniform(seed, pos0 + k + 1u, ModeBPurpose::Bonus));
    if (tok < 0) return invalid("mode_b_verify: bonus row has no positive probability");
    out->tokens[out->count++] = tok;
    return Status::Ok();
}

void target_probs_from_logits(float* l, uint32_t V, const SamplingParams& sp, SamplingFilterScratch* scratch,
                              float* p_out) {
    if (l == nullptr || V == 0 || scratch == nullptr || p_out == nullptr) return;
    for (const auto& [id, bias] : sp.logit_bias) {
        if (id >= 0 && static_cast<uint32_t>(id) < V) l[id] += bias;
    }
    (void)filter_sampling_logits(l, V, sp, scratch); // NaN -> -inf, excluded ids -> -inf

    // Lowest id with the maximum kept logit (NaN never survives the filter).
    uint32_t arg = 0;
    float    mx  = l[0];
    for (uint32_t i = 1; i < V; ++i) {
        if (l[i] > mx) {
            mx  = l[i];
            arg = i;
        }
    }
    const bool sampled = sp.temperature > 0.0f;
    if (!sampled || !std::isfinite(mx)) {
        // Greedy (T <= 0) or a degenerate +-inf maximum: the whole mass on the lowest-id maximum.
        std::fill(p_out, p_out + V, 0.0f);
        p_out[arg] = 1.0f;
        return;
    }
    const double inv_t = 1.0 / double(sp.temperature);
    const double m     = double(mx) * inv_t;
    double sum = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        if (l[i] == -std::numeric_limits<float>::infinity()) continue;
        sum += std::exp(double(l[i]) * inv_t - m);
    }
    for (uint32_t i = 0; i < V; ++i) {
        if (l[i] == -std::numeric_limits<float>::infinity()) {
            p_out[i] = 0.0f;
        } else {
            p_out[i] = static_cast<float>(std::exp(double(l[i]) * inv_t - m) / sum);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Tier-0 cascade
// ---------------------------------------------------------------------------------------------------------
SuffixCascade::~SuffixCascade() = default;

Status SuffixCascade::create(const CascadeConfig& cfg, bool suffix_enabled, std::unique_ptr<SuffixCascade>* out) {
    if (out == nullptr) return invalid("SuffixCascade::create: null output");
    if (cfg.min_ngram == 0) return invalid("SuffixCascade::create: min_ngram must be >= 1");
    std::unique_ptr<SuffixCascade> c(new SuffixCascade());
    c->cfg_            = cfg;
    c->cfg_.max_copy_k = std::min<uint32_t>(cfg.max_copy_k, kMaxTokensPerStep - 1u);
    c->cfg_.take_min   = std::max<uint32_t>(cfg.take_min, 1u);
    if (suffix_enabled && c->cfg_.max_copy_k > 0) {
        c->suffix_ = cache::create_suffix_automaton(c->cfg_.min_ngram, c->cfg_.confident_match, c->cfg_.max_copy_k,
                                                    c->cfg_.cooldown_steps, c->cfg_.stop_ids);
        if (!c->suffix_) return Status::Err(ErrorCode::OutOfMemory, "SuffixCascade::create: automaton allocation");
        c->drafter_ = c->suffix_.get();
    }
    *out = std::move(c);
    return Status::Ok();
}

void SuffixCascade::reset() {
    if (drafter_) drafter_->reset();
}

void SuffixCascade::ingest(const int32_t* toks, size_t n) {
    if (drafter_ && toks != nullptr && n > 0) drafter_->ingest(toks, n);
}

CascadeDecision SuffixCascade::decide(uint32_t max_k, bool dflash2_available, bool mtp_available) const {
    CascadeDecision d{};
    max_k = std::min<uint32_t>(max_k, kMaxTokensPerStep - 1u);
    if (max_k == 0) return d; // no room for drafts: plain R = 1 step
    if (drafter_) {
        const uint32_t kk = std::min(max_k, cfg_.max_copy_k);
        const uint32_t ns = drafter_->propose(d.drafts, kk);
        d.match_len = drafter_->last_match_len();
        if (ns > 0 && (ns >= cfg_.take_min || d.match_len >= cfg_.confident_match)) {
            d.tier = DraftTier::Suffix;
            d.n    = ns;
            return d;
        }
        std::fill(std::begin(d.drafts), std::end(d.drafts), 0);
    }
    if (dflash2_available) {
        d.tier = DraftTier::DFlash2;
    } else if (mtp_available) {
        d.tier = DraftTier::Mtp;
    }
    return d;
}

void SuffixCascade::record_outcome(const CascadeDecision& d, uint32_t accepted) {
    if (!drafter_) return;
    if (d.tier == DraftTier::Suffix && d.n > 0) {
        const uint32_t acc = std::min(accepted, d.n);
        drafter_->record_outcome(d.n, acc);
        suffix_draft_tokens_ += d.n;
        suffix_accepted_ += acc;
    } else {
        drafter_->record_outcome(0, 0); // ticks the automaton's hysteresis cooldown
    }
}

size_t SuffixCascade::last_match_len() const noexcept { return drafter_ ? drafter_->last_match_len() : 0u; }

void SuffixCascade::attach_morph(armature::cache::MorphSpecDrafter* m) noexcept {
    morph_ = m;
    drafter_ = m != nullptr ? static_cast<SuffixAutomaton*>(m) : suffix_.get();
}

uint32_t SuffixCascade::propose_train_free(int32_t* toks, float* probs, uint32_t max_k) const {
    max_k = std::min<uint32_t>({max_k, cfg_.max_copy_k, kMaxTokensPerStep - 1u});
    if (drafter_ == nullptr || max_k == 0u) return 0u;
    if (morph_ != nullptr) {
        armature::cache::MorphGraft g[1];
        if (morph_->propose_multi_grafts(g, max_k) == 0u) return 0u;
        const uint32_t n = std::min(g[0].length, max_k);
        std::copy_n(g[0].tokens.begin(), n, toks);
        std::copy_n(g[0].probs.begin(), n, probs);
        return n;
    }
    const uint32_t n = drafter_->propose(toks, max_k);
    const bool confident = drafter_->last_match_len() >= cfg_.confident_match;
    if (n == 0u || (n < cfg_.take_min && !confident)) return 0u;
    std::fill_n(probs, n, confident ? 0.9f : 0.7f);
    return n;
}

void SuffixCascade::record_train_free(uint32_t proposed, uint32_t accepted) {
    if (drafter_ == nullptr) return;
    accepted = std::min(accepted, proposed);
    drafter_->record_outcome(proposed, accepted);
    suffix_draft_tokens_ += proposed;
    suffix_accepted_ += accepted;
}

void SuffixCascade::note_neural(uint32_t depth, uint32_t accepted) noexcept {
    if (depth == 0u) return;
    accepted = std::min(accepted, depth);
    const double a = neural_depth_ > 0.0 ? 0.2 : 1.0;
    neural_depth_ += a * (double(depth) - neural_depth_);
    neural_accepted_ += a * (double(accepted) - neural_accepted_);
}

float SuffixCascade::neural_step_prob() const noexcept {
    if (!(neural_depth_ > 0.0)) return 0.7f;  // no verified draft yet
    const auto d = static_cast<uint32_t>(std::max(1L, std::lround(neural_depth_)));
    return static_cast<float>(armature::cache::neural_step_prob_from_acceptance_rate(neural_accepted_ / neural_depth_, d));
}

void SuffixCascade::note_dflash2(uint32_t proposed, uint32_t accepted) noexcept {
    dflash2_draft_tokens_ += proposed;
    dflash2_accepted_ += std::min(accepted, proposed);
}

} // namespace dynamo::qwen4

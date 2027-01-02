#pragma once

// src/cache/serving_guards.hpp — family-agnostic, pure C++20 admission / scheduling / sampling guards.

#include "dynamo/engine.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace dynamo::cache {

// Below this a positive temperature is treated as greedy: `1.0f / T` overflows to +inf for subnormal T.
inline constexpr float kMinSamplingTemperature = 1e-5f;

// Upper clamp: keeps `+Inf` / `1e38` finite, so `1 / T` never collapses to zero.
inline constexpr float kMaxSamplingTemperature = 1e6f;

// NaN, negative, zero and sub-threshold temperatures are greedy (0); everything else is clamped to the maximum.
inline float sanitize_temperature(float t) noexcept {
    if (!(t >= kMinSamplingTemperature)) return 0.0f;
    return std::min(t, kMaxSamplingTemperature);
}

// For GPU samplers reached with `temperature > 0`: always a finite, positive inverse temperature.
inline float safe_inv_temperature(float t) noexcept {
    if (!(t >= kMinSamplingTemperature)) return 1.0f / kMinSamplingTemperature;
    return 1.0f / std::min(t, kMaxSamplingTemperature);
}

// No Dynamo backend wires the constrained JSON grammar mask yet, so a schema must be rejected, not ignored.
inline Status reject_unsupported_json_schema(const GenerationRequest& req) {
    if (req.json_schema.empty()) return Status::Ok();
    return Status::Err(ErrorCode::Unsupported,
                       "response_format json_schema / json_object is not supported by this backend");
}

// Whether requests that only hold their first token keep waiting for earlier prompts to finish prefilling, so
// that decode starts as one batch. Holds when the remaining earlier prefill is short (<= 4 busy chunks), or when
// the pending prompts are no more than 4x the smallest waiting request (homogeneous burst: full lockstep).
inline bool burst_hold_allowed(uint64_t pending_rows_total,
                               uint64_t pending_rows_max,
                               uint64_t min_waiting_rows,
                               uint64_t busy_chunk) noexcept {
    return pending_rows_total <= 4u * busy_chunk || pending_rows_max <= 4u * min_waiting_rows;
}

// Leading tokens of a verified run that will actually be delivered: through the first stop token, and never past
// the `max_tokens` budget or the context limit. `generated` counts tokens emitted before this run;
// `is_stop(tok, gen_after)` is the engine's stop rule (`gen_after` includes `tok`, so it can honour `min_tokens`).
template <typename IsStop>
inline uint32_t deliverable_count(std::span<const int32_t> toks,
                                  uint32_t generated,
                                  uint32_t max_tokens,
                                  uint32_t prompt_len,
                                  uint32_t max_model_len,
                                  IsStop&& is_stop) {
    if (generated >= max_tokens || uint64_t(prompt_len) + generated >= max_model_len) return 0u;
    uint32_t n = 0u;
    for (const int32_t tok : toks) {
        const uint32_t gen_after = generated + ++n;
        if (is_stop(tok, gen_after) || gen_after >= max_tokens ||
            uint64_t(prompt_len) + gen_after >= max_model_len) {
            break;
        }
    }
    return n;
}

// KV page demand of the requests already running, for admission control.
struct KvAdmissionLoad {
    uint64_t active      = 0;  // running requests
    uint64_t committed   = 0;  // pages they will hold once their prompts are in
    uint64_t outstanding = 0;  // part of `committed` not allocated yet

    void add(uint64_t held_pages, uint64_t want_pages) noexcept {
        const uint64_t want = std::max(held_pages, want_pages);
        ++active;
        committed += want;
        outstanding += want - held_pages;
    }
};

inline uint64_t kv_pages_for(uint64_t tokens, uint64_t page_tokens) noexcept {
    return page_tokens == 0u ? 0u : (tokens + page_tokens - 1u) / page_tokens;
}

// Whether a request needing `new_pages` may start next to `load`. An idle engine always admits (nothing would ever
// free more pages); otherwise the pool must hold the new prompt plus one growth page per running request. Either of
// two lower bounds suffices: `pages_free` may count evictable cached pages as used, while the running requests'
// footprint counts pages they share with each other more than once.
inline bool kv_admission_allowed(uint64_t new_pages,
                                 const KvAdmissionLoad& load,
                                 uint64_t pages_total,
                                 uint64_t pages_free) noexcept {
    if (load.active == 0u || pages_total == 0u) return true;
    const uint64_t need = new_pages + load.active + 1u;
    return pages_free >= need + load.outstanding || pages_total >= need + load.committed;
}

}  // namespace dynamo::cache

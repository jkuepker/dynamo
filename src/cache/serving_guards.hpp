#pragma once

// src/cache/serving_guards.hpp — family-agnostic, pure C++20 admission / scheduling / sampling guards.

#include "dynamo/engine.hpp"

#include <algorithm>
#include <cstdint>

namespace dynamo::cache {

// Below this a positive temperature is treated as greedy: `1.0f / T` overflows to +inf for subnormal T.
inline constexpr float kMinSamplingTemperature = 1e-5f;

inline float sanitize_temperature(float t) noexcept {
    return t >= kMinSamplingTemperature ? t : 0.0f;
}

// For GPU samplers reached with `temperature > 0`: a finite inverse temperature.
inline float safe_inv_temperature(float t) noexcept {
    return 1.0f / std::max(t, kMinSamplingTemperature);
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

}  // namespace dynamo::cache

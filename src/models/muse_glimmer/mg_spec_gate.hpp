#pragma once
// src/models/muse_glimmer/mg_spec_gate.hpp — payoff gate of the batched (2..4 slot) speculative step.
//
// Drafting is sequential (one DFlash-2 block per slot) and the verify frame is wider than a decode frame, so a batched
// spec step only pays off when its wall time per emitted token beats batched decode. Host-only scheduling policy:
// it never changes tokens, only which of two token-exact paths a tick takes.
//
//   cost-aware (default): decode first to measure ms / token at this B, then probe spec; back off (doubling wait) as
//                         soon as a probe is > 2x the decode cost, or after >= 2 probes that do not beat it.
//   legacy (DYNAMO_NO_MG_R1_C4_FIX=1): Wave 7 gate — >= 3.0 emitted tokens per slot and frame (EWMA over 3 frames).

#include "mg_constants.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace dynamo::muse_glimmer {

class MgSpecGate final {
public:
    static constexpr float    kMinTokens = 3.0f;
    static constexpr uint32_t kWait = 64, kMaxWait = 1024;

    void set_cost_aware(bool on) noexcept { cost_aware_ = on; }
    bool cost_aware() const noexcept { return cost_aware_; }

    // True when this tick may try a batched spec step for `b` slots; consumes one backoff tick otherwise.
    bool allow(uint32_t b) noexcept {
        if (cost_aware_ && (b > kMaxSpecBatch || decode_ms_[b] <= 0.0)) return false;  // no baseline yet
        if (left_ == 0) return true;
        --left_;
        return false;
    }

    void record_decode(uint32_t b, double ms, uint32_t tokens) noexcept {
        if (b > kMaxSpecBatch || tokens == 0 || !(ms > 0.0)) return;
        const double c = ms / tokens;
        decode_ms_[b] = decode_ms_[b] > 0.0 ? 0.5 * (decode_ms_[b] + c) : c;
    }

    // Returns true when this record closed the gate.
    bool record_spec(uint32_t b, double ms, uint32_t tokens) noexcept {
        if (b == 0 || b > kMaxSpecBatch || tokens == 0) return false;
        if (cost_aware_) {
            const double c = ms / tokens;
            ewma_ = frames_ == 0 ? c : 0.5 * (ewma_ + c);
            ++frames_;
            const double base = decode_ms_[b];
            if (base <= 0.0) return false;
            if (c <= 2.0 * base) {
                if (frames_ < 2u) return false;
                if (ewma_ < base) {
                    wait_ = kWait;
                    return false;
                }
            }
        } else {
            const double t = static_cast<double>(tokens) / b;
            ewma_ = frames_ == 0 ? t : 0.5 * (ewma_ + t);
            if (++frames_ < 3u) return false;
            if (ewma_ >= kMinTokens) {
                wait_ = kWait;
                return false;
            }
        }
        left_ = wait_;
        wait_ = std::min(kMaxWait, wait_ * 2u);
        frames_ = 0;
        return true;
    }

private:
    bool     cost_aware_ = true;
    double   ewma_ = 0.0;
    uint32_t frames_ = 0, wait_ = kWait, left_ = 0;
    std::array<double, kMaxSpecBatch + 1> decode_ms_{};
};

} // namespace dynamo::muse_glimmer

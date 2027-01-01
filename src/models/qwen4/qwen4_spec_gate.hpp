#pragma once
// src/models/qwen4/qwen4_spec_gate.hpp — payoff gate of the Round 2 batched (2..4 slot) speculative step.
//
// A batched spec step verifies more rows than a decode_batch frame and may draft one slot after another, so it pays off
// only when its wall time per emitted token beats batched decode. Host-only scheduling policy: it picks which of two
// token-exact paths a tick takes, never a token. Decode first to get a baseline for this slot count, then probe; back
// off (doubling wait) after one probe > 2x the baseline or >= 2 probes that do not beat it, then probe again. While the
// gate is open a decode_batch tick is never run, so the baseline is refreshed every kRefresh spec steps.

#include <algorithm>
#include <array>
#include <cstdint>

namespace dynamo::qwen4 {

class Qwen4SpecGate final {
public:
    static constexpr uint32_t kMaxSlots = 4, kWait = 64, kMaxWait = 1024, kRefresh = 256;

    // True when this tick may try a batched spec step for `b` slots; consumes one backoff tick otherwise.
    bool allow(uint32_t b) noexcept {
        if (b < 2u || b > kMaxSlots || decode_ms_[b] <= 0.0) return false;  // no baseline yet
        if (b != slots_) {
            slots_ = b;
            frames_ = 0;
            left_ = 0;
            wait_ = kWait;
        }
        if (left_ != 0u) {
            --left_;
            return false;
        }
        if (since_refresh_ >= kRefresh) {
            since_refresh_ = 0;
            return false;
        }
        return true;
    }

    void record_decode(uint32_t b, double ms, uint32_t tokens) noexcept {
        if (b < 2u || b > kMaxSlots || tokens == 0u || !(ms > 0.0)) return;
        const double c = ms / tokens;
        decode_ms_[b] = decode_ms_[b] > 0.0 ? 0.5 * (decode_ms_[b] + c) : c;
    }

    // Returns true when this record closed the gate. A change of slot count restarts the probe.
    bool record_spec(uint32_t b, double ms, uint32_t tokens) noexcept {
        if (b < 2u || b > kMaxSlots || tokens == 0u || !(ms > 0.0)) return false;
        if (b != slots_) {
            slots_ = b;
            frames_ = 0;
        }
        const double c = ms / tokens, base = decode_ms_[b];
        ewma_ = frames_ == 0u ? c : 0.5 * (ewma_ + c);
        ++frames_;
        ++since_refresh_;
        if (base <= 0.0) return false;
        if (c <= 2.0 * base) {
            if (frames_ < 2u) return false;
            if (ewma_ < base) {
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
    double   ewma_ = 0.0;
    uint32_t frames_ = 0, wait_ = kWait, left_ = 0, slots_ = 0, since_refresh_ = 0;
    std::array<double, kMaxSlots + 1> decode_ms_{};
};

} // namespace dynamo::qwen4

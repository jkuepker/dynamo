#pragma once

// src/models/nemochonk/nc_profile.hpp — `DYNAMO_NC_PROFILE=1` GPU phase breakdown.
//
// `mark(st, phase)` attributes all work encoded since the previous mark to `phase` by ending the command
// buffer there and waiting for it. That serializes phases that normally overlap and adds command-buffer
// overhead, so profiled totals are higher than an unprofiled run; use them for relative cost only.
// When profiling is off `mark` is a single predictable branch.

#include "dynamo/metal_ctx.hpp"

#include <array>
#include <cstdint>
#include <cstdio>

namespace dynamo::nemochonk {

enum class NcPhase : uint32_t {
    Residual = 0,  // embed, wide-residual reads / writes, norms
    GdpProj,
    GdpScan,       // conv, Householder recurrence, gated norm
    GdpOut,
    DsaProj,       // Q / K / V / indexer projections + KV write
    DsaIdx,
    DsaAttn,
    DsaOut,
    MoeRoute,      // router, latent down, shared expert, bucketing
    MoeS1,
    MoeS2,
    MoeOut,        // weighted reduce, norm, latent up
    DenseMlp,
    LmHead,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(NcPhase::Count)> kNcPhaseNames = {
    "residual", "gdp_proj", "gdp_scan", "gdp_out", "dsa_proj", "dsa_idx", "dsa_attn",
    "dsa_out", "moe_route", "moe_s1", "moe_s2", "moe_out", "dense_mlp", "lm_head",
};

class NcProfiler final {
public:
    void enable(bool on) noexcept { on_ = on; }
    bool enabled() const noexcept { return on_; }

    void begin(bool prefill) noexcept {
        if (!on_) return;
        bucket_ = prefill ? 0u : 1u;
        ++steps_[bucket_];
    }

    void mark(MetalCommandStream& st, NcPhase phase) {
        if (!on_ || !status_.ok()) return;
        uint64_t ev = 0;
        status_ = st.commit(&ev);
        if (status_.ok()) status_ = st.wait_event(ev);
        if (!status_.ok()) return;
        add(st, phase);
        status_ = st.begin_frame();
    }

    // The caller already committed and waited for the last command buffer of the step.
    void finish(const MetalCommandStream& st, NcPhase phase, uint32_t tokens) noexcept {
        if (!on_) return;
        add(st, phase);
        tokens_[bucket_] += tokens;
    }

    // First command-buffer error seen by `mark` (cleared on read).
    Status take_status() {
        Status s = status_;
        status_  = Status::Ok();
        return s;
    }

    void print(std::FILE* f) const {
        static constexpr const char* kKind[2] = {"prefill", "decode"};
        for (uint32_t b = 0; b < 2u; ++b) {
            if (steps_[b] == 0u) continue;
            double total = 0.0;
            for (double us : us_[b]) total += us;
            std::fprintf(f, "[nc-profile] %s: steps=%llu tokens=%llu gpu_ms=%.2f (phases serialized)\n", kKind[b],
                         static_cast<unsigned long long>(steps_[b]),
                         static_cast<unsigned long long>(tokens_[b]), total * 1e-3);
            for (size_t i = 0; i < kNcPhaseNames.size(); ++i) {
                if (us_[b][i] <= 0.0) continue;
                std::fprintf(f, "[nc-profile]   %-10s %10.2f ms  %5.1f%%\n", kNcPhaseNames[i],
                             us_[b][i] * 1e-3, 100.0 * us_[b][i] / total);
            }
        }
    }

private:
    void add(const MetalCommandStream& st, NcPhase phase) noexcept {
        us_[bucket_][static_cast<size_t>(phase)] += st.last_gpu_duration_us();
    }

    using PhaseUs = std::array<double, static_cast<size_t>(NcPhase::Count)>;
    std::array<PhaseUs, 2>  us_{};
    std::array<uint64_t, 2> steps_{};
    std::array<uint64_t, 2> tokens_{};
    uint32_t                bucket_ = 0u;
    bool                    on_     = false;
    Status                  status_ = Status::Ok();
};

} // namespace dynamo::nemochonk

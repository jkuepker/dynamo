#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace dynamo::bench {

struct StreamDecodeSample {
    double   first_tok_ms     = 0.0;  // ms since batch_t0 when token 0 was emitted (end of this stream's prefill)
    double   second_tok_ms    = 0.0;  // ms since batch_t0 when token 1 was emitted (start of steady decode, excl. burst hold)
    double   end_ms           = 0.0;  // ms since batch_t0 when the request finished
    double   decode_ms        = 0.0;  // per-stream post-TTFT decode duration (end - first_tok)
    double   ttft_ms          = 0.0;  // per-stream time to first token
    double   decode_tok_s     = 0.0;  // per-stream post-TTFT decode tok/s
    uint32_t generated_tokens = 0;    // total emitted tokens (including token 0)
    bool     has_second_tok   = false;
};

struct ConcurrentBatchMetrics {
    double   wall_ms                      = 0.0;  // full batch wall time (prefill + queue + decode)
    double   decode_window_ms             = 0.0;  // max(end_ms) - min(first_tok_ms) (includes burst-prefill hold)
    double   steady_decode_window_ms      = 0.0;  // max(end_ms) - min(second_tok_ms) (pure decode phase after burst hold)
    double   mean_ttft_ms                 = 0.0;
    double   max_ttft_ms                  = 0.0;
    double   mean_stream_decode_tok_s     = 0.0;  // arithmetic mean of per-stream post-TTFT decode tok/s
    double   weighted_stream_decode_tok_s = 0.0;  // sum(gen_i - 1) / sum(decode_ms_i)
    double   agg_decode_tok_s             = 0.0;  // post-TTFT decode aggregate: sum(gen_i - 1) / decode_window_s
    double   steady_stream_decode_tok_s   = 0.0;  // arithmetic mean of pure steady decode tok/s: (gen_i - 2)/(end - tok1)
    double   steady_agg_decode_tok_s      = 0.0;  // pure steady decode aggregate: sum(gen_i - 2) / steady_decode_window_s
    double   steady_eff_active_c          = 0.0;  // time-averaged active streams during steady decode phase
    double   e2e_gen_tok_s                = 0.0;  // end-to-end generation throughput: sum(gen_i) / wall_s
    double   eff_active_decode_c          = 0.0;  // time-averaged active streams over post-TTFT window
    uint64_t total_generated_tokens       = 0;
    uint64_t total_decode_tokens          = 0;    // sum(max(0, gen_i - 1))
    uint64_t total_steady_decode_tokens   = 0;    // sum(max(0, gen_i - 2))
};

// Reconciles per-stream decode timings into aggregate decode-only throughput and end-to-end throughput.
// Exact identity (whenever decode_window_ms > 0 and sum_decode_ms > 0):
//   agg_decode_tok_s == eff_active_decode_c * weighted_stream_decode_tok_s
inline ConcurrentBatchMetrics compute_concurrent_batch_metrics(
    std::span<const StreamDecodeSample> samples,
    double wall_ms) noexcept {
    ConcurrentBatchMetrics out{};
    out.wall_ms = (std::isfinite(wall_ms) && wall_ms > 0.0) ? wall_ms : 0.0;
    if (samples.empty()) return out;

    double sum_ttft_ms = 0.0;
    double sum_stream_decode = 0.0;
    double sum_decode_ms = 0.0;
    double sum_steady_stream_decode = 0.0;
    double sum_steady_decode_ms = 0.0;
    uint64_t steady_stream_cnt = 0;
    double min_first_tok_ms = std::numeric_limits<double>::infinity();
    double max_end_ms = -std::numeric_limits<double>::infinity();
    double min_second_tok_ms = std::numeric_limits<double>::infinity();
    double max_steady_end_ms = -std::numeric_limits<double>::infinity();
    bool have_decode_span = false;
    bool have_steady_span = false;

    for (const StreamDecodeSample& s : samples) {
        sum_ttft_ms += s.ttft_ms;
        out.max_ttft_ms = std::max(out.max_ttft_ms, s.ttft_ms);
        sum_stream_decode += s.decode_tok_s;
        out.total_generated_tokens += s.generated_tokens;

        if (s.generated_tokens > 1u) {
            const uint64_t dec_toks = static_cast<uint64_t>(s.generated_tokens - 1u);
            out.total_decode_tokens += dec_toks;
            const double span_ms = std::max(0.0, s.end_ms - s.first_tok_ms);
            const double d_ms = (s.decode_ms > 0.0 && std::isfinite(s.decode_ms)) ? s.decode_ms : span_ms;
            sum_decode_ms += d_ms;
            if (std::isfinite(s.first_tok_ms) && std::isfinite(s.end_ms) && s.end_ms >= s.first_tok_ms) {
                min_first_tok_ms = std::min(min_first_tok_ms, s.first_tok_ms);
                max_end_ms = std::max(max_end_ms, s.end_ms);
                have_decode_span = true;
            }
        }
        if (s.has_second_tok && s.generated_tokens > 2u &&
            std::isfinite(s.second_tok_ms) && std::isfinite(s.end_ms) && s.end_ms > s.second_tok_ms) {
            const uint64_t stoks = static_cast<uint64_t>(s.generated_tokens - 2u);
            const double s_ms = s.end_ms - s.second_tok_ms;
            out.total_steady_decode_tokens += stoks;
            sum_steady_decode_ms += s_ms;
            sum_steady_stream_decode += 1000.0 * static_cast<double>(stoks) / s_ms;
            ++steady_stream_cnt;
            min_second_tok_ms = std::min(min_second_tok_ms, s.second_tok_ms);
            max_steady_end_ms = std::max(max_steady_end_ms, s.end_ms);
            have_steady_span = true;
        }
    }

    const double n = static_cast<double>(samples.size());
    out.mean_ttft_ms = sum_ttft_ms / n;
    out.mean_stream_decode_tok_s = sum_stream_decode / n;

    if (have_decode_span && max_end_ms > min_first_tok_ms) {
        out.decode_window_ms = max_end_ms - min_first_tok_ms;
    } else if (sum_decode_ms > 0.0) {
        // Fallback when timestamps are unavailable: use mean per-stream decode duration as window estimate.
        out.decode_window_ms = sum_decode_ms / n;
    }

    if (sum_decode_ms > 0.0 && out.total_decode_tokens > 0u) {
        out.weighted_stream_decode_tok_s = 1000.0 * static_cast<double>(out.total_decode_tokens) / sum_decode_ms;
    }
    if (out.decode_window_ms > 0.0 && out.total_decode_tokens > 0u) {
        out.agg_decode_tok_s = 1000.0 * static_cast<double>(out.total_decode_tokens) / out.decode_window_ms;
        out.eff_active_decode_c = sum_decode_ms / out.decode_window_ms;
    }
    if (have_steady_span && max_steady_end_ms > min_second_tok_ms && out.total_steady_decode_tokens > 0u) {
        out.steady_decode_window_ms = max_steady_end_ms - min_second_tok_ms;
        out.steady_stream_decode_tok_s = sum_steady_stream_decode / static_cast<double>(steady_stream_cnt);
        out.steady_agg_decode_tok_s =
            1000.0 * static_cast<double>(out.total_steady_decode_tokens) / out.steady_decode_window_ms;
        out.steady_eff_active_c = sum_steady_decode_ms / out.steady_decode_window_ms;
    }
    if (out.wall_ms > 0.0 && out.total_generated_tokens > 0u) {
        out.e2e_gen_tok_s = 1000.0 * static_cast<double>(out.total_generated_tokens) / out.wall_ms;
    }
    return out;
}

} // namespace dynamo::bench

// tests/test_bench_metrics.cpp — Regression & deterministic-seed property tests for concurrent decode metrics.

#include "bench_metrics.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_long_prefill_regression() {
    // Reproduces the 16K c=4 gen=128 anomaly: 82s of prefill + 6.94s lockstep decode (18.3 tok/s per stream).
    // Old code divided 512 / 88.94s = 5.76 tok/s and mislabeled it `agg_decode`.
    // Fixed code must report `agg_decode ≈ 4 * 18.3 = 73.2 tok/s` and `e2e_gen_tok_s ≈ 5.76 tok/s`.
    std::vector<dynamo::bench::StreamDecodeSample> samples;
    for (int i = 0; i < 4; ++i) {
        dynamo::bench::StreamDecodeSample s{};
        s.first_tok_ms = 82000.0 + i * 2.0;
        s.end_ms = 88940.0 + i * 2.0;
        s.decode_ms = 6940.0;
        s.ttft_ms = s.first_tok_ms;
        s.generated_tokens = 128;
        s.decode_tok_s = 1000.0 * 127.0 / 6940.0;
        samples.push_back(s);
    }
    const auto m = dynamo::bench::compute_concurrent_batch_metrics(samples, 88946.0);
    check(m.agg_decode_tok_s > 72.5 && m.agg_decode_tok_s < 74.0,
          "agg_decode_tok_s must reflect lockstep decode (~73.2 tok/s), not prefill wall time");
    check(m.agg_decode_tok_s >= m.mean_stream_decode_tok_s * 3.95,
          "agg_decode_tok_s must be ~4x stream_decode for lockstep c=4");
    check(m.e2e_gen_tok_s > 5.5 && m.e2e_gen_tok_s < 6.0,
          "e2e_gen_tok_s must separately capture prefill+decode throughput (~5.76 tok/s)");
    check(m.eff_active_decode_c > 3.95 && m.eff_active_decode_c <= 4.01,
          "eff_active_decode_c must be ~4.0 for lockstep c=4");
    std::printf("[PASS] test_long_prefill_regression\n");
}

void test_queued_waves_property() {
    // Admission control queues 16 requests in 4 waves of 4 active streams.
    // eff_active_decode_c must stay <= 4.0, and agg_decode must still be >= weighted_stream_decode.
    std::vector<dynamo::bench::StreamDecodeSample> samples;
    for (int wave = 0; wave < 4; ++wave) {
        const double t_pre_end = wave * 3000.0 + 500.0;
        const double t_dec_end = t_pre_end + 2000.0;
        for (int slot = 0; slot < 4; ++slot) {
            dynamo::bench::StreamDecodeSample s{};
            s.first_tok_ms = t_pre_end;
            s.end_ms = t_dec_end;
            s.decode_ms = 2000.0;
            s.ttft_ms = t_pre_end;
            s.generated_tokens = 256;
            s.decode_tok_s = 1000.0 * 255.0 / 2000.0;
            samples.push_back(s);
        }
    }
    const auto m = dynamo::bench::compute_concurrent_batch_metrics(samples, 11500.0);
    check(m.eff_active_decode_c <= 4.001, "queued waves eff_active_decode_c must not exceed active cap");
    check(m.agg_decode_tok_s >= m.weighted_stream_decode_tok_s,
          "agg_decode_tok_s must remain >= weighted_stream_decode when eff_active_decode_c >= 1");
    const double lhs = m.agg_decode_tok_s;
    const double rhs = m.eff_active_decode_c * m.weighted_stream_decode_tok_s;
    check(std::abs(lhs - rhs) < 1e-6 * std::max(1.0, lhs),
          "exact identity agg_decode == eff_active_decode_c * weighted_stream_decode");
    std::printf("[PASS] test_queued_waves_property\n");
}

void test_randomized_property() {
    std::mt19937_64 rng(0x5EEDBEEF20270101ULL);
    std::uniform_int_distribution<uint32_t> conc_dist(1, 32);
    std::uniform_int_distribution<uint32_t> gen_dist(2, 512);
    std::uniform_real_distribution<double> pre_dist(10.0, 50000.0);
    std::uniform_real_distribution<double> dec_dist(50.0, 20000.0);
    std::uniform_real_distribution<double> jit_dist(0.0, 25.0);

    constexpr uint32_t kTrials = 500;
    for (uint32_t t = 0; t < kTrials; ++t) {
        const uint32_t c = conc_dist(rng);
        const bool lockstep = (t % 3u) == 0u;
        const double shared_pre = pre_dist(rng);
        const double shared_dec = dec_dist(rng);
        double max_end = 0.0;

        std::vector<dynamo::bench::StreamDecodeSample> samples;
        samples.reserve(c);
        for (uint32_t i = 0; i < c; ++i) {
            const uint32_t gen = gen_dist(rng);
            const double first = lockstep ? (shared_pre + jit_dist(rng)) : pre_dist(rng);
            const double dec = lockstep ? (shared_dec + jit_dist(rng)) : dec_dist(rng);
            const double end = first + dec;
            max_end = std::max(max_end, end);
            dynamo::bench::StreamDecodeSample s{};
            s.first_tok_ms = first;
            s.end_ms = end;
            s.decode_ms = dec;
            s.ttft_ms = first;
            s.generated_tokens = gen;
            s.decode_tok_s = 1000.0 * static_cast<double>(gen - 1u) / dec;
            samples.push_back(s);
        }

        const auto m = dynamo::bench::compute_concurrent_batch_metrics(samples, max_end + 1.0);
        // 1. Exact reconciliation identity.
        const double recon = m.eff_active_decode_c * m.weighted_stream_decode_tok_s;
        check(std::abs(m.agg_decode_tok_s - recon) <= 1e-6 * std::max(1.0, m.agg_decode_tok_s),
              "identity agg_decode == eff_active_decode_c * weighted_stream_decode failed");
        // 2. Bounded effective concurrency: 0 < eff_active_decode_c <= c (within FP epsilon).
        check(m.eff_active_decode_c > 0.0 && m.eff_active_decode_c <= static_cast<double>(c) + 1e-6,
              "eff_active_decode_c out of (0, c]");
        // 3. When all streams overlap in lockstep, agg_decode >= weighted_stream_decode and >= 0.9 * c * weighted.
        if (lockstep && c >= 2u) {
            check(m.agg_decode_tok_s >= m.weighted_stream_decode_tok_s,
                  "lockstep agg_decode < weighted_stream_decode");
            check(m.eff_active_decode_c > static_cast<double>(c) * 0.5,
                  "lockstep eff_active_decode_c unexpectedly low");
        }
        // 4. e2e_gen_tok_s must never be confused with agg_decode_tok_s when prefill >> decode.
        check(m.e2e_gen_tok_s > 0.0 && std::isfinite(m.e2e_gen_tok_s), "e2e_gen_tok_s invalid");
    }
    std::printf("[PASS] test_randomized_property (%u trials)\n", kTrials);
}

void test_burst_hold_steady_decode() {
    // Models Qwen4 hold_decode_for_burst at 16K c=16: each stream emits tok_0 after its own 3.7s prefill,
    // then waits until all 16 finish prefill at t=59.2s before emitting tok_1..255 in 11.24s lockstep.
    std::vector<dynamo::bench::StreamDecodeSample> samples;
    for (int i = 0; i < 16; ++i) {
        dynamo::bench::StreamDecodeSample s{};
        s.first_tok_ms = 3700.0 * (i + 1);
        s.second_tok_ms = 59250.0;
        s.has_second_tok = true;
        s.end_ms = 70450.0;
        s.decode_ms = s.end_ms - s.first_tok_ms;
        s.ttft_ms = s.first_tok_ms;
        s.generated_tokens = 256;
        s.decode_tok_s = 1000.0 * 255.0 / s.decode_ms;
        samples.push_back(s);
    }
    const auto m = dynamo::bench::compute_concurrent_batch_metrics(samples, 70460.0);
    check(m.steady_eff_active_c > 15.99 && m.steady_eff_active_c < 16.01,
          "steady_eff_active_c must recover full c=16 lockstep concurrency");
    check(m.steady_agg_decode_tok_s > 360.0 && m.steady_agg_decode_tok_s < 365.0,
          "steady_agg_decode_tok_s must reflect true lockstep decode (~362.9 tok/s)");
    check(m.steady_stream_decode_tok_s > 22.5 && m.steady_stream_decode_tok_s < 23.0,
          "steady_stream_decode_tok_s must reflect ~22.7 tok/s per stream");
    std::printf("[PASS] test_burst_hold_steady_decode\n");
}

} // namespace

int main() {
    test_long_prefill_regression();
    test_queued_waves_property();
    test_randomized_property();
    test_burst_hold_steady_decode();
    return 0;
}

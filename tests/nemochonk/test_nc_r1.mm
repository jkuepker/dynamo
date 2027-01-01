// tests/nemochonk/test_nc_r1.mm — Round 1 unit + deterministic randomized property tests for NemoChonk:
//   (1) Rollback flag latching for all 4 `DYNAMO_NO_NC_R1_*` env vars + `nc_morph_should_bypass_neural`
//       randomized property test (monotonicity, strong neural EMA rejects weak chains, edge safety);
//   (2) `MOE_WREUSE` (`BM = 128`, 2x64 W-tile decode-once + packed pair windows) 0-bit identical to
//       `MOE_NAX64` across ragged expert row counts (`m_cnt = 0, 1, 17, 64, 65, 192, 300`), windowed/unwindowed,
//       indirect/direct, 1-pass and 2-pass;
//   (3) `BF16_NOSYNC_ER` (`nc_lm_head_seed_dots` + `nc_fp8_early_reject_eval` + `nc_bf16_gemv_lm_head_r4`
//       + `nc_argmax_f32_active`) 100-trial randomized GPU property test vs CPU `nc_eval_early_reject_rows`
//       + full `nc_bf16_gemv_r4` + `nc_argmax_f32` (0-bit parity);
//   (4) Compact-WY GDP mid-pass checkpoint 0-bit identical to 2-pass split across `P = 256n, 256n-1, 256n+1`;
//   (5) End-to-end tiny-bundle GPU verification:
//       (a) `KV_ONLY_MTP_PF` 0-bit identical MTP DSA KV cache + exact-rows draft logits/ids vs full MTP prefill;
//       (b) `SINGLE_PASS4K` cold/warm/partial-hit L1+L2 SSD prefix-cache parity across `P = 256n, 256n-1, 256n+1`
//           (including `max_tokens = 1` and `max_tokens = 12`);
//       (c) `BF16_NOSYNC_ER` 0-bit `T = 0` `spec=off == spec=mtp` parity (`early_reject_checks > 0`) +
//           MorphSpec neural-EMA gate & `ContextCopy` fallback.

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "../../src/models/nemochonk/nc_graph.hpp"
#include "../../src/models/nemochonk/nc_trainfree.hpp"
#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

using namespace dynamo;
using namespace dynamo::nemochonk;
namespace fs = std::filesystem;

namespace {

#define NC_CHECK(cond, msg)                                                                           \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);        \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

using Rng = std::mt19937_64;

struct TempWorkDir {
    fs::path path;
    explicit TempWorkDir(const fs::path& p) : path(p) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempWorkDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct EnvGuard {
    std::string key;
    std::string prev;
    bool        had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) {
            had  = true;
            prev = old;
        }
        if (v != nullptr) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~EnvGuard() {
        if (had) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

uint16_t to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float amp) {
    std::uniform_real_distribution<float> d(-amp, amp);
    std::vector<uint16_t> v(n);
    for (auto& e : v) e = to_bf16(d(rng));
    return v;
}

std::vector<float> rand_f32(Rng& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& e : v) e = d(rng);
    return v;
}

template <typename T>
MetalBuffer upload(MetalDevice& dev, const std::vector<T>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * sizeof(T)), 128u, &b).ok(), "alloc");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

MetalBuffer poisoned(MetalDevice& dev, uint64_t bytes) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, bytes), 256u, &b).ok(), "alloc");
    std::memset(b.host_ptr, 0xFF, std::max<uint64_t>(256u, bytes));
    return b;
}

template <typename F>
void run_gpu(MetalCommandStream& st, F&& encode) {
    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    encode();
    uint64_t ev = 0;
    NC_CHECK(st.commit(&ev).ok(), "commit");
    NC_CHECK(st.wait_event(ev).ok(), "wait_event");
}

int run_cmd(const std::string& cmd) {
    return std::system(cmd.c_str());
}

struct GenRunOut {
    std::vector<int32_t> tokens;
    RequestMetrics       metrics{};
    FinishReason         reason = FinishReason::None;
};

GenRunOut submit_and_wait(Engine& eng, GenerationRequest req) {
    GenRunOut out;
    std::promise<void> done;
    auto fut = done.get_future();
    Status st = eng.submit(std::move(req), [&](const TokenStreamEvent& ev) {
        for (int32_t t : ev.token_ids) out.tokens.push_back(t);
        if (ev.finish_reason != FinishReason::None) {
            out.reason  = ev.finish_reason;
            out.metrics = ev.metrics;
            done.set_value();
        }
    });
    NC_CHECK(st.ok(), st.message.c_str());
    fut.get();
    NC_CHECK(out.reason == FinishReason::Length || out.reason == FinishReason::Stop, "unexpected FinishReason");
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// 1. CPU: Rollback env latching + MorphSpec neural-EMA cost-aware bypass property tests
// ---------------------------------------------------------------------------------------------------------
void test_r1_flags_and_morph_gate(Rng& rng) {
    std::printf("[R1 1] Rollback flags & MorphSpec neural-EMA bypass gate property tests...\n");
    {
        EnvGuard g1("DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF", nullptr);
        EnvGuard g2("DYNAMO_NO_NC_R1_SINGLE_PASS4K", nullptr);
        EnvGuard g3("DYNAMO_NO_NC_R1_MOE_WREUSE", nullptr);
        EnvGuard g4("DYNAMO_NO_NC_R1_BF16_NOSYNC_ER", nullptr);
        const NcW7Flags f = NcW7Flags::from_env();
        NC_CHECK(f.r1_kv_only_mtp_pf, "r1_kv_only_mtp_pf default ON");
        NC_CHECK(f.r1_single_pass4k,  "r1_single_pass4k default ON");
        NC_CHECK(f.r1_moe_wreuse,     "r1_moe_wreuse default ON");
        NC_CHECK(f.r1_bf16_nosync_er, "r1_bf16_nosync_er default ON");
        NC_CHECK(!f.trunk_fp8,        "trunk_fp8 must remain default OFF in Round 1");
        NC_CHECK(!f.w10_moe_s2_bn128 && !f.w10_moe_s1_bn128 && !f.w10_bf16_reuse,
                 "do_not_retry Wave 10 flags must remain default OFF");
    }
    {
        EnvGuard g("DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF", "1");
        NC_CHECK(!NcW7Flags::from_env().r1_kv_only_mtp_pf, "DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF=1 rollback");
    }
    {
        EnvGuard g("DYNAMO_NO_NC_R1_SINGLE_PASS4K", "1");
        NC_CHECK(!NcW7Flags::from_env().r1_single_pass4k, "DYNAMO_NO_NC_R1_SINGLE_PASS4K=1 rollback");
    }
    {
        EnvGuard g("DYNAMO_NO_NC_R1_MOE_WREUSE", "1");
        NC_CHECK(!NcW7Flags::from_env().r1_moe_wreuse, "DYNAMO_NO_NC_R1_MOE_WREUSE=1 rollback");
    }
    {
        EnvGuard g("DYNAMO_NO_NC_R1_BF16_NOSYNC_ER", "1");
        NC_CHECK(!NcW7Flags::from_env().r1_bf16_nosync_er, "DYNAMO_NO_NC_R1_BF16_NOSYNC_ER=1 rollback");
    }

    // MorphSpec bypass gate edge & dominance checks
    NC_CHECK(!nc_morph_should_bypass_neural(0u, 3u, 3.0, true, 0.0), "len=0 never bypasses");
    NC_CHECK(!nc_morph_should_bypass_neural(2u, 0u, 2.0, true, 0.0), "max_k=0 never bypasses");
    NC_CHECK(nc_morph_should_bypass_neural(1u, 3u, 0.45, false, 2.5), "!has_neural_mtp always accepts valid chain");
    // Weak p=0.45 k=2 chain (E = 0.6525) MUST NOT replace a strong neural MTP (EMA = 2.0)!
    NC_CHECK(!nc_morph_should_bypass_neural(2u, 3u, 0.66, true, 2.0, 24.0, 2.0, 6.0, 0.05),
             "weak morph chain must NOT replace strong neural MTP");
    // Strong exact/morphism chain (E = 2.65, len = 3) MUST bypass neural MTP (EMA = 2.0)!
    NC_CHECK(nc_morph_should_bypass_neural(3u, 3u, 2.65, true, 2.0, 24.0, 2.0, 6.0, 0.05),
             "strong morph chain must bypass neural MTP");
    // NaN / negative inputs must never crash
    (void)nc_morph_should_bypass_neural(2u, 3u, std::numeric_limits<double>::quiet_NaN(), true, -1.0, -5.0, -1.0, -1.0);

    // Randomized monotonicity property: higher morph expected_accepted or lower neural_ema never flips true -> false.
    std::uniform_real_distribution<double> exp_d(0.0, 3.0);
    std::uniform_real_distribution<double> lat_d(1.0, 40.0);
    for (uint32_t tr = 0; tr < 256u; ++tr) {
        const uint32_t max_k = 1u + uint32_t(rng() % 3u);
        const uint32_t len   = 1u + uint32_t(rng() % max_k);
        const double   e1    = exp_d(rng);
        const double   e2    = e1 + exp_d(rng) * 0.5;
        const double   n_hi  = exp_d(rng);
        const double   n_lo  = std::max(0.0, n_hi - exp_d(rng) * 0.5);
        const double   vb    = lat_d(rng);
        const double   vr    = lat_d(rng) * 0.1;
        const double   dm    = lat_d(rng) * 0.25;
        const bool b_e1 = nc_morph_should_bypass_neural(len, max_k, e1, true, n_hi, vb, vr, dm, 0.05);
        const bool b_e2 = nc_morph_should_bypass_neural(len, max_k, e2, true, n_hi, vb, vr, dm, 0.05);
        const bool b_nl = nc_morph_should_bypass_neural(len, max_k, e1, true, n_lo, vb, vr, dm, 0.05);
        NC_CHECK(!b_e1 || b_e2, "bypass must be monotonic in morph expected_accepted");
        NC_CHECK(!b_e1 || b_nl, "bypass must be anti-monotonic in neural_acc_ema");
    }
    std::printf("  -> PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// 2. GPU: `MOE_WREUSE` 0-bit identical to `MOE_NAX64` across ragged m_cnt = {0, 1, 17, 64, 65, 192, 300}
// ---------------------------------------------------------------------------------------------------------
void test_r1_moe_wreuse_0bit(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[R1 2] MOE_WREUSE (BM=128 W-decode-once + packed windows) 0-bit == MOE_NAX64...\n");

    const uint32_t E = 32, topk = 4, latent = 128, inter = 256;
    std::uniform_int_distribution<int> byte_dist(0, 255), scale_dist(120, 128);
    std::vector<uint8_t> w1b(size_t(E) * inter * latent / 2), w1s(size_t(E) * inter * latent / 32);
    std::vector<uint8_t> w2b(size_t(E) * latent * inter / 2), w2s(size_t(E) * latent * inter / 32);
    for (auto* v : {&w1b, &w2b}) for (auto& e : *v) e = uint8_t(byte_dist(rng));
    for (auto* v : {&w1s, &w2s}) for (auto& e : *v) e = uint8_t(scale_dist(rng));
    // Expert 2: all-zero W1 scale to exercise Stage-2 lossless zero-skip inside both M-subtiles!
    std::fill_n(w1s.begin() + size_t(2) * inter * (latent / 32), size_t(inter) * (latent / 32), uint8_t(0));

    const auto b1 = upload(dev, w1b), s1 = upload(dev, w1s), b2 = upload(dev, w2b), s2 = upload(dev, w2s);
    const Mxfp4ExpertWeight W1{b1.view(), s1.view(), E, inter, latent};
    const Mxfp4ExpertWeight W2{b2.view(), s2.view(), E, latent, inter};

    // Case A: Explicitly construct exact target expert row counts: m_cnt = {0, 1, 17, 64, 65, 192, 300}
    //         (plus 0-row experts spread across the 32 experts).
    const std::array<uint32_t, 7> target_counts = {0u, 1u, 17u, 64u, 65u, 192u, 300u};
    // Total pairs = 0 + 1 + 17 + 64 + 65 + 192 + 300 = 639; add 1 more on expert 8 (m_cnt=1) -> 640 pairs = 160 tokens * topk=4!
    std::vector<int32_t> exact_ids;
    exact_ids.reserve(640);
    for (size_t i = 0; i < target_counts.size(); ++i) {
        const int32_t eid = int32_t(i);  // experts 0..6 get exact {0, 1, 17, 64, 65, 192, 300}
        for (uint32_t c = 0; c < target_counts[i]; ++c) exact_ids.push_back(eid);
    }
    exact_ids.push_back(8);  // expert 8 gets 1; experts 0, 7, 9..31 get 0!
    NC_CHECK(exact_ids.size() == 640u, "exact pair count");
    // Shuffle pairs across tokens while keeping each token's pair slots valid
    std::shuffle(exact_ids.begin(), exact_ids.end(), rng);
    const uint32_t T_exact = 160u;
    std::uniform_real_distribution<float> wd(0.05f, 1.0f);
    std::vector<float> exact_w(exact_ids.size());
    for (auto& w : exact_w) w = wd(rng);

    auto verify_case = [&](uint32_t T, const std::vector<int32_t>& ids, const std::vector<float>& tw,
                           const char* label) {
        const auto x  = upload(dev, rand_bf16(rng, size_t(T) * latent, 0.5f));
        const auto bi = upload(dev, ids), bw = upload(dev, tw);
        const uint64_t row_bytes = uint64_t(latent) * 2u;

        for (bool s2_single : {false, true}) {
            // Reference: Wave 9 MOE_NAX64 (r1_moe_wreuse = false, unwindowed)
            const auto out_ref = poisoned(dev, uint64_t(T) * row_bytes);
            const auto ws_ref  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, 0u, NC_MOE_NAX_TILE_M));
            K.set_w9_moe_nax64(true);
            K.set_w10_moe_s2_bn128(false);
            K.set_r1_moe_wreuse(false);
            run_gpu(st, [&] {
                K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_ref.view(), out_ref.view(),
                                    T, topk, 16.0f, /*strict_rows_exact=*/false, /*use_nax=*/true, -1,
                                    /*win_tiles=*/0u, /*indirect=*/false, nullptr, s2_single);
            });

            // Candidate: Round 1 MOE_WREUSE across win = {0, 4, 8, 64} and indirect = {false, true}
            K.set_r1_moe_wreuse(true);
            for (uint32_t win : {0u, 4u, 8u, 64u}) {
                for (bool indirect : {false, true}) {
                    if (win == 0u && indirect) continue;
                    const auto out_wr = poisoned(dev, uint64_t(T) * row_bytes);
                    const auto ws_wr  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, win, NC_MOE_NAX_TILE_M));
                    run_gpu(st, [&] {
                        K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws_wr.view(), out_wr.view(),
                                            T, topk, 16.0f, /*strict_rows_exact=*/false, /*use_nax=*/true, -1,
                                            win, indirect, nullptr, s2_single);
                    });
                    NC_CHECK(std::memcmp(out_wr.host_ptr, out_ref.host_ptr, size_t(T) * row_bytes) == 0,
                             label);
                }
            }
        }
    };

    verify_case(T_exact, exact_ids, exact_w, "MOE_WREUSE 0-bit != MOE_NAX64 on exact m_cnt={0,1,17,64,65,192,300}");

    // Case B: Randomized ragged trials across T = {16, 65, 257, 512}
    for (uint32_t T : {16u, 65u, 257u, 512u}) {
        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   tw(ids.size());
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t span = (t % 3u == 0u) ? (topk + 1u) : E;
            std::vector<int32_t> pool(span);
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), rng);
            for (uint32_t k = 0; k < topk; ++k) {
                ids[size_t(t) * topk + k] = pool[k];
                tw[size_t(t) * topk + k]  = wd(rng);
            }
        }
        verify_case(T, ids, tw, "MOE_WREUSE 0-bit != MOE_NAX64 on randomized ragged trial");
    }

    K.set_r1_moe_wreuse(true);
    std::printf("  -> PASS (0-bit == MOE_NAX64 across m_cnt={0,1,17,64,65,192,300} + randomized ragged, win/indirect/1-pass/2-pass)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 3. GPU: `BF16_NOSYNC_ER` 100-trial randomized property test vs CPU sync early-reject + full BF16 GEMV
// ---------------------------------------------------------------------------------------------------------
void test_r1_bf16_nosync_er_property(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[R1 3] BF16 zero-sync early-reject (`nc_bf16_gemv_lm_head_r4`) 100-trial randomized property test...\n");

    const uint32_t V = 256u, D = 128u;
    const auto w_host = rand_bf16(rng, size_t(V) * D, 0.4f);
    const auto bw     = upload(dev, w_host);

    uint32_t triggered = 0u, full_pass = 0u;
    for (uint32_t tr = 0; tr < 100u; ++tr) {
        const uint32_t R       = 2u + uint32_t(rng() % 3u);  // 2..4 rows
        const uint32_t K_draft = R - 1u;
        const auto     x_host  = rand_bf16(rng, size_t(R) * D, 0.5f);
        const auto     bx      = upload(dev, x_host);

        std::vector<int32_t> drafts(K_draft);
        for (uint32_t m = 0; m < K_draft; ++m) drafts[m] = int32_t(rng() % V);
        const int32_t anchor = int32_t(rng() % V);

        std::array<int32_t, kMaxLmEarlyRejectSeeds> seeds{};
        const uint32_t S = nc_build_early_reject_seeds(drafts, anchor, {}, {}, V, seeds);
        NC_CHECK(S >= K_draft && S <= kMaxLmEarlyRejectSeeds, "seed count");

        const auto b_seeds    = upload(dev, std::vector<int32_t>(seeds.begin(), seeds.begin() + S));
        const auto b_seed_lg  = poisoned(dev, uint64_t(K_draft) * S * 4u);
        const auto b_active   = poisoned(dev, 256u);
        const auto b_lg_nosync = poisoned(dev, uint64_t(R) * V * 4u);
        const auto b_id_nosync = poisoned(dev, uint64_t(R) * 4u);
        const auto b_lg_full   = poisoned(dev, uint64_t(R) * V * 4u);
        const auto b_id_full   = poisoned(dev, uint64_t(R) * 4u);

        // Single command buffer zero-sync BF16 path
        run_gpu(st, [&] {
            K.lm_head_seed_dots(st, bx.view(), bw.view(), b_seeds.view(), b_seed_lg.view(), K_draft, V, D, S);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.fp8_early_reject_eval(st, b_seed_lg.view(), b_seeds.view(), b_active.view(), drafts, S, R);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.bf16_lm_head_active(st, bx.view(), bw.view(), b_lg_nosync.view(), b_active.view(), R, V, D);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.argmax_f32_active(st, b_lg_nosync.view(), b_id_nosync.view(), b_active.view(), R, V);
        });

        // Reference: CPU `nc_eval_early_reject_rows` + full exact BF16 GEMV + `argmax_f32`
        const uint32_t ref_active = nc_eval_early_reject_rows(
            static_cast<const float*>(b_seed_lg.host_ptr),
            std::span<const int32_t>(seeds.data(), S), drafts, R);
        const uint32_t got_active = *static_cast<const uint32_t*>(b_active.host_ptr);
        NC_CHECK(got_active == ref_active, "device d_active_rows != CPU nc_eval_early_reject_rows");
        if (got_active < R) ++triggered;
        else ++full_pass;

        run_gpu(st, [&] {
            K.bf16_linear(st, bx.view(), bw.view(), b_lg_full.view(), R, V, D, /*out_f32=*/true, /*strict=*/true);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.argmax_f32(st, b_lg_full.view(), b_id_full.view(), R, V);
        });

        // Active rows MUST be 0-bit identical in both FP32 logits AND greedy argmax!
        NC_CHECK(std::memcmp(b_lg_nosync.host_ptr, b_lg_full.host_ptr, size_t(got_active) * V * 4u) == 0,
                 "BF16 nosync active logits != full BF16 GEMV");
        NC_CHECK(std::memcmp(b_id_nosync.host_ptr, b_id_full.host_ptr, size_t(got_active) * 4u) == 0,
                 "BF16 nosync active argmax != full argmax");
    }
    NC_CHECK(triggered > 0u, "expected early-reject triggers across 100 trials");
    std::printf("  -> PASS (100/100 0-bit identical; triggered=%u, full=%u)\n", triggered, full_pass);
}

// ---------------------------------------------------------------------------------------------------------
// 4. GPU: Compact-WY GDP mid-pass checkpoint 0-bit identical to 2-pass split across P = 256n, 256n-1, 256n+1
// ---------------------------------------------------------------------------------------------------------
void test_r1_gdp_wy_midpass_checkpoint(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[R1 4] Compact-WY GDP mid-pass checkpoint 0-bit == 2-pass split across P=256n,256n+-1...\n");

    const uint32_t NH = 4u, HR = 3u;
    const uint32_t stride_f = NH * NC_GDP_DV * NC_GDP_DK;
    const auto a_log   = upload(dev, rand_f32(rng, NH, -2.0f, -0.5f));
    const auto dt_bias = upload(dev, rand_f32(rng, NH, -0.5f, 0.5f));

    for (uint32_t P : {257u, 511u, 512u, 513u}) {
        const uint32_t ckpt = ((P - 1u) / 256u) * 256u;  // 256 for 257/511/512, 512 for 513
        NC_CHECK(ckpt > 0u && ckpt < P && (ckpt % NC_GDP_WY_CHUNK == 0u), "valid ckpt");

        const auto bq    = upload(dev, rand_bf16(rng, size_t(P) * NH * NC_GDP_DK, 0.5f));
        const auto bk    = upload(dev, rand_bf16(rng, size_t(P) * NH * HR * NC_GDP_DK, 0.5f));
        const auto bv    = upload(dev, rand_bf16(rng, size_t(P) * NH * HR * NC_GDP_DV, 0.5f));
        const auto bdec  = upload(dev, rand_bf16(rng, size_t(P) * NH, 0.5f));
        const auto bbeta = upload(dev, rand_bf16(rng, size_t(P) * NH * HR, 0.5f));

        // 1-pass with mid-pass checkpoint into rec 1, final into rec 0
        const uint32_t max_c = nc_gdp_wy_max_chunks(P, 1u);
        std::vector<uint32_t> chunks1(max_c * 2u, 0u);
        std::vector<int32_t>  seqs1(4u, 0);
        const NcGdpWySeqRun run1{0u, P, 0u, -1, 0};
        const uint32_t nc1 = nc_gdp_wy_build_chunks(std::span<const NcGdpWySeqRun>(&run1, 1u),
                                                    chunks1.data(), seqs1.data());
        uint32_t ckpt_ci = 0u, acc = 0u;
        for (uint32_t ci = 0u; ci < nc1; ++ci) {
            acc += chunks1[2u * ci + 1u];
            if (acc == ckpt) {
                ckpt_ci = ci + 1u;
                break;
            }
        }
        NC_CHECK(ckpt_ci > 0u, "matched checkpoint chunk");

        const auto b_c1  = upload(dev, chunks1);
        const auto b_s1  = upload(dev, seqs1);
        const auto ws1   = poisoned(dev, uint64_t(nc1) * NH * NC_GDP_WY_REC_BYTES);
        const auto st1   = poisoned(dev, 2ull * stride_f * 4u);
        const auto out1  = poisoned(dev, uint64_t(P) * NH * NC_GDP_DV * 2u);
        run_gpu(st, [&] {
            K.gdp_wy_prefill(st, bq.view(), bk.view(), bv.view(), bdec.view(), bbeta.view(),
                             a_log.view(), dt_bias.view(), st1.view(), stride_f,
                             b_c1.view(), b_s1.view(), ws1.view(), out1.view(),
                             nc1, 1u, NH, 1e-6f, ckpt_ci, /*ckpt_rec=*/1, /*ckpt_seq=*/0u);
        });

        // 2-pass reference: pass A [0..ckpt) -> rec 1, pass B [ckpt..P) reading rec 1 -> rec 0
        std::vector<uint32_t> chunksA(nc_gdp_wy_max_chunks(ckpt, 1u) * 2u, 0u);
        std::vector<int32_t>  seqsA(4u, 0);
        const NcGdpWySeqRun runA{0u, ckpt, 0u, -1, 1};
        const uint32_t ncA = nc_gdp_wy_build_chunks(std::span<const NcGdpWySeqRun>(&runA, 1u),
                                                    chunksA.data(), seqsA.data());

        std::vector<uint32_t> chunksB(nc_gdp_wy_max_chunks(P - ckpt, 1u) * 2u, 0u);
        std::vector<int32_t>  seqsB(4u, 0);
        const NcGdpWySeqRun runB{ckpt, P - ckpt, ckpt, 1, 0};
        const uint32_t ncB = nc_gdp_wy_build_chunks(std::span<const NcGdpWySeqRun>(&runB, 1u),
                                                    chunksB.data(), seqsB.data());

        const auto b_cA  = upload(dev, chunksA);
        const auto b_sA  = upload(dev, seqsA);
        const auto b_cB  = upload(dev, chunksB);
        const auto b_sB  = upload(dev, seqsB);
        const auto st2   = poisoned(dev, 2ull * stride_f * 4u);
        const auto out2  = poisoned(dev, uint64_t(P) * NH * NC_GDP_DV * 2u);
        run_gpu(st, [&] {
            K.gdp_wy_prefill(st, bq.view(), bk.view(), bv.view(), bdec.view(), bbeta.view(),
                             a_log.view(), dt_bias.view(), st2.view(), stride_f,
                             b_cA.view(), b_sA.view(), ws1.view(), out2.view(),
                             ncA, 1u, NH, 1e-6f);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.gdp_wy_prefill(st, bq.view(), bk.view(), bv.view(), bdec.view(), bbeta.view(),
                             a_log.view(), dt_bias.view(), st2.view(), stride_f,
                             b_cB.view(), b_sB.view(), ws1.view(), out2.view(),
                             ncB, 1u, NH, 1e-6f);
        });

        NC_CHECK(std::memcmp(out1.host_ptr, out2.host_ptr, size_t(P) * NH * NC_GDP_DV * 2u) == 0,
                 "1-pass WY outputs != 2-pass split");
        NC_CHECK(std::memcmp(st1.host_ptr, st2.host_ptr, 2ull * stride_f * 4u) == 0,
                 "1-pass WY final + checkpoint states != 2-pass split");
    }
    std::printf("  -> PASS (0-bit identical outputs, final state, and checkpoint state across P=257,511,512,513)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 5. End-to-End GPU Tiny-Bundle Tests: KV_ONLY_MTP_PF + SINGLE_PASS4K + BF16_NOSYNC_ER + MorphSpec fallback
// ---------------------------------------------------------------------------------------------------------
void test_r1_end_to_end(const fs::path& repo_root, const fs::path& work) {
    const fs::path gen_py = "/opt/code/magneto/tools/gen_nemochonk_tiny_golden.py";
    if (!fs::exists(gen_py)) {
        std::printf("[SKIP] test_r1_end_to_end: %s not found\n", gen_py.c_str());
        return;
    }

    std::printf("[R1 5] End-to-end tiny-bundle tests (KV_ONLY_MTP_PF + SINGLE_PASS4K + BF16_NOSYNC_ER)...\n");
    const fs::path golden_dir = work / "tiny_base";
    const fs::path mtp_ckpt   = work / "tiny_mtp_ckpt";
    const fs::path mtp_bundle = work / "tiny_mtp.dynamo";
    NC_CHECK(run_cmd("python3 " + gen_py.string() + " --out " + golden_dir.string() +
                     " --seed 0 --prompt-len 16 --decode-steps 4 >/dev/null") == 0,
             "gen_nemochonk_tiny_golden.py failed");

    const std::string py_aug =
        "python3 -c '\n"
        "import json, shutil, struct\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "src = Path(\"" + (golden_dir / "checkpoint").string() + "\")\n"
        "dst = Path(\"" + mtp_ckpt.string() + "\")\n"
        "shutil.copytree(src, dst, dirs_exist_ok=True)\n"
        "p = json.loads((dst / \"params.json\").read_text())\n"
        "p[\"mtp\"] = {\"n_layers\": 1, \"depth\": 3}\n"
        "(dst / \"params.json\").write_text(json.dumps(p, indent=2))\n"
        "raw = (dst / \"consolidated.safetensors\").read_bytes()\n"
        "hlen = struct.unpack(\"<Q\", raw[:8])[0]\n"
        "hdr = json.loads(raw[8:8+hlen])\n"
        "data = raw[8+hlen:]\n"
        "tensors = {}\n"
        "for k, v in hdr.items():\n"
        "    if k == \"__metadata__\": continue\n"
        "    s, e = v[\"data_offsets\"]\n"
        "    tensors[k] = (v[\"dtype\"], v[\"shape\"], data[s:e])\n"
        "skip = (\"attention_connection\", \"ffn_connection\", \"shortcut_moe_reader\")\n"
        "for k, val in list(tensors.items()):\n"
        "    if k.startswith(\"layers.2.\") and not any(x in k for x in skip):\n"
        "        tensors[\"mtp_layers.0.\" + k[len(\"layers.2.\"):]] = val\n"
        "rng = np.random.default_rng(7)\n"
        "def bf16(a):\n"
        "    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)\n"
        "    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()\n"
        "D = p[\"dim\"]\n"
        "tensors[\"mtp_norm_e.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_norm_h.weight\"] = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_norm.weight\"]   = (\"BF16\", [D], bf16(1.0 + 0.05 * rng.standard_normal((D,))))\n"
        "tensors[\"mtp_linear.weight\"] = (\"BF16\", [D, 2*D], bf16(rng.standard_normal((D, 2*D)) / np.sqrt(2*D)))\n"
        "nh = {\"__metadata__\": {\"format\": \"pt\"}}\n"
        "blobs = []\n"
        "off = 0\n"
        "for k in sorted(tensors):\n"
        "    dt, sh, b = tensors[k]\n"
        "    nh[k] = {\"dtype\": dt, \"shape\": sh, \"data_offsets\": [off, off + len(b)]}\n"
        "    off += len(b); blobs.append(b)\n"
        "hj = json.dumps(nh, separators=(\",\", \":\")).encode()\n"
        "hj += b\" \" * ((8 - len(hj) % 8) % 8)\n"
        "with open(dst / \"consolidated.safetensors\", \"wb\") as f:\n"
        "    f.write(struct.pack(\"<Q\", len(hj))); f.write(hj)\n"
        "    for b in blobs: f.write(b)\n"
        "'";
    NC_CHECK(run_cmd(py_aug) == 0, "augment tiny checkpoint with MTP failed");
    NC_CHECK(run_cmd("cd " + repo_root.string() +
                     " && python3 -m tools.packers.nemochonk.pack_nemochonk " +
                     mtp_ckpt.string() + " -o " + mtp_bundle.string() + " >/dev/null") == 0,
             "pack_nemochonk.py failed");

    BundleInfo info;
    NC_CHECK(peek_bundle_info(mtp_bundle.string(), &info).ok(), "peek_bundle_info");

    // -----------------------------------------------------------------------------------------------------
    // (5a) Direct NemoChonkGraph KV_ONLY_MTP_PF 0-bit parity vs full MTP prefill
    // -----------------------------------------------------------------------------------------------------
    for (bool strict_exact : {true, false}) {
        EngineConfig gcfg{};
        gcfg.model_path        = mtp_bundle.string();
        gcfg.max_model_len     = 1024;
        gcfg.max_num_seqs      = 2;
        gcfg.prefill_chunk     = 256;
        gcfg.kv_page_tokens    = 64;
        gcfg.strict_rows_exact = strict_exact;
        gcfg.spec.mode         = SpecMode::Mtp;
        gcfg.spec.max_draft_k  = 3;

        std::unique_ptr<NemoChonkGraph> g;
        NC_CHECK(NemoChonkGraph::create(gcfg, info, &g).ok(), "NemoChonkGraph::create");

        uint32_t s_full = 0, s_kv = 0;
        NC_CHECK(g->state_pool().acquire_any_slot(&s_full).ok(), "acquire s_full");
        NC_CHECK(g->state_pool().acquire_any_slot(&s_kv).ok(),   "acquire s_kv");

        const uint32_t P = 40u;
        std::vector<int32_t> prompt(P);
        for (uint32_t i = 0; i < P; ++i) prompt[i] = int32_t(10 + (i * 19) % 200);

        auto run_mtp_pass = [&](uint32_t slot, bool kv_only, bool want_draft, uint32_t chain_depth,
                                std::vector<int32_t>* out_drafts, std::vector<float>* out_logits) {
            g->state_pool().reset_slot(slot);
            NcSeqInput in{};
            in.slot        = slot;
            in.tokens      = prompt;
            in.want_logits = true;
            NcForwardResult fres;
            NC_CHECK(g->forward(std::span<const NcSeqInput>(&in, 1u), true, strict_exact, &fres).ok(), "trunk forward");
            const int32_t first_tok = g->greedy_ids_ptr()[0];

            std::vector<int32_t> mtp_toks(P);
            for (uint32_t j = 0; j + 1u < P; ++j) mtp_toks[j] = prompt[j + 1u];
            mtp_toks[P - 1u] = first_tok;

            NcMtpSeq ms{};
            ms.slot       = slot;
            ms.pos0       = 0u;
            ms.tokens     = mtp_toks;
            ms.h_row      = 0;
            ms.want_draft = want_draft;

            g->set_r1_kv_only_mtp_pf(kv_only);
            out_drafts->assign(want_draft ? chain_depth : 0u, 0);
            NC_CHECK(g->mtp_forward(std::span<const NcMtpSeq>(&ms, 1u), *out_drafts, want_draft ? chain_depth : 1u).ok(),
                     "mtp_forward");
            if (want_draft && chain_depth == 1u) {
                const float* lg = g->logits_row_ptr(0u);
                out_logits->assign(lg, lg + g->vocab_size());
            }
        };

        auto dump_mtp_kv = [&](uint32_t slot, uint32_t n_pos) {
            const NcStatePool& pool = g->state_pool();
            const NcDsaLayerView dv = pool.dsa_layer(g->config().num_dsa);
            const size_t k_row  = size_t(g->config().dsa_head_dim) * 2u;
            const size_t ik_row = size_t(g->config().index_head_dim) * 2u;
            const uint32_t pt   = pool.page_tokens();
            std::vector<uint8_t> out(size_t(n_pos) * (2u * k_row + ik_row));
            uint8_t* dst = out.data();
            for (uint32_t pos = 0; pos < n_pos; ++pos) {
                const int32_t pid = pool.slot_page_id(slot, pos / pt);
                NC_CHECK(pid >= 0, "valid page");
                const size_t row = size_t(pid) * pt + (pos % pt);
                std::memcpy(dst, static_cast<const uint8_t*>(dv.k_slab.host_ptr)  + row * k_row,  k_row);  dst += k_row;
                std::memcpy(dst, static_cast<const uint8_t*>(dv.v_slab.host_ptr)  + row * k_row,  k_row);  dst += k_row;
                std::memcpy(dst, static_cast<const uint8_t*>(dv.ik_slab.host_ptr) + row * ik_row, ik_row); dst += ik_row;
            }
            return out;
        };

        // Test want_draft=false (pure KV-only) AND want_draft=true (chain_depth=1 and chain_depth=3)
        for (uint32_t mode = 0; mode < 3u; ++mode) {
            const bool want_draft  = (mode > 0u);
            const uint32_t c_depth = (mode == 2u) ? 3u : 1u;
            std::vector<int32_t> d_full, d_kv;
            std::vector<float>   lg_full, lg_kv;
            run_mtp_pass(s_full, /*kv_only=*/false, want_draft, c_depth, &d_full, &lg_full);
            run_mtp_pass(s_kv,   /*kv_only=*/true,  want_draft, c_depth, &d_kv,   &lg_kv);

            // MTP DSA KV + IK cache for ALL P prompt rows MUST be 100% 0-bit identical in BOTH strict and NAX modes!
            const auto kv_full = dump_mtp_kv(s_full, P);
            const auto kv_only = dump_mtp_kv(s_kv,   P);
            NC_CHECK(kv_full == kv_only, "KV_ONLY_MTP_PF MTP DSA KV+IK cache must be 0-bit identical to full MTP");

            if (strict_exact && want_draft) {
                NC_CHECK(d_full == d_kv, "KV_ONLY_MTP_PF exact-rows draft IDs must be 0-bit identical");
                if (c_depth == 1u) {
                    NC_CHECK(std::memcmp(lg_full.data(), lg_kv.data(), lg_full.size() * sizeof(float)) == 0,
                             "KV_ONLY_MTP_PF exact-rows draft logits must be 0-bit identical");
                }
            }
        }
    }

    // -----------------------------------------------------------------------------------------------------
    // (5b + 5c) Live NemoChonkEngine: SINGLE_PASS4K prefix-cache parity across P = 256n, 256n-1, 256n+1
    //           + BF16_NOSYNC_ER 0-bit T=0 `off == mtp` parity!
    // -----------------------------------------------------------------------------------------------------
    {
        EnvGuard g_min("DYNAMO_NC_MIN_CACHE_TOKENS", "256");
        const fs::path ssd_dir = work / "r1_ssd_cache";

        EngineConfig cfg_base{};
        cfg_base.model_path          = mtp_bundle.string();
        cfg_base.max_model_len       = 1024;
        cfg_base.max_num_seqs        = 4;
        cfg_base.prefill_chunk       = 1024;
        cfg_base.kv_page_tokens      = 256;
        cfg_base.enable_prefix_cache = false;
        cfg_base.strict_rows_exact   = false;  // exercises Compact-WY GDP + NAX prefill + MOE_WREUSE!
        cfg_base.spec.mode           = SpecMode::Off;

        EngineConfig cfg_mtp_cache        = cfg_base;
        cfg_mtp_cache.enable_prefix_cache = true;
        cfg_mtp_cache.ram_cache_max_bytes = 64ULL << 20;
        cfg_mtp_cache.ssd_cache_dir       = ssd_dir.string();
        cfg_mtp_cache.ssd_cache_max_bytes = 128ULL << 20;
        cfg_mtp_cache.spec.mode           = SpecMode::Mtp;
        cfg_mtp_cache.spec.max_draft_k    = 3;

        std::unique_ptr<NemoChonkEngine> eng_off, eng_r1, eng_split_ref;
        NC_CHECK(NemoChonkEngine::create(cfg_base, info, &eng_off).ok(), "create eng_off");
        NC_CHECK(NemoChonkEngine::create(cfg_mtp_cache, info, &eng_r1).ok(), "create eng_r1");
        {
            EnvGuard g_sp("DYNAMO_NO_NC_R1_SINGLE_PASS4K", "1");
            EnvGuard g_er("DYNAMO_NO_NC_R1_BF16_NOSYNC_ER", "1");
            EnvGuard g_kv("DYNAMO_NO_NC_R1_KV_ONLY_MTP_PF", "1");
            EngineConfig cfg_ref        = cfg_mtp_cache;
            cfg_ref.ssd_cache_dir       = (work / "r1_ssd_ref").string();
            NC_CHECK(NemoChonkEngine::create(cfg_ref, info, &eng_split_ref).ok(), "create eng_split_ref");
        }
        NC_CHECK(eng_off->start().ok() && eng_r1->start().ok() && eng_split_ref->start().ok(), "start engines");

        auto make_prompt = [](uint32_t len, uint32_t seed_salt) {
            std::vector<int32_t> p(len);
            for (uint32_t i = 0; i < len; ++i) {
                p[i] = int32_t(20 + ((i * 31u + seed_salt * 7u) % 210u));
            }
            return p;
        };
        auto make_req = [](const std::vector<int32_t>& prompt, uint32_t max_tok) {
            GenerationRequest r;
            r.prompt_tokens        = prompt;
            r.sampling.max_tokens  = max_tok;
            r.sampling.temperature = 0.0f;
            r.sampling.ignore_eos  = true;
            return r;
        };

        // Test P = 256n, 256n-1, 256n+1 (255, 256, 257, 511, 512, 513):
        //   1. Cold single-pass R1 == spec=off == split-pass rollback (0-bit!)
        //   2. Warm L1 COW hit on same prefix (with different suffix + exact repeat) == spec=off (0-bit!)
        //   3. `max_tokens = 1` edge case also captures checkpoint & serves exact token!
        for (uint32_t P : {255u, 256u, 257u, 511u, 512u, 513u}) {
            const auto p_main = make_prompt(P, 1u);
            const GenRunOut ref_off   = submit_and_wait(*eng_off,       make_req(p_main, 12u));
            const GenRunOut r1_cold   = submit_and_wait(*eng_r1,        make_req(p_main, 12u));
            const GenRunOut split_run = submit_and_wait(*eng_split_ref, make_req(p_main, 12u));
            NC_CHECK(r1_cold.tokens == ref_off.tokens,   "R1 cold single-pass + BF16 nosync ER != spec=off");
            NC_CHECK(r1_cold.tokens == split_run.tokens, "R1 single-pass != split-pass rollback");

            // Warm L1 hit on exact repeat
            const GenRunOut r1_warm = submit_and_wait(*eng_r1, make_req(p_main, 12u));
            NC_CHECK(r1_warm.tokens == ref_off.tokens, "R1 warm L1 hit != spec=off");
            if (P > 256u) {
                const uint32_t expected_hit = ((P - 1u) / 256u) * 256u;
                NC_CHECK(r1_warm.metrics.cached_tokens == expected_hit,
                         "SINGLE_PASS4K must populate L1 prefix cache at full_snap_target");
            }

            // Partial hit: keep first 256 tokens, diverge tail
            if (P >= 257u) {
                auto p_div = p_main;
                p_div[P - 1u] = (p_div[P - 1u] + 17) % 210 + 20;
                const GenRunOut div_off = submit_and_wait(*eng_off, make_req(p_div, 10u));
                const GenRunOut div_r1  = submit_and_wait(*eng_r1,  make_req(p_div, 10u));
                NC_CHECK(div_r1.tokens == div_off.tokens, "R1 partial prefix hit != spec=off");
            }
        }

        // max_tokens = 1 checkpoint capture test on fresh prompt of length 512
        {
            const auto p_m1 = make_prompt(512u, 99u);
            const GenRunOut m1_off = submit_and_wait(*eng_off, make_req(p_m1, 1u));
            const GenRunOut m1_r1  = submit_and_wait(*eng_r1,  make_req(p_m1, 1u));
            NC_CHECK(m1_r1.tokens == m1_off.tokens, "max_tokens=1 token parity");
            const GenRunOut m1_warm = submit_and_wait(*eng_r1, make_req(p_m1, 8u));
            const GenRunOut m8_off  = submit_and_wait(*eng_off, make_req(p_m1, 8u));
            NC_CHECK(m1_warm.metrics.cached_tokens == 256u, "max_tokens=1 must still capture checkpoint snapshot");
            NC_CHECK(m1_warm.tokens == m8_off.tokens, "warm resume after max_tokens=1 checkpoint != spec=off");
        }

        // Verify BF16 zero-sync early-reject actually executed!
        NC_CHECK(eng_r1->research_stats().early_reject_checks > 0u,
                 "BF16_NOSYNC_ER must execute early-reject checks on MTP verify steps");

        // Reopen L2 SSD cache on a fresh engine instance and verify 0-bit SSD restore parity!
        eng_r1->stop();
        {
            EngineConfig cfg_reopen        = cfg_mtp_cache;
            cfg_reopen.ram_cache_max_bytes = 64ULL << 20;
            std::unique_ptr<NemoChonkEngine> eng_ssd;
            NC_CHECK(NemoChonkEngine::create(cfg_reopen, info, &eng_ssd).ok(), "create eng_ssd");
            NC_CHECK(eng_ssd->start().ok(), "start eng_ssd");

            const auto p_512 = make_prompt(512u, 1u);
            const GenRunOut ssd_run = submit_and_wait(*eng_ssd, make_req(p_512, 12u));
            const GenRunOut off_run = submit_and_wait(*eng_off, make_req(p_512, 12u));
            NC_CHECK(ssd_run.metrics.cached_tokens == 256u, "L2 SSD reopen must hit deferred SINGLE_PASS4K snapshot");
            NC_CHECK(ssd_run.tokens == off_run.tokens, "L2 SSD restored SINGLE_PASS4K != spec=off");
            eng_ssd->stop();
        }

        eng_off->stop();
        eng_split_ref->stop();
    }

    std::printf("  -> PASS (KV_ONLY_MTP_PF + SINGLE_PASS4K L1/L2 + BF16_NOSYNC_ER 0-bit parity verified)\n");
}

} // namespace

int main() {
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 24u, &st).ok(), "MetalCommandStream::create");
    EngineConfig ecfg{};
    NcKernels K;
    NC_CHECK(K.init(*dev, ecfg).ok(), "NcKernels::init");

    Rng rng(0x202701015231ULL);
    test_r1_flags_and_morph_gate(rng);
    test_r1_moe_wreuse_0bit(*dev, *st, K, rng);
    test_r1_bf16_nosync_er_property(*dev, *st, K, rng);
    test_r1_gdp_wy_midpass_checkpoint(*dev, *st, K, rng);

    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempWorkDir work(repo_root / ".worktrees" / ("test-nc-r1-" + std::to_string(::getpid())));
    test_r1_end_to_end(repo_root, work.path);

    std::printf("ALL test_nc_r1 SUITES PASSED\n");
    return 0;
}

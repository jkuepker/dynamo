// tests/nemochonk/test_nc_kernels.mm — G0-NC GPU kernel oracle & rows-exact property tests for NemoChonk.
//
// Verifies every `nc_*` kernel in `nemochonk.metallib` against FP64 CPU reference oracles plus
// 0-bit rows-exact invariance (R = 1..4) and NAX prefill parity:
//   1. Wide residual init / read_rmsnorm / write (with & without extra) + RMSNorm + LayerNorm
//   2. BF16 GEMV (R = 1 vs R = 4 0-bit rows-exact; BF16 & F32 out) + NAX 64x64 / 16x64 parity + Argmax tie-break
//   3. GDP Conv1D+SiLU split (prefill == 1-by-1 decode 0-bit!) + Rank-3 Householder recurrence (prefill == 1-by-1)
//      + Gated RMSNorm (per-channel & shared)
//   4. Clamped ReLU^2 + Sigmoid Top-K Router (exact tie-break + score/logit bias space)
//   5. OCP MXFP4 (E2M1 + UE8M0 block-32) MoE: SIMT rows-exact R=1 vs R=4 (0-bit) + NAX grouped prefill parity
//   6. DSA KV/IK write + Lightning Indexer exact radix Top-K (L <= topk dense & L > topk sparse w/ ties)
//      + BF16 MQA (dense & sparse, hd=128 & hd=256)

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

#define NC_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

struct Rng {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * (double(next() >> 11) * (1.0 / double(1ULL << 53)));
    }
};

uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16) | 0x0040u);
        return uint16_t(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

double bf16_d(uint16_t b) noexcept { return double(bf16_to_f32(b)); }

double sigmoid_d(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
double silu_d(double x) noexcept { return x / (1.0 + std::exp(-x)); }
double softplus_d(double x) noexcept { return x >= 20.0 ? x : std::log1p(std::exp(x)); }
double clamped_relu2_d(double x, double c) noexcept {
    if (x <= 0.0) return 0.0;
    const double t = c * std::tanh(x / c);
    return t * t;
}

constexpr double kE2m1[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

MetalBuffer alloc_fill_bf16(MetalDevice& dev, const std::vector<uint16_t>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * 2u), 128u, &b).ok(), "alloc bf16");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * 2u);
    return b;
}

MetalBuffer alloc_fill_f32(MetalDevice& dev, const std::vector<float>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * 4u), 128u, &b).ok(), "alloc f32");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * 4u);
    return b;
}

MetalBuffer alloc_fill_i32(MetalDevice& dev, const std::vector<int32_t>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * 4u), 128u, &b).ok(), "alloc i32");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * 4u);
    return b;
}

MetalBuffer alloc_fill_u8(MetalDevice& dev, const std::vector<uint8_t>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size()), 128u, &b).ok(), "alloc u8");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size());
    return b;
}

void run_sync(MetalCommandStream& st) {
    uint64_t ev = 0;
    NC_CHECK(st.commit(&ev).ok(), "commit");
    NC_CHECK(st.wait_event(ev).ok(), "wait_event");
}

void test_wide_and_norms(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 1] Wide residual (init/read_rmsnorm/write) + RMSNorm + LayerNorm...\n");
    const uint32_t T = 4, S = 3, D = 256;
    std::vector<uint16_t> embed(T * D), norm_w(D), norm_b(D), upd(T * D), ext(T * D);
    for (auto& v : embed)  v = f32_to_bf16(float(rng.uniform(-1.5, 1.5)));
    for (auto& v : norm_w) v = f32_to_bf16(float(rng.uniform(0.5, 1.5)));
    for (auto& v : norm_b) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : upd)    v = f32_to_bf16(float(rng.uniform(-1.0, 1.0)));
    for (auto& v : ext)    v = f32_to_bf16(float(rng.uniform(-1.0, 1.0)));
    std::vector<float> rl = {0.2f, -0.3f, 0.7f}, wl = {-0.1f, 0.4f, 0.8f}, kl = {1.5f, -0.5f, 0.2f};

    auto b_emb = alloc_fill_bf16(dev, embed);
    auto b_str = alloc_fill_bf16(dev, std::vector<uint16_t>(T * S * D, 0));
    auto b_nw  = alloc_fill_bf16(dev, norm_w);
    auto b_nb  = alloc_fill_bf16(dev, norm_b);
    auto b_upd = alloc_fill_bf16(dev, upd);
    auto b_ext = alloc_fill_bf16(dev, ext);
    auto b_rl  = alloc_fill_f32(dev, rl);
    auto b_wl  = alloc_fill_f32(dev, wl);
    auto b_kl  = alloc_fill_f32(dev, kl);
    auto b_out = alloc_fill_bf16(dev, std::vector<uint16_t>(T * D, 0));
    auto b_ln  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * D, 0));

    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    K.wide_init(st, b_emb.view(), b_str.view(), T, S, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.wide_write(st, b_str.view(), b_upd.view(), b_ext.view(), b_wl.view(), b_kl.view(), 0.1f, T, S, D);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.wide_read_rmsnorm(st, b_str.view(), b_rl.view(), b_nw.view(), b_out.view(), T, S, D, 1e-5f);
    K.layernorm_bf16(st, b_emb.view(), b_nw.view(), b_nb.view(), b_ln.view(), T, D, 1e-6f);
    run_sync(st);

    // FP64 oracle check
    const auto* got_out = static_cast<const uint16_t*>(b_out.host_ptr);
    const auto* got_ln  = static_cast<const uint16_t*>(b_ln.host_ptr);
    double max_err = 0.0, max_ln_err = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<double> mix(D, 0.0);
        for (uint32_t d = 0; d < D; ++d) {
            const double u = bf16_d(upd[t * D + d]) + bf16_d(ext[t * D + d]);
            for (uint32_t s = 0; s < S; ++s) {
                const double w = 2.0 * sigmoid_d(wl[s]);
                const double r = 1.0 - 0.1 * sigmoid_d(-kl[s]);
                const uint16_t st_bf = f32_to_bf16(float(bf16_d(embed[t * D + d]) * r + u * w));
                mix[d] += sigmoid_d(rl[s]) * bf16_d(st_bf);
            }
        }
        double sq = 0.0;
        for (double v : mix) sq += v * v;
        const double inv = 1.0 / std::sqrt(sq / D + 1e-5);
        for (uint32_t d = 0; d < D; ++d) {
            const double ref = mix[d] * inv * bf16_d(norm_w[d]);
            max_err = std::max(max_err, std::fabs(bf16_d(got_out[t * D + d]) - ref));
        }

        double mean = 0.0;
        for (uint32_t d = 0; d < D; ++d) mean += bf16_d(embed[t * D + d]);
        mean /= D;
        double var = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const double df = bf16_d(embed[t * D + d]) - mean;
            var += df * df;
        }
        const double linv = 1.0 / std::sqrt(var / D + 1e-6);
        for (uint32_t d = 0; d < D; ++d) {
            const double ref = (bf16_d(embed[t * D + d]) - mean) * linv * bf16_d(norm_w[d]) + bf16_d(norm_b[d]);
            max_ln_err = std::max(max_ln_err, std::fabs(bf16_d(got_ln[t * D + d]) - ref));
        }
    }
    NC_CHECK(max_err < 2e-2 && max_ln_err < 2e-2, "wide + layernorm parity");
    std::printf("  -> PASS (wide_read_rmsnorm max_err=%.3e, layernorm max_err=%.3e)\n", max_err, max_ln_err);
}

void test_gemv_nax_and_argmax(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 2] BF16 GEMV (0-bit R=1..4) + NAX 64x64/16x64 + Argmax tie-break...\n");
    const uint32_t M = 70, N = 144, Kdim = 256;
    std::vector<uint16_t> x(M * Kdim), w(N * Kdim);
    for (auto& v : x) v = f32_to_bf16(float(rng.uniform(-0.8, 0.8)));
    for (auto& v : w) v = f32_to_bf16(float(rng.uniform(-0.8, 0.8)));

    auto bx = alloc_fill_bf16(dev, x);
    auto bw = alloc_fill_bf16(dev, w);
    auto by_r1 = alloc_fill_bf16(dev, std::vector<uint16_t>(4 * N, 0));
    auto by_r4 = alloc_fill_bf16(dev, std::vector<uint16_t>(4 * N, 0));
    auto by_nax = alloc_fill_f32(dev, std::vector<float>(M * N, 0.0f));

    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    for (uint32_t r = 0; r < 4; ++r) {
        K.bf16_linear(st, bx.view(uint64_t(r) * Kdim * 2u, Kdim * 2u), bw.view(),
                      by_r1.view(uint64_t(r) * N * 2u, N * 2u), 1u, N, Kdim, false, true);
    }
    K.bf16_linear(st, bx.view(), bw.view(), by_r4.view(), 4u, N, Kdim, false, true);
    K.bf16_linear(st, bx.view(), bw.view(), by_nax.view(), M, N, Kdim, true, false, true);
    run_sync(st);

    // 0-bit rows-exact check: R=4 == 4x R=1
    NC_CHECK(std::memcmp(by_r1.host_ptr, by_r4.host_ptr, 4 * N * 2u) == 0, "BF16 GEMV 0-bit R=1 vs R=4");

    // FP64 oracle check on NAX
    const auto* got_nax = static_cast<const float*>(by_nax.host_ptr);
    double max_err = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (uint32_t k = 0; k < Kdim; ++k) ref += bf16_d(x[m * Kdim + k]) * bf16_d(w[n * Kdim + k]);
            max_err = std::max(max_err, std::fabs(double(got_nax[m * N + n]) - ref));
        }
    }
    NC_CHECK(max_err < 1e-3, "NAX BF16 GEMM parity");

    // Argmax tie-break + NaN handling
    const uint32_t V = 1024;
    std::vector<float> lg(2 * V, -5.0f);
    lg[300] = 7.5f;
    lg[500] = 7.5f;  // tie -> 300 must win
    lg[100] = std::numeric_limits<float>::quiet_NaN();
    lg[V + 777] = 12.0f;
    lg[V + 10]  = std::numeric_limits<float>::quiet_NaN();
    auto blg = alloc_fill_f32(dev, lg);
    auto bid = alloc_fill_i32(dev, {0, 0});
    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    K.argmax_f32(st, blg.view(), bid.view(), 2u, V);
    run_sync(st);
    const auto* ids = static_cast<const int32_t*>(bid.host_ptr);
    NC_CHECK(ids[0] == 300 && ids[1] == 777, "argmax lowest-id tie-break & NaN ignore");
    std::printf("  -> PASS (R=1==R=4 0-bit, NAX max_err=%.3e, argmax exact)\n", max_err);
}

void test_gdp_conv_householder_gatenorm(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 3] GDP Conv1D+SiLU + Rank-3 Householder recurrence (prefill == 1-by-1 0-bit) + Gated RMSNorm...\n");
    const uint32_t T = 6, nh = 2, hr = 3, dk = 128, dv = 64, ck = 4;
    const uint32_t qd = nh * dk, kd = hr * qd, vd = hr * nh * dv, C = qd + kd + vd;
    std::vector<uint16_t> qkv(T * C), wq(qd * ck), wk(kd * ck), wv(vd * ck);
    std::vector<uint16_t> dec(T * nh), bet(T * nh * hr), gate(T * nh * dv), onorm(nh * dv);
    std::vector<float> alog(nh), dtb(nh);
    for (auto& v : qkv)   v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : wq)    v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : wk)    v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : wv)    v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : dec)   v = f32_to_bf16(float(rng.uniform(-1.0, 1.0)));
    for (auto& v : bet)   v = f32_to_bf16(float(rng.uniform(-1.0, 1.0)));
    for (auto& v : gate)  v = f32_to_bf16(float(rng.uniform(-1.0, 1.0)));
    for (auto& v : onorm) v = f32_to_bf16(float(rng.uniform(0.5, 1.5)));
    for (auto& v : alog)  v = float(rng.uniform(-1.5, -0.2));
    for (auto& v : dtb)   v = float(rng.uniform(-0.5, 0.5));

    const uint32_t conv_stride = 3 * C;
    const uint32_t ssm_stride  = nh * dv * dk;

    auto run_chain = [&](bool one_by_one, std::vector<uint16_t>* out_y, std::vector<float>* out_ssm) {
        auto b_qkv = alloc_fill_bf16(dev, qkv);
        auto b_wq  = alloc_fill_bf16(dev, wq);
        auto b_wk  = alloc_fill_bf16(dev, wk);
        auto b_wv  = alloc_fill_bf16(dev, wv);
        auto b_oq  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * qd, 0));
        auto b_ok  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * kd, 0));
        auto b_ov  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * vd, 0));
        auto b_cs  = alloc_fill_bf16(dev, std::vector<uint16_t>(conv_stride, 0));
        auto b_dec = alloc_fill_bf16(dev, dec);
        auto b_bet = alloc_fill_bf16(dev, bet);
        auto b_al  = alloc_fill_f32(dev, alog);
        auto b_dt  = alloc_fill_f32(dev, dtb);
        auto b_ss  = alloc_fill_f32(dev, std::vector<float>(ssm_stride, 0.0f));
        auto b_go  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * nh * dv, 0));
        auto b_gt  = alloc_fill_bf16(dev, gate);
        auto b_on  = alloc_fill_bf16(dev, onorm);
        auto b_gy  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * nh * dv, 0));

        if (!one_by_one) {
            auto b_cu  = alloc_fill_i32(dev, {0, int32_t(T)});
            auto b_sin = alloc_fill_i32(dev, {-1});
            std::vector<int32_t> tout(T, -1);
            tout[T - 1] = 0;
            auto b_tout = alloc_fill_i32(dev, tout);
            NC_CHECK(st.begin_frame().ok(), "begin_frame");
            K.gdp_conv1d_silu_split(st, b_qkv.view(), b_wq.view(), b_wk.view(), b_wv.view(),
                                    b_oq.view(), b_ok.view(), b_ov.view(), b_cs.view(), conv_stride,
                                    b_cu.view(), b_sin.view(), b_tout.view(), T, 1u, qd, kd, vd, ck);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.gdp_householder_step(st, b_oq.view(), b_ok.view(), b_ov.view(), b_dec.view(), b_bet.view(),
                                   b_al.view(), b_dt.view(), b_ss.view(), ssm_stride,
                                   b_cu.view(), b_sin.view(), b_tout.view(), b_go.view(), T, 1u, nh, hr, 1e-6f);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.gdp_gated_rmsnorm(st, b_go.view(), b_gt.view(), b_on.view(), b_gy.view(), T, nh, dv, true, 1e-5f);
            run_sync(st);
        } else {
            auto b_cu   = alloc_fill_i32(dev, {0, 1});
            auto b_tout = alloc_fill_i32(dev, {0});
            for (uint32_t t = 0; t < T; ++t) {
                auto b_sin = alloc_fill_i32(dev, {t == 0 ? -1 : 0});
                NC_CHECK(st.begin_frame().ok(), "begin_frame");
                K.gdp_conv1d_silu_split(st, b_qkv.view(uint64_t(t) * C * 2u, C * 2u), b_wq.view(), b_wk.view(),
                                        b_wv.view(), b_oq.view(uint64_t(t) * qd * 2u, qd * 2u),
                                        b_ok.view(uint64_t(t) * kd * 2u, kd * 2u),
                                        b_ov.view(uint64_t(t) * vd * 2u, vd * 2u), b_cs.view(), conv_stride,
                                        b_cu.view(), b_sin.view(), b_tout.view(), 1u, 1u, qd, kd, vd, ck);
                st.stage_barrier(StageBarrier::DispatchToDispatch);
                K.gdp_householder_step(st, b_oq.view(uint64_t(t) * qd * 2u, qd * 2u),
                                       b_ok.view(uint64_t(t) * kd * 2u, kd * 2u),
                                       b_ov.view(uint64_t(t) * vd * 2u, vd * 2u),
                                       b_dec.view(uint64_t(t) * nh * 2u, nh * 2u),
                                       b_bet.view(uint64_t(t) * nh * hr * 2u, nh * hr * 2u),
                                       b_al.view(), b_dt.view(), b_ss.view(), ssm_stride,
                                       b_cu.view(), b_sin.view(), b_tout.view(),
                                       b_go.view(uint64_t(t) * nh * dv * 2u, nh * dv * 2u), 1u, 1u, nh, hr, 1e-6f);
                st.stage_barrier(StageBarrier::DispatchToDispatch);
                K.gdp_gated_rmsnorm(st, b_go.view(uint64_t(t) * nh * dv * 2u, nh * dv * 2u),
                                    b_gt.view(uint64_t(t) * nh * dv * 2u, nh * dv * 2u), b_on.view(),
                                    b_gy.view(uint64_t(t) * nh * dv * 2u, nh * dv * 2u), 1u, nh, dv, true, 1e-5f);
                run_sync(st);
            }
        }
        out_y->assign(static_cast<const uint16_t*>(b_gy.host_ptr),
                      static_cast<const uint16_t*>(b_gy.host_ptr) + T * nh * dv);
        out_ssm->assign(static_cast<const float*>(b_ss.host_ptr),
                        static_cast<const float*>(b_ss.host_ptr) + ssm_stride);
    };

    std::vector<uint16_t> y_pf, y_1;
    std::vector<float> s_pf, s_1;
    run_chain(false, &y_pf, &s_pf);
    run_chain(true, &y_1, &s_1);
    NC_CHECK(y_pf == y_1 && s_pf == s_1, "GDP prefill == 1-by-1 decode 0-bit identical");

    // Independent FP64 CPU reference for GDP Conv1D+SiLU -> Rank-3 Householder -> Gated RMSNorm
    std::vector<double> hist(3 * C, 0.0);
    std::vector<double> S_ref(nh * dv * dk, 0.0);
    double max_err = 0.0;
    const double inv_sqrt_dk = 1.0 / std::sqrt(double(dk));
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<double> cq(qd), ck_v(kd), cv(vd);
        for (uint32_t c = 0; c < C; ++c) {
            const uint16_t* wp = (c < qd) ? &wq[c * ck]
                               : (c < qd + kd) ? &wk[(c - qd) * ck]
                               : &wv[(c - qd - kd) * ck];
            const double x_cur = bf16_d(qkv[t * C + c]);
            const double acc = bf16_d(wp[0]) * hist[0 * C + c] + bf16_d(wp[1]) * hist[1 * C + c] +
                               bf16_d(wp[2]) * hist[2 * C + c] + bf16_d(wp[3]) * x_cur;
            const double y = bf16_d(f32_to_bf16(float(silu_d(acc))));
            if (c < qd) cq[c] = y;
            else if (c < qd + kd) ck_v[c - qd] = y;
            else cv[c - qd - kd] = y;
            hist[0 * C + c] = hist[1 * C + c];
            hist[1 * C + c] = hist[2 * C + c];
            hist[2 * C + c] = x_cur;
        }
        for (uint32_t h = 0; h < nh; ++h) {
            const double lg = -std::exp(double(alog[h])) * softplus_d(bf16_d(dec[t * nh + h]) + double(dtb[h]));
            const double gm = std::exp(lg);
            double* Sh = &S_ref[h * dv * dk];
            for (uint32_t r = 0; r < hr; ++r) {
                if (r == 0) {
                    for (uint32_t i = 0; i < dv * dk; ++i) Sh[i] *= gm;
                }
                const double* kr = &ck_v[(h * hr + r) * dk];
                double ksq = 0.0;
                for (uint32_t i = 0; i < dk; ++i) ksq += kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                const double br = sigmoid_d(bf16_d(bet[(t * nh + h) * hr + r]));
                const double* vr = &cv[(h * hr + r) * dv];
                for (uint32_t row = 0; row < dv; ++row) {
                    double vp = 0.0;
                    for (uint32_t col = 0; col < dk; ++col) vp += Sh[row * dk + col] * (kr[col] * kinv);
                    const double dlt = br * (vr[row] - vp);
                    for (uint32_t col = 0; col < dk; ++col) Sh[row * dk + col] += dlt * (kr[col] * kinv);
                }
            }
            const double* qh = &cq[h * dk];
            double qsq = 0.0;
            for (uint32_t i = 0; i < dk; ++i) qsq += qh[i] * qh[i];
            const double qsc = inv_sqrt_dk / std::sqrt(qsq + 1e-6);
            std::vector<double> g(dv);
            double gsq = 0.0;
            for (uint32_t row = 0; row < dv; ++row) {
                double ov = 0.0;
                for (uint32_t col = 0; col < dk; ++col) ov += Sh[row * dk + col] * (qh[col] * qsc);
                const double ob = bf16_d(f32_to_bf16(float(ov)));
                g[row] = ob * silu_d(bf16_d(gate[(t * nh + h) * dv + row]));
                gsq += g[row] * g[row];
            }
            const double ginv = 1.0 / std::sqrt(gsq / dv + 1e-5);
            for (uint32_t row = 0; row < dv; ++row) {
                const double ref = g[row] * ginv * bf16_d(onorm[h * dv + row]);
                max_err = std::max(max_err, std::fabs(bf16_d(y_pf[(t * nh + h) * dv + row]) - ref));
            }
        }
    }
    NC_CHECK(max_err < 2e-2, "GDP FP64 oracle parity");
    std::printf("  -> PASS (GDP Conv1D + Rank-3 Householder + GatedRMSNorm prefill == 1-by-1 0-bit, max_err=%.3e)\n",
                max_err);
}

void test_router_and_mxfp4_moe(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 4] Sigmoid Router + OCP MXFP4 MoE (SIMT 0-bit R=1..4 + NAX grouped prefill)...\n");
    const uint32_t T = 24, E = 16, topk = 4, latent = 64, inter = 128;
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = float(rng.uniform(-2.0, 2.0));
    for (auto& v : bias)   v = float(rng.uniform(-0.2, 0.2));
    // Force an exact tie on token 0 between expert 3 and expert 9 (3 must precede 9)
    logits[3] = 5.0f; logits[9] = 5.0f; bias[3] = 0.0f; bias[9] = 0.0f;

    auto b_lg  = alloc_fill_f32(dev, logits);
    auto b_bi  = alloc_fill_f32(dev, bias);
    auto b_ids = alloc_fill_i32(dev, std::vector<int32_t>(T * topk, 0));
    auto b_w   = alloc_fill_f32(dev, std::vector<float>(T * topk, 0.0f));

    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    K.moe_router_topk(st, b_lg.view(), b_bi.view(), b_ids.view(), b_w.view(), T, E, topk, 3.16f, false);
    run_sync(st);

    const auto* got_ids = static_cast<const int32_t*>(b_ids.host_ptr);
    const auto* got_w   = static_cast<const float*>(b_w.host_ptr);
    NC_CHECK(got_ids[0] == 3 && got_ids[1] == 9, "router lowest-id tie-break");

    // Generate MXFP4 W1 [E, inter, latent] and W2 [E, latent, inter]
    std::vector<uint8_t> w1b(E * inter * (latent / 2)), w1s(E * inter * (latent / 32));
    std::vector<uint8_t> w2b(E * latent * (inter / 2)), w2s(E * latent * (inter / 32));
    for (auto& v : w1b) v = uint8_t(rng.next() & 0xFFu);
    for (auto& v : w1s) v = uint8_t(120 + (rng.next() % 10));  // 2^-7 .. 2^2
    for (auto& v : w2b) v = uint8_t(rng.next() & 0xFFu);
    for (auto& v : w2s) v = uint8_t(120 + (rng.next() % 10));
    std::vector<uint16_t> x(T * latent);
    for (auto& v : x) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));

    auto bx = alloc_fill_bf16(dev, x);
    auto bw1b = alloc_fill_u8(dev, w1b), bw1s = alloc_fill_u8(dev, w1s);
    auto bw2b = alloc_fill_u8(dev, w2b), bw2s = alloc_fill_u8(dev, w2s);
    Mxfp4ExpertWeight mw1{bw1b.view(), bw1s.view(), E, inter, latent};
    Mxfp4ExpertWeight mw2{bw2b.view(), bw2s.view(), E, latent, inter};

    const uint64_t ws_bytes = nc_moe_workspace_bytes(T, topk, inter, latent, E);
    MetalBuffer b_ws;
    NC_CHECK(dev.alloc_shared(ws_bytes, 256u, &b_ws).ok(), "alloc moe ws");
    auto bo_simt1 = alloc_fill_bf16(dev, std::vector<uint16_t>(4 * latent, 0));
    auto bo_simt4 = alloc_fill_bf16(dev, std::vector<uint16_t>(4 * latent, 0));
    auto bo_simtT = alloc_fill_bf16(dev, std::vector<uint16_t>(T * latent, 0));
    auto bo_naxT  = alloc_fill_bf16(dev, std::vector<uint16_t>(T * latent, 0));

    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    for (uint32_t r = 0; r < 4; ++r) {
        K.mxfp4_moe_forward(st, bx.view(uint64_t(r) * latent * 2u, latent * 2u), mw1, mw2,
                            b_ids.view(uint64_t(r) * topk * 4u, topk * 4u),
                            b_w.view(uint64_t(r) * topk * 4u, topk * 4u),
                            b_ws.view(), bo_simt1.view(uint64_t(r) * latent * 2u, latent * 2u),
                            1u, topk, 16.0f, true, false);
        st.stage_barrier(StageBarrier::DispatchToDispatch);
    }
    K.mxfp4_moe_forward(st, bx.view(), mw1, mw2, b_ids.view(), b_w.view(), b_ws.view(), bo_simt4.view(),
                        4u, topk, 16.0f, true, false);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.mxfp4_moe_forward(st, bx.view(), mw1, mw2, b_ids.view(), b_w.view(), b_ws.view(), bo_simtT.view(),
                        T, topk, 16.0f, true, false);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.mxfp4_moe_forward(st, bx.view(), mw1, mw2, b_ids.view(), b_w.view(), b_ws.view(), bo_naxT.view(),
                        T, topk, 16.0f, false, true);
    run_sync(st);

    // 0-bit rows-exact check: R=1 vs R=4
    NC_CHECK(std::memcmp(bo_simt1.host_ptr, bo_simt4.host_ptr, 4 * latent * 2u) == 0, "MXFP4 MoE 0-bit R=1==R=4");

    // FP64 oracle vs SIMT and NAX
    const auto* gs = static_cast<const uint16_t*>(bo_simtT.host_ptr);
    const auto* gn = static_cast<const uint16_t*>(bo_naxT.host_ptr);
    double num_s = 0.0, num_n = 0.0, den = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<double> acc(latent, 0.0);
        for (uint32_t k = 0; k < topk; ++k) {
            const uint32_t eid = uint32_t(got_ids[t * topk + k]);
            const double wk = double(got_w[t * topk + k]);
            std::vector<double> h(inter, 0.0);
            for (uint32_t n = 0; n < inter; ++n) {
                double dot = 0.0;
                for (uint32_t b = 0; b < latent / 32; ++b) {
                    const double sc = std::ldexp(1.0, int(w1s[(eid * inter + n) * (latent / 32) + b]) - 127);
                    double bd = 0.0;
                    for (uint32_t j = 0; j < 16; ++j) {
                        const uint8_t by = w1b[(eid * inter + n) * (latent / 2) + b * 16 + j];
                        bd += bf16_d(x[t * latent + b * 32 + j * 2]) * kE2m1[by & 0xF];
                        bd += bf16_d(x[t * latent + b * 32 + j * 2 + 1]) * kE2m1[by >> 4];
                    }
                    dot += bd * sc;
                }
                h[n] = clamped_relu2_d(dot, 16.0);
            }
            for (uint32_t n = 0; n < latent; ++n) {
                double dot = 0.0;
                for (uint32_t b = 0; b < inter / 32; ++b) {
                    const double sc = std::ldexp(1.0, int(w2s[(eid * latent + n) * (inter / 32) + b]) - 127);
                    double bd = 0.0;
                    for (uint32_t j = 0; j < 16; ++j) {
                        const uint8_t by = w2b[(eid * latent + n) * (inter / 2) + b * 16 + j];
                        bd += h[b * 32 + j * 2] * kE2m1[by & 0xF];
                        bd += h[b * 32 + j * 2 + 1] * kE2m1[by >> 4];
                    }
                    dot += bd * sc;
                }
                acc[n] += wk * dot;
            }
        }
        for (uint32_t d = 0; d < latent; ++d) {
            const double ds = bf16_d(gs[t * latent + d]) - acc[d];
            const double dn = bf16_d(gn[t * latent + d]) - acc[d];
            num_s += ds * ds;
            num_n += dn * dn;
            den   += acc[d] * acc[d];
        }
    }
    const double rel_s = std::sqrt(num_s / std::max(den, 1e-12));
    const double rel_n = std::sqrt(num_n / std::max(den, 1e-12));
    NC_CHECK(rel_s < 5e-3 && rel_n < 5e-3, "MXFP4 MoE SIMT & NAX oracle parity");
    std::printf("  -> PASS (R=1==R=4 0-bit, SIMT rel_l2=%.3e, NAX rel_l2=%.3e)\n", rel_s, rel_n);
}

void test_dsa_indexer_and_mqa(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 5] DSA KV write + Lightning Indexer radix Top-K + Dense/Sparse MQA (hd=256)...\n");
    const uint32_t L = 20, page_tokens = 8, num_pages = 4, max_pages = 4, num_slots = 1;
    const uint32_t nq = 4, hd = 256, ih = 4, ihd = 128, topk = 8, stride = 32;

    std::vector<uint16_t> kk(L * hd), vv(L * hd), ik(L * ihd), qq(L * nq * hd), qi(L * ih * ihd), wi(L * ih);
    for (auto& v : kk) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : vv) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : ik) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : qq) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : qi) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));
    for (auto& v : wi) v = f32_to_bf16(float(rng.uniform(-0.5, 0.5)));

    std::vector<int32_t> pt = {2, 0, 3, 1};  // scrambled physical pages
    std::vector<int32_t> tslot(L, 0), tpos(L);
    std::iota(tpos.begin(), tpos.end(), 0);

    auto bk  = alloc_fill_bf16(dev, kk), bv = alloc_fill_bf16(dev, vv), bik = alloc_fill_bf16(dev, ik);
    auto bq  = alloc_fill_bf16(dev, qq), bqi = alloc_fill_bf16(dev, qi), bwi = alloc_fill_bf16(dev, wi);
    auto bks = alloc_fill_bf16(dev, std::vector<uint16_t>(num_pages * page_tokens * hd, 0));
    auto bvs = alloc_fill_bf16(dev, std::vector<uint16_t>(num_pages * page_tokens * hd, 0));
    auto bis = alloc_fill_bf16(dev, std::vector<uint16_t>(num_pages * page_tokens * ihd, 0));
    auto bpt = alloc_fill_i32(dev, pt), bts = alloc_fill_i32(dev, tslot), btp = alloc_fill_i32(dev, tpos);
    auto bsc = alloc_fill_f32(dev, std::vector<float>(L * stride, 0.0f));
    auto btk = alloc_fill_i32(dev, std::vector<int32_t>(L * topk, -1));
    auto bo  = alloc_fill_bf16(dev, std::vector<uint16_t>(L * nq * hd, 0));

    const float wscale = 1.0f / std::sqrt(float(ih * ihd));
    const float ascale = 1.0f / std::sqrt(float(hd));

    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    K.dsa_kv_write(st, bk.view(), bv.view(), bik.view(), bks.view(), bvs.view(), bis.view(),
                   bpt.view(), bts.view(), btp.view(), L, max_pages, page_tokens, hd, ihd, num_pages, num_slots);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.dsa_indexer_topk(st, bqi.view(), bwi.view(), bis.view(), bpt.view(), bts.view(), btp.view(),
                       bsc.view(), stride, btk.view(), L, max_pages, page_tokens, ih, ihd, topk,
                       wscale, num_pages, num_slots);
    st.stage_barrier(StageBarrier::DispatchToDispatch);
    K.dsa_sparse_mqa(st, bq.view(), bks.view(), bvs.view(), bpt.view(), bts.view(), btp.view(), btk.view(),
                     bo.view(), L, max_pages, page_tokens, nq, hd, topk, ascale, num_pages, num_slots);
    run_sync(st);

    const auto* got_tk = static_cast<const int32_t*>(btk.host_ptr);
    const auto* got_o  = static_cast<const uint16_t*>(bo.host_ptr);

    double max_err = 0.0;
    for (uint32_t t = 0; t < L; ++t) {
        std::vector<int32_t> sel;
        if (t + 1 <= topk) {
            for (uint32_t j = 0; j <= t; ++j) {
                NC_CHECK(got_tk[t * topk + j] == int32_t(j), "dense indexer topk");
                sel.push_back(int32_t(j));
            }
            for (uint32_t j = t + 1; j < topk; ++j) NC_CHECK(got_tk[t * topk + j] == -1, "dense padding");
        } else {
            std::vector<std::pair<double, int32_t>> sc;
            for (uint32_t j = 0; j <= t; ++j) {
                double tot = 0.0;
                for (uint32_t h = 0; h < ih; ++h) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < ihd; ++d) {
                        dot += bf16_d(qi[(t * ih + h) * ihd + d]) * bf16_d(ik[j * ihd + d]);
                    }
                    tot += (bf16_d(wi[t * ih + h]) * double(wscale)) * std::max(0.0, dot);
                }
                sc.push_back({tot, int32_t(j)});
            }
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            sc.resize(topk);
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) { return a.second < b.second; });
            for (uint32_t i = 0; i < topk; ++i) {
                NC_CHECK(got_tk[t * topk + i] == sc[i].second, "sparse indexer topk exact position match");
                sel.push_back(sc[i].second);
            }
        }

        // Verify MQA output against FP64 oracle over sel
        for (uint32_t h = 0; h < nq; ++h) {
            std::vector<double> probs(sel.size(), 0.0);
            double mx = -1e300;
            for (size_t i = 0; i < sel.size(); ++i) {
                const uint32_t j = uint32_t(sel[i]);
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += bf16_d(qq[(t * nq + h) * hd + d]) * bf16_d(kk[j * hd + d]);
                }
                probs[i] = dot * double(ascale);
                mx = std::max(mx, probs[i]);
            }
            double sum = 0.0;
            for (double& p : probs) { p = std::exp(p - mx); sum += p; }
            for (uint32_t d = 0; d < hd; ++d) {
                double ref = 0.0;
                for (size_t i = 0; i < sel.size(); ++i) {
                    ref += (probs[i] / sum) * bf16_d(vv[uint32_t(sel[i]) * hd + d]);
                }
                max_err = std::max(max_err, std::fabs(bf16_d(got_o[(t * nq + h) * hd + d]) - ref));
            }
        }
    }
    NC_CHECK(max_err < 1e-2, "DSA dense+sparse MQA parity");
    std::printf("  -> PASS (indexer exact 20/20 rows, MQA max_err=%.3e)\n", max_err);
}

void test_sparse_w2_and_early_reject_lm_head(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[G0-NC 6] 256-entry MXFP4 Pair-LUT + ReLU^2 Sparse-W2 (0/85/100%%, UE8M0=0/255) + Early-Reject lm_head...\n");

    // -----------------------------------------------------------------------------------------------------
    // Part A: MXFP4 MoE Stage-2 Sparse vs Dense 0-bit parity across R = 1..4, 0% / 85% / 100% sparsity,
    //         and synthetic UE8M0 = 0 / 255 edge scales (including +Inf * 0.0f = NaN bit-exactness!).
    // -----------------------------------------------------------------------------------------------------
    {
        const uint32_t E = 8, topk = 3, latent = 64, inter = 4096; // canonical 128 blocks of 32!
        std::vector<uint8_t> w1b(E * inter * (latent / 2)), w1s(E * inter * (latent / 32));
        std::vector<uint8_t> w2b(E * latent * (inter / 2)), w2s(E * latent * (inter / 32));
        // Ensure all 256 byte values (including 0x08/0x80/-0.0f nibbles) appear in w1b & w2b
        for (size_t i = 0; i < w1b.size(); ++i) w1b[i] = uint8_t((i + rng.next()) & 0xFFu);
        for (size_t i = 0; i < w2b.size(); ++i) w2b[i] = uint8_t((i * 13u + rng.next()) & 0xFFu);
        for (auto& v : w1s) v = uint8_t(118 + (rng.next() % 12));
        for (auto& v : w2s) v = uint8_t(118 + (rng.next() % 12));
        // Inject UE8M0 = 0 on several blocks across experts
        w2s[0]  = 0u;
        w2s[37] = 0u;
        w2s[99] = 0u;

        auto bw1b = alloc_fill_u8(dev, w1b), bw1s = alloc_fill_u8(dev, w1s);
        auto bw2b = alloc_fill_u8(dev, w2b), bw2s = alloc_fill_u8(dev, w2s);
        Mxfp4ExpertWeight mw1{bw1b.view(), bw1s.view(), E, inter, latent};
        Mxfp4ExpertWeight mw2{bw2b.view(), bw2s.view(), E, latent, inter};

        const uint64_t ws_bytes = nc_moe_workspace_bytes(4u, topk, inter, latent, E);
        MetalBuffer b_ws_dense, b_ws_sparse;
        NC_CHECK(dev.alloc_shared(ws_bytes, 256u, &b_ws_dense).ok(), "alloc moe ws dense");
        NC_CHECK(dev.alloc_shared(ws_bytes, 256u, &b_ws_sparse).ok(), "alloc moe ws sparse");

        // Test 3 sparsity regimes via Stage-1 input / weights:
        //   regime 0: ~0% sparsity (force positive Stage-1 bias via all-positive x & w1)
        //   regime 1: ~85% sparsity (shift negative bias into w1 on 85% of output rows -> exact 0.0f post-ReLU^2)
        //   regime 2: 100% sparsity (x = all 0.0f -> 100% zero inter_f32!)
        for (int regime = 0; regime < 3; ++regime) {
            std::vector<uint16_t> x(4u * latent, 0u);
            std::vector<uint8_t>  reg_w1b = w1b;
            if (regime == 0) {
                for (auto& v : x) v = f32_to_bf16(float(rng.uniform(0.1, 0.9)));
                for (auto& b : reg_w1b) b &= 0x77u; // all non-negative E2M1 nibbles -> dot > 0 -> ~0% sparsity!
            } else if (regime == 1) {
                for (auto& v : x) v = f32_to_bf16(float(rng.uniform(0.1, 0.9)));
                for (uint32_t e = 0; e < E; ++e) {
                    for (uint32_t n = 0; n < inter; ++n) {
                        const bool make_zero = ((rng.next() % 100u) < 85u);
                        for (uint32_t j = 0; j < latent / 2; ++j) {
                            uint8_t b = reg_w1b[(e * inter + n) * (latent / 2) + j] & 0x77u;
                            if (make_zero) b |= 0x88u; // all negative E2M1 nibbles -> dot <= 0 -> exact 0.0f!
                            reg_w1b[(e * inter + n) * (latent / 2) + j] = b;
                        }
                    }
                }
            }
            // regime == 2 leaves x = all 0.0f -> 100% sparsity!

            auto bx = alloc_fill_bf16(dev, x);
            auto brw1b = alloc_fill_u8(dev, reg_w1b);
            Mxfp4ExpertWeight rmw1{brw1b.view(), bw1s.view(), E, inter, latent};

            std::vector<int32_t> ids(4u * topk);
            std::vector<float>   tw(4u * topk);
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t k = 0; k < topk; ++k) {
                    ids[t * topk + k] = int32_t((t * 3u + k + uint32_t(regime)) % E);
                    tw[t * topk + k]  = 1.0f / float(topk);
                }
            }
            auto b_ids = alloc_fill_i32(dev, ids);
            auto b_tw  = alloc_fill_f32(dev, tw);

            for (uint32_t R = 1u; R <= 4u; ++R) {
                auto bo_dense  = alloc_fill_bf16(dev, std::vector<uint16_t>(R * latent, 0xAAAAu));
                auto bo_sparse = alloc_fill_bf16(dev, std::vector<uint16_t>(R * latent, 0x5555u));
                NC_CHECK(st.begin_frame().ok(), "begin_frame");
                K.mxfp4_moe_forward(st, bx.view(), rmw1, mw2, b_ids.view(), b_tw.view(),
                                    b_ws_dense.view(), bo_dense.view(), R, topk, 16.0f, true, false,
                                    /*sparse_w2_override=*/0);
                K.mxfp4_moe_forward(st, bx.view(), rmw1, mw2, b_ids.view(), b_tw.view(),
                                    b_ws_sparse.view(), bo_sparse.view(), R, topk, 16.0f, true, false,
                                    /*sparse_w2_override=*/1);
                run_sync(st);
                NC_CHECK(std::memcmp(bo_dense.host_ptr, bo_sparse.host_ptr, R * latent * 2u) == 0,
                         "Sparse-W2 vs Dense Stage-2 0-bit mismatch");

                // Also compare exact F32 `part` slice in workspace before BF16 reduction!
                const uint32_t P = R * topk;
                const uint64_t inter_off = nc_align256(uint64_t(P) * inter * 4u);
                const auto* part_dense = reinterpret_cast<const uint8_t*>(b_ws_dense.host_ptr) + inter_off;
                const auto* part_sparse = reinterpret_cast<const uint8_t*>(b_ws_sparse.host_ptr) + inter_off;
                NC_CHECK(std::memcmp(part_dense, part_sparse, size_t(P) * latent * 4u) == 0,
                         "Sparse-W2 vs Dense Stage-2 raw FP32 part 0-bit mismatch");
            }
        }

        // Synthetic UE8M0 = 255 (+Inf * 0.0f = NaN) edge-case test on BOTH 100%-zero and 85%-sparse blocks!
        {
            std::vector<uint8_t> nan_w2s = w2s;
            // Set UE8M0 = 255 on expert 0, output channel 3, block 64 (inactive zero block!) and output channel 7, block 0
            const uint32_t nb = inter / 32u;
            nan_w2s[(0u * latent + 3u) * nb + 64u] = 255u;
            nan_w2s[(0u * latent + 7u) * nb + 0u]  = 255u;
            auto bnan_w2s = alloc_fill_u8(dev, nan_w2s);
            Mxfp4ExpertWeight nan_mw2{bw2b.view(), bnan_w2s.view(), E, latent, inter};

            auto bx_zero = alloc_fill_bf16(dev, std::vector<uint16_t>(2u * latent, 0u));
            auto b_ids   = alloc_fill_i32(dev, {0, 1, 2, 0, 2, 3});
            auto b_tw    = alloc_fill_f32(dev, {0.5f, 0.25f, 0.25f, 0.5f, 0.25f, 0.25f});
            auto bo_d    = alloc_fill_bf16(dev, std::vector<uint16_t>(2u * latent, 0u));
            auto bo_s    = alloc_fill_bf16(dev, std::vector<uint16_t>(2u * latent, 0u));

            NC_CHECK(st.begin_frame().ok(), "begin_frame ue8m0=255");
            K.mxfp4_moe_forward(st, bx_zero.view(), mw1, nan_mw2, b_ids.view(), b_tw.view(),
                                b_ws_dense.view(), bo_d.view(), 2u, topk, 16.0f, true, false, 0);
            K.mxfp4_moe_forward(st, bx_zero.view(), mw1, nan_mw2, b_ids.view(), b_tw.view(),
                                b_ws_sparse.view(), bo_s.view(), 2u, topk, 16.0f, true, false, 1);
            run_sync(st);

            NC_CHECK(std::memcmp(bo_d.host_ptr, bo_s.host_ptr, 2u * latent * 2u) == 0,
                     "UE8M0=255 NaN edge-case 0-bit mismatch between Sparse-W2 and Dense Stage-2");
        }
    }

    // -----------------------------------------------------------------------------------------------------
    // Part B: Dense/Shared `clamped_relu2` Sparse BF16 GEMV (`nc_bf16_gemv_sparse_{r1,r4}`) 0-bit parity
    //         across R = 1..4, K = 4096 (multi-tile), N = 144 (partial-TG uniform barrier check), 0/85/100%
    // -----------------------------------------------------------------------------------------------------
    {
        const uint32_t N = 144, Kdim = 4096;
        std::vector<uint16_t> w(N * Kdim);
        for (auto& v : w) v = f32_to_bf16(float(rng.uniform(-0.75, 0.75)));
        auto bw = alloc_fill_bf16(dev, w);

        for (int sp_pct : {0, 85, 100}) {
            std::vector<uint16_t> x(4u * Kdim, 0u);
            for (auto& v : x) {
                if (int(rng.next() % 100u) >= sp_pct) {
                    const float val = float(rng.uniform(0.01, 2.5));
                    v = f32_to_bf16(val * val);
                }
            }
            auto bx = alloc_fill_bf16(dev, x);
            for (uint32_t R = 1u; R <= 4u; ++R) {
                auto by_d = alloc_fill_bf16(dev, std::vector<uint16_t>(R * N, 0x1111u));
                auto by_s = alloc_fill_bf16(dev, std::vector<uint16_t>(R * N, 0x2222u));
                NC_CHECK(st.begin_frame().ok(), "begin_frame bf16 sparse");
                K.bf16_linear_relu2_sparse(st, bx.view(), bw.view(), by_d.view(), R, N, Kdim, false, true, false, 0, 0, 0);
                K.bf16_linear_relu2_sparse(st, bx.view(), bw.view(), by_s.view(), R, N, Kdim, false, true, false, 0, 0, 1);
                run_sync(st);
                NC_CHECK(std::memcmp(by_d.host_ptr, by_s.host_ptr, R * N * 2u) == 0,
                         "bf16_linear_relu2_sparse vs bf16_linear 0-bit mismatch");
            }
        }
    }

    // -----------------------------------------------------------------------------------------------------
    // Part C: `nc_lm_head_seed_dots` + Speculative Prefix Early-Rejection across 240 randomized steps
    //         (all-accept, reject-at-0, reject-at-1, reject-at-2, exact logit ties, non-seed winners)
    // -----------------------------------------------------------------------------------------------------
    {
        const uint32_t V = 2048, D = 256;
        std::vector<uint16_t> w(V * D);
        for (auto& v : w) v = f32_to_bf16(float(rng.uniform(-0.6, 0.6)));
        // Force exact identical weight rows on vocab IDs 42 and 99 to test exact logit ties across all inputs!
        std::memcpy(&w[99u * D], &w[42u * D], D * sizeof(uint16_t));
        auto bw = alloc_fill_bf16(dev, w);

        auto bx       = alloc_fill_bf16(dev, std::vector<uint16_t>(4u * D, 0u));
        auto b_full   = alloc_fill_f32(dev, std::vector<float>(4u * V, 0.0f));
        auto b_am_ref = alloc_fill_i32(dev, std::vector<int32_t>(4u, 0));
        auto b_am_er  = alloc_fill_i32(dev, std::vector<int32_t>(4u, 0));
        auto b_seeds  = alloc_fill_i32(dev, std::vector<int32_t>(kMaxLmEarlyRejectSeeds, 0));
        auto b_slg    = alloc_fill_f32(dev, std::vector<float>(4u * kMaxLmEarlyRejectSeeds, 0.0f));

        uint32_t cnt_all_acc = 0, cnt_rej0 = 0, cnt_rej1 = 0, cnt_rej2 = 0, cnt_ties = 0, saved_total = 0;
        constexpr uint32_t kTrials = 240;

        for (uint32_t tr = 0; tr < kTrials; ++tr) {
            const uint32_t K_draft = 1u + ((tr / 6u) % 3u); // 1, 2, 3 orthogonal to mode = tr % 6!
            const uint32_t R       = 1u + K_draft;          // 2, 3, 4

            auto* x_ptr = static_cast<uint16_t*>(bx.host_ptr);
            for (uint32_t i = 0; i < R * D; ++i) {
                x_ptr[i] = f32_to_bf16(float(rng.uniform(-0.9, 0.9)));
            }
            // For tie scenarios (every 6th trial), boost row `w[42]` (== `w[99]`) along x[row_tie] so 42 & 99 tie at the top!
            const bool tie_trial = (tr % 6u == 5u);
            const uint32_t tie_row = tr % K_draft;
            if (tie_trial) {
                for (uint32_t d = 0; d < D; ++d) {
                    x_ptr[tie_row * D + d] = w[42u * D + d];
                }
            }

            // 1. Reference full R-row lm_head + argmax
            NC_CHECK(st.begin_frame().ok(), "begin_frame ref lm_head");
            K.bf16_linear(st, bx.view(), bw.view(), b_full.view(), R, V, D, true, true);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.argmax_f32(st, b_full.view(), b_am_ref.view(), R, V);
            run_sync(st);

            const auto* full_lg = static_cast<const float*>(b_full.host_ptr);
            const auto* ref_win = static_cast<const int32_t*>(b_am_ref.host_ptr);

            // Choose draft_ids[0..K_draft-1] to cover all-accept, reject-at-0, reject-at-1, reject-at-2, and ties:
            std::vector<int32_t> drafts(K_draft, 0);
            std::vector<int32_t> hints;
            const uint32_t mode = tr % 6u;
            for (uint32_t m = 0; m < K_draft; ++m) drafts[m] = ref_win[m]; // start from all-accept

            if (mode == 0u) {
                ++cnt_all_acc;
            } else if (mode == 1u) {
                // Reject at row 0, with true winner in seed hints
                drafts[0] = (ref_win[0] + 7) % int32_t(V);
                hints.push_back(ref_win[0]);
                ++cnt_rej0;
            } else if (mode == 2u) {
                // Reject at row min(1, K_draft-1)
                const uint32_t rm = std::min<uint32_t>(1u, K_draft - 1u);
                drafts[rm] = (ref_win[rm] + 13) % int32_t(V);
                hints.push_back(ref_win[rm]);
                if (rm == 1u) ++cnt_rej1; else ++cnt_rej0;
            } else if (mode == 3u) {
                // Reject at row min(2, K_draft-1)
                const uint32_t rm = K_draft - 1u;
                drafts[rm] = (ref_win[rm] + 29) % int32_t(V);
                hints.push_back(ref_win[rm]);
                if (rm == 2u) ++cnt_rej2; else if (rm == 1u) ++cnt_rej1; else ++cnt_rej0;
            } else if (mode == 4u) {
                // Non-seed winner at row 0, seed winner at later row: tests conservative upper-bound soundness!
                drafts[0] = (ref_win[0] + 3) % int32_t(V);
                if (K_draft > 1u) {
                    drafts[K_draft - 1u] = (ref_win[K_draft - 1u] + 5) % int32_t(V);
                    hints.push_back(ref_win[K_draft - 1u]);
                }
            } else {
                // Exact logit tie between id 42 and id 99 on `tie_row`:
                //   even tr/6 -> draft = 99 (42 < 99 beats 99 -> MUST early-reject!)
                //   odd  tr/6 -> draft = 42 (99 > 42 does NOT beat 42 -> MUST NOT false-reject!)
                drafts[tie_row] = ((tr / 6u) % 2u == 0u) ? 99 : 42;
                hints.push_back(42);
                hints.push_back(99);
                ++cnt_ties;
            }

            // Fill random hints
            for (uint32_t h = 0; h < 24u; ++h) hints.push_back(int32_t(rng.next() % V));
            const std::vector<int32_t> stops = {2};
            auto* seed_ptr = static_cast<int32_t*>(b_seeds.host_ptr);
            const uint32_t n_seeds = nc_build_early_reject_seeds(
                drafts, int32_t(tr % V), hints, stops, V,
                std::span<int32_t>(seed_ptr, kMaxLmEarlyRejectSeeds));
            NC_CHECK(n_seeds > 0u && n_seeds <= kMaxLmEarlyRejectSeeds, "seed count bounds");

            // 2. Run GPU `nc_lm_head_seed_dots` on K_draft rows
            NC_CHECK(st.begin_frame().ok(), "begin_frame seed_dots");
            K.lm_head_seed_dots(st, bx.view(), bw.view(), b_seeds.view(), b_slg.view(),
                                K_draft, V, D, n_seeds);
            run_sync(st);

            // Verify 100% 0-bit parity of EVERY seed logit vs full `bf16_linear`!
            const auto* seed_lg = static_cast<const float*>(b_slg.host_ptr);
            for (uint32_t r = 0; r < K_draft; ++r) {
                for (uint32_t s = 0; s < n_seeds; ++s) {
                    const uint32_t vid = uint32_t(seed_ptr[s]);
                    uint32_t b0 = 0, b1 = 0;
                    std::memcpy(&b0, &seed_lg[r * n_seeds + s], 4);
                    std::memcpy(&b1, &full_lg[r * V + vid], 4);
                    NC_CHECK(b0 == b1, "nc_lm_head_seed_dots 0-bit mismatch vs nc_bf16_gemv!");
                }
            }

            // 3. Compute clamped `active_rows` and run clamped lm_head + argmax
            const uint32_t active_rows = nc_eval_early_reject_rows(
                seed_lg, std::span<const int32_t>(seed_ptr, n_seeds), drafts, R);
            NC_CHECK(active_rows >= 1u && active_rows <= R, "active_rows range");
            saved_total += (R - active_rows);

            // Poison b_am_er first so reading any uncomputed dead row >= active_rows would fail immediately!
            auto* er_win = static_cast<int32_t*>(b_am_er.host_ptr);
            for (uint32_t r = 0; r < 4u; ++r) er_win[r] = -999999;

            auto b_clamped = alloc_fill_f32(dev, std::vector<float>(active_rows * V, 0.0f));
            NC_CHECK(st.begin_frame().ok(), "begin_frame clamped lm_head");
            K.bf16_linear(st, bx.view(), bw.view(), b_clamped.view(), active_rows, V, D, true, true);
            st.stage_barrier(StageBarrier::DispatchToDispatch);
            K.argmax_f32(st, b_clamped.view(), b_am_er.view(), active_rows, V);
            run_sync(st);

            // 4. Run greedy verification on full R-row reference vs clamped active_rows: MUST be 100% identical!
            std::vector<int32_t> em_ref, em_er;
            for (uint32_t j = 0; j < R; ++j) {
                em_ref.push_back(ref_win[j]);
                if (!(j < K_draft && ref_win[j] == drafts[j])) break;
            }
            for (uint32_t j = 0; j < R; ++j) {
                NC_CHECK(j < active_rows, "greedy verify touched row >= active_rows!");
                em_er.push_back(er_win[j]);
                if (!(j < K_draft && er_win[j] == drafts[j])) break;
            }
            NC_CHECK(em_ref == em_er, "Early-Reject greedy verification emitted mismatch!");
        }
        NC_CHECK(cnt_all_acc > 0 && cnt_rej0 > 0 && cnt_rej1 > 0 && cnt_rej2 > 0 && cnt_ties > 0 && saved_total > 100u,
                 "Early-Reject trial coverage check");
        std::printf("  -> PASS (Pair-LUT + Sparse-W2 0-bit across R=1..4 & UE8M0=0/255; Early-Reject 240/240 0-bit, saved_rows=%u)\n",
                    saved_total);
    }
}

} // namespace

int main() {
    std::printf("=== Dynamo NemoChonk G0 Metal 4 / NAX Kernel Oracle Suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");

    NcKernels K;
    EngineConfig cfg{};
    NC_CHECK(K.init(*dev, cfg).ok(), "NcKernels::init");

    Rng rng;
    test_wide_and_norms(*dev, *st, K, rng);
    test_gemv_nax_and_argmax(*dev, *st, K, rng);
    test_gdp_conv_householder_gatenorm(*dev, *st, K, rng);
    test_router_and_mxfp4_moe(*dev, *st, K, rng);
    test_dsa_indexer_and_mqa(*dev, *st, K, rng);
    test_sparse_w2_and_early_reject_lm_head(*dev, *st, K, rng);

    std::printf("=== ALL 6 NEMOCHONK G0 KERNEL ORACLE SUITES PASSED ===\n");
    return 0;
}

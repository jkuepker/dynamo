// tests/qwen4/test_qwen4_nax_draft16.cpp — Phase D Stage D-1 verification suite:
//   * CPU P1c: TreePlan validation, T=0 greedy tree parity, and 10^6 multi-branch Mode B RRS chi-squared GOF
//   * GPU G0 : All qw4_nd16_* kernels (incl. qw4_nd16_gemm_nax_i4 BM=16 BN=64 GK=128 F16/BF16 FUSED/BF16) vs FP64
//   * GPU P2c: 20 random R<=16 branched trees: 0-bit parity of qw4_gdn_{conv,recurrent,replay}_tree, qw4_ring_commit_tree,
//              qw4_ple_conv_tree vs sequential R=1 runs along every root->node path
//   * GPU E2E: Synthetic `.dynamo` v2 tiny NAX-Draft-16 bundle load, pairing rejection, ingest + propose_tree vs FP64
//   * --bench : M5 Max full 35B-geometry proposal latency (V_s = 32768 & 65536)

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_nax_draft16.hpp"
#include "models/qwen4/qwen4_spec_cascade.hpp"
#include "models/qwen4/qwen4_tree_verify.hpp"

#include "dynamo/format.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/types.hpp"
#include "format/fitq_container.hpp"
#include "format/hash.hpp"
#include "../../shaders/qwen4/qw4_nd16.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace dynamo;
using namespace dynamo::qwen4;

namespace {

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                                 \
    } while (0)

#define CHECK_OK(expr)                                                                    \
    do {                                                                                  \
        ++g_checks;                                                                       \
        const Status _s = (expr);                                                         \
        if (!_s.ok()) {                                                                   \
            ++g_fail;                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr,     \
                         _s.message.c_str());                                             \
        }                                                                                 \
    } while (0)

inline uint16_t f32_to_bf16_u16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_u16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16_u16(float x) noexcept {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

inline float f16_u16_to_f32(uint16_t u) noexcept {
    _Float16 h{};
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int8_t splitmix_sign(uint64_t seed, uint32_t idx) noexcept {
    return (splitmix64(seed + uint64_t(idx)) >> 63) ? int8_t(-1) : int8_t(1);
}

void fwht128_f64(double* v) noexcept {
    for (uint32_t stride = 1u; stride < 128u; stride <<= 1u) {
        for (uint32_t base = 0u; base < 128u; base += stride * 2u) {
            for (uint32_t j = 0u; j < stride; ++j) {
                const double a = v[base + j];
                const double b = v[base + stride + j];
                v[base + j] = a + b;
                v[base + stride + j] = a - b;
            }
        }
    }
}

double gamma_q(double a, double x) {
    if (!(x > 0.0)) return 1.0;
    const double lg = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, del = 1.0 / a, sum = del;
        for (int n = 0; n < 100000; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
        }
        return std::max(0.0, 1.0 - sum * std::exp(-x + a * std::log(x) - lg));
    }
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / kTiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 100000; ++i) {
        const double an = -double(i) * (double(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) d = kTiny;
        c = b + an / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return std::exp(-x + a * std::log(x) - lg) * h;
}

double chi2_pvalue(const std::vector<uint64_t>& obs, const std::vector<double>& prob) {
    double n = 0.0, psum = 0.0;
    for (uint64_t o : obs) n += double(o);
    for (double p : prob) psum += p;
    double stat = 0.0;
    uint32_t bins = 0;
    for (size_t i = 0; i < obs.size(); ++i) {
        if (!(prob[i] > 0.0)) {
            if (obs[i] > 0) return 0.0;
            continue;
        }
        const double e = n * prob[i] / psum;
        const double d = double(obs[i]) - e;
        stat += (d * d) / e;
        ++bins;
    }
    if (bins <= 1u) return 1.0;
    return gamma_q(0.5 * double(bins - 1u), 0.5 * stat);
}

struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> s;
    Qwen4Kernels                        k;
};

bool open_gpu(Gpu* g) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    EngineConfig ec;
    if (!load_qwen4_metallib(*g->dev, ec).ok()) return false;
    if (!MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok()) return false;
    if (!g->k.init(*g->dev).ok()) return false;
    return g->k.init_tree16(*g->dev).ok();
}

// ---------------------------------------------------------------------------------------------------------
// P1c CPU tests: TreePlan + greedy 0-bit + 10^6 multi-branch Mode B RRS
// ---------------------------------------------------------------------------------------------------------
void test_p1c_tree_verify() {
    // 1. Validation & error rejections
    {
        TreePlan p{};
        int32_t toks[4] = {10, 20, 30, 40};
        int8_t pars[4]  = {-1, 0, 1, 0};
        CHECK_OK(build_tree_plan_branched(toks, pars, 4, &p));
        CHECK(p.R == 4 && p.is_tree == 1 && p.trunk_leaf == 2);
        CHECK(p.ancestor_mask[2] == 0b0111u && p.ancestor_mask[3] == 0b1001u);

        // Non-DFS order (reopen node 0 after descending into branch 3 under node 1) -> must reject
        int8_t bad_dfs[5] = {-1, 0, 1, 0, 1};
        int32_t bad_tok[5] = {1, 2, 3, 4, 5};
        TreePlan bp{};
        CHECK(!build_tree_plan_branched(bad_tok, bad_dfs, 5, &bp).ok());
    }

    // 2. Greedy tree verify parity across random trees (R = 2..16)
    std::mt19937_64 rng(20261207ULL);
    for (int trial = 0; trial < 50; ++trial) {
        const uint32_t R = 2u + static_cast<uint32_t>(rng() % 15u);
        std::vector<int32_t> toks(R);
        std::vector<int8_t> pars(R, -1);
        toks[0] = 100;
        // Generate valid DFS-preorder branched tree with <= 3 branch points
        std::vector<std::vector<uint32_t>> ch(R);
        uint32_t next_id = 1u;
        uint32_t branch_pts = 0u;
        auto gen = [&](auto& self, uint32_t u, uint32_t budget) -> void {
            if (next_id >= R || budget == 0u) return;
            uint32_t n_ch = 1u;
            if (branch_pts < kMaxTreeBranchPoints && budget >= 2u && (rng() % 3u) == 0u) {
                n_ch = 2u;
                ++branch_pts;
            }
            for (uint32_t c = 0; c < n_ch && next_id < R; ++c) {
                uint32_t cid = next_id++;
                pars[cid] = static_cast<int8_t>(u);
                toks[cid] = 200 + int32_t(cid);
                ch[u].push_back(cid);
                uint32_t sub = (c + 1u == n_ch) ? (R - next_id) : std::min<uint32_t>(1u, R - next_id);
                self(self, cid, sub);
            }
        };
        gen(gen, 0u, R - 1u);

        TreePlan plan{};
        CHECK_OK(build_tree_plan_branched(toks.data(), pars.data(), next_id, &plan));

        // Construct target_argmax for each node: pick either one of its children or a fresh token 999+u
        std::vector<int32_t> targ(plan.R);
        for (uint32_t u = 0; u < plan.R; ++u) {
            if (plan.child_count[u] > 0u && (rng() % 3u) != 0u) {
                const uint32_t idx = static_cast<uint32_t>(rng() % plan.child_count[u]);
                targ[u] = plan.token_ids[plan.children[u][idx]];
            } else {
                targ[u] = 900 + int32_t(u);
            }
        }
        TreeVerifyOutcome out{};
        CHECK_OK(tree_verify_greedy(plan, targ.data(), 2000u, &out));

        // Walk expected oracle
        uint32_t cur = 0u;
        std::vector<int32_t> exp_toks;
        while (true) {
            int32_t nt = targ[cur];
            exp_toks.push_back(nt);
            int32_t match = -1;
            for (uint32_t j = 0; j < plan.child_count[cur]; ++j) {
                if (plan.token_ids[plan.children[cur][j]] == nt) {
                    match = plan.children[cur][j];
                    break;
                }
            }
            if (match < 0) break;
            cur = static_cast<uint32_t>(match);
        }
        CHECK(out.emitted_count == exp_toks.size());
        CHECK(out.used_trunk_fast_flip == (out.accepted_nodes[out.chain_len - 1u] == plan.trunk_leaf));
        for (uint32_t i = 0; i < out.emitted_count; ++i) {
            CHECK(out.emitted_tokens[i] == exp_toks[i]);
        }
    }

    // 3. P1c: 10^6 unbiased Mode B multi-branch RRS chi-squared test (m=3 children at root + secondary depth)
    {
        constexpr uint32_t V = 8u;
        const std::vector<double> p0_d = {0.28, 0.22, 0.16, 0.12, 0.09, 0.06, 0.04, 0.03};
        const std::vector<double> q0_d = {0.10, 0.25, 0.05, 0.20, 0.15, 0.10, 0.10, 0.05};
        std::vector<float> p_rows(4u * V, 0.0f);
        std::vector<float> q0_f(V), q_alt(V);
        for (uint32_t i = 0; i < V; ++i) {
            p_rows[i] = float(p0_d[i]);
            q0_f[i] = float(q0_d[i]);
            q_alt[i] = 1.0f / float(V);
        }

        // Fixed dummy p for leaf nodes 1,2,3 (only verify marginal of emitted_tokens[0] at node 0!)
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t i = 0; i < V; ++i) p_rows[size_t(u) * V + i] = float(p0_d[i]);
        }

        DraftQ q_nodes[4]{};
        for (uint32_t u = 0; u < 4u; ++u) {
            q_nodes[u].kind = DraftQ::Kind::Dense;
            q_nodes[u].dense = (u == 0u) ? q0_f.data() : q_alt.data();
        }

        std::vector<uint64_t> counts(V, 0ULL);
        std::vector<float> scratch;
        constexpr uint64_t N = 1000000ULL;
        for (uint64_t t = 0; t < N; ++t) {
            // Sample 3 distinct children without replacement from q0_d
            double rem[V];
            double rsum = 1.0;
            for (uint32_t i = 0; i < V; ++i) rem[i] = q0_d[i];
            int32_t c_tok[3]{};
            for (int j = 0; j < 3; ++j) {
                double u = double(splitmix64(t * 7ULL + uint64_t(j)) >> 11) * 0x1p-53 * rsum;
                double acc = 0.0;
                int32_t pick = 0;
                for (uint32_t i = 0; i < V; ++i) {
                    if (!(rem[i] > 0.0)) continue;
                    acc += rem[i];
                    pick = static_cast<int32_t>(i);
                    if (acc > u) break;
                }
                c_tok[j] = pick;
                rsum -= rem[pick];
                rem[pick] = 0.0;
            }
            int32_t toks[4] = {0, c_tok[0], c_tok[1], c_tok[2]};
            int8_t  pars[4] = {-1, 0, 0, 0};
            TreePlan plan{};
            CHECK_OK(build_tree_plan_branched(toks, pars, 4, &plan));
            TreeVerifyOutcome out{};
            CHECK_OK(tree_verify_mode_b_rrs(plan, p_rows.data(), V, q_nodes, 0xCAFEBABE00000001ULL + t, 100u,
                                            &scratch, &out));
            counts[out.emitted_tokens[0]] += 1ULL;
        }
        const double pval = chi2_pvalue(counts, p0_d);
        std::vector<double> wrong_p = {0.5, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05};
        const double bad_pval = chi2_pvalue(counts, wrong_p);
        std::printf("[p1c] tree_verify_mode_b_rrs 1M draws (3-branch): p=%.6f (wrong p=%.3e)\n", pval, bad_pval);
        CHECK(pval >= 1e-3);
        CHECK(bad_pval < 1e-6);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Quantize helper in C++ (matches tools/train/nax_draft16/qat.py bit-for-bit)
// ---------------------------------------------------------------------------------------------------------
struct QuantizedMat {
    std::vector<uint8_t>  packed;     // [N, K/2]
    std::vector<uint16_t> scales;     // [N, K/128]
    std::vector<float>    w_deq;      // [N, K] dequantized rotated weights
    uint64_t              seed = 0;
    uint32_t              sign_mode = 2;
    bool                  scale_bf16 = false;
    bool                  rotate = true;
};

QuantizedMat quantize_wht_i4(const std::vector<float>& w, uint32_t N, uint32_t K, uint64_t seed, uint32_t sign_mode,
                             bool scale_bf16, bool rotate) {
    QuantizedMat m;
    m.seed = seed;
    m.sign_mode = sign_mode;
    m.scale_bf16 = scale_bf16;
    m.rotate = rotate;
    m.packed.assign(size_t(N) * (K / 2u), 0);
    const uint32_t KG = K / 128u;
    m.scales.assign(size_t(N) * KG, 0);
    m.w_deq.assign(size_t(N) * K, 0.0f);

    for (uint32_t n = 0; n < N; ++n) {
        std::vector<double> wr(K);
        for (uint32_t k = 0; k < K; ++k) {
            const double sgn = (sign_mode == 2u) ? double(splitmix_sign(seed, k)) : 1.0;
            wr[k] = double(w[size_t(n) * K + k]) * sgn;
        }
        if (rotate) {
            for (uint32_t g = 0; g < KG; ++g) {
                fwht128_f64(&wr[g * 128u]);
                for (uint32_t i = 0; i < 128u; ++i) wr[g * 128u + i] /= 128.0;
            }
        }
        for (uint32_t g = 0; g < KG; ++g) {
            double mx = 0.0;
            for (uint32_t i = 0; i < 128u; ++i) mx = std::max(mx, std::fabs(wr[g * 128u + i]));
            const float sr = std::max(float(mx / 7.0), 1e-8f);
            const uint16_t su = scale_bf16 ? f32_to_bf16_u16(sr) : f32_to_f16_u16(sr);
            const float sq = scale_bf16 ? bf16_u16_to_f32(su) : f16_u16_to_f32(su);
            m.scales[size_t(n) * KG + g] = su;
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint32_t k = g * 128u + i;
                int q = int(std::llrint(wr[k] / double(sq)));
                q = std::max(-8, std::min(7, q));
                m.w_deq[size_t(n) * K + k] = float(q) * sq;
                const uint8_t nib = static_cast<uint8_t>(q & 0xF);
                const size_t bi = size_t(n) * (K / 2u) + (k >> 1u);
                if ((k & 1u) == 0u) m.packed[bi] = nib;
                else m.packed[bi] |= uint8_t(nib << 4);
            }
        }
    }
    return m;
}

std::vector<float> oracle_q4_linear(const std::vector<uint16_t>& x_bf, const QuantizedMat& qm, uint32_t M, uint32_t N,
                                    uint32_t K) {
    std::vector<float> y(size_t(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> ax(K);
        for (uint32_t k = 0; k < K; ++k) {
            const double sgn = (qm.sign_mode == 2u) ? double(splitmix_sign(qm.seed, k)) : 1.0;
            ax[k] = double(bf16_u16_to_f32(x_bf[size_t(m) * K + k])) * (qm.rotate ? sgn : 1.0);
        }
        if (qm.rotate) {
            for (uint32_t g = 0; g < K / 128u; ++g) fwht128_f64(&ax[g * 128u]);
            for (uint32_t k = 0; k < K; ++k) {
                ax[k] = double(bf16_u16_to_f32(f32_to_bf16_u16(float(ax[k]))));
            }
        }
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += ax[k] * double(qm.w_deq[size_t(n) * K + k]);
            y[size_t(m) * N + n] = float(acc);
        }
    }
    return y;
}

// ---------------------------------------------------------------------------------------------------------
// G0 GPU tests: qw4_nd16_gemm_nax_i4 + elementwise/norm/shortlist
// ---------------------------------------------------------------------------------------------------------
void test_g0_nd16_kernels(Gpu& g) {
    MetalPipeline p_gemm, p_top2;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_gemm_nax_i4", &p_gemm));
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_shortlist_top2", &p_top2));

    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 0.5f);

    struct Case {
        uint32_t M, N, K;
        bool     fused;
        bool     bf16_scale;
        bool     out_f32;
        bool     residual;
    };
    const std::vector<Case> cases = {
        {16, 256, 512, true,  false, true,  false}, // interior FUSED + F16 + OUT_F32
        {16, 256, 512, true,  true,  false, false}, // interior FUSED + BF16 + OUT_BF16
        {16, 256, 512, false, false, false, true},  // interior A_BF16 + F16 + RESIDUAL
        {7,  100, 256, true,  false, true,  false}, // edge tile (M=7, N=100) FUSED + OUT_F32
        {13, 192, 384, true,  true,  false, true},  // edge M=13, N=192 FUSED + BF16 + RESIDUAL
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& tc = cases[ci];
        std::vector<float> w_raw(size_t(tc.N) * tc.K);
        for (float& v : w_raw) v = norm(rng);
        QuantizedMat qm = quantize_wht_i4(w_raw, tc.N, tc.K, 0xABC0ULL + ci, 2u, tc.bf16_scale, tc.fused);

        std::vector<uint16_t> x_bf(size_t(tc.M) * tc.K);
        for (uint16_t& v : x_bf) v = f32_to_bf16_u16(norm(rng));

        std::vector<uint16_t> y_init(size_t(tc.M) * tc.N, 0);
        if (tc.residual) {
            for (uint16_t& v : y_init) v = f32_to_bf16_u16(norm(rng));
        }

        MetalBuffer bw, bs, bx, by;
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(qm.packed.size(), 128), 128, &bw));
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(qm.scales.size() * 2, 128), 128, &bs));
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(x_bf.size() * 2, 128), 128, &bx));
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(size_t(tc.M) * tc.N * (tc.out_f32 ? 4 : 2), 128), 128, &by));
        std::memcpy(bw.host_ptr, qm.packed.data(), qm.packed.size());
        std::memcpy(bs.host_ptr, qm.scales.data(), qm.scales.size() * 2);
        std::memcpy(bx.host_ptr, x_bf.data(), x_bf.size() * 2);
        if (tc.residual) std::memcpy(by.host_ptr, y_init.data(), y_init.size() * 2);

        struct alignas(16) Params {
            uint32_t M, N, K, x_stride, y_stride, mode, amode, sign_mode, seed_lo, seed_hi, p0, p1;
        } p{};
        p.M = tc.M; p.N = tc.N; p.K = tc.K;
        p.x_stride = tc.K; p.y_stride = tc.N;
        p.mode = (tc.out_f32 ? 1u : 0u) | (tc.residual ? 2u : 0u) | (tc.bf16_scale ? 4u : 0u);
        p.amode = tc.fused ? 1u : 0u;
        p.sign_mode = 2u;
        p.seed_lo = static_cast<uint32_t>(qm.seed & 0xFFFFFFFFull);
        p.seed_hi = static_cast<uint32_t>(qm.seed >> 32);

        CHECK_OK(g.s->begin_frame());
        const std::array<BufferView, 5> bufs = {bw.view(), bs.view(), bx.view(), BufferView{}, by.view()};
        g.s->dispatch_threadgroups(p_gemm, (tc.N + 63u) / 64u, (tc.M + 15u) / 16u, 1u, 128u, 1u, 1u, bufs.data(),
                                   5u, &p, sizeof(p), tc.fused ? (16u * 128u * 2u) : 0u);
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));

        std::vector<float> ref = oracle_q4_linear(x_bf, qm, tc.M, tc.N, tc.K);
        if (tc.residual) {
            for (size_t i = 0; i < ref.size(); ++i) {
                ref[i] = bf16_u16_to_f32(f32_to_bf16_u16(bf16_u16_to_f32(y_init[i]) + bf16_u16_to_f32(f32_to_bf16_u16(ref[i]))));
            }
        }
        double num = 0.0, den = 0.0, max_abs = 0.0, ref_max = 1.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float got = tc.out_f32 ? static_cast<const float*>(by.host_ptr)[i]
                                         : bf16_u16_to_f32(static_cast<const uint16_t*>(by.host_ptr)[i]);
            const double d = std::fabs(double(got) - double(ref[i]));
            num += d * d;
            den += double(ref[i]) * double(ref[i]);
            max_abs = std::max(max_abs, d);
            ref_max = std::max(ref_max, std::fabs(double(ref[i])));
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        std::printf("[g0] nd16_nax M=%u N=%u K=%u fused=%d bf16_s=%d -> rel_l2=%.3e max_abs=%.3e\n", tc.M, tc.N, tc.K,
                    int(tc.fused), int(tc.bf16_scale), rel_l2, max_abs);
        CHECK(rel_l2 <= 2e-3);
        CHECK(max_abs <= 1.5e-2 * ref_max);
    }

    // qw4_nd16_wht128_rows + qw4_nd16_gemm_nax_i4_sg32 / _sg128 fast path G0 parity
    {
        MetalPipeline p_wht, p_sg32, p_sg128;
        CHECK_OK(g.dev->get_pipeline("qw4_nd16_wht128_rows", &p_wht));
        CHECK_OK(g.dev->get_pipeline("qw4_nd16_gemm_nax_i4_sg32", &p_sg32));
        CHECK_OK(g.dev->get_pipeline("qw4_nd16_gemm_nax_i4_sg128", &p_sg128));

        for (bool use_sg128 : {false, true}) {
            const uint32_t M = use_sg128 ? 16u : 13u;
            const uint32_t N = use_sg128 ? 384u : 100u;
            const uint32_t K = 512u;
            std::vector<float> w_raw(size_t(N) * K);
            for (float& v : w_raw) v = norm(rng);
            QuantizedMat qm = quantize_wht_i4(w_raw, N, K, use_sg128 ? 0xBEEF2ULL : 0xBEEF1ULL, 2u, use_sg128, true);

            std::vector<uint16_t> x_bf(size_t(M) * K);
            for (uint16_t& v : x_bf) v = f32_to_bf16_u16(norm(rng));
            std::vector<uint16_t> y_init(size_t(M) * N);
            for (uint16_t& v : y_init) v = f32_to_bf16_u16(norm(rng));

            MetalBuffer bw, bs, bx, brot, by;
            CHECK_OK(g.dev->alloc_shared(std::max<size_t>(qm.packed.size(), 128), 128, &bw));
            CHECK_OK(g.dev->alloc_shared(std::max<size_t>(qm.scales.size() * 2, 128), 128, &bs));
            CHECK_OK(g.dev->alloc_shared(std::max<size_t>(x_bf.size() * 2, 128), 128, &bx));
            CHECK_OK(g.dev->alloc_shared(std::max<size_t>(x_bf.size() * 2, 128), 128, &brot));
            CHECK_OK(g.dev->alloc_shared(std::max<size_t>(size_t(M) * N * (use_sg128 ? 2 : 4), 128), 128, &by));
            std::memcpy(bw.host_ptr, qm.packed.data(), qm.packed.size());
            std::memcpy(bs.host_ptr, qm.scales.data(), qm.scales.size() * 2);
            std::memcpy(bx.host_ptr, x_bf.data(), x_bf.size() * 2);
            if (use_sg128) std::memcpy(by.host_ptr, y_init.data(), y_init.size() * 2);

            struct alignas(16) WhtP { uint32_t rows, cols, xs, os, sm, sl, sh, p0; } wp{
                M, K, K, K, 2u, static_cast<uint32_t>(qm.seed & 0xFFFFFFFFull), static_cast<uint32_t>(qm.seed >> 32), 0u};
            struct alignas(16) GemmP { uint32_t M, N, K, xs, ys, mode, am, sm, sl, sh, p0, p1; } gp{};
            gp.M = M; gp.N = N; gp.K = K; gp.xs = K; gp.ys = N;
            gp.mode = use_sg128 ? (2u | 4u) : 1u; // sg128: BF16 scale + RESIDUAL; sg32: F16 scale + OUT_F32

            CHECK_OK(g.s->begin_frame());
            const std::array<BufferView, 3> wb = {bx.view(), BufferView{}, brot.view()};
            g.s->dispatch_threadgroups(p_wht, K / 128u, M, 1u, 32u, 1u, 1u, wb.data(), 3u, &wp, sizeof(wp), 0u);
            g.s->stage_barrier();
            const std::array<BufferView, 4> gb = {bw.view(), bs.view(), brot.view(), by.view()};
            if (use_sg128) {
                g.s->dispatch_threadgroups(p_sg128, (N + 127u) / 128u, (M + 15u) / 16u, 1u, 128u, 1u, 1u, gb.data(),
                                           4u, &gp, sizeof(gp), 0u);
            } else {
                g.s->dispatch_threadgroups(p_sg32, (N + 31u) / 32u, (M + 15u) / 16u, 1u, 32u, 1u, 1u, gb.data(), 4u,
                                           &gp, sizeof(gp), 0u);
            }
            uint64_t ev = 0;
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));

            std::vector<float> ref = oracle_q4_linear(x_bf, qm, M, N, K);
            if (use_sg128) {
                for (size_t i = 0; i < ref.size(); ++i) {
                    ref[i] = bf16_u16_to_f32(f32_to_bf16_u16(bf16_u16_to_f32(y_init[i]) + bf16_u16_to_f32(f32_to_bf16_u16(ref[i]))));
                }
            }
            double num = 0.0, den = 0.0, max_abs = 0.0, ref_max = 1.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float got = use_sg128 ? bf16_u16_to_f32(static_cast<const uint16_t*>(by.host_ptr)[i])
                                            : static_cast<const float*>(by.host_ptr)[i];
                const double d = std::fabs(double(got) - double(ref[i]));
                num += d * d;
                den += double(ref[i]) * double(ref[i]);
                max_abs = std::max(max_abs, d);
                ref_max = std::max(ref_max, std::fabs(double(ref[i])));
            }
            const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
            std::printf("[g0] nd16_%s M=%u N=%u K=%u -> rel_l2=%.3e max_abs=%.3e\n", use_sg128 ? "sg128" : "sg32", M, N,
                        K, rel_l2, max_abs);
            CHECK(rel_l2 <= 2e-3);
            CHECK(max_abs <= 1.5e-2 * ref_max);
        }
    }

    // shortlist_top2 tie-break + softmax oracle check
    {
        constexpr uint32_t R = 4u, Vs = 300u;
        MetalBuffer blog, blut, bids, bprobs;
        CHECK_OK(g.dev->alloc_shared(R * Vs * sizeof(float), 128, &blog));
        CHECK_OK(g.dev->alloc_shared(Vs * sizeof(uint32_t), 128, &blut));
        CHECK_OK(g.dev->alloc_shared(R * 2u * sizeof(int32_t), 128, &bids));
        CHECK_OK(g.dev->alloc_shared(R * 2u * sizeof(float), 128, &bprobs));
        auto* lp  = static_cast<float*>(blog.host_ptr);
        auto* lut = static_cast<uint32_t*>(blut.host_ptr);
        for (uint32_t i = 0; i < Vs; ++i) lut[i] = 1000u + i * 3u;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t i = 0; i < Vs; ++i) lp[r * Vs + i] = -5.0f + 0.01f * float(i);
            // Force exact tie at row 0: shortlist indices 42 and 211 both have logit 8.0 -> lowest index 42 wins!
            if (r == 0u) {
                lp[r * Vs + 211u] = 8.0f;
                lp[r * Vs + 42u]  = 8.0f;
            } else {
                lp[r * Vs + 10u + r] = 6.0f;
                lp[r * Vs + 20u + r] = 5.0f;
            }
        }
        struct alignas(16) Sp { uint32_t rows, V_s, logits_stride, pad; } sp{R, Vs, Vs, 0};
        CHECK_OK(g.s->begin_frame());
        const std::array<BufferView, 4> bufs = {blog.view(), blut.view(), bids.view(), bprobs.view()};
        g.s->dispatch_threadgroups(p_top2, R, 1u, 1u, 256u, 1u, 1u, bufs.data(), 4u, &sp, sizeof(sp), 0u);
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
        const auto* idp = static_cast<const int32_t*>(bids.host_ptr);
        const auto* prp = static_cast<const float*>(bprobs.host_ptr);
        CHECK(idp[0] == int32_t(lut[42]));
        CHECK(idp[1] == int32_t(lut[211]));
        CHECK(std::fabs(prp[0] - prp[1]) < 1e-6f);
        CHECK(idp[2] == int32_t(lut[11]) && idp[3] == int32_t(lut[21]));
    }
}

// ---------------------------------------------------------------------------------------------------------
// P2c GPU tests: 20 random R<=16 branched trees -> 0-bit parity vs sequential R=1 runs
// ---------------------------------------------------------------------------------------------------------
void test_p2c_tree_gpu_parity(Gpu& g) {
    constexpr uint32_t hk = 2u, hv = 4u;
    constexpr uint32_t C_gdn = 2u * hk * QW4_GDN_DK + hv * QW4_GDN_DV; // 1024
    constexpr uint32_t C_ple = 1024u;
    constexpr uint32_t trb   = gdn_tape_row_bytes(hk, hv);
    constexpr uint64_t sbytes = uint64_t(hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;

    std::mt19937 rng(98765u);
    auto fill_bf = [&](void* ptr, size_t n, float scale) {
        std::normal_distribution<float> d(0.0f, scale);
        auto* p = static_cast<uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16_u16(d(rng));
    };
    auto fill_f32 = [&](void* ptr, size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        auto* p = static_cast<float*>(ptr);
        for (size_t i = 0; i < n; ++i) p[i] = d(rng);
    };

    MetalBuffer b_init_s, b_init_conv, b_w_conv, b_qkv, b_conv_y, b_beta, b_g;
    MetalBuffer b_tree_out, b_tree_s_out, b_tape, b_replay_s_out, b_ring_out;
    MetalBuffer b_seq_s[2], b_seq_conv[2], b_seq_qkv, b_seq_y, b_seq_out, b_seq_beta, b_seq_g;
    MetalBuffer b_ple_gn, b_ple_ring_in, b_ple_w, b_ple_g, b_ple_x_tree, b_ple_x_seq, b_ple_out_t, b_ple_out_s, b_ple_ring_seq[2];

    CHECK_OK(g.dev->alloc_shared(sbytes, 128, &b_init_s));
    CHECK_OK(g.dev->alloc_shared(3u * C_gdn * 2u, 128, &b_init_conv));
    CHECK_OK(g.dev->alloc_shared(C_gdn * 4u * 2u, 128, &b_w_conv));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_gdn * 2u, 128, &b_qkv));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_gdn * 2u, 128, &b_conv_y));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * hv * 4u, 128, &b_beta));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * hv * 4u, 128, &b_g));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * hv * QW4_GDN_DV * 2u, 128, &b_tree_out));
    CHECK_OK(g.dev->alloc_shared(sbytes, 128, &b_tree_s_out));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * trb, 128, &b_tape));
    CHECK_OK(g.dev->alloc_shared(sbytes, 128, &b_replay_s_out));
    CHECK_OK(g.dev->alloc_shared(3u * C_gdn * 2u, 128, &b_ring_out));
    for (int i = 0; i < 2; ++i) {
        CHECK_OK(g.dev->alloc_shared(sbytes, 128, &b_seq_s[i]));
        CHECK_OK(g.dev->alloc_shared(3u * C_gdn * 2u, 128, &b_seq_conv[i]));
        CHECK_OK(g.dev->alloc_shared(QW4_PLE_CONV_LAGS * C_ple * 2u, 128, &b_ple_ring_seq[i]));
    }
    CHECK_OK(g.dev->alloc_shared(C_gdn * 2u, 128, &b_seq_qkv));
    CHECK_OK(g.dev->alloc_shared(C_gdn * 2u, 128, &b_seq_y));
    CHECK_OK(g.dev->alloc_shared(hv * QW4_GDN_DV * 2u, 128, &b_seq_out));
    CHECK_OK(g.dev->alloc_shared(hv * 4u, 128, &b_seq_beta));
    CHECK_OK(g.dev->alloc_shared(hv * 4u, 128, &b_seq_g));

    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_ple * 2u, 128, &b_ple_gn));
    CHECK_OK(g.dev->alloc_shared(QW4_PLE_CONV_LAGS * C_ple * 2u, 128, &b_ple_ring_in));
    CHECK_OK(g.dev->alloc_shared(C_ple * 4u * 2u, 128, &b_ple_w));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_ple * 2u, 128, &b_ple_g));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_ple * 2u, 128, &b_ple_x_tree));
    CHECK_OK(g.dev->alloc_shared(C_ple * 2u, 128, &b_ple_x_seq));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * C_ple * 2u, 128, &b_ple_out_t));
    CHECK_OK(g.dev->alloc_shared(C_ple * 2u, 128, &b_ple_out_s));

    for (int t = 0; t < 20; ++t) {
        const uint32_t R = 2u + (rng() % 15u);
        std::vector<int8_t> pars(R, -1);
        std::vector<int32_t> toks(R, 100);
        uint32_t next_id = 1u, bpts = 0u;
        auto gen = [&](auto& self, uint32_t u, uint32_t budget) -> void {
            if (next_id >= R || budget == 0u) return;
            uint32_t nc = (bpts < 3u && budget >= 2u && (rng() % 2u) == 0u) ? (++bpts, 2u) : 1u;
            for (uint32_t c = 0; c < nc && next_id < R; ++c) {
                uint32_t cid = next_id++;
                pars[cid] = static_cast<int8_t>(u);
                toks[cid] = 200 + int32_t(cid);
                self(self, cid, (c + 1u == nc) ? (R - next_id) : std::min<uint32_t>(2u, R - next_id));
            }
        };
        gen(gen, 0u, R - 1u);
        TreePlan plan{};
        CHECK_OK(build_tree_plan_branched(toks.data(), pars.data(), next_id, &plan));

        fill_f32(b_init_s.host_ptr, sbytes / 4u, -0.3f, 0.3f);
        fill_bf(b_init_conv.host_ptr, 3u * C_gdn, 0.4f);
        fill_bf(b_w_conv.host_ptr, C_gdn * 4u, 0.25f);
        fill_bf(b_qkv.host_ptr, size_t(plan.R) * C_gdn, 0.3f);
        fill_f32(b_beta.host_ptr, size_t(plan.R) * hv, 0.05f, 0.9f);
        fill_f32(b_g.host_ptr, size_t(plan.R) * hv, -0.8f, -0.02f);

        std::vector<uint16_t> ple_x_orig(size_t(plan.R) * C_ple);
        fill_bf(ple_x_orig.data(), ple_x_orig.size(), 0.3f);
        std::memcpy(b_ple_x_tree.host_ptr, ple_x_orig.data(), ple_x_orig.size() * 2u);
        fill_bf(b_ple_gn.host_ptr, size_t(plan.R) * C_ple, 0.3f);
        fill_bf(b_ple_ring_in.host_ptr, QW4_PLE_CONV_LAGS * C_ple, 0.3f);
        fill_bf(b_ple_w.host_ptr, C_ple * 4u, 0.25f);
        fill_bf(b_ple_g.host_ptr, size_t(plan.R) * C_ple, 0.3f);

        // Run tree kernels once
        CHECK_OK(g.s->begin_frame());
        {
            Qwen4Kernels::GdnConvTreeArgs gc{};
            gc.mixed = b_qkv.view(); gc.state_in = b_init_conv.view(); gc.w = b_w_conv.view(); gc.y = b_conv_y.view();
            gc.rows = plan.R; gc.channels = C_gdn;
            std::memcpy(gc.parent.data(), plan.parent, kMaxTreeRows);
            CHECK_OK(g.k.gdn_conv_tree(*g.s, gc));
            g.s->stage_barrier();

            Qwen4Kernels::GdnRecurrentTreeArgs gr{};
            gr.qkv = b_conv_y.view(); gr.beta = b_beta.view(); gr.g = b_g.view();
            gr.state_in = b_init_s.view(); gr.out = b_tree_out.view(); gr.state_out = b_tree_s_out.view();
            gr.tape = b_tape.view(); gr.rows = plan.R; gr.hv = hv; gr.hk = hk;
            gr.tape_row_bytes = trb; gr.trunk_leaf = plan.trunk_leaf; gr.write_tape = true;
            std::memcpy(gr.parent.data(), plan.parent, kMaxTreeRows);
            CHECK_OK(g.k.gdn_recurrent_tree(*g.s, gr));

            Qwen4Kernels::PleConvTreeArgs pc{};
            pc.gn = b_ple_gn.view(); pc.ring_in = b_ple_ring_in.view(); pc.w = b_ple_w.view();
            pc.g = b_ple_g.view(); pc.x = b_ple_x_tree.view(); pc.ple_out = b_ple_out_t.view();
            pc.rows = plan.R; pc.channels = C_ple; pc.write_ple = true;
            std::memcpy(pc.parent.data(), plan.parent, kMaxTreeRows);
            CHECK_OK(g.k.ple_conv_tree(*g.s, pc));
        }
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));

        // Verify EVERY node u's GDN output, PLE output, GDN replay state, and ring commit against sequential R=1 calls
        for (uint32_t u = 0; u < plan.R; ++u) {
            std::vector<uint8_t> path;
            for (int cur = int(u); cur >= 0; cur = plan.parent[cur]) path.push_back(uint8_t(cur));
            std::reverse(path.begin(), path.end());

            std::memcpy(b_seq_s[0].host_ptr, b_init_s.host_ptr, sbytes);
            std::memcpy(b_seq_conv[0].host_ptr, b_init_conv.host_ptr, 3u * C_gdn * 2u);
            std::memcpy(b_ple_ring_seq[0].host_ptr, b_ple_ring_in.host_ptr, QW4_PLE_CONV_LAGS * C_ple * 2u);
            int cur_half = 0;
            for (size_t step = 0; step < path.size(); ++step) {
                const uint32_t node = path[step];
                const int nxt = cur_half ^ 1;
                std::memcpy(b_seq_qkv.host_ptr, static_cast<const uint8_t*>(b_qkv.host_ptr) + size_t(node) * C_gdn * 2u,
                            C_gdn * 2u);
                std::memcpy(b_seq_beta.host_ptr, static_cast<const float*>(b_beta.host_ptr) + size_t(node) * hv,
                            hv * 4u);
                std::memcpy(b_seq_g.host_ptr, static_cast<const float*>(b_g.host_ptr) + size_t(node) * hv, hv * 4u);
                std::memcpy(b_ple_x_seq.host_ptr, &ple_x_orig[size_t(node) * C_ple], C_ple * 2u);

                CHECK_OK(g.s->begin_frame());
                {
                    GdnConvArgs gc{};
                    gc.mixed = b_seq_qkv.view(); gc.state_in = b_seq_conv[cur_half].view(); gc.w = b_w_conv.view();
                    gc.y = b_seq_y.view(); gc.state_out = b_seq_conv[nxt].view(); gc.rows = 1u; gc.channels = C_gdn;
                    CHECK_OK(g.k.gdn_conv(*g.s, gc));
                    g.s->stage_barrier();

                    GdnRecurrentArgs gr{};
                    gr.qkv = b_seq_y.view(); gr.beta = b_seq_beta.view(); gr.g = b_seq_g.view();
                    gr.state_in = b_seq_s[cur_half].view(); gr.state_out = b_seq_s[nxt].view();
                    gr.out = b_seq_out.view(); gr.rows = 1u; gr.hv = hv; gr.hk = hk; gr.write_out = true;
                    CHECK_OK(g.k.gdn_recurrent(*g.s, gr));

                    PleConvArgs pc{};
                    pc.gn = b_ple_gn.view(size_t(node) * C_ple * 2u, C_ple * 2u);
                    pc.ring_in = b_ple_ring_seq[cur_half].view();
                    pc.w = b_ple_w.view();
                    pc.g = b_ple_g.view(size_t(node) * C_ple * 2u, C_ple * 2u);
                    pc.x = b_ple_x_seq.view();
                    pc.ple_out = b_ple_out_s.view();
                    pc.ring_out = b_ple_ring_seq[nxt].view();
                    pc.rows = 1u; pc.channels = C_ple; pc.write_ple = true;
                    CHECK_OK(g.k.ple_conv(*g.s, pc));
                }
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));
                cur_half = nxt;
            }

            // Replay tree chain & ring commit tree
            CHECK_OK(g.s->begin_frame());
            {
                Qwen4Kernels::GdnReplayTreeArgs rpa{};
                rpa.tape = b_tape.view(); rpa.state_in = b_init_s.view(); rpa.state_out = b_replay_s_out.view();
                rpa.chain_len = static_cast<uint32_t>(path.size()); rpa.hv = hv; rpa.hk = hk; rpa.tape_row_bytes = trb;
                std::memcpy(rpa.chain.data(), path.data(), path.size());
                CHECK_OK(g.k.gdn_replay_tree(*g.s, rpa));

                Qwen4Kernels::RingCommitTreeArgs rca{};
                rca.old_state = b_init_conv.view(); rca.rows = b_qkv.view(); rca.new_state = b_ring_out.view();
                rca.lags = 3u; rca.channels = C_gdn; rca.accepted = static_cast<uint32_t>(path.size());
                rca.src_row_bytes = C_gdn * 2u; rca.src_off_bytes = 0u;
                std::memcpy(rca.chain.data(), path.data(), path.size());
                CHECK_OK(g.k.ring_commit_tree(*g.s, rca));
            }
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));

            const uint8_t* t_out = static_cast<const uint8_t*>(b_tree_out.host_ptr) + size_t(u) * hv * QW4_GDN_DV * 2u;
            CHECK(std::memcmp(t_out, b_seq_out.host_ptr, hv * QW4_GDN_DV * 2u) == 0);
            CHECK(std::memcmp(b_replay_s_out.host_ptr, b_seq_s[cur_half].host_ptr, sbytes) == 0);
            CHECK(std::memcmp(b_ring_out.host_ptr, b_seq_conv[cur_half].host_ptr, 3u * C_gdn * 2u) == 0);
            if (u == plan.trunk_leaf) {
                CHECK(std::memcmp(b_tree_s_out.host_ptr, b_seq_s[cur_half].host_ptr, sbytes) == 0);
            }
            const uint8_t* px_t = static_cast<const uint8_t*>(b_ple_x_tree.host_ptr) + size_t(u) * C_ple * 2u;
            const uint8_t* po_t = static_cast<const uint8_t*>(b_ple_out_t.host_ptr) + size_t(u) * C_ple * 2u;
            CHECK(std::memcmp(px_t, b_ple_x_seq.host_ptr, C_ple * 2u) == 0);
            CHECK(std::memcmp(po_t, b_ple_out_s.host_ptr, C_ple * 2u) == 0);
        }
    }
    std::printf("[p2c] 20 random R<=16 branched trees: 0-bit GDN + PLE + Ring commit parity PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// Stage D-3 GPU tests: 10 random R=12..16 branched trees across dense / straddling / sparse QSA & split_kv on/off
// ---------------------------------------------------------------------------------------------------------
void test_tree16_attn_qsa_gpu_parity(Gpu& g) {
    constexpr uint32_t H = 8u, Hk = 2u, hd = 256u, ih = 4u, pt = 64u, bg = 8u, ss = 64u;
    constexpr uint32_t kMaxPos = 64u, kPages = 2u;
    constexpr uint64_t kKvPoolBytes = uint64_t(kPages) * pt * Hk * hd * 2u;
    constexpr uint64_t kQsaPoolBytes = uint64_t(kMaxPos / QW4_QSA_RATIO + 4u) * QW4_QSA_DIM * 2u;
    constexpr uint64_t kTreeKvBytes = uint64_t(kMaxTreeRows) * Hk * hd * 2u;

    std::mt19937 rng(424242u);
    auto fill_bf = [&](void* ptr, size_t n, float scale) {
        std::normal_distribution<float> d(0.0f, scale);
        auto* p = static_cast<uint16_t*>(ptr);
        for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16_u16(d(rng));
    };

    MetalBuffer b_pt, b_init_kp, b_init_vp, b_init_qsa, b_init_tail, b_w_qsa, b_inv_freq;
    MetalBuffer b_tree_q, b_tree_g, b_tree_k, b_tree_v, b_tree_qi, b_tree_qk;
    MetalBuffer b_tree_virt, b_tree_scores, b_tree_sel, b_tree_sel_cnt, b_tree_slots, b_tree_out;
    MetalBuffer b_commit_kp, b_commit_vp, b_gathered;
    MetalBuffer b_seq_kp, b_seq_vp, b_seq_qsa, b_seq_tail, b_seq_q, b_seq_g, b_seq_k, b_seq_v;
    MetalBuffer b_seq_qi, b_seq_qk, b_seq_scores, b_seq_sel, b_seq_sel_cnt, b_seq_out;

    CHECK_OK(g.dev->alloc_shared(4u * 4u, 128, &b_pt));
    for (uint32_t i = 0; i < 4u; ++i) static_cast<int32_t*>(b_pt.host_ptr)[i] = static_cast<int32_t>(i);
    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_init_kp));
    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_init_vp));
    CHECK_OK(g.dev->alloc_shared(kQsaPoolBytes, 128, &b_init_qsa));
    CHECK_OK(g.dev->alloc_shared(QW4_QSA_RATIO * QW4_QSA_DIM * 2u, 128, &b_init_tail));
    CHECK_OK(g.dev->alloc_shared(QW4_QSA_DIM * 2u, 128, &b_w_qsa));
    CHECK_OK(g.dev->alloc_shared(QW4_ROT_PAIRS * 4u, 128, &b_inv_freq));
    {
        auto* inv = static_cast<float*>(b_inv_freq.host_ptr);
        for (uint32_t i = 0; i < QW4_ROT_PAIRS; ++i) {
            inv[i] = 1.0f / std::pow(1.0e6f, float(2u * i) / float(QW4_ROT_DIM));
        }
    }

    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * H * hd * 2u, 128, &b_tree_q));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * H * hd * 2u, 128, &b_tree_g));
    CHECK_OK(g.dev->alloc_shared(kTreeKvBytes, 128, &b_tree_k));
    CHECK_OK(g.dev->alloc_shared(kTreeKvBytes, 128, &b_tree_v));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * ih * QW4_QSA_DIM * 2u, 128, &b_tree_qi));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * QW4_QSA_DIM * 2u, 128, &b_tree_qk));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * 4u * QW4_QSA_DIM * 2u, 128, &b_tree_virt));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * ss * 4u, 128, &b_tree_scores));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * bg * 4u, 128, &b_tree_sel));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * 4u, 128, &b_tree_sel_cnt));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * sizeof(Qw4AttnSlot), 128, &b_tree_slots));
    CHECK_OK(g.dev->alloc_shared(kMaxTreeRows * H * hd * 2u, 128, &b_tree_out));
    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_commit_kp));
    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_commit_vp));
    CHECK_OK(g.dev->alloc_shared(kTreeKvBytes, 128, &b_gathered));

    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_seq_kp));
    CHECK_OK(g.dev->alloc_shared(kKvPoolBytes, 128, &b_seq_vp));
    CHECK_OK(g.dev->alloc_shared(kQsaPoolBytes, 128, &b_seq_qsa));
    CHECK_OK(g.dev->alloc_shared(QW4_QSA_RATIO * QW4_QSA_DIM * 2u, 128, &b_seq_tail));
    CHECK_OK(g.dev->alloc_shared(H * hd * 2u, 128, &b_seq_q));
    CHECK_OK(g.dev->alloc_shared(H * hd * 2u, 128, &b_seq_g));
    CHECK_OK(g.dev->alloc_shared(Hk * hd * 2u, 128, &b_seq_k));
    CHECK_OK(g.dev->alloc_shared(Hk * hd * 2u, 128, &b_seq_v));
    CHECK_OK(g.dev->alloc_shared(ih * QW4_QSA_DIM * 2u, 128, &b_seq_qi));
    CHECK_OK(g.dev->alloc_shared(QW4_QSA_DIM * 2u, 128, &b_seq_qk));
    CHECK_OK(g.dev->alloc_shared(ss * 4u, 128, &b_seq_scores));
    CHECK_OK(g.dev->alloc_shared(bg * 4u, 128, &b_seq_sel));
    CHECK_OK(g.dev->alloc_shared(4u, 128, &b_seq_sel_cnt));
    CHECK_OK(g.dev->alloc_shared(H * hd * 2u, 128, &b_seq_out));

    const Qwen4KernelOpts orig_opts = g.k.opts();
    const std::array<uint32_t, 3> pos_regimes = {12u, 26u, 38u};

    for (uint32_t t = 0; t < 10u; ++t) {
        const uint32_t R = 12u + (rng() % 5u);
        std::vector<int8_t> pars(R, -1);
        std::vector<int32_t> toks(R, 100);
        uint32_t next_id = 1u, bpts = 0u;
        auto gen = [&](auto& self, uint32_t u, uint32_t budget) -> void {
            if (next_id >= R || budget == 0u) return;
            const bool force_br = (bpts == 0u && budget >= 2u);
            uint32_t nc = (force_br || (bpts < 3u && budget >= 2u && (rng() % 2u) == 0u)) ? (++bpts, 2u) : 1u;
            for (uint32_t c = 0; c < nc && next_id < R; ++c) {
                uint32_t cid = next_id++;
                pars[cid] = static_cast<int8_t>(u);
                toks[cid] = 200 + int32_t(cid);
                const uint32_t rem = budget - 1u;
                const uint32_t child_budget = (c + 1u == nc) ? rem : std::min<uint32_t>(3u, rem);
                self(self, cid, child_budget);
                budget -= std::min<uint32_t>(budget, 1u + child_budget);
            }
        };
        gen(gen, 0u, R - 1u);
        TreePlan plan{};
        CHECK_OK(build_tree_plan_branched(toks.data(), pars.data(), next_id, &plan));
        CHECK(plan.is_tree == 1u);

        std::array<int8_t, kMaxTreeRows> par_arr{};
        std::memcpy(par_arr.data(), plan.parent, kMaxTreeRows);

        fill_bf(b_init_kp.host_ptr, kKvPoolBytes / 2u, 0.25f);
        fill_bf(b_init_vp.host_ptr, kKvPoolBytes / 2u, 0.25f);
        fill_bf(b_init_qsa.host_ptr, kQsaPoolBytes / 2u, 0.25f);
        fill_bf(b_init_tail.host_ptr, QW4_QSA_RATIO * QW4_QSA_DIM, 0.3f);
        fill_bf(b_w_qsa.host_ptr, QW4_QSA_DIM, 0.2f);
        fill_bf(b_tree_q.host_ptr, size_t(plan.R) * H * hd, 0.3f);
        fill_bf(b_tree_g.host_ptr, size_t(plan.R) * H * hd, 0.5f);
        fill_bf(b_tree_k.host_ptr, size_t(plan.R) * Hk * hd, 0.25f);
        fill_bf(b_tree_v.host_ptr, size_t(plan.R) * Hk * hd, 0.25f);
        fill_bf(b_tree_qi.host_ptr, size_t(plan.R) * ih * QW4_QSA_DIM, 0.3f);
        fill_bf(b_tree_qk.host_ptr, size_t(plan.R) * QW4_QSA_DIM, 0.3f);

        for (uint32_t pos0 : pos_regimes) {
            uint32_t max_depth = 0u, deep_leaf = 0u;
            for (uint32_t r = 0; r < plan.R; ++r) {
                if (plan.depth[r] > max_depth) {
                    max_depth = plan.depth[r];
                    deep_leaf = r;
                }
            }

            for (bool split_on : {false, true}) {
                Qwen4KernelOpts o = orig_opts;
                o.split_kv = split_on;
                g.k.set_opts(o);

                auto* slots = static_cast<Qw4AttnSlot*>(b_tree_slots.host_ptr);
                for (uint32_t r = 0; r < plan.R; ++r) {
                    slots[r].page_table = b_pt.gpu_addr;
                    slots[r].sel = b_tree_sel.gpu_addr + uint64_t(r) * bg * 4u;
                    slots[r].sel_count = b_tree_sel_cnt.gpu_addr + uint64_t(r) * 4u;
                    slots[r].t = pos0 + plan.depth[r];
                    slots[r].sparse = ((slots[r].t + 1u) / QW4_QSA_RATIO > bg) ? 1u : 0u;
                }

                CHECK_OK(g.s->begin_frame());
                if ((pos0 + max_depth + 1u) / QW4_QSA_RATIO > bg) {
                    Qwen4Kernels::QsaCompressTreeArgs qct{};
                    qct.k_rows = b_tree_qk.view(); qct.tail = b_init_tail.view(); qct.w = b_w_qsa.view();
                    qct.inv_freq = b_inv_freq.view(); qct.virt_pool = b_tree_virt.view();
                    qct.rows = plan.R; qct.pos0 = pos0; qct.k_stride = QW4_QSA_DIM; qct.parent = par_arr;
                    CHECK_OK(g.k.qsa_compress_tree(*g.s, qct));
                    g.s->stage_barrier();

                    Qwen4Kernels::QsaScoreTreeArgs qst{};
                    qst.q = b_tree_qi.view(); qst.pool = b_init_qsa.view(); qst.virt_pool = b_tree_virt.view();
                    qst.scores = b_tree_scores.view(); qst.rows = plan.R; qst.pos0 = pos0; qst.n_heads = ih;
                    qst.q_row_stride = ih * QW4_QSA_DIM; qst.q_head_stride = QW4_QSA_DIM; qst.score_stride = ss;
                    qst.parent = par_arr;
                    CHECK_OK(g.k.qsa_score_tree(*g.s, qst));
                    g.s->stage_barrier();

                    for (uint32_t r = 0; r < plan.R; ++r) {
                        const uint32_t tr = pos0 + plan.depth[r];
                        if ((tr + 1u) / QW4_QSA_RATIO <= bg) continue;
                        QsaTopkArgs tk{};
                        tk.scores = b_tree_scores.view(uint64_t(r) * ss * 4u);
                        tk.sel = b_tree_sel.view(uint64_t(r) * bg * 4u);
                        tk.sel_count = b_tree_sel_cnt.view(uint64_t(r) * 4u);
                        tk.rows = 1u; tk.pos0 = tr; tk.budget_groups = bg; tk.score_stride = ss; tk.sel_stride = bg;
                        CHECK_OK(g.k.qsa_topk(*g.s, tk));
                        g.s->stage_barrier();
                    }
                }
                Qwen4Kernels::AttnDecodeTreeArgs ad{};
                ad.q = b_tree_q.view(); ad.gate = b_tree_g.view();
                ad.k_pool = b_init_kp.view(); ad.v_pool = b_init_vp.view(); ad.page_table = b_pt.view();
                ad.sel = b_tree_sel.view(); ad.sel_count = b_tree_sel_cnt.view();
                ad.tree_k = b_tree_k.view(); ad.tree_v = b_tree_v.view(); ad.slots = b_tree_slots.view();
                ad.out = b_tree_out.view();
                ad.rows = plan.R; ad.pos0 = pos0; ad.heads = H; ad.hk = Hk; ad.head_dim = hd;
                ad.page_tokens = pt; ad.budget_groups = bg;
                ad.q_row_stride = H * hd; ad.q_head_stride = hd;
                ad.g_row_stride = H * hd; ad.g_head_stride = hd;
                ad.o_row_stride = H * hd; ad.o_head_stride = hd; ad.sel_stride = bg;
                ad.parent = par_arr;
                CHECK_OK(g.k.attn_decode_tree(*g.s, ad));
                uint64_t ev = 0;
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));

                // Verify every node u's attention output against sequential R=1 runs along root->u
                for (uint32_t u = 0; u < plan.R; ++u) {
                    std::vector<uint8_t> path;
                    for (int cur = int(u); cur >= 0; cur = plan.parent[cur]) path.push_back(uint8_t(cur));
                    std::reverse(path.begin(), path.end());

                    std::memcpy(b_seq_kp.host_ptr, b_init_kp.host_ptr, kKvPoolBytes);
                    std::memcpy(b_seq_vp.host_ptr, b_init_vp.host_ptr, kKvPoolBytes);
                    std::memcpy(b_seq_qsa.host_ptr, b_init_qsa.host_ptr, kQsaPoolBytes);
                    std::memcpy(b_seq_tail.host_ptr, b_init_tail.host_ptr, QW4_QSA_RATIO * QW4_QSA_DIM * 2u);

                    for (size_t step = 0; step < path.size(); ++step) {
                        const uint32_t node = path[step];
                        const uint32_t p = pos0 + static_cast<uint32_t>(step);
                        std::memcpy(b_seq_k.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_k.host_ptr) + size_t(node) * Hk * hd * 2u,
                                    Hk * hd * 2u);
                        std::memcpy(b_seq_v.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_v.host_ptr) + size_t(node) * Hk * hd * 2u,
                                    Hk * hd * 2u);
                        std::memcpy(b_seq_qk.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_qk.host_ptr) + size_t(node) * QW4_QSA_DIM * 2u,
                                    QW4_QSA_DIM * 2u);
                        std::memcpy(b_seq_qi.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_qi.host_ptr) +
                                        size_t(node) * ih * QW4_QSA_DIM * 2u,
                                    ih * QW4_QSA_DIM * 2u);
                        std::memcpy(b_seq_q.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_q.host_ptr) + size_t(node) * H * hd * 2u,
                                    H * hd * 2u);
                        std::memcpy(b_seq_g.host_ptr,
                                    static_cast<const uint8_t*>(b_tree_g.host_ptr) + size_t(node) * H * hd * 2u,
                                    H * hd * 2u);

                        const bool need_sparse = (p + 1u) / QW4_QSA_RATIO > bg;
                        CHECK_OK(g.s->begin_frame());
                        {
                            QsaCompressArgs qc{};
                            qc.k_rows = b_seq_qk.view(); qc.tail = b_seq_tail.view(); qc.w_norm = b_w_qsa.view();
                            qc.inv_freq = b_inv_freq.view(); qc.pool = b_seq_qsa.view(); qc.pos0 = p; qc.rows = 1u;
                            qc.k_stride = QW4_QSA_DIM;
                            CHECK_OK(g.k.qsa_compress(*g.s, qc));
                            g.s->stage_barrier();

                            QsaTailCommitArgs tc{};
                            tc.k_rows = b_seq_qk.view(); tc.tail = b_seq_tail.view(); tc.pos0 = p; tc.accepted = 1u;
                            tc.k_stride = QW4_QSA_DIM;
                            CHECK_OK(g.k.qsa_tail_commit(*g.s, tc));

                            KvAppendArgs ka{};
                            ka.k = b_seq_k.view(); ka.v = b_seq_v.view(); ka.page_table = b_pt.view();
                            ka.k_pool = b_seq_kp.view(); ka.v_pool = b_seq_vp.view(); ka.rows = 1u; ka.pos0 = p;
                            ka.hk = Hk; ka.head_dim = hd; ka.page_tokens = pt;
                            CHECK_OK(g.k.kv_append(*g.s, ka));
                            g.s->stage_barrier();

                            if (step + 1u == path.size()) {
                                if (need_sparse) {
                                    QsaScoreArgs qs{};
                                    qs.q = b_seq_qi.view(); qs.pool = b_seq_qsa.view(); qs.scores = b_seq_scores.view();
                                    qs.rows = 1u; qs.pos0 = p; qs.n_heads = ih;
                                    qs.q_row_stride = ih * QW4_QSA_DIM; qs.q_head_stride = QW4_QSA_DIM;
                                    qs.score_stride = ss;
                                    CHECK_OK(g.k.qsa_score(*g.s, qs));
                                    g.s->stage_barrier();

                                    QsaTopkArgs tk{};
                                    tk.scores = b_seq_scores.view(); tk.sel = b_seq_sel.view();
                                    tk.sel_count = b_seq_sel_cnt.view(); tk.rows = 1u; tk.pos0 = p;
                                    tk.budget_groups = bg; tk.score_stride = ss; tk.sel_stride = bg;
                                    CHECK_OK(g.k.qsa_topk(*g.s, tk));
                                    g.s->stage_barrier();
                                }
                                AttnArgs aa{};
                                aa.q = b_seq_q.view(); aa.gate = b_seq_g.view();
                                aa.k_pool = b_seq_kp.view(); aa.v_pool = b_seq_vp.view(); aa.page_table = b_pt.view();
                                aa.sel = b_seq_sel.view(); aa.sel_count = b_seq_sel_cnt.view();
                                aa.out = b_seq_out.view(); aa.rows = 1u; aa.pos0 = p; aa.heads = H; aa.hk = Hk;
                                aa.head_dim = hd; aa.page_tokens = pt;
                                aa.q_row_stride = H * hd; aa.q_head_stride = hd;
                                aa.g_row_stride = H * hd; aa.g_head_stride = hd;
                                aa.o_row_stride = H * hd; aa.o_head_stride = hd;
                                aa.sparse = need_sparse; aa.sel_stride = bg;
                                CHECK_OK(g.k.attn_decode(*g.s, aa));
                            }
                        }
                        CHECK_OK(g.s->commit(&ev));
                        CHECK_OK(g.s->wait_event(ev));
                    }

                    const uint8_t* tout = static_cast<const uint8_t*>(b_tree_out.host_ptr) + size_t(u) * H * hd * 2u;
                    CHECK(std::memcmp(tout, b_seq_out.host_ptr, H * hd * 2u) == 0);

                    if (!split_on && u == deep_leaf) {
                        std::memcpy(b_commit_kp.host_ptr, b_init_kp.host_ptr, kKvPoolBytes);
                        std::memcpy(b_commit_vp.host_ptr, b_init_vp.host_ptr, kKvPoolBytes);
                        CHECK_OK(g.s->begin_frame());
                        {
                            Qwen4Kernels::KvAppendTreeArgs ka{};
                            ka.tree_k = b_tree_k.view(); ka.tree_v = b_tree_v.view(); ka.page_table = b_pt.view();
                            ka.k_pool = b_commit_kp.view(); ka.v_pool = b_commit_vp.view();
                            ka.accepted = static_cast<uint32_t>(path.size()); ka.pos0 = pos0;
                            ka.hk = Hk; ka.head_dim = hd; ka.page_tokens = pt;
                            for (size_t i = 0; i < path.size(); ++i) ka.chain[i] = path[i];
                            CHECK_OK(g.k.kv_append_tree(*g.s, ka));

                            Qwen4Kernels::GatherRowsArgs ga{};
                            ga.src = b_tree_k.view(); ga.dst = b_gathered.view();
                            ga.accepted = static_cast<uint32_t>(path.size()); ga.cols = Hk * hd;
                            for (size_t i = 0; i < path.size(); ++i) ga.chain[i] = path[i];
                            CHECK_OK(g.k.gather_rows_bf16(*g.s, ga));
                        }
                        CHECK_OK(g.s->commit(&ev));
                        CHECK_OK(g.s->wait_event(ev));
                        CHECK(std::memcmp(b_commit_kp.host_ptr, b_seq_kp.host_ptr, kKvPoolBytes) == 0);
                        CHECK(std::memcmp(b_commit_vp.host_ptr, b_seq_vp.host_ptr, kKvPoolBytes) == 0);
                        for (size_t i = 0; i < path.size(); ++i) {
                            const uint8_t* exp = static_cast<const uint8_t*>(b_tree_k.host_ptr) +
                                                 size_t(path[i]) * Hk * hd * 2u;
                            const uint8_t* got = static_cast<const uint8_t*>(b_gathered.host_ptr) + i * Hk * hd * 2u;
                            CHECK(std::memcmp(got, exp, Hk * hd * 2u) == 0);
                        }
                    }
                }
            }
        }
    }
    g.k.set_opts(orig_opts);
    std::printf("[d3] 10 random R=12..16 branched trees x {dense, straddle, sparse} x {split off/on}: 0-bit QSA+Attn+KV parity PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// Synthetic tiny `.dynamo` v2 bundle writer + E2E GPU test
// ---------------------------------------------------------------------------------------------------------
struct BundleTensorSpec {
    std::string          name;
    DType                dtype;
    QuantKind            qkind;
    std::vector<uint64_t> shape;
    uint16_t             group_size = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> aux;
    uint8_t              reserved[40]{};
};

uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

void write_tiny_v2_nd16(const std::string& path, const std::vector<BundleTensorSpec>& items, const std::string& json) {
    const uint64_t table_off = kDynamoHeaderBytes;
    const uint64_t table_bytes = uint64_t(items.size()) * kDynamoTensorDescBytes;
    const uint64_t json_off = table_off + table_bytes;
    const uint64_t data_off = align_up_u64(json_off + json.size(), kDynamoPageAlign);

    std::vector<DynamoTensorDesc> descs(items.size());
    uint64_t cursor = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        DynamoTensorDesc& d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, items[i].name.c_str(), kDynamoNameMax - 1u);
        d.dtype = static_cast<uint16_t>(items[i].dtype);
        d.quant_kind = static_cast<uint16_t>(items[i].qkind);
        d.ndim = static_cast<uint8_t>(items[i].shape.size());
        d.group_size = items[i].group_size;
        d.scalar_scale = 1.0f;
        for (size_t s = 0; s < items[i].shape.size(); ++s) d.shape[s] = items[i].shape[s];
        cursor = align_up_u64(cursor, 128u);
        d.data_offset = cursor;
        d.byte_length = items[i].data.size();
        cursor += items[i].data.size();
        if (!items[i].aux.empty()) {
            cursor = align_up_u64(cursor, 128u);
            d.aux_offset = cursor;
            d.aux_bytes = items[i].aux.size();
            cursor += items[i].aux.size();
        }
        std::memcpy(d.reserved, items[i].reserved, 40);
    }
    const uint64_t data_bytes = align_up_u64(cursor, kDynamoPageAlign);
    const uint64_t total_bytes = data_off + data_bytes;

    DynamoHeader hdr{};
    std::memcpy(hdr.magic, kDynamoMagic, 8);
    hdr.format_version = kDynamoFormatVersionV2;
    hdr.header_size = kDynamoHeaderBytes;
    hdr.weight_tier = static_cast<uint8_t>(WeightTier::DynamoQ);
    hdr.model_family = static_cast<uint16_t>(ModelFamily::Qwen4);
    hdr.flags = kQw4FlagDrafterBundle;
    hdr.num_tensors = static_cast<uint32_t>(items.size());
    hdr.tensor_desc_size = kDynamoTensorDescBytes;
    hdr.table_offset = table_off;
    hdr.table_bytes = table_bytes;
    hdr.json_meta_offset = json_off;
    hdr.json_meta_bytes = json.size();
    hdr.data_offset = data_off;
    hdr.data_bytes = data_bytes;
    hdr.total_file_bytes = total_bytes;
    hdr.model_fp_blake3[0] = 0xD1u;
    hdr.tokenizer_kind = static_cast<uint8_t>(TokenizerKind::Qwen4HfTokenizerJson);

    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    std::vector<uint8_t> zeros(total_bytes, 0);
    std::memcpy(zeros.data(), &hdr, sizeof(hdr));
    std::memcpy(zeros.data() + table_off, descs.data(), table_bytes);
    std::memcpy(zeros.data() + json_off, json.data(), json.size());
    for (size_t i = 0; i < items.size(); ++i) {
        std::memcpy(zeros.data() + data_off + descs[i].data_offset, items[i].data.data(), items[i].data.size());
        if (!items[i].aux.empty()) {
            std::memcpy(zeros.data() + data_off + descs[i].aux_offset, items[i].aux.data(), items[i].aux.size());
        }
    }
    std::fwrite(zeros.data(), 1, total_bytes, f);
    std::fclose(f);
}

// v2 / DFlash2-NAX synthetic bundle options (nullptr == exact v1 bundle: no extra JSON keys, no extra tensors, no extra
// RNG draws, so v1 bundle bytes are unchanged).
struct Nd16V2Opts {
    bool     direct_kv_ingest   = false;
    int      use_group_rms      = -1;    // -1: key omitted (default !direct_kv_ingest) | 0 | 1
    bool     has_dyn_conv       = false;
    uint32_t conv_group_size    = 4u;    // H = 128 -> G = 32 -> kp_dim = 128 (multiple of 128)
    uint32_t conv_kp_dim        = 128u;
    int      output_row_offset  = -1;    // -1: omitted | 0 | 1 | >=2 (validation negative tests)
    bool     emit_dyn_tensors   = true;  // false: JSON only (negative config / missing-tensor tests)
    // Phase T / SoloSpec: raw JSON appended inside "drafter":{...} (leading comma included), raw JSON appended after
    // the drafter object at top level (leading comma included), and extra tensors appended after shortlist_lut.
    std::string                   extra_drafter_json;
    std::string                   extra_top_json;
    std::vector<BundleTensorSpec> extra_items;
};

// Weights actually written to a synthetic bundle (CPU oracles consume these).
struct Nd16BundleWeights {
    std::map<std::string, QuantizedMat>           q4;
    std::map<std::string, std::vector<uint16_t>>  bf;
};

void write_synthetic_tiny_nd16_bundle(const std::string& bundle_path, uint32_t layers, uint32_t H, uint32_t nq,
                                      uint32_t nkv, uint32_t hd, uint32_t inter, uint32_t Vs, uint32_t pre_streams,
                                      const std::vector<uint32_t>& tap_layers, uint32_t lut_base,
                                      const std::string& target_sha, const Nd16V2Opts* v2 = nullptr,
                                      Nd16BundleWeights* wout = nullptr) {
    const uint32_t fin = (static_cast<uint32_t>(tap_layers.size()) + pre_streams) * H;
    std::mt19937 rng(777u);
    std::vector<BundleTensorSpec> items;

    auto push_bf = [&](const std::string& name, uint32_t len, float base, std::vector<uint64_t> shape = {}) {
        BundleTensorSpec t{};
        t.name = name; t.dtype = DType::BF16; t.qkind = QuantKind::None;
        t.shape = shape.empty() ? std::vector<uint64_t>{len} : std::move(shape);
        t.data.resize(size_t(len) * 2u);
        auto* p = reinterpret_cast<uint16_t*>(t.data.data());
        std::uniform_real_distribution<float> d(base - 0.1f, base + 0.1f);
        for (uint32_t i = 0; i < len; ++i) p[i] = f32_to_bf16_u16(d(rng));
        if (wout != nullptr) wout->bf[name].assign(p, p + len);
        items.push_back(std::move(t));
    };

    auto push_q4 = [&](const std::string& name, uint32_t n, uint32_t k, uint64_t seed, float wstd = 0.05f) {
        std::vector<float> w(size_t(n) * k);
        std::normal_distribution<float> d(0.0f, wstd);
        for (float& v : w) v = d(rng);
        QuantizedMat qm = quantize_wht_i4(w, n, k, seed, 2u, false, true);
        if (wout != nullptr) wout->q4[name] = qm;
        BundleTensorSpec t{};
        t.name = name; t.dtype = DType::I4_PACKED; t.qkind = QuantKind::DynamoQ_WHT_Int4;
        t.shape = {n, k}; t.group_size = 128u;
        t.data = std::move(qm.packed);
        t.aux.resize(qm.scales.size() * 2u);
        std::memcpy(t.aux.data(), qm.scales.data(), t.aux.size());
        DynamoQMeta dqm{};
        dqm.magic = kDynamoQMetaMagic; dqm.meta_version = 1; dqm.bits = 4;
        dqm.scale_dtype = static_cast<uint8_t>(DType::F16); dqm.rot_in_log2 = 7;
        dqm.sign_mode = 2; dqm.flags = kDynamoQFlagSymmetric | kDynamoQFlagWeightHasInvB;
        dqm.sign_seed = seed; dqm.sign_tensor_index = UINT32_MAX;
        std::memcpy(t.reserved, &dqm, sizeof(dqm));
        items.push_back(std::move(t));
    };

    push_q4("fc.weight", H, fin, 1001);
    push_bf("hidden_norm.weight", H, 1.0f);
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        push_bf(p + "input_layernorm.weight", H, 1.0f);
        const uint64_t qkv_s = 1100 + l * 10 + 1;
        push_q4(p + "self_attn.q_proj.weight", nq * hd, H, qkv_s);
        push_q4(p + "self_attn.k_proj.weight", nkv * hd, H, qkv_s);
        push_q4(p + "self_attn.v_proj.weight", nkv * hd, H, qkv_s);
        push_q4(p + "self_attn.o_proj.weight", H, nq * hd, 1100 + l * 10 + 4);
        push_bf(p + "self_attn.q_norm.weight", hd, 1.0f);
        push_bf(p + "self_attn.k_norm.weight", hd, 1.0f);
        push_bf(p + "post_attention_layernorm.weight", H, 1.0f);
        const uint64_t gu_s = 1100 + l * 10 + 5;
        push_q4(p + "mlp.gate_proj.weight", inter, H, gu_s);
        push_q4(p + "mlp.up_proj.weight", inter, H, gu_s);
        push_q4(p + "mlp.down_proj.weight", H, inter, 1100 + l * 10 + 7);
        if (v2 != nullptr && v2->has_dyn_conv && v2->emit_dyn_tensors) {
            push_bf(p + "attention_conv.base_kernel", 4u * H, 0.5f, {2u, 2u, H});
            push_q4(p + "attention_conv.kernel_projection.weight", v2->conv_kp_dim, H, 3100 + l * 10 + 1, 0.02f);
            push_bf(p + "mlp_conv.base_kernel", 4u * H, 0.5f, {2u, 2u, H});
            push_q4(p + "mlp_conv.kernel_projection.weight", v2->conv_kp_dim, H, 3100 + l * 10 + 2, 0.02f);
        }
    }
    push_bf("norm.weight", H, 1.0f);
    push_q4("shortlist_head.weight", Vs, H, 1999);
    {
        BundleTensorSpec t{};
        t.name = "shortlist_lut"; t.dtype = DType::U32; t.qkind = QuantKind::None; t.shape = {Vs};
        t.data.resize(Vs * sizeof(uint32_t));
        auto* p = reinterpret_cast<uint32_t*>(t.data.data());
        for (uint32_t i = 0; i < Vs; ++i) p[i] = lut_base + i;
        items.push_back(std::move(t));
    }

    std::string taps_json = "[";
    for (size_t i = 0; i < tap_layers.size(); ++i) {
        if (i) taps_json += ",";
        taps_json += std::to_string(tap_layers[i]);
    }
    taps_json += "]";

    std::string v2_json;
    if (v2 != nullptr) {
        if (v2->direct_kv_ingest) v2_json += ",\"direct_kv_ingest\":true";
        if (v2->use_group_rms >= 0) v2_json += std::string(",\"use_group_rms\":") + (v2->use_group_rms ? "true" : "false");
        if (v2->has_dyn_conv) {
            v2_json += ",\"has_dyn_conv\":true,\"conv_group_size\":" + std::to_string(v2->conv_group_size) +
                       ",\"conv_kp_dim\":" + std::to_string(v2->conv_kp_dim);
        }
        if (v2->output_row_offset >= 0) {
            v2_json += ",\"output_row_offset\":" + std::to_string(v2->output_row_offset);
        }
        v2_json += v2->extra_drafter_json;
        for (const BundleTensorSpec& t : v2->extra_items) items.push_back(t);
    }
    const std::string top_json = (v2 != nullptr) ? v2->extra_top_json : std::string();

    const std::string json =
        "{\"schema\":\"dynamo.bundle/v2\",\"family\":\"qwen4\",\"family_config_version\":1,"
        "\"tokenizer\":{\"kind\":\"qwen4_hf_tokenizer_json\"},"
        "\"drafter\":{\"kind\":\"nax-draft-16\",\"target_config_sha256\":\"" + target_sha +
        "\",\"taps\":" + taps_json +
        ",\"pre_mixer\":true,\"pre_mixer_streams\":" + std::to_string(pre_streams) +
        ",\"target_hidden\":" + std::to_string(H) +
        ",\"layers\":" + std::to_string(layers) +
        ",\"hidden\":" + std::to_string(H) +
        ",\"heads\":" + std::to_string(nq) +
        ",\"kv_heads\":" + std::to_string(nkv) +
        ",\"head_dim\":" + std::to_string(hd) +
        ",\"inter\":" + std::to_string(inter) +
        ",\"block\":16,\"shortlist\":" + std::to_string(Vs) +
        ",\"sliding_window\":512,\"rope_theta\":10000000.0,\"rms_eps\":1e-6" + v2_json + "}" + top_json + "}";
    write_tiny_v2_nd16(bundle_path, items, json);
}

void test_nd16_tiny_bundle_e2e(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    const std::string bundle_path = (work_dir / "tiny_nd16.dynamo").string();

    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    constexpr uint32_t fin = 4u * H; // 2 taps + 2 pre_mixer streams
    const std::string sha = "14f1a743b1ba0000111122223333444455556666777788889999aaaabbbbcccc";
    write_synthetic_tiny_nd16_bundle(bundle_path, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha);

    // Pairing rejection test
    {
        NaxDraft16Options bad_o;
        bad_o.path = bundle_path;
        bad_o.expected_target_config_sha256 = std::string(64, 'f');
        std::unique_ptr<Qwen4NaxDraft16> dummy;
        CHECK(!Qwen4NaxDraft16::load(*g.dev, bad_o, &dummy).ok());
    }

    NaxDraft16Options o;
    o.path = bundle_path;
    o.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4NaxDraft16> nd16;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o, &nd16));
    CHECK(nd16 != nullptr && nd16->config().block_size == 16 && nd16->config().shortlist_size == 256);

    uint32_t nbufs = 0;
    nd16->for_each_buffer([](const MetalBuffer& b, void* ctx) {
        if (b.valid()) ++(*static_cast<uint32_t*>(ctx));
    }, &nbufs);
    CHECK(nbufs >= 10u);

    MetalBuffer taps_buf;
    CHECK_OK(g.dev->alloc_shared(4u * fin * 2u, 128, &taps_buf));
    std::mt19937 rng(777u);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    for (uint32_t i = 0; i < 4u * fin; ++i) {
        static_cast<uint16_t*>(taps_buf.host_ptr)[i] = f32_to_bf16_u16(dist(rng));
    }
    for (uint32_t i = 0; i < 16u * H; ++i) {
        static_cast<uint16_t*>(nd16->x0_scratch().host_ptr)[i] = f32_to_bf16_u16(dist(rng));
    }

    CHECK_OK(g.s->begin_frame());
    CHECK_OK(nd16->encode_ingest(*g.s, 0, taps_buf.view(), fin, 4u, 0u));
    uint64_t ev = 0;
    CHECK_OK(g.s->commit(&ev));
    CHECK_OK(g.s->wait_event(ev));
    CHECK(nd16->slot_kv_len(0) == 4u);

    TreePlan plan{};
    CHECK_OK(nd16->propose_tree(*g.s, 0, nd16->x0_scratch(), 1000, 4u, 3u, 0.001f, &plan, true));
    CHECK_OK(validate_tree_plan(plan));
    CHECK(plan.R == 16u && plan.token_ids[0] == 1000);
    const auto* lp = static_cast<const float*>(nd16->logits_view().host_ptr);
    bool all_finite = true;
    for (uint32_t i = 0; i < 16u * Vs; ++i) all_finite = all_finite && std::isfinite(lp[i]);
    CHECK(all_finite);
    std::printf("[e2e] tiny .dynamo v2 NAX-Draft-16 bundle load + ingest + propose_tree(R=%u, is_tree=%u) PASS\n",
                plan.R, unsigned(plan.is_tree));

    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// ---------------------------------------------------------------------------------------------------------
// Phase G lane 3: slot reuse / rollback alignment (DYNAMO_NO_P6G_ND16_ALIGN) and torch -> pack -> C++ parity
// ---------------------------------------------------------------------------------------------------------
Status nd16_run_ingest(Gpu& g, Qwen4NaxDraft16& nd, uint32_t slot, const MetalBuffer& taps, uint32_t fin,
                       uint32_t rows, uint32_t pos0) {
    Status st = g.s->begin_frame();
    if (!st.ok()) return st;
    st = nd.encode_ingest(*g.s, slot, taps.view(), fin, rows, pos0);
    if (!st.ok()) return st;
    uint64_t ev = 0;
    st = g.s->commit(&ev);
    if (!st.ok()) return st;
    return g.s->wait_event(ev);
}

Status nd16_run_block(Gpu& g, Qwen4NaxDraft16& nd, uint32_t slot, uint32_t pos0, std::vector<float>* logits) {
    Status st = g.s->begin_frame();
    if (!st.ok()) return st;
    st = nd.encode_block(*g.s, slot, nd.x0_scratch(), pos0, nd.config().block_size);
    if (!st.ok()) return st;
    uint64_t ev = 0;
    st = g.s->commit(&ev);
    if (!st.ok()) return st;
    st = g.s->wait_event(ev);
    if (!st.ok()) return st;
    const size_t n = size_t(nd.config().block_size) * nd.config().shortlist_size;
    logits->assign(nd.logits_host(), nd.logits_host() + n);
    return Status::Ok();
}

void test_nd16_slot_reuse_and_rollback(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    const std::string bundle_path = (work_dir / "slot_nd16.dynamo").string();
    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    constexpr uint32_t fin = 4u * H;
    const std::string sha = "14f1a743b1ba0000111122223333444455556666777788889999aaaabbbbcccc";
    write_synthetic_tiny_nd16_bundle(bundle_path, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha);

    auto load = [&](std::unique_ptr<Qwen4NaxDraft16>* out) {
        NaxDraft16Options o;
        o.path = bundle_path;
        o.slots = 2u;
        o.expected_target_config_sha256 = sha;
        CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o, out));
    };

    std::mt19937 rng(4242u);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    auto mk_taps = [&](uint32_t rows, MetalBuffer* b) {
        CHECK_OK(g.dev->alloc_shared(uint64_t(rows) * fin * 2u, 128, b));
        for (uint32_t i = 0; i < rows * fin; ++i) static_cast<uint16_t*>(b->host_ptr)[i] = f32_to_bf16_u16(dist(rng));
    };
    MetalBuffer tapsA, tapsB, tapsC;
    mk_taps(4u, &tapsA);
    mk_taps(8u, &tapsB);
    mk_taps(4u, &tapsC);

    std::unique_ptr<Qwen4NaxDraft16> nd;
    load(&nd);
    if (!nd) return;
    for (uint32_t i = 0; i < 16u * H; ++i) static_cast<uint16_t*>(nd->x0_scratch().host_ptr)[i] = f32_to_bf16_u16(dist(rng));

    std::vector<float> l0, l1;
    // Request A on slot 0 jumps ahead (prefix-cache style resume at 128).
    CHECK_OK(nd16_run_ingest(g, *nd, 0, tapsA, fin, 4u, 128u));
    CHECK(nd->slot_valid_pos_lo(0) == 128u && nd->slot_kv_len(0) == 132u);

    // Request B starts cold at pos0 = 0 on the same slot: must reset valid_pos_lo and match a fresh slot bit-for-bit.
    CHECK_OK(nd16_run_ingest(g, *nd, 0, tapsB, fin, 8u, 0u));
    CHECK(nd->slot_valid_pos_lo(0) == 0u && nd->slot_kv_len(0) == 8u);
    CHECK_OK(nd16_run_block(g, *nd, 0, 8u, &l0));
    CHECK_OK(nd16_run_ingest(g, *nd, 1, tapsB, fin, 8u, 0u));
    CHECK_OK(nd16_run_block(g, *nd, 1, 8u, &l1));
    CHECK(l0.size() == l1.size() && std::memcmp(l0.data(), l1.data(), l0.size() * sizeof(float)) == 0);

    // Request C resumes at pos0 = 4 on slot 0 whose ring still holds B's K/V at 0..3 (kv_len == 8 != 4).
    CHECK_OK(nd16_run_ingest(g, *nd, 0, tapsC, fin, 4u, 4u));
    CHECK(nd->slot_valid_pos_lo(0) == 4u);
    CHECK_OK(nd16_run_block(g, *nd, 0, 8u, &l0));
    nd->reset_slot(1, 4u);
    CHECK_OK(nd16_run_ingest(g, *nd, 1, tapsC, fin, 4u, 4u));
    CHECK(nd->slot_valid_pos_lo(1) == 4u);
    CHECK_OK(nd16_run_block(g, *nd, 1, 8u, &l1));
    CHECK(std::memcmp(l0.data(), l1.data(), l0.size() * sizeof(float)) == 0);

    // Normal sequential ingest (pos0 == kv_len) never touches valid_pos_lo.
    CHECK_OK(nd16_run_ingest(g, *nd, 0, tapsA, fin, 4u, 8u));
    CHECK(nd->slot_valid_pos_lo(0) == 4u && nd->slot_kv_len(0) == 12u);

    // Legacy rule (flag read at construction): a cold restart does NOT clear a stale valid_pos_lo.
    ::setenv("DYNAMO_NO_P6G_ND16_ALIGN", "1", 1);
    std::unique_ptr<Qwen4NaxDraft16> legacy;
    load(&legacy);
    ::unsetenv("DYNAMO_NO_P6G_ND16_ALIGN");
    if (legacy) {
        CHECK_OK(nd16_run_ingest(g, *legacy, 0, tapsA, fin, 4u, 128u));
        CHECK_OK(nd16_run_ingest(g, *legacy, 0, tapsB, fin, 8u, 0u));
        CHECK(legacy->slot_valid_pos_lo(0) == 128u);
    }
    std::printf("[e2e] nd16 slot reuse / rollback alignment PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// torch NaxDraft16TorchModel (unpadded and left-padded batch) -> pack_nax_draft16_bundle -> C++ Qwen4NaxDraft16.
void test_torch_to_cpp_nd16_parity(Gpu& g, const std::filesystem::path& repo_root,
                                   const std::filesystem::path& work_dir) {
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
    std::filesystem::create_directories(work_dir);

    std::string py;
    for (const char* cand : {"/opt/code/kev-serve/.venv/bin/python", "python3"}) {
        const std::string probe = std::string("'") + cand + "' -c 'import torch, numpy' >/dev/null 2>&1";
        if (std::system(probe.c_str()) == 0) {
            py = cand;
            break;
        }
    }
    if (py.empty()) {
        std::printf("[skip] torch->C++ nd16 parity: no python with torch\n");
        return;
    }
    const std::string script = (work_dir / "mk_parity.py").string();
    {
        std::ofstream f(script);
        f << "import sys\nimport numpy as np\nimport torch\n"
          << "sys.path.insert(0, '" << repo_root.string() << "')\n"
          << "from pathlib import Path\n"
          << "from tools.train.nax_draft16 import NaxDraft16Spec, nax_draft16_forward_np, pack_nax_draft16_bundle, rne_bf16_np, pack_bf16_np\n"
          << "from tools.train.nax_draft16.torch_model import NaxDraft16TorchModel\n"
          << "out = Path('" << work_dir.string() << "')\n"
          << "spec = NaxDraft16Spec(layers=2, hidden=128, heads=2, kv_heads=1, head_dim=128, inter=256, block_size=16,\n"
          << "    shortlist_size=256, sliding_window=512, tap_layers=(19, 23), pre_mixer=True, pre_mixer_streams=2,\n"
          << "    target_hidden=128, target_config_sha256='ab' * 32)\n"
          << "torch.manual_seed(5)\nmodel = NaxDraft16TorchModel(spec)\n"
          << "with torch.no_grad():\n"
          << "    for p in model.parameters():\n        p.add_(0.05 * torch.randn_like(p) * (p.abs().mean() + 1e-3))\n"
          << "model.init_qat_scales()\n"
          << "rng = np.random.default_rng(21)\n"
          << "L = 75\n"
          << "taps = rne_bf16_np(rng.standard_normal((L, spec.fusion_in)).astype(np.float32) * 0.3)\n"
          << "x0 = rne_bf16_np(rng.standard_normal((16, 128)).astype(np.float32) * 0.3)\n"
          << "with torch.no_grad():\n"
          << "    ref = model(torch.from_numpy(taps)[None], torch.from_numpy(x0)[None], qat_enabled=True)[0]\n"
          << "    # left-padded batch: sample 0 has 96 real rows, sample 1 is the 75-row sample with 21 garbage pad rows\n"
          << "    pad = 21\n"
          << "    tb = np.zeros((2, 96, spec.fusion_in), dtype=np.float32)\n"
          << "    tb[0] = rne_bf16_np(rng.standard_normal((96, spec.fusion_in)).astype(np.float32) * 0.3)\n"
          << "    tb[1, :pad] = rng.standard_normal((pad, spec.fusion_in)).astype(np.float32) * 2.0\n"
          << "    tb[1, pad:] = taps\n"
          << "    valid = torch.ones(2, 96, dtype=torch.bool); valid[1, :pad] = False\n"
          << "    xb = torch.from_numpy(x0)[None].repeat(2, 1, 1)\n"
          << "    got = model(torch.from_numpy(tb), xb, ctx_valid=valid, ctx_pos0=torch.tensor([0, -pad]),\n"
          << "                block_pos0=torch.tensor([96, L]), qat_enabled=True)\n"
          << "    assert float((got[1] - ref).norm() / ref.norm()) <= 1e-3, 'padded batch != unpadded'\n"
          << "raw, scales = model.export_for_pack()\n"
          << "lut = np.arange(spec.shortlist_size, dtype=np.uint32)\n"
          << "_, q_ref = pack_nax_draft16_bundle(out / 'torch_parity.dynamo', spec, raw, lut, scales_override=scales)\n"
          << "np_logits, _, _ = nax_draft16_forward_np(spec, {**raw, **q_ref}, taps_ingest_bf=taps, x0_block_bf=x0)\n"
          << "r = float(np.linalg.norm(ref.numpy() - np_logits) / np.linalg.norm(np_logits))\n"
          << "assert r < 1e-2, f'torch vs numpy rel_l2 {r}'\n"
          << "np.ascontiguousarray(np.frombuffer(pack_bf16_np(taps), dtype=np.uint16)).tofile(out / 'taps.bf16')\n"
          << "np.ascontiguousarray(np.frombuffer(pack_bf16_np(x0), dtype=np.uint16)).tofile(out / 'x0.bf16')\n"
          << "ref.numpy().astype(np.float32).tofile(out / 'torch_logits.f32')\n"
          << "lut.tofile(out / 'lut.u32')\n";
    }
    const std::string log = (work_dir / "mk_parity.log").string();
    const int rc = std::system(("'" + py + "' '" + script + "' > '" + log + "' 2>&1").c_str());
    CHECK(rc == 0);
    if (rc != 0) {
        std::ifstream lf(log);
        std::string txt((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        std::fprintf(stderr, "mk_parity failed (%d):\n%s\n", rc, txt.c_str());
        return;
    }

    constexpr uint32_t L = 75, H = 128, Vs = 256, fin = 4u * H;
    auto slurp = [](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const auto taps_raw = slurp(work_dir / "taps.bf16");
    const auto x0_raw = slurp(work_dir / "x0.bf16");
    const auto ref_raw = slurp(work_dir / "torch_logits.f32");
    CHECK(taps_raw.size() == size_t(L) * fin * 2u && x0_raw.size() == size_t(16u) * H * 2u &&
          ref_raw.size() == size_t(16u) * Vs * 4u);
    if (g_fail != 0 && (taps_raw.size() != size_t(L) * fin * 2u || ref_raw.size() != size_t(16u) * Vs * 4u)) return;

    NaxDraft16Options o;
    o.path = (work_dir / "torch_parity.dynamo").string();
    o.expected_target_config_sha256 = "abababababababababababababababababababababababababababababababab";
    std::unique_ptr<Qwen4NaxDraft16> nd;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o, &nd));
    if (!nd) return;

    MetalBuffer t0, t1;
    CHECK_OK(g.dev->alloc_shared(64u * fin * 2u, 128, &t0));
    CHECK_OK(g.dev->alloc_shared(11u * fin * 2u, 128, &t1));
    std::memcpy(t0.host_ptr, taps_raw.data(), size_t(64u) * fin * 2u);
    std::memcpy(t1.host_ptr, taps_raw.data() + size_t(64u) * fin * 2u, size_t(11u) * fin * 2u);
    std::memcpy(nd->x0_scratch().host_ptr, x0_raw.data(), x0_raw.size());
    CHECK_OK(nd16_run_ingest(g, *nd, 0, t0, fin, 64u, 0u));
    CHECK_OK(nd16_run_ingest(g, *nd, 0, t1, fin, 11u, 64u));
    std::vector<float> got;
    CHECK_OK(nd16_run_block(g, *nd, 0, L, &got));

    const float* ref = reinterpret_cast<const float*>(ref_raw.data());
    double num = 0.0, den = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    uint32_t agree = 0;
    for (uint32_t r = 0; r < 16u; ++r) {
        uint32_t ag = 0, rg = 0;
        for (uint32_t c = 0; c < Vs; ++c) {
            const double a = got[size_t(r) * Vs + c], b = ref[size_t(r) * Vs + c];
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            na += a * a;
            nb += b * b;
            if (a > got[size_t(r) * Vs + ag]) ag = c;
            if (b > ref[size_t(r) * Vs + rg]) rg = c;
        }
        agree += (ag == rg) ? 1u : 0u;
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    const double cosv = dot / std::max(std::sqrt(na * nb), 1e-30);
    std::printf("[parity] torch->C++ nd16: rel_l2=%.4g cos=%.6f top1_agree=%u/16\n", rel_l2, cosv, agree);
    CHECK(rel_l2 < 1.5e-2);
    CHECK(cosv > 0.9995);
    CHECK(agree >= 15u);
    std::filesystem::remove_all(work_dir, ec);
}

// ---------------------------------------------------------------------------------------------------------
// Stage D-2 E2E: full Qwen4Engine SpecMode::NaxDraft16 (R<=16 & DYNAMO_NO_P6D_TREE16=1) 0-bit parity + dump_taps
// ---------------------------------------------------------------------------------------------------------
std::filesystem::path find_repo_root() {
    auto probe = [](std::filesystem::path p) -> std::filesystem::path {
        for (int up = 0; up < 6; ++up) {
            if (std::filesystem::exists(p / "tools" / "eval" / "qwen4_tiny.py")) return p;
            if (!p.has_parent_path() || p.parent_path() == p) break;
            p = p.parent_path();
        }
        return {};
    };
    if (auto r = probe(std::filesystem::current_path()); !r.empty()) return r;
    if (const char* md = std::getenv("DYNAMO_METALLIB_DIR")) {
        if (auto r = probe(std::filesystem::path(md)); !r.empty()) return r;
    }
    return std::filesystem::current_path();
}

} // namespace

#include "qwen4_r2_cases.hpp"

namespace {

void test_engine_nax_draft16_and_tap_dump(const std::filesystem::path& repo_root,
                                          const std::filesystem::path& work_dir) {
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
    const std::filesystem::path ck_dir = work_dir / "ckpt";
    const std::filesystem::path tgt_dir = work_dir / "target";
    const std::filesystem::path tap_dir = work_dir / "taps";
    std::filesystem::create_directories(tgt_dir);

    const std::string py_script = (work_dir / "mk_tiny.py").string();
    {
        std::ofstream py(py_script);
        py << "import shutil, sys\n"
           << "from pathlib import Path\n"
           << "sys.path.insert(0, " << "'" << repo_root.string() << "'" << ")\n"
           << "from tools.eval import qwen4_tiny as qt\n"
           << "from tools.packers.qwen4 import pack_qwen4 as pk\n"
           << "cfg = qt.make_tiny_config(vocab_size=640, eos_token_id=273, qsa_budget=8, qsa_ratio=4, mtp=True)\n"
           << "tc = cfg['text_config']\n"
           << "tc.update({'head_dim':256,'indexer_head_dim':128,'linear_key_head_dim':128,'linear_value_head_dim':128,'partial_rotary_factor':0.25})\n"
           << "tc['rope_parameters'].update({'mrope_section':[11,11,10],'partial_rotary_factor':0.25})\n"
           << "qt.write_checkpoint(Path('" << ck_dir.string() << "'), cfg, qt.make_tiny_tensors(cfg, seed=11))\n"
           << "shutil.copy2(Path('" << ck_dir.string() << "') / 'config.json', Path('" << tgt_dir.string() << "') / 'config.json')\n"
           << "pk.pack(Path('" << ck_dir.string() << "'), Path('" << tgt_dir.string() << "') / 'target.dynamo', include_mtp=True, metadata_overrides={'im_end_id':275,'served_model_name':'qwen4-tiny','git_sha':'d2test'})\n"
           << "from tools.packers.qwen4.dynamoq import pack_dynamoq as pd\n"
           << "pd.pack_tiny_dynamoq_bundle(Path('" << ck_dir.string() << "'), Path('" << tgt_dir.string() << "') / 'target-dq.dynamo', include_mtp=True, backend='numpy')\n";
    }
    const std::string cmd = "uv run --with numpy --with safetensors python '" + py_script + "' > '" +
                            (work_dir / "mk_tiny.log").string() + "' 2>&1";
    const int gen_rc = std::system(cmd.c_str());
    CHECK(gen_rc == 0);
    if (gen_rc != 0) {
        std::ifstream log(work_dir / "mk_tiny.log");
        std::string txt((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
        std::fprintf(stderr, "mk_tiny failed (%d):\n%s\n", gen_rc, txt.c_str());
        std::filesystem::remove_all(work_dir, ec);
        return;
    }

    // Compute exact config.json SHA-256 and pair tiny NAX-Draft-16 drafter bundle (taps [0,2], 4 pre_mixer streams)
    std::string cfg_bytes;
    {
        std::ifstream cf(tgt_dir / "config.json", std::ios::binary);
        cfg_bytes.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    }
    CHECK(!cfg_bytes.empty());
    const std::string sha = format::sha256_hex(cfg_bytes.data(), cfg_bytes.size());
    const std::string nd16_path = (work_dir / "nd16_paired.dynamo").string();
    write_synthetic_tiny_nd16_bundle(nd16_path, /*layers=*/2, /*H=*/128, /*nq=*/1, /*nkv=*/1, /*hd=*/128,
                                     /*inter=*/256, /*Vs=*/256, /*pre_streams=*/4, {0u, 2u}, /*lut_base=*/0u, sha);

    auto make_cfg = [&](SpecMode sm, const std::string& draft_path) {
        EngineConfig c;
        c.model_path = (tgt_dir / "target.dynamo").string();
        c.draft_model_path = draft_path;
        c.spec.mode = sm;
        c.max_model_len = 512;
        c.max_num_seqs = 1;
        c.prefill_chunk = 64;
        c.enable_prefix_cache = false;
        c.wire_weights_on_start = true;
        if (const char* md = std::getenv("DYNAMO_METALLIB_DIR")) c.metallib_dir = md;
        else c.metallib_dir = (repo_root / "build" / "metallib").string();
        return c;
    };

    std::vector<int32_t> prompt(40);
    for (uint32_t i = 0; i < 40; ++i) prompt[i] = static_cast<int32_t>((i * 37u + 13u) % 256u);

    // 1. Baseline SpecMode::Off + standalone dump_taps
    auto open_qwen4 = [](const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) -> Status {
        BundleInfo info;
        Status st = peek_bundle_info(cfg.model_path, &info);
        if (!st.ok()) return st;
        return Qwen4Engine::create(cfg, info, out);
    };
    auto clear_d3_env = []() {
        ::unsetenv("DYNAMO_NO_P6D_TREE16");
        ::unsetenv("DYNAMO_NO_P6D_TREE_BRANCH");
        ::unsetenv("DYNAMO_NO_P6B_SUFFIX");
        ::unsetenv("DYNAMO_P6D_BRANCH_THRESH");
    };
    clear_d3_env();

    DebugForwardResult r_off{};
    {
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_qwen4(make_cfg(SpecMode::Off, ""), &eng));
        DebugForwardOptions o;
        o.greedy_tokens = 24;
        o.spec = false;
        CHECK_OK(eng->debug_forward(prompt, o, &r_off));
        CHECK(r_off.gen_tokens.size() == 25u);

        CHECK_OK(eng->dump_taps(prompt, 32u, tap_dir.string()));
        CHECK(std::filesystem::exists(tap_dir / "manifest.json"));
        CHECK(std::filesystem::file_size(tap_dir / "prompt_ids.i32") == 40u * 4u);
        CHECK(std::filesystem::file_size(tap_dir / "top32_ids.i32") == 40u * 32u * 4u);
        CHECK(std::filesystem::file_size(tap_dir / "top32_logits.f32") == 40u * 32u * 4u);
        CHECK(std::filesystem::file_size(tap_dir / "f_t.bf16") == 40u * (3u + 4u) * 128u * 2u);

        std::ifstream f_ids(tap_dir / "top32_ids.i32", std::ios::binary);
        std::ifstream f_lg(tap_dir / "top32_logits.f32", std::ios::binary);
        std::ifstream f_ft(tap_dir / "f_t.bf16", std::ios::binary);
        std::vector<int32_t> tids(40u * 32u);
        std::vector<float> tlgs(40u * 32u);
        std::vector<uint16_t> taps(40u * 7u * 128u);
        f_ids.read(reinterpret_cast<char*>(tids.data()), std::streamsize(tids.size() * 4u));
        f_lg.read(reinterpret_cast<char*>(tlgs.data()), std::streamsize(tlgs.size() * 4u));
        f_ft.read(reinterpret_cast<char*>(taps.data()), std::streamsize(taps.size() * 2u));
        bool ids_ok = true, lg_ok = true, ft_finite = true, ft_nonzero = false;
        for (uint32_t r = 0; r < 40u; ++r) {
            for (uint32_t k = 0; k < 32u; ++k) {
                const int32_t id = tids[size_t(r) * 32u + k];
                const float lg = tlgs[size_t(r) * 32u + k];
                ids_ok = ids_ok && (id >= 0 && id < 640);
                lg_ok = lg_ok && std::isfinite(lg);
                if (k > 0) lg_ok = lg_ok && (tlgs[size_t(r) * 32u + k - 1u] >= lg);
            }
        }
        for (uint16_t b : taps) {
            const float v = bf16_u16_to_f32(b);
            ft_finite = ft_finite && std::isfinite(v);
            if (v != 0.0f) ft_nonzero = true;
        }
        CHECK(ids_ok && lg_ok && ft_finite && ft_nonzero);
    }

    // 2. SpecMode::NaxDraft16 branched tree (R <= 16, sparse QSA pos > 32)
    {
        clear_d3_env();
        ::setenv("DYNAMO_P6D_BRANCH_THRESH", "0.001", 1);
        ::setenv("DYNAMO_NO_P6B_SUFFIX", "1", 1);
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_qwen4(make_cfg(SpecMode::NaxDraft16, nd16_path), &eng));
        CHECK(eng->effective_spec_mode() == SpecMode::NaxDraft16);
        CHECK(eng->server_info().draft_tier == "nax-draft16");
        DebugForwardOptions o;
        o.greedy_tokens = 24;
        o.spec = true;
        DebugForwardResult r_nd16{};
        CHECK_OK(eng->debug_forward(prompt, o, &r_nd16));
        CHECK(r_nd16.gen_tokens == r_off.gen_tokens);
        const auto pc = eng->debug_p6_counters();
        CHECK(pc.dflash2_steps > 0 && pc.dflash2_drafted > 0);
        std::printf("[e2e-d3] SpecMode::NaxDraft16 branched (R<=16, sparse QSA): steps=%llu drafted=%llu accepted=%llu parity=0-bit PASS\n",
                    (unsigned long long)pc.dflash2_steps, (unsigned long long)pc.dflash2_drafted,
                    (unsigned long long)pc.dflash2_accepted);
    }

    // 3. Linear R=16 override (DYNAMO_NO_P6D_TREE_BRANCH=1)
    {
        clear_d3_env();
        ::setenv("DYNAMO_NO_P6D_TREE_BRANCH", "1", 1);
        ::setenv("DYNAMO_NO_P6B_SUFFIX", "1", 1);
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_qwen4(make_cfg(SpecMode::NaxDraft16, nd16_path), &eng));
        DebugForwardOptions o;
        o.greedy_tokens = 24;
        o.spec = true;
        DebugForwardResult r_lin{};
        CHECK_OK(eng->debug_forward(prompt, o, &r_lin));
        CHECK(r_lin.gen_tokens == r_off.gen_tokens);
        const auto pc = eng->debug_p6_counters();
        CHECK(pc.dflash2_steps > 0 && pc.dflash2_drafted > 0);
        std::printf("[e2e-d3] DYNAMO_NO_P6D_TREE_BRANCH=1 (linear R=16): steps=%llu drafted=%llu parity=0-bit PASS\n",
                    (unsigned long long)pc.dflash2_steps, (unsigned long long)pc.dflash2_drafted);
    }

    // 4. Rollback with DYNAMO_NO_P6D_TREE16=1 (R = 8)
    {
        clear_d3_env();
        ::setenv("DYNAMO_NO_P6D_TREE16", "1", 1);
        ::setenv("DYNAMO_NO_P6B_SUFFIX", "1", 1);
        std::unique_ptr<Qwen4Engine> eng;
        Status cs = open_qwen4(make_cfg(SpecMode::NaxDraft16, nd16_path), &eng);
        CHECK_OK(cs);
        if (eng) {
            DebugForwardOptions o;
            o.greedy_tokens = 24;
            o.spec = true;
            DebugForwardResult r_rb{};
            CHECK_OK(eng->debug_forward(prompt, o, &r_rb));
            CHECK(r_rb.gen_tokens == r_off.gen_tokens);
            const auto pc = eng->debug_p6_counters();
            CHECK(pc.dflash2_steps > 0 && pc.dflash2_drafted > 0);
            std::printf("[e2e-d3] DYNAMO_NO_P6D_TREE16=1 (R=8 rollback): steps=%llu drafted=%llu parity=0-bit PASS\n",
                        (unsigned long long)pc.dflash2_steps, (unsigned long long)pc.dflash2_drafted);
        }
    }

    // 5. T > 0 Mode B RRS via serving path (start + submit), seeded determinism
    {
        struct TestCollector {
            std::mutex m;
            std::condition_variable cv;
            std::vector<int32_t> toks;
            FinishReason fr = FinishReason::None;
            RequestMetrics metrics;
            std::string err;
            bool done = false;
            TokenCallback cb() {
                return [this](const TokenStreamEvent& ev) {
                    std::lock_guard<std::mutex> lk(m);
                    toks.insert(toks.end(), ev.token_ids.begin(), ev.token_ids.end());
                    if (ev.finish_reason != FinishReason::None) {
                        fr = ev.finish_reason;
                        metrics = ev.metrics;
                        err = ev.error_message;
                        done = true;
                        cv.notify_all();
                    }
                };
            }
            bool wait() {
                std::unique_lock<std::mutex> lk(m);
                return cv.wait_for(lk, std::chrono::seconds(120), [&] { return done; });
            }
        };

        clear_d3_env();
        ::setenv("DYNAMO_P6D_BRANCH_THRESH", "0.001", 1);
        ::setenv("DYNAMO_NO_P6B_SUFFIX", "1", 1);
        EngineConfig cfg = make_cfg(SpecMode::NaxDraft16, nd16_path);
        cfg.spec.sampled_spec = true;
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_qwen4(cfg, &eng));
        CHECK_OK(eng->start());

        SamplingParams sp;
        sp.temperature = 0.8f;
        sp.seed = 42;
        sp.has_seed = true;
        sp.max_tokens = 24;
        sp.ignore_eos = true;

        auto run_one = [&](uint64_t id) {
            TestCollector c;
            GenerationRequest req;
            req.request_id = id;
            req.prompt_tokens = prompt;
            req.sampling = sp;
            CHECK_OK(eng->submit(req, c.cb()));
            CHECK(c.wait());
            CHECK(c.fr == FinishReason::Length);
            return c.toks;
        };
        const auto s1 = run_one(1u);
        const auto s2 = run_one(2u);
        bool valid = (s1.size() == 24u);
        for (int32_t id : s1) valid = valid && (id >= 0 && id < 640);
        CHECK(valid);
        CHECK(s1 == s2);
        const auto pc = eng->debug_p6_counters();
        CHECK(pc.dflash2_steps > 0 && pc.dflash2_drafted > 0);
        eng->stop();
        std::printf("[e2e-d3] T>0 Mode B RRS (submit, seed=42): tokens=%zu repeatable=%d steps=%llu PASS\n",
                    s1.size(), int(s1 == s2), (unsigned long long)pc.dflash2_steps);
    }

    // 6. Tier-0 Suffix + NAX-Draft-16 cascade on suffix-friendly 58-token prompt
    {
        clear_d3_env();
        ::setenv("DYNAMO_P6D_BRANCH_THRESH", "0.001", 1);
        std::vector<int32_t> rep_prompt = prompt;
        bool fixed = false;
        DebugForwardResult r_rep_off{};
        {
            std::unique_ptr<Qwen4Engine> eng;
            CHECK_OK(open_qwen4(make_cfg(SpecMode::Off, ""), &eng));
            DebugForwardOptions o0;
            DebugForwardResult rt;
            CHECK_OK(eng->debug_forward(prompt, o0, &rt));
            int32_t z = rt.gen_tokens[0];
            for (int it = 0; it < 12; ++it) {
                std::vector<int32_t> q(prompt.end() - 6, prompt.end());
                q.push_back(z);
                q.insert(q.end(), prompt.begin(), prompt.begin() + 11);
                q.insert(q.end(), prompt.begin(), prompt.end());
                CHECK_OK(eng->debug_forward(q, o0, &rt));
                rep_prompt = std::move(q);
                if (rt.gen_tokens[0] == z) {
                    fixed = true;
                    break;
                }
                z = rt.gen_tokens[0];
            }
            CHECK(fixed);
            DebugForwardOptions o;
            o.greedy_tokens = 24;
            o.spec = false;
            CHECK_OK(eng->debug_forward(rep_prompt, o, &r_rep_off));
        }
        DebugForwardResult r_rep_cas{};
        {
            std::unique_ptr<Qwen4Engine> eng;
            CHECK_OK(open_qwen4(make_cfg(SpecMode::NaxDraft16, nd16_path), &eng));
            DebugForwardOptions o;
            o.greedy_tokens = 24;
            o.spec = true;
            CHECK_OK(eng->debug_forward(rep_prompt, o, &r_rep_cas));
            CHECK(r_rep_cas.gen_tokens == r_rep_off.gen_tokens);
            const auto pc = eng->debug_p6_counters();
            CHECK(pc.suffix_steps > 0 && pc.suffix_drafted > 0);
            std::printf("[e2e-d3] Tier-0 Suffix + NAX-Draft-16 cascade: suffix_steps=%llu nd16_steps=%llu parity=0-bit PASS\n",
                        (unsigned long long)pc.suffix_steps, (unsigned long long)pc.dflash2_steps);
        }
    }

    // 7. Round 2: single-pass snapshot, batched c = 2..4 verify, MorphSpec, prefault policy (qwen4_r2_cases.hpp)
    clear_d3_env();
    ::setenv("DYNAMO_P6D_BRANCH_THRESH", "0.001", 1);
    {
        const EngineConfig off_cfg = make_cfg(SpecMode::Off, ""), nd_cfg = make_cfg(SpecMode::NaxDraft16, nd16_path);
        r2::test_policies(off_cfg.model_path);
        r2::test_snapshot(open_qwen4, off_cfg);
        r2::test_batch_spec(open_qwen4, off_cfg, nd_cfg);
        EngineConfig dq_off = off_cfg, dq_nd = nd_cfg;
        dq_off.model_path = dq_nd.model_path = (tgt_dir / "target-dq.dynamo").string();
        r2::test_batch_spec_dynamoq(open_qwen4, dq_off, dq_nd);
        r2::test_morph(open_qwen4, off_cfg, nd_cfg);
    }

    clear_d3_env();
    std::filesystem::remove_all(work_dir, ec);
}

void probe_35b_dynamoq(const std::filesystem::path& repo_root, const std::string& model_path,
                       const std::string& tok_dir, const std::string& draft_path,
                       const std::string& prompt_file, uint32_t prefix_len, bool assert_accept) {
    auto open_cfg = [&](SpecMode sm, const std::string& dp) {
        EngineConfig c;
        c.model_path = model_path;
        c.tokenizer_dir = tok_dir;
        c.draft_model_path = dp;
        c.spec.mode = sm;
        c.max_model_len = 512;
        c.max_num_seqs = 1;
        c.prefill_chunk = 64;
        c.enable_prefix_cache = false;
        c.wire_weights_on_start = true;
        if (const char* md = std::getenv("DYNAMO_METALLIB_DIR")) c.metallib_dir = md;
        else c.metallib_dir = (repo_root / "build" / "metallib").string();
        return c;
    };
    auto open_q4 = [](const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) -> Status {
        BundleInfo info;
        Status st = peek_bundle_info(cfg.model_path, &info);
        if (!st.ok()) return st;
        return Qwen4Engine::create(cfg, info, out);
    };

    std::vector<int32_t> prompt;
    if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary | std::ios::ate);
        CHECK(pf.good());
        const auto sz = pf.tellg();
        pf.seekg(0);
        const size_t n = static_cast<size_t>(sz) / 4u;
        prompt.resize(n);
        pf.read(reinterpret_cast<char*>(prompt.data()), std::streamsize(n * 4u));
        if (prefix_len > 0 && prefix_len < prompt.size()) prompt.resize(prefix_len);
    } else {
        prompt.resize(40);
        for (uint32_t i = 0; i < 40u; ++i) prompt[i] = static_cast<int32_t>(100u + (i * 97u) % 5000u);
    }
    CHECK(!prompt.empty());

    DebugForwardResult r_off{};
    {
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_q4(open_cfg(SpecMode::Off, ""), &eng));
        DebugForwardOptions o;
        o.greedy_tokens = 16;
        o.spec = false;
        CHECK_OK(eng->debug_forward(prompt, o, &r_off));
        CHECK(r_off.gen_tokens.size() == 17u);
    }
    ::setenv("DYNAMO_P6D_BRANCH_THRESH", "0.001", 1);
    ::setenv("DYNAMO_NO_P6B_SUFFIX", "1", 1);
    {
        std::unique_ptr<Qwen4Engine> eng;
        CHECK_OK(open_q4(open_cfg(SpecMode::NaxDraft16, draft_path), &eng));
        DebugForwardOptions o;
        o.greedy_tokens = 16;
        o.spec = true;
        DebugForwardResult r_nd16{};
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_OK(eng->debug_forward(prompt, o, &r_nd16));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(r_nd16.gen_tokens == r_off.gen_tokens);
        const auto pc = eng->debug_p6_counters();
        CHECK(pc.dflash2_steps > 0 && pc.dflash2_drafted > 0);
        if (assert_accept) CHECK(pc.dflash2_accepted > 0);
        std::printf("[35b-probe] Qwen4 DynamoQ + NAX-Draft-16 (branched R<=16): steps=%llu drafted=%llu accepted=%llu parity=%s (%.1f ms)\n",
                    (unsigned long long)pc.dflash2_steps, (unsigned long long)pc.dflash2_drafted,
                    (unsigned long long)pc.dflash2_accepted,
                    (r_nd16.gen_tokens == r_off.gen_tokens ? "0-bit PASS" : "FAIL"), ms);
    }
    ::unsetenv("DYNAMO_P6D_BRANCH_THRESH");
    ::unsetenv("DYNAMO_NO_P6B_SUFFIX");
}

void dump_greedy_trajectory(const std::filesystem::path& repo_root, const std::string& model_path,
                            const std::string& tok_dir, const std::string& prompt_file, uint32_t gen_len,
                            const std::string& traj_out) {
    EngineConfig c;
    c.model_path = model_path;
    c.tokenizer_dir = tok_dir;
    c.spec.mode = SpecMode::Off;
    c.max_model_len = 512;
    c.max_num_seqs = 1;
    c.prefill_chunk = 64;
    c.enable_prefix_cache = false;
    c.wire_weights_on_start = true;
    if (const char* md = std::getenv("DYNAMO_METALLIB_DIR")) c.metallib_dir = md;
    else c.metallib_dir = (repo_root / "build" / "metallib").string();

    BundleInfo info;
    CHECK_OK(peek_bundle_info(c.model_path, &info));
    std::unique_ptr<Qwen4Engine> eng;
    CHECK_OK(Qwen4Engine::create(c, info, &eng));

    std::ifstream pf(prompt_file, std::ios::binary | std::ios::ate);
    CHECK(pf.good());
    const size_t n = static_cast<size_t>(pf.tellg()) / 4u;
    pf.seekg(0);
    std::vector<int32_t> prompt(n);
    pf.read(reinterpret_cast<char*>(prompt.data()), std::streamsize(n * 4u));

    DebugForwardOptions o;
    o.greedy_tokens = gen_len;
    o.spec = false;
    DebugForwardResult res{};
    CHECK_OK(eng->debug_forward(prompt, o, &res));
    CHECK(res.gen_tokens.size() >= gen_len);

    std::vector<int32_t> traj = prompt;
    traj.insert(traj.end(), res.gen_tokens.begin(), res.gen_tokens.begin() + gen_len);
    std::ofstream of(traj_out, std::ios::binary | std::ios::trunc);
    of.write(reinterpret_cast<const char*>(traj.data()), std::streamsize(traj.size() * 4u));
    CHECK(of.good());
    std::printf("[dump-greedy] wrote %zu trajectory tokens (%zu prompt + %u generated) to %s\n", traj.size(),
                prompt.size(), gen_len, traj_out.c_str());
}

// ---------------------------------------------------------------------------------------------------------
// --bench: Real 35B geometry M5 Max proposal latency (V_s = 32768 & 65536)
// ---------------------------------------------------------------------------------------------------------
void bench_nd16_35b(Gpu& g) {
    for (uint32_t vs : {32768u, 65536u}) {
        NaxDraft16Config cfg{};
        cfg.shortlist_size = vs;
        std::unique_ptr<Qwen4NaxDraft16> nd16;
        CHECK_OK(Qwen4NaxDraft16::create_synthetic_for_bench(*g.dev, cfg, true, &nd16));
        std::memset(nd16->x0_scratch().host_ptr, 0, nd16->x0_scratch().size);

        for (int w = 0; w < 10; ++w) {
            TreePlan plan{};
            CHECK_OK(nd16->propose_tree(*g.s, 0, nd16->x0_scratch(), 1, 0u, 3u, 0.1f, &plan, true));
        }

        std::vector<double> wall_ms(50), gpu_ms(50);
        for (int i = 0; i < 50; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            TreePlan plan{};
            CHECK_OK(nd16->propose_tree(*g.s, 0, nd16->x0_scratch(), 1, 0u, 3u, 0.1f, &plan, true));
            const auto t1 = std::chrono::steady_clock::now();
            wall_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            gpu_ms[i]  = g.s->last_gpu_duration_us() / 1000.0;
        }
        std::sort(wall_ms.begin(), wall_ms.end());
        std::sort(gpu_ms.begin(), gpu_ms.end());
        const double w_med = wall_ms[25], w_p90 = wall_ms[45];
        const double g_med = gpu_ms[25],  g_p90 = gpu_ms[45];
        const double mib = double(nd16->weight_bytes()) / (1024.0 * 1024.0);
        const double eff_gbps = (g_med > 0.0) ? (double(nd16->weight_bytes()) / (g_med * 1e6)) : 0.0;
        std::printf("[bench] NAX-Draft-16 35B-geom V_s=%u (weights=%.1f MiB): gpu=%.3f/%.3f ms (med/p90)  wall=%.3f/%.3f ms  bw=%.1f GB/s\n",
                    vs, mib, g_med, g_p90, w_med, w_p90, eff_gbps);
    }
}

// ---------------------------------------------------------------------------------------------------------
// NAX-Draft-16 v2 / DFlash2-NAX: dynamic conv kernel, direct KV ingest, adaptive-K plan helper
// ---------------------------------------------------------------------------------------------------------
inline float bf_round(float x) noexcept { return bf16_u16_to_f32(f32_to_bf16_u16(x)); }

double nd16_rel_l2(const uint16_t* got, const std::vector<uint16_t>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = double(bf16_u16_to_f32(got[i])), b = double(bf16_u16_to_f32(ref[i]));
        num += (a - b) * (a - b);
        den += b * b;
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

// CPU model of qw4_nd16_dyn_conv in IEEE FP32 (identical statement order to the kernel). `fma2` models the legal
// single-rounding contraction of the second tap (`acc + k1 * x[t - 1]`) that the Metal compiler may apply.
void nd16_ref_dyn_conv(const uint16_t* x, const uint16_t* dyn, const uint16_t* base, uint32_t branch,
                       const uint16_t* res, uint16_t* out, uint32_t T, uint32_t H, uint32_t gs, uint32_t G, bool fma2) {
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t ch = 0; ch < H; ++ch) {
            const uint32_t g = ch / gs;
            const float k0 = bf16_u16_to_f32(base[size_t(2u * branch) * H + ch]) +
                             bf16_u16_to_f32(dyn[size_t(t) * 4u * G + size_t(2u * branch) * G + g]);
            float acc = k0 * bf16_u16_to_f32(x[size_t(t) * H + ch]);
            if (t > 0u) {
                const float k1 = bf16_u16_to_f32(base[size_t(2u * branch + 1u) * H + ch]) +
                                 bf16_u16_to_f32(dyn[size_t(t) * 4u * G + size_t(2u * branch + 1u) * G + g]);
                const float xp = bf16_u16_to_f32(x[size_t(t - 1u) * H + ch]);
                if (fma2) {
                    acc = std::fmaf(k1, xp, acc);
                } else {
                    const float prod = k1 * xp;
                    acc = acc + prod;
                }
            }
            if (res != nullptr) acc = acc + bf16_u16_to_f32(res[size_t(t) * H + ch]);
            out[size_t(t) * H + ch] = f32_to_bf16_u16(acc);
        }
    }
}

std::vector<uint16_t> nd16_o_conv(const std::vector<uint16_t>& x, const std::vector<uint16_t>& dyn,
                                  const std::vector<uint16_t>& base, uint32_t branch, const std::vector<uint16_t>* res,
                                  uint32_t T, uint32_t H, uint32_t gs, uint32_t G) {
    std::vector<uint16_t> out(size_t(T) * H);
    nd16_ref_dyn_conv(x.data(), dyn.data(), base.data(), branch, res ? res->data() : nullptr, out.data(), T, H, gs, G,
                      false);
    return out;
}

std::vector<uint16_t> nd16_o_linear(const std::vector<uint16_t>& x, const QuantizedMat& qm, uint32_t M, uint32_t N,
                                    uint32_t K) {
    const std::vector<float> y = oracle_q4_linear(x, qm, M, N, K);
    std::vector<uint16_t> o(y.size());
    for (size_t i = 0; i < y.size(); ++i) o[i] = f32_to_bf16_u16(y[i]);
    return o;
}

// nd16 rounding: y = rA(rA(x * inv) * w).
std::vector<uint16_t> nd16_o_rmsnorm(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w, uint32_t rows,
                                     uint32_t dim, float eps) {
    std::vector<uint16_t> y(size_t(rows) * dim);
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double v = double(bf16_u16_to_f32(x[size_t(r) * dim + i]));
            ss += v * v;
        }
        const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(eps)));
        for (uint32_t i = 0; i < dim; ++i) {
            y[size_t(r) * dim + i] =
                f32_to_bf16_u16(bf_round(bf16_u16_to_f32(x[size_t(r) * dim + i]) * inv) * bf16_u16_to_f32(w[i]));
        }
    }
    return y;
}

// One head: per-head RMSNorm (nd16 rounding) + NeoX RoPE at `pos` -> hd BF16.
void nd16_o_head_rope(const uint16_t* in, const std::vector<uint16_t>& w, uint32_t hd, float eps, uint32_t pos,
                      const std::vector<float>& inv_freq, uint16_t* out) {
    double ss = 0.0;
    for (uint32_t d = 0; d < hd; ++d) {
        const double v = double(bf16_u16_to_f32(in[d]));
        ss += v * v;
    }
    const float inv = float(1.0 / std::sqrt(ss / double(hd) + double(eps)));
    std::vector<float> xn(hd);
    for (uint32_t d = 0; d < hd; ++d) {
        xn[d] = bf_round(bf_round(bf16_u16_to_f32(in[d]) * inv) * bf16_u16_to_f32(w[d]));
    }
    const uint32_t half = hd / 2u;
    for (uint32_t d = 0; d < hd; ++d) {
        const uint32_t i = d < half ? d : d - half;
        const float angle = float(pos) * inv_freq[i];
        const float cs = std::cos(angle), sn = std::sin(angle);
        const float other = xn[d < half ? d + half : d - half];
        out[d] = f32_to_bf16_u16(d < half ? (xn[d] * cs - other * sn) : (xn[d] * cs + other * sn));
    }
}

// Slot ring buffers in `for_each_buffer` order: slot s ring_k / ring_v are the first buffers allocated (slots * 2).
struct Nd16RingCapture {
    MetalBuffer b[4];
    uint32_t    n = 0;
};

Nd16RingCapture nd16_capture_rings(const Qwen4NaxDraft16& nd) {
    Nd16RingCapture rc;
    nd.for_each_buffer(
        [](const MetalBuffer& b, void* ctx) {
            auto* r = static_cast<Nd16RingCapture*>(ctx);
            if (r->n < 4u) r->b[r->n++] = b;
        },
        &rc);
    return rc;
}

constexpr const char* kNd16TestSha = "14f1a743b1ba0000111122223333444455556666777788889999aaaabbbbcccc";

// qw4_nd16_dyn_conv exactness: T = 1..16, branch 0 / 1, no residual / residual / residual in place (out == res, as wired
// in the layer pass), tail threadgroup (H = 320), out-of-range guard.
void test_nd16_dyn_conv_kernel(Gpu& g) {
    static_assert(sizeof(Qw4Nd16DynConvParams) == 32, "Qw4Nd16DynConvParams must be 32 bytes");
    MetalPipeline pipe;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_dyn_conv", &pipe));

    constexpr uint32_t H = 320u, gs = 16u, G = H / gs, Tmax = 16u;
    std::mt19937 rng(0xD7C0u);
    std::normal_distribution<float> nx(0.0f, 0.7f), nbase(0.5f, 0.3f), ndyn(0.0f, 0.3f);

    MetalBuffer bx, bdyn, bbase, bres, bout;
    CHECK_OK(g.dev->alloc_shared(uint64_t(Tmax) * H * 2u, 128, &bx));
    CHECK_OK(g.dev->alloc_shared(uint64_t(Tmax) * 4u * G * 2u, 128, &bdyn));
    CHECK_OK(g.dev->alloc_shared(uint64_t(4u) * H * 2u, 128, &bbase));
    CHECK_OK(g.dev->alloc_shared(uint64_t(Tmax) * H * 2u, 128, &bres));
    CHECK_OK(g.dev->alloc_shared(uint64_t(Tmax) * H * 2u, 128, &bout));
    auto* px = static_cast<uint16_t*>(bx.host_ptr);
    auto* pdyn = static_cast<uint16_t*>(bdyn.host_ptr);
    auto* pbase = static_cast<uint16_t*>(bbase.host_ptr);
    auto* pres = static_cast<uint16_t*>(bres.host_ptr);
    auto* pout = static_cast<uint16_t*>(bout.host_ptr);

    uint32_t combos = 0, mismatches = 0, guard_bad = 0, fma_only = 0;
    for (uint32_t T = 1u; T <= Tmax; ++T) {
        for (uint32_t branch = 0u; branch < 2u; ++branch) {
            for (uint32_t mode = 0u; mode < 3u; ++mode) { // 0: no res | 1: res, separate out | 2: res, out == res
                for (uint32_t i = 0; i < Tmax * H; ++i) px[i] = f32_to_bf16_u16(nx(rng));
                for (uint32_t i = 0; i < Tmax * 4u * G; ++i) pdyn[i] = f32_to_bf16_u16(ndyn(rng));
                for (uint32_t i = 0; i < 4u * H; ++i) pbase[i] = f32_to_bf16_u16(nbase(rng));
                for (uint32_t i = 0; i < Tmax * H; ++i) pres[i] = f32_to_bf16_u16(nx(rng));
                for (uint32_t i = 0; i < Tmax * H; ++i) pout[i] = 0xFFFFu; // poison (NaN)
                const std::vector<uint16_t> res_copy(pres, pres + size_t(Tmax) * H);

                Qw4Nd16DynConvParams p{};
                p.rows = T;
                p.H = H;
                p.group_size = gs;
                p.G = G;
                p.branch = branch;
                p.has_res = (mode == 0u) ? 0u : 1u;

                const BufferView out_view = (mode == 2u) ? bres.view() : bout.view();
                CHECK_OK(g.s->begin_frame());
                const std::array<BufferView, 5> bufs = {bx.view(), bdyn.view(), bbase.view(), bres.view(), out_view};
                g.s->dispatch_threadgroups(pipe, (H + 255u) / 256u, T, 1u, 256u, 1u, 1u, bufs.data(), 5u, &p, sizeof(p),
                                           0u);
                uint64_t ev = 0;
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));

                std::vector<uint16_t> ea(size_t(T) * H), eb(size_t(T) * H);
                const uint16_t* res_ptr = (mode == 0u) ? nullptr : res_copy.data();
                nd16_ref_dyn_conv(px, pdyn, pbase, branch, res_ptr, ea.data(), T, H, gs, G, false);
                nd16_ref_dyn_conv(px, pdyn, pbase, branch, res_ptr, eb.data(), T, H, gs, G, true);
                const uint16_t* got = (mode == 2u) ? pres : pout;
                for (size_t i = 0; i < ea.size(); ++i) {
                    if (got[i] != ea[i]) {
                        if (got[i] == eb[i]) ++fma_only;
                        else ++mismatches;
                    }
                }
                // Rows >= T must be untouched (poison / original residual).
                for (size_t i = size_t(T) * H; i < size_t(Tmax) * H; ++i) {
                    if (mode == 2u ? (pres[i] != res_copy[i]) : (pout[i] != 0xFFFFu)) ++guard_bad;
                }
                ++combos;
            }
        }
    }
    std::printf("[v2] qw4_nd16_dyn_conv: %u combos (T=1..16 x branch x res/inplace) mismatches=%u fma-contracted=%u guard=%u\n",
                combos, mismatches, fma_only, guard_bad);
    CHECK(mismatches == 0u);
    CHECK(guard_bad == 0u);
}

// Config parsing (backward-compatible defaults, explicit overrides, validation) via synthetic tiny bundles.
void test_nd16_v2_config(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    constexpr uint32_t layers = 1, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    const std::string sha = kNd16TestSha;
    const std::string path = (work_dir / "cfg_nd16.dynamo").string();

    auto write = [&](const Nd16V2Opts* v2) {
        write_synthetic_tiny_nd16_bundle(path, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, v2, nullptr);
    };
    auto load = [&](std::unique_ptr<Qwen4NaxDraft16>* out) {
        NaxDraft16Options o;
        o.path = path;
        o.expected_target_config_sha256 = sha;
        return Qwen4NaxDraft16::load(*g.dev, o, out);
    };
    auto pair_ok = [&]() {
        NaxDraft16Options o;
        o.path = path;
        o.allow_unpaired_for_test = true;
        return check_nd16_pairing(o, nullptr).ok();
    };

    // (a) v1 bundle (no v2 keys): exact v1 defaults.
    {
        write(nullptr);
        std::unique_ptr<Qwen4NaxDraft16> nd;
        CHECK_OK(load(&nd));
        if (nd) {
            const NaxDraft16Config& c = nd->config();
            CHECK(!c.direct_kv_ingest && c.use_group_rms && !c.has_dyn_conv);
            CHECK(c.conv_group_size == 16u && c.conv_kp_dim == 512u);
        }
    }
    // (b) direct_kv_ingest only: use_group_rms defaults to false.
    {
        Nd16V2Opts v2;
        v2.direct_kv_ingest = true;
        write(&v2);
        std::unique_ptr<Qwen4NaxDraft16> nd;
        CHECK_OK(load(&nd));
        if (nd) {
            const NaxDraft16Config& c = nd->config();
            CHECK(c.direct_kv_ingest && !c.use_group_rms && !c.has_dyn_conv);
            CHECK(c.conv_group_size == 16u && c.conv_kp_dim == 512u);
        }
    }
    // (c) explicit use_group_rms overrides both ways.
    for (int explicit_rms = 0; explicit_rms < 2; ++explicit_rms) {
        for (int direct = 0; direct < 2; ++direct) {
            Nd16V2Opts v2;
            v2.direct_kv_ingest = (direct != 0);
            v2.use_group_rms = explicit_rms;
            write(&v2);
            std::unique_ptr<Qwen4NaxDraft16> nd;
            CHECK_OK(load(&nd));
            if (nd) {
                CHECK(nd->config().use_group_rms == (explicit_rms != 0));
                CHECK(nd->config().direct_kv_ingest == (direct != 0));
            }
        }
    }
    // (d) dyn conv geometry accepted + tensors loaded.
    {
        // v1 scratch size first (the bundle file is rewritten afterwards, so the v1 instance is released before).
        uint64_t v1_scratch = 0;
        {
            write(nullptr);
            std::unique_ptr<Qwen4NaxDraft16> v1;
            CHECK_OK(load(&v1));
            if (v1) v1_scratch = v1->scratch_bytes();
        }
        Nd16V2Opts v2;
        v2.direct_kv_ingest = true;
        v2.has_dyn_conv = true;
        write(&v2);
        std::unique_ptr<Qwen4NaxDraft16> nd;
        CHECK_OK(load(&nd));
        if (nd) {
            const NaxDraft16Config& c = nd->config();
            CHECK(c.has_dyn_conv && c.conv_group_size == 4u && c.conv_kp_dim == 128u && c.conv_groups() == 32u);
            // dyn_buf_ + conv_buf_ + tmp_out_ scratch is added only for has_dyn_conv (v1 scratch is unchanged).
            const uint32_t max_rows = std::max(c.block_size, kNd16MaxIngestRows);
            const uint64_t extra = uint64_t(max_rows) * (c.conv_kp_dim + 2u * c.hidden) * 2ULL;
            CHECK(v1_scratch != 0u && nd->scratch_bytes() >= v1_scratch + extra);
        }
    }
    // (e) invalid dyn-conv geometry is rejected (JSON only; no dyn tensors needed).
    struct Bad { uint32_t gs, kp; const char* why; };
    const Bad bads[] = {
        {4u, 256u, "conv_kp_dim != 4 * (hidden / group_size)"},
        {3u, 172u, "hidden % group_size != 0"},
        {0u, 0u, "group_size == 0"},
        {16u, 32u, "conv_kp_dim % 128 != 0"},
    };
    for (const Bad& b : bads) {
        Nd16V2Opts v2;
        v2.direct_kv_ingest = true;
        v2.has_dyn_conv = true;
        v2.conv_group_size = b.gs;
        v2.conv_kp_dim = b.kp;
        v2.emit_dyn_tensors = false;
        write(&v2);
        const bool ok = pair_ok();
        if (ok) std::fprintf(stderr, "v2 config accepted invalid geometry: %s\n", b.why);
        CHECK(!ok);
    }
    // (f) has_dyn_conv with valid geometry but missing dyn-conv tensors -> load fails.
    {
        Nd16V2Opts v2;
        v2.direct_kv_ingest = true;
        v2.has_dyn_conv = true;
        v2.emit_dyn_tensors = false;
        write(&v2);
        CHECK(pair_ok());
        std::unique_ptr<Qwen4NaxDraft16> nd;
        CHECK(!load(&nd).ok());
    }
    std::printf("[v2] NAX-Draft-16 v2 config defaults / overrides / validation PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// direct_kv_ingest + !use_group_rms + has_dyn_conv: GPU vs CPU oracle (fc -> hidden_norm -> k/v proj -> k_norm + RoPE
// ring writes; dynamic-conv block forward), plus rows-exactness of ingest (rows = 7 vs 7 x rows = 1).
void test_nd16_v2_direct_ingest_dyn_conv(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    const std::string path = (work_dir / "v2_nd16.dynamo").string();
    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    constexpr uint32_t fin = 4u * H; // 2 taps + 2 pre-mixer streams
    constexpr uint32_t qd = nq * hd, kvd = nkv * hd, P = 7u, T = 16u;
    const std::string sha = kNd16TestSha;

    Nd16V2Opts v2;
    v2.direct_kv_ingest = true; // use_group_rms omitted -> false
    v2.has_dyn_conv = true;
    Nd16BundleWeights W;
    write_synthetic_tiny_nd16_bundle(path, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &v2, &W);

    NaxDraft16Options o;
    o.path = path;
    o.slots = 2u;
    o.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4NaxDraft16> nd;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o, &nd));
    if (!nd) return;
    const NaxDraft16Config& cfg = nd->config();
    CHECK(cfg.direct_kv_ingest && !cfg.use_group_rms && cfg.has_dyn_conv);
    const uint32_t cap = cfg.ring_cap();
    const uint32_t gs = cfg.conv_group_size, G = cfg.conv_groups(), kp = cfg.conv_kp_dim;
    const Nd16RingCapture rc = nd16_capture_rings(*nd);
    CHECK(rc.n == 4u);
    const auto* rk0 = static_cast<const uint16_t*>(rc.b[0].host_ptr);
    const auto* rv0 = static_cast<const uint16_t*>(rc.b[1].host_ptr);
    const auto* rk1 = static_cast<const uint16_t*>(rc.b[2].host_ptr);
    const auto* rv1 = static_cast<const uint16_t*>(rc.b[3].host_ptr);

    std::mt19937 rng(0xA11CEu);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    MetalBuffer taps;
    CHECK_OK(g.dev->alloc_shared(uint64_t(P) * fin * 2u, 128, &taps));
    std::vector<uint16_t> taps_vec(size_t(P) * fin);
    for (uint16_t& v : taps_vec) v = f32_to_bf16_u16(dist(rng));
    std::memcpy(taps.host_ptr, taps_vec.data(), taps_vec.size() * 2u);
    std::vector<uint16_t> x0_vec(size_t(T) * H);
    for (uint16_t& v : x0_vec) v = f32_to_bf16_u16(dist(rng));
    std::memcpy(nd->x0_scratch().host_ptr, x0_vec.data(), x0_vec.size() * 2u);

    // ---- Slot 0: one rows = 7 ingest.
    CHECK_OK(nd16_run_ingest(g, *nd, 0, taps, fin, P, 0u));
    CHECK(nd->slot_kv_len(0) == P);
    const auto* hf_ptr = static_cast<const uint16_t*>(nd->hfinal_view().host_ptr);
    const std::vector<uint16_t> hf7(hf_ptr, hf_ptr + size_t(P) * H); // fc -> hidden_norm only (no layer passes)

    // Stage 1 oracle: fc (no group RMS: taps feed fc directly) -> hidden_norm.
    {
        const std::vector<uint16_t> fc = nd16_o_linear(taps_vec, W.q4.at("fc.weight"), P, H, fin);
        const std::vector<uint16_t> hn = nd16_o_rmsnorm(fc, W.bf.at("hidden_norm.weight"), P, H, cfg.rms_eps);
        const double rel = nd16_rel_l2(hf7.data(), hn);
        std::printf("[v2] direct ingest stage 1 (fc + hidden_norm, rows=%u) rel_l2=%.3e\n", P, rel);
        CHECK(rel <= 2e-2);
    }

    // Stage 2 oracle: per-layer k_proj / v_proj of the GPU hfinal -> k_norm + RoPE (K) / copy (V) at ring[pos].
    std::vector<float> inv_freq(hd / 2u);
    for (uint32_t i = 0; i < hd / 2u; ++i) inv_freq[i] = std::pow(cfg.rope_theta, -2.0f * float(i) / float(hd));
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string pf = "layers." + std::to_string(l) + ".";
        const std::vector<uint16_t> kq = nd16_o_linear(hf7, W.q4.at(pf + "self_attn.k_proj.weight"), P, kvd, H);
        const std::vector<uint16_t> vq = nd16_o_linear(hf7, W.q4.at(pf + "self_attn.v_proj.weight"), P, kvd, H);
        std::vector<uint16_t> k_ref(size_t(P) * kvd), v_ref(size_t(P) * kvd), k_got(size_t(P) * kvd), v_got(size_t(P) * kvd);
        for (uint32_t r = 0; r < P; ++r) {
            for (uint32_t h = 0; h < nkv; ++h) {
                nd16_o_head_rope(kq.data() + size_t(r) * kvd + h * hd, W.bf.at(pf + "self_attn.k_norm.weight"), hd,
                                 cfg.rms_eps, r, inv_freq, k_ref.data() + size_t(r) * kvd + h * hd);
            }
            std::memcpy(v_ref.data() + size_t(r) * kvd, vq.data() + size_t(r) * kvd, size_t(kvd) * 2u);
            const size_t ro = (size_t(l) * cap + (r % cap)) * kvd;
            std::memcpy(k_got.data() + size_t(r) * kvd, rk0 + ro, size_t(kvd) * 2u);
            std::memcpy(v_got.data() + size_t(r) * kvd, rv0 + ro, size_t(kvd) * 2u);
        }
        const double rk = nd16_rel_l2(k_got.data(), k_ref), rvv = nd16_rel_l2(v_got.data(), v_ref);
        std::printf("[v2] direct ingest layer %u ring K rel_l2=%.3e  V rel_l2=%.3e\n", l, rk, rvv);
        CHECK(rk <= 1e-2);
        CHECK(rvv <= 1e-2);
    }

    // ---- Rows-exactness: slot 1 = seven rows = 1 ingests; ring K/V rows and the fc/hidden_norm row must be bit-equal.
    std::vector<uint16_t> hf_row_last;
    for (uint32_t r = 0; r < P; ++r) {
        CHECK_OK(g.s->begin_frame());
        CHECK_OK(nd->encode_ingest(*g.s, 1, taps.view(uint64_t(r) * fin * 2u, uint64_t(fin) * 2u), fin, 1u, r));
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
        if (r + 1u == P) hf_row_last.assign(hf_ptr, hf_ptr + H);
    }
    CHECK(nd->slot_kv_len(1) == P);
    CHECK(hf_row_last.size() == size_t(H) &&
          std::memcmp(hf_row_last.data(), hf7.data() + size_t(P - 1u) * H, size_t(H) * 2u) == 0);
    uint32_t row_diffs = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t r = 0; r < P; ++r) {
            const size_t ro = (size_t(l) * cap + (r % cap)) * kvd;
            if (std::memcmp(rk0 + ro, rk1 + ro, size_t(kvd) * 2u) != 0) ++row_diffs;
            if (std::memcmp(rv0 + ro, rv1 + ro, size_t(kvd) * 2u) != 0) ++row_diffs;
        }
    }
    std::printf("[v2] direct ingest rows-exactness (rows=7 vs 7 x rows=1): differing ring rows=%u\n", row_diffs);
    CHECK(row_diffs == 0u);

    // ---- Block forward with dynamic conv: GPU hfinal (post-layer residual stream) vs CPU oracle.
    std::vector<float> logits0, logits1;
    CHECK_OK(nd16_run_block(g, *nd, 0, P, &logits0));
    {
        bool finite = true;
        for (float v : logits0) finite = finite && std::isfinite(v);
        CHECK(finite);
    }
    const auto* hb_ptr = static_cast<const uint16_t*>(nd->hfinal_view().host_ptr);
    const std::vector<uint16_t> x_gpu(hb_ptr, hb_ptr + size_t(T) * H);

    std::vector<uint16_t> x = x0_vec;
    const double scale = 1.0 / std::sqrt(double(hd));
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string pf = "layers." + std::to_string(l) + ".";
        auto Wq = [&](const char* n) -> const QuantizedMat& { return W.q4.at(pf + n); };
        auto Wb = [&](const char* n) -> const std::vector<uint16_t>& { return W.bf.at(pf + n); };

        std::vector<uint16_t> n = nd16_o_rmsnorm(x, Wb("input_layernorm.weight"), T, H, cfg.rms_eps);
        std::vector<uint16_t> dyn = nd16_o_linear(n, Wq("attention_conv.kernel_projection.weight"), T, kp, H);
        std::vector<uint16_t> cc = nd16_o_conv(n, dyn, Wb("attention_conv.base_kernel"), 0u, nullptr, T, H, gs, G);
        const std::vector<uint16_t> q = nd16_o_linear(cc, Wq("self_attn.q_proj.weight"), T, qd, H);
        const std::vector<uint16_t> k = nd16_o_linear(cc, Wq("self_attn.k_proj.weight"), T, kvd, H);
        const std::vector<uint16_t> v = nd16_o_linear(cc, Wq("self_attn.v_proj.weight"), T, kvd, H);
        std::vector<uint16_t> qr(size_t(T) * qd), kr(size_t(T) * kvd);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < nq; ++h) {
                nd16_o_head_rope(q.data() + size_t(t) * qd + h * hd, Wb("self_attn.q_norm.weight"), hd, cfg.rms_eps,
                                 P + t, inv_freq, qr.data() + size_t(t) * qd + h * hd);
            }
            for (uint32_t h = 0; h < nkv; ++h) {
                nd16_o_head_rope(k.data() + size_t(t) * kvd + h * hd, Wb("self_attn.k_norm.weight"), hd, cfg.rms_eps,
                                 P + t, inv_freq, kr.data() + size_t(t) * kvd + h * hd);
            }
        }
        std::vector<uint16_t> att(size_t(T) * qd);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<const uint16_t*> ks, vs;
            for (uint32_t kpos = 0; kpos < P; ++kpos) { // committed ring rows [0, P) (GPU ring, validated above)
                const size_t ro = (size_t(l) * cap + (kpos % cap)) * kvd;
                ks.push_back(rk0 + ro);
                vs.push_back(rv0 + ro);
            }
            for (uint32_t b = 0; b <= t; ++b) { // causal block rows
                ks.push_back(kr.data() + size_t(b) * kvd);
                vs.push_back(v.data() + size_t(b) * kvd);
            }
            std::vector<double> sc(ks.size());
            double mx = -1e300;
            for (size_t j = 0; j < ks.size(); ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += double(bf16_u16_to_f32(qr[size_t(t) * qd + d])) * double(bf16_u16_to_f32(ks[j][d]));
                }
                sc[j] = dot * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (uint32_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < ks.size(); ++j) acc += sc[j] * double(bf16_u16_to_f32(vs[j][d]));
                att[size_t(t) * qd + d] = f32_to_bf16_u16(float(acc / sum));
            }
        }
        const std::vector<uint16_t> o = nd16_o_linear(att, Wq("self_attn.o_proj.weight"), T, H, qd);
        x = nd16_o_conv(o, dyn, Wb("attention_conv.base_kernel"), 1u, &x, T, H, gs, G);

        n = nd16_o_rmsnorm(x, Wb("post_attention_layernorm.weight"), T, H, cfg.rms_eps);
        dyn = nd16_o_linear(n, Wq("mlp_conv.kernel_projection.weight"), T, kp, H);
        cc = nd16_o_conv(n, dyn, Wb("mlp_conv.base_kernel"), 0u, nullptr, T, H, gs, G);
        const std::vector<uint16_t> gt = nd16_o_linear(cc, Wq("mlp.gate_proj.weight"), T, I, H);
        const std::vector<uint16_t> up = nd16_o_linear(cc, Wq("mlp.up_proj.weight"), T, I, H);
        std::vector<uint16_t> m(size_t(T) * I);
        for (size_t i = 0; i < m.size(); ++i) {
            const float gv = bf16_u16_to_f32(gt[i]);
            m[i] = f32_to_bf16_u16(bf_round(gv / (1.0f + std::exp(-gv))) * bf16_u16_to_f32(up[i]));
        }
        const std::vector<uint16_t> dn = nd16_o_linear(m, Wq("mlp.down_proj.weight"), T, H, I);
        x = nd16_o_conv(dn, dyn, Wb("mlp_conv.base_kernel"), 1u, &x, T, H, gs, G);
    }
    const double rel_block = nd16_rel_l2(x_gpu.data(), x);
    std::printf("[v2] dyn-conv block forward (T=%u after P=%u ingest rows, %u layers) hfinal rel_l2=%.3e\n", T, P,
                layers, rel_block);
    CHECK(rel_block <= 5e-2);

    // Identical (bit-exact) rings => identical block logits from slot 0 and slot 1.
    CHECK_OK(nd16_run_block(g, *nd, 1, P, &logits1));
    CHECK(logits0.size() == logits1.size() &&
          std::memcmp(logits0.data(), logits1.data(), logits0.size() * sizeof(float)) == 0);

    std::printf("[v2] direct_kv_ingest + dyn-conv GPU vs CPU oracle PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// Independent model of the DFS-preorder tree builder (pins `propose_tree` semantics): chain of top-1 tokens trimmed by
// the number of qualifying branch rows, alternates (top-2) of rows < trunk length emitted after the chain, deepest first.
void nd16_expected_plan(int32_t anchor, uint32_t B, uint32_t max_branches, float thresh, const int32_t* tids,
                        const float* tprobs, std::vector<int32_t>* toks, std::vector<int8_t>* pars) {
    toks->assign(1, anchor);
    pars->assign(1, int8_t(-1));
    const uint32_t cap = std::min(max_branches, uint32_t(kMaxTreeBranchPointsLegacy));
    std::vector<uint32_t> rows;
    if (cap != 0u && B > 2u) {
        for (uint32_t r = 0; r + 1u < B && rows.size() < cap; ++r) {
            if (tids[2u * r + 1u] != tids[2u * r] && tprobs[2u * r + 1u] >= thresh &&
                (B - 1u - uint32_t(rows.size())) > r) {
                rows.push_back(r);
            }
        }
    }
    const uint32_t trunk = B - 1u - uint32_t(rows.size());
    for (uint32_t d = 0; d < trunk; ++d) {
        toks->push_back(tids[2u * d]);
        pars->push_back(static_cast<int8_t>(d));
    }
    for (size_t i = rows.size(); i-- > 0;) {
        const uint32_t r = rows[i];
        if (r >= trunk) continue;
        toks->push_back(tids[2u * r + 1u]);
        pars->push_back(static_cast<int8_t>(r));
    }
}

bool nd16_plans_equal(const TreePlan& a, const TreePlan& b) {
    if (a.R != b.R || a.trunk_leaf != b.trunk_leaf || a.is_tree != b.is_tree) return false;
    for (uint32_t i = 0; i < a.R; ++i) {
        if (a.token_ids[i] != b.token_ids[i] || a.parent[i] != b.parent[i] || a.depth[i] != b.depth[i] ||
            a.ancestor_mask[i] != b.ancestor_mask[i] || a.child_count[i] != b.child_count[i]) {
            return false;
        }
    }
    return true;
}

void test_nd16_build_plan_from_top2(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    const std::string path = (work_dir / "plan_nd16.dynamo").string();
    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    constexpr uint32_t fin = 4u * H;
    const std::string sha = kNd16TestSha;
    write_synthetic_tiny_nd16_bundle(path, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha);

    NaxDraft16Options o;
    o.path = path;
    o.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4NaxDraft16> nd;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o, &nd));
    if (!nd) return;
    CHECK(nd->config().block_size == 16u);

    // ---- Linear plans (max_branches == 0, and B <= 2 even with branches allowed).
    {
        int32_t tids[32];
        float tprobs[32];
        for (int i = 0; i < 32; ++i) { tids[i] = 100 + i; tprobs[i] = 0.9f; }
        for (uint32_t k : {16u, 9u, 3u, 2u, 1u}) {
            TreePlan p{};
            CHECK_OK(nd->build_plan_from_top2(77, k, 0u, 0.0f, tids, tprobs, &p));
            CHECK_OK(validate_tree_plan(p));
            CHECK(p.R == k && p.is_tree == 0u && p.trunk_leaf == k - 1u && p.token_ids[0] == 77);
            for (uint32_t r = 1; r < k; ++r) {
                CHECK(p.token_ids[r] == tids[2u * (r - 1u)] && p.parent[r] == int8_t(r - 1u) && p.depth[r] == r);
            }
        }
        for (uint32_t k : {2u, 1u}) {
            TreePlan p{};
            CHECK_OK(nd->build_plan_from_top2(5, k, 3u, 0.0f, tids, tprobs, &p));
            CHECK(p.R == k && p.is_tree == 0u);
        }
        TreePlan one{};
        CHECK_OK(nd->build_plan_from_top2(5, 1u, 3u, 0.0f, nullptr, nullptr, &one)); // no top-2 rows needed
        CHECK(one.R == 1u && one.token_ids[0] == 5);
    }

    // ---- Hand-computed branched plan (B = 6, thresh 0.25 with p1 == thresh counting as a branch).
    {
        const int32_t tids[10]  = {10, 11, 20, 21, 30, 31, 40, 40, 50, 51};
        const float   tprobs[10] = {0.9f, 0.24f, 0.9f, 0.25f, 0.9f, 0.10f, 0.9f, 0.99f, 0.9f, 0.9f};
        TreePlan p{};
        CHECK_OK(nd->build_plan_from_top2(7, 6u, 3u, 0.25f, tids, tprobs, &p));
        CHECK_OK(validate_tree_plan(p));
        const int32_t exp_tok[6] = {7, 10, 20, 30, 40, 21};
        const int8_t  exp_par[6] = {-1, 0, 1, 2, 3, 1};
        CHECK(p.R == 6u && p.is_tree == 1u && p.trunk_leaf == 4u);
        for (uint32_t i = 0; i < 6u; ++i) CHECK(p.token_ids[i] == exp_tok[i] && p.parent[i] == exp_par[i]);
        CHECK(p.child_count[1] == 2u && p.children[1][0] == 2u && p.children[1][1] == 5u);
    }

    // ---- 3 branch points at most, even when more rows qualify.
    {
        int32_t tids[32];
        float tprobs[32];
        for (int i = 0; i < 16; ++i) { tids[2 * i] = 1000 + 2 * i; tids[2 * i + 1] = 1001 + 2 * i; tprobs[2 * i] = 0.5f; tprobs[2 * i + 1] = 0.4f; }
        for (uint32_t mb : {1u, 2u, 3u, 7u}) {
            TreePlan p{};
            CHECK_OK(nd->build_plan_from_top2(1, 16u, mb, 0.0f, tids, tprobs, &p));
            uint32_t bp = 0;
            for (uint32_t u = 0; u < p.R; ++u) bp += (p.child_count[u] > 1u) ? 1u : 0u;
            CHECK(bp == std::min(mb, 3u) && p.R == 16u && p.is_tree == 1u);
        }
    }

    // ---- Randomized property test against the independent model.
    {
        std::mt19937 rng(0x70F2u);
        uint32_t trees = 0;
        for (uint32_t trial = 0; trial < 3000u; ++trial) {
            int32_t tids[32];
            float tprobs[32];
            for (uint32_t r = 0; r < 16u; ++r) {
                tids[2u * r] = int32_t(rng() % 50u);
                tids[2u * r + 1u] = (rng() % 4u == 0u) ? tids[2u * r] : int32_t(50u + rng() % 50u);
                tprobs[2u * r] = float(rng() % 1000u) / 1000.0f;
                tprobs[2u * r + 1u] = float(rng() % 500u) / 1000.0f;
            }
            static const float kThresh[] = {0.0f, 0.1f, 0.25f, 0.4f, 1.1f};
            const float thresh = kThresh[rng() % 5u];
            const uint32_t B = 1u + uint32_t(rng() % 16u), mb = uint32_t(rng() % 6u);
            const int32_t anchor = int32_t(rng() % 1000u);
            TreePlan p{};
            CHECK_OK(nd->build_plan_from_top2(anchor, B, mb, thresh, tids, tprobs, &p));
            CHECK_OK(validate_tree_plan(p));
            std::vector<int32_t> et;
            std::vector<int8_t> ep;
            nd16_expected_plan(anchor, B, mb, thresh, tids, tprobs, &et, &ep);
            bool same = (p.R == et.size()) && p.R <= B;
            for (uint32_t i = 0; same && i < p.R; ++i) same = (p.token_ids[i] == et[i] && p.parent[i] == ep[i]);
            CHECK(same);
            uint32_t bp = 0;
            for (uint32_t u = 0; u < p.R; ++u) bp += (p.child_count[u] > 1u) ? 1u : 0u;
            CHECK(bp <= std::min(mb, 3u));
            CHECK((p.is_tree != 0u) == (bp > 0u));
            trees += (p.is_tree != 0u) ? 1u : 0u;
        }
        CHECK(trees > 100u);
    }

    // ---- Error handling.
    {
        int32_t tids[32] = {};
        float tprobs[32] = {};
        TreePlan p{};
        CHECK(!nd->build_plan_from_top2(1, 0u, 3u, 0.1f, tids, tprobs, &p).ok());
        CHECK(!nd->build_plan_from_top2(1, 17u, 3u, 0.1f, tids, tprobs, &p).ok());
        CHECK(!nd->build_plan_from_top2(1, 8u, 3u, 0.1f, tids, tprobs, nullptr).ok());
        CHECK(!nd->build_plan_from_top2(1, 8u, 3u, 0.1f, nullptr, tprobs, &p).ok());
        CHECK(!nd->build_plan_from_top2(1, 8u, 3u, 0.1f, tids, nullptr, &p).ok());
    }

    // ---- propose_tree shares the helper: identical plan from the GPU top-2 arrays.
    {
        std::mt19937 rng(31337u);
        std::normal_distribution<float> dist(0.0f, 0.2f);
        MetalBuffer taps;
        CHECK_OK(g.dev->alloc_shared(uint64_t(4) * fin * 2u, 128, &taps));
        for (uint32_t i = 0; i < 4u * fin; ++i) static_cast<uint16_t*>(taps.host_ptr)[i] = f32_to_bf16_u16(dist(rng));
        for (uint32_t i = 0; i < 16u * H; ++i) static_cast<uint16_t*>(nd->x0_scratch().host_ptr)[i] = f32_to_bf16_u16(dist(rng));
        CHECK_OK(nd16_run_ingest(g, *nd, 0, taps, fin, 4u, 0u));
        struct Cfg { uint32_t mb; float th; int32_t anchor; };
        const Cfg cfgs[] = {{0u, 0.0f, 1000}, {1u, 0.001f, 1001}, {3u, 0.001f, 1002}, {3u, 0.0f, 1003}, {3u, 2.0f, 1004}};
        for (const Cfg& c : cfgs) {
            TreePlan a{}, b{};
            CHECK_OK(nd->propose_tree(*g.s, 0, nd->x0_scratch(), c.anchor, 4u, c.mb, c.th, &a, true));
            CHECK_OK(nd->build_plan_from_top2(c.anchor, nd->config().block_size, c.mb, c.th, nd->top_ids_host(),
                                              nd->top_probs_host(), &b));
            CHECK(nd16_plans_equal(a, b));
            std::vector<int32_t> et;
            std::vector<int8_t> ep;
            nd16_expected_plan(c.anchor, nd->config().block_size, c.mb, c.th, nd->top_ids_host(), nd->top_probs_host(),
                               &et, &ep);
            bool same = (a.R == et.size());
            for (uint32_t i = 0; same && i < a.R; ++i) same = (a.token_ids[i] == et[i] && a.parent[i] == ep[i]);
            CHECK(same);
        }
    }
    std::printf("[v2] build_plan_from_top2 linear / branched / random / propose_tree parity PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// Property test: output_row_offset == 1 produces logits, top_ids, and top_probs bit-identical to rows [1..R-1]
// of an identical bundle with output_row_offset == 0 across R in {2, 3, 5, 8, 12, 16}, and rejects R <= 1.
void test_nd16_output_row_offset(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256;
    const uint32_t fin = 4u * H;
    const std::string sha = kNd16TestSha;
    const std::string p0 = (work_dir / "off0.dynamo").string();
    const std::string p1 = (work_dir / "off1.dynamo").string();

    Nd16V2Opts o0, o1;
    o0.direct_kv_ingest = true; o0.has_dyn_conv = true; o0.output_row_offset = 0;
    o1.direct_kv_ingest = true; o1.has_dyn_conv = true; o1.output_row_offset = 1;
    write_synthetic_tiny_nd16_bundle(p0, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &o0);
    write_synthetic_tiny_nd16_bundle(p1, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &o1);

    // Invalid output_row_offset >= 2 must fail load.
    {
        Nd16V2Opts obad = o1; obad.output_row_offset = 2; obad.emit_dyn_tensors = false;
        const std::string pbad = (work_dir / "offbad.dynamo").string();
        write_synthetic_tiny_nd16_bundle(pbad, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &obad);
        NaxDraft16Options opt_b; opt_b.path = pbad; opt_b.expected_target_config_sha256 = sha;
        std::unique_ptr<Qwen4NaxDraft16> tmp;
        CHECK(!Qwen4NaxDraft16::load(*g.dev, opt_b, &tmp).ok());
    }

    NaxDraft16Options opt0, opt1;
    opt0.path = p0; opt0.expected_target_config_sha256 = sha;
    opt1.path = p1; opt1.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4NaxDraft16> nd0, nd1;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, opt0, &nd0));
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, opt1, &nd1));
    if (!nd0 || !nd1) return;
    CHECK(nd0->config().output_row_offset == 0u && nd1->config().output_row_offset == 1u);

    constexpr uint32_t P = 5;
    MetalBuffer taps;
    CHECK_OK(g.dev->alloc_shared(uint64_t(P) * fin * 2ULL, 128ULL, &taps));
    {
        std::mt19937 rng(4242u);
        std::normal_distribution<float> d(0.0f, 0.5f);
        auto* p = static_cast<uint16_t*>(taps.host_ptr);
        for (uint32_t i = 0; i < P * fin; ++i) p[i] = f32_to_bf16_u16(d(rng));
    }
    for (Qwen4NaxDraft16* nd : {nd0.get(), nd1.get()}) {
        CHECK_OK(g.s->begin_frame());
        CHECK_OK(nd->encode_ingest(*g.s, 0, taps.view(), fin, P, 0u));
        uint64_t ev = 0; CHECK_OK(g.s->commit(&ev)); CHECK_OK(g.s->wait_event(ev));
    }
    {
        MetalBuffer x1;
        CHECK_OK(g.dev->alloc_shared(uint64_t(H) * 2ULL, 128ULL, &x1));
        CHECK(!nd1->encode_block(*g.s, 0, x1.view(), P, 1u, nullptr, nullptr).ok());
    }
    for (uint32_t R : {2u, 3u, 5u, 8u, 12u, 16u}) {
        std::mt19937 rng(900u + R);
        std::normal_distribution<float> d(0.0f, 0.4f);
        auto* p0_x = static_cast<uint16_t*>(nd0->x0_scratch().host_ptr);
        auto* p1_x = static_cast<uint16_t*>(nd1->x0_scratch().host_ptr);
        for (uint32_t i = 0; i < R * H; ++i) p0_x[i] = p1_x[i] = f32_to_bf16_u16(d(rng));

        for (Qwen4NaxDraft16* nd : {nd0.get(), nd1.get()}) {
            CHECK_OK(g.s->begin_frame());
            CHECK_OK(nd->encode_block(*g.s, 0, nd->x0_scratch(), P, R, nullptr, nullptr));
            uint64_t ev = 0; CHECK_OK(g.s->commit(&ev)); CHECK_OK(g.s->wait_event(ev));
        }
        const uint32_t out_r = R - 1u;
        CHECK(std::memcmp(nd1->logits_host(), nd0->logits_host() + size_t(Vs), size_t(out_r) * Vs * sizeof(float)) == 0);
        CHECK(std::memcmp(nd1->top_ids_host(), nd0->top_ids_host() + 2u, size_t(out_r) * 2u * sizeof(int32_t)) == 0);
        CHECK(std::memcmp(nd1->top_probs_host(), nd0->top_probs_host() + 2u, size_t(out_r) * 2u * sizeof(float)) == 0);
    }
    std::printf("[v2] output_row_offset == 1 bit-exact sliced parity (R=2..16) PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

// =========================================================================================================
// Phase T (SoloSpec): qw4_nd16_shortlist_topk / qw4_nd16_embed_carry G0, LiteTree scorer FP64 oracle, best-first
// planner properties, bundle backward compatibility, and CPU latency.
// =========================================================================================================
float lt_bf_round(float x) { return bf16_u16_to_f32(f32_to_bf16_u16(x)); }

LiteTreeWeights lt_random_weights(const LiteTreeConfig& c, uint32_t seed, bool bf16_exact) {
    LiteTreeWeights w;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < kLiteTreeNumTensors; ++i) {
        const LiteTreeTensorInfo ti = litetree_tensor_info(c, i);
        std::vector<float>* v = litetree_tensor_slot(w, i);
        v->resize(ti.elems());
        const std::string n = ti.name;
        for (float& x : *v) {
            float s = 0.3f;
            if (n == "ln_h.weight" || n == "ln_u.weight") {
                x = 1.0f + 0.1f * nd(rng);
            } else {
                if (n == "Wh.weight" || n == "Wm.weight" || n == "Wu.weight" || n == "Wv.weight" || n == "w_tok.weight") {
                    s = 1.0f / std::sqrt(float(c.d_embed));
                } else if (n == "mlp1.weight") {
                    s = 1.0f / std::sqrt(float(c.in_feat()));
                } else if (n == "mlp2.weight") {
                    s = 1.0f / std::sqrt(float(c.mlp_hid));
                } else if (n == "M") {
                    s = 1.0f / std::sqrt(float(c.r));
                }
                x = s * nd(rng);
            }
            if (bf16_exact) x = lt_bf_round(x);
        }
    }
    return w;
}

struct LtCase {
    int32_t               root = 0;
    uint32_t              D = 0;
    uint32_t              V = 0;
    uint32_t              d = 0;
    std::vector<int32_t>  ids;    // [D, 16]
    std::vector<float>    lp;     // [D, 16]
    std::vector<float>    none;   // [D]
    std::vector<uint16_t> hidden; // [D, d]
    std::vector<uint16_t> embed;  // [V, d]

    LiteTreeInputs inputs() const {
        LiteTreeInputs in;
        in.root_tok = root;
        in.depth = D;
        in.cand_ids = ids.data();
        in.cand_lp = lp.data();
        in.cand_stride = 16u;
        in.none_lp = none.data();
        in.hidden = hidden.data();
        in.hidden_stride = d;
        in.embed = embed.data();
        in.vocab = V;
        return in;
    }
};

// `pool`: candidate ids drawn from [0, pool) (small pool => cross-row repeats, parent == child, root in rows).
LtCase lt_make_case(uint32_t d, uint32_t V, uint32_t D, uint32_t pool, uint32_t seed, bool with_invalid) {
    LtCase c;
    c.D = D;
    c.V = V;
    c.d = d;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    c.embed.resize(size_t(V) * d);
    for (uint16_t& e : c.embed) e = f32_to_bf16_u16(0.05f * nd(rng));
    c.hidden.resize(size_t(D) * d);
    for (uint16_t& e : c.hidden) e = f32_to_bf16_u16(nd(rng));
    c.root = static_cast<int32_t>(rng() % pool);
    c.ids.assign(size_t(D) * 16u, -1);
    c.lp.assign(size_t(D) * 16u, -INFINITY);
    c.none.assign(D, 0.0f);
    std::vector<int32_t> perm(pool);
    std::iota(perm.begin(), perm.end(), 0);
    for (uint32_t r = 0; r < D; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double logit[17];
        for (double& l : logit) l = 1.5 * nd(rng);
        std::sort(logit, logit + 16, std::greater<double>());
        double mx = logit[0];
        for (double l : logit) mx = std::max(mx, l);
        double Z = 0.0;
        for (double l : logit) Z += std::exp(l - mx);
        const uint32_t valid = (with_invalid && (r % 4u) == 3u) ? 13u : 16u;
        double mass = 0.0;
        for (uint32_t k = 0; k < valid; ++k) {
            c.ids[size_t(r) * 16u + k] = perm[k];
            const double lp = (logit[k] - mx) - std::log(Z);
            c.lp[size_t(r) * 16u + k] = float(lp);
            mass += std::exp(lp);
        }
        c.none[r] = float(std::log(std::max(1e-7, 1.0 - mass)));
    }
    return c;
}

// FP64 scalar oracle of the qwen4_litetree.hpp math contract.
void lt_oracle(const LiteTreeConfig& c, const LiteTreeWeights& w, const LiteTreeInputs& in, std::vector<double>* sc,
               std::vector<double>* nn) {
    const uint32_t K = c.K, S = c.slots(), r = c.r, d = c.d_embed, H1 = c.mlp_hid, F = c.in_feat(), D = in.depth;
    const uint32_t hs = in.hidden_stride ? in.hidden_stride : d;
    auto lpf = [](double x) { return (x >= -30.0) ? x : -30.0; };
    auto rms = [&](const uint16_t* src) {
        std::vector<double> x(d);
        double ss = 0.0;
        for (uint32_t i = 0; i < d; ++i) {
            const double v = bf16_u16_to_f32(src[i]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(d) + double(c.rms_eps));
        for (uint32_t i = 0; i < d; ++i) x[i] = lt_bf_round(float(double(bf16_u16_to_f32(src[i])) * inv));
        return x;
    };
    auto lin = [](const std::vector<float>& W, uint32_t rows, uint32_t cols, const std::vector<double>& x) {
        std::vector<double> y(rows, 0.0);
        for (uint32_t i = 0; i < rows; ++i) {
            double s = 0.0;
            for (uint32_t j = 0; j < cols; ++j) s += double(W[size_t(i) * cols + j]) * x[j];
            y[i] = s;
        }
        return y;
    };
    auto ln = [&](std::vector<double>& y, const std::vector<float>& lw, const std::vector<float>& lb) {
        double m = 0.0;
        for (double v : y) m += v;
        m /= double(y.size());
        double var = 0.0;
        for (double v : y) var += (v - m) * (v - m);
        var /= double(y.size());
        const double inv = 1.0 / std::sqrt(var + double(c.ln_eps));
        for (size_t i = 0; i < y.size(); ++i) y[i] = (y[i] - m) * inv * lw[i] + lb[i];
    };
    struct Tok {
        std::vector<double> uu, vv, Mu;
        double              sig = 0.0;
    };
    std::map<int32_t, Tok> toks;
    auto tok = [&](int32_t id) -> const Tok& {
        auto it = toks.find(id);
        if (it != toks.end()) return it->second;
        Tok t;
        const std::vector<double> e = rms(in.embed + size_t(id) * d);
        t.uu = lin(w.Wu, r, d, e);
        ln(t.uu, w.ln_u_w, w.ln_u_b);
        t.vv = lin(w.Wv, r, d, e);
        t.sig = lin(w.w_tok, 1u, d, e)[0];
        t.Mu = lin(w.M, r, r, t.uu);
        return toks.emplace(id, std::move(t)).first->second;
    };
    auto valid_id = [&](int32_t id) { return id >= 0 && uint32_t(id) < in.vocab; };
    sc->assign(size_t(D) * S * K, -INFINITY);
    nn->assign(size_t(D) * S, 0.0);
    const double isr = 1.0 / std::sqrt(double(r));
    const uint32_t off_slot = 2u * K + 1u + c.max_depth, off_eqv = off_slot + S + 1u, off_mm = off_eqv + S;
    for (uint32_t dd = 0; dd < D; ++dd) {
        const std::vector<double> x = rms(in.hidden + size_t(dd) * hs);
        std::vector<double> hh = lin(w.Wh, r, d, x);
        ln(hh, w.ln_h_w, w.ln_h_b);
        const std::vector<double> mm = lin(w.Wm, c.m_h, d, x);
        const double a = std::exp(double(w.log_a[dd]));
        const float* lp = in.cand_lp + size_t(dd) * in.cand_stride;
        const int32_t* ids = in.cand_ids + size_t(dd) * in.cand_stride;
        const float* lpp = dd ? in.cand_lp + size_t(dd - 1u) * in.cand_stride : nullptr;
        const int32_t* idp = dd ? in.cand_ids + size_t(dd - 1u) * in.cand_stride : nullptr;
        const double none = lpf(in.none_lp[dd]);
        const double none_p = dd ? lpf(in.none_lp[dd - 1u]) : 0.0;
        double cr = 0.0;
        for (uint32_t k = 0; k < K; ++k) cr += double(w.cross[k]) * lpf(lp[k]);
        cr += double(w.cross[K]) * none;
        for (uint32_t k = 0; k < K; ++k) cr += double(w.cross[S + k]) * (lpp ? lpf(lpp[k]) : 0.0);
        cr += double(w.cross[S + K]) * none_p;
        for (uint32_t s = 0; s < S; ++s) {
            const bool cp = dd > 0u && s < K;
            const int32_t ptok = cp ? idp[s] : in.root_tok;
            double* out = sc->data() + (size_t(dd) * S + s) * K;
            if (!valid_id(ptok)) continue;
            const Tok& P = tok(ptok);
            std::vector<double> f(F, 0.0);
            for (uint32_t k = 0; k < K; ++k) {
                f[k] = lpf(lp[k]);
                f[K + k] = lpp ? lpf(lpp[k]) : 0.0;
                f[off_eqv + k] = (ids[k] == ptok) ? 1.0 : 0.0;
            }
            f[2u * K] = none;
            f[2u * K + 1u + dd] = 1.0;
            f[off_slot + s] = 1.0;
            f[off_slot + S] = cp ? lpf(lpp[s]) : 0.0;
            f[off_eqv + K] = (s == K) ? 1.0 : 0.0;
            for (uint32_t j = 0; j < c.m_h; ++j) f[off_mm + j] = mm[j];
            std::vector<double> h = lin(w.mlp1_w, H1, F, f);
            for (uint32_t j = 0; j < H1; ++j) {
                const double v = h[j] + double(w.mlp1_b[j]);
                h[j] = v / (1.0 + std::exp(-v));
            }
            std::vector<double> o = lin(w.mlp2_w, K + 2u, H1, h);
            for (uint32_t j = 0; j < K + 2u; ++j) o[j] += double(w.mlp2_b[j]);
            double ghv = 0.0;
            for (uint32_t j = 0; j < r; ++j) ghv += double(w.gh[j]) * hh[j] * P.vv[j];
            const double ctx = isr * ghv + o[K + 1u] * cr;
            std::vector<double> z(K + 1u, -INFINITY);
            for (uint32_t k = 0; k < K; ++k) {
                if (!valid_id(ids[k]) || !(lp[k] > -INFINITY)) continue;
                const Tok& C = tok(ids[k]);
                double gu = 0.0, bil = 0.0;
                for (uint32_t j = 0; j < r; ++j) {
                    gu += double(w.g[j]) * hh[j] * C.uu[j];
                    bil += P.vv[j] * C.Mu[j];
                }
                z[k] = a * double(lp[k]) + double(w.T[(size_t(dd) * S + s) * K + k]) + C.sig + isr * (gu + bil) +
                       ((ids[k] == ptok) ? double(w.eq[dd]) : 0.0) + o[k] + ctx;
            }
            z[K] = double(w.bn[dd]) + a * none + o[K];
            double mx = -INFINITY;
            for (double v : z) mx = std::max(mx, v);
            double sum = 0.0;
            for (double v : z) sum += std::isfinite(v) ? std::exp(v - mx) : 0.0;
            const double lse = mx + std::log(sum);
            for (uint32_t k = 0; k < K; ++k) out[k] = std::isfinite(z[k]) ? z[k] - lse : -INFINITY;
            (*nn)[size_t(dd) * S + s] = z[K] - lse;
        }
    }
}

// Returns max |scorer - oracle| over all finite entries; -1 on a finiteness mismatch.
double lt_compare_oracle(Qwen4LiteTreeScorer& sc, const LiteTreeInputs& in) {
    const LiteTreeConfig& c = sc.config();
    const uint32_t S = c.slots();
    std::vector<float> got(size_t(in.depth) * S * c.K), got_n(size_t(in.depth) * S);
    if (!sc.score_all(got.data(), got_n.data()).ok()) return -1.0;
    std::vector<double> ref, ref_n;
    lt_oracle(c, sc.weights(), in, &ref, &ref_n);
    double mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isfinite(ref[i]) != std::isfinite(got[i])) return -1.0;
        if (std::isfinite(ref[i])) mx = std::max(mx, std::fabs(double(got[i]) - ref[i]));
    }
    for (size_t i = 0; i < got_n.size(); ++i) mx = std::max(mx, std::fabs(double(got_n[i]) - ref_n[i]));
    return mx;
}

struct LtPlanRef {
    uint32_t popped = 0, R = 0;
    int32_t  tok[16] = {};
    int8_t   par[16] = {};
    double   cum[16] = {};
    double   E = 0.0;
};

// Independent best-first reference (linear frontier scan instead of a heap).
LtPlanRef lt_plan_oracle(int32_t root, const int32_t* ids, uint32_t D, uint32_t K, const std::vector<float>& scores,
                         const LiteTreePlanPolicy& pol) {
    const uint32_t S = K + 1u;
    struct Fr {
        double   cum;
        uint32_t parent, rank;
    };
    std::vector<Fr> fr;
    LtPlanRef o;
    uint32_t dep[16] = {}, slot[16] = {}, cc[16] = {};
    o.tok[0] = root;
    o.par[0] = -1;
    slot[0] = K;
    uint32_t cnt = 1u, bp = 0u;
    const uint32_t cap = pol.fixed_R ? pol.fixed_R : std::min(pol.max_R, 16u);
    const uint32_t bpcap = std::min(pol.max_branch_points, kMaxTreeBranchPoints);
    auto expand = [&](uint32_t u) {
        if (dep[u] >= D) return;
        const float* row = scores.data() + (size_t(dep[u]) * S + slot[u]) * K;
        for (uint32_t k = 0; k < K; ++k) {
            if (ids[size_t(dep[u]) * 16u + k] < 0 || !std::isfinite(row[k])) continue;
            fr.push_back({o.cum[u] + double(row[k]), u, k});
        }
    };
    expand(0u);
    while (cnt < cap && !fr.empty()) {
        size_t bi = 0;
        for (size_t i = 1; i < fr.size(); ++i) {
            const Fr& a = fr[i];
            const Fr& b = fr[bi];
            if (a.cum > b.cum || (a.cum == b.cum && (a.parent < b.parent || (a.parent == b.parent && a.rank < b.rank)))) {
                bi = i;
            }
        }
        const Fr e = fr[bi];
        fr.erase(fr.begin() + std::ptrdiff_t(bi));
        if (cc[e.parent] == 1u) {
            if (bp >= bpcap) continue;
            ++bp;
        }
        ++cc[e.parent];
        const uint32_t u = cnt++;
        o.tok[u] = ids[size_t(dep[e.parent]) * 16u + e.rank];
        o.par[u] = int8_t(e.parent);
        dep[u] = dep[e.parent] + 1u;
        slot[u] = e.rank;
        o.cum[u] = e.cum;
        expand(u);
    }
    o.popped = cnt;
    double E[17] = {};
    E[1] = 1.0;
    for (uint32_t i = 1; i < cnt; ++i) E[i + 1] = E[i] + std::exp(o.cum[i]);
    if (pol.fixed_R) {
        o.R = std::min(pol.fixed_R, cnt);
    } else {
        const uint32_t hi = std::min(cap, cnt), lo = std::min(pol.min_R, hi);
        double best = -1.0;
        for (uint32_t n = lo; n <= hi; ++n) {
            const double v = E[n] / (double(pol.fixed_ms) + double(pol.ver_ms[n]));
            if (v > best) {
                best = v;
                o.R = n;
            }
        }
    }
    o.E = E[o.R];
    return o;
}

uint32_t lt_branch_points(const TreePlan& p) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < p.R; ++i) n += (p.child_count[i] > 1u) ? 1u : 0u;
    return n;
}

void lt_check_plan_vs_ref(const LiteTreePlanResult& res, const LtPlanRef& ref, const LiteTreePlanPolicy& pol,
                          bool* all_ok) {
    bool ok = res.popped == ref.popped && res.R == ref.R && res.plan.R == res.R;
    for (uint32_t i = 0; ok && i < res.popped; ++i) {
        ok = res.tokens_lo[i] == ref.tok[i] && res.parents_lo[i] == ref.par[i] && res.cum_lp[i] == ref.cum[i];
    }
    ok = ok && std::fabs(res.expected_len - ref.E) <= 1e-12 * std::max(1.0, ref.E);
    ok = ok && validate_tree_plan(res.plan).ok();
    ok = ok && lt_branch_points(res.plan) <= std::min(pol.max_branch_points, kMaxTreeBranchPoints);
    for (uint32_t u = 0; ok && u < res.R; ++u) {
        const uint32_t pi = res.plan_index[u];
        ok = pi < res.R && res.plan.token_ids[pi] == res.tokens_lo[u] && res.plan.depth[pi] == res.depth_lo[u];
        if (ok && u > 0u) ok = res.plan.parent[pi] == int8_t(res.plan_index[uint32_t(res.parents_lo[u])]);
        if (ok && u > 0u) {
            // node_probs product along the root path == exp(cum).
            uint8_t path[kMaxTreeRows];
            const uint32_t L = tree_plan_path(res.plan, pi, path);
            double prod = 1.0;
            for (uint32_t i = 1; i < L; ++i) prod *= double(res.plan.node_probs[path[i]]);
            ok = std::fabs(prod - std::exp(res.cum_lp[u])) <= 1e-5 * std::max(1e-30, std::exp(res.cum_lp[u])) + 1e-30;
        }
    }
    if (!ok) *all_ok = false;
}

void test_p6t_litetree_cpu() {
    // ---- 1. Scorer vs FP64 oracle (small geometry, repeats / invalid / parent == child cases) ----
    LiteTreeConfig c;
    c.d_embed = 128;
    c.r = 16;
    c.m_h = 8;
    c.mlp_hid = 32;
    CHECK_OK(validate_litetree_config(c));
    CHECK(c.in_feat() == 2u * 16u + 1u + 15u + 17u + 1u + 17u + 8u);
    double worst = 0.0;
    bool cache_bitexact = true;
    for (uint32_t t = 0; t < 6; ++t) {
        const LiteTreeWeights w = lt_random_weights(c, 100u + t, false);
        const uint32_t D = (t == 5u) ? 1u : 15u - t;
        const LtCase lc = lt_make_case(c.d_embed, 600u, D, (t % 2u) ? 40u : 500u, 200u + t, t >= 2u);
        const LiteTreeInputs in = lc.inputs();
        std::unique_ptr<Qwen4LiteTreeScorer> s_cache, s_nocache, s_tiny;
        CHECK_OK(Qwen4LiteTreeScorer::create(c, w, &s_cache, 8192u));
        CHECK_OK(Qwen4LiteTreeScorer::create(c, w, &s_nocache, 0u));
        CHECK_OK(Qwen4LiteTreeScorer::create(c, w, &s_tiny, 4u));  // forces in-call collisions -> overflow path
        if (!s_cache || !s_nocache || !s_tiny) return;
        CHECK_OK(s_cache->prepare(in));
        const double err = lt_compare_oracle(*s_cache, in);
        CHECK(err >= 0.0 && err <= 2e-3);
        worst = std::max(worst, err);

        const size_t n = size_t(D) * c.slots() * c.K;
        std::vector<float> a(n), b(n), e(n), f(n);
        CHECK_OK(s_cache->score_all(a.data()));
        CHECK_OK(s_nocache->prepare(in));
        CHECK_OK(s_nocache->score_all(b.data()));
        CHECK_OK(s_tiny->prepare(in));
        CHECK_OK(s_tiny->score_all(e.data()));
        CHECK_OK(s_cache->prepare(in));  // warm: every token hits
        CHECK_OK(s_cache->score_all(f.data()));
        CHECK(s_cache->cache_hits() > 0u);
        cache_bitexact = cache_bitexact && std::memcmp(a.data(), b.data(), n * 4u) == 0 &&
                         std::memcmp(a.data(), e.data(), n * 4u) == 0 && std::memcmp(a.data(), f.data(), n * 4u) == 0;

        // Lazy scorer plan == dense-scores plan; DraftQ sanity.
        LiteTreePlanPolicy pol;
        for (uint32_t R = 1; R <= 16u; ++R) pol.ver_ms[R] = 20.0f + 0.9f * float(R);
        LiteTreePlanResult lazy, dense;
        CHECK_OK(s_cache->build_plan(pol, &lazy));
        CHECK_OK(qwen4_litetree_build_plan(in.root_tok, in.cand_ids, 16u, D, c.K, a.data(), pol, &dense));
        CHECK(std::memcmp(&lazy.plan, &dense.plan, sizeof(TreePlan)) == 0 && lazy.R == dense.R);
        LiteTreeDraftQStore qs;
        DraftQ q[kMaxTreeRows];
        CHECK_OK(s_cache->fill_draft_q(lazy, &qs, q));
        for (uint32_t u = 0; u < lazy.plan.R; ++u) {
            if (lazy.plan.child_count[u] == 0u) continue;
            CHECK(q[u].kind == DraftQ::Kind::Sparse);
            double sum = 0.0;
            for (uint32_t k = 0; k < q[u].n_cand; ++k) sum += q[u].cand_probs[k];
            CHECK(std::fabs(sum - 1.0) < 1e-5);
            for (uint32_t ci = 0; ci < lazy.plan.child_count[u]; ++ci) {
                const int32_t tokc = lazy.plan.token_ids[lazy.plan.children[u][ci]];
                CHECK(draft_q_prob(q[u], tokc, 600u) > 0.0f);
            }
        }
    }
    CHECK(cache_bitexact);
    std::printf("[p6t] LiteTree scorer vs FP64 oracle: max |dlogp| = %.3g (6 cases); cache on/off/tiny/warm bit-exact %s\n",
                worst, cache_bitexact ? "PASS" : "FAIL");

    // Invalid configs / inputs.
    {
        LiteTreeConfig bad = c;
        bad.K = 17;
        CHECK(!validate_litetree_config(bad).ok());
        bad = c;
        bad.max_depth = 16;
        CHECK(!validate_litetree_config(bad).ok());
        bad = c;
        bad.r = 18;
        CHECK(!validate_litetree_config(bad).ok());
        LiteTreeWeights w = lt_random_weights(c, 1u, false);
        w.T.pop_back();
        std::unique_ptr<Qwen4LiteTreeScorer> sc;
        CHECK(!Qwen4LiteTreeScorer::create(c, w, &sc).ok());
        CHECK(!Qwen4LiteTreeScorer::create(c, lt_random_weights(c, 1u, false), &sc, 6u).ok());
        CHECK_OK(Qwen4LiteTreeScorer::create(c, lt_random_weights(c, 1u, false), &sc));
        LtCase lc = lt_make_case(c.d_embed, 600u, 15u, 500u, 3u, false);
        LiteTreeInputs in = lc.inputs();
        in.root_tok = 600;
        CHECK(!sc->prepare(in).ok());
        in = lc.inputs();
        in.depth = 16u;
        CHECK(!sc->prepare(in).ok());
        // depth 0 => root-only plan
        in = lc.inputs();
        in.depth = 0u;
        CHECK_OK(sc->prepare(in));
        LiteTreePlanResult res;
        CHECK_OK(sc->build_plan(LiteTreePlanPolicy{}, &res));
        CHECK(res.R == 1u && res.plan.token_ids[0] == lc.root && validate_tree_plan(res.plan).ok());
    }

    // ---- 2. Best-first planner properties vs an independent reference ----
    {
        std::mt19937 rng(4242u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        bool all_ok = true;
        uint32_t trees = 0, max_bp = 0;
        for (uint32_t t = 0; t < 400u; ++t) {
            const uint32_t K = (t % 5u == 4u) ? (1u + rng() % 6u) : 16u;
            const uint32_t S = K + 1u;
            const uint32_t D = rng() % 16u;
            const bool ties = (t % 3u) == 1u;
            std::vector<int32_t> ids(size_t(std::max(D, 1u)) * 16u, -1);
            for (uint32_t d = 0; d < D; ++d) {
                for (uint32_t k = 0; k < K; ++k) ids[size_t(d) * 16u + k] = int32_t(1000u + d * 16u + k);
                if (t % 7u == 3u && K > 2u) ids[size_t(d) * 16u + (rng() % K)] = -1;
            }
            std::vector<float> sc(size_t(D) * S * K);
            for (uint32_t row = 0; row < D * S; ++row) {
                double z[17];
                double mx = -1e300;
                for (uint32_t k = 0; k <= K; ++k) {
                    z[k] = ties ? double(int(rng() % 3u)) : 2.0 * nd(rng);
                    mx = std::max(mx, z[k]);
                }
                double sum = 0.0;
                for (uint32_t k = 0; k <= K; ++k) sum += std::exp(z[k] - mx);
                for (uint32_t k = 0; k < K; ++k) sc[size_t(row) * K + k] = float(z[k] - mx - std::log(sum));
            }
            LiteTreePlanPolicy pol;
            pol.min_R = 1u + rng() % 4u;
            pol.max_R = 1u + rng() % 16u;
            pol.fixed_R = (t % 4u == 2u) ? (1u + rng() % 16u) : 0u;
            pol.max_branch_points = (t % 6u == 5u) ? 7u : rng() % 4u;
            pol.fixed_ms = 2.0f;
            const bool flat = (t % 5u) == 0u;
            for (uint32_t R = 1; R <= 16u; ++R) {
                pol.ver_ms[R] = flat ? 0.0f : 18.0f + 0.4f * float(R) + ((R >= 9u) ? 6.0f : 0.0f) + 0.2f * nd(rng);
            }
            LiteTreePlanResult res;
            const Status st = qwen4_litetree_build_plan(7, ids.data(), 16u, D, K, sc.data(), pol, &res);
            CHECK_OK(st);
            if (!st.ok()) continue;
            const LtPlanRef ref = lt_plan_oracle(7, ids.data(), D, K, sc, pol);
            lt_check_plan_vs_ref(res, ref, pol, &all_ok);
            if (pol.fixed_R) all_ok = all_ok && res.R == std::min(pol.fixed_R, res.popped);
            if (flat && !pol.fixed_R) all_ok = all_ok && res.R == std::min(std::min(pol.max_R, 16u), res.popped);
            trees += res.plan.is_tree;
            max_bp = std::max(max_bp, lt_branch_points(res.plan));
        }
        CHECK(all_ok);
        // Cap-agnostic (kMaxTreeBranchPoints may be raised from 3 to 7 by the verify-r16 lane).
        CHECK(trees > 50u && max_bp >= std::min(3u, kMaxTreeBranchPoints) && max_bp <= kMaxTreeBranchPoints);
        std::printf("[p6t] best-first planner == reference over 400 random/tied cases (%u branched, max %u branch pts) %s\n",
                    trees, max_bp, all_ok ? "PASS" : "FAIL");

        // Deterministic tie order: all-equal scores, unlimited branching => root's 15 first-ranked children.
        std::vector<int32_t> ids(15u * 16u);
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(500u + i);
        std::vector<float> eqs(size_t(15u) * 17u * 16u, std::log(1.0f / 17.0f));
        LiteTreePlanPolicy pol;
        LiteTreePlanResult res;
        CHECK_OK(qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res));
        bool tie_ok = res.R == 16u && res.popped == 16u;
        for (uint32_t i = 1; tie_ok && i < 16u; ++i) tie_ok = res.tokens_lo[i] == int32_t(500u + i - 1u) && res.parents_lo[i] == 0;
        CHECK(tie_ok);
        // Branch cap 0 => pure greedy chain of rank-0 candidates. fixed_R pins R = 16: with 1/17 per depth the
        // expected-length increments drop below double precision after depth ~13 and R* ties resolve to smaller R.
        pol.max_branch_points = 0u;
        pol.fixed_R = 16u;
        CHECK_OK(qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res));
        bool chain_ok = res.R == 16u && res.plan.is_tree == 0u;
        for (uint32_t i = 1; chain_ok && i < 16u; ++i) chain_ok = res.tokens_lo[i] == int32_t(500u + (i - 1u) * 16u);
        CHECK(chain_ok);

        // Regression test for block=8 (depth=7): multi-branch LiteTree must expand past R=8 up to max_R (12, 16)
        // when sibling candidates are strong, rather than clamping max_R to depth + 1.
        for (uint32_t m_r : {12u, 16u}) {
            std::vector<int32_t> ids7(7u * 16u);
            for (uint32_t i = 0; i < ids7.size(); ++i) ids7[i] = int32_t(900u + i);
            std::vector<float> sc7(size_t(7u) * 17u * 16u, std::log(1e-4f));
            for (uint32_t row = 0; row < 7u * 17u; ++row) {
                sc7[size_t(row) * 16u + 0u] = std::log(0.49f);
                sc7[size_t(row) * 16u + 1u] = std::log(0.48f);
            }
            LiteTreePlanPolicy pol7;
            pol7.min_R = 4u;
            pol7.max_R = m_r;
            pol7.max_branch_points = kMaxTreeBranchPoints;
            pol7.fixed_ms = 3.2f;
            for (uint32_t r = 1; r <= 16u; ++r) pol7.ver_ms[r] = 25.0f + 0.1f * float(r);
            LiteTreePlanResult res7;
            CHECK_OK(qwen4_litetree_build_plan(1, ids7.data(), 16u, 7u, 16u, sc7.data(), pol7, &res7));
            CHECK_OK(validate_tree_plan(res7.plan));
            uint32_t max_d = 0u;
            for (uint32_t u = 0; u < res7.R; ++u) max_d = std::max(max_d, res7.plan.depth[u]);
            CHECK(res7.R == m_r && res7.plan.is_tree == 1u && max_d <= 7u &&
                  lt_branch_points(res7.plan) <= kMaxTreeBranchPoints);
        }
        // Bad policies.
        pol = LiteTreePlanPolicy{};
        pol.min_R = 0u;
        CHECK(!qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res).ok());
        pol = LiteTreePlanPolicy{};
        pol.fixed_ms = 0.0f;
        CHECK(!qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res).ok());
        pol = LiteTreePlanPolicy{};
        pol.fixed_ms = INFINITY;
        CHECK(!qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res).ok());
        pol = LiteTreePlanPolicy{};
        pol.ver_ms[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!qwen4_litetree_build_plan(1, ids.data(), 16u, 15u, 16u, eqs.data(), pol, &res).ok());
        // log_a overflowing exp() is rejected at scorer creation.
        LiteTreeWeights wbad = lt_random_weights(c, 5u, false);
        wbad.log_a[2] = 100.0f;
        std::unique_ptr<Qwen4LiteTreeScorer> sbad;
        CHECK(!Qwen4LiteTreeScorer::create(c, wbad, &sbad).ok());
    }
}

void test_p6t_litetree_latency() {
    LiteTreeConfig c;  // production geometry: d_embed 2048, D 15, K 16, r 128, m_h 32, mlp_hid 256
    std::unique_ptr<Qwen4LiteTreeScorer> sc;
    CHECK_OK(Qwen4LiteTreeScorer::create(c, lt_random_weights(c, 7u, true), &sc, 8192u));
    if (!sc) return;
    const uint32_t V = 8192u;
    LtCase lc = lt_make_case(c.d_embed, V, 15u, V, 99u, false);  // 240 distinct candidates + root (241 rows)
    {
        std::vector<int32_t> all(V);
        std::iota(all.begin(), all.end(), 0);
        std::mt19937 rng(5u);
        std::shuffle(all.begin(), all.end(), rng);
        for (uint32_t i = 0; i < 240u; ++i) lc.ids[i] = all[i + 1u];
        lc.root = all[0];
    }
    const LiteTreeInputs in = lc.inputs();
    LiteTreePlanPolicy pol;
    for (uint32_t R = 1; R <= 16u; ++R) pol.ver_ms[R] = 20.0f + 0.6f * float(R);
    LiteTreePlanResult res;
    for (int i = 0; i < 3; ++i) {
        CHECK_OK(sc->prepare(in));
        CHECK_OK(sc->build_plan(pol, &res));
    }
    auto run_ms = [&](bool cold) {
        if (cold) sc->clear_cache();
        const auto t0 = std::chrono::steady_clock::now();
        (void)sc->prepare(in);
        (void)sc->build_plan(pol, &res);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    std::vector<double> cold, warm;
    for (int i = 0; i < 25; ++i) cold.push_back(run_ms(true));
    (void)run_ms(false);
    for (int i = 0; i < 200; ++i) warm.push_back(run_ms(false));
    std::sort(cold.begin(), cold.end());
    std::sort(warm.begin(), warm.end());
    const double cold_med = cold[cold.size() / 2], warm_med = warm[warm.size() / 2];
    const double warm_p90 = warm[warm.size() * 9 / 10];
    CHECK(validate_tree_plan(res.plan).ok());
    CHECK(warm_med < 0.25);
    std::printf("[p6t] LiteTree CPU latency (d=2048, D=15, K=16, 241 unique rows, prepare + best-first plan R=%u): "
                "warm (token-projection cache hit) median %.4f ms p90 %.4f ms %s; cold (241 misses) median %.4f ms\n",
                res.R, warm_med, warm_p90, warm_med < 0.25 ? "< 0.25 ms PASS" : ">= 0.25 ms FAIL", cold_med);
}

// GPU G0: qw4_nd16_shortlist_topk vs CPU oracle and bit-identical legacy outputs vs qw4_nd16_shortlist_top2.
void lt_topk_oracle_check(const float* logits, uint32_t rows, uint32_t Vs, uint32_t stride, const uint32_t* lut,
                          const int32_t* tk_ids, const float* tk_lp, const float* none_lp, bool* ok) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = logits + size_t(r) * stride;
        std::vector<uint32_t> idx;
        for (uint32_t i = 0; i < Vs; ++i) {
            if (row[i] == row[i]) idx.push_back(i);
        }
        const size_t n = std::min<size_t>(16u, idx.size());
        std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(n), idx.end(), [&](uint32_t a, uint32_t b) {
            return row[a] > row[b] || (row[a] == row[b] && a < b);
        });
        const double mx = row[idx[0]];
        double Z = 0.0;
        for (uint32_t i : idx) Z += std::exp(double(row[i]) - mx);
        for (uint32_t k = 0; k < 16u; ++k) {
            const int32_t gid = tk_ids[size_t(r) * 16u + k];
            const float glp = tk_lp[size_t(r) * 16u + k];
            if (k < n) {
                const double elp = (double(row[idx[k]]) - mx) - std::log(Z);
                if (gid != int32_t(lut[idx[k]])) *ok = false;
                if (std::isfinite(elp) ? !(std::fabs(double(glp) - elp) <= 2e-5 + 2e-6 * std::fabs(elp))
                                       : std::isfinite(glp)) {
                    *ok = false;
                }
            } else if (gid != -1 || std::isfinite(glp)) {
                *ok = false;
            }
        }
        float mass = 0.0f;
        for (uint32_t k = 0; k < 16u; ++k) {
            const float glp = tk_lp[size_t(r) * 16u + k];
            if (tk_ids[size_t(r) * 16u + k] >= 0) mass += std::exp(glp);
        }
        const float resid = 1.0f - mass;
        if (resid > 1e-4f) {
            const double e = std::log(double(std::max(1e-7f, resid)));
            if (!(std::fabs(double(none_lp[r]) - e) <= 1e-6 + 1e-6 / double(resid))) *ok = false;
        } else if (!(none_lp[r] <= std::log(2e-4f))) {
            *ok = false;
        }
    }
}

void test_p6t_shortlist_topk_kernel(Gpu& g) {
    MetalPipeline p_top2, p_topk;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_shortlist_top2", &p_top2));
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_shortlist_topk", &p_topk));
    struct Case {
        uint32_t rows, Vs;
        int      mode;  // 0 gaussian | 1 heavy ties | 2 NaN + -inf sprinkled
    };
    const Case cases[] = {{16, 65536, 0}, {16, 65536, 1}, {7, 1000, 2}, {3, 300, 1}, {2, 10, 0},
                          {2, 16, 2},     {1, 257, 0},    {5, 4096, 2}, {16, 32768, 0}};
    bool legacy_ok = true, oracle_ok = true;
    std::mt19937 rng(31337u);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (const Case& tc : cases) {
        const uint32_t stride = tc.Vs + 3u;
        MetalBuffer bl, blut, a_ids, a_pr, b_ids, b_pr, k_ids, k_lp, n_lp;
        CHECK_OK(g.dev->alloc_shared(size_t(tc.rows) * stride * 4u, 128, &bl));
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(size_t(tc.Vs) * 4u, 128), 128, &blut));
        for (MetalBuffer* b : {&a_ids, &a_pr, &b_ids, &b_pr}) CHECK_OK(g.dev->alloc_shared(std::max<size_t>(size_t(tc.rows) * 8u, 128), 128, b));
        CHECK_OK(g.dev->alloc_shared(size_t(tc.rows) * 64u, 128, &k_ids));
        CHECK_OK(g.dev->alloc_shared(size_t(tc.rows) * 64u, 128, &k_lp));
        CHECK_OK(g.dev->alloc_shared(std::max<size_t>(size_t(tc.rows) * 4u, 128), 128, &n_lp));
        auto* lg = static_cast<float*>(bl.host_ptr);
        for (uint32_t r = 0; r < tc.rows; ++r) {
            for (uint32_t i = 0; i < stride; ++i) {
                float v = nd(rng);
                if (tc.mode == 1) v = std::round(v) * 0.5f;
                if (tc.mode == 2) {
                    const uint32_t u = rng() % 20u;
                    if (u == 0u) v = std::numeric_limits<float>::quiet_NaN();
                    if (u == 1u) v = -INFINITY;
                }
                lg[size_t(r) * stride + i] = v;
            }
            lg[size_t(r) * stride + (rng() % tc.Vs)] = 9.0f;  // >= 1 finite max per row
        }
        auto* lut = static_cast<uint32_t*>(blut.host_ptr);
        std::vector<uint32_t> perm(tc.Vs);
        std::iota(perm.begin(), perm.end(), 1000u);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::memcpy(lut, perm.data(), perm.size() * 4u);
        std::memset(b_ids.host_ptr, 0x5A, b_ids.size);
        std::memset(b_pr.host_ptr, 0x5A, b_pr.size);
        std::memset(k_ids.host_ptr, 0x5A, k_ids.size);
        std::memset(k_lp.host_ptr, 0x5A, k_lp.size);

        Qw4Nd16ShortlistParams sp{tc.rows, tc.Vs, stride, 0u};
        CHECK_OK(g.s->begin_frame());
        const std::array<BufferView, 4> b2 = {bl.view(), blut.view(), a_ids.view(), a_pr.view()};
        g.s->dispatch_threadgroups(p_top2, tc.rows, 1u, 1u, 256u, 1u, 1u, b2.data(), 4u, &sp, sizeof(sp), 0u);
        const std::array<BufferView, 7> bk = {bl.view(),    blut.view(), b_ids.view(), b_pr.view(),
                                              k_ids.view(), k_lp.view(), n_lp.view()};
        g.s->dispatch_threadgroups(p_topk, tc.rows, 1u, 1u, 256u, 1u, 1u, bk.data(), 7u, &sp, sizeof(sp), 0u);
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));

        legacy_ok = legacy_ok && std::memcmp(a_ids.host_ptr, b_ids.host_ptr, size_t(tc.rows) * 8u) == 0 &&
                    std::memcmp(a_pr.host_ptr, b_pr.host_ptr, size_t(tc.rows) * 8u) == 0;
        bool ok = true;
        lt_topk_oracle_check(lg, tc.rows, tc.Vs, stride, lut, static_cast<const int32_t*>(k_ids.host_ptr),
                             static_cast<const float*>(k_lp.host_ptr), static_cast<const float*>(n_lp.host_ptr), &ok);
        if (!ok) std::fprintf(stderr, "  topk oracle mismatch: rows=%u Vs=%u mode=%d\n", tc.rows, tc.Vs, tc.mode);
        oracle_ok = oracle_ok && ok;
    }
    CHECK(legacy_ok);
    CHECK(oracle_ok);
    std::printf("[p6t] qw4_nd16_shortlist_topk: top-16 ids/lp/none vs oracle %s; top_ids/top_probs == top2 bit-exact %s "
                "(9 cases: V_s 10..65536, ties, NaN/-inf, stride != V_s)\n",
                oracle_ok ? "PASS" : "FAIL", legacy_ok ? "PASS" : "FAIL");
}

// Degenerate rows: all-NaN, all -inf, NaN/-inf mix, +inf max, and V_s == 0 must be NaN-free (probs 0, lp -inf,
// none 0) while a finite row in the same dispatch stays bit-identical to top2.
void test_p6t_shortlist_topk_degenerate(Gpu& g) {
    MetalPipeline p_top2, p_topk;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_shortlist_top2", &p_top2));
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_shortlist_topk", &p_topk));
    constexpr uint32_t rows = 5, Vs = 300;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    MetalBuffer bl, blut, t_ids, t_pr, k_ids, k_lp, n_lp, r_ids, r_pr;
    CHECK_OK(g.dev->alloc_shared(size_t(rows) * Vs * 4u, 128, &bl));
    CHECK_OK(g.dev->alloc_shared(size_t(Vs) * 4u, 128, &blut));
    for (MetalBuffer* b : {&t_ids, &t_pr, &r_ids, &r_pr, &n_lp}) CHECK_OK(g.dev->alloc_shared(128, 128, b));
    CHECK_OK(g.dev->alloc_shared(size_t(rows) * 64u, 128, &k_ids));
    CHECK_OK(g.dev->alloc_shared(size_t(rows) * 64u, 128, &k_lp));
    auto* lg = static_cast<float*>(bl.host_ptr);
    auto* lut = static_cast<uint32_t*>(blut.host_ptr);
    for (uint32_t i = 0; i < Vs; ++i) lut[i] = 7000u + 3u * i;
    std::mt19937 rng(99u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < Vs; ++i) {
        lg[0u * Vs + i] = qnan;                                    // all NaN
        lg[1u * Vs + i] = -INFINITY;                               // all -inf
        lg[2u * Vs + i] = (i % 3u == 0u) ? -INFINITY : qnan;       // NaN / -inf mix
        lg[3u * Vs + i] = nd(rng);                                 // +inf max
        lg[4u * Vs + i] = nd(rng);                                 // finite control
    }
    lg[3u * Vs + 123u] = INFINITY;

    auto run = [&](uint32_t nrows, uint32_t vs) {
        std::memset(k_ids.host_ptr, 0x5A, k_ids.size);
        std::memset(k_lp.host_ptr, 0x5A, k_lp.size);
        std::memset(n_lp.host_ptr, 0x5A, n_lp.size);
        std::memset(t_pr.host_ptr, 0x5A, t_pr.size);
        Qw4Nd16ShortlistParams sp{nrows, vs, Vs, 0u};
        CHECK_OK(g.s->begin_frame());
        const std::array<BufferView, 7> bk = {bl.view(),    blut.view(), t_ids.view(), t_pr.view(),
                                              k_ids.view(), k_lp.view(), n_lp.view()};
        g.s->dispatch_threadgroups(p_topk, nrows, 1u, 1u, 256u, 1u, 1u, bk.data(), 7u, &sp, sizeof(sp), 0u);
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
    };
    const auto* tid = static_cast<const int32_t*>(t_ids.host_ptr);
    const auto* tpr = static_cast<const float*>(t_pr.host_ptr);
    const auto* kid = static_cast<const int32_t*>(k_ids.host_ptr);
    const auto* klp = static_cast<const float*>(k_lp.host_ptr);
    const auto* nlp = static_cast<const float*>(n_lp.host_ptr);

    run(rows, Vs);
    bool ok = true;
    for (uint32_t r = 0; r < 4u; ++r) {
        ok = ok && tpr[r * 2u] == 0.0f && tpr[r * 2u + 1u] == 0.0f && nlp[r] == 0.0f;
        for (uint32_t k = 0; k < 16u; ++k) ok = ok && klp[r * 16u + k] == -INFINITY;
    }
    for (uint32_t k = 0; k < 16u; ++k) {
        ok = ok && kid[0u * 16u + k] == -1;                                // all NaN: no candidates
        ok = ok && kid[1u * 16u + k] == int32_t(7000u + 3u * k);           // all -inf: index order
        ok = ok && kid[2u * 16u + k] == int32_t(7000u + 3u * (3u * k));    // -inf entries at i % 3 == 0
    }
    ok = ok && tid[0] == -1 && tid[1] == -1 && tid[2] == 7000 && tid[3] == 7003;
    ok = ok && kid[3u * 16u] == int32_t(7000u + 3u * 123u) && tid[6] == int32_t(7000u + 3u * 123u);
    // No NaN anywhere in the float outputs.
    for (uint32_t i = 0; i < rows * 2u; ++i) ok = ok && !std::isnan(tpr[i]);
    for (uint32_t i = 0; i < rows * 16u; ++i) ok = ok && !std::isnan(klp[i]);
    for (uint32_t i = 0; i < rows; ++i) ok = ok && !std::isnan(nlp[i]);
    // Finite control row 4: legacy outputs bit-identical to top2 on the same row.
    {
        Qw4Nd16ShortlistParams sp{1u, Vs, Vs, 0u};
        CHECK_OK(g.s->begin_frame());
        const std::array<BufferView, 4> b2 = {bl.view(uint64_t(4u) * Vs * 4u, uint64_t(Vs) * 4u), blut.view(),
                                              r_ids.view(), r_pr.view()};
        g.s->dispatch_threadgroups(p_top2, 1u, 1u, 1u, 256u, 1u, 1u, b2.data(), 4u, &sp, sizeof(sp), 0u);
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
        ok = ok && std::memcmp(tid + 8, r_ids.host_ptr, 8u) == 0 && std::memcmp(tpr + 8, r_pr.host_ptr, 8u) == 0;
        ok = ok && tpr[8] > 0.0f && std::isfinite(klp[4u * 16u]) && std::isfinite(nlp[4]);
    }
    const bool rows_ok = ok;

    // V_s == 0.
    run(2u, 0u);
    ok = true;
    for (uint32_t r = 0; r < 2u; ++r) {
        ok = ok && tid[r * 2u] == -1 && tid[r * 2u + 1u] == -1 && tpr[r * 2u] == 0.0f && tpr[r * 2u + 1u] == 0.0f &&
             nlp[r] == 0.0f;
        for (uint32_t k = 0; k < 16u; ++k) ok = ok && kid[r * 16u + k] == -1 && klp[r * 16u + k] == -INFINITY;
    }
    CHECK(rows_ok);
    CHECK(ok);
    std::printf("[p6t] qw4_nd16_shortlist_topk degenerate rows (all-NaN, all -inf, NaN/-inf mix, +inf, V_s == 0): "
                "NaN-free %s; finite row == top2 bit-exact %s\n",
                (rows_ok && ok) ? "PASS" : "FAIL", rows_ok ? "PASS" : "FAIL");
}

// CPU oracle of qw4_nd16_embed_carry (explicit fma chain, identical order).
std::vector<uint16_t> lt_carry_oracle(const uint16_t* embed, uint32_t V, uint32_t H, uint32_t rows, int32_t anchor,
                                      int32_t mask, uint32_t carry_rows, uint32_t k, float beta, const int32_t* ids,
                                      const float* ws, uint32_t stride) {
    std::vector<uint16_t> out(size_t(rows) * H);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < H; ++h) {
            uint16_t& o = out[size_t(r) * H + h];
            const uint16_t em = embed[size_t(mask) * H + h];
            if (r == 0u) {
                o = embed[size_t(anchor) * H + h];
                continue;
            }
            if (r > carry_rows || beta == 0.0f) {
                o = em;
                continue;
            }
            float wsum = 0.0f;
            for (uint32_t c = 0; c < k; ++c) {
                const int32_t id = ids[size_t(r) * stride + c];
                if (id >= 0 && uint32_t(id) < V) wsum += ws[size_t(r) * stride + c];
            }
            if (wsum == 0.0f) {
                o = em;
                continue;
            }
            float acc = 0.0f;
            for (uint32_t c = 0; c < k; ++c) {
                const int32_t id = ids[size_t(r) * stride + c];
                if (id >= 0 && uint32_t(id) < V) {
                    acc = std::fma(ws[size_t(r) * stride + c], bf16_u16_to_f32(embed[size_t(id) * H + h]), acc);
                }
            }
            const float base = (1.0f - beta) * bf16_u16_to_f32(em);
            o = f32_to_bf16_u16(std::fma(beta, acc, base));
        }
    }
    return out;
}

void test_p6t_embed_carry_kernel(Gpu& g) {
    MetalPipeline p;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_embed_carry", &p));
    constexpr uint32_t V = 300, rows = 16, stride = QW4_ND16_CARRY_MAX;
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    struct Case {
        uint32_t carry_rows, k;
        float    beta;
    };
    const Case cases[] = {{0, 4, 0.5f}, {15, 8, 0.6f}, {10, 3, 1.0f}, {9, 8, 0.0f}, {5, 0, 0.5f}, {15, 1, 0.25f}};
    bool all_ok = true, legacy_ok = true;
    for (uint32_t H : {128u, 320u, 2048u}) {
        MetalBuffer be, bi, bw, bx;
        CHECK_OK(g.dev->alloc_shared(size_t(V) * H * 2u, 128, &be));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * stride * 4u, 128, &bi));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * stride * 4u, 128, &bw));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * H * 2u, 128, &bx));
        auto* e = static_cast<uint16_t*>(be.host_ptr);
        for (size_t i = 0; i < size_t(V) * H; ++i) e[i] = f32_to_bf16_u16(nd(rng));
        auto* ids = static_cast<int32_t*>(bi.host_ptr);
        auto* ws = static_cast<float*>(bw.host_ptr);
        for (uint32_t i = 0; i < rows * stride; ++i) {
            ids[i] = int32_t(rng() % (V + 8u)) - 3;  // includes -3..-1 and >= V (skipped)
            ws[i] = ud(rng);
        }
        for (uint32_t c = 0; c < stride; ++c) ws[3u * stride + c] = 0.0f;     // zero-sum row -> mask copy
        ws[6u * stride + 0u] = 0.5f;                                          // cancelling row -> mask copy
        ws[6u * stride + 1u] = -0.5f;                                         // (valid ids, k >= 2)
        ids[6u * stride + 0u] = 11;
        ids[6u * stride + 1u] = 12;
        for (uint32_t c = 2; c < stride; ++c) ws[6u * stride + c] = 0.0f;
        for (uint32_t c = 0; c < stride; ++c) {  // all-invalid ids with non-zero weights -> mask copy
            ids[8u * stride + c] = (c % 2u) ? -1 : int32_t(V + c);
            ws[8u * stride + c] = 0.7f;
        }
        const int32_t anchor = 42, mask = 7;
        for (const Case& tc : cases) {
            Qw4Nd16EmbedCarryParams prm{};
            prm.rows = rows;
            prm.H = H;
            prm.V = V;
            prm.anchor_tok = uint32_t(anchor);
            prm.mask_id = uint32_t(mask);
            prm.carry_rows = tc.carry_rows;
            prm.k_carry = tc.k;
            prm.carry_stride = stride;
            prm.beta = tc.beta;
            std::memset(bx.host_ptr, 0xCD, bx.size);
            CHECK_OK(g.s->begin_frame());
            const std::array<BufferView, 4> bufs = {be.view(), bi.view(), bw.view(), bx.view()};
            g.s->dispatch_threadgroups(p, (H + 255u) / 256u, rows, 1u, 256u, 1u, 1u, bufs.data(), 4u, &prm, sizeof(prm),
                                       0u);
            uint64_t ev = 0;
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));
            const std::vector<uint16_t> exp =
                lt_carry_oracle(e, V, H, rows, anchor, mask, tc.carry_rows, tc.k, tc.beta, ids, ws, stride);
            all_ok = all_ok && std::memcmp(bx.host_ptr, exp.data(), exp.size() * 2u) == 0;
            // Rows 3 (zero weights), 6 (cancelling weights) and 8 (all ids invalid) must be exact mask copies.
            for (uint32_t r : {3u, 6u, 8u}) {
                if (r <= tc.carry_rows && (r != 6u || tc.k >= 2u)) {
                    all_ok = all_ok && std::memcmp(static_cast<const uint16_t*>(bx.host_ptr) + size_t(r) * H,
                                                   e + size_t(mask) * H, H * 2u) == 0;
                }
            }
            if (tc.carry_rows == 0u || tc.beta == 0.0f || tc.k == 0u) {
                // Legacy embed_rows([anchor, mask, mask, ...]) bit-equality.
                const auto* x = static_cast<const uint16_t*>(bx.host_ptr);
                bool lo = std::memcmp(x, e + size_t(anchor) * H, H * 2u) == 0;
                for (uint32_t r = 1; r < rows; ++r) lo = lo && std::memcmp(x + size_t(r) * H, e + size_t(mask) * H, H * 2u) == 0;
                legacy_ok = legacy_ok && lo;
            }
        }
    }
    CHECK(all_ok);
    CHECK(legacy_ok);
    std::printf("[p6t] qw4_nd16_embed_carry vs fma-chain oracle (H=128/320/2048, 6 cases) bit-exact %s; beta=0 / "
                "carry_rows=0 / k=0 == legacy embed_rows %s\n",
                all_ok ? "PASS" : "FAIL", legacy_ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------------------------------------
// P6V Wave 3: LiteTree / Prediction Carry over a FITQ `int8row` embed table (u8 [V, d] + fp16 scale [V]).
// Reference row = dyn_fitq_int8row_elem (shaders/common/dyn_fitq_gather.metal) = FitqKernels::gather:
//   rA((u8 - 128) * f16(scale)) with BF16 RNE and dyn_f2bf NaN quieting ((bits >> 16) | 0x40).
// Independent host implementation (_Float16 conversion instead of the integer decoder).
// ---------------------------------------------------------------------------------------------------------
inline uint16_t fitq_gather_bf16_ref(uint8_t q, uint16_t scale) noexcept {
    const float f = float(int32_t(q) - 128) * f16_u16_to_f32(scale);
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct FitqEmbedTable {
    std::vector<uint8_t>  u8;     // [V, d]
    std::vector<uint16_t> scale;  // fp16 [V]
    std::vector<uint16_t> bf16;   // gather-materialised BF16 [V, d]
};

// Random int8row table with edge-case scales: zero, fp16 subnormals, min normal, negative, plain magnitudes.
FitqEmbedTable fitq_make_embed_table(uint32_t V, uint32_t d, uint32_t seed) {
    FitqEmbedTable t;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> us(2e-4f, 1e-3f);
    t.u8.resize(size_t(V) * d);
    for (uint8_t& q : t.u8) q = static_cast<uint8_t>(rng() & 0xFFu);
    t.scale.resize(V);
    for (uint32_t v = 0; v < V; ++v) {
        uint16_t s = f32_to_f16_u16(us(rng));
        if (v % 97u == 5u) s = 0x0000u;                                    // zero scale -> +-0 row
        else if (v % 89u == 7u) s = static_cast<uint16_t>(1u + rng() % 1023u);  // fp16 subnormal
        else if (v % 61u == 11u) s = 0x0400u;                              // min fp16 normal
        else if (v % 53u == 3u) s = static_cast<uint16_t>(s | 0x8000u);    // negative scale
        t.scale[v] = s;
    }
    t.bf16.resize(size_t(V) * d);
    for (uint32_t v = 0; v < V; ++v) {
        for (uint32_t j = 0; j < d; ++j) {
            t.bf16[size_t(v) * d + j] = fitq_gather_bf16_ref(t.u8[size_t(v) * d + j], t.scale[v]);
        }
    }
    return t;
}

// G0: Qwen4LiteTreeScorer over (embed = nullptr, embed_u8, embed_scale_f16) == over the gather-materialised BF16
// table, bit-for-bit (dense scores, none scores, lazy best-first plan), across cache on / off / tiny (in-call
// collisions -> overflow entries) / warm, invalid and out-of-vocab candidates; plus null-safety / bounds checks.
void test_p6v_litetree_fitq_cpu() {
    LiteTreeConfig c;
    c.d_embed = 128;
    c.r = 16;
    c.m_h = 8;
    c.mlp_hid = 32;
    constexpr uint32_t V = 600;
    const FitqEmbedTable tab = fitq_make_embed_table(V, c.d_embed, 4242u);
    bool scores_ok = true, plan_ok = true;
    uint32_t cases = 0;
    for (uint32_t t = 0; t < 6; ++t) {
        const LiteTreeWeights w = lt_random_weights(c, 300u + t, false);
        const uint32_t D = (t == 5u) ? 1u : 15u - t;
        LtCase lc = lt_make_case(c.d_embed, V, D, (t % 2u) ? 40u : 500u, 700u + t, t >= 2u);
        lc.embed = tab.bf16;  // BF16 path reads the materialised FITQ table
        if (D >= 3u) {
            lc.ids[2u * 16u + 15u] = int32_t(V + 5u);  // out-of-vocab candidate: skipped by both paths
            lc.ids[1u * 16u + 14u] = -7;
        }
        if (t == 4u) lc.root = 5;  // root on a zero-scale row
        const LiteTreeInputs in_bf = lc.inputs();
        LiteTreeInputs in_fq = in_bf;
        in_fq.embed = nullptr;
        in_fq.embed_u8 = tab.u8.data();
        in_fq.embed_scale_f16 = tab.scale.data();
        for (uint32_t cap : {8192u, 0u, 4u}) {
            std::unique_ptr<Qwen4LiteTreeScorer> sb, sf;
            CHECK_OK(Qwen4LiteTreeScorer::create(c, w, &sb, cap));
            CHECK_OK(Qwen4LiteTreeScorer::create(c, w, &sf, cap));
            if (!sb || !sf) return;
            const size_t n = size_t(D) * c.slots() * c.K, nn = size_t(D) * c.slots();
            std::vector<float> a(n), b(n), an(nn), bn(nn);
            for (uint32_t pass = 0; pass < 2u; ++pass) {  // pass 1: warm cache (every token hits when cap > 0)
                CHECK_OK(sb->prepare(in_bf));
                CHECK_OK(sb->score_all(a.data(), an.data()));
                CHECK_OK(sf->prepare(in_fq));
                CHECK_OK(sf->score_all(b.data(), bn.data()));
                scores_ok = scores_ok && std::memcmp(a.data(), b.data(), n * 4u) == 0 &&
                            std::memcmp(an.data(), bn.data(), nn * 4u) == 0;
                LiteTreePlanPolicy pol;
                for (uint32_t R = 1; R <= 16u; ++R) pol.ver_ms[R] = 17.0f + 2.6f * float(R);
                LiteTreePlanResult rb, rf;
                CHECK_OK(sb->build_plan(pol, &rb));
                CHECK_OK(sf->build_plan(pol, &rf));
                plan_ok = plan_ok && std::memcmp(&rb.plan, &rf.plan, sizeof(TreePlan)) == 0 && rb.R == rf.R &&
                          rb.popped == rf.popped && rb.objective == rf.objective &&
                          rb.expected_len == rf.expected_len &&
                          std::memcmp(rb.tokens_lo, rf.tokens_lo, sizeof(rb.tokens_lo)) == 0 &&
                          std::memcmp(rb.cum_lp, rf.cum_lp, sizeof(rb.cum_lp)) == 0;
            }
            if (cap == 8192u) CHECK(sf->cache_hits() > 0u);
            ++cases;
        }
    }
    CHECK(scores_ok);
    CHECK(plan_ok);

    // Null-safety / bounds.
    {
        std::unique_ptr<Qwen4LiteTreeScorer> s;
        CHECK_OK(Qwen4LiteTreeScorer::create(c, lt_random_weights(c, 1u, false), &s));
        if (!s) return;
        LtCase lc = lt_make_case(c.d_embed, V, 15u, 500u, 9u, true);
        LiteTreeInputs in = lc.inputs();
        in.embed = nullptr;
        in.embed_u8 = tab.u8.data();
        in.embed_scale_f16 = nullptr;
        CHECK(!s->prepare(in).ok());  // incomplete FITQ pair
        in.embed_u8 = nullptr;
        in.embed_scale_f16 = tab.scale.data();
        CHECK(!s->prepare(in).ok());
        in.embed_u8 = tab.u8.data();
        in.root_tok = int32_t(V);
        CHECK(!s->prepare(in).ok());  // root out of range
        in.root_tok = lc.root;
        in.vocab = 0u;
        CHECK(!s->prepare(in).ok());
        in.vocab = V;
        CHECK_OK(s->prepare(in));
        // BF16 `embed` takes precedence when both are set.
        LiteTreeInputs in2 = lc.inputs();
        in2.embed = tab.bf16.data();
        in2.embed_u8 = tab.u8.data();
        in2.embed_scale_f16 = tab.scale.data();
        CHECK_OK(s->prepare(in2));
    }
    std::printf("[p6v] LiteTree FITQ int8row embed vs gather-materialised BF16 (%u cases, cache 8192/0/4 + warm): "
                "scores %s, plans %s\n",
                cases, scores_ok ? "bit-exact" : "DIFF", plan_ok ? "identical" : "DIFF");
}

// Host mirror of DynFitqGatherParams (shaders/common/dyn_fitq_gather.metal).
struct DynFitqGatherParamsHost {
    uint32_t tokens, dim, table_rows, copies, out_stride, pad0, pad1, pad2;
};

// G0: qw4_nd16_embed_carry_fitq (int8row table) == qw4_nd16_embed_carry (strict) on the gather-materialised BF16 table,
// bit-for-bit, for carry_rows = 0 / beta = 0 / beta = 0.5 / beta = 1 / k = 0 / invalid + out-of-vocab ids / zero-sum
// rows; the materialised table itself comes from the real dyn_fitq_int8row_gather kernel (== host reference), so the
// carry_rows == 0 output equals embed_rows([anchor, MASK ...]) on FITQ.
void test_p6v_embed_carry_fitq_kernel(Gpu& g) {
    MetalPipeline p_bf, p_fq, p_ga;
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_embed_carry", &p_bf));
    CHECK_OK(g.dev->get_pipeline("qw4_nd16_embed_carry_fitq", &p_fq));
    CHECK_OK(g.dev->get_pipeline("dyn_fitq_int8row_gather", &p_ga));
    if (!p_bf.valid() || !p_fq.valid() || !p_ga.valid()) return;
    constexpr uint32_t V = 300, rows = 16, stride = QW4_ND16_CARRY_MAX;
    std::mt19937 rng(4711u);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    struct Case {
        uint32_t carry_rows, k;
        float    beta;
    };
    const Case cases[] = {{0, 4, 0.5f}, {15, 8, 0.5f}, {10, 3, 1.0f}, {9, 8, 0.0f},
                          {5, 0, 0.5f}, {15, 1, 0.25f}, {12, 8, 0.6f}};
    bool gather_ok = true, all_ok = true, oracle_ok = true, legacy_ok = true;
    uint32_t n_cmp = 0;
    for (uint32_t H : {128u, 320u, 2048u}) {
        const FitqEmbedTable tab = fitq_make_embed_table(V, H, 1000u + H);
        MetalBuffer bu, bs, bgi, be, bi, bw, bx_bf, bx_fq;
        CHECK_OK(g.dev->alloc_shared(size_t(V) * H, 128, &bu));
        CHECK_OK(g.dev->alloc_shared(size_t(V) * 2u, 128, &bs));
        CHECK_OK(g.dev->alloc_shared(size_t(V) * 4u, 128, &bgi));
        CHECK_OK(g.dev->alloc_shared(size_t(V) * H * 2u, 128, &be));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * stride * 4u, 128, &bi));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * stride * 4u, 128, &bw));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * H * 2u, 128, &bx_bf));
        CHECK_OK(g.dev->alloc_shared(size_t(rows) * H * 2u, 128, &bx_fq));
        if (!bx_fq.valid()) return;
        std::memcpy(bu.host_ptr, tab.u8.data(), tab.u8.size());
        std::memcpy(bs.host_ptr, tab.scale.data(), tab.scale.size() * 2u);
        auto* gi = static_cast<int32_t*>(bgi.host_ptr);
        for (uint32_t v = 0; v < V; ++v) gi[v] = int32_t(v);
        // Materialise the BF16 table with the production gather kernel (embed_rows' FITQ path).
        {
            DynFitqGatherParamsHost gp{V, H, V, 1u, H, 0u, 0u, 0u};
            std::memset(be.host_ptr, 0xCD, be.size);
            CHECK_OK(g.s->begin_frame());
            const std::array<BufferView, 4> gb = {bu.view(), bs.view(), bgi.view(), be.view()};
            g.s->dispatch_threadgroups(p_ga, V, 1u, 1u, 256u, 1u, 1u, gb.data(), 4u, &gp, sizeof(gp), 0u);
            uint64_t ev = 0;
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));
            gather_ok = gather_ok && std::memcmp(be.host_ptr, tab.bf16.data(), tab.bf16.size() * 2u) == 0;
        }
        const auto* e = static_cast<const uint16_t*>(be.host_ptr);
        auto* ids = static_cast<int32_t*>(bi.host_ptr);
        auto* ws = static_cast<float*>(bw.host_ptr);
        for (uint32_t i = 0; i < rows * stride; ++i) {
            ids[i] = int32_t(rng() % (V + 8u)) - 3;  // includes -3..-1 and >= V (skipped)
            ws[i] = ud(rng);
        }
        for (uint32_t cc = 0; cc < stride; ++cc) ws[3u * stride + cc] = 0.0f;  // zero-sum row -> mask copy
        for (uint32_t cc = 0; cc < stride; ++cc) {                             // all-invalid ids -> mask copy
            ids[8u * stride + cc] = (cc % 2u) ? -1 : int32_t(V + cc);
            ws[8u * stride + cc] = 0.7f;
        }
        ids[4u * stride + 0u] = 5;  // zero-scale row as a candidate
        ids[4u * stride + 1u] = 7;  // subnormal-scale row as a candidate
        for (const int32_t mask : {7, 5}) {  // subnormal-scale / zero-scale MASK rows
            const int32_t anchor = 42;
            for (const Case& tc : cases) {
                Qw4Nd16EmbedCarryParams prm{};
                prm.rows = rows;
                prm.H = H;
                prm.V = V;
                prm.anchor_tok = uint32_t(anchor);
                prm.mask_id = uint32_t(mask);
                prm.carry_rows = tc.carry_rows;
                prm.k_carry = tc.k;
                prm.carry_stride = stride;
                prm.beta = tc.beta;
                std::memset(bx_bf.host_ptr, 0xCD, bx_bf.size);
                std::memset(bx_fq.host_ptr, 0xAB, bx_fq.size);
                CHECK_OK(g.s->begin_frame());
                const std::array<BufferView, 4> b4 = {be.view(), bi.view(), bw.view(), bx_bf.view()};
                g.s->dispatch_threadgroups(p_bf, (H + 255u) / 256u, rows, 1u, 256u, 1u, 1u, b4.data(), 4u, &prm,
                                           sizeof(prm), 0u);
                const std::array<BufferView, 5> b5 = {bu.view(), bs.view(), bi.view(), bw.view(), bx_fq.view()};
                g.s->dispatch_threadgroups(p_fq, (H + 255u) / 256u, rows, 1u, 256u, 1u, 1u, b5.data(), 5u, &prm,
                                           sizeof(prm), 0u);
                uint64_t ev = 0;
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));
                const size_t nb = size_t(rows) * H * 2u;
                all_ok = all_ok && std::memcmp(bx_bf.host_ptr, bx_fq.host_ptr, nb) == 0;
                const std::vector<uint16_t> exp = lt_carry_oracle(tab.bf16.data(), V, H, rows, anchor, mask,
                                                                  tc.carry_rows, tc.k, tc.beta, ids, ws, stride);
                oracle_ok = oracle_ok && std::memcmp(bx_fq.host_ptr, exp.data(), nb) == 0;
                if (tc.carry_rows == 0u || tc.beta == 0.0f || tc.k == 0u) {
                    const auto* x = static_cast<const uint16_t*>(bx_fq.host_ptr);
                    bool lo = std::memcmp(x, e + size_t(anchor) * H, H * 2u) == 0;
                    for (uint32_t r = 1; r < rows; ++r) {
                        lo = lo && std::memcmp(x + size_t(r) * H, e + size_t(mask) * H, H * 2u) == 0;
                    }
                    legacy_ok = legacy_ok && lo;
                }
                ++n_cmp;
            }
        }
    }
    CHECK(gather_ok);
    CHECK(all_ok);
    CHECK(oracle_ok);
    CHECK(legacy_ok);
    std::printf("[p6v] dyn_fitq_int8row_gather == host int8row reference %s; qw4_nd16_embed_carry_fitq vs "
                "qw4_nd16_embed_carry on the gathered table (H=128/320/2048, %u cases) bit-exact %s, vs fma oracle %s; "
                "carry_rows=0 / beta=0 / k=0 == FITQ embed_rows %s\n",
                gather_ok ? "PASS" : "FAIL", n_cmp, all_ok ? "PASS" : "FAIL", oracle_ok ? "PASS" : "FAIL",
                legacy_ok ? "PASS" : "FAIL");
}

std::vector<BundleTensorSpec> lt_bundle_items(const LiteTreeConfig& c, const LiteTreeWeights& w, bool drop_last) {
    std::vector<BundleTensorSpec> items;
    const uint32_t n = drop_last ? kLiteTreeNumTensors - 1u : kLiteTreeNumTensors;
    for (uint32_t i = 0; i < n; ++i) {
        const LiteTreeTensorInfo ti = litetree_tensor_info(c, i);
        const std::vector<float>& v = *litetree_tensor_slot(w, i);
        BundleTensorSpec t{};
        t.name = std::string("litetree.") + ti.name;
        t.qkind = QuantKind::None;
        for (uint32_t s = 0; s < ti.ndim; ++s) t.shape.push_back(ti.shape[s]);
        if (i % 2u == 0u) {
            t.dtype = DType::BF16;
            t.data.resize(v.size() * 2u);
            auto* p = reinterpret_cast<uint16_t*>(t.data.data());
            for (size_t e = 0; e < v.size(); ++e) p[e] = f32_to_bf16_u16(v[e]);
        } else {
            t.dtype = DType::F32;
            t.data.resize(v.size() * 4u);
            std::memcpy(t.data.data(), v.data(), t.data.size());
        }
        items.push_back(std::move(t));
    }
    return items;
}

// `policy` (nullptr = valid default) replaces the plan-policy JSON tail (leading comma included).
std::string lt_bundle_json(const LiteTreeConfig& c, uint32_t K_override = 0u, uint32_t d_override = 0u,
                           const char* policy = nullptr) {
    std::string ver = "[0";
    for (uint32_t R = 1; R <= 16u; ++R) ver += "," + std::to_string(20.0 + 0.5 * R);
    ver += "]";
    const std::string pol = policy ? std::string(policy) : (",\"fixed_ms\":2.0,\"min_R\":2,\"ver_ms\":" + ver);
    return ",\"litetree\":{\"d_embed\":" + std::to_string(d_override ? d_override : c.d_embed) +
           ",\"max_depth\":" + std::to_string(c.max_depth) + ",\"K\":" + std::to_string(K_override ? K_override : c.K) +
           ",\"r\":" + std::to_string(c.r) + ",\"m_h\":" + std::to_string(c.m_h) +
           ",\"mlp_hid\":" + std::to_string(c.mlp_hid) + pol + "}";
}

void test_p6t_bundle_compat(Gpu& g, const std::filesystem::path& work_dir) {
    std::filesystem::create_directories(work_dir);
    constexpr uint32_t layers = 2, H = 128, nq = 1, nkv = 1, hd = 128, I = 256, Vs = 256, fin = 4u * H, P = 5;
    const std::string sha = kNd16TestSha;
    MetalBuffer taps;
    CHECK_OK(g.dev->alloc_shared(uint64_t(P) * fin * 2ULL, 128ULL, &taps));
    std::vector<uint16_t> x0_init(16u * H);
    {
        std::mt19937 rng(6060u);
        std::normal_distribution<float> d(0.0f, 0.5f);
        auto* p = static_cast<uint16_t*>(taps.host_ptr);
        for (uint32_t i = 0; i < P * fin; ++i) p[i] = f32_to_bf16_u16(d(rng));
        for (uint16_t& v : x0_init) v = f32_to_bf16_u16(d(rng));
    }
    auto run_block = [&](Qwen4NaxDraft16& nd) {
        CHECK_OK(nd16_run_ingest(g, nd, 0, taps, fin, P, 0u));
        std::memcpy(nd.x0_scratch().host_ptr, x0_init.data(), x0_init.size() * 2u);
        std::vector<float> lg;
        CHECK_OK(nd16_run_block(g, nd, 0, P, &lg));
    };

    // ---- (a) legacy v1 bundle: zero config change, no Phase T buffers (identical buffer set / scratch bytes) ----
    const std::string p_v1 = (work_dir / "v1.dynamo").string();
    write_synthetic_tiny_nd16_bundle(p_v1, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha);
    NaxDraft16Options o1;
    o1.path = p_v1;
    o1.expected_target_config_sha256 = sha;
    std::unique_ptr<Qwen4NaxDraft16> nd1;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o1, &nd1));
    if (!nd1) return;
    const NaxDraft16Config& c1 = nd1->config();
    CHECK(c1.carry_topk == 0u && c1.carry_beta == 0.0f && !c1.has_litetree && nd1->litetree() == nullptr &&
          !nd1->shortlist_topk_enabled() && !nd1->carry_enabled());
    run_block(*nd1);
    std::vector<float> lg_legacy(nd1->logits_host(), nd1->logits_host() + 16u * Vs);
    std::vector<int32_t> ids_legacy(nd1->top_ids_host(), nd1->top_ids_host() + 32u);
    std::vector<float> pr_legacy(nd1->top_probs_host(), nd1->top_probs_host() + 32u);
    CHECK(nd1->top_k_ids_host() == nullptr && nd1->top_k_lp_host() == nullptr && nd1->none_lp_host() == nullptr &&
          nd1->carry_ids_host() == nullptr && nd1->carry_weights_host() == nullptr);
    nd1->set_shortlist_topk(true);  // no-op without Phase T buffers
    CHECK(!nd1->shortlist_topk_enabled());
    CHECK(nd1->stage_carry_from_topk(1u, 6u, 4u) == 0u);
    CHECK(!nd1->encode_embed_carry(*g.s, nd1->x0_scratch(), 2u, 0, 16u, 0u, 0u, 0.0f).ok());
    CHECK(nd1->encode_embed_carry_fitq(*g.s, nd1->x0_scratch(), nd1->x0_scratch(), 2u, 0, 16u, 0u, 0u, 0.0f).code ==
          ErrorCode::Unsupported);
    uint64_t v1_scratch = nd1->scratch_bytes();
    uint32_t v1_bufs = 0;
    nd1->for_each_buffer([](const MetalBuffer&, void* ctx) { ++(*static_cast<uint32_t*>(ctx)); }, &v1_bufs);

    // ---- (b) SoloSpec bundle: carry keys + /litetree metadata + litetree.* tensors (BF16 and F32) ----
    LiteTreeConfig lc;
    lc.d_embed = H;
    lc.r = 16;
    lc.m_h = 8;
    lc.mlp_hid = 32;
    const LiteTreeWeights lw = lt_random_weights(lc, 99u, true);
    Nd16V2Opts os;
    os.extra_drafter_json = ",\"carry_topk\":4,\"carry_beta\":0.5";
    os.extra_top_json = lt_bundle_json(lc);
    os.extra_items = lt_bundle_items(lc, lw, false);
    const std::string p_ss = (work_dir / "solospec.dynamo").string();
    write_synthetic_tiny_nd16_bundle(p_ss, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &os);
    NaxDraft16Options o2 = o1;
    o2.path = p_ss;
    std::unique_ptr<Qwen4NaxDraft16> nd2;
    CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o2, &nd2));
    if (!nd2) return;
    const NaxDraft16Config& c2 = nd2->config();
    CHECK(c2.carry_topk == 4u && c2.carry_beta == 0.5f && c2.has_litetree && nd2->litetree() != nullptr &&
          nd2->shortlist_topk_enabled() && nd2->carry_enabled());
    CHECK(c2.litetree.r == 16u && c2.litetree.m_h == 8u && c2.litetree.mlp_hid == 32u && c2.litetree_policy.min_R == 2u &&
          c2.litetree_policy.ver_ms[16] == 28.0f && c2.litetree_policy.fixed_ms == 2.0f);
    if (nd2->litetree() != nullptr) {
        bool wok = true;
        for (uint32_t i = 0; i < kLiteTreeNumTensors; ++i) {
            wok = wok && *litetree_tensor_slot(nd2->litetree()->weights(), i) == *litetree_tensor_slot(lw, i);
        }
        CHECK(wok);
    }
    {
        // Exactly the 5 Phase T buffers are added on top of the legacy set.
        uint32_t ss_bufs = 0;
        nd2->for_each_buffer([](const MetalBuffer&, void* ctx) { ++(*static_cast<uint32_t*>(ctx)); }, &ss_bufs);
        CHECK(ss_bufs == v1_bufs + 5u && nd2->scratch_bytes() > v1_scratch);
    }
    // Base weights identical to v1 (extra tensors appended, no extra RNG draws): the topk kernel must reproduce v1's
    // top2 top_ids / top_probs bit-for-bit, plus top-16 consistent with the CPU oracle over the same logits.
    run_block(*nd2);
    CHECK(std::memcmp(nd2->logits_host(), lg_legacy.data(), lg_legacy.size() * 4u) == 0);
    CHECK(std::memcmp(nd2->top_ids_host(), ids_legacy.data(), 32u * 4u) == 0);
    CHECK(std::memcmp(nd2->top_probs_host(), pr_legacy.data(), 32u * 4u) == 0);
    {
        bool ok = true;
        lt_topk_oracle_check(nd2->logits_host(), 16u, Vs, Vs, nd2->shortlist_lut_host(), nd2->top_k_ids_host(),
                             nd2->top_k_lp_host(), nd2->none_lp_host(), &ok);
        for (uint32_t r = 0; r < 16u; ++r) {
            ok = ok && nd2->top_k_ids_host()[r * 16u] == ids_legacy[r * 2u] &&
                 nd2->top_k_ids_host()[r * 16u + 1u] == ids_legacy[r * 2u + 1u];
        }
        CHECK(ok);
    }

    // LiteTree end-to-end on real drafter outputs (hfinal rows + top-16).
    constexpr uint32_t V = 1400;
    MetalBuffer emb;
    CHECK_OK(g.dev->alloc_shared(size_t(V) * H * 2u, 128, &emb));
    {
        std::mt19937 rng(8080u);
        std::normal_distribution<float> d(0.0f, 0.05f);
        auto* e = static_cast<uint16_t*>(emb.host_ptr);
        for (size_t i = 0; i < size_t(V) * H; ++i) e[i] = f32_to_bf16_u16(d(rng));
    }
    if (Qwen4LiteTreeScorer* lt = nd2->litetree()) {
        LiteTreeInputs in;
        in.root_tok = 1000;
        in.depth = 15u;
        in.cand_ids = nd2->top_k_ids_host();
        in.cand_lp = nd2->top_k_lp_host();
        in.none_lp = nd2->none_lp_host();
        in.hidden = nd2->hfinal_out_host();
        in.hidden_stride = H;
        in.embed = static_cast<const uint16_t*>(emb.host_ptr);
        in.vocab = V;
        CHECK_OK(lt->prepare(in));
        const double err = lt_compare_oracle(*lt, in);
        CHECK(err >= 0.0 && err <= 2e-3);
        LiteTreePlanResult res;
        CHECK_OK(lt->build_plan(c2.litetree_policy, &res));
        CHECK(validate_tree_plan(res.plan).ok() && res.plan.token_ids[0] == 1000 && res.R >= 2u && res.R <= 16u);
        std::printf("[p6t] SoloSpec bundle: LiteTree on drafter top-16 + hfinal: oracle max |dlogp| %.3g, plan R=%u "
                    "(popped %u, is_tree %u, E[len] %.3f)\n",
                    err, res.R, res.popped, unsigned(res.plan.is_tree), res.expected_len);
    }

    // Prediction Carry staging + GPU encode (bit-exact vs oracle), and legacy equality when carry_rows == 0.
    {
        CHECK(nd2->stage_carry_from_topk(1u, 6u, 4u) == 6u);
        CHECK(nd2->stage_carry_from_topk(1u, 16u, 4u) == 0u);
        CHECK(nd2->stage_carry_from_topk(1u, 6u, 9u) == 0u);
        bool st_ok = true;
        for (uint32_t j = 1; j <= 6u; ++j) {
            double s = 0.0;
            for (uint32_t cc = 0; cc < 4u; ++cc) {
                st_ok = st_ok && nd2->carry_ids_host()[j * 8u + cc] == nd2->top_k_ids_host()[j * 16u + cc];
                s += nd2->carry_weights_host()[j * 8u + cc];
            }
            for (uint32_t cc = 4; cc < 8u; ++cc) st_ok = st_ok && nd2->carry_ids_host()[j * 8u + cc] == -1;
            st_ok = st_ok && std::fabs(s - 1.0) < 1e-5;
        }
        CHECK(st_ok);
        const auto* e = static_cast<const uint16_t*>(emb.host_ptr);
        const int32_t mask = c2.mask_token_id;
        CHECK_OK(g.s->begin_frame());
        CHECK_OK(nd2->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 6u, 4u, 0.5f));
        uint64_t ev = 0;
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
        std::vector<uint16_t> exp = lt_carry_oracle(e, V, H, 16u, 1000, mask, 6u, 4u, 0.5f, nd2->carry_ids_host(),
                                                    nd2->carry_weights_host(), 8u);
        CHECK(std::memcmp(nd2->x0_scratch().host_ptr, exp.data(), exp.size() * 2u) == 0);
        CHECK_OK(g.s->begin_frame());
        CHECK_OK(nd2->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 0u, 4u, 0.5f));
        CHECK_OK(g.s->commit(&ev));
        CHECK_OK(g.s->wait_event(ev));
        const auto* x = static_cast<const uint16_t*>(nd2->x0_scratch().host_ptr);
        bool lo = std::memcmp(x, e + size_t(1000) * H, H * 2u) == 0;
        for (uint32_t r = 1; r < 16u; ++r) lo = lo && std::memcmp(x + size_t(r) * H, e + size_t(mask) * H, H * 2u) == 0;
        CHECK(lo);
        // Argument validation.
        CHECK(!nd2->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 16u, 4u, 0.5f).ok());
        CHECK(!nd2->encode_embed_carry(*g.s, emb.view(), V, int32_t(V), 16u, 6u, 4u, 0.5f).ok());
        CHECK(!nd2->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 6u, 9u, 0.5f).ok());
        CHECK(!nd2->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 6u, 4u, 1.5f).ok());
        CHECK(!nd2->encode_embed_carry(*g.s, emb.view(), V + 1u, 1000, 16u, 6u, 4u, 0.5f).ok());

        // P6V Wave 3: encode_embed_carry_fitq over an int8row table == encode_embed_carry over its gather-materialised
        // BF16 table (same staged carry rows), for carry_rows = 6 / 0 and beta = 0.5 / 0; argument validation.
        const FitqEmbedTable tab = fitq_make_embed_table(V, H, 2026u);
        MetalBuffer fu, fs, fe, xf;
        CHECK_OK(g.dev->alloc_shared(size_t(V) * H, 128, &fu));
        CHECK_OK(g.dev->alloc_shared(size_t(V) * 2u, 128, &fs));
        CHECK_OK(g.dev->alloc_shared(size_t(V) * H * 2u, 128, &fe));
        CHECK_OK(g.dev->alloc_shared(size_t(16u) * H * 2u, 128, &xf));
        if (xf.valid()) {
            std::memcpy(fu.host_ptr, tab.u8.data(), tab.u8.size());
            std::memcpy(fs.host_ptr, tab.scale.data(), tab.scale.size() * 2u);
            std::memcpy(fe.host_ptr, tab.bf16.data(), tab.bf16.size() * 2u);
            const BufferView xfv = xf.view();
            bool fq_ok = true;
            struct FqCase {
                uint32_t carry_rows;
                float    beta;
            };
            for (const FqCase fc : {FqCase{6u, 0.5f}, FqCase{0u, 0.5f}, FqCase{6u, 0.0f}, FqCase{15u, 1.0f}}) {
                std::memset(xf.host_ptr, 0xAB, xf.size);
                CHECK_OK(g.s->begin_frame());
                CHECK_OK(nd2->encode_embed_carry(*g.s, fe.view(), V, 1000, 16u, fc.carry_rows, 4u, fc.beta));
                CHECK_OK(nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V, 1000, 16u, fc.carry_rows, 4u,
                                                      fc.beta, &xfv));
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));
                fq_ok = fq_ok && std::memcmp(nd2->x0_scratch().host_ptr, xf.host_ptr, size_t(16u) * H * 2u) == 0;
            }
            CHECK(fq_ok);
            std::printf("[p6v] Qwen4NaxDraft16::encode_embed_carry_fitq == encode_embed_carry on the gathered table "
                        "(4 cases) %s\n", fq_ok ? "PASS" : "FAIL");
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V, 1000, 16u, 16u, 4u, 0.5f).ok());
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V, int32_t(V), 16u, 6u, 4u, 0.5f).ok());
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V, 1000, 16u, 6u, 9u, 0.5f).ok());
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V, 1000, 16u, 6u, 4u, 1.5f).ok());
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(), V + 1u, 1000, 16u, 6u, 4u, 0.5f).ok());
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), fs.view(V * 2u - 2u, 2u), V, 1000, 16u, 6u, 4u,
                                                0.5f).ok());  // scale view too small
            CHECK(!nd2->encode_embed_carry_fitq(*g.s, fu.view(), BufferView{}, V, 1000, 16u, 6u, 4u, 0.5f).ok());
        }
    }

    // ---- (c) invalid SoloSpec metadata is rejected ----
    auto expect_fail = [&](const char* tag, const Nd16V2Opts& ob) {
        const std::string pb = (work_dir / (std::string("bad_") + tag + ".dynamo")).string();
        write_synthetic_tiny_nd16_bundle(pb, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &ob);
        NaxDraft16Options ob_o = o1;
        ob_o.path = pb;
        std::unique_ptr<Qwen4NaxDraft16> tmp;
        const bool failed = !Qwen4NaxDraft16::load(*g.dev, ob_o, &tmp).ok();
        if (!failed) std::fprintf(stderr, "  expected load failure: %s\n", tag);
        CHECK(failed);
    };
    {
        Nd16V2Opts ob;
        ob.extra_drafter_json = ",\"carry_topk\":9";
        expect_fail("carry_topk", ob);
        ob.extra_drafter_json = ",\"carry_beta\":1.5";
        expect_fail("carry_beta", ob);
        ob.extra_drafter_json.clear();
        ob.extra_top_json = lt_bundle_json(lc, 8u);
        ob.extra_items = lt_bundle_items(lc, lw, false);
        expect_fail("lt_k8", ob);
        ob.extra_top_json = lt_bundle_json(lc, 0u, 256u);
        expect_fail("lt_dembed", ob);
        ob.extra_top_json = lt_bundle_json(lc);
        ob.extra_items = lt_bundle_items(lc, lw, true);
        expect_fail("lt_missing", ob);
        ob.extra_items = lt_bundle_items(lc, lw, false);
        ob.extra_items[3].data.resize(ob.extra_items[3].data.size() - 4u);
        expect_fail("lt_size", ob);

        // Exact shape validation: transposed Wh.weight [d, r] (same element count), 1-D w_tok.weight [d],
        // and 2-D T [max_depth, slots * K].
        ob.extra_items = lt_bundle_items(lc, lw, false);
        std::swap(ob.extra_items[0].shape[0], ob.extra_items[0].shape[1]);
        expect_fail("lt_wh_transposed", ob);
        ob.extra_items = lt_bundle_items(lc, lw, false);
        ob.extra_items[15].shape = {uint64_t(lc.d_embed)};
        expect_fail("lt_wtok_1d", ob);
        ob.extra_items = lt_bundle_items(lc, lw, false);
        ob.extra_items[18].shape = {uint64_t(lc.max_depth), uint64_t(lc.slots()) * lc.K};
        expect_fail("lt_T_2d", ob);

        // Invalid plan policy metadata.
        ob.extra_items = lt_bundle_items(lc, lw, false);
        const std::pair<const char*, const char*> bad_pol[] = {
            {"pol_ver_neg", ",\"ver_ms\":[0,20,-1.5]"},
            {"pol_ver_nan", ",\"ver_ms\":[0,20,NaN]"},          // rejected by the JSON parser or the policy check
            {"pol_ver_inf", ",\"ver_ms\":[0,20,1e400]"},        // overflow: rejected by the parser or finiteness
            {"pol_minR_gt_maxR", ",\"min_R\":9,\"max_R\":4"},
            {"pol_fixed_ms_zero", ",\"fixed_ms\":0"},
            {"pol_fixed_ms_neg", ",\"fixed_ms\":-2.0"},
        };
        for (const auto& bp : bad_pol) {
            ob.extra_top_json = lt_bundle_json(lc, 0u, 0u, bp.second);
            expect_fail(bp.first, ob);
        }
        // Positive control: a policy with only valid overrides still loads.
        {
            ob.extra_top_json = lt_bundle_json(lc, 0u, 0u, ",\"min_R\":4,\"max_R\":4,\"fixed_ms\":0.5,\"ver_ms\":[0,1,2]");
            const std::string pg = (work_dir / "good_policy.dynamo").string();
            write_synthetic_tiny_nd16_bundle(pg, layers, H, nq, nkv, hd, I, Vs, 2u, {19u, 23u}, 1000u, sha, &ob);
            NaxDraft16Options og = o1;
            og.path = pg;
            std::unique_ptr<Qwen4NaxDraft16> ndg;
            CHECK_OK(Qwen4NaxDraft16::load(*g.dev, og, &ndg));
            if (ndg) {
                const LiteTreePlanPolicy& pp = ndg->config().litetree_policy;
                CHECK(pp.min_R == 4u && pp.max_R == 4u && pp.fixed_ms == 0.5f && pp.ver_ms[2] == 2.0f && pp.ver_ms[3] == 0.0f);
            }
        }
    }

    // ---- (d) rollback flags ----
    {
        setenv("DYNAMO_NO_P6T_LITETREE", "1", 1);
        std::unique_ptr<Qwen4NaxDraft16> nd3;
        CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o2, &nd3));
        unsetenv("DYNAMO_NO_P6T_LITETREE");
        if (nd3) CHECK(nd3->litetree() == nullptr && nd3->carry_enabled() && nd3->shortlist_topk_enabled());

        setenv("DYNAMO_NO_P6T_PRED_CARRY", "1", 1);
        std::unique_ptr<Qwen4NaxDraft16> nd4;
        CHECK_OK(Qwen4NaxDraft16::load(*g.dev, o2, &nd4));
        unsetenv("DYNAMO_NO_P6T_PRED_CARRY");
        if (nd4) {
            CHECK(nd4->litetree() != nullptr && !nd4->carry_enabled() && nd4->shortlist_topk_enabled());
            for (uint32_t i = 0; i < 16u * 8u; ++i) {
                nd4->carry_ids_host()[i] = int32_t(i % V);
                nd4->carry_weights_host()[i] = 0.25f;
            }
            CHECK_OK(g.s->begin_frame());
            CHECK_OK(nd4->encode_embed_carry(*g.s, emb.view(), V, 1000, 16u, 6u, 4u, 0.5f));
            uint64_t ev = 0;
            CHECK_OK(g.s->commit(&ev));
            CHECK_OK(g.s->wait_event(ev));
            const auto* e = static_cast<const uint16_t*>(emb.host_ptr);
            const auto* x = static_cast<const uint16_t*>(nd4->x0_scratch().host_ptr);
            bool lo = std::memcmp(x, e + size_t(1000) * H, H * 2u) == 0;
            for (uint32_t r = 1; r < 16u; ++r) {
                lo = lo && std::memcmp(x + size_t(r) * H, e + size_t(nd4->config().mask_token_id) * H, H * 2u) == 0;
            }
            CHECK(lo);
        }
    }
    std::printf("[p6t] nd16 v1 bundle unchanged + topk legacy bit-exact; SoloSpec bundle (carry + litetree BF16/F32) "
                "load, carry stage/encode bit-exact, 15 invalid bundles rejected (incl. wrong-shape tensors, bad ver_ms / "
                "min_R > max_R / fixed_ms <= 0), rollback flags PASS\n");
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false, assert_accept = false;
    uint32_t prefix_len = 0u, dump_gen = 0u;
    std::string probe_model, probe_tok, probe_draft, prompt_file, dump_model, dump_tok, dump_pf, dump_out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--assert-accept") assert_accept = true;
        else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
        else if (a == "--prefix-len" && i + 1 < argc) prefix_len = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--dump-greedy" && i + 5 < argc) {
            dump_model = argv[++i];
            dump_tok = argv[++i];
            dump_pf = argv[++i];
            dump_gen = static_cast<uint32_t>(std::stoul(argv[++i]));
            dump_out = argv[++i];
        } else if (a == "--probe-35b" && i + 3 < argc) {
            probe_model = argv[++i];
            probe_tok = argv[++i];
            probe_draft = argv[++i];
        }
    }

    const std::filesystem::path repo_root = find_repo_root();
    if (!dump_model.empty()) {
        dump_greedy_trajectory(repo_root, dump_model, dump_tok, dump_pf, dump_gen, dump_out);
        return g_fail == 0 ? 0 : 1;
    }
    if (!probe_model.empty()) {
        probe_35b_dynamoq(repo_root, probe_model, probe_tok, probe_draft, prompt_file, prefix_len, assert_accept);
        std::printf("test_qwen4_nax_draft16 --probe-35b: %d checks, %d failed\n", g_checks, g_fail);
        return g_fail == 0 ? 0 : 1;
    }

    test_p1c_tree_verify();
    test_p6t_litetree_cpu();
    test_p6v_litetree_fitq_cpu();
    test_p6t_litetree_latency();

    Gpu g;
    if (!open_gpu(&g)) {
        std::printf("test_qwen4_nax_draft16: Metal 4 GPU / metallib unavailable -> skip GPU tests\n");
        return g_fail == 0 ? 77 : 1;
    }

    test_g0_nd16_kernels(g);
    test_p2c_tree_gpu_parity(g);
    test_tree16_attn_qsa_gpu_parity(g);

    test_nd16_tiny_bundle_e2e(g, repo_root / ".worktrees" / "nd16_test");
    test_nd16_slot_reuse_and_rollback(g, repo_root / ".worktrees" / "nd16_slot_test");
    test_nd16_dyn_conv_kernel(g);
    test_nd16_v2_config(g, repo_root / ".worktrees" / "nd16_v2_cfg_test");
    test_nd16_v2_direct_ingest_dyn_conv(g, repo_root / ".worktrees" / "nd16_v2_test");
    test_nd16_output_row_offset(g, repo_root / ".worktrees" / "nd16_off_test");
    test_nd16_build_plan_from_top2(g, repo_root / ".worktrees" / "nd16_plan_test");
    test_p6t_shortlist_topk_kernel(g);
    test_p6t_shortlist_topk_degenerate(g);
    test_p6t_embed_carry_kernel(g);
    test_p6v_embed_carry_fitq_kernel(g);
    test_p6t_bundle_compat(g, repo_root / ".worktrees" / "nd16_p6t_test");
    test_torch_to_cpp_nd16_parity(g, repo_root, repo_root / ".worktrees" / "nd16_parity_test");
    test_engine_nax_draft16_and_tap_dump(repo_root, repo_root / ".worktrees" / "nd16_e2e_test");

    // P6W property test: fused shortlist_nax_top2 + A8/Split-K block parity vs exact-BF16 oracle (v1 & v2 dyn-conv).
    {
        for (bool dyn_conv : {false, true}) {
            NaxDraft16Config cfg{};
            cfg.layers = 2u;
            cfg.hidden = 512u;
            cfg.heads = 4u;
            cfg.kv_heads = 2u;
            cfg.inter = 1024u;
            cfg.shortlist_size = 512u;
            cfg.block_size = 16u;
            cfg.has_dyn_conv = dyn_conv;
            cfg.conv_kp_dim = dyn_conv ? 256u : 0u;
            cfg.conv_group_size = dyn_conv ? 8u : 0u;
            cfg.direct_kv_ingest = dyn_conv;
            std::unique_ptr<Qwen4NaxDraft16> nd;
            CHECK_OK(Qwen4NaxDraft16::create_synthetic_for_bench(*g.dev, cfg, false, &nd));
            auto* x0p = static_cast<uint16_t*>(nd->x0_scratch().host_ptr);
            std::mt19937 rng(dyn_conv ? 6021u : 6011u);
            std::normal_distribution<float> dist(0.0f, 0.5f);
            for (size_t i = 0; i < size_t(cfg.block_size) * cfg.hidden; ++i) {
                x0p[i] = f32_to_bf16_u16(dist(rng));
            }
            auto run_blk = [&](bool fused_top2, bool use_a8, std::vector<int32_t>* ids, std::vector<float>* probs,
                               std::vector<uint16_t>* hf) {
                nd->reset_slot(0, 0);
                CHECK_OK(g.s->begin_frame());
                CHECK_OK(nd->encode_block(*g.s, 0, nd->x0_scratch(), 0, cfg.block_size, nullptr, nullptr, fused_top2,
                                          use_a8));
                uint64_t ev = 0;
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));
                const uint32_t out_r = cfg.block_size - cfg.output_row_offset;
                ids->assign(nd->top_ids_host(), nd->top_ids_host() + size_t(out_r) * 2u);
                probs->assign(nd->top_probs_host(), nd->top_probs_host() + size_t(out_r) * 2u);
                const uint16_t* hp = nd->hfinal_host();
                hf->assign(hp, hp + size_t(cfg.block_size) * cfg.hidden);
            };
            std::vector<int32_t> id_ref, id_ft2, id_a8;
            std::vector<float> pr_ref, pr_ft2, pr_a8;
            std::vector<uint16_t> hf_ref, hf_ft2, hf_a8;
            run_blk(false, false, &id_ref, &pr_ref, &hf_ref);
            run_blk(true,  false, &id_ft2, &pr_ft2, &hf_ft2);
            run_blk(true,  true,  &id_a8,  &pr_a8,  &hf_a8);

            // Fused shortlist_nax_top2 (BF16) must preserve hfinal bit-exact and match top_ids / top_probs tightly.
            float max_dp = 0.0f;
            for (size_t i = 0; i < pr_ref.size(); ++i) max_dp = std::max(max_dp, std::fabs(pr_ref[i] - pr_ft2[i]));
            CHECK(hf_ref == hf_ft2 && id_ref == id_ft2 && max_dp <= 1e-4f);

            // A8 + Split-K S=4 must be finite, non-degenerate, and numerically close to exact BF16 (catches sk_part_ races).
            double d2 = 0.0, n2 = 0.0, g2 = 0.0, dot = 0.0;
            size_t nonfin = 0;
            for (size_t i = 0; i < hf_ref.size(); ++i) {
                const float rf = bf16_u16_to_f32(hf_ref[i]);
                const float gf = bf16_u16_to_f32(hf_a8[i]);
                if (!std::isfinite(gf)) ++nonfin;
                const double df = double(gf) - double(rf);
                d2 += df * df; n2 += double(rf) * double(rf); g2 += double(gf) * double(gf); dot += double(rf) * double(gf);
            }
            const double rel = n2 > 0.0 ? std::sqrt(d2 / n2) : std::sqrt(d2);
            const double cos = (n2 > 0.0 && g2 > 0.0) ? (dot / std::sqrt(n2 * g2)) : 1.0;
            size_t top1_match = 0;
            for (size_t r = 0; r < id_ref.size(); r += 2u) top1_match += (id_ref[r] == id_a8[r]);
            std::printf("[p6w] nd16 dyn=%d: fused_top2 max|dp|=%.2e | a8+sk rel=%.4e cos=%.5f top1=%zu/%zu nonfin=%zu\n",
                        int(dyn_conv), max_dp, rel, cos, top1_match, id_ref.size() / 2u, nonfin);
            CHECK(nonfin == 0u && rel < 8e-2 && cos > 0.997);
        }
    }

    // Round 3 (D1a) property test: multi-slot Qwen4NaxDraft16::encode_block_batch (n_slots = 2..4) vs serial
    // encode_block per slot, with distinct slot KV rings / positions, for both v1 (dyn_conv=0, off=0) and v2/v3
    // (dyn_conv=1, off=1), across exact BF16, fused_shortlist_top2 BF16, and A8 + fused_shortlist_top2.
    {
        for (bool dyn_conv : {false, true}) {
            NaxDraft16Config cfg{};
            cfg.layers = 2u;
            cfg.hidden = 512u;
            cfg.heads = 4u;
            cfg.kv_heads = 2u;
            cfg.inter = 1024u;
            cfg.shortlist_size = 512u;
            cfg.block_size = 16u;
            cfg.has_dyn_conv = dyn_conv;
            cfg.conv_kp_dim = dyn_conv ? 256u : 0u;
            cfg.conv_group_size = dyn_conv ? 8u : 0u;
            cfg.direct_kv_ingest = dyn_conv;
            cfg.output_row_offset = dyn_conv ? 1u : 0u;
            std::unique_ptr<Qwen4NaxDraft16> nd;
            CHECK_OK(Qwen4NaxDraft16::create_synthetic_for_bench(*g.dev, cfg, false, &nd, 4u));
            const uint32_t B = cfg.block_size, H = cfg.hidden, Fin = cfg.fusion_in();
            const uint32_t out_rows = B - cfg.output_row_offset;

            std::mt19937 rng(dyn_conv ? 73021u : 73011u);
            std::normal_distribution<float> dist(0.0f, 0.4f);

            // Populate each of the 4 slots with distinct ring KV lengths via encode_ingest.
            const std::array<uint32_t, 4> pos0s = {12u, 27u, 7u, 35u};
            MetalBuffer taps_buf;
            CHECK_OK(g.dev->alloc_shared(uint64_t(40u) * Fin * 2u, 128u, &taps_buf));
            for (uint32_t sl = 0; sl < 4u; ++sl) {
                auto* tp = static_cast<uint16_t*>(taps_buf.host_ptr);
                for (size_t i = 0; i < size_t(pos0s[sl]) * Fin; ++i) tp[i] = f32_to_bf16_u16(dist(rng));
                nd->reset_slot(sl, 0u);
                CHECK_OK(g.s->begin_frame());
                CHECK_OK(nd->encode_ingest(*g.s, sl, taps_buf.view(), Fin, pos0s[sl], 0u));
                uint64_t ev = 0;
                CHECK_OK(g.s->commit(&ev));
                CHECK_OK(g.s->wait_event(ev));
            }

            // Stage distinct random x0 blocks for all 4 slots.
            std::vector<uint16_t> x0_all(size_t(4u) * B * H);
            for (auto& v : x0_all) v = f32_to_bf16_u16(dist(rng));

            // Compute serial exact-BF16 and serial A8+fused references for every slot.
            std::array<std::vector<int32_t>, 4> ref_id, ref_a8_id;
            std::array<std::vector<float>, 4>   ref_pr, ref_a8_pr;
            std::array<std::vector<uint16_t>, 4> ref_hf, ref_a8_hf;
            for (uint32_t sl = 0; sl < 4u; ++sl) {
                auto run_serial = [&](bool ft2, bool a8, std::vector<int32_t>* id, std::vector<float>* pr,
                                      std::vector<uint16_t>* hf) {
                    std::memcpy(nd->x0_scratch().host_ptr, x0_all.data() + size_t(sl) * B * H, size_t(B) * H * 2u);
                    CHECK_OK(g.s->begin_frame());
                    CHECK_OK(nd->encode_block(*g.s, sl, nd->x0_scratch(), pos0s[sl], B, nullptr, nullptr, ft2, a8));
                    uint64_t ev = 0;
                    CHECK_OK(g.s->commit(&ev));
                    CHECK_OK(g.s->wait_event(ev));
                    id->assign(nd->top_ids_host(), nd->top_ids_host() + size_t(out_rows) * 2u);
                    pr->assign(nd->top_probs_host(), nd->top_probs_host() + size_t(out_rows) * 2u);
                    hf->assign(nd->hfinal_host(), nd->hfinal_host() + size_t(B) * H);
                };
                run_serial(false, false, &ref_id[sl], &ref_pr[sl], &ref_hf[sl]);
                run_serial(true,  true,  &ref_a8_id[sl], &ref_a8_pr[sl], &ref_a8_hf[sl]);
            }

            // Test n_slots = 2, 3, 4 across BF16 unfused, BF16 fused_top2, and A8 + fused_top2.
            for (uint32_t ns : {2u, 3u, 4u}) {
                const std::array<uint32_t, 4> sids = {3u, 1u, 0u, 2u}; // non-identity slot order
                std::array<uint32_t, 4> ps{};
                auto* x0p = static_cast<uint16_t*>(nd->x0_scratch().host_ptr);
                for (uint32_t b = 0; b < ns; ++b) {
                    ps[b] = pos0s[sids[b]];
                    std::memcpy(x0p + size_t(b) * B * H, x0_all.data() + size_t(sids[b]) * B * H, size_t(B) * H * 2u);
                }

                // (a) BF16 fused_top2 vs exact serial BF16
                {
                    CHECK_OK(g.s->begin_frame());
                    CHECK_OK(nd->encode_block_batch(*g.s, sids.data(), ps.data(), ns, nd->x0_scratch(), B, true, false));
                    uint64_t ev = 0;
                    CHECK_OK(g.s->commit(&ev));
                    CHECK_OK(g.s->wait_event(ev));
                    float max_dp = 0.0f;
                    bool ids_ok = true;
                    double d2 = 0.0, n2 = 0.0;
                    for (uint32_t b = 0; b < ns; ++b) {
                        const uint32_t sl = sids[b];
                        const int32_t* gid = nd->batch_slot_top_ids_host(b, B);
                        const float*   gpr = nd->batch_slot_top_probs_host(b, B);
                        for (size_t i = 0; i < size_t(out_rows) * 2u; ++i) {
                            if (gid[i] != ref_id[sl][i]) ids_ok = false;
                            max_dp = std::max(max_dp, std::fabs(gpr[i] - ref_pr[sl][i]));
                        }
                        const uint16_t* ghf = nd->hfinal_host() + size_t(b) * B * H;
                        for (size_t i = 0; i < size_t(B) * H; ++i) {
                            const double df = double(bf16_u16_to_f32(ghf[i])) - double(bf16_u16_to_f32(ref_hf[sl][i]));
                            const double rf = double(bf16_u16_to_f32(ref_hf[sl][i]));
                            d2 += df * df; n2 += rf * rf;
                        }
                    }
                    const double rel = n2 > 0.0 ? std::sqrt(d2 / n2) : std::sqrt(d2);
                    CHECK(ids_ok && max_dp <= 1e-4f && rel <= 1e-6);
                }

                // (b) A8 + fused_top2 vs exact serial BF16 & serial A8
                {
                    CHECK_OK(g.s->begin_frame());
                    CHECK_OK(nd->encode_block_batch(*g.s, sids.data(), ps.data(), ns, nd->x0_scratch(), B, true, true));
                    uint64_t ev = 0;
                    CHECK_OK(g.s->commit(&ev));
                    CHECK_OK(g.s->wait_event(ev));
                    double d2_bf = 0.0, n2_bf = 0.0, d2_a8 = 0.0, n2_a8 = 0.0;
                    size_t nonfin = 0;
                    for (uint32_t b = 0; b < ns; ++b) {
                        const uint32_t sl = sids[b];
                        const uint16_t* ghf = nd->hfinal_host() + size_t(b) * B * H;
                        for (size_t i = 0; i < size_t(B) * H; ++i) {
                            const float gf = bf16_u16_to_f32(ghf[i]);
                            if (!std::isfinite(gf)) ++nonfin;
                            const double rf = double(bf16_u16_to_f32(ref_hf[sl][i]));
                            const double af = double(bf16_u16_to_f32(ref_a8_hf[sl][i]));
                            d2_bf += (gf - rf) * (gf - rf); n2_bf += rf * rf;
                            d2_a8 += (gf - af) * (gf - af); n2_a8 += af * af;
                        }
                    }
                    const double rel_bf = n2_bf > 0.0 ? std::sqrt(d2_bf / n2_bf) : 0.0;
                    const double rel_a8 = n2_a8 > 0.0 ? std::sqrt(d2_a8 / n2_a8) : 0.0;
                    CHECK(nonfin == 0u && rel_bf < 8e-2 && rel_a8 < 1e-2);
                }
            }
            std::printf("[r3] nd16 encode_block_batch dyn=%d off=%u: n_slots=2..4 BF16 exact + A8 fused parity PASS\n",
                        int(dyn_conv), cfg.output_row_offset);
        }
    }

    if (do_bench) {
        bench_nd16_35b(g);
    }

    std::printf("test_qwen4_nax_draft16: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}

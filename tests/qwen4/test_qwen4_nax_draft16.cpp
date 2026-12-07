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

void write_synthetic_tiny_nd16_bundle(const std::string& bundle_path, uint32_t layers, uint32_t H, uint32_t nq,
                                      uint32_t nkv, uint32_t hd, uint32_t inter, uint32_t Vs, uint32_t pre_streams,
                                      const std::vector<uint32_t>& tap_layers, uint32_t lut_base,
                                      const std::string& target_sha) {
    const uint32_t fin = (static_cast<uint32_t>(tap_layers.size()) + pre_streams) * H;
    std::mt19937 rng(777u);
    std::vector<BundleTensorSpec> items;

    auto push_bf = [&](const std::string& name, uint32_t len, float base) {
        BundleTensorSpec t{};
        t.name = name; t.dtype = DType::BF16; t.qkind = QuantKind::None; t.shape = {len};
        t.data.resize(size_t(len) * 2u);
        auto* p = reinterpret_cast<uint16_t*>(t.data.data());
        std::uniform_real_distribution<float> d(base - 0.1f, base + 0.1f);
        for (uint32_t i = 0; i < len; ++i) p[i] = f32_to_bf16_u16(d(rng));
        items.push_back(std::move(t));
    };

    auto push_q4 = [&](const std::string& name, uint32_t n, uint32_t k, uint64_t seed) {
        std::vector<float> w(size_t(n) * k);
        std::normal_distribution<float> d(0.0f, 0.05f);
        for (float& v : w) v = d(rng);
        QuantizedMat qm = quantize_wht_i4(w, n, k, seed, 2u, false, true);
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
        ",\"sliding_window\":512,\"rope_theta\":10000000.0,\"rms_eps\":1e-6}}";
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
           << "pk.pack(Path('" << ck_dir.string() << "'), Path('" << tgt_dir.string() << "') / 'target.dynamo', include_mtp=True, metadata_overrides={'im_end_id':275,'served_model_name':'qwen4-tiny','git_sha':'d2test'})\n";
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
    test_torch_to_cpp_nd16_parity(g, repo_root, repo_root / ".worktrees" / "nd16_parity_test");
    test_engine_nax_draft16_and_tap_dump(repo_root, repo_root / ".worktrees" / "nd16_e2e_test");

    if (do_bench) {
        bench_nd16_35b(g);
    }

    std::printf("test_qwen4_nax_draft16: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}

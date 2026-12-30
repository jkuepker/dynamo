// tests/nemochonk/test_nc_wave10.mm — NemoChonk Wave 10 prefill property & GPU oracle tests:
//   CPU: 1. flag latching + `default_prefill_chunk` 4096 / 2048 rollback
//        2. `nc_prefill_chunk_tokens`: caps, busy cap, 16-position grid, spec-on == spec-off cuts
//        3. `nc_gdp_wy_build_chunks`: coverage and grid invariants
//   GPU: 4. Compact-WY GDP prefill vs the serial `nc_gdp_householder_step` (rel_l2 < 2e-3 on O and S),
//           bitwise split invariance on the 16-position grid
//        5. split-plane BN=128 MoE NAX vs Wave 9 interleaved BM=64 NAX (0-bit, 1-pass and 2-pass)
//        6. BF16 128x64 weight reuse vs 64x64 (rel_l2 < 1e-4); fused GDP projections 0-bit vs separate linears

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/model_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace dynamo::nemochonk {
const ModelBackend& backend() noexcept;
}

namespace {

using namespace dynamo;
using namespace dynamo::nemochonk;

#define NC_CHECK(cond, msg)                                                                  \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

using Rng = std::mt19937_64;

uint16_t to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float from_bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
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

// 0xFF fill = NaN in BF16 and F32: any read of unwritten memory shows up in the result.
MetalBuffer poisoned(MetalDevice& dev, uint64_t bytes) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, bytes), 256u, &b).ok(), "alloc");
    std::memset(b.host_ptr, 0xFF, std::max<uint64_t>(256u, bytes));
    return b;
}

template <typename F>
void run(MetalCommandStream& st, F&& encode) {
    NC_CHECK(st.begin_frame().ok(), "begin_frame");
    encode();
    uint64_t ev = 0;
    NC_CHECK(st.commit(&ev).ok(), "commit");
    NC_CHECK(st.wait_event(ev).ok(), "wait_event");
}

double rel_l2(const float* got, const float* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) return std::numeric_limits<double>::infinity();
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double rel_l2_bf16(const void* got, const void* ref, size_t n) {
    std::vector<float> g(n), r(n);
    for (size_t i = 0; i < n; ++i) {
        g[i] = from_bf16(static_cast<const uint16_t*>(got)[i]);
        r[i] = from_bf16(static_cast<const uint16_t*>(ref)[i]);
    }
    return rel_l2(g.data(), r.data(), n);
}

// ---------------------------------------------------------------------------------------------------------
// CPU tests
// ---------------------------------------------------------------------------------------------------------
void test_flags_and_defaults() {
    std::printf("[W10 1] flag latching + default prefill chunk...\n");
    const char* off_names[] = {"DYNAMO_NO_NC_W10_CHUNK4K", "DYNAMO_NO_NC_W10_GDP_WY"};
    const char* opt_names[] = {"DYNAMO_NC_W10_MOE_S2_BN128", "DYNAMO_NC_W10_MOE_S1_BN128", "DYNAMO_NC_W10_BF16_REUSE"};
    const char* no_opt_names[] = {"DYNAMO_NO_NC_W10_MOE_S2_BN128", "DYNAMO_NO_NC_W10_MOE_S1_BN128",
                                  "DYNAMO_NO_NC_W10_BF16_REUSE"};
    for (const char* n : off_names) ::unsetenv(n);
    for (const char* n : opt_names) ::unsetenv(n);
    for (const char* n : no_opt_names) ::unsetenv(n);
    const NcW7Flags base = NcW7Flags::from_env();
    NC_CHECK(base.w10_chunk4k && base.w10_gdp_wy && !base.w10_moe_s2_bn128 && !base.w10_moe_s1_bn128 &&
                 !base.w10_bf16_reuse,
             "Wave 10 CHUNK4K/GDP_WY default ON; pruned S2/S1/BF16_REUSE default OFF");
    for (const char* n : off_names) {
        ::setenv(n, "1", 1);
        NC_CHECK(NcW7Flags::from_env().prefill_bits() != base.prefill_bits(), "each rollback salts prefill_bits");
        ::unsetenv(n);
    }
    for (const char* n : opt_names) {
        ::setenv(n, "1", 1);
        NC_CHECK(NcW7Flags::from_env().prefill_bits() != base.prefill_bits(), "each opt-in salts prefill_bits");
        ::unsetenv(n);
    }

    BundleInfo info{};
    info.family = ModelFamily::NemoChonk;
    ModelDefaults d;
    NC_CHECK(nemochonk::backend().defaults(info, &d).ok(), "defaults");
    NC_CHECK(d.default_prefill_chunk == 4096u && d.default_busy_chunk == 2048u, "4096 idle / 2048 busy");
    ::setenv("DYNAMO_NO_NC_W10_CHUNK4K", "1", 1);
    NC_CHECK(nemochonk::backend().defaults(info, &d).ok(), "defaults");
    NC_CHECK(d.default_prefill_chunk == 2048u, "CHUNK4K rollback restores 2048");
    ::unsetenv("DYNAMO_NO_NC_W10_CHUNK4K");
    std::printf("  -> PASS\n");
}

std::vector<uint32_t> cuts(uint32_t pos, uint32_t len, uint32_t cap, bool mtp, uint32_t busy) {
    std::vector<uint32_t> out;
    bool pending = false;
    while (pos < len) {
        const uint32_t reserve = (mtp && pending) ? 1u : 0u;
        const uint32_t c = nc_prefill_chunk_tokens(pos, len - pos, cap, reserve, busy, true);
        NC_CHECK(c >= 1u && c <= len - pos && c <= cap - reserve, "chunk fits the workspace");
        NC_CHECK(busy == 0u || c <= busy, "chunk honors the busy cap");
        NC_CHECK(pos + c == len || (pos + c) % 16u == 0u, "non-final chunk ends on the 16 grid");
        pos += c;
        pending = true;
        out.push_back(pos);
    }
    return out;
}

void test_chunk_policy(Rng& rng) {
    std::printf("[W10 2] prefill chunk policy...\n");
    NC_CHECK(nc_prefill_chunk_tokens(0u, 4096u, 4096u, 0u, 0u, true) == 4096u, "a 4K prompt is one chunk");
    NC_CHECK(nc_prefill_chunk_tokens(0u, 9000u, 4096u, 0u, 2048u, true) == 2048u, "busy cap");
    NC_CHECK(nc_prefill_chunk_tokens(0u, 9000u, 2048u, 0u, 0u, false) == 2048u, "rollback: plain cap");
    NC_CHECK(nc_prefill_chunk_tokens(2048u, 9000u, 2048u, 1u, 0u, false) == 2047u, "rollback: MTP reserve");
    for (uint32_t trial = 0; trial < 4000u; ++trial) {
        const uint32_t cap  = (trial % 3u == 0u) ? 4096u : (trial % 3u == 1u ? 2048u : 64u + uint32_t(rng() % 512u));
        const uint32_t pos  = (trial % 2u == 0u) ? 0u : uint32_t(rng() % 3000u);
        const uint32_t len  = pos + 1u + uint32_t(rng() % 20000u);
        const uint32_t busy = (trial % 5u == 0u) ? 32u + uint32_t(rng() % 4000u) : 0u;
        // MTP has no pending hidden row on a fresh prompt, so only the reserve differs between the two.
        NC_CHECK(cuts(pos, len, cap, false, busy) == cuts(pos, len, cap, true, busy),
                 "spec on and off cut a prompt at the same positions");
    }
    std::printf("  -> PASS\n");
}

void test_chunk_builder(Rng& rng) {
    std::printf("[W10 3] Compact-WY chunk builder...\n");
    for (uint32_t trial = 0; trial < 2000u; ++trial) {
        const uint32_t ns = 1u + uint32_t(rng() % 16u);
        std::vector<NcGdpWySeqRun> runs(ns);
        uint32_t T = 0u;
        for (uint32_t s = 0; s < ns; ++s) {
            const uint32_t n = 1u + uint32_t(rng() % 300u);
            runs[s] = NcGdpWySeqRun{T, n, uint32_t(rng() % 1000u), int32_t(s), int32_t(s + 20u)};
            T += n;
        }
        std::vector<uint32_t> ch(2u * nc_gdp_wy_max_chunks(T, ns));
        std::vector<int32_t>  sq(4u * ns);
        const uint32_t nc = nc_gdp_wy_build_chunks(runs, ch.data(), sq.data());
        NC_CHECK(nc <= nc_gdp_wy_max_chunks(T, ns), "chunk bound");
        uint32_t next = 0u;
        for (uint32_t s = 0; s < ns; ++s) {
            NC_CHECK(uint32_t(sq[4u * s]) == next && sq[4u * s + 2u] == int32_t(s) &&
                         sq[4u * s + 3u] == int32_t(s + 20u),
                     "sequence quad");
            uint32_t done = 0u;
            for (int32_t c = 0; c < sq[4u * s + 1u]; ++c, ++next) {
                const uint32_t n = ch[2u * next + 1u];
                NC_CHECK(ch[2u * next] == runs[s].row0 + done && n >= 1u && n <= 16u, "contiguous chunk");
                NC_CHECK(c == 0 || (runs[s].pos0 + done) % 16u == 0u, "chunk starts on the absolute grid");
                done += n;
            }
            NC_CHECK(done == runs[s].tokens, "chunks cover the run");
        }
        NC_CHECK(next == nc, "chunk count");
    }
    std::printf("  -> PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// 4. GDP Compact-WY vs serial recurrence
// ---------------------------------------------------------------------------------------------------------
struct GdpData {
    uint32_t              T = 0, nh = 0;
    std::vector<uint16_t> q, k, v, dec, bet;
    std::vector<float>    a_log, dt_bias;
};

struct GdpSeq {
    uint32_t tokens;
    uint32_t pos0;
    bool     has_state;
    bool     in_place;
};

struct GdpResult {
    std::vector<uint16_t> out;
    std::vector<float>    state;  // one record per sequence: the record written by that sequence
};

GdpResult run_gdp(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, const GdpData& d,
                  const std::vector<GdpSeq>& seqs, const std::vector<float>& state_in, bool wy) {
    const uint32_t ns   = uint32_t(seqs.size());
    const uint32_t recf = d.nh * 64u * 128u;
    std::vector<float> state(size_t(recf) * 2u * ns, std::numeric_limits<float>::quiet_NaN());
    std::memcpy(state.data(), state_in.data(), size_t(recf) * ns * sizeof(float));

    std::vector<int32_t> cu(ns + 1u, 0), sin(ns, -1), tok_out(d.T, -1);
    std::vector<NcGdpWySeqRun> runs(ns);
    uint32_t row = 0u;
    for (uint32_t s = 0; s < ns; ++s) {
        const int32_t rin  = seqs[s].has_state ? int32_t(s) : -1;
        const int32_t rout = seqs[s].in_place ? int32_t(s) : int32_t(ns + s);
        cu[s]  = int32_t(row);
        sin[s] = rin;
        runs[s] = NcGdpWySeqRun{row, seqs[s].tokens, seqs[s].pos0, rin, rout};
        row += seqs[s].tokens;
        tok_out[row - 1u] = rout;
    }
    cu[ns] = int32_t(row);
    NC_CHECK(row == d.T, "rows");

    const auto q = upload(dev, d.q), k = upload(dev, d.k), v = upload(dev, d.v);
    const auto dec = upload(dev, d.dec), bet = upload(dev, d.bet);
    const auto al = upload(dev, d.a_log), bias = upload(dev, d.dt_bias);
    const auto sb  = upload(dev, state);
    const auto out = poisoned(dev, uint64_t(d.T) * d.nh * 64u * 2u);

    if (wy) {
        std::vector<uint32_t> ch(2u * nc_gdp_wy_max_chunks(d.T, ns));
        std::vector<int32_t>  sq(4u * ns);
        const uint32_t nc = nc_gdp_wy_build_chunks(runs, ch.data(), sq.data());
        const auto cb = upload(dev, ch);
        const auto qb = upload(dev, sq);
        const auto ws = poisoned(dev, uint64_t(nc) * d.nh * NC_GDP_WY_REC_BYTES);
        run(st, [&] {
            K.gdp_wy_prefill(st, q.view(), k.view(), v.view(), dec.view(), bet.view(), al.view(), bias.view(), sb.view(),
                             recf, cb.view(), qb.view(), ws.view(), out.view(), nc, ns, d.nh, 1e-6f);
        });
    } else {
        const auto cub = upload(dev, cu), sib = upload(dev, sin), tob = upload(dev, tok_out);
        run(st, [&] {
            K.gdp_householder_step(st, q.view(), k.view(), v.view(), dec.view(), bet.view(), al.view(), bias.view(),
                                   sb.view(), recf, cub.view(), sib.view(), tob.view(), out.view(), d.T, ns, d.nh, 3u,
                                   1e-6f);
        });
    }

    GdpResult r;
    r.out.resize(size_t(d.T) * d.nh * 64u);
    std::memcpy(r.out.data(), out.host_ptr, r.out.size() * 2u);
    r.state.resize(size_t(recf) * ns);
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t rout = seqs[s].in_place ? s : ns + s;
        std::memcpy(r.state.data() + size_t(recf) * s,
                    static_cast<const float*>(sb.host_ptr) + size_t(recf) * rout, size_t(recf) * sizeof(float));
    }
    return r;
}

GdpData make_gdp(Rng& rng, uint32_t T, uint32_t nh) {
    GdpData d;
    d.T  = T;
    d.nh = nh;
    d.q       = rand_bf16(rng, size_t(T) * nh * 128u, 1.0f);
    d.k       = rand_bf16(rng, size_t(T) * nh * 3u * 128u, 1.0f);
    d.v       = rand_bf16(rng, size_t(T) * nh * 3u * 64u, 1.0f);
    d.dec     = rand_bf16(rng, size_t(T) * nh, 2.0f);
    d.bet     = rand_bf16(rng, size_t(T) * nh * 3u, 3.0f);
    d.a_log   = rand_f32(rng, nh, -4.0f, 0.0f);
    d.dt_bias = rand_f32(rng, nh, -4.0f, 1.0f);
    return d;
}

void test_gdp_wy(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W10 4] Compact-WY GDP prefill vs serial Householder recurrence...\n");
    const std::vector<std::vector<GdpSeq>> cases = {
        {{32u, 0u, false, false}},
        {{33u, 5u, true, false}},
        {{100u, 0u, true, true}},
        {{257u, 250u, true, false}},
        {{40u, 0u, false, false}, {1u, 31u, true, true}, {7u, 13u, true, false}, {64u, 16u, true, true}},
    };
    double worst_o = 0.0, worst_s = 0.0;
    for (const uint32_t nh : {1u, 24u}) {
        for (const auto& seqs : cases) {
            uint32_t T = 0u;
            for (const auto& s : seqs) T += s.tokens;
            const GdpData d = make_gdp(rng, T, nh);
            const auto s0 = rand_f32(rng, size_t(nh) * 64u * 128u * seqs.size(), -0.5f, 0.5f);
            const GdpResult ref = run_gdp(dev, st, K, d, seqs, s0, false);
            const GdpResult got = run_gdp(dev, st, K, d, seqs, s0, true);
            const double eo = rel_l2_bf16(got.out.data(), ref.out.data(), ref.out.size());
            const double es = rel_l2(got.state.data(), ref.state.data(), ref.state.size());
            worst_o = std::max(worst_o, eo);
            worst_s = std::max(worst_s, es);
            std::printf("     nh=%2u seqs=%zu T=%3u: rel_l2 O=%.3e S=%.3e\n", nh, seqs.size(), T, eo, es);
            NC_CHECK(eo < 2e-3, "WY output vs serial");
            NC_CHECK(es < 2e-3, "WY final state vs serial");
        }
    }

    // Split invariance: cutting a run on the 16-position grid changes no bit.
    const uint32_t nh = 3u, T = 96u, cut = 48u;
    const GdpData d = make_gdp(rng, T, nh);
    auto slice = [&](uint32_t a, uint32_t b) {
        GdpData s = d;
        s.T = b - a;
        auto take = [&](std::vector<uint16_t>& v) {
            const size_t per = v.size() / T;
            v = std::vector<uint16_t>(v.begin() + std::ptrdiff_t(a * per), v.begin() + std::ptrdiff_t(b * per));
        };
        take(s.q);
        take(s.k);
        take(s.v);
        take(s.dec);
        take(s.bet);
        return s;
    };
    const auto zero = std::vector<float>(size_t(nh) * 64u * 128u, 0.0f);
    const GdpResult whole = run_gdp(dev, st, K, d, {{T, 0u, false, false}}, zero, true);
    const GdpResult head  = run_gdp(dev, st, K, slice(0u, cut), {{cut, 0u, false, false}}, zero, true);
    const GdpResult tail  = run_gdp(dev, st, K, slice(cut, T), {{T - cut, cut, true, false}}, head.state, true);
    const size_t row = size_t(nh) * 64u;
    NC_CHECK(std::memcmp(whole.out.data(), head.out.data(), cut * row * 2u) == 0, "split: head rows 0-bit");
    NC_CHECK(std::memcmp(whole.out.data() + cut * row, tail.out.data(), (T - cut) * row * 2u) == 0,
             "split: tail rows 0-bit");
    NC_CHECK(std::memcmp(whole.state.data(), tail.state.data(), whole.state.size() * sizeof(float)) == 0,
             "split: final state 0-bit");
    std::printf("  -> PASS (worst rel_l2 O=%.3e S=%.3e; grid split 0-bit)\n", worst_o, worst_s);
}

// ---------------------------------------------------------------------------------------------------------
// 5. Split-plane BN=128 MoE vs Wave 9 interleaved
// ---------------------------------------------------------------------------------------------------------
void test_moe_split(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W10 5] split-plane BN=128 MoE NAX vs Wave 9 BM=64 (0-bit)...\n");
    const uint32_t E = 32, topk = 4, latent = 256, inter = 256;
    std::uniform_int_distribution<int> byte_dist(0, 255), scale_dist(120, 128);
    std::vector<uint8_t> w1b(size_t(E) * inter * latent / 2), w1s(size_t(E) * inter * latent / 32);
    std::vector<uint8_t> w2b(size_t(E) * latent * inter / 2), w2s(size_t(E) * latent * inter / 32);
    for (auto* v : {&w1b, &w2b}) for (auto& e : *v) e = uint8_t(byte_dist(rng));
    for (auto* v : {&w1s, &w2s}) for (auto& e : *v) e = uint8_t(scale_dist(rng));
    // Expert 0 has all-zero activations (hi and lo skipped); expert 1 zeros only its first 64 channels.
    std::fill_n(w1s.begin(), size_t(inter) * (latent / 32), uint8_t(0));
    std::fill_n(w1s.begin() + size_t(inter) * (latent / 32), size_t(64) * (latent / 32), uint8_t(0));

    const auto b1 = upload(dev, w1b), s1 = upload(dev, w1s), b2 = upload(dev, w2b), s2 = upload(dev, w2s);
    const Mxfp4ExpertWeight W1{b1.view(), s1.view(), E, inter, latent};
    const Mxfp4ExpertWeight W2{b2.view(), s2.view(), E, latent, inter};

    for (const uint32_t T : {16u, 65u, 257u, 1024u}) {
        const auto x = upload(dev, rand_bf16(rng, size_t(T) * latent, 0.5f));
        std::vector<int32_t> ids(size_t(T) * topk);
        std::vector<float>   tw = rand_f32(rng, ids.size(), 0.05f, 1.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<int32_t> pool((t % 5u != 0u) ? (topk + 2u) : E);
            for (size_t i = 0; i < pool.size(); ++i) pool[i] = int32_t(i);
            std::shuffle(pool.begin(), pool.end(), rng);
            std::copy_n(pool.begin(), topk, ids.begin() + std::ptrdiff_t(size_t(t) * topk));
        }
        const auto bi = upload(dev, ids), bw = upload(dev, tw);
        const uint64_t bytes = uint64_t(T) * latent * 2u;

        for (const bool single : {false, true}) {
            auto forward = [&](bool split, bool s1_wide, uint32_t win, bool indirect) {
                K.set_w10_moe_s2_bn128(split);
                K.set_w10_moe_s1_bn128(s1_wide);
                auto out = poisoned(dev, bytes);
                const auto ws = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, win, NC_MOE_NAX_TILE_M));
                run(st, [&] {
                    K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws.view(), out.view(), T, topk,
                                        16.0f, false, true, -1, win, indirect, nullptr, single);
                });
                return out;
            };
            const auto ref = forward(false, false, 0u, false);
            NC_CHECK(std::isfinite(rel_l2_bf16(ref.host_ptr, ref.host_ptr, size_t(T) * latent)), "finite reference");
            for (const bool s1_wide : {false, true}) {
                for (const uint32_t win : {0u, 3u}) {
                    for (const bool indirect : {false, true}) {
                        if (win == 0u && indirect) continue;
                        const auto got = forward(true, s1_wide, win, indirect);
                        NC_CHECK(std::memcmp(got.host_ptr, ref.host_ptr, bytes) == 0,
                                 "split-plane BN=128 MoE == Wave 9 MoE, bit for bit");
                    }
                }
            }
        }
    }
    K.set_w10_moe_s2_bn128(true);
    K.set_w10_moe_s1_bn128(true);
    std::printf("  -> PASS (1-pass and 2-pass, S1 BN 64/128, windows, indirect)\n");
}

// ---------------------------------------------------------------------------------------------------------
// 6. BF16 128x64 weight reuse
// ---------------------------------------------------------------------------------------------------------
void test_bf16_reuse(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[W10 6] BF16 128x64 weight reuse vs 64x64...\n");
    double worst = 0.0;
    for (const uint32_t rows : {128u, 161u, 300u, 1024u}) {
        for (const auto& [n, k] : std::array<std::array<uint32_t, 2>, 3>{{{24u, 64u}, {200u, 256u}, {64u, 3072u}}}) {
            const uint32_t xs = k + 8u;  // strided input
            const auto x = upload(dev, rand_bf16(rng, size_t(rows) * xs, 1.0f));
            const auto w = upload(dev, rand_bf16(rng, size_t(n) * k, 0.1f));
            for (const bool f32 : {false, true}) {
                const uint64_t bytes = uint64_t(rows) * n * (f32 ? 4u : 2u);
                auto linear = [&](bool reuse) {
                    K.set_w10_bf16_reuse(reuse);
                    auto y = poisoned(dev, bytes);
                    run(st, [&] { K.bf16_linear(st, x.view(), w.view(), y.view(), rows, n, k, f32, false, true, xs); });
                    return y;
                };
                const auto ref = linear(false);
                const auto got = linear(true);
                const size_t cnt = size_t(rows) * n;
                const double e = f32 ? rel_l2(static_cast<const float*>(got.host_ptr),
                                              static_cast<const float*>(ref.host_ptr), cnt)
                                     : rel_l2_bf16(got.host_ptr, ref.host_ptr, cnt);
                worst = std::max(worst, e);
                NC_CHECK(e < 1e-4 || (!f32 && e < 2e-3), "reuse vs 64x64");
            }
        }
    }

    // Fused GDP projections take the same tiles as `bf16_linear`, so they stay 0-bit with reuse on.
    K.set_w10_bf16_reuse(true);
    const uint32_t rows = 300u, k = 256u;
    const std::array<uint32_t, 6> n = {64u, 192u, 96u, 80u, 24u, 72u};
    const auto x = upload(dev, rand_bf16(rng, size_t(rows) * k, 1.0f));
    std::array<MetalBuffer, 6> wb, sep;
    for (size_t i = 0; i < 6u; ++i) {
        wb[i]  = upload(dev, rand_bf16(rng, size_t(n[i]) * k, 0.1f));
        sep[i] = poisoned(dev, uint64_t(rows) * n[i] * 2u);
    }
    const uint32_t ns = n[0] + n[1] + n[2];
    const auto qkv = poisoned(dev, uint64_t(rows) * ns * 2u);
    const auto g = poisoned(dev, uint64_t(rows) * n[3] * 2u);
    const auto de = poisoned(dev, uint64_t(rows) * n[4] * 2u);
    const auto be = poisoned(dev, uint64_t(rows) * n[5] * 2u);
    const NcGdpProjParams p{rows, k, n[0], n[1], n[2], n[3], n[4], n[5]};
    run(st, [&] {
        for (size_t i = 0; i < 6u; ++i) {
            K.bf16_linear(st, x.view(), wb[i].view(), sep[i].view(), rows, n[i], k, false, false);
        }
        K.gdp_proj_fused(st, x.view(),
                         {wb[0].view(), wb[1].view(), wb[2].view(), wb[3].view(), wb[4].view(), wb[5].view()},
                         qkv.view(), g.view(), de.view(), be.view(), p);
    });
    const auto* q = static_cast<const uint16_t*>(qkv.host_ptr);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t at = 0u;
        for (size_t i = 0; i < 3u; ++i) {
            NC_CHECK(std::memcmp(q + size_t(r) * ns + at,
                                 static_cast<const uint16_t*>(sep[i].host_ptr) + size_t(r) * n[i], n[i] * 2u) == 0,
                     "fused q | k | v 0-bit");
            at += n[i];
        }
    }
    NC_CHECK(std::memcmp(g.host_ptr, sep[3].host_ptr, size_t(rows) * n[3] * 2u) == 0, "fused gate 0-bit");
    NC_CHECK(std::memcmp(de.host_ptr, sep[4].host_ptr, size_t(rows) * n[4] * 2u) == 0, "fused decay 0-bit");
    NC_CHECK(std::memcmp(be.host_ptr, sep[5].host_ptr, size_t(rows) * n[5] * 2u) == 0, "fused beta 0-bit");
    std::printf("  -> PASS (worst rel_l2=%.3e)\n", worst);
}

} // namespace

int main() {
    std::printf("=== NemoChonk Wave 10 prefill suite ===\n");
    Rng rng(20261230);
    test_flags_and_defaults();
    test_chunk_policy(rng);
    test_chunk_builder(rng);

    std::unique_ptr<MetalDevice> dev;
    const Status dst = MetalDevice::create(&dev);
    if (!dst.ok()) {
        std::printf("SKIP: no Metal 4 device (%s)\n", dst.message.c_str());
        return 77;
    }
    if (!dev->caps().supports_nax) {
        std::printf("SKIP: device %s has no GPU Neural Accelerators (NAX requires Apple M5+)\n",
                    dev->caps().name.c_str());
        return 77;
    }
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");
    NcKernels    K;
    EngineConfig cfg{};
    NC_CHECK(K.init(*dev, cfg).ok(), "NcKernels::init");

    test_gdp_wy(*dev, *st, K, rng);
    test_moe_split(*dev, *st, K, rng);
    test_bf16_reuse(*dev, *st, K, rng);
    std::printf("=== NEMOCHONK WAVE 10 SUITE PASSED ===\n");
    return 0;
}

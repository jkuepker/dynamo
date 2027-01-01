// tests/nemochonk/test_nc_wave7.mm — Wave 7 GPU oracle tests: windowed / indirect NAX MoE, fused GDP input
// projections, NAX DSA prefill (indexer scores, dense and sparse attention), factor-tape replay, INT4 draft head.

#include "../../src/models/nemochonk/kernels/nc_kernels.hpp"
#include "dynamo/metal_ctx.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <vector>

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

double from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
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

template <typename T>
MetalBuffer upload(MetalDevice& dev, const std::vector<T>& v) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, v.size() * sizeof(T)), 128u, &b).ok(), "alloc");
    if (!v.empty()) std::memcpy(b.host_ptr, v.data(), v.size() * sizeof(T));
    return b;
}

// Output buffers start as NaN bits so an unwritten element cannot pass a comparison by accident.
MetalBuffer poisoned(MetalDevice& dev, uint64_t bytes) {
    MetalBuffer b;
    NC_CHECK(dev.alloc_shared(std::max<uint64_t>(256u, bytes), 256u, &b).ok(), "alloc");
    std::memset(b.host_ptr, 0xFF, bytes);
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

double rel_l2(const uint16_t* got, const uint16_t* ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = from_bf16(got[i]), r = from_bf16(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) return INFINITY;
        num += (g - r) * (g - r);
        den += r * r;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// 1024-row bucketing with a bounded window must match 256-row unbounded bucketing bit for bit.
void test_moe_window(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W7 1] MoE: 1024-row windowed / indirect vs 256-row grouped NAX...\n");
    const uint32_t E = 64, topk = 8, latent = 64, inter = 128, Tmax = 1024;
    std::uniform_int_distribution<int> byte(0, 255), scale(120, 128);
    std::vector<uint8_t> w1b(size_t(E) * inter * latent / 2), w1s(size_t(E) * inter * latent / 32);
    std::vector<uint8_t> w2b(size_t(E) * latent * inter / 2), w2s(size_t(E) * latent * inter / 32);
    for (auto* v : {&w1b, &w2b}) for (auto& e : *v) e = uint8_t(byte(rng));
    for (auto* v : {&w1s, &w2s}) for (auto& e : *v) e = uint8_t(scale(rng));
    const auto b1 = upload(dev, w1b), s1 = upload(dev, w1s), b2 = upload(dev, w2b), s2 = upload(dev, w2s);
    const Mxfp4ExpertWeight W1{b1.view(), s1.view(), E, inter, latent};
    const Mxfp4ExpertWeight W2{b2.view(), s2.view(), E, latent, inter};
    const auto x = upload(dev, rand_bf16(rng, size_t(Tmax) * latent, 0.5f));

    double one_pass_err = 0.0;
    // skew 0: uniform experts; skew 1: most pairs on a few experts, some experts empty.
    for (int skew = 0; skew < 2; ++skew) {
        std::vector<int32_t> ids(size_t(Tmax) * topk);
        std::vector<float>   w(ids.size());
        std::uniform_real_distribution<float> wd(0.0f, 1.0f);
        for (uint32_t t = 0; t < Tmax; ++t) {
            const uint32_t span = (skew != 0 && t % 16u != 0u) ? topk + 2u : E - 3u;
            std::vector<int32_t> pool(span);
            for (uint32_t i = 0; i < span; ++i) pool[i] = int32_t(i);
            std::shuffle(pool.begin(), pool.end(), rng);
            for (uint32_t k = 0; k < topk; ++k) {
                ids[size_t(t) * topk + k] = pool[k];
                w[size_t(t) * topk + k]   = wd(rng);
            }
        }
        const auto bi = upload(dev, ids), bw = upload(dev, w);
        for (uint32_t T : {16u, 257u, 300u, 1024u}) {
            const uint64_t row = uint64_t(latent) * 2u;
            const auto ref = poisoned(dev, T * row);
            const auto wsr = poisoned(dev, nc_moe_workspace_bytes(256u, topk, inter, latent, E));
            run(st, [&] {
                for (uint32_t r = 0; r < T; r += 256u) {
                    // Keep every reference chunk on the NAX path: fold a short tail into one legacy call below.
                    const uint32_t rn = std::min(256u, T - r);
                    const uint32_t r0 = rn < 16u ? T - 16u : r;
                    const uint32_t n  = T - r0 < 256u ? T - r0 : 256u;
                    K.mxfp4_moe_forward(st, x.view(r0 * row, n * row), W1, W2, bi.view(uint64_t(r0) * topk * 4u),
                                        bw.view(uint64_t(r0) * topk * 4u), wsr.view(), ref.view(r0 * row, n * row), n,
                                        topk, 16.0f, false);
                    st.stage_barrier();
                }
            });
            for (uint32_t win : {1u, 5u, 128u}) {
                for (bool indirect : {false, true}) {
                    const auto got = poisoned(dev, T * row);
                    const auto ws  = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, win));
                    run(st, [&] {
                        K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws.view(), got.view(), T, topk,
                                            16.0f, false, true, -1, win, indirect);
                    });
                    NC_CHECK(std::memcmp(got.host_ptr, ref.host_ptr, T * row) == 0, "windowed MoE == grouped MoE");
                }
            }
            // Single-pass stage 2 rounds `inter` to BF16, so it is close to the reference but not bit-equal.
            const auto one = poisoned(dev, T * row);
            const auto ws1 = poisoned(dev, nc_moe_workspace_bytes(T, topk, inter, latent, E, 5u));
            run(st, [&] {
                K.mxfp4_moe_forward(st, x.view(), W1, W2, bi.view(), bw.view(), ws1.view(), one.view(), T, topk,
                                    16.0f, false, true, -1, 5u, true, nullptr, /*s2_single_pass=*/true);
            });
            one_pass_err = std::max(one_pass_err, rel_l2(static_cast<const uint16_t*>(one.host_ptr),
                                                         static_cast<const uint16_t*>(ref.host_ptr),
                                                         size_t(T) * latent));
        }
    }
    NC_CHECK(one_pass_err < 1e-2, "single-pass stage 2 vs hi + lo split");
    const uint32_t tiles = nc_moe_window_tiles(kNcMoeInterWindowBytes, kCanonExpertHidden);
    NC_CHECK(uint64_t(tiles) * 32u * kCanonExpertHidden * 4u <= (64ull << 20), "canonical window fits 64 MiB");
    std::printf("  -> PASS (0-bit; canonical window = %u tiles; single-pass stage 2 rel_l2=%.3e)\n", tiles, one_pass_err);
}

void test_gdp_fused(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W7 2] Fused GDP projections vs six separate GEMMs + pack...\n");
    const uint32_t D = 256;
    const std::array<uint32_t, 6> n = {384u, 1152u, 200u, 192u, 24u, 72u};
    std::array<MetalBuffer, 6> w;
    std::array<BufferView, 6>  wv;
    for (size_t i = 0; i < 6; ++i) {
        w[i]  = upload(dev, rand_bf16(rng, size_t(n[i]) * D, 0.2f));
        wv[i] = w[i].view();
    }
    const uint32_t C = n[0] + n[1] + n[2];
    for (uint32_t T : {5u, 16u, 31u, 32u, 100u, 256u}) {
        const auto x = upload(dev, rand_bf16(rng, size_t(T) * D, 1.0f));
        std::array<MetalBuffer, 6> sep;
        for (size_t i = 0; i < 6; ++i) sep[i] = poisoned(dev, uint64_t(T) * n[i] * 2u);
        const auto ref = poisoned(dev, uint64_t(T) * C * 2u), got = poisoned(dev, uint64_t(T) * C * 2u);
        const auto g = poisoned(dev, uint64_t(T) * n[3] * 2u), d = poisoned(dev, uint64_t(T) * n[4] * 2u);
        const auto b = poisoned(dev, uint64_t(T) * n[5] * 2u);
        run(st, [&] {
            for (size_t i = 0; i < 6; ++i) K.bf16_linear(st, x.view(), wv[i], sep[i].view(), T, n[i], D, false, false);
            st.stage_barrier();
            K.pack_qkv_bf16(st, sep[0].view(), sep[1].view(), sep[2].view(), ref.view(), T, n[0], n[1], n[2]);
            K.gdp_proj_fused(st, x.view(), wv, got.view(), g.view(), d.view(), b.view(),
                             NcGdpProjParams{T, D, n[0], n[1], n[2], n[3], n[4], n[5]});
        });
        NC_CHECK(std::memcmp(got.host_ptr, ref.host_ptr, size_t(T) * C * 2u) == 0, "fused q|k|v");
        NC_CHECK(std::memcmp(g.host_ptr, sep[3].host_ptr, size_t(T) * n[3] * 2u) == 0, "fused gate");
        NC_CHECK(std::memcmp(d.host_ptr, sep[4].host_ptr, size_t(T) * n[4] * 2u) == 0, "fused decay");
        NC_CHECK(std::memcmp(b.host_ptr, sep[5].host_ptr, size_t(T) * n[5] * 2u) == 0, "fused beta");
    }
    std::printf("  -> PASS (0-bit, T = 5..256)\n");
}

// The SIMT kernels are the reference (they have their own FP64 oracle in test_nc_kernels).
void test_dsa_nax(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W7 3] NAX DSA prefill vs SIMT indexer + MQA...\n");
    const uint32_t PT = 64, slots = 2, max_pages = 8, pages = 16, IH = 4, IHD = 128, topk = 96;
    double worst_dense = 0.0, worst_sparse = 0.0, worst_overlap = 1.0;
    for (uint32_t hd : {128u, 256u}) {
        for (uint32_t nq : {4u, 16u}) {
            for (uint32_t pos0 : {0u, 37u, 200u}) {
                const uint32_t T = 150, L = pos0 + T, slot = 1;
                std::vector<int32_t> pt(size_t(slots) * max_pages);
                for (uint32_t i = 0; i < pt.size(); ++i) pt[i] = int32_t((i * 5u + 3u) % pages);
                // Every slot past the last written position holds NaN: reading one poisons the output.
                std::vector<uint16_t> ks(size_t(pages) * PT * hd, 0xFFFFu), vs(ks), is(size_t(pages) * PT * IHD, 0xFFFFu);
                const auto k = rand_bf16(rng, size_t(L) * hd, 1.0f), v = rand_bf16(rng, size_t(L) * hd, 1.0f);
                const auto ik = rand_bf16(rng, size_t(L) * IHD, 1.0f);
                for (uint32_t j = 0; j < L; ++j) {
                    const size_t r = size_t(pt[slot * max_pages + j / PT]) * PT + j % PT;
                    std::copy_n(&k[size_t(j) * hd], hd, &ks[r * hd]);
                    std::copy_n(&v[size_t(j) * hd], hd, &vs[r * hd]);
                    std::copy_n(&ik[size_t(j) * IHD], IHD, &is[r * IHD]);
                }
                std::vector<int32_t> ts(T, int32_t(slot)), tp(T);
                for (uint32_t t = 0; t < T; ++t) tp[t] = int32_t(pos0 + t);
                const auto bk = upload(dev, ks), bv = upload(dev, vs), bi = upload(dev, is), bp = upload(dev, pt);
                const auto bs = upload(dev, ts), bt = upload(dev, tp);
                const auto q  = upload(dev, rand_bf16(rng, size_t(T) * nq * hd, 1.0f));
                const auto qi = upload(dev, rand_bf16(rng, size_t(T) * IH * IHD, 1.0f));
                const auto wi = upload(dev, rand_bf16(rng, size_t(T) * IH, 1.0f));
                const float as = 1.0f / std::sqrt(float(hd)), ws = 1.0f / std::sqrt(float(IH * IHD));
                const uint32_t stride = (L + 63u) & ~63u;
                const uint64_t obytes = uint64_t(T) * nq * hd * 2u, tbytes = uint64_t(T) * topk * 4u;
                const auto sc = poisoned(dev, uint64_t(T) * stride * 4u), sc2 = poisoned(dev, uint64_t(T) * stride * 4u);
                const auto tk = poisoned(dev, tbytes), tk2 = poisoned(dev, tbytes);
                const auto dr = poisoned(dev, obytes), dn = poisoned(dev, obytes);
                const auto sr = poisoned(dev, obytes), sn = poisoned(dev, obytes);
                run(st, [&] {
                    K.dsa_indexer_topk(st, qi.view(), wi.view(), bi.view(), bp.view(), bs.view(), bt.view(), sc.view(),
                                       stride, tk.view(), T, max_pages, PT, IH, IHD, topk, ws, pages, slots);
                    K.dsa_indexer_topk_nax(st, qi.view(), wi.view(), bi.view(), bp.view(), bs.view(), bt.view(),
                                           sc2.view(), stride, tk2.view(), T, max_pages, PT, IH, IHD, topk, ws, pages,
                                           slots, slot, pos0);
                    st.stage_barrier();
                    K.dsa_sparse_mqa(st, q.view(), bk.view(), bv.view(), bp.view(), bs.view(), bt.view(), BufferView{},
                                     dr.view(), T, max_pages, PT, nq, hd, topk, as, pages, slots);
                    K.mqa_prefill_nax(st, q.view(), bk.view(), bv.view(), bp.view(), BufferView{}, dn.view(), T,
                                      max_pages, PT, nq, hd, topk, as, pages, slots, slot, pos0);
                    // Both sparse kernels read the SIMT selection, so this isolates the attention math.
                    K.dsa_sparse_mqa(st, q.view(), bk.view(), bv.view(), bp.view(), bs.view(), bt.view(), tk.view(),
                                     sr.view(), T, max_pages, PT, nq, hd, topk, as, pages, slots);
                    K.mqa_prefill_nax(st, q.view(), bk.view(), bv.view(), bp.view(), tk.view(), sn.view(), T, max_pages,
                                      PT, nq, hd, topk, as, pages, slots, slot, pos0);
                });
                const size_t row = size_t(nq) * hd;
                const auto*  a = static_cast<const uint16_t*>(dr.host_ptr);
                const auto*  b = static_cast<const uint16_t*>(dn.host_ptr);
                worst_dense = std::max(worst_dense, rel_l2(b, a, T * row));
                const uint32_t f = pos0 >= topk ? 0u : topk - pos0;  // rows below topk are dense in the engine
                worst_sparse = std::max(worst_sparse, rel_l2(static_cast<const uint16_t*>(sn.host_ptr) + f * row,
                                                             static_cast<const uint16_t*>(sr.host_ptr) + f * row,
                                                             (T - f) * row));
                const auto* i0 = static_cast<const int32_t*>(tk.host_ptr);
                const auto* i1 = static_cast<const int32_t*>(tk2.host_ptr);
                size_t common = 0;
                for (uint32_t t = f; t < T; ++t) {
                    const int32_t* r1 = i1 + size_t(t) * topk;
                    for (uint32_t e = 0; e < topk; ++e) {
                        NC_CHECK(r1[e] >= 0 && r1[e] <= tp[t] && (e == 0u || r1[e] > r1[e - 1u]),
                                 "NAX top-K ids are causal, unique and ascending");
                    }
                    std::vector<int32_t> both;
                    std::set_intersection(i0 + size_t(t) * topk, i0 + size_t(t + 1u) * topk, r1, r1 + topk,
                                          std::back_inserter(both));
                    common += both.size();
                }
                worst_overlap = std::min(worst_overlap, double(common) / (double(T - f) * topk));
            }
        }
    }
    std::printf("  dense rel_l2=%.3e sparse rel_l2=%.3e topk overlap=%.5f\n", worst_dense, worst_sparse, worst_overlap);
    NC_CHECK(worst_dense < 5e-3, "dense NAX attention parity");
    NC_CHECK(worst_sparse < 5e-3, "sparse NAX attention parity");
    NC_CHECK(worst_overlap > 0.999, "indexer selection parity");
    std::printf("  -> PASS\n");
}

// Verify on the tape kernel, then replay `acc - 1` rows in front of the next token: state and outputs must be
// bit-identical to committing the accepted rows one at a time.
void test_factor_tape(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W7 4] Factor-tape commit-by-replay vs one-row steps...\n");
    const uint32_t nh = 4, hr = 3, dk = kGdpDk, dv = kGdpDv, seqs = 3, R = 4, stride = nh * dk * dv;
    const uint32_t tape_stride = (nh * hr * (dk + dv + 1u) + nh + 63u) & ~63u;
    const uint32_t N = seqs * (R + 1u);  // rows per sequence: R verified, then one follow-up
    const auto q = rand_bf16(rng, size_t(N) * nh * dk, 1.0f), k = rand_bf16(rng, size_t(N) * nh * hr * dk, 1.0f);
    const auto v = rand_bf16(rng, size_t(N) * nh * hr * dv, 1.0f), dec = rand_bf16(rng, size_t(N) * nh, 1.0f);
    const auto bet = rand_bf16(rng, size_t(N) * nh * hr, 1.0f);
    std::vector<float> al(nh), db(nh), init(size_t(seqs) * stride);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto* a : {&al, &db, &init}) for (float& e : *a) e = u(rng);
    const auto bal = upload(dev, al), bdb = upload(dev, db);

    // Uploads rows `rows` (global row ids) and runs one step.
    struct In { MetalBuffer q, k, v, dec, bet; };
    auto gather = [&](const std::vector<uint32_t>& rows) {
        auto g = [&](const std::vector<uint16_t>& src) {
            const size_t w = src.size() / N;
            std::vector<uint16_t> o;
            for (uint32_t r : rows) o.insert(o.end(), src.begin() + std::ptrdiff_t(r * w), src.begin() + std::ptrdiff_t((r + 1u) * w));
            return upload(dev, o);
        };
        return In{g(q), g(k), g(v), g(dec), g(bet)};
    };
    const size_t orow = size_t(nh) * dv * 2u;

    for (uint32_t trial = 0; trial < 4u; ++trial) {
        // A different accepted count per sequence, covering 1..4.
        std::vector<uint32_t> acc(seqs);
        for (uint32_t s = 0; s < seqs; ++s) acc[s] = 1u + (trial + s) % R;

        const auto ref_state = upload(dev, init), got_state = upload(dev, init);
        std::vector<std::vector<uint8_t>> ref_out(N);
        for (uint32_t s = 0; s < seqs; ++s) {
            const auto cu = upload(dev, std::vector<int32_t>{0, 1}), rec = upload(dev, std::vector<int32_t>{int32_t(s)});
            for (uint32_t j = 0; j <= acc[s]; ++j) {
                const uint32_t row = s * (R + 1u) + (j < acc[s] ? j : R);
                const In   in = gather({row});
                const auto o  = poisoned(dev, orow);
                run(st, [&] {
                    K.gdp_householder_step(st, in.q.view(), in.k.view(), in.v.view(), in.dec.view(), in.bet.view(),
                                           bal.view(), bdb.view(), ref_state.view(), stride, cu.view(), rec.view(),
                                           rec.view(), o.view(), 1u, 1u, nh, hr, 1e-6f);
                });
                const auto* b = static_cast<const uint8_t*>(o.host_ptr);
                ref_out[row].assign(b, b + orow);
            }
        }

        const auto tape = poisoned(dev, uint64_t(seqs) * R * tape_stride * 2u);
        auto step = [&](const std::vector<uint32_t>& rows, const std::vector<int32_t>& cu, const std::vector<int32_t>& out,
                        const std::vector<int32_t>& tape_rows, const std::vector<int32_t>& replay) {
            const In   in  = gather(rows);
            const auto bcu = upload(dev, cu), bo = upload(dev, out), bt = upload(dev, tape_rows), br = upload(dev, replay);
            const auto rec = upload(dev, std::vector<int32_t>{0, 1, 2});
            const auto o   = poisoned(dev, rows.size() * orow);
            const uint32_t T = uint32_t(rows.size());
            run(st, [&] {
                K.gdp_householder_step_tape(st, in.q.view(), in.k.view(), in.v.view(), in.dec.view(), in.bet.view(),
                                            bal.view(), bdb.view(), got_state.view(), stride, bcu.view(), rec.view(),
                                            bo.view(), o.view(), tape.view(), br.view(), tape_stride, T, seqs, nh, hr,
                                            1e-6f);
                K.gdp_tape_write(st, in.k.view(), in.v.view(), in.dec.view(), in.bet.view(), tape.view(), bt.view(),
                                 tape_stride, T, nh, hr);
            });
            return o;
        };
        std::vector<uint32_t> rows;
        std::vector<int32_t>  out, tr, rep;
        for (uint32_t s = 0; s < seqs; ++s) {
            for (uint32_t j = 0; j < R; ++j) {
                rows.push_back(s * (R + 1u) + j);
                out.push_back(j == 0u ? int32_t(s) : -1);
                tr.push_back(j == 0u ? -1 : int32_t(s * R + j - 1u));
            }
            rep.insert(rep.end(), {int32_t(s * R), int32_t(acc[s]) - 1});
        }
        const auto ver = step(rows, {0, 4, 8, 12}, out, tr, std::vector<int32_t>(seqs * 2u, 0));
        const auto fol = step({R, 2u * R + 1u, 3u * R + 2u}, {0, 1, 2, 3}, {0, 1, 2}, {-1, -1, -1}, rep);
        for (uint32_t s = 0; s < seqs; ++s) {
            for (uint32_t j = 0; j < acc[s]; ++j) {
                NC_CHECK(std::memcmp(static_cast<const uint8_t*>(ver.host_ptr) + (s * R + j) * orow,
                                     ref_out[s * (R + 1u) + j].data(), orow) == 0, "verify row output");
            }
            NC_CHECK(std::memcmp(static_cast<const uint8_t*>(fol.host_ptr) + s * orow,
                                 ref_out[s * (R + 1u) + R].data(), orow) == 0, "output after replay");
        }
        NC_CHECK(std::memcmp(got_state.host_ptr, ref_state.host_ptr, size_t(seqs) * stride * 4u) == 0,
                 "F32 state after replay");
    }
    std::printf("  -> PASS (0-bit, accepted = 1..4)\n");
}

void test_draft_head(MetalDevice& dev, MetalCommandStream& st, const NcKernels& K, Rng& rng) {
    std::printf("[W7 5] INT4 draft head vs FP64...\n");
    const uint32_t n = 101, k = 256, rows = 3, nb = k / 32u;
    auto w = rand_bf16(rng, size_t(n) * k, 0.3f);
    std::fill_n(w.begin(), 32, uint16_t(0));  // an all-zero block
    const auto x  = rand_bf16(rng, size_t(rows) * k, 1.0f);
    const auto bw = upload(dev, w), bx = upload(dev, x);
    const auto bq = poisoned(dev, uint64_t(n) * nb * 16u), bs = poisoned(dev, uint64_t(n) * nb * 2u);
    const auto by = poisoned(dev, uint64_t(rows) * n * 4u);
    run(st, [&] {
        K.draft_head_quantize(st, bw.view(), bq.view(), bs.view(), n, k);
        st.stage_barrier();
        K.draft_head_gemv(st, bx.view(), bq.view(), bs.view(), by.view(), rows, n, k);
    });
    std::vector<double> wq(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        const size_t  block = i / 32u, e = i % 32u;
        const uint8_t byte  = static_cast<const uint8_t*>(bq.host_ptr)[block * 16u + e / 2u];
        const int     nib   = (e & 1u) != 0u ? byte >> 4 : byte & 15;
        const double  sc    = from_bf16(static_cast<const uint16_t*>(bs.host_ptr)[block]);
        wq[i] = (nib >= 8 ? nib - 16 : nib) * sc;
        // Half a step, plus the BF16 rounding of the scale at the +-7 end.
        NC_CHECK(std::abs(wq[i] - from_bf16(w[i])) <= sc * 0.55, "INT4 rounding error");
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < n; ++j) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                const double t = wq[size_t(j) * k + i] * from_bf16(x[size_t(r) * k + i]);
                ref += t;
                mag += std::abs(t);
            }
            const double got = static_cast<const float*>(by.host_ptr)[size_t(r) * n + j];
            NC_CHECK(std::abs(got - ref) <= 1e-6 * mag + 1e-9, "INT4 GEMV vs FP64");
        }
    }
    std::printf("  -> PASS\n");
}

} // namespace

// C2R2: the 4-head grouped DSA MQA must equal the 1-head kernel bit for bit (dense, top-K, ragged and invalid rows).
void test_dsa_mqa4(MetalDevice& dev, MetalCommandStream& st, NcKernels& K, Rng& rng) {
    std::printf("[C2R2] 4-head grouped DSA MQA vs 1-head kernel (0-bit)...\n");
    const uint32_t PT = 64, slots = 2, max_pages = 8, pages = 16, topk = 96;
    const bool saved = K.dsa_mqa4();
    size_t cases = 0;
    for (uint32_t hd : {128u, 256u}) {
        for (uint32_t nq : {1u, 2u, 3u, 4u, 6u, 16u, 32u, 33u}) {
            const uint32_t T = 24, L = 400;
            std::vector<int32_t> pt(size_t(slots) * max_pages);
            for (uint32_t i = 0; i < pt.size(); ++i) pt[i] = int32_t((i * 5u + 3u) % pages);
            pt[max_pages + 2] = -1;  // an unmapped page in slot 1
            const auto bk = upload(dev, rand_bf16(rng, size_t(pages) * PT * hd, 1.0f));
            const auto bv = upload(dev, rand_bf16(rng, size_t(pages) * PT * hd, 1.0f));
            const auto bp = upload(dev, pt);
            // ragged positions in both slots, plus invalid rows (slot -1, slot out of range, pos -1)
            std::vector<int32_t> ts(T), tp(T);
            for (uint32_t t = 0; t < T; ++t) {
                ts[t] = int32_t(t % slots);
                tp[t] = int32_t(t == 0 ? 0u : (t == 1 ? topk - 1u : (t == 2 ? topk : uint32_t(rng() % L))));
            }
            ts[3] = -1;
            ts[4] = int32_t(slots);
            tp[5] = -1;
            std::vector<int32_t> tk(size_t(T) * topk);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t e = 0; e < topk; ++e) tk[size_t(t) * topk + e] = int32_t(rng() % (L + 8u)) - 4;
            }
            for (uint32_t e = 0; e < topk; ++e) tk[size_t(6) * topk + e] = -1;  // a row that selects nothing
            tp[6] = 300;
            const auto bs = upload(dev, ts), bt = upload(dev, tp), bsel = upload(dev, tk);
            const auto q  = upload(dev, rand_bf16(rng, size_t(T) * nq * hd, 1.5f));
            const float as = 1.0f / std::sqrt(float(hd));
            const uint64_t bytes = uint64_t(T) * nq * hd * 2u;
            for (bool sparse : {false, true}) {
                const auto o1 = poisoned(dev, bytes), o4 = poisoned(dev, bytes);
                for (bool grouped : {false, true}) {
                    K.set_dsa_mqa4(grouped);
                    run(st, [&] {
                        K.dsa_sparse_mqa(st, q.view(), bk.view(), bv.view(), bp.view(), bs.view(), bt.view(),
                                         sparse ? bsel.view() : BufferView{}, (grouped ? o4 : o1).view(), T, max_pages,
                                         PT, nq, hd, topk, as, pages, slots);
                    });
                }
                NC_CHECK(std::memcmp(o1.host_ptr, o4.host_ptr, bytes) == 0, "4-head MQA == 1-head MQA");
                ++cases;
            }
        }
    }
    K.set_dsa_mqa4(saved);
    std::printf("  -> PASS (%zu cases 0-bit)\n", cases);
}

int main() {
    std::printf("=== NemoChonk Wave 7 GPU oracle suite ===\n");
    std::unique_ptr<MetalDevice> dev;
    NC_CHECK(MetalDevice::create(&dev).ok(), "MetalDevice::create");
    std::unique_ptr<MetalCommandStream> st;
    NC_CHECK(MetalCommandStream::create(*dev, 16u, &st).ok(), "MetalCommandStream::create");
    NcKernels    K;
    EngineConfig cfg{};
    NC_CHECK(K.init(*dev, cfg).ok(), "NcKernels::init");
    Rng rng(20261229);
    test_moe_window(*dev, *st, K, rng);
    test_gdp_fused(*dev, *st, K, rng);
    test_dsa_nax(*dev, *st, K, rng);
    test_factor_tape(*dev, *st, K, rng);
    test_draft_head(*dev, *st, K, rng);
    test_dsa_mqa4(*dev, *st, K, rng);
    std::printf("=== NEMOCHONK WAVE 7 SUITE PASSED ===\n");
    return 0;
}

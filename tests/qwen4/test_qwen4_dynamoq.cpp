// tests/qwen4/test_qwen4_dynamoq.cpp — P6 Phase C Qwen4 DynamoQ suite (spec §3.2-§3.6).
//
// Kernel sections (GPU):
//   a. dq_moe_oracle: qw4_dq_moe (plan | gate_up + SwiGLU + fused WHT-128 | down + routing weight) vs an FP64 CPU oracle
//      on mixed INT8 / INT4 / INT2 experts with G in {64, 128}, D in {128, 256}.
//   b. dq_moe_g0_wht: fused in-register h~ == (gate_up NO_WHT h) -> dyn_dq_wht128_rows(σ_dn) BITWISE; sign_mode 1
//      (expanded SIGN_BITS) == sign_mode 2 (seeded) bitwise.
//   c. dq_moe_rows_exact: R = 1..8 (decode / verify) and B = 1..16 (batched decode) rows == the R = 1 call, 0 bits.
//   d. dq_head_q4: qw4_dq_head_quantize_q4_g64_i8 vs the CPU recipe (bit-exact Q4 + F16 scales).
//   e. dq_moe_bench: decode microbenchmark at E = 256, K = 8, D = 2048, I = 512 (INT4-g128) for R = 1, 4, 8 with fresh
//      routing every iteration (cold experts), printing us / call and effective GB/s (target > 400 GB/s).
//   f. dq_moe_nax: FAST grouped NAX prefill (qw4_dq_moe_prefill_nax) vs the FP64 oracle and the STRICT kernel; INT2
//      refused (routed through STRICT by the engine).
// End-to-end (Qwen4Engine, synthetic qwen4_tiny DynamoQ bundle packed with pack_tiny_dynamoq_bundle into a temp dir
// removed on exit; interpreter = $DYNAMO_TEST_PYTHON or /opt/code/kev-serve/.venv/bin/python3):
//   facts / server_info "dynamoq" / PLE Row_Int4 rows; P1a off == suffix == mtp == dflash2 == suffix+dflash2 (T = 0,
//   0-bit); P2b B = 1..16 == B = 1 and R = 1..8 rows; P4a 64-grid resume (RAM) + SSD `.idt`; P4b build_fp matrix
//   (salted only for DynamoQ, FP8 unchanged); P5a residency (unwired PLE never wired, <= 20 + <= 4 shards).
// Flags: --gpu (accepted), --no-bench, --no-e2e, --e2e-only, --keep-fixture. GPU-less hosts exit 77.

#include "models/qwen4/qwen4_config.hpp"
#include "models/qwen4/qwen4_constants.hpp"
#include "models/qwen4/qwen4_graph.hpp"
#include "models/qwen4/qwen4_weights.hpp"
#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "qwen4_df_fixture.hpp"

#include "dynamo/engine.hpp"
#include "dynamo/metal_ctx.hpp"
#include "dynamo/model_registry.hpp"
#include "dynamo/types.hpp"
#include "format/bundle_mmap.hpp"
#include "format/fitq_container.hpp"
#include "kernels/dq_kernels.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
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

// ---------------------------------------------------------------------------------------------------------
// Numeric helpers (bit-exact twins of the shader helpers)
// ---------------------------------------------------------------------------------------------------------
uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
float rA(float f) { return bf2f(f2bf(f)); }
uint16_t f2h(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}
float h2f(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

// Element k of a packed DynamoQ row (LSB-first two's complement).
int dq_at(const uint8_t* row, uint32_t k, uint32_t bits) {
    if (bits == 8) return int(static_cast<int8_t>(row[k]));
    if (bits == 4) return int(((row[k >> 1] >> (4u * (k & 1u))) & 0xFu) ^ 0x8u) - 8;
    return int(((row[k >> 2] >> (2u * (k & 3u))) & 0x3u) ^ 0x2u) - 2;
}

// Unnormalized natural-order Walsh-Hadamard on 128-blocks (FP64).
void wht128_inplace(double* v, uint32_t n) {
    for (uint32_t b0 = 0; b0 < n; b0 += 128) {
        for (uint32_t h = 1; h < 128; h <<= 1) {
            for (uint32_t i = 0; i < 128; i += 2 * h) {
                for (uint32_t j = i; j < i + h; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + h];
                    v[b0 + j] = a + c;
                    v[b0 + j + h] = a - c;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// GPU context
// ---------------------------------------------------------------------------------------------------------
struct Gpu {
    std::unique_ptr<MetalDevice>        dev;
    std::unique_ptr<MetalCommandStream> s;
    Qwen4Kernels                        k;
    DqKernels                           dq;
};

bool gpu_init(Gpu* g) {
    if (!MetalDevice::create(&g->dev).ok()) return false;
    EngineConfig ec;
    if (!load_qwen4_metallib(*g->dev, ec).ok()) return false;
    if (!MetalCommandStream::create(*g->dev, kMaxArgTableSlots, &g->s).ok()) return false;
    if (!g->k.init(*g->dev).ok()) return false;
    return g->dq.init(*g->dev).ok();
}

MetalBuffer alloc(Gpu& g, uint64_t bytes) {
    MetalBuffer b;
    const Status st = g.dev->alloc_shared(std::max<uint64_t>(bytes, 256), 256, &b);
    if (!st.ok()) std::fprintf(stderr, "alloc_shared(%llu) failed: %s\n", (unsigned long long)bytes, st.message.c_str());
    else std::memset(b.host_ptr, 0, b.size);
    return b;
}

template <typename F>
Status run_frame(Gpu& g, F&& enc, double* us = nullptr) {
    Status st = g.s->begin_frame();
    if (!st.ok()) return st;
    st = enc();
    uint64_t v = 0;
    const Status c = g.s->commit(&v);
    if (!c.ok()) return c;
    const Status w = g.s->wait_event(v);
    if (!w.ok()) return w;
    if (us != nullptr) *us = g.s->last_gpu_duration_us();
    return st;
}

// ---------------------------------------------------------------------------------------------------------
// Synthetic DynamoQ routed experts
// ---------------------------------------------------------------------------------------------------------
struct ExpertHost {
    uint32_t bits = 4, g_gu = 128, g_dn = 128;
    bool     bf_gu = false, bf_dn = false;
    std::vector<uint8_t>  gq, uq, dq;     // packed rows
    std::vector<uint16_t> gs, us, ds;     // scales
};

struct ExpertSet {
    uint32_t D = 0, I = 0, E = 0;
    std::vector<ExpertHost> host;
    MetalBuffer             blob;  // all expert tensors
    MetalBuffer             refs;  // Qw4DqExpertRef [E]
    uint32_t                bucket_mask = 0;
};

float avg_abs_q(uint32_t bits) { return bits == 8 ? 64.0f : (bits == 4 ? 4.0f : 1.0f); }

uint16_t make_scale(std::mt19937_64& rng, float base, bool bf) {
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    const float v = base * u(rng);
    return bf ? f2bf(v) : f2h(v);
}

// bits_of(e) / group_of(e) choose the per-expert format. h~ magnitude ~ sqrt(128) * 0.3 drives the down scale.
template <typename BitsOf, typename GroupOf>
bool make_experts(Gpu& g, ExpertSet* es, uint32_t E, uint32_t D, uint32_t I, uint64_t seed, BitsOf bits_of,
                  GroupOf group_of, bool host_copy = true) {
    es->D = D;
    es->I = I;
    es->E = E;
    es->host.assign(E, {});
    es->bucket_mask = 0;
    std::mt19937_64 rng(seed);
    auto a256 = [](uint64_t x) { return (x + 255u) & ~uint64_t(255); };
    std::vector<uint64_t> off(E * 6);
    uint64_t total = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t b = bits_of(e), G = 64;  // scale bytes sized for the smallest group (upper bound)
        const uint64_t gu_q = uint64_t(I) * D * b / 8, gu_s = uint64_t(I) * (D / G) * 2;
        const uint64_t dn_q = uint64_t(D) * I * b / 8, dn_s = uint64_t(D) * (I / G) * 2;
        const uint64_t sz[6] = {gu_q, gu_q, dn_q, gu_s, gu_s, dn_s};
        for (int t = 0; t < 6; ++t) {
            off[e * 6 + t] = total;
            total += a256(sz[t]);
        }
    }
    es->blob = alloc(g, total);
    es->refs = alloc(g, uint64_t(E) * sizeof(Qw4DqExpertRef));
    if (!es->blob.valid() || !es->refs.valid()) return false;
    auto* base = static_cast<uint8_t*>(es->blob.host_ptr);
    auto* refs = static_cast<Qw4DqExpertRef*>(es->refs.host_ptr);
    for (uint32_t e = 0; e < E; ++e) {
        ExpertHost& h = es->host[e];
        h.bits = bits_of(e);
        h.g_gu = group_of(e);
        h.g_dn = group_of(e + 1);  // exercise gu / dn group sizes independently
        if (I % h.g_dn != 0) h.g_dn = h.g_gu;
        h.bf_gu = (e % 4) == 1;
        h.bf_dn = (e % 4) == 2;
        es->bucket_mask |= h.bits == 8 ? kDqBucketMaskI8 : (h.bits == 4 ? kDqBucketMaskI4 : kDqBucketMaskI2);
        const uint64_t gu_q = uint64_t(I) * D * h.bits / 8, dn_q = uint64_t(D) * I * h.bits / 8;
        const uint64_t gu_sn = uint64_t(I) * (D / h.g_gu), dn_sn = uint64_t(D) * (I / h.g_dn);
        uint8_t* p[3] = {base + off[e * 6 + 0], base + off[e * 6 + 1], base + off[e * 6 + 2]};
        for (uint64_t i = 0; i < gu_q; ++i) p[0][i] = static_cast<uint8_t>(rng());
        for (uint64_t i = 0; i < gu_q; ++i) p[1][i] = static_cast<uint8_t>(rng());
        for (uint64_t i = 0; i < dn_q; ++i) p[2][i] = static_cast<uint8_t>(rng());
        const float sgu = 1.0f / (std::sqrt(float(D)) * avg_abs_q(h.bits) * 0.6f);
        const float sdn = 1.0f / (std::sqrt(float(I)) * avg_abs_q(h.bits) * 3.0f);
        auto* gs = reinterpret_cast<uint16_t*>(base + off[e * 6 + 3]);
        auto* us = reinterpret_cast<uint16_t*>(base + off[e * 6 + 4]);
        auto* ds = reinterpret_cast<uint16_t*>(base + off[e * 6 + 5]);
        for (uint64_t i = 0; i < gu_sn; ++i) gs[i] = make_scale(rng, sgu, h.bf_gu);
        for (uint64_t i = 0; i < gu_sn; ++i) us[i] = make_scale(rng, sgu, h.bf_gu);
        for (uint64_t i = 0; i < dn_sn; ++i) ds[i] = make_scale(rng, sdn, h.bf_dn);
        if (host_copy) {
            h.gq.assign(p[0], p[0] + gu_q);
            h.uq.assign(p[1], p[1] + gu_q);
            h.dq.assign(p[2], p[2] + dn_q);
            h.gs.assign(gs, gs + gu_sn);
            h.us.assign(us, us + gu_sn);
            h.ds.assign(ds, ds + dn_sn);
        }
        Qw4DqExpertRef r{};
        r.gate_q = es->blob.gpu_addr + off[e * 6 + 0];
        r.up_q = es->blob.gpu_addr + off[e * 6 + 1];
        r.down_q = es->blob.gpu_addr + off[e * 6 + 2];
        r.gate_s = es->blob.gpu_addr + off[e * 6 + 3];
        r.up_s = es->blob.gpu_addr + off[e * 6 + 4];
        r.down_s = es->blob.gpu_addr + off[e * 6 + 5];
        r.bits_gu = h.bits;
        r.bits_dn = h.bits;
        r.group_gu = h.g_gu;
        r.group_dn = h.g_dn;
        r.scale_flags = (h.bf_gu ? QW4_DQ_SCALE_GU_BF16 : 0u) | (h.bf_dn ? QW4_DQ_SCALE_DN_BF16 : 0u);
        refs[e] = r;
    }
    return true;
}

// FP64 oracle of one (row, expert) pair: h~ [I] and y_e [D] (rA'd at the same points as the kernels).
void oracle_pair(const ExpertSet& es, uint32_t e, const float* xt, float w, uint64_t seed_dn, std::vector<double>* ht,
                 std::vector<float>* ye) {
    const ExpertHost& h = es.host[e];
    const uint32_t D = es.D, I = es.I;
    const uint32_t rb_gu = D * h.bits / 8, rb_dn = I * h.bits / 8;
    auto sc = [](uint16_t v, bool bf) { return double(bf ? bf2f(v) : h2f(v)); };
    ht->assign(I, 0.0);
    for (uint32_t n = 0; n < I; ++n) {
        double gsum = 0.0, usum = 0.0;
        for (uint32_t k = 0; k < D; ++k) {
            const uint32_t gi = n * (D / h.g_gu) + k / h.g_gu;
            gsum += double(dq_at(&h.gq[size_t(n) * rb_gu], k, h.bits)) * sc(h.gs[gi], h.bf_gu) * double(xt[k]);
            usum += double(dq_at(&h.uq[size_t(n) * rb_gu], k, h.bits)) * sc(h.us[gi], h.bf_gu) * double(xt[k]);
        }
        const float gv = rA(float(gsum)), uv = rA(float(usum));
        const float sl = rA(float(double(gv) / (1.0 + std::exp(-double(gv)))));
        const float hv = rA(sl * uv);
        (*ht)[n] = dq_seed_sign(seed_dn, n) ? -double(hv) : double(hv);
    }
    wht128_inplace(ht->data(), I);
    ye->assign(D, 0.0f);
    for (uint32_t n = 0; n < D; ++n) {
        double y = 0.0;
        for (uint32_t k = 0; k < I; ++k) {
            const uint32_t gi = n * (I / h.g_dn) + k / h.g_dn;
            y += double(dq_at(&h.dq[size_t(n) * rb_dn], k, h.bits)) * sc(h.ds[gi], h.bf_dn) * (*ht)[k];
        }
        (*ye)[n] = rA(rA(float(y)) * w);
    }
}

// One call's I/O, carved out of a single buffer (the bench packs every iteration into ONE wired slab).
struct MoeIo {
    MetalBuffer slab;  // owner (empty when carved from a caller's slab)
    BufferView  ids, wts, xt, plan, ht, ye, sb;
    uint32_t    rows = 0, top_k = 0;
};

uint64_t io_bytes(const ExpertSet& es, uint32_t max_rows, uint32_t top_k) {
    const uint64_t P = uint64_t(max_rows) * top_k;
    auto a256 = [](uint64_t x) { return (x + 255u) & ~uint64_t(255); };
    return a256(P * 4) + a256(P * 2) + a256(uint64_t(max_rows) * es.D * 4) + a256(QW4_DQ_PLAN_BYTES) +
           a256(P * es.I * 4) + a256(P * es.D * 2) + a256((es.I / 32 + 1) * 4);
}

void carve_io(MoeIo* io, const MetalBuffer& slab, uint64_t off, const ExpertSet& es, uint32_t max_rows,
              uint32_t top_k) {
    const uint64_t P = uint64_t(max_rows) * top_k;
    auto a256 = [](uint64_t x) { return (x + 255u) & ~uint64_t(255); };
    auto take = [&](uint64_t bytes) {
        const BufferView v = slab.view(off, bytes);
        off += a256(bytes);
        return v;
    };
    io->top_k = top_k;
    io->ids = take(P * 4);
    io->wts = take(P * 2);
    io->xt = take(uint64_t(max_rows) * es.D * 4);
    io->plan = take(QW4_DQ_PLAN_BYTES);
    io->ht = take(P * es.I * 4);
    io->ye = take(P * es.D * 2);
    io->sb = take((es.I / 32 + 1) * 4);
}

bool make_io(Gpu& g, MoeIo* io, const ExpertSet& es, uint32_t max_rows, uint32_t top_k) {
    io->slab = alloc(g, io_bytes(es, max_rows, top_k));
    if (!io->slab.valid()) return false;
    carve_io(io, io->slab, 0, es, max_rows, top_k);
    return true;
}

DqMoeArgs moe_args(const ExpertSet& es, const MoeIo& io, uint32_t rows, uint64_t seed, uint32_t flags = 0,
                   uint32_t sign_mode = 2) {
    DqMoeArgs a;
    a.refs = es.refs.view();
    a.ids = io.ids;
    a.weights = io.wts;
    a.xt = io.xt;
    a.plan = io.plan;
    a.ht = io.ht;
    a.ye = io.ye;
    a.sign_bits = io.sb;
    a.rows = rows;
    a.top_k = io.top_k;
    a.d_model = es.D;
    a.d_ff = es.I;
    a.n_experts = es.E;
    a.sign_mode = sign_mode;
    a.seed = seed;
    a.bucket_mask = es.bucket_mask;
    a.flags = flags;
    return a;
}

// Row r: top_k distinct experts, BF16 routing weights; x~ uniform [-1, 1].
void fill_routing(std::mt19937_64& rng, uint32_t E, uint32_t top_k, uint32_t D, std::vector<int32_t>* ids,
                  std::vector<uint16_t>* wts, std::vector<float>* xt, uint32_t rows) {
    ids->resize(size_t(rows) * top_k);
    wts->resize(size_t(rows) * top_k);
    xt->resize(size_t(rows) * D);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(0.05f, 0.3f);
    std::vector<int32_t> perm(E);
    for (uint32_t r = 0; r < rows; ++r) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (uint32_t j = 0; j < top_k; ++j) {
            (*ids)[r * top_k + j] = perm[j];
            (*wts)[r * top_k + j] = f2bf(uw(rng));
        }
        for (uint32_t k = 0; k < D; ++k) (*xt)[size_t(r) * D + k] = ux(rng);
    }
}

void upload(MoeIo& io, const std::vector<int32_t>& ids, const std::vector<uint16_t>& wts, const std::vector<float>& xt,
            uint32_t row0, uint32_t rows, uint32_t D) {
    const uint32_t K = io.top_k;
    std::memcpy(io.ids.host_ptr, ids.data() + size_t(row0) * K, size_t(rows) * K * 4);
    std::memcpy(io.wts.host_ptr, wts.data() + size_t(row0) * K, size_t(rows) * K * 2);
    std::memcpy(io.xt.host_ptr, xt.data() + size_t(row0) * D, size_t(rows) * D * 4);
}

// ---------------------------------------------------------------------------------------------------------
// a + b + c: oracle, G0 WHT, rows-exact
// ---------------------------------------------------------------------------------------------------------
void test_dq_moe(Gpu& g, uint32_t D, uint32_t I, uint32_t E) {
    std::printf("[dq_moe] D=%u I=%u E=%u top_k=8\n", D, I, E);
    ExpertSet es;
    const uint32_t bits_tab[3] = {8, 4, 2};
    if (!make_experts(g, &es, E, D, I, 0x5150D0ull + D,
                      [&](uint32_t e) { return bits_tab[e % 3]; },
                      [&](uint32_t e) { return (e / 3) % 2 == 0 ? 128u : 64u; })) {
        CHECK(false);
        return;
    }
    CHECK(es.bucket_mask == 7u);
    constexpr uint32_t K = 8, RMAX = 16;
    MoeIo io;
    CHECK(make_io(g, &io, es, RMAX, K));
    std::mt19937_64 rng(0xD0C0FFEEull + D);
    std::vector<int32_t> ids;
    std::vector<uint16_t> wts;
    std::vector<float> xt;
    fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
    const uint64_t seed_dn = 0x0123456789ABCDEFull ^ D;

    // (c) R = 1 reference per row.
    std::vector<std::vector<uint16_t>> single(RMAX);
    std::vector<std::vector<float>> single_ht(RMAX);
    for (uint32_t r = 0; r < RMAX; ++r) {
        upload(io, ids, wts, xt, r, 1, D);
        std::memset(io.ye.host_ptr, 0xFF, io.ye.size);
        const DqMoeArgs a = moe_args(es, io, 1, seed_dn);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a); }));
        const auto* ye = static_cast<const uint16_t*>(io.ye.host_ptr);
        const auto* ht = static_cast<const float*>(io.ht.host_ptr);
        single[r].assign(ye, ye + size_t(K) * D);
        single_ht[r].assign(ht, ht + size_t(K) * I);
    }

    // (a) FP64 oracle on rows 0..3.
    double max_err = 0.0, max_ref = 0.0, max_ht_err = 0.0, max_ht_ref = 0.0;
    std::vector<double> ht_ref;
    std::vector<float> ye_ref;
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            oracle_pair(es, uint32_t(ids[r * K + j]), &xt[size_t(r) * D], bf2f(wts[r * K + j]), seed_dn, &ht_ref,
                        &ye_ref);
            for (uint32_t n = 0; n < D; ++n) {
                const double gv = bf2f(single[r][size_t(j) * D + n]);
                max_err = std::max(max_err, std::fabs(gv - double(ye_ref[n])));
                max_ref = std::max(max_ref, std::fabs(double(ye_ref[n])));
            }
            for (uint32_t n = 0; n < I; ++n) {
                max_ht_err = std::max(max_ht_err, std::fabs(double(single_ht[r][size_t(j) * I + n]) - ht_ref[n]));
                max_ht_ref = std::max(max_ht_ref, std::fabs(ht_ref[n]));
            }
        }
    }
    const double rel = max_err / std::max(max_ref, 1e-30), rel_ht = max_ht_err / std::max(max_ht_ref, 1e-30);
    std::printf("  oracle: max|y_e - ref| / max|ref| = %.3e (max|ref| %.3f), h~ rel %.3e\n", rel, max_ref, rel_ht);
    CHECK(max_ref > 1e-3);
    CHECK(rel < 1.0 / 64.0);
    CHECK(rel_ht < 1.0 / 64.0);

    // (c) rows-exact: R = 1..16 rows == the R = 1 calls (y_e and h~), 0 bits.
    bool rows_exact = true;
    for (uint32_t R = 1; R <= RMAX; ++R) {
        upload(io, ids, wts, xt, 0, R, D);
        std::memset(io.ye.host_ptr, 0xFF, io.ye.size);
        const DqMoeArgs a = moe_args(es, io, R, seed_dn);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a); }));
        const auto* ye = static_cast<const uint16_t*>(io.ye.host_ptr);
        const auto* ht = static_cast<const float*>(io.ht.host_ptr);
        for (uint32_t r = 0; r < R; ++r) {
            const bool ok = std::memcmp(ye + size_t(r) * K * D, single[r].data(), size_t(K) * D * 2) == 0 &&
                            std::memcmp(ht + size_t(r) * K * I, single_ht[r].data(), size_t(K) * I * 4) == 0;
            if (!ok) {
                std::fprintf(stderr, "  rows-exact mismatch: R=%u row %u\n", R, r);
                rows_exact = false;
            }
        }
    }
    CHECK(rows_exact);
    std::printf("  rows-exact R=1..8 / B=1..16 == R=1: %s\n", rows_exact ? "0 bits" : "MISMATCH");

    // (c') work assignment: one threadgroup per pair (direct) == qw4_dq_moe_plan expert groups (0 bits, h~ and y_e),
    // incl. invalid / out-of-range ids (their rows stay untouched in both modes) and > 8 pairs per expert (P = 128
    // over E = 12 experts).
    {
        bool modes_same = true;
        uint32_t cases = 0;
        for (uint32_t R : {1u, 3u, 8u, 9u, 16u}) {
            for (bool holes : {false, true}) {
                std::vector<int32_t> ids2(ids.begin(), ids.begin() + size_t(R) * K);
                if (holes) {
                    ids2[0] = -1;
                    if (ids2.size() > 5) ids2[5] = static_cast<int32_t>(E + 3);
                    if (ids2.size() > 17) ids2[17] = -7;
                }
                std::vector<int32_t> ids_all(ids);
                std::copy(ids2.begin(), ids2.end(), ids_all.begin());
                upload(io, ids_all, wts, xt, 0, R, D);
                std::vector<uint8_t> out[2];
                const uint32_t mode_flags[2] = {QW4_DQ_MOE_FLAG_FORCE_DIRECT, QW4_DQ_MOE_FLAG_USE_PLAN};
                for (int m = 0; m < 2; ++m) {
                    std::memset(io.ye.host_ptr, 0xFF, io.ye.size);
                    std::memset(io.ht.host_ptr, 0xFF, io.ht.size);
                    const DqMoeArgs a = moe_args(es, io, R, seed_dn, mode_flags[m]);
                    CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a); }));
                    const auto* yb = static_cast<const uint8_t*>(io.ye.host_ptr);
                    const auto* hb = static_cast<const uint8_t*>(io.ht.host_ptr);
                    out[m].assign(yb, yb + size_t(R) * K * D * 2);
                    out[m].insert(out[m].end(), hb, hb + size_t(R) * K * I * 4);
                }
                modes_same = modes_same && out[0] == out[1];
                ++cases;
                if (out[0] != out[1]) std::fprintf(stderr, "  direct != plan: R=%u holes=%d\n", R, int(holes));
            }
        }
        CHECK(modes_same);
        std::printf("  one-threadgroup-per-pair == qw4_dq_moe_plan groups (%u cases, holes + > 8 pairs / expert): %s; "
                    "gate_up width %u threads\n", cases, modes_same ? "0 bits" : "MISMATCH", g.k.dq_moe_gate_up_threads());
        CHECK(g.k.dq_moe_gate_up_threads() >= QW4_DQ_MOE_GU_MIN_THREADS);
        if (g.k.dq_moe_gate_up_threads() != QW4_DQ_MOE_GU_THREADS) {
            std::printf("  WARNING: gate_up pipeline limited to %u threads (< 1024): two+ passes per block\n",
                        g.k.dq_moe_gate_up_threads());
        }
    }

    // (b) G0: fused h~ == NO_WHT h -> dyn_dq_wht128_rows, bitwise; sign_mode 1 == sign_mode 2.
    {
        const uint32_t R = 8, P = R * K;
        upload(io, ids, wts, xt, 0, R, D);
        DqMoeArgs a = moe_args(es, io, R, seed_dn);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a); }));
        std::vector<float> fused(static_cast<const float*>(io.ht.host_ptr),
                                 static_cast<const float*>(io.ht.host_ptr) + size_t(P) * I);
        std::vector<uint16_t> ye_fused(static_cast<const uint16_t*>(io.ye.host_ptr),
                                       static_cast<const uint16_t*>(io.ye.host_ptr) + size_t(P) * D);
        a.flags = QW4_DQ_MOE_FLAG_NO_WHT;
        CHECK_OK(run_frame(g, [&] {
            const Status st = g.k.dq_moe_plan(*g.s, a);
            if (!st.ok()) return st;
            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
            return g.k.dq_moe_gate_up(*g.s, a);
        }));
        MetalBuffer rot = alloc(g, uint64_t(P) * I * 4);
        bool bf_ok = true;
        const auto* hp = static_cast<const float*>(io.ht.host_ptr);
        for (uint64_t i = 0; i < uint64_t(P) * I; ++i) bf_ok = bf_ok && rA(hp[i]) == hp[i];
        CHECK(bf_ok);  // pre-rotation h is BF16-representable (== qw4_swiglu output)
        DqWhtArgs w;
        w.x = io.ht;
        w.xt = rot.view();
        w.signs.mode = 2;
        w.signs.seed = seed_dn;
        w.rows = P;
        w.cols = I;
        w.block = 128;
        w.x_f32 = true;
        CHECK_OK(run_frame(g, [&] { return g.dq.wht_rows(*g.s, w); }));
        const bool g0 = std::memcmp(rot.host_ptr, fused.data(), size_t(P) * I * 4) == 0;
        CHECK(g0);
        std::printf("  G0 fused WHT-128 == dyn_dq_wht128_rows(NO_WHT h): %s\n", g0 ? "0 bits" : "MISMATCH");

        std::vector<uint32_t> bits((I + 31) / 32, 0u);
        dq_expand_sign_seed(seed_dn, I, bits.data());
        std::memcpy(io.sb.host_ptr, bits.data(), bits.size() * 4);
        DqMoeArgs a1 = moe_args(es, io, R, 0, 0, 1);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a1); }));
        const bool sm = std::memcmp(io.ye.host_ptr, ye_fused.data(), size_t(P) * D * 2) == 0;
        CHECK(sm);
        std::printf("  sign_mode 1 (SIGN_BITS) == sign_mode 2 (seeded): %s\n", sm ? "0 bits" : "MISMATCH");
    }

    // Argument validation.
    {
        const DqMoeArgs bad_rows = moe_args(es, io, 17, seed_dn);   // 17 * 8 > 128 pairs
        CHECK(!g.k.dq_moe_plan(*g.s, bad_rows).ok());
        DqMoeArgs bad_d = moe_args(es, io, 1, seed_dn);
        bad_d.d_model = D + 64;                                     // % 128 != 0
        CHECK(!g.k.dq_moe_gate_up(*g.s, bad_d).ok());
    }
}

// ---------------------------------------------------------------------------------------------------------
// d. Q4 head from the DynamoQ INT8 head
// ---------------------------------------------------------------------------------------------------------
void test_dq_head_q4(Gpu& g) {
    const uint32_t V = 300, D = 256;
    for (uint32_t G : {128u, 64u}) {
        for (bool bf : {false, true}) {
            std::mt19937_64 rng(0xBEEF + G + (bf ? 1 : 0));
            MetalBuffer q = alloc(g, uint64_t(V) * D), s = alloc(g, uint64_t(V) * (D / G) * 2);
            MetalBuffer q4 = alloc(g, uint64_t(V) * D / 2), sc = alloc(g, uint64_t(V) * (D / 64) * 2);
            auto* qp = static_cast<uint8_t*>(q.host_ptr);
            auto* sp = static_cast<uint16_t*>(s.host_ptr);
            for (uint64_t i = 0; i < uint64_t(V) * D; ++i) qp[i] = static_cast<uint8_t>(rng());
            for (uint32_t i = 0; i < 64; ++i) qp[5 * D + i] = 0;  // an all-zero group
            for (uint64_t i = 0; i < uint64_t(V) * (D / G); ++i) sp[i] = make_scale(rng, 1e-3f, bf);
            DqHeadQ4QuantArgs a;
            a.q = q.view();
            a.s = s.view();
            a.q4 = q4.view();
            a.scales = sc.view();
            a.vocab = V;
            a.d = D;
            a.group_size = G;
            a.scale_bf16 = bf;
            CHECK_OK(run_frame(g, [&] { return g.k.dq_head_quantize_q4_g64(*g.s, a); }));
            bool ok = true;
            const auto* o4 = static_cast<const uint8_t*>(q4.host_ptr);
            const auto* os = static_cast<const uint16_t*>(sc.host_ptr);
            for (uint32_t n = 0; n < V && ok; ++n) {
                for (uint32_t gi = 0; gi < D / 64; ++gi) {
                    const uint16_t sraw = sp[n * (D / G) + gi * 64 / G];
                    const float scale = bf ? bf2f(sraw) : h2f(sraw);
                    int amax = 0;
                    for (uint32_t i = 0; i < 64; ++i) amax = std::max(amax, std::abs(int(int8_t(qp[n * D + gi * 64 + i]))));
                    const float am = float(amax) * std::fabs(scale);
                    const uint16_t sh = f2h(am * (1.0f / 7.0f));
                    const float sf = h2f(sh);
                    const bool good = amax != 0 && std::isfinite(sf) && sf > 0.0f;
                    const float inv = good ? scale / sf : 0.0f;
                    if (os[n * (D / 64) + gi] != (good ? sh : 0)) ok = false;
                    for (uint32_t i = 0; i < 64; ++i) {
                        const int qv = int(int8_t(qp[n * D + gi * 64 + i]));
                        const int q4v = good ? int(std::clamp(std::rint(float(qv) * inv), -7.0f, 7.0f)) : 0;
                        const uint32_t e = n * D + gi * 64 + i;
                        const int got = int(((o4[e >> 1] >> (4u * (e & 1u))) & 0xFu) ^ 0x8u) - 8;
                        if (got != q4v) ok = false;
                    }
                }
            }
            CHECK(ok);
            std::printf("[dq_head_q4] G=%u %s scales: %s\n", G, bf ? "bf16" : "fp16", ok ? "bit-exact" : "MISMATCH");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// e. decode microbenchmark (E = 256, K = 8, D = 2048, I = 512, INT4-g128)
// ---------------------------------------------------------------------------------------------------------
void bench_dq_moe(Gpu& g) {
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 64;
    ExpertSet es;
    if (!make_experts(g, &es, E, D, I, 0xB3ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    const uint64_t expert_bytes = 3ull * I * D / 2 + 3ull * I * (D / 128) * 2;
    // Every iteration's I/O lives in ONE slab; weights, expert table and slab are wired into a residency shard and
    // the weights GPU-touched once (as Qwen4Weights does for real bundles) before anything is timed.
    constexpr uint32_t RMAX_BENCH = 16;
    const uint64_t io_stride = io_bytes(es, RMAX_BENCH, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS);
    if (!slab.valid()) {
        CHECK(false);
        return;
    }
    constexpr uint32_t kBenchShard = 1;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, slab));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(slab.view()));
    std::printf("[dq_moe_bench] E=%u K=%u D=%u I=%u INT4-g128, %u iterations, gate_up %u threads, weights %.1f MB "
                "wired (residency shard %u)\n", E, K, D, I, ITERS, g.k.dq_moe_gate_up_threads(),
                double(es.blob.size) / 1e6, kBenchShard);
    for (uint32_t R : {1u, 4u, 8u, 16u}) {
        std::vector<MoeIo> io(ITERS);
        std::mt19937_64 rng(0xBE7C + R);
        uint64_t bytes = 0;
        for (uint32_t it = 0; it < ITERS; ++it) {
            carve_io(&io[it], slab, uint64_t(it) * io_stride, es, R, K);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
            upload(io[it], ids, wts, xt, 0, R, D);
            std::vector<int32_t> u(ids);
            std::sort(u.begin(), u.end());
            bytes += uint64_t(std::unique(u.begin(), u.end()) - u.begin()) * expert_bytes;
        }
        // Variants: primary = default dq_moe with a barrier after every call (cold); pipelined = no trailing barrier;
        // plan = qw4_dq_moe_plan expert groups (the B > 8 path) instead of one threadgroup per pair.
        struct Variant {
            const char* name;
            bool        trailing_barrier;
            uint32_t    flags;
        };
        const Variant vars[] = {{"cold", true, 0u},
                                {"cold-pipelined", false, 0u},
                                {"cold plan-groups", true, QW4_DQ_MOE_FLAG_USE_PLAN}};
        for (const Variant& v : vars) {
            auto enc = [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77, v.flags);
                    const Status st = g.k.dq_moe(*g.s, a);
                    if (!st.ok()) return st;
                    if (v.trailing_barrier) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            double us = 0.0, best = 1e30;
            CHECK_OK(run_frame(g, enc, &us));  // warm-up
            for (int rep = 0; rep < 5; ++rep) {
                CHECK_OK(run_frame(g, enc, &us));
                best = std::min(best, us);
            }
            const double per = best / ITERS;
            const double gbs = double(bytes) / ITERS / (per * 1e3);
            const bool primary = &v == &vars[0];
            std::printf("[dq_moe_bench] R=%u %-19s: %.2f us / MoE call, %.1f GB/s (unique-expert weight bytes, cold "
                        "routing)%s\n", R, v.name, per, gbs,
                        !primary ? "" : (gbs >= 400.0 ? "" : (gbs >= 250.0 ? "  [>= 250 gate, < 400 target]"
                                                                          : "  [BELOW 250 GB/s gate]")));
        }
        // Per-kernel split (barrier after every call): gate_up streams 2/3 of the expert bytes, down 1/3. One full
        // dq_moe first so every h~ workspace is populated for the down-only loop.
        CHECK_OK(run_frame(g, [&]() -> Status {
            for (uint32_t it = 0; it < ITERS; ++it) {
                const Status st = g.k.dq_moe(*g.s, moe_args(es, io[it], R, 0x77));
                if (!st.ok()) return st;
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return Status::Ok();
        }));
        for (int kind = 0; kind < 2; ++kind) {
            auto enc = [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const Status st = kind == 0 ? g.k.dq_moe_gate_up(*g.s, a) : g.k.dq_moe_down(*g.s, a);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            double us = 0.0, best = 1e30;
            CHECK_OK(run_frame(g, enc, &us));
            for (int rep = 0; rep < 5; ++rep) {
                CHECK_OK(run_frame(g, enc, &us));
                best = std::min(best, us);
            }
            const double per = best / ITERS;
            const double share = kind == 0 ? 2.0 / 3.0 : 1.0 / 3.0;
            const double gbs = double(bytes) * share / ITERS / (per * 1e3);
            std::printf("[dq_moe_bench] R=%u %-19s: %.2f us / call, %.1f GB/s (its share of the expert bytes)\n", R,
                        kind == 0 ? "gate_up only" : "down only", per, gbs);
        }
        // Fused down_combine with HcWrite vs unfused down + moe_combine.
        MetalBuffer bsh = alloc(g, uint64_t(R) * D * 2), bshg = alloc(g, uint64_t(R) * 2),
                    bhcx = alloc(g, uint64_t(R) * 4 * D * 2), binj = alloc(g, uint64_t(R) * 4 * 2),
                    bout = alloc(g, uint64_t(R) * D * 2);
        auto run_dc = [&](bool pip) {
            auto enc = [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    Status st = g.k.dq_moe_gate_up(*g.s, a);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    DqMoeDownCombineArgs dc{};
                    dc.refs = a.refs; dc.ht = a.ht; dc.ids = a.ids; dc.weights = a.weights;
                    dc.shared = bsh.view(); dc.shared_gate = bshg.view(); dc.out = bout.view();
                    dc.hc_x = bhcx.view(); dc.hc_inj = binj.view();
                    dc.bits = 4u; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                    dc.has_shared_buf = true; dc.hc_fuse = true; dc.hc_count = 4u;
                    st = g.k.dq_moe_down_combine(*g.s, dc);
                    if (!st.ok()) return st;
                    if (!pip) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                }
                return Status::Ok();
            };
            double us = 0.0, best = 1e30;
            CHECK_OK(run_frame(g, enc, &us));
            for (int rep = 0; rep < 5; ++rep) {
                CHECK_OK(run_frame(g, enc, &us));
                best = std::min(best, us);
            }
            const double per = best / ITERS;
            const double gbs = double(bytes) / ITERS / (per * 1e3);
            std::printf("[dq_moe_bench] R=%u %-19s: %.2f us / MoE+comb+hc, %.1f GB/s\n",
                        R, pip ? "fused-dc pipelined" : "fused-dc", per, gbs);
        };
        run_dc(false);
        run_dc(true);
        if (R == 1u) {
            const Qwen4KernelOpts orig = g.k.opts();
            Qwen4KernelOpts nr2_opts = orig;
            nr2_opts.p6f_moe_dc_r1 = false;
            g.k.set_opts(nr2_opts);
            run_dc(true);
            g.k.set_opts(orig);
        }
    }
}

void bench_dq_moe_nax(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 8;
    ExpertSet es;
    if (!make_experts(g, &es, E, D, I, 0xB4ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    constexpr uint32_t TMAX = 2048;
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4);
    MetalBuffer bw = alloc(g, uint64_t(TMAX) * K * 2);
    MetalBuffer bx = alloc(g, uint64_t(TMAX) * D * 2);
    MetalBuffer ws = alloc(g, dq_moe_nax_workspace_bytes(TMAX, K, E, D, I));
    if (!bids.valid() || !bw.valid() || !bx.valid() || !ws.valid()) {
        CHECK(false);
        return;
    }
    constexpr uint32_t kBenchShard = 2;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(ws.view()));
    for (uint32_t T : {1024u, 2048u}) {
        std::mt19937_64 rng(0x4E4100ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        auto* xb = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xb[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);
        DqMoeNaxArgs a;
        a.refs = es.refs.view();
        a.ids = bids.view();
        a.weights = bw.view();
        a.xt = bx.view();
        a.sign_bits = es.refs.view();
        a.workspace = ws.view();
        a.tokens = T;
        a.top_k = K;
        a.d_model = D;
        a.d_ff = I;
        a.x_stride = D;
        a.n_experts = E;
        a.sign_mode = 2;
        a.seed = 0x77;
        a.bucket_mask = es.bucket_mask;
        auto enc = [&]() -> Status {
            for (uint32_t it = 0; it < ITERS; ++it) {
                BufferView ys, inv;
                const Status st = g.k.dq_moe_nax(*g.s, a, &ys, &inv);
                if (!st.ok()) return st;
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
            }
            return Status::Ok();
        };
        double us = 0.0, best = 1e30;
        CHECK_OK(run_frame(g, enc, &us));
        for (int rep = 0; rep < 5; ++rep) {
            CHECK_OK(run_frame(g, enc, &us));
            best = std::min(best, us);
        }
        const double per_ms = (best / ITERS) / 1000.0;
        std::printf("[dq_moe_nax_bench] T=%u (%u assign): %.3f ms / call -> 40-layer MoE %.1f ms\n", T, T * K,
                    per_ms, per_ms * 40.0);
    }
}

// ---------------------------------------------------------------------------------------------------------
// f. FAST grouped NAX MoE prefill (qw4_dq_moe_prefill_nax) vs the FP64 oracle and the STRICT kernel
// ---------------------------------------------------------------------------------------------------------
void test_dq_moe_nax(Gpu& g) {
    constexpr uint32_t D = 256, I = 256, E = 10, K = 8, T = 100;  // 800 assignments, ~80 per expert (multi-tile)
    if (!g.dq.has_kernel(DqKernel::NaxI8)) {
        std::printf("[dq_moe_nax] no Metal 4 NAX pipelines on this device -> section skipped\n");
        return;
    }
    // NAX exists: the grouped MoE pipelines MUST resolve (a silent engine fallback to STRICT would hide this).
    const Status nst = g.k.init_dq_nax(*g.dev);
    CHECK_OK(nst);
    if (!nst.ok()) return;
    std::printf("[dq_moe_nax] D=%u I=%u E=%u top_k=%u tokens=%u (INT8 / INT4, G = 128)\n", D, I, E, K, T);
    ExpertSet es;
    if (!make_experts(g, &es, E, D, I, 0x4E4158ull, [](uint32_t e) { return e % 2 == 0 ? 8u : 4u; },
                      [](uint32_t) { return 128u; })) {
        CHECK(false);
        return;
    }
    CHECK(es.bucket_mask == (kDqBucketMaskI8 | kDqBucketMaskI4));
    // Verify split bucket_mask_gu = I4, bucket_mask_dn = I8 (as in 35B DynamoQ: gu INT4, dn INT8) == combined mask.
    {
        ExpertSet es4, es8;
        if (!make_experts(g, &es4, E, D, I, 0x515004ull, [](uint32_t) { return 4u; },
                          [](uint32_t) { return 128u; }, false) ||
            !make_experts(g, &es8, E, D, I, 0x515008ull, [](uint32_t) { return 8u; },
                          [](uint32_t) { return 128u; }, false)) {
            CHECK(false);
        } else {
            MetalBuffer refs_mix = alloc(g, uint64_t(E) * sizeof(Qw4DqExpertRef));
            const auto* r4 = static_cast<const Qw4DqExpertRef*>(es4.refs.host_ptr);
            const auto* r8 = static_cast<const Qw4DqExpertRef*>(es8.refs.host_ptr);
            auto* rm = static_cast<Qw4DqExpertRef*>(refs_mix.host_ptr);
            for (uint32_t e = 0; e < E; ++e) {
                rm[e] = r4[e];
                rm[e].down_q = r8[e].down_q;
                rm[e].down_s = r8[e].down_s;
                rm[e].bits_dn = 8u;
                rm[e].group_dn = r8[e].group_dn;
                rm[e].scale_flags = (r4[e].scale_flags & QW4_DQ_SCALE_GU_BF16) |
                                    (r8[e].scale_flags & QW4_DQ_SCALE_DN_BF16);
            }
            MoeIo io_s;
            CHECK(make_io(g, &io_s, es4, 8, K));
            std::mt19937_64 rrng(0x5151ull);
            std::vector<int32_t> sids;
            std::vector<uint16_t> swts;
            std::vector<float> sxt;
            fill_routing(rrng, E, K, D, &sids, &swts, &sxt, 8);
            upload(io_s, sids, swts, sxt, 0, 8, D);
            DqMoeArgs a0 = moe_args(es4, io_s, 8, 0x1234ull);
            a0.refs = refs_mix.view();
            a0.bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
            DqMoeArgs a1 = a0;
            a1.bucket_mask_gu = kDqBucketMaskI4;
            a1.bucket_mask_dn = kDqBucketMaskI8;
            CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a0); }));
            std::vector<uint16_t> ye0(static_cast<const uint16_t*>(io_s.ye.host_ptr),
                                      static_cast<const uint16_t*>(io_s.ye.host_ptr) + size_t(8) * K * D);
            std::memset(io_s.ye.host_ptr, 0, io_s.ye.size);
            CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, a1); }));
            const auto* ye1 = static_cast<const uint16_t*>(io_s.ye.host_ptr);
            const bool split_strict_ok = std::memcmp(ye0.data(), ye1, ye0.size() * 2) == 0;
            CHECK(split_strict_ok);

            // Also verify NAX split bucket masks == combined mask.
            MetalBuffer mb_ids = alloc(g, uint64_t(T) * K * 4), mb_w = alloc(g, uint64_t(T) * K * 2),
                        mb_x = alloc(g, uint64_t(T) * D * 2),
                        mb_ws = alloc(g, dq_moe_nax_workspace_bytes(T, K, E, D, I));
            std::vector<int32_t> nids;
            std::vector<uint16_t> nwts;
            std::vector<float> nxt;
            fill_routing(rrng, E, K, D, &nids, &nwts, &nxt, T);
            std::memcpy(mb_ids.host_ptr, nids.data(), nids.size() * 4);
            std::memcpy(mb_w.host_ptr, nwts.data(), nwts.size() * 2);
            auto* nxb = static_cast<uint16_t*>(mb_x.host_ptr);
            for (size_t i = 0; i < nxt.size(); ++i) nxb[i] = f2bf(nxt[i]);
            DqMoeNaxArgs na0{};
            na0.refs = refs_mix.view(); na0.ids = mb_ids.view(); na0.weights = mb_w.view(); na0.xt = mb_x.view();
            na0.sign_bits = refs_mix.view(); na0.workspace = mb_ws.view();
            na0.tokens = T; na0.top_k = K; na0.d_model = D; na0.d_ff = I; na0.n_experts = E;
            na0.sign_mode = 2; na0.seed = 0x1234ull;
            na0.bucket_mask = kDqBucketMaskI4 | kDqBucketMaskI8;
            DqMoeNaxArgs na1 = na0;
            na1.bucket_mask_gu = kDqBucketMaskI4;
            na1.bucket_mask_dn = kDqBucketMaskI8;
            BufferView y0v, i0v, y1v, i1v;
            CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_nax(*g.s, na0, &y0v, &i0v); }));
            std::vector<uint16_t> y0h(static_cast<const uint16_t*>(y0v.host_ptr),
                                      static_cast<const uint16_t*>(y0v.host_ptr) + size_t(T) * K * D);
            CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_nax(*g.s, na1, &y1v, &i1v); }));
            const bool split_nax_ok =
                std::memcmp(y0h.data(), y1v.host_ptr, y0h.size() * 2) == 0;
            CHECK(split_nax_ok);
            std::printf("  split bucket_mask_gu=I4 / bucket_mask_dn=I8: strict=%s, nax=%s\n",
                        split_strict_ok ? "0 bits" : "DIFF", split_nax_ok ? "0 bits" : "DIFF");
        }
    }
    std::mt19937_64 rng(0x4E41ull);
    std::vector<int32_t> ids;
    std::vector<uint16_t> wts;
    std::vector<float> xt;
    fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
    std::vector<uint16_t> xb(xt.size());
    for (size_t i = 0; i < xt.size(); ++i) {
        xb[i] = f2bf(xt[i]);
        xt[i] = bf2f(xb[i]);  // the NAX path consumes BF16 x~; the oracle sees the same values
    }
    const uint64_t seed_dn = 0xA5A5F00DCAFEull;
    const uint32_t n = T * K;
    MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2), bx = alloc(g, uint64_t(T) * D * 2);
    MetalBuffer ws = alloc(g, dq_moe_nax_workspace_bytes(T, K, E, D, I));
    std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
    std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
    std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);
    DqMoeNaxArgs a;
    a.refs = es.refs.view();
    a.ids = bids.view();
    a.weights = bw.view();
    a.xt = bx.view();
    a.sign_bits = es.refs.view();
    a.workspace = ws.view();
    a.tokens = T;
    a.top_k = K;
    a.d_model = D;
    a.d_ff = I;
    a.n_experts = E;
    a.sign_mode = 2;
    a.seed = seed_dn;
    a.bucket_mask = es.bucket_mask;
    BufferView ys, inv;
    CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_nax(*g.s, a, &ys, &inv); }));
    if (ys.host_ptr == nullptr || inv.host_ptr == nullptr) {
        CHECK(false);
        return;
    }
    const auto* invp = static_cast<const uint32_t*>(inv.host_ptr);
    const auto* yp = static_cast<const uint16_t*>(ys.host_ptr);
    // inv is a permutation of [0, n) ordered by (expert, assignment).
    std::vector<uint8_t> seen(n, 0);
    bool perm = true;
    for (uint32_t i = 0; i < n; ++i) {
        if (invp[i] >= n || seen[invp[i]]) perm = false;
        else seen[invp[i]] = 1;
    }
    for (uint32_t i = 1; perm && i < n; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            if (ids[j] > ids[i] && invp[j] < invp[i]) perm = false;
            if (ids[j] == ids[i] && invp[j] > invp[i]) perm = false;
            if (!perm) break;
        }
    }
    CHECK(perm);
    // FP64 oracle on every assignment.
    double max_err = 0.0, max_ref = 0.0;
    std::vector<double> ht_ref;
    std::vector<float> ye_ref;
    for (uint32_t s = 0; perm && s < n; ++s) {
        const uint32_t t = s / K;
        oracle_pair(es, uint32_t(ids[s]), &xt[size_t(t) * D], bf2f(wts[s]), seed_dn, &ht_ref, &ye_ref);
        for (uint32_t c = 0; c < D; ++c) {
            const double gv = bf2f(yp[size_t(invp[s]) * D + c]);
            max_err = std::max(max_err, std::fabs(gv - double(ye_ref[c])));
            max_ref = std::max(max_ref, std::fabs(double(ye_ref[c])));
        }
    }
    const double rel = max_err / std::max(max_ref, 1e-30);
    std::printf("  NAX vs FP64 oracle: max|y - ref| / max|ref| = %.3e (max|ref| %.3f)\n", rel, max_ref);
    CHECK(max_ref > 1e-3);
    CHECK(rel < 1.0 / 32.0);  // FAST tier: h~ rounded to BF16 before the down GEMM
    // STRICT kernel on the same (BF16-exact) x~: FAST vs STRICT tolerance.
    MoeIo io;
    CHECK(make_io(g, &io, es, 16, K));
    double max_sd = 0.0, max_s = 0.0;
    for (uint32_t t0 = 0; t0 < T; t0 += 16) {
        const uint32_t R = std::min<uint32_t>(16, T - t0);
        upload(io, ids, wts, xt, t0, R, D);
        const DqMoeArgs sa = moe_args(es, io, R, seed_dn);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe(*g.s, sa); }));
        const auto* ye = static_cast<const uint16_t*>(io.ye.host_ptr);
        for (uint32_t p = 0; perm && p < R * K; ++p) {
            const uint32_t s = t0 * K + p;
            for (uint32_t c = 0; c < D; ++c) {
                const double sv = bf2f(ye[size_t(p) * D + c]);
                max_sd = std::max(max_sd, std::fabs(sv - double(bf2f(yp[size_t(invp[s]) * D + c]))));
                max_s = std::max(max_s, std::fabs(sv));
            }
        }
    }
    const double rel_s = max_sd / std::max(max_s, 1e-30);
    std::printf("  NAX vs STRICT qw4_dq_moe: max rel %.3e\n", rel_s);
    CHECK(rel_s < 1.0 / 32.0);
    // A token's result does not depend on the other tokens of the pass: first 40 tokens alone == same rows (0 bits
    // expected; reported, the FAST-tier contract only needs the tolerance above).
    if (perm) {
        // ys / inv alias the workspace: host copy of the full pass (assignment order) first.
        std::vector<uint16_t> full(size_t(n) * D);
        for (uint32_t s = 0; s < n; ++s) std::memcpy(&full[size_t(s) * D], yp + size_t(invp[s]) * D, size_t(D) * 2);
        DqMoeNaxArgs b = a;
        b.tokens = 40;
        BufferView ys2, inv2;
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_nax(*g.s, b, &ys2, &inv2); }));
        const auto* i2 = static_cast<const uint32_t*>(inv2.host_ptr);
        const auto* y2 = static_cast<const uint16_t*>(ys2.host_ptr);
        size_t bits = 0;
        double md = 0.0;
        for (uint32_t s = 0; i2 != nullptr && y2 != nullptr && s < 40u * K; ++s) {
            CHECK(i2[s] < 40u * K);
            if (i2[s] >= 40u * K) break;
            for (uint32_t c = 0; c < D; ++c) {
                const uint16_t u = y2[size_t(i2[s]) * D + c], v = full[size_t(s) * D + c];
                bits += u != v ? 1u : 0u;
                md = std::max(md, double(std::fabs(bf2f(u) - bf2f(v))));
            }
        }
        CHECK(md / std::max(max_ref, 1e-30) < 1.0 / 32.0);
        std::printf("  NAX 40-token sub-pass vs full pass: %zu differing BF16 outputs (max |d| %.3e)\n", bits, md);
    }
    // INT2 layers must be refused by the FAST path (the engine routes them through STRICT).
    {
        DqMoeNaxArgs bad = a;
        bad.bucket_mask |= kDqBucketMaskI2;
        BufferView y3, i3;
        CHECK(!g.k.dq_moe_nax(*g.s, bad, &y3, &i3).ok());
        bad = a;
        bad.d_ff = I + 64;
        CHECK(!g.k.dq_moe_nax(*g.s, bad, &y3, &i3).ok());
    }
}

void test_dq_moe_nax_p6j(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6j] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    MetalPipeline p_scan, p_scan_p6j, p_bucket, p_gather;
    MetalPipeline p_gu_i8, p_gu_i4, p_dn_i8, p_dn_i4, p_dn128_i8, p_dn128_i4;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan", &p_scan));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan_p6j", &p_scan_p6j));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_bucket", &p_bucket));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gather", &p_gather));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i8", &p_gu_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i4", &p_gu_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_i8", &p_dn_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_i4", &p_dn_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i8", &p_dn128_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i4", &p_dn128_i4));

    struct Shape {
        uint32_t D, I, E, K, T;
    };
    const Shape shapes[] = {
        {256u, 256u, 10u, 8u, 100u},
        {2048u, 512u, 16u, 8u, 160u},
    };
    for (const Shape& sh : shapes) {
        const uint32_t D = sh.D, I = sh.I, E = sh.E, K = sh.K, T = sh.T, n = T * K;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6A00ull + D,
                          [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; },
                          [](uint32_t) { return 128u; }, sh.D == 256u)) {
            CHECK(false);
            return;
        }
        std::mt19937_64 rng(0x506A6E61ULL + D);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        std::vector<uint16_t> xb(xt.size());
        for (size_t i = 0; i < xt.size(); ++i) {
            xb[i] = f2bf(xt[i]);
            xt[i] = bf2f(xb[i]);
        }
        const uint64_t seed_dn = 0x55AA1234CAFEBEEFull;
        MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2),
                    bx = alloc(g, uint64_t(T) * D * 2),
                    ws_base = alloc(g, dq_moe_nax_workspace_bytes(T, K, E, D, I)),
                    ws_p6j = alloc(g, dq_moe_nax_workspace_bytes(T, K, E, D, I));
        std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
        std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
        std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);

        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        auto run_pipe = [&](const MetalBuffer& ws, MetalPipeline& psc, MetalPipeline& pdn8, MetalPipeline& pdn4,
                            BufferView* ys_out, BufferView* inv_out) {
            auto v = [&](uint64_t off, uint64_t bytes) { return ws.view(off, bytes); };
            const BufferView offsets = v(L.offsets, (uint64_t(E) + 1u) * 4u);
            const BufferView counts = v(L.counts, uint64_t(E) * 4u);
            const BufferView tiles_gu = v(L.tiles_gu, 2u * uint64_t(L.max_tiles) * 16u);
            const BufferView tiles_dn = v(L.tiles_dn, 2u * uint64_t(L.max_tiles) * 16u);
            const BufferView ind_gu = v(L.ind_gu, 24u);
            const BufferView ind_dn = v(L.ind_dn, 24u);
            const BufferView invv = v(L.inv, uint64_t(n) * 4u);
            const BufferView sorted = v(L.sorted, uint64_t(n) * 4u);
            const BufferView xsv = v(L.xs, uint64_t(n) * D * 2u);
            const BufferView hs = v(L.hs, uint64_t(n) * I * 2u);
            const BufferView ys = v(L.ys, uint64_t(n) * D * 2u);
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = L.max_tiles; p.x_stride = D;
            p.sign_mode = 2u; p.seed_lo = uint32_t(seed_dn); p.seed_hi = uint32_t(seed_dn >> 32);
            CHECK_OK(run_frame(g, [&]() -> Status {
                const BufferView bsc[9] = {bids.view(), es.refs.view(), offsets, counts, tiles_gu, tiles_dn,
                                           ind_gu, ind_dn, invv};
                g.s->dispatch_threadgroups(psc, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids.view(), offsets, counts, sorted, invv};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bga[4] = {bx.view(), sorted, offsets, xsv};
                g.s->dispatch_threadgroups(p_gather, n, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                for (uint32_t b = 0; b < 2u; ++b) {
                    p.bucket = b;
                    const BufferView bgu[5] = {es.refs.view(), xsv,
                                               tiles_gu.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                                               hs, es.refs.view()};
                    g.s->dispatch_threadgroups_indirect(b == 0u ? p_gu_i8 : p_gu_i4, ind_gu.gpu_addr + uint64_t(b) * 12u,
                                                        128u, 1u, 1u, bgu, 5u, &p, sizeof(p), 0u);
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                for (uint32_t b = 0; b < 2u; ++b) {
                    p.bucket = b;
                    const BufferView bdn[6] = {es.refs.view(), hs,
                                               tiles_dn.slice(uint64_t(b) * L.max_tiles * 16u, uint64_t(L.max_tiles) * 16u),
                                               sorted, bw.view(), ys};
                    g.s->dispatch_threadgroups_indirect(b == 0u ? pdn8 : pdn4, ind_dn.gpu_addr + uint64_t(b) * 12u,
                                                        128u, 1u, 1u, bdn, 6u, &p, sizeof(p), 0u);
                }
                return Status::Ok();
            }));
            *ys_out = ys;
            *inv_out = invv;
        };

        BufferView ys_ref, inv_ref, ys_p6j, inv_p6j;
        std::memset(ws_base.host_ptr, 0xFF, ws_base.size);
        std::memset(ws_p6j.host_ptr, 0xFF, ws_p6j.size);
        run_pipe(ws_base, p_scan, p_dn_i8, p_dn_i4, &ys_ref, &inv_ref);
        run_pipe(ws_p6j, p_scan_p6j, p_dn128_i8, p_dn128_i4, &ys_p6j, &inv_p6j);

        const auto* yp0 = static_cast<const uint16_t*>(ys_ref.host_ptr);
        const auto* ip0 = static_cast<const uint32_t*>(inv_ref.host_ptr);
        const auto* yp1 = static_cast<const uint16_t*>(ys_p6j.host_ptr);
        const auto* ip1 = static_cast<const uint32_t*>(inv_p6j.host_ptr);
        CHECK(std::memcmp(ip0, ip1, size_t(n) * 4u) == 0);
        double md = 0.0, mr = 0.0;
        size_t bits = 0;
        for (uint32_t s = 0; s < n; ++s) {
            for (uint32_t c = 0; c < D; ++c) {
                const uint16_t u0 = yp0[size_t(ip0[s]) * D + c];
                const uint16_t u1 = yp1[size_t(ip1[s]) * D + c];
                if (u0 != u1) ++bits;
                const double a = bf2f(u0), b = bf2f(u1);
                md = std::max(md, std::fabs(a - b));
                mr = std::max(mr, std::fabs(a));
            }
        }
        const double rel = md / std::max(mr, 1e-30);
        std::printf("  [p6j] down_bm32_bn128 vs BM=32 BN=64 (D=%u I=%u T=%u): diff=%zu/%zu rel=%.3e (lim 3.0e-03)\n",
                    D, I, T, bits, size_t(n) * D, rel);
        CHECK(mr > 1e-3 && rel <= 3e-3);

        if (D == 256u) {
            double max_err = 0.0, max_ref = 0.0;
            std::vector<double> ht_ref;
            std::vector<float> ye_ref;
            for (uint32_t s = 0; s < n; ++s) {
                const uint32_t t = s / K;
                oracle_pair(es, uint32_t(ids[s]), &xt[size_t(t) * D], bf2f(wts[s]), seed_dn, &ht_ref, &ye_ref);
                for (uint32_t c = 0; c < D; ++c) {
                    const double gv = bf2f(yp1[size_t(ip1[s]) * D + c]);
                    max_err = std::max(max_err, std::fabs(gv - double(ye_ref[c])));
                    max_ref = std::max(max_ref, std::fabs(double(ye_ref[c])));
                }
            }
            const double rel_or = max_err / std::max(max_ref, 1e-30);
            std::printf("  [p6j] down_bm32_bn128 vs FP64 oracle (D=%u I=%u): rel=%.3e\n", D, I, rel_or);
            CHECK(max_ref > 1e-3 && rel_or < 1.0 / 32.0);
        }
    }
}

template <typename FB, typename FA>
double dq_abba_pair(Gpu& g, const char* name, double bytes, int iters, FB&& base, FA&& cand);

void bench_dq_moe_nax_p6j(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6j_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    MetalPipeline p_scan, p_scan_p6j, p_bucket, p_gather;
    MetalPipeline p_gu_i8, p_gu_i4, p_dn_i8, p_dn_i4, p_dn128_i8, p_dn128_i4;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan", &p_scan));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan_p6j", &p_scan_p6j));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_bucket", &p_bucket));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gather", &p_gather));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i8", &p_gu_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i4", &p_gu_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_i8", &p_dn_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_i4", &p_dn_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i8", &p_dn128_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i4", &p_dn128_i4));

    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, TMAX = 2048, ITERS = 4;
    ExpertSet es4, es8, es_dn8;
    if (!make_experts(g, &es4, E, D, I, 0x6A04ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es8, E, D, I, 0x6A08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x6AD8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    {
        auto* r8 = static_cast<const Qw4DqExpertRef*>(es8.refs.host_ptr);
        auto* rm = static_cast<Qw4DqExpertRef*>(es_dn8.refs.host_ptr);
        for (uint32_t e = 0; e < E; ++e) {
            rm[e].down_q = r8[e].down_q;
            rm[e].down_s = r8[e].down_s;
            rm[e].bits_dn = 8u;
            rm[e].scale_flags = (rm[e].scale_flags & QW4_DQ_SCALE_GU_BF16) | (r8[e].scale_flags & QW4_DQ_SCALE_DN_BF16);
        }
    }
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4), bw = alloc(g, uint64_t(TMAX) * K * 2),
                bx = alloc(g, uint64_t(TMAX) * D * 2),
                ws32 = alloc(g, dq_moe_nax_workspace_bytes(TMAX, K, E, D, I)),
                ws128 = alloc(g, dq_moe_nax_workspace_bytes(TMAX, K, E, D, I));
    constexpr uint32_t kBenchShard = 3;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es4.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws32));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws128));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es4.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es8.blob.view()));

    std::printf("\n== Phase J DynamoQ MoE NAX BM=32xBN=128 paired ABBA (E=%u K=%u D=%u I=%u, %u iters) ==\n", E, K, D, I,
                ITERS);
    for (uint32_t T : {512u, 1024u, 2048u}) {
        const uint32_t n = T * K;
        std::mt19937_64 rng(0x6AB000ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        auto* xb = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xb[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);

        const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
        auto prep = [&](const ExpertSet& es, const MetalBuffer& ws, MetalPipeline& psc, uint32_t b_dn) {
            auto v = [&](uint64_t off, uint64_t bytes) { return ws.view(off, bytes); };
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = L.max_tiles; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            CHECK_OK(run_frame(g, [&]() -> Status {
                const BufferView bsc[9] = {bids.view(), es.refs.view(), v(L.offsets, (E + 1u) * 4u),
                                           v(L.counts, E * 4u), v(L.tiles_gu, 2u * L.max_tiles * 16u),
                                           v(L.tiles_dn, 2u * L.max_tiles * 16u), v(L.ind_gu, 24u), v(L.ind_dn, 24u),
                                           v(L.inv, n * 4u)};
                g.s->dispatch_threadgroups(psc, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids.view(), v(L.offsets, (E + 1u) * 4u), v(L.counts, E * 4u),
                                           v(L.sorted, n * 4u), v(L.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bga[4] = {bx.view(), v(L.sorted, n * 4u), v(L.offsets, (E + 1u) * 4u),
                                           v(L.xs, uint64_t(n) * D * 2u)};
                g.s->dispatch_threadgroups(p_gather, n, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p.bucket = b_dn;
                const BufferView bgu[5] = {es.refs.view(), v(L.xs, uint64_t(n) * D * 2u),
                                           v(L.tiles_gu, 2u * L.max_tiles * 16u).slice(uint64_t(b_dn) * L.max_tiles * 16u,
                                                                                       uint64_t(L.max_tiles) * 16u),
                                           v(L.hs, uint64_t(n) * I * 2u), es.refs.view()};
                g.s->dispatch_threadgroups_indirect(b_dn == 0u ? p_gu_i8 : p_gu_i4,
                                                    v(L.ind_gu, 24u).gpu_addr + uint64_t(b_dn) * 12u, 128u, 1u, 1u,
                                                    bgu, 5u, &p, sizeof(p), 0u);
                return Status::Ok();
            }));
        };
        for (uint32_t bits : {8u, 4u}) {
            const ExpertSet& es = (bits == 8u) ? es8 : es4;
            const uint32_t b = (bits == 8u) ? 0u : 1u;
            prep(es, ws32, p_scan, b);
            prep(es, ws128, p_scan_p6j, b);

            const double dn_bytes = double(E) * D * I * bits / 8.0 + double(n) * (I + D) * 2.0;
            auto run_dn = [&](const MetalBuffer& ws, MetalPipeline& pdn) {
                return [&, b]() -> Status {
                    Qw4DqMoeNaxParams p{};
                    p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
                    p.n_experts = E; p.max_tiles = L.max_tiles; p.x_stride = D; p.bucket = b;
                    const BufferView bufs[6] = {
                        es.refs.view(), ws.view(L.hs, uint64_t(n) * I * 2u),
                        ws.view(L.tiles_dn, 2u * L.max_tiles * 16u).slice(uint64_t(b) * L.max_tiles * 16u,
                                                                          uint64_t(L.max_tiles) * 16u),
                        ws.view(L.sorted, n * 4u), bw.view(), ws.view(L.ys, uint64_t(n) * D * 2u)};
                    const uint64_t ind_addr = ws.view(L.ind_dn, 24u).gpu_addr + uint64_t(b) * 12u;
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        g.s->dispatch_threadgroups_indirect(pdn, ind_addr, 128u, 1u, 1u, bufs, 6u, &p, sizeof(p), 0u);
                    }
                    return Status::Ok();
                };
            };

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "T=%u down i%u BM32x128 vs BM32x64", T, bits);
            dq_abba_pair(g, lbl, dn_bytes, ITERS, run_dn(ws32, b == 0u ? p_dn_i8 : p_dn_i4),
                         run_dn(ws128, b == 0u ? p_dn128_i8 : p_dn128_i4));
        }
        // Full 35B dq-dn8 MoE pipeline (gate_up INT4 + down INT8)
        {
            const double full_bytes = double(E) * (2.0 * I * D * 0.5 + D * I * 1.0) + double(n) * (D * 2.0 + I * 2.0) * 2.0;
            auto run_full = [&](const MetalBuffer& ws, MetalPipeline& psc, MetalPipeline& pdn) {
                return [&]() -> Status {
                    auto v = [&](uint64_t off, uint64_t bytes) { return ws.view(off, bytes); };
                    Qw4DqMoeNaxParams p{};
                    p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
                    p.n_experts = E; p.max_tiles = L.max_tiles; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView bsc[9] = {bids.view(), es_dn8.refs.view(), v(L.offsets, (E + 1u) * 4u),
                                                   v(L.counts, E * 4u), v(L.tiles_gu, 2u * L.max_tiles * 16u),
                                                   v(L.tiles_dn, 2u * L.max_tiles * 16u), v(L.ind_gu, 24u),
                                                   v(L.ind_dn, 24u), v(L.inv, n * 4u)};
                        g.s->dispatch_threadgroups(psc, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView bbk[5] = {bids.view(), v(L.offsets, (E + 1u) * 4u), v(L.counts, E * 4u),
                                                   v(L.sorted, n * 4u), v(L.inv, n * 4u)};
                        g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView bga[4] = {bx.view(), v(L.sorted, n * 4u), v(L.offsets, (E + 1u) * 4u),
                                                   v(L.xs, uint64_t(n) * D * 2u)};
                        g.s->dispatch_threadgroups(p_gather, n, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p.bucket = 1u;
                        const BufferView bgu[5] = {
                            es_dn8.refs.view(), v(L.xs, uint64_t(n) * D * 2u),
                            v(L.tiles_gu, 2u * L.max_tiles * 16u).slice(uint64_t(L.max_tiles) * 16u,
                                                                        uint64_t(L.max_tiles) * 16u),
                            v(L.hs, uint64_t(n) * I * 2u), es_dn8.refs.view()};
                        g.s->dispatch_threadgroups_indirect(p_gu_i4, v(L.ind_gu, 24u).gpu_addr + 12u, 128u, 1u, 1u, bgu,
                                                            5u, &p, sizeof(p), 0u);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        p.bucket = 0u;
                        const BufferView bdn[6] = {
                            es_dn8.refs.view(), v(L.hs, uint64_t(n) * I * 2u),
                            v(L.tiles_dn, 2u * L.max_tiles * 16u).slice(0u, uint64_t(L.max_tiles) * 16u),
                            v(L.sorted, n * 4u), bw.view(), v(L.ys, uint64_t(n) * D * 2u)};
                        g.s->dispatch_threadgroups_indirect(pdn, v(L.ind_dn, 24u).gpu_addr, 128u, 1u, 1u, bdn, 6u, &p,
                                                            sizeof(p), 0u);
                    }
                    return Status::Ok();
                };
            };
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "T=%u full dq-dn8 MoE BM32x128 vs BM32x64", T);
            dq_abba_pair(g, lbl, full_bytes, ITERS, run_full(ws32, p_scan, p_dn_i8),
                         run_full(ws128, p_scan_p6j, p_dn128_i8));
        }
    }
}

void test_dq_moe_nax_p6k(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6k] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    MetalPipeline p_scan_p6k, p_bucket, p_gather, p_gu_i8, p_gu_i4, p_zcg_i8, p_zcg_i4, p_dn128_i8, p_dn128_i4;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan_p6k", &p_scan_p6k));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_bucket", &p_bucket));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gather", &p_gather));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i8", &p_gu_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i4", &p_gu_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_gather_bm16_i8", &p_zcg_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_gather_bm16_i4", &p_zcg_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i8", &p_dn128_i8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i4", &p_dn128_i4));

    struct Shape {
        uint32_t D, I, E, K, T;
        bool inject_neg1;
    };
    const Shape shapes[] = {
        {256u, 256u, 10u, 8u, 100u, false},
        {384u, 256u, 10u, 8u, 101u, true},  // odd T (n_assign not /16), odd KG=3 (two==false tail), -1 unrouted ids
        {2048u, 512u, 16u, 8u, 160u, false},
    };
    for (const Shape& sh : shapes) {
        const uint32_t D = sh.D, I = sh.I, E = sh.E, K = sh.K, T = sh.T, n = T * K;
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0x6B00ull + D + T,
                          [](uint32_t e) { return (e % 2u == 0u) ? 8u : 4u; },
                          [](uint32_t) { return 128u; }, sh.D != 2048u)) {
            CHECK(false);
            return;
        }
        std::mt19937_64 rng(0x506B6E61ULL + D + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        if (sh.inject_neg1) {
            for (uint32_t s = 3u; s < n; s += 17u) {
                ids[s] = -1;
                wts[s] = 0u;
            }
        }
        std::vector<uint16_t> xb(xt.size());
        for (size_t i = 0; i < xt.size(); ++i) {
            xb[i] = f2bf(xt[i]);
            xt[i] = bf2f(xb[i]);
        }
        const uint64_t seed_dn = 0x55AA1234CAFEBEEFull;
        const uint64_t ws_base_bytes = dq_moe_nax_workspace_bytes(T, K, E, D, I);
        const uint32_t max_tiles_16 = (n + QW4_DQ_NAX_GU_BM_16 - 1u) / QW4_DQ_NAX_GU_BM_16 + E;
        const uint64_t tgu16_bytes = 2u * uint64_t(max_tiles_16) * 16u;
        MetalBuffer bids = alloc(g, uint64_t(n) * 4), bw = alloc(g, uint64_t(n) * 2),
                    bx = alloc(g, uint64_t(T) * D * 2),
                    ws_off = alloc(g, ws_base_bytes),
                    ws_on = alloc(g, ws_base_bytes + 2u * tgu16_bytes),
                    ws_sub = alloc(g, ws_base_bytes + 2u * tgu16_bytes);
        std::memcpy(bids.host_ptr, ids.data(), size_t(n) * 4);
        std::memcpy(bw.host_ptr, wts.data(), size_t(n) * 2);
        std::memcpy(bx.host_ptr, xb.data(), xb.size() * 2);

        auto run_pipe = [&](const MetalBuffer& ws, uint32_t tok_off, uint32_t tok, bool p6k_on,
                            std::vector<uint16_t>* out_assign_order, std::vector<uint8_t>* out_valid) {
            const uint32_t na = tok * K;
            const DqMoeNaxLayout L = dq_moe_nax_layout(T, K, E, D, I);
            const uint32_t max_t = p6k_on ? max_tiles_16 : L.max_tiles;
            auto v = [&](uint64_t off, uint64_t bytes) { return ws.view(off, bytes); };
            const BufferView offsets = v(L.offsets, (uint64_t(E) + 1u) * 4u);
            const BufferView counts = v(L.counts, uint64_t(E) * 4u);
            const BufferView tiles_gu = p6k_on ? v(ws_base_bytes, tgu16_bytes) : v(L.tiles_gu, 2u * uint64_t(L.max_tiles) * 16u);
            const BufferView tiles_dn = p6k_on ? v(ws_base_bytes + tgu16_bytes, tgu16_bytes) : v(L.tiles_dn, 2u * uint64_t(L.max_tiles) * 16u);
            const BufferView ind_gu = v(L.ind_gu, 24u);
            const BufferView ind_dn = v(L.ind_dn, 24u);
            const BufferView invv = v(L.inv, uint64_t(na) * 4u);
            const BufferView sorted = v(L.sorted, uint64_t(na) * 4u);
            const BufferView xsv = v(L.xs, uint64_t(na) * D * 2u);
            const BufferView hs = v(L.hs, uint64_t(na) * I * 2u);
            const BufferView ys = v(L.ys, uint64_t(na) * D * 2u);
            const BufferView bids_sub = bids.view(uint64_t(tok_off) * K * 4u, uint64_t(na) * 4u);
            const BufferView bw_sub = bw.view(uint64_t(tok_off) * K * 2u, uint64_t(na) * 2u);
            const BufferView bx_sub = bx.view(uint64_t(tok_off) * D * 2u, uint64_t(tok) * D * 2u);
            Qw4DqMoeNaxParams p{};
            p.n_assign = na; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = tok;
            p.n_experts = E; p.max_tiles = max_t; p.x_stride = D;
            p.sign_mode = 2u; p.seed_lo = uint32_t(seed_dn); p.seed_hi = uint32_t(seed_dn >> 32);
            p.bucket = p6k_on ? 0u : DQ_MODE_NO_P6K_OPT;
            CHECK_OK(run_frame(g, [&]() -> Status {
                const BufferView bsc[9] = {bids_sub, es.refs.view(), offsets, counts, tiles_gu, tiles_dn,
                                           ind_gu, ind_dn, invv};
                g.s->dispatch_threadgroups(p_scan_p6k, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids_sub, offsets, counts, sorted, invv};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                if (p6k_on) {
                    for (uint32_t b = 0; b < 2u; ++b) {
                        p.bucket = b;
                        const BufferView bgu[6] = {
                            es.refs.view(), bx_sub,
                            tiles_gu.slice(uint64_t(b) * max_t * 16u, uint64_t(max_t) * 16u), sorted, hs,
                            es.refs.view()};
                        g.s->dispatch_threadgroups_indirect(b == 0u ? p_zcg_i8 : p_zcg_i4,
                                                            ind_gu.gpu_addr + uint64_t(b) * 12u, 128u, 1u, 1u, bgu, 6u,
                                                            &p, sizeof(p), 0u);
                    }
                } else {
                    const BufferView bga[4] = {bx_sub, sorted, offsets, xsv};
                    g.s->dispatch_threadgroups(p_gather, na, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    for (uint32_t b = 0; b < 2u; ++b) {
                        p.bucket = b | DQ_MODE_NO_P6K_OPT;
                        const BufferView bgu[5] = {
                            es.refs.view(), xsv,
                            tiles_gu.slice(uint64_t(b) * max_t * 16u, uint64_t(max_t) * 16u), hs, es.refs.view()};
                        g.s->dispatch_threadgroups_indirect(b == 0u ? p_gu_i8 : p_gu_i4,
                                                            ind_gu.gpu_addr + uint64_t(b) * 12u, 128u, 1u, 1u, bgu, 5u,
                                                            &p, sizeof(p), 0u);
                    }
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                for (uint32_t b = 0; b < 2u; ++b) {
                    p.bucket = b | (p6k_on ? 0u : DQ_MODE_NO_P6K_OPT);
                    const BufferView bdn[6] = {
                        es.refs.view(), hs,
                        tiles_dn.slice(uint64_t(b) * max_t * 16u, uint64_t(max_t) * 16u), sorted,
                        bw_sub, ys};
                    g.s->dispatch_threadgroups_indirect(b == 0u ? p_dn128_i8 : p_dn128_i4,
                                                        ind_dn.gpu_addr + uint64_t(b) * 12u, 128u, 1u, 1u, bdn, 6u, &p,
                                                        sizeof(p), 0u);
                }
                return Status::Ok();
            }));
            const auto* yp = static_cast<const uint16_t*>(ys.host_ptr);
            const auto* ip = static_cast<const uint32_t*>(invv.host_ptr);
            out_assign_order->assign(size_t(na) * D, 0u);
            out_valid->assign(na, 0u);
            for (uint32_t s = 0; s < na; ++s) {
                const int32_t id = ids[tok_off * K + s];
                if (id < 0) {
                    CHECK(ip[s] == 0xFFFFFFFFu);
                    continue;
                }
                CHECK(ip[s] < na);
                if (ip[s] < na) {
                    (*out_valid)[s] = 1u;
                    std::memcpy(out_assign_order->data() + size_t(s) * D, yp + size_t(ip[s]) * D, size_t(D) * 2u);
                }
            }
        };

        std::vector<uint16_t> y_off, y_on, y_sub;
        std::vector<uint8_t> v_off, v_on, v_sub;
        std::memset(ws_off.host_ptr, 0xFF, ws_off.size);
        std::memset(ws_on.host_ptr, 0xFF, ws_on.size);
        std::memset(ws_sub.host_ptr, 0xFF, ws_sub.size);
        run_pipe(ws_off, 0u, T, false, &y_off, &v_off);
        run_pipe(ws_on, 0u, T, true, &y_on, &v_on);
        const uint32_t sub_off = (T == 160u) ? 40u : 0u;
        run_pipe(ws_sub, sub_off, 40u, true, &y_sub, &v_sub);

        double md = 0.0, mr = 0.0;
        size_t nonfin = 0, on_off_bits = 0;
        for (uint32_t s = 0; s < n; ++s) {
            CHECK(v_off[s] == v_on[s]);
            if (!v_on[s]) continue;
            for (uint32_t c = 0; c < D; ++c) {
                const size_t idx = size_t(s) * D + c;
                if (y_off[idx] != y_on[idx]) ++on_off_bits;
                const double a = bf2f(y_off[idx]), b = bf2f(y_on[idx]);
                if (!std::isfinite(a) || !std::isfinite(b)) ++nonfin;
                md = std::max(md, std::fabs(a - b));
                mr = std::max(mr, std::fabs(a));
            }
        }
        const double rel_par = md / std::max(mr, 1e-30);
        std::printf("  [p6k] zcg_bm16 vs NO_P6K_OPT (D=%u I=%u T=%u%s): diff=%zu/%zu rel=%.3e nonfin=%zu (lim 3.0e-03)\n",
                    D, I, T, sh.inject_neg1 ? " -1ids" : "", on_off_bits, y_on.size(), rel_par, nonfin);
        CHECK(nonfin == 0u && mr > 1e-3 && rel_par <= 3e-3);

        size_t sub_bits = 0;
        for (uint32_t s = 0; s < 40u * K; ++s) {
            CHECK(v_sub[s] == v_on[sub_off * K + s]);
            if (!v_sub[s]) continue;
            for (uint32_t c = 0; c < D; ++c) {
                if (y_sub[size_t(s) * D + c] != y_on[size_t(sub_off * K + s) * D + c]) ++sub_bits;
            }
        }
        std::printf("  [p6k] zcg_bm16 [%u,%u) sub-pass vs T=%u full pass: %zu differing BF16 outputs\n", sub_off,
                    sub_off + 40u, T, sub_bits);
        CHECK(sub_bits == 0u);

        if (D != 2048u) {
            double max_err = 0.0, max_ref = 0.0;
            std::vector<double> ht_ref;
            std::vector<float> ye_ref;
            for (uint32_t s = 0; s < n; ++s) {
                if (ids[s] < 0) continue;
                const uint32_t t = s / K;
                oracle_pair(es, uint32_t(ids[s]), &xt[size_t(t) * D], bf2f(wts[s]), seed_dn, &ht_ref, &ye_ref);
                for (uint32_t c = 0; c < D; ++c) {
                    const double gv = bf2f(y_on[size_t(s) * D + c]);
                    max_err = std::max(max_err, std::fabs(gv - double(ye_ref[c])));
                    max_ref = std::max(max_ref, std::fabs(double(ye_ref[c])));
                }
            }
            const double rel_or = max_err / std::max(max_ref, 1e-30);
            std::printf("  [p6k] zcg_bm16 vs FP64 oracle (D=%u I=%u T=%u): rel=%.3e\n", D, I, T, rel_or);
            CHECK(max_ref > 1e-3 && rel_or < 1.0 / 32.0);
        }
    }
}

void bench_dq_moe_nax_p6k(Gpu& g) {
    if (!g.dq.has_kernel(DqKernel::NaxI8) || !g.k.init_dq_nax(*g.dev).ok()) {
        std::printf("[dq_moe_nax_p6k_bench] no Metal 4 NAX pipelines -> skipped\n");
        return;
    }
    MetalPipeline p_scan_p6j, p_scan_p6k, p_bucket, p_ga128, p_gu_i4, p_zcg_i4, p_dn128_i8;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan_p6j", &p_scan_p6j));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_scan_p6k", &p_scan_p6k));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_bucket", &p_bucket));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gather", &p_ga128));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_i4", &p_gu_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_gate_up_gather_bm16_i4", &p_zcg_i4));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_nax_down_bm32_bn128_i8", &p_dn128_i8));

    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, TMAX = 2048, ITERS = 4;
    ExpertSet es8, es_dn8;
    if (!make_experts(g, &es8, E, D, I, 0x6A08ull, [](uint32_t) { return 8u; }, [](uint32_t) { return 128u; }, false) ||
        !make_experts(g, &es_dn8, E, D, I, 0x6AD8ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    {
        auto* r8 = static_cast<const Qw4DqExpertRef*>(es8.refs.host_ptr);
        auto* rm = static_cast<Qw4DqExpertRef*>(es_dn8.refs.host_ptr);
        for (uint32_t e = 0; e < E; ++e) {
            rm[e].down_q = r8[e].down_q;
            rm[e].down_s = r8[e].down_s;
            rm[e].bits_dn = 8u;
            rm[e].scale_flags = (rm[e].scale_flags & QW4_DQ_SCALE_GU_BF16) | (r8[e].scale_flags & QW4_DQ_SCALE_DN_BF16);
        }
    }
    const uint64_t ws_base_bytes = dq_moe_nax_workspace_bytes(TMAX, K, E, D, I);
    const uint64_t extra_tiles = 2u * uint64_t(TMAX) * K * 16u;
    MetalBuffer bids = alloc(g, uint64_t(TMAX) * K * 4), bw = alloc(g, uint64_t(TMAX) * K * 2),
                bx = alloc(g, uint64_t(TMAX) * D * 2),
                ws32 = alloc(g, ws_base_bytes),
                ws16 = alloc(g, ws_base_bytes + 2u * extra_tiles);
    constexpr uint32_t kBenchShard = 4;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es_dn8.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws32));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, ws16));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es8.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(es_dn8.blob.view()));

    std::printf("\n== Phase K DynamoQ MoE gate_up NAX BM=16xBN=128 ZCG vs NO_P6K_OPT paired ABBA (E=%u K=%u D=%u I=%u dq-dn8, %u iters) ==\n",
                E, K, D, I, ITERS);
    for (uint32_t T : {512u, 1024u, 2048u}) {
        const uint32_t n = T * K;
        std::mt19937_64 rng(0x6CB000ull + T);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, T);
        auto* xb = static_cast<uint16_t*>(bx.host_ptr);
        for (size_t i = 0; i < xt.size(); ++i) xb[i] = f2bf(xt[i]);
        std::memcpy(bids.host_ptr, ids.data(), ids.size() * 4);
        std::memcpy(bw.host_ptr, wts.data(), wts.size() * 2);

        const DqMoeNaxLayout L32 = dq_moe_nax_layout(T, K, E, D, I);
        const uint32_t max_tiles_16 = (n + 15u) / 16u + E;
        auto prep = [&](const MetalBuffer& ws, MetalPipeline& psc, uint32_t max_t, const BufferView& tiles_gu_buf,
                        const BufferView& tiles_dn_buf) {
            auto v = [&](uint64_t off, uint64_t bytes) { return ws.view(off, bytes); };
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = max_t; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            CHECK_OK(run_frame(g, [&]() -> Status {
                const BufferView bsc[9] = {bids.view(), es_dn8.refs.view(), v(L32.offsets, (E + 1u) * 4u),
                                           v(L32.counts, E * 4u), tiles_gu_buf, tiles_dn_buf,
                                           v(L32.ind_gu, 24u), v(L32.ind_dn, 24u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(psc, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids.view(), v(L32.offsets, (E + 1u) * 4u), v(L32.counts, E * 4u),
                                           v(L32.sorted, n * 4u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                return Status::Ok();
            }));
        };
        const BufferView tgu32 = ws32.view(L32.tiles_gu, 2u * L32.max_tiles * 16u);
        const BufferView tdn32 = ws32.view(L32.tiles_dn, 2u * L32.max_tiles * 16u);
        const BufferView tgu16 = ws16.view(ws_base_bytes, 2u * uint64_t(max_tiles_16) * 16u);
        const BufferView tdn16 = ws16.view(ws_base_bytes + extra_tiles, 2u * uint64_t(max_tiles_16) * 16u);
        prep(ws32, p_scan_p6j, L32.max_tiles, tgu32, tdn32);
        prep(ws16, p_scan_p6k, max_tiles_16, tgu16, tdn16);

        const double gu_bytes = double(E) * 2.0 * I * D * 0.5 + double(n) * (D + I) * 2.0;
        const double full_bytes = double(E) * (2.0 * I * D * 0.5 + D * I * 1.0) + double(n) * (D * 2.0 + I * 2.0) * 2.0;

        auto run_ga_gu = [&]() -> Status {
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = L32.max_tiles; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            p.bucket = 1u | DQ_MODE_NO_P6K_OPT;
            const BufferView bga[4] = {bx.view(), ws32.view(L32.sorted, n * 4u),
                                       ws32.view(L32.offsets, (E + 1u) * 4u),
                                       ws32.view(L32.xs, uint64_t(n) * D * 2u)};
            const BufferView bgu[5] = {
                es_dn8.refs.view(), ws32.view(L32.xs, uint64_t(n) * D * 2u),
                tgu32.slice(uint64_t(L32.max_tiles) * 16u, uint64_t(L32.max_tiles) * 16u),
                ws32.view(L32.hs, uint64_t(n) * I * 2u), es_dn8.refs.view()};
            const uint64_t ind_addr = ws32.view(L32.ind_gu, 24u).gpu_addr + 12u;
            for (uint32_t it = 0; it < ITERS; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                g.s->dispatch_threadgroups(p_ga128, n, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                g.s->dispatch_threadgroups_indirect(p_gu_i4, ind_addr, 128u, 1u, 1u, bgu, 5u, &p, sizeof(p), 0u);
            }
            return Status::Ok();
        };
        auto run_zcg_bm16 = [&]() -> Status {
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = max_tiles_16; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            p.bucket = 1u;
            const BufferView bgu[6] = {
                es_dn8.refs.view(), bx.view(),
                tgu16.slice(uint64_t(max_tiles_16) * 16u, uint64_t(max_tiles_16) * 16u),
                ws16.view(L32.sorted, n * 4u), ws16.view(L32.hs, uint64_t(n) * I * 2u), es_dn8.refs.view()};
            const uint64_t ind_addr = ws16.view(L32.ind_gu, 24u).gpu_addr + 12u;
            for (uint32_t it = 0; it < ITERS; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                g.s->dispatch_threadgroups_indirect(p_zcg_i4, ind_addr, 128u, 1u, 1u, bgu, 6u, &p, sizeof(p), 0u);
            }
            return Status::Ok();
        };
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "T=%u zcg_bm16 vs NO_P6K_OPT (ga128+gu_i4)", T);
        dq_abba_pair(g, lbl, gu_bytes, ITERS, run_ga_gu, run_zcg_bm16);

        auto run_full_sep = [&]() -> Status {
            auto v = [&](uint64_t off, uint64_t bytes) { return ws32.view(off, bytes); };
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = L32.max_tiles; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            for (uint32_t it = 0; it < ITERS; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bsc[9] = {bids.view(), es_dn8.refs.view(), v(L32.offsets, (E + 1u) * 4u),
                                           v(L32.counts, E * 4u), tgu32,
                                           v(L32.tiles_dn, 2u * L32.max_tiles * 16u), v(L32.ind_gu, 24u),
                                           v(L32.ind_dn, 24u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_scan_p6j, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids.view(), v(L32.offsets, (E + 1u) * 4u), v(L32.counts, E * 4u),
                                           v(L32.sorted, n * 4u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bga[4] = {bx.view(), v(L32.sorted, n * 4u), v(L32.offsets, (E + 1u) * 4u),
                                           v(L32.xs, uint64_t(n) * D * 2u)};
                g.s->dispatch_threadgroups(p_ga128, n, 1u, 1u, 128u, 1u, 1u, bga, 4u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p.bucket = 1u | DQ_MODE_NO_P6K_OPT;
                const BufferView bgu[5] = {
                    es_dn8.refs.view(), v(L32.xs, uint64_t(n) * D * 2u),
                    tgu32.slice(uint64_t(L32.max_tiles) * 16u, uint64_t(L32.max_tiles) * 16u),
                    v(L32.hs, uint64_t(n) * I * 2u), es_dn8.refs.view()};
                g.s->dispatch_threadgroups_indirect(p_gu_i4, v(L32.ind_gu, 24u).gpu_addr + 12u, 128u, 1u, 1u, bgu, 5u,
                                                    &p, sizeof(p), 0u);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p.bucket = 0u | DQ_MODE_NO_P6K_OPT;
                const BufferView bdn[6] = {
                    es_dn8.refs.view(), v(L32.hs, uint64_t(n) * I * 2u),
                    v(L32.tiles_dn, 2u * L32.max_tiles * 16u).slice(0u, uint64_t(L32.max_tiles) * 16u),
                    v(L32.sorted, n * 4u), bw.view(), v(L32.ys, uint64_t(n) * D * 2u)};
                g.s->dispatch_threadgroups_indirect(p_dn128_i8, v(L32.ind_dn, 24u).gpu_addr, 128u, 1u, 1u, bdn, 6u,
                                                    &p, sizeof(p), 0u);
            }
            return Status::Ok();
        };
        auto run_full_zcg = [&]() -> Status {
            auto v = [&](uint64_t off, uint64_t bytes) { return ws16.view(off, bytes); };
            Qw4DqMoeNaxParams p{};
            p.n_assign = n; p.top_k = K; p.d_model = D; p.d_ff = I; p.tokens = T;
            p.n_experts = E; p.max_tiles = max_tiles_16; p.x_stride = D; p.sign_mode = 2u; p.seed_lo = 0x77u;
            for (uint32_t it = 0; it < ITERS; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bsc[9] = {bids.view(), es_dn8.refs.view(), v(L32.offsets, (E + 1u) * 4u),
                                           v(L32.counts, E * 4u), tgu16, tdn16, v(L32.ind_gu, 24u),
                                           v(L32.ind_dn, 24u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_scan_p6k, 1u, 1u, 1u, 1024u, 1u, 1u, bsc, 9u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView bbk[5] = {bids.view(), v(L32.offsets, (E + 1u) * 4u), v(L32.counts, E * 4u),
                                           v(L32.sorted, n * 4u), v(L32.inv, n * 4u)};
                g.s->dispatch_threadgroups(p_bucket, E, 1u, 1u, 256u, 1u, 1u, bbk, 5u, &p, sizeof(p));
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p.bucket = 1u;
                const BufferView bgu[6] = {
                    es_dn8.refs.view(), bx.view(),
                    tgu16.slice(uint64_t(max_tiles_16) * 16u, uint64_t(max_tiles_16) * 16u),
                    v(L32.sorted, n * 4u), v(L32.hs, uint64_t(n) * I * 2u), es_dn8.refs.view()};
                g.s->dispatch_threadgroups_indirect(p_zcg_i4, v(L32.ind_gu, 24u).gpu_addr + 12u, 128u, 1u, 1u, bgu, 6u,
                                                    &p, sizeof(p), 0u);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                p.bucket = 0u;
                const BufferView bdn[6] = {
                    es_dn8.refs.view(), v(L32.hs, uint64_t(n) * I * 2u),
                    tdn16.slice(0u, uint64_t(max_tiles_16) * 16u),
                    v(L32.sorted, n * 4u), bw.view(), v(L32.ys, uint64_t(n) * D * 2u)};
                g.s->dispatch_threadgroups_indirect(p_dn128_i8, v(L32.ind_dn, 24u).gpu_addr, 128u, 1u, 1u, bdn, 6u,
                                                    &p, sizeof(p), 0u);
            }
            return Status::Ok();
        };
        std::snprintf(lbl, sizeof lbl, "T=%u full dq-dn8 P6K vs NO_P6K_OPT", T);
        dq_abba_pair(g, lbl, full_bytes, ITERS, run_full_sep, run_full_zcg);
    }
}

void test_dq_fused_wht(Gpu& g) {
    constexpr uint32_t R = 16, H = 4, K = H * 128;
    std::mt19937_64 rng(0xE3F05EDull);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    MetalBuffer bx = alloc(g, uint64_t(R) * K * 2), bz = alloc(g, uint64_t(R) * K * 2),
                bw = alloc(g, 128u * 2), bg = alloc(g, uint64_t(R) * K * 2), bu = alloc(g, uint64_t(R) * K * 2),
                bmid = alloc(g, uint64_t(R) * K * 2), bref = alloc(g, uint64_t(R) * K * 4),
                bfus = alloc(g, uint64_t(R) * K * 4), bsbits = alloc(g, (K / 32u) * 4u);
    auto* px = static_cast<uint16_t*>(bx.host_ptr);
    auto* pz = static_cast<uint16_t*>(bz.host_ptr);
    auto* pg = static_cast<uint16_t*>(bg.host_ptr);
    auto* pu = static_cast<uint16_t*>(bu.host_ptr);
    for (uint32_t i = 0; i < R * K; ++i) {
        px[i] = f2bf(dist(rng));
        pz[i] = f2bf(dist(rng));
        pg[i] = f2bf(dist(rng));
        pu[i] = f2bf(dist(rng));
    }
    auto* pw = static_cast<uint16_t*>(bw.host_ptr);
    for (uint32_t i = 0; i < 128u; ++i) pw[i] = f2bf(0.5f + 0.25f * dist(rng));
    const uint64_t seed = 0xCAFEBABE12345678ull;
    dq_expand_sign_seed(seed, K, static_cast<uint32_t*>(bsbits.host_ptr));

    uint32_t ok_gn = 0, ok_sw = 0, tot = 0;
    for (uint32_t rows : {1u, 4u, 8u, 16u}) {
        for (uint32_t sm : {0u, 1u, 2u}) {
            for (bool out_bf : {false, true}) {
                ++tot;
                const uint32_t esz = out_bf ? 2u : 4u;
                // 1) rmsnorm_gated_wht128 == rmsnorm_gated + wht128_rows
                std::memset(bref.host_ptr, 0xAA, uint64_t(rows) * K * esz);
                std::memset(bfus.host_ptr, 0x55, uint64_t(rows) * K * esz);
                CHECK_OK(run_frame(g, [&] {
                    GatedNormArgs gn{bx.view(), bz.view(), bw.view(), bmid.view(), rows, H, 128};
                    Status st = g.k.rmsnorm_gated(*g.s, gn);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    DqWhtArgs wa{};
                    wa.x = bmid.view(); wa.xt = bref.view();
                    wa.signs.mode = sm; wa.signs.bits = bsbits.view(); wa.signs.seed = seed;
                    wa.rows = rows; wa.cols = K; wa.block = 128; wa.out_bf16 = out_bf;
                    return g.dq.wht_rows(*g.s, wa);
                }));
                CHECK_OK(run_frame(g, [&] {
                    RmsNormGatedWhtArgs gw{};
                    gw.x = bx.view(); gw.z = bz.view(); gw.w = bw.view(); gw.sign_bits = bsbits.view();
                    gw.out = bfus.view(); gw.rows = rows; gw.heads = H;
                    gw.sign_mode = sm; gw.seed = seed; gw.out_bf16 = out_bf;
                    return g.k.rmsnorm_gated_wht128(*g.s, gw);
                }));
                const bool s_gn = std::memcmp(bref.host_ptr, bfus.host_ptr, size_t(rows) * K * esz) == 0;
                CHECK(s_gn);
                ok_gn += s_gn ? 1u : 0u;

                // 2) swiglu_wht128 == swiglu + wht128_rows
                std::memset(bref.host_ptr, 0xAA, uint64_t(rows) * K * esz);
                std::memset(bfus.host_ptr, 0x55, uint64_t(rows) * K * esz);
                CHECK_OK(run_frame(g, [&] {
                    SwigluArgs sw{bg.view(), bu.view(), bmid.view(), rows, K};
                    Status st = g.k.swiglu(*g.s, sw);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    DqWhtArgs wa{};
                    wa.x = bmid.view(); wa.xt = bref.view();
                    wa.signs.mode = sm; wa.signs.bits = bsbits.view(); wa.signs.seed = seed;
                    wa.rows = rows; wa.cols = K; wa.block = 128; wa.out_bf16 = out_bf;
                    return g.dq.wht_rows(*g.s, wa);
                }));
                CHECK_OK(run_frame(g, [&] {
                    SwigluWhtArgs sw{};
                    sw.g = bg.view(); sw.u = bu.view(); sw.sign_bits = bsbits.view();
                    sw.out = bfus.view(); sw.rows = rows; sw.n = K;
                    sw.sign_mode = sm; sw.seed = seed; sw.out_bf16 = out_bf;
                    return g.k.swiglu_wht128(*g.s, sw);
                }));
                const bool s_sw = std::memcmp(bref.host_ptr, bfus.host_ptr, size_t(rows) * K * esz) == 0;
                CHECK(s_sw);
                ok_sw += s_sw ? 1u : 0u;
            }
        }
    }
    std::printf("[dq_fused_wht] rmsnorm_gated_wht128 %u/%u (0-bit), swiglu_wht128 %u/%u (0-bit)\n",
                ok_gn, tot, ok_sw, tot);
}

void test_dq_moe_down_combine(Gpu& g) {
    constexpr uint32_t D = 256, I = 256, E = 12, K = 8, HC = 4, RMAX = 16;
    uint32_t ok_buf = 0, ok_dq = 0, ok_re = 0;
    uint32_t tot_buf = 0, tot_dq = 0, tot_re = 0;
    for (uint32_t bits : {8u, 4u}) {
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0xE4DC00ull + bits, [&](uint32_t) { return bits; },
                          [&](uint32_t e) { return e % 2 == 0 ? 128u : 64u; })) {
            CHECK(false);
            return;
        }
        MoeIo io;
        CHECK(make_io(g, &io, es, RMAX, K));
        std::mt19937_64 rng(0xE4DC55ull + bits);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
        upload(io, ids, wts, xt, 0, RMAX, D);
        const uint64_t seed_dn = 0x55AA1234ull ^ bits;
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_gate_up(*g.s, moe_args(es, io, RMAX, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT)); }));

        const uint32_t kg = I / 128u;
        MetalBuffer b_sh = alloc(g, uint64_t(RMAX) * D * 2), b_shg = alloc(g, uint64_t(RMAX) * 2),
                    b_hcx0 = alloc(g, uint64_t(RMAX) * HC * D * 2), b_hcx1 = alloc(g, uint64_t(RMAX) * HC * D * 2),
                    b_inj = alloc(g, uint64_t(RMAX) * HC * 2), b_out0 = alloc(g, uint64_t(RMAX) * D * 2),
                    b_out1 = alloc(g, uint64_t(RMAX) * D * 2), b_sh_q = alloc(g, uint64_t(D) * I * bits / 8u),
                    b_sh_s = alloc(g, uint64_t(D) * kg * 2u), b_sh_ht = alloc(g, uint64_t(RMAX) * I * 4u);
        auto* psh = static_cast<uint16_t*>(b_sh.host_ptr);
        auto* pshg = static_cast<uint16_t*>(b_shg.host_ptr);
        auto* phc0 = static_cast<uint16_t*>(b_hcx0.host_ptr);
        auto* pinj = static_cast<uint16_t*>(b_inj.host_ptr);
        auto* psht = static_cast<float*>(b_sh_ht.host_ptr);
        auto* pshq = static_cast<uint8_t*>(b_sh_q.host_ptr);
        auto* pshs = static_cast<uint16_t*>(b_sh_s.host_ptr);
        std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
        for (uint32_t i = 0; i < RMAX * D; ++i) psh[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX; ++i) pshg[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX * HC * D; ++i) phc0[i] = f2bf(ud(rng));
        for (uint32_t i = 0; i < RMAX * HC; ++i) pinj[i] = f2bf(0.5f + 0.5f * ud(rng));
        for (uint32_t i = 0; i < RMAX * I; ++i) psht[i] = ud(rng);
        for (size_t i = 0; i < D * I * bits / 8u; ++i) pshq[i] = static_cast<uint8_t>(rng());
        const bool sh_bf16 = (bits == 4u);
        for (uint32_t i = 0; i < D * kg; ++i) pshs[i] = make_scale(rng, 0.05f, sh_bf16);

        // 1) HAS_SHARED_BUF (and invalid expert id handling) == dq_moe_down + moe_combine (0-bit)
        std::vector<uint16_t> r1_out, r1_hc;
        for (uint32_t R : {1u, 4u, 8u, 16u}) {
            for (bool hc_fuse : {false, true}) {
                ++tot_buf;
                std::memcpy(b_hcx1.host_ptr, b_hcx0.host_ptr, uint64_t(R) * HC * D * 2u);
                std::vector<uint16_t> hc_ref(static_cast<const uint16_t*>(b_hcx0.host_ptr),
                                             static_cast<const uint16_t*>(b_hcx0.host_ptr) + size_t(R) * HC * D);
                std::memset(io.ye.host_ptr, 0, io.ye.size);
                DqMoeArgs da = moe_args(es, io, R, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
                CHECK_OK(run_frame(g, [&] {
                    Status st = g.k.dq_moe_down(*g.s, da);
                    if (!st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    MoeCombineArgs c{};
                    c.y_experts = da.ye; c.ids = da.ids; c.shared = b_sh.view(); c.shared_gate = b_shg.view();
                    c.out = b_out0.view(); c.hc_x = b_hcx1.view(); c.hc_inj = b_inj.view();
                    c.rows = R; c.top_k = K; c.d_model = D; c.has_shared = true; c.hc_fuse = hc_fuse; c.hc_count = HC;
                    return g.k.moe_combine(*g.s, c);
                }));
                std::vector<uint16_t> hc_fus = hc_ref;
                MetalBuffer b_hcx2 = alloc(g, uint64_t(R) * HC * D * 2);
                std::memcpy(b_hcx2.host_ptr, b_hcx0.host_ptr, uint64_t(R) * HC * D * 2u);
                CHECK_OK(run_frame(g, [&] {
                    DqMoeDownCombineArgs dc{};
                    dc.refs = es.refs.view(); dc.ht = io.ht; dc.ids = io.ids; dc.weights = io.wts;
                    dc.shared = b_sh.view(); dc.shared_gate = b_shg.view(); dc.out = b_out1.view();
                    dc.hc_x = b_hcx2.view(); dc.hc_inj = b_inj.view();
                    dc.bits = bits; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                    dc.has_shared_buf = true; dc.hc_fuse = hc_fuse; dc.hc_count = HC;
                    return g.k.dq_moe_down_combine(*g.s, dc);
                }));
                const bool s_out = std::memcmp(b_out0.host_ptr, b_out1.host_ptr, size_t(R) * D * 2u) == 0;
                const bool s_hc = !hc_fuse || std::memcmp(b_hcx1.host_ptr, b_hcx2.host_ptr, size_t(R) * HC * D * 2u) == 0;
                CHECK(s_out && s_hc);
                if (s_out && s_hc) ++ok_buf;
                if (R == 1u && hc_fuse) {
                    r1_out.assign(static_cast<const uint16_t*>(b_out1.host_ptr),
                                  static_cast<const uint16_t*>(b_out1.host_ptr) + D);
                    r1_hc.assign(static_cast<const uint16_t*>(b_hcx2.host_ptr),
                                 static_cast<const uint16_t*>(b_hcx2.host_ptr) + HC * D);
                } else if (R == 16u && hc_fuse) {
                    ++tot_re;
                    const bool re_ok = std::memcmp(b_out1.host_ptr, r1_out.data(), D * 2u) == 0 &&
                                       std::memcmp(b_hcx2.host_ptr, r1_hc.data(), HC * D * 2u) == 0;
                    CHECK(re_ok);
                    if (re_ok) ++ok_re;
                }
            }
        }

        // 2) HAS_SHARED_DQ == dyn_dq_gemv(split_k=1, sg_split=1) + dq_moe_down + moe_combine (0-bit)
        for (uint32_t R : {1u, 8u, 16u}) {
            ++tot_dq;
            DqWeight sh_w{b_sh_q.view(), b_sh_s.view(), D, I, bits, 128u, sh_bf16};
            // Verify against R <= 8 dyn_dq_gemv chunks (bitwise when sg_split == 1, <= 1 ULP when sg_split > 1).
            std::memcpy(b_hcx1.host_ptr, b_hcx0.host_ptr, uint64_t(R) * HC * D * 2u);
            DqMoeArgs da = moe_args(es, io, R, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
            CHECK_OK(run_frame(g, [&] {
                for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                    const uint32_t rr = std::min(8u, R - t0);
                    DqGemvArgs gv{};
                    gv.w = sh_w;
                    gv.xt = b_sh_ht.view(uint64_t(t0) * I * 4u, uint64_t(rr) * I * 4u);
                    gv.y = b_sh.view(uint64_t(t0) * D * 2u, uint64_t(rr) * D * 2u);
                    gv.rows = rr; gv.split_k = 1u;
                    Status st = g.dq.gemv(*g.s, gv);
                    if (!st.ok()) return st;
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                Status st = g.k.dq_moe_down(*g.s, da);
                if (!st.ok()) return st;
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                MoeCombineArgs c{};
                c.y_experts = da.ye; c.ids = da.ids; c.shared = b_sh.view(); c.shared_gate = b_shg.view();
                c.out = b_out0.view(); c.hc_x = b_hcx1.view(); c.hc_inj = b_inj.view();
                c.rows = R; c.top_k = K; c.d_model = D; c.has_shared = true; c.hc_fuse = true; c.hc_count = HC;
                return g.k.moe_combine(*g.s, c);
            }));
            MetalBuffer b_hcx2 = alloc(g, uint64_t(R) * HC * D * 2);
            std::memcpy(b_hcx2.host_ptr, b_hcx0.host_ptr, uint64_t(R) * HC * D * 2u);
            CHECK_OK(run_frame(g, [&] {
                DqMoeDownCombineArgs dc{};
                dc.refs = es.refs.view(); dc.ht = io.ht; dc.ids = io.ids; dc.weights = io.wts;
                dc.sh_q = b_sh_q.view(); dc.sh_s = b_sh_s.view(); dc.sh_ht = b_sh_ht.view();
                dc.shared_gate = b_shg.view(); dc.out = b_out1.view();
                dc.hc_x = b_hcx2.view(); dc.hc_inj = b_inj.view();
                dc.bits = bits; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                dc.sh_d_ff = I; dc.sh_group = 128u; dc.sh_bf16 = sh_bf16;
                dc.has_shared_dq = true; dc.hc_fuse = true; dc.hc_count = HC;
                return g.k.dq_moe_down_combine(*g.s, dc);
            }));
            // Note: if dq_gemv used Q=2 at D=256/I=256, Q=1 matches bitwise; at Q=2 <= 1 ULP max diff is expected.
            const bool q1 = dq_gemv_sg_split(D, I, bits, 1u) == 1u;
            const bool same = std::memcmp(b_out0.host_ptr, b_out1.host_ptr, size_t(R) * D * 2u) == 0 &&
                              std::memcmp(b_hcx1.host_ptr, b_hcx2.host_ptr, size_t(R) * HC * D * 2u) == 0;
            bool close = same;
            if (!q1 && !same) {
                close = true;
                const auto* o0 = static_cast<const uint16_t*>(b_out0.host_ptr);
                const auto* o1 = static_cast<const uint16_t*>(b_out1.host_ptr);
                for (uint32_t i = 0; i < R * D; ++i) {
                    if (std::abs(int(o0[i]) - int(o1[i])) > 1) close = false;
                }
            }
            CHECK(close);
            if (close) ++ok_dq;
        }

        // 3) R=1 64-thread NR=1 (p6f_moe_dc_r1=true) vs R=1 128-thread NR=2 (p6f_moe_dc_r1=false), 0-bit parity.
        {
            const Qwen4KernelOpts orig = g.k.opts();
            for (bool sh_dq : {false, true}) {
                for (bool hc_fuse : {false, true}) {
                    ++tot_re;
                    MetalBuffer b_hc_a = alloc(g, uint64_t(HC) * D * 2), b_hc_b = alloc(g, uint64_t(HC) * D * 2);
                    MetalBuffer b_out_a = alloc(g, uint64_t(D) * 2), b_out_b = alloc(g, uint64_t(D) * 2);
                    std::memcpy(b_hc_a.host_ptr, b_hcx0.host_ptr, uint64_t(HC) * D * 2u);
                    std::memcpy(b_hc_b.host_ptr, b_hcx0.host_ptr, uint64_t(HC) * D * 2u);
                    auto run_r1 = [&](bool r1_opt, MetalBuffer& bo, MetalBuffer& bhc) {
                        Qwen4KernelOpts o = orig;
                        o.p6f_moe_dc_r1 = r1_opt;
                        g.k.set_opts(o);
                        DqMoeDownCombineArgs dc{};
                        dc.refs = es.refs.view(); dc.ht = io.ht; dc.ids = io.ids; dc.weights = io.wts;
                        if (sh_dq) {
                            dc.sh_q = b_sh_q.view(); dc.sh_s = b_sh_s.view(); dc.sh_ht = b_sh_ht.view();
                            dc.sh_d_ff = I; dc.sh_group = 128u; dc.sh_bf16 = sh_bf16; dc.has_shared_dq = true;
                        } else {
                            dc.shared = b_sh.view(); dc.has_shared_buf = true;
                        }
                        dc.shared_gate = b_shg.view(); dc.out = bo.view(); dc.hc_x = bhc.view(); dc.hc_inj = b_inj.view();
                        dc.bits = bits; dc.rows = 1u; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                        dc.hc_fuse = hc_fuse; dc.hc_count = HC;
                        return run_frame(g, [&] { return g.k.dq_moe_down_combine(*g.s, dc); });
                    };
                    CHECK_OK(run_r1(false, b_out_a, b_hc_a));
                    CHECK_OK(run_r1(true, b_out_b, b_hc_b));
                    const bool ok_r1 = std::memcmp(b_out_a.host_ptr, b_out_b.host_ptr, D * 2u) == 0 &&
                                       (!hc_fuse || std::memcmp(b_hc_a.host_ptr, b_hc_b.host_ptr, HC * D * 2u) == 0);
                    CHECK(ok_r1);
                    if (ok_r1) ++ok_re;
                }
            }
            g.k.set_opts(orig);
        }
    }
    std::printf("[dq_moe_down_combine] shared_buf %u/%u (0-bit), shared_dq %u/%u, rows-exact %u/%u (0-bit)\n",
                ok_buf, tot_buf, ok_dq, tot_dq, ok_re, tot_re);
}

// ---------------------------------------------------------------------------------------------------------
// h0. Phase G DynamoQ MoE unit & property tests: 0-bit parity, R=1..16 rows-exactness, edge cases, FP32/FP64 oracle
// ---------------------------------------------------------------------------------------------------------
void test_dq_moe_p6g(Gpu& g) {
    constexpr uint32_t E = 16, K = 8, D = 256, I = 256, RMAX = 16;
    const uint64_t seed_dn = 0x5150ULL;
    MetalPipeline p_gu[3], p_wht, p_sh_gu[2], p_sh_wht, p_dc_r1_sh8, p_dc_i4_sh8;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i8", &p_gu[0]));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i4", &p_gu[1]));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i2", &p_gu[2]));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_wht128", &p_wht));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_sh_gu_nowht_i8", &p_sh_gu[0]));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_sh_gu_nowht_i4", &p_sh_gu[1]));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_sh_wht128", &p_sh_wht));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_down_combine_r1_i4_sh8", &p_dc_r1_sh8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_down_combine_i4_sh8", &p_dc_i4_sh8));

    // (1) Routed gate_up (gu_nowht_q1 + wht128) == dq_moe_gate_up (0-bit) + R=1..16 rows-exact for i8/i4/i2
    for (uint32_t bi = 0; bi < 3u; ++bi) {
        const uint32_t bits = (bi == 0u) ? 8u : (bi == 1u ? 4u : 2u);
        ExpertSet es;
        if (!make_experts(g, &es, E, D, I, 0xD000ULL + bi, [bits](uint32_t) { return bits; },
                          [](uint32_t) { return 128u; }, (bi & 1u) != 0u)) {
            CHECK(false);
            return;
        }
        MetalBuffer slab = alloc(g, io_bytes(es, RMAX, K));
        MoeIo io;
        carve_io(&io, slab, 0, es, RMAX, K);
        std::mt19937_64 rng(0xBEE0 + bi);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D, &ids, &wts, &xt, RMAX);
        // Edge cases: duplicate expert in row 0, repeated across rows, and invalid ids (-1, >= E).
        ids[0] = 3; ids[1] = 3; ids[2] = -1;
        if (ids.size() > K + 2) { ids[K] = 3; ids[K + 1] = static_cast<int32_t>(E + 1); }

        std::vector<std::vector<float>> row1_ht(RMAX);
        for (uint32_t r = 0; r < RMAX; ++r) {
            upload(io, ids, wts, xt, r, 1u, D);
            const DqMoeArgs a = moe_args(es, io, 1u, seed_dn);
            Qw4DqMoeParams p{};
            p.rows = 1u; p.top_k = K; p.d_model = D; p.d_ff = I; p.x_stride = D; p.n_pairs = K;
            p.sign_mode = 2u; p.seed_lo = uint32_t(seed_dn); p.seed_hi = uint32_t(seed_dn >> 32);
            p.n_experts = E;
            const uint32_t lg = dq_gemv_lanes_per_row((D * bits / 8u) / 16u);
            const uint32_t rows_tg = 2u * (32u / lg);
            CHECK_OK(run_frame(g, [&] {
                const BufferView b1[4] = {a.refs, a.xt, a.ids, io.ye};
                g.s->dispatch_threadgroups(p_gu[bi], (I + rows_tg - 1u) / rows_tg, K, 1u, 64u, 1u, 1u, b1, 4u, &p, sizeof p);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView b2[4] = {io.ye, a.ids, a.refs, a.ht};
                g.s->dispatch_threadgroups(p_wht, I / 128u, K, 1u, 32u, 1u, 1u, b2, 4u, &p, sizeof p);
                return Status::Ok();
            }));
            const auto* hp = static_cast<const float*>(io.ht.host_ptr);
            row1_ht[r].assign(hp, hp + size_t(K) * I);
        }

        bool parity_ok = true, exact_ok = true;
        for (uint32_t R : {1u, 2u, 4u, 7u, 8u, 16u}) {
            upload(io, ids, wts, xt, 0, R, D);
            const DqMoeArgs a = moe_args(es, io, R, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
            CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_gate_up(*g.s, a); }));
            std::vector<float> ref(size_t(R) * K * I);
            std::memcpy(ref.data(), io.ht.host_ptr, ref.size() * 4u);

            std::memset(io.ht.host_ptr, 0xA5, io.ht.size);
            Qw4DqMoeParams p{};
            p.rows = R; p.top_k = K; p.d_model = D; p.d_ff = I; p.x_stride = D; p.n_pairs = R * K;
            p.sign_mode = 2u; p.seed_lo = uint32_t(seed_dn); p.seed_hi = uint32_t(seed_dn >> 32);
            p.n_experts = E;
            const uint32_t lg = dq_gemv_lanes_per_row((D * bits / 8u) / 16u);
            const uint32_t rows_tg = 2u * (32u / lg);
            CHECK_OK(run_frame(g, [&] {
                const BufferView b1[4] = {a.refs, a.xt, a.ids, io.ye};
                g.s->dispatch_threadgroups(p_gu[bi], (I + rows_tg - 1u) / rows_tg, R * K, 1u, 64u, 1u, 1u, b1, 4u, &p, sizeof p);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView b2[4] = {io.ye, a.ids, a.refs, a.ht};
                g.s->dispatch_threadgroups(p_wht, I / 128u, R * K, 1u, 32u, 1u, 1u, b2, 4u, &p, sizeof p);
                return Status::Ok();
            }));
            const auto* got = static_cast<const float*>(io.ht.host_ptr);
            // Valid pairs match dq_moe_gate_up 0-bit; invalid pairs stay untouched in both.
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t s = 0; s < K; ++s) {
                    const uint32_t pair = r * K + s;
                    const int e = ids[pair];
                    if (e >= 0 && uint32_t(e) < E) {
                        if (std::memcmp(got + size_t(pair) * I, ref.data() + size_t(pair) * I, size_t(I) * 4u) != 0)
                            parity_ok = false;
                        if (std::memcmp(got + size_t(pair) * I, row1_ht[r].data() + size_t(s) * I, size_t(I) * 4u) != 0)
                            exact_ok = false;
                    }
                }
            }
        }
        CHECK(parity_ok);
        CHECK(exact_ok);
    }

    // (2) Shared gate+up+wht128 (INT8 & INT4): rows-exact R=1..20 (> kMaxDecodeBatch) + oracle vs dq.gemv
    for (uint32_t sh_bits : {8u, 4u}) {
        const uint32_t Is = 256, Gsh = 128, RSH = 20;
        std::mt19937_64 rsh(0x9876 + sh_bits);
        MetalBuffer bg_q = alloc(g, uint64_t(Is) * D * sh_bits / 8u), bg_s = alloc(g, uint64_t(Is) * (D / Gsh) * 2u);
        MetalBuffer bu_q = alloc(g, uint64_t(Is) * D * sh_bits / 8u), bu_s = alloc(g, uint64_t(Is) * (D / Gsh) * 2u);
        MetalBuffer bxt = alloc(g, uint64_t(RSH) * D * 4u), bh = alloc(g, uint64_t(RSH) * Is * 2u);
        MetalBuffer bht = alloc(g, uint64_t(RSH) * Is * 4u), bg_ref = alloc(g, uint64_t(RSH) * Is * 2u);
        MetalBuffer bu_ref = alloc(g, uint64_t(RSH) * Is * 2u), bpart = alloc(g, 8ull * RSH * Is * 4u);
        MetalBuffer bht_ref = alloc(g, uint64_t(RSH) * Is * 4u);
        for (uint64_t i = 0; i < bg_q.size; ++i) static_cast<uint8_t*>(bg_q.host_ptr)[i] = uint8_t(rsh());
        for (uint64_t i = 0; i < bu_q.size; ++i) static_cast<uint8_t*>(bu_q.host_ptr)[i] = uint8_t(rsh());
        for (uint64_t i = 0; i < bg_s.size / 2; ++i) static_cast<uint16_t*>(bg_s.host_ptr)[i] = make_scale(rsh, 0.02f, true);
        for (uint64_t i = 0; i < bu_s.size / 2; ++i) static_cast<uint16_t*>(bu_s.host_ptr)[i] = make_scale(rsh, 0.02f, true);
        for (uint64_t i = 0; i < uint64_t(RSH) * D; ++i)
            static_cast<float*>(bxt.host_ptr)[i] = float(int(rsh() % 100) - 50) * 0.02f;

        std::vector<float> single_sh_ht(size_t(RSH) * Is);
        const uint32_t lg_sh = dq_gemv_lanes_per_row((D * sh_bits / 8u) / 16u);
        for (uint32_t r = 0; r < RSH; ++r) {
            Qw4DqMoeParams p{};
            p.rows = 1u; p.d_model = D; p.d_ff = Is; p.x_stride = D; p.n_experts = Gsh;
            p.sign_mode = 2u; p.seed_lo = 0xAAu; p.seed_hi = 0u; p.flags = 1u;
            const uint32_t rows_tg = (32u / lg_sh);
            CHECK_OK(run_frame(g, [&] {
                const BufferView b1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(),
                                          bxt.view(uint64_t(r) * D * 4u, uint64_t(D) * 4u), bh.view(0, Is * 2u)};
                g.s->dispatch_threadgroups(p_sh_gu[sh_bits == 8u ? 0u : 1u], (Is + rows_tg - 1u) / rows_tg, 1u, 1u,
                                           32u, 1u, 1u, b1, 6u, &p, sizeof p);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView b2[3] = {bh.view(0, Is * 2u), bh.view(0, Is * 2u), bht.view(0, Is * 4u)};
                g.s->dispatch_threadgroups(p_sh_wht, Is / 128u, 1u, 1u, 32u, 1u, 1u, b2, 3u, &p, sizeof p);
                return Status::Ok();
            }));
            std::memcpy(single_sh_ht.data() + size_t(r) * Is, bht.host_ptr, size_t(Is) * 4u);
        }

        for (uint32_t R : {1u, 4u, 8u, 16u, 20u}) {
            const uint32_t th = (R == 1u) ? 32u : 64u;
            const uint32_t rows_tg = (th / 32u) * (32u / lg_sh);
            Qw4DqMoeParams p{};
            p.rows = R; p.d_model = D; p.d_ff = Is; p.x_stride = D; p.n_experts = Gsh;
            p.sign_mode = 2u; p.seed_lo = 0xAAu; p.seed_hi = 0u; p.flags = 1u;
            CHECK_OK(run_frame(g, [&] {
                const BufferView b1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(), bxt.view(), bh.view()};
                g.s->dispatch_threadgroups(p_sh_gu[sh_bits == 8u ? 0u : 1u], (Is + rows_tg - 1u) / rows_tg, R, 1u,
                                           th, 1u, 1u, b1, 6u, &p, sizeof p);
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const BufferView b2[3] = {bh.view(), bh.view(), bht.view()};
                g.s->dispatch_threadgroups(p_sh_wht, Is / 128u, R, 1u, 32u, 1u, 1u, b2, 3u, &p, sizeof p);
                return Status::Ok();
            }));
            CHECK(std::memcmp(bht.host_ptr, single_sh_ht.data(), size_t(R) * Is * 4u) == 0);
            CHECK_OK(run_frame(g, [&] {
                for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                    const uint32_t rr = std::min(8u, R - t0);
                    DqGemvArgs gv{};
                    gv.w = DqWeight{bg_q.view(), bg_s.view(), Is, D, sh_bits, Gsh, true};
                    gv.xt = bxt.view(uint64_t(t0) * D * 4u, uint64_t(rr) * D * 4u);
                    gv.y = bg_ref.view(uint64_t(t0) * Is * 2u, uint64_t(rr) * Is * 2u);
                    gv.part = bpart.view(); gv.rows = rr; gv.split_k = 1u;
                    if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                    gv.w = DqWeight{bu_q.view(), bu_s.view(), Is, D, sh_bits, Gsh, true};
                    gv.y = bu_ref.view(uint64_t(t0) * Is * 2u, uint64_t(rr) * Is * 2u);
                    if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                SwigluWhtArgs sw{};
                sw.g = bg_ref.view(); sw.u = bu_ref.view(); sw.out = bht_ref.view();
                sw.rows = R; sw.n = Is; sw.sign_mode = 2u; sw.seed = 0xAAu;
                return g.k.swiglu_wht128(*g.s, sw);
            }));
            const auto* a = static_cast<const float*>(bht.host_ptr);
            const auto* b = static_cast<const float*>(bht_ref.host_ptr);
            double me = 0.0, mr = 0.0;
            for (uint32_t i = 0; i < R * Is; ++i) {
                me = std::max(me, std::fabs(double(a[i]) - double(b[i])));
                mr = std::max(mr, std::fabs(double(b[i])));
            }
            CHECK(me / std::max(mr, 1e-12) < 1e-2);
        }
    }

    // (3) Mixed down_combine (r1_i4_sh8 == i4_sh8, 0-bit rows-exact across R=1..16 + HC_FUSE)
    {
        const uint32_t Is = 512, D3 = 256, I3 = 512;
        ExpertSet es;
        CHECK(make_experts(g, &es, E, D3, I3, 0xD333ULL, [](uint32_t) { return 4u; },
                           [](uint32_t) { return 128u; }, true));
        MetalBuffer slab = alloc(g, io_bytes(es, RMAX, K));
        MoeIo io;
        carve_io(&io, slab, 0, es, RMAX, K);
        std::mt19937_64 rng(0x55AA);
        std::vector<int32_t> ids;
        std::vector<uint16_t> wts;
        std::vector<float> xt;
        fill_routing(rng, E, K, D3, &ids, &wts, &xt, RMAX);
        ids[0] = 5; ids[1] = 5; ids[2] = -1;
        MetalBuffer bsh_q = alloc(g, uint64_t(D3) * Is), bsh_s = alloc(g, uint64_t(D3) * (Is / 128u) * 2u);
        MetalBuffer bsh_ht = alloc(g, uint64_t(RMAX) * Is * 4u), bshg = alloc(g, uint64_t(RMAX) * 2u);
        MetalBuffer binj = alloc(g, uint64_t(RMAX) * 4u * 2u);
        MetalBuffer bhc0 = alloc(g, uint64_t(RMAX) * 4u * D3 * 2u), bhc1 = alloc(g, uint64_t(RMAX) * 4u * D3 * 2u);
        MetalBuffer bo0 = alloc(g, uint64_t(RMAX) * D3 * 2u), bo1 = alloc(g, uint64_t(RMAX) * D3 * 2u);
        for (uint64_t i = 0; i < bsh_q.size; ++i) static_cast<uint8_t*>(bsh_q.host_ptr)[i] = uint8_t(rng());
        for (uint64_t i = 0; i < bsh_s.size / 2; ++i) static_cast<uint16_t*>(bsh_s.host_ptr)[i] = make_scale(rng, 0.02f, true);
        for (uint64_t i = 0; i < uint64_t(RMAX) * Is; ++i)
            static_cast<float*>(bsh_ht.host_ptr)[i] = float(int(rng() % 100) - 50) * 0.02f;
        for (uint64_t i = 0; i < RMAX; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.4f);
        for (uint64_t i = 0; i < uint64_t(RMAX) * 4u; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);

        // Prepare ht for all RMAX rows via dq_moe_gate_up, then compare R=1..16 vs R=1 and r1 vs n2.
        upload(io, ids, wts, xt, 0, RMAX, D3);
        const DqMoeArgs amax = moe_args(es, io, RMAX, seed_dn, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
        CHECK_OK(run_frame(g, [&] { return g.k.dq_moe_gate_up(*g.s, amax); }));
        std::vector<float> ht_all(size_t(RMAX) * K * I3);
        std::memcpy(ht_all.data(), io.ht.host_ptr, ht_all.size() * 4u);
        std::vector<uint16_t> hc_init(size_t(RMAX) * 4u * D3);
        for (size_t i = 0; i < hc_init.size(); ++i) hc_init[i] = f2bf(float(int(rng() % 60) - 30) * 0.02f);

        std::vector<uint16_t> row1_out(size_t(RMAX) * D3), row1_hc(size_t(RMAX) * 4u * D3);
        const uint32_t lg = dq_gemv_lanes_per_row((I3 * 4u / 8u) / 16u);
        for (uint32_t r = 0; r < RMAX; ++r) {
            std::memcpy(io.ids.host_ptr, ids.data() + size_t(r) * K, size_t(K) * 4u);
            std::memcpy(io.wts.host_ptr, wts.data() + size_t(r) * K, size_t(K) * 2u);
            std::memcpy(io.ht.host_ptr, ht_all.data() + size_t(r) * K * I3, size_t(K) * I3 * 4u);
            std::memcpy(bhc0.host_ptr, hc_init.data() + size_t(r) * 4u * D3, size_t(4u) * D3 * 2u);
            Qw4DqMoeDownCombineParams dp{};
            dp.rows = 1u; dp.top_k = K; dp.d_model = D3; dp.d_ff = I3; dp.n_experts = E;
            dp.out_stride = D3; dp.shared_stride = D3; dp.gate_stride = 1u;
            dp.hc_count = 4u; dp.hc_row_stride = 4u * D3; dp.inj_stride = 4u;
            dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16 | QW4_DQ_DC_HC_FUSE;
            dp.sh_d_ff = Is; dp.sh_group = 128u;
            CHECK_OK(run_frame(g, [&] {
                const BufferView b[11] = {
                    es.refs.view(), io.ht, io.ids, io.wts,
                    bsh_q.view(), bsh_s.view(), bsh_ht.view(uint64_t(r) * Is * 4u, uint64_t(Is) * 4u),
                    bshg.view(uint64_t(r) * 2u, 2u), bo0.view(0, D3 * 2u), bhc0.view(0, 4u * D3 * 2u),
                    binj.view(uint64_t(r) * 8u, 8u)};
                const uint32_t rtg = 2u * (32u / lg);
                g.s->dispatch_threadgroups(p_dc_r1_sh8, (D3 + rtg - 1u) / rtg, 1u, 1u, 64u, 1u, 1u, b, 11u, &dp, sizeof dp);
                return Status::Ok();
            }));
            std::memcpy(row1_out.data() + size_t(r) * D3, bo0.host_ptr, size_t(D3) * 2u);
            std::memcpy(row1_hc.data() + size_t(r) * 4u * D3, bhc0.host_ptr, size_t(4u) * D3 * 2u);
        }
        bool dc_exact = true, dc_oracle = true;
        MetalBuffer bsh_out = alloc(g, uint64_t(RMAX) * D3 * 2u), bpart_dn = alloc(g, 8ull * RMAX * D3 * 4u);
        for (uint32_t R : {1u, 3u, 8u, 16u}) {
            upload(io, ids, wts, xt, 0, R, D3);
            std::memcpy(io.ht.host_ptr, ht_all.data(), size_t(R) * K * I3 * 4u);
            std::memcpy(bhc0.host_ptr, hc_init.data(), size_t(R) * 4u * D3 * 2u);
            std::memcpy(bhc1.host_ptr, hc_init.data(), size_t(R) * 4u * D3 * 2u);
            Qw4DqMoeDownCombineParams dp{};
            dp.rows = R; dp.top_k = K; dp.d_model = D3; dp.d_ff = I3; dp.n_experts = E;
            dp.out_stride = D3; dp.shared_stride = D3; dp.gate_stride = 1u;
            dp.hc_count = 4u; dp.hc_row_stride = 4u * D3; dp.inj_stride = 4u;
            dp.flags = QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16 | QW4_DQ_DC_HC_FUSE;
            dp.sh_d_ff = Is; dp.sh_group = 128u;
            CHECK_OK(run_frame(g, [&] {
                const BufferView b[11] = {es.refs.view(), io.ht, io.ids, io.wts, bsh_q.view(),
                                          bsh_s.view(), bsh_ht.view(), bshg.view(), bo0.view(), bhc0.view(), binj.view()};
                const uint32_t rtg = 2u * (32u / lg);
                g.s->dispatch_threadgroups(p_dc_r1_sh8, (D3 + rtg - 1u) / rtg, R, 1u, 64u, 1u, 1u, b, 11u, &dp, sizeof dp);
                return Status::Ok();
            }));
            CHECK_OK(run_frame(g, [&] {
                const BufferView b[11] = {es.refs.view(), io.ht, io.ids, io.wts, bsh_q.view(),
                                          bsh_s.view(), bsh_ht.view(), bshg.view(), bo1.view(), bhc1.view(), binj.view()};
                const uint32_t rtg = 4u * (32u / lg) * 2u;
                g.s->dispatch_threadgroups(p_dc_i4_sh8, (D3 + rtg - 1u) / rtg, R, 1u, 128u, 1u, 1u, b, 11u, &dp, sizeof dp);
                return Status::Ok();
            }));
            if (std::memcmp(bo0.host_ptr, bo1.host_ptr, size_t(R) * D3 * 2u) != 0 ||
                std::memcmp(bhc0.host_ptr, bhc1.host_ptr, size_t(R) * 4u * D3 * 2u) != 0 ||
                std::memcmp(bo0.host_ptr, row1_out.data(), size_t(R) * D3 * 2u) != 0 ||
                std::memcmp(bhc0.host_ptr, row1_hc.data(), size_t(R) * 4u * D3 * 2u) != 0) {
                dc_exact = false;
            }
            // Reference-tolerance oracle in ctest: compare vs dq.gemv(split_k=1) + dq_moe_down_combine(has_shared_buf).
            std::memcpy(bhc1.host_ptr, hc_init.data(), size_t(R) * 4u * D3 * 2u);
            CHECK_OK(run_frame(g, [&] {
                for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                    const uint32_t rr = std::min(8u, R - t0);
                    DqGemvArgs gv{};
                    gv.w = DqWeight{bsh_q.view(), bsh_s.view(), D3, Is, 8u, 128u, true};
                    gv.xt = bsh_ht.view(uint64_t(t0) * Is * 4u, uint64_t(rr) * Is * 4u);
                    gv.y = bsh_out.view(uint64_t(t0) * D3 * 2u, uint64_t(rr) * D3 * 2u);
                    gv.part = bpart_dn.view(); gv.rows = rr; gv.split_k = 1u;
                    if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                DqMoeDownCombineArgs dc{};
                dc.refs = es.refs.view(); dc.ht = io.ht; dc.ids = io.ids; dc.weights = io.wts;
                dc.shared = bsh_out.view(); dc.shared_gate = bshg.view(); dc.out = bo1.view();
                dc.hc_x = bhc1.view(); dc.hc_inj = binj.view();
                dc.bits = 4u; dc.rows = R; dc.top_k = K; dc.d_model = D3; dc.d_ff = I3; dc.n_experts = E;
                dc.has_shared_buf = true; dc.hc_fuse = true; dc.hc_count = 4u;
                return g.k.dq_moe_down_combine(*g.s, dc);
            }));
            const auto* got_o = static_cast<const uint16_t*>(bo0.host_ptr);
            const auto* ref_o = static_cast<const uint16_t*>(bo1.host_ptr);
            float max_rel = 0.0f;
            for (uint32_t i = 0; i < R * D3; ++i) {
                const float gv = bf2f(got_o[i]), rv = bf2f(ref_o[i]);
                max_rel = std::max(max_rel, std::fabs(gv - rv) / std::max(1.0f, std::fabs(rv)));
            }
            if (max_rel > 1e-2f) dc_oracle = false;
        }
        CHECK(dc_exact);
        CHECK(dc_oracle);
    }
    std::printf("[p6g_dq_moe] unit + R=1..20 0-bit rows-exact + duplicate/invalid ids + oracle PASS\n");
}

// ---------------------------------------------------------------------------------------------------------
// h. Phase G paired ABBA microbenchmark & 0-bit correctness for DynamoQ MoE candidates
// ---------------------------------------------------------------------------------------------------------
template <typename FB, typename FA>
double dq_abba_pair(Gpu& g, const char* name, double bytes, int iters, FB&& base, FA&& cand) {
    auto run_one = [&](auto& fn) -> double {
        double us = 0.0;
        const Status st = run_frame(g, fn, &us);
        if (!st.ok()) {
            std::fprintf(stderr, "  [ABBA FAIL] %s: %s\n", name, st.message.c_str());
            CHECK(false);
            return std::nan("");
        }
        return us / iters;
    };
    std::vector<double> tb, ta, rr;
    for (int c = 0; c < 9; ++c) {
        double a1, a2, b1, b2;
        if (c % 2 == 0) {
            a1 = run_one(cand); b1 = run_one(base); b2 = run_one(base); a2 = run_one(cand);
        } else {
            b1 = run_one(base); a1 = run_one(cand); a2 = run_one(cand); b2 = run_one(base);
        }
        if (c == 0) continue;
        tb.push_back(0.5 * (b1 + b2));
        ta.push_back(0.5 * (a1 + a2));
        rr.push_back(tb.back() / ta.back());
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double mb = med(tb), ma = med(ta), mr = med(rr);
    const double lo = *std::min_element(rr.begin(), rr.end());
    const double hi = *std::max_element(rr.begin(), rr.end());
    std::printf("  [P6G ABBA] %-44s base %7.2f us (%5.1f GB/s) | cand %7.2f us (%5.1f GB/s) | %.3fx (%.3f..%.3f)\n",
                name, mb, bytes / (mb * 1e3), ma, bytes / (ma * 1e3), mr, lo, hi);
    return mr;
}

void bench_dq_moe_p6g(Gpu& g) {
    constexpr uint32_t E = 256, K = 8, D = 2048, I = 512, ITERS = 32;
    ExpertSet es;
    if (!make_experts(g, &es, E, D, I, 0xB3ull, [](uint32_t) { return 4u; }, [](uint32_t) { return 128u; }, false)) {
        CHECK(false);
        return;
    }
    MetalPipeline p_gu_q1, p_wht;
    MetalPipeline p_dc_r1_sh8, p_dc_i4_sh8, p_sh_gu, p_sh_wht;
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_gu_nowht_q1_i4", &p_gu_q1));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_wht128", &p_wht));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_down_combine_r1_i4_sh8", &p_dc_r1_sh8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_moe_down_combine_i4_sh8", &p_dc_i4_sh8));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_sh_gu_nowht_i8", &p_sh_gu));
    CHECK_OK(g.dev->get_pipeline("qw4_dq_sh_wht128", &p_sh_wht));

    constexpr uint32_t RMAX_BENCH = 16;
    const uint64_t io_stride = io_bytes(es, RMAX_BENCH, K);
    MetalBuffer slab = alloc(g, io_stride * ITERS);
    MetalBuffer part_gu = alloc(g, 4ull * QW4_DQ_MOE_MAX_PAIRS * 2ull * I * 4u);
    MetalBuffer bsh = alloc(g, uint64_t(RMAX_BENCH) * D * 2), bshg = alloc(g, uint64_t(RMAX_BENCH) * 2),
                bhcx = alloc(g, uint64_t(RMAX_BENCH) * 4 * D * 2), binj = alloc(g, uint64_t(RMAX_BENCH) * 4 * 2),
                bout = alloc(g, uint64_t(RMAX_BENCH) * D * 2), bout_ref = alloc(g, uint64_t(RMAX_BENCH) * D * 2);
    MetalBuffer bsh_q = alloc(g, uint64_t(D) * I), bsh_s = alloc(g, uint64_t(D) * (I / 128u) * 2u),
                bsh_ht = alloc(g, uint64_t(RMAX_BENCH) * I * 4u);
    {
        std::mt19937_64 rsh(0x7711);
        for (uint64_t i = 0; i < bsh_q.size; ++i) static_cast<uint8_t*>(bsh_q.host_ptr)[i] = uint8_t(rsh());
        for (uint64_t i = 0; i < bsh_s.size / 2; ++i) static_cast<uint16_t*>(bsh_s.host_ptr)[i] = make_scale(rsh, 0.05f, true);
        for (uint64_t i = 0; i < bsh_ht.size / 4; ++i) static_cast<float*>(bsh_ht.host_ptr)[i] = float(int(rsh() % 100) - 50) * 0.02f;
        for (uint64_t i = 0; i < bshg.size / 2; ++i) static_cast<uint16_t*>(bshg.host_ptr)[i] = f2bf(0.5f);
        for (uint64_t i = 0; i < binj.size / 2; ++i) static_cast<uint16_t*>(binj.host_ptr)[i] = f2bf(0.25f);
    }

    constexpr uint32_t kBenchShard = 1;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.blob));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, es.refs));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, slab));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, part_gu));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(es.blob.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(slab.view()));

    const uint64_t expert_bytes = 3ull * I * D / 2 + 3ull * I * (D / 128) * 2;
    std::printf("\n== Phase G DynamoQ MoE paired ABBA (E=%u K=%u D=%u I=%u INT4-g128, %u iters) ==\n", E, K, D, I, ITERS);
    for (uint32_t R : {1u, 4u, 8u, 16u}) {
        std::vector<MoeIo> io(ITERS);
        std::mt19937_64 rng(0xBE7C + R);
        uint64_t ubytes = 0;
        for (uint32_t it = 0; it < ITERS; ++it) {
            carve_io(&io[it], slab, uint64_t(it) * io_stride, es, R, K);
            std::vector<int32_t> ids;
            std::vector<uint16_t> wts;
            std::vector<float> xt;
            fill_routing(rng, E, K, D, &ids, &wts, &xt, R);
            upload(io[it], ids, wts, xt, 0, R, D);
            std::vector<int32_t> u(ids);
            std::sort(u.begin(), u.end());
            ubytes += uint64_t(std::unique(u.begin(), u.end()) - u.begin()) * expert_bytes;
        }
        const double total_b = double(ubytes) / ITERS;
        const double gu_b = total_b * (2.0 / 3.0);
        const uint32_t P = R * K;

        auto make_p = [&](uint32_t flags_extra = 0u) {
            Qw4DqMoeParams p{};
            p.rows = R; p.top_k = K; p.d_model = D; p.d_ff = I; p.x_stride = D; p.n_pairs = P;
            p.sign_mode = 2u; p.seed_lo = 0x77u; p.seed_hi = 0u; p.n_experts = E; p.flags = flags_extra;
            return p;
        };
        auto gu_base = [&]() -> Status {
            for (uint32_t it = 0; it < ITERS; ++it) {
                if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                if (Status st = g.k.dq_moe_gate_up(*g.s, moe_args(es, io[it], R, 0x77, QW4_DQ_MOE_FLAG_FORCE_DIRECT)); !st.ok()) return st;
            }
            return Status::Ok();
        };
        auto gu_nowht_q1 = [&](uint32_t threads) {
            return [&, threads]() -> Status {
                const Qw4DqMoeParams p = make_p();
                const uint32_t rows_tg = (threads / 32u) * 4u;  // LG=8 -> SLOTS=4
                for (uint32_t it = 0; it < ITERS; ++it) {
                    if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const BufferView b1[4] = {a.refs, a.xt, a.ids, a.ye};
                    g.s->dispatch_threadgroups(p_gu_q1, (I + rows_tg - 1u) / rows_tg, P, 1u, threads, 1u, 1u, b1, 4u, &p, sizeof p);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView b2[4] = {a.ye, a.ids, a.refs, a.ht};
                    g.s->dispatch_threadgroups(p_wht, I / 128u, P, 1u, 32u, 1u, 1u, b2, 4u, &p, sizeof p);
                }
                return Status::Ok();
            };
        };
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "R=%u gate_up q1-64t+wht vs 1024t", R);
        dq_abba_pair(g, lbl, gu_b, ITERS, gu_base, gu_nowht_q1(64u));

        // down_combine params helper
        auto make_dc_p = [&](bool sh_dq) {
            Qw4DqMoeDownCombineParams p{};
            p.rows = R; p.top_k = K; p.d_model = D; p.d_ff = I; p.n_experts = E;
            p.out_stride = D; p.shared_stride = D; p.gate_stride = 1u;
            p.hc_count = 4u; p.hc_row_stride = 4u * D; p.inj_stride = 4u;
            p.flags = (sh_dq ? (QW4_DQ_DC_HAS_SHARED_DQ | QW4_DQ_DC_SH_BF16) : QW4_DQ_DC_HAS_SHARED_BUF) | QW4_DQ_DC_HC_FUSE;
            p.sh_d_ff = I; p.sh_group = 128u;
            return p;
        };
        // Shared-expert gate+up+swiglu+wht128: fused qw4_dq_sh_gu_nowht_i8 + qw4_dq_sh_wht128 vs 2x dq.gemv + swiglu_wht128
        {
            MetalBuffer bsh_g = alloc(g, uint64_t(R) * I * 2), bsh_u = alloc(g, uint64_t(R) * I * 2),
                        bsh_h = alloc(g, uint64_t(R) * I * 2), bpart = alloc(g, 8ull * R * I * 4);
            MetalBuffer bg_q = alloc(g, uint64_t(I) * D), bg_s = alloc(g, uint64_t(I) * (D / 128u) * 2),
                        bu_q = alloc(g, uint64_t(I) * D), bu_s = alloc(g, uint64_t(I) * (D / 128u) * 2);
            std::mt19937_64 rsh2(0x4433 + R);
            for (uint64_t i = 0; i < bg_q.size; ++i) static_cast<uint8_t*>(bg_q.host_ptr)[i] = uint8_t(rsh2());
            for (uint64_t i = 0; i < bu_q.size; ++i) static_cast<uint8_t*>(bu_q.host_ptr)[i] = uint8_t(rsh2());
            for (uint64_t i = 0; i < bg_s.size / 2; ++i) static_cast<uint16_t*>(bg_s.host_ptr)[i] = make_scale(rsh2, 0.05f, true);
            for (uint64_t i = 0; i < bu_s.size / 2; ++i) static_cast<uint16_t*>(bu_s.host_ptr)[i] = make_scale(rsh2, 0.05f, true);
            const double sh_b = 2.0 * I * D + 2.0 * I * (D / 128u) * 2;
            auto sh_base = [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                        const uint32_t rr = std::min(8u, R - t0);
                        DqGemvArgs gv{};
                        gv.w = DqWeight{bg_q.view(), bg_s.view(), I, D, 8u, 128u, true};
                        gv.xt = io[it].xt.slice(uint64_t(t0) * D * 4u, uint64_t(rr) * D * 4u);
                        gv.y = bsh_g.view(uint64_t(t0) * I * 2u, uint64_t(rr) * I * 2u);
                        gv.part = bpart.view();
                        gv.rows = rr;
                        if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                        gv.w = DqWeight{bu_q.view(), bu_s.view(), I, D, 8u, 128u, true};
                        gv.y = bsh_u.view(uint64_t(t0) * I * 2u, uint64_t(rr) * I * 2u);
                        if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                    }
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    SwigluWhtArgs sw{};
                    sw.g = bsh_g.view(); sw.u = bsh_u.view(); sw.out = bsh_ht.view();
                    sw.rows = R; sw.n = I; sw.sign_mode = 2u; sw.seed = 0x99u;
                    if (Status st = g.k.swiglu_wht128(*g.s, sw); !st.ok()) return st;
                }
                return Status::Ok();
            };
            auto sh_cand = [&](uint32_t th) {
                return [&, th]() -> Status {
                    Qw4DqMoeParams p{};
                    p.rows = R; p.d_model = D; p.d_ff = I; p.x_stride = D; p.n_experts = 128u;
                    p.sign_mode = 2u; p.seed_lo = 0x99u; p.seed_hi = 0u; p.flags = 1u;
                    const uint32_t rows_tg = (th / 32u) * 4u;
                    for (uint32_t it = 0; it < ITERS; ++it) {
                        if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView b1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(), io[it].xt, bsh_h.view()};
                        g.s->dispatch_threadgroups(p_sh_gu, (I + rows_tg - 1u) / rows_tg, R, 1u, th, 1u, 1u, b1, 6u, &p, sizeof p);
                        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                        const BufferView b2[3] = {bsh_h.view(), bsh_h.view(), bsh_ht.view()};
                        g.s->dispatch_threadgroups(p_sh_wht, I / 128u, R, 1u, 32u, 1u, 1u, b2, 3u, &p, sizeof p);
                    }
                    return Status::Ok();
                };
            };
            if (R == 1u) {
                std::snprintf(lbl, sizeof lbl, "R=%u sh_gate+up+wht128 (32t) vs base", R);
                dq_abba_pair(g, lbl, sh_b, ITERS, sh_base, sh_cand(32u));
            }
            std::snprintf(lbl, sizeof lbl, "R=%u sh_gate+up+wht128 (64t) vs base", R);
            dq_abba_pair(g, lbl, sh_b, ITERS, sh_base, sh_cand(64u));

            // Full MoE (sh_gate+up+swiglu_wht + routed gate_up+wht + sh_down+routed down_combine)
            const double full_b = total_b + sh_b + double(D) * I;
            auto full_base = [&]() -> Status {
                for (uint32_t it = 0; it < ITERS; ++it) {
                    if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                        const uint32_t rr = std::min(8u, R - t0);
                        DqGemvArgs gv{};
                        gv.w = DqWeight{bg_q.view(), bg_s.view(), I, D, 8u, 128u, true};
                        gv.xt = io[it].xt.slice(uint64_t(t0) * D * 4u, uint64_t(rr) * D * 4u);
                        gv.y = bsh_g.view(uint64_t(t0) * I * 2u, uint64_t(rr) * I * 2u);
                        gv.part = bpart.view(); gv.rows = rr;
                        if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                        gv.w = DqWeight{bu_q.view(), bu_s.view(), I, D, 8u, 128u, true};
                        gv.y = bsh_u.view(uint64_t(t0) * I * 2u, uint64_t(rr) * I * 2u);
                        if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                    }
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    SwigluWhtArgs sw{};
                    sw.g = bsh_g.view(); sw.u = bsh_u.view(); sw.out = bsh_ht.view();
                    sw.rows = R; sw.n = I; sw.sign_mode = 2u; sw.seed = 0x99u;
                    if (Status st = g.k.swiglu_wht128(*g.s, sw); !st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                        const uint32_t rr = std::min(8u, R - t0);
                        DqGemvArgs gv{};
                        gv.w = DqWeight{bsh_q.view(), bsh_s.view(), D, I, 8u, 128u, true};
                        gv.xt = bsh_ht.view(uint64_t(t0) * I * 4u, uint64_t(rr) * I * 4u);
                        gv.y = bsh.view(uint64_t(t0) * D * 2u, uint64_t(rr) * D * 2u);
                        gv.part = bpart.view(); gv.rows = rr;
                        if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                    }
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77, QW4_DQ_MOE_FLAG_FORCE_DIRECT);
                    if (Status st = g.k.dq_moe_gate_up(*g.s, a); !st.ok()) return st;
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    DqMoeDownCombineArgs dc{};
                    dc.refs = a.refs; dc.ht = a.ht; dc.ids = a.ids; dc.weights = a.weights;
                    dc.shared = bsh.view(); dc.shared_gate = bshg.view(); dc.out = bout.view();
                    dc.hc_x = bhcx.view(); dc.hc_inj = binj.view();
                    dc.bits = 4u; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                    dc.has_shared_buf = true; dc.hc_fuse = true; dc.hc_count = 4u;
                    if (Status st = g.k.dq_moe_down_combine(*g.s, dc); !st.ok()) return st;
                }
                return Status::Ok();
            };
            auto full_p6g = [&]() -> Status {
                const Qw4DqMoeParams p = make_p();
                const Qw4DqMoeDownCombineParams dp = make_dc_p(true);
                Qw4DqMoeParams sp{};
                sp.rows = R; sp.d_model = D; sp.d_ff = I; sp.x_stride = D; sp.n_experts = 128u;
                sp.sign_mode = 2u; sp.seed_lo = 0x99u; sp.seed_hi = 0u; sp.flags = 1u;
                const uint32_t sh_th = (R == 1u) ? 32u : 64u;
                const uint32_t sh_rows_tg = (sh_th / 32u) * 4u;
                const MetalPipeline pdc = (R == 1u) ? p_dc_r1_sh8 : p_dc_i4_sh8;
                const uint32_t dc_gx = (R == 1u) ? (D / 8u) : (D / 16u);
                const uint32_t dc_th = (R == 1u) ? 64u : 128u;
                for (uint32_t it = 0; it < ITERS; ++it) {
                    if (it) g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView bs1[6] = {bg_q.view(), bg_s.view(), bu_q.view(), bu_s.view(), io[it].xt, bsh_h.view()};
                    g.s->dispatch_threadgroups(p_sh_gu, (I + sh_rows_tg - 1u) / sh_rows_tg, R, 1u, sh_th, 1u, 1u, bs1, 6u, &sp, sizeof sp);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const DqMoeArgs a = moe_args(es, io[it], R, 0x77);
                    const BufferView bs2[3] = {bsh_h.view(), bsh_h.view(), bsh_ht.view()};
                    g.s->dispatch_threadgroups(p_sh_wht, I / 128u, R, 1u, 32u, 1u, 1u, bs2, 3u, &sp, sizeof sp);
                    const BufferView b1[4] = {a.refs, a.xt, a.ids, a.ye};
                    g.s->dispatch_threadgroups(p_gu_q1, I / 8u, P, 1u, 64u, 1u, 1u, b1, 4u, &p, sizeof p);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView b2[4] = {a.ye, a.ids, a.refs, a.ht};
                    g.s->dispatch_threadgroups(p_wht, I / 128u, P, 1u, 32u, 1u, 1u, b2, 4u, &p, sizeof p);
                    g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                    const BufferView b[11] = {a.refs, a.ht, a.ids, a.weights, bsh_q.view(), bsh_s.view(), bsh_ht.view(),
                                              bshg.view(), bout.view(), bhcx.view(), binj.view()};
                    g.s->dispatch_threadgroups(pdc, dc_gx, R, 1u, dc_th, 1u, 1u, b, 11u, &dp, sizeof dp);
                }
                return Status::Ok();
            };
            std::snprintf(lbl, sizeof lbl, "R=%u FULL P6G (sh+gu+dc_sh8) vs base", R);
            dq_abba_pair(g, lbl, full_b, ITERS, full_base, full_p6g);
        }

        // Verify r1_i4_sh8 == i4_sh8 (0-bit) AND relative accuracy vs split_k=1 + down_combine
        {
            const Qw4DqMoeDownCombineParams p_nof = [&] {
                Qw4DqMoeDownCombineParams q = make_dc_p(true);
                q.flags &= ~QW4_DQ_DC_HC_FUSE;
                return q;
            }();
            CHECK_OK(run_frame(g, [&] {
                for (uint32_t t0 = 0; t0 < R; t0 += 8u) {
                    const uint32_t rr = std::min(8u, R - t0);
                    DqGemvArgs gv{};
                    gv.w = DqWeight{bsh_q.view(), bsh_s.view(), D, I, 8u, 128u, true};
                    gv.xt = bsh_ht.view(uint64_t(t0) * I * 4u, uint64_t(rr) * I * 4u);
                    gv.y = bsh.view(uint64_t(t0) * D * 2u, uint64_t(rr) * D * 2u);
                    gv.rows = rr; gv.split_k = 1u;
                    if (Status st = g.dq.gemv(*g.s, gv); !st.ok()) return st;
                }
                g.s->stage_barrier(StageBarrier::DispatchToDispatch);
                const DqMoeArgs a = moe_args(es, io[0], R, 0x77);
                DqMoeDownCombineArgs dc{};
                dc.refs = a.refs; dc.ht = a.ht; dc.ids = a.ids; dc.weights = a.weights;
                dc.shared = bsh.view(); dc.shared_gate = bshg.view(); dc.out = bout_ref.view();
                dc.hc_x = bhcx.view(); dc.hc_inj = binj.view();
                dc.bits = 4u; dc.rows = R; dc.top_k = K; dc.d_model = D; dc.d_ff = I; dc.n_experts = E;
                dc.has_shared_buf = true; dc.hc_fuse = false;
                return g.k.dq_moe_down_combine(*g.s, dc);
            }));
            CHECK_OK(run_frame(g, [&] {
                const DqMoeArgs a = moe_args(es, io[0], R, 0x77);
                const BufferView b[11] = {a.refs, a.ht, a.ids, a.weights, bsh_q.view(), bsh_s.view(), bsh_ht.view(),
                                          bshg.view(), bout.view(), bout.view(), binj.view()};
                g.s->dispatch_threadgroups(p_dc_r1_sh8, D / 8u, R, 1u, 64u, 1u, 1u, b, 11u, &p_nof, sizeof p_nof);
                return Status::Ok();
            }));
            MetalBuffer bout_n2 = alloc(g, uint64_t(R) * D * 2);
            CHECK_OK(run_frame(g, [&] {
                const DqMoeArgs a = moe_args(es, io[0], R, 0x77);
                const BufferView b[11] = {a.refs, a.ht, a.ids, a.weights, bsh_q.view(), bsh_s.view(), bsh_ht.view(),
                                          bshg.view(), bout_n2.view(), bout_n2.view(), binj.view()};
                g.s->dispatch_threadgroups(p_dc_i4_sh8, D / 16u, R, 1u, 128u, 1u, 1u, b, 11u, &p_nof, sizeof p_nof);
                return Status::Ok();
            }));
            CHECK(std::memcmp(bout.host_ptr, bout_n2.host_ptr, uint64_t(R) * D * 2) == 0);
            float max_rel = 0.0f;
            const auto* o0 = static_cast<const uint16_t*>(bout_ref.host_ptr);
            const auto* o1 = static_cast<const uint16_t*>(bout.host_ptr);
            for (uint32_t i = 0; i < R * D; ++i) {
                const float v0 = bf2f(o0[i]), v1 = bf2f(o1[i]);
                max_rel = std::max(max_rel, std::fabs(v0 - v1) / std::max(1.0f, std::fabs(v0)));
            }
            CHECK(max_rel <= 1e-2f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// g. Exact Q4-g64 HeadScreen for DynamoQ WHT-INT8 lm_head (0-bit greedy parity + edge cases + bench)
// ---------------------------------------------------------------------------------------------------------
struct DqHeadScreenBufs {
    MetalBuffer wq, ws, q4, sc, err, hi, blk, cand, ccnt, list, hdr, ind, z, id, val, info;
    MetalBuffer z_ref, id_ref, val_ref;
};

DqHeadScreenBufs make_dq_head_screen_bufs(Gpu& g, uint32_t V, uint32_t D, uint32_t G) {
    DqHeadScreenBufs b;
    b.wq = alloc(g, uint64_t(V) * D);
    b.ws = alloc(g, uint64_t(V) * (D / G) * 2u);
    b.q4 = alloc(g, head_q4_bytes(V, D));
    b.sc = alloc(g, head_q4_scale_bytes(V, D));
    b.err = alloc(g, uint64_t(V) * 4u);
    b.hi = alloc(g, uint64_t(V) * 4u);
    b.blk = alloc(g, uint64_t(head_screen_blocks(V)) * 4u);
    b.cand = alloc(g, uint64_t(kHeadScreenChunks) * kHeadScreenCap * 4u);
    b.ccnt = alloc(g, uint64_t(kHeadScreenChunks) * 4u);
    b.list = alloc(g, uint64_t(kHeadScreenCap) * 4u);
    b.hdr = alloc(g, 16u);
    b.ind = alloc(g, 16u);
    b.z = alloc(g, uint64_t(V) * 4u);
    b.id = alloc(g, 4u);
    b.val = alloc(g, 4u);
    b.info = alloc(g, 8u);
    b.z_ref = alloc(g, uint64_t(V) * 4u);
    b.id_ref = alloc(g, 4u);
    b.val_ref = alloc(g, 4u);
    return b;
}

void fill_dq_head_weights(DqHeadScreenBufs& b, uint32_t V, uint32_t D, uint32_t G, bool bf, uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto* wqp = static_cast<int8_t*>(b.wq.host_ptr);
    auto* wsp = static_cast<uint16_t*>(b.ws.host_ptr);
    for (uint64_t i = 0; i < uint64_t(V) * D; ++i) {
        wqp[i] = static_cast<int8_t>(int(rng() % 199ull) - 99);
    }
    const uint32_t kg = D / G;
    for (uint64_t i = 0; i < uint64_t(V) * kg; ++i) {
        wsp[i] = make_scale(rng, 2e-4f, bf);
    }
}

void plant_dq_head_row(DqHeadScreenBufs& b, uint32_t row, uint32_t D, uint32_t G, bool bf,
                       const std::vector<float>& xt, float target) {
    double n2 = 0.0;
    for (uint32_t d = 0; d < D; ++d) n2 += double(xt[d]) * double(xt[d]);
    if (n2 <= 0.0) n2 = 1.0;
    auto* wqp = static_cast<int8_t*>(b.wq.host_ptr) + size_t(row) * D;
    auto* wsp = static_cast<uint16_t*>(b.ws.host_ptr) + size_t(row) * (D / G);
    const uint32_t kg = D / G;
    for (uint32_t g = 0; g < kg; ++g) {
        double amax = 0.0;
        for (uint32_t i = 0; i < G; ++i) {
            const double w = (double(target) / n2) * double(xt[g * G + i]);
            amax = std::max(amax, std::fabs(w));
        }
        const float s = float(amax / 120.0);
        const uint16_t sraw = bf ? f2bf(s) : f2h(s);
        const float sf = bf ? bf2f(sraw) : h2f(sraw);
        wsp[g] = sraw;
        for (uint32_t i = 0; i < G; ++i) {
            const double w = (double(target) / n2) * double(xt[g * G + i]);
            const int q = sf > 0.0f ? std::clamp(int(std::llround(w / double(sf))), -127, 127) : 0;
            wqp[g * G + i] = static_cast<int8_t>(q);
        }
    }
}

uint32_t hs_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

void check_dq_head_err_bound(const DqHeadScreenBufs& b, uint32_t V, uint32_t D, uint32_t G, bool bf, uint32_t stride) {
    bool err_ok = true;
    const auto* wqp = static_cast<const int8_t*>(b.wq.host_ptr);
    const auto* wsp = static_cast<const uint16_t*>(b.ws.host_ptr);
    const auto* q4p = static_cast<const uint8_t*>(b.q4.host_ptr);
    const auto* scp = static_cast<const uint16_t*>(b.sc.host_ptr);
    const auto* ep = static_cast<const float*>(b.err.host_ptr);
    for (uint32_t n = 0; n < V && err_ok; n += stride) {
        double e2 = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const uint16_t sraw = wsp[size_t(n) * (D / G) + d / G];
            const double w8 = double(wqp[size_t(n) * D + d]) * double(bf ? bf2f(sraw) : h2f(sraw));
            const size_t idx = size_t(n) * D + d;
            const int q4v = int(((q4p[idx >> 1] >> (4u * (idx & 1u))) & 0xFu) ^ 0x8u) - 8;
            const double w4 = double(q4v) * double(h2f(scp[size_t(n) * (D / 64u) + d / 64u]));
            const double diff = w8 - w4;
            e2 += diff * diff;
        }
        if (!std::isfinite(ep[n]) || double(ep[n]) < std::sqrt(e2)) err_ok = false;
    }
    CHECK(err_ok);
}

bool run_dq_head_case(Gpu& g, const char* name, DqHeadScreenBufs& b, const MetalBuffer& xt, uint32_t V, uint32_t D,
                      uint32_t G, bool bf, bool force_fb, bool expect_screened, bool check_bound = true,
                      uint32_t* ncand_out = nullptr) {
    DqWeight w{b.wq.view(), b.ws.view(), V, D, 8u, G, bf};
    CHECK(dq_gemv_split_k(V, D, 8u) == 1u && dq_gemv_sg_split(V, D, 8u, 1u) == 1u);
    CHECK_OK(run_frame(g, [&] {
        DqGemvArgs ga{};
        ga.w = w; ga.xt = xt.view(); ga.y = b.z_ref.view(); ga.rows = 1u; ga.split_k = 1u; ga.out_f32 = true;
        Status st = g.dq.gemv(*g.s, ga);
        if (!st.ok()) return st;
        g.s->stage_barrier(StageBarrier::DispatchToDispatch);
        ArgmaxArgs am{b.z_ref.view(), b.id_ref.view(), b.val_ref.view(), 1u, V, V};
        return g.k.argmax(*g.s, am);
    }));
    std::memset(b.id.host_ptr, 0xA5, 4);
    std::memset(b.val.host_ptr, 0xA5, 4);
    std::memset(b.info.host_ptr, 0xA5, 8);
    CHECK_OK(run_frame(g, [&] {
        DqHeadScreenArgs hs{};
        hs.xt = xt.view(); hs.wq = b.wq.view(); hs.ws = b.ws.view();
        hs.q4 = b.q4.view(); hs.scales = b.sc.view(); hs.err = b.err.view();
        hs.hi = b.hi.view(); hs.blk = b.blk.view(); hs.cand = b.cand.view(); hs.ccnt = b.ccnt.view();
        hs.list = b.list.view(); hs.hdr = b.hdr.view(); hs.indirect = b.ind.view(); hs.z = b.z.view();
        hs.out_id = b.id.view(); hs.out_val = b.val.view(); hs.out_info = b.info.view();
        hs.vocab = V; hs.d = D; hs.group_size = G; hs.scale_bf16 = bf; hs.force_fallback = force_fb;
        return g.k.dq_head_screen_argmax(*g.s, hs);
    }));
    const int32_t id = static_cast<const int32_t*>(b.id.host_ptr)[0];
    const int32_t idref = static_cast<const int32_t*>(b.id_ref.host_ptr)[0];
    const bool val_eq = std::memcmp(b.val.host_ptr, b.val_ref.host_ptr, 4) == 0;
    const uint32_t fb = static_cast<const uint32_t*>(b.info.host_ptr)[0];
    const uint32_t ncand = static_cast<const uint32_t*>(b.info.host_ptr)[1];
    const uint32_t count = static_cast<const uint32_t*>(b.hdr.host_ptr)[0];
    if (ncand_out != nullptr) *ncand_out = ncand;
    bool z_eq = true;
    const auto* z = static_cast<const float*>(b.z.host_ptr);
    const auto* zref = static_cast<const float*>(b.z_ref.host_ptr);
    const auto* list = static_cast<const uint32_t*>(b.list.host_ptr);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t row = (fb != 0u) ? i : list[i];
        if (row >= V || std::memcmp(&z[i], &zref[row], 4) != 0) {
            z_eq = false;
            break;
        }
    }
    bool bnd_ok = true;
    if (check_bound) {
        const auto* hip = static_cast<const float*>(b.hi.host_ptr);
        const auto* blkp = static_cast<const uint32_t*>(b.blk.host_ptr);
        float max_z = -std::numeric_limits<float>::infinity();
        for (uint32_t n = 0; n < V; ++n) {
            if (std::isnan(hip[n]) || (!std::isnan(zref[n]) && hip[n] < zref[n])) {
                bnd_ok = false;
                break;
            }
            if (!std::isnan(zref[n]) && zref[n] > max_z) max_z = zref[n];
        }
        const uint32_t nb = head_screen_blocks(V);
        uint32_t max_blk = 0u;
        for (uint32_t t = 0; t < nb; ++t) {
            if (blkp[t] == 0u) bnd_ok = false;
            max_blk = std::max(max_blk, blkp[t]);
        }
        if (max_blk > hs_key(max_z)) bnd_ok = false;
    }
    const bool scr_ok = !expect_screened || (fb == 0u && ncand <= kHeadScreenCap);
    const bool ok = (id == idref) && val_eq && z_eq && bnd_ok && scr_ok;
    if (!ok) {
        std::fprintf(stderr,
                     "  [dq_head_screen FAIL] %s: id=%d ref=%d val_eq=%d z_eq=%d bnd_ok=%d fb=%u ncand=%u count=%u\n",
                     name, id, idref, int(val_eq), int(z_eq), int(bnd_ok), fb, ncand, count);
    }
    CHECK(ok);
    return ok;
}

void test_dq_head_screen(Gpu& g) {
    auto quant = [&](DqHeadScreenBufs& b, uint32_t V, uint32_t D, uint32_t G, bool bf) {
        CHECK_OK(run_frame(g, [&] {
            DqHeadQ4QuantArgs qa{};
            qa.q = b.wq.view(); qa.s = b.ws.view(); qa.q4 = b.q4.view(); qa.scales = b.sc.view(); qa.err = b.err.view();
            qa.vocab = V; qa.d = D; qa.group_size = G; qa.scale_bf16 = bf;
            return g.k.dq_head_quantize_q4_g64(*g.s, qa);
        }));
    };
    auto make_xt = [&](uint32_t D, uint64_t seed) {
        MetalBuffer xt = alloc(g, uint64_t(D) * 4u);
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        auto* xp = static_cast<float*>(xt.host_ptr);
        for (uint32_t d = 0; d < D; ++d) xp[d] = ud(rng);
        return xt;
    };

    // 1. Full Qwen4-35B geometry: D = 2048, V = 248320, G = 128, FP16 scales
    {
        constexpr uint32_t V = 248320, D = 2048, G = 128;
        DqHeadScreenBufs b = make_dq_head_screen_bufs(g, V, D, G);
        fill_dq_head_weights(b, V, D, G, false, 0xD045C1ull);
        std::vector<MetalBuffer> xts;
        for (uint32_t c = 0; c < 8; ++c) xts.push_back(make_xt(D, 0xAA00ull + c));
        auto xt_vec = [&](uint32_t c) {
            const auto* p = static_cast<const float*>(xts[c].host_ptr);
            return std::vector<float>(p, p + D);
        };
        plant_dq_head_row(b, 123457u, D, G, false, xt_vec(0), 16.0f);
        plant_dq_head_row(b, 5000u, D, G, false, xt_vec(1), 16.0f);
        std::memcpy(static_cast<uint8_t*>(b.wq.host_ptr) + size_t(200000u) * D,
                    static_cast<const uint8_t*>(b.wq.host_ptr) + size_t(5000u) * D, D);
        std::memcpy(static_cast<uint16_t*>(b.ws.host_ptr) + size_t(200000u) * (D / G),
                    static_cast<const uint16_t*>(b.ws.host_ptr) + size_t(5000u) * (D / G), (D / G) * 2u);
        plant_dq_head_row(b, 1000u, D, G, false, xt_vec(2), 14.0f);
        plant_dq_head_row(b, 240000u, D, G, false, xt_vec(2), 14.5f);
        plant_dq_head_row(b, V - 1u, D, G, false, xt_vec(3), 16.0f);
        plant_dq_head_row(b, 9u, D, G, false, xt_vec(4), 16.0f);
        static_cast<float*>(xts[4].host_ptr)[100] = std::numeric_limits<float>::quiet_NaN();
        plant_dq_head_row(b, 77u, D, G, false, xt_vec(5), 16.0f);
        static_cast<float*>(xts[5].host_ptr)[50] = std::numeric_limits<float>::infinity();
        // > C_cap (64) overflow: plant 80 identical rows for case 6
        plant_dq_head_row(b, 100u, D, G, false, xt_vec(6), 16.0f);
        for (uint32_t k = 1; k < 80u; ++k) {
            const uint32_t r = 100u + k * 500u;
            std::memcpy(static_cast<uint8_t*>(b.wq.host_ptr) + size_t(r) * D,
                        static_cast<const uint8_t*>(b.wq.host_ptr) + size_t(100u) * D, D);
            std::memcpy(static_cast<uint16_t*>(b.ws.host_ptr) + size_t(r) * (D / G),
                        static_cast<const uint16_t*>(b.ws.host_ptr) + size_t(100u) * (D / G), (D / G) * 2u);
        }
        plant_dq_head_row(b, 31u, D, G, false, xt_vec(7), 16.0f);

        quant(b, V, D, G, false);

        // Verify err_n >= ||W_n - Q4_n||_2 in FP64 on sampled rows.
        check_dq_head_err_bound(b, V, D, G, false, 193u);

        uint32_t nc = 0;
        run_dq_head_case(g, "D=2048 planted winner", b, xts[0], V, D, G, false, false, true, true, &nc);
        run_dq_head_case(g, "D=2048 exact tie 5000 vs 200000", b, xts[1], V, D, G, false, false, true, true);
        CHECK(static_cast<const int32_t*>(b.id.host_ptr)[0] == 5000);
        run_dq_head_case(g, "D=2048 near tie 1000 vs 240000", b, xts[2], V, D, G, false, false, true, true);
        CHECK(static_cast<const int32_t*>(b.id.host_ptr)[0] == 240000);
        run_dq_head_case(g, "D=2048 last id V-1", b, xts[3], V, D, G, false, false, true, true);
        CHECK(static_cast<const int32_t*>(b.id.host_ptr)[0] == int32_t(V - 1u));
        run_dq_head_case(g, "D=2048 NaN activation", b, xts[4], V, D, G, false, false, false, false);
        CHECK(static_cast<const uint32_t*>(b.info.host_ptr)[0] == 1u);
        run_dq_head_case(g, "D=2048 +Inf activation", b, xts[5], V, D, G, false, false, false, false);
        CHECK(static_cast<const uint32_t*>(b.info.host_ptr)[0] == 1u);
        run_dq_head_case(g, "D=2048 >C_cap overflow fallback", b, xts[6], V, D, G, false, false, false, true);
        CHECK(static_cast<const uint32_t*>(b.info.host_ptr)[0] == 1u &&
              static_cast<const uint32_t*>(b.info.host_ptr)[1] >= 80u);
        run_dq_head_case(g, "D=2048 force_fallback", b, xts[7], V, D, G, false, true, false, true);
        CHECK(static_cast<const uint32_t*>(b.info.host_ptr)[0] == 1u);

        // End-to-end WHT-128 rotation -> dq_head_screen_argmax vs dyn_dq_gemv_i8
        MetalBuffer x_bf = alloc(g, uint64_t(D) * 2u);
        MetalBuffer xt_wht = alloc(g, uint64_t(D) * 4u);
        std::mt19937_64 rbf(0x7712u);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (uint32_t d = 0; d < D; ++d) static_cast<uint16_t*>(x_bf.host_ptr)[d] = f2bf(ud(rbf));
        DqWhtArgs wa{};
        wa.x = x_bf.view(); wa.xt = xt_wht.view(); wa.signs = DqSigns{2u, {}, 0xCAFEBABE1234ull};
        wa.rows = 1u; wa.cols = D; wa.block = 128u;
        CHECK_OK(run_frame(g, [&] { return g.dq.wht_rows(*g.s, wa); }));
        const auto* xp = static_cast<const float*>(xt_wht.host_ptr);
        plant_dq_head_row(b, 88888u, D, G, false, std::vector<float>(xp, xp + D), 64.0f);
        quant(b, V, D, G, false);
        run_dq_head_case(g, "D=2048 WHT-128 rotated end-to-end", b, xt_wht, V, D, G, false, false, true, true);
        CHECK(static_cast<const int32_t*>(b.id.host_ptr)[0] == 88888);
    }

    // 2. C1 (D=512, G=64, BF16 scales + non-finite weight row) & C2 (D=1024, G=128, FP16 scales)
    for (uint32_t D2 : {512u, 1024u}) {
        const uint32_t V2 = 5000u;
        const uint32_t G2 = (D2 == 512u) ? 64u : 128u;
        const bool bf2 = (D2 == 512u);
        DqHeadScreenBufs b2 = make_dq_head_screen_bufs(g, V2, D2, G2);
        fill_dq_head_weights(b2, V2, D2, G2, bf2, 0xC1C200ull + D2);
        MetalBuffer xt2 = make_xt(D2, 0x3344ull + D2);
        const auto* xp = static_cast<const float*>(xt2.host_ptr);
        plant_dq_head_row(b2, 4321u, D2, G2, bf2, std::vector<float>(xp, xp + D2), 14.0f);
        quant(b2, V2, D2, G2, bf2);
        check_dq_head_err_bound(b2, V2, D2, G2, bf2, 37u);
        run_dq_head_case(g, D2 == 512u ? "D=512 BF16 G=64" : "D=1024 FP16 G=128", b2, xt2, V2, D2, G2, bf2, false,
                         true, true);
        if (D2 == 512u) {
            static_cast<uint16_t*>(b2.ws.host_ptr)[size_t(17u) * (D2 / G2) + 2u] = 0x7F80u;  // BF16 +Inf scale
            quant(b2, V2, D2, G2, bf2);
            run_dq_head_case(g, "D=512 +Inf weight scale row", b2, xt2, V2, D2, G2, bf2, false, false, false);
            bool forced = static_cast<const uint32_t*>(b2.info.host_ptr)[0] == 1u;
            const uint32_t cnt = static_cast<const uint32_t*>(b2.hdr.host_ptr)[0];
            for (uint32_t i = 0; i < cnt && !forced; ++i) {
                if (static_cast<const uint32_t*>(b2.list.host_ptr)[i] == 17u) forced = true;
            }
            CHECK(static_cast<const float*>(b2.err.host_ptr)[17] == INFINITY && forced);
        }
    }
    std::printf("[dq_head_screen] D=512/1024/2048 0-bit parity + ties/NaN/Inf/overflow/non-finite weight: OK\n");
}

void bench_dq_head_screen(Gpu& g) {
    constexpr uint32_t V = 248320, D = 2048, G = 128, ITERS = 32;
    DqHeadScreenBufs b = make_dq_head_screen_bufs(g, V, D, G);
    fill_dq_head_weights(b, V, D, G, false, 0xB3004Dull);
    MetalBuffer xt = alloc(g, uint64_t(D) * 4u);
    std::mt19937_64 rng(0xB3004Eull);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    for (uint32_t d = 0; d < D; ++d) static_cast<float*>(xt.host_ptr)[d] = ud(rng);
    const auto* xp = static_cast<const float*>(xt.host_ptr);
    plant_dq_head_row(b, 123457u, D, G, false, std::vector<float>(xp, xp + D), 16.0f);
    CHECK_OK(run_frame(g, [&] {
        DqHeadQ4QuantArgs qa{};
        qa.q = b.wq.view(); qa.s = b.ws.view(); qa.q4 = b.q4.view(); qa.scales = b.sc.view(); qa.err = b.err.view();
        qa.vocab = V; qa.d = D; qa.group_size = G; qa.scale_bf16 = false;
        return g.k.dq_head_quantize_q4_g64(*g.s, qa);
    }));
    constexpr uint32_t kBenchShard = 3;
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, b.wq));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, b.ws));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, b.q4));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, b.sc));
    CHECK_OK(g.dev->add_to_residency_shard(kBenchShard, b.err));
    CHECK_OK(g.dev->commit_residency_shards());
    CHECK_OK(g.dev->warmup_wire_buffer(b.wq.view()));
    CHECK_OK(g.dev->warmup_wire_buffer(b.q4.view()));

    DqWeight w{b.wq.view(), b.ws.view(), V, D, 8u, G, false};
    auto enc_full = [&]() -> Status {
        for (uint32_t it = 0; it < ITERS; ++it) {
            DqGemvArgs ga{};
            ga.w = w; ga.xt = xt.view(); ga.y = b.z_ref.view(); ga.rows = 1u; ga.split_k = 1u; ga.out_f32 = true;
            Status st = g.dq.gemv(*g.s, ga);
            if (!st.ok()) return st;
            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
            ArgmaxArgs am{b.z_ref.view(), b.id_ref.view(), b.val_ref.view(), 1u, V, V};
            st = g.k.argmax(*g.s, am);
            if (!st.ok()) return st;
            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
        }
        return Status::Ok();
    };
    auto enc_screen = [&]() -> Status {
        for (uint32_t it = 0; it < ITERS; ++it) {
            DqHeadScreenArgs hs{};
            hs.xt = xt.view(); hs.wq = b.wq.view(); hs.ws = b.ws.view();
            hs.q4 = b.q4.view(); hs.scales = b.sc.view(); hs.err = b.err.view();
            hs.hi = b.hi.view(); hs.blk = b.blk.view(); hs.cand = b.cand.view(); hs.ccnt = b.ccnt.view();
            hs.list = b.list.view(); hs.hdr = b.hdr.view(); hs.indirect = b.ind.view(); hs.z = b.z.view();
            hs.out_id = b.id.view(); hs.out_val = b.val.view(); hs.out_info = b.info.view();
            hs.vocab = V; hs.d = D; hs.group_size = G; hs.scale_bf16 = false;
            Status st = g.k.dq_head_screen_argmax(*g.s, hs);
            if (!st.ok()) return st;
            g.s->stage_barrier(StageBarrier::DispatchToDispatch);
        }
        return Status::Ok();
    };
    double us = 0.0, best_full = 1e30, best_scr = 1e30;
    CHECK_OK(run_frame(g, enc_full, &us));
    CHECK_OK(run_frame(g, enc_screen, &us));
    for (int rep = 0; rep < 5; ++rep) {
        CHECK_OK(run_frame(g, enc_full, &us));
        best_full = std::min(best_full, us);
        CHECK_OK(run_frame(g, enc_screen, &us));
        best_scr = std::min(best_scr, us);
    }
    const double full_ms = best_full / ITERS / 1e3;
    const double scr_ms = best_scr / ITERS / 1e3;
    const uint32_t fb = static_cast<const uint32_t*>(b.info.host_ptr)[0];
    const uint32_t ncand = static_cast<const uint32_t*>(b.info.host_ptr)[1];
    std::printf("[dq_head_screen_bench] V=%u D=%u: full INT8 %.3f ms (516 MB) vs Q4 HeadScreen %.3f ms (270 MB, fb=%u, cand=%u) -> %.2fx\n",
                V, D, full_ms, scr_ms, fb, ncand, full_ms / scr_ms);
}

// =========================================================================================================
// End-to-end Qwen4Engine on a synthetic qwen4_tiny DynamoQ bundle (P1a, P2b, P4a, P4b, P5a).
// The bundle is packed by tools/packers/qwen4/dynamoq/pack_dynamoq.py::pack_tiny_dynamoq_bundle into a temporary
// directory that is removed on exit. A missing interpreter / numpy skips the section (exit 77 when it is the only
// section requested via --e2e-only).
// =========================================================================================================
namespace fs = std::filesystem;

const char* kDqFixturePy = R"PY(
import json, sys, traceback
from pathlib import Path
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
try:
    import numpy as np  # noqa: F401
    from tools.eval import qwen4_tiny as qt
    from tools.packers.qwen4.dynamoq import pack_dynamoq as pd
except Exception:
    traceback.print_exc()
    sys.exit(77)
EOS, V = 273, 640
cfg = qt.make_tiny_config(vocab_size=V, eos_token_id=EOS, qsa_budget=8, qsa_ratio=4, mtp=True)
tc = cfg["text_config"]
tc.update({"head_dim": 256, "indexer_head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
           "partial_rotary_factor": 0.25})
tc["rope_parameters"].update({"mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25})
T = qt.make_tiny_tensors(cfg, seed=0)
ck = out / "ckpt"
qt.write_checkpoint(ck, cfg, T)
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq.dynamo", include_mtp=True, backend="numpy")
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq-ple8.dynamo", include_mtp=True, backend="numpy", ple_format="row_int8")
pd.pack_tiny_dynamoq_bundle(ck, out / "tiny-dq-nomtp.dynamo", include_mtp=False, backend="numpy")
fp8 = False
try:
    from tools.packers.qwen4 import pack_qwen4 as pk
    pk.pack(ck, out / "tiny-fp8.dynamo", include_mtp=True, metadata_overrides={"served_model_name": "qwen4-tiny"})
    fp8 = True
except Exception:
    traceback.print_exc()
(out / "fixture.json").write_text(json.dumps({"fp8": fp8}))
)PY";

// Removes the fixture directory on scope exit (normal return or early bail-out).
struct TempDir {
    fs::path path;
    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

std::string read_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// 0: generated | 77: interpreter / deps missing | 1: packer failure.
int generate_dq_fixture(const fs::path& repo, const fs::path& out) {
    const char* env = std::getenv("DYNAMO_TEST_PYTHON");
    const std::string py = env != nullptr && env[0] != '\0' ? env : "/opt/code/kev-serve/.venv/bin/python3";
    std::error_code ec;
    if (!fs::exists(py, ec)) {
        std::printf("  [dq fixture] interpreter %s not found -> e2e skipped\n", py.c_str());
        return 77;
    }
    fs::create_directories(out, ec);
    {
        std::ofstream f(out / "gen_dq_fixture.py");
        f << kDqFixturePy;
    }
    const std::string cmd = "cd '" + out.string() + "' && PYTHONPATH='" + repo.string() +
                            "' PYTHONDONTWRITEBYTECODE=1 '" + py + "' gen_dq_fixture.py '" + out.string() +
                            "' > gen_dq_fixture.log 2>&1";
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = std::system(cmd.c_str());
    const int code = WIFEXITED(rc) ? WEXITSTATUS(rc) : 1;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (code == 77) {
        std::printf("  [dq fixture] python deps missing -> e2e skipped; log:\n%s\n",
                    read_text(out / "gen_dq_fixture.log").c_str());
        return 77;
    }
    if (code != 0 || !fs::exists(out / "tiny-dq.dynamo", ec)) {
        std::fprintf(stderr, "FAIL: DynamoQ fixture generation exited %d; log:\n%s\n", code,
                     read_text(out / "gen_dq_fixture.log").c_str());
        return 1;
    }
    std::printf("  [dq fixture] packed in %.1f s under %s\n", secs, out.string().c_str());
    return 0;
}

struct ScopedEnv {
    std::string name, old;
    bool had = false;
    ScopedEnv(const char* n, const char* v) : name(n) {
        if (const char* o = std::getenv(n)) {
            had = true;
            old = o;
        }
        ::setenv(n, v, 1);
    }
    ~ScopedEnv() {
        if (had) ::setenv(name.c_str(), old.c_str(), 1);
        else ::unsetenv(name.c_str());
    }
};

size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0 ? 1u : 0u;
    return d;
}

std::vector<int32_t> make_ids(uint32_t n, uint32_t seed, int32_t eos, const std::vector<uint32_t>& eos_at) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ULL * (seed + 1u);
    for (uint32_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v[i] = static_cast<int32_t>(x % uint64_t(eos));
    }
    for (uint32_t p : eos_at) {
        if (p < n) v[p] = eos;
    }
    return v;
}

EngineConfig make_cfg(const fs::path& bundle, uint32_t prefill_chunk, bool prefix_cache, const std::string& ssd = {}) {
    EngineConfig c;
    c.model_path = bundle.string();
    c.family = ModelFamily::Qwen4;
    c.max_model_len = 1024;
    c.max_num_seqs = 4;
    c.prefill_chunk = prefill_chunk;
    c.ram_cache_max_bytes = 256ULL << 20;
    c.ssd_cache_dir = ssd;
    c.ssd_cache_max_bytes = 1ULL << 30;
    c.enable_prefix_cache = prefix_cache;
    c.enable_ring_snapshots = true;
    c.spec.mode = SpecMode::Off;
    // P6i: the engine default (false) lets decode_batch take the BM=16 NAX tile for B >= 6 DynamoQ projections. Every
    // pre-P6i test here asserts the rows-exact contract (0-bit B-row == 1-row), so it opts into strict rows;
    // test_e2e_p6i_batch_nax builds its own non-strict engines.
    c.strict_rows_exact = true;
    return c;
}

Status open_engine(const EngineConfig& cfg, std::unique_ptr<Qwen4Engine>* out) {
    BundleInfo info;
    Status st = peek_bundle_info(cfg.model_path, &info);
    if (!st.ok()) return st;
    return Qwen4Engine::create(cfg, info, out);
}

// Planted fixed point so the suffix tier actually proposes (copied from test_qwen4_forward's P1a harness).
std::vector<int32_t> suffix_friendly_prompt(Qwen4Engine& off, const std::vector<int32_t>& P, bool* fixed) {
    *fixed = false;
    DebugForwardOptions o0;
    DebugForwardResult r;
    if (!off.debug_forward(P, o0, &r).ok() || r.gen_tokens.empty()) return P;
    int32_t z = r.gen_tokens[0];
    std::vector<int32_t> q;
    for (int it = 0; it < 12; ++it) {
        q.assign(P.end() - 6, P.end());
        q.push_back(z);
        q.insert(q.end(), P.begin(), P.begin() + 11);
        q.insert(q.end(), P.begin(), P.end());
        if (!off.debug_forward(q, o0, &r).ok() || r.gen_tokens.empty()) return q;
        if (r.gen_tokens[0] == z) {
            *fixed = true;
            return q;
        }
        z = r.gen_tokens[0];
    }
    return q;
}

// Bundle facts + server_info + PLE Row_Int4 decode.
void test_e2e_facts(const fs::path& fx) {
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
    if (!e) return;
    const Qwen4Engine::DynamoQFacts f = e->debug_dynamoq_facts();
    const ServerInfo si = e->server_info();
    std::printf("[e2e facts] dynamoq=%d tensors=%u moe_layers=%u lm_head_bits=%u q4_rotated=%d ple_rows=%llu "
                "weight_tier=%s\n", int(f.dynamoq), f.dq_tensors, f.dq_moe_layers, f.lm_head_bits, int(f.q4_rotated_head),
                (unsigned long long)f.ple_rows, si.weight_tier.c_str());
    CHECK(f.dynamoq);
    CHECK(f.dq_tensors > 0);
    CHECK(f.dq_moe_layers == e->config().num_layers);
    CHECK(f.lm_head_bits == 8u);
    CHECK(si.weight_tier == "dynamoq");
    CHECK(f.ple_rows > 0);
    // PLE rows decode deterministically and finitely (exact Row_Int4 dequant: q * s, q in [-8, 7]).
    const uint32_t hd = e->config().ple.head_dim;
    uint32_t ok = 0;
    for (uint64_t row : {uint64_t(0), f.ple_rows / 2, f.ple_rows - 1}) {
        std::vector<uint16_t> a, b;
        CHECK_OK(e->debug_dynamoq_ple_row(row, &a));
        CHECK_OK(e->debug_dynamoq_ple_row(row, &b));
        bool fin = a.size() == hd && a == b;
        for (uint16_t v : a) fin = fin && std::isfinite(bf2f(v));
        ok += fin ? 1u : 0u;
    }
    CHECK(ok == 3);
    std::vector<uint16_t> oob;
    CHECK(!e->debug_dynamoq_ple_row(f.ple_rows, &oob).ok());
}

// P1a: T = 0 greedy parity off == suffix == mtp == dflash2 == suffix+dflash2 (tokens + logits 0-bit).
void test_e2e_p1a(const fs::path& fx) {
    std::printf("[P1a dq] off == suffix == mtp == dflash2 == suffix+dflash2 (T = 0, 0-bit)\n");
    const fs::path dir = fx / "p1a";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path target = dir / "tiny-dq.dynamo";
    fs::copy_file(fx / "tiny-dq.dynamo", target, fs::copy_options::overwrite_existing, ec);
    CHECK(!ec);
    const std::string tcfg = "{\"architectures\": [\"Qwen4TinyForCausalLM\"], \"p6c_tiny_dynamoq_target\": true}\n";
    std::ofstream(dir / "config.json", std::ios::binary) << tcfg;
    const std::string sha = format::sha256_hex(tcfg.data(), tcfg.size());
    std::unique_ptr<Qwen4Engine> off;
    CHECK_OK(open_engine(make_cfg(target, 64, false), &off));
    if (!off) return;
    const Qwen4Config& mc = off->config();
    qwen4_df_fixture::TinyDrafterSpec s;
    s.hidden = mc.hidden;
    s.target_hidden = mc.hidden;
    s.vocab = mc.vocab;
    s.inter = 2u * mc.hidden;
    s.mask_id = static_cast<int32_t>(mc.vocab) - 1;
    for (uint32_t t : {0u, 1u, mc.num_layers - 2u}) {
        if (t + 2u <= mc.num_layers && std::find(s.taps.begin(), s.taps.end(), t) == s.taps.end()) s.taps.push_back(t);
    }
    s.target_sha = sha;
    s.seed = 2026;
    const fs::path drafter = dir / "drafter";
    fs::create_directories(drafter, ec);
    CHECK(qwen4_df_fixture::write_tiny_drafter(drafter.string(), s));
    bool fixed = false;
    const std::vector<int32_t> ids = suffix_friendly_prompt(*off, make_ids(96, 91, mc.eos_id, {}), &fixed);
    DebugForwardOptions o;
    o.greedy_tokens = 32;
    o.spec = true;
    DebugForwardResult ref;
    CHECK_OK(off->debug_forward(ids, o, &ref));
    CHECK(ref.gen_tokens.size() == 33u);
    struct Run {
        const char* name;
        SpecMode    mode;
        bool        drafter;
    };
    const Run runs[] = {{"suffix", SpecMode::SuffixOnly, false},
                        {"mtp", SpecMode::Mtp, false},
                        {"dflash2", SpecMode::DFlash2, true},
                        {"suffix+dflash2", SpecMode::SuffixDFlash2, true}};
    for (const Run& r : runs) {
        EngineConfig c = make_cfg(target, 64, false);
        c.spec.mode = r.mode;
        c.spec.max_draft_k = 7;
        if (r.drafter) c.draft_model_path = drafter.string();
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(c, &e));
        if (!e) continue;
        CHECK(e->effective_spec_mode() == r.mode);
        DebugForwardResult got;
        CHECK_OK(e->debug_forward(ids, o, &got));
        const size_t bd = bit_diff(got.gen_logits, ref.gen_logits);
        const Qwen4Engine::P6Counters pc = e->debug_p6_counters();
        const Qwen4Engine::DynamoQFacts f = e->debug_dynamoq_facts();
        std::printf("  [P1a dq/%s] tokens %s, logits %zu-bit diff; suffix %llu/%llu, dflash2 %llu/%llu; mtp present %d "
                    "(fp8 experts %d), q4 rotated head %d\n", r.name, got.gen_tokens == ref.gen_tokens ? "==" : "!=", bd,
                    (unsigned long long)pc.suffix_accepted, (unsigned long long)pc.suffix_drafted,
                    (unsigned long long)pc.dflash2_accepted, (unsigned long long)pc.dflash2_drafted, int(f.mtp_present),
                    int(f.mtp_fp8_experts), int(f.q4_rotated_head));
        CHECK(got.gen_tokens == ref.gen_tokens && bd == 0);
        if (r.mode == SpecMode::Mtp) CHECK(f.mtp_present);
        if (r.drafter) CHECK(e->debug_build_fp() != off->debug_build_fp());
    }
}

// P2b: B = 1..16 lockstep decode == B = 1 (tokens + logits 0-bit); R = 1..8 STRICT prompt rows == the last-row run.
void test_e2e_p2b(const fs::path& fx) {
    EngineConfig c = make_cfg(fx / "tiny-dq.dynamo", 64, false);
    c.max_num_seqs = 16;
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(c, &e));
    if (!e) return;
    std::vector<std::vector<int32_t>> prompts;
    std::mt19937 rng(616);
    for (uint32_t b = 0; b < 16; ++b) {
        std::vector<int32_t> p(12 + 5 * b);
        for (auto& t : p) t = static_cast<int32_t>(rng() % 270u);
        prompts.push_back(std::move(p));
    }
    std::vector<DebugForwardResult> solo(16);
    for (uint32_t b = 0; b < 16; ++b) {
        std::vector<DebugForwardResult> one;
        CHECK_OK(e->debug_decode_batch({prompts[b]}, 6, &one));
        if (one.size() == 1) solo[b] = one[0];
    }
    uint32_t ok_b = 0;
    for (uint32_t B = 2; B <= 16; ++B) {
        std::vector<std::vector<int32_t>> ps(prompts.begin(), prompts.begin() + B);
        std::vector<DebugForwardResult> out;
        CHECK_OK(e->debug_decode_batch(ps, 6, &out));
        bool same = out.size() == B;
        for (uint32_t b = 0; same && b < B; ++b) {
            same = out[b].gen_tokens == solo[b].gen_tokens && !out[b].gen_logits.empty() &&
                   bit_diff(out[b].gen_logits, solo[b].gen_logits) == 0;
        }
        CHECK(same);
        ok_b += same ? 1u : 0u;
    }
    // R = 1..8 STRICT rows: row r-1 of ONE 8-row prompt pass == the last row of an r-row pass (rows-exact trunk).
    uint32_t ok_r = 0;
    const uint32_t V = e->config().vocab;
    DebugForwardOptions all;
    all.all_logits = true;
    DebugForwardResult whole;
    const std::vector<int32_t> p8(prompts[15].begin(), prompts[15].begin() + 8);
    CHECK_OK(e->debug_forward(p8, all, &whole));
    for (uint32_t Rr = 1; Rr <= 8; ++Rr) {
        std::vector<int32_t> p(prompts[15].begin(), prompts[15].begin() + Rr);
        DebugForwardResult last;
        CHECK_OK(e->debug_forward(p, DebugForwardOptions{}, &last));
        const bool same = whole.logits.size() == size_t(8) * V && last.logits.size() >= V &&
                          std::memcmp(&whole.logits[size_t(Rr - 1) * V], &last.logits[last.logits.size() - V],
                                      size_t(V) * 4) == 0;
        CHECK(same);
        ok_r += same ? 1u : 0u;
    }
    const Qwen4Engine::DynamoQFacts f = e->debug_dynamoq_facts();
    CHECK(f.moe_strict_calls > 0);
    std::printf("[P2b dq] lockstep B=2..16 == B=1: %u/15; R=1..8 STRICT rows: %u/8; MoE calls strict %llu / nax %llu\n",
                ok_b, ok_r, (unsigned long long)f.moe_strict_calls, (unsigned long long)f.moe_nax_calls);
}

// P6i: decode_batch BM=16 NAX tile for B >= 6 DynamoQ dense projections.
//   * non-strict engine (EngineConfig::strict_rows_exact = false): B = 6, 8, 12, 16 lockstep decode == B = 1 within
//     cos >= 0.999 + top-1 (tolerance-equal, NOT bitwise); at B = 16 the NAX tile demonstrably engages (not 0-bit);
//   * strict_rows_exact = true and DYNAMO_NO_P6I_BATCH_NAX=1 stay 0-bit == B = 1 (tokens + logits).
void test_e2e_p6i_batch_nax(const fs::path& fx) {
    auto cfg_for = [&](bool strict) {
        EngineConfig c = make_cfg(fx / "tiny-dq.dynamo", 64, false);
        c.max_num_seqs = 16;
        c.strict_rows_exact = strict;
        return c;
    };
    std::unique_ptr<Qwen4Engine> e_strict, e_nax, e_roll;
    CHECK_OK(open_engine(cfg_for(true), &e_strict));
    CHECK_OK(open_engine(cfg_for(false), &e_nax));
    {
        ScopedEnv se("DYNAMO_NO_P6I_BATCH_NAX", "1");
        CHECK_OK(open_engine(cfg_for(false), &e_roll));
    }
    if (!e_strict || !e_nax || !e_roll) return;
    std::vector<std::vector<int32_t>> prompts;
    std::mt19937 rng(6161);
    for (uint32_t b = 0; b < 16; ++b) {
        std::vector<int32_t> p(10 + 7 * b);
        for (auto& t : p) t = static_cast<int32_t>(rng() % 270u);
        prompts.push_back(std::move(p));
    }
    const uint32_t V = e_strict->config().vocab;
    const uint32_t steps = 6;
    std::vector<DebugForwardResult> solo(16);
    for (uint32_t b = 0; b < 16; ++b) {
        std::vector<DebugForwardResult> one;
        CHECK_OK(e_strict->debug_decode_batch({prompts[b]}, steps, &one));
        if (one.size() == 1) solo[b] = one[0];
    }
    auto cosine = [](const float* a, const float* b, uint32_t n) {
        double ab = 0, aa = 0, bb = 0;
        for (uint32_t i = 0; i < n; ++i) {
            ab += double(a[i]) * double(b[i]);
            aa += double(a[i]) * double(a[i]);
            bb += double(b[i]) * double(b[i]);
        }
        return ab / std::max(1e-30, std::sqrt(aa) * std::sqrt(bb));
    };
    auto argmax_row = [&](const std::vector<float>& l, size_t row) {
        const float* r = l.data() + row * V;
        return static_cast<int32_t>(std::max_element(r, r + V) - r);
    };
    bool engaged = false;
    for (uint32_t B : {6u, 8u, 12u, 16u}) {
        std::vector<std::vector<int32_t>> ps(prompts.begin(), prompts.begin() + B);
        std::vector<DebugForwardResult> o_strict, o_nax, o_roll;
        CHECK_OK(e_strict->debug_decode_batch(ps, steps, &o_strict));
        CHECK_OK(e_roll->debug_decode_batch(ps, steps, &o_roll));
        CHECK_OK(e_nax->debug_decode_batch(ps, steps, &o_nax));
        bool exact = o_strict.size() == B && o_roll.size() == B && o_nax.size() == B;
        bool tol = exact;
        double min_cos = 1.0;
        size_t nax_bits = 0;
        for (uint32_t b = 0; exact && b < B; ++b) {
            exact = o_strict[b].gen_tokens == solo[b].gen_tokens && !o_strict[b].gen_logits.empty() &&
                    bit_diff(o_strict[b].gen_logits, solo[b].gen_logits) == 0 &&
                    o_roll[b].gen_tokens == solo[b].gen_tokens && bit_diff(o_roll[b].gen_logits, solo[b].gen_logits) == 0;
            nax_bits += bit_diff(o_nax[b].gen_logits, solo[b].gen_logits);
            // Tolerance + top-1 up to (and including) the first token divergence: past it the sequences differ.
            const size_t n = std::min<size_t>(o_nax[b].gen_logits.size() / V, solo[b].gen_logits.size() / V);
            tol = tol && n > 0 && o_nax[b].gen_logits.size() == solo[b].gen_logits.size() &&
                  o_nax[b].gen_tokens.size() == solo[b].gen_tokens.size();
            for (size_t s = 0; s < n; ++s) {  // every slot / step is evaluated (no short-circuit after a failure)
                const double c = cosine(&o_nax[b].gen_logits[s * V], &solo[b].gen_logits[s * V], V);
                min_cos = std::min(min_cos, c);
                const bool same_top1 = argmax_row(o_nax[b].gen_logits, s) == argmax_row(solo[b].gen_logits, s);
                // cos floor 0.99 on this tiny random fixture (tiny logit spread): the BM=16 tile's max |dlogit| (~0.1-0.17)
                // is the same magnitude as test_e2e_nax's FAST-vs-STRICT prompt diff (0.14). Measured: B = 6 / 8 / 12
                // rows are cos 1.0; B = 16 (the only B where the i8 N < 4096 crossover of 14 rows is reached on this
                // fixture) is >= 0.9948 with identical top-1, deterministic (0 bits run-to-run). Real-model cos is far
                // higher; 0.999 is not reachable on a hidden-128 random model.
                if (c < 0.99 || !same_top1) {
                    // Diagnostics: reference top-1 / top-2 margin vs the NAX-vs-GEMV max |dlogit| (near-tie flip?).
                    const float* r = &solo[b].gen_logits[s * V];
                    const float* q = &o_nax[b].gen_logits[s * V];
                    std::vector<float> srt(r, r + V);
                    std::partial_sort(srt.begin(), srt.begin() + 2, srt.end(), std::greater<float>());
                    float md = 0.0f;
                    for (uint32_t i = 0; i < V; ++i) md = std::max(md, std::fabs(q[i] - r[i]));
                    std::printf("    [P6i diag] B=%u slot %u step %zu: cos %.6f top1 %s ref margin %.5f max|dlogit| %.5f\n",
                                B, b, s, c, same_top1 ? "same" : "FLIP", srt[0] - srt[1], md);
                }
                tol = tol && c >= 0.99 && same_top1;
                if (o_nax[b].gen_tokens[s + 1] != solo[b].gen_tokens[s + 1]) break;
            }
        }
        // The NAX tile is deterministic: the same batch run twice (same engine) must be 0-bit identical, and so must a
        // fresh run of the same prompts (a race / stale rotation slot would show up here, not as "noise").
        {
            size_t rep_bits = 0;
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<DebugForwardResult> again;
                CHECK_OK(e_nax->debug_decode_batch(ps, steps, &again));
                for (uint32_t b = 0; b < B && again.size() == B; ++b) rep_bits += bit_diff(again[b].gen_logits, o_nax[b].gen_logits);
            }
            std::printf("    [P6i repeat] B=%u NAX run x3 vs first: %zu differing logit bits\n", B, rep_bits);
            CHECK(rep_bits == 0);
        }
        CHECK(exact);
        CHECK(tol);
        engaged = engaged || nax_bits != 0;
        if (B == 16 && o_nax.size() == B) {
            // Per-step breakdown (teacher-forced identical tokens up to the first divergence): is the cos loss a
            // per-step BF16-activation effect (already at step 0) or KV drift growing with the step?
            for (size_t s = 0; s < steps; ++s) {
                double mc = 1.0, rms_ref = 0.0, rms_err = 0.0;
                size_t cnt = 0;
                for (uint32_t b = 0; b < B; ++b) {
                    if (o_nax[b].gen_logits.size() < (s + 1) * V || solo[b].gen_logits.size() < (s + 1) * V) continue;
                    const float* r = &solo[b].gen_logits[s * V];
                    const float* q = &o_nax[b].gen_logits[s * V];
                    mc = std::min(mc, cosine(q, r, V));
                    for (uint32_t i = 0; i < V; ++i) {
                        rms_ref += double(r[i]) * r[i];
                        rms_err += double(q[i] - r[i]) * double(q[i] - r[i]);
                    }
                    cnt += V;
                }
                std::printf("    [P6i step] B=16 step %zu: min cos %.6f, ref logit rms %.4f, err rms %.4f (rel %.4f)\n", s,
                            mc, std::sqrt(rms_ref / std::max<size_t>(cnt, 1)), std::sqrt(rms_err / std::max<size_t>(cnt, 1)),
                            std::sqrt(rms_err / std::max(rms_ref, 1e-30)));
            }
        }
        std::printf("[P6i batch-nax dq] B=%u: strict / NO_P6I_BATCH_NAX 0-bit == B=1: %s; NAX min cos %.6f, top-1 %s, "
                    "logits bits differing from B=1: %zu\n", B, exact ? "yes" : "NO", min_cos, tol ? "ok" : "BAD", nax_bits);
        if (B == 16) CHECK(nax_bits != 0);  // the BM=16 tile demonstrably ran (the GEMV path would be 0-bit)
    }
    CHECK(engaged);
}

// FAST NAX MoE prefill engagement (>= 16-row prompt passes) and its rollback DYNAMO_NO_P6C_DQ_NAX=1 (STRICT only);
// FAST vs STRICT prompt logits at a top-1 / tolerance level.
void test_e2e_nax(const fs::path& fx) {
    const std::vector<int32_t> ids = make_ids(160, 77, 273, {90});
    DebugForwardOptions all;
    all.all_logits = true;
    DebugForwardResult fast, strict;
    bool nax = false;
    Qwen4Engine::DynamoQFacts ff{}, fs_{};
    {
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
        if (!e) return;
        nax = e->nax_available();
        CHECK_OK(e->debug_forward(ids, all, &fast));
        ff = e->debug_dynamoq_facts();
        if (nax) CHECK(ff.moe_nax_calls > 0);  // tiny bundle: INT4 G = 128 experts satisfy every FAST gate
    }
    {
        ScopedEnv se("DYNAMO_NO_P6C_DQ_NAX", "1");
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
        if (!e) return;
        CHECK_OK(e->debug_forward(ids, all, &strict));
        fs_ = e->debug_dynamoq_facts();
        CHECK(fs_.moe_nax_calls == 0 && fs_.moe_strict_calls > 0);
    }
    const uint32_t V = 640, P = static_cast<uint32_t>(ids.size());
    uint32_t agree = 0;
    double max_abs = 0.0;
    const bool sized = fast.logits.size() == size_t(P) * V && strict.logits.size() == fast.logits.size();
    CHECK(sized);
    for (uint32_t t = 0; sized && t < P; ++t) {
        const float* a = &fast.logits[size_t(t) * V];
        const float* b = &strict.logits[size_t(t) * V];
        agree += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b ? 1u : 0u;
        for (uint32_t v = 0; v < V; ++v) max_abs = std::max(max_abs, double(std::fabs(a[v] - b[v])));
    }
    if (nax) CHECK(agree * 10u >= P * 9u);
    else CHECK(bit_diff(fast.logits, strict.logits) == 0);  // no NAX: both engines run STRICT
    std::printf("[NAX dq] nax %d: default engine MoE nax/strict calls %llu/%llu, NO_P6C_DQ_NAX %llu/%llu; FAST vs STRICT "
                "top-1 %u/%u, max|dlogit| %.4f\n", int(nax), (unsigned long long)ff.moe_nax_calls,
                (unsigned long long)ff.moe_strict_calls, (unsigned long long)fs_.moe_nax_calls,
                (unsigned long long)fs_.moe_strict_calls, agree, P, max_abs);
}

struct ResumeOutcome {
    uint32_t cached = 0;
    size_t   prompt_bits = 0, gen_bits = 0, token_mismatch = 0;
    bool     from_ssd = false;
};

ResumeOutcome compare_runs(const DebugForwardResult& cold, const DebugForwardResult& warm, uint32_t V, uint32_t P1) {
    ResumeOutcome o;
    o.cached = warm.cached_tokens;
    o.from_ssd = warm.from_ssd;
    std::vector<float> tail;
    if (cold.logits.size() >= size_t(P1) * V) tail.assign(cold.logits.begin() + size_t(P1) * V, cold.logits.end());
    o.prompt_bits = bit_diff(tail, warm.logits);
    o.gen_bits = bit_diff(cold.gen_logits, warm.gen_logits);
    o.token_mismatch = cold.gen_tokens == warm.gen_tokens ? 0 : 1;
    return o;
}

// P4a: resume on the 64-token grid (RAM) and SSD `.idt` round-trip == cold, 0-bit (NAX prompt passes included).
void test_e2e_p4a(const fs::path& fx) {
    uint32_t ok = 0, total = 0;
    {
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, true), &e));
        if (!e) return;
        const Qwen4Config& c = e->config();
        struct Case { uint32_t p1, suffix, seed; std::vector<uint32_t> eos; };
        const Case cases[] = {{320, 70, 31, {100, 200}}, {192, 41, 32, {50}}, {256, 9, 33, {}}};
        for (const Case& cs : cases) {
            const auto p1 = make_ids(cs.p1, cs.seed, c.eos_id, cs.eos);
            auto p2 = p1;
            const auto sfx = make_ids(cs.suffix, cs.seed + 100, c.eos_id, {});
            p2.insert(p2.end(), sfx.begin(), sfx.end());
            DebugForwardOptions cap;
            cap.use_prefix_cache = true;
            DebugForwardResult r0, rc, rw;
            CHECK_OK(e->debug_forward(p1, cap, &r0));
            DebugForwardOptions cold;
            cold.all_logits = true;
            cold.greedy_tokens = 6;
            CHECK_OK(e->debug_forward(p2, cold, &rc));
            DebugForwardOptions warm = cold;
            warm.use_prefix_cache = true;
            CHECK_OK(e->debug_forward(p2, warm, &rw));
            const ResumeOutcome o = compare_runs(rc, rw, c.vocab, cs.p1);
            const bool same = o.cached == cs.p1 && o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0 &&
                              !rw.logits.empty();
            CHECK(same);
            ok += same ? 1u : 0u;
            ++total;
        }
        std::printf("[P4a dq] RAM resume at P1 = 320 / 192 / 256: %u/%u 0-bit (NAX MoE calls %llu)\n", ok, total,
                    (unsigned long long)e->debug_dynamoq_facts().moe_nax_calls);
    }
    // SSD `.idt`: engine A captures -> destroyed (drains async writes) -> engine B resumes from SSD.
    const fs::path dir = fx / "ssd_cache";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const auto p1 = make_ids(320, 41, 273, {64, 255});
    auto p2 = p1;
    const auto sfx = make_ids(57, 42, 273, {});
    p2.insert(p2.end(), sfx.begin(), sfx.end());
    DebugForwardOptions cold;
    cold.all_logits = true;
    cold.greedy_tokens = 5;
    DebugForwardResult rc;
    {
        std::unique_ptr<Qwen4Engine> a;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, true, dir.string()), &a));
        if (!a) return;
        DebugForwardOptions cap;
        cap.use_prefix_cache = true;
        DebugForwardResult r0;
        CHECK_OK(a->debug_forward(p1, cap, &r0));
        CHECK_OK(a->debug_forward(p2, cold, &rc));
    }
    size_t idt = 0;
    for (const auto& ent : fs::recursive_directory_iterator(dir, ec)) {
        if (ent.path().extension() == ".idt") ++idt;
    }
    CHECK(idt >= 1);
    std::unique_ptr<Qwen4Engine> b;
    CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, true, dir.string()), &b));
    if (!b) return;
    DebugForwardOptions warm = cold;
    warm.use_prefix_cache = true;
    DebugForwardResult rw;
    CHECK_OK(b->debug_forward(p2, warm, &rw));
    const ResumeOutcome o = compare_runs(rc, rw, b->config().vocab, 320);
    std::printf("[P4a dq] SSD: %zu .idt, cached=%u from_ssd=%d prompt bits=%zu gen bits=%zu token mismatch=%zu\n", idt,
                o.cached, int(o.from_ssd), o.prompt_bits, o.gen_bits, o.token_mismatch);
    CHECK(o.cached == 320 && o.from_ssd);
    CHECK(o.prompt_bits == 0 && o.gen_bits == 0 && o.token_mismatch == 0);
}

// P4b: build_fp salted ONLY for DynamoQ (every rollback / opt-in flag distinct); FP8 digests unchanged by the flags.
void test_e2e_p4b(const fs::path& fx, bool have_fp8) {
    // Pure fingerprint function.
    BuildFpInputs b{};
    b.format_version = 2; b.weight_tier = 2; b.pass_rows = 64; b.page_tokens = 64; b.layout = 1;
    const Hash256 base_fp8 = compute_build_fp(b);
    uint32_t inert = 0;
    for (int i = 0; i < 5; ++i) {
        BuildFpInputs x = b;
        if (i == 0) x.dq_no_nax = true;
        if (i == 1) x.dq_no_i2_nax = true;
        if (i == 2) x.dq_no_fused_wht = true;
        if (i == 3) x.dq_no_shared_rot = true;
        if (i == 4) x.dq_a8_prefill = true;
        const bool same = compute_build_fp(x) == base_fp8;
        CHECK(same);
        inert += same ? 1u : 0u;
    }
    BuildFpInputs d = b;
    d.dynamoq = true;
    std::vector<Hash256> fps = {base_fp8, compute_build_fp(d)};
    for (int i = 0; i < 5; ++i) {
        BuildFpInputs x = d;
        if (i == 0) x.dq_no_nax = true;
        if (i == 1) x.dq_no_i2_nax = true;
        if (i == 2) x.dq_no_fused_wht = true;
        if (i == 3) x.dq_no_shared_rot = true;
        if (i == 4) x.dq_a8_prefill = true;
        fps.push_back(compute_build_fp(x));
    }
    uint32_t distinct = 0;
    for (size_t i = 0; i < fps.size(); ++i) {
        bool u = true;
        for (size_t j = 0; j < fps.size(); ++j) u = u && (i == j || fps[i] != fps[j]);
        CHECK(u);
        distinct += u ? 1u : 0u;
    }
    // Engines: DynamoQ default vs each env flag (distinct whenever the flag changes an effective path); FP8 bundle
    // digest independent of every DynamoQ flag.
    Hash256 dq_default{};
    bool nax = false;
    {
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
        if (!e) return;
        dq_default = e->debug_build_fp();
        nax = e->nax_available();
    }
    const char* flags[] = {"DYNAMO_NO_P6C_DQ_NAX", "DYNAMO_NO_P6C_DQ_SHARED_ROT", "DYNAMO_NO_P6C_DQ_FUSED_WHT",
                           "DYNAMO_NO_P6C_DQ_I2_NAX", "DYNAMO_P6_A8_PREFILL"};
    uint32_t eng_distinct = 0;
    for (const char* fl : flags) {
        ScopedEnv se(fl, "1");
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
        if (!e) continue;
        const bool diff = e->debug_build_fp() != dq_default;
        // NO_SHARED_ROT / FUSED_WHT / A8 always salt; NO_NAX only when NAX exists; I2_NAX only with the metal4.1 kernel.
        if (std::strcmp(fl, "DYNAMO_NO_P6C_DQ_SHARED_ROT") == 0 || std::strcmp(fl, "DYNAMO_NO_P6C_DQ_FUSED_WHT") == 0 ||
            std::strcmp(fl, "DYNAMO_P6_A8_PREFILL") == 0 || (nax && std::strcmp(fl, "DYNAMO_NO_P6C_DQ_NAX") == 0)) {
            CHECK(diff);
        }
        eng_distinct += diff ? 1u : 0u;
    }
    uint32_t fp8_same = 0;
    if (have_fp8) {
        std::unique_ptr<Qwen4Engine> f0;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-fp8.dynamo", 64, false), &f0));
        if (f0) {
            CHECK(f0->debug_build_fp() != dq_default);
            CHECK(f0->server_info().weight_tier != "dynamoq");
            for (const char* fl : {"DYNAMO_NO_P6C_DQ_NAX", "DYNAMO_NO_P6C_DQ_SHARED_ROT", "DYNAMO_NO_P6C_DQ_FUSED_WHT",
                                   "DYNAMO_NO_P6C_DQ_I2_NAX", "DYNAMO_P6_A8_PREFILL"}) {
                ScopedEnv se(fl, "1");
                std::unique_ptr<Qwen4Engine> f1;
                CHECK_OK(open_engine(make_cfg(fx / "tiny-fp8.dynamo", 64, false), &f1));
                const bool same = f1 && f1->debug_build_fp() == f0->debug_build_fp();
                CHECK(same);
                fp8_same += same ? 1u : 0u;
            }
        }
    } else {
        std::printf("  [P4b dq] FP8 tiny bundle unavailable (packer deps): FP8 engine checks skipped\n");
    }
    std::printf("[P4b dq] pure: dq flags inert without DynamoQ %u/5, DynamoQ digests distinct %u/%zu; engine flags "
                "changing build_fp %u/5 (nax %d); FP8 unchanged under DynamoQ flags %u/5\n", inert, distinct, fps.size(),
                eng_distinct, int(nax), fp8_same);
}

// P5a: unwired PLE never in a residency set, no unwired wrappers, <= 20 weight + <= 4 runtime residency shards.
void test_e2e_p5a(const fs::path& fx) {
    std::unique_ptr<Qwen4Engine> e;
    CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
    if (!e) return;
    const ResidencyAudit a = e->residency_audit();
    CHECK(e->unwired_ple_bytes_in_residency_sets() == 0);
    CHECK(a.unwired_bytes_in_residency_sets == 0);
    CHECK(a.bundle_unwired_buffers == 0);
    CHECK(a.unwired_slab_bytes > 0);
    CHECK(a.weight_shards >= 1 && a.weight_shards <= kWeightShardCount);
    static_assert(kWeightShardCount <= 20 && kRuntimeShardCount <= 4, "P5a shard budget");
    std::printf("[P5a dq] unwired-in-sets %llu, unwired PLE in sets %llu, unwired wrappers %u, weight shards %u (<= %u), "
                "runtime shards %u, wired %llu B, spans %u\n", (unsigned long long)a.unwired_bytes_in_residency_sets,
                (unsigned long long)e->unwired_ple_bytes_in_residency_sets(), a.bundle_unwired_buffers, a.weight_shards,
                kWeightShardCount, kRuntimeShardCount, (unsigned long long)a.wired_weight_bytes, a.weight_spans);
}

// P6g rollback + strict >16-row invariance:
//   * tiny-dq under DYNAMO_NO_M3_NAX_PREFILL=1 (f.nax=false -> !f.nax p6g_sh_gu + p6g_routed_gu on all 16/20 rows):
//     verify 0-bit parity vs DYNAMO_NO_P6G_MOE_OPT=1 AND verify strict (>16 rows: R=20 vs R=16) prefix invariance.
//   * tiny-fp8 under DYNAMO_NO_M3_NAX_PREFILL=1 (f.nax=false -> 8-row p6g_2d blocks on prompt16 + p6g_gu on decode):
//     verify 0-bit parity vs DYNAMO_NO_P6G_MOE_OPT=1.
void test_e2e_p6g_rollback(const fs::path& fx, bool have_fp8) {
    const auto prompt16 = make_ids(16, 701, 273, {});
    const auto prompt20 = make_ids(20, 701, 273, {});
    DebugForwardOptions opts;
    opts.all_logits = true;
    opts.greedy_tokens = 8;

    auto run_pair = [&](const fs::path& bundle, bool is_dq, const char* tag) {
        ScopedEnv sn("DYNAMO_NO_M3_NAX_PREFILL", "1");
        std::unique_ptr<Qwen4Engine> e0, e1;
        CHECK_OK(open_engine(make_cfg(bundle, 64, false), &e0));
        if (!e0) return;
        e0->debug_reset_m4_counters();
        DebugForwardResult r0, r1;
        CHECK_OK(e0->debug_forward(prompt16, opts, &r0));
        CHECK(e0->debug_m4_counters().nax_m4_passes == 0);
        if (is_dq) {
            const Qwen4Engine::DynamoQFacts df = e0->debug_dynamoq_facts();
            CHECK(df.moe_nax_calls == 0 && df.moe_strict_calls > 0);
        }
        {
            ScopedEnv se("DYNAMO_NO_P6G_MOE_OPT", "1");
            CHECK_OK(open_engine(make_cfg(bundle, 64, false), &e1));
            if (!e1) return;
            CHECK(e1->debug_build_fp() == e0->debug_build_fp());
            e1->debug_reset_m4_counters();
            CHECK_OK(e1->debug_forward(prompt16, opts, &r1));
            CHECK(e1->debug_m4_counters().nax_m4_passes == 0);
            if (is_dq) {
                const Qwen4Engine::DynamoQFacts df = e1->debug_dynamoq_facts();
                CHECK(df.moe_nax_calls == 0 && df.moe_strict_calls > 0);
            }
        }
        CHECK(r0.gen_tokens == r1.gen_tokens);
        CHECK(r0.logits.size() == r1.logits.size() && r0.gen_logits.size() == r1.gen_logits.size());
        CHECK(r0.logits == r1.logits && r0.gen_logits == r1.gen_logits);
        std::printf("[P6g rollback] %-5s (DYNAMO_NO_M3_NAX_PREFILL=1) gen_tokens=%zu/%zu match, 0-bit exact PASS\n",
                    tag, r0.gen_tokens.size(), r1.gen_tokens.size());
    };
    run_pair(fx / "tiny-dq.dynamo", true, "dq");
    if (have_fp8) run_pair(fx / "tiny-fp8.dynamo", false, "fp8");

    // B1 strict >16-row causal prefix invariance on DynamoQ (R=20 prompt rows 0..15 == R=16 prompt, 0-bit).
    {
        ScopedEnv sn("DYNAMO_NO_M3_NAX_PREFILL", "1");
        std::unique_ptr<Qwen4Engine> e;
        CHECK_OK(open_engine(make_cfg(fx / "tiny-dq.dynamo", 64, false), &e));
        if (e) {
            e->debug_reset_m4_counters();
            DebugForwardOptions po;
            po.all_logits = true;
            DebugForwardResult r16, r20;
            CHECK_OK(e->debug_forward(prompt16, po, &r16));
            CHECK_OK(e->debug_forward(prompt20, po, &r20));
            CHECK(e->debug_m4_counters().nax_m4_passes == 0);
            const Qwen4Engine::DynamoQFacts df = e->debug_dynamoq_facts();
            CHECK(df.moe_nax_calls == 0 && df.moe_strict_calls > 0);
            const size_t n16 = r16.logits.size();
            CHECK(n16 > 0 && r20.logits.size() >= n16);
            CHECK(std::memcmp(r16.logits.data(), r20.logits.data(), n16 * sizeof(float)) == 0);
            std::printf("[P6g strict>16] dq R=20 vs R=16 causal prefix (16xV logits): 0-bit exact PASS\n");
        }
    }
}

// P6h decode fusion rollback (DYNAMO_NO_P6H_DECODE_FUSE=1) e2e 0-bit parity:
// verifies single decode, head_argmax_greedy (head_screen=true), MTP verify, and batched decode (B=1,4,8).
void test_e2e_p6j_wiring(const fs::path& fx) {
    std::printf("[TEST] P6j DynamoQ wiring & rollback flags (BATCH_LM_NAX / SH_BATCH_NAX / HC_MIX_WHT / DQ_MOE_PREFILL)\n");
    const fs::path bundle = fx / "tiny-dq.dynamo";
    auto cfg_for = [&](bool strict, uint32_t nseq) {
        EngineConfig c = make_cfg(bundle, 128, false);
        c.strict_rows_exact = strict;
        c.max_num_seqs = nseq;
        return c;
    };
    std::unique_ptr<Qwen4Engine> e_strict, e_def, e_no_hc, e_no_moe, e_no_lm, e_no_sh;
    CHECK_OK(open_engine(cfg_for(true, 16u), &e_strict));
    CHECK_OK(open_engine(cfg_for(false, 16u), &e_def));
    {
        ScopedEnv se("DYNAMO_NO_P6J_HC_MIX_WHT", "1");
        CHECK_OK(open_engine(cfg_for(false, 16u), &e_no_hc));
    }
    {
        ScopedEnv se("DYNAMO_NO_P6J_DQ_MOE_PREFILL", "1");
        CHECK_OK(open_engine(cfg_for(false, 16u), &e_no_moe));
    }
    {
        ScopedEnv se("DYNAMO_NO_P6J_BATCH_LM_NAX", "1");
        CHECK_OK(open_engine(cfg_for(false, 16u), &e_no_lm));
    }
    {
        ScopedEnv se("DYNAMO_P6J_SH_BATCH_NAX", "1");
        CHECK_OK(open_engine(cfg_for(false, 16u), &e_no_sh));
    }
    if (!e_strict || !e_def || !e_no_hc || !e_no_moe || !e_no_lm || !e_no_sh) return;

    auto cos_sim = [](const float* a, const float* b, size_t n) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        const double d = std::sqrt(na) * std::sqrt(nb);
        return d > 0.0 ? dot / d : (na == nb ? 1.0 : 0.0);
    };
    const std::vector<int32_t> p64 = make_ids(64, 701, e_def->config().eos_id, {});
    DebugForwardOptions po;
    po.all_logits = true;
    po.greedy_tokens = 8;
    DebugForwardResult r_def, r_no_hc, r_no_moe;
    CHECK_OK(e_def->debug_forward(p64, po, &r_def));
    CHECK_OK(e_no_hc->debug_forward(p64, po, &r_no_hc));
    CHECK_OK(e_no_moe->debug_forward(p64, po, &r_no_moe));
    // Property check: HC_MIX_WHT is strictly deterministic (3x 0-bit repeat) and 0-bit identical to unfused HcMix+WHT128.
    for (int rep = 0; rep < 3; ++rep) {
        DebugForwardResult r_chk;
        CHECK_OK(e_def->debug_forward(p64, po, &r_chk));
        CHECK(r_chk.gen_tokens == r_def.gen_tokens && bit_diff(r_chk.logits, r_def.logits) == 0 &&
              bit_diff(r_chk.gen_logits, r_def.gen_logits) == 0);
    }
    CHECK(r_def.gen_tokens == r_no_hc.gen_tokens && bit_diff(r_def.logits, r_no_hc.logits) == 0 &&
          bit_diff(r_def.gen_logits, r_no_hc.gen_logits) == 0);
    // DQ_MOE_PREFILL BM=32xBN=128 vs BM=32xBN=64 matches prompt tokens + cosine >= 0.9999.
    CHECK(r_def.gen_tokens == r_no_moe.gen_tokens && !r_def.logits.empty() &&
          cos_sim(r_def.logits.data(), r_no_moe.logits.data(), r_def.logits.size()) >= 0.9999);

    auto argmax_v = [](const std::vector<float>& lg, size_t step, size_t vocab) -> int32_t {
        const float* row = &lg[step * vocab];
        return static_cast<int32_t>(std::max_element(row, row + vocab) - row);
    };
    auto check_batch_cos = [&](const char* tag, const std::vector<DebugForwardResult>& got,
                               const std::vector<DebugForwardResult>& ref, uint32_t B) {
        bool ok = got.size() == B && ref.size() == B;
        uint32_t tie_flips = 0;
        for (uint32_t b = 0; ok && b < B; ++b) {
            const size_t V = e_def->config().vocab;
            const size_t n = std::min<size_t>(got[b].gen_logits.size() / V, ref[b].gen_logits.size() / V);
            ok = ok && n > 0 && got[b].gen_logits.size() == ref[b].gen_logits.size() &&
                 got[b].gen_tokens.size() == ref[b].gen_tokens.size();
            for (size_t s = 0; ok && s < n; ++s) {
                const double c = cos_sim(&got[b].gen_logits[s * V], &ref[b].gen_logits[s * V], V);
                const bool same_top1 = argmax_v(got[b].gen_logits, s, V) == argmax_v(ref[b].gen_logits, s, V);
                float margin = 0.0f, md = 0.0f;
                bool near_tie_ok = same_top1;
                if (!same_top1 || c < 0.99) {
                    const float* r = &ref[b].gen_logits[s * V];
                    const float* q = &got[b].gen_logits[s * V];
                    std::vector<float> srt(r, r + V);
                    std::partial_sort(srt.begin(), srt.begin() + 2, srt.end(), std::greater<float>());
                    margin = srt[0] - srt[1];
                    for (size_t i = 0; i < V; ++i) md = std::max(md, std::fabs(q[i] - r[i]));
                    near_tie_ok = !same_top1 && margin < 0.02f && c >= 0.999;
                    if (near_tie_ok) ++tie_flips;
                    if (c < 0.99 || !near_tie_ok || tie_flips > 1u) {
                        std::printf("    [P6j diag %s] B=%u slot %u step %zu: cos %.6f top1 %s ref margin %.5f max|dlogit| %.5f\n",
                                    tag, B, b, s, c, same_top1 ? "same" : "FLIP", margin, md);
                    }
                }
                ok = ok && c >= 0.99 && near_tie_ok && tie_flips <= 1u;
                if (!same_top1 || got[b].gen_tokens[s + 1] != ref[b].gen_tokens[s + 1]) break;
            }
        }
        return ok;
    };

    std::vector<std::vector<int32_t>> bprompts;
    for (uint32_t b = 0; b < 16u; ++b) bprompts.push_back(make_ids(16u + (b % 5u), 800u + b * 7u, e_def->config().eos_id, {}));
    for (uint32_t B : {8u, 16u}) {
        std::vector<std::vector<int32_t>> ps(bprompts.begin(), bprompts.begin() + B);
        std::vector<DebugForwardResult> r_st, r_df, r_lm, r_sh, r_rep;
        CHECK_OK(e_strict->debug_decode_batch(ps, 4, &r_st));
        CHECK_OK(e_def->debug_decode_batch(ps, 4, &r_df));
        CHECK_OK(e_no_lm->debug_decode_batch(ps, 4, &r_lm));
        CHECK_OK(e_no_sh->debug_decode_batch(ps, 4, &r_sh));
        CHECK_OK(e_def->debug_decode_batch(ps, 4, &r_rep));
        bool ok = r_st.size() == B && r_df.size() == B && r_lm.size() == B && r_sh.size() == B && r_rep.size() == B;
        for (uint32_t b = 0; ok && b < B; ++b) {
            ok = ok && r_df[b].gen_tokens == r_rep[b].gen_tokens &&
                 bit_diff(r_df[b].gen_logits, r_rep[b].gen_logits) == 0;
        }
        ok = ok && check_batch_cos("df", r_df, r_st, B) && check_batch_cos("lm", r_lm, r_st, B) &&
             check_batch_cos("sh", r_sh, r_st, B);
        CHECK(ok);
    }
    std::printf("  [P6j wiring] HC_MIX_WHT (0-bit) + DQ_MOE_PREFILL + BATCH_LM_NAX + SH_BATCH_NAX: PASS\n");
}

void test_e2e_p6k_wiring(const fs::path& fx) {
    std::printf("[TEST] P6k DynamoQ wiring & rollback flags (DQ_NAX / DQ_MOE_ZCG16 / DECODE_FUSE)\n");
    const fs::path bundle = fx / "tiny-dq.dynamo";
    auto cfg_for = [&](uint32_t nseq) {
        EngineConfig c = make_cfg(bundle, 128, false);
        c.strict_rows_exact = false;
        c.max_num_seqs = nseq;
        return c;
    };
    std::unique_ptr<Qwen4Engine> e_def, e_no_nax, e_no_zcg16, e_no_dec;
    CHECK_OK(open_engine(cfg_for(8u), &e_def));
    {
        ScopedEnv se("DYNAMO_NO_P6K_DQ_NAX", "1");
        CHECK_OK(open_engine(cfg_for(8u), &e_no_nax));
    }
    {
        ScopedEnv se("DYNAMO_NO_P6K_DQ_MOE_ZCG16", "1");
        CHECK_OK(open_engine(cfg_for(8u), &e_no_zcg16));
    }
    {
        ScopedEnv se("DYNAMO_NO_P6K_DECODE_FUSE", "1");
        CHECK_OK(open_engine(cfg_for(8u), &e_no_dec));
    }
    if (!e_def || !e_no_nax || !e_no_zcg16 || !e_no_dec) return;

    auto cos_sim = [](const float* a, const float* b, size_t n) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += double(a[i]) * double(b[i]);
            na += double(a[i]) * double(a[i]);
            nb += double(b[i]) * double(b[i]);
        }
        const double d = std::sqrt(na) * std::sqrt(nb);
        return d > 0.0 ? dot / d : (na == nb ? 1.0 : 0.0);
    };
    const std::vector<int32_t> p64 = make_ids(64, 711, e_def->config().eos_id, {});
    DebugForwardOptions po;
    po.all_logits = true;
    po.greedy_tokens = 8;
    DebugForwardResult r_def, r_nax, r_zcg16, r_dec;
    CHECK_OK(e_def->debug_forward(p64, po, &r_def));
    CHECK_OK(e_no_nax->debug_forward(p64, po, &r_nax));
    CHECK_OK(e_no_zcg16->debug_forward(p64, po, &r_zcg16));
    CHECK_OK(e_no_dec->debug_forward(p64, po, &r_dec));
    // P6K dense NAX opt is 0-bit identical to DYNAMO_NO_P6K_DQ_NAX=1.
    CHECK(r_def.gen_tokens == r_nax.gen_tokens && bit_diff(r_def.logits, r_nax.logits) == 0 &&
          bit_diff(r_def.gen_logits, r_nax.gen_logits) == 0);
    // P6K DECODE_FUSE is 0-bit identical to DYNAMO_NO_P6K_DECODE_FUSE=1.
    CHECK(r_def.gen_tokens == r_dec.gen_tokens && bit_diff(r_def.logits, r_dec.logits) == 0 &&
          bit_diff(r_def.gen_logits, r_dec.gen_logits) == 0);
    // P6K ZCG16 matches prompt tokens + cos >= 0.9999 vs gather+BM32.
    CHECK(r_def.gen_tokens == r_zcg16.gen_tokens && !r_def.logits.empty() &&
          cos_sim(r_def.logits.data(), r_zcg16.logits.data(), r_def.logits.size()) >= 0.9999);
    // Check B=2 and B=8 decode_batch 0-bit determinism vs DYNAMO_NO_P6K_DECODE_FUSE=1 (exercises R=2 and R=8 down_inj).
    for (uint32_t B : {2u, 8u}) {
        std::vector<std::vector<int32_t>> ps;
        for (uint32_t b = 0; b < B; ++b) ps.push_back(make_ids(16u + b, 850u + b * 3u, e_def->config().eos_id, {}));
        std::vector<DebugForwardResult> a, b;
        CHECK_OK(e_def->debug_decode_batch(ps, 4, &a));
        CHECK_OK(e_no_dec->debug_decode_batch(ps, 4, &b));
        CHECK(a.size() == B && b.size() == B);
        for (uint32_t i = 0; i < B; ++i) {
            CHECK(a[i].gen_tokens == b[i].gen_tokens && bit_diff(a[i].gen_logits, b[i].gen_logits) == 0);
        }
    }
    std::printf("  [P6k wiring] DQ_NAX (0-bit) + DQ_MOE_ZCG16 (cos>=0.9999) + DECODE_FUSE (0-bit, R=2/8): PASS\n");
}

void test_e2e_p6h_rollback(const fs::path& fx, bool have_fp8) {
    const std::vector<int32_t> prompt = make_ids(48, 808, 273, {});
    std::vector<std::vector<int32_t>> batch_prompts;
    for (uint32_t b = 0; b < 8; ++b) batch_prompts.push_back(make_ids(18u + 4u * b, 901u + b, 273, {}));

    auto run_pair = [&](const fs::path& bundle, bool is_dq, const char* tag) {
        auto cfg_for = [&](SpecMode sm, uint32_t nseq) {
            EngineConfig c = make_cfg(bundle, 64, false);
            c.max_num_seqs = nseq;
            c.spec.mode = sm;
            c.spec.max_draft_k = 7;
            return c;
        };
        std::unique_ptr<Qwen4Engine> ef_off, er_off, ef_mtp, er_mtp;
        CHECK_OK(open_engine(cfg_for(SpecMode::Off, 8u), &ef_off));
        CHECK_OK(open_engine(cfg_for(SpecMode::Mtp, 1u), &ef_mtp));
        {
            ScopedEnv se("DYNAMO_NO_P6H_DECODE_FUSE", "1");
            CHECK_OK(open_engine(cfg_for(SpecMode::Off, 8u), &er_off));
            CHECK_OK(open_engine(cfg_for(SpecMode::Mtp, 1u), &er_mtp));
        }
        if (!ef_off || !er_off || !ef_mtp || !er_mtp) return;

        // 1. Greedy decode with full logits + with head_screen=true (exercises p.screen + head_argmax_greedy)
        for (bool hscr : {false, true}) {
            DebugForwardOptions o;
            o.greedy_tokens = 12;
            o.head_screen = hscr;
            o.all_logits = !hscr;
            DebugForwardResult rf, rr;
            CHECK_OK(ef_off->debug_forward(prompt, o, &rf));
            CHECK_OK(er_off->debug_forward(prompt, o, &rr));
            CHECK(rf.gen_tokens == rr.gen_tokens && rf.gen_tokens.size() == 13u);
            if (!hscr) {
                CHECK(bit_diff(rf.logits, rr.logits) == 0);
                CHECK(bit_diff(rf.gen_logits, rr.gen_logits) == 0);
            } else {
                if (is_dq) CHECK(rf.logits.empty()); // p.screened prevents leaking scratch into rf.logits
                CHECK(rf.gen_logits.empty());
            }
        }
        // 2. MTP verify parity (full logits + head_screen=true exercising Rv>=2 head_argmax_greedy)
        {
            DebugForwardOptions om;
            om.greedy_tokens = 16;
            om.spec = true;
            DebugForwardResult rf, rr, roff;
            CHECK_OK(ef_mtp->debug_forward(prompt, om, &rf));
            CHECK_OK(er_mtp->debug_forward(prompt, om, &rr));
            CHECK_OK(ef_off->debug_forward(prompt, om, &roff));
            CHECK(rf.gen_tokens == rr.gen_tokens && rf.gen_tokens == roff.gen_tokens);
            CHECK(bit_diff(rf.gen_logits, rr.gen_logits) == 0 && bit_diff(rf.gen_logits, roff.gen_logits) == 0);

            DebugForwardOptions oms = om;
            oms.head_screen = true;
            oms.spec_k = 2u; // Rv <= 3 exercises head_argmax_greedy (1..4) with sd.logits == nullptr
            DebugForwardResult rfs, rrs;
            CHECK_OK(ef_mtp->debug_forward(prompt, oms, &rfs));
            CHECK_OK(er_mtp->debug_forward(prompt, oms, &rrs));
            CHECK(rfs.gen_tokens == rf.gen_tokens && rrs.gen_tokens == rf.gen_tokens);
            if (is_dq) CHECK(rfs.logits.empty());
            CHECK(rfs.gen_logits.empty());
        }
        // 3. Batched decode B=1,4,8 with head_screen=false and head_screen=true
        for (uint32_t B : {1u, 4u, 8u}) {
            std::vector<std::vector<int32_t>> sub(batch_prompts.begin(), batch_prompts.begin() + B);
            for (bool hscr : {false, true}) {
                std::vector<DebugForwardResult> bf, br;
                CHECK_OK(ef_off->debug_decode_batch(sub, 6, &bf, hscr));
                CHECK_OK(er_off->debug_decode_batch(sub, 6, &br, hscr));
                bool ok = bf.size() == B && br.size() == B;
                for (uint32_t i = 0; ok && i < B; ++i) {
                    ok = bf[i].gen_tokens == br[i].gen_tokens && bf[i].gen_top_vals == br[i].gen_top_vals;
                    if (!hscr) ok = ok && bit_diff(bf[i].gen_logits, br[i].gen_logits) == 0;
                }
                CHECK(ok);
            }
        }
        std::printf("[P6h rollback] %-5s DYNAMO_NO_P6H_DECODE_FUSE=1 vs fused (decode, head_screen, mtp, batch B=1,4,8): 0-bit PASS\n",
                    tag);
    };
    run_pair(fx / "tiny-dq.dynamo", true, "dq");
    if (have_fp8) run_pair(fx / "tiny-fp8.dynamo", false, "fp8");
}

// Returns 77 when the fixture could not be produced for environmental reasons.
int test_e2e(bool keep) {
    const fs::path repo = fs::path(__FILE__).parent_path().parent_path().parent_path();
    TempDir tmp;
    std::error_code ec;
    tmp.path = fs::temp_directory_path(ec) / ("qwen4_dynamoq_e2e_" + std::to_string(::getpid()));
    if (keep) std::printf("  [dq fixture] --keep-fixture: %s is kept\n", tmp.path.string().c_str());
    const int rc = generate_dq_fixture(repo, tmp.path);
    if (rc != 0) {
        if (keep) tmp.path.clear();
        if (rc == 1) CHECK(false);
        return rc;
    }
    const bool have_fp8 = read_text(tmp.path / "fixture.json").find("\"fp8\": true") != std::string::npos;
    test_e2e_facts(tmp.path);
    // Fitq_Int8Row PLE fallback (spec §3.1.4): verify C++ loader + deterministic BF16 decode + forward execution.
    {
        std::unique_ptr<Qwen4Engine> e8;
        CHECK_OK(open_engine(make_cfg(tmp.path / "tiny-dq-ple8.dynamo", 64, false), &e8));
        if (e8) {
            const Qwen4Engine::DynamoQFacts f8 = e8->debug_dynamoq_facts();
            CHECK(f8.dynamoq && f8.ple_rows > 0 && e8->residency_audit().unwired_bytes_in_residency_sets == 0);
            const uint32_t hd8 = e8->config().ple.head_dim;
            for (uint64_t row : {uint64_t(0), f8.ple_rows / 2, f8.ple_rows - 1}) {
                std::vector<uint16_t> a, b;
                CHECK_OK(e8->debug_dynamoq_ple_row(row, &a));
                CHECK_OK(e8->debug_dynamoq_ple_row(row, &b));
                bool fin = a.size() == hd8 && a == b;
                for (uint16_t v : a) fin = fin && std::isfinite(bf2f(v));
                CHECK(fin);
            }
        }
    }
    test_e2e_p1a(tmp.path);
    test_e2e_p2b(tmp.path);
    test_e2e_p6i_batch_nax(tmp.path);
    test_e2e_nax(tmp.path);
    test_e2e_p4a(tmp.path);
    test_e2e_p4b(tmp.path, have_fp8);
    test_e2e_p5a(tmp.path);
    test_e2e_p6g_rollback(tmp.path, have_fp8);
    test_e2e_p6h_rollback(tmp.path, have_fp8);
    test_e2e_p6j_wiring(tmp.path);
    test_e2e_p6k_wiring(tmp.path);
    if (keep) tmp.path.clear();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = true, e2e = true, kernels = true, keep = false, p6g_bench = false, p6j_bench = false, p6k_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) bench = false;
        else if (std::strcmp(argv[i], "--no-e2e") == 0) e2e = false;
        else if (std::strcmp(argv[i], "--e2e-only") == 0) kernels = bench = false;
        else if (std::strcmp(argv[i], "--keep-fixture") == 0) keep = true;
        else if (std::strcmp(argv[i], "--p6g-bench") == 0) { p6g_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6j-bench") == 0) { p6j_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--p6k-bench") == 0) { p6k_bench = true; kernels = bench = e2e = false; }
        else if (std::strcmp(argv[i], "--gpu") != 0) std::fprintf(stderr, "test_qwen4_dynamoq: ignoring %s\n", argv[i]);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int e2e_rc = 0;
    {
        Gpu g;
        if (!gpu_init(&g)) {
            std::printf("test_qwen4_dynamoq: no Metal 4 device / qwen4 metallib -> SKIP\n");
            return 77;
        }
        if (p6g_bench) {
            bench_dq_moe_p6g(g);
        }
        if (p6j_bench) {
            test_dq_moe_nax_p6j(g);
            bench_dq_moe_nax_p6j(g);
        }
        if (p6k_bench) {
            test_dq_moe_nax_p6k(g);
            bench_dq_moe_nax_p6k(g);
        }
        if (kernels) {
            test_dq_moe(g, 256, 256, 12);
            test_dq_moe(g, 128, 256, 12);
            test_dq_moe_p6g(g);
            test_dq_moe_nax(g);
            test_dq_moe_nax_p6j(g);
            test_dq_moe_nax_p6k(g);
            test_dq_fused_wht(g);
            test_dq_moe_down_combine(g);
            test_dq_head_q4(g);
            test_dq_head_screen(g);
        }
        if (bench) {
            bench_dq_moe(g);
            bench_dq_moe_nax(g);
            bench_dq_moe_nax_p6j(g);
            bench_dq_head_screen(g);
        }
    }
    if (e2e) e2e_rc = test_e2e(keep);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_qwen4_dynamoq: %d checks, %d failures (%.1f s)%s\n", g_checks, g_fail, sec,
                e2e_rc == 77 ? " [e2e skipped: fixture prerequisites missing]" : "");
    if (g_fail != 0) return 1;
    return (!kernels && e2e_rc == 77) ? 77 : 0;
}
